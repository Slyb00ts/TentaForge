// =============================================================================
// File: graph_simd.rs
// Description: The CPU graph kernels on explicit SIMD lanes (TF-P02-092 CG1): pointwise and direct
//              convolutions over weights packed at the seal, MaxPool, Relu and same-shape Add, each
//              with a scalar, an AVX2 and an AVX-512 body through `tenta-cpu-simd`, and Resize with
//              its index maps computed once per row.
// Example: graph_simd::pointwise(Isa::configured(), Pointwise { x, out, packed, .. })?;
// =============================================================================

//! **The numerical contract (S3-1) is per output element, and these kernels keep it.** One output
//! element of a convolution is `+0.0`, then for every channel of its group, kernel row and kernel
//! column in that order `acc = acc + x · w` — the product rounded, then the sum, no fused
//! multiply-add — where a padding position is a real `+0.0 · w`; then `acc + b`. The kernels here
//! put *different output elements* in different lanes (lanes run along an output row) and never
//! split, reorder or fuse one element's sequence. A tile changes which elements are computed
//! together, not one element's arithmetic. So every level lands on the reference's bits, and the
//! tests compare every level with [`crate::graph_kernels`] and `tenta_reference::onnx` bit for bit.
//!
//! **One body, three widths.** Each kernel is written once over the private [`Lanes`] trait and
//! instantiated with the scalar width (one `f32`), AVX2 (`F32x8`) and AVX-512 (`F32x16`) inside a
//! [`SimdKernel`] whose bodies `tenta-cpu-simd` enters with the level's instructions enabled. The
//! arithmetic is explicit lane operations (`mul` then `add`, `max`, compare and select); nothing
//! relies on the compiler vectorising a loop. This crate keeps `deny(unsafe_code)`: every
//! instruction is reached through the shared crate's safe lane types.
//!
//! **Every kernel writes one cell** (TF-P02-092 CG2). The pointwise, direct and MaxPool kernels
//! take a [`Cell`] of their output — a block of output planes × a band of rows (pixels for the
//! pointwise one) — and compute exactly its elements, each in the same order as when one call
//! covers the whole output; so the bits do not depend on how a node is cut or on how many threads
//! run the cells. The `*_grid` functions say how a node may be cut (which plane blocks keep a
//! packed weight block whole, which row units keep a register tile whole). The whole-output entry
//! points ([`pointwise`], [`direct`], [`maxpool`]) run the one cell of a whole grid.
//!
//! **Weights are packed at the seal** ([`pack_pointwise`], [`pack_direct`]) into the seat's
//! workspace, beside its arena, so a run reads one contiguous block per tile of output channels and
//! allocates nothing. The packing copies bit patterns; it changes no value.

#[cfg(test)]
use tenta_cpu_simd::PlaneSplit;
#[cfg(target_arch = "x86_64")]
use tenta_cpu_simd::{
    Avx2, Avx512,
    x86::{F32x8, F32x16, Mask8, Mask16},
};
use tenta_cpu_simd::{Cell, Grid, Isa, SimdKernel};
#[cfg(target_arch = "aarch64")]
use tenta_cpu_simd::{
    Neon,
    neon::{F32x4, Mask4},
};

/// The widest lane count of any level (AVX-512).
const MAX_LANES: usize = 16;

/// Output channels per packed pointwise block, the same at every level.
pub(crate) const POINTWISE_BLOCK: usize = 4;

/// Output channels per packed direct-convolution block when a group has at least this many;
/// a group with fewer is packed one channel per block.
pub(crate) const DIRECT_BLOCK: usize = 8;

/// Why a kernel refused a call. The callers size every slice and cut every grid from the same
/// dimensions first, so reaching either is a defect, refused rather than written out of bounds or
/// computed on another tile.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum GraphKernelRefusal {
    /// A slice shorter than the shapes need.
    Shortfall,
    /// A cell not cut on the kernel's tile: a span that does not start on the grid's unit (a
    /// whole register tile) or end on one or at the plane's end, or planes that split a packed
    /// block. Whole tiles keep every element on the code path it takes when one call covers the
    /// whole output, so the bits — NaN payloads and signs included — do not depend on the cut
    /// ([`check_cut`]).
    Misaligned,
}

/// What a kernel answers.
pub(crate) type GraphKernelResult = Result<(), GraphKernelRefusal>;

/// Refuses a cell span that is not cut on `unit`-byte tiles of a `plane_bytes` plane: it must
/// start on a unit and end on one or at the plane's end ([`GraphKernelRefusal::Misaligned`]).
///
/// # Errors
/// [`GraphKernelRefusal::Misaligned`]; [`GraphKernelRefusal::Shortfall`] for a zero unit or a span past the
/// plane.
pub(crate) fn check_cut(
    span: &std::ops::Range<usize>,
    unit: usize,
    plane_bytes: usize,
) -> GraphKernelResult {
    if unit == 0 || span.end > plane_bytes {
        return Err(GraphKernelRefusal::Shortfall);
    }
    if span.start.is_multiple_of(unit) && (span.end.is_multiple_of(unit) || span.end == plane_bytes)
    {
        Ok(())
    } else {
        Err(GraphKernelRefusal::Misaligned)
    }
}

#[cfg(test)]
/// Runs `body` on the one cell of a whole grid over `out` (`planes` planes of `plane_bytes`): the
/// single-call road of the kernels. No plane: nothing to write.
fn whole(
    out: &mut [u8],
    planes: usize,
    plane_bytes: usize,
    body: impl FnOnce(&mut Cell<'_>) -> GraphKernelResult,
) -> GraphKernelResult {
    let grid = Grid::whole(planes, plane_bytes).map_err(|_| GraphKernelRefusal::Shortfall)?;
    if grid.cells() == 0 {
        return Ok(());
    }
    let split = PlaneSplit::new(out, grid).map_err(|_| GraphKernelRefusal::Shortfall)?;
    let mut cell = split.claim(0).ok_or(GraphKernelRefusal::Shortfall)?;
    body(&mut cell)
}

/// The in-plane element range a cell covers (its byte span in whole `f32`s).
fn element_span(cell: &Cell<'_>) -> Result<std::ops::Range<usize>, GraphKernelRefusal> {
    let span = cell.span();
    if !span.start.is_multiple_of(4) || !span.end.is_multiple_of(4) {
        return Err(GraphKernelRefusal::Misaligned);
    }
    Ok(span.start / 4..span.end / 4)
}

/// The rows `[first, end)` of a plane of `rows` rows of `row_bytes` that a cell's span covers: its
/// start must be a row boundary; its end may be the plane's end.
fn row_span(
    cell: &Cell<'_>,
    row_bytes: usize,
    rows: usize,
) -> Result<std::ops::Range<usize>, GraphKernelRefusal> {
    let span = cell.span();
    if row_bytes == 0 {
        return Ok(0..rows);
    }
    if !span.start.is_multiple_of(row_bytes) {
        return Err(GraphKernelRefusal::Misaligned);
    }
    Ok(span.start / row_bytes..span.end.div_ceil(row_bytes).min(rows))
}

/// How many cells of `granule` along an axis of `available` granules to cut for `wanted` cells:
/// at least one, at most `available`.
fn pieces(available: usize, wanted: usize) -> usize {
    wanted.clamp(1, available.max(1))
}

/// A grid of `planes` planes cut first into plane blocks (multiples of `granule` planes), then
/// into in-plane bands of `unit` bytes, aiming at `wanted` cells; or the other way round when
/// `bands_first`.
fn grid_for(
    planes: usize,
    plane_bytes: usize,
    granule: usize,
    unit: usize,
    wanted: usize,
    bands_first: bool,
) -> Option<Grid> {
    let granule = granule.max(1);
    let unit = unit.max(1);
    let blocks_available = planes.div_ceil(granule);
    let units = plane_bytes.div_ceil(unit);
    let (blocks, bands) = if bands_first {
        let bands = pieces(units, wanted);
        (pieces(blocks_available, wanted.div_ceil(bands)), bands)
    } else {
        let blocks = pieces(blocks_available, wanted);
        (blocks, pieces(units, wanted.div_ceil(blocks)))
    };
    let plane_block = blocks_available.div_ceil(blocks).max(1) * granule;
    Grid::new(planes, plane_bytes, plane_block, unit, bands).ok()
}

// ---- lanes ------------------------------------------------------------------------------------

/// The lane operations a kernel body uses, at one width. Every method is one lane-wise operation
/// with the x86 semantics noted, and the scalar width implements exactly the same rule per lane.
trait Lanes: Copy {
    /// Lanes per value.
    const N: usize;
    /// A value of `N` lanes.
    type V: Copy;
    /// A lane mask.
    type M: Copy;

    fn splat(self, value: f32) -> Self::V;
    /// The first `4·N` bytes as `N` little-endian `f32`, or `None` when shorter.
    fn load(self, bytes: &[u8]) -> Option<Self::V>;
    /// `N` lanes of a row of little-endian `f32`: lane `k` is element `start + k` where the row
    /// has it, `fill` elsewhere (a padded row's edge).
    fn window(self, row: &[u8], start: isize, fill: f32) -> Self::V;
    /// `N` little-endian `f32` into the first `4·N` bytes, or `None` when shorter.
    fn store(self, value: Self::V, bytes: &mut [u8]) -> Option<()>;
    /// The lanes, in the first `N` of sixteen.
    fn lanes(self, value: Self::V) -> [f32; MAX_LANES];
    /// `a + b`, one rounding.
    fn add(self, a: Self::V, b: Self::V) -> Self::V;
    /// `a · b`, one rounding.
    fn mul(self, a: Self::V, b: Self::V) -> Self::V;
    /// `a` where `a > b`, else `b` (x86 `MAXPS(a, b)`: `b` for NaN and for equal values).
    fn max(self, a: Self::V, b: Self::V) -> Self::V;
    /// `!(a <= b)`: `a > b` or either is NaN.
    fn gt_or_unordered(self, a: Self::V, b: Self::V) -> Self::M;
    /// Either is NaN.
    fn unordered(self, a: Self::V, b: Self::V) -> Self::M;
    fn or(self, a: Self::M, b: Self::M) -> Self::M;
    /// `if_true` where the mask is set, else `if_false`, bit for bit.
    fn select(self, mask: Self::M, if_true: Self::V, if_false: Self::V) -> Self::V;
    /// The even lanes of `low ++ high`: a stride-2 read of `2·N` consecutive values.
    fn even(self, low: Self::V, high: Self::V) -> Self::V;

    /// The register tile of a pointwise convolution: for `c` ascending, `acc[row][k] = acc[row][k] + f32(x[c][k] · w[c][row])`
    /// (two rounded operations, never fused) from zero, where `x[c]` is the `NB` vectors of pixels at the start of row `c`
    /// of `x` (rows `stride` bytes apart) and `w[c]` the four weights of the block's channels at `c`. `None` when `x` is
    /// shorter than a row needs. A level may override the body; its result must be this one's, bit for bit.
    #[inline(always)]
    fn pointwise_tile<const NB: usize>(
        self,
        x: &[u8],
        stride: usize,
        w: &[[u8; 16]],
    ) -> Option<[[Self::V; NB]; POINTWISE_BLOCK]> {
        let mut acc = [[self.splat(0.0); NB]; POINTWISE_BLOCK];
        for (c, w4) in w.iter().enumerate() {
            let source = x.get(c * stride..)?;
            let mut xv = [self.splat(0.0); NB];
            for (k, value) in xv.iter_mut().enumerate() {
                *value = self.load(source.get(k * Self::N * 4..)?)?;
            }
            for (row, w) in acc.iter_mut().zip(w4.as_chunks::<4>().0) {
                let w = self.splat(f32::from_le_bytes(*w));
                for (a, x) in row.iter_mut().zip(&xv) {
                    *a = self.add(*a, self.mul(*x, w));
                }
            }
        }
        Some(acc)
    }
}

/// One `f32` per value: the executable definition the vector widths are tested against.
#[derive(Clone, Copy)]
struct Scalar;

impl Lanes for Scalar {
    const N: usize = 1;
    type V = f32;
    type M = bool;

    #[inline(always)]
    fn splat(self, value: f32) -> f32 {
        value
    }
    #[inline(always)]
    fn load(self, bytes: &[u8]) -> Option<f32> {
        bytes.first_chunk::<4>().map(|b| f32::from_le_bytes(*b))
    }
    #[inline(always)]
    fn window(self, row: &[u8], start: isize, fill: f32) -> f32 {
        usize::try_from(start)
            .ok()
            .and_then(|at| row.get(at * 4..))
            .and_then(|b| self.load(b))
            .unwrap_or(fill)
    }
    #[inline(always)]
    fn store(self, value: f32, bytes: &mut [u8]) -> Option<()> {
        *bytes.first_chunk_mut::<4>()? = value.to_le_bytes();
        Some(())
    }
    #[inline(always)]
    fn lanes(self, value: f32) -> [f32; MAX_LANES] {
        let mut lanes = [0.0; MAX_LANES];
        lanes[0] = value;
        lanes
    }
    #[inline(always)]
    fn add(self, a: f32, b: f32) -> f32 {
        a + b
    }
    #[inline(always)]
    fn mul(self, a: f32, b: f32) -> f32 {
        a * b
    }
    #[inline(always)]
    fn max(self, a: f32, b: f32) -> f32 {
        if a > b { a } else { b }
    }
    #[inline(always)]
    fn gt_or_unordered(self, a: f32, b: f32) -> bool {
        a > b || a.is_nan() || b.is_nan()
    }
    #[inline(always)]
    fn unordered(self, a: f32, b: f32) -> bool {
        a.is_nan() || b.is_nan()
    }
    #[inline(always)]
    fn or(self, a: bool, b: bool) -> bool {
        a || b
    }
    #[inline(always)]
    fn select(self, mask: bool, if_true: f32, if_false: f32) -> f32 {
        if mask { if_true } else { if_false }
    }
    #[inline(always)]
    fn even(self, low: f32, _high: f32) -> f32 {
        low
    }
}

/// Four lanes in a NEON register.
#[cfg(target_arch = "aarch64")]
#[derive(Clone, Copy)]
struct NeonLanes(Neon);

#[cfg(target_arch = "aarch64")]
impl Lanes for NeonLanes {
    const N: usize = 4;
    type V = F32x4;
    type M = Mask4;

    #[inline(always)]
    fn splat(self, value: f32) -> F32x4 {
        self.0.f32x4_splat(value)
    }
    #[inline(always)]
    fn load(self, bytes: &[u8]) -> Option<F32x4> {
        bytes
            .first_chunk::<16>()
            .map(|b| self.0.f32x4_load_le_bytes(b))
    }
    #[inline(always)]
    fn window(self, row: &[u8], start: isize, fill: f32) -> F32x4 {
        self.0.f32x4_load_le_window(row, start, fill)
    }
    #[inline(always)]
    fn store(self, value: F32x4, bytes: &mut [u8]) -> Option<()> {
        value.store_le_bytes(bytes.first_chunk_mut::<16>()?);
        Some(())
    }
    #[inline(always)]
    fn lanes(self, value: F32x4) -> [f32; MAX_LANES] {
        let mut lanes = [0.0; MAX_LANES];
        lanes[..4].copy_from_slice(&value.to_array());
        lanes
    }
    #[inline(always)]
    fn add(self, a: F32x4, b: F32x4) -> F32x4 {
        a + b
    }
    #[inline(always)]
    fn mul(self, a: F32x4, b: F32x4) -> F32x4 {
        a * b
    }
    #[inline(always)]
    fn max(self, a: F32x4, b: F32x4) -> F32x4 {
        a.max(b)
    }
    #[inline(always)]
    fn gt_or_unordered(self, a: F32x4, b: F32x4) -> Mask4 {
        a.gt_or_unordered(b)
    }
    #[inline(always)]
    fn unordered(self, a: F32x4, b: F32x4) -> Mask4 {
        a.unordered(b)
    }
    #[inline(always)]
    fn or(self, a: Mask4, b: Mask4) -> Mask4 {
        a.or(b)
    }
    #[inline(always)]
    fn select(self, mask: Mask4, if_true: F32x4, if_false: F32x4) -> F32x4 {
        mask.select(if_true, if_false)
    }
    #[inline(always)]
    fn pointwise_tile<const NB: usize>(
        self,
        x: &[u8],
        stride: usize,
        w: &[[u8; 16]],
    ) -> Option<[[F32x4; NB]; POINTWISE_BLOCK]> {
        // The same sequence as the default body, written so that the four weights of a channel are one register used by
        // element (`FMUL` by element) and each row of pixels is checked once: the compiler then keeps the whole tile in registers.
        let zero = self.0.f32x4_splat(0.0);
        let mut acc = [[zero; NB]; POINTWISE_BLOCK];
        let mut rows = x.chunks(stride.max(1));
        for w4 in w {
            let row = rows.next()?;
            let wv = self.0.f32x4_load_le_bytes(w4);
            let mut xv = [zero; NB];
            for (k, value) in xv.iter_mut().enumerate() {
                *value = self
                    .0
                    .f32x4_load_le_bytes(row.get(k * 16..)?.first_chunk::<16>()?);
            }
            for (a, x) in acc[0].iter_mut().zip(&xv) {
                *a = *a + x.mul_lane::<0>(wv);
            }
            for (a, x) in acc[1].iter_mut().zip(&xv) {
                *a = *a + x.mul_lane::<1>(wv);
            }
            for (a, x) in acc[2].iter_mut().zip(&xv) {
                *a = *a + x.mul_lane::<2>(wv);
            }
            for (a, x) in acc[3].iter_mut().zip(&xv) {
                *a = *a + x.mul_lane::<3>(wv);
            }
        }
        Some(acc)
    }
    #[inline(always)]
    fn even(self, low: F32x4, high: F32x4) -> F32x4 {
        low.even_lanes(high)
    }
}

/// Eight lanes in an AVX register.
#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy)]
struct Avx2Lanes(Avx2);

#[cfg(target_arch = "x86_64")]
impl Lanes for Avx2Lanes {
    const N: usize = 8;
    type V = F32x8;
    type M = Mask8;

    #[inline(always)]
    fn splat(self, value: f32) -> F32x8 {
        self.0.f32x8_splat(value)
    }
    #[inline(always)]
    fn load(self, bytes: &[u8]) -> Option<F32x8> {
        bytes
            .first_chunk::<32>()
            .map(|b| self.0.f32x8_load_le_bytes(b))
    }
    #[inline(always)]
    fn window(self, row: &[u8], start: isize, fill: f32) -> F32x8 {
        self.0.f32x8_load_le_window(row, start, fill)
    }
    #[inline(always)]
    fn store(self, value: F32x8, bytes: &mut [u8]) -> Option<()> {
        value.store_le_bytes(bytes.first_chunk_mut::<32>()?);
        Some(())
    }
    #[inline(always)]
    fn lanes(self, value: F32x8) -> [f32; MAX_LANES] {
        let mut lanes = [0.0; MAX_LANES];
        lanes[..8].copy_from_slice(&value.to_array());
        lanes
    }
    #[inline(always)]
    fn add(self, a: F32x8, b: F32x8) -> F32x8 {
        a + b
    }
    #[inline(always)]
    fn mul(self, a: F32x8, b: F32x8) -> F32x8 {
        a * b
    }
    #[inline(always)]
    fn max(self, a: F32x8, b: F32x8) -> F32x8 {
        a.max(b)
    }
    #[inline(always)]
    fn gt_or_unordered(self, a: F32x8, b: F32x8) -> Mask8 {
        a.gt_or_unordered(b)
    }
    #[inline(always)]
    fn unordered(self, a: F32x8, b: F32x8) -> Mask8 {
        a.unordered(b)
    }
    #[inline(always)]
    fn or(self, a: Mask8, b: Mask8) -> Mask8 {
        a.or(b)
    }
    #[inline(always)]
    fn select(self, mask: Mask8, if_true: F32x8, if_false: F32x8) -> F32x8 {
        mask.select(if_true, if_false)
    }
    #[inline(always)]
    fn even(self, low: F32x8, high: F32x8) -> F32x8 {
        low.even_lanes(high)
    }
}

/// Sixteen lanes in an AVX-512 register.
#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy)]
struct Avx512Lanes(Avx512);

#[cfg(target_arch = "x86_64")]
impl Lanes for Avx512Lanes {
    const N: usize = 16;
    type V = F32x16;
    type M = Mask16;

    #[inline(always)]
    fn splat(self, value: f32) -> F32x16 {
        self.0.f32x16_splat(value)
    }
    #[inline(always)]
    fn load(self, bytes: &[u8]) -> Option<F32x16> {
        bytes
            .first_chunk::<64>()
            .map(|b| self.0.f32x16_load_le_bytes(b))
    }
    #[inline(always)]
    fn window(self, row: &[u8], start: isize, fill: f32) -> F32x16 {
        self.0.f32x16_load_le_window(row, start, fill)
    }
    #[inline(always)]
    fn store(self, value: F32x16, bytes: &mut [u8]) -> Option<()> {
        value.store_le_bytes(bytes.first_chunk_mut::<64>()?);
        Some(())
    }
    #[inline(always)]
    fn lanes(self, value: F32x16) -> [f32; MAX_LANES] {
        value.to_array()
    }
    #[inline(always)]
    fn add(self, a: F32x16, b: F32x16) -> F32x16 {
        a + b
    }
    #[inline(always)]
    fn mul(self, a: F32x16, b: F32x16) -> F32x16 {
        a * b
    }
    #[inline(always)]
    fn max(self, a: F32x16, b: F32x16) -> F32x16 {
        a.max(b)
    }
    #[inline(always)]
    fn gt_or_unordered(self, a: F32x16, b: F32x16) -> Mask16 {
        a.gt_or_unordered(b)
    }
    #[inline(always)]
    fn unordered(self, a: F32x16, b: F32x16) -> Mask16 {
        a.unordered(b)
    }
    #[inline(always)]
    fn or(self, a: Mask16, b: Mask16) -> Mask16 {
        a.or(b)
    }
    #[inline(always)]
    fn select(self, mask: Mask16, if_true: F32x16, if_false: F32x16) -> F32x16 {
        mask.select(if_true, if_false)
    }
    #[inline(always)]
    fn even(self, low: F32x16, high: F32x16) -> F32x16 {
        low.even_lanes(high)
    }
}

// ---- shared helpers -----------------------------------------------------------------------------

/// The `index`-th little-endian `f32` of `bytes`.
#[inline(always)]
fn read_f32(bytes: &[u8], index: usize) -> Result<f32, GraphKernelRefusal> {
    bytes
        .get(index * 4..)
        .and_then(<[u8]>::first_chunk::<4>)
        .map(|b| f32::from_le_bytes(*b))
        .ok_or(GraphKernelRefusal::Shortfall)
}

/// The first `count` lanes of `value` into `bytes` (all `N` when `count ≥ N`).
#[inline(always)]
fn store_count<L: Lanes>(l: L, value: L::V, bytes: &mut [u8], count: usize) -> GraphKernelResult {
    if count >= L::N {
        return l.store(value, bytes).ok_or(GraphKernelRefusal::Shortfall);
    }
    let lanes = l.lanes(value);
    let target = bytes
        .get_mut(..count * 4)
        .ok_or(GraphKernelRefusal::Shortfall)?;
    for (slot, lane) in target.as_chunks_mut::<4>().0.iter_mut().zip(lanes) {
        *slot = lane.to_le_bytes();
    }
    Ok(())
}

/// `N` lanes of one input row: lane `k` reads column `start + k·stride` (stride 1 or 2) of a row
/// of `row.len() / 4` columns, and `fill` where that column is outside the row; a missing row
/// (`None`, the padding) is `fill` in every lane. Inside the row this is one load (stride 1) or
/// two loads and a deinterleave (stride 2); at an edge, masked window loads.
#[inline(always)]
fn load_row<L: Lanes>(l: L, row: Option<&[u8]>, start: isize, stride: usize, fill: f32) -> L::V {
    let Some(row) = row else {
        return l.splat(fill);
    };
    let inside = usize::try_from(start).ok().and_then(|at| row.get(at * 4..));
    if stride == 1 {
        return match inside.and_then(|b| l.load(b)) {
            Some(value) => value,
            None => l.window(row, start, fill),
        };
    }
    if let Some(b) = inside
        && let (Some(low), Some(high)) = (l.load(b), b.get(L::N * 4..).and_then(|h| l.load(h)))
    {
        return l.even(low, high);
    }
    let low = l.window(row, start, fill);
    let high = l.window(row, start + L::N as isize, fill);
    l.even(low, high)
}

/// [`load_row`] for a tile known to lie inside the row: plain loads, no window.
#[inline(always)]
fn load_inside<L: Lanes>(l: L, row: &[u8], start: usize, stride: usize) -> Option<L::V> {
    let low = l.load(row.get(start * 4..)?)?;
    if stride == 1 {
        return Some(low);
    }
    Some(l.even(low, l.load(row.get((start + L::N) * 4..)?)?))
}

/// Per vector of a tile, whether its reads stay inside the row's columns (no padding column):
/// vector `v` starts at output column `ow + v·N` and its taps read input columns
/// `(ow + v·N)·sw − pl` to `(ow + v·N + N − 1)·sw + kw − 1 − pl` (`2N` values from the last tap's
/// start at stride 2). Those vectors take [`load_inside`]; the others the edge road.
#[inline(always)]
fn columns_inside<const V: usize>(
    lanes: usize,
    ow: usize,
    kw: usize,
    sw: usize,
    pl: usize,
    width: usize,
) -> [bool; V] {
    std::array::from_fn(|v| {
        let first = (ow + v * lanes) * sw;
        first >= pl && first + kw - 1 + sw * lanes <= width + pl
    })
}

// ---- pointwise convolution ------------------------------------------------------------------------

#[cfg(test)]
/// A 1×1 convolution, group 1, stride 1, no padding: `out[n, m, p] = (+0 + Σ_c x[n, c, p]·w[m, c])
/// + b[m]`, the sum in channel order. A GEMM over NCHW whose pixels are already contiguous.
pub(crate) struct Pointwise<'a> {
    /// `[batch][channels][plane]` little-endian `f32`.
    pub(crate) x: &'a [u8],
    /// `[batch][outputs][plane]`.
    pub(crate) out: &'a mut [u8],
    /// [`pack_pointwise`]'s block.
    pub(crate) packed: &'a [u8],
    pub(crate) batch: usize,
    pub(crate) channels: usize,
    pub(crate) outputs: usize,
    pub(crate) plane: usize,
    pub(crate) has_bias: bool,
}

/// The bytes [`pack_pointwise`] writes: `⌈M/4⌉ · C · 4` weights, then `M` bias values when the
/// convolution has a bias.
#[must_use]
pub(crate) fn pointwise_packed_bytes(
    outputs: usize,
    channels: usize,
    has_bias: bool,
) -> Option<usize> {
    let weights = outputs
        .div_ceil(POINTWISE_BLOCK)
        .checked_mul(channels)?
        .checked_mul(POINTWISE_BLOCK)?;
    weights
        .checked_add(if has_bias { outputs } else { 0 })?
        .checked_mul(4)
}

/// Packs a pointwise weight `[M][C]` (and its bias `[M]`) into blocks of four output channels,
/// channel-major: block `k` holds, for each input channel `c`, `w[4k..4k+4][c]` (zero past `M`).
///
/// # Errors
/// A slice shorter than the shapes need.
pub(crate) fn pack_pointwise(
    weights: &[u8],
    bias: Option<&[u8]>,
    outputs: usize,
    channels: usize,
    target: &mut [u8],
) -> GraphKernelResult {
    let blocks = outputs.div_ceil(POINTWISE_BLOCK);
    let mut at = 0_usize;
    for block in 0..blocks {
        for c in 0..channels {
            for lane in 0..POINTWISE_BLOCK {
                let m = block * POINTWISE_BLOCK + lane;
                let value = if m < outputs {
                    read_f32(weights, m * channels + c)?
                } else {
                    0.0
                };
                write_f32(target, at, value)?;
                at += 1;
            }
        }
    }
    if let Some(bias) = bias {
        for m in 0..outputs {
            write_f32(target, at, read_f32(bias, m)?)?;
            at += 1;
        }
    }
    Ok(())
}

/// Writes `value`'s bit pattern as the `index`-th little-endian `f32` of `bytes`.
fn write_f32(bytes: &mut [u8], index: usize, value: f32) -> GraphKernelResult {
    *bytes
        .get_mut(index * 4..)
        .and_then(<[u8]>::first_chunk_mut::<4>)
        .ok_or(GraphKernelRefusal::Shortfall)? = value.to_le_bytes();
    Ok(())
}

/// A pointwise convolution writing one cell of its output: the cell's planes are `batch ×
/// outputs` output planes (whole packed blocks of four channels: every cell boundary inside a batch
/// item is a multiple of four channels) and its span a range of pixels.
pub(crate) struct PointwiseBand<'a, 'c> {
    pub(crate) x: &'a [u8],
    pub(crate) out: &'a mut Cell<'c>,
    pub(crate) packed: &'a [u8],
    pub(crate) batch: usize,
    pub(crate) channels: usize,
    pub(crate) outputs: usize,
    pub(crate) plane: usize,
    pub(crate) has_bias: bool,
}

/// Pixels per in-plane unit of a pointwise grid: a whole AVX-512 register tile (4 × 16), so only a
/// plane's end has a tail at any level.
const POINTWISE_UNIT_PIXELS: usize = 64;

/// How a pointwise convolution is cut for `wanted` cells: pixel bands first (each cell reads only
/// its own pixels of the input), then blocks of four output channels (or whole batch items when
/// the outputs are not a multiple of four).
#[must_use]
pub(crate) fn pointwise_grid(
    batch: usize,
    outputs: usize,
    plane: usize,
    wanted: usize,
) -> Option<Grid> {
    let granule = if outputs.is_multiple_of(POINTWISE_BLOCK) {
        POINTWISE_BLOCK
    } else {
        outputs
    };
    grid_for(
        batch.checked_mul(outputs)?,
        plane.checked_mul(4)?,
        granule,
        POINTWISE_UNIT_PIXELS * 4,
        wanted,
        true,
    )
}

impl PointwiseBand<'_, '_> {
    /// The level's body: `NB` vectors of pixels × four output channels per register tile, over the
    /// cell's blocks and pixels.
    #[inline(always)]
    fn body<L: Lanes, const NB: usize>(self, l: L) -> GraphKernelResult {
        let (c, m, p) = (self.channels, self.outputs, self.plane);
        let blocks = m.div_ceil(POINTWISE_BLOCK);
        let weights_len = blocks * c * POINTWISE_BLOCK * 4;
        let (weights, bias) = self
            .packed
            .split_at_checked(weights_len)
            .ok_or(GraphKernelRefusal::Shortfall)?;
        let pixels = element_span(self.out)?;
        if pixels.end > p {
            return Err(GraphKernelRefusal::Shortfall);
        }
        let planes = self.out.planes();
        if m == 0 || planes.end > self.batch * m {
            return Err(GraphKernelRefusal::Shortfall);
        }
        let mut at = planes.start;
        while at < planes.end {
            let n = at / m;
            let item_end = ((n + 1) * m).min(planes.end);
            let (first_m, last_m) = (at - n * m, item_end - n * m);
            if !first_m.is_multiple_of(POINTWISE_BLOCK) {
                return Err(GraphKernelRefusal::Misaligned);
            }
            let x = self
                .x
                .get(n * c * p * 4..(n + 1) * c * p * 4)
                .ok_or(GraphKernelRefusal::Shortfall)?;
            for block in first_m / POINTWISE_BLOCK..last_m.div_ceil(POINTWISE_BLOCK) {
                let w = weights
                    .get(block * c * 16..(block + 1) * c * 16)
                    .ok_or(GraphKernelRefusal::Shortfall)?
                    .as_chunks::<16>()
                    .0;
                let first = block * POINTWISE_BLOCK;
                let rows = (last_m - first).min(POINTWISE_BLOCK);
                let mut b = [0.0_f32; POINTWISE_BLOCK];
                if self.has_bias {
                    for (lane, slot) in b.iter_mut().enumerate().take(rows) {
                        *slot = read_f32(bias, first + lane)?;
                    }
                }
                let tile = PointwiseTile {
                    x,
                    w,
                    plane: p,
                    pixel0: pixels.start,
                    rows,
                    bias: self.has_bias.then_some(b),
                };
                // The block's output planes, in the cell's pixels, once per block.
                let mut outs = self
                    .out
                    .planes_mut::<POINTWISE_BLOCK>(n * m + first, rows)
                    .ok_or(GraphKernelRefusal::Shortfall)?;
                let mut px = pixels.start;
                while px + NB * L::N <= pixels.end {
                    tile.full::<L, NB>(l, &mut outs, px)?;
                    px += NB * L::N;
                }
                while px < pixels.end {
                    let count = (pixels.end - px).min(L::N);
                    tile.edge(l, &mut outs, px, count)?;
                    px += count;
                }
            }
            at = item_end;
        }
        Ok(())
    }
}

/// One block of four output channels over one batch item, writing a cell's pixels.
struct PointwiseTile<'a> {
    x: &'a [u8],
    w: &'a [[u8; 16]],
    plane: usize,
    /// The cell's first pixel: a pixel `px` is at `(px − pixel0)·4` in the cell's plane bytes.
    pixel0: usize,
    rows: usize,
    bias: Option<[f32; POINTWISE_BLOCK]>,
}

impl PointwiseTile<'_> {
    /// `NB` whole vectors of pixels from `px`.
    #[inline(always)]
    fn full<L: Lanes, const NB: usize>(
        &self,
        l: L,
        outs: &mut [&mut [u8]; POINTWISE_BLOCK],
        px: usize,
    ) -> GraphKernelResult {
        let width = NB * L::N * 4;
        let acc = l
            .pointwise_tile::<NB>(
                self.x.get(px * 4..).ok_or(GraphKernelRefusal::Shortfall)?,
                self.plane * 4,
                self.w,
            )
            .ok_or(GraphKernelRefusal::Shortfall)?;
        let at = (px - self.pixel0) * 4;
        for (lane, (row, plane)) in acc.iter().zip(outs.iter_mut()).enumerate().take(self.rows) {
            let target = plane
                .get_mut(at..at + width)
                .ok_or(GraphKernelRefusal::Shortfall)?;
            for (k, value) in row.iter().enumerate() {
                let value = match self.bias {
                    Some(b) => l.add(*value, l.splat(b[lane])),
                    None => *value,
                };
                let slot = target
                    .get_mut(k * L::N * 4..)
                    .ok_or(GraphKernelRefusal::Shortfall)?;
                l.store(value, slot).ok_or(GraphKernelRefusal::Shortfall)?;
            }
        }
        Ok(())
    }

    /// `count ≤ N` pixels from `px` (the cell's tail).
    #[inline(always)]
    fn edge<L: Lanes>(
        &self,
        l: L,
        outs: &mut [&mut [u8]; POINTWISE_BLOCK],
        px: usize,
        count: usize,
    ) -> GraphKernelResult {
        let mut acc = [l.splat(0.0); POINTWISE_BLOCK];
        for (c, w4) in self.w.iter().enumerate() {
            let row = self
                .x
                .get(c * self.plane * 4..(c + 1) * self.plane * 4)
                .ok_or(GraphKernelRefusal::Shortfall)?;
            let x = load_row(l, Some(row), px as isize, 1, 0.0);
            for (a, w) in acc.iter_mut().zip(w4.as_chunks::<4>().0) {
                *a = l.add(*a, l.mul(x, l.splat(f32::from_le_bytes(*w))));
            }
        }
        let at = (px - self.pixel0) * 4;
        for (lane, (value, plane)) in acc.iter().zip(outs.iter_mut()).enumerate().take(self.rows) {
            let value = match self.bias {
                Some(b) => l.add(*value, l.splat(b[lane])),
                None => *value,
            };
            let target = plane.get_mut(at..).ok_or(GraphKernelRefusal::Shortfall)?;
            store_count(l, value, target, count)?;
        }
        Ok(())
    }
}

impl SimdKernel for PointwiseBand<'_, '_> {
    type Output = GraphKernelResult;

    fn scalar(self) -> GraphKernelResult {
        self.body::<Scalar, 4>(Scalar)
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn avx2(self, token: Avx2) -> GraphKernelResult {
        self.body::<Avx2Lanes, 2>(Avx2Lanes(token))
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn avx512(self, token: Avx512) -> GraphKernelResult {
        self.body::<Avx512Lanes, 4>(Avx512Lanes(token))
    }

    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    fn neon(self, token: Neon) -> GraphKernelResult {
        self.body::<NeonLanes, 4>(NeonLanes(token))
    }
}

/// Runs one cell of a pointwise convolution at `isa`'s level.
///
/// # Errors
/// [`GraphKernelRefusal::Shortfall`] for a slice shorter than the shapes need;
/// [`GraphKernelRefusal::Misaligned`] for a cell that splits a packed block of channels or whose
/// pixels are not cut on [`pointwise_grid`]'s 64-pixel units.
pub(crate) fn pointwise_band(isa: Isa, kernel: PointwiseBand<'_, '_>) -> GraphKernelResult {
    let plane_bytes = kernel
        .plane
        .checked_mul(4)
        .ok_or(GraphKernelRefusal::Shortfall)?;
    if plane_bytes > 0 {
        check_cut(&kernel.out.span(), POINTWISE_UNIT_PIXELS * 4, plane_bytes)?;
    }
    isa.dispatch(kernel)
}

#[cfg(test)]
/// Runs a pointwise convolution over its whole output at `isa`'s level.
///
/// # Errors
/// A slice shorter than the shapes need (a defect of the caller).
pub(crate) fn pointwise(isa: Isa, kernel: Pointwise<'_>) -> GraphKernelResult {
    let Pointwise {
        x,
        out,
        packed,
        batch,
        channels,
        outputs,
        plane,
        has_bias,
    } = kernel;
    let planes = batch
        .checked_mul(outputs)
        .ok_or(GraphKernelRefusal::Shortfall)?;
    let plane_bytes = plane.checked_mul(4).ok_or(GraphKernelRefusal::Shortfall)?;
    whole(out, planes, plane_bytes, |cell| {
        pointwise_band(
            isa,
            PointwiseBand {
                x,
                out: cell,
                packed,
                batch,
                channels,
                outputs,
                plane,
                has_bias,
            },
        )
    })
}

// ---- direct convolution -----------------------------------------------------------------------

/// The shape of a direct convolution: any group count, kernel and padding, a row stride of at
/// least 1 and a column stride of 1 or 2 (lanes run along an output row).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DirectShape {
    pub(crate) batch: usize,
    pub(crate) channels: usize,
    pub(crate) height: usize,
    pub(crate) width: usize,
    pub(crate) outputs: usize,
    pub(crate) groups: usize,
    pub(crate) kernel: [usize; 2],
    pub(crate) strides: [usize; 2],
    /// `[top, left]`; the bottom and right padding are implied by the output extents.
    pub(crate) pads: [usize; 2],
    pub(crate) out_height: usize,
    pub(crate) out_width: usize,
    pub(crate) has_bias: bool,
}

impl DirectShape {
    fn per_group(&self) -> usize {
        self.outputs / self.groups.max(1)
    }

    fn group_channels(&self) -> usize {
        self.channels / self.groups.max(1)
    }

    fn taps(&self) -> usize {
        self.group_channels() * self.kernel[0] * self.kernel[1]
    }

    /// Output channels per packed block: [`DIRECT_BLOCK`] when a group has that many, else 1.
    #[must_use]
    pub(crate) fn block(&self) -> usize {
        direct_block(self.per_group())
    }
}

/// Output channels per packed direct block for a group of `per_group` output channels.
#[must_use]
pub(crate) const fn direct_block(per_group: usize) -> usize {
    if per_group >= DIRECT_BLOCK {
        DIRECT_BLOCK
    } else {
        1
    }
}

/// The bytes [`pack_direct`] writes: per group, `⌈M_g/B⌉ · taps · B` weights (`B` the block),
/// then `M` bias values when the convolution has a bias.
#[must_use]
pub(crate) fn direct_packed_bytes(
    outputs: usize,
    groups: usize,
    taps: usize,
    has_bias: bool,
) -> Option<usize> {
    let per_group = outputs.checked_div(groups)?;
    let block = direct_block(per_group);
    let weights = per_group
        .div_ceil(block)
        .checked_mul(block)?
        .checked_mul(taps)?
        .checked_mul(groups)?;
    weights
        .checked_add(if has_bias { outputs } else { 0 })?
        .checked_mul(4)
}

/// Packs a convolution weight `[M][taps]` (`taps = C/group · kh · kw` in the contract's order) and
/// its bias into blocks of output channels, tap-major: group `g`, block `k`, tap `t`, then the
/// block's channels (zero past the group's last channel).
///
/// # Errors
/// A slice shorter than the shapes need.
pub(crate) fn pack_direct(
    weights: &[u8],
    bias: Option<&[u8]>,
    outputs: usize,
    groups: usize,
    taps: usize,
    target: &mut [u8],
) -> GraphKernelResult {
    let per_group = outputs
        .checked_div(groups)
        .ok_or(GraphKernelRefusal::Shortfall)?;
    let block = direct_block(per_group);
    let mut at = 0_usize;
    for group in 0..groups {
        for first in (0..per_group).step_by(block) {
            for tap in 0..taps {
                for lane in 0..block {
                    let value = if first + lane < per_group {
                        read_f32(weights, (group * per_group + first + lane) * taps + tap)?
                    } else {
                        0.0
                    };
                    write_f32(target, at, value)?;
                    at += 1;
                }
            }
        }
    }
    if let Some(bias) = bias {
        for m in 0..outputs {
            write_f32(target, at, read_f32(bias, m)?)?;
            at += 1;
        }
    }
    Ok(())
}

/// Input rows a direct convolution keeps staged per input channel: the rows four output rows at
/// row stride `sh` read through a kernel `kh` rows tall.
#[must_use]
pub(crate) const fn ring_rows(kh: usize, sh: usize) -> usize {
    3 * sh + kh
}

/// The most staged rows per channel ([`ring_rows`]) a direct convolution may need; a shape that
/// needs more takes the S3 kernel.
pub(crate) const RING_MAX: usize = 64;

/// Values in one staged phase row: every output column a tile may compute (rounded up to the
/// widest vector) plus the kernel's reach past the last one, rounded up to whole widest vectors
/// so a row is staged in whole stores.
#[must_use]
pub(crate) const fn phase_len(out_width: usize, kw: usize, sw: usize) -> usize {
    (out_width.div_ceil(MAX_LANES) * MAX_LANES + (kw - 1) / sw + 1).div_ceil(MAX_LANES) * MAX_LANES
}

/// The scratch bytes a direct convolution stages its input rows in (one seat's, reused by every
/// node): per input channel of a group, [`ring_rows`] rows of `sw` phase rows of [`phase_len`]
/// values. `None` when a dimension overflows or the ring is over [`RING_MAX`].
#[must_use]
pub(crate) fn direct_scratch_bytes(
    group_channels: usize,
    kernel: [usize; 2],
    strides: [usize; 2],
    out_width: usize,
) -> Option<usize> {
    let [kh, kw] = kernel;
    let [sh, sw] = strides;
    if kh == 0 || kw == 0 || sw == 0 {
        return None;
    }
    let ring = sh.checked_mul(3)?.checked_add(kh)?;
    if ring > RING_MAX {
        return None;
    }
    let phase = out_width
        .checked_next_multiple_of(MAX_LANES)?
        .checked_add((kw - 1) / sw + 1)?
        .checked_next_multiple_of(MAX_LANES)?;
    group_channels
        .checked_mul(ring)?
        .checked_mul(sw)?
        .checked_mul(phase)?
        .checked_mul(4)
}

#[cfg(test)]
/// A direct convolution: lanes along an output row, a register tile of `B` output channels (the
/// packed block) × `R` rows × `V` vectors. The input rows a tile reads are first staged, zero
/// padded and split into column-stride phases, in the caller's scratch, so a tap reads one
/// contiguous phase row at a fixed offset: tap `j` of an output vector at column `ow` reads phase
/// `j mod sw` from `ow + j div sw`. Padding is staged as `+0.0` and multiplied like any value.
pub(crate) struct Direct<'a> {
    /// `[batch][channels][height][width]`.
    pub(crate) x: &'a [u8],
    /// `[batch][outputs][out_height][out_width]`.
    pub(crate) out: &'a mut [u8],
    /// [`pack_direct`]'s block.
    pub(crate) packed: &'a [u8],
    /// At least [`direct_scratch_bytes`]; its contents on entry do not matter.
    pub(crate) scratch: &'a mut [u8],
    pub(crate) shape: DirectShape,
}

/// A direct convolution writing one cell of its output: the cell's planes are `batch × outputs`
/// output planes (whole packed blocks: every cell boundary inside a group is a multiple of the
/// block) and its span a band of output rows (it starts on a row).
pub(crate) struct DirectBand<'a, 'c> {
    pub(crate) x: &'a [u8],
    pub(crate) out: &'a mut Cell<'c>,
    pub(crate) packed: &'a [u8],
    /// At least [`direct_scratch_bytes`]: the participant's own; its contents do not matter.
    pub(crate) scratch: &'a mut [u8],
    pub(crate) shape: DirectShape,
}

/// The staging ring of one group: which input row each slot holds.
struct Ring {
    slots: usize,
    phase: usize,
    held: [Option<isize>; RING_MAX],
}

impl Ring {
    fn new(slots: usize, phase: usize) -> Ring {
        Ring {
            slots,
            phase,
            held: [None; RING_MAX],
        }
    }

    /// The slot of input row `r` (a padding row included).
    #[inline(always)]
    fn slot(&self, r: isize) -> usize {
        r.rem_euclid(self.slots as isize) as usize
    }

    /// The byte offset of channel `c`'s staged phase row `q` of slot `slot`.
    #[inline(always)]
    fn at(&self, c: usize, slot: usize, q: usize, sw: usize) -> usize {
        ((c * self.slots + slot) * sw + q) * self.phase * 4
    }
}

/// Stages input row `r` of one plane (`None` past the plane: padding) into its `sw` phase rows.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn stage<L: Lanes>(
    l: L,
    plane: &[u8],
    r: isize,
    height: usize,
    width: usize,
    sw: usize,
    pl: usize,
    phase: usize,
    target: &mut [u8],
) -> GraphKernelResult {
    let row = usize::try_from(r)
        .ok()
        .filter(|r| *r < height)
        .and_then(|r| plane.get(r * width * 4..(r + 1) * width * 4));
    if sw == 1 {
        // One phase: the row's bytes at column `pl`, `+0.0` around them (a byte copy).
        let line = target
            .get_mut(..phase * 4)
            .ok_or(GraphKernelRefusal::Shortfall)?;
        let Some(row) = row else {
            line.fill(0);
            return Ok(());
        };
        let at = (pl * 4).min(line.len());
        let end = (at + row.len()).min(line.len());
        let (left, rest) = line.split_at_mut(at);
        let (middle, right) = rest.split_at_mut(end - at);
        left.fill(0);
        middle.copy_from_slice(row.get(..end - at).ok_or(GraphKernelRefusal::Shortfall)?);
        right.fill(0);
        return Ok(());
    }
    for q in 0..sw {
        let line = target
            .get_mut(q * phase * 4..(q + 1) * phase * 4)
            .ok_or(GraphKernelRefusal::Shortfall)?;
        let mut k = 0;
        while k < phase {
            let count = (phase - k).min(L::N);
            let start = (k * sw + q) as isize - pl as isize;
            let value = load_row(l, row, start, sw, 0.0);
            store_count(
                l,
                value,
                line.get_mut(k * 4..).ok_or(GraphKernelRefusal::Shortfall)?,
                count,
            )?;
            k += count;
        }
    }
    Ok(())
}

/// One block of output channels of one group over one batch item, reading the staged rows.
struct DirectTile<'a> {
    scratch: &'a [u8],
    ring: &'a Ring,
    w: &'a [[u8; 4]],
    shape: DirectShape,
    rows: usize,
    bias: [f32; DIRECT_BLOCK],
    /// The ring slot of the first input row the tile's first output row reads.
    base_slot: usize,
    /// The cell's first output row (row `oh` is at `(oh − row0)·out_width` in its plane bytes) and
    /// the row it stops before.
    row0: usize,
    row_end: usize,
}

/// A compile-time extent, or the run-time one when the constant is 0.
#[inline(always)]
const fn known(constant: usize, runtime: usize) -> usize {
    if constant == 0 { runtime } else { constant }
}

impl DirectTile<'_> {
    /// One register tile: `MB` output channels × `R` output rows from `oh` × `V` vectors from
    /// column `ow`. `KH`, `KW` and `SW` are the kernel extents and the column stride when known at
    /// compile time (0: the shape's). Rows past the output and lanes past the row are computed
    /// from staged padding and not stored.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn run<
        L: Lanes,
        const MB: usize,
        const R: usize,
        const V: usize,
        const KH: usize,
        const KW: usize,
        const SW: usize,
    >(
        &self,
        l: L,
        outs: &mut [&mut [u8]; MB],
        oh: usize,
        ow: usize,
    ) -> GraphKernelResult {
        let s = self.shape;
        let (kh, kw, sw) = (
            known(KH, s.kernel[0]),
            known(KW, s.kernel[1]),
            known(SW, s.strides[1]),
        );
        let sh = s.strides[0];
        let cg = s.group_channels();
        let zero = l.splat(0.0);
        let mut acc = [[[zero; V]; R]; MB];
        // Each staged phase row a tile reads is borrowed once per kernel row with the length the
        // tile needs, so the loads below are at constant offsets of slices of constant length.
        let reach = (V * L::N + (kw - 1) / sw) * 4;
        let taps = kh * kw * MB;
        for c in 0..cg {
            let wc = self
                .w
                .get(c * taps..(c + 1) * taps)
                .ok_or(GraphKernelRefusal::Shortfall)?;
            for i in 0..kh {
                // Input row `(oh + r)·sh + i − pt` is `r·sh + i` rows past the tile's first, whose
                // slot is `base_slot`; the ring holds every row the tile reads, so one wrap.
                let mut lines: [[&[u8]; 2]; R] = [[&[]; 2]; R];
                for (r, line) in lines.iter_mut().enumerate() {
                    let at = self.base_slot + r * sh + i;
                    let slot = if at >= self.ring.slots {
                        at - self.ring.slots
                    } else {
                        at
                    };
                    for (q, phase) in line.iter_mut().enumerate().take(sw) {
                        let start = self.ring.at(c, slot, q, sw) + ow * 4;
                        *phase = self
                            .scratch
                            .get(start..start + reach)
                            .ok_or(GraphKernelRefusal::Shortfall)?;
                    }
                }
                for j in 0..kw {
                    let (q, shift) = (j % sw, j / sw);
                    let mut xv = [[zero; V]; R];
                    for (line, values) in lines.iter().zip(xv.iter_mut()) {
                        let phase = line[q];
                        for (v, value) in values.iter_mut().enumerate() {
                            *value = phase
                                .get((shift + v * L::N) * 4..)
                                .and_then(|b| l.load(b))
                                .ok_or(GraphKernelRefusal::Shortfall)?;
                        }
                    }
                    let tap = (i * kw + j) * MB;
                    let w = wc.get(tap..tap + MB).ok_or(GraphKernelRefusal::Shortfall)?;
                    for (channel_acc, w) in acc.iter_mut().zip(w) {
                        let w = l.splat(f32::from_le_bytes(*w));
                        for (row_acc, values) in channel_acc.iter_mut().zip(&xv) {
                            for (a, x) in row_acc.iter_mut().zip(values) {
                                *a = l.add(*a, l.mul(*x, w));
                            }
                        }
                    }
                }
            }
        }
        for (lane, (channel_acc, plane)) in
            acc.iter().zip(outs.iter_mut()).enumerate().take(self.rows)
        {
            for (r, row_acc) in channel_acc.iter().enumerate() {
                if oh + r >= self.row_end {
                    break;
                }
                let base = ((oh + r - self.row0) * s.out_width) * 4;
                for (v, value) in row_acc.iter().enumerate() {
                    let column = ow + v * L::N;
                    let lanes = s.out_width.saturating_sub(column).min(L::N);
                    if lanes == 0 {
                        break;
                    }
                    let value = if s.has_bias {
                        l.add(*value, l.splat(self.bias[lane]))
                    } else {
                        *value
                    };
                    let slot = plane
                        .get_mut(base + column * 4..)
                        .ok_or(GraphKernelRefusal::Shortfall)?;
                    store_count(l, value, slot, lanes)?;
                }
            }
        }
        Ok(())
    }

    /// The `R` output rows from `oh`: tiles of `R × V`, then the columns left over in tiles of
    /// `1 × 2` (when `R` is 1) and `R × 1`.
    #[inline(always)]
    fn rows<
        L: Lanes,
        const MB: usize,
        const R: usize,
        const V: usize,
        const KH: usize,
        const KW: usize,
        const SW: usize,
    >(
        &self,
        l: L,
        outs: &mut [&mut [u8]; MB],
        oh: usize,
    ) -> GraphKernelResult {
        let vectors = self.shape.out_width.div_ceil(L::N);
        let mut v = 0;
        while v + V <= vectors {
            self.run::<L, MB, R, V, KH, KW, SW>(l, outs, oh, v * L::N)?;
            v += V;
        }
        if R == 1 {
            while v + 2 <= vectors {
                self.run::<L, MB, 1, 2, KH, KW, SW>(l, outs, oh, v * L::N)?;
                v += 2;
            }
        }
        while v < vectors {
            self.run::<L, MB, R, 1, KH, KW, SW>(l, outs, oh, v * L::N)?;
            v += 1;
        }
        Ok(())
    }
}

impl DirectBand<'_, '_> {
    #[inline(always)]
    fn sweep<
        L: Lanes,
        const MB: usize,
        const R: usize,
        const V: usize,
        const KH: usize,
        const KW: usize,
        const SW: usize,
    >(
        self,
        l: L,
    ) -> GraphKernelResult {
        let s = self.shape;
        let [kh, kw] = s.kernel;
        let [sh, sw] = s.strides;
        if s.block() != MB
            || s.groups == 0
            || kh == 0
            || kw == 0
            || sh == 0
            || known(KH, kh) != kh
            || known(KW, kw) != kw
            || known(SW, sw) != sw
        {
            return Err(GraphKernelRefusal::Shortfall);
        }
        let cg = s.group_channels();
        let need = direct_scratch_bytes(cg, s.kernel, s.strides, s.out_width)
            .ok_or(GraphKernelRefusal::Shortfall)?;
        let scratch = self
            .scratch
            .get_mut(..need)
            .ok_or(GraphKernelRefusal::Shortfall)?;
        let per_group = s.per_group();
        let taps = s.taps();
        let blocks = per_group.div_ceil(MB);
        let weights_len = s.groups * blocks * taps * MB * 4;
        let (weights, bias) = self
            .packed
            .split_at_checked(weights_len)
            .ok_or(GraphKernelRefusal::Shortfall)?;
        let plane = s.height * s.width * 4;
        let x_item = s.channels * plane;
        let (pt, pl) = (s.pads[0] as isize, s.pads[1]);
        let rows = row_span(self.out, s.out_width * 4, s.out_height)?;
        let planes = self.out.planes();
        let m_all = s.outputs;
        if m_all == 0 || planes.end > s.batch * m_all || per_group == 0 {
            return Err(GraphKernelRefusal::Shortfall);
        }
        let mut at = planes.start;
        while at < planes.end {
            let n = at / m_all;
            let item_end = ((n + 1) * m_all).min(planes.end);
            let (first_m, last_m) = (at - n * m_all, item_end - n * m_all);
            let x = self
                .x
                .get(n * x_item..(n + 1) * x_item)
                .ok_or(GraphKernelRefusal::Shortfall)?;
            for group in first_m / per_group..last_m.div_ceil(per_group) {
                // The cell's channels of this group, in whole packed blocks.
                let low = first_m.max(group * per_group) - group * per_group;
                let high = last_m.min((group + 1) * per_group) - group * per_group;
                if !low.is_multiple_of(MB) {
                    return Err(GraphKernelRefusal::Misaligned);
                }
                let mut ring = Ring::new(ring_rows(kh, sh), phase_len(s.out_width, kw, sw));
                for oh in (rows.start..rows.end).step_by(R) {
                    // Stage the input rows these output rows read that the ring does not hold
                    // (the band's first tile stages its halo above the band too).
                    let first_row = (oh * sh) as isize - pt;
                    let last_row = ((oh + R - 1) * sh + kh - 1) as isize - pt;
                    for r in first_row..=last_row {
                        let slot = ring.slot(r);
                        if ring.held[slot] == Some(r) {
                            continue;
                        }
                        for c in 0..cg {
                            let channel = group * cg + c;
                            let source = x
                                .get(channel * plane..(channel + 1) * plane)
                                .ok_or(GraphKernelRefusal::Shortfall)?;
                            let at = ring.at(c, slot, 0, sw);
                            let target = scratch
                                .get_mut(at..at + sw * ring.phase * 4)
                                .ok_or(GraphKernelRefusal::Shortfall)?;
                            stage(l, source, r, s.height, s.width, sw, pl, ring.phase, target)?;
                        }
                        ring.held[slot] = Some(r);
                    }
                    for block in low / MB..high.div_ceil(MB) {
                        let at = ((group * blocks + block) * taps * MB) * 4;
                        let w = weights
                            .get(at..at + taps * MB * 4)
                            .ok_or(GraphKernelRefusal::Shortfall)?
                            .as_chunks::<4>()
                            .0;
                        let first = block * MB;
                        let count = (high - first).min(MB);
                        let mut b = [0.0_f32; DIRECT_BLOCK];
                        if s.has_bias {
                            for (lane, slot) in b.iter_mut().enumerate().take(count) {
                                *slot = read_f32(bias, group * per_group + first + lane)?;
                            }
                        }
                        let tile = DirectTile {
                            scratch,
                            ring: &ring,
                            w,
                            shape: s,
                            rows: count,
                            bias: b,
                            base_slot: ring.slot(first_row),
                            row0: rows.start,
                            row_end: rows.end,
                        };
                        let mut outs = self
                            .out
                            .planes_mut::<MB>(n * m_all + group * per_group + first, count)
                            .ok_or(GraphKernelRefusal::Shortfall)?;
                        tile.rows::<L, MB, R, V, KH, KW, SW>(l, &mut outs, oh)?;
                    }
                }
            }
            at = item_end;
        }
        Ok(())
    }
}

/// One direct convolution compiled for one tile shape — `MB` channels × `R` rows × `V` vectors —
/// and one kernel shape (`KH × KW` at column stride `SW`, 0 for "the shape's"): each its own
/// dispatch entry, so the compiler keeps a tile's accumulators in registers.
struct DirectRun<
    'a,
    'c,
    const MB: usize,
    const R: usize,
    const V: usize,
    const KH: usize,
    const KW: usize,
    const SW: usize,
>(DirectBand<'a, 'c>);

impl<
    const MB: usize,
    const R: usize,
    const V: usize,
    const KH: usize,
    const KW: usize,
    const SW: usize,
> SimdKernel for DirectRun<'_, '_, MB, R, V, KH, KW, SW>
{
    type Output = GraphKernelResult;

    fn scalar(self) -> GraphKernelResult {
        self.0.sweep::<Scalar, MB, R, V, KH, KW, SW>(Scalar)
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn avx2(self, token: Avx2) -> GraphKernelResult {
        self.0
            .sweep::<Avx2Lanes, MB, R, V, KH, KW, SW>(Avx2Lanes(token))
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn avx512(self, token: Avx512) -> GraphKernelResult {
        self.0
            .sweep::<Avx512Lanes, MB, R, V, KH, KW, SW>(Avx512Lanes(token))
    }

    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    fn neon(self, token: Neon) -> GraphKernelResult {
        self.0
            .sweep::<NeonLanes, MB, R, V, KH, KW, SW>(NeonLanes(token))
    }
}

/// Lanes of one value at `isa`'s level.
fn lanes_at(isa: Isa) -> usize {
    match isa.level() {
        tenta_cpu_simd::SimdLevel::Avx512 => 16,
        tenta_cpu_simd::SimdLevel::Avx2 => 8,
        tenta_cpu_simd::SimdLevel::Neon => 4,
        tenta_cpu_simd::SimdLevel::Scalar => 1,
    }
}

/// The tile for a kernel shape: one channel per block runs four independent vectors — along a
/// row, or over two or four rows when the row is narrow; eight channels per block run two vectors
/// along a row (one at AVX2, whose sixteen registers hold eight accumulators). `(R, V)`.
fn direct_tile(lanes: usize, shape: &DirectShape) -> (usize, usize) {
    if shape.block() == DIRECT_BLOCK {
        return if lanes == 8 { (1, 1) } else { (1, 2) };
    }
    match shape.out_width.div_ceil(lanes) {
        0 | 1 => (4, 1),
        2 | 3 => (2, 2),
        _ => (1, 4),
    }
}

fn direct_tiles<const KH: usize, const KW: usize, const SW: usize>(
    isa: Isa,
    kernel: DirectBand<'_, '_>,
) -> GraphKernelResult {
    match direct_tile(lanes_at(isa), &kernel.shape) {
        (1, 1) if kernel.shape.block() == DIRECT_BLOCK => {
            isa.dispatch(DirectRun::<DIRECT_BLOCK, 1, 1, KH, KW, SW>(kernel))
        }
        (1, 2) if kernel.shape.block() == DIRECT_BLOCK => {
            isa.dispatch(DirectRun::<DIRECT_BLOCK, 1, 2, KH, KW, SW>(kernel))
        }
        (4, 1) => isa.dispatch(DirectRun::<1, 4, 1, KH, KW, SW>(kernel)),
        (2, 2) => isa.dispatch(DirectRun::<1, 2, 2, KH, KW, SW>(kernel)),
        _ => isa.dispatch(DirectRun::<1, 1, 4, KH, KW, SW>(kernel)),
    }
}

/// How a direct convolution is cut for `wanted` cells at `isa`'s level: blocks of output channels
/// first (whole packed blocks, or whole groups when a group is not a multiple of its block; each
/// cell stages only its own channels and no halo), then bands of whole register-tile rows (each
/// band stages its own halo rows).
#[must_use]
pub(crate) fn direct_grid(isa: Isa, shape: &DirectShape, wanted: usize) -> Option<Grid> {
    let per_group = shape.per_group();
    let block = shape.block();
    let granule = if per_group.is_multiple_of(block) {
        block
    } else {
        per_group
    };
    let row_bytes = shape.out_width.checked_mul(4)?;
    grid_for(
        shape.batch.checked_mul(shape.outputs)?,
        shape.out_height.checked_mul(row_bytes)?,
        granule,
        direct_unit(isa, shape)?,
        wanted,
        false,
    )
}

/// The in-plane unit of a direct convolution's cut at `isa`'s level: one register tile of output
/// rows ([`direct_tile`]'s `R`), so a band's tiles start on the rows of the whole output's tiles.
fn direct_unit(isa: Isa, shape: &DirectShape) -> Option<usize> {
    let (tile_rows, _) = direct_tile(lanes_at(isa), shape);
    shape.out_width.checked_mul(4)?.checked_mul(tile_rows)
}

/// Runs one cell of a direct convolution at `isa`'s level.
///
/// # Errors
/// [`GraphKernelRefusal::Shortfall`] for a slice shorter than the shapes need or a column stride other
/// than 1 or 2; [`GraphKernelRefusal::Misaligned`] for a cell that splits a packed block or whose rows
/// are not cut on [`direct_grid`]'s register-tile rows.
pub(crate) fn direct_band(isa: Isa, kernel: DirectBand<'_, '_>) -> GraphKernelResult {
    if !matches!(kernel.shape.strides[1], 1 | 2) || kernel.shape.strides[0] == 0 {
        return Err(GraphKernelRefusal::Shortfall);
    }
    let s = &kernel.shape;
    let plane_bytes = s
        .out_height
        .checked_mul(s.out_width)
        .and_then(|p| p.checked_mul(4))
        .ok_or(GraphKernelRefusal::Shortfall)?;
    let unit = direct_unit(isa, s).ok_or(GraphKernelRefusal::Shortfall)?;
    // A zero-width output has no row to tile; its cells are empty.
    if plane_bytes > 0 {
        check_cut(&kernel.out.span(), unit, plane_bytes)?;
    }
    match (kernel.shape.kernel, kernel.shape.strides[1]) {
        ([3, 3], 1) => direct_tiles::<3, 3, 1>(isa, kernel),
        ([3, 3], 2) => direct_tiles::<3, 3, 2>(isa, kernel),
        _ => direct_tiles::<0, 0, 0>(isa, kernel),
    }
}

#[cfg(test)]
/// Runs a direct convolution over its whole output at `isa`'s level.
///
/// # Errors
/// A slice shorter than the shapes need, or a column stride other than 1 or 2.
pub(crate) fn direct(isa: Isa, kernel: Direct<'_>) -> GraphKernelResult {
    let Direct {
        x,
        out,
        packed,
        scratch,
        shape,
    } = kernel;
    let planes = shape
        .batch
        .checked_mul(shape.outputs)
        .ok_or(GraphKernelRefusal::Shortfall)?;
    let plane_bytes = shape
        .out_height
        .checked_mul(shape.out_width)
        .and_then(|p| p.checked_mul(4))
        .ok_or(GraphKernelRefusal::Shortfall)?;
    whole(out, planes, plane_bytes, |cell| {
        direct_band(
            isa,
            DirectBand {
                x,
                out: cell,
                packed,
                scratch,
                shape,
            },
        )
    })
}

// ---- MaxPool ------------------------------------------------------------------------------------

#[cfg(test)]
/// MaxPool-11 over `planes` planes: per output element `best = −∞`, the window row-major with the
/// padding skipped, `best` takes `v` only when `v > best` (the first of equal values and its sign
/// of zero win), and any NaN makes the result the canonical NaN. A padding column reads as `−∞`,
/// which never wins, so it is skipped exactly; a padding row is skipped.
pub(crate) struct MaxPool<'a> {
    pub(crate) x: &'a [u8],
    pub(crate) out: &'a mut [u8],
    pub(crate) shape: PoolShape,
}

/// The shape of a MaxPool: `planes` planes of `height × width`, a column stride of 1 or 2.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PoolShape {
    pub(crate) planes: usize,
    pub(crate) height: usize,
    pub(crate) width: usize,
    pub(crate) out_height: usize,
    pub(crate) out_width: usize,
    pub(crate) kernel: [usize; 2],
    pub(crate) strides: [usize; 2],
    /// `[top, left]`.
    pub(crate) pads: [usize; 2],
}

/// A MaxPool writing one cell of its output: any block of planes × a band of output rows (it
/// starts on a row).
pub(crate) struct MaxPoolBand<'a, 'c> {
    pub(crate) x: &'a [u8],
    pub(crate) out: &'a mut Cell<'c>,
    pub(crate) shape: PoolShape,
}

impl MaxPoolBand<'_, '_> {
    #[inline(always)]
    fn body<L: Lanes>(self, l: L) -> GraphKernelResult {
        let shape = self.shape;
        let plane_in = shape.height * shape.width * 4;
        let rows = row_span(self.out, shape.out_width * 4, shape.out_height)?;
        let planes = self.out.planes();
        if planes.end > shape.planes {
            return Err(GraphKernelRefusal::Shortfall);
        }
        for p in planes {
            let x = self
                .x
                .get(p * plane_in..(p + 1) * plane_in)
                .ok_or(GraphKernelRefusal::Shortfall)?;
            let out = self.out.plane_mut(p).ok_or(GraphKernelRefusal::Shortfall)?;
            match (shape.kernel, shape.strides[1]) {
                ([2, 2], 2) => shape.at_shape::<L, 2, 2, 2>(l, x, out, &rows)?,
                ([3, 3], 1) => shape.at_shape::<L, 3, 3, 1>(l, x, out, &rows)?,
                _ => shape.at_shape::<L, 0, 0, 0>(l, x, out, &rows)?,
            }
        }
        Ok(())
    }
}

/// The output rows per MaxPool register tile at a level of `lanes` lanes.
const fn pool_tile_rows(lanes: usize, out_width: usize) -> usize {
    match out_width.div_ceil(lanes) {
        0 | 1 => 4,
        2 | 3 => 2,
        _ => 1,
    }
}

/// How a MaxPool is cut for `wanted` cells at `isa`'s level: blocks of planes first, then bands of
/// whole register-tile rows.
#[must_use]
pub(crate) fn maxpool_grid(isa: Isa, shape: &PoolShape, wanted: usize) -> Option<Grid> {
    let row_bytes = shape.out_width.checked_mul(4)?;
    grid_for(
        shape.planes,
        shape.out_height.checked_mul(row_bytes)?,
        1,
        maxpool_unit(isa, shape)?,
        wanted,
        false,
    )
}

/// The in-plane unit of a MaxPool's cut at `isa`'s level: one register tile of output rows
/// ([`pool_tile_rows`]). The level's lanes give at least as many tile rows as any narrower body's
/// (each a power of two up to four), so the unit is whole tiles of whichever body runs.
fn maxpool_unit(isa: Isa, shape: &PoolShape) -> Option<usize> {
    shape
        .out_width
        .checked_mul(4)?
        .checked_mul(pool_tile_rows(lanes_at(isa), shape.out_width))
}

impl PoolShape {
    /// Tiles of `R` output rows × `V` vectors, chosen from the output width as the direct
    /// convolution's one-channel tiles are.
    #[inline(always)]
    fn at_shape<L: Lanes, const KH: usize, const KW: usize, const SW: usize>(
        &self,
        l: L,
        x: &[u8],
        out: &mut [u8],
        rows: &std::ops::Range<usize>,
    ) -> GraphKernelResult {
        match pool_tile_rows(L::N, self.out_width) {
            4 => self.sweep::<L, 4, 1, KH, KW, SW>(l, x, out, rows),
            2 => self.sweep::<L, 2, 2, KH, KW, SW>(l, x, out, rows),
            _ => self.sweep::<L, 1, 4, KH, KW, SW>(l, x, out, rows),
        }
    }

    #[inline(always)]
    fn sweep<
        L: Lanes,
        const R: usize,
        const V: usize,
        const KH: usize,
        const KW: usize,
        const SW: usize,
    >(
        &self,
        l: L,
        x: &[u8],
        out: &mut [u8],
        rows: &std::ops::Range<usize>,
    ) -> GraphKernelResult {
        let vectors = self.out_width.div_ceil(L::N);
        for oh in (rows.start..rows.end).step_by(R) {
            let mut v = 0;
            while v + V <= vectors {
                self.window::<L, R, V, KH, KW, SW>(l, x, out, rows, oh, v * L::N)?;
                v += V;
            }
            if R == 1 {
                while v + 2 <= vectors {
                    self.window::<L, 1, 2, KH, KW, SW>(l, x, out, rows, oh, v * L::N)?;
                    v += 2;
                }
            }
            while v < vectors {
                self.window::<L, R, 1, KH, KW, SW>(l, x, out, rows, oh, v * L::N)?;
                v += 1;
            }
        }
        Ok(())
    }

    /// A tile whose every column read is inside the rows takes plain loads; one at a row's edge
    /// takes window loads that read `−∞` outside it.
    #[inline(always)]
    fn window<
        L: Lanes,
        const R: usize,
        const V: usize,
        const KH: usize,
        const KW: usize,
        const SW: usize,
    >(
        &self,
        l: L,
        x: &[u8],
        out: &mut [u8],
        rows: &std::ops::Range<usize>,
        oh: usize,
        ow: usize,
    ) -> GraphKernelResult {
        let (kw, sw) = (known(KW, self.kernel[1]), known(SW, self.strides[1]));
        let inside = columns_inside::<V>(L::N, ow, kw, sw, self.pads[1], self.width);
        if inside.iter().all(|inside| *inside) {
            self.pool::<L, R, V, KH, KW, SW, true>(l, x, out, rows, oh, ow)
        } else {
            self.pool::<L, R, V, KH, KW, SW, false>(l, x, out, rows, oh, ow)
        }
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn pool<
        L: Lanes,
        const R: usize,
        const V: usize,
        const KH: usize,
        const KW: usize,
        const SW: usize,
        const INSIDE: bool,
    >(
        &self,
        l: L,
        x: &[u8],
        out: &mut [u8],
        rows: &std::ops::Range<usize>,
        oh: usize,
        ow: usize,
    ) -> GraphKernelResult {
        let (kh, kw, sw) = (
            known(KH, self.kernel[0]),
            known(KW, self.kernel[1]),
            known(SW, self.strides[1]),
        );
        let sh = self.strides[0];
        let [pt, pl] = self.pads;
        let row_bytes = self.width * 4;
        let zero = l.splat(0.0);
        let mut best = [[l.splat(f32::NEG_INFINITY); V]; R];
        let mut nan = [[l.unordered(zero, zero); V]; R];
        for i in 0..kh {
            for (r, (best, nan)) in best.iter_mut().zip(nan.iter_mut()).enumerate() {
                let input = ((oh + r) * sh + i) as isize - pt as isize;
                // A padding row is skipped, as the contract says.
                let Some(row) = usize::try_from(input)
                    .ok()
                    .filter(|input| *input < self.height)
                    .and_then(|input| x.get(input * row_bytes..(input + 1) * row_bytes))
                else {
                    continue;
                };
                for j in 0..kw {
                    for (v, (b, n)) in best.iter_mut().zip(nan.iter_mut()).enumerate() {
                        let value = if INSIDE {
                            let start = (ow + v * L::N) * sw + j - pl;
                            load_inside(l, row, start, sw).ok_or(GraphKernelRefusal::Shortfall)?
                        } else {
                            let start = ((ow + v * L::N) * sw + j) as isize - pl as isize;
                            load_row(l, Some(row), start, sw, f32::NEG_INFINITY)
                        };
                        *b = l.max(value, *b);
                        *n = l.or(*n, l.unordered(value, value));
                    }
                }
            }
        }
        let canonical = l.splat(f32::NAN);
        for (r, (best, nan)) in best.iter().zip(&nan).enumerate() {
            if oh + r >= rows.end {
                break;
            }
            let base = ((oh + r - rows.start) * self.out_width) * 4;
            for (v, (b, n)) in best.iter().zip(nan).enumerate() {
                let column = ow + v * L::N;
                let lanes = self.out_width.saturating_sub(column).min(L::N);
                if lanes == 0 {
                    break;
                }
                let value = l.select(*n, canonical, *b);
                let slot = out
                    .get_mut(base + column * 4..)
                    .ok_or(GraphKernelRefusal::Shortfall)?;
                store_count(l, value, slot, lanes)?;
            }
        }
        Ok(())
    }
}

impl SimdKernel for MaxPoolBand<'_, '_> {
    type Output = GraphKernelResult;

    fn scalar(self) -> GraphKernelResult {
        self.body(Scalar)
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn avx2(self, token: Avx2) -> GraphKernelResult {
        self.body(Avx2Lanes(token))
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn avx512(self, token: Avx512) -> GraphKernelResult {
        self.body(Avx512Lanes(token))
    }

    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    fn neon(self, token: Neon) -> GraphKernelResult {
        self.body(NeonLanes(token))
    }
}

/// Runs one cell of a MaxPool at `isa`'s level.
///
/// # Errors
/// [`GraphKernelRefusal::Shortfall`] for a slice shorter than the shapes need or a column stride other
/// than 1 or 2; [`GraphKernelRefusal::Misaligned`] for a cell whose rows are not cut on
/// [`maxpool_grid`]'s register-tile rows.
pub(crate) fn maxpool_band(isa: Isa, kernel: MaxPoolBand<'_, '_>) -> GraphKernelResult {
    if !matches!(kernel.shape.strides[1], 1 | 2) || kernel.shape.strides[0] == 0 {
        return Err(GraphKernelRefusal::Shortfall);
    }
    let s = &kernel.shape;
    let plane_bytes = s
        .out_height
        .checked_mul(s.out_width)
        .and_then(|p| p.checked_mul(4))
        .ok_or(GraphKernelRefusal::Shortfall)?;
    let unit = maxpool_unit(isa, s).ok_or(GraphKernelRefusal::Shortfall)?;
    if plane_bytes > 0 {
        check_cut(&kernel.out.span(), unit, plane_bytes)?;
    }
    isa.dispatch(kernel)
}

#[cfg(test)]
/// Runs a MaxPool over its whole output at `isa`'s level.
///
/// # Errors
/// A slice shorter than the shapes need, or a column stride other than 1 or 2.
pub(crate) fn maxpool(isa: Isa, kernel: MaxPool<'_>) -> GraphKernelResult {
    let MaxPool { x, out, shape } = kernel;
    let plane_bytes = shape
        .out_height
        .checked_mul(shape.out_width)
        .and_then(|p| p.checked_mul(4))
        .ok_or(GraphKernelRefusal::Shortfall)?;
    whole(out, shape.planes, plane_bytes, |cell| {
        maxpool_band(
            isa,
            MaxPoolBand {
                x,
                out: cell,
                shape,
            },
        )
    })
}

// ---- elementwise ----------------------------------------------------------------------------------

/// Relu-6 over `count` elements: `x` where `x > 0` or `x` is NaN (its bits kept), else `+0.0`.
pub(crate) struct Relu<'a> {
    pub(crate) x: &'a [u8],
    pub(crate) out: &'a mut [u8],
    pub(crate) count: usize,
}

impl Relu<'_> {
    #[inline(always)]
    fn body<L: Lanes>(self, l: L) -> GraphKernelResult {
        let bytes = self.count * 4;
        let x = self.x.get(..bytes).ok_or(GraphKernelRefusal::Shortfall)?;
        let out = self
            .out
            .get_mut(..bytes)
            .ok_or(GraphKernelRefusal::Shortfall)?;
        let zero = l.splat(0.0);
        let mut at = 0;
        while at + L::N * 4 <= bytes {
            let v = x
                .get(at..)
                .and_then(|b| l.load(b))
                .ok_or(GraphKernelRefusal::Shortfall)?;
            let r = l.select(l.gt_or_unordered(v, zero), v, zero);
            l.store(r, out.get_mut(at..).ok_or(GraphKernelRefusal::Shortfall)?)
                .ok_or(GraphKernelRefusal::Shortfall)?;
            at += L::N * 4;
        }
        if at < bytes {
            let rest = (bytes - at) / 4;
            let v = load_row(l, x.get(at..), 0, 1, 0.0);
            let r = l.select(l.gt_or_unordered(v, zero), v, zero);
            store_count(
                l,
                r,
                out.get_mut(at..).ok_or(GraphKernelRefusal::Shortfall)?,
                rest,
            )?;
        }
        Ok(())
    }
}

impl SimdKernel for Relu<'_> {
    type Output = GraphKernelResult;

    fn scalar(self) -> GraphKernelResult {
        self.body(Scalar)
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn avx2(self, token: Avx2) -> GraphKernelResult {
        self.body(Avx2Lanes(token))
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn avx512(self, token: Avx512) -> GraphKernelResult {
        self.body(Avx512Lanes(token))
    }

    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    fn neon(self, token: Neon) -> GraphKernelResult {
        self.body(NeonLanes(token))
    }
}

/// Runs a Relu at `isa`'s level.
///
/// # Errors
/// A slice shorter than `count` elements.
pub(crate) fn relu(isa: Isa, kernel: Relu<'_>) -> GraphKernelResult {
    isa.dispatch(kernel)
}

/// Add-7 on f32 operands of the result's own shape: `out = a + b`, one rounding, `a` first.
pub(crate) struct AddSame<'a> {
    pub(crate) a: &'a [u8],
    pub(crate) b: &'a [u8],
    pub(crate) out: &'a mut [u8],
    pub(crate) count: usize,
}

impl AddSame<'_> {
    #[inline(always)]
    fn body<L: Lanes>(self, l: L) -> GraphKernelResult {
        let bytes = self.count * 4;
        let a = self.a.get(..bytes).ok_or(GraphKernelRefusal::Shortfall)?;
        let b = self.b.get(..bytes).ok_or(GraphKernelRefusal::Shortfall)?;
        let out = self
            .out
            .get_mut(..bytes)
            .ok_or(GraphKernelRefusal::Shortfall)?;
        let mut at = 0;
        while at + L::N * 4 <= bytes {
            let x = a
                .get(at..)
                .and_then(|v| l.load(v))
                .ok_or(GraphKernelRefusal::Shortfall)?;
            let y = b
                .get(at..)
                .and_then(|v| l.load(v))
                .ok_or(GraphKernelRefusal::Shortfall)?;
            l.store(
                l.add(x, y),
                out.get_mut(at..).ok_or(GraphKernelRefusal::Shortfall)?,
            )
            .ok_or(GraphKernelRefusal::Shortfall)?;
            at += L::N * 4;
        }
        if at < bytes {
            let rest = (bytes - at) / 4;
            let x = load_row(l, a.get(at..), 0, 1, 0.0);
            let y = load_row(l, b.get(at..), 0, 1, 0.0);
            store_count(
                l,
                l.add(x, y),
                out.get_mut(at..).ok_or(GraphKernelRefusal::Shortfall)?,
                rest,
            )?;
        }
        Ok(())
    }
}

impl SimdKernel for AddSame<'_> {
    type Output = GraphKernelResult;

    fn scalar(self) -> GraphKernelResult {
        self.body(Scalar)
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn avx2(self, token: Avx2) -> GraphKernelResult {
        self.body(Avx2Lanes(token))
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn avx512(self, token: Avx512) -> GraphKernelResult {
        self.body(Avx512Lanes(token))
    }

    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    fn neon(self, token: Neon) -> GraphKernelResult {
        self.body(NeonLanes(token))
    }
}

/// Runs a same-shape f32 Add at `isa`'s level.
///
/// # Errors
/// A slice shorter than `count` elements.
pub(crate) fn add_same(isa: Isa, kernel: AddSame<'_>) -> GraphKernelResult {
    isa.dispatch(kernel)
}

// ---- Resize -------------------------------------------------------------------------------------

/// The most columns one stack index map covers; a wider row is mapped in pieces.
const RESIZE_MAP: usize = 512;

/// Resize-11 (nearest, asymmetric, floor) for any element width, as
/// [`crate::graph_kernels::resize_nearest`] defines it, with the binary64 index formula evaluated
/// once per row for the leading axes and once per column piece for the last axis instead of once
/// per element and axis; an output row that maps to the same source row as the one before it is a
/// copy of that row.
///
/// # Errors
/// A slice shorter than the shapes need.
pub(crate) fn resize_nearest(
    x: &[u8],
    xd: crate::graph_kernels::Dims,
    scales: &[u32],
    width: usize,
    out: &mut [u8],
    od: crate::graph_kernels::Dims,
) -> GraphKernelResult {
    let Some((rows, _)) = resize_rows(od, width) else {
        return copy_bytes(x, 0, out, 0, width);
    };
    resize_nearest_rows(x, xd, scales, width, out, od, 0..rows)
}

/// A Resize's output as rows: `(rows, row_bytes)`, every axis but the last making the rows; `None`
/// for a scalar.
#[must_use]
pub(crate) fn resize_rows(od: crate::graph_kernels::Dims, width: usize) -> Option<(usize, usize)> {
    let last = od.rank.checked_sub(1)?;
    let extent = |axis: usize| -> usize {
        usize::try_from(od.extent.get(axis).copied().unwrap_or(1)).unwrap_or(usize::MAX)
    };
    let rows = (0..last).try_fold(1_usize, |rows, axis| rows.checked_mul(extent(axis)))?;
    Some((rows, extent(last).checked_mul(width)?))
}

/// How a Resize is cut for `wanted` cells: bands of whole output rows of one plane.
#[must_use]
pub(crate) fn resize_grid(
    od: crate::graph_kernels::Dims,
    width: usize,
    wanted: usize,
) -> Option<Grid> {
    let (rows, row_bytes) = resize_rows(od, width)?;
    grid_for(1, rows.checked_mul(row_bytes)?, 1, row_bytes, wanted, true)
}

/// [`resize_nearest`] for output rows `rows` only, written to `out` (those rows' bytes): each
/// element's source index is the same formula, so any cut of the rows writes the same bytes.
///
/// # Errors
/// A slice shorter than the shapes need, or a scalar output.
#[allow(clippy::too_many_arguments)]
pub(crate) fn resize_nearest_rows(
    x: &[u8],
    xd: crate::graph_kernels::Dims,
    scales: &[u32],
    width: usize,
    out: &mut [u8],
    od: crate::graph_kernels::Dims,
    rows: std::ops::Range<usize>,
) -> GraphKernelResult {
    let rank = od.rank;
    let last = rank.checked_sub(1).ok_or(GraphKernelRefusal::Shortfall)?;
    let extent = |d: &crate::graph_kernels::Dims, axis: usize| -> usize {
        usize::try_from(d.extent.get(axis).copied().unwrap_or(1)).unwrap_or(usize::MAX)
    };
    let map = |axis: usize, i: usize| -> usize {
        let scale = f64::from(f32::from_bits(scales.get(axis).copied().unwrap_or(0)));
        #[allow(clippy::cast_precision_loss)]
        let position = (i as f64 / scale).floor();
        let limit = extent(&xd, axis).saturating_sub(1);
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let index = if position <= 0.0 {
            0
        } else if position >= limit as f64 {
            limit
        } else {
            position as usize
        };
        index
    };
    let mut in_strides = [0_usize; crate::graph_kernels::MAX_RANK];
    let mut step = 1_usize;
    for axis in (0..rank).rev() {
        in_strides[axis] = step;
        step = step.saturating_mul(extent(&xd, axis));
    }
    let columns = extent(&od, last);
    let row_bytes = columns * width;
    // The leading coordinates of the first row (mixed radix over the leading axes).
    let mut first_coord = [0_usize; crate::graph_kernels::MAX_RANK];
    let mut rest = rows.start;
    for axis in (0..last).rev() {
        let e = extent(&od, axis).max(1);
        first_coord[axis] = rest % e;
        rest /= e;
    }
    let mut column_map = [0_usize; RESIZE_MAP];
    for first in (0..columns).step_by(RESIZE_MAP) {
        let piece = (columns - first).min(RESIZE_MAP);
        for (k, slot) in column_map.iter_mut().enumerate().take(piece) {
            *slot = map(last, first + k) * in_strides[last];
        }
        let mut coord = first_coord;
        let mut previous: Option<(usize, usize)> = None;
        for row in 0..rows.len() {
            let mut base = 0_usize;
            for (axis, c) in coord.iter().enumerate().take(last) {
                base += map(axis, *c) * in_strides[axis];
            }
            let target = row * row_bytes + first * width;
            match previous {
                Some((source_base, source_target)) if source_base == base => {
                    let end = source_target + piece * width;
                    if end > out.len() || target + piece * width > out.len() {
                        return Err(GraphKernelRefusal::Shortfall);
                    }
                    out.copy_within(source_target..end, target);
                }
                _ if width == 4 => {
                    let target = out
                        .get_mut(target..target + piece * 4)
                        .ok_or(GraphKernelRefusal::Shortfall)?
                        .as_chunks_mut::<4>()
                        .0;
                    let source = x
                        .get(base * 4..)
                        .ok_or(GraphKernelRefusal::Shortfall)?
                        .as_chunks::<4>()
                        .0;
                    for (slot, at) in target.iter_mut().zip(&column_map) {
                        *slot = *source.get(*at).ok_or(GraphKernelRefusal::Shortfall)?;
                    }
                }
                _ => {
                    for (k, source) in column_map.iter().enumerate().take(piece) {
                        copy_bytes(x, base + source, out, row * columns + first + k, width)?;
                    }
                }
            }
            previous = Some((base, target));
            for axis in (0..last).rev() {
                coord[axis] += 1;
                if coord[axis] < extent(&od, axis) {
                    break;
                }
                coord[axis] = 0;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
/// Transpose-1 with `perm = [0, 2, 3, 1]` on 4-byte elements (NCHW to NHWC, the layout YuNet's
/// output ports take): `out[n, y, x, c] = x[n, c, y, x]`, an element move with no arithmetic.
///
/// # Errors
/// A slice shorter than the shapes need.
pub(crate) fn transpose_to_channels_last(
    x: &[u8],
    xd: crate::graph_kernels::Dims,
    out: &mut [u8],
) -> GraphKernelResult {
    let (batch, channels, plane) = transpose_extents(xd);
    let item = channels
        .checked_mul(plane)
        .ok_or(GraphKernelRefusal::Shortfall)?;
    let item_bytes = item.checked_mul(4).ok_or(GraphKernelRefusal::Shortfall)?;
    whole(out, batch, item_bytes, |cell| {
        transpose_to_channels_last_band(x, xd, cell)
    })
}

/// `(batch, channels, height · width)` of a rank-4 Transpose input.
fn transpose_extents(xd: crate::graph_kernels::Dims) -> (usize, usize, usize) {
    let extent = |axis: usize| -> usize {
        usize::try_from(xd.extent.get(axis).copied().unwrap_or(1)).unwrap_or(usize::MAX)
    };
    (extent(0), extent(1), extent(2).saturating_mul(extent(3)))
}

/// Pixels per in-plane unit of a channels-last Transpose grid.
const TRANSPOSE_UNIT_PIXELS: usize = 16;

/// How a channels-last Transpose is cut for `wanted` cells: bands of output pixels (each `C`
/// elements) of every batch item.
#[must_use]
pub(crate) fn transpose_grid(xd: crate::graph_kernels::Dims, wanted: usize) -> Option<Grid> {
    let (batch, channels, plane) = transpose_extents(xd);
    let pixel_bytes = channels.checked_mul(4)?;
    grid_for(
        batch,
        plane.checked_mul(pixel_bytes)?,
        1,
        pixel_bytes.checked_mul(TRANSPOSE_UNIT_PIXELS)?,
        wanted,
        true,
    )
}

/// One cell of [`transpose_to_channels_last`]: its batch items × a band of output pixels.
///
/// # Errors
/// A slice shorter than the shapes need, or a cell that does not start on a pixel.
pub(crate) fn transpose_to_channels_last_band(
    x: &[u8],
    xd: crate::graph_kernels::Dims,
    out: &mut Cell<'_>,
) -> GraphKernelResult {
    let (batch, channels, plane) = transpose_extents(xd);
    let item = channels * plane;
    let pixels = row_span(out, channels * 4, plane)?;
    let items = out.planes();
    if items.end > batch {
        return Err(GraphKernelRefusal::Shortfall);
    }
    for n in items {
        let from = x
            .get(n * item * 4..(n + 1) * item * 4)
            .ok_or(GraphKernelRefusal::Shortfall)?
            .as_chunks::<4>()
            .0;
        let to = out
            .plane_mut(n)
            .ok_or(GraphKernelRefusal::Shortfall)?
            .as_chunks_mut::<4>()
            .0;
        for (c, plane_values) in from.chunks(plane.max(1)).enumerate().take(channels) {
            let band = plane_values
                .get(pixels.clone())
                .ok_or(GraphKernelRefusal::Shortfall)?;
            for (p, value) in band.iter().enumerate() {
                *to.get_mut(p * channels + c)
                    .ok_or(GraphKernelRefusal::Shortfall)? = *value;
            }
        }
    }
    Ok(())
}

/// How an elementwise node of `count` `f32` (or `bytes` of any width) is cut for `wanted` cells:
/// bands of one plane, in units of 256 elements.
#[must_use]
pub(crate) fn elementwise_grid(bytes: usize, wanted: usize) -> Option<Grid> {
    grid_for(1, bytes, 1, ELEMENTWISE_UNIT, wanted, true)
}

/// How a MatMul of `rows` output rows of `n` elements is cut for `wanted` cells: blocks of four rows (the lane block), each cell
/// whole rows.
#[must_use]
pub(crate) fn matmul_grid(rows: usize, n: usize, wanted: usize) -> Option<Grid> {
    let row_bytes = n.checked_mul(4)?;
    if row_bytes == 0 {
        return None;
    }
    grid_for(
        rows,
        row_bytes,
        crate::graph_kernels::MM_ROWS,
        row_bytes,
        wanted,
        false,
    )
}

/// How a node of `rows` independent rows of `row_bytes` is cut for `wanted` cells: blocks of whole rows.
#[must_use]
pub(crate) fn rows_grid(rows: usize, row_bytes: usize, wanted: usize) -> Option<Grid> {
    if row_bytes == 0 {
        return None;
    }
    grid_for(rows, row_bytes, 1, row_bytes, wanted, false)
}

/// The in-plane unit of an elementwise cut: 256 `f32`, a multiple of every level's vector, so a
/// band's vectors start on the whole output's vectors and only the plane's end has a tail. The
/// executor refuses a band not cut on it ([`check_cut`]).
pub(crate) const ELEMENTWISE_UNIT: usize = 1024;

fn copy_bytes(
    from: &[u8],
    source: usize,
    to: &mut [u8],
    target: usize,
    width: usize,
) -> GraphKernelResult {
    let s = source * width;
    let t = target * width;
    let src = from
        .get(s..s + width)
        .ok_or(GraphKernelRefusal::Shortfall)?;
    to.get_mut(t..t + width)
        .ok_or(GraphKernelRefusal::Shortfall)?
        .copy_from_slice(src);
    Ok(())
}

#[cfg(test)]
#[path = "graph_simd_tests.rs"]
mod tests;
