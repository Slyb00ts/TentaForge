// =============================================================================
// File: product.rs
// Description: The product `P(W, q, d)` (§5 of the definition) of a plane in the `mxfp4-unit-r16` layout with a run of Q8B32 rows: the checked entries, the kernel the CPU's level selects at run time (or a named path, for the equality tests and the benchmark), and the scalar body on the layout.
// Example: product(Isa::detect(), &plane, &x.rows(0..4)?, &mut out)?; // out: 4 rows × plane.rows()
// =============================================================================

//! **The output.** A call computes, for every activation row `r` of the run and every plane row
//! of the groups it is given, `o = P(W_row, q_r, d_r)`, into `out` row-major by activation row:
//! `out[r · width + (row − first)]`, `width` the plane rows the groups cover. Every element is the
//! definition's function of its own weight row and its own activation row: no kernel lets a row's
//! bits depend on the run's size, on which other rows ride with it, on the groups a call is given
//! or on the path that computes it (`a_row_is_the_same_alone_and_in_any_batch`).
//!
//! **The kernels.** Each walks the plane one 272-byte tile (16 rows × 32 columns) at a time. The
//! integer of a tile's block is formed by four-byte dot products of decoded weights against the
//! activation's codes broadcast to every lane: `VPDPBUSD` (AVX-512 VNNI), `VPMADDUBSW` + `VPMADDWD`
//! (AVX-512, AVX2) or `SDOT` by element (NEON). The decoded weight is a byte table lookup of the
//! code: `w + 12` (in `0..=24`, unsigned) on x86, where the bias `12 · Σ q` is subtracted from the
//! dot, and `w` (signed) on NEON. The scale, the partial, the eight pieces and the tree are then the
//! definition's operations on sixteen (or four, or eight) rows at once. Activation rows are taken in
//! tiles of 8, 4, 2 or 1 per pass over the weights (AVX2 at most 4), the weights decoded once for all
//! of them and every row keeping its own integers, its own scales and its own pieces; the tile sizes
//! are only a schedule: each row's operations are the same in every tile.

use std::ops::Range;

use tenta_cpu_simd::{Isa, SimdKernel, SimdLevel};

use crate::activation::ActivationRows;
use crate::definition::{Pieces, block_integer, block_partial, tree, weight_scale};
use crate::layout::{CHUNK_BYTES, Mxfp4Plane, ROW_GROUP, TILE_BYTES, TILE_CODE_BYTES};
use crate::{BLOCK_LEN, CANONICAL_NAN, W4a8Error};

#[cfg(target_arch = "aarch64")]
mod neon;
#[cfg(target_arch = "x86_64")]
mod x86;

/// **The kernel a call runs.** [`KernelPath::Auto`] is the served choice (the CPU's best level, read at
/// run time); the others name one body, for the equality tests and the benchmark, and are refused
/// where the CPU lacks it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum KernelPath {
    /// The best body the CPU runs.
    Auto,
    /// The scalar body on the layout.
    Scalar,
    /// AVX2: `VPMADDUBSW` + `VPMADDWD` on `ymm`.
    Avx2,
    /// AVX-512 without VNNI: `VPMADDUBSW` + `VPMADDWD` on `zmm`.
    Avx512,
    /// AVX-512 VNNI: `VPDPBUSD` on `zmm`.
    Avx512Vnni,
    /// NEON with the byte dot product: `SDOT` by element.
    NeonDot,
}

impl KernelPath {
    /// Every named path, in the order the benchmark prints them.
    pub const ALL: [KernelPath; 6] = [
        KernelPath::Scalar,
        KernelPath::Avx2,
        KernelPath::Avx512,
        KernelPath::Avx512Vnni,
        KernelPath::NeonDot,
        KernelPath::Auto,
    ];

    /// A short stable name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            KernelPath::Auto => "auto",
            KernelPath::Scalar => "scalar",
            KernelPath::Avx2 => "avx2",
            KernelPath::Avx512 => "avx512",
            KernelPath::Avx512Vnni => "avx512-vnni",
            KernelPath::NeonDot => "neon-dot",
        }
    }

    /// Whether this CPU runs the path.
    #[must_use]
    pub fn available(self, isa: Isa) -> bool {
        match self {
            KernelPath::Auto | KernelPath::Scalar => true,
            KernelPath::Avx2 => isa.avx2().is_some(),
            KernelPath::Avx512 => isa.avx512().is_some(),
            KernelPath::Avx512Vnni => isa.avx512_vnni().is_some(),
            KernelPath::NeonDot => isa.neon_dot().is_some(),
        }
    }

    /// The path [`KernelPath::Auto`] runs on `isa`.
    #[must_use]
    pub fn resolved(self, isa: Isa) -> KernelPath {
        if self != KernelPath::Auto {
            return self;
        }
        if isa.avx512_vnni().is_some() {
            KernelPath::Avx512Vnni
        } else if isa.avx512().is_some() {
            KernelPath::Avx512
        } else if isa.avx2().is_some() {
            KernelPath::Avx2
        } else if isa.neon_dot().is_some() {
            KernelPath::NeonDot
        } else {
            KernelPath::Scalar
        }
    }
}

/// **`P(W, q, d)` of every row of `plane` for every row of `acts`** into `out`
/// (`acts.rows() × plane.rows()`, row-major by activation row), on the CPU's best kernel.
///
/// # Errors
///
/// An activation width that is not the plane's, or an output of the wrong length.
pub fn product(
    isa: Isa,
    plane: &Mxfp4Plane<'_>,
    acts: &ActivationRows<'_>,
    out: &mut [f32],
) -> Result<(), W4a8Error> {
    product_groups(isa, plane, acts, 0..plane.groups(), out)
}

/// **[`product`] for the row groups `groups`** (16 plane rows a group; the last may be short):
/// `out` is `acts.rows() × width`, `width` the plane rows the groups cover, so threads may split a
/// plane by groups into their own outputs.
///
/// # Errors
///
/// As [`product`], and an empty range or one past the plane's groups.
pub fn product_groups(
    isa: Isa,
    plane: &Mxfp4Plane<'_>,
    acts: &ActivationRows<'_>,
    groups: Range<usize>,
    out: &mut [f32],
) -> Result<(), W4a8Error> {
    product_on(isa, KernelPath::Auto, plane, acts, groups, out)
}

/// **[`product_groups`] on a named kernel** (the equality tests and the benchmark).
///
/// # Errors
///
/// As [`product_groups`], and a path this CPU does not run. Every entry also refuses a thread whose
/// floating-point mode flushes subnormals ([`crate::check_float_mode`]).
pub fn product_on(
    isa: Isa,
    path: KernelPath,
    plane: &Mxfp4Plane<'_>,
    acts: &ActivationRows<'_>,
    groups: Range<usize>,
    out: &mut [f32],
) -> Result<(), W4a8Error> {
    crate::check_float_mode()?;
    if acts.columns() != plane.columns() {
        return Err(W4a8Error::Shape {
            what: "an activation width that is not the plane's",
        });
    }
    if groups.is_empty() || groups.end > plane.groups() {
        return Err(W4a8Error::Shape {
            what: "row groups outside the plane",
        });
    }
    if !path.available(isa) {
        return Err(W4a8Error::Shape {
            what: "a kernel this CPU does not run",
        });
    }
    let first = groups.start * ROW_GROUP;
    let last = (groups.end * ROW_GROUP).min(plane.rows());
    let width = last - first;
    let needed = acts.rows().checked_mul(width).ok_or(W4a8Error::Overflow)?;
    if out.len() != needed {
        return Err(W4a8Error::Length {
            what: "the output",
            got: out.len(),
            needed,
        });
    }
    let call = Call {
        plane,
        acts,
        groups,
        first,
        last,
        width,
        pieces: Pieces::of(plane.blocks()),
    };
    match path.resolved(isa) {
        KernelPath::Scalar => scalar(&call, out),
        KernelPath::Avx2 => {
            if let Some(isa) = isa.restricted_to(SimdLevel::Avx2) {
                row_tiles::<false>(isa, &call, out, AVX2_WIDEST);
            }
        }
        KernelPath::Avx512 => row_tiles::<true>(isa, &call, out, WIDEST),
        KernelPath::Avx512Vnni | KernelPath::NeonDot | KernelPath::Auto => {
            row_tiles::<false>(isa, &call, out, WIDEST);
        }
    }
    Ok(())
}

/// The most activation rows a pass of the AVX-512 and NEON bodies takes.
const WIDEST: usize = 8;

/// The most a pass of the AVX2 body takes (its sixteen registers hold four rows' state beside the
/// decoded weights).
const AVX2_WIDEST: usize = 4;

/// The SIMD bodies: the activation rows in tiles of 8, 4, 2 or 1 (at most `widest`), each tile one
/// dispatch of its own entry. `PLAIN` keeps a VNNI CPU on the plain AVX-512 body (the equality
/// tests).
fn row_tiles<const PLAIN: bool>(isa: Isa, call: &Call<'_, '_>, out: &mut [f32], widest: usize) {
    let rows = call.acts.rows();
    let mut row0 = 0;
    while row0 < rows {
        let take = match (rows - row0).min(widest) {
            8.. => {
                isa.dispatch(Kernel::<8, PLAIN> {
                    call,
                    out: &mut *out,
                    row0,
                });
                8
            }
            4..=7 => {
                isa.dispatch(Kernel::<4, PLAIN> {
                    call,
                    out: &mut *out,
                    row0,
                });
                4
            }
            2 | 3 => {
                isa.dispatch(Kernel::<2, PLAIN> {
                    call,
                    out: &mut *out,
                    row0,
                });
                2
            }
            _ => {
                isa.dispatch(Kernel::<1, PLAIN> {
                    call,
                    out: &mut *out,
                    row0,
                });
                1
            }
        };
        row0 += take;
    }
}

/// One checked call: the plane, the rows, the groups and the pieces of the contraction.
pub(crate) struct Call<'c, 'a> {
    pub(crate) plane: &'c Mxfp4Plane<'a>,
    pub(crate) acts: &'c ActivationRows<'a>,
    pub(crate) groups: Range<usize>,
    /// The first plane row the groups cover.
    pub(crate) first: usize,
    /// One past the last plane row they cover.
    pub(crate) last: usize,
    /// `last - first`: the output's row stride.
    pub(crate) width: usize,
    pub(crate) pieces: Pieces,
}

/// The dispatched kernel: the `NR` activation rows from `row0`, `PLAIN` the plain AVX-512 body on
/// a VNNI CPU. (The scalar entry, which no checked path reaches from here, computes every row.)
struct Kernel<'c, 'a, 'o, const NR: usize, const PLAIN: bool> {
    call: &'c Call<'c, 'a>,
    out: &'o mut [f32],
    // Read by the SIMD bodies, which only x86_64 and aarch64 compile.
    #[cfg_attr(
        not(any(target_arch = "x86_64", target_arch = "aarch64")),
        allow(dead_code)
    )]
    row0: usize,
}

impl<const NR: usize, const PLAIN: bool> SimdKernel for Kernel<'_, '_, '_, NR, PLAIN> {
    type Output = ();

    #[inline(always)]
    fn scalar(self) {
        scalar(self.call, self.out);
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn avx2(self, token: tenta_cpu_simd::Avx2) {
        x86::avx2_rows::<NR>(token, self.call, self.row0, self.out);
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn avx512(self, token: tenta_cpu_simd::Avx512) {
        x86::avx512_rows::<_, NR>(token, token, self.call, self.row0, self.out);
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn avx512_vnni(self, token: tenta_cpu_simd::Avx512Vnni) {
        if PLAIN {
            x86::avx512_rows::<_, NR>(
                token.avx512(),
                token.avx512(),
                self.call,
                self.row0,
                self.out,
            );
        } else {
            x86::avx512_rows::<_, NR>(token.avx512(), token, self.call, self.row0, self.out);
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    fn neon_dot(self, token: tenta_cpu_simd::NeonDot) {
        // One row walks a tile whole, wider passes a quarter at a time for every row (both the
        // definition's bits, `neon.rs`).
        if NR == 1 {
            neon::neon_row(token, self.call, self.row0, self.out);
        } else {
            neon::neon_rows::<NR>(token, self.call, self.row0, self.out);
        }
    }
}

/// The weight plus 12 by code (the unsigned operand of the x86 dot products): `w + 12` for the
/// codes `0..16`.
#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
pub(crate) const BIASED_WEIGHTS: [u8; 16] =
    [12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0];

/// The weight by code (the signed operand of `SDOT`).
#[cfg(any(target_arch = "aarch64", test))]
pub(crate) const SIGNED_WEIGHTS: [i8; 16] =
    [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];

/// The bias the unsigned operand carries.
#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
pub(crate) const WEIGHT_BIAS: i32 = 12;

/// The 32 canonical codes of row `j` (`0..16`) of a tile.
#[inline(always)]
#[must_use]
pub(crate) fn tile_row_codes(tile: &[u8; TILE_BYTES], j: usize) -> [u8; BLOCK_LEN] {
    let mut codes = [0_u8; BLOCK_LEN];
    let (code_bytes, _) = tile.as_chunks::<CHUNK_BYTES>();
    let (groups, _) = codes.as_chunks_mut::<4>();
    for (c, chunk) in code_bytes
        .iter()
        .take(TILE_CODE_BYTES / CHUNK_BYTES)
        .enumerate()
    {
        let lane = chunk.get(4 * j..4 * j + 4).unwrap_or(&[0; 4]);
        if let Some(low) = groups.get_mut(2 * c) {
            for (code, byte) in low.iter_mut().zip(lane) {
                *code = byte & 15;
            }
        }
        if let Some(high) = groups.get_mut(2 * c + 1) {
            for (code, byte) in high.iter_mut().zip(lane) {
                *code = byte >> 4;
            }
        }
    }
    codes
}

/// The scalar body on the layout: the definition's block functions, row by row.
fn scalar(call: &Call<'_, '_>, out: &mut [f32]) {
    let plane = call.plane;
    let nan = f32::from_bits(CANONICAL_NAN);
    for (r, line) in out.chunks_exact_mut(call.width).enumerate() {
        let (q, d, _) = call.acts.row(r);
        let (q_blocks, _) = q.as_chunks::<BLOCK_LEN>();
        for (slot, row) in line.iter_mut().zip(call.first..call.last) {
            let (group, j) = (row / ROW_GROUP, row % ROW_GROUP);
            let tiles = plane.group_tiles(group);
            let mut sums = [0.0_f32; 8];
            for (sum, range) in sums.iter_mut().zip(call.pieces.ranges()) {
                let mut acc = 0.0_f32;
                for b in range {
                    let (Some(tile), Some(x), Some(scale)) =
                        (tiles.get(b), q_blocks.get(b), d.get(b))
                    else {
                        continue;
                    };
                    let codes = tile_row_codes(tile, j);
                    let e = tile.get(TILE_CODE_BYTES + j).copied().unwrap_or(255);
                    let s = weight_scale(e).unwrap_or(nan);
                    acc += block_partial(block_integer(&codes, x), *scale, s);
                }
                *sum = acc;
            }
            *slot = tree(&sums, call.pieces.count);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::definition::weight;

    #[test]
    fn the_tables_are_the_weights() {
        for code in 0..16_u8 {
            assert_eq!(
                i32::from(BIASED_WEIGHTS[usize::from(code)]),
                weight(code) + WEIGHT_BIAS
            );
            assert_eq!(i32::from(SIGNED_WEIGHTS[usize::from(code)]), weight(code));
        }
    }
}
