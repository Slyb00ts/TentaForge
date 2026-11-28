// =============================================================================
// File: x86.rs
// Description: The x86_64 bodies of the W4A8 product: AVX-512 with VNNI (`VPDPBUSD`) or without it (`VPMADDUBSW` + `VPADDW` + `VPMADDWD`) on 16 plane rows a `zmm`, and AVX2 a half group (8 plane rows, one `ymm`) at a time, each decoding a tile once for every activation row of the pass and then doing the definition's arithmetic after the exact integer for each row.
// Example: x86::avx512_rows::<_, 8>(token, vnni, &call, row0, out);
// =============================================================================

//! **One tile of work.** A pass takes `NR` activation rows (8, 4, 2 or 1; AVX2 at most 4) and one
//! row group (four groups interleaved a pass read four streams 21 KiB apart and ran 18 % slower from
//! DRAM at one row than one group a pass, TF-P02-138 F2a evidence). For each block of each piece it
//! loads the group's four 64-byte code chunks once, splits each byte into its two nibbles and looks
//! up `w + 12` (eight registers: the weights decoded once for every activation row of the pass), and
//! builds the sixteen scales `s = 2^(e − 128)` once, exactly from the E8M0 bytes (`e << 23` read as
//! binary32 is `2^(e − 127)` for `e ≥ 1`, halved exactly; `e = 0` is `2^-128` by a select). Then each
//! row takes its own block integer from the four-byte dot products against its codes broadcast to
//! the sixteen lanes (the low nibbles of chunk `c` against the row's codes `8c .. 8c + 4` of the
//! block, the high nibbles against `8c + 4 .. 8c + 8`, the layout of [`crate::layout`]), started
//! from `−12 · Σ q`, exact in any order: `VPDPBUSD` in two chains of four, or `VPMADDUBSW`s added in
//! 16 bits four at a time (at most `4 · 6,144 = 24,576`) and widened by one `VPMADDWD` per nibble.
//! The rest is the definition's for that row alone: `c = s · d`, `p = f32(I) · c`, the piece `+ p`
//! in ascending block order from `+0.0`, then the balanced tree and the canonical NaN. Rows of a
//! tile never meet.

use std::ops::Add;

use tenta_cpu_simd::x86::{F32x8, I8x32, I16x16, I32x8, I32x16};
use tenta_cpu_simd::x86_w4a8::U8x64;
use tenta_cpu_simd::{Avx2, Avx512, Avx512Vnni};

use super::{BIASED_WEIGHTS, Call, WEIGHT_BIAS};
use crate::definition::SCALE_OF_ZERO_BYTE;
use crate::layout::{CHUNK_BYTES, ROW_GROUP, TILE_BYTES};
use crate::{BLOCK_LEN, CANONICAL_NAN};

/// **The block integer of the rows of a pass** on sixteen plane rows: `VPDPBUSD` (VNNI) or
/// `VPMADDUBSW` + `VPADDW` + `VPMADDWD` (plain AVX-512). Each row's integer is
/// `Σ (w + 12)·q − 12·Σq`, started from `−12·Σq` and exact in any order.
pub(crate) trait Dot512: Copy {
    /// The integers of the `NR` rows of a block: `chunks` the group's four 64-byte code chunks of
    /// the block, `quads[r]` row `r`'s eight activation words of the block, `start[r]` `−12·Σq`
    /// broadcast.
    fn integers<const NR: usize>(
        self,
        t: Avx512,
        table: U8x64,
        chunks: &[[u8; CHUNK_BYTES]],
        quads: &[&[[i8; 4]]; NR],
        start: [I32x16; NR],
    ) -> [I32x16; NR];
}

impl Dot512 for Avx512 {
    /// The four chunks decoded first (eight registers), then each row's integer: four
    /// `VPMADDUBSW`s added in 16 bits per nibble and one `VPMADDWD` (`dot16_u8_i8`: `w + 12 ≤ 24`
    /// and `|q| ≤ 128`, so a 16-bit value is at most 24,576 and never saturates or wraps).
    // `chunks` holds four chunks and `quads[r]` eight words (the length checks of `tile512`).
    #[allow(clippy::indexing_slicing)]
    #[inline(always)]
    fn integers<const NR: usize>(
        self,
        t: Avx512,
        table: U8x64,
        chunks: &[[u8; CHUNK_BYTES]],
        quads: &[&[[i8; 4]]; NR],
        start: [I32x16; NR],
    ) -> [I32x16; NR] {
        let mut wl = [table; 4];
        let mut wh = [table; 4];
        for c in 0..4 {
            let (low, high) = t.u8x64_load(&chunks[c]).nibbles();
            wl[c] = low.lookup16(table);
            wh[c] = high.lookup16(table);
        }
        // Plain loops, no closure: a closure is a function of its own, compiled without the
        // caller's target features unless it is inlined.
        let mut integers = start;
        for r in 0..NR {
            let q = quads[r];
            let low = t.dot16_u8_i8(
                wl,
                [
                    t.i32x16_broadcast4(&q[0]),
                    t.i32x16_broadcast4(&q[2]),
                    t.i32x16_broadcast4(&q[4]),
                    t.i32x16_broadcast4(&q[6]),
                ],
            );
            let high = t.dot16_u8_i8(
                wh,
                [
                    t.i32x16_broadcast4(&q[1]),
                    t.i32x16_broadcast4(&q[3]),
                    t.i32x16_broadcast4(&q[5]),
                    t.i32x16_broadcast4(&q[7]),
                ],
            );
            integers[r] = integers[r] + low + high;
        }
        integers
    }
}

impl Dot512 for Avx512Vnni {
    /// A chunk at a time (loaded, split and looked up once), its two `VPDPBUSD`s for every row: two
    /// chains a row, the low nibbles from `−12·Σq` and the high ones from zero. (Decoding the four
    /// chunks first measured 6 % slower from DRAM at one row.)
    #[allow(clippy::indexing_slicing, clippy::needless_range_loop)]
    #[inline(always)]
    fn integers<const NR: usize>(
        self,
        t: Avx512,
        table: U8x64,
        chunks: &[[u8; CHUNK_BYTES]],
        quads: &[&[[i8; 4]]; NR],
        start: [I32x16; NR],
    ) -> [I32x16; NR] {
        let mut lo = start;
        let mut hi = [t.i32x16_splat(0); NR];
        for c in 0..4 {
            let (low, high) = t.u8x64_load(&chunks[c]).nibbles();
            let wl = low.lookup16(table);
            let wh = high.lookup16(table);
            for r in 0..NR {
                lo[r] = self.dot_accumulate(lo[r], wl, t.i32x16_broadcast4(&quads[r][2 * c]));
                hi[r] = self.dot_accumulate(hi[r], wh, t.i32x16_broadcast4(&quads[r][2 * c + 1]));
            }
        }
        for r in 0..NR {
            lo[r] = lo[r] + hi[r];
        }
        lo
    }
}

/// The balanced tree over `count` pieces (8, 4, 2 or 1), the definition's order.
#[inline(always)]
fn tree_of<T: Copy + Add<Output = T>>(s: &[T; 8], count: usize) -> T {
    let [s0, s1, s2, s3, s4, s5, s6, s7] = *s;
    match count {
        8 => ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7)),
        4 => (s0 + s1) + (s2 + s3),
        2 => s0 + s1,
        _ => s0,
    }
}

/// The AVX-512 body for the `NR` activation rows from `row0`, every row group of the call, one
/// group a pass. Each `NR` is its own dispatched entry ([`super::product_on`]), so the compiler
/// allocates each tile's registers alone (one function holding every tile shape measured 30 %
/// slower at four rows).
#[inline(always)]
pub(crate) fn avx512_rows<D: Dot512, const NR: usize>(
    t: Avx512,
    dot: D,
    call: &Call<'_, '_>,
    row0: usize,
    out: &mut [f32],
) {
    for group in call.groups.clone() {
        tile512::<D, NR>(t, dot, call, row0, group, out);
    }
}

/// One pass of `NR` activation rows over one row group: per block the group's four chunks are
/// loaded and decoded once and the sixteen scales built once ([`Dot512::integers`]), then each row
/// takes its integer, its `c = s · d`, its partial and its piece.
// Every index below is a loop variable under a const-generic array length or a block index the
// length checks at the top bound, so none can be out of range; the rows' arrays run in parallel,
// which is why the loops index rather than zip.
#[allow(clippy::indexing_slicing, clippy::needless_range_loop)]
#[inline(always)]
fn tile512<D: Dot512, const NR: usize>(
    t: Avx512,
    dot: D,
    call: &Call<'_, '_>,
    row0: usize,
    group: usize,
    out: &mut [f32],
) {
    let blocks = call.plane.blocks();
    let rows: [(&[i8], &[f32], &[i32]); NR] = std::array::from_fn(|r| call.acts.row(row0 + r));
    let tiles = call.plane.group_tiles(group);
    if rows
        .iter()
        .any(|(q, d, s)| q.len() != blocks * BLOCK_LEN || d.len() != blocks || s.len() != blocks)
        || tiles.len() != blocks
    {
        return;
    }
    let codes: [&[[i8; BLOCK_LEN]]; NR] =
        std::array::from_fn(|r| rows[r].0.as_chunks::<BLOCK_LEN>().0);

    let table = t.u8x64_table16(&BIASED_WEIGHTS);
    let zero_i = t.i32x16_splat(0);
    let zero_f = t.f32x16_splat(0.0);
    let half = t.f32x16_splat(0.5);
    let tiny = t.f32x16_splat(SCALE_OF_ZERO_BYTE);

    let mut sums = [[zero_f; 8]; NR];
    for (k, range) in call.pieces.ranges().enumerate() {
        let mut piece = [zero_f; NR];
        for b in range {
            let (chunks, _) = tiles[b].as_chunks::<CHUNK_BYTES>();
            let quads: [&[[i8; 4]]; NR] = std::array::from_fn(|r| codes[r][b].as_chunks::<4>().0);
            let mut start = [zero_i; NR];
            for r in 0..NR {
                start[r] = t.i32x16_splat(-WEIGHT_BIAS * rows[r].2[b]);
            }
            let integers = dot.integers::<NR>(t, table, chunks, &quads, start);
            // The scale bytes after the codes, in address order (reading the tile's last line first
            // measured 6 % slower from DRAM at one row).
            let (sixteens, _) = tiles[b].as_chunks::<ROW_GROUP>();
            let e = t.i32x16_widen_u8(&sixteens[TILE_BYTES / ROW_GROUP - 1]);
            let s = e
                .eq_mask(zero_i)
                .select(tiny, e.shift_left(23).as_f32_bits() * half);
            for r in 0..NR {
                let c = s * t.f32x16_splat(rows[r].1[b]);
                piece[r] = piece[r] + integers[r].to_f32() * c;
            }
        }
        for r in 0..NR {
            sums[r][k] = piece[r];
        }
    }
    let nan = t.f32x16_splat(f32::from_bits(CANONICAL_NAN));
    let row = group * ROW_GROUP;
    let len = ROW_GROUP.min(call.last - row);
    for r in 0..NR {
        let v = tree_of(&sums[r], call.pieces.count);
        let v = v.unordered(v).select(nan, v);
        let start = (row0 + r) * call.width + (row - call.first);
        if let Some(destination) = out.get_mut(start..start + len) {
            v.store_partial(destination);
        }
    }
}

/// The AVX2 body for the `NR` activation rows from `row0`, every row group of the call, one
/// group a pass (each `NR` its own dispatched entry, as [`avx512_rows`]). One or two rows take
/// [`tile256_walk`] (both halves of a group in one walk over its tiles, each product a
/// `VPMADDUBSW` and a `VPMADDWD`: the decode shared by two rows saves less than the 16-bit sums
/// cost, 3 to 5 % at one and two rows from DRAM and L3); four rows take [`tile256`], a half a walk
/// with 16-bit sums, so their state fits the registers. Every body adds the same exact integers.
#[inline(always)]
pub(crate) fn avx2_rows<const NR: usize>(
    t: Avx2,
    call: &Call<'_, '_>,
    row0: usize,
    out: &mut [f32],
) {
    for group in call.groups.clone() {
        if NR <= 2 {
            tile256_walk::<NR>(t, call, row0, group, out);
        } else {
            tile256::<NR>(t, call, row0, group, out);
        }
    }
}

/// One pass of `NR` (one or two) activation rows over one row group on AVX2, both halves of the
/// group (eight plane rows, one `ymm`, each) in one walk over its tiles: each chunk half decoded
/// once, each product one `VPMADDUBSW` and one `VPMADDWD` added into the row's 32-bit sums, the
/// bias taken at the end (`12·Σq`). The integers are exact, so the bits are the definition's.
// As `tile256`: every index is bounded by a const-generic length or the length checks at the top.
#[allow(clippy::indexing_slicing, clippy::needless_range_loop)]
#[inline(always)]
fn tile256_walk<const NR: usize>(
    t: Avx2,
    call: &Call<'_, '_>,
    row0: usize,
    group: usize,
    out: &mut [f32],
) {
    let blocks = call.plane.blocks();
    let rows: [(&[i8], &[f32], &[i32]); NR] = std::array::from_fn(|r| call.acts.row(row0 + r));
    let tiles = call.plane.group_tiles(group);
    if rows
        .iter()
        .any(|(q, d, s)| q.len() != blocks * BLOCK_LEN || d.len() != blocks || s.len() != blocks)
        || tiles.len() != blocks
    {
        return;
    }
    let codes: [&[[i8; BLOCK_LEN]]; NR] =
        std::array::from_fn(|r| rows[r].0.as_chunks::<BLOCK_LEN>().0);

    let table = t.u8x32_table16(&BIASED_WEIGHTS);
    let zero_i = t.i32x8_splat(0);
    let zero_f = t.f32x8_splat(0.0);
    let half = t.f32x8_splat(0.5);
    let tiny = t.f32x8_splat(SCALE_OF_ZERO_BYTE);

    let mut sums = [[[zero_f; 8]; 2]; NR];
    for (k, range) in call.pieces.ranges().enumerate() {
        let mut piece = [[zero_f; 2]; NR];
        for b in range {
            let quads: [&[[i8; 4]]; NR] = std::array::from_fn(|r| codes[r][b].as_chunks::<4>().0);
            let mut acc = [[zero_i; 2]; NR];
            let (chunks, _) = tiles[b].as_chunks::<CHUNK_BYTES>();
            for c in 0..4 {
                let (halves, _) = chunks[c].as_chunks::<32>();
                for h in 0..2 {
                    let (low, high) = t.u8x32_load(&halves[h]).nibbles();
                    let wl = low.lookup16(table);
                    let wh = high.lookup16(table);
                    for r in 0..NR {
                        let ql: I8x32 = t.i8x32_broadcast4(&quads[r][2 * c]);
                        let qh: I8x32 = t.i8x32_broadcast4(&quads[r][2 * c + 1]);
                        acc[r][h] = acc[r][h] + t.dot_u8_i8(wl, ql) + t.dot_u8_i8(wh, qh);
                    }
                }
            }
            let (sixteens, _) = tiles[b].as_chunks::<ROW_GROUP>();
            let (eights, _) = sixteens[TILE_BYTES / ROW_GROUP - 1].as_chunks::<8>();
            for h in 0..2 {
                let e: I32x8 = t.i32x8_widen_u8(&eights[h]);
                let s: F32x8 = e
                    .eq_mask(zero_i)
                    .select(tiny, e.shift_left(23).as_f32_bits() * half);
                for r in 0..NR {
                    let bias = t.i32x8_splat(WEIGHT_BIAS * rows[r].2[b]);
                    let integer = acc[r][h] - bias;
                    let c = s * t.f32x8_splat(rows[r].1[b]);
                    piece[r][h] = piece[r][h] + integer.to_f32() * c;
                }
            }
        }
        for r in 0..NR {
            for h in 0..2 {
                sums[r][h][k] = piece[r][h];
            }
        }
    }
    let nan = t.f32x8_splat(f32::from_bits(CANONICAL_NAN));
    for r in 0..NR {
        for h in 0..2 {
            let v = tree_of(&sums[r][h], call.pieces.count);
            let v = v.unordered(v).select(nan, v);
            let row = group * ROW_GROUP + 8 * h;
            if row >= call.last {
                continue;
            }
            let start = (row0 + r) * call.width + (row - call.first);
            let len = 8.min(call.last - row);
            if let Some(destination) = out.get_mut(start..start + len) {
                v.store_partial(destination);
            }
        }
    }
}

/// One pass of `NR` (four) activation rows over one row group on AVX2, a half of the group (eight
/// plane rows, one `ymm`) a walk over its tiles: per block a half's four chunk halves are
/// decoded once, then each row's integer is four `VPMADDUBSW`s added in 16 bits per nibble (at most
/// `4 · 6,144 = 24,576`, exact) and one `VPMADDWD` each, started from `−12·Σq`, and the rest is the
/// definition's. The halves never meet, so the bits are those of the whole group at once.
// As `tile512`: every index is bounded by a const-generic length or the length checks at the top.
#[allow(clippy::indexing_slicing, clippy::needless_range_loop)]
#[inline(always)]
fn tile256<const NR: usize>(
    t: Avx2,
    call: &Call<'_, '_>,
    row0: usize,
    group: usize,
    out: &mut [f32],
) {
    let blocks = call.plane.blocks();
    let rows: [(&[i8], &[f32], &[i32]); NR] = std::array::from_fn(|r| call.acts.row(row0 + r));
    let tiles = call.plane.group_tiles(group);
    if rows
        .iter()
        .any(|(q, d, s)| q.len() != blocks * BLOCK_LEN || d.len() != blocks || s.len() != blocks)
        || tiles.len() != blocks
    {
        return;
    }
    let codes: [&[[i8; BLOCK_LEN]]; NR] =
        std::array::from_fn(|r| rows[r].0.as_chunks::<BLOCK_LEN>().0);

    let table = t.u8x32_table16(&BIASED_WEIGHTS);
    let ones = t.i16x16_load(&[1; 16]);
    let zero_i = t.i32x8_splat(0);
    let zero_f = t.f32x8_splat(0.0);
    let half = t.f32x8_splat(0.5);
    let tiny = t.f32x8_splat(SCALE_OF_ZERO_BYTE);
    let nan = t.f32x8_splat(f32::from_bits(CANONICAL_NAN));

    for walk in 0..2 {
        let first_row = group * ROW_GROUP + 8 * walk;
        if first_row >= call.last {
            break;
        }
        let mut sums = [[zero_f; 8]; NR];
        for (k, range) in call.pieces.ranges().enumerate() {
            let mut piece = [zero_f; NR];
            for b in range {
                let (chunks, _) = tiles[b].as_chunks::<CHUNK_BYTES>();
                let (sixteens, _) = tiles[b].as_chunks::<ROW_GROUP>();
                let (eights, _) = sixteens[TILE_BYTES / ROW_GROUP - 1].as_chunks::<8>();
                let quads: [&[[i8; 4]]; NR] =
                    std::array::from_fn(|r| codes[r][b].as_chunks::<4>().0);
                let h = walk;
                let mut wl = [table; 4];
                let mut wh = [table; 4];
                for c in 0..4 {
                    let (halves, _) = chunks[c].as_chunks::<32>();
                    let (low, high) = t.u8x32_load(&halves[h]).nibbles();
                    wl[c] = low.lookup16(table);
                    wh[c] = high.lookup16(table);
                }
                let e: I32x8 = t.i32x8_widen_u8(&eights[h]);
                let s: F32x8 = e
                    .eq_mask(zero_i)
                    .select(tiny, e.shift_left(23).as_f32_bits() * half);
                for r in 0..NR {
                    let q = quads[r];
                    let mut low: I16x16 = t.maddubs_i16(wl[0], t.i8x32_broadcast4(&q[0]));
                    let mut high: I16x16 = t.maddubs_i16(wh[0], t.i8x32_broadcast4(&q[1]));
                    for c in 1..4 {
                        let ql: I8x32 = t.i8x32_broadcast4(&q[2 * c]);
                        let qh: I8x32 = t.i8x32_broadcast4(&q[2 * c + 1]);
                        low = low + t.maddubs_i16(wl[c], ql);
                        high = high + t.maddubs_i16(wh[c], qh);
                    }
                    let start = t.i32x8_splat(-WEIGHT_BIAS * rows[r].2[b]);
                    let integer = start + t.madd_i16(low, ones) + t.madd_i16(high, ones);
                    let c = s * t.f32x8_splat(rows[r].1[b]);
                    piece[r] = piece[r] + integer.to_f32() * c;
                }
            }
            for r in 0..NR {
                sums[r][k] = piece[r];
            }
        }
        let row = first_row;
        if row >= call.last {
            break;
        }
        let len = 8.min(call.last - row);
        for r in 0..NR {
            let v = tree_of(&sums[r], call.pieces.count);
            let v = v.unordered(v).select(nan, v);
            let start = (row0 + r) * call.width + (row - call.first);
            if let Some(destination) = out.get_mut(start..start + len) {
                v.store_partial(destination);
            }
        }
    }
}
