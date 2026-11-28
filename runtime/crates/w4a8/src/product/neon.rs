// =============================================================================
// File: neon.rs
// Description: The aarch64 NEON body of the W4A8 product: the signed weight decoded by `TBL` and summed four bytes at a time against the activation's codes by `SDOT` by element, four plane rows a register, a quarter of a tile decoded once for every activation row of the pass, then the definition's arithmetic. Compiled on aarch64 only.
// Example: neon::neon_rows::<8>(token, &call, row0, out); neon::neon_row(token, &call, row0, out);
// =============================================================================

//! **The same tile as the x86 bodies**, on 128-bit registers: a 64-byte chunk is four quarters
//! of four rows each; the low nibbles of chunk `c` meet the activation codes `8c .. 8c + 4` of the
//! block (word `2c` of the block's codes, so lane `2c mod 4` of the register holding codes
//! `16·⌊c/2⌋ ..`), the high nibbles the next four. `SDOT` multiplies signed by signed bytes, so
//! the weight is looked up signed and no bias is subtracted. The integer is exact; the rest is
//! the definition's operations on four rows at once.
//!
//! **One row, a whole tile at a time** ([`neon_row`]): a pass of one activation row (a decode
//! step's) walks each block's tile whole, its four quarters four independent accumulators, so the
//! eight `SDOT`s of a quarter overlap with the other quarters' and the tile is read once in address
//! order. Walking it a quarter at a time chains a quarter's eight `SDOT`s and visits a tile four
//! times: on the M5 Max that cost one row 8 % on a core and 17-20 % on every core (250 against
//! 297 GB/s of weights, `evidence/TF-P02-138/w4a8-cpu-kernels-20261112.md`). The bits are the same:
//! each quarter's lanes run the same operations in the same order in both forms.
//!
//! **One quarter, `NR` activation rows** ([`neon_rows`]). A pass takes `NR` activation rows (8, 4 or 2,
//! each its own dispatched entry) and one quarter of a row group: plane rows `16g + 4q .. 16g + 4q + 4`, whose
//! bytes are the 16-byte quarter `q` of each of a tile's four chunks and the four E8M0 bytes
//! `256 + 4q ..`. For each block it loads and decodes those four quarters once (eight weight
//! registers) and builds the quarter's four scales once, then gives each activation row its own
//! eight `SDOT`s, its own `c = s · d`, `p = f32(I) · c` and its own piece. The four lanes of a quarter
//! never meet another quarter's, so walking a group a quarter at a time (the group's tiles, at most
//! 21,760 bytes for the Flash-Next shapes, stay in the L1 for the other three) computes the same
//! operations in the same order as walking it a whole tile at a time: a row's bits are the
//! definition's alone and in any tile. Quarters wholly past the plane's last row are skipped.
//! Compiled and linted here (`cargo clippy --target aarch64-unknown-linux-gnu`); the equality tests
//! run it on the aarch64 machines (and under `qemu-aarch64`).

use tenta_cpu_simd::NeonDot;
use tenta_cpu_simd::neon::{ByteDot, F32x4, I8x16, I32x4};

use super::{Call, SIGNED_WEIGHTS};
use crate::definition::SCALE_OF_ZERO_BYTE;
use crate::layout::{CHUNK_BYTES, ROW_GROUP, TILE_BYTES, TILE_CODE_BYTES};
use crate::{BLOCK_LEN, CANONICAL_NAN};

/// Plane rows a NEON register holds (a quarter of a row group).
const QUARTER: usize = 4;

/// One chunk's eight `SDOT`s: the four quarters' low nibbles against lane `LO` of `act`, the high
/// nibbles against lane `HI`, each quarter into its own accumulator.
// `q` runs over the four quarters of a 64-byte chunk.
#[allow(clippy::indexing_slicing, clippy::needless_range_loop)]
#[inline(always)]
fn chunk<const LO: i32, const HI: i32>(
    t: NeonDot,
    table: I8x16,
    acc: &mut [I32x4; 4],
    bytes: &[u8; CHUNK_BYTES],
    act: I8x16,
) {
    let (quarters, _) = bytes.as_chunks::<16>();
    for q in 0..4 {
        let (low, high) = t.u8x16_load(&quarters[q]).nibbles();
        acc[q] = t.dot_lane::<LO>(acc[q], low.lookup16(table), act);
        acc[q] = t.dot_lane::<HI>(acc[q], high.lookup16(table), act);
    }
}

/// The NEON body with the byte dot product for the one activation row `row0`: every row group of
/// the call, a whole tile a block (the module's "one row").
// Every index is a loop variable under a fixed array length or a block index the checks bound.
#[allow(clippy::indexing_slicing, clippy::needless_range_loop)]
#[inline(always)]
pub(crate) fn neon_row(t: NeonDot, call: &Call<'_, '_>, row0: usize, out: &mut [f32]) {
    let blocks = call.plane.blocks();
    let table = t.i8x16_load_bytes(&SIGNED_WEIGHTS);
    let zero_i = t.i32x4_splat(0);
    let zero_f = t.f32x4_splat(0.0);
    let half = t.f32x4_splat(0.5);
    let tiny = t.f32x4_splat(SCALE_OF_ZERO_BYTE);
    let nan = t.f32x4_splat(f32::from_bits(CANONICAL_NAN));
    let (q, d, _) = call.acts.row(row0);
    if q.len() != blocks * BLOCK_LEN || d.len() != blocks {
        return;
    }
    let (codes, _) = q.as_chunks::<BLOCK_LEN>();
    for group in call.groups.clone() {
        let tiles = call.plane.group_tiles(group);
        if tiles.len() != blocks {
            return;
        }
        let mut sums = [[zero_f; 8]; 4];
        for (k, range) in call.pieces.ranges().enumerate() {
            let mut piece = [zero_f; 4];
            for b in range {
                let (halves, _) = codes[b].as_chunks::<16>();
                let a0 = t.i8x16_load_bytes(&halves[0]);
                let a1 = t.i8x16_load_bytes(&halves[1]);
                let (chunks, _) = tiles[b].as_chunks::<CHUNK_BYTES>();
                let mut acc = [zero_i; 4];
                chunk::<0, 1>(t, table, &mut acc, &chunks[0], a0);
                chunk::<2, 3>(t, table, &mut acc, &chunks[1], a0);
                chunk::<0, 1>(t, table, &mut acc, &chunks[2], a1);
                chunk::<2, 3>(t, table, &mut acc, &chunks[3], a1);
                let (sixteens, _) = tiles[b].as_chunks::<ROW_GROUP>();
                let e = t.i32x4_widen_u8(&sixteens[TILE_BYTES / ROW_GROUP - 1]);
                let scale = t.f32x4_splat(d[b]);
                for i in 0..4 {
                    let s: F32x4 = e[i]
                        .eq_mask(zero_i)
                        .select(tiny, e[i].shift_left::<23>().as_f32_bits() * half);
                    piece[i] = piece[i] + acc[i].to_f32() * (s * scale);
                }
            }
            for i in 0..4 {
                sums[i][k] = piece[i];
            }
        }
        for i in 0..4 {
            let row = group * ROW_GROUP + QUARTER * i;
            if row >= call.last {
                break;
            }
            let [s0, s1, s2, s3, s4, s5, s6, s7] = sums[i];
            let v = match call.pieces.count {
                8 => ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7)),
                4 => (s0 + s1) + (s2 + s3),
                2 => s0 + s1,
                _ => s0,
            };
            let v = v.unordered(v).select(nan, v);
            let start = row0 * call.width + (row - call.first);
            let len = QUARTER.min(call.last - row);
            let lanes = v.to_array();
            if let (Some(destination), Some(source)) =
                (out.get_mut(start..start + len), lanes.get(..len))
            {
                destination.copy_from_slice(source);
            }
        }
    }
}

/// The NEON body with the byte dot product for the `NR` activation rows from `row0`: every row group
/// of the call, one quarter of a group a pass.
// Every index is a loop variable under a const-generic array length or a block index the length
// checks at the top bound; the rows' arrays run in parallel, which is why the loops index.
#[allow(clippy::indexing_slicing, clippy::needless_range_loop)]
#[inline(always)]
pub(crate) fn neon_rows<const NR: usize>(
    t: NeonDot,
    call: &Call<'_, '_>,
    row0: usize,
    out: &mut [f32],
) {
    let blocks = call.plane.blocks();
    let rows: [(&[i8], &[f32], &[i32]); NR] = std::array::from_fn(|r| call.acts.row(row0 + r));
    if rows
        .iter()
        .any(|(q, d, _)| q.len() != blocks * BLOCK_LEN || d.len() != blocks)
    {
        return;
    }
    let codes: [&[[i8; BLOCK_LEN]]; NR] =
        std::array::from_fn(|r| rows[r].0.as_chunks::<BLOCK_LEN>().0);
    let table = t.i8x16_load_bytes(&SIGNED_WEIGHTS);
    let zero_i = t.i32x4_splat(0);
    let zero_f = t.f32x4_splat(0.0);
    let half = t.f32x4_splat(0.5);
    let tiny = t.f32x4_splat(SCALE_OF_ZERO_BYTE);
    let nan = t.f32x4_splat(f32::from_bits(CANONICAL_NAN));
    for group in call.groups.clone() {
        let tiles = call.plane.group_tiles(group);
        if tiles.len() != blocks {
            return;
        }
        for quarter in 0..ROW_GROUP / QUARTER {
            let row = group * ROW_GROUP + QUARTER * quarter;
            if row >= call.last {
                break;
            }
            let mut sums = [[zero_f; 8]; NR];
            for (k, range) in call.pieces.ranges().enumerate() {
                let mut piece = [zero_f; NR];
                for b in range {
                    let tile = &tiles[b];
                    let (chunks, _) = tile.as_chunks::<CHUNK_BYTES>();
                    // The quarter's eight weight registers: chunk `c`'s low and high nibbles.
                    // A plain loop, no closure (a closure is a function of its own unless inlined).
                    let mut w = [(table, table); 4];
                    for c in 0..4 {
                        let (quarters, _) = chunks[c].as_chunks::<16>();
                        let (low, high) = t.u8x16_load(&quarters[quarter]).nibbles();
                        w[c] = (low.lookup16(table), high.lookup16(table));
                    }
                    let (scales, _) = tile[TILE_CODE_BYTES..].as_chunks::<QUARTER>();
                    let e = t.i32x4_widen_u8x4(&scales[quarter]);
                    let s: F32x4 = e
                        .eq_mask(zero_i)
                        .select(tiny, e.shift_left::<23>().as_f32_bits() * half);
                    for r in 0..NR {
                        let (halves, _) = codes[r][b].as_chunks::<16>();
                        let a0 = t.i8x16_load_bytes(&halves[0]);
                        let a1 = t.i8x16_load_bytes(&halves[1]);
                        let mut acc = t.dot_lane::<0>(zero_i, w[0].0, a0);
                        acc = t.dot_lane::<1>(acc, w[0].1, a0);
                        acc = t.dot_lane::<2>(acc, w[1].0, a0);
                        acc = t.dot_lane::<3>(acc, w[1].1, a0);
                        acc = t.dot_lane::<0>(acc, w[2].0, a1);
                        acc = t.dot_lane::<1>(acc, w[2].1, a1);
                        acc = t.dot_lane::<2>(acc, w[3].0, a1);
                        acc = t.dot_lane::<3>(acc, w[3].1, a1);
                        let scale = t.f32x4_splat(rows[r].1[b]);
                        piece[r] = piece[r] + acc.to_f32() * (s * scale);
                    }
                }
                for r in 0..NR {
                    sums[r][k] = piece[r];
                }
            }
            let len = QUARTER.min(call.last - row);
            for r in 0..NR {
                let [s0, s1, s2, s3, s4, s5, s6, s7] = sums[r];
                let v = match call.pieces.count {
                    8 => ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7)),
                    4 => (s0 + s1) + (s2 + s3),
                    2 => s0 + s1,
                    _ => s0,
                };
                let v = v.unordered(v).select(nan, v);
                let start = (row0 + r) * call.width + (row - call.first);
                let lanes = v.to_array();
                if let (Some(destination), Some(source)) =
                    (out.get_mut(start..start + len), lanes.get(..len))
                {
                    destination.copy_from_slice(source);
                }
            }
        }
    }
}
