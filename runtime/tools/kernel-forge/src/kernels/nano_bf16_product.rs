// =============================================================================
// File: nano_bf16_product.rs
// Description: The product of NemoChonk Nano's routers and index gates on gfx1201's BF16 matrix unit: 128 rows of an F32 or BF16 matrix by sixteen FP32 token rows a wave, and of its BF16 matrices by 128 token rows a workgroup.
// Example: kernel-forge nano-bf16-product backends/amd/asm/nano_bf16_product_gfx1201_v1.s
// =============================================================================

//! **The definition.** Both operands are rounded to BF16, the nearest value and the larger one of two that are as near. A
//! router's values are BF16 already, so it loses nothing. A sum takes sixteen columns at a time, in ascending order, inside the
//! unit, whose result is FP32. The order and the rounding within sixteen columns are the card's and are not documented, so a
//! test holds a sum to a bound against the host's and to its own bits in every other place of a tile.
//!
//! **The tile.** A matrix step takes sixteen token rows, sixteen matrix rows and sixteen columns. Lane `16 h + t` holds the
//! columns `8 h .. 8 h + 8` of row `t` of either side in four registers. A wave has eight tiles of matrix rows, so a step's
//! token rows are rounded once for 128 of them. It keeps two steps: one that it multiplies, and one on its way.
//!
//! A slot behind the last token row or matrix row repeats that row, and is not stored.

use super::nano_product::{activation, ops};
use crate::asm::{LoadQueue, Source};

/// Tiles of matrix rows a wave has, and their rows.
const TILES: usize = 8;
pub const NANO_BF16_ROWS: usize = 16 * TILES;
/// Steps of sixteen columns in registers.
const SETS: usize = 2;

const SUMS: usize = 16;
const TOKENS: usize = SUMS + 8 * TILES;
const WEIGHTS: usize = TOKENS + 8 * SETS;
/// The addresses of the lane's token row and of its row in a tile of the matrix, and its place in the output.
const AT_TOKENS: usize = 3;
const AT_WEIGHTS: usize = 4;
/// Two scalars for each tile of the matrix.
const BASES: usize = 32;

const fn weights(set: usize, tile: usize) -> usize {
    WEIGHTS + 8 * (set * TILES + tile)
}

/// Asks for a step of sixteen columns, `step` behind the addresses.
fn ask(out: &mut Source, queue: &mut LoadQueue, set: usize, wide: bool) {
    let mut load = |to: usize, address: usize, base: usize, offset: usize| {
        out.line(&format!(
            "global_load_dwordx4 v[{to}:{}], v{address}, s[{base}:{}] offset:{offset}",
            to + 3,
            base + 1
        ));
    };
    let halves = if wide { 2 } else { 1 };
    for half in 0..2 {
        load(
            TOKENS + 8 * set + 4 * half,
            AT_TOKENS,
            6,
            64 * set + 16 * half,
        );
    }
    for tile in 0..TILES {
        for half in 0..halves {
            let offset = 32 * halves * set + 16 * half;
            load(
                weights(set, tile) + 4 * half,
                AT_WEIGHTS,
                BASES + 2 * tile,
                offset,
            );
        }
    }
    queue.issue(&format!("x{set}"), 2 + TILES * halves);
}

/// Eight FP32 values as BF16 in the first four of their registers.
fn halved(out: &mut Source, at: usize) {
    for v in at..at + 8 {
        out.line(&format!("v_add_nc_u32 v{v}, s61, v{v}"));
    }
    for v in 0..4 {
        out.line(&format!(
            "v_perm_b32 v{}, v{}, v{}, s60",
            at + v,
            at + 2 * v + 1,
            at + 2 * v
        ));
    }
}

/// Every column of the rows. Behind the last turn's loads lies the start of the rows again, read and not used.
fn walked(out: &mut Source, wide: bool) {
    let name = if wide { "wide" } else { "half" };
    let bytes = if wide { 128 } else { 64 };
    let mut queue = LoadQueue::default();
    for set in 0..SETS {
        ask(out, &mut queue, set, wide);
    }
    let advance = |out: &mut Source| {
        for (address, bytes, whole) in [(AT_TOKENS, 128, "s25"), (AT_WEIGHTS, bytes, "s26")] {
            out.line(&format!("s_sub_u32 s27, {bytes}, {whole}"));
            out.line("s_cmp_eq_u32 s24, 1");
            out.line(&format!("s_cselect_b32 s27, s27, {bytes}"));
            out.line(&format!("v_add_nc_u32 v{address}, s27, v{address}"));
        }
    };
    advance(out);
    let found = queue.clone();
    out.label(&format!(".Lturn_{name}"));
    for set in 0..SETS {
        queue.wait(out, &format!("x{set}"));
        let token = TOKENS + 8 * set;
        halved(out, token);
        if wide {
            for tile in 0..TILES {
                halved(out, weights(set, tile));
            }
        }
        for tile in 0..TILES {
            let (sum, weight) = (SUMS + 8 * tile, weights(set, tile));
            out.line(&format!(
                "v_wmma_f32_16x16x16_bf16 v[{sum}:{}], v[{token}:{}], v[{weight}:{}], v[{sum}:{}]",
                sum + 7,
                token + 3,
                weight + 3,
                sum + 7
            ));
        }
        ask(out, &mut queue, set, wide);
    }
    assert!(
        queue.ends(&found),
        "a turn leaves other loads in flight than it found"
    );
    out.line("s_sub_u32 s24, s24, 1");
    advance(out);
    out.line("s_cmp_eq_u32 s24, 0");
    out.line(&format!("s_cbranch_scc0 .Lturn_{name}"));
}

pub fn write() -> String {
    let mut out = Source::new(
        "nano_bf16_product_gfx1201_v1.s",
        "F32 or BF16 matrix rows by FP32 token rows on the BF16 matrix unit, stored as FP32 rows.",
    );
    out.comment("weights, token rows, output, columns (whole thirty-twos), GGUF type");
    out.comment("token rows, matrix rows, bytes between token rows, bytes between output rows");
    out.comment("workgroups of one tile of sixteen token rows, 2^32 over them rounded up");
    ops(
        &mut out,
        &format!(
            "s_load_dwordx8 s[4:11], s[0:1], 0x0
s_load_dwordx4 s[12:15], s[0:1], 0x20
s_load_dwordx2 s[16:17], s[0:1], 0x30
s_mov_b32 s60, 0x07060302
s_mov_b32 s61, 0x8000
v_and_b32 v0, 31, v0
s_waitcnt lgkmcnt(0)
s_mul_hi_u32 s18, ttmp9, s17
s_cmp_eq_u32 s16, 1
s_cselect_b32 s18, ttmp9, s18
s_mul_i32 s19, s18, s16
s_sub_u32 s19, ttmp9, s19
s_lshl_b32 s18, s18, 4
s_sub_u32 s20, s12, s18
s_lshl_b32 s19, s19, {rows}
s_sub_u32 s21, s13, s19",
            rows = NANO_BF16_ROWS.trailing_zeros()
        ),
    );
    out.comment("s18 the first token row and s20 how many follow, s19 the first matrix row and s21 how many follow");
    ops(
        &mut out,
        "s_lshl_b32 s25, s10, 2
s_lshl_b32 s26, s10, 1
s_cmp_eq_u32 s11, 0
s_cselect_b32 s26, s25, s26
s_cselect_b32 s28, 5, 4
v_and_b32 v1, 15, v0
v_lshrrev_b32 v2, 4, v0
s_sub_u32 s22, s20, 1
v_min_u32 v3, s22, v1
v_mul_u32_u24 v3, s14, v3
v_lshl_add_u32 v3, v2, 5, v3
s_mul_i32 s22, s18, s14
s_mul_hi_u32 s23, s18, s14
s_add_u32 s6, s6, s22
s_addc_u32 s7, s7, s23
s_mul_i32 s22, s18, s15
s_mul_hi_u32 s23, s18, s15
s_add_u32 s8, s8, s22
s_addc_u32 s9, s9, s23
s_lshl_b32 s22, s19, 2
s_add_u32 s8, s8, s22
s_addc_u32 s9, s9, 0
v_mul_u32_u24 v4, s26, v1
v_lshlrev_b32 v5, s28, v2
v_add_nc_u32 v4, v4, v5
s_mul_i32 s22, s19, s26
s_mul_hi_u32 s23, s19, s26
s_add_u32 s32, s4, s22
s_addc_u32 s33, s5, s23
s_lshl_b32 s22, s26, 4
s_lshr_b32 s24, s10, 5",
    );
    for tile in 1..TILES {
        let to = BASES + 2 * tile;
        ops(
            &mut out,
            &format!(
                "s_add_u32 s{to}, s{}, s22
s_addc_u32 s{}, s{}, 0",
                to - 2,
                to + 1,
                to - 1
            ),
        );
    }
    for v in (SUMS..TOKENS).step_by(2) {
        out.line(&format!(
            "v_dual_mov_b32 v{v}, 0 :: v_dual_mov_b32 v{}, 0",
            v + 1
        ));
    }
    out.line("s_cmp_eq_u32 s11, 0");
    out.line("s_cbranch_scc0 .Lhalf");
    walked(&mut out, true);
    out.line("s_branch .Lstore");
    out.label(".Lhalf");
    walked(&mut out, false);
    out.label(".Lstore");
    out.comment("v5 the lane's place in its token's row, v6 the token");
    ops(
        &mut out,
        "s_waitcnt vmcnt(0)
v_lshlrev_b32 v6, 3, v2
v_mul_u32_u24 v5, s15, v6
v_lshl_add_u32 v5, v1, 2, v5",
    );
    for e in 0..8 {
        if e > 0 {
            out.line("v_add_nc_u32 v6, 1, v6");
            out.line("v_add_nc_u32 v5, s15, v5");
        }
        out.line("v_cmpx_gt_u32 s20, v6");
        for tile in 0..TILES {
            out.line(&format!(
                "global_store_dword v5, v{}, s[8:9] offset:{}",
                SUMS + 8 * tile + e,
                64 * tile
            ));
        }
        out.line("s_mov_b32 exec_lo, -1");
    }
    out.line("s_endpgm");
    out.finish()
}

/// Waves of a workgroup of the shared form, which has [`NANO_BF16_ROWS`] matrix rows and as many token rows.
const WAVES: usize = 4;
pub const NANO_BF16_THREADS: usize = 32 * WAVES;
/// Token tiles a wave multiplies, those it reads from the cards' memory, its tiles of matrix rows, and the steps of sixteen
/// columns in a span.
const TOKEN_TILES: usize = 8;
const OWN_TILES: usize = TOKEN_TILES / WAVES;
const ROW_TILES: usize = 2;
const STEPS: usize = 2;
/// Local memory: of two spans the BF16 values of every token tile.
const STEP_BYTES: usize = 32 * 16;
const SPAN_BYTES: usize = TOKEN_TILES * STEPS * STEP_BYTES;
pub const NANO_BF16_SEGMENT: usize = 2 * SPAN_BYTES;
/// Registers of the shared form: the lane's places in its own token tiles, in the matrix and in local memory, then the sums.
const AT_OWN: usize = 1;
const AT_MATRIX: usize = 3;
const AT_LOCAL: usize = 4;
const TOTALS: usize = 8;
const OWN: usize = TOTALS + 8 * TOKEN_TILES * ROW_TILES;
const MATRIX: usize = OWN + 8 * OWN_TILES * STEPS;
const SHARED: usize = MATRIX + 4 * 2 * ROW_TILES * STEPS;
/// Token tiles from local memory that have registers at a time.
const RING: usize = 4;
/// The largest magnitude the lane has met in each of its wave's own token tiles.
const PEAK: usize = SHARED + 4 * STEPS * RING;
/// The sums of one span, of a token tile by each tile of matrix rows, on their way to the sums of the whole row.
const PART: usize = PEAK + OWN_TILES;
/// Half a step above BF16's largest value, `2^128 - 2^119`: from here on the nearest BF16 value with an even last bit is an
/// infinity.
pub(super) const PAST_BF16: u32 = 0x7f7f_8000;

const fn total(tile: usize, rows: usize) -> usize {
    TOTALS + 8 * (ROW_TILES * tile + rows)
}
const fn own(tile: usize, step: usize) -> usize {
    OWN + 8 * (STEPS * tile + step)
}
const fn matrix(set: usize, rows: usize, step: usize) -> usize {
    MATRIX + 4 * (STEPS * (ROW_TILES * set + rows) + step)
}
const fn shared(tile: usize, step: usize) -> usize {
    SHARED + 4 * (STEPS * (tile % RING) + step)
}

/// Asks for a span `ahead` spans behind the addresses: the wave's own token tiles, then its matrix rows into `set`.
fn ask_span(out: &mut Source, set: usize, ahead: usize) {
    for tile in 0..OWN_TILES {
        for (step, half) in (0..STEPS).flat_map(|step| [(step, 0), (step, 1)]) {
            let v = own(tile, step) + 4 * half;
            out.line(&format!(
                "global_load_dwordx4 v[{v}:{}], v{}, s[6:7] offset:{}",
                v + 3,
                AT_OWN + tile,
                64 * (STEPS * ahead + step) + 16 * half
            ));
        }
    }
    for rows in 0..ROW_TILES {
        for step in 0..STEPS {
            let (v, base) = (matrix(set, rows, step), 32 + 2 * rows);
            out.line(&format!(
                "global_load_dwordx4 v[{v}:{}], v{AT_MATRIX}, s[{base}:{}] offset:{}",
                v + 3,
                base + 1,
                32 * (STEPS * ahead + step)
            ));
        }
    }
}

/// Eight FP32 values as the nearest BF16 values, of two as near the one whose last bit is even, in the first four of their
/// registers. `peak` keeps the largest magnitude that was there, and a NaN once it met one: the addition may carry a NaN over
/// to a zero. Eight registers from `spare` on are overwritten.
pub(super) fn evened(out: &mut Source, at: usize, spare: usize, peak: usize) {
    for part in 0..2 {
        let v = at + 3 * part;
        out.line(&format!(
            "v_maximum3_f32 v{}, |v{v}|, |v{}|, |v{}|",
            spare + part,
            v + 1,
            v + 2
        ));
    }
    ops(
        out,
        &format!(
            "v_maximum3_f32 v{}, |v{}|, |v{}|, v{peak}
v_maximum3_f32 v{peak}, v{spare}, v{}, v{}",
            spare + 2,
            at + 6,
            at + 7,
            spare + 1,
            spare + 2
        ),
    );
    for v in 0..8 {
        out.line(&format!("v_bfe_u32 v{}, v{}, 16, 1", spare + v, at + v));
    }
    for v in 0..8 {
        out.line(&format!(
            "v_add3_u32 v{0}, v{0}, v{1}, s61",
            at + v,
            spare + v
        ));
    }
    for v in 0..4 {
        out.line(&format!(
            "v_perm_b32 v{}, v{}, v{}, s60",
            at + v,
            at + 2 * v + 1,
            at + 2 * v
        ));
    }
}

/// Rounds the wave's own token tiles of the next span, puts them into `set` of local memory and waits for the other waves.
/// No token tile of the last span is needed any more, so their registers are free once none is on its way.
fn share(out: &mut Source, set: usize) {
    out.line(&format!("s_wait_loadcnt {}", ROW_TILES * STEPS));
    out.line("s_wait_dscnt 0");
    for (tile, step) in (0..OWN_TILES).flat_map(|tile| (0..STEPS).map(move |step| (tile, step))) {
        let v = own(tile, step);
        evened(out, v, SHARED + 8 * (STEPS * tile + step), PEAK + tile);
        out.line(&format!(
            "ds_store_b128 v{AT_LOCAL}, v[{v}:{}] offset:{}",
            v + 3,
            set * SPAN_BYTES + (tile * WAVES * STEPS + step) * STEP_BYTES
        ));
    }
    ops(
        out,
        "s_wait_dscnt 0
s_barrier_signal -1
s_barrier_wait -1",
    );
}

/// Asks local memory for a token tile of the span in `set`.
fn ask_shared(out: &mut Source, set: usize, tile: usize) {
    for step in 0..STEPS {
        let v = shared(tile, step);
        out.line(&format!(
            "ds_load_b128 v[{v}:{}], v{} offset:{}",
            v + 3,
            AT_LOCAL + 1,
            set * SPAN_BYTES + (tile * STEPS + step) * STEP_BYTES
        ));
    }
}

/// A one in the fault word of every token row that has a value among `sums` on, sixteen of a token tile, that is not finite. `v4`
/// is the lane's first token. A place behind the last row repeats that row and names nobody.
fn unbounded(out: &mut Source, sums: usize, tile: usize) {
    let spare = OWN;
    for part in 0..5 {
        let v = sums + 3 * part;
        out.line(&format!(
            "v_maximum3_f32 v{}, |v{v}|, |v{}|, |v{}|",
            spare + part,
            v + 1,
            v + 2
        ));
    }
    ops(
        out,
        &format!(
            "v_maximum3_f32 v{0}, v{0}, v{1}, v{2}
v_maximum3_f32 v{3}, v{3}, v{4}, |v{5}|
v_maximum_f32 v{0}, v{0}, v{3}
v_cmp_ngt_f32 vcc_lo, 0x7f800000, v{0}
s_cbranch_vccz .Lfinite{tile}",
            spare,
            spare + 1,
            spare + 2,
            spare + 3,
            spare + 4,
            sums + 15
        ),
    );
    for e in 0..8 {
        ops(
            out,
            &format!(
                "v_add_nc_u32 v{0}, {e}, v4
v_maximum_f32 v{1}, |v{3}|, |v{4}|
v_mov_b32 v{2}, 1
v_cmpx_gt_u32 s20, v{0}
v_cmpx_ngt_f32 0x7f800000, v{1}
v_lshlrev_b32 v{0}, 2, v{0}
global_store_dword v{0}, v{2}, s[48:49]
s_mov_b32 exec_lo, -1",
                spare,
                spare + 1,
                spare + 2,
                sums + e,
                sums + 8 + e
            ),
        );
    }
    out.label(&format!(".Lfinite{tile}"));
}

/// **The shared form**: BF16 matrix rows by FP32 token rows, 128 of each a workgroup.
///
/// **Its order of sums.** Each span of 32 columns is summed on its own, in two steps of [`write`]'s from `+0`. The spans are then
/// added one behind the other in ascending order, each with one rounded FP32 addition. [`write`] carries one sum through all steps, and
/// the unit cuts every small term to the place of that sum. Here a term meets only the 31 others of its span in the unit.
///
/// **Its rounding is that of ADR-0050's floating products**: an activation becomes the nearest BF16 value, and of two as near the one
/// with an even last bit. [`write`] takes the larger one, so the two differ in ties alone. **A token row that has a NaN, an infinity or
/// a value that would round to one gets a one in its fault word**, and so does a row with a sum that is not finite, before the
/// activation could make 256 or 0 of it. Nothing is clipped, the sums of such a row are stored as they come, and no other word is
/// written. Whoever launches the program clears the words before and gives no token to a row whose word is not zero.
///
/// [`write`] reads five bytes from the cache for every 32 products, and its waves pass the whole matrix for
/// sixteen token rows. Here a wave has 32 matrix rows and all 128 token rows. It reads two of their eight tiles itself, rounds them
/// and leaves them in local memory for the other three. The workgroups of one part of the matrix follow each other.
///
/// Two spans of 32 columns lie in local memory: one is multiplied while the next one comes, and a barrier lies between two.
/// `activated` stores `(16 tanh(max(s, 0) / 16))^2` of a sum, by the operations of `nano_product`.
pub fn grouped(activated: bool) -> String {
    let (file, what) = if activated {
        ("nano_bf16_grouped_up_gfx1201_v1.s", "activated and ")
    } else {
        ("nano_bf16_grouped_gfx1201_v1.s", "")
    };
    let mut out = Source::new(
        file,
        &format!(
            "BF16 matrix rows by FP32 token rows on the BF16 matrix unit, 128 of each a workgroup, {what}stored as FP32 rows."
        ),
    );
    out.comment("weights, token rows, output, columns (whole sixty-fours)");
    out.comment("token rows, matrix rows, bytes between token rows, bytes between output rows");
    out.comment(
        "workgroups of one part of the matrix, 2^32 over them rounded up, a fault word a token row",
    );
    out.line(&format!("s_mov_b32 s62, {PAST_BF16:#x}"));
    ops(
        &mut out,
        "s_load_dwordx8 s[4:11], s[0:1], 0x0
s_load_dwordx4 s[12:15], s[0:1], 0x20
s_load_dwordx2 s[16:17], s[0:1], 0x30
s_load_dwordx2 s[48:49], s[0:1], 0x38
s_mov_b32 s60, 0x07060302
s_mov_b32 s61, 0x7fff
v_and_b32 v0, 0x3ff, v0
v_lshrrev_b32 v1, 5, v0
v_readfirstlane_b32 s46, v1
v_and_b32 v0, 31, v0
s_waitcnt lgkmcnt(0)
s_mul_hi_u32 s18, ttmp9, s17
s_cmp_eq_u32 s16, 1
s_cselect_b32 s18, ttmp9, s18
s_mul_i32 s19, s18, s16
s_sub_u32 s19, ttmp9, s19
s_lshl_b32 s19, s19, 7
s_sub_u32 s20, s12, s19
s_lshl_b32 s18, s18, 2
s_add_u32 s18, s18, s46
s_lshl_b32 s18, s18, 5",
    );
    out.comment("s19 the first token row and s20 how many follow, s18 the wave's first matrix row, s26 the bytes of one");
    ops(
        &mut out,
        "s_mul_i32 s22, s19, s14
s_mul_hi_u32 s23, s19, s14
s_add_u32 s6, s6, s22
s_addc_u32 s7, s7, s23
s_mul_i32 s22, s19, s15
s_mul_hi_u32 s23, s19, s15
s_add_u32 s8, s8, s22
s_addc_u32 s9, s9, s23
s_lshl_b32 s22, s18, 2
s_add_u32 s8, s8, s22
s_addc_u32 s9, s9, 0
s_lshl_b32 s22, s19, 2
s_add_u32 s48, s48, s22
s_addc_u32 s49, s49, 0
s_lshl_b32 s26, s10, 1
s_lshl_b32 s25, s10, 2
s_mul_i32 s22, s18, s26
s_mul_hi_u32 s23, s18, s26
s_add_u32 s32, s4, s22
s_addc_u32 s33, s5, s23
s_lshl_b32 s22, s26, 4
s_add_u32 s34, s32, s22
s_addc_u32 s35, s33, 0
s_sub_u32 s22, s20, 1
v_and_b32 v6, 15, v0
v_lshrrev_b32 v7, 4, v0
v_mul_u32_u24 v3, s26, v6
v_lshl_add_u32 v3, v7, 4, v3",
    );
    for tile in 0..OWN_TILES {
        let at = AT_OWN + tile;
        ops(
            &mut out,
            &format!(
                "s_lshl_b32 s23, s46, 4
s_add_u32 s23, s23, {}
v_add_nc_u32 v{at}, s23, v6
v_min_u32 v{at}, s22, v{at}
v_mul_u32_u24 v{at}, s14, v{at}
v_lshl_add_u32 v{at}, v7, 5, v{at}",
                16 * WAVES * tile
            ),
        );
    }
    out.comment(
        "the lane's place in the tiles the wave leaves in local memory, and in the first tile",
    );
    ops(
        &mut out,
        &format!(
            "v_lshlrev_b32 v{}, 4, v0
s_mul_i32 s23, s46, {}
v_add_nc_u32 v{AT_LOCAL}, s23, v{}",
            AT_LOCAL + 1,
            STEPS * STEP_BYTES,
            AT_LOCAL + 1
        ),
    );
    for v in (TOTALS..OWN).step_by(2) {
        out.line(&format!(
            "v_dual_mov_b32 v{v}, 0 :: v_dual_mov_b32 v{}, 0",
            v + 1
        ));
    }
    for tile in 0..OWN_TILES {
        out.line(&format!("v_mov_b32 v{}, 0", PEAK + tile));
    }
    ask_span(&mut out, 0, 0);
    share(&mut out, 0);
    out.line("s_lshr_b32 s24, s10, 6");
    out.label(".Lturn");
    for set in 0..2 {
        if set == 1 {
            out.comment("behind the last span lies the start of the rows again, read and not used");
            for (first, count, bytes, row) in
                [(AT_OWN, OWN_TILES, 256, "s25"), (AT_MATRIX, 1, 128, "s26")]
            {
                ops(
                    &mut out,
                    &format!(
                        "s_sub_u32 s27, {bytes}, {row}
s_cmp_eq_u32 s24, 1
s_cselect_b32 s27, s27, {bytes}"
                    ),
                );
                for v in first..first + count {
                    out.line(&format!("v_add_nc_u32 v{v}, s27, v{v}"));
                }
            }
        }
        ask_span(&mut out, 1 - set, 1 - set);
        for tile in 0..RING / 2 {
            ask_shared(&mut out, set, tile);
        }
        // the matrix rows of this span were asked for in front of the next one's loads
        out.line(&format!(
            "s_wait_loadcnt {}",
            2 * OWN_TILES * STEPS + ROW_TILES * STEPS
        ));
        for first in (0..TOKEN_TILES).step_by(2) {
            if first > 0 {
                out.line(&format!("s_cmp_le_u32 s20, {}", 16 * first));
                out.line(&format!("s_cbranch_scc1 .Lspan{set}"));
            }
            let more = first + 2 < TOKEN_TILES;
            if more {
                ask_shared(&mut out, set, first + 2);
                ask_shared(&mut out, set, first + 3);
            }
            out.line(&format!(
                "s_wait_dscnt {}",
                if more { 2 * STEPS } else { 0 }
            ));
            for tile in first..first + 2 {
                for (step, rows) in
                    (0..STEPS).flat_map(|step| (0..ROW_TILES).map(move |rows| (step, rows)))
                {
                    let (part, token, weight) =
                        (PART + 8 * rows, shared(tile, step), matrix(set, rows, step));
                    let start = match step {
                        0 => "0".to_owned(),
                        _ => format!("v[{part}:{}]", part + 7),
                    };
                    out.line(&format!(
                        "v_wmma_f32_16x16x16_bf16 v[{part}:{}], v[{token}:{}], v[{weight}:{}], {start}",
                        part + 7,
                        token + 3,
                        weight + 3,
                    ));
                }
                for (rows, e) in
                    (0..ROW_TILES).flat_map(|rows| (0..8).step_by(2).map(move |e| (rows, e)))
                {
                    let (sum, part) = (total(tile, rows) + e, PART + 8 * rows + e);
                    out.line(&format!(
                        "v_dual_add_f32 v{sum}, v{sum}, v{part} :: v_dual_add_f32 v{}, v{}, v{}",
                        sum + 1,
                        sum + 1,
                        part + 1
                    ));
                }
            }
        }
        out.label(&format!(".Lspan{set}"));
        share(&mut out, 1 - set);
    }
    ops(
        &mut out,
        "s_sub_u32 s24, s24, 1
s_cmp_eq_u32 s24, 0
s_cbranch_scc0 .Lturn",
    );
    out.comment("a one in the fault word of a token row with a value that BF16 does not hold");
    for tile in 0..OWN_TILES {
        ops(
            &mut out,
            &format!(
                "s_lshl_b32 s23, s46, 4
s_add_u32 s23, s23, {}
v_add_nc_u32 v4, s23, v6
v_min_u32 v4, s22, v4
v_lshlrev_b32 v4, 2, v4
v_mov_b32 v5, 1
v_cmpx_ngt_f32 s62, v{}
global_store_dword v4, v5, s[48:49]
s_mov_b32 exec_lo, -1",
                16 * WAVES * tile,
                PEAK + tile
            ),
        );
    }
    out.comment("v5 the lane's place in its token's row, v4 the token");
    ops(
        &mut out,
        "s_wait_loadcnt 0
v_lshlrev_b32 v4, 3, v7
v_mul_u32_u24 v5, s15, v4
v_lshl_add_u32 v5, v6, 2, v5",
    );
    for tile in 0..TOKEN_TILES {
        if tile > 0 {
            ops(
                &mut out,
                &format!(
                    "s_cmp_le_u32 s20, {}
s_cbranch_scc1 .Ldone
s_mul_i32 s22, s15, 9
v_add_nc_u32 v4, 9, v4
v_add_nc_u32 v5, s22, v5",
                    16 * tile
                ),
            );
        }
        unbounded(&mut out, total(tile, 0), tile);
        if activated {
            for at in 0..8 * ROW_TILES {
                activation(&mut out, total(tile, 0) + at, OWN);
            }
        }
        for e in 0..8 {
            if e > 0 {
                out.line("v_add_nc_u32 v4, 1, v4");
                out.line("v_add_nc_u32 v5, s15, v5");
            }
            out.line("v_cmpx_gt_u32 s20, v4");
            for rows in 0..ROW_TILES {
                out.line(&format!(
                    "global_store_dword v5, v{}, s[8:9] offset:{}",
                    total(tile, rows) + e,
                    64 * rows
                ));
            }
            out.line("s_mov_b32 exec_lo, -1");
        }
    }
    out.label(".Ldone");
    out.line("s_endpgm");
    out.finish()
}
