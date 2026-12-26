// =============================================================================
// File: nano_bf16_product.rs
// Description: The product of NemoChonk Nano's routers and index gates on gfx1201's BF16 matrix unit: 128 rows of an F32 or BF16 matrix by sixteen FP32 token rows a wave.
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

use super::nano_product::ops;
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
