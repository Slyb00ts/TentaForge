// =============================================================================
// File: nano_sparse.rs
// Description: NemoChonk Nano's sparse attention on gfx1201: the index's query norm, its scores and the choice of 2,048 positions, and the attention of a row over a list of one card's stored positions.
// Example: kernel-forge nano-sparse-scores backends/amd/asm/nano_sparse_scores_gfx1201_v1.s
// =============================================================================

//! **The bits are the host's.** `kernels::nemochonk::sparse` of the AMD crate states each program as a host function, and
//! a permanent test holds the two together bit for bit. FP32 subnormals are kept. No program reads another row, and no
//! sum depends on how many rows or waves a launch has.
//!
//! The index takes four heads of 128 and the attention sixteen heads of 256, both against E4M3 codes. A query is read
//! *turned*: the heads of a column lie together, so one scalar load brings a column of all of them, and the vector
//! registers hold nothing but the stored side and the sums.
//!
//! **The cache of a seat lies in blocks** of [`NANO_BLOCK_POSITIONS`] positions of the pool, on every card at the same
//! number, and the seat's list names them in order. Runs of sixteen positions lie on the cards in turn. A list of
//! positions holds *slots*: the number of a card's block times its distance in units of 256 bytes, and the position's
//! place on the card in it. So a slot leads to the keys and to the values of every layer without the seat's list.

use super::nano_product::ops;
use super::nano_rows::{LOG2_E, sqrt_f32};
use super::sampling::divide_f32;
use crate::asm::{LoadQueue, Source};

/// Columns of a residual row, of a head of the index and of a head of the attention.
const WIDTH: usize = 3072;
pub const NANO_INDEX_COLUMNS: usize = 128;
const ATTENDED_COLUMNS: usize = 256;
/// The most positions a row attends to.
pub const NANO_CHOSEN_POSITIONS: usize = 2048;
/// Positions of a block of the cache, over both cards.
pub const NANO_BLOCK_POSITIONS: usize = 32;

/// `v` of every lane, and of the lane 16, 8, 4, 2 and 1 away, added up. All lanes end with the sum.
fn tree_f64(out: &mut Source, v: u32, t: u32) {
    for step in [16, 8, 4, 2, 1] {
        for half in 0..2 {
            out.line(&if step == 16 {
                format!("v_permlanex16_b32 v{}, v{}, s24, s25", t + half, v + half)
            } else {
                format!(
                    "v_mov_b32_dpp v{}, v{} row_xmask:{step} row_mask:0xf bank_mask:0xf",
                    t + half,
                    v + half
                )
            });
        }
        out.line(&format!(
            "v_add_f64 v[{v}:{0}], v[{v}:{0}], v[{t}:{1}]",
            v + 1,
            t + 1
        ));
    }
}

/// The same over FP32, or over unsigned words.
pub(super) fn tree(out: &mut Source, v: u32, t: u32, kind: &str) {
    out.line(&format!("v_permlanex16_b32 v{t}, v{v}, s24, s25"));
    out.line(&format!("v_add_{kind} v{v}, v{t}, v{v}"));
    for step in [8, 4, 2, 1] {
        out.line(&format!(
            "v_add_{kind}_dpp v{v}, v{v}, v{v} row_xmask:{step} row_mask:0xf bank_mask:0xf"
        ));
    }
}

/// The lanes of `v_permlanex16_b32` in their order, in the scalar pair `first`.
pub(super) fn lanes(out: &mut Source, first: u32) {
    out.line(&format!("s_mov_b32 s{first}, 0x76543210"));
    out.line(&format!("s_mov_b32 s{}, 0xfedcba98", first + 1));
}

/// **The norm of the index's query rows.** Arguments: `0x00` rows of 3,072, `0x08` the gain, `0x10` the bias, `0x18` the
/// normed rows. A wave is a row, a lane every 32nd column. Mean and spread are binary64 sums of 32 chains.
pub fn norm() -> String {
    let mut out = Source::new(
        "nano_sparse_norm_gfx1201_v1.s",
        "The norm of a residual row in front of the Nano index's query matrix.",
    );
    const X: u32 = 32;
    const GAIN: u32 = 128;
    let steps = (WIDTH / 32) as u32;
    let share = (1. / WIDTH as f64).to_bits();
    let floor = 1e-6_f64.to_bits();
    ops(
        &mut out,
        &format!(
            "s_load_dwordx8 s[4:11], s[0:1], 0x0
s_mul_i32 s12, ttmp9, {}
v_and_b32 v0, 31, v0
v_lshlrev_b32 v2, 2, v0
v_add_nc_u32 v1, s12, v2
s_mov_b32 s16, {:#x}
s_mov_b32 s17, {:#x}
s_mov_b32 s18, {:#x}
s_mov_b32 s19, {:#x}
v_mov_b32 v4, 0
v_mov_b32 v5, 0
v_mov_b32 v6, 0
v_mov_b32 v7, 0
s_waitcnt lgkmcnt(0)",
            WIDTH * 4,
            share as u32,
            share >> 32,
            floor as u32,
            floor >> 32
        ),
    );
    lanes(&mut out, 24);
    let load = |out: &mut Source, to: u32, lane: u32, base: u32, steps: std::ops::Range<u32>| {
        for i in steps {
            out.line(&format!(
                "global_load_dword v{}, v{lane}, s[{base}:{}] offset:{}",
                to + i,
                base + 1,
                i * 128
            ));
        }
    };
    load(&mut out, X, 1, 4, 0..steps);
    load(&mut out, GAIN, 2, 6, 0..steps);
    out.line("s_waitcnt vmcnt(0)");
    for i in 0..steps {
        out.line(&format!("v_cvt_f64_f32 v[8:9], v{}", X + i));
        out.line("v_add_f64 v[4:5], v[4:5], v[8:9]");
    }
    tree_f64(&mut out, 4, 10);
    out.line("v_mul_f64 v[4:5], v[4:5], s[16:17]");
    for i in 0..steps {
        out.line(&format!("v_cvt_f64_f32 v[8:9], v{}", X + i));
        out.line("v_add_f64 v[8:9], v[8:9], -v[4:5]");
        out.line("v_fma_f64 v[6:7], v[8:9], v[8:9], v[6:7]");
        out.line(&format!("v_cvt_f32_f64 v{}, v[8:9]", X + i));
    }
    tree_f64(&mut out, 6, 10);
    ops(
        &mut out,
        "v_mul_f64 v[6:7], v[6:7], s[16:17]
v_add_f64 v[6:7], v[6:7], s[18:19]
v_cvt_f32_f64 v12, v[6:7]",
    );
    sqrt_f32(&mut out, 13, 12, 14);
    out.line("v_mov_b32 v12, 1.0");
    divide_f32(&mut out, 3, 12, 13, [14, 15, 16, 17, 18]);
    for i in 0..steps {
        out.line(&format!("v_mul_f32 v{0}, v{0}, v3", X + i));
    }
    // the biases take turns in what the sums used
    let turn = 16;
    for first in (0..steps).step_by(turn) {
        for i in 0..turn as u32 {
            out.line(&format!(
                "global_load_dword v{}, v2, s[8:9] offset:{}",
                8 + i,
                (first + i) * 128
            ));
        }
        out.line("s_waitcnt vmcnt(0)");
        for i in 0..turn as u32 {
            let x = X + first + i;
            out.line(&format!(
                "v_fma_f32 v{x}, v{x}, v{}, v{}",
                GAIN + first + i,
                8 + i
            ));
            out.line(&format!(
                "global_store_dword v1, v{x}, s[10:11] offset:{}",
                (first + i) * 128
            ));
        }
    }
    out.line("s_endpgm");
    out.finish()
}

/// **Rows of heads turned into rows of columns.** Arguments: `0x00` `[rows][heads][columns]`, `0x08`
/// `[rows][columns][heads]`, `0x10` the binary logarithms of heads and columns. A lane writes four heads of eight
/// columns, a wave 1,024 words.
pub fn turn() -> String {
    let mut out = Source::new(
        "nano_sparse_turn_gfx1201_v1.s",
        "Nano queries with the heads of a column together.",
    );
    ops(
        &mut out,
        "s_load_dwordx4 s[4:7], s[0:1], 0x0
s_load_dwordx2 s[8:9], s[0:1], 0x10
v_and_b32 v0, 31, v0
s_lshl_b32 s10, ttmp9, 8
v_lshlrev_b32 v0, 3, v0
v_or_b32 v0, s10, v0
s_waitcnt lgkmcnt(0)
s_add_u32 s11, s8, s9
s_lshl_b32 s12, 1, s8
s_sub_u32 s12, s12, 1
s_lshl_b32 s13, 1, s9
s_sub_u32 s13, s13, 1
s_lshl_b32 s14, 4, s9",
    );
    // a quad is four heads of a column: its number is row, column, head / 4
    for quad in 0..8 {
        let to = 16 + 4 * quad;
        ops(
            &mut out,
            &format!(
                "v_add_nc_u32 v1, {quad}, v0
v_lshlrev_b32 v1, 2, v1
v_lshrrev_b32 v2, s11, v1
v_lshlrev_b32 v2, s11, v2
v_lshrrev_b32 v3, s8, v1
v_and_b32 v3, s13, v3
v_and_b32 v4, s12, v1
v_lshlrev_b32 v4, s9, v4
v_add3_u32 v2, v2, v3, v4
v_lshlrev_b32 v2, 2, v2"
            ),
        );
        for head in 0..4 {
            out.line(&format!("global_load_dword v{}, v2, s[4:5]", to + head));
            if head < 3 {
                out.line("v_add_nc_u32 v2, s14, v2");
            }
        }
    }
    out.line("v_lshlrev_b32 v0, 4, v0");
    out.line("s_waitcnt vmcnt(0)");
    for quad in 0..8 {
        let from = 16 + 4 * quad;
        out.line(&format!(
            "global_store_dwordx4 v0, v[{from}:{}], s[6:7] offset:{}",
            from + 3,
            16 * quad
        ));
    }
    out.line("s_endpgm");
    out.finish()
}

/// Positions whose scores have their largest beside them.
pub const SCORE_TILE: usize = 16;
/// The score of a position no number came out for.
const NO_SCORE: u32 = 0x7fc0_0000;
// *A row of scores* below is `stride + stride / 16` words: the score of each position, then the largest of every sixteen.

/// Rows of queries and sets of 32 positions of a wave of [`scores`], and the columns of a stage of its queries.
const SCORED_ROWS: usize = 2;
const SETS: usize = 4;
const STAGE: usize = 4;

/// **The index scores of every position of a seat for its rows.** Arguments: `0x00` the layer's index codes in the first
/// block, 128 a position, `0x08` turned queries, `[rows][128][4]`, `0x10` four head weights a row, `0x18` a
/// row of scores for each, `0x20` the rows and the stride, `0x28` the pairs of rows and `2^32 / pairs` rounded up,
/// `0x30` the seat's entry, `0x38` the bytes from one block to the next. Workgroup `part * pairs + pair` is 128 positions of
/// two rows, a block a set and a lane a position of each.
///
/// A head's dot is one fused chain in column order. The score adds each dot that is not negative by its weight over the
/// root of 512. A score that is no number is [`NO_SCORE`].
pub fn scores() -> String {
    let mut out = Source::new(
        "nano_sparse_scores_gfx1201_v1.s",
        "The scores of 128 positions of the Nano index for two rows a wave, and the largest of every sixteen.",
    );
    const SUM: usize = 8;
    const COLUMN: usize = 40;
    const CODES: usize = 64;
    ops(
        &mut out,
        "s_load_dwordx8 s[4:11], s[0:1], 0x0
s_load_dwordx8 s[12:19], s[0:1], 0x20
v_and_b32 v0, 31, v0
s_waitcnt lgkmcnt(0)
s_load_dwordx2 s[24:25], s[16:17], 0x8
s_mov_b32 s26, s18
s_mul_hi_u32 s16, ttmp9, s15
s_cmp_eq_u32 s14, 1
s_cselect_b32 s16, ttmp9, s16
s_mul_i32 s17, s16, s14
s_sub_u32 s17, ttmp9, s17
s_lshl_b32 s17, s17, 1
s_lshl_b32 s18, s16, 7
v_or_b32 v1, s18, v0
v_lshlrev_b32 v2, 7, v0
s_lshl_b32 s19, s16, 4
s_waitcnt lgkmcnt(0)
s_load_dwordx4 s[28:31], s[24:25], s19
s_lshl_b32 s19, s17, 4
s_add_u32 s20, s8, s19
s_addc_u32 s21, s9, 0
s_load_dwordx8 s[88:95], s[20:21], 0x0
s_lshl_b32 s19, s17, 11
s_add_u32 s20, s6, s19
s_addc_u32 s21, s7, 0
s_add_u32 s22, s20, 2048
s_addc_u32 s23, s21, 0
s_waitcnt lgkmcnt(0)",
    );
    for set in 0..SETS {
        let base = 96 + 2 * set;
        ops(
            &mut out,
            &format!(
                "s_mul_i32 s{base}, s{block}, s26
s_mul_hi_u32 s{high}, s{block}, s26
s_add_u32 s{base}, s{base}, s4
s_addc_u32 s{high}, s{high}, s5",
                block = 28 + set,
                high = base + 1
            ),
        );
        for quad in 0..8 {
            let v = CODES + 32 * set + 4 * quad;
            out.line(&format!(
                "global_load_dwordx4 v[{v}:{}], v2, s[{base}:{}] offset:{}",
                v + 3,
                base + 1,
                16 * quad
            ));
        }
    }
    for i in 0..SCORED_ROWS * SETS * 4 {
        out.line(&format!("v_mov_b32 v{}, 0", SUM + i));
    }
    let bank = |stage: usize| 24 + (stage % 2) * 32;
    let stages = NANO_INDEX_COLUMNS / STAGE;
    let issue = |out: &mut Source, stage: usize| {
        for row in 0..SCORED_ROWS {
            let to = bank(stage) + 16 * row;
            let base = 20 + 2 * row;
            out.line(&format!(
                "s_load_dwordx16 s[{to}:{}], s[{base}:{}], {:#x}",
                to + 15,
                base + 1,
                stage * STAGE * 16
            ));
        }
    };
    issue(&mut out, 0);
    out.line("s_waitcnt vmcnt(0)");
    for stage in 0..stages {
        out.line("s_waitcnt lgkmcnt(0)");
        if stage + 1 < stages {
            issue(&mut out, stage + 1);
        }
        for set in 0..SETS {
            for pair in 0..STAGE / 2 {
                let to = COLUMN + 4 * set + 2 * pair;
                out.line(&format!(
                    "v_cvt_pk_f32_fp8 v[{to}:{}], v{} op_sel:[{pair},0]",
                    to + 1,
                    CODES + 32 * set + stage
                ));
            }
        }
        for column in 0..STAGE {
            for row in 0..SCORED_ROWS {
                for set in 0..SETS {
                    for pair in 0..2 {
                        let sum = SUM + 16 * row + 4 * set + 2 * pair;
                        let query = bank(stage) + 16 * row + 4 * column + 2 * pair;
                        let code = COLUMN + 4 * set + column;
                        out.line(&format!(
                            "v_dual_fmac_f32 v{sum}, s{query}, v{code} :: v_dual_fmac_f32 v{}, s{}, v{code}",
                            sum + 1,
                            query + 1
                        ));
                    }
                }
            }
        }
    }
    for i in 0..4 * SCORED_ROWS {
        out.line(&format!(
            "v_mul_f32 v{}, 0x3d3504f3, s{}",
            COLUMN + i,
            88 + i
        ));
    }
    // v1 becomes the byte of the position, v2 of the row's place, v6 of the tile's
    ops(
        &mut out,
        "v_lshlrev_b32 v1, 2, v1
v_lshrrev_b32 v7, 4, v1
s_lshr_b32 s20, s13, 4
s_add_u32 s20, s20, s13",
    );
    for row in 0..SCORED_ROWS {
        ops(
            &mut out,
            &format!(
                "s_add_u32 s16, s17, {row}
s_cmp_ge_u32 s16, s12
s_cbranch_scc1 .Ldone
s_mul_i32 s16, s16, s20
s_lshl_b32 s16, s16, 2
v_add_nc_u32 v2, s16, v1
s_lshl_b32 s18, s13, 2
s_add_u32 s18, s18, s16
v_add_nc_u32 v6, s18, v7"
            ),
        );
        for set in 0..SETS {
            out.line("v_mov_b32 v3, 0");
            out.line("v_mov_b32 v4, 0");
            for head in 0..4 {
                let sum = SUM + 16 * row + 4 * set + head;
                out.line(&format!("v_fma_f32 v4, v{sum}, 0, v4"));
                out.line(&format!("v_max_num_f32 v5, 0, v{sum}"));
                out.line(&format!(
                    "v_fma_f32 v3, v5, v{}, v3",
                    COLUMN + 4 * row + head
                ));
            }
            ops(
                &mut out,
                &format!(
                    "v_add_f32 v3, v3, v4
v_cmp_class_f32 vcc_lo, v3, 0x207
v_mov_b32 v4, {NO_SCORE:#x}
v_cndmask_b32 v3, v3, v4, vcc_lo
global_store_dword v2, v3, s[10:11] offset:{}",
                    128 * set
                ),
            );
            for step in [8, 4, 2, 1] {
                out.line(&format!(
                    "v_max_num_f32_dpp v3, v3, v3 row_xmask:{step} row_mask:0xf bank_mask:0xf"
                ));
            }
            ops(
                &mut out,
                &format!(
                    "s_mov_b32 exec_lo, 0x10001
global_store_dword v6, v3, s[10:11] offset:{}
s_mov_b32 exec_lo, -1",
                    8 * set
                ),
            );
        }
    }
    out.label(".Ldone");
    out.line("s_endpgm");
    out.finish()
}

/// **The index's queries as the matrix unit reads them.** Arguments: `0x00` the queries, `[rows][4][128]`, `0x08` four head
/// weights a row, `0x10` their E4M3 codes, `[rows][4][128]`, `0x18` the factors of the heads' dots, `[rows][4]`. A
/// workgroup is a row, eight lanes a head.
///
/// The model states its index over E4M3 queries at a scale that is a power of two. A head's largest number lies in
/// [128, 256) before it is rounded, and its factor is the weight over the root of 512 and over that scale. The factor of a
/// head with something that is no number is [`NO_SCORE`].
pub fn seek() -> String {
    let mut out = Source::new(
        "nano_sparse_seek_gfx1201_v1.s",
        "The Nano index's query heads as E4M3 codes, and the factors of their dots.",
    );
    const X: u32 = 16;
    ops(
        &mut out,
        "s_load_dwordx8 s[4:11], s[0:1], 0x0
v_and_b32 v0, 31, v0
s_lshl_b32 s12, ttmp9, 11
v_lshlrev_b32 v1, 6, v0
v_add_nc_u32 v1, s12, v1
s_lshl_b32 s13, ttmp9, 9
v_lshlrev_b32 v2, 4, v0
v_add_nc_u32 v2, s13, v2
s_lshl_b32 s14, ttmp9, 4
v_lshrrev_b32 v3, 3, v0
v_lshlrev_b32 v3, 2, v3
v_add_nc_u32 v3, s14, v3
s_waitcnt lgkmcnt(0)",
    );
    for quad in 0..4 {
        let to = X + 4 * quad;
        out.line(&format!(
            "global_load_dwordx4 v[{to}:{}], v1, s[4:5] offset:{}",
            to + 3,
            16 * quad
        ));
    }
    out.line("global_load_dword v4, v3, s[6:7]");
    out.line("s_waitcnt vmcnt(0)");
    out.comment(
        "v5 the largest number of the head, v6 zero where each of them and the weight is one",
    );
    out.line("v_mov_b32 v5, 0");
    out.line("v_mul_f32 v6, 0, v4");
    for i in 0..16 {
        out.line(&format!("v_max_num_f32 v5, v5, |v{}|", X + i));
        out.line(&format!("v_fma_f32 v6, v{}, 0, v6", X + i));
    }
    for step in [4, 2, 1] {
        for (op, v) in [("max_num", 5), ("add", 6)] {
            out.line(&format!(
                "v_{op}_f32_dpp v{v}, v{v}, v{v} row_xmask:{step} row_mask:0xf bank_mask:0xf"
            ));
        }
    }
    ops(
        &mut out,
        "v_frexp_exp_i32_f32 v7, v5
v_sub_nc_u32 v8, 8, v7
v_add_nc_u32 v7, -8, v7",
    );
    for i in 0..16 {
        out.line(&format!("v_ldexp_f32 v{0}, v{0}, v8", X + i));
    }
    for quad in 0..4 {
        let (to, from) = (12 + quad, X + 4 * quad);
        out.line(&format!("v_cvt_pk_fp8_f32 v{to}, v{from}, v{}", from + 1));
        out.line(&format!(
            "v_cvt_pk_fp8_f32 v{to}, v{}, v{} op_sel:[0,0,1]",
            from + 2,
            from + 3
        ));
    }
    ops(
        &mut out,
        &format!(
            "global_store_dwordx4 v2, v[12:15], s[8:9]
v_mul_f32 v4, 0x3d3504f3, v4
v_ldexp_f32 v4, v4, v7
v_cmp_class_f32 vcc_lo, v6, 0x207
v_mov_b32 v5, {NO_SCORE:#x}
v_cndmask_b32 v4, v4, v5, vcc_lo
s_mov_b32 exec_lo, 0x1010101
global_store_dword v3, v4, s[10:11]
s_endpgm"
        ),
    );
    out.finish()
}

/// Rows and positions of a wave of [`matched`].
pub const NANO_MATCHED_ROWS: usize = 32;
pub const NANO_MATCHED_POSITIONS: usize = 512;
/// Rows of a tile of queries, and the tiles of a wave.
const MATCHED_TILE: usize = 4;
const MATCHED_TILES: usize = NANO_MATCHED_ROWS / MATCHED_TILE;

/// **The index scores of [`scores`] on the matrix unit**, over the codes and the factors of [`seek`]. Arguments: `0x00` the
/// layer's index codes in the first block, 128 a position, `0x08` the queries' codes, `0x10` the factors, `0x18` a
/// row of scores for each, `0x20` the rows and the stride, `0x28` the bands of [`NANO_MATCHED_ROWS`] rows and
/// `2^32 / bands` rounded up, `0x30` the seat's entry, `0x38` the bytes from one block to the next. Workgroup
/// `part * bands + band` is [`NANO_MATCHED_POSITIONS`] positions of a band.
///
/// A tile is sixteen heads, those of four rows, by sixteen positions. A dot is eight sums of sixteen products behind one
/// another, columns `8 i` to `8 i + 8` and `64 + 8 i` to `72 + 8 i` in the `i`th, whatever rows and positions lie beside it.
/// The score is a fused chain of the dots that are not negative by their factors. The codes and factors of up to three
/// rows behind the last one are read, and nothing is stored for them.
pub fn matched() -> String {
    let mut out = Source::new(
        "nano_sparse_match_gfx1201_v1.s",
        "The scores of 512 positions of the Nano index for up to 32 rows a wave, on the matrix unit.",
    );
    const BLOCKS: usize = NANO_MATCHED_POSITIONS / NANO_BLOCK_POSITIONS;
    const DOTS: usize = 8;
    const KEYS: [usize; 2] = [16, 32];
    const QUERIES: usize = 48;
    const FACTORS: usize = 178;
    const NAMES: usize = 32;
    const ROWS: usize = 48;
    const EVEN: usize = 80;
    const ODD: usize = 88;
    const TOP: usize = 96;
    ops(
        &mut out,
        "s_load_dwordx8 s[4:11], s[0:1], 0x0
s_load_dwordx8 s[12:19], s[0:1], 0x20
v_and_b32 v0, 31, v0
s_waitcnt lgkmcnt(0)
s_mov_b32 s26, s18
s_load_dwordx2 s[24:25], s[16:17], 0x8
s_mul_hi_u32 s16, ttmp9, s15
s_cmp_eq_u32 s14, 1
s_cselect_b32 s16, ttmp9, s16
s_mul_i32 s17, s16, s14
s_sub_u32 s17, ttmp9, s17
s_lshl_b32 s17, s17, 5
s_sub_u32 s27, s12, s17
s_min_u32 s27, s27, 32
s_lshr_b32 s28, s13, 4
s_add_u32 s28, s28, s13
s_lshl_b32 s28, s28, 2
s_lshl_b32 s18, s17, 9
s_add_u32 s6, s6, s18
s_addc_u32 s7, s7, 0
s_lshl_b32 s18, s17, 4
s_add_u32 s8, s8, s18
s_addc_u32 s9, s9, 0
v_and_b32 v4, 15, v0
v_lshrrev_b32 v5, 4, v0
v_lshlrev_b32 v1, 7, v4
v_lshl_add_u32 v1, v5, 6, v1
v_lshlrev_b32 v6, 5, v5
s_lshl_b32 s18, s16, 6
s_waitcnt lgkmcnt(0)
s_load_dwordx16 s[32:47], s[24:25], s18",
    );
    out.comment("v2 the byte of the lane's position in the scores of its row's tile, v3 the one of the tile's largest");
    ops(
        &mut out,
        "s_lshl_b32 s18, s16, 11
v_lshl_add_u32 v2, v4, 2, s18
s_lshl_b32 s18, s28, 1
v_mul_u32_u24 v5, s18, v5
v_add_nc_u32 v2, v2, v5
s_lshl_b32 s18, s16, 7
s_lshl_b32 s19, s13, 2
s_add_u32 s18, s18, s19
v_lshrrev_b32 v5, 3, v0
v_mul_lo_u32 v5, s28, v5
v_add_nc_u32 v3, s18, v5
s_mov_b32 vcc_lo, 0xff00ff00
s_mul_i32 s18, s17, s28
s_add_u32 s10, s10, s18
s_addc_u32 s11, s11, 0",
    );
    for tile in 0..MATCHED_TILES {
        for (row, base) in [
            (4 * tile, ROWS + 4 * tile),
            (4 * tile + 1, ROWS + 4 * tile + 2),
        ] {
            ops(
                &mut out,
                &format!(
                    "s_mul_i32 s18, s28, {row}
s_add_u32 s{base}, s10, s18
s_addc_u32 s{}, s11, 0",
                    base + 1
                ),
            );
        }
        let first = tile * MATCHED_TILE;
        // which of the tile's rows there are: rows 0 and 1 lie in the lower lanes, 2 and 3 in the upper ones
        ops(
            &mut out,
            &format!(
                "s_cmp_gt_u32 s27, {}
s_cselect_b32 s{}, -1, 0xffff
s_cmp_gt_u32 s27, {}
s_cselect_b32 s18, 0xffff, 0
s_cmp_gt_u32 s27, {}
s_cselect_b32 s{odd}, -1, s18
s_sub_u32 s18, s27, {first}
s_min_u32 s18, s18, 4
s_lshl_b32 s18, s18, 3
s_sub_u32 s18, 32, s18
s_lshr_b32 s{}, 0x1010101, s18",
                first + 2,
                EVEN + tile,
                first + 1,
                first + 3,
                TOP + tile,
                odd = ODD + tile,
            ),
        );
        for quad in 0..4 {
            let to = QUERIES + 16 * tile + 4 * quad;
            out.line(&format!(
                "global_load_dwordx4 v[{to}:{}], v1, s[6:7] offset:{}",
                to + 3,
                2048 * tile + 16 * quad
            ));
        }
        for quad in 0..2 {
            let to = FACTORS + 8 * tile + 4 * quad;
            out.line(&format!(
                "global_load_dwordx4 v[{to}:{}], v6, s[8:9] offset:{}",
                to + 3,
                64 * tile + 16 * quad
            ));
        }
        if tile + 1 < MATCHED_TILES {
            out.line(&format!("s_cmp_le_u32 s27, {}", first + MATCHED_TILE));
            out.line("s_cbranch_scc1 .Lasked");
        }
    }
    out.label(".Lasked");
    let keys = |out: &mut Source, tile: usize| {
        for quad in 0..4 {
            let to = KEYS[tile] + 4 * quad;
            out.line(&format!(
                "global_load_dwordx4 v[{to}:{}], v1, s[20:21] offset:{}",
                to + 3,
                2048 * tile + 16 * quad
            ));
        }
    };
    // the place of block `s29 + ahead`
    let block = |out: &mut Source, ahead: usize| {
        ops(
            out,
            &format!(
                "s_mov_b32 m0, s29
s_movrels_b32 s18, s{}
s_mul_i32 s20, s18, s26
s_mul_hi_u32 s21, s18, s26
s_add_u32 s20, s20, s4
s_addc_u32 s21, s21, s5",
                NAMES + ahead
            ),
        );
    };
    out.line("s_waitcnt lgkmcnt(0)");
    out.line("s_mov_b32 s29, 0");
    block(&mut out, 0);
    keys(&mut out, 0);
    keys(&mut out, 1);
    out.label(".Lblock");
    for (tile, keyed) in KEYS.into_iter().enumerate() {
        if tile == 0 {
            out.line("s_waitcnt vmcnt(4)");
        } else {
            out.line(&format!("s_cmp_eq_u32 s29, {}", BLOCKS - 1));
            out.line("s_cbranch_scc1 .Llast");
            block(&mut out, 1);
            keys(&mut out, 0);
            out.line("s_waitcnt vmcnt(4)");
            out.line("s_branch .Lread");
            out.label(".Llast");
            out.line("s_waitcnt vmcnt(0)");
            out.label(".Lread");
        }
        for asked in 0..MATCHED_TILES {
            if asked > 0 {
                out.line(&format!("s_cmp_le_u32 s27, {}", asked * MATCHED_TILE));
                out.line(&format!("s_cbranch_scc1 .Lscored{tile}"));
            }
            for part in 0..8 {
                let (query, key) = (QUERIES + 16 * asked + 2 * part, keyed + 2 * part);
                let before = if part == 0 {
                    "0".to_owned()
                } else {
                    format!("v[{DOTS}:{}]", DOTS + 7)
                };
                out.line(&format!(
                    "v_wmma_f32_16x16x16_fp8_fp8 v[{DOTS}:{}], v[{query}:{}], v[{key}:{}], {before}",
                    DOTS + 7,
                    query + 1,
                    key + 1
                ));
            }
            for pair in 0..4 {
                let dot = DOTS + 2 * pair;
                out.line(&format!(
                    "v_dual_max_num_f32 v{dot}, 0, v{dot} :: v_dual_max_num_f32 v{0}, 0, v{0}",
                    dot + 1
                ));
            }
            // v4 the even row of the lane, v5 the odd one
            let factor = FACTORS + 8 * asked;
            out.line(&format!("v_fma_f32 v4, v{DOTS}, v{factor}, 0"));
            out.line(&format!("v_fma_f32 v5, v{}, v{}, 0", DOTS + 4, factor + 4));
            for head in 1..4 {
                out.line(&format!(
                    "v_dual_fmac_f32 v4, v{}, v{} :: v_dual_fmac_f32 v5, v{}, v{}",
                    DOTS + head,
                    factor + head,
                    factor + 4 + head,
                    DOTS + 4 + head
                ));
            }
            for (to, from) in [(6, 4), (7, 5)] {
                out.line(&format!(
                    "v_max_num_f32_dpp v{to}, v{from}, v{from} row_xmask:8 row_mask:0xf bank_mask:0xf"
                ));
            }
            out.line("v_cndmask_b32 v6, v6, v7, vcc_lo");
            for step in [4, 2, 1] {
                out.line(&format!(
                    "v_max_num_f32_dpp v6, v6, v6 row_xmask:{step} row_mask:0xf bank_mask:0xf"
                ));
            }
            let base = ROWS + 4 * asked;
            ops(
                &mut out,
                &format!(
                    "s_mov_b32 exec_lo, s{}
global_store_dword v2, v4, s[{base}:{}] offset:{}
s_mov_b32 exec_lo, s{}
global_store_dword v2, v5, s[{}:{}] offset:{}
s_mov_b32 exec_lo, s{}
global_store_dword v3, v6, s[{base}:{}] offset:{}
s_mov_b32 exec_lo, -1",
                    EVEN + asked,
                    base + 1,
                    64 * tile,
                    ODD + asked,
                    base + 2,
                    base + 3,
                    64 * tile,
                    TOP + asked,
                    base + 1,
                    4 * tile
                ),
            );
        }
        out.label(&format!(".Lscored{tile}"));
    }
    ops(
        &mut out,
        &format!(
            "s_cmp_eq_u32 s29, {}
s_cbranch_scc1 .Ldone",
            BLOCKS - 1
        ),
    );
    block(&mut out, 1);
    keys(&mut out, 1);
    ops(
        &mut out,
        "s_add_u32 s29, s29, 1
v_add_nc_u32 v2, 0x80, v2
v_add_nc_u32 v3, 8, v3
s_branch .Lblock",
    );
    out.label(".Ldone");
    out.line("s_endpgm");
    out.finish()
}

/// Waves of a workgroup of [`select`], and its local memory.
pub const SELECT_WAVES: usize = 16;
pub const NANO_SPARSE_SELECT_SEGMENT: usize = TILES + SLOTS * 4;
/// Bits of a digit and its bins.
const DIGIT: usize = 8;
const BINS: usize = 1 << DIGIT;
/// The histograms, one a round of each of two walks.
const ROUNDS: usize = 32 / DIGIT;
/// The bytes behind them: the range of each walk, two counts of every wave for each of five uses, and the row's tiles.
const RANGES: usize = 2 * ROUNDS * BINS * 4;
const COUNTS: usize = RANGES + 16;
const TILES: usize = COUNTS + 5 * SELECT_WAVES * 8;
/// The most registers of a wave with the largest scores of tiles, 32 in each, and with the scores of two tiles in each. A
/// walk takes [`LEAP`] at once. The names of the first kind's tiles lie in as many registers behind them.
const LEAP: usize = 4;
const TOP_REGISTERS: usize = 32;
/// The tiles whose largest scores the waves hold at once. A row that sees more whole tiles walks them in rounds.
const TOP_TILES: usize = 32 * SELECT_WAVES * TOP_REGISTERS;
const OWN_REGISTERS: usize = (NANO_CHOSEN_POSITIONS + 1)
    .div_ceil(2 * SELECT_WAVES)
    .next_multiple_of(LEAP);
/// Places for the tiles of all waves.
const SLOTS: usize = 2 * OWN_REGISTERS * SELECT_WAVES;
const _: () = assert!(2 * TOP_REGISTERS <= OWN_REGISTERS && TOP_REGISTERS.is_multiple_of(LEAP));
// A round has room for tiles behind those the ones before it kept, however many there are.
const _: () = assert!(TOP_TILES > NANO_CHOSEN_POSITIONS);
const _: () = assert!(NANO_CHOSEN_POSITIONS.is_multiple_of(32 * LEAP));
// Between two rounds each lane clears eight bytes of the first walk's histograms.
const _: () = assert!(ROUNDS * BINS * 4 == 32 * SELECT_WAVES * 8);

fn barrier(out: &mut Source) {
    ops(
        out,
        "s_wait_dscnt 0x0\ns_barrier_signal -1\ns_barrier_wait 0xffff",
    );
}

/// Scalar registers of [`select`]: the row's visible positions, the registers of a walk and the first place of the wave
/// in it, the lower edge of the bin that has the threshold, the bits below a digit, how many are still to be found, the
/// wave, the threshold, how many at it are kept by all waves and by this one, the histogram of the round and a bound of
/// the threshold.
const VISIBLE: u32 = 23;
const HELD: u32 = 32;
const FIRST: u32 = 33;
const BASE: u32 = 26;
const SHIFT: u32 = 27;
const NEED: u32 = 28;
const WAVE: u32 = 29;
const EDGE: u32 = 38;
const TIES: u32 = 39;
const SHARE: u32 = 36;
const BANK: u32 = 37;
const BOUND: u32 = 57;
/// Those of a round over the tiles: the first tile no round has read, how many kept ones lie in front, how many tiles the
/// round has, and what is between a place behind the kept ones and its tile.
const UNREAD: u32 = 61;
const FRONT: u32 = 62;
const ROUND: u32 = 63;
const AHEAD: u32 = 68;
/// Vector registers: the lane, its place in a tile and the half it is in, one, four times the lane, and the scores.
const LANE: u32 = 0;
const PLACE: u32 = 1;
const HALF_OF: u32 = 2;
const ONE: u32 = 3;
const WORD_OF: u32 = 10;
const HELD_SCORES: u32 = 44;

/// `body` for each of the wave's registers, which are a multiple of [`LEAP`].
fn over_held(out: &mut Source, name: &str, most: usize, body: impl Fn(&mut Source, u32, usize)) {
    over(out, name, HELD, most, body);
}

/// `body` for as many of the wave's registers as the scalar register `count` says, a multiple of [`LEAP`] and not zero.
fn over(
    out: &mut Source,
    name: &str,
    count: u32,
    most: usize,
    body: impl Fn(&mut Source, u32, usize),
) {
    for at in 0..most {
        if at > 0 && at % LEAP == 0 {
            out.line(&format!("s_cmp_le_u32 s{count}, {at}"));
            out.line(&format!("s_cbranch_scc1 .L{name}"));
        }
        body(out, HELD_SCORES + at as u32, at);
    }
    out.label(&format!(".L{name}"));
}

/// The numbers in the wave's registers as words that are the smaller the larger the number is. A lane without a number has
/// all ones.
fn ordered(out: &mut Source, name: &str, most: usize) {
    out.line("s_mov_b32 s40, 0x7fffffff");
    over_held(out, name, most, |out, v, _| {
        ops(
            out,
            &format!(
                "v_xor_b32 v4, s40, v{v}
v_cmp_gt_i32 vcc_lo, 0, v{v}
v_cndmask_b32 v{v}, v4, v{v}, vcc_lo"
            ),
        );
    });
}

/// A wave's two counts to all waves, and the sums of those of the waves before it in their place. The sums over all waves
/// are left in `v6` and `v7`.
fn behind(out: &mut Source, area: usize, counts: [u32; 2]) {
    let area = COUNTS + area * SELECT_WAVES * 8;
    ops(
        out,
        &format!(
            "s_mov_b32 exec_lo, 1
v_mov_b32 v4, s{WAVE}
v_lshlrev_b32 v4, 3, v4
v_mov_b32 v6, s{}
v_mov_b32 v7, s{}
ds_store_b64 v4, v[6:7] offset:{area}
s_mov_b32 exec_lo, -1",
            counts[0], counts[1]
        ),
    );
    barrier(out);
    ops(
        out,
        &format!(
            "v_mov_b32 v6, 0
v_mov_b32 v7, 0
s_mov_b32 exec_lo, {:#x}
v_lshlrev_b32 v4, 3, v{LANE}
ds_load_b64 v[6:7], v4 offset:{area}
s_wait_dscnt 0x0
s_mov_b32 exec_lo, -1
v_cmp_gt_u32 vcc_lo, s{WAVE}, v{LANE}
v_cndmask_b32 v8, 0, v6, vcc_lo
v_cndmask_b32 v9, 0, v7, vcc_lo",
            (1_u32 << SELECT_WAVES) - 1
        ),
    );
    for v in 6..10 {
        tree(out, v, 4, "nc_u32");
    }
    ops(
        out,
        &format!(
            "v_readfirstlane_b32 s{}, v8
v_readfirstlane_b32 s{}, v9",
            counts[0], counts[1]
        ),
    );
}

/// **The [`NEED`] smallest words of all waves' registers.** A word is kept where it lies below [`EDGE`], and where it is
/// equal to it for the first [`TIES`] of these, in the order of waves, registers and lanes. There are as many that are not
/// all ones, and none of those the row needs lies at or past [`BOUND`]. A round has a histogram over the bin of the
/// round before it, and the last one is the round whose bin is taken whole or holds one word.
fn sift(out: &mut Source, name: &str, walk: usize, most: usize) {
    ops(out, "v_mov_b32 v42, -1\nv_mov_b32 v43, 0");
    over_held(out, &format!("{name}_ranged"), most, |out, v, _| {
        ops(
            out,
            &format!(
                "v_min_u32 v42, v42, v{v}
v_add_nc_u32 v4, 1, v{v}
v_max_u32 v43, v43, v4"
            ),
        );
    });
    for (v, op) in [(42, "min"), (43, "max")] {
        out.line(&format!("v_permlanex16_b32 v4, v{v}, s24, s25"));
        out.line(&format!("v_{op}_u32 v{v}, v4, v{v}"));
        for step in [8, 4, 2, 1] {
            out.line(&format!(
                "v_{op}_u32_dpp v{v}, v{v}, v{v} row_xmask:{step} row_mask:0xf bank_mask:0xf"
            ));
        }
    }
    let range = RANGES + 8 * walk;
    ops(
        out,
        &format!(
            "s_mov_b32 exec_lo, 1
v_not_b32 v42, v42
v_mov_b32 v4, 0
ds_max_u32 v4, v42 offset:{range}
ds_max_u32 v4, v43 offset:{}
s_mov_b32 exec_lo, -1",
            range + 4
        ),
    );
    barrier(out);
    ops(
        out,
        &format!(
            "v_mov_b32 v4, 0
ds_load_b64 v[42:43], v4 offset:{range}
s_wait_dscnt 0x0
v_readfirstlane_b32 s{BASE}, v42
v_readfirstlane_b32 s40, v43
s_not_b32 s{BASE}, s{BASE}
s_min_u32 s40, s40, s{BOUND}
s_sub_u32 s40, s40, 1
s_sub_u32 s40, s40, s{BASE}
s_or_b32 s40, s40, 1
s_clz_i32_u32 s40, s40
s_sub_u32 s{SHIFT}, {}, s40
s_max_i32 s{SHIFT}, s{SHIFT}, 0
s_mov_b32 s{BANK}, {}",
            32 - DIGIT,
            walk * ROUNDS * BINS * 4
        ),
    );
    out.label(&format!(".L{name}_round"));
    over_held(out, &format!("{name}_binned"), most, |out, v, _| {
        ops(
            out,
            &format!(
                "v_subrev_nc_u32 v4, s{BASE}, v{v}
v_lshrrev_b32 v4, s{SHIFT}, v4
v_cmpx_gt_u32 {BINS}, v4
v_lshl_add_u32 v4, v4, 2, s{BANK}
ds_add_u32 v4, v{ONE}
s_mov_b32 exec_lo, -1"
            ),
        );
    });
    barrier(out);
    out.line("s_mov_b32 s41, 0");
    out.line(&format!("v_add_nc_u32 v5, s{BANK}, v{WORD_OF}"));
    for group in 0..BINS / 32 {
        out.line(&format!(
            "ds_load_b32 v{}, v5 offset:{}",
            12 + group,
            group * 128
        ));
    }
    out.line("s_wait_dscnt 0x0");
    for group in 0..BINS / 32 {
        let count = 12 + group;
        out.line(&format!("v_mov_b32 v4, v{count}"));
        for step in [1, 2, 4, 8] {
            out.line(&format!(
                "v_add_nc_u32_dpp v4, v4, v4 row_shr:{step} bound_ctrl:0"
            ));
        }
        ops(
            out,
            &format!(
                "v_readlane_b32 s42, v4, 15
s_mov_b32 exec_lo, 0xffff0000
v_add_nc_u32 v4, s42, v4
s_mov_b32 exec_lo, -1
v_add_nc_u32 v4, s41, v4
v_cmp_le_u32 vcc_lo, s{NEED}, v4
s_cmp_lg_u32 vcc_lo, 0
s_cbranch_scc1 .L{name}_found{group}
v_readlane_b32 s41, v4, 31"
            ),
        );
    }
    // Unreachable: there are at least as many words as the row needs.
    out.line("s_endpgm");
    for group in 0..BINS / 32 {
        let count = 12 + group;
        out.label(&format!(".L{name}_found{group}"));
        ops(
            out,
            &format!(
                "s_ff1_i32_b32 s43, vcc_lo
v_readlane_b32 s44, v4, s43
v_readlane_b32 s45, v{count}, s43
s_sub_u32 s44, s44, s45
s_sub_u32 s{NEED}, s{NEED}, s44
s_add_u32 s43, s43, {}
s_branch .L{name}_taken",
                32 * group
            ),
        );
    }
    out.label(&format!(".L{name}_taken"));
    ops(
        out,
        &format!(
            "s_lshl_b32 s43, s43, s{SHIFT}
s_add_u32 s{BASE}, s{BASE}, s43
s_cmp_eq_u32 s45, s{NEED}
s_cbranch_scc1 .L{name}_whole
s_cmp_eq_u32 s{SHIFT}, 0
s_cbranch_scc1 .L{name}_one
s_sub_u32 s{SHIFT}, s{SHIFT}, {DIGIT}
s_max_i32 s{SHIFT}, s{SHIFT}, 0
s_add_u32 s{BANK}, s{BANK}, {}
s_branch .L{name}_round",
            BINS * 4
        ),
    );
    out.label(&format!(".L{name}_whole"));
    ops(
        out,
        &format!(
            "s_lshl_b32 s40, 1, s{SHIFT}
s_add_u32 s{EDGE}, s{BASE}, s40
s_cselect_b32 s{EDGE}, -1, s{EDGE}
s_mov_b32 s{TIES}, 0
s_branch .L{name}_sifted"
        ),
    );
    out.label(&format!(".L{name}_one"));
    ops(
        out,
        &format!("s_mov_b32 s{EDGE}, s{BASE}\ns_mov_b32 s{TIES}, s{NEED}"),
    );
    out.label(&format!(".L{name}_sifted"));
}

/// How many words of the wave [`sift`] keeps, in `s34`. Afterwards those are the ones below [`EDGE`]: a kept word that is
/// equal to it becomes zero, and one that is not kept all ones.
fn kept(out: &mut Source, name: &str, walk: usize, most: usize) {
    out.line(&format!("s_cmp_eq_u32 s{TIES}, 0"));
    out.line(&format!("s_cbranch_scc1 .L{name}_settled"));
    out.line("s_mov_b32 s34, 0");
    out.line("s_mov_b32 s35, 0");
    over_held(out, &format!("{name}_tied"), most, |out, v, _| {
        ops(
            out,
            &format!(
                "v_cmp_eq_u32 vcc_lo, s{EDGE}, v{v}
s_bcnt1_i32_b32 s40, vcc_lo
s_add_u32 s34, s34, s40"
            ),
        );
    });
    behind(out, 2 * walk, [34, 35]);
    ops(
        out,
        &format!(
            "s_sub_u32 s{SHARE}, s{TIES}, s34
s_max_i32 s{SHARE}, s{SHARE}, 0"
        ),
    );
    over_held(out, &format!("{name}_shared"), most, |out, v, _| {
        ops(
            out,
            &format!(
                "v_cmp_eq_u32 s46, s{EDGE}, v{v}
v_mbcnt_lo_u32_b32 v4, s46, 0
v_cmp_gt_u32 vcc_lo, s{SHARE}, v4
v_cndmask_b32 v4, -1, 0, vcc_lo
v_cndmask_b32 v{v}, v{v}, v4, s46
s_bcnt1_i32_b32 s46, s46
s_sub_u32 s{SHARE}, s{SHARE}, s46
s_max_i32 s{SHARE}, s{SHARE}, 0"
            ),
        );
    });
    out.line(&format!("s_max_u32 s{EDGE}, s{EDGE}, 1"));
    out.label(&format!(".L{name}_settled"));
    out.line("s_mov_b32 s34, 0");
    out.line("s_mov_b32 s35, 0");
    over_held(out, &format!("{name}_counted"), most, |out, v, _| {
        ops(
            out,
            &format!(
                "v_cmp_gt_u32 vcc_lo, s{EDGE}, v{v}
s_bcnt1_i32_b32 s40, vcc_lo
s_add_u32 s34, s34, s40"
            ),
        );
    });
}

/// **The positions a row attends to.** Arguments: `0x00` the rows of scores, `0x08` the visible positions of
/// each row, `0x10` and `0x18` the lists of the two cards, 2,048 words a row, `0x20` and `0x28` their lengths, `0x30` the fault
/// words, one a row, `0x38` the stride and the distance of two blocks on each card in positions, 16 bits each,
/// `0x40` the entries and `0x48` the bytes from one row's entry to the next. A workgroup is a row. Of more than 2,048
/// visible positions it keeps the 2,048 with the largest scores, of equal ones the earlier, and of no more all, without a
/// look at the scores. A list names slots, in the order of their positions.
///
/// **It reads the scores of 2,048 tiles.** Of more whole tiles than that it takes those with the largest scores at their top,
/// of equal ones the earlier. A position in another tile has as many before it as the row keeps, one in each of these. The
/// tile the row's sight ends in is taken beside them. The waves hold what they read in their registers: the tops of 16,384
/// tiles, and of more tiles in rounds, each of which has the 2,048 that the one before it took in front of the next ones.
pub fn select() -> String {
    let mut out = Source::new(
        "nano_sparse_select_gfx1201_v1.s",
        "The 2,048 visible positions of a Nano row with the largest index scores, as a list for each of two cards.",
    );
    ops(
        &mut out,
        &format!(
            "s_load_dwordx16 s[4:19], s[0:1], 0x0
s_load_dwordx4 s[48:51], s[0:1], 0x40
v_and_b32 v0, 0x3ff, v0
v_lshrrev_b32 v1, 5, v0
v_readfirstlane_b32 s{WAVE}, v1
v_lshlrev_b32 v4, 4, v0
v_mov_b32 v12, 0
v_mov_b32 v13, 0
v_mov_b32 v14, 0
v_mov_b32 v15, 0
v_mov_b32 v16, -1
v_mov_b32 v17, -1
v_mov_b32 v18, -1
v_mov_b32 v19, -1
ds_store_b128 v4, v[12:15]
ds_store_b128 v4, v[16:19] offset:{TILES}
v_cmpx_gt_u32 {}, v0
ds_store_b128 v4, v[12:15] offset:{RANGES}
s_mov_b32 exec_lo, -1
v_cmpx_gt_u32 {}, v0
ds_store_b128 v4, v[16:19] offset:{}
s_mov_b32 exec_lo, -1
v_and_b32 v{LANE}, 31, v0
v_and_b32 v{PLACE}, 15, v{LANE}
v_lshrrev_b32 v{HALF_OF}, 4, v{LANE}
v_mov_b32 v{ONE}, 1
v_lshlrev_b32 v{WORD_OF}, 2, v{LANE}
s_lshl_b32 s30, ttmp9, 2
s_waitcnt lgkmcnt(0)
s_load_dword s{VISIBLE}, s[6:7], s30
s_mul_i32 s31, ttmp9, s50
s_add_u32 s48, s48, s31
s_addc_u32 s49, s49, 0
s_load_dwordx2 s[52:53], s[48:49], 0x8
s_and_b32 s54, s19, 0xffff
s_lshr_b32 s55, s19, 16
s_lshr_b32 s31, s18, 4
s_add_u32 s31, s31, s18
s_mul_i32 s31, s31, ttmp9
s_lshl_b32 s31, s31, 2
s_add_u32 s4, s4, s31
s_addc_u32 s5, s5, 0
s_mov_b32 s{BOUND}, -1
s_mov_b32 s{NEED}, {NANO_CHOSEN_POSITIONS}
s_waitcnt lgkmcnt(0)
s_lshr_b32 s22, s{VISIBLE}, 4",
            (TILES - RANGES).div_ceil(16),
            (SLOTS * 4 - SELECT_WAVES * 32 * 16).div_ceil(16),
            TILES + SELECT_WAVES * 32 * 16,
        ),
    );
    lanes(&mut out, 24);
    barrier(&mut out);
    out.line(&format!("s_cmp_gt_u32 s22, {NANO_CHOSEN_POSITIONS}"));
    out.line("s_cbranch_scc1 .Lmany");
    out.comment("s56 the tiles the row reads: here all it sees");
    ops(
        &mut out,
        &format!(
            "s_add_u32 s56, s{VISIBLE}, 15
s_lshr_b32 s56, s56, 4
s_lshl_b32 s31, s{WAVE}, 5
v_or_b32 v4, s31, v{LANE}"
        ),
    );
    for turn in 0..(NANO_CHOSEN_POSITIONS + 1).div_ceil(32 * SELECT_WAVES) {
        ops(
            &mut out,
            &format!(
                "v_cmpx_gt_u32 s56, v4
v_lshlrev_b32 v5, 2, v4
ds_store_b32 v5, v4 offset:{TILES}
s_mov_b32 exec_lo, -1
v_add_nc_u32 v4, {}, v4",
                32 * SELECT_WAVES
            ),
        );
        if turn == 0 {
            out.line(&format!("s_cmp_le_u32 s56, {}", 32 * SELECT_WAVES));
            out.line("s_cbranch_scc1 .Lnamed");
        }
    }
    out.line("s_branch .Lnamed");
    out.label(".Lmany");
    out.comment("the whole tiles with the largest scores at their top");
    ops(
        &mut out,
        &format!(
            "s_lshl_b32 s31, s18, 2
s_add_u32 s58, s4, s31
s_addc_u32 s59, s5, 0
s_mov_b32 s{UNREAD}, 0
s_mov_b32 s{FRONT}, 0"
        ),
    );
    out.label(".Lwalk");
    ops(
        &mut out,
        &format!(
            "s_sub_u32 s{AHEAD}, s{UNREAD}, s{FRONT}
s_sub_u32 s{ROUND}, s22, s{AHEAD}
s_min_u32 s{ROUND}, s{ROUND}, {TOP_TILES}
s_add_u32 s{HELD}, s{ROUND}, {}
s_lshr_b32 s{HELD}, s{HELD}, {}
s_lshl_b32 s{HELD}, s{HELD}, {}
s_mul_i32 s{FIRST}, s{WAVE}, s{HELD}
s_lshl_b32 s{FIRST}, s{FIRST}, 5
v_add_nc_u32 v5, s{FIRST}, v{LANE}
v_add_nc_u32 v6, s{AHEAD}, v5",
            32 * SELECT_WAVES * LEAP - 1,
            (32 * SELECT_WAVES * LEAP).trailing_zeros(),
            LEAP.trailing_zeros()
        ),
    );
    let named = |v: u32| v + TOP_REGISTERS as u32;
    over_held(&mut out, "tiles", TOP_REGISTERS, |out, v, at| {
        let before = if at == 0 { 6 } else { named(v) - 1 };
        let step = if at == 0 { 0 } else { 32 };
        out.line(&format!("v_add_nc_u32 v{}, {step}, v{before}", named(v)));
    });
    out.comment("the kept tiles in front fill whole registers, a multiple of LEAP in each wave that has any");
    ops(
        &mut out,
        &format!(
            "s_cmp_le_u32 s{FRONT}, s{FIRST}
s_cbranch_scc1 .Lnew
s_sub_u32 s31, s{FRONT}, s{FIRST}
s_lshr_b32 s31, s31, 5
s_min_u32 s31, s31, s{HELD}
v_lshlrev_b32 v4, 2, v5"
        ),
    );
    over(&mut out, "fronts", 31, TOP_REGISTERS, |out, v, at| {
        out.line(&format!(
            "ds_load_b32 v{}, v4 offset:{}",
            named(v),
            TILES + 128 * at
        ));
    });
    out.line("s_wait_dscnt 0x0");
    out.label(".Lnew");
    over_held(&mut out, "tops", TOP_REGISTERS, |out, v, _| {
        ops(
            out,
            &format!(
                "v_mov_b32 v{v}, -1
v_lshlrev_b32 v4, 2, v{}
v_cmpx_gt_u32 s{ROUND}, v5
global_load_dword v{v}, v4, s[58:59]
s_mov_b32 exec_lo, -1
v_add_nc_u32 v5, 32, v5",
                named(v)
            ),
        );
    });
    out.line("s_waitcnt vmcnt(0)");
    ordered(&mut out, "topped", TOP_REGISTERS);
    sift(&mut out, "top", 0, TOP_REGISTERS);
    kept(&mut out, "top", 0, TOP_REGISTERS);
    behind(&mut out, 1, [34, 35]);
    over_held(&mut out, "top_named", TOP_REGISTERS, |out, v, _| {
        ops(
            out,
            &format!(
                "v_cmp_gt_u32 vcc_lo, s{EDGE}, v{v}
s_mov_b32 exec_lo, vcc_lo
v_mbcnt_lo_u32_b32 v4, vcc_lo, s34
v_lshlrev_b32 v4, 2, v4
ds_store_b32 v4, v{} offset:{TILES}
s_mov_b32 exec_lo, -1
s_bcnt1_i32_b32 s46, vcc_lo
s_add_u32 s34, s34, s46",
                named(v)
            ),
        );
    });
    out.comment("a round over the next tiles finds no count of this one");
    ops(
        &mut out,
        &format!(
            "s_add_u32 s{UNREAD}, s{AHEAD}, s{ROUND}
s_cmp_ge_u32 s{UNREAD}, s22
s_cbranch_scc1 .Lwalked
s_mov_b32 s{FRONT}, {NANO_CHOSEN_POSITIONS}
s_mov_b32 s{NEED}, {NANO_CHOSEN_POSITIONS}
s_lshl_b32 s31, s{WAVE}, 5
v_or_b32 v4, s31, v{LANE}
v_lshlrev_b32 v4, 3, v4
v_mov_b32 v6, 0
v_mov_b32 v7, 0
ds_store_b64 v4, v[6:7]
s_mov_b32 exec_lo, 1
v_mov_b32 v4, 0
ds_store_b64 v4, v[6:7] offset:{RANGES}
s_mov_b32 exec_lo, -1"
        ),
    );
    barrier(&mut out);
    out.line("s_branch .Lwalk");
    out.label(".Lwalked");
    out.comment("nothing the row keeps lies past the last tile's top, and the tile its sight ends in comes last");
    ops(
        &mut out,
        &format!(
            "s_add_u32 s{BOUND}, s{EDGE}, 1
s_mov_b32 s{NEED}, {NANO_CHOSEN_POSITIONS}
s_mov_b32 exec_lo, 1
v_mov_b32 v4, {}
v_mov_b32 v5, s22
ds_store_b32 v4, v5 offset:{TILES}
s_mov_b32 exec_lo, -1
s_mov_b32 s56, {}",
            NANO_CHOSEN_POSITIONS * 4,
            NANO_CHOSEN_POSITIONS + 1
        ),
    );
    out.label(".Lnamed");
    barrier(&mut out);
    out.comment("two tiles a register");
    ops(
        &mut out,
        &format!(
            "s_add_u32 s{HELD}, s56, {}
s_lshr_b32 s{HELD}, s{HELD}, {}
s_lshl_b32 s{HELD}, s{HELD}, {}
s_mul_i32 s{FIRST}, s{WAVE}, s{HELD}
s_lshl_b32 s{FIRST}, s{FIRST}, 1
v_add_nc_u32 v5, s{FIRST}, v{HALF_OF}
v_lshlrev_b32 v5, 2, v5",
            2 * SELECT_WAVES * LEAP - 1,
            (2 * SELECT_WAVES * LEAP).trailing_zeros(),
            LEAP.trailing_zeros()
        ),
    );
    over_held(&mut out, "own_named", OWN_REGISTERS, |out, v, at| {
        out.line(&format!("ds_load_b32 v{v}, v5 offset:{}", TILES + 8 * at));
    });
    out.line("s_wait_dscnt 0x0");
    out.line(&format!("s_cmp_le_u32 s{VISIBLE}, {NANO_CHOSEN_POSITIONS}"));
    out.line("s_cselect_b32 s60, -1, 0");
    over_held(&mut out, "own", OWN_REGISTERS, |out, v, _| {
        ops(
            out,
            &format!(
                "v_lshl_or_b32 v{v}, v{v}, 4, v{PLACE}
v_cmp_gt_u32 vcc_lo, s{VISIBLE}, v{v}
v_lshlrev_b32 v4, 2, v{v}
v_cndmask_b32 v{v}, -1, 0, vcc_lo
s_andn2_b32 exec_lo, vcc_lo, s60
global_load_dword v{v}, v4, s[4:5]
s_mov_b32 exec_lo, -1"
            ),
        );
    });
    out.line("s_waitcnt vmcnt(0)");
    out.comment(
        "a row that sees no more than it keeps has zeros for its positions, which lie below one",
    );
    ops(
        &mut out,
        &format!(
            "s_mov_b32 s{EDGE}, 1
s_mov_b32 s{TIES}, 0
s_cmp_lg_u32 s60, 0
s_cbranch_scc1 .Lown_sifted"
        ),
    );
    ordered(&mut out, "own_ordered", OWN_REGISTERS);
    sift(&mut out, "own", 1, OWN_REGISTERS);
    unsound(&mut out);
    kept(&mut out, "own", 1, OWN_REGISTERS);
    behind(&mut out, 3, [34, 35]);
    out.comment("the kept positions in their order, where the histograms were");
    ops(
        &mut out,
        &format!(
            "v_add_nc_u32 v5, s{FIRST}, v{HALF_OF}
v_lshlrev_b32 v5, 2, v5"
        ),
    );
    over_held(&mut out, "own_listed", OWN_REGISTERS, |out, v, at| {
        ops(
            out,
            &format!(
                "v_cmp_gt_u32 vcc_lo, s{EDGE}, v{v}
s_cbranch_vccz .Lnone{at}
s_mov_b32 exec_lo, vcc_lo
ds_load_b32 v6, v5 offset:{}
v_mbcnt_lo_u32_b32 v4, vcc_lo, s34
v_lshlrev_b32 v4, 2, v4
s_bcnt1_i32_b32 s46, vcc_lo
s_add_u32 s34, s34, s46
s_wait_dscnt 0x0
v_lshl_or_b32 v6, v6, 4, v{PLACE}
ds_store_b32 v4, v6
s_mov_b32 exec_lo, -1",
                TILES + 8 * at
            ),
        );
        out.label(&format!(".Lnone{at}"));
    });
    barrier(&mut out);
    out.comment("a wave takes 128 of them behind each other: s60 how many there are, s46 the first one's place");
    const LISTED: u32 = 12;
    const TURNS: usize = NANO_CHOSEN_POSITIONS / (32 * SELECT_WAVES);
    ops(
        &mut out,
        &format!(
            "s_min_u32 s60, s{VISIBLE}, {NANO_CHOSEN_POSITIONS}
s_lshl_b32 s46, s{WAVE}, {}
v_add_nc_u32 v5, s46, v{LANE}
v_lshlrev_b32 v4, 2, v5
s_mov_b32 s34, 0
s_mov_b32 s35, 0",
            (32 * TURNS).trailing_zeros()
        ),
    );
    for turn in 0..TURNS {
        out.line(&format!(
            "ds_load_b32 v{}, v4 offset:{}",
            LISTED + turn as u32,
            128 * turn
        ));
    }
    out.line("s_wait_dscnt 0x0");
    for turn in 0..TURNS {
        // the kept positions of a register, of even tiles and of odd ones, and the blocks they lie in
        let (v, near, far) = (LISTED + turn as u32, 40 + turn, 64 + turn);
        ops(
            &mut out,
            &format!(
                "v_cmp_gt_u32 s{far}, s60, v5
v_add_nc_u32 v5, 32, v5
v_bfe_u32 v6, v{v}, 4, 1
v_cmp_eq_u32 vcc_lo, 0, v6
s_and_b32 s{near}, s{far}, vcc_lo
s_andn2_b32 s{far}, s{far}, vcc_lo
s_bcnt1_i32_b32 s47, s{near}
s_add_u32 s34, s34, s47
s_bcnt1_i32_b32 s47, s{far}
s_add_u32 s35, s35, s47
s_or_b32 exec_lo, s{near}, s{far}
v_lshrrev_b32 v6, 5, v{v}
v_lshlrev_b32 v6, 2, v6
global_load_dword v{}, v6, s[52:53]
s_mov_b32 exec_lo, -1
v_and_b32 v{v}, 15, v{v}",
                v + TURNS as u32
            ),
        );
    }
    behind(&mut out, 4, [34, 35]);
    ops(
        &mut out,
        &format!(
            "s_cmp_lg_u32 s{WAVE}, 0
s_cbranch_scc1 .Lcounted
s_mov_b32 exec_lo, 1
v_mov_b32 v4, s30
global_store_dword v4, v6, s[12:13]
global_store_dword v4, v7, s[14:15]
s_mov_b32 exec_lo, -1"
        ),
    );
    out.label(".Lcounted");
    ops(
        &mut out,
        &format!(
            "s_mul_i32 s31, ttmp9, {}
s_add_u32 s8, s8, s31
s_addc_u32 s9, s9, 0
s_add_u32 s10, s10, s31
s_addc_u32 s11, s11, 0
s_wait_loadcnt 0x0",
            NANO_CHOSEN_POSITIONS * 4
        ),
    );
    for turn in 0..TURNS {
        let v = LISTED + turn as u32;
        for card in 0..2 {
            let (total, list, own) = (34 + card, 8 + 2 * card, [40, 64][card] + turn);
            ops(
                &mut out,
                &format!(
                    "s_mov_b32 exec_lo, s{own}
v_mul_lo_u32 v4, v{}, s{}
v_add_nc_u32 v4, v4, v{v}
v_mbcnt_lo_u32_b32 v6, s{own}, s{total}
v_lshlrev_b32 v6, 2, v6
global_store_dword v6, v4, s[{list}:{}]
s_bcnt1_i32_b32 s46, s{own}
s_add_u32 s{total}, s{total}, s46",
                    v + TURNS as u32,
                    54 + card,
                    list + 1
                ),
            );
        }
    }
    out.line("s_endpgm");
    out.finish()
}

/// Notes the fault of a row whose scores decided and had one that is no number among the read ones: it orders before every
/// number.
fn unsound(out: &mut Source) {
    ops(
        out,
        &format!(
            "v_mov_b32 v4, 0
ds_load_b32 v4, v4 offset:{}
s_wait_dscnt 0x0
v_not_b32 v4, v4
v_readfirstlane_b32 s40, v4
s_cmp_gt_u32 s40, 0x7fffff
s_cbranch_scc1 .Lsound
s_mov_b32 exec_lo, 1
v_mov_b32 v4, s30
global_store_dword v4, v{ONE}, s[16:17]
s_mov_b32 exec_lo, -1",
            RANGES + 8
        ),
    );
    out.label(".Lsound");
}

/// Listed positions of one chain of [`sums`].
pub const NANO_SUM_RUN: usize = 128;

/// Sets of 32 positions of a wave of [`dots`].
const DOT_SETS: usize = 2;

/// The addresses of the codes of a wave's lanes in the pairs from `v[at]` on, those of the first slot for a lane past the
/// row's count. `s18` is the count, `v1` the lane's place in the list, `s[pair:pair + 1]` the list and `s[base:base + 1]`
/// the layer's codes in the first block. The slots go through `v[to..]`.
fn listed(out: &mut Source, (at, to): (u32, u32), (pair, base): (u32, u32), sets: usize) {
    for set in 0..sets as u32 {
        out.line(&format!("v_add_nc_u32 v{}, {}, v1", to + set, 32 * set));
        out.line(&format!("v_cmp_gt_u32 s{}, s18, v{}", 20 + set, to + set));
        out.line(&format!(
            "v_cndmask_b32 v{0}, 0, v{0}, s{1}",
            to + set,
            20 + set
        ));
        out.line(&format!("v_lshlrev_b32 v{0}, 2, v{0}", to + set));
        out.line(&format!(
            "global_load_dword v{0}, v{0}, s[{pair}:{1}]",
            to + set,
            pair + 1
        ));
    }
    out.line("s_waitcnt vmcnt(0)");
    for set in 0..sets as u32 {
        let at = at + 2 * set;
        out.line(&format!(
            "v_mad_co_u64_u32 v[{at}:{}], null, v{}, 0x100, s[{base}:{}]",
            at + 1,
            to + set,
            base + 1
        ));
    }
}

/// **The dots of a row's sixteen heads with its listed positions.** Arguments: `0x00` turned queries, `[rows][256][16]`,
/// `0x08` the layer's keys in the first block, 256 codes a position, `0x10` the lists and `0x18` their lengths, `0x20` the dots,
/// `[rows][2048][16]`, `0x28` the bytes from one row's list to the next and the binary logarithm of the waves of a row.
/// Workgroup `row * waves + wave` takes 64 positions of the list, a lane a position in each of two sets. A dot is one
/// fused chain in column order over 16.
pub fn dots() -> String {
    let mut out = Source::new(
        "nano_sparse_dots_gfx1201_v1.s",
        "The dots of sixteen Nano query heads with 64 listed positions a wave.",
    );
    const SUM: usize = 8;
    const COLUMN: usize = 40;
    const CODES: usize = 64;
    ops(
        &mut out,
        "s_load_dwordx8 s[4:11], s[0:1], 0x0
s_load_dwordx4 s[12:15], s[0:1], 0x20
v_and_b32 v0, 31, v0
s_waitcnt lgkmcnt(0)
s_lshr_b32 s16, ttmp9, s15
s_lshl_b32 s17, s16, 2
s_load_dword s18, s[10:11], s17
s_lshl_b32 s17, s16, s15
s_sub_u32 s17, ttmp9, s17
s_lshl_b32 s17, s17, 6
s_waitcnt lgkmcnt(0)
s_cmp_ge_u32 s17, s18
s_cbranch_scc1 .Ldone
s_mul_i32 s19, s16, s14
s_add_u32 s8, s8, s19
s_addc_u32 s9, s9, 0
s_lshl_b32 s19, s16, 14
s_add_u32 s4, s4, s19
s_addc_u32 s5, s5, 0
s_lshl_b32 s19, s16, 17
s_add_u32 s12, s12, s19
s_addc_u32 s13, s13, 0
v_or_b32 v1, s17, v0",
    );
    const PLACES: u32 = 44;
    listed(&mut out, (PLACES, 2), (8, 6), DOT_SETS);
    // a turn is 32 columns, and two of them are under way in the codes, two columns in the queries
    let codes = |set: usize, turn: usize| CODES + 16 * (turn % 2) + 8 * set;
    let issue_codes = |out: &mut Source, turn: usize| {
        for set in 0..DOT_SETS {
            let at = PLACES as usize + 2 * set;
            for quad in 0..2 {
                let v = codes(set, turn) + 4 * quad;
                out.line(&format!(
                    "global_load_dwordx4 v[{v}:{}], v[{at}:{}], off offset:{}",
                    v + 3,
                    at + 1,
                    32 * turn + 16 * quad
                ));
            }
        }
    };
    let bank = |stage: usize| 24 + (stage % 2) * 32;
    let issue = |out: &mut Source, stage: usize| {
        for column in 0..2 {
            let to = bank(stage) + 16 * column;
            out.line(&format!(
                "s_load_dwordx16 s[{to}:{}], s[4:5], {:#x}",
                to + 15,
                (2 * stage + column) * 64
            ));
        }
    };
    for i in 0..DOT_SETS * 16 {
        out.line(&format!("v_mov_b32 v{}, 0", SUM + i));
    }
    issue_codes(&mut out, 0);
    issue(&mut out, 0);
    out.line(&format!("s_mov_b32 s22, {}", ATTENDED_COLUMNS / 64));
    out.label(".Lcolumns");
    for turn in 0..2 {
        out.line("s_waitcnt vmcnt(0)");
        if turn == 1 {
            // Behind the last columns of the last position the cache may end.
            out.line("s_cmp_eq_u32 s22, 1");
            out.line("s_cbranch_scc1 .Lissued");
        }
        issue_codes(&mut out, turn + 1);
        if turn == 1 {
            out.label(".Lissued");
        }
        for step in 0..16 {
            let stage = 16 * turn + step;
            out.line("s_waitcnt lgkmcnt(0)");
            issue(&mut out, stage + 1);
            for set in 0..DOT_SETS {
                let to = COLUMN + 2 * set;
                out.line(&format!(
                    "v_cvt_pk_f32_fp8 v[{to}:{}], v{} op_sel:[{},0]",
                    to + 1,
                    codes(set, turn) + step / 2,
                    step % 2
                ));
            }
            for column in 0..2 {
                for pair in 0..8 {
                    for set in 0..DOT_SETS {
                        let sum = SUM + 16 * set + 2 * pair;
                        let query = bank(stage) + 16 * column + 2 * pair;
                        let code = COLUMN + 2 * set + column;
                        out.line(&format!(
                            "v_dual_fmac_f32 v{sum}, s{query}, v{code} :: v_dual_fmac_f32 v{}, s{}, v{code}",
                            sum + 1,
                            query + 1
                        ));
                    }
                }
            }
        }
    }
    ops(
        &mut out,
        "s_add_u32 s4, s4, 4096
s_addc_u32 s5, s5, 0
v_add_co_u32 v44, vcc_lo, 64, v44
v_add_co_ci_u32 v45, vcc_lo, 0, v45, vcc_lo
v_add_co_u32 v46, vcc_lo, 64, v46
v_add_co_ci_u32 v47, vcc_lo, 0, v47, vcc_lo
s_sub_u32 s22, s22, 1
s_cmp_lg_u32 s22, 0
s_cbranch_scc1 .Lcolumns
s_waitcnt vmcnt(0)
s_waitcnt lgkmcnt(0)",
    );
    for i in 0..DOT_SETS * 16 {
        out.line(&format!("v_mul_f32 v{0}, 0x3d800000, v{0}", SUM + i));
    }
    out.line("v_lshlrev_b32 v1, 6, v1");
    for set in 0..DOT_SETS {
        out.line(&format!("s_mov_b32 exec_lo, s{}", 20 + set));
        for quad in 0..4 {
            let v = SUM + 16 * set + 4 * quad;
            out.line(&format!(
                "global_store_dwordx4 v1, v[{v}:{}], s[12:13] offset:{}",
                v + 3,
                2048 * set + 16 * quad
            ));
        }
    }
    out.label(".Ldone");
    out.line("s_endpgm");
    out.finish()
}

/// The coefficients of `2^f` for `f` in [-1/2, 1/2], the highest first and the last one exactly one. The largest relative
/// error is `1.9e-8`, and `7.5e-8` with the rounding.
const EXP2: [u32; 7] = [
    0x3931_b86a,
    0x3ab0_1a1e,
    0x3c1d_7e51,
    0x3d63_561d,
    0x3e75_fe0f,
    0x3f31_721a,
    0x3f80_0000,
];

/// **The softmax weights of a row's listed positions, before their sum divides them.** Arguments: `0x00` the dots,
/// `[rows][2048][16]`, which become the weights, `0x08` the lists' lengths, `0x10` each head's peak and mass,
/// `[rows][16][2]`. A wave is two heads of a row, a lane every 32nd position. A weight is `2^((dot - peak) log2 e)`; the
/// mass is the sum of 32 chains. A dot that is no number leaves a mass that is none.
pub fn shares() -> String {
    let mut out = Source::new(
        "nano_sparse_shares_gfx1201_v1.s",
        "The unnormalized softmax weights, peak and mass of two Nano heads over a row's listed positions.",
    );
    const DOTS: u32 = 64;
    const TURNS: usize = NANO_CHOSEN_POSITIONS / 32;
    ops(
        &mut out,
        "s_load_dwordx4 s[4:7], s[0:1], 0x0
s_load_dwordx2 s[8:9], s[0:1], 0x10
v_and_b32 v0, 31, v0
s_lshr_b32 s16, ttmp9, 3
s_and_b32 s17, ttmp9, 7
s_lshl_b32 s19, s16, 2
s_waitcnt lgkmcnt(0)
s_load_dword s18, s[6:7], s19
s_lshl_b32 s19, s16, 17
s_lshl_b32 s20, s17, 3
s_add_u32 s19, s19, s20
v_lshlrev_b32 v1, 6, v0
v_add_nc_u32 v1, s19, v1
v_mov_b32 v2, 0xff800000
v_mov_b32 v3, 0xff800000
v_mov_b32 v4, 0
v_mov_b32 v5, 0
v_mov_b32 v6, 0
v_mov_b32 v7, 0
s_mov_b32 s26, 0xc3480000",
    );
    lanes(&mut out, 24);
    for (i, word) in EXP2.iter().enumerate() {
        out.line(&format!("s_mov_b32 s{}, {word:#x}", 30 + i));
    }
    // s21 the turns, s22 the lanes of the last one
    ops(
        &mut out,
        "s_waitcnt lgkmcnt(0)
s_cmp_eq_u32 s18, 0
s_cbranch_scc1 .Lstore
s_add_u32 s21, s18, 31
s_lshr_b32 s21, s21, 5
s_lshl_b32 s22, s21, 5
s_sub_u32 s22, s22, s18
s_lshr_b32 s22, -1, s22
s_sub_u32 s23, s21, 1",
    );
    let walk = |out: &mut Source, name: &str, body: &dyn Fn(&mut Source, usize)| {
        for turn in 0..TURNS {
            out.line(&format!("s_cmp_eq_u32 s23, {turn}"));
            out.line("s_cselect_b32 exec_lo, s22, -1");
            body(out, turn);
            if turn + 1 < TURNS {
                out.line(&format!("s_cbranch_scc1 .L{name}"));
            }
        }
        out.label(&format!(".L{name}"));
        out.line("s_mov_b32 exec_lo, -1");
    };
    let pair = |turn: usize| DOTS + 2 * turn as u32;
    walk(&mut out, "loaded", &|out, turn| {
        out.line(&format!(
            "global_load_dwordx2 v[{}:{}], v1, s[4:5] offset:{}",
            pair(turn),
            pair(turn) + 1,
            2048 * turn
        ));
    });
    out.line("s_waitcnt vmcnt(0)");
    walk(&mut out, "peaked", &|out, turn| {
        for head in 0..2 {
            out.line(&format!(
                "v_max_num_f32 v{0}, v{0}, v{1}",
                2 + head,
                pair(turn) + head
            ));
        }
        for head in 0..2 {
            out.line(&format!(
                "v_fma_f32 v{0}, v{1}, 0, v{0}",
                4 + head,
                pair(turn) + head
            ));
        }
    });
    for head in 2..4 {
        out.line(&format!("v_permlanex16_b32 v8, v{head}, s24, s25"));
        out.line(&format!("v_max_num_f32 v{head}, v8, v{head}"));
        for step in [8, 4, 2, 1] {
            out.line(&format!(
                "v_max_num_f32_dpp v{head}, v{head}, v{head} row_xmask:{step} row_mask:0xf bank_mask:0xf"
            ));
        }
    }
    walk(&mut out, "weighed", &|out, turn| {
        for head in 0..2 {
            let (dot, x, whole, p) = (pair(turn) + head, 8 + head, 10 + head, 12 + head);
            ops(
                out,
                &format!(
                    "v_sub_f32 v{x}, v{dot}, v{}
v_mul_f32 v{x}, {LOG2_E}, v{x}
v_max_num_f32 v{x}, s26, v{x}
v_rndne_f32 v{whole}, v{x}
v_sub_f32 v{x}, v{x}, v{whole}
v_mov_b32 v{p}, s30",
                    2 + head
                ),
            );
            for i in 1..EXP2.len() {
                out.line(&format!("v_fma_f32 v{p}, v{p}, v{x}, s{}", 30 + i));
            }
            ops(
                out,
                &format!(
                    "v_cvt_i32_f32 v{whole}, v{whole}
v_ldexp_f32 v{dot}, v{p}, v{whole}
v_add_f32 v{0}, v{0}, v{dot}",
                    6 + head
                ),
            );
        }
        out.line(&format!(
            "global_store_dwordx2 v1, v[{}:{}], s[4:5] offset:{}",
            pair(turn),
            pair(turn) + 1,
            2048 * turn
        ));
    });
    for head in 0..2 {
        out.line(&format!("v_add_f32 v{0}, v{0}, v{1}", 6 + head, 4 + head));
        tree(&mut out, 6 + head, 8, "f32");
    }
    out.label(".Lstore");
    ops(
        &mut out,
        "s_lshl_b32 s19, ttmp9, 4
v_mov_b32 v1, s19
v_mov_b32 v12, v2
v_mov_b32 v13, v6
v_mov_b32 v14, v3
v_mov_b32 v15, v7
s_mov_b32 exec_lo, 1
global_store_dwordx4 v1, v[12:15], s[8:9]
s_endpgm",
    );
    out.finish()
}

/// **The weighted sums of a row's listed values.** Arguments: `0x00` the layer's values in the first block, 256 codes a position, `0x08` the lists
/// and `0x10` their lengths, `0x18` the weights, `[rows][2048][16]`, `0x20` the sums, `[rows][16][256]`, `0x28` the bytes
/// from one row's list to the next, `0x2c` the binary logarithm of the parts a row is cut into. A wave is 128 columns of
/// a row's sixteen heads, a lane four of them. A run of 128 listed positions is one fused chain, and a sum adds the runs
/// in their order from zero. Without parts a wave walks all runs of its row. With them workgroup
/// `(row * parts + part) * 2 + half` walks one run and leaves it as the row `row * parts + part`, for another to add up.
pub fn sums() -> String {
    let mut out = Source::new(
        "nano_sparse_sums_gfx1201_v1.s",
        "The sums of a Nano row's listed values by the weights of sixteen heads, 128 columns a wave.",
    );
    const SUM: usize = 64;
    const TOTAL: usize = 128;
    const COLUMN: usize = 4;
    const CODES: usize = 16;
    const TURN: usize = 16;
    ops(
        &mut out,
        "s_load_dwordx8 s[4:11], s[0:1], 0x0
s_load_dwordx4 s[12:15], s[0:1], 0x20
v_and_b32 v0, 31, v0
s_lshr_b32 s16, ttmp9, 1
s_and_b32 s17, ttmp9, 1
s_waitcnt lgkmcnt(0)
s_lshr_b32 s20, s16, s15
s_lshl_b32 s21, s20, s15
s_sub_u32 s21, s16, s21
s_lshl_b32 s21, s21, 7
s_lshl_b32 s19, s20, 2
s_load_dword s18, s[8:9], s19
s_mul_i32 s19, s20, s14
s_add_u32 s6, s6, s19
s_addc_u32 s7, s7, 0
s_lshl_b32 s19, s21, 2
s_add_u32 s6, s6, s19
s_addc_u32 s7, s7, 0
s_lshl_b32 s19, s20, 17
s_add_u32 s10, s10, s19
s_addc_u32 s11, s11, 0
s_lshl_b32 s19, s21, 6
s_add_u32 s10, s10, s19
s_addc_u32 s11, s11, 0
s_mov_b32 s22, 0
s_lshl_b32 s19, s17, 7
v_lshlrev_b32 v1, 2, v0
v_add_nc_u32 v1, s19, v1
v_add_co_u32 v8, vcc_lo, s4, v1
v_add_co_ci_u32_e64 v9, vcc_lo, s5, 0, vcc_lo",
    );
    for i in 0..128 {
        out.line(&format!("v_mov_b32 v{}, 0", SUM + i));
    }
    let run_ends = |out: &mut Source| {
        for i in 0..64 {
            out.line(&format!("v_add_f32 v{0}, v{0}, v{1}", TOTAL + i, SUM + i));
        }
    };
    // s18 the positions left from the turn on, s[88:103] the turn's part of the list, s[24:87] four positions' weights
    let weights = |entry: usize| 24 + (entry % 4) * 16;
    let issue_weights = |out: &mut Source, first: usize| {
        for entry in first..first + 2 {
            let to = weights(entry);
            out.line(&format!(
                "s_load_dwordx16 s[{to}:{}], s[10:11], {:#x}",
                to + 15,
                entry * 64
            ));
        }
    };
    let issue_codes = |out: &mut Source, name: &str, set: usize, behind: usize| {
        for entry in 0..TURN {
            if entry + behind > 0 {
                out.line(&format!("s_cmp_le_u32 s18, {}", entry + behind));
                out.line(&format!("s_cbranch_scc1 .L{name}"));
            }
            out.line(&format!(
                "v_mad_co_u64_u32 v[2:3], null, s{}, 0x100, v[8:9]",
                88 + entry
            ));
            out.line(&format!(
                "global_load_dword v{}, v[2:3], off",
                CODES + TURN * set + entry
            ));
        }
        out.label(&format!(".L{name}"));
    };
    ops(
        &mut out,
        &format!(
            "s_waitcnt lgkmcnt(0)
s_cmp_le_u32 s18, s21
s_cbranch_scc1 .Lstore
s_sub_u32 s18, s18, s21
s_min_u32 s19, s18, {NANO_SUM_RUN}
s_cmp_eq_u32 s15, 0
s_cselect_b32 s18, s18, s19
s_load_dwordx16 s[88:103], s[6:7], 0x0"
        ),
    );
    out.line("s_waitcnt lgkmcnt(0)");
    issue_codes(&mut out, "first", 0, 0);
    issue_weights(&mut out, 0);
    out.line("s_load_dwordx16 s[88:103], s[6:7], 0x40");
    out.label(".Lturns");
    for set in 0..2 {
        out.line("s_waitcnt vmcnt(0)");
        for entry in 0..TURN {
            if entry % 2 == 0 {
                out.line("s_waitcnt lgkmcnt(0)");
                if entry == 0 {
                    issue_codes(&mut out, &format!("next{set}"), 1 - set, TURN);
                }
                issue_weights(&mut out, entry + 2);
                if entry == 2 {
                    out.line("s_load_dwordx16 s[88:103], s[6:7], 0x80");
                }
            }
            for half in 0..2 {
                let to = COLUMN + 2 * half;
                out.line(&format!(
                    "v_cvt_pk_f32_fp8 v[{to}:{}], v{} op_sel:[{half},0]",
                    to + 1,
                    CODES + TURN * set + entry
                ));
            }
            for pair in 0..8 {
                for column in 0..4 {
                    let sum = SUM + 8 * pair + 2 * column;
                    let weight = weights(entry) + 2 * pair;
                    let code = COLUMN + column;
                    out.line(&format!(
                        "v_dual_fmac_f32 v{sum}, s{weight}, v{code} :: v_dual_fmac_f32 v{}, s{}, v{code}",
                        sum + 1,
                        weight + 1
                    ));
                }
            }
            if entry + 1 < TURN {
                out.line(&format!("s_cmp_le_u32 s18, {}", entry + 1));
                out.line("s_cbranch_scc1 .Lstore");
            }
        }
        ops(
            &mut out,
            &format!(
                "s_cmp_le_u32 s18, {TURN}
s_cbranch_scc1 .Lstore
s_sub_u32 s18, s18, {TURN}
s_add_u32 s6, s6, {}
s_addc_u32 s7, s7, 0
s_add_u32 s10, s10, {}
s_addc_u32 s11, s11, 0",
                TURN * 4,
                TURN * 64
            ),
        );
    }
    out.line("s_add_u32 s22, s22, 1");
    out.line(&format!(
        "s_and_b32 s19, s22, {}",
        NANO_SUM_RUN / TURN / 2 - 1
    ));
    out.line("s_cbranch_scc1 .Lturns");
    run_ends(&mut out);
    for i in 0..64 {
        out.line(&format!("v_mov_b32 v{}, 0", SUM + i));
    }
    out.line("s_branch .Lturns");
    out.label(".Lstore");
    run_ends(&mut out);
    out.comment("a lane's four columns of a head lie side by side in the row");
    ops(
        &mut out,
        "s_waitcnt lgkmcnt(0)
s_lshl_b32 s19, s16, 14
s_lshl_b32 s20, s17, 9
s_add_u32 s19, s19, s20
v_lshlrev_b32 v1, 4, v0
v_add_nc_u32 v1, s19, v1",
    );
    for head in 0..16 {
        for column in 0..4 {
            out.line(&format!(
                "v_mov_b32 v{}, v{}",
                4 + column,
                TOTAL + 8 * (head / 2) + 2 * column + head % 2
            ));
        }
        out.line(&format!(
            "global_store_dwordx4 v1, v[4:7], s[12:13] offset:{}",
            head * 1024
        ));
    }
    out.line("s_endpgm");
    out.finish()
}

/// Positions a wave of [`weighed`] takes, and their tiles of sixteen.
pub const NANO_WEIGHED_POSITIONS: usize = 128;
const WEIGHED_TILES: usize = NANO_WEIGHED_POSITIONS / 16;
/// Waves of a workgroup of [`weighed`], and its local memory: a word a head and wave, once of peaks and once of masses.
pub const WEIGHED_WAVES: usize = NANO_CHOSEN_POSITIONS / NANO_WEIGHED_POSITIONS;
pub const NANO_SPARSE_WEIGH_SEGMENT: usize = 2 * 16 * WEIGHED_WAVES * 4;
/// Columns a lane reads of a key at once, in two steps of the unit.
const STEP: usize = 8;

/// Eight FP32 values from `at` on, rounded to BF16 in the first four of their registers. `s61` is half of the last place and
/// `s60` the choice of the two upper halves.
fn halved(out: &mut Source, at: usize) {
    for v in at..at + 8 {
        out.line(&format!("v_add_nc_u32 v{v}, s61, v{v}"));
    }
    paired(out, at, at);
}

/// The upper halves of the eight registers from `from` on, two by two, in the four from `to` on.
fn paired(out: &mut Source, to: usize, from: usize) {
    for v in 0..4 {
        out.line(&format!(
            "v_perm_b32 v{}, v{}, v{}, s60",
            to + v,
            from + 2 * v + 1,
            from + 2 * v
        ));
    }
}

/// **The weights of a row's listed positions for its sixteen heads, on the matrix unit.** Arguments: `0x00` the queries,
/// `[rows][16][256]` in FP32, `0x08` the layer's keys in the first block, 256 codes a position, `0x10` the lists and `0x18`
/// their lengths, `0x20` the weights, `[rows][128][16][16]` in BF16: tiles of sixteen positions, the heads of a tile, the
/// positions of a head, `0x28` each head's peak and mass, `[rows][16][2]`, `0x30` the bytes from one row's list to the
/// next. A workgroup is a row, a wave [`NANO_WEIGHED_POSITIONS`] of its positions.
///
/// A query is rounded to BF16, which holds every code. A dot is sixteen sums of sixteen products behind one another, columns
/// `8 i` to `8 i + 8` and `128 + 8 i` to `136 + 8 i` in the `i`th, over 16. A weight is `2^((dot - peak) log2 e)`, rounded to BF16
/// behind the mass, which is the sum of the others. A dot that is no number leaves a mass that is none. The places behind
/// the last position up to the end of its wave weigh nothing.
pub fn weighed() -> String {
    let mut out = Source::new(
        "nano_sparse_weigh_gfx1201_v1.s",
        "The weights of 128 listed positions a wave for sixteen Nano heads, on the BF16 matrix unit.",
    );
    const SPREAD: usize = 8;
    const DOTS: usize = 32;
    const QUERY: usize = 96;
    const ALL: usize = 8 * WEIGHED_TILES;
    // Loads in flight, sixteen registers each.
    const LOADS: [usize; 3] = [16, 160, 176];
    let place = |tile: usize| DOTS + 8 * tile;
    ops(
        &mut out,
        &format!(
            "s_load_dwordx8 s[4:11], s[0:1], 0x0
s_load_dwordx4 s[12:15], s[0:1], 0x20
s_load_dword s16, s[0:1], 0x30
v_and_b32 v0, 0x3ff, v0
v_lshrrev_b32 v1, 5, v0
v_readfirstlane_b32 s29, v1
v_and_b32 v1, 15, v0
v_bfe_u32 v2, v0, 4, 1
s_mov_b32 s60, 0x07060302
s_mov_b32 s61, 0x8000
s_mov_b32 s27, 0xff800000
s_lshl_b32 s30, ttmp9, 2
s_waitcnt lgkmcnt(0)
s_load_dword s18, s[10:11], s30
s_mul_i32 s30, ttmp9, s16
s_add_u32 s8, s8, s30
s_addc_u32 s9, s9, 0
s_lshl_b32 s30, ttmp9, 14
s_add_u32 s4, s4, s30
s_addc_u32 s5, s5, 0
s_lshl_b32 s30, ttmp9, 16
s_add_u32 s12, s12, s30
s_addc_u32 s13, s13, 0
s_lshl_b32 s30, ttmp9, 7
s_add_u32 s14, s14, s30
s_addc_u32 s15, s15, 0
s_lshl_b32 s20, s29, {}",
            NANO_WEIGHED_POSITIONS.trailing_zeros()
        ),
    );
    lanes(&mut out, 24);
    out.comment("s18 the row's positions, s20 the wave's first one, s21 how many it has, s22 the waves that have some");
    ops(
        &mut out,
        &format!(
            "s_waitcnt lgkmcnt(0)
s_cmp_eq_u32 s18, 0
s_cbranch_scc1 .Lnone
s_add_u32 s22, s18, {}
s_lshr_b32 s22, s22, {}
s_mov_b32 s21, 0
s_cmp_le_u32 s18, s20
s_cbranch_scc1 .Lempty
s_sub_u32 s21, s18, s20
s_min_u32 s21, s21, {NANO_WEIGHED_POSITIONS}",
            NANO_WEIGHED_POSITIONS - 1,
            NANO_WEIGHED_POSITIONS.trailing_zeros()
        ),
    );
    out.comment("the lane's half of the key of its position in every tile");
    for tile in 0..WEIGHED_TILES {
        ops(
            &mut out,
            &format!(
                "v_add_nc_u32 v3, {}, v1
v_cmp_gt_u32 vcc_lo, s21, v3
v_add_nc_u32 v3, s20, v3
v_cndmask_b32 v3, 0, v3, vcc_lo
v_lshlrev_b32 v3, 2, v3
global_load_dword v{}, v3, s[8:9]",
                16 * tile,
                place(tile)
            ),
        );
    }
    ops(
        &mut out,
        "v_lshlrev_b32 v3, 7, v2
v_add_co_u32 v4, vcc_lo, s6, v3
v_add_co_ci_u32_e64 v5, vcc_lo, s7, 0, vcc_lo
v_lshlrev_b32 v3, 10, v1
v_lshl_add_u32 v3, v2, 9, v3
s_waitcnt vmcnt(0)",
    );
    for tile in 0..WEIGHED_TILES {
        let at = place(tile);
        out.line(&format!("v_mov_b32 v6, v{at}"));
        out.line(&format!(
            "v_mad_co_u64_u32 v[{at}:{}], null, v6, 0x100, v[4:5]",
            at + 1
        ));
    }
    let mut queue = LoadQueue::default();
    out.comment("the query in halves, four registers for eight columns");
    let sets = ATTENDED_COLUMNS / 2 / (2 * STEP);
    let ask = |out: &mut Source, queue: &mut LoadQueue, set: usize| {
        for quad in 0..4 {
            let to = LOADS[set % LOADS.len()] + 4 * quad;
            out.line(&format!(
                "global_load_dwordx4 v[{to}:{}], v3, s[4:5] offset:{}",
                to + 3,
                64 * set + 16 * quad
            ));
        }
        queue.issue(&format!("q{set}"), 4);
    };
    for set in 0..LOADS.len() {
        ask(&mut out, &mut queue, set);
    }
    for set in 0..sets {
        queue.wait(&mut out, &format!("q{set}"));
        for step in 0..2 {
            let from = LOADS[set % LOADS.len()] + 8 * step;
            for v in from..from + 8 {
                out.line(&format!("v_add_nc_u32 v{v}, s61, v{v}"));
            }
            paired(&mut out, QUERY + 4 * (2 * set + step), from);
        }
        if set + LOADS.len() < sets {
            ask(&mut out, &mut queue, set + LOADS.len());
        }
    }
    out.comment("a tile after the other, so that a line of the keys is read as one");
    let halves = 2 * WEIGHED_TILES;
    let ask = |out: &mut Source, queue: &mut LoadQueue, half: usize| {
        let at = place(half / 2);
        for set in 0..sets / 2 {
            let to = LOADS[half % LOADS.len()] + 4 * set;
            out.line(&format!(
                "global_load_dwordx4 v[{to}:{}], v[{at}:{}], off offset:{}",
                to + 3,
                at + 1,
                2 * STEP * (half % 2 * sets / 2 + set)
            ));
        }
        queue.issue(&format!("k{half}"), sets / 2);
    };
    for half in 0..LOADS.len() {
        ask(&mut out, &mut queue, half);
    }
    for half in 0..halves {
        let dot = place(half / 2);
        if half % 2 == 0 {
            // Both loads of the tile have taken its address from here.
            for v in (dot..dot + 8).step_by(2) {
                out.line(&format!(
                    "v_dual_mov_b32 v{v}, 0 :: v_dual_mov_b32 v{}, 0",
                    v + 1
                ));
            }
        }
        queue.wait(&mut out, &format!("k{half}"));
        for step in 0..sets {
            let key = LOADS[half % LOADS.len()] + 2 * step;
            let query = QUERY + 4 * (half % 2 * sets + step);
            for part in 0..4 {
                out.line(&format!(
                    "v_cvt_pk_f32_fp8 v[{}:{}], v{} op_sel:[{},0]",
                    SPREAD + 2 * part,
                    SPREAD + 2 * part + 1,
                    key + part / 2,
                    part % 2
                ));
            }
            paired(&mut out, SPREAD, SPREAD);
            out.line(&format!(
                "v_wmma_f32_16x16x16_bf16 v[{dot}:{}], v[{SPREAD}:{}], v[{query}:{}], v[{dot}:{}]",
                dot + 7,
                SPREAD + 3,
                query + 3,
                dot + 7
            ));
        }
        if half + LOADS.len() < halves {
            ask(&mut out, &mut queue, half + LOADS.len());
        }
    }
    out.comment(
        "a place behind the last position weighs nothing: v4 the lane's first place in a tile",
    );
    out.line("v_lshlrev_b32 v4, 3, v2");
    for tile in (0..WEIGHED_TILES).rev() {
        out.line(&format!("s_cmp_ge_u32 s21, {}", 16 * (tile + 1)));
        out.line("s_cbranch_scc1 .Lpeak");
        for e in 0..8 {
            let dot = DOTS + 8 * tile + e;
            ops(
                &mut out,
                &format!(
                    "v_add_nc_u32 v5, {}, v4
v_cmp_gt_u32 vcc_lo, s21, v5
v_cndmask_b32 v{dot}, s27, v{dot}, vcc_lo",
                    16 * tile + e
                ),
            );
        }
    }
    out.line("s_branch .Lpeak");
    out.label(".Lempty");
    for v in (DOTS..DOTS + ALL).step_by(2) {
        out.line(&format!(
            "v_dual_mov_b32 v{v}, s27 :: v_dual_mov_b32 v{}, s27",
            v + 1
        ));
    }
    out.label(".Lpeak");
    // `v96` of every lane in the head's place of all waves, and what they leave together in it
    let joined = |out: &mut Source, area: usize, none: &str, both: &str| {
        ops(
            out,
            &format!(
                "v_lshlrev_b32 v5, 6, v1
v_lshl_add_u32 v6, s29, 2, v5
s_mov_b32 exec_lo, 0xffff
ds_store_b32 v6, v96 offset:{area}
s_mov_b32 exec_lo, -1"
            ),
        );
        barrier(out);
        ops(
            out,
            &format!(
                "v_lshl_add_u32 v5, v2, 5, v5
ds_load_b128 v[104:107], v5 offset:{area}
ds_load_b128 v[108:111], v5 offset:{}
v_lshlrev_b32 v6, 3, v2
s_wait_dscnt 0x0",
                area + 16
            ),
        );
        for e in 0..8 {
            ops(
                out,
                &format!(
                    "v_add_nc_u32 v5, {e}, v6
v_cmp_gt_u32 vcc_lo, s22, v5
v_cndmask_b32 v{0}, {none}, v{0}, vcc_lo",
                    104 + e
                ),
            );
        }
        for (step, count) in [(4, 4), (2, 2), (1, 1)] {
            for e in 0..count {
                out.line(&format!("{both} v{0}, v{0}, v{1}", 104 + e, 104 + e + step));
            }
        }
        out.line("v_permlanex16_b32 v96, v104, s24, s25");
        // The two halves meet in one order, so that both hold the same.
        out.line(&format!("{both} v96, v96, v104"));
    };
    ops(
        &mut out,
        &format!("v_maximum_f32 v96, v{DOTS}, v{}", DOTS + 1),
    );
    for v in (DOTS + 2..DOTS + ALL).step_by(2) {
        out.line(&format!("v_maximum3_f32 v96, v96, v{v}, v{}", v + 1));
    }
    out.line("v_permlanex16_b32 v97, v96, s24, s25");
    out.line("v_maximum_f32 v96, v96, v97");
    joined(&mut out, 0, "s27", "v_maximum_f32");
    out.line("v_mov_b32 v98, v96");
    out.line(&format!(
        "s_mov_b32 s26, {:#x}",
        (std::f32::consts::LOG2_E / 16.).to_bits()
    ));
    for v in (DOTS..DOTS + ALL).step_by(2) {
        out.line(&format!(
            "v_dual_sub_f32 v{v}, v{v}, v98 :: v_dual_sub_f32 v{0}, v{0}, v98",
            v + 1
        ));
    }
    for v in (DOTS..DOTS + ALL).step_by(2) {
        out.line(&format!(
            "v_dual_mul_f32 v{v}, s26, v{v} :: v_dual_mul_f32 v{0}, s26, v{0}",
            v + 1
        ));
    }
    for v in DOTS..DOTS + ALL {
        out.line(&format!("v_exp_f32 v{v}, v{v}"));
    }
    out.line("v_dual_mov_b32 v96, 0 :: v_dual_mov_b32 v97, 0");
    for v in (DOTS..DOTS + ALL).step_by(2) {
        out.line(&format!(
            "v_dual_add_f32 v96, v96, v{v} :: v_dual_add_f32 v97, v97, v{}",
            v + 1
        ));
    }
    ops(
        &mut out,
        "v_add_f32 v96, v96, v97
v_permlanex16_b32 v97, v96, s24, s25
v_add_f32 v96, v96, v97",
    );
    joined(&mut out, 16 * WEIGHED_WAVES * 4, "0", "v_add_f32");
    ops(
        &mut out,
        "s_cmp_ge_u32 s29, s22
s_cbranch_scc1 .Ldone
s_lshl_b32 s30, s20, 5
v_lshlrev_b32 v5, 5, v1
v_lshl_add_u32 v5, v2, 4, v5
v_add_nc_u32 v5, s30, v5",
    );
    for tile in 0..WEIGHED_TILES {
        let from = DOTS + 8 * tile;
        halved(&mut out, from);
        out.line(&format!(
            "global_store_dwordx4 v5, v[{from}:{}], s[12:13] offset:{}",
            from + 3,
            512 * tile
        ));
    }
    ops(
        &mut out,
        "s_cmp_eq_u32 s29, 0
s_cbranch_scc0 .Ldone
v_mul_f32 v98, 0x3d800000, v98
v_mov_b32 v99, v96
s_branch .Lmarks",
    );
    out.label(".Lnone");
    ops(
        &mut out,
        "s_cmp_eq_u32 s29, 0
s_cbranch_scc0 .Ldone
v_mov_b32 v98, s27
v_mov_b32 v99, 0",
    );
    out.label(".Lmarks");
    ops(
        &mut out,
        "v_lshlrev_b32 v5, 3, v1
s_mov_b32 exec_lo, 0xffff
global_store_dwordx2 v5, v[98:99], s[14:15]",
    );
    out.label(".Ldone");
    out.line("s_endpgm");
    out.finish()
}

/// Tiles of sixteen positions a turn of [`gathered`] takes.
const GATHERED_TILES: usize = 2;

/// **The weighted sums of a row's listed values, on the matrix unit.** Arguments: `0x00` the layer's values in the first block,
/// 256 codes a position, `0x08` the lists and `0x10` their lengths, `0x18` the weights as [`weighed`] leaves them, `0x20` the
/// sums, `[rows][16][256]`, `0x28` the bytes from one row's list to the next. Workgroup `row * 2 + half` is 128 columns of
/// a row's sixteen heads. A sum takes sixteen positions at a time in the order of the list, inside the unit.
pub fn gathered() -> String {
    let mut out = Source::new(
        "nano_sparse_gather_gfx1201_v1.s",
        "The sums of a Nano row's listed values by the weights of sixteen heads, 128 columns a wave, on the BF16 matrix unit.",
    );
    const TURN: usize = 16 * GATHERED_TILES;
    const SPREAD: usize = 8;
    const PAIR: usize = 24;
    const SUMS: usize = 32;
    const SLOTS: usize = 96;
    const WEIGHTS: usize = 112;
    const VALUES: usize = 128;
    let weights = |set: usize, tile: usize| WEIGHTS + 4 * (set * GATHERED_TILES + tile);
    let values = |set: usize, tile: usize| VALUES + 16 * (set * GATHERED_TILES + tile);
    ops(
        &mut out,
        "s_load_dwordx8 s[4:11], s[0:1], 0x0
s_load_dwordx4 s[12:15], s[0:1], 0x20
v_and_b32 v0, 31, v0
v_and_b32 v1, 15, v0
v_lshrrev_b32 v2, 4, v0
s_mov_b32 s60, 0x07060302
s_lshr_b32 s16, ttmp9, 1
s_and_b32 s17, ttmp9, 1
s_lshl_b32 s19, s16, 2
s_waitcnt lgkmcnt(0)
s_load_dword s18, s[8:9], s19
s_mul_i32 s19, s16, s14
s_add_u32 s6, s6, s19
s_addc_u32 s7, s7, 0
s_lshl_b32 s19, s16, 16
s_add_u32 s10, s10, s19
s_addc_u32 s11, s11, 0
s_lshl_b32 s19, s16, 14
s_lshl_b32 s20, s17, 9
s_add_u32 s19, s19, s20
s_add_u32 s12, s12, s19
s_addc_u32 s13, s13, 0
s_lshl_b32 s19, s17, 7
v_lshlrev_b32 v3, 3, v1
v_add_nc_u32 v3, s19, v3
v_add_co_u32 v4, vcc_lo, s4, v3
v_add_co_ci_u32_e64 v5, vcc_lo, s5, 0, vcc_lo",
    );
    for v in (SUMS..SUMS + 64).step_by(2) {
        out.line(&format!(
            "v_dual_mov_b32 v{v}, 0 :: v_dual_mov_b32 v{}, 0",
            v + 1
        ));
    }
    let listed = |out: &mut Source, offset: usize| {
        for tile in 0..GATHERED_TILES {
            for half in 0..2 {
                let to = SLOTS + 8 * tile + 4 * half;
                out.line(&format!(
                    "global_load_dwordx4 v[{to}:{}], v3, s[6:7] offset:{}",
                    to + 3,
                    offset + 64 * tile + 16 * half
                ));
            }
        }
    };
    // The values and weights of the turn whose slots are there and of which `s21` positions are left.
    let ask = |out: &mut Source, name: &str, set: usize| {
        out.line(&format!("s_cmp_ge_u32 s21, {TURN}"));
        out.line(&format!("s_cbranch_scc1 .Lwhole_{name}"));
        for tile in 0..GATHERED_TILES {
            for e in 0..8 {
                let slot = SLOTS + 8 * tile + e;
                ops(
                    out,
                    &format!(
                        "v_lshlrev_b32 v6, 3, v2
v_add_nc_u32 v6, {}, v6
v_cmp_gt_u32 vcc_lo, s21, v6
v_cndmask_b32 v{slot}, s22, v{slot}, vcc_lo",
                        16 * tile + e
                    ),
                );
            }
        }
        out.label(&format!(".Lwhole_{name}"));
        for tile in 0..GATHERED_TILES {
            for e in 0..8 {
                let to = values(set, tile) + 2 * e;
                ops(
                    out,
                    &format!(
                        "v_mad_co_u64_u32 v[6:7], null, v{}, 0x100, v[4:5]
global_load_dwordx2 v[{to}:{}], v[6:7], off",
                        SLOTS + 8 * tile + e,
                        to + 1
                    ),
                );
            }
            let to = weights(set, tile);
            out.line(&format!(
                "global_load_dwordx4 v[{to}:{}], v0, s[10:11] offset:{}",
                to + 3,
                512 * tile
            ));
        }
        ops(
            out,
            &format!(
                "s_add_u32 s10, s10, {}
s_addc_u32 s11, s11, 0
s_cmp_le_u32 s21, {TURN}
s_cbranch_scc1 .Llisted_{name}",
                512 * GATHERED_TILES
            ),
        );
        listed(out, 4 * TURN);
        out.label(&format!(".Llisted_{name}"));
        ops(
            out,
            &format!(
                "s_add_u32 s6, s6, {}
s_addc_u32 s7, s7, 0",
                4 * TURN
            ),
        );
    };
    out.comment(
        "v3 the lane's part of a tile's list, v0 its part of a tile's weights, s22 a slot there is",
    );
    ops(
        &mut out,
        "v_lshlrev_b32 v3, 5, v2
v_lshlrev_b32 v0, 5, v1
v_lshl_add_u32 v0, v2, 4, v0
s_waitcnt lgkmcnt(0)
s_cmp_eq_u32 s18, 0
s_cbranch_scc1 .Lstore
s_load_dword s22, s[6:7], 0x0
s_mov_b32 s21, s18",
    );
    listed(&mut out, 0);
    out.line("s_waitcnt vmcnt(0) lgkmcnt(0)");
    ask(&mut out, "first", 0);
    out.comment("s18 the positions left from the turn on");
    out.label(".Lturns");
    for set in 0..2 {
        ops(
            &mut out,
            &format!(
                "s_waitcnt vmcnt(0)
s_cmp_le_u32 s18, {TURN}
s_cbranch_scc1 .Lasked{set}
s_sub_u32 s21, s18, {TURN}"
            ),
        );
        ask(&mut out, &format!("next{set}"), 1 - set);
        out.label(&format!(".Lasked{set}"));
        for tile in 0..GATHERED_TILES {
            for pair in 0..4 {
                for e in 0..8 {
                    // The columns `2 pair` and `2 pair + 1` of position `e`, beside those of its neighbour.
                    let to = SPREAD + 2 * e;
                    out.line(&format!(
                        "v_cvt_pk_f32_fp8 v[{to}:{}], v{} op_sel:[{},0]",
                        to + 1,
                        values(set, tile) + 2 * e + pair / 2,
                        pair % 2
                    ));
                }
                for column in 0..2 {
                    let to = PAIR + 4 * column;
                    for two in 0..4 {
                        let from = SPREAD + 4 * two + column;
                        out.line(&format!(
                            "v_perm_b32 v{}, v{}, v{from}, s60",
                            to + two,
                            from + 2
                        ));
                    }
                    let (sum, weight) = (SUMS + 8 * (2 * pair + column), weights(set, tile));
                    out.line(&format!(
                        "v_wmma_f32_16x16x16_bf16 v[{sum}:{}], v[{weight}:{}], v[{to}:{}], v[{sum}:{}]",
                        sum + 7,
                        weight + 3,
                        to + 3,
                        sum + 7
                    ));
                }
            }
        }
        ops(
            &mut out,
            &format!(
                "s_cmp_le_u32 s18, {TURN}
s_cbranch_scc1 .Lstore
s_sub_u32 s18, s18, {TURN}"
            ),
        );
    }
    out.line("s_branch .Lturns");
    out.label(".Lstore");
    out.comment("a lane has eight neighbouring columns of eight heads");
    ops(
        &mut out,
        "v_lshlrev_b32 v3, 13, v2
v_lshl_add_u32 v3, v1, 5, v3",
    );
    for head in 0..8 {
        for column in (0..8).step_by(2) {
            out.line(&format!(
                "v_mov_b32 v{}, v{}",
                SPREAD + column,
                SUMS + 8 * column + head
            ));
            out.line(&format!(
                "v_mov_b32 v{}, v{}",
                SPREAD + column + 1,
                SUMS + 8 * (column + 1) + head
            ));
        }
        for half in 0..2 {
            let from = SPREAD + 4 * half;
            out.line(&format!(
                "global_store_dwordx4 v3, v[{from}:{}], s[12:13] offset:{}",
                from + 3,
                1024 * head + 16 * half
            ));
        }
    }
    out.line("s_endpgm");
    out.finish()
}

/// The most runs a list falls into.
const RUNS: usize = NANO_CHOSEN_POSITIONS / NANO_SUM_RUN;

/// **The runs of each row, added up.** Arguments: `0x00` the sums `[rows][runs][4096]` the program before leaves, `0x08` how
/// many runs a row has, a power of two of at most 16, `0x10` the rows of 4,096 they add up to. Workgroup `row * 16 + head` is
/// one wave, a lane eight neighbouring columns of it. The runs are added in their order from zero.
pub fn join() -> String {
    let mut out = Source::new(
        "nano_sparse_join_gfx1201_v1.s",
        "The runs of each Nano row's attention, added up in their order.",
    );
    const RUN: usize = 16;
    const TOTAL: usize = 4;
    let row = 16 * ATTENDED_COLUMNS * 4;
    ops(
        &mut out,
        &format!(
            "s_load_dwordx4 s[4:7], s[0:1], 0x0
s_load_dwordx2 s[8:9], s[0:1], 0x10
v_and_b32 v0, 31, v0
s_and_b32 s10, ttmp9, 15
s_lshr_b32 s11, ttmp9, 4
s_mul_i32 s10, s10, {}
v_lshlrev_b32 v1, 5, v0
v_add_nc_u32 v1, s10, v1
s_mul_i32 s11, s11, {row}
s_waitcnt lgkmcnt(0)
s_add_u32 s8, s8, s11
s_addc_u32 s9, s9, 0
s_mul_i32 s11, s11, s6
s_add_u32 s4, s4, s11
s_addc_u32 s5, s5, 0",
            ATTENDED_COLUMNS * 4
        ),
    );
    for i in 0..8 {
        out.line(&format!("v_mov_b32 v{}, 0", TOTAL + i));
    }
    out.line("s_waitcnt lgkmcnt(0)");
    let each = |out: &mut Source, name: &str, body: &dyn Fn(&mut Source, usize)| {
        for run in 0..RUNS {
            if run.is_power_of_two() {
                out.line(&format!("s_cmp_le_u32 s6, {run}"));
                out.line(&format!("s_cbranch_scc1 .L{name}"));
            }
            body(out, run);
        }
        out.label(&format!(".L{name}"));
    };
    each(&mut out, "loaded", &|out, run| {
        for half in 0..2 {
            let to = RUN + 8 * run + 4 * half;
            out.line(&format!(
                "global_load_dwordx4 v[{to}:{}], v1, s[4:5] offset:{}",
                to + 3,
                run * row + 16 * half
            ));
        }
    });
    out.line("s_waitcnt vmcnt(0)");
    each(&mut out, "added", &|out, run| {
        for i in 0..8 {
            out.line(&format!(
                "v_add_f32 v{0}, v{0}, v{1}",
                TOTAL + i,
                RUN + 8 * run + i
            ));
        }
    });
    for half in 0..2 {
        let from = TOTAL + 4 * half;
        out.line(&format!(
            "global_store_dwordx4 v1, v[{from}:{}], s[8:9] offset:{}",
            from + 3,
            16 * half
        ));
    }
    out.line("s_endpgm");
    out.finish()
}
