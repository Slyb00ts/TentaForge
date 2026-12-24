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
use crate::asm::Source;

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

/// Rows of queries and sets of 32 positions of a wave of [`scores`], and the columns of a stage of its queries.
const SCORED_ROWS: usize = 2;
const SETS: usize = 4;
const STAGE: usize = 4;

/// **The index scores of every position of a seat for its rows.** Arguments: `0x00` the layer's index codes in the first
/// block, 128 a position, `0x08` turned queries, `[rows][128][4]`, `0x10` four head weights a row, `0x18` the scores as
/// sorted words, `[rows][stride]`, `0x20` the rows and the stride, `0x28` the pairs of rows and `2^32 / pairs` rounded up,
/// `0x30` the seat's entry, `0x38` the bytes from one block to the next. Workgroup `part * pairs + pair` is 128 positions of
/// two rows, a block a set and a lane a position of each.
///
/// A head's dot is one fused chain in column order. The score adds each dot that is not negative by its weight over the
/// root of 512. The word of a score orders as the score does, and is all ones for a score that is no number.
pub fn scores() -> String {
    let mut out = Source::new(
        "nano_sparse_scores_gfx1201_v1.s",
        "The scores of 128 positions of the Nano index for two rows a wave, as sorted words.",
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
    // v1 becomes the byte of the position, v2 of the row's place
    out.line("v_lshlrev_b32 v1, 2, v1");
    for row in 0..SCORED_ROWS {
        ops(
            &mut out,
            &format!(
                "s_add_u32 s16, s17, {row}
s_cmp_ge_u32 s16, s12
s_cbranch_scc1 .Ldone
s_mul_i32 s16, s16, s13
s_lshl_b32 s16, s16, 2
v_add_nc_u32 v2, s16, v1"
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
v_ashrrev_i32 v4, 31, v3
v_or_b32 v4, 0x80000000, v4
v_xor_b32 v3, v4, v3
v_cndmask_b32 v3, v3, -1, vcc_lo
global_store_dword v2, v3, s[10:11] offset:{}",
                    128 * set
                ),
            );
        }
    }
    out.label(".Ldone");
    out.line("s_endpgm");
    out.finish()
}

/// Waves of a workgroup of [`select`].
pub const SELECT_WAVES: usize = 16;
/// Bits of a digit, its bins, and the digits of a score's word and of a position.
const DIGIT: usize = 8;
const BINS: usize = 1 << DIGIT;
const WORD_DIGITS: usize = 4;
const PLACE_DIGITS: usize = 3;
/// The byte behind the histograms, where the waves leave how many positions of each card they keep: 1,024 bytes.
const KEPT: usize = (WORD_DIGITS + PLACE_DIGITS) * BINS * 4;

fn barrier(out: &mut Source) {
    ops(
        out,
        "s_wait_dscnt 0x0\ns_barrier_signal -1\ns_barrier_wait 0xffff",
    );
}

/// Registers of [`select`]: the first of the wave's units of 128 positions, their end and the one under way; the row's
/// visible positions; the threshold's word and place; how many are still to be found.
const FIRST: u32 = 20;
const END: u32 = 21;
const UNIT: u32 = 22;
const VISIBLE: u32 = 23;
const WORD: u32 = 26;
const PLACE: u32 = 27;
const NEED: u32 = 28;

/// A walk over the wave's positions, 128 a turn: `body` finds the words of 32 of them in one register and the positions
/// in `v2`, with the lanes that hold a visible one enabled.
fn over_positions(out: &mut Source, name: &str, body: impl Fn(&mut Source, u32)) {
    ops(
        out,
        &format!(
            "s_mov_b32 s{UNIT}, s{FIRST}
s_cmp_ge_u32 s{UNIT}, s{END}
s_cbranch_scc1 .L{name}_done"
        ),
    );
    out.label(&format!(".L{name}"));
    ops(
        out,
        &format!(
            "s_lshl_b32 s40, s{UNIT}, 7
v_or_b32 v2, s40, v0
v_lshlrev_b32 v3, 2, v2"
        ),
    );
    for set in 0..4 {
        out.line(&format!(
            "global_load_dword v{}, v3, s[4:5] offset:{}",
            8 + set,
            128 * set
        ));
    }
    out.line("s_waitcnt vmcnt(0)");
    for set in 0..4 {
        out.line(&format!("v_cmpx_gt_u32 s{VISIBLE}, v2"));
        body(out, 8 + set);
        out.line("s_mov_b32 exec_lo, -1");
        if set < 3 {
            out.line("v_add_nc_u32 v2, 32, v2");
        }
    }
    ops(
        out,
        &format!(
            "s_add_u32 s{UNIT}, s{UNIT}, 1
s_cmp_lt_u32 s{UNIT}, s{END}
s_cbranch_scc1 .L{name}"
        ),
    );
    out.label(&format!(".L{name}_done"));
}

/// One digit of a threshold: the largest one with at least [`NEED`] positions at or above it among those that share the
/// digits before it. The words of a tie are the places counted from the end, so the earlier position is the larger one.
fn digit(out: &mut Source, round: usize, bits: u32, place: bool) {
    let at = if place { PLACE } else { WORD };
    let shift = bits - DIGIT as u32;
    let above = if place { 24 } else { 32 };
    let seen = if bits == above { 0 } else { u32::MAX << bits };
    let bank = round * BINS * 4;
    over_positions(out, &format!("round{round}"), |out, word| {
        let mut digits = word;
        if place {
            out.line(&format!("v_cmpx_eq_u32 s{WORD}, v{word}"));
            out.line("v_xor_b32 v4, 0xffffff, v2");
            digits = 4;
        }
        if seen != 0 {
            out.line(&format!("v_xor_b32 v5, s{at}, v{digits}"));
            out.line(&format!("v_cmpx_gt_u32 {:#x}, v5", !seen + 1));
        }
        out.line(&format!("v_bfe_u32 v5, v{digits}, {shift}, {DIGIT}"));
        out.line("v_lshlrev_b32 v5, 2, v5");
        out.line(&format!("ds_add_u32 v5, v6 offset:{bank}"));
    });
    barrier(out);
    // v7 the byte of each lane's bin, the largest digit in lane zero
    out.line("s_mov_b32 s41, 0");
    for group in 0..BINS / 32 {
        out.line(&format!(
            "ds_load_b32 v{}, v7 offset:{}",
            8 + group,
            bank + (BINS / 32 - 1 - group) * 128
        ));
    }
    out.line("s_wait_dscnt 0x0");
    for group in 0..BINS / 32 {
        let count = 8 + group;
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
s_cbranch_scc1 .Lfound{round}_{group}
v_readlane_b32 s41, v4, 31"
            ),
        );
    }
    // Unreachable: a row of more visible positions than it needs has the digit.
    out.line("s_endpgm");
    for group in 0..BINS / 32 {
        let count = 8 + group;
        out.label(&format!(".Lfound{round}_{group}"));
        ops(
            out,
            &format!(
                "s_ff1_i32_b32 s43, vcc_lo
v_readlane_b32 s44, v4, s43
v_readlane_b32 s45, v{count}, s43
s_sub_u32 s44, s44, s45
s_sub_u32 s{NEED}, s{NEED}, s44
s_sub_u32 s43, {}, s43
s_lshl_b32 s43, s43, {shift}
s_or_b32 s{at}, s{at}, s43
s_branch .Ltaken{round}",
                BINS - 1 - 32 * group
            ),
        );
    }
    out.label(&format!(".Ltaken{round}"));
}

/// The lanes whose position the row keeps, in `s46`.
fn kept(out: &mut Source, word: u32) {
    ops(
        out,
        &format!(
            "v_xor_b32 v4, 0xffffff, v2
v_cmp_eq_u32 s47, s{WORD}, v{word}
v_cmp_le_u32 vcc_lo, s{PLACE}, v4
s_and_b32 s47, s47, vcc_lo
v_cmp_lt_u32 vcc_lo, s{WORD}, v{word}
s_or_b32 s46, s47, vcc_lo"
        ),
    );
}

/// **The positions a row attends to.** Arguments: `0x00` the words of [`scores`], `0x08` the visible positions of each
/// row, `0x10` and `0x18` the lists of the two cards, 2,048 words a row, `0x20` and `0x28` their lengths, `0x30` the fault
/// words, one a row, `0x38` the words' stride and the distance of two blocks on each card in positions, 16 bits each,
/// `0x40` the entries and `0x48` the bytes from one row's entry to the next. A workgroup is a row. Of more than 2,048
/// visible positions it keeps the 2,048 with the largest words, of equal ones the earlier, and of no more all, without a
/// look at the words. A list names slots, in the order of their positions.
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
v_readfirstlane_b32 s29, v1
v_lshlrev_b32 v3, 4, v0
v_mov_b32 v8, 0
v_mov_b32 v9, 0
v_mov_b32 v10, 0
v_mov_b32 v11, 0
ds_store_b128 v3, v[8:11]
v_and_b32 v0, 31, v0
v_mov_b32 v6, 1
v_sub_nc_u32 v7, 31, v0
v_lshlrev_b32 v7, 2, v7
s_lshl_b32 s30, ttmp9, 2
s_waitcnt lgkmcnt(0)
s_load_dword s{VISIBLE}, s[6:7], s30
s_mul_i32 s31, ttmp9, s50
s_add_u32 s48, s48, s31
s_addc_u32 s49, s49, 0
s_load_dwordx2 s[52:53], s[48:49], 0x8
s_and_b32 s54, s19, 0xffff
s_lshr_b32 s55, s19, 16
s_mul_i32 s31, ttmp9, s18
s_lshl_b32 s31, s31, 2
s_add_u32 s4, s4, s31
s_addc_u32 s5, s5, 0
s_mov_b32 s{WORD}, 0
s_mov_b32 s{PLACE}, 0
s_mov_b32 s{NEED}, {NANO_CHOSEN_POSITIONS}
s_waitcnt lgkmcnt(0)
s_add_u32 s32, s{VISIBLE}, 127
s_lshr_b32 s32, s32, 7
s_add_u32 s33, s32, {}
s_lshr_b32 s33, s33, {}
s_mul_i32 s{FIRST}, s29, s33
s_add_u32 s{END}, s{FIRST}, s33
s_min_u32 s{END}, s{END}, s32",
            SELECT_WAVES - 1,
            SELECT_WAVES.trailing_zeros()
        ),
    );
    lanes(&mut out, 24);
    barrier(&mut out);
    out.line(&format!("s_cmp_le_u32 s{VISIBLE}, {NANO_CHOSEN_POSITIONS}"));
    out.line("s_cbranch_scc1 .Lchosen");
    for round in 0..WORD_DIGITS {
        digit(&mut out, round, 32 - (DIGIT * round) as u32, false);
    }
    out.comment("s45 the positions at the threshold: where all of them are kept, no place decides");
    out.line(&format!("s_cmp_eq_u32 s45, s{NEED}"));
    out.line("s_cbranch_scc1 .Lchosen");
    for round in 0..PLACE_DIGITS {
        digit(
            &mut out,
            WORD_DIGITS + round,
            24 - (DIGIT * round) as u32,
            true,
        );
    }
    out.label(".Lchosen");
    out.comment(
        "s34 and s35 how many the wave keeps for each card, then how many the waves before it do",
    );
    out.line("s_mov_b32 s34, 0");
    out.line("s_mov_b32 s35, 0");
    out.line("s_mov_b32 s36, 0");
    over_positions(&mut out, "count", |out, word| {
        kept(out, word);
        ops(
            out,
            &format!(
                "v_cmp_eq_u32 vcc_lo, -1, v{word}
s_or_b32 s36, s36, vcc_lo
s_and_b32 s47, s46, 0xffff
s_bcnt1_i32_b32 s47, s47
s_add_u32 s34, s34, s47
s_lshr_b32 s47, s46, 16
s_bcnt1_i32_b32 s47, s47
s_add_u32 s35, s35, s47"
            ),
        );
    });
    ops(
        &mut out,
        &format!(
            "s_cmp_eq_u32 s36, 0
s_cbranch_scc1 .Lsound
s_cmp_le_u32 s{VISIBLE}, {NANO_CHOSEN_POSITIONS}
s_cbranch_scc1 .Lsound
s_mov_b32 exec_lo, 1
v_mov_b32 v4, s30
global_store_dword v4, v6, s[16:17]
s_mov_b32 exec_lo, -1"
        ),
    );
    out.label(".Lsound");
    ops(
        &mut out,
        &format!(
            "s_mov_b32 exec_lo, 1
v_mov_b32 v3, s29
v_lshlrev_b32 v3, 3, v3
v_mov_b32 v4, s34
v_mov_b32 v5, s35
ds_store_b64 v3, v[4:5] offset:{KEPT}
s_mov_b32 exec_lo, -1"
        ),
    );
    barrier(&mut out);
    ops(
        &mut out,
        &format!(
            "s_mov_b32 exec_lo, {:#x}
v_lshlrev_b32 v3, 3, v0
ds_load_b64 v[8:9], v3 offset:{KEPT}
s_wait_dscnt 0x0
s_mov_b32 exec_lo, -1
v_cmp_gt_u32 vcc_lo, {SELECT_WAVES}, v0
v_cndmask_b32 v8, 0, v8, vcc_lo
v_cndmask_b32 v9, 0, v9, vcc_lo
v_cmp_gt_u32 vcc_lo, s29, v0
v_cndmask_b32 v10, 0, v8, vcc_lo
v_cndmask_b32 v11, 0, v9, vcc_lo",
            (1_u32 << SELECT_WAVES) - 1
        ),
    );
    for v in 8..12 {
        tree(&mut out, v, 4, "nc_u32");
    }
    ops(
        &mut out,
        "v_readfirstlane_b32 s34, v10
v_readfirstlane_b32 s35, v11
s_cmp_lg_u32 s29, 0
s_cbranch_scc1 .Lcounted
s_mov_b32 exec_lo, 1
v_mov_b32 v3, s30
global_store_dword v3, v8, s[12:13]
global_store_dword v3, v9, s[14:15]
s_mov_b32 exec_lo, -1",
    );
    out.label(".Lcounted");
    ops(
        &mut out,
        &format!(
            "s_mul_i32 s31, ttmp9, {}
s_add_u32 s8, s8, s31
s_addc_u32 s9, s9, 0
s_add_u32 s10, s10, s31
s_addc_u32 s11, s11, 0",
            NANO_CHOSEN_POSITIONS * 4
        ),
    );
    over_positions(&mut out, "list", |out, word| {
        let set = word - 8;
        if set == 0 {
            // the four blocks of the unit's positions
            ops(
                out,
                &format!(
                    "s_lshl_b32 s47, s{UNIT}, 4
s_load_dwordx4 s[56:59], s[52:53], s47
s_waitcnt lgkmcnt(0)"
                ),
            );
        }
        kept(out, word);
        out.line("v_and_b32 v7, 15, v2");
        for card in 0..2 {
            // a run of sixteen is one card's part of a block
            out.line(&format!(
                "s_mul_i32 s{}, s{}, s{}",
                60 + card,
                56 + set,
                54 + card
            ));
        }
        for card in 0..2 {
            let (total, list) = (34 + card, 8 + 2 * card);
            ops(
                out,
                &format!(
                    "s_and_b32 exec_lo, s46, {}
v_add_nc_u32 v4, s{}, v7
v_mbcnt_lo_u32_b32 v5, exec_lo, s{total}
v_lshlrev_b32 v5, 2, v5
global_store_dword v5, v4, s[{list}:{}]
s_bcnt1_i32_b32 s47, exec_lo
s_add_u32 s{total}, s{total}, s47",
                    ["0xffff", "0xffff0000"][card as usize],
                    60 + card,
                    list + 1
                ),
            );
        }
    });
    out.line("s_endpgm");
    out.finish()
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
