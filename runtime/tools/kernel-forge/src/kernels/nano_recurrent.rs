// =============================================================================
// File: nano_recurrent.rs
// Description: The recurrent heads of a NemoChonk Nano block on gfx1201: the causal convolution of the projected rows with the unit norm of their queries and keys, and the delta rule of a value row across consecutive tokens.
// Example: kernel-forge nano-delta backends/amd/asm/nano_delta_gfx1201_v1.s
// =============================================================================

//! Both programs keep their loads ahead of their arithmetic, which otherwise waits for memory on every row. The order
//! of the arithmetic is the one of a row alone. What a seat keeps lies in its record, whose address the first word of the
//! seat's entry has ([`super::nano_step`]).

use super::nano_product::ops;
use crate::asm::Source;

/// `x / sqrt(energy + eps)` needs the sum of 128 squares, four of them a lane: the balanced tree over the 32 lanes.
pub(super) fn over_lanes(out: &mut Source, sum: u32, scratch: u32) {
    for mask in [1, 2, 4, 8] {
        out.line(&format!(
            "v_add_f32_dpp v{sum}, v{sum}, v{sum} row_xmask:{mask} row_mask:0xf bank_mask:0xf"
        ));
    }
    out.line(&format!("v_permlanex16_b32 v{scratch}, v{sum}, s40, s41"));
    out.line(&format!("v_add_f32 v{sum}, v{scratch}, v{sum}"));
}

/// Rows one wave of the convolution walks. `rows.rs` cuts a block by the same number.
const SLICE_ROWS: u32 = 32;

/// A wave owns 128 channels of up to 32 rows. Vectors in front of the values are normalized.
pub fn mix() -> String {
    let mut out = Source::new(
        "nano_rows_mix_gfx1201_v1.s",
        "Nano's causal convolution of four taps with its SiLU over 128 channels of up to 32 rows a wave, and the unit norm of a query or a key.",
    );
    out.comment("mixed, projected, the seat's entry, taps");
    out.comment("channels, rows, vectors with a norm, log2 of the slices of a vector, where the history begins in the record");
    ops(
        &mut out,
        "s_load_dwordx8 s[4:11], s[0:1], 0x0
s_load_dwordx4 s[12:15], s[0:1], 0x20
s_load_dword s42, s[0:1], 0x30
s_waitcnt lgkmcnt(0)
s_load_dwordx2 s[44:45], s[8:9], 0x0
s_waitcnt lgkmcnt(0)
s_add_u32 s8, s44, s42
s_addc_u32 s9, s45, 0
s_lshr_b32 s16, ttmp9, s15
s_bfm_b32 s17, s15, 0
s_and_b32 s17, ttmp9, s17
s_lshl_b32 s18, s17, 5
s_cmp_ge_u32 s18, s13
s_cbranch_scc1 .Ldone
s_lshl_b32 s19, s12, 2
s_sub_u32 s20, s13, s18
s_min_u32 s20, s20, 32
s_mov_b32 s40, 0x76543210
s_mov_b32 s41, 0xfedcba98
s_lshl_b32 s21, s16, 9
v_lshlrev_b32 v1, 4, v0
v_add_u32 v1, s21, v1
v_lshlrev_b32 v2, 2, v1",
    );
    out.comment("taps of the lane's four channels: v[16:31]");
    for channel in 0..4 {
        let v = 16 + 4 * channel;
        out.line(&format!(
            "global_load_dwordx4 v[{v}:{}], v2, s[10:11] offset:{}",
            v + 3,
            16 * channel
        ));
    }
    out.comment("the slice's first row");
    ops(
        &mut out,
        "s_mul_i32 s22, s18, s19
s_add_u32 s6, s6, s22
s_addc_u32 s7, s7, 0
s_add_u32 s4, s4, s22
s_addc_u32 s5, s5, 0
s_mov_b32 s24, s6
s_mov_b32 s25, s7",
    );
    out.comment("the three rows before it: v[32:43], from the history or from the block");
    ops(
        &mut out,
        "s_cmp_eq_u32 s17, 0
s_cselect_b32 s26, s8, s6
s_cselect_b32 s27, s9, s7
s_cbranch_scc1 .Lbefore
s_mul_i32 s22, s19, 3
s_sub_u32 s26, s26, s22
s_subb_u32 s27, s27, 0",
    );
    out.label(".Lbefore");
    let advance = |out: &mut Source, pair: u32| {
        out.line(&format!("s_add_u32 s{pair}, s{pair}, s19"));
        out.line(&format!("s_addc_u32 s{0}, s{0}, 0", pair + 1));
    };
    for lag in 0..3 {
        let v = 32 + 4 * lag;
        out.line(&format!(
            "global_load_dwordx4 v[{v}:{}], v1, s[26:27]",
            v + 3
        ));
        advance(&mut out, 26);
    }
    out.comment("every row of the slice: v[44:171]");
    out.line("s_mov_b32 s23, s20");
    let row = |i: u32| 44 + 4 * i;
    for i in 0..SLICE_ROWS {
        let v = row(i);
        out.line(&format!(
            "global_load_dwordx4 v[{v}:{}], v1, s[24:25]",
            v + 3
        ));
        advance(&mut out, 24);
        out.line(&format!("s_cmp_eq_u32 s23, {}", i + 1));
        out.line("s_cbranch_scc1 .Lissued");
    }
    out.label(".Lissued");
    out.comment("the first of several slices leaves the block's last three rows as the history, once it has read it");
    ops(
        &mut out,
        "s_cmp_eq_u32 s17, 0
s_cbranch_scc0 .Lkept
s_cmp_gt_u32 s13, 32
s_cbranch_scc0 .Lkept
s_sub_u32 s22, s13, 3
s_mul_i32 s22, s22, s19
s_add_u32 s26, s6, s22
s_addc_u32 s27, s7, 0",
    );
    for lag in 0..3 {
        let v = 172 + 4 * lag;
        out.line(&format!(
            "global_load_dwordx4 v[{v}:{}], v1, s[26:27]",
            v + 3
        ));
        advance(&mut out, 26);
    }
    out.line("s_waitcnt vmcnt(0)");
    out.line("s_mov_b32 s26, s8");
    out.line("s_mov_b32 s27, s9");
    for lag in 0..3 {
        let v = 172 + 4 * lag;
        out.line(&format!(
            "global_store_dwordx4 v1, v[{v}:{}], s[26:27]",
            v + 3
        ));
        advance(&mut out, 26);
    }
    out.label(".Lkept");
    out.line("s_waitcnt vmcnt(0)");
    out.line("s_cmp_ge_u32 s16, s14");
    out.line("s_cselect_b32 s28, 1, 0");
    let window = |i: u32| if i < 3 { 32 + 4 * i } else { row(i - 3) };
    for i in 0..SLICE_ROWS {
        for c in 0..4 {
            let tap = 16 + 4 * c;
            let y = 3 + c;
            out.line(&format!("v_mul_f32 v{y}, v{}, v{tap}", window(i) + c));
            for lag in 1..4 {
                out.line(&format!(
                    "v_fma_f32 v{y}, v{}, v{}, v{y}",
                    window(i + lag) + c,
                    tap + lag
                ));
            }
        }
        for c in 0..4 {
            out.line(&format!("v_mul_f32 v{}, 0xbfb8aa3b, v{}", 7 + c, 3 + c));
        }
        for c in 0..4 {
            out.line(&format!("v_exp_f32 v{0}, v{0}", 7 + c));
        }
        for c in 0..4 {
            out.line(&format!("v_add_f32 v{0}, 1.0, v{0}", 7 + c));
        }
        for c in 0..4 {
            out.line(&format!("v_rcp_f32 v{0}, v{0}", 7 + c));
        }
        for c in 0..4 {
            out.line(&format!("v_mul_f32 v{0}, v{0}, v{1}", 3 + c, 7 + c));
        }
        out.line("s_cmp_eq_u32 s28, 1");
        out.line(&format!("s_cbranch_scc1 .Lplain{i}"));
        out.line("v_mul_f32 v11, v3, v3");
        for c in 1..4 {
            out.line(&format!("v_fma_f32 v11, v{0}, v{0}, v11", 3 + c));
        }
        over_lanes(&mut out, 11, 12);
        ops(
            &mut out,
            "v_add_f32 v11, 0x358637bd, v11
v_sqrt_f32 v11, v11
v_rcp_f32 v11, v11",
        );
        for c in 0..4 {
            out.line(&format!("v_mul_f32 v{0}, v11, v{0}", 3 + c));
        }
        out.label(&format!(".Lplain{i}"));
        out.line("global_store_dwordx4 v1, v[3:6], s[4:5]");
        advance(&mut out, 4);
        out.line(&format!("s_cmp_eq_u32 s20, {}", i + 1));
        out.line(&format!("s_cbranch_scc1 .Lwalked{i}"));
    }
    out.comment("a lone slice leaves the last three rows of its window; behind row i they are inputs i-2 to i");

    for i in 0..SLICE_ROWS {
        out.label(&format!(".Lwalked{i}"));
        out.line("s_cmp_gt_u32 s13, 32");
        out.line("s_cbranch_scc1 .Lstored");
        for lag in 0..3 {
            let v = window(i + 1 + lag);
            out.line(&format!(
                "global_store_dwordx4 v1, v[{v}:{}], s[8:9]",
                v + 3
            ));
            advance(&mut out, 8);
        }
        out.line("s_branch .Lstored");
    }
    out.label(".Lstored");
    out.line("s_wait_storecnt 0x0");
    out.label(".Ldone");
    out.line("s_endpgm");
    out.finish()
}

/// Rows of the delta rule in flight.
const SETS: usize = 4;
/// Registers of a row: three keys and the query, four words a lane each, then three values and four rates, and one that
/// keeps every row's keys in the same banks.
const SET: usize = 4 * 4 + 3 + 4 + 1;
/// Values of one head that a wave steps, and waves of a group. `plan.rs` counts the groups by both.
const VALUES: usize = 4;
const WAVES: usize = 4;

/// The states of a wave's values, four words a lane each. A word lies in the bank of its number, and a key's word in the
/// bank behind it, so the halves of an instruction that share a key read four banks.
const STATE: usize = 8;
const KEYS: usize = 49;
const DOT: usize = 32;
const ERROR: usize = 40;

/// Every value's sum over the lanes in one register: lane `l` ends with the sum of value `(l / 8 % 2) + 2 * (l / 4 % 2)`.
/// The five additions pair the lanes at the distances 8, 4, 2, 1 and 16. Behind the one at a distance both lanes of a pair
/// hold the same sum, so one of them can carry another value's.
fn gathered(out: &mut Source) {
    let add = |out: &mut Source, sum: usize, mask: usize| {
        out.line(&format!(
            "v_add_f32_dpp v{sum}, v{sum}, v{sum} row_xmask:{mask} row_mask:0xf bank_mask:0xf"
        ));
    };
    for value in 0..VALUES {
        add(out, DOT + value, 8);
    }
    for pair in 0..2 {
        let sum = DOT + 2 * pair;
        out.line(&format!("v_cndmask_b32 v{sum}, v{sum}, v{}, s34", sum + 1));
    }
    for pair in 0..2 {
        add(out, DOT + 2 * pair, 4);
    }
    out.line(&format!("v_cndmask_b32 v{DOT}, v{DOT}, v{}, s35", DOT + 2));
    add(out, DOT, 2);
    add(out, DOT, 1);
    out.line(&format!("v_permlanex16_b32 v{}, v{DOT}, s24, s25", DOT + 1));
    out.line(&format!("v_add_f32 v{DOT}, v{}, v{DOT}", DOT + 1));
}

/// Four waves of a group step sixteen values of one head, four each: a wave loads a key once for all its values.
pub fn delta() -> String {
    let mut out = Source::new(
        "nano_delta_gfx1201_v1.s",
        "Nano GDP. One wave for four values of a local head, four neighbours a group. The state rows stay in registers across the entire pass, and the rows ahead load while one is stepped.",
    );
    out.comment("mixed, rates, the seat's entry, output, local heads, tokens, where the state begins in the record");
    ops(
        &mut out,
        &format!(
            "s_load_dwordx8 s[4:11], s[0:1], 0x0
s_load_dwordx4 s[12:15], s[0:1], 0x20
v_lshrrev_b32 v1, 5, v0
v_and_b32 v0, 31, v0
s_waitcnt lgkmcnt(0)
s_load_dwordx2 s[30:31], s[8:9], 0x0
s_mov_b32 s32, s14
v_readfirstlane_b32 s15, v1
s_lshl_b32 s14, ttmp9, {}
s_add_u32 s14, s14, s15
s_lshl_b32 s14, s14, {}
s_lshr_b32 s15, s14, 6
s_waitcnt lgkmcnt(0)
s_add_u32 s8, s30, s32
s_addc_u32 s9, s31, 0
s_cmp_eq_u32 s13, 0
s_cbranch_scc1 .Ldone
s_cmp_ge_u32 s15, s12
s_cbranch_scc1 .Ldone
s_cmp_gt_u32 s12, 24
s_cbranch_scc1 .Ldone",
            WAVES.ilog2(),
            VALUES.ilog2()
        ),
    );
    out.comment("the wave's first value s14, its head s15; each lane's value of the four v2");
    out.comment("offsets in a row: the state's v5, the keys' v[26:28], the query's v29, the values' v[36:38], the rates' v[44:47], the answer's v6");
    ops(
        &mut out,
        "s_lshl_b32 s16, s14, 9
v_lshlrev_b32 v1, 4, v0
v_add_u32 v5, s16, v1
v_bfe_u32 v2, v0, 3, 1
v_bfe_u32 v3, v0, 2, 1
v_lshl_add_u32 v2, v3, 1, v2
v_lshlrev_b32 v2, 2, v2
s_lshl_b32 s17, s15, 9
v_add_u32 v29, s17, v1
s_lshl_b32 s18, s12, 9
v_add_u32 v26, s18, v29
v_add_u32 v27, s18, v26
v_add_u32 v28, s18, v27
s_lshl_b32 s16, s14, 2
v_add_u32 v6, s16, v2
s_lshl_b32 s21, s12, 11
v_add_u32 v36, s21, v6
s_lshl_b32 s19, s12, 8
v_add_u32 v37, s19, v36
v_add_u32 v38, s19, v37
s_lshl_b32 s17, s15, 2
v_mov_b32 v44, s17
s_lshl_b32 s20, s12, 2
v_add_u32 v45, s20, v44
v_add_u32 v46, s20, v45
v_add_u32 v47, s20, v46
s_mul_i32 s22, s12, 2816
s_lshl_b32 s23, s12, 4
s_mov_b32 s24, 0x76543210
s_mov_b32 s25, 0xfedcba98
s_mov_b32 s34, 0xff00ff00
s_mov_b32 s35, 0xf0f0f0f0
s_sub_u32 s26, s13, 1",
    );
    for value in 0..VALUES {
        let to = STATE + 4 * value;
        out.line(&format!(
            "global_load_dwordx4 v[{to}:{}], v5, s[8:9] offset:{}",
            to + 3,
            512 * value
        ));
    }
    let base = |set: usize| KEYS + SET * set;
    let issue = |out: &mut Source, set: usize| {
        let at = base(set);
        out.line(&format!("global_load_dword v{}, v44, s[6:7]", at + 19));
        for i in 0..3 {
            let key = at + 4 * i;
            out.line(&format!(
                "global_load_dwordx4 v[{key}:{}], v{}, s[4:5]",
                key + 3,
                26 + i
            ));
            out.line(&format!(
                "global_load_dword v{}, v{}, s[4:5]",
                at + 16 + i,
                36 + i
            ));
            out.line(&format!(
                "global_load_dword v{}, v{}, s[6:7]",
                at + 20 + i,
                45 + i
            ));
        }
        out.line(&format!(
            "global_load_dwordx4 v[{}:{}], v29, s[4:5]",
            at + 12,
            at + 15
        ));
        out.comment("the next row, or the last one again");
        ops(
            out,
            "s_cmp_eq_u32 s26, 0
s_cselect_b32 s27, 0, s22
s_cselect_b32 s28, 0, s23
s_cselect_b32 s29, 0, 1
s_add_u32 s4, s4, s27
s_addc_u32 s5, s5, 0
s_add_u32 s6, s6, s28
s_addc_u32 s7, s7, 0
s_sub_u32 s26, s26, s29",
        );
    };
    for set in 0..SETS {
        issue(&mut out, set);
    }
    let loads = 11 * (SETS - 1);
    let state = |value: usize, word: usize| STATE + 4 * value + word;
    // The products of every value's state row with one key, in the lane's own order.
    let dots = |out: &mut Source, key: usize| {
        for word in 0..4 {
            let op = if word == 0 { "mul" } else { "fmac" };
            for value in (0..VALUES).step_by(2) {
                out.line(&format!(
                    "v_dual_{op}_f32 v{}, v{}, v{} :: v_dual_{op}_f32 v{}, v{}, v{}",
                    DOT + value,
                    state(value, word),
                    key + word,
                    DOT + value + 1,
                    key + word,
                    state(value + 1, word)
                ));
            }
        }
        gathered(out);
    };
    out.label(".Ltoken");
    for set in 0..SETS {
        let at = base(set);
        out.line(&format!("s_waitcnt vmcnt({loads})"));
        out.line(&format!("v_mul_f32 v30, 0x3fb8aa3b, v{}", at + 19));
        out.line("v_exp_f32 v30, v30");
        out.line("v_mov_b32 v31, v30");
        for value in 0..VALUES {
            for word in [0, 2] {
                let one = state(value, word);
                out.line(&format!(
                    "v_dual_mul_f32 v{one}, v{one}, v30 :: v_dual_mul_f32 v{0}, v{0}, v31",
                    one + 1
                ));
            }
        }
        for i in 0..3 {
            let key = at + 4 * i;
            dots(&mut out, key);
            out.line(&format!("v_sub_f32 v{DOT}, v{}, v{DOT}", at + 16 + i));
            out.line(&format!("v_mul_f32 v{DOT}, v{}, v{DOT}", at + 20 + i));
            for value in 0..VALUES {
                let lane = 8 * (value % 2) + 4 * (value / 2);
                out.line(&format!(
                    "v_mov_b32_dpp v{}, v{DOT} row_share:{lane} row_mask:0xf bank_mask:0xf",
                    ERROR + value
                ));
            }
            for value in (0..VALUES).step_by(2) {
                for word in 0..4 {
                    let other = word ^ 1;
                    out.line(&format!(
                        "v_dual_fmac_f32 v{}, v{}, v{} :: v_dual_fmac_f32 v{}, v{}, v{}",
                        state(value, word),
                        ERROR + value,
                        key + word,
                        state(value + 1, other),
                        ERROR + value + 1,
                        key + other
                    ));
                }
            }
        }
        dots(&mut out, at + 12);
        ops(
            &mut out,
            &format!(
                "v_mul_f32 v{DOT}, 0x3db504f3, v{DOT}
s_mov_b32 exec_lo, 0x1111
global_store_dword v6, v{DOT}, s[10:11]
s_mov_b32 exec_lo, -1
s_add_u32 s10, s10, s19
s_addc_u32 s11, s11, 0
s_sub_u32 s13, s13, 1
s_cmp_eq_u32 s13, 0
s_cbranch_scc1 .Lstepped"
            ),
        );
        issue(&mut out, set);
    }
    out.line("s_branch .Ltoken");
    out.label(".Lstepped");
    out.line("s_waitcnt vmcnt(0)");
    for value in 0..VALUES {
        let from = STATE + 4 * value;
        out.line(&format!(
            "global_store_dwordx4 v5, v[{from}:{}], s[8:9] offset:{}",
            from + 3,
            512 * value
        ));
    }
    out.line("s_wait_storecnt 0x0");
    out.label(".Ldone");
    out.line("s_endpgm");
    out.finish()
}
