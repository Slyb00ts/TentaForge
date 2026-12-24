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
const SETS: u32 = 4;
/// Registers of a row: three keys and the query, four words a lane each, three values and four rates.
const SET: u32 = 4 * 4 + 3 + 4;

/// Eight waves of a group step eight values of one head: they read the same keys at nearly the same time.
pub fn delta() -> String {
    let mut out = Source::new(
        "nano_delta_gfx1201_v1.s",
        "Nano GDP. One wave per local head and value, eight neighbours a group. The state row stays in registers across the entire pass, and the rows ahead load while one is stepped.",
    );
    out.comment("mixed, rates, the seat's entry, output, local heads, tokens, where the state begins in the record");
    ops(
        &mut out,
        "s_load_dwordx8 s[4:11], s[0:1], 0x0
s_load_dwordx4 s[12:15], s[0:1], 0x20
v_lshrrev_b32 v1, 5, v0
v_and_b32 v0, 31, v0
s_waitcnt lgkmcnt(0)
s_load_dwordx2 s[30:31], s[8:9], 0x0
s_mov_b32 s32, s14
v_readfirstlane_b32 s15, v1
s_lshl_b32 s14, ttmp9, 3
s_add_u32 s14, s14, s15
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
    );
    out.comment("offsets in a row: the state's v5, the keys' v[20:22], the query's v23, the values' v[24:26], the rates' v[27:30], the answer's v6");
    ops(
        &mut out,
        "s_lshl_b32 s16, s14, 9
v_lshlrev_b32 v1, 4, v0
v_add_u32 v5, s16, v1
s_lshl_b32 s17, s15, 9
v_add_u32 v23, s17, v1
s_lshl_b32 s18, s12, 9
v_add_u32 v20, s18, v23
v_add_u32 v21, s18, v20
v_add_u32 v22, s18, v21
s_lshl_b32 s16, s14, 2
v_mov_b32 v6, s16
s_lshl_b32 s21, s12, 11
v_add_u32 v24, s21, v6
s_lshl_b32 s19, s12, 8
v_add_u32 v25, s19, v24
v_add_u32 v26, s19, v25
s_lshl_b32 s17, s15, 2
v_mov_b32 v27, s17
s_lshl_b32 s20, s12, 2
v_add_u32 v28, s20, v27
v_add_u32 v29, s20, v28
v_add_u32 v30, s20, v29
s_mul_i32 s22, s12, 2816
s_lshl_b32 s23, s12, 4
s_mov_b32 s24, 0x76543210
s_mov_b32 s25, 0xfedcba98
s_sub_u32 s26, s13, 1
global_load_dwordx4 v[8:11], v5, s[8:9]",
    );
    let base = |set: u32| 32 + SET * set;
    let issue = |out: &mut Source, set: u32| {
        let at = base(set);
        out.line(&format!("global_load_dword v{}, v27, s[6:7]", at + 19));
        for i in 0..3 {
            let key = at + 4 * i;
            out.line(&format!(
                "global_load_dwordx4 v[{key}:{}], v{}, s[4:5]",
                key + 3,
                20 + i
            ));
            out.line(&format!(
                "global_load_dword v{}, v{}, s[4:5]",
                at + 16 + i,
                24 + i
            ));
            out.line(&format!(
                "global_load_dword v{}, v{}, s[6:7]",
                at + 20 + i,
                28 + i
            ));
        }
        out.line(&format!(
            "global_load_dwordx4 v[{}:{}], v23, s[4:5]",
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
    let dot = |out: &mut Source, key: u32| {
        out.line(&format!("v_mul_f32 v18, v8, v{key}"));
        for i in 1..4 {
            out.line(&format!("v_fma_f32 v18, v{}, v{}, v18", 8 + i, key + i));
        }
        for mask in [8, 4, 2, 1] {
            out.line(&format!(
                "v_add_f32_dpp v18, v18, v18 row_xmask:{mask} row_mask:0xf bank_mask:0xf"
            ));
        }
        out.line("v_permlanex16_b32 v19, v18, s24, s25");
        out.line("v_add_f32 v18, v19, v18");
    };
    out.label(".Ltoken");
    for set in 0..SETS {
        let at = base(set);
        out.line(&format!("s_waitcnt vmcnt({loads})"));
        out.line(&format!("v_mul_f32 v17, 0x3fb8aa3b, v{}", at + 19));
        out.line("v_exp_f32 v17, v17");
        for i in 8..12 {
            out.line(&format!("v_mul_f32 v{i}, v17, v{i}"));
        }
        for i in 0..3 {
            let key = at + 4 * i;
            dot(&mut out, key);
            out.line(&format!("v_sub_f32 v16, v{}, v18", at + 16 + i));
            out.line(&format!("v_mul_f32 v16, v{}, v16", at + 20 + i));
            for j in 0..4 {
                out.line(&format!("v_fma_f32 v{0}, v16, v{1}, v{0}", 8 + j, key + j));
            }
        }
        dot(&mut out, at + 12);
        ops(
            &mut out,
            "v_mul_f32 v18, 0x3db504f3, v18
s_mov_b32 exec_lo, 1
global_store_dword v6, v18, s[10:11]
s_mov_b32 exec_lo, -1
s_add_u32 s10, s10, s19
s_addc_u32 s11, s11, 0
s_sub_u32 s13, s13, 1
s_cmp_eq_u32 s13, 0
s_cbranch_scc1 .Lstepped",
        );
        issue(&mut out, set);
    }
    out.line("s_branch .Ltoken");
    out.label(".Lstepped");
    ops(
        &mut out,
        "s_waitcnt vmcnt(0)
global_store_dwordx4 v5, v[8:11], s[8:9]
s_wait_storecnt 0x0",
    );
    out.label(".Ldone");
    out.line("s_endpgm");
    out.finish()
}
