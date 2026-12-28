// =============================================================================
// File: nano_sample.rs
// Description: Exact Nano draws and point judgments in global lane order on equal vocabulary shards.
// Example: kernel-forge --emit nano-sample-draw backends/amd/asm backends/amd/src/emitter nano_sample_draw
// =============================================================================

//! Each rank reads a contiguous part of the row. Each of the 256 draw lanes therefore visits
//! the ranks in order. Only integers cross that boundary after the peak is known. See
//! SampledPickRepr::of_row and the point case of SpeculativePickRepr::of_row.

use super::nano_pick::{combine, fold, picked};
use super::sampled_pick::{
    GOLDEN, POLYNOMIAL, accumulate, barrier, high_product, multiply_constant, scan, split_mix64,
    weight,
};
use crate::asm::Source;

fn lines(out: &mut Source, body: &str) {
    for s in body.lines().map(str::trim).filter(|s| !s.is_empty()) {
        if let Some(label) = s.strip_suffix(':') {
            out.label(label)
        } else {
            out.line(s)
        }
    }
}

fn params(out: &mut Source) {
    for (r, coef) in (23..).zip(POLYNOMIAL) {
        out.line(&format!("s_mov_b32 s{r}, 0x{coef:08x}"));
    }
    lines(
        out,
        "
        s_lshl_b32 s54, s30, 5
        s_load_dwordx8 s[72:79], s[8:9], s54
        s_wait_kmcnt 0x0
        s_mov_b32 s20, s72
        s_mov_b32 s8, s78
        s_cmp_eq_u32 s8, 0
        s_cbranch_scc1 .Lend",
    );
}

/// A wave closes the 128 peaks. In the count register it sums invalid flags instead.
/// A NaN, a positive infinity or a row of negative infinities answers with no token.
pub fn peak() -> String {
    let mut a = Source::new(
        "nano_sample_peak_gfx1201_v1.s",
        "The peak of a Nano sampling row, shared with the ranks before either pass over weights.",
    );
    let out = &mut a;
    lines(
        out,
        "s_load_dwordx8 s[4:11], s[0:1], 0
        s_load_dwordx4 s[12:15], s[0:1], 32
        s_load_dwordx4 s[28:31], s[0:1], 48
        s_mov_b32 s16, ttmp9
        s_lshl_b32 s19, s16, 10
        v_lshlrev_b32_e32 v1, 3, v0
        v_add_nc_u32_e32 v1, s19, v1
        s_wait_kmcnt 0",
    );
    picked(out);
    out.line("s_cbranch_scc0 .Lend");
    for j in 0..4 {
        let v = 24 + 2 * j;
        out.line(&format!(
            "global_load_dwordx2 v[{v}:{}], v1, s[4:5] offset:{}",
            v + 1,
            j * 256
        ));
    }
    out.line("s_wait_loadcnt 0");
    for j in 0..4 {
        let v = 24 + 2 * j;
        out.line(&format!("v_lshrrev_b32_e32 v{}, 31, v{v}", 12 + j));
        out.line(&format!("v_and_b32_e32 v{}, 0x7ffff, v{v}", 8 + j));
        out.line(&format!("v_mov_b32_e32 v{}, v{}", 4 + j, v + 1));
    }
    for j in 1..4 {
        combine(out, 4 + j, 8 + j, 12 + j);
    }
    fold(out);
    lines(
        out,
        "s_lshl_b32 s19, s16, 5
        v_mov_b32_e32 v1, s19
        v_mov_b32_e32 v2, 0xff800000
        v_cmp_ne_u32_e64 s24, 0, v12
        v_cndmask_b32_e64 v4, v4, v2, s24",
    );
    for (i, s) in [8, 10, 28, 30].into_iter().enumerate() {
        if i != 0 {
            out.line(&format!("s_cmp_eq_u32 s6, {i}"));
            out.line("s_cbranch_scc1 .Lstored");
        }
        out.line(&format!("global_store_dword v1, v4, s[{s}:{}]", s + 1));
    }
    lines(
        out,
        ".Lstored:
        s_wait_storecnt 0
        .Lend:
        s_endpgm",
    );
    a.finish()
}

/// Writes one contribution to the same lane of every rank. Each base already includes
/// this rank's offset. The positive count starts at bit 42, above at most 1024 * 2^31.
fn share(out: &mut Source, instr: &str, done: &str) {
    for rank in 0..4 {
        let s = 12 + rank * 2;
        if rank != 0 {
            out.line(&format!("s_cmp_eq_u32 s6, {rank}"));
            out.line(&format!("s_cbranch_scc1 {done}"));
        }
        out.line(&format!("{instr}, s[{s}:{}]", s + 1));
    }
    out.label(done);
}

/// Four waves cover 32 lanes of the global draw. One group for each such set in each row.
/// s[4:5] the local row plane, s6 the number of ranks, s7 this rank, s[8:9] its parameters,
/// s10 the row stride, s11 log2 of the local width and s[12:19] the destinations.
pub fn mass() -> String {
    let mut a = Source::new(
        "nano_sample_mass_gfx1201_v1.s",
        "The sums and counts of 256 lanes on a Nano vocabulary rank, and the weight of the proposed point.",
    );
    let out = &mut a;
    lines(
        out,
        "s_load_dwordx16 s[4:19], s[0:1], 0
        s_mov_b32 s28, ttmp9
        s_lshr_b32 s30, s28, 3
        s_and_b32 s29, s28, 7
        s_wait_kmcnt 0",
    );
    params(out);
    lines(
        out,
        "s_mul_i32 s31, s30, s10
        s_add_u32 s4, s4, s31
        s_addc_u32 s5, s5, 0
        s_mul_i32 s31, s30, s6
        s_mul_i32 s31, s31, 2112
        s_lshl_b32 s32, s29, 5
        v_and_b32_e32 v1, 31, v0
        v_add_nc_u32_e32 v1, s32, v1
        v_lshlrev_b32_e32 v9, 2, v1
        v_lshrrev_b32_e32 v16, 5, v0
        v_lshlrev_b32_e32 v16, 10, v16
        v_add_nc_u32_e32 v9, v16, v9
        v_mov_b32_e32 v2, 0
        v_mov_b32_e32 v3, 0
        v_mov_b32_e32 v4, 0
        s_sub_u32 s34, s11, 14
        s_lshl_b32 s34, 1, s34",
    );
    let waves = 4;
    let unroll = 16;
    let turn = 1024 * waves * unroll;
    out.label(".Lcycle");
    for i in 0..unroll {
        out.line(&format!(
            "global_load_dword v{}, v9, s[4:5] offset:{}",
            32 + i,
            1024 * waves * i
        ));
    }
    out.line(&format!("v_add_nc_u32_e32 v9, {turn}, v9"));
    for i in 0..unroll {
        out.line(&format!("s_wait_loadcnt {}", unroll - i - 1));
        weight(out, 32 + i);
        accumulate(out, 15);
        lines(
            out,
            "v_cmp_lt_u32_e64 s56, 0, v15
            v_cndmask_b32_e64 v17, 0, 1, s56
            v_add_nc_u32_e32 v4, v17, v4",
        );
    }
    lines(
        out,
        "
        s_sub_u32 s34, s34, 1
        s_cmp_lg_u32 s34, 0
        s_cbranch_scc1 .Lcycle
        v_lshlrev_b32_e32 v4, 10, v4
        v_or_b32_e32 v3, v3, v4",
    );
    {
        lines(
            out,
            "v_lshlrev_b32_e32 v16, 3, v0
            ds_store_b64 v16, v[2:3]
            s_wait_dscnt 0x0",
        );
        barrier(out);
        lines(
            out,
            "v_cmp_gt_u32_e64 s56, 32, v0
            s_and_b32 exec_lo, exec_lo, s56
            s_cbranch_execz .Lend",
        );
        for wave in 1..waves {
            out.line(&format!("ds_load_b64 v[18:19], v16 offset:{}", wave * 256));
            lines(
                out,
                "s_wait_dscnt 0x0
                v_add_co_u32 v2, vcc_lo, v2, v18
                v_add_co_ci_u32_e32 v3, vcc_lo, v3, v19, vcc_lo",
            );
        }
    }
    lines(
        out,
        "
        v_lshlrev_b32_e32 v18, 3, v1

        v_add_nc_u32_e32 v18, s31, v18",
    );
    share(out, "global_store_dwordx2 v18, v[2:3]", ".Lsums");
    lines(
        out,
        "s_cmp_lg_u32 s29, 0
        s_cbranch_scc1 .Lend
        s_lshr_b32 s34, s73, s11
        s_cmp_lg_u32 s34, s7
        s_cbranch_scc1 .Lend
        s_mov_b32 exec_lo, 1
        s_lshl_b32 s34, s7, s11
        s_sub_u32 s34, s73, s34
        s_lshl_b32 s34, s34, 2
        v_mov_b32_e32 v16, s34
        global_load_dword v19, v16, s[4:5]
        s_wait_loadcnt 0",
    );
    weight(out, 19);
    lines(
        out,
        "s_add_u32 s34, s31, 2048
        v_mov_b32_e32 v18, s34",
    );
    share(out, "global_store_dword v18, v15", ".Lend");
    lines(
        out,
        "s_wait_storecnt 0
        s_endpgm",
    );
    a.finish()
}

/// The plain draw uses purpose 0, acceptance 2 << 32, residual 3 << 32.
fn point(out: &mut Source, purpose: &str) {
    out.line("s_mov_b64 s[40:41], s[76:77]");
    multiply_constant(out, 40, GOLDEN);
    lines(
        out,
        "s_add_u32 s40, s40, s74
        s_addc_u32 s41, s41, s75",
    );
    out.line(&format!("s_add_u32 s41, s41, {purpose}"));
    split_mix64(out, 40);
    out.line(&format!("s_xor_b32 s41, s41, {purpose}"));
    split_mix64(out, 40);
    high_product(out);
}

/// In s[4:5] the local logits, s6 and s7 the count and index of ranks, s[8:9] the row records,
/// s[10:11] the received lanes, s[12:13] the result plane on rank zero, s14 the logit stride,
/// s15 log2 of the local width. v30:v31 hold the sum of earlier ranks in this lane.
pub fn draw() -> String {
    let mut a = Source::new(
        "nano_sample_draw_gfx1201_v1.s",
        "An ordinary draw or a point judgment in global lane order on equal Nano vocabulary shards.",
    );
    let out = &mut a;
    lines(
        out,
        "s_load_dwordx16 s[4:19], s[0:1], 0
        s_mov_b32 s30, ttmp9
        s_wait_kmcnt 0",
    );
    params(out);
    lines(
        out,
        "s_lshl_b32 s54, s30, 4
        s_add_u32 s12, s12, s54
        s_addc_u32 s13, s13, 0
        v_mov_b32_e32 v8, 0
        s_mov_b32 s52, -1
        s_mov_b32 s53, -1
        s_mov_b32 s44, 0
        s_cmp_eq_u32 s20, 0xff800000
        s_cbranch_scc1 .Lanswer
        s_mul_i32 s54, s30, s6
        s_mul_i32 s54, s54, 2112
        s_add_u32 s10, s10, s54
        s_addc_u32 s11, s11, 0
        v_lshlrev_b32_e32 v1, 3, v0
        v_cmp_eq_u32_e64 s56, 0, v0
        s_and_saveexec_b32 s57, s56
        ds_store_b32 v8, v8 offset:2076
        v_mov_b32_e32 v17, -1
        ds_store_b32 v8, v17 offset:2048
        s_wait_dscnt 0
        s_mov_b32 exec_lo, s57",
    );
    barrier(out);
    lines(
        out,
        "
        s_mov_b32 s34, 0
        s_lshr_b32 s35, s73, s15
        s_mov_b32 s45, 0
        v_mov_b32_e32 v2, 0
        v_mov_b32_e32 v3, 0
        v_mov_b32_e32 v4, 0
        .Lrank:
        global_load_dwordx2 v[20:21], v1, s[10:11]
        s_cmp_lg_u32 s35, s34
        s_cbranch_scc1 .Lother
        global_load_dword v27, v8, s[10:11] offset:2048
        .Lother:
        s_wait_loadcnt 0
        v_lshrrev_b32_e32 v18, 10, v21
        v_add_nc_u32_e32 v4, v4, v18
        v_and_b32_e32 v21, 1023, v21
        s_cmp_lg_u32 s35, s34
        s_cbranch_scc1 .Lcounted
        v_readfirstlane_b32 s45, v27
        s_and_b32 s55, s73, 255
        v_cmp_eq_u32_e64 s56, s55, v0
        v_cndmask_b32_e64 v17, 0, v27, s56
        v_sub_co_u32 v20, vcc_lo, v20, v17
        v_sub_co_ci_u32_e32 v21, vcc_lo, v21, v8, vcc_lo
        .Lcounted:
        s_cmp_lg_u32 s34, s7
        s_cbranch_scc1 .Lnext
        v_mov_b32_e32 v30, v2
        v_mov_b32_e32 v31, v3
        v_mov_b32_e32 v24, v20
        v_mov_b32_e32 v25, v21
        .Lnext:
        v_add_co_u32 v2, vcc_lo, v2, v20
        v_add_co_ci_u32_e32 v3, vcc_lo, v3, v21, vcc_lo
        s_add_u32 s10, s10, 2112
        s_addc_u32 s11, s11, 0
        s_add_u32 s34, s34, 1
        s_cmp_lt_u32 s34, s6
        s_cbranch_scc1 .Lrank
        ds_add_u32 v8, v4 offset:2076
        v_mov_b32_e32 v20, v2
        v_mov_b32_e32 v21, v3",
    );
    scan(out);
    lines(
        out,
        "
        ds_load_b64 v[18:19], v8 offset:2040
        ds_load_b32 v17, v8 offset:2076
        s_wait_dscnt 0x0
        v_readfirstlane_b32 s36, v18
        v_readfirstlane_b32 s37, v19
        v_readfirstlane_b32 s44, v17
        s_mov_b32 s46, 0
        s_mov_b32 s53, 2
        s_cmp_eq_u32 s73, -1
        s_cbranch_scc1 .Ldraw
        s_mov_b64 s[32:33], s[36:37]
        s_add_u32 s36, s36, s45
        s_addc_u32 s37, s37, 0",
    );
    point(out, "2");
    lines(
        out,
        "
        s_mov_b32 s52, s73
        s_mov_b32 s53, 0
        s_cmp_lg_u32 s39, 0
        s_cbranch_scc1 .Lrefused
        s_cmp_lt_u32 s38, s45
        s_cbranch_scc1 .Lanswer
        .Lrefused:
        s_mov_b64 s[36:37], s[32:33]
        s_mov_b32 s46, 3
        s_mov_b32 s53, 1
        .Ldraw:",
    );
    point(out, "s46");

    // The rank whose interval inside the selected lane contains the point owns the draw.
    lines(
        out,
        "v_sub_co_u32 v22, vcc_lo, v2, v20
        v_sub_co_ci_u32_e32 v23, vcc_lo, v3, v21, vcc_lo
        v_add_co_u32 v22, vcc_lo, v22, v30
        v_add_co_ci_u32_e32 v23, vcc_lo, v23, v31, vcc_lo
        v_add_co_u32 v24, vcc_lo, v22, v24
        v_add_co_ci_u32_e32 v25, vcc_lo, v23, v25, vcc_lo
        v_cmp_le_u64_e64 s56, v[22:23], s[38:39]
        v_cmp_lt_u64_e64 s57, s[38:39], v[24:25]
        s_and_b32 s56, s56, s57
        s_and_saveexec_b32 s57, s56
        v_sub_co_u32 v22, vcc_lo, s38, v22
        v_sub_co_ci_u32_e32 v23, vcc_lo, s39, v23, vcc_lo
        ds_store_b32 v8, v0 offset:2048
        ds_store_b64 v8, v[22:23] offset:2056
        s_wait_dscnt 0
        s_mov_b32 exec_lo, s57",
    );
    barrier(out);
    lines(
        out,
        "ds_load_b32 v16, v8 offset:2048
        ds_load_b64 v[18:19], v8 offset:2056
        s_wait_dscnt 0
        v_readfirstlane_b32 s49, v16
        v_readfirstlane_b32 s50, v18
        v_readfirstlane_b32 s51, v19
        s_cmp_eq_u32 s49, -1
        s_cbranch_scc1 .Lend
        s_mul_i32 s54, s30, s14
        s_add_u32 s4, s4, s54
        s_addc_u32 s5, s5, 0
        s_sub_u32 s54, s15, 8
        v_lshlrev_b32_e32 v9, s54, v0
        v_add_nc_u32_e32 v9, s49, v9
        v_lshlrev_b32_e32 v16, 2, v9
        s_lshl_b32 s48, s7, s15
        v_add_nc_u32_e32 v9, s48, v9
        v_mov_b32_e32 v2, 0
        v_mov_b32_e32 v3, 0
        v_mov_b32_e32 v44, 0
        v_mov_b32_e32 v45, 0
        v_mov_b32_e32 v46, 0
        v_mov_b32_e32 v47, 0",
    );
    // A thread covers four successive elements of its lane on one rank, two on
    // either of two and one on each of four. Unused weights remain zero.
    for i in 0..4 {
        if i == 1 || i == 2 {
            out.line(&format!("s_cmp_eq_u32 s6, {}", 4 / i));
            out.line("s_cbranch_scc1 .Lloaded");
        }
        out.line(&format!(
            "global_load_dword v{}, v16, s[4:5] offset:{}",
            40 + i,
            1024 * i
        ));
    }
    out.label(".Lloaded");
    out.line("s_wait_loadcnt 0");
    for i in 0..4 {
        if i == 1 || i == 2 {
            out.line(&format!("s_cmp_eq_u32 s6, {}", 4 / i));
            out.line("s_cbranch_scc1 .Ladded");
        }
        weight(out, 40 + i);
        out.line(&format!("v_add_nc_u32_e32 v26, {}, v9", i * 256));
        out.line("v_cmp_eq_u32_e64 s56, s73, v26");
        out.line(&format!("v_cndmask_b32_e64 v{}, v15, 0, s56", 44 + i));
        accumulate(out, 44 + i);
    }
    lines(
        out,
        ".Ladded:
        v_mov_b32_e32 v20, v2
        v_mov_b32_e32 v21, v3",
    );
    scan(out);
    lines(
        out,
        "v_sub_co_u32 v22, vcc_lo, v2, v20
        v_sub_co_ci_u32_e32 v23, vcc_lo, v3, v21, vcc_lo
        v_cmp_le_u64_e64 s56, v[22:23], s[50:51]
        v_cmp_lt_u64_e64 s57, s[50:51], v[2:3]
        s_and_b32 s56, s56, s57
        s_and_saveexec_b32 s57, s56
        v_mov_b32_e32 v24, v9",
    );
    for i in 0..3 {
        out.line(&format!("v_add_co_u32 v22, vcc_lo, v22, v{}", 44 + i));
        out.line("v_add_co_ci_u32_e32 v23, vcc_lo, 0, v23, vcc_lo");
        out.line(&format!("v_add_nc_u32_e32 v26, {}, v9", (i + 1) * 256));
        out.line("v_cmp_le_u64_e64 s58, v[22:23], s[50:51]");
        out.line("v_cndmask_b32_e64 v24, v24, v26, s58");
    }
    lines(
        out,
        "ds_store_b32 v8, v24 offset:2052
        s_wait_dscnt 0
        s_mov_b32 exec_lo, s57",
    );
    barrier(out);
    lines(
        out,
        "ds_load_b32 v17, v8 offset:2052
        s_wait_dscnt 0
        v_readfirstlane_b32 s52, v17
        s_branch .Lstore
        .Lanswer:
        s_cmp_lg_u32 s7, 0
        s_cbranch_scc1 .Lend
        .Lstore:
        v_cmp_eq_u32_e64 s56, 0, v0
        s_and_b32 exec_lo, exec_lo, s56
        v_mov_b32_e32 v2, s52
        v_mov_b32_e32 v3, s53
        v_mov_b32_e32 v4, s44
        v_mov_b32_e32 v5, 0
        s_cmp_lg_u32 s73, -1
        s_cbranch_scc1 .Lrecord
        s_cmp_eq_u32 s52, -1
        s_cselect_b32 s53, 0, 1
        v_mov_b32_e32 v3, s44
        v_mov_b32_e32 v4, s53
        .Lrecord:
        global_store_dwordx4 v8, v[2:5], s[12:13]
        s_wait_storecnt 0
        .Lend:
        s_endpgm",
    );
    a.finish()
}

/// Only rank zero sees the host's selection pages. A wave per 32 rows copies the
/// selected answers from all ranks after the ranks have finished their draws.
pub fn send() -> String {
    let mut a = Source::new(
        "nano_sample_send_gfx1201_v1.s",
        "Publish the selected Nano draws and judgments to the selection page.",
    );
    lines(
        &mut a,
        "s_load_dwordx8 s[4:11], s[0:1], 0
        s_load_dwordx4 s[12:15], s[0:1], 32
        s_mov_b32 s16, ttmp9
        s_lshl_b32 s17, s16, 5
        v_add_nc_u32_e32 v1, s17, v0
        s_wait_kmcnt 0
        s_bitcmp1_b32 s16, 0
        s_cselect_b32 s18, s13, s12
        s_cselect_b32 s19, s15, s14
        s_bitcmp1_b32 s16, 1
        s_cselect_b32 s18, s19, s18
        s_mov_b32 exec_lo, s18
        s_cbranch_execz .Lend
        v_lshlrev_b32_e32 v6, 4, v1
        global_load_dwordx4 v[2:5], v6, s[4:5]
        v_lshlrev_b32_e32 v1, 2, v1
        s_wait_loadcnt 0
        global_store_dword v1, v2, s[6:7]
        global_store_dwordx4 v6, v[2:5], s[8:9]
        s_wait_storecnt 0
        .Lend:
        s_endpgm",
    );
    a.finish()
}
