// =============================================================================
// File: nano_product.rs
// Description: One wave per matrix row for Nano direct-product controls.
// Example: kernel-forge nano-product backends/amd/asm/nano_product_gfx1201_v1.s
// =============================================================================
use crate::asm::Source;

pub fn write() -> String {
    let mut out = Source::new(
        "nano_product_gfx1201_v1.s",
        "Nano matrix vector product over unmodified F32, BF16, Q8_0, MXFP4, K and IQ blocks.",
    );
    out.comment("weights, input, output, block count, GGUF type, indexed lane table");
    out.comment("type bit 31 stores (16 * tanh(max(sum, 0) / 16))^2 instead of the row sum");
    for op in [
        "s_load_dwordx8 s[4:11], s[0:1], 0x0",
        "s_mov_b32 s12, ttmp9",
        "s_lshl_b32 s13, s12, 2",
        "v_mov_b32 v1, s13",
        "v_lshlrev_b32 v2, 2, v0",
        "v_mov_b32 v3, 0",
        "v_and_b32 v4, 15, v0",
        "v_lshrrev_b32 v5, 4, v0",
        "v_lshlrev_b32 v5, 2, v5",
        "s_mov_b32 s16, 0x76543210",
        "s_mov_b32 s17, 0xfedcba98",
        "s_waitcnt lgkmcnt(0)",
        "s_cmp_eq_u32 s10, 0",
        "s_cbranch_scc1 .Ldone",
        "s_lshr_b32 s24, s11, 31",
        "s_and_b32 s11, s11, 0x7fffffff",
    ] {
        out.line(op);
    }
    for (code, stride) in [(0, 128), (8, 34), (30, 64), (39, 17)] {
        out.line(&format!("s_cmp_eq_u32 s11, {code}"));
        out.line(&format!("s_cbranch_scc0 .Lnext{code}"));
        out.line(&format!("s_mul_i32 s14, s10, {stride}"));
        out.line("s_mul_i32 s14, s14, s12");
        out.line("v_mov_b32 v6, s14");
        out.label(&format!(".Lloop{code}"));
        out.line("global_load_dword v7, v2, s[6:7]");
        let instructions: &[&str] = match code {
            0 => &[
                "v_lshlrev_b32 v9, 2, v0",
                "v_add_u32 v9, v6, v9",
                "global_load_dword v8, v9, s[4:5]",
                "s_waitcnt vmcnt(0)",
            ],
            30 => &[
                "v_lshlrev_b32 v9, 1, v0",
                "v_add_u32 v9, v6, v9",
                "global_load_ushort v8, v9, s[4:5]",
                "s_waitcnt vmcnt(0)",
                "v_lshlrev_b32 v8, 16, v8",
            ],
            8 => &[
                "global_load_ushort v10, v6, s[4:5]",
                "v_add_u32 v9, v6, v0",
                "global_load_sbyte v8, v9, s[4:5] offset:2",
                "s_waitcnt vmcnt(0)",
                "v_cvt_f32_f16_e32 v10, v10",
                "v_cvt_f32_i32 v8, v8",
                "v_mul_f32 v8, v10, v8",
            ],
            39 => &[
                "global_load_ubyte v10, v6, s[4:5]",
                "v_add_u32 v9, v6, v4",
                "global_load_ubyte v8, v9, s[4:5] offset:1",
                "s_waitcnt vmcnt(0)",
                "v_lshrrev_b32 v8, v5, v8",
                "v_and_b32 v9, 7, v8",
                "v_lshlrev_b32 v9, 2, v9",
                "v_mov_b32 v11, 0xc8643210",
                "v_lshrrev_b32 v9, v9, v11",
                "v_and_b32 v9, 15, v9",
                "v_cvt_f32_u32 v9, v9",
                "v_mul_f32 v9, 0.5, v9",
                "v_and_b32 v8, 8, v8",
                "v_lshlrev_b32 v8, 28, v8",
                "v_or_b32 v8, v8, v9",
                "v_lshlrev_b32 v11, 23, v10",
                "v_cmp_eq_u32 vcc_lo, 0, v10",
                "v_mov_b32 v12, 0x00400000",
                "v_cndmask_b32 v11, v11, v12, vcc_lo",
                "v_cmp_eq_u32 vcc_lo, 255, v10",
                "v_mov_b32 v12, 0x7fc00000",
                "v_cndmask_b32 v11, v11, v12, vcc_lo",
                "v_mul_f32 v8, v8, v11",
            ],
            _ => unreachable!(),
        };
        for op in instructions {
            out.line(op);
        }
        out.line("v_fma_f32 v3, v8, v7, v3");
        out.line(&format!("v_add_u32 v6, {stride}, v6"));
        out.line("v_add_u32 v2, 128, v2");
        out.line("s_sub_u32 s10, s10, 1");
        out.line("s_cmp_lg_u32 s10, 0");
        out.line(&format!("s_cbranch_scc1 .Lloop{code}"));
        out.line("s_branch .Lreduce");
        out.label(&format!(".Lnext{code}"));
    }
    indexed(&mut out);
    out.label(".Lreduce");
    out.line("v_permlanex16_b32 v9, v3, s16, s17");
    out.line("v_add_f32 v3, v3, v9");
    for mask in [8, 4, 2, 1] {
        out.line(&format!(
            "v_add_f32_dpp v3, v3, v3 row_xmask:{mask} row_mask:0xf bank_mask:0xf"
        ));
    }
    out.line("s_mov_b32 exec_lo, 1");
    activation(&mut out);
    out.label(".Lstore");
    out.line("global_store_dword v1, v3, s[8:9]");
    out.line("s_wait_storecnt 0x0");
    out.label(".Ldone");
    out.line("s_endpgm");
    out.finish()
}

// The feed-forward activation of one row sum, in lane 0. The series serves
// tanh below 0.25 and the exponential the rest. A NaN stays a NaN.
fn activation(out: &mut Source) {
    ops(
        out,
        "s_cmp_eq_u32 s24, 0
s_cbranch_scc1 .Lstore
v_mov_b32 v4, 0
v_maximum_f32 v3, v3, v4
v_mul_f32 v5, 0x3d800000, v3
v_mul_f32 v8, 0xc038aa3b, v5
v_exp_f32 v8, v8
v_mul_f32 v6, v5, v5
v_mov_b32 v7, 0x3cb327a4
v_fma_f32 v7, v7, v6, 0xbd5d0dd1
v_sub_f32 v9, 1.0, v8
v_add_f32 v10, 1.0, v8
v_rcp_f32 v10, v10
v_fma_f32 v7, v7, v6, 0x3e088889
v_fma_f32 v7, v7, v6, 0xbeaaaaab
v_fma_f32 v7, v7, v6, 1.0
v_mul_f32 v7, v7, v5
v_mul_f32 v11, v9, v10
v_cmp_gt_f32 vcc_lo, 0x3e800000, v5
v_cndmask_b32 v3, v11, v7, vcc_lo
v_mul_f32 v3, 0x41800000, v3
v_mul_f32 v3, v3, v3",
    );
}

// Unpack one signed or unsigned parameter from two bit runs. Each run
// spans at most two bytes. Clamp the second byte to the last block byte
// even when the final field occupies only part of the last byte.
fn field(out: &mut Source, src: u32, dst: u32) {
    for half in [0, 16] {
        out.line(&format!("v_bfe_u32 v16, v{src}, {}, 8", half + 3));
        out.line("v_add_u32 v17, 1, v16");
        out.line("v_min_u32 v17, s19, v17");
        out.line("v_add_u32 v16, v14, v16");
        out.line("v_add_u32 v17, v14, v17");
        out.line("global_load_ubyte v18, v16, s[4:5]");
        out.line("global_load_ubyte v19, v17, s[4:5]");
        out.line(&format!("v_bfe_u32 v20, v{src}, {half}, 3"));
        out.line(&format!("v_bfe_u32 v21, v{src}, {}, 4", half + 11));
        out.line("s_waitcnt vmcnt(0)");
        out.line("v_lshlrev_b32 v19, 8, v19");
        out.line("v_or_b32 v18, v18, v19");
        out.line("v_bfe_u32 v18, v18, v20, v21");
        if half == 0 {
            out.line(&format!("v_mov_b32 v{dst}, v18"));
            out.line("v_mov_b32 v22, v21");
        } else {
            out.line("v_lshlrev_b32 v18, v22, v18");
            out.line(&format!("v_or_b32 v{dst}, v{dst}, v18"));
        }
    }
}

fn indexed(out: &mut Source) {
    for (code, stride) in [
        (12, 144),
        (13, 176),
        (14, 210),
        (16, 66),
        (17, 74),
        (18, 98),
        (19, 50),
        (21, 110),
        (22, 82),
        (23, 136),
    ] {
        out.line(&format!("s_cmp_eq_u32 s11, {code}"));
        out.line(&format!("s_cbranch_scc0 .Lskip{code}"));
        out.line(&format!("s_mov_b32 s18, {stride}"));
        out.line("s_branch .Lindexed");
        out.label(&format!(".Lskip{code}"));
    }
    out.line("s_branch .Ldone");
    out.label(".Lindexed");
    ops(
        out,
        "s_load_dwordx2 s[20:21], s[0:1], 0x20
s_sub_u32 s19, s18, 1
s_mul_i32 s14, s10, s18
s_mul_i32 s14, s14, s12
v_mov_b32 v14, s14
s_waitcnt lgkmcnt(0)",
    );
    out.label(".Lkblock");
    ops(
        out,
        "s_mov_b32 s15, 8
v_lshlrev_b32 v15, 4, v0
s_cmp_eq_u32 s11, 14
s_cbranch_scc1 .Lq6scale
global_load_ushort v11, v14, s[4:5]
global_load_ushort v12, v14, s[4:5] offset:2
s_branch .Lconvert",
    );
    out.label(".Lq6scale");
    out.line("global_load_ushort v11, v14, s[4:5] offset:208");
    out.label(".Lconvert");
    ops(
        out,
        "s_waitcnt vmcnt(0)
v_cvt_f32_f16_e32 v11, v11",
    );
    out.label(".Lsub");
    ops(
        out,
        "global_load_dwordx4 v[4:7], v15, s[20:21]
global_load_dword v13, v2, s[6:7]
s_waitcnt vmcnt(0)",
    );
    field(out, 4, 8);
    field(out, 5, 9);
    field(out, 6, 10);
    ops(
        out,
        "s_cmp_gt_u32 s11, 13
s_cbranch_scc1 .Lsigned
v_cvt_f32_f16_e32 v16, v12
v_mul_lo_u32 v8, v8, v9
v_cvt_f32_i32 v8, v8
v_cvt_f32_i32 v10, v10
v_mul_f32 v16, v16, v10
v_fma_f32 v8, v11, v8, -v16
s_branch .Lacc",
    );
    out.label(".Lsigned");
    ops(
        out,
        "s_cmp_lg_u32 s11, 14
s_cbranch_scc1 .Lbook
v_bfe_i32 v9, v9, 0, 8
v_add_u32 v8, -32, v8
s_branch .Lscaled",
    );
    out.label(".Lbook");
    ops(
        out,
        "s_cmp_lg_u32 s11, 23
s_cbranch_scc1 .Lgrid
v_add_u32 v8, 4224, v8
global_load_sbyte v8, v8, s[20:21]
v_add_u32 v9, -32, v9
s_waitcnt vmcnt(0)",
    );
    out.label(".Lscaled");
    ops(
        out,
        "v_cvt_f32_i32 v9, v9
v_cvt_f32_i32 v8, v8
v_mul_f32 v9, v11, v9
v_mul_f32 v8, v9, v8
s_branch .Lacc",
    );
    out.label(".Lgrid");
    ops(
        out,
        "s_cmp_eq_u32 s11, 18
s_cselect_b32 s22, 2, 3
s_cmp_eq_u32 s11, 21
s_cselect_b32 s22, 2, s22
v_lshlrev_b32 v8, s22, v8
v_and_b32 v16, 255, v7
v_add_u32 v8, v16, v8
v_add_u32 v8, 4224, v8
global_load_ubyte v8, v8, s[20:21]
v_add_u32 v9, v9, v9
v_add_u32 v9, 1, v9
v_cvt_f32_i32 v9, v9
v_mul_f32 v9, v11, v9
s_cmp_gt_u32 s11, 18
s_cbranch_scc1 .Lliteral
v_add_u32 v10, 4096, v10
global_load_ubyte v10, v10, s[20:21]
v_lshrrev_b32 v7, 8, v7
s_waitcnt vmcnt(0)
v_bfe_u32 v10, v10, v7, 1",
    );
    out.label(".Lliteral");
    ops(
        out,
        "s_waitcnt vmcnt(0)
v_lshlrev_b32 v10, 31, v10
s_cmp_lg_u32 s11, 19
s_cbranch_scc1 .Lsign
v_bfe_i32 v8, v8, 0, 8
v_cvt_f32_i32 v8, v8
v_or_b32 v10, 0x3e000000, v10
v_add_f32 v8, v8, v10
s_branch .Lapply",
    );
    out.label(".Lsign");
    ops(
        out,
        "s_cmp_eq_u32 s11, 18
s_mov_b32 s23, 0x3e000000
s_cselect_b32 s23, 0x3e800000, s23
s_cmp_eq_u32 s11, 21
s_cselect_b32 s23, 0x3f800000, s23
v_or_b32 v10, s23, v10
v_cvt_f32_i32 v8, v8
v_mul_f32 v8, v8, v10",
    );
    out.label(".Lapply");
    out.line("v_mul_f32 v8, v9, v8");
    out.label(".Lacc");
    ops(
        out,
        "v_fma_f32 v3, v8, v13, v3
v_add_u32 v2, 128, v2
v_add_u32 v15, 512, v15
s_sub_u32 s15, s15, 1
s_cmp_lg_u32 s15, 0
s_cbranch_scc1 .Lsub
v_add_u32 v14, s18, v14
s_sub_u32 s10, s10, 1
s_cmp_lg_u32 s10, 0
s_cbranch_scc1 .Lkblock",
    );
}

fn ops(out: &mut Source, body: &str) {
    for op in body.lines() {
        out.line(op);
    }
}
