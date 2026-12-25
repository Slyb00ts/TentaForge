// =============================================================================
// File: dspine_finish_gfx1201_v1.s
// Description: Project-owned gfx1201 DSpine bridge write: one row a workgroup of 256 threads, u = fma(rms, delta, u) in place over the row, a draft block's first row left as it is; f32 in and out.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj dspine_finish_gfx1201_v1.s
// =============================================================================

        .text
        // s[4:5] residual, s[6:7] delta, s[8:9] norms, s10 width, s11 block mask
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_wait_kmcnt 0x0
        s_mov_b32 s12, ttmp9
        // a block's first row takes no message, so the write leaves it alone
        s_and_b32 s13, s12, s11
        s_cmp_eq_u32 s13, 0
        s_cbranch_scc1 .Ldone
        s_lshl_b32 s14, s12, 2
        s_load_dword s15, s[8:9], s14
        s_wait_kmcnt 0x0
        s_mul_i32 s16, s12, s10
        s_lshl_b32 s16, s16, 2
        v_lshlrev_b32 v1, 4, v0
        v_add_u32 v1, s16, v1
        s_mov_b32 s17, 0
.Lpass:
        s_wait_alu 0xfffe
        s_lshl_b32 s18, s17, 2
        s_wait_alu 0xfffe
        v_add_u32 v2, s18, v1
        global_load_dwordx4 v[4:7], v2, s[4:5]
        global_load_dwordx4 v[8:11], v2, s[6:7]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_fmac_f32 v4, s15, v8
        v_fmac_f32 v5, s15, v9
        v_fmac_f32 v6, s15, v10
        v_fmac_f32 v7, s15, v11
        global_store_dwordx4 v2, v[4:7], s[4:5]
        s_add_u32 s17, s17, 1024
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s17, s10
        s_cbranch_scc1 .Lpass
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Ldone:
        s_endpgm
