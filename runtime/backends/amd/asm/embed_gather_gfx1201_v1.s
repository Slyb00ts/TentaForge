// =============================================================================
// File: embed_gather_gfx1201_v1.s
// Description: Project-owned gfx1201 embedding lookup: one workgroup per token expands that token's Q4_K row of the embedding table straight into the hidden state, so a prefill chunk needs no host work between its stages. The hidden width is the superblock count the host passes, not a width compiled in.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj embed_gather_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dword s12, s[0:1], 0x20
        s_load_dword s13, s[0:1], 0x24
        s_waitcnt lgkmcnt(0)
        v_mov_b32 v1, ttmp9
        v_lshlrev_b32 v2, 2, v1
        global_load_dword v3, v2, s[8:9]
        // the hidden width comes from the superblock count the host passes, so one program serves
        // any model rather than the one it was first written for
        s_lshl_b32 s15, s12, 8
        v_mul_lo_u32 v4, s15, v1
        v_add_u32 v4, v0, v4
        v_lshlrev_b32 v4, 2, v4
        // this thread's sub-block, its place inside it, and the packed byte that carries it
        v_lshrrev_b32 v6, 5, v0
        v_and_b32 v7, 31, v0
        v_lshrrev_b32 v8, 1, v6
        v_lshlrev_b32 v8, 5, v8
        v_add_u32 v8, v7, v8
        v_add_u32 v8, 16, v8
        v_and_b32 v18, 3, v6
        v_lshlrev_b32 v19, 3, v18
        v_add_u32 v23, 6, v19
        v_add_u32 v25, 4, v19
        s_waitcnt vmcnt(0)
        v_mul_lo_u32 v5, s13, v3
        s_mov_b32 s14, 0
.Lsuperblock:
        global_load_dwordx4 v[10:13], v5, s[6:7]
        v_add_u32 v14, v8, v5
        global_load_ubyte v15, v14, s[6:7]
        s_waitcnt vmcnt(0)
        v_cvt_f32_f16 v16, v10
        v_lshrrev_b32 v17, 16, v10
        v_cvt_f32_f16 v17, v17
        // the first four sub-blocks carry both six-bit fields whole; the last four take four bits
        // from one byte and the top two of another
        v_bfe_u32 v20, v11, v19, 6
        v_bfe_u32 v21, v12, v19, 6
        v_bfe_u32 v22, v13, v19, 4
        v_bfe_u32 v24, v11, v23, 2
        v_lshl_or_b32 v22, v24, 4, v22
        v_bfe_u32 v26, v13, v25, 4
        v_bfe_u32 v27, v12, v23, 2
        v_lshl_or_b32 v26, v27, 4, v26
        v_cmp_le_u32_e32 vcc_lo, 4, v6
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v20, v20, v22, vcc_lo
        v_cndmask_b32_e32 v21, v21, v26, vcc_lo
        v_cvt_f32_u32 v20, v20
        v_cvt_f32_u32 v21, v21
        v_mul_f32 v20, v16, v20
        v_mul_f32 v21, v17, v21
        v_and_b32 v28, 1, v6
        v_lshrrev_b32 v29, 4, v15
        v_and_b32 v30, 15, v15
        v_cmp_eq_u32_e32 vcc_lo, 0, v28
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v15, v29, v30, vcc_lo
        v_cvt_f32_u32 v15, v15
        v_fma_f32 v15, v20, v15, -v21
        global_store_dword v4, v15, s[4:5]
        v_add_u32 v5, 144, v5
        v_add_u32 v4, 0x400, v4
        s_wait_alu 0xfffe
        s_add_u32 s14, s14, 1
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s14, s12
        s_cbranch_scc1 .Lsuperblock
        s_waitcnt vmcnt(0)
        s_endpgm
