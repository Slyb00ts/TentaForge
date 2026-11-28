// =============================================================================
// File: vopd_throughput_gfx1201_v1.s
// Description: gfx1201 dual-issue probe running sixteen independent fused multiply-add chains packed into eight VOPD instruction slots, establishing whether RDNA4 retires two float operations per issue slot in wave32.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj vopd_throughput_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_waitcnt lgkmcnt(0)
        v_and_b32 v41, 31, v0
        v_lshlrev_b32 v20, 3, v41
        global_load_dwordx2 v[8:9], v20, s[6:7]
        global_load_dwordx2 v[10:11], v20, s[8:9]
        v_mov_b32 v48, 0
        v_mov_b32 v49, 0
        v_mov_b32 v50, 0
        v_mov_b32 v51, 0
        v_mov_b32 v52, 0
        v_mov_b32 v53, 0
        v_mov_b32 v54, 0
        v_mov_b32 v55, 0
        v_mov_b32 v56, 0
        v_mov_b32 v57, 0
        v_mov_b32 v58, 0
        v_mov_b32 v59, 0
        v_mov_b32 v60, 0
        v_mov_b32 v61, 0
        v_mov_b32 v62, 0
        v_mov_b32 v63, 0
        s_waitcnt vmcnt(0)
        s_mov_b32 s12, 0
.Lloop:
        v_dual_fmac_f32 v48, v8, v10 :: v_dual_fmac_f32 v49, v9, v11
        v_dual_fmac_f32 v50, v8, v10 :: v_dual_fmac_f32 v51, v9, v11
        v_dual_fmac_f32 v52, v8, v10 :: v_dual_fmac_f32 v53, v9, v11
        v_dual_fmac_f32 v54, v8, v10 :: v_dual_fmac_f32 v55, v9, v11
        v_dual_fmac_f32 v56, v8, v10 :: v_dual_fmac_f32 v57, v9, v11
        v_dual_fmac_f32 v58, v8, v10 :: v_dual_fmac_f32 v59, v9, v11
        v_dual_fmac_f32 v60, v8, v10 :: v_dual_fmac_f32 v61, v9, v11
        v_dual_fmac_f32 v62, v8, v10 :: v_dual_fmac_f32 v63, v9, v11
        s_add_u32 s12, s12, 1
        s_cmp_lt_u32 s12, s10
        s_cbranch_scc1 .Lloop
        v_add_f32 v48, v48, v49
        global_store_dword v20, v48, s[4:5]
        s_waitcnt vmcnt(0)
        s_endpgm
