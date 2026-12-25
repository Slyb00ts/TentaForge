// =============================================================================
// File: q4_gemv_c2_gfx1201_v1.s
// Description: The accepted gfx1201 Q4_K GEMV over two activation columns. One pass over the weights answers two tokens: the nibbles a lane unpacks and the scale and minimum it decodes are used twice, and only the token and the accumulators are doubled. The two columns interleave their dot products and keep separate accumulators. Written beside q4_gemv_gfx1201_v13.s rather than into it, because that program carries the whole of this backend's continuation. Measured as **not worth dispatching**: see evidence/TF-P02-050.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj q4_gemv_c2_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        // This shape's own two strides: one activation row and one output row, both in bytes.
        s_load_dwordx2 s[26:27], s[0:1], 0x28
        s_waitcnt lgkmcnt(0)
        v_mov_b32 v40, ttmp9
        v_lshlrev_b32 v40, 3, v40
        v_lshrrev_b32 v1, 5, v0
        v_add_u32 v40, v40, v1
        v_and_b32 v46, 31, v0
        v_lshrrev_b32 v1, 3, v46
        v_and_b32 v2, 7, v46
        v_and_b32 v41, 3, v2
        v_lshlrev_b32 v41, 3, v41
        v_and_b32 v42, 1, v2
        v_lshlrev_b32 v42, 2, v42
        v_cmp_gt_u32_e64 s22, v2, 3
        v_mul_lo_u32 v3, s11, v40
        v_lshlrev_b32 v29, 7, v1
        v_lshlrev_b32 v30, 4, v1
        v_add_u32 v29, v29, v30
        v_add_u32 v3, v3, v29
        v_lshrrev_b32 v31, 1, v2
        v_lshlrev_b32 v31, 5, v31
        v_add_u32 v4, v3, v31
        v_add_u32 v4, 16, v4
        v_lshlrev_b32 v32, 5, v46
        v_lshlrev_b32 v33, 2, v46
        v_add_u32 v5, v32, v33
        v_mov_b32 v45, 0
        // The second column: one activation row on, and a total of its own.
        v_add_u32 v49, s26, v5
        v_mov_b32 v59, 0
        s_mov_b32 s12, 0
        s_mov_b32 s16, 576
        s_mov_b32 s17, 1152
        s_mov_b32 s23, 0x01010101
.Lblock:
        global_load_dwordx4 v[6:9], v3, s[6:7]
        global_load_dwordx4 v[12:15], v4, s[6:7]
        global_load_dwordx4 v[16:19], v4, s[6:7] offset:16
        global_load_dwordx4 v[20:23], v5, s[8:9]
        global_load_dwordx4 v[24:27], v5, s[8:9] offset:16
        global_load_dword v28, v5, s[8:9] offset:32
        global_load_dwordx4 v[50:53], v49, s[8:9]
        global_load_dwordx4 v[54:57], v49, s[8:9] offset:16
        global_load_dword v58, v49, s[8:9] offset:32
        v_add_u32 v3, s16, v3
        v_add_u32 v4, s16, v4
        v_add_u32 v5, s17, v5
        v_add_u32 v49, s17, v49
        s_waitcnt vmcnt(0)
        v_lshrrev_b32 v29, 16, v6
        v_cvt_f32_f16 v30, v6
        v_cvt_f32_f16 v29, v29
        v_lshrrev_b32 v31, v41, v7
        v_lshrrev_b32 v32, v41, v8
        v_lshrrev_b32 v33, v41, v9
        v_bfe_u32 v34, v31, 0, 6
        v_bfe_u32 v35, v32, 0, 6
        v_bfe_u32 v36, v33, 0, 4
        v_bfe_u32 v38, v33, 4, 4
        v_bfe_u32 v37, v31, 6, 2
        v_bfe_u32 v39, v32, 6, 2
        v_lshl_or_b32 v36, v37, 4, v36
        v_lshl_or_b32 v38, v39, 4, v38
        v_cndmask_b32_e64 v34, v34, v36, s22
        v_cndmask_b32_e64 v35, v35, v38, s22
        v_cvt_f32_ubyte0 v34, v34
        v_cvt_f32_ubyte0 v35, v35
        v_mul_f32 v34, v30, v34
        v_mul_f32 v35, v29, v35
        v_lshrrev_b32 v12, v42, v12
        v_and_b32 v12, 0x0f0f0f0f, v12
        v_lshrrev_b32 v13, v42, v13
        v_and_b32 v13, 0x0f0f0f0f, v13
        v_lshrrev_b32 v14, v42, v14
        v_and_b32 v14, 0x0f0f0f0f, v14
        v_lshrrev_b32 v15, v42, v15
        v_and_b32 v15, 0x0f0f0f0f, v15
        v_lshrrev_b32 v16, v42, v16
        v_and_b32 v16, 0x0f0f0f0f, v16
        v_lshrrev_b32 v17, v42, v17
        v_and_b32 v17, 0x0f0f0f0f, v17
        v_lshrrev_b32 v18, v42, v18
        v_and_b32 v18, 0x0f0f0f0f, v18
        v_lshrrev_b32 v19, v42, v19
        v_and_b32 v19, 0x0f0f0f0f, v19
        // **The same weight, spent twice, with the two chains interleaved.** `v12`..`v19`
        // hold the unpacked nibbles and `v34`, `v35` the scale and the minimum; neither is
        // read from memory a second time.
        v_dot4_i32_iu8 v43, v12, v21, 0 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v60, v12, v51, 0 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v44, v13, v22, 0 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v61, v13, v52, 0 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v43, v14, v23, v43 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v60, v14, v53, v60 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v44, v15, v24, v44 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v61, v15, v54, v61 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v43, v16, v25, v43 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v60, v16, v55, v60 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v44, v17, v26, v44 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v61, v17, v56, v61 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v43, v18, v27, v43 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v60, v18, v57, v60 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v44, v19, v28, v44 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v61, v19, v58, v61 neg_lo:[1,1,0]
        // Each column's sum of quants, which its minimum term needs.
        v_dot4_i32_iu8 v47, s23, v21, 0 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v62, s23, v51, 0 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v48, s23, v22, 0 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v63, s23, v52, 0 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v47, s23, v23, v47 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v62, s23, v53, v62 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v48, s23, v24, v48 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v63, s23, v54, v63 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v47, s23, v25, v47 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v62, s23, v55, v62 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v48, s23, v26, v48 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v63, s23, v56, v63 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v47, s23, v27, v47 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v62, s23, v57, v62 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v48, s23, v28, v48 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v63, s23, v58, v63 neg_lo:[1,1,0]
        v_add_u32 v43, v43, v44
        v_add_u32 v47, v47, v48
        v_cvt_f32_i32 v43, v43
        v_cvt_f32_i32 v47, v47
        v_mul_f32 v43, v43, v34
        v_fma_f32 v43, -v35, v47, v43
        v_fma_f32 v45, v43, v20, v45
        v_add_u32 v60, v60, v61
        v_add_u32 v62, v62, v63
        v_cvt_f32_i32 v60, v60
        v_cvt_f32_i32 v62, v62
        v_mul_f32 v60, v60, v34
        v_fma_f32 v60, -v35, v62, v60
        v_fma_f32 v59, v60, v50, v59
        s_add_u32 s12, s12, 4
        s_cmp_lt_u32 s12, s10
        s_cbranch_scc1 .Lblock
        v_add_f32 v45, v45, v45 row_shr:1 bound_ctrl:0
        v_add_f32 v45, v45, v45 row_shr:2 bound_ctrl:0
        v_add_f32 v45, v45, v45 row_shr:4 bound_ctrl:0
        v_add_f32 v45, v45, v45 row_shr:8 bound_ctrl:0
        v_add_f32 v59, v59, v59 row_shr:1 bound_ctrl:0
        v_add_f32 v59, v59, v59 row_shr:2 bound_ctrl:0
        v_add_f32 v59, v59, v59 row_shr:4 bound_ctrl:0
        v_add_f32 v59, v59, v59 row_shr:8 bound_ctrl:0
        v_readlane_b32 s14, v45, 15
        v_mov_b32 v47, s14
        v_add_f32 v45, v45, v47
        v_readlane_b32 s14, v59, 15
        s_wait_alu 0xf1ff
        v_mov_b32 v47, s14
        v_add_f32 v59, v59, v47
        v_cmp_eq_u32_e32 vcc_lo, 31, v46
        s_and_saveexec_b32 s15, vcc_lo
        v_lshlrev_b32 v24, 2, v40
        s_waitcnt vmcnt(0)
        global_store_dword v24, v45, s[4:5]
        v_add_u32 v25, s27, v24
        global_store_dword v25, v59, s[4:5]
        s_waitcnt vmcnt(0)
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s15
        s_endpgm
