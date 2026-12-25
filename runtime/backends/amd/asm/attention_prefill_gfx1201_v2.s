// =============================================================================
// File: attention_prefill_gfx1201_v2.s
// Description: Project-owned gfx1201 batched causal grouped-query attention covering 8 query tokens of one head per workgroup. Every token of the group reads the same key and value history, so one pass over that history serves all of them; the eight waves split the positions and merge their partial softmax state through local memory.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj attention_prefill_gfx1201_v2.s
// =============================================================================

        .text
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dword s14, s[0:1], 0x30
        s_load_dword s18, s[0:1], 0x34
        s_waitcnt lgkmcnt(0)
        v_mov_b32 v3, ttmp9
        v_and_b32 v1, 31, v0
        v_lshrrev_b32 v2, 5, v0
        v_readfirstlane_b32 s20, v2
        v_and_b32 v114, 31, v3
        v_lshrrev_b32 v115, 5, v3
        v_readfirstlane_b32 s26, v115
        s_mul_i32 s26, s26, 8
        s_add_u32 s27, s14, s26
        s_add_u32 s14, s27, 8
        v_lshlrev_b32 v4, 2, v1
        v_lshlrev_b32 v112, 7, v114
        v_add_u32 v112, v4, v112
        v_mov_b32 v5, s26
        v_lshlrev_b32 v5, 12, v5
        v_add_u32 v112, v5, v112
        v_lshlrev_b32 v112, 2, v112
        global_load_dwordx4 v[8:11], v112, s[6:7] offset:0
        global_load_dwordx4 v[12:15], v112, s[6:7] offset:16384
        global_load_dwordx4 v[16:19], v112, s[6:7] offset:32768
        global_load_dwordx4 v[20:23], v112, s[6:7] offset:49152
        global_load_dwordx4 v[24:27], v112, s[6:7] offset:65536
        global_load_dwordx4 v[28:31], v112, s[6:7] offset:81920
        global_load_dwordx4 v[32:35], v112, s[6:7] offset:98304
        global_load_dwordx4 v[36:39], v112, s[6:7] offset:114688
        v_lshrrev_b32 v113, 2, v114
        v_lshlrev_b32 v113, 7, v113
        v_mov_b32 v5, s18
        v_add_u32 v113, v5, v113
        v_lshlrev_b32 v5, 10, v2
        v_add_u32 v113, v5, v113
        v_add_u32 v113, v4, v113
        v_lshlrev_b32 v113, 1, v113
        s_mov_b32 s21, 0x4000
        v_mov_b32 v72, 0xf149f2ca
        v_mov_b32 v80, 0
        v_mov_b32 v40, 0
        v_mov_b32 v41, 0
        v_mov_b32 v42, 0
        v_mov_b32 v43, 0
        v_mov_b32 v73, 0xf149f2ca
        v_mov_b32 v81, 0
        v_mov_b32 v44, 0
        v_mov_b32 v45, 0
        v_mov_b32 v46, 0
        v_mov_b32 v47, 0
        v_mov_b32 v74, 0xf149f2ca
        v_mov_b32 v82, 0
        v_mov_b32 v48, 0
        v_mov_b32 v49, 0
        v_mov_b32 v50, 0
        v_mov_b32 v51, 0
        v_mov_b32 v75, 0xf149f2ca
        v_mov_b32 v83, 0
        v_mov_b32 v52, 0
        v_mov_b32 v53, 0
        v_mov_b32 v54, 0
        v_mov_b32 v55, 0
        v_mov_b32 v76, 0xf149f2ca
        v_mov_b32 v84, 0
        v_mov_b32 v56, 0
        v_mov_b32 v57, 0
        v_mov_b32 v58, 0
        v_mov_b32 v59, 0
        v_mov_b32 v77, 0xf149f2ca
        v_mov_b32 v85, 0
        v_mov_b32 v60, 0
        v_mov_b32 v61, 0
        v_mov_b32 v62, 0
        v_mov_b32 v63, 0
        v_mov_b32 v78, 0xf149f2ca
        v_mov_b32 v86, 0
        v_mov_b32 v64, 0
        v_mov_b32 v65, 0
        v_mov_b32 v66, 0
        v_mov_b32 v67, 0
        v_mov_b32 v79, 0xf149f2ca
        v_mov_b32 v87, 0
        v_mov_b32 v68, 0
        v_mov_b32 v69, 0
        v_mov_b32 v70, 0
        v_mov_b32 v71, 0
        s_mov_b32 s22, s20
        s_waitcnt vmcnt(0)
        s_cmp_ge_u32 s22, s14
        s_cbranch_scc1 .Lmerge
        global_load_dwordx2 v[96:97], v113, s[8:9]
        global_load_dwordx2 v[98:99], v113, s[10:11]
.Lposition:
        s_waitcnt vmcnt(0)
        v_cvt_f32_f16 v88, v96
        v_lshrrev_b32 v100, 16, v96
        v_cvt_f32_f16 v89, v100
        v_cvt_f32_f16 v90, v97
        v_lshrrev_b32 v100, 16, v97
        v_cvt_f32_f16 v91, v100
        v_cvt_f32_f16 v92, v98
        v_lshrrev_b32 v100, 16, v98
        v_cvt_f32_f16 v93, v100
        v_cvt_f32_f16 v94, v99
        v_lshrrev_b32 v100, 16, v99
        v_cvt_f32_f16 v95, v100
        v_add_u32 v113, s21, v113
        global_load_dwordx2 v[96:97], v113, s[8:9]
        global_load_dwordx2 v[98:99], v113, s[10:11]
        v_mul_f32 v100, v8, v88
        v_fma_f32 v100, v9, v89, v100
        v_fma_f32 v100, v10, v90, v100
        v_fma_f32 v100, v11, v91, v100
        s_nop 1
        v_add_f32 v100, v100, v100 row_shr:1 bound_ctrl:0
        v_add_f32 v100, v100, v100 row_shr:2 bound_ctrl:0
        v_add_f32 v100, v100, v100 row_shr:4 bound_ctrl:0
        v_add_f32 v100, v100, v100 row_shr:8 bound_ctrl:0
        v_readlane_b32 s23, v100, 15
        s_wait_alu 0xf1ff
        v_mov_b32 v101, s23
        v_add_f32 v100, v100, v101
        v_readlane_b32 s23, v100, 31
        s_wait_alu 0xf1ff
        v_mov_b32 v100, s23
        v_mul_f32 v100, 0x3db504f3, v100
        s_add_u32 s24, s27, 0
        s_wait_alu 0xfffe
        s_cmp_le_u32 s22, s24
        s_cselect_b32 s25, -1, 0
        v_max_f32 v102, v72, v100
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v102, v72, v102, s25
        v_sub_f32 v103, v72, v102
        v_mul_f32 v103, 0x3fb8aa3b, v103
        v_exp_f32 v103, v103
        v_sub_f32 v104, v100, v102
        v_mul_f32 v104, 0x3fb8aa3b, v104
        v_exp_f32 v104, v104
        v_mov_b32 v101, 0
        v_cndmask_b32_e64 v104, v101, v104, s25
        v_mov_b32 v72, v102
        v_mul_f32 v80, v80, v103
        v_add_f32 v80, v80, v104
        v_mul_f32 v40, v40, v103
        v_fma_f32 v40, v104, v92, v40
        v_mul_f32 v41, v41, v103
        v_fma_f32 v41, v104, v93, v41
        v_mul_f32 v42, v42, v103
        v_fma_f32 v42, v104, v94, v42
        v_mul_f32 v43, v43, v103
        v_fma_f32 v43, v104, v95, v43
        v_mul_f32 v100, v12, v88
        v_fma_f32 v100, v13, v89, v100
        v_fma_f32 v100, v14, v90, v100
        v_fma_f32 v100, v15, v91, v100
        s_nop 1
        v_add_f32 v100, v100, v100 row_shr:1 bound_ctrl:0
        v_add_f32 v100, v100, v100 row_shr:2 bound_ctrl:0
        v_add_f32 v100, v100, v100 row_shr:4 bound_ctrl:0
        v_add_f32 v100, v100, v100 row_shr:8 bound_ctrl:0
        v_readlane_b32 s23, v100, 15
        s_wait_alu 0xf1ff
        v_mov_b32 v101, s23
        v_add_f32 v100, v100, v101
        v_readlane_b32 s23, v100, 31
        s_wait_alu 0xf1ff
        v_mov_b32 v100, s23
        v_mul_f32 v100, 0x3db504f3, v100
        s_add_u32 s24, s27, 1
        s_wait_alu 0xfffe
        s_cmp_le_u32 s22, s24
        s_cselect_b32 s25, -1, 0
        v_max_f32 v102, v73, v100
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v102, v73, v102, s25
        v_sub_f32 v103, v73, v102
        v_mul_f32 v103, 0x3fb8aa3b, v103
        v_exp_f32 v103, v103
        v_sub_f32 v104, v100, v102
        v_mul_f32 v104, 0x3fb8aa3b, v104
        v_exp_f32 v104, v104
        v_mov_b32 v101, 0
        v_cndmask_b32_e64 v104, v101, v104, s25
        v_mov_b32 v73, v102
        v_mul_f32 v81, v81, v103
        v_add_f32 v81, v81, v104
        v_mul_f32 v44, v44, v103
        v_fma_f32 v44, v104, v92, v44
        v_mul_f32 v45, v45, v103
        v_fma_f32 v45, v104, v93, v45
        v_mul_f32 v46, v46, v103
        v_fma_f32 v46, v104, v94, v46
        v_mul_f32 v47, v47, v103
        v_fma_f32 v47, v104, v95, v47
        v_mul_f32 v100, v16, v88
        v_fma_f32 v100, v17, v89, v100
        v_fma_f32 v100, v18, v90, v100
        v_fma_f32 v100, v19, v91, v100
        s_nop 1
        v_add_f32 v100, v100, v100 row_shr:1 bound_ctrl:0
        v_add_f32 v100, v100, v100 row_shr:2 bound_ctrl:0
        v_add_f32 v100, v100, v100 row_shr:4 bound_ctrl:0
        v_add_f32 v100, v100, v100 row_shr:8 bound_ctrl:0
        v_readlane_b32 s23, v100, 15
        s_wait_alu 0xf1ff
        v_mov_b32 v101, s23
        v_add_f32 v100, v100, v101
        v_readlane_b32 s23, v100, 31
        s_wait_alu 0xf1ff
        v_mov_b32 v100, s23
        v_mul_f32 v100, 0x3db504f3, v100
        s_add_u32 s24, s27, 2
        s_wait_alu 0xfffe
        s_cmp_le_u32 s22, s24
        s_cselect_b32 s25, -1, 0
        v_max_f32 v102, v74, v100
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v102, v74, v102, s25
        v_sub_f32 v103, v74, v102
        v_mul_f32 v103, 0x3fb8aa3b, v103
        v_exp_f32 v103, v103
        v_sub_f32 v104, v100, v102
        v_mul_f32 v104, 0x3fb8aa3b, v104
        v_exp_f32 v104, v104
        v_mov_b32 v101, 0
        v_cndmask_b32_e64 v104, v101, v104, s25
        v_mov_b32 v74, v102
        v_mul_f32 v82, v82, v103
        v_add_f32 v82, v82, v104
        v_mul_f32 v48, v48, v103
        v_fma_f32 v48, v104, v92, v48
        v_mul_f32 v49, v49, v103
        v_fma_f32 v49, v104, v93, v49
        v_mul_f32 v50, v50, v103
        v_fma_f32 v50, v104, v94, v50
        v_mul_f32 v51, v51, v103
        v_fma_f32 v51, v104, v95, v51
        v_mul_f32 v100, v20, v88
        v_fma_f32 v100, v21, v89, v100
        v_fma_f32 v100, v22, v90, v100
        v_fma_f32 v100, v23, v91, v100
        s_nop 1
        v_add_f32 v100, v100, v100 row_shr:1 bound_ctrl:0
        v_add_f32 v100, v100, v100 row_shr:2 bound_ctrl:0
        v_add_f32 v100, v100, v100 row_shr:4 bound_ctrl:0
        v_add_f32 v100, v100, v100 row_shr:8 bound_ctrl:0
        v_readlane_b32 s23, v100, 15
        s_wait_alu 0xf1ff
        v_mov_b32 v101, s23
        v_add_f32 v100, v100, v101
        v_readlane_b32 s23, v100, 31
        s_wait_alu 0xf1ff
        v_mov_b32 v100, s23
        v_mul_f32 v100, 0x3db504f3, v100
        s_add_u32 s24, s27, 3
        s_wait_alu 0xfffe
        s_cmp_le_u32 s22, s24
        s_cselect_b32 s25, -1, 0
        v_max_f32 v102, v75, v100
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v102, v75, v102, s25
        v_sub_f32 v103, v75, v102
        v_mul_f32 v103, 0x3fb8aa3b, v103
        v_exp_f32 v103, v103
        v_sub_f32 v104, v100, v102
        v_mul_f32 v104, 0x3fb8aa3b, v104
        v_exp_f32 v104, v104
        v_mov_b32 v101, 0
        v_cndmask_b32_e64 v104, v101, v104, s25
        v_mov_b32 v75, v102
        v_mul_f32 v83, v83, v103
        v_add_f32 v83, v83, v104
        v_mul_f32 v52, v52, v103
        v_fma_f32 v52, v104, v92, v52
        v_mul_f32 v53, v53, v103
        v_fma_f32 v53, v104, v93, v53
        v_mul_f32 v54, v54, v103
        v_fma_f32 v54, v104, v94, v54
        v_mul_f32 v55, v55, v103
        v_fma_f32 v55, v104, v95, v55
        v_mul_f32 v100, v24, v88
        v_fma_f32 v100, v25, v89, v100
        v_fma_f32 v100, v26, v90, v100
        v_fma_f32 v100, v27, v91, v100
        s_nop 1
        v_add_f32 v100, v100, v100 row_shr:1 bound_ctrl:0
        v_add_f32 v100, v100, v100 row_shr:2 bound_ctrl:0
        v_add_f32 v100, v100, v100 row_shr:4 bound_ctrl:0
        v_add_f32 v100, v100, v100 row_shr:8 bound_ctrl:0
        v_readlane_b32 s23, v100, 15
        s_wait_alu 0xf1ff
        v_mov_b32 v101, s23
        v_add_f32 v100, v100, v101
        v_readlane_b32 s23, v100, 31
        s_wait_alu 0xf1ff
        v_mov_b32 v100, s23
        v_mul_f32 v100, 0x3db504f3, v100
        s_add_u32 s24, s27, 4
        s_wait_alu 0xfffe
        s_cmp_le_u32 s22, s24
        s_cselect_b32 s25, -1, 0
        v_max_f32 v102, v76, v100
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v102, v76, v102, s25
        v_sub_f32 v103, v76, v102
        v_mul_f32 v103, 0x3fb8aa3b, v103
        v_exp_f32 v103, v103
        v_sub_f32 v104, v100, v102
        v_mul_f32 v104, 0x3fb8aa3b, v104
        v_exp_f32 v104, v104
        v_mov_b32 v101, 0
        v_cndmask_b32_e64 v104, v101, v104, s25
        v_mov_b32 v76, v102
        v_mul_f32 v84, v84, v103
        v_add_f32 v84, v84, v104
        v_mul_f32 v56, v56, v103
        v_fma_f32 v56, v104, v92, v56
        v_mul_f32 v57, v57, v103
        v_fma_f32 v57, v104, v93, v57
        v_mul_f32 v58, v58, v103
        v_fma_f32 v58, v104, v94, v58
        v_mul_f32 v59, v59, v103
        v_fma_f32 v59, v104, v95, v59
        v_mul_f32 v100, v28, v88
        v_fma_f32 v100, v29, v89, v100
        v_fma_f32 v100, v30, v90, v100
        v_fma_f32 v100, v31, v91, v100
        s_nop 1
        v_add_f32 v100, v100, v100 row_shr:1 bound_ctrl:0
        v_add_f32 v100, v100, v100 row_shr:2 bound_ctrl:0
        v_add_f32 v100, v100, v100 row_shr:4 bound_ctrl:0
        v_add_f32 v100, v100, v100 row_shr:8 bound_ctrl:0
        v_readlane_b32 s23, v100, 15
        s_wait_alu 0xf1ff
        v_mov_b32 v101, s23
        v_add_f32 v100, v100, v101
        v_readlane_b32 s23, v100, 31
        s_wait_alu 0xf1ff
        v_mov_b32 v100, s23
        v_mul_f32 v100, 0x3db504f3, v100
        s_add_u32 s24, s27, 5
        s_wait_alu 0xfffe
        s_cmp_le_u32 s22, s24
        s_cselect_b32 s25, -1, 0
        v_max_f32 v102, v77, v100
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v102, v77, v102, s25
        v_sub_f32 v103, v77, v102
        v_mul_f32 v103, 0x3fb8aa3b, v103
        v_exp_f32 v103, v103
        v_sub_f32 v104, v100, v102
        v_mul_f32 v104, 0x3fb8aa3b, v104
        v_exp_f32 v104, v104
        v_mov_b32 v101, 0
        v_cndmask_b32_e64 v104, v101, v104, s25
        v_mov_b32 v77, v102
        v_mul_f32 v85, v85, v103
        v_add_f32 v85, v85, v104
        v_mul_f32 v60, v60, v103
        v_fma_f32 v60, v104, v92, v60
        v_mul_f32 v61, v61, v103
        v_fma_f32 v61, v104, v93, v61
        v_mul_f32 v62, v62, v103
        v_fma_f32 v62, v104, v94, v62
        v_mul_f32 v63, v63, v103
        v_fma_f32 v63, v104, v95, v63
        v_mul_f32 v100, v32, v88
        v_fma_f32 v100, v33, v89, v100
        v_fma_f32 v100, v34, v90, v100
        v_fma_f32 v100, v35, v91, v100
        s_nop 1
        v_add_f32 v100, v100, v100 row_shr:1 bound_ctrl:0
        v_add_f32 v100, v100, v100 row_shr:2 bound_ctrl:0
        v_add_f32 v100, v100, v100 row_shr:4 bound_ctrl:0
        v_add_f32 v100, v100, v100 row_shr:8 bound_ctrl:0
        v_readlane_b32 s23, v100, 15
        s_wait_alu 0xf1ff
        v_mov_b32 v101, s23
        v_add_f32 v100, v100, v101
        v_readlane_b32 s23, v100, 31
        s_wait_alu 0xf1ff
        v_mov_b32 v100, s23
        v_mul_f32 v100, 0x3db504f3, v100
        s_add_u32 s24, s27, 6
        s_wait_alu 0xfffe
        s_cmp_le_u32 s22, s24
        s_cselect_b32 s25, -1, 0
        v_max_f32 v102, v78, v100
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v102, v78, v102, s25
        v_sub_f32 v103, v78, v102
        v_mul_f32 v103, 0x3fb8aa3b, v103
        v_exp_f32 v103, v103
        v_sub_f32 v104, v100, v102
        v_mul_f32 v104, 0x3fb8aa3b, v104
        v_exp_f32 v104, v104
        v_mov_b32 v101, 0
        v_cndmask_b32_e64 v104, v101, v104, s25
        v_mov_b32 v78, v102
        v_mul_f32 v86, v86, v103
        v_add_f32 v86, v86, v104
        v_mul_f32 v64, v64, v103
        v_fma_f32 v64, v104, v92, v64
        v_mul_f32 v65, v65, v103
        v_fma_f32 v65, v104, v93, v65
        v_mul_f32 v66, v66, v103
        v_fma_f32 v66, v104, v94, v66
        v_mul_f32 v67, v67, v103
        v_fma_f32 v67, v104, v95, v67
        v_mul_f32 v100, v36, v88
        v_fma_f32 v100, v37, v89, v100
        v_fma_f32 v100, v38, v90, v100
        v_fma_f32 v100, v39, v91, v100
        s_nop 1
        v_add_f32 v100, v100, v100 row_shr:1 bound_ctrl:0
        v_add_f32 v100, v100, v100 row_shr:2 bound_ctrl:0
        v_add_f32 v100, v100, v100 row_shr:4 bound_ctrl:0
        v_add_f32 v100, v100, v100 row_shr:8 bound_ctrl:0
        v_readlane_b32 s23, v100, 15
        s_wait_alu 0xf1ff
        v_mov_b32 v101, s23
        v_add_f32 v100, v100, v101
        v_readlane_b32 s23, v100, 31
        s_wait_alu 0xf1ff
        v_mov_b32 v100, s23
        v_mul_f32 v100, 0x3db504f3, v100
        s_add_u32 s24, s27, 7
        s_wait_alu 0xfffe
        s_cmp_le_u32 s22, s24
        s_cselect_b32 s25, -1, 0
        v_max_f32 v102, v79, v100
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v102, v79, v102, s25
        v_sub_f32 v103, v79, v102
        v_mul_f32 v103, 0x3fb8aa3b, v103
        v_exp_f32 v103, v103
        v_sub_f32 v104, v100, v102
        v_mul_f32 v104, 0x3fb8aa3b, v104
        v_exp_f32 v104, v104
        v_mov_b32 v101, 0
        v_cndmask_b32_e64 v104, v101, v104, s25
        v_mov_b32 v79, v102
        v_mul_f32 v87, v87, v103
        v_add_f32 v87, v87, v104
        v_mul_f32 v68, v68, v103
        v_fma_f32 v68, v104, v92, v68
        v_mul_f32 v69, v69, v103
        v_fma_f32 v69, v104, v93, v69
        v_mul_f32 v70, v70, v103
        v_fma_f32 v70, v104, v94, v70
        v_mul_f32 v71, v71, v103
        v_fma_f32 v71, v104, v95, v71
        s_add_u32 s22, s22, 8
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s22, s14
        s_cbranch_scc1 .Lposition
.Lmerge:
        v_mul_u32_u24 v116, 4096, v2
        v_lshlrev_b32 v100, 4, v1
        v_add_u32 v116, v100, v116
        ds_store_b128 v116, v[40:43] offset:0
        ds_store_b128 v116, v[44:47] offset:512
        ds_store_b128 v116, v[48:51] offset:1024
        ds_store_b128 v116, v[52:55] offset:1536
        ds_store_b128 v116, v[56:59] offset:2048
        ds_store_b128 v116, v[60:63] offset:2560
        ds_store_b128 v116, v[64:67] offset:3072
        ds_store_b128 v116, v[68:71] offset:3584
        v_mul_u32_u24 v100, 64, v2
        v_add_u32 v100, 32768, v100
        v_cmp_eq_u32_e32 vcc_lo, 0, v1
        s_and_saveexec_b32 s24, vcc_lo
        ds_store_b32 v100, v72 offset:0
        ds_store_b32 v100, v80 offset:4
        ds_store_b32 v100, v73 offset:8
        ds_store_b32 v100, v81 offset:12
        ds_store_b32 v100, v74 offset:16
        ds_store_b32 v100, v82 offset:20
        ds_store_b32 v100, v75 offset:24
        ds_store_b32 v100, v83 offset:28
        ds_store_b32 v100, v76 offset:32
        ds_store_b32 v100, v84 offset:36
        ds_store_b32 v100, v77 offset:40
        ds_store_b32 v100, v85 offset:44
        ds_store_b32 v100, v78 offset:48
        ds_store_b32 v100, v86 offset:52
        ds_store_b32 v100, v79 offset:56
        ds_store_b32 v100, v87 offset:60
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s24
        s_waitcnt lgkmcnt(0)
        s_barrier_signal -1
        s_barrier_wait -1
        s_cmp_lg_u32 s20, 0
        s_cbranch_scc1 .Lend
        v_lshlrev_b32 v111, 4, v1
        v_mov_b32 v100, 0
        ds_load_b32 v8, v100 offset:32768
        ds_load_b32 v9, v100 offset:32832
        ds_load_b32 v10, v100 offset:32896
        ds_load_b32 v11, v100 offset:32960
        ds_load_b32 v12, v100 offset:33024
        ds_load_b32 v13, v100 offset:33088
        ds_load_b32 v14, v100 offset:33152
        ds_load_b32 v15, v100 offset:33216
        ds_load_b32 v16, v100 offset:32772
        ds_load_b32 v17, v100 offset:32836
        ds_load_b32 v18, v100 offset:32900
        ds_load_b32 v19, v100 offset:32964
        ds_load_b32 v20, v100 offset:33028
        ds_load_b32 v21, v100 offset:33092
        ds_load_b32 v22, v100 offset:33156
        ds_load_b32 v23, v100 offset:33220
        ds_load_b128 v[40:43], v111 offset:0
        ds_load_b128 v[44:47], v111 offset:4096
        ds_load_b128 v[48:51], v111 offset:8192
        ds_load_b128 v[52:55], v111 offset:12288
        ds_load_b128 v[56:59], v111 offset:16384
        ds_load_b128 v[60:63], v111 offset:20480
        ds_load_b128 v[64:67], v111 offset:24576
        ds_load_b128 v[68:71], v111 offset:28672
        s_waitcnt lgkmcnt(0)
        v_max_f32 v101, v8, v9
        v_max_f32 v101, v101, v10
        v_max_f32 v101, v101, v11
        v_max_f32 v101, v101, v12
        v_max_f32 v101, v101, v13
        v_max_f32 v101, v101, v14
        v_max_f32 v101, v101, v15
        v_sub_f32 v8, v8, v101
        v_sub_f32 v9, v9, v101
        v_sub_f32 v10, v10, v101
        v_sub_f32 v11, v11, v101
        v_sub_f32 v12, v12, v101
        v_sub_f32 v13, v13, v101
        v_sub_f32 v14, v14, v101
        v_sub_f32 v15, v15, v101
        v_mul_f32 v8, 0x3fb8aa3b, v8
        v_mul_f32 v9, 0x3fb8aa3b, v9
        v_mul_f32 v10, 0x3fb8aa3b, v10
        v_mul_f32 v11, 0x3fb8aa3b, v11
        v_mul_f32 v12, 0x3fb8aa3b, v12
        v_mul_f32 v13, 0x3fb8aa3b, v13
        v_mul_f32 v14, 0x3fb8aa3b, v14
        v_mul_f32 v15, 0x3fb8aa3b, v15
        v_exp_f32 v8, v8
        v_exp_f32 v9, v9
        v_exp_f32 v10, v10
        v_exp_f32 v11, v11
        v_exp_f32 v12, v12
        v_exp_f32 v13, v13
        v_exp_f32 v14, v14
        v_exp_f32 v15, v15
        v_mul_f32 v102, v16, v8
        v_fma_f32 v102, v17, v9, v102
        v_fma_f32 v102, v18, v10, v102
        v_fma_f32 v102, v19, v11, v102
        v_fma_f32 v102, v20, v12, v102
        v_fma_f32 v102, v21, v13, v102
        v_fma_f32 v102, v22, v14, v102
        v_fma_f32 v102, v23, v15, v102
        v_rcp_f32 v102, v102
        v_mul_f32 v103, v40, v8
        v_mul_f32 v104, v41, v8
        v_mul_f32 v105, v42, v8
        v_mul_f32 v106, v43, v8
        v_fma_f32 v103, v44, v9, v103
        v_fma_f32 v104, v45, v9, v104
        v_fma_f32 v105, v46, v9, v105
        v_fma_f32 v106, v47, v9, v106
        v_fma_f32 v103, v48, v10, v103
        v_fma_f32 v104, v49, v10, v104
        v_fma_f32 v105, v50, v10, v105
        v_fma_f32 v106, v51, v10, v106
        v_fma_f32 v103, v52, v11, v103
        v_fma_f32 v104, v53, v11, v104
        v_fma_f32 v105, v54, v11, v105
        v_fma_f32 v106, v55, v11, v106
        v_fma_f32 v103, v56, v12, v103
        v_fma_f32 v104, v57, v12, v104
        v_fma_f32 v105, v58, v12, v105
        v_fma_f32 v106, v59, v12, v106
        v_fma_f32 v103, v60, v13, v103
        v_fma_f32 v104, v61, v13, v104
        v_fma_f32 v105, v62, v13, v105
        v_fma_f32 v106, v63, v13, v106
        v_fma_f32 v103, v64, v14, v103
        v_fma_f32 v104, v65, v14, v104
        v_fma_f32 v105, v66, v14, v105
        v_fma_f32 v106, v67, v14, v106
        v_fma_f32 v103, v68, v15, v103
        v_fma_f32 v104, v69, v15, v104
        v_fma_f32 v105, v70, v15, v105
        v_fma_f32 v106, v71, v15, v106
        v_mul_f32 v103, v103, v102
        v_mul_f32 v104, v104, v102
        v_mul_f32 v105, v105, v102
        v_mul_f32 v106, v106, v102
        global_store_dwordx4 v112, v[103:106], s[4:5] offset:0
        ds_load_b32 v8, v100 offset:32776
        ds_load_b32 v9, v100 offset:32840
        ds_load_b32 v10, v100 offset:32904
        ds_load_b32 v11, v100 offset:32968
        ds_load_b32 v12, v100 offset:33032
        ds_load_b32 v13, v100 offset:33096
        ds_load_b32 v14, v100 offset:33160
        ds_load_b32 v15, v100 offset:33224
        ds_load_b32 v16, v100 offset:32780
        ds_load_b32 v17, v100 offset:32844
        ds_load_b32 v18, v100 offset:32908
        ds_load_b32 v19, v100 offset:32972
        ds_load_b32 v20, v100 offset:33036
        ds_load_b32 v21, v100 offset:33100
        ds_load_b32 v22, v100 offset:33164
        ds_load_b32 v23, v100 offset:33228
        ds_load_b128 v[40:43], v111 offset:512
        ds_load_b128 v[44:47], v111 offset:4608
        ds_load_b128 v[48:51], v111 offset:8704
        ds_load_b128 v[52:55], v111 offset:12800
        ds_load_b128 v[56:59], v111 offset:16896
        ds_load_b128 v[60:63], v111 offset:20992
        ds_load_b128 v[64:67], v111 offset:25088
        ds_load_b128 v[68:71], v111 offset:29184
        s_waitcnt lgkmcnt(0)
        v_max_f32 v101, v8, v9
        v_max_f32 v101, v101, v10
        v_max_f32 v101, v101, v11
        v_max_f32 v101, v101, v12
        v_max_f32 v101, v101, v13
        v_max_f32 v101, v101, v14
        v_max_f32 v101, v101, v15
        v_sub_f32 v8, v8, v101
        v_sub_f32 v9, v9, v101
        v_sub_f32 v10, v10, v101
        v_sub_f32 v11, v11, v101
        v_sub_f32 v12, v12, v101
        v_sub_f32 v13, v13, v101
        v_sub_f32 v14, v14, v101
        v_sub_f32 v15, v15, v101
        v_mul_f32 v8, 0x3fb8aa3b, v8
        v_mul_f32 v9, 0x3fb8aa3b, v9
        v_mul_f32 v10, 0x3fb8aa3b, v10
        v_mul_f32 v11, 0x3fb8aa3b, v11
        v_mul_f32 v12, 0x3fb8aa3b, v12
        v_mul_f32 v13, 0x3fb8aa3b, v13
        v_mul_f32 v14, 0x3fb8aa3b, v14
        v_mul_f32 v15, 0x3fb8aa3b, v15
        v_exp_f32 v8, v8
        v_exp_f32 v9, v9
        v_exp_f32 v10, v10
        v_exp_f32 v11, v11
        v_exp_f32 v12, v12
        v_exp_f32 v13, v13
        v_exp_f32 v14, v14
        v_exp_f32 v15, v15
        v_mul_f32 v102, v16, v8
        v_fma_f32 v102, v17, v9, v102
        v_fma_f32 v102, v18, v10, v102
        v_fma_f32 v102, v19, v11, v102
        v_fma_f32 v102, v20, v12, v102
        v_fma_f32 v102, v21, v13, v102
        v_fma_f32 v102, v22, v14, v102
        v_fma_f32 v102, v23, v15, v102
        v_rcp_f32 v102, v102
        v_mul_f32 v103, v40, v8
        v_mul_f32 v104, v41, v8
        v_mul_f32 v105, v42, v8
        v_mul_f32 v106, v43, v8
        v_fma_f32 v103, v44, v9, v103
        v_fma_f32 v104, v45, v9, v104
        v_fma_f32 v105, v46, v9, v105
        v_fma_f32 v106, v47, v9, v106
        v_fma_f32 v103, v48, v10, v103
        v_fma_f32 v104, v49, v10, v104
        v_fma_f32 v105, v50, v10, v105
        v_fma_f32 v106, v51, v10, v106
        v_fma_f32 v103, v52, v11, v103
        v_fma_f32 v104, v53, v11, v104
        v_fma_f32 v105, v54, v11, v105
        v_fma_f32 v106, v55, v11, v106
        v_fma_f32 v103, v56, v12, v103
        v_fma_f32 v104, v57, v12, v104
        v_fma_f32 v105, v58, v12, v105
        v_fma_f32 v106, v59, v12, v106
        v_fma_f32 v103, v60, v13, v103
        v_fma_f32 v104, v61, v13, v104
        v_fma_f32 v105, v62, v13, v105
        v_fma_f32 v106, v63, v13, v106
        v_fma_f32 v103, v64, v14, v103
        v_fma_f32 v104, v65, v14, v104
        v_fma_f32 v105, v66, v14, v105
        v_fma_f32 v106, v67, v14, v106
        v_fma_f32 v103, v68, v15, v103
        v_fma_f32 v104, v69, v15, v104
        v_fma_f32 v105, v70, v15, v105
        v_fma_f32 v106, v71, v15, v106
        v_mul_f32 v103, v103, v102
        v_mul_f32 v104, v104, v102
        v_mul_f32 v105, v105, v102
        v_mul_f32 v106, v106, v102
        global_store_dwordx4 v112, v[103:106], s[4:5] offset:16384
        ds_load_b32 v8, v100 offset:32784
        ds_load_b32 v9, v100 offset:32848
        ds_load_b32 v10, v100 offset:32912
        ds_load_b32 v11, v100 offset:32976
        ds_load_b32 v12, v100 offset:33040
        ds_load_b32 v13, v100 offset:33104
        ds_load_b32 v14, v100 offset:33168
        ds_load_b32 v15, v100 offset:33232
        ds_load_b32 v16, v100 offset:32788
        ds_load_b32 v17, v100 offset:32852
        ds_load_b32 v18, v100 offset:32916
        ds_load_b32 v19, v100 offset:32980
        ds_load_b32 v20, v100 offset:33044
        ds_load_b32 v21, v100 offset:33108
        ds_load_b32 v22, v100 offset:33172
        ds_load_b32 v23, v100 offset:33236
        ds_load_b128 v[40:43], v111 offset:1024
        ds_load_b128 v[44:47], v111 offset:5120
        ds_load_b128 v[48:51], v111 offset:9216
        ds_load_b128 v[52:55], v111 offset:13312
        ds_load_b128 v[56:59], v111 offset:17408
        ds_load_b128 v[60:63], v111 offset:21504
        ds_load_b128 v[64:67], v111 offset:25600
        ds_load_b128 v[68:71], v111 offset:29696
        s_waitcnt lgkmcnt(0)
        v_max_f32 v101, v8, v9
        v_max_f32 v101, v101, v10
        v_max_f32 v101, v101, v11
        v_max_f32 v101, v101, v12
        v_max_f32 v101, v101, v13
        v_max_f32 v101, v101, v14
        v_max_f32 v101, v101, v15
        v_sub_f32 v8, v8, v101
        v_sub_f32 v9, v9, v101
        v_sub_f32 v10, v10, v101
        v_sub_f32 v11, v11, v101
        v_sub_f32 v12, v12, v101
        v_sub_f32 v13, v13, v101
        v_sub_f32 v14, v14, v101
        v_sub_f32 v15, v15, v101
        v_mul_f32 v8, 0x3fb8aa3b, v8
        v_mul_f32 v9, 0x3fb8aa3b, v9
        v_mul_f32 v10, 0x3fb8aa3b, v10
        v_mul_f32 v11, 0x3fb8aa3b, v11
        v_mul_f32 v12, 0x3fb8aa3b, v12
        v_mul_f32 v13, 0x3fb8aa3b, v13
        v_mul_f32 v14, 0x3fb8aa3b, v14
        v_mul_f32 v15, 0x3fb8aa3b, v15
        v_exp_f32 v8, v8
        v_exp_f32 v9, v9
        v_exp_f32 v10, v10
        v_exp_f32 v11, v11
        v_exp_f32 v12, v12
        v_exp_f32 v13, v13
        v_exp_f32 v14, v14
        v_exp_f32 v15, v15
        v_mul_f32 v102, v16, v8
        v_fma_f32 v102, v17, v9, v102
        v_fma_f32 v102, v18, v10, v102
        v_fma_f32 v102, v19, v11, v102
        v_fma_f32 v102, v20, v12, v102
        v_fma_f32 v102, v21, v13, v102
        v_fma_f32 v102, v22, v14, v102
        v_fma_f32 v102, v23, v15, v102
        v_rcp_f32 v102, v102
        v_mul_f32 v103, v40, v8
        v_mul_f32 v104, v41, v8
        v_mul_f32 v105, v42, v8
        v_mul_f32 v106, v43, v8
        v_fma_f32 v103, v44, v9, v103
        v_fma_f32 v104, v45, v9, v104
        v_fma_f32 v105, v46, v9, v105
        v_fma_f32 v106, v47, v9, v106
        v_fma_f32 v103, v48, v10, v103
        v_fma_f32 v104, v49, v10, v104
        v_fma_f32 v105, v50, v10, v105
        v_fma_f32 v106, v51, v10, v106
        v_fma_f32 v103, v52, v11, v103
        v_fma_f32 v104, v53, v11, v104
        v_fma_f32 v105, v54, v11, v105
        v_fma_f32 v106, v55, v11, v106
        v_fma_f32 v103, v56, v12, v103
        v_fma_f32 v104, v57, v12, v104
        v_fma_f32 v105, v58, v12, v105
        v_fma_f32 v106, v59, v12, v106
        v_fma_f32 v103, v60, v13, v103
        v_fma_f32 v104, v61, v13, v104
        v_fma_f32 v105, v62, v13, v105
        v_fma_f32 v106, v63, v13, v106
        v_fma_f32 v103, v64, v14, v103
        v_fma_f32 v104, v65, v14, v104
        v_fma_f32 v105, v66, v14, v105
        v_fma_f32 v106, v67, v14, v106
        v_fma_f32 v103, v68, v15, v103
        v_fma_f32 v104, v69, v15, v104
        v_fma_f32 v105, v70, v15, v105
        v_fma_f32 v106, v71, v15, v106
        v_mul_f32 v103, v103, v102
        v_mul_f32 v104, v104, v102
        v_mul_f32 v105, v105, v102
        v_mul_f32 v106, v106, v102
        global_store_dwordx4 v112, v[103:106], s[4:5] offset:32768
        ds_load_b32 v8, v100 offset:32792
        ds_load_b32 v9, v100 offset:32856
        ds_load_b32 v10, v100 offset:32920
        ds_load_b32 v11, v100 offset:32984
        ds_load_b32 v12, v100 offset:33048
        ds_load_b32 v13, v100 offset:33112
        ds_load_b32 v14, v100 offset:33176
        ds_load_b32 v15, v100 offset:33240
        ds_load_b32 v16, v100 offset:32796
        ds_load_b32 v17, v100 offset:32860
        ds_load_b32 v18, v100 offset:32924
        ds_load_b32 v19, v100 offset:32988
        ds_load_b32 v20, v100 offset:33052
        ds_load_b32 v21, v100 offset:33116
        ds_load_b32 v22, v100 offset:33180
        ds_load_b32 v23, v100 offset:33244
        ds_load_b128 v[40:43], v111 offset:1536
        ds_load_b128 v[44:47], v111 offset:5632
        ds_load_b128 v[48:51], v111 offset:9728
        ds_load_b128 v[52:55], v111 offset:13824
        ds_load_b128 v[56:59], v111 offset:17920
        ds_load_b128 v[60:63], v111 offset:22016
        ds_load_b128 v[64:67], v111 offset:26112
        ds_load_b128 v[68:71], v111 offset:30208
        s_waitcnt lgkmcnt(0)
        v_max_f32 v101, v8, v9
        v_max_f32 v101, v101, v10
        v_max_f32 v101, v101, v11
        v_max_f32 v101, v101, v12
        v_max_f32 v101, v101, v13
        v_max_f32 v101, v101, v14
        v_max_f32 v101, v101, v15
        v_sub_f32 v8, v8, v101
        v_sub_f32 v9, v9, v101
        v_sub_f32 v10, v10, v101
        v_sub_f32 v11, v11, v101
        v_sub_f32 v12, v12, v101
        v_sub_f32 v13, v13, v101
        v_sub_f32 v14, v14, v101
        v_sub_f32 v15, v15, v101
        v_mul_f32 v8, 0x3fb8aa3b, v8
        v_mul_f32 v9, 0x3fb8aa3b, v9
        v_mul_f32 v10, 0x3fb8aa3b, v10
        v_mul_f32 v11, 0x3fb8aa3b, v11
        v_mul_f32 v12, 0x3fb8aa3b, v12
        v_mul_f32 v13, 0x3fb8aa3b, v13
        v_mul_f32 v14, 0x3fb8aa3b, v14
        v_mul_f32 v15, 0x3fb8aa3b, v15
        v_exp_f32 v8, v8
        v_exp_f32 v9, v9
        v_exp_f32 v10, v10
        v_exp_f32 v11, v11
        v_exp_f32 v12, v12
        v_exp_f32 v13, v13
        v_exp_f32 v14, v14
        v_exp_f32 v15, v15
        v_mul_f32 v102, v16, v8
        v_fma_f32 v102, v17, v9, v102
        v_fma_f32 v102, v18, v10, v102
        v_fma_f32 v102, v19, v11, v102
        v_fma_f32 v102, v20, v12, v102
        v_fma_f32 v102, v21, v13, v102
        v_fma_f32 v102, v22, v14, v102
        v_fma_f32 v102, v23, v15, v102
        v_rcp_f32 v102, v102
        v_mul_f32 v103, v40, v8
        v_mul_f32 v104, v41, v8
        v_mul_f32 v105, v42, v8
        v_mul_f32 v106, v43, v8
        v_fma_f32 v103, v44, v9, v103
        v_fma_f32 v104, v45, v9, v104
        v_fma_f32 v105, v46, v9, v105
        v_fma_f32 v106, v47, v9, v106
        v_fma_f32 v103, v48, v10, v103
        v_fma_f32 v104, v49, v10, v104
        v_fma_f32 v105, v50, v10, v105
        v_fma_f32 v106, v51, v10, v106
        v_fma_f32 v103, v52, v11, v103
        v_fma_f32 v104, v53, v11, v104
        v_fma_f32 v105, v54, v11, v105
        v_fma_f32 v106, v55, v11, v106
        v_fma_f32 v103, v56, v12, v103
        v_fma_f32 v104, v57, v12, v104
        v_fma_f32 v105, v58, v12, v105
        v_fma_f32 v106, v59, v12, v106
        v_fma_f32 v103, v60, v13, v103
        v_fma_f32 v104, v61, v13, v104
        v_fma_f32 v105, v62, v13, v105
        v_fma_f32 v106, v63, v13, v106
        v_fma_f32 v103, v64, v14, v103
        v_fma_f32 v104, v65, v14, v104
        v_fma_f32 v105, v66, v14, v105
        v_fma_f32 v106, v67, v14, v106
        v_fma_f32 v103, v68, v15, v103
        v_fma_f32 v104, v69, v15, v104
        v_fma_f32 v105, v70, v15, v105
        v_fma_f32 v106, v71, v15, v106
        v_mul_f32 v103, v103, v102
        v_mul_f32 v104, v104, v102
        v_mul_f32 v105, v105, v102
        v_mul_f32 v106, v106, v102
        global_store_dwordx4 v112, v[103:106], s[4:5] offset:49152
        ds_load_b32 v8, v100 offset:32800
        ds_load_b32 v9, v100 offset:32864
        ds_load_b32 v10, v100 offset:32928
        ds_load_b32 v11, v100 offset:32992
        ds_load_b32 v12, v100 offset:33056
        ds_load_b32 v13, v100 offset:33120
        ds_load_b32 v14, v100 offset:33184
        ds_load_b32 v15, v100 offset:33248
        ds_load_b32 v16, v100 offset:32804
        ds_load_b32 v17, v100 offset:32868
        ds_load_b32 v18, v100 offset:32932
        ds_load_b32 v19, v100 offset:32996
        ds_load_b32 v20, v100 offset:33060
        ds_load_b32 v21, v100 offset:33124
        ds_load_b32 v22, v100 offset:33188
        ds_load_b32 v23, v100 offset:33252
        ds_load_b128 v[40:43], v111 offset:2048
        ds_load_b128 v[44:47], v111 offset:6144
        ds_load_b128 v[48:51], v111 offset:10240
        ds_load_b128 v[52:55], v111 offset:14336
        ds_load_b128 v[56:59], v111 offset:18432
        ds_load_b128 v[60:63], v111 offset:22528
        ds_load_b128 v[64:67], v111 offset:26624
        ds_load_b128 v[68:71], v111 offset:30720
        s_waitcnt lgkmcnt(0)
        v_max_f32 v101, v8, v9
        v_max_f32 v101, v101, v10
        v_max_f32 v101, v101, v11
        v_max_f32 v101, v101, v12
        v_max_f32 v101, v101, v13
        v_max_f32 v101, v101, v14
        v_max_f32 v101, v101, v15
        v_sub_f32 v8, v8, v101
        v_sub_f32 v9, v9, v101
        v_sub_f32 v10, v10, v101
        v_sub_f32 v11, v11, v101
        v_sub_f32 v12, v12, v101
        v_sub_f32 v13, v13, v101
        v_sub_f32 v14, v14, v101
        v_sub_f32 v15, v15, v101
        v_mul_f32 v8, 0x3fb8aa3b, v8
        v_mul_f32 v9, 0x3fb8aa3b, v9
        v_mul_f32 v10, 0x3fb8aa3b, v10
        v_mul_f32 v11, 0x3fb8aa3b, v11
        v_mul_f32 v12, 0x3fb8aa3b, v12
        v_mul_f32 v13, 0x3fb8aa3b, v13
        v_mul_f32 v14, 0x3fb8aa3b, v14
        v_mul_f32 v15, 0x3fb8aa3b, v15
        v_exp_f32 v8, v8
        v_exp_f32 v9, v9
        v_exp_f32 v10, v10
        v_exp_f32 v11, v11
        v_exp_f32 v12, v12
        v_exp_f32 v13, v13
        v_exp_f32 v14, v14
        v_exp_f32 v15, v15
        v_mul_f32 v102, v16, v8
        v_fma_f32 v102, v17, v9, v102
        v_fma_f32 v102, v18, v10, v102
        v_fma_f32 v102, v19, v11, v102
        v_fma_f32 v102, v20, v12, v102
        v_fma_f32 v102, v21, v13, v102
        v_fma_f32 v102, v22, v14, v102
        v_fma_f32 v102, v23, v15, v102
        v_rcp_f32 v102, v102
        v_mul_f32 v103, v40, v8
        v_mul_f32 v104, v41, v8
        v_mul_f32 v105, v42, v8
        v_mul_f32 v106, v43, v8
        v_fma_f32 v103, v44, v9, v103
        v_fma_f32 v104, v45, v9, v104
        v_fma_f32 v105, v46, v9, v105
        v_fma_f32 v106, v47, v9, v106
        v_fma_f32 v103, v48, v10, v103
        v_fma_f32 v104, v49, v10, v104
        v_fma_f32 v105, v50, v10, v105
        v_fma_f32 v106, v51, v10, v106
        v_fma_f32 v103, v52, v11, v103
        v_fma_f32 v104, v53, v11, v104
        v_fma_f32 v105, v54, v11, v105
        v_fma_f32 v106, v55, v11, v106
        v_fma_f32 v103, v56, v12, v103
        v_fma_f32 v104, v57, v12, v104
        v_fma_f32 v105, v58, v12, v105
        v_fma_f32 v106, v59, v12, v106
        v_fma_f32 v103, v60, v13, v103
        v_fma_f32 v104, v61, v13, v104
        v_fma_f32 v105, v62, v13, v105
        v_fma_f32 v106, v63, v13, v106
        v_fma_f32 v103, v64, v14, v103
        v_fma_f32 v104, v65, v14, v104
        v_fma_f32 v105, v66, v14, v105
        v_fma_f32 v106, v67, v14, v106
        v_fma_f32 v103, v68, v15, v103
        v_fma_f32 v104, v69, v15, v104
        v_fma_f32 v105, v70, v15, v105
        v_fma_f32 v106, v71, v15, v106
        v_mul_f32 v103, v103, v102
        v_mul_f32 v104, v104, v102
        v_mul_f32 v105, v105, v102
        v_mul_f32 v106, v106, v102
        global_store_dwordx4 v112, v[103:106], s[4:5] offset:65536
        ds_load_b32 v8, v100 offset:32808
        ds_load_b32 v9, v100 offset:32872
        ds_load_b32 v10, v100 offset:32936
        ds_load_b32 v11, v100 offset:33000
        ds_load_b32 v12, v100 offset:33064
        ds_load_b32 v13, v100 offset:33128
        ds_load_b32 v14, v100 offset:33192
        ds_load_b32 v15, v100 offset:33256
        ds_load_b32 v16, v100 offset:32812
        ds_load_b32 v17, v100 offset:32876
        ds_load_b32 v18, v100 offset:32940
        ds_load_b32 v19, v100 offset:33004
        ds_load_b32 v20, v100 offset:33068
        ds_load_b32 v21, v100 offset:33132
        ds_load_b32 v22, v100 offset:33196
        ds_load_b32 v23, v100 offset:33260
        ds_load_b128 v[40:43], v111 offset:2560
        ds_load_b128 v[44:47], v111 offset:6656
        ds_load_b128 v[48:51], v111 offset:10752
        ds_load_b128 v[52:55], v111 offset:14848
        ds_load_b128 v[56:59], v111 offset:18944
        ds_load_b128 v[60:63], v111 offset:23040
        ds_load_b128 v[64:67], v111 offset:27136
        ds_load_b128 v[68:71], v111 offset:31232
        s_waitcnt lgkmcnt(0)
        v_max_f32 v101, v8, v9
        v_max_f32 v101, v101, v10
        v_max_f32 v101, v101, v11
        v_max_f32 v101, v101, v12
        v_max_f32 v101, v101, v13
        v_max_f32 v101, v101, v14
        v_max_f32 v101, v101, v15
        v_sub_f32 v8, v8, v101
        v_sub_f32 v9, v9, v101
        v_sub_f32 v10, v10, v101
        v_sub_f32 v11, v11, v101
        v_sub_f32 v12, v12, v101
        v_sub_f32 v13, v13, v101
        v_sub_f32 v14, v14, v101
        v_sub_f32 v15, v15, v101
        v_mul_f32 v8, 0x3fb8aa3b, v8
        v_mul_f32 v9, 0x3fb8aa3b, v9
        v_mul_f32 v10, 0x3fb8aa3b, v10
        v_mul_f32 v11, 0x3fb8aa3b, v11
        v_mul_f32 v12, 0x3fb8aa3b, v12
        v_mul_f32 v13, 0x3fb8aa3b, v13
        v_mul_f32 v14, 0x3fb8aa3b, v14
        v_mul_f32 v15, 0x3fb8aa3b, v15
        v_exp_f32 v8, v8
        v_exp_f32 v9, v9
        v_exp_f32 v10, v10
        v_exp_f32 v11, v11
        v_exp_f32 v12, v12
        v_exp_f32 v13, v13
        v_exp_f32 v14, v14
        v_exp_f32 v15, v15
        v_mul_f32 v102, v16, v8
        v_fma_f32 v102, v17, v9, v102
        v_fma_f32 v102, v18, v10, v102
        v_fma_f32 v102, v19, v11, v102
        v_fma_f32 v102, v20, v12, v102
        v_fma_f32 v102, v21, v13, v102
        v_fma_f32 v102, v22, v14, v102
        v_fma_f32 v102, v23, v15, v102
        v_rcp_f32 v102, v102
        v_mul_f32 v103, v40, v8
        v_mul_f32 v104, v41, v8
        v_mul_f32 v105, v42, v8
        v_mul_f32 v106, v43, v8
        v_fma_f32 v103, v44, v9, v103
        v_fma_f32 v104, v45, v9, v104
        v_fma_f32 v105, v46, v9, v105
        v_fma_f32 v106, v47, v9, v106
        v_fma_f32 v103, v48, v10, v103
        v_fma_f32 v104, v49, v10, v104
        v_fma_f32 v105, v50, v10, v105
        v_fma_f32 v106, v51, v10, v106
        v_fma_f32 v103, v52, v11, v103
        v_fma_f32 v104, v53, v11, v104
        v_fma_f32 v105, v54, v11, v105
        v_fma_f32 v106, v55, v11, v106
        v_fma_f32 v103, v56, v12, v103
        v_fma_f32 v104, v57, v12, v104
        v_fma_f32 v105, v58, v12, v105
        v_fma_f32 v106, v59, v12, v106
        v_fma_f32 v103, v60, v13, v103
        v_fma_f32 v104, v61, v13, v104
        v_fma_f32 v105, v62, v13, v105
        v_fma_f32 v106, v63, v13, v106
        v_fma_f32 v103, v64, v14, v103
        v_fma_f32 v104, v65, v14, v104
        v_fma_f32 v105, v66, v14, v105
        v_fma_f32 v106, v67, v14, v106
        v_fma_f32 v103, v68, v15, v103
        v_fma_f32 v104, v69, v15, v104
        v_fma_f32 v105, v70, v15, v105
        v_fma_f32 v106, v71, v15, v106
        v_mul_f32 v103, v103, v102
        v_mul_f32 v104, v104, v102
        v_mul_f32 v105, v105, v102
        v_mul_f32 v106, v106, v102
        global_store_dwordx4 v112, v[103:106], s[4:5] offset:81920
        ds_load_b32 v8, v100 offset:32816
        ds_load_b32 v9, v100 offset:32880
        ds_load_b32 v10, v100 offset:32944
        ds_load_b32 v11, v100 offset:33008
        ds_load_b32 v12, v100 offset:33072
        ds_load_b32 v13, v100 offset:33136
        ds_load_b32 v14, v100 offset:33200
        ds_load_b32 v15, v100 offset:33264
        ds_load_b32 v16, v100 offset:32820
        ds_load_b32 v17, v100 offset:32884
        ds_load_b32 v18, v100 offset:32948
        ds_load_b32 v19, v100 offset:33012
        ds_load_b32 v20, v100 offset:33076
        ds_load_b32 v21, v100 offset:33140
        ds_load_b32 v22, v100 offset:33204
        ds_load_b32 v23, v100 offset:33268
        ds_load_b128 v[40:43], v111 offset:3072
        ds_load_b128 v[44:47], v111 offset:7168
        ds_load_b128 v[48:51], v111 offset:11264
        ds_load_b128 v[52:55], v111 offset:15360
        ds_load_b128 v[56:59], v111 offset:19456
        ds_load_b128 v[60:63], v111 offset:23552
        ds_load_b128 v[64:67], v111 offset:27648
        ds_load_b128 v[68:71], v111 offset:31744
        s_waitcnt lgkmcnt(0)
        v_max_f32 v101, v8, v9
        v_max_f32 v101, v101, v10
        v_max_f32 v101, v101, v11
        v_max_f32 v101, v101, v12
        v_max_f32 v101, v101, v13
        v_max_f32 v101, v101, v14
        v_max_f32 v101, v101, v15
        v_sub_f32 v8, v8, v101
        v_sub_f32 v9, v9, v101
        v_sub_f32 v10, v10, v101
        v_sub_f32 v11, v11, v101
        v_sub_f32 v12, v12, v101
        v_sub_f32 v13, v13, v101
        v_sub_f32 v14, v14, v101
        v_sub_f32 v15, v15, v101
        v_mul_f32 v8, 0x3fb8aa3b, v8
        v_mul_f32 v9, 0x3fb8aa3b, v9
        v_mul_f32 v10, 0x3fb8aa3b, v10
        v_mul_f32 v11, 0x3fb8aa3b, v11
        v_mul_f32 v12, 0x3fb8aa3b, v12
        v_mul_f32 v13, 0x3fb8aa3b, v13
        v_mul_f32 v14, 0x3fb8aa3b, v14
        v_mul_f32 v15, 0x3fb8aa3b, v15
        v_exp_f32 v8, v8
        v_exp_f32 v9, v9
        v_exp_f32 v10, v10
        v_exp_f32 v11, v11
        v_exp_f32 v12, v12
        v_exp_f32 v13, v13
        v_exp_f32 v14, v14
        v_exp_f32 v15, v15
        v_mul_f32 v102, v16, v8
        v_fma_f32 v102, v17, v9, v102
        v_fma_f32 v102, v18, v10, v102
        v_fma_f32 v102, v19, v11, v102
        v_fma_f32 v102, v20, v12, v102
        v_fma_f32 v102, v21, v13, v102
        v_fma_f32 v102, v22, v14, v102
        v_fma_f32 v102, v23, v15, v102
        v_rcp_f32 v102, v102
        v_mul_f32 v103, v40, v8
        v_mul_f32 v104, v41, v8
        v_mul_f32 v105, v42, v8
        v_mul_f32 v106, v43, v8
        v_fma_f32 v103, v44, v9, v103
        v_fma_f32 v104, v45, v9, v104
        v_fma_f32 v105, v46, v9, v105
        v_fma_f32 v106, v47, v9, v106
        v_fma_f32 v103, v48, v10, v103
        v_fma_f32 v104, v49, v10, v104
        v_fma_f32 v105, v50, v10, v105
        v_fma_f32 v106, v51, v10, v106
        v_fma_f32 v103, v52, v11, v103
        v_fma_f32 v104, v53, v11, v104
        v_fma_f32 v105, v54, v11, v105
        v_fma_f32 v106, v55, v11, v106
        v_fma_f32 v103, v56, v12, v103
        v_fma_f32 v104, v57, v12, v104
        v_fma_f32 v105, v58, v12, v105
        v_fma_f32 v106, v59, v12, v106
        v_fma_f32 v103, v60, v13, v103
        v_fma_f32 v104, v61, v13, v104
        v_fma_f32 v105, v62, v13, v105
        v_fma_f32 v106, v63, v13, v106
        v_fma_f32 v103, v64, v14, v103
        v_fma_f32 v104, v65, v14, v104
        v_fma_f32 v105, v66, v14, v105
        v_fma_f32 v106, v67, v14, v106
        v_fma_f32 v103, v68, v15, v103
        v_fma_f32 v104, v69, v15, v104
        v_fma_f32 v105, v70, v15, v105
        v_fma_f32 v106, v71, v15, v106
        v_mul_f32 v103, v103, v102
        v_mul_f32 v104, v104, v102
        v_mul_f32 v105, v105, v102
        v_mul_f32 v106, v106, v102
        global_store_dwordx4 v112, v[103:106], s[4:5] offset:98304
        ds_load_b32 v8, v100 offset:32824
        ds_load_b32 v9, v100 offset:32888
        ds_load_b32 v10, v100 offset:32952
        ds_load_b32 v11, v100 offset:33016
        ds_load_b32 v12, v100 offset:33080
        ds_load_b32 v13, v100 offset:33144
        ds_load_b32 v14, v100 offset:33208
        ds_load_b32 v15, v100 offset:33272
        ds_load_b32 v16, v100 offset:32828
        ds_load_b32 v17, v100 offset:32892
        ds_load_b32 v18, v100 offset:32956
        ds_load_b32 v19, v100 offset:33020
        ds_load_b32 v20, v100 offset:33084
        ds_load_b32 v21, v100 offset:33148
        ds_load_b32 v22, v100 offset:33212
        ds_load_b32 v23, v100 offset:33276
        ds_load_b128 v[40:43], v111 offset:3584
        ds_load_b128 v[44:47], v111 offset:7680
        ds_load_b128 v[48:51], v111 offset:11776
        ds_load_b128 v[52:55], v111 offset:15872
        ds_load_b128 v[56:59], v111 offset:19968
        ds_load_b128 v[60:63], v111 offset:24064
        ds_load_b128 v[64:67], v111 offset:28160
        ds_load_b128 v[68:71], v111 offset:32256
        s_waitcnt lgkmcnt(0)
        v_max_f32 v101, v8, v9
        v_max_f32 v101, v101, v10
        v_max_f32 v101, v101, v11
        v_max_f32 v101, v101, v12
        v_max_f32 v101, v101, v13
        v_max_f32 v101, v101, v14
        v_max_f32 v101, v101, v15
        v_sub_f32 v8, v8, v101
        v_sub_f32 v9, v9, v101
        v_sub_f32 v10, v10, v101
        v_sub_f32 v11, v11, v101
        v_sub_f32 v12, v12, v101
        v_sub_f32 v13, v13, v101
        v_sub_f32 v14, v14, v101
        v_sub_f32 v15, v15, v101
        v_mul_f32 v8, 0x3fb8aa3b, v8
        v_mul_f32 v9, 0x3fb8aa3b, v9
        v_mul_f32 v10, 0x3fb8aa3b, v10
        v_mul_f32 v11, 0x3fb8aa3b, v11
        v_mul_f32 v12, 0x3fb8aa3b, v12
        v_mul_f32 v13, 0x3fb8aa3b, v13
        v_mul_f32 v14, 0x3fb8aa3b, v14
        v_mul_f32 v15, 0x3fb8aa3b, v15
        v_exp_f32 v8, v8
        v_exp_f32 v9, v9
        v_exp_f32 v10, v10
        v_exp_f32 v11, v11
        v_exp_f32 v12, v12
        v_exp_f32 v13, v13
        v_exp_f32 v14, v14
        v_exp_f32 v15, v15
        v_mul_f32 v102, v16, v8
        v_fma_f32 v102, v17, v9, v102
        v_fma_f32 v102, v18, v10, v102
        v_fma_f32 v102, v19, v11, v102
        v_fma_f32 v102, v20, v12, v102
        v_fma_f32 v102, v21, v13, v102
        v_fma_f32 v102, v22, v14, v102
        v_fma_f32 v102, v23, v15, v102
        v_rcp_f32 v102, v102
        v_mul_f32 v103, v40, v8
        v_mul_f32 v104, v41, v8
        v_mul_f32 v105, v42, v8
        v_mul_f32 v106, v43, v8
        v_fma_f32 v103, v44, v9, v103
        v_fma_f32 v104, v45, v9, v104
        v_fma_f32 v105, v46, v9, v105
        v_fma_f32 v106, v47, v9, v106
        v_fma_f32 v103, v48, v10, v103
        v_fma_f32 v104, v49, v10, v104
        v_fma_f32 v105, v50, v10, v105
        v_fma_f32 v106, v51, v10, v106
        v_fma_f32 v103, v52, v11, v103
        v_fma_f32 v104, v53, v11, v104
        v_fma_f32 v105, v54, v11, v105
        v_fma_f32 v106, v55, v11, v106
        v_fma_f32 v103, v56, v12, v103
        v_fma_f32 v104, v57, v12, v104
        v_fma_f32 v105, v58, v12, v105
        v_fma_f32 v106, v59, v12, v106
        v_fma_f32 v103, v60, v13, v103
        v_fma_f32 v104, v61, v13, v104
        v_fma_f32 v105, v62, v13, v105
        v_fma_f32 v106, v63, v13, v106
        v_fma_f32 v103, v64, v14, v103
        v_fma_f32 v104, v65, v14, v104
        v_fma_f32 v105, v66, v14, v105
        v_fma_f32 v106, v67, v14, v106
        v_fma_f32 v103, v68, v15, v103
        v_fma_f32 v104, v69, v15, v104
        v_fma_f32 v105, v70, v15, v105
        v_fma_f32 v106, v71, v15, v106
        v_mul_f32 v103, v103, v102
        v_mul_f32 v104, v104, v102
        v_mul_f32 v105, v105, v102
        v_mul_f32 v106, v106, v102
        global_store_dwordx4 v112, v[103:106], s[4:5] offset:114688
        s_waitcnt vmcnt(0)
.Lend:
        s_endpgm
