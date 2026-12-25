// =============================================================================
// File: attention_prefill_gfx1201_v1.s
// Description: Project-owned gfx1201 batched causal grouped-query attention. One workgroup covers one query head of one token and spreads the key and value positions across eight waves, merging their partial softmax state through local memory. The causal bound is the token's own position, so a whole prefill chunk is one dispatch.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj attention_prefill_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx2 s[12:13], s[0:1], 0x20
        s_load_dword s14, s[0:1], 0x30
        s_load_dword s18, s[0:1], 0x34
        s_waitcnt lgkmcnt(0)
        v_mov_b32 v3, ttmp9
        v_and_b32 v1, 31, v0
        v_lshrrev_b32 v2, 5, v0
        v_readfirstlane_b32 s20, v2
        // The workgroup identifier carries the query head in its low five bits and the token of
        // the chunk above them, so the causal bound is the token's own position plus one.
        v_and_b32 v64, 31, v3
        v_lshrrev_b32 v65, 5, v3
        v_readfirstlane_b32 s26, v65
        s_add_u32 s14, s14, s26
        s_add_u32 s14, s14, 1
        v_lshlrev_b32 v37, 7, v64
        v_lshlrev_b32 v66, 12, v65
        v_add_u32 v37, v66, v37
        v_lshlrev_b32 v38, 2, v1
        v_add_u32 v37, v37, v38
        v_lshlrev_b32 v39, 2, v37
        global_load_dwordx4 v[4:7], v39, s[6:7]
        v_lshrrev_b32 v33, 2, v64
        v_lshlrev_b32 v33, 7, v33
        v_mov_b32 v34, s18
        v_add_u32 v33, v33, v34
        v_lshlrev_b32 v34, 10, v2
        v_add_u32 v33, v33, v34
        v_add_u32 v33, v33, v38
        v_lshlrev_b32 v29, 1, v33
        s_mov_b32 s21, 0x4000
        v_mov_b32 v12, 0xff800000
        v_mov_b32 v13, 0
        v_mov_b32 v8, 0
        v_mov_b32 v9, 0
        v_mov_b32 v10, 0
        v_mov_b32 v11, 0
        s_mov_b32 s22, s20
        s_waitcnt vmcnt(0)
        s_cmp_ge_u32 s22, s14
        s_cbranch_scc1 .Lmerge
.Lposition:
        global_load_dwordx2 v[14:15], v29, s[8:9]
        global_load_dwordx2 v[20:21], v29, s[10:11]
        s_waitcnt vmcnt(0)
        v_cvt_f32_f16 v16, v14
        v_lshrrev_b32 v27, 16, v14
        v_cvt_f32_f16 v17, v27
        v_cvt_f32_f16 v18, v15
        v_lshrrev_b32 v27, 16, v15
        v_cvt_f32_f16 v19, v27
        v_mul_f32 v26, v4, v16
        v_fma_f32 v26, v5, v17, v26
        v_fma_f32 v26, v6, v18, v26
        v_fma_f32 v26, v7, v19, v26
        s_nop 1
        v_add_f32 v26, v26, v26 row_shr:1 bound_ctrl:0
        v_add_f32 v26, v26, v26 row_shr:2 bound_ctrl:0
        v_add_f32 v26, v26, v26 row_shr:4 bound_ctrl:0
        v_add_f32 v26, v26, v26 row_shr:8 bound_ctrl:0
        v_readlane_b32 s23, v26, 15
        s_wait_alu 0xf1ff
        v_mov_b32 v27, s23
        v_add_f32 v26, v26, v27
        v_readlane_b32 s23, v26, 31
        s_wait_alu 0xf1ff
        v_mov_b32 v26, s23
        v_mul_f32 v26, 0x3db504f3, v26
        v_cvt_f32_f16 v22, v20
        v_lshrrev_b32 v27, 16, v20
        v_cvt_f32_f16 v23, v27
        v_cvt_f32_f16 v24, v21
        v_lshrrev_b32 v27, 16, v21
        v_cvt_f32_f16 v25, v27
        v_max_f32 v30, v12, v26
        v_sub_f32 v31, v12, v30
        v_mul_f32 v31, 0x3fb8aa3b, v31
        v_exp_f32 v31, v31
        v_sub_f32 v32, v26, v30
        v_mul_f32 v32, 0x3fb8aa3b, v32
        v_exp_f32 v32, v32
        v_mov_b32 v12, v30
        v_mul_f32 v13, v13, v31
        v_add_f32 v13, v13, v32
        v_mul_f32 v8, v8, v31
        v_fma_f32 v8, v32, v22, v8
        v_mul_f32 v9, v9, v31
        v_fma_f32 v9, v32, v23, v9
        v_mul_f32 v10, v10, v31
        v_fma_f32 v10, v32, v24, v10
        v_mul_f32 v11, v11, v31
        v_fma_f32 v11, v32, v25, v11
        v_add_u32 v29, s21, v29
        s_add_u32 s22, s22, 8
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s22, s14
        s_cbranch_scc1 .Lposition
.Lmerge:
        v_lshlrev_b32 v35, 9, v2
        v_lshlrev_b32 v36, 4, v1
        v_add_u32 v35, v35, v36
        ds_store_b128 v35, v[8:11]
        v_lshlrev_b32 v28, 2, v2
        v_cmp_eq_u32_e32 vcc_lo, 0, v1
        s_and_saveexec_b32 s24, vcc_lo
        ds_store_b32 v28, v12 offset:4096
        ds_store_b32 v28, v13 offset:4128
        s_mov_b32 exec_lo, s24
        s_waitcnt lgkmcnt(0)
        s_barrier_signal -1
        s_barrier_wait -1
        v_mov_b32 v28, 0
        ds_load_b32 v40, v28 offset:4096
        ds_load_b32 v41, v28 offset:4100
        ds_load_b32 v42, v28 offset:4104
        ds_load_b32 v43, v28 offset:4108
        ds_load_b32 v44, v28 offset:4112
        ds_load_b32 v45, v28 offset:4116
        ds_load_b32 v46, v28 offset:4120
        ds_load_b32 v47, v28 offset:4124
        ds_load_b32 v48, v28 offset:4128
        ds_load_b32 v49, v28 offset:4132
        ds_load_b32 v50, v28 offset:4136
        ds_load_b32 v51, v28 offset:4140
        ds_load_b32 v52, v28 offset:4144
        ds_load_b32 v53, v28 offset:4148
        ds_load_b32 v54, v28 offset:4152
        ds_load_b32 v55, v28 offset:4156
        s_waitcnt lgkmcnt(0)
        v_max_f32 v56, v40, v41
        v_max_f32 v57, v42, v43
        v_max_f32 v58, v44, v45
        v_max_f32 v59, v46, v47
        v_max_f32 v56, v56, v57
        v_max_f32 v58, v58, v59
        v_max_f32 v56, v56, v58
        v_sub_f32 v40, v40, v56
        v_mul_f32 v40, 0x3fb8aa3b, v40
        v_sub_f32 v41, v41, v56
        v_mul_f32 v41, 0x3fb8aa3b, v41
        v_sub_f32 v42, v42, v56
        v_mul_f32 v42, 0x3fb8aa3b, v42
        v_sub_f32 v43, v43, v56
        v_mul_f32 v43, 0x3fb8aa3b, v43
        v_sub_f32 v44, v44, v56
        v_mul_f32 v44, 0x3fb8aa3b, v44
        v_sub_f32 v45, v45, v56
        v_mul_f32 v45, 0x3fb8aa3b, v45
        v_sub_f32 v46, v46, v56
        v_mul_f32 v46, 0x3fb8aa3b, v46
        v_sub_f32 v47, v47, v56
        v_mul_f32 v47, 0x3fb8aa3b, v47
        v_exp_f32 v40, v40
        v_exp_f32 v41, v41
        v_exp_f32 v42, v42
        v_exp_f32 v43, v43
        v_exp_f32 v44, v44
        v_exp_f32 v45, v45
        v_exp_f32 v46, v46
        v_exp_f32 v47, v47
        v_mul_f32 v60, v48, v40
        v_fma_f32 v60, v49, v41, v60
        v_fma_f32 v60, v50, v42, v60
        v_fma_f32 v60, v51, v43, v60
        v_fma_f32 v60, v52, v44, v60
        v_fma_f32 v60, v53, v45, v60
        v_fma_f32 v60, v54, v46, v60
        v_fma_f32 v60, v55, v47, v60
        v_lshlrev_b32 v35, 4, v1
        ds_load_b128 v[8:11], v35
        s_waitcnt lgkmcnt(0)
        v_mul_f32 v8, v8, v40
        v_mul_f32 v9, v9, v40
        v_mul_f32 v10, v10, v40
        v_mul_f32 v11, v11, v40
        ds_load_b128 v[16:19], v35 offset:512
        s_waitcnt lgkmcnt(0)
        v_fma_f32 v8, v16, v41, v8
        v_fma_f32 v9, v17, v41, v9
        v_fma_f32 v10, v18, v41, v10
        v_fma_f32 v11, v19, v41, v11
        ds_load_b128 v[16:19], v35 offset:1024
        s_waitcnt lgkmcnt(0)
        v_fma_f32 v8, v16, v42, v8
        v_fma_f32 v9, v17, v42, v9
        v_fma_f32 v10, v18, v42, v10
        v_fma_f32 v11, v19, v42, v11
        ds_load_b128 v[16:19], v35 offset:1536
        s_waitcnt lgkmcnt(0)
        v_fma_f32 v8, v16, v43, v8
        v_fma_f32 v9, v17, v43, v9
        v_fma_f32 v10, v18, v43, v10
        v_fma_f32 v11, v19, v43, v11
        ds_load_b128 v[16:19], v35 offset:2048
        s_waitcnt lgkmcnt(0)
        v_fma_f32 v8, v16, v44, v8
        v_fma_f32 v9, v17, v44, v9
        v_fma_f32 v10, v18, v44, v10
        v_fma_f32 v11, v19, v44, v11
        ds_load_b128 v[16:19], v35 offset:2560
        s_waitcnt lgkmcnt(0)
        v_fma_f32 v8, v16, v45, v8
        v_fma_f32 v9, v17, v45, v9
        v_fma_f32 v10, v18, v45, v10
        v_fma_f32 v11, v19, v45, v11
        ds_load_b128 v[16:19], v35 offset:3072
        s_waitcnt lgkmcnt(0)
        v_fma_f32 v8, v16, v46, v8
        v_fma_f32 v9, v17, v46, v9
        v_fma_f32 v10, v18, v46, v10
        v_fma_f32 v11, v19, v46, v11
        ds_load_b128 v[16:19], v35 offset:3584
        s_waitcnt lgkmcnt(0)
        v_fma_f32 v8, v16, v47, v8
        v_fma_f32 v9, v17, v47, v9
        v_fma_f32 v10, v18, v47, v10
        v_fma_f32 v11, v19, v47, v11
        v_rcp_f32 v60, v60
        v_mul_f32 v8, v8, v60
        v_mul_f32 v9, v9, v60
        v_mul_f32 v10, v10, v60
        v_mul_f32 v11, v11, v60
        v_cmp_eq_u32_e32 vcc_lo, 0, v2
        s_and_saveexec_b32 s25, vcc_lo
        global_store_dwordx4 v39, v[8:11], s[4:5]
        s_waitcnt vmcnt(0)
        s_mov_b32 exec_lo, s25
        s_endpgm
