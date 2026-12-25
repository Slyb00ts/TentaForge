// =============================================================================
// File: delta_split_gfx1201_v1.s
// Description: Project-owned gfx1201 gated delta rule of a prompt on the matrix unit, near single precision (ADR-0050 amendment of 2026-12-10, plan role delta-rule-product, lossy): eight waves answer 64 values of a head over chunks of 16 tokens, every product three v_wmma_f32_16x16x16_bf16 over the bfloat16 halves of its single-precision operands, the state in single-precision accumulators across the prompt, the chunk's solve and output in single precision on the vector unit.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj delta_split_gfx1201_v1.s
// =============================================================================

        .text
        // workgroup memory 65280 bytes, 238 registers a thread
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx4 s[12:15], s[0:1], 0x20
        s_load_dwordx4 s[16:19], s[0:1], 0x30
        s_load_dwordx4 s[28:31], s[0:1], 0x40
        s_load_dword s32, s[0:1], 0x50
        s_wait_kmcnt 0x0
        v_and_b32 v1, 31, v0
        v_and_b32 v2, 15, v1
        v_lshrrev_b32 v3, 4, v1
        v_lshrrev_b32 v4, 5, v0
        v_readfirstlane_b32 s40, v4
        s_lshr_b32 s20, ttmp9, 1
        s_and_b32 s38, ttmp9, 1
        // the recurrence tiles its key heads across its value heads
        v_mov_b32 v236, s20
        v_cvt_f32_u32 v234, s28
        v_rcp_iflag_f32 v234, v234
        s_nop 1
        v_mul_f32 v234, 0x3f7ffffc, v234
        v_cvt_f32_u32 v235, v236
        v_mul_f32 v234, v235, v234
        v_trunc_f32 v234, v234
        v_cvt_u32_f32 v234, v234
        v_mul_lo_u32 v235, s28, v234
        v_sub_u32 v235, v236, v235
        v_cmp_ge_u32 vcc_lo, v235, s28
        v_mov_b32 v236, s28
        v_cndmask_b32 v236, 0, v236, vcc_lo
        v_sub_u32 v235, v235, v236
        v_mov_b32 v236, 1
        v_cndmask_b32 v236, 0, v236, vcc_lo
        v_add_u32 v234, v234, v236
        v_readfirstlane_b32 s26, v235
        s_lshl_b32 s21, s26, 7
        s_lshl_b32 s27, s20, 7
        s_lshl_b32 s41, s38, 6
        s_add_u32 s27, s27, s41
        s_lshl_b32 s22, s27, 7
        s_add_i32 s23, s29, -1
        // wave w: value tile vt = w % 4 (s41), key tiles 4 (w / 4) + j (s42)
        s_and_b32 s41, s40, 3
        s_lshr_b32 s42, s40, 2
        s_lshl_b32 s42, s42, 2
        // this lane's fixed places
        v_lshlrev_b32 v231, 3, v3
        v_lshlrev_b32 v233, 5, v3
        v_xor_b32 v232, v3, v2
        v_lshlrev_b32 v232, 4, v232
        v_mul_u32_u24 v223, 272, v2
        v_lshlrev_b32 v234, 4, v3
        v_add_u32 v223, v223, v234
        s_lshl_b32 s45, s40, 5
        v_add_u32 v224, s45, v223
        s_lshl_b32 s45, s41, 4
        s_wait_alu 0xfffe
        v_add_u32 v234, s45, v2
        v_lshlrev_b32 v225, 8, v234
        v_add_u32 v225, 17408, v225
        v_lshlrev_b32 v229, 5, v234
        v_lshlrev_b32 v235, 4, v3
        v_add3_u32 v229, v229, v235, 58368
        v_add_u32 v228, s27, v234
        // the staging thread's key piece kc = 2w + h: eight keys of token r
        s_lshl_b32 s45, s40, 1
        s_wait_alu 0xfffe
        v_add_u32 v235, s45, v3
        v_lshlrev_b32 v227, 3, v235
        v_add_u32 v227, s21, v227
        v_lshlrev_b32 v226, 8, v235
        v_lshlrev_b32 v236, 1, v2
        v_add_u32 v226, v226, v236
        // the state's place: value s27 + 16 vt + r, keys 16 (4 (w / 4)) + 8h, f32 [value][key]
        v_lshlrev_b32 v230, 7, v234
        s_lshl_b32 s45, s42, 4
        s_wait_alu 0xfffe
        v_add3_u32 v230, v230, s45, v231
        v_add_u32 v230, s22, v230
        v_lshlrev_b32 v230, 2, v230
        global_load_dwordx4 v[8:11], v230, s[6:7] offset:0
        global_load_dwordx4 v[12:15], v230, s[6:7] offset:16
        global_load_dwordx4 v[16:19], v230, s[6:7] offset:64
        global_load_dwordx4 v[20:23], v230, s[6:7] offset:80
        global_load_dwordx4 v[24:27], v230, s[6:7] offset:128
        global_load_dwordx4 v[28:31], v230, s[6:7] offset:144
        global_load_dwordx4 v[32:35], v230, s[6:7] offset:192
        global_load_dwordx4 v[36:39], v230, s[6:7] offset:208
        s_mov_b32 s33, 0
        s_mov_b32 s34, 0
        s_mov_b32 s44, 0
        s_wait_alu 0xfffe
        v_add_u32 v234, s44, v2
        v_min_u32 v234, s23, v234
        v_mul_lo_u32 v234, s30, v234
        v_add_u32 v234, v227, v234
        v_lshlrev_b32 v234, 2, v234
        global_load_dwordx4 v[56:59], v234, s[12:13] offset:0
        global_load_dwordx4 v[60:63], v234, s[12:13] offset:16
        global_load_dwordx4 v[64:67], v234, s[8:9] offset:0
        global_load_dwordx4 v[68:71], v234, s[8:9] offset:16
        v_add_u32 v235, s44, v1
        v_min_u32 v235, s23, v235
        v_mul_lo_u32 v235, s32, v235
        v_add_u32 v235, s20, v235
        v_lshlrev_b32 v235, 2, v235
        global_load_dword v72, v235, s[16:17]
        global_load_dword v73, v235, s[18:19]
        v_add_u32 v235, s44, v231
        v_add_u32 v234, 0, v235
        v_min_u32 v234, s23, v234
        v_mul_lo_u32 v234, s30, v234
        v_add_u32 v234, v228, v234
        v_lshlrev_b32 v234, 2, v234
        global_load_dword v74, v234, s[14:15]
        v_add_u32 v234, 1, v235
        v_min_u32 v234, s23, v234
        v_mul_lo_u32 v234, s30, v234
        v_add_u32 v234, v228, v234
        v_lshlrev_b32 v234, 2, v234
        global_load_dword v75, v234, s[14:15]
        v_add_u32 v234, 2, v235
        v_min_u32 v234, s23, v234
        v_mul_lo_u32 v234, s30, v234
        v_add_u32 v234, v228, v234
        v_lshlrev_b32 v234, 2, v234
        global_load_dword v76, v234, s[14:15]
        v_add_u32 v234, 3, v235
        v_min_u32 v234, s23, v234
        v_mul_lo_u32 v234, s30, v234
        v_add_u32 v234, v228, v234
        v_lshlrev_b32 v234, 2, v234
        global_load_dword v77, v234, s[14:15]
        v_add_u32 v234, 4, v235
        v_min_u32 v234, s23, v234
        v_mul_lo_u32 v234, s30, v234
        v_add_u32 v234, v228, v234
        v_lshlrev_b32 v234, 2, v234
        global_load_dword v78, v234, s[14:15]
        v_add_u32 v234, 5, v235
        v_min_u32 v234, s23, v234
        v_mul_lo_u32 v234, s30, v234
        v_add_u32 v234, v228, v234
        v_lshlrev_b32 v234, 2, v234
        global_load_dword v79, v234, s[14:15]
        v_add_u32 v234, 6, v235
        v_min_u32 v234, s23, v234
        v_mul_lo_u32 v234, s30, v234
        v_add_u32 v234, v228, v234
        v_lshlrev_b32 v234, 2, v234
        global_load_dword v80, v234, s[14:15]
        v_add_u32 v234, 7, v235
        v_min_u32 v234, s23, v234
        v_mul_lo_u32 v234, s30, v234
        v_add_u32 v234, v228, v234
        v_lshlrev_b32 v234, 2, v234
        global_load_dword v81, v234, s[14:15]
        s_mov_b32 s46, 0x76543210
        s_mov_b32 s47, 0xfedcba98
        // the state, the first chunk's keys, queries and coefficients
        s_wait_loadcnt 0x8
        v_bfe_u32 v222, v8, 16, 1
        v_add3_u32 v218, v8, 0x7fff, v222
        v_and_b32 v222, 0xffff0000, v218
        v_sub_f32 v222, v8, v222
        v_bfe_u32 v219, v222, 16, 1
        v_add3_u32 v219, v222, 0x7fff, v219
        v_bfe_u32 v222, v9, 16, 1
        v_add3_u32 v220, v9, 0x7fff, v222
        v_and_b32 v222, 0xffff0000, v220
        v_sub_f32 v222, v9, v222
        v_bfe_u32 v221, v222, 16, 1
        v_add3_u32 v221, v222, 0x7fff, v221
        v_perm_b32 v40, v220, v218, 0x7060302
        v_perm_b32 v44, v221, v219, 0x7060302
        v_bfe_u32 v222, v10, 16, 1
        v_add3_u32 v218, v10, 0x7fff, v222
        v_and_b32 v222, 0xffff0000, v218
        v_sub_f32 v222, v10, v222
        v_bfe_u32 v219, v222, 16, 1
        v_add3_u32 v219, v222, 0x7fff, v219
        v_bfe_u32 v222, v11, 16, 1
        v_add3_u32 v220, v11, 0x7fff, v222
        v_and_b32 v222, 0xffff0000, v220
        v_sub_f32 v222, v11, v222
        v_bfe_u32 v221, v222, 16, 1
        v_add3_u32 v221, v222, 0x7fff, v221
        v_perm_b32 v41, v220, v218, 0x7060302
        v_perm_b32 v45, v221, v219, 0x7060302
        v_bfe_u32 v222, v12, 16, 1
        v_add3_u32 v218, v12, 0x7fff, v222
        v_and_b32 v222, 0xffff0000, v218
        v_sub_f32 v222, v12, v222
        v_bfe_u32 v219, v222, 16, 1
        v_add3_u32 v219, v222, 0x7fff, v219
        v_bfe_u32 v222, v13, 16, 1
        v_add3_u32 v220, v13, 0x7fff, v222
        v_and_b32 v222, 0xffff0000, v220
        v_sub_f32 v222, v13, v222
        v_bfe_u32 v221, v222, 16, 1
        v_add3_u32 v221, v222, 0x7fff, v221
        v_perm_b32 v42, v220, v218, 0x7060302
        v_perm_b32 v46, v221, v219, 0x7060302
        v_bfe_u32 v222, v14, 16, 1
        v_add3_u32 v218, v14, 0x7fff, v222
        v_and_b32 v222, 0xffff0000, v218
        v_sub_f32 v222, v14, v222
        v_bfe_u32 v219, v222, 16, 1
        v_add3_u32 v219, v222, 0x7fff, v219
        v_bfe_u32 v222, v15, 16, 1
        v_add3_u32 v220, v15, 0x7fff, v222
        v_and_b32 v222, 0xffff0000, v220
        v_sub_f32 v222, v15, v222
        v_bfe_u32 v221, v222, 16, 1
        v_add3_u32 v221, v222, 0x7fff, v221
        v_perm_b32 v43, v220, v218, 0x7060302
        v_perm_b32 v47, v221, v219, 0x7060302
        s_add_u32 s45, s42, 0
        s_wait_alu 0xfffe
        s_lshl_b32 s45, s45, 5
        s_wait_alu 0xfffe
        v_xor_b32 v234, s45, v232
        v_add_u32 v234, v225, v234
        ds_store_b128 v234, v[40:43]
        ds_store_b128 v234, v[44:47] offset:16384
        v_bfe_u32 v222, v16, 16, 1
        v_add3_u32 v218, v16, 0x7fff, v222
        v_and_b32 v222, 0xffff0000, v218
        v_sub_f32 v222, v16, v222
        v_bfe_u32 v219, v222, 16, 1
        v_add3_u32 v219, v222, 0x7fff, v219
        v_bfe_u32 v222, v17, 16, 1
        v_add3_u32 v220, v17, 0x7fff, v222
        v_and_b32 v222, 0xffff0000, v220
        v_sub_f32 v222, v17, v222
        v_bfe_u32 v221, v222, 16, 1
        v_add3_u32 v221, v222, 0x7fff, v221
        v_perm_b32 v40, v220, v218, 0x7060302
        v_perm_b32 v44, v221, v219, 0x7060302
        v_bfe_u32 v222, v18, 16, 1
        v_add3_u32 v218, v18, 0x7fff, v222
        v_and_b32 v222, 0xffff0000, v218
        v_sub_f32 v222, v18, v222
        v_bfe_u32 v219, v222, 16, 1
        v_add3_u32 v219, v222, 0x7fff, v219
        v_bfe_u32 v222, v19, 16, 1
        v_add3_u32 v220, v19, 0x7fff, v222
        v_and_b32 v222, 0xffff0000, v220
        v_sub_f32 v222, v19, v222
        v_bfe_u32 v221, v222, 16, 1
        v_add3_u32 v221, v222, 0x7fff, v221
        v_perm_b32 v41, v220, v218, 0x7060302
        v_perm_b32 v45, v221, v219, 0x7060302
        v_bfe_u32 v222, v20, 16, 1
        v_add3_u32 v218, v20, 0x7fff, v222
        v_and_b32 v222, 0xffff0000, v218
        v_sub_f32 v222, v20, v222
        v_bfe_u32 v219, v222, 16, 1
        v_add3_u32 v219, v222, 0x7fff, v219
        v_bfe_u32 v222, v21, 16, 1
        v_add3_u32 v220, v21, 0x7fff, v222
        v_and_b32 v222, 0xffff0000, v220
        v_sub_f32 v222, v21, v222
        v_bfe_u32 v221, v222, 16, 1
        v_add3_u32 v221, v222, 0x7fff, v221
        v_perm_b32 v42, v220, v218, 0x7060302
        v_perm_b32 v46, v221, v219, 0x7060302
        v_bfe_u32 v222, v22, 16, 1
        v_add3_u32 v218, v22, 0x7fff, v222
        v_and_b32 v222, 0xffff0000, v218
        v_sub_f32 v222, v22, v222
        v_bfe_u32 v219, v222, 16, 1
        v_add3_u32 v219, v222, 0x7fff, v219
        v_bfe_u32 v222, v23, 16, 1
        v_add3_u32 v220, v23, 0x7fff, v222
        v_and_b32 v222, 0xffff0000, v220
        v_sub_f32 v222, v23, v222
        v_bfe_u32 v221, v222, 16, 1
        v_add3_u32 v221, v222, 0x7fff, v221
        v_perm_b32 v43, v220, v218, 0x7060302
        v_perm_b32 v47, v221, v219, 0x7060302
        s_add_u32 s45, s42, 1
        s_wait_alu 0xfffe
        s_lshl_b32 s45, s45, 5
        s_wait_alu 0xfffe
        v_xor_b32 v234, s45, v232
        v_add_u32 v234, v225, v234
        ds_store_b128 v234, v[40:43]
        ds_store_b128 v234, v[44:47] offset:16384
        v_bfe_u32 v222, v24, 16, 1
        v_add3_u32 v218, v24, 0x7fff, v222
        v_and_b32 v222, 0xffff0000, v218
        v_sub_f32 v222, v24, v222
        v_bfe_u32 v219, v222, 16, 1
        v_add3_u32 v219, v222, 0x7fff, v219
        v_bfe_u32 v222, v25, 16, 1
        v_add3_u32 v220, v25, 0x7fff, v222
        v_and_b32 v222, 0xffff0000, v220
        v_sub_f32 v222, v25, v222
        v_bfe_u32 v221, v222, 16, 1
        v_add3_u32 v221, v222, 0x7fff, v221
        v_perm_b32 v40, v220, v218, 0x7060302
        v_perm_b32 v44, v221, v219, 0x7060302
        v_bfe_u32 v222, v26, 16, 1
        v_add3_u32 v218, v26, 0x7fff, v222
        v_and_b32 v222, 0xffff0000, v218
        v_sub_f32 v222, v26, v222
        v_bfe_u32 v219, v222, 16, 1
        v_add3_u32 v219, v222, 0x7fff, v219
        v_bfe_u32 v222, v27, 16, 1
        v_add3_u32 v220, v27, 0x7fff, v222
        v_and_b32 v222, 0xffff0000, v220
        v_sub_f32 v222, v27, v222
        v_bfe_u32 v221, v222, 16, 1
        v_add3_u32 v221, v222, 0x7fff, v221
        v_perm_b32 v41, v220, v218, 0x7060302
        v_perm_b32 v45, v221, v219, 0x7060302
        v_bfe_u32 v222, v28, 16, 1
        v_add3_u32 v218, v28, 0x7fff, v222
        v_and_b32 v222, 0xffff0000, v218
        v_sub_f32 v222, v28, v222
        v_bfe_u32 v219, v222, 16, 1
        v_add3_u32 v219, v222, 0x7fff, v219
        v_bfe_u32 v222, v29, 16, 1
        v_add3_u32 v220, v29, 0x7fff, v222
        v_and_b32 v222, 0xffff0000, v220
        v_sub_f32 v222, v29, v222
        v_bfe_u32 v221, v222, 16, 1
        v_add3_u32 v221, v222, 0x7fff, v221
        v_perm_b32 v42, v220, v218, 0x7060302
        v_perm_b32 v46, v221, v219, 0x7060302
        v_bfe_u32 v222, v30, 16, 1
        v_add3_u32 v218, v30, 0x7fff, v222
        v_and_b32 v222, 0xffff0000, v218
        v_sub_f32 v222, v30, v222
        v_bfe_u32 v219, v222, 16, 1
        v_add3_u32 v219, v222, 0x7fff, v219
        v_bfe_u32 v222, v31, 16, 1
        v_add3_u32 v220, v31, 0x7fff, v222
        v_and_b32 v222, 0xffff0000, v220
        v_sub_f32 v222, v31, v222
        v_bfe_u32 v221, v222, 16, 1
        v_add3_u32 v221, v222, 0x7fff, v221
        v_perm_b32 v43, v220, v218, 0x7060302
        v_perm_b32 v47, v221, v219, 0x7060302
        s_add_u32 s45, s42, 2
        s_wait_alu 0xfffe
        s_lshl_b32 s45, s45, 5
        s_wait_alu 0xfffe
        v_xor_b32 v234, s45, v232
        v_add_u32 v234, v225, v234
        ds_store_b128 v234, v[40:43]
        ds_store_b128 v234, v[44:47] offset:16384
        v_bfe_u32 v222, v32, 16, 1
        v_add3_u32 v218, v32, 0x7fff, v222
        v_and_b32 v222, 0xffff0000, v218
        v_sub_f32 v222, v32, v222
        v_bfe_u32 v219, v222, 16, 1
        v_add3_u32 v219, v222, 0x7fff, v219
        v_bfe_u32 v222, v33, 16, 1
        v_add3_u32 v220, v33, 0x7fff, v222
        v_and_b32 v222, 0xffff0000, v220
        v_sub_f32 v222, v33, v222
        v_bfe_u32 v221, v222, 16, 1
        v_add3_u32 v221, v222, 0x7fff, v221
        v_perm_b32 v40, v220, v218, 0x7060302
        v_perm_b32 v44, v221, v219, 0x7060302
        v_bfe_u32 v222, v34, 16, 1
        v_add3_u32 v218, v34, 0x7fff, v222
        v_and_b32 v222, 0xffff0000, v218
        v_sub_f32 v222, v34, v222
        v_bfe_u32 v219, v222, 16, 1
        v_add3_u32 v219, v222, 0x7fff, v219
        v_bfe_u32 v222, v35, 16, 1
        v_add3_u32 v220, v35, 0x7fff, v222
        v_and_b32 v222, 0xffff0000, v220
        v_sub_f32 v222, v35, v222
        v_bfe_u32 v221, v222, 16, 1
        v_add3_u32 v221, v222, 0x7fff, v221
        v_perm_b32 v41, v220, v218, 0x7060302
        v_perm_b32 v45, v221, v219, 0x7060302
        v_bfe_u32 v222, v36, 16, 1
        v_add3_u32 v218, v36, 0x7fff, v222
        v_and_b32 v222, 0xffff0000, v218
        v_sub_f32 v222, v36, v222
        v_bfe_u32 v219, v222, 16, 1
        v_add3_u32 v219, v222, 0x7fff, v219
        v_bfe_u32 v222, v37, 16, 1
        v_add3_u32 v220, v37, 0x7fff, v222
        v_and_b32 v222, 0xffff0000, v220
        v_sub_f32 v222, v37, v222
        v_bfe_u32 v221, v222, 16, 1
        v_add3_u32 v221, v222, 0x7fff, v221
        v_perm_b32 v42, v220, v218, 0x7060302
        v_perm_b32 v46, v221, v219, 0x7060302
        v_bfe_u32 v222, v38, 16, 1
        v_add3_u32 v218, v38, 0x7fff, v222
        v_and_b32 v222, 0xffff0000, v218
        v_sub_f32 v222, v38, v222
        v_bfe_u32 v219, v222, 16, 1
        v_add3_u32 v219, v222, 0x7fff, v219
        v_bfe_u32 v222, v39, 16, 1
        v_add3_u32 v220, v39, 0x7fff, v222
        v_and_b32 v222, 0xffff0000, v220
        v_sub_f32 v222, v39, v222
        v_bfe_u32 v221, v222, 16, 1
        v_add3_u32 v221, v222, 0x7fff, v221
        v_perm_b32 v43, v220, v218, 0x7060302
        v_perm_b32 v47, v221, v219, 0x7060302
        s_add_u32 s45, s42, 3
        s_wait_alu 0xfffe
        s_lshl_b32 s45, s45, 5
        s_wait_alu 0xfffe
        v_xor_b32 v234, s45, v232
        v_add_u32 v234, v225, v234
        ds_store_b128 v234, v[40:43]
        ds_store_b128 v234, v[44:47] offset:16384
        v_bfe_u32 v222, v56, 16, 1
        v_add3_u32 v218, v56, 0x7fff, v222
        v_and_b32 v222, 0xffff0000, v218
        v_sub_f32 v222, v56, v222
        v_bfe_u32 v219, v222, 16, 1
        v_add3_u32 v219, v222, 0x7fff, v219
        v_bfe_u32 v222, v57, 16, 1
        v_add3_u32 v220, v57, 0x7fff, v222
        v_and_b32 v222, 0xffff0000, v220
        v_sub_f32 v222, v57, v222
        v_bfe_u32 v221, v222, 16, 1
        v_add3_u32 v221, v222, 0x7fff, v221
        v_perm_b32 v40, v220, v218, 0x7060302
        v_perm_b32 v44, v221, v219, 0x7060302
        v_bfe_u32 v222, v58, 16, 1
        v_add3_u32 v218, v58, 0x7fff, v222
        v_and_b32 v222, 0xffff0000, v218
        v_sub_f32 v222, v58, v222
        v_bfe_u32 v219, v222, 16, 1
        v_add3_u32 v219, v222, 0x7fff, v219
        v_bfe_u32 v222, v59, 16, 1
        v_add3_u32 v220, v59, 0x7fff, v222
        v_and_b32 v222, 0xffff0000, v220
        v_sub_f32 v222, v59, v222
        v_bfe_u32 v221, v222, 16, 1
        v_add3_u32 v221, v222, 0x7fff, v221
        v_perm_b32 v41, v220, v218, 0x7060302
        v_perm_b32 v45, v221, v219, 0x7060302
        v_bfe_u32 v222, v60, 16, 1
        v_add3_u32 v218, v60, 0x7fff, v222
        v_and_b32 v222, 0xffff0000, v218
        v_sub_f32 v222, v60, v222
        v_bfe_u32 v219, v222, 16, 1
        v_add3_u32 v219, v222, 0x7fff, v219
        v_bfe_u32 v222, v61, 16, 1
        v_add3_u32 v220, v61, 0x7fff, v222
        v_and_b32 v222, 0xffff0000, v220
        v_sub_f32 v222, v61, v222
        v_bfe_u32 v221, v222, 16, 1
        v_add3_u32 v221, v222, 0x7fff, v221
        v_perm_b32 v42, v220, v218, 0x7060302
        v_perm_b32 v46, v221, v219, 0x7060302
        v_bfe_u32 v222, v62, 16, 1
        v_add3_u32 v218, v62, 0x7fff, v222
        v_and_b32 v222, 0xffff0000, v218
        v_sub_f32 v222, v62, v222
        v_bfe_u32 v219, v222, 16, 1
        v_add3_u32 v219, v222, 0x7fff, v219
        v_bfe_u32 v222, v63, 16, 1
        v_add3_u32 v220, v63, 0x7fff, v222
        v_and_b32 v222, 0xffff0000, v220
        v_sub_f32 v222, v63, v222
        v_bfe_u32 v221, v222, 16, 1
        v_add3_u32 v221, v222, 0x7fff, v221
        v_perm_b32 v43, v220, v218, 0x7060302
        v_perm_b32 v47, v221, v219, 0x7060302
        v_bfe_u32 v222, v64, 16, 1
        v_add3_u32 v218, v64, 0x7fff, v222
        v_and_b32 v222, 0xffff0000, v218
        v_sub_f32 v222, v64, v222
        v_bfe_u32 v219, v222, 16, 1
        v_add3_u32 v219, v222, 0x7fff, v219
        v_bfe_u32 v222, v65, 16, 1
        v_add3_u32 v220, v65, 0x7fff, v222
        v_and_b32 v222, 0xffff0000, v220
        v_sub_f32 v222, v65, v222
        v_bfe_u32 v221, v222, 16, 1
        v_add3_u32 v221, v222, 0x7fff, v221
        v_perm_b32 v48, v220, v218, 0x7060302
        v_perm_b32 v52, v221, v219, 0x7060302
        v_bfe_u32 v222, v66, 16, 1
        v_add3_u32 v218, v66, 0x7fff, v222
        v_and_b32 v222, 0xffff0000, v218
        v_sub_f32 v222, v66, v222
        v_bfe_u32 v219, v222, 16, 1
        v_add3_u32 v219, v222, 0x7fff, v219
        v_bfe_u32 v222, v67, 16, 1
        v_add3_u32 v220, v67, 0x7fff, v222
        v_and_b32 v222, 0xffff0000, v220
        v_sub_f32 v222, v67, v222
        v_bfe_u32 v221, v222, 16, 1
        v_add3_u32 v221, v222, 0x7fff, v221
        v_perm_b32 v49, v220, v218, 0x7060302
        v_perm_b32 v53, v221, v219, 0x7060302
        v_bfe_u32 v222, v68, 16, 1
        v_add3_u32 v218, v68, 0x7fff, v222
        v_and_b32 v222, 0xffff0000, v218
        v_sub_f32 v222, v68, v222
        v_bfe_u32 v219, v222, 16, 1
        v_add3_u32 v219, v222, 0x7fff, v219
        v_bfe_u32 v222, v69, 16, 1
        v_add3_u32 v220, v69, 0x7fff, v222
        v_and_b32 v222, 0xffff0000, v220
        v_sub_f32 v222, v69, v222
        v_bfe_u32 v221, v222, 16, 1
        v_add3_u32 v221, v222, 0x7fff, v221
        v_perm_b32 v50, v220, v218, 0x7060302
        v_perm_b32 v54, v221, v219, 0x7060302
        v_bfe_u32 v222, v70, 16, 1
        v_add3_u32 v218, v70, 0x7fff, v222
        v_and_b32 v222, 0xffff0000, v218
        v_sub_f32 v222, v70, v222
        v_bfe_u32 v219, v222, 16, 1
        v_add3_u32 v219, v222, 0x7fff, v219
        v_bfe_u32 v222, v71, 16, 1
        v_add3_u32 v220, v71, 0x7fff, v222
        v_and_b32 v222, 0xffff0000, v220
        v_sub_f32 v222, v71, v222
        v_bfe_u32 v221, v222, 16, 1
        v_add3_u32 v221, v222, 0x7fff, v221
        v_perm_b32 v51, v220, v218, 0x7060302
        v_perm_b32 v55, v221, v219, 0x7060302
        ds_store_b128 v224, v[40:43] offset:0
        ds_store_b128 v224, v[44:47] offset:4352
        ds_store_b128 v224, v[48:51] offset:8704
        ds_store_b128 v224, v[52:55] offset:13056
        // wave zero: the chunk's running decay and its exponentials, a token past the
        // prompt decaying and writing nothing
        s_cmp_lg_u32 s40, 0
        s_cbranch_scc1 .Lstaged_first
        v_add_u32 v234, s33, v1
        v_cmp_gt_u32_e32 vcc_lo, s29, v234
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v72, 0, v72, vcc_lo
        v_cndmask_b32_e32 v73, 0, v73, vcc_lo
        s_mov_b32 exec_lo, 0xffff
        v_lshlrev_b32 v235, 2, v1
        ds_store_b32 v235, v72 offset:64512
        s_wait_dscnt 0x0
        v_mov_b32 v236, 0
        ds_load_b128 v[98:101], v236 offset:64512
        ds_load_b128 v[102:105], v236 offset:64528
        ds_load_b128 v[106:109], v236 offset:64544
        ds_load_b128 v[110:113], v236 offset:64560
        s_wait_dscnt 0x0
        v_mov_b32 v114, v98
        v_mov_b32 v115, v98
        v_cmp_le_u32_e32 vcc_lo, 1, v1
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v116, 0, v99, vcc_lo
        v_add_f32 v114, v114, v116
        v_add_f32 v115, v115, v99
        v_cmp_le_u32_e32 vcc_lo, 2, v1
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v116, 0, v100, vcc_lo
        v_add_f32 v114, v114, v116
        v_add_f32 v115, v115, v100
        v_cmp_le_u32_e32 vcc_lo, 3, v1
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v116, 0, v101, vcc_lo
        v_add_f32 v114, v114, v116
        v_add_f32 v115, v115, v101
        v_cmp_le_u32_e32 vcc_lo, 4, v1
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v116, 0, v102, vcc_lo
        v_add_f32 v114, v114, v116
        v_add_f32 v115, v115, v102
        v_cmp_le_u32_e32 vcc_lo, 5, v1
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v116, 0, v103, vcc_lo
        v_add_f32 v114, v114, v116
        v_add_f32 v115, v115, v103
        v_cmp_le_u32_e32 vcc_lo, 6, v1
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v116, 0, v104, vcc_lo
        v_add_f32 v114, v114, v116
        v_add_f32 v115, v115, v104
        v_cmp_le_u32_e32 vcc_lo, 7, v1
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v116, 0, v105, vcc_lo
        v_add_f32 v114, v114, v116
        v_add_f32 v115, v115, v105
        v_cmp_le_u32_e32 vcc_lo, 8, v1
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v116, 0, v106, vcc_lo
        v_add_f32 v114, v114, v116
        v_add_f32 v115, v115, v106
        v_cmp_le_u32_e32 vcc_lo, 9, v1
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v116, 0, v107, vcc_lo
        v_add_f32 v114, v114, v116
        v_add_f32 v115, v115, v107
        v_cmp_le_u32_e32 vcc_lo, 10, v1
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v116, 0, v108, vcc_lo
        v_add_f32 v114, v114, v116
        v_add_f32 v115, v115, v108
        v_cmp_le_u32_e32 vcc_lo, 11, v1
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v116, 0, v109, vcc_lo
        v_add_f32 v114, v114, v116
        v_add_f32 v115, v115, v109
        v_cmp_le_u32_e32 vcc_lo, 12, v1
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v116, 0, v110, vcc_lo
        v_add_f32 v114, v114, v116
        v_add_f32 v115, v115, v110
        v_cmp_le_u32_e32 vcc_lo, 13, v1
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v116, 0, v111, vcc_lo
        v_add_f32 v114, v114, v116
        v_add_f32 v115, v115, v111
        v_cmp_le_u32_e32 vcc_lo, 14, v1
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v116, 0, v112, vcc_lo
        v_add_f32 v114, v114, v116
        v_add_f32 v115, v115, v112
        v_cmp_le_u32_e32 vcc_lo, 15, v1
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v116, 0, v113, vcc_lo
        v_add_f32 v114, v114, v116
        v_add_f32 v115, v115, v113
        v_add_u32 v235, s34, v235
        v_add_u32 v236, s34, v236
        ds_store_b32 v235, v114 offset:64576
        ds_store_b32 v235, v73 offset:64768
        v_mul_f32 v116, 0x3fb8aa3b, v114
        v_exp_f32 v116, v116
        ds_store_b32 v235, v116 offset:64640
        v_sub_f32 v116, v115, v114
        v_mul_f32 v116, 0x3fb8aa3b, v116
        v_exp_f32 v116, v116
        ds_store_b32 v235, v116 offset:64704
        v_mul_f32 v116, 0x3fb8aa3b, v115
        v_exp_f32 v116, v116
        ds_store_b32 v236, v116 offset:64832
        s_mov_b32 exec_lo, -1
.Lstaged_first:
.Lchunk:
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        // the keys transposed, KT[key][token], from the halves staged before the barrier
        ds_store_b16 v226, v40 offset:50176
        ds_store_b16_d16_hi v226, v40 offset:50208
        ds_store_b16 v226, v41 offset:50240
        ds_store_b16_d16_hi v226, v41 offset:50272
        ds_store_b16 v226, v42 offset:50304
        ds_store_b16_d16_hi v226, v42 offset:50336
        ds_store_b16 v226, v43 offset:50368
        ds_store_b16_d16_hi v226, v43 offset:50400
        ds_store_b16 v226, v44 offset:54272
        ds_store_b16_d16_hi v226, v44 offset:54304
        ds_store_b16 v226, v45 offset:54336
        ds_store_b16_d16_hi v226, v45 offset:54368
        ds_store_b16 v226, v46 offset:54400
        ds_store_b16_d16_hi v226, v46 offset:54432
        ds_store_b16 v226, v47 offset:54464
        ds_store_b16_d16_hi v226, v47 offset:54496
        // the next chunk's keys, queries and coefficients, in flight across this one
        s_add_u32 s44, s33, 16
        s_wait_alu 0xfffe
        v_add_u32 v234, s44, v2
        v_min_u32 v234, s23, v234
        v_mul_lo_u32 v234, s30, v234
        v_add_u32 v234, v227, v234
        v_lshlrev_b32 v234, 2, v234
        global_load_dwordx4 v[56:59], v234, s[12:13] offset:0
        global_load_dwordx4 v[60:63], v234, s[12:13] offset:16
        global_load_dwordx4 v[64:67], v234, s[8:9] offset:0
        global_load_dwordx4 v[68:71], v234, s[8:9] offset:16
        v_add_u32 v235, s44, v1
        v_min_u32 v235, s23, v235
        v_mul_lo_u32 v235, s32, v235
        v_add_u32 v235, s20, v235
        v_lshlrev_b32 v235, 2, v235
        global_load_dword v72, v235, s[16:17]
        global_load_dword v73, v235, s[18:19]
        v_add_u32 v237, s34, v233
        s_cmp_lt_u32 s40, 4
        s_cbranch_scc0 .Lgrams
        // waves 0-3: K Sᵀ and Q Sᵀ over value tile w
        v_mov_b32 v82, 0
        v_mov_b32 v83, 0
        v_mov_b32 v84, 0
        v_mov_b32 v85, 0
        v_mov_b32 v86, 0
        v_mov_b32 v87, 0
        v_mov_b32 v88, 0
        v_mov_b32 v89, 0
        v_mov_b32 v90, 0
        v_mov_b32 v91, 0
        v_mov_b32 v92, 0
        v_mov_b32 v93, 0
        v_mov_b32 v94, 0
        v_mov_b32 v95, 0
        v_mov_b32 v96, 0
        v_mov_b32 v97, 0
        ds_load_b128 v[98:101], v223 offset:0
        ds_load_b128 v[102:105], v223 offset:4352
        ds_load_b128 v[106:109], v223 offset:8704
        ds_load_b128 v[110:113], v223 offset:13056
        v_xor_b32 v234, 0, v232
        v_add_u32 v234, v225, v234
        ds_load_b128 v[114:117], v234
        ds_load_b128 v[118:121], v234 offset:16384
        ds_load_b128 v[122:125], v223 offset:32
        ds_load_b128 v[126:129], v223 offset:4384
        ds_load_b128 v[130:133], v223 offset:8736
        ds_load_b128 v[134:137], v223 offset:13088
        v_xor_b32 v234, 32, v232
        v_add_u32 v234, v225, v234
        ds_load_b128 v[138:141], v234
        ds_load_b128 v[142:145], v234 offset:16384
        s_wait_dscnt 0x6
        v_wmma_f32_16x16x16_bf16 v[82:89], v[102:105], v[114:117], v[82:89]
        v_wmma_f32_16x16x16_bf16 v[90:97], v[110:113], v[114:117], v[90:97]
        v_wmma_f32_16x16x16_bf16 v[82:89], v[98:101], v[118:121], v[82:89]
        v_wmma_f32_16x16x16_bf16 v[90:97], v[106:109], v[118:121], v[90:97]
        v_wmma_f32_16x16x16_bf16 v[82:89], v[98:101], v[114:117], v[82:89]
        v_wmma_f32_16x16x16_bf16 v[90:97], v[106:109], v[114:117], v[90:97]
        ds_load_b128 v[98:101], v223 offset:64
        ds_load_b128 v[102:105], v223 offset:4416
        ds_load_b128 v[106:109], v223 offset:8768
        ds_load_b128 v[110:113], v223 offset:13120
        v_xor_b32 v234, 64, v232
        v_add_u32 v234, v225, v234
        ds_load_b128 v[114:117], v234
        ds_load_b128 v[118:121], v234 offset:16384
        s_wait_dscnt 0x6
        v_wmma_f32_16x16x16_bf16 v[82:89], v[126:129], v[138:141], v[82:89]
        v_wmma_f32_16x16x16_bf16 v[90:97], v[134:137], v[138:141], v[90:97]
        v_wmma_f32_16x16x16_bf16 v[82:89], v[122:125], v[142:145], v[82:89]
        v_wmma_f32_16x16x16_bf16 v[90:97], v[130:133], v[142:145], v[90:97]
        v_wmma_f32_16x16x16_bf16 v[82:89], v[122:125], v[138:141], v[82:89]
        v_wmma_f32_16x16x16_bf16 v[90:97], v[130:133], v[138:141], v[90:97]
        ds_load_b128 v[122:125], v223 offset:96
        ds_load_b128 v[126:129], v223 offset:4448
        ds_load_b128 v[130:133], v223 offset:8800
        ds_load_b128 v[134:137], v223 offset:13152
        v_xor_b32 v234, 96, v232
        v_add_u32 v234, v225, v234
        ds_load_b128 v[138:141], v234
        ds_load_b128 v[142:145], v234 offset:16384
        s_wait_dscnt 0x6
        v_wmma_f32_16x16x16_bf16 v[82:89], v[102:105], v[114:117], v[82:89]
        v_wmma_f32_16x16x16_bf16 v[90:97], v[110:113], v[114:117], v[90:97]
        v_wmma_f32_16x16x16_bf16 v[82:89], v[98:101], v[118:121], v[82:89]
        v_wmma_f32_16x16x16_bf16 v[90:97], v[106:109], v[118:121], v[90:97]
        v_wmma_f32_16x16x16_bf16 v[82:89], v[98:101], v[114:117], v[82:89]
        v_wmma_f32_16x16x16_bf16 v[90:97], v[106:109], v[114:117], v[90:97]
        ds_load_b128 v[98:101], v223 offset:128
        ds_load_b128 v[102:105], v223 offset:4480
        ds_load_b128 v[106:109], v223 offset:8832
        ds_load_b128 v[110:113], v223 offset:13184
        v_xor_b32 v234, 128, v232
        v_add_u32 v234, v225, v234
        ds_load_b128 v[114:117], v234
        ds_load_b128 v[118:121], v234 offset:16384
        s_wait_dscnt 0x6
        v_wmma_f32_16x16x16_bf16 v[82:89], v[126:129], v[138:141], v[82:89]
        v_wmma_f32_16x16x16_bf16 v[90:97], v[134:137], v[138:141], v[90:97]
        v_wmma_f32_16x16x16_bf16 v[82:89], v[122:125], v[142:145], v[82:89]
        v_wmma_f32_16x16x16_bf16 v[90:97], v[130:133], v[142:145], v[90:97]
        v_wmma_f32_16x16x16_bf16 v[82:89], v[122:125], v[138:141], v[82:89]
        v_wmma_f32_16x16x16_bf16 v[90:97], v[130:133], v[138:141], v[90:97]
        ds_load_b128 v[122:125], v223 offset:160
        ds_load_b128 v[126:129], v223 offset:4512
        ds_load_b128 v[130:133], v223 offset:8864
        ds_load_b128 v[134:137], v223 offset:13216
        v_xor_b32 v234, 160, v232
        v_add_u32 v234, v225, v234
        ds_load_b128 v[138:141], v234
        ds_load_b128 v[142:145], v234 offset:16384
        s_wait_dscnt 0x6
        v_wmma_f32_16x16x16_bf16 v[82:89], v[102:105], v[114:117], v[82:89]
        v_wmma_f32_16x16x16_bf16 v[90:97], v[110:113], v[114:117], v[90:97]
        v_wmma_f32_16x16x16_bf16 v[82:89], v[98:101], v[118:121], v[82:89]
        v_wmma_f32_16x16x16_bf16 v[90:97], v[106:109], v[118:121], v[90:97]
        v_wmma_f32_16x16x16_bf16 v[82:89], v[98:101], v[114:117], v[82:89]
        v_wmma_f32_16x16x16_bf16 v[90:97], v[106:109], v[114:117], v[90:97]
        ds_load_b128 v[98:101], v223 offset:192
        ds_load_b128 v[102:105], v223 offset:4544
        ds_load_b128 v[106:109], v223 offset:8896
        ds_load_b128 v[110:113], v223 offset:13248
        v_xor_b32 v234, 192, v232
        v_add_u32 v234, v225, v234
        ds_load_b128 v[114:117], v234
        ds_load_b128 v[118:121], v234 offset:16384
        s_wait_dscnt 0x6
        v_wmma_f32_16x16x16_bf16 v[82:89], v[126:129], v[138:141], v[82:89]
        v_wmma_f32_16x16x16_bf16 v[90:97], v[134:137], v[138:141], v[90:97]
        v_wmma_f32_16x16x16_bf16 v[82:89], v[122:125], v[142:145], v[82:89]
        v_wmma_f32_16x16x16_bf16 v[90:97], v[130:133], v[142:145], v[90:97]
        v_wmma_f32_16x16x16_bf16 v[82:89], v[122:125], v[138:141], v[82:89]
        v_wmma_f32_16x16x16_bf16 v[90:97], v[130:133], v[138:141], v[90:97]
        ds_load_b128 v[122:125], v223 offset:224
        ds_load_b128 v[126:129], v223 offset:4576
        ds_load_b128 v[130:133], v223 offset:8928
        ds_load_b128 v[134:137], v223 offset:13280
        v_xor_b32 v234, 224, v232
        v_add_u32 v234, v225, v234
        ds_load_b128 v[138:141], v234
        ds_load_b128 v[142:145], v234 offset:16384
        s_wait_dscnt 0x6
        v_wmma_f32_16x16x16_bf16 v[82:89], v[102:105], v[114:117], v[82:89]
        v_wmma_f32_16x16x16_bf16 v[90:97], v[110:113], v[114:117], v[90:97]
        v_wmma_f32_16x16x16_bf16 v[82:89], v[98:101], v[118:121], v[82:89]
        v_wmma_f32_16x16x16_bf16 v[90:97], v[106:109], v[118:121], v[90:97]
        v_wmma_f32_16x16x16_bf16 v[82:89], v[98:101], v[114:117], v[82:89]
        v_wmma_f32_16x16x16_bf16 v[90:97], v[106:109], v[114:117], v[90:97]
        s_wait_dscnt 0x0
        v_wmma_f32_16x16x16_bf16 v[82:89], v[126:129], v[138:141], v[82:89]
        v_wmma_f32_16x16x16_bf16 v[90:97], v[134:137], v[138:141], v[90:97]
        v_wmma_f32_16x16x16_bf16 v[82:89], v[122:125], v[142:145], v[82:89]
        v_wmma_f32_16x16x16_bf16 v[90:97], v[130:133], v[142:145], v[90:97]
        v_wmma_f32_16x16x16_bf16 v[82:89], v[122:125], v[138:141], v[82:89]
        v_wmma_f32_16x16x16_bf16 v[90:97], v[130:133], v[138:141], v[90:97]
        // R = V - e^{c} (K Sᵀ) and the output's e^{c} (Q Sᵀ), this lane's tokens 8h + e
        ds_load_b128 v[194:197], v237 offset:64640
        ds_load_b128 v[198:201], v237 offset:64656
        ds_load_b128 v[202:205], v237 offset:64704
        ds_load_b128 v[206:209], v237 offset:64720
        ds_load_b128 v[210:213], v237 offset:64768
        ds_load_b128 v[214:217], v237 offset:64784
        s_wait_dscnt 0x0
        s_wait_loadcnt 0x6
        s_nop 7
        v_fma_f32 v82, -v194, v82, v74
        v_mul_f32 v90, v194, v90
        v_fma_f32 v83, -v195, v83, v75
        v_mul_f32 v91, v195, v91
        v_fma_f32 v84, -v196, v84, v76
        v_mul_f32 v92, v196, v92
        v_fma_f32 v85, -v197, v85, v77
        v_mul_f32 v93, v197, v93
        v_fma_f32 v86, -v198, v86, v78
        v_mul_f32 v94, v198, v94
        v_fma_f32 v87, -v199, v87, v79
        v_mul_f32 v95, v199, v95
        v_fma_f32 v88, -v200, v88, v80
        v_mul_f32 v96, v200, v96
        v_fma_f32 v89, -v201, v89, v81
        v_mul_f32 v97, v201, v97
        v_add_u32 v235, s44, v231
        v_add_u32 v234, 0, v235
        v_min_u32 v234, s23, v234
        v_mul_lo_u32 v234, s30, v234
        v_add_u32 v234, v228, v234
        v_lshlrev_b32 v234, 2, v234
        global_load_dword v74, v234, s[14:15]
        v_add_u32 v234, 1, v235
        v_min_u32 v234, s23, v234
        v_mul_lo_u32 v234, s30, v234
        v_add_u32 v234, v228, v234
        v_lshlrev_b32 v234, 2, v234
        global_load_dword v75, v234, s[14:15]
        v_add_u32 v234, 2, v235
        v_min_u32 v234, s23, v234
        v_mul_lo_u32 v234, s30, v234
        v_add_u32 v234, v228, v234
        v_lshlrev_b32 v234, 2, v234
        global_load_dword v76, v234, s[14:15]
        v_add_u32 v234, 3, v235
        v_min_u32 v234, s23, v234
        v_mul_lo_u32 v234, s30, v234
        v_add_u32 v234, v228, v234
        v_lshlrev_b32 v234, 2, v234
        global_load_dword v77, v234, s[14:15]
        v_add_u32 v234, 4, v235
        v_min_u32 v234, s23, v234
        v_mul_lo_u32 v234, s30, v234
        v_add_u32 v234, v228, v234
        v_lshlrev_b32 v234, 2, v234
        global_load_dword v78, v234, s[14:15]
        v_add_u32 v234, 5, v235
        v_min_u32 v234, s23, v234
        v_mul_lo_u32 v234, s30, v234
        v_add_u32 v234, v228, v234
        v_lshlrev_b32 v234, 2, v234
        global_load_dword v79, v234, s[14:15]
        v_add_u32 v234, 6, v235
        v_min_u32 v234, s23, v234
        v_mul_lo_u32 v234, s30, v234
        v_add_u32 v234, v228, v234
        v_lshlrev_b32 v234, 2, v234
        global_load_dword v80, v234, s[14:15]
        v_add_u32 v234, 7, v235
        v_min_u32 v234, s23, v234
        v_mul_lo_u32 v234, s30, v234
        v_add_u32 v234, v228, v234
        v_lshlrev_b32 v234, 2, v234
        global_load_dword v81, v234, s[14:15]
        s_branch .Lprojected
.Lgrams:
        v_add_u32 v235, s44, v231
        v_add_u32 v234, 0, v235
        v_min_u32 v234, s23, v234
        v_mul_lo_u32 v234, s30, v234
        v_add_u32 v234, v228, v234
        v_lshlrev_b32 v234, 2, v234
        global_load_dword v74, v234, s[14:15]
        v_add_u32 v234, 1, v235
        v_min_u32 v234, s23, v234
        v_mul_lo_u32 v234, s30, v234
        v_add_u32 v234, v228, v234
        v_lshlrev_b32 v234, 2, v234
        global_load_dword v75, v234, s[14:15]
        v_add_u32 v234, 2, v235
        v_min_u32 v234, s23, v234
        v_mul_lo_u32 v234, s30, v234
        v_add_u32 v234, v228, v234
        v_lshlrev_b32 v234, 2, v234
        global_load_dword v76, v234, s[14:15]
        v_add_u32 v234, 3, v235
        v_min_u32 v234, s23, v234
        v_mul_lo_u32 v234, s30, v234
        v_add_u32 v234, v228, v234
        v_lshlrev_b32 v234, 2, v234
        global_load_dword v77, v234, s[14:15]
        v_add_u32 v234, 4, v235
        v_min_u32 v234, s23, v234
        v_mul_lo_u32 v234, s30, v234
        v_add_u32 v234, v228, v234
        v_lshlrev_b32 v234, 2, v234
        global_load_dword v78, v234, s[14:15]
        v_add_u32 v234, 5, v235
        v_min_u32 v234, s23, v234
        v_mul_lo_u32 v234, s30, v234
        v_add_u32 v234, v228, v234
        v_lshlrev_b32 v234, 2, v234
        global_load_dword v79, v234, s[14:15]
        v_add_u32 v234, 6, v235
        v_min_u32 v234, s23, v234
        v_mul_lo_u32 v234, s30, v234
        v_add_u32 v234, v228, v234
        v_lshlrev_b32 v234, 2, v234
        global_load_dword v80, v234, s[14:15]
        v_add_u32 v234, 7, v235
        v_min_u32 v234, s23, v234
        v_mul_lo_u32 v234, s30, v234
        v_add_u32 v234, v228, v234
        v_lshlrev_b32 v234, 2, v234
        global_load_dword v81, v234, s[14:15]
        s_cmp_lt_u32 s40, 6
        s_cbranch_scc1 .Lprojected
        // wave 6: K Kᵀ into LF; wave 7: Q Kᵀ into PF
        v_mov_b32 v82, 0
        v_mov_b32 v83, 0
        v_mov_b32 v84, 0
        v_mov_b32 v85, 0
        v_mov_b32 v86, 0
        v_mov_b32 v87, 0
        v_mov_b32 v88, 0
        v_mov_b32 v89, 0
        s_cmp_eq_u32 s40, 6
        s_cbranch_scc0 .Lquery_gram
.Lkey_gram:
        ds_load_b128 v[98:101], v223 offset:0
        ds_load_b128 v[102:105], v223 offset:4352
        ds_load_b128 v[106:109], v223 offset:0
        ds_load_b128 v[110:113], v223 offset:4352
        s_wait_dscnt 0x0
        v_wmma_f32_16x16x16_bf16 v[82:89], v[102:105], v[106:109], v[82:89]
        v_wmma_f32_16x16x16_bf16 v[82:89], v[98:101], v[110:113], v[82:89]
        v_wmma_f32_16x16x16_bf16 v[82:89], v[98:101], v[106:109], v[82:89]
        ds_load_b128 v[98:101], v223 offset:32
        ds_load_b128 v[102:105], v223 offset:4384
        ds_load_b128 v[106:109], v223 offset:32
        ds_load_b128 v[110:113], v223 offset:4384
        s_wait_dscnt 0x0
        v_wmma_f32_16x16x16_bf16 v[82:89], v[102:105], v[106:109], v[82:89]
        v_wmma_f32_16x16x16_bf16 v[82:89], v[98:101], v[110:113], v[82:89]
        v_wmma_f32_16x16x16_bf16 v[82:89], v[98:101], v[106:109], v[82:89]
        ds_load_b128 v[98:101], v223 offset:64
        ds_load_b128 v[102:105], v223 offset:4416
        ds_load_b128 v[106:109], v223 offset:64
        ds_load_b128 v[110:113], v223 offset:4416
        s_wait_dscnt 0x0
        v_wmma_f32_16x16x16_bf16 v[82:89], v[102:105], v[106:109], v[82:89]
        v_wmma_f32_16x16x16_bf16 v[82:89], v[98:101], v[110:113], v[82:89]
        v_wmma_f32_16x16x16_bf16 v[82:89], v[98:101], v[106:109], v[82:89]
        ds_load_b128 v[98:101], v223 offset:96
        ds_load_b128 v[102:105], v223 offset:4448
        ds_load_b128 v[106:109], v223 offset:96
        ds_load_b128 v[110:113], v223 offset:4448
        s_wait_dscnt 0x0
        v_wmma_f32_16x16x16_bf16 v[82:89], v[102:105], v[106:109], v[82:89]
        v_wmma_f32_16x16x16_bf16 v[82:89], v[98:101], v[110:113], v[82:89]
        v_wmma_f32_16x16x16_bf16 v[82:89], v[98:101], v[106:109], v[82:89]
        ds_load_b128 v[98:101], v223 offset:128
        ds_load_b128 v[102:105], v223 offset:4480
        ds_load_b128 v[106:109], v223 offset:128
        ds_load_b128 v[110:113], v223 offset:4480
        s_wait_dscnt 0x0
        v_wmma_f32_16x16x16_bf16 v[82:89], v[102:105], v[106:109], v[82:89]
        v_wmma_f32_16x16x16_bf16 v[82:89], v[98:101], v[110:113], v[82:89]
        v_wmma_f32_16x16x16_bf16 v[82:89], v[98:101], v[106:109], v[82:89]
        ds_load_b128 v[98:101], v223 offset:160
        ds_load_b128 v[102:105], v223 offset:4512
        ds_load_b128 v[106:109], v223 offset:160
        ds_load_b128 v[110:113], v223 offset:4512
        s_wait_dscnt 0x0
        v_wmma_f32_16x16x16_bf16 v[82:89], v[102:105], v[106:109], v[82:89]
        v_wmma_f32_16x16x16_bf16 v[82:89], v[98:101], v[110:113], v[82:89]
        v_wmma_f32_16x16x16_bf16 v[82:89], v[98:101], v[106:109], v[82:89]
        ds_load_b128 v[98:101], v223 offset:192
        ds_load_b128 v[102:105], v223 offset:4544
        ds_load_b128 v[106:109], v223 offset:192
        ds_load_b128 v[110:113], v223 offset:4544
        s_wait_dscnt 0x0
        v_wmma_f32_16x16x16_bf16 v[82:89], v[102:105], v[106:109], v[82:89]
        v_wmma_f32_16x16x16_bf16 v[82:89], v[98:101], v[110:113], v[82:89]
        v_wmma_f32_16x16x16_bf16 v[82:89], v[98:101], v[106:109], v[82:89]
        ds_load_b128 v[98:101], v223 offset:224
        ds_load_b128 v[102:105], v223 offset:4576
        ds_load_b128 v[106:109], v223 offset:224
        ds_load_b128 v[110:113], v223 offset:4576
        s_wait_dscnt 0x0
        v_wmma_f32_16x16x16_bf16 v[82:89], v[102:105], v[106:109], v[82:89]
        v_wmma_f32_16x16x16_bf16 v[82:89], v[98:101], v[110:113], v[82:89]
        v_wmma_f32_16x16x16_bf16 v[82:89], v[98:101], v[106:109], v[82:89]
        // decayed by e^{c_t - c_s} and masked to s < t (keys) or s ≤ t (queries)
        ds_load_b128 v[122:125], v237 offset:64576
        ds_load_b128 v[126:129], v237 offset:64592
        v_lshlrev_b32 v234, 2, v2
        v_add_u32 v234, s34, v234
        ds_load_b32 v130, v234 offset:64576
        s_wait_dscnt 0x0
        s_nop 7
        v_sub_f32 v235, v122, v130
        v_mul_f32 v235, 0x3fb8aa3b, v235
        v_exp_f32 v235, v235
        v_mul_f32 v82, v235, v82
        v_add_u32 v236, 0, v231
        v_cmp_lt_u32_e32 vcc_lo, v2, v236
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v82, 0, v82, vcc_lo
        v_sub_f32 v235, v123, v130
        v_mul_f32 v235, 0x3fb8aa3b, v235
        v_exp_f32 v235, v235
        v_mul_f32 v83, v235, v83
        v_add_u32 v236, 1, v231
        v_cmp_lt_u32_e32 vcc_lo, v2, v236
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v83, 0, v83, vcc_lo
        v_sub_f32 v235, v124, v130
        v_mul_f32 v235, 0x3fb8aa3b, v235
        v_exp_f32 v235, v235
        v_mul_f32 v84, v235, v84
        v_add_u32 v236, 2, v231
        v_cmp_lt_u32_e32 vcc_lo, v2, v236
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v84, 0, v84, vcc_lo
        v_sub_f32 v235, v125, v130
        v_mul_f32 v235, 0x3fb8aa3b, v235
        v_exp_f32 v235, v235
        v_mul_f32 v85, v235, v85
        v_add_u32 v236, 3, v231
        v_cmp_lt_u32_e32 vcc_lo, v2, v236
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v85, 0, v85, vcc_lo
        v_sub_f32 v235, v126, v130
        v_mul_f32 v235, 0x3fb8aa3b, v235
        v_exp_f32 v235, v235
        v_mul_f32 v86, v235, v86
        v_add_u32 v236, 4, v231
        v_cmp_lt_u32_e32 vcc_lo, v2, v236
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v86, 0, v86, vcc_lo
        v_sub_f32 v235, v127, v130
        v_mul_f32 v235, 0x3fb8aa3b, v235
        v_exp_f32 v235, v235
        v_mul_f32 v87, v235, v87
        v_add_u32 v236, 5, v231
        v_cmp_lt_u32_e32 vcc_lo, v2, v236
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v87, 0, v87, vcc_lo
        v_sub_f32 v235, v128, v130
        v_mul_f32 v235, 0x3fb8aa3b, v235
        v_exp_f32 v235, v235
        v_mul_f32 v88, v235, v88
        v_add_u32 v236, 6, v231
        v_cmp_lt_u32_e32 vcc_lo, v2, v236
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v88, 0, v88, vcc_lo
        v_sub_f32 v235, v129, v130
        v_mul_f32 v235, 0x3fb8aa3b, v235
        v_exp_f32 v235, v235
        v_mul_f32 v89, v235, v89
        v_add_u32 v236, 7, v231
        v_cmp_lt_u32_e32 vcc_lo, v2, v236
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v89, 0, v89, vcc_lo
        v_lshlrev_b32 v234, 9, v3
        v_lshlrev_b32 v235, 2, v2
        v_add_u32 v234, v234, v235
        ds_store_b32 v234, v82 offset:62464
        ds_store_b32 v234, v83 offset:62528
        ds_store_b32 v234, v84 offset:62592
        ds_store_b32 v234, v85 offset:62656
        ds_store_b32 v234, v86 offset:62720
        ds_store_b32 v234, v87 offset:62784
        ds_store_b32 v234, v88 offset:62848
        ds_store_b32 v234, v89 offset:62912
        s_branch .Lprojected
.Lquery_gram:
        ds_load_b128 v[98:101], v223 offset:8704
        ds_load_b128 v[102:105], v223 offset:13056
        ds_load_b128 v[106:109], v223 offset:0
        ds_load_b128 v[110:113], v223 offset:4352
        s_wait_dscnt 0x0
        v_wmma_f32_16x16x16_bf16 v[82:89], v[102:105], v[106:109], v[82:89]
        v_wmma_f32_16x16x16_bf16 v[82:89], v[98:101], v[110:113], v[82:89]
        v_wmma_f32_16x16x16_bf16 v[82:89], v[98:101], v[106:109], v[82:89]
        ds_load_b128 v[98:101], v223 offset:8736
        ds_load_b128 v[102:105], v223 offset:13088
        ds_load_b128 v[106:109], v223 offset:32
        ds_load_b128 v[110:113], v223 offset:4384
        s_wait_dscnt 0x0
        v_wmma_f32_16x16x16_bf16 v[82:89], v[102:105], v[106:109], v[82:89]
        v_wmma_f32_16x16x16_bf16 v[82:89], v[98:101], v[110:113], v[82:89]
        v_wmma_f32_16x16x16_bf16 v[82:89], v[98:101], v[106:109], v[82:89]
        ds_load_b128 v[98:101], v223 offset:8768
        ds_load_b128 v[102:105], v223 offset:13120
        ds_load_b128 v[106:109], v223 offset:64
        ds_load_b128 v[110:113], v223 offset:4416
        s_wait_dscnt 0x0
        v_wmma_f32_16x16x16_bf16 v[82:89], v[102:105], v[106:109], v[82:89]
        v_wmma_f32_16x16x16_bf16 v[82:89], v[98:101], v[110:113], v[82:89]
        v_wmma_f32_16x16x16_bf16 v[82:89], v[98:101], v[106:109], v[82:89]
        ds_load_b128 v[98:101], v223 offset:8800
        ds_load_b128 v[102:105], v223 offset:13152
        ds_load_b128 v[106:109], v223 offset:96
        ds_load_b128 v[110:113], v223 offset:4448
        s_wait_dscnt 0x0
        v_wmma_f32_16x16x16_bf16 v[82:89], v[102:105], v[106:109], v[82:89]
        v_wmma_f32_16x16x16_bf16 v[82:89], v[98:101], v[110:113], v[82:89]
        v_wmma_f32_16x16x16_bf16 v[82:89], v[98:101], v[106:109], v[82:89]
        ds_load_b128 v[98:101], v223 offset:8832
        ds_load_b128 v[102:105], v223 offset:13184
        ds_load_b128 v[106:109], v223 offset:128
        ds_load_b128 v[110:113], v223 offset:4480
        s_wait_dscnt 0x0
        v_wmma_f32_16x16x16_bf16 v[82:89], v[102:105], v[106:109], v[82:89]
        v_wmma_f32_16x16x16_bf16 v[82:89], v[98:101], v[110:113], v[82:89]
        v_wmma_f32_16x16x16_bf16 v[82:89], v[98:101], v[106:109], v[82:89]
        ds_load_b128 v[98:101], v223 offset:8864
        ds_load_b128 v[102:105], v223 offset:13216
        ds_load_b128 v[106:109], v223 offset:160
        ds_load_b128 v[110:113], v223 offset:4512
        s_wait_dscnt 0x0
        v_wmma_f32_16x16x16_bf16 v[82:89], v[102:105], v[106:109], v[82:89]
        v_wmma_f32_16x16x16_bf16 v[82:89], v[98:101], v[110:113], v[82:89]
        v_wmma_f32_16x16x16_bf16 v[82:89], v[98:101], v[106:109], v[82:89]
        ds_load_b128 v[98:101], v223 offset:8896
        ds_load_b128 v[102:105], v223 offset:13248
        ds_load_b128 v[106:109], v223 offset:192
        ds_load_b128 v[110:113], v223 offset:4544
        s_wait_dscnt 0x0
        v_wmma_f32_16x16x16_bf16 v[82:89], v[102:105], v[106:109], v[82:89]
        v_wmma_f32_16x16x16_bf16 v[82:89], v[98:101], v[110:113], v[82:89]
        v_wmma_f32_16x16x16_bf16 v[82:89], v[98:101], v[106:109], v[82:89]
        ds_load_b128 v[98:101], v223 offset:8928
        ds_load_b128 v[102:105], v223 offset:13280
        ds_load_b128 v[106:109], v223 offset:224
        ds_load_b128 v[110:113], v223 offset:4576
        s_wait_dscnt 0x0
        v_wmma_f32_16x16x16_bf16 v[82:89], v[102:105], v[106:109], v[82:89]
        v_wmma_f32_16x16x16_bf16 v[82:89], v[98:101], v[110:113], v[82:89]
        v_wmma_f32_16x16x16_bf16 v[82:89], v[98:101], v[106:109], v[82:89]
        // decayed by e^{c_t - c_s} and masked to s < t (keys) or s ≤ t (queries)
        ds_load_b128 v[122:125], v237 offset:64576
        ds_load_b128 v[126:129], v237 offset:64592
        v_lshlrev_b32 v234, 2, v2
        v_add_u32 v234, s34, v234
        ds_load_b32 v130, v234 offset:64576
        s_wait_dscnt 0x0
        s_nop 7
        v_sub_f32 v235, v122, v130
        v_mul_f32 v235, 0x3fb8aa3b, v235
        v_exp_f32 v235, v235
        v_mul_f32 v82, v235, v82
        v_add_u32 v236, 0, v231
        v_cmp_le_u32_e32 vcc_lo, v2, v236
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v82, 0, v82, vcc_lo
        v_sub_f32 v235, v123, v130
        v_mul_f32 v235, 0x3fb8aa3b, v235
        v_exp_f32 v235, v235
        v_mul_f32 v83, v235, v83
        v_add_u32 v236, 1, v231
        v_cmp_le_u32_e32 vcc_lo, v2, v236
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v83, 0, v83, vcc_lo
        v_sub_f32 v235, v124, v130
        v_mul_f32 v235, 0x3fb8aa3b, v235
        v_exp_f32 v235, v235
        v_mul_f32 v84, v235, v84
        v_add_u32 v236, 2, v231
        v_cmp_le_u32_e32 vcc_lo, v2, v236
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v84, 0, v84, vcc_lo
        v_sub_f32 v235, v125, v130
        v_mul_f32 v235, 0x3fb8aa3b, v235
        v_exp_f32 v235, v235
        v_mul_f32 v85, v235, v85
        v_add_u32 v236, 3, v231
        v_cmp_le_u32_e32 vcc_lo, v2, v236
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v85, 0, v85, vcc_lo
        v_sub_f32 v235, v126, v130
        v_mul_f32 v235, 0x3fb8aa3b, v235
        v_exp_f32 v235, v235
        v_mul_f32 v86, v235, v86
        v_add_u32 v236, 4, v231
        v_cmp_le_u32_e32 vcc_lo, v2, v236
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v86, 0, v86, vcc_lo
        v_sub_f32 v235, v127, v130
        v_mul_f32 v235, 0x3fb8aa3b, v235
        v_exp_f32 v235, v235
        v_mul_f32 v87, v235, v87
        v_add_u32 v236, 5, v231
        v_cmp_le_u32_e32 vcc_lo, v2, v236
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v87, 0, v87, vcc_lo
        v_sub_f32 v235, v128, v130
        v_mul_f32 v235, 0x3fb8aa3b, v235
        v_exp_f32 v235, v235
        v_mul_f32 v88, v235, v88
        v_add_u32 v236, 6, v231
        v_cmp_le_u32_e32 vcc_lo, v2, v236
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v88, 0, v88, vcc_lo
        v_sub_f32 v235, v129, v130
        v_mul_f32 v235, 0x3fb8aa3b, v235
        v_exp_f32 v235, v235
        v_mul_f32 v89, v235, v89
        v_add_u32 v236, 7, v231
        v_cmp_le_u32_e32 vcc_lo, v2, v236
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v89, 0, v89, vcc_lo
        v_lshlrev_b32 v234, 9, v3
        v_lshlrev_b32 v235, 2, v2
        v_add_u32 v234, v234, v235
        ds_store_b32 v234, v82 offset:63488
        ds_store_b32 v234, v83 offset:63552
        ds_store_b32 v234, v84 offset:63616
        ds_store_b32 v234, v85 offset:63680
        ds_store_b32 v234, v86 offset:63744
        ds_store_b32 v234, v87 offset:63808
        ds_store_b32 v234, v88 offset:63872
        ds_store_b32 v234, v89 offset:63936
.Lprojected:
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        s_cmp_lt_u32 s40, 4
        s_cbranch_scc0 .Lsolved
        // waves 0-3: lane (h, r) solves value r of tile w for tokens 8h..8h+7; the lower
        // half first, then the upper half with the lower half's corrections
        v_mul_u32_u24 v234, 544, v3
        ds_load_b128 v[114:117], v234 offset:62464
        ds_load_b128 v[118:121], v234 offset:62480
        ds_load_b128 v[122:125], v234 offset:62528
        ds_load_b128 v[126:129], v234 offset:62544
        ds_load_b128 v[130:133], v234 offset:62592
        ds_load_b128 v[134:137], v234 offset:62608
        ds_load_b128 v[138:141], v234 offset:62656
        ds_load_b128 v[142:145], v234 offset:62672
        ds_load_b128 v[146:149], v234 offset:62720
        ds_load_b128 v[150:153], v234 offset:62736
        ds_load_b128 v[154:157], v234 offset:62784
        ds_load_b128 v[158:161], v234 offset:62800
        ds_load_b128 v[162:165], v234 offset:62848
        ds_load_b128 v[166:169], v234 offset:62864
        ds_load_b128 v[170:173], v234 offset:62912
        ds_load_b128 v[174:177], v234 offset:62928
        s_wait_dscnt 0x0
        v_mov_b32 v98, v82
        v_mul_f32 v98, v210, v98
        v_mov_b32 v99, v83
        v_fma_f32 v99, -v122, v98, v99
        v_mul_f32 v99, v211, v99
        v_mov_b32 v100, v84
        v_fma_f32 v100, -v130, v98, v100
        v_fma_f32 v100, -v131, v99, v100
        v_mul_f32 v100, v212, v100
        v_mov_b32 v101, v85
        v_fma_f32 v101, -v138, v98, v101
        v_fma_f32 v101, -v139, v99, v101
        v_fma_f32 v101, -v140, v100, v101
        v_mul_f32 v101, v213, v101
        v_mov_b32 v102, v86
        v_fma_f32 v102, -v146, v98, v102
        v_fma_f32 v102, -v147, v99, v102
        v_fma_f32 v102, -v148, v100, v102
        v_fma_f32 v102, -v149, v101, v102
        v_mul_f32 v102, v214, v102
        v_mov_b32 v103, v87
        v_fma_f32 v103, -v154, v98, v103
        v_fma_f32 v103, -v155, v99, v103
        v_fma_f32 v103, -v156, v100, v103
        v_fma_f32 v103, -v157, v101, v103
        v_fma_f32 v103, -v158, v102, v103
        v_mul_f32 v103, v215, v103
        v_mov_b32 v104, v88
        v_fma_f32 v104, -v162, v98, v104
        v_fma_f32 v104, -v163, v99, v104
        v_fma_f32 v104, -v164, v100, v104
        v_fma_f32 v104, -v165, v101, v104
        v_fma_f32 v104, -v166, v102, v104
        v_fma_f32 v104, -v167, v103, v104
        v_mul_f32 v104, v216, v104
        v_mov_b32 v105, v89
        v_fma_f32 v105, -v170, v98, v105
        v_fma_f32 v105, -v171, v99, v105
        v_fma_f32 v105, -v172, v100, v105
        v_fma_f32 v105, -v173, v101, v105
        v_fma_f32 v105, -v174, v102, v105
        v_fma_f32 v105, -v175, v103, v105
        v_fma_f32 v105, -v176, v104, v105
        v_mul_f32 v105, v217, v105
        v_permlanex16_b32 v106, v98, s46, s47
        v_permlanex16_b32 v107, v99, s46, s47
        v_permlanex16_b32 v108, v100, s46, s47
        v_permlanex16_b32 v109, v101, s46, s47
        v_permlanex16_b32 v110, v102, s46, s47
        v_permlanex16_b32 v111, v103, s46, s47
        v_permlanex16_b32 v112, v104, s46, s47
        v_permlanex16_b32 v113, v105, s46, s47
        v_mov_b32 v236, 0
        s_mov_b32 exec_lo, 0xffff0000
        ds_load_b128 v[178:181], v236 offset:62976
        ds_load_b128 v[182:185], v236 offset:62992
        s_wait_dscnt 0x0
        v_fma_f32 v82, -v178, v106, v82
        v_fma_f32 v82, -v179, v107, v82
        v_fma_f32 v82, -v180, v108, v82
        v_fma_f32 v82, -v181, v109, v82
        v_fma_f32 v82, -v182, v110, v82
        v_fma_f32 v82, -v183, v111, v82
        v_fma_f32 v82, -v184, v112, v82
        v_fma_f32 v82, -v185, v113, v82
        ds_load_b128 v[186:189], v236 offset:63040
        ds_load_b128 v[190:193], v236 offset:63056
        s_wait_dscnt 0x0
        v_fma_f32 v83, -v186, v106, v83
        v_fma_f32 v83, -v187, v107, v83
        v_fma_f32 v83, -v188, v108, v83
        v_fma_f32 v83, -v189, v109, v83
        v_fma_f32 v83, -v190, v110, v83
        v_fma_f32 v83, -v191, v111, v83
        v_fma_f32 v83, -v192, v112, v83
        v_fma_f32 v83, -v193, v113, v83
        ds_load_b128 v[178:181], v236 offset:63104
        ds_load_b128 v[182:185], v236 offset:63120
        s_wait_dscnt 0x0
        v_fma_f32 v84, -v178, v106, v84
        v_fma_f32 v84, -v179, v107, v84
        v_fma_f32 v84, -v180, v108, v84
        v_fma_f32 v84, -v181, v109, v84
        v_fma_f32 v84, -v182, v110, v84
        v_fma_f32 v84, -v183, v111, v84
        v_fma_f32 v84, -v184, v112, v84
        v_fma_f32 v84, -v185, v113, v84
        ds_load_b128 v[186:189], v236 offset:63168
        ds_load_b128 v[190:193], v236 offset:63184
        s_wait_dscnt 0x0
        v_fma_f32 v85, -v186, v106, v85
        v_fma_f32 v85, -v187, v107, v85
        v_fma_f32 v85, -v188, v108, v85
        v_fma_f32 v85, -v189, v109, v85
        v_fma_f32 v85, -v190, v110, v85
        v_fma_f32 v85, -v191, v111, v85
        v_fma_f32 v85, -v192, v112, v85
        v_fma_f32 v85, -v193, v113, v85
        ds_load_b128 v[178:181], v236 offset:63232
        ds_load_b128 v[182:185], v236 offset:63248
        s_wait_dscnt 0x0
        v_fma_f32 v86, -v178, v106, v86
        v_fma_f32 v86, -v179, v107, v86
        v_fma_f32 v86, -v180, v108, v86
        v_fma_f32 v86, -v181, v109, v86
        v_fma_f32 v86, -v182, v110, v86
        v_fma_f32 v86, -v183, v111, v86
        v_fma_f32 v86, -v184, v112, v86
        v_fma_f32 v86, -v185, v113, v86
        ds_load_b128 v[186:189], v236 offset:63296
        ds_load_b128 v[190:193], v236 offset:63312
        s_wait_dscnt 0x0
        v_fma_f32 v87, -v186, v106, v87
        v_fma_f32 v87, -v187, v107, v87
        v_fma_f32 v87, -v188, v108, v87
        v_fma_f32 v87, -v189, v109, v87
        v_fma_f32 v87, -v190, v110, v87
        v_fma_f32 v87, -v191, v111, v87
        v_fma_f32 v87, -v192, v112, v87
        v_fma_f32 v87, -v193, v113, v87
        ds_load_b128 v[178:181], v236 offset:63360
        ds_load_b128 v[182:185], v236 offset:63376
        s_wait_dscnt 0x0
        v_fma_f32 v88, -v178, v106, v88
        v_fma_f32 v88, -v179, v107, v88
        v_fma_f32 v88, -v180, v108, v88
        v_fma_f32 v88, -v181, v109, v88
        v_fma_f32 v88, -v182, v110, v88
        v_fma_f32 v88, -v183, v111, v88
        v_fma_f32 v88, -v184, v112, v88
        v_fma_f32 v88, -v185, v113, v88
        ds_load_b128 v[186:189], v236 offset:63424
        ds_load_b128 v[190:193], v236 offset:63440
        s_wait_dscnt 0x0
        v_fma_f32 v89, -v186, v106, v89
        v_fma_f32 v89, -v187, v107, v89
        v_fma_f32 v89, -v188, v108, v89
        v_fma_f32 v89, -v189, v109, v89
        v_fma_f32 v89, -v190, v110, v89
        v_fma_f32 v89, -v191, v111, v89
        v_fma_f32 v89, -v192, v112, v89
        v_fma_f32 v89, -v193, v113, v89
        s_mov_b32 exec_lo, -1
        s_mov_b32 exec_lo, 0xffff0000
        v_mov_b32 v98, v82
        v_mul_f32 v98, v210, v98
        v_mov_b32 v99, v83
        v_fma_f32 v99, -v122, v98, v99
        v_mul_f32 v99, v211, v99
        v_mov_b32 v100, v84
        v_fma_f32 v100, -v130, v98, v100
        v_fma_f32 v100, -v131, v99, v100
        v_mul_f32 v100, v212, v100
        v_mov_b32 v101, v85
        v_fma_f32 v101, -v138, v98, v101
        v_fma_f32 v101, -v139, v99, v101
        v_fma_f32 v101, -v140, v100, v101
        v_mul_f32 v101, v213, v101
        v_mov_b32 v102, v86
        v_fma_f32 v102, -v146, v98, v102
        v_fma_f32 v102, -v147, v99, v102
        v_fma_f32 v102, -v148, v100, v102
        v_fma_f32 v102, -v149, v101, v102
        v_mul_f32 v102, v214, v102
        v_mov_b32 v103, v87
        v_fma_f32 v103, -v154, v98, v103
        v_fma_f32 v103, -v155, v99, v103
        v_fma_f32 v103, -v156, v100, v103
        v_fma_f32 v103, -v157, v101, v103
        v_fma_f32 v103, -v158, v102, v103
        v_mul_f32 v103, v215, v103
        v_mov_b32 v104, v88
        v_fma_f32 v104, -v162, v98, v104
        v_fma_f32 v104, -v163, v99, v104
        v_fma_f32 v104, -v164, v100, v104
        v_fma_f32 v104, -v165, v101, v104
        v_fma_f32 v104, -v166, v102, v104
        v_fma_f32 v104, -v167, v103, v104
        v_mul_f32 v104, v216, v104
        v_mov_b32 v105, v89
        v_fma_f32 v105, -v170, v98, v105
        v_fma_f32 v105, -v171, v99, v105
        v_fma_f32 v105, -v172, v100, v105
        v_fma_f32 v105, -v173, v101, v105
        v_fma_f32 v105, -v174, v102, v105
        v_fma_f32 v105, -v175, v103, v105
        v_fma_f32 v105, -v176, v104, v105
        v_mul_f32 v105, v217, v105
        s_mov_b32 exec_lo, -1
        // O = e^{c} (Q Sᵀ) + M d
        v_mul_u32_u24 v234, 544, v3
        ds_load_b128 v[114:117], v234 offset:63488
        ds_load_b128 v[118:121], v234 offset:63504
        ds_load_b128 v[122:125], v234 offset:63552
        ds_load_b128 v[126:129], v234 offset:63568
        ds_load_b128 v[130:133], v234 offset:63616
        ds_load_b128 v[134:137], v234 offset:63632
        ds_load_b128 v[138:141], v234 offset:63680
        ds_load_b128 v[142:145], v234 offset:63696
        ds_load_b128 v[146:149], v234 offset:63744
        ds_load_b128 v[150:153], v234 offset:63760
        ds_load_b128 v[154:157], v234 offset:63808
        ds_load_b128 v[158:161], v234 offset:63824
        ds_load_b128 v[162:165], v234 offset:63872
        ds_load_b128 v[166:169], v234 offset:63888
        ds_load_b128 v[170:173], v234 offset:63936
        ds_load_b128 v[174:177], v234 offset:63952
        s_wait_dscnt 0x0
        v_fma_f32 v90, v114, v98, v90
        v_fma_f32 v91, v122, v98, v91
        v_fma_f32 v91, v123, v99, v91
        v_fma_f32 v92, v130, v98, v92
        v_fma_f32 v92, v131, v99, v92
        v_fma_f32 v92, v132, v100, v92
        v_fma_f32 v93, v138, v98, v93
        v_fma_f32 v93, v139, v99, v93
        v_fma_f32 v93, v140, v100, v93
        v_fma_f32 v93, v141, v101, v93
        v_fma_f32 v94, v146, v98, v94
        v_fma_f32 v94, v147, v99, v94
        v_fma_f32 v94, v148, v100, v94
        v_fma_f32 v94, v149, v101, v94
        v_fma_f32 v94, v150, v102, v94
        v_fma_f32 v95, v154, v98, v95
        v_fma_f32 v95, v155, v99, v95
        v_fma_f32 v95, v156, v100, v95
        v_fma_f32 v95, v157, v101, v95
        v_fma_f32 v95, v158, v102, v95
        v_fma_f32 v95, v159, v103, v95
        v_fma_f32 v96, v162, v98, v96
        v_fma_f32 v96, v163, v99, v96
        v_fma_f32 v96, v164, v100, v96
        v_fma_f32 v96, v165, v101, v96
        v_fma_f32 v96, v166, v102, v96
        v_fma_f32 v96, v167, v103, v96
        v_fma_f32 v96, v168, v104, v96
        v_fma_f32 v97, v170, v98, v97
        v_fma_f32 v97, v171, v99, v97
        v_fma_f32 v97, v172, v100, v97
        v_fma_f32 v97, v173, v101, v97
        v_fma_f32 v97, v174, v102, v97
        v_fma_f32 v97, v175, v103, v97
        v_fma_f32 v97, v176, v104, v97
        v_fma_f32 v97, v177, v105, v97
        v_mov_b32 v236, 0
        s_mov_b32 exec_lo, 0xffff0000
        ds_load_b128 v[178:181], v236 offset:64000
        ds_load_b128 v[182:185], v236 offset:64016
        s_wait_dscnt 0x0
        v_fma_f32 v90, v178, v106, v90
        v_fma_f32 v90, v179, v107, v90
        v_fma_f32 v90, v180, v108, v90
        v_fma_f32 v90, v181, v109, v90
        v_fma_f32 v90, v182, v110, v90
        v_fma_f32 v90, v183, v111, v90
        v_fma_f32 v90, v184, v112, v90
        v_fma_f32 v90, v185, v113, v90
        ds_load_b128 v[186:189], v236 offset:64064
        ds_load_b128 v[190:193], v236 offset:64080
        s_wait_dscnt 0x0
        v_fma_f32 v91, v186, v106, v91
        v_fma_f32 v91, v187, v107, v91
        v_fma_f32 v91, v188, v108, v91
        v_fma_f32 v91, v189, v109, v91
        v_fma_f32 v91, v190, v110, v91
        v_fma_f32 v91, v191, v111, v91
        v_fma_f32 v91, v192, v112, v91
        v_fma_f32 v91, v193, v113, v91
        ds_load_b128 v[178:181], v236 offset:64128
        ds_load_b128 v[182:185], v236 offset:64144
        s_wait_dscnt 0x0
        v_fma_f32 v92, v178, v106, v92
        v_fma_f32 v92, v179, v107, v92
        v_fma_f32 v92, v180, v108, v92
        v_fma_f32 v92, v181, v109, v92
        v_fma_f32 v92, v182, v110, v92
        v_fma_f32 v92, v183, v111, v92
        v_fma_f32 v92, v184, v112, v92
        v_fma_f32 v92, v185, v113, v92
        ds_load_b128 v[186:189], v236 offset:64192
        ds_load_b128 v[190:193], v236 offset:64208
        s_wait_dscnt 0x0
        v_fma_f32 v93, v186, v106, v93
        v_fma_f32 v93, v187, v107, v93
        v_fma_f32 v93, v188, v108, v93
        v_fma_f32 v93, v189, v109, v93
        v_fma_f32 v93, v190, v110, v93
        v_fma_f32 v93, v191, v111, v93
        v_fma_f32 v93, v192, v112, v93
        v_fma_f32 v93, v193, v113, v93
        ds_load_b128 v[178:181], v236 offset:64256
        ds_load_b128 v[182:185], v236 offset:64272
        s_wait_dscnt 0x0
        v_fma_f32 v94, v178, v106, v94
        v_fma_f32 v94, v179, v107, v94
        v_fma_f32 v94, v180, v108, v94
        v_fma_f32 v94, v181, v109, v94
        v_fma_f32 v94, v182, v110, v94
        v_fma_f32 v94, v183, v111, v94
        v_fma_f32 v94, v184, v112, v94
        v_fma_f32 v94, v185, v113, v94
        ds_load_b128 v[186:189], v236 offset:64320
        ds_load_b128 v[190:193], v236 offset:64336
        s_wait_dscnt 0x0
        v_fma_f32 v95, v186, v106, v95
        v_fma_f32 v95, v187, v107, v95
        v_fma_f32 v95, v188, v108, v95
        v_fma_f32 v95, v189, v109, v95
        v_fma_f32 v95, v190, v110, v95
        v_fma_f32 v95, v191, v111, v95
        v_fma_f32 v95, v192, v112, v95
        v_fma_f32 v95, v193, v113, v95
        ds_load_b128 v[178:181], v236 offset:64384
        ds_load_b128 v[182:185], v236 offset:64400
        s_wait_dscnt 0x0
        v_fma_f32 v96, v178, v106, v96
        v_fma_f32 v96, v179, v107, v96
        v_fma_f32 v96, v180, v108, v96
        v_fma_f32 v96, v181, v109, v96
        v_fma_f32 v96, v182, v110, v96
        v_fma_f32 v96, v183, v111, v96
        v_fma_f32 v96, v184, v112, v96
        v_fma_f32 v96, v185, v113, v96
        ds_load_b128 v[186:189], v236 offset:64448
        ds_load_b128 v[190:193], v236 offset:64464
        s_wait_dscnt 0x0
        v_fma_f32 v97, v186, v106, v97
        v_fma_f32 v97, v187, v107, v97
        v_fma_f32 v97, v188, v108, v97
        v_fma_f32 v97, v189, v109, v97
        v_fma_f32 v97, v190, v110, v97
        v_fma_f32 v97, v191, v111, v97
        v_fma_f32 v97, v192, v112, v97
        v_fma_f32 v97, v193, v113, v97
        s_mov_b32 exec_lo, -1
        v_add_u32 v235, s33, v231
        v_add_u32 v234, 0, v235
        v_mul_lo_u32 v234, s31, v234
        v_add_u32 v234, v228, v234
        v_lshlrev_b32 v234, 2, v234
        global_store_dword v234, v90, s[4:5]
        v_add_u32 v234, 1, v235
        v_mul_lo_u32 v234, s31, v234
        v_add_u32 v234, v228, v234
        v_lshlrev_b32 v234, 2, v234
        global_store_dword v234, v91, s[4:5]
        v_add_u32 v234, 2, v235
        v_mul_lo_u32 v234, s31, v234
        v_add_u32 v234, v228, v234
        v_lshlrev_b32 v234, 2, v234
        global_store_dword v234, v92, s[4:5]
        v_add_u32 v234, 3, v235
        v_mul_lo_u32 v234, s31, v234
        v_add_u32 v234, v228, v234
        v_lshlrev_b32 v234, 2, v234
        global_store_dword v234, v93, s[4:5]
        v_add_u32 v234, 4, v235
        v_mul_lo_u32 v234, s31, v234
        v_add_u32 v234, v228, v234
        v_lshlrev_b32 v234, 2, v234
        global_store_dword v234, v94, s[4:5]
        v_add_u32 v234, 5, v235
        v_mul_lo_u32 v234, s31, v234
        v_add_u32 v234, v228, v234
        v_lshlrev_b32 v234, 2, v234
        global_store_dword v234, v95, s[4:5]
        v_add_u32 v234, 6, v235
        v_mul_lo_u32 v234, s31, v234
        v_add_u32 v234, v228, v234
        v_lshlrev_b32 v234, 2, v234
        global_store_dword v234, v96, s[4:5]
        v_add_u32 v234, 7, v235
        v_mul_lo_u32 v234, s31, v234
        v_add_u32 v234, v228, v234
        v_lshlrev_b32 v234, 2, v234
        global_store_dword v234, v97, s[4:5]
        // the corrections decayed to the chunk's end, as halves, D[value][token]
        v_mul_f32 v98, v202, v98
        v_mul_f32 v99, v203, v99
        v_mul_f32 v100, v204, v100
        v_mul_f32 v101, v205, v101
        v_mul_f32 v102, v206, v102
        v_mul_f32 v103, v207, v103
        v_mul_f32 v104, v208, v104
        v_mul_f32 v105, v209, v105
        v_bfe_u32 v222, v98, 16, 1
        v_add3_u32 v218, v98, 0x7fff, v222
        v_and_b32 v222, 0xffff0000, v218
        v_sub_f32 v222, v98, v222
        v_bfe_u32 v219, v222, 16, 1
        v_add3_u32 v219, v222, 0x7fff, v219
        v_bfe_u32 v222, v99, 16, 1
        v_add3_u32 v220, v99, 0x7fff, v222
        v_and_b32 v222, 0xffff0000, v220
        v_sub_f32 v222, v99, v222
        v_bfe_u32 v221, v222, 16, 1
        v_add3_u32 v221, v222, 0x7fff, v221
        v_perm_b32 v48, v220, v218, 0x7060302
        v_perm_b32 v52, v221, v219, 0x7060302
        v_bfe_u32 v222, v100, 16, 1
        v_add3_u32 v218, v100, 0x7fff, v222
        v_and_b32 v222, 0xffff0000, v218
        v_sub_f32 v222, v100, v222
        v_bfe_u32 v219, v222, 16, 1
        v_add3_u32 v219, v222, 0x7fff, v219
        v_bfe_u32 v222, v101, 16, 1
        v_add3_u32 v220, v101, 0x7fff, v222
        v_and_b32 v222, 0xffff0000, v220
        v_sub_f32 v222, v101, v222
        v_bfe_u32 v221, v222, 16, 1
        v_add3_u32 v221, v222, 0x7fff, v221
        v_perm_b32 v49, v220, v218, 0x7060302
        v_perm_b32 v53, v221, v219, 0x7060302
        v_bfe_u32 v222, v102, 16, 1
        v_add3_u32 v218, v102, 0x7fff, v222
        v_and_b32 v222, 0xffff0000, v218
        v_sub_f32 v222, v102, v222
        v_bfe_u32 v219, v222, 16, 1
        v_add3_u32 v219, v222, 0x7fff, v219
        v_bfe_u32 v222, v103, 16, 1
        v_add3_u32 v220, v103, 0x7fff, v222
        v_and_b32 v222, 0xffff0000, v220
        v_sub_f32 v222, v103, v222
        v_bfe_u32 v221, v222, 16, 1
        v_add3_u32 v221, v222, 0x7fff, v221
        v_perm_b32 v50, v220, v218, 0x7060302
        v_perm_b32 v54, v221, v219, 0x7060302
        v_bfe_u32 v222, v104, 16, 1
        v_add3_u32 v218, v104, 0x7fff, v222
        v_and_b32 v222, 0xffff0000, v218
        v_sub_f32 v222, v104, v222
        v_bfe_u32 v219, v222, 16, 1
        v_add3_u32 v219, v222, 0x7fff, v219
        v_bfe_u32 v222, v105, 16, 1
        v_add3_u32 v220, v105, 0x7fff, v222
        v_and_b32 v222, 0xffff0000, v220
        v_sub_f32 v222, v105, v222
        v_bfe_u32 v221, v222, 16, 1
        v_add3_u32 v221, v222, 0x7fff, v221
        v_perm_b32 v51, v220, v218, 0x7060302
        v_perm_b32 v55, v221, v219, 0x7060302
        ds_store_b128 v229, v[48:51]
        ds_store_b128 v229, v[52:55] offset:2048
.Lsolved:
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        // Sᵀ = e^{c_last} Sᵀ + KT D over this wave's four tiles
        v_mov_b32 v234, s34
        ds_load_b32 v236, v234 offset:64832
        ds_load_b128 v[98:101], v229
        ds_load_b128 v[102:105], v229 offset:2048
        // A: KT rows 16 (s42 + tile) + r, piece h
        s_lshl_b32 s45, s42, 9
        v_lshlrev_b32 v235, 5, v2
        v_lshlrev_b32 v234, 4, v3
        s_wait_alu 0xfffe
        v_add3_u32 v235, v235, v234, s45
        ds_load_b128 v[106:109], v235 offset:50176
        ds_load_b128 v[110:113], v235 offset:54272
        ds_load_b128 v[114:117], v235 offset:50688
        ds_load_b128 v[118:121], v235 offset:54784
        ds_load_b128 v[122:125], v235 offset:51200
        ds_load_b128 v[126:129], v235 offset:55296
        ds_load_b128 v[130:133], v235 offset:51712
        ds_load_b128 v[134:137], v235 offset:55808
        s_wait_dscnt 0x0
        v_mul_f32 v8, v236, v8
        v_mul_f32 v9, v236, v9
        v_mul_f32 v10, v236, v10
        v_mul_f32 v11, v236, v11
        v_mul_f32 v12, v236, v12
        v_mul_f32 v13, v236, v13
        v_mul_f32 v14, v236, v14
        v_mul_f32 v15, v236, v15
        v_mul_f32 v16, v236, v16
        v_mul_f32 v17, v236, v17
        v_mul_f32 v18, v236, v18
        v_mul_f32 v19, v236, v19
        v_mul_f32 v20, v236, v20
        v_mul_f32 v21, v236, v21
        v_mul_f32 v22, v236, v22
        v_mul_f32 v23, v236, v23
        v_mul_f32 v24, v236, v24
        v_mul_f32 v25, v236, v25
        v_mul_f32 v26, v236, v26
        v_mul_f32 v27, v236, v27
        v_mul_f32 v28, v236, v28
        v_mul_f32 v29, v236, v29
        v_mul_f32 v30, v236, v30
        v_mul_f32 v31, v236, v31
        v_mul_f32 v32, v236, v32
        v_mul_f32 v33, v236, v33
        v_mul_f32 v34, v236, v34
        v_mul_f32 v35, v236, v35
        v_mul_f32 v36, v236, v36
        v_mul_f32 v37, v236, v37
        v_mul_f32 v38, v236, v38
        v_mul_f32 v39, v236, v39
        v_wmma_f32_16x16x16_bf16 v[8:15], v[110:113], v[98:101], v[8:15]
        v_wmma_f32_16x16x16_bf16 v[16:23], v[118:121], v[98:101], v[16:23]
        v_wmma_f32_16x16x16_bf16 v[24:31], v[126:129], v[98:101], v[24:31]
        v_wmma_f32_16x16x16_bf16 v[32:39], v[134:137], v[98:101], v[32:39]
        v_wmma_f32_16x16x16_bf16 v[8:15], v[106:109], v[102:105], v[8:15]
        v_wmma_f32_16x16x16_bf16 v[16:23], v[114:117], v[102:105], v[16:23]
        v_wmma_f32_16x16x16_bf16 v[24:31], v[122:125], v[102:105], v[24:31]
        v_wmma_f32_16x16x16_bf16 v[32:39], v[130:133], v[102:105], v[32:39]
        v_wmma_f32_16x16x16_bf16 v[8:15], v[106:109], v[98:101], v[8:15]
        v_wmma_f32_16x16x16_bf16 v[16:23], v[114:117], v[98:101], v[16:23]
        v_wmma_f32_16x16x16_bf16 v[24:31], v[122:125], v[98:101], v[24:31]
        v_wmma_f32_16x16x16_bf16 v[32:39], v[130:133], v[98:101], v[32:39]
        s_nop 7
        v_bfe_u32 v222, v8, 16, 1
        v_add3_u32 v218, v8, 0x7fff, v222
        v_and_b32 v222, 0xffff0000, v218
        v_sub_f32 v222, v8, v222
        v_bfe_u32 v219, v222, 16, 1
        v_add3_u32 v219, v222, 0x7fff, v219
        v_bfe_u32 v222, v9, 16, 1
        v_add3_u32 v220, v9, 0x7fff, v222
        v_and_b32 v222, 0xffff0000, v220
        v_sub_f32 v222, v9, v222
        v_bfe_u32 v221, v222, 16, 1
        v_add3_u32 v221, v222, 0x7fff, v221
        v_perm_b32 v40, v220, v218, 0x7060302
        v_perm_b32 v44, v221, v219, 0x7060302
        v_bfe_u32 v222, v10, 16, 1
        v_add3_u32 v218, v10, 0x7fff, v222
        v_and_b32 v222, 0xffff0000, v218
        v_sub_f32 v222, v10, v222
        v_bfe_u32 v219, v222, 16, 1
        v_add3_u32 v219, v222, 0x7fff, v219
        v_bfe_u32 v222, v11, 16, 1
        v_add3_u32 v220, v11, 0x7fff, v222
        v_and_b32 v222, 0xffff0000, v220
        v_sub_f32 v222, v11, v222
        v_bfe_u32 v221, v222, 16, 1
        v_add3_u32 v221, v222, 0x7fff, v221
        v_perm_b32 v41, v220, v218, 0x7060302
        v_perm_b32 v45, v221, v219, 0x7060302
        v_bfe_u32 v222, v12, 16, 1
        v_add3_u32 v218, v12, 0x7fff, v222
        v_and_b32 v222, 0xffff0000, v218
        v_sub_f32 v222, v12, v222
        v_bfe_u32 v219, v222, 16, 1
        v_add3_u32 v219, v222, 0x7fff, v219
        v_bfe_u32 v222, v13, 16, 1
        v_add3_u32 v220, v13, 0x7fff, v222
        v_and_b32 v222, 0xffff0000, v220
        v_sub_f32 v222, v13, v222
        v_bfe_u32 v221, v222, 16, 1
        v_add3_u32 v221, v222, 0x7fff, v221
        v_perm_b32 v42, v220, v218, 0x7060302
        v_perm_b32 v46, v221, v219, 0x7060302
        v_bfe_u32 v222, v14, 16, 1
        v_add3_u32 v218, v14, 0x7fff, v222
        v_and_b32 v222, 0xffff0000, v218
        v_sub_f32 v222, v14, v222
        v_bfe_u32 v219, v222, 16, 1
        v_add3_u32 v219, v222, 0x7fff, v219
        v_bfe_u32 v222, v15, 16, 1
        v_add3_u32 v220, v15, 0x7fff, v222
        v_and_b32 v222, 0xffff0000, v220
        v_sub_f32 v222, v15, v222
        v_bfe_u32 v221, v222, 16, 1
        v_add3_u32 v221, v222, 0x7fff, v221
        v_perm_b32 v43, v220, v218, 0x7060302
        v_perm_b32 v47, v221, v219, 0x7060302
        s_add_u32 s45, s42, 0
        s_wait_alu 0xfffe
        s_lshl_b32 s45, s45, 5
        s_wait_alu 0xfffe
        v_xor_b32 v234, s45, v232
        v_add_u32 v234, v225, v234
        ds_store_b128 v234, v[40:43]
        ds_store_b128 v234, v[44:47] offset:16384
        v_bfe_u32 v222, v16, 16, 1
        v_add3_u32 v218, v16, 0x7fff, v222
        v_and_b32 v222, 0xffff0000, v218
        v_sub_f32 v222, v16, v222
        v_bfe_u32 v219, v222, 16, 1
        v_add3_u32 v219, v222, 0x7fff, v219
        v_bfe_u32 v222, v17, 16, 1
        v_add3_u32 v220, v17, 0x7fff, v222
        v_and_b32 v222, 0xffff0000, v220
        v_sub_f32 v222, v17, v222
        v_bfe_u32 v221, v222, 16, 1
        v_add3_u32 v221, v222, 0x7fff, v221
        v_perm_b32 v40, v220, v218, 0x7060302
        v_perm_b32 v44, v221, v219, 0x7060302
        v_bfe_u32 v222, v18, 16, 1
        v_add3_u32 v218, v18, 0x7fff, v222
        v_and_b32 v222, 0xffff0000, v218
        v_sub_f32 v222, v18, v222
        v_bfe_u32 v219, v222, 16, 1
        v_add3_u32 v219, v222, 0x7fff, v219
        v_bfe_u32 v222, v19, 16, 1
        v_add3_u32 v220, v19, 0x7fff, v222
        v_and_b32 v222, 0xffff0000, v220
        v_sub_f32 v222, v19, v222
        v_bfe_u32 v221, v222, 16, 1
        v_add3_u32 v221, v222, 0x7fff, v221
        v_perm_b32 v41, v220, v218, 0x7060302
        v_perm_b32 v45, v221, v219, 0x7060302
        v_bfe_u32 v222, v20, 16, 1
        v_add3_u32 v218, v20, 0x7fff, v222
        v_and_b32 v222, 0xffff0000, v218
        v_sub_f32 v222, v20, v222
        v_bfe_u32 v219, v222, 16, 1
        v_add3_u32 v219, v222, 0x7fff, v219
        v_bfe_u32 v222, v21, 16, 1
        v_add3_u32 v220, v21, 0x7fff, v222
        v_and_b32 v222, 0xffff0000, v220
        v_sub_f32 v222, v21, v222
        v_bfe_u32 v221, v222, 16, 1
        v_add3_u32 v221, v222, 0x7fff, v221
        v_perm_b32 v42, v220, v218, 0x7060302
        v_perm_b32 v46, v221, v219, 0x7060302
        v_bfe_u32 v222, v22, 16, 1
        v_add3_u32 v218, v22, 0x7fff, v222
        v_and_b32 v222, 0xffff0000, v218
        v_sub_f32 v222, v22, v222
        v_bfe_u32 v219, v222, 16, 1
        v_add3_u32 v219, v222, 0x7fff, v219
        v_bfe_u32 v222, v23, 16, 1
        v_add3_u32 v220, v23, 0x7fff, v222
        v_and_b32 v222, 0xffff0000, v220
        v_sub_f32 v222, v23, v222
        v_bfe_u32 v221, v222, 16, 1
        v_add3_u32 v221, v222, 0x7fff, v221
        v_perm_b32 v43, v220, v218, 0x7060302
        v_perm_b32 v47, v221, v219, 0x7060302
        s_add_u32 s45, s42, 1
        s_wait_alu 0xfffe
        s_lshl_b32 s45, s45, 5
        s_wait_alu 0xfffe
        v_xor_b32 v234, s45, v232
        v_add_u32 v234, v225, v234
        ds_store_b128 v234, v[40:43]
        ds_store_b128 v234, v[44:47] offset:16384
        v_bfe_u32 v222, v24, 16, 1
        v_add3_u32 v218, v24, 0x7fff, v222
        v_and_b32 v222, 0xffff0000, v218
        v_sub_f32 v222, v24, v222
        v_bfe_u32 v219, v222, 16, 1
        v_add3_u32 v219, v222, 0x7fff, v219
        v_bfe_u32 v222, v25, 16, 1
        v_add3_u32 v220, v25, 0x7fff, v222
        v_and_b32 v222, 0xffff0000, v220
        v_sub_f32 v222, v25, v222
        v_bfe_u32 v221, v222, 16, 1
        v_add3_u32 v221, v222, 0x7fff, v221
        v_perm_b32 v40, v220, v218, 0x7060302
        v_perm_b32 v44, v221, v219, 0x7060302
        v_bfe_u32 v222, v26, 16, 1
        v_add3_u32 v218, v26, 0x7fff, v222
        v_and_b32 v222, 0xffff0000, v218
        v_sub_f32 v222, v26, v222
        v_bfe_u32 v219, v222, 16, 1
        v_add3_u32 v219, v222, 0x7fff, v219
        v_bfe_u32 v222, v27, 16, 1
        v_add3_u32 v220, v27, 0x7fff, v222
        v_and_b32 v222, 0xffff0000, v220
        v_sub_f32 v222, v27, v222
        v_bfe_u32 v221, v222, 16, 1
        v_add3_u32 v221, v222, 0x7fff, v221
        v_perm_b32 v41, v220, v218, 0x7060302
        v_perm_b32 v45, v221, v219, 0x7060302
        v_bfe_u32 v222, v28, 16, 1
        v_add3_u32 v218, v28, 0x7fff, v222
        v_and_b32 v222, 0xffff0000, v218
        v_sub_f32 v222, v28, v222
        v_bfe_u32 v219, v222, 16, 1
        v_add3_u32 v219, v222, 0x7fff, v219
        v_bfe_u32 v222, v29, 16, 1
        v_add3_u32 v220, v29, 0x7fff, v222
        v_and_b32 v222, 0xffff0000, v220
        v_sub_f32 v222, v29, v222
        v_bfe_u32 v221, v222, 16, 1
        v_add3_u32 v221, v222, 0x7fff, v221
        v_perm_b32 v42, v220, v218, 0x7060302
        v_perm_b32 v46, v221, v219, 0x7060302
        v_bfe_u32 v222, v30, 16, 1
        v_add3_u32 v218, v30, 0x7fff, v222
        v_and_b32 v222, 0xffff0000, v218
        v_sub_f32 v222, v30, v222
        v_bfe_u32 v219, v222, 16, 1
        v_add3_u32 v219, v222, 0x7fff, v219
        v_bfe_u32 v222, v31, 16, 1
        v_add3_u32 v220, v31, 0x7fff, v222
        v_and_b32 v222, 0xffff0000, v220
        v_sub_f32 v222, v31, v222
        v_bfe_u32 v221, v222, 16, 1
        v_add3_u32 v221, v222, 0x7fff, v221
        v_perm_b32 v43, v220, v218, 0x7060302
        v_perm_b32 v47, v221, v219, 0x7060302
        s_add_u32 s45, s42, 2
        s_wait_alu 0xfffe
        s_lshl_b32 s45, s45, 5
        s_wait_alu 0xfffe
        v_xor_b32 v234, s45, v232
        v_add_u32 v234, v225, v234
        ds_store_b128 v234, v[40:43]
        ds_store_b128 v234, v[44:47] offset:16384
        v_bfe_u32 v222, v32, 16, 1
        v_add3_u32 v218, v32, 0x7fff, v222
        v_and_b32 v222, 0xffff0000, v218
        v_sub_f32 v222, v32, v222
        v_bfe_u32 v219, v222, 16, 1
        v_add3_u32 v219, v222, 0x7fff, v219
        v_bfe_u32 v222, v33, 16, 1
        v_add3_u32 v220, v33, 0x7fff, v222
        v_and_b32 v222, 0xffff0000, v220
        v_sub_f32 v222, v33, v222
        v_bfe_u32 v221, v222, 16, 1
        v_add3_u32 v221, v222, 0x7fff, v221
        v_perm_b32 v40, v220, v218, 0x7060302
        v_perm_b32 v44, v221, v219, 0x7060302
        v_bfe_u32 v222, v34, 16, 1
        v_add3_u32 v218, v34, 0x7fff, v222
        v_and_b32 v222, 0xffff0000, v218
        v_sub_f32 v222, v34, v222
        v_bfe_u32 v219, v222, 16, 1
        v_add3_u32 v219, v222, 0x7fff, v219
        v_bfe_u32 v222, v35, 16, 1
        v_add3_u32 v220, v35, 0x7fff, v222
        v_and_b32 v222, 0xffff0000, v220
        v_sub_f32 v222, v35, v222
        v_bfe_u32 v221, v222, 16, 1
        v_add3_u32 v221, v222, 0x7fff, v221
        v_perm_b32 v41, v220, v218, 0x7060302
        v_perm_b32 v45, v221, v219, 0x7060302
        v_bfe_u32 v222, v36, 16, 1
        v_add3_u32 v218, v36, 0x7fff, v222
        v_and_b32 v222, 0xffff0000, v218
        v_sub_f32 v222, v36, v222
        v_bfe_u32 v219, v222, 16, 1
        v_add3_u32 v219, v222, 0x7fff, v219
        v_bfe_u32 v222, v37, 16, 1
        v_add3_u32 v220, v37, 0x7fff, v222
        v_and_b32 v222, 0xffff0000, v220
        v_sub_f32 v222, v37, v222
        v_bfe_u32 v221, v222, 16, 1
        v_add3_u32 v221, v222, 0x7fff, v221
        v_perm_b32 v42, v220, v218, 0x7060302
        v_perm_b32 v46, v221, v219, 0x7060302
        v_bfe_u32 v222, v38, 16, 1
        v_add3_u32 v218, v38, 0x7fff, v222
        v_and_b32 v222, 0xffff0000, v218
        v_sub_f32 v222, v38, v222
        v_bfe_u32 v219, v222, 16, 1
        v_add3_u32 v219, v222, 0x7fff, v219
        v_bfe_u32 v222, v39, 16, 1
        v_add3_u32 v220, v39, 0x7fff, v222
        v_and_b32 v222, 0xffff0000, v220
        v_sub_f32 v222, v39, v222
        v_bfe_u32 v221, v222, 16, 1
        v_add3_u32 v221, v222, 0x7fff, v221
        v_perm_b32 v43, v220, v218, 0x7060302
        v_perm_b32 v47, v221, v219, 0x7060302
        s_add_u32 s45, s42, 3
        s_wait_alu 0xfffe
        s_lshl_b32 s45, s45, 5
        s_wait_alu 0xfffe
        v_xor_b32 v234, s45, v232
        v_add_u32 v234, v225, v234
        ds_store_b128 v234, v[40:43]
        ds_store_b128 v234, v[44:47] offset:16384
        s_add_u32 s33, s33, 16
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s33, s29
        s_cbranch_scc0 .Lend
        // the next chunk's keys, queries and coefficients; its values may still fly
        s_wait_loadcnt 0x8
        s_xor_b32 s34, s34, 272
        v_bfe_u32 v222, v56, 16, 1
        v_add3_u32 v218, v56, 0x7fff, v222
        v_and_b32 v222, 0xffff0000, v218
        v_sub_f32 v222, v56, v222
        v_bfe_u32 v219, v222, 16, 1
        v_add3_u32 v219, v222, 0x7fff, v219
        v_bfe_u32 v222, v57, 16, 1
        v_add3_u32 v220, v57, 0x7fff, v222
        v_and_b32 v222, 0xffff0000, v220
        v_sub_f32 v222, v57, v222
        v_bfe_u32 v221, v222, 16, 1
        v_add3_u32 v221, v222, 0x7fff, v221
        v_perm_b32 v40, v220, v218, 0x7060302
        v_perm_b32 v44, v221, v219, 0x7060302
        v_bfe_u32 v222, v58, 16, 1
        v_add3_u32 v218, v58, 0x7fff, v222
        v_and_b32 v222, 0xffff0000, v218
        v_sub_f32 v222, v58, v222
        v_bfe_u32 v219, v222, 16, 1
        v_add3_u32 v219, v222, 0x7fff, v219
        v_bfe_u32 v222, v59, 16, 1
        v_add3_u32 v220, v59, 0x7fff, v222
        v_and_b32 v222, 0xffff0000, v220
        v_sub_f32 v222, v59, v222
        v_bfe_u32 v221, v222, 16, 1
        v_add3_u32 v221, v222, 0x7fff, v221
        v_perm_b32 v41, v220, v218, 0x7060302
        v_perm_b32 v45, v221, v219, 0x7060302
        v_bfe_u32 v222, v60, 16, 1
        v_add3_u32 v218, v60, 0x7fff, v222
        v_and_b32 v222, 0xffff0000, v218
        v_sub_f32 v222, v60, v222
        v_bfe_u32 v219, v222, 16, 1
        v_add3_u32 v219, v222, 0x7fff, v219
        v_bfe_u32 v222, v61, 16, 1
        v_add3_u32 v220, v61, 0x7fff, v222
        v_and_b32 v222, 0xffff0000, v220
        v_sub_f32 v222, v61, v222
        v_bfe_u32 v221, v222, 16, 1
        v_add3_u32 v221, v222, 0x7fff, v221
        v_perm_b32 v42, v220, v218, 0x7060302
        v_perm_b32 v46, v221, v219, 0x7060302
        v_bfe_u32 v222, v62, 16, 1
        v_add3_u32 v218, v62, 0x7fff, v222
        v_and_b32 v222, 0xffff0000, v218
        v_sub_f32 v222, v62, v222
        v_bfe_u32 v219, v222, 16, 1
        v_add3_u32 v219, v222, 0x7fff, v219
        v_bfe_u32 v222, v63, 16, 1
        v_add3_u32 v220, v63, 0x7fff, v222
        v_and_b32 v222, 0xffff0000, v220
        v_sub_f32 v222, v63, v222
        v_bfe_u32 v221, v222, 16, 1
        v_add3_u32 v221, v222, 0x7fff, v221
        v_perm_b32 v43, v220, v218, 0x7060302
        v_perm_b32 v47, v221, v219, 0x7060302
        v_bfe_u32 v222, v64, 16, 1
        v_add3_u32 v218, v64, 0x7fff, v222
        v_and_b32 v222, 0xffff0000, v218
        v_sub_f32 v222, v64, v222
        v_bfe_u32 v219, v222, 16, 1
        v_add3_u32 v219, v222, 0x7fff, v219
        v_bfe_u32 v222, v65, 16, 1
        v_add3_u32 v220, v65, 0x7fff, v222
        v_and_b32 v222, 0xffff0000, v220
        v_sub_f32 v222, v65, v222
        v_bfe_u32 v221, v222, 16, 1
        v_add3_u32 v221, v222, 0x7fff, v221
        v_perm_b32 v48, v220, v218, 0x7060302
        v_perm_b32 v52, v221, v219, 0x7060302
        v_bfe_u32 v222, v66, 16, 1
        v_add3_u32 v218, v66, 0x7fff, v222
        v_and_b32 v222, 0xffff0000, v218
        v_sub_f32 v222, v66, v222
        v_bfe_u32 v219, v222, 16, 1
        v_add3_u32 v219, v222, 0x7fff, v219
        v_bfe_u32 v222, v67, 16, 1
        v_add3_u32 v220, v67, 0x7fff, v222
        v_and_b32 v222, 0xffff0000, v220
        v_sub_f32 v222, v67, v222
        v_bfe_u32 v221, v222, 16, 1
        v_add3_u32 v221, v222, 0x7fff, v221
        v_perm_b32 v49, v220, v218, 0x7060302
        v_perm_b32 v53, v221, v219, 0x7060302
        v_bfe_u32 v222, v68, 16, 1
        v_add3_u32 v218, v68, 0x7fff, v222
        v_and_b32 v222, 0xffff0000, v218
        v_sub_f32 v222, v68, v222
        v_bfe_u32 v219, v222, 16, 1
        v_add3_u32 v219, v222, 0x7fff, v219
        v_bfe_u32 v222, v69, 16, 1
        v_add3_u32 v220, v69, 0x7fff, v222
        v_and_b32 v222, 0xffff0000, v220
        v_sub_f32 v222, v69, v222
        v_bfe_u32 v221, v222, 16, 1
        v_add3_u32 v221, v222, 0x7fff, v221
        v_perm_b32 v50, v220, v218, 0x7060302
        v_perm_b32 v54, v221, v219, 0x7060302
        v_bfe_u32 v222, v70, 16, 1
        v_add3_u32 v218, v70, 0x7fff, v222
        v_and_b32 v222, 0xffff0000, v218
        v_sub_f32 v222, v70, v222
        v_bfe_u32 v219, v222, 16, 1
        v_add3_u32 v219, v222, 0x7fff, v219
        v_bfe_u32 v222, v71, 16, 1
        v_add3_u32 v220, v71, 0x7fff, v222
        v_and_b32 v222, 0xffff0000, v220
        v_sub_f32 v222, v71, v222
        v_bfe_u32 v221, v222, 16, 1
        v_add3_u32 v221, v222, 0x7fff, v221
        v_perm_b32 v51, v220, v218, 0x7060302
        v_perm_b32 v55, v221, v219, 0x7060302
        ds_store_b128 v224, v[40:43] offset:0
        ds_store_b128 v224, v[44:47] offset:4352
        ds_store_b128 v224, v[48:51] offset:8704
        ds_store_b128 v224, v[52:55] offset:13056
        // wave zero: the chunk's running decay and its exponentials, a token past the
        // prompt decaying and writing nothing
        s_cmp_lg_u32 s40, 0
        s_cbranch_scc1 .Lstaged_next
        v_add_u32 v234, s33, v1
        v_cmp_gt_u32_e32 vcc_lo, s29, v234
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v72, 0, v72, vcc_lo
        v_cndmask_b32_e32 v73, 0, v73, vcc_lo
        s_mov_b32 exec_lo, 0xffff
        v_lshlrev_b32 v235, 2, v1
        ds_store_b32 v235, v72 offset:64512
        s_wait_dscnt 0x0
        v_mov_b32 v236, 0
        ds_load_b128 v[98:101], v236 offset:64512
        ds_load_b128 v[102:105], v236 offset:64528
        ds_load_b128 v[106:109], v236 offset:64544
        ds_load_b128 v[110:113], v236 offset:64560
        s_wait_dscnt 0x0
        v_mov_b32 v114, v98
        v_mov_b32 v115, v98
        v_cmp_le_u32_e32 vcc_lo, 1, v1
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v116, 0, v99, vcc_lo
        v_add_f32 v114, v114, v116
        v_add_f32 v115, v115, v99
        v_cmp_le_u32_e32 vcc_lo, 2, v1
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v116, 0, v100, vcc_lo
        v_add_f32 v114, v114, v116
        v_add_f32 v115, v115, v100
        v_cmp_le_u32_e32 vcc_lo, 3, v1
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v116, 0, v101, vcc_lo
        v_add_f32 v114, v114, v116
        v_add_f32 v115, v115, v101
        v_cmp_le_u32_e32 vcc_lo, 4, v1
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v116, 0, v102, vcc_lo
        v_add_f32 v114, v114, v116
        v_add_f32 v115, v115, v102
        v_cmp_le_u32_e32 vcc_lo, 5, v1
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v116, 0, v103, vcc_lo
        v_add_f32 v114, v114, v116
        v_add_f32 v115, v115, v103
        v_cmp_le_u32_e32 vcc_lo, 6, v1
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v116, 0, v104, vcc_lo
        v_add_f32 v114, v114, v116
        v_add_f32 v115, v115, v104
        v_cmp_le_u32_e32 vcc_lo, 7, v1
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v116, 0, v105, vcc_lo
        v_add_f32 v114, v114, v116
        v_add_f32 v115, v115, v105
        v_cmp_le_u32_e32 vcc_lo, 8, v1
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v116, 0, v106, vcc_lo
        v_add_f32 v114, v114, v116
        v_add_f32 v115, v115, v106
        v_cmp_le_u32_e32 vcc_lo, 9, v1
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v116, 0, v107, vcc_lo
        v_add_f32 v114, v114, v116
        v_add_f32 v115, v115, v107
        v_cmp_le_u32_e32 vcc_lo, 10, v1
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v116, 0, v108, vcc_lo
        v_add_f32 v114, v114, v116
        v_add_f32 v115, v115, v108
        v_cmp_le_u32_e32 vcc_lo, 11, v1
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v116, 0, v109, vcc_lo
        v_add_f32 v114, v114, v116
        v_add_f32 v115, v115, v109
        v_cmp_le_u32_e32 vcc_lo, 12, v1
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v116, 0, v110, vcc_lo
        v_add_f32 v114, v114, v116
        v_add_f32 v115, v115, v110
        v_cmp_le_u32_e32 vcc_lo, 13, v1
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v116, 0, v111, vcc_lo
        v_add_f32 v114, v114, v116
        v_add_f32 v115, v115, v111
        v_cmp_le_u32_e32 vcc_lo, 14, v1
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v116, 0, v112, vcc_lo
        v_add_f32 v114, v114, v116
        v_add_f32 v115, v115, v112
        v_cmp_le_u32_e32 vcc_lo, 15, v1
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v116, 0, v113, vcc_lo
        v_add_f32 v114, v114, v116
        v_add_f32 v115, v115, v113
        s_wait_alu 0xfffe
        v_add_u32 v235, s34, v235
        v_add_u32 v236, s34, v236
        ds_store_b32 v235, v114 offset:64576
        ds_store_b32 v235, v73 offset:64768
        v_mul_f32 v116, 0x3fb8aa3b, v114
        v_exp_f32 v116, v116
        ds_store_b32 v235, v116 offset:64640
        v_sub_f32 v116, v115, v114
        v_mul_f32 v116, 0x3fb8aa3b, v116
        v_exp_f32 v116, v116
        ds_store_b32 v235, v116 offset:64704
        v_mul_f32 v116, 0x3fb8aa3b, v115
        v_exp_f32 v116, v116
        ds_store_b32 v236, v116 offset:64832
        s_mov_b32 exec_lo, -1
.Lstaged_next:
        s_branch .Lchunk
.Lend:
        // the state back to memory, once
        global_store_dwordx4 v230, v[8:11], s[6:7] offset:0
        global_store_dwordx4 v230, v[12:15], s[6:7] offset:16
        global_store_dwordx4 v230, v[16:19], s[6:7] offset:64
        global_store_dwordx4 v230, v[20:23], s[6:7] offset:80
        global_store_dwordx4 v230, v[24:27], s[6:7] offset:128
        global_store_dwordx4 v230, v[28:31], s[6:7] offset:144
        global_store_dwordx4 v230, v[32:35], s[6:7] offset:192
        global_store_dwordx4 v230, v[36:39], s[6:7] offset:208
        s_wait_storecnt 0x0
        s_endpgm
