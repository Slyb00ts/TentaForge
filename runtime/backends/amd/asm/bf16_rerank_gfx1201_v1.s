// =============================================================================
// File: bf16_rerank_gfx1201_v1.s
// Description: Project-owned gfx1201 exact rerank of an approximate head's candidates (TF-P02-095 S19, lossy decode mode): one wave a candidate, its resident BF16 head row times the half-precision activation tile the head reads, summed in single precision; the value written beside the candidate and, when asked, over its logit in the row.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj bf16_rerank_gfx1201_v1.s
// =============================================================================

        .text
        // s[4:5] values, s[6:7] indices, s[8:9] activation, s[10:11] weights,
        // s12 steps, s13 candidate shift, s14 slice length,
        // s[16:17] scattered logits, s18 their stride
        s_load_dwordx16 s[4:19], s[0:1], 0x0
        s_wait_kmcnt 0x0
        // this wave's candidate: g = workgroup * 4 + wave, its row r = g >> shift
        v_lshrrev_b32 v1, 5, v0
        v_readfirstlane_b32 s20, v1
        s_mov_b32 s21, ttmp9
        s_lshl_b32 s21, s21, 2
        s_add_u32 s21, s21, s20
        s_lshr_b32 s22, s21, s13
        // its slice-local index, one scalar load
        s_lshl_b32 s23, s21, 2
        s_add_u32 s24, s6, s23
        s_addc_u32 s25, s7, 0
        s_load_dword s26, s[24:25], 0x0
        // its slice: (g mod candidates) / 16
        s_lshl_b32 s27, 1, s13
        s_add_i32 s27, s27, -1
        s_and_b32 s27, s21, s27
        s_lshr_b32 s27, s27, 4
        s_wait_kmcnt 0x0
        // s28 the vocabulary index v = slice * length + local
        s_mul_i32 s28, s27, s14
        s_add_u32 s28, s28, s26
        // the head row's step zero: (v >> 5) * steps * 32 * 512 + (v & 31) * 512
        s_lshr_b32 s29, s28, 5
        s_mul_i32 s29, s29, s12
        s_mul_i32 s29, s29, 16384
        s_and_b32 s30, s28, 31
        s_mul_i32 s30, s30, 512
        s_add_u32 s29, s29, s30
        s_add_u32 s10, s10, s29
        s_addc_u32 s11, s11, 0
        // the activation tile's token r: (r >> 4) * steps * 8192 + (r & 15) * 16
        s_lshr_b32 s31, s22, 4
        s_mul_i32 s31, s31, s12
        s_lshl_b32 s31, s31, 13
        s_and_b32 s30, s22, 15
        s_lshl_b32 s30, s30, 4
        s_add_u32 s31, s31, s30
        s_add_u32 s8, s8, s31
        s_addc_u32 s9, s9, 0
        // v2 this lane's bytes in a weight step, v3 in a step of the tile:
        // half h = l / 16 and group g = l mod 16 at 256 h + 16 g, and at 512 g + 256 h
        v_and_b32 v4, 31, v0
        v_lshrrev_b32 v5, 4, v4
        v_and_b32 v6, 15, v4
        v_lshlrev_b32 v2, 8, v5
        v_lshlrev_b32 v7, 4, v6
        v_add_u32 v2, v2, v7
        v_lshlrev_b32 v3, 9, v6
        v_lshlrev_b32 v7, 8, v5
        v_add_u32 v3, v3, v7
        v_mov_b32 v8, 0
        // s32 the step a batch starts at
        s_mov_b32 s32, 0
.Lbatch:
        // step s32 + 0: its weights and its activations
        s_add_u32 s33, s32, 0
        s_mul_i32 s34, s33, 16384
        s_wait_alu 0xfffe
        v_add_u32 v9, s34, v2
        global_load_dwordx4 v[16:19], v9, s[10:11]
        s_lshl_b32 s35, s33, 13
        s_wait_alu 0xfffe
        v_add_u32 v10, s35, v3
        global_load_dwordx4 v[32:35], v10, s[8:9]
        // step s32 + 1: its weights and its activations
        s_add_u32 s33, s32, 1
        s_mul_i32 s34, s33, 16384
        s_wait_alu 0xfffe
        v_add_u32 v9, s34, v2
        global_load_dwordx4 v[20:23], v9, s[10:11]
        s_lshl_b32 s35, s33, 13
        s_wait_alu 0xfffe
        v_add_u32 v10, s35, v3
        global_load_dwordx4 v[36:39], v10, s[8:9]
        // step s32 + 2: its weights and its activations
        s_add_u32 s33, s32, 2
        s_mul_i32 s34, s33, 16384
        s_wait_alu 0xfffe
        v_add_u32 v9, s34, v2
        global_load_dwordx4 v[24:27], v9, s[10:11]
        s_lshl_b32 s35, s33, 13
        s_wait_alu 0xfffe
        v_add_u32 v10, s35, v3
        global_load_dwordx4 v[40:43], v10, s[8:9]
        // step s32 + 3: its weights and its activations
        s_add_u32 s33, s32, 3
        s_mul_i32 s34, s33, 16384
        s_wait_alu 0xfffe
        v_add_u32 v9, s34, v2
        global_load_dwordx4 v[28:31], v9, s[10:11]
        s_lshl_b32 s35, s33, 13
        s_wait_alu 0xfffe
        v_add_u32 v10, s35, v3
        global_load_dwordx4 v[44:47], v10, s[8:9]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        // both operands hold a lane's eight values in the same lane order: pair them as they
        // stand, the weight widened from BF16 and the activation from half precision
        v_lshlrev_b32 v11, 16, v16
        v_cvt_f32_f16 v12, v32
        v_fmac_f32 v8, v12, v11
        v_and_b32 v11, 0xffff0000, v16
        v_lshrrev_b32 v12, 16, v32
        v_cvt_f32_f16 v12, v12
        v_fmac_f32 v8, v12, v11
        v_lshlrev_b32 v11, 16, v17
        v_cvt_f32_f16 v12, v33
        v_fmac_f32 v8, v12, v11
        v_and_b32 v11, 0xffff0000, v17
        v_lshrrev_b32 v12, 16, v33
        v_cvt_f32_f16 v12, v12
        v_fmac_f32 v8, v12, v11
        v_lshlrev_b32 v11, 16, v18
        v_cvt_f32_f16 v12, v34
        v_fmac_f32 v8, v12, v11
        v_and_b32 v11, 0xffff0000, v18
        v_lshrrev_b32 v12, 16, v34
        v_cvt_f32_f16 v12, v12
        v_fmac_f32 v8, v12, v11
        v_lshlrev_b32 v11, 16, v19
        v_cvt_f32_f16 v12, v35
        v_fmac_f32 v8, v12, v11
        v_and_b32 v11, 0xffff0000, v19
        v_lshrrev_b32 v12, 16, v35
        v_cvt_f32_f16 v12, v12
        v_fmac_f32 v8, v12, v11
        v_lshlrev_b32 v11, 16, v20
        v_cvt_f32_f16 v12, v36
        v_fmac_f32 v8, v12, v11
        v_and_b32 v11, 0xffff0000, v20
        v_lshrrev_b32 v12, 16, v36
        v_cvt_f32_f16 v12, v12
        v_fmac_f32 v8, v12, v11
        v_lshlrev_b32 v11, 16, v21
        v_cvt_f32_f16 v12, v37
        v_fmac_f32 v8, v12, v11
        v_and_b32 v11, 0xffff0000, v21
        v_lshrrev_b32 v12, 16, v37
        v_cvt_f32_f16 v12, v12
        v_fmac_f32 v8, v12, v11
        v_lshlrev_b32 v11, 16, v22
        v_cvt_f32_f16 v12, v38
        v_fmac_f32 v8, v12, v11
        v_and_b32 v11, 0xffff0000, v22
        v_lshrrev_b32 v12, 16, v38
        v_cvt_f32_f16 v12, v12
        v_fmac_f32 v8, v12, v11
        v_lshlrev_b32 v11, 16, v23
        v_cvt_f32_f16 v12, v39
        v_fmac_f32 v8, v12, v11
        v_and_b32 v11, 0xffff0000, v23
        v_lshrrev_b32 v12, 16, v39
        v_cvt_f32_f16 v12, v12
        v_fmac_f32 v8, v12, v11
        v_lshlrev_b32 v11, 16, v24
        v_cvt_f32_f16 v12, v40
        v_fmac_f32 v8, v12, v11
        v_and_b32 v11, 0xffff0000, v24
        v_lshrrev_b32 v12, 16, v40
        v_cvt_f32_f16 v12, v12
        v_fmac_f32 v8, v12, v11
        v_lshlrev_b32 v11, 16, v25
        v_cvt_f32_f16 v12, v41
        v_fmac_f32 v8, v12, v11
        v_and_b32 v11, 0xffff0000, v25
        v_lshrrev_b32 v12, 16, v41
        v_cvt_f32_f16 v12, v12
        v_fmac_f32 v8, v12, v11
        v_lshlrev_b32 v11, 16, v26
        v_cvt_f32_f16 v12, v42
        v_fmac_f32 v8, v12, v11
        v_and_b32 v11, 0xffff0000, v26
        v_lshrrev_b32 v12, 16, v42
        v_cvt_f32_f16 v12, v12
        v_fmac_f32 v8, v12, v11
        v_lshlrev_b32 v11, 16, v27
        v_cvt_f32_f16 v12, v43
        v_fmac_f32 v8, v12, v11
        v_and_b32 v11, 0xffff0000, v27
        v_lshrrev_b32 v12, 16, v43
        v_cvt_f32_f16 v12, v12
        v_fmac_f32 v8, v12, v11
        v_lshlrev_b32 v11, 16, v28
        v_cvt_f32_f16 v12, v44
        v_fmac_f32 v8, v12, v11
        v_and_b32 v11, 0xffff0000, v28
        v_lshrrev_b32 v12, 16, v44
        v_cvt_f32_f16 v12, v12
        v_fmac_f32 v8, v12, v11
        v_lshlrev_b32 v11, 16, v29
        v_cvt_f32_f16 v12, v45
        v_fmac_f32 v8, v12, v11
        v_and_b32 v11, 0xffff0000, v29
        v_lshrrev_b32 v12, 16, v45
        v_cvt_f32_f16 v12, v12
        v_fmac_f32 v8, v12, v11
        v_lshlrev_b32 v11, 16, v30
        v_cvt_f32_f16 v12, v46
        v_fmac_f32 v8, v12, v11
        v_and_b32 v11, 0xffff0000, v30
        v_lshrrev_b32 v12, 16, v46
        v_cvt_f32_f16 v12, v12
        v_fmac_f32 v8, v12, v11
        v_lshlrev_b32 v11, 16, v31
        v_cvt_f32_f16 v12, v47
        v_fmac_f32 v8, v12, v11
        v_and_b32 v11, 0xffff0000, v31
        v_lshrrev_b32 v12, 16, v47
        v_cvt_f32_f16 v12, v12
        v_fmac_f32 v8, v12, v11
        s_add_u32 s32, s32, 4
        s_cmp_lt_u32 s32, s12
        s_cbranch_scc1 .Lbatch
        // the sum across the wave, over the whole permutation network
        v_mov_b32 v12, v8 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v8, v8, v12
        v_mov_b32 v12, v8 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_add_f32 v8, v8, v12
        v_mov_b32 v12, v8 row_half_mirror row_mask:0xf bank_mask:0xf
        v_add_f32 v8, v8, v12
        v_mov_b32 v12, v8 row_mirror row_mask:0xf bank_mask:0xf
        v_add_f32 v8, v8, v12
        v_permlanex16_b32 v12, v8, 0, 0
        v_add_f32 v8, v8, v12
        // lane zero writes the value beside the candidate, and over its logit when asked
        v_cmp_eq_u32_e32 vcc_lo, 0, v4
        s_and_saveexec_b32 s36, vcc_lo
        v_mov_b32 v13, s23
        global_store_dword v13, v8, s[4:5]
        s_cmp_eq_u64 s[16:17], 0
        s_cbranch_scc1 .Ldone
        s_mul_i32 s37, s22, s18
        s_lshl_b32 s38, s28, 2
        s_add_u32 s37, s37, s38
        v_mov_b32 v13, s37
        global_store_dword v13, v8, s[16:17]
.Ldone:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_mov_b32 exec_lo, s36
        s_endpgm
