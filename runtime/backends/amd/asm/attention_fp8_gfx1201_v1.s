// =============================================================================
// File: attention_fp8_gfx1201_v1.s
// Description: Prototype gfx1201 attention over the FP8 E4M3 cache of heads of two hundred and fifty-six (TF-P02-095 S14, lossy, default off): one wave owns sixteen queries of one key head — a run's rows times the six query heads that share it — over one slice of the key history, widens the key codes into the half-precision operand, scales each score by its key's scale and each softmax weight by its value's, and leaves its maximum, its total and its accumulator over its total in half precision for the fold.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj attention_fp8_gfx1201_v1.s
// =============================================================================

        .text
        // s[4:5] partial accumulators, s[6:7] query, s[8:9] keys, s[10:11] values,
        // s[40:41] the seat's block-table row, s[12:13] partial maxima and totals,
        // s14 the run's first position, s18 the first slice, s16 the run's rows,
        // s15 key heads, s34 the query row stride, s35 the cache row, s36 query tiles,
        // s37 queries a slice of the partials, s38 the run's first query in the partials,
        // s51 the slice's positions as a shift
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx2 s[40:41], s[0:1], 0x20
        s_load_dwordx2 s[12:13], s[0:1], 0x28
        s_load_dword s14, s[0:1], 0x30
        s_load_dword s18, s[0:1], 0x34
        s_load_dword s16, s[0:1], 0x38
        s_load_dword s15, s[0:1], 0x3c
        s_load_dword s34, s[0:1], 0x40
        s_load_dword s35, s[0:1], 0x44
        s_load_dword s36, s[0:1], 0x48
        s_load_dword s37, s[0:1], 0x4c
        s_load_dword s38, s[0:1], 0x50
        s_load_dword s51, s[0:1], 0x54
        s_load_dwordx4 s[60:63], s[0:1], 0x60
        s_wait_kmcnt 0x0
        // a step of several seats is one dispatch over its row table (TF-P02-104): the row's
        // query, block-table row, first position and first query are row zero's plus its entry
        // (slots 1, 10, 7 and 11), its slice shift row zero's plus slot 12, and the identifier
        // below is the group the fold cut out
        // the row this workgroup serves and the identifier it serves it under
        s_mov_b32 s19, ttmp9
        s_cmp_eq_u32 s63, 0
        s_cbranch_scc1 .Lunfolded
        s_lshl_b32 s96, 1, s62
        s_sub_u32 s96, s96, 1
        s_and_b32 s97, ttmp9, s96
        s_lshr_b32 s19, ttmp9, s62
        s_cmp_lt_u32 s97, s63
        s_cbranch_scc1 .Lrow
        s_endpgm
.Lrow:
        s_lshl_b32 s97, s97, 7
        s_add_u32 s60, s60, s97
        s_addc_u32 s61, s61, 0
        s_load_dwordx16 s[64:79], s[60:61], 0x0
        s_load_dwordx16 s[80:95], s[60:61], 0x40
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        s_add_u32 s6, s6, s66
        s_addc_u32 s7, s7, s67
        s_add_u32 s40, s40, s84
        s_addc_u32 s41, s41, s85
        s_add_u32 s14, s14, s78
        s_add_u32 s38, s38, s86
        s_add_u32 s51, s51, s88
.Lunfolded:
        v_and_b32 v1, 31, v0
        v_and_b32 v2, 15, v1
        v_lshrrev_b32 v3, 4, v1
        // the identifier: (slice * tiles + tile) * key heads + key head
        v_mov_b32 v4, s19
        v_cvt_f32_u32 v5, s15
        v_rcp_iflag_f32 v5, v5
        s_nop 1
        v_mul_f32 v5, 0x3f7ffffc, v5
        v_cvt_f32_u32 v6, v4
        v_mul_f32 v5, v6, v5
        v_trunc_f32 v5, v5
        v_cvt_u32_f32 v5, v5
        v_mul_lo_u32 v6, s15, v5
        v_sub_u32 v6, v4, v6
        v_cmp_ge_u32 vcc_lo, v6, s15
        v_mov_b32 v4, s15
        v_cndmask_b32 v4, 0, v4, vcc_lo
        v_sub_u32 v6, v6, v4
        v_mov_b32 v4, 1
        v_cndmask_b32 v4, 0, v4, vcc_lo
        v_add_u32 v5, v5, v4
        v_readfirstlane_b32 s20, v5
        v_readfirstlane_b32 s31, v6
        v_mov_b32 v4, s20
        v_cvt_f32_u32 v5, s36
        v_rcp_iflag_f32 v5, v5
        s_nop 1
        v_mul_f32 v5, 0x3f7ffffc, v5
        v_cvt_f32_u32 v6, v4
        v_mul_f32 v5, v6, v5
        v_trunc_f32 v5, v5
        v_cvt_u32_f32 v5, v5
        v_mul_lo_u32 v6, s36, v5
        v_sub_u32 v6, v4, v6
        v_cmp_ge_u32 vcc_lo, v6, s36
        v_mov_b32 v4, s36
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, 0, v4, vcc_lo
        v_sub_u32 v6, v6, v4
        v_mov_b32 v4, 1
        v_cndmask_b32 v4, 0, v4, vcc_lo
        v_add_u32 v5, v5, v4
        v_readfirstlane_b32 s39, v5
        // a dispatch over a run of slices names the first: the slice is absolute, so a record stands at its place
        s_add_u32 s39, s39, s18
        v_readfirstlane_b32 s30, v6
        s_lshl_b32 s21, s30, 4
        // the slice's first position, and the farthest reach of the tile's rows
        s_lshl_b32 s26, s39, s51
        s_lshl_b32 s52, 1, s51
        s_wait_alu 0xfffe
        s_add_u32 s24, s21, 15
        v_mov_b32 v4, s24
        v_cvt_f32_u32 v5, 6
        v_rcp_iflag_f32 v5, v5
        s_nop 1
        v_mul_f32 v5, 0x3f7ffffc, v5
        v_cvt_f32_u32 v6, v4
        v_mul_f32 v5, v6, v5
        v_trunc_f32 v5, v5
        v_cvt_u32_f32 v5, v5
        v_mul_lo_u32 v6, 6, v5
        v_sub_u32 v6, v4, v6
        v_cmp_ge_u32 vcc_lo, v6, 6
        v_mov_b32 v4, 6
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, 0, v4, vcc_lo
        v_sub_u32 v6, v6, v4
        v_mov_b32 v4, 1
        v_cndmask_b32 v4, 0, v4, vcc_lo
        v_add_u32 v5, v5, v4
        v_readfirstlane_b32 s24, v5
        s_sub_u32 s17, s16, 1
        s_min_u32 s24, s24, s17
        s_wait_alu 0xfffe
        s_add_u32 s24, s24, s14
        s_wait_alu 0xfffe
        s_add_u32 s24, s24, 1
        s_add_u32 s25, s26, s52
        s_wait_alu 0xfffe
        s_min_u32 s25, s25, s24
        // a slice no row of this tile reaches leaves at once
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s26, s25
        s_cbranch_scc0 .Lreached
        s_endpgm
.Lreached:
        // tiles to walk: up to the slice's end, from the slice's first
        s_add_u32 s25, s25, 15
        s_wait_alu 0xfffe
        s_lshr_b32 s25, s25, 4
        s_lshr_b32 s27, s26, 4
        // this lane's query: its row of the run and its head among the six
        v_add_u32 v248, s21, v2
        v_mov_b32 v251, v248
        v_cvt_f32_u32 v249, 6
        v_rcp_iflag_f32 v249, v249
        s_nop 1
        v_mul_f32 v249, 0x3f7ffffc, v249
        v_cvt_f32_u32 v250, v251
        v_mul_f32 v249, v250, v249
        v_trunc_f32 v249, v249
        v_cvt_u32_f32 v249, v249
        v_mul_lo_u32 v250, 6, v249
        v_sub_u32 v250, v251, v250
        v_cmp_ge_u32 vcc_lo, v250, 6
        v_mov_b32 v251, 6
        s_wait_alu 0xfffd
        v_cndmask_b32 v251, 0, v251, vcc_lo
        v_sub_u32 v250, v250, v251
        v_mov_b32 v251, 1
        v_cndmask_b32 v251, 0, v251, vcc_lo
        v_add_u32 v249, v249, v251
        // a row past the run's last is held to it, computed and never stored
        v_min_u32 v249, s17, v249
        v_add_u32 v246, s14, v249
        // the query: row times the row stride, plus the head's, plus this lane's half of the
        // depth (128 elements: the depth is permuted so a lane's key bytes are contiguous)
        v_mul_lo_u32 v244, s34, v249
        s_mul_i32 s23, s31, 1536
        v_add_u32 v244, s23, v244
        v_lshlrev_b32 v250, 8, v250
        v_add_u32 v244, v250, v244
        v_lshlrev_b32 v248, 7, v3
        v_add_u32 v244, v248, v244
        v_lshlrev_b32 v244, 2, v244
        v_lshlrev_b32 v245, 3, v3
        v_mov_b32 v247, 0xf149f2ca
        s_mov_b32 s28, 0x76543210
        s_mov_b32 s29, 0xfedcba98
        global_load_dwordx4 v[208:211], v244, s[6:7] offset:0
        global_load_dwordx4 v[212:215], v244, s[6:7] offset:16
        global_load_dwordx4 v[216:219], v244, s[6:7] offset:32
        global_load_dwordx4 v[220:223], v244, s[6:7] offset:48
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_cvt_f16_f32 v208, v208
        v_cvt_f16_f32 v209, v209
        v_cvt_f16_f32 v210, v210
        v_cvt_f16_f32 v211, v211
        v_cvt_f16_f32 v212, v212
        v_cvt_f16_f32 v213, v213
        v_cvt_f16_f32 v214, v214
        v_cvt_f16_f32 v215, v215
        v_pack_b32_f16 v8, v208, v209
        v_pack_b32_f16 v9, v210, v211
        v_pack_b32_f16 v10, v212, v213
        v_pack_b32_f16 v11, v214, v215
        v_cvt_f16_f32 v216, v216
        v_cvt_f16_f32 v217, v217
        v_cvt_f16_f32 v218, v218
        v_cvt_f16_f32 v219, v219
        v_cvt_f16_f32 v220, v220
        v_cvt_f16_f32 v221, v221
        v_cvt_f16_f32 v222, v222
        v_cvt_f16_f32 v223, v223
        v_pack_b32_f16 v12, v216, v217
        v_pack_b32_f16 v13, v218, v219
        v_pack_b32_f16 v14, v220, v221
        v_pack_b32_f16 v15, v222, v223
        global_load_dwordx4 v[208:211], v244, s[6:7] offset:64
        global_load_dwordx4 v[212:215], v244, s[6:7] offset:80
        global_load_dwordx4 v[216:219], v244, s[6:7] offset:96
        global_load_dwordx4 v[220:223], v244, s[6:7] offset:112
        s_wait_loadcnt 0x0
        v_cvt_f16_f32 v208, v208
        v_cvt_f16_f32 v209, v209
        v_cvt_f16_f32 v210, v210
        v_cvt_f16_f32 v211, v211
        v_cvt_f16_f32 v212, v212
        v_cvt_f16_f32 v213, v213
        v_cvt_f16_f32 v214, v214
        v_cvt_f16_f32 v215, v215
        v_pack_b32_f16 v16, v208, v209
        v_pack_b32_f16 v17, v210, v211
        v_pack_b32_f16 v18, v212, v213
        v_pack_b32_f16 v19, v214, v215
        v_cvt_f16_f32 v216, v216
        v_cvt_f16_f32 v217, v217
        v_cvt_f16_f32 v218, v218
        v_cvt_f16_f32 v219, v219
        v_cvt_f16_f32 v220, v220
        v_cvt_f16_f32 v221, v221
        v_cvt_f16_f32 v222, v222
        v_cvt_f16_f32 v223, v223
        v_pack_b32_f16 v20, v216, v217
        v_pack_b32_f16 v21, v218, v219
        v_pack_b32_f16 v22, v220, v221
        v_pack_b32_f16 v23, v222, v223
        global_load_dwordx4 v[208:211], v244, s[6:7] offset:128
        global_load_dwordx4 v[212:215], v244, s[6:7] offset:144
        global_load_dwordx4 v[216:219], v244, s[6:7] offset:160
        global_load_dwordx4 v[220:223], v244, s[6:7] offset:176
        s_wait_loadcnt 0x0
        v_cvt_f16_f32 v208, v208
        v_cvt_f16_f32 v209, v209
        v_cvt_f16_f32 v210, v210
        v_cvt_f16_f32 v211, v211
        v_cvt_f16_f32 v212, v212
        v_cvt_f16_f32 v213, v213
        v_cvt_f16_f32 v214, v214
        v_cvt_f16_f32 v215, v215
        v_pack_b32_f16 v24, v208, v209
        v_pack_b32_f16 v25, v210, v211
        v_pack_b32_f16 v26, v212, v213
        v_pack_b32_f16 v27, v214, v215
        v_cvt_f16_f32 v216, v216
        v_cvt_f16_f32 v217, v217
        v_cvt_f16_f32 v218, v218
        v_cvt_f16_f32 v219, v219
        v_cvt_f16_f32 v220, v220
        v_cvt_f16_f32 v221, v221
        v_cvt_f16_f32 v222, v222
        v_cvt_f16_f32 v223, v223
        v_pack_b32_f16 v28, v216, v217
        v_pack_b32_f16 v29, v218, v219
        v_pack_b32_f16 v30, v220, v221
        v_pack_b32_f16 v31, v222, v223
        global_load_dwordx4 v[208:211], v244, s[6:7] offset:192
        global_load_dwordx4 v[212:215], v244, s[6:7] offset:208
        global_load_dwordx4 v[216:219], v244, s[6:7] offset:224
        global_load_dwordx4 v[220:223], v244, s[6:7] offset:240
        s_wait_loadcnt 0x0
        v_cvt_f16_f32 v208, v208
        v_cvt_f16_f32 v209, v209
        v_cvt_f16_f32 v210, v210
        v_cvt_f16_f32 v211, v211
        v_cvt_f16_f32 v212, v212
        v_cvt_f16_f32 v213, v213
        v_cvt_f16_f32 v214, v214
        v_cvt_f16_f32 v215, v215
        v_pack_b32_f16 v32, v208, v209
        v_pack_b32_f16 v33, v210, v211
        v_pack_b32_f16 v34, v212, v213
        v_pack_b32_f16 v35, v214, v215
        v_cvt_f16_f32 v216, v216
        v_cvt_f16_f32 v217, v217
        v_cvt_f16_f32 v218, v218
        v_cvt_f16_f32 v219, v219
        v_cvt_f16_f32 v220, v220
        v_cvt_f16_f32 v221, v221
        v_cvt_f16_f32 v222, v222
        v_cvt_f16_f32 v223, v223
        v_pack_b32_f16 v36, v216, v217
        v_pack_b32_f16 v37, v218, v219
        v_pack_b32_f16 v38, v220, v221
        v_pack_b32_f16 v39, v222, v223
        global_load_dwordx4 v[208:211], v244, s[6:7] offset:256
        global_load_dwordx4 v[212:215], v244, s[6:7] offset:272
        global_load_dwordx4 v[216:219], v244, s[6:7] offset:288
        global_load_dwordx4 v[220:223], v244, s[6:7] offset:304
        s_wait_loadcnt 0x0
        v_cvt_f16_f32 v208, v208
        v_cvt_f16_f32 v209, v209
        v_cvt_f16_f32 v210, v210
        v_cvt_f16_f32 v211, v211
        v_cvt_f16_f32 v212, v212
        v_cvt_f16_f32 v213, v213
        v_cvt_f16_f32 v214, v214
        v_cvt_f16_f32 v215, v215
        v_pack_b32_f16 v40, v208, v209
        v_pack_b32_f16 v41, v210, v211
        v_pack_b32_f16 v42, v212, v213
        v_pack_b32_f16 v43, v214, v215
        v_cvt_f16_f32 v216, v216
        v_cvt_f16_f32 v217, v217
        v_cvt_f16_f32 v218, v218
        v_cvt_f16_f32 v219, v219
        v_cvt_f16_f32 v220, v220
        v_cvt_f16_f32 v221, v221
        v_cvt_f16_f32 v222, v222
        v_cvt_f16_f32 v223, v223
        v_pack_b32_f16 v44, v216, v217
        v_pack_b32_f16 v45, v218, v219
        v_pack_b32_f16 v46, v220, v221
        v_pack_b32_f16 v47, v222, v223
        global_load_dwordx4 v[208:211], v244, s[6:7] offset:320
        global_load_dwordx4 v[212:215], v244, s[6:7] offset:336
        global_load_dwordx4 v[216:219], v244, s[6:7] offset:352
        global_load_dwordx4 v[220:223], v244, s[6:7] offset:368
        s_wait_loadcnt 0x0
        v_cvt_f16_f32 v208, v208
        v_cvt_f16_f32 v209, v209
        v_cvt_f16_f32 v210, v210
        v_cvt_f16_f32 v211, v211
        v_cvt_f16_f32 v212, v212
        v_cvt_f16_f32 v213, v213
        v_cvt_f16_f32 v214, v214
        v_cvt_f16_f32 v215, v215
        v_pack_b32_f16 v48, v208, v209
        v_pack_b32_f16 v49, v210, v211
        v_pack_b32_f16 v50, v212, v213
        v_pack_b32_f16 v51, v214, v215
        v_cvt_f16_f32 v216, v216
        v_cvt_f16_f32 v217, v217
        v_cvt_f16_f32 v218, v218
        v_cvt_f16_f32 v219, v219
        v_cvt_f16_f32 v220, v220
        v_cvt_f16_f32 v221, v221
        v_cvt_f16_f32 v222, v222
        v_cvt_f16_f32 v223, v223
        v_pack_b32_f16 v52, v216, v217
        v_pack_b32_f16 v53, v218, v219
        v_pack_b32_f16 v54, v220, v221
        v_pack_b32_f16 v55, v222, v223
        global_load_dwordx4 v[208:211], v244, s[6:7] offset:384
        global_load_dwordx4 v[212:215], v244, s[6:7] offset:400
        global_load_dwordx4 v[216:219], v244, s[6:7] offset:416
        global_load_dwordx4 v[220:223], v244, s[6:7] offset:432
        s_wait_loadcnt 0x0
        v_cvt_f16_f32 v208, v208
        v_cvt_f16_f32 v209, v209
        v_cvt_f16_f32 v210, v210
        v_cvt_f16_f32 v211, v211
        v_cvt_f16_f32 v212, v212
        v_cvt_f16_f32 v213, v213
        v_cvt_f16_f32 v214, v214
        v_cvt_f16_f32 v215, v215
        v_pack_b32_f16 v56, v208, v209
        v_pack_b32_f16 v57, v210, v211
        v_pack_b32_f16 v58, v212, v213
        v_pack_b32_f16 v59, v214, v215
        v_cvt_f16_f32 v216, v216
        v_cvt_f16_f32 v217, v217
        v_cvt_f16_f32 v218, v218
        v_cvt_f16_f32 v219, v219
        v_cvt_f16_f32 v220, v220
        v_cvt_f16_f32 v221, v221
        v_cvt_f16_f32 v222, v222
        v_cvt_f16_f32 v223, v223
        v_pack_b32_f16 v60, v216, v217
        v_pack_b32_f16 v61, v218, v219
        v_pack_b32_f16 v62, v220, v221
        v_pack_b32_f16 v63, v222, v223
        global_load_dwordx4 v[208:211], v244, s[6:7] offset:448
        global_load_dwordx4 v[212:215], v244, s[6:7] offset:464
        global_load_dwordx4 v[216:219], v244, s[6:7] offset:480
        global_load_dwordx4 v[220:223], v244, s[6:7] offset:496
        s_wait_loadcnt 0x0
        v_cvt_f16_f32 v208, v208
        v_cvt_f16_f32 v209, v209
        v_cvt_f16_f32 v210, v210
        v_cvt_f16_f32 v211, v211
        v_cvt_f16_f32 v212, v212
        v_cvt_f16_f32 v213, v213
        v_cvt_f16_f32 v214, v214
        v_cvt_f16_f32 v215, v215
        v_pack_b32_f16 v64, v208, v209
        v_pack_b32_f16 v65, v210, v211
        v_pack_b32_f16 v66, v212, v213
        v_pack_b32_f16 v67, v214, v215
        v_cvt_f16_f32 v216, v216
        v_cvt_f16_f32 v217, v217
        v_cvt_f16_f32 v218, v218
        v_cvt_f16_f32 v219, v219
        v_cvt_f16_f32 v220, v220
        v_cvt_f16_f32 v221, v221
        v_cvt_f16_f32 v222, v222
        v_cvt_f16_f32 v223, v223
        v_pack_b32_f16 v68, v216, v217
        v_pack_b32_f16 v69, v218, v219
        v_pack_b32_f16 v70, v220, v221
        v_pack_b32_f16 v71, v222, v223
        // the key head's bytes: position-major codes, transposed value codes, and scales
        s_mul_i32 s22, s31, 256
        // key operand address: key is the lane modulo sixteen, its half's 128 contiguous codes
        v_mul_lo_u32 v254, s35, v2
        s_wait_alu 0xfffe
        v_add_u32 v254, s22, v254
        v_lshlrev_b32 v248, 7, v3
        v_add_u32 v254, v248, v254
        // value operand address: dimension lane modulo sixteen, eight positions of its half
        s_mul_i32 s45, s31, 4096
        v_lshlrev_b32 v255, 4, v2
        v_add_u32 v255, s45, v255
        v_lshlrev_b32 v248, 3, v3
        v_add_u32 v255, v248, v255
        // a block in bytes, 16 * row + row / 4, and this head's scales in it
        s_lshl_b32 s44, s35, 4
        s_lshr_b32 s46, s35, 2
        s_wait_alu 0xfffe
        s_add_u32 s44, s44, s46
        s_lshl_b32 s53, s35, 4
        s_lshl_b32 s46, s31, 6
        s_add_u32 s53, s53, s46
        // the lanes of the second half of the wave hold the tile's positions eight to fifteen
        s_mov_b32 s50, 0xffff0000
        v_mov_b32 v240, v247
        v_mov_b32 v241, 0
        v_mov_b32 v72, 0
        v_mov_b32 v73, 0
        v_mov_b32 v74, 0
        v_mov_b32 v75, 0
        v_mov_b32 v76, 0
        v_mov_b32 v77, 0
        v_mov_b32 v78, 0
        v_mov_b32 v79, 0
        v_mov_b32 v80, 0
        v_mov_b32 v81, 0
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
        v_mov_b32 v98, 0
        v_mov_b32 v99, 0
        v_mov_b32 v100, 0
        v_mov_b32 v101, 0
        v_mov_b32 v102, 0
        v_mov_b32 v103, 0
        v_mov_b32 v104, 0
        v_mov_b32 v105, 0
        v_mov_b32 v106, 0
        v_mov_b32 v107, 0
        v_mov_b32 v108, 0
        v_mov_b32 v109, 0
        v_mov_b32 v110, 0
        v_mov_b32 v111, 0
        v_mov_b32 v112, 0
        v_mov_b32 v113, 0
        v_mov_b32 v114, 0
        v_mov_b32 v115, 0
        v_mov_b32 v116, 0
        v_mov_b32 v117, 0
        v_mov_b32 v118, 0
        v_mov_b32 v119, 0
        v_mov_b32 v120, 0
        v_mov_b32 v121, 0
        v_mov_b32 v122, 0
        v_mov_b32 v123, 0
        v_mov_b32 v124, 0
        v_mov_b32 v125, 0
        v_mov_b32 v126, 0
        v_mov_b32 v127, 0
        v_mov_b32 v128, 0
        v_mov_b32 v129, 0
        v_mov_b32 v130, 0
        v_mov_b32 v131, 0
        v_mov_b32 v132, 0
        v_mov_b32 v133, 0
        v_mov_b32 v134, 0
        v_mov_b32 v135, 0
        v_mov_b32 v136, 0
        v_mov_b32 v137, 0
        v_mov_b32 v138, 0
        v_mov_b32 v139, 0
        v_mov_b32 v140, 0
        v_mov_b32 v141, 0
        v_mov_b32 v142, 0
        v_mov_b32 v143, 0
        v_mov_b32 v144, 0
        v_mov_b32 v145, 0
        v_mov_b32 v146, 0
        v_mov_b32 v147, 0
        v_mov_b32 v148, 0
        v_mov_b32 v149, 0
        v_mov_b32 v150, 0
        v_mov_b32 v151, 0
        v_mov_b32 v152, 0
        v_mov_b32 v153, 0
        v_mov_b32 v154, 0
        v_mov_b32 v155, 0
        v_mov_b32 v156, 0
        v_mov_b32 v157, 0
        v_mov_b32 v158, 0
        v_mov_b32 v159, 0
        v_mov_b32 v160, 0
        v_mov_b32 v161, 0
        v_mov_b32 v162, 0
        v_mov_b32 v163, 0
        v_mov_b32 v164, 0
        v_mov_b32 v165, 0
        v_mov_b32 v166, 0
        v_mov_b32 v167, 0
        v_mov_b32 v168, 0
        v_mov_b32 v169, 0
        v_mov_b32 v170, 0
        v_mov_b32 v171, 0
        v_mov_b32 v172, 0
        v_mov_b32 v173, 0
        v_mov_b32 v174, 0
        v_mov_b32 v175, 0
        v_mov_b32 v176, 0
        v_mov_b32 v177, 0
        v_mov_b32 v178, 0
        v_mov_b32 v179, 0
        v_mov_b32 v180, 0
        v_mov_b32 v181, 0
        v_mov_b32 v182, 0
        v_mov_b32 v183, 0
        v_mov_b32 v184, 0
        v_mov_b32 v185, 0
        v_mov_b32 v186, 0
        v_mov_b32 v187, 0
        v_mov_b32 v188, 0
        v_mov_b32 v189, 0
        v_mov_b32 v190, 0
        v_mov_b32 v191, 0
        v_mov_b32 v192, 0
        v_mov_b32 v193, 0
        v_mov_b32 v194, 0
        v_mov_b32 v195, 0
        v_mov_b32 v196, 0
        v_mov_b32 v197, 0
        v_mov_b32 v198, 0
        v_mov_b32 v199, 0
.Lkeytile:
        s_lshr_b32 s42, s26, 4
        s_wait_alu 0xfffe
        s_lshl_b32 s42, s42, 2
        s_load_dword s43, s[40:41], s42
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        s_wait_alu 0xfffe
        s_mul_i32 s43, s43, s44
        // the block's scales of this head, through the scalar cache
        s_wait_alu 0xfffe
        s_add_u32 s54, s43, s53
        s_wait_alu 0xfffe
        s_add_u32 s56, s8, s54
        s_addc_u32 s57, s9, 0
        s_add_u32 s58, s10, s54
        s_addc_u32 s59, s11, 0
        s_load_dwordx16 s[64:79], s[56:57], 0x0
        s_load_dwordx16 s[80:95], s[58:59], 0x0
        v_add_u32 v242, s43, v254
        v_add_u32 v243, s43, v255
        v_mov_b32 v200, 0
        v_mov_b32 v201, 0
        v_mov_b32 v202, 0
        v_mov_b32 v203, 0
        v_mov_b32 v204, 0
        v_mov_b32 v205, 0
        v_mov_b32 v206, 0
        v_mov_b32 v207, 0
        global_load_dwordx4 v[224:227], v242, s[8:9] offset:0
        global_load_dwordx4 v[228:231], v242, s[8:9] offset:16
        global_load_dwordx4 v[232:235], v242, s[8:9] offset:32
        global_load_dwordx4 v[236:239], v242, s[8:9] offset:48
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_cvt_pk_f32_fp8 v[248:249], v224
        v_cvt_pk_rtz_f16_f32 v208, v248, v249
        v_cvt_pk_f32_fp8 v[248:249], v224 op_sel:[1,0]
        v_cvt_pk_rtz_f16_f32 v209, v248, v249
        v_cvt_pk_f32_fp8 v[248:249], v225
        v_cvt_pk_rtz_f16_f32 v210, v248, v249
        v_cvt_pk_f32_fp8 v[248:249], v225 op_sel:[1,0]
        v_cvt_pk_rtz_f16_f32 v211, v248, v249
        v_cvt_pk_f32_fp8 v[248:249], v226
        v_cvt_pk_rtz_f16_f32 v212, v248, v249
        v_cvt_pk_f32_fp8 v[248:249], v226 op_sel:[1,0]
        v_cvt_pk_rtz_f16_f32 v213, v248, v249
        v_cvt_pk_f32_fp8 v[248:249], v227
        v_cvt_pk_rtz_f16_f32 v214, v248, v249
        v_cvt_pk_f32_fp8 v[248:249], v227 op_sel:[1,0]
        v_cvt_pk_rtz_f16_f32 v215, v248, v249
        v_cvt_pk_f32_fp8 v[248:249], v228
        v_cvt_pk_rtz_f16_f32 v216, v248, v249
        v_cvt_pk_f32_fp8 v[248:249], v228 op_sel:[1,0]
        v_cvt_pk_rtz_f16_f32 v217, v248, v249
        v_cvt_pk_f32_fp8 v[248:249], v229
        v_cvt_pk_rtz_f16_f32 v218, v248, v249
        v_cvt_pk_f32_fp8 v[248:249], v229 op_sel:[1,0]
        v_cvt_pk_rtz_f16_f32 v219, v248, v249
        v_cvt_pk_f32_fp8 v[248:249], v230
        v_cvt_pk_rtz_f16_f32 v220, v248, v249
        v_cvt_pk_f32_fp8 v[248:249], v230 op_sel:[1,0]
        v_cvt_pk_rtz_f16_f32 v221, v248, v249
        v_cvt_pk_f32_fp8 v[248:249], v231
        v_cvt_pk_rtz_f16_f32 v222, v248, v249
        v_cvt_pk_f32_fp8 v[248:249], v231 op_sel:[1,0]
        v_cvt_pk_rtz_f16_f32 v223, v248, v249
        v_cvt_pk_f32_fp8 v[248:249], v232
        v_cvt_pk_rtz_f16_f32 v224, v248, v249
        v_cvt_pk_f32_fp8 v[248:249], v232 op_sel:[1,0]
        v_cvt_pk_rtz_f16_f32 v225, v248, v249
        v_cvt_pk_f32_fp8 v[248:249], v233
        v_cvt_pk_rtz_f16_f32 v226, v248, v249
        v_cvt_pk_f32_fp8 v[248:249], v233 op_sel:[1,0]
        v_cvt_pk_rtz_f16_f32 v227, v248, v249
        v_cvt_pk_f32_fp8 v[248:249], v234
        v_cvt_pk_rtz_f16_f32 v228, v248, v249
        v_cvt_pk_f32_fp8 v[248:249], v234 op_sel:[1,0]
        v_cvt_pk_rtz_f16_f32 v229, v248, v249
        v_cvt_pk_f32_fp8 v[248:249], v235
        v_cvt_pk_rtz_f16_f32 v230, v248, v249
        v_cvt_pk_f32_fp8 v[248:249], v235 op_sel:[1,0]
        v_cvt_pk_rtz_f16_f32 v231, v248, v249
        v_cvt_pk_f32_fp8 v[248:249], v236
        v_cvt_pk_rtz_f16_f32 v232, v248, v249
        v_cvt_pk_f32_fp8 v[248:249], v236 op_sel:[1,0]
        v_cvt_pk_rtz_f16_f32 v233, v248, v249
        v_cvt_pk_f32_fp8 v[248:249], v237
        v_cvt_pk_rtz_f16_f32 v234, v248, v249
        v_cvt_pk_f32_fp8 v[248:249], v237 op_sel:[1,0]
        v_cvt_pk_rtz_f16_f32 v235, v248, v249
        v_cvt_pk_f32_fp8 v[248:249], v238
        v_cvt_pk_rtz_f16_f32 v236, v248, v249
        v_cvt_pk_f32_fp8 v[248:249], v238 op_sel:[1,0]
        v_cvt_pk_rtz_f16_f32 v237, v248, v249
        v_cvt_pk_f32_fp8 v[248:249], v239
        v_cvt_pk_rtz_f16_f32 v238, v248, v249
        v_cvt_pk_f32_fp8 v[248:249], v239 op_sel:[1,0]
        v_cvt_pk_rtz_f16_f32 v239, v248, v249
        v_wmma_f32_16x16x16_f16 v[200:207], v[208:211], v[8:11], v[200:207]
        v_wmma_f32_16x16x16_f16 v[200:207], v[212:215], v[12:15], v[200:207]
        v_wmma_f32_16x16x16_f16 v[200:207], v[216:219], v[16:19], v[200:207]
        v_wmma_f32_16x16x16_f16 v[200:207], v[220:223], v[20:23], v[200:207]
        v_wmma_f32_16x16x16_f16 v[200:207], v[224:227], v[24:27], v[200:207]
        v_wmma_f32_16x16x16_f16 v[200:207], v[228:231], v[28:31], v[200:207]
        v_wmma_f32_16x16x16_f16 v[200:207], v[232:235], v[32:35], v[200:207]
        v_wmma_f32_16x16x16_f16 v[200:207], v[236:239], v[36:39], v[200:207]
        global_load_dwordx4 v[224:227], v242, s[8:9] offset:64
        global_load_dwordx4 v[228:231], v242, s[8:9] offset:80
        global_load_dwordx4 v[232:235], v242, s[8:9] offset:96
        global_load_dwordx4 v[236:239], v242, s[8:9] offset:112
        s_wait_loadcnt 0x0
        v_cvt_pk_f32_fp8 v[248:249], v224
        v_cvt_pk_rtz_f16_f32 v208, v248, v249
        v_cvt_pk_f32_fp8 v[248:249], v224 op_sel:[1,0]
        v_cvt_pk_rtz_f16_f32 v209, v248, v249
        v_cvt_pk_f32_fp8 v[248:249], v225
        v_cvt_pk_rtz_f16_f32 v210, v248, v249
        v_cvt_pk_f32_fp8 v[248:249], v225 op_sel:[1,0]
        v_cvt_pk_rtz_f16_f32 v211, v248, v249
        v_cvt_pk_f32_fp8 v[248:249], v226
        v_cvt_pk_rtz_f16_f32 v212, v248, v249
        v_cvt_pk_f32_fp8 v[248:249], v226 op_sel:[1,0]
        v_cvt_pk_rtz_f16_f32 v213, v248, v249
        v_cvt_pk_f32_fp8 v[248:249], v227
        v_cvt_pk_rtz_f16_f32 v214, v248, v249
        v_cvt_pk_f32_fp8 v[248:249], v227 op_sel:[1,0]
        v_cvt_pk_rtz_f16_f32 v215, v248, v249
        v_cvt_pk_f32_fp8 v[248:249], v228
        v_cvt_pk_rtz_f16_f32 v216, v248, v249
        v_cvt_pk_f32_fp8 v[248:249], v228 op_sel:[1,0]
        v_cvt_pk_rtz_f16_f32 v217, v248, v249
        v_cvt_pk_f32_fp8 v[248:249], v229
        v_cvt_pk_rtz_f16_f32 v218, v248, v249
        v_cvt_pk_f32_fp8 v[248:249], v229 op_sel:[1,0]
        v_cvt_pk_rtz_f16_f32 v219, v248, v249
        v_cvt_pk_f32_fp8 v[248:249], v230
        v_cvt_pk_rtz_f16_f32 v220, v248, v249
        v_cvt_pk_f32_fp8 v[248:249], v230 op_sel:[1,0]
        v_cvt_pk_rtz_f16_f32 v221, v248, v249
        v_cvt_pk_f32_fp8 v[248:249], v231
        v_cvt_pk_rtz_f16_f32 v222, v248, v249
        v_cvt_pk_f32_fp8 v[248:249], v231 op_sel:[1,0]
        v_cvt_pk_rtz_f16_f32 v223, v248, v249
        v_cvt_pk_f32_fp8 v[248:249], v232
        v_cvt_pk_rtz_f16_f32 v224, v248, v249
        v_cvt_pk_f32_fp8 v[248:249], v232 op_sel:[1,0]
        v_cvt_pk_rtz_f16_f32 v225, v248, v249
        v_cvt_pk_f32_fp8 v[248:249], v233
        v_cvt_pk_rtz_f16_f32 v226, v248, v249
        v_cvt_pk_f32_fp8 v[248:249], v233 op_sel:[1,0]
        v_cvt_pk_rtz_f16_f32 v227, v248, v249
        v_cvt_pk_f32_fp8 v[248:249], v234
        v_cvt_pk_rtz_f16_f32 v228, v248, v249
        v_cvt_pk_f32_fp8 v[248:249], v234 op_sel:[1,0]
        v_cvt_pk_rtz_f16_f32 v229, v248, v249
        v_cvt_pk_f32_fp8 v[248:249], v235
        v_cvt_pk_rtz_f16_f32 v230, v248, v249
        v_cvt_pk_f32_fp8 v[248:249], v235 op_sel:[1,0]
        v_cvt_pk_rtz_f16_f32 v231, v248, v249
        v_cvt_pk_f32_fp8 v[248:249], v236
        v_cvt_pk_rtz_f16_f32 v232, v248, v249
        v_cvt_pk_f32_fp8 v[248:249], v236 op_sel:[1,0]
        v_cvt_pk_rtz_f16_f32 v233, v248, v249
        v_cvt_pk_f32_fp8 v[248:249], v237
        v_cvt_pk_rtz_f16_f32 v234, v248, v249
        v_cvt_pk_f32_fp8 v[248:249], v237 op_sel:[1,0]
        v_cvt_pk_rtz_f16_f32 v235, v248, v249
        v_cvt_pk_f32_fp8 v[248:249], v238
        v_cvt_pk_rtz_f16_f32 v236, v248, v249
        v_cvt_pk_f32_fp8 v[248:249], v238 op_sel:[1,0]
        v_cvt_pk_rtz_f16_f32 v237, v248, v249
        v_cvt_pk_f32_fp8 v[248:249], v239
        v_cvt_pk_rtz_f16_f32 v238, v248, v249
        v_cvt_pk_f32_fp8 v[248:249], v239 op_sel:[1,0]
        v_cvt_pk_rtz_f16_f32 v239, v248, v249
        v_wmma_f32_16x16x16_f16 v[200:207], v[208:211], v[40:43], v[200:207]
        v_wmma_f32_16x16x16_f16 v[200:207], v[212:215], v[44:47], v[200:207]
        v_wmma_f32_16x16x16_f16 v[200:207], v[216:219], v[48:51], v[200:207]
        v_wmma_f32_16x16x16_f16 v[200:207], v[220:223], v[52:55], v[200:207]
        v_wmma_f32_16x16x16_f16 v[200:207], v[224:227], v[56:59], v[200:207]
        v_wmma_f32_16x16x16_f16 v[200:207], v[228:231], v[60:63], v[200:207]
        v_wmma_f32_16x16x16_f16 v[200:207], v[232:235], v[64:67], v[200:207]
        v_wmma_f32_16x16x16_f16 v[200:207], v[236:239], v[68:71], v[200:207]
        // each score times its key's scale, then the head width's
        s_wait_kmcnt 0x0
        v_mov_b32 v248, s64
        v_cndmask_b32_e64 v248, v248, s72, s50
        v_mul_f32 v200, v248, v200
        v_mul_f32 v200, 0x3d800000, v200
        v_mov_b32 v248, s65
        v_cndmask_b32_e64 v248, v248, s73, s50
        v_mul_f32 v201, v248, v201
        v_mul_f32 v201, 0x3d800000, v201
        v_mov_b32 v248, s66
        v_cndmask_b32_e64 v248, v248, s74, s50
        v_mul_f32 v202, v248, v202
        v_mul_f32 v202, 0x3d800000, v202
        v_mov_b32 v248, s67
        v_cndmask_b32_e64 v248, v248, s75, s50
        v_mul_f32 v203, v248, v203
        v_mul_f32 v203, 0x3d800000, v203
        v_mov_b32 v248, s68
        v_cndmask_b32_e64 v248, v248, s76, s50
        v_mul_f32 v204, v248, v204
        v_mul_f32 v204, 0x3d800000, v204
        v_mov_b32 v248, s69
        v_cndmask_b32_e64 v248, v248, s77, s50
        v_mul_f32 v205, v248, v205
        v_mul_f32 v205, 0x3d800000, v205
        v_mov_b32 v248, s70
        v_cndmask_b32_e64 v248, v248, s78, s50
        v_mul_f32 v206, v248, v206
        v_mul_f32 v206, 0x3d800000, v206
        v_mov_b32 v248, s71
        v_cndmask_b32_e64 v248, v248, s79, s50
        v_mul_f32 v207, v248, v207
        v_mul_f32 v207, 0x3d800000, v207
        // causal bound without a branch: a key past this lane's query is pushed out of range
        v_add_u32 v248, s26, v245
        v_add_u32 v249, 0, v248
        v_cmp_le_u32_e32 vcc_lo, v249, v246
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v200, v247, v200, vcc_lo
        v_add_u32 v249, 1, v248
        v_cmp_le_u32_e32 vcc_lo, v249, v246
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v201, v247, v201, vcc_lo
        v_add_u32 v249, 2, v248
        v_cmp_le_u32_e32 vcc_lo, v249, v246
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v202, v247, v202, vcc_lo
        v_add_u32 v249, 3, v248
        v_cmp_le_u32_e32 vcc_lo, v249, v246
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v203, v247, v203, vcc_lo
        v_add_u32 v249, 4, v248
        v_cmp_le_u32_e32 vcc_lo, v249, v246
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v204, v247, v204, vcc_lo
        v_add_u32 v249, 5, v248
        v_cmp_le_u32_e32 vcc_lo, v249, v246
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v205, v247, v205, vcc_lo
        v_add_u32 v249, 6, v248
        v_cmp_le_u32_e32 vcc_lo, v249, v246
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v206, v247, v206, vcc_lo
        v_add_u32 v249, 7, v248
        v_cmp_le_u32_e32 vcc_lo, v249, v246
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v207, v247, v207, vcc_lo
        // row maximum: eight registers of this lane, then the other half of the wave
        v_max3_f32 v248, v200, v201, v202
        v_max3_f32 v248, v248, v203, v204
        v_max3_f32 v248, v248, v205, v206
        v_max_f32 v248, v248, v207
        v_permlanex16_b32 v249, v248, s28, s29
        v_max_f32 v248, v248, v249
        v_max_f32 v250, v240, v248
        v_sub_f32 v251, v240, v250
        v_mul_f32 v251, 0x3fb8aa3b, v251
        v_exp_f32 v251, v251
        v_mov_b32 v240, v250
        v_sub_f32 v200, v200, v250
        v_sub_f32 v201, v201, v250
        v_sub_f32 v202, v202, v250
        v_sub_f32 v203, v203, v250
        v_sub_f32 v204, v204, v250
        v_sub_f32 v205, v205, v250
        v_sub_f32 v206, v206, v250
        v_sub_f32 v207, v207, v250
        v_mul_f32 v200, 0x3fb8aa3b, v200
        v_mul_f32 v201, 0x3fb8aa3b, v201
        v_mul_f32 v202, 0x3fb8aa3b, v202
        v_mul_f32 v203, 0x3fb8aa3b, v203
        v_mul_f32 v204, 0x3fb8aa3b, v204
        v_mul_f32 v205, 0x3fb8aa3b, v205
        v_mul_f32 v206, 0x3fb8aa3b, v206
        v_mul_f32 v207, 0x3fb8aa3b, v207
        v_exp_f32 v200, v200
        v_exp_f32 v201, v201
        v_exp_f32 v202, v202
        v_exp_f32 v203, v203
        v_exp_f32 v204, v204
        v_exp_f32 v205, v205
        v_exp_f32 v206, v206
        v_exp_f32 v207, v207
        v_add_f32 v252, v200, v201
        v_add_f32 v252, v252, v202
        v_add_f32 v252, v252, v203
        v_add_f32 v252, v252, v204
        v_add_f32 v252, v252, v205
        v_add_f32 v252, v252, v206
        v_add_f32 v252, v252, v207
        v_permlanex16_b32 v253, v252, s28, s29
        v_add_f32 v252, v252, v253
        v_mul_f32 v241, v241, v251
        v_add_f32 v241, v241, v252
        // each weight times its value's scale and 2^12, after the total took it unscaled
        v_mov_b32 v248, s80
        v_cndmask_b32_e64 v248, v248, s88, s50
        v_mul_f32 v248, 0x45800000, v248
        v_mul_f32 v200, v248, v200
        v_mov_b32 v248, s81
        v_cndmask_b32_e64 v248, v248, s89, s50
        v_mul_f32 v248, 0x45800000, v248
        v_mul_f32 v201, v248, v201
        v_mov_b32 v248, s82
        v_cndmask_b32_e64 v248, v248, s90, s50
        v_mul_f32 v248, 0x45800000, v248
        v_mul_f32 v202, v248, v202
        v_mov_b32 v248, s83
        v_cndmask_b32_e64 v248, v248, s91, s50
        v_mul_f32 v248, 0x45800000, v248
        v_mul_f32 v203, v248, v203
        v_mov_b32 v248, s84
        v_cndmask_b32_e64 v248, v248, s92, s50
        v_mul_f32 v248, 0x45800000, v248
        v_mul_f32 v204, v248, v204
        v_mov_b32 v248, s85
        v_cndmask_b32_e64 v248, v248, s93, s50
        v_mul_f32 v248, 0x45800000, v248
        v_mul_f32 v205, v248, v205
        v_mov_b32 v248, s86
        v_cndmask_b32_e64 v248, v248, s94, s50
        v_mul_f32 v248, 0x45800000, v248
        v_mul_f32 v206, v248, v206
        v_mov_b32 v248, s87
        v_cndmask_b32_e64 v248, v248, s95, s50
        v_mul_f32 v248, 0x45800000, v248
        v_mul_f32 v207, v248, v207
        // a masked key's weight is zero whatever its value's scale holds (ADR-0063 amendment
        // of 2026-11-08): a position past a query's reach weighs exactly zero already, so a
        // finite scale answers the same bits, and a block's leftover non-finite scale nothing
        v_add_u32 v249, s26, v245
        v_add_u32 v250, 0, v249
        v_cmp_le_u32_e32 vcc_lo, v250, v246
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v200, 0, v200, vcc_lo
        v_add_u32 v250, 1, v249
        v_cmp_le_u32_e32 vcc_lo, v250, v246
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v201, 0, v201, vcc_lo
        v_add_u32 v250, 2, v249
        v_cmp_le_u32_e32 vcc_lo, v250, v246
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v202, 0, v202, vcc_lo
        v_add_u32 v250, 3, v249
        v_cmp_le_u32_e32 vcc_lo, v250, v246
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v203, 0, v203, vcc_lo
        v_add_u32 v250, 4, v249
        v_cmp_le_u32_e32 vcc_lo, v250, v246
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v204, 0, v204, vcc_lo
        v_add_u32 v250, 5, v249
        v_cmp_le_u32_e32 vcc_lo, v250, v246
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v205, 0, v205, vcc_lo
        v_add_u32 v250, 6, v249
        v_cmp_le_u32_e32 vcc_lo, v250, v246
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v206, 0, v206, vcc_lo
        v_add_u32 v250, 7, v249
        v_cmp_le_u32_e32 vcc_lo, v250, v246
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v207, 0, v207, vcc_lo
        v_cvt_f16_f32 v208, v200
        v_cvt_f16_f32 v209, v201
        v_cvt_f16_f32 v210, v202
        v_cvt_f16_f32 v211, v203
        v_cvt_f16_f32 v212, v204
        v_cvt_f16_f32 v213, v205
        v_cvt_f16_f32 v214, v206
        v_cvt_f16_f32 v215, v207
        v_pack_b32_f16 v200, v208, v209
        v_pack_b32_f16 v201, v210, v211
        v_pack_b32_f16 v202, v212, v213
        v_pack_b32_f16 v203, v214, v215
        v_mul_f32 v72, v72, v251
        v_mul_f32 v73, v73, v251
        v_mul_f32 v74, v74, v251
        v_mul_f32 v75, v75, v251
        v_mul_f32 v76, v76, v251
        v_mul_f32 v77, v77, v251
        v_mul_f32 v78, v78, v251
        v_mul_f32 v79, v79, v251
        v_mul_f32 v80, v80, v251
        v_mul_f32 v81, v81, v251
        v_mul_f32 v82, v82, v251
        v_mul_f32 v83, v83, v251
        v_mul_f32 v84, v84, v251
        v_mul_f32 v85, v85, v251
        v_mul_f32 v86, v86, v251
        v_mul_f32 v87, v87, v251
        v_mul_f32 v88, v88, v251
        v_mul_f32 v89, v89, v251
        v_mul_f32 v90, v90, v251
        v_mul_f32 v91, v91, v251
        v_mul_f32 v92, v92, v251
        v_mul_f32 v93, v93, v251
        v_mul_f32 v94, v94, v251
        v_mul_f32 v95, v95, v251
        v_mul_f32 v96, v96, v251
        v_mul_f32 v97, v97, v251
        v_mul_f32 v98, v98, v251
        v_mul_f32 v99, v99, v251
        v_mul_f32 v100, v100, v251
        v_mul_f32 v101, v101, v251
        v_mul_f32 v102, v102, v251
        v_mul_f32 v103, v103, v251
        v_mul_f32 v104, v104, v251
        v_mul_f32 v105, v105, v251
        v_mul_f32 v106, v106, v251
        v_mul_f32 v107, v107, v251
        v_mul_f32 v108, v108, v251
        v_mul_f32 v109, v109, v251
        v_mul_f32 v110, v110, v251
        v_mul_f32 v111, v111, v251
        v_mul_f32 v112, v112, v251
        v_mul_f32 v113, v113, v251
        v_mul_f32 v114, v114, v251
        v_mul_f32 v115, v115, v251
        v_mul_f32 v116, v116, v251
        v_mul_f32 v117, v117, v251
        v_mul_f32 v118, v118, v251
        v_mul_f32 v119, v119, v251
        v_mul_f32 v120, v120, v251
        v_mul_f32 v121, v121, v251
        v_mul_f32 v122, v122, v251
        v_mul_f32 v123, v123, v251
        v_mul_f32 v124, v124, v251
        v_mul_f32 v125, v125, v251
        v_mul_f32 v126, v126, v251
        v_mul_f32 v127, v127, v251
        v_mul_f32 v128, v128, v251
        v_mul_f32 v129, v129, v251
        v_mul_f32 v130, v130, v251
        v_mul_f32 v131, v131, v251
        v_mul_f32 v132, v132, v251
        v_mul_f32 v133, v133, v251
        v_mul_f32 v134, v134, v251
        v_mul_f32 v135, v135, v251
        v_mul_f32 v136, v136, v251
        v_mul_f32 v137, v137, v251
        v_mul_f32 v138, v138, v251
        v_mul_f32 v139, v139, v251
        v_mul_f32 v140, v140, v251
        v_mul_f32 v141, v141, v251
        v_mul_f32 v142, v142, v251
        v_mul_f32 v143, v143, v251
        v_mul_f32 v144, v144, v251
        v_mul_f32 v145, v145, v251
        v_mul_f32 v146, v146, v251
        v_mul_f32 v147, v147, v251
        v_mul_f32 v148, v148, v251
        v_mul_f32 v149, v149, v251
        v_mul_f32 v150, v150, v251
        v_mul_f32 v151, v151, v251
        v_mul_f32 v152, v152, v251
        v_mul_f32 v153, v153, v251
        v_mul_f32 v154, v154, v251
        v_mul_f32 v155, v155, v251
        v_mul_f32 v156, v156, v251
        v_mul_f32 v157, v157, v251
        v_mul_f32 v158, v158, v251
        v_mul_f32 v159, v159, v251
        v_mul_f32 v160, v160, v251
        v_mul_f32 v161, v161, v251
        v_mul_f32 v162, v162, v251
        v_mul_f32 v163, v163, v251
        v_mul_f32 v164, v164, v251
        v_mul_f32 v165, v165, v251
        v_mul_f32 v166, v166, v251
        v_mul_f32 v167, v167, v251
        v_mul_f32 v168, v168, v251
        v_mul_f32 v169, v169, v251
        v_mul_f32 v170, v170, v251
        v_mul_f32 v171, v171, v251
        v_mul_f32 v172, v172, v251
        v_mul_f32 v173, v173, v251
        v_mul_f32 v174, v174, v251
        v_mul_f32 v175, v175, v251
        v_mul_f32 v176, v176, v251
        v_mul_f32 v177, v177, v251
        v_mul_f32 v178, v178, v251
        v_mul_f32 v179, v179, v251
        v_mul_f32 v180, v180, v251
        v_mul_f32 v181, v181, v251
        v_mul_f32 v182, v182, v251
        v_mul_f32 v183, v183, v251
        v_mul_f32 v184, v184, v251
        v_mul_f32 v185, v185, v251
        v_mul_f32 v186, v186, v251
        v_mul_f32 v187, v187, v251
        v_mul_f32 v188, v188, v251
        v_mul_f32 v189, v189, v251
        v_mul_f32 v190, v190, v251
        v_mul_f32 v191, v191, v251
        v_mul_f32 v192, v192, v251
        v_mul_f32 v193, v193, v251
        v_mul_f32 v194, v194, v251
        v_mul_f32 v195, v195, v251
        v_mul_f32 v196, v196, v251
        v_mul_f32 v197, v197, v251
        v_mul_f32 v198, v198, v251
        v_mul_f32 v199, v199, v251
        global_load_dwordx2 v[224:225], v243, s[10:11] offset:0
        global_load_dwordx2 v[226:227], v243, s[10:11] offset:256
        global_load_dwordx2 v[228:229], v243, s[10:11] offset:512
        global_load_dwordx2 v[230:231], v243, s[10:11] offset:768
        global_load_dwordx2 v[232:233], v243, s[10:11] offset:1024
        global_load_dwordx2 v[234:235], v243, s[10:11] offset:1280
        global_load_dwordx2 v[236:237], v243, s[10:11] offset:1536
        global_load_dwordx2 v[238:239], v243, s[10:11] offset:1792
        s_wait_loadcnt 0x0
        v_cvt_pk_f32_fp8 v[248:249], v224
        v_cvt_pk_rtz_f16_f32 v208, v248, v249
        v_cvt_pk_f32_fp8 v[248:249], v224 op_sel:[1,0]
        v_cvt_pk_rtz_f16_f32 v209, v248, v249
        v_cvt_pk_f32_fp8 v[248:249], v225
        v_cvt_pk_rtz_f16_f32 v210, v248, v249
        v_cvt_pk_f32_fp8 v[248:249], v225 op_sel:[1,0]
        v_cvt_pk_rtz_f16_f32 v211, v248, v249
        v_cvt_pk_f32_fp8 v[248:249], v226
        v_cvt_pk_rtz_f16_f32 v212, v248, v249
        v_cvt_pk_f32_fp8 v[248:249], v226 op_sel:[1,0]
        v_cvt_pk_rtz_f16_f32 v213, v248, v249
        v_cvt_pk_f32_fp8 v[248:249], v227
        v_cvt_pk_rtz_f16_f32 v214, v248, v249
        v_cvt_pk_f32_fp8 v[248:249], v227 op_sel:[1,0]
        v_cvt_pk_rtz_f16_f32 v215, v248, v249
        v_cvt_pk_f32_fp8 v[248:249], v228
        v_cvt_pk_rtz_f16_f32 v216, v248, v249
        v_cvt_pk_f32_fp8 v[248:249], v228 op_sel:[1,0]
        v_cvt_pk_rtz_f16_f32 v217, v248, v249
        v_cvt_pk_f32_fp8 v[248:249], v229
        v_cvt_pk_rtz_f16_f32 v218, v248, v249
        v_cvt_pk_f32_fp8 v[248:249], v229 op_sel:[1,0]
        v_cvt_pk_rtz_f16_f32 v219, v248, v249
        v_cvt_pk_f32_fp8 v[248:249], v230
        v_cvt_pk_rtz_f16_f32 v220, v248, v249
        v_cvt_pk_f32_fp8 v[248:249], v230 op_sel:[1,0]
        v_cvt_pk_rtz_f16_f32 v221, v248, v249
        v_cvt_pk_f32_fp8 v[248:249], v231
        v_cvt_pk_rtz_f16_f32 v222, v248, v249
        v_cvt_pk_f32_fp8 v[248:249], v231 op_sel:[1,0]
        v_cvt_pk_rtz_f16_f32 v223, v248, v249
        v_cvt_pk_f32_fp8 v[248:249], v232
        v_cvt_pk_rtz_f16_f32 v224, v248, v249
        v_cvt_pk_f32_fp8 v[248:249], v232 op_sel:[1,0]
        v_cvt_pk_rtz_f16_f32 v225, v248, v249
        v_cvt_pk_f32_fp8 v[248:249], v233
        v_cvt_pk_rtz_f16_f32 v226, v248, v249
        v_cvt_pk_f32_fp8 v[248:249], v233 op_sel:[1,0]
        v_cvt_pk_rtz_f16_f32 v227, v248, v249
        v_cvt_pk_f32_fp8 v[248:249], v234
        v_cvt_pk_rtz_f16_f32 v228, v248, v249
        v_cvt_pk_f32_fp8 v[248:249], v234 op_sel:[1,0]
        v_cvt_pk_rtz_f16_f32 v229, v248, v249
        v_cvt_pk_f32_fp8 v[248:249], v235
        v_cvt_pk_rtz_f16_f32 v230, v248, v249
        v_cvt_pk_f32_fp8 v[248:249], v235 op_sel:[1,0]
        v_cvt_pk_rtz_f16_f32 v231, v248, v249
        v_cvt_pk_f32_fp8 v[248:249], v236
        v_cvt_pk_rtz_f16_f32 v232, v248, v249
        v_cvt_pk_f32_fp8 v[248:249], v236 op_sel:[1,0]
        v_cvt_pk_rtz_f16_f32 v233, v248, v249
        v_cvt_pk_f32_fp8 v[248:249], v237
        v_cvt_pk_rtz_f16_f32 v234, v248, v249
        v_cvt_pk_f32_fp8 v[248:249], v237 op_sel:[1,0]
        v_cvt_pk_rtz_f16_f32 v235, v248, v249
        v_cvt_pk_f32_fp8 v[248:249], v238
        v_cvt_pk_rtz_f16_f32 v236, v248, v249
        v_cvt_pk_f32_fp8 v[248:249], v238 op_sel:[1,0]
        v_cvt_pk_rtz_f16_f32 v237, v248, v249
        v_cvt_pk_f32_fp8 v[248:249], v239
        v_cvt_pk_rtz_f16_f32 v238, v248, v249
        v_cvt_pk_f32_fp8 v[248:249], v239 op_sel:[1,0]
        v_cvt_pk_rtz_f16_f32 v239, v248, v249
        s_add_u32 s55, s26, 16
        s_wait_alu 0xfffe
        s_cmp_le_u32 s55, s24
        s_cbranch_scc1 .Lvaluesinside0
        // this lane's positions left inside the reach: reach - (tile start + its eight's base)
        s_sub_u32 s55, s24, s26
        s_wait_alu 0xfffe
        v_sub_nc_u32 v248, s55, v245
        v_cmp_lt_i32_e32 vcc_lo, 0, v248
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v249, 0, 0xffff, vcc_lo
        v_cmp_lt_i32_e32 vcc_lo, 1, v248
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v250, 0, 0xffff0000, vcc_lo
        v_or_b32 v249, v249, v250
        v_and_b32 v208, v249, v208
        v_cmp_lt_i32_e32 vcc_lo, 2, v248
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v249, 0, 0xffff, vcc_lo
        v_cmp_lt_i32_e32 vcc_lo, 3, v248
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v250, 0, 0xffff0000, vcc_lo
        v_or_b32 v249, v249, v250
        v_and_b32 v209, v249, v209
        v_cmp_lt_i32_e32 vcc_lo, 4, v248
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v249, 0, 0xffff, vcc_lo
        v_cmp_lt_i32_e32 vcc_lo, 5, v248
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v250, 0, 0xffff0000, vcc_lo
        v_or_b32 v249, v249, v250
        v_and_b32 v210, v249, v210
        v_cmp_lt_i32_e32 vcc_lo, 6, v248
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v249, 0, 0xffff, vcc_lo
        v_cmp_lt_i32_e32 vcc_lo, 7, v248
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v250, 0, 0xffff0000, vcc_lo
        v_or_b32 v249, v249, v250
        v_and_b32 v211, v249, v211
        v_cmp_lt_i32_e32 vcc_lo, 0, v248
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v249, 0, 0xffff, vcc_lo
        v_cmp_lt_i32_e32 vcc_lo, 1, v248
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v250, 0, 0xffff0000, vcc_lo
        v_or_b32 v249, v249, v250
        v_and_b32 v212, v249, v212
        v_cmp_lt_i32_e32 vcc_lo, 2, v248
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v249, 0, 0xffff, vcc_lo
        v_cmp_lt_i32_e32 vcc_lo, 3, v248
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v250, 0, 0xffff0000, vcc_lo
        v_or_b32 v249, v249, v250
        v_and_b32 v213, v249, v213
        v_cmp_lt_i32_e32 vcc_lo, 4, v248
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v249, 0, 0xffff, vcc_lo
        v_cmp_lt_i32_e32 vcc_lo, 5, v248
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v250, 0, 0xffff0000, vcc_lo
        v_or_b32 v249, v249, v250
        v_and_b32 v214, v249, v214
        v_cmp_lt_i32_e32 vcc_lo, 6, v248
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v249, 0, 0xffff, vcc_lo
        v_cmp_lt_i32_e32 vcc_lo, 7, v248
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v250, 0, 0xffff0000, vcc_lo
        v_or_b32 v249, v249, v250
        v_and_b32 v215, v249, v215
        v_cmp_lt_i32_e32 vcc_lo, 0, v248
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v249, 0, 0xffff, vcc_lo
        v_cmp_lt_i32_e32 vcc_lo, 1, v248
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v250, 0, 0xffff0000, vcc_lo
        v_or_b32 v249, v249, v250
        v_and_b32 v216, v249, v216
        v_cmp_lt_i32_e32 vcc_lo, 2, v248
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v249, 0, 0xffff, vcc_lo
        v_cmp_lt_i32_e32 vcc_lo, 3, v248
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v250, 0, 0xffff0000, vcc_lo
        v_or_b32 v249, v249, v250
        v_and_b32 v217, v249, v217
        v_cmp_lt_i32_e32 vcc_lo, 4, v248
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v249, 0, 0xffff, vcc_lo
        v_cmp_lt_i32_e32 vcc_lo, 5, v248
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v250, 0, 0xffff0000, vcc_lo
        v_or_b32 v249, v249, v250
        v_and_b32 v218, v249, v218
        v_cmp_lt_i32_e32 vcc_lo, 6, v248
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v249, 0, 0xffff, vcc_lo
        v_cmp_lt_i32_e32 vcc_lo, 7, v248
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v250, 0, 0xffff0000, vcc_lo
        v_or_b32 v249, v249, v250
        v_and_b32 v219, v249, v219
        v_cmp_lt_i32_e32 vcc_lo, 0, v248
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v249, 0, 0xffff, vcc_lo
        v_cmp_lt_i32_e32 vcc_lo, 1, v248
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v250, 0, 0xffff0000, vcc_lo
        v_or_b32 v249, v249, v250
        v_and_b32 v220, v249, v220
        v_cmp_lt_i32_e32 vcc_lo, 2, v248
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v249, 0, 0xffff, vcc_lo
        v_cmp_lt_i32_e32 vcc_lo, 3, v248
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v250, 0, 0xffff0000, vcc_lo
        v_or_b32 v249, v249, v250
        v_and_b32 v221, v249, v221
        v_cmp_lt_i32_e32 vcc_lo, 4, v248
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v249, 0, 0xffff, vcc_lo
        v_cmp_lt_i32_e32 vcc_lo, 5, v248
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v250, 0, 0xffff0000, vcc_lo
        v_or_b32 v249, v249, v250
        v_and_b32 v222, v249, v222
        v_cmp_lt_i32_e32 vcc_lo, 6, v248
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v249, 0, 0xffff, vcc_lo
        v_cmp_lt_i32_e32 vcc_lo, 7, v248
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v250, 0, 0xffff0000, vcc_lo
        v_or_b32 v249, v249, v250
        v_and_b32 v223, v249, v223
        v_cmp_lt_i32_e32 vcc_lo, 0, v248
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v249, 0, 0xffff, vcc_lo
        v_cmp_lt_i32_e32 vcc_lo, 1, v248
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v250, 0, 0xffff0000, vcc_lo
        v_or_b32 v249, v249, v250
        v_and_b32 v224, v249, v224
        v_cmp_lt_i32_e32 vcc_lo, 2, v248
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v249, 0, 0xffff, vcc_lo
        v_cmp_lt_i32_e32 vcc_lo, 3, v248
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v250, 0, 0xffff0000, vcc_lo
        v_or_b32 v249, v249, v250
        v_and_b32 v225, v249, v225
        v_cmp_lt_i32_e32 vcc_lo, 4, v248
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v249, 0, 0xffff, vcc_lo
        v_cmp_lt_i32_e32 vcc_lo, 5, v248
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v250, 0, 0xffff0000, vcc_lo
        v_or_b32 v249, v249, v250
        v_and_b32 v226, v249, v226
        v_cmp_lt_i32_e32 vcc_lo, 6, v248
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v249, 0, 0xffff, vcc_lo
        v_cmp_lt_i32_e32 vcc_lo, 7, v248
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v250, 0, 0xffff0000, vcc_lo
        v_or_b32 v249, v249, v250
        v_and_b32 v227, v249, v227
        v_cmp_lt_i32_e32 vcc_lo, 0, v248
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v249, 0, 0xffff, vcc_lo
        v_cmp_lt_i32_e32 vcc_lo, 1, v248
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v250, 0, 0xffff0000, vcc_lo
        v_or_b32 v249, v249, v250
        v_and_b32 v228, v249, v228
        v_cmp_lt_i32_e32 vcc_lo, 2, v248
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v249, 0, 0xffff, vcc_lo
        v_cmp_lt_i32_e32 vcc_lo, 3, v248
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v250, 0, 0xffff0000, vcc_lo
        v_or_b32 v249, v249, v250
        v_and_b32 v229, v249, v229
        v_cmp_lt_i32_e32 vcc_lo, 4, v248
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v249, 0, 0xffff, vcc_lo
        v_cmp_lt_i32_e32 vcc_lo, 5, v248
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v250, 0, 0xffff0000, vcc_lo
        v_or_b32 v249, v249, v250
        v_and_b32 v230, v249, v230
        v_cmp_lt_i32_e32 vcc_lo, 6, v248
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v249, 0, 0xffff, vcc_lo
        v_cmp_lt_i32_e32 vcc_lo, 7, v248
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v250, 0, 0xffff0000, vcc_lo
        v_or_b32 v249, v249, v250
        v_and_b32 v231, v249, v231
        v_cmp_lt_i32_e32 vcc_lo, 0, v248
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v249, 0, 0xffff, vcc_lo
        v_cmp_lt_i32_e32 vcc_lo, 1, v248
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v250, 0, 0xffff0000, vcc_lo
        v_or_b32 v249, v249, v250
        v_and_b32 v232, v249, v232
        v_cmp_lt_i32_e32 vcc_lo, 2, v248
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v249, 0, 0xffff, vcc_lo
        v_cmp_lt_i32_e32 vcc_lo, 3, v248
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v250, 0, 0xffff0000, vcc_lo
        v_or_b32 v249, v249, v250
        v_and_b32 v233, v249, v233
        v_cmp_lt_i32_e32 vcc_lo, 4, v248
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v249, 0, 0xffff, vcc_lo
        v_cmp_lt_i32_e32 vcc_lo, 5, v248
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v250, 0, 0xffff0000, vcc_lo
        v_or_b32 v249, v249, v250
        v_and_b32 v234, v249, v234
        v_cmp_lt_i32_e32 vcc_lo, 6, v248
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v249, 0, 0xffff, vcc_lo
        v_cmp_lt_i32_e32 vcc_lo, 7, v248
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v250, 0, 0xffff0000, vcc_lo
        v_or_b32 v249, v249, v250
        v_and_b32 v235, v249, v235
        v_cmp_lt_i32_e32 vcc_lo, 0, v248
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v249, 0, 0xffff, vcc_lo
        v_cmp_lt_i32_e32 vcc_lo, 1, v248
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v250, 0, 0xffff0000, vcc_lo
        v_or_b32 v249, v249, v250
        v_and_b32 v236, v249, v236
        v_cmp_lt_i32_e32 vcc_lo, 2, v248
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v249, 0, 0xffff, vcc_lo
        v_cmp_lt_i32_e32 vcc_lo, 3, v248
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v250, 0, 0xffff0000, vcc_lo
        v_or_b32 v249, v249, v250
        v_and_b32 v237, v249, v237
        v_cmp_lt_i32_e32 vcc_lo, 4, v248
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v249, 0, 0xffff, vcc_lo
        v_cmp_lt_i32_e32 vcc_lo, 5, v248
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v250, 0, 0xffff0000, vcc_lo
        v_or_b32 v249, v249, v250
        v_and_b32 v238, v249, v238
        v_cmp_lt_i32_e32 vcc_lo, 6, v248
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v249, 0, 0xffff, vcc_lo
        v_cmp_lt_i32_e32 vcc_lo, 7, v248
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v250, 0, 0xffff0000, vcc_lo
        v_or_b32 v249, v249, v250
        v_and_b32 v239, v249, v239
.Lvaluesinside0:
        v_wmma_f32_16x16x16_f16 v[72:79], v[208:211], v[200:203], v[72:79]
        v_wmma_f32_16x16x16_f16 v[80:87], v[212:215], v[200:203], v[80:87]
        v_wmma_f32_16x16x16_f16 v[88:95], v[216:219], v[200:203], v[88:95]
        v_wmma_f32_16x16x16_f16 v[96:103], v[220:223], v[200:203], v[96:103]
        v_wmma_f32_16x16x16_f16 v[104:111], v[224:227], v[200:203], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[228:231], v[200:203], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[232:235], v[200:203], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[236:239], v[200:203], v[128:135]
        global_load_dwordx2 v[224:225], v243, s[10:11] offset:2048
        global_load_dwordx2 v[226:227], v243, s[10:11] offset:2304
        global_load_dwordx2 v[228:229], v243, s[10:11] offset:2560
        global_load_dwordx2 v[230:231], v243, s[10:11] offset:2816
        global_load_dwordx2 v[232:233], v243, s[10:11] offset:3072
        global_load_dwordx2 v[234:235], v243, s[10:11] offset:3328
        global_load_dwordx2 v[236:237], v243, s[10:11] offset:3584
        global_load_dwordx2 v[238:239], v243, s[10:11] offset:3840
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_cvt_pk_f32_fp8 v[248:249], v224
        v_cvt_pk_rtz_f16_f32 v208, v248, v249
        v_cvt_pk_f32_fp8 v[248:249], v224 op_sel:[1,0]
        v_cvt_pk_rtz_f16_f32 v209, v248, v249
        v_cvt_pk_f32_fp8 v[248:249], v225
        v_cvt_pk_rtz_f16_f32 v210, v248, v249
        v_cvt_pk_f32_fp8 v[248:249], v225 op_sel:[1,0]
        v_cvt_pk_rtz_f16_f32 v211, v248, v249
        v_cvt_pk_f32_fp8 v[248:249], v226
        v_cvt_pk_rtz_f16_f32 v212, v248, v249
        v_cvt_pk_f32_fp8 v[248:249], v226 op_sel:[1,0]
        v_cvt_pk_rtz_f16_f32 v213, v248, v249
        v_cvt_pk_f32_fp8 v[248:249], v227
        v_cvt_pk_rtz_f16_f32 v214, v248, v249
        v_cvt_pk_f32_fp8 v[248:249], v227 op_sel:[1,0]
        v_cvt_pk_rtz_f16_f32 v215, v248, v249
        v_cvt_pk_f32_fp8 v[248:249], v228
        v_cvt_pk_rtz_f16_f32 v216, v248, v249
        v_cvt_pk_f32_fp8 v[248:249], v228 op_sel:[1,0]
        v_cvt_pk_rtz_f16_f32 v217, v248, v249
        v_cvt_pk_f32_fp8 v[248:249], v229
        v_cvt_pk_rtz_f16_f32 v218, v248, v249
        v_cvt_pk_f32_fp8 v[248:249], v229 op_sel:[1,0]
        v_cvt_pk_rtz_f16_f32 v219, v248, v249
        v_cvt_pk_f32_fp8 v[248:249], v230
        v_cvt_pk_rtz_f16_f32 v220, v248, v249
        v_cvt_pk_f32_fp8 v[248:249], v230 op_sel:[1,0]
        v_cvt_pk_rtz_f16_f32 v221, v248, v249
        v_cvt_pk_f32_fp8 v[248:249], v231
        v_cvt_pk_rtz_f16_f32 v222, v248, v249
        v_cvt_pk_f32_fp8 v[248:249], v231 op_sel:[1,0]
        v_cvt_pk_rtz_f16_f32 v223, v248, v249
        v_cvt_pk_f32_fp8 v[248:249], v232
        v_cvt_pk_rtz_f16_f32 v224, v248, v249
        v_cvt_pk_f32_fp8 v[248:249], v232 op_sel:[1,0]
        v_cvt_pk_rtz_f16_f32 v225, v248, v249
        v_cvt_pk_f32_fp8 v[248:249], v233
        v_cvt_pk_rtz_f16_f32 v226, v248, v249
        v_cvt_pk_f32_fp8 v[248:249], v233 op_sel:[1,0]
        v_cvt_pk_rtz_f16_f32 v227, v248, v249
        v_cvt_pk_f32_fp8 v[248:249], v234
        v_cvt_pk_rtz_f16_f32 v228, v248, v249
        v_cvt_pk_f32_fp8 v[248:249], v234 op_sel:[1,0]
        v_cvt_pk_rtz_f16_f32 v229, v248, v249
        v_cvt_pk_f32_fp8 v[248:249], v235
        v_cvt_pk_rtz_f16_f32 v230, v248, v249
        v_cvt_pk_f32_fp8 v[248:249], v235 op_sel:[1,0]
        v_cvt_pk_rtz_f16_f32 v231, v248, v249
        v_cvt_pk_f32_fp8 v[248:249], v236
        v_cvt_pk_rtz_f16_f32 v232, v248, v249
        v_cvt_pk_f32_fp8 v[248:249], v236 op_sel:[1,0]
        v_cvt_pk_rtz_f16_f32 v233, v248, v249
        v_cvt_pk_f32_fp8 v[248:249], v237
        v_cvt_pk_rtz_f16_f32 v234, v248, v249
        v_cvt_pk_f32_fp8 v[248:249], v237 op_sel:[1,0]
        v_cvt_pk_rtz_f16_f32 v235, v248, v249
        v_cvt_pk_f32_fp8 v[248:249], v238
        v_cvt_pk_rtz_f16_f32 v236, v248, v249
        v_cvt_pk_f32_fp8 v[248:249], v238 op_sel:[1,0]
        v_cvt_pk_rtz_f16_f32 v237, v248, v249
        v_cvt_pk_f32_fp8 v[248:249], v239
        v_cvt_pk_rtz_f16_f32 v238, v248, v249
        v_cvt_pk_f32_fp8 v[248:249], v239 op_sel:[1,0]
        v_cvt_pk_rtz_f16_f32 v239, v248, v249
        s_add_u32 s55, s26, 16
        s_wait_alu 0xfffe
        s_cmp_le_u32 s55, s24
        s_cbranch_scc1 .Lvaluesinside1
        // this lane's positions left inside the reach: reach - (tile start + its eight's base)
        s_sub_u32 s55, s24, s26
        s_wait_alu 0xfffe
        v_sub_nc_u32 v248, s55, v245
        v_cmp_lt_i32_e32 vcc_lo, 0, v248
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v249, 0, 0xffff, vcc_lo
        v_cmp_lt_i32_e32 vcc_lo, 1, v248
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v250, 0, 0xffff0000, vcc_lo
        v_or_b32 v249, v249, v250
        v_and_b32 v208, v249, v208
        v_cmp_lt_i32_e32 vcc_lo, 2, v248
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v249, 0, 0xffff, vcc_lo
        v_cmp_lt_i32_e32 vcc_lo, 3, v248
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v250, 0, 0xffff0000, vcc_lo
        v_or_b32 v249, v249, v250
        v_and_b32 v209, v249, v209
        v_cmp_lt_i32_e32 vcc_lo, 4, v248
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v249, 0, 0xffff, vcc_lo
        v_cmp_lt_i32_e32 vcc_lo, 5, v248
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v250, 0, 0xffff0000, vcc_lo
        v_or_b32 v249, v249, v250
        v_and_b32 v210, v249, v210
        v_cmp_lt_i32_e32 vcc_lo, 6, v248
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v249, 0, 0xffff, vcc_lo
        v_cmp_lt_i32_e32 vcc_lo, 7, v248
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v250, 0, 0xffff0000, vcc_lo
        v_or_b32 v249, v249, v250
        v_and_b32 v211, v249, v211
        v_cmp_lt_i32_e32 vcc_lo, 0, v248
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v249, 0, 0xffff, vcc_lo
        v_cmp_lt_i32_e32 vcc_lo, 1, v248
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v250, 0, 0xffff0000, vcc_lo
        v_or_b32 v249, v249, v250
        v_and_b32 v212, v249, v212
        v_cmp_lt_i32_e32 vcc_lo, 2, v248
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v249, 0, 0xffff, vcc_lo
        v_cmp_lt_i32_e32 vcc_lo, 3, v248
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v250, 0, 0xffff0000, vcc_lo
        v_or_b32 v249, v249, v250
        v_and_b32 v213, v249, v213
        v_cmp_lt_i32_e32 vcc_lo, 4, v248
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v249, 0, 0xffff, vcc_lo
        v_cmp_lt_i32_e32 vcc_lo, 5, v248
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v250, 0, 0xffff0000, vcc_lo
        v_or_b32 v249, v249, v250
        v_and_b32 v214, v249, v214
        v_cmp_lt_i32_e32 vcc_lo, 6, v248
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v249, 0, 0xffff, vcc_lo
        v_cmp_lt_i32_e32 vcc_lo, 7, v248
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v250, 0, 0xffff0000, vcc_lo
        v_or_b32 v249, v249, v250
        v_and_b32 v215, v249, v215
        v_cmp_lt_i32_e32 vcc_lo, 0, v248
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v249, 0, 0xffff, vcc_lo
        v_cmp_lt_i32_e32 vcc_lo, 1, v248
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v250, 0, 0xffff0000, vcc_lo
        v_or_b32 v249, v249, v250
        v_and_b32 v216, v249, v216
        v_cmp_lt_i32_e32 vcc_lo, 2, v248
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v249, 0, 0xffff, vcc_lo
        v_cmp_lt_i32_e32 vcc_lo, 3, v248
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v250, 0, 0xffff0000, vcc_lo
        v_or_b32 v249, v249, v250
        v_and_b32 v217, v249, v217
        v_cmp_lt_i32_e32 vcc_lo, 4, v248
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v249, 0, 0xffff, vcc_lo
        v_cmp_lt_i32_e32 vcc_lo, 5, v248
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v250, 0, 0xffff0000, vcc_lo
        v_or_b32 v249, v249, v250
        v_and_b32 v218, v249, v218
        v_cmp_lt_i32_e32 vcc_lo, 6, v248
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v249, 0, 0xffff, vcc_lo
        v_cmp_lt_i32_e32 vcc_lo, 7, v248
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v250, 0, 0xffff0000, vcc_lo
        v_or_b32 v249, v249, v250
        v_and_b32 v219, v249, v219
        v_cmp_lt_i32_e32 vcc_lo, 0, v248
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v249, 0, 0xffff, vcc_lo
        v_cmp_lt_i32_e32 vcc_lo, 1, v248
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v250, 0, 0xffff0000, vcc_lo
        v_or_b32 v249, v249, v250
        v_and_b32 v220, v249, v220
        v_cmp_lt_i32_e32 vcc_lo, 2, v248
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v249, 0, 0xffff, vcc_lo
        v_cmp_lt_i32_e32 vcc_lo, 3, v248
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v250, 0, 0xffff0000, vcc_lo
        v_or_b32 v249, v249, v250
        v_and_b32 v221, v249, v221
        v_cmp_lt_i32_e32 vcc_lo, 4, v248
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v249, 0, 0xffff, vcc_lo
        v_cmp_lt_i32_e32 vcc_lo, 5, v248
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v250, 0, 0xffff0000, vcc_lo
        v_or_b32 v249, v249, v250
        v_and_b32 v222, v249, v222
        v_cmp_lt_i32_e32 vcc_lo, 6, v248
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v249, 0, 0xffff, vcc_lo
        v_cmp_lt_i32_e32 vcc_lo, 7, v248
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v250, 0, 0xffff0000, vcc_lo
        v_or_b32 v249, v249, v250
        v_and_b32 v223, v249, v223
        v_cmp_lt_i32_e32 vcc_lo, 0, v248
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v249, 0, 0xffff, vcc_lo
        v_cmp_lt_i32_e32 vcc_lo, 1, v248
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v250, 0, 0xffff0000, vcc_lo
        v_or_b32 v249, v249, v250
        v_and_b32 v224, v249, v224
        v_cmp_lt_i32_e32 vcc_lo, 2, v248
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v249, 0, 0xffff, vcc_lo
        v_cmp_lt_i32_e32 vcc_lo, 3, v248
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v250, 0, 0xffff0000, vcc_lo
        v_or_b32 v249, v249, v250
        v_and_b32 v225, v249, v225
        v_cmp_lt_i32_e32 vcc_lo, 4, v248
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v249, 0, 0xffff, vcc_lo
        v_cmp_lt_i32_e32 vcc_lo, 5, v248
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v250, 0, 0xffff0000, vcc_lo
        v_or_b32 v249, v249, v250
        v_and_b32 v226, v249, v226
        v_cmp_lt_i32_e32 vcc_lo, 6, v248
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v249, 0, 0xffff, vcc_lo
        v_cmp_lt_i32_e32 vcc_lo, 7, v248
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v250, 0, 0xffff0000, vcc_lo
        v_or_b32 v249, v249, v250
        v_and_b32 v227, v249, v227
        v_cmp_lt_i32_e32 vcc_lo, 0, v248
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v249, 0, 0xffff, vcc_lo
        v_cmp_lt_i32_e32 vcc_lo, 1, v248
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v250, 0, 0xffff0000, vcc_lo
        v_or_b32 v249, v249, v250
        v_and_b32 v228, v249, v228
        v_cmp_lt_i32_e32 vcc_lo, 2, v248
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v249, 0, 0xffff, vcc_lo
        v_cmp_lt_i32_e32 vcc_lo, 3, v248
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v250, 0, 0xffff0000, vcc_lo
        v_or_b32 v249, v249, v250
        v_and_b32 v229, v249, v229
        v_cmp_lt_i32_e32 vcc_lo, 4, v248
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v249, 0, 0xffff, vcc_lo
        v_cmp_lt_i32_e32 vcc_lo, 5, v248
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v250, 0, 0xffff0000, vcc_lo
        v_or_b32 v249, v249, v250
        v_and_b32 v230, v249, v230
        v_cmp_lt_i32_e32 vcc_lo, 6, v248
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v249, 0, 0xffff, vcc_lo
        v_cmp_lt_i32_e32 vcc_lo, 7, v248
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v250, 0, 0xffff0000, vcc_lo
        v_or_b32 v249, v249, v250
        v_and_b32 v231, v249, v231
        v_cmp_lt_i32_e32 vcc_lo, 0, v248
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v249, 0, 0xffff, vcc_lo
        v_cmp_lt_i32_e32 vcc_lo, 1, v248
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v250, 0, 0xffff0000, vcc_lo
        v_or_b32 v249, v249, v250
        v_and_b32 v232, v249, v232
        v_cmp_lt_i32_e32 vcc_lo, 2, v248
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v249, 0, 0xffff, vcc_lo
        v_cmp_lt_i32_e32 vcc_lo, 3, v248
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v250, 0, 0xffff0000, vcc_lo
        v_or_b32 v249, v249, v250
        v_and_b32 v233, v249, v233
        v_cmp_lt_i32_e32 vcc_lo, 4, v248
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v249, 0, 0xffff, vcc_lo
        v_cmp_lt_i32_e32 vcc_lo, 5, v248
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v250, 0, 0xffff0000, vcc_lo
        v_or_b32 v249, v249, v250
        v_and_b32 v234, v249, v234
        v_cmp_lt_i32_e32 vcc_lo, 6, v248
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v249, 0, 0xffff, vcc_lo
        v_cmp_lt_i32_e32 vcc_lo, 7, v248
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v250, 0, 0xffff0000, vcc_lo
        v_or_b32 v249, v249, v250
        v_and_b32 v235, v249, v235
        v_cmp_lt_i32_e32 vcc_lo, 0, v248
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v249, 0, 0xffff, vcc_lo
        v_cmp_lt_i32_e32 vcc_lo, 1, v248
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v250, 0, 0xffff0000, vcc_lo
        v_or_b32 v249, v249, v250
        v_and_b32 v236, v249, v236
        v_cmp_lt_i32_e32 vcc_lo, 2, v248
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v249, 0, 0xffff, vcc_lo
        v_cmp_lt_i32_e32 vcc_lo, 3, v248
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v250, 0, 0xffff0000, vcc_lo
        v_or_b32 v249, v249, v250
        v_and_b32 v237, v249, v237
        v_cmp_lt_i32_e32 vcc_lo, 4, v248
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v249, 0, 0xffff, vcc_lo
        v_cmp_lt_i32_e32 vcc_lo, 5, v248
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v250, 0, 0xffff0000, vcc_lo
        v_or_b32 v249, v249, v250
        v_and_b32 v238, v249, v238
        v_cmp_lt_i32_e32 vcc_lo, 6, v248
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v249, 0, 0xffff, vcc_lo
        v_cmp_lt_i32_e32 vcc_lo, 7, v248
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v250, 0, 0xffff0000, vcc_lo
        v_or_b32 v249, v249, v250
        v_and_b32 v239, v249, v239
.Lvaluesinside1:
        v_wmma_f32_16x16x16_f16 v[136:143], v[208:211], v[200:203], v[136:143]
        v_wmma_f32_16x16x16_f16 v[144:151], v[212:215], v[200:203], v[144:151]
        v_wmma_f32_16x16x16_f16 v[152:159], v[216:219], v[200:203], v[152:159]
        v_wmma_f32_16x16x16_f16 v[160:167], v[220:223], v[200:203], v[160:167]
        v_wmma_f32_16x16x16_f16 v[168:175], v[224:227], v[200:203], v[168:175]
        v_wmma_f32_16x16x16_f16 v[176:183], v[228:231], v[200:203], v[176:183]
        v_wmma_f32_16x16x16_f16 v[184:191], v[232:235], v[200:203], v[184:191]
        v_wmma_f32_16x16x16_f16 v[192:199], v[236:239], v[200:203], v[192:199]
        s_add_u32 s26, s26, 16
        s_add_u32 s27, s27, 1
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s27, s25
        s_cbranch_scc1 .Lkeytile
        // the record of a row this slice reaches, at its query's place
        v_add_u32 v248, s21, v2
        v_mov_b32 v251, v248
        v_cvt_f32_u32 v249, 6
        v_rcp_iflag_f32 v249, v249
        s_nop 1
        v_mul_f32 v249, 0x3f7ffffc, v249
        v_cvt_f32_u32 v250, v251
        v_mul_f32 v249, v250, v249
        v_trunc_f32 v249, v249
        v_cvt_u32_f32 v249, v249
        v_mul_lo_u32 v250, 6, v249
        v_sub_u32 v250, v251, v250
        v_cmp_ge_u32 vcc_lo, v250, 6
        v_mov_b32 v251, 6
        s_wait_alu 0xfffd
        v_cndmask_b32 v251, 0, v251, vcc_lo
        v_sub_u32 v250, v250, v251
        v_mov_b32 v251, 1
        v_cndmask_b32 v251, 0, v251, vcc_lo
        v_add_u32 v249, v249, v251
        // stored when the row is the run's and the slice starts before its reach
        v_cmp_gt_u32_e32 vcc_lo, s16, v249
        s_and_saveexec_b32 s33, vcc_lo
        s_cbranch_execz .Ldone
        s_lshl_b32 s45, s39, s51
        v_add_u32 v251, s14, v249
        s_wait_alu 0xfffe
        v_cmp_ge_u32_e64 vcc_lo, v251, s45
        s_and_b32 exec_lo, exec_lo, vcc_lo
        s_cbranch_execz .Ldone
        // the query's place: the run's first, plus row times the run's queries a row, plus
        // its head; a slice's partials stand `s37` queries after the slice before
        s_mul_i32 s46, s15, 6
        v_mul_lo_u32 v251, s46, v249
        s_mul_i32 s47, s31, 6
        s_wait_alu 0xfffe
        v_add_u32 v251, s47, v251
        v_add_u32 v251, v250, v251
        v_add_u32 v251, s38, v251
        s_mul_i32 s48, s39, s37
        v_add_u32 v251, s48, v251
        // its maximum and total, from the lanes of the first half
        v_lshlrev_b32 v252, 3, v251
        v_cmp_eq_u32_e32 vcc_lo, 0, v3
        s_and_saveexec_b32 s49, vcc_lo
        global_store_dword v252, v240, s[12:13]
        global_store_dword v252, v241, s[12:13] offset:4
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s49
        // its record: the accumulator over the total, the weights' 2^12 taken back, in half
        // precision, eight dimensions a lane a dimension tile
        v_rcp_f32 v253, v241
        s_nop 1
        v_mul_f32 v253, 0x39800000, v253
        v_lshlrev_b32 v244, 8, v251
        v_lshlrev_b32 v248, 3, v3
        v_add_u32 v244, v248, v244
        v_lshlrev_b32 v244, 1, v244
        v_mul_f32 v72, v72, v253
        v_min_num_f32 v72, 0x477fe000, v72
        v_max_num_f32 v72, 0xc77fe000, v72
        v_cvt_f16_f32 v72, v72
        v_mul_f32 v73, v73, v253
        v_min_num_f32 v73, 0x477fe000, v73
        v_max_num_f32 v73, 0xc77fe000, v73
        v_cvt_f16_f32 v73, v73
        v_mul_f32 v74, v74, v253
        v_min_num_f32 v74, 0x477fe000, v74
        v_max_num_f32 v74, 0xc77fe000, v74
        v_cvt_f16_f32 v74, v74
        v_mul_f32 v75, v75, v253
        v_min_num_f32 v75, 0x477fe000, v75
        v_max_num_f32 v75, 0xc77fe000, v75
        v_cvt_f16_f32 v75, v75
        v_mul_f32 v76, v76, v253
        v_min_num_f32 v76, 0x477fe000, v76
        v_max_num_f32 v76, 0xc77fe000, v76
        v_cvt_f16_f32 v76, v76
        v_mul_f32 v77, v77, v253
        v_min_num_f32 v77, 0x477fe000, v77
        v_max_num_f32 v77, 0xc77fe000, v77
        v_cvt_f16_f32 v77, v77
        v_mul_f32 v78, v78, v253
        v_min_num_f32 v78, 0x477fe000, v78
        v_max_num_f32 v78, 0xc77fe000, v78
        v_cvt_f16_f32 v78, v78
        v_mul_f32 v79, v79, v253
        v_min_num_f32 v79, 0x477fe000, v79
        v_max_num_f32 v79, 0xc77fe000, v79
        v_cvt_f16_f32 v79, v79
        v_pack_b32_f16 v72, v72, v73
        v_pack_b32_f16 v73, v74, v75
        v_pack_b32_f16 v74, v76, v77
        v_pack_b32_f16 v75, v78, v79
        global_store_dwordx4 v244, v[72:75], s[4:5] offset:0
        v_mul_f32 v80, v80, v253
        v_min_num_f32 v80, 0x477fe000, v80
        v_max_num_f32 v80, 0xc77fe000, v80
        v_cvt_f16_f32 v80, v80
        v_mul_f32 v81, v81, v253
        v_min_num_f32 v81, 0x477fe000, v81
        v_max_num_f32 v81, 0xc77fe000, v81
        v_cvt_f16_f32 v81, v81
        v_mul_f32 v82, v82, v253
        v_min_num_f32 v82, 0x477fe000, v82
        v_max_num_f32 v82, 0xc77fe000, v82
        v_cvt_f16_f32 v82, v82
        v_mul_f32 v83, v83, v253
        v_min_num_f32 v83, 0x477fe000, v83
        v_max_num_f32 v83, 0xc77fe000, v83
        v_cvt_f16_f32 v83, v83
        v_mul_f32 v84, v84, v253
        v_min_num_f32 v84, 0x477fe000, v84
        v_max_num_f32 v84, 0xc77fe000, v84
        v_cvt_f16_f32 v84, v84
        v_mul_f32 v85, v85, v253
        v_min_num_f32 v85, 0x477fe000, v85
        v_max_num_f32 v85, 0xc77fe000, v85
        v_cvt_f16_f32 v85, v85
        v_mul_f32 v86, v86, v253
        v_min_num_f32 v86, 0x477fe000, v86
        v_max_num_f32 v86, 0xc77fe000, v86
        v_cvt_f16_f32 v86, v86
        v_mul_f32 v87, v87, v253
        v_min_num_f32 v87, 0x477fe000, v87
        v_max_num_f32 v87, 0xc77fe000, v87
        v_cvt_f16_f32 v87, v87
        v_pack_b32_f16 v80, v80, v81
        v_pack_b32_f16 v81, v82, v83
        v_pack_b32_f16 v82, v84, v85
        v_pack_b32_f16 v83, v86, v87
        global_store_dwordx4 v244, v[80:83], s[4:5] offset:32
        v_mul_f32 v88, v88, v253
        v_min_num_f32 v88, 0x477fe000, v88
        v_max_num_f32 v88, 0xc77fe000, v88
        v_cvt_f16_f32 v88, v88
        v_mul_f32 v89, v89, v253
        v_min_num_f32 v89, 0x477fe000, v89
        v_max_num_f32 v89, 0xc77fe000, v89
        v_cvt_f16_f32 v89, v89
        v_mul_f32 v90, v90, v253
        v_min_num_f32 v90, 0x477fe000, v90
        v_max_num_f32 v90, 0xc77fe000, v90
        v_cvt_f16_f32 v90, v90
        v_mul_f32 v91, v91, v253
        v_min_num_f32 v91, 0x477fe000, v91
        v_max_num_f32 v91, 0xc77fe000, v91
        v_cvt_f16_f32 v91, v91
        v_mul_f32 v92, v92, v253
        v_min_num_f32 v92, 0x477fe000, v92
        v_max_num_f32 v92, 0xc77fe000, v92
        v_cvt_f16_f32 v92, v92
        v_mul_f32 v93, v93, v253
        v_min_num_f32 v93, 0x477fe000, v93
        v_max_num_f32 v93, 0xc77fe000, v93
        v_cvt_f16_f32 v93, v93
        v_mul_f32 v94, v94, v253
        v_min_num_f32 v94, 0x477fe000, v94
        v_max_num_f32 v94, 0xc77fe000, v94
        v_cvt_f16_f32 v94, v94
        v_mul_f32 v95, v95, v253
        v_min_num_f32 v95, 0x477fe000, v95
        v_max_num_f32 v95, 0xc77fe000, v95
        v_cvt_f16_f32 v95, v95
        v_pack_b32_f16 v88, v88, v89
        v_pack_b32_f16 v89, v90, v91
        v_pack_b32_f16 v90, v92, v93
        v_pack_b32_f16 v91, v94, v95
        global_store_dwordx4 v244, v[88:91], s[4:5] offset:64
        v_mul_f32 v96, v96, v253
        v_min_num_f32 v96, 0x477fe000, v96
        v_max_num_f32 v96, 0xc77fe000, v96
        v_cvt_f16_f32 v96, v96
        v_mul_f32 v97, v97, v253
        v_min_num_f32 v97, 0x477fe000, v97
        v_max_num_f32 v97, 0xc77fe000, v97
        v_cvt_f16_f32 v97, v97
        v_mul_f32 v98, v98, v253
        v_min_num_f32 v98, 0x477fe000, v98
        v_max_num_f32 v98, 0xc77fe000, v98
        v_cvt_f16_f32 v98, v98
        v_mul_f32 v99, v99, v253
        v_min_num_f32 v99, 0x477fe000, v99
        v_max_num_f32 v99, 0xc77fe000, v99
        v_cvt_f16_f32 v99, v99
        v_mul_f32 v100, v100, v253
        v_min_num_f32 v100, 0x477fe000, v100
        v_max_num_f32 v100, 0xc77fe000, v100
        v_cvt_f16_f32 v100, v100
        v_mul_f32 v101, v101, v253
        v_min_num_f32 v101, 0x477fe000, v101
        v_max_num_f32 v101, 0xc77fe000, v101
        v_cvt_f16_f32 v101, v101
        v_mul_f32 v102, v102, v253
        v_min_num_f32 v102, 0x477fe000, v102
        v_max_num_f32 v102, 0xc77fe000, v102
        v_cvt_f16_f32 v102, v102
        v_mul_f32 v103, v103, v253
        v_min_num_f32 v103, 0x477fe000, v103
        v_max_num_f32 v103, 0xc77fe000, v103
        v_cvt_f16_f32 v103, v103
        v_pack_b32_f16 v96, v96, v97
        v_pack_b32_f16 v97, v98, v99
        v_pack_b32_f16 v98, v100, v101
        v_pack_b32_f16 v99, v102, v103
        global_store_dwordx4 v244, v[96:99], s[4:5] offset:96
        v_mul_f32 v104, v104, v253
        v_min_num_f32 v104, 0x477fe000, v104
        v_max_num_f32 v104, 0xc77fe000, v104
        v_cvt_f16_f32 v104, v104
        v_mul_f32 v105, v105, v253
        v_min_num_f32 v105, 0x477fe000, v105
        v_max_num_f32 v105, 0xc77fe000, v105
        v_cvt_f16_f32 v105, v105
        v_mul_f32 v106, v106, v253
        v_min_num_f32 v106, 0x477fe000, v106
        v_max_num_f32 v106, 0xc77fe000, v106
        v_cvt_f16_f32 v106, v106
        v_mul_f32 v107, v107, v253
        v_min_num_f32 v107, 0x477fe000, v107
        v_max_num_f32 v107, 0xc77fe000, v107
        v_cvt_f16_f32 v107, v107
        v_mul_f32 v108, v108, v253
        v_min_num_f32 v108, 0x477fe000, v108
        v_max_num_f32 v108, 0xc77fe000, v108
        v_cvt_f16_f32 v108, v108
        v_mul_f32 v109, v109, v253
        v_min_num_f32 v109, 0x477fe000, v109
        v_max_num_f32 v109, 0xc77fe000, v109
        v_cvt_f16_f32 v109, v109
        v_mul_f32 v110, v110, v253
        v_min_num_f32 v110, 0x477fe000, v110
        v_max_num_f32 v110, 0xc77fe000, v110
        v_cvt_f16_f32 v110, v110
        v_mul_f32 v111, v111, v253
        v_min_num_f32 v111, 0x477fe000, v111
        v_max_num_f32 v111, 0xc77fe000, v111
        v_cvt_f16_f32 v111, v111
        v_pack_b32_f16 v104, v104, v105
        v_pack_b32_f16 v105, v106, v107
        v_pack_b32_f16 v106, v108, v109
        v_pack_b32_f16 v107, v110, v111
        global_store_dwordx4 v244, v[104:107], s[4:5] offset:128
        v_mul_f32 v112, v112, v253
        v_min_num_f32 v112, 0x477fe000, v112
        v_max_num_f32 v112, 0xc77fe000, v112
        v_cvt_f16_f32 v112, v112
        v_mul_f32 v113, v113, v253
        v_min_num_f32 v113, 0x477fe000, v113
        v_max_num_f32 v113, 0xc77fe000, v113
        v_cvt_f16_f32 v113, v113
        v_mul_f32 v114, v114, v253
        v_min_num_f32 v114, 0x477fe000, v114
        v_max_num_f32 v114, 0xc77fe000, v114
        v_cvt_f16_f32 v114, v114
        v_mul_f32 v115, v115, v253
        v_min_num_f32 v115, 0x477fe000, v115
        v_max_num_f32 v115, 0xc77fe000, v115
        v_cvt_f16_f32 v115, v115
        v_mul_f32 v116, v116, v253
        v_min_num_f32 v116, 0x477fe000, v116
        v_max_num_f32 v116, 0xc77fe000, v116
        v_cvt_f16_f32 v116, v116
        v_mul_f32 v117, v117, v253
        v_min_num_f32 v117, 0x477fe000, v117
        v_max_num_f32 v117, 0xc77fe000, v117
        v_cvt_f16_f32 v117, v117
        v_mul_f32 v118, v118, v253
        v_min_num_f32 v118, 0x477fe000, v118
        v_max_num_f32 v118, 0xc77fe000, v118
        v_cvt_f16_f32 v118, v118
        v_mul_f32 v119, v119, v253
        v_min_num_f32 v119, 0x477fe000, v119
        v_max_num_f32 v119, 0xc77fe000, v119
        v_cvt_f16_f32 v119, v119
        v_pack_b32_f16 v112, v112, v113
        v_pack_b32_f16 v113, v114, v115
        v_pack_b32_f16 v114, v116, v117
        v_pack_b32_f16 v115, v118, v119
        global_store_dwordx4 v244, v[112:115], s[4:5] offset:160
        v_mul_f32 v120, v120, v253
        v_min_num_f32 v120, 0x477fe000, v120
        v_max_num_f32 v120, 0xc77fe000, v120
        v_cvt_f16_f32 v120, v120
        v_mul_f32 v121, v121, v253
        v_min_num_f32 v121, 0x477fe000, v121
        v_max_num_f32 v121, 0xc77fe000, v121
        v_cvt_f16_f32 v121, v121
        v_mul_f32 v122, v122, v253
        v_min_num_f32 v122, 0x477fe000, v122
        v_max_num_f32 v122, 0xc77fe000, v122
        v_cvt_f16_f32 v122, v122
        v_mul_f32 v123, v123, v253
        v_min_num_f32 v123, 0x477fe000, v123
        v_max_num_f32 v123, 0xc77fe000, v123
        v_cvt_f16_f32 v123, v123
        v_mul_f32 v124, v124, v253
        v_min_num_f32 v124, 0x477fe000, v124
        v_max_num_f32 v124, 0xc77fe000, v124
        v_cvt_f16_f32 v124, v124
        v_mul_f32 v125, v125, v253
        v_min_num_f32 v125, 0x477fe000, v125
        v_max_num_f32 v125, 0xc77fe000, v125
        v_cvt_f16_f32 v125, v125
        v_mul_f32 v126, v126, v253
        v_min_num_f32 v126, 0x477fe000, v126
        v_max_num_f32 v126, 0xc77fe000, v126
        v_cvt_f16_f32 v126, v126
        v_mul_f32 v127, v127, v253
        v_min_num_f32 v127, 0x477fe000, v127
        v_max_num_f32 v127, 0xc77fe000, v127
        v_cvt_f16_f32 v127, v127
        v_pack_b32_f16 v120, v120, v121
        v_pack_b32_f16 v121, v122, v123
        v_pack_b32_f16 v122, v124, v125
        v_pack_b32_f16 v123, v126, v127
        global_store_dwordx4 v244, v[120:123], s[4:5] offset:192
        v_mul_f32 v128, v128, v253
        v_min_num_f32 v128, 0x477fe000, v128
        v_max_num_f32 v128, 0xc77fe000, v128
        v_cvt_f16_f32 v128, v128
        v_mul_f32 v129, v129, v253
        v_min_num_f32 v129, 0x477fe000, v129
        v_max_num_f32 v129, 0xc77fe000, v129
        v_cvt_f16_f32 v129, v129
        v_mul_f32 v130, v130, v253
        v_min_num_f32 v130, 0x477fe000, v130
        v_max_num_f32 v130, 0xc77fe000, v130
        v_cvt_f16_f32 v130, v130
        v_mul_f32 v131, v131, v253
        v_min_num_f32 v131, 0x477fe000, v131
        v_max_num_f32 v131, 0xc77fe000, v131
        v_cvt_f16_f32 v131, v131
        v_mul_f32 v132, v132, v253
        v_min_num_f32 v132, 0x477fe000, v132
        v_max_num_f32 v132, 0xc77fe000, v132
        v_cvt_f16_f32 v132, v132
        v_mul_f32 v133, v133, v253
        v_min_num_f32 v133, 0x477fe000, v133
        v_max_num_f32 v133, 0xc77fe000, v133
        v_cvt_f16_f32 v133, v133
        v_mul_f32 v134, v134, v253
        v_min_num_f32 v134, 0x477fe000, v134
        v_max_num_f32 v134, 0xc77fe000, v134
        v_cvt_f16_f32 v134, v134
        v_mul_f32 v135, v135, v253
        v_min_num_f32 v135, 0x477fe000, v135
        v_max_num_f32 v135, 0xc77fe000, v135
        v_cvt_f16_f32 v135, v135
        v_pack_b32_f16 v128, v128, v129
        v_pack_b32_f16 v129, v130, v131
        v_pack_b32_f16 v130, v132, v133
        v_pack_b32_f16 v131, v134, v135
        global_store_dwordx4 v244, v[128:131], s[4:5] offset:224
        v_mul_f32 v136, v136, v253
        v_min_num_f32 v136, 0x477fe000, v136
        v_max_num_f32 v136, 0xc77fe000, v136
        v_cvt_f16_f32 v136, v136
        v_mul_f32 v137, v137, v253
        v_min_num_f32 v137, 0x477fe000, v137
        v_max_num_f32 v137, 0xc77fe000, v137
        v_cvt_f16_f32 v137, v137
        v_mul_f32 v138, v138, v253
        v_min_num_f32 v138, 0x477fe000, v138
        v_max_num_f32 v138, 0xc77fe000, v138
        v_cvt_f16_f32 v138, v138
        v_mul_f32 v139, v139, v253
        v_min_num_f32 v139, 0x477fe000, v139
        v_max_num_f32 v139, 0xc77fe000, v139
        v_cvt_f16_f32 v139, v139
        v_mul_f32 v140, v140, v253
        v_min_num_f32 v140, 0x477fe000, v140
        v_max_num_f32 v140, 0xc77fe000, v140
        v_cvt_f16_f32 v140, v140
        v_mul_f32 v141, v141, v253
        v_min_num_f32 v141, 0x477fe000, v141
        v_max_num_f32 v141, 0xc77fe000, v141
        v_cvt_f16_f32 v141, v141
        v_mul_f32 v142, v142, v253
        v_min_num_f32 v142, 0x477fe000, v142
        v_max_num_f32 v142, 0xc77fe000, v142
        v_cvt_f16_f32 v142, v142
        v_mul_f32 v143, v143, v253
        v_min_num_f32 v143, 0x477fe000, v143
        v_max_num_f32 v143, 0xc77fe000, v143
        v_cvt_f16_f32 v143, v143
        v_pack_b32_f16 v136, v136, v137
        v_pack_b32_f16 v137, v138, v139
        v_pack_b32_f16 v138, v140, v141
        v_pack_b32_f16 v139, v142, v143
        global_store_dwordx4 v244, v[136:139], s[4:5] offset:256
        v_mul_f32 v144, v144, v253
        v_min_num_f32 v144, 0x477fe000, v144
        v_max_num_f32 v144, 0xc77fe000, v144
        v_cvt_f16_f32 v144, v144
        v_mul_f32 v145, v145, v253
        v_min_num_f32 v145, 0x477fe000, v145
        v_max_num_f32 v145, 0xc77fe000, v145
        v_cvt_f16_f32 v145, v145
        v_mul_f32 v146, v146, v253
        v_min_num_f32 v146, 0x477fe000, v146
        v_max_num_f32 v146, 0xc77fe000, v146
        v_cvt_f16_f32 v146, v146
        v_mul_f32 v147, v147, v253
        v_min_num_f32 v147, 0x477fe000, v147
        v_max_num_f32 v147, 0xc77fe000, v147
        v_cvt_f16_f32 v147, v147
        v_mul_f32 v148, v148, v253
        v_min_num_f32 v148, 0x477fe000, v148
        v_max_num_f32 v148, 0xc77fe000, v148
        v_cvt_f16_f32 v148, v148
        v_mul_f32 v149, v149, v253
        v_min_num_f32 v149, 0x477fe000, v149
        v_max_num_f32 v149, 0xc77fe000, v149
        v_cvt_f16_f32 v149, v149
        v_mul_f32 v150, v150, v253
        v_min_num_f32 v150, 0x477fe000, v150
        v_max_num_f32 v150, 0xc77fe000, v150
        v_cvt_f16_f32 v150, v150
        v_mul_f32 v151, v151, v253
        v_min_num_f32 v151, 0x477fe000, v151
        v_max_num_f32 v151, 0xc77fe000, v151
        v_cvt_f16_f32 v151, v151
        v_pack_b32_f16 v144, v144, v145
        v_pack_b32_f16 v145, v146, v147
        v_pack_b32_f16 v146, v148, v149
        v_pack_b32_f16 v147, v150, v151
        global_store_dwordx4 v244, v[144:147], s[4:5] offset:288
        v_mul_f32 v152, v152, v253
        v_min_num_f32 v152, 0x477fe000, v152
        v_max_num_f32 v152, 0xc77fe000, v152
        v_cvt_f16_f32 v152, v152
        v_mul_f32 v153, v153, v253
        v_min_num_f32 v153, 0x477fe000, v153
        v_max_num_f32 v153, 0xc77fe000, v153
        v_cvt_f16_f32 v153, v153
        v_mul_f32 v154, v154, v253
        v_min_num_f32 v154, 0x477fe000, v154
        v_max_num_f32 v154, 0xc77fe000, v154
        v_cvt_f16_f32 v154, v154
        v_mul_f32 v155, v155, v253
        v_min_num_f32 v155, 0x477fe000, v155
        v_max_num_f32 v155, 0xc77fe000, v155
        v_cvt_f16_f32 v155, v155
        v_mul_f32 v156, v156, v253
        v_min_num_f32 v156, 0x477fe000, v156
        v_max_num_f32 v156, 0xc77fe000, v156
        v_cvt_f16_f32 v156, v156
        v_mul_f32 v157, v157, v253
        v_min_num_f32 v157, 0x477fe000, v157
        v_max_num_f32 v157, 0xc77fe000, v157
        v_cvt_f16_f32 v157, v157
        v_mul_f32 v158, v158, v253
        v_min_num_f32 v158, 0x477fe000, v158
        v_max_num_f32 v158, 0xc77fe000, v158
        v_cvt_f16_f32 v158, v158
        v_mul_f32 v159, v159, v253
        v_min_num_f32 v159, 0x477fe000, v159
        v_max_num_f32 v159, 0xc77fe000, v159
        v_cvt_f16_f32 v159, v159
        v_pack_b32_f16 v152, v152, v153
        v_pack_b32_f16 v153, v154, v155
        v_pack_b32_f16 v154, v156, v157
        v_pack_b32_f16 v155, v158, v159
        global_store_dwordx4 v244, v[152:155], s[4:5] offset:320
        v_mul_f32 v160, v160, v253
        v_min_num_f32 v160, 0x477fe000, v160
        v_max_num_f32 v160, 0xc77fe000, v160
        v_cvt_f16_f32 v160, v160
        v_mul_f32 v161, v161, v253
        v_min_num_f32 v161, 0x477fe000, v161
        v_max_num_f32 v161, 0xc77fe000, v161
        v_cvt_f16_f32 v161, v161
        v_mul_f32 v162, v162, v253
        v_min_num_f32 v162, 0x477fe000, v162
        v_max_num_f32 v162, 0xc77fe000, v162
        v_cvt_f16_f32 v162, v162
        v_mul_f32 v163, v163, v253
        v_min_num_f32 v163, 0x477fe000, v163
        v_max_num_f32 v163, 0xc77fe000, v163
        v_cvt_f16_f32 v163, v163
        v_mul_f32 v164, v164, v253
        v_min_num_f32 v164, 0x477fe000, v164
        v_max_num_f32 v164, 0xc77fe000, v164
        v_cvt_f16_f32 v164, v164
        v_mul_f32 v165, v165, v253
        v_min_num_f32 v165, 0x477fe000, v165
        v_max_num_f32 v165, 0xc77fe000, v165
        v_cvt_f16_f32 v165, v165
        v_mul_f32 v166, v166, v253
        v_min_num_f32 v166, 0x477fe000, v166
        v_max_num_f32 v166, 0xc77fe000, v166
        v_cvt_f16_f32 v166, v166
        v_mul_f32 v167, v167, v253
        v_min_num_f32 v167, 0x477fe000, v167
        v_max_num_f32 v167, 0xc77fe000, v167
        v_cvt_f16_f32 v167, v167
        v_pack_b32_f16 v160, v160, v161
        v_pack_b32_f16 v161, v162, v163
        v_pack_b32_f16 v162, v164, v165
        v_pack_b32_f16 v163, v166, v167
        global_store_dwordx4 v244, v[160:163], s[4:5] offset:352
        v_mul_f32 v168, v168, v253
        v_min_num_f32 v168, 0x477fe000, v168
        v_max_num_f32 v168, 0xc77fe000, v168
        v_cvt_f16_f32 v168, v168
        v_mul_f32 v169, v169, v253
        v_min_num_f32 v169, 0x477fe000, v169
        v_max_num_f32 v169, 0xc77fe000, v169
        v_cvt_f16_f32 v169, v169
        v_mul_f32 v170, v170, v253
        v_min_num_f32 v170, 0x477fe000, v170
        v_max_num_f32 v170, 0xc77fe000, v170
        v_cvt_f16_f32 v170, v170
        v_mul_f32 v171, v171, v253
        v_min_num_f32 v171, 0x477fe000, v171
        v_max_num_f32 v171, 0xc77fe000, v171
        v_cvt_f16_f32 v171, v171
        v_mul_f32 v172, v172, v253
        v_min_num_f32 v172, 0x477fe000, v172
        v_max_num_f32 v172, 0xc77fe000, v172
        v_cvt_f16_f32 v172, v172
        v_mul_f32 v173, v173, v253
        v_min_num_f32 v173, 0x477fe000, v173
        v_max_num_f32 v173, 0xc77fe000, v173
        v_cvt_f16_f32 v173, v173
        v_mul_f32 v174, v174, v253
        v_min_num_f32 v174, 0x477fe000, v174
        v_max_num_f32 v174, 0xc77fe000, v174
        v_cvt_f16_f32 v174, v174
        v_mul_f32 v175, v175, v253
        v_min_num_f32 v175, 0x477fe000, v175
        v_max_num_f32 v175, 0xc77fe000, v175
        v_cvt_f16_f32 v175, v175
        v_pack_b32_f16 v168, v168, v169
        v_pack_b32_f16 v169, v170, v171
        v_pack_b32_f16 v170, v172, v173
        v_pack_b32_f16 v171, v174, v175
        global_store_dwordx4 v244, v[168:171], s[4:5] offset:384
        v_mul_f32 v176, v176, v253
        v_min_num_f32 v176, 0x477fe000, v176
        v_max_num_f32 v176, 0xc77fe000, v176
        v_cvt_f16_f32 v176, v176
        v_mul_f32 v177, v177, v253
        v_min_num_f32 v177, 0x477fe000, v177
        v_max_num_f32 v177, 0xc77fe000, v177
        v_cvt_f16_f32 v177, v177
        v_mul_f32 v178, v178, v253
        v_min_num_f32 v178, 0x477fe000, v178
        v_max_num_f32 v178, 0xc77fe000, v178
        v_cvt_f16_f32 v178, v178
        v_mul_f32 v179, v179, v253
        v_min_num_f32 v179, 0x477fe000, v179
        v_max_num_f32 v179, 0xc77fe000, v179
        v_cvt_f16_f32 v179, v179
        v_mul_f32 v180, v180, v253
        v_min_num_f32 v180, 0x477fe000, v180
        v_max_num_f32 v180, 0xc77fe000, v180
        v_cvt_f16_f32 v180, v180
        v_mul_f32 v181, v181, v253
        v_min_num_f32 v181, 0x477fe000, v181
        v_max_num_f32 v181, 0xc77fe000, v181
        v_cvt_f16_f32 v181, v181
        v_mul_f32 v182, v182, v253
        v_min_num_f32 v182, 0x477fe000, v182
        v_max_num_f32 v182, 0xc77fe000, v182
        v_cvt_f16_f32 v182, v182
        v_mul_f32 v183, v183, v253
        v_min_num_f32 v183, 0x477fe000, v183
        v_max_num_f32 v183, 0xc77fe000, v183
        v_cvt_f16_f32 v183, v183
        v_pack_b32_f16 v176, v176, v177
        v_pack_b32_f16 v177, v178, v179
        v_pack_b32_f16 v178, v180, v181
        v_pack_b32_f16 v179, v182, v183
        global_store_dwordx4 v244, v[176:179], s[4:5] offset:416
        v_mul_f32 v184, v184, v253
        v_min_num_f32 v184, 0x477fe000, v184
        v_max_num_f32 v184, 0xc77fe000, v184
        v_cvt_f16_f32 v184, v184
        v_mul_f32 v185, v185, v253
        v_min_num_f32 v185, 0x477fe000, v185
        v_max_num_f32 v185, 0xc77fe000, v185
        v_cvt_f16_f32 v185, v185
        v_mul_f32 v186, v186, v253
        v_min_num_f32 v186, 0x477fe000, v186
        v_max_num_f32 v186, 0xc77fe000, v186
        v_cvt_f16_f32 v186, v186
        v_mul_f32 v187, v187, v253
        v_min_num_f32 v187, 0x477fe000, v187
        v_max_num_f32 v187, 0xc77fe000, v187
        v_cvt_f16_f32 v187, v187
        v_mul_f32 v188, v188, v253
        v_min_num_f32 v188, 0x477fe000, v188
        v_max_num_f32 v188, 0xc77fe000, v188
        v_cvt_f16_f32 v188, v188
        v_mul_f32 v189, v189, v253
        v_min_num_f32 v189, 0x477fe000, v189
        v_max_num_f32 v189, 0xc77fe000, v189
        v_cvt_f16_f32 v189, v189
        v_mul_f32 v190, v190, v253
        v_min_num_f32 v190, 0x477fe000, v190
        v_max_num_f32 v190, 0xc77fe000, v190
        v_cvt_f16_f32 v190, v190
        v_mul_f32 v191, v191, v253
        v_min_num_f32 v191, 0x477fe000, v191
        v_max_num_f32 v191, 0xc77fe000, v191
        v_cvt_f16_f32 v191, v191
        v_pack_b32_f16 v184, v184, v185
        v_pack_b32_f16 v185, v186, v187
        v_pack_b32_f16 v186, v188, v189
        v_pack_b32_f16 v187, v190, v191
        global_store_dwordx4 v244, v[184:187], s[4:5] offset:448
        v_mul_f32 v192, v192, v253
        v_min_num_f32 v192, 0x477fe000, v192
        v_max_num_f32 v192, 0xc77fe000, v192
        v_cvt_f16_f32 v192, v192
        v_mul_f32 v193, v193, v253
        v_min_num_f32 v193, 0x477fe000, v193
        v_max_num_f32 v193, 0xc77fe000, v193
        v_cvt_f16_f32 v193, v193
        v_mul_f32 v194, v194, v253
        v_min_num_f32 v194, 0x477fe000, v194
        v_max_num_f32 v194, 0xc77fe000, v194
        v_cvt_f16_f32 v194, v194
        v_mul_f32 v195, v195, v253
        v_min_num_f32 v195, 0x477fe000, v195
        v_max_num_f32 v195, 0xc77fe000, v195
        v_cvt_f16_f32 v195, v195
        v_mul_f32 v196, v196, v253
        v_min_num_f32 v196, 0x477fe000, v196
        v_max_num_f32 v196, 0xc77fe000, v196
        v_cvt_f16_f32 v196, v196
        v_mul_f32 v197, v197, v253
        v_min_num_f32 v197, 0x477fe000, v197
        v_max_num_f32 v197, 0xc77fe000, v197
        v_cvt_f16_f32 v197, v197
        v_mul_f32 v198, v198, v253
        v_min_num_f32 v198, 0x477fe000, v198
        v_max_num_f32 v198, 0xc77fe000, v198
        v_cvt_f16_f32 v198, v198
        v_mul_f32 v199, v199, v253
        v_min_num_f32 v199, 0x477fe000, v199
        v_max_num_f32 v199, 0xc77fe000, v199
        v_cvt_f16_f32 v199, v199
        v_pack_b32_f16 v192, v192, v193
        v_pack_b32_f16 v193, v194, v195
        v_pack_b32_f16 v194, v196, v197
        v_pack_b32_f16 v195, v198, v199
        global_store_dwordx4 v244, v[192:195], s[4:5] offset:480
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Ldone:
        s_mov_b32 exec_lo, s33
        s_endpgm
