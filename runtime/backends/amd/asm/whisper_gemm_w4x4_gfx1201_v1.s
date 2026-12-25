// =============================================================================
// File: whisper_gemm_w4x4_gfx1201_v1.s
// Description: gfx1201 Whisper half-precision product C = W x X^T on v_wmma_f32_16x16x16_f16, strided and batched, one wave a workgroup, with a bias, GELU, residual and half or transposed-half epilogue.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj whisper_gemm_w4x4_gfx1201_v1.s
// =============================================================================

        .text
        // s[4:5] W, s[6:7] X, s[8:9] C, s[10:11] bias, s[12:13] residual
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx2 s[12:13], s[0:1], 0x20
        // s16 N, s17 M, s18 K, s19 ldw, s20 ldx, s21 ldc, s22 flags, s23 tiles along N
        s_load_dwordx8 s[16:23], s[0:1], 0x28
        // s24 tiles a batch, s25 .. s27 the batch strides of W, X and C
        s_load_dwordx4 s[24:27], s[0:1], 0x48
        s_wait_kmcnt 0x0
        s_mov_b32 s28, ttmp9
        v_mov_b32 v5, s28
        v_cvt_f32_u32 v3, s24
        v_rcp_iflag_f32 v3, v3
        s_nop 1
        v_mul_f32 v3, 0x3f7ffffc, v3
        v_cvt_f32_u32 v4, v5
        v_mul_f32 v3, v4, v3
        v_trunc_f32 v3, v3
        v_cvt_u32_f32 v3, v3
        v_mul_lo_u32 v4, s24, v3
        v_sub_u32 v4, v5, v4
        v_cmp_ge_u32 vcc_lo, v4, s24
        v_mov_b32 v5, s24
        v_cndmask_b32 v5, 0, v5, vcc_lo
        v_sub_u32 v4, v4, v5
        v_mov_b32 v5, 1
        v_cndmask_b32 v5, 0, v5, vcc_lo
        v_add_u32 v3, v3, v5
        v_readfirstlane_b32 s29, v3
        v_mov_b32 v7, v4
        v_cvt_f32_u32 v5, s23
        v_rcp_iflag_f32 v5, v5
        s_nop 1
        v_mul_f32 v5, 0x3f7ffffc, v5
        v_cvt_f32_u32 v6, v7
        v_mul_f32 v5, v6, v5
        v_trunc_f32 v5, v5
        v_cvt_u32_f32 v5, v5
        v_mul_lo_u32 v6, s23, v5
        v_sub_u32 v6, v7, v6
        v_cmp_ge_u32 vcc_lo, v6, s23
        v_mov_b32 v7, s23
        s_wait_alu 0xfffd
        v_cndmask_b32 v7, 0, v7, vcc_lo
        v_sub_u32 v6, v6, v7
        v_mov_b32 v7, 1
        v_cndmask_b32 v7, 0, v7, vcc_lo
        v_add_u32 v5, v5, v7
        v_readfirstlane_b32 s30, v5
        v_readfirstlane_b32 s31, v6
        // s32 the first n, s33 the first m
        s_mul_i32 s32, s31, 64
        s_mul_i32 s33, s30, 64
        // the batch's operands
        s_mul_i32 s35, s29, s25
        s_lshl_b32 s35, s35, 1
        s_add_u32 s4, s4, s35
        s_addc_u32 s5, s5, 0
        s_mul_i32 s35, s29, s26
        s_lshl_b32 s35, s35, 1
        s_add_u32 s6, s6, s35
        s_addc_u32 s7, s7, 0
        s_mul_i32 s35, s29, s27
        s_and_b32 s36, s22, 6
        s_cmp_eq_u32 s36, 0
        s_cselect_b32 s36, 2, 1
        s_lshl_b32 s37, s35, s36
        s_add_u32 s8, s8, s37
        s_addc_u32 s9, s9, 0
        s_cmp_eq_u64 s[12:13], 0
        s_cbranch_scc1 .Lno_residual_base
        s_lshl_b32 s37, s35, 2
        s_add_u32 s12, s12, s37
        s_addc_u32 s13, s13, 0
.Lno_residual_base:
        // v1 the lane's row in a tile, v2 its half of a k step, v7 that half's bytes
        v_and_b32 v1, 15, v0
        v_lshrrev_b32 v2, 4, v0
        v_lshlrev_b32 v7, 4, v2
        s_add_i32 s35, s16, -1
        s_add_i32 s36, s17, -1
        v_add_u32 v3, s32, v1
        v_add_u32 v3, 0, v3
        v_min_u32 v3, s35, v3
        v_mul_lo_u32 v3, v3, s19
        v_lshlrev_b32 v3, 1, v3
        v_add_u32 v200, v3, v7
        v_add_u32 v3, s32, v1
        v_add_u32 v3, 16, v3
        v_min_u32 v3, s35, v3
        v_mul_lo_u32 v3, v3, s19
        v_lshlrev_b32 v3, 1, v3
        v_add_u32 v201, v3, v7
        v_add_u32 v3, s32, v1
        v_add_u32 v3, 32, v3
        v_min_u32 v3, s35, v3
        v_mul_lo_u32 v3, v3, s19
        v_lshlrev_b32 v3, 1, v3
        v_add_u32 v202, v3, v7
        v_add_u32 v3, s32, v1
        v_add_u32 v3, 48, v3
        v_min_u32 v3, s35, v3
        v_mul_lo_u32 v3, v3, s19
        v_lshlrev_b32 v3, 1, v3
        v_add_u32 v203, v3, v7
        v_add_u32 v3, s33, v1
        v_add_u32 v3, 0, v3
        v_min_u32 v3, s36, v3
        v_mul_lo_u32 v3, v3, s20
        v_lshlrev_b32 v3, 1, v3
        v_add_u32 v204, v3, v7
        v_add_u32 v3, s33, v1
        v_add_u32 v3, 16, v3
        v_min_u32 v3, s36, v3
        v_mul_lo_u32 v3, v3, s20
        v_lshlrev_b32 v3, 1, v3
        v_add_u32 v205, v3, v7
        v_add_u32 v3, s33, v1
        v_add_u32 v3, 32, v3
        v_min_u32 v3, s36, v3
        v_mul_lo_u32 v3, v3, s20
        v_lshlrev_b32 v3, 1, v3
        v_add_u32 v206, v3, v7
        v_add_u32 v3, s33, v1
        v_add_u32 v3, 48, v3
        v_min_u32 v3, s36, v3
        v_mul_lo_u32 v3, v3, s20
        v_lshlrev_b32 v3, 1, v3
        v_add_u32 v207, v3, v7
        v_mov_b32 v8, 0
        v_mov_b32 v9, 0
        v_mov_b32 v10, 0
        v_mov_b32 v11, 0
        v_mov_b32 v12, 0
        v_mov_b32 v13, 0
        v_mov_b32 v14, 0
        v_mov_b32 v15, 0
        v_mov_b32 v16, 0
        v_mov_b32 v17, 0
        v_mov_b32 v18, 0
        v_mov_b32 v19, 0
        v_mov_b32 v20, 0
        v_mov_b32 v21, 0
        v_mov_b32 v22, 0
        v_mov_b32 v23, 0
        v_mov_b32 v24, 0
        v_mov_b32 v25, 0
        v_mov_b32 v26, 0
        v_mov_b32 v27, 0
        v_mov_b32 v28, 0
        v_mov_b32 v29, 0
        v_mov_b32 v30, 0
        v_mov_b32 v31, 0
        v_mov_b32 v32, 0
        v_mov_b32 v33, 0
        v_mov_b32 v34, 0
        v_mov_b32 v35, 0
        v_mov_b32 v36, 0
        v_mov_b32 v37, 0
        v_mov_b32 v38, 0
        v_mov_b32 v39, 0
        v_mov_b32 v40, 0
        v_mov_b32 v41, 0
        v_mov_b32 v42, 0
        v_mov_b32 v43, 0
        v_mov_b32 v44, 0
        v_mov_b32 v45, 0
        v_mov_b32 v46, 0
        v_mov_b32 v47, 0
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
        v_mov_b32 v64, 0
        v_mov_b32 v65, 0
        v_mov_b32 v66, 0
        v_mov_b32 v67, 0
        v_mov_b32 v68, 0
        v_mov_b32 v69, 0
        v_mov_b32 v70, 0
        v_mov_b32 v71, 0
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
        // s34 the stages of k; one stage is always in flight ahead of the products
        s_lshr_b32 s34, s18, 4
        global_load_dwordx4 v[136:139], v200, s[4:5] offset:0
        global_load_dwordx4 v[140:143], v201, s[4:5] offset:0
        global_load_dwordx4 v[144:147], v202, s[4:5] offset:0
        global_load_dwordx4 v[148:151], v203, s[4:5] offset:0
        global_load_dwordx4 v[152:155], v204, s[6:7] offset:0
        global_load_dwordx4 v[156:159], v205, s[6:7] offset:0
        global_load_dwordx4 v[160:163], v206, s[6:7] offset:0
        global_load_dwordx4 v[164:167], v207, s[6:7] offset:0
        s_add_u32 s4, s4, 32
        s_addc_u32 s5, s5, 0
        s_add_u32 s6, s6, 32
        s_addc_u32 s7, s7, 0
.Lstep_a:
        s_wait_alu 0xfffe
        s_sub_u32 s34, s34, 1
        s_wait_alu 0xfffe
        s_cmp_eq_u32 s34, 0
        s_cbranch_scc1 .Llast_a
        global_load_dwordx4 v[168:171], v200, s[4:5] offset:0
        global_load_dwordx4 v[172:175], v201, s[4:5] offset:0
        global_load_dwordx4 v[176:179], v202, s[4:5] offset:0
        global_load_dwordx4 v[180:183], v203, s[4:5] offset:0
        global_load_dwordx4 v[184:187], v204, s[6:7] offset:0
        global_load_dwordx4 v[188:191], v205, s[6:7] offset:0
        global_load_dwordx4 v[192:195], v206, s[6:7] offset:0
        global_load_dwordx4 v[196:199], v207, s[6:7] offset:0
        s_add_u32 s4, s4, 32
        s_addc_u32 s5, s5, 0
        s_add_u32 s6, s6, 32
        s_addc_u32 s7, s7, 0
        s_wait_loadcnt 0x8
        v_wmma_f32_16x16x16_f16 v[8:15], v[136:139], v[152:155], v[8:15]
        v_wmma_f32_16x16x16_f16 v[16:23], v[136:139], v[156:159], v[16:23]
        v_wmma_f32_16x16x16_f16 v[24:31], v[136:139], v[160:163], v[24:31]
        v_wmma_f32_16x16x16_f16 v[32:39], v[136:139], v[164:167], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[140:143], v[152:155], v[40:47]
        v_wmma_f32_16x16x16_f16 v[48:55], v[140:143], v[156:159], v[48:55]
        v_wmma_f32_16x16x16_f16 v[56:63], v[140:143], v[160:163], v[56:63]
        v_wmma_f32_16x16x16_f16 v[64:71], v[140:143], v[164:167], v[64:71]
        v_wmma_f32_16x16x16_f16 v[72:79], v[144:147], v[152:155], v[72:79]
        v_wmma_f32_16x16x16_f16 v[80:87], v[144:147], v[156:159], v[80:87]
        v_wmma_f32_16x16x16_f16 v[88:95], v[144:147], v[160:163], v[88:95]
        v_wmma_f32_16x16x16_f16 v[96:103], v[144:147], v[164:167], v[96:103]
        v_wmma_f32_16x16x16_f16 v[104:111], v[148:151], v[152:155], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[148:151], v[156:159], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[148:151], v[160:163], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[148:151], v[164:167], v[128:135]
        s_sub_u32 s34, s34, 1
        s_wait_alu 0xfffe
        s_cmp_eq_u32 s34, 0
        s_cbranch_scc1 .Llast_b
        global_load_dwordx4 v[136:139], v200, s[4:5] offset:0
        global_load_dwordx4 v[140:143], v201, s[4:5] offset:0
        global_load_dwordx4 v[144:147], v202, s[4:5] offset:0
        global_load_dwordx4 v[148:151], v203, s[4:5] offset:0
        global_load_dwordx4 v[152:155], v204, s[6:7] offset:0
        global_load_dwordx4 v[156:159], v205, s[6:7] offset:0
        global_load_dwordx4 v[160:163], v206, s[6:7] offset:0
        global_load_dwordx4 v[164:167], v207, s[6:7] offset:0
        s_add_u32 s4, s4, 32
        s_addc_u32 s5, s5, 0
        s_add_u32 s6, s6, 32
        s_addc_u32 s7, s7, 0
        s_wait_loadcnt 0x8
        v_wmma_f32_16x16x16_f16 v[8:15], v[168:171], v[184:187], v[8:15]
        v_wmma_f32_16x16x16_f16 v[16:23], v[168:171], v[188:191], v[16:23]
        v_wmma_f32_16x16x16_f16 v[24:31], v[168:171], v[192:195], v[24:31]
        v_wmma_f32_16x16x16_f16 v[32:39], v[168:171], v[196:199], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[172:175], v[184:187], v[40:47]
        v_wmma_f32_16x16x16_f16 v[48:55], v[172:175], v[188:191], v[48:55]
        v_wmma_f32_16x16x16_f16 v[56:63], v[172:175], v[192:195], v[56:63]
        v_wmma_f32_16x16x16_f16 v[64:71], v[172:175], v[196:199], v[64:71]
        v_wmma_f32_16x16x16_f16 v[72:79], v[176:179], v[184:187], v[72:79]
        v_wmma_f32_16x16x16_f16 v[80:87], v[176:179], v[188:191], v[80:87]
        v_wmma_f32_16x16x16_f16 v[88:95], v[176:179], v[192:195], v[88:95]
        v_wmma_f32_16x16x16_f16 v[96:103], v[176:179], v[196:199], v[96:103]
        v_wmma_f32_16x16x16_f16 v[104:111], v[180:183], v[184:187], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[180:183], v[188:191], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[180:183], v[192:195], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[180:183], v[196:199], v[128:135]
        s_branch .Lstep_a
.Llast_a:
        s_wait_loadcnt 0x0
        v_wmma_f32_16x16x16_f16 v[8:15], v[136:139], v[152:155], v[8:15]
        v_wmma_f32_16x16x16_f16 v[16:23], v[136:139], v[156:159], v[16:23]
        v_wmma_f32_16x16x16_f16 v[24:31], v[136:139], v[160:163], v[24:31]
        v_wmma_f32_16x16x16_f16 v[32:39], v[136:139], v[164:167], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[140:143], v[152:155], v[40:47]
        v_wmma_f32_16x16x16_f16 v[48:55], v[140:143], v[156:159], v[48:55]
        v_wmma_f32_16x16x16_f16 v[56:63], v[140:143], v[160:163], v[56:63]
        v_wmma_f32_16x16x16_f16 v[64:71], v[140:143], v[164:167], v[64:71]
        v_wmma_f32_16x16x16_f16 v[72:79], v[144:147], v[152:155], v[72:79]
        v_wmma_f32_16x16x16_f16 v[80:87], v[144:147], v[156:159], v[80:87]
        v_wmma_f32_16x16x16_f16 v[88:95], v[144:147], v[160:163], v[88:95]
        v_wmma_f32_16x16x16_f16 v[96:103], v[144:147], v[164:167], v[96:103]
        v_wmma_f32_16x16x16_f16 v[104:111], v[148:151], v[152:155], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[148:151], v[156:159], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[148:151], v[160:163], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[148:151], v[164:167], v[128:135]
        s_branch .Lepilogue
.Llast_b:
        s_wait_loadcnt 0x0
        v_wmma_f32_16x16x16_f16 v[8:15], v[168:171], v[184:187], v[8:15]
        v_wmma_f32_16x16x16_f16 v[16:23], v[168:171], v[188:191], v[16:23]
        v_wmma_f32_16x16x16_f16 v[24:31], v[168:171], v[192:195], v[24:31]
        v_wmma_f32_16x16x16_f16 v[32:39], v[168:171], v[196:199], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[172:175], v[184:187], v[40:47]
        v_wmma_f32_16x16x16_f16 v[48:55], v[172:175], v[188:191], v[48:55]
        v_wmma_f32_16x16x16_f16 v[56:63], v[172:175], v[192:195], v[56:63]
        v_wmma_f32_16x16x16_f16 v[64:71], v[172:175], v[196:199], v[64:71]
        v_wmma_f32_16x16x16_f16 v[72:79], v[176:179], v[184:187], v[72:79]
        v_wmma_f32_16x16x16_f16 v[80:87], v[176:179], v[188:191], v[80:87]
        v_wmma_f32_16x16x16_f16 v[88:95], v[176:179], v[192:195], v[88:95]
        v_wmma_f32_16x16x16_f16 v[96:103], v[176:179], v[196:199], v[96:103]
        v_wmma_f32_16x16x16_f16 v[104:111], v[180:183], v[184:187], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[180:183], v[188:191], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[180:183], v[192:195], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[180:183], v[196:199], v[128:135]
.Lepilogue:
        // s38 the ldc in bytes of a half row, for the transposed store
        s_lshl_b32 s38, s21, 1
        // tile 0 0: n = first n + 16i + 8 half, m = first m + 16j + row
        v_lshlrev_b32 v208, 3, v2
        v_add_u32 v208, s32, v208
        v_add_u32 v208, 0, v208
        v_add_u32 v209, s33, v1
        v_add_u32 v209, 0, v209
        v_cmp_gt_u32 vcc_lo, s16, v208
        v_cmp_gt_u32 s40, s17, v209
        s_and_b32 vcc_lo, vcc_lo, s40
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s41, vcc_lo
        s_cbranch_execz .Lskip_0_0
        s_cmp_eq_u64 s[10:11], 0
        s_cbranch_scc1 .Lno_bias_0_0
        v_lshlrev_b32 v210, 2, v208
        global_load_dwordx4 v[212:215], v210, s[10:11]
        global_load_dwordx4 v[216:219], v210, s[10:11] offset:16
        s_wait_loadcnt 0x0
        v_add_f32 v8, v8, v212
        v_add_f32 v9, v9, v213
        v_add_f32 v10, v10, v214
        v_add_f32 v11, v11, v215
        v_add_f32 v12, v12, v216
        v_add_f32 v13, v13, v217
        v_add_f32 v14, v14, v218
        v_add_f32 v15, v15, v219
.Lno_bias_0_0:
        s_bitcmp1_b32 s22, 0
        s_cbranch_scc0 .Lno_gelu_0_0
        s_bitcmp1_b32 s22, 3
        s_cbranch_scc1 .Lgelu_tanh_0_0
        v_mul_f32_e64 v220, |v8|, 0x3f3504f3
        v_mov_b32 v221, 0x38349f61
        v_fma_f32 v221, v221, v220, 0x399100c1
        v_fma_f32 v221, v221, v220, 0x391f6662
        v_fma_f32 v221, v221, v220, 0x3c17e3ef
        v_fma_f32 v221, v221, v220, 0x3d2d3083
        v_fma_f32 v221, v221, v220, 0x3d906eba
        v_fma_f32 v221, v221, v220, 1.0
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_rcp_f32 v222, v221
        v_sub_f32 v223, 2.0, v222
        v_cmp_gt_f32 vcc_lo, 0, v8
        s_wait_alu 0xfffd
        v_cndmask_b32 v223, v223, v222, vcc_lo
        v_mul_f32 v8, v8, v223
        v_mul_f32 v8, 0.5, v8
        v_mul_f32_e64 v220, |v9|, 0x3f3504f3
        v_mov_b32 v221, 0x38349f61
        v_fma_f32 v221, v221, v220, 0x399100c1
        v_fma_f32 v221, v221, v220, 0x391f6662
        v_fma_f32 v221, v221, v220, 0x3c17e3ef
        v_fma_f32 v221, v221, v220, 0x3d2d3083
        v_fma_f32 v221, v221, v220, 0x3d906eba
        v_fma_f32 v221, v221, v220, 1.0
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_rcp_f32 v222, v221
        v_sub_f32 v223, 2.0, v222
        v_cmp_gt_f32 vcc_lo, 0, v9
        s_wait_alu 0xfffd
        v_cndmask_b32 v223, v223, v222, vcc_lo
        v_mul_f32 v9, v9, v223
        v_mul_f32 v9, 0.5, v9
        v_mul_f32_e64 v220, |v10|, 0x3f3504f3
        v_mov_b32 v221, 0x38349f61
        v_fma_f32 v221, v221, v220, 0x399100c1
        v_fma_f32 v221, v221, v220, 0x391f6662
        v_fma_f32 v221, v221, v220, 0x3c17e3ef
        v_fma_f32 v221, v221, v220, 0x3d2d3083
        v_fma_f32 v221, v221, v220, 0x3d906eba
        v_fma_f32 v221, v221, v220, 1.0
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_rcp_f32 v222, v221
        v_sub_f32 v223, 2.0, v222
        v_cmp_gt_f32 vcc_lo, 0, v10
        s_wait_alu 0xfffd
        v_cndmask_b32 v223, v223, v222, vcc_lo
        v_mul_f32 v10, v10, v223
        v_mul_f32 v10, 0.5, v10
        v_mul_f32_e64 v220, |v11|, 0x3f3504f3
        v_mov_b32 v221, 0x38349f61
        v_fma_f32 v221, v221, v220, 0x399100c1
        v_fma_f32 v221, v221, v220, 0x391f6662
        v_fma_f32 v221, v221, v220, 0x3c17e3ef
        v_fma_f32 v221, v221, v220, 0x3d2d3083
        v_fma_f32 v221, v221, v220, 0x3d906eba
        v_fma_f32 v221, v221, v220, 1.0
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_rcp_f32 v222, v221
        v_sub_f32 v223, 2.0, v222
        v_cmp_gt_f32 vcc_lo, 0, v11
        s_wait_alu 0xfffd
        v_cndmask_b32 v223, v223, v222, vcc_lo
        v_mul_f32 v11, v11, v223
        v_mul_f32 v11, 0.5, v11
        v_mul_f32_e64 v220, |v12|, 0x3f3504f3
        v_mov_b32 v221, 0x38349f61
        v_fma_f32 v221, v221, v220, 0x399100c1
        v_fma_f32 v221, v221, v220, 0x391f6662
        v_fma_f32 v221, v221, v220, 0x3c17e3ef
        v_fma_f32 v221, v221, v220, 0x3d2d3083
        v_fma_f32 v221, v221, v220, 0x3d906eba
        v_fma_f32 v221, v221, v220, 1.0
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_rcp_f32 v222, v221
        v_sub_f32 v223, 2.0, v222
        v_cmp_gt_f32 vcc_lo, 0, v12
        s_wait_alu 0xfffd
        v_cndmask_b32 v223, v223, v222, vcc_lo
        v_mul_f32 v12, v12, v223
        v_mul_f32 v12, 0.5, v12
        v_mul_f32_e64 v220, |v13|, 0x3f3504f3
        v_mov_b32 v221, 0x38349f61
        v_fma_f32 v221, v221, v220, 0x399100c1
        v_fma_f32 v221, v221, v220, 0x391f6662
        v_fma_f32 v221, v221, v220, 0x3c17e3ef
        v_fma_f32 v221, v221, v220, 0x3d2d3083
        v_fma_f32 v221, v221, v220, 0x3d906eba
        v_fma_f32 v221, v221, v220, 1.0
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_rcp_f32 v222, v221
        v_sub_f32 v223, 2.0, v222
        v_cmp_gt_f32 vcc_lo, 0, v13
        s_wait_alu 0xfffd
        v_cndmask_b32 v223, v223, v222, vcc_lo
        v_mul_f32 v13, v13, v223
        v_mul_f32 v13, 0.5, v13
        v_mul_f32_e64 v220, |v14|, 0x3f3504f3
        v_mov_b32 v221, 0x38349f61
        v_fma_f32 v221, v221, v220, 0x399100c1
        v_fma_f32 v221, v221, v220, 0x391f6662
        v_fma_f32 v221, v221, v220, 0x3c17e3ef
        v_fma_f32 v221, v221, v220, 0x3d2d3083
        v_fma_f32 v221, v221, v220, 0x3d906eba
        v_fma_f32 v221, v221, v220, 1.0
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_rcp_f32 v222, v221
        v_sub_f32 v223, 2.0, v222
        v_cmp_gt_f32 vcc_lo, 0, v14
        s_wait_alu 0xfffd
        v_cndmask_b32 v223, v223, v222, vcc_lo
        v_mul_f32 v14, v14, v223
        v_mul_f32 v14, 0.5, v14
        v_mul_f32_e64 v220, |v15|, 0x3f3504f3
        v_mov_b32 v221, 0x38349f61
        v_fma_f32 v221, v221, v220, 0x399100c1
        v_fma_f32 v221, v221, v220, 0x391f6662
        v_fma_f32 v221, v221, v220, 0x3c17e3ef
        v_fma_f32 v221, v221, v220, 0x3d2d3083
        v_fma_f32 v221, v221, v220, 0x3d906eba
        v_fma_f32 v221, v221, v220, 1.0
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_rcp_f32 v222, v221
        v_sub_f32 v223, 2.0, v222
        v_cmp_gt_f32 vcc_lo, 0, v15
        s_wait_alu 0xfffd
        v_cndmask_b32 v223, v223, v222, vcc_lo
        v_mul_f32 v15, v15, v223
        v_mul_f32 v15, 0.5, v15
        s_branch .Lno_gelu_0_0
.Lgelu_tanh_0_0:
        v_mul_f32 v220, v8, v8
        v_mul_f32 v220, v220, v8
        v_fma_f32 v220, 0x3d372713, v220, v8
        v_mul_f32 v220, 0xc0135761, v220
        v_exp_f32 v220, v220
        v_add_f32 v220, 1.0, v220
        v_rcp_f32 v220, v220
        v_mul_f32 v8, v8, v220
        v_mul_f32 v220, v9, v9
        v_mul_f32 v220, v220, v9
        v_fma_f32 v220, 0x3d372713, v220, v9
        v_mul_f32 v220, 0xc0135761, v220
        v_exp_f32 v220, v220
        v_add_f32 v220, 1.0, v220
        v_rcp_f32 v220, v220
        v_mul_f32 v9, v9, v220
        v_mul_f32 v220, v10, v10
        v_mul_f32 v220, v220, v10
        v_fma_f32 v220, 0x3d372713, v220, v10
        v_mul_f32 v220, 0xc0135761, v220
        v_exp_f32 v220, v220
        v_add_f32 v220, 1.0, v220
        v_rcp_f32 v220, v220
        v_mul_f32 v10, v10, v220
        v_mul_f32 v220, v11, v11
        v_mul_f32 v220, v220, v11
        v_fma_f32 v220, 0x3d372713, v220, v11
        v_mul_f32 v220, 0xc0135761, v220
        v_exp_f32 v220, v220
        v_add_f32 v220, 1.0, v220
        v_rcp_f32 v220, v220
        v_mul_f32 v11, v11, v220
        v_mul_f32 v220, v12, v12
        v_mul_f32 v220, v220, v12
        v_fma_f32 v220, 0x3d372713, v220, v12
        v_mul_f32 v220, 0xc0135761, v220
        v_exp_f32 v220, v220
        v_add_f32 v220, 1.0, v220
        v_rcp_f32 v220, v220
        v_mul_f32 v12, v12, v220
        v_mul_f32 v220, v13, v13
        v_mul_f32 v220, v220, v13
        v_fma_f32 v220, 0x3d372713, v220, v13
        v_mul_f32 v220, 0xc0135761, v220
        v_exp_f32 v220, v220
        v_add_f32 v220, 1.0, v220
        v_rcp_f32 v220, v220
        v_mul_f32 v13, v13, v220
        v_mul_f32 v220, v14, v14
        v_mul_f32 v220, v220, v14
        v_fma_f32 v220, 0x3d372713, v220, v14
        v_mul_f32 v220, 0xc0135761, v220
        v_exp_f32 v220, v220
        v_add_f32 v220, 1.0, v220
        v_rcp_f32 v220, v220
        v_mul_f32 v14, v14, v220
        v_mul_f32 v220, v15, v15
        v_mul_f32 v220, v220, v15
        v_fma_f32 v220, 0x3d372713, v220, v15
        v_mul_f32 v220, 0xc0135761, v220
        v_exp_f32 v220, v220
        v_add_f32 v220, 1.0, v220
        v_rcp_f32 v220, v220
        v_mul_f32 v15, v15, v220
.Lno_gelu_0_0:
        s_bitcmp1_b32 s22, 2
        s_cbranch_scc1 .Ltransposed_0_0
        // the row-major offset (m ldc + n)
        v_mul_lo_u32 v210, v209, s21
        v_add_u32 v210, v210, v208
        s_bitcmp1_b32 s22, 1
        s_cbranch_scc1 .Lhalf_0_0
        v_lshlrev_b32 v210, 2, v210
        s_cmp_eq_u64 s[12:13], 0
        s_cbranch_scc1 .Lno_residual_0_0
        global_load_dwordx4 v[212:215], v210, s[12:13]
        global_load_dwordx4 v[216:219], v210, s[12:13] offset:16
        s_wait_loadcnt 0x0
        v_add_f32 v8, v212, v8
        v_add_f32 v9, v213, v9
        v_add_f32 v10, v214, v10
        v_add_f32 v11, v215, v11
        v_add_f32 v12, v216, v12
        v_add_f32 v13, v217, v13
        v_add_f32 v14, v218, v14
        v_add_f32 v15, v219, v15
.Lno_residual_0_0:
        global_store_dwordx4 v210, v[8:11], s[8:9]
        global_store_dwordx4 v210, v[12:15], s[8:9] offset:16
        s_branch .Lstored_0_0
.Lhalf_0_0:
        v_lshlrev_b32 v210, 1, v210
        v_cvt_f16_f32 v8, v8
        v_cvt_f16_f32 v9, v9
        v_cvt_f16_f32 v10, v10
        v_cvt_f16_f32 v11, v11
        v_cvt_f16_f32 v12, v12
        v_cvt_f16_f32 v13, v13
        v_cvt_f16_f32 v14, v14
        v_cvt_f16_f32 v15, v15
        v_pack_b32_f16 v212, v8, v9
        v_pack_b32_f16 v213, v10, v11
        v_pack_b32_f16 v214, v12, v13
        v_pack_b32_f16 v215, v14, v15
        global_store_dwordx4 v210, v[212:215], s[8:9]
        s_branch .Lstored_0_0
.Ltransposed_0_0:
        // C[n][m] at n ldc + m, the eight n a lane holds one ldc apart
        v_mul_lo_u32 v210, v208, s21
        v_add_u32 v210, v210, v209
        v_lshlrev_b32 v210, 1, v210
        v_cvt_f16_f32 v8, v8
        global_store_short v210, v8, s[8:9]
        v_add_u32 v210, s38, v210
        v_cvt_f16_f32 v9, v9
        global_store_short v210, v9, s[8:9]
        v_add_u32 v210, s38, v210
        v_cvt_f16_f32 v10, v10
        global_store_short v210, v10, s[8:9]
        v_add_u32 v210, s38, v210
        v_cvt_f16_f32 v11, v11
        global_store_short v210, v11, s[8:9]
        v_add_u32 v210, s38, v210
        v_cvt_f16_f32 v12, v12
        global_store_short v210, v12, s[8:9]
        v_add_u32 v210, s38, v210
        v_cvt_f16_f32 v13, v13
        global_store_short v210, v13, s[8:9]
        v_add_u32 v210, s38, v210
        v_cvt_f16_f32 v14, v14
        global_store_short v210, v14, s[8:9]
        v_add_u32 v210, s38, v210
        v_cvt_f16_f32 v15, v15
        global_store_short v210, v15, s[8:9]
        v_add_u32 v210, s38, v210
.Lstored_0_0:
.Lskip_0_0:
        s_mov_b32 exec_lo, s41
        // tile 0 1: n = first n + 16i + 8 half, m = first m + 16j + row
        v_lshlrev_b32 v208, 3, v2
        v_add_u32 v208, s32, v208
        v_add_u32 v208, 0, v208
        v_add_u32 v209, s33, v1
        v_add_u32 v209, 16, v209
        v_cmp_gt_u32 vcc_lo, s16, v208
        v_cmp_gt_u32 s40, s17, v209
        s_and_b32 vcc_lo, vcc_lo, s40
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s41, vcc_lo
        s_cbranch_execz .Lskip_0_1
        s_cmp_eq_u64 s[10:11], 0
        s_cbranch_scc1 .Lno_bias_0_1
        v_lshlrev_b32 v210, 2, v208
        global_load_dwordx4 v[212:215], v210, s[10:11]
        global_load_dwordx4 v[216:219], v210, s[10:11] offset:16
        s_wait_loadcnt 0x0
        v_add_f32 v16, v16, v212
        v_add_f32 v17, v17, v213
        v_add_f32 v18, v18, v214
        v_add_f32 v19, v19, v215
        v_add_f32 v20, v20, v216
        v_add_f32 v21, v21, v217
        v_add_f32 v22, v22, v218
        v_add_f32 v23, v23, v219
.Lno_bias_0_1:
        s_bitcmp1_b32 s22, 0
        s_cbranch_scc0 .Lno_gelu_0_1
        s_bitcmp1_b32 s22, 3
        s_cbranch_scc1 .Lgelu_tanh_0_1
        v_mul_f32_e64 v220, |v16|, 0x3f3504f3
        v_mov_b32 v221, 0x38349f61
        v_fma_f32 v221, v221, v220, 0x399100c1
        v_fma_f32 v221, v221, v220, 0x391f6662
        v_fma_f32 v221, v221, v220, 0x3c17e3ef
        v_fma_f32 v221, v221, v220, 0x3d2d3083
        v_fma_f32 v221, v221, v220, 0x3d906eba
        v_fma_f32 v221, v221, v220, 1.0
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_rcp_f32 v222, v221
        v_sub_f32 v223, 2.0, v222
        v_cmp_gt_f32 vcc_lo, 0, v16
        s_wait_alu 0xfffd
        v_cndmask_b32 v223, v223, v222, vcc_lo
        v_mul_f32 v16, v16, v223
        v_mul_f32 v16, 0.5, v16
        v_mul_f32_e64 v220, |v17|, 0x3f3504f3
        v_mov_b32 v221, 0x38349f61
        v_fma_f32 v221, v221, v220, 0x399100c1
        v_fma_f32 v221, v221, v220, 0x391f6662
        v_fma_f32 v221, v221, v220, 0x3c17e3ef
        v_fma_f32 v221, v221, v220, 0x3d2d3083
        v_fma_f32 v221, v221, v220, 0x3d906eba
        v_fma_f32 v221, v221, v220, 1.0
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_rcp_f32 v222, v221
        v_sub_f32 v223, 2.0, v222
        v_cmp_gt_f32 vcc_lo, 0, v17
        s_wait_alu 0xfffd
        v_cndmask_b32 v223, v223, v222, vcc_lo
        v_mul_f32 v17, v17, v223
        v_mul_f32 v17, 0.5, v17
        v_mul_f32_e64 v220, |v18|, 0x3f3504f3
        v_mov_b32 v221, 0x38349f61
        v_fma_f32 v221, v221, v220, 0x399100c1
        v_fma_f32 v221, v221, v220, 0x391f6662
        v_fma_f32 v221, v221, v220, 0x3c17e3ef
        v_fma_f32 v221, v221, v220, 0x3d2d3083
        v_fma_f32 v221, v221, v220, 0x3d906eba
        v_fma_f32 v221, v221, v220, 1.0
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_rcp_f32 v222, v221
        v_sub_f32 v223, 2.0, v222
        v_cmp_gt_f32 vcc_lo, 0, v18
        s_wait_alu 0xfffd
        v_cndmask_b32 v223, v223, v222, vcc_lo
        v_mul_f32 v18, v18, v223
        v_mul_f32 v18, 0.5, v18
        v_mul_f32_e64 v220, |v19|, 0x3f3504f3
        v_mov_b32 v221, 0x38349f61
        v_fma_f32 v221, v221, v220, 0x399100c1
        v_fma_f32 v221, v221, v220, 0x391f6662
        v_fma_f32 v221, v221, v220, 0x3c17e3ef
        v_fma_f32 v221, v221, v220, 0x3d2d3083
        v_fma_f32 v221, v221, v220, 0x3d906eba
        v_fma_f32 v221, v221, v220, 1.0
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_rcp_f32 v222, v221
        v_sub_f32 v223, 2.0, v222
        v_cmp_gt_f32 vcc_lo, 0, v19
        s_wait_alu 0xfffd
        v_cndmask_b32 v223, v223, v222, vcc_lo
        v_mul_f32 v19, v19, v223
        v_mul_f32 v19, 0.5, v19
        v_mul_f32_e64 v220, |v20|, 0x3f3504f3
        v_mov_b32 v221, 0x38349f61
        v_fma_f32 v221, v221, v220, 0x399100c1
        v_fma_f32 v221, v221, v220, 0x391f6662
        v_fma_f32 v221, v221, v220, 0x3c17e3ef
        v_fma_f32 v221, v221, v220, 0x3d2d3083
        v_fma_f32 v221, v221, v220, 0x3d906eba
        v_fma_f32 v221, v221, v220, 1.0
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_rcp_f32 v222, v221
        v_sub_f32 v223, 2.0, v222
        v_cmp_gt_f32 vcc_lo, 0, v20
        s_wait_alu 0xfffd
        v_cndmask_b32 v223, v223, v222, vcc_lo
        v_mul_f32 v20, v20, v223
        v_mul_f32 v20, 0.5, v20
        v_mul_f32_e64 v220, |v21|, 0x3f3504f3
        v_mov_b32 v221, 0x38349f61
        v_fma_f32 v221, v221, v220, 0x399100c1
        v_fma_f32 v221, v221, v220, 0x391f6662
        v_fma_f32 v221, v221, v220, 0x3c17e3ef
        v_fma_f32 v221, v221, v220, 0x3d2d3083
        v_fma_f32 v221, v221, v220, 0x3d906eba
        v_fma_f32 v221, v221, v220, 1.0
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_rcp_f32 v222, v221
        v_sub_f32 v223, 2.0, v222
        v_cmp_gt_f32 vcc_lo, 0, v21
        s_wait_alu 0xfffd
        v_cndmask_b32 v223, v223, v222, vcc_lo
        v_mul_f32 v21, v21, v223
        v_mul_f32 v21, 0.5, v21
        v_mul_f32_e64 v220, |v22|, 0x3f3504f3
        v_mov_b32 v221, 0x38349f61
        v_fma_f32 v221, v221, v220, 0x399100c1
        v_fma_f32 v221, v221, v220, 0x391f6662
        v_fma_f32 v221, v221, v220, 0x3c17e3ef
        v_fma_f32 v221, v221, v220, 0x3d2d3083
        v_fma_f32 v221, v221, v220, 0x3d906eba
        v_fma_f32 v221, v221, v220, 1.0
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_rcp_f32 v222, v221
        v_sub_f32 v223, 2.0, v222
        v_cmp_gt_f32 vcc_lo, 0, v22
        s_wait_alu 0xfffd
        v_cndmask_b32 v223, v223, v222, vcc_lo
        v_mul_f32 v22, v22, v223
        v_mul_f32 v22, 0.5, v22
        v_mul_f32_e64 v220, |v23|, 0x3f3504f3
        v_mov_b32 v221, 0x38349f61
        v_fma_f32 v221, v221, v220, 0x399100c1
        v_fma_f32 v221, v221, v220, 0x391f6662
        v_fma_f32 v221, v221, v220, 0x3c17e3ef
        v_fma_f32 v221, v221, v220, 0x3d2d3083
        v_fma_f32 v221, v221, v220, 0x3d906eba
        v_fma_f32 v221, v221, v220, 1.0
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_rcp_f32 v222, v221
        v_sub_f32 v223, 2.0, v222
        v_cmp_gt_f32 vcc_lo, 0, v23
        s_wait_alu 0xfffd
        v_cndmask_b32 v223, v223, v222, vcc_lo
        v_mul_f32 v23, v23, v223
        v_mul_f32 v23, 0.5, v23
        s_branch .Lno_gelu_0_1
.Lgelu_tanh_0_1:
        v_mul_f32 v220, v16, v16
        v_mul_f32 v220, v220, v16
        v_fma_f32 v220, 0x3d372713, v220, v16
        v_mul_f32 v220, 0xc0135761, v220
        v_exp_f32 v220, v220
        v_add_f32 v220, 1.0, v220
        v_rcp_f32 v220, v220
        v_mul_f32 v16, v16, v220
        v_mul_f32 v220, v17, v17
        v_mul_f32 v220, v220, v17
        v_fma_f32 v220, 0x3d372713, v220, v17
        v_mul_f32 v220, 0xc0135761, v220
        v_exp_f32 v220, v220
        v_add_f32 v220, 1.0, v220
        v_rcp_f32 v220, v220
        v_mul_f32 v17, v17, v220
        v_mul_f32 v220, v18, v18
        v_mul_f32 v220, v220, v18
        v_fma_f32 v220, 0x3d372713, v220, v18
        v_mul_f32 v220, 0xc0135761, v220
        v_exp_f32 v220, v220
        v_add_f32 v220, 1.0, v220
        v_rcp_f32 v220, v220
        v_mul_f32 v18, v18, v220
        v_mul_f32 v220, v19, v19
        v_mul_f32 v220, v220, v19
        v_fma_f32 v220, 0x3d372713, v220, v19
        v_mul_f32 v220, 0xc0135761, v220
        v_exp_f32 v220, v220
        v_add_f32 v220, 1.0, v220
        v_rcp_f32 v220, v220
        v_mul_f32 v19, v19, v220
        v_mul_f32 v220, v20, v20
        v_mul_f32 v220, v220, v20
        v_fma_f32 v220, 0x3d372713, v220, v20
        v_mul_f32 v220, 0xc0135761, v220
        v_exp_f32 v220, v220
        v_add_f32 v220, 1.0, v220
        v_rcp_f32 v220, v220
        v_mul_f32 v20, v20, v220
        v_mul_f32 v220, v21, v21
        v_mul_f32 v220, v220, v21
        v_fma_f32 v220, 0x3d372713, v220, v21
        v_mul_f32 v220, 0xc0135761, v220
        v_exp_f32 v220, v220
        v_add_f32 v220, 1.0, v220
        v_rcp_f32 v220, v220
        v_mul_f32 v21, v21, v220
        v_mul_f32 v220, v22, v22
        v_mul_f32 v220, v220, v22
        v_fma_f32 v220, 0x3d372713, v220, v22
        v_mul_f32 v220, 0xc0135761, v220
        v_exp_f32 v220, v220
        v_add_f32 v220, 1.0, v220
        v_rcp_f32 v220, v220
        v_mul_f32 v22, v22, v220
        v_mul_f32 v220, v23, v23
        v_mul_f32 v220, v220, v23
        v_fma_f32 v220, 0x3d372713, v220, v23
        v_mul_f32 v220, 0xc0135761, v220
        v_exp_f32 v220, v220
        v_add_f32 v220, 1.0, v220
        v_rcp_f32 v220, v220
        v_mul_f32 v23, v23, v220
.Lno_gelu_0_1:
        s_bitcmp1_b32 s22, 2
        s_cbranch_scc1 .Ltransposed_0_1
        // the row-major offset (m ldc + n)
        v_mul_lo_u32 v210, v209, s21
        v_add_u32 v210, v210, v208
        s_bitcmp1_b32 s22, 1
        s_cbranch_scc1 .Lhalf_0_1
        v_lshlrev_b32 v210, 2, v210
        s_cmp_eq_u64 s[12:13], 0
        s_cbranch_scc1 .Lno_residual_0_1
        global_load_dwordx4 v[212:215], v210, s[12:13]
        global_load_dwordx4 v[216:219], v210, s[12:13] offset:16
        s_wait_loadcnt 0x0
        v_add_f32 v16, v212, v16
        v_add_f32 v17, v213, v17
        v_add_f32 v18, v214, v18
        v_add_f32 v19, v215, v19
        v_add_f32 v20, v216, v20
        v_add_f32 v21, v217, v21
        v_add_f32 v22, v218, v22
        v_add_f32 v23, v219, v23
.Lno_residual_0_1:
        global_store_dwordx4 v210, v[16:19], s[8:9]
        global_store_dwordx4 v210, v[20:23], s[8:9] offset:16
        s_branch .Lstored_0_1
.Lhalf_0_1:
        v_lshlrev_b32 v210, 1, v210
        v_cvt_f16_f32 v16, v16
        v_cvt_f16_f32 v17, v17
        v_cvt_f16_f32 v18, v18
        v_cvt_f16_f32 v19, v19
        v_cvt_f16_f32 v20, v20
        v_cvt_f16_f32 v21, v21
        v_cvt_f16_f32 v22, v22
        v_cvt_f16_f32 v23, v23
        v_pack_b32_f16 v212, v16, v17
        v_pack_b32_f16 v213, v18, v19
        v_pack_b32_f16 v214, v20, v21
        v_pack_b32_f16 v215, v22, v23
        global_store_dwordx4 v210, v[212:215], s[8:9]
        s_branch .Lstored_0_1
.Ltransposed_0_1:
        // C[n][m] at n ldc + m, the eight n a lane holds one ldc apart
        v_mul_lo_u32 v210, v208, s21
        v_add_u32 v210, v210, v209
        v_lshlrev_b32 v210, 1, v210
        v_cvt_f16_f32 v16, v16
        global_store_short v210, v16, s[8:9]
        v_add_u32 v210, s38, v210
        v_cvt_f16_f32 v17, v17
        global_store_short v210, v17, s[8:9]
        v_add_u32 v210, s38, v210
        v_cvt_f16_f32 v18, v18
        global_store_short v210, v18, s[8:9]
        v_add_u32 v210, s38, v210
        v_cvt_f16_f32 v19, v19
        global_store_short v210, v19, s[8:9]
        v_add_u32 v210, s38, v210
        v_cvt_f16_f32 v20, v20
        global_store_short v210, v20, s[8:9]
        v_add_u32 v210, s38, v210
        v_cvt_f16_f32 v21, v21
        global_store_short v210, v21, s[8:9]
        v_add_u32 v210, s38, v210
        v_cvt_f16_f32 v22, v22
        global_store_short v210, v22, s[8:9]
        v_add_u32 v210, s38, v210
        v_cvt_f16_f32 v23, v23
        global_store_short v210, v23, s[8:9]
        v_add_u32 v210, s38, v210
.Lstored_0_1:
.Lskip_0_1:
        s_mov_b32 exec_lo, s41
        // tile 0 2: n = first n + 16i + 8 half, m = first m + 16j + row
        v_lshlrev_b32 v208, 3, v2
        v_add_u32 v208, s32, v208
        v_add_u32 v208, 0, v208
        v_add_u32 v209, s33, v1
        v_add_u32 v209, 32, v209
        v_cmp_gt_u32 vcc_lo, s16, v208
        v_cmp_gt_u32 s40, s17, v209
        s_and_b32 vcc_lo, vcc_lo, s40
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s41, vcc_lo
        s_cbranch_execz .Lskip_0_2
        s_cmp_eq_u64 s[10:11], 0
        s_cbranch_scc1 .Lno_bias_0_2
        v_lshlrev_b32 v210, 2, v208
        global_load_dwordx4 v[212:215], v210, s[10:11]
        global_load_dwordx4 v[216:219], v210, s[10:11] offset:16
        s_wait_loadcnt 0x0
        v_add_f32 v24, v24, v212
        v_add_f32 v25, v25, v213
        v_add_f32 v26, v26, v214
        v_add_f32 v27, v27, v215
        v_add_f32 v28, v28, v216
        v_add_f32 v29, v29, v217
        v_add_f32 v30, v30, v218
        v_add_f32 v31, v31, v219
.Lno_bias_0_2:
        s_bitcmp1_b32 s22, 0
        s_cbranch_scc0 .Lno_gelu_0_2
        s_bitcmp1_b32 s22, 3
        s_cbranch_scc1 .Lgelu_tanh_0_2
        v_mul_f32_e64 v220, |v24|, 0x3f3504f3
        v_mov_b32 v221, 0x38349f61
        v_fma_f32 v221, v221, v220, 0x399100c1
        v_fma_f32 v221, v221, v220, 0x391f6662
        v_fma_f32 v221, v221, v220, 0x3c17e3ef
        v_fma_f32 v221, v221, v220, 0x3d2d3083
        v_fma_f32 v221, v221, v220, 0x3d906eba
        v_fma_f32 v221, v221, v220, 1.0
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_rcp_f32 v222, v221
        v_sub_f32 v223, 2.0, v222
        v_cmp_gt_f32 vcc_lo, 0, v24
        s_wait_alu 0xfffd
        v_cndmask_b32 v223, v223, v222, vcc_lo
        v_mul_f32 v24, v24, v223
        v_mul_f32 v24, 0.5, v24
        v_mul_f32_e64 v220, |v25|, 0x3f3504f3
        v_mov_b32 v221, 0x38349f61
        v_fma_f32 v221, v221, v220, 0x399100c1
        v_fma_f32 v221, v221, v220, 0x391f6662
        v_fma_f32 v221, v221, v220, 0x3c17e3ef
        v_fma_f32 v221, v221, v220, 0x3d2d3083
        v_fma_f32 v221, v221, v220, 0x3d906eba
        v_fma_f32 v221, v221, v220, 1.0
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_rcp_f32 v222, v221
        v_sub_f32 v223, 2.0, v222
        v_cmp_gt_f32 vcc_lo, 0, v25
        s_wait_alu 0xfffd
        v_cndmask_b32 v223, v223, v222, vcc_lo
        v_mul_f32 v25, v25, v223
        v_mul_f32 v25, 0.5, v25
        v_mul_f32_e64 v220, |v26|, 0x3f3504f3
        v_mov_b32 v221, 0x38349f61
        v_fma_f32 v221, v221, v220, 0x399100c1
        v_fma_f32 v221, v221, v220, 0x391f6662
        v_fma_f32 v221, v221, v220, 0x3c17e3ef
        v_fma_f32 v221, v221, v220, 0x3d2d3083
        v_fma_f32 v221, v221, v220, 0x3d906eba
        v_fma_f32 v221, v221, v220, 1.0
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_rcp_f32 v222, v221
        v_sub_f32 v223, 2.0, v222
        v_cmp_gt_f32 vcc_lo, 0, v26
        s_wait_alu 0xfffd
        v_cndmask_b32 v223, v223, v222, vcc_lo
        v_mul_f32 v26, v26, v223
        v_mul_f32 v26, 0.5, v26
        v_mul_f32_e64 v220, |v27|, 0x3f3504f3
        v_mov_b32 v221, 0x38349f61
        v_fma_f32 v221, v221, v220, 0x399100c1
        v_fma_f32 v221, v221, v220, 0x391f6662
        v_fma_f32 v221, v221, v220, 0x3c17e3ef
        v_fma_f32 v221, v221, v220, 0x3d2d3083
        v_fma_f32 v221, v221, v220, 0x3d906eba
        v_fma_f32 v221, v221, v220, 1.0
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_rcp_f32 v222, v221
        v_sub_f32 v223, 2.0, v222
        v_cmp_gt_f32 vcc_lo, 0, v27
        s_wait_alu 0xfffd
        v_cndmask_b32 v223, v223, v222, vcc_lo
        v_mul_f32 v27, v27, v223
        v_mul_f32 v27, 0.5, v27
        v_mul_f32_e64 v220, |v28|, 0x3f3504f3
        v_mov_b32 v221, 0x38349f61
        v_fma_f32 v221, v221, v220, 0x399100c1
        v_fma_f32 v221, v221, v220, 0x391f6662
        v_fma_f32 v221, v221, v220, 0x3c17e3ef
        v_fma_f32 v221, v221, v220, 0x3d2d3083
        v_fma_f32 v221, v221, v220, 0x3d906eba
        v_fma_f32 v221, v221, v220, 1.0
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_rcp_f32 v222, v221
        v_sub_f32 v223, 2.0, v222
        v_cmp_gt_f32 vcc_lo, 0, v28
        s_wait_alu 0xfffd
        v_cndmask_b32 v223, v223, v222, vcc_lo
        v_mul_f32 v28, v28, v223
        v_mul_f32 v28, 0.5, v28
        v_mul_f32_e64 v220, |v29|, 0x3f3504f3
        v_mov_b32 v221, 0x38349f61
        v_fma_f32 v221, v221, v220, 0x399100c1
        v_fma_f32 v221, v221, v220, 0x391f6662
        v_fma_f32 v221, v221, v220, 0x3c17e3ef
        v_fma_f32 v221, v221, v220, 0x3d2d3083
        v_fma_f32 v221, v221, v220, 0x3d906eba
        v_fma_f32 v221, v221, v220, 1.0
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_rcp_f32 v222, v221
        v_sub_f32 v223, 2.0, v222
        v_cmp_gt_f32 vcc_lo, 0, v29
        s_wait_alu 0xfffd
        v_cndmask_b32 v223, v223, v222, vcc_lo
        v_mul_f32 v29, v29, v223
        v_mul_f32 v29, 0.5, v29
        v_mul_f32_e64 v220, |v30|, 0x3f3504f3
        v_mov_b32 v221, 0x38349f61
        v_fma_f32 v221, v221, v220, 0x399100c1
        v_fma_f32 v221, v221, v220, 0x391f6662
        v_fma_f32 v221, v221, v220, 0x3c17e3ef
        v_fma_f32 v221, v221, v220, 0x3d2d3083
        v_fma_f32 v221, v221, v220, 0x3d906eba
        v_fma_f32 v221, v221, v220, 1.0
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_rcp_f32 v222, v221
        v_sub_f32 v223, 2.0, v222
        v_cmp_gt_f32 vcc_lo, 0, v30
        s_wait_alu 0xfffd
        v_cndmask_b32 v223, v223, v222, vcc_lo
        v_mul_f32 v30, v30, v223
        v_mul_f32 v30, 0.5, v30
        v_mul_f32_e64 v220, |v31|, 0x3f3504f3
        v_mov_b32 v221, 0x38349f61
        v_fma_f32 v221, v221, v220, 0x399100c1
        v_fma_f32 v221, v221, v220, 0x391f6662
        v_fma_f32 v221, v221, v220, 0x3c17e3ef
        v_fma_f32 v221, v221, v220, 0x3d2d3083
        v_fma_f32 v221, v221, v220, 0x3d906eba
        v_fma_f32 v221, v221, v220, 1.0
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_rcp_f32 v222, v221
        v_sub_f32 v223, 2.0, v222
        v_cmp_gt_f32 vcc_lo, 0, v31
        s_wait_alu 0xfffd
        v_cndmask_b32 v223, v223, v222, vcc_lo
        v_mul_f32 v31, v31, v223
        v_mul_f32 v31, 0.5, v31
        s_branch .Lno_gelu_0_2
.Lgelu_tanh_0_2:
        v_mul_f32 v220, v24, v24
        v_mul_f32 v220, v220, v24
        v_fma_f32 v220, 0x3d372713, v220, v24
        v_mul_f32 v220, 0xc0135761, v220
        v_exp_f32 v220, v220
        v_add_f32 v220, 1.0, v220
        v_rcp_f32 v220, v220
        v_mul_f32 v24, v24, v220
        v_mul_f32 v220, v25, v25
        v_mul_f32 v220, v220, v25
        v_fma_f32 v220, 0x3d372713, v220, v25
        v_mul_f32 v220, 0xc0135761, v220
        v_exp_f32 v220, v220
        v_add_f32 v220, 1.0, v220
        v_rcp_f32 v220, v220
        v_mul_f32 v25, v25, v220
        v_mul_f32 v220, v26, v26
        v_mul_f32 v220, v220, v26
        v_fma_f32 v220, 0x3d372713, v220, v26
        v_mul_f32 v220, 0xc0135761, v220
        v_exp_f32 v220, v220
        v_add_f32 v220, 1.0, v220
        v_rcp_f32 v220, v220
        v_mul_f32 v26, v26, v220
        v_mul_f32 v220, v27, v27
        v_mul_f32 v220, v220, v27
        v_fma_f32 v220, 0x3d372713, v220, v27
        v_mul_f32 v220, 0xc0135761, v220
        v_exp_f32 v220, v220
        v_add_f32 v220, 1.0, v220
        v_rcp_f32 v220, v220
        v_mul_f32 v27, v27, v220
        v_mul_f32 v220, v28, v28
        v_mul_f32 v220, v220, v28
        v_fma_f32 v220, 0x3d372713, v220, v28
        v_mul_f32 v220, 0xc0135761, v220
        v_exp_f32 v220, v220
        v_add_f32 v220, 1.0, v220
        v_rcp_f32 v220, v220
        v_mul_f32 v28, v28, v220
        v_mul_f32 v220, v29, v29
        v_mul_f32 v220, v220, v29
        v_fma_f32 v220, 0x3d372713, v220, v29
        v_mul_f32 v220, 0xc0135761, v220
        v_exp_f32 v220, v220
        v_add_f32 v220, 1.0, v220
        v_rcp_f32 v220, v220
        v_mul_f32 v29, v29, v220
        v_mul_f32 v220, v30, v30
        v_mul_f32 v220, v220, v30
        v_fma_f32 v220, 0x3d372713, v220, v30
        v_mul_f32 v220, 0xc0135761, v220
        v_exp_f32 v220, v220
        v_add_f32 v220, 1.0, v220
        v_rcp_f32 v220, v220
        v_mul_f32 v30, v30, v220
        v_mul_f32 v220, v31, v31
        v_mul_f32 v220, v220, v31
        v_fma_f32 v220, 0x3d372713, v220, v31
        v_mul_f32 v220, 0xc0135761, v220
        v_exp_f32 v220, v220
        v_add_f32 v220, 1.0, v220
        v_rcp_f32 v220, v220
        v_mul_f32 v31, v31, v220
.Lno_gelu_0_2:
        s_bitcmp1_b32 s22, 2
        s_cbranch_scc1 .Ltransposed_0_2
        // the row-major offset (m ldc + n)
        v_mul_lo_u32 v210, v209, s21
        v_add_u32 v210, v210, v208
        s_bitcmp1_b32 s22, 1
        s_cbranch_scc1 .Lhalf_0_2
        v_lshlrev_b32 v210, 2, v210
        s_cmp_eq_u64 s[12:13], 0
        s_cbranch_scc1 .Lno_residual_0_2
        global_load_dwordx4 v[212:215], v210, s[12:13]
        global_load_dwordx4 v[216:219], v210, s[12:13] offset:16
        s_wait_loadcnt 0x0
        v_add_f32 v24, v212, v24
        v_add_f32 v25, v213, v25
        v_add_f32 v26, v214, v26
        v_add_f32 v27, v215, v27
        v_add_f32 v28, v216, v28
        v_add_f32 v29, v217, v29
        v_add_f32 v30, v218, v30
        v_add_f32 v31, v219, v31
.Lno_residual_0_2:
        global_store_dwordx4 v210, v[24:27], s[8:9]
        global_store_dwordx4 v210, v[28:31], s[8:9] offset:16
        s_branch .Lstored_0_2
.Lhalf_0_2:
        v_lshlrev_b32 v210, 1, v210
        v_cvt_f16_f32 v24, v24
        v_cvt_f16_f32 v25, v25
        v_cvt_f16_f32 v26, v26
        v_cvt_f16_f32 v27, v27
        v_cvt_f16_f32 v28, v28
        v_cvt_f16_f32 v29, v29
        v_cvt_f16_f32 v30, v30
        v_cvt_f16_f32 v31, v31
        v_pack_b32_f16 v212, v24, v25
        v_pack_b32_f16 v213, v26, v27
        v_pack_b32_f16 v214, v28, v29
        v_pack_b32_f16 v215, v30, v31
        global_store_dwordx4 v210, v[212:215], s[8:9]
        s_branch .Lstored_0_2
.Ltransposed_0_2:
        // C[n][m] at n ldc + m, the eight n a lane holds one ldc apart
        v_mul_lo_u32 v210, v208, s21
        v_add_u32 v210, v210, v209
        v_lshlrev_b32 v210, 1, v210
        v_cvt_f16_f32 v24, v24
        global_store_short v210, v24, s[8:9]
        v_add_u32 v210, s38, v210
        v_cvt_f16_f32 v25, v25
        global_store_short v210, v25, s[8:9]
        v_add_u32 v210, s38, v210
        v_cvt_f16_f32 v26, v26
        global_store_short v210, v26, s[8:9]
        v_add_u32 v210, s38, v210
        v_cvt_f16_f32 v27, v27
        global_store_short v210, v27, s[8:9]
        v_add_u32 v210, s38, v210
        v_cvt_f16_f32 v28, v28
        global_store_short v210, v28, s[8:9]
        v_add_u32 v210, s38, v210
        v_cvt_f16_f32 v29, v29
        global_store_short v210, v29, s[8:9]
        v_add_u32 v210, s38, v210
        v_cvt_f16_f32 v30, v30
        global_store_short v210, v30, s[8:9]
        v_add_u32 v210, s38, v210
        v_cvt_f16_f32 v31, v31
        global_store_short v210, v31, s[8:9]
        v_add_u32 v210, s38, v210
.Lstored_0_2:
.Lskip_0_2:
        s_mov_b32 exec_lo, s41
        // tile 0 3: n = first n + 16i + 8 half, m = first m + 16j + row
        v_lshlrev_b32 v208, 3, v2
        v_add_u32 v208, s32, v208
        v_add_u32 v208, 0, v208
        v_add_u32 v209, s33, v1
        v_add_u32 v209, 48, v209
        v_cmp_gt_u32 vcc_lo, s16, v208
        v_cmp_gt_u32 s40, s17, v209
        s_and_b32 vcc_lo, vcc_lo, s40
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s41, vcc_lo
        s_cbranch_execz .Lskip_0_3
        s_cmp_eq_u64 s[10:11], 0
        s_cbranch_scc1 .Lno_bias_0_3
        v_lshlrev_b32 v210, 2, v208
        global_load_dwordx4 v[212:215], v210, s[10:11]
        global_load_dwordx4 v[216:219], v210, s[10:11] offset:16
        s_wait_loadcnt 0x0
        v_add_f32 v32, v32, v212
        v_add_f32 v33, v33, v213
        v_add_f32 v34, v34, v214
        v_add_f32 v35, v35, v215
        v_add_f32 v36, v36, v216
        v_add_f32 v37, v37, v217
        v_add_f32 v38, v38, v218
        v_add_f32 v39, v39, v219
.Lno_bias_0_3:
        s_bitcmp1_b32 s22, 0
        s_cbranch_scc0 .Lno_gelu_0_3
        s_bitcmp1_b32 s22, 3
        s_cbranch_scc1 .Lgelu_tanh_0_3
        v_mul_f32_e64 v220, |v32|, 0x3f3504f3
        v_mov_b32 v221, 0x38349f61
        v_fma_f32 v221, v221, v220, 0x399100c1
        v_fma_f32 v221, v221, v220, 0x391f6662
        v_fma_f32 v221, v221, v220, 0x3c17e3ef
        v_fma_f32 v221, v221, v220, 0x3d2d3083
        v_fma_f32 v221, v221, v220, 0x3d906eba
        v_fma_f32 v221, v221, v220, 1.0
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_rcp_f32 v222, v221
        v_sub_f32 v223, 2.0, v222
        v_cmp_gt_f32 vcc_lo, 0, v32
        s_wait_alu 0xfffd
        v_cndmask_b32 v223, v223, v222, vcc_lo
        v_mul_f32 v32, v32, v223
        v_mul_f32 v32, 0.5, v32
        v_mul_f32_e64 v220, |v33|, 0x3f3504f3
        v_mov_b32 v221, 0x38349f61
        v_fma_f32 v221, v221, v220, 0x399100c1
        v_fma_f32 v221, v221, v220, 0x391f6662
        v_fma_f32 v221, v221, v220, 0x3c17e3ef
        v_fma_f32 v221, v221, v220, 0x3d2d3083
        v_fma_f32 v221, v221, v220, 0x3d906eba
        v_fma_f32 v221, v221, v220, 1.0
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_rcp_f32 v222, v221
        v_sub_f32 v223, 2.0, v222
        v_cmp_gt_f32 vcc_lo, 0, v33
        s_wait_alu 0xfffd
        v_cndmask_b32 v223, v223, v222, vcc_lo
        v_mul_f32 v33, v33, v223
        v_mul_f32 v33, 0.5, v33
        v_mul_f32_e64 v220, |v34|, 0x3f3504f3
        v_mov_b32 v221, 0x38349f61
        v_fma_f32 v221, v221, v220, 0x399100c1
        v_fma_f32 v221, v221, v220, 0x391f6662
        v_fma_f32 v221, v221, v220, 0x3c17e3ef
        v_fma_f32 v221, v221, v220, 0x3d2d3083
        v_fma_f32 v221, v221, v220, 0x3d906eba
        v_fma_f32 v221, v221, v220, 1.0
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_rcp_f32 v222, v221
        v_sub_f32 v223, 2.0, v222
        v_cmp_gt_f32 vcc_lo, 0, v34
        s_wait_alu 0xfffd
        v_cndmask_b32 v223, v223, v222, vcc_lo
        v_mul_f32 v34, v34, v223
        v_mul_f32 v34, 0.5, v34
        v_mul_f32_e64 v220, |v35|, 0x3f3504f3
        v_mov_b32 v221, 0x38349f61
        v_fma_f32 v221, v221, v220, 0x399100c1
        v_fma_f32 v221, v221, v220, 0x391f6662
        v_fma_f32 v221, v221, v220, 0x3c17e3ef
        v_fma_f32 v221, v221, v220, 0x3d2d3083
        v_fma_f32 v221, v221, v220, 0x3d906eba
        v_fma_f32 v221, v221, v220, 1.0
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_rcp_f32 v222, v221
        v_sub_f32 v223, 2.0, v222
        v_cmp_gt_f32 vcc_lo, 0, v35
        s_wait_alu 0xfffd
        v_cndmask_b32 v223, v223, v222, vcc_lo
        v_mul_f32 v35, v35, v223
        v_mul_f32 v35, 0.5, v35
        v_mul_f32_e64 v220, |v36|, 0x3f3504f3
        v_mov_b32 v221, 0x38349f61
        v_fma_f32 v221, v221, v220, 0x399100c1
        v_fma_f32 v221, v221, v220, 0x391f6662
        v_fma_f32 v221, v221, v220, 0x3c17e3ef
        v_fma_f32 v221, v221, v220, 0x3d2d3083
        v_fma_f32 v221, v221, v220, 0x3d906eba
        v_fma_f32 v221, v221, v220, 1.0
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_rcp_f32 v222, v221
        v_sub_f32 v223, 2.0, v222
        v_cmp_gt_f32 vcc_lo, 0, v36
        s_wait_alu 0xfffd
        v_cndmask_b32 v223, v223, v222, vcc_lo
        v_mul_f32 v36, v36, v223
        v_mul_f32 v36, 0.5, v36
        v_mul_f32_e64 v220, |v37|, 0x3f3504f3
        v_mov_b32 v221, 0x38349f61
        v_fma_f32 v221, v221, v220, 0x399100c1
        v_fma_f32 v221, v221, v220, 0x391f6662
        v_fma_f32 v221, v221, v220, 0x3c17e3ef
        v_fma_f32 v221, v221, v220, 0x3d2d3083
        v_fma_f32 v221, v221, v220, 0x3d906eba
        v_fma_f32 v221, v221, v220, 1.0
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_rcp_f32 v222, v221
        v_sub_f32 v223, 2.0, v222
        v_cmp_gt_f32 vcc_lo, 0, v37
        s_wait_alu 0xfffd
        v_cndmask_b32 v223, v223, v222, vcc_lo
        v_mul_f32 v37, v37, v223
        v_mul_f32 v37, 0.5, v37
        v_mul_f32_e64 v220, |v38|, 0x3f3504f3
        v_mov_b32 v221, 0x38349f61
        v_fma_f32 v221, v221, v220, 0x399100c1
        v_fma_f32 v221, v221, v220, 0x391f6662
        v_fma_f32 v221, v221, v220, 0x3c17e3ef
        v_fma_f32 v221, v221, v220, 0x3d2d3083
        v_fma_f32 v221, v221, v220, 0x3d906eba
        v_fma_f32 v221, v221, v220, 1.0
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_rcp_f32 v222, v221
        v_sub_f32 v223, 2.0, v222
        v_cmp_gt_f32 vcc_lo, 0, v38
        s_wait_alu 0xfffd
        v_cndmask_b32 v223, v223, v222, vcc_lo
        v_mul_f32 v38, v38, v223
        v_mul_f32 v38, 0.5, v38
        v_mul_f32_e64 v220, |v39|, 0x3f3504f3
        v_mov_b32 v221, 0x38349f61
        v_fma_f32 v221, v221, v220, 0x399100c1
        v_fma_f32 v221, v221, v220, 0x391f6662
        v_fma_f32 v221, v221, v220, 0x3c17e3ef
        v_fma_f32 v221, v221, v220, 0x3d2d3083
        v_fma_f32 v221, v221, v220, 0x3d906eba
        v_fma_f32 v221, v221, v220, 1.0
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_rcp_f32 v222, v221
        v_sub_f32 v223, 2.0, v222
        v_cmp_gt_f32 vcc_lo, 0, v39
        s_wait_alu 0xfffd
        v_cndmask_b32 v223, v223, v222, vcc_lo
        v_mul_f32 v39, v39, v223
        v_mul_f32 v39, 0.5, v39
        s_branch .Lno_gelu_0_3
.Lgelu_tanh_0_3:
        v_mul_f32 v220, v32, v32
        v_mul_f32 v220, v220, v32
        v_fma_f32 v220, 0x3d372713, v220, v32
        v_mul_f32 v220, 0xc0135761, v220
        v_exp_f32 v220, v220
        v_add_f32 v220, 1.0, v220
        v_rcp_f32 v220, v220
        v_mul_f32 v32, v32, v220
        v_mul_f32 v220, v33, v33
        v_mul_f32 v220, v220, v33
        v_fma_f32 v220, 0x3d372713, v220, v33
        v_mul_f32 v220, 0xc0135761, v220
        v_exp_f32 v220, v220
        v_add_f32 v220, 1.0, v220
        v_rcp_f32 v220, v220
        v_mul_f32 v33, v33, v220
        v_mul_f32 v220, v34, v34
        v_mul_f32 v220, v220, v34
        v_fma_f32 v220, 0x3d372713, v220, v34
        v_mul_f32 v220, 0xc0135761, v220
        v_exp_f32 v220, v220
        v_add_f32 v220, 1.0, v220
        v_rcp_f32 v220, v220
        v_mul_f32 v34, v34, v220
        v_mul_f32 v220, v35, v35
        v_mul_f32 v220, v220, v35
        v_fma_f32 v220, 0x3d372713, v220, v35
        v_mul_f32 v220, 0xc0135761, v220
        v_exp_f32 v220, v220
        v_add_f32 v220, 1.0, v220
        v_rcp_f32 v220, v220
        v_mul_f32 v35, v35, v220
        v_mul_f32 v220, v36, v36
        v_mul_f32 v220, v220, v36
        v_fma_f32 v220, 0x3d372713, v220, v36
        v_mul_f32 v220, 0xc0135761, v220
        v_exp_f32 v220, v220
        v_add_f32 v220, 1.0, v220
        v_rcp_f32 v220, v220
        v_mul_f32 v36, v36, v220
        v_mul_f32 v220, v37, v37
        v_mul_f32 v220, v220, v37
        v_fma_f32 v220, 0x3d372713, v220, v37
        v_mul_f32 v220, 0xc0135761, v220
        v_exp_f32 v220, v220
        v_add_f32 v220, 1.0, v220
        v_rcp_f32 v220, v220
        v_mul_f32 v37, v37, v220
        v_mul_f32 v220, v38, v38
        v_mul_f32 v220, v220, v38
        v_fma_f32 v220, 0x3d372713, v220, v38
        v_mul_f32 v220, 0xc0135761, v220
        v_exp_f32 v220, v220
        v_add_f32 v220, 1.0, v220
        v_rcp_f32 v220, v220
        v_mul_f32 v38, v38, v220
        v_mul_f32 v220, v39, v39
        v_mul_f32 v220, v220, v39
        v_fma_f32 v220, 0x3d372713, v220, v39
        v_mul_f32 v220, 0xc0135761, v220
        v_exp_f32 v220, v220
        v_add_f32 v220, 1.0, v220
        v_rcp_f32 v220, v220
        v_mul_f32 v39, v39, v220
.Lno_gelu_0_3:
        s_bitcmp1_b32 s22, 2
        s_cbranch_scc1 .Ltransposed_0_3
        // the row-major offset (m ldc + n)
        v_mul_lo_u32 v210, v209, s21
        v_add_u32 v210, v210, v208
        s_bitcmp1_b32 s22, 1
        s_cbranch_scc1 .Lhalf_0_3
        v_lshlrev_b32 v210, 2, v210
        s_cmp_eq_u64 s[12:13], 0
        s_cbranch_scc1 .Lno_residual_0_3
        global_load_dwordx4 v[212:215], v210, s[12:13]
        global_load_dwordx4 v[216:219], v210, s[12:13] offset:16
        s_wait_loadcnt 0x0
        v_add_f32 v32, v212, v32
        v_add_f32 v33, v213, v33
        v_add_f32 v34, v214, v34
        v_add_f32 v35, v215, v35
        v_add_f32 v36, v216, v36
        v_add_f32 v37, v217, v37
        v_add_f32 v38, v218, v38
        v_add_f32 v39, v219, v39
.Lno_residual_0_3:
        global_store_dwordx4 v210, v[32:35], s[8:9]
        global_store_dwordx4 v210, v[36:39], s[8:9] offset:16
        s_branch .Lstored_0_3
.Lhalf_0_3:
        v_lshlrev_b32 v210, 1, v210
        v_cvt_f16_f32 v32, v32
        v_cvt_f16_f32 v33, v33
        v_cvt_f16_f32 v34, v34
        v_cvt_f16_f32 v35, v35
        v_cvt_f16_f32 v36, v36
        v_cvt_f16_f32 v37, v37
        v_cvt_f16_f32 v38, v38
        v_cvt_f16_f32 v39, v39
        v_pack_b32_f16 v212, v32, v33
        v_pack_b32_f16 v213, v34, v35
        v_pack_b32_f16 v214, v36, v37
        v_pack_b32_f16 v215, v38, v39
        global_store_dwordx4 v210, v[212:215], s[8:9]
        s_branch .Lstored_0_3
.Ltransposed_0_3:
        // C[n][m] at n ldc + m, the eight n a lane holds one ldc apart
        v_mul_lo_u32 v210, v208, s21
        v_add_u32 v210, v210, v209
        v_lshlrev_b32 v210, 1, v210
        v_cvt_f16_f32 v32, v32
        global_store_short v210, v32, s[8:9]
        v_add_u32 v210, s38, v210
        v_cvt_f16_f32 v33, v33
        global_store_short v210, v33, s[8:9]
        v_add_u32 v210, s38, v210
        v_cvt_f16_f32 v34, v34
        global_store_short v210, v34, s[8:9]
        v_add_u32 v210, s38, v210
        v_cvt_f16_f32 v35, v35
        global_store_short v210, v35, s[8:9]
        v_add_u32 v210, s38, v210
        v_cvt_f16_f32 v36, v36
        global_store_short v210, v36, s[8:9]
        v_add_u32 v210, s38, v210
        v_cvt_f16_f32 v37, v37
        global_store_short v210, v37, s[8:9]
        v_add_u32 v210, s38, v210
        v_cvt_f16_f32 v38, v38
        global_store_short v210, v38, s[8:9]
        v_add_u32 v210, s38, v210
        v_cvt_f16_f32 v39, v39
        global_store_short v210, v39, s[8:9]
        v_add_u32 v210, s38, v210
.Lstored_0_3:
.Lskip_0_3:
        s_mov_b32 exec_lo, s41
        // tile 1 0: n = first n + 16i + 8 half, m = first m + 16j + row
        v_lshlrev_b32 v208, 3, v2
        v_add_u32 v208, s32, v208
        v_add_u32 v208, 16, v208
        v_add_u32 v209, s33, v1
        v_add_u32 v209, 0, v209
        v_cmp_gt_u32 vcc_lo, s16, v208
        v_cmp_gt_u32 s40, s17, v209
        s_and_b32 vcc_lo, vcc_lo, s40
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s41, vcc_lo
        s_cbranch_execz .Lskip_1_0
        s_cmp_eq_u64 s[10:11], 0
        s_cbranch_scc1 .Lno_bias_1_0
        v_lshlrev_b32 v210, 2, v208
        global_load_dwordx4 v[212:215], v210, s[10:11]
        global_load_dwordx4 v[216:219], v210, s[10:11] offset:16
        s_wait_loadcnt 0x0
        v_add_f32 v40, v40, v212
        v_add_f32 v41, v41, v213
        v_add_f32 v42, v42, v214
        v_add_f32 v43, v43, v215
        v_add_f32 v44, v44, v216
        v_add_f32 v45, v45, v217
        v_add_f32 v46, v46, v218
        v_add_f32 v47, v47, v219
.Lno_bias_1_0:
        s_bitcmp1_b32 s22, 0
        s_cbranch_scc0 .Lno_gelu_1_0
        s_bitcmp1_b32 s22, 3
        s_cbranch_scc1 .Lgelu_tanh_1_0
        v_mul_f32_e64 v220, |v40|, 0x3f3504f3
        v_mov_b32 v221, 0x38349f61
        v_fma_f32 v221, v221, v220, 0x399100c1
        v_fma_f32 v221, v221, v220, 0x391f6662
        v_fma_f32 v221, v221, v220, 0x3c17e3ef
        v_fma_f32 v221, v221, v220, 0x3d2d3083
        v_fma_f32 v221, v221, v220, 0x3d906eba
        v_fma_f32 v221, v221, v220, 1.0
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_rcp_f32 v222, v221
        v_sub_f32 v223, 2.0, v222
        v_cmp_gt_f32 vcc_lo, 0, v40
        s_wait_alu 0xfffd
        v_cndmask_b32 v223, v223, v222, vcc_lo
        v_mul_f32 v40, v40, v223
        v_mul_f32 v40, 0.5, v40
        v_mul_f32_e64 v220, |v41|, 0x3f3504f3
        v_mov_b32 v221, 0x38349f61
        v_fma_f32 v221, v221, v220, 0x399100c1
        v_fma_f32 v221, v221, v220, 0x391f6662
        v_fma_f32 v221, v221, v220, 0x3c17e3ef
        v_fma_f32 v221, v221, v220, 0x3d2d3083
        v_fma_f32 v221, v221, v220, 0x3d906eba
        v_fma_f32 v221, v221, v220, 1.0
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_rcp_f32 v222, v221
        v_sub_f32 v223, 2.0, v222
        v_cmp_gt_f32 vcc_lo, 0, v41
        s_wait_alu 0xfffd
        v_cndmask_b32 v223, v223, v222, vcc_lo
        v_mul_f32 v41, v41, v223
        v_mul_f32 v41, 0.5, v41
        v_mul_f32_e64 v220, |v42|, 0x3f3504f3
        v_mov_b32 v221, 0x38349f61
        v_fma_f32 v221, v221, v220, 0x399100c1
        v_fma_f32 v221, v221, v220, 0x391f6662
        v_fma_f32 v221, v221, v220, 0x3c17e3ef
        v_fma_f32 v221, v221, v220, 0x3d2d3083
        v_fma_f32 v221, v221, v220, 0x3d906eba
        v_fma_f32 v221, v221, v220, 1.0
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_rcp_f32 v222, v221
        v_sub_f32 v223, 2.0, v222
        v_cmp_gt_f32 vcc_lo, 0, v42
        s_wait_alu 0xfffd
        v_cndmask_b32 v223, v223, v222, vcc_lo
        v_mul_f32 v42, v42, v223
        v_mul_f32 v42, 0.5, v42
        v_mul_f32_e64 v220, |v43|, 0x3f3504f3
        v_mov_b32 v221, 0x38349f61
        v_fma_f32 v221, v221, v220, 0x399100c1
        v_fma_f32 v221, v221, v220, 0x391f6662
        v_fma_f32 v221, v221, v220, 0x3c17e3ef
        v_fma_f32 v221, v221, v220, 0x3d2d3083
        v_fma_f32 v221, v221, v220, 0x3d906eba
        v_fma_f32 v221, v221, v220, 1.0
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_rcp_f32 v222, v221
        v_sub_f32 v223, 2.0, v222
        v_cmp_gt_f32 vcc_lo, 0, v43
        s_wait_alu 0xfffd
        v_cndmask_b32 v223, v223, v222, vcc_lo
        v_mul_f32 v43, v43, v223
        v_mul_f32 v43, 0.5, v43
        v_mul_f32_e64 v220, |v44|, 0x3f3504f3
        v_mov_b32 v221, 0x38349f61
        v_fma_f32 v221, v221, v220, 0x399100c1
        v_fma_f32 v221, v221, v220, 0x391f6662
        v_fma_f32 v221, v221, v220, 0x3c17e3ef
        v_fma_f32 v221, v221, v220, 0x3d2d3083
        v_fma_f32 v221, v221, v220, 0x3d906eba
        v_fma_f32 v221, v221, v220, 1.0
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_rcp_f32 v222, v221
        v_sub_f32 v223, 2.0, v222
        v_cmp_gt_f32 vcc_lo, 0, v44
        s_wait_alu 0xfffd
        v_cndmask_b32 v223, v223, v222, vcc_lo
        v_mul_f32 v44, v44, v223
        v_mul_f32 v44, 0.5, v44
        v_mul_f32_e64 v220, |v45|, 0x3f3504f3
        v_mov_b32 v221, 0x38349f61
        v_fma_f32 v221, v221, v220, 0x399100c1
        v_fma_f32 v221, v221, v220, 0x391f6662
        v_fma_f32 v221, v221, v220, 0x3c17e3ef
        v_fma_f32 v221, v221, v220, 0x3d2d3083
        v_fma_f32 v221, v221, v220, 0x3d906eba
        v_fma_f32 v221, v221, v220, 1.0
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_rcp_f32 v222, v221
        v_sub_f32 v223, 2.0, v222
        v_cmp_gt_f32 vcc_lo, 0, v45
        s_wait_alu 0xfffd
        v_cndmask_b32 v223, v223, v222, vcc_lo
        v_mul_f32 v45, v45, v223
        v_mul_f32 v45, 0.5, v45
        v_mul_f32_e64 v220, |v46|, 0x3f3504f3
        v_mov_b32 v221, 0x38349f61
        v_fma_f32 v221, v221, v220, 0x399100c1
        v_fma_f32 v221, v221, v220, 0x391f6662
        v_fma_f32 v221, v221, v220, 0x3c17e3ef
        v_fma_f32 v221, v221, v220, 0x3d2d3083
        v_fma_f32 v221, v221, v220, 0x3d906eba
        v_fma_f32 v221, v221, v220, 1.0
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_rcp_f32 v222, v221
        v_sub_f32 v223, 2.0, v222
        v_cmp_gt_f32 vcc_lo, 0, v46
        s_wait_alu 0xfffd
        v_cndmask_b32 v223, v223, v222, vcc_lo
        v_mul_f32 v46, v46, v223
        v_mul_f32 v46, 0.5, v46
        v_mul_f32_e64 v220, |v47|, 0x3f3504f3
        v_mov_b32 v221, 0x38349f61
        v_fma_f32 v221, v221, v220, 0x399100c1
        v_fma_f32 v221, v221, v220, 0x391f6662
        v_fma_f32 v221, v221, v220, 0x3c17e3ef
        v_fma_f32 v221, v221, v220, 0x3d2d3083
        v_fma_f32 v221, v221, v220, 0x3d906eba
        v_fma_f32 v221, v221, v220, 1.0
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_rcp_f32 v222, v221
        v_sub_f32 v223, 2.0, v222
        v_cmp_gt_f32 vcc_lo, 0, v47
        s_wait_alu 0xfffd
        v_cndmask_b32 v223, v223, v222, vcc_lo
        v_mul_f32 v47, v47, v223
        v_mul_f32 v47, 0.5, v47
        s_branch .Lno_gelu_1_0
.Lgelu_tanh_1_0:
        v_mul_f32 v220, v40, v40
        v_mul_f32 v220, v220, v40
        v_fma_f32 v220, 0x3d372713, v220, v40
        v_mul_f32 v220, 0xc0135761, v220
        v_exp_f32 v220, v220
        v_add_f32 v220, 1.0, v220
        v_rcp_f32 v220, v220
        v_mul_f32 v40, v40, v220
        v_mul_f32 v220, v41, v41
        v_mul_f32 v220, v220, v41
        v_fma_f32 v220, 0x3d372713, v220, v41
        v_mul_f32 v220, 0xc0135761, v220
        v_exp_f32 v220, v220
        v_add_f32 v220, 1.0, v220
        v_rcp_f32 v220, v220
        v_mul_f32 v41, v41, v220
        v_mul_f32 v220, v42, v42
        v_mul_f32 v220, v220, v42
        v_fma_f32 v220, 0x3d372713, v220, v42
        v_mul_f32 v220, 0xc0135761, v220
        v_exp_f32 v220, v220
        v_add_f32 v220, 1.0, v220
        v_rcp_f32 v220, v220
        v_mul_f32 v42, v42, v220
        v_mul_f32 v220, v43, v43
        v_mul_f32 v220, v220, v43
        v_fma_f32 v220, 0x3d372713, v220, v43
        v_mul_f32 v220, 0xc0135761, v220
        v_exp_f32 v220, v220
        v_add_f32 v220, 1.0, v220
        v_rcp_f32 v220, v220
        v_mul_f32 v43, v43, v220
        v_mul_f32 v220, v44, v44
        v_mul_f32 v220, v220, v44
        v_fma_f32 v220, 0x3d372713, v220, v44
        v_mul_f32 v220, 0xc0135761, v220
        v_exp_f32 v220, v220
        v_add_f32 v220, 1.0, v220
        v_rcp_f32 v220, v220
        v_mul_f32 v44, v44, v220
        v_mul_f32 v220, v45, v45
        v_mul_f32 v220, v220, v45
        v_fma_f32 v220, 0x3d372713, v220, v45
        v_mul_f32 v220, 0xc0135761, v220
        v_exp_f32 v220, v220
        v_add_f32 v220, 1.0, v220
        v_rcp_f32 v220, v220
        v_mul_f32 v45, v45, v220
        v_mul_f32 v220, v46, v46
        v_mul_f32 v220, v220, v46
        v_fma_f32 v220, 0x3d372713, v220, v46
        v_mul_f32 v220, 0xc0135761, v220
        v_exp_f32 v220, v220
        v_add_f32 v220, 1.0, v220
        v_rcp_f32 v220, v220
        v_mul_f32 v46, v46, v220
        v_mul_f32 v220, v47, v47
        v_mul_f32 v220, v220, v47
        v_fma_f32 v220, 0x3d372713, v220, v47
        v_mul_f32 v220, 0xc0135761, v220
        v_exp_f32 v220, v220
        v_add_f32 v220, 1.0, v220
        v_rcp_f32 v220, v220
        v_mul_f32 v47, v47, v220
.Lno_gelu_1_0:
        s_bitcmp1_b32 s22, 2
        s_cbranch_scc1 .Ltransposed_1_0
        // the row-major offset (m ldc + n)
        v_mul_lo_u32 v210, v209, s21
        v_add_u32 v210, v210, v208
        s_bitcmp1_b32 s22, 1
        s_cbranch_scc1 .Lhalf_1_0
        v_lshlrev_b32 v210, 2, v210
        s_cmp_eq_u64 s[12:13], 0
        s_cbranch_scc1 .Lno_residual_1_0
        global_load_dwordx4 v[212:215], v210, s[12:13]
        global_load_dwordx4 v[216:219], v210, s[12:13] offset:16
        s_wait_loadcnt 0x0
        v_add_f32 v40, v212, v40
        v_add_f32 v41, v213, v41
        v_add_f32 v42, v214, v42
        v_add_f32 v43, v215, v43
        v_add_f32 v44, v216, v44
        v_add_f32 v45, v217, v45
        v_add_f32 v46, v218, v46
        v_add_f32 v47, v219, v47
.Lno_residual_1_0:
        global_store_dwordx4 v210, v[40:43], s[8:9]
        global_store_dwordx4 v210, v[44:47], s[8:9] offset:16
        s_branch .Lstored_1_0
.Lhalf_1_0:
        v_lshlrev_b32 v210, 1, v210
        v_cvt_f16_f32 v40, v40
        v_cvt_f16_f32 v41, v41
        v_cvt_f16_f32 v42, v42
        v_cvt_f16_f32 v43, v43
        v_cvt_f16_f32 v44, v44
        v_cvt_f16_f32 v45, v45
        v_cvt_f16_f32 v46, v46
        v_cvt_f16_f32 v47, v47
        v_pack_b32_f16 v212, v40, v41
        v_pack_b32_f16 v213, v42, v43
        v_pack_b32_f16 v214, v44, v45
        v_pack_b32_f16 v215, v46, v47
        global_store_dwordx4 v210, v[212:215], s[8:9]
        s_branch .Lstored_1_0
.Ltransposed_1_0:
        // C[n][m] at n ldc + m, the eight n a lane holds one ldc apart
        v_mul_lo_u32 v210, v208, s21
        v_add_u32 v210, v210, v209
        v_lshlrev_b32 v210, 1, v210
        v_cvt_f16_f32 v40, v40
        global_store_short v210, v40, s[8:9]
        v_add_u32 v210, s38, v210
        v_cvt_f16_f32 v41, v41
        global_store_short v210, v41, s[8:9]
        v_add_u32 v210, s38, v210
        v_cvt_f16_f32 v42, v42
        global_store_short v210, v42, s[8:9]
        v_add_u32 v210, s38, v210
        v_cvt_f16_f32 v43, v43
        global_store_short v210, v43, s[8:9]
        v_add_u32 v210, s38, v210
        v_cvt_f16_f32 v44, v44
        global_store_short v210, v44, s[8:9]
        v_add_u32 v210, s38, v210
        v_cvt_f16_f32 v45, v45
        global_store_short v210, v45, s[8:9]
        v_add_u32 v210, s38, v210
        v_cvt_f16_f32 v46, v46
        global_store_short v210, v46, s[8:9]
        v_add_u32 v210, s38, v210
        v_cvt_f16_f32 v47, v47
        global_store_short v210, v47, s[8:9]
        v_add_u32 v210, s38, v210
.Lstored_1_0:
.Lskip_1_0:
        s_mov_b32 exec_lo, s41
        // tile 1 1: n = first n + 16i + 8 half, m = first m + 16j + row
        v_lshlrev_b32 v208, 3, v2
        v_add_u32 v208, s32, v208
        v_add_u32 v208, 16, v208
        v_add_u32 v209, s33, v1
        v_add_u32 v209, 16, v209
        v_cmp_gt_u32 vcc_lo, s16, v208
        v_cmp_gt_u32 s40, s17, v209
        s_and_b32 vcc_lo, vcc_lo, s40
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s41, vcc_lo
        s_cbranch_execz .Lskip_1_1
        s_cmp_eq_u64 s[10:11], 0
        s_cbranch_scc1 .Lno_bias_1_1
        v_lshlrev_b32 v210, 2, v208
        global_load_dwordx4 v[212:215], v210, s[10:11]
        global_load_dwordx4 v[216:219], v210, s[10:11] offset:16
        s_wait_loadcnt 0x0
        v_add_f32 v48, v48, v212
        v_add_f32 v49, v49, v213
        v_add_f32 v50, v50, v214
        v_add_f32 v51, v51, v215
        v_add_f32 v52, v52, v216
        v_add_f32 v53, v53, v217
        v_add_f32 v54, v54, v218
        v_add_f32 v55, v55, v219
.Lno_bias_1_1:
        s_bitcmp1_b32 s22, 0
        s_cbranch_scc0 .Lno_gelu_1_1
        s_bitcmp1_b32 s22, 3
        s_cbranch_scc1 .Lgelu_tanh_1_1
        v_mul_f32_e64 v220, |v48|, 0x3f3504f3
        v_mov_b32 v221, 0x38349f61
        v_fma_f32 v221, v221, v220, 0x399100c1
        v_fma_f32 v221, v221, v220, 0x391f6662
        v_fma_f32 v221, v221, v220, 0x3c17e3ef
        v_fma_f32 v221, v221, v220, 0x3d2d3083
        v_fma_f32 v221, v221, v220, 0x3d906eba
        v_fma_f32 v221, v221, v220, 1.0
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_rcp_f32 v222, v221
        v_sub_f32 v223, 2.0, v222
        v_cmp_gt_f32 vcc_lo, 0, v48
        s_wait_alu 0xfffd
        v_cndmask_b32 v223, v223, v222, vcc_lo
        v_mul_f32 v48, v48, v223
        v_mul_f32 v48, 0.5, v48
        v_mul_f32_e64 v220, |v49|, 0x3f3504f3
        v_mov_b32 v221, 0x38349f61
        v_fma_f32 v221, v221, v220, 0x399100c1
        v_fma_f32 v221, v221, v220, 0x391f6662
        v_fma_f32 v221, v221, v220, 0x3c17e3ef
        v_fma_f32 v221, v221, v220, 0x3d2d3083
        v_fma_f32 v221, v221, v220, 0x3d906eba
        v_fma_f32 v221, v221, v220, 1.0
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_rcp_f32 v222, v221
        v_sub_f32 v223, 2.0, v222
        v_cmp_gt_f32 vcc_lo, 0, v49
        s_wait_alu 0xfffd
        v_cndmask_b32 v223, v223, v222, vcc_lo
        v_mul_f32 v49, v49, v223
        v_mul_f32 v49, 0.5, v49
        v_mul_f32_e64 v220, |v50|, 0x3f3504f3
        v_mov_b32 v221, 0x38349f61
        v_fma_f32 v221, v221, v220, 0x399100c1
        v_fma_f32 v221, v221, v220, 0x391f6662
        v_fma_f32 v221, v221, v220, 0x3c17e3ef
        v_fma_f32 v221, v221, v220, 0x3d2d3083
        v_fma_f32 v221, v221, v220, 0x3d906eba
        v_fma_f32 v221, v221, v220, 1.0
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_rcp_f32 v222, v221
        v_sub_f32 v223, 2.0, v222
        v_cmp_gt_f32 vcc_lo, 0, v50
        s_wait_alu 0xfffd
        v_cndmask_b32 v223, v223, v222, vcc_lo
        v_mul_f32 v50, v50, v223
        v_mul_f32 v50, 0.5, v50
        v_mul_f32_e64 v220, |v51|, 0x3f3504f3
        v_mov_b32 v221, 0x38349f61
        v_fma_f32 v221, v221, v220, 0x399100c1
        v_fma_f32 v221, v221, v220, 0x391f6662
        v_fma_f32 v221, v221, v220, 0x3c17e3ef
        v_fma_f32 v221, v221, v220, 0x3d2d3083
        v_fma_f32 v221, v221, v220, 0x3d906eba
        v_fma_f32 v221, v221, v220, 1.0
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_rcp_f32 v222, v221
        v_sub_f32 v223, 2.0, v222
        v_cmp_gt_f32 vcc_lo, 0, v51
        s_wait_alu 0xfffd
        v_cndmask_b32 v223, v223, v222, vcc_lo
        v_mul_f32 v51, v51, v223
        v_mul_f32 v51, 0.5, v51
        v_mul_f32_e64 v220, |v52|, 0x3f3504f3
        v_mov_b32 v221, 0x38349f61
        v_fma_f32 v221, v221, v220, 0x399100c1
        v_fma_f32 v221, v221, v220, 0x391f6662
        v_fma_f32 v221, v221, v220, 0x3c17e3ef
        v_fma_f32 v221, v221, v220, 0x3d2d3083
        v_fma_f32 v221, v221, v220, 0x3d906eba
        v_fma_f32 v221, v221, v220, 1.0
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_rcp_f32 v222, v221
        v_sub_f32 v223, 2.0, v222
        v_cmp_gt_f32 vcc_lo, 0, v52
        s_wait_alu 0xfffd
        v_cndmask_b32 v223, v223, v222, vcc_lo
        v_mul_f32 v52, v52, v223
        v_mul_f32 v52, 0.5, v52
        v_mul_f32_e64 v220, |v53|, 0x3f3504f3
        v_mov_b32 v221, 0x38349f61
        v_fma_f32 v221, v221, v220, 0x399100c1
        v_fma_f32 v221, v221, v220, 0x391f6662
        v_fma_f32 v221, v221, v220, 0x3c17e3ef
        v_fma_f32 v221, v221, v220, 0x3d2d3083
        v_fma_f32 v221, v221, v220, 0x3d906eba
        v_fma_f32 v221, v221, v220, 1.0
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_rcp_f32 v222, v221
        v_sub_f32 v223, 2.0, v222
        v_cmp_gt_f32 vcc_lo, 0, v53
        s_wait_alu 0xfffd
        v_cndmask_b32 v223, v223, v222, vcc_lo
        v_mul_f32 v53, v53, v223
        v_mul_f32 v53, 0.5, v53
        v_mul_f32_e64 v220, |v54|, 0x3f3504f3
        v_mov_b32 v221, 0x38349f61
        v_fma_f32 v221, v221, v220, 0x399100c1
        v_fma_f32 v221, v221, v220, 0x391f6662
        v_fma_f32 v221, v221, v220, 0x3c17e3ef
        v_fma_f32 v221, v221, v220, 0x3d2d3083
        v_fma_f32 v221, v221, v220, 0x3d906eba
        v_fma_f32 v221, v221, v220, 1.0
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_rcp_f32 v222, v221
        v_sub_f32 v223, 2.0, v222
        v_cmp_gt_f32 vcc_lo, 0, v54
        s_wait_alu 0xfffd
        v_cndmask_b32 v223, v223, v222, vcc_lo
        v_mul_f32 v54, v54, v223
        v_mul_f32 v54, 0.5, v54
        v_mul_f32_e64 v220, |v55|, 0x3f3504f3
        v_mov_b32 v221, 0x38349f61
        v_fma_f32 v221, v221, v220, 0x399100c1
        v_fma_f32 v221, v221, v220, 0x391f6662
        v_fma_f32 v221, v221, v220, 0x3c17e3ef
        v_fma_f32 v221, v221, v220, 0x3d2d3083
        v_fma_f32 v221, v221, v220, 0x3d906eba
        v_fma_f32 v221, v221, v220, 1.0
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_rcp_f32 v222, v221
        v_sub_f32 v223, 2.0, v222
        v_cmp_gt_f32 vcc_lo, 0, v55
        s_wait_alu 0xfffd
        v_cndmask_b32 v223, v223, v222, vcc_lo
        v_mul_f32 v55, v55, v223
        v_mul_f32 v55, 0.5, v55
        s_branch .Lno_gelu_1_1
.Lgelu_tanh_1_1:
        v_mul_f32 v220, v48, v48
        v_mul_f32 v220, v220, v48
        v_fma_f32 v220, 0x3d372713, v220, v48
        v_mul_f32 v220, 0xc0135761, v220
        v_exp_f32 v220, v220
        v_add_f32 v220, 1.0, v220
        v_rcp_f32 v220, v220
        v_mul_f32 v48, v48, v220
        v_mul_f32 v220, v49, v49
        v_mul_f32 v220, v220, v49
        v_fma_f32 v220, 0x3d372713, v220, v49
        v_mul_f32 v220, 0xc0135761, v220
        v_exp_f32 v220, v220
        v_add_f32 v220, 1.0, v220
        v_rcp_f32 v220, v220
        v_mul_f32 v49, v49, v220
        v_mul_f32 v220, v50, v50
        v_mul_f32 v220, v220, v50
        v_fma_f32 v220, 0x3d372713, v220, v50
        v_mul_f32 v220, 0xc0135761, v220
        v_exp_f32 v220, v220
        v_add_f32 v220, 1.0, v220
        v_rcp_f32 v220, v220
        v_mul_f32 v50, v50, v220
        v_mul_f32 v220, v51, v51
        v_mul_f32 v220, v220, v51
        v_fma_f32 v220, 0x3d372713, v220, v51
        v_mul_f32 v220, 0xc0135761, v220
        v_exp_f32 v220, v220
        v_add_f32 v220, 1.0, v220
        v_rcp_f32 v220, v220
        v_mul_f32 v51, v51, v220
        v_mul_f32 v220, v52, v52
        v_mul_f32 v220, v220, v52
        v_fma_f32 v220, 0x3d372713, v220, v52
        v_mul_f32 v220, 0xc0135761, v220
        v_exp_f32 v220, v220
        v_add_f32 v220, 1.0, v220
        v_rcp_f32 v220, v220
        v_mul_f32 v52, v52, v220
        v_mul_f32 v220, v53, v53
        v_mul_f32 v220, v220, v53
        v_fma_f32 v220, 0x3d372713, v220, v53
        v_mul_f32 v220, 0xc0135761, v220
        v_exp_f32 v220, v220
        v_add_f32 v220, 1.0, v220
        v_rcp_f32 v220, v220
        v_mul_f32 v53, v53, v220
        v_mul_f32 v220, v54, v54
        v_mul_f32 v220, v220, v54
        v_fma_f32 v220, 0x3d372713, v220, v54
        v_mul_f32 v220, 0xc0135761, v220
        v_exp_f32 v220, v220
        v_add_f32 v220, 1.0, v220
        v_rcp_f32 v220, v220
        v_mul_f32 v54, v54, v220
        v_mul_f32 v220, v55, v55
        v_mul_f32 v220, v220, v55
        v_fma_f32 v220, 0x3d372713, v220, v55
        v_mul_f32 v220, 0xc0135761, v220
        v_exp_f32 v220, v220
        v_add_f32 v220, 1.0, v220
        v_rcp_f32 v220, v220
        v_mul_f32 v55, v55, v220
.Lno_gelu_1_1:
        s_bitcmp1_b32 s22, 2
        s_cbranch_scc1 .Ltransposed_1_1
        // the row-major offset (m ldc + n)
        v_mul_lo_u32 v210, v209, s21
        v_add_u32 v210, v210, v208
        s_bitcmp1_b32 s22, 1
        s_cbranch_scc1 .Lhalf_1_1
        v_lshlrev_b32 v210, 2, v210
        s_cmp_eq_u64 s[12:13], 0
        s_cbranch_scc1 .Lno_residual_1_1
        global_load_dwordx4 v[212:215], v210, s[12:13]
        global_load_dwordx4 v[216:219], v210, s[12:13] offset:16
        s_wait_loadcnt 0x0
        v_add_f32 v48, v212, v48
        v_add_f32 v49, v213, v49
        v_add_f32 v50, v214, v50
        v_add_f32 v51, v215, v51
        v_add_f32 v52, v216, v52
        v_add_f32 v53, v217, v53
        v_add_f32 v54, v218, v54
        v_add_f32 v55, v219, v55
.Lno_residual_1_1:
        global_store_dwordx4 v210, v[48:51], s[8:9]
        global_store_dwordx4 v210, v[52:55], s[8:9] offset:16
        s_branch .Lstored_1_1
.Lhalf_1_1:
        v_lshlrev_b32 v210, 1, v210
        v_cvt_f16_f32 v48, v48
        v_cvt_f16_f32 v49, v49
        v_cvt_f16_f32 v50, v50
        v_cvt_f16_f32 v51, v51
        v_cvt_f16_f32 v52, v52
        v_cvt_f16_f32 v53, v53
        v_cvt_f16_f32 v54, v54
        v_cvt_f16_f32 v55, v55
        v_pack_b32_f16 v212, v48, v49
        v_pack_b32_f16 v213, v50, v51
        v_pack_b32_f16 v214, v52, v53
        v_pack_b32_f16 v215, v54, v55
        global_store_dwordx4 v210, v[212:215], s[8:9]
        s_branch .Lstored_1_1
.Ltransposed_1_1:
        // C[n][m] at n ldc + m, the eight n a lane holds one ldc apart
        v_mul_lo_u32 v210, v208, s21
        v_add_u32 v210, v210, v209
        v_lshlrev_b32 v210, 1, v210
        v_cvt_f16_f32 v48, v48
        global_store_short v210, v48, s[8:9]
        v_add_u32 v210, s38, v210
        v_cvt_f16_f32 v49, v49
        global_store_short v210, v49, s[8:9]
        v_add_u32 v210, s38, v210
        v_cvt_f16_f32 v50, v50
        global_store_short v210, v50, s[8:9]
        v_add_u32 v210, s38, v210
        v_cvt_f16_f32 v51, v51
        global_store_short v210, v51, s[8:9]
        v_add_u32 v210, s38, v210
        v_cvt_f16_f32 v52, v52
        global_store_short v210, v52, s[8:9]
        v_add_u32 v210, s38, v210
        v_cvt_f16_f32 v53, v53
        global_store_short v210, v53, s[8:9]
        v_add_u32 v210, s38, v210
        v_cvt_f16_f32 v54, v54
        global_store_short v210, v54, s[8:9]
        v_add_u32 v210, s38, v210
        v_cvt_f16_f32 v55, v55
        global_store_short v210, v55, s[8:9]
        v_add_u32 v210, s38, v210
.Lstored_1_1:
.Lskip_1_1:
        s_mov_b32 exec_lo, s41
        // tile 1 2: n = first n + 16i + 8 half, m = first m + 16j + row
        v_lshlrev_b32 v208, 3, v2
        v_add_u32 v208, s32, v208
        v_add_u32 v208, 16, v208
        v_add_u32 v209, s33, v1
        v_add_u32 v209, 32, v209
        v_cmp_gt_u32 vcc_lo, s16, v208
        v_cmp_gt_u32 s40, s17, v209
        s_and_b32 vcc_lo, vcc_lo, s40
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s41, vcc_lo
        s_cbranch_execz .Lskip_1_2
        s_cmp_eq_u64 s[10:11], 0
        s_cbranch_scc1 .Lno_bias_1_2
        v_lshlrev_b32 v210, 2, v208
        global_load_dwordx4 v[212:215], v210, s[10:11]
        global_load_dwordx4 v[216:219], v210, s[10:11] offset:16
        s_wait_loadcnt 0x0
        v_add_f32 v56, v56, v212
        v_add_f32 v57, v57, v213
        v_add_f32 v58, v58, v214
        v_add_f32 v59, v59, v215
        v_add_f32 v60, v60, v216
        v_add_f32 v61, v61, v217
        v_add_f32 v62, v62, v218
        v_add_f32 v63, v63, v219
.Lno_bias_1_2:
        s_bitcmp1_b32 s22, 0
        s_cbranch_scc0 .Lno_gelu_1_2
        s_bitcmp1_b32 s22, 3
        s_cbranch_scc1 .Lgelu_tanh_1_2
        v_mul_f32_e64 v220, |v56|, 0x3f3504f3
        v_mov_b32 v221, 0x38349f61
        v_fma_f32 v221, v221, v220, 0x399100c1
        v_fma_f32 v221, v221, v220, 0x391f6662
        v_fma_f32 v221, v221, v220, 0x3c17e3ef
        v_fma_f32 v221, v221, v220, 0x3d2d3083
        v_fma_f32 v221, v221, v220, 0x3d906eba
        v_fma_f32 v221, v221, v220, 1.0
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_rcp_f32 v222, v221
        v_sub_f32 v223, 2.0, v222
        v_cmp_gt_f32 vcc_lo, 0, v56
        s_wait_alu 0xfffd
        v_cndmask_b32 v223, v223, v222, vcc_lo
        v_mul_f32 v56, v56, v223
        v_mul_f32 v56, 0.5, v56
        v_mul_f32_e64 v220, |v57|, 0x3f3504f3
        v_mov_b32 v221, 0x38349f61
        v_fma_f32 v221, v221, v220, 0x399100c1
        v_fma_f32 v221, v221, v220, 0x391f6662
        v_fma_f32 v221, v221, v220, 0x3c17e3ef
        v_fma_f32 v221, v221, v220, 0x3d2d3083
        v_fma_f32 v221, v221, v220, 0x3d906eba
        v_fma_f32 v221, v221, v220, 1.0
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_rcp_f32 v222, v221
        v_sub_f32 v223, 2.0, v222
        v_cmp_gt_f32 vcc_lo, 0, v57
        s_wait_alu 0xfffd
        v_cndmask_b32 v223, v223, v222, vcc_lo
        v_mul_f32 v57, v57, v223
        v_mul_f32 v57, 0.5, v57
        v_mul_f32_e64 v220, |v58|, 0x3f3504f3
        v_mov_b32 v221, 0x38349f61
        v_fma_f32 v221, v221, v220, 0x399100c1
        v_fma_f32 v221, v221, v220, 0x391f6662
        v_fma_f32 v221, v221, v220, 0x3c17e3ef
        v_fma_f32 v221, v221, v220, 0x3d2d3083
        v_fma_f32 v221, v221, v220, 0x3d906eba
        v_fma_f32 v221, v221, v220, 1.0
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_rcp_f32 v222, v221
        v_sub_f32 v223, 2.0, v222
        v_cmp_gt_f32 vcc_lo, 0, v58
        s_wait_alu 0xfffd
        v_cndmask_b32 v223, v223, v222, vcc_lo
        v_mul_f32 v58, v58, v223
        v_mul_f32 v58, 0.5, v58
        v_mul_f32_e64 v220, |v59|, 0x3f3504f3
        v_mov_b32 v221, 0x38349f61
        v_fma_f32 v221, v221, v220, 0x399100c1
        v_fma_f32 v221, v221, v220, 0x391f6662
        v_fma_f32 v221, v221, v220, 0x3c17e3ef
        v_fma_f32 v221, v221, v220, 0x3d2d3083
        v_fma_f32 v221, v221, v220, 0x3d906eba
        v_fma_f32 v221, v221, v220, 1.0
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_rcp_f32 v222, v221
        v_sub_f32 v223, 2.0, v222
        v_cmp_gt_f32 vcc_lo, 0, v59
        s_wait_alu 0xfffd
        v_cndmask_b32 v223, v223, v222, vcc_lo
        v_mul_f32 v59, v59, v223
        v_mul_f32 v59, 0.5, v59
        v_mul_f32_e64 v220, |v60|, 0x3f3504f3
        v_mov_b32 v221, 0x38349f61
        v_fma_f32 v221, v221, v220, 0x399100c1
        v_fma_f32 v221, v221, v220, 0x391f6662
        v_fma_f32 v221, v221, v220, 0x3c17e3ef
        v_fma_f32 v221, v221, v220, 0x3d2d3083
        v_fma_f32 v221, v221, v220, 0x3d906eba
        v_fma_f32 v221, v221, v220, 1.0
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_rcp_f32 v222, v221
        v_sub_f32 v223, 2.0, v222
        v_cmp_gt_f32 vcc_lo, 0, v60
        s_wait_alu 0xfffd
        v_cndmask_b32 v223, v223, v222, vcc_lo
        v_mul_f32 v60, v60, v223
        v_mul_f32 v60, 0.5, v60
        v_mul_f32_e64 v220, |v61|, 0x3f3504f3
        v_mov_b32 v221, 0x38349f61
        v_fma_f32 v221, v221, v220, 0x399100c1
        v_fma_f32 v221, v221, v220, 0x391f6662
        v_fma_f32 v221, v221, v220, 0x3c17e3ef
        v_fma_f32 v221, v221, v220, 0x3d2d3083
        v_fma_f32 v221, v221, v220, 0x3d906eba
        v_fma_f32 v221, v221, v220, 1.0
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_rcp_f32 v222, v221
        v_sub_f32 v223, 2.0, v222
        v_cmp_gt_f32 vcc_lo, 0, v61
        s_wait_alu 0xfffd
        v_cndmask_b32 v223, v223, v222, vcc_lo
        v_mul_f32 v61, v61, v223
        v_mul_f32 v61, 0.5, v61
        v_mul_f32_e64 v220, |v62|, 0x3f3504f3
        v_mov_b32 v221, 0x38349f61
        v_fma_f32 v221, v221, v220, 0x399100c1
        v_fma_f32 v221, v221, v220, 0x391f6662
        v_fma_f32 v221, v221, v220, 0x3c17e3ef
        v_fma_f32 v221, v221, v220, 0x3d2d3083
        v_fma_f32 v221, v221, v220, 0x3d906eba
        v_fma_f32 v221, v221, v220, 1.0
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_rcp_f32 v222, v221
        v_sub_f32 v223, 2.0, v222
        v_cmp_gt_f32 vcc_lo, 0, v62
        s_wait_alu 0xfffd
        v_cndmask_b32 v223, v223, v222, vcc_lo
        v_mul_f32 v62, v62, v223
        v_mul_f32 v62, 0.5, v62
        v_mul_f32_e64 v220, |v63|, 0x3f3504f3
        v_mov_b32 v221, 0x38349f61
        v_fma_f32 v221, v221, v220, 0x399100c1
        v_fma_f32 v221, v221, v220, 0x391f6662
        v_fma_f32 v221, v221, v220, 0x3c17e3ef
        v_fma_f32 v221, v221, v220, 0x3d2d3083
        v_fma_f32 v221, v221, v220, 0x3d906eba
        v_fma_f32 v221, v221, v220, 1.0
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_rcp_f32 v222, v221
        v_sub_f32 v223, 2.0, v222
        v_cmp_gt_f32 vcc_lo, 0, v63
        s_wait_alu 0xfffd
        v_cndmask_b32 v223, v223, v222, vcc_lo
        v_mul_f32 v63, v63, v223
        v_mul_f32 v63, 0.5, v63
        s_branch .Lno_gelu_1_2
.Lgelu_tanh_1_2:
        v_mul_f32 v220, v56, v56
        v_mul_f32 v220, v220, v56
        v_fma_f32 v220, 0x3d372713, v220, v56
        v_mul_f32 v220, 0xc0135761, v220
        v_exp_f32 v220, v220
        v_add_f32 v220, 1.0, v220
        v_rcp_f32 v220, v220
        v_mul_f32 v56, v56, v220
        v_mul_f32 v220, v57, v57
        v_mul_f32 v220, v220, v57
        v_fma_f32 v220, 0x3d372713, v220, v57
        v_mul_f32 v220, 0xc0135761, v220
        v_exp_f32 v220, v220
        v_add_f32 v220, 1.0, v220
        v_rcp_f32 v220, v220
        v_mul_f32 v57, v57, v220
        v_mul_f32 v220, v58, v58
        v_mul_f32 v220, v220, v58
        v_fma_f32 v220, 0x3d372713, v220, v58
        v_mul_f32 v220, 0xc0135761, v220
        v_exp_f32 v220, v220
        v_add_f32 v220, 1.0, v220
        v_rcp_f32 v220, v220
        v_mul_f32 v58, v58, v220
        v_mul_f32 v220, v59, v59
        v_mul_f32 v220, v220, v59
        v_fma_f32 v220, 0x3d372713, v220, v59
        v_mul_f32 v220, 0xc0135761, v220
        v_exp_f32 v220, v220
        v_add_f32 v220, 1.0, v220
        v_rcp_f32 v220, v220
        v_mul_f32 v59, v59, v220
        v_mul_f32 v220, v60, v60
        v_mul_f32 v220, v220, v60
        v_fma_f32 v220, 0x3d372713, v220, v60
        v_mul_f32 v220, 0xc0135761, v220
        v_exp_f32 v220, v220
        v_add_f32 v220, 1.0, v220
        v_rcp_f32 v220, v220
        v_mul_f32 v60, v60, v220
        v_mul_f32 v220, v61, v61
        v_mul_f32 v220, v220, v61
        v_fma_f32 v220, 0x3d372713, v220, v61
        v_mul_f32 v220, 0xc0135761, v220
        v_exp_f32 v220, v220
        v_add_f32 v220, 1.0, v220
        v_rcp_f32 v220, v220
        v_mul_f32 v61, v61, v220
        v_mul_f32 v220, v62, v62
        v_mul_f32 v220, v220, v62
        v_fma_f32 v220, 0x3d372713, v220, v62
        v_mul_f32 v220, 0xc0135761, v220
        v_exp_f32 v220, v220
        v_add_f32 v220, 1.0, v220
        v_rcp_f32 v220, v220
        v_mul_f32 v62, v62, v220
        v_mul_f32 v220, v63, v63
        v_mul_f32 v220, v220, v63
        v_fma_f32 v220, 0x3d372713, v220, v63
        v_mul_f32 v220, 0xc0135761, v220
        v_exp_f32 v220, v220
        v_add_f32 v220, 1.0, v220
        v_rcp_f32 v220, v220
        v_mul_f32 v63, v63, v220
.Lno_gelu_1_2:
        s_bitcmp1_b32 s22, 2
        s_cbranch_scc1 .Ltransposed_1_2
        // the row-major offset (m ldc + n)
        v_mul_lo_u32 v210, v209, s21
        v_add_u32 v210, v210, v208
        s_bitcmp1_b32 s22, 1
        s_cbranch_scc1 .Lhalf_1_2
        v_lshlrev_b32 v210, 2, v210
        s_cmp_eq_u64 s[12:13], 0
        s_cbranch_scc1 .Lno_residual_1_2
        global_load_dwordx4 v[212:215], v210, s[12:13]
        global_load_dwordx4 v[216:219], v210, s[12:13] offset:16
        s_wait_loadcnt 0x0
        v_add_f32 v56, v212, v56
        v_add_f32 v57, v213, v57
        v_add_f32 v58, v214, v58
        v_add_f32 v59, v215, v59
        v_add_f32 v60, v216, v60
        v_add_f32 v61, v217, v61
        v_add_f32 v62, v218, v62
        v_add_f32 v63, v219, v63
.Lno_residual_1_2:
        global_store_dwordx4 v210, v[56:59], s[8:9]
        global_store_dwordx4 v210, v[60:63], s[8:9] offset:16
        s_branch .Lstored_1_2
.Lhalf_1_2:
        v_lshlrev_b32 v210, 1, v210
        v_cvt_f16_f32 v56, v56
        v_cvt_f16_f32 v57, v57
        v_cvt_f16_f32 v58, v58
        v_cvt_f16_f32 v59, v59
        v_cvt_f16_f32 v60, v60
        v_cvt_f16_f32 v61, v61
        v_cvt_f16_f32 v62, v62
        v_cvt_f16_f32 v63, v63
        v_pack_b32_f16 v212, v56, v57
        v_pack_b32_f16 v213, v58, v59
        v_pack_b32_f16 v214, v60, v61
        v_pack_b32_f16 v215, v62, v63
        global_store_dwordx4 v210, v[212:215], s[8:9]
        s_branch .Lstored_1_2
.Ltransposed_1_2:
        // C[n][m] at n ldc + m, the eight n a lane holds one ldc apart
        v_mul_lo_u32 v210, v208, s21
        v_add_u32 v210, v210, v209
        v_lshlrev_b32 v210, 1, v210
        v_cvt_f16_f32 v56, v56
        global_store_short v210, v56, s[8:9]
        v_add_u32 v210, s38, v210
        v_cvt_f16_f32 v57, v57
        global_store_short v210, v57, s[8:9]
        v_add_u32 v210, s38, v210
        v_cvt_f16_f32 v58, v58
        global_store_short v210, v58, s[8:9]
        v_add_u32 v210, s38, v210
        v_cvt_f16_f32 v59, v59
        global_store_short v210, v59, s[8:9]
        v_add_u32 v210, s38, v210
        v_cvt_f16_f32 v60, v60
        global_store_short v210, v60, s[8:9]
        v_add_u32 v210, s38, v210
        v_cvt_f16_f32 v61, v61
        global_store_short v210, v61, s[8:9]
        v_add_u32 v210, s38, v210
        v_cvt_f16_f32 v62, v62
        global_store_short v210, v62, s[8:9]
        v_add_u32 v210, s38, v210
        v_cvt_f16_f32 v63, v63
        global_store_short v210, v63, s[8:9]
        v_add_u32 v210, s38, v210
.Lstored_1_2:
.Lskip_1_2:
        s_mov_b32 exec_lo, s41
        // tile 1 3: n = first n + 16i + 8 half, m = first m + 16j + row
        v_lshlrev_b32 v208, 3, v2
        v_add_u32 v208, s32, v208
        v_add_u32 v208, 16, v208
        v_add_u32 v209, s33, v1
        v_add_u32 v209, 48, v209
        v_cmp_gt_u32 vcc_lo, s16, v208
        v_cmp_gt_u32 s40, s17, v209
        s_and_b32 vcc_lo, vcc_lo, s40
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s41, vcc_lo
        s_cbranch_execz .Lskip_1_3
        s_cmp_eq_u64 s[10:11], 0
        s_cbranch_scc1 .Lno_bias_1_3
        v_lshlrev_b32 v210, 2, v208
        global_load_dwordx4 v[212:215], v210, s[10:11]
        global_load_dwordx4 v[216:219], v210, s[10:11] offset:16
        s_wait_loadcnt 0x0
        v_add_f32 v64, v64, v212
        v_add_f32 v65, v65, v213
        v_add_f32 v66, v66, v214
        v_add_f32 v67, v67, v215
        v_add_f32 v68, v68, v216
        v_add_f32 v69, v69, v217
        v_add_f32 v70, v70, v218
        v_add_f32 v71, v71, v219
.Lno_bias_1_3:
        s_bitcmp1_b32 s22, 0
        s_cbranch_scc0 .Lno_gelu_1_3
        s_bitcmp1_b32 s22, 3
        s_cbranch_scc1 .Lgelu_tanh_1_3
        v_mul_f32_e64 v220, |v64|, 0x3f3504f3
        v_mov_b32 v221, 0x38349f61
        v_fma_f32 v221, v221, v220, 0x399100c1
        v_fma_f32 v221, v221, v220, 0x391f6662
        v_fma_f32 v221, v221, v220, 0x3c17e3ef
        v_fma_f32 v221, v221, v220, 0x3d2d3083
        v_fma_f32 v221, v221, v220, 0x3d906eba
        v_fma_f32 v221, v221, v220, 1.0
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_rcp_f32 v222, v221
        v_sub_f32 v223, 2.0, v222
        v_cmp_gt_f32 vcc_lo, 0, v64
        s_wait_alu 0xfffd
        v_cndmask_b32 v223, v223, v222, vcc_lo
        v_mul_f32 v64, v64, v223
        v_mul_f32 v64, 0.5, v64
        v_mul_f32_e64 v220, |v65|, 0x3f3504f3
        v_mov_b32 v221, 0x38349f61
        v_fma_f32 v221, v221, v220, 0x399100c1
        v_fma_f32 v221, v221, v220, 0x391f6662
        v_fma_f32 v221, v221, v220, 0x3c17e3ef
        v_fma_f32 v221, v221, v220, 0x3d2d3083
        v_fma_f32 v221, v221, v220, 0x3d906eba
        v_fma_f32 v221, v221, v220, 1.0
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_rcp_f32 v222, v221
        v_sub_f32 v223, 2.0, v222
        v_cmp_gt_f32 vcc_lo, 0, v65
        s_wait_alu 0xfffd
        v_cndmask_b32 v223, v223, v222, vcc_lo
        v_mul_f32 v65, v65, v223
        v_mul_f32 v65, 0.5, v65
        v_mul_f32_e64 v220, |v66|, 0x3f3504f3
        v_mov_b32 v221, 0x38349f61
        v_fma_f32 v221, v221, v220, 0x399100c1
        v_fma_f32 v221, v221, v220, 0x391f6662
        v_fma_f32 v221, v221, v220, 0x3c17e3ef
        v_fma_f32 v221, v221, v220, 0x3d2d3083
        v_fma_f32 v221, v221, v220, 0x3d906eba
        v_fma_f32 v221, v221, v220, 1.0
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_rcp_f32 v222, v221
        v_sub_f32 v223, 2.0, v222
        v_cmp_gt_f32 vcc_lo, 0, v66
        s_wait_alu 0xfffd
        v_cndmask_b32 v223, v223, v222, vcc_lo
        v_mul_f32 v66, v66, v223
        v_mul_f32 v66, 0.5, v66
        v_mul_f32_e64 v220, |v67|, 0x3f3504f3
        v_mov_b32 v221, 0x38349f61
        v_fma_f32 v221, v221, v220, 0x399100c1
        v_fma_f32 v221, v221, v220, 0x391f6662
        v_fma_f32 v221, v221, v220, 0x3c17e3ef
        v_fma_f32 v221, v221, v220, 0x3d2d3083
        v_fma_f32 v221, v221, v220, 0x3d906eba
        v_fma_f32 v221, v221, v220, 1.0
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_rcp_f32 v222, v221
        v_sub_f32 v223, 2.0, v222
        v_cmp_gt_f32 vcc_lo, 0, v67
        s_wait_alu 0xfffd
        v_cndmask_b32 v223, v223, v222, vcc_lo
        v_mul_f32 v67, v67, v223
        v_mul_f32 v67, 0.5, v67
        v_mul_f32_e64 v220, |v68|, 0x3f3504f3
        v_mov_b32 v221, 0x38349f61
        v_fma_f32 v221, v221, v220, 0x399100c1
        v_fma_f32 v221, v221, v220, 0x391f6662
        v_fma_f32 v221, v221, v220, 0x3c17e3ef
        v_fma_f32 v221, v221, v220, 0x3d2d3083
        v_fma_f32 v221, v221, v220, 0x3d906eba
        v_fma_f32 v221, v221, v220, 1.0
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_rcp_f32 v222, v221
        v_sub_f32 v223, 2.0, v222
        v_cmp_gt_f32 vcc_lo, 0, v68
        s_wait_alu 0xfffd
        v_cndmask_b32 v223, v223, v222, vcc_lo
        v_mul_f32 v68, v68, v223
        v_mul_f32 v68, 0.5, v68
        v_mul_f32_e64 v220, |v69|, 0x3f3504f3
        v_mov_b32 v221, 0x38349f61
        v_fma_f32 v221, v221, v220, 0x399100c1
        v_fma_f32 v221, v221, v220, 0x391f6662
        v_fma_f32 v221, v221, v220, 0x3c17e3ef
        v_fma_f32 v221, v221, v220, 0x3d2d3083
        v_fma_f32 v221, v221, v220, 0x3d906eba
        v_fma_f32 v221, v221, v220, 1.0
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_rcp_f32 v222, v221
        v_sub_f32 v223, 2.0, v222
        v_cmp_gt_f32 vcc_lo, 0, v69
        s_wait_alu 0xfffd
        v_cndmask_b32 v223, v223, v222, vcc_lo
        v_mul_f32 v69, v69, v223
        v_mul_f32 v69, 0.5, v69
        v_mul_f32_e64 v220, |v70|, 0x3f3504f3
        v_mov_b32 v221, 0x38349f61
        v_fma_f32 v221, v221, v220, 0x399100c1
        v_fma_f32 v221, v221, v220, 0x391f6662
        v_fma_f32 v221, v221, v220, 0x3c17e3ef
        v_fma_f32 v221, v221, v220, 0x3d2d3083
        v_fma_f32 v221, v221, v220, 0x3d906eba
        v_fma_f32 v221, v221, v220, 1.0
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_rcp_f32 v222, v221
        v_sub_f32 v223, 2.0, v222
        v_cmp_gt_f32 vcc_lo, 0, v70
        s_wait_alu 0xfffd
        v_cndmask_b32 v223, v223, v222, vcc_lo
        v_mul_f32 v70, v70, v223
        v_mul_f32 v70, 0.5, v70
        v_mul_f32_e64 v220, |v71|, 0x3f3504f3
        v_mov_b32 v221, 0x38349f61
        v_fma_f32 v221, v221, v220, 0x399100c1
        v_fma_f32 v221, v221, v220, 0x391f6662
        v_fma_f32 v221, v221, v220, 0x3c17e3ef
        v_fma_f32 v221, v221, v220, 0x3d2d3083
        v_fma_f32 v221, v221, v220, 0x3d906eba
        v_fma_f32 v221, v221, v220, 1.0
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_rcp_f32 v222, v221
        v_sub_f32 v223, 2.0, v222
        v_cmp_gt_f32 vcc_lo, 0, v71
        s_wait_alu 0xfffd
        v_cndmask_b32 v223, v223, v222, vcc_lo
        v_mul_f32 v71, v71, v223
        v_mul_f32 v71, 0.5, v71
        s_branch .Lno_gelu_1_3
.Lgelu_tanh_1_3:
        v_mul_f32 v220, v64, v64
        v_mul_f32 v220, v220, v64
        v_fma_f32 v220, 0x3d372713, v220, v64
        v_mul_f32 v220, 0xc0135761, v220
        v_exp_f32 v220, v220
        v_add_f32 v220, 1.0, v220
        v_rcp_f32 v220, v220
        v_mul_f32 v64, v64, v220
        v_mul_f32 v220, v65, v65
        v_mul_f32 v220, v220, v65
        v_fma_f32 v220, 0x3d372713, v220, v65
        v_mul_f32 v220, 0xc0135761, v220
        v_exp_f32 v220, v220
        v_add_f32 v220, 1.0, v220
        v_rcp_f32 v220, v220
        v_mul_f32 v65, v65, v220
        v_mul_f32 v220, v66, v66
        v_mul_f32 v220, v220, v66
        v_fma_f32 v220, 0x3d372713, v220, v66
        v_mul_f32 v220, 0xc0135761, v220
        v_exp_f32 v220, v220
        v_add_f32 v220, 1.0, v220
        v_rcp_f32 v220, v220
        v_mul_f32 v66, v66, v220
        v_mul_f32 v220, v67, v67
        v_mul_f32 v220, v220, v67
        v_fma_f32 v220, 0x3d372713, v220, v67
        v_mul_f32 v220, 0xc0135761, v220
        v_exp_f32 v220, v220
        v_add_f32 v220, 1.0, v220
        v_rcp_f32 v220, v220
        v_mul_f32 v67, v67, v220
        v_mul_f32 v220, v68, v68
        v_mul_f32 v220, v220, v68
        v_fma_f32 v220, 0x3d372713, v220, v68
        v_mul_f32 v220, 0xc0135761, v220
        v_exp_f32 v220, v220
        v_add_f32 v220, 1.0, v220
        v_rcp_f32 v220, v220
        v_mul_f32 v68, v68, v220
        v_mul_f32 v220, v69, v69
        v_mul_f32 v220, v220, v69
        v_fma_f32 v220, 0x3d372713, v220, v69
        v_mul_f32 v220, 0xc0135761, v220
        v_exp_f32 v220, v220
        v_add_f32 v220, 1.0, v220
        v_rcp_f32 v220, v220
        v_mul_f32 v69, v69, v220
        v_mul_f32 v220, v70, v70
        v_mul_f32 v220, v220, v70
        v_fma_f32 v220, 0x3d372713, v220, v70
        v_mul_f32 v220, 0xc0135761, v220
        v_exp_f32 v220, v220
        v_add_f32 v220, 1.0, v220
        v_rcp_f32 v220, v220
        v_mul_f32 v70, v70, v220
        v_mul_f32 v220, v71, v71
        v_mul_f32 v220, v220, v71
        v_fma_f32 v220, 0x3d372713, v220, v71
        v_mul_f32 v220, 0xc0135761, v220
        v_exp_f32 v220, v220
        v_add_f32 v220, 1.0, v220
        v_rcp_f32 v220, v220
        v_mul_f32 v71, v71, v220
.Lno_gelu_1_3:
        s_bitcmp1_b32 s22, 2
        s_cbranch_scc1 .Ltransposed_1_3
        // the row-major offset (m ldc + n)
        v_mul_lo_u32 v210, v209, s21
        v_add_u32 v210, v210, v208
        s_bitcmp1_b32 s22, 1
        s_cbranch_scc1 .Lhalf_1_3
        v_lshlrev_b32 v210, 2, v210
        s_cmp_eq_u64 s[12:13], 0
        s_cbranch_scc1 .Lno_residual_1_3
        global_load_dwordx4 v[212:215], v210, s[12:13]
        global_load_dwordx4 v[216:219], v210, s[12:13] offset:16
        s_wait_loadcnt 0x0
        v_add_f32 v64, v212, v64
        v_add_f32 v65, v213, v65
        v_add_f32 v66, v214, v66
        v_add_f32 v67, v215, v67
        v_add_f32 v68, v216, v68
        v_add_f32 v69, v217, v69
        v_add_f32 v70, v218, v70
        v_add_f32 v71, v219, v71
.Lno_residual_1_3:
        global_store_dwordx4 v210, v[64:67], s[8:9]
        global_store_dwordx4 v210, v[68:71], s[8:9] offset:16
        s_branch .Lstored_1_3
.Lhalf_1_3:
        v_lshlrev_b32 v210, 1, v210
        v_cvt_f16_f32 v64, v64
        v_cvt_f16_f32 v65, v65
        v_cvt_f16_f32 v66, v66
        v_cvt_f16_f32 v67, v67
        v_cvt_f16_f32 v68, v68
        v_cvt_f16_f32 v69, v69
        v_cvt_f16_f32 v70, v70
        v_cvt_f16_f32 v71, v71
        v_pack_b32_f16 v212, v64, v65
        v_pack_b32_f16 v213, v66, v67
        v_pack_b32_f16 v214, v68, v69
        v_pack_b32_f16 v215, v70, v71
        global_store_dwordx4 v210, v[212:215], s[8:9]
        s_branch .Lstored_1_3
.Ltransposed_1_3:
        // C[n][m] at n ldc + m, the eight n a lane holds one ldc apart
        v_mul_lo_u32 v210, v208, s21
        v_add_u32 v210, v210, v209
        v_lshlrev_b32 v210, 1, v210
        v_cvt_f16_f32 v64, v64
        global_store_short v210, v64, s[8:9]
        v_add_u32 v210, s38, v210
        v_cvt_f16_f32 v65, v65
        global_store_short v210, v65, s[8:9]
        v_add_u32 v210, s38, v210
        v_cvt_f16_f32 v66, v66
        global_store_short v210, v66, s[8:9]
        v_add_u32 v210, s38, v210
        v_cvt_f16_f32 v67, v67
        global_store_short v210, v67, s[8:9]
        v_add_u32 v210, s38, v210
        v_cvt_f16_f32 v68, v68
        global_store_short v210, v68, s[8:9]
        v_add_u32 v210, s38, v210
        v_cvt_f16_f32 v69, v69
        global_store_short v210, v69, s[8:9]
        v_add_u32 v210, s38, v210
        v_cvt_f16_f32 v70, v70
        global_store_short v210, v70, s[8:9]
        v_add_u32 v210, s38, v210
        v_cvt_f16_f32 v71, v71
        global_store_short v210, v71, s[8:9]
        v_add_u32 v210, s38, v210
.Lstored_1_3:
.Lskip_1_3:
        s_mov_b32 exec_lo, s41
        // tile 2 0: n = first n + 16i + 8 half, m = first m + 16j + row
        v_lshlrev_b32 v208, 3, v2
        v_add_u32 v208, s32, v208
        v_add_u32 v208, 32, v208
        v_add_u32 v209, s33, v1
        v_add_u32 v209, 0, v209
        v_cmp_gt_u32 vcc_lo, s16, v208
        v_cmp_gt_u32 s40, s17, v209
        s_and_b32 vcc_lo, vcc_lo, s40
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s41, vcc_lo
        s_cbranch_execz .Lskip_2_0
        s_cmp_eq_u64 s[10:11], 0
        s_cbranch_scc1 .Lno_bias_2_0
        v_lshlrev_b32 v210, 2, v208
        global_load_dwordx4 v[212:215], v210, s[10:11]
        global_load_dwordx4 v[216:219], v210, s[10:11] offset:16
        s_wait_loadcnt 0x0
        v_add_f32 v72, v72, v212
        v_add_f32 v73, v73, v213
        v_add_f32 v74, v74, v214
        v_add_f32 v75, v75, v215
        v_add_f32 v76, v76, v216
        v_add_f32 v77, v77, v217
        v_add_f32 v78, v78, v218
        v_add_f32 v79, v79, v219
.Lno_bias_2_0:
        s_bitcmp1_b32 s22, 0
        s_cbranch_scc0 .Lno_gelu_2_0
        s_bitcmp1_b32 s22, 3
        s_cbranch_scc1 .Lgelu_tanh_2_0
        v_mul_f32_e64 v220, |v72|, 0x3f3504f3
        v_mov_b32 v221, 0x38349f61
        v_fma_f32 v221, v221, v220, 0x399100c1
        v_fma_f32 v221, v221, v220, 0x391f6662
        v_fma_f32 v221, v221, v220, 0x3c17e3ef
        v_fma_f32 v221, v221, v220, 0x3d2d3083
        v_fma_f32 v221, v221, v220, 0x3d906eba
        v_fma_f32 v221, v221, v220, 1.0
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_rcp_f32 v222, v221
        v_sub_f32 v223, 2.0, v222
        v_cmp_gt_f32 vcc_lo, 0, v72
        s_wait_alu 0xfffd
        v_cndmask_b32 v223, v223, v222, vcc_lo
        v_mul_f32 v72, v72, v223
        v_mul_f32 v72, 0.5, v72
        v_mul_f32_e64 v220, |v73|, 0x3f3504f3
        v_mov_b32 v221, 0x38349f61
        v_fma_f32 v221, v221, v220, 0x399100c1
        v_fma_f32 v221, v221, v220, 0x391f6662
        v_fma_f32 v221, v221, v220, 0x3c17e3ef
        v_fma_f32 v221, v221, v220, 0x3d2d3083
        v_fma_f32 v221, v221, v220, 0x3d906eba
        v_fma_f32 v221, v221, v220, 1.0
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_rcp_f32 v222, v221
        v_sub_f32 v223, 2.0, v222
        v_cmp_gt_f32 vcc_lo, 0, v73
        s_wait_alu 0xfffd
        v_cndmask_b32 v223, v223, v222, vcc_lo
        v_mul_f32 v73, v73, v223
        v_mul_f32 v73, 0.5, v73
        v_mul_f32_e64 v220, |v74|, 0x3f3504f3
        v_mov_b32 v221, 0x38349f61
        v_fma_f32 v221, v221, v220, 0x399100c1
        v_fma_f32 v221, v221, v220, 0x391f6662
        v_fma_f32 v221, v221, v220, 0x3c17e3ef
        v_fma_f32 v221, v221, v220, 0x3d2d3083
        v_fma_f32 v221, v221, v220, 0x3d906eba
        v_fma_f32 v221, v221, v220, 1.0
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_rcp_f32 v222, v221
        v_sub_f32 v223, 2.0, v222
        v_cmp_gt_f32 vcc_lo, 0, v74
        s_wait_alu 0xfffd
        v_cndmask_b32 v223, v223, v222, vcc_lo
        v_mul_f32 v74, v74, v223
        v_mul_f32 v74, 0.5, v74
        v_mul_f32_e64 v220, |v75|, 0x3f3504f3
        v_mov_b32 v221, 0x38349f61
        v_fma_f32 v221, v221, v220, 0x399100c1
        v_fma_f32 v221, v221, v220, 0x391f6662
        v_fma_f32 v221, v221, v220, 0x3c17e3ef
        v_fma_f32 v221, v221, v220, 0x3d2d3083
        v_fma_f32 v221, v221, v220, 0x3d906eba
        v_fma_f32 v221, v221, v220, 1.0
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_rcp_f32 v222, v221
        v_sub_f32 v223, 2.0, v222
        v_cmp_gt_f32 vcc_lo, 0, v75
        s_wait_alu 0xfffd
        v_cndmask_b32 v223, v223, v222, vcc_lo
        v_mul_f32 v75, v75, v223
        v_mul_f32 v75, 0.5, v75
        v_mul_f32_e64 v220, |v76|, 0x3f3504f3
        v_mov_b32 v221, 0x38349f61
        v_fma_f32 v221, v221, v220, 0x399100c1
        v_fma_f32 v221, v221, v220, 0x391f6662
        v_fma_f32 v221, v221, v220, 0x3c17e3ef
        v_fma_f32 v221, v221, v220, 0x3d2d3083
        v_fma_f32 v221, v221, v220, 0x3d906eba
        v_fma_f32 v221, v221, v220, 1.0
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_rcp_f32 v222, v221
        v_sub_f32 v223, 2.0, v222
        v_cmp_gt_f32 vcc_lo, 0, v76
        s_wait_alu 0xfffd
        v_cndmask_b32 v223, v223, v222, vcc_lo
        v_mul_f32 v76, v76, v223
        v_mul_f32 v76, 0.5, v76
        v_mul_f32_e64 v220, |v77|, 0x3f3504f3
        v_mov_b32 v221, 0x38349f61
        v_fma_f32 v221, v221, v220, 0x399100c1
        v_fma_f32 v221, v221, v220, 0x391f6662
        v_fma_f32 v221, v221, v220, 0x3c17e3ef
        v_fma_f32 v221, v221, v220, 0x3d2d3083
        v_fma_f32 v221, v221, v220, 0x3d906eba
        v_fma_f32 v221, v221, v220, 1.0
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_rcp_f32 v222, v221
        v_sub_f32 v223, 2.0, v222
        v_cmp_gt_f32 vcc_lo, 0, v77
        s_wait_alu 0xfffd
        v_cndmask_b32 v223, v223, v222, vcc_lo
        v_mul_f32 v77, v77, v223
        v_mul_f32 v77, 0.5, v77
        v_mul_f32_e64 v220, |v78|, 0x3f3504f3
        v_mov_b32 v221, 0x38349f61
        v_fma_f32 v221, v221, v220, 0x399100c1
        v_fma_f32 v221, v221, v220, 0x391f6662
        v_fma_f32 v221, v221, v220, 0x3c17e3ef
        v_fma_f32 v221, v221, v220, 0x3d2d3083
        v_fma_f32 v221, v221, v220, 0x3d906eba
        v_fma_f32 v221, v221, v220, 1.0
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_rcp_f32 v222, v221
        v_sub_f32 v223, 2.0, v222
        v_cmp_gt_f32 vcc_lo, 0, v78
        s_wait_alu 0xfffd
        v_cndmask_b32 v223, v223, v222, vcc_lo
        v_mul_f32 v78, v78, v223
        v_mul_f32 v78, 0.5, v78
        v_mul_f32_e64 v220, |v79|, 0x3f3504f3
        v_mov_b32 v221, 0x38349f61
        v_fma_f32 v221, v221, v220, 0x399100c1
        v_fma_f32 v221, v221, v220, 0x391f6662
        v_fma_f32 v221, v221, v220, 0x3c17e3ef
        v_fma_f32 v221, v221, v220, 0x3d2d3083
        v_fma_f32 v221, v221, v220, 0x3d906eba
        v_fma_f32 v221, v221, v220, 1.0
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_rcp_f32 v222, v221
        v_sub_f32 v223, 2.0, v222
        v_cmp_gt_f32 vcc_lo, 0, v79
        s_wait_alu 0xfffd
        v_cndmask_b32 v223, v223, v222, vcc_lo
        v_mul_f32 v79, v79, v223
        v_mul_f32 v79, 0.5, v79
        s_branch .Lno_gelu_2_0
.Lgelu_tanh_2_0:
        v_mul_f32 v220, v72, v72
        v_mul_f32 v220, v220, v72
        v_fma_f32 v220, 0x3d372713, v220, v72
        v_mul_f32 v220, 0xc0135761, v220
        v_exp_f32 v220, v220
        v_add_f32 v220, 1.0, v220
        v_rcp_f32 v220, v220
        v_mul_f32 v72, v72, v220
        v_mul_f32 v220, v73, v73
        v_mul_f32 v220, v220, v73
        v_fma_f32 v220, 0x3d372713, v220, v73
        v_mul_f32 v220, 0xc0135761, v220
        v_exp_f32 v220, v220
        v_add_f32 v220, 1.0, v220
        v_rcp_f32 v220, v220
        v_mul_f32 v73, v73, v220
        v_mul_f32 v220, v74, v74
        v_mul_f32 v220, v220, v74
        v_fma_f32 v220, 0x3d372713, v220, v74
        v_mul_f32 v220, 0xc0135761, v220
        v_exp_f32 v220, v220
        v_add_f32 v220, 1.0, v220
        v_rcp_f32 v220, v220
        v_mul_f32 v74, v74, v220
        v_mul_f32 v220, v75, v75
        v_mul_f32 v220, v220, v75
        v_fma_f32 v220, 0x3d372713, v220, v75
        v_mul_f32 v220, 0xc0135761, v220
        v_exp_f32 v220, v220
        v_add_f32 v220, 1.0, v220
        v_rcp_f32 v220, v220
        v_mul_f32 v75, v75, v220
        v_mul_f32 v220, v76, v76
        v_mul_f32 v220, v220, v76
        v_fma_f32 v220, 0x3d372713, v220, v76
        v_mul_f32 v220, 0xc0135761, v220
        v_exp_f32 v220, v220
        v_add_f32 v220, 1.0, v220
        v_rcp_f32 v220, v220
        v_mul_f32 v76, v76, v220
        v_mul_f32 v220, v77, v77
        v_mul_f32 v220, v220, v77
        v_fma_f32 v220, 0x3d372713, v220, v77
        v_mul_f32 v220, 0xc0135761, v220
        v_exp_f32 v220, v220
        v_add_f32 v220, 1.0, v220
        v_rcp_f32 v220, v220
        v_mul_f32 v77, v77, v220
        v_mul_f32 v220, v78, v78
        v_mul_f32 v220, v220, v78
        v_fma_f32 v220, 0x3d372713, v220, v78
        v_mul_f32 v220, 0xc0135761, v220
        v_exp_f32 v220, v220
        v_add_f32 v220, 1.0, v220
        v_rcp_f32 v220, v220
        v_mul_f32 v78, v78, v220
        v_mul_f32 v220, v79, v79
        v_mul_f32 v220, v220, v79
        v_fma_f32 v220, 0x3d372713, v220, v79
        v_mul_f32 v220, 0xc0135761, v220
        v_exp_f32 v220, v220
        v_add_f32 v220, 1.0, v220
        v_rcp_f32 v220, v220
        v_mul_f32 v79, v79, v220
.Lno_gelu_2_0:
        s_bitcmp1_b32 s22, 2
        s_cbranch_scc1 .Ltransposed_2_0
        // the row-major offset (m ldc + n)
        v_mul_lo_u32 v210, v209, s21
        v_add_u32 v210, v210, v208
        s_bitcmp1_b32 s22, 1
        s_cbranch_scc1 .Lhalf_2_0
        v_lshlrev_b32 v210, 2, v210
        s_cmp_eq_u64 s[12:13], 0
        s_cbranch_scc1 .Lno_residual_2_0
        global_load_dwordx4 v[212:215], v210, s[12:13]
        global_load_dwordx4 v[216:219], v210, s[12:13] offset:16
        s_wait_loadcnt 0x0
        v_add_f32 v72, v212, v72
        v_add_f32 v73, v213, v73
        v_add_f32 v74, v214, v74
        v_add_f32 v75, v215, v75
        v_add_f32 v76, v216, v76
        v_add_f32 v77, v217, v77
        v_add_f32 v78, v218, v78
        v_add_f32 v79, v219, v79
.Lno_residual_2_0:
        global_store_dwordx4 v210, v[72:75], s[8:9]
        global_store_dwordx4 v210, v[76:79], s[8:9] offset:16
        s_branch .Lstored_2_0
.Lhalf_2_0:
        v_lshlrev_b32 v210, 1, v210
        v_cvt_f16_f32 v72, v72
        v_cvt_f16_f32 v73, v73
        v_cvt_f16_f32 v74, v74
        v_cvt_f16_f32 v75, v75
        v_cvt_f16_f32 v76, v76
        v_cvt_f16_f32 v77, v77
        v_cvt_f16_f32 v78, v78
        v_cvt_f16_f32 v79, v79
        v_pack_b32_f16 v212, v72, v73
        v_pack_b32_f16 v213, v74, v75
        v_pack_b32_f16 v214, v76, v77
        v_pack_b32_f16 v215, v78, v79
        global_store_dwordx4 v210, v[212:215], s[8:9]
        s_branch .Lstored_2_0
.Ltransposed_2_0:
        // C[n][m] at n ldc + m, the eight n a lane holds one ldc apart
        v_mul_lo_u32 v210, v208, s21
        v_add_u32 v210, v210, v209
        v_lshlrev_b32 v210, 1, v210
        v_cvt_f16_f32 v72, v72
        global_store_short v210, v72, s[8:9]
        v_add_u32 v210, s38, v210
        v_cvt_f16_f32 v73, v73
        global_store_short v210, v73, s[8:9]
        v_add_u32 v210, s38, v210
        v_cvt_f16_f32 v74, v74
        global_store_short v210, v74, s[8:9]
        v_add_u32 v210, s38, v210
        v_cvt_f16_f32 v75, v75
        global_store_short v210, v75, s[8:9]
        v_add_u32 v210, s38, v210
        v_cvt_f16_f32 v76, v76
        global_store_short v210, v76, s[8:9]
        v_add_u32 v210, s38, v210
        v_cvt_f16_f32 v77, v77
        global_store_short v210, v77, s[8:9]
        v_add_u32 v210, s38, v210
        v_cvt_f16_f32 v78, v78
        global_store_short v210, v78, s[8:9]
        v_add_u32 v210, s38, v210
        v_cvt_f16_f32 v79, v79
        global_store_short v210, v79, s[8:9]
        v_add_u32 v210, s38, v210
.Lstored_2_0:
.Lskip_2_0:
        s_mov_b32 exec_lo, s41
        // tile 2 1: n = first n + 16i + 8 half, m = first m + 16j + row
        v_lshlrev_b32 v208, 3, v2
        v_add_u32 v208, s32, v208
        v_add_u32 v208, 32, v208
        v_add_u32 v209, s33, v1
        v_add_u32 v209, 16, v209
        v_cmp_gt_u32 vcc_lo, s16, v208
        v_cmp_gt_u32 s40, s17, v209
        s_and_b32 vcc_lo, vcc_lo, s40
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s41, vcc_lo
        s_cbranch_execz .Lskip_2_1
        s_cmp_eq_u64 s[10:11], 0
        s_cbranch_scc1 .Lno_bias_2_1
        v_lshlrev_b32 v210, 2, v208
        global_load_dwordx4 v[212:215], v210, s[10:11]
        global_load_dwordx4 v[216:219], v210, s[10:11] offset:16
        s_wait_loadcnt 0x0
        v_add_f32 v80, v80, v212
        v_add_f32 v81, v81, v213
        v_add_f32 v82, v82, v214
        v_add_f32 v83, v83, v215
        v_add_f32 v84, v84, v216
        v_add_f32 v85, v85, v217
        v_add_f32 v86, v86, v218
        v_add_f32 v87, v87, v219
.Lno_bias_2_1:
        s_bitcmp1_b32 s22, 0
        s_cbranch_scc0 .Lno_gelu_2_1
        s_bitcmp1_b32 s22, 3
        s_cbranch_scc1 .Lgelu_tanh_2_1
        v_mul_f32_e64 v220, |v80|, 0x3f3504f3
        v_mov_b32 v221, 0x38349f61
        v_fma_f32 v221, v221, v220, 0x399100c1
        v_fma_f32 v221, v221, v220, 0x391f6662
        v_fma_f32 v221, v221, v220, 0x3c17e3ef
        v_fma_f32 v221, v221, v220, 0x3d2d3083
        v_fma_f32 v221, v221, v220, 0x3d906eba
        v_fma_f32 v221, v221, v220, 1.0
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_rcp_f32 v222, v221
        v_sub_f32 v223, 2.0, v222
        v_cmp_gt_f32 vcc_lo, 0, v80
        s_wait_alu 0xfffd
        v_cndmask_b32 v223, v223, v222, vcc_lo
        v_mul_f32 v80, v80, v223
        v_mul_f32 v80, 0.5, v80
        v_mul_f32_e64 v220, |v81|, 0x3f3504f3
        v_mov_b32 v221, 0x38349f61
        v_fma_f32 v221, v221, v220, 0x399100c1
        v_fma_f32 v221, v221, v220, 0x391f6662
        v_fma_f32 v221, v221, v220, 0x3c17e3ef
        v_fma_f32 v221, v221, v220, 0x3d2d3083
        v_fma_f32 v221, v221, v220, 0x3d906eba
        v_fma_f32 v221, v221, v220, 1.0
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_rcp_f32 v222, v221
        v_sub_f32 v223, 2.0, v222
        v_cmp_gt_f32 vcc_lo, 0, v81
        s_wait_alu 0xfffd
        v_cndmask_b32 v223, v223, v222, vcc_lo
        v_mul_f32 v81, v81, v223
        v_mul_f32 v81, 0.5, v81
        v_mul_f32_e64 v220, |v82|, 0x3f3504f3
        v_mov_b32 v221, 0x38349f61
        v_fma_f32 v221, v221, v220, 0x399100c1
        v_fma_f32 v221, v221, v220, 0x391f6662
        v_fma_f32 v221, v221, v220, 0x3c17e3ef
        v_fma_f32 v221, v221, v220, 0x3d2d3083
        v_fma_f32 v221, v221, v220, 0x3d906eba
        v_fma_f32 v221, v221, v220, 1.0
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_rcp_f32 v222, v221
        v_sub_f32 v223, 2.0, v222
        v_cmp_gt_f32 vcc_lo, 0, v82
        s_wait_alu 0xfffd
        v_cndmask_b32 v223, v223, v222, vcc_lo
        v_mul_f32 v82, v82, v223
        v_mul_f32 v82, 0.5, v82
        v_mul_f32_e64 v220, |v83|, 0x3f3504f3
        v_mov_b32 v221, 0x38349f61
        v_fma_f32 v221, v221, v220, 0x399100c1
        v_fma_f32 v221, v221, v220, 0x391f6662
        v_fma_f32 v221, v221, v220, 0x3c17e3ef
        v_fma_f32 v221, v221, v220, 0x3d2d3083
        v_fma_f32 v221, v221, v220, 0x3d906eba
        v_fma_f32 v221, v221, v220, 1.0
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_rcp_f32 v222, v221
        v_sub_f32 v223, 2.0, v222
        v_cmp_gt_f32 vcc_lo, 0, v83
        s_wait_alu 0xfffd
        v_cndmask_b32 v223, v223, v222, vcc_lo
        v_mul_f32 v83, v83, v223
        v_mul_f32 v83, 0.5, v83
        v_mul_f32_e64 v220, |v84|, 0x3f3504f3
        v_mov_b32 v221, 0x38349f61
        v_fma_f32 v221, v221, v220, 0x399100c1
        v_fma_f32 v221, v221, v220, 0x391f6662
        v_fma_f32 v221, v221, v220, 0x3c17e3ef
        v_fma_f32 v221, v221, v220, 0x3d2d3083
        v_fma_f32 v221, v221, v220, 0x3d906eba
        v_fma_f32 v221, v221, v220, 1.0
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_rcp_f32 v222, v221
        v_sub_f32 v223, 2.0, v222
        v_cmp_gt_f32 vcc_lo, 0, v84
        s_wait_alu 0xfffd
        v_cndmask_b32 v223, v223, v222, vcc_lo
        v_mul_f32 v84, v84, v223
        v_mul_f32 v84, 0.5, v84
        v_mul_f32_e64 v220, |v85|, 0x3f3504f3
        v_mov_b32 v221, 0x38349f61
        v_fma_f32 v221, v221, v220, 0x399100c1
        v_fma_f32 v221, v221, v220, 0x391f6662
        v_fma_f32 v221, v221, v220, 0x3c17e3ef
        v_fma_f32 v221, v221, v220, 0x3d2d3083
        v_fma_f32 v221, v221, v220, 0x3d906eba
        v_fma_f32 v221, v221, v220, 1.0
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_rcp_f32 v222, v221
        v_sub_f32 v223, 2.0, v222
        v_cmp_gt_f32 vcc_lo, 0, v85
        s_wait_alu 0xfffd
        v_cndmask_b32 v223, v223, v222, vcc_lo
        v_mul_f32 v85, v85, v223
        v_mul_f32 v85, 0.5, v85
        v_mul_f32_e64 v220, |v86|, 0x3f3504f3
        v_mov_b32 v221, 0x38349f61
        v_fma_f32 v221, v221, v220, 0x399100c1
        v_fma_f32 v221, v221, v220, 0x391f6662
        v_fma_f32 v221, v221, v220, 0x3c17e3ef
        v_fma_f32 v221, v221, v220, 0x3d2d3083
        v_fma_f32 v221, v221, v220, 0x3d906eba
        v_fma_f32 v221, v221, v220, 1.0
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_rcp_f32 v222, v221
        v_sub_f32 v223, 2.0, v222
        v_cmp_gt_f32 vcc_lo, 0, v86
        s_wait_alu 0xfffd
        v_cndmask_b32 v223, v223, v222, vcc_lo
        v_mul_f32 v86, v86, v223
        v_mul_f32 v86, 0.5, v86
        v_mul_f32_e64 v220, |v87|, 0x3f3504f3
        v_mov_b32 v221, 0x38349f61
        v_fma_f32 v221, v221, v220, 0x399100c1
        v_fma_f32 v221, v221, v220, 0x391f6662
        v_fma_f32 v221, v221, v220, 0x3c17e3ef
        v_fma_f32 v221, v221, v220, 0x3d2d3083
        v_fma_f32 v221, v221, v220, 0x3d906eba
        v_fma_f32 v221, v221, v220, 1.0
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_rcp_f32 v222, v221
        v_sub_f32 v223, 2.0, v222
        v_cmp_gt_f32 vcc_lo, 0, v87
        s_wait_alu 0xfffd
        v_cndmask_b32 v223, v223, v222, vcc_lo
        v_mul_f32 v87, v87, v223
        v_mul_f32 v87, 0.5, v87
        s_branch .Lno_gelu_2_1
.Lgelu_tanh_2_1:
        v_mul_f32 v220, v80, v80
        v_mul_f32 v220, v220, v80
        v_fma_f32 v220, 0x3d372713, v220, v80
        v_mul_f32 v220, 0xc0135761, v220
        v_exp_f32 v220, v220
        v_add_f32 v220, 1.0, v220
        v_rcp_f32 v220, v220
        v_mul_f32 v80, v80, v220
        v_mul_f32 v220, v81, v81
        v_mul_f32 v220, v220, v81
        v_fma_f32 v220, 0x3d372713, v220, v81
        v_mul_f32 v220, 0xc0135761, v220
        v_exp_f32 v220, v220
        v_add_f32 v220, 1.0, v220
        v_rcp_f32 v220, v220
        v_mul_f32 v81, v81, v220
        v_mul_f32 v220, v82, v82
        v_mul_f32 v220, v220, v82
        v_fma_f32 v220, 0x3d372713, v220, v82
        v_mul_f32 v220, 0xc0135761, v220
        v_exp_f32 v220, v220
        v_add_f32 v220, 1.0, v220
        v_rcp_f32 v220, v220
        v_mul_f32 v82, v82, v220
        v_mul_f32 v220, v83, v83
        v_mul_f32 v220, v220, v83
        v_fma_f32 v220, 0x3d372713, v220, v83
        v_mul_f32 v220, 0xc0135761, v220
        v_exp_f32 v220, v220
        v_add_f32 v220, 1.0, v220
        v_rcp_f32 v220, v220
        v_mul_f32 v83, v83, v220
        v_mul_f32 v220, v84, v84
        v_mul_f32 v220, v220, v84
        v_fma_f32 v220, 0x3d372713, v220, v84
        v_mul_f32 v220, 0xc0135761, v220
        v_exp_f32 v220, v220
        v_add_f32 v220, 1.0, v220
        v_rcp_f32 v220, v220
        v_mul_f32 v84, v84, v220
        v_mul_f32 v220, v85, v85
        v_mul_f32 v220, v220, v85
        v_fma_f32 v220, 0x3d372713, v220, v85
        v_mul_f32 v220, 0xc0135761, v220
        v_exp_f32 v220, v220
        v_add_f32 v220, 1.0, v220
        v_rcp_f32 v220, v220
        v_mul_f32 v85, v85, v220
        v_mul_f32 v220, v86, v86
        v_mul_f32 v220, v220, v86
        v_fma_f32 v220, 0x3d372713, v220, v86
        v_mul_f32 v220, 0xc0135761, v220
        v_exp_f32 v220, v220
        v_add_f32 v220, 1.0, v220
        v_rcp_f32 v220, v220
        v_mul_f32 v86, v86, v220
        v_mul_f32 v220, v87, v87
        v_mul_f32 v220, v220, v87
        v_fma_f32 v220, 0x3d372713, v220, v87
        v_mul_f32 v220, 0xc0135761, v220
        v_exp_f32 v220, v220
        v_add_f32 v220, 1.0, v220
        v_rcp_f32 v220, v220
        v_mul_f32 v87, v87, v220
.Lno_gelu_2_1:
        s_bitcmp1_b32 s22, 2
        s_cbranch_scc1 .Ltransposed_2_1
        // the row-major offset (m ldc + n)
        v_mul_lo_u32 v210, v209, s21
        v_add_u32 v210, v210, v208
        s_bitcmp1_b32 s22, 1
        s_cbranch_scc1 .Lhalf_2_1
        v_lshlrev_b32 v210, 2, v210
        s_cmp_eq_u64 s[12:13], 0
        s_cbranch_scc1 .Lno_residual_2_1
        global_load_dwordx4 v[212:215], v210, s[12:13]
        global_load_dwordx4 v[216:219], v210, s[12:13] offset:16
        s_wait_loadcnt 0x0
        v_add_f32 v80, v212, v80
        v_add_f32 v81, v213, v81
        v_add_f32 v82, v214, v82
        v_add_f32 v83, v215, v83
        v_add_f32 v84, v216, v84
        v_add_f32 v85, v217, v85
        v_add_f32 v86, v218, v86
        v_add_f32 v87, v219, v87
.Lno_residual_2_1:
        global_store_dwordx4 v210, v[80:83], s[8:9]
        global_store_dwordx4 v210, v[84:87], s[8:9] offset:16
        s_branch .Lstored_2_1
.Lhalf_2_1:
        v_lshlrev_b32 v210, 1, v210
        v_cvt_f16_f32 v80, v80
        v_cvt_f16_f32 v81, v81
        v_cvt_f16_f32 v82, v82
        v_cvt_f16_f32 v83, v83
        v_cvt_f16_f32 v84, v84
        v_cvt_f16_f32 v85, v85
        v_cvt_f16_f32 v86, v86
        v_cvt_f16_f32 v87, v87
        v_pack_b32_f16 v212, v80, v81
        v_pack_b32_f16 v213, v82, v83
        v_pack_b32_f16 v214, v84, v85
        v_pack_b32_f16 v215, v86, v87
        global_store_dwordx4 v210, v[212:215], s[8:9]
        s_branch .Lstored_2_1
.Ltransposed_2_1:
        // C[n][m] at n ldc + m, the eight n a lane holds one ldc apart
        v_mul_lo_u32 v210, v208, s21
        v_add_u32 v210, v210, v209
        v_lshlrev_b32 v210, 1, v210
        v_cvt_f16_f32 v80, v80
        global_store_short v210, v80, s[8:9]
        v_add_u32 v210, s38, v210
        v_cvt_f16_f32 v81, v81
        global_store_short v210, v81, s[8:9]
        v_add_u32 v210, s38, v210
        v_cvt_f16_f32 v82, v82
        global_store_short v210, v82, s[8:9]
        v_add_u32 v210, s38, v210
        v_cvt_f16_f32 v83, v83
        global_store_short v210, v83, s[8:9]
        v_add_u32 v210, s38, v210
        v_cvt_f16_f32 v84, v84
        global_store_short v210, v84, s[8:9]
        v_add_u32 v210, s38, v210
        v_cvt_f16_f32 v85, v85
        global_store_short v210, v85, s[8:9]
        v_add_u32 v210, s38, v210
        v_cvt_f16_f32 v86, v86
        global_store_short v210, v86, s[8:9]
        v_add_u32 v210, s38, v210
        v_cvt_f16_f32 v87, v87
        global_store_short v210, v87, s[8:9]
        v_add_u32 v210, s38, v210
.Lstored_2_1:
.Lskip_2_1:
        s_mov_b32 exec_lo, s41
        // tile 2 2: n = first n + 16i + 8 half, m = first m + 16j + row
        v_lshlrev_b32 v208, 3, v2
        v_add_u32 v208, s32, v208
        v_add_u32 v208, 32, v208
        v_add_u32 v209, s33, v1
        v_add_u32 v209, 32, v209
        v_cmp_gt_u32 vcc_lo, s16, v208
        v_cmp_gt_u32 s40, s17, v209
        s_and_b32 vcc_lo, vcc_lo, s40
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s41, vcc_lo
        s_cbranch_execz .Lskip_2_2
        s_cmp_eq_u64 s[10:11], 0
        s_cbranch_scc1 .Lno_bias_2_2
        v_lshlrev_b32 v210, 2, v208
        global_load_dwordx4 v[212:215], v210, s[10:11]
        global_load_dwordx4 v[216:219], v210, s[10:11] offset:16
        s_wait_loadcnt 0x0
        v_add_f32 v88, v88, v212
        v_add_f32 v89, v89, v213
        v_add_f32 v90, v90, v214
        v_add_f32 v91, v91, v215
        v_add_f32 v92, v92, v216
        v_add_f32 v93, v93, v217
        v_add_f32 v94, v94, v218
        v_add_f32 v95, v95, v219
.Lno_bias_2_2:
        s_bitcmp1_b32 s22, 0
        s_cbranch_scc0 .Lno_gelu_2_2
        s_bitcmp1_b32 s22, 3
        s_cbranch_scc1 .Lgelu_tanh_2_2
        v_mul_f32_e64 v220, |v88|, 0x3f3504f3
        v_mov_b32 v221, 0x38349f61
        v_fma_f32 v221, v221, v220, 0x399100c1
        v_fma_f32 v221, v221, v220, 0x391f6662
        v_fma_f32 v221, v221, v220, 0x3c17e3ef
        v_fma_f32 v221, v221, v220, 0x3d2d3083
        v_fma_f32 v221, v221, v220, 0x3d906eba
        v_fma_f32 v221, v221, v220, 1.0
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_rcp_f32 v222, v221
        v_sub_f32 v223, 2.0, v222
        v_cmp_gt_f32 vcc_lo, 0, v88
        s_wait_alu 0xfffd
        v_cndmask_b32 v223, v223, v222, vcc_lo
        v_mul_f32 v88, v88, v223
        v_mul_f32 v88, 0.5, v88
        v_mul_f32_e64 v220, |v89|, 0x3f3504f3
        v_mov_b32 v221, 0x38349f61
        v_fma_f32 v221, v221, v220, 0x399100c1
        v_fma_f32 v221, v221, v220, 0x391f6662
        v_fma_f32 v221, v221, v220, 0x3c17e3ef
        v_fma_f32 v221, v221, v220, 0x3d2d3083
        v_fma_f32 v221, v221, v220, 0x3d906eba
        v_fma_f32 v221, v221, v220, 1.0
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_rcp_f32 v222, v221
        v_sub_f32 v223, 2.0, v222
        v_cmp_gt_f32 vcc_lo, 0, v89
        s_wait_alu 0xfffd
        v_cndmask_b32 v223, v223, v222, vcc_lo
        v_mul_f32 v89, v89, v223
        v_mul_f32 v89, 0.5, v89
        v_mul_f32_e64 v220, |v90|, 0x3f3504f3
        v_mov_b32 v221, 0x38349f61
        v_fma_f32 v221, v221, v220, 0x399100c1
        v_fma_f32 v221, v221, v220, 0x391f6662
        v_fma_f32 v221, v221, v220, 0x3c17e3ef
        v_fma_f32 v221, v221, v220, 0x3d2d3083
        v_fma_f32 v221, v221, v220, 0x3d906eba
        v_fma_f32 v221, v221, v220, 1.0
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_rcp_f32 v222, v221
        v_sub_f32 v223, 2.0, v222
        v_cmp_gt_f32 vcc_lo, 0, v90
        s_wait_alu 0xfffd
        v_cndmask_b32 v223, v223, v222, vcc_lo
        v_mul_f32 v90, v90, v223
        v_mul_f32 v90, 0.5, v90
        v_mul_f32_e64 v220, |v91|, 0x3f3504f3
        v_mov_b32 v221, 0x38349f61
        v_fma_f32 v221, v221, v220, 0x399100c1
        v_fma_f32 v221, v221, v220, 0x391f6662
        v_fma_f32 v221, v221, v220, 0x3c17e3ef
        v_fma_f32 v221, v221, v220, 0x3d2d3083
        v_fma_f32 v221, v221, v220, 0x3d906eba
        v_fma_f32 v221, v221, v220, 1.0
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_rcp_f32 v222, v221
        v_sub_f32 v223, 2.0, v222
        v_cmp_gt_f32 vcc_lo, 0, v91
        s_wait_alu 0xfffd
        v_cndmask_b32 v223, v223, v222, vcc_lo
        v_mul_f32 v91, v91, v223
        v_mul_f32 v91, 0.5, v91
        v_mul_f32_e64 v220, |v92|, 0x3f3504f3
        v_mov_b32 v221, 0x38349f61
        v_fma_f32 v221, v221, v220, 0x399100c1
        v_fma_f32 v221, v221, v220, 0x391f6662
        v_fma_f32 v221, v221, v220, 0x3c17e3ef
        v_fma_f32 v221, v221, v220, 0x3d2d3083
        v_fma_f32 v221, v221, v220, 0x3d906eba
        v_fma_f32 v221, v221, v220, 1.0
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_rcp_f32 v222, v221
        v_sub_f32 v223, 2.0, v222
        v_cmp_gt_f32 vcc_lo, 0, v92
        s_wait_alu 0xfffd
        v_cndmask_b32 v223, v223, v222, vcc_lo
        v_mul_f32 v92, v92, v223
        v_mul_f32 v92, 0.5, v92
        v_mul_f32_e64 v220, |v93|, 0x3f3504f3
        v_mov_b32 v221, 0x38349f61
        v_fma_f32 v221, v221, v220, 0x399100c1
        v_fma_f32 v221, v221, v220, 0x391f6662
        v_fma_f32 v221, v221, v220, 0x3c17e3ef
        v_fma_f32 v221, v221, v220, 0x3d2d3083
        v_fma_f32 v221, v221, v220, 0x3d906eba
        v_fma_f32 v221, v221, v220, 1.0
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_rcp_f32 v222, v221
        v_sub_f32 v223, 2.0, v222
        v_cmp_gt_f32 vcc_lo, 0, v93
        s_wait_alu 0xfffd
        v_cndmask_b32 v223, v223, v222, vcc_lo
        v_mul_f32 v93, v93, v223
        v_mul_f32 v93, 0.5, v93
        v_mul_f32_e64 v220, |v94|, 0x3f3504f3
        v_mov_b32 v221, 0x38349f61
        v_fma_f32 v221, v221, v220, 0x399100c1
        v_fma_f32 v221, v221, v220, 0x391f6662
        v_fma_f32 v221, v221, v220, 0x3c17e3ef
        v_fma_f32 v221, v221, v220, 0x3d2d3083
        v_fma_f32 v221, v221, v220, 0x3d906eba
        v_fma_f32 v221, v221, v220, 1.0
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_rcp_f32 v222, v221
        v_sub_f32 v223, 2.0, v222
        v_cmp_gt_f32 vcc_lo, 0, v94
        s_wait_alu 0xfffd
        v_cndmask_b32 v223, v223, v222, vcc_lo
        v_mul_f32 v94, v94, v223
        v_mul_f32 v94, 0.5, v94
        v_mul_f32_e64 v220, |v95|, 0x3f3504f3
        v_mov_b32 v221, 0x38349f61
        v_fma_f32 v221, v221, v220, 0x399100c1
        v_fma_f32 v221, v221, v220, 0x391f6662
        v_fma_f32 v221, v221, v220, 0x3c17e3ef
        v_fma_f32 v221, v221, v220, 0x3d2d3083
        v_fma_f32 v221, v221, v220, 0x3d906eba
        v_fma_f32 v221, v221, v220, 1.0
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_rcp_f32 v222, v221
        v_sub_f32 v223, 2.0, v222
        v_cmp_gt_f32 vcc_lo, 0, v95
        s_wait_alu 0xfffd
        v_cndmask_b32 v223, v223, v222, vcc_lo
        v_mul_f32 v95, v95, v223
        v_mul_f32 v95, 0.5, v95
        s_branch .Lno_gelu_2_2
.Lgelu_tanh_2_2:
        v_mul_f32 v220, v88, v88
        v_mul_f32 v220, v220, v88
        v_fma_f32 v220, 0x3d372713, v220, v88
        v_mul_f32 v220, 0xc0135761, v220
        v_exp_f32 v220, v220
        v_add_f32 v220, 1.0, v220
        v_rcp_f32 v220, v220
        v_mul_f32 v88, v88, v220
        v_mul_f32 v220, v89, v89
        v_mul_f32 v220, v220, v89
        v_fma_f32 v220, 0x3d372713, v220, v89
        v_mul_f32 v220, 0xc0135761, v220
        v_exp_f32 v220, v220
        v_add_f32 v220, 1.0, v220
        v_rcp_f32 v220, v220
        v_mul_f32 v89, v89, v220
        v_mul_f32 v220, v90, v90
        v_mul_f32 v220, v220, v90
        v_fma_f32 v220, 0x3d372713, v220, v90
        v_mul_f32 v220, 0xc0135761, v220
        v_exp_f32 v220, v220
        v_add_f32 v220, 1.0, v220
        v_rcp_f32 v220, v220
        v_mul_f32 v90, v90, v220
        v_mul_f32 v220, v91, v91
        v_mul_f32 v220, v220, v91
        v_fma_f32 v220, 0x3d372713, v220, v91
        v_mul_f32 v220, 0xc0135761, v220
        v_exp_f32 v220, v220
        v_add_f32 v220, 1.0, v220
        v_rcp_f32 v220, v220
        v_mul_f32 v91, v91, v220
        v_mul_f32 v220, v92, v92
        v_mul_f32 v220, v220, v92
        v_fma_f32 v220, 0x3d372713, v220, v92
        v_mul_f32 v220, 0xc0135761, v220
        v_exp_f32 v220, v220
        v_add_f32 v220, 1.0, v220
        v_rcp_f32 v220, v220
        v_mul_f32 v92, v92, v220
        v_mul_f32 v220, v93, v93
        v_mul_f32 v220, v220, v93
        v_fma_f32 v220, 0x3d372713, v220, v93
        v_mul_f32 v220, 0xc0135761, v220
        v_exp_f32 v220, v220
        v_add_f32 v220, 1.0, v220
        v_rcp_f32 v220, v220
        v_mul_f32 v93, v93, v220
        v_mul_f32 v220, v94, v94
        v_mul_f32 v220, v220, v94
        v_fma_f32 v220, 0x3d372713, v220, v94
        v_mul_f32 v220, 0xc0135761, v220
        v_exp_f32 v220, v220
        v_add_f32 v220, 1.0, v220
        v_rcp_f32 v220, v220
        v_mul_f32 v94, v94, v220
        v_mul_f32 v220, v95, v95
        v_mul_f32 v220, v220, v95
        v_fma_f32 v220, 0x3d372713, v220, v95
        v_mul_f32 v220, 0xc0135761, v220
        v_exp_f32 v220, v220
        v_add_f32 v220, 1.0, v220
        v_rcp_f32 v220, v220
        v_mul_f32 v95, v95, v220
.Lno_gelu_2_2:
        s_bitcmp1_b32 s22, 2
        s_cbranch_scc1 .Ltransposed_2_2
        // the row-major offset (m ldc + n)
        v_mul_lo_u32 v210, v209, s21
        v_add_u32 v210, v210, v208
        s_bitcmp1_b32 s22, 1
        s_cbranch_scc1 .Lhalf_2_2
        v_lshlrev_b32 v210, 2, v210
        s_cmp_eq_u64 s[12:13], 0
        s_cbranch_scc1 .Lno_residual_2_2
        global_load_dwordx4 v[212:215], v210, s[12:13]
        global_load_dwordx4 v[216:219], v210, s[12:13] offset:16
        s_wait_loadcnt 0x0
        v_add_f32 v88, v212, v88
        v_add_f32 v89, v213, v89
        v_add_f32 v90, v214, v90
        v_add_f32 v91, v215, v91
        v_add_f32 v92, v216, v92
        v_add_f32 v93, v217, v93
        v_add_f32 v94, v218, v94
        v_add_f32 v95, v219, v95
.Lno_residual_2_2:
        global_store_dwordx4 v210, v[88:91], s[8:9]
        global_store_dwordx4 v210, v[92:95], s[8:9] offset:16
        s_branch .Lstored_2_2
.Lhalf_2_2:
        v_lshlrev_b32 v210, 1, v210
        v_cvt_f16_f32 v88, v88
        v_cvt_f16_f32 v89, v89
        v_cvt_f16_f32 v90, v90
        v_cvt_f16_f32 v91, v91
        v_cvt_f16_f32 v92, v92
        v_cvt_f16_f32 v93, v93
        v_cvt_f16_f32 v94, v94
        v_cvt_f16_f32 v95, v95
        v_pack_b32_f16 v212, v88, v89
        v_pack_b32_f16 v213, v90, v91
        v_pack_b32_f16 v214, v92, v93
        v_pack_b32_f16 v215, v94, v95
        global_store_dwordx4 v210, v[212:215], s[8:9]
        s_branch .Lstored_2_2
.Ltransposed_2_2:
        // C[n][m] at n ldc + m, the eight n a lane holds one ldc apart
        v_mul_lo_u32 v210, v208, s21
        v_add_u32 v210, v210, v209
        v_lshlrev_b32 v210, 1, v210
        v_cvt_f16_f32 v88, v88
        global_store_short v210, v88, s[8:9]
        v_add_u32 v210, s38, v210
        v_cvt_f16_f32 v89, v89
        global_store_short v210, v89, s[8:9]
        v_add_u32 v210, s38, v210
        v_cvt_f16_f32 v90, v90
        global_store_short v210, v90, s[8:9]
        v_add_u32 v210, s38, v210
        v_cvt_f16_f32 v91, v91
        global_store_short v210, v91, s[8:9]
        v_add_u32 v210, s38, v210
        v_cvt_f16_f32 v92, v92
        global_store_short v210, v92, s[8:9]
        v_add_u32 v210, s38, v210
        v_cvt_f16_f32 v93, v93
        global_store_short v210, v93, s[8:9]
        v_add_u32 v210, s38, v210
        v_cvt_f16_f32 v94, v94
        global_store_short v210, v94, s[8:9]
        v_add_u32 v210, s38, v210
        v_cvt_f16_f32 v95, v95
        global_store_short v210, v95, s[8:9]
        v_add_u32 v210, s38, v210
.Lstored_2_2:
.Lskip_2_2:
        s_mov_b32 exec_lo, s41
        // tile 2 3: n = first n + 16i + 8 half, m = first m + 16j + row
        v_lshlrev_b32 v208, 3, v2
        v_add_u32 v208, s32, v208
        v_add_u32 v208, 32, v208
        v_add_u32 v209, s33, v1
        v_add_u32 v209, 48, v209
        v_cmp_gt_u32 vcc_lo, s16, v208
        v_cmp_gt_u32 s40, s17, v209
        s_and_b32 vcc_lo, vcc_lo, s40
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s41, vcc_lo
        s_cbranch_execz .Lskip_2_3
        s_cmp_eq_u64 s[10:11], 0
        s_cbranch_scc1 .Lno_bias_2_3
        v_lshlrev_b32 v210, 2, v208
        global_load_dwordx4 v[212:215], v210, s[10:11]
        global_load_dwordx4 v[216:219], v210, s[10:11] offset:16
        s_wait_loadcnt 0x0
        v_add_f32 v96, v96, v212
        v_add_f32 v97, v97, v213
        v_add_f32 v98, v98, v214
        v_add_f32 v99, v99, v215
        v_add_f32 v100, v100, v216
        v_add_f32 v101, v101, v217
        v_add_f32 v102, v102, v218
        v_add_f32 v103, v103, v219
.Lno_bias_2_3:
        s_bitcmp1_b32 s22, 0
        s_cbranch_scc0 .Lno_gelu_2_3
        s_bitcmp1_b32 s22, 3
        s_cbranch_scc1 .Lgelu_tanh_2_3
        v_mul_f32_e64 v220, |v96|, 0x3f3504f3
        v_mov_b32 v221, 0x38349f61
        v_fma_f32 v221, v221, v220, 0x399100c1
        v_fma_f32 v221, v221, v220, 0x391f6662
        v_fma_f32 v221, v221, v220, 0x3c17e3ef
        v_fma_f32 v221, v221, v220, 0x3d2d3083
        v_fma_f32 v221, v221, v220, 0x3d906eba
        v_fma_f32 v221, v221, v220, 1.0
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_rcp_f32 v222, v221
        v_sub_f32 v223, 2.0, v222
        v_cmp_gt_f32 vcc_lo, 0, v96
        s_wait_alu 0xfffd
        v_cndmask_b32 v223, v223, v222, vcc_lo
        v_mul_f32 v96, v96, v223
        v_mul_f32 v96, 0.5, v96
        v_mul_f32_e64 v220, |v97|, 0x3f3504f3
        v_mov_b32 v221, 0x38349f61
        v_fma_f32 v221, v221, v220, 0x399100c1
        v_fma_f32 v221, v221, v220, 0x391f6662
        v_fma_f32 v221, v221, v220, 0x3c17e3ef
        v_fma_f32 v221, v221, v220, 0x3d2d3083
        v_fma_f32 v221, v221, v220, 0x3d906eba
        v_fma_f32 v221, v221, v220, 1.0
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_rcp_f32 v222, v221
        v_sub_f32 v223, 2.0, v222
        v_cmp_gt_f32 vcc_lo, 0, v97
        s_wait_alu 0xfffd
        v_cndmask_b32 v223, v223, v222, vcc_lo
        v_mul_f32 v97, v97, v223
        v_mul_f32 v97, 0.5, v97
        v_mul_f32_e64 v220, |v98|, 0x3f3504f3
        v_mov_b32 v221, 0x38349f61
        v_fma_f32 v221, v221, v220, 0x399100c1
        v_fma_f32 v221, v221, v220, 0x391f6662
        v_fma_f32 v221, v221, v220, 0x3c17e3ef
        v_fma_f32 v221, v221, v220, 0x3d2d3083
        v_fma_f32 v221, v221, v220, 0x3d906eba
        v_fma_f32 v221, v221, v220, 1.0
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_rcp_f32 v222, v221
        v_sub_f32 v223, 2.0, v222
        v_cmp_gt_f32 vcc_lo, 0, v98
        s_wait_alu 0xfffd
        v_cndmask_b32 v223, v223, v222, vcc_lo
        v_mul_f32 v98, v98, v223
        v_mul_f32 v98, 0.5, v98
        v_mul_f32_e64 v220, |v99|, 0x3f3504f3
        v_mov_b32 v221, 0x38349f61
        v_fma_f32 v221, v221, v220, 0x399100c1
        v_fma_f32 v221, v221, v220, 0x391f6662
        v_fma_f32 v221, v221, v220, 0x3c17e3ef
        v_fma_f32 v221, v221, v220, 0x3d2d3083
        v_fma_f32 v221, v221, v220, 0x3d906eba
        v_fma_f32 v221, v221, v220, 1.0
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_rcp_f32 v222, v221
        v_sub_f32 v223, 2.0, v222
        v_cmp_gt_f32 vcc_lo, 0, v99
        s_wait_alu 0xfffd
        v_cndmask_b32 v223, v223, v222, vcc_lo
        v_mul_f32 v99, v99, v223
        v_mul_f32 v99, 0.5, v99
        v_mul_f32_e64 v220, |v100|, 0x3f3504f3
        v_mov_b32 v221, 0x38349f61
        v_fma_f32 v221, v221, v220, 0x399100c1
        v_fma_f32 v221, v221, v220, 0x391f6662
        v_fma_f32 v221, v221, v220, 0x3c17e3ef
        v_fma_f32 v221, v221, v220, 0x3d2d3083
        v_fma_f32 v221, v221, v220, 0x3d906eba
        v_fma_f32 v221, v221, v220, 1.0
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_rcp_f32 v222, v221
        v_sub_f32 v223, 2.0, v222
        v_cmp_gt_f32 vcc_lo, 0, v100
        s_wait_alu 0xfffd
        v_cndmask_b32 v223, v223, v222, vcc_lo
        v_mul_f32 v100, v100, v223
        v_mul_f32 v100, 0.5, v100
        v_mul_f32_e64 v220, |v101|, 0x3f3504f3
        v_mov_b32 v221, 0x38349f61
        v_fma_f32 v221, v221, v220, 0x399100c1
        v_fma_f32 v221, v221, v220, 0x391f6662
        v_fma_f32 v221, v221, v220, 0x3c17e3ef
        v_fma_f32 v221, v221, v220, 0x3d2d3083
        v_fma_f32 v221, v221, v220, 0x3d906eba
        v_fma_f32 v221, v221, v220, 1.0
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_rcp_f32 v222, v221
        v_sub_f32 v223, 2.0, v222
        v_cmp_gt_f32 vcc_lo, 0, v101
        s_wait_alu 0xfffd
        v_cndmask_b32 v223, v223, v222, vcc_lo
        v_mul_f32 v101, v101, v223
        v_mul_f32 v101, 0.5, v101
        v_mul_f32_e64 v220, |v102|, 0x3f3504f3
        v_mov_b32 v221, 0x38349f61
        v_fma_f32 v221, v221, v220, 0x399100c1
        v_fma_f32 v221, v221, v220, 0x391f6662
        v_fma_f32 v221, v221, v220, 0x3c17e3ef
        v_fma_f32 v221, v221, v220, 0x3d2d3083
        v_fma_f32 v221, v221, v220, 0x3d906eba
        v_fma_f32 v221, v221, v220, 1.0
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_rcp_f32 v222, v221
        v_sub_f32 v223, 2.0, v222
        v_cmp_gt_f32 vcc_lo, 0, v102
        s_wait_alu 0xfffd
        v_cndmask_b32 v223, v223, v222, vcc_lo
        v_mul_f32 v102, v102, v223
        v_mul_f32 v102, 0.5, v102
        v_mul_f32_e64 v220, |v103|, 0x3f3504f3
        v_mov_b32 v221, 0x38349f61
        v_fma_f32 v221, v221, v220, 0x399100c1
        v_fma_f32 v221, v221, v220, 0x391f6662
        v_fma_f32 v221, v221, v220, 0x3c17e3ef
        v_fma_f32 v221, v221, v220, 0x3d2d3083
        v_fma_f32 v221, v221, v220, 0x3d906eba
        v_fma_f32 v221, v221, v220, 1.0
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_rcp_f32 v222, v221
        v_sub_f32 v223, 2.0, v222
        v_cmp_gt_f32 vcc_lo, 0, v103
        s_wait_alu 0xfffd
        v_cndmask_b32 v223, v223, v222, vcc_lo
        v_mul_f32 v103, v103, v223
        v_mul_f32 v103, 0.5, v103
        s_branch .Lno_gelu_2_3
.Lgelu_tanh_2_3:
        v_mul_f32 v220, v96, v96
        v_mul_f32 v220, v220, v96
        v_fma_f32 v220, 0x3d372713, v220, v96
        v_mul_f32 v220, 0xc0135761, v220
        v_exp_f32 v220, v220
        v_add_f32 v220, 1.0, v220
        v_rcp_f32 v220, v220
        v_mul_f32 v96, v96, v220
        v_mul_f32 v220, v97, v97
        v_mul_f32 v220, v220, v97
        v_fma_f32 v220, 0x3d372713, v220, v97
        v_mul_f32 v220, 0xc0135761, v220
        v_exp_f32 v220, v220
        v_add_f32 v220, 1.0, v220
        v_rcp_f32 v220, v220
        v_mul_f32 v97, v97, v220
        v_mul_f32 v220, v98, v98
        v_mul_f32 v220, v220, v98
        v_fma_f32 v220, 0x3d372713, v220, v98
        v_mul_f32 v220, 0xc0135761, v220
        v_exp_f32 v220, v220
        v_add_f32 v220, 1.0, v220
        v_rcp_f32 v220, v220
        v_mul_f32 v98, v98, v220
        v_mul_f32 v220, v99, v99
        v_mul_f32 v220, v220, v99
        v_fma_f32 v220, 0x3d372713, v220, v99
        v_mul_f32 v220, 0xc0135761, v220
        v_exp_f32 v220, v220
        v_add_f32 v220, 1.0, v220
        v_rcp_f32 v220, v220
        v_mul_f32 v99, v99, v220
        v_mul_f32 v220, v100, v100
        v_mul_f32 v220, v220, v100
        v_fma_f32 v220, 0x3d372713, v220, v100
        v_mul_f32 v220, 0xc0135761, v220
        v_exp_f32 v220, v220
        v_add_f32 v220, 1.0, v220
        v_rcp_f32 v220, v220
        v_mul_f32 v100, v100, v220
        v_mul_f32 v220, v101, v101
        v_mul_f32 v220, v220, v101
        v_fma_f32 v220, 0x3d372713, v220, v101
        v_mul_f32 v220, 0xc0135761, v220
        v_exp_f32 v220, v220
        v_add_f32 v220, 1.0, v220
        v_rcp_f32 v220, v220
        v_mul_f32 v101, v101, v220
        v_mul_f32 v220, v102, v102
        v_mul_f32 v220, v220, v102
        v_fma_f32 v220, 0x3d372713, v220, v102
        v_mul_f32 v220, 0xc0135761, v220
        v_exp_f32 v220, v220
        v_add_f32 v220, 1.0, v220
        v_rcp_f32 v220, v220
        v_mul_f32 v102, v102, v220
        v_mul_f32 v220, v103, v103
        v_mul_f32 v220, v220, v103
        v_fma_f32 v220, 0x3d372713, v220, v103
        v_mul_f32 v220, 0xc0135761, v220
        v_exp_f32 v220, v220
        v_add_f32 v220, 1.0, v220
        v_rcp_f32 v220, v220
        v_mul_f32 v103, v103, v220
.Lno_gelu_2_3:
        s_bitcmp1_b32 s22, 2
        s_cbranch_scc1 .Ltransposed_2_3
        // the row-major offset (m ldc + n)
        v_mul_lo_u32 v210, v209, s21
        v_add_u32 v210, v210, v208
        s_bitcmp1_b32 s22, 1
        s_cbranch_scc1 .Lhalf_2_3
        v_lshlrev_b32 v210, 2, v210
        s_cmp_eq_u64 s[12:13], 0
        s_cbranch_scc1 .Lno_residual_2_3
        global_load_dwordx4 v[212:215], v210, s[12:13]
        global_load_dwordx4 v[216:219], v210, s[12:13] offset:16
        s_wait_loadcnt 0x0
        v_add_f32 v96, v212, v96
        v_add_f32 v97, v213, v97
        v_add_f32 v98, v214, v98
        v_add_f32 v99, v215, v99
        v_add_f32 v100, v216, v100
        v_add_f32 v101, v217, v101
        v_add_f32 v102, v218, v102
        v_add_f32 v103, v219, v103
.Lno_residual_2_3:
        global_store_dwordx4 v210, v[96:99], s[8:9]
        global_store_dwordx4 v210, v[100:103], s[8:9] offset:16
        s_branch .Lstored_2_3
.Lhalf_2_3:
        v_lshlrev_b32 v210, 1, v210
        v_cvt_f16_f32 v96, v96
        v_cvt_f16_f32 v97, v97
        v_cvt_f16_f32 v98, v98
        v_cvt_f16_f32 v99, v99
        v_cvt_f16_f32 v100, v100
        v_cvt_f16_f32 v101, v101
        v_cvt_f16_f32 v102, v102
        v_cvt_f16_f32 v103, v103
        v_pack_b32_f16 v212, v96, v97
        v_pack_b32_f16 v213, v98, v99
        v_pack_b32_f16 v214, v100, v101
        v_pack_b32_f16 v215, v102, v103
        global_store_dwordx4 v210, v[212:215], s[8:9]
        s_branch .Lstored_2_3
.Ltransposed_2_3:
        // C[n][m] at n ldc + m, the eight n a lane holds one ldc apart
        v_mul_lo_u32 v210, v208, s21
        v_add_u32 v210, v210, v209
        v_lshlrev_b32 v210, 1, v210
        v_cvt_f16_f32 v96, v96
        global_store_short v210, v96, s[8:9]
        v_add_u32 v210, s38, v210
        v_cvt_f16_f32 v97, v97
        global_store_short v210, v97, s[8:9]
        v_add_u32 v210, s38, v210
        v_cvt_f16_f32 v98, v98
        global_store_short v210, v98, s[8:9]
        v_add_u32 v210, s38, v210
        v_cvt_f16_f32 v99, v99
        global_store_short v210, v99, s[8:9]
        v_add_u32 v210, s38, v210
        v_cvt_f16_f32 v100, v100
        global_store_short v210, v100, s[8:9]
        v_add_u32 v210, s38, v210
        v_cvt_f16_f32 v101, v101
        global_store_short v210, v101, s[8:9]
        v_add_u32 v210, s38, v210
        v_cvt_f16_f32 v102, v102
        global_store_short v210, v102, s[8:9]
        v_add_u32 v210, s38, v210
        v_cvt_f16_f32 v103, v103
        global_store_short v210, v103, s[8:9]
        v_add_u32 v210, s38, v210
.Lstored_2_3:
.Lskip_2_3:
        s_mov_b32 exec_lo, s41
        // tile 3 0: n = first n + 16i + 8 half, m = first m + 16j + row
        v_lshlrev_b32 v208, 3, v2
        v_add_u32 v208, s32, v208
        v_add_u32 v208, 48, v208
        v_add_u32 v209, s33, v1
        v_add_u32 v209, 0, v209
        v_cmp_gt_u32 vcc_lo, s16, v208
        v_cmp_gt_u32 s40, s17, v209
        s_and_b32 vcc_lo, vcc_lo, s40
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s41, vcc_lo
        s_cbranch_execz .Lskip_3_0
        s_cmp_eq_u64 s[10:11], 0
        s_cbranch_scc1 .Lno_bias_3_0
        v_lshlrev_b32 v210, 2, v208
        global_load_dwordx4 v[212:215], v210, s[10:11]
        global_load_dwordx4 v[216:219], v210, s[10:11] offset:16
        s_wait_loadcnt 0x0
        v_add_f32 v104, v104, v212
        v_add_f32 v105, v105, v213
        v_add_f32 v106, v106, v214
        v_add_f32 v107, v107, v215
        v_add_f32 v108, v108, v216
        v_add_f32 v109, v109, v217
        v_add_f32 v110, v110, v218
        v_add_f32 v111, v111, v219
.Lno_bias_3_0:
        s_bitcmp1_b32 s22, 0
        s_cbranch_scc0 .Lno_gelu_3_0
        s_bitcmp1_b32 s22, 3
        s_cbranch_scc1 .Lgelu_tanh_3_0
        v_mul_f32_e64 v220, |v104|, 0x3f3504f3
        v_mov_b32 v221, 0x38349f61
        v_fma_f32 v221, v221, v220, 0x399100c1
        v_fma_f32 v221, v221, v220, 0x391f6662
        v_fma_f32 v221, v221, v220, 0x3c17e3ef
        v_fma_f32 v221, v221, v220, 0x3d2d3083
        v_fma_f32 v221, v221, v220, 0x3d906eba
        v_fma_f32 v221, v221, v220, 1.0
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_rcp_f32 v222, v221
        v_sub_f32 v223, 2.0, v222
        v_cmp_gt_f32 vcc_lo, 0, v104
        s_wait_alu 0xfffd
        v_cndmask_b32 v223, v223, v222, vcc_lo
        v_mul_f32 v104, v104, v223
        v_mul_f32 v104, 0.5, v104
        v_mul_f32_e64 v220, |v105|, 0x3f3504f3
        v_mov_b32 v221, 0x38349f61
        v_fma_f32 v221, v221, v220, 0x399100c1
        v_fma_f32 v221, v221, v220, 0x391f6662
        v_fma_f32 v221, v221, v220, 0x3c17e3ef
        v_fma_f32 v221, v221, v220, 0x3d2d3083
        v_fma_f32 v221, v221, v220, 0x3d906eba
        v_fma_f32 v221, v221, v220, 1.0
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_rcp_f32 v222, v221
        v_sub_f32 v223, 2.0, v222
        v_cmp_gt_f32 vcc_lo, 0, v105
        s_wait_alu 0xfffd
        v_cndmask_b32 v223, v223, v222, vcc_lo
        v_mul_f32 v105, v105, v223
        v_mul_f32 v105, 0.5, v105
        v_mul_f32_e64 v220, |v106|, 0x3f3504f3
        v_mov_b32 v221, 0x38349f61
        v_fma_f32 v221, v221, v220, 0x399100c1
        v_fma_f32 v221, v221, v220, 0x391f6662
        v_fma_f32 v221, v221, v220, 0x3c17e3ef
        v_fma_f32 v221, v221, v220, 0x3d2d3083
        v_fma_f32 v221, v221, v220, 0x3d906eba
        v_fma_f32 v221, v221, v220, 1.0
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_rcp_f32 v222, v221
        v_sub_f32 v223, 2.0, v222
        v_cmp_gt_f32 vcc_lo, 0, v106
        s_wait_alu 0xfffd
        v_cndmask_b32 v223, v223, v222, vcc_lo
        v_mul_f32 v106, v106, v223
        v_mul_f32 v106, 0.5, v106
        v_mul_f32_e64 v220, |v107|, 0x3f3504f3
        v_mov_b32 v221, 0x38349f61
        v_fma_f32 v221, v221, v220, 0x399100c1
        v_fma_f32 v221, v221, v220, 0x391f6662
        v_fma_f32 v221, v221, v220, 0x3c17e3ef
        v_fma_f32 v221, v221, v220, 0x3d2d3083
        v_fma_f32 v221, v221, v220, 0x3d906eba
        v_fma_f32 v221, v221, v220, 1.0
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_rcp_f32 v222, v221
        v_sub_f32 v223, 2.0, v222
        v_cmp_gt_f32 vcc_lo, 0, v107
        s_wait_alu 0xfffd
        v_cndmask_b32 v223, v223, v222, vcc_lo
        v_mul_f32 v107, v107, v223
        v_mul_f32 v107, 0.5, v107
        v_mul_f32_e64 v220, |v108|, 0x3f3504f3
        v_mov_b32 v221, 0x38349f61
        v_fma_f32 v221, v221, v220, 0x399100c1
        v_fma_f32 v221, v221, v220, 0x391f6662
        v_fma_f32 v221, v221, v220, 0x3c17e3ef
        v_fma_f32 v221, v221, v220, 0x3d2d3083
        v_fma_f32 v221, v221, v220, 0x3d906eba
        v_fma_f32 v221, v221, v220, 1.0
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_rcp_f32 v222, v221
        v_sub_f32 v223, 2.0, v222
        v_cmp_gt_f32 vcc_lo, 0, v108
        s_wait_alu 0xfffd
        v_cndmask_b32 v223, v223, v222, vcc_lo
        v_mul_f32 v108, v108, v223
        v_mul_f32 v108, 0.5, v108
        v_mul_f32_e64 v220, |v109|, 0x3f3504f3
        v_mov_b32 v221, 0x38349f61
        v_fma_f32 v221, v221, v220, 0x399100c1
        v_fma_f32 v221, v221, v220, 0x391f6662
        v_fma_f32 v221, v221, v220, 0x3c17e3ef
        v_fma_f32 v221, v221, v220, 0x3d2d3083
        v_fma_f32 v221, v221, v220, 0x3d906eba
        v_fma_f32 v221, v221, v220, 1.0
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_rcp_f32 v222, v221
        v_sub_f32 v223, 2.0, v222
        v_cmp_gt_f32 vcc_lo, 0, v109
        s_wait_alu 0xfffd
        v_cndmask_b32 v223, v223, v222, vcc_lo
        v_mul_f32 v109, v109, v223
        v_mul_f32 v109, 0.5, v109
        v_mul_f32_e64 v220, |v110|, 0x3f3504f3
        v_mov_b32 v221, 0x38349f61
        v_fma_f32 v221, v221, v220, 0x399100c1
        v_fma_f32 v221, v221, v220, 0x391f6662
        v_fma_f32 v221, v221, v220, 0x3c17e3ef
        v_fma_f32 v221, v221, v220, 0x3d2d3083
        v_fma_f32 v221, v221, v220, 0x3d906eba
        v_fma_f32 v221, v221, v220, 1.0
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_rcp_f32 v222, v221
        v_sub_f32 v223, 2.0, v222
        v_cmp_gt_f32 vcc_lo, 0, v110
        s_wait_alu 0xfffd
        v_cndmask_b32 v223, v223, v222, vcc_lo
        v_mul_f32 v110, v110, v223
        v_mul_f32 v110, 0.5, v110
        v_mul_f32_e64 v220, |v111|, 0x3f3504f3
        v_mov_b32 v221, 0x38349f61
        v_fma_f32 v221, v221, v220, 0x399100c1
        v_fma_f32 v221, v221, v220, 0x391f6662
        v_fma_f32 v221, v221, v220, 0x3c17e3ef
        v_fma_f32 v221, v221, v220, 0x3d2d3083
        v_fma_f32 v221, v221, v220, 0x3d906eba
        v_fma_f32 v221, v221, v220, 1.0
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_rcp_f32 v222, v221
        v_sub_f32 v223, 2.0, v222
        v_cmp_gt_f32 vcc_lo, 0, v111
        s_wait_alu 0xfffd
        v_cndmask_b32 v223, v223, v222, vcc_lo
        v_mul_f32 v111, v111, v223
        v_mul_f32 v111, 0.5, v111
        s_branch .Lno_gelu_3_0
.Lgelu_tanh_3_0:
        v_mul_f32 v220, v104, v104
        v_mul_f32 v220, v220, v104
        v_fma_f32 v220, 0x3d372713, v220, v104
        v_mul_f32 v220, 0xc0135761, v220
        v_exp_f32 v220, v220
        v_add_f32 v220, 1.0, v220
        v_rcp_f32 v220, v220
        v_mul_f32 v104, v104, v220
        v_mul_f32 v220, v105, v105
        v_mul_f32 v220, v220, v105
        v_fma_f32 v220, 0x3d372713, v220, v105
        v_mul_f32 v220, 0xc0135761, v220
        v_exp_f32 v220, v220
        v_add_f32 v220, 1.0, v220
        v_rcp_f32 v220, v220
        v_mul_f32 v105, v105, v220
        v_mul_f32 v220, v106, v106
        v_mul_f32 v220, v220, v106
        v_fma_f32 v220, 0x3d372713, v220, v106
        v_mul_f32 v220, 0xc0135761, v220
        v_exp_f32 v220, v220
        v_add_f32 v220, 1.0, v220
        v_rcp_f32 v220, v220
        v_mul_f32 v106, v106, v220
        v_mul_f32 v220, v107, v107
        v_mul_f32 v220, v220, v107
        v_fma_f32 v220, 0x3d372713, v220, v107
        v_mul_f32 v220, 0xc0135761, v220
        v_exp_f32 v220, v220
        v_add_f32 v220, 1.0, v220
        v_rcp_f32 v220, v220
        v_mul_f32 v107, v107, v220
        v_mul_f32 v220, v108, v108
        v_mul_f32 v220, v220, v108
        v_fma_f32 v220, 0x3d372713, v220, v108
        v_mul_f32 v220, 0xc0135761, v220
        v_exp_f32 v220, v220
        v_add_f32 v220, 1.0, v220
        v_rcp_f32 v220, v220
        v_mul_f32 v108, v108, v220
        v_mul_f32 v220, v109, v109
        v_mul_f32 v220, v220, v109
        v_fma_f32 v220, 0x3d372713, v220, v109
        v_mul_f32 v220, 0xc0135761, v220
        v_exp_f32 v220, v220
        v_add_f32 v220, 1.0, v220
        v_rcp_f32 v220, v220
        v_mul_f32 v109, v109, v220
        v_mul_f32 v220, v110, v110
        v_mul_f32 v220, v220, v110
        v_fma_f32 v220, 0x3d372713, v220, v110
        v_mul_f32 v220, 0xc0135761, v220
        v_exp_f32 v220, v220
        v_add_f32 v220, 1.0, v220
        v_rcp_f32 v220, v220
        v_mul_f32 v110, v110, v220
        v_mul_f32 v220, v111, v111
        v_mul_f32 v220, v220, v111
        v_fma_f32 v220, 0x3d372713, v220, v111
        v_mul_f32 v220, 0xc0135761, v220
        v_exp_f32 v220, v220
        v_add_f32 v220, 1.0, v220
        v_rcp_f32 v220, v220
        v_mul_f32 v111, v111, v220
.Lno_gelu_3_0:
        s_bitcmp1_b32 s22, 2
        s_cbranch_scc1 .Ltransposed_3_0
        // the row-major offset (m ldc + n)
        v_mul_lo_u32 v210, v209, s21
        v_add_u32 v210, v210, v208
        s_bitcmp1_b32 s22, 1
        s_cbranch_scc1 .Lhalf_3_0
        v_lshlrev_b32 v210, 2, v210
        s_cmp_eq_u64 s[12:13], 0
        s_cbranch_scc1 .Lno_residual_3_0
        global_load_dwordx4 v[212:215], v210, s[12:13]
        global_load_dwordx4 v[216:219], v210, s[12:13] offset:16
        s_wait_loadcnt 0x0
        v_add_f32 v104, v212, v104
        v_add_f32 v105, v213, v105
        v_add_f32 v106, v214, v106
        v_add_f32 v107, v215, v107
        v_add_f32 v108, v216, v108
        v_add_f32 v109, v217, v109
        v_add_f32 v110, v218, v110
        v_add_f32 v111, v219, v111
.Lno_residual_3_0:
        global_store_dwordx4 v210, v[104:107], s[8:9]
        global_store_dwordx4 v210, v[108:111], s[8:9] offset:16
        s_branch .Lstored_3_0
.Lhalf_3_0:
        v_lshlrev_b32 v210, 1, v210
        v_cvt_f16_f32 v104, v104
        v_cvt_f16_f32 v105, v105
        v_cvt_f16_f32 v106, v106
        v_cvt_f16_f32 v107, v107
        v_cvt_f16_f32 v108, v108
        v_cvt_f16_f32 v109, v109
        v_cvt_f16_f32 v110, v110
        v_cvt_f16_f32 v111, v111
        v_pack_b32_f16 v212, v104, v105
        v_pack_b32_f16 v213, v106, v107
        v_pack_b32_f16 v214, v108, v109
        v_pack_b32_f16 v215, v110, v111
        global_store_dwordx4 v210, v[212:215], s[8:9]
        s_branch .Lstored_3_0
.Ltransposed_3_0:
        // C[n][m] at n ldc + m, the eight n a lane holds one ldc apart
        v_mul_lo_u32 v210, v208, s21
        v_add_u32 v210, v210, v209
        v_lshlrev_b32 v210, 1, v210
        v_cvt_f16_f32 v104, v104
        global_store_short v210, v104, s[8:9]
        v_add_u32 v210, s38, v210
        v_cvt_f16_f32 v105, v105
        global_store_short v210, v105, s[8:9]
        v_add_u32 v210, s38, v210
        v_cvt_f16_f32 v106, v106
        global_store_short v210, v106, s[8:9]
        v_add_u32 v210, s38, v210
        v_cvt_f16_f32 v107, v107
        global_store_short v210, v107, s[8:9]
        v_add_u32 v210, s38, v210
        v_cvt_f16_f32 v108, v108
        global_store_short v210, v108, s[8:9]
        v_add_u32 v210, s38, v210
        v_cvt_f16_f32 v109, v109
        global_store_short v210, v109, s[8:9]
        v_add_u32 v210, s38, v210
        v_cvt_f16_f32 v110, v110
        global_store_short v210, v110, s[8:9]
        v_add_u32 v210, s38, v210
        v_cvt_f16_f32 v111, v111
        global_store_short v210, v111, s[8:9]
        v_add_u32 v210, s38, v210
.Lstored_3_0:
.Lskip_3_0:
        s_mov_b32 exec_lo, s41
        // tile 3 1: n = first n + 16i + 8 half, m = first m + 16j + row
        v_lshlrev_b32 v208, 3, v2
        v_add_u32 v208, s32, v208
        v_add_u32 v208, 48, v208
        v_add_u32 v209, s33, v1
        v_add_u32 v209, 16, v209
        v_cmp_gt_u32 vcc_lo, s16, v208
        v_cmp_gt_u32 s40, s17, v209
        s_and_b32 vcc_lo, vcc_lo, s40
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s41, vcc_lo
        s_cbranch_execz .Lskip_3_1
        s_cmp_eq_u64 s[10:11], 0
        s_cbranch_scc1 .Lno_bias_3_1
        v_lshlrev_b32 v210, 2, v208
        global_load_dwordx4 v[212:215], v210, s[10:11]
        global_load_dwordx4 v[216:219], v210, s[10:11] offset:16
        s_wait_loadcnt 0x0
        v_add_f32 v112, v112, v212
        v_add_f32 v113, v113, v213
        v_add_f32 v114, v114, v214
        v_add_f32 v115, v115, v215
        v_add_f32 v116, v116, v216
        v_add_f32 v117, v117, v217
        v_add_f32 v118, v118, v218
        v_add_f32 v119, v119, v219
.Lno_bias_3_1:
        s_bitcmp1_b32 s22, 0
        s_cbranch_scc0 .Lno_gelu_3_1
        s_bitcmp1_b32 s22, 3
        s_cbranch_scc1 .Lgelu_tanh_3_1
        v_mul_f32_e64 v220, |v112|, 0x3f3504f3
        v_mov_b32 v221, 0x38349f61
        v_fma_f32 v221, v221, v220, 0x399100c1
        v_fma_f32 v221, v221, v220, 0x391f6662
        v_fma_f32 v221, v221, v220, 0x3c17e3ef
        v_fma_f32 v221, v221, v220, 0x3d2d3083
        v_fma_f32 v221, v221, v220, 0x3d906eba
        v_fma_f32 v221, v221, v220, 1.0
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_rcp_f32 v222, v221
        v_sub_f32 v223, 2.0, v222
        v_cmp_gt_f32 vcc_lo, 0, v112
        s_wait_alu 0xfffd
        v_cndmask_b32 v223, v223, v222, vcc_lo
        v_mul_f32 v112, v112, v223
        v_mul_f32 v112, 0.5, v112
        v_mul_f32_e64 v220, |v113|, 0x3f3504f3
        v_mov_b32 v221, 0x38349f61
        v_fma_f32 v221, v221, v220, 0x399100c1
        v_fma_f32 v221, v221, v220, 0x391f6662
        v_fma_f32 v221, v221, v220, 0x3c17e3ef
        v_fma_f32 v221, v221, v220, 0x3d2d3083
        v_fma_f32 v221, v221, v220, 0x3d906eba
        v_fma_f32 v221, v221, v220, 1.0
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_rcp_f32 v222, v221
        v_sub_f32 v223, 2.0, v222
        v_cmp_gt_f32 vcc_lo, 0, v113
        s_wait_alu 0xfffd
        v_cndmask_b32 v223, v223, v222, vcc_lo
        v_mul_f32 v113, v113, v223
        v_mul_f32 v113, 0.5, v113
        v_mul_f32_e64 v220, |v114|, 0x3f3504f3
        v_mov_b32 v221, 0x38349f61
        v_fma_f32 v221, v221, v220, 0x399100c1
        v_fma_f32 v221, v221, v220, 0x391f6662
        v_fma_f32 v221, v221, v220, 0x3c17e3ef
        v_fma_f32 v221, v221, v220, 0x3d2d3083
        v_fma_f32 v221, v221, v220, 0x3d906eba
        v_fma_f32 v221, v221, v220, 1.0
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_rcp_f32 v222, v221
        v_sub_f32 v223, 2.0, v222
        v_cmp_gt_f32 vcc_lo, 0, v114
        s_wait_alu 0xfffd
        v_cndmask_b32 v223, v223, v222, vcc_lo
        v_mul_f32 v114, v114, v223
        v_mul_f32 v114, 0.5, v114
        v_mul_f32_e64 v220, |v115|, 0x3f3504f3
        v_mov_b32 v221, 0x38349f61
        v_fma_f32 v221, v221, v220, 0x399100c1
        v_fma_f32 v221, v221, v220, 0x391f6662
        v_fma_f32 v221, v221, v220, 0x3c17e3ef
        v_fma_f32 v221, v221, v220, 0x3d2d3083
        v_fma_f32 v221, v221, v220, 0x3d906eba
        v_fma_f32 v221, v221, v220, 1.0
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_rcp_f32 v222, v221
        v_sub_f32 v223, 2.0, v222
        v_cmp_gt_f32 vcc_lo, 0, v115
        s_wait_alu 0xfffd
        v_cndmask_b32 v223, v223, v222, vcc_lo
        v_mul_f32 v115, v115, v223
        v_mul_f32 v115, 0.5, v115
        v_mul_f32_e64 v220, |v116|, 0x3f3504f3
        v_mov_b32 v221, 0x38349f61
        v_fma_f32 v221, v221, v220, 0x399100c1
        v_fma_f32 v221, v221, v220, 0x391f6662
        v_fma_f32 v221, v221, v220, 0x3c17e3ef
        v_fma_f32 v221, v221, v220, 0x3d2d3083
        v_fma_f32 v221, v221, v220, 0x3d906eba
        v_fma_f32 v221, v221, v220, 1.0
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_rcp_f32 v222, v221
        v_sub_f32 v223, 2.0, v222
        v_cmp_gt_f32 vcc_lo, 0, v116
        s_wait_alu 0xfffd
        v_cndmask_b32 v223, v223, v222, vcc_lo
        v_mul_f32 v116, v116, v223
        v_mul_f32 v116, 0.5, v116
        v_mul_f32_e64 v220, |v117|, 0x3f3504f3
        v_mov_b32 v221, 0x38349f61
        v_fma_f32 v221, v221, v220, 0x399100c1
        v_fma_f32 v221, v221, v220, 0x391f6662
        v_fma_f32 v221, v221, v220, 0x3c17e3ef
        v_fma_f32 v221, v221, v220, 0x3d2d3083
        v_fma_f32 v221, v221, v220, 0x3d906eba
        v_fma_f32 v221, v221, v220, 1.0
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_rcp_f32 v222, v221
        v_sub_f32 v223, 2.0, v222
        v_cmp_gt_f32 vcc_lo, 0, v117
        s_wait_alu 0xfffd
        v_cndmask_b32 v223, v223, v222, vcc_lo
        v_mul_f32 v117, v117, v223
        v_mul_f32 v117, 0.5, v117
        v_mul_f32_e64 v220, |v118|, 0x3f3504f3
        v_mov_b32 v221, 0x38349f61
        v_fma_f32 v221, v221, v220, 0x399100c1
        v_fma_f32 v221, v221, v220, 0x391f6662
        v_fma_f32 v221, v221, v220, 0x3c17e3ef
        v_fma_f32 v221, v221, v220, 0x3d2d3083
        v_fma_f32 v221, v221, v220, 0x3d906eba
        v_fma_f32 v221, v221, v220, 1.0
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_rcp_f32 v222, v221
        v_sub_f32 v223, 2.0, v222
        v_cmp_gt_f32 vcc_lo, 0, v118
        s_wait_alu 0xfffd
        v_cndmask_b32 v223, v223, v222, vcc_lo
        v_mul_f32 v118, v118, v223
        v_mul_f32 v118, 0.5, v118
        v_mul_f32_e64 v220, |v119|, 0x3f3504f3
        v_mov_b32 v221, 0x38349f61
        v_fma_f32 v221, v221, v220, 0x399100c1
        v_fma_f32 v221, v221, v220, 0x391f6662
        v_fma_f32 v221, v221, v220, 0x3c17e3ef
        v_fma_f32 v221, v221, v220, 0x3d2d3083
        v_fma_f32 v221, v221, v220, 0x3d906eba
        v_fma_f32 v221, v221, v220, 1.0
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_rcp_f32 v222, v221
        v_sub_f32 v223, 2.0, v222
        v_cmp_gt_f32 vcc_lo, 0, v119
        s_wait_alu 0xfffd
        v_cndmask_b32 v223, v223, v222, vcc_lo
        v_mul_f32 v119, v119, v223
        v_mul_f32 v119, 0.5, v119
        s_branch .Lno_gelu_3_1
.Lgelu_tanh_3_1:
        v_mul_f32 v220, v112, v112
        v_mul_f32 v220, v220, v112
        v_fma_f32 v220, 0x3d372713, v220, v112
        v_mul_f32 v220, 0xc0135761, v220
        v_exp_f32 v220, v220
        v_add_f32 v220, 1.0, v220
        v_rcp_f32 v220, v220
        v_mul_f32 v112, v112, v220
        v_mul_f32 v220, v113, v113
        v_mul_f32 v220, v220, v113
        v_fma_f32 v220, 0x3d372713, v220, v113
        v_mul_f32 v220, 0xc0135761, v220
        v_exp_f32 v220, v220
        v_add_f32 v220, 1.0, v220
        v_rcp_f32 v220, v220
        v_mul_f32 v113, v113, v220
        v_mul_f32 v220, v114, v114
        v_mul_f32 v220, v220, v114
        v_fma_f32 v220, 0x3d372713, v220, v114
        v_mul_f32 v220, 0xc0135761, v220
        v_exp_f32 v220, v220
        v_add_f32 v220, 1.0, v220
        v_rcp_f32 v220, v220
        v_mul_f32 v114, v114, v220
        v_mul_f32 v220, v115, v115
        v_mul_f32 v220, v220, v115
        v_fma_f32 v220, 0x3d372713, v220, v115
        v_mul_f32 v220, 0xc0135761, v220
        v_exp_f32 v220, v220
        v_add_f32 v220, 1.0, v220
        v_rcp_f32 v220, v220
        v_mul_f32 v115, v115, v220
        v_mul_f32 v220, v116, v116
        v_mul_f32 v220, v220, v116
        v_fma_f32 v220, 0x3d372713, v220, v116
        v_mul_f32 v220, 0xc0135761, v220
        v_exp_f32 v220, v220
        v_add_f32 v220, 1.0, v220
        v_rcp_f32 v220, v220
        v_mul_f32 v116, v116, v220
        v_mul_f32 v220, v117, v117
        v_mul_f32 v220, v220, v117
        v_fma_f32 v220, 0x3d372713, v220, v117
        v_mul_f32 v220, 0xc0135761, v220
        v_exp_f32 v220, v220
        v_add_f32 v220, 1.0, v220
        v_rcp_f32 v220, v220
        v_mul_f32 v117, v117, v220
        v_mul_f32 v220, v118, v118
        v_mul_f32 v220, v220, v118
        v_fma_f32 v220, 0x3d372713, v220, v118
        v_mul_f32 v220, 0xc0135761, v220
        v_exp_f32 v220, v220
        v_add_f32 v220, 1.0, v220
        v_rcp_f32 v220, v220
        v_mul_f32 v118, v118, v220
        v_mul_f32 v220, v119, v119
        v_mul_f32 v220, v220, v119
        v_fma_f32 v220, 0x3d372713, v220, v119
        v_mul_f32 v220, 0xc0135761, v220
        v_exp_f32 v220, v220
        v_add_f32 v220, 1.0, v220
        v_rcp_f32 v220, v220
        v_mul_f32 v119, v119, v220
.Lno_gelu_3_1:
        s_bitcmp1_b32 s22, 2
        s_cbranch_scc1 .Ltransposed_3_1
        // the row-major offset (m ldc + n)
        v_mul_lo_u32 v210, v209, s21
        v_add_u32 v210, v210, v208
        s_bitcmp1_b32 s22, 1
        s_cbranch_scc1 .Lhalf_3_1
        v_lshlrev_b32 v210, 2, v210
        s_cmp_eq_u64 s[12:13], 0
        s_cbranch_scc1 .Lno_residual_3_1
        global_load_dwordx4 v[212:215], v210, s[12:13]
        global_load_dwordx4 v[216:219], v210, s[12:13] offset:16
        s_wait_loadcnt 0x0
        v_add_f32 v112, v212, v112
        v_add_f32 v113, v213, v113
        v_add_f32 v114, v214, v114
        v_add_f32 v115, v215, v115
        v_add_f32 v116, v216, v116
        v_add_f32 v117, v217, v117
        v_add_f32 v118, v218, v118
        v_add_f32 v119, v219, v119
.Lno_residual_3_1:
        global_store_dwordx4 v210, v[112:115], s[8:9]
        global_store_dwordx4 v210, v[116:119], s[8:9] offset:16
        s_branch .Lstored_3_1
.Lhalf_3_1:
        v_lshlrev_b32 v210, 1, v210
        v_cvt_f16_f32 v112, v112
        v_cvt_f16_f32 v113, v113
        v_cvt_f16_f32 v114, v114
        v_cvt_f16_f32 v115, v115
        v_cvt_f16_f32 v116, v116
        v_cvt_f16_f32 v117, v117
        v_cvt_f16_f32 v118, v118
        v_cvt_f16_f32 v119, v119
        v_pack_b32_f16 v212, v112, v113
        v_pack_b32_f16 v213, v114, v115
        v_pack_b32_f16 v214, v116, v117
        v_pack_b32_f16 v215, v118, v119
        global_store_dwordx4 v210, v[212:215], s[8:9]
        s_branch .Lstored_3_1
.Ltransposed_3_1:
        // C[n][m] at n ldc + m, the eight n a lane holds one ldc apart
        v_mul_lo_u32 v210, v208, s21
        v_add_u32 v210, v210, v209
        v_lshlrev_b32 v210, 1, v210
        v_cvt_f16_f32 v112, v112
        global_store_short v210, v112, s[8:9]
        v_add_u32 v210, s38, v210
        v_cvt_f16_f32 v113, v113
        global_store_short v210, v113, s[8:9]
        v_add_u32 v210, s38, v210
        v_cvt_f16_f32 v114, v114
        global_store_short v210, v114, s[8:9]
        v_add_u32 v210, s38, v210
        v_cvt_f16_f32 v115, v115
        global_store_short v210, v115, s[8:9]
        v_add_u32 v210, s38, v210
        v_cvt_f16_f32 v116, v116
        global_store_short v210, v116, s[8:9]
        v_add_u32 v210, s38, v210
        v_cvt_f16_f32 v117, v117
        global_store_short v210, v117, s[8:9]
        v_add_u32 v210, s38, v210
        v_cvt_f16_f32 v118, v118
        global_store_short v210, v118, s[8:9]
        v_add_u32 v210, s38, v210
        v_cvt_f16_f32 v119, v119
        global_store_short v210, v119, s[8:9]
        v_add_u32 v210, s38, v210
.Lstored_3_1:
.Lskip_3_1:
        s_mov_b32 exec_lo, s41
        // tile 3 2: n = first n + 16i + 8 half, m = first m + 16j + row
        v_lshlrev_b32 v208, 3, v2
        v_add_u32 v208, s32, v208
        v_add_u32 v208, 48, v208
        v_add_u32 v209, s33, v1
        v_add_u32 v209, 32, v209
        v_cmp_gt_u32 vcc_lo, s16, v208
        v_cmp_gt_u32 s40, s17, v209
        s_and_b32 vcc_lo, vcc_lo, s40
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s41, vcc_lo
        s_cbranch_execz .Lskip_3_2
        s_cmp_eq_u64 s[10:11], 0
        s_cbranch_scc1 .Lno_bias_3_2
        v_lshlrev_b32 v210, 2, v208
        global_load_dwordx4 v[212:215], v210, s[10:11]
        global_load_dwordx4 v[216:219], v210, s[10:11] offset:16
        s_wait_loadcnt 0x0
        v_add_f32 v120, v120, v212
        v_add_f32 v121, v121, v213
        v_add_f32 v122, v122, v214
        v_add_f32 v123, v123, v215
        v_add_f32 v124, v124, v216
        v_add_f32 v125, v125, v217
        v_add_f32 v126, v126, v218
        v_add_f32 v127, v127, v219
.Lno_bias_3_2:
        s_bitcmp1_b32 s22, 0
        s_cbranch_scc0 .Lno_gelu_3_2
        s_bitcmp1_b32 s22, 3
        s_cbranch_scc1 .Lgelu_tanh_3_2
        v_mul_f32_e64 v220, |v120|, 0x3f3504f3
        v_mov_b32 v221, 0x38349f61
        v_fma_f32 v221, v221, v220, 0x399100c1
        v_fma_f32 v221, v221, v220, 0x391f6662
        v_fma_f32 v221, v221, v220, 0x3c17e3ef
        v_fma_f32 v221, v221, v220, 0x3d2d3083
        v_fma_f32 v221, v221, v220, 0x3d906eba
        v_fma_f32 v221, v221, v220, 1.0
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_rcp_f32 v222, v221
        v_sub_f32 v223, 2.0, v222
        v_cmp_gt_f32 vcc_lo, 0, v120
        s_wait_alu 0xfffd
        v_cndmask_b32 v223, v223, v222, vcc_lo
        v_mul_f32 v120, v120, v223
        v_mul_f32 v120, 0.5, v120
        v_mul_f32_e64 v220, |v121|, 0x3f3504f3
        v_mov_b32 v221, 0x38349f61
        v_fma_f32 v221, v221, v220, 0x399100c1
        v_fma_f32 v221, v221, v220, 0x391f6662
        v_fma_f32 v221, v221, v220, 0x3c17e3ef
        v_fma_f32 v221, v221, v220, 0x3d2d3083
        v_fma_f32 v221, v221, v220, 0x3d906eba
        v_fma_f32 v221, v221, v220, 1.0
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_rcp_f32 v222, v221
        v_sub_f32 v223, 2.0, v222
        v_cmp_gt_f32 vcc_lo, 0, v121
        s_wait_alu 0xfffd
        v_cndmask_b32 v223, v223, v222, vcc_lo
        v_mul_f32 v121, v121, v223
        v_mul_f32 v121, 0.5, v121
        v_mul_f32_e64 v220, |v122|, 0x3f3504f3
        v_mov_b32 v221, 0x38349f61
        v_fma_f32 v221, v221, v220, 0x399100c1
        v_fma_f32 v221, v221, v220, 0x391f6662
        v_fma_f32 v221, v221, v220, 0x3c17e3ef
        v_fma_f32 v221, v221, v220, 0x3d2d3083
        v_fma_f32 v221, v221, v220, 0x3d906eba
        v_fma_f32 v221, v221, v220, 1.0
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_rcp_f32 v222, v221
        v_sub_f32 v223, 2.0, v222
        v_cmp_gt_f32 vcc_lo, 0, v122
        s_wait_alu 0xfffd
        v_cndmask_b32 v223, v223, v222, vcc_lo
        v_mul_f32 v122, v122, v223
        v_mul_f32 v122, 0.5, v122
        v_mul_f32_e64 v220, |v123|, 0x3f3504f3
        v_mov_b32 v221, 0x38349f61
        v_fma_f32 v221, v221, v220, 0x399100c1
        v_fma_f32 v221, v221, v220, 0x391f6662
        v_fma_f32 v221, v221, v220, 0x3c17e3ef
        v_fma_f32 v221, v221, v220, 0x3d2d3083
        v_fma_f32 v221, v221, v220, 0x3d906eba
        v_fma_f32 v221, v221, v220, 1.0
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_rcp_f32 v222, v221
        v_sub_f32 v223, 2.0, v222
        v_cmp_gt_f32 vcc_lo, 0, v123
        s_wait_alu 0xfffd
        v_cndmask_b32 v223, v223, v222, vcc_lo
        v_mul_f32 v123, v123, v223
        v_mul_f32 v123, 0.5, v123
        v_mul_f32_e64 v220, |v124|, 0x3f3504f3
        v_mov_b32 v221, 0x38349f61
        v_fma_f32 v221, v221, v220, 0x399100c1
        v_fma_f32 v221, v221, v220, 0x391f6662
        v_fma_f32 v221, v221, v220, 0x3c17e3ef
        v_fma_f32 v221, v221, v220, 0x3d2d3083
        v_fma_f32 v221, v221, v220, 0x3d906eba
        v_fma_f32 v221, v221, v220, 1.0
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_rcp_f32 v222, v221
        v_sub_f32 v223, 2.0, v222
        v_cmp_gt_f32 vcc_lo, 0, v124
        s_wait_alu 0xfffd
        v_cndmask_b32 v223, v223, v222, vcc_lo
        v_mul_f32 v124, v124, v223
        v_mul_f32 v124, 0.5, v124
        v_mul_f32_e64 v220, |v125|, 0x3f3504f3
        v_mov_b32 v221, 0x38349f61
        v_fma_f32 v221, v221, v220, 0x399100c1
        v_fma_f32 v221, v221, v220, 0x391f6662
        v_fma_f32 v221, v221, v220, 0x3c17e3ef
        v_fma_f32 v221, v221, v220, 0x3d2d3083
        v_fma_f32 v221, v221, v220, 0x3d906eba
        v_fma_f32 v221, v221, v220, 1.0
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_rcp_f32 v222, v221
        v_sub_f32 v223, 2.0, v222
        v_cmp_gt_f32 vcc_lo, 0, v125
        s_wait_alu 0xfffd
        v_cndmask_b32 v223, v223, v222, vcc_lo
        v_mul_f32 v125, v125, v223
        v_mul_f32 v125, 0.5, v125
        v_mul_f32_e64 v220, |v126|, 0x3f3504f3
        v_mov_b32 v221, 0x38349f61
        v_fma_f32 v221, v221, v220, 0x399100c1
        v_fma_f32 v221, v221, v220, 0x391f6662
        v_fma_f32 v221, v221, v220, 0x3c17e3ef
        v_fma_f32 v221, v221, v220, 0x3d2d3083
        v_fma_f32 v221, v221, v220, 0x3d906eba
        v_fma_f32 v221, v221, v220, 1.0
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_rcp_f32 v222, v221
        v_sub_f32 v223, 2.0, v222
        v_cmp_gt_f32 vcc_lo, 0, v126
        s_wait_alu 0xfffd
        v_cndmask_b32 v223, v223, v222, vcc_lo
        v_mul_f32 v126, v126, v223
        v_mul_f32 v126, 0.5, v126
        v_mul_f32_e64 v220, |v127|, 0x3f3504f3
        v_mov_b32 v221, 0x38349f61
        v_fma_f32 v221, v221, v220, 0x399100c1
        v_fma_f32 v221, v221, v220, 0x391f6662
        v_fma_f32 v221, v221, v220, 0x3c17e3ef
        v_fma_f32 v221, v221, v220, 0x3d2d3083
        v_fma_f32 v221, v221, v220, 0x3d906eba
        v_fma_f32 v221, v221, v220, 1.0
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_rcp_f32 v222, v221
        v_sub_f32 v223, 2.0, v222
        v_cmp_gt_f32 vcc_lo, 0, v127
        s_wait_alu 0xfffd
        v_cndmask_b32 v223, v223, v222, vcc_lo
        v_mul_f32 v127, v127, v223
        v_mul_f32 v127, 0.5, v127
        s_branch .Lno_gelu_3_2
.Lgelu_tanh_3_2:
        v_mul_f32 v220, v120, v120
        v_mul_f32 v220, v220, v120
        v_fma_f32 v220, 0x3d372713, v220, v120
        v_mul_f32 v220, 0xc0135761, v220
        v_exp_f32 v220, v220
        v_add_f32 v220, 1.0, v220
        v_rcp_f32 v220, v220
        v_mul_f32 v120, v120, v220
        v_mul_f32 v220, v121, v121
        v_mul_f32 v220, v220, v121
        v_fma_f32 v220, 0x3d372713, v220, v121
        v_mul_f32 v220, 0xc0135761, v220
        v_exp_f32 v220, v220
        v_add_f32 v220, 1.0, v220
        v_rcp_f32 v220, v220
        v_mul_f32 v121, v121, v220
        v_mul_f32 v220, v122, v122
        v_mul_f32 v220, v220, v122
        v_fma_f32 v220, 0x3d372713, v220, v122
        v_mul_f32 v220, 0xc0135761, v220
        v_exp_f32 v220, v220
        v_add_f32 v220, 1.0, v220
        v_rcp_f32 v220, v220
        v_mul_f32 v122, v122, v220
        v_mul_f32 v220, v123, v123
        v_mul_f32 v220, v220, v123
        v_fma_f32 v220, 0x3d372713, v220, v123
        v_mul_f32 v220, 0xc0135761, v220
        v_exp_f32 v220, v220
        v_add_f32 v220, 1.0, v220
        v_rcp_f32 v220, v220
        v_mul_f32 v123, v123, v220
        v_mul_f32 v220, v124, v124
        v_mul_f32 v220, v220, v124
        v_fma_f32 v220, 0x3d372713, v220, v124
        v_mul_f32 v220, 0xc0135761, v220
        v_exp_f32 v220, v220
        v_add_f32 v220, 1.0, v220
        v_rcp_f32 v220, v220
        v_mul_f32 v124, v124, v220
        v_mul_f32 v220, v125, v125
        v_mul_f32 v220, v220, v125
        v_fma_f32 v220, 0x3d372713, v220, v125
        v_mul_f32 v220, 0xc0135761, v220
        v_exp_f32 v220, v220
        v_add_f32 v220, 1.0, v220
        v_rcp_f32 v220, v220
        v_mul_f32 v125, v125, v220
        v_mul_f32 v220, v126, v126
        v_mul_f32 v220, v220, v126
        v_fma_f32 v220, 0x3d372713, v220, v126
        v_mul_f32 v220, 0xc0135761, v220
        v_exp_f32 v220, v220
        v_add_f32 v220, 1.0, v220
        v_rcp_f32 v220, v220
        v_mul_f32 v126, v126, v220
        v_mul_f32 v220, v127, v127
        v_mul_f32 v220, v220, v127
        v_fma_f32 v220, 0x3d372713, v220, v127
        v_mul_f32 v220, 0xc0135761, v220
        v_exp_f32 v220, v220
        v_add_f32 v220, 1.0, v220
        v_rcp_f32 v220, v220
        v_mul_f32 v127, v127, v220
.Lno_gelu_3_2:
        s_bitcmp1_b32 s22, 2
        s_cbranch_scc1 .Ltransposed_3_2
        // the row-major offset (m ldc + n)
        v_mul_lo_u32 v210, v209, s21
        v_add_u32 v210, v210, v208
        s_bitcmp1_b32 s22, 1
        s_cbranch_scc1 .Lhalf_3_2
        v_lshlrev_b32 v210, 2, v210
        s_cmp_eq_u64 s[12:13], 0
        s_cbranch_scc1 .Lno_residual_3_2
        global_load_dwordx4 v[212:215], v210, s[12:13]
        global_load_dwordx4 v[216:219], v210, s[12:13] offset:16
        s_wait_loadcnt 0x0
        v_add_f32 v120, v212, v120
        v_add_f32 v121, v213, v121
        v_add_f32 v122, v214, v122
        v_add_f32 v123, v215, v123
        v_add_f32 v124, v216, v124
        v_add_f32 v125, v217, v125
        v_add_f32 v126, v218, v126
        v_add_f32 v127, v219, v127
.Lno_residual_3_2:
        global_store_dwordx4 v210, v[120:123], s[8:9]
        global_store_dwordx4 v210, v[124:127], s[8:9] offset:16
        s_branch .Lstored_3_2
.Lhalf_3_2:
        v_lshlrev_b32 v210, 1, v210
        v_cvt_f16_f32 v120, v120
        v_cvt_f16_f32 v121, v121
        v_cvt_f16_f32 v122, v122
        v_cvt_f16_f32 v123, v123
        v_cvt_f16_f32 v124, v124
        v_cvt_f16_f32 v125, v125
        v_cvt_f16_f32 v126, v126
        v_cvt_f16_f32 v127, v127
        v_pack_b32_f16 v212, v120, v121
        v_pack_b32_f16 v213, v122, v123
        v_pack_b32_f16 v214, v124, v125
        v_pack_b32_f16 v215, v126, v127
        global_store_dwordx4 v210, v[212:215], s[8:9]
        s_branch .Lstored_3_2
.Ltransposed_3_2:
        // C[n][m] at n ldc + m, the eight n a lane holds one ldc apart
        v_mul_lo_u32 v210, v208, s21
        v_add_u32 v210, v210, v209
        v_lshlrev_b32 v210, 1, v210
        v_cvt_f16_f32 v120, v120
        global_store_short v210, v120, s[8:9]
        v_add_u32 v210, s38, v210
        v_cvt_f16_f32 v121, v121
        global_store_short v210, v121, s[8:9]
        v_add_u32 v210, s38, v210
        v_cvt_f16_f32 v122, v122
        global_store_short v210, v122, s[8:9]
        v_add_u32 v210, s38, v210
        v_cvt_f16_f32 v123, v123
        global_store_short v210, v123, s[8:9]
        v_add_u32 v210, s38, v210
        v_cvt_f16_f32 v124, v124
        global_store_short v210, v124, s[8:9]
        v_add_u32 v210, s38, v210
        v_cvt_f16_f32 v125, v125
        global_store_short v210, v125, s[8:9]
        v_add_u32 v210, s38, v210
        v_cvt_f16_f32 v126, v126
        global_store_short v210, v126, s[8:9]
        v_add_u32 v210, s38, v210
        v_cvt_f16_f32 v127, v127
        global_store_short v210, v127, s[8:9]
        v_add_u32 v210, s38, v210
.Lstored_3_2:
.Lskip_3_2:
        s_mov_b32 exec_lo, s41
        // tile 3 3: n = first n + 16i + 8 half, m = first m + 16j + row
        v_lshlrev_b32 v208, 3, v2
        v_add_u32 v208, s32, v208
        v_add_u32 v208, 48, v208
        v_add_u32 v209, s33, v1
        v_add_u32 v209, 48, v209
        v_cmp_gt_u32 vcc_lo, s16, v208
        v_cmp_gt_u32 s40, s17, v209
        s_and_b32 vcc_lo, vcc_lo, s40
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s41, vcc_lo
        s_cbranch_execz .Lskip_3_3
        s_cmp_eq_u64 s[10:11], 0
        s_cbranch_scc1 .Lno_bias_3_3
        v_lshlrev_b32 v210, 2, v208
        global_load_dwordx4 v[212:215], v210, s[10:11]
        global_load_dwordx4 v[216:219], v210, s[10:11] offset:16
        s_wait_loadcnt 0x0
        v_add_f32 v128, v128, v212
        v_add_f32 v129, v129, v213
        v_add_f32 v130, v130, v214
        v_add_f32 v131, v131, v215
        v_add_f32 v132, v132, v216
        v_add_f32 v133, v133, v217
        v_add_f32 v134, v134, v218
        v_add_f32 v135, v135, v219
.Lno_bias_3_3:
        s_bitcmp1_b32 s22, 0
        s_cbranch_scc0 .Lno_gelu_3_3
        s_bitcmp1_b32 s22, 3
        s_cbranch_scc1 .Lgelu_tanh_3_3
        v_mul_f32_e64 v220, |v128|, 0x3f3504f3
        v_mov_b32 v221, 0x38349f61
        v_fma_f32 v221, v221, v220, 0x399100c1
        v_fma_f32 v221, v221, v220, 0x391f6662
        v_fma_f32 v221, v221, v220, 0x3c17e3ef
        v_fma_f32 v221, v221, v220, 0x3d2d3083
        v_fma_f32 v221, v221, v220, 0x3d906eba
        v_fma_f32 v221, v221, v220, 1.0
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_rcp_f32 v222, v221
        v_sub_f32 v223, 2.0, v222
        v_cmp_gt_f32 vcc_lo, 0, v128
        s_wait_alu 0xfffd
        v_cndmask_b32 v223, v223, v222, vcc_lo
        v_mul_f32 v128, v128, v223
        v_mul_f32 v128, 0.5, v128
        v_mul_f32_e64 v220, |v129|, 0x3f3504f3
        v_mov_b32 v221, 0x38349f61
        v_fma_f32 v221, v221, v220, 0x399100c1
        v_fma_f32 v221, v221, v220, 0x391f6662
        v_fma_f32 v221, v221, v220, 0x3c17e3ef
        v_fma_f32 v221, v221, v220, 0x3d2d3083
        v_fma_f32 v221, v221, v220, 0x3d906eba
        v_fma_f32 v221, v221, v220, 1.0
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_rcp_f32 v222, v221
        v_sub_f32 v223, 2.0, v222
        v_cmp_gt_f32 vcc_lo, 0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v223, v223, v222, vcc_lo
        v_mul_f32 v129, v129, v223
        v_mul_f32 v129, 0.5, v129
        v_mul_f32_e64 v220, |v130|, 0x3f3504f3
        v_mov_b32 v221, 0x38349f61
        v_fma_f32 v221, v221, v220, 0x399100c1
        v_fma_f32 v221, v221, v220, 0x391f6662
        v_fma_f32 v221, v221, v220, 0x3c17e3ef
        v_fma_f32 v221, v221, v220, 0x3d2d3083
        v_fma_f32 v221, v221, v220, 0x3d906eba
        v_fma_f32 v221, v221, v220, 1.0
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_rcp_f32 v222, v221
        v_sub_f32 v223, 2.0, v222
        v_cmp_gt_f32 vcc_lo, 0, v130
        s_wait_alu 0xfffd
        v_cndmask_b32 v223, v223, v222, vcc_lo
        v_mul_f32 v130, v130, v223
        v_mul_f32 v130, 0.5, v130
        v_mul_f32_e64 v220, |v131|, 0x3f3504f3
        v_mov_b32 v221, 0x38349f61
        v_fma_f32 v221, v221, v220, 0x399100c1
        v_fma_f32 v221, v221, v220, 0x391f6662
        v_fma_f32 v221, v221, v220, 0x3c17e3ef
        v_fma_f32 v221, v221, v220, 0x3d2d3083
        v_fma_f32 v221, v221, v220, 0x3d906eba
        v_fma_f32 v221, v221, v220, 1.0
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_rcp_f32 v222, v221
        v_sub_f32 v223, 2.0, v222
        v_cmp_gt_f32 vcc_lo, 0, v131
        s_wait_alu 0xfffd
        v_cndmask_b32 v223, v223, v222, vcc_lo
        v_mul_f32 v131, v131, v223
        v_mul_f32 v131, 0.5, v131
        v_mul_f32_e64 v220, |v132|, 0x3f3504f3
        v_mov_b32 v221, 0x38349f61
        v_fma_f32 v221, v221, v220, 0x399100c1
        v_fma_f32 v221, v221, v220, 0x391f6662
        v_fma_f32 v221, v221, v220, 0x3c17e3ef
        v_fma_f32 v221, v221, v220, 0x3d2d3083
        v_fma_f32 v221, v221, v220, 0x3d906eba
        v_fma_f32 v221, v221, v220, 1.0
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_rcp_f32 v222, v221
        v_sub_f32 v223, 2.0, v222
        v_cmp_gt_f32 vcc_lo, 0, v132
        s_wait_alu 0xfffd
        v_cndmask_b32 v223, v223, v222, vcc_lo
        v_mul_f32 v132, v132, v223
        v_mul_f32 v132, 0.5, v132
        v_mul_f32_e64 v220, |v133|, 0x3f3504f3
        v_mov_b32 v221, 0x38349f61
        v_fma_f32 v221, v221, v220, 0x399100c1
        v_fma_f32 v221, v221, v220, 0x391f6662
        v_fma_f32 v221, v221, v220, 0x3c17e3ef
        v_fma_f32 v221, v221, v220, 0x3d2d3083
        v_fma_f32 v221, v221, v220, 0x3d906eba
        v_fma_f32 v221, v221, v220, 1.0
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_rcp_f32 v222, v221
        v_sub_f32 v223, 2.0, v222
        v_cmp_gt_f32 vcc_lo, 0, v133
        s_wait_alu 0xfffd
        v_cndmask_b32 v223, v223, v222, vcc_lo
        v_mul_f32 v133, v133, v223
        v_mul_f32 v133, 0.5, v133
        v_mul_f32_e64 v220, |v134|, 0x3f3504f3
        v_mov_b32 v221, 0x38349f61
        v_fma_f32 v221, v221, v220, 0x399100c1
        v_fma_f32 v221, v221, v220, 0x391f6662
        v_fma_f32 v221, v221, v220, 0x3c17e3ef
        v_fma_f32 v221, v221, v220, 0x3d2d3083
        v_fma_f32 v221, v221, v220, 0x3d906eba
        v_fma_f32 v221, v221, v220, 1.0
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_rcp_f32 v222, v221
        v_sub_f32 v223, 2.0, v222
        v_cmp_gt_f32 vcc_lo, 0, v134
        s_wait_alu 0xfffd
        v_cndmask_b32 v223, v223, v222, vcc_lo
        v_mul_f32 v134, v134, v223
        v_mul_f32 v134, 0.5, v134
        v_mul_f32_e64 v220, |v135|, 0x3f3504f3
        v_mov_b32 v221, 0x38349f61
        v_fma_f32 v221, v221, v220, 0x399100c1
        v_fma_f32 v221, v221, v220, 0x391f6662
        v_fma_f32 v221, v221, v220, 0x3c17e3ef
        v_fma_f32 v221, v221, v220, 0x3d2d3083
        v_fma_f32 v221, v221, v220, 0x3d906eba
        v_fma_f32 v221, v221, v220, 1.0
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_mul_f32 v221, v221, v221
        v_rcp_f32 v222, v221
        v_sub_f32 v223, 2.0, v222
        v_cmp_gt_f32 vcc_lo, 0, v135
        s_wait_alu 0xfffd
        v_cndmask_b32 v223, v223, v222, vcc_lo
        v_mul_f32 v135, v135, v223
        v_mul_f32 v135, 0.5, v135
        s_branch .Lno_gelu_3_3
.Lgelu_tanh_3_3:
        v_mul_f32 v220, v128, v128
        v_mul_f32 v220, v220, v128
        v_fma_f32 v220, 0x3d372713, v220, v128
        v_mul_f32 v220, 0xc0135761, v220
        v_exp_f32 v220, v220
        v_add_f32 v220, 1.0, v220
        v_rcp_f32 v220, v220
        v_mul_f32 v128, v128, v220
        v_mul_f32 v220, v129, v129
        v_mul_f32 v220, v220, v129
        v_fma_f32 v220, 0x3d372713, v220, v129
        v_mul_f32 v220, 0xc0135761, v220
        v_exp_f32 v220, v220
        v_add_f32 v220, 1.0, v220
        v_rcp_f32 v220, v220
        v_mul_f32 v129, v129, v220
        v_mul_f32 v220, v130, v130
        v_mul_f32 v220, v220, v130
        v_fma_f32 v220, 0x3d372713, v220, v130
        v_mul_f32 v220, 0xc0135761, v220
        v_exp_f32 v220, v220
        v_add_f32 v220, 1.0, v220
        v_rcp_f32 v220, v220
        v_mul_f32 v130, v130, v220
        v_mul_f32 v220, v131, v131
        v_mul_f32 v220, v220, v131
        v_fma_f32 v220, 0x3d372713, v220, v131
        v_mul_f32 v220, 0xc0135761, v220
        v_exp_f32 v220, v220
        v_add_f32 v220, 1.0, v220
        v_rcp_f32 v220, v220
        v_mul_f32 v131, v131, v220
        v_mul_f32 v220, v132, v132
        v_mul_f32 v220, v220, v132
        v_fma_f32 v220, 0x3d372713, v220, v132
        v_mul_f32 v220, 0xc0135761, v220
        v_exp_f32 v220, v220
        v_add_f32 v220, 1.0, v220
        v_rcp_f32 v220, v220
        v_mul_f32 v132, v132, v220
        v_mul_f32 v220, v133, v133
        v_mul_f32 v220, v220, v133
        v_fma_f32 v220, 0x3d372713, v220, v133
        v_mul_f32 v220, 0xc0135761, v220
        v_exp_f32 v220, v220
        v_add_f32 v220, 1.0, v220
        v_rcp_f32 v220, v220
        v_mul_f32 v133, v133, v220
        v_mul_f32 v220, v134, v134
        v_mul_f32 v220, v220, v134
        v_fma_f32 v220, 0x3d372713, v220, v134
        v_mul_f32 v220, 0xc0135761, v220
        v_exp_f32 v220, v220
        v_add_f32 v220, 1.0, v220
        v_rcp_f32 v220, v220
        v_mul_f32 v134, v134, v220
        v_mul_f32 v220, v135, v135
        v_mul_f32 v220, v220, v135
        v_fma_f32 v220, 0x3d372713, v220, v135
        v_mul_f32 v220, 0xc0135761, v220
        v_exp_f32 v220, v220
        v_add_f32 v220, 1.0, v220
        v_rcp_f32 v220, v220
        v_mul_f32 v135, v135, v220
.Lno_gelu_3_3:
        s_bitcmp1_b32 s22, 2
        s_cbranch_scc1 .Ltransposed_3_3
        // the row-major offset (m ldc + n)
        v_mul_lo_u32 v210, v209, s21
        v_add_u32 v210, v210, v208
        s_bitcmp1_b32 s22, 1
        s_cbranch_scc1 .Lhalf_3_3
        v_lshlrev_b32 v210, 2, v210
        s_cmp_eq_u64 s[12:13], 0
        s_cbranch_scc1 .Lno_residual_3_3
        global_load_dwordx4 v[212:215], v210, s[12:13]
        global_load_dwordx4 v[216:219], v210, s[12:13] offset:16
        s_wait_loadcnt 0x0
        v_add_f32 v128, v212, v128
        v_add_f32 v129, v213, v129
        v_add_f32 v130, v214, v130
        v_add_f32 v131, v215, v131
        v_add_f32 v132, v216, v132
        v_add_f32 v133, v217, v133
        v_add_f32 v134, v218, v134
        v_add_f32 v135, v219, v135
.Lno_residual_3_3:
        global_store_dwordx4 v210, v[128:131], s[8:9]
        global_store_dwordx4 v210, v[132:135], s[8:9] offset:16
        s_branch .Lstored_3_3
.Lhalf_3_3:
        v_lshlrev_b32 v210, 1, v210
        v_cvt_f16_f32 v128, v128
        v_cvt_f16_f32 v129, v129
        v_cvt_f16_f32 v130, v130
        v_cvt_f16_f32 v131, v131
        v_cvt_f16_f32 v132, v132
        v_cvt_f16_f32 v133, v133
        v_cvt_f16_f32 v134, v134
        v_cvt_f16_f32 v135, v135
        v_pack_b32_f16 v212, v128, v129
        v_pack_b32_f16 v213, v130, v131
        v_pack_b32_f16 v214, v132, v133
        v_pack_b32_f16 v215, v134, v135
        global_store_dwordx4 v210, v[212:215], s[8:9]
        s_branch .Lstored_3_3
.Ltransposed_3_3:
        // C[n][m] at n ldc + m, the eight n a lane holds one ldc apart
        v_mul_lo_u32 v210, v208, s21
        v_add_u32 v210, v210, v209
        v_lshlrev_b32 v210, 1, v210
        v_cvt_f16_f32 v128, v128
        global_store_short v210, v128, s[8:9]
        v_add_u32 v210, s38, v210
        v_cvt_f16_f32 v129, v129
        global_store_short v210, v129, s[8:9]
        v_add_u32 v210, s38, v210
        v_cvt_f16_f32 v130, v130
        global_store_short v210, v130, s[8:9]
        v_add_u32 v210, s38, v210
        v_cvt_f16_f32 v131, v131
        global_store_short v210, v131, s[8:9]
        v_add_u32 v210, s38, v210
        v_cvt_f16_f32 v132, v132
        global_store_short v210, v132, s[8:9]
        v_add_u32 v210, s38, v210
        v_cvt_f16_f32 v133, v133
        global_store_short v210, v133, s[8:9]
        v_add_u32 v210, s38, v210
        v_cvt_f16_f32 v134, v134
        global_store_short v210, v134, s[8:9]
        v_add_u32 v210, s38, v210
        v_cvt_f16_f32 v135, v135
        global_store_short v210, v135, s[8:9]
        v_add_u32 v210, s38, v210
.Lstored_3_3:
.Lskip_3_3:
        s_mov_b32 exec_lo, s41
        s_endpgm
