// =============================================================================
// File: q6_gemm_f16_t1c_gfx1201_v1.s
// Description: gfx1201 Q6_K matrix product on half-precision WMMA. The six-bit weight is assembled in the mantissa field of a half-precision number, the exponent seed and the Q6_K bias of thirty-two are removed in one exact packed add, and the group scale is applied by one packed multiply, so a single accumulator carries the whole contraction with no rescale epilogue.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj q6_gemm_f16_t1c_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx2 s[12:13], s[0:1], 0x20
        s_load_dword s25, s[0:1], 0x78
        s_wait_kmcnt 0x0
        v_and_b32 v1, 31, v0
        v_lshrrev_b32 v2, 5, v0
        v_and_b32 v3, 15, v1
        v_lshrrev_b32 v4, 4, v1
        s_mov_b32 s14, ttmp9
        s_and_b32 s15, s14, s13
        s_lshr_b32 s16, s14, s12
        s_mul_i32 s17, s16, 32
        s_lshl_b32 s19, s15, 4
        // How many rows of a group hold their steps together is the caller's layout, not
        // this program's: a shift of zero is row-major and anything else is a group stride
        // with an offset inside it. Both callers of this program store differently.
        s_mul_i32 s18, s10, 210
        s_lshl_b32 s18, s18, s25
        s_lshl_b32 s26, 210, s25
        s_lshl_b32 s27, 1, s25
        s_add_i32 s27, s27, -1
        s_mul_i32 s20, s10, 8192
        s_mov_b32 s22, 0x000f000f
        s_mov_b32 s23, 0x00300030
        v_and_b32 v64, 1, v2
        v_mul_u32_u24 v62, 16, v64
        v_add_u32 v62, s17, v62
        v_lshrrev_b32 v63, 1, v2
        v_mul_u32_u24 v63, 16, v63
        v_add_u32 v63, s19, v63
        v_mov_b32 v56, 0x64006400
        v_mov_b32 v57, 0xe420e420
        v_lshlrev_b32 v65, 3, v4
        v_add_u32 v64, v62, v3
        v_lshrrev_b32 v68, s25, v64
        v_mul_lo_u32 v58, s18, v68
        v_and_b32 v68, s27, v64
        v_mul_u32_u24 v68, 210, v68
        v_add_u32 v58, v68, v58
        v_add_u32 v59, v65, v58
        // One token, held once: the lane term is which half of the contraction step this
        // lane carries, and every column of the tile reads it.
        // Token zero of a lane-major tile: the half sits a sixteenth of a step on.
        v_lshlrev_b32 v60, 8, v4
        v_add_u32 v61, 4096, v60
        v_mov_b32 v32, 0
        v_mov_b32 v33, 0
        v_mov_b32 v34, 0
        v_mov_b32 v35, 0
        v_mov_b32 v36, 0
        v_mov_b32 v37, 0
        v_mov_b32 v38, 0
        v_mov_b32 v39, 0
        s_mov_b32 s21, 0
        // the first step's header and weights; the weight pointers then name the next step
        global_load_dwordx4 v[100:103], v58, s[6:7] offset:192
        global_load_u16 v104, v58, s[6:7] offset:208
        global_load_dwordx2 v[76:77], v59, s[6:7] offset:0
        global_load_dwordx2 v[78:79], v59, s[6:7] offset:16
        global_load_dwordx2 v[80:81], v59, s[6:7] offset:32
        global_load_dwordx2 v[82:83], v59, s[6:7] offset:48
        global_load_dwordx2 v[92:93], v59, s[6:7] offset:128
        global_load_dwordx2 v[94:95], v59, s[6:7] offset:144
        global_load_dwordx2 v[84:85], v59, s[6:7] offset:64
        global_load_dwordx2 v[86:87], v59, s[6:7] offset:80
        global_load_dwordx2 v[88:89], v59, s[6:7] offset:96
        global_load_dwordx2 v[90:91], v59, s[6:7] offset:112
        global_load_dwordx2 v[96:97], v59, s[6:7] offset:160
        global_load_dwordx2 v[98:99], v59, s[6:7] offset:176
        v_add_u32 v58, s26, v58
        v_add_u32 v59, s26, v59
.Lsuperblock:
        // a step over register set 0: its activations, then the next step's weights
        global_load_dwordx4 v[134:137], v60, s[8:9] offset:0
        global_load_dwordx4 v[138:141], v60, s[8:9] offset:512
        global_load_dwordx4 v[142:145], v60, s[8:9] offset:1024
        global_load_dwordx4 v[146:149], v60, s[8:9] offset:1536
        global_load_dwordx4 v[150:153], v60, s[8:9] offset:2048
        global_load_dwordx4 v[154:157], v60, s[8:9] offset:2560
        global_load_dwordx4 v[158:161], v60, s[8:9] offset:3072
        global_load_dwordx4 v[162:165], v60, s[8:9] offset:3584
        global_load_dwordx4 v[166:169], v61, s[8:9] offset:0
        global_load_dwordx4 v[170:173], v61, s[8:9] offset:512
        global_load_dwordx4 v[174:177], v61, s[8:9] offset:1024
        global_load_dwordx4 v[178:181], v61, s[8:9] offset:1536
        global_load_dwordx4 v[182:185], v61, s[8:9] offset:2048
        global_load_dwordx4 v[186:189], v61, s[8:9] offset:2560
        global_load_dwordx4 v[190:193], v61, s[8:9] offset:3072
        global_load_dwordx4 v[194:197], v61, s[8:9] offset:3584
        s_add_u32 s21, s21, 1
        s_cmp_lt_u32 s21, s10
        s_cbranch_scc1 .Lahead_0
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_branch .Lheld_0
.Lahead_0:
        global_load_dwordx4 v[129:132], v58, s[6:7] offset:192
        global_load_u16 v133, v58, s[6:7] offset:208
        global_load_dwordx2 v[105:106], v59, s[6:7] offset:0
        global_load_dwordx2 v[107:108], v59, s[6:7] offset:16
        global_load_dwordx2 v[109:110], v59, s[6:7] offset:32
        global_load_dwordx2 v[111:112], v59, s[6:7] offset:48
        global_load_dwordx2 v[121:122], v59, s[6:7] offset:128
        global_load_dwordx2 v[123:124], v59, s[6:7] offset:144
        global_load_dwordx2 v[113:114], v59, s[6:7] offset:64
        global_load_dwordx2 v[115:116], v59, s[6:7] offset:80
        global_load_dwordx2 v[117:118], v59, s[6:7] offset:96
        global_load_dwordx2 v[119:120], v59, s[6:7] offset:112
        global_load_dwordx2 v[125:126], v59, s[6:7] offset:160
        global_load_dwordx2 v[127:128], v59, s[6:7] offset:176
        v_add_u32 v58, s26, v58
        v_add_u32 v59, s26, v59
        // everything but the next step's loads has landed
        s_wait_loadcnt 0xe
.Lheld_0:
        // sixteen signed group scales and the super-block scale of this lane's row
        v_cvt_f32_f16 v104, v104
        v_bfe_i32 v40, v100, 0, 8
        v_bfe_i32 v41, v100, 8, 8
        v_bfe_i32 v42, v100, 16, 8
        v_bfe_i32 v43, v100, 24, 8
        v_bfe_i32 v44, v101, 0, 8
        v_bfe_i32 v45, v101, 8, 8
        v_bfe_i32 v46, v101, 16, 8
        v_bfe_i32 v47, v101, 24, 8
        v_bfe_i32 v48, v102, 0, 8
        v_bfe_i32 v49, v102, 8, 8
        v_bfe_i32 v50, v102, 16, 8
        v_bfe_i32 v51, v102, 24, 8
        v_bfe_i32 v52, v103, 0, 8
        v_bfe_i32 v53, v103, 8, 8
        v_bfe_i32 v54, v103, 16, 8
        v_bfe_i32 v55, v103, 24, 8
        v_cvt_f32_i32 v40, v40
        v_cvt_f32_i32 v41, v41
        v_cvt_f32_i32 v42, v42
        v_cvt_f32_i32 v43, v43
        v_cvt_f32_i32 v44, v44
        v_cvt_f32_i32 v45, v45
        v_cvt_f32_i32 v46, v46
        v_cvt_f32_i32 v47, v47
        v_cvt_f32_i32 v48, v48
        v_cvt_f32_i32 v49, v49
        v_cvt_f32_i32 v50, v50
        v_cvt_f32_i32 v51, v51
        v_cvt_f32_i32 v52, v52
        v_cvt_f32_i32 v53, v53
        v_cvt_f32_i32 v54, v54
        v_cvt_f32_i32 v55, v55
        v_mul_f32 v40, v104, v40
        v_mul_f32 v41, v104, v41
        v_mul_f32 v42, v104, v42
        v_mul_f32 v43, v104, v43
        v_mul_f32 v44, v104, v44
        v_mul_f32 v45, v104, v45
        v_mul_f32 v46, v104, v46
        v_mul_f32 v47, v104, v47
        v_mul_f32 v48, v104, v48
        v_mul_f32 v49, v104, v49
        v_mul_f32 v50, v104, v50
        v_mul_f32 v51, v104, v51
        v_mul_f32 v52, v104, v52
        v_mul_f32 v53, v104, v53
        v_mul_f32 v54, v104, v54
        v_mul_f32 v55, v104, v55
        // two half blocks of a hundred and twenty-eight elements
        // Six bits are assembled in place: the low nibble against the exponent seed,
        // then the upper pair merged into bits four and five of the same mantissa.
        // Both source words keep their own temporary, because sharing one would
        // chain what are two independent groups of work.
        v_and_or_b32 v20, v76, s22, v56
        v_and_or_b32 v22, v77, s22, v56
        v_lshrrev_b32 v68, 8, v76
        v_lshrrev_b32 v69, 8, v77
        v_and_or_b32 v21, v68, s22, v56
        v_and_or_b32 v23, v69, s22, v56
        v_lshlrev_b32 v70, 4, v92
        v_lshlrev_b32 v71, 4, v93
        v_and_or_b32 v20, v70, s23, v20
        v_and_or_b32 v22, v71, s23, v22
        v_lshrrev_b32 v72, 4, v92
        v_lshrrev_b32 v73, 4, v93
        v_and_or_b32 v21, v72, s23, v21
        v_and_or_b32 v23, v73, s23, v23
        v_cvt_f16_f32 v74, v40
        v_pk_add_f16 v20, v20, v57
        v_pk_add_f16 v21, v21, v57
        v_pk_add_f16 v22, v22, v57
        v_pk_add_f16 v23, v23, v57
        v_pk_mul_f16 v20, v20, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v21, v21, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v22, v22, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v23, v23, v74 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[32:39], v[20:23], v[134:137], v[32:39]
        // Six bits are assembled in place: the low nibble against the exponent seed,
        // then the upper pair merged into bits four and five of the same mantissa.
        // Both source words keep their own temporary, because sharing one would
        // chain what are two independent groups of work.
        v_and_or_b32 v20, v78, s22, v56
        v_and_or_b32 v22, v79, s22, v56
        v_lshrrev_b32 v68, 8, v78
        v_lshrrev_b32 v69, 8, v79
        v_and_or_b32 v21, v68, s22, v56
        v_and_or_b32 v23, v69, s22, v56
        v_lshlrev_b32 v70, 4, v94
        v_lshlrev_b32 v71, 4, v95
        v_and_or_b32 v20, v70, s23, v20
        v_and_or_b32 v22, v71, s23, v22
        v_lshrrev_b32 v72, 4, v94
        v_lshrrev_b32 v73, 4, v95
        v_and_or_b32 v21, v72, s23, v21
        v_and_or_b32 v23, v73, s23, v23
        v_cvt_f16_f32 v74, v41
        v_pk_add_f16 v20, v20, v57
        v_pk_add_f16 v21, v21, v57
        v_pk_add_f16 v22, v22, v57
        v_pk_add_f16 v23, v23, v57
        v_pk_mul_f16 v20, v20, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v21, v21, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v22, v22, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v23, v23, v74 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[32:39], v[20:23], v[138:141], v[32:39]
        // Six bits are assembled in place: the low nibble against the exponent seed,
        // then the upper pair merged into bits four and five of the same mantissa.
        // Both source words keep their own temporary, because sharing one would
        // chain what are two independent groups of work.
        v_lshrrev_b32 v66, 2, v92
        v_lshrrev_b32 v67, 2, v93
        v_and_or_b32 v20, v80, s22, v56
        v_and_or_b32 v22, v81, s22, v56
        v_lshrrev_b32 v68, 8, v80
        v_lshrrev_b32 v69, 8, v81
        v_and_or_b32 v21, v68, s22, v56
        v_and_or_b32 v23, v69, s22, v56
        v_lshlrev_b32 v70, 4, v66
        v_lshlrev_b32 v71, 4, v67
        v_and_or_b32 v20, v70, s23, v20
        v_and_or_b32 v22, v71, s23, v22
        v_lshrrev_b32 v72, 4, v66
        v_lshrrev_b32 v73, 4, v67
        v_and_or_b32 v21, v72, s23, v21
        v_and_or_b32 v23, v73, s23, v23
        v_cvt_f16_f32 v74, v42
        v_pk_add_f16 v20, v20, v57
        v_pk_add_f16 v21, v21, v57
        v_pk_add_f16 v22, v22, v57
        v_pk_add_f16 v23, v23, v57
        v_pk_mul_f16 v20, v20, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v21, v21, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v22, v22, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v23, v23, v74 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[32:39], v[20:23], v[142:145], v[32:39]
        // Six bits are assembled in place: the low nibble against the exponent seed,
        // then the upper pair merged into bits four and five of the same mantissa.
        // Both source words keep their own temporary, because sharing one would
        // chain what are two independent groups of work.
        v_lshrrev_b32 v66, 2, v94
        v_lshrrev_b32 v67, 2, v95
        v_and_or_b32 v20, v82, s22, v56
        v_and_or_b32 v22, v83, s22, v56
        v_lshrrev_b32 v68, 8, v82
        v_lshrrev_b32 v69, 8, v83
        v_and_or_b32 v21, v68, s22, v56
        v_and_or_b32 v23, v69, s22, v56
        v_lshlrev_b32 v70, 4, v66
        v_lshlrev_b32 v71, 4, v67
        v_and_or_b32 v20, v70, s23, v20
        v_and_or_b32 v22, v71, s23, v22
        v_lshrrev_b32 v72, 4, v66
        v_lshrrev_b32 v73, 4, v67
        v_and_or_b32 v21, v72, s23, v21
        v_and_or_b32 v23, v73, s23, v23
        v_cvt_f16_f32 v74, v43
        v_pk_add_f16 v20, v20, v57
        v_pk_add_f16 v21, v21, v57
        v_pk_add_f16 v22, v22, v57
        v_pk_add_f16 v23, v23, v57
        v_pk_mul_f16 v20, v20, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v21, v21, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v22, v22, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v23, v23, v74 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[32:39], v[20:23], v[146:149], v[32:39]
        // Six bits are assembled in place: the low nibble against the exponent seed,
        // then the upper pair merged into bits four and five of the same mantissa.
        // Both source words keep their own temporary, because sharing one would
        // chain what are two independent groups of work.
        v_lshrrev_b32 v64, 4, v76
        v_lshrrev_b32 v65, 4, v77
        v_lshrrev_b32 v66, 4, v92
        v_lshrrev_b32 v67, 4, v93
        v_and_or_b32 v20, v64, s22, v56
        v_and_or_b32 v22, v65, s22, v56
        v_lshrrev_b32 v68, 8, v64
        v_lshrrev_b32 v69, 8, v65
        v_and_or_b32 v21, v68, s22, v56
        v_and_or_b32 v23, v69, s22, v56
        v_lshlrev_b32 v70, 4, v66
        v_lshlrev_b32 v71, 4, v67
        v_and_or_b32 v20, v70, s23, v20
        v_and_or_b32 v22, v71, s23, v22
        v_lshrrev_b32 v72, 4, v66
        v_lshrrev_b32 v73, 4, v67
        v_and_or_b32 v21, v72, s23, v21
        v_and_or_b32 v23, v73, s23, v23
        v_cvt_f16_f32 v74, v44
        v_pk_add_f16 v20, v20, v57
        v_pk_add_f16 v21, v21, v57
        v_pk_add_f16 v22, v22, v57
        v_pk_add_f16 v23, v23, v57
        v_pk_mul_f16 v20, v20, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v21, v21, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v22, v22, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v23, v23, v74 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[32:39], v[20:23], v[150:153], v[32:39]
        // Six bits are assembled in place: the low nibble against the exponent seed,
        // then the upper pair merged into bits four and five of the same mantissa.
        // Both source words keep their own temporary, because sharing one would
        // chain what are two independent groups of work.
        v_lshrrev_b32 v64, 4, v78
        v_lshrrev_b32 v65, 4, v79
        v_lshrrev_b32 v66, 4, v94
        v_lshrrev_b32 v67, 4, v95
        v_and_or_b32 v20, v64, s22, v56
        v_and_or_b32 v22, v65, s22, v56
        v_lshrrev_b32 v68, 8, v64
        v_lshrrev_b32 v69, 8, v65
        v_and_or_b32 v21, v68, s22, v56
        v_and_or_b32 v23, v69, s22, v56
        v_lshlrev_b32 v70, 4, v66
        v_lshlrev_b32 v71, 4, v67
        v_and_or_b32 v20, v70, s23, v20
        v_and_or_b32 v22, v71, s23, v22
        v_lshrrev_b32 v72, 4, v66
        v_lshrrev_b32 v73, 4, v67
        v_and_or_b32 v21, v72, s23, v21
        v_and_or_b32 v23, v73, s23, v23
        v_cvt_f16_f32 v74, v45
        v_pk_add_f16 v20, v20, v57
        v_pk_add_f16 v21, v21, v57
        v_pk_add_f16 v22, v22, v57
        v_pk_add_f16 v23, v23, v57
        v_pk_mul_f16 v20, v20, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v21, v21, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v22, v22, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v23, v23, v74 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[32:39], v[20:23], v[154:157], v[32:39]
        // Six bits are assembled in place: the low nibble against the exponent seed,
        // then the upper pair merged into bits four and five of the same mantissa.
        // Both source words keep their own temporary, because sharing one would
        // chain what are two independent groups of work.
        v_lshrrev_b32 v64, 4, v80
        v_lshrrev_b32 v65, 4, v81
        v_lshrrev_b32 v66, 6, v92
        v_lshrrev_b32 v67, 6, v93
        v_and_or_b32 v20, v64, s22, v56
        v_and_or_b32 v22, v65, s22, v56
        v_lshrrev_b32 v68, 8, v64
        v_lshrrev_b32 v69, 8, v65
        v_and_or_b32 v21, v68, s22, v56
        v_and_or_b32 v23, v69, s22, v56
        v_lshlrev_b32 v70, 4, v66
        v_lshlrev_b32 v71, 4, v67
        v_and_or_b32 v20, v70, s23, v20
        v_and_or_b32 v22, v71, s23, v22
        v_lshrrev_b32 v72, 4, v66
        v_lshrrev_b32 v73, 4, v67
        v_and_or_b32 v21, v72, s23, v21
        v_and_or_b32 v23, v73, s23, v23
        v_cvt_f16_f32 v74, v46
        v_pk_add_f16 v20, v20, v57
        v_pk_add_f16 v21, v21, v57
        v_pk_add_f16 v22, v22, v57
        v_pk_add_f16 v23, v23, v57
        v_pk_mul_f16 v20, v20, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v21, v21, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v22, v22, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v23, v23, v74 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[32:39], v[20:23], v[158:161], v[32:39]
        // Six bits are assembled in place: the low nibble against the exponent seed,
        // then the upper pair merged into bits four and five of the same mantissa.
        // Both source words keep their own temporary, because sharing one would
        // chain what are two independent groups of work.
        v_lshrrev_b32 v64, 4, v82
        v_lshrrev_b32 v65, 4, v83
        v_lshrrev_b32 v66, 6, v94
        v_lshrrev_b32 v67, 6, v95
        v_and_or_b32 v20, v64, s22, v56
        v_and_or_b32 v22, v65, s22, v56
        v_lshrrev_b32 v68, 8, v64
        v_lshrrev_b32 v69, 8, v65
        v_and_or_b32 v21, v68, s22, v56
        v_and_or_b32 v23, v69, s22, v56
        v_lshlrev_b32 v70, 4, v66
        v_lshlrev_b32 v71, 4, v67
        v_and_or_b32 v20, v70, s23, v20
        v_and_or_b32 v22, v71, s23, v22
        v_lshrrev_b32 v72, 4, v66
        v_lshrrev_b32 v73, 4, v67
        v_and_or_b32 v21, v72, s23, v21
        v_and_or_b32 v23, v73, s23, v23
        v_cvt_f16_f32 v74, v47
        v_pk_add_f16 v20, v20, v57
        v_pk_add_f16 v21, v21, v57
        v_pk_add_f16 v22, v22, v57
        v_pk_add_f16 v23, v23, v57
        v_pk_mul_f16 v20, v20, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v21, v21, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v22, v22, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v23, v23, v74 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[32:39], v[20:23], v[162:165], v[32:39]
        // Six bits are assembled in place: the low nibble against the exponent seed,
        // then the upper pair merged into bits four and five of the same mantissa.
        // Both source words keep their own temporary, because sharing one would
        // chain what are two independent groups of work.
        v_and_or_b32 v20, v84, s22, v56
        v_and_or_b32 v22, v85, s22, v56
        v_lshrrev_b32 v68, 8, v84
        v_lshrrev_b32 v69, 8, v85
        v_and_or_b32 v21, v68, s22, v56
        v_and_or_b32 v23, v69, s22, v56
        v_lshlrev_b32 v70, 4, v96
        v_lshlrev_b32 v71, 4, v97
        v_and_or_b32 v20, v70, s23, v20
        v_and_or_b32 v22, v71, s23, v22
        v_lshrrev_b32 v72, 4, v96
        v_lshrrev_b32 v73, 4, v97
        v_and_or_b32 v21, v72, s23, v21
        v_and_or_b32 v23, v73, s23, v23
        v_cvt_f16_f32 v74, v48
        v_pk_add_f16 v20, v20, v57
        v_pk_add_f16 v21, v21, v57
        v_pk_add_f16 v22, v22, v57
        v_pk_add_f16 v23, v23, v57
        v_pk_mul_f16 v20, v20, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v21, v21, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v22, v22, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v23, v23, v74 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[32:39], v[20:23], v[166:169], v[32:39]
        // Six bits are assembled in place: the low nibble against the exponent seed,
        // then the upper pair merged into bits four and five of the same mantissa.
        // Both source words keep their own temporary, because sharing one would
        // chain what are two independent groups of work.
        v_and_or_b32 v20, v86, s22, v56
        v_and_or_b32 v22, v87, s22, v56
        v_lshrrev_b32 v68, 8, v86
        v_lshrrev_b32 v69, 8, v87
        v_and_or_b32 v21, v68, s22, v56
        v_and_or_b32 v23, v69, s22, v56
        v_lshlrev_b32 v70, 4, v98
        v_lshlrev_b32 v71, 4, v99
        v_and_or_b32 v20, v70, s23, v20
        v_and_or_b32 v22, v71, s23, v22
        v_lshrrev_b32 v72, 4, v98
        v_lshrrev_b32 v73, 4, v99
        v_and_or_b32 v21, v72, s23, v21
        v_and_or_b32 v23, v73, s23, v23
        v_cvt_f16_f32 v74, v49
        v_pk_add_f16 v20, v20, v57
        v_pk_add_f16 v21, v21, v57
        v_pk_add_f16 v22, v22, v57
        v_pk_add_f16 v23, v23, v57
        v_pk_mul_f16 v20, v20, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v21, v21, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v22, v22, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v23, v23, v74 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[32:39], v[20:23], v[170:173], v[32:39]
        // Six bits are assembled in place: the low nibble against the exponent seed,
        // then the upper pair merged into bits four and five of the same mantissa.
        // Both source words keep their own temporary, because sharing one would
        // chain what are two independent groups of work.
        v_lshrrev_b32 v66, 2, v96
        v_lshrrev_b32 v67, 2, v97
        v_and_or_b32 v20, v88, s22, v56
        v_and_or_b32 v22, v89, s22, v56
        v_lshrrev_b32 v68, 8, v88
        v_lshrrev_b32 v69, 8, v89
        v_and_or_b32 v21, v68, s22, v56
        v_and_or_b32 v23, v69, s22, v56
        v_lshlrev_b32 v70, 4, v66
        v_lshlrev_b32 v71, 4, v67
        v_and_or_b32 v20, v70, s23, v20
        v_and_or_b32 v22, v71, s23, v22
        v_lshrrev_b32 v72, 4, v66
        v_lshrrev_b32 v73, 4, v67
        v_and_or_b32 v21, v72, s23, v21
        v_and_or_b32 v23, v73, s23, v23
        v_cvt_f16_f32 v74, v50
        v_pk_add_f16 v20, v20, v57
        v_pk_add_f16 v21, v21, v57
        v_pk_add_f16 v22, v22, v57
        v_pk_add_f16 v23, v23, v57
        v_pk_mul_f16 v20, v20, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v21, v21, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v22, v22, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v23, v23, v74 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[32:39], v[20:23], v[174:177], v[32:39]
        // Six bits are assembled in place: the low nibble against the exponent seed,
        // then the upper pair merged into bits four and five of the same mantissa.
        // Both source words keep their own temporary, because sharing one would
        // chain what are two independent groups of work.
        v_lshrrev_b32 v66, 2, v98
        v_lshrrev_b32 v67, 2, v99
        v_and_or_b32 v20, v90, s22, v56
        v_and_or_b32 v22, v91, s22, v56
        v_lshrrev_b32 v68, 8, v90
        v_lshrrev_b32 v69, 8, v91
        v_and_or_b32 v21, v68, s22, v56
        v_and_or_b32 v23, v69, s22, v56
        v_lshlrev_b32 v70, 4, v66
        v_lshlrev_b32 v71, 4, v67
        v_and_or_b32 v20, v70, s23, v20
        v_and_or_b32 v22, v71, s23, v22
        v_lshrrev_b32 v72, 4, v66
        v_lshrrev_b32 v73, 4, v67
        v_and_or_b32 v21, v72, s23, v21
        v_and_or_b32 v23, v73, s23, v23
        v_cvt_f16_f32 v74, v51
        v_pk_add_f16 v20, v20, v57
        v_pk_add_f16 v21, v21, v57
        v_pk_add_f16 v22, v22, v57
        v_pk_add_f16 v23, v23, v57
        v_pk_mul_f16 v20, v20, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v21, v21, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v22, v22, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v23, v23, v74 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[32:39], v[20:23], v[178:181], v[32:39]
        // Six bits are assembled in place: the low nibble against the exponent seed,
        // then the upper pair merged into bits four and five of the same mantissa.
        // Both source words keep their own temporary, because sharing one would
        // chain what are two independent groups of work.
        v_lshrrev_b32 v64, 4, v84
        v_lshrrev_b32 v65, 4, v85
        v_lshrrev_b32 v66, 4, v96
        v_lshrrev_b32 v67, 4, v97
        v_and_or_b32 v20, v64, s22, v56
        v_and_or_b32 v22, v65, s22, v56
        v_lshrrev_b32 v68, 8, v64
        v_lshrrev_b32 v69, 8, v65
        v_and_or_b32 v21, v68, s22, v56
        v_and_or_b32 v23, v69, s22, v56
        v_lshlrev_b32 v70, 4, v66
        v_lshlrev_b32 v71, 4, v67
        v_and_or_b32 v20, v70, s23, v20
        v_and_or_b32 v22, v71, s23, v22
        v_lshrrev_b32 v72, 4, v66
        v_lshrrev_b32 v73, 4, v67
        v_and_or_b32 v21, v72, s23, v21
        v_and_or_b32 v23, v73, s23, v23
        v_cvt_f16_f32 v74, v52
        v_pk_add_f16 v20, v20, v57
        v_pk_add_f16 v21, v21, v57
        v_pk_add_f16 v22, v22, v57
        v_pk_add_f16 v23, v23, v57
        v_pk_mul_f16 v20, v20, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v21, v21, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v22, v22, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v23, v23, v74 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[32:39], v[20:23], v[182:185], v[32:39]
        // Six bits are assembled in place: the low nibble against the exponent seed,
        // then the upper pair merged into bits four and five of the same mantissa.
        // Both source words keep their own temporary, because sharing one would
        // chain what are two independent groups of work.
        v_lshrrev_b32 v64, 4, v86
        v_lshrrev_b32 v65, 4, v87
        v_lshrrev_b32 v66, 4, v98
        v_lshrrev_b32 v67, 4, v99
        v_and_or_b32 v20, v64, s22, v56
        v_and_or_b32 v22, v65, s22, v56
        v_lshrrev_b32 v68, 8, v64
        v_lshrrev_b32 v69, 8, v65
        v_and_or_b32 v21, v68, s22, v56
        v_and_or_b32 v23, v69, s22, v56
        v_lshlrev_b32 v70, 4, v66
        v_lshlrev_b32 v71, 4, v67
        v_and_or_b32 v20, v70, s23, v20
        v_and_or_b32 v22, v71, s23, v22
        v_lshrrev_b32 v72, 4, v66
        v_lshrrev_b32 v73, 4, v67
        v_and_or_b32 v21, v72, s23, v21
        v_and_or_b32 v23, v73, s23, v23
        v_cvt_f16_f32 v74, v53
        v_pk_add_f16 v20, v20, v57
        v_pk_add_f16 v21, v21, v57
        v_pk_add_f16 v22, v22, v57
        v_pk_add_f16 v23, v23, v57
        v_pk_mul_f16 v20, v20, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v21, v21, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v22, v22, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v23, v23, v74 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[32:39], v[20:23], v[186:189], v[32:39]
        // Six bits are assembled in place: the low nibble against the exponent seed,
        // then the upper pair merged into bits four and five of the same mantissa.
        // Both source words keep their own temporary, because sharing one would
        // chain what are two independent groups of work.
        v_lshrrev_b32 v64, 4, v88
        v_lshrrev_b32 v65, 4, v89
        v_lshrrev_b32 v66, 6, v96
        v_lshrrev_b32 v67, 6, v97
        v_and_or_b32 v20, v64, s22, v56
        v_and_or_b32 v22, v65, s22, v56
        v_lshrrev_b32 v68, 8, v64
        v_lshrrev_b32 v69, 8, v65
        v_and_or_b32 v21, v68, s22, v56
        v_and_or_b32 v23, v69, s22, v56
        v_lshlrev_b32 v70, 4, v66
        v_lshlrev_b32 v71, 4, v67
        v_and_or_b32 v20, v70, s23, v20
        v_and_or_b32 v22, v71, s23, v22
        v_lshrrev_b32 v72, 4, v66
        v_lshrrev_b32 v73, 4, v67
        v_and_or_b32 v21, v72, s23, v21
        v_and_or_b32 v23, v73, s23, v23
        v_cvt_f16_f32 v74, v54
        v_pk_add_f16 v20, v20, v57
        v_pk_add_f16 v21, v21, v57
        v_pk_add_f16 v22, v22, v57
        v_pk_add_f16 v23, v23, v57
        v_pk_mul_f16 v20, v20, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v21, v21, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v22, v22, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v23, v23, v74 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[32:39], v[20:23], v[190:193], v[32:39]
        // Six bits are assembled in place: the low nibble against the exponent seed,
        // then the upper pair merged into bits four and five of the same mantissa.
        // Both source words keep their own temporary, because sharing one would
        // chain what are two independent groups of work.
        v_lshrrev_b32 v64, 4, v90
        v_lshrrev_b32 v65, 4, v91
        v_lshrrev_b32 v66, 6, v98
        v_lshrrev_b32 v67, 6, v99
        v_and_or_b32 v20, v64, s22, v56
        v_and_or_b32 v22, v65, s22, v56
        v_lshrrev_b32 v68, 8, v64
        v_lshrrev_b32 v69, 8, v65
        v_and_or_b32 v21, v68, s22, v56
        v_and_or_b32 v23, v69, s22, v56
        v_lshlrev_b32 v70, 4, v66
        v_lshlrev_b32 v71, 4, v67
        v_and_or_b32 v20, v70, s23, v20
        v_and_or_b32 v22, v71, s23, v22
        v_lshrrev_b32 v72, 4, v66
        v_lshrrev_b32 v73, 4, v67
        v_and_or_b32 v21, v72, s23, v21
        v_and_or_b32 v23, v73, s23, v23
        v_cvt_f16_f32 v74, v55
        v_pk_add_f16 v20, v20, v57
        v_pk_add_f16 v21, v21, v57
        v_pk_add_f16 v22, v22, v57
        v_pk_add_f16 v23, v23, v57
        v_pk_mul_f16 v20, v20, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v21, v21, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v22, v22, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v23, v23, v74 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[32:39], v[20:23], v[194:197], v[32:39]
        v_add_u32 v60, 8192, v60
        v_add_u32 v61, 8192, v61
        s_cmp_lt_u32 s21, s10
        s_cbranch_scc0 .Lwalked
        // a step over register set 1: its activations, then the next step's weights
        global_load_dwordx4 v[134:137], v60, s[8:9] offset:0
        global_load_dwordx4 v[138:141], v60, s[8:9] offset:512
        global_load_dwordx4 v[142:145], v60, s[8:9] offset:1024
        global_load_dwordx4 v[146:149], v60, s[8:9] offset:1536
        global_load_dwordx4 v[150:153], v60, s[8:9] offset:2048
        global_load_dwordx4 v[154:157], v60, s[8:9] offset:2560
        global_load_dwordx4 v[158:161], v60, s[8:9] offset:3072
        global_load_dwordx4 v[162:165], v60, s[8:9] offset:3584
        global_load_dwordx4 v[166:169], v61, s[8:9] offset:0
        global_load_dwordx4 v[170:173], v61, s[8:9] offset:512
        global_load_dwordx4 v[174:177], v61, s[8:9] offset:1024
        global_load_dwordx4 v[178:181], v61, s[8:9] offset:1536
        global_load_dwordx4 v[182:185], v61, s[8:9] offset:2048
        global_load_dwordx4 v[186:189], v61, s[8:9] offset:2560
        global_load_dwordx4 v[190:193], v61, s[8:9] offset:3072
        global_load_dwordx4 v[194:197], v61, s[8:9] offset:3584
        s_add_u32 s21, s21, 1
        s_cmp_lt_u32 s21, s10
        s_cbranch_scc1 .Lahead_1
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_branch .Lheld_1
.Lahead_1:
        global_load_dwordx4 v[100:103], v58, s[6:7] offset:192
        global_load_u16 v104, v58, s[6:7] offset:208
        global_load_dwordx2 v[76:77], v59, s[6:7] offset:0
        global_load_dwordx2 v[78:79], v59, s[6:7] offset:16
        global_load_dwordx2 v[80:81], v59, s[6:7] offset:32
        global_load_dwordx2 v[82:83], v59, s[6:7] offset:48
        global_load_dwordx2 v[92:93], v59, s[6:7] offset:128
        global_load_dwordx2 v[94:95], v59, s[6:7] offset:144
        global_load_dwordx2 v[84:85], v59, s[6:7] offset:64
        global_load_dwordx2 v[86:87], v59, s[6:7] offset:80
        global_load_dwordx2 v[88:89], v59, s[6:7] offset:96
        global_load_dwordx2 v[90:91], v59, s[6:7] offset:112
        global_load_dwordx2 v[96:97], v59, s[6:7] offset:160
        global_load_dwordx2 v[98:99], v59, s[6:7] offset:176
        v_add_u32 v58, s26, v58
        v_add_u32 v59, s26, v59
        // everything but the next step's loads has landed
        s_wait_loadcnt 0xe
.Lheld_1:
        // sixteen signed group scales and the super-block scale of this lane's row
        v_cvt_f32_f16 v133, v133
        v_bfe_i32 v40, v129, 0, 8
        v_bfe_i32 v41, v129, 8, 8
        v_bfe_i32 v42, v129, 16, 8
        v_bfe_i32 v43, v129, 24, 8
        v_bfe_i32 v44, v130, 0, 8
        v_bfe_i32 v45, v130, 8, 8
        v_bfe_i32 v46, v130, 16, 8
        v_bfe_i32 v47, v130, 24, 8
        v_bfe_i32 v48, v131, 0, 8
        v_bfe_i32 v49, v131, 8, 8
        v_bfe_i32 v50, v131, 16, 8
        v_bfe_i32 v51, v131, 24, 8
        v_bfe_i32 v52, v132, 0, 8
        v_bfe_i32 v53, v132, 8, 8
        v_bfe_i32 v54, v132, 16, 8
        v_bfe_i32 v55, v132, 24, 8
        v_cvt_f32_i32 v40, v40
        v_cvt_f32_i32 v41, v41
        v_cvt_f32_i32 v42, v42
        v_cvt_f32_i32 v43, v43
        v_cvt_f32_i32 v44, v44
        v_cvt_f32_i32 v45, v45
        v_cvt_f32_i32 v46, v46
        v_cvt_f32_i32 v47, v47
        v_cvt_f32_i32 v48, v48
        v_cvt_f32_i32 v49, v49
        v_cvt_f32_i32 v50, v50
        v_cvt_f32_i32 v51, v51
        v_cvt_f32_i32 v52, v52
        v_cvt_f32_i32 v53, v53
        v_cvt_f32_i32 v54, v54
        v_cvt_f32_i32 v55, v55
        v_mul_f32 v40, v133, v40
        v_mul_f32 v41, v133, v41
        v_mul_f32 v42, v133, v42
        v_mul_f32 v43, v133, v43
        v_mul_f32 v44, v133, v44
        v_mul_f32 v45, v133, v45
        v_mul_f32 v46, v133, v46
        v_mul_f32 v47, v133, v47
        v_mul_f32 v48, v133, v48
        v_mul_f32 v49, v133, v49
        v_mul_f32 v50, v133, v50
        v_mul_f32 v51, v133, v51
        v_mul_f32 v52, v133, v52
        v_mul_f32 v53, v133, v53
        v_mul_f32 v54, v133, v54
        v_mul_f32 v55, v133, v55
        // two half blocks of a hundred and twenty-eight elements
        // Six bits are assembled in place: the low nibble against the exponent seed,
        // then the upper pair merged into bits four and five of the same mantissa.
        // Both source words keep their own temporary, because sharing one would
        // chain what are two independent groups of work.
        v_and_or_b32 v20, v105, s22, v56
        v_and_or_b32 v22, v106, s22, v56
        v_lshrrev_b32 v68, 8, v105
        v_lshrrev_b32 v69, 8, v106
        v_and_or_b32 v21, v68, s22, v56
        v_and_or_b32 v23, v69, s22, v56
        v_lshlrev_b32 v70, 4, v121
        v_lshlrev_b32 v71, 4, v122
        v_and_or_b32 v20, v70, s23, v20
        v_and_or_b32 v22, v71, s23, v22
        v_lshrrev_b32 v72, 4, v121
        v_lshrrev_b32 v73, 4, v122
        v_and_or_b32 v21, v72, s23, v21
        v_and_or_b32 v23, v73, s23, v23
        v_cvt_f16_f32 v74, v40
        v_pk_add_f16 v20, v20, v57
        v_pk_add_f16 v21, v21, v57
        v_pk_add_f16 v22, v22, v57
        v_pk_add_f16 v23, v23, v57
        v_pk_mul_f16 v20, v20, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v21, v21, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v22, v22, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v23, v23, v74 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[32:39], v[20:23], v[134:137], v[32:39]
        // Six bits are assembled in place: the low nibble against the exponent seed,
        // then the upper pair merged into bits four and five of the same mantissa.
        // Both source words keep their own temporary, because sharing one would
        // chain what are two independent groups of work.
        v_and_or_b32 v20, v107, s22, v56
        v_and_or_b32 v22, v108, s22, v56
        v_lshrrev_b32 v68, 8, v107
        v_lshrrev_b32 v69, 8, v108
        v_and_or_b32 v21, v68, s22, v56
        v_and_or_b32 v23, v69, s22, v56
        v_lshlrev_b32 v70, 4, v123
        v_lshlrev_b32 v71, 4, v124
        v_and_or_b32 v20, v70, s23, v20
        v_and_or_b32 v22, v71, s23, v22
        v_lshrrev_b32 v72, 4, v123
        v_lshrrev_b32 v73, 4, v124
        v_and_or_b32 v21, v72, s23, v21
        v_and_or_b32 v23, v73, s23, v23
        v_cvt_f16_f32 v74, v41
        v_pk_add_f16 v20, v20, v57
        v_pk_add_f16 v21, v21, v57
        v_pk_add_f16 v22, v22, v57
        v_pk_add_f16 v23, v23, v57
        v_pk_mul_f16 v20, v20, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v21, v21, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v22, v22, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v23, v23, v74 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[32:39], v[20:23], v[138:141], v[32:39]
        // Six bits are assembled in place: the low nibble against the exponent seed,
        // then the upper pair merged into bits four and five of the same mantissa.
        // Both source words keep their own temporary, because sharing one would
        // chain what are two independent groups of work.
        v_lshrrev_b32 v66, 2, v121
        v_lshrrev_b32 v67, 2, v122
        v_and_or_b32 v20, v109, s22, v56
        v_and_or_b32 v22, v110, s22, v56
        v_lshrrev_b32 v68, 8, v109
        v_lshrrev_b32 v69, 8, v110
        v_and_or_b32 v21, v68, s22, v56
        v_and_or_b32 v23, v69, s22, v56
        v_lshlrev_b32 v70, 4, v66
        v_lshlrev_b32 v71, 4, v67
        v_and_or_b32 v20, v70, s23, v20
        v_and_or_b32 v22, v71, s23, v22
        v_lshrrev_b32 v72, 4, v66
        v_lshrrev_b32 v73, 4, v67
        v_and_or_b32 v21, v72, s23, v21
        v_and_or_b32 v23, v73, s23, v23
        v_cvt_f16_f32 v74, v42
        v_pk_add_f16 v20, v20, v57
        v_pk_add_f16 v21, v21, v57
        v_pk_add_f16 v22, v22, v57
        v_pk_add_f16 v23, v23, v57
        v_pk_mul_f16 v20, v20, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v21, v21, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v22, v22, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v23, v23, v74 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[32:39], v[20:23], v[142:145], v[32:39]
        // Six bits are assembled in place: the low nibble against the exponent seed,
        // then the upper pair merged into bits four and five of the same mantissa.
        // Both source words keep their own temporary, because sharing one would
        // chain what are two independent groups of work.
        v_lshrrev_b32 v66, 2, v123
        v_lshrrev_b32 v67, 2, v124
        v_and_or_b32 v20, v111, s22, v56
        v_and_or_b32 v22, v112, s22, v56
        v_lshrrev_b32 v68, 8, v111
        v_lshrrev_b32 v69, 8, v112
        v_and_or_b32 v21, v68, s22, v56
        v_and_or_b32 v23, v69, s22, v56
        v_lshlrev_b32 v70, 4, v66
        v_lshlrev_b32 v71, 4, v67
        v_and_or_b32 v20, v70, s23, v20
        v_and_or_b32 v22, v71, s23, v22
        v_lshrrev_b32 v72, 4, v66
        v_lshrrev_b32 v73, 4, v67
        v_and_or_b32 v21, v72, s23, v21
        v_and_or_b32 v23, v73, s23, v23
        v_cvt_f16_f32 v74, v43
        v_pk_add_f16 v20, v20, v57
        v_pk_add_f16 v21, v21, v57
        v_pk_add_f16 v22, v22, v57
        v_pk_add_f16 v23, v23, v57
        v_pk_mul_f16 v20, v20, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v21, v21, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v22, v22, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v23, v23, v74 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[32:39], v[20:23], v[146:149], v[32:39]
        // Six bits are assembled in place: the low nibble against the exponent seed,
        // then the upper pair merged into bits four and five of the same mantissa.
        // Both source words keep their own temporary, because sharing one would
        // chain what are two independent groups of work.
        v_lshrrev_b32 v64, 4, v105
        v_lshrrev_b32 v65, 4, v106
        v_lshrrev_b32 v66, 4, v121
        v_lshrrev_b32 v67, 4, v122
        v_and_or_b32 v20, v64, s22, v56
        v_and_or_b32 v22, v65, s22, v56
        v_lshrrev_b32 v68, 8, v64
        v_lshrrev_b32 v69, 8, v65
        v_and_or_b32 v21, v68, s22, v56
        v_and_or_b32 v23, v69, s22, v56
        v_lshlrev_b32 v70, 4, v66
        v_lshlrev_b32 v71, 4, v67
        v_and_or_b32 v20, v70, s23, v20
        v_and_or_b32 v22, v71, s23, v22
        v_lshrrev_b32 v72, 4, v66
        v_lshrrev_b32 v73, 4, v67
        v_and_or_b32 v21, v72, s23, v21
        v_and_or_b32 v23, v73, s23, v23
        v_cvt_f16_f32 v74, v44
        v_pk_add_f16 v20, v20, v57
        v_pk_add_f16 v21, v21, v57
        v_pk_add_f16 v22, v22, v57
        v_pk_add_f16 v23, v23, v57
        v_pk_mul_f16 v20, v20, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v21, v21, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v22, v22, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v23, v23, v74 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[32:39], v[20:23], v[150:153], v[32:39]
        // Six bits are assembled in place: the low nibble against the exponent seed,
        // then the upper pair merged into bits four and five of the same mantissa.
        // Both source words keep their own temporary, because sharing one would
        // chain what are two independent groups of work.
        v_lshrrev_b32 v64, 4, v107
        v_lshrrev_b32 v65, 4, v108
        v_lshrrev_b32 v66, 4, v123
        v_lshrrev_b32 v67, 4, v124
        v_and_or_b32 v20, v64, s22, v56
        v_and_or_b32 v22, v65, s22, v56
        v_lshrrev_b32 v68, 8, v64
        v_lshrrev_b32 v69, 8, v65
        v_and_or_b32 v21, v68, s22, v56
        v_and_or_b32 v23, v69, s22, v56
        v_lshlrev_b32 v70, 4, v66
        v_lshlrev_b32 v71, 4, v67
        v_and_or_b32 v20, v70, s23, v20
        v_and_or_b32 v22, v71, s23, v22
        v_lshrrev_b32 v72, 4, v66
        v_lshrrev_b32 v73, 4, v67
        v_and_or_b32 v21, v72, s23, v21
        v_and_or_b32 v23, v73, s23, v23
        v_cvt_f16_f32 v74, v45
        v_pk_add_f16 v20, v20, v57
        v_pk_add_f16 v21, v21, v57
        v_pk_add_f16 v22, v22, v57
        v_pk_add_f16 v23, v23, v57
        v_pk_mul_f16 v20, v20, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v21, v21, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v22, v22, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v23, v23, v74 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[32:39], v[20:23], v[154:157], v[32:39]
        // Six bits are assembled in place: the low nibble against the exponent seed,
        // then the upper pair merged into bits four and five of the same mantissa.
        // Both source words keep their own temporary, because sharing one would
        // chain what are two independent groups of work.
        v_lshrrev_b32 v64, 4, v109
        v_lshrrev_b32 v65, 4, v110
        v_lshrrev_b32 v66, 6, v121
        v_lshrrev_b32 v67, 6, v122
        v_and_or_b32 v20, v64, s22, v56
        v_and_or_b32 v22, v65, s22, v56
        v_lshrrev_b32 v68, 8, v64
        v_lshrrev_b32 v69, 8, v65
        v_and_or_b32 v21, v68, s22, v56
        v_and_or_b32 v23, v69, s22, v56
        v_lshlrev_b32 v70, 4, v66
        v_lshlrev_b32 v71, 4, v67
        v_and_or_b32 v20, v70, s23, v20
        v_and_or_b32 v22, v71, s23, v22
        v_lshrrev_b32 v72, 4, v66
        v_lshrrev_b32 v73, 4, v67
        v_and_or_b32 v21, v72, s23, v21
        v_and_or_b32 v23, v73, s23, v23
        v_cvt_f16_f32 v74, v46
        v_pk_add_f16 v20, v20, v57
        v_pk_add_f16 v21, v21, v57
        v_pk_add_f16 v22, v22, v57
        v_pk_add_f16 v23, v23, v57
        v_pk_mul_f16 v20, v20, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v21, v21, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v22, v22, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v23, v23, v74 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[32:39], v[20:23], v[158:161], v[32:39]
        // Six bits are assembled in place: the low nibble against the exponent seed,
        // then the upper pair merged into bits four and five of the same mantissa.
        // Both source words keep their own temporary, because sharing one would
        // chain what are two independent groups of work.
        v_lshrrev_b32 v64, 4, v111
        v_lshrrev_b32 v65, 4, v112
        v_lshrrev_b32 v66, 6, v123
        v_lshrrev_b32 v67, 6, v124
        v_and_or_b32 v20, v64, s22, v56
        v_and_or_b32 v22, v65, s22, v56
        v_lshrrev_b32 v68, 8, v64
        v_lshrrev_b32 v69, 8, v65
        v_and_or_b32 v21, v68, s22, v56
        v_and_or_b32 v23, v69, s22, v56
        v_lshlrev_b32 v70, 4, v66
        v_lshlrev_b32 v71, 4, v67
        v_and_or_b32 v20, v70, s23, v20
        v_and_or_b32 v22, v71, s23, v22
        v_lshrrev_b32 v72, 4, v66
        v_lshrrev_b32 v73, 4, v67
        v_and_or_b32 v21, v72, s23, v21
        v_and_or_b32 v23, v73, s23, v23
        v_cvt_f16_f32 v74, v47
        v_pk_add_f16 v20, v20, v57
        v_pk_add_f16 v21, v21, v57
        v_pk_add_f16 v22, v22, v57
        v_pk_add_f16 v23, v23, v57
        v_pk_mul_f16 v20, v20, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v21, v21, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v22, v22, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v23, v23, v74 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[32:39], v[20:23], v[162:165], v[32:39]
        // Six bits are assembled in place: the low nibble against the exponent seed,
        // then the upper pair merged into bits four and five of the same mantissa.
        // Both source words keep their own temporary, because sharing one would
        // chain what are two independent groups of work.
        v_and_or_b32 v20, v113, s22, v56
        v_and_or_b32 v22, v114, s22, v56
        v_lshrrev_b32 v68, 8, v113
        v_lshrrev_b32 v69, 8, v114
        v_and_or_b32 v21, v68, s22, v56
        v_and_or_b32 v23, v69, s22, v56
        v_lshlrev_b32 v70, 4, v125
        v_lshlrev_b32 v71, 4, v126
        v_and_or_b32 v20, v70, s23, v20
        v_and_or_b32 v22, v71, s23, v22
        v_lshrrev_b32 v72, 4, v125
        v_lshrrev_b32 v73, 4, v126
        v_and_or_b32 v21, v72, s23, v21
        v_and_or_b32 v23, v73, s23, v23
        v_cvt_f16_f32 v74, v48
        v_pk_add_f16 v20, v20, v57
        v_pk_add_f16 v21, v21, v57
        v_pk_add_f16 v22, v22, v57
        v_pk_add_f16 v23, v23, v57
        v_pk_mul_f16 v20, v20, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v21, v21, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v22, v22, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v23, v23, v74 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[32:39], v[20:23], v[166:169], v[32:39]
        // Six bits are assembled in place: the low nibble against the exponent seed,
        // then the upper pair merged into bits four and five of the same mantissa.
        // Both source words keep their own temporary, because sharing one would
        // chain what are two independent groups of work.
        v_and_or_b32 v20, v115, s22, v56
        v_and_or_b32 v22, v116, s22, v56
        v_lshrrev_b32 v68, 8, v115
        v_lshrrev_b32 v69, 8, v116
        v_and_or_b32 v21, v68, s22, v56
        v_and_or_b32 v23, v69, s22, v56
        v_lshlrev_b32 v70, 4, v127
        v_lshlrev_b32 v71, 4, v128
        v_and_or_b32 v20, v70, s23, v20
        v_and_or_b32 v22, v71, s23, v22
        v_lshrrev_b32 v72, 4, v127
        v_lshrrev_b32 v73, 4, v128
        v_and_or_b32 v21, v72, s23, v21
        v_and_or_b32 v23, v73, s23, v23
        v_cvt_f16_f32 v74, v49
        v_pk_add_f16 v20, v20, v57
        v_pk_add_f16 v21, v21, v57
        v_pk_add_f16 v22, v22, v57
        v_pk_add_f16 v23, v23, v57
        v_pk_mul_f16 v20, v20, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v21, v21, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v22, v22, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v23, v23, v74 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[32:39], v[20:23], v[170:173], v[32:39]
        // Six bits are assembled in place: the low nibble against the exponent seed,
        // then the upper pair merged into bits four and five of the same mantissa.
        // Both source words keep their own temporary, because sharing one would
        // chain what are two independent groups of work.
        v_lshrrev_b32 v66, 2, v125
        v_lshrrev_b32 v67, 2, v126
        v_and_or_b32 v20, v117, s22, v56
        v_and_or_b32 v22, v118, s22, v56
        v_lshrrev_b32 v68, 8, v117
        v_lshrrev_b32 v69, 8, v118
        v_and_or_b32 v21, v68, s22, v56
        v_and_or_b32 v23, v69, s22, v56
        v_lshlrev_b32 v70, 4, v66
        v_lshlrev_b32 v71, 4, v67
        v_and_or_b32 v20, v70, s23, v20
        v_and_or_b32 v22, v71, s23, v22
        v_lshrrev_b32 v72, 4, v66
        v_lshrrev_b32 v73, 4, v67
        v_and_or_b32 v21, v72, s23, v21
        v_and_or_b32 v23, v73, s23, v23
        v_cvt_f16_f32 v74, v50
        v_pk_add_f16 v20, v20, v57
        v_pk_add_f16 v21, v21, v57
        v_pk_add_f16 v22, v22, v57
        v_pk_add_f16 v23, v23, v57
        v_pk_mul_f16 v20, v20, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v21, v21, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v22, v22, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v23, v23, v74 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[32:39], v[20:23], v[174:177], v[32:39]
        // Six bits are assembled in place: the low nibble against the exponent seed,
        // then the upper pair merged into bits four and five of the same mantissa.
        // Both source words keep their own temporary, because sharing one would
        // chain what are two independent groups of work.
        v_lshrrev_b32 v66, 2, v127
        v_lshrrev_b32 v67, 2, v128
        v_and_or_b32 v20, v119, s22, v56
        v_and_or_b32 v22, v120, s22, v56
        v_lshrrev_b32 v68, 8, v119
        v_lshrrev_b32 v69, 8, v120
        v_and_or_b32 v21, v68, s22, v56
        v_and_or_b32 v23, v69, s22, v56
        v_lshlrev_b32 v70, 4, v66
        v_lshlrev_b32 v71, 4, v67
        v_and_or_b32 v20, v70, s23, v20
        v_and_or_b32 v22, v71, s23, v22
        v_lshrrev_b32 v72, 4, v66
        v_lshrrev_b32 v73, 4, v67
        v_and_or_b32 v21, v72, s23, v21
        v_and_or_b32 v23, v73, s23, v23
        v_cvt_f16_f32 v74, v51
        v_pk_add_f16 v20, v20, v57
        v_pk_add_f16 v21, v21, v57
        v_pk_add_f16 v22, v22, v57
        v_pk_add_f16 v23, v23, v57
        v_pk_mul_f16 v20, v20, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v21, v21, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v22, v22, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v23, v23, v74 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[32:39], v[20:23], v[178:181], v[32:39]
        // Six bits are assembled in place: the low nibble against the exponent seed,
        // then the upper pair merged into bits four and five of the same mantissa.
        // Both source words keep their own temporary, because sharing one would
        // chain what are two independent groups of work.
        v_lshrrev_b32 v64, 4, v113
        v_lshrrev_b32 v65, 4, v114
        v_lshrrev_b32 v66, 4, v125
        v_lshrrev_b32 v67, 4, v126
        v_and_or_b32 v20, v64, s22, v56
        v_and_or_b32 v22, v65, s22, v56
        v_lshrrev_b32 v68, 8, v64
        v_lshrrev_b32 v69, 8, v65
        v_and_or_b32 v21, v68, s22, v56
        v_and_or_b32 v23, v69, s22, v56
        v_lshlrev_b32 v70, 4, v66
        v_lshlrev_b32 v71, 4, v67
        v_and_or_b32 v20, v70, s23, v20
        v_and_or_b32 v22, v71, s23, v22
        v_lshrrev_b32 v72, 4, v66
        v_lshrrev_b32 v73, 4, v67
        v_and_or_b32 v21, v72, s23, v21
        v_and_or_b32 v23, v73, s23, v23
        v_cvt_f16_f32 v74, v52
        v_pk_add_f16 v20, v20, v57
        v_pk_add_f16 v21, v21, v57
        v_pk_add_f16 v22, v22, v57
        v_pk_add_f16 v23, v23, v57
        v_pk_mul_f16 v20, v20, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v21, v21, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v22, v22, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v23, v23, v74 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[32:39], v[20:23], v[182:185], v[32:39]
        // Six bits are assembled in place: the low nibble against the exponent seed,
        // then the upper pair merged into bits four and five of the same mantissa.
        // Both source words keep their own temporary, because sharing one would
        // chain what are two independent groups of work.
        v_lshrrev_b32 v64, 4, v115
        v_lshrrev_b32 v65, 4, v116
        v_lshrrev_b32 v66, 4, v127
        v_lshrrev_b32 v67, 4, v128
        v_and_or_b32 v20, v64, s22, v56
        v_and_or_b32 v22, v65, s22, v56
        v_lshrrev_b32 v68, 8, v64
        v_lshrrev_b32 v69, 8, v65
        v_and_or_b32 v21, v68, s22, v56
        v_and_or_b32 v23, v69, s22, v56
        v_lshlrev_b32 v70, 4, v66
        v_lshlrev_b32 v71, 4, v67
        v_and_or_b32 v20, v70, s23, v20
        v_and_or_b32 v22, v71, s23, v22
        v_lshrrev_b32 v72, 4, v66
        v_lshrrev_b32 v73, 4, v67
        v_and_or_b32 v21, v72, s23, v21
        v_and_or_b32 v23, v73, s23, v23
        v_cvt_f16_f32 v74, v53
        v_pk_add_f16 v20, v20, v57
        v_pk_add_f16 v21, v21, v57
        v_pk_add_f16 v22, v22, v57
        v_pk_add_f16 v23, v23, v57
        v_pk_mul_f16 v20, v20, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v21, v21, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v22, v22, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v23, v23, v74 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[32:39], v[20:23], v[186:189], v[32:39]
        // Six bits are assembled in place: the low nibble against the exponent seed,
        // then the upper pair merged into bits four and five of the same mantissa.
        // Both source words keep their own temporary, because sharing one would
        // chain what are two independent groups of work.
        v_lshrrev_b32 v64, 4, v117
        v_lshrrev_b32 v65, 4, v118
        v_lshrrev_b32 v66, 6, v125
        v_lshrrev_b32 v67, 6, v126
        v_and_or_b32 v20, v64, s22, v56
        v_and_or_b32 v22, v65, s22, v56
        v_lshrrev_b32 v68, 8, v64
        v_lshrrev_b32 v69, 8, v65
        v_and_or_b32 v21, v68, s22, v56
        v_and_or_b32 v23, v69, s22, v56
        v_lshlrev_b32 v70, 4, v66
        v_lshlrev_b32 v71, 4, v67
        v_and_or_b32 v20, v70, s23, v20
        v_and_or_b32 v22, v71, s23, v22
        v_lshrrev_b32 v72, 4, v66
        v_lshrrev_b32 v73, 4, v67
        v_and_or_b32 v21, v72, s23, v21
        v_and_or_b32 v23, v73, s23, v23
        v_cvt_f16_f32 v74, v54
        v_pk_add_f16 v20, v20, v57
        v_pk_add_f16 v21, v21, v57
        v_pk_add_f16 v22, v22, v57
        v_pk_add_f16 v23, v23, v57
        v_pk_mul_f16 v20, v20, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v21, v21, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v22, v22, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v23, v23, v74 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[32:39], v[20:23], v[190:193], v[32:39]
        // Six bits are assembled in place: the low nibble against the exponent seed,
        // then the upper pair merged into bits four and five of the same mantissa.
        // Both source words keep their own temporary, because sharing one would
        // chain what are two independent groups of work.
        v_lshrrev_b32 v64, 4, v119
        v_lshrrev_b32 v65, 4, v120
        v_lshrrev_b32 v66, 6, v127
        v_lshrrev_b32 v67, 6, v128
        v_and_or_b32 v20, v64, s22, v56
        v_and_or_b32 v22, v65, s22, v56
        v_lshrrev_b32 v68, 8, v64
        v_lshrrev_b32 v69, 8, v65
        v_and_or_b32 v21, v68, s22, v56
        v_and_or_b32 v23, v69, s22, v56
        v_lshlrev_b32 v70, 4, v66
        v_lshlrev_b32 v71, 4, v67
        v_and_or_b32 v20, v70, s23, v20
        v_and_or_b32 v22, v71, s23, v22
        v_lshrrev_b32 v72, 4, v66
        v_lshrrev_b32 v73, 4, v67
        v_and_or_b32 v21, v72, s23, v21
        v_and_or_b32 v23, v73, s23, v23
        v_cvt_f16_f32 v74, v55
        v_pk_add_f16 v20, v20, v57
        v_pk_add_f16 v21, v21, v57
        v_pk_add_f16 v22, v22, v57
        v_pk_add_f16 v23, v23, v57
        v_pk_mul_f16 v20, v20, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v21, v21, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v22, v22, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v23, v23, v74 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[32:39], v[20:23], v[194:197], v[32:39]
        v_add_u32 v60, 8192, v60
        v_add_u32 v61, 8192, v61
        s_cmp_lt_u32 s21, s10
        s_cbranch_scc1 .Lsuperblock
.Lwalked:
        // the result, token major
        // Every column of the tile answered the same token, so only the first is written
        // and the buffer downstream holds one token rather than sixteen copies of it.
        v_cmp_eq_u32 vcc_lo, 0, v3
        s_and_b32 exec_lo, exec_lo, vcc_lo
        v_lshlrev_b32 v66, 3, v4
        v_add_u32 v64, v63, v3
        v_mul_lo_u32 v64, s11, v64
        v_add_u32 v65, v62, v66
        v_add_u32 v64, v65, v64
        v_lshlrev_b32 v64, 2, v64
        global_store_dwordx4 v64, v[32:35], s[4:5]
        global_store_dwordx4 v64, v[36:39], s[4:5] offset:16
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_endpgm
