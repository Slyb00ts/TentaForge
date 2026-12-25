// =============================================================================
// File: mxfp4_gemm_f16_t64_gfx1201_v1.s
// Description: gfx1201 MXFP4 matrix product of a verify pass or decode batch of up to 64 rows on half-precision WMMA that streams each weight tile once for all of them: a wave holds sixteen rows by one accumulator a sixteen-token tile, each group of sixteen contraction values is unpacked once and feeds every token tile, and the weights are asked for a step and the activations three groups ahead of the group computed. The E2M1 code is placed bit for bit into a half-precision number, where it reads as its own value times 2^-14; the E8M0 block scale becomes 2^(e-127) by one shift, is multiplied by 2^14 and applied by one packed multiply, so every output's sum is the sixteen-token tile's bits.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj mxfp4_gemm_f16_t64_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx2 s[12:13], s[0:1], 0x20
        s_load_dword s24, s[0:1], 0x60
        s_load_dword s25, s[0:1], 0x78
        s_load_dword s32, s[0:1], 0x68
        // the mirror and the tokens it takes (zero for none)
        s_load_dwordx2 s[34:35], s[0:1], 0x70
        s_load_dword s33, s[0:1], 0x6c
        s_load_dword s37, s[0:1], 0x30
        s_load_dwordx2 s[38:39], s[0:1], 0x38
        s_load_dwordx4 s[56:59], s[0:1], 0x88
        s_wait_kmcnt 0x0
        // the pieces the row's sum is cut into (SPLIT_ARGUMENT): the shorter piece, the
        // pieces one step longer, their count as a power of two, and where piece zero ends
        s_and_b32 s48, 0xffff, s32
        s_bfe_u32 s49, s32, 0x80010
        s_bfe_u32 s50, s32, 0x40018
        s_mov_b32 s51, 0
        s_and_b32 s53, 1, s49
        s_add_u32 s52, s48, s53
        s_cmp_eq_u32 s32, 0
        s_cselect_b32 s52, -1, s52
        // where level zero's pair sums are kept: the output, unless the host names rows
        s_cmp_eq_u64 s[38:39], 0
        s_cselect_b64 s[38:39], s[4:5], s[38:39]
        v_and_b32 v1, 31, v0
        v_lshrrev_b32 v2, 5, v0
        v_and_b32 v3, 15, v1
        v_lshrrev_b32 v4, 4, v1
        s_mov_b32 s14, ttmp9
        s_and_b32 s15, s14, s13
        s_lshr_b32 s16, s14, s12
        s_mul_i32 s17, s16, 32
        s_lshl_b32 s19, s15, 6
        // A shift of zero is row-major and anything else is a group stride with an offset
        // inside it, exactly as for the other resident products.
        s_mul_i32 s18, s10, 136
        s_lshl_b32 s18, s18, s25
        s_lshl_b32 s26, 136, s25
        s_lshl_b32 s27, 1, s25
        s_add_i32 s27, s27, -1
        // the last step of a row, which every later one is clamped to
        s_add_i32 s28, s10, -1
        // the magnitude field and the sign bit of both halves of a register
        s_mov_b32 s22, 0x0e000e00
        s_mov_b32 s23, 0x80008000
        // each token tile's activations: the lane-major tile at its own stride, one scalar
        // base a tile, so a group's loads share one address register
        s_mul_i32 s20, s10, 8192
        s_lshr_b32 s29, s19, 4
        s_mul_i32 s29, s29, s20
        s_add_u32 s60, s8, s29
        s_addc_u32 s61, s9, 0
        s_lshr_b32 s29, s19, 4
        s_add_u32 s29, s29, 1
        s_mul_i32 s29, s29, s20
        s_add_u32 s62, s8, s29
        s_addc_u32 s63, s9, 0
        s_lshr_b32 s29, s19, 4
        s_add_u32 s29, s29, 2
        s_mul_i32 s29, s29, s20
        s_add_u32 s64, s8, s29
        s_addc_u32 s65, s9, 0
        s_lshr_b32 s29, s19, 4
        s_add_u32 s29, s29, 3
        s_mul_i32 s29, s29, s20
        s_add_u32 s66, s8, s29
        s_addc_u32 s67, s9, 0
        v_and_b32 v201, 1, v2
        v_mul_u32_u24 v199, 16, v201
        v_add_u32 v199, s17, v199
        v_mov_b32 v200, s19
        // this lane's row's step zero, and its half of every group's codes after the scales
        v_lshlrev_b32 v202, 6, v4
        v_add_u32 v201, v199, v3
        v_lshrrev_b32 v203, s25, v201
        v_mul_lo_u32 v196, s18, v203
        v_and_b32 v203, s27, v201
        v_mul_u32_u24 v203, 136, v203
        v_add_u32 v196, v203, v196
        v_add_u32 v197, v202, v196
        // sixteen bytes a lane in each 512-byte matrix step of a token tile
        v_lshlrev_b32 v198, 4, v1
        v_mov_b32 v32, 0
        v_mov_b32 v64, 0
        v_mov_b32 v33, 0
        v_mov_b32 v65, 0
        v_mov_b32 v34, 0
        v_mov_b32 v66, 0
        v_mov_b32 v35, 0
        v_mov_b32 v67, 0
        v_mov_b32 v36, 0
        v_mov_b32 v68, 0
        v_mov_b32 v37, 0
        v_mov_b32 v69, 0
        v_mov_b32 v38, 0
        v_mov_b32 v70, 0
        v_mov_b32 v39, 0
        v_mov_b32 v71, 0
        v_mov_b32 v40, 0
        v_mov_b32 v72, 0
        v_mov_b32 v41, 0
        v_mov_b32 v73, 0
        v_mov_b32 v42, 0
        v_mov_b32 v74, 0
        v_mov_b32 v43, 0
        v_mov_b32 v75, 0
        v_mov_b32 v44, 0
        v_mov_b32 v76, 0
        v_mov_b32 v45, 0
        v_mov_b32 v77, 0
        v_mov_b32 v46, 0
        v_mov_b32 v78, 0
        v_mov_b32 v47, 0
        v_mov_b32 v79, 0
        v_mov_b32 v48, 0
        v_mov_b32 v80, 0
        v_mov_b32 v49, 0
        v_mov_b32 v81, 0
        v_mov_b32 v50, 0
        v_mov_b32 v82, 0
        v_mov_b32 v51, 0
        v_mov_b32 v83, 0
        v_mov_b32 v52, 0
        v_mov_b32 v84, 0
        v_mov_b32 v53, 0
        v_mov_b32 v85, 0
        v_mov_b32 v54, 0
        v_mov_b32 v86, 0
        v_mov_b32 v55, 0
        v_mov_b32 v87, 0
        v_mov_b32 v56, 0
        v_mov_b32 v88, 0
        v_mov_b32 v57, 0
        v_mov_b32 v89, 0
        v_mov_b32 v58, 0
        v_mov_b32 v90, 0
        v_mov_b32 v59, 0
        v_mov_b32 v91, 0
        v_mov_b32 v60, 0
        v_mov_b32 v92, 0
        v_mov_b32 v61, 0
        v_mov_b32 v93, 0
        v_mov_b32 v62, 0
        v_mov_b32 v94, 0
        v_mov_b32 v63, 0
        v_mov_b32 v95, 0
        // the prologue: W(0), then the activations of the first groups the ring holds
        s_mov_b32 s21, 0
        s_mov_b32 s31, 0
        s_min_u32 s29, s31, s28
        s_mul_i32 s29, s29, s26
        v_add_u32 v205, s29, v196
        v_add_u32 v206, s29, v197
        global_load_dwordx2 v[96:97], v205, s[6:7]
        global_load_dwordx4 v[98:101], v206, s[6:7] offset:8
        global_load_dwordx4 v[102:105], v206, s[6:7] offset:24
        global_load_dwordx4 v[106:109], v206, s[6:7] offset:40
        global_load_dwordx4 v[110:113], v206, s[6:7] offset:56
        s_mov_b32 s30, 0
        s_min_u32 s30, s30, s28
        s_lshl_b32 s30, s30, 13
        v_add_u32 v207, s30, v198
        global_load_dwordx4 v[132:135], v207, s[60:61] offset:0
        global_load_dwordx4 v[136:139], v207, s[62:63] offset:0
        global_load_dwordx4 v[140:143], v207, s[64:65] offset:0
        global_load_dwordx4 v[144:147], v207, s[66:67] offset:0
        s_mov_b32 s30, 0
        s_wait_alu 0xfffe
        s_min_u32 s30, s30, s28
        s_wait_alu 0xfffe
        s_lshl_b32 s30, s30, 13
        s_wait_alu 0xfffe
        v_add_u32 v207, s30, v198
        global_load_dwordx4 v[148:151], v207, s[60:61] offset:512
        global_load_dwordx4 v[152:155], v207, s[62:63] offset:512
        global_load_dwordx4 v[156:159], v207, s[64:65] offset:512
        global_load_dwordx4 v[160:163], v207, s[66:67] offset:512
        s_mov_b32 s30, 0
        s_wait_alu 0xfffe
        s_min_u32 s30, s30, s28
        s_wait_alu 0xfffe
        s_lshl_b32 s30, s30, 13
        s_wait_alu 0xfffe
        v_add_u32 v207, s30, v198
        global_load_dwordx4 v[164:167], v207, s[60:61] offset:1024
        global_load_dwordx4 v[168:171], v207, s[62:63] offset:1024
        global_load_dwordx4 v[172:175], v207, s[64:65] offset:1024
        global_load_dwordx4 v[176:179], v207, s[66:67] offset:1024
.Lsteps:
        // step s21 + 0, group 0: ask for the group 3 ahead and the next step's weights, then wait for this one
        s_add_u32 s30, s21, 0
        s_wait_alu 0xfffe
        s_min_u32 s30, s30, s28
        s_wait_alu 0xfffe
        s_lshl_b32 s30, s30, 13
        s_wait_alu 0xfffe
        v_add_u32 v207, s30, v198
        global_load_dwordx4 v[180:183], v207, s[60:61] offset:1536
        global_load_dwordx4 v[184:187], v207, s[62:63] offset:1536
        global_load_dwordx4 v[188:191], v207, s[64:65] offset:1536
        global_load_dwordx4 v[192:195], v207, s[66:67] offset:1536
        s_add_u32 s31, s21, 1
        s_wait_alu 0xfffe
        s_min_u32 s29, s31, s28
        s_wait_alu 0xfffe
        s_mul_i32 s29, s29, s26
        s_wait_alu 0xfffe
        v_add_u32 v205, s29, v196
        v_add_u32 v206, s29, v197
        global_load_dwordx2 v[114:115], v205, s[6:7]
        global_load_dwordx4 v[116:119], v206, s[6:7] offset:8
        global_load_dwordx4 v[120:123], v206, s[6:7] offset:24
        global_load_dwordx4 v[124:127], v206, s[6:7] offset:40
        global_load_dwordx4 v[128:131], v206, s[6:7] offset:56
        s_wait_loadcnt 0x11
        // a step past the row's last is asked for (clamped) and not summed
        s_add_u32 s29, s21, 0
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s29, s10
        s_cbranch_scc1 .Lskip0_0
        s_cmp_eq_u32 s29, s52
        s_cbranch_scc0 .Lbody0
        s_bitcmp1_b32 s51, 0
        s_cbranch_scc1 .Lodd0
        v_mov_b32 v64, v32
        v_mov_b32 v65, v33
        v_mov_b32 v66, v34
        v_mov_b32 v67, v35
        v_mov_b32 v68, v36
        v_mov_b32 v69, v37
        v_mov_b32 v70, v38
        v_mov_b32 v71, v39
        v_mov_b32 v72, v40
        v_mov_b32 v73, v41
        v_mov_b32 v74, v42
        v_mov_b32 v75, v43
        v_mov_b32 v76, v44
        v_mov_b32 v77, v45
        v_mov_b32 v78, v46
        v_mov_b32 v79, v47
        v_mov_b32 v80, v48
        v_mov_b32 v81, v49
        v_mov_b32 v82, v50
        v_mov_b32 v83, v51
        v_mov_b32 v84, v52
        v_mov_b32 v85, v53
        v_mov_b32 v86, v54
        v_mov_b32 v87, v55
        v_mov_b32 v88, v56
        v_mov_b32 v89, v57
        v_mov_b32 v90, v58
        v_mov_b32 v91, v59
        v_mov_b32 v92, v60
        v_mov_b32 v93, v61
        v_mov_b32 v94, v62
        v_mov_b32 v95, v63
        s_branch .Lkept0
.Lodd0:
        v_add_f32 v32, v64, v32
        v_add_f32 v33, v65, v33
        v_add_f32 v34, v66, v34
        v_add_f32 v35, v67, v35
        v_add_f32 v36, v68, v36
        v_add_f32 v37, v69, v37
        v_add_f32 v38, v70, v38
        v_add_f32 v39, v71, v39
        v_add_f32 v40, v72, v40
        v_add_f32 v41, v73, v41
        v_add_f32 v42, v74, v42
        v_add_f32 v43, v75, v43
        v_add_f32 v44, v76, v44
        v_add_f32 v45, v77, v45
        v_add_f32 v46, v78, v46
        v_add_f32 v47, v79, v47
        v_add_f32 v48, v80, v48
        v_add_f32 v49, v81, v49
        v_add_f32 v50, v82, v50
        v_add_f32 v51, v83, v51
        v_add_f32 v52, v84, v52
        v_add_f32 v53, v85, v53
        v_add_f32 v54, v86, v54
        v_add_f32 v55, v87, v55
        v_add_f32 v56, v88, v56
        v_add_f32 v57, v89, v57
        v_add_f32 v58, v90, v58
        v_add_f32 v59, v91, v59
        v_add_f32 v60, v92, v60
        v_add_f32 v61, v93, v61
        v_add_f32 v62, v94, v62
        v_add_f32 v63, v95, v63
        s_cmp_eq_u32 s51, 1
        s_cbranch_scc1 .Lone0
        s_cmp_eq_u32 s51, 3
        s_cbranch_scc1 .Ltwo0
        v_lshlrev_b32 v203, 3, v4
        v_add_u32 v202, v199, v203
        v_add_u32 v201, v200, v3
        v_mul_lo_u32 v201, s11, v201
        v_add_u32 v201, v202, v201
        v_lshlrev_b32 v201, 2, v201
        global_store_dwordx4 v201, v[32:35], s[38:39]
        global_store_dwordx4 v201, v[36:39], s[38:39] offset:16
        v_add_u32 v201, v200, v3
        v_add_u32 v201, 16, v201
        v_mul_lo_u32 v201, s11, v201
        v_add_u32 v201, v202, v201
        v_lshlrev_b32 v201, 2, v201
        global_store_dwordx4 v201, v[40:43], s[38:39]
        global_store_dwordx4 v201, v[44:47], s[38:39] offset:16
        v_add_u32 v201, v200, v3
        v_add_u32 v201, 32, v201
        v_mul_lo_u32 v201, s11, v201
        v_add_u32 v201, v202, v201
        v_lshlrev_b32 v201, 2, v201
        global_store_dwordx4 v201, v[48:51], s[38:39]
        global_store_dwordx4 v201, v[52:55], s[38:39] offset:16
        v_add_u32 v201, v200, v3
        v_add_u32 v201, 48, v201
        v_mul_lo_u32 v201, s11, v201
        v_add_u32 v201, v202, v201
        v_lshlrev_b32 v201, 2, v201
        global_store_dwordx4 v201, v[56:59], s[38:39]
        global_store_dwordx4 v201, v[60:63], s[38:39] offset:16
        s_branch .Lkept0
.Lone0:
        v_lshlrev_b32 v203, 3, v4
        v_add_u32 v202, v199, v203
        v_add_u32 v201, v200, v3
        v_mul_lo_u32 v201, s11, v201
        v_add_u32 v201, v202, v201
        v_lshlrev_b32 v201, 2, v201
        global_store_dwordx4 v201, v[32:35], s[56:57]
        global_store_dwordx4 v201, v[36:39], s[56:57] offset:16
        v_add_u32 v201, v200, v3
        v_add_u32 v201, 16, v201
        v_mul_lo_u32 v201, s11, v201
        v_add_u32 v201, v202, v201
        v_lshlrev_b32 v201, 2, v201
        global_store_dwordx4 v201, v[40:43], s[56:57]
        global_store_dwordx4 v201, v[44:47], s[56:57] offset:16
        v_add_u32 v201, v200, v3
        v_add_u32 v201, 32, v201
        v_mul_lo_u32 v201, s11, v201
        v_add_u32 v201, v202, v201
        v_lshlrev_b32 v201, 2, v201
        global_store_dwordx4 v201, v[48:51], s[56:57]
        global_store_dwordx4 v201, v[52:55], s[56:57] offset:16
        v_add_u32 v201, v200, v3
        v_add_u32 v201, 48, v201
        v_mul_lo_u32 v201, s11, v201
        v_add_u32 v201, v202, v201
        v_lshlrev_b32 v201, 2, v201
        global_store_dwordx4 v201, v[56:59], s[56:57]
        global_store_dwordx4 v201, v[60:63], s[56:57] offset:16
        s_branch .Lkept0
.Ltwo0:
        v_lshlrev_b32 v203, 3, v4
        v_add_u32 v202, v199, v203
        v_add_u32 v201, v200, v3
        v_mul_lo_u32 v201, s11, v201
        v_add_u32 v201, v202, v201
        v_lshlrev_b32 v201, 2, v201
        global_store_dwordx4 v201, v[32:35], s[58:59]
        global_store_dwordx4 v201, v[36:39], s[58:59] offset:16
        v_add_u32 v201, v200, v3
        v_add_u32 v201, 16, v201
        v_mul_lo_u32 v201, s11, v201
        v_add_u32 v201, v202, v201
        v_lshlrev_b32 v201, 2, v201
        global_store_dwordx4 v201, v[40:43], s[58:59]
        global_store_dwordx4 v201, v[44:47], s[58:59] offset:16
        v_add_u32 v201, v200, v3
        v_add_u32 v201, 32, v201
        v_mul_lo_u32 v201, s11, v201
        v_add_u32 v201, v202, v201
        v_lshlrev_b32 v201, 2, v201
        global_store_dwordx4 v201, v[48:51], s[58:59]
        global_store_dwordx4 v201, v[52:55], s[58:59] offset:16
        v_add_u32 v201, v200, v3
        v_add_u32 v201, 48, v201
        v_mul_lo_u32 v201, s11, v201
        v_add_u32 v201, v202, v201
        v_lshlrev_b32 v201, 2, v201
        global_store_dwordx4 v201, v[56:59], s[58:59]
        global_store_dwordx4 v201, v[60:63], s[58:59] offset:16
.Lkept0:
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
        s_add_u32 s51, s51, 1
        s_lshr_b32 s53, s49, s51
        s_and_b32 s53, 1, s53
        s_add_u32 s52, s52, s48
        s_add_u32 s52, s52, s53
.Lbody0:
        // byte e of a scale is the single e << 23, then times 2^14, then half precision
        v_bfe_u32 v16, v96, 0, 8
        v_bfe_u32 v17, v96, 8, 8
        v_bfe_u32 v18, v96, 16, 8
        v_bfe_u32 v19, v96, 24, 8
        v_bfe_u32 v20, v97, 0, 8
        v_bfe_u32 v21, v97, 8, 8
        v_bfe_u32 v22, v97, 16, 8
        v_bfe_u32 v23, v97, 24, 8
        v_lshlrev_b32 v16, 23, v16
        v_lshlrev_b32 v17, 23, v17
        v_lshlrev_b32 v18, 23, v18
        v_lshlrev_b32 v19, 23, v19
        v_lshlrev_b32 v20, 23, v20
        v_lshlrev_b32 v21, 23, v21
        v_lshlrev_b32 v22, 23, v22
        v_lshlrev_b32 v23, 23, v23
        v_mul_f32 v16, s24, v16
        v_mul_f32 v17, s24, v17
        v_mul_f32 v18, s24, v18
        v_mul_f32 v19, s24, v19
        v_mul_f32 v20, s24, v20
        v_mul_f32 v21, s24, v21
        v_mul_f32 v22, s24, v22
        v_mul_f32 v23, s24, v23
        v_cvt_f16_f32 v16, v16
        v_cvt_f16_f32 v17, v17
        v_cvt_f16_f32 v18, v18
        v_cvt_f16_f32 v19, v19
        v_cvt_f16_f32 v20, v20
        v_cvt_f16_f32 v21, v21
        v_cvt_f16_f32 v22, v22
        v_cvt_f16_f32 v23, v23
        v_lshlrev_b32 v24, 9, v98
        v_lshlrev_b32 v26, 1, v98
        v_lshlrev_b32 v28, 5, v98
        v_lshrrev_b32 v30, 3, v98
        v_lshlrev_b32 v25, 12, v98
        v_lshlrev_b32 v27, 4, v98
        v_lshlrev_b32 v29, 8, v98
        v_and_b32 v25, s23, v25
        v_and_b32 v27, s23, v27
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v98
        v_and_or_b32 v8, v24, s22, v25
        v_and_or_b32 v9, v26, s22, v27
        v_and_or_b32 v10, v28, s22, v29
        v_and_or_b32 v11, v30, s22, v31
        v_pk_mul_f16 v8, v8, v16 op_sel_hi:[1,0]
        v_pk_mul_f16 v9, v9, v16 op_sel_hi:[1,0]
        v_pk_mul_f16 v10, v10, v16 op_sel_hi:[1,0]
        v_pk_mul_f16 v11, v11, v16 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[32:39], v[8:11], v[132:135], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[8:11], v[136:139], v[40:47]
        v_wmma_f32_16x16x16_f16 v[48:55], v[8:11], v[140:143], v[48:55]
        v_wmma_f32_16x16x16_f16 v[56:63], v[8:11], v[144:147], v[56:63]
        v_lshlrev_b32 v24, 9, v99
        v_lshlrev_b32 v26, 1, v99
        v_lshlrev_b32 v28, 5, v99
        v_lshrrev_b32 v30, 3, v99
        v_lshlrev_b32 v25, 12, v99
        v_lshlrev_b32 v27, 4, v99
        v_lshlrev_b32 v29, 8, v99
        v_and_b32 v25, s23, v25
        v_and_b32 v27, s23, v27
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v99
        v_and_or_b32 v12, v24, s22, v25
        v_and_or_b32 v13, v26, s22, v27
        v_and_or_b32 v14, v28, s22, v29
        v_and_or_b32 v15, v30, s22, v31
        v_pk_mul_f16 v12, v12, v16 op_sel_hi:[1,0]
        v_pk_mul_f16 v13, v13, v16 op_sel_hi:[1,0]
        v_pk_mul_f16 v14, v14, v16 op_sel_hi:[1,0]
        v_pk_mul_f16 v15, v15, v16 op_sel_hi:[1,0]
.Lskip0_0:
        // step s21 + 0, group 1: ask for the group 3 ahead, then wait for this one
        s_add_u32 s30, s21, 0
        s_wait_alu 0xfffe
        s_min_u32 s30, s30, s28
        s_wait_alu 0xfffe
        s_lshl_b32 s30, s30, 13
        s_wait_alu 0xfffe
        v_add_u32 v207, s30, v198
        global_load_dwordx4 v[132:135], v207, s[60:61] offset:2048
        global_load_dwordx4 v[136:139], v207, s[62:63] offset:2048
        global_load_dwordx4 v[140:143], v207, s[64:65] offset:2048
        global_load_dwordx4 v[144:147], v207, s[66:67] offset:2048
        s_wait_loadcnt 0x11
        // a step past the row's last is asked for (clamped) and not summed
        s_add_u32 s29, s21, 0
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s29, s10
        s_cbranch_scc1 .Lskip0_1
        v_wmma_f32_16x16x16_f16 v[32:39], v[12:15], v[148:151], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[12:15], v[152:155], v[40:47]
        v_wmma_f32_16x16x16_f16 v[48:55], v[12:15], v[156:159], v[48:55]
        v_wmma_f32_16x16x16_f16 v[56:63], v[12:15], v[160:163], v[56:63]
        v_lshlrev_b32 v24, 9, v100
        v_lshlrev_b32 v26, 1, v100
        v_lshlrev_b32 v28, 5, v100
        v_lshrrev_b32 v30, 3, v100
        v_lshlrev_b32 v25, 12, v100
        v_lshlrev_b32 v27, 4, v100
        v_lshlrev_b32 v29, 8, v100
        v_and_b32 v25, s23, v25
        v_and_b32 v27, s23, v27
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v100
        v_and_or_b32 v8, v24, s22, v25
        v_and_or_b32 v9, v26, s22, v27
        v_and_or_b32 v10, v28, s22, v29
        v_and_or_b32 v11, v30, s22, v31
        v_pk_mul_f16 v8, v8, v17 op_sel_hi:[1,0]
        v_pk_mul_f16 v9, v9, v17 op_sel_hi:[1,0]
        v_pk_mul_f16 v10, v10, v17 op_sel_hi:[1,0]
        v_pk_mul_f16 v11, v11, v17 op_sel_hi:[1,0]
.Lskip0_1:
        // step s21 + 0, group 2: ask for the group 3 ahead, then wait for this one
        s_add_u32 s30, s21, 0
        s_wait_alu 0xfffe
        s_min_u32 s30, s30, s28
        s_wait_alu 0xfffe
        s_lshl_b32 s30, s30, 13
        s_wait_alu 0xfffe
        v_add_u32 v207, s30, v198
        global_load_dwordx4 v[148:151], v207, s[60:61] offset:2560
        global_load_dwordx4 v[152:155], v207, s[62:63] offset:2560
        global_load_dwordx4 v[156:159], v207, s[64:65] offset:2560
        global_load_dwordx4 v[160:163], v207, s[66:67] offset:2560
        s_wait_loadcnt 0x11
        // a step past the row's last is asked for (clamped) and not summed
        s_add_u32 s29, s21, 0
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s29, s10
        s_cbranch_scc1 .Lskip0_2
        v_wmma_f32_16x16x16_f16 v[32:39], v[8:11], v[164:167], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[8:11], v[168:171], v[40:47]
        v_wmma_f32_16x16x16_f16 v[48:55], v[8:11], v[172:175], v[48:55]
        v_wmma_f32_16x16x16_f16 v[56:63], v[8:11], v[176:179], v[56:63]
        v_lshlrev_b32 v24, 9, v101
        v_lshlrev_b32 v26, 1, v101
        v_lshlrev_b32 v28, 5, v101
        v_lshrrev_b32 v30, 3, v101
        v_lshlrev_b32 v25, 12, v101
        v_lshlrev_b32 v27, 4, v101
        v_lshlrev_b32 v29, 8, v101
        v_and_b32 v25, s23, v25
        v_and_b32 v27, s23, v27
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v101
        v_and_or_b32 v12, v24, s22, v25
        v_and_or_b32 v13, v26, s22, v27
        v_and_or_b32 v14, v28, s22, v29
        v_and_or_b32 v15, v30, s22, v31
        v_pk_mul_f16 v12, v12, v17 op_sel_hi:[1,0]
        v_pk_mul_f16 v13, v13, v17 op_sel_hi:[1,0]
        v_pk_mul_f16 v14, v14, v17 op_sel_hi:[1,0]
        v_pk_mul_f16 v15, v15, v17 op_sel_hi:[1,0]
.Lskip0_2:
        // step s21 + 0, group 3: ask for the group 3 ahead, then wait for this one
        s_add_u32 s30, s21, 0
        s_wait_alu 0xfffe
        s_min_u32 s30, s30, s28
        s_wait_alu 0xfffe
        s_lshl_b32 s30, s30, 13
        s_wait_alu 0xfffe
        v_add_u32 v207, s30, v198
        global_load_dwordx4 v[164:167], v207, s[60:61] offset:3072
        global_load_dwordx4 v[168:171], v207, s[62:63] offset:3072
        global_load_dwordx4 v[172:175], v207, s[64:65] offset:3072
        global_load_dwordx4 v[176:179], v207, s[66:67] offset:3072
        s_wait_loadcnt 0x11
        // a step past the row's last is asked for (clamped) and not summed
        s_add_u32 s29, s21, 0
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s29, s10
        s_cbranch_scc1 .Lskip0_3
        v_wmma_f32_16x16x16_f16 v[32:39], v[12:15], v[180:183], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[12:15], v[184:187], v[40:47]
        v_wmma_f32_16x16x16_f16 v[48:55], v[12:15], v[188:191], v[48:55]
        v_wmma_f32_16x16x16_f16 v[56:63], v[12:15], v[192:195], v[56:63]
        v_lshlrev_b32 v24, 9, v102
        v_lshlrev_b32 v26, 1, v102
        v_lshlrev_b32 v28, 5, v102
        v_lshrrev_b32 v30, 3, v102
        v_lshlrev_b32 v25, 12, v102
        v_lshlrev_b32 v27, 4, v102
        v_lshlrev_b32 v29, 8, v102
        v_and_b32 v25, s23, v25
        v_and_b32 v27, s23, v27
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v102
        v_and_or_b32 v8, v24, s22, v25
        v_and_or_b32 v9, v26, s22, v27
        v_and_or_b32 v10, v28, s22, v29
        v_and_or_b32 v11, v30, s22, v31
        v_pk_mul_f16 v8, v8, v18 op_sel_hi:[1,0]
        v_pk_mul_f16 v9, v9, v18 op_sel_hi:[1,0]
        v_pk_mul_f16 v10, v10, v18 op_sel_hi:[1,0]
        v_pk_mul_f16 v11, v11, v18 op_sel_hi:[1,0]
.Lskip0_3:
        // step s21 + 0, group 4: ask for the group 3 ahead, then wait for this one
        s_add_u32 s30, s21, 0
        s_wait_alu 0xfffe
        s_min_u32 s30, s30, s28
        s_wait_alu 0xfffe
        s_lshl_b32 s30, s30, 13
        s_wait_alu 0xfffe
        v_add_u32 v207, s30, v198
        global_load_dwordx4 v[180:183], v207, s[60:61] offset:3584
        global_load_dwordx4 v[184:187], v207, s[62:63] offset:3584
        global_load_dwordx4 v[188:191], v207, s[64:65] offset:3584
        global_load_dwordx4 v[192:195], v207, s[66:67] offset:3584
        s_wait_loadcnt 0xc
        // a step past the row's last is asked for (clamped) and not summed
        s_add_u32 s29, s21, 0
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s29, s10
        s_cbranch_scc1 .Lskip0_4
        v_wmma_f32_16x16x16_f16 v[32:39], v[8:11], v[132:135], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[8:11], v[136:139], v[40:47]
        v_wmma_f32_16x16x16_f16 v[48:55], v[8:11], v[140:143], v[48:55]
        v_wmma_f32_16x16x16_f16 v[56:63], v[8:11], v[144:147], v[56:63]
        v_lshlrev_b32 v24, 9, v103
        v_lshlrev_b32 v26, 1, v103
        v_lshlrev_b32 v28, 5, v103
        v_lshrrev_b32 v30, 3, v103
        v_lshlrev_b32 v25, 12, v103
        v_lshlrev_b32 v27, 4, v103
        v_lshlrev_b32 v29, 8, v103
        v_and_b32 v25, s23, v25
        v_and_b32 v27, s23, v27
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v103
        v_and_or_b32 v12, v24, s22, v25
        v_and_or_b32 v13, v26, s22, v27
        v_and_or_b32 v14, v28, s22, v29
        v_and_or_b32 v15, v30, s22, v31
        v_pk_mul_f16 v12, v12, v18 op_sel_hi:[1,0]
        v_pk_mul_f16 v13, v13, v18 op_sel_hi:[1,0]
        v_pk_mul_f16 v14, v14, v18 op_sel_hi:[1,0]
        v_pk_mul_f16 v15, v15, v18 op_sel_hi:[1,0]
.Lskip0_4:
        // step s21 + 0, group 5: ask for the group 3 ahead, then wait for this one
        s_add_u32 s30, s21, 0
        s_wait_alu 0xfffe
        s_min_u32 s30, s30, s28
        s_wait_alu 0xfffe
        s_lshl_b32 s30, s30, 13
        s_wait_alu 0xfffe
        v_add_u32 v207, s30, v198
        global_load_dwordx4 v[132:135], v207, s[60:61] offset:4096
        global_load_dwordx4 v[136:139], v207, s[62:63] offset:4096
        global_load_dwordx4 v[140:143], v207, s[64:65] offset:4096
        global_load_dwordx4 v[144:147], v207, s[66:67] offset:4096
        s_wait_loadcnt 0xc
        // a step past the row's last is asked for (clamped) and not summed
        s_add_u32 s29, s21, 0
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s29, s10
        s_cbranch_scc1 .Lskip0_5
        v_wmma_f32_16x16x16_f16 v[32:39], v[12:15], v[148:151], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[12:15], v[152:155], v[40:47]
        v_wmma_f32_16x16x16_f16 v[48:55], v[12:15], v[156:159], v[48:55]
        v_wmma_f32_16x16x16_f16 v[56:63], v[12:15], v[160:163], v[56:63]
        v_lshlrev_b32 v24, 9, v104
        v_lshlrev_b32 v26, 1, v104
        v_lshlrev_b32 v28, 5, v104
        v_lshrrev_b32 v30, 3, v104
        v_lshlrev_b32 v25, 12, v104
        v_lshlrev_b32 v27, 4, v104
        v_lshlrev_b32 v29, 8, v104
        v_and_b32 v25, s23, v25
        v_and_b32 v27, s23, v27
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v104
        v_and_or_b32 v8, v24, s22, v25
        v_and_or_b32 v9, v26, s22, v27
        v_and_or_b32 v10, v28, s22, v29
        v_and_or_b32 v11, v30, s22, v31
        v_pk_mul_f16 v8, v8, v19 op_sel_hi:[1,0]
        v_pk_mul_f16 v9, v9, v19 op_sel_hi:[1,0]
        v_pk_mul_f16 v10, v10, v19 op_sel_hi:[1,0]
        v_pk_mul_f16 v11, v11, v19 op_sel_hi:[1,0]
.Lskip0_5:
        // step s21 + 0, group 6: ask for the group 3 ahead, then wait for this one
        s_add_u32 s30, s21, 0
        s_wait_alu 0xfffe
        s_min_u32 s30, s30, s28
        s_wait_alu 0xfffe
        s_lshl_b32 s30, s30, 13
        s_wait_alu 0xfffe
        v_add_u32 v207, s30, v198
        global_load_dwordx4 v[148:151], v207, s[60:61] offset:4608
        global_load_dwordx4 v[152:155], v207, s[62:63] offset:4608
        global_load_dwordx4 v[156:159], v207, s[64:65] offset:4608
        global_load_dwordx4 v[160:163], v207, s[66:67] offset:4608
        s_wait_loadcnt 0xc
        // a step past the row's last is asked for (clamped) and not summed
        s_add_u32 s29, s21, 0
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s29, s10
        s_cbranch_scc1 .Lskip0_6
        v_wmma_f32_16x16x16_f16 v[32:39], v[8:11], v[164:167], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[8:11], v[168:171], v[40:47]
        v_wmma_f32_16x16x16_f16 v[48:55], v[8:11], v[172:175], v[48:55]
        v_wmma_f32_16x16x16_f16 v[56:63], v[8:11], v[176:179], v[56:63]
        v_lshlrev_b32 v24, 9, v105
        v_lshlrev_b32 v26, 1, v105
        v_lshlrev_b32 v28, 5, v105
        v_lshrrev_b32 v30, 3, v105
        v_lshlrev_b32 v25, 12, v105
        v_lshlrev_b32 v27, 4, v105
        v_lshlrev_b32 v29, 8, v105
        v_and_b32 v25, s23, v25
        v_and_b32 v27, s23, v27
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v105
        v_and_or_b32 v12, v24, s22, v25
        v_and_or_b32 v13, v26, s22, v27
        v_and_or_b32 v14, v28, s22, v29
        v_and_or_b32 v15, v30, s22, v31
        v_pk_mul_f16 v12, v12, v19 op_sel_hi:[1,0]
        v_pk_mul_f16 v13, v13, v19 op_sel_hi:[1,0]
        v_pk_mul_f16 v14, v14, v19 op_sel_hi:[1,0]
        v_pk_mul_f16 v15, v15, v19 op_sel_hi:[1,0]
.Lskip0_6:
        // step s21 + 0, group 7: ask for the group 3 ahead, then wait for this one
        s_add_u32 s30, s21, 0
        s_wait_alu 0xfffe
        s_min_u32 s30, s30, s28
        s_wait_alu 0xfffe
        s_lshl_b32 s30, s30, 13
        s_wait_alu 0xfffe
        v_add_u32 v207, s30, v198
        global_load_dwordx4 v[164:167], v207, s[60:61] offset:5120
        global_load_dwordx4 v[168:171], v207, s[62:63] offset:5120
        global_load_dwordx4 v[172:175], v207, s[64:65] offset:5120
        global_load_dwordx4 v[176:179], v207, s[66:67] offset:5120
        s_wait_loadcnt 0xc
        // a step past the row's last is asked for (clamped) and not summed
        s_add_u32 s29, s21, 0
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s29, s10
        s_cbranch_scc1 .Lskip0_7
        v_wmma_f32_16x16x16_f16 v[32:39], v[12:15], v[180:183], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[12:15], v[184:187], v[40:47]
        v_wmma_f32_16x16x16_f16 v[48:55], v[12:15], v[188:191], v[48:55]
        v_wmma_f32_16x16x16_f16 v[56:63], v[12:15], v[192:195], v[56:63]
        v_lshlrev_b32 v24, 9, v106
        v_lshlrev_b32 v26, 1, v106
        v_lshlrev_b32 v28, 5, v106
        v_lshrrev_b32 v30, 3, v106
        v_lshlrev_b32 v25, 12, v106
        v_lshlrev_b32 v27, 4, v106
        v_lshlrev_b32 v29, 8, v106
        v_and_b32 v25, s23, v25
        v_and_b32 v27, s23, v27
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v106
        v_and_or_b32 v8, v24, s22, v25
        v_and_or_b32 v9, v26, s22, v27
        v_and_or_b32 v10, v28, s22, v29
        v_and_or_b32 v11, v30, s22, v31
        v_pk_mul_f16 v8, v8, v20 op_sel_hi:[1,0]
        v_pk_mul_f16 v9, v9, v20 op_sel_hi:[1,0]
        v_pk_mul_f16 v10, v10, v20 op_sel_hi:[1,0]
        v_pk_mul_f16 v11, v11, v20 op_sel_hi:[1,0]
.Lskip0_7:
        // step s21 + 0, group 8: ask for the group 3 ahead, then wait for this one
        s_add_u32 s30, s21, 0
        s_wait_alu 0xfffe
        s_min_u32 s30, s30, s28
        s_wait_alu 0xfffe
        s_lshl_b32 s30, s30, 13
        s_wait_alu 0xfffe
        v_add_u32 v207, s30, v198
        global_load_dwordx4 v[180:183], v207, s[60:61] offset:5632
        global_load_dwordx4 v[184:187], v207, s[62:63] offset:5632
        global_load_dwordx4 v[188:191], v207, s[64:65] offset:5632
        global_load_dwordx4 v[192:195], v207, s[66:67] offset:5632
        s_wait_loadcnt 0xc
        // a step past the row's last is asked for (clamped) and not summed
        s_add_u32 s29, s21, 0
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s29, s10
        s_cbranch_scc1 .Lskip0_8
        v_wmma_f32_16x16x16_f16 v[32:39], v[8:11], v[132:135], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[8:11], v[136:139], v[40:47]
        v_wmma_f32_16x16x16_f16 v[48:55], v[8:11], v[140:143], v[48:55]
        v_wmma_f32_16x16x16_f16 v[56:63], v[8:11], v[144:147], v[56:63]
        v_lshlrev_b32 v24, 9, v107
        v_lshlrev_b32 v26, 1, v107
        v_lshlrev_b32 v28, 5, v107
        v_lshrrev_b32 v30, 3, v107
        v_lshlrev_b32 v25, 12, v107
        v_lshlrev_b32 v27, 4, v107
        v_lshlrev_b32 v29, 8, v107
        v_and_b32 v25, s23, v25
        v_and_b32 v27, s23, v27
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v107
        v_and_or_b32 v12, v24, s22, v25
        v_and_or_b32 v13, v26, s22, v27
        v_and_or_b32 v14, v28, s22, v29
        v_and_or_b32 v15, v30, s22, v31
        v_pk_mul_f16 v12, v12, v20 op_sel_hi:[1,0]
        v_pk_mul_f16 v13, v13, v20 op_sel_hi:[1,0]
        v_pk_mul_f16 v14, v14, v20 op_sel_hi:[1,0]
        v_pk_mul_f16 v15, v15, v20 op_sel_hi:[1,0]
.Lskip0_8:
        // step s21 + 0, group 9: ask for the group 3 ahead, then wait for this one
        s_add_u32 s30, s21, 0
        s_wait_alu 0xfffe
        s_min_u32 s30, s30, s28
        s_wait_alu 0xfffe
        s_lshl_b32 s30, s30, 13
        s_wait_alu 0xfffe
        v_add_u32 v207, s30, v198
        global_load_dwordx4 v[132:135], v207, s[60:61] offset:6144
        global_load_dwordx4 v[136:139], v207, s[62:63] offset:6144
        global_load_dwordx4 v[140:143], v207, s[64:65] offset:6144
        global_load_dwordx4 v[144:147], v207, s[66:67] offset:6144
        s_wait_loadcnt 0xc
        // a step past the row's last is asked for (clamped) and not summed
        s_add_u32 s29, s21, 0
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s29, s10
        s_cbranch_scc1 .Lskip0_9
        v_wmma_f32_16x16x16_f16 v[32:39], v[12:15], v[148:151], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[12:15], v[152:155], v[40:47]
        v_wmma_f32_16x16x16_f16 v[48:55], v[12:15], v[156:159], v[48:55]
        v_wmma_f32_16x16x16_f16 v[56:63], v[12:15], v[160:163], v[56:63]
        v_lshlrev_b32 v24, 9, v108
        v_lshlrev_b32 v26, 1, v108
        v_lshlrev_b32 v28, 5, v108
        v_lshrrev_b32 v30, 3, v108
        v_lshlrev_b32 v25, 12, v108
        v_lshlrev_b32 v27, 4, v108
        v_lshlrev_b32 v29, 8, v108
        v_and_b32 v25, s23, v25
        v_and_b32 v27, s23, v27
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v108
        v_and_or_b32 v8, v24, s22, v25
        v_and_or_b32 v9, v26, s22, v27
        v_and_or_b32 v10, v28, s22, v29
        v_and_or_b32 v11, v30, s22, v31
        v_pk_mul_f16 v8, v8, v21 op_sel_hi:[1,0]
        v_pk_mul_f16 v9, v9, v21 op_sel_hi:[1,0]
        v_pk_mul_f16 v10, v10, v21 op_sel_hi:[1,0]
        v_pk_mul_f16 v11, v11, v21 op_sel_hi:[1,0]
.Lskip0_9:
        // step s21 + 0, group 10: ask for the group 3 ahead, then wait for this one
        s_add_u32 s30, s21, 0
        s_wait_alu 0xfffe
        s_min_u32 s30, s30, s28
        s_wait_alu 0xfffe
        s_lshl_b32 s30, s30, 13
        s_wait_alu 0xfffe
        v_add_u32 v207, s30, v198
        global_load_dwordx4 v[148:151], v207, s[60:61] offset:6656
        global_load_dwordx4 v[152:155], v207, s[62:63] offset:6656
        global_load_dwordx4 v[156:159], v207, s[64:65] offset:6656
        global_load_dwordx4 v[160:163], v207, s[66:67] offset:6656
        s_wait_loadcnt 0xc
        // a step past the row's last is asked for (clamped) and not summed
        s_add_u32 s29, s21, 0
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s29, s10
        s_cbranch_scc1 .Lskip0_10
        v_wmma_f32_16x16x16_f16 v[32:39], v[8:11], v[164:167], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[8:11], v[168:171], v[40:47]
        v_wmma_f32_16x16x16_f16 v[48:55], v[8:11], v[172:175], v[48:55]
        v_wmma_f32_16x16x16_f16 v[56:63], v[8:11], v[176:179], v[56:63]
        v_lshlrev_b32 v24, 9, v109
        v_lshlrev_b32 v26, 1, v109
        v_lshlrev_b32 v28, 5, v109
        v_lshrrev_b32 v30, 3, v109
        v_lshlrev_b32 v25, 12, v109
        v_lshlrev_b32 v27, 4, v109
        v_lshlrev_b32 v29, 8, v109
        v_and_b32 v25, s23, v25
        v_and_b32 v27, s23, v27
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v109
        v_and_or_b32 v12, v24, s22, v25
        v_and_or_b32 v13, v26, s22, v27
        v_and_or_b32 v14, v28, s22, v29
        v_and_or_b32 v15, v30, s22, v31
        v_pk_mul_f16 v12, v12, v21 op_sel_hi:[1,0]
        v_pk_mul_f16 v13, v13, v21 op_sel_hi:[1,0]
        v_pk_mul_f16 v14, v14, v21 op_sel_hi:[1,0]
        v_pk_mul_f16 v15, v15, v21 op_sel_hi:[1,0]
.Lskip0_10:
        // step s21 + 0, group 11: ask for the group 3 ahead, then wait for this one
        s_add_u32 s30, s21, 0
        s_wait_alu 0xfffe
        s_min_u32 s30, s30, s28
        s_wait_alu 0xfffe
        s_lshl_b32 s30, s30, 13
        s_wait_alu 0xfffe
        v_add_u32 v207, s30, v198
        global_load_dwordx4 v[164:167], v207, s[60:61] offset:7168
        global_load_dwordx4 v[168:171], v207, s[62:63] offset:7168
        global_load_dwordx4 v[172:175], v207, s[64:65] offset:7168
        global_load_dwordx4 v[176:179], v207, s[66:67] offset:7168
        s_wait_loadcnt 0xc
        // a step past the row's last is asked for (clamped) and not summed
        s_add_u32 s29, s21, 0
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s29, s10
        s_cbranch_scc1 .Lskip0_11
        v_wmma_f32_16x16x16_f16 v[32:39], v[12:15], v[180:183], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[12:15], v[184:187], v[40:47]
        v_wmma_f32_16x16x16_f16 v[48:55], v[12:15], v[188:191], v[48:55]
        v_wmma_f32_16x16x16_f16 v[56:63], v[12:15], v[192:195], v[56:63]
        v_lshlrev_b32 v24, 9, v110
        v_lshlrev_b32 v26, 1, v110
        v_lshlrev_b32 v28, 5, v110
        v_lshrrev_b32 v30, 3, v110
        v_lshlrev_b32 v25, 12, v110
        v_lshlrev_b32 v27, 4, v110
        v_lshlrev_b32 v29, 8, v110
        v_and_b32 v25, s23, v25
        v_and_b32 v27, s23, v27
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v110
        v_and_or_b32 v8, v24, s22, v25
        v_and_or_b32 v9, v26, s22, v27
        v_and_or_b32 v10, v28, s22, v29
        v_and_or_b32 v11, v30, s22, v31
        v_pk_mul_f16 v8, v8, v22 op_sel_hi:[1,0]
        v_pk_mul_f16 v9, v9, v22 op_sel_hi:[1,0]
        v_pk_mul_f16 v10, v10, v22 op_sel_hi:[1,0]
        v_pk_mul_f16 v11, v11, v22 op_sel_hi:[1,0]
.Lskip0_11:
        // step s21 + 0, group 12: ask for the group 3 ahead, then wait for this one
        s_add_u32 s30, s21, 0
        s_wait_alu 0xfffe
        s_min_u32 s30, s30, s28
        s_wait_alu 0xfffe
        s_lshl_b32 s30, s30, 13
        s_wait_alu 0xfffe
        v_add_u32 v207, s30, v198
        global_load_dwordx4 v[180:183], v207, s[60:61] offset:7680
        global_load_dwordx4 v[184:187], v207, s[62:63] offset:7680
        global_load_dwordx4 v[188:191], v207, s[64:65] offset:7680
        global_load_dwordx4 v[192:195], v207, s[66:67] offset:7680
        s_wait_loadcnt 0xc
        // a step past the row's last is asked for (clamped) and not summed
        s_add_u32 s29, s21, 0
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s29, s10
        s_cbranch_scc1 .Lskip0_12
        v_wmma_f32_16x16x16_f16 v[32:39], v[8:11], v[132:135], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[8:11], v[136:139], v[40:47]
        v_wmma_f32_16x16x16_f16 v[48:55], v[8:11], v[140:143], v[48:55]
        v_wmma_f32_16x16x16_f16 v[56:63], v[8:11], v[144:147], v[56:63]
        v_lshlrev_b32 v24, 9, v111
        v_lshlrev_b32 v26, 1, v111
        v_lshlrev_b32 v28, 5, v111
        v_lshrrev_b32 v30, 3, v111
        v_lshlrev_b32 v25, 12, v111
        v_lshlrev_b32 v27, 4, v111
        v_lshlrev_b32 v29, 8, v111
        v_and_b32 v25, s23, v25
        v_and_b32 v27, s23, v27
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v111
        v_and_or_b32 v12, v24, s22, v25
        v_and_or_b32 v13, v26, s22, v27
        v_and_or_b32 v14, v28, s22, v29
        v_and_or_b32 v15, v30, s22, v31
        v_pk_mul_f16 v12, v12, v22 op_sel_hi:[1,0]
        v_pk_mul_f16 v13, v13, v22 op_sel_hi:[1,0]
        v_pk_mul_f16 v14, v14, v22 op_sel_hi:[1,0]
        v_pk_mul_f16 v15, v15, v22 op_sel_hi:[1,0]
.Lskip0_12:
        // step s21 + 0, group 13: ask for the group 3 ahead, then wait for this one
        s_add_u32 s30, s21, 1
        s_wait_alu 0xfffe
        s_min_u32 s30, s30, s28
        s_wait_alu 0xfffe
        s_lshl_b32 s30, s30, 13
        s_wait_alu 0xfffe
        v_add_u32 v207, s30, v198
        global_load_dwordx4 v[132:135], v207, s[60:61] offset:0
        global_load_dwordx4 v[136:139], v207, s[62:63] offset:0
        global_load_dwordx4 v[140:143], v207, s[64:65] offset:0
        global_load_dwordx4 v[144:147], v207, s[66:67] offset:0
        s_wait_loadcnt 0xc
        // a step past the row's last is asked for (clamped) and not summed
        s_add_u32 s29, s21, 0
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s29, s10
        s_cbranch_scc1 .Lskip0_13
        v_wmma_f32_16x16x16_f16 v[32:39], v[12:15], v[148:151], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[12:15], v[152:155], v[40:47]
        v_wmma_f32_16x16x16_f16 v[48:55], v[12:15], v[156:159], v[48:55]
        v_wmma_f32_16x16x16_f16 v[56:63], v[12:15], v[160:163], v[56:63]
        v_lshlrev_b32 v24, 9, v112
        v_lshlrev_b32 v26, 1, v112
        v_lshlrev_b32 v28, 5, v112
        v_lshrrev_b32 v30, 3, v112
        v_lshlrev_b32 v25, 12, v112
        v_lshlrev_b32 v27, 4, v112
        v_lshlrev_b32 v29, 8, v112
        v_and_b32 v25, s23, v25
        v_and_b32 v27, s23, v27
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v112
        v_and_or_b32 v8, v24, s22, v25
        v_and_or_b32 v9, v26, s22, v27
        v_and_or_b32 v10, v28, s22, v29
        v_and_or_b32 v11, v30, s22, v31
        v_pk_mul_f16 v8, v8, v23 op_sel_hi:[1,0]
        v_pk_mul_f16 v9, v9, v23 op_sel_hi:[1,0]
        v_pk_mul_f16 v10, v10, v23 op_sel_hi:[1,0]
        v_pk_mul_f16 v11, v11, v23 op_sel_hi:[1,0]
.Lskip0_13:
        // step s21 + 0, group 14: ask for the group 3 ahead, then wait for this one
        s_add_u32 s30, s21, 1
        s_wait_alu 0xfffe
        s_min_u32 s30, s30, s28
        s_wait_alu 0xfffe
        s_lshl_b32 s30, s30, 13
        s_wait_alu 0xfffe
        v_add_u32 v207, s30, v198
        global_load_dwordx4 v[148:151], v207, s[60:61] offset:512
        global_load_dwordx4 v[152:155], v207, s[62:63] offset:512
        global_load_dwordx4 v[156:159], v207, s[64:65] offset:512
        global_load_dwordx4 v[160:163], v207, s[66:67] offset:512
        s_wait_loadcnt 0xc
        // a step past the row's last is asked for (clamped) and not summed
        s_add_u32 s29, s21, 0
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s29, s10
        s_cbranch_scc1 .Lskip0_14
        v_wmma_f32_16x16x16_f16 v[32:39], v[8:11], v[164:167], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[8:11], v[168:171], v[40:47]
        v_wmma_f32_16x16x16_f16 v[48:55], v[8:11], v[172:175], v[48:55]
        v_wmma_f32_16x16x16_f16 v[56:63], v[8:11], v[176:179], v[56:63]
        v_lshlrev_b32 v24, 9, v113
        v_lshlrev_b32 v26, 1, v113
        v_lshlrev_b32 v28, 5, v113
        v_lshrrev_b32 v30, 3, v113
        v_lshlrev_b32 v25, 12, v113
        v_lshlrev_b32 v27, 4, v113
        v_lshlrev_b32 v29, 8, v113
        v_and_b32 v25, s23, v25
        v_and_b32 v27, s23, v27
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v113
        v_and_or_b32 v12, v24, s22, v25
        v_and_or_b32 v13, v26, s22, v27
        v_and_or_b32 v14, v28, s22, v29
        v_and_or_b32 v15, v30, s22, v31
        v_pk_mul_f16 v12, v12, v23 op_sel_hi:[1,0]
        v_pk_mul_f16 v13, v13, v23 op_sel_hi:[1,0]
        v_pk_mul_f16 v14, v14, v23 op_sel_hi:[1,0]
        v_pk_mul_f16 v15, v15, v23 op_sel_hi:[1,0]
.Lskip0_14:
        // step s21 + 0, group 15: ask for the group 3 ahead, then wait for this one
        s_add_u32 s30, s21, 1
        s_wait_alu 0xfffe
        s_min_u32 s30, s30, s28
        s_wait_alu 0xfffe
        s_lshl_b32 s30, s30, 13
        s_wait_alu 0xfffe
        v_add_u32 v207, s30, v198
        global_load_dwordx4 v[164:167], v207, s[60:61] offset:1024
        global_load_dwordx4 v[168:171], v207, s[62:63] offset:1024
        global_load_dwordx4 v[172:175], v207, s[64:65] offset:1024
        global_load_dwordx4 v[176:179], v207, s[66:67] offset:1024
        s_wait_loadcnt 0xc
        // a step past the row's last is asked for (clamped) and not summed
        s_add_u32 s29, s21, 0
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s29, s10
        s_cbranch_scc1 .Lskip0_15
        v_wmma_f32_16x16x16_f16 v[32:39], v[12:15], v[180:183], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[12:15], v[184:187], v[40:47]
        v_wmma_f32_16x16x16_f16 v[48:55], v[12:15], v[188:191], v[48:55]
        v_wmma_f32_16x16x16_f16 v[56:63], v[12:15], v[192:195], v[56:63]
.Lskip0_15:
        // step s21 + 1, group 0: ask for the group 3 ahead and the next step's weights, then wait for this one
        s_add_u32 s30, s21, 1
        s_wait_alu 0xfffe
        s_min_u32 s30, s30, s28
        s_wait_alu 0xfffe
        s_lshl_b32 s30, s30, 13
        s_wait_alu 0xfffe
        v_add_u32 v207, s30, v198
        global_load_dwordx4 v[180:183], v207, s[60:61] offset:1536
        global_load_dwordx4 v[184:187], v207, s[62:63] offset:1536
        global_load_dwordx4 v[188:191], v207, s[64:65] offset:1536
        global_load_dwordx4 v[192:195], v207, s[66:67] offset:1536
        s_add_u32 s31, s21, 2
        s_wait_alu 0xfffe
        s_min_u32 s29, s31, s28
        s_wait_alu 0xfffe
        s_mul_i32 s29, s29, s26
        s_wait_alu 0xfffe
        v_add_u32 v205, s29, v196
        v_add_u32 v206, s29, v197
        global_load_dwordx2 v[96:97], v205, s[6:7]
        global_load_dwordx4 v[98:101], v206, s[6:7] offset:8
        global_load_dwordx4 v[102:105], v206, s[6:7] offset:24
        global_load_dwordx4 v[106:109], v206, s[6:7] offset:40
        global_load_dwordx4 v[110:113], v206, s[6:7] offset:56
        s_wait_loadcnt 0x11
        // a step past the row's last is asked for (clamped) and not summed
        s_add_u32 s29, s21, 1
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s29, s10
        s_cbranch_scc1 .Lskip1_0
        s_cmp_eq_u32 s29, s52
        s_cbranch_scc0 .Lbody1
        s_bitcmp1_b32 s51, 0
        s_cbranch_scc1 .Lodd1
        v_mov_b32 v64, v32
        v_mov_b32 v65, v33
        v_mov_b32 v66, v34
        v_mov_b32 v67, v35
        v_mov_b32 v68, v36
        v_mov_b32 v69, v37
        v_mov_b32 v70, v38
        v_mov_b32 v71, v39
        v_mov_b32 v72, v40
        v_mov_b32 v73, v41
        v_mov_b32 v74, v42
        v_mov_b32 v75, v43
        v_mov_b32 v76, v44
        v_mov_b32 v77, v45
        v_mov_b32 v78, v46
        v_mov_b32 v79, v47
        v_mov_b32 v80, v48
        v_mov_b32 v81, v49
        v_mov_b32 v82, v50
        v_mov_b32 v83, v51
        v_mov_b32 v84, v52
        v_mov_b32 v85, v53
        v_mov_b32 v86, v54
        v_mov_b32 v87, v55
        v_mov_b32 v88, v56
        v_mov_b32 v89, v57
        v_mov_b32 v90, v58
        v_mov_b32 v91, v59
        v_mov_b32 v92, v60
        v_mov_b32 v93, v61
        v_mov_b32 v94, v62
        v_mov_b32 v95, v63
        s_branch .Lkept1
.Lodd1:
        v_add_f32 v32, v64, v32
        v_add_f32 v33, v65, v33
        v_add_f32 v34, v66, v34
        v_add_f32 v35, v67, v35
        v_add_f32 v36, v68, v36
        v_add_f32 v37, v69, v37
        v_add_f32 v38, v70, v38
        v_add_f32 v39, v71, v39
        v_add_f32 v40, v72, v40
        v_add_f32 v41, v73, v41
        v_add_f32 v42, v74, v42
        v_add_f32 v43, v75, v43
        v_add_f32 v44, v76, v44
        v_add_f32 v45, v77, v45
        v_add_f32 v46, v78, v46
        v_add_f32 v47, v79, v47
        v_add_f32 v48, v80, v48
        v_add_f32 v49, v81, v49
        v_add_f32 v50, v82, v50
        v_add_f32 v51, v83, v51
        v_add_f32 v52, v84, v52
        v_add_f32 v53, v85, v53
        v_add_f32 v54, v86, v54
        v_add_f32 v55, v87, v55
        v_add_f32 v56, v88, v56
        v_add_f32 v57, v89, v57
        v_add_f32 v58, v90, v58
        v_add_f32 v59, v91, v59
        v_add_f32 v60, v92, v60
        v_add_f32 v61, v93, v61
        v_add_f32 v62, v94, v62
        v_add_f32 v63, v95, v63
        s_cmp_eq_u32 s51, 1
        s_cbranch_scc1 .Lone1
        s_cmp_eq_u32 s51, 3
        s_cbranch_scc1 .Ltwo1
        v_lshlrev_b32 v203, 3, v4
        v_add_u32 v202, v199, v203
        v_add_u32 v201, v200, v3
        v_mul_lo_u32 v201, s11, v201
        v_add_u32 v201, v202, v201
        v_lshlrev_b32 v201, 2, v201
        global_store_dwordx4 v201, v[32:35], s[38:39]
        global_store_dwordx4 v201, v[36:39], s[38:39] offset:16
        v_add_u32 v201, v200, v3
        v_add_u32 v201, 16, v201
        v_mul_lo_u32 v201, s11, v201
        v_add_u32 v201, v202, v201
        v_lshlrev_b32 v201, 2, v201
        global_store_dwordx4 v201, v[40:43], s[38:39]
        global_store_dwordx4 v201, v[44:47], s[38:39] offset:16
        v_add_u32 v201, v200, v3
        v_add_u32 v201, 32, v201
        v_mul_lo_u32 v201, s11, v201
        v_add_u32 v201, v202, v201
        v_lshlrev_b32 v201, 2, v201
        global_store_dwordx4 v201, v[48:51], s[38:39]
        global_store_dwordx4 v201, v[52:55], s[38:39] offset:16
        v_add_u32 v201, v200, v3
        v_add_u32 v201, 48, v201
        v_mul_lo_u32 v201, s11, v201
        v_add_u32 v201, v202, v201
        v_lshlrev_b32 v201, 2, v201
        global_store_dwordx4 v201, v[56:59], s[38:39]
        global_store_dwordx4 v201, v[60:63], s[38:39] offset:16
        s_branch .Lkept1
.Lone1:
        v_lshlrev_b32 v203, 3, v4
        v_add_u32 v202, v199, v203
        v_add_u32 v201, v200, v3
        v_mul_lo_u32 v201, s11, v201
        v_add_u32 v201, v202, v201
        v_lshlrev_b32 v201, 2, v201
        global_store_dwordx4 v201, v[32:35], s[56:57]
        global_store_dwordx4 v201, v[36:39], s[56:57] offset:16
        v_add_u32 v201, v200, v3
        v_add_u32 v201, 16, v201
        v_mul_lo_u32 v201, s11, v201
        v_add_u32 v201, v202, v201
        v_lshlrev_b32 v201, 2, v201
        global_store_dwordx4 v201, v[40:43], s[56:57]
        global_store_dwordx4 v201, v[44:47], s[56:57] offset:16
        v_add_u32 v201, v200, v3
        v_add_u32 v201, 32, v201
        v_mul_lo_u32 v201, s11, v201
        v_add_u32 v201, v202, v201
        v_lshlrev_b32 v201, 2, v201
        global_store_dwordx4 v201, v[48:51], s[56:57]
        global_store_dwordx4 v201, v[52:55], s[56:57] offset:16
        v_add_u32 v201, v200, v3
        v_add_u32 v201, 48, v201
        v_mul_lo_u32 v201, s11, v201
        v_add_u32 v201, v202, v201
        v_lshlrev_b32 v201, 2, v201
        global_store_dwordx4 v201, v[56:59], s[56:57]
        global_store_dwordx4 v201, v[60:63], s[56:57] offset:16
        s_branch .Lkept1
.Ltwo1:
        v_lshlrev_b32 v203, 3, v4
        v_add_u32 v202, v199, v203
        v_add_u32 v201, v200, v3
        v_mul_lo_u32 v201, s11, v201
        v_add_u32 v201, v202, v201
        v_lshlrev_b32 v201, 2, v201
        global_store_dwordx4 v201, v[32:35], s[58:59]
        global_store_dwordx4 v201, v[36:39], s[58:59] offset:16
        v_add_u32 v201, v200, v3
        v_add_u32 v201, 16, v201
        v_mul_lo_u32 v201, s11, v201
        v_add_u32 v201, v202, v201
        v_lshlrev_b32 v201, 2, v201
        global_store_dwordx4 v201, v[40:43], s[58:59]
        global_store_dwordx4 v201, v[44:47], s[58:59] offset:16
        v_add_u32 v201, v200, v3
        v_add_u32 v201, 32, v201
        v_mul_lo_u32 v201, s11, v201
        v_add_u32 v201, v202, v201
        v_lshlrev_b32 v201, 2, v201
        global_store_dwordx4 v201, v[48:51], s[58:59]
        global_store_dwordx4 v201, v[52:55], s[58:59] offset:16
        v_add_u32 v201, v200, v3
        v_add_u32 v201, 48, v201
        v_mul_lo_u32 v201, s11, v201
        v_add_u32 v201, v202, v201
        v_lshlrev_b32 v201, 2, v201
        global_store_dwordx4 v201, v[56:59], s[58:59]
        global_store_dwordx4 v201, v[60:63], s[58:59] offset:16
.Lkept1:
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
        s_add_u32 s51, s51, 1
        s_lshr_b32 s53, s49, s51
        s_and_b32 s53, 1, s53
        s_add_u32 s52, s52, s48
        s_add_u32 s52, s52, s53
.Lbody1:
        // byte e of a scale is the single e << 23, then times 2^14, then half precision
        v_bfe_u32 v16, v114, 0, 8
        v_bfe_u32 v17, v114, 8, 8
        v_bfe_u32 v18, v114, 16, 8
        v_bfe_u32 v19, v114, 24, 8
        v_bfe_u32 v20, v115, 0, 8
        v_bfe_u32 v21, v115, 8, 8
        v_bfe_u32 v22, v115, 16, 8
        v_bfe_u32 v23, v115, 24, 8
        v_lshlrev_b32 v16, 23, v16
        v_lshlrev_b32 v17, 23, v17
        v_lshlrev_b32 v18, 23, v18
        v_lshlrev_b32 v19, 23, v19
        v_lshlrev_b32 v20, 23, v20
        v_lshlrev_b32 v21, 23, v21
        v_lshlrev_b32 v22, 23, v22
        v_lshlrev_b32 v23, 23, v23
        v_mul_f32 v16, s24, v16
        v_mul_f32 v17, s24, v17
        v_mul_f32 v18, s24, v18
        v_mul_f32 v19, s24, v19
        v_mul_f32 v20, s24, v20
        v_mul_f32 v21, s24, v21
        v_mul_f32 v22, s24, v22
        v_mul_f32 v23, s24, v23
        v_cvt_f16_f32 v16, v16
        v_cvt_f16_f32 v17, v17
        v_cvt_f16_f32 v18, v18
        v_cvt_f16_f32 v19, v19
        v_cvt_f16_f32 v20, v20
        v_cvt_f16_f32 v21, v21
        v_cvt_f16_f32 v22, v22
        v_cvt_f16_f32 v23, v23
        v_lshlrev_b32 v24, 9, v116
        v_lshlrev_b32 v26, 1, v116
        v_lshlrev_b32 v28, 5, v116
        v_lshrrev_b32 v30, 3, v116
        v_lshlrev_b32 v25, 12, v116
        v_lshlrev_b32 v27, 4, v116
        v_lshlrev_b32 v29, 8, v116
        v_and_b32 v25, s23, v25
        v_and_b32 v27, s23, v27
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v116
        v_and_or_b32 v8, v24, s22, v25
        v_and_or_b32 v9, v26, s22, v27
        v_and_or_b32 v10, v28, s22, v29
        v_and_or_b32 v11, v30, s22, v31
        v_pk_mul_f16 v8, v8, v16 op_sel_hi:[1,0]
        v_pk_mul_f16 v9, v9, v16 op_sel_hi:[1,0]
        v_pk_mul_f16 v10, v10, v16 op_sel_hi:[1,0]
        v_pk_mul_f16 v11, v11, v16 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[32:39], v[8:11], v[132:135], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[8:11], v[136:139], v[40:47]
        v_wmma_f32_16x16x16_f16 v[48:55], v[8:11], v[140:143], v[48:55]
        v_wmma_f32_16x16x16_f16 v[56:63], v[8:11], v[144:147], v[56:63]
        v_lshlrev_b32 v24, 9, v117
        v_lshlrev_b32 v26, 1, v117
        v_lshlrev_b32 v28, 5, v117
        v_lshrrev_b32 v30, 3, v117
        v_lshlrev_b32 v25, 12, v117
        v_lshlrev_b32 v27, 4, v117
        v_lshlrev_b32 v29, 8, v117
        v_and_b32 v25, s23, v25
        v_and_b32 v27, s23, v27
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v117
        v_and_or_b32 v12, v24, s22, v25
        v_and_or_b32 v13, v26, s22, v27
        v_and_or_b32 v14, v28, s22, v29
        v_and_or_b32 v15, v30, s22, v31
        v_pk_mul_f16 v12, v12, v16 op_sel_hi:[1,0]
        v_pk_mul_f16 v13, v13, v16 op_sel_hi:[1,0]
        v_pk_mul_f16 v14, v14, v16 op_sel_hi:[1,0]
        v_pk_mul_f16 v15, v15, v16 op_sel_hi:[1,0]
.Lskip1_0:
        // step s21 + 1, group 1: ask for the group 3 ahead, then wait for this one
        s_add_u32 s30, s21, 1
        s_wait_alu 0xfffe
        s_min_u32 s30, s30, s28
        s_wait_alu 0xfffe
        s_lshl_b32 s30, s30, 13
        s_wait_alu 0xfffe
        v_add_u32 v207, s30, v198
        global_load_dwordx4 v[132:135], v207, s[60:61] offset:2048
        global_load_dwordx4 v[136:139], v207, s[62:63] offset:2048
        global_load_dwordx4 v[140:143], v207, s[64:65] offset:2048
        global_load_dwordx4 v[144:147], v207, s[66:67] offset:2048
        s_wait_loadcnt 0x11
        // a step past the row's last is asked for (clamped) and not summed
        s_add_u32 s29, s21, 1
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s29, s10
        s_cbranch_scc1 .Lskip1_1
        v_wmma_f32_16x16x16_f16 v[32:39], v[12:15], v[148:151], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[12:15], v[152:155], v[40:47]
        v_wmma_f32_16x16x16_f16 v[48:55], v[12:15], v[156:159], v[48:55]
        v_wmma_f32_16x16x16_f16 v[56:63], v[12:15], v[160:163], v[56:63]
        v_lshlrev_b32 v24, 9, v118
        v_lshlrev_b32 v26, 1, v118
        v_lshlrev_b32 v28, 5, v118
        v_lshrrev_b32 v30, 3, v118
        v_lshlrev_b32 v25, 12, v118
        v_lshlrev_b32 v27, 4, v118
        v_lshlrev_b32 v29, 8, v118
        v_and_b32 v25, s23, v25
        v_and_b32 v27, s23, v27
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v118
        v_and_or_b32 v8, v24, s22, v25
        v_and_or_b32 v9, v26, s22, v27
        v_and_or_b32 v10, v28, s22, v29
        v_and_or_b32 v11, v30, s22, v31
        v_pk_mul_f16 v8, v8, v17 op_sel_hi:[1,0]
        v_pk_mul_f16 v9, v9, v17 op_sel_hi:[1,0]
        v_pk_mul_f16 v10, v10, v17 op_sel_hi:[1,0]
        v_pk_mul_f16 v11, v11, v17 op_sel_hi:[1,0]
.Lskip1_1:
        // step s21 + 1, group 2: ask for the group 3 ahead, then wait for this one
        s_add_u32 s30, s21, 1
        s_wait_alu 0xfffe
        s_min_u32 s30, s30, s28
        s_wait_alu 0xfffe
        s_lshl_b32 s30, s30, 13
        s_wait_alu 0xfffe
        v_add_u32 v207, s30, v198
        global_load_dwordx4 v[148:151], v207, s[60:61] offset:2560
        global_load_dwordx4 v[152:155], v207, s[62:63] offset:2560
        global_load_dwordx4 v[156:159], v207, s[64:65] offset:2560
        global_load_dwordx4 v[160:163], v207, s[66:67] offset:2560
        s_wait_loadcnt 0x11
        // a step past the row's last is asked for (clamped) and not summed
        s_add_u32 s29, s21, 1
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s29, s10
        s_cbranch_scc1 .Lskip1_2
        v_wmma_f32_16x16x16_f16 v[32:39], v[8:11], v[164:167], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[8:11], v[168:171], v[40:47]
        v_wmma_f32_16x16x16_f16 v[48:55], v[8:11], v[172:175], v[48:55]
        v_wmma_f32_16x16x16_f16 v[56:63], v[8:11], v[176:179], v[56:63]
        v_lshlrev_b32 v24, 9, v119
        v_lshlrev_b32 v26, 1, v119
        v_lshlrev_b32 v28, 5, v119
        v_lshrrev_b32 v30, 3, v119
        v_lshlrev_b32 v25, 12, v119
        v_lshlrev_b32 v27, 4, v119
        v_lshlrev_b32 v29, 8, v119
        v_and_b32 v25, s23, v25
        v_and_b32 v27, s23, v27
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v119
        v_and_or_b32 v12, v24, s22, v25
        v_and_or_b32 v13, v26, s22, v27
        v_and_or_b32 v14, v28, s22, v29
        v_and_or_b32 v15, v30, s22, v31
        v_pk_mul_f16 v12, v12, v17 op_sel_hi:[1,0]
        v_pk_mul_f16 v13, v13, v17 op_sel_hi:[1,0]
        v_pk_mul_f16 v14, v14, v17 op_sel_hi:[1,0]
        v_pk_mul_f16 v15, v15, v17 op_sel_hi:[1,0]
.Lskip1_2:
        // step s21 + 1, group 3: ask for the group 3 ahead, then wait for this one
        s_add_u32 s30, s21, 1
        s_wait_alu 0xfffe
        s_min_u32 s30, s30, s28
        s_wait_alu 0xfffe
        s_lshl_b32 s30, s30, 13
        s_wait_alu 0xfffe
        v_add_u32 v207, s30, v198
        global_load_dwordx4 v[164:167], v207, s[60:61] offset:3072
        global_load_dwordx4 v[168:171], v207, s[62:63] offset:3072
        global_load_dwordx4 v[172:175], v207, s[64:65] offset:3072
        global_load_dwordx4 v[176:179], v207, s[66:67] offset:3072
        s_wait_loadcnt 0x11
        // a step past the row's last is asked for (clamped) and not summed
        s_add_u32 s29, s21, 1
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s29, s10
        s_cbranch_scc1 .Lskip1_3
        v_wmma_f32_16x16x16_f16 v[32:39], v[12:15], v[180:183], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[12:15], v[184:187], v[40:47]
        v_wmma_f32_16x16x16_f16 v[48:55], v[12:15], v[188:191], v[48:55]
        v_wmma_f32_16x16x16_f16 v[56:63], v[12:15], v[192:195], v[56:63]
        v_lshlrev_b32 v24, 9, v120
        v_lshlrev_b32 v26, 1, v120
        v_lshlrev_b32 v28, 5, v120
        v_lshrrev_b32 v30, 3, v120
        v_lshlrev_b32 v25, 12, v120
        v_lshlrev_b32 v27, 4, v120
        v_lshlrev_b32 v29, 8, v120
        v_and_b32 v25, s23, v25
        v_and_b32 v27, s23, v27
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v120
        v_and_or_b32 v8, v24, s22, v25
        v_and_or_b32 v9, v26, s22, v27
        v_and_or_b32 v10, v28, s22, v29
        v_and_or_b32 v11, v30, s22, v31
        v_pk_mul_f16 v8, v8, v18 op_sel_hi:[1,0]
        v_pk_mul_f16 v9, v9, v18 op_sel_hi:[1,0]
        v_pk_mul_f16 v10, v10, v18 op_sel_hi:[1,0]
        v_pk_mul_f16 v11, v11, v18 op_sel_hi:[1,0]
.Lskip1_3:
        // step s21 + 1, group 4: ask for the group 3 ahead, then wait for this one
        s_add_u32 s30, s21, 1
        s_wait_alu 0xfffe
        s_min_u32 s30, s30, s28
        s_wait_alu 0xfffe
        s_lshl_b32 s30, s30, 13
        s_wait_alu 0xfffe
        v_add_u32 v207, s30, v198
        global_load_dwordx4 v[180:183], v207, s[60:61] offset:3584
        global_load_dwordx4 v[184:187], v207, s[62:63] offset:3584
        global_load_dwordx4 v[188:191], v207, s[64:65] offset:3584
        global_load_dwordx4 v[192:195], v207, s[66:67] offset:3584
        s_wait_loadcnt 0xc
        // a step past the row's last is asked for (clamped) and not summed
        s_add_u32 s29, s21, 1
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s29, s10
        s_cbranch_scc1 .Lskip1_4
        v_wmma_f32_16x16x16_f16 v[32:39], v[8:11], v[132:135], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[8:11], v[136:139], v[40:47]
        v_wmma_f32_16x16x16_f16 v[48:55], v[8:11], v[140:143], v[48:55]
        v_wmma_f32_16x16x16_f16 v[56:63], v[8:11], v[144:147], v[56:63]
        v_lshlrev_b32 v24, 9, v121
        v_lshlrev_b32 v26, 1, v121
        v_lshlrev_b32 v28, 5, v121
        v_lshrrev_b32 v30, 3, v121
        v_lshlrev_b32 v25, 12, v121
        v_lshlrev_b32 v27, 4, v121
        v_lshlrev_b32 v29, 8, v121
        v_and_b32 v25, s23, v25
        v_and_b32 v27, s23, v27
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v121
        v_and_or_b32 v12, v24, s22, v25
        v_and_or_b32 v13, v26, s22, v27
        v_and_or_b32 v14, v28, s22, v29
        v_and_or_b32 v15, v30, s22, v31
        v_pk_mul_f16 v12, v12, v18 op_sel_hi:[1,0]
        v_pk_mul_f16 v13, v13, v18 op_sel_hi:[1,0]
        v_pk_mul_f16 v14, v14, v18 op_sel_hi:[1,0]
        v_pk_mul_f16 v15, v15, v18 op_sel_hi:[1,0]
.Lskip1_4:
        // step s21 + 1, group 5: ask for the group 3 ahead, then wait for this one
        s_add_u32 s30, s21, 1
        s_wait_alu 0xfffe
        s_min_u32 s30, s30, s28
        s_wait_alu 0xfffe
        s_lshl_b32 s30, s30, 13
        s_wait_alu 0xfffe
        v_add_u32 v207, s30, v198
        global_load_dwordx4 v[132:135], v207, s[60:61] offset:4096
        global_load_dwordx4 v[136:139], v207, s[62:63] offset:4096
        global_load_dwordx4 v[140:143], v207, s[64:65] offset:4096
        global_load_dwordx4 v[144:147], v207, s[66:67] offset:4096
        s_wait_loadcnt 0xc
        // a step past the row's last is asked for (clamped) and not summed
        s_add_u32 s29, s21, 1
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s29, s10
        s_cbranch_scc1 .Lskip1_5
        v_wmma_f32_16x16x16_f16 v[32:39], v[12:15], v[148:151], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[12:15], v[152:155], v[40:47]
        v_wmma_f32_16x16x16_f16 v[48:55], v[12:15], v[156:159], v[48:55]
        v_wmma_f32_16x16x16_f16 v[56:63], v[12:15], v[160:163], v[56:63]
        v_lshlrev_b32 v24, 9, v122
        v_lshlrev_b32 v26, 1, v122
        v_lshlrev_b32 v28, 5, v122
        v_lshrrev_b32 v30, 3, v122
        v_lshlrev_b32 v25, 12, v122
        v_lshlrev_b32 v27, 4, v122
        v_lshlrev_b32 v29, 8, v122
        v_and_b32 v25, s23, v25
        v_and_b32 v27, s23, v27
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v122
        v_and_or_b32 v8, v24, s22, v25
        v_and_or_b32 v9, v26, s22, v27
        v_and_or_b32 v10, v28, s22, v29
        v_and_or_b32 v11, v30, s22, v31
        v_pk_mul_f16 v8, v8, v19 op_sel_hi:[1,0]
        v_pk_mul_f16 v9, v9, v19 op_sel_hi:[1,0]
        v_pk_mul_f16 v10, v10, v19 op_sel_hi:[1,0]
        v_pk_mul_f16 v11, v11, v19 op_sel_hi:[1,0]
.Lskip1_5:
        // step s21 + 1, group 6: ask for the group 3 ahead, then wait for this one
        s_add_u32 s30, s21, 1
        s_wait_alu 0xfffe
        s_min_u32 s30, s30, s28
        s_wait_alu 0xfffe
        s_lshl_b32 s30, s30, 13
        s_wait_alu 0xfffe
        v_add_u32 v207, s30, v198
        global_load_dwordx4 v[148:151], v207, s[60:61] offset:4608
        global_load_dwordx4 v[152:155], v207, s[62:63] offset:4608
        global_load_dwordx4 v[156:159], v207, s[64:65] offset:4608
        global_load_dwordx4 v[160:163], v207, s[66:67] offset:4608
        s_wait_loadcnt 0xc
        // a step past the row's last is asked for (clamped) and not summed
        s_add_u32 s29, s21, 1
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s29, s10
        s_cbranch_scc1 .Lskip1_6
        v_wmma_f32_16x16x16_f16 v[32:39], v[8:11], v[164:167], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[8:11], v[168:171], v[40:47]
        v_wmma_f32_16x16x16_f16 v[48:55], v[8:11], v[172:175], v[48:55]
        v_wmma_f32_16x16x16_f16 v[56:63], v[8:11], v[176:179], v[56:63]
        v_lshlrev_b32 v24, 9, v123
        v_lshlrev_b32 v26, 1, v123
        v_lshlrev_b32 v28, 5, v123
        v_lshrrev_b32 v30, 3, v123
        v_lshlrev_b32 v25, 12, v123
        v_lshlrev_b32 v27, 4, v123
        v_lshlrev_b32 v29, 8, v123
        v_and_b32 v25, s23, v25
        v_and_b32 v27, s23, v27
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v123
        v_and_or_b32 v12, v24, s22, v25
        v_and_or_b32 v13, v26, s22, v27
        v_and_or_b32 v14, v28, s22, v29
        v_and_or_b32 v15, v30, s22, v31
        v_pk_mul_f16 v12, v12, v19 op_sel_hi:[1,0]
        v_pk_mul_f16 v13, v13, v19 op_sel_hi:[1,0]
        v_pk_mul_f16 v14, v14, v19 op_sel_hi:[1,0]
        v_pk_mul_f16 v15, v15, v19 op_sel_hi:[1,0]
.Lskip1_6:
        // step s21 + 1, group 7: ask for the group 3 ahead, then wait for this one
        s_add_u32 s30, s21, 1
        s_wait_alu 0xfffe
        s_min_u32 s30, s30, s28
        s_wait_alu 0xfffe
        s_lshl_b32 s30, s30, 13
        s_wait_alu 0xfffe
        v_add_u32 v207, s30, v198
        global_load_dwordx4 v[164:167], v207, s[60:61] offset:5120
        global_load_dwordx4 v[168:171], v207, s[62:63] offset:5120
        global_load_dwordx4 v[172:175], v207, s[64:65] offset:5120
        global_load_dwordx4 v[176:179], v207, s[66:67] offset:5120
        s_wait_loadcnt 0xc
        // a step past the row's last is asked for (clamped) and not summed
        s_add_u32 s29, s21, 1
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s29, s10
        s_cbranch_scc1 .Lskip1_7
        v_wmma_f32_16x16x16_f16 v[32:39], v[12:15], v[180:183], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[12:15], v[184:187], v[40:47]
        v_wmma_f32_16x16x16_f16 v[48:55], v[12:15], v[188:191], v[48:55]
        v_wmma_f32_16x16x16_f16 v[56:63], v[12:15], v[192:195], v[56:63]
        v_lshlrev_b32 v24, 9, v124
        v_lshlrev_b32 v26, 1, v124
        v_lshlrev_b32 v28, 5, v124
        v_lshrrev_b32 v30, 3, v124
        v_lshlrev_b32 v25, 12, v124
        v_lshlrev_b32 v27, 4, v124
        v_lshlrev_b32 v29, 8, v124
        v_and_b32 v25, s23, v25
        v_and_b32 v27, s23, v27
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v124
        v_and_or_b32 v8, v24, s22, v25
        v_and_or_b32 v9, v26, s22, v27
        v_and_or_b32 v10, v28, s22, v29
        v_and_or_b32 v11, v30, s22, v31
        v_pk_mul_f16 v8, v8, v20 op_sel_hi:[1,0]
        v_pk_mul_f16 v9, v9, v20 op_sel_hi:[1,0]
        v_pk_mul_f16 v10, v10, v20 op_sel_hi:[1,0]
        v_pk_mul_f16 v11, v11, v20 op_sel_hi:[1,0]
.Lskip1_7:
        // step s21 + 1, group 8: ask for the group 3 ahead, then wait for this one
        s_add_u32 s30, s21, 1
        s_wait_alu 0xfffe
        s_min_u32 s30, s30, s28
        s_wait_alu 0xfffe
        s_lshl_b32 s30, s30, 13
        s_wait_alu 0xfffe
        v_add_u32 v207, s30, v198
        global_load_dwordx4 v[180:183], v207, s[60:61] offset:5632
        global_load_dwordx4 v[184:187], v207, s[62:63] offset:5632
        global_load_dwordx4 v[188:191], v207, s[64:65] offset:5632
        global_load_dwordx4 v[192:195], v207, s[66:67] offset:5632
        s_wait_loadcnt 0xc
        // a step past the row's last is asked for (clamped) and not summed
        s_add_u32 s29, s21, 1
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s29, s10
        s_cbranch_scc1 .Lskip1_8
        v_wmma_f32_16x16x16_f16 v[32:39], v[8:11], v[132:135], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[8:11], v[136:139], v[40:47]
        v_wmma_f32_16x16x16_f16 v[48:55], v[8:11], v[140:143], v[48:55]
        v_wmma_f32_16x16x16_f16 v[56:63], v[8:11], v[144:147], v[56:63]
        v_lshlrev_b32 v24, 9, v125
        v_lshlrev_b32 v26, 1, v125
        v_lshlrev_b32 v28, 5, v125
        v_lshrrev_b32 v30, 3, v125
        v_lshlrev_b32 v25, 12, v125
        v_lshlrev_b32 v27, 4, v125
        v_lshlrev_b32 v29, 8, v125
        v_and_b32 v25, s23, v25
        v_and_b32 v27, s23, v27
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v125
        v_and_or_b32 v12, v24, s22, v25
        v_and_or_b32 v13, v26, s22, v27
        v_and_or_b32 v14, v28, s22, v29
        v_and_or_b32 v15, v30, s22, v31
        v_pk_mul_f16 v12, v12, v20 op_sel_hi:[1,0]
        v_pk_mul_f16 v13, v13, v20 op_sel_hi:[1,0]
        v_pk_mul_f16 v14, v14, v20 op_sel_hi:[1,0]
        v_pk_mul_f16 v15, v15, v20 op_sel_hi:[1,0]
.Lskip1_8:
        // step s21 + 1, group 9: ask for the group 3 ahead, then wait for this one
        s_add_u32 s30, s21, 1
        s_wait_alu 0xfffe
        s_min_u32 s30, s30, s28
        s_wait_alu 0xfffe
        s_lshl_b32 s30, s30, 13
        s_wait_alu 0xfffe
        v_add_u32 v207, s30, v198
        global_load_dwordx4 v[132:135], v207, s[60:61] offset:6144
        global_load_dwordx4 v[136:139], v207, s[62:63] offset:6144
        global_load_dwordx4 v[140:143], v207, s[64:65] offset:6144
        global_load_dwordx4 v[144:147], v207, s[66:67] offset:6144
        s_wait_loadcnt 0xc
        // a step past the row's last is asked for (clamped) and not summed
        s_add_u32 s29, s21, 1
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s29, s10
        s_cbranch_scc1 .Lskip1_9
        v_wmma_f32_16x16x16_f16 v[32:39], v[12:15], v[148:151], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[12:15], v[152:155], v[40:47]
        v_wmma_f32_16x16x16_f16 v[48:55], v[12:15], v[156:159], v[48:55]
        v_wmma_f32_16x16x16_f16 v[56:63], v[12:15], v[160:163], v[56:63]
        v_lshlrev_b32 v24, 9, v126
        v_lshlrev_b32 v26, 1, v126
        v_lshlrev_b32 v28, 5, v126
        v_lshrrev_b32 v30, 3, v126
        v_lshlrev_b32 v25, 12, v126
        v_lshlrev_b32 v27, 4, v126
        v_lshlrev_b32 v29, 8, v126
        v_and_b32 v25, s23, v25
        v_and_b32 v27, s23, v27
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v126
        v_and_or_b32 v8, v24, s22, v25
        v_and_or_b32 v9, v26, s22, v27
        v_and_or_b32 v10, v28, s22, v29
        v_and_or_b32 v11, v30, s22, v31
        v_pk_mul_f16 v8, v8, v21 op_sel_hi:[1,0]
        v_pk_mul_f16 v9, v9, v21 op_sel_hi:[1,0]
        v_pk_mul_f16 v10, v10, v21 op_sel_hi:[1,0]
        v_pk_mul_f16 v11, v11, v21 op_sel_hi:[1,0]
.Lskip1_9:
        // step s21 + 1, group 10: ask for the group 3 ahead, then wait for this one
        s_add_u32 s30, s21, 1
        s_wait_alu 0xfffe
        s_min_u32 s30, s30, s28
        s_wait_alu 0xfffe
        s_lshl_b32 s30, s30, 13
        s_wait_alu 0xfffe
        v_add_u32 v207, s30, v198
        global_load_dwordx4 v[148:151], v207, s[60:61] offset:6656
        global_load_dwordx4 v[152:155], v207, s[62:63] offset:6656
        global_load_dwordx4 v[156:159], v207, s[64:65] offset:6656
        global_load_dwordx4 v[160:163], v207, s[66:67] offset:6656
        s_wait_loadcnt 0xc
        // a step past the row's last is asked for (clamped) and not summed
        s_add_u32 s29, s21, 1
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s29, s10
        s_cbranch_scc1 .Lskip1_10
        v_wmma_f32_16x16x16_f16 v[32:39], v[8:11], v[164:167], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[8:11], v[168:171], v[40:47]
        v_wmma_f32_16x16x16_f16 v[48:55], v[8:11], v[172:175], v[48:55]
        v_wmma_f32_16x16x16_f16 v[56:63], v[8:11], v[176:179], v[56:63]
        v_lshlrev_b32 v24, 9, v127
        v_lshlrev_b32 v26, 1, v127
        v_lshlrev_b32 v28, 5, v127
        v_lshrrev_b32 v30, 3, v127
        v_lshlrev_b32 v25, 12, v127
        v_lshlrev_b32 v27, 4, v127
        v_lshlrev_b32 v29, 8, v127
        v_and_b32 v25, s23, v25
        v_and_b32 v27, s23, v27
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v127
        v_and_or_b32 v12, v24, s22, v25
        v_and_or_b32 v13, v26, s22, v27
        v_and_or_b32 v14, v28, s22, v29
        v_and_or_b32 v15, v30, s22, v31
        v_pk_mul_f16 v12, v12, v21 op_sel_hi:[1,0]
        v_pk_mul_f16 v13, v13, v21 op_sel_hi:[1,0]
        v_pk_mul_f16 v14, v14, v21 op_sel_hi:[1,0]
        v_pk_mul_f16 v15, v15, v21 op_sel_hi:[1,0]
.Lskip1_10:
        // step s21 + 1, group 11: ask for the group 3 ahead, then wait for this one
        s_add_u32 s30, s21, 1
        s_wait_alu 0xfffe
        s_min_u32 s30, s30, s28
        s_wait_alu 0xfffe
        s_lshl_b32 s30, s30, 13
        s_wait_alu 0xfffe
        v_add_u32 v207, s30, v198
        global_load_dwordx4 v[164:167], v207, s[60:61] offset:7168
        global_load_dwordx4 v[168:171], v207, s[62:63] offset:7168
        global_load_dwordx4 v[172:175], v207, s[64:65] offset:7168
        global_load_dwordx4 v[176:179], v207, s[66:67] offset:7168
        s_wait_loadcnt 0xc
        // a step past the row's last is asked for (clamped) and not summed
        s_add_u32 s29, s21, 1
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s29, s10
        s_cbranch_scc1 .Lskip1_11
        v_wmma_f32_16x16x16_f16 v[32:39], v[12:15], v[180:183], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[12:15], v[184:187], v[40:47]
        v_wmma_f32_16x16x16_f16 v[48:55], v[12:15], v[188:191], v[48:55]
        v_wmma_f32_16x16x16_f16 v[56:63], v[12:15], v[192:195], v[56:63]
        v_lshlrev_b32 v24, 9, v128
        v_lshlrev_b32 v26, 1, v128
        v_lshlrev_b32 v28, 5, v128
        v_lshrrev_b32 v30, 3, v128
        v_lshlrev_b32 v25, 12, v128
        v_lshlrev_b32 v27, 4, v128
        v_lshlrev_b32 v29, 8, v128
        v_and_b32 v25, s23, v25
        v_and_b32 v27, s23, v27
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v128
        v_and_or_b32 v8, v24, s22, v25
        v_and_or_b32 v9, v26, s22, v27
        v_and_or_b32 v10, v28, s22, v29
        v_and_or_b32 v11, v30, s22, v31
        v_pk_mul_f16 v8, v8, v22 op_sel_hi:[1,0]
        v_pk_mul_f16 v9, v9, v22 op_sel_hi:[1,0]
        v_pk_mul_f16 v10, v10, v22 op_sel_hi:[1,0]
        v_pk_mul_f16 v11, v11, v22 op_sel_hi:[1,0]
.Lskip1_11:
        // step s21 + 1, group 12: ask for the group 3 ahead, then wait for this one
        s_add_u32 s30, s21, 1
        s_wait_alu 0xfffe
        s_min_u32 s30, s30, s28
        s_wait_alu 0xfffe
        s_lshl_b32 s30, s30, 13
        s_wait_alu 0xfffe
        v_add_u32 v207, s30, v198
        global_load_dwordx4 v[180:183], v207, s[60:61] offset:7680
        global_load_dwordx4 v[184:187], v207, s[62:63] offset:7680
        global_load_dwordx4 v[188:191], v207, s[64:65] offset:7680
        global_load_dwordx4 v[192:195], v207, s[66:67] offset:7680
        s_wait_loadcnt 0xc
        // a step past the row's last is asked for (clamped) and not summed
        s_add_u32 s29, s21, 1
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s29, s10
        s_cbranch_scc1 .Lskip1_12
        v_wmma_f32_16x16x16_f16 v[32:39], v[8:11], v[132:135], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[8:11], v[136:139], v[40:47]
        v_wmma_f32_16x16x16_f16 v[48:55], v[8:11], v[140:143], v[48:55]
        v_wmma_f32_16x16x16_f16 v[56:63], v[8:11], v[144:147], v[56:63]
        v_lshlrev_b32 v24, 9, v129
        v_lshlrev_b32 v26, 1, v129
        v_lshlrev_b32 v28, 5, v129
        v_lshrrev_b32 v30, 3, v129
        v_lshlrev_b32 v25, 12, v129
        v_lshlrev_b32 v27, 4, v129
        v_lshlrev_b32 v29, 8, v129
        v_and_b32 v25, s23, v25
        v_and_b32 v27, s23, v27
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v129
        v_and_or_b32 v12, v24, s22, v25
        v_and_or_b32 v13, v26, s22, v27
        v_and_or_b32 v14, v28, s22, v29
        v_and_or_b32 v15, v30, s22, v31
        v_pk_mul_f16 v12, v12, v22 op_sel_hi:[1,0]
        v_pk_mul_f16 v13, v13, v22 op_sel_hi:[1,0]
        v_pk_mul_f16 v14, v14, v22 op_sel_hi:[1,0]
        v_pk_mul_f16 v15, v15, v22 op_sel_hi:[1,0]
.Lskip1_12:
        // step s21 + 1, group 13: ask for the group 3 ahead, then wait for this one
        s_add_u32 s30, s21, 2
        s_wait_alu 0xfffe
        s_min_u32 s30, s30, s28
        s_wait_alu 0xfffe
        s_lshl_b32 s30, s30, 13
        s_wait_alu 0xfffe
        v_add_u32 v207, s30, v198
        global_load_dwordx4 v[132:135], v207, s[60:61] offset:0
        global_load_dwordx4 v[136:139], v207, s[62:63] offset:0
        global_load_dwordx4 v[140:143], v207, s[64:65] offset:0
        global_load_dwordx4 v[144:147], v207, s[66:67] offset:0
        s_wait_loadcnt 0xc
        // a step past the row's last is asked for (clamped) and not summed
        s_add_u32 s29, s21, 1
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s29, s10
        s_cbranch_scc1 .Lskip1_13
        v_wmma_f32_16x16x16_f16 v[32:39], v[12:15], v[148:151], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[12:15], v[152:155], v[40:47]
        v_wmma_f32_16x16x16_f16 v[48:55], v[12:15], v[156:159], v[48:55]
        v_wmma_f32_16x16x16_f16 v[56:63], v[12:15], v[160:163], v[56:63]
        v_lshlrev_b32 v24, 9, v130
        v_lshlrev_b32 v26, 1, v130
        v_lshlrev_b32 v28, 5, v130
        v_lshrrev_b32 v30, 3, v130
        v_lshlrev_b32 v25, 12, v130
        v_lshlrev_b32 v27, 4, v130
        v_lshlrev_b32 v29, 8, v130
        v_and_b32 v25, s23, v25
        v_and_b32 v27, s23, v27
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v130
        v_and_or_b32 v8, v24, s22, v25
        v_and_or_b32 v9, v26, s22, v27
        v_and_or_b32 v10, v28, s22, v29
        v_and_or_b32 v11, v30, s22, v31
        v_pk_mul_f16 v8, v8, v23 op_sel_hi:[1,0]
        v_pk_mul_f16 v9, v9, v23 op_sel_hi:[1,0]
        v_pk_mul_f16 v10, v10, v23 op_sel_hi:[1,0]
        v_pk_mul_f16 v11, v11, v23 op_sel_hi:[1,0]
.Lskip1_13:
        // step s21 + 1, group 14: ask for the group 3 ahead, then wait for this one
        s_add_u32 s30, s21, 2
        s_wait_alu 0xfffe
        s_min_u32 s30, s30, s28
        s_wait_alu 0xfffe
        s_lshl_b32 s30, s30, 13
        s_wait_alu 0xfffe
        v_add_u32 v207, s30, v198
        global_load_dwordx4 v[148:151], v207, s[60:61] offset:512
        global_load_dwordx4 v[152:155], v207, s[62:63] offset:512
        global_load_dwordx4 v[156:159], v207, s[64:65] offset:512
        global_load_dwordx4 v[160:163], v207, s[66:67] offset:512
        s_wait_loadcnt 0xc
        // a step past the row's last is asked for (clamped) and not summed
        s_add_u32 s29, s21, 1
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s29, s10
        s_cbranch_scc1 .Lskip1_14
        v_wmma_f32_16x16x16_f16 v[32:39], v[8:11], v[164:167], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[8:11], v[168:171], v[40:47]
        v_wmma_f32_16x16x16_f16 v[48:55], v[8:11], v[172:175], v[48:55]
        v_wmma_f32_16x16x16_f16 v[56:63], v[8:11], v[176:179], v[56:63]
        v_lshlrev_b32 v24, 9, v131
        v_lshlrev_b32 v26, 1, v131
        v_lshlrev_b32 v28, 5, v131
        v_lshrrev_b32 v30, 3, v131
        v_lshlrev_b32 v25, 12, v131
        v_lshlrev_b32 v27, 4, v131
        v_lshlrev_b32 v29, 8, v131
        v_and_b32 v25, s23, v25
        v_and_b32 v27, s23, v27
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v131
        v_and_or_b32 v12, v24, s22, v25
        v_and_or_b32 v13, v26, s22, v27
        v_and_or_b32 v14, v28, s22, v29
        v_and_or_b32 v15, v30, s22, v31
        v_pk_mul_f16 v12, v12, v23 op_sel_hi:[1,0]
        v_pk_mul_f16 v13, v13, v23 op_sel_hi:[1,0]
        v_pk_mul_f16 v14, v14, v23 op_sel_hi:[1,0]
        v_pk_mul_f16 v15, v15, v23 op_sel_hi:[1,0]
.Lskip1_14:
        // step s21 + 1, group 15: ask for the group 3 ahead, then wait for this one
        s_add_u32 s30, s21, 2
        s_wait_alu 0xfffe
        s_min_u32 s30, s30, s28
        s_wait_alu 0xfffe
        s_lshl_b32 s30, s30, 13
        s_wait_alu 0xfffe
        v_add_u32 v207, s30, v198
        global_load_dwordx4 v[164:167], v207, s[60:61] offset:1024
        global_load_dwordx4 v[168:171], v207, s[62:63] offset:1024
        global_load_dwordx4 v[172:175], v207, s[64:65] offset:1024
        global_load_dwordx4 v[176:179], v207, s[66:67] offset:1024
        s_wait_loadcnt 0xc
        // a step past the row's last is asked for (clamped) and not summed
        s_add_u32 s29, s21, 1
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s29, s10
        s_cbranch_scc1 .Lskip1_15
        v_wmma_f32_16x16x16_f16 v[32:39], v[12:15], v[180:183], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[12:15], v[184:187], v[40:47]
        v_wmma_f32_16x16x16_f16 v[48:55], v[12:15], v[188:191], v[48:55]
        v_wmma_f32_16x16x16_f16 v[56:63], v[12:15], v[192:195], v[56:63]
.Lskip1_15:
        s_add_u32 s21, s21, 2
        s_cmp_lt_u32 s21, s10
        s_cbranch_scc1 .Lsteps
        // the loads still out past the last step are clamped re-reads; let them land
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        // a cut sum's last piece joins the pair sums kept, in the balanced tree's order
        s_cmp_eq_u32 s32, 0
        s_cbranch_scc1 .Lwhole
        v_add_f32 v32, v64, v32
        v_add_f32 v33, v65, v33
        v_add_f32 v34, v66, v34
        v_add_f32 v35, v67, v35
        v_add_f32 v36, v68, v36
        v_add_f32 v37, v69, v37
        v_add_f32 v38, v70, v38
        v_add_f32 v39, v71, v39
        v_add_f32 v40, v72, v40
        v_add_f32 v41, v73, v41
        v_add_f32 v42, v74, v42
        v_add_f32 v43, v75, v43
        v_add_f32 v44, v76, v44
        v_add_f32 v45, v77, v45
        v_add_f32 v46, v78, v46
        v_add_f32 v47, v79, v47
        v_add_f32 v48, v80, v48
        v_add_f32 v49, v81, v49
        v_add_f32 v50, v82, v50
        v_add_f32 v51, v83, v51
        v_add_f32 v52, v84, v52
        v_add_f32 v53, v85, v53
        v_add_f32 v54, v86, v54
        v_add_f32 v55, v87, v55
        v_add_f32 v56, v88, v56
        v_add_f32 v57, v89, v57
        v_add_f32 v58, v90, v58
        v_add_f32 v59, v91, v59
        v_add_f32 v60, v92, v60
        v_add_f32 v61, v93, v61
        v_add_f32 v62, v94, v62
        v_add_f32 v63, v95, v63
        s_cmp_lt_u32 s50, 2
        s_cbranch_scc1 .Lwhole
        // the pair sums were stored by this lane; they are loaded back once written
        s_wait_storecnt 0x0
        s_cmp_lt_u32 s50, 3
        s_cbranch_scc0 .Leight
        // four pieces: (P0 + P1) + (P2 + P3)
        v_lshlrev_b32 v203, 3, v4
        v_add_u32 v202, v199, v203
        v_add_u32 v201, v200, v3
        v_mul_lo_u32 v201, s11, v201
        v_add_u32 v201, v202, v201
        v_lshlrev_b32 v201, 2, v201
        global_load_dwordx4 v[96:99], v201, s[56:57]
        global_load_dwordx4 v[100:103], v201, s[56:57] offset:16
        v_add_u32 v201, v200, v3
        v_add_u32 v201, 16, v201
        v_mul_lo_u32 v201, s11, v201
        v_add_u32 v201, v202, v201
        v_lshlrev_b32 v201, 2, v201
        global_load_dwordx4 v[104:107], v201, s[56:57]
        global_load_dwordx4 v[108:111], v201, s[56:57] offset:16
        v_add_u32 v201, v200, v3
        v_add_u32 v201, 32, v201
        v_mul_lo_u32 v201, s11, v201
        v_add_u32 v201, v202, v201
        v_lshlrev_b32 v201, 2, v201
        global_load_dwordx4 v[112:115], v201, s[56:57]
        global_load_dwordx4 v[116:119], v201, s[56:57] offset:16
        v_add_u32 v201, v200, v3
        v_add_u32 v201, 48, v201
        v_mul_lo_u32 v201, s11, v201
        v_add_u32 v201, v202, v201
        v_lshlrev_b32 v201, 2, v201
        global_load_dwordx4 v[120:123], v201, s[56:57]
        global_load_dwordx4 v[124:127], v201, s[56:57] offset:16
        s_wait_loadcnt 0x0
        v_add_f32 v32, v96, v32
        v_add_f32 v33, v97, v33
        v_add_f32 v34, v98, v34
        v_add_f32 v35, v99, v35
        v_add_f32 v36, v100, v36
        v_add_f32 v37, v101, v37
        v_add_f32 v38, v102, v38
        v_add_f32 v39, v103, v39
        v_add_f32 v40, v104, v40
        v_add_f32 v41, v105, v41
        v_add_f32 v42, v106, v42
        v_add_f32 v43, v107, v43
        v_add_f32 v44, v108, v44
        v_add_f32 v45, v109, v45
        v_add_f32 v46, v110, v46
        v_add_f32 v47, v111, v47
        v_add_f32 v48, v112, v48
        v_add_f32 v49, v113, v49
        v_add_f32 v50, v114, v50
        v_add_f32 v51, v115, v51
        v_add_f32 v52, v116, v52
        v_add_f32 v53, v117, v53
        v_add_f32 v54, v118, v54
        v_add_f32 v55, v119, v55
        v_add_f32 v56, v120, v56
        v_add_f32 v57, v121, v57
        v_add_f32 v58, v122, v58
        v_add_f32 v59, v123, v59
        v_add_f32 v60, v124, v60
        v_add_f32 v61, v125, v61
        v_add_f32 v62, v126, v62
        v_add_f32 v63, v127, v63
        s_branch .Lwhole
.Leight:
        // eight pieces: ((P0 + P1) + (P2 + P3)) + ((P4 + P5) + (P6 + P7))
        v_lshlrev_b32 v203, 3, v4
        v_add_u32 v202, v199, v203
        v_add_u32 v201, v200, v3
        v_mul_lo_u32 v201, s11, v201
        v_add_u32 v201, v202, v201
        v_lshlrev_b32 v201, 2, v201
        global_load_dwordx4 v[96:99], v201, s[38:39]
        global_load_dwordx4 v[100:103], v201, s[38:39] offset:16
        v_add_u32 v201, v200, v3
        v_add_u32 v201, 16, v201
        v_mul_lo_u32 v201, s11, v201
        v_add_u32 v201, v202, v201
        v_lshlrev_b32 v201, 2, v201
        global_load_dwordx4 v[104:107], v201, s[38:39]
        global_load_dwordx4 v[108:111], v201, s[38:39] offset:16
        v_add_u32 v201, v200, v3
        v_add_u32 v201, 32, v201
        v_mul_lo_u32 v201, s11, v201
        v_add_u32 v201, v202, v201
        v_lshlrev_b32 v201, 2, v201
        global_load_dwordx4 v[112:115], v201, s[38:39]
        global_load_dwordx4 v[116:119], v201, s[38:39] offset:16
        v_add_u32 v201, v200, v3
        v_add_u32 v201, 48, v201
        v_mul_lo_u32 v201, s11, v201
        v_add_u32 v201, v202, v201
        v_lshlrev_b32 v201, 2, v201
        global_load_dwordx4 v[120:123], v201, s[38:39]
        global_load_dwordx4 v[124:127], v201, s[38:39] offset:16
        v_lshlrev_b32 v203, 3, v4
        v_add_u32 v202, v199, v203
        v_add_u32 v201, v200, v3
        v_mul_lo_u32 v201, s11, v201
        v_add_u32 v201, v202, v201
        v_lshlrev_b32 v201, 2, v201
        global_load_dwordx4 v[128:131], v201, s[56:57]
        global_load_dwordx4 v[132:135], v201, s[56:57] offset:16
        v_add_u32 v201, v200, v3
        v_add_u32 v201, 16, v201
        v_mul_lo_u32 v201, s11, v201
        v_add_u32 v201, v202, v201
        v_lshlrev_b32 v201, 2, v201
        global_load_dwordx4 v[136:139], v201, s[56:57]
        global_load_dwordx4 v[140:143], v201, s[56:57] offset:16
        v_add_u32 v201, v200, v3
        v_add_u32 v201, 32, v201
        v_mul_lo_u32 v201, s11, v201
        v_add_u32 v201, v202, v201
        v_lshlrev_b32 v201, 2, v201
        global_load_dwordx4 v[144:147], v201, s[56:57]
        global_load_dwordx4 v[148:151], v201, s[56:57] offset:16
        v_add_u32 v201, v200, v3
        v_add_u32 v201, 48, v201
        v_mul_lo_u32 v201, s11, v201
        v_add_u32 v201, v202, v201
        v_lshlrev_b32 v201, 2, v201
        global_load_dwordx4 v[152:155], v201, s[56:57]
        global_load_dwordx4 v[156:159], v201, s[56:57] offset:16
        v_lshlrev_b32 v203, 3, v4
        v_add_u32 v202, v199, v203
        v_add_u32 v201, v200, v3
        v_mul_lo_u32 v201, s11, v201
        v_add_u32 v201, v202, v201
        v_lshlrev_b32 v201, 2, v201
        global_load_dwordx4 v[160:163], v201, s[58:59]
        global_load_dwordx4 v[164:167], v201, s[58:59] offset:16
        v_add_u32 v201, v200, v3
        v_add_u32 v201, 16, v201
        v_mul_lo_u32 v201, s11, v201
        v_add_u32 v201, v202, v201
        v_lshlrev_b32 v201, 2, v201
        global_load_dwordx4 v[168:171], v201, s[58:59]
        global_load_dwordx4 v[172:175], v201, s[58:59] offset:16
        v_add_u32 v201, v200, v3
        v_add_u32 v201, 32, v201
        v_mul_lo_u32 v201, s11, v201
        v_add_u32 v201, v202, v201
        v_lshlrev_b32 v201, 2, v201
        global_load_dwordx4 v[176:179], v201, s[58:59]
        global_load_dwordx4 v[180:183], v201, s[58:59] offset:16
        v_add_u32 v201, v200, v3
        v_add_u32 v201, 48, v201
        v_mul_lo_u32 v201, s11, v201
        v_add_u32 v201, v202, v201
        v_lshlrev_b32 v201, 2, v201
        global_load_dwordx4 v[184:187], v201, s[58:59]
        global_load_dwordx4 v[188:191], v201, s[58:59] offset:16
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_add_f32 v32, v96, v32
        v_add_f32 v33, v97, v33
        v_add_f32 v34, v98, v34
        v_add_f32 v35, v99, v35
        v_add_f32 v36, v100, v36
        v_add_f32 v37, v101, v37
        v_add_f32 v38, v102, v38
        v_add_f32 v39, v103, v39
        v_add_f32 v40, v104, v40
        v_add_f32 v41, v105, v41
        v_add_f32 v42, v106, v42
        v_add_f32 v43, v107, v43
        v_add_f32 v44, v108, v44
        v_add_f32 v45, v109, v45
        v_add_f32 v46, v110, v46
        v_add_f32 v47, v111, v47
        v_add_f32 v48, v112, v48
        v_add_f32 v49, v113, v49
        v_add_f32 v50, v114, v50
        v_add_f32 v51, v115, v51
        v_add_f32 v52, v116, v52
        v_add_f32 v53, v117, v53
        v_add_f32 v54, v118, v54
        v_add_f32 v55, v119, v55
        v_add_f32 v56, v120, v56
        v_add_f32 v57, v121, v57
        v_add_f32 v58, v122, v58
        v_add_f32 v59, v123, v59
        v_add_f32 v60, v124, v60
        v_add_f32 v61, v125, v61
        v_add_f32 v62, v126, v62
        v_add_f32 v63, v127, v63
        v_add_f32 v128, v160, v128
        v_add_f32 v129, v161, v129
        v_add_f32 v130, v162, v130
        v_add_f32 v131, v163, v131
        v_add_f32 v132, v164, v132
        v_add_f32 v133, v165, v133
        v_add_f32 v134, v166, v134
        v_add_f32 v135, v167, v135
        v_add_f32 v136, v168, v136
        v_add_f32 v137, v169, v137
        v_add_f32 v138, v170, v138
        v_add_f32 v139, v171, v139
        v_add_f32 v140, v172, v140
        v_add_f32 v141, v173, v141
        v_add_f32 v142, v174, v142
        v_add_f32 v143, v175, v143
        v_add_f32 v144, v176, v144
        v_add_f32 v145, v177, v145
        v_add_f32 v146, v178, v146
        v_add_f32 v147, v179, v147
        v_add_f32 v148, v180, v148
        v_add_f32 v149, v181, v149
        v_add_f32 v150, v182, v150
        v_add_f32 v151, v183, v151
        v_add_f32 v152, v184, v152
        v_add_f32 v153, v185, v153
        v_add_f32 v154, v186, v154
        v_add_f32 v155, v187, v155
        v_add_f32 v156, v188, v156
        v_add_f32 v157, v189, v157
        v_add_f32 v158, v190, v158
        v_add_f32 v159, v191, v159
        v_add_f32 v32, v128, v32
        v_add_f32 v33, v129, v33
        v_add_f32 v34, v130, v34
        v_add_f32 v35, v131, v35
        v_add_f32 v36, v132, v36
        v_add_f32 v37, v133, v37
        v_add_f32 v38, v134, v38
        v_add_f32 v39, v135, v39
        v_add_f32 v40, v136, v40
        v_add_f32 v41, v137, v41
        v_add_f32 v42, v138, v42
        v_add_f32 v43, v139, v43
        v_add_f32 v44, v140, v44
        v_add_f32 v45, v141, v45
        v_add_f32 v46, v142, v46
        v_add_f32 v47, v143, v47
        v_add_f32 v48, v144, v48
        v_add_f32 v49, v145, v49
        v_add_f32 v50, v146, v50
        v_add_f32 v51, v147, v51
        v_add_f32 v52, v148, v52
        v_add_f32 v53, v149, v53
        v_add_f32 v54, v150, v54
        v_add_f32 v55, v151, v55
        v_add_f32 v56, v152, v56
        v_add_f32 v57, v153, v57
        v_add_f32 v58, v154, v58
        v_add_f32 v59, v155, v59
        v_add_f32 v60, v156, v60
        v_add_f32 v61, v157, v61
        v_add_f32 v62, v158, v62
        v_add_f32 v63, v159, v63
.Lwhole:
        // the residual the result is added to, when there is one (ACCUMULATE_ARGUMENT)
        s_cmp_eq_u32 s37, 0
        s_cbranch_scc1 .Lnoresidual
        v_lshlrev_b32 v203, 3, v4
        v_add_u32 v202, v199, v203
        v_add_u32 v201, v200, v3
        v_mul_lo_u32 v201, s11, v201
        v_add_u32 v201, v202, v201
        v_lshlrev_b32 v201, 2, v201
        global_load_dwordx4 v[96:99], v201, s[4:5]
        global_load_dwordx4 v[100:103], v201, s[4:5] offset:16
        v_add_u32 v201, v200, v3
        v_add_u32 v201, 16, v201
        v_mul_lo_u32 v201, s11, v201
        v_add_u32 v201, v202, v201
        v_lshlrev_b32 v201, 2, v201
        global_load_dwordx4 v[104:107], v201, s[4:5]
        global_load_dwordx4 v[108:111], v201, s[4:5] offset:16
        v_add_u32 v201, v200, v3
        v_add_u32 v201, 32, v201
        v_mul_lo_u32 v201, s11, v201
        v_add_u32 v201, v202, v201
        v_lshlrev_b32 v201, 2, v201
        global_load_dwordx4 v[112:115], v201, s[4:5]
        global_load_dwordx4 v[116:119], v201, s[4:5] offset:16
        v_add_u32 v201, v200, v3
        v_add_u32 v201, 48, v201
        v_mul_lo_u32 v201, s11, v201
        v_add_u32 v201, v202, v201
        v_lshlrev_b32 v201, 2, v201
        global_load_dwordx4 v[120:123], v201, s[4:5]
        global_load_dwordx4 v[124:127], v201, s[4:5] offset:16
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_add_f32 v32, v96, v32
        v_add_f32 v33, v97, v33
        v_add_f32 v34, v98, v34
        v_add_f32 v35, v99, v35
        v_add_f32 v36, v100, v36
        v_add_f32 v37, v101, v37
        v_add_f32 v38, v102, v38
        v_add_f32 v39, v103, v39
        v_add_f32 v40, v104, v40
        v_add_f32 v41, v105, v41
        v_add_f32 v42, v106, v42
        v_add_f32 v43, v107, v43
        v_add_f32 v44, v108, v44
        v_add_f32 v45, v109, v45
        v_add_f32 v46, v110, v46
        v_add_f32 v47, v111, v47
        v_add_f32 v48, v112, v48
        v_add_f32 v49, v113, v49
        v_add_f32 v50, v114, v50
        v_add_f32 v51, v115, v51
        v_add_f32 v52, v116, v52
        v_add_f32 v53, v117, v53
        v_add_f32 v54, v118, v54
        v_add_f32 v55, v119, v55
        v_add_f32 v56, v120, v56
        v_add_f32 v57, v121, v57
        v_add_f32 v58, v122, v58
        v_add_f32 v59, v123, v59
        v_add_f32 v60, v124, v60
        v_add_f32 v61, v125, v61
        v_add_f32 v62, v126, v62
        v_add_f32 v63, v127, v63
.Lnoresidual:
        // the result, token major
        v_lshlrev_b32 v203, 3, v4
        v_add_u32 v202, v199, v203
        v_add_u32 v201, v200, v3
        v_mul_lo_u32 v201, s11, v201
        v_add_u32 v201, v202, v201
        v_lshlrev_b32 v201, 2, v201
        global_store_dwordx4 v201, v[32:35], s[4:5]
        global_store_dwordx4 v201, v[36:39], s[4:5] offset:16
        v_add_u32 v201, v200, v3
        v_add_u32 v201, 16, v201
        v_mul_lo_u32 v201, s11, v201
        v_add_u32 v201, v202, v201
        v_lshlrev_b32 v201, 2, v201
        global_store_dwordx4 v201, v[40:43], s[4:5]
        global_store_dwordx4 v201, v[44:47], s[4:5] offset:16
        v_add_u32 v201, v200, v3
        v_add_u32 v201, 32, v201
        v_mul_lo_u32 v201, s11, v201
        v_add_u32 v201, v202, v201
        v_lshlrev_b32 v201, 2, v201
        global_store_dwordx4 v201, v[48:51], s[4:5]
        global_store_dwordx4 v201, v[52:55], s[4:5] offset:16
        v_add_u32 v201, v200, v3
        v_add_u32 v201, 48, v201
        v_mul_lo_u32 v201, s11, v201
        v_add_u32 v201, v202, v201
        v_lshlrev_b32 v201, 2, v201
        global_store_dwordx4 v201, v[56:59], s[4:5]
        global_store_dwordx4 v201, v[60:63], s[4:5] offset:16
        // the same rows into the mirror, when there is one (MIRROR_ARGUMENT), the pass's
        // real tokens only
        s_cmp_eq_u64 s[34:35], 0
        s_cbranch_scc1 .Lnomirror
        s_bitcmp1_b32 s33, 31
        s_cbranch_scc1 .Lmirrorbf16
        v_lshlrev_b32 v203, 3, v4
        v_add_u32 v202, v199, v203
        v_add_u32 v201, v200, v3
        v_cmp_gt_u32 vcc_lo, s33, v201
        s_and_saveexec_b32 s36, vcc_lo
        v_mul_lo_u32 v201, s11, v201
        v_add_u32 v201, v202, v201
        v_lshlrev_b32 v201, 2, v201
        global_store_dwordx4 v201, v[32:35], s[34:35]
        global_store_dwordx4 v201, v[36:39], s[34:35] offset:16
        s_mov_b32 exec_lo, s36
        v_add_u32 v201, v200, v3
        v_add_u32 v201, 16, v201
        v_cmp_gt_u32 vcc_lo, s33, v201
        s_and_saveexec_b32 s36, vcc_lo
        v_mul_lo_u32 v201, s11, v201
        v_add_u32 v201, v202, v201
        v_lshlrev_b32 v201, 2, v201
        global_store_dwordx4 v201, v[40:43], s[34:35]
        global_store_dwordx4 v201, v[44:47], s[34:35] offset:16
        s_mov_b32 exec_lo, s36
        v_add_u32 v201, v200, v3
        v_add_u32 v201, 32, v201
        v_cmp_gt_u32 vcc_lo, s33, v201
        s_and_saveexec_b32 s36, vcc_lo
        v_mul_lo_u32 v201, s11, v201
        v_add_u32 v201, v202, v201
        v_lshlrev_b32 v201, 2, v201
        global_store_dwordx4 v201, v[48:51], s[34:35]
        global_store_dwordx4 v201, v[52:55], s[34:35] offset:16
        s_mov_b32 exec_lo, s36
        v_add_u32 v201, v200, v3
        v_add_u32 v201, 48, v201
        v_cmp_gt_u32 vcc_lo, s33, v201
        s_and_saveexec_b32 s36, vcc_lo
        v_mul_lo_u32 v201, s11, v201
        v_add_u32 v201, v202, v201
        v_lshlrev_b32 v201, 2, v201
        global_store_dwordx4 v201, v[56:59], s[34:35]
        global_store_dwordx4 v201, v[60:63], s[34:35] offset:16
        s_mov_b32 exec_lo, s36
        s_branch .Lnomirror
        // the BF16 exchange: each value rounded to BF16, two bytes a value (MIRROR_BF16)
.Lmirrorbf16:
        s_bitset0_b32 s33, 31
        v_lshlrev_b32 v203, 3, v4
        v_add_u32 v202, v199, v203
        v_add_u32 v201, v200, v3
        v_cmp_gt_u32 vcc_lo, s33, v201
        s_and_saveexec_b32 s36, vcc_lo
        v_mul_lo_u32 v201, s11, v201
        v_add_u32 v201, v202, v201
        v_lshlrev_b32 v201, 2, v201
        v_bfe_u32 v96, v32, 16, 1
        v_add3_u32 v96, v32, v96, 0x7fff
        v_cmp_u_f32 vcc_lo, v32, v32
        v_cndmask_b32_e64 v96, v96, 0x7fc00000, vcc_lo
        v_bfe_u32 v97, v33, 16, 1
        v_add3_u32 v97, v33, v97, 0x7fff
        v_cmp_u_f32 vcc_lo, v33, v33
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v97, v97, 0x7fc00000, vcc_lo
        v_perm_b32 v32, v97, v96, 0x7060302
        v_bfe_u32 v96, v34, 16, 1
        v_add3_u32 v96, v34, v96, 0x7fff
        v_cmp_u_f32 vcc_lo, v34, v34
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v96, v96, 0x7fc00000, vcc_lo
        v_bfe_u32 v97, v35, 16, 1
        v_add3_u32 v97, v35, v97, 0x7fff
        v_cmp_u_f32 vcc_lo, v35, v35
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v97, v97, 0x7fc00000, vcc_lo
        v_perm_b32 v33, v97, v96, 0x7060302
        v_bfe_u32 v96, v36, 16, 1
        v_add3_u32 v96, v36, v96, 0x7fff
        v_cmp_u_f32 vcc_lo, v36, v36
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v96, v96, 0x7fc00000, vcc_lo
        v_bfe_u32 v97, v37, 16, 1
        v_add3_u32 v97, v37, v97, 0x7fff
        v_cmp_u_f32 vcc_lo, v37, v37
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v97, v97, 0x7fc00000, vcc_lo
        v_perm_b32 v34, v97, v96, 0x7060302
        v_bfe_u32 v96, v38, 16, 1
        v_add3_u32 v96, v38, v96, 0x7fff
        v_cmp_u_f32 vcc_lo, v38, v38
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v96, v96, 0x7fc00000, vcc_lo
        v_bfe_u32 v97, v39, 16, 1
        v_add3_u32 v97, v39, v97, 0x7fff
        v_cmp_u_f32 vcc_lo, v39, v39
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v97, v97, 0x7fc00000, vcc_lo
        v_perm_b32 v35, v97, v96, 0x7060302
        v_lshrrev_b32 v201, 1, v201
        global_store_dwordx4 v201, v[32:35], s[34:35]
        s_mov_b32 exec_lo, s36
        v_add_u32 v201, v200, v3
        v_add_u32 v201, 16, v201
        v_cmp_gt_u32 vcc_lo, s33, v201
        s_and_saveexec_b32 s36, vcc_lo
        v_mul_lo_u32 v201, s11, v201
        v_add_u32 v201, v202, v201
        v_lshlrev_b32 v201, 2, v201
        v_bfe_u32 v96, v40, 16, 1
        v_add3_u32 v96, v40, v96, 0x7fff
        v_cmp_u_f32 vcc_lo, v40, v40
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v96, v96, 0x7fc00000, vcc_lo
        v_bfe_u32 v97, v41, 16, 1
        v_add3_u32 v97, v41, v97, 0x7fff
        v_cmp_u_f32 vcc_lo, v41, v41
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v97, v97, 0x7fc00000, vcc_lo
        v_perm_b32 v40, v97, v96, 0x7060302
        v_bfe_u32 v96, v42, 16, 1
        v_add3_u32 v96, v42, v96, 0x7fff
        v_cmp_u_f32 vcc_lo, v42, v42
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v96, v96, 0x7fc00000, vcc_lo
        v_bfe_u32 v97, v43, 16, 1
        v_add3_u32 v97, v43, v97, 0x7fff
        v_cmp_u_f32 vcc_lo, v43, v43
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v97, v97, 0x7fc00000, vcc_lo
        v_perm_b32 v41, v97, v96, 0x7060302
        v_bfe_u32 v96, v44, 16, 1
        v_add3_u32 v96, v44, v96, 0x7fff
        v_cmp_u_f32 vcc_lo, v44, v44
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v96, v96, 0x7fc00000, vcc_lo
        v_bfe_u32 v97, v45, 16, 1
        v_add3_u32 v97, v45, v97, 0x7fff
        v_cmp_u_f32 vcc_lo, v45, v45
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v97, v97, 0x7fc00000, vcc_lo
        v_perm_b32 v42, v97, v96, 0x7060302
        v_bfe_u32 v96, v46, 16, 1
        v_add3_u32 v96, v46, v96, 0x7fff
        v_cmp_u_f32 vcc_lo, v46, v46
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v96, v96, 0x7fc00000, vcc_lo
        v_bfe_u32 v97, v47, 16, 1
        v_add3_u32 v97, v47, v97, 0x7fff
        v_cmp_u_f32 vcc_lo, v47, v47
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v97, v97, 0x7fc00000, vcc_lo
        v_perm_b32 v43, v97, v96, 0x7060302
        v_lshrrev_b32 v201, 1, v201
        global_store_dwordx4 v201, v[40:43], s[34:35]
        s_mov_b32 exec_lo, s36
        v_add_u32 v201, v200, v3
        v_add_u32 v201, 32, v201
        v_cmp_gt_u32 vcc_lo, s33, v201
        s_and_saveexec_b32 s36, vcc_lo
        v_mul_lo_u32 v201, s11, v201
        v_add_u32 v201, v202, v201
        v_lshlrev_b32 v201, 2, v201
        v_bfe_u32 v96, v48, 16, 1
        v_add3_u32 v96, v48, v96, 0x7fff
        v_cmp_u_f32 vcc_lo, v48, v48
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v96, v96, 0x7fc00000, vcc_lo
        v_bfe_u32 v97, v49, 16, 1
        v_add3_u32 v97, v49, v97, 0x7fff
        v_cmp_u_f32 vcc_lo, v49, v49
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v97, v97, 0x7fc00000, vcc_lo
        v_perm_b32 v48, v97, v96, 0x7060302
        v_bfe_u32 v96, v50, 16, 1
        v_add3_u32 v96, v50, v96, 0x7fff
        v_cmp_u_f32 vcc_lo, v50, v50
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v96, v96, 0x7fc00000, vcc_lo
        v_bfe_u32 v97, v51, 16, 1
        v_add3_u32 v97, v51, v97, 0x7fff
        v_cmp_u_f32 vcc_lo, v51, v51
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v97, v97, 0x7fc00000, vcc_lo
        v_perm_b32 v49, v97, v96, 0x7060302
        v_bfe_u32 v96, v52, 16, 1
        v_add3_u32 v96, v52, v96, 0x7fff
        v_cmp_u_f32 vcc_lo, v52, v52
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v96, v96, 0x7fc00000, vcc_lo
        v_bfe_u32 v97, v53, 16, 1
        v_add3_u32 v97, v53, v97, 0x7fff
        v_cmp_u_f32 vcc_lo, v53, v53
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v97, v97, 0x7fc00000, vcc_lo
        v_perm_b32 v50, v97, v96, 0x7060302
        v_bfe_u32 v96, v54, 16, 1
        v_add3_u32 v96, v54, v96, 0x7fff
        v_cmp_u_f32 vcc_lo, v54, v54
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v96, v96, 0x7fc00000, vcc_lo
        v_bfe_u32 v97, v55, 16, 1
        v_add3_u32 v97, v55, v97, 0x7fff
        v_cmp_u_f32 vcc_lo, v55, v55
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v97, v97, 0x7fc00000, vcc_lo
        v_perm_b32 v51, v97, v96, 0x7060302
        v_lshrrev_b32 v201, 1, v201
        global_store_dwordx4 v201, v[48:51], s[34:35]
        s_mov_b32 exec_lo, s36
        v_add_u32 v201, v200, v3
        v_add_u32 v201, 48, v201
        v_cmp_gt_u32 vcc_lo, s33, v201
        s_and_saveexec_b32 s36, vcc_lo
        v_mul_lo_u32 v201, s11, v201
        v_add_u32 v201, v202, v201
        v_lshlrev_b32 v201, 2, v201
        v_bfe_u32 v96, v56, 16, 1
        v_add3_u32 v96, v56, v96, 0x7fff
        v_cmp_u_f32 vcc_lo, v56, v56
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v96, v96, 0x7fc00000, vcc_lo
        v_bfe_u32 v97, v57, 16, 1
        v_add3_u32 v97, v57, v97, 0x7fff
        v_cmp_u_f32 vcc_lo, v57, v57
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v97, v97, 0x7fc00000, vcc_lo
        v_perm_b32 v56, v97, v96, 0x7060302
        v_bfe_u32 v96, v58, 16, 1
        v_add3_u32 v96, v58, v96, 0x7fff
        v_cmp_u_f32 vcc_lo, v58, v58
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v96, v96, 0x7fc00000, vcc_lo
        v_bfe_u32 v97, v59, 16, 1
        v_add3_u32 v97, v59, v97, 0x7fff
        v_cmp_u_f32 vcc_lo, v59, v59
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v97, v97, 0x7fc00000, vcc_lo
        v_perm_b32 v57, v97, v96, 0x7060302
        v_bfe_u32 v96, v60, 16, 1
        v_add3_u32 v96, v60, v96, 0x7fff
        v_cmp_u_f32 vcc_lo, v60, v60
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v96, v96, 0x7fc00000, vcc_lo
        v_bfe_u32 v97, v61, 16, 1
        v_add3_u32 v97, v61, v97, 0x7fff
        v_cmp_u_f32 vcc_lo, v61, v61
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v97, v97, 0x7fc00000, vcc_lo
        v_perm_b32 v58, v97, v96, 0x7060302
        v_bfe_u32 v96, v62, 16, 1
        v_add3_u32 v96, v62, v96, 0x7fff
        v_cmp_u_f32 vcc_lo, v62, v62
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v96, v96, 0x7fc00000, vcc_lo
        v_bfe_u32 v97, v63, 16, 1
        v_add3_u32 v97, v63, v97, 0x7fff
        v_cmp_u_f32 vcc_lo, v63, v63
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v97, v97, 0x7fc00000, vcc_lo
        v_perm_b32 v59, v97, v96, 0x7060302
        v_lshrrev_b32 v201, 1, v201
        global_store_dwordx4 v201, v[56:59], s[34:35]
        s_mov_b32 exec_lo, s36
.Lnomirror:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_endpgm
