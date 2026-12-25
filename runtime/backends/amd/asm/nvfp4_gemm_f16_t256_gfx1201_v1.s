// =============================================================================
// File: nvfp4_gemm_f16_t256_gfx1201_v1.s
// Description: gfx1201 NVFP4 matrix product of a prompt pass on half-precision WMMA: four waves multiply the same thirty-two rows over four sixty-four-token spans, and each group of sixteen contraction values is unpacked once by one wave and shared with the others through the group segment. The four-bit E2M1 code is placed bit for bit into a half-precision number, where it reads as its own value times 2^-14; the E4M3 group scale is converted by the card's FP8 convert, multiplied by the tensor's scale times 2^14 and applied by one packed multiply, so a single accumulator carries the contraction (two, added at the end, when the host cuts the row's sum).
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj nvfp4_gemm_f16_t256_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx2 s[12:13], s[0:1], 0x20
        s_load_dword s24, s[0:1], 0x60
        s_load_dword s25, s[0:1], 0x78
        s_load_dword s32, s[0:1], 0x68
        // the mirror and the tokens it takes (TF-P02-095 S13; zero for none)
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
        // where a cut sum's first half is kept: the output, unless the host names rows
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
        s_lshl_b32 s19, s15, 8
        // A shift of zero is row-major and anything else is a group stride with an offset
        // inside it, exactly as for the other resident products.
        s_mul_i32 s18, s10, 144
        s_lshl_b32 s18, s18, s25
        s_lshl_b32 s26, 144, s25
        s_lshl_b32 s27, 1, s25
        s_add_i32 s27, s27, -1
        s_mul_i32 s20, s10, 8192
        // the magnitude field and the sign bit of both halves of a register
        s_mov_b32 s22, 0x0e000e00
        s_mov_b32 s23, 0x80008000
        // every wave the same rows; wave w the w-th 64 tokens of the workgroup's
        v_mov_b32 v214, s17
        v_mul_u32_u24 v215, 64, v2
        v_add_u32 v215, s19, v215
        // this lane's half of every group: sixty-four bytes a half, after the scales; and
        // the wave's own group of each exchange, four bytes a group
        v_lshlrev_b32 v217, 6, v4
        v_lshlrev_b32 v219, 2, v2
        v_add_u32 v217, v219, v217
        // row tile 0
        v_add_u32 v216, v214, v3
        v_lshrrev_b32 v218, s25, v216
        v_mul_lo_u32 v202, s18, v218
        v_and_b32 v218, s27, v216
        v_mul_u32_u24 v218, 144, v218
        v_add_u32 v202, v218, v202
        v_add_u32 v204, v217, v202
        // row tile 1
        v_add_u32 v216, v214, v3
        v_add_u32 v216, 16, v216
        v_lshrrev_b32 v218, s25, v216
        v_mul_lo_u32 v203, s18, v218
        v_and_b32 v218, s27, v216
        v_mul_u32_u24 v218, 144, v218
        v_add_u32 v203, v218, v203
        v_add_u32 v205, v217, v203
        // The activation tile is stored lane-major, as for the wide product.
        v_lshlrev_b32 v218, 4, v1
        v_lshrrev_b32 v219, 4, v215
        v_add_u32 v216, 0, v219
        v_mul_lo_u32 v206, s20, v216
        v_add_u32 v206, v218, v206
        v_add_u32 v210, 0x1000, v206
        v_add_u32 v216, 1, v219
        v_mul_lo_u32 v207, s20, v216
        v_add_u32 v207, v218, v207
        v_add_u32 v211, 0x1000, v207
        v_add_u32 v216, 2, v219
        v_mul_lo_u32 v208, s20, v216
        v_add_u32 v208, v218, v208
        v_add_u32 v212, 0x1000, v208
        v_add_u32 v216, 3, v219
        v_mul_lo_u32 v209, s20, v216
        v_add_u32 v209, v218, v209
        v_add_u32 v213, 0x1000, v209
        // Group segment addresses: a lane's sixteen bytes of an operand; the store adds the
        // wave's group of the exchange. The block of a wave's group is 2q + w / 2, whose
        // byte in the scale dword is 2q mod 4 + w / 2.
        v_lshlrev_b32 v221, 4, v1
        v_mul_u32_u24 v220, 1024, v2
        v_add_u32 v220, v221, v220
        // NVFP4: the wave's group of exchange e is group 4e + w, byte w of scale dword e
        v_lshlrev_b32 v222, 3, v2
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
        s_mov_b32 s21, 0
.Lsuperblock:
        // a piece ends at this step (SPLIT_ARGUMENT): it joins the levels its number
        // carries through and is kept at the first free one, and the next starts from zero
        s_wait_alu 0xfffe
        s_cmp_eq_u32 s21, s52
        s_cbranch_scc0 .Lstep_body
        s_bitcmp1_b32 s51, 0
        s_cbranch_scc1 .Lcut_carry0
        v_lshlrev_b32 v218, 3, v4
        v_add_u32 v216, v215, v3
        v_mul_lo_u32 v216, s11, v216
        v_add_u32 v217, v214, v218
        v_add_u32 v216, v217, v216
        v_lshlrev_b32 v216, 2, v216
        global_store_dwordx4 v216, v[8:11], s[38:39]
        global_store_dwordx4 v216, v[12:15], s[38:39] offset:16
        v_add_u32 v216, v215, v3
        v_add_u32 v216, 16, v216
        v_mul_lo_u32 v216, s11, v216
        v_add_u32 v217, v214, v218
        v_add_u32 v216, v217, v216
        v_lshlrev_b32 v216, 2, v216
        global_store_dwordx4 v216, v[16:19], s[38:39]
        global_store_dwordx4 v216, v[20:23], s[38:39] offset:16
        v_add_u32 v216, v215, v3
        v_add_u32 v216, 32, v216
        v_mul_lo_u32 v216, s11, v216
        v_add_u32 v217, v214, v218
        v_add_u32 v216, v217, v216
        v_lshlrev_b32 v216, 2, v216
        global_store_dwordx4 v216, v[24:27], s[38:39]
        global_store_dwordx4 v216, v[28:31], s[38:39] offset:16
        v_add_u32 v216, v215, v3
        v_add_u32 v216, 48, v216
        v_mul_lo_u32 v216, s11, v216
        v_add_u32 v217, v214, v218
        v_add_u32 v216, v217, v216
        v_lshlrev_b32 v216, 2, v216
        global_store_dwordx4 v216, v[32:35], s[38:39]
        global_store_dwordx4 v216, v[36:39], s[38:39] offset:16
        v_add_u32 v216, v215, v3
        v_mul_lo_u32 v216, s11, v216
        v_add_u32 v217, v214, v218
        v_add_u32 v217, 16, v217
        v_add_u32 v216, v217, v216
        v_lshlrev_b32 v216, 2, v216
        global_store_dwordx4 v216, v[40:43], s[38:39]
        global_store_dwordx4 v216, v[44:47], s[38:39] offset:16
        v_add_u32 v216, v215, v3
        v_add_u32 v216, 16, v216
        v_mul_lo_u32 v216, s11, v216
        v_add_u32 v217, v214, v218
        v_add_u32 v217, 16, v217
        v_add_u32 v216, v217, v216
        v_lshlrev_b32 v216, 2, v216
        global_store_dwordx4 v216, v[48:51], s[38:39]
        global_store_dwordx4 v216, v[52:55], s[38:39] offset:16
        v_add_u32 v216, v215, v3
        v_add_u32 v216, 32, v216
        v_mul_lo_u32 v216, s11, v216
        v_add_u32 v217, v214, v218
        v_add_u32 v217, 16, v217
        v_add_u32 v216, v217, v216
        v_lshlrev_b32 v216, 2, v216
        global_store_dwordx4 v216, v[56:59], s[38:39]
        global_store_dwordx4 v216, v[60:63], s[38:39] offset:16
        v_add_u32 v216, v215, v3
        v_add_u32 v216, 48, v216
        v_mul_lo_u32 v216, s11, v216
        v_add_u32 v217, v214, v218
        v_add_u32 v217, 16, v217
        v_add_u32 v216, v217, v216
        v_lshlrev_b32 v216, 2, v216
        global_store_dwordx4 v216, v[64:67], s[38:39]
        global_store_dwordx4 v216, v[68:71], s[38:39] offset:16
        s_branch .Lcut_kept
.Lcut_carry0:
        v_lshlrev_b32 v218, 3, v4
        v_add_u32 v216, v215, v3
        v_mul_lo_u32 v216, s11, v216
        v_add_u32 v217, v214, v218
        v_add_u32 v216, v217, v216
        v_lshlrev_b32 v216, 2, v216
        global_load_dwordx4 v[72:75], v216, s[38:39]
        global_load_dwordx4 v[76:79], v216, s[38:39] offset:16
        v_add_u32 v216, v215, v3
        v_add_u32 v216, 16, v216
        v_mul_lo_u32 v216, s11, v216
        v_add_u32 v217, v214, v218
        v_add_u32 v216, v217, v216
        v_lshlrev_b32 v216, 2, v216
        global_load_dwordx4 v[80:83], v216, s[38:39]
        global_load_dwordx4 v[84:87], v216, s[38:39] offset:16
        v_add_u32 v216, v215, v3
        v_add_u32 v216, 32, v216
        v_mul_lo_u32 v216, s11, v216
        v_add_u32 v217, v214, v218
        v_add_u32 v216, v217, v216
        v_lshlrev_b32 v216, 2, v216
        global_load_dwordx4 v[88:91], v216, s[38:39]
        global_load_dwordx4 v[92:95], v216, s[38:39] offset:16
        v_add_u32 v216, v215, v3
        v_add_u32 v216, 48, v216
        v_mul_lo_u32 v216, s11, v216
        v_add_u32 v217, v214, v218
        v_add_u32 v216, v217, v216
        v_lshlrev_b32 v216, 2, v216
        global_load_dwordx4 v[96:99], v216, s[38:39]
        global_load_dwordx4 v[100:103], v216, s[38:39] offset:16
        v_add_u32 v216, v215, v3
        v_mul_lo_u32 v216, s11, v216
        v_add_u32 v217, v214, v218
        v_add_u32 v217, 16, v217
        v_add_u32 v216, v217, v216
        v_lshlrev_b32 v216, 2, v216
        global_load_dwordx4 v[104:107], v216, s[38:39]
        global_load_dwordx4 v[108:111], v216, s[38:39] offset:16
        v_add_u32 v216, v215, v3
        v_add_u32 v216, 16, v216
        v_mul_lo_u32 v216, s11, v216
        v_add_u32 v217, v214, v218
        v_add_u32 v217, 16, v217
        v_add_u32 v216, v217, v216
        v_lshlrev_b32 v216, 2, v216
        global_load_dwordx4 v[112:115], v216, s[38:39]
        global_load_dwordx4 v[116:119], v216, s[38:39] offset:16
        v_add_u32 v216, v215, v3
        v_add_u32 v216, 32, v216
        v_mul_lo_u32 v216, s11, v216
        v_add_u32 v217, v214, v218
        v_add_u32 v217, 16, v217
        v_add_u32 v216, v217, v216
        v_lshlrev_b32 v216, 2, v216
        global_load_dwordx4 v[120:123], v216, s[38:39]
        global_load_dwordx4 v[124:127], v216, s[38:39] offset:16
        v_add_u32 v216, v215, v3
        v_add_u32 v216, 48, v216
        v_mul_lo_u32 v216, s11, v216
        v_add_u32 v217, v214, v218
        v_add_u32 v217, 16, v217
        v_add_u32 v216, v217, v216
        v_lshlrev_b32 v216, 2, v216
        global_load_dwordx4 v[128:131], v216, s[38:39]
        global_load_dwordx4 v[132:135], v216, s[38:39] offset:16
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_add_f32 v8, v72, v8
        v_add_f32 v9, v73, v9
        v_add_f32 v10, v74, v10
        v_add_f32 v11, v75, v11
        v_add_f32 v12, v76, v12
        v_add_f32 v13, v77, v13
        v_add_f32 v14, v78, v14
        v_add_f32 v15, v79, v15
        v_add_f32 v16, v80, v16
        v_add_f32 v17, v81, v17
        v_add_f32 v18, v82, v18
        v_add_f32 v19, v83, v19
        v_add_f32 v20, v84, v20
        v_add_f32 v21, v85, v21
        v_add_f32 v22, v86, v22
        v_add_f32 v23, v87, v23
        v_add_f32 v24, v88, v24
        v_add_f32 v25, v89, v25
        v_add_f32 v26, v90, v26
        v_add_f32 v27, v91, v27
        v_add_f32 v28, v92, v28
        v_add_f32 v29, v93, v29
        v_add_f32 v30, v94, v30
        v_add_f32 v31, v95, v31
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
        v_add_f32 v64, v128, v64
        v_add_f32 v65, v129, v65
        v_add_f32 v66, v130, v66
        v_add_f32 v67, v131, v67
        v_add_f32 v68, v132, v68
        v_add_f32 v69, v133, v69
        v_add_f32 v70, v134, v70
        v_add_f32 v71, v135, v71
        s_bitcmp1_b32 s51, 1
        s_cbranch_scc1 .Lcut_carry1
        v_lshlrev_b32 v218, 3, v4
        v_add_u32 v216, v215, v3
        v_mul_lo_u32 v216, s11, v216
        v_add_u32 v217, v214, v218
        v_add_u32 v216, v217, v216
        v_lshlrev_b32 v216, 2, v216
        global_store_dwordx4 v216, v[8:11], s[56:57]
        global_store_dwordx4 v216, v[12:15], s[56:57] offset:16
        v_add_u32 v216, v215, v3
        v_add_u32 v216, 16, v216
        v_mul_lo_u32 v216, s11, v216
        v_add_u32 v217, v214, v218
        v_add_u32 v216, v217, v216
        v_lshlrev_b32 v216, 2, v216
        global_store_dwordx4 v216, v[16:19], s[56:57]
        global_store_dwordx4 v216, v[20:23], s[56:57] offset:16
        v_add_u32 v216, v215, v3
        v_add_u32 v216, 32, v216
        v_mul_lo_u32 v216, s11, v216
        v_add_u32 v217, v214, v218
        v_add_u32 v216, v217, v216
        v_lshlrev_b32 v216, 2, v216
        global_store_dwordx4 v216, v[24:27], s[56:57]
        global_store_dwordx4 v216, v[28:31], s[56:57] offset:16
        v_add_u32 v216, v215, v3
        v_add_u32 v216, 48, v216
        v_mul_lo_u32 v216, s11, v216
        v_add_u32 v217, v214, v218
        v_add_u32 v216, v217, v216
        v_lshlrev_b32 v216, 2, v216
        global_store_dwordx4 v216, v[32:35], s[56:57]
        global_store_dwordx4 v216, v[36:39], s[56:57] offset:16
        v_add_u32 v216, v215, v3
        v_mul_lo_u32 v216, s11, v216
        v_add_u32 v217, v214, v218
        v_add_u32 v217, 16, v217
        v_add_u32 v216, v217, v216
        v_lshlrev_b32 v216, 2, v216
        global_store_dwordx4 v216, v[40:43], s[56:57]
        global_store_dwordx4 v216, v[44:47], s[56:57] offset:16
        v_add_u32 v216, v215, v3
        v_add_u32 v216, 16, v216
        v_mul_lo_u32 v216, s11, v216
        v_add_u32 v217, v214, v218
        v_add_u32 v217, 16, v217
        v_add_u32 v216, v217, v216
        v_lshlrev_b32 v216, 2, v216
        global_store_dwordx4 v216, v[48:51], s[56:57]
        global_store_dwordx4 v216, v[52:55], s[56:57] offset:16
        v_add_u32 v216, v215, v3
        v_add_u32 v216, 32, v216
        v_mul_lo_u32 v216, s11, v216
        v_add_u32 v217, v214, v218
        v_add_u32 v217, 16, v217
        v_add_u32 v216, v217, v216
        v_lshlrev_b32 v216, 2, v216
        global_store_dwordx4 v216, v[56:59], s[56:57]
        global_store_dwordx4 v216, v[60:63], s[56:57] offset:16
        v_add_u32 v216, v215, v3
        v_add_u32 v216, 48, v216
        v_mul_lo_u32 v216, s11, v216
        v_add_u32 v217, v214, v218
        v_add_u32 v217, 16, v217
        v_add_u32 v216, v217, v216
        v_lshlrev_b32 v216, 2, v216
        global_store_dwordx4 v216, v[64:67], s[56:57]
        global_store_dwordx4 v216, v[68:71], s[56:57] offset:16
        s_branch .Lcut_kept
.Lcut_carry1:
        v_lshlrev_b32 v218, 3, v4
        v_add_u32 v216, v215, v3
        v_mul_lo_u32 v216, s11, v216
        v_add_u32 v217, v214, v218
        v_add_u32 v216, v217, v216
        v_lshlrev_b32 v216, 2, v216
        global_load_dwordx4 v[72:75], v216, s[56:57]
        global_load_dwordx4 v[76:79], v216, s[56:57] offset:16
        v_add_u32 v216, v215, v3
        v_add_u32 v216, 16, v216
        v_mul_lo_u32 v216, s11, v216
        v_add_u32 v217, v214, v218
        v_add_u32 v216, v217, v216
        v_lshlrev_b32 v216, 2, v216
        global_load_dwordx4 v[80:83], v216, s[56:57]
        global_load_dwordx4 v[84:87], v216, s[56:57] offset:16
        v_add_u32 v216, v215, v3
        v_add_u32 v216, 32, v216
        v_mul_lo_u32 v216, s11, v216
        v_add_u32 v217, v214, v218
        v_add_u32 v216, v217, v216
        v_lshlrev_b32 v216, 2, v216
        global_load_dwordx4 v[88:91], v216, s[56:57]
        global_load_dwordx4 v[92:95], v216, s[56:57] offset:16
        v_add_u32 v216, v215, v3
        v_add_u32 v216, 48, v216
        v_mul_lo_u32 v216, s11, v216
        v_add_u32 v217, v214, v218
        v_add_u32 v216, v217, v216
        v_lshlrev_b32 v216, 2, v216
        global_load_dwordx4 v[96:99], v216, s[56:57]
        global_load_dwordx4 v[100:103], v216, s[56:57] offset:16
        v_add_u32 v216, v215, v3
        v_mul_lo_u32 v216, s11, v216
        v_add_u32 v217, v214, v218
        v_add_u32 v217, 16, v217
        v_add_u32 v216, v217, v216
        v_lshlrev_b32 v216, 2, v216
        global_load_dwordx4 v[104:107], v216, s[56:57]
        global_load_dwordx4 v[108:111], v216, s[56:57] offset:16
        v_add_u32 v216, v215, v3
        v_add_u32 v216, 16, v216
        v_mul_lo_u32 v216, s11, v216
        v_add_u32 v217, v214, v218
        v_add_u32 v217, 16, v217
        v_add_u32 v216, v217, v216
        v_lshlrev_b32 v216, 2, v216
        global_load_dwordx4 v[112:115], v216, s[56:57]
        global_load_dwordx4 v[116:119], v216, s[56:57] offset:16
        v_add_u32 v216, v215, v3
        v_add_u32 v216, 32, v216
        v_mul_lo_u32 v216, s11, v216
        v_add_u32 v217, v214, v218
        v_add_u32 v217, 16, v217
        v_add_u32 v216, v217, v216
        v_lshlrev_b32 v216, 2, v216
        global_load_dwordx4 v[120:123], v216, s[56:57]
        global_load_dwordx4 v[124:127], v216, s[56:57] offset:16
        v_add_u32 v216, v215, v3
        v_add_u32 v216, 48, v216
        v_mul_lo_u32 v216, s11, v216
        v_add_u32 v217, v214, v218
        v_add_u32 v217, 16, v217
        v_add_u32 v216, v217, v216
        v_lshlrev_b32 v216, 2, v216
        global_load_dwordx4 v[128:131], v216, s[56:57]
        global_load_dwordx4 v[132:135], v216, s[56:57] offset:16
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_add_f32 v8, v72, v8
        v_add_f32 v9, v73, v9
        v_add_f32 v10, v74, v10
        v_add_f32 v11, v75, v11
        v_add_f32 v12, v76, v12
        v_add_f32 v13, v77, v13
        v_add_f32 v14, v78, v14
        v_add_f32 v15, v79, v15
        v_add_f32 v16, v80, v16
        v_add_f32 v17, v81, v17
        v_add_f32 v18, v82, v18
        v_add_f32 v19, v83, v19
        v_add_f32 v20, v84, v20
        v_add_f32 v21, v85, v21
        v_add_f32 v22, v86, v22
        v_add_f32 v23, v87, v23
        v_add_f32 v24, v88, v24
        v_add_f32 v25, v89, v25
        v_add_f32 v26, v90, v26
        v_add_f32 v27, v91, v27
        v_add_f32 v28, v92, v28
        v_add_f32 v29, v93, v29
        v_add_f32 v30, v94, v30
        v_add_f32 v31, v95, v31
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
        v_add_f32 v64, v128, v64
        v_add_f32 v65, v129, v65
        v_add_f32 v66, v130, v66
        v_add_f32 v67, v131, v67
        v_add_f32 v68, v132, v68
        v_add_f32 v69, v133, v69
        v_add_f32 v70, v134, v70
        v_add_f32 v71, v135, v71
        v_lshlrev_b32 v218, 3, v4
        v_add_u32 v216, v215, v3
        v_mul_lo_u32 v216, s11, v216
        v_add_u32 v217, v214, v218
        v_add_u32 v216, v217, v216
        v_lshlrev_b32 v216, 2, v216
        global_store_dwordx4 v216, v[8:11], s[58:59]
        global_store_dwordx4 v216, v[12:15], s[58:59] offset:16
        v_add_u32 v216, v215, v3
        v_add_u32 v216, 16, v216
        v_mul_lo_u32 v216, s11, v216
        v_add_u32 v217, v214, v218
        v_add_u32 v216, v217, v216
        v_lshlrev_b32 v216, 2, v216
        global_store_dwordx4 v216, v[16:19], s[58:59]
        global_store_dwordx4 v216, v[20:23], s[58:59] offset:16
        v_add_u32 v216, v215, v3
        v_add_u32 v216, 32, v216
        v_mul_lo_u32 v216, s11, v216
        v_add_u32 v217, v214, v218
        v_add_u32 v216, v217, v216
        v_lshlrev_b32 v216, 2, v216
        global_store_dwordx4 v216, v[24:27], s[58:59]
        global_store_dwordx4 v216, v[28:31], s[58:59] offset:16
        v_add_u32 v216, v215, v3
        v_add_u32 v216, 48, v216
        v_mul_lo_u32 v216, s11, v216
        v_add_u32 v217, v214, v218
        v_add_u32 v216, v217, v216
        v_lshlrev_b32 v216, 2, v216
        global_store_dwordx4 v216, v[32:35], s[58:59]
        global_store_dwordx4 v216, v[36:39], s[58:59] offset:16
        v_add_u32 v216, v215, v3
        v_mul_lo_u32 v216, s11, v216
        v_add_u32 v217, v214, v218
        v_add_u32 v217, 16, v217
        v_add_u32 v216, v217, v216
        v_lshlrev_b32 v216, 2, v216
        global_store_dwordx4 v216, v[40:43], s[58:59]
        global_store_dwordx4 v216, v[44:47], s[58:59] offset:16
        v_add_u32 v216, v215, v3
        v_add_u32 v216, 16, v216
        v_mul_lo_u32 v216, s11, v216
        v_add_u32 v217, v214, v218
        v_add_u32 v217, 16, v217
        v_add_u32 v216, v217, v216
        v_lshlrev_b32 v216, 2, v216
        global_store_dwordx4 v216, v[48:51], s[58:59]
        global_store_dwordx4 v216, v[52:55], s[58:59] offset:16
        v_add_u32 v216, v215, v3
        v_add_u32 v216, 32, v216
        v_mul_lo_u32 v216, s11, v216
        v_add_u32 v217, v214, v218
        v_add_u32 v217, 16, v217
        v_add_u32 v216, v217, v216
        v_lshlrev_b32 v216, 2, v216
        global_store_dwordx4 v216, v[56:59], s[58:59]
        global_store_dwordx4 v216, v[60:63], s[58:59] offset:16
        v_add_u32 v216, v215, v3
        v_add_u32 v216, 48, v216
        v_mul_lo_u32 v216, s11, v216
        v_add_u32 v217, v214, v218
        v_add_u32 v217, 16, v217
        v_add_u32 v216, v217, v216
        v_lshlrev_b32 v216, 2, v216
        global_store_dwordx4 v216, v[64:67], s[58:59]
        global_store_dwordx4 v216, v[68:71], s[58:59] offset:16
.Lcut_kept:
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
        s_add_u32 s51, s51, 1
        s_lshr_b32 s53, s49, s51
        s_and_b32 s53, 1, s53
        s_add_u32 s52, s52, s48
        s_add_u32 s52, s52, s53
.Lstep_body:
        // this step's scales and the codes of the wave's four groups, both row tiles
        global_load_dwordx4 v[176:179], v202, s[6:7]
        global_load_dword v168, v204, s[6:7] offset:16
        global_load_dword v169, v204, s[6:7] offset:32
        global_load_dword v170, v204, s[6:7] offset:48
        global_load_dword v171, v204, s[6:7] offset:64
        global_load_dwordx4 v[180:183], v203, s[6:7]
        global_load_dword v172, v205, s[6:7] offset:16
        global_load_dword v173, v205, s[6:7] offset:32
        global_load_dword v174, v205, s[6:7] offset:48
        global_load_dword v175, v205, s[6:7] offset:64
        // exchange 0: groups 0..3
        global_load_dwordx4 v[72:75], v206, s[8:9] offset:0
        global_load_dwordx4 v[76:79], v207, s[8:9] offset:0
        global_load_dwordx4 v[80:83], v208, s[8:9] offset:0
        global_load_dwordx4 v[84:87], v209, s[8:9] offset:0
        global_load_dwordx4 v[88:91], v206, s[8:9] offset:512
        global_load_dwordx4 v[92:95], v207, s[8:9] offset:512
        global_load_dwordx4 v[96:99], v208, s[8:9] offset:512
        global_load_dwordx4 v[100:103], v209, s[8:9] offset:512
        global_load_dwordx4 v[104:107], v206, s[8:9] offset:1024
        global_load_dwordx4 v[108:111], v207, s[8:9] offset:1024
        global_load_dwordx4 v[112:115], v208, s[8:9] offset:1024
        global_load_dwordx4 v[116:119], v209, s[8:9] offset:1024
        global_load_dwordx4 v[120:123], v206, s[8:9] offset:1536
        global_load_dwordx4 v[124:127], v207, s[8:9] offset:1536
        global_load_dwordx4 v[128:131], v208, s[8:9] offset:1536
        global_load_dwordx4 v[132:135], v209, s[8:9] offset:1536
        // the scales and codes were issued first, so they land first
        s_wait_loadcnt 0x10
        // the wave's group's E4M3 scale, exact in single precision, times the
        // tensor's scale and 2^14, in half precision: the wide product's weight
        v_lshrrev_b32 v201, v222, v176
        v_cvt_pk_f32_fp8 v[200:201], v201
        v_mul_f32 v201, s24, v200
        v_cvt_f16_f32 v200, v201
        v_lshlrev_b32 v192, 9, v168
        v_lshlrev_b32 v193, 12, v168
        v_and_b32 v193, s23, v193
        v_and_or_b32 v184, v192, s22, v193
        v_lshlrev_b32 v194, 1, v168
        v_lshlrev_b32 v195, 4, v168
        v_and_b32 v195, s23, v195
        v_and_or_b32 v185, v194, s22, v195
        v_lshlrev_b32 v196, 5, v168
        v_lshlrev_b32 v197, 8, v168
        v_and_b32 v197, s23, v197
        v_and_or_b32 v186, v196, s22, v197
        v_lshrrev_b32 v198, 3, v168
        v_and_b32 v199, s23, v168
        v_and_or_b32 v187, v198, s22, v199
        v_pk_mul_f16 v184, v184, v200 op_sel_hi:[1,0]
        v_pk_mul_f16 v185, v185, v200 op_sel_hi:[1,0]
        v_pk_mul_f16 v186, v186, v200 op_sel_hi:[1,0]
        v_pk_mul_f16 v187, v187, v200 op_sel_hi:[1,0]
        ds_store_b128 v220, v[184:187] offset:0
        // the wave's group's E4M3 scale, exact in single precision, times the
        // tensor's scale and 2^14, in half precision: the wide product's weight
        v_lshrrev_b32 v201, v222, v180
        v_cvt_pk_f32_fp8 v[200:201], v201
        v_mul_f32 v201, s24, v200
        v_cvt_f16_f32 v200, v201
        v_lshlrev_b32 v192, 9, v172
        v_lshlrev_b32 v193, 12, v172
        v_and_b32 v193, s23, v193
        v_and_or_b32 v188, v192, s22, v193
        v_lshlrev_b32 v194, 1, v172
        v_lshlrev_b32 v195, 4, v172
        v_and_b32 v195, s23, v195
        v_and_or_b32 v189, v194, s22, v195
        v_lshlrev_b32 v196, 5, v172
        v_lshlrev_b32 v197, 8, v172
        v_and_b32 v197, s23, v197
        v_and_or_b32 v190, v196, s22, v197
        v_lshrrev_b32 v198, 3, v172
        v_and_b32 v199, s23, v172
        v_and_or_b32 v191, v198, s22, v199
        v_pk_mul_f16 v188, v188, v200 op_sel_hi:[1,0]
        v_pk_mul_f16 v189, v189, v200 op_sel_hi:[1,0]
        v_pk_mul_f16 v190, v190, v200 op_sel_hi:[1,0]
        v_pk_mul_f16 v191, v191, v200 op_sel_hi:[1,0]
        ds_store_b128 v220, v[188:191] offset:512
        // every wave's operands are in the segment, and every wave is done with the
        // exchange before last, whose half of the segment the next exchange writes
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        ds_load_b128 v[136:139], v221 offset:0
        ds_load_b128 v[140:143], v221 offset:512
        ds_load_b128 v[144:147], v221 offset:1024
        ds_load_b128 v[148:151], v221 offset:1536
        ds_load_b128 v[152:155], v221 offset:2048
        ds_load_b128 v[156:159], v221 offset:2560
        ds_load_b128 v[160:163], v221 offset:3072
        ds_load_b128 v[164:167], v221 offset:3584
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_wait_dscnt 0x6
        v_wmma_f32_16x16x16_f16 v[8:15], v[136:139], v[72:75], v[8:15]
        v_wmma_f32_16x16x16_f16 v[16:23], v[136:139], v[76:79], v[16:23]
        v_wmma_f32_16x16x16_f16 v[24:31], v[136:139], v[80:83], v[24:31]
        v_wmma_f32_16x16x16_f16 v[32:39], v[136:139], v[84:87], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[140:143], v[72:75], v[40:47]
        v_wmma_f32_16x16x16_f16 v[48:55], v[140:143], v[76:79], v[48:55]
        v_wmma_f32_16x16x16_f16 v[56:63], v[140:143], v[80:83], v[56:63]
        v_wmma_f32_16x16x16_f16 v[64:71], v[140:143], v[84:87], v[64:71]
        s_wait_dscnt 0x4
        v_wmma_f32_16x16x16_f16 v[8:15], v[144:147], v[88:91], v[8:15]
        v_wmma_f32_16x16x16_f16 v[16:23], v[144:147], v[92:95], v[16:23]
        v_wmma_f32_16x16x16_f16 v[24:31], v[144:147], v[96:99], v[24:31]
        v_wmma_f32_16x16x16_f16 v[32:39], v[144:147], v[100:103], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[148:151], v[88:91], v[40:47]
        v_wmma_f32_16x16x16_f16 v[48:55], v[148:151], v[92:95], v[48:55]
        v_wmma_f32_16x16x16_f16 v[56:63], v[148:151], v[96:99], v[56:63]
        v_wmma_f32_16x16x16_f16 v[64:71], v[148:151], v[100:103], v[64:71]
        s_wait_dscnt 0x2
        v_wmma_f32_16x16x16_f16 v[8:15], v[152:155], v[104:107], v[8:15]
        v_wmma_f32_16x16x16_f16 v[16:23], v[152:155], v[108:111], v[16:23]
        v_wmma_f32_16x16x16_f16 v[24:31], v[152:155], v[112:115], v[24:31]
        v_wmma_f32_16x16x16_f16 v[32:39], v[152:155], v[116:119], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[156:159], v[104:107], v[40:47]
        v_wmma_f32_16x16x16_f16 v[48:55], v[156:159], v[108:111], v[48:55]
        v_wmma_f32_16x16x16_f16 v[56:63], v[156:159], v[112:115], v[56:63]
        v_wmma_f32_16x16x16_f16 v[64:71], v[156:159], v[116:119], v[64:71]
        s_wait_dscnt 0x0
        v_wmma_f32_16x16x16_f16 v[8:15], v[160:163], v[120:123], v[8:15]
        v_wmma_f32_16x16x16_f16 v[16:23], v[160:163], v[124:127], v[16:23]
        v_wmma_f32_16x16x16_f16 v[24:31], v[160:163], v[128:131], v[24:31]
        v_wmma_f32_16x16x16_f16 v[32:39], v[160:163], v[132:135], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[164:167], v[120:123], v[40:47]
        v_wmma_f32_16x16x16_f16 v[48:55], v[164:167], v[124:127], v[48:55]
        v_wmma_f32_16x16x16_f16 v[56:63], v[164:167], v[128:131], v[56:63]
        v_wmma_f32_16x16x16_f16 v[64:71], v[164:167], v[132:135], v[64:71]
        // exchange 1: groups 4..7
        global_load_dwordx4 v[72:75], v206, s[8:9] offset:2048
        global_load_dwordx4 v[76:79], v207, s[8:9] offset:2048
        global_load_dwordx4 v[80:83], v208, s[8:9] offset:2048
        global_load_dwordx4 v[84:87], v209, s[8:9] offset:2048
        global_load_dwordx4 v[88:91], v206, s[8:9] offset:2560
        global_load_dwordx4 v[92:95], v207, s[8:9] offset:2560
        global_load_dwordx4 v[96:99], v208, s[8:9] offset:2560
        global_load_dwordx4 v[100:103], v209, s[8:9] offset:2560
        global_load_dwordx4 v[104:107], v206, s[8:9] offset:3072
        global_load_dwordx4 v[108:111], v207, s[8:9] offset:3072
        global_load_dwordx4 v[112:115], v208, s[8:9] offset:3072
        global_load_dwordx4 v[116:119], v209, s[8:9] offset:3072
        global_load_dwordx4 v[120:123], v206, s[8:9] offset:3584
        global_load_dwordx4 v[124:127], v207, s[8:9] offset:3584
        global_load_dwordx4 v[128:131], v208, s[8:9] offset:3584
        global_load_dwordx4 v[132:135], v209, s[8:9] offset:3584
        // the wave's group's E4M3 scale, exact in single precision, times the
        // tensor's scale and 2^14, in half precision: the wide product's weight
        v_lshrrev_b32 v201, v222, v177
        v_cvt_pk_f32_fp8 v[200:201], v201
        v_mul_f32 v201, s24, v200
        v_cvt_f16_f32 v200, v201
        v_lshlrev_b32 v192, 9, v169
        v_lshlrev_b32 v193, 12, v169
        v_and_b32 v193, s23, v193
        v_and_or_b32 v184, v192, s22, v193
        v_lshlrev_b32 v194, 1, v169
        v_lshlrev_b32 v195, 4, v169
        v_and_b32 v195, s23, v195
        v_and_or_b32 v185, v194, s22, v195
        v_lshlrev_b32 v196, 5, v169
        v_lshlrev_b32 v197, 8, v169
        v_and_b32 v197, s23, v197
        v_and_or_b32 v186, v196, s22, v197
        v_lshrrev_b32 v198, 3, v169
        v_and_b32 v199, s23, v169
        v_and_or_b32 v187, v198, s22, v199
        v_pk_mul_f16 v184, v184, v200 op_sel_hi:[1,0]
        v_pk_mul_f16 v185, v185, v200 op_sel_hi:[1,0]
        v_pk_mul_f16 v186, v186, v200 op_sel_hi:[1,0]
        v_pk_mul_f16 v187, v187, v200 op_sel_hi:[1,0]
        ds_store_b128 v220, v[184:187] offset:4096
        // the wave's group's E4M3 scale, exact in single precision, times the
        // tensor's scale and 2^14, in half precision: the wide product's weight
        v_lshrrev_b32 v201, v222, v181
        v_cvt_pk_f32_fp8 v[200:201], v201
        v_mul_f32 v201, s24, v200
        v_cvt_f16_f32 v200, v201
        v_lshlrev_b32 v192, 9, v173
        v_lshlrev_b32 v193, 12, v173
        v_and_b32 v193, s23, v193
        v_and_or_b32 v188, v192, s22, v193
        v_lshlrev_b32 v194, 1, v173
        v_lshlrev_b32 v195, 4, v173
        v_and_b32 v195, s23, v195
        v_and_or_b32 v189, v194, s22, v195
        v_lshlrev_b32 v196, 5, v173
        v_lshlrev_b32 v197, 8, v173
        v_and_b32 v197, s23, v197
        v_and_or_b32 v190, v196, s22, v197
        v_lshrrev_b32 v198, 3, v173
        v_and_b32 v199, s23, v173
        v_and_or_b32 v191, v198, s22, v199
        v_pk_mul_f16 v188, v188, v200 op_sel_hi:[1,0]
        v_pk_mul_f16 v189, v189, v200 op_sel_hi:[1,0]
        v_pk_mul_f16 v190, v190, v200 op_sel_hi:[1,0]
        v_pk_mul_f16 v191, v191, v200 op_sel_hi:[1,0]
        ds_store_b128 v220, v[188:191] offset:4608
        // every wave's operands are in the segment, and every wave is done with the
        // exchange before last, whose half of the segment the next exchange writes
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        ds_load_b128 v[136:139], v221 offset:4096
        ds_load_b128 v[140:143], v221 offset:4608
        ds_load_b128 v[144:147], v221 offset:5120
        ds_load_b128 v[148:151], v221 offset:5632
        ds_load_b128 v[152:155], v221 offset:6144
        ds_load_b128 v[156:159], v221 offset:6656
        ds_load_b128 v[160:163], v221 offset:7168
        ds_load_b128 v[164:167], v221 offset:7680
        s_wait_loadcnt 0x0
        s_wait_dscnt 0x6
        v_wmma_f32_16x16x16_f16 v[8:15], v[136:139], v[72:75], v[8:15]
        v_wmma_f32_16x16x16_f16 v[16:23], v[136:139], v[76:79], v[16:23]
        v_wmma_f32_16x16x16_f16 v[24:31], v[136:139], v[80:83], v[24:31]
        v_wmma_f32_16x16x16_f16 v[32:39], v[136:139], v[84:87], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[140:143], v[72:75], v[40:47]
        v_wmma_f32_16x16x16_f16 v[48:55], v[140:143], v[76:79], v[48:55]
        v_wmma_f32_16x16x16_f16 v[56:63], v[140:143], v[80:83], v[56:63]
        v_wmma_f32_16x16x16_f16 v[64:71], v[140:143], v[84:87], v[64:71]
        s_wait_dscnt 0x4
        v_wmma_f32_16x16x16_f16 v[8:15], v[144:147], v[88:91], v[8:15]
        v_wmma_f32_16x16x16_f16 v[16:23], v[144:147], v[92:95], v[16:23]
        v_wmma_f32_16x16x16_f16 v[24:31], v[144:147], v[96:99], v[24:31]
        v_wmma_f32_16x16x16_f16 v[32:39], v[144:147], v[100:103], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[148:151], v[88:91], v[40:47]
        v_wmma_f32_16x16x16_f16 v[48:55], v[148:151], v[92:95], v[48:55]
        v_wmma_f32_16x16x16_f16 v[56:63], v[148:151], v[96:99], v[56:63]
        v_wmma_f32_16x16x16_f16 v[64:71], v[148:151], v[100:103], v[64:71]
        s_wait_dscnt 0x2
        v_wmma_f32_16x16x16_f16 v[8:15], v[152:155], v[104:107], v[8:15]
        v_wmma_f32_16x16x16_f16 v[16:23], v[152:155], v[108:111], v[16:23]
        v_wmma_f32_16x16x16_f16 v[24:31], v[152:155], v[112:115], v[24:31]
        v_wmma_f32_16x16x16_f16 v[32:39], v[152:155], v[116:119], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[156:159], v[104:107], v[40:47]
        v_wmma_f32_16x16x16_f16 v[48:55], v[156:159], v[108:111], v[48:55]
        v_wmma_f32_16x16x16_f16 v[56:63], v[156:159], v[112:115], v[56:63]
        v_wmma_f32_16x16x16_f16 v[64:71], v[156:159], v[116:119], v[64:71]
        s_wait_dscnt 0x0
        v_wmma_f32_16x16x16_f16 v[8:15], v[160:163], v[120:123], v[8:15]
        v_wmma_f32_16x16x16_f16 v[16:23], v[160:163], v[124:127], v[16:23]
        v_wmma_f32_16x16x16_f16 v[24:31], v[160:163], v[128:131], v[24:31]
        v_wmma_f32_16x16x16_f16 v[32:39], v[160:163], v[132:135], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[164:167], v[120:123], v[40:47]
        v_wmma_f32_16x16x16_f16 v[48:55], v[164:167], v[124:127], v[48:55]
        v_wmma_f32_16x16x16_f16 v[56:63], v[164:167], v[128:131], v[56:63]
        v_wmma_f32_16x16x16_f16 v[64:71], v[164:167], v[132:135], v[64:71]
        // exchange 2: groups 8..11
        global_load_dwordx4 v[72:75], v210, s[8:9] offset:0
        global_load_dwordx4 v[76:79], v211, s[8:9] offset:0
        global_load_dwordx4 v[80:83], v212, s[8:9] offset:0
        global_load_dwordx4 v[84:87], v213, s[8:9] offset:0
        global_load_dwordx4 v[88:91], v210, s[8:9] offset:512
        global_load_dwordx4 v[92:95], v211, s[8:9] offset:512
        global_load_dwordx4 v[96:99], v212, s[8:9] offset:512
        global_load_dwordx4 v[100:103], v213, s[8:9] offset:512
        global_load_dwordx4 v[104:107], v210, s[8:9] offset:1024
        global_load_dwordx4 v[108:111], v211, s[8:9] offset:1024
        global_load_dwordx4 v[112:115], v212, s[8:9] offset:1024
        global_load_dwordx4 v[116:119], v213, s[8:9] offset:1024
        global_load_dwordx4 v[120:123], v210, s[8:9] offset:1536
        global_load_dwordx4 v[124:127], v211, s[8:9] offset:1536
        global_load_dwordx4 v[128:131], v212, s[8:9] offset:1536
        global_load_dwordx4 v[132:135], v213, s[8:9] offset:1536
        // the wave's group's E4M3 scale, exact in single precision, times the
        // tensor's scale and 2^14, in half precision: the wide product's weight
        v_lshrrev_b32 v201, v222, v178
        v_cvt_pk_f32_fp8 v[200:201], v201
        v_mul_f32 v201, s24, v200
        v_cvt_f16_f32 v200, v201
        v_lshlrev_b32 v192, 9, v170
        v_lshlrev_b32 v193, 12, v170
        v_and_b32 v193, s23, v193
        v_and_or_b32 v184, v192, s22, v193
        v_lshlrev_b32 v194, 1, v170
        v_lshlrev_b32 v195, 4, v170
        v_and_b32 v195, s23, v195
        v_and_or_b32 v185, v194, s22, v195
        v_lshlrev_b32 v196, 5, v170
        v_lshlrev_b32 v197, 8, v170
        v_and_b32 v197, s23, v197
        v_and_or_b32 v186, v196, s22, v197
        v_lshrrev_b32 v198, 3, v170
        v_and_b32 v199, s23, v170
        v_and_or_b32 v187, v198, s22, v199
        v_pk_mul_f16 v184, v184, v200 op_sel_hi:[1,0]
        v_pk_mul_f16 v185, v185, v200 op_sel_hi:[1,0]
        v_pk_mul_f16 v186, v186, v200 op_sel_hi:[1,0]
        v_pk_mul_f16 v187, v187, v200 op_sel_hi:[1,0]
        ds_store_b128 v220, v[184:187] offset:0
        // the wave's group's E4M3 scale, exact in single precision, times the
        // tensor's scale and 2^14, in half precision: the wide product's weight
        v_lshrrev_b32 v201, v222, v182
        v_cvt_pk_f32_fp8 v[200:201], v201
        v_mul_f32 v201, s24, v200
        v_cvt_f16_f32 v200, v201
        v_lshlrev_b32 v192, 9, v174
        v_lshlrev_b32 v193, 12, v174
        v_and_b32 v193, s23, v193
        v_and_or_b32 v188, v192, s22, v193
        v_lshlrev_b32 v194, 1, v174
        v_lshlrev_b32 v195, 4, v174
        v_and_b32 v195, s23, v195
        v_and_or_b32 v189, v194, s22, v195
        v_lshlrev_b32 v196, 5, v174
        v_lshlrev_b32 v197, 8, v174
        v_and_b32 v197, s23, v197
        v_and_or_b32 v190, v196, s22, v197
        v_lshrrev_b32 v198, 3, v174
        v_and_b32 v199, s23, v174
        v_and_or_b32 v191, v198, s22, v199
        v_pk_mul_f16 v188, v188, v200 op_sel_hi:[1,0]
        v_pk_mul_f16 v189, v189, v200 op_sel_hi:[1,0]
        v_pk_mul_f16 v190, v190, v200 op_sel_hi:[1,0]
        v_pk_mul_f16 v191, v191, v200 op_sel_hi:[1,0]
        ds_store_b128 v220, v[188:191] offset:512
        // every wave's operands are in the segment, and every wave is done with the
        // exchange before last, whose half of the segment the next exchange writes
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        ds_load_b128 v[136:139], v221 offset:0
        ds_load_b128 v[140:143], v221 offset:512
        ds_load_b128 v[144:147], v221 offset:1024
        ds_load_b128 v[148:151], v221 offset:1536
        ds_load_b128 v[152:155], v221 offset:2048
        ds_load_b128 v[156:159], v221 offset:2560
        ds_load_b128 v[160:163], v221 offset:3072
        ds_load_b128 v[164:167], v221 offset:3584
        s_wait_loadcnt 0x0
        s_wait_dscnt 0x6
        v_wmma_f32_16x16x16_f16 v[8:15], v[136:139], v[72:75], v[8:15]
        v_wmma_f32_16x16x16_f16 v[16:23], v[136:139], v[76:79], v[16:23]
        v_wmma_f32_16x16x16_f16 v[24:31], v[136:139], v[80:83], v[24:31]
        v_wmma_f32_16x16x16_f16 v[32:39], v[136:139], v[84:87], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[140:143], v[72:75], v[40:47]
        v_wmma_f32_16x16x16_f16 v[48:55], v[140:143], v[76:79], v[48:55]
        v_wmma_f32_16x16x16_f16 v[56:63], v[140:143], v[80:83], v[56:63]
        v_wmma_f32_16x16x16_f16 v[64:71], v[140:143], v[84:87], v[64:71]
        s_wait_dscnt 0x4
        v_wmma_f32_16x16x16_f16 v[8:15], v[144:147], v[88:91], v[8:15]
        v_wmma_f32_16x16x16_f16 v[16:23], v[144:147], v[92:95], v[16:23]
        v_wmma_f32_16x16x16_f16 v[24:31], v[144:147], v[96:99], v[24:31]
        v_wmma_f32_16x16x16_f16 v[32:39], v[144:147], v[100:103], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[148:151], v[88:91], v[40:47]
        v_wmma_f32_16x16x16_f16 v[48:55], v[148:151], v[92:95], v[48:55]
        v_wmma_f32_16x16x16_f16 v[56:63], v[148:151], v[96:99], v[56:63]
        v_wmma_f32_16x16x16_f16 v[64:71], v[148:151], v[100:103], v[64:71]
        s_wait_dscnt 0x2
        v_wmma_f32_16x16x16_f16 v[8:15], v[152:155], v[104:107], v[8:15]
        v_wmma_f32_16x16x16_f16 v[16:23], v[152:155], v[108:111], v[16:23]
        v_wmma_f32_16x16x16_f16 v[24:31], v[152:155], v[112:115], v[24:31]
        v_wmma_f32_16x16x16_f16 v[32:39], v[152:155], v[116:119], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[156:159], v[104:107], v[40:47]
        v_wmma_f32_16x16x16_f16 v[48:55], v[156:159], v[108:111], v[48:55]
        v_wmma_f32_16x16x16_f16 v[56:63], v[156:159], v[112:115], v[56:63]
        v_wmma_f32_16x16x16_f16 v[64:71], v[156:159], v[116:119], v[64:71]
        s_wait_dscnt 0x0
        v_wmma_f32_16x16x16_f16 v[8:15], v[160:163], v[120:123], v[8:15]
        v_wmma_f32_16x16x16_f16 v[16:23], v[160:163], v[124:127], v[16:23]
        v_wmma_f32_16x16x16_f16 v[24:31], v[160:163], v[128:131], v[24:31]
        v_wmma_f32_16x16x16_f16 v[32:39], v[160:163], v[132:135], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[164:167], v[120:123], v[40:47]
        v_wmma_f32_16x16x16_f16 v[48:55], v[164:167], v[124:127], v[48:55]
        v_wmma_f32_16x16x16_f16 v[56:63], v[164:167], v[128:131], v[56:63]
        v_wmma_f32_16x16x16_f16 v[64:71], v[164:167], v[132:135], v[64:71]
        // exchange 3: groups 12..15
        global_load_dwordx4 v[72:75], v210, s[8:9] offset:2048
        global_load_dwordx4 v[76:79], v211, s[8:9] offset:2048
        global_load_dwordx4 v[80:83], v212, s[8:9] offset:2048
        global_load_dwordx4 v[84:87], v213, s[8:9] offset:2048
        global_load_dwordx4 v[88:91], v210, s[8:9] offset:2560
        global_load_dwordx4 v[92:95], v211, s[8:9] offset:2560
        global_load_dwordx4 v[96:99], v212, s[8:9] offset:2560
        global_load_dwordx4 v[100:103], v213, s[8:9] offset:2560
        global_load_dwordx4 v[104:107], v210, s[8:9] offset:3072
        global_load_dwordx4 v[108:111], v211, s[8:9] offset:3072
        global_load_dwordx4 v[112:115], v212, s[8:9] offset:3072
        global_load_dwordx4 v[116:119], v213, s[8:9] offset:3072
        global_load_dwordx4 v[120:123], v210, s[8:9] offset:3584
        global_load_dwordx4 v[124:127], v211, s[8:9] offset:3584
        global_load_dwordx4 v[128:131], v212, s[8:9] offset:3584
        global_load_dwordx4 v[132:135], v213, s[8:9] offset:3584
        // the wave's group's E4M3 scale, exact in single precision, times the
        // tensor's scale and 2^14, in half precision: the wide product's weight
        v_lshrrev_b32 v201, v222, v179
        v_cvt_pk_f32_fp8 v[200:201], v201
        v_mul_f32 v201, s24, v200
        v_cvt_f16_f32 v200, v201
        v_lshlrev_b32 v192, 9, v171
        v_lshlrev_b32 v193, 12, v171
        v_and_b32 v193, s23, v193
        v_and_or_b32 v184, v192, s22, v193
        v_lshlrev_b32 v194, 1, v171
        v_lshlrev_b32 v195, 4, v171
        v_and_b32 v195, s23, v195
        v_and_or_b32 v185, v194, s22, v195
        v_lshlrev_b32 v196, 5, v171
        v_lshlrev_b32 v197, 8, v171
        v_and_b32 v197, s23, v197
        v_and_or_b32 v186, v196, s22, v197
        v_lshrrev_b32 v198, 3, v171
        v_and_b32 v199, s23, v171
        v_and_or_b32 v187, v198, s22, v199
        v_pk_mul_f16 v184, v184, v200 op_sel_hi:[1,0]
        v_pk_mul_f16 v185, v185, v200 op_sel_hi:[1,0]
        v_pk_mul_f16 v186, v186, v200 op_sel_hi:[1,0]
        v_pk_mul_f16 v187, v187, v200 op_sel_hi:[1,0]
        ds_store_b128 v220, v[184:187] offset:4096
        // the wave's group's E4M3 scale, exact in single precision, times the
        // tensor's scale and 2^14, in half precision: the wide product's weight
        v_lshrrev_b32 v201, v222, v183
        v_cvt_pk_f32_fp8 v[200:201], v201
        v_mul_f32 v201, s24, v200
        v_cvt_f16_f32 v200, v201
        v_lshlrev_b32 v192, 9, v175
        v_lshlrev_b32 v193, 12, v175
        v_and_b32 v193, s23, v193
        v_and_or_b32 v188, v192, s22, v193
        v_lshlrev_b32 v194, 1, v175
        v_lshlrev_b32 v195, 4, v175
        v_and_b32 v195, s23, v195
        v_and_or_b32 v189, v194, s22, v195
        v_lshlrev_b32 v196, 5, v175
        v_lshlrev_b32 v197, 8, v175
        v_and_b32 v197, s23, v197
        v_and_or_b32 v190, v196, s22, v197
        v_lshrrev_b32 v198, 3, v175
        v_and_b32 v199, s23, v175
        v_and_or_b32 v191, v198, s22, v199
        v_pk_mul_f16 v188, v188, v200 op_sel_hi:[1,0]
        v_pk_mul_f16 v189, v189, v200 op_sel_hi:[1,0]
        v_pk_mul_f16 v190, v190, v200 op_sel_hi:[1,0]
        v_pk_mul_f16 v191, v191, v200 op_sel_hi:[1,0]
        ds_store_b128 v220, v[188:191] offset:4608
        // every wave's operands are in the segment, and every wave is done with the
        // exchange before last, whose half of the segment the next exchange writes
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        ds_load_b128 v[136:139], v221 offset:4096
        ds_load_b128 v[140:143], v221 offset:4608
        ds_load_b128 v[144:147], v221 offset:5120
        ds_load_b128 v[148:151], v221 offset:5632
        ds_load_b128 v[152:155], v221 offset:6144
        ds_load_b128 v[156:159], v221 offset:6656
        ds_load_b128 v[160:163], v221 offset:7168
        ds_load_b128 v[164:167], v221 offset:7680
        s_wait_loadcnt 0x0
        s_wait_dscnt 0x6
        v_wmma_f32_16x16x16_f16 v[8:15], v[136:139], v[72:75], v[8:15]
        v_wmma_f32_16x16x16_f16 v[16:23], v[136:139], v[76:79], v[16:23]
        v_wmma_f32_16x16x16_f16 v[24:31], v[136:139], v[80:83], v[24:31]
        v_wmma_f32_16x16x16_f16 v[32:39], v[136:139], v[84:87], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[140:143], v[72:75], v[40:47]
        v_wmma_f32_16x16x16_f16 v[48:55], v[140:143], v[76:79], v[48:55]
        v_wmma_f32_16x16x16_f16 v[56:63], v[140:143], v[80:83], v[56:63]
        v_wmma_f32_16x16x16_f16 v[64:71], v[140:143], v[84:87], v[64:71]
        s_wait_dscnt 0x4
        v_wmma_f32_16x16x16_f16 v[8:15], v[144:147], v[88:91], v[8:15]
        v_wmma_f32_16x16x16_f16 v[16:23], v[144:147], v[92:95], v[16:23]
        v_wmma_f32_16x16x16_f16 v[24:31], v[144:147], v[96:99], v[24:31]
        v_wmma_f32_16x16x16_f16 v[32:39], v[144:147], v[100:103], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[148:151], v[88:91], v[40:47]
        v_wmma_f32_16x16x16_f16 v[48:55], v[148:151], v[92:95], v[48:55]
        v_wmma_f32_16x16x16_f16 v[56:63], v[148:151], v[96:99], v[56:63]
        v_wmma_f32_16x16x16_f16 v[64:71], v[148:151], v[100:103], v[64:71]
        s_wait_dscnt 0x2
        v_wmma_f32_16x16x16_f16 v[8:15], v[152:155], v[104:107], v[8:15]
        v_wmma_f32_16x16x16_f16 v[16:23], v[152:155], v[108:111], v[16:23]
        v_wmma_f32_16x16x16_f16 v[24:31], v[152:155], v[112:115], v[24:31]
        v_wmma_f32_16x16x16_f16 v[32:39], v[152:155], v[116:119], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[156:159], v[104:107], v[40:47]
        v_wmma_f32_16x16x16_f16 v[48:55], v[156:159], v[108:111], v[48:55]
        v_wmma_f32_16x16x16_f16 v[56:63], v[156:159], v[112:115], v[56:63]
        v_wmma_f32_16x16x16_f16 v[64:71], v[156:159], v[116:119], v[64:71]
        s_wait_dscnt 0x0
        v_wmma_f32_16x16x16_f16 v[8:15], v[160:163], v[120:123], v[8:15]
        v_wmma_f32_16x16x16_f16 v[16:23], v[160:163], v[124:127], v[16:23]
        v_wmma_f32_16x16x16_f16 v[24:31], v[160:163], v[128:131], v[24:31]
        v_wmma_f32_16x16x16_f16 v[32:39], v[160:163], v[132:135], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[164:167], v[120:123], v[40:47]
        v_wmma_f32_16x16x16_f16 v[48:55], v[164:167], v[124:127], v[48:55]
        v_wmma_f32_16x16x16_f16 v[56:63], v[164:167], v[128:131], v[56:63]
        v_wmma_f32_16x16x16_f16 v[64:71], v[164:167], v[132:135], v[64:71]
        v_add_u32 v202, s26, v202
        v_add_u32 v204, s26, v204
        v_add_u32 v203, s26, v203
        v_add_u32 v205, s26, v205
        v_add_u32 v206, 8192, v206
        v_add_u32 v210, 8192, v210
        v_add_u32 v207, 8192, v207
        v_add_u32 v211, 8192, v211
        v_add_u32 v208, 8192, v208
        v_add_u32 v212, 8192, v212
        v_add_u32 v209, 8192, v209
        v_add_u32 v213, 8192, v213
        s_add_u32 s21, s21, 1
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s21, s10
        s_cbranch_scc1 .Lsuperblock
        // a cut sum is the last piece added to every level it carries through
        s_cmp_eq_u32 s32, 0
        s_cbranch_scc1 .Lwhole
        v_lshlrev_b32 v218, 3, v4
        v_add_u32 v216, v215, v3
        v_mul_lo_u32 v216, s11, v216
        v_add_u32 v217, v214, v218
        v_add_u32 v216, v217, v216
        v_lshlrev_b32 v216, 2, v216
        global_load_dwordx4 v[72:75], v216, s[38:39]
        global_load_dwordx4 v[76:79], v216, s[38:39] offset:16
        v_add_u32 v216, v215, v3
        v_add_u32 v216, 16, v216
        v_mul_lo_u32 v216, s11, v216
        v_add_u32 v217, v214, v218
        v_add_u32 v216, v217, v216
        v_lshlrev_b32 v216, 2, v216
        global_load_dwordx4 v[80:83], v216, s[38:39]
        global_load_dwordx4 v[84:87], v216, s[38:39] offset:16
        v_add_u32 v216, v215, v3
        v_add_u32 v216, 32, v216
        v_mul_lo_u32 v216, s11, v216
        v_add_u32 v217, v214, v218
        v_add_u32 v216, v217, v216
        v_lshlrev_b32 v216, 2, v216
        global_load_dwordx4 v[88:91], v216, s[38:39]
        global_load_dwordx4 v[92:95], v216, s[38:39] offset:16
        v_add_u32 v216, v215, v3
        v_add_u32 v216, 48, v216
        v_mul_lo_u32 v216, s11, v216
        v_add_u32 v217, v214, v218
        v_add_u32 v216, v217, v216
        v_lshlrev_b32 v216, 2, v216
        global_load_dwordx4 v[96:99], v216, s[38:39]
        global_load_dwordx4 v[100:103], v216, s[38:39] offset:16
        v_add_u32 v216, v215, v3
        v_mul_lo_u32 v216, s11, v216
        v_add_u32 v217, v214, v218
        v_add_u32 v217, 16, v217
        v_add_u32 v216, v217, v216
        v_lshlrev_b32 v216, 2, v216
        global_load_dwordx4 v[104:107], v216, s[38:39]
        global_load_dwordx4 v[108:111], v216, s[38:39] offset:16
        v_add_u32 v216, v215, v3
        v_add_u32 v216, 16, v216
        v_mul_lo_u32 v216, s11, v216
        v_add_u32 v217, v214, v218
        v_add_u32 v217, 16, v217
        v_add_u32 v216, v217, v216
        v_lshlrev_b32 v216, 2, v216
        global_load_dwordx4 v[112:115], v216, s[38:39]
        global_load_dwordx4 v[116:119], v216, s[38:39] offset:16
        v_add_u32 v216, v215, v3
        v_add_u32 v216, 32, v216
        v_mul_lo_u32 v216, s11, v216
        v_add_u32 v217, v214, v218
        v_add_u32 v217, 16, v217
        v_add_u32 v216, v217, v216
        v_lshlrev_b32 v216, 2, v216
        global_load_dwordx4 v[120:123], v216, s[38:39]
        global_load_dwordx4 v[124:127], v216, s[38:39] offset:16
        v_add_u32 v216, v215, v3
        v_add_u32 v216, 48, v216
        v_mul_lo_u32 v216, s11, v216
        v_add_u32 v217, v214, v218
        v_add_u32 v217, 16, v217
        v_add_u32 v216, v217, v216
        v_lshlrev_b32 v216, 2, v216
        global_load_dwordx4 v[128:131], v216, s[38:39]
        global_load_dwordx4 v[132:135], v216, s[38:39] offset:16
        s_wait_loadcnt 0x0
        v_add_f32 v8, v72, v8
        v_add_f32 v9, v73, v9
        v_add_f32 v10, v74, v10
        v_add_f32 v11, v75, v11
        v_add_f32 v12, v76, v12
        v_add_f32 v13, v77, v13
        v_add_f32 v14, v78, v14
        v_add_f32 v15, v79, v15
        v_add_f32 v16, v80, v16
        v_add_f32 v17, v81, v17
        v_add_f32 v18, v82, v18
        v_add_f32 v19, v83, v19
        v_add_f32 v20, v84, v20
        v_add_f32 v21, v85, v21
        v_add_f32 v22, v86, v22
        v_add_f32 v23, v87, v23
        v_add_f32 v24, v88, v24
        v_add_f32 v25, v89, v25
        v_add_f32 v26, v90, v26
        v_add_f32 v27, v91, v27
        v_add_f32 v28, v92, v28
        v_add_f32 v29, v93, v29
        v_add_f32 v30, v94, v30
        v_add_f32 v31, v95, v31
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
        v_add_f32 v64, v128, v64
        v_add_f32 v65, v129, v65
        v_add_f32 v66, v130, v66
        v_add_f32 v67, v131, v67
        v_add_f32 v68, v132, v68
        v_add_f32 v69, v133, v69
        v_add_f32 v70, v134, v70
        v_add_f32 v71, v135, v71
        s_cmp_lt_u32 s50, 2
        s_cbranch_scc1 .Lwhole
        v_lshlrev_b32 v218, 3, v4
        v_add_u32 v216, v215, v3
        v_mul_lo_u32 v216, s11, v216
        v_add_u32 v217, v214, v218
        v_add_u32 v216, v217, v216
        v_lshlrev_b32 v216, 2, v216
        global_load_dwordx4 v[72:75], v216, s[56:57]
        global_load_dwordx4 v[76:79], v216, s[56:57] offset:16
        v_add_u32 v216, v215, v3
        v_add_u32 v216, 16, v216
        v_mul_lo_u32 v216, s11, v216
        v_add_u32 v217, v214, v218
        v_add_u32 v216, v217, v216
        v_lshlrev_b32 v216, 2, v216
        global_load_dwordx4 v[80:83], v216, s[56:57]
        global_load_dwordx4 v[84:87], v216, s[56:57] offset:16
        v_add_u32 v216, v215, v3
        v_add_u32 v216, 32, v216
        v_mul_lo_u32 v216, s11, v216
        v_add_u32 v217, v214, v218
        v_add_u32 v216, v217, v216
        v_lshlrev_b32 v216, 2, v216
        global_load_dwordx4 v[88:91], v216, s[56:57]
        global_load_dwordx4 v[92:95], v216, s[56:57] offset:16
        v_add_u32 v216, v215, v3
        v_add_u32 v216, 48, v216
        v_mul_lo_u32 v216, s11, v216
        v_add_u32 v217, v214, v218
        v_add_u32 v216, v217, v216
        v_lshlrev_b32 v216, 2, v216
        global_load_dwordx4 v[96:99], v216, s[56:57]
        global_load_dwordx4 v[100:103], v216, s[56:57] offset:16
        v_add_u32 v216, v215, v3
        v_mul_lo_u32 v216, s11, v216
        v_add_u32 v217, v214, v218
        v_add_u32 v217, 16, v217
        v_add_u32 v216, v217, v216
        v_lshlrev_b32 v216, 2, v216
        global_load_dwordx4 v[104:107], v216, s[56:57]
        global_load_dwordx4 v[108:111], v216, s[56:57] offset:16
        v_add_u32 v216, v215, v3
        v_add_u32 v216, 16, v216
        v_mul_lo_u32 v216, s11, v216
        v_add_u32 v217, v214, v218
        v_add_u32 v217, 16, v217
        v_add_u32 v216, v217, v216
        v_lshlrev_b32 v216, 2, v216
        global_load_dwordx4 v[112:115], v216, s[56:57]
        global_load_dwordx4 v[116:119], v216, s[56:57] offset:16
        v_add_u32 v216, v215, v3
        v_add_u32 v216, 32, v216
        v_mul_lo_u32 v216, s11, v216
        v_add_u32 v217, v214, v218
        v_add_u32 v217, 16, v217
        v_add_u32 v216, v217, v216
        v_lshlrev_b32 v216, 2, v216
        global_load_dwordx4 v[120:123], v216, s[56:57]
        global_load_dwordx4 v[124:127], v216, s[56:57] offset:16
        v_add_u32 v216, v215, v3
        v_add_u32 v216, 48, v216
        v_mul_lo_u32 v216, s11, v216
        v_add_u32 v217, v214, v218
        v_add_u32 v217, 16, v217
        v_add_u32 v216, v217, v216
        v_lshlrev_b32 v216, 2, v216
        global_load_dwordx4 v[128:131], v216, s[56:57]
        global_load_dwordx4 v[132:135], v216, s[56:57] offset:16
        s_wait_loadcnt 0x0
        v_add_f32 v8, v72, v8
        v_add_f32 v9, v73, v9
        v_add_f32 v10, v74, v10
        v_add_f32 v11, v75, v11
        v_add_f32 v12, v76, v12
        v_add_f32 v13, v77, v13
        v_add_f32 v14, v78, v14
        v_add_f32 v15, v79, v15
        v_add_f32 v16, v80, v16
        v_add_f32 v17, v81, v17
        v_add_f32 v18, v82, v18
        v_add_f32 v19, v83, v19
        v_add_f32 v20, v84, v20
        v_add_f32 v21, v85, v21
        v_add_f32 v22, v86, v22
        v_add_f32 v23, v87, v23
        v_add_f32 v24, v88, v24
        v_add_f32 v25, v89, v25
        v_add_f32 v26, v90, v26
        v_add_f32 v27, v91, v27
        v_add_f32 v28, v92, v28
        v_add_f32 v29, v93, v29
        v_add_f32 v30, v94, v30
        v_add_f32 v31, v95, v31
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
        v_add_f32 v64, v128, v64
        v_add_f32 v65, v129, v65
        v_add_f32 v66, v130, v66
        v_add_f32 v67, v131, v67
        v_add_f32 v68, v132, v68
        v_add_f32 v69, v133, v69
        v_add_f32 v70, v134, v70
        v_add_f32 v71, v135, v71
        s_cmp_lt_u32 s50, 3
        s_cbranch_scc1 .Lwhole
        v_lshlrev_b32 v218, 3, v4
        v_add_u32 v216, v215, v3
        v_mul_lo_u32 v216, s11, v216
        v_add_u32 v217, v214, v218
        v_add_u32 v216, v217, v216
        v_lshlrev_b32 v216, 2, v216
        global_load_dwordx4 v[72:75], v216, s[58:59]
        global_load_dwordx4 v[76:79], v216, s[58:59] offset:16
        v_add_u32 v216, v215, v3
        v_add_u32 v216, 16, v216
        v_mul_lo_u32 v216, s11, v216
        v_add_u32 v217, v214, v218
        v_add_u32 v216, v217, v216
        v_lshlrev_b32 v216, 2, v216
        global_load_dwordx4 v[80:83], v216, s[58:59]
        global_load_dwordx4 v[84:87], v216, s[58:59] offset:16
        v_add_u32 v216, v215, v3
        v_add_u32 v216, 32, v216
        v_mul_lo_u32 v216, s11, v216
        v_add_u32 v217, v214, v218
        v_add_u32 v216, v217, v216
        v_lshlrev_b32 v216, 2, v216
        global_load_dwordx4 v[88:91], v216, s[58:59]
        global_load_dwordx4 v[92:95], v216, s[58:59] offset:16
        v_add_u32 v216, v215, v3
        v_add_u32 v216, 48, v216
        v_mul_lo_u32 v216, s11, v216
        v_add_u32 v217, v214, v218
        v_add_u32 v216, v217, v216
        v_lshlrev_b32 v216, 2, v216
        global_load_dwordx4 v[96:99], v216, s[58:59]
        global_load_dwordx4 v[100:103], v216, s[58:59] offset:16
        v_add_u32 v216, v215, v3
        v_mul_lo_u32 v216, s11, v216
        v_add_u32 v217, v214, v218
        v_add_u32 v217, 16, v217
        v_add_u32 v216, v217, v216
        v_lshlrev_b32 v216, 2, v216
        global_load_dwordx4 v[104:107], v216, s[58:59]
        global_load_dwordx4 v[108:111], v216, s[58:59] offset:16
        v_add_u32 v216, v215, v3
        v_add_u32 v216, 16, v216
        v_mul_lo_u32 v216, s11, v216
        v_add_u32 v217, v214, v218
        v_add_u32 v217, 16, v217
        v_add_u32 v216, v217, v216
        v_lshlrev_b32 v216, 2, v216
        global_load_dwordx4 v[112:115], v216, s[58:59]
        global_load_dwordx4 v[116:119], v216, s[58:59] offset:16
        v_add_u32 v216, v215, v3
        v_add_u32 v216, 32, v216
        v_mul_lo_u32 v216, s11, v216
        v_add_u32 v217, v214, v218
        v_add_u32 v217, 16, v217
        v_add_u32 v216, v217, v216
        v_lshlrev_b32 v216, 2, v216
        global_load_dwordx4 v[120:123], v216, s[58:59]
        global_load_dwordx4 v[124:127], v216, s[58:59] offset:16
        v_add_u32 v216, v215, v3
        v_add_u32 v216, 48, v216
        v_mul_lo_u32 v216, s11, v216
        v_add_u32 v217, v214, v218
        v_add_u32 v217, 16, v217
        v_add_u32 v216, v217, v216
        v_lshlrev_b32 v216, 2, v216
        global_load_dwordx4 v[128:131], v216, s[58:59]
        global_load_dwordx4 v[132:135], v216, s[58:59] offset:16
        s_wait_loadcnt 0x0
        v_add_f32 v8, v72, v8
        v_add_f32 v9, v73, v9
        v_add_f32 v10, v74, v10
        v_add_f32 v11, v75, v11
        v_add_f32 v12, v76, v12
        v_add_f32 v13, v77, v13
        v_add_f32 v14, v78, v14
        v_add_f32 v15, v79, v15
        v_add_f32 v16, v80, v16
        v_add_f32 v17, v81, v17
        v_add_f32 v18, v82, v18
        v_add_f32 v19, v83, v19
        v_add_f32 v20, v84, v20
        v_add_f32 v21, v85, v21
        v_add_f32 v22, v86, v22
        v_add_f32 v23, v87, v23
        v_add_f32 v24, v88, v24
        v_add_f32 v25, v89, v25
        v_add_f32 v26, v90, v26
        v_add_f32 v27, v91, v27
        v_add_f32 v28, v92, v28
        v_add_f32 v29, v93, v29
        v_add_f32 v30, v94, v30
        v_add_f32 v31, v95, v31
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
        v_add_f32 v64, v128, v64
        v_add_f32 v65, v129, v65
        v_add_f32 v66, v130, v66
        v_add_f32 v67, v131, v67
        v_add_f32 v68, v132, v68
        v_add_f32 v69, v133, v69
        v_add_f32 v70, v134, v70
        v_add_f32 v71, v135, v71
.Lwhole:
        // the residual the result is added to, when there is one (ACCUMULATE_ARGUMENT)
        s_cmp_eq_u32 s37, 0
        s_cbranch_scc1 .Lnoresidual
        v_lshlrev_b32 v218, 3, v4
        v_add_u32 v216, v215, v3
        v_mul_lo_u32 v216, s11, v216
        v_add_u32 v217, v214, v218
        v_add_u32 v216, v217, v216
        v_lshlrev_b32 v216, 2, v216
        global_load_dwordx4 v[72:75], v216, s[4:5]
        global_load_dwordx4 v[76:79], v216, s[4:5] offset:16
        v_add_u32 v216, v215, v3
        v_add_u32 v216, 16, v216
        v_mul_lo_u32 v216, s11, v216
        v_add_u32 v217, v214, v218
        v_add_u32 v216, v217, v216
        v_lshlrev_b32 v216, 2, v216
        global_load_dwordx4 v[80:83], v216, s[4:5]
        global_load_dwordx4 v[84:87], v216, s[4:5] offset:16
        v_add_u32 v216, v215, v3
        v_add_u32 v216, 32, v216
        v_mul_lo_u32 v216, s11, v216
        v_add_u32 v217, v214, v218
        v_add_u32 v216, v217, v216
        v_lshlrev_b32 v216, 2, v216
        global_load_dwordx4 v[88:91], v216, s[4:5]
        global_load_dwordx4 v[92:95], v216, s[4:5] offset:16
        v_add_u32 v216, v215, v3
        v_add_u32 v216, 48, v216
        v_mul_lo_u32 v216, s11, v216
        v_add_u32 v217, v214, v218
        v_add_u32 v216, v217, v216
        v_lshlrev_b32 v216, 2, v216
        global_load_dwordx4 v[96:99], v216, s[4:5]
        global_load_dwordx4 v[100:103], v216, s[4:5] offset:16
        v_add_u32 v216, v215, v3
        v_mul_lo_u32 v216, s11, v216
        v_add_u32 v217, v214, v218
        v_add_u32 v217, 16, v217
        v_add_u32 v216, v217, v216
        v_lshlrev_b32 v216, 2, v216
        global_load_dwordx4 v[104:107], v216, s[4:5]
        global_load_dwordx4 v[108:111], v216, s[4:5] offset:16
        v_add_u32 v216, v215, v3
        v_add_u32 v216, 16, v216
        v_mul_lo_u32 v216, s11, v216
        v_add_u32 v217, v214, v218
        v_add_u32 v217, 16, v217
        v_add_u32 v216, v217, v216
        v_lshlrev_b32 v216, 2, v216
        global_load_dwordx4 v[112:115], v216, s[4:5]
        global_load_dwordx4 v[116:119], v216, s[4:5] offset:16
        v_add_u32 v216, v215, v3
        v_add_u32 v216, 32, v216
        v_mul_lo_u32 v216, s11, v216
        v_add_u32 v217, v214, v218
        v_add_u32 v217, 16, v217
        v_add_u32 v216, v217, v216
        v_lshlrev_b32 v216, 2, v216
        global_load_dwordx4 v[120:123], v216, s[4:5]
        global_load_dwordx4 v[124:127], v216, s[4:5] offset:16
        v_add_u32 v216, v215, v3
        v_add_u32 v216, 48, v216
        v_mul_lo_u32 v216, s11, v216
        v_add_u32 v217, v214, v218
        v_add_u32 v217, 16, v217
        v_add_u32 v216, v217, v216
        v_lshlrev_b32 v216, 2, v216
        global_load_dwordx4 v[128:131], v216, s[4:5]
        global_load_dwordx4 v[132:135], v216, s[4:5] offset:16
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_add_f32 v8, v72, v8
        v_add_f32 v9, v73, v9
        v_add_f32 v10, v74, v10
        v_add_f32 v11, v75, v11
        v_add_f32 v12, v76, v12
        v_add_f32 v13, v77, v13
        v_add_f32 v14, v78, v14
        v_add_f32 v15, v79, v15
        v_add_f32 v16, v80, v16
        v_add_f32 v17, v81, v17
        v_add_f32 v18, v82, v18
        v_add_f32 v19, v83, v19
        v_add_f32 v20, v84, v20
        v_add_f32 v21, v85, v21
        v_add_f32 v22, v86, v22
        v_add_f32 v23, v87, v23
        v_add_f32 v24, v88, v24
        v_add_f32 v25, v89, v25
        v_add_f32 v26, v90, v26
        v_add_f32 v27, v91, v27
        v_add_f32 v28, v92, v28
        v_add_f32 v29, v93, v29
        v_add_f32 v30, v94, v30
        v_add_f32 v31, v95, v31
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
        v_add_f32 v64, v128, v64
        v_add_f32 v65, v129, v65
        v_add_f32 v66, v130, v66
        v_add_f32 v67, v131, v67
        v_add_f32 v68, v132, v68
        v_add_f32 v69, v133, v69
        v_add_f32 v70, v134, v70
        v_add_f32 v71, v135, v71
.Lnoresidual:
        // the result, token major
        v_lshlrev_b32 v218, 3, v4
        v_add_u32 v216, v215, v3
        v_mul_lo_u32 v216, s11, v216
        v_add_u32 v217, v214, v218
        v_add_u32 v216, v217, v216
        v_lshlrev_b32 v216, 2, v216
        global_store_dwordx4 v216, v[8:11], s[4:5]
        global_store_dwordx4 v216, v[12:15], s[4:5] offset:16
        v_add_u32 v216, v215, v3
        v_add_u32 v216, 16, v216
        v_mul_lo_u32 v216, s11, v216
        v_add_u32 v217, v214, v218
        v_add_u32 v216, v217, v216
        v_lshlrev_b32 v216, 2, v216
        global_store_dwordx4 v216, v[16:19], s[4:5]
        global_store_dwordx4 v216, v[20:23], s[4:5] offset:16
        v_add_u32 v216, v215, v3
        v_add_u32 v216, 32, v216
        v_mul_lo_u32 v216, s11, v216
        v_add_u32 v217, v214, v218
        v_add_u32 v216, v217, v216
        v_lshlrev_b32 v216, 2, v216
        global_store_dwordx4 v216, v[24:27], s[4:5]
        global_store_dwordx4 v216, v[28:31], s[4:5] offset:16
        v_add_u32 v216, v215, v3
        v_add_u32 v216, 48, v216
        v_mul_lo_u32 v216, s11, v216
        v_add_u32 v217, v214, v218
        v_add_u32 v216, v217, v216
        v_lshlrev_b32 v216, 2, v216
        global_store_dwordx4 v216, v[32:35], s[4:5]
        global_store_dwordx4 v216, v[36:39], s[4:5] offset:16
        v_add_u32 v216, v215, v3
        v_mul_lo_u32 v216, s11, v216
        v_add_u32 v217, v214, v218
        v_add_u32 v217, 16, v217
        v_add_u32 v216, v217, v216
        v_lshlrev_b32 v216, 2, v216
        global_store_dwordx4 v216, v[40:43], s[4:5]
        global_store_dwordx4 v216, v[44:47], s[4:5] offset:16
        v_add_u32 v216, v215, v3
        v_add_u32 v216, 16, v216
        v_mul_lo_u32 v216, s11, v216
        v_add_u32 v217, v214, v218
        v_add_u32 v217, 16, v217
        v_add_u32 v216, v217, v216
        v_lshlrev_b32 v216, 2, v216
        global_store_dwordx4 v216, v[48:51], s[4:5]
        global_store_dwordx4 v216, v[52:55], s[4:5] offset:16
        v_add_u32 v216, v215, v3
        v_add_u32 v216, 32, v216
        v_mul_lo_u32 v216, s11, v216
        v_add_u32 v217, v214, v218
        v_add_u32 v217, 16, v217
        v_add_u32 v216, v217, v216
        v_lshlrev_b32 v216, 2, v216
        global_store_dwordx4 v216, v[56:59], s[4:5]
        global_store_dwordx4 v216, v[60:63], s[4:5] offset:16
        v_add_u32 v216, v215, v3
        v_add_u32 v216, 48, v216
        v_mul_lo_u32 v216, s11, v216
        v_add_u32 v217, v214, v218
        v_add_u32 v217, 16, v217
        v_add_u32 v216, v217, v216
        v_lshlrev_b32 v216, 2, v216
        global_store_dwordx4 v216, v[64:67], s[4:5]
        global_store_dwordx4 v216, v[68:71], s[4:5] offset:16
        s_cmp_eq_u64 s[34:35], 0
        s_cbranch_scc1 .Lnomirror
        s_bitcmp1_b32 s33, 31
        s_cbranch_scc1 .Lmirrorbf16
        v_add_u32 v216, v215, v3
        v_cmp_gt_u32 vcc_lo, s33, v216
        s_and_saveexec_b32 s36, vcc_lo
        v_mul_lo_u32 v216, s11, v216
        v_add_u32 v217, v214, v218
        v_add_u32 v216, v217, v216
        v_lshlrev_b32 v216, 2, v216
        global_store_dwordx4 v216, v[8:11], s[34:35]
        global_store_dwordx4 v216, v[12:15], s[34:35] offset:16
        s_mov_b32 exec_lo, s36
        v_add_u32 v216, v215, v3
        v_add_u32 v216, 16, v216
        v_cmp_gt_u32 vcc_lo, s33, v216
        s_and_saveexec_b32 s36, vcc_lo
        v_mul_lo_u32 v216, s11, v216
        v_add_u32 v217, v214, v218
        v_add_u32 v216, v217, v216
        v_lshlrev_b32 v216, 2, v216
        global_store_dwordx4 v216, v[16:19], s[34:35]
        global_store_dwordx4 v216, v[20:23], s[34:35] offset:16
        s_mov_b32 exec_lo, s36
        v_add_u32 v216, v215, v3
        v_add_u32 v216, 32, v216
        v_cmp_gt_u32 vcc_lo, s33, v216
        s_and_saveexec_b32 s36, vcc_lo
        v_mul_lo_u32 v216, s11, v216
        v_add_u32 v217, v214, v218
        v_add_u32 v216, v217, v216
        v_lshlrev_b32 v216, 2, v216
        global_store_dwordx4 v216, v[24:27], s[34:35]
        global_store_dwordx4 v216, v[28:31], s[34:35] offset:16
        s_mov_b32 exec_lo, s36
        v_add_u32 v216, v215, v3
        v_add_u32 v216, 48, v216
        v_cmp_gt_u32 vcc_lo, s33, v216
        s_and_saveexec_b32 s36, vcc_lo
        v_mul_lo_u32 v216, s11, v216
        v_add_u32 v217, v214, v218
        v_add_u32 v216, v217, v216
        v_lshlrev_b32 v216, 2, v216
        global_store_dwordx4 v216, v[32:35], s[34:35]
        global_store_dwordx4 v216, v[36:39], s[34:35] offset:16
        s_mov_b32 exec_lo, s36
        v_add_u32 v216, v215, v3
        v_cmp_gt_u32 vcc_lo, s33, v216
        s_and_saveexec_b32 s36, vcc_lo
        v_mul_lo_u32 v216, s11, v216
        v_add_u32 v217, v214, v218
        v_add_u32 v217, 16, v217
        v_add_u32 v216, v217, v216
        v_lshlrev_b32 v216, 2, v216
        global_store_dwordx4 v216, v[40:43], s[34:35]
        global_store_dwordx4 v216, v[44:47], s[34:35] offset:16
        s_mov_b32 exec_lo, s36
        v_add_u32 v216, v215, v3
        v_add_u32 v216, 16, v216
        v_cmp_gt_u32 vcc_lo, s33, v216
        s_and_saveexec_b32 s36, vcc_lo
        v_mul_lo_u32 v216, s11, v216
        v_add_u32 v217, v214, v218
        v_add_u32 v217, 16, v217
        v_add_u32 v216, v217, v216
        v_lshlrev_b32 v216, 2, v216
        global_store_dwordx4 v216, v[48:51], s[34:35]
        global_store_dwordx4 v216, v[52:55], s[34:35] offset:16
        s_mov_b32 exec_lo, s36
        v_add_u32 v216, v215, v3
        v_add_u32 v216, 32, v216
        v_cmp_gt_u32 vcc_lo, s33, v216
        s_and_saveexec_b32 s36, vcc_lo
        v_mul_lo_u32 v216, s11, v216
        v_add_u32 v217, v214, v218
        v_add_u32 v217, 16, v217
        v_add_u32 v216, v217, v216
        v_lshlrev_b32 v216, 2, v216
        global_store_dwordx4 v216, v[56:59], s[34:35]
        global_store_dwordx4 v216, v[60:63], s[34:35] offset:16
        s_mov_b32 exec_lo, s36
        v_add_u32 v216, v215, v3
        v_add_u32 v216, 48, v216
        v_cmp_gt_u32 vcc_lo, s33, v216
        s_and_saveexec_b32 s36, vcc_lo
        v_mul_lo_u32 v216, s11, v216
        v_add_u32 v217, v214, v218
        v_add_u32 v217, 16, v217
        v_add_u32 v216, v217, v216
        v_lshlrev_b32 v216, 2, v216
        global_store_dwordx4 v216, v[64:67], s[34:35]
        global_store_dwordx4 v216, v[68:71], s[34:35] offset:16
        s_mov_b32 exec_lo, s36
        s_branch .Lnomirror
        // the BF16 exchange: each value rounded to BF16, two bytes a value (MIRROR_BF16)
.Lmirrorbf16:
        s_bitset0_b32 s33, 31
        v_add_u32 v216, v215, v3
        v_cmp_gt_u32 vcc_lo, s33, v216
        s_and_saveexec_b32 s36, vcc_lo
        v_mul_lo_u32 v216, s11, v216
        v_add_u32 v217, v214, v218
        v_add_u32 v216, v217, v216
        v_lshlrev_b32 v216, 2, v216
        v_bfe_u32 v72, v8, 16, 1
        v_add3_u32 v72, v8, v72, 0x7fff
        v_cmp_u_f32 vcc_lo, v8, v8
        v_cndmask_b32_e64 v72, v72, 0x7fc00000, vcc_lo
        v_bfe_u32 v73, v9, 16, 1
        v_add3_u32 v73, v9, v73, 0x7fff
        v_cmp_u_f32 vcc_lo, v9, v9
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v73, v73, 0x7fc00000, vcc_lo
        v_perm_b32 v8, v73, v72, 0x7060302
        v_bfe_u32 v72, v10, 16, 1
        v_add3_u32 v72, v10, v72, 0x7fff
        v_cmp_u_f32 vcc_lo, v10, v10
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v72, v72, 0x7fc00000, vcc_lo
        v_bfe_u32 v73, v11, 16, 1
        v_add3_u32 v73, v11, v73, 0x7fff
        v_cmp_u_f32 vcc_lo, v11, v11
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v73, v73, 0x7fc00000, vcc_lo
        v_perm_b32 v9, v73, v72, 0x7060302
        v_bfe_u32 v72, v12, 16, 1
        v_add3_u32 v72, v12, v72, 0x7fff
        v_cmp_u_f32 vcc_lo, v12, v12
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v72, v72, 0x7fc00000, vcc_lo
        v_bfe_u32 v73, v13, 16, 1
        v_add3_u32 v73, v13, v73, 0x7fff
        v_cmp_u_f32 vcc_lo, v13, v13
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v73, v73, 0x7fc00000, vcc_lo
        v_perm_b32 v10, v73, v72, 0x7060302
        v_bfe_u32 v72, v14, 16, 1
        v_add3_u32 v72, v14, v72, 0x7fff
        v_cmp_u_f32 vcc_lo, v14, v14
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v72, v72, 0x7fc00000, vcc_lo
        v_bfe_u32 v73, v15, 16, 1
        v_add3_u32 v73, v15, v73, 0x7fff
        v_cmp_u_f32 vcc_lo, v15, v15
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v73, v73, 0x7fc00000, vcc_lo
        v_perm_b32 v11, v73, v72, 0x7060302
        v_lshrrev_b32 v216, 1, v216
        global_store_dwordx4 v216, v[8:11], s[34:35]
        s_mov_b32 exec_lo, s36
        v_add_u32 v216, v215, v3
        v_add_u32 v216, 16, v216
        v_cmp_gt_u32 vcc_lo, s33, v216
        s_and_saveexec_b32 s36, vcc_lo
        v_mul_lo_u32 v216, s11, v216
        v_add_u32 v217, v214, v218
        v_add_u32 v216, v217, v216
        v_lshlrev_b32 v216, 2, v216
        v_bfe_u32 v72, v16, 16, 1
        v_add3_u32 v72, v16, v72, 0x7fff
        v_cmp_u_f32 vcc_lo, v16, v16
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v72, v72, 0x7fc00000, vcc_lo
        v_bfe_u32 v73, v17, 16, 1
        v_add3_u32 v73, v17, v73, 0x7fff
        v_cmp_u_f32 vcc_lo, v17, v17
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v73, v73, 0x7fc00000, vcc_lo
        v_perm_b32 v16, v73, v72, 0x7060302
        v_bfe_u32 v72, v18, 16, 1
        v_add3_u32 v72, v18, v72, 0x7fff
        v_cmp_u_f32 vcc_lo, v18, v18
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v72, v72, 0x7fc00000, vcc_lo
        v_bfe_u32 v73, v19, 16, 1
        v_add3_u32 v73, v19, v73, 0x7fff
        v_cmp_u_f32 vcc_lo, v19, v19
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v73, v73, 0x7fc00000, vcc_lo
        v_perm_b32 v17, v73, v72, 0x7060302
        v_bfe_u32 v72, v20, 16, 1
        v_add3_u32 v72, v20, v72, 0x7fff
        v_cmp_u_f32 vcc_lo, v20, v20
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v72, v72, 0x7fc00000, vcc_lo
        v_bfe_u32 v73, v21, 16, 1
        v_add3_u32 v73, v21, v73, 0x7fff
        v_cmp_u_f32 vcc_lo, v21, v21
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v73, v73, 0x7fc00000, vcc_lo
        v_perm_b32 v18, v73, v72, 0x7060302
        v_bfe_u32 v72, v22, 16, 1
        v_add3_u32 v72, v22, v72, 0x7fff
        v_cmp_u_f32 vcc_lo, v22, v22
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v72, v72, 0x7fc00000, vcc_lo
        v_bfe_u32 v73, v23, 16, 1
        v_add3_u32 v73, v23, v73, 0x7fff
        v_cmp_u_f32 vcc_lo, v23, v23
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v73, v73, 0x7fc00000, vcc_lo
        v_perm_b32 v19, v73, v72, 0x7060302
        v_lshrrev_b32 v216, 1, v216
        global_store_dwordx4 v216, v[16:19], s[34:35]
        s_mov_b32 exec_lo, s36
        v_add_u32 v216, v215, v3
        v_add_u32 v216, 32, v216
        v_cmp_gt_u32 vcc_lo, s33, v216
        s_and_saveexec_b32 s36, vcc_lo
        v_mul_lo_u32 v216, s11, v216
        v_add_u32 v217, v214, v218
        v_add_u32 v216, v217, v216
        v_lshlrev_b32 v216, 2, v216
        v_bfe_u32 v72, v24, 16, 1
        v_add3_u32 v72, v24, v72, 0x7fff
        v_cmp_u_f32 vcc_lo, v24, v24
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v72, v72, 0x7fc00000, vcc_lo
        v_bfe_u32 v73, v25, 16, 1
        v_add3_u32 v73, v25, v73, 0x7fff
        v_cmp_u_f32 vcc_lo, v25, v25
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v73, v73, 0x7fc00000, vcc_lo
        v_perm_b32 v24, v73, v72, 0x7060302
        v_bfe_u32 v72, v26, 16, 1
        v_add3_u32 v72, v26, v72, 0x7fff
        v_cmp_u_f32 vcc_lo, v26, v26
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v72, v72, 0x7fc00000, vcc_lo
        v_bfe_u32 v73, v27, 16, 1
        v_add3_u32 v73, v27, v73, 0x7fff
        v_cmp_u_f32 vcc_lo, v27, v27
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v73, v73, 0x7fc00000, vcc_lo
        v_perm_b32 v25, v73, v72, 0x7060302
        v_bfe_u32 v72, v28, 16, 1
        v_add3_u32 v72, v28, v72, 0x7fff
        v_cmp_u_f32 vcc_lo, v28, v28
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v72, v72, 0x7fc00000, vcc_lo
        v_bfe_u32 v73, v29, 16, 1
        v_add3_u32 v73, v29, v73, 0x7fff
        v_cmp_u_f32 vcc_lo, v29, v29
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v73, v73, 0x7fc00000, vcc_lo
        v_perm_b32 v26, v73, v72, 0x7060302
        v_bfe_u32 v72, v30, 16, 1
        v_add3_u32 v72, v30, v72, 0x7fff
        v_cmp_u_f32 vcc_lo, v30, v30
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v72, v72, 0x7fc00000, vcc_lo
        v_bfe_u32 v73, v31, 16, 1
        v_add3_u32 v73, v31, v73, 0x7fff
        v_cmp_u_f32 vcc_lo, v31, v31
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v73, v73, 0x7fc00000, vcc_lo
        v_perm_b32 v27, v73, v72, 0x7060302
        v_lshrrev_b32 v216, 1, v216
        global_store_dwordx4 v216, v[24:27], s[34:35]
        s_mov_b32 exec_lo, s36
        v_add_u32 v216, v215, v3
        v_add_u32 v216, 48, v216
        v_cmp_gt_u32 vcc_lo, s33, v216
        s_and_saveexec_b32 s36, vcc_lo
        v_mul_lo_u32 v216, s11, v216
        v_add_u32 v217, v214, v218
        v_add_u32 v216, v217, v216
        v_lshlrev_b32 v216, 2, v216
        v_bfe_u32 v72, v32, 16, 1
        v_add3_u32 v72, v32, v72, 0x7fff
        v_cmp_u_f32 vcc_lo, v32, v32
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v72, v72, 0x7fc00000, vcc_lo
        v_bfe_u32 v73, v33, 16, 1
        v_add3_u32 v73, v33, v73, 0x7fff
        v_cmp_u_f32 vcc_lo, v33, v33
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v73, v73, 0x7fc00000, vcc_lo
        v_perm_b32 v32, v73, v72, 0x7060302
        v_bfe_u32 v72, v34, 16, 1
        v_add3_u32 v72, v34, v72, 0x7fff
        v_cmp_u_f32 vcc_lo, v34, v34
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v72, v72, 0x7fc00000, vcc_lo
        v_bfe_u32 v73, v35, 16, 1
        v_add3_u32 v73, v35, v73, 0x7fff
        v_cmp_u_f32 vcc_lo, v35, v35
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v73, v73, 0x7fc00000, vcc_lo
        v_perm_b32 v33, v73, v72, 0x7060302
        v_bfe_u32 v72, v36, 16, 1
        v_add3_u32 v72, v36, v72, 0x7fff
        v_cmp_u_f32 vcc_lo, v36, v36
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v72, v72, 0x7fc00000, vcc_lo
        v_bfe_u32 v73, v37, 16, 1
        v_add3_u32 v73, v37, v73, 0x7fff
        v_cmp_u_f32 vcc_lo, v37, v37
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v73, v73, 0x7fc00000, vcc_lo
        v_perm_b32 v34, v73, v72, 0x7060302
        v_bfe_u32 v72, v38, 16, 1
        v_add3_u32 v72, v38, v72, 0x7fff
        v_cmp_u_f32 vcc_lo, v38, v38
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v72, v72, 0x7fc00000, vcc_lo
        v_bfe_u32 v73, v39, 16, 1
        v_add3_u32 v73, v39, v73, 0x7fff
        v_cmp_u_f32 vcc_lo, v39, v39
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v73, v73, 0x7fc00000, vcc_lo
        v_perm_b32 v35, v73, v72, 0x7060302
        v_lshrrev_b32 v216, 1, v216
        global_store_dwordx4 v216, v[32:35], s[34:35]
        s_mov_b32 exec_lo, s36
        v_add_u32 v216, v215, v3
        v_cmp_gt_u32 vcc_lo, s33, v216
        s_and_saveexec_b32 s36, vcc_lo
        v_mul_lo_u32 v216, s11, v216
        v_add_u32 v217, v214, v218
        v_add_u32 v217, 16, v217
        v_add_u32 v216, v217, v216
        v_lshlrev_b32 v216, 2, v216
        v_bfe_u32 v72, v40, 16, 1
        v_add3_u32 v72, v40, v72, 0x7fff
        v_cmp_u_f32 vcc_lo, v40, v40
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v72, v72, 0x7fc00000, vcc_lo
        v_bfe_u32 v73, v41, 16, 1
        v_add3_u32 v73, v41, v73, 0x7fff
        v_cmp_u_f32 vcc_lo, v41, v41
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v73, v73, 0x7fc00000, vcc_lo
        v_perm_b32 v40, v73, v72, 0x7060302
        v_bfe_u32 v72, v42, 16, 1
        v_add3_u32 v72, v42, v72, 0x7fff
        v_cmp_u_f32 vcc_lo, v42, v42
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v72, v72, 0x7fc00000, vcc_lo
        v_bfe_u32 v73, v43, 16, 1
        v_add3_u32 v73, v43, v73, 0x7fff
        v_cmp_u_f32 vcc_lo, v43, v43
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v73, v73, 0x7fc00000, vcc_lo
        v_perm_b32 v41, v73, v72, 0x7060302
        v_bfe_u32 v72, v44, 16, 1
        v_add3_u32 v72, v44, v72, 0x7fff
        v_cmp_u_f32 vcc_lo, v44, v44
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v72, v72, 0x7fc00000, vcc_lo
        v_bfe_u32 v73, v45, 16, 1
        v_add3_u32 v73, v45, v73, 0x7fff
        v_cmp_u_f32 vcc_lo, v45, v45
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v73, v73, 0x7fc00000, vcc_lo
        v_perm_b32 v42, v73, v72, 0x7060302
        v_bfe_u32 v72, v46, 16, 1
        v_add3_u32 v72, v46, v72, 0x7fff
        v_cmp_u_f32 vcc_lo, v46, v46
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v72, v72, 0x7fc00000, vcc_lo
        v_bfe_u32 v73, v47, 16, 1
        v_add3_u32 v73, v47, v73, 0x7fff
        v_cmp_u_f32 vcc_lo, v47, v47
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v73, v73, 0x7fc00000, vcc_lo
        v_perm_b32 v43, v73, v72, 0x7060302
        v_lshrrev_b32 v216, 1, v216
        global_store_dwordx4 v216, v[40:43], s[34:35]
        s_mov_b32 exec_lo, s36
        v_add_u32 v216, v215, v3
        v_add_u32 v216, 16, v216
        v_cmp_gt_u32 vcc_lo, s33, v216
        s_and_saveexec_b32 s36, vcc_lo
        v_mul_lo_u32 v216, s11, v216
        v_add_u32 v217, v214, v218
        v_add_u32 v217, 16, v217
        v_add_u32 v216, v217, v216
        v_lshlrev_b32 v216, 2, v216
        v_bfe_u32 v72, v48, 16, 1
        v_add3_u32 v72, v48, v72, 0x7fff
        v_cmp_u_f32 vcc_lo, v48, v48
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v72, v72, 0x7fc00000, vcc_lo
        v_bfe_u32 v73, v49, 16, 1
        v_add3_u32 v73, v49, v73, 0x7fff
        v_cmp_u_f32 vcc_lo, v49, v49
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v73, v73, 0x7fc00000, vcc_lo
        v_perm_b32 v48, v73, v72, 0x7060302
        v_bfe_u32 v72, v50, 16, 1
        v_add3_u32 v72, v50, v72, 0x7fff
        v_cmp_u_f32 vcc_lo, v50, v50
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v72, v72, 0x7fc00000, vcc_lo
        v_bfe_u32 v73, v51, 16, 1
        v_add3_u32 v73, v51, v73, 0x7fff
        v_cmp_u_f32 vcc_lo, v51, v51
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v73, v73, 0x7fc00000, vcc_lo
        v_perm_b32 v49, v73, v72, 0x7060302
        v_bfe_u32 v72, v52, 16, 1
        v_add3_u32 v72, v52, v72, 0x7fff
        v_cmp_u_f32 vcc_lo, v52, v52
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v72, v72, 0x7fc00000, vcc_lo
        v_bfe_u32 v73, v53, 16, 1
        v_add3_u32 v73, v53, v73, 0x7fff
        v_cmp_u_f32 vcc_lo, v53, v53
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v73, v73, 0x7fc00000, vcc_lo
        v_perm_b32 v50, v73, v72, 0x7060302
        v_bfe_u32 v72, v54, 16, 1
        v_add3_u32 v72, v54, v72, 0x7fff
        v_cmp_u_f32 vcc_lo, v54, v54
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v72, v72, 0x7fc00000, vcc_lo
        v_bfe_u32 v73, v55, 16, 1
        v_add3_u32 v73, v55, v73, 0x7fff
        v_cmp_u_f32 vcc_lo, v55, v55
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v73, v73, 0x7fc00000, vcc_lo
        v_perm_b32 v51, v73, v72, 0x7060302
        v_lshrrev_b32 v216, 1, v216
        global_store_dwordx4 v216, v[48:51], s[34:35]
        s_mov_b32 exec_lo, s36
        v_add_u32 v216, v215, v3
        v_add_u32 v216, 32, v216
        v_cmp_gt_u32 vcc_lo, s33, v216
        s_and_saveexec_b32 s36, vcc_lo
        v_mul_lo_u32 v216, s11, v216
        v_add_u32 v217, v214, v218
        v_add_u32 v217, 16, v217
        v_add_u32 v216, v217, v216
        v_lshlrev_b32 v216, 2, v216
        v_bfe_u32 v72, v56, 16, 1
        v_add3_u32 v72, v56, v72, 0x7fff
        v_cmp_u_f32 vcc_lo, v56, v56
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v72, v72, 0x7fc00000, vcc_lo
        v_bfe_u32 v73, v57, 16, 1
        v_add3_u32 v73, v57, v73, 0x7fff
        v_cmp_u_f32 vcc_lo, v57, v57
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v73, v73, 0x7fc00000, vcc_lo
        v_perm_b32 v56, v73, v72, 0x7060302
        v_bfe_u32 v72, v58, 16, 1
        v_add3_u32 v72, v58, v72, 0x7fff
        v_cmp_u_f32 vcc_lo, v58, v58
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v72, v72, 0x7fc00000, vcc_lo
        v_bfe_u32 v73, v59, 16, 1
        v_add3_u32 v73, v59, v73, 0x7fff
        v_cmp_u_f32 vcc_lo, v59, v59
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v73, v73, 0x7fc00000, vcc_lo
        v_perm_b32 v57, v73, v72, 0x7060302
        v_bfe_u32 v72, v60, 16, 1
        v_add3_u32 v72, v60, v72, 0x7fff
        v_cmp_u_f32 vcc_lo, v60, v60
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v72, v72, 0x7fc00000, vcc_lo
        v_bfe_u32 v73, v61, 16, 1
        v_add3_u32 v73, v61, v73, 0x7fff
        v_cmp_u_f32 vcc_lo, v61, v61
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v73, v73, 0x7fc00000, vcc_lo
        v_perm_b32 v58, v73, v72, 0x7060302
        v_bfe_u32 v72, v62, 16, 1
        v_add3_u32 v72, v62, v72, 0x7fff
        v_cmp_u_f32 vcc_lo, v62, v62
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v72, v72, 0x7fc00000, vcc_lo
        v_bfe_u32 v73, v63, 16, 1
        v_add3_u32 v73, v63, v73, 0x7fff
        v_cmp_u_f32 vcc_lo, v63, v63
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v73, v73, 0x7fc00000, vcc_lo
        v_perm_b32 v59, v73, v72, 0x7060302
        v_lshrrev_b32 v216, 1, v216
        global_store_dwordx4 v216, v[56:59], s[34:35]
        s_mov_b32 exec_lo, s36
        v_add_u32 v216, v215, v3
        v_add_u32 v216, 48, v216
        v_cmp_gt_u32 vcc_lo, s33, v216
        s_and_saveexec_b32 s36, vcc_lo
        v_mul_lo_u32 v216, s11, v216
        v_add_u32 v217, v214, v218
        v_add_u32 v217, 16, v217
        v_add_u32 v216, v217, v216
        v_lshlrev_b32 v216, 2, v216
        v_bfe_u32 v72, v64, 16, 1
        v_add3_u32 v72, v64, v72, 0x7fff
        v_cmp_u_f32 vcc_lo, v64, v64
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v72, v72, 0x7fc00000, vcc_lo
        v_bfe_u32 v73, v65, 16, 1
        v_add3_u32 v73, v65, v73, 0x7fff
        v_cmp_u_f32 vcc_lo, v65, v65
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v73, v73, 0x7fc00000, vcc_lo
        v_perm_b32 v64, v73, v72, 0x7060302
        v_bfe_u32 v72, v66, 16, 1
        v_add3_u32 v72, v66, v72, 0x7fff
        v_cmp_u_f32 vcc_lo, v66, v66
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v72, v72, 0x7fc00000, vcc_lo
        v_bfe_u32 v73, v67, 16, 1
        v_add3_u32 v73, v67, v73, 0x7fff
        v_cmp_u_f32 vcc_lo, v67, v67
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v73, v73, 0x7fc00000, vcc_lo
        v_perm_b32 v65, v73, v72, 0x7060302
        v_bfe_u32 v72, v68, 16, 1
        v_add3_u32 v72, v68, v72, 0x7fff
        v_cmp_u_f32 vcc_lo, v68, v68
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v72, v72, 0x7fc00000, vcc_lo
        v_bfe_u32 v73, v69, 16, 1
        v_add3_u32 v73, v69, v73, 0x7fff
        v_cmp_u_f32 vcc_lo, v69, v69
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v73, v73, 0x7fc00000, vcc_lo
        v_perm_b32 v66, v73, v72, 0x7060302
        v_bfe_u32 v72, v70, 16, 1
        v_add3_u32 v72, v70, v72, 0x7fff
        v_cmp_u_f32 vcc_lo, v70, v70
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v72, v72, 0x7fc00000, vcc_lo
        v_bfe_u32 v73, v71, 16, 1
        v_add3_u32 v73, v71, v73, 0x7fff
        v_cmp_u_f32 vcc_lo, v71, v71
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v73, v73, 0x7fc00000, vcc_lo
        v_perm_b32 v67, v73, v72, 0x7060302
        v_lshrrev_b32 v216, 1, v216
        global_store_dwordx4 v216, v[64:67], s[34:35]
        s_mov_b32 exec_lo, s36
.Lnomirror:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_endpgm
