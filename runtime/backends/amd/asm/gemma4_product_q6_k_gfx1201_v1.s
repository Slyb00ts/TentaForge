// =============================================================================
// File: gemma4_product_q6_k_gfx1201_v1.s
// Description: Project-owned gfx1201 Q6_K product of Gemma 4 (ADR-0016 amendment of 2026-12-02, slice 5): one lane an output row of the file's row-major Q6_K blocks, four tokens a workgroup, a step's integer sum_sub sc * (v_dot4_i32_iu8 of the unsigned six-bit codes and the Q8 codes less 32 times their sum), f32(d_a * f32(d * f32(I))) added from +0 over the steps in ascending order: the CPU oracle's integer product bit for bit, denormals kept.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj gemma4_product_q6_k_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx4 s[12:15], s[0:1], 0x20
        s_load_dwordx4 s[16:19], s[0:1], 0x30
        s_wait_kmcnt 0x0
        // the workgroup's token tile (low bits) and row tile
        s_lshl_b32 s28, 1, s18
        s_sub_u32 s28, s28, 1
        s_and_b32 s20, ttmp9, s28
        s_lshl_b32 s20, s20, 2
        s_lshr_b32 s21, ttmp9, s18
        s_cmp_ge_u32 s20, s16
        s_cbranch_scc1 .Lp_end
        // each token of the tile, the last token where the tile runs past it
        s_sub_u32 s29, s16, 1
        s_add_u32 s24, s20, 0
        s_min_u32 s24, s24, s29
        s_add_u32 s25, s20, 1
        s_min_u32 s25, s25, s29
        s_add_u32 s26, s20, 2
        s_min_u32 s26, s26, s29
        s_add_u32 s27, s20, 3
        s_min_u32 s27, s27, s29
        // v1: this lane's output row
        s_lshl_b32 s28, s21, 6
        v_add_nc_u32 v1, s28, v0
        v_cmp_gt_u32 vcc_lo, s14, v1
        s_and_saveexec_b32 s19, vcc_lo
        s_cbranch_execz .Lp_end
        // v2: the row's byte offset, K/256 * 210 a row
        s_lshr_b32 s22, s15, 8
        s_mul_i32 s28, s22, 210
        v_mul_u32_u24 v2, s28, v1
        v_mov_b32 v148, 0
        v_mov_b32 v149, 0
        v_mov_b32 v150, 0
        v_mov_b32 v151, 0
        s_mov_b32 s23, 0
.Lq6_step:
        v_and_b32 v4, 3, v2
        v_sub_nc_u32 v5, v2, v4
        global_load_dwordx4 v[8:11], v5, s[6:7] offset:0
        global_load_dwordx4 v[12:15], v5, s[6:7] offset:16
        global_load_dwordx4 v[16:19], v5, s[6:7] offset:32
        global_load_dwordx4 v[20:23], v5, s[6:7] offset:48
        global_load_dwordx4 v[24:27], v5, s[6:7] offset:64
        global_load_dwordx4 v[28:31], v5, s[6:7] offset:80
        global_load_dwordx4 v[32:35], v5, s[6:7] offset:96
        global_load_dwordx4 v[36:39], v5, s[6:7] offset:112
        global_load_dwordx4 v[40:43], v5, s[6:7] offset:128
        global_load_dwordx4 v[44:47], v5, s[6:7] offset:144
        global_load_dwordx4 v[48:51], v5, s[6:7] offset:160
        global_load_dwordx4 v[52:55], v5, s[6:7] offset:176
        global_load_dwordx4 v[56:59], v5, s[6:7] offset:192
        global_load_u16 v60, v2, s[6:7] offset:206
        global_load_u16 v152, v2, s[6:7] offset:208
        s_wait_loadcnt 0x0
        // d; the dword at 208 of a misaligned step is bytes 206..210 of the step
        v_cvt_f32_f16 v144, v152
        v_lshl_or_b32 v60, v152, 16, v60
        // realigned in place, ascending
        v_alignbyte_b32 v8, v9, v8, v4
        v_alignbyte_b32 v9, v10, v9, v4
        v_alignbyte_b32 v10, v11, v10, v4
        v_alignbyte_b32 v11, v12, v11, v4
        v_alignbyte_b32 v12, v13, v12, v4
        v_alignbyte_b32 v13, v14, v13, v4
        v_alignbyte_b32 v14, v15, v14, v4
        v_alignbyte_b32 v15, v16, v15, v4
        v_alignbyte_b32 v16, v17, v16, v4
        v_alignbyte_b32 v17, v18, v17, v4
        v_alignbyte_b32 v18, v19, v18, v4
        v_alignbyte_b32 v19, v20, v19, v4
        v_alignbyte_b32 v20, v21, v20, v4
        v_alignbyte_b32 v21, v22, v21, v4
        v_alignbyte_b32 v22, v23, v22, v4
        v_alignbyte_b32 v23, v24, v23, v4
        v_alignbyte_b32 v24, v25, v24, v4
        v_alignbyte_b32 v25, v26, v25, v4
        v_alignbyte_b32 v26, v27, v26, v4
        v_alignbyte_b32 v27, v28, v27, v4
        v_alignbyte_b32 v28, v29, v28, v4
        v_alignbyte_b32 v29, v30, v29, v4
        v_alignbyte_b32 v30, v31, v30, v4
        v_alignbyte_b32 v31, v32, v31, v4
        v_alignbyte_b32 v32, v33, v32, v4
        v_alignbyte_b32 v33, v34, v33, v4
        v_alignbyte_b32 v34, v35, v34, v4
        v_alignbyte_b32 v35, v36, v35, v4
        v_alignbyte_b32 v36, v37, v36, v4
        v_alignbyte_b32 v37, v38, v37, v4
        v_alignbyte_b32 v38, v39, v38, v4
        v_alignbyte_b32 v39, v40, v39, v4
        v_alignbyte_b32 v40, v41, v40, v4
        v_alignbyte_b32 v41, v42, v41, v4
        v_alignbyte_b32 v42, v43, v42, v4
        v_alignbyte_b32 v43, v44, v43, v4
        v_alignbyte_b32 v44, v45, v44, v4
        v_alignbyte_b32 v45, v46, v45, v4
        v_alignbyte_b32 v46, v47, v46, v4
        v_alignbyte_b32 v47, v48, v47, v4
        v_alignbyte_b32 v48, v49, v48, v4
        v_alignbyte_b32 v49, v50, v49, v4
        v_alignbyte_b32 v50, v51, v50, v4
        v_alignbyte_b32 v51, v52, v51, v4
        v_alignbyte_b32 v52, v53, v52, v4
        v_alignbyte_b32 v53, v54, v53, v4
        v_alignbyte_b32 v54, v55, v54, v4
        v_alignbyte_b32 v55, v56, v55, v4
        v_alignbyte_b32 v56, v57, v56, v4
        v_alignbyte_b32 v57, v58, v57, v4
        v_alignbyte_b32 v58, v59, v58, v4
        v_alignbyte_b32 v59, v60, v59, v4
        // the sixteen signed scales
        v_bfe_i32 v128, v56, 0, 8
        v_bfe_i32 v129, v56, 8, 8
        v_bfe_i32 v130, v56, 16, 8
        v_bfe_i32 v131, v56, 24, 8
        v_bfe_i32 v132, v57, 0, 8
        v_bfe_i32 v133, v57, 8, 8
        v_bfe_i32 v134, v57, 16, 8
        v_bfe_i32 v135, v57, 24, 8
        v_bfe_i32 v136, v58, 0, 8
        v_bfe_i32 v137, v58, 8, 8
        v_bfe_i32 v138, v58, 16, 8
        v_bfe_i32 v139, v58, 24, 8
        v_bfe_i32 v140, v59, 0, 8
        v_bfe_i32 v141, v59, 8, 8
        v_bfe_i32 v142, v59, 16, 8
        v_bfe_i32 v143, v59, 24, 8
        // the codes: (ql nibble) | (qh pair << 4), element order of ggml's Q6_K
        v_and_b32 v154, 0x0f0f0f0f, v8
        v_and_b32 v155, 0x03030303, v40
        v_lshl_or_b32 v64, v155, 4, v154
        v_and_b32 v154, 0x0f0f0f0f, v16
        v_lshrrev_b32 v155, 2, v40
        v_and_b32 v155, 0x03030303, v155
        v_lshl_or_b32 v72, v155, 4, v154
        v_lshrrev_b32 v154, 4, v8
        v_and_b32 v154, 0x0f0f0f0f, v154
        v_lshrrev_b32 v155, 4, v40
        v_and_b32 v155, 0x03030303, v155
        v_lshl_or_b32 v80, v155, 4, v154
        v_lshrrev_b32 v154, 4, v16
        v_and_b32 v154, 0x0f0f0f0f, v154
        v_lshrrev_b32 v155, 6, v40
        v_and_b32 v155, 0x03030303, v155
        v_lshl_or_b32 v88, v155, 4, v154
        v_and_b32 v154, 0x0f0f0f0f, v9
        v_and_b32 v155, 0x03030303, v41
        v_lshl_or_b32 v65, v155, 4, v154
        v_and_b32 v154, 0x0f0f0f0f, v17
        v_lshrrev_b32 v155, 2, v41
        v_and_b32 v155, 0x03030303, v155
        v_lshl_or_b32 v73, v155, 4, v154
        v_lshrrev_b32 v154, 4, v9
        v_and_b32 v154, 0x0f0f0f0f, v154
        v_lshrrev_b32 v155, 4, v41
        v_and_b32 v155, 0x03030303, v155
        v_lshl_or_b32 v81, v155, 4, v154
        v_lshrrev_b32 v154, 4, v17
        v_and_b32 v154, 0x0f0f0f0f, v154
        v_lshrrev_b32 v155, 6, v41
        v_and_b32 v155, 0x03030303, v155
        v_lshl_or_b32 v89, v155, 4, v154
        v_and_b32 v154, 0x0f0f0f0f, v10
        v_and_b32 v155, 0x03030303, v42
        v_lshl_or_b32 v66, v155, 4, v154
        v_and_b32 v154, 0x0f0f0f0f, v18
        v_lshrrev_b32 v155, 2, v42
        v_and_b32 v155, 0x03030303, v155
        v_lshl_or_b32 v74, v155, 4, v154
        v_lshrrev_b32 v154, 4, v10
        v_and_b32 v154, 0x0f0f0f0f, v154
        v_lshrrev_b32 v155, 4, v42
        v_and_b32 v155, 0x03030303, v155
        v_lshl_or_b32 v82, v155, 4, v154
        v_lshrrev_b32 v154, 4, v18
        v_and_b32 v154, 0x0f0f0f0f, v154
        v_lshrrev_b32 v155, 6, v42
        v_and_b32 v155, 0x03030303, v155
        v_lshl_or_b32 v90, v155, 4, v154
        v_and_b32 v154, 0x0f0f0f0f, v11
        v_and_b32 v155, 0x03030303, v43
        v_lshl_or_b32 v67, v155, 4, v154
        v_and_b32 v154, 0x0f0f0f0f, v19
        v_lshrrev_b32 v155, 2, v43
        v_and_b32 v155, 0x03030303, v155
        v_lshl_or_b32 v75, v155, 4, v154
        v_lshrrev_b32 v154, 4, v11
        v_and_b32 v154, 0x0f0f0f0f, v154
        v_lshrrev_b32 v155, 4, v43
        v_and_b32 v155, 0x03030303, v155
        v_lshl_or_b32 v83, v155, 4, v154
        v_lshrrev_b32 v154, 4, v19
        v_and_b32 v154, 0x0f0f0f0f, v154
        v_lshrrev_b32 v155, 6, v43
        v_and_b32 v155, 0x03030303, v155
        v_lshl_or_b32 v91, v155, 4, v154
        v_and_b32 v154, 0x0f0f0f0f, v12
        v_and_b32 v155, 0x03030303, v44
        v_lshl_or_b32 v68, v155, 4, v154
        v_and_b32 v154, 0x0f0f0f0f, v20
        v_lshrrev_b32 v155, 2, v44
        v_and_b32 v155, 0x03030303, v155
        v_lshl_or_b32 v76, v155, 4, v154
        v_lshrrev_b32 v154, 4, v12
        v_and_b32 v154, 0x0f0f0f0f, v154
        v_lshrrev_b32 v155, 4, v44
        v_and_b32 v155, 0x03030303, v155
        v_lshl_or_b32 v84, v155, 4, v154
        v_lshrrev_b32 v154, 4, v20
        v_and_b32 v154, 0x0f0f0f0f, v154
        v_lshrrev_b32 v155, 6, v44
        v_and_b32 v155, 0x03030303, v155
        v_lshl_or_b32 v92, v155, 4, v154
        v_and_b32 v154, 0x0f0f0f0f, v13
        v_and_b32 v155, 0x03030303, v45
        v_lshl_or_b32 v69, v155, 4, v154
        v_and_b32 v154, 0x0f0f0f0f, v21
        v_lshrrev_b32 v155, 2, v45
        v_and_b32 v155, 0x03030303, v155
        v_lshl_or_b32 v77, v155, 4, v154
        v_lshrrev_b32 v154, 4, v13
        v_and_b32 v154, 0x0f0f0f0f, v154
        v_lshrrev_b32 v155, 4, v45
        v_and_b32 v155, 0x03030303, v155
        v_lshl_or_b32 v85, v155, 4, v154
        v_lshrrev_b32 v154, 4, v21
        v_and_b32 v154, 0x0f0f0f0f, v154
        v_lshrrev_b32 v155, 6, v45
        v_and_b32 v155, 0x03030303, v155
        v_lshl_or_b32 v93, v155, 4, v154
        v_and_b32 v154, 0x0f0f0f0f, v14
        v_and_b32 v155, 0x03030303, v46
        v_lshl_or_b32 v70, v155, 4, v154
        v_and_b32 v154, 0x0f0f0f0f, v22
        v_lshrrev_b32 v155, 2, v46
        v_and_b32 v155, 0x03030303, v155
        v_lshl_or_b32 v78, v155, 4, v154
        v_lshrrev_b32 v154, 4, v14
        v_and_b32 v154, 0x0f0f0f0f, v154
        v_lshrrev_b32 v155, 4, v46
        v_and_b32 v155, 0x03030303, v155
        v_lshl_or_b32 v86, v155, 4, v154
        v_lshrrev_b32 v154, 4, v22
        v_and_b32 v154, 0x0f0f0f0f, v154
        v_lshrrev_b32 v155, 6, v46
        v_and_b32 v155, 0x03030303, v155
        v_lshl_or_b32 v94, v155, 4, v154
        v_and_b32 v154, 0x0f0f0f0f, v15
        v_and_b32 v155, 0x03030303, v47
        v_lshl_or_b32 v71, v155, 4, v154
        v_and_b32 v154, 0x0f0f0f0f, v23
        v_lshrrev_b32 v155, 2, v47
        v_and_b32 v155, 0x03030303, v155
        v_lshl_or_b32 v79, v155, 4, v154
        v_lshrrev_b32 v154, 4, v15
        v_and_b32 v154, 0x0f0f0f0f, v154
        v_lshrrev_b32 v155, 4, v47
        v_and_b32 v155, 0x03030303, v155
        v_lshl_or_b32 v87, v155, 4, v154
        v_lshrrev_b32 v154, 4, v23
        v_and_b32 v154, 0x0f0f0f0f, v154
        v_lshrrev_b32 v155, 6, v47
        v_and_b32 v155, 0x03030303, v155
        v_lshl_or_b32 v95, v155, 4, v154
        v_and_b32 v154, 0x0f0f0f0f, v24
        v_and_b32 v155, 0x03030303, v48
        v_lshl_or_b32 v96, v155, 4, v154
        v_and_b32 v154, 0x0f0f0f0f, v32
        v_lshrrev_b32 v155, 2, v48
        v_and_b32 v155, 0x03030303, v155
        v_lshl_or_b32 v104, v155, 4, v154
        v_lshrrev_b32 v154, 4, v24
        v_and_b32 v154, 0x0f0f0f0f, v154
        v_lshrrev_b32 v155, 4, v48
        v_and_b32 v155, 0x03030303, v155
        v_lshl_or_b32 v112, v155, 4, v154
        v_lshrrev_b32 v154, 4, v32
        v_and_b32 v154, 0x0f0f0f0f, v154
        v_lshrrev_b32 v155, 6, v48
        v_and_b32 v155, 0x03030303, v155
        v_lshl_or_b32 v120, v155, 4, v154
        v_and_b32 v154, 0x0f0f0f0f, v25
        v_and_b32 v155, 0x03030303, v49
        v_lshl_or_b32 v97, v155, 4, v154
        v_and_b32 v154, 0x0f0f0f0f, v33
        v_lshrrev_b32 v155, 2, v49
        v_and_b32 v155, 0x03030303, v155
        v_lshl_or_b32 v105, v155, 4, v154
        v_lshrrev_b32 v154, 4, v25
        v_and_b32 v154, 0x0f0f0f0f, v154
        v_lshrrev_b32 v155, 4, v49
        v_and_b32 v155, 0x03030303, v155
        v_lshl_or_b32 v113, v155, 4, v154
        v_lshrrev_b32 v154, 4, v33
        v_and_b32 v154, 0x0f0f0f0f, v154
        v_lshrrev_b32 v155, 6, v49
        v_and_b32 v155, 0x03030303, v155
        v_lshl_or_b32 v121, v155, 4, v154
        v_and_b32 v154, 0x0f0f0f0f, v26
        v_and_b32 v155, 0x03030303, v50
        v_lshl_or_b32 v98, v155, 4, v154
        v_and_b32 v154, 0x0f0f0f0f, v34
        v_lshrrev_b32 v155, 2, v50
        v_and_b32 v155, 0x03030303, v155
        v_lshl_or_b32 v106, v155, 4, v154
        v_lshrrev_b32 v154, 4, v26
        v_and_b32 v154, 0x0f0f0f0f, v154
        v_lshrrev_b32 v155, 4, v50
        v_and_b32 v155, 0x03030303, v155
        v_lshl_or_b32 v114, v155, 4, v154
        v_lshrrev_b32 v154, 4, v34
        v_and_b32 v154, 0x0f0f0f0f, v154
        v_lshrrev_b32 v155, 6, v50
        v_and_b32 v155, 0x03030303, v155
        v_lshl_or_b32 v122, v155, 4, v154
        v_and_b32 v154, 0x0f0f0f0f, v27
        v_and_b32 v155, 0x03030303, v51
        v_lshl_or_b32 v99, v155, 4, v154
        v_and_b32 v154, 0x0f0f0f0f, v35
        v_lshrrev_b32 v155, 2, v51
        v_and_b32 v155, 0x03030303, v155
        v_lshl_or_b32 v107, v155, 4, v154
        v_lshrrev_b32 v154, 4, v27
        v_and_b32 v154, 0x0f0f0f0f, v154
        v_lshrrev_b32 v155, 4, v51
        v_and_b32 v155, 0x03030303, v155
        v_lshl_or_b32 v115, v155, 4, v154
        v_lshrrev_b32 v154, 4, v35
        v_and_b32 v154, 0x0f0f0f0f, v154
        v_lshrrev_b32 v155, 6, v51
        v_and_b32 v155, 0x03030303, v155
        v_lshl_or_b32 v123, v155, 4, v154
        v_and_b32 v154, 0x0f0f0f0f, v28
        v_and_b32 v155, 0x03030303, v52
        v_lshl_or_b32 v100, v155, 4, v154
        v_and_b32 v154, 0x0f0f0f0f, v36
        v_lshrrev_b32 v155, 2, v52
        v_and_b32 v155, 0x03030303, v155
        v_lshl_or_b32 v108, v155, 4, v154
        v_lshrrev_b32 v154, 4, v28
        v_and_b32 v154, 0x0f0f0f0f, v154
        v_lshrrev_b32 v155, 4, v52
        v_and_b32 v155, 0x03030303, v155
        v_lshl_or_b32 v116, v155, 4, v154
        v_lshrrev_b32 v154, 4, v36
        v_and_b32 v154, 0x0f0f0f0f, v154
        v_lshrrev_b32 v155, 6, v52
        v_and_b32 v155, 0x03030303, v155
        v_lshl_or_b32 v124, v155, 4, v154
        v_and_b32 v154, 0x0f0f0f0f, v29
        v_and_b32 v155, 0x03030303, v53
        v_lshl_or_b32 v101, v155, 4, v154
        v_and_b32 v154, 0x0f0f0f0f, v37
        v_lshrrev_b32 v155, 2, v53
        v_and_b32 v155, 0x03030303, v155
        v_lshl_or_b32 v109, v155, 4, v154
        v_lshrrev_b32 v154, 4, v29
        v_and_b32 v154, 0x0f0f0f0f, v154
        v_lshrrev_b32 v155, 4, v53
        v_and_b32 v155, 0x03030303, v155
        v_lshl_or_b32 v117, v155, 4, v154
        v_lshrrev_b32 v154, 4, v37
        v_and_b32 v154, 0x0f0f0f0f, v154
        v_lshrrev_b32 v155, 6, v53
        v_and_b32 v155, 0x03030303, v155
        v_lshl_or_b32 v125, v155, 4, v154
        v_and_b32 v154, 0x0f0f0f0f, v30
        v_and_b32 v155, 0x03030303, v54
        v_lshl_or_b32 v102, v155, 4, v154
        v_and_b32 v154, 0x0f0f0f0f, v38
        v_lshrrev_b32 v155, 2, v54
        v_and_b32 v155, 0x03030303, v155
        v_lshl_or_b32 v110, v155, 4, v154
        v_lshrrev_b32 v154, 4, v30
        v_and_b32 v154, 0x0f0f0f0f, v154
        v_lshrrev_b32 v155, 4, v54
        v_and_b32 v155, 0x03030303, v155
        v_lshl_or_b32 v118, v155, 4, v154
        v_lshrrev_b32 v154, 4, v38
        v_and_b32 v154, 0x0f0f0f0f, v154
        v_lshrrev_b32 v155, 6, v54
        v_and_b32 v155, 0x03030303, v155
        v_lshl_or_b32 v126, v155, 4, v154
        v_and_b32 v154, 0x0f0f0f0f, v31
        v_and_b32 v155, 0x03030303, v55
        v_lshl_or_b32 v103, v155, 4, v154
        v_and_b32 v154, 0x0f0f0f0f, v39
        v_lshrrev_b32 v155, 2, v55
        v_and_b32 v155, 0x03030303, v155
        v_lshl_or_b32 v111, v155, 4, v154
        v_lshrrev_b32 v154, 4, v31
        v_and_b32 v154, 0x0f0f0f0f, v154
        v_lshrrev_b32 v155, 4, v55
        v_and_b32 v155, 0x03030303, v155
        v_lshl_or_b32 v119, v155, 4, v154
        v_lshrrev_b32 v154, 4, v39
        v_and_b32 v154, 0x0f0f0f0f, v154
        v_lshrrev_b32 v155, 6, v55
        v_and_b32 v155, 0x03030303, v155
        v_lshl_or_b32 v127, v155, 4, v154
        // token 0 of the tile
        s_mul_i32 s29, s24, s15
        s_lshl_b32 s30, s23, 8
        s_add_u32 s29, s29, s30
        s_load_dwordx16 s[36:51], s[8:9], s29 offset:0
        s_load_dwordx16 s[52:67], s[8:9], s29 offset:64
        s_lshr_b32 s30, s29, 6
        s_load_dword s68, s[10:11], s30
        s_lshr_b32 s30, s29, 2
        s_load_dwordx8 s[72:79], s[12:13], s30 offset:0
        s_wait_kmcnt 0x0
        v_dot4_i32_iu8 v153, v64, s36, 0 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v65, s37, v153 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v66, s38, v153 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v67, s39, v153 neg_lo:[0,1,0]
        s_lshl_b32 s31, s72, 5
        v_subrev_nc_u32 v153, s31, v153
        v_mul_i32_i24 v152, v128, v153
        v_dot4_i32_iu8 v153, v68, s40, 0 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v69, s41, v153 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v70, s42, v153 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v71, s43, v153 neg_lo:[0,1,0]
        s_lshl_b32 s31, s73, 5
        v_subrev_nc_u32 v153, s31, v153
        v_mad_i32_i24 v152, v129, v153, v152
        v_dot4_i32_iu8 v153, v72, s44, 0 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v73, s45, v153 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v74, s46, v153 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v75, s47, v153 neg_lo:[0,1,0]
        s_lshl_b32 s31, s74, 5
        v_subrev_nc_u32 v153, s31, v153
        v_mad_i32_i24 v152, v130, v153, v152
        v_dot4_i32_iu8 v153, v76, s48, 0 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v77, s49, v153 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v78, s50, v153 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v79, s51, v153 neg_lo:[0,1,0]
        s_lshl_b32 s31, s75, 5
        v_subrev_nc_u32 v153, s31, v153
        v_mad_i32_i24 v152, v131, v153, v152
        v_dot4_i32_iu8 v153, v80, s52, 0 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v81, s53, v153 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v82, s54, v153 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v83, s55, v153 neg_lo:[0,1,0]
        s_lshl_b32 s31, s76, 5
        v_subrev_nc_u32 v153, s31, v153
        v_mad_i32_i24 v152, v132, v153, v152
        v_dot4_i32_iu8 v153, v84, s56, 0 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v85, s57, v153 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v86, s58, v153 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v87, s59, v153 neg_lo:[0,1,0]
        s_lshl_b32 s31, s77, 5
        v_subrev_nc_u32 v153, s31, v153
        v_mad_i32_i24 v152, v133, v153, v152
        v_dot4_i32_iu8 v153, v88, s60, 0 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v89, s61, v153 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v90, s62, v153 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v91, s63, v153 neg_lo:[0,1,0]
        s_lshl_b32 s31, s78, 5
        v_subrev_nc_u32 v153, s31, v153
        v_mad_i32_i24 v152, v134, v153, v152
        v_dot4_i32_iu8 v153, v92, s64, 0 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v93, s65, v153 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v94, s66, v153 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v95, s67, v153 neg_lo:[0,1,0]
        s_lshl_b32 s31, s79, 5
        v_subrev_nc_u32 v153, s31, v153
        v_mad_i32_i24 v152, v135, v153, v152
        s_mul_i32 s29, s24, s15
        s_lshl_b32 s30, s23, 8
        s_add_u32 s29, s29, s30
        s_load_dwordx16 s[36:51], s[8:9], s29 offset:128
        s_load_dwordx16 s[52:67], s[8:9], s29 offset:192
        s_lshr_b32 s30, s29, 2
        s_load_dwordx8 s[72:79], s[12:13], s30 offset:32
        s_wait_kmcnt 0x0
        v_dot4_i32_iu8 v153, v96, s36, 0 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v97, s37, v153 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v98, s38, v153 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v99, s39, v153 neg_lo:[0,1,0]
        s_lshl_b32 s31, s72, 5
        v_subrev_nc_u32 v153, s31, v153
        v_mad_i32_i24 v152, v136, v153, v152
        v_dot4_i32_iu8 v153, v100, s40, 0 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v101, s41, v153 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v102, s42, v153 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v103, s43, v153 neg_lo:[0,1,0]
        s_lshl_b32 s31, s73, 5
        v_subrev_nc_u32 v153, s31, v153
        v_mad_i32_i24 v152, v137, v153, v152
        v_dot4_i32_iu8 v153, v104, s44, 0 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v105, s45, v153 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v106, s46, v153 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v107, s47, v153 neg_lo:[0,1,0]
        s_lshl_b32 s31, s74, 5
        v_subrev_nc_u32 v153, s31, v153
        v_mad_i32_i24 v152, v138, v153, v152
        v_dot4_i32_iu8 v153, v108, s48, 0 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v109, s49, v153 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v110, s50, v153 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v111, s51, v153 neg_lo:[0,1,0]
        s_lshl_b32 s31, s75, 5
        v_subrev_nc_u32 v153, s31, v153
        v_mad_i32_i24 v152, v139, v153, v152
        v_dot4_i32_iu8 v153, v112, s52, 0 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v113, s53, v153 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v114, s54, v153 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v115, s55, v153 neg_lo:[0,1,0]
        s_lshl_b32 s31, s76, 5
        v_subrev_nc_u32 v153, s31, v153
        v_mad_i32_i24 v152, v140, v153, v152
        v_dot4_i32_iu8 v153, v116, s56, 0 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v117, s57, v153 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v118, s58, v153 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v119, s59, v153 neg_lo:[0,1,0]
        s_lshl_b32 s31, s77, 5
        v_subrev_nc_u32 v153, s31, v153
        v_mad_i32_i24 v152, v141, v153, v152
        v_dot4_i32_iu8 v153, v120, s60, 0 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v121, s61, v153 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v122, s62, v153 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v123, s63, v153 neg_lo:[0,1,0]
        s_lshl_b32 s31, s78, 5
        v_subrev_nc_u32 v153, s31, v153
        v_mad_i32_i24 v152, v142, v153, v152
        v_dot4_i32_iu8 v153, v124, s64, 0 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v125, s65, v153 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v126, s66, v153 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v127, s67, v153 neg_lo:[0,1,0]
        s_lshl_b32 s31, s79, 5
        v_subrev_nc_u32 v153, s31, v153
        v_mad_i32_i24 v152, v143, v153, v152
        v_cvt_f32_i32 v152, v152
        v_mul_f32 v152, v144, v152
        v_mul_f32 v152, s68, v152
        v_add_f32 v148, v148, v152
        // token 1 of the tile
        s_mul_i32 s29, s25, s15
        s_lshl_b32 s30, s23, 8
        s_add_u32 s29, s29, s30
        s_load_dwordx16 s[36:51], s[8:9], s29 offset:0
        s_load_dwordx16 s[52:67], s[8:9], s29 offset:64
        s_lshr_b32 s30, s29, 6
        s_load_dword s68, s[10:11], s30
        s_lshr_b32 s30, s29, 2
        s_load_dwordx8 s[72:79], s[12:13], s30 offset:0
        s_wait_kmcnt 0x0
        v_dot4_i32_iu8 v153, v64, s36, 0 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v65, s37, v153 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v66, s38, v153 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v67, s39, v153 neg_lo:[0,1,0]
        s_lshl_b32 s31, s72, 5
        v_subrev_nc_u32 v153, s31, v153
        v_mul_i32_i24 v152, v128, v153
        v_dot4_i32_iu8 v153, v68, s40, 0 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v69, s41, v153 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v70, s42, v153 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v71, s43, v153 neg_lo:[0,1,0]
        s_lshl_b32 s31, s73, 5
        v_subrev_nc_u32 v153, s31, v153
        v_mad_i32_i24 v152, v129, v153, v152
        v_dot4_i32_iu8 v153, v72, s44, 0 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v73, s45, v153 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v74, s46, v153 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v75, s47, v153 neg_lo:[0,1,0]
        s_lshl_b32 s31, s74, 5
        v_subrev_nc_u32 v153, s31, v153
        v_mad_i32_i24 v152, v130, v153, v152
        v_dot4_i32_iu8 v153, v76, s48, 0 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v77, s49, v153 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v78, s50, v153 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v79, s51, v153 neg_lo:[0,1,0]
        s_lshl_b32 s31, s75, 5
        v_subrev_nc_u32 v153, s31, v153
        v_mad_i32_i24 v152, v131, v153, v152
        v_dot4_i32_iu8 v153, v80, s52, 0 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v81, s53, v153 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v82, s54, v153 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v83, s55, v153 neg_lo:[0,1,0]
        s_lshl_b32 s31, s76, 5
        v_subrev_nc_u32 v153, s31, v153
        v_mad_i32_i24 v152, v132, v153, v152
        v_dot4_i32_iu8 v153, v84, s56, 0 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v85, s57, v153 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v86, s58, v153 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v87, s59, v153 neg_lo:[0,1,0]
        s_lshl_b32 s31, s77, 5
        v_subrev_nc_u32 v153, s31, v153
        v_mad_i32_i24 v152, v133, v153, v152
        v_dot4_i32_iu8 v153, v88, s60, 0 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v89, s61, v153 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v90, s62, v153 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v91, s63, v153 neg_lo:[0,1,0]
        s_lshl_b32 s31, s78, 5
        v_subrev_nc_u32 v153, s31, v153
        v_mad_i32_i24 v152, v134, v153, v152
        v_dot4_i32_iu8 v153, v92, s64, 0 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v93, s65, v153 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v94, s66, v153 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v95, s67, v153 neg_lo:[0,1,0]
        s_lshl_b32 s31, s79, 5
        v_subrev_nc_u32 v153, s31, v153
        v_mad_i32_i24 v152, v135, v153, v152
        s_mul_i32 s29, s25, s15
        s_lshl_b32 s30, s23, 8
        s_add_u32 s29, s29, s30
        s_load_dwordx16 s[36:51], s[8:9], s29 offset:128
        s_load_dwordx16 s[52:67], s[8:9], s29 offset:192
        s_lshr_b32 s30, s29, 2
        s_load_dwordx8 s[72:79], s[12:13], s30 offset:32
        s_wait_kmcnt 0x0
        v_dot4_i32_iu8 v153, v96, s36, 0 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v97, s37, v153 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v98, s38, v153 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v99, s39, v153 neg_lo:[0,1,0]
        s_lshl_b32 s31, s72, 5
        v_subrev_nc_u32 v153, s31, v153
        v_mad_i32_i24 v152, v136, v153, v152
        v_dot4_i32_iu8 v153, v100, s40, 0 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v101, s41, v153 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v102, s42, v153 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v103, s43, v153 neg_lo:[0,1,0]
        s_lshl_b32 s31, s73, 5
        v_subrev_nc_u32 v153, s31, v153
        v_mad_i32_i24 v152, v137, v153, v152
        v_dot4_i32_iu8 v153, v104, s44, 0 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v105, s45, v153 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v106, s46, v153 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v107, s47, v153 neg_lo:[0,1,0]
        s_lshl_b32 s31, s74, 5
        v_subrev_nc_u32 v153, s31, v153
        v_mad_i32_i24 v152, v138, v153, v152
        v_dot4_i32_iu8 v153, v108, s48, 0 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v109, s49, v153 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v110, s50, v153 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v111, s51, v153 neg_lo:[0,1,0]
        s_lshl_b32 s31, s75, 5
        v_subrev_nc_u32 v153, s31, v153
        v_mad_i32_i24 v152, v139, v153, v152
        v_dot4_i32_iu8 v153, v112, s52, 0 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v113, s53, v153 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v114, s54, v153 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v115, s55, v153 neg_lo:[0,1,0]
        s_lshl_b32 s31, s76, 5
        v_subrev_nc_u32 v153, s31, v153
        v_mad_i32_i24 v152, v140, v153, v152
        v_dot4_i32_iu8 v153, v116, s56, 0 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v117, s57, v153 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v118, s58, v153 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v119, s59, v153 neg_lo:[0,1,0]
        s_lshl_b32 s31, s77, 5
        v_subrev_nc_u32 v153, s31, v153
        v_mad_i32_i24 v152, v141, v153, v152
        v_dot4_i32_iu8 v153, v120, s60, 0 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v121, s61, v153 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v122, s62, v153 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v123, s63, v153 neg_lo:[0,1,0]
        s_lshl_b32 s31, s78, 5
        v_subrev_nc_u32 v153, s31, v153
        v_mad_i32_i24 v152, v142, v153, v152
        v_dot4_i32_iu8 v153, v124, s64, 0 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v125, s65, v153 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v126, s66, v153 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v127, s67, v153 neg_lo:[0,1,0]
        s_lshl_b32 s31, s79, 5
        v_subrev_nc_u32 v153, s31, v153
        v_mad_i32_i24 v152, v143, v153, v152
        v_cvt_f32_i32 v152, v152
        v_mul_f32 v152, v144, v152
        v_mul_f32 v152, s68, v152
        v_add_f32 v149, v149, v152
        // token 2 of the tile
        s_mul_i32 s29, s26, s15
        s_lshl_b32 s30, s23, 8
        s_add_u32 s29, s29, s30
        s_load_dwordx16 s[36:51], s[8:9], s29 offset:0
        s_load_dwordx16 s[52:67], s[8:9], s29 offset:64
        s_lshr_b32 s30, s29, 6
        s_load_dword s68, s[10:11], s30
        s_lshr_b32 s30, s29, 2
        s_load_dwordx8 s[72:79], s[12:13], s30 offset:0
        s_wait_kmcnt 0x0
        v_dot4_i32_iu8 v153, v64, s36, 0 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v65, s37, v153 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v66, s38, v153 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v67, s39, v153 neg_lo:[0,1,0]
        s_lshl_b32 s31, s72, 5
        v_subrev_nc_u32 v153, s31, v153
        v_mul_i32_i24 v152, v128, v153
        v_dot4_i32_iu8 v153, v68, s40, 0 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v69, s41, v153 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v70, s42, v153 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v71, s43, v153 neg_lo:[0,1,0]
        s_lshl_b32 s31, s73, 5
        v_subrev_nc_u32 v153, s31, v153
        v_mad_i32_i24 v152, v129, v153, v152
        v_dot4_i32_iu8 v153, v72, s44, 0 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v73, s45, v153 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v74, s46, v153 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v75, s47, v153 neg_lo:[0,1,0]
        s_lshl_b32 s31, s74, 5
        v_subrev_nc_u32 v153, s31, v153
        v_mad_i32_i24 v152, v130, v153, v152
        v_dot4_i32_iu8 v153, v76, s48, 0 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v77, s49, v153 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v78, s50, v153 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v79, s51, v153 neg_lo:[0,1,0]
        s_lshl_b32 s31, s75, 5
        v_subrev_nc_u32 v153, s31, v153
        v_mad_i32_i24 v152, v131, v153, v152
        v_dot4_i32_iu8 v153, v80, s52, 0 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v81, s53, v153 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v82, s54, v153 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v83, s55, v153 neg_lo:[0,1,0]
        s_lshl_b32 s31, s76, 5
        v_subrev_nc_u32 v153, s31, v153
        v_mad_i32_i24 v152, v132, v153, v152
        v_dot4_i32_iu8 v153, v84, s56, 0 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v85, s57, v153 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v86, s58, v153 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v87, s59, v153 neg_lo:[0,1,0]
        s_lshl_b32 s31, s77, 5
        v_subrev_nc_u32 v153, s31, v153
        v_mad_i32_i24 v152, v133, v153, v152
        v_dot4_i32_iu8 v153, v88, s60, 0 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v89, s61, v153 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v90, s62, v153 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v91, s63, v153 neg_lo:[0,1,0]
        s_lshl_b32 s31, s78, 5
        v_subrev_nc_u32 v153, s31, v153
        v_mad_i32_i24 v152, v134, v153, v152
        v_dot4_i32_iu8 v153, v92, s64, 0 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v93, s65, v153 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v94, s66, v153 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v95, s67, v153 neg_lo:[0,1,0]
        s_lshl_b32 s31, s79, 5
        v_subrev_nc_u32 v153, s31, v153
        v_mad_i32_i24 v152, v135, v153, v152
        s_mul_i32 s29, s26, s15
        s_lshl_b32 s30, s23, 8
        s_add_u32 s29, s29, s30
        s_load_dwordx16 s[36:51], s[8:9], s29 offset:128
        s_load_dwordx16 s[52:67], s[8:9], s29 offset:192
        s_lshr_b32 s30, s29, 2
        s_load_dwordx8 s[72:79], s[12:13], s30 offset:32
        s_wait_kmcnt 0x0
        v_dot4_i32_iu8 v153, v96, s36, 0 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v97, s37, v153 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v98, s38, v153 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v99, s39, v153 neg_lo:[0,1,0]
        s_lshl_b32 s31, s72, 5
        v_subrev_nc_u32 v153, s31, v153
        v_mad_i32_i24 v152, v136, v153, v152
        v_dot4_i32_iu8 v153, v100, s40, 0 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v101, s41, v153 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v102, s42, v153 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v103, s43, v153 neg_lo:[0,1,0]
        s_lshl_b32 s31, s73, 5
        v_subrev_nc_u32 v153, s31, v153
        v_mad_i32_i24 v152, v137, v153, v152
        v_dot4_i32_iu8 v153, v104, s44, 0 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v105, s45, v153 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v106, s46, v153 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v107, s47, v153 neg_lo:[0,1,0]
        s_lshl_b32 s31, s74, 5
        v_subrev_nc_u32 v153, s31, v153
        v_mad_i32_i24 v152, v138, v153, v152
        v_dot4_i32_iu8 v153, v108, s48, 0 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v109, s49, v153 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v110, s50, v153 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v111, s51, v153 neg_lo:[0,1,0]
        s_lshl_b32 s31, s75, 5
        v_subrev_nc_u32 v153, s31, v153
        v_mad_i32_i24 v152, v139, v153, v152
        v_dot4_i32_iu8 v153, v112, s52, 0 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v113, s53, v153 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v114, s54, v153 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v115, s55, v153 neg_lo:[0,1,0]
        s_lshl_b32 s31, s76, 5
        v_subrev_nc_u32 v153, s31, v153
        v_mad_i32_i24 v152, v140, v153, v152
        v_dot4_i32_iu8 v153, v116, s56, 0 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v117, s57, v153 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v118, s58, v153 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v119, s59, v153 neg_lo:[0,1,0]
        s_lshl_b32 s31, s77, 5
        v_subrev_nc_u32 v153, s31, v153
        v_mad_i32_i24 v152, v141, v153, v152
        v_dot4_i32_iu8 v153, v120, s60, 0 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v121, s61, v153 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v122, s62, v153 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v123, s63, v153 neg_lo:[0,1,0]
        s_lshl_b32 s31, s78, 5
        v_subrev_nc_u32 v153, s31, v153
        v_mad_i32_i24 v152, v142, v153, v152
        v_dot4_i32_iu8 v153, v124, s64, 0 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v125, s65, v153 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v126, s66, v153 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v127, s67, v153 neg_lo:[0,1,0]
        s_lshl_b32 s31, s79, 5
        v_subrev_nc_u32 v153, s31, v153
        v_mad_i32_i24 v152, v143, v153, v152
        v_cvt_f32_i32 v152, v152
        v_mul_f32 v152, v144, v152
        v_mul_f32 v152, s68, v152
        v_add_f32 v150, v150, v152
        // token 3 of the tile
        s_mul_i32 s29, s27, s15
        s_lshl_b32 s30, s23, 8
        s_add_u32 s29, s29, s30
        s_load_dwordx16 s[36:51], s[8:9], s29 offset:0
        s_load_dwordx16 s[52:67], s[8:9], s29 offset:64
        s_lshr_b32 s30, s29, 6
        s_load_dword s68, s[10:11], s30
        s_lshr_b32 s30, s29, 2
        s_load_dwordx8 s[72:79], s[12:13], s30 offset:0
        s_wait_kmcnt 0x0
        v_dot4_i32_iu8 v153, v64, s36, 0 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v65, s37, v153 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v66, s38, v153 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v67, s39, v153 neg_lo:[0,1,0]
        s_lshl_b32 s31, s72, 5
        v_subrev_nc_u32 v153, s31, v153
        v_mul_i32_i24 v152, v128, v153
        v_dot4_i32_iu8 v153, v68, s40, 0 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v69, s41, v153 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v70, s42, v153 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v71, s43, v153 neg_lo:[0,1,0]
        s_lshl_b32 s31, s73, 5
        v_subrev_nc_u32 v153, s31, v153
        v_mad_i32_i24 v152, v129, v153, v152
        v_dot4_i32_iu8 v153, v72, s44, 0 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v73, s45, v153 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v74, s46, v153 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v75, s47, v153 neg_lo:[0,1,0]
        s_lshl_b32 s31, s74, 5
        v_subrev_nc_u32 v153, s31, v153
        v_mad_i32_i24 v152, v130, v153, v152
        v_dot4_i32_iu8 v153, v76, s48, 0 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v77, s49, v153 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v78, s50, v153 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v79, s51, v153 neg_lo:[0,1,0]
        s_lshl_b32 s31, s75, 5
        v_subrev_nc_u32 v153, s31, v153
        v_mad_i32_i24 v152, v131, v153, v152
        v_dot4_i32_iu8 v153, v80, s52, 0 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v81, s53, v153 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v82, s54, v153 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v83, s55, v153 neg_lo:[0,1,0]
        s_lshl_b32 s31, s76, 5
        v_subrev_nc_u32 v153, s31, v153
        v_mad_i32_i24 v152, v132, v153, v152
        v_dot4_i32_iu8 v153, v84, s56, 0 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v85, s57, v153 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v86, s58, v153 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v87, s59, v153 neg_lo:[0,1,0]
        s_lshl_b32 s31, s77, 5
        v_subrev_nc_u32 v153, s31, v153
        v_mad_i32_i24 v152, v133, v153, v152
        v_dot4_i32_iu8 v153, v88, s60, 0 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v89, s61, v153 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v90, s62, v153 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v91, s63, v153 neg_lo:[0,1,0]
        s_lshl_b32 s31, s78, 5
        v_subrev_nc_u32 v153, s31, v153
        v_mad_i32_i24 v152, v134, v153, v152
        v_dot4_i32_iu8 v153, v92, s64, 0 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v93, s65, v153 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v94, s66, v153 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v95, s67, v153 neg_lo:[0,1,0]
        s_lshl_b32 s31, s79, 5
        v_subrev_nc_u32 v153, s31, v153
        v_mad_i32_i24 v152, v135, v153, v152
        s_mul_i32 s29, s27, s15
        s_lshl_b32 s30, s23, 8
        s_add_u32 s29, s29, s30
        s_load_dwordx16 s[36:51], s[8:9], s29 offset:128
        s_load_dwordx16 s[52:67], s[8:9], s29 offset:192
        s_lshr_b32 s30, s29, 2
        s_load_dwordx8 s[72:79], s[12:13], s30 offset:32
        s_wait_kmcnt 0x0
        v_dot4_i32_iu8 v153, v96, s36, 0 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v97, s37, v153 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v98, s38, v153 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v99, s39, v153 neg_lo:[0,1,0]
        s_lshl_b32 s31, s72, 5
        v_subrev_nc_u32 v153, s31, v153
        v_mad_i32_i24 v152, v136, v153, v152
        v_dot4_i32_iu8 v153, v100, s40, 0 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v101, s41, v153 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v102, s42, v153 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v103, s43, v153 neg_lo:[0,1,0]
        s_lshl_b32 s31, s73, 5
        v_subrev_nc_u32 v153, s31, v153
        v_mad_i32_i24 v152, v137, v153, v152
        v_dot4_i32_iu8 v153, v104, s44, 0 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v105, s45, v153 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v106, s46, v153 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v107, s47, v153 neg_lo:[0,1,0]
        s_lshl_b32 s31, s74, 5
        v_subrev_nc_u32 v153, s31, v153
        v_mad_i32_i24 v152, v138, v153, v152
        v_dot4_i32_iu8 v153, v108, s48, 0 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v109, s49, v153 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v110, s50, v153 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v111, s51, v153 neg_lo:[0,1,0]
        s_lshl_b32 s31, s75, 5
        v_subrev_nc_u32 v153, s31, v153
        v_mad_i32_i24 v152, v139, v153, v152
        v_dot4_i32_iu8 v153, v112, s52, 0 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v113, s53, v153 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v114, s54, v153 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v115, s55, v153 neg_lo:[0,1,0]
        s_lshl_b32 s31, s76, 5
        v_subrev_nc_u32 v153, s31, v153
        v_mad_i32_i24 v152, v140, v153, v152
        v_dot4_i32_iu8 v153, v116, s56, 0 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v117, s57, v153 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v118, s58, v153 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v119, s59, v153 neg_lo:[0,1,0]
        s_lshl_b32 s31, s77, 5
        v_subrev_nc_u32 v153, s31, v153
        v_mad_i32_i24 v152, v141, v153, v152
        v_dot4_i32_iu8 v153, v120, s60, 0 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v121, s61, v153 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v122, s62, v153 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v123, s63, v153 neg_lo:[0,1,0]
        s_lshl_b32 s31, s78, 5
        v_subrev_nc_u32 v153, s31, v153
        v_mad_i32_i24 v152, v142, v153, v152
        v_dot4_i32_iu8 v153, v124, s64, 0 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v125, s65, v153 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v126, s66, v153 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v153, v127, s67, v153 neg_lo:[0,1,0]
        s_lshl_b32 s31, s79, 5
        v_subrev_nc_u32 v153, s31, v153
        v_mad_i32_i24 v152, v143, v153, v152
        v_cvt_f32_i32 v152, v152
        v_mul_f32 v152, v144, v152
        v_mul_f32 v152, s68, v152
        v_add_f32 v151, v151, v152
        v_add_nc_u32 v2, 210, v2
        s_add_u32 s23, s23, 1
        s_cmp_lt_u32 s23, s22
        s_cbranch_scc1 .Lq6_step
        // each stored token's sum at token · ldo + row
        s_add_u32 s28, s20, 0
        s_cmp_ge_u32 s28, s16
        s_cbranch_scc1 .Lp_end
        s_mul_i32 s28, s28, s17
        v_add_nc_u32 v3, s28, v1
        v_lshlrev_b32 v3, 2, v3
        global_store_dword v3, v148, s[4:5]
        s_add_u32 s28, s20, 1
        s_cmp_ge_u32 s28, s16
        s_cbranch_scc1 .Lp_end
        s_mul_i32 s28, s28, s17
        v_add_nc_u32 v3, s28, v1
        v_lshlrev_b32 v3, 2, v3
        global_store_dword v3, v149, s[4:5]
        s_add_u32 s28, s20, 2
        s_cmp_ge_u32 s28, s16
        s_cbranch_scc1 .Lp_end
        s_mul_i32 s28, s28, s17
        v_add_nc_u32 v3, s28, v1
        v_lshlrev_b32 v3, 2, v3
        global_store_dword v3, v150, s[4:5]
        s_add_u32 s28, s20, 3
        s_cmp_ge_u32 s28, s16
        s_cbranch_scc1 .Lp_end
        s_mul_i32 s28, s28, s17
        v_add_nc_u32 v3, s28, v1
        v_lshlrev_b32 v3, 2, v3
        global_store_dword v3, v151, s[4:5]
.Lp_end:
        s_endpgm
