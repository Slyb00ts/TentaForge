// =============================================================================
// File: whisper_attention_gfx1201_v1.s
// Description: gfx1201 Whisper decoder attention of one row and one 64-wide head a workgroup of eight waves over a seat's half-precision keys and values (self cache or cross region): scores, softmax and the weighted values, the keys dealt over the waves, every sum in a fixed order.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj whisper_attention_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx4 s[12:15], s[0:1], 0x20
        s_load_dwordx4 s[16:19], s[0:1], 0x30
        s_wait_kmcnt 0x0
        // s16 heads, s17 d, s18 seat stride, s19 scale log2 e; s20 row, s21 head
        s_mov_b32 s28, ttmp9
        v_mov_b32 v4, s28
        v_cvt_f32_u32 v2, s16
        v_rcp_iflag_f32 v2, v2
        s_nop 1
        v_mul_f32 v2, 0x3f7ffffc, v2
        v_cvt_f32_u32 v3, v4
        v_mul_f32 v2, v3, v2
        v_trunc_f32 v2, v2
        v_cvt_u32_f32 v2, v2
        v_mul_lo_u32 v3, s16, v2
        v_sub_u32 v3, v4, v3
        v_cmp_ge_u32 vcc_lo, v3, s16
        v_mov_b32 v4, s16
        v_cndmask_b32 v4, 0, v4, vcc_lo
        v_sub_u32 v3, v3, v4
        v_mov_b32 v4, 1
        v_cndmask_b32 v4, 0, v4, vcc_lo
        v_add_u32 v2, v2, v4
        v_readfirstlane_b32 s20, v2
        v_readfirstlane_b32 s21, v3
        s_lshl_b32 s22, s20, 2
        s_load_dword s23, s[10:11], s22
        s_load_dword s24, s[12:13], s22
        // s25 the row's head in elements: row d + 64 head
        s_mul_i32 s25, s20, s17
        s_lshl_b32 s26, s21, 6
        s_add_u32 s25, s25, s26
        s_lshl_b32 s27, s25, 2
        s_add_u32 s4, s4, s27
        s_addc_u32 s5, s5, 0
        s_lshl_b32 s27, s25, 1
        s_add_u32 s14, s14, s27
        s_addc_u32 s15, s15, 0
        // the query, 64 values, into s[32:95]
        s_load_dwordx16 s[32:47], s[4:5], 0x0
        s_load_dwordx16 s[48:63], s[4:5], 0x40
        s_load_dwordx16 s[64:79], s[4:5], 0x80
        s_load_dwordx16 s[80:95], s[4:5], 0xc0
        s_wait_kmcnt 0x0
        // a row of no keys answers zeros; past the keys held, the keys held
        s_min_u32 s24, s24, 2048
        // s23 seat, s24 keys; the head's keys and values: seat stride seat + 64 head
        s_mul_i32 s27, s23, s18
        s_add_u32 s27, s27, s26
        s_lshl_b32 s27, s27, 1
        s_add_u32 s6, s6, s27
        s_addc_u32 s7, s7, 0
        s_add_u32 s8, s8, s27
        s_addc_u32 s9, s9, 0
        s_lshl_b32 s29, s17, 1
        // s30 the passes over the keys, a key a thread a pass; s31 the last key
        s_add_u32 s30, s24, 255
        s_lshr_b32 s30, s30, 8
        s_add_i32 s31, s24, -1
        s_mov_b32 s26, 0x76543210
        s_mov_b32 s27, 0xfedcba98
        v_lshlrev_b32 v1, 2, v0
        v_lshrrev_b32 v110, 5, v0
        v_and_b32 v111, 31, v0
        v_lshlrev_b32 v111, 2, v111
        v_mov_b32 v5, s19
        v_mov_b32 v4, 0xff800000
        // v109 this wave's fold region, v108 this wave's slot of the waves' values
        v_lshl_add_u32 v109, v110, 7, 8192
        v_add_u32 v109, v109, v111
        v_lshl_add_u32 v108, v110, 2, 9216
        s_cmp_eq_u32 s24, 0
        s_cbranch_scc1 .Lempty
        // the scores, times scale log2 e, into local memory
        v_mov_b32 v2, v0
        s_mov_b32 s100, s30
.Lscore:
        // the thread's key, clamped to the last, and its row offset
        v_min_u32 v3, s31, v2
        s_wait_alu 0xfffe
        v_mul_lo_u32 v3, v3, s29
        global_load_dwordx4 v[8:11], v3, s[6:7] offset:0
        global_load_dwordx4 v[12:15], v3, s[6:7] offset:16
        global_load_dwordx4 v[16:19], v3, s[6:7] offset:32
        global_load_dwordx4 v[20:23], v3, s[6:7] offset:48
        global_load_dwordx4 v[24:27], v3, s[6:7] offset:64
        global_load_dwordx4 v[28:31], v3, s[6:7] offset:80
        global_load_dwordx4 v[32:35], v3, s[6:7] offset:96
        global_load_dwordx4 v[36:39], v3, s[6:7] offset:112
        s_wait_loadcnt 0x0
        v_mov_b32 v104, 0
        v_fma_mix_f32 v104, v8, s32, v104 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v104, v8, s33, v104 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v104, v9, s34, v104 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v104, v9, s35, v104 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v104, v10, s36, v104 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v104, v10, s37, v104 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v104, v11, s38, v104 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v104, v11, s39, v104 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v104, v12, s40, v104 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v104, v12, s41, v104 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v104, v13, s42, v104 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v104, v13, s43, v104 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v104, v14, s44, v104 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v104, v14, s45, v104 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v104, v15, s46, v104 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v104, v15, s47, v104 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v104, v16, s48, v104 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v104, v16, s49, v104 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v104, v17, s50, v104 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v104, v17, s51, v104 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v104, v18, s52, v104 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v104, v18, s53, v104 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v104, v19, s54, v104 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v104, v19, s55, v104 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v104, v20, s56, v104 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v104, v20, s57, v104 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v104, v21, s58, v104 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v104, v21, s59, v104 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v104, v22, s60, v104 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v104, v22, s61, v104 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v104, v23, s62, v104 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v104, v23, s63, v104 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v104, v24, s64, v104 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v104, v24, s65, v104 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v104, v25, s66, v104 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v104, v25, s67, v104 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v104, v26, s68, v104 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v104, v26, s69, v104 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v104, v27, s70, v104 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v104, v27, s71, v104 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v104, v28, s72, v104 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v104, v28, s73, v104 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v104, v29, s74, v104 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v104, v29, s75, v104 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v104, v30, s76, v104 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v104, v30, s77, v104 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v104, v31, s78, v104 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v104, v31, s79, v104 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v104, v32, s80, v104 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v104, v32, s81, v104 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v104, v33, s82, v104 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v104, v33, s83, v104 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v104, v34, s84, v104 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v104, v34, s85, v104 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v104, v35, s86, v104 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v104, v35, s87, v104 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v104, v36, s88, v104 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v104, v36, s89, v104 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v104, v37, s90, v104 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v104, v37, s91, v104 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v104, v38, s92, v104 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v104, v38, s93, v104 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v104, v39, s94, v104 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v104, v39, s95, v104 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_mul_f32 v104, v104, v5
        v_cmp_gt_u32 vcc_lo, s24, v2
        s_wait_alu 0xfffd
        v_cndmask_b32 v104, 0xff800000, v104, vcc_lo
        v_max_num_f32 v4, v4, v104
        v_lshlrev_b32 v106, 2, v2
        s_and_saveexec_b32 s101, vcc_lo
        ds_store_b32 v106, v104
        s_mov_b32 exec_lo, s101
        v_add_u32 v2, 256, v2
        s_sub_u32 s100, s100, 1
        s_cmp_lg_u32 s100, 0
        s_cbranch_scc1 .Lscore
        s_wait_dscnt 0x0
        ds_store_b32 v109, v4
        v_xor_b32 v6, 64, v109
        s_wait_dscnt 0x0
        ds_load_b32 v7, v6
        s_wait_dscnt 0x0
        v_max_num_f32 v4, v4, v7
        ds_store_b32 v109, v4
        v_xor_b32 v6, 32, v109
        s_wait_dscnt 0x0
        ds_load_b32 v7, v6
        s_wait_dscnt 0x0
        v_max_num_f32 v4, v4, v7
        ds_store_b32 v109, v4
        v_xor_b32 v6, 16, v109
        s_wait_dscnt 0x0
        ds_load_b32 v7, v6
        s_wait_dscnt 0x0
        v_max_num_f32 v4, v4, v7
        ds_store_b32 v109, v4
        v_xor_b32 v6, 8, v109
        s_wait_dscnt 0x0
        ds_load_b32 v7, v6
        s_wait_dscnt 0x0
        v_max_num_f32 v4, v4, v7
        ds_store_b32 v109, v4
        v_xor_b32 v6, 4, v109
        s_wait_dscnt 0x0
        ds_load_b32 v7, v6
        s_wait_dscnt 0x0
        v_max_num_f32 v4, v4, v7
        ds_store_b32 v108, v4 offset:0
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        v_mov_b32 v6, 0
        ds_load_b32 v4, v6 offset:9216
        ds_load_b32 v7, v6 offset:9220
        s_wait_dscnt 0x0
        v_max_num_f32 v4, v4, v7
        ds_load_b32 v7, v6 offset:9224
        s_wait_dscnt 0x0
        v_max_num_f32 v4, v4, v7
        ds_load_b32 v7, v6 offset:9228
        s_wait_dscnt 0x0
        v_max_num_f32 v4, v4, v7
        ds_load_b32 v7, v6 offset:9232
        s_wait_dscnt 0x0
        v_max_num_f32 v4, v4, v7
        ds_load_b32 v7, v6 offset:9236
        s_wait_dscnt 0x0
        v_max_num_f32 v4, v4, v7
        ds_load_b32 v7, v6 offset:9240
        s_wait_dscnt 0x0
        v_max_num_f32 v4, v4, v7
        ds_load_b32 v7, v6 offset:9244
        s_wait_dscnt 0x0
        v_max_num_f32 v4, v4, v7
        s_wait_dscnt 0x0
        // the exponentials, back into local memory, and their sum
        v_mov_b32 v107, v4
        v_mov_b32 v4, 0
        v_mov_b32 v2, v0
        s_mov_b32 s100, s30
.Lexponent:
        v_cmp_gt_u32 vcc_lo, s24, v2
        s_and_saveexec_b32 s101, vcc_lo
        v_lshlrev_b32 v106, 2, v2
        ds_load_b32 v105, v106
        s_wait_dscnt 0x0
        v_sub_f32 v105, v105, v107
        v_exp_f32 v105, v105
        v_add_f32 v4, v4, v105
        ds_store_b32 v106, v105
        s_mov_b32 exec_lo, s101
        v_add_u32 v2, 256, v2
        s_sub_u32 s100, s100, 1
        s_cmp_lg_u32 s100, 0
        s_cbranch_scc1 .Lexponent
        s_wait_dscnt 0x0
        ds_store_b32 v109, v4
        v_xor_b32 v6, 64, v109
        s_wait_dscnt 0x0
        ds_load_b32 v7, v6
        s_wait_dscnt 0x0
        v_add_f32 v4, v4, v7
        ds_store_b32 v109, v4
        v_xor_b32 v6, 32, v109
        s_wait_dscnt 0x0
        ds_load_b32 v7, v6
        s_wait_dscnt 0x0
        v_add_f32 v4, v4, v7
        ds_store_b32 v109, v4
        v_xor_b32 v6, 16, v109
        s_wait_dscnt 0x0
        ds_load_b32 v7, v6
        s_wait_dscnt 0x0
        v_add_f32 v4, v4, v7
        ds_store_b32 v109, v4
        v_xor_b32 v6, 8, v109
        s_wait_dscnt 0x0
        ds_load_b32 v7, v6
        s_wait_dscnt 0x0
        v_add_f32 v4, v4, v7
        ds_store_b32 v109, v4
        v_xor_b32 v6, 4, v109
        s_wait_dscnt 0x0
        ds_load_b32 v7, v6
        s_wait_dscnt 0x0
        v_add_f32 v4, v4, v7
        ds_store_b32 v108, v4 offset:32
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        v_mov_b32 v6, 0
        ds_load_b32 v4, v6 offset:9248
        ds_load_b32 v7, v6 offset:9252
        s_wait_dscnt 0x0
        v_add_f32 v4, v4, v7
        ds_load_b32 v7, v6 offset:9256
        s_wait_dscnt 0x0
        v_add_f32 v4, v4, v7
        ds_load_b32 v7, v6 offset:9260
        s_wait_dscnt 0x0
        v_add_f32 v4, v4, v7
        ds_load_b32 v7, v6 offset:9264
        s_wait_dscnt 0x0
        v_add_f32 v4, v4, v7
        ds_load_b32 v7, v6 offset:9268
        s_wait_dscnt 0x0
        v_add_f32 v4, v4, v7
        ds_load_b32 v7, v6 offset:9272
        s_wait_dscnt 0x0
        v_add_f32 v4, v4, v7
        ds_load_b32 v7, v6 offset:9276
        s_wait_dscnt 0x0
        v_add_f32 v4, v4, v7
        s_wait_dscnt 0x0
        v_rcp_f32 v4, v4
        // each thread's sum over its own keys of p times the value, in ascending key order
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
        v_mov_b32 v2, v0
        s_mov_b32 s100, s30
.Lweigh:
        // the thread's key, clamped to the last, and its row offset
        v_min_u32 v3, s31, v2
        v_mul_lo_u32 v3, v3, s29
        global_load_dwordx4 v[8:11], v3, s[8:9] offset:0
        global_load_dwordx4 v[12:15], v3, s[8:9] offset:16
        global_load_dwordx4 v[16:19], v3, s[8:9] offset:32
        global_load_dwordx4 v[20:23], v3, s[8:9] offset:48
        global_load_dwordx4 v[24:27], v3, s[8:9] offset:64
        global_load_dwordx4 v[28:31], v3, s[8:9] offset:80
        global_load_dwordx4 v[32:35], v3, s[8:9] offset:96
        global_load_dwordx4 v[36:39], v3, s[8:9] offset:112
        s_wait_loadcnt 0x0
        v_cmp_gt_u32 vcc_lo, s24, v2
        v_lshlrev_b32 v106, 2, v2
        v_mov_b32 v105, 0
        s_and_saveexec_b32 s101, vcc_lo
        ds_load_b32 v105, v106
        s_mov_b32 exec_lo, s101
        s_wait_dscnt 0x0
        v_fma_mix_f32 v40, v8, v105, v40 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v41, v8, v105, v41 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v42, v9, v105, v42 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v43, v9, v105, v43 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v44, v10, v105, v44 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v45, v10, v105, v45 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v46, v11, v105, v46 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v47, v11, v105, v47 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v48, v12, v105, v48 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v49, v12, v105, v49 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v50, v13, v105, v50 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v51, v13, v105, v51 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v52, v14, v105, v52 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v53, v14, v105, v53 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v54, v15, v105, v54 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v55, v15, v105, v55 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v56, v16, v105, v56 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v57, v16, v105, v57 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v58, v17, v105, v58 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v59, v17, v105, v59 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v60, v18, v105, v60 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v61, v18, v105, v61 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v62, v19, v105, v62 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v63, v19, v105, v63 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v64, v20, v105, v64 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v65, v20, v105, v65 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v66, v21, v105, v66 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v67, v21, v105, v67 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v68, v22, v105, v68 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v69, v22, v105, v69 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v70, v23, v105, v70 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v71, v23, v105, v71 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v72, v24, v105, v72 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v73, v24, v105, v73 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v74, v25, v105, v74 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v75, v25, v105, v75 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v76, v26, v105, v76 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v77, v26, v105, v77 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v78, v27, v105, v78 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v79, v27, v105, v79 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v80, v28, v105, v80 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v81, v28, v105, v81 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v82, v29, v105, v82 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v83, v29, v105, v83 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v84, v30, v105, v84 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v85, v30, v105, v85 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v86, v31, v105, v86 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v87, v31, v105, v87 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v88, v32, v105, v88 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v89, v32, v105, v89 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v90, v33, v105, v90 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v91, v33, v105, v91 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v92, v34, v105, v92 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v93, v34, v105, v93 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v94, v35, v105, v94 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v95, v35, v105, v95 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v96, v36, v105, v96 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v97, v36, v105, v97 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v98, v37, v105, v98 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v99, v37, v105, v99 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v100, v38, v105, v100 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v101, v38, v105, v101 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v102, v39, v105, v102 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v103, v39, v105, v103 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_add_u32 v2, 256, v2
        s_sub_u32 s100, s100, 1
        s_cmp_lg_u32 s100, 0
        s_cbranch_scc1 .Lweigh
        // the wave's lanes folded in registers; lane zero writes its wave's row
        v_add_f32_dpp v40, v40, v40 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v40, v40, v40 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v40, v40, v40 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v40, v40, v40 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v6, v40, s26, s27
        v_add_f32 v40, v40, v6
        v_add_f32_dpp v41, v41, v41 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v41, v41, v41 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v41, v41, v41 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v41, v41, v41 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v6, v41, s26, s27
        v_add_f32 v41, v41, v6
        v_add_f32_dpp v42, v42, v42 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v42, v42, v42 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v42, v42, v42 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v42, v42, v42 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v6, v42, s26, s27
        v_add_f32 v42, v42, v6
        v_add_f32_dpp v43, v43, v43 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v43, v43, v43 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v43, v43, v43 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v43, v43, v43 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v6, v43, s26, s27
        v_add_f32 v43, v43, v6
        v_add_f32_dpp v44, v44, v44 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v44, v44, v44 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v44, v44, v44 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v44, v44, v44 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v6, v44, s26, s27
        v_add_f32 v44, v44, v6
        v_add_f32_dpp v45, v45, v45 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v45, v45, v45 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v45, v45, v45 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v45, v45, v45 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v6, v45, s26, s27
        v_add_f32 v45, v45, v6
        v_add_f32_dpp v46, v46, v46 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v46, v46, v46 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v46, v46, v46 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v46, v46, v46 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v6, v46, s26, s27
        v_add_f32 v46, v46, v6
        v_add_f32_dpp v47, v47, v47 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v47, v47, v47 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v47, v47, v47 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v47, v47, v47 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v6, v47, s26, s27
        v_add_f32 v47, v47, v6
        v_add_f32_dpp v48, v48, v48 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v48, v48, v48 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v48, v48, v48 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v48, v48, v48 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v6, v48, s26, s27
        v_add_f32 v48, v48, v6
        v_add_f32_dpp v49, v49, v49 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v49, v49, v49 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v49, v49, v49 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v49, v49, v49 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v6, v49, s26, s27
        v_add_f32 v49, v49, v6
        v_add_f32_dpp v50, v50, v50 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v50, v50, v50 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v50, v50, v50 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v50, v50, v50 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v6, v50, s26, s27
        v_add_f32 v50, v50, v6
        v_add_f32_dpp v51, v51, v51 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v51, v51, v51 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v51, v51, v51 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v51, v51, v51 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v6, v51, s26, s27
        v_add_f32 v51, v51, v6
        v_add_f32_dpp v52, v52, v52 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v52, v52, v52 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v52, v52, v52 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v52, v52, v52 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v6, v52, s26, s27
        v_add_f32 v52, v52, v6
        v_add_f32_dpp v53, v53, v53 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v53, v53, v53 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v53, v53, v53 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v53, v53, v53 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v6, v53, s26, s27
        v_add_f32 v53, v53, v6
        v_add_f32_dpp v54, v54, v54 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v54, v54, v54 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v54, v54, v54 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v54, v54, v54 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v6, v54, s26, s27
        v_add_f32 v54, v54, v6
        v_add_f32_dpp v55, v55, v55 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v55, v55, v55 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v55, v55, v55 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v55, v55, v55 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v6, v55, s26, s27
        v_add_f32 v55, v55, v6
        v_add_f32_dpp v56, v56, v56 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v56, v56, v56 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v56, v56, v56 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v56, v56, v56 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v6, v56, s26, s27
        v_add_f32 v56, v56, v6
        v_add_f32_dpp v57, v57, v57 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v57, v57, v57 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v57, v57, v57 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v57, v57, v57 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v6, v57, s26, s27
        v_add_f32 v57, v57, v6
        v_add_f32_dpp v58, v58, v58 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v58, v58, v58 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v58, v58, v58 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v58, v58, v58 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v6, v58, s26, s27
        v_add_f32 v58, v58, v6
        v_add_f32_dpp v59, v59, v59 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v59, v59, v59 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v59, v59, v59 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v59, v59, v59 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v6, v59, s26, s27
        v_add_f32 v59, v59, v6
        v_add_f32_dpp v60, v60, v60 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v60, v60, v60 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v60, v60, v60 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v60, v60, v60 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v6, v60, s26, s27
        v_add_f32 v60, v60, v6
        v_add_f32_dpp v61, v61, v61 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v61, v61, v61 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v61, v61, v61 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v61, v61, v61 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v6, v61, s26, s27
        v_add_f32 v61, v61, v6
        v_add_f32_dpp v62, v62, v62 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v62, v62, v62 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v62, v62, v62 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v62, v62, v62 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v6, v62, s26, s27
        v_add_f32 v62, v62, v6
        v_add_f32_dpp v63, v63, v63 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v63, v63, v63 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v63, v63, v63 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v63, v63, v63 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v6, v63, s26, s27
        v_add_f32 v63, v63, v6
        v_add_f32_dpp v64, v64, v64 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v64, v64, v64 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v64, v64, v64 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v64, v64, v64 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v6, v64, s26, s27
        v_add_f32 v64, v64, v6
        v_add_f32_dpp v65, v65, v65 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v65, v65, v65 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v65, v65, v65 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v65, v65, v65 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v6, v65, s26, s27
        v_add_f32 v65, v65, v6
        v_add_f32_dpp v66, v66, v66 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v66, v66, v66 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v66, v66, v66 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v66, v66, v66 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v6, v66, s26, s27
        v_add_f32 v66, v66, v6
        v_add_f32_dpp v67, v67, v67 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v67, v67, v67 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v67, v67, v67 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v67, v67, v67 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v6, v67, s26, s27
        v_add_f32 v67, v67, v6
        v_add_f32_dpp v68, v68, v68 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v68, v68, v68 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v68, v68, v68 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v68, v68, v68 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v6, v68, s26, s27
        v_add_f32 v68, v68, v6
        v_add_f32_dpp v69, v69, v69 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v69, v69, v69 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v69, v69, v69 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v69, v69, v69 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v6, v69, s26, s27
        v_add_f32 v69, v69, v6
        v_add_f32_dpp v70, v70, v70 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v70, v70, v70 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v70, v70, v70 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v70, v70, v70 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v6, v70, s26, s27
        v_add_f32 v70, v70, v6
        v_add_f32_dpp v71, v71, v71 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v71, v71, v71 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v71, v71, v71 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v71, v71, v71 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v6, v71, s26, s27
        v_add_f32 v71, v71, v6
        v_add_f32_dpp v72, v72, v72 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v72, v72, v72 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v72, v72, v72 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v72, v72, v72 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v6, v72, s26, s27
        v_add_f32 v72, v72, v6
        v_add_f32_dpp v73, v73, v73 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v73, v73, v73 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v73, v73, v73 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v73, v73, v73 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v6, v73, s26, s27
        v_add_f32 v73, v73, v6
        v_add_f32_dpp v74, v74, v74 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v74, v74, v74 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v74, v74, v74 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v74, v74, v74 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v6, v74, s26, s27
        v_add_f32 v74, v74, v6
        v_add_f32_dpp v75, v75, v75 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v75, v75, v75 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v75, v75, v75 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v75, v75, v75 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v6, v75, s26, s27
        v_add_f32 v75, v75, v6
        v_add_f32_dpp v76, v76, v76 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v76, v76, v76 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v76, v76, v76 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v76, v76, v76 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v6, v76, s26, s27
        v_add_f32 v76, v76, v6
        v_add_f32_dpp v77, v77, v77 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v77, v77, v77 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v77, v77, v77 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v77, v77, v77 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v6, v77, s26, s27
        v_add_f32 v77, v77, v6
        v_add_f32_dpp v78, v78, v78 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v78, v78, v78 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v78, v78, v78 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v78, v78, v78 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v6, v78, s26, s27
        v_add_f32 v78, v78, v6
        v_add_f32_dpp v79, v79, v79 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v79, v79, v79 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v79, v79, v79 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v79, v79, v79 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v6, v79, s26, s27
        v_add_f32 v79, v79, v6
        v_add_f32_dpp v80, v80, v80 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v80, v80, v80 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v80, v80, v80 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v80, v80, v80 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v6, v80, s26, s27
        v_add_f32 v80, v80, v6
        v_add_f32_dpp v81, v81, v81 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v81, v81, v81 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v81, v81, v81 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v81, v81, v81 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v6, v81, s26, s27
        v_add_f32 v81, v81, v6
        v_add_f32_dpp v82, v82, v82 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v82, v82, v82 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v82, v82, v82 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v82, v82, v82 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v6, v82, s26, s27
        v_add_f32 v82, v82, v6
        v_add_f32_dpp v83, v83, v83 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v83, v83, v83 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v83, v83, v83 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v83, v83, v83 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v6, v83, s26, s27
        v_add_f32 v83, v83, v6
        v_add_f32_dpp v84, v84, v84 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v84, v84, v84 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v84, v84, v84 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v84, v84, v84 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v6, v84, s26, s27
        v_add_f32 v84, v84, v6
        v_add_f32_dpp v85, v85, v85 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v85, v85, v85 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v85, v85, v85 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v85, v85, v85 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v6, v85, s26, s27
        v_add_f32 v85, v85, v6
        v_add_f32_dpp v86, v86, v86 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v86, v86, v86 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v86, v86, v86 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v86, v86, v86 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v6, v86, s26, s27
        v_add_f32 v86, v86, v6
        v_add_f32_dpp v87, v87, v87 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v87, v87, v87 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v87, v87, v87 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v87, v87, v87 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v6, v87, s26, s27
        v_add_f32 v87, v87, v6
        v_add_f32_dpp v88, v88, v88 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v88, v88, v88 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v88, v88, v88 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v88, v88, v88 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v6, v88, s26, s27
        v_add_f32 v88, v88, v6
        v_add_f32_dpp v89, v89, v89 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v89, v89, v89 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v89, v89, v89 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v89, v89, v89 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v6, v89, s26, s27
        v_add_f32 v89, v89, v6
        v_add_f32_dpp v90, v90, v90 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v90, v90, v90 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v90, v90, v90 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v90, v90, v90 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v6, v90, s26, s27
        v_add_f32 v90, v90, v6
        v_add_f32_dpp v91, v91, v91 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v91, v91, v91 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v91, v91, v91 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v91, v91, v91 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v6, v91, s26, s27
        v_add_f32 v91, v91, v6
        v_add_f32_dpp v92, v92, v92 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v92, v92, v92 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v92, v92, v92 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v92, v92, v92 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v6, v92, s26, s27
        v_add_f32 v92, v92, v6
        v_add_f32_dpp v93, v93, v93 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v93, v93, v93 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v93, v93, v93 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v93, v93, v93 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v6, v93, s26, s27
        v_add_f32 v93, v93, v6
        v_add_f32_dpp v94, v94, v94 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v94, v94, v94 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v94, v94, v94 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v94, v94, v94 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v6, v94, s26, s27
        v_add_f32 v94, v94, v6
        v_add_f32_dpp v95, v95, v95 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v95, v95, v95 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v95, v95, v95 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v95, v95, v95 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v6, v95, s26, s27
        v_add_f32 v95, v95, v6
        v_add_f32_dpp v96, v96, v96 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v96, v96, v96 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v96, v96, v96 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v96, v96, v96 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v6, v96, s26, s27
        v_add_f32 v96, v96, v6
        v_add_f32_dpp v97, v97, v97 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v97, v97, v97 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v97, v97, v97 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v97, v97, v97 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v6, v97, s26, s27
        v_add_f32 v97, v97, v6
        v_add_f32_dpp v98, v98, v98 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v98, v98, v98 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v98, v98, v98 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v98, v98, v98 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v6, v98, s26, s27
        v_add_f32 v98, v98, v6
        v_add_f32_dpp v99, v99, v99 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v99, v99, v99 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v99, v99, v99 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v99, v99, v99 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v6, v99, s26, s27
        v_add_f32 v99, v99, v6
        v_add_f32_dpp v100, v100, v100 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v100, v100, v100 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v100, v100, v100 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v100, v100, v100 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v6, v100, s26, s27
        v_add_f32 v100, v100, v6
        v_add_f32_dpp v101, v101, v101 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v101, v101, v101 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v101, v101, v101 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v101, v101, v101 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v6, v101, s26, s27
        v_add_f32 v101, v101, v6
        v_add_f32_dpp v102, v102, v102 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v102, v102, v102 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v102, v102, v102 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v102, v102, v102 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v6, v102, s26, s27
        v_add_f32 v102, v102, v6
        v_add_f32_dpp v103, v103, v103 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v103, v103, v103 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v103, v103, v103 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v103, v103, v103 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v6, v103, s26, s27
        v_add_f32 v103, v103, v6
        v_cmp_eq_u32 vcc_lo, 0, v111
        s_and_saveexec_b32 s101, vcc_lo
        v_lshl_add_u32 v106, v110, 8, 9280
        ds_store_b128 v106, v[40:43] offset:0
        ds_store_b128 v106, v[44:47] offset:16
        ds_store_b128 v106, v[48:51] offset:32
        ds_store_b128 v106, v[52:55] offset:48
        ds_store_b128 v106, v[56:59] offset:64
        ds_store_b128 v106, v[60:63] offset:80
        ds_store_b128 v106, v[64:67] offset:96
        ds_store_b128 v106, v[68:71] offset:112
        ds_store_b128 v106, v[72:75] offset:128
        ds_store_b128 v106, v[76:79] offset:144
        ds_store_b128 v106, v[80:83] offset:160
        ds_store_b128 v106, v[84:87] offset:176
        ds_store_b128 v106, v[88:91] offset:192
        ds_store_b128 v106, v[92:95] offset:208
        ds_store_b128 v106, v[96:99] offset:224
        ds_store_b128 v106, v[100:103] offset:240
        s_mov_b32 exec_lo, s101
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        // wave zero: lane l adds elements 2l and 2l + 1 of every wave in ascending order
        v_cmp_eq_u32 vcc_lo, 0, v110
        s_and_saveexec_b32 s101, vcc_lo
        s_cbranch_execz .Ldone
        v_lshlrev_b32 v106, 1, v111
        v_mov_b32 v8, 0
        v_mov_b32 v9, 0
        ds_load_b64 v[10:11], v106 offset:9280
        ds_load_b64 v[12:13], v106 offset:9536
        ds_load_b64 v[14:15], v106 offset:9792
        ds_load_b64 v[16:17], v106 offset:10048
        ds_load_b64 v[18:19], v106 offset:10304
        ds_load_b64 v[20:21], v106 offset:10560
        ds_load_b64 v[22:23], v106 offset:10816
        ds_load_b64 v[24:25], v106 offset:11072
        s_wait_dscnt 0x0
        v_add_f32 v8, v8, v10
        v_add_f32 v9, v9, v11
        v_add_f32 v8, v8, v12
        v_add_f32 v9, v9, v13
        v_add_f32 v8, v8, v14
        v_add_f32 v9, v9, v15
        v_add_f32 v8, v8, v16
        v_add_f32 v9, v9, v17
        v_add_f32 v8, v8, v18
        v_add_f32 v9, v9, v19
        v_add_f32 v8, v8, v20
        v_add_f32 v9, v9, v21
        v_add_f32 v8, v8, v22
        v_add_f32 v9, v9, v23
        v_add_f32 v8, v8, v24
        v_add_f32 v9, v9, v25
        v_mul_f32 v8, v8, v4
        v_mul_f32 v9, v9, v4
        v_cvt_f16_f32 v8, v8
        v_cvt_f16_f32 v9, v9
        v_pack_b32_f16 v8, v8, v9
        global_store_dword v111, v8, s[14:15]
.Ldone:
        s_endpgm
.Lempty:
        v_cmp_gt_u32 vcc_lo, 32, v0
        s_and_saveexec_b32 s101, vcc_lo
        v_mov_b32 v8, 0
        v_lshlrev_b32 v106, 2, v0
        global_store_dword v106, v8, s[14:15]
        s_endpgm
