// =============================================================================
// File: delta_wmma_gfx1201_v1.s
// Description: Prototype gfx1201 gated delta rule of a prompt on the matrix unit (TF-P02-095 S17, lossy, default off): four waves answer 32 values of a head over chunks of 32 tokens, the state in single-precision accumulators across the prompt, the grams, projections and update on v_wmma_f32_16x16x16_f16 over half-precision operands in the group segment, and a 32-token triangular solve on one wave between them.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj delta_wmma_gfx1201_v1.s
// =============================================================================

        .text
        // workgroup memory 50432 bytes
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx4 s[12:15], s[0:1], 0x20
        s_load_dwordx4 s[16:19], s[0:1], 0x30
        s_load_dwordx4 s[28:31], s[0:1], 0x40
        s_load_dword s32, s[0:1], 0x50
        s_wait_kmcnt 0x0
        v_and_b32 v1, 31, v0
        v_lshrrev_b32 v2, 5, v0
        v_and_b32 v3, 15, v1
        v_lshrrev_b32 v4, 4, v1
        v_readfirstlane_b32 s40, v2
        s_lshr_b32 s20, ttmp9, 2
        s_and_b32 s38, ttmp9, 3
        // the recurrence tiles its key heads across its value heads
        v_mov_b32 v170, s20
        v_cvt_f32_u32 v168, s28
        v_rcp_iflag_f32 v168, v168
        s_nop 1
        v_mul_f32 v168, 0x3f7ffffc, v168
        v_cvt_f32_u32 v169, v170
        v_mul_f32 v168, v169, v168
        v_trunc_f32 v168, v168
        v_cvt_u32_f32 v168, v168
        v_mul_lo_u32 v169, s28, v168
        v_sub_u32 v169, v170, v169
        v_cmp_ge_u32 vcc_lo, v169, s28
        v_mov_b32 v170, s28
        v_cndmask_b32 v170, 0, v170, vcc_lo
        v_sub_u32 v169, v169, v170
        v_mov_b32 v170, 1
        v_cndmask_b32 v170, 0, v170, vcc_lo
        v_add_u32 v168, v168, v170
        v_readfirstlane_b32 s26, v169
        s_lshl_b32 s21, s26, 7
        s_lshl_b32 s27, s20, 7
        s_lshl_b32 s41, s38, 5
        s_add_u32 s27, s27, s41
        s_lshl_b32 s22, s27, 7
        s_add_i32 s23, s29, -1
        // wave w: its gram tile (row, column) = (0,0) (1,0) (1,1) (0,1), its projection
        // tile (w / 2, w % 2), and the state's key tiles 2w and 2w + 1 of both value tiles
        s_cmp_eq_u32 s40, 1
        s_cselect_b32 s44, 1, 0
        s_cmp_eq_u32 s40, 2
        s_cselect_b32 s44, 1, s44
        s_cmp_ge_u32 s40, 2
        s_cselect_b32 s45, 1, 0
        s_lshr_b32 s46, s40, 1
        s_and_b32 s47, s40, 1
        // this lane's part of every operand read: row (base + lane % 16), half lane / 16
        v_mul_u32_u24 v180, 272, v3
        v_lshlrev_b32 v181, 4, v4
        v_add_u32 v180, v180, v181
        v_mul_u32_u24 v182, 80, v3
        v_add_u32 v182, v182, v181
        s_mul_i32 s48, s44, 4352
        v_add_u32 v183, s48, v180
        s_mul_i32 s48, s45, 4352
        s_wait_alu 0xfffe
        v_add_u32 v184, s48, v180
        s_mul_i32 s48, s46, 4352
        s_wait_alu 0xfffe
        v_add_u32 v185, s48, v180
        s_mul_i32 s48, s47, 4352
        s_wait_alu 0xfffe
        v_add_u32 v187, s48, v180
        // the state halves' place: value row (value tile * 16 + lane % 16), key 32w + 8 * (lane / 16)
        s_lshl_b32 s48, s40, 6
        s_wait_alu 0xfffe
        v_add_u32 v186, s48, v180
        // the state from memory, f32 [value][key], into the four tiles of Sᵀ this wave holds
        s_lshl_b32 s42, s22, 2
        v_lshlrev_b32 v188, 9, v3
        v_lshlrev_b32 v189, 5, v4
        v_add_u32 v188, v188, v189
        v_add_u32 v188, s42, v188
        s_lshl_b32 s43, s40, 7
        s_wait_alu 0xfffe
        v_add_u32 v188, s43, v188
        global_load_dwordx4 v[8:11], v188, s[6:7] offset:0
        global_load_dwordx4 v[12:15], v188, s[6:7] offset:16
        global_load_dwordx4 v[16:19], v188, s[6:7] offset:8192
        global_load_dwordx4 v[20:23], v188, s[6:7] offset:8208
        global_load_dwordx4 v[24:27], v188, s[6:7] offset:64
        global_load_dwordx4 v[28:31], v188, s[6:7] offset:80
        global_load_dwordx4 v[32:35], v188, s[6:7] offset:8256
        global_load_dwordx4 v[36:39], v188, s[6:7] offset:8272
        s_wait_loadcnt 0x0
        v_cvt_f16_f32 v202, v8
        v_cvt_f16_f32 v203, v9
        v_pack_b32_f16 v204, v202, v203
        v_cvt_f16_f32 v202, v10
        v_cvt_f16_f32 v203, v11
        v_pack_b32_f16 v205, v202, v203
        v_cvt_f16_f32 v202, v12
        v_cvt_f16_f32 v203, v13
        v_pack_b32_f16 v206, v202, v203
        v_cvt_f16_f32 v202, v14
        v_cvt_f16_f32 v203, v15
        v_pack_b32_f16 v207, v202, v203
        ds_store_b128 v186, v[204:207] offset:27648
        v_cvt_f16_f32 v202, v16
        v_cvt_f16_f32 v203, v17
        v_pack_b32_f16 v204, v202, v203
        v_cvt_f16_f32 v202, v18
        v_cvt_f16_f32 v203, v19
        v_pack_b32_f16 v205, v202, v203
        v_cvt_f16_f32 v202, v20
        v_cvt_f16_f32 v203, v21
        v_pack_b32_f16 v206, v202, v203
        v_cvt_f16_f32 v202, v22
        v_cvt_f16_f32 v203, v23
        v_pack_b32_f16 v207, v202, v203
        ds_store_b128 v186, v[204:207] offset:32000
        v_cvt_f16_f32 v202, v24
        v_cvt_f16_f32 v203, v25
        v_pack_b32_f16 v204, v202, v203
        v_cvt_f16_f32 v202, v26
        v_cvt_f16_f32 v203, v27
        v_pack_b32_f16 v205, v202, v203
        v_cvt_f16_f32 v202, v28
        v_cvt_f16_f32 v203, v29
        v_pack_b32_f16 v206, v202, v203
        v_cvt_f16_f32 v202, v30
        v_cvt_f16_f32 v203, v31
        v_pack_b32_f16 v207, v202, v203
        ds_store_b128 v186, v[204:207] offset:27680
        v_cvt_f16_f32 v202, v32
        v_cvt_f16_f32 v203, v33
        v_pack_b32_f16 v204, v202, v203
        v_cvt_f16_f32 v202, v34
        v_cvt_f16_f32 v203, v35
        v_pack_b32_f16 v205, v202, v203
        v_cvt_f16_f32 v202, v36
        v_cvt_f16_f32 v203, v37
        v_pack_b32_f16 v206, v202, v203
        v_cvt_f16_f32 v202, v38
        v_cvt_f16_f32 v203, v39
        v_pack_b32_f16 v207, v202, v203
        ds_store_b128 v186, v[204:207] offset:32032
        s_mov_b32 s33, 0
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
.Lchunk:
        // wave zero: each lane one token's decay and strength, a token past the prompt
        // decaying and writing nothing
        s_cmp_lg_u32 s40, 0
        s_cbranch_scc1 .Lstaging
        v_add_u32 v176, s33, v1
        v_min_u32 v177, s23, v176
        v_mul_lo_u32 v177, s32, v177
        v_add_u32 v177, s20, v177
        v_lshlrev_b32 v177, 2, v177
        global_load_dword v178, v177, s[16:17]
        global_load_dword v179, v177, s[18:19]
.Lstaging:
        // every thread one token's quarter of the key and the query row: token t / 4
        v_lshrrev_b32 v168, 2, v0
        v_and_b32 v169, 3, v0
        v_add_u32 v170, s33, v168
        v_min_u32 v170, s23, v170
        v_mul_lo_u32 v171, s30, v170
        v_lshlrev_b32 v172, 5, v169
        v_add3_u32 v173, v171, v172, s21
        v_lshlrev_b32 v173, 2, v173
        global_load_dwordx4 v[96:99], v173, s[12:13] offset:0
        global_load_dwordx4 v[100:103], v173, s[12:13] offset:16
        global_load_dwordx4 v[104:107], v173, s[12:13] offset:32
        global_load_dwordx4 v[108:111], v173, s[12:13] offset:48
        global_load_dwordx4 v[112:115], v173, s[12:13] offset:64
        global_load_dwordx4 v[116:119], v173, s[12:13] offset:80
        global_load_dwordx4 v[120:123], v173, s[12:13] offset:96
        global_load_dwordx4 v[124:127], v173, s[12:13] offset:112
        global_load_dwordx4 v[128:131], v173, s[8:9] offset:0
        global_load_dwordx4 v[132:135], v173, s[8:9] offset:16
        global_load_dwordx4 v[136:139], v173, s[8:9] offset:32
        global_load_dwordx4 v[140:143], v173, s[8:9] offset:48
        global_load_dwordx4 v[144:147], v173, s[8:9] offset:64
        global_load_dwordx4 v[148:151], v173, s[8:9] offset:80
        global_load_dwordx4 v[152:155], v173, s[8:9] offset:96
        global_load_dwordx4 v[156:159], v173, s[8:9] offset:112
        // and the values of this wave's projection tile: rows (w / 2) * 16 + 8 * (lane / 16) + e
        s_lshl_b32 s48, s46, 4
        s_wait_alu 0xfffe
        s_add_u32 s48, s48, s33
        v_lshlrev_b32 v174, 3, v4
        s_wait_alu 0xfffe
        v_add_u32 v174, s48, v174
        s_lshl_b32 s49, s47, 4
        s_wait_alu 0xfffe
        s_add_u32 s49, s49, s27
        s_wait_alu 0xfffe
        v_add_u32 v175, s49, v3
        v_add_u32 v176, 0, v174
        v_min_u32 v176, s23, v176
        v_mul_lo_u32 v176, s30, v176
        v_add_u32 v176, v175, v176
        v_lshlrev_b32 v176, 2, v176
        global_load_dword v160, v176, s[14:15]
        v_add_u32 v176, 1, v174
        v_min_u32 v176, s23, v176
        v_mul_lo_u32 v176, s30, v176
        v_add_u32 v176, v175, v176
        v_lshlrev_b32 v176, 2, v176
        global_load_dword v161, v176, s[14:15]
        v_add_u32 v176, 2, v174
        v_min_u32 v176, s23, v176
        v_mul_lo_u32 v176, s30, v176
        v_add_u32 v176, v175, v176
        v_lshlrev_b32 v176, 2, v176
        global_load_dword v162, v176, s[14:15]
        v_add_u32 v176, 3, v174
        v_min_u32 v176, s23, v176
        v_mul_lo_u32 v176, s30, v176
        v_add_u32 v176, v175, v176
        v_lshlrev_b32 v176, 2, v176
        global_load_dword v163, v176, s[14:15]
        v_add_u32 v176, 4, v174
        v_min_u32 v176, s23, v176
        v_mul_lo_u32 v176, s30, v176
        v_add_u32 v176, v175, v176
        v_lshlrev_b32 v176, 2, v176
        global_load_dword v164, v176, s[14:15]
        v_add_u32 v176, 5, v174
        v_min_u32 v176, s23, v176
        v_mul_lo_u32 v176, s30, v176
        v_add_u32 v176, v175, v176
        v_lshlrev_b32 v176, 2, v176
        global_load_dword v165, v176, s[14:15]
        v_add_u32 v176, 6, v174
        v_min_u32 v176, s23, v176
        v_mul_lo_u32 v176, s30, v176
        v_add_u32 v176, v175, v176
        v_lshlrev_b32 v176, 2, v176
        global_load_dword v166, v176, s[14:15]
        v_add_u32 v176, 7, v174
        v_min_u32 v176, s23, v176
        v_mul_lo_u32 v176, s30, v176
        v_add_u32 v176, v175, v176
        v_lshlrev_b32 v176, 2, v176
        global_load_dword v167, v176, s[14:15]
        s_cmp_lg_u32 s40, 0
        s_cbranch_scc1 .Lcoefficients
        // wave zero's two coefficient loads were first: the 24 behind them may still fly
        s_wait_loadcnt 0x18
        v_add_u32 v176, s33, v1
        v_cmp_gt_u32_e32 vcc_lo, s29, v176
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v178, 0, v178, vcc_lo
        v_cndmask_b32_e32 v179, 0, v179, vcc_lo
        v_lshlrev_b32 v177, 2, v1
        ds_store_b32 v177, v178 offset:49664
        ds_store_b32 v177, v179 offset:50176
        s_wait_dscnt 0x0
        v_mov_b32 v176, 0
        ds_load_b128 v[40:43], v176 offset:49664
        ds_load_b128 v[44:47], v176 offset:49680
        ds_load_b128 v[48:51], v176 offset:49696
        ds_load_b128 v[52:55], v176 offset:49712
        ds_load_b128 v[56:59], v176 offset:49728
        ds_load_b128 v[60:63], v176 offset:49744
        ds_load_b128 v[64:67], v176 offset:49760
        ds_load_b128 v[68:71], v176 offset:49776
        s_wait_dscnt 0x0
        // the running sum up to each lane's token, and the chunk's whole sum
        v_mov_b32 v189, v40
        v_mov_b32 v190, v40
        v_cmp_le_u32_e32 vcc_lo, 1, v1
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v191, 0, v41, vcc_lo
        v_add_f32 v189, v189, v191
        v_add_f32 v190, v190, v41
        v_cmp_le_u32_e32 vcc_lo, 2, v1
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v191, 0, v42, vcc_lo
        v_add_f32 v189, v189, v191
        v_add_f32 v190, v190, v42
        v_cmp_le_u32_e32 vcc_lo, 3, v1
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v191, 0, v43, vcc_lo
        v_add_f32 v189, v189, v191
        v_add_f32 v190, v190, v43
        v_cmp_le_u32_e32 vcc_lo, 4, v1
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v191, 0, v44, vcc_lo
        v_add_f32 v189, v189, v191
        v_add_f32 v190, v190, v44
        v_cmp_le_u32_e32 vcc_lo, 5, v1
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v191, 0, v45, vcc_lo
        v_add_f32 v189, v189, v191
        v_add_f32 v190, v190, v45
        v_cmp_le_u32_e32 vcc_lo, 6, v1
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v191, 0, v46, vcc_lo
        v_add_f32 v189, v189, v191
        v_add_f32 v190, v190, v46
        v_cmp_le_u32_e32 vcc_lo, 7, v1
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v191, 0, v47, vcc_lo
        v_add_f32 v189, v189, v191
        v_add_f32 v190, v190, v47
        v_cmp_le_u32_e32 vcc_lo, 8, v1
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v191, 0, v48, vcc_lo
        v_add_f32 v189, v189, v191
        v_add_f32 v190, v190, v48
        v_cmp_le_u32_e32 vcc_lo, 9, v1
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v191, 0, v49, vcc_lo
        v_add_f32 v189, v189, v191
        v_add_f32 v190, v190, v49
        v_cmp_le_u32_e32 vcc_lo, 10, v1
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v191, 0, v50, vcc_lo
        v_add_f32 v189, v189, v191
        v_add_f32 v190, v190, v50
        v_cmp_le_u32_e32 vcc_lo, 11, v1
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v191, 0, v51, vcc_lo
        v_add_f32 v189, v189, v191
        v_add_f32 v190, v190, v51
        v_cmp_le_u32_e32 vcc_lo, 12, v1
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v191, 0, v52, vcc_lo
        v_add_f32 v189, v189, v191
        v_add_f32 v190, v190, v52
        v_cmp_le_u32_e32 vcc_lo, 13, v1
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v191, 0, v53, vcc_lo
        v_add_f32 v189, v189, v191
        v_add_f32 v190, v190, v53
        v_cmp_le_u32_e32 vcc_lo, 14, v1
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v191, 0, v54, vcc_lo
        v_add_f32 v189, v189, v191
        v_add_f32 v190, v190, v54
        v_cmp_le_u32_e32 vcc_lo, 15, v1
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v191, 0, v55, vcc_lo
        v_add_f32 v189, v189, v191
        v_add_f32 v190, v190, v55
        v_cmp_le_u32_e32 vcc_lo, 16, v1
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v191, 0, v56, vcc_lo
        v_add_f32 v189, v189, v191
        v_add_f32 v190, v190, v56
        v_cmp_le_u32_e32 vcc_lo, 17, v1
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v191, 0, v57, vcc_lo
        v_add_f32 v189, v189, v191
        v_add_f32 v190, v190, v57
        v_cmp_le_u32_e32 vcc_lo, 18, v1
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v191, 0, v58, vcc_lo
        v_add_f32 v189, v189, v191
        v_add_f32 v190, v190, v58
        v_cmp_le_u32_e32 vcc_lo, 19, v1
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v191, 0, v59, vcc_lo
        v_add_f32 v189, v189, v191
        v_add_f32 v190, v190, v59
        v_cmp_le_u32_e32 vcc_lo, 20, v1
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v191, 0, v60, vcc_lo
        v_add_f32 v189, v189, v191
        v_add_f32 v190, v190, v60
        v_cmp_le_u32_e32 vcc_lo, 21, v1
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v191, 0, v61, vcc_lo
        v_add_f32 v189, v189, v191
        v_add_f32 v190, v190, v61
        v_cmp_le_u32_e32 vcc_lo, 22, v1
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v191, 0, v62, vcc_lo
        v_add_f32 v189, v189, v191
        v_add_f32 v190, v190, v62
        v_cmp_le_u32_e32 vcc_lo, 23, v1
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v191, 0, v63, vcc_lo
        v_add_f32 v189, v189, v191
        v_add_f32 v190, v190, v63
        v_cmp_le_u32_e32 vcc_lo, 24, v1
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v191, 0, v64, vcc_lo
        v_add_f32 v189, v189, v191
        v_add_f32 v190, v190, v64
        v_cmp_le_u32_e32 vcc_lo, 25, v1
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v191, 0, v65, vcc_lo
        v_add_f32 v189, v189, v191
        v_add_f32 v190, v190, v65
        v_cmp_le_u32_e32 vcc_lo, 26, v1
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v191, 0, v66, vcc_lo
        v_add_f32 v189, v189, v191
        v_add_f32 v190, v190, v66
        v_cmp_le_u32_e32 vcc_lo, 27, v1
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v191, 0, v67, vcc_lo
        v_add_f32 v189, v189, v191
        v_add_f32 v190, v190, v67
        v_cmp_le_u32_e32 vcc_lo, 28, v1
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v191, 0, v68, vcc_lo
        v_add_f32 v189, v189, v191
        v_add_f32 v190, v190, v68
        v_cmp_le_u32_e32 vcc_lo, 29, v1
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v191, 0, v69, vcc_lo
        v_add_f32 v189, v189, v191
        v_add_f32 v190, v190, v69
        v_cmp_le_u32_e32 vcc_lo, 30, v1
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v191, 0, v70, vcc_lo
        v_add_f32 v189, v189, v191
        v_add_f32 v190, v190, v70
        v_cmp_le_u32_e32 vcc_lo, 31, v1
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v191, 0, v71, vcc_lo
        v_add_f32 v189, v189, v191
        v_add_f32 v190, v190, v71
        v_mul_f32 v192, 0x3fb8aa3b, v189
        v_exp_f32 v192, v192
        v_sub_f32 v193, v190, v189
        v_mul_f32 v193, 0x3fb8aa3b, v193
        v_exp_f32 v193, v193
        v_mul_f32 v194, 0x3fb8aa3b, v190
        v_exp_f32 v194, v194
        ds_store_b32 v177, v189 offset:49792
        ds_store_b32 v177, v192 offset:49920
        ds_store_b32 v177, v193 offset:50048
        ds_store_b32 v176, v194 offset:50304
.Lcoefficients:
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        s_wait_loadcnt 0x8
        v_mul_u32_u24 v176, 272, v168
        v_lshlrev_b32 v177, 6, v169
        v_add_u32 v176, v176, v177
        v_cvt_f16_f32 v202, v96
        v_cvt_f16_f32 v203, v97
        v_pack_b32_f16 v204, v202, v203
        v_cvt_f16_f32 v202, v98
        v_cvt_f16_f32 v203, v99
        v_pack_b32_f16 v205, v202, v203
        v_cvt_f16_f32 v202, v100
        v_cvt_f16_f32 v203, v101
        v_pack_b32_f16 v206, v202, v203
        v_cvt_f16_f32 v202, v102
        v_cvt_f16_f32 v203, v103
        v_pack_b32_f16 v207, v202, v203
        ds_store_b128 v176, v[204:207] offset:0
        v_cvt_f16_f32 v202, v104
        v_cvt_f16_f32 v203, v105
        v_pack_b32_f16 v204, v202, v203
        v_cvt_f16_f32 v202, v106
        v_cvt_f16_f32 v203, v107
        v_pack_b32_f16 v205, v202, v203
        v_cvt_f16_f32 v202, v108
        v_cvt_f16_f32 v203, v109
        v_pack_b32_f16 v206, v202, v203
        v_cvt_f16_f32 v202, v110
        v_cvt_f16_f32 v203, v111
        v_pack_b32_f16 v207, v202, v203
        ds_store_b128 v176, v[204:207] offset:16
        v_cvt_f16_f32 v202, v112
        v_cvt_f16_f32 v203, v113
        v_pack_b32_f16 v204, v202, v203
        v_cvt_f16_f32 v202, v114
        v_cvt_f16_f32 v203, v115
        v_pack_b32_f16 v205, v202, v203
        v_cvt_f16_f32 v202, v116
        v_cvt_f16_f32 v203, v117
        v_pack_b32_f16 v206, v202, v203
        v_cvt_f16_f32 v202, v118
        v_cvt_f16_f32 v203, v119
        v_pack_b32_f16 v207, v202, v203
        ds_store_b128 v176, v[204:207] offset:32
        v_cvt_f16_f32 v202, v120
        v_cvt_f16_f32 v203, v121
        v_pack_b32_f16 v204, v202, v203
        v_cvt_f16_f32 v202, v122
        v_cvt_f16_f32 v203, v123
        v_pack_b32_f16 v205, v202, v203
        v_cvt_f16_f32 v202, v124
        v_cvt_f16_f32 v203, v125
        v_pack_b32_f16 v206, v202, v203
        v_cvt_f16_f32 v202, v126
        v_cvt_f16_f32 v203, v127
        v_pack_b32_f16 v207, v202, v203
        ds_store_b128 v176, v[204:207] offset:48
        v_cvt_f16_f32 v202, v128
        v_cvt_f16_f32 v203, v129
        v_pack_b32_f16 v204, v202, v203
        v_cvt_f16_f32 v202, v130
        v_cvt_f16_f32 v203, v131
        v_pack_b32_f16 v205, v202, v203
        v_cvt_f16_f32 v202, v132
        v_cvt_f16_f32 v203, v133
        v_pack_b32_f16 v206, v202, v203
        v_cvt_f16_f32 v202, v134
        v_cvt_f16_f32 v203, v135
        v_pack_b32_f16 v207, v202, v203
        ds_store_b128 v176, v[204:207] offset:8704
        v_cvt_f16_f32 v202, v136
        v_cvt_f16_f32 v203, v137
        v_pack_b32_f16 v204, v202, v203
        v_cvt_f16_f32 v202, v138
        v_cvt_f16_f32 v203, v139
        v_pack_b32_f16 v205, v202, v203
        v_cvt_f16_f32 v202, v140
        v_cvt_f16_f32 v203, v141
        v_pack_b32_f16 v206, v202, v203
        v_cvt_f16_f32 v202, v142
        v_cvt_f16_f32 v203, v143
        v_pack_b32_f16 v207, v202, v203
        ds_store_b128 v176, v[204:207] offset:8720
        v_cvt_f16_f32 v202, v144
        v_cvt_f16_f32 v203, v145
        v_pack_b32_f16 v204, v202, v203
        v_cvt_f16_f32 v202, v146
        v_cvt_f16_f32 v203, v147
        v_pack_b32_f16 v205, v202, v203
        v_cvt_f16_f32 v202, v148
        v_cvt_f16_f32 v203, v149
        v_pack_b32_f16 v206, v202, v203
        v_cvt_f16_f32 v202, v150
        v_cvt_f16_f32 v203, v151
        v_pack_b32_f16 v207, v202, v203
        ds_store_b128 v176, v[204:207] offset:8736
        v_cvt_f16_f32 v202, v152
        v_cvt_f16_f32 v203, v153
        v_pack_b32_f16 v204, v202, v203
        v_cvt_f16_f32 v202, v154
        v_cvt_f16_f32 v203, v155
        v_pack_b32_f16 v205, v202, v203
        v_cvt_f16_f32 v202, v156
        v_cvt_f16_f32 v203, v157
        v_pack_b32_f16 v206, v202, v203
        v_cvt_f16_f32 v202, v158
        v_cvt_f16_f32 v203, v159
        v_pack_b32_f16 v207, v202, v203
        ds_store_b128 v176, v[204:207] offset:8752
        // K e^{c_last - c_t}, transposed: KdT[key][token]
        v_lshlrev_b32 v177, 2, v168
        ds_load_b32 v178, v177 offset:50048
        s_wait_dscnt 0x0
        v_mul_u32_u24 v179, 2560, v169
        v_lshlrev_b32 v177, 1, v168
        v_add_u32 v179, v179, v177
        v_mul_f32 v177, v178, v96
        v_cvt_f16_f32 v177, v177
        ds_store_b16 v179, v177 offset:17408
        v_mul_f32 v177, v178, v97
        v_cvt_f16_f32 v177, v177
        ds_store_b16 v179, v177 offset:17488
        v_mul_f32 v177, v178, v98
        v_cvt_f16_f32 v177, v177
        ds_store_b16 v179, v177 offset:17568
        v_mul_f32 v177, v178, v99
        v_cvt_f16_f32 v177, v177
        ds_store_b16 v179, v177 offset:17648
        v_mul_f32 v177, v178, v100
        v_cvt_f16_f32 v177, v177
        ds_store_b16 v179, v177 offset:17728
        v_mul_f32 v177, v178, v101
        v_cvt_f16_f32 v177, v177
        ds_store_b16 v179, v177 offset:17808
        v_mul_f32 v177, v178, v102
        v_cvt_f16_f32 v177, v177
        ds_store_b16 v179, v177 offset:17888
        v_mul_f32 v177, v178, v103
        v_cvt_f16_f32 v177, v177
        ds_store_b16 v179, v177 offset:17968
        v_mul_f32 v177, v178, v104
        v_cvt_f16_f32 v177, v177
        ds_store_b16 v179, v177 offset:18048
        v_mul_f32 v177, v178, v105
        v_cvt_f16_f32 v177, v177
        ds_store_b16 v179, v177 offset:18128
        v_mul_f32 v177, v178, v106
        v_cvt_f16_f32 v177, v177
        ds_store_b16 v179, v177 offset:18208
        v_mul_f32 v177, v178, v107
        v_cvt_f16_f32 v177, v177
        ds_store_b16 v179, v177 offset:18288
        v_mul_f32 v177, v178, v108
        v_cvt_f16_f32 v177, v177
        ds_store_b16 v179, v177 offset:18368
        v_mul_f32 v177, v178, v109
        v_cvt_f16_f32 v177, v177
        ds_store_b16 v179, v177 offset:18448
        v_mul_f32 v177, v178, v110
        v_cvt_f16_f32 v177, v177
        ds_store_b16 v179, v177 offset:18528
        v_mul_f32 v177, v178, v111
        v_cvt_f16_f32 v177, v177
        ds_store_b16 v179, v177 offset:18608
        v_mul_f32 v177, v178, v112
        v_cvt_f16_f32 v177, v177
        ds_store_b16 v179, v177 offset:18688
        v_mul_f32 v177, v178, v113
        v_cvt_f16_f32 v177, v177
        ds_store_b16 v179, v177 offset:18768
        v_mul_f32 v177, v178, v114
        v_cvt_f16_f32 v177, v177
        ds_store_b16 v179, v177 offset:18848
        v_mul_f32 v177, v178, v115
        v_cvt_f16_f32 v177, v177
        ds_store_b16 v179, v177 offset:18928
        v_mul_f32 v177, v178, v116
        v_cvt_f16_f32 v177, v177
        ds_store_b16 v179, v177 offset:19008
        v_mul_f32 v177, v178, v117
        v_cvt_f16_f32 v177, v177
        ds_store_b16 v179, v177 offset:19088
        v_mul_f32 v177, v178, v118
        v_cvt_f16_f32 v177, v177
        ds_store_b16 v179, v177 offset:19168
        v_mul_f32 v177, v178, v119
        v_cvt_f16_f32 v177, v177
        ds_store_b16 v179, v177 offset:19248
        v_mul_f32 v177, v178, v120
        v_cvt_f16_f32 v177, v177
        ds_store_b16 v179, v177 offset:19328
        v_mul_f32 v177, v178, v121
        v_cvt_f16_f32 v177, v177
        ds_store_b16 v179, v177 offset:19408
        v_mul_f32 v177, v178, v122
        v_cvt_f16_f32 v177, v177
        ds_store_b16 v179, v177 offset:19488
        v_mul_f32 v177, v178, v123
        v_cvt_f16_f32 v177, v177
        ds_store_b16 v179, v177 offset:19568
        v_mul_f32 v177, v178, v124
        v_cvt_f16_f32 v177, v177
        ds_store_b16 v179, v177 offset:19648
        v_mul_f32 v177, v178, v125
        v_cvt_f16_f32 v177, v177
        ds_store_b16 v179, v177 offset:19728
        v_mul_f32 v177, v178, v126
        v_cvt_f16_f32 v177, v177
        ds_store_b16 v179, v177 offset:19808
        v_mul_f32 v177, v178, v127
        v_cvt_f16_f32 v177, v177
        ds_store_b16 v179, v177 offset:19888
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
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
        ds_load_b128 v[72:75], v183 offset:0
        ds_load_b128 v[76:79], v183 offset:8704
        ds_load_b128 v[80:83], v184 offset:0
        ds_load_b128 v[84:87], v185 offset:0
        ds_load_b128 v[88:91], v185 offset:8704
        ds_load_b128 v[92:95], v187 offset:27648
        s_wait_dscnt 0x0
        v_wmma_f32_16x16x16_f16 v[40:47], v[72:75], v[80:83], v[40:47]
        v_wmma_f32_16x16x16_f16 v[48:55], v[76:79], v[80:83], v[48:55]
        v_wmma_f32_16x16x16_f16 v[56:63], v[84:87], v[92:95], v[56:63]
        v_wmma_f32_16x16x16_f16 v[64:71], v[88:91], v[92:95], v[64:71]
        ds_load_b128 v[72:75], v183 offset:32
        ds_load_b128 v[76:79], v183 offset:8736
        ds_load_b128 v[80:83], v184 offset:32
        ds_load_b128 v[84:87], v185 offset:32
        ds_load_b128 v[88:91], v185 offset:8736
        ds_load_b128 v[92:95], v187 offset:27680
        s_wait_dscnt 0x0
        v_wmma_f32_16x16x16_f16 v[40:47], v[72:75], v[80:83], v[40:47]
        v_wmma_f32_16x16x16_f16 v[48:55], v[76:79], v[80:83], v[48:55]
        v_wmma_f32_16x16x16_f16 v[56:63], v[84:87], v[92:95], v[56:63]
        v_wmma_f32_16x16x16_f16 v[64:71], v[88:91], v[92:95], v[64:71]
        ds_load_b128 v[72:75], v183 offset:64
        ds_load_b128 v[76:79], v183 offset:8768
        ds_load_b128 v[80:83], v184 offset:64
        ds_load_b128 v[84:87], v185 offset:64
        ds_load_b128 v[88:91], v185 offset:8768
        ds_load_b128 v[92:95], v187 offset:27712
        s_wait_dscnt 0x0
        v_wmma_f32_16x16x16_f16 v[40:47], v[72:75], v[80:83], v[40:47]
        v_wmma_f32_16x16x16_f16 v[48:55], v[76:79], v[80:83], v[48:55]
        v_wmma_f32_16x16x16_f16 v[56:63], v[84:87], v[92:95], v[56:63]
        v_wmma_f32_16x16x16_f16 v[64:71], v[88:91], v[92:95], v[64:71]
        ds_load_b128 v[72:75], v183 offset:96
        ds_load_b128 v[76:79], v183 offset:8800
        ds_load_b128 v[80:83], v184 offset:96
        ds_load_b128 v[84:87], v185 offset:96
        ds_load_b128 v[88:91], v185 offset:8800
        ds_load_b128 v[92:95], v187 offset:27744
        s_wait_dscnt 0x0
        v_wmma_f32_16x16x16_f16 v[40:47], v[72:75], v[80:83], v[40:47]
        v_wmma_f32_16x16x16_f16 v[48:55], v[76:79], v[80:83], v[48:55]
        v_wmma_f32_16x16x16_f16 v[56:63], v[84:87], v[92:95], v[56:63]
        v_wmma_f32_16x16x16_f16 v[64:71], v[88:91], v[92:95], v[64:71]
        ds_load_b128 v[72:75], v183 offset:128
        ds_load_b128 v[76:79], v183 offset:8832
        ds_load_b128 v[80:83], v184 offset:128
        ds_load_b128 v[84:87], v185 offset:128
        ds_load_b128 v[88:91], v185 offset:8832
        ds_load_b128 v[92:95], v187 offset:27776
        s_wait_dscnt 0x0
        v_wmma_f32_16x16x16_f16 v[40:47], v[72:75], v[80:83], v[40:47]
        v_wmma_f32_16x16x16_f16 v[48:55], v[76:79], v[80:83], v[48:55]
        v_wmma_f32_16x16x16_f16 v[56:63], v[84:87], v[92:95], v[56:63]
        v_wmma_f32_16x16x16_f16 v[64:71], v[88:91], v[92:95], v[64:71]
        ds_load_b128 v[72:75], v183 offset:160
        ds_load_b128 v[76:79], v183 offset:8864
        ds_load_b128 v[80:83], v184 offset:160
        ds_load_b128 v[84:87], v185 offset:160
        ds_load_b128 v[88:91], v185 offset:8864
        ds_load_b128 v[92:95], v187 offset:27808
        s_wait_dscnt 0x0
        v_wmma_f32_16x16x16_f16 v[40:47], v[72:75], v[80:83], v[40:47]
        v_wmma_f32_16x16x16_f16 v[48:55], v[76:79], v[80:83], v[48:55]
        v_wmma_f32_16x16x16_f16 v[56:63], v[84:87], v[92:95], v[56:63]
        v_wmma_f32_16x16x16_f16 v[64:71], v[88:91], v[92:95], v[64:71]
        ds_load_b128 v[72:75], v183 offset:192
        ds_load_b128 v[76:79], v183 offset:8896
        ds_load_b128 v[80:83], v184 offset:192
        ds_load_b128 v[84:87], v185 offset:192
        ds_load_b128 v[88:91], v185 offset:8896
        ds_load_b128 v[92:95], v187 offset:27840
        s_wait_dscnt 0x0
        v_wmma_f32_16x16x16_f16 v[40:47], v[72:75], v[80:83], v[40:47]
        v_wmma_f32_16x16x16_f16 v[48:55], v[76:79], v[80:83], v[48:55]
        v_wmma_f32_16x16x16_f16 v[56:63], v[84:87], v[92:95], v[56:63]
        v_wmma_f32_16x16x16_f16 v[64:71], v[88:91], v[92:95], v[64:71]
        ds_load_b128 v[72:75], v183 offset:224
        ds_load_b128 v[76:79], v183 offset:8928
        ds_load_b128 v[80:83], v184 offset:224
        ds_load_b128 v[84:87], v185 offset:224
        ds_load_b128 v[88:91], v185 offset:8928
        ds_load_b128 v[92:95], v187 offset:27872
        s_wait_dscnt 0x0
        v_wmma_f32_16x16x16_f16 v[40:47], v[72:75], v[80:83], v[40:47]
        v_wmma_f32_16x16x16_f16 v[48:55], v[76:79], v[80:83], v[48:55]
        v_wmma_f32_16x16x16_f16 v[56:63], v[84:87], v[92:95], v[56:63]
        v_wmma_f32_16x16x16_f16 v[64:71], v[88:91], v[92:95], v[64:71]
        s_nop 7
        // the decay between the gram's two tokens, and its triangle
        s_lshl_b32 s48, s44, 4
        v_lshlrev_b32 v176, 3, v4
        s_wait_alu 0xfffe
        v_add_u32 v176, s48, v176
        s_lshl_b32 s49, s45, 4
        s_wait_alu 0xfffe
        v_add_u32 v177, s49, v3
        v_lshlrev_b32 v178, 2, v176
        ds_load_b128 v[208:211], v178 offset:49792
        ds_load_b128 v[212:215], v178 offset:49808
        v_lshlrev_b32 v179, 2, v177
        ds_load_b32 v216, v179 offset:49792
        s_wait_dscnt 0x0
        v_sub_f32 v217, v208, v216
        v_mul_f32 v217, 0x3fb8aa3b, v217
        v_exp_f32 v217, v217
        v_mul_f32 v40, v217, v40
        v_mul_f32 v48, v217, v48
        v_add_u32 v218, 0, v176
        v_cmp_lt_u32_e32 vcc_lo, v177, v218
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v40, 0, v40, vcc_lo
        v_cmp_le_u32_e32 vcc_lo, v177, v218
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v48, 0, v48, vcc_lo
        v_sub_f32 v217, v209, v216
        v_mul_f32 v217, 0x3fb8aa3b, v217
        v_exp_f32 v217, v217
        v_mul_f32 v41, v217, v41
        v_mul_f32 v49, v217, v49
        v_add_u32 v218, 1, v176
        v_cmp_lt_u32_e32 vcc_lo, v177, v218
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v41, 0, v41, vcc_lo
        v_cmp_le_u32_e32 vcc_lo, v177, v218
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v49, 0, v49, vcc_lo
        v_sub_f32 v217, v210, v216
        v_mul_f32 v217, 0x3fb8aa3b, v217
        v_exp_f32 v217, v217
        v_mul_f32 v42, v217, v42
        v_mul_f32 v50, v217, v50
        v_add_u32 v218, 2, v176
        v_cmp_lt_u32_e32 vcc_lo, v177, v218
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v42, 0, v42, vcc_lo
        v_cmp_le_u32_e32 vcc_lo, v177, v218
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v50, 0, v50, vcc_lo
        v_sub_f32 v217, v211, v216
        v_mul_f32 v217, 0x3fb8aa3b, v217
        v_exp_f32 v217, v217
        v_mul_f32 v43, v217, v43
        v_mul_f32 v51, v217, v51
        v_add_u32 v218, 3, v176
        v_cmp_lt_u32_e32 vcc_lo, v177, v218
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v43, 0, v43, vcc_lo
        v_cmp_le_u32_e32 vcc_lo, v177, v218
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v51, 0, v51, vcc_lo
        v_sub_f32 v217, v212, v216
        v_mul_f32 v217, 0x3fb8aa3b, v217
        v_exp_f32 v217, v217
        v_mul_f32 v44, v217, v44
        v_mul_f32 v52, v217, v52
        v_add_u32 v218, 4, v176
        v_cmp_lt_u32_e32 vcc_lo, v177, v218
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v44, 0, v44, vcc_lo
        v_cmp_le_u32_e32 vcc_lo, v177, v218
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v52, 0, v52, vcc_lo
        v_sub_f32 v217, v213, v216
        v_mul_f32 v217, 0x3fb8aa3b, v217
        v_exp_f32 v217, v217
        v_mul_f32 v45, v217, v45
        v_mul_f32 v53, v217, v53
        v_add_u32 v218, 5, v176
        v_cmp_lt_u32_e32 vcc_lo, v177, v218
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v45, 0, v45, vcc_lo
        v_cmp_le_u32_e32 vcc_lo, v177, v218
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v53, 0, v53, vcc_lo
        v_sub_f32 v217, v214, v216
        v_mul_f32 v217, 0x3fb8aa3b, v217
        v_exp_f32 v217, v217
        v_mul_f32 v46, v217, v46
        v_mul_f32 v54, v217, v54
        v_add_u32 v218, 6, v176
        v_cmp_lt_u32_e32 vcc_lo, v177, v218
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v46, 0, v46, vcc_lo
        v_cmp_le_u32_e32 vcc_lo, v177, v218
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v54, 0, v54, vcc_lo
        v_sub_f32 v217, v215, v216
        v_mul_f32 v217, 0x3fb8aa3b, v217
        v_exp_f32 v217, v217
        v_mul_f32 v47, v217, v47
        v_mul_f32 v55, v217, v55
        v_add_u32 v218, 7, v176
        v_cmp_lt_u32_e32 vcc_lo, v177, v218
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v47, 0, v47, vcc_lo
        v_cmp_le_u32_e32 vcc_lo, v177, v218
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v55, 0, v55, vcc_lo
        // L in single precision at LF[t][s], M in halves at MH[t][s]
        v_lshlrev_b32 v178, 7, v176
        v_add_u32 v178, v178, v179
        v_mul_u32_u24 v219, 80, v176
        v_lshlrev_b32 v220, 1, v177
        v_add_u32 v219, v219, v220
        ds_store_b32 v178, v40 offset:36352
        v_cvt_f16_f32 v223, v48
        ds_store_b16 v219, v223 offset:40448
        ds_store_b32 v178, v41 offset:36480
        v_cvt_f16_f32 v223, v49
        ds_store_b16 v219, v223 offset:40528
        ds_store_b32 v178, v42 offset:36608
        v_cvt_f16_f32 v223, v50
        ds_store_b16 v219, v223 offset:40608
        ds_store_b32 v178, v43 offset:36736
        v_cvt_f16_f32 v223, v51
        ds_store_b16 v219, v223 offset:40688
        ds_store_b32 v178, v44 offset:36864
        v_cvt_f16_f32 v223, v52
        ds_store_b16 v219, v223 offset:40768
        ds_store_b32 v178, v45 offset:36992
        v_cvt_f16_f32 v223, v53
        ds_store_b16 v219, v223 offset:40848
        ds_store_b32 v178, v46 offset:37120
        v_cvt_f16_f32 v223, v54
        ds_store_b16 v219, v223 offset:40928
        ds_store_b32 v178, v47 offset:37248
        v_cvt_f16_f32 v223, v55
        ds_store_b16 v219, v223 offset:41008
        // R = V - e^{c_t} (S K)_t into RF[t][v], and the output's e^{c_t} (S Q)_t kept
        s_lshl_b32 s48, s46, 4
        v_lshlrev_b32 v176, 3, v4
        s_wait_alu 0xfffe
        v_add_u32 v176, s48, v176
        s_lshl_b32 s49, s47, 4
        s_wait_alu 0xfffe
        v_add_u32 v177, s49, v3
        v_lshlrev_b32 v178, 2, v176
        ds_load_b128 v[208:211], v178 offset:49920
        ds_load_b128 v[212:215], v178 offset:49936
        s_wait_dscnt 0x0
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v178, 7, v176
        v_lshlrev_b32 v179, 2, v177
        v_add_u32 v178, v178, v179
        v_fma_f32 v160, -v208, v56, v160
        ds_store_b32 v178, v160 offset:43008
        v_mul_f32 v64, v208, v64
        v_fma_f32 v161, -v209, v57, v161
        ds_store_b32 v178, v161 offset:43136
        v_mul_f32 v65, v209, v65
        v_fma_f32 v162, -v210, v58, v162
        ds_store_b32 v178, v162 offset:43264
        v_mul_f32 v66, v210, v66
        v_fma_f32 v163, -v211, v59, v163
        ds_store_b32 v178, v163 offset:43392
        v_mul_f32 v67, v211, v67
        v_fma_f32 v164, -v212, v60, v164
        ds_store_b32 v178, v164 offset:43520
        v_mul_f32 v68, v212, v68
        v_fma_f32 v165, -v213, v61, v165
        ds_store_b32 v178, v165 offset:43648
        v_mul_f32 v69, v213, v69
        v_fma_f32 v166, -v214, v62, v166
        ds_store_b32 v178, v166 offset:43776
        v_mul_f32 v70, v214, v70
        v_fma_f32 v167, -v215, v63, v167
        ds_store_b32 v178, v167 offset:43904
        v_mul_f32 v71, v215, v71
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        // lane v: d_t = β_t (R_t - Σ_{s<t} L[t][s] d_s) for t = 0..31, the next row of L and
        // its strength in flight while this one is summed
        s_cmp_lg_u32 s40, 0
        s_cbranch_scc1 .Lsolved
        v_lshlrev_b32 v176, 2, v1
        v_mov_b32 v177, 0
        ds_load_b32 v189, v176 offset:43008
        ds_load_b32 v190, v176 offset:43136
        ds_load_b32 v191, v176 offset:43264
        ds_load_b32 v192, v176 offset:43392
        ds_load_b32 v193, v176 offset:43520
        ds_load_b32 v194, v176 offset:43648
        ds_load_b32 v195, v176 offset:43776
        ds_load_b32 v196, v176 offset:43904
        ds_load_b32 v197, v176 offset:44032
        ds_load_b32 v198, v176 offset:44160
        ds_load_b32 v199, v176 offset:44288
        ds_load_b32 v200, v176 offset:44416
        ds_load_b32 v201, v176 offset:44544
        ds_load_b32 v202, v176 offset:44672
        ds_load_b32 v203, v176 offset:44800
        ds_load_b32 v204, v176 offset:44928
        ds_load_b32 v205, v176 offset:45056
        ds_load_b32 v206, v176 offset:45184
        ds_load_b32 v207, v176 offset:45312
        ds_load_b32 v208, v176 offset:45440
        ds_load_b32 v209, v176 offset:45568
        ds_load_b32 v210, v176 offset:45696
        ds_load_b32 v211, v176 offset:45824
        ds_load_b32 v212, v176 offset:45952
        ds_load_b32 v213, v176 offset:46080
        ds_load_b32 v214, v176 offset:46208
        ds_load_b32 v215, v176 offset:46336
        ds_load_b32 v216, v176 offset:46464
        ds_load_b32 v217, v176 offset:46592
        ds_load_b32 v218, v176 offset:46720
        ds_load_b32 v219, v176 offset:46848
        ds_load_b32 v220, v176 offset:46976
        ds_load_b32 v221, v177 offset:50176
        ds_load_b128 v[224:227], v177 offset:36480
        ds_load_b32 v222, v177 offset:50180
        s_wait_dscnt 0x2
        v_mul_f32 v96, v221, v189
        ds_load_b128 v[128:131], v177 offset:36608
        ds_load_b32 v221, v177 offset:50184
        s_wait_dscnt 0x2
        v_fma_f32 v190, -v224, v96, v190
        v_mul_f32 v97, v222, v190
        ds_load_b128 v[224:227], v177 offset:36736
        ds_load_b32 v222, v177 offset:50188
        s_wait_dscnt 0x2
        v_fma_f32 v191, -v128, v96, v191
        v_fma_f32 v191, -v129, v97, v191
        v_mul_f32 v98, v221, v191
        ds_load_b128 v[128:131], v177 offset:36864
        ds_load_b32 v221, v177 offset:50192
        s_wait_dscnt 0x2
        v_fma_f32 v192, -v224, v96, v192
        v_fma_f32 v192, -v225, v97, v192
        v_fma_f32 v192, -v226, v98, v192
        v_mul_f32 v99, v222, v192
        ds_load_b128 v[224:227], v177 offset:36992
        ds_load_b128 v[228:231], v177 offset:37008
        ds_load_b32 v222, v177 offset:50196
        s_wait_dscnt 0x3
        v_fma_f32 v193, -v128, v96, v193
        v_fma_f32 v193, -v129, v97, v193
        v_fma_f32 v193, -v130, v98, v193
        v_fma_f32 v193, -v131, v99, v193
        v_mul_f32 v100, v221, v193
        ds_load_b128 v[128:131], v177 offset:37120
        ds_load_b128 v[132:135], v177 offset:37136
        ds_load_b32 v221, v177 offset:50200
        s_wait_dscnt 0x3
        v_fma_f32 v194, -v224, v96, v194
        v_fma_f32 v194, -v225, v97, v194
        v_fma_f32 v194, -v226, v98, v194
        v_fma_f32 v194, -v227, v99, v194
        v_fma_f32 v194, -v228, v100, v194
        v_mul_f32 v101, v222, v194
        ds_load_b128 v[224:227], v177 offset:37248
        ds_load_b128 v[228:231], v177 offset:37264
        ds_load_b32 v222, v177 offset:50204
        s_wait_dscnt 0x3
        v_fma_f32 v195, -v128, v96, v195
        v_fma_f32 v195, -v129, v97, v195
        v_fma_f32 v195, -v130, v98, v195
        v_fma_f32 v195, -v131, v99, v195
        v_fma_f32 v195, -v132, v100, v195
        v_fma_f32 v195, -v133, v101, v195
        v_mul_f32 v102, v221, v195
        ds_load_b128 v[128:131], v177 offset:37376
        ds_load_b128 v[132:135], v177 offset:37392
        ds_load_b32 v221, v177 offset:50208
        s_wait_dscnt 0x3
        v_fma_f32 v196, -v224, v96, v196
        v_fma_f32 v196, -v225, v97, v196
        v_fma_f32 v196, -v226, v98, v196
        v_fma_f32 v196, -v227, v99, v196
        v_fma_f32 v196, -v228, v100, v196
        v_fma_f32 v196, -v229, v101, v196
        v_fma_f32 v196, -v230, v102, v196
        v_mul_f32 v103, v222, v196
        ds_load_b128 v[224:227], v177 offset:37504
        ds_load_b128 v[228:231], v177 offset:37520
        ds_load_b128 v[232:235], v177 offset:37536
        ds_load_b32 v222, v177 offset:50212
        s_wait_dscnt 0x4
        v_fma_f32 v197, -v128, v96, v197
        v_fma_f32 v197, -v129, v97, v197
        v_fma_f32 v197, -v130, v98, v197
        v_fma_f32 v197, -v131, v99, v197
        v_fma_f32 v197, -v132, v100, v197
        v_fma_f32 v197, -v133, v101, v197
        v_fma_f32 v197, -v134, v102, v197
        v_fma_f32 v197, -v135, v103, v197
        v_mul_f32 v104, v221, v197
        ds_load_b128 v[128:131], v177 offset:37632
        ds_load_b128 v[132:135], v177 offset:37648
        ds_load_b128 v[136:139], v177 offset:37664
        ds_load_b32 v221, v177 offset:50216
        s_wait_dscnt 0x4
        v_fma_f32 v198, -v224, v96, v198
        v_fma_f32 v198, -v225, v97, v198
        v_fma_f32 v198, -v226, v98, v198
        v_fma_f32 v198, -v227, v99, v198
        v_fma_f32 v198, -v228, v100, v198
        v_fma_f32 v198, -v229, v101, v198
        v_fma_f32 v198, -v230, v102, v198
        v_fma_f32 v198, -v231, v103, v198
        v_fma_f32 v198, -v232, v104, v198
        v_mul_f32 v105, v222, v198
        ds_load_b128 v[224:227], v177 offset:37760
        ds_load_b128 v[228:231], v177 offset:37776
        ds_load_b128 v[232:235], v177 offset:37792
        ds_load_b32 v222, v177 offset:50220
        s_wait_dscnt 0x4
        v_fma_f32 v199, -v128, v96, v199
        v_fma_f32 v199, -v129, v97, v199
        v_fma_f32 v199, -v130, v98, v199
        v_fma_f32 v199, -v131, v99, v199
        v_fma_f32 v199, -v132, v100, v199
        v_fma_f32 v199, -v133, v101, v199
        v_fma_f32 v199, -v134, v102, v199
        v_fma_f32 v199, -v135, v103, v199
        v_fma_f32 v199, -v136, v104, v199
        v_fma_f32 v199, -v137, v105, v199
        v_mul_f32 v106, v221, v199
        ds_load_b128 v[128:131], v177 offset:37888
        ds_load_b128 v[132:135], v177 offset:37904
        ds_load_b128 v[136:139], v177 offset:37920
        ds_load_b32 v221, v177 offset:50224
        s_wait_dscnt 0x4
        v_fma_f32 v200, -v224, v96, v200
        v_fma_f32 v200, -v225, v97, v200
        v_fma_f32 v200, -v226, v98, v200
        v_fma_f32 v200, -v227, v99, v200
        v_fma_f32 v200, -v228, v100, v200
        v_fma_f32 v200, -v229, v101, v200
        v_fma_f32 v200, -v230, v102, v200
        v_fma_f32 v200, -v231, v103, v200
        v_fma_f32 v200, -v232, v104, v200
        v_fma_f32 v200, -v233, v105, v200
        v_fma_f32 v200, -v234, v106, v200
        v_mul_f32 v107, v222, v200
        ds_load_b128 v[224:227], v177 offset:38016
        ds_load_b128 v[228:231], v177 offset:38032
        ds_load_b128 v[232:235], v177 offset:38048
        ds_load_b128 v[236:239], v177 offset:38064
        ds_load_b32 v222, v177 offset:50228
        s_wait_dscnt 0x5
        v_fma_f32 v201, -v128, v96, v201
        v_fma_f32 v201, -v129, v97, v201
        v_fma_f32 v201, -v130, v98, v201
        v_fma_f32 v201, -v131, v99, v201
        v_fma_f32 v201, -v132, v100, v201
        v_fma_f32 v201, -v133, v101, v201
        v_fma_f32 v201, -v134, v102, v201
        v_fma_f32 v201, -v135, v103, v201
        v_fma_f32 v201, -v136, v104, v201
        v_fma_f32 v201, -v137, v105, v201
        v_fma_f32 v201, -v138, v106, v201
        v_fma_f32 v201, -v139, v107, v201
        v_mul_f32 v108, v221, v201
        ds_load_b128 v[128:131], v177 offset:38144
        ds_load_b128 v[132:135], v177 offset:38160
        ds_load_b128 v[136:139], v177 offset:38176
        ds_load_b128 v[140:143], v177 offset:38192
        ds_load_b32 v221, v177 offset:50232
        s_wait_dscnt 0x5
        v_fma_f32 v202, -v224, v96, v202
        v_fma_f32 v202, -v225, v97, v202
        v_fma_f32 v202, -v226, v98, v202
        v_fma_f32 v202, -v227, v99, v202
        v_fma_f32 v202, -v228, v100, v202
        v_fma_f32 v202, -v229, v101, v202
        v_fma_f32 v202, -v230, v102, v202
        v_fma_f32 v202, -v231, v103, v202
        v_fma_f32 v202, -v232, v104, v202
        v_fma_f32 v202, -v233, v105, v202
        v_fma_f32 v202, -v234, v106, v202
        v_fma_f32 v202, -v235, v107, v202
        v_fma_f32 v202, -v236, v108, v202
        v_mul_f32 v109, v222, v202
        ds_load_b128 v[224:227], v177 offset:38272
        ds_load_b128 v[228:231], v177 offset:38288
        ds_load_b128 v[232:235], v177 offset:38304
        ds_load_b128 v[236:239], v177 offset:38320
        ds_load_b32 v222, v177 offset:50236
        s_wait_dscnt 0x5
        v_fma_f32 v203, -v128, v96, v203
        v_fma_f32 v203, -v129, v97, v203
        v_fma_f32 v203, -v130, v98, v203
        v_fma_f32 v203, -v131, v99, v203
        v_fma_f32 v203, -v132, v100, v203
        v_fma_f32 v203, -v133, v101, v203
        v_fma_f32 v203, -v134, v102, v203
        v_fma_f32 v203, -v135, v103, v203
        v_fma_f32 v203, -v136, v104, v203
        v_fma_f32 v203, -v137, v105, v203
        v_fma_f32 v203, -v138, v106, v203
        v_fma_f32 v203, -v139, v107, v203
        v_fma_f32 v203, -v140, v108, v203
        v_fma_f32 v203, -v141, v109, v203
        v_mul_f32 v110, v221, v203
        ds_load_b128 v[128:131], v177 offset:38400
        ds_load_b128 v[132:135], v177 offset:38416
        ds_load_b128 v[136:139], v177 offset:38432
        ds_load_b128 v[140:143], v177 offset:38448
        ds_load_b32 v221, v177 offset:50240
        s_wait_dscnt 0x5
        v_fma_f32 v204, -v224, v96, v204
        v_fma_f32 v204, -v225, v97, v204
        v_fma_f32 v204, -v226, v98, v204
        v_fma_f32 v204, -v227, v99, v204
        v_fma_f32 v204, -v228, v100, v204
        v_fma_f32 v204, -v229, v101, v204
        v_fma_f32 v204, -v230, v102, v204
        v_fma_f32 v204, -v231, v103, v204
        v_fma_f32 v204, -v232, v104, v204
        v_fma_f32 v204, -v233, v105, v204
        v_fma_f32 v204, -v234, v106, v204
        v_fma_f32 v204, -v235, v107, v204
        v_fma_f32 v204, -v236, v108, v204
        v_fma_f32 v204, -v237, v109, v204
        v_fma_f32 v204, -v238, v110, v204
        v_mul_f32 v111, v222, v204
        ds_load_b128 v[224:227], v177 offset:38528
        ds_load_b128 v[228:231], v177 offset:38544
        ds_load_b128 v[232:235], v177 offset:38560
        ds_load_b128 v[236:239], v177 offset:38576
        ds_load_b128 v[240:243], v177 offset:38592
        ds_load_b32 v222, v177 offset:50244
        s_wait_dscnt 0x6
        v_fma_f32 v205, -v128, v96, v205
        v_fma_f32 v205, -v129, v97, v205
        v_fma_f32 v205, -v130, v98, v205
        v_fma_f32 v205, -v131, v99, v205
        v_fma_f32 v205, -v132, v100, v205
        v_fma_f32 v205, -v133, v101, v205
        v_fma_f32 v205, -v134, v102, v205
        v_fma_f32 v205, -v135, v103, v205
        v_fma_f32 v205, -v136, v104, v205
        v_fma_f32 v205, -v137, v105, v205
        v_fma_f32 v205, -v138, v106, v205
        v_fma_f32 v205, -v139, v107, v205
        v_fma_f32 v205, -v140, v108, v205
        v_fma_f32 v205, -v141, v109, v205
        v_fma_f32 v205, -v142, v110, v205
        v_fma_f32 v205, -v143, v111, v205
        v_mul_f32 v112, v221, v205
        ds_load_b128 v[128:131], v177 offset:38656
        ds_load_b128 v[132:135], v177 offset:38672
        ds_load_b128 v[136:139], v177 offset:38688
        ds_load_b128 v[140:143], v177 offset:38704
        ds_load_b128 v[144:147], v177 offset:38720
        ds_load_b32 v221, v177 offset:50248
        s_wait_dscnt 0x6
        v_fma_f32 v206, -v224, v96, v206
        v_fma_f32 v206, -v225, v97, v206
        v_fma_f32 v206, -v226, v98, v206
        v_fma_f32 v206, -v227, v99, v206
        v_fma_f32 v206, -v228, v100, v206
        v_fma_f32 v206, -v229, v101, v206
        v_fma_f32 v206, -v230, v102, v206
        v_fma_f32 v206, -v231, v103, v206
        v_fma_f32 v206, -v232, v104, v206
        v_fma_f32 v206, -v233, v105, v206
        v_fma_f32 v206, -v234, v106, v206
        v_fma_f32 v206, -v235, v107, v206
        v_fma_f32 v206, -v236, v108, v206
        v_fma_f32 v206, -v237, v109, v206
        v_fma_f32 v206, -v238, v110, v206
        v_fma_f32 v206, -v239, v111, v206
        v_fma_f32 v206, -v240, v112, v206
        v_mul_f32 v113, v222, v206
        ds_load_b128 v[224:227], v177 offset:38784
        ds_load_b128 v[228:231], v177 offset:38800
        ds_load_b128 v[232:235], v177 offset:38816
        ds_load_b128 v[236:239], v177 offset:38832
        ds_load_b128 v[240:243], v177 offset:38848
        ds_load_b32 v222, v177 offset:50252
        s_wait_dscnt 0x6
        v_fma_f32 v207, -v128, v96, v207
        v_fma_f32 v207, -v129, v97, v207
        v_fma_f32 v207, -v130, v98, v207
        v_fma_f32 v207, -v131, v99, v207
        v_fma_f32 v207, -v132, v100, v207
        v_fma_f32 v207, -v133, v101, v207
        v_fma_f32 v207, -v134, v102, v207
        v_fma_f32 v207, -v135, v103, v207
        v_fma_f32 v207, -v136, v104, v207
        v_fma_f32 v207, -v137, v105, v207
        v_fma_f32 v207, -v138, v106, v207
        v_fma_f32 v207, -v139, v107, v207
        v_fma_f32 v207, -v140, v108, v207
        v_fma_f32 v207, -v141, v109, v207
        v_fma_f32 v207, -v142, v110, v207
        v_fma_f32 v207, -v143, v111, v207
        v_fma_f32 v207, -v144, v112, v207
        v_fma_f32 v207, -v145, v113, v207
        v_mul_f32 v114, v221, v207
        ds_load_b128 v[128:131], v177 offset:38912
        ds_load_b128 v[132:135], v177 offset:38928
        ds_load_b128 v[136:139], v177 offset:38944
        ds_load_b128 v[140:143], v177 offset:38960
        ds_load_b128 v[144:147], v177 offset:38976
        ds_load_b32 v221, v177 offset:50256
        s_wait_dscnt 0x6
        v_fma_f32 v208, -v224, v96, v208
        v_fma_f32 v208, -v225, v97, v208
        v_fma_f32 v208, -v226, v98, v208
        v_fma_f32 v208, -v227, v99, v208
        v_fma_f32 v208, -v228, v100, v208
        v_fma_f32 v208, -v229, v101, v208
        v_fma_f32 v208, -v230, v102, v208
        v_fma_f32 v208, -v231, v103, v208
        v_fma_f32 v208, -v232, v104, v208
        v_fma_f32 v208, -v233, v105, v208
        v_fma_f32 v208, -v234, v106, v208
        v_fma_f32 v208, -v235, v107, v208
        v_fma_f32 v208, -v236, v108, v208
        v_fma_f32 v208, -v237, v109, v208
        v_fma_f32 v208, -v238, v110, v208
        v_fma_f32 v208, -v239, v111, v208
        v_fma_f32 v208, -v240, v112, v208
        v_fma_f32 v208, -v241, v113, v208
        v_fma_f32 v208, -v242, v114, v208
        v_mul_f32 v115, v222, v208
        ds_load_b128 v[224:227], v177 offset:39040
        ds_load_b128 v[228:231], v177 offset:39056
        ds_load_b128 v[232:235], v177 offset:39072
        ds_load_b128 v[236:239], v177 offset:39088
        ds_load_b128 v[240:243], v177 offset:39104
        ds_load_b128 v[244:247], v177 offset:39120
        ds_load_b32 v222, v177 offset:50260
        s_wait_dscnt 0x7
        v_fma_f32 v209, -v128, v96, v209
        v_fma_f32 v209, -v129, v97, v209
        v_fma_f32 v209, -v130, v98, v209
        v_fma_f32 v209, -v131, v99, v209
        v_fma_f32 v209, -v132, v100, v209
        v_fma_f32 v209, -v133, v101, v209
        v_fma_f32 v209, -v134, v102, v209
        v_fma_f32 v209, -v135, v103, v209
        v_fma_f32 v209, -v136, v104, v209
        v_fma_f32 v209, -v137, v105, v209
        v_fma_f32 v209, -v138, v106, v209
        v_fma_f32 v209, -v139, v107, v209
        v_fma_f32 v209, -v140, v108, v209
        v_fma_f32 v209, -v141, v109, v209
        v_fma_f32 v209, -v142, v110, v209
        v_fma_f32 v209, -v143, v111, v209
        v_fma_f32 v209, -v144, v112, v209
        v_fma_f32 v209, -v145, v113, v209
        v_fma_f32 v209, -v146, v114, v209
        v_fma_f32 v209, -v147, v115, v209
        v_mul_f32 v116, v221, v209
        ds_load_b128 v[128:131], v177 offset:39168
        ds_load_b128 v[132:135], v177 offset:39184
        ds_load_b128 v[136:139], v177 offset:39200
        ds_load_b128 v[140:143], v177 offset:39216
        ds_load_b128 v[144:147], v177 offset:39232
        ds_load_b128 v[148:151], v177 offset:39248
        ds_load_b32 v221, v177 offset:50264
        s_wait_dscnt 0x7
        v_fma_f32 v210, -v224, v96, v210
        v_fma_f32 v210, -v225, v97, v210
        v_fma_f32 v210, -v226, v98, v210
        v_fma_f32 v210, -v227, v99, v210
        v_fma_f32 v210, -v228, v100, v210
        v_fma_f32 v210, -v229, v101, v210
        v_fma_f32 v210, -v230, v102, v210
        v_fma_f32 v210, -v231, v103, v210
        v_fma_f32 v210, -v232, v104, v210
        v_fma_f32 v210, -v233, v105, v210
        v_fma_f32 v210, -v234, v106, v210
        v_fma_f32 v210, -v235, v107, v210
        v_fma_f32 v210, -v236, v108, v210
        v_fma_f32 v210, -v237, v109, v210
        v_fma_f32 v210, -v238, v110, v210
        v_fma_f32 v210, -v239, v111, v210
        v_fma_f32 v210, -v240, v112, v210
        v_fma_f32 v210, -v241, v113, v210
        v_fma_f32 v210, -v242, v114, v210
        v_fma_f32 v210, -v243, v115, v210
        v_fma_f32 v210, -v244, v116, v210
        v_mul_f32 v117, v222, v210
        ds_load_b128 v[224:227], v177 offset:39296
        ds_load_b128 v[228:231], v177 offset:39312
        ds_load_b128 v[232:235], v177 offset:39328
        ds_load_b128 v[236:239], v177 offset:39344
        ds_load_b128 v[240:243], v177 offset:39360
        ds_load_b128 v[244:247], v177 offset:39376
        ds_load_b32 v222, v177 offset:50268
        s_wait_dscnt 0x7
        v_fma_f32 v211, -v128, v96, v211
        v_fma_f32 v211, -v129, v97, v211
        v_fma_f32 v211, -v130, v98, v211
        v_fma_f32 v211, -v131, v99, v211
        v_fma_f32 v211, -v132, v100, v211
        v_fma_f32 v211, -v133, v101, v211
        v_fma_f32 v211, -v134, v102, v211
        v_fma_f32 v211, -v135, v103, v211
        v_fma_f32 v211, -v136, v104, v211
        v_fma_f32 v211, -v137, v105, v211
        v_fma_f32 v211, -v138, v106, v211
        v_fma_f32 v211, -v139, v107, v211
        v_fma_f32 v211, -v140, v108, v211
        v_fma_f32 v211, -v141, v109, v211
        v_fma_f32 v211, -v142, v110, v211
        v_fma_f32 v211, -v143, v111, v211
        v_fma_f32 v211, -v144, v112, v211
        v_fma_f32 v211, -v145, v113, v211
        v_fma_f32 v211, -v146, v114, v211
        v_fma_f32 v211, -v147, v115, v211
        v_fma_f32 v211, -v148, v116, v211
        v_fma_f32 v211, -v149, v117, v211
        v_mul_f32 v118, v221, v211
        ds_load_b128 v[128:131], v177 offset:39424
        ds_load_b128 v[132:135], v177 offset:39440
        ds_load_b128 v[136:139], v177 offset:39456
        ds_load_b128 v[140:143], v177 offset:39472
        ds_load_b128 v[144:147], v177 offset:39488
        ds_load_b128 v[148:151], v177 offset:39504
        ds_load_b32 v221, v177 offset:50272
        s_wait_dscnt 0x7
        v_fma_f32 v212, -v224, v96, v212
        v_fma_f32 v212, -v225, v97, v212
        v_fma_f32 v212, -v226, v98, v212
        v_fma_f32 v212, -v227, v99, v212
        v_fma_f32 v212, -v228, v100, v212
        v_fma_f32 v212, -v229, v101, v212
        v_fma_f32 v212, -v230, v102, v212
        v_fma_f32 v212, -v231, v103, v212
        v_fma_f32 v212, -v232, v104, v212
        v_fma_f32 v212, -v233, v105, v212
        v_fma_f32 v212, -v234, v106, v212
        v_fma_f32 v212, -v235, v107, v212
        v_fma_f32 v212, -v236, v108, v212
        v_fma_f32 v212, -v237, v109, v212
        v_fma_f32 v212, -v238, v110, v212
        v_fma_f32 v212, -v239, v111, v212
        v_fma_f32 v212, -v240, v112, v212
        v_fma_f32 v212, -v241, v113, v212
        v_fma_f32 v212, -v242, v114, v212
        v_fma_f32 v212, -v243, v115, v212
        v_fma_f32 v212, -v244, v116, v212
        v_fma_f32 v212, -v245, v117, v212
        v_fma_f32 v212, -v246, v118, v212
        v_mul_f32 v119, v222, v212
        ds_load_b128 v[224:227], v177 offset:39552
        ds_load_b128 v[228:231], v177 offset:39568
        ds_load_b128 v[232:235], v177 offset:39584
        ds_load_b128 v[236:239], v177 offset:39600
        ds_load_b128 v[240:243], v177 offset:39616
        ds_load_b128 v[244:247], v177 offset:39632
        ds_load_b128 v[248:251], v177 offset:39648
        ds_load_b32 v222, v177 offset:50276
        s_wait_dscnt 0x8
        v_fma_f32 v213, -v128, v96, v213
        v_fma_f32 v213, -v129, v97, v213
        v_fma_f32 v213, -v130, v98, v213
        v_fma_f32 v213, -v131, v99, v213
        v_fma_f32 v213, -v132, v100, v213
        v_fma_f32 v213, -v133, v101, v213
        v_fma_f32 v213, -v134, v102, v213
        v_fma_f32 v213, -v135, v103, v213
        v_fma_f32 v213, -v136, v104, v213
        v_fma_f32 v213, -v137, v105, v213
        v_fma_f32 v213, -v138, v106, v213
        v_fma_f32 v213, -v139, v107, v213
        v_fma_f32 v213, -v140, v108, v213
        v_fma_f32 v213, -v141, v109, v213
        v_fma_f32 v213, -v142, v110, v213
        v_fma_f32 v213, -v143, v111, v213
        v_fma_f32 v213, -v144, v112, v213
        v_fma_f32 v213, -v145, v113, v213
        v_fma_f32 v213, -v146, v114, v213
        v_fma_f32 v213, -v147, v115, v213
        v_fma_f32 v213, -v148, v116, v213
        v_fma_f32 v213, -v149, v117, v213
        v_fma_f32 v213, -v150, v118, v213
        v_fma_f32 v213, -v151, v119, v213
        v_mul_f32 v120, v221, v213
        ds_load_b128 v[128:131], v177 offset:39680
        ds_load_b128 v[132:135], v177 offset:39696
        ds_load_b128 v[136:139], v177 offset:39712
        ds_load_b128 v[140:143], v177 offset:39728
        ds_load_b128 v[144:147], v177 offset:39744
        ds_load_b128 v[148:151], v177 offset:39760
        ds_load_b128 v[152:155], v177 offset:39776
        ds_load_b32 v221, v177 offset:50280
        s_wait_dscnt 0x8
        v_fma_f32 v214, -v224, v96, v214
        v_fma_f32 v214, -v225, v97, v214
        v_fma_f32 v214, -v226, v98, v214
        v_fma_f32 v214, -v227, v99, v214
        v_fma_f32 v214, -v228, v100, v214
        v_fma_f32 v214, -v229, v101, v214
        v_fma_f32 v214, -v230, v102, v214
        v_fma_f32 v214, -v231, v103, v214
        v_fma_f32 v214, -v232, v104, v214
        v_fma_f32 v214, -v233, v105, v214
        v_fma_f32 v214, -v234, v106, v214
        v_fma_f32 v214, -v235, v107, v214
        v_fma_f32 v214, -v236, v108, v214
        v_fma_f32 v214, -v237, v109, v214
        v_fma_f32 v214, -v238, v110, v214
        v_fma_f32 v214, -v239, v111, v214
        v_fma_f32 v214, -v240, v112, v214
        v_fma_f32 v214, -v241, v113, v214
        v_fma_f32 v214, -v242, v114, v214
        v_fma_f32 v214, -v243, v115, v214
        v_fma_f32 v214, -v244, v116, v214
        v_fma_f32 v214, -v245, v117, v214
        v_fma_f32 v214, -v246, v118, v214
        v_fma_f32 v214, -v247, v119, v214
        v_fma_f32 v214, -v248, v120, v214
        v_mul_f32 v121, v222, v214
        ds_load_b128 v[224:227], v177 offset:39808
        ds_load_b128 v[228:231], v177 offset:39824
        ds_load_b128 v[232:235], v177 offset:39840
        ds_load_b128 v[236:239], v177 offset:39856
        ds_load_b128 v[240:243], v177 offset:39872
        ds_load_b128 v[244:247], v177 offset:39888
        ds_load_b128 v[248:251], v177 offset:39904
        ds_load_b32 v222, v177 offset:50284
        s_wait_dscnt 0x8
        v_fma_f32 v215, -v128, v96, v215
        v_fma_f32 v215, -v129, v97, v215
        v_fma_f32 v215, -v130, v98, v215
        v_fma_f32 v215, -v131, v99, v215
        v_fma_f32 v215, -v132, v100, v215
        v_fma_f32 v215, -v133, v101, v215
        v_fma_f32 v215, -v134, v102, v215
        v_fma_f32 v215, -v135, v103, v215
        v_fma_f32 v215, -v136, v104, v215
        v_fma_f32 v215, -v137, v105, v215
        v_fma_f32 v215, -v138, v106, v215
        v_fma_f32 v215, -v139, v107, v215
        v_fma_f32 v215, -v140, v108, v215
        v_fma_f32 v215, -v141, v109, v215
        v_fma_f32 v215, -v142, v110, v215
        v_fma_f32 v215, -v143, v111, v215
        v_fma_f32 v215, -v144, v112, v215
        v_fma_f32 v215, -v145, v113, v215
        v_fma_f32 v215, -v146, v114, v215
        v_fma_f32 v215, -v147, v115, v215
        v_fma_f32 v215, -v148, v116, v215
        v_fma_f32 v215, -v149, v117, v215
        v_fma_f32 v215, -v150, v118, v215
        v_fma_f32 v215, -v151, v119, v215
        v_fma_f32 v215, -v152, v120, v215
        v_fma_f32 v215, -v153, v121, v215
        v_mul_f32 v122, v221, v215
        ds_load_b128 v[128:131], v177 offset:39936
        ds_load_b128 v[132:135], v177 offset:39952
        ds_load_b128 v[136:139], v177 offset:39968
        ds_load_b128 v[140:143], v177 offset:39984
        ds_load_b128 v[144:147], v177 offset:40000
        ds_load_b128 v[148:151], v177 offset:40016
        ds_load_b128 v[152:155], v177 offset:40032
        ds_load_b32 v221, v177 offset:50288
        s_wait_dscnt 0x8
        v_fma_f32 v216, -v224, v96, v216
        v_fma_f32 v216, -v225, v97, v216
        v_fma_f32 v216, -v226, v98, v216
        v_fma_f32 v216, -v227, v99, v216
        v_fma_f32 v216, -v228, v100, v216
        v_fma_f32 v216, -v229, v101, v216
        v_fma_f32 v216, -v230, v102, v216
        v_fma_f32 v216, -v231, v103, v216
        v_fma_f32 v216, -v232, v104, v216
        v_fma_f32 v216, -v233, v105, v216
        v_fma_f32 v216, -v234, v106, v216
        v_fma_f32 v216, -v235, v107, v216
        v_fma_f32 v216, -v236, v108, v216
        v_fma_f32 v216, -v237, v109, v216
        v_fma_f32 v216, -v238, v110, v216
        v_fma_f32 v216, -v239, v111, v216
        v_fma_f32 v216, -v240, v112, v216
        v_fma_f32 v216, -v241, v113, v216
        v_fma_f32 v216, -v242, v114, v216
        v_fma_f32 v216, -v243, v115, v216
        v_fma_f32 v216, -v244, v116, v216
        v_fma_f32 v216, -v245, v117, v216
        v_fma_f32 v216, -v246, v118, v216
        v_fma_f32 v216, -v247, v119, v216
        v_fma_f32 v216, -v248, v120, v216
        v_fma_f32 v216, -v249, v121, v216
        v_fma_f32 v216, -v250, v122, v216
        v_mul_f32 v123, v222, v216
        ds_load_b128 v[224:227], v177 offset:40064
        ds_load_b128 v[228:231], v177 offset:40080
        ds_load_b128 v[232:235], v177 offset:40096
        ds_load_b128 v[236:239], v177 offset:40112
        ds_load_b128 v[240:243], v177 offset:40128
        ds_load_b128 v[244:247], v177 offset:40144
        ds_load_b128 v[248:251], v177 offset:40160
        ds_load_b128 v[252:255], v177 offset:40176
        ds_load_b32 v222, v177 offset:50292
        s_wait_dscnt 0x9
        v_fma_f32 v217, -v128, v96, v217
        v_fma_f32 v217, -v129, v97, v217
        v_fma_f32 v217, -v130, v98, v217
        v_fma_f32 v217, -v131, v99, v217
        v_fma_f32 v217, -v132, v100, v217
        v_fma_f32 v217, -v133, v101, v217
        v_fma_f32 v217, -v134, v102, v217
        v_fma_f32 v217, -v135, v103, v217
        v_fma_f32 v217, -v136, v104, v217
        v_fma_f32 v217, -v137, v105, v217
        v_fma_f32 v217, -v138, v106, v217
        v_fma_f32 v217, -v139, v107, v217
        v_fma_f32 v217, -v140, v108, v217
        v_fma_f32 v217, -v141, v109, v217
        v_fma_f32 v217, -v142, v110, v217
        v_fma_f32 v217, -v143, v111, v217
        v_fma_f32 v217, -v144, v112, v217
        v_fma_f32 v217, -v145, v113, v217
        v_fma_f32 v217, -v146, v114, v217
        v_fma_f32 v217, -v147, v115, v217
        v_fma_f32 v217, -v148, v116, v217
        v_fma_f32 v217, -v149, v117, v217
        v_fma_f32 v217, -v150, v118, v217
        v_fma_f32 v217, -v151, v119, v217
        v_fma_f32 v217, -v152, v120, v217
        v_fma_f32 v217, -v153, v121, v217
        v_fma_f32 v217, -v154, v122, v217
        v_fma_f32 v217, -v155, v123, v217
        v_mul_f32 v124, v221, v217
        ds_load_b128 v[128:131], v177 offset:40192
        ds_load_b128 v[132:135], v177 offset:40208
        ds_load_b128 v[136:139], v177 offset:40224
        ds_load_b128 v[140:143], v177 offset:40240
        ds_load_b128 v[144:147], v177 offset:40256
        ds_load_b128 v[148:151], v177 offset:40272
        ds_load_b128 v[152:155], v177 offset:40288
        ds_load_b128 v[156:159], v177 offset:40304
        ds_load_b32 v221, v177 offset:50296
        s_wait_dscnt 0x9
        v_fma_f32 v218, -v224, v96, v218
        v_fma_f32 v218, -v225, v97, v218
        v_fma_f32 v218, -v226, v98, v218
        v_fma_f32 v218, -v227, v99, v218
        v_fma_f32 v218, -v228, v100, v218
        v_fma_f32 v218, -v229, v101, v218
        v_fma_f32 v218, -v230, v102, v218
        v_fma_f32 v218, -v231, v103, v218
        v_fma_f32 v218, -v232, v104, v218
        v_fma_f32 v218, -v233, v105, v218
        v_fma_f32 v218, -v234, v106, v218
        v_fma_f32 v218, -v235, v107, v218
        v_fma_f32 v218, -v236, v108, v218
        v_fma_f32 v218, -v237, v109, v218
        v_fma_f32 v218, -v238, v110, v218
        v_fma_f32 v218, -v239, v111, v218
        v_fma_f32 v218, -v240, v112, v218
        v_fma_f32 v218, -v241, v113, v218
        v_fma_f32 v218, -v242, v114, v218
        v_fma_f32 v218, -v243, v115, v218
        v_fma_f32 v218, -v244, v116, v218
        v_fma_f32 v218, -v245, v117, v218
        v_fma_f32 v218, -v246, v118, v218
        v_fma_f32 v218, -v247, v119, v218
        v_fma_f32 v218, -v248, v120, v218
        v_fma_f32 v218, -v249, v121, v218
        v_fma_f32 v218, -v250, v122, v218
        v_fma_f32 v218, -v251, v123, v218
        v_fma_f32 v218, -v252, v124, v218
        v_mul_f32 v125, v222, v218
        ds_load_b128 v[224:227], v177 offset:40320
        ds_load_b128 v[228:231], v177 offset:40336
        ds_load_b128 v[232:235], v177 offset:40352
        ds_load_b128 v[236:239], v177 offset:40368
        ds_load_b128 v[240:243], v177 offset:40384
        ds_load_b128 v[244:247], v177 offset:40400
        ds_load_b128 v[248:251], v177 offset:40416
        ds_load_b128 v[252:255], v177 offset:40432
        ds_load_b32 v222, v177 offset:50300
        s_wait_dscnt 0x9
        v_fma_f32 v219, -v128, v96, v219
        v_fma_f32 v219, -v129, v97, v219
        v_fma_f32 v219, -v130, v98, v219
        v_fma_f32 v219, -v131, v99, v219
        v_fma_f32 v219, -v132, v100, v219
        v_fma_f32 v219, -v133, v101, v219
        v_fma_f32 v219, -v134, v102, v219
        v_fma_f32 v219, -v135, v103, v219
        v_fma_f32 v219, -v136, v104, v219
        v_fma_f32 v219, -v137, v105, v219
        v_fma_f32 v219, -v138, v106, v219
        v_fma_f32 v219, -v139, v107, v219
        v_fma_f32 v219, -v140, v108, v219
        v_fma_f32 v219, -v141, v109, v219
        v_fma_f32 v219, -v142, v110, v219
        v_fma_f32 v219, -v143, v111, v219
        v_fma_f32 v219, -v144, v112, v219
        v_fma_f32 v219, -v145, v113, v219
        v_fma_f32 v219, -v146, v114, v219
        v_fma_f32 v219, -v147, v115, v219
        v_fma_f32 v219, -v148, v116, v219
        v_fma_f32 v219, -v149, v117, v219
        v_fma_f32 v219, -v150, v118, v219
        v_fma_f32 v219, -v151, v119, v219
        v_fma_f32 v219, -v152, v120, v219
        v_fma_f32 v219, -v153, v121, v219
        v_fma_f32 v219, -v154, v122, v219
        v_fma_f32 v219, -v155, v123, v219
        v_fma_f32 v219, -v156, v124, v219
        v_fma_f32 v219, -v157, v125, v219
        v_mul_f32 v126, v221, v219
        s_wait_dscnt 0x0
        v_fma_f32 v220, -v224, v96, v220
        v_fma_f32 v220, -v225, v97, v220
        v_fma_f32 v220, -v226, v98, v220
        v_fma_f32 v220, -v227, v99, v220
        v_fma_f32 v220, -v228, v100, v220
        v_fma_f32 v220, -v229, v101, v220
        v_fma_f32 v220, -v230, v102, v220
        v_fma_f32 v220, -v231, v103, v220
        v_fma_f32 v220, -v232, v104, v220
        v_fma_f32 v220, -v233, v105, v220
        v_fma_f32 v220, -v234, v106, v220
        v_fma_f32 v220, -v235, v107, v220
        v_fma_f32 v220, -v236, v108, v220
        v_fma_f32 v220, -v237, v109, v220
        v_fma_f32 v220, -v238, v110, v220
        v_fma_f32 v220, -v239, v111, v220
        v_fma_f32 v220, -v240, v112, v220
        v_fma_f32 v220, -v241, v113, v220
        v_fma_f32 v220, -v242, v114, v220
        v_fma_f32 v220, -v243, v115, v220
        v_fma_f32 v220, -v244, v116, v220
        v_fma_f32 v220, -v245, v117, v220
        v_fma_f32 v220, -v246, v118, v220
        v_fma_f32 v220, -v247, v119, v220
        v_fma_f32 v220, -v248, v120, v220
        v_fma_f32 v220, -v249, v121, v220
        v_fma_f32 v220, -v250, v122, v220
        v_fma_f32 v220, -v251, v123, v220
        v_fma_f32 v220, -v252, v124, v220
        v_fma_f32 v220, -v253, v125, v220
        v_fma_f32 v220, -v254, v126, v220
        v_mul_f32 v127, v222, v220
        // the corrections as halves, DT[v][t]
        v_mul_u32_u24 v176, 80, v1
        v_cvt_f16_f32 v202, v96
        v_cvt_f16_f32 v203, v97
        v_pack_b32_f16 v204, v202, v203
        v_cvt_f16_f32 v202, v98
        v_cvt_f16_f32 v203, v99
        v_pack_b32_f16 v205, v202, v203
        v_cvt_f16_f32 v202, v100
        v_cvt_f16_f32 v203, v101
        v_pack_b32_f16 v206, v202, v203
        v_cvt_f16_f32 v202, v102
        v_cvt_f16_f32 v203, v103
        v_pack_b32_f16 v207, v202, v203
        ds_store_b128 v176, v[204:207] offset:47104
        v_cvt_f16_f32 v202, v104
        v_cvt_f16_f32 v203, v105
        v_pack_b32_f16 v204, v202, v203
        v_cvt_f16_f32 v202, v106
        v_cvt_f16_f32 v203, v107
        v_pack_b32_f16 v205, v202, v203
        v_cvt_f16_f32 v202, v108
        v_cvt_f16_f32 v203, v109
        v_pack_b32_f16 v206, v202, v203
        v_cvt_f16_f32 v202, v110
        v_cvt_f16_f32 v203, v111
        v_pack_b32_f16 v207, v202, v203
        ds_store_b128 v176, v[204:207] offset:47120
        v_cvt_f16_f32 v202, v112
        v_cvt_f16_f32 v203, v113
        v_pack_b32_f16 v204, v202, v203
        v_cvt_f16_f32 v202, v114
        v_cvt_f16_f32 v203, v115
        v_pack_b32_f16 v205, v202, v203
        v_cvt_f16_f32 v202, v116
        v_cvt_f16_f32 v203, v117
        v_pack_b32_f16 v206, v202, v203
        v_cvt_f16_f32 v202, v118
        v_cvt_f16_f32 v203, v119
        v_pack_b32_f16 v207, v202, v203
        ds_store_b128 v176, v[204:207] offset:47136
        v_cvt_f16_f32 v202, v120
        v_cvt_f16_f32 v203, v121
        v_pack_b32_f16 v204, v202, v203
        v_cvt_f16_f32 v202, v122
        v_cvt_f16_f32 v203, v123
        v_pack_b32_f16 v205, v202, v203
        v_cvt_f16_f32 v202, v124
        v_cvt_f16_f32 v203, v125
        v_pack_b32_f16 v206, v202, v203
        v_cvt_f16_f32 v202, v126
        v_cvt_f16_f32 v203, v127
        v_pack_b32_f16 v207, v202, v203
        ds_store_b128 v176, v[204:207] offset:47152
.Lsolved:
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        // O = e^{c_t} (S Q) + M d, this wave's tile (w / 2, w % 2)
        s_mul_i32 s48, s46, 1280
        s_wait_alu 0xfffe
        v_add_u32 v176, s48, v182
        s_mul_i32 s48, s47, 1280
        s_wait_alu 0xfffe
        v_add_u32 v177, s48, v182
        ds_load_b128 v[72:75], v176 offset:40448
        ds_load_b128 v[76:79], v177 offset:47104
        s_wait_dscnt 0x0
        v_wmma_f32_16x16x16_f16 v[64:71], v[72:75], v[76:79], v[64:71]
        ds_load_b128 v[72:75], v176 offset:40480
        ds_load_b128 v[76:79], v177 offset:47136
        s_wait_dscnt 0x0
        v_wmma_f32_16x16x16_f16 v[64:71], v[72:75], v[76:79], v[64:71]
        s_nop 7
        s_lshl_b32 s48, s46, 4
        s_wait_alu 0xfffe
        s_add_u32 s48, s48, s33
        v_lshlrev_b32 v178, 3, v4
        s_wait_alu 0xfffe
        v_add_u32 v178, s48, v178
        s_lshl_b32 s49, s47, 4
        s_wait_alu 0xfffe
        s_add_u32 s49, s49, s27
        s_wait_alu 0xfffe
        v_add_u32 v179, s49, v3
        v_add_u32 v189, 0, v178
        v_mul_lo_u32 v189, s31, v189
        v_add_u32 v189, v179, v189
        v_lshlrev_b32 v189, 2, v189
        global_store_dword v189, v64, s[4:5]
        v_add_u32 v189, 1, v178
        v_mul_lo_u32 v189, s31, v189
        v_add_u32 v189, v179, v189
        v_lshlrev_b32 v189, 2, v189
        global_store_dword v189, v65, s[4:5]
        v_add_u32 v189, 2, v178
        v_mul_lo_u32 v189, s31, v189
        v_add_u32 v189, v179, v189
        v_lshlrev_b32 v189, 2, v189
        global_store_dword v189, v66, s[4:5]
        v_add_u32 v189, 3, v178
        v_mul_lo_u32 v189, s31, v189
        v_add_u32 v189, v179, v189
        v_lshlrev_b32 v189, 2, v189
        global_store_dword v189, v67, s[4:5]
        v_add_u32 v189, 4, v178
        v_mul_lo_u32 v189, s31, v189
        v_add_u32 v189, v179, v189
        v_lshlrev_b32 v189, 2, v189
        global_store_dword v189, v68, s[4:5]
        v_add_u32 v189, 5, v178
        v_mul_lo_u32 v189, s31, v189
        v_add_u32 v189, v179, v189
        v_lshlrev_b32 v189, 2, v189
        global_store_dword v189, v69, s[4:5]
        v_add_u32 v189, 6, v178
        v_mul_lo_u32 v189, s31, v189
        v_add_u32 v189, v179, v189
        v_lshlrev_b32 v189, 2, v189
        global_store_dword v189, v70, s[4:5]
        v_add_u32 v189, 7, v178
        v_mul_lo_u32 v189, s31, v189
        v_add_u32 v189, v179, v189
        v_lshlrev_b32 v189, 2, v189
        global_store_dword v189, v71, s[4:5]
        // Sᵀ = e^{c_last} Sᵀ + (K e^{c_last - c})ᵀ d over this wave's four tiles
        v_mov_b32 v178, 0
        ds_load_b32 v190, v178 offset:50304
        s_wait_dscnt 0x0
        v_mul_f32 v8, v190, v8
        v_mul_f32 v9, v190, v9
        v_mul_f32 v10, v190, v10
        v_mul_f32 v11, v190, v11
        v_mul_f32 v12, v190, v12
        v_mul_f32 v13, v190, v13
        v_mul_f32 v14, v190, v14
        v_mul_f32 v15, v190, v15
        v_mul_f32 v16, v190, v16
        v_mul_f32 v17, v190, v17
        v_mul_f32 v18, v190, v18
        v_mul_f32 v19, v190, v19
        v_mul_f32 v20, v190, v20
        v_mul_f32 v21, v190, v21
        v_mul_f32 v22, v190, v22
        v_mul_f32 v23, v190, v23
        v_mul_f32 v24, v190, v24
        v_mul_f32 v25, v190, v25
        v_mul_f32 v26, v190, v26
        v_mul_f32 v27, v190, v27
        v_mul_f32 v28, v190, v28
        v_mul_f32 v29, v190, v29
        v_mul_f32 v30, v190, v30
        v_mul_f32 v31, v190, v31
        v_mul_f32 v32, v190, v32
        v_mul_f32 v33, v190, v33
        v_mul_f32 v34, v190, v34
        v_mul_f32 v35, v190, v35
        v_mul_f32 v36, v190, v36
        v_mul_f32 v37, v190, v37
        v_mul_f32 v38, v190, v38
        v_mul_f32 v39, v190, v39
        // A: KdT rows (32w + 16 * (tile / 2) + lane % 16); B: DT rows (16 * (tile % 2) + lane % 16)
        s_mul_i32 s48, s40, 2560
        s_wait_alu 0xfffe
        v_add_u32 v176, s48, v182
        ds_load_b128 v[72:75], v176 offset:17408
        ds_load_b128 v[76:79], v182 offset:47104
        s_wait_dscnt 0x0
        v_wmma_f32_16x16x16_f16 v[8:15], v[72:75], v[76:79], v[8:15]
        ds_load_b128 v[72:75], v176 offset:17440
        ds_load_b128 v[76:79], v182 offset:47136
        s_wait_dscnt 0x0
        v_wmma_f32_16x16x16_f16 v[8:15], v[72:75], v[76:79], v[8:15]
        ds_load_b128 v[72:75], v176 offset:17408
        ds_load_b128 v[76:79], v182 offset:48384
        s_wait_dscnt 0x0
        v_wmma_f32_16x16x16_f16 v[16:23], v[72:75], v[76:79], v[16:23]
        ds_load_b128 v[72:75], v176 offset:17440
        ds_load_b128 v[76:79], v182 offset:48416
        s_wait_dscnt 0x0
        v_wmma_f32_16x16x16_f16 v[16:23], v[72:75], v[76:79], v[16:23]
        ds_load_b128 v[72:75], v176 offset:18688
        ds_load_b128 v[76:79], v182 offset:47104
        s_wait_dscnt 0x0
        v_wmma_f32_16x16x16_f16 v[24:31], v[72:75], v[76:79], v[24:31]
        ds_load_b128 v[72:75], v176 offset:18720
        ds_load_b128 v[76:79], v182 offset:47136
        s_wait_dscnt 0x0
        v_wmma_f32_16x16x16_f16 v[24:31], v[72:75], v[76:79], v[24:31]
        ds_load_b128 v[72:75], v176 offset:18688
        ds_load_b128 v[76:79], v182 offset:48384
        s_wait_dscnt 0x0
        v_wmma_f32_16x16x16_f16 v[32:39], v[72:75], v[76:79], v[32:39]
        ds_load_b128 v[72:75], v176 offset:18720
        ds_load_b128 v[76:79], v182 offset:48416
        s_wait_dscnt 0x0
        v_wmma_f32_16x16x16_f16 v[32:39], v[72:75], v[76:79], v[32:39]
        s_nop 7
        v_cvt_f16_f32 v202, v8
        v_cvt_f16_f32 v203, v9
        v_pack_b32_f16 v204, v202, v203
        v_cvt_f16_f32 v202, v10
        v_cvt_f16_f32 v203, v11
        v_pack_b32_f16 v205, v202, v203
        v_cvt_f16_f32 v202, v12
        v_cvt_f16_f32 v203, v13
        v_pack_b32_f16 v206, v202, v203
        v_cvt_f16_f32 v202, v14
        v_cvt_f16_f32 v203, v15
        v_pack_b32_f16 v207, v202, v203
        ds_store_b128 v186, v[204:207] offset:27648
        v_cvt_f16_f32 v202, v16
        v_cvt_f16_f32 v203, v17
        v_pack_b32_f16 v204, v202, v203
        v_cvt_f16_f32 v202, v18
        v_cvt_f16_f32 v203, v19
        v_pack_b32_f16 v205, v202, v203
        v_cvt_f16_f32 v202, v20
        v_cvt_f16_f32 v203, v21
        v_pack_b32_f16 v206, v202, v203
        v_cvt_f16_f32 v202, v22
        v_cvt_f16_f32 v203, v23
        v_pack_b32_f16 v207, v202, v203
        ds_store_b128 v186, v[204:207] offset:32000
        v_cvt_f16_f32 v202, v24
        v_cvt_f16_f32 v203, v25
        v_pack_b32_f16 v204, v202, v203
        v_cvt_f16_f32 v202, v26
        v_cvt_f16_f32 v203, v27
        v_pack_b32_f16 v205, v202, v203
        v_cvt_f16_f32 v202, v28
        v_cvt_f16_f32 v203, v29
        v_pack_b32_f16 v206, v202, v203
        v_cvt_f16_f32 v202, v30
        v_cvt_f16_f32 v203, v31
        v_pack_b32_f16 v207, v202, v203
        ds_store_b128 v186, v[204:207] offset:27680
        v_cvt_f16_f32 v202, v32
        v_cvt_f16_f32 v203, v33
        v_pack_b32_f16 v204, v202, v203
        v_cvt_f16_f32 v202, v34
        v_cvt_f16_f32 v203, v35
        v_pack_b32_f16 v205, v202, v203
        v_cvt_f16_f32 v202, v36
        v_cvt_f16_f32 v203, v37
        v_pack_b32_f16 v206, v202, v203
        v_cvt_f16_f32 v202, v38
        v_cvt_f16_f32 v203, v39
        v_pack_b32_f16 v207, v202, v203
        ds_store_b128 v186, v[204:207] offset:32032
        s_wait_dscnt 0x0
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        s_add_u32 s33, s33, 32
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s33, s29
        s_cbranch_scc1 .Lchunk
        // the state back to memory, once
        global_store_dwordx4 v188, v[8:11], s[6:7] offset:0
        global_store_dwordx4 v188, v[12:15], s[6:7] offset:16
        global_store_dwordx4 v188, v[16:19], s[6:7] offset:8192
        global_store_dwordx4 v188, v[20:23], s[6:7] offset:8208
        global_store_dwordx4 v188, v[24:27], s[6:7] offset:64
        global_store_dwordx4 v188, v[28:31], s[6:7] offset:80
        global_store_dwordx4 v188, v[32:35], s[6:7] offset:8256
        global_store_dwordx4 v188, v[36:39], s[6:7] offset:8272
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_endpgm
