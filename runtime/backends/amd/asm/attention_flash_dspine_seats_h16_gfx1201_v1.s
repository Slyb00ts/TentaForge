// =============================================================================
// File: attention_flash_dspine_seats_h16_gfx1201_v1.s
// Description: Project-owned gfx1201 DSpine drafter block attention over every seat of a draft in one dispatch, over one rank's share of a tensor group's heads: 16 heads of one hundred and twenty-eight elements over 4 key heads, the thirty-two-head program's body emitted at this geometry behind the same seat prologue, so every head and seat answers the bits it answers on one card.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj attention_flash_dspine_seats_h16_gfx1201_v1.s
// =============================================================================

        .text
        // the seat's record: s[0:1] from here names it, as a dispatch of the seat alone
        s_load_dwordx2 s[12:13], s[0:1], 0x0
        s_wait_kmcnt 0x0
        s_lshr_b32 s14, ttmp9, 8
        s_lshl_b32 s14, s14, 6
        s_add_u32 s0, s12, s14
        s_addc_u32 s1, s13, 0
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dword s14, s[0:1], 0x30
        s_load_dword s18, s[0:1], 0x34
        s_load_dword s16, s[0:1], 0x38
        s_load_dwordx2 s[40:41], s[0:1], 0x20
        s_wait_kmcnt 0x0
        v_and_b32 v1, 31, v0
        v_and_b32 v2, 15, v1
        v_lshrrev_b32 v3, 4, v1
        // The head count is not a power of two here, so the tile of queries and the head come
        // out of a division rather than a shift and a mask.
        // the workgroup within its seat
        s_and_b32 s19, ttmp9, 255
        // the split of the head's key walk this workgroup takes, then its head
        s_and_b32 s58, s19, 15
        s_lshr_b32 s19, s19, 4
        v_mov_b32 v4, s19
        v_cvt_f32_u32 v5, 16
        v_rcp_iflag_f32 v5, v5
        s_nop 1
        v_mul_f32 v5, 0x3f7ffffc, v5
        v_cvt_f32_u32 v6, v4
        v_mul_f32 v5, v6, v5
        v_trunc_f32 v5, v5
        v_cvt_u32_f32 v5, v5
        v_mul_lo_u32 v6, 16, v5
        v_sub_u32 v6, v4, v6
        v_cmp_ge_u32 vcc_lo, v6, 16
        v_mov_b32 v4, 16
        v_cndmask_b32 v4, 0, v4, vcc_lo
        v_sub_u32 v6, v6, v4
        v_mov_b32 v4, 1
        v_cndmask_b32 v4, 0, v4, vcc_lo
        v_add_u32 v5, v5, v4
        v_readfirstlane_b32 s30, v5
        v_readfirstlane_b32 s20, v6
        s_lshl_b32 s21, s30, 4
        // the key head these query heads share
        v_mov_b32 v4, s20
        v_cvt_f32_u32 v5, 4
        v_rcp_iflag_f32 v5, v5
        s_nop 1
        v_mul_f32 v5, 0x3f7ffffc, v5
        v_cvt_f32_u32 v6, v4
        v_mul_f32 v5, v6, v5
        v_trunc_f32 v5, v5
        v_cvt_u32_f32 v5, v5
        v_mul_lo_u32 v6, 4, v5
        v_sub_u32 v6, v4, v6
        v_cmp_ge_u32 vcc_lo, v6, 4
        v_mov_b32 v4, 4
        v_cndmask_b32 v4, 0, v4, vcc_lo
        v_sub_u32 v6, v6, v4
        v_mov_b32 v4, 1
        v_cndmask_b32 v4, 0, v4, vcc_lo
        v_add_u32 v5, v5, v4
        v_readfirstlane_b32 s31, v5
        s_mul_i32 s22, s31, 128
        s_add_u32 s22, s18, s22
        s_mul_i32 s23, s20, 128
        // this lane's query, absolute, and the first key its row of the score tile holds
        v_lshlrev_b32 v133, 3, v3
        v_add_u32 v134, s21, v2
        v_add_u32 v134, s14, v134
        v_mov_b32 v135, 0xf149f2ca
        // the identity lane pattern, so the exchange swaps the two halves of the wave
        // rather than broadcasting one lane of them
        s_mov_b32 s28, 0x76543210
        s_mov_b32 s29, 0xfedcba98
        // A tile can run past the last token of the chunk. Its rows are held to the last token
        // there is, so nothing they read leaves the buffer, and their answers are not stored.
        s_sub_u32 s17, s16, 1
        v_add_u32 v136, s21, v2
        v_min_u32 v137, s17, v136
        // query operand: loaded as single precision, converted once
        v_mul_u32_u24 v132, 2048, v137
        v_add_u32 v132, s23, v132
        v_lshlrev_b32 v136, 3, v3
        v_add_u32 v132, v136, v132
        v_lshlrev_b32 v132, 2, v132
        global_load_dwordx4 v[112:115], v132, s[6:7] offset:0
        global_load_dwordx4 v[116:119], v132, s[6:7] offset:16
        global_load_dwordx4 v[120:123], v132, s[6:7] offset:64
        global_load_dwordx4 v[124:127], v132, s[6:7] offset:80
        s_wait_loadcnt 0x0
        v_cvt_f16_f32 v112, v112
        v_cvt_f16_f32 v113, v113
        v_cvt_f16_f32 v114, v114
        v_cvt_f16_f32 v115, v115
        v_cvt_f16_f32 v116, v116
        v_cvt_f16_f32 v117, v117
        v_cvt_f16_f32 v118, v118
        v_cvt_f16_f32 v119, v119
        v_pack_b32_f16 v8, v112, v113
        v_pack_b32_f16 v9, v114, v115
        v_pack_b32_f16 v10, v116, v117
        v_pack_b32_f16 v11, v118, v119
        v_cvt_f16_f32 v120, v120
        v_cvt_f16_f32 v121, v121
        v_cvt_f16_f32 v122, v122
        v_cvt_f16_f32 v123, v123
        v_cvt_f16_f32 v124, v124
        v_cvt_f16_f32 v125, v125
        v_cvt_f16_f32 v126, v126
        v_cvt_f16_f32 v127, v127
        v_pack_b32_f16 v12, v120, v121
        v_pack_b32_f16 v13, v122, v123
        v_pack_b32_f16 v14, v124, v125
        v_pack_b32_f16 v15, v126, v127
        global_load_dwordx4 v[112:115], v132, s[6:7] offset:128
        global_load_dwordx4 v[116:119], v132, s[6:7] offset:144
        global_load_dwordx4 v[120:123], v132, s[6:7] offset:192
        global_load_dwordx4 v[124:127], v132, s[6:7] offset:208
        s_wait_loadcnt 0x0
        v_cvt_f16_f32 v112, v112
        v_cvt_f16_f32 v113, v113
        v_cvt_f16_f32 v114, v114
        v_cvt_f16_f32 v115, v115
        v_cvt_f16_f32 v116, v116
        v_cvt_f16_f32 v117, v117
        v_cvt_f16_f32 v118, v118
        v_cvt_f16_f32 v119, v119
        v_pack_b32_f16 v16, v112, v113
        v_pack_b32_f16 v17, v114, v115
        v_pack_b32_f16 v18, v116, v117
        v_pack_b32_f16 v19, v118, v119
        v_cvt_f16_f32 v120, v120
        v_cvt_f16_f32 v121, v121
        v_cvt_f16_f32 v122, v122
        v_cvt_f16_f32 v123, v123
        v_cvt_f16_f32 v124, v124
        v_cvt_f16_f32 v125, v125
        v_cvt_f16_f32 v126, v126
        v_cvt_f16_f32 v127, v127
        v_pack_b32_f16 v20, v120, v121
        v_pack_b32_f16 v21, v122, v123
        v_pack_b32_f16 v22, v124, v125
        v_pack_b32_f16 v23, v126, v127
        global_load_dwordx4 v[112:115], v132, s[6:7] offset:256
        global_load_dwordx4 v[116:119], v132, s[6:7] offset:272
        global_load_dwordx4 v[120:123], v132, s[6:7] offset:320
        global_load_dwordx4 v[124:127], v132, s[6:7] offset:336
        s_wait_loadcnt 0x0
        v_cvt_f16_f32 v112, v112
        v_cvt_f16_f32 v113, v113
        v_cvt_f16_f32 v114, v114
        v_cvt_f16_f32 v115, v115
        v_cvt_f16_f32 v116, v116
        v_cvt_f16_f32 v117, v117
        v_cvt_f16_f32 v118, v118
        v_cvt_f16_f32 v119, v119
        v_pack_b32_f16 v24, v112, v113
        v_pack_b32_f16 v25, v114, v115
        v_pack_b32_f16 v26, v116, v117
        v_pack_b32_f16 v27, v118, v119
        v_cvt_f16_f32 v120, v120
        v_cvt_f16_f32 v121, v121
        v_cvt_f16_f32 v122, v122
        v_cvt_f16_f32 v123, v123
        v_cvt_f16_f32 v124, v124
        v_cvt_f16_f32 v125, v125
        v_cvt_f16_f32 v126, v126
        v_cvt_f16_f32 v127, v127
        v_pack_b32_f16 v28, v120, v121
        v_pack_b32_f16 v29, v122, v123
        v_pack_b32_f16 v30, v124, v125
        v_pack_b32_f16 v31, v126, v127
        global_load_dwordx4 v[112:115], v132, s[6:7] offset:384
        global_load_dwordx4 v[116:119], v132, s[6:7] offset:400
        global_load_dwordx4 v[120:123], v132, s[6:7] offset:448
        global_load_dwordx4 v[124:127], v132, s[6:7] offset:464
        s_wait_loadcnt 0x0
        v_cvt_f16_f32 v112, v112
        v_cvt_f16_f32 v113, v113
        v_cvt_f16_f32 v114, v114
        v_cvt_f16_f32 v115, v115
        v_cvt_f16_f32 v116, v116
        v_cvt_f16_f32 v117, v117
        v_cvt_f16_f32 v118, v118
        v_cvt_f16_f32 v119, v119
        v_pack_b32_f16 v32, v112, v113
        v_pack_b32_f16 v33, v114, v115
        v_pack_b32_f16 v34, v116, v117
        v_pack_b32_f16 v35, v118, v119
        v_cvt_f16_f32 v120, v120
        v_cvt_f16_f32 v121, v121
        v_cvt_f16_f32 v122, v122
        v_cvt_f16_f32 v123, v123
        v_cvt_f16_f32 v124, v124
        v_cvt_f16_f32 v125, v125
        v_cvt_f16_f32 v126, v126
        v_cvt_f16_f32 v127, v127
        v_pack_b32_f16 v36, v120, v121
        v_pack_b32_f16 v37, v122, v123
        v_pack_b32_f16 v38, v124, v125
        v_pack_b32_f16 v39, v126, v127
        // key operand address: key is the lane modulo sixteen, eight dimensions of one position
        v_mul_u32_u24 v142, 512, v2
        v_add_u32 v142, s22, v142
        v_lshlrev_b32 v136, 3, v3
        v_add_u32 v142, v136, v142
        v_lshlrev_b32 v142, 1, v142
        // transposed value operand: donor lane D covers position 8*(D/16) + D mod 8
        // and dimension 8*((D/8) mod 2)
        v_lshrrev_b32 v136, 4, v1
        v_lshlrev_b32 v136, 3, v136
        v_and_b32 v137, 7, v1
        v_add_u32 v136, v137, v136
        v_mul_u32_u24 v143, 512, v136
        v_add_u32 v143, s22, v143
        v_lshrrev_b32 v136, 3, v1
        v_and_b32 v136, 1, v136
        v_lshlrev_b32 v136, 3, v136
        v_add_u32 v143, v136, v143
        v_lshlrev_b32 v143, 1, v143
        v_mov_b32 v128, v135
        v_mov_b32 v129, 0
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
        // key tiles this wave must walk: every position up to the last query of its tile
        // Counted from the tile's **last** query, not its first: a chunk that does not start on
        // a tile boundary would otherwise stop one tile short of what its last row can see.
        s_add_u32 s24, s14, s21
        s_add_u32 s25, s24, 15
        s_lshr_b32 s25, s25, 4
        s_add_u32 s25, s25, 1
        s_add_u32 s24, s14, s21
        // causal: the walk ends where the causal bound above put it; the window
        // only moves its start, the radius before the tile's first query
        s_sub_u32 s26, s24, 8191
        s_cmp_lt_u32 s24, 8191
        s_cselect_b32 s26, 0, s26
        s_lshr_b32 s27, s26, 4
        s_lshl_b32 s26, s27, 4
        // this split's run of the key tiles: an even share, the last split's shorter
        s_sub_u32 s56, s25, s27
        s_add_u32 s56, s56, 15
        s_lshr_b32 s56, s56, 4
        s_mul_i32 s57, s56, s58
        s_add_u32 s27, s27, s57
        s_add_u32 s59, s27, s56
        s_min_u32 s25, s25, s59
        s_lshl_b32 s26, s27, 4
        // a split with no tile of its own publishes an empty sum
        s_cmp_ge_u32 s27, s25
        s_cbranch_scc1 .Lwalked
.Lkeytile:
        // **Where this tile is, from the block table.** A tile is sixteen positions and a block
        // is sixteen positions, and the walk starts at zero, so a tile is exactly one block and
        // one entry places it; the lane's own part is added to it and nothing is
        // advanced from tile to tile.
        s_lshr_b32 s42, s26, 4
        s_lshl_b32 s42, s42, 2
        s_load_dword s43, s[40:41], s42
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        s_lshl_b32 s43, s43, 14
        v_add_u32 v130, s43, v142
        v_add_u32 v131, s43, v143
        v_mov_b32 v104, 0
        v_mov_b32 v105, 0
        v_mov_b32 v106, 0
        v_mov_b32 v107, 0
        v_mov_b32 v108, 0
        v_mov_b32 v109, 0
        v_mov_b32 v110, 0
        v_mov_b32 v111, 0
        global_load_dwordx4 v[112:115], v130, s[8:9] offset:0
        global_load_dwordx4 v[116:119], v130, s[8:9] offset:32
        global_load_dwordx4 v[120:123], v130, s[8:9] offset:64
        global_load_dwordx4 v[124:127], v130, s[8:9] offset:96
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_wmma_f32_16x16x16_f16 v[104:111], v[112:115], v[8:11], v[104:111]
        v_wmma_f32_16x16x16_f16 v[104:111], v[116:119], v[12:15], v[104:111]
        v_wmma_f32_16x16x16_f16 v[104:111], v[120:123], v[16:19], v[104:111]
        v_wmma_f32_16x16x16_f16 v[104:111], v[124:127], v[20:23], v[104:111]
        global_load_dwordx4 v[112:115], v130, s[8:9] offset:128
        global_load_dwordx4 v[116:119], v130, s[8:9] offset:160
        global_load_dwordx4 v[120:123], v130, s[8:9] offset:192
        global_load_dwordx4 v[124:127], v130, s[8:9] offset:224
        s_wait_loadcnt 0x0
        v_wmma_f32_16x16x16_f16 v[104:111], v[112:115], v[24:27], v[104:111]
        v_wmma_f32_16x16x16_f16 v[104:111], v[116:119], v[28:31], v[104:111]
        v_wmma_f32_16x16x16_f16 v[104:111], v[120:123], v[32:35], v[104:111]
        v_wmma_f32_16x16x16_f16 v[104:111], v[124:127], v[36:39], v[104:111]
        v_mul_f32 v104, 0x3db504f3, v104
        v_mul_f32 v105, 0x3db504f3, v105
        v_mul_f32 v106, 0x3db504f3, v106
        v_mul_f32 v107, 0x3db504f3, v107
        v_mul_f32 v108, 0x3db504f3, v108
        v_mul_f32 v109, 0x3db504f3, v109
        v_mul_f32 v110, 0x3db504f3, v110
        v_mul_f32 v111, 0x3db504f3, v111
        // causal bound without a branch: a key past this lane's query is pushed out of range
        v_add_u32 v136, s26, v133
        v_add_u32 v137, 0, v136
        v_cmp_le_u32_e32 vcc_lo, v137, v134
        v_cndmask_b32_e32 v104, v135, v104, vcc_lo
        v_sub_u32 v138, v137, v134
        v_sub_u32 v139, v134, v137
        v_min_u32 v138, v138, v139
        v_cmp_ge_u32_e32 vcc_lo, 8191, v138
        v_cndmask_b32_e32 v104, v135, v104, vcc_lo
        v_add_u32 v137, 1, v136
        v_cmp_le_u32_e32 vcc_lo, v137, v134
        v_cndmask_b32_e32 v105, v135, v105, vcc_lo
        v_sub_u32 v138, v137, v134
        v_sub_u32 v139, v134, v137
        v_min_u32 v138, v138, v139
        v_cmp_ge_u32_e32 vcc_lo, 8191, v138
        v_cndmask_b32_e32 v105, v135, v105, vcc_lo
        v_add_u32 v137, 2, v136
        v_cmp_le_u32_e32 vcc_lo, v137, v134
        v_cndmask_b32_e32 v106, v135, v106, vcc_lo
        v_sub_u32 v138, v137, v134
        v_sub_u32 v139, v134, v137
        v_min_u32 v138, v138, v139
        v_cmp_ge_u32_e32 vcc_lo, 8191, v138
        v_cndmask_b32_e32 v106, v135, v106, vcc_lo
        v_add_u32 v137, 3, v136
        v_cmp_le_u32_e32 vcc_lo, v137, v134
        v_cndmask_b32_e32 v107, v135, v107, vcc_lo
        v_sub_u32 v138, v137, v134
        v_sub_u32 v139, v134, v137
        v_min_u32 v138, v138, v139
        v_cmp_ge_u32_e32 vcc_lo, 8191, v138
        v_cndmask_b32_e32 v107, v135, v107, vcc_lo
        v_add_u32 v137, 4, v136
        v_cmp_le_u32_e32 vcc_lo, v137, v134
        v_cndmask_b32_e32 v108, v135, v108, vcc_lo
        v_sub_u32 v138, v137, v134
        v_sub_u32 v139, v134, v137
        v_min_u32 v138, v138, v139
        v_cmp_ge_u32_e32 vcc_lo, 8191, v138
        v_cndmask_b32_e32 v108, v135, v108, vcc_lo
        v_add_u32 v137, 5, v136
        v_cmp_le_u32_e32 vcc_lo, v137, v134
        v_cndmask_b32_e32 v109, v135, v109, vcc_lo
        v_sub_u32 v138, v137, v134
        v_sub_u32 v139, v134, v137
        v_min_u32 v138, v138, v139
        v_cmp_ge_u32_e32 vcc_lo, 8191, v138
        v_cndmask_b32_e32 v109, v135, v109, vcc_lo
        v_add_u32 v137, 6, v136
        v_cmp_le_u32_e32 vcc_lo, v137, v134
        v_cndmask_b32_e32 v110, v135, v110, vcc_lo
        v_sub_u32 v138, v137, v134
        v_sub_u32 v139, v134, v137
        v_min_u32 v138, v138, v139
        v_cmp_ge_u32_e32 vcc_lo, 8191, v138
        v_cndmask_b32_e32 v110, v135, v110, vcc_lo
        v_add_u32 v137, 7, v136
        v_cmp_le_u32_e32 vcc_lo, v137, v134
        v_cndmask_b32_e32 v111, v135, v111, vcc_lo
        v_sub_u32 v138, v137, v134
        v_sub_u32 v139, v134, v137
        v_min_u32 v138, v138, v139
        v_cmp_ge_u32_e32 vcc_lo, 8191, v138
        v_cndmask_b32_e32 v111, v135, v111, vcc_lo
        // row maximum: eight registers of this lane, then the other half of the wave
        v_max3_f32 v136, v104, v105, v106
        v_max3_f32 v136, v136, v107, v108
        v_max3_f32 v136, v136, v109, v110
        v_max_f32 v136, v136, v111
        v_permlanex16_b32 v137, v136, s28, s29
        v_max_f32 v136, v136, v137
        v_max_f32 v138, v128, v136
        v_sub_f32 v139, v128, v138
        v_mul_f32 v139, 0x3fb8aa3b, v139
        v_exp_f32 v139, v139
        v_mov_b32 v128, v138
        // every exponential in one run: it pairs with vector arithmetic but not with a
        // matrix instruction
        v_sub_f32 v104, v104, v138
        v_sub_f32 v105, v105, v138
        v_sub_f32 v106, v106, v138
        v_sub_f32 v107, v107, v138
        v_sub_f32 v108, v108, v138
        v_sub_f32 v109, v109, v138
        v_sub_f32 v110, v110, v138
        v_sub_f32 v111, v111, v138
        v_mul_f32 v104, 0x3fb8aa3b, v104
        v_mul_f32 v105, 0x3fb8aa3b, v105
        v_mul_f32 v106, 0x3fb8aa3b, v106
        v_mul_f32 v107, 0x3fb8aa3b, v107
        v_mul_f32 v108, 0x3fb8aa3b, v108
        v_mul_f32 v109, 0x3fb8aa3b, v109
        v_mul_f32 v110, 0x3fb8aa3b, v110
        v_mul_f32 v111, 0x3fb8aa3b, v111
        v_exp_f32 v104, v104
        v_exp_f32 v105, v105
        v_exp_f32 v106, v106
        v_exp_f32 v107, v107
        v_exp_f32 v108, v108
        v_exp_f32 v109, v109
        v_exp_f32 v110, v110
        v_exp_f32 v111, v111
        v_add_f32 v140, v104, v105
        v_add_f32 v140, v140, v106
        v_add_f32 v140, v140, v107
        v_add_f32 v140, v140, v108
        v_add_f32 v140, v140, v109
        v_add_f32 v140, v140, v110
        v_add_f32 v140, v140, v111
        v_permlanex16_b32 v141, v140, s28, s29
        v_add_f32 v140, v140, v141
        v_mul_f32 v129, v129, v139
        v_add_f32 v129, v129, v140
        // the weights become the second product's operand where they already sit; the scratch
        // the key staged through is free by now and holds the conversion
        v_cvt_f16_f32 v112, v104
        v_cvt_f16_f32 v113, v105
        v_cvt_f16_f32 v114, v106
        v_cvt_f16_f32 v115, v107
        v_cvt_f16_f32 v116, v108
        v_cvt_f16_f32 v117, v109
        v_cvt_f16_f32 v118, v110
        v_cvt_f16_f32 v119, v111
        v_pack_b32_f16 v104, v112, v113
        v_pack_b32_f16 v105, v114, v115
        v_pack_b32_f16 v106, v116, v117
        v_pack_b32_f16 v107, v118, v119
        v_mul_f32 v40, v40, v139
        v_mul_f32 v41, v41, v139
        v_mul_f32 v42, v42, v139
        v_mul_f32 v43, v43, v139
        v_mul_f32 v44, v44, v139
        v_mul_f32 v45, v45, v139
        v_mul_f32 v46, v46, v139
        v_mul_f32 v47, v47, v139
        v_mul_f32 v48, v48, v139
        v_mul_f32 v49, v49, v139
        v_mul_f32 v50, v50, v139
        v_mul_f32 v51, v51, v139
        v_mul_f32 v52, v52, v139
        v_mul_f32 v53, v53, v139
        v_mul_f32 v54, v54, v139
        v_mul_f32 v55, v55, v139
        v_mul_f32 v56, v56, v139
        v_mul_f32 v57, v57, v139
        v_mul_f32 v58, v58, v139
        v_mul_f32 v59, v59, v139
        v_mul_f32 v60, v60, v139
        v_mul_f32 v61, v61, v139
        v_mul_f32 v62, v62, v139
        v_mul_f32 v63, v63, v139
        v_mul_f32 v64, v64, v139
        v_mul_f32 v65, v65, v139
        v_mul_f32 v66, v66, v139
        v_mul_f32 v67, v67, v139
        v_mul_f32 v68, v68, v139
        v_mul_f32 v69, v69, v139
        v_mul_f32 v70, v70, v139
        v_mul_f32 v71, v71, v139
        v_mul_f32 v72, v72, v139
        v_mul_f32 v73, v73, v139
        v_mul_f32 v74, v74, v139
        v_mul_f32 v75, v75, v139
        v_mul_f32 v76, v76, v139
        v_mul_f32 v77, v77, v139
        v_mul_f32 v78, v78, v139
        v_mul_f32 v79, v79, v139
        v_mul_f32 v80, v80, v139
        v_mul_f32 v81, v81, v139
        v_mul_f32 v82, v82, v139
        v_mul_f32 v83, v83, v139
        v_mul_f32 v84, v84, v139
        v_mul_f32 v85, v85, v139
        v_mul_f32 v86, v86, v139
        v_mul_f32 v87, v87, v139
        v_mul_f32 v88, v88, v139
        v_mul_f32 v89, v89, v139
        v_mul_f32 v90, v90, v139
        v_mul_f32 v91, v91, v139
        v_mul_f32 v92, v92, v139
        v_mul_f32 v93, v93, v139
        v_mul_f32 v94, v94, v139
        v_mul_f32 v95, v95, v139
        v_mul_f32 v96, v96, v139
        v_mul_f32 v97, v97, v139
        v_mul_f32 v98, v98, v139
        v_mul_f32 v99, v99, v139
        v_mul_f32 v100, v100, v139
        v_mul_f32 v101, v101, v139
        v_mul_f32 v102, v102, v139
        v_mul_f32 v103, v103, v139
        global_load_tr_b128 v[112:115], v131, s[10:11] offset:0
        global_load_tr_b128 v[116:119], v131, s[10:11] offset:32
        global_load_tr_b128 v[120:123], v131, s[10:11] offset:64
        global_load_tr_b128 v[124:127], v131, s[10:11] offset:96
        s_wait_loadcnt 0x0
        v_wmma_f32_16x16x16_f16 v[40:47], v[112:115], v[104:107], v[40:47]
        v_wmma_f32_16x16x16_f16 v[48:55], v[116:119], v[104:107], v[48:55]
        v_wmma_f32_16x16x16_f16 v[56:63], v[120:123], v[104:107], v[56:63]
        v_wmma_f32_16x16x16_f16 v[64:71], v[124:127], v[104:107], v[64:71]
        global_load_tr_b128 v[112:115], v131, s[10:11] offset:128
        global_load_tr_b128 v[116:119], v131, s[10:11] offset:160
        global_load_tr_b128 v[120:123], v131, s[10:11] offset:192
        global_load_tr_b128 v[124:127], v131, s[10:11] offset:224
        s_wait_loadcnt 0x0
        v_wmma_f32_16x16x16_f16 v[72:79], v[112:115], v[104:107], v[72:79]
        v_wmma_f32_16x16x16_f16 v[80:87], v[116:119], v[104:107], v[80:87]
        v_wmma_f32_16x16x16_f16 v[88:95], v[120:123], v[104:107], v[88:95]
        v_wmma_f32_16x16x16_f16 v[96:103], v[124:127], v[104:107], v[96:103]
        s_add_u32 s26, s26, 16
        s_add_u32 s27, s27, 1
        s_cmp_lt_u32 s27, s25
        s_cbranch_scc1 .Lkeytile
.Lwalked:
        // s[48:49] the region, s50 the head's slot among the query tiles' heads, s51 this
        // split's slot
        s_load_dwordx2 s[48:49], s[0:1], 0x28
        s_mul_i32 s50, s30, 16
        s_add_u32 s50, s50, s20
        s_mul_i32 s51, s50, 16
        s_add_u32 s51, s51, s58
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        // this split's accumulator, a dimension tile at a time, and its maximum and total
        s_mul_i32 s52, s51, 8192
        v_lshlrev_b32 v144, 5, v1
        v_add_u32 v144, s52, v144
        global_store_dwordx4 v144, v[40:43], s[48:49] scope:SCOPE_DEV
        global_store_dwordx4 v144, v[44:47], s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        global_store_dwordx4 v144, v[48:51], s[48:49] scope:SCOPE_DEV
        global_store_dwordx4 v144, v[52:55], s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        global_store_dwordx4 v144, v[56:59], s[48:49] scope:SCOPE_DEV
        global_store_dwordx4 v144, v[60:63], s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        global_store_dwordx4 v144, v[64:67], s[48:49] scope:SCOPE_DEV
        global_store_dwordx4 v144, v[68:71], s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        global_store_dwordx4 v144, v[72:75], s[48:49] scope:SCOPE_DEV
        global_store_dwordx4 v144, v[76:79], s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        global_store_dwordx4 v144, v[80:83], s[48:49] scope:SCOPE_DEV
        global_store_dwordx4 v144, v[84:87], s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        global_store_dwordx4 v144, v[88:91], s[48:49] scope:SCOPE_DEV
        global_store_dwordx4 v144, v[92:95], s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        global_store_dwordx4 v144, v[96:99], s[48:49] scope:SCOPE_DEV
        global_store_dwordx4 v144, v[100:103], s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        s_mul_i32 s53, s51, 256
        s_add_u32 s53, s53, 2097152
        v_lshlrev_b32 v145, 3, v1
        v_add_u32 v145, s53, v145
        global_store_dwordx2 v145, v[128:129], s[48:49] scope:SCOPE_DEV
        // published before announced: a release at device scope
        global_wb scope:SCOPE_DEV
        s_wait_storecnt 0x0
        s_lshl_b32 s54, s50, 2
        s_add_u32 s54, s54, 2162688
        v_mov_b32 v144, s54
        v_mov_b32 v146, 1
        v_cmp_eq_u32 vcc_lo, 0, v1
        s_and_saveexec_b32 s55, vcc_lo
        global_atomic_add_u32 v147, v144, v146, s[48:49] th:TH_ATOMIC_RETURN scope:SCOPE_DEV
        s_wait_loadcnt 0x0
        s_mov_b32 exec_lo, s55
        // an acquire at device scope: what the other splits published, not a cached copy
        global_inv scope:SCOPE_DEV
        v_readfirstlane_b32 s53, v147
        s_add_u32 s53, s53, 1
        s_cmp_lg_u32 s53, 16
        s_cbranch_scc1 .Lsplitend
        // the last split: the largest maximum, then every split scaled to it, in order
        s_mul_i32 s52, s50, 4096
        s_add_u32 s52, s52, 2097152
        v_lshlrev_b32 v145, 3, v1
        v_add_u32 v145, s52, v145
        v_mov_b32 v149, 0xff800000
        global_load_dwordx2 v[150:151], v145, s[48:49] offset:0 scope:SCOPE_DEV
        s_wait_loadcnt 0x0
        v_max_f32 v149, v149, v150
        global_load_dwordx2 v[150:151], v145, s[48:49] offset:256 scope:SCOPE_DEV
        s_wait_loadcnt 0x0
        v_max_f32 v149, v149, v150
        global_load_dwordx2 v[150:151], v145, s[48:49] offset:512 scope:SCOPE_DEV
        s_wait_loadcnt 0x0
        v_max_f32 v149, v149, v150
        global_load_dwordx2 v[150:151], v145, s[48:49] offset:768 scope:SCOPE_DEV
        s_wait_loadcnt 0x0
        v_max_f32 v149, v149, v150
        global_load_dwordx2 v[150:151], v145, s[48:49] offset:1024 scope:SCOPE_DEV
        s_wait_loadcnt 0x0
        v_max_f32 v149, v149, v150
        global_load_dwordx2 v[150:151], v145, s[48:49] offset:1280 scope:SCOPE_DEV
        s_wait_loadcnt 0x0
        v_max_f32 v149, v149, v150
        global_load_dwordx2 v[150:151], v145, s[48:49] offset:1536 scope:SCOPE_DEV
        s_wait_loadcnt 0x0
        v_max_f32 v149, v149, v150
        global_load_dwordx2 v[150:151], v145, s[48:49] offset:1792 scope:SCOPE_DEV
        s_wait_loadcnt 0x0
        v_max_f32 v149, v149, v150
        global_load_dwordx2 v[150:151], v145, s[48:49] offset:2048 scope:SCOPE_DEV
        s_wait_loadcnt 0x0
        v_max_f32 v149, v149, v150
        global_load_dwordx2 v[150:151], v145, s[48:49] offset:2304 scope:SCOPE_DEV
        s_wait_loadcnt 0x0
        v_max_f32 v149, v149, v150
        global_load_dwordx2 v[150:151], v145, s[48:49] offset:2560 scope:SCOPE_DEV
        s_wait_loadcnt 0x0
        v_max_f32 v149, v149, v150
        global_load_dwordx2 v[150:151], v145, s[48:49] offset:2816 scope:SCOPE_DEV
        s_wait_loadcnt 0x0
        v_max_f32 v149, v149, v150
        global_load_dwordx2 v[150:151], v145, s[48:49] offset:3072 scope:SCOPE_DEV
        s_wait_loadcnt 0x0
        v_max_f32 v149, v149, v150
        global_load_dwordx2 v[150:151], v145, s[48:49] offset:3328 scope:SCOPE_DEV
        s_wait_loadcnt 0x0
        v_max_f32 v149, v149, v150
        global_load_dwordx2 v[150:151], v145, s[48:49] offset:3584 scope:SCOPE_DEV
        s_wait_loadcnt 0x0
        v_max_f32 v149, v149, v150
        global_load_dwordx2 v[150:151], v145, s[48:49] offset:3840 scope:SCOPE_DEV
        s_wait_loadcnt 0x0
        v_max_f32 v149, v149, v150
        v_mov_b32 v129, 0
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
        s_mul_i32 s52, s50, 131072
        v_lshlrev_b32 v144, 5, v1
        v_add_u32 v144, s52, v144
        global_load_dwordx2 v[150:151], v145, s[48:49] offset:0 scope:SCOPE_DEV
        global_load_dwordx4 v[152:155], v144, s[48:49] scope:SCOPE_DEV
        global_load_dwordx4 v[156:159], v144, s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        global_load_dwordx4 v[160:163], v144, s[48:49] scope:SCOPE_DEV
        global_load_dwordx4 v[164:167], v144, s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        global_load_dwordx4 v[168:171], v144, s[48:49] scope:SCOPE_DEV
        global_load_dwordx4 v[172:175], v144, s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        global_load_dwordx4 v[176:179], v144, s[48:49] scope:SCOPE_DEV
        global_load_dwordx4 v[180:183], v144, s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        global_load_dwordx4 v[184:187], v144, s[48:49] scope:SCOPE_DEV
        global_load_dwordx4 v[188:191], v144, s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        global_load_dwordx4 v[192:195], v144, s[48:49] scope:SCOPE_DEV
        global_load_dwordx4 v[196:199], v144, s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        global_load_dwordx4 v[200:203], v144, s[48:49] scope:SCOPE_DEV
        global_load_dwordx4 v[204:207], v144, s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        global_load_dwordx4 v[208:211], v144, s[48:49] scope:SCOPE_DEV
        global_load_dwordx4 v[212:215], v144, s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        s_wait_loadcnt 0x0
        v_sub_f32 v148, v150, v149
        v_mul_f32 v148, 0x3fb8aa3b, v148
        v_exp_f32 v148, v148
        s_nop 1
        v_fmac_f32 v129, v151, v148
        v_fmac_f32 v40, v152, v148
        v_fmac_f32 v41, v153, v148
        v_fmac_f32 v42, v154, v148
        v_fmac_f32 v43, v155, v148
        v_fmac_f32 v44, v156, v148
        v_fmac_f32 v45, v157, v148
        v_fmac_f32 v46, v158, v148
        v_fmac_f32 v47, v159, v148
        v_fmac_f32 v48, v160, v148
        v_fmac_f32 v49, v161, v148
        v_fmac_f32 v50, v162, v148
        v_fmac_f32 v51, v163, v148
        v_fmac_f32 v52, v164, v148
        v_fmac_f32 v53, v165, v148
        v_fmac_f32 v54, v166, v148
        v_fmac_f32 v55, v167, v148
        v_fmac_f32 v56, v168, v148
        v_fmac_f32 v57, v169, v148
        v_fmac_f32 v58, v170, v148
        v_fmac_f32 v59, v171, v148
        v_fmac_f32 v60, v172, v148
        v_fmac_f32 v61, v173, v148
        v_fmac_f32 v62, v174, v148
        v_fmac_f32 v63, v175, v148
        v_fmac_f32 v64, v176, v148
        v_fmac_f32 v65, v177, v148
        v_fmac_f32 v66, v178, v148
        v_fmac_f32 v67, v179, v148
        v_fmac_f32 v68, v180, v148
        v_fmac_f32 v69, v181, v148
        v_fmac_f32 v70, v182, v148
        v_fmac_f32 v71, v183, v148
        v_fmac_f32 v72, v184, v148
        v_fmac_f32 v73, v185, v148
        v_fmac_f32 v74, v186, v148
        v_fmac_f32 v75, v187, v148
        v_fmac_f32 v76, v188, v148
        v_fmac_f32 v77, v189, v148
        v_fmac_f32 v78, v190, v148
        v_fmac_f32 v79, v191, v148
        v_fmac_f32 v80, v192, v148
        v_fmac_f32 v81, v193, v148
        v_fmac_f32 v82, v194, v148
        v_fmac_f32 v83, v195, v148
        v_fmac_f32 v84, v196, v148
        v_fmac_f32 v85, v197, v148
        v_fmac_f32 v86, v198, v148
        v_fmac_f32 v87, v199, v148
        v_fmac_f32 v88, v200, v148
        v_fmac_f32 v89, v201, v148
        v_fmac_f32 v90, v202, v148
        v_fmac_f32 v91, v203, v148
        v_fmac_f32 v92, v204, v148
        v_fmac_f32 v93, v205, v148
        v_fmac_f32 v94, v206, v148
        v_fmac_f32 v95, v207, v148
        v_fmac_f32 v96, v208, v148
        v_fmac_f32 v97, v209, v148
        v_fmac_f32 v98, v210, v148
        v_fmac_f32 v99, v211, v148
        v_fmac_f32 v100, v212, v148
        v_fmac_f32 v101, v213, v148
        v_fmac_f32 v102, v214, v148
        v_fmac_f32 v103, v215, v148
        global_load_dwordx2 v[150:151], v145, s[48:49] offset:256 scope:SCOPE_DEV
        global_load_dwordx4 v[152:155], v144, s[48:49] scope:SCOPE_DEV
        global_load_dwordx4 v[156:159], v144, s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        global_load_dwordx4 v[160:163], v144, s[48:49] scope:SCOPE_DEV
        global_load_dwordx4 v[164:167], v144, s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        global_load_dwordx4 v[168:171], v144, s[48:49] scope:SCOPE_DEV
        global_load_dwordx4 v[172:175], v144, s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        global_load_dwordx4 v[176:179], v144, s[48:49] scope:SCOPE_DEV
        global_load_dwordx4 v[180:183], v144, s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        global_load_dwordx4 v[184:187], v144, s[48:49] scope:SCOPE_DEV
        global_load_dwordx4 v[188:191], v144, s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        global_load_dwordx4 v[192:195], v144, s[48:49] scope:SCOPE_DEV
        global_load_dwordx4 v[196:199], v144, s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        global_load_dwordx4 v[200:203], v144, s[48:49] scope:SCOPE_DEV
        global_load_dwordx4 v[204:207], v144, s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        global_load_dwordx4 v[208:211], v144, s[48:49] scope:SCOPE_DEV
        global_load_dwordx4 v[212:215], v144, s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        s_wait_loadcnt 0x0
        v_sub_f32 v148, v150, v149
        v_mul_f32 v148, 0x3fb8aa3b, v148
        v_exp_f32 v148, v148
        s_nop 1
        v_fmac_f32 v129, v151, v148
        v_fmac_f32 v40, v152, v148
        v_fmac_f32 v41, v153, v148
        v_fmac_f32 v42, v154, v148
        v_fmac_f32 v43, v155, v148
        v_fmac_f32 v44, v156, v148
        v_fmac_f32 v45, v157, v148
        v_fmac_f32 v46, v158, v148
        v_fmac_f32 v47, v159, v148
        v_fmac_f32 v48, v160, v148
        v_fmac_f32 v49, v161, v148
        v_fmac_f32 v50, v162, v148
        v_fmac_f32 v51, v163, v148
        v_fmac_f32 v52, v164, v148
        v_fmac_f32 v53, v165, v148
        v_fmac_f32 v54, v166, v148
        v_fmac_f32 v55, v167, v148
        v_fmac_f32 v56, v168, v148
        v_fmac_f32 v57, v169, v148
        v_fmac_f32 v58, v170, v148
        v_fmac_f32 v59, v171, v148
        v_fmac_f32 v60, v172, v148
        v_fmac_f32 v61, v173, v148
        v_fmac_f32 v62, v174, v148
        v_fmac_f32 v63, v175, v148
        v_fmac_f32 v64, v176, v148
        v_fmac_f32 v65, v177, v148
        v_fmac_f32 v66, v178, v148
        v_fmac_f32 v67, v179, v148
        v_fmac_f32 v68, v180, v148
        v_fmac_f32 v69, v181, v148
        v_fmac_f32 v70, v182, v148
        v_fmac_f32 v71, v183, v148
        v_fmac_f32 v72, v184, v148
        v_fmac_f32 v73, v185, v148
        v_fmac_f32 v74, v186, v148
        v_fmac_f32 v75, v187, v148
        v_fmac_f32 v76, v188, v148
        v_fmac_f32 v77, v189, v148
        v_fmac_f32 v78, v190, v148
        v_fmac_f32 v79, v191, v148
        v_fmac_f32 v80, v192, v148
        v_fmac_f32 v81, v193, v148
        v_fmac_f32 v82, v194, v148
        v_fmac_f32 v83, v195, v148
        v_fmac_f32 v84, v196, v148
        v_fmac_f32 v85, v197, v148
        v_fmac_f32 v86, v198, v148
        v_fmac_f32 v87, v199, v148
        v_fmac_f32 v88, v200, v148
        v_fmac_f32 v89, v201, v148
        v_fmac_f32 v90, v202, v148
        v_fmac_f32 v91, v203, v148
        v_fmac_f32 v92, v204, v148
        v_fmac_f32 v93, v205, v148
        v_fmac_f32 v94, v206, v148
        v_fmac_f32 v95, v207, v148
        v_fmac_f32 v96, v208, v148
        v_fmac_f32 v97, v209, v148
        v_fmac_f32 v98, v210, v148
        v_fmac_f32 v99, v211, v148
        v_fmac_f32 v100, v212, v148
        v_fmac_f32 v101, v213, v148
        v_fmac_f32 v102, v214, v148
        v_fmac_f32 v103, v215, v148
        global_load_dwordx2 v[150:151], v145, s[48:49] offset:512 scope:SCOPE_DEV
        global_load_dwordx4 v[152:155], v144, s[48:49] scope:SCOPE_DEV
        global_load_dwordx4 v[156:159], v144, s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        global_load_dwordx4 v[160:163], v144, s[48:49] scope:SCOPE_DEV
        global_load_dwordx4 v[164:167], v144, s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        global_load_dwordx4 v[168:171], v144, s[48:49] scope:SCOPE_DEV
        global_load_dwordx4 v[172:175], v144, s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        global_load_dwordx4 v[176:179], v144, s[48:49] scope:SCOPE_DEV
        global_load_dwordx4 v[180:183], v144, s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        global_load_dwordx4 v[184:187], v144, s[48:49] scope:SCOPE_DEV
        global_load_dwordx4 v[188:191], v144, s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        global_load_dwordx4 v[192:195], v144, s[48:49] scope:SCOPE_DEV
        global_load_dwordx4 v[196:199], v144, s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        global_load_dwordx4 v[200:203], v144, s[48:49] scope:SCOPE_DEV
        global_load_dwordx4 v[204:207], v144, s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        global_load_dwordx4 v[208:211], v144, s[48:49] scope:SCOPE_DEV
        global_load_dwordx4 v[212:215], v144, s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        s_wait_loadcnt 0x0
        v_sub_f32 v148, v150, v149
        v_mul_f32 v148, 0x3fb8aa3b, v148
        v_exp_f32 v148, v148
        s_nop 1
        v_fmac_f32 v129, v151, v148
        v_fmac_f32 v40, v152, v148
        v_fmac_f32 v41, v153, v148
        v_fmac_f32 v42, v154, v148
        v_fmac_f32 v43, v155, v148
        v_fmac_f32 v44, v156, v148
        v_fmac_f32 v45, v157, v148
        v_fmac_f32 v46, v158, v148
        v_fmac_f32 v47, v159, v148
        v_fmac_f32 v48, v160, v148
        v_fmac_f32 v49, v161, v148
        v_fmac_f32 v50, v162, v148
        v_fmac_f32 v51, v163, v148
        v_fmac_f32 v52, v164, v148
        v_fmac_f32 v53, v165, v148
        v_fmac_f32 v54, v166, v148
        v_fmac_f32 v55, v167, v148
        v_fmac_f32 v56, v168, v148
        v_fmac_f32 v57, v169, v148
        v_fmac_f32 v58, v170, v148
        v_fmac_f32 v59, v171, v148
        v_fmac_f32 v60, v172, v148
        v_fmac_f32 v61, v173, v148
        v_fmac_f32 v62, v174, v148
        v_fmac_f32 v63, v175, v148
        v_fmac_f32 v64, v176, v148
        v_fmac_f32 v65, v177, v148
        v_fmac_f32 v66, v178, v148
        v_fmac_f32 v67, v179, v148
        v_fmac_f32 v68, v180, v148
        v_fmac_f32 v69, v181, v148
        v_fmac_f32 v70, v182, v148
        v_fmac_f32 v71, v183, v148
        v_fmac_f32 v72, v184, v148
        v_fmac_f32 v73, v185, v148
        v_fmac_f32 v74, v186, v148
        v_fmac_f32 v75, v187, v148
        v_fmac_f32 v76, v188, v148
        v_fmac_f32 v77, v189, v148
        v_fmac_f32 v78, v190, v148
        v_fmac_f32 v79, v191, v148
        v_fmac_f32 v80, v192, v148
        v_fmac_f32 v81, v193, v148
        v_fmac_f32 v82, v194, v148
        v_fmac_f32 v83, v195, v148
        v_fmac_f32 v84, v196, v148
        v_fmac_f32 v85, v197, v148
        v_fmac_f32 v86, v198, v148
        v_fmac_f32 v87, v199, v148
        v_fmac_f32 v88, v200, v148
        v_fmac_f32 v89, v201, v148
        v_fmac_f32 v90, v202, v148
        v_fmac_f32 v91, v203, v148
        v_fmac_f32 v92, v204, v148
        v_fmac_f32 v93, v205, v148
        v_fmac_f32 v94, v206, v148
        v_fmac_f32 v95, v207, v148
        v_fmac_f32 v96, v208, v148
        v_fmac_f32 v97, v209, v148
        v_fmac_f32 v98, v210, v148
        v_fmac_f32 v99, v211, v148
        v_fmac_f32 v100, v212, v148
        v_fmac_f32 v101, v213, v148
        v_fmac_f32 v102, v214, v148
        v_fmac_f32 v103, v215, v148
        global_load_dwordx2 v[150:151], v145, s[48:49] offset:768 scope:SCOPE_DEV
        global_load_dwordx4 v[152:155], v144, s[48:49] scope:SCOPE_DEV
        global_load_dwordx4 v[156:159], v144, s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        global_load_dwordx4 v[160:163], v144, s[48:49] scope:SCOPE_DEV
        global_load_dwordx4 v[164:167], v144, s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        global_load_dwordx4 v[168:171], v144, s[48:49] scope:SCOPE_DEV
        global_load_dwordx4 v[172:175], v144, s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        global_load_dwordx4 v[176:179], v144, s[48:49] scope:SCOPE_DEV
        global_load_dwordx4 v[180:183], v144, s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        global_load_dwordx4 v[184:187], v144, s[48:49] scope:SCOPE_DEV
        global_load_dwordx4 v[188:191], v144, s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        global_load_dwordx4 v[192:195], v144, s[48:49] scope:SCOPE_DEV
        global_load_dwordx4 v[196:199], v144, s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        global_load_dwordx4 v[200:203], v144, s[48:49] scope:SCOPE_DEV
        global_load_dwordx4 v[204:207], v144, s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        global_load_dwordx4 v[208:211], v144, s[48:49] scope:SCOPE_DEV
        global_load_dwordx4 v[212:215], v144, s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        s_wait_loadcnt 0x0
        v_sub_f32 v148, v150, v149
        v_mul_f32 v148, 0x3fb8aa3b, v148
        v_exp_f32 v148, v148
        s_nop 1
        v_fmac_f32 v129, v151, v148
        v_fmac_f32 v40, v152, v148
        v_fmac_f32 v41, v153, v148
        v_fmac_f32 v42, v154, v148
        v_fmac_f32 v43, v155, v148
        v_fmac_f32 v44, v156, v148
        v_fmac_f32 v45, v157, v148
        v_fmac_f32 v46, v158, v148
        v_fmac_f32 v47, v159, v148
        v_fmac_f32 v48, v160, v148
        v_fmac_f32 v49, v161, v148
        v_fmac_f32 v50, v162, v148
        v_fmac_f32 v51, v163, v148
        v_fmac_f32 v52, v164, v148
        v_fmac_f32 v53, v165, v148
        v_fmac_f32 v54, v166, v148
        v_fmac_f32 v55, v167, v148
        v_fmac_f32 v56, v168, v148
        v_fmac_f32 v57, v169, v148
        v_fmac_f32 v58, v170, v148
        v_fmac_f32 v59, v171, v148
        v_fmac_f32 v60, v172, v148
        v_fmac_f32 v61, v173, v148
        v_fmac_f32 v62, v174, v148
        v_fmac_f32 v63, v175, v148
        v_fmac_f32 v64, v176, v148
        v_fmac_f32 v65, v177, v148
        v_fmac_f32 v66, v178, v148
        v_fmac_f32 v67, v179, v148
        v_fmac_f32 v68, v180, v148
        v_fmac_f32 v69, v181, v148
        v_fmac_f32 v70, v182, v148
        v_fmac_f32 v71, v183, v148
        v_fmac_f32 v72, v184, v148
        v_fmac_f32 v73, v185, v148
        v_fmac_f32 v74, v186, v148
        v_fmac_f32 v75, v187, v148
        v_fmac_f32 v76, v188, v148
        v_fmac_f32 v77, v189, v148
        v_fmac_f32 v78, v190, v148
        v_fmac_f32 v79, v191, v148
        v_fmac_f32 v80, v192, v148
        v_fmac_f32 v81, v193, v148
        v_fmac_f32 v82, v194, v148
        v_fmac_f32 v83, v195, v148
        v_fmac_f32 v84, v196, v148
        v_fmac_f32 v85, v197, v148
        v_fmac_f32 v86, v198, v148
        v_fmac_f32 v87, v199, v148
        v_fmac_f32 v88, v200, v148
        v_fmac_f32 v89, v201, v148
        v_fmac_f32 v90, v202, v148
        v_fmac_f32 v91, v203, v148
        v_fmac_f32 v92, v204, v148
        v_fmac_f32 v93, v205, v148
        v_fmac_f32 v94, v206, v148
        v_fmac_f32 v95, v207, v148
        v_fmac_f32 v96, v208, v148
        v_fmac_f32 v97, v209, v148
        v_fmac_f32 v98, v210, v148
        v_fmac_f32 v99, v211, v148
        v_fmac_f32 v100, v212, v148
        v_fmac_f32 v101, v213, v148
        v_fmac_f32 v102, v214, v148
        v_fmac_f32 v103, v215, v148
        global_load_dwordx2 v[150:151], v145, s[48:49] offset:1024 scope:SCOPE_DEV
        global_load_dwordx4 v[152:155], v144, s[48:49] scope:SCOPE_DEV
        global_load_dwordx4 v[156:159], v144, s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        global_load_dwordx4 v[160:163], v144, s[48:49] scope:SCOPE_DEV
        global_load_dwordx4 v[164:167], v144, s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        global_load_dwordx4 v[168:171], v144, s[48:49] scope:SCOPE_DEV
        global_load_dwordx4 v[172:175], v144, s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        global_load_dwordx4 v[176:179], v144, s[48:49] scope:SCOPE_DEV
        global_load_dwordx4 v[180:183], v144, s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        global_load_dwordx4 v[184:187], v144, s[48:49] scope:SCOPE_DEV
        global_load_dwordx4 v[188:191], v144, s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        global_load_dwordx4 v[192:195], v144, s[48:49] scope:SCOPE_DEV
        global_load_dwordx4 v[196:199], v144, s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        global_load_dwordx4 v[200:203], v144, s[48:49] scope:SCOPE_DEV
        global_load_dwordx4 v[204:207], v144, s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        global_load_dwordx4 v[208:211], v144, s[48:49] scope:SCOPE_DEV
        global_load_dwordx4 v[212:215], v144, s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        s_wait_loadcnt 0x0
        v_sub_f32 v148, v150, v149
        v_mul_f32 v148, 0x3fb8aa3b, v148
        v_exp_f32 v148, v148
        s_nop 1
        v_fmac_f32 v129, v151, v148
        v_fmac_f32 v40, v152, v148
        v_fmac_f32 v41, v153, v148
        v_fmac_f32 v42, v154, v148
        v_fmac_f32 v43, v155, v148
        v_fmac_f32 v44, v156, v148
        v_fmac_f32 v45, v157, v148
        v_fmac_f32 v46, v158, v148
        v_fmac_f32 v47, v159, v148
        v_fmac_f32 v48, v160, v148
        v_fmac_f32 v49, v161, v148
        v_fmac_f32 v50, v162, v148
        v_fmac_f32 v51, v163, v148
        v_fmac_f32 v52, v164, v148
        v_fmac_f32 v53, v165, v148
        v_fmac_f32 v54, v166, v148
        v_fmac_f32 v55, v167, v148
        v_fmac_f32 v56, v168, v148
        v_fmac_f32 v57, v169, v148
        v_fmac_f32 v58, v170, v148
        v_fmac_f32 v59, v171, v148
        v_fmac_f32 v60, v172, v148
        v_fmac_f32 v61, v173, v148
        v_fmac_f32 v62, v174, v148
        v_fmac_f32 v63, v175, v148
        v_fmac_f32 v64, v176, v148
        v_fmac_f32 v65, v177, v148
        v_fmac_f32 v66, v178, v148
        v_fmac_f32 v67, v179, v148
        v_fmac_f32 v68, v180, v148
        v_fmac_f32 v69, v181, v148
        v_fmac_f32 v70, v182, v148
        v_fmac_f32 v71, v183, v148
        v_fmac_f32 v72, v184, v148
        v_fmac_f32 v73, v185, v148
        v_fmac_f32 v74, v186, v148
        v_fmac_f32 v75, v187, v148
        v_fmac_f32 v76, v188, v148
        v_fmac_f32 v77, v189, v148
        v_fmac_f32 v78, v190, v148
        v_fmac_f32 v79, v191, v148
        v_fmac_f32 v80, v192, v148
        v_fmac_f32 v81, v193, v148
        v_fmac_f32 v82, v194, v148
        v_fmac_f32 v83, v195, v148
        v_fmac_f32 v84, v196, v148
        v_fmac_f32 v85, v197, v148
        v_fmac_f32 v86, v198, v148
        v_fmac_f32 v87, v199, v148
        v_fmac_f32 v88, v200, v148
        v_fmac_f32 v89, v201, v148
        v_fmac_f32 v90, v202, v148
        v_fmac_f32 v91, v203, v148
        v_fmac_f32 v92, v204, v148
        v_fmac_f32 v93, v205, v148
        v_fmac_f32 v94, v206, v148
        v_fmac_f32 v95, v207, v148
        v_fmac_f32 v96, v208, v148
        v_fmac_f32 v97, v209, v148
        v_fmac_f32 v98, v210, v148
        v_fmac_f32 v99, v211, v148
        v_fmac_f32 v100, v212, v148
        v_fmac_f32 v101, v213, v148
        v_fmac_f32 v102, v214, v148
        v_fmac_f32 v103, v215, v148
        global_load_dwordx2 v[150:151], v145, s[48:49] offset:1280 scope:SCOPE_DEV
        global_load_dwordx4 v[152:155], v144, s[48:49] scope:SCOPE_DEV
        global_load_dwordx4 v[156:159], v144, s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        global_load_dwordx4 v[160:163], v144, s[48:49] scope:SCOPE_DEV
        global_load_dwordx4 v[164:167], v144, s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        global_load_dwordx4 v[168:171], v144, s[48:49] scope:SCOPE_DEV
        global_load_dwordx4 v[172:175], v144, s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        global_load_dwordx4 v[176:179], v144, s[48:49] scope:SCOPE_DEV
        global_load_dwordx4 v[180:183], v144, s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        global_load_dwordx4 v[184:187], v144, s[48:49] scope:SCOPE_DEV
        global_load_dwordx4 v[188:191], v144, s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        global_load_dwordx4 v[192:195], v144, s[48:49] scope:SCOPE_DEV
        global_load_dwordx4 v[196:199], v144, s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        global_load_dwordx4 v[200:203], v144, s[48:49] scope:SCOPE_DEV
        global_load_dwordx4 v[204:207], v144, s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        global_load_dwordx4 v[208:211], v144, s[48:49] scope:SCOPE_DEV
        global_load_dwordx4 v[212:215], v144, s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        s_wait_loadcnt 0x0
        v_sub_f32 v148, v150, v149
        v_mul_f32 v148, 0x3fb8aa3b, v148
        v_exp_f32 v148, v148
        s_nop 1
        v_fmac_f32 v129, v151, v148
        v_fmac_f32 v40, v152, v148
        v_fmac_f32 v41, v153, v148
        v_fmac_f32 v42, v154, v148
        v_fmac_f32 v43, v155, v148
        v_fmac_f32 v44, v156, v148
        v_fmac_f32 v45, v157, v148
        v_fmac_f32 v46, v158, v148
        v_fmac_f32 v47, v159, v148
        v_fmac_f32 v48, v160, v148
        v_fmac_f32 v49, v161, v148
        v_fmac_f32 v50, v162, v148
        v_fmac_f32 v51, v163, v148
        v_fmac_f32 v52, v164, v148
        v_fmac_f32 v53, v165, v148
        v_fmac_f32 v54, v166, v148
        v_fmac_f32 v55, v167, v148
        v_fmac_f32 v56, v168, v148
        v_fmac_f32 v57, v169, v148
        v_fmac_f32 v58, v170, v148
        v_fmac_f32 v59, v171, v148
        v_fmac_f32 v60, v172, v148
        v_fmac_f32 v61, v173, v148
        v_fmac_f32 v62, v174, v148
        v_fmac_f32 v63, v175, v148
        v_fmac_f32 v64, v176, v148
        v_fmac_f32 v65, v177, v148
        v_fmac_f32 v66, v178, v148
        v_fmac_f32 v67, v179, v148
        v_fmac_f32 v68, v180, v148
        v_fmac_f32 v69, v181, v148
        v_fmac_f32 v70, v182, v148
        v_fmac_f32 v71, v183, v148
        v_fmac_f32 v72, v184, v148
        v_fmac_f32 v73, v185, v148
        v_fmac_f32 v74, v186, v148
        v_fmac_f32 v75, v187, v148
        v_fmac_f32 v76, v188, v148
        v_fmac_f32 v77, v189, v148
        v_fmac_f32 v78, v190, v148
        v_fmac_f32 v79, v191, v148
        v_fmac_f32 v80, v192, v148
        v_fmac_f32 v81, v193, v148
        v_fmac_f32 v82, v194, v148
        v_fmac_f32 v83, v195, v148
        v_fmac_f32 v84, v196, v148
        v_fmac_f32 v85, v197, v148
        v_fmac_f32 v86, v198, v148
        v_fmac_f32 v87, v199, v148
        v_fmac_f32 v88, v200, v148
        v_fmac_f32 v89, v201, v148
        v_fmac_f32 v90, v202, v148
        v_fmac_f32 v91, v203, v148
        v_fmac_f32 v92, v204, v148
        v_fmac_f32 v93, v205, v148
        v_fmac_f32 v94, v206, v148
        v_fmac_f32 v95, v207, v148
        v_fmac_f32 v96, v208, v148
        v_fmac_f32 v97, v209, v148
        v_fmac_f32 v98, v210, v148
        v_fmac_f32 v99, v211, v148
        v_fmac_f32 v100, v212, v148
        v_fmac_f32 v101, v213, v148
        v_fmac_f32 v102, v214, v148
        v_fmac_f32 v103, v215, v148
        global_load_dwordx2 v[150:151], v145, s[48:49] offset:1536 scope:SCOPE_DEV
        global_load_dwordx4 v[152:155], v144, s[48:49] scope:SCOPE_DEV
        global_load_dwordx4 v[156:159], v144, s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        global_load_dwordx4 v[160:163], v144, s[48:49] scope:SCOPE_DEV
        global_load_dwordx4 v[164:167], v144, s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        global_load_dwordx4 v[168:171], v144, s[48:49] scope:SCOPE_DEV
        global_load_dwordx4 v[172:175], v144, s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        global_load_dwordx4 v[176:179], v144, s[48:49] scope:SCOPE_DEV
        global_load_dwordx4 v[180:183], v144, s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        global_load_dwordx4 v[184:187], v144, s[48:49] scope:SCOPE_DEV
        global_load_dwordx4 v[188:191], v144, s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        global_load_dwordx4 v[192:195], v144, s[48:49] scope:SCOPE_DEV
        global_load_dwordx4 v[196:199], v144, s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        global_load_dwordx4 v[200:203], v144, s[48:49] scope:SCOPE_DEV
        global_load_dwordx4 v[204:207], v144, s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        global_load_dwordx4 v[208:211], v144, s[48:49] scope:SCOPE_DEV
        global_load_dwordx4 v[212:215], v144, s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        s_wait_loadcnt 0x0
        v_sub_f32 v148, v150, v149
        v_mul_f32 v148, 0x3fb8aa3b, v148
        v_exp_f32 v148, v148
        s_nop 1
        v_fmac_f32 v129, v151, v148
        v_fmac_f32 v40, v152, v148
        v_fmac_f32 v41, v153, v148
        v_fmac_f32 v42, v154, v148
        v_fmac_f32 v43, v155, v148
        v_fmac_f32 v44, v156, v148
        v_fmac_f32 v45, v157, v148
        v_fmac_f32 v46, v158, v148
        v_fmac_f32 v47, v159, v148
        v_fmac_f32 v48, v160, v148
        v_fmac_f32 v49, v161, v148
        v_fmac_f32 v50, v162, v148
        v_fmac_f32 v51, v163, v148
        v_fmac_f32 v52, v164, v148
        v_fmac_f32 v53, v165, v148
        v_fmac_f32 v54, v166, v148
        v_fmac_f32 v55, v167, v148
        v_fmac_f32 v56, v168, v148
        v_fmac_f32 v57, v169, v148
        v_fmac_f32 v58, v170, v148
        v_fmac_f32 v59, v171, v148
        v_fmac_f32 v60, v172, v148
        v_fmac_f32 v61, v173, v148
        v_fmac_f32 v62, v174, v148
        v_fmac_f32 v63, v175, v148
        v_fmac_f32 v64, v176, v148
        v_fmac_f32 v65, v177, v148
        v_fmac_f32 v66, v178, v148
        v_fmac_f32 v67, v179, v148
        v_fmac_f32 v68, v180, v148
        v_fmac_f32 v69, v181, v148
        v_fmac_f32 v70, v182, v148
        v_fmac_f32 v71, v183, v148
        v_fmac_f32 v72, v184, v148
        v_fmac_f32 v73, v185, v148
        v_fmac_f32 v74, v186, v148
        v_fmac_f32 v75, v187, v148
        v_fmac_f32 v76, v188, v148
        v_fmac_f32 v77, v189, v148
        v_fmac_f32 v78, v190, v148
        v_fmac_f32 v79, v191, v148
        v_fmac_f32 v80, v192, v148
        v_fmac_f32 v81, v193, v148
        v_fmac_f32 v82, v194, v148
        v_fmac_f32 v83, v195, v148
        v_fmac_f32 v84, v196, v148
        v_fmac_f32 v85, v197, v148
        v_fmac_f32 v86, v198, v148
        v_fmac_f32 v87, v199, v148
        v_fmac_f32 v88, v200, v148
        v_fmac_f32 v89, v201, v148
        v_fmac_f32 v90, v202, v148
        v_fmac_f32 v91, v203, v148
        v_fmac_f32 v92, v204, v148
        v_fmac_f32 v93, v205, v148
        v_fmac_f32 v94, v206, v148
        v_fmac_f32 v95, v207, v148
        v_fmac_f32 v96, v208, v148
        v_fmac_f32 v97, v209, v148
        v_fmac_f32 v98, v210, v148
        v_fmac_f32 v99, v211, v148
        v_fmac_f32 v100, v212, v148
        v_fmac_f32 v101, v213, v148
        v_fmac_f32 v102, v214, v148
        v_fmac_f32 v103, v215, v148
        global_load_dwordx2 v[150:151], v145, s[48:49] offset:1792 scope:SCOPE_DEV
        global_load_dwordx4 v[152:155], v144, s[48:49] scope:SCOPE_DEV
        global_load_dwordx4 v[156:159], v144, s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        global_load_dwordx4 v[160:163], v144, s[48:49] scope:SCOPE_DEV
        global_load_dwordx4 v[164:167], v144, s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        global_load_dwordx4 v[168:171], v144, s[48:49] scope:SCOPE_DEV
        global_load_dwordx4 v[172:175], v144, s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        global_load_dwordx4 v[176:179], v144, s[48:49] scope:SCOPE_DEV
        global_load_dwordx4 v[180:183], v144, s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        global_load_dwordx4 v[184:187], v144, s[48:49] scope:SCOPE_DEV
        global_load_dwordx4 v[188:191], v144, s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        global_load_dwordx4 v[192:195], v144, s[48:49] scope:SCOPE_DEV
        global_load_dwordx4 v[196:199], v144, s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        global_load_dwordx4 v[200:203], v144, s[48:49] scope:SCOPE_DEV
        global_load_dwordx4 v[204:207], v144, s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        global_load_dwordx4 v[208:211], v144, s[48:49] scope:SCOPE_DEV
        global_load_dwordx4 v[212:215], v144, s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        s_wait_loadcnt 0x0
        v_sub_f32 v148, v150, v149
        v_mul_f32 v148, 0x3fb8aa3b, v148
        v_exp_f32 v148, v148
        s_nop 1
        v_fmac_f32 v129, v151, v148
        v_fmac_f32 v40, v152, v148
        v_fmac_f32 v41, v153, v148
        v_fmac_f32 v42, v154, v148
        v_fmac_f32 v43, v155, v148
        v_fmac_f32 v44, v156, v148
        v_fmac_f32 v45, v157, v148
        v_fmac_f32 v46, v158, v148
        v_fmac_f32 v47, v159, v148
        v_fmac_f32 v48, v160, v148
        v_fmac_f32 v49, v161, v148
        v_fmac_f32 v50, v162, v148
        v_fmac_f32 v51, v163, v148
        v_fmac_f32 v52, v164, v148
        v_fmac_f32 v53, v165, v148
        v_fmac_f32 v54, v166, v148
        v_fmac_f32 v55, v167, v148
        v_fmac_f32 v56, v168, v148
        v_fmac_f32 v57, v169, v148
        v_fmac_f32 v58, v170, v148
        v_fmac_f32 v59, v171, v148
        v_fmac_f32 v60, v172, v148
        v_fmac_f32 v61, v173, v148
        v_fmac_f32 v62, v174, v148
        v_fmac_f32 v63, v175, v148
        v_fmac_f32 v64, v176, v148
        v_fmac_f32 v65, v177, v148
        v_fmac_f32 v66, v178, v148
        v_fmac_f32 v67, v179, v148
        v_fmac_f32 v68, v180, v148
        v_fmac_f32 v69, v181, v148
        v_fmac_f32 v70, v182, v148
        v_fmac_f32 v71, v183, v148
        v_fmac_f32 v72, v184, v148
        v_fmac_f32 v73, v185, v148
        v_fmac_f32 v74, v186, v148
        v_fmac_f32 v75, v187, v148
        v_fmac_f32 v76, v188, v148
        v_fmac_f32 v77, v189, v148
        v_fmac_f32 v78, v190, v148
        v_fmac_f32 v79, v191, v148
        v_fmac_f32 v80, v192, v148
        v_fmac_f32 v81, v193, v148
        v_fmac_f32 v82, v194, v148
        v_fmac_f32 v83, v195, v148
        v_fmac_f32 v84, v196, v148
        v_fmac_f32 v85, v197, v148
        v_fmac_f32 v86, v198, v148
        v_fmac_f32 v87, v199, v148
        v_fmac_f32 v88, v200, v148
        v_fmac_f32 v89, v201, v148
        v_fmac_f32 v90, v202, v148
        v_fmac_f32 v91, v203, v148
        v_fmac_f32 v92, v204, v148
        v_fmac_f32 v93, v205, v148
        v_fmac_f32 v94, v206, v148
        v_fmac_f32 v95, v207, v148
        v_fmac_f32 v96, v208, v148
        v_fmac_f32 v97, v209, v148
        v_fmac_f32 v98, v210, v148
        v_fmac_f32 v99, v211, v148
        v_fmac_f32 v100, v212, v148
        v_fmac_f32 v101, v213, v148
        v_fmac_f32 v102, v214, v148
        v_fmac_f32 v103, v215, v148
        global_load_dwordx2 v[150:151], v145, s[48:49] offset:2048 scope:SCOPE_DEV
        global_load_dwordx4 v[152:155], v144, s[48:49] scope:SCOPE_DEV
        global_load_dwordx4 v[156:159], v144, s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        global_load_dwordx4 v[160:163], v144, s[48:49] scope:SCOPE_DEV
        global_load_dwordx4 v[164:167], v144, s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        global_load_dwordx4 v[168:171], v144, s[48:49] scope:SCOPE_DEV
        global_load_dwordx4 v[172:175], v144, s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        global_load_dwordx4 v[176:179], v144, s[48:49] scope:SCOPE_DEV
        global_load_dwordx4 v[180:183], v144, s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        global_load_dwordx4 v[184:187], v144, s[48:49] scope:SCOPE_DEV
        global_load_dwordx4 v[188:191], v144, s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        global_load_dwordx4 v[192:195], v144, s[48:49] scope:SCOPE_DEV
        global_load_dwordx4 v[196:199], v144, s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        global_load_dwordx4 v[200:203], v144, s[48:49] scope:SCOPE_DEV
        global_load_dwordx4 v[204:207], v144, s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        global_load_dwordx4 v[208:211], v144, s[48:49] scope:SCOPE_DEV
        global_load_dwordx4 v[212:215], v144, s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        s_wait_loadcnt 0x0
        v_sub_f32 v148, v150, v149
        v_mul_f32 v148, 0x3fb8aa3b, v148
        v_exp_f32 v148, v148
        s_nop 1
        v_fmac_f32 v129, v151, v148
        v_fmac_f32 v40, v152, v148
        v_fmac_f32 v41, v153, v148
        v_fmac_f32 v42, v154, v148
        v_fmac_f32 v43, v155, v148
        v_fmac_f32 v44, v156, v148
        v_fmac_f32 v45, v157, v148
        v_fmac_f32 v46, v158, v148
        v_fmac_f32 v47, v159, v148
        v_fmac_f32 v48, v160, v148
        v_fmac_f32 v49, v161, v148
        v_fmac_f32 v50, v162, v148
        v_fmac_f32 v51, v163, v148
        v_fmac_f32 v52, v164, v148
        v_fmac_f32 v53, v165, v148
        v_fmac_f32 v54, v166, v148
        v_fmac_f32 v55, v167, v148
        v_fmac_f32 v56, v168, v148
        v_fmac_f32 v57, v169, v148
        v_fmac_f32 v58, v170, v148
        v_fmac_f32 v59, v171, v148
        v_fmac_f32 v60, v172, v148
        v_fmac_f32 v61, v173, v148
        v_fmac_f32 v62, v174, v148
        v_fmac_f32 v63, v175, v148
        v_fmac_f32 v64, v176, v148
        v_fmac_f32 v65, v177, v148
        v_fmac_f32 v66, v178, v148
        v_fmac_f32 v67, v179, v148
        v_fmac_f32 v68, v180, v148
        v_fmac_f32 v69, v181, v148
        v_fmac_f32 v70, v182, v148
        v_fmac_f32 v71, v183, v148
        v_fmac_f32 v72, v184, v148
        v_fmac_f32 v73, v185, v148
        v_fmac_f32 v74, v186, v148
        v_fmac_f32 v75, v187, v148
        v_fmac_f32 v76, v188, v148
        v_fmac_f32 v77, v189, v148
        v_fmac_f32 v78, v190, v148
        v_fmac_f32 v79, v191, v148
        v_fmac_f32 v80, v192, v148
        v_fmac_f32 v81, v193, v148
        v_fmac_f32 v82, v194, v148
        v_fmac_f32 v83, v195, v148
        v_fmac_f32 v84, v196, v148
        v_fmac_f32 v85, v197, v148
        v_fmac_f32 v86, v198, v148
        v_fmac_f32 v87, v199, v148
        v_fmac_f32 v88, v200, v148
        v_fmac_f32 v89, v201, v148
        v_fmac_f32 v90, v202, v148
        v_fmac_f32 v91, v203, v148
        v_fmac_f32 v92, v204, v148
        v_fmac_f32 v93, v205, v148
        v_fmac_f32 v94, v206, v148
        v_fmac_f32 v95, v207, v148
        v_fmac_f32 v96, v208, v148
        v_fmac_f32 v97, v209, v148
        v_fmac_f32 v98, v210, v148
        v_fmac_f32 v99, v211, v148
        v_fmac_f32 v100, v212, v148
        v_fmac_f32 v101, v213, v148
        v_fmac_f32 v102, v214, v148
        v_fmac_f32 v103, v215, v148
        global_load_dwordx2 v[150:151], v145, s[48:49] offset:2304 scope:SCOPE_DEV
        global_load_dwordx4 v[152:155], v144, s[48:49] scope:SCOPE_DEV
        global_load_dwordx4 v[156:159], v144, s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        global_load_dwordx4 v[160:163], v144, s[48:49] scope:SCOPE_DEV
        global_load_dwordx4 v[164:167], v144, s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        global_load_dwordx4 v[168:171], v144, s[48:49] scope:SCOPE_DEV
        global_load_dwordx4 v[172:175], v144, s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        global_load_dwordx4 v[176:179], v144, s[48:49] scope:SCOPE_DEV
        global_load_dwordx4 v[180:183], v144, s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        global_load_dwordx4 v[184:187], v144, s[48:49] scope:SCOPE_DEV
        global_load_dwordx4 v[188:191], v144, s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        global_load_dwordx4 v[192:195], v144, s[48:49] scope:SCOPE_DEV
        global_load_dwordx4 v[196:199], v144, s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        global_load_dwordx4 v[200:203], v144, s[48:49] scope:SCOPE_DEV
        global_load_dwordx4 v[204:207], v144, s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        global_load_dwordx4 v[208:211], v144, s[48:49] scope:SCOPE_DEV
        global_load_dwordx4 v[212:215], v144, s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        s_wait_loadcnt 0x0
        v_sub_f32 v148, v150, v149
        v_mul_f32 v148, 0x3fb8aa3b, v148
        v_exp_f32 v148, v148
        s_nop 1
        v_fmac_f32 v129, v151, v148
        v_fmac_f32 v40, v152, v148
        v_fmac_f32 v41, v153, v148
        v_fmac_f32 v42, v154, v148
        v_fmac_f32 v43, v155, v148
        v_fmac_f32 v44, v156, v148
        v_fmac_f32 v45, v157, v148
        v_fmac_f32 v46, v158, v148
        v_fmac_f32 v47, v159, v148
        v_fmac_f32 v48, v160, v148
        v_fmac_f32 v49, v161, v148
        v_fmac_f32 v50, v162, v148
        v_fmac_f32 v51, v163, v148
        v_fmac_f32 v52, v164, v148
        v_fmac_f32 v53, v165, v148
        v_fmac_f32 v54, v166, v148
        v_fmac_f32 v55, v167, v148
        v_fmac_f32 v56, v168, v148
        v_fmac_f32 v57, v169, v148
        v_fmac_f32 v58, v170, v148
        v_fmac_f32 v59, v171, v148
        v_fmac_f32 v60, v172, v148
        v_fmac_f32 v61, v173, v148
        v_fmac_f32 v62, v174, v148
        v_fmac_f32 v63, v175, v148
        v_fmac_f32 v64, v176, v148
        v_fmac_f32 v65, v177, v148
        v_fmac_f32 v66, v178, v148
        v_fmac_f32 v67, v179, v148
        v_fmac_f32 v68, v180, v148
        v_fmac_f32 v69, v181, v148
        v_fmac_f32 v70, v182, v148
        v_fmac_f32 v71, v183, v148
        v_fmac_f32 v72, v184, v148
        v_fmac_f32 v73, v185, v148
        v_fmac_f32 v74, v186, v148
        v_fmac_f32 v75, v187, v148
        v_fmac_f32 v76, v188, v148
        v_fmac_f32 v77, v189, v148
        v_fmac_f32 v78, v190, v148
        v_fmac_f32 v79, v191, v148
        v_fmac_f32 v80, v192, v148
        v_fmac_f32 v81, v193, v148
        v_fmac_f32 v82, v194, v148
        v_fmac_f32 v83, v195, v148
        v_fmac_f32 v84, v196, v148
        v_fmac_f32 v85, v197, v148
        v_fmac_f32 v86, v198, v148
        v_fmac_f32 v87, v199, v148
        v_fmac_f32 v88, v200, v148
        v_fmac_f32 v89, v201, v148
        v_fmac_f32 v90, v202, v148
        v_fmac_f32 v91, v203, v148
        v_fmac_f32 v92, v204, v148
        v_fmac_f32 v93, v205, v148
        v_fmac_f32 v94, v206, v148
        v_fmac_f32 v95, v207, v148
        v_fmac_f32 v96, v208, v148
        v_fmac_f32 v97, v209, v148
        v_fmac_f32 v98, v210, v148
        v_fmac_f32 v99, v211, v148
        v_fmac_f32 v100, v212, v148
        v_fmac_f32 v101, v213, v148
        v_fmac_f32 v102, v214, v148
        v_fmac_f32 v103, v215, v148
        global_load_dwordx2 v[150:151], v145, s[48:49] offset:2560 scope:SCOPE_DEV
        global_load_dwordx4 v[152:155], v144, s[48:49] scope:SCOPE_DEV
        global_load_dwordx4 v[156:159], v144, s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        global_load_dwordx4 v[160:163], v144, s[48:49] scope:SCOPE_DEV
        global_load_dwordx4 v[164:167], v144, s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        global_load_dwordx4 v[168:171], v144, s[48:49] scope:SCOPE_DEV
        global_load_dwordx4 v[172:175], v144, s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        global_load_dwordx4 v[176:179], v144, s[48:49] scope:SCOPE_DEV
        global_load_dwordx4 v[180:183], v144, s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        global_load_dwordx4 v[184:187], v144, s[48:49] scope:SCOPE_DEV
        global_load_dwordx4 v[188:191], v144, s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        global_load_dwordx4 v[192:195], v144, s[48:49] scope:SCOPE_DEV
        global_load_dwordx4 v[196:199], v144, s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        global_load_dwordx4 v[200:203], v144, s[48:49] scope:SCOPE_DEV
        global_load_dwordx4 v[204:207], v144, s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        global_load_dwordx4 v[208:211], v144, s[48:49] scope:SCOPE_DEV
        global_load_dwordx4 v[212:215], v144, s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        s_wait_loadcnt 0x0
        v_sub_f32 v148, v150, v149
        v_mul_f32 v148, 0x3fb8aa3b, v148
        v_exp_f32 v148, v148
        s_nop 1
        v_fmac_f32 v129, v151, v148
        v_fmac_f32 v40, v152, v148
        v_fmac_f32 v41, v153, v148
        v_fmac_f32 v42, v154, v148
        v_fmac_f32 v43, v155, v148
        v_fmac_f32 v44, v156, v148
        v_fmac_f32 v45, v157, v148
        v_fmac_f32 v46, v158, v148
        v_fmac_f32 v47, v159, v148
        v_fmac_f32 v48, v160, v148
        v_fmac_f32 v49, v161, v148
        v_fmac_f32 v50, v162, v148
        v_fmac_f32 v51, v163, v148
        v_fmac_f32 v52, v164, v148
        v_fmac_f32 v53, v165, v148
        v_fmac_f32 v54, v166, v148
        v_fmac_f32 v55, v167, v148
        v_fmac_f32 v56, v168, v148
        v_fmac_f32 v57, v169, v148
        v_fmac_f32 v58, v170, v148
        v_fmac_f32 v59, v171, v148
        v_fmac_f32 v60, v172, v148
        v_fmac_f32 v61, v173, v148
        v_fmac_f32 v62, v174, v148
        v_fmac_f32 v63, v175, v148
        v_fmac_f32 v64, v176, v148
        v_fmac_f32 v65, v177, v148
        v_fmac_f32 v66, v178, v148
        v_fmac_f32 v67, v179, v148
        v_fmac_f32 v68, v180, v148
        v_fmac_f32 v69, v181, v148
        v_fmac_f32 v70, v182, v148
        v_fmac_f32 v71, v183, v148
        v_fmac_f32 v72, v184, v148
        v_fmac_f32 v73, v185, v148
        v_fmac_f32 v74, v186, v148
        v_fmac_f32 v75, v187, v148
        v_fmac_f32 v76, v188, v148
        v_fmac_f32 v77, v189, v148
        v_fmac_f32 v78, v190, v148
        v_fmac_f32 v79, v191, v148
        v_fmac_f32 v80, v192, v148
        v_fmac_f32 v81, v193, v148
        v_fmac_f32 v82, v194, v148
        v_fmac_f32 v83, v195, v148
        v_fmac_f32 v84, v196, v148
        v_fmac_f32 v85, v197, v148
        v_fmac_f32 v86, v198, v148
        v_fmac_f32 v87, v199, v148
        v_fmac_f32 v88, v200, v148
        v_fmac_f32 v89, v201, v148
        v_fmac_f32 v90, v202, v148
        v_fmac_f32 v91, v203, v148
        v_fmac_f32 v92, v204, v148
        v_fmac_f32 v93, v205, v148
        v_fmac_f32 v94, v206, v148
        v_fmac_f32 v95, v207, v148
        v_fmac_f32 v96, v208, v148
        v_fmac_f32 v97, v209, v148
        v_fmac_f32 v98, v210, v148
        v_fmac_f32 v99, v211, v148
        v_fmac_f32 v100, v212, v148
        v_fmac_f32 v101, v213, v148
        v_fmac_f32 v102, v214, v148
        v_fmac_f32 v103, v215, v148
        global_load_dwordx2 v[150:151], v145, s[48:49] offset:2816 scope:SCOPE_DEV
        global_load_dwordx4 v[152:155], v144, s[48:49] scope:SCOPE_DEV
        global_load_dwordx4 v[156:159], v144, s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        global_load_dwordx4 v[160:163], v144, s[48:49] scope:SCOPE_DEV
        global_load_dwordx4 v[164:167], v144, s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        global_load_dwordx4 v[168:171], v144, s[48:49] scope:SCOPE_DEV
        global_load_dwordx4 v[172:175], v144, s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        global_load_dwordx4 v[176:179], v144, s[48:49] scope:SCOPE_DEV
        global_load_dwordx4 v[180:183], v144, s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        global_load_dwordx4 v[184:187], v144, s[48:49] scope:SCOPE_DEV
        global_load_dwordx4 v[188:191], v144, s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        global_load_dwordx4 v[192:195], v144, s[48:49] scope:SCOPE_DEV
        global_load_dwordx4 v[196:199], v144, s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        global_load_dwordx4 v[200:203], v144, s[48:49] scope:SCOPE_DEV
        global_load_dwordx4 v[204:207], v144, s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        global_load_dwordx4 v[208:211], v144, s[48:49] scope:SCOPE_DEV
        global_load_dwordx4 v[212:215], v144, s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        s_wait_loadcnt 0x0
        v_sub_f32 v148, v150, v149
        v_mul_f32 v148, 0x3fb8aa3b, v148
        v_exp_f32 v148, v148
        s_nop 1
        v_fmac_f32 v129, v151, v148
        v_fmac_f32 v40, v152, v148
        v_fmac_f32 v41, v153, v148
        v_fmac_f32 v42, v154, v148
        v_fmac_f32 v43, v155, v148
        v_fmac_f32 v44, v156, v148
        v_fmac_f32 v45, v157, v148
        v_fmac_f32 v46, v158, v148
        v_fmac_f32 v47, v159, v148
        v_fmac_f32 v48, v160, v148
        v_fmac_f32 v49, v161, v148
        v_fmac_f32 v50, v162, v148
        v_fmac_f32 v51, v163, v148
        v_fmac_f32 v52, v164, v148
        v_fmac_f32 v53, v165, v148
        v_fmac_f32 v54, v166, v148
        v_fmac_f32 v55, v167, v148
        v_fmac_f32 v56, v168, v148
        v_fmac_f32 v57, v169, v148
        v_fmac_f32 v58, v170, v148
        v_fmac_f32 v59, v171, v148
        v_fmac_f32 v60, v172, v148
        v_fmac_f32 v61, v173, v148
        v_fmac_f32 v62, v174, v148
        v_fmac_f32 v63, v175, v148
        v_fmac_f32 v64, v176, v148
        v_fmac_f32 v65, v177, v148
        v_fmac_f32 v66, v178, v148
        v_fmac_f32 v67, v179, v148
        v_fmac_f32 v68, v180, v148
        v_fmac_f32 v69, v181, v148
        v_fmac_f32 v70, v182, v148
        v_fmac_f32 v71, v183, v148
        v_fmac_f32 v72, v184, v148
        v_fmac_f32 v73, v185, v148
        v_fmac_f32 v74, v186, v148
        v_fmac_f32 v75, v187, v148
        v_fmac_f32 v76, v188, v148
        v_fmac_f32 v77, v189, v148
        v_fmac_f32 v78, v190, v148
        v_fmac_f32 v79, v191, v148
        v_fmac_f32 v80, v192, v148
        v_fmac_f32 v81, v193, v148
        v_fmac_f32 v82, v194, v148
        v_fmac_f32 v83, v195, v148
        v_fmac_f32 v84, v196, v148
        v_fmac_f32 v85, v197, v148
        v_fmac_f32 v86, v198, v148
        v_fmac_f32 v87, v199, v148
        v_fmac_f32 v88, v200, v148
        v_fmac_f32 v89, v201, v148
        v_fmac_f32 v90, v202, v148
        v_fmac_f32 v91, v203, v148
        v_fmac_f32 v92, v204, v148
        v_fmac_f32 v93, v205, v148
        v_fmac_f32 v94, v206, v148
        v_fmac_f32 v95, v207, v148
        v_fmac_f32 v96, v208, v148
        v_fmac_f32 v97, v209, v148
        v_fmac_f32 v98, v210, v148
        v_fmac_f32 v99, v211, v148
        v_fmac_f32 v100, v212, v148
        v_fmac_f32 v101, v213, v148
        v_fmac_f32 v102, v214, v148
        v_fmac_f32 v103, v215, v148
        global_load_dwordx2 v[150:151], v145, s[48:49] offset:3072 scope:SCOPE_DEV
        global_load_dwordx4 v[152:155], v144, s[48:49] scope:SCOPE_DEV
        global_load_dwordx4 v[156:159], v144, s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        global_load_dwordx4 v[160:163], v144, s[48:49] scope:SCOPE_DEV
        global_load_dwordx4 v[164:167], v144, s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        global_load_dwordx4 v[168:171], v144, s[48:49] scope:SCOPE_DEV
        global_load_dwordx4 v[172:175], v144, s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        global_load_dwordx4 v[176:179], v144, s[48:49] scope:SCOPE_DEV
        global_load_dwordx4 v[180:183], v144, s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        global_load_dwordx4 v[184:187], v144, s[48:49] scope:SCOPE_DEV
        global_load_dwordx4 v[188:191], v144, s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        global_load_dwordx4 v[192:195], v144, s[48:49] scope:SCOPE_DEV
        global_load_dwordx4 v[196:199], v144, s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        global_load_dwordx4 v[200:203], v144, s[48:49] scope:SCOPE_DEV
        global_load_dwordx4 v[204:207], v144, s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        global_load_dwordx4 v[208:211], v144, s[48:49] scope:SCOPE_DEV
        global_load_dwordx4 v[212:215], v144, s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        s_wait_loadcnt 0x0
        v_sub_f32 v148, v150, v149
        v_mul_f32 v148, 0x3fb8aa3b, v148
        v_exp_f32 v148, v148
        s_nop 1
        v_fmac_f32 v129, v151, v148
        v_fmac_f32 v40, v152, v148
        v_fmac_f32 v41, v153, v148
        v_fmac_f32 v42, v154, v148
        v_fmac_f32 v43, v155, v148
        v_fmac_f32 v44, v156, v148
        v_fmac_f32 v45, v157, v148
        v_fmac_f32 v46, v158, v148
        v_fmac_f32 v47, v159, v148
        v_fmac_f32 v48, v160, v148
        v_fmac_f32 v49, v161, v148
        v_fmac_f32 v50, v162, v148
        v_fmac_f32 v51, v163, v148
        v_fmac_f32 v52, v164, v148
        v_fmac_f32 v53, v165, v148
        v_fmac_f32 v54, v166, v148
        v_fmac_f32 v55, v167, v148
        v_fmac_f32 v56, v168, v148
        v_fmac_f32 v57, v169, v148
        v_fmac_f32 v58, v170, v148
        v_fmac_f32 v59, v171, v148
        v_fmac_f32 v60, v172, v148
        v_fmac_f32 v61, v173, v148
        v_fmac_f32 v62, v174, v148
        v_fmac_f32 v63, v175, v148
        v_fmac_f32 v64, v176, v148
        v_fmac_f32 v65, v177, v148
        v_fmac_f32 v66, v178, v148
        v_fmac_f32 v67, v179, v148
        v_fmac_f32 v68, v180, v148
        v_fmac_f32 v69, v181, v148
        v_fmac_f32 v70, v182, v148
        v_fmac_f32 v71, v183, v148
        v_fmac_f32 v72, v184, v148
        v_fmac_f32 v73, v185, v148
        v_fmac_f32 v74, v186, v148
        v_fmac_f32 v75, v187, v148
        v_fmac_f32 v76, v188, v148
        v_fmac_f32 v77, v189, v148
        v_fmac_f32 v78, v190, v148
        v_fmac_f32 v79, v191, v148
        v_fmac_f32 v80, v192, v148
        v_fmac_f32 v81, v193, v148
        v_fmac_f32 v82, v194, v148
        v_fmac_f32 v83, v195, v148
        v_fmac_f32 v84, v196, v148
        v_fmac_f32 v85, v197, v148
        v_fmac_f32 v86, v198, v148
        v_fmac_f32 v87, v199, v148
        v_fmac_f32 v88, v200, v148
        v_fmac_f32 v89, v201, v148
        v_fmac_f32 v90, v202, v148
        v_fmac_f32 v91, v203, v148
        v_fmac_f32 v92, v204, v148
        v_fmac_f32 v93, v205, v148
        v_fmac_f32 v94, v206, v148
        v_fmac_f32 v95, v207, v148
        v_fmac_f32 v96, v208, v148
        v_fmac_f32 v97, v209, v148
        v_fmac_f32 v98, v210, v148
        v_fmac_f32 v99, v211, v148
        v_fmac_f32 v100, v212, v148
        v_fmac_f32 v101, v213, v148
        v_fmac_f32 v102, v214, v148
        v_fmac_f32 v103, v215, v148
        global_load_dwordx2 v[150:151], v145, s[48:49] offset:3328 scope:SCOPE_DEV
        global_load_dwordx4 v[152:155], v144, s[48:49] scope:SCOPE_DEV
        global_load_dwordx4 v[156:159], v144, s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        global_load_dwordx4 v[160:163], v144, s[48:49] scope:SCOPE_DEV
        global_load_dwordx4 v[164:167], v144, s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        global_load_dwordx4 v[168:171], v144, s[48:49] scope:SCOPE_DEV
        global_load_dwordx4 v[172:175], v144, s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        global_load_dwordx4 v[176:179], v144, s[48:49] scope:SCOPE_DEV
        global_load_dwordx4 v[180:183], v144, s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        global_load_dwordx4 v[184:187], v144, s[48:49] scope:SCOPE_DEV
        global_load_dwordx4 v[188:191], v144, s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        global_load_dwordx4 v[192:195], v144, s[48:49] scope:SCOPE_DEV
        global_load_dwordx4 v[196:199], v144, s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        global_load_dwordx4 v[200:203], v144, s[48:49] scope:SCOPE_DEV
        global_load_dwordx4 v[204:207], v144, s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        global_load_dwordx4 v[208:211], v144, s[48:49] scope:SCOPE_DEV
        global_load_dwordx4 v[212:215], v144, s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        s_wait_loadcnt 0x0
        v_sub_f32 v148, v150, v149
        v_mul_f32 v148, 0x3fb8aa3b, v148
        v_exp_f32 v148, v148
        s_nop 1
        v_fmac_f32 v129, v151, v148
        v_fmac_f32 v40, v152, v148
        v_fmac_f32 v41, v153, v148
        v_fmac_f32 v42, v154, v148
        v_fmac_f32 v43, v155, v148
        v_fmac_f32 v44, v156, v148
        v_fmac_f32 v45, v157, v148
        v_fmac_f32 v46, v158, v148
        v_fmac_f32 v47, v159, v148
        v_fmac_f32 v48, v160, v148
        v_fmac_f32 v49, v161, v148
        v_fmac_f32 v50, v162, v148
        v_fmac_f32 v51, v163, v148
        v_fmac_f32 v52, v164, v148
        v_fmac_f32 v53, v165, v148
        v_fmac_f32 v54, v166, v148
        v_fmac_f32 v55, v167, v148
        v_fmac_f32 v56, v168, v148
        v_fmac_f32 v57, v169, v148
        v_fmac_f32 v58, v170, v148
        v_fmac_f32 v59, v171, v148
        v_fmac_f32 v60, v172, v148
        v_fmac_f32 v61, v173, v148
        v_fmac_f32 v62, v174, v148
        v_fmac_f32 v63, v175, v148
        v_fmac_f32 v64, v176, v148
        v_fmac_f32 v65, v177, v148
        v_fmac_f32 v66, v178, v148
        v_fmac_f32 v67, v179, v148
        v_fmac_f32 v68, v180, v148
        v_fmac_f32 v69, v181, v148
        v_fmac_f32 v70, v182, v148
        v_fmac_f32 v71, v183, v148
        v_fmac_f32 v72, v184, v148
        v_fmac_f32 v73, v185, v148
        v_fmac_f32 v74, v186, v148
        v_fmac_f32 v75, v187, v148
        v_fmac_f32 v76, v188, v148
        v_fmac_f32 v77, v189, v148
        v_fmac_f32 v78, v190, v148
        v_fmac_f32 v79, v191, v148
        v_fmac_f32 v80, v192, v148
        v_fmac_f32 v81, v193, v148
        v_fmac_f32 v82, v194, v148
        v_fmac_f32 v83, v195, v148
        v_fmac_f32 v84, v196, v148
        v_fmac_f32 v85, v197, v148
        v_fmac_f32 v86, v198, v148
        v_fmac_f32 v87, v199, v148
        v_fmac_f32 v88, v200, v148
        v_fmac_f32 v89, v201, v148
        v_fmac_f32 v90, v202, v148
        v_fmac_f32 v91, v203, v148
        v_fmac_f32 v92, v204, v148
        v_fmac_f32 v93, v205, v148
        v_fmac_f32 v94, v206, v148
        v_fmac_f32 v95, v207, v148
        v_fmac_f32 v96, v208, v148
        v_fmac_f32 v97, v209, v148
        v_fmac_f32 v98, v210, v148
        v_fmac_f32 v99, v211, v148
        v_fmac_f32 v100, v212, v148
        v_fmac_f32 v101, v213, v148
        v_fmac_f32 v102, v214, v148
        v_fmac_f32 v103, v215, v148
        global_load_dwordx2 v[150:151], v145, s[48:49] offset:3584 scope:SCOPE_DEV
        global_load_dwordx4 v[152:155], v144, s[48:49] scope:SCOPE_DEV
        global_load_dwordx4 v[156:159], v144, s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        global_load_dwordx4 v[160:163], v144, s[48:49] scope:SCOPE_DEV
        global_load_dwordx4 v[164:167], v144, s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        global_load_dwordx4 v[168:171], v144, s[48:49] scope:SCOPE_DEV
        global_load_dwordx4 v[172:175], v144, s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        global_load_dwordx4 v[176:179], v144, s[48:49] scope:SCOPE_DEV
        global_load_dwordx4 v[180:183], v144, s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        global_load_dwordx4 v[184:187], v144, s[48:49] scope:SCOPE_DEV
        global_load_dwordx4 v[188:191], v144, s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        global_load_dwordx4 v[192:195], v144, s[48:49] scope:SCOPE_DEV
        global_load_dwordx4 v[196:199], v144, s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        global_load_dwordx4 v[200:203], v144, s[48:49] scope:SCOPE_DEV
        global_load_dwordx4 v[204:207], v144, s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        global_load_dwordx4 v[208:211], v144, s[48:49] scope:SCOPE_DEV
        global_load_dwordx4 v[212:215], v144, s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        s_wait_loadcnt 0x0
        v_sub_f32 v148, v150, v149
        v_mul_f32 v148, 0x3fb8aa3b, v148
        v_exp_f32 v148, v148
        s_nop 1
        v_fmac_f32 v129, v151, v148
        v_fmac_f32 v40, v152, v148
        v_fmac_f32 v41, v153, v148
        v_fmac_f32 v42, v154, v148
        v_fmac_f32 v43, v155, v148
        v_fmac_f32 v44, v156, v148
        v_fmac_f32 v45, v157, v148
        v_fmac_f32 v46, v158, v148
        v_fmac_f32 v47, v159, v148
        v_fmac_f32 v48, v160, v148
        v_fmac_f32 v49, v161, v148
        v_fmac_f32 v50, v162, v148
        v_fmac_f32 v51, v163, v148
        v_fmac_f32 v52, v164, v148
        v_fmac_f32 v53, v165, v148
        v_fmac_f32 v54, v166, v148
        v_fmac_f32 v55, v167, v148
        v_fmac_f32 v56, v168, v148
        v_fmac_f32 v57, v169, v148
        v_fmac_f32 v58, v170, v148
        v_fmac_f32 v59, v171, v148
        v_fmac_f32 v60, v172, v148
        v_fmac_f32 v61, v173, v148
        v_fmac_f32 v62, v174, v148
        v_fmac_f32 v63, v175, v148
        v_fmac_f32 v64, v176, v148
        v_fmac_f32 v65, v177, v148
        v_fmac_f32 v66, v178, v148
        v_fmac_f32 v67, v179, v148
        v_fmac_f32 v68, v180, v148
        v_fmac_f32 v69, v181, v148
        v_fmac_f32 v70, v182, v148
        v_fmac_f32 v71, v183, v148
        v_fmac_f32 v72, v184, v148
        v_fmac_f32 v73, v185, v148
        v_fmac_f32 v74, v186, v148
        v_fmac_f32 v75, v187, v148
        v_fmac_f32 v76, v188, v148
        v_fmac_f32 v77, v189, v148
        v_fmac_f32 v78, v190, v148
        v_fmac_f32 v79, v191, v148
        v_fmac_f32 v80, v192, v148
        v_fmac_f32 v81, v193, v148
        v_fmac_f32 v82, v194, v148
        v_fmac_f32 v83, v195, v148
        v_fmac_f32 v84, v196, v148
        v_fmac_f32 v85, v197, v148
        v_fmac_f32 v86, v198, v148
        v_fmac_f32 v87, v199, v148
        v_fmac_f32 v88, v200, v148
        v_fmac_f32 v89, v201, v148
        v_fmac_f32 v90, v202, v148
        v_fmac_f32 v91, v203, v148
        v_fmac_f32 v92, v204, v148
        v_fmac_f32 v93, v205, v148
        v_fmac_f32 v94, v206, v148
        v_fmac_f32 v95, v207, v148
        v_fmac_f32 v96, v208, v148
        v_fmac_f32 v97, v209, v148
        v_fmac_f32 v98, v210, v148
        v_fmac_f32 v99, v211, v148
        v_fmac_f32 v100, v212, v148
        v_fmac_f32 v101, v213, v148
        v_fmac_f32 v102, v214, v148
        v_fmac_f32 v103, v215, v148
        global_load_dwordx2 v[150:151], v145, s[48:49] offset:3840 scope:SCOPE_DEV
        global_load_dwordx4 v[152:155], v144, s[48:49] scope:SCOPE_DEV
        global_load_dwordx4 v[156:159], v144, s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        global_load_dwordx4 v[160:163], v144, s[48:49] scope:SCOPE_DEV
        global_load_dwordx4 v[164:167], v144, s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        global_load_dwordx4 v[168:171], v144, s[48:49] scope:SCOPE_DEV
        global_load_dwordx4 v[172:175], v144, s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        global_load_dwordx4 v[176:179], v144, s[48:49] scope:SCOPE_DEV
        global_load_dwordx4 v[180:183], v144, s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        global_load_dwordx4 v[184:187], v144, s[48:49] scope:SCOPE_DEV
        global_load_dwordx4 v[188:191], v144, s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        global_load_dwordx4 v[192:195], v144, s[48:49] scope:SCOPE_DEV
        global_load_dwordx4 v[196:199], v144, s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        global_load_dwordx4 v[200:203], v144, s[48:49] scope:SCOPE_DEV
        global_load_dwordx4 v[204:207], v144, s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        global_load_dwordx4 v[208:211], v144, s[48:49] scope:SCOPE_DEV
        global_load_dwordx4 v[212:215], v144, s[48:49] offset:16 scope:SCOPE_DEV
        v_add_u32 v144, 1024, v144
        s_wait_loadcnt 0x0
        v_sub_f32 v148, v150, v149
        v_mul_f32 v148, 0x3fb8aa3b, v148
        v_exp_f32 v148, v148
        s_nop 1
        v_fmac_f32 v129, v151, v148
        v_fmac_f32 v40, v152, v148
        v_fmac_f32 v41, v153, v148
        v_fmac_f32 v42, v154, v148
        v_fmac_f32 v43, v155, v148
        v_fmac_f32 v44, v156, v148
        v_fmac_f32 v45, v157, v148
        v_fmac_f32 v46, v158, v148
        v_fmac_f32 v47, v159, v148
        v_fmac_f32 v48, v160, v148
        v_fmac_f32 v49, v161, v148
        v_fmac_f32 v50, v162, v148
        v_fmac_f32 v51, v163, v148
        v_fmac_f32 v52, v164, v148
        v_fmac_f32 v53, v165, v148
        v_fmac_f32 v54, v166, v148
        v_fmac_f32 v55, v167, v148
        v_fmac_f32 v56, v168, v148
        v_fmac_f32 v57, v169, v148
        v_fmac_f32 v58, v170, v148
        v_fmac_f32 v59, v171, v148
        v_fmac_f32 v60, v172, v148
        v_fmac_f32 v61, v173, v148
        v_fmac_f32 v62, v174, v148
        v_fmac_f32 v63, v175, v148
        v_fmac_f32 v64, v176, v148
        v_fmac_f32 v65, v177, v148
        v_fmac_f32 v66, v178, v148
        v_fmac_f32 v67, v179, v148
        v_fmac_f32 v68, v180, v148
        v_fmac_f32 v69, v181, v148
        v_fmac_f32 v70, v182, v148
        v_fmac_f32 v71, v183, v148
        v_fmac_f32 v72, v184, v148
        v_fmac_f32 v73, v185, v148
        v_fmac_f32 v74, v186, v148
        v_fmac_f32 v75, v187, v148
        v_fmac_f32 v76, v188, v148
        v_fmac_f32 v77, v189, v148
        v_fmac_f32 v78, v190, v148
        v_fmac_f32 v79, v191, v148
        v_fmac_f32 v80, v192, v148
        v_fmac_f32 v81, v193, v148
        v_fmac_f32 v82, v194, v148
        v_fmac_f32 v83, v195, v148
        v_fmac_f32 v84, v196, v148
        v_fmac_f32 v85, v197, v148
        v_fmac_f32 v86, v198, v148
        v_fmac_f32 v87, v199, v148
        v_fmac_f32 v88, v200, v148
        v_fmac_f32 v89, v201, v148
        v_fmac_f32 v90, v202, v148
        v_fmac_f32 v91, v203, v148
        v_fmac_f32 v92, v204, v148
        v_fmac_f32 v93, v205, v148
        v_fmac_f32 v94, v206, v148
        v_fmac_f32 v95, v207, v148
        v_fmac_f32 v96, v208, v148
        v_fmac_f32 v97, v209, v148
        v_fmac_f32 v98, v210, v148
        v_fmac_f32 v99, v211, v148
        v_fmac_f32 v100, v212, v148
        v_fmac_f32 v101, v213, v148
        v_fmac_f32 v102, v214, v148
        v_fmac_f32 v103, v215, v148
        // the counter back to zero for the next dispatch: every other split has passed it
        v_mov_b32 v144, s54
        v_mov_b32 v146, 0
        v_cmp_eq_u32 vcc_lo, 0, v1
        s_and_saveexec_b32 s55, vcc_lo
        global_store_dword v144, v146, s[48:49] scope:SCOPE_DEV
        s_mov_b32 exec_lo, s55
        v_mov_b32 v128, v149
        s_branch .Lsplitfolded
.Lsplitend:
        s_endpgm
.Lsplitfolded:
        // the output transposed back by the address rather than by a shuffle
        v_rcp_f32 v136, v129
        v_mul_f32 v40, v40, v136
        v_mul_f32 v41, v41, v136
        v_mul_f32 v42, v42, v136
        v_mul_f32 v43, v43, v136
        v_mul_f32 v44, v44, v136
        v_mul_f32 v45, v45, v136
        v_mul_f32 v46, v46, v136
        v_mul_f32 v47, v47, v136
        v_mul_f32 v48, v48, v136
        v_mul_f32 v49, v49, v136
        v_mul_f32 v50, v50, v136
        v_mul_f32 v51, v51, v136
        v_mul_f32 v52, v52, v136
        v_mul_f32 v53, v53, v136
        v_mul_f32 v54, v54, v136
        v_mul_f32 v55, v55, v136
        v_mul_f32 v56, v56, v136
        v_mul_f32 v57, v57, v136
        v_mul_f32 v58, v58, v136
        v_mul_f32 v59, v59, v136
        v_mul_f32 v60, v60, v136
        v_mul_f32 v61, v61, v136
        v_mul_f32 v62, v62, v136
        v_mul_f32 v63, v63, v136
        v_mul_f32 v64, v64, v136
        v_mul_f32 v65, v65, v136
        v_mul_f32 v66, v66, v136
        v_mul_f32 v67, v67, v136
        v_mul_f32 v68, v68, v136
        v_mul_f32 v69, v69, v136
        v_mul_f32 v70, v70, v136
        v_mul_f32 v71, v71, v136
        v_mul_f32 v72, v72, v136
        v_mul_f32 v73, v73, v136
        v_mul_f32 v74, v74, v136
        v_mul_f32 v75, v75, v136
        v_mul_f32 v76, v76, v136
        v_mul_f32 v77, v77, v136
        v_mul_f32 v78, v78, v136
        v_mul_f32 v79, v79, v136
        v_mul_f32 v80, v80, v136
        v_mul_f32 v81, v81, v136
        v_mul_f32 v82, v82, v136
        v_mul_f32 v83, v83, v136
        v_mul_f32 v84, v84, v136
        v_mul_f32 v85, v85, v136
        v_mul_f32 v86, v86, v136
        v_mul_f32 v87, v87, v136
        v_mul_f32 v88, v88, v136
        v_mul_f32 v89, v89, v136
        v_mul_f32 v90, v90, v136
        v_mul_f32 v91, v91, v136
        v_mul_f32 v92, v92, v136
        v_mul_f32 v93, v93, v136
        v_mul_f32 v94, v94, v136
        v_mul_f32 v95, v95, v136
        v_mul_f32 v96, v96, v136
        v_mul_f32 v97, v97, v136
        v_mul_f32 v98, v98, v136
        v_mul_f32 v99, v99, v136
        v_mul_f32 v100, v100, v136
        v_mul_f32 v101, v101, v136
        v_mul_f32 v102, v102, v136
        v_mul_f32 v103, v103, v136
        // a row past the last token of the chunk is computed and not stored
        v_add_u32 v136, s21, v2
        v_cmp_gt_u32_e32 vcc_lo, s16, v136
        s_and_saveexec_b32 s33, vcc_lo
        s_cbranch_execz .Ldone
        v_mul_u32_u24 v132, 2048, v136
        v_add_u32 v132, s23, v132
        v_lshlrev_b32 v136, 3, v3
        v_add_u32 v132, v136, v132
        v_lshlrev_b32 v132, 2, v132
        global_store_dwordx4 v132, v[40:43], s[4:5] offset:0
        global_store_dwordx4 v132, v[44:47], s[4:5] offset:16
        global_store_dwordx4 v132, v[48:51], s[4:5] offset:64
        global_store_dwordx4 v132, v[52:55], s[4:5] offset:80
        global_store_dwordx4 v132, v[56:59], s[4:5] offset:128
        global_store_dwordx4 v132, v[60:63], s[4:5] offset:144
        global_store_dwordx4 v132, v[64:67], s[4:5] offset:192
        global_store_dwordx4 v132, v[68:71], s[4:5] offset:208
        global_store_dwordx4 v132, v[72:75], s[4:5] offset:256
        global_store_dwordx4 v132, v[76:79], s[4:5] offset:272
        global_store_dwordx4 v132, v[80:83], s[4:5] offset:320
        global_store_dwordx4 v132, v[84:87], s[4:5] offset:336
        global_store_dwordx4 v132, v[88:91], s[4:5] offset:384
        global_store_dwordx4 v132, v[92:95], s[4:5] offset:400
        global_store_dwordx4 v132, v[96:99], s[4:5] offset:448
        global_store_dwordx4 v132, v[100:103], s[4:5] offset:464
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Ldone:
        s_mov_b32 exec_lo, s33
        s_endpgm
