// =============================================================================
// File: muse_glimmer_attention_rank_full_gfx1201_v1.s
// Description: Project-owned gfx1201 causal prompt and decode attention of Muse Glimmer 1.5 30B (ADR-0016 amendment of 2026-12-19) over every seat of a wave in one dispatch: 16 heads of 128 over 1 key head, every position up to the query's, scores scaled by one over the square root of the head width after the dot, a pool row of 128 half-precision elements through the seat's block table, on half-precision matrix instructions. A seat's record is the argument block a dispatch of it alone carries; its slot is 16 tiles of sixteen rows times the heads, and a tile past its tokens ends at once. One wave owns sixteen query rows of one head and walks the key history in sixteen-key tiles of the absolute position grid.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj muse_glimmer_attention_rank_full_gfx1201_v1.s
// =============================================================================

        .text
        // the seat's record: s[0:1] from here names it, as a dispatch of the seat alone
        s_load_dwordx2 s[12:13], s[0:1], 0x0
        // s[70:71] the spread region, the dispatch's second argument
        s_load_dwordx2 s[70:71], s[0:1], 0x8
        // s15 the slot's shift, the dispatch's third argument: the workgroups of a seat's slot, as
        // a shift, of the tiles of the wave's widest seat (`gemma4_slot_shift`); a tile past a seat's
        // tokens ends at once, so a slot is only as wide as the wave's rows need
        s_load_dword s15, s[0:1], 0x10
        s_wait_kmcnt 0x0
        s_lshr_b32 s14, ttmp9, s15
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
        // the workgroup within its seat's slot
        s_bfm_b32 s19, s15, 0
        s_and_b32 s19, ttmp9, s19
        // s68 the workgroup of the head's spread walk, then the tile and the head
        s_and_b32 s68, s19, 1
        s_lshr_b32 s19, s19, 1
        s_lshr_b32 s30, s19, 4
        s_and_b32 s20, 15, s19
        s_lshl_b32 s21, s30, 4
        // a tile of the seat's slot past its tokens has no row to answer
        s_cmp_lt_u32 s21, s16
        s_cbranch_scc1 .Lseat_tile
        s_endpgm
.Lseat_tile:
        // the key head these query heads share
        s_lshr_b32 s31, s20, 4
        s_mul_i32 s22, s31, 128
        s_add_u32 s22, s18, s22
        s_mul_i32 s23, s20, 128
        // s48 the wave, the walk's unit; s45 zero, the fold's one half
        v_lshrrev_b32 v5, 5, v0
        v_readfirstlane_b32 s48, v5
        s_mov_b32 s45, 0
        // s69 the unit of the whole walk: the workgroup's units after the workgroups before it
        s_mul_i32 s69, s68, 4
        s_add_u32 s69, s69, s48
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
        // **the query in one round trip**: the lane's whole query in single precision lands in the output's
        // registers, idle until the walk, then each dimension tile is converted and packed as before
        global_load_dwordx4 v[40:43], v132, s[6:7] offset:0
        global_load_dwordx4 v[44:47], v132, s[6:7] offset:16
        global_load_dwordx4 v[48:51], v132, s[6:7] offset:64
        global_load_dwordx4 v[52:55], v132, s[6:7] offset:80
        global_load_dwordx4 v[56:59], v132, s[6:7] offset:128
        global_load_dwordx4 v[60:63], v132, s[6:7] offset:144
        global_load_dwordx4 v[64:67], v132, s[6:7] offset:192
        global_load_dwordx4 v[68:71], v132, s[6:7] offset:208
        global_load_dwordx4 v[72:75], v132, s[6:7] offset:256
        global_load_dwordx4 v[76:79], v132, s[6:7] offset:272
        global_load_dwordx4 v[80:83], v132, s[6:7] offset:320
        global_load_dwordx4 v[84:87], v132, s[6:7] offset:336
        global_load_dwordx4 v[88:91], v132, s[6:7] offset:384
        global_load_dwordx4 v[92:95], v132, s[6:7] offset:400
        global_load_dwordx4 v[96:99], v132, s[6:7] offset:448
        global_load_dwordx4 v[100:103], v132, s[6:7] offset:464
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_cvt_f16_f32 v40, v40
        v_cvt_f16_f32 v41, v41
        v_cvt_f16_f32 v42, v42
        v_cvt_f16_f32 v43, v43
        v_cvt_f16_f32 v44, v44
        v_cvt_f16_f32 v45, v45
        v_cvt_f16_f32 v46, v46
        v_cvt_f16_f32 v47, v47
        v_pack_b32_f16 v8, v40, v41
        v_pack_b32_f16 v9, v42, v43
        v_pack_b32_f16 v10, v44, v45
        v_pack_b32_f16 v11, v46, v47
        v_cvt_f16_f32 v48, v48
        v_cvt_f16_f32 v49, v49
        v_cvt_f16_f32 v50, v50
        v_cvt_f16_f32 v51, v51
        v_cvt_f16_f32 v52, v52
        v_cvt_f16_f32 v53, v53
        v_cvt_f16_f32 v54, v54
        v_cvt_f16_f32 v55, v55
        v_pack_b32_f16 v12, v48, v49
        v_pack_b32_f16 v13, v50, v51
        v_pack_b32_f16 v14, v52, v53
        v_pack_b32_f16 v15, v54, v55
        v_cvt_f16_f32 v56, v56
        v_cvt_f16_f32 v57, v57
        v_cvt_f16_f32 v58, v58
        v_cvt_f16_f32 v59, v59
        v_cvt_f16_f32 v60, v60
        v_cvt_f16_f32 v61, v61
        v_cvt_f16_f32 v62, v62
        v_cvt_f16_f32 v63, v63
        v_pack_b32_f16 v16, v56, v57
        v_pack_b32_f16 v17, v58, v59
        v_pack_b32_f16 v18, v60, v61
        v_pack_b32_f16 v19, v62, v63
        v_cvt_f16_f32 v64, v64
        v_cvt_f16_f32 v65, v65
        v_cvt_f16_f32 v66, v66
        v_cvt_f16_f32 v67, v67
        v_cvt_f16_f32 v68, v68
        v_cvt_f16_f32 v69, v69
        v_cvt_f16_f32 v70, v70
        v_cvt_f16_f32 v71, v71
        v_pack_b32_f16 v20, v64, v65
        v_pack_b32_f16 v21, v66, v67
        v_pack_b32_f16 v22, v68, v69
        v_pack_b32_f16 v23, v70, v71
        v_cvt_f16_f32 v72, v72
        v_cvt_f16_f32 v73, v73
        v_cvt_f16_f32 v74, v74
        v_cvt_f16_f32 v75, v75
        v_cvt_f16_f32 v76, v76
        v_cvt_f16_f32 v77, v77
        v_cvt_f16_f32 v78, v78
        v_cvt_f16_f32 v79, v79
        v_pack_b32_f16 v24, v72, v73
        v_pack_b32_f16 v25, v74, v75
        v_pack_b32_f16 v26, v76, v77
        v_pack_b32_f16 v27, v78, v79
        v_cvt_f16_f32 v80, v80
        v_cvt_f16_f32 v81, v81
        v_cvt_f16_f32 v82, v82
        v_cvt_f16_f32 v83, v83
        v_cvt_f16_f32 v84, v84
        v_cvt_f16_f32 v85, v85
        v_cvt_f16_f32 v86, v86
        v_cvt_f16_f32 v87, v87
        v_pack_b32_f16 v28, v80, v81
        v_pack_b32_f16 v29, v82, v83
        v_pack_b32_f16 v30, v84, v85
        v_pack_b32_f16 v31, v86, v87
        v_cvt_f16_f32 v88, v88
        v_cvt_f16_f32 v89, v89
        v_cvt_f16_f32 v90, v90
        v_cvt_f16_f32 v91, v91
        v_cvt_f16_f32 v92, v92
        v_cvt_f16_f32 v93, v93
        v_cvt_f16_f32 v94, v94
        v_cvt_f16_f32 v95, v95
        v_pack_b32_f16 v32, v88, v89
        v_pack_b32_f16 v33, v90, v91
        v_pack_b32_f16 v34, v92, v93
        v_pack_b32_f16 v35, v94, v95
        v_cvt_f16_f32 v96, v96
        v_cvt_f16_f32 v97, v97
        v_cvt_f16_f32 v98, v98
        v_cvt_f16_f32 v99, v99
        v_cvt_f16_f32 v100, v100
        v_cvt_f16_f32 v101, v101
        v_cvt_f16_f32 v102, v102
        v_cvt_f16_f32 v103, v103
        v_pack_b32_f16 v36, v96, v97
        v_pack_b32_f16 v37, v98, v99
        v_pack_b32_f16 v38, v100, v101
        v_pack_b32_f16 v39, v102, v103
        // key operand address: key is the lane modulo sixteen, eight dimensions of one position
        v_mul_u32_u24 v142, 128, v2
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
        v_mul_u32_u24 v143, 128, v136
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
        // a seat's last query is its last token's: its blocks are mapped that far and no
        // further, and the tiles past it are past every row of this tile
        s_add_u32 s46, s14, s16
        s_sub_u32 s46, s46, 1
        s_min_u32 s25, s25, s46
        s_lshr_b32 s25, s25, 4
        s_add_u32 s25, s25, 1
        s_add_u32 s24, s14, s21
        // causal: the walk ends where the causal bound above put it; the window
        // only moves its start, the radius before the tile's first query
        s_sub_u32 s26, s24, 1073741823
        s_cmp_lt_u32 s24, 1073741823
        s_cselect_b32 s26, 0, s26
        s_lshr_b32 s27, s26, 4
        // **The wave's ranges of the window**: range k of the absolute key grid is wave k mod
        // waves'; this wave starts at its first range that reaches the window's first tile s27,
        // r0 + ((wave - r0) mod waves), at that range's first tile or the window's, the later
        s_lshr_b32 s59, s27, 2
        s_sub_u32 s58, s69, s59
        s_and_b32 s58, s58, 7
        s_add_u32 s58, s58, s59
        s_lshl_b32 s58, s58, 2
        s_max_u32 s27, s27, s58
        s_lshl_b32 s26, s27, 4
        // a wave with no range of the window publishes an empty sum
        s_cmp_ge_u32 s27, s25
        s_cbranch_scc1 .Lwalk_done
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
        // **the block's bytes in 64 bits**: block · 16 · the row's bytes passes 2^32 past the
        // pool's first 2^32 bytes, so the tile's key and value bases are 64-bit sums of their
        // arenas' bases, s[36:37] and s[38:39], and the lane's part stays the 32-bit offset
        s_lshr_b32 s39, s43, 20
        s_lshl_b32 s38, s43, 12
        s_add_u32 s36, s8, s38
        s_addc_u32 s37, s9, s39
        s_add_u32 s38, s10, s38
        s_addc_u32 s39, s11, s39
        v_mov_b32 v130, v142
        v_mov_b32 v131, v143
        v_mov_b32 v104, 0
        v_mov_b32 v105, 0
        v_mov_b32 v106, 0
        v_mov_b32 v107, 0
        v_mov_b32 v108, 0
        v_mov_b32 v109, 0
        v_mov_b32 v110, 0
        v_mov_b32 v111, 0
        global_load_dwordx4 v[112:115], v130, s[36:37] offset:0
        global_load_dwordx4 v[116:119], v130, s[36:37] offset:32
        global_load_dwordx4 v[120:123], v130, s[36:37] offset:64
        global_load_dwordx4 v[124:127], v130, s[36:37] offset:96
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_wmma_f32_16x16x16_f16 v[104:111], v[112:115], v[8:11], v[104:111]
        v_wmma_f32_16x16x16_f16 v[104:111], v[116:119], v[12:15], v[104:111]
        v_wmma_f32_16x16x16_f16 v[104:111], v[120:123], v[16:19], v[104:111]
        v_wmma_f32_16x16x16_f16 v[104:111], v[124:127], v[20:23], v[104:111]
        global_load_dwordx4 v[112:115], v130, s[36:37] offset:128
        global_load_dwordx4 v[116:119], v130, s[36:37] offset:160
        global_load_dwordx4 v[120:123], v130, s[36:37] offset:192
        global_load_dwordx4 v[124:127], v130, s[36:37] offset:224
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
        v_cmp_class_f32_e64 vcc_lo, v104, 0x4
        v_cndmask_b32_e64 v104, v104, 0x7fc00000, vcc_lo
        v_add_u32 v137, 0, v136
        v_cmp_le_u32_e32 vcc_lo, v137, v134
        v_cndmask_b32_e64 v104, 0xff800000, v104, vcc_lo
        v_sub_u32 v138, v137, v134
        v_sub_u32 v139, v134, v137
        v_min_u32 v138, v138, v139
        v_cmp_ge_u32_e32 vcc_lo, 1073741823, v138
        v_cndmask_b32_e64 v104, 0xff800000, v104, vcc_lo
        v_cmp_class_f32_e64 vcc_lo, v105, 0x4
        v_cndmask_b32_e64 v105, v105, 0x7fc00000, vcc_lo
        v_add_u32 v137, 1, v136
        v_cmp_le_u32_e32 vcc_lo, v137, v134
        v_cndmask_b32_e64 v105, 0xff800000, v105, vcc_lo
        v_sub_u32 v138, v137, v134
        v_sub_u32 v139, v134, v137
        v_min_u32 v138, v138, v139
        v_cmp_ge_u32_e32 vcc_lo, 1073741823, v138
        v_cndmask_b32_e64 v105, 0xff800000, v105, vcc_lo
        v_cmp_class_f32_e64 vcc_lo, v106, 0x4
        v_cndmask_b32_e64 v106, v106, 0x7fc00000, vcc_lo
        v_add_u32 v137, 2, v136
        v_cmp_le_u32_e32 vcc_lo, v137, v134
        v_cndmask_b32_e64 v106, 0xff800000, v106, vcc_lo
        v_sub_u32 v138, v137, v134
        v_sub_u32 v139, v134, v137
        v_min_u32 v138, v138, v139
        v_cmp_ge_u32_e32 vcc_lo, 1073741823, v138
        v_cndmask_b32_e64 v106, 0xff800000, v106, vcc_lo
        v_cmp_class_f32_e64 vcc_lo, v107, 0x4
        v_cndmask_b32_e64 v107, v107, 0x7fc00000, vcc_lo
        v_add_u32 v137, 3, v136
        v_cmp_le_u32_e32 vcc_lo, v137, v134
        v_cndmask_b32_e64 v107, 0xff800000, v107, vcc_lo
        v_sub_u32 v138, v137, v134
        v_sub_u32 v139, v134, v137
        v_min_u32 v138, v138, v139
        v_cmp_ge_u32_e32 vcc_lo, 1073741823, v138
        v_cndmask_b32_e64 v107, 0xff800000, v107, vcc_lo
        v_cmp_class_f32_e64 vcc_lo, v108, 0x4
        v_cndmask_b32_e64 v108, v108, 0x7fc00000, vcc_lo
        v_add_u32 v137, 4, v136
        v_cmp_le_u32_e32 vcc_lo, v137, v134
        v_cndmask_b32_e64 v108, 0xff800000, v108, vcc_lo
        v_sub_u32 v138, v137, v134
        v_sub_u32 v139, v134, v137
        v_min_u32 v138, v138, v139
        v_cmp_ge_u32_e32 vcc_lo, 1073741823, v138
        v_cndmask_b32_e64 v108, 0xff800000, v108, vcc_lo
        v_cmp_class_f32_e64 vcc_lo, v109, 0x4
        v_cndmask_b32_e64 v109, v109, 0x7fc00000, vcc_lo
        v_add_u32 v137, 5, v136
        v_cmp_le_u32_e32 vcc_lo, v137, v134
        v_cndmask_b32_e64 v109, 0xff800000, v109, vcc_lo
        v_sub_u32 v138, v137, v134
        v_sub_u32 v139, v134, v137
        v_min_u32 v138, v138, v139
        v_cmp_ge_u32_e32 vcc_lo, 1073741823, v138
        v_cndmask_b32_e64 v109, 0xff800000, v109, vcc_lo
        v_cmp_class_f32_e64 vcc_lo, v110, 0x4
        v_cndmask_b32_e64 v110, v110, 0x7fc00000, vcc_lo
        v_add_u32 v137, 6, v136
        v_cmp_le_u32_e32 vcc_lo, v137, v134
        v_cndmask_b32_e64 v110, 0xff800000, v110, vcc_lo
        v_sub_u32 v138, v137, v134
        v_sub_u32 v139, v134, v137
        v_min_u32 v138, v138, v139
        v_cmp_ge_u32_e32 vcc_lo, 1073741823, v138
        v_cndmask_b32_e64 v110, 0xff800000, v110, vcc_lo
        v_cmp_class_f32_e64 vcc_lo, v111, 0x4
        v_cndmask_b32_e64 v111, v111, 0x7fc00000, vcc_lo
        v_add_u32 v137, 7, v136
        v_cmp_le_u32_e32 vcc_lo, v137, v134
        v_cndmask_b32_e64 v111, 0xff800000, v111, vcc_lo
        v_sub_u32 v138, v137, v134
        v_sub_u32 v139, v134, v137
        v_min_u32 v138, v138, v139
        v_cmp_ge_u32_e32 vcc_lo, 1073741823, v138
        v_cndmask_b32_e64 v111, 0xff800000, v111, vcc_lo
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
        s_add_u32 s47, s26, 15
        s_cmp_gt_u32 s47, s46
        s_cselect_b32 s47, 1, 0
        s_cbranch_scc0 .Lvalues_whole
        v_add_u32 v140, s26, v133
        v_add_u32 v136, 0, v140
        v_cmp_ge_u32_e32 vcc_lo, s46, v136
        v_cndmask_b32_e64 v136, 0, 0xffff, vcc_lo
        v_add_u32 v141, 1, v140
        v_cmp_ge_u32_e32 vcc_lo, s46, v141
        v_cndmask_b32_e64 v141, 0, 0xffff0000, vcc_lo
        v_or_b32 v136, v136, v141
        v_add_u32 v137, 2, v140
        v_cmp_ge_u32_e32 vcc_lo, s46, v137
        v_cndmask_b32_e64 v137, 0, 0xffff, vcc_lo
        v_add_u32 v141, 3, v140
        v_cmp_ge_u32_e32 vcc_lo, s46, v141
        v_cndmask_b32_e64 v141, 0, 0xffff0000, vcc_lo
        v_or_b32 v137, v137, v141
        v_add_u32 v138, 4, v140
        v_cmp_ge_u32_e32 vcc_lo, s46, v138
        v_cndmask_b32_e64 v138, 0, 0xffff, vcc_lo
        v_add_u32 v141, 5, v140
        v_cmp_ge_u32_e32 vcc_lo, s46, v141
        v_cndmask_b32_e64 v141, 0, 0xffff0000, vcc_lo
        v_or_b32 v138, v138, v141
        v_add_u32 v139, 6, v140
        v_cmp_ge_u32_e32 vcc_lo, s46, v139
        v_cndmask_b32_e64 v139, 0, 0xffff, vcc_lo
        v_add_u32 v141, 7, v140
        v_cmp_ge_u32_e32 vcc_lo, s46, v141
        v_cndmask_b32_e64 v141, 0, 0xffff0000, vcc_lo
        v_or_b32 v139, v139, v141
.Lvalues_whole:
        global_load_tr_b128 v[112:115], v131, s[38:39] offset:0
        global_load_tr_b128 v[116:119], v131, s[38:39] offset:32
        global_load_tr_b128 v[120:123], v131, s[38:39] offset:64
        global_load_tr_b128 v[124:127], v131, s[38:39] offset:96
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_cmp_eq_u32 s47, 0
        s_cbranch_scc1 .Lstage_whole0
        v_and_b32 v112, v136, v112
        v_and_b32 v113, v137, v113
        v_and_b32 v114, v138, v114
        v_and_b32 v115, v139, v115
        v_and_b32 v116, v136, v116
        v_and_b32 v117, v137, v117
        v_and_b32 v118, v138, v118
        v_and_b32 v119, v139, v119
        v_and_b32 v120, v136, v120
        v_and_b32 v121, v137, v121
        v_and_b32 v122, v138, v122
        v_and_b32 v123, v139, v123
        v_and_b32 v124, v136, v124
        v_and_b32 v125, v137, v125
        v_and_b32 v126, v138, v126
        v_and_b32 v127, v139, v127
.Lstage_whole0:
        v_wmma_f32_16x16x16_f16 v[40:47], v[112:115], v[104:107], v[40:47]
        v_wmma_f32_16x16x16_f16 v[48:55], v[116:119], v[104:107], v[48:55]
        v_wmma_f32_16x16x16_f16 v[56:63], v[120:123], v[104:107], v[56:63]
        v_wmma_f32_16x16x16_f16 v[64:71], v[124:127], v[104:107], v[64:71]
        global_load_tr_b128 v[112:115], v131, s[38:39] offset:128
        global_load_tr_b128 v[116:119], v131, s[38:39] offset:160
        global_load_tr_b128 v[120:123], v131, s[38:39] offset:192
        global_load_tr_b128 v[124:127], v131, s[38:39] offset:224
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_cmp_eq_u32 s47, 0
        s_cbranch_scc1 .Lstage_whole1
        v_and_b32 v112, v136, v112
        v_and_b32 v113, v137, v113
        v_and_b32 v114, v138, v114
        v_and_b32 v115, v139, v115
        v_and_b32 v116, v136, v116
        v_and_b32 v117, v137, v117
        v_and_b32 v118, v138, v118
        v_and_b32 v119, v139, v119
        v_and_b32 v120, v136, v120
        v_and_b32 v121, v137, v121
        v_and_b32 v122, v138, v122
        v_and_b32 v123, v139, v123
        v_and_b32 v124, v136, v124
        v_and_b32 v125, v137, v125
        v_and_b32 v126, v138, v126
        v_and_b32 v127, v139, v127
.Lstage_whole1:
        v_wmma_f32_16x16x16_f16 v[72:79], v[112:115], v[104:107], v[72:79]
        v_wmma_f32_16x16x16_f16 v[80:87], v[116:119], v[104:107], v[80:87]
        v_wmma_f32_16x16x16_f16 v[88:95], v[120:123], v[104:107], v[88:95]
        v_wmma_f32_16x16x16_f16 v[96:103], v[124:127], v[104:107], v[96:103]
        // the next tile, past the other pairs' ranges at the end of one of this pair's
        s_add_u32 s27, s27, 1
        s_and_b32 s59, s27, 3
        s_cmp_eq_u32 s59, 0
        s_cselect_b32 s59, 28, 0
        s_add_u32 s27, s27, s59
        s_lshl_b32 s26, s27, 4
        s_cmp_lt_u32 s27, s25
        s_cbranch_scc1 .Lkeytile
.Lwalk_done:
        // every wave's maximum and total, at [pair][half][lane]
        v_lshlrev_b32 v130, 3, v1
        s_lshl_b32 s49, s48, 1
        s_add_u32 s49, s49, s45
        s_lshl_b32 s49, s49, 8
        v_add_u32 v130, s49, v130
        ds_store_b64 v130, v[128:129]
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        // this half's lane of the first pair's maxima, and of a pair's published partials
        v_lshlrev_b32 v130, 3, v1
        s_lshl_b32 s49, s45, 8
        v_add_u32 v130, s49, v130
        v_lshlrev_b32 v131, 4, v1
        s_lshl_b32 s49, s45, 14
        s_add_u32 s49, s49, 2048
        v_add_u32 v131, s49, v131
        s_cmp_lg_u32 s48, 0
        s_cbranch_scc1 .Lgive
        // the first pair: the largest maximum of the pairs, in pair order
        v_mov_b32 v105, v128
        ds_load_b64 v[106:107], v130 offset:512
        s_wait_dscnt 0x0
        v_max_f32 v105, v105, v106
        ds_load_b64 v[106:107], v130 offset:1024
        s_wait_dscnt 0x0
        v_max_f32 v105, v105, v106
        ds_load_b64 v[106:107], v130 offset:1536
        s_wait_dscnt 0x0
        v_max_f32 v105, v105, v106
        v_sub_f32 v104, v128, v105
        v_mul_f32 v104, 0x3fb8aa3b, v104
        v_exp_f32 v104, v104
        s_nop 1
        v_mul_f32 v129, v129, v104
        v_mul_f32 v40, v40, v104
        v_mul_f32 v41, v41, v104
        v_mul_f32 v42, v42, v104
        v_mul_f32 v43, v43, v104
        v_mul_f32 v44, v44, v104
        v_mul_f32 v45, v45, v104
        v_mul_f32 v46, v46, v104
        v_mul_f32 v47, v47, v104
        v_mul_f32 v48, v48, v104
        v_mul_f32 v49, v49, v104
        v_mul_f32 v50, v50, v104
        v_mul_f32 v51, v51, v104
        v_mul_f32 v52, v52, v104
        v_mul_f32 v53, v53, v104
        v_mul_f32 v54, v54, v104
        v_mul_f32 v55, v55, v104
        v_mul_f32 v56, v56, v104
        v_mul_f32 v57, v57, v104
        v_mul_f32 v58, v58, v104
        v_mul_f32 v59, v59, v104
        v_mul_f32 v60, v60, v104
        v_mul_f32 v61, v61, v104
        v_mul_f32 v62, v62, v104
        v_mul_f32 v63, v63, v104
        v_mul_f32 v64, v64, v104
        v_mul_f32 v65, v65, v104
        v_mul_f32 v66, v66, v104
        v_mul_f32 v67, v67, v104
        v_mul_f32 v68, v68, v104
        v_mul_f32 v69, v69, v104
        v_mul_f32 v70, v70, v104
        v_mul_f32 v71, v71, v104
        v_mul_f32 v72, v72, v104
        v_mul_f32 v73, v73, v104
        v_mul_f32 v74, v74, v104
        v_mul_f32 v75, v75, v104
        v_mul_f32 v76, v76, v104
        v_mul_f32 v77, v77, v104
        v_mul_f32 v78, v78, v104
        v_mul_f32 v79, v79, v104
        v_mul_f32 v80, v80, v104
        v_mul_f32 v81, v81, v104
        v_mul_f32 v82, v82, v104
        v_mul_f32 v83, v83, v104
        v_mul_f32 v84, v84, v104
        v_mul_f32 v85, v85, v104
        v_mul_f32 v86, v86, v104
        v_mul_f32 v87, v87, v104
        v_mul_f32 v88, v88, v104
        v_mul_f32 v89, v89, v104
        v_mul_f32 v90, v90, v104
        v_mul_f32 v91, v91, v104
        v_mul_f32 v92, v92, v104
        v_mul_f32 v93, v93, v104
        v_mul_f32 v94, v94, v104
        v_mul_f32 v95, v95, v104
        v_mul_f32 v96, v96, v104
        v_mul_f32 v97, v97, v104
        v_mul_f32 v98, v98, v104
        v_mul_f32 v99, v99, v104
        v_mul_f32 v100, v100, v104
        v_mul_f32 v101, v101, v104
        v_mul_f32 v102, v102, v104
        v_mul_f32 v103, v103, v104
        // pair 1's sums, published
        s_barrier_signal -1
        s_barrier_wait -1
        ds_load_b64 v[106:107], v130 offset:512
        s_wait_dscnt 0x0
        v_sub_f32 v104, v106, v105
        v_mul_f32 v104, 0x3fb8aa3b, v104
        v_exp_f32 v104, v104
        s_nop 1
        ds_load_b128 v[8:11], v131 offset:0
        ds_load_b128 v[12:15], v131 offset:512
        ds_load_b128 v[16:19], v131 offset:1024
        ds_load_b128 v[20:23], v131 offset:1536
        ds_load_b128 v[24:27], v131 offset:2048
        ds_load_b128 v[28:31], v131 offset:2560
        ds_load_b128 v[32:35], v131 offset:3072
        ds_load_b128 v[36:39], v131 offset:3584
        s_wait_dscnt 0x0
        // a row this pair saw no key of is left out
        v_cmp_ne_u32_e32 vcc_lo, v106, v135
        v_cmp_neq_f32_e64 s34, 0, v107
        s_or_b32 vcc_lo, vcc_lo, s34
        s_and_saveexec_b32 s35, vcc_lo
        v_fmac_f32 v129, v107, v104
        v_fmac_f32 v40, v8, v104
        v_fmac_f32 v41, v9, v104
        v_fmac_f32 v42, v10, v104
        v_fmac_f32 v43, v11, v104
        v_fmac_f32 v44, v12, v104
        v_fmac_f32 v45, v13, v104
        v_fmac_f32 v46, v14, v104
        v_fmac_f32 v47, v15, v104
        v_fmac_f32 v48, v16, v104
        v_fmac_f32 v49, v17, v104
        v_fmac_f32 v50, v18, v104
        v_fmac_f32 v51, v19, v104
        v_fmac_f32 v52, v20, v104
        v_fmac_f32 v53, v21, v104
        v_fmac_f32 v54, v22, v104
        v_fmac_f32 v55, v23, v104
        v_fmac_f32 v56, v24, v104
        v_fmac_f32 v57, v25, v104
        v_fmac_f32 v58, v26, v104
        v_fmac_f32 v59, v27, v104
        v_fmac_f32 v60, v28, v104
        v_fmac_f32 v61, v29, v104
        v_fmac_f32 v62, v30, v104
        v_fmac_f32 v63, v31, v104
        v_fmac_f32 v64, v32, v104
        v_fmac_f32 v65, v33, v104
        v_fmac_f32 v66, v34, v104
        v_fmac_f32 v67, v35, v104
        v_fmac_f32 v68, v36, v104
        v_fmac_f32 v69, v37, v104
        v_fmac_f32 v70, v38, v104
        v_fmac_f32 v71, v39, v104
        s_mov_b32 exec_lo, s35
        ds_load_b128 v[8:11], v131 offset:4096
        ds_load_b128 v[12:15], v131 offset:4608
        ds_load_b128 v[16:19], v131 offset:5120
        ds_load_b128 v[20:23], v131 offset:5632
        ds_load_b128 v[24:27], v131 offset:6144
        ds_load_b128 v[28:31], v131 offset:6656
        ds_load_b128 v[32:35], v131 offset:7168
        ds_load_b128 v[36:39], v131 offset:7680
        s_wait_dscnt 0x0
        // a row this pair saw no key of is left out
        v_cmp_ne_u32_e32 vcc_lo, v106, v135
        v_cmp_neq_f32_e64 s34, 0, v107
        s_or_b32 vcc_lo, vcc_lo, s34
        s_and_saveexec_b32 s35, vcc_lo
        v_fmac_f32 v72, v8, v104
        v_fmac_f32 v73, v9, v104
        v_fmac_f32 v74, v10, v104
        v_fmac_f32 v75, v11, v104
        v_fmac_f32 v76, v12, v104
        v_fmac_f32 v77, v13, v104
        v_fmac_f32 v78, v14, v104
        v_fmac_f32 v79, v15, v104
        v_fmac_f32 v80, v16, v104
        v_fmac_f32 v81, v17, v104
        v_fmac_f32 v82, v18, v104
        v_fmac_f32 v83, v19, v104
        v_fmac_f32 v84, v20, v104
        v_fmac_f32 v85, v21, v104
        v_fmac_f32 v86, v22, v104
        v_fmac_f32 v87, v23, v104
        v_fmac_f32 v88, v24, v104
        v_fmac_f32 v89, v25, v104
        v_fmac_f32 v90, v26, v104
        v_fmac_f32 v91, v27, v104
        v_fmac_f32 v92, v28, v104
        v_fmac_f32 v93, v29, v104
        v_fmac_f32 v94, v30, v104
        v_fmac_f32 v95, v31, v104
        v_fmac_f32 v96, v32, v104
        v_fmac_f32 v97, v33, v104
        v_fmac_f32 v98, v34, v104
        v_fmac_f32 v99, v35, v104
        v_fmac_f32 v100, v36, v104
        v_fmac_f32 v101, v37, v104
        v_fmac_f32 v102, v38, v104
        v_fmac_f32 v103, v39, v104
        s_mov_b32 exec_lo, s35
        s_barrier_signal -1
        s_barrier_wait -1
        // pair 2's sums, published
        s_barrier_signal -1
        s_barrier_wait -1
        ds_load_b64 v[106:107], v130 offset:1024
        s_wait_dscnt 0x0
        v_sub_f32 v104, v106, v105
        v_mul_f32 v104, 0x3fb8aa3b, v104
        v_exp_f32 v104, v104
        s_nop 1
        ds_load_b128 v[8:11], v131 offset:0
        ds_load_b128 v[12:15], v131 offset:512
        ds_load_b128 v[16:19], v131 offset:1024
        ds_load_b128 v[20:23], v131 offset:1536
        ds_load_b128 v[24:27], v131 offset:2048
        ds_load_b128 v[28:31], v131 offset:2560
        ds_load_b128 v[32:35], v131 offset:3072
        ds_load_b128 v[36:39], v131 offset:3584
        s_wait_dscnt 0x0
        // a row this pair saw no key of is left out
        v_cmp_ne_u32_e32 vcc_lo, v106, v135
        v_cmp_neq_f32_e64 s34, 0, v107
        s_or_b32 vcc_lo, vcc_lo, s34
        s_and_saveexec_b32 s35, vcc_lo
        v_fmac_f32 v129, v107, v104
        v_fmac_f32 v40, v8, v104
        v_fmac_f32 v41, v9, v104
        v_fmac_f32 v42, v10, v104
        v_fmac_f32 v43, v11, v104
        v_fmac_f32 v44, v12, v104
        v_fmac_f32 v45, v13, v104
        v_fmac_f32 v46, v14, v104
        v_fmac_f32 v47, v15, v104
        v_fmac_f32 v48, v16, v104
        v_fmac_f32 v49, v17, v104
        v_fmac_f32 v50, v18, v104
        v_fmac_f32 v51, v19, v104
        v_fmac_f32 v52, v20, v104
        v_fmac_f32 v53, v21, v104
        v_fmac_f32 v54, v22, v104
        v_fmac_f32 v55, v23, v104
        v_fmac_f32 v56, v24, v104
        v_fmac_f32 v57, v25, v104
        v_fmac_f32 v58, v26, v104
        v_fmac_f32 v59, v27, v104
        v_fmac_f32 v60, v28, v104
        v_fmac_f32 v61, v29, v104
        v_fmac_f32 v62, v30, v104
        v_fmac_f32 v63, v31, v104
        v_fmac_f32 v64, v32, v104
        v_fmac_f32 v65, v33, v104
        v_fmac_f32 v66, v34, v104
        v_fmac_f32 v67, v35, v104
        v_fmac_f32 v68, v36, v104
        v_fmac_f32 v69, v37, v104
        v_fmac_f32 v70, v38, v104
        v_fmac_f32 v71, v39, v104
        s_mov_b32 exec_lo, s35
        ds_load_b128 v[8:11], v131 offset:4096
        ds_load_b128 v[12:15], v131 offset:4608
        ds_load_b128 v[16:19], v131 offset:5120
        ds_load_b128 v[20:23], v131 offset:5632
        ds_load_b128 v[24:27], v131 offset:6144
        ds_load_b128 v[28:31], v131 offset:6656
        ds_load_b128 v[32:35], v131 offset:7168
        ds_load_b128 v[36:39], v131 offset:7680
        s_wait_dscnt 0x0
        // a row this pair saw no key of is left out
        v_cmp_ne_u32_e32 vcc_lo, v106, v135
        v_cmp_neq_f32_e64 s34, 0, v107
        s_or_b32 vcc_lo, vcc_lo, s34
        s_and_saveexec_b32 s35, vcc_lo
        v_fmac_f32 v72, v8, v104
        v_fmac_f32 v73, v9, v104
        v_fmac_f32 v74, v10, v104
        v_fmac_f32 v75, v11, v104
        v_fmac_f32 v76, v12, v104
        v_fmac_f32 v77, v13, v104
        v_fmac_f32 v78, v14, v104
        v_fmac_f32 v79, v15, v104
        v_fmac_f32 v80, v16, v104
        v_fmac_f32 v81, v17, v104
        v_fmac_f32 v82, v18, v104
        v_fmac_f32 v83, v19, v104
        v_fmac_f32 v84, v20, v104
        v_fmac_f32 v85, v21, v104
        v_fmac_f32 v86, v22, v104
        v_fmac_f32 v87, v23, v104
        v_fmac_f32 v88, v24, v104
        v_fmac_f32 v89, v25, v104
        v_fmac_f32 v90, v26, v104
        v_fmac_f32 v91, v27, v104
        v_fmac_f32 v92, v28, v104
        v_fmac_f32 v93, v29, v104
        v_fmac_f32 v94, v30, v104
        v_fmac_f32 v95, v31, v104
        v_fmac_f32 v96, v32, v104
        v_fmac_f32 v97, v33, v104
        v_fmac_f32 v98, v34, v104
        v_fmac_f32 v99, v35, v104
        v_fmac_f32 v100, v36, v104
        v_fmac_f32 v101, v37, v104
        v_fmac_f32 v102, v38, v104
        v_fmac_f32 v103, v39, v104
        s_mov_b32 exec_lo, s35
        s_barrier_signal -1
        s_barrier_wait -1
        // pair 3's sums, published
        s_barrier_signal -1
        s_barrier_wait -1
        ds_load_b64 v[106:107], v130 offset:1536
        s_wait_dscnt 0x0
        v_sub_f32 v104, v106, v105
        v_mul_f32 v104, 0x3fb8aa3b, v104
        v_exp_f32 v104, v104
        s_nop 1
        ds_load_b128 v[8:11], v131 offset:0
        ds_load_b128 v[12:15], v131 offset:512
        ds_load_b128 v[16:19], v131 offset:1024
        ds_load_b128 v[20:23], v131 offset:1536
        ds_load_b128 v[24:27], v131 offset:2048
        ds_load_b128 v[28:31], v131 offset:2560
        ds_load_b128 v[32:35], v131 offset:3072
        ds_load_b128 v[36:39], v131 offset:3584
        s_wait_dscnt 0x0
        // a row this pair saw no key of is left out
        v_cmp_ne_u32_e32 vcc_lo, v106, v135
        v_cmp_neq_f32_e64 s34, 0, v107
        s_or_b32 vcc_lo, vcc_lo, s34
        s_and_saveexec_b32 s35, vcc_lo
        v_fmac_f32 v129, v107, v104
        v_fmac_f32 v40, v8, v104
        v_fmac_f32 v41, v9, v104
        v_fmac_f32 v42, v10, v104
        v_fmac_f32 v43, v11, v104
        v_fmac_f32 v44, v12, v104
        v_fmac_f32 v45, v13, v104
        v_fmac_f32 v46, v14, v104
        v_fmac_f32 v47, v15, v104
        v_fmac_f32 v48, v16, v104
        v_fmac_f32 v49, v17, v104
        v_fmac_f32 v50, v18, v104
        v_fmac_f32 v51, v19, v104
        v_fmac_f32 v52, v20, v104
        v_fmac_f32 v53, v21, v104
        v_fmac_f32 v54, v22, v104
        v_fmac_f32 v55, v23, v104
        v_fmac_f32 v56, v24, v104
        v_fmac_f32 v57, v25, v104
        v_fmac_f32 v58, v26, v104
        v_fmac_f32 v59, v27, v104
        v_fmac_f32 v60, v28, v104
        v_fmac_f32 v61, v29, v104
        v_fmac_f32 v62, v30, v104
        v_fmac_f32 v63, v31, v104
        v_fmac_f32 v64, v32, v104
        v_fmac_f32 v65, v33, v104
        v_fmac_f32 v66, v34, v104
        v_fmac_f32 v67, v35, v104
        v_fmac_f32 v68, v36, v104
        v_fmac_f32 v69, v37, v104
        v_fmac_f32 v70, v38, v104
        v_fmac_f32 v71, v39, v104
        s_mov_b32 exec_lo, s35
        ds_load_b128 v[8:11], v131 offset:4096
        ds_load_b128 v[12:15], v131 offset:4608
        ds_load_b128 v[16:19], v131 offset:5120
        ds_load_b128 v[20:23], v131 offset:5632
        ds_load_b128 v[24:27], v131 offset:6144
        ds_load_b128 v[28:31], v131 offset:6656
        ds_load_b128 v[32:35], v131 offset:7168
        ds_load_b128 v[36:39], v131 offset:7680
        s_wait_dscnt 0x0
        // a row this pair saw no key of is left out
        v_cmp_ne_u32_e32 vcc_lo, v106, v135
        v_cmp_neq_f32_e64 s34, 0, v107
        s_or_b32 vcc_lo, vcc_lo, s34
        s_and_saveexec_b32 s35, vcc_lo
        v_fmac_f32 v72, v8, v104
        v_fmac_f32 v73, v9, v104
        v_fmac_f32 v74, v10, v104
        v_fmac_f32 v75, v11, v104
        v_fmac_f32 v76, v12, v104
        v_fmac_f32 v77, v13, v104
        v_fmac_f32 v78, v14, v104
        v_fmac_f32 v79, v15, v104
        v_fmac_f32 v80, v16, v104
        v_fmac_f32 v81, v17, v104
        v_fmac_f32 v82, v18, v104
        v_fmac_f32 v83, v19, v104
        v_fmac_f32 v84, v20, v104
        v_fmac_f32 v85, v21, v104
        v_fmac_f32 v86, v22, v104
        v_fmac_f32 v87, v23, v104
        v_fmac_f32 v88, v24, v104
        v_fmac_f32 v89, v25, v104
        v_fmac_f32 v90, v26, v104
        v_fmac_f32 v91, v27, v104
        v_fmac_f32 v92, v28, v104
        v_fmac_f32 v93, v29, v104
        v_fmac_f32 v94, v30, v104
        v_fmac_f32 v95, v31, v104
        v_fmac_f32 v96, v32, v104
        v_fmac_f32 v97, v33, v104
        v_fmac_f32 v98, v34, v104
        v_fmac_f32 v99, v35, v104
        v_fmac_f32 v100, v36, v104
        v_fmac_f32 v101, v37, v104
        v_fmac_f32 v102, v38, v104
        v_fmac_f32 v103, v39, v104
        s_mov_b32 exec_lo, s35
        s_barrier_signal -1
        s_barrier_wait -1
        s_branch .Lfolded
.Lgive:
        s_cmp_lg_u32 s48, 1
        s_cbranch_scc1 .Lgiven1
        ds_store_b128 v131, v[40:43] offset:0
        ds_store_b128 v131, v[44:47] offset:512
        ds_store_b128 v131, v[48:51] offset:1024
        ds_store_b128 v131, v[52:55] offset:1536
        ds_store_b128 v131, v[56:59] offset:2048
        ds_store_b128 v131, v[60:63] offset:2560
        ds_store_b128 v131, v[64:67] offset:3072
        ds_store_b128 v131, v[68:71] offset:3584
        ds_store_b128 v131, v[72:75] offset:4096
        ds_store_b128 v131, v[76:79] offset:4608
        ds_store_b128 v131, v[80:83] offset:5120
        ds_store_b128 v131, v[84:87] offset:5632
        ds_store_b128 v131, v[88:91] offset:6144
        ds_store_b128 v131, v[92:95] offset:6656
        ds_store_b128 v131, v[96:99] offset:7168
        ds_store_b128 v131, v[100:103] offset:7680
        s_wait_dscnt 0x0
.Lgiven1:
        s_barrier_signal -1
        s_barrier_wait -1
        s_barrier_signal -1
        s_barrier_wait -1
        s_cmp_lg_u32 s48, 2
        s_cbranch_scc1 .Lgiven2
        ds_store_b128 v131, v[40:43] offset:0
        ds_store_b128 v131, v[44:47] offset:512
        ds_store_b128 v131, v[48:51] offset:1024
        ds_store_b128 v131, v[52:55] offset:1536
        ds_store_b128 v131, v[56:59] offset:2048
        ds_store_b128 v131, v[60:63] offset:2560
        ds_store_b128 v131, v[64:67] offset:3072
        ds_store_b128 v131, v[68:71] offset:3584
        ds_store_b128 v131, v[72:75] offset:4096
        ds_store_b128 v131, v[76:79] offset:4608
        ds_store_b128 v131, v[80:83] offset:5120
        ds_store_b128 v131, v[84:87] offset:5632
        ds_store_b128 v131, v[88:91] offset:6144
        ds_store_b128 v131, v[92:95] offset:6656
        ds_store_b128 v131, v[96:99] offset:7168
        ds_store_b128 v131, v[100:103] offset:7680
        s_wait_dscnt 0x0
.Lgiven2:
        s_barrier_signal -1
        s_barrier_wait -1
        s_barrier_signal -1
        s_barrier_wait -1
        s_cmp_lg_u32 s48, 3
        s_cbranch_scc1 .Lgiven3
        ds_store_b128 v131, v[40:43] offset:0
        ds_store_b128 v131, v[44:47] offset:512
        ds_store_b128 v131, v[48:51] offset:1024
        ds_store_b128 v131, v[52:55] offset:1536
        ds_store_b128 v131, v[56:59] offset:2048
        ds_store_b128 v131, v[60:63] offset:2560
        ds_store_b128 v131, v[64:67] offset:3072
        ds_store_b128 v131, v[68:71] offset:3584
        ds_store_b128 v131, v[72:75] offset:4096
        ds_store_b128 v131, v[76:79] offset:4608
        ds_store_b128 v131, v[80:83] offset:5120
        ds_store_b128 v131, v[84:87] offset:5632
        ds_store_b128 v131, v[88:91] offset:6144
        ds_store_b128 v131, v[92:95] offset:6656
        ds_store_b128 v131, v[96:99] offset:7168
        ds_store_b128 v131, v[100:103] offset:7680
        s_wait_dscnt 0x0
.Lgiven3:
        s_barrier_signal -1
        s_barrier_wait -1
        s_barrier_signal -1
        s_barrier_wait -1
        s_endpgm
.Lfolded:
        // the workgroup's fold scaled its sums to the largest maximum of its units, which it left in the
        // top register and not in the maximum's: that is the maximum it publishes
        v_mov_b32 v128, v105
        // **the spread walk's fold**: s66 the seat's first wave row, the lane's wave row (its seat's
        // last where the lane's row is past the seat's tokens)
        s_load_dword s66, s[0:1], 0x3c
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        v_add_u32 v136, s21, v2
        s_sub_u32 s73, s16, 1
        v_min_u32 v137, s73, v136
        v_add_u32 v137, s66, v137
        // the lane's sums at its wave row: the output's place in the row-major slot
        v_mul_u32_u24 v130, 2048, v137
        v_add_u32 v130, s23, v130
        v_lshlrev_b32 v131, 3, v3
        v_add_u32 v130, v131, v130
        v_lshlrev_b32 v130, 2, v130
        // the row's maximum and total: ((wave row · heads + head) · 2 + half) · 8
        v_mul_u32_u24 v131, 32, v137
        s_lshl_b32 s77, s20, 1
        s_add_u32 s77, s77, s45
        v_add_u32 v131, s77, v131
        v_lshlrev_b32 v131, 3, v131
        v_add_u32 v131, 32768, v131
        // the tile's counter: ((tile's first wave row · heads + head) · 2 + half) · 4
        s_add_u32 s79, s66, s21
        s_mul_i32 s79, s79, 32
        s_add_u32 s79, s79, s77
        s_lshl_b32 s79, s79, 2
        v_mov_b32 v137, s79
        // **arrival first**: the first of the two workgroups publishes, the second folds
        v_mov_b32 v106, 1
        v_cmp_eq_u32_e32 vcc_lo, 0, v1
        s_mov_b32 s80, exec_lo
        s_and_b32 exec_lo, exec_lo, vcc_lo
        global_atomic_add_u32 v107, v137, v106, s[70:71] th:TH_ATOMIC_RETURN scope:SCOPE_DEV
        s_wait_loadcnt 0x0
        s_mov_b32 exec_lo, s80
        v_readfirstlane_b32 s81, v107
        s_cmp_lg_u32 s81, 0
        s_cbranch_scc1 .Lspread_second
        // the first: its sums at its wave rows of its workgroup's slot, by the lanes of the seat's rows,
        // the maximum and total once a row
        s_mul_i32 s75, s68, 2097152
        s_add_u32 s75, s75, 163840
        s_mul_i32 s76, s68, 65536
        s_mov_b32 s78, exec_lo
        v_cmp_gt_u32_e32 vcc_lo, s16, v136
        s_and_b32 exec_lo, exec_lo, vcc_lo
        v_add_u32 v136, s75, v130
        global_store_dwordx4 v136, v[40:43], s[70:71] offset:0 scope:SCOPE_DEV
        global_store_dwordx4 v136, v[44:47], s[70:71] offset:16 scope:SCOPE_DEV
        global_store_dwordx4 v136, v[48:51], s[70:71] offset:64 scope:SCOPE_DEV
        global_store_dwordx4 v136, v[52:55], s[70:71] offset:80 scope:SCOPE_DEV
        global_store_dwordx4 v136, v[56:59], s[70:71] offset:128 scope:SCOPE_DEV
        global_store_dwordx4 v136, v[60:63], s[70:71] offset:144 scope:SCOPE_DEV
        global_store_dwordx4 v136, v[64:67], s[70:71] offset:192 scope:SCOPE_DEV
        global_store_dwordx4 v136, v[68:71], s[70:71] offset:208 scope:SCOPE_DEV
        global_store_dwordx4 v136, v[72:75], s[70:71] offset:256 scope:SCOPE_DEV
        global_store_dwordx4 v136, v[76:79], s[70:71] offset:272 scope:SCOPE_DEV
        global_store_dwordx4 v136, v[80:83], s[70:71] offset:320 scope:SCOPE_DEV
        global_store_dwordx4 v136, v[84:87], s[70:71] offset:336 scope:SCOPE_DEV
        global_store_dwordx4 v136, v[88:91], s[70:71] offset:384 scope:SCOPE_DEV
        global_store_dwordx4 v136, v[92:95], s[70:71] offset:400 scope:SCOPE_DEV
        global_store_dwordx4 v136, v[96:99], s[70:71] offset:448 scope:SCOPE_DEV
        global_store_dwordx4 v136, v[100:103], s[70:71] offset:464 scope:SCOPE_DEV
        v_cmp_eq_u32_e32 vcc_lo, 0, v3
        s_and_b32 exec_lo, exec_lo, vcc_lo
        v_add_u32 v136, s76, v131
        global_store_dwordx2 v136, v[128:129], s[70:71] scope:SCOPE_DEV
        s_mov_b32 exec_lo, s78
        // published before announced: a release at device scope, then the counter's second step
        global_wb scope:SCOPE_DEV
        s_wait_storecnt 0x0
        v_cmp_eq_u32_e32 vcc_lo, 0, v1
        s_and_b32 exec_lo, exec_lo, vcc_lo
        global_atomic_add_u32 v137, v106, s[70:71] scope:SCOPE_DEV
        s_wait_storecnt 0x0
        s_endpgm
.Lspread_second:
        // the second: it waits for the first's announcement (three arrivals' worth: the first's, its own,
        // the first's publication); the first has arrived, so it is running and gets there
        s_cmp_eq_u32 s81, 2
        s_cbranch_scc1 .Lspread_published
        v_mov_b32 v106, 0
.Lspread_wait:
        s_sleep 1
        s_and_b32 exec_lo, exec_lo, vcc_lo
        global_atomic_add_u32 v107, v137, v106, s[70:71] th:TH_ATOMIC_RETURN scope:SCOPE_DEV
        s_wait_loadcnt 0x0
        s_mov_b32 exec_lo, s80
        v_readfirstlane_b32 s81, v107
        s_cmp_lg_u32 s81, 3
        s_cbranch_scc1 .Lspread_wait
.Lspread_published:
        // an acquire at device scope: what the first published, not a cached copy; the counter back to
        // zero for the next dispatch, both workgroups have passed it
        global_inv scope:SCOPE_DEV
        s_wait_loadcnt 0x0
        v_mov_b32 v106, 0
        s_and_b32 exec_lo, exec_lo, vcc_lo
        global_store_dword v137, v106, s[70:71] scope:SCOPE_DEV
        s_mov_b32 exec_lo, s80
        // the other workgroup's slot: s75 its sums, s76 its maxima and totals
        s_sub_u32 s74, 1, s68
        s_mul_i32 s75, s74, 2097152
        s_add_u32 s75, s75, 163840
        s_mul_i32 s76, s74, 65536
        v_add_u32 v136, s75, v130
        v_add_u32 v131, s76, v131
        global_load_dwordx2 v[112:113], v131, s[70:71] scope:SCOPE_DEV
        global_load_dwordx4 v[8:11], v136, s[70:71] offset:0 scope:SCOPE_DEV
        global_load_dwordx4 v[12:15], v136, s[70:71] offset:16 scope:SCOPE_DEV
        global_load_dwordx4 v[16:19], v136, s[70:71] offset:64 scope:SCOPE_DEV
        global_load_dwordx4 v[20:23], v136, s[70:71] offset:80 scope:SCOPE_DEV
        global_load_dwordx4 v[24:27], v136, s[70:71] offset:128 scope:SCOPE_DEV
        global_load_dwordx4 v[28:31], v136, s[70:71] offset:144 scope:SCOPE_DEV
        global_load_dwordx4 v[32:35], v136, s[70:71] offset:192 scope:SCOPE_DEV
        global_load_dwordx4 v[36:39], v136, s[70:71] offset:208 scope:SCOPE_DEV
        s_wait_loadcnt 0x8
        s_cmp_lg_u32 s68, 0
        s_cbranch_scc1 .Lspread_own1
        // this workgroup is workgroup 0
        v_mov_b32 v105, 0xff800000
        v_max_f32 v105, v105, v128
        v_max_f32 v105, v105, v112
        v_sub_f32 v114, v128, v105
        v_mul_f32 v114, 0x3fb8aa3b, v114
        v_exp_f32 v114, v114
        v_sub_f32 v115, v112, v105
        v_mul_f32 v115, 0x3fb8aa3b, v115
        v_exp_f32 v115, v115
        s_nop 1
        v_mul_f32 v129, v129, v114
        v_fmac_f32 v129, v113, v115
        s_wait_loadcnt 0x4
        v_mul_f32 v40, v40, v114
        v_fmac_f32 v40, v8, v115
        v_mul_f32 v41, v41, v114
        v_fmac_f32 v41, v9, v115
        v_mul_f32 v42, v42, v114
        v_fmac_f32 v42, v10, v115
        v_mul_f32 v43, v43, v114
        v_fmac_f32 v43, v11, v115
        v_mul_f32 v44, v44, v114
        v_fmac_f32 v44, v12, v115
        v_mul_f32 v45, v45, v114
        v_fmac_f32 v45, v13, v115
        v_mul_f32 v46, v46, v114
        v_fmac_f32 v46, v14, v115
        v_mul_f32 v47, v47, v114
        v_fmac_f32 v47, v15, v115
        v_mul_f32 v48, v48, v114
        v_fmac_f32 v48, v16, v115
        v_mul_f32 v49, v49, v114
        v_fmac_f32 v49, v17, v115
        v_mul_f32 v50, v50, v114
        v_fmac_f32 v50, v18, v115
        v_mul_f32 v51, v51, v114
        v_fmac_f32 v51, v19, v115
        v_mul_f32 v52, v52, v114
        v_fmac_f32 v52, v20, v115
        v_mul_f32 v53, v53, v114
        v_fmac_f32 v53, v21, v115
        v_mul_f32 v54, v54, v114
        v_fmac_f32 v54, v22, v115
        v_mul_f32 v55, v55, v114
        v_fmac_f32 v55, v23, v115
        global_load_dwordx4 v[8:11], v136, s[70:71] offset:256 scope:SCOPE_DEV
        global_load_dwordx4 v[12:15], v136, s[70:71] offset:272 scope:SCOPE_DEV
        global_load_dwordx4 v[16:19], v136, s[70:71] offset:320 scope:SCOPE_DEV
        global_load_dwordx4 v[20:23], v136, s[70:71] offset:336 scope:SCOPE_DEV
        s_wait_loadcnt 0x4
        v_mul_f32 v56, v56, v114
        v_fmac_f32 v56, v24, v115
        v_mul_f32 v57, v57, v114
        v_fmac_f32 v57, v25, v115
        v_mul_f32 v58, v58, v114
        v_fmac_f32 v58, v26, v115
        v_mul_f32 v59, v59, v114
        v_fmac_f32 v59, v27, v115
        v_mul_f32 v60, v60, v114
        v_fmac_f32 v60, v28, v115
        v_mul_f32 v61, v61, v114
        v_fmac_f32 v61, v29, v115
        v_mul_f32 v62, v62, v114
        v_fmac_f32 v62, v30, v115
        v_mul_f32 v63, v63, v114
        v_fmac_f32 v63, v31, v115
        v_mul_f32 v64, v64, v114
        v_fmac_f32 v64, v32, v115
        v_mul_f32 v65, v65, v114
        v_fmac_f32 v65, v33, v115
        v_mul_f32 v66, v66, v114
        v_fmac_f32 v66, v34, v115
        v_mul_f32 v67, v67, v114
        v_fmac_f32 v67, v35, v115
        v_mul_f32 v68, v68, v114
        v_fmac_f32 v68, v36, v115
        v_mul_f32 v69, v69, v114
        v_fmac_f32 v69, v37, v115
        v_mul_f32 v70, v70, v114
        v_fmac_f32 v70, v38, v115
        v_mul_f32 v71, v71, v114
        v_fmac_f32 v71, v39, v115
        global_load_dwordx4 v[24:27], v136, s[70:71] offset:384 scope:SCOPE_DEV
        global_load_dwordx4 v[28:31], v136, s[70:71] offset:400 scope:SCOPE_DEV
        global_load_dwordx4 v[32:35], v136, s[70:71] offset:448 scope:SCOPE_DEV
        global_load_dwordx4 v[36:39], v136, s[70:71] offset:464 scope:SCOPE_DEV
        s_wait_loadcnt 0x4
        v_mul_f32 v72, v72, v114
        v_fmac_f32 v72, v8, v115
        v_mul_f32 v73, v73, v114
        v_fmac_f32 v73, v9, v115
        v_mul_f32 v74, v74, v114
        v_fmac_f32 v74, v10, v115
        v_mul_f32 v75, v75, v114
        v_fmac_f32 v75, v11, v115
        v_mul_f32 v76, v76, v114
        v_fmac_f32 v76, v12, v115
        v_mul_f32 v77, v77, v114
        v_fmac_f32 v77, v13, v115
        v_mul_f32 v78, v78, v114
        v_fmac_f32 v78, v14, v115
        v_mul_f32 v79, v79, v114
        v_fmac_f32 v79, v15, v115
        v_mul_f32 v80, v80, v114
        v_fmac_f32 v80, v16, v115
        v_mul_f32 v81, v81, v114
        v_fmac_f32 v81, v17, v115
        v_mul_f32 v82, v82, v114
        v_fmac_f32 v82, v18, v115
        v_mul_f32 v83, v83, v114
        v_fmac_f32 v83, v19, v115
        v_mul_f32 v84, v84, v114
        v_fmac_f32 v84, v20, v115
        v_mul_f32 v85, v85, v114
        v_fmac_f32 v85, v21, v115
        v_mul_f32 v86, v86, v114
        v_fmac_f32 v86, v22, v115
        v_mul_f32 v87, v87, v114
        v_fmac_f32 v87, v23, v115
        s_wait_loadcnt 0x0
        v_mul_f32 v88, v88, v114
        v_fmac_f32 v88, v24, v115
        v_mul_f32 v89, v89, v114
        v_fmac_f32 v89, v25, v115
        v_mul_f32 v90, v90, v114
        v_fmac_f32 v90, v26, v115
        v_mul_f32 v91, v91, v114
        v_fmac_f32 v91, v27, v115
        v_mul_f32 v92, v92, v114
        v_fmac_f32 v92, v28, v115
        v_mul_f32 v93, v93, v114
        v_fmac_f32 v93, v29, v115
        v_mul_f32 v94, v94, v114
        v_fmac_f32 v94, v30, v115
        v_mul_f32 v95, v95, v114
        v_fmac_f32 v95, v31, v115
        v_mul_f32 v96, v96, v114
        v_fmac_f32 v96, v32, v115
        v_mul_f32 v97, v97, v114
        v_fmac_f32 v97, v33, v115
        v_mul_f32 v98, v98, v114
        v_fmac_f32 v98, v34, v115
        v_mul_f32 v99, v99, v114
        v_fmac_f32 v99, v35, v115
        v_mul_f32 v100, v100, v114
        v_fmac_f32 v100, v36, v115
        v_mul_f32 v101, v101, v114
        v_fmac_f32 v101, v37, v115
        v_mul_f32 v102, v102, v114
        v_fmac_f32 v102, v38, v115
        v_mul_f32 v103, v103, v114
        v_fmac_f32 v103, v39, v115
        v_mov_b32 v128, v105
        s_branch .Lspread_folded
.Lspread_own1:
        // this workgroup is workgroup 1
        v_mov_b32 v105, 0xff800000
        v_max_f32 v105, v105, v112
        v_max_f32 v105, v105, v128
        v_sub_f32 v114, v112, v105
        v_mul_f32 v114, 0x3fb8aa3b, v114
        v_exp_f32 v114, v114
        v_sub_f32 v115, v128, v105
        v_mul_f32 v115, 0x3fb8aa3b, v115
        v_exp_f32 v115, v115
        s_nop 1
        v_mov_b32 v116, v113
        v_mul_f32 v116, v116, v114
        v_fma_f32 v129, v129, v115, v116
        s_wait_loadcnt 0x4
        v_mul_f32 v8, v8, v114
        v_fma_f32 v40, v40, v115, v8
        v_mul_f32 v9, v9, v114
        v_fma_f32 v41, v41, v115, v9
        v_mul_f32 v10, v10, v114
        v_fma_f32 v42, v42, v115, v10
        v_mul_f32 v11, v11, v114
        v_fma_f32 v43, v43, v115, v11
        v_mul_f32 v12, v12, v114
        v_fma_f32 v44, v44, v115, v12
        v_mul_f32 v13, v13, v114
        v_fma_f32 v45, v45, v115, v13
        v_mul_f32 v14, v14, v114
        v_fma_f32 v46, v46, v115, v14
        v_mul_f32 v15, v15, v114
        v_fma_f32 v47, v47, v115, v15
        v_mul_f32 v16, v16, v114
        v_fma_f32 v48, v48, v115, v16
        v_mul_f32 v17, v17, v114
        v_fma_f32 v49, v49, v115, v17
        v_mul_f32 v18, v18, v114
        v_fma_f32 v50, v50, v115, v18
        v_mul_f32 v19, v19, v114
        v_fma_f32 v51, v51, v115, v19
        v_mul_f32 v20, v20, v114
        v_fma_f32 v52, v52, v115, v20
        v_mul_f32 v21, v21, v114
        v_fma_f32 v53, v53, v115, v21
        v_mul_f32 v22, v22, v114
        v_fma_f32 v54, v54, v115, v22
        v_mul_f32 v23, v23, v114
        v_fma_f32 v55, v55, v115, v23
        global_load_dwordx4 v[8:11], v136, s[70:71] offset:256 scope:SCOPE_DEV
        global_load_dwordx4 v[12:15], v136, s[70:71] offset:272 scope:SCOPE_DEV
        global_load_dwordx4 v[16:19], v136, s[70:71] offset:320 scope:SCOPE_DEV
        global_load_dwordx4 v[20:23], v136, s[70:71] offset:336 scope:SCOPE_DEV
        s_wait_loadcnt 0x4
        v_mul_f32 v24, v24, v114
        v_fma_f32 v56, v56, v115, v24
        v_mul_f32 v25, v25, v114
        v_fma_f32 v57, v57, v115, v25
        v_mul_f32 v26, v26, v114
        v_fma_f32 v58, v58, v115, v26
        v_mul_f32 v27, v27, v114
        v_fma_f32 v59, v59, v115, v27
        v_mul_f32 v28, v28, v114
        v_fma_f32 v60, v60, v115, v28
        v_mul_f32 v29, v29, v114
        v_fma_f32 v61, v61, v115, v29
        v_mul_f32 v30, v30, v114
        v_fma_f32 v62, v62, v115, v30
        v_mul_f32 v31, v31, v114
        v_fma_f32 v63, v63, v115, v31
        v_mul_f32 v32, v32, v114
        v_fma_f32 v64, v64, v115, v32
        v_mul_f32 v33, v33, v114
        v_fma_f32 v65, v65, v115, v33
        v_mul_f32 v34, v34, v114
        v_fma_f32 v66, v66, v115, v34
        v_mul_f32 v35, v35, v114
        v_fma_f32 v67, v67, v115, v35
        v_mul_f32 v36, v36, v114
        v_fma_f32 v68, v68, v115, v36
        v_mul_f32 v37, v37, v114
        v_fma_f32 v69, v69, v115, v37
        v_mul_f32 v38, v38, v114
        v_fma_f32 v70, v70, v115, v38
        v_mul_f32 v39, v39, v114
        v_fma_f32 v71, v71, v115, v39
        global_load_dwordx4 v[24:27], v136, s[70:71] offset:384 scope:SCOPE_DEV
        global_load_dwordx4 v[28:31], v136, s[70:71] offset:400 scope:SCOPE_DEV
        global_load_dwordx4 v[32:35], v136, s[70:71] offset:448 scope:SCOPE_DEV
        global_load_dwordx4 v[36:39], v136, s[70:71] offset:464 scope:SCOPE_DEV
        s_wait_loadcnt 0x4
        v_mul_f32 v8, v8, v114
        v_fma_f32 v72, v72, v115, v8
        v_mul_f32 v9, v9, v114
        v_fma_f32 v73, v73, v115, v9
        v_mul_f32 v10, v10, v114
        v_fma_f32 v74, v74, v115, v10
        v_mul_f32 v11, v11, v114
        v_fma_f32 v75, v75, v115, v11
        v_mul_f32 v12, v12, v114
        v_fma_f32 v76, v76, v115, v12
        v_mul_f32 v13, v13, v114
        v_fma_f32 v77, v77, v115, v13
        v_mul_f32 v14, v14, v114
        v_fma_f32 v78, v78, v115, v14
        v_mul_f32 v15, v15, v114
        v_fma_f32 v79, v79, v115, v15
        v_mul_f32 v16, v16, v114
        v_fma_f32 v80, v80, v115, v16
        v_mul_f32 v17, v17, v114
        v_fma_f32 v81, v81, v115, v17
        v_mul_f32 v18, v18, v114
        v_fma_f32 v82, v82, v115, v18
        v_mul_f32 v19, v19, v114
        v_fma_f32 v83, v83, v115, v19
        v_mul_f32 v20, v20, v114
        v_fma_f32 v84, v84, v115, v20
        v_mul_f32 v21, v21, v114
        v_fma_f32 v85, v85, v115, v21
        v_mul_f32 v22, v22, v114
        v_fma_f32 v86, v86, v115, v22
        v_mul_f32 v23, v23, v114
        v_fma_f32 v87, v87, v115, v23
        s_wait_loadcnt 0x0
        v_mul_f32 v24, v24, v114
        v_fma_f32 v88, v88, v115, v24
        v_mul_f32 v25, v25, v114
        v_fma_f32 v89, v89, v115, v25
        v_mul_f32 v26, v26, v114
        v_fma_f32 v90, v90, v115, v26
        v_mul_f32 v27, v27, v114
        v_fma_f32 v91, v91, v115, v27
        v_mul_f32 v28, v28, v114
        v_fma_f32 v92, v92, v115, v28
        v_mul_f32 v29, v29, v114
        v_fma_f32 v93, v93, v115, v29
        v_mul_f32 v30, v30, v114
        v_fma_f32 v94, v94, v115, v30
        v_mul_f32 v31, v31, v114
        v_fma_f32 v95, v95, v115, v31
        v_mul_f32 v32, v32, v114
        v_fma_f32 v96, v96, v115, v32
        v_mul_f32 v33, v33, v114
        v_fma_f32 v97, v97, v115, v33
        v_mul_f32 v34, v34, v114
        v_fma_f32 v98, v98, v115, v34
        v_mul_f32 v35, v35, v114
        v_fma_f32 v99, v99, v115, v35
        v_mul_f32 v36, v36, v114
        v_fma_f32 v100, v100, v115, v36
        v_mul_f32 v37, v37, v114
        v_fma_f32 v101, v101, v115, v37
        v_mul_f32 v38, v38, v114
        v_fma_f32 v102, v102, v115, v38
        v_mul_f32 v39, v39, v114
        v_fma_f32 v103, v103, v115, v39
        v_mov_b32 v128, v105
.Lspread_folded:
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
        // the products' tile of the stored rows, where the seat's record names one
        s_load_dwordx2 s[64:65], s[0:1], 0x28
        s_load_dword s66, s[0:1], 0x3c
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        s_cmp_eq_u64 s[64:65], 0
        s_cbranch_scc1 .Ltiled
        // row t's place: (t >> 4) · 32 W + (t & 15) · 16; this lane's eight columns c (a multiple of
        // eight): (c >> 7) · 4096 + ((c >> 4) & 7) · 512 + ((c >> 3) & 1) · 256
        v_add_u32 v104, s21, v2
        v_add_u32 v104, s66, v104
        v_lshrrev_b32 v105, 4, v104
        v_mul_u32_u24 v105, 65536, v105
        v_and_b32 v104, 15, v104
        v_lshl_add_u32 v104, v104, 4, v105
        v_lshl_add_u32 v104, v3, 8, v104
        // the head's first column s23, a multiple of 128: 32 bytes a column
        s_lshl_b32 s67, s23, 5
        v_add_u32 v104, s67, v104
        // within a lane the eight values in the order 0, 2, 1, 3, 4, 6, 5, 7, as PrefillHalf stores them
        v_cvt_f16_f32 v112, v40
        v_cvt_f16_f32 v113, v42
        v_cvt_f16_f32 v114, v41
        v_cvt_f16_f32 v115, v43
        v_cvt_f16_f32 v116, v44
        v_cvt_f16_f32 v117, v46
        v_cvt_f16_f32 v118, v45
        v_cvt_f16_f32 v119, v47
        v_pack_b32_f16 v120, v112, v113
        v_pack_b32_f16 v121, v114, v115
        v_pack_b32_f16 v122, v116, v117
        v_pack_b32_f16 v123, v118, v119
        global_store_dwordx4 v104, v[120:123], s[64:65] offset:0
        // within a lane the eight values in the order 0, 2, 1, 3, 4, 6, 5, 7, as PrefillHalf stores them
        v_cvt_f16_f32 v112, v48
        v_cvt_f16_f32 v113, v50
        v_cvt_f16_f32 v114, v49
        v_cvt_f16_f32 v115, v51
        v_cvt_f16_f32 v116, v52
        v_cvt_f16_f32 v117, v54
        v_cvt_f16_f32 v118, v53
        v_cvt_f16_f32 v119, v55
        v_pack_b32_f16 v124, v112, v113
        v_pack_b32_f16 v125, v114, v115
        v_pack_b32_f16 v126, v116, v117
        v_pack_b32_f16 v127, v118, v119
        global_store_dwordx4 v104, v[124:127], s[64:65] offset:512
        // within a lane the eight values in the order 0, 2, 1, 3, 4, 6, 5, 7, as PrefillHalf stores them
        v_cvt_f16_f32 v112, v56
        v_cvt_f16_f32 v113, v58
        v_cvt_f16_f32 v114, v57
        v_cvt_f16_f32 v115, v59
        v_cvt_f16_f32 v116, v60
        v_cvt_f16_f32 v117, v62
        v_cvt_f16_f32 v118, v61
        v_cvt_f16_f32 v119, v63
        v_pack_b32_f16 v120, v112, v113
        v_pack_b32_f16 v121, v114, v115
        v_pack_b32_f16 v122, v116, v117
        v_pack_b32_f16 v123, v118, v119
        global_store_dwordx4 v104, v[120:123], s[64:65] offset:1024
        // within a lane the eight values in the order 0, 2, 1, 3, 4, 6, 5, 7, as PrefillHalf stores them
        v_cvt_f16_f32 v112, v64
        v_cvt_f16_f32 v113, v66
        v_cvt_f16_f32 v114, v65
        v_cvt_f16_f32 v115, v67
        v_cvt_f16_f32 v116, v68
        v_cvt_f16_f32 v117, v70
        v_cvt_f16_f32 v118, v69
        v_cvt_f16_f32 v119, v71
        v_pack_b32_f16 v124, v112, v113
        v_pack_b32_f16 v125, v114, v115
        v_pack_b32_f16 v126, v116, v117
        v_pack_b32_f16 v127, v118, v119
        global_store_dwordx4 v104, v[124:127], s[64:65] offset:1536
        // within a lane the eight values in the order 0, 2, 1, 3, 4, 6, 5, 7, as PrefillHalf stores them
        v_cvt_f16_f32 v112, v72
        v_cvt_f16_f32 v113, v74
        v_cvt_f16_f32 v114, v73
        v_cvt_f16_f32 v115, v75
        v_cvt_f16_f32 v116, v76
        v_cvt_f16_f32 v117, v78
        v_cvt_f16_f32 v118, v77
        v_cvt_f16_f32 v119, v79
        v_pack_b32_f16 v120, v112, v113
        v_pack_b32_f16 v121, v114, v115
        v_pack_b32_f16 v122, v116, v117
        v_pack_b32_f16 v123, v118, v119
        global_store_dwordx4 v104, v[120:123], s[64:65] offset:2048
        // within a lane the eight values in the order 0, 2, 1, 3, 4, 6, 5, 7, as PrefillHalf stores them
        v_cvt_f16_f32 v112, v80
        v_cvt_f16_f32 v113, v82
        v_cvt_f16_f32 v114, v81
        v_cvt_f16_f32 v115, v83
        v_cvt_f16_f32 v116, v84
        v_cvt_f16_f32 v117, v86
        v_cvt_f16_f32 v118, v85
        v_cvt_f16_f32 v119, v87
        v_pack_b32_f16 v124, v112, v113
        v_pack_b32_f16 v125, v114, v115
        v_pack_b32_f16 v126, v116, v117
        v_pack_b32_f16 v127, v118, v119
        global_store_dwordx4 v104, v[124:127], s[64:65] offset:2560
        // within a lane the eight values in the order 0, 2, 1, 3, 4, 6, 5, 7, as PrefillHalf stores them
        v_cvt_f16_f32 v112, v88
        v_cvt_f16_f32 v113, v90
        v_cvt_f16_f32 v114, v89
        v_cvt_f16_f32 v115, v91
        v_cvt_f16_f32 v116, v92
        v_cvt_f16_f32 v117, v94
        v_cvt_f16_f32 v118, v93
        v_cvt_f16_f32 v119, v95
        v_pack_b32_f16 v120, v112, v113
        v_pack_b32_f16 v121, v114, v115
        v_pack_b32_f16 v122, v116, v117
        v_pack_b32_f16 v123, v118, v119
        global_store_dwordx4 v104, v[120:123], s[64:65] offset:3072
        // within a lane the eight values in the order 0, 2, 1, 3, 4, 6, 5, 7, as PrefillHalf stores them
        v_cvt_f16_f32 v112, v96
        v_cvt_f16_f32 v113, v98
        v_cvt_f16_f32 v114, v97
        v_cvt_f16_f32 v115, v99
        v_cvt_f16_f32 v116, v100
        v_cvt_f16_f32 v117, v102
        v_cvt_f16_f32 v118, v101
        v_cvt_f16_f32 v119, v103
        v_pack_b32_f16 v124, v112, v113
        v_pack_b32_f16 v125, v114, v115
        v_pack_b32_f16 v126, v116, v117
        v_pack_b32_f16 v127, v118, v119
        global_store_dwordx4 v104, v[124:127], s[64:65] offset:3584
.Ltiled:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Ldone:
        s_mov_b32 exec_lo, s33
        s_endpgm
