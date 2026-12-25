// =============================================================================
// File: attention_flash_fp8k_fp8v_h12_gfx1201_v1.s
// Description: Project-owned gfx1201 causal grouped-query prompt attention over the dense engine's FP8 cache of one card's share of a tensor-parallel group's heads (ADR-0050 amendment of 2026-11-27): 12 heads of one hundred and twenty-eight elements over 3 key heads, a query row of 1536 and a cache row of 384 elements. The whole model's FP8 program's body emitted at this geometry, so every head answers what it answers.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj attention_flash_fp8k_fp8v_h12_gfx1201_v1.s
// =============================================================================

        .text
        // **A key block is sixteen positions of codes and then their scales**, so a position
        // costs ROWBYTES of its block: a block's bytes are sixteen of them, and a tile is a block.
        // SCALEPLANE is where a block's scales begin, a head's sixteen side by side.
        .set ROWBYTES, 396
        .set SCALEPLANE, 6144
        .set KVBLOCK, 16
        .set LOGKVBLOCK, 4
        .if (16 > KVBLOCK) || (KVBLOCK % 16) != 0
        .error "a key tile can straddle two cache blocks, and one table entry answers the tile"
        .endif
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dword s14, s[0:1], 0x30
        s_load_dword s18, s[0:1], 0x34
        s_load_dwordx2 s[30:31], s[0:1], 0x38
        s_wait_kmcnt 0x0
        v_and_b32 v1, 31, v0
        v_and_b32 v2, 15, v1
        v_lshrrev_b32 v3, 4, v1
        s_mov_b32 s19, ttmp9
        // the head count is not a power of two, so the tile of queries and the head come
        // out of a division rather than a shift and a mask
        v_mov_b32 v4, s19
        v_cvt_f32_u32 v5, 12
        v_rcp_iflag_f32 v5, v5
        s_nop 1
        v_mul_f32 v5, 0x3f7ffffc, v5
        v_cvt_f32_u32 v6, v4
        v_mul_f32 v5, v6, v5
        v_trunc_f32 v5, v5
        v_cvt_u32_f32 v5, v5
        v_mul_lo_u32 v6, 12, v5
        v_sub_u32 v6, v4, v6
        v_cmp_ge_u32 vcc_lo, v6, 12
        v_mov_b32 v4, 12
        v_cndmask_b32 v4, 0, v4, vcc_lo
        v_sub_u32 v6, v6, v4
        v_mov_b32 v4, 1
        v_cndmask_b32 v4, 0, v4, vcc_lo
        v_add_u32 v5, v5, v4
        v_readfirstlane_b32 s21, v5
        v_readfirstlane_b32 s20, v6
        s_lshl_b32 s21, s21, 4
        s_lshr_b32 s39, s20, 2
        s_mul_i32 s22, s39, 128
        // **Where the first tile of the cache physically is.** A tile is sixteen consecutive
        // positions and so is a block (`KVBLOCK`), so a tile never straddles two of
        // them and one entry of the block table answers the whole tile. `TF-P02-054`.
        s_load_dword s33, s[30:31], 0x0
        s_wait_kmcnt 0x0
        // **Two pools, two units.** The value row is still counted in elements; the key row is
        // counted in bytes, because four bits an element is not a shift of an element index. So
        // `s33` carries the row this tile begins at and both bases are derived from it — and the
        // layer is named by the pointer alone, because one first element could not serve both.
        s_lshl_b32 s33, s33, LOGKVBLOCK
        s_mul_i32 s34, s33, 384
        s_add_u32 s22, s34, s22
        s_mul_i32 s34, s33, ROWBYTES
        s_lshl_b32 s37, s39, 7
        s_add_u32 s37, s34, s37
        s_lshl_b32 s38, s39, 6
        s_add_u32 s38, s38, SCALEPLANE
        s_add_u32 s38, s34, s38
        s_mul_i32 s23, s20, 128
        // this lane's query, absolute, and the first key its row of the score tile holds
        v_lshlrev_b32 v181, 3, v3
        v_add_u32 v182, s21, v2
        v_add_u32 v182, s14, v182
        v_mov_b32 v183, 0xf149f2ca
        // the identity lane pattern, so the exchange swaps the two halves of the wave
        // rather than broadcasting one lane of them
        s_mov_b32 s28, 0x76543210
        s_mov_b32 s29, 0xfedcba98
        // query operand: loaded as single precision, converted once
        v_add_u32 v184, s21, v2
        v_mul_u32_u24 v180, 1536, v184
        v_add_u32 v180, s23, v180
        v_lshlrev_b32 v184, 6, v3
        v_add_u32 v180, v184, v180
        v_lshlrev_b32 v180, 2, v180
        global_load_dwordx4 v[184:187], v180, s[6:7] offset:0
        global_load_dwordx4 v[188:191], v180, s[6:7] offset:16
        global_load_dwordx4 v[192:195], v180, s[6:7] offset:32
        global_load_dwordx4 v[196:199], v180, s[6:7] offset:48
        s_wait_loadcnt 0x0
        v_cvt_f16_f32 v184, v184
        v_cvt_f16_f32 v185, v185
        v_cvt_f16_f32 v186, v186
        v_cvt_f16_f32 v187, v187
        v_cvt_f16_f32 v188, v188
        v_cvt_f16_f32 v189, v189
        v_cvt_f16_f32 v190, v190
        v_cvt_f16_f32 v191, v191
        v_pack_b32_f16 v8, v184, v185
        v_pack_b32_f16 v9, v186, v187
        v_pack_b32_f16 v10, v188, v189
        v_pack_b32_f16 v11, v190, v191
        v_cvt_f16_f32 v192, v192
        v_cvt_f16_f32 v193, v193
        v_cvt_f16_f32 v194, v194
        v_cvt_f16_f32 v195, v195
        v_cvt_f16_f32 v196, v196
        v_cvt_f16_f32 v197, v197
        v_cvt_f16_f32 v198, v198
        v_cvt_f16_f32 v199, v199
        v_pack_b32_f16 v12, v192, v193
        v_pack_b32_f16 v13, v194, v195
        v_pack_b32_f16 v14, v196, v197
        v_pack_b32_f16 v15, v198, v199
        global_load_dwordx4 v[184:187], v180, s[6:7] offset:64
        global_load_dwordx4 v[188:191], v180, s[6:7] offset:80
        global_load_dwordx4 v[192:195], v180, s[6:7] offset:96
        global_load_dwordx4 v[196:199], v180, s[6:7] offset:112
        s_wait_loadcnt 0x0
        v_cvt_f16_f32 v184, v184
        v_cvt_f16_f32 v185, v185
        v_cvt_f16_f32 v186, v186
        v_cvt_f16_f32 v187, v187
        v_cvt_f16_f32 v188, v188
        v_cvt_f16_f32 v189, v189
        v_cvt_f16_f32 v190, v190
        v_cvt_f16_f32 v191, v191
        v_pack_b32_f16 v16, v184, v185
        v_pack_b32_f16 v17, v186, v187
        v_pack_b32_f16 v18, v188, v189
        v_pack_b32_f16 v19, v190, v191
        v_cvt_f16_f32 v192, v192
        v_cvt_f16_f32 v193, v193
        v_cvt_f16_f32 v194, v194
        v_cvt_f16_f32 v195, v195
        v_cvt_f16_f32 v196, v196
        v_cvt_f16_f32 v197, v197
        v_cvt_f16_f32 v198, v198
        v_cvt_f16_f32 v199, v199
        v_pack_b32_f16 v20, v192, v193
        v_pack_b32_f16 v21, v194, v195
        v_pack_b32_f16 v22, v196, v197
        v_pack_b32_f16 v23, v198, v199
        global_load_dwordx4 v[184:187], v180, s[6:7] offset:128
        global_load_dwordx4 v[188:191], v180, s[6:7] offset:144
        global_load_dwordx4 v[192:195], v180, s[6:7] offset:160
        global_load_dwordx4 v[196:199], v180, s[6:7] offset:176
        s_wait_loadcnt 0x0
        v_cvt_f16_f32 v184, v184
        v_cvt_f16_f32 v185, v185
        v_cvt_f16_f32 v186, v186
        v_cvt_f16_f32 v187, v187
        v_cvt_f16_f32 v188, v188
        v_cvt_f16_f32 v189, v189
        v_cvt_f16_f32 v190, v190
        v_cvt_f16_f32 v191, v191
        v_pack_b32_f16 v24, v184, v185
        v_pack_b32_f16 v25, v186, v187
        v_pack_b32_f16 v26, v188, v189
        v_pack_b32_f16 v27, v190, v191
        v_cvt_f16_f32 v192, v192
        v_cvt_f16_f32 v193, v193
        v_cvt_f16_f32 v194, v194
        v_cvt_f16_f32 v195, v195
        v_cvt_f16_f32 v196, v196
        v_cvt_f16_f32 v197, v197
        v_cvt_f16_f32 v198, v198
        v_cvt_f16_f32 v199, v199
        v_pack_b32_f16 v28, v192, v193
        v_pack_b32_f16 v29, v194, v195
        v_pack_b32_f16 v30, v196, v197
        v_pack_b32_f16 v31, v198, v199
        global_load_dwordx4 v[184:187], v180, s[6:7] offset:192
        global_load_dwordx4 v[188:191], v180, s[6:7] offset:208
        global_load_dwordx4 v[192:195], v180, s[6:7] offset:224
        global_load_dwordx4 v[196:199], v180, s[6:7] offset:240
        s_wait_loadcnt 0x0
        v_cvt_f16_f32 v184, v184
        v_cvt_f16_f32 v185, v185
        v_cvt_f16_f32 v186, v186
        v_cvt_f16_f32 v187, v187
        v_cvt_f16_f32 v188, v188
        v_cvt_f16_f32 v189, v189
        v_cvt_f16_f32 v190, v190
        v_cvt_f16_f32 v191, v191
        v_pack_b32_f16 v32, v184, v185
        v_pack_b32_f16 v33, v186, v187
        v_pack_b32_f16 v34, v188, v189
        v_pack_b32_f16 v35, v190, v191
        v_cvt_f16_f32 v192, v192
        v_cvt_f16_f32 v193, v193
        v_cvt_f16_f32 v194, v194
        v_cvt_f16_f32 v195, v195
        v_cvt_f16_f32 v196, v196
        v_cvt_f16_f32 v197, v197
        v_cvt_f16_f32 v198, v198
        v_cvt_f16_f32 v199, v199
        v_pack_b32_f16 v36, v192, v193
        v_pack_b32_f16 v37, v194, v195
        v_pack_b32_f16 v38, v196, v197
        v_pack_b32_f16 v39, v198, v199
        // key operand address: key is the lane modulo sixteen, eight dimensions of one position
        // a lane's sixty-four codes of its key: block + key * row + head * 128 + 64 * half
        v_mul_u32_u24 v178, 384, v2
        v_add_u32 v178, s37, v178
        v_lshlrev_b32 v184, 6, v3
        v_add_u32 v178, v184, v178
        // and the scales of the eight keys its rows of the score tile hold
        v_lshlrev_b32 v200, 5, v3
        v_add_u32 v200, s38, v200
        // transposed value operand: donor lane D covers position 8*(D/16) + D mod 8
        // and the sixteen bytes from 16*((D/8) mod 2) — the same sixteen bytes the wide variant
        // takes as eight halves, which here are thirty-two dimensions rather than eight, and a
        // row of codes needs no doubling because an element is already a byte.
        v_lshrrev_b32 v184, 4, v1
        v_lshlrev_b32 v184, 3, v184
        v_and_b32 v185, 7, v1
        v_add_u32 v184, v185, v184
        v_mul_u32_u24 v179, 384, v184
        v_add_u32 v179, s22, v179
        v_lshrrev_b32 v184, 3, v1
        v_and_b32 v184, 1, v184
        v_lshlrev_b32 v184, 4, v184
        v_add_u32 v179, v184, v179
        // **Eight binades of headroom for the weights.** A weight is `exp(s - max)` and lies in
        // `(0, 1]`, while `e4m3` reaches from four hundred and forty-eight down to two to the
        // minus ninth — so weights against the top of that range would flush to zero five
        // binades earlier than they need to. Subtracting eight natural logarithms of two from
        // the row maximum multiplies every weight by two hundred and fifty-six, which still fits
        // and reaches five binades further down. The denominator is summed from the same shifted
        // weights and the accumulator's rescale is unshifted, so the quotient needs no undoing.
        v_mov_b32 v191, 0x40b17218
        v_mov_b32 v176, v183
        v_mov_b32 v177, 0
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
        // key tiles this wave must walk: every position up to the last query of its tile
        s_add_u32 s24, s14, s21
        s_lshr_b32 s25, s24, 4
        s_add_u32 s25, s25, 1
        s_mov_b32 s26, 0
        s_mov_b32 s27, 0
.Lkeytile:
        // a lane's whole share of the tile in four loads, and its eight scales in two
        global_load_dwordx4 v[40:43], v178, s[8:9] offset:0
        global_load_dwordx4 v[44:47], v178, s[8:9] offset:16
        global_load_dwordx4 v[48:51], v178, s[8:9] offset:32
        global_load_dwordx4 v[52:55], v178, s[8:9] offset:48
        global_load_dwordx4 v[192:195], v200, s[8:9] offset:0
        global_load_dwordx4 v[196:199], v200, s[8:9] offset:16
        global_load_tr_b128 v[72:75], v179, s[10:11] offset:0
        global_load_tr_b128 v[76:79], v179, s[10:11] offset:32
        global_load_tr_b128 v[80:83], v179, s[10:11] offset:64
        global_load_tr_b128 v[84:87], v179, s[10:11] offset:96
        s_wait_loadcnt 0x4
        // **The widening, in place.** Sixteen dwords of codes sit at the bottom of the operand
        // bank; a dimension tile's four registers come from two of them, a pair of codes a
        // register, taken from the top down so no dword is overwritten before it is read. Every
        // E4M3 value is a half-precision value, so nothing is rounded.
        v_cvt_pk_f32_fp8 v[201:202], v55 op_sel:[1,0]
        v_cvt_pk_rtz_f16_f32 v71, v201, v202
        v_cvt_pk_f32_fp8 v[201:202], v55 op_sel:[0,0]
        v_cvt_pk_rtz_f16_f32 v70, v201, v202
        v_cvt_pk_f32_fp8 v[201:202], v54 op_sel:[1,0]
        v_cvt_pk_rtz_f16_f32 v69, v201, v202
        v_cvt_pk_f32_fp8 v[201:202], v54 op_sel:[0,0]
        v_cvt_pk_rtz_f16_f32 v68, v201, v202
        v_cvt_pk_f32_fp8 v[201:202], v53 op_sel:[1,0]
        v_cvt_pk_rtz_f16_f32 v67, v201, v202
        v_cvt_pk_f32_fp8 v[201:202], v53 op_sel:[0,0]
        v_cvt_pk_rtz_f16_f32 v66, v201, v202
        v_cvt_pk_f32_fp8 v[201:202], v52 op_sel:[1,0]
        v_cvt_pk_rtz_f16_f32 v65, v201, v202
        v_cvt_pk_f32_fp8 v[201:202], v52 op_sel:[0,0]
        v_cvt_pk_rtz_f16_f32 v64, v201, v202
        v_cvt_pk_f32_fp8 v[201:202], v51 op_sel:[1,0]
        v_cvt_pk_rtz_f16_f32 v63, v201, v202
        v_cvt_pk_f32_fp8 v[201:202], v51 op_sel:[0,0]
        v_cvt_pk_rtz_f16_f32 v62, v201, v202
        v_cvt_pk_f32_fp8 v[201:202], v50 op_sel:[1,0]
        v_cvt_pk_rtz_f16_f32 v61, v201, v202
        v_cvt_pk_f32_fp8 v[201:202], v50 op_sel:[0,0]
        v_cvt_pk_rtz_f16_f32 v60, v201, v202
        v_cvt_pk_f32_fp8 v[201:202], v49 op_sel:[1,0]
        v_cvt_pk_rtz_f16_f32 v59, v201, v202
        v_cvt_pk_f32_fp8 v[201:202], v49 op_sel:[0,0]
        v_cvt_pk_rtz_f16_f32 v58, v201, v202
        v_cvt_pk_f32_fp8 v[201:202], v48 op_sel:[1,0]
        v_cvt_pk_rtz_f16_f32 v57, v201, v202
        v_cvt_pk_f32_fp8 v[201:202], v48 op_sel:[0,0]
        v_cvt_pk_rtz_f16_f32 v56, v201, v202
        v_cvt_pk_f32_fp8 v[201:202], v47 op_sel:[1,0]
        v_cvt_pk_rtz_f16_f32 v55, v201, v202
        v_cvt_pk_f32_fp8 v[201:202], v47 op_sel:[0,0]
        v_cvt_pk_rtz_f16_f32 v54, v201, v202
        v_cvt_pk_f32_fp8 v[201:202], v46 op_sel:[1,0]
        v_cvt_pk_rtz_f16_f32 v53, v201, v202
        v_cvt_pk_f32_fp8 v[201:202], v46 op_sel:[0,0]
        v_cvt_pk_rtz_f16_f32 v52, v201, v202
        v_cvt_pk_f32_fp8 v[201:202], v45 op_sel:[1,0]
        v_cvt_pk_rtz_f16_f32 v51, v201, v202
        v_cvt_pk_f32_fp8 v[201:202], v45 op_sel:[0,0]
        v_cvt_pk_rtz_f16_f32 v50, v201, v202
        v_cvt_pk_f32_fp8 v[201:202], v44 op_sel:[1,0]
        v_cvt_pk_rtz_f16_f32 v49, v201, v202
        v_cvt_pk_f32_fp8 v[201:202], v44 op_sel:[0,0]
        v_cvt_pk_rtz_f16_f32 v48, v201, v202
        v_cvt_pk_f32_fp8 v[201:202], v43 op_sel:[1,0]
        v_cvt_pk_rtz_f16_f32 v47, v201, v202
        v_cvt_pk_f32_fp8 v[201:202], v43 op_sel:[0,0]
        v_cvt_pk_rtz_f16_f32 v46, v201, v202
        v_cvt_pk_f32_fp8 v[201:202], v42 op_sel:[1,0]
        v_cvt_pk_rtz_f16_f32 v45, v201, v202
        v_cvt_pk_f32_fp8 v[201:202], v42 op_sel:[0,0]
        v_cvt_pk_rtz_f16_f32 v44, v201, v202
        v_cvt_pk_f32_fp8 v[201:202], v41 op_sel:[1,0]
        v_cvt_pk_rtz_f16_f32 v43, v201, v202
        v_cvt_pk_f32_fp8 v[201:202], v41 op_sel:[0,0]
        v_cvt_pk_rtz_f16_f32 v42, v201, v202
        v_cvt_pk_f32_fp8 v[201:202], v40 op_sel:[1,0]
        v_cvt_pk_rtz_f16_f32 v41, v201, v202
        v_cvt_pk_f32_fp8 v[201:202], v40 op_sel:[0,0]
        v_cvt_pk_rtz_f16_f32 v40, v201, v202
        v_mov_b32 v104, 0
        v_mov_b32 v105, 0
        v_mov_b32 v106, 0
        v_mov_b32 v107, 0
        v_mov_b32 v108, 0
        v_mov_b32 v109, 0
        v_mov_b32 v110, 0
        v_mov_b32 v111, 0
        v_wmma_f32_16x16x16_f16 v[104:111], v[40:43], v[8:11], v[104:111]
        v_wmma_f32_16x16x16_f16 v[104:111], v[44:47], v[12:15], v[104:111]
        v_wmma_f32_16x16x16_f16 v[104:111], v[48:51], v[16:19], v[104:111]
        v_wmma_f32_16x16x16_f16 v[104:111], v[52:55], v[20:23], v[104:111]
        v_wmma_f32_16x16x16_f16 v[104:111], v[56:59], v[24:27], v[104:111]
        v_wmma_f32_16x16x16_f16 v[104:111], v[60:63], v[28:31], v[104:111]
        v_wmma_f32_16x16x16_f16 v[104:111], v[64:67], v[32:35], v[104:111]
        v_wmma_f32_16x16x16_f16 v[104:111], v[68:71], v[36:39], v[104:111]
        v_mul_f32 v104, 0x3db504f3, v104
        v_mul_f32 v105, 0x3db504f3, v105
        v_mul_f32 v106, 0x3db504f3, v106
        v_mul_f32 v107, 0x3db504f3, v107
        v_mul_f32 v108, 0x3db504f3, v108
        v_mul_f32 v109, 0x3db504f3, v109
        v_mul_f32 v110, 0x3db504f3, v110
        v_mul_f32 v111, 0x3db504f3, v111
        // each score times its key's scale, a power of two: the product is exact
        v_mul_f32 v104, v104, v192
        v_mul_f32 v105, v105, v193
        v_mul_f32 v106, v106, v194
        v_mul_f32 v107, v107, v195
        v_mul_f32 v108, v108, v196
        v_mul_f32 v109, v109, v197
        v_mul_f32 v110, v110, v198
        v_mul_f32 v111, v111, v199
        // causal bound without a branch: a key past this lane's query is pushed out of range
        v_add_u32 v184, s26, v181
        v_add_u32 v185, 0, v184
        v_cmp_le_u32_e32 vcc_lo, v185, v182
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v104, v183, v104, vcc_lo
        v_add_u32 v185, 1, v184
        v_cmp_le_u32_e32 vcc_lo, v185, v182
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v105, v183, v105, vcc_lo
        v_add_u32 v185, 2, v184
        v_cmp_le_u32_e32 vcc_lo, v185, v182
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v106, v183, v106, vcc_lo
        v_add_u32 v185, 3, v184
        v_cmp_le_u32_e32 vcc_lo, v185, v182
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v107, v183, v107, vcc_lo
        v_add_u32 v185, 4, v184
        v_cmp_le_u32_e32 vcc_lo, v185, v182
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v108, v183, v108, vcc_lo
        v_add_u32 v185, 5, v184
        v_cmp_le_u32_e32 vcc_lo, v185, v182
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v109, v183, v109, vcc_lo
        v_add_u32 v185, 6, v184
        v_cmp_le_u32_e32 vcc_lo, v185, v182
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v110, v183, v110, vcc_lo
        v_add_u32 v185, 7, v184
        v_cmp_le_u32_e32 vcc_lo, v185, v182
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v111, v183, v111, vcc_lo
        // row maximum: eight registers of this lane, then the other half of the wave
        v_max3_f32 v184, v104, v105, v106
        v_max3_f32 v184, v184, v107, v108
        v_max3_f32 v184, v184, v109, v110
        v_max_f32 v184, v184, v111
        v_permlanex16_b32 v185, v184, s28, s29
        v_max_f32 v184, v184, v185
        v_max_f32 v186, v176, v184
        v_sub_f32 v187, v176, v186
        v_mul_f32 v187, 0x3fb8aa3b, v187
        v_exp_f32 v187, v187
        v_mov_b32 v176, v186
        // every exponential in one run: it pairs with vector arithmetic but not with a
        // matrix instruction
        v_sub_f32 v190, v186, v191
        v_sub_f32 v104, v104, v190
        v_sub_f32 v105, v105, v190
        v_sub_f32 v106, v106, v190
        v_sub_f32 v107, v107, v190
        v_sub_f32 v108, v108, v190
        v_sub_f32 v109, v109, v190
        v_sub_f32 v110, v110, v190
        v_sub_f32 v111, v111, v190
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
        v_add_f32 v188, v104, v105
        v_add_f32 v188, v188, v106
        v_add_f32 v188, v188, v107
        v_add_f32 v188, v188, v108
        v_add_f32 v188, v188, v109
        v_add_f32 v188, v188, v110
        v_add_f32 v188, v188, v111
        v_permlanex16_b32 v189, v188, s28, s29
        v_add_f32 v188, v188, v189
        v_mul_f32 v177, v177, v187
        v_add_f32 v177, v177, v188
        // the weights become the second product's operand where they already sit
        // **Eight bits on both sides, because the instruction takes no other pairing.** A weight
        // is `exp(s - max)` and lies in `(0, 1]`, where `e4m3` gives it three bits of mantissa;
        // the denominator is summed from the single-precision weights above, so it stays exact
        // while the numerator is the one that narrows.
        v_cvt_pk_fp8_f32 v104, v104, v105
        v_cvt_pk_fp8_f32 v104, v106, v107 op_sel:[0,0,1]
        v_cvt_pk_fp8_f32 v105, v108, v109
        v_cvt_pk_fp8_f32 v105, v110, v111 op_sel:[0,0,1]
        v_mul_f32 v112, v112, v187
        v_mul_f32 v113, v113, v187
        v_mul_f32 v114, v114, v187
        v_mul_f32 v115, v115, v187
        v_mul_f32 v116, v116, v187
        v_mul_f32 v117, v117, v187
        v_mul_f32 v118, v118, v187
        v_mul_f32 v119, v119, v187
        v_mul_f32 v120, v120, v187
        v_mul_f32 v121, v121, v187
        v_mul_f32 v122, v122, v187
        v_mul_f32 v123, v123, v187
        v_mul_f32 v124, v124, v187
        v_mul_f32 v125, v125, v187
        v_mul_f32 v126, v126, v187
        v_mul_f32 v127, v127, v187
        v_mul_f32 v128, v128, v187
        v_mul_f32 v129, v129, v187
        v_mul_f32 v130, v130, v187
        v_mul_f32 v131, v131, v187
        v_mul_f32 v132, v132, v187
        v_mul_f32 v133, v133, v187
        v_mul_f32 v134, v134, v187
        v_mul_f32 v135, v135, v187
        v_mul_f32 v136, v136, v187
        v_mul_f32 v137, v137, v187
        v_mul_f32 v138, v138, v187
        v_mul_f32 v139, v139, v187
        v_mul_f32 v140, v140, v187
        v_mul_f32 v141, v141, v187
        v_mul_f32 v142, v142, v187
        v_mul_f32 v143, v143, v187
        v_mul_f32 v144, v144, v187
        v_mul_f32 v145, v145, v187
        v_mul_f32 v146, v146, v187
        v_mul_f32 v147, v147, v187
        v_mul_f32 v148, v148, v187
        v_mul_f32 v149, v149, v187
        v_mul_f32 v150, v150, v187
        v_mul_f32 v151, v151, v187
        v_mul_f32 v152, v152, v187
        v_mul_f32 v153, v153, v187
        v_mul_f32 v154, v154, v187
        v_mul_f32 v155, v155, v187
        v_mul_f32 v156, v156, v187
        v_mul_f32 v157, v157, v187
        v_mul_f32 v158, v158, v187
        v_mul_f32 v159, v159, v187
        v_mul_f32 v160, v160, v187
        v_mul_f32 v161, v161, v187
        v_mul_f32 v162, v162, v187
        v_mul_f32 v163, v163, v187
        v_mul_f32 v164, v164, v187
        v_mul_f32 v165, v165, v187
        v_mul_f32 v166, v166, v187
        v_mul_f32 v167, v167, v187
        v_mul_f32 v168, v168, v187
        v_mul_f32 v169, v169, v187
        v_mul_f32 v170, v170, v187
        v_mul_f32 v171, v171, v187
        v_mul_f32 v172, v172, v187
        v_mul_f32 v173, v173, v187
        v_mul_f32 v174, v174, v187
        v_mul_f32 v175, v175, v187
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        // **One unit is two dimensions of one position**, read off the hardware in
        // `evidence/TF-P02-067/uklad-operandow-fp8.md`, so the even bytes of a load are one
        // operand and the odd bytes another — one `v_perm_b32` an output register, and the
        // dimension axis comes out interleaved for the store to undo.
        v_perm_b32 v88, v73, v72, 0x06040200
        v_perm_b32 v89, v75, v74, 0x06040200
        v_perm_b32 v90, v73, v72, 0x07050301
        v_perm_b32 v91, v75, v74, 0x07050301
        v_perm_b32 v92, v77, v76, 0x06040200
        v_perm_b32 v93, v79, v78, 0x06040200
        v_perm_b32 v94, v77, v76, 0x07050301
        v_perm_b32 v95, v79, v78, 0x07050301
        v_perm_b32 v96, v81, v80, 0x06040200
        v_perm_b32 v97, v83, v82, 0x06040200
        v_perm_b32 v98, v81, v80, 0x07050301
        v_perm_b32 v99, v83, v82, 0x07050301
        v_perm_b32 v100, v85, v84, 0x06040200
        v_perm_b32 v101, v87, v86, 0x06040200
        v_perm_b32 v102, v85, v84, 0x07050301
        v_perm_b32 v103, v87, v86, 0x07050301
        v_wmma_f32_16x16x16_fp8_fp8 v[112:119], v[88:89], v[104:105], v[112:119]
        v_wmma_f32_16x16x16_fp8_fp8 v[120:127], v[90:91], v[104:105], v[120:127]
        v_wmma_f32_16x16x16_fp8_fp8 v[128:135], v[92:93], v[104:105], v[128:135]
        v_wmma_f32_16x16x16_fp8_fp8 v[136:143], v[94:95], v[104:105], v[136:143]
        v_wmma_f32_16x16x16_fp8_fp8 v[144:151], v[96:97], v[104:105], v[144:151]
        v_wmma_f32_16x16x16_fp8_fp8 v[152:159], v[98:99], v[104:105], v[152:159]
        v_wmma_f32_16x16x16_fp8_fp8 v[160:167], v[100:101], v[104:105], v[160:167]
        v_wmma_f32_16x16x16_fp8_fp8 v[168:175], v[102:103], v[104:105], v[168:175]
        s_add_u32 s26, s26, 16
        // **The next tile is wherever the block table put it, and the address moves by the
        // difference.** A fixed stride stood here, which is the same number for as long as the
        // table is the identity and a different one the moment two regions share a block. Doing
        // it as a delta keeps the lane's own part of the address in the register it is already in,
        // so the indirection costs eight scalar instructions a tile and not a vector register —
        // this kernel has none free, and one more would cost it a granule of occupancy.
        s_wait_alu 0xfffe
        s_lshr_b32 s34, s26, LOGKVBLOCK
        s_wait_alu 0xfffe
        s_lshl_b32 s34, s34, 2
        s_load_dword s35, s[30:31], s34
        s_and_b32 s36, s26, KVBLOCK-1
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        s_lshl_b32 s35, s35, LOGKVBLOCK
        s_wait_alu 0xfffe
        s_add_u32 s35, s35, s36
        // one difference in rows, spent in two units
        s_wait_alu 0xfffe
        s_sub_u32 s36, s35, s33
        s_mov_b32 s33, s35
        s_wait_alu 0xfffe
        s_mul_i32 s34, s36, 384
        s_wait_alu 0xfffe
        v_add_u32 v179, s34, v179
        s_mul_i32 s36, s36, ROWBYTES
        s_wait_alu 0xfffe
        v_add_u32 v178, s36, v178
        v_add_u32 v200, s36, v200
        s_add_u32 s27, s27, 1
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s27, s25
        s_cbranch_scc1 .Lkeytile
        // the output transposed back by the address rather than by a shuffle
        v_rcp_f32 v184, v177
        v_mul_f32 v112, v112, v184
        v_mul_f32 v113, v113, v184
        v_mul_f32 v114, v114, v184
        v_mul_f32 v115, v115, v184
        v_mul_f32 v116, v116, v184
        v_mul_f32 v117, v117, v184
        v_mul_f32 v118, v118, v184
        v_mul_f32 v119, v119, v184
        v_mul_f32 v120, v120, v184
        v_mul_f32 v121, v121, v184
        v_mul_f32 v122, v122, v184
        v_mul_f32 v123, v123, v184
        v_mul_f32 v124, v124, v184
        v_mul_f32 v125, v125, v184
        v_mul_f32 v126, v126, v184
        v_mul_f32 v127, v127, v184
        v_mul_f32 v128, v128, v184
        v_mul_f32 v129, v129, v184
        v_mul_f32 v130, v130, v184
        v_mul_f32 v131, v131, v184
        v_mul_f32 v132, v132, v184
        v_mul_f32 v133, v133, v184
        v_mul_f32 v134, v134, v184
        v_mul_f32 v135, v135, v184
        v_mul_f32 v136, v136, v184
        v_mul_f32 v137, v137, v184
        v_mul_f32 v138, v138, v184
        v_mul_f32 v139, v139, v184
        v_mul_f32 v140, v140, v184
        v_mul_f32 v141, v141, v184
        v_mul_f32 v142, v142, v184
        v_mul_f32 v143, v143, v184
        v_mul_f32 v144, v144, v184
        v_mul_f32 v145, v145, v184
        v_mul_f32 v146, v146, v184
        v_mul_f32 v147, v147, v184
        v_mul_f32 v148, v148, v184
        v_mul_f32 v149, v149, v184
        v_mul_f32 v150, v150, v184
        v_mul_f32 v151, v151, v184
        v_mul_f32 v152, v152, v184
        v_mul_f32 v153, v153, v184
        v_mul_f32 v154, v154, v184
        v_mul_f32 v155, v155, v184
        v_mul_f32 v156, v156, v184
        v_mul_f32 v157, v157, v184
        v_mul_f32 v158, v158, v184
        v_mul_f32 v159, v159, v184
        v_mul_f32 v160, v160, v184
        v_mul_f32 v161, v161, v184
        v_mul_f32 v162, v162, v184
        v_mul_f32 v163, v163, v184
        v_mul_f32 v164, v164, v184
        v_mul_f32 v165, v165, v184
        v_mul_f32 v166, v166, v184
        v_mul_f32 v167, v167, v184
        v_mul_f32 v168, v168, v184
        v_mul_f32 v169, v169, v184
        v_mul_f32 v170, v170, v184
        v_mul_f32 v171, v171, v184
        v_mul_f32 v172, v172, v184
        v_mul_f32 v173, v173, v184
        v_mul_f32 v174, v174, v184
        v_mul_f32 v175, v175, v184
        v_add_u32 v184, s21, v2
        v_mul_u32_u24 v180, 1536, v184
        v_add_u32 v180, s23, v180
        v_lshlrev_b32 v184, 4, v3
        v_add_u32 v180, v184, v180
        v_lshlrev_b32 v180, 2, v180
        // **The interleaving of the dimension axis is undone here and costs nothing.** A tile's
        // accumulator holds every second dimension, so a register is stored by itself rather
        // than four at a time — forty-eight instructions more, once for the whole wave, against
        // a loop that runs once every sixteen positions of the history.
        global_store_dword v180, v112, s[4:5] offset:0
        global_store_dword v180, v113, s[4:5] offset:8
        global_store_dword v180, v114, s[4:5] offset:16
        global_store_dword v180, v115, s[4:5] offset:24
        global_store_dword v180, v116, s[4:5] offset:32
        global_store_dword v180, v117, s[4:5] offset:40
        global_store_dword v180, v118, s[4:5] offset:48
        global_store_dword v180, v119, s[4:5] offset:56
        global_store_dword v180, v120, s[4:5] offset:4
        global_store_dword v180, v121, s[4:5] offset:12
        global_store_dword v180, v122, s[4:5] offset:20
        global_store_dword v180, v123, s[4:5] offset:28
        global_store_dword v180, v124, s[4:5] offset:36
        global_store_dword v180, v125, s[4:5] offset:44
        global_store_dword v180, v126, s[4:5] offset:52
        global_store_dword v180, v127, s[4:5] offset:60
        global_store_dword v180, v128, s[4:5] offset:128
        global_store_dword v180, v129, s[4:5] offset:136
        global_store_dword v180, v130, s[4:5] offset:144
        global_store_dword v180, v131, s[4:5] offset:152
        global_store_dword v180, v132, s[4:5] offset:160
        global_store_dword v180, v133, s[4:5] offset:168
        global_store_dword v180, v134, s[4:5] offset:176
        global_store_dword v180, v135, s[4:5] offset:184
        global_store_dword v180, v136, s[4:5] offset:132
        global_store_dword v180, v137, s[4:5] offset:140
        global_store_dword v180, v138, s[4:5] offset:148
        global_store_dword v180, v139, s[4:5] offset:156
        global_store_dword v180, v140, s[4:5] offset:164
        global_store_dword v180, v141, s[4:5] offset:172
        global_store_dword v180, v142, s[4:5] offset:180
        global_store_dword v180, v143, s[4:5] offset:188
        global_store_dword v180, v144, s[4:5] offset:256
        global_store_dword v180, v145, s[4:5] offset:264
        global_store_dword v180, v146, s[4:5] offset:272
        global_store_dword v180, v147, s[4:5] offset:280
        global_store_dword v180, v148, s[4:5] offset:288
        global_store_dword v180, v149, s[4:5] offset:296
        global_store_dword v180, v150, s[4:5] offset:304
        global_store_dword v180, v151, s[4:5] offset:312
        global_store_dword v180, v152, s[4:5] offset:260
        global_store_dword v180, v153, s[4:5] offset:268
        global_store_dword v180, v154, s[4:5] offset:276
        global_store_dword v180, v155, s[4:5] offset:284
        global_store_dword v180, v156, s[4:5] offset:292
        global_store_dword v180, v157, s[4:5] offset:300
        global_store_dword v180, v158, s[4:5] offset:308
        global_store_dword v180, v159, s[4:5] offset:316
        global_store_dword v180, v160, s[4:5] offset:384
        global_store_dword v180, v161, s[4:5] offset:392
        global_store_dword v180, v162, s[4:5] offset:400
        global_store_dword v180, v163, s[4:5] offset:408
        global_store_dword v180, v164, s[4:5] offset:416
        global_store_dword v180, v165, s[4:5] offset:424
        global_store_dword v180, v166, s[4:5] offset:432
        global_store_dword v180, v167, s[4:5] offset:440
        global_store_dword v180, v168, s[4:5] offset:388
        global_store_dword v180, v169, s[4:5] offset:396
        global_store_dword v180, v170, s[4:5] offset:404
        global_store_dword v180, v171, s[4:5] offset:412
        global_store_dword v180, v172, s[4:5] offset:420
        global_store_dword v180, v173, s[4:5] offset:428
        global_store_dword v180, v174, s[4:5] offset:436
        global_store_dword v180, v175, s[4:5] offset:444
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_endpgm
