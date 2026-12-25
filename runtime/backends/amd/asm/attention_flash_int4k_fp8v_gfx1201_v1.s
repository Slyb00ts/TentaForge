// =============================================================================
// File: attention_flash_int4k_fp8v_gfx1201_v1.s
// Description: Project-owned gfx1201 causal grouped-query attention over a four-bit integer key cache and an eight-bit float value cache. The value tile enters v_wmma_f32_16x16x16_fp8_fp8 in the format it is stored in, which takes both operands at eight bits, so the softmax weights are narrowed to e4m3 as well; a transposing load moves two dimensions of a position together and one v_perm_b32 an output register separates them, leaving the dimension axis permuted and the output store to undo it.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj attention_flash_int4k_fp8v_gfx1201_v1.s
// =============================================================================

        .text
        // **The widening, and why it is a widening rather than a four-bit matrix product.**
        // `v_wmma_i32_16x16x32_iu4` exists on this board and its depth is exactly a block of
        // scale, which is cheaper — but it takes both operands at four bits, so the query would
        // have to be quantized here and nowhere else, and prefill and decode would then run two
        // different arithmetics over one cache. `evidence/TF-P02-067/what-to-compute-prefill-keys-with.md`
        // prices both; this is the one where only the key's encoding changes.
        //
        // A code becomes a half for nothing, because `0x6400 | n` **is** `1024 + n` in half
        // precision: the exponent of a thousand and twenty-four gives the last ten bits a step of
        // one. So a dword of eight nibbles becomes four dwords of two halves by four masks, and
        // `(n ^ 8) - 8` is the signed code, which is one packed subtract of a thousand and
        // thirty-two. Then the block's scale, and the operand is what it always was.
        .set ROWBYTES, 576
        .set SCALEPLANE, 512
        .if ROWBYTES != 576
        .error "the packed row and the elements it holds disagree"
        .endif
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
        s_and_b32 s20, s19, 31
        s_lshr_b32 s21, s19, 5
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
        s_lshl_b32 s34, s33, 10
        s_add_u32 s22, s34, s22
        s_mul_i32 s34, s33, ROWBYTES
        s_lshl_b32 s37, s39, 6
        s_add_u32 s37, s34, s37
        s_lshl_b32 s38, s39, 3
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
        v_mul_u32_u24 v180, 4096, v184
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
        v_pack_b32_f16 v8, v184, v188
        v_pack_b32_f16 v9, v185, v189
        v_pack_b32_f16 v10, v186, v190
        v_pack_b32_f16 v11, v187, v191
        v_cvt_f16_f32 v192, v192
        v_cvt_f16_f32 v193, v193
        v_cvt_f16_f32 v194, v194
        v_cvt_f16_f32 v195, v195
        v_cvt_f16_f32 v196, v196
        v_cvt_f16_f32 v197, v197
        v_cvt_f16_f32 v198, v198
        v_cvt_f16_f32 v199, v199
        v_pack_b32_f16 v12, v192, v196
        v_pack_b32_f16 v13, v193, v197
        v_pack_b32_f16 v14, v194, v198
        v_pack_b32_f16 v15, v195, v199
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
        v_pack_b32_f16 v16, v184, v188
        v_pack_b32_f16 v17, v185, v189
        v_pack_b32_f16 v18, v186, v190
        v_pack_b32_f16 v19, v187, v191
        v_cvt_f16_f32 v192, v192
        v_cvt_f16_f32 v193, v193
        v_cvt_f16_f32 v194, v194
        v_cvt_f16_f32 v195, v195
        v_cvt_f16_f32 v196, v196
        v_cvt_f16_f32 v197, v197
        v_cvt_f16_f32 v198, v198
        v_cvt_f16_f32 v199, v199
        v_pack_b32_f16 v20, v192, v196
        v_pack_b32_f16 v21, v193, v197
        v_pack_b32_f16 v22, v194, v198
        v_pack_b32_f16 v23, v195, v199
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
        v_pack_b32_f16 v24, v184, v188
        v_pack_b32_f16 v25, v185, v189
        v_pack_b32_f16 v26, v186, v190
        v_pack_b32_f16 v27, v187, v191
        v_cvt_f16_f32 v192, v192
        v_cvt_f16_f32 v193, v193
        v_cvt_f16_f32 v194, v194
        v_cvt_f16_f32 v195, v195
        v_cvt_f16_f32 v196, v196
        v_cvt_f16_f32 v197, v197
        v_cvt_f16_f32 v198, v198
        v_cvt_f16_f32 v199, v199
        v_pack_b32_f16 v28, v192, v196
        v_pack_b32_f16 v29, v193, v197
        v_pack_b32_f16 v30, v194, v198
        v_pack_b32_f16 v31, v195, v199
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
        v_pack_b32_f16 v32, v184, v188
        v_pack_b32_f16 v33, v185, v189
        v_pack_b32_f16 v34, v186, v190
        v_pack_b32_f16 v35, v187, v191
        v_cvt_f16_f32 v192, v192
        v_cvt_f16_f32 v193, v193
        v_cvt_f16_f32 v194, v194
        v_cvt_f16_f32 v195, v195
        v_cvt_f16_f32 v196, v196
        v_cvt_f16_f32 v197, v197
        v_cvt_f16_f32 v198, v198
        v_cvt_f16_f32 v199, v199
        v_pack_b32_f16 v36, v192, v196
        v_pack_b32_f16 v37, v193, v197
        v_pack_b32_f16 v38, v194, v198
        v_pack_b32_f16 v39, v195, v199
        // key operand address: key is the lane modulo sixteen, eight dimensions of one position
        v_mul_u32_u24 v178, ROWBYTES, v2
        v_add_u32 v178, s37, v178
        v_lshlrev_b32 v184, 5, v3
        v_add_u32 v178, v184, v178
        // and the two block scales this lane's sixty-four elements stand under, which
        // are adjacent halves of one dword because a row's scales are one plane
        v_mul_u32_u24 v198, ROWBYTES, v2
        v_add_u32 v198, s38, v198
        v_lshlrev_b32 v184, 2, v3
        v_add_u32 v198, v184, v198
        v_mov_b32 v201, 0x64006400
        v_mov_b32 v202, 0xe408e408
        // transposed value operand: donor lane D covers position 8*(D/16) + D mod 8
        // and the sixteen bytes from 16*((D/8) mod 2) — the same sixteen bytes the wide variant
        // takes as eight halves, which here are thirty-two dimensions rather than eight, and a
        // row of codes needs no doubling because an element is already a byte.
        v_lshrrev_b32 v184, 4, v1
        v_lshlrev_b32 v184, 3, v184
        v_and_b32 v185, 7, v1
        v_add_u32 v184, v185, v184
        v_mul_u32_u24 v179, 1024, v184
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
        // a lane's whole share of the tile, in two loads and a quarter of the bytes
        global_load_dwordx4 v[40:43], v178, s[8:9]
        global_load_dwordx4 v[44:47], v178, s[8:9] offset:16
        global_load_dword v203, v198, s[8:9]
        global_load_tr_b128 v[72:75], v179, s[10:11] offset:0
        global_load_tr_b128 v[76:79], v179, s[10:11] offset:32
        global_load_tr_b128 v[80:83], v179, s[10:11] offset:64
        global_load_tr_b128 v[84:87], v179, s[10:11] offset:96
        s_wait_loadcnt 0x4
        // **The widening, in place.** The eight dwords of nibbles sit at the bottom of the
        // operand bank and are consumed from the top down, so the four halves a dword becomes
        // never overwrite a dword that has not been read yet — and the last one reads its own
        // register before the last write lands on it.
        v_perm_b32 v199, v203, v203, 0x01000100
        v_perm_b32 v200, v203, v203, 0x03020302
        v_xor_b32 v47, 0x88888888, v47
        v_lshrrev_b32 v71, 12, v47
        v_and_or_b32 v71, v71, 0x000f000f, v201
        v_lshrrev_b32 v70, 8, v47
        v_and_or_b32 v70, v70, 0x000f000f, v201
        v_lshrrev_b32 v69, 4, v47
        v_and_or_b32 v69, v69, 0x000f000f, v201
        v_and_or_b32 v68, v47, 0x000f000f, v201
        v_pk_add_f16 v68, v68, v202
        v_pk_mul_f16 v68, v68, v200
        v_pk_add_f16 v69, v69, v202
        v_pk_mul_f16 v69, v69, v200
        v_pk_add_f16 v70, v70, v202
        v_pk_mul_f16 v70, v70, v200
        v_pk_add_f16 v71, v71, v202
        v_pk_mul_f16 v71, v71, v200
        v_xor_b32 v46, 0x88888888, v46
        v_lshrrev_b32 v67, 12, v46
        v_and_or_b32 v67, v67, 0x000f000f, v201
        v_lshrrev_b32 v66, 8, v46
        v_and_or_b32 v66, v66, 0x000f000f, v201
        v_lshrrev_b32 v65, 4, v46
        v_and_or_b32 v65, v65, 0x000f000f, v201
        v_and_or_b32 v64, v46, 0x000f000f, v201
        v_pk_add_f16 v64, v64, v202
        v_pk_mul_f16 v64, v64, v200
        v_pk_add_f16 v65, v65, v202
        v_pk_mul_f16 v65, v65, v200
        v_pk_add_f16 v66, v66, v202
        v_pk_mul_f16 v66, v66, v200
        v_pk_add_f16 v67, v67, v202
        v_pk_mul_f16 v67, v67, v200
        v_xor_b32 v45, 0x88888888, v45
        v_lshrrev_b32 v63, 12, v45
        v_and_or_b32 v63, v63, 0x000f000f, v201
        v_lshrrev_b32 v62, 8, v45
        v_and_or_b32 v62, v62, 0x000f000f, v201
        v_lshrrev_b32 v61, 4, v45
        v_and_or_b32 v61, v61, 0x000f000f, v201
        v_and_or_b32 v60, v45, 0x000f000f, v201
        v_pk_add_f16 v60, v60, v202
        v_pk_mul_f16 v60, v60, v200
        v_pk_add_f16 v61, v61, v202
        v_pk_mul_f16 v61, v61, v200
        v_pk_add_f16 v62, v62, v202
        v_pk_mul_f16 v62, v62, v200
        v_pk_add_f16 v63, v63, v202
        v_pk_mul_f16 v63, v63, v200
        v_xor_b32 v44, 0x88888888, v44
        v_lshrrev_b32 v59, 12, v44
        v_and_or_b32 v59, v59, 0x000f000f, v201
        v_lshrrev_b32 v58, 8, v44
        v_and_or_b32 v58, v58, 0x000f000f, v201
        v_lshrrev_b32 v57, 4, v44
        v_and_or_b32 v57, v57, 0x000f000f, v201
        v_and_or_b32 v56, v44, 0x000f000f, v201
        v_pk_add_f16 v56, v56, v202
        v_pk_mul_f16 v56, v56, v200
        v_pk_add_f16 v57, v57, v202
        v_pk_mul_f16 v57, v57, v200
        v_pk_add_f16 v58, v58, v202
        v_pk_mul_f16 v58, v58, v200
        v_pk_add_f16 v59, v59, v202
        v_pk_mul_f16 v59, v59, v200
        v_xor_b32 v43, 0x88888888, v43
        v_lshrrev_b32 v55, 12, v43
        v_and_or_b32 v55, v55, 0x000f000f, v201
        v_lshrrev_b32 v54, 8, v43
        v_and_or_b32 v54, v54, 0x000f000f, v201
        v_lshrrev_b32 v53, 4, v43
        v_and_or_b32 v53, v53, 0x000f000f, v201
        v_and_or_b32 v52, v43, 0x000f000f, v201
        v_pk_add_f16 v52, v52, v202
        v_pk_mul_f16 v52, v52, v199
        v_pk_add_f16 v53, v53, v202
        v_pk_mul_f16 v53, v53, v199
        v_pk_add_f16 v54, v54, v202
        v_pk_mul_f16 v54, v54, v199
        v_pk_add_f16 v55, v55, v202
        v_pk_mul_f16 v55, v55, v199
        v_xor_b32 v42, 0x88888888, v42
        v_lshrrev_b32 v51, 12, v42
        v_and_or_b32 v51, v51, 0x000f000f, v201
        v_lshrrev_b32 v50, 8, v42
        v_and_or_b32 v50, v50, 0x000f000f, v201
        v_lshrrev_b32 v49, 4, v42
        v_and_or_b32 v49, v49, 0x000f000f, v201
        v_and_or_b32 v48, v42, 0x000f000f, v201
        v_pk_add_f16 v48, v48, v202
        v_pk_mul_f16 v48, v48, v199
        v_pk_add_f16 v49, v49, v202
        v_pk_mul_f16 v49, v49, v199
        v_pk_add_f16 v50, v50, v202
        v_pk_mul_f16 v50, v50, v199
        v_pk_add_f16 v51, v51, v202
        v_pk_mul_f16 v51, v51, v199
        v_xor_b32 v41, 0x88888888, v41
        v_lshrrev_b32 v47, 12, v41
        v_and_or_b32 v47, v47, 0x000f000f, v201
        v_lshrrev_b32 v46, 8, v41
        v_and_or_b32 v46, v46, 0x000f000f, v201
        v_lshrrev_b32 v45, 4, v41
        v_and_or_b32 v45, v45, 0x000f000f, v201
        v_and_or_b32 v44, v41, 0x000f000f, v201
        v_pk_add_f16 v44, v44, v202
        v_pk_mul_f16 v44, v44, v199
        v_pk_add_f16 v45, v45, v202
        v_pk_mul_f16 v45, v45, v199
        v_pk_add_f16 v46, v46, v202
        v_pk_mul_f16 v46, v46, v199
        v_pk_add_f16 v47, v47, v202
        v_pk_mul_f16 v47, v47, v199
        v_xor_b32 v40, 0x88888888, v40
        v_lshrrev_b32 v43, 12, v40
        v_and_or_b32 v43, v43, 0x000f000f, v201
        v_lshrrev_b32 v42, 8, v40
        v_and_or_b32 v42, v42, 0x000f000f, v201
        v_lshrrev_b32 v41, 4, v40
        v_and_or_b32 v41, v41, 0x000f000f, v201
        v_and_or_b32 v40, v40, 0x000f000f, v201
        v_pk_add_f16 v40, v40, v202
        v_pk_mul_f16 v40, v40, v199
        v_pk_add_f16 v41, v41, v202
        v_pk_mul_f16 v41, v41, v199
        v_pk_add_f16 v42, v42, v202
        v_pk_mul_f16 v42, v42, v199
        v_pk_add_f16 v43, v43, v202
        v_pk_mul_f16 v43, v43, v199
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
        s_lshl_b32 s34, s36, 10
        s_wait_alu 0xfffe
        v_add_u32 v179, s34, v179
        s_mul_i32 s36, s36, ROWBYTES
        s_wait_alu 0xfffe
        v_add_u32 v178, s36, v178
        v_add_u32 v198, s36, v198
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
        v_mul_u32_u24 v180, 4096, v184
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
