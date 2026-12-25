// =============================================================================
// File: q8_gemm_f16_gfx1201_v1.s
// Description: gfx1201 Q8_0 matrix product on half-precision WMMA. The resident layout is ours: a stored Q8_0 block is thirty-four bytes and has no alignment a vector load can use, so a step is rewritten as eight scales followed by the two hundred and fifty-six bytes they scale, which keeps a row a single stream. A biased byte placed in the mantissa of a half reads back as 1152 + q exactly, so the whole dequantization is one mask, one subtraction and one scale.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj q8_gemm_f16_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx2 s[12:13], s[0:1], 0x20
        s_load_dword s25, s[0:1], 0x78
        s_load_dwordx2 s[38:39], s[0:1], 0x80
        // s[34:35] the mirror (zero none), s33 its tokens and the BF16 exchange's bit
        s_load_dwordx2 s[34:35], s[0:1], 0x70
        s_load_dword s33, s[0:1], 0x6c
        // VoxCPM2's epilogue (vox::PRODUCT_EPILOGUE_ARGUMENT, zero none)
        s_load_dwordx4 s[44:47], s[0:1], 0x88
        s_load_dwordx8 s[48:55], s[0:1], 0x98
        s_load_dwordx2 s[56:57], s[0:1], 0xb8
        s_wait_kmcnt 0x0
        s_and_b32 s58, s44, 0xff
        v_and_b32 v1, 31, v0
        v_lshrrev_b32 v2, 5, v0
        v_and_b32 v3, 15, v1
        v_lshrrev_b32 v4, 4, v1
        // the contraction's slices: the low bits of the identifier name the slice
        s_lshl_b32 s40, 1, s38
        s_add_i32 s40, s40, -1
        s_and_b32 s41, ttmp9, s40
        s_lshr_b32 s14, ttmp9, s38
        s_and_b32 s15, s14, s13
        s_lshr_b32 s16, s14, s12
        s_mul_i32 s17, s16, 64
        s_lshl_b32 s19, s15, 7
        // A row is one stream: eight scales then the bytes they scale, per step.
        // How many rows of a group hold their steps together is the caller's layout, not
        // this program's: a shift of zero is row-major and anything else is a group stride
        // with an offset inside it. Both callers of this program store differently.
        s_mul_i32 s23, s10, 272
        s_lshl_b32 s23, s23, s25
        s_lshl_b32 s26, 272, s25
        s_lshl_b32 s27, 1, s25
        s_add_i32 s27, s27, -1
        s_mul_i32 s20, s10, 8192
        s_mov_b32 s22, 0x00ff00ff
        v_and_b32 v202, 3, v2
        v_mul_u32_u24 v200, 16, v202
        v_add_u32 v200, s17, v200
        v_lshrrev_b32 v201, 2, v2
        v_mul_u32_u24 v201, 128, v201
        v_add_u32 v201, s19, v201
        v_mov_b32 v180, 0x64006400
        v_mov_b32 v181, 0xe480e480
        v_lshlrev_b32 v203, 3, v4
        v_add_u32 v202, 0, v3
        v_add_u32 v202, v200, v202
        s_cmp_eq_u32 s58, 0
        s_cbranch_scc1 .Lrow_read0
        s_cmp_eq_u32 s58, 1
        s_cbranch_scc0 .Lrow_rotated0
        // the gate's row j and the up's j + width: j = 8 (row / 16) + 4 (row / 8 mod 2) + row mod 4
        v_lshrrev_b32 v206, 4, v202
        v_lshlrev_b32 v206, 3, v206
        v_bfe_u32 v207, v202, 3, 1
        v_lshl_add_u32 v206, v207, 2, v206
        v_and_b32 v207, 3, v202
        v_add_nc_u32 v206, v206, v207
        v_bfe_u32 v207, v202, 2, 1
        v_mul_u32_u24 v207, s48, v207
        v_add_nc_u32 v202, v206, v207
        s_branch .Lrow_read0
.Lrow_rotated0:
        // a head's value i and i + 64, the same pattern inside each head of the rotated rows
        v_and_b32 v206, 0xffffff80, v202
        v_bfe_u32 v207, v202, 4, 3
        v_lshl_add_u32 v206, v207, 3, v206
        v_bfe_u32 v207, v202, 3, 1
        v_lshl_add_u32 v206, v207, 2, v206
        v_and_b32 v207, 3, v202
        v_add_nc_u32 v206, v206, v207
        v_bfe_u32 v207, v202, 2, 1
        v_lshl_add_u32 v206, v207, 6, v206
        v_cmp_gt_u32 vcc_lo, 2304, v202
        v_cndmask_b32 v202, v202, v206, vcc_lo
.Lrow_read0:
        v_lshrrev_b32 v206, s25, v202
        v_mul_lo_u32 v182, s23, v206
        v_and_b32 v206, s27, v202
        v_mul_u32_u24 v206, 272, v206
        v_add_u32 v182, v206, v182
        v_add_u32 v183, v203, v182
        v_add_u32 v183, 16, v183
        // The activation tile is stored lane-major: the sixteen bytes one lane reads for one
        // matrix step sit at sixteen times the lane inside a five-hundred-and-twelve-byte
        // tile, so one instruction fetches that whole tile rather than sixteen rows.
        v_lshlrev_b32 v204, 4, v1
        v_lshrrev_b32 v205, 4, v201
        v_add_u32 v202, 0, v205
        v_mul_lo_u32 v184, s20, v202
        v_add_u32 v184, v204, v184
        v_add_u32 v192, 0x1000, v184
        v_add_u32 v202, 1, v205
        v_mul_lo_u32 v185, s20, v202
        v_add_u32 v185, v204, v185
        v_add_u32 v193, 0x1000, v185
        v_add_u32 v202, 2, v205
        v_mul_lo_u32 v186, s20, v202
        v_add_u32 v186, v204, v186
        v_add_u32 v194, 0x1000, v186
        v_add_u32 v202, 3, v205
        v_mul_lo_u32 v187, s20, v202
        v_add_u32 v187, v204, v187
        v_add_u32 v195, 0x1000, v187
        v_add_u32 v202, 4, v205
        v_mul_lo_u32 v188, s20, v202
        v_add_u32 v188, v204, v188
        v_add_u32 v196, 0x1000, v188
        v_add_u32 v202, 5, v205
        v_mul_lo_u32 v189, s20, v202
        v_add_u32 v189, v204, v189
        v_add_u32 v197, 0x1000, v189
        v_add_u32 v202, 6, v205
        v_mul_lo_u32 v190, s20, v202
        v_add_u32 v190, v204, v190
        v_add_u32 v198, 0x1000, v190
        v_add_u32 v202, 7, v205
        v_mul_lo_u32 v191, s20, v202
        v_add_u32 v191, v204, v191
        v_add_u32 v199, 0x1000, v191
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
        s_lshr_b32 s42, s10, s38
        s_mul_i32 s43, s41, s42
        s_mul_i32 s40, s43, s26
        s_add_u32 s6, s6, s40
        s_addc_u32 s7, s7, 0
        s_mul_i32 s40, s43, 8192
        s_add_u32 s8, s8, s40
        s_addc_u32 s9, s9, 0
        s_mul_i32 s40, s41, s39
        s_add_u32 s4, s4, s40
        s_addc_u32 s5, s5, 0
        s_mov_b32 s10, s42
        s_mov_b32 s21, 0
.Lsuperblock:
        // the eight scales of this lane's row, one load for the whole step
        global_load_dwordx4 v[176:179], v182, s[6:7]
        // the whole super-block's weights, issued before any of them is waited on
        global_load_dwordx2 v[8:9], v183, s[6:7] offset:0
        global_load_dwordx2 v[10:11], v183, s[6:7] offset:16
        global_load_dwordx2 v[12:13], v183, s[6:7] offset:32
        global_load_dwordx2 v[14:15], v183, s[6:7] offset:48
        global_load_dwordx2 v[16:17], v183, s[6:7] offset:64
        global_load_dwordx2 v[18:19], v183, s[6:7] offset:80
        global_load_dwordx2 v[20:21], v183, s[6:7] offset:96
        global_load_dwordx2 v[22:23], v183, s[6:7] offset:112
        global_load_dwordx2 v[24:25], v183, s[6:7] offset:128
        global_load_dwordx2 v[26:27], v183, s[6:7] offset:144
        global_load_dwordx2 v[28:29], v183, s[6:7] offset:160
        global_load_dwordx2 v[30:31], v183, s[6:7] offset:176
        global_load_dwordx2 v[32:33], v183, s[6:7] offset:192
        global_load_dwordx2 v[34:35], v183, s[6:7] offset:208
        global_load_dwordx2 v[36:37], v183, s[6:7] offset:224
        global_load_dwordx2 v[38:39], v183, s[6:7] offset:240
        // eight blocks of thirty-two, two matrix steps each
        // this bank's sub-blocks, and the only stop they will need
        global_load_dwordx4 v[48:51], v184, s[8:9] offset:0
        global_load_dwordx4 v[56:59], v185, s[8:9] offset:0
        global_load_dwordx4 v[64:67], v186, s[8:9] offset:0
        global_load_dwordx4 v[72:75], v187, s[8:9] offset:0
        global_load_dwordx4 v[80:83], v188, s[8:9] offset:0
        global_load_dwordx4 v[88:91], v189, s[8:9] offset:0
        global_load_dwordx4 v[96:99], v190, s[8:9] offset:0
        global_load_dwordx4 v[104:107], v191, s[8:9] offset:0
        global_load_dwordx4 v[52:55], v184, s[8:9] offset:512
        global_load_dwordx4 v[60:63], v185, s[8:9] offset:512
        global_load_dwordx4 v[68:71], v186, s[8:9] offset:512
        global_load_dwordx4 v[76:79], v187, s[8:9] offset:512
        global_load_dwordx4 v[84:87], v188, s[8:9] offset:512
        global_load_dwordx4 v[92:95], v189, s[8:9] offset:512
        global_load_dwordx4 v[100:103], v190, s[8:9] offset:512
        global_load_dwordx4 v[108:111], v191, s[8:9] offset:512
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        // One mask reaches bytes zero and two of a word, so a register of the
        // operand holds contraction values zero and two rather than zero and one.
        // The activation tile is written in that same order, which is why no byte
        // shuffle appears here.
        v_and_or_b32 v40, v8, s22, v180
        v_lshrrev_b32 v206, 8, v8
        v_and_or_b32 v42, v9, s22, v180
        v_lshrrev_b32 v207, 8, v9
        v_and_or_b32 v41, v206, s22, v180
        v_and_or_b32 v43, v207, s22, v180
        // The seed's own value is removed before the scale is applied. Both
        // `1152 + q` and `q` are exact in half precision, so this subtraction is
        // exact, whereas scaling first cancels away most of a small weight.
        v_pk_add_f16 v40, v40, v181
        v_pk_add_f16 v41, v41, v181
        v_pk_add_f16 v42, v42, v181
        v_pk_add_f16 v43, v43, v181
        v_pk_mul_f16 v40, v40, v176 op_sel:[0,0] op_sel_hi:[1,0]
        v_pk_mul_f16 v41, v41, v176 op_sel:[0,0] op_sel_hi:[1,0]
        v_pk_mul_f16 v42, v42, v176 op_sel:[0,0] op_sel_hi:[1,0]
        v_pk_mul_f16 v43, v43, v176 op_sel:[0,0] op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[112:119], v[40:43], v[48:51], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[40:43], v[56:59], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[40:43], v[64:67], v[128:135]
        v_wmma_f32_16x16x16_f16 v[136:143], v[40:43], v[72:75], v[136:143]
        v_wmma_f32_16x16x16_f16 v[144:151], v[40:43], v[80:83], v[144:151]
        v_wmma_f32_16x16x16_f16 v[152:159], v[40:43], v[88:91], v[152:159]
        v_wmma_f32_16x16x16_f16 v[160:167], v[40:43], v[96:99], v[160:167]
        v_wmma_f32_16x16x16_f16 v[168:175], v[40:43], v[104:107], v[168:175]
        // One mask reaches bytes zero and two of a word, so a register of the
        // operand holds contraction values zero and two rather than zero and one.
        // The activation tile is written in that same order, which is why no byte
        // shuffle appears here.
        v_and_or_b32 v40, v10, s22, v180
        v_lshrrev_b32 v206, 8, v10
        v_and_or_b32 v42, v11, s22, v180
        v_lshrrev_b32 v207, 8, v11
        v_and_or_b32 v41, v206, s22, v180
        v_and_or_b32 v43, v207, s22, v180
        // The seed's own value is removed before the scale is applied. Both
        // `1152 + q` and `q` are exact in half precision, so this subtraction is
        // exact, whereas scaling first cancels away most of a small weight.
        v_pk_add_f16 v40, v40, v181
        v_pk_add_f16 v41, v41, v181
        v_pk_add_f16 v42, v42, v181
        v_pk_add_f16 v43, v43, v181
        v_pk_mul_f16 v40, v40, v176 op_sel:[0,0] op_sel_hi:[1,0]
        v_pk_mul_f16 v41, v41, v176 op_sel:[0,0] op_sel_hi:[1,0]
        v_pk_mul_f16 v42, v42, v176 op_sel:[0,0] op_sel_hi:[1,0]
        v_pk_mul_f16 v43, v43, v176 op_sel:[0,0] op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[112:119], v[40:43], v[52:55], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[40:43], v[60:63], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[40:43], v[68:71], v[128:135]
        v_wmma_f32_16x16x16_f16 v[136:143], v[40:43], v[76:79], v[136:143]
        v_wmma_f32_16x16x16_f16 v[144:151], v[40:43], v[84:87], v[144:151]
        v_wmma_f32_16x16x16_f16 v[152:159], v[40:43], v[92:95], v[152:159]
        v_wmma_f32_16x16x16_f16 v[160:167], v[40:43], v[100:103], v[160:167]
        v_wmma_f32_16x16x16_f16 v[168:175], v[40:43], v[108:111], v[168:175]
        // this bank's sub-blocks, and the only stop they will need
        global_load_dwordx4 v[48:51], v184, s[8:9] offset:1024
        global_load_dwordx4 v[56:59], v185, s[8:9] offset:1024
        global_load_dwordx4 v[64:67], v186, s[8:9] offset:1024
        global_load_dwordx4 v[72:75], v187, s[8:9] offset:1024
        global_load_dwordx4 v[80:83], v188, s[8:9] offset:1024
        global_load_dwordx4 v[88:91], v189, s[8:9] offset:1024
        global_load_dwordx4 v[96:99], v190, s[8:9] offset:1024
        global_load_dwordx4 v[104:107], v191, s[8:9] offset:1024
        global_load_dwordx4 v[52:55], v184, s[8:9] offset:1536
        global_load_dwordx4 v[60:63], v185, s[8:9] offset:1536
        global_load_dwordx4 v[68:71], v186, s[8:9] offset:1536
        global_load_dwordx4 v[76:79], v187, s[8:9] offset:1536
        global_load_dwordx4 v[84:87], v188, s[8:9] offset:1536
        global_load_dwordx4 v[92:95], v189, s[8:9] offset:1536
        global_load_dwordx4 v[100:103], v190, s[8:9] offset:1536
        global_load_dwordx4 v[108:111], v191, s[8:9] offset:1536
        s_wait_loadcnt 0x0
        // One mask reaches bytes zero and two of a word, so a register of the
        // operand holds contraction values zero and two rather than zero and one.
        // The activation tile is written in that same order, which is why no byte
        // shuffle appears here.
        v_and_or_b32 v40, v12, s22, v180
        v_lshrrev_b32 v206, 8, v12
        v_and_or_b32 v42, v13, s22, v180
        v_lshrrev_b32 v207, 8, v13
        v_and_or_b32 v41, v206, s22, v180
        v_and_or_b32 v43, v207, s22, v180
        // The seed's own value is removed before the scale is applied. Both
        // `1152 + q` and `q` are exact in half precision, so this subtraction is
        // exact, whereas scaling first cancels away most of a small weight.
        v_pk_add_f16 v40, v40, v181
        v_pk_add_f16 v41, v41, v181
        v_pk_add_f16 v42, v42, v181
        v_pk_add_f16 v43, v43, v181
        v_pk_mul_f16 v40, v40, v176 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v41, v41, v176 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v42, v42, v176 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v43, v43, v176 op_sel:[0,1] op_sel_hi:[1,1]
        v_wmma_f32_16x16x16_f16 v[112:119], v[40:43], v[48:51], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[40:43], v[56:59], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[40:43], v[64:67], v[128:135]
        v_wmma_f32_16x16x16_f16 v[136:143], v[40:43], v[72:75], v[136:143]
        v_wmma_f32_16x16x16_f16 v[144:151], v[40:43], v[80:83], v[144:151]
        v_wmma_f32_16x16x16_f16 v[152:159], v[40:43], v[88:91], v[152:159]
        v_wmma_f32_16x16x16_f16 v[160:167], v[40:43], v[96:99], v[160:167]
        v_wmma_f32_16x16x16_f16 v[168:175], v[40:43], v[104:107], v[168:175]
        // One mask reaches bytes zero and two of a word, so a register of the
        // operand holds contraction values zero and two rather than zero and one.
        // The activation tile is written in that same order, which is why no byte
        // shuffle appears here.
        v_and_or_b32 v40, v14, s22, v180
        v_lshrrev_b32 v206, 8, v14
        v_and_or_b32 v42, v15, s22, v180
        v_lshrrev_b32 v207, 8, v15
        v_and_or_b32 v41, v206, s22, v180
        v_and_or_b32 v43, v207, s22, v180
        // The seed's own value is removed before the scale is applied. Both
        // `1152 + q` and `q` are exact in half precision, so this subtraction is
        // exact, whereas scaling first cancels away most of a small weight.
        v_pk_add_f16 v40, v40, v181
        v_pk_add_f16 v41, v41, v181
        v_pk_add_f16 v42, v42, v181
        v_pk_add_f16 v43, v43, v181
        v_pk_mul_f16 v40, v40, v176 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v41, v41, v176 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v42, v42, v176 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v43, v43, v176 op_sel:[0,1] op_sel_hi:[1,1]
        v_wmma_f32_16x16x16_f16 v[112:119], v[40:43], v[52:55], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[40:43], v[60:63], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[40:43], v[68:71], v[128:135]
        v_wmma_f32_16x16x16_f16 v[136:143], v[40:43], v[76:79], v[136:143]
        v_wmma_f32_16x16x16_f16 v[144:151], v[40:43], v[84:87], v[144:151]
        v_wmma_f32_16x16x16_f16 v[152:159], v[40:43], v[92:95], v[152:159]
        v_wmma_f32_16x16x16_f16 v[160:167], v[40:43], v[100:103], v[160:167]
        v_wmma_f32_16x16x16_f16 v[168:175], v[40:43], v[108:111], v[168:175]
        // this bank's sub-blocks, and the only stop they will need
        global_load_dwordx4 v[48:51], v184, s[8:9] offset:2048
        global_load_dwordx4 v[56:59], v185, s[8:9] offset:2048
        global_load_dwordx4 v[64:67], v186, s[8:9] offset:2048
        global_load_dwordx4 v[72:75], v187, s[8:9] offset:2048
        global_load_dwordx4 v[80:83], v188, s[8:9] offset:2048
        global_load_dwordx4 v[88:91], v189, s[8:9] offset:2048
        global_load_dwordx4 v[96:99], v190, s[8:9] offset:2048
        global_load_dwordx4 v[104:107], v191, s[8:9] offset:2048
        global_load_dwordx4 v[52:55], v184, s[8:9] offset:2560
        global_load_dwordx4 v[60:63], v185, s[8:9] offset:2560
        global_load_dwordx4 v[68:71], v186, s[8:9] offset:2560
        global_load_dwordx4 v[76:79], v187, s[8:9] offset:2560
        global_load_dwordx4 v[84:87], v188, s[8:9] offset:2560
        global_load_dwordx4 v[92:95], v189, s[8:9] offset:2560
        global_load_dwordx4 v[100:103], v190, s[8:9] offset:2560
        global_load_dwordx4 v[108:111], v191, s[8:9] offset:2560
        s_wait_loadcnt 0x0
        // One mask reaches bytes zero and two of a word, so a register of the
        // operand holds contraction values zero and two rather than zero and one.
        // The activation tile is written in that same order, which is why no byte
        // shuffle appears here.
        v_and_or_b32 v40, v16, s22, v180
        v_lshrrev_b32 v206, 8, v16
        v_and_or_b32 v42, v17, s22, v180
        v_lshrrev_b32 v207, 8, v17
        v_and_or_b32 v41, v206, s22, v180
        v_and_or_b32 v43, v207, s22, v180
        // The seed's own value is removed before the scale is applied. Both
        // `1152 + q` and `q` are exact in half precision, so this subtraction is
        // exact, whereas scaling first cancels away most of a small weight.
        v_pk_add_f16 v40, v40, v181
        v_pk_add_f16 v41, v41, v181
        v_pk_add_f16 v42, v42, v181
        v_pk_add_f16 v43, v43, v181
        v_pk_mul_f16 v40, v40, v177 op_sel:[0,0] op_sel_hi:[1,0]
        v_pk_mul_f16 v41, v41, v177 op_sel:[0,0] op_sel_hi:[1,0]
        v_pk_mul_f16 v42, v42, v177 op_sel:[0,0] op_sel_hi:[1,0]
        v_pk_mul_f16 v43, v43, v177 op_sel:[0,0] op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[112:119], v[40:43], v[48:51], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[40:43], v[56:59], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[40:43], v[64:67], v[128:135]
        v_wmma_f32_16x16x16_f16 v[136:143], v[40:43], v[72:75], v[136:143]
        v_wmma_f32_16x16x16_f16 v[144:151], v[40:43], v[80:83], v[144:151]
        v_wmma_f32_16x16x16_f16 v[152:159], v[40:43], v[88:91], v[152:159]
        v_wmma_f32_16x16x16_f16 v[160:167], v[40:43], v[96:99], v[160:167]
        v_wmma_f32_16x16x16_f16 v[168:175], v[40:43], v[104:107], v[168:175]
        // One mask reaches bytes zero and two of a word, so a register of the
        // operand holds contraction values zero and two rather than zero and one.
        // The activation tile is written in that same order, which is why no byte
        // shuffle appears here.
        v_and_or_b32 v40, v18, s22, v180
        v_lshrrev_b32 v206, 8, v18
        v_and_or_b32 v42, v19, s22, v180
        v_lshrrev_b32 v207, 8, v19
        v_and_or_b32 v41, v206, s22, v180
        v_and_or_b32 v43, v207, s22, v180
        // The seed's own value is removed before the scale is applied. Both
        // `1152 + q` and `q` are exact in half precision, so this subtraction is
        // exact, whereas scaling first cancels away most of a small weight.
        v_pk_add_f16 v40, v40, v181
        v_pk_add_f16 v41, v41, v181
        v_pk_add_f16 v42, v42, v181
        v_pk_add_f16 v43, v43, v181
        v_pk_mul_f16 v40, v40, v177 op_sel:[0,0] op_sel_hi:[1,0]
        v_pk_mul_f16 v41, v41, v177 op_sel:[0,0] op_sel_hi:[1,0]
        v_pk_mul_f16 v42, v42, v177 op_sel:[0,0] op_sel_hi:[1,0]
        v_pk_mul_f16 v43, v43, v177 op_sel:[0,0] op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[112:119], v[40:43], v[52:55], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[40:43], v[60:63], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[40:43], v[68:71], v[128:135]
        v_wmma_f32_16x16x16_f16 v[136:143], v[40:43], v[76:79], v[136:143]
        v_wmma_f32_16x16x16_f16 v[144:151], v[40:43], v[84:87], v[144:151]
        v_wmma_f32_16x16x16_f16 v[152:159], v[40:43], v[92:95], v[152:159]
        v_wmma_f32_16x16x16_f16 v[160:167], v[40:43], v[100:103], v[160:167]
        v_wmma_f32_16x16x16_f16 v[168:175], v[40:43], v[108:111], v[168:175]
        // this bank's sub-blocks, and the only stop they will need
        global_load_dwordx4 v[48:51], v184, s[8:9] offset:3072
        global_load_dwordx4 v[56:59], v185, s[8:9] offset:3072
        global_load_dwordx4 v[64:67], v186, s[8:9] offset:3072
        global_load_dwordx4 v[72:75], v187, s[8:9] offset:3072
        global_load_dwordx4 v[80:83], v188, s[8:9] offset:3072
        global_load_dwordx4 v[88:91], v189, s[8:9] offset:3072
        global_load_dwordx4 v[96:99], v190, s[8:9] offset:3072
        global_load_dwordx4 v[104:107], v191, s[8:9] offset:3072
        global_load_dwordx4 v[52:55], v184, s[8:9] offset:3584
        global_load_dwordx4 v[60:63], v185, s[8:9] offset:3584
        global_load_dwordx4 v[68:71], v186, s[8:9] offset:3584
        global_load_dwordx4 v[76:79], v187, s[8:9] offset:3584
        global_load_dwordx4 v[84:87], v188, s[8:9] offset:3584
        global_load_dwordx4 v[92:95], v189, s[8:9] offset:3584
        global_load_dwordx4 v[100:103], v190, s[8:9] offset:3584
        global_load_dwordx4 v[108:111], v191, s[8:9] offset:3584
        s_wait_loadcnt 0x0
        // One mask reaches bytes zero and two of a word, so a register of the
        // operand holds contraction values zero and two rather than zero and one.
        // The activation tile is written in that same order, which is why no byte
        // shuffle appears here.
        v_and_or_b32 v40, v20, s22, v180
        v_lshrrev_b32 v206, 8, v20
        v_and_or_b32 v42, v21, s22, v180
        v_lshrrev_b32 v207, 8, v21
        v_and_or_b32 v41, v206, s22, v180
        v_and_or_b32 v43, v207, s22, v180
        // The seed's own value is removed before the scale is applied. Both
        // `1152 + q` and `q` are exact in half precision, so this subtraction is
        // exact, whereas scaling first cancels away most of a small weight.
        v_pk_add_f16 v40, v40, v181
        v_pk_add_f16 v41, v41, v181
        v_pk_add_f16 v42, v42, v181
        v_pk_add_f16 v43, v43, v181
        v_pk_mul_f16 v40, v40, v177 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v41, v41, v177 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v42, v42, v177 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v43, v43, v177 op_sel:[0,1] op_sel_hi:[1,1]
        v_wmma_f32_16x16x16_f16 v[112:119], v[40:43], v[48:51], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[40:43], v[56:59], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[40:43], v[64:67], v[128:135]
        v_wmma_f32_16x16x16_f16 v[136:143], v[40:43], v[72:75], v[136:143]
        v_wmma_f32_16x16x16_f16 v[144:151], v[40:43], v[80:83], v[144:151]
        v_wmma_f32_16x16x16_f16 v[152:159], v[40:43], v[88:91], v[152:159]
        v_wmma_f32_16x16x16_f16 v[160:167], v[40:43], v[96:99], v[160:167]
        v_wmma_f32_16x16x16_f16 v[168:175], v[40:43], v[104:107], v[168:175]
        // One mask reaches bytes zero and two of a word, so a register of the
        // operand holds contraction values zero and two rather than zero and one.
        // The activation tile is written in that same order, which is why no byte
        // shuffle appears here.
        v_and_or_b32 v40, v22, s22, v180
        v_lshrrev_b32 v206, 8, v22
        v_and_or_b32 v42, v23, s22, v180
        v_lshrrev_b32 v207, 8, v23
        v_and_or_b32 v41, v206, s22, v180
        v_and_or_b32 v43, v207, s22, v180
        // The seed's own value is removed before the scale is applied. Both
        // `1152 + q` and `q` are exact in half precision, so this subtraction is
        // exact, whereas scaling first cancels away most of a small weight.
        v_pk_add_f16 v40, v40, v181
        v_pk_add_f16 v41, v41, v181
        v_pk_add_f16 v42, v42, v181
        v_pk_add_f16 v43, v43, v181
        v_pk_mul_f16 v40, v40, v177 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v41, v41, v177 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v42, v42, v177 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v43, v43, v177 op_sel:[0,1] op_sel_hi:[1,1]
        v_wmma_f32_16x16x16_f16 v[112:119], v[40:43], v[52:55], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[40:43], v[60:63], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[40:43], v[68:71], v[128:135]
        v_wmma_f32_16x16x16_f16 v[136:143], v[40:43], v[76:79], v[136:143]
        v_wmma_f32_16x16x16_f16 v[144:151], v[40:43], v[84:87], v[144:151]
        v_wmma_f32_16x16x16_f16 v[152:159], v[40:43], v[92:95], v[152:159]
        v_wmma_f32_16x16x16_f16 v[160:167], v[40:43], v[100:103], v[160:167]
        v_wmma_f32_16x16x16_f16 v[168:175], v[40:43], v[108:111], v[168:175]
        // this bank's sub-blocks, and the only stop they will need
        global_load_dwordx4 v[48:51], v192, s[8:9] offset:0
        global_load_dwordx4 v[56:59], v193, s[8:9] offset:0
        global_load_dwordx4 v[64:67], v194, s[8:9] offset:0
        global_load_dwordx4 v[72:75], v195, s[8:9] offset:0
        global_load_dwordx4 v[80:83], v196, s[8:9] offset:0
        global_load_dwordx4 v[88:91], v197, s[8:9] offset:0
        global_load_dwordx4 v[96:99], v198, s[8:9] offset:0
        global_load_dwordx4 v[104:107], v199, s[8:9] offset:0
        global_load_dwordx4 v[52:55], v192, s[8:9] offset:512
        global_load_dwordx4 v[60:63], v193, s[8:9] offset:512
        global_load_dwordx4 v[68:71], v194, s[8:9] offset:512
        global_load_dwordx4 v[76:79], v195, s[8:9] offset:512
        global_load_dwordx4 v[84:87], v196, s[8:9] offset:512
        global_load_dwordx4 v[92:95], v197, s[8:9] offset:512
        global_load_dwordx4 v[100:103], v198, s[8:9] offset:512
        global_load_dwordx4 v[108:111], v199, s[8:9] offset:512
        s_wait_loadcnt 0x0
        // One mask reaches bytes zero and two of a word, so a register of the
        // operand holds contraction values zero and two rather than zero and one.
        // The activation tile is written in that same order, which is why no byte
        // shuffle appears here.
        v_and_or_b32 v40, v24, s22, v180
        v_lshrrev_b32 v206, 8, v24
        v_and_or_b32 v42, v25, s22, v180
        v_lshrrev_b32 v207, 8, v25
        v_and_or_b32 v41, v206, s22, v180
        v_and_or_b32 v43, v207, s22, v180
        // The seed's own value is removed before the scale is applied. Both
        // `1152 + q` and `q` are exact in half precision, so this subtraction is
        // exact, whereas scaling first cancels away most of a small weight.
        v_pk_add_f16 v40, v40, v181
        v_pk_add_f16 v41, v41, v181
        v_pk_add_f16 v42, v42, v181
        v_pk_add_f16 v43, v43, v181
        v_pk_mul_f16 v40, v40, v178 op_sel:[0,0] op_sel_hi:[1,0]
        v_pk_mul_f16 v41, v41, v178 op_sel:[0,0] op_sel_hi:[1,0]
        v_pk_mul_f16 v42, v42, v178 op_sel:[0,0] op_sel_hi:[1,0]
        v_pk_mul_f16 v43, v43, v178 op_sel:[0,0] op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[112:119], v[40:43], v[48:51], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[40:43], v[56:59], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[40:43], v[64:67], v[128:135]
        v_wmma_f32_16x16x16_f16 v[136:143], v[40:43], v[72:75], v[136:143]
        v_wmma_f32_16x16x16_f16 v[144:151], v[40:43], v[80:83], v[144:151]
        v_wmma_f32_16x16x16_f16 v[152:159], v[40:43], v[88:91], v[152:159]
        v_wmma_f32_16x16x16_f16 v[160:167], v[40:43], v[96:99], v[160:167]
        v_wmma_f32_16x16x16_f16 v[168:175], v[40:43], v[104:107], v[168:175]
        // One mask reaches bytes zero and two of a word, so a register of the
        // operand holds contraction values zero and two rather than zero and one.
        // The activation tile is written in that same order, which is why no byte
        // shuffle appears here.
        v_and_or_b32 v40, v26, s22, v180
        v_lshrrev_b32 v206, 8, v26
        v_and_or_b32 v42, v27, s22, v180
        v_lshrrev_b32 v207, 8, v27
        v_and_or_b32 v41, v206, s22, v180
        v_and_or_b32 v43, v207, s22, v180
        // The seed's own value is removed before the scale is applied. Both
        // `1152 + q` and `q` are exact in half precision, so this subtraction is
        // exact, whereas scaling first cancels away most of a small weight.
        v_pk_add_f16 v40, v40, v181
        v_pk_add_f16 v41, v41, v181
        v_pk_add_f16 v42, v42, v181
        v_pk_add_f16 v43, v43, v181
        v_pk_mul_f16 v40, v40, v178 op_sel:[0,0] op_sel_hi:[1,0]
        v_pk_mul_f16 v41, v41, v178 op_sel:[0,0] op_sel_hi:[1,0]
        v_pk_mul_f16 v42, v42, v178 op_sel:[0,0] op_sel_hi:[1,0]
        v_pk_mul_f16 v43, v43, v178 op_sel:[0,0] op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[112:119], v[40:43], v[52:55], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[40:43], v[60:63], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[40:43], v[68:71], v[128:135]
        v_wmma_f32_16x16x16_f16 v[136:143], v[40:43], v[76:79], v[136:143]
        v_wmma_f32_16x16x16_f16 v[144:151], v[40:43], v[84:87], v[144:151]
        v_wmma_f32_16x16x16_f16 v[152:159], v[40:43], v[92:95], v[152:159]
        v_wmma_f32_16x16x16_f16 v[160:167], v[40:43], v[100:103], v[160:167]
        v_wmma_f32_16x16x16_f16 v[168:175], v[40:43], v[108:111], v[168:175]
        // this bank's sub-blocks, and the only stop they will need
        global_load_dwordx4 v[48:51], v192, s[8:9] offset:1024
        global_load_dwordx4 v[56:59], v193, s[8:9] offset:1024
        global_load_dwordx4 v[64:67], v194, s[8:9] offset:1024
        global_load_dwordx4 v[72:75], v195, s[8:9] offset:1024
        global_load_dwordx4 v[80:83], v196, s[8:9] offset:1024
        global_load_dwordx4 v[88:91], v197, s[8:9] offset:1024
        global_load_dwordx4 v[96:99], v198, s[8:9] offset:1024
        global_load_dwordx4 v[104:107], v199, s[8:9] offset:1024
        global_load_dwordx4 v[52:55], v192, s[8:9] offset:1536
        global_load_dwordx4 v[60:63], v193, s[8:9] offset:1536
        global_load_dwordx4 v[68:71], v194, s[8:9] offset:1536
        global_load_dwordx4 v[76:79], v195, s[8:9] offset:1536
        global_load_dwordx4 v[84:87], v196, s[8:9] offset:1536
        global_load_dwordx4 v[92:95], v197, s[8:9] offset:1536
        global_load_dwordx4 v[100:103], v198, s[8:9] offset:1536
        global_load_dwordx4 v[108:111], v199, s[8:9] offset:1536
        s_wait_loadcnt 0x0
        // One mask reaches bytes zero and two of a word, so a register of the
        // operand holds contraction values zero and two rather than zero and one.
        // The activation tile is written in that same order, which is why no byte
        // shuffle appears here.
        v_and_or_b32 v40, v28, s22, v180
        v_lshrrev_b32 v206, 8, v28
        v_and_or_b32 v42, v29, s22, v180
        v_lshrrev_b32 v207, 8, v29
        v_and_or_b32 v41, v206, s22, v180
        v_and_or_b32 v43, v207, s22, v180
        // The seed's own value is removed before the scale is applied. Both
        // `1152 + q` and `q` are exact in half precision, so this subtraction is
        // exact, whereas scaling first cancels away most of a small weight.
        v_pk_add_f16 v40, v40, v181
        v_pk_add_f16 v41, v41, v181
        v_pk_add_f16 v42, v42, v181
        v_pk_add_f16 v43, v43, v181
        v_pk_mul_f16 v40, v40, v178 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v41, v41, v178 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v42, v42, v178 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v43, v43, v178 op_sel:[0,1] op_sel_hi:[1,1]
        v_wmma_f32_16x16x16_f16 v[112:119], v[40:43], v[48:51], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[40:43], v[56:59], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[40:43], v[64:67], v[128:135]
        v_wmma_f32_16x16x16_f16 v[136:143], v[40:43], v[72:75], v[136:143]
        v_wmma_f32_16x16x16_f16 v[144:151], v[40:43], v[80:83], v[144:151]
        v_wmma_f32_16x16x16_f16 v[152:159], v[40:43], v[88:91], v[152:159]
        v_wmma_f32_16x16x16_f16 v[160:167], v[40:43], v[96:99], v[160:167]
        v_wmma_f32_16x16x16_f16 v[168:175], v[40:43], v[104:107], v[168:175]
        // One mask reaches bytes zero and two of a word, so a register of the
        // operand holds contraction values zero and two rather than zero and one.
        // The activation tile is written in that same order, which is why no byte
        // shuffle appears here.
        v_and_or_b32 v40, v30, s22, v180
        v_lshrrev_b32 v206, 8, v30
        v_and_or_b32 v42, v31, s22, v180
        v_lshrrev_b32 v207, 8, v31
        v_and_or_b32 v41, v206, s22, v180
        v_and_or_b32 v43, v207, s22, v180
        // The seed's own value is removed before the scale is applied. Both
        // `1152 + q` and `q` are exact in half precision, so this subtraction is
        // exact, whereas scaling first cancels away most of a small weight.
        v_pk_add_f16 v40, v40, v181
        v_pk_add_f16 v41, v41, v181
        v_pk_add_f16 v42, v42, v181
        v_pk_add_f16 v43, v43, v181
        v_pk_mul_f16 v40, v40, v178 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v41, v41, v178 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v42, v42, v178 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v43, v43, v178 op_sel:[0,1] op_sel_hi:[1,1]
        v_wmma_f32_16x16x16_f16 v[112:119], v[40:43], v[52:55], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[40:43], v[60:63], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[40:43], v[68:71], v[128:135]
        v_wmma_f32_16x16x16_f16 v[136:143], v[40:43], v[76:79], v[136:143]
        v_wmma_f32_16x16x16_f16 v[144:151], v[40:43], v[84:87], v[144:151]
        v_wmma_f32_16x16x16_f16 v[152:159], v[40:43], v[92:95], v[152:159]
        v_wmma_f32_16x16x16_f16 v[160:167], v[40:43], v[100:103], v[160:167]
        v_wmma_f32_16x16x16_f16 v[168:175], v[40:43], v[108:111], v[168:175]
        // this bank's sub-blocks, and the only stop they will need
        global_load_dwordx4 v[48:51], v192, s[8:9] offset:2048
        global_load_dwordx4 v[56:59], v193, s[8:9] offset:2048
        global_load_dwordx4 v[64:67], v194, s[8:9] offset:2048
        global_load_dwordx4 v[72:75], v195, s[8:9] offset:2048
        global_load_dwordx4 v[80:83], v196, s[8:9] offset:2048
        global_load_dwordx4 v[88:91], v197, s[8:9] offset:2048
        global_load_dwordx4 v[96:99], v198, s[8:9] offset:2048
        global_load_dwordx4 v[104:107], v199, s[8:9] offset:2048
        global_load_dwordx4 v[52:55], v192, s[8:9] offset:2560
        global_load_dwordx4 v[60:63], v193, s[8:9] offset:2560
        global_load_dwordx4 v[68:71], v194, s[8:9] offset:2560
        global_load_dwordx4 v[76:79], v195, s[8:9] offset:2560
        global_load_dwordx4 v[84:87], v196, s[8:9] offset:2560
        global_load_dwordx4 v[92:95], v197, s[8:9] offset:2560
        global_load_dwordx4 v[100:103], v198, s[8:9] offset:2560
        global_load_dwordx4 v[108:111], v199, s[8:9] offset:2560
        s_wait_loadcnt 0x0
        // One mask reaches bytes zero and two of a word, so a register of the
        // operand holds contraction values zero and two rather than zero and one.
        // The activation tile is written in that same order, which is why no byte
        // shuffle appears here.
        v_and_or_b32 v40, v32, s22, v180
        v_lshrrev_b32 v206, 8, v32
        v_and_or_b32 v42, v33, s22, v180
        v_lshrrev_b32 v207, 8, v33
        v_and_or_b32 v41, v206, s22, v180
        v_and_or_b32 v43, v207, s22, v180
        // The seed's own value is removed before the scale is applied. Both
        // `1152 + q` and `q` are exact in half precision, so this subtraction is
        // exact, whereas scaling first cancels away most of a small weight.
        v_pk_add_f16 v40, v40, v181
        v_pk_add_f16 v41, v41, v181
        v_pk_add_f16 v42, v42, v181
        v_pk_add_f16 v43, v43, v181
        v_pk_mul_f16 v40, v40, v179 op_sel:[0,0] op_sel_hi:[1,0]
        v_pk_mul_f16 v41, v41, v179 op_sel:[0,0] op_sel_hi:[1,0]
        v_pk_mul_f16 v42, v42, v179 op_sel:[0,0] op_sel_hi:[1,0]
        v_pk_mul_f16 v43, v43, v179 op_sel:[0,0] op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[112:119], v[40:43], v[48:51], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[40:43], v[56:59], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[40:43], v[64:67], v[128:135]
        v_wmma_f32_16x16x16_f16 v[136:143], v[40:43], v[72:75], v[136:143]
        v_wmma_f32_16x16x16_f16 v[144:151], v[40:43], v[80:83], v[144:151]
        v_wmma_f32_16x16x16_f16 v[152:159], v[40:43], v[88:91], v[152:159]
        v_wmma_f32_16x16x16_f16 v[160:167], v[40:43], v[96:99], v[160:167]
        v_wmma_f32_16x16x16_f16 v[168:175], v[40:43], v[104:107], v[168:175]
        // One mask reaches bytes zero and two of a word, so a register of the
        // operand holds contraction values zero and two rather than zero and one.
        // The activation tile is written in that same order, which is why no byte
        // shuffle appears here.
        v_and_or_b32 v40, v34, s22, v180
        v_lshrrev_b32 v206, 8, v34
        v_and_or_b32 v42, v35, s22, v180
        v_lshrrev_b32 v207, 8, v35
        v_and_or_b32 v41, v206, s22, v180
        v_and_or_b32 v43, v207, s22, v180
        // The seed's own value is removed before the scale is applied. Both
        // `1152 + q` and `q` are exact in half precision, so this subtraction is
        // exact, whereas scaling first cancels away most of a small weight.
        v_pk_add_f16 v40, v40, v181
        v_pk_add_f16 v41, v41, v181
        v_pk_add_f16 v42, v42, v181
        v_pk_add_f16 v43, v43, v181
        v_pk_mul_f16 v40, v40, v179 op_sel:[0,0] op_sel_hi:[1,0]
        v_pk_mul_f16 v41, v41, v179 op_sel:[0,0] op_sel_hi:[1,0]
        v_pk_mul_f16 v42, v42, v179 op_sel:[0,0] op_sel_hi:[1,0]
        v_pk_mul_f16 v43, v43, v179 op_sel:[0,0] op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[112:119], v[40:43], v[52:55], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[40:43], v[60:63], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[40:43], v[68:71], v[128:135]
        v_wmma_f32_16x16x16_f16 v[136:143], v[40:43], v[76:79], v[136:143]
        v_wmma_f32_16x16x16_f16 v[144:151], v[40:43], v[84:87], v[144:151]
        v_wmma_f32_16x16x16_f16 v[152:159], v[40:43], v[92:95], v[152:159]
        v_wmma_f32_16x16x16_f16 v[160:167], v[40:43], v[100:103], v[160:167]
        v_wmma_f32_16x16x16_f16 v[168:175], v[40:43], v[108:111], v[168:175]
        // this bank's sub-blocks, and the only stop they will need
        global_load_dwordx4 v[48:51], v192, s[8:9] offset:3072
        global_load_dwordx4 v[56:59], v193, s[8:9] offset:3072
        global_load_dwordx4 v[64:67], v194, s[8:9] offset:3072
        global_load_dwordx4 v[72:75], v195, s[8:9] offset:3072
        global_load_dwordx4 v[80:83], v196, s[8:9] offset:3072
        global_load_dwordx4 v[88:91], v197, s[8:9] offset:3072
        global_load_dwordx4 v[96:99], v198, s[8:9] offset:3072
        global_load_dwordx4 v[104:107], v199, s[8:9] offset:3072
        global_load_dwordx4 v[52:55], v192, s[8:9] offset:3584
        global_load_dwordx4 v[60:63], v193, s[8:9] offset:3584
        global_load_dwordx4 v[68:71], v194, s[8:9] offset:3584
        global_load_dwordx4 v[76:79], v195, s[8:9] offset:3584
        global_load_dwordx4 v[84:87], v196, s[8:9] offset:3584
        global_load_dwordx4 v[92:95], v197, s[8:9] offset:3584
        global_load_dwordx4 v[100:103], v198, s[8:9] offset:3584
        global_load_dwordx4 v[108:111], v199, s[8:9] offset:3584
        s_wait_loadcnt 0x0
        // One mask reaches bytes zero and two of a word, so a register of the
        // operand holds contraction values zero and two rather than zero and one.
        // The activation tile is written in that same order, which is why no byte
        // shuffle appears here.
        v_and_or_b32 v40, v36, s22, v180
        v_lshrrev_b32 v206, 8, v36
        v_and_or_b32 v42, v37, s22, v180
        v_lshrrev_b32 v207, 8, v37
        v_and_or_b32 v41, v206, s22, v180
        v_and_or_b32 v43, v207, s22, v180
        // The seed's own value is removed before the scale is applied. Both
        // `1152 + q` and `q` are exact in half precision, so this subtraction is
        // exact, whereas scaling first cancels away most of a small weight.
        v_pk_add_f16 v40, v40, v181
        v_pk_add_f16 v41, v41, v181
        v_pk_add_f16 v42, v42, v181
        v_pk_add_f16 v43, v43, v181
        v_pk_mul_f16 v40, v40, v179 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v41, v41, v179 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v42, v42, v179 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v43, v43, v179 op_sel:[0,1] op_sel_hi:[1,1]
        v_wmma_f32_16x16x16_f16 v[112:119], v[40:43], v[48:51], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[40:43], v[56:59], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[40:43], v[64:67], v[128:135]
        v_wmma_f32_16x16x16_f16 v[136:143], v[40:43], v[72:75], v[136:143]
        v_wmma_f32_16x16x16_f16 v[144:151], v[40:43], v[80:83], v[144:151]
        v_wmma_f32_16x16x16_f16 v[152:159], v[40:43], v[88:91], v[152:159]
        v_wmma_f32_16x16x16_f16 v[160:167], v[40:43], v[96:99], v[160:167]
        v_wmma_f32_16x16x16_f16 v[168:175], v[40:43], v[104:107], v[168:175]
        // One mask reaches bytes zero and two of a word, so a register of the
        // operand holds contraction values zero and two rather than zero and one.
        // The activation tile is written in that same order, which is why no byte
        // shuffle appears here.
        v_and_or_b32 v40, v38, s22, v180
        v_lshrrev_b32 v206, 8, v38
        v_and_or_b32 v42, v39, s22, v180
        v_lshrrev_b32 v207, 8, v39
        v_and_or_b32 v41, v206, s22, v180
        v_and_or_b32 v43, v207, s22, v180
        // The seed's own value is removed before the scale is applied. Both
        // `1152 + q` and `q` are exact in half precision, so this subtraction is
        // exact, whereas scaling first cancels away most of a small weight.
        v_pk_add_f16 v40, v40, v181
        v_pk_add_f16 v41, v41, v181
        v_pk_add_f16 v42, v42, v181
        v_pk_add_f16 v43, v43, v181
        v_pk_mul_f16 v40, v40, v179 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v41, v41, v179 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v42, v42, v179 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v43, v43, v179 op_sel:[0,1] op_sel_hi:[1,1]
        v_wmma_f32_16x16x16_f16 v[112:119], v[40:43], v[52:55], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[40:43], v[60:63], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[40:43], v[68:71], v[128:135]
        v_wmma_f32_16x16x16_f16 v[136:143], v[40:43], v[76:79], v[136:143]
        v_wmma_f32_16x16x16_f16 v[144:151], v[40:43], v[84:87], v[144:151]
        v_wmma_f32_16x16x16_f16 v[152:159], v[40:43], v[92:95], v[152:159]
        v_wmma_f32_16x16x16_f16 v[160:167], v[40:43], v[100:103], v[160:167]
        v_wmma_f32_16x16x16_f16 v[168:175], v[40:43], v[108:111], v[168:175]
        v_add_u32 v182, s26, v182
        v_add_u32 v183, s26, v183
        v_add_u32 v184, 8192, v184
        v_add_u32 v192, 8192, v192
        v_add_u32 v185, 8192, v185
        v_add_u32 v193, 8192, v193
        v_add_u32 v186, 8192, v186
        v_add_u32 v194, 8192, v194
        v_add_u32 v187, 8192, v187
        v_add_u32 v195, 8192, v195
        v_add_u32 v188, 8192, v188
        v_add_u32 v196, 8192, v196
        v_add_u32 v189, 8192, v189
        v_add_u32 v197, 8192, v197
        v_add_u32 v190, 8192, v190
        v_add_u32 v198, 8192, v198
        v_add_u32 v191, 8192, v191
        v_add_u32 v199, 8192, v199
        s_wait_alu 0xfffe
        s_add_u32 s21, s21, 1
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s21, s10
        s_cbranch_scc1 .Lsuperblock
        s_cmp_eq_u32 s58, 0
        s_cbranch_scc1 .Lrows_out
        // VoxOps' denormal mode for the epilogue's arithmetic
        s_denorm_mode 0xf
        s_mov_b32 s59, exec_lo
        s_cmp_eq_u32 s58, 1
        s_cbranch_scc0 .Lepilogue_rope
        s_lshl_b32 s60, s48, 5
        v_add_nc_u32 v8, v201, v3
        v_cmp_gt_u32 vcc_lo, s45, v8
        s_and_b32 exec_lo, s59, vcc_lo
        // j: the tile's first pair, the lane's four from it
        v_lshrrev_b32 v9, 4, v200
        v_lshlrev_b32 v9, 3, v9
        v_lshl_add_u32 v9, v4, 2, v9
        v_mul_f32 v11, 0xbfb8aa3b, v112
        v_exp_f32 v11, v11
        v_add_f32 v11, 1.0, v11
        v_rcp_f32 v11, v11
        v_mul_f32 v112, v112, v11
        v_mul_f32 v112, v112, v116
        v_cvt_f16_f32 v112, v112
        v_mul_f32 v11, 0xbfb8aa3b, v113
        v_exp_f32 v11, v11
        v_add_f32 v11, 1.0, v11
        v_rcp_f32 v11, v11
        v_mul_f32 v113, v113, v11
        v_mul_f32 v113, v113, v117
        v_cvt_f16_f32 v113, v113
        v_mul_f32 v11, 0xbfb8aa3b, v114
        v_exp_f32 v11, v11
        v_add_f32 v11, 1.0, v11
        v_rcp_f32 v11, v11
        v_mul_f32 v114, v114, v11
        v_mul_f32 v114, v114, v118
        v_cvt_f16_f32 v114, v114
        v_mul_f32 v11, 0xbfb8aa3b, v115
        v_exp_f32 v11, v11
        v_add_f32 v11, 1.0, v11
        v_rcp_f32 v11, v11
        v_mul_f32 v115, v115, v11
        v_mul_f32 v115, v115, v119
        v_cvt_f16_f32 v115, v115
        // j, j + 2 in the first word and j + 1, j + 3 in the second: the slots 0, 2, 1, 3
        v_and_b32 v112, 0xffff, v112
        v_lshl_or_b32 v12, v114, 16, v112
        v_and_b32 v113, 0xffff, v113
        v_lshl_or_b32 v13, v115, 16, v113
        v_lshrrev_b32 v10, 4, v8
        v_mul_lo_u32 v10, s60, v10
        v_and_b32 v11, 15, v8
        v_lshl_add_u32 v10, v11, 4, v10
        v_lshrrev_b32 v11, 7, v9
        v_lshl_add_u32 v10, v11, 12, v10
        v_bfe_u32 v11, v9, 4, 3
        v_lshl_add_u32 v10, v11, 9, v10
        v_bfe_u32 v11, v9, 3, 1
        v_lshl_add_u32 v10, v11, 8, v10
        // the slot: the lane's eight values stored 0, 2, 1, 3, 4, 6, 5, 7
        v_bfe_u32 v11, v9, 2, 1
        v_lshl_add_u32 v10, v11, 3, v10
        v_and_b32 v11, 1, v9
        v_lshl_add_u32 v10, v11, 2, v10
        v_bfe_u32 v11, v9, 1, 1
        v_lshl_add_u32 v10, v11, 1, v10
        global_store_dwordx2 v10, v[12:13], s[46:47]
        s_mov_b32 exec_lo, s59
        v_add_nc_u32 v8, v201, v3
        v_add_nc_u32 v8, 16, v8
        v_cmp_gt_u32 vcc_lo, s45, v8
        s_and_b32 exec_lo, s59, vcc_lo
        // j: the tile's first pair, the lane's four from it
        v_lshrrev_b32 v9, 4, v200
        v_lshlrev_b32 v9, 3, v9
        v_lshl_add_u32 v9, v4, 2, v9
        v_mul_f32 v11, 0xbfb8aa3b, v120
        v_exp_f32 v11, v11
        v_add_f32 v11, 1.0, v11
        v_rcp_f32 v11, v11
        v_mul_f32 v120, v120, v11
        v_mul_f32 v120, v120, v124
        v_cvt_f16_f32 v120, v120
        v_mul_f32 v11, 0xbfb8aa3b, v121
        v_exp_f32 v11, v11
        v_add_f32 v11, 1.0, v11
        v_rcp_f32 v11, v11
        v_mul_f32 v121, v121, v11
        v_mul_f32 v121, v121, v125
        v_cvt_f16_f32 v121, v121
        v_mul_f32 v11, 0xbfb8aa3b, v122
        v_exp_f32 v11, v11
        v_add_f32 v11, 1.0, v11
        v_rcp_f32 v11, v11
        v_mul_f32 v122, v122, v11
        v_mul_f32 v122, v122, v126
        v_cvt_f16_f32 v122, v122
        v_mul_f32 v11, 0xbfb8aa3b, v123
        v_exp_f32 v11, v11
        v_add_f32 v11, 1.0, v11
        v_rcp_f32 v11, v11
        v_mul_f32 v123, v123, v11
        v_mul_f32 v123, v123, v127
        v_cvt_f16_f32 v123, v123
        // j, j + 2 in the first word and j + 1, j + 3 in the second: the slots 0, 2, 1, 3
        v_and_b32 v120, 0xffff, v120
        v_lshl_or_b32 v12, v122, 16, v120
        v_and_b32 v121, 0xffff, v121
        v_lshl_or_b32 v13, v123, 16, v121
        v_lshrrev_b32 v10, 4, v8
        v_mul_lo_u32 v10, s60, v10
        v_and_b32 v11, 15, v8
        v_lshl_add_u32 v10, v11, 4, v10
        v_lshrrev_b32 v11, 7, v9
        v_lshl_add_u32 v10, v11, 12, v10
        v_bfe_u32 v11, v9, 4, 3
        v_lshl_add_u32 v10, v11, 9, v10
        v_bfe_u32 v11, v9, 3, 1
        v_lshl_add_u32 v10, v11, 8, v10
        // the slot: the lane's eight values stored 0, 2, 1, 3, 4, 6, 5, 7
        v_bfe_u32 v11, v9, 2, 1
        v_lshl_add_u32 v10, v11, 3, v10
        v_and_b32 v11, 1, v9
        v_lshl_add_u32 v10, v11, 2, v10
        v_bfe_u32 v11, v9, 1, 1
        v_lshl_add_u32 v10, v11, 1, v10
        global_store_dwordx2 v10, v[12:13], s[46:47]
        s_mov_b32 exec_lo, s59
        v_add_nc_u32 v8, v201, v3
        v_add_nc_u32 v8, 32, v8
        v_cmp_gt_u32 vcc_lo, s45, v8
        s_and_b32 exec_lo, s59, vcc_lo
        // j: the tile's first pair, the lane's four from it
        v_lshrrev_b32 v9, 4, v200
        v_lshlrev_b32 v9, 3, v9
        v_lshl_add_u32 v9, v4, 2, v9
        v_mul_f32 v11, 0xbfb8aa3b, v128
        v_exp_f32 v11, v11
        v_add_f32 v11, 1.0, v11
        v_rcp_f32 v11, v11
        v_mul_f32 v128, v128, v11
        v_mul_f32 v128, v128, v132
        v_cvt_f16_f32 v128, v128
        v_mul_f32 v11, 0xbfb8aa3b, v129
        v_exp_f32 v11, v11
        v_add_f32 v11, 1.0, v11
        v_rcp_f32 v11, v11
        v_mul_f32 v129, v129, v11
        v_mul_f32 v129, v129, v133
        v_cvt_f16_f32 v129, v129
        v_mul_f32 v11, 0xbfb8aa3b, v130
        v_exp_f32 v11, v11
        v_add_f32 v11, 1.0, v11
        v_rcp_f32 v11, v11
        v_mul_f32 v130, v130, v11
        v_mul_f32 v130, v130, v134
        v_cvt_f16_f32 v130, v130
        v_mul_f32 v11, 0xbfb8aa3b, v131
        v_exp_f32 v11, v11
        v_add_f32 v11, 1.0, v11
        v_rcp_f32 v11, v11
        v_mul_f32 v131, v131, v11
        v_mul_f32 v131, v131, v135
        v_cvt_f16_f32 v131, v131
        // j, j + 2 in the first word and j + 1, j + 3 in the second: the slots 0, 2, 1, 3
        v_and_b32 v128, 0xffff, v128
        v_lshl_or_b32 v12, v130, 16, v128
        v_and_b32 v129, 0xffff, v129
        v_lshl_or_b32 v13, v131, 16, v129
        v_lshrrev_b32 v10, 4, v8
        v_mul_lo_u32 v10, s60, v10
        v_and_b32 v11, 15, v8
        v_lshl_add_u32 v10, v11, 4, v10
        v_lshrrev_b32 v11, 7, v9
        v_lshl_add_u32 v10, v11, 12, v10
        v_bfe_u32 v11, v9, 4, 3
        v_lshl_add_u32 v10, v11, 9, v10
        v_bfe_u32 v11, v9, 3, 1
        v_lshl_add_u32 v10, v11, 8, v10
        // the slot: the lane's eight values stored 0, 2, 1, 3, 4, 6, 5, 7
        v_bfe_u32 v11, v9, 2, 1
        v_lshl_add_u32 v10, v11, 3, v10
        v_and_b32 v11, 1, v9
        v_lshl_add_u32 v10, v11, 2, v10
        v_bfe_u32 v11, v9, 1, 1
        v_lshl_add_u32 v10, v11, 1, v10
        global_store_dwordx2 v10, v[12:13], s[46:47]
        s_mov_b32 exec_lo, s59
        v_add_nc_u32 v8, v201, v3
        v_add_nc_u32 v8, 48, v8
        v_cmp_gt_u32 vcc_lo, s45, v8
        s_and_b32 exec_lo, s59, vcc_lo
        // j: the tile's first pair, the lane's four from it
        v_lshrrev_b32 v9, 4, v200
        v_lshlrev_b32 v9, 3, v9
        v_lshl_add_u32 v9, v4, 2, v9
        v_mul_f32 v11, 0xbfb8aa3b, v136
        v_exp_f32 v11, v11
        v_add_f32 v11, 1.0, v11
        v_rcp_f32 v11, v11
        v_mul_f32 v136, v136, v11
        v_mul_f32 v136, v136, v140
        v_cvt_f16_f32 v136, v136
        v_mul_f32 v11, 0xbfb8aa3b, v137
        v_exp_f32 v11, v11
        v_add_f32 v11, 1.0, v11
        v_rcp_f32 v11, v11
        v_mul_f32 v137, v137, v11
        v_mul_f32 v137, v137, v141
        v_cvt_f16_f32 v137, v137
        v_mul_f32 v11, 0xbfb8aa3b, v138
        v_exp_f32 v11, v11
        v_add_f32 v11, 1.0, v11
        v_rcp_f32 v11, v11
        v_mul_f32 v138, v138, v11
        v_mul_f32 v138, v138, v142
        v_cvt_f16_f32 v138, v138
        v_mul_f32 v11, 0xbfb8aa3b, v139
        v_exp_f32 v11, v11
        v_add_f32 v11, 1.0, v11
        v_rcp_f32 v11, v11
        v_mul_f32 v139, v139, v11
        v_mul_f32 v139, v139, v143
        v_cvt_f16_f32 v139, v139
        // j, j + 2 in the first word and j + 1, j + 3 in the second: the slots 0, 2, 1, 3
        v_and_b32 v136, 0xffff, v136
        v_lshl_or_b32 v12, v138, 16, v136
        v_and_b32 v137, 0xffff, v137
        v_lshl_or_b32 v13, v139, 16, v137
        v_lshrrev_b32 v10, 4, v8
        v_mul_lo_u32 v10, s60, v10
        v_and_b32 v11, 15, v8
        v_lshl_add_u32 v10, v11, 4, v10
        v_lshrrev_b32 v11, 7, v9
        v_lshl_add_u32 v10, v11, 12, v10
        v_bfe_u32 v11, v9, 4, 3
        v_lshl_add_u32 v10, v11, 9, v10
        v_bfe_u32 v11, v9, 3, 1
        v_lshl_add_u32 v10, v11, 8, v10
        // the slot: the lane's eight values stored 0, 2, 1, 3, 4, 6, 5, 7
        v_bfe_u32 v11, v9, 2, 1
        v_lshl_add_u32 v10, v11, 3, v10
        v_and_b32 v11, 1, v9
        v_lshl_add_u32 v10, v11, 2, v10
        v_bfe_u32 v11, v9, 1, 1
        v_lshl_add_u32 v10, v11, 1, v10
        global_store_dwordx2 v10, v[12:13], s[46:47]
        s_mov_b32 exec_lo, s59
        v_add_nc_u32 v8, v201, v3
        v_add_nc_u32 v8, 64, v8
        v_cmp_gt_u32 vcc_lo, s45, v8
        s_and_b32 exec_lo, s59, vcc_lo
        // j: the tile's first pair, the lane's four from it
        v_lshrrev_b32 v9, 4, v200
        v_lshlrev_b32 v9, 3, v9
        v_lshl_add_u32 v9, v4, 2, v9
        v_mul_f32 v11, 0xbfb8aa3b, v144
        v_exp_f32 v11, v11
        v_add_f32 v11, 1.0, v11
        v_rcp_f32 v11, v11
        v_mul_f32 v144, v144, v11
        v_mul_f32 v144, v144, v148
        v_cvt_f16_f32 v144, v144
        v_mul_f32 v11, 0xbfb8aa3b, v145
        v_exp_f32 v11, v11
        v_add_f32 v11, 1.0, v11
        v_rcp_f32 v11, v11
        v_mul_f32 v145, v145, v11
        v_mul_f32 v145, v145, v149
        v_cvt_f16_f32 v145, v145
        v_mul_f32 v11, 0xbfb8aa3b, v146
        v_exp_f32 v11, v11
        v_add_f32 v11, 1.0, v11
        v_rcp_f32 v11, v11
        v_mul_f32 v146, v146, v11
        v_mul_f32 v146, v146, v150
        v_cvt_f16_f32 v146, v146
        v_mul_f32 v11, 0xbfb8aa3b, v147
        v_exp_f32 v11, v11
        v_add_f32 v11, 1.0, v11
        v_rcp_f32 v11, v11
        v_mul_f32 v147, v147, v11
        v_mul_f32 v147, v147, v151
        v_cvt_f16_f32 v147, v147
        // j, j + 2 in the first word and j + 1, j + 3 in the second: the slots 0, 2, 1, 3
        v_and_b32 v144, 0xffff, v144
        v_lshl_or_b32 v12, v146, 16, v144
        v_and_b32 v145, 0xffff, v145
        v_lshl_or_b32 v13, v147, 16, v145
        v_lshrrev_b32 v10, 4, v8
        v_mul_lo_u32 v10, s60, v10
        v_and_b32 v11, 15, v8
        v_lshl_add_u32 v10, v11, 4, v10
        v_lshrrev_b32 v11, 7, v9
        v_lshl_add_u32 v10, v11, 12, v10
        v_bfe_u32 v11, v9, 4, 3
        v_lshl_add_u32 v10, v11, 9, v10
        v_bfe_u32 v11, v9, 3, 1
        v_lshl_add_u32 v10, v11, 8, v10
        // the slot: the lane's eight values stored 0, 2, 1, 3, 4, 6, 5, 7
        v_bfe_u32 v11, v9, 2, 1
        v_lshl_add_u32 v10, v11, 3, v10
        v_and_b32 v11, 1, v9
        v_lshl_add_u32 v10, v11, 2, v10
        v_bfe_u32 v11, v9, 1, 1
        v_lshl_add_u32 v10, v11, 1, v10
        global_store_dwordx2 v10, v[12:13], s[46:47]
        s_mov_b32 exec_lo, s59
        v_add_nc_u32 v8, v201, v3
        v_add_nc_u32 v8, 80, v8
        v_cmp_gt_u32 vcc_lo, s45, v8
        s_and_b32 exec_lo, s59, vcc_lo
        // j: the tile's first pair, the lane's four from it
        v_lshrrev_b32 v9, 4, v200
        v_lshlrev_b32 v9, 3, v9
        v_lshl_add_u32 v9, v4, 2, v9
        v_mul_f32 v11, 0xbfb8aa3b, v152
        v_exp_f32 v11, v11
        v_add_f32 v11, 1.0, v11
        v_rcp_f32 v11, v11
        v_mul_f32 v152, v152, v11
        v_mul_f32 v152, v152, v156
        v_cvt_f16_f32 v152, v152
        v_mul_f32 v11, 0xbfb8aa3b, v153
        v_exp_f32 v11, v11
        v_add_f32 v11, 1.0, v11
        v_rcp_f32 v11, v11
        v_mul_f32 v153, v153, v11
        v_mul_f32 v153, v153, v157
        v_cvt_f16_f32 v153, v153
        v_mul_f32 v11, 0xbfb8aa3b, v154
        v_exp_f32 v11, v11
        v_add_f32 v11, 1.0, v11
        v_rcp_f32 v11, v11
        v_mul_f32 v154, v154, v11
        v_mul_f32 v154, v154, v158
        v_cvt_f16_f32 v154, v154
        v_mul_f32 v11, 0xbfb8aa3b, v155
        v_exp_f32 v11, v11
        v_add_f32 v11, 1.0, v11
        v_rcp_f32 v11, v11
        v_mul_f32 v155, v155, v11
        v_mul_f32 v155, v155, v159
        v_cvt_f16_f32 v155, v155
        // j, j + 2 in the first word and j + 1, j + 3 in the second: the slots 0, 2, 1, 3
        v_and_b32 v152, 0xffff, v152
        v_lshl_or_b32 v12, v154, 16, v152
        v_and_b32 v153, 0xffff, v153
        v_lshl_or_b32 v13, v155, 16, v153
        v_lshrrev_b32 v10, 4, v8
        v_mul_lo_u32 v10, s60, v10
        v_and_b32 v11, 15, v8
        v_lshl_add_u32 v10, v11, 4, v10
        v_lshrrev_b32 v11, 7, v9
        v_lshl_add_u32 v10, v11, 12, v10
        v_bfe_u32 v11, v9, 4, 3
        v_lshl_add_u32 v10, v11, 9, v10
        v_bfe_u32 v11, v9, 3, 1
        v_lshl_add_u32 v10, v11, 8, v10
        // the slot: the lane's eight values stored 0, 2, 1, 3, 4, 6, 5, 7
        v_bfe_u32 v11, v9, 2, 1
        v_lshl_add_u32 v10, v11, 3, v10
        v_and_b32 v11, 1, v9
        v_lshl_add_u32 v10, v11, 2, v10
        v_bfe_u32 v11, v9, 1, 1
        v_lshl_add_u32 v10, v11, 1, v10
        global_store_dwordx2 v10, v[12:13], s[46:47]
        s_mov_b32 exec_lo, s59
        v_add_nc_u32 v8, v201, v3
        v_add_nc_u32 v8, 96, v8
        v_cmp_gt_u32 vcc_lo, s45, v8
        s_and_b32 exec_lo, s59, vcc_lo
        // j: the tile's first pair, the lane's four from it
        v_lshrrev_b32 v9, 4, v200
        v_lshlrev_b32 v9, 3, v9
        v_lshl_add_u32 v9, v4, 2, v9
        v_mul_f32 v11, 0xbfb8aa3b, v160
        v_exp_f32 v11, v11
        v_add_f32 v11, 1.0, v11
        v_rcp_f32 v11, v11
        v_mul_f32 v160, v160, v11
        v_mul_f32 v160, v160, v164
        v_cvt_f16_f32 v160, v160
        v_mul_f32 v11, 0xbfb8aa3b, v161
        v_exp_f32 v11, v11
        v_add_f32 v11, 1.0, v11
        v_rcp_f32 v11, v11
        v_mul_f32 v161, v161, v11
        v_mul_f32 v161, v161, v165
        v_cvt_f16_f32 v161, v161
        v_mul_f32 v11, 0xbfb8aa3b, v162
        v_exp_f32 v11, v11
        v_add_f32 v11, 1.0, v11
        v_rcp_f32 v11, v11
        v_mul_f32 v162, v162, v11
        v_mul_f32 v162, v162, v166
        v_cvt_f16_f32 v162, v162
        v_mul_f32 v11, 0xbfb8aa3b, v163
        v_exp_f32 v11, v11
        v_add_f32 v11, 1.0, v11
        v_rcp_f32 v11, v11
        v_mul_f32 v163, v163, v11
        v_mul_f32 v163, v163, v167
        v_cvt_f16_f32 v163, v163
        // j, j + 2 in the first word and j + 1, j + 3 in the second: the slots 0, 2, 1, 3
        v_and_b32 v160, 0xffff, v160
        v_lshl_or_b32 v12, v162, 16, v160
        v_and_b32 v161, 0xffff, v161
        v_lshl_or_b32 v13, v163, 16, v161
        v_lshrrev_b32 v10, 4, v8
        v_mul_lo_u32 v10, s60, v10
        v_and_b32 v11, 15, v8
        v_lshl_add_u32 v10, v11, 4, v10
        v_lshrrev_b32 v11, 7, v9
        v_lshl_add_u32 v10, v11, 12, v10
        v_bfe_u32 v11, v9, 4, 3
        v_lshl_add_u32 v10, v11, 9, v10
        v_bfe_u32 v11, v9, 3, 1
        v_lshl_add_u32 v10, v11, 8, v10
        // the slot: the lane's eight values stored 0, 2, 1, 3, 4, 6, 5, 7
        v_bfe_u32 v11, v9, 2, 1
        v_lshl_add_u32 v10, v11, 3, v10
        v_and_b32 v11, 1, v9
        v_lshl_add_u32 v10, v11, 2, v10
        v_bfe_u32 v11, v9, 1, 1
        v_lshl_add_u32 v10, v11, 1, v10
        global_store_dwordx2 v10, v[12:13], s[46:47]
        s_mov_b32 exec_lo, s59
        v_add_nc_u32 v8, v201, v3
        v_add_nc_u32 v8, 112, v8
        v_cmp_gt_u32 vcc_lo, s45, v8
        s_and_b32 exec_lo, s59, vcc_lo
        // j: the tile's first pair, the lane's four from it
        v_lshrrev_b32 v9, 4, v200
        v_lshlrev_b32 v9, 3, v9
        v_lshl_add_u32 v9, v4, 2, v9
        v_mul_f32 v11, 0xbfb8aa3b, v168
        v_exp_f32 v11, v11
        v_add_f32 v11, 1.0, v11
        v_rcp_f32 v11, v11
        v_mul_f32 v168, v168, v11
        v_mul_f32 v168, v168, v172
        v_cvt_f16_f32 v168, v168
        v_mul_f32 v11, 0xbfb8aa3b, v169
        v_exp_f32 v11, v11
        v_add_f32 v11, 1.0, v11
        v_rcp_f32 v11, v11
        v_mul_f32 v169, v169, v11
        v_mul_f32 v169, v169, v173
        v_cvt_f16_f32 v169, v169
        v_mul_f32 v11, 0xbfb8aa3b, v170
        v_exp_f32 v11, v11
        v_add_f32 v11, 1.0, v11
        v_rcp_f32 v11, v11
        v_mul_f32 v170, v170, v11
        v_mul_f32 v170, v170, v174
        v_cvt_f16_f32 v170, v170
        v_mul_f32 v11, 0xbfb8aa3b, v171
        v_exp_f32 v11, v11
        v_add_f32 v11, 1.0, v11
        v_rcp_f32 v11, v11
        v_mul_f32 v171, v171, v11
        v_mul_f32 v171, v171, v175
        v_cvt_f16_f32 v171, v171
        // j, j + 2 in the first word and j + 1, j + 3 in the second: the slots 0, 2, 1, 3
        v_and_b32 v168, 0xffff, v168
        v_lshl_or_b32 v12, v170, 16, v168
        v_and_b32 v169, 0xffff, v169
        v_lshl_or_b32 v13, v171, 16, v169
        v_lshrrev_b32 v10, 4, v8
        v_mul_lo_u32 v10, s60, v10
        v_and_b32 v11, 15, v8
        v_lshl_add_u32 v10, v11, 4, v10
        v_lshrrev_b32 v11, 7, v9
        v_lshl_add_u32 v10, v11, 12, v10
        v_bfe_u32 v11, v9, 4, 3
        v_lshl_add_u32 v10, v11, 9, v10
        v_bfe_u32 v11, v9, 3, 1
        v_lshl_add_u32 v10, v11, 8, v10
        // the slot: the lane's eight values stored 0, 2, 1, 3, 4, 6, 5, 7
        v_bfe_u32 v11, v9, 2, 1
        v_lshl_add_u32 v10, v11, 3, v10
        v_and_b32 v11, 1, v9
        v_lshl_add_u32 v10, v11, 2, v10
        v_bfe_u32 v11, v9, 1, 1
        v_lshl_add_u32 v10, v11, 1, v10
        global_store_dwordx2 v10, v[12:13], s[46:47]
        s_mov_b32 exec_lo, s59
        s_branch .Lepilogue_done
.Lepilogue_rope:
        v_add_nc_u32 v13, 0, v200
        v_add_nc_u32 v8, v201, v3
        v_cmp_gt_u32 vcc_lo, s45, v8
        s_and_b32 exec_lo, s59, vcc_lo
        // the token's record: its rotation's position, its block list's word, the position it writes
        v_lshlrev_b32 v9, 4, v8
        global_load_dwordx4 v[16:19], v9, s[48:49]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshrrev_b32 v9, 4, v19
        v_add_nc_u32 v9, v17, v9
        v_lshlrev_b32 v9, 2, v9
        global_load_dword v12, v9, s[56:57]
        s_wait_loadcnt 0x0
        // the written position's row in a cache: its block's, then its place in it
        v_lshlrev_b32 v10, 4, v12
        v_and_b32 v9, 15, v19
        v_add_nc_u32 v10, v10, v9
        v_lshlrev_b32 v10, 9, v10
        v_cmp_gt_u32 vcc_lo, 2304, v13
        s_and_saveexec_b32 s61, vcc_lo
        s_cbranch_execz .Lepilogue_values0_0
        // i: the lane's first pair in its head
        v_bfe_u32 v11, v13, 4, 3
        v_lshlrev_b32 v11, 3, v11
        v_lshl_add_u32 v11, v4, 2, v11
        s_bitcmp1_b32 s44, 8
        s_cbranch_scc0 .Lepilogue_still0_0
        v_lshlrev_b32 v9, 9, v16
        v_lshl_add_u32 v9, v11, 2, v9
        global_load_dwordx4 v[20:23], v9, s[50:51]
        global_load_dwordx4 v[24:27], v9, s[50:51] offset:256
        s_wait_loadcnt 0x0
        v_mul_f32 v28, v112, v20
        v_fma_f32 v28, -v116, v24, v28
        v_mul_f32 v32, v116, v20
        v_fma_f32 v32, v112, v24, v32
        v_mul_f32 v29, v113, v21
        v_fma_f32 v29, -v117, v25, v29
        v_mul_f32 v33, v117, v21
        v_fma_f32 v33, v113, v25, v33
        v_mul_f32 v30, v114, v22
        v_fma_f32 v30, -v118, v26, v30
        v_mul_f32 v34, v118, v22
        v_fma_f32 v34, v114, v26, v34
        v_mul_f32 v31, v115, v23
        v_fma_f32 v31, -v119, v27, v31
        v_mul_f32 v35, v119, v23
        v_fma_f32 v35, v115, v27, v35
        v_mov_b32 v112, v28
        v_mov_b32 v116, v32
        v_mov_b32 v113, v29
        v_mov_b32 v117, v33
        v_mov_b32 v114, v30
        v_mov_b32 v118, v34
        v_mov_b32 v115, v31
        v_mov_b32 v119, v35
.Lepilogue_still0_0:
        v_cmp_gt_u32 vcc_lo, 2048, v13
        s_and_saveexec_b32 s62, vcc_lo
        s_cbranch_execz .Lepilogue_keys0_0
        // a query head: its rotated halves to the queries' row
        v_and_b32 v9, 0xffffff80, v13
        v_add_nc_u32 v9, v9, v11
        v_lshlrev_b32 v9, 2, v9
        v_lshl_add_u32 v9, v8, 13, v9
        global_store_dwordx4 v9, v[112:115], s[46:47]
        global_store_dwordx4 v9, v[116:119], s[46:47] offset:256
.Lepilogue_keys0_0:
        s_xor_b32 exec_lo, s62, exec_lo
        s_cbranch_execz .Lepilogue_keyed0_0
        // a key head: its rotated halves, half, to the cache row
        v_and_b32 v9, 0xffffff80, v13
        v_subrev_nc_u32 v9, 2048, v9
        v_add_nc_u32 v9, v9, v11
        v_lshl_add_u32 v9, v9, 1, v10
        v_cvt_f16_f32 v112, v112
        v_cvt_f16_f32 v113, v113
        v_cvt_f16_f32 v114, v114
        v_cvt_f16_f32 v115, v115
        v_cvt_f16_f32 v116, v116
        v_cvt_f16_f32 v117, v117
        v_cvt_f16_f32 v118, v118
        v_cvt_f16_f32 v119, v119
        v_and_b32 v112, 0xffff, v112
        v_lshl_or_b32 v36, v113, 16, v112
        v_and_b32 v114, 0xffff, v114
        v_lshl_or_b32 v37, v115, 16, v114
        v_and_b32 v116, 0xffff, v116
        v_lshl_or_b32 v38, v117, 16, v116
        v_and_b32 v118, 0xffff, v118
        v_lshl_or_b32 v39, v119, 16, v118
        global_store_dwordx2 v9, v[36:37], s[52:53]
        global_store_dwordx2 v9, v[38:39], s[52:53] offset:128
.Lepilogue_keyed0_0:
        s_mov_b32 exec_lo, s62
.Lepilogue_values0_0:
        s_xor_b32 exec_lo, s61, exec_lo
        s_cbranch_execz .Lepilogue_next0_0
        // a value row: its eight halves, as they lie, to the cache row
        v_subrev_nc_u32 v9, 2304, v13
        v_lshl_add_u32 v9, v4, 3, v9
        v_lshl_add_u32 v9, v9, 1, v10
        v_cvt_f16_f32 v112, v112
        v_cvt_f16_f32 v113, v113
        v_cvt_f16_f32 v114, v114
        v_cvt_f16_f32 v115, v115
        v_cvt_f16_f32 v116, v116
        v_cvt_f16_f32 v117, v117
        v_cvt_f16_f32 v118, v118
        v_cvt_f16_f32 v119, v119
        v_and_b32 v112, 0xffff, v112
        v_lshl_or_b32 v36, v113, 16, v112
        v_and_b32 v114, 0xffff, v114
        v_lshl_or_b32 v37, v115, 16, v114
        v_and_b32 v116, 0xffff, v116
        v_lshl_or_b32 v38, v117, 16, v116
        v_and_b32 v118, 0xffff, v118
        v_lshl_or_b32 v39, v119, 16, v118
        global_store_dwordx4 v9, v[36:39], s[54:55]
.Lepilogue_next0_0:
        s_mov_b32 exec_lo, s59
        v_add_nc_u32 v8, v201, v3
        v_add_nc_u32 v8, 16, v8
        v_cmp_gt_u32 vcc_lo, s45, v8
        s_and_b32 exec_lo, s59, vcc_lo
        // the token's record: its rotation's position, its block list's word, the position it writes
        v_lshlrev_b32 v9, 4, v8
        global_load_dwordx4 v[16:19], v9, s[48:49]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshrrev_b32 v9, 4, v19
        v_add_nc_u32 v9, v17, v9
        v_lshlrev_b32 v9, 2, v9
        global_load_dword v12, v9, s[56:57]
        s_wait_loadcnt 0x0
        // the written position's row in a cache: its block's, then its place in it
        v_lshlrev_b32 v10, 4, v12
        v_and_b32 v9, 15, v19
        v_add_nc_u32 v10, v10, v9
        v_lshlrev_b32 v10, 9, v10
        v_cmp_gt_u32 vcc_lo, 2304, v13
        s_and_saveexec_b32 s61, vcc_lo
        s_cbranch_execz .Lepilogue_values0_1
        // i: the lane's first pair in its head
        v_bfe_u32 v11, v13, 4, 3
        v_lshlrev_b32 v11, 3, v11
        v_lshl_add_u32 v11, v4, 2, v11
        s_bitcmp1_b32 s44, 8
        s_cbranch_scc0 .Lepilogue_still0_1
        v_lshlrev_b32 v9, 9, v16
        v_lshl_add_u32 v9, v11, 2, v9
        global_load_dwordx4 v[20:23], v9, s[50:51]
        global_load_dwordx4 v[24:27], v9, s[50:51] offset:256
        s_wait_loadcnt 0x0
        v_mul_f32 v28, v120, v20
        v_fma_f32 v28, -v124, v24, v28
        v_mul_f32 v32, v124, v20
        v_fma_f32 v32, v120, v24, v32
        v_mul_f32 v29, v121, v21
        v_fma_f32 v29, -v125, v25, v29
        v_mul_f32 v33, v125, v21
        v_fma_f32 v33, v121, v25, v33
        v_mul_f32 v30, v122, v22
        v_fma_f32 v30, -v126, v26, v30
        v_mul_f32 v34, v126, v22
        v_fma_f32 v34, v122, v26, v34
        v_mul_f32 v31, v123, v23
        v_fma_f32 v31, -v127, v27, v31
        v_mul_f32 v35, v127, v23
        v_fma_f32 v35, v123, v27, v35
        v_mov_b32 v120, v28
        v_mov_b32 v124, v32
        v_mov_b32 v121, v29
        v_mov_b32 v125, v33
        v_mov_b32 v122, v30
        v_mov_b32 v126, v34
        v_mov_b32 v123, v31
        v_mov_b32 v127, v35
.Lepilogue_still0_1:
        v_cmp_gt_u32 vcc_lo, 2048, v13
        s_and_saveexec_b32 s62, vcc_lo
        s_cbranch_execz .Lepilogue_keys0_1
        // a query head: its rotated halves to the queries' row
        v_and_b32 v9, 0xffffff80, v13
        v_add_nc_u32 v9, v9, v11
        v_lshlrev_b32 v9, 2, v9
        v_lshl_add_u32 v9, v8, 13, v9
        global_store_dwordx4 v9, v[120:123], s[46:47]
        global_store_dwordx4 v9, v[124:127], s[46:47] offset:256
.Lepilogue_keys0_1:
        s_xor_b32 exec_lo, s62, exec_lo
        s_cbranch_execz .Lepilogue_keyed0_1
        // a key head: its rotated halves, half, to the cache row
        v_and_b32 v9, 0xffffff80, v13
        v_subrev_nc_u32 v9, 2048, v9
        v_add_nc_u32 v9, v9, v11
        v_lshl_add_u32 v9, v9, 1, v10
        v_cvt_f16_f32 v120, v120
        v_cvt_f16_f32 v121, v121
        v_cvt_f16_f32 v122, v122
        v_cvt_f16_f32 v123, v123
        v_cvt_f16_f32 v124, v124
        v_cvt_f16_f32 v125, v125
        v_cvt_f16_f32 v126, v126
        v_cvt_f16_f32 v127, v127
        v_and_b32 v120, 0xffff, v120
        v_lshl_or_b32 v36, v121, 16, v120
        v_and_b32 v122, 0xffff, v122
        v_lshl_or_b32 v37, v123, 16, v122
        v_and_b32 v124, 0xffff, v124
        v_lshl_or_b32 v38, v125, 16, v124
        v_and_b32 v126, 0xffff, v126
        v_lshl_or_b32 v39, v127, 16, v126
        global_store_dwordx2 v9, v[36:37], s[52:53]
        global_store_dwordx2 v9, v[38:39], s[52:53] offset:128
.Lepilogue_keyed0_1:
        s_mov_b32 exec_lo, s62
.Lepilogue_values0_1:
        s_xor_b32 exec_lo, s61, exec_lo
        s_cbranch_execz .Lepilogue_next0_1
        // a value row: its eight halves, as they lie, to the cache row
        v_subrev_nc_u32 v9, 2304, v13
        v_lshl_add_u32 v9, v4, 3, v9
        v_lshl_add_u32 v9, v9, 1, v10
        v_cvt_f16_f32 v120, v120
        v_cvt_f16_f32 v121, v121
        v_cvt_f16_f32 v122, v122
        v_cvt_f16_f32 v123, v123
        v_cvt_f16_f32 v124, v124
        v_cvt_f16_f32 v125, v125
        v_cvt_f16_f32 v126, v126
        v_cvt_f16_f32 v127, v127
        v_and_b32 v120, 0xffff, v120
        v_lshl_or_b32 v36, v121, 16, v120
        v_and_b32 v122, 0xffff, v122
        v_lshl_or_b32 v37, v123, 16, v122
        v_and_b32 v124, 0xffff, v124
        v_lshl_or_b32 v38, v125, 16, v124
        v_and_b32 v126, 0xffff, v126
        v_lshl_or_b32 v39, v127, 16, v126
        global_store_dwordx4 v9, v[36:39], s[54:55]
.Lepilogue_next0_1:
        s_mov_b32 exec_lo, s59
        v_add_nc_u32 v8, v201, v3
        v_add_nc_u32 v8, 32, v8
        v_cmp_gt_u32 vcc_lo, s45, v8
        s_and_b32 exec_lo, s59, vcc_lo
        // the token's record: its rotation's position, its block list's word, the position it writes
        v_lshlrev_b32 v9, 4, v8
        global_load_dwordx4 v[16:19], v9, s[48:49]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshrrev_b32 v9, 4, v19
        v_add_nc_u32 v9, v17, v9
        v_lshlrev_b32 v9, 2, v9
        global_load_dword v12, v9, s[56:57]
        s_wait_loadcnt 0x0
        // the written position's row in a cache: its block's, then its place in it
        v_lshlrev_b32 v10, 4, v12
        v_and_b32 v9, 15, v19
        v_add_nc_u32 v10, v10, v9
        v_lshlrev_b32 v10, 9, v10
        v_cmp_gt_u32 vcc_lo, 2304, v13
        s_and_saveexec_b32 s61, vcc_lo
        s_cbranch_execz .Lepilogue_values0_2
        // i: the lane's first pair in its head
        v_bfe_u32 v11, v13, 4, 3
        v_lshlrev_b32 v11, 3, v11
        v_lshl_add_u32 v11, v4, 2, v11
        s_bitcmp1_b32 s44, 8
        s_cbranch_scc0 .Lepilogue_still0_2
        v_lshlrev_b32 v9, 9, v16
        v_lshl_add_u32 v9, v11, 2, v9
        global_load_dwordx4 v[20:23], v9, s[50:51]
        global_load_dwordx4 v[24:27], v9, s[50:51] offset:256
        s_wait_loadcnt 0x0
        v_mul_f32 v28, v128, v20
        v_fma_f32 v28, -v132, v24, v28
        v_mul_f32 v32, v132, v20
        v_fma_f32 v32, v128, v24, v32
        v_mul_f32 v29, v129, v21
        v_fma_f32 v29, -v133, v25, v29
        v_mul_f32 v33, v133, v21
        v_fma_f32 v33, v129, v25, v33
        v_mul_f32 v30, v130, v22
        v_fma_f32 v30, -v134, v26, v30
        v_mul_f32 v34, v134, v22
        v_fma_f32 v34, v130, v26, v34
        v_mul_f32 v31, v131, v23
        v_fma_f32 v31, -v135, v27, v31
        v_mul_f32 v35, v135, v23
        v_fma_f32 v35, v131, v27, v35
        v_mov_b32 v128, v28
        v_mov_b32 v132, v32
        v_mov_b32 v129, v29
        v_mov_b32 v133, v33
        v_mov_b32 v130, v30
        v_mov_b32 v134, v34
        v_mov_b32 v131, v31
        v_mov_b32 v135, v35
.Lepilogue_still0_2:
        v_cmp_gt_u32 vcc_lo, 2048, v13
        s_and_saveexec_b32 s62, vcc_lo
        s_cbranch_execz .Lepilogue_keys0_2
        // a query head: its rotated halves to the queries' row
        v_and_b32 v9, 0xffffff80, v13
        v_add_nc_u32 v9, v9, v11
        v_lshlrev_b32 v9, 2, v9
        v_lshl_add_u32 v9, v8, 13, v9
        global_store_dwordx4 v9, v[128:131], s[46:47]
        global_store_dwordx4 v9, v[132:135], s[46:47] offset:256
.Lepilogue_keys0_2:
        s_xor_b32 exec_lo, s62, exec_lo
        s_cbranch_execz .Lepilogue_keyed0_2
        // a key head: its rotated halves, half, to the cache row
        v_and_b32 v9, 0xffffff80, v13
        v_subrev_nc_u32 v9, 2048, v9
        v_add_nc_u32 v9, v9, v11
        v_lshl_add_u32 v9, v9, 1, v10
        v_cvt_f16_f32 v128, v128
        v_cvt_f16_f32 v129, v129
        v_cvt_f16_f32 v130, v130
        v_cvt_f16_f32 v131, v131
        v_cvt_f16_f32 v132, v132
        v_cvt_f16_f32 v133, v133
        v_cvt_f16_f32 v134, v134
        v_cvt_f16_f32 v135, v135
        v_and_b32 v128, 0xffff, v128
        v_lshl_or_b32 v36, v129, 16, v128
        v_and_b32 v130, 0xffff, v130
        v_lshl_or_b32 v37, v131, 16, v130
        v_and_b32 v132, 0xffff, v132
        v_lshl_or_b32 v38, v133, 16, v132
        v_and_b32 v134, 0xffff, v134
        v_lshl_or_b32 v39, v135, 16, v134
        global_store_dwordx2 v9, v[36:37], s[52:53]
        global_store_dwordx2 v9, v[38:39], s[52:53] offset:128
.Lepilogue_keyed0_2:
        s_mov_b32 exec_lo, s62
.Lepilogue_values0_2:
        s_xor_b32 exec_lo, s61, exec_lo
        s_cbranch_execz .Lepilogue_next0_2
        // a value row: its eight halves, as they lie, to the cache row
        v_subrev_nc_u32 v9, 2304, v13
        v_lshl_add_u32 v9, v4, 3, v9
        v_lshl_add_u32 v9, v9, 1, v10
        v_cvt_f16_f32 v128, v128
        v_cvt_f16_f32 v129, v129
        v_cvt_f16_f32 v130, v130
        v_cvt_f16_f32 v131, v131
        v_cvt_f16_f32 v132, v132
        v_cvt_f16_f32 v133, v133
        v_cvt_f16_f32 v134, v134
        v_cvt_f16_f32 v135, v135
        v_and_b32 v128, 0xffff, v128
        v_lshl_or_b32 v36, v129, 16, v128
        v_and_b32 v130, 0xffff, v130
        v_lshl_or_b32 v37, v131, 16, v130
        v_and_b32 v132, 0xffff, v132
        v_lshl_or_b32 v38, v133, 16, v132
        v_and_b32 v134, 0xffff, v134
        v_lshl_or_b32 v39, v135, 16, v134
        global_store_dwordx4 v9, v[36:39], s[54:55]
.Lepilogue_next0_2:
        s_mov_b32 exec_lo, s59
        v_add_nc_u32 v8, v201, v3
        v_add_nc_u32 v8, 48, v8
        v_cmp_gt_u32 vcc_lo, s45, v8
        s_and_b32 exec_lo, s59, vcc_lo
        // the token's record: its rotation's position, its block list's word, the position it writes
        v_lshlrev_b32 v9, 4, v8
        global_load_dwordx4 v[16:19], v9, s[48:49]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshrrev_b32 v9, 4, v19
        v_add_nc_u32 v9, v17, v9
        v_lshlrev_b32 v9, 2, v9
        global_load_dword v12, v9, s[56:57]
        s_wait_loadcnt 0x0
        // the written position's row in a cache: its block's, then its place in it
        v_lshlrev_b32 v10, 4, v12
        v_and_b32 v9, 15, v19
        v_add_nc_u32 v10, v10, v9
        v_lshlrev_b32 v10, 9, v10
        v_cmp_gt_u32 vcc_lo, 2304, v13
        s_and_saveexec_b32 s61, vcc_lo
        s_cbranch_execz .Lepilogue_values0_3
        // i: the lane's first pair in its head
        v_bfe_u32 v11, v13, 4, 3
        v_lshlrev_b32 v11, 3, v11
        v_lshl_add_u32 v11, v4, 2, v11
        s_bitcmp1_b32 s44, 8
        s_cbranch_scc0 .Lepilogue_still0_3
        v_lshlrev_b32 v9, 9, v16
        v_lshl_add_u32 v9, v11, 2, v9
        global_load_dwordx4 v[20:23], v9, s[50:51]
        global_load_dwordx4 v[24:27], v9, s[50:51] offset:256
        s_wait_loadcnt 0x0
        v_mul_f32 v28, v136, v20
        v_fma_f32 v28, -v140, v24, v28
        v_mul_f32 v32, v140, v20
        v_fma_f32 v32, v136, v24, v32
        v_mul_f32 v29, v137, v21
        v_fma_f32 v29, -v141, v25, v29
        v_mul_f32 v33, v141, v21
        v_fma_f32 v33, v137, v25, v33
        v_mul_f32 v30, v138, v22
        v_fma_f32 v30, -v142, v26, v30
        v_mul_f32 v34, v142, v22
        v_fma_f32 v34, v138, v26, v34
        v_mul_f32 v31, v139, v23
        v_fma_f32 v31, -v143, v27, v31
        v_mul_f32 v35, v143, v23
        v_fma_f32 v35, v139, v27, v35
        v_mov_b32 v136, v28
        v_mov_b32 v140, v32
        v_mov_b32 v137, v29
        v_mov_b32 v141, v33
        v_mov_b32 v138, v30
        v_mov_b32 v142, v34
        v_mov_b32 v139, v31
        v_mov_b32 v143, v35
.Lepilogue_still0_3:
        v_cmp_gt_u32 vcc_lo, 2048, v13
        s_and_saveexec_b32 s62, vcc_lo
        s_cbranch_execz .Lepilogue_keys0_3
        // a query head: its rotated halves to the queries' row
        v_and_b32 v9, 0xffffff80, v13
        v_add_nc_u32 v9, v9, v11
        v_lshlrev_b32 v9, 2, v9
        v_lshl_add_u32 v9, v8, 13, v9
        global_store_dwordx4 v9, v[136:139], s[46:47]
        global_store_dwordx4 v9, v[140:143], s[46:47] offset:256
.Lepilogue_keys0_3:
        s_xor_b32 exec_lo, s62, exec_lo
        s_cbranch_execz .Lepilogue_keyed0_3
        // a key head: its rotated halves, half, to the cache row
        v_and_b32 v9, 0xffffff80, v13
        v_subrev_nc_u32 v9, 2048, v9
        v_add_nc_u32 v9, v9, v11
        v_lshl_add_u32 v9, v9, 1, v10
        v_cvt_f16_f32 v136, v136
        v_cvt_f16_f32 v137, v137
        v_cvt_f16_f32 v138, v138
        v_cvt_f16_f32 v139, v139
        v_cvt_f16_f32 v140, v140
        v_cvt_f16_f32 v141, v141
        v_cvt_f16_f32 v142, v142
        v_cvt_f16_f32 v143, v143
        v_and_b32 v136, 0xffff, v136
        v_lshl_or_b32 v36, v137, 16, v136
        v_and_b32 v138, 0xffff, v138
        v_lshl_or_b32 v37, v139, 16, v138
        v_and_b32 v140, 0xffff, v140
        v_lshl_or_b32 v38, v141, 16, v140
        v_and_b32 v142, 0xffff, v142
        v_lshl_or_b32 v39, v143, 16, v142
        global_store_dwordx2 v9, v[36:37], s[52:53]
        global_store_dwordx2 v9, v[38:39], s[52:53] offset:128
.Lepilogue_keyed0_3:
        s_mov_b32 exec_lo, s62
.Lepilogue_values0_3:
        s_xor_b32 exec_lo, s61, exec_lo
        s_cbranch_execz .Lepilogue_next0_3
        // a value row: its eight halves, as they lie, to the cache row
        v_subrev_nc_u32 v9, 2304, v13
        v_lshl_add_u32 v9, v4, 3, v9
        v_lshl_add_u32 v9, v9, 1, v10
        v_cvt_f16_f32 v136, v136
        v_cvt_f16_f32 v137, v137
        v_cvt_f16_f32 v138, v138
        v_cvt_f16_f32 v139, v139
        v_cvt_f16_f32 v140, v140
        v_cvt_f16_f32 v141, v141
        v_cvt_f16_f32 v142, v142
        v_cvt_f16_f32 v143, v143
        v_and_b32 v136, 0xffff, v136
        v_lshl_or_b32 v36, v137, 16, v136
        v_and_b32 v138, 0xffff, v138
        v_lshl_or_b32 v37, v139, 16, v138
        v_and_b32 v140, 0xffff, v140
        v_lshl_or_b32 v38, v141, 16, v140
        v_and_b32 v142, 0xffff, v142
        v_lshl_or_b32 v39, v143, 16, v142
        global_store_dwordx4 v9, v[36:39], s[54:55]
.Lepilogue_next0_3:
        s_mov_b32 exec_lo, s59
        v_add_nc_u32 v8, v201, v3
        v_add_nc_u32 v8, 64, v8
        v_cmp_gt_u32 vcc_lo, s45, v8
        s_and_b32 exec_lo, s59, vcc_lo
        // the token's record: its rotation's position, its block list's word, the position it writes
        v_lshlrev_b32 v9, 4, v8
        global_load_dwordx4 v[16:19], v9, s[48:49]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshrrev_b32 v9, 4, v19
        v_add_nc_u32 v9, v17, v9
        v_lshlrev_b32 v9, 2, v9
        global_load_dword v12, v9, s[56:57]
        s_wait_loadcnt 0x0
        // the written position's row in a cache: its block's, then its place in it
        v_lshlrev_b32 v10, 4, v12
        v_and_b32 v9, 15, v19
        v_add_nc_u32 v10, v10, v9
        v_lshlrev_b32 v10, 9, v10
        v_cmp_gt_u32 vcc_lo, 2304, v13
        s_and_saveexec_b32 s61, vcc_lo
        s_cbranch_execz .Lepilogue_values0_4
        // i: the lane's first pair in its head
        v_bfe_u32 v11, v13, 4, 3
        v_lshlrev_b32 v11, 3, v11
        v_lshl_add_u32 v11, v4, 2, v11
        s_bitcmp1_b32 s44, 8
        s_cbranch_scc0 .Lepilogue_still0_4
        v_lshlrev_b32 v9, 9, v16
        v_lshl_add_u32 v9, v11, 2, v9
        global_load_dwordx4 v[20:23], v9, s[50:51]
        global_load_dwordx4 v[24:27], v9, s[50:51] offset:256
        s_wait_loadcnt 0x0
        v_mul_f32 v28, v144, v20
        v_fma_f32 v28, -v148, v24, v28
        v_mul_f32 v32, v148, v20
        v_fma_f32 v32, v144, v24, v32
        v_mul_f32 v29, v145, v21
        v_fma_f32 v29, -v149, v25, v29
        v_mul_f32 v33, v149, v21
        v_fma_f32 v33, v145, v25, v33
        v_mul_f32 v30, v146, v22
        v_fma_f32 v30, -v150, v26, v30
        v_mul_f32 v34, v150, v22
        v_fma_f32 v34, v146, v26, v34
        v_mul_f32 v31, v147, v23
        v_fma_f32 v31, -v151, v27, v31
        v_mul_f32 v35, v151, v23
        v_fma_f32 v35, v147, v27, v35
        v_mov_b32 v144, v28
        v_mov_b32 v148, v32
        v_mov_b32 v145, v29
        v_mov_b32 v149, v33
        v_mov_b32 v146, v30
        v_mov_b32 v150, v34
        v_mov_b32 v147, v31
        v_mov_b32 v151, v35
.Lepilogue_still0_4:
        v_cmp_gt_u32 vcc_lo, 2048, v13
        s_and_saveexec_b32 s62, vcc_lo
        s_cbranch_execz .Lepilogue_keys0_4
        // a query head: its rotated halves to the queries' row
        v_and_b32 v9, 0xffffff80, v13
        v_add_nc_u32 v9, v9, v11
        v_lshlrev_b32 v9, 2, v9
        v_lshl_add_u32 v9, v8, 13, v9
        global_store_dwordx4 v9, v[144:147], s[46:47]
        global_store_dwordx4 v9, v[148:151], s[46:47] offset:256
.Lepilogue_keys0_4:
        s_xor_b32 exec_lo, s62, exec_lo
        s_cbranch_execz .Lepilogue_keyed0_4
        // a key head: its rotated halves, half, to the cache row
        v_and_b32 v9, 0xffffff80, v13
        v_subrev_nc_u32 v9, 2048, v9
        v_add_nc_u32 v9, v9, v11
        v_lshl_add_u32 v9, v9, 1, v10
        v_cvt_f16_f32 v144, v144
        v_cvt_f16_f32 v145, v145
        v_cvt_f16_f32 v146, v146
        v_cvt_f16_f32 v147, v147
        v_cvt_f16_f32 v148, v148
        v_cvt_f16_f32 v149, v149
        v_cvt_f16_f32 v150, v150
        v_cvt_f16_f32 v151, v151
        v_and_b32 v144, 0xffff, v144
        v_lshl_or_b32 v36, v145, 16, v144
        v_and_b32 v146, 0xffff, v146
        v_lshl_or_b32 v37, v147, 16, v146
        v_and_b32 v148, 0xffff, v148
        v_lshl_or_b32 v38, v149, 16, v148
        v_and_b32 v150, 0xffff, v150
        v_lshl_or_b32 v39, v151, 16, v150
        global_store_dwordx2 v9, v[36:37], s[52:53]
        global_store_dwordx2 v9, v[38:39], s[52:53] offset:128
.Lepilogue_keyed0_4:
        s_mov_b32 exec_lo, s62
.Lepilogue_values0_4:
        s_xor_b32 exec_lo, s61, exec_lo
        s_cbranch_execz .Lepilogue_next0_4
        // a value row: its eight halves, as they lie, to the cache row
        v_subrev_nc_u32 v9, 2304, v13
        v_lshl_add_u32 v9, v4, 3, v9
        v_lshl_add_u32 v9, v9, 1, v10
        v_cvt_f16_f32 v144, v144
        v_cvt_f16_f32 v145, v145
        v_cvt_f16_f32 v146, v146
        v_cvt_f16_f32 v147, v147
        v_cvt_f16_f32 v148, v148
        v_cvt_f16_f32 v149, v149
        v_cvt_f16_f32 v150, v150
        v_cvt_f16_f32 v151, v151
        v_and_b32 v144, 0xffff, v144
        v_lshl_or_b32 v36, v145, 16, v144
        v_and_b32 v146, 0xffff, v146
        v_lshl_or_b32 v37, v147, 16, v146
        v_and_b32 v148, 0xffff, v148
        v_lshl_or_b32 v38, v149, 16, v148
        v_and_b32 v150, 0xffff, v150
        v_lshl_or_b32 v39, v151, 16, v150
        global_store_dwordx4 v9, v[36:39], s[54:55]
.Lepilogue_next0_4:
        s_mov_b32 exec_lo, s59
        v_add_nc_u32 v8, v201, v3
        v_add_nc_u32 v8, 80, v8
        v_cmp_gt_u32 vcc_lo, s45, v8
        s_and_b32 exec_lo, s59, vcc_lo
        // the token's record: its rotation's position, its block list's word, the position it writes
        v_lshlrev_b32 v9, 4, v8
        global_load_dwordx4 v[16:19], v9, s[48:49]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshrrev_b32 v9, 4, v19
        v_add_nc_u32 v9, v17, v9
        v_lshlrev_b32 v9, 2, v9
        global_load_dword v12, v9, s[56:57]
        s_wait_loadcnt 0x0
        // the written position's row in a cache: its block's, then its place in it
        v_lshlrev_b32 v10, 4, v12
        v_and_b32 v9, 15, v19
        v_add_nc_u32 v10, v10, v9
        v_lshlrev_b32 v10, 9, v10
        v_cmp_gt_u32 vcc_lo, 2304, v13
        s_and_saveexec_b32 s61, vcc_lo
        s_cbranch_execz .Lepilogue_values0_5
        // i: the lane's first pair in its head
        v_bfe_u32 v11, v13, 4, 3
        v_lshlrev_b32 v11, 3, v11
        v_lshl_add_u32 v11, v4, 2, v11
        s_bitcmp1_b32 s44, 8
        s_cbranch_scc0 .Lepilogue_still0_5
        v_lshlrev_b32 v9, 9, v16
        v_lshl_add_u32 v9, v11, 2, v9
        global_load_dwordx4 v[20:23], v9, s[50:51]
        global_load_dwordx4 v[24:27], v9, s[50:51] offset:256
        s_wait_loadcnt 0x0
        v_mul_f32 v28, v152, v20
        v_fma_f32 v28, -v156, v24, v28
        v_mul_f32 v32, v156, v20
        v_fma_f32 v32, v152, v24, v32
        v_mul_f32 v29, v153, v21
        v_fma_f32 v29, -v157, v25, v29
        v_mul_f32 v33, v157, v21
        v_fma_f32 v33, v153, v25, v33
        v_mul_f32 v30, v154, v22
        v_fma_f32 v30, -v158, v26, v30
        v_mul_f32 v34, v158, v22
        v_fma_f32 v34, v154, v26, v34
        v_mul_f32 v31, v155, v23
        v_fma_f32 v31, -v159, v27, v31
        v_mul_f32 v35, v159, v23
        v_fma_f32 v35, v155, v27, v35
        v_mov_b32 v152, v28
        v_mov_b32 v156, v32
        v_mov_b32 v153, v29
        v_mov_b32 v157, v33
        v_mov_b32 v154, v30
        v_mov_b32 v158, v34
        v_mov_b32 v155, v31
        v_mov_b32 v159, v35
.Lepilogue_still0_5:
        v_cmp_gt_u32 vcc_lo, 2048, v13
        s_and_saveexec_b32 s62, vcc_lo
        s_cbranch_execz .Lepilogue_keys0_5
        // a query head: its rotated halves to the queries' row
        v_and_b32 v9, 0xffffff80, v13
        v_add_nc_u32 v9, v9, v11
        v_lshlrev_b32 v9, 2, v9
        v_lshl_add_u32 v9, v8, 13, v9
        global_store_dwordx4 v9, v[152:155], s[46:47]
        global_store_dwordx4 v9, v[156:159], s[46:47] offset:256
.Lepilogue_keys0_5:
        s_xor_b32 exec_lo, s62, exec_lo
        s_cbranch_execz .Lepilogue_keyed0_5
        // a key head: its rotated halves, half, to the cache row
        v_and_b32 v9, 0xffffff80, v13
        v_subrev_nc_u32 v9, 2048, v9
        v_add_nc_u32 v9, v9, v11
        v_lshl_add_u32 v9, v9, 1, v10
        v_cvt_f16_f32 v152, v152
        v_cvt_f16_f32 v153, v153
        v_cvt_f16_f32 v154, v154
        v_cvt_f16_f32 v155, v155
        v_cvt_f16_f32 v156, v156
        v_cvt_f16_f32 v157, v157
        v_cvt_f16_f32 v158, v158
        v_cvt_f16_f32 v159, v159
        v_and_b32 v152, 0xffff, v152
        v_lshl_or_b32 v36, v153, 16, v152
        v_and_b32 v154, 0xffff, v154
        v_lshl_or_b32 v37, v155, 16, v154
        v_and_b32 v156, 0xffff, v156
        v_lshl_or_b32 v38, v157, 16, v156
        v_and_b32 v158, 0xffff, v158
        v_lshl_or_b32 v39, v159, 16, v158
        global_store_dwordx2 v9, v[36:37], s[52:53]
        global_store_dwordx2 v9, v[38:39], s[52:53] offset:128
.Lepilogue_keyed0_5:
        s_mov_b32 exec_lo, s62
.Lepilogue_values0_5:
        s_xor_b32 exec_lo, s61, exec_lo
        s_cbranch_execz .Lepilogue_next0_5
        // a value row: its eight halves, as they lie, to the cache row
        v_subrev_nc_u32 v9, 2304, v13
        v_lshl_add_u32 v9, v4, 3, v9
        v_lshl_add_u32 v9, v9, 1, v10
        v_cvt_f16_f32 v152, v152
        v_cvt_f16_f32 v153, v153
        v_cvt_f16_f32 v154, v154
        v_cvt_f16_f32 v155, v155
        v_cvt_f16_f32 v156, v156
        v_cvt_f16_f32 v157, v157
        v_cvt_f16_f32 v158, v158
        v_cvt_f16_f32 v159, v159
        v_and_b32 v152, 0xffff, v152
        v_lshl_or_b32 v36, v153, 16, v152
        v_and_b32 v154, 0xffff, v154
        v_lshl_or_b32 v37, v155, 16, v154
        v_and_b32 v156, 0xffff, v156
        v_lshl_or_b32 v38, v157, 16, v156
        v_and_b32 v158, 0xffff, v158
        v_lshl_or_b32 v39, v159, 16, v158
        global_store_dwordx4 v9, v[36:39], s[54:55]
.Lepilogue_next0_5:
        s_mov_b32 exec_lo, s59
        v_add_nc_u32 v8, v201, v3
        v_add_nc_u32 v8, 96, v8
        v_cmp_gt_u32 vcc_lo, s45, v8
        s_and_b32 exec_lo, s59, vcc_lo
        // the token's record: its rotation's position, its block list's word, the position it writes
        v_lshlrev_b32 v9, 4, v8
        global_load_dwordx4 v[16:19], v9, s[48:49]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshrrev_b32 v9, 4, v19
        v_add_nc_u32 v9, v17, v9
        v_lshlrev_b32 v9, 2, v9
        global_load_dword v12, v9, s[56:57]
        s_wait_loadcnt 0x0
        // the written position's row in a cache: its block's, then its place in it
        v_lshlrev_b32 v10, 4, v12
        v_and_b32 v9, 15, v19
        v_add_nc_u32 v10, v10, v9
        v_lshlrev_b32 v10, 9, v10
        v_cmp_gt_u32 vcc_lo, 2304, v13
        s_and_saveexec_b32 s61, vcc_lo
        s_cbranch_execz .Lepilogue_values0_6
        // i: the lane's first pair in its head
        v_bfe_u32 v11, v13, 4, 3
        v_lshlrev_b32 v11, 3, v11
        v_lshl_add_u32 v11, v4, 2, v11
        s_bitcmp1_b32 s44, 8
        s_cbranch_scc0 .Lepilogue_still0_6
        v_lshlrev_b32 v9, 9, v16
        v_lshl_add_u32 v9, v11, 2, v9
        global_load_dwordx4 v[20:23], v9, s[50:51]
        global_load_dwordx4 v[24:27], v9, s[50:51] offset:256
        s_wait_loadcnt 0x0
        v_mul_f32 v28, v160, v20
        v_fma_f32 v28, -v164, v24, v28
        v_mul_f32 v32, v164, v20
        v_fma_f32 v32, v160, v24, v32
        v_mul_f32 v29, v161, v21
        v_fma_f32 v29, -v165, v25, v29
        v_mul_f32 v33, v165, v21
        v_fma_f32 v33, v161, v25, v33
        v_mul_f32 v30, v162, v22
        v_fma_f32 v30, -v166, v26, v30
        v_mul_f32 v34, v166, v22
        v_fma_f32 v34, v162, v26, v34
        v_mul_f32 v31, v163, v23
        v_fma_f32 v31, -v167, v27, v31
        v_mul_f32 v35, v167, v23
        v_fma_f32 v35, v163, v27, v35
        v_mov_b32 v160, v28
        v_mov_b32 v164, v32
        v_mov_b32 v161, v29
        v_mov_b32 v165, v33
        v_mov_b32 v162, v30
        v_mov_b32 v166, v34
        v_mov_b32 v163, v31
        v_mov_b32 v167, v35
.Lepilogue_still0_6:
        v_cmp_gt_u32 vcc_lo, 2048, v13
        s_and_saveexec_b32 s62, vcc_lo
        s_cbranch_execz .Lepilogue_keys0_6
        // a query head: its rotated halves to the queries' row
        v_and_b32 v9, 0xffffff80, v13
        v_add_nc_u32 v9, v9, v11
        v_lshlrev_b32 v9, 2, v9
        v_lshl_add_u32 v9, v8, 13, v9
        global_store_dwordx4 v9, v[160:163], s[46:47]
        global_store_dwordx4 v9, v[164:167], s[46:47] offset:256
.Lepilogue_keys0_6:
        s_xor_b32 exec_lo, s62, exec_lo
        s_cbranch_execz .Lepilogue_keyed0_6
        // a key head: its rotated halves, half, to the cache row
        v_and_b32 v9, 0xffffff80, v13
        v_subrev_nc_u32 v9, 2048, v9
        v_add_nc_u32 v9, v9, v11
        v_lshl_add_u32 v9, v9, 1, v10
        v_cvt_f16_f32 v160, v160
        v_cvt_f16_f32 v161, v161
        v_cvt_f16_f32 v162, v162
        v_cvt_f16_f32 v163, v163
        v_cvt_f16_f32 v164, v164
        v_cvt_f16_f32 v165, v165
        v_cvt_f16_f32 v166, v166
        v_cvt_f16_f32 v167, v167
        v_and_b32 v160, 0xffff, v160
        v_lshl_or_b32 v36, v161, 16, v160
        v_and_b32 v162, 0xffff, v162
        v_lshl_or_b32 v37, v163, 16, v162
        v_and_b32 v164, 0xffff, v164
        v_lshl_or_b32 v38, v165, 16, v164
        v_and_b32 v166, 0xffff, v166
        v_lshl_or_b32 v39, v167, 16, v166
        global_store_dwordx2 v9, v[36:37], s[52:53]
        global_store_dwordx2 v9, v[38:39], s[52:53] offset:128
.Lepilogue_keyed0_6:
        s_mov_b32 exec_lo, s62
.Lepilogue_values0_6:
        s_xor_b32 exec_lo, s61, exec_lo
        s_cbranch_execz .Lepilogue_next0_6
        // a value row: its eight halves, as they lie, to the cache row
        v_subrev_nc_u32 v9, 2304, v13
        v_lshl_add_u32 v9, v4, 3, v9
        v_lshl_add_u32 v9, v9, 1, v10
        v_cvt_f16_f32 v160, v160
        v_cvt_f16_f32 v161, v161
        v_cvt_f16_f32 v162, v162
        v_cvt_f16_f32 v163, v163
        v_cvt_f16_f32 v164, v164
        v_cvt_f16_f32 v165, v165
        v_cvt_f16_f32 v166, v166
        v_cvt_f16_f32 v167, v167
        v_and_b32 v160, 0xffff, v160
        v_lshl_or_b32 v36, v161, 16, v160
        v_and_b32 v162, 0xffff, v162
        v_lshl_or_b32 v37, v163, 16, v162
        v_and_b32 v164, 0xffff, v164
        v_lshl_or_b32 v38, v165, 16, v164
        v_and_b32 v166, 0xffff, v166
        v_lshl_or_b32 v39, v167, 16, v166
        global_store_dwordx4 v9, v[36:39], s[54:55]
.Lepilogue_next0_6:
        s_mov_b32 exec_lo, s59
        v_add_nc_u32 v8, v201, v3
        v_add_nc_u32 v8, 112, v8
        v_cmp_gt_u32 vcc_lo, s45, v8
        s_and_b32 exec_lo, s59, vcc_lo
        // the token's record: its rotation's position, its block list's word, the position it writes
        v_lshlrev_b32 v9, 4, v8
        global_load_dwordx4 v[16:19], v9, s[48:49]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshrrev_b32 v9, 4, v19
        v_add_nc_u32 v9, v17, v9
        v_lshlrev_b32 v9, 2, v9
        global_load_dword v12, v9, s[56:57]
        s_wait_loadcnt 0x0
        // the written position's row in a cache: its block's, then its place in it
        v_lshlrev_b32 v10, 4, v12
        v_and_b32 v9, 15, v19
        v_add_nc_u32 v10, v10, v9
        v_lshlrev_b32 v10, 9, v10
        v_cmp_gt_u32 vcc_lo, 2304, v13
        s_and_saveexec_b32 s61, vcc_lo
        s_cbranch_execz .Lepilogue_values0_7
        // i: the lane's first pair in its head
        v_bfe_u32 v11, v13, 4, 3
        v_lshlrev_b32 v11, 3, v11
        v_lshl_add_u32 v11, v4, 2, v11
        s_bitcmp1_b32 s44, 8
        s_cbranch_scc0 .Lepilogue_still0_7
        v_lshlrev_b32 v9, 9, v16
        v_lshl_add_u32 v9, v11, 2, v9
        global_load_dwordx4 v[20:23], v9, s[50:51]
        global_load_dwordx4 v[24:27], v9, s[50:51] offset:256
        s_wait_loadcnt 0x0
        v_mul_f32 v28, v168, v20
        v_fma_f32 v28, -v172, v24, v28
        v_mul_f32 v32, v172, v20
        v_fma_f32 v32, v168, v24, v32
        v_mul_f32 v29, v169, v21
        v_fma_f32 v29, -v173, v25, v29
        v_mul_f32 v33, v173, v21
        v_fma_f32 v33, v169, v25, v33
        v_mul_f32 v30, v170, v22
        v_fma_f32 v30, -v174, v26, v30
        v_mul_f32 v34, v174, v22
        v_fma_f32 v34, v170, v26, v34
        v_mul_f32 v31, v171, v23
        v_fma_f32 v31, -v175, v27, v31
        v_mul_f32 v35, v175, v23
        v_fma_f32 v35, v171, v27, v35
        v_mov_b32 v168, v28
        v_mov_b32 v172, v32
        v_mov_b32 v169, v29
        v_mov_b32 v173, v33
        v_mov_b32 v170, v30
        v_mov_b32 v174, v34
        v_mov_b32 v171, v31
        v_mov_b32 v175, v35
.Lepilogue_still0_7:
        v_cmp_gt_u32 vcc_lo, 2048, v13
        s_and_saveexec_b32 s62, vcc_lo
        s_cbranch_execz .Lepilogue_keys0_7
        // a query head: its rotated halves to the queries' row
        v_and_b32 v9, 0xffffff80, v13
        v_add_nc_u32 v9, v9, v11
        v_lshlrev_b32 v9, 2, v9
        v_lshl_add_u32 v9, v8, 13, v9
        global_store_dwordx4 v9, v[168:171], s[46:47]
        global_store_dwordx4 v9, v[172:175], s[46:47] offset:256
.Lepilogue_keys0_7:
        s_xor_b32 exec_lo, s62, exec_lo
        s_cbranch_execz .Lepilogue_keyed0_7
        // a key head: its rotated halves, half, to the cache row
        v_and_b32 v9, 0xffffff80, v13
        v_subrev_nc_u32 v9, 2048, v9
        v_add_nc_u32 v9, v9, v11
        v_lshl_add_u32 v9, v9, 1, v10
        v_cvt_f16_f32 v168, v168
        v_cvt_f16_f32 v169, v169
        v_cvt_f16_f32 v170, v170
        v_cvt_f16_f32 v171, v171
        v_cvt_f16_f32 v172, v172
        v_cvt_f16_f32 v173, v173
        v_cvt_f16_f32 v174, v174
        v_cvt_f16_f32 v175, v175
        v_and_b32 v168, 0xffff, v168
        v_lshl_or_b32 v36, v169, 16, v168
        v_and_b32 v170, 0xffff, v170
        v_lshl_or_b32 v37, v171, 16, v170
        v_and_b32 v172, 0xffff, v172
        v_lshl_or_b32 v38, v173, 16, v172
        v_and_b32 v174, 0xffff, v174
        v_lshl_or_b32 v39, v175, 16, v174
        global_store_dwordx2 v9, v[36:37], s[52:53]
        global_store_dwordx2 v9, v[38:39], s[52:53] offset:128
.Lepilogue_keyed0_7:
        s_mov_b32 exec_lo, s62
.Lepilogue_values0_7:
        s_xor_b32 exec_lo, s61, exec_lo
        s_cbranch_execz .Lepilogue_next0_7
        // a value row: its eight halves, as they lie, to the cache row
        v_subrev_nc_u32 v9, 2304, v13
        v_lshl_add_u32 v9, v4, 3, v9
        v_lshl_add_u32 v9, v9, 1, v10
        v_cvt_f16_f32 v168, v168
        v_cvt_f16_f32 v169, v169
        v_cvt_f16_f32 v170, v170
        v_cvt_f16_f32 v171, v171
        v_cvt_f16_f32 v172, v172
        v_cvt_f16_f32 v173, v173
        v_cvt_f16_f32 v174, v174
        v_cvt_f16_f32 v175, v175
        v_and_b32 v168, 0xffff, v168
        v_lshl_or_b32 v36, v169, 16, v168
        v_and_b32 v170, 0xffff, v170
        v_lshl_or_b32 v37, v171, 16, v170
        v_and_b32 v172, 0xffff, v172
        v_lshl_or_b32 v38, v173, 16, v172
        v_and_b32 v174, 0xffff, v174
        v_lshl_or_b32 v39, v175, 16, v174
        global_store_dwordx4 v9, v[36:39], s[54:55]
.Lepilogue_next0_7:
        s_mov_b32 exec_lo, s59
.Lepilogue_done:
        s_mov_b32 exec_lo, s59
        s_branch .Lepilogue_end
.Lrows_out:
        // the result, token major
        v_lshlrev_b32 v204, 3, v4
        v_add_u32 v202, v201, v3
        v_mul_lo_u32 v202, s11, v202
        v_add_u32 v203, v200, v204
        v_add_u32 v202, v203, v202
        v_lshlrev_b32 v202, 2, v202
        global_store_dwordx4 v202, v[112:115], s[4:5]
        global_store_dwordx4 v202, v[116:119], s[4:5] offset:16
        v_add_u32 v202, v201, v3
        v_add_u32 v202, 16, v202
        v_mul_lo_u32 v202, s11, v202
        v_add_u32 v203, v200, v204
        v_add_u32 v202, v203, v202
        v_lshlrev_b32 v202, 2, v202
        global_store_dwordx4 v202, v[120:123], s[4:5]
        global_store_dwordx4 v202, v[124:127], s[4:5] offset:16
        v_add_u32 v202, v201, v3
        v_add_u32 v202, 32, v202
        v_mul_lo_u32 v202, s11, v202
        v_add_u32 v203, v200, v204
        v_add_u32 v202, v203, v202
        v_lshlrev_b32 v202, 2, v202
        global_store_dwordx4 v202, v[128:131], s[4:5]
        global_store_dwordx4 v202, v[132:135], s[4:5] offset:16
        v_add_u32 v202, v201, v3
        v_add_u32 v202, 48, v202
        v_mul_lo_u32 v202, s11, v202
        v_add_u32 v203, v200, v204
        v_add_u32 v202, v203, v202
        v_lshlrev_b32 v202, 2, v202
        global_store_dwordx4 v202, v[136:139], s[4:5]
        global_store_dwordx4 v202, v[140:143], s[4:5] offset:16
        v_add_u32 v202, v201, v3
        v_add_u32 v202, 64, v202
        v_mul_lo_u32 v202, s11, v202
        v_add_u32 v203, v200, v204
        v_add_u32 v202, v203, v202
        v_lshlrev_b32 v202, 2, v202
        global_store_dwordx4 v202, v[144:147], s[4:5]
        global_store_dwordx4 v202, v[148:151], s[4:5] offset:16
        v_add_u32 v202, v201, v3
        v_add_u32 v202, 80, v202
        v_mul_lo_u32 v202, s11, v202
        v_add_u32 v203, v200, v204
        v_add_u32 v202, v203, v202
        v_lshlrev_b32 v202, 2, v202
        global_store_dwordx4 v202, v[152:155], s[4:5]
        global_store_dwordx4 v202, v[156:159], s[4:5] offset:16
        v_add_u32 v202, v201, v3
        v_add_u32 v202, 96, v202
        v_mul_lo_u32 v202, s11, v202
        v_add_u32 v203, v200, v204
        v_add_u32 v202, v203, v202
        v_lshlrev_b32 v202, 2, v202
        global_store_dwordx4 v202, v[160:163], s[4:5]
        global_store_dwordx4 v202, v[164:167], s[4:5] offset:16
        v_add_u32 v202, v201, v3
        v_add_u32 v202, 112, v202
        v_mul_lo_u32 v202, s11, v202
        v_add_u32 v203, v200, v204
        v_add_u32 v202, v203, v202
        v_lshlrev_b32 v202, 2, v202
        global_store_dwordx4 v202, v[168:171], s[4:5]
        global_store_dwordx4 v202, v[172:175], s[4:5] offset:16
        // **the same rows into the mirror** (the pair scaling series of 2026-12-12), the tile's tokens below the
        // mirror's (the pass's real rows), as f32 rows or, under the BF16 exchange, two bytes a value at half the offset
        s_mov_b32 s36, exec_lo
        s_cmp_eq_u64 s[34:35], 0
        s_cbranch_scc1 .Lnomirror
        s_bitcmp1_b32 s33, 31
        s_cbranch_scc1 .Lmirrorbf16
        s_mov_b32 exec_lo, s36
        v_add_u32 v202, v201, v3
        v_cmp_gt_u32 vcc_lo, s33, v202
        s_and_b32 exec_lo, s36, vcc_lo
        v_mul_lo_u32 v202, s11, v202
        v_add_u32 v203, v200, v204
        v_add_u32 v202, v203, v202
        v_lshlrev_b32 v202, 2, v202
        global_store_dwordx4 v202, v[112:115], s[34:35]
        global_store_dwordx4 v202, v[116:119], s[34:35] offset:16
        s_mov_b32 exec_lo, s36
        v_add_u32 v202, v201, v3
        v_add_u32 v202, 16, v202
        v_cmp_gt_u32 vcc_lo, s33, v202
        s_and_b32 exec_lo, s36, vcc_lo
        v_mul_lo_u32 v202, s11, v202
        v_add_u32 v203, v200, v204
        v_add_u32 v202, v203, v202
        v_lshlrev_b32 v202, 2, v202
        global_store_dwordx4 v202, v[120:123], s[34:35]
        global_store_dwordx4 v202, v[124:127], s[34:35] offset:16
        s_mov_b32 exec_lo, s36
        v_add_u32 v202, v201, v3
        v_add_u32 v202, 32, v202
        v_cmp_gt_u32 vcc_lo, s33, v202
        s_and_b32 exec_lo, s36, vcc_lo
        v_mul_lo_u32 v202, s11, v202
        v_add_u32 v203, v200, v204
        v_add_u32 v202, v203, v202
        v_lshlrev_b32 v202, 2, v202
        global_store_dwordx4 v202, v[128:131], s[34:35]
        global_store_dwordx4 v202, v[132:135], s[34:35] offset:16
        s_mov_b32 exec_lo, s36
        v_add_u32 v202, v201, v3
        v_add_u32 v202, 48, v202
        v_cmp_gt_u32 vcc_lo, s33, v202
        s_and_b32 exec_lo, s36, vcc_lo
        v_mul_lo_u32 v202, s11, v202
        v_add_u32 v203, v200, v204
        v_add_u32 v202, v203, v202
        v_lshlrev_b32 v202, 2, v202
        global_store_dwordx4 v202, v[136:139], s[34:35]
        global_store_dwordx4 v202, v[140:143], s[34:35] offset:16
        s_mov_b32 exec_lo, s36
        v_add_u32 v202, v201, v3
        v_add_u32 v202, 64, v202
        v_cmp_gt_u32 vcc_lo, s33, v202
        s_and_b32 exec_lo, s36, vcc_lo
        v_mul_lo_u32 v202, s11, v202
        v_add_u32 v203, v200, v204
        v_add_u32 v202, v203, v202
        v_lshlrev_b32 v202, 2, v202
        global_store_dwordx4 v202, v[144:147], s[34:35]
        global_store_dwordx4 v202, v[148:151], s[34:35] offset:16
        s_mov_b32 exec_lo, s36
        v_add_u32 v202, v201, v3
        v_add_u32 v202, 80, v202
        v_cmp_gt_u32 vcc_lo, s33, v202
        s_and_b32 exec_lo, s36, vcc_lo
        v_mul_lo_u32 v202, s11, v202
        v_add_u32 v203, v200, v204
        v_add_u32 v202, v203, v202
        v_lshlrev_b32 v202, 2, v202
        global_store_dwordx4 v202, v[152:155], s[34:35]
        global_store_dwordx4 v202, v[156:159], s[34:35] offset:16
        s_mov_b32 exec_lo, s36
        v_add_u32 v202, v201, v3
        v_add_u32 v202, 96, v202
        v_cmp_gt_u32 vcc_lo, s33, v202
        s_and_b32 exec_lo, s36, vcc_lo
        v_mul_lo_u32 v202, s11, v202
        v_add_u32 v203, v200, v204
        v_add_u32 v202, v203, v202
        v_lshlrev_b32 v202, 2, v202
        global_store_dwordx4 v202, v[160:163], s[34:35]
        global_store_dwordx4 v202, v[164:167], s[34:35] offset:16
        s_mov_b32 exec_lo, s36
        v_add_u32 v202, v201, v3
        v_add_u32 v202, 112, v202
        v_cmp_gt_u32 vcc_lo, s33, v202
        s_and_b32 exec_lo, s36, vcc_lo
        v_mul_lo_u32 v202, s11, v202
        v_add_u32 v203, v200, v204
        v_add_u32 v202, v203, v202
        v_lshlrev_b32 v202, 2, v202
        global_store_dwordx4 v202, v[168:171], s[34:35]
        global_store_dwordx4 v202, v[172:175], s[34:35] offset:16
        s_branch .Lnomirror
        // the BF16 exchange: each value rounded to BF16, two bytes a value (MIRROR_BF16)
.Lmirrorbf16:
        s_bitset0_b32 s33, 31
        s_mov_b32 exec_lo, s36
        v_add_u32 v202, v201, v3
        v_cmp_gt_u32 vcc_lo, s33, v202
        s_and_b32 exec_lo, s36, vcc_lo
        v_mul_lo_u32 v202, s11, v202
        v_add_u32 v203, v200, v204
        v_add_u32 v202, v203, v202
        v_lshlrev_b32 v202, 2, v202
        v_bfe_u32 v176, v112, 16, 1
        v_add3_u32 v176, v112, v176, 0x7fff
        v_cmp_u_f32 vcc_lo, v112, v112
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v176, v176, 0x7fc00000, vcc_lo
        v_bfe_u32 v177, v113, 16, 1
        v_add3_u32 v177, v113, v177, 0x7fff
        v_cmp_u_f32 vcc_lo, v113, v113
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v177, v177, 0x7fc00000, vcc_lo
        v_perm_b32 v112, v177, v176, 0x7060302
        v_bfe_u32 v176, v114, 16, 1
        v_add3_u32 v176, v114, v176, 0x7fff
        v_cmp_u_f32 vcc_lo, v114, v114
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v176, v176, 0x7fc00000, vcc_lo
        v_bfe_u32 v177, v115, 16, 1
        v_add3_u32 v177, v115, v177, 0x7fff
        v_cmp_u_f32 vcc_lo, v115, v115
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v177, v177, 0x7fc00000, vcc_lo
        v_perm_b32 v113, v177, v176, 0x7060302
        v_bfe_u32 v176, v116, 16, 1
        v_add3_u32 v176, v116, v176, 0x7fff
        v_cmp_u_f32 vcc_lo, v116, v116
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v176, v176, 0x7fc00000, vcc_lo
        v_bfe_u32 v177, v117, 16, 1
        v_add3_u32 v177, v117, v177, 0x7fff
        v_cmp_u_f32 vcc_lo, v117, v117
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v177, v177, 0x7fc00000, vcc_lo
        v_perm_b32 v114, v177, v176, 0x7060302
        v_bfe_u32 v176, v118, 16, 1
        v_add3_u32 v176, v118, v176, 0x7fff
        v_cmp_u_f32 vcc_lo, v118, v118
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v176, v176, 0x7fc00000, vcc_lo
        v_bfe_u32 v177, v119, 16, 1
        v_add3_u32 v177, v119, v177, 0x7fff
        v_cmp_u_f32 vcc_lo, v119, v119
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v177, v177, 0x7fc00000, vcc_lo
        v_perm_b32 v115, v177, v176, 0x7060302
        v_lshrrev_b32 v202, 1, v202
        global_store_dwordx4 v202, v[112:115], s[34:35]
        s_mov_b32 exec_lo, s36
        v_add_u32 v202, v201, v3
        v_add_u32 v202, 16, v202
        v_cmp_gt_u32 vcc_lo, s33, v202
        s_and_b32 exec_lo, s36, vcc_lo
        v_mul_lo_u32 v202, s11, v202
        v_add_u32 v203, v200, v204
        v_add_u32 v202, v203, v202
        v_lshlrev_b32 v202, 2, v202
        v_bfe_u32 v176, v120, 16, 1
        v_add3_u32 v176, v120, v176, 0x7fff
        v_cmp_u_f32 vcc_lo, v120, v120
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v176, v176, 0x7fc00000, vcc_lo
        v_bfe_u32 v177, v121, 16, 1
        v_add3_u32 v177, v121, v177, 0x7fff
        v_cmp_u_f32 vcc_lo, v121, v121
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v177, v177, 0x7fc00000, vcc_lo
        v_perm_b32 v120, v177, v176, 0x7060302
        v_bfe_u32 v176, v122, 16, 1
        v_add3_u32 v176, v122, v176, 0x7fff
        v_cmp_u_f32 vcc_lo, v122, v122
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v176, v176, 0x7fc00000, vcc_lo
        v_bfe_u32 v177, v123, 16, 1
        v_add3_u32 v177, v123, v177, 0x7fff
        v_cmp_u_f32 vcc_lo, v123, v123
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v177, v177, 0x7fc00000, vcc_lo
        v_perm_b32 v121, v177, v176, 0x7060302
        v_bfe_u32 v176, v124, 16, 1
        v_add3_u32 v176, v124, v176, 0x7fff
        v_cmp_u_f32 vcc_lo, v124, v124
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v176, v176, 0x7fc00000, vcc_lo
        v_bfe_u32 v177, v125, 16, 1
        v_add3_u32 v177, v125, v177, 0x7fff
        v_cmp_u_f32 vcc_lo, v125, v125
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v177, v177, 0x7fc00000, vcc_lo
        v_perm_b32 v122, v177, v176, 0x7060302
        v_bfe_u32 v176, v126, 16, 1
        v_add3_u32 v176, v126, v176, 0x7fff
        v_cmp_u_f32 vcc_lo, v126, v126
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v176, v176, 0x7fc00000, vcc_lo
        v_bfe_u32 v177, v127, 16, 1
        v_add3_u32 v177, v127, v177, 0x7fff
        v_cmp_u_f32 vcc_lo, v127, v127
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v177, v177, 0x7fc00000, vcc_lo
        v_perm_b32 v123, v177, v176, 0x7060302
        v_lshrrev_b32 v202, 1, v202
        global_store_dwordx4 v202, v[120:123], s[34:35]
        s_mov_b32 exec_lo, s36
        v_add_u32 v202, v201, v3
        v_add_u32 v202, 32, v202
        v_cmp_gt_u32 vcc_lo, s33, v202
        s_and_b32 exec_lo, s36, vcc_lo
        v_mul_lo_u32 v202, s11, v202
        v_add_u32 v203, v200, v204
        v_add_u32 v202, v203, v202
        v_lshlrev_b32 v202, 2, v202
        v_bfe_u32 v176, v128, 16, 1
        v_add3_u32 v176, v128, v176, 0x7fff
        v_cmp_u_f32 vcc_lo, v128, v128
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v176, v176, 0x7fc00000, vcc_lo
        v_bfe_u32 v177, v129, 16, 1
        v_add3_u32 v177, v129, v177, 0x7fff
        v_cmp_u_f32 vcc_lo, v129, v129
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v177, v177, 0x7fc00000, vcc_lo
        v_perm_b32 v128, v177, v176, 0x7060302
        v_bfe_u32 v176, v130, 16, 1
        v_add3_u32 v176, v130, v176, 0x7fff
        v_cmp_u_f32 vcc_lo, v130, v130
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v176, v176, 0x7fc00000, vcc_lo
        v_bfe_u32 v177, v131, 16, 1
        v_add3_u32 v177, v131, v177, 0x7fff
        v_cmp_u_f32 vcc_lo, v131, v131
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v177, v177, 0x7fc00000, vcc_lo
        v_perm_b32 v129, v177, v176, 0x7060302
        v_bfe_u32 v176, v132, 16, 1
        v_add3_u32 v176, v132, v176, 0x7fff
        v_cmp_u_f32 vcc_lo, v132, v132
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v176, v176, 0x7fc00000, vcc_lo
        v_bfe_u32 v177, v133, 16, 1
        v_add3_u32 v177, v133, v177, 0x7fff
        v_cmp_u_f32 vcc_lo, v133, v133
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v177, v177, 0x7fc00000, vcc_lo
        v_perm_b32 v130, v177, v176, 0x7060302
        v_bfe_u32 v176, v134, 16, 1
        v_add3_u32 v176, v134, v176, 0x7fff
        v_cmp_u_f32 vcc_lo, v134, v134
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v176, v176, 0x7fc00000, vcc_lo
        v_bfe_u32 v177, v135, 16, 1
        v_add3_u32 v177, v135, v177, 0x7fff
        v_cmp_u_f32 vcc_lo, v135, v135
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v177, v177, 0x7fc00000, vcc_lo
        v_perm_b32 v131, v177, v176, 0x7060302
        v_lshrrev_b32 v202, 1, v202
        global_store_dwordx4 v202, v[128:131], s[34:35]
        s_mov_b32 exec_lo, s36
        v_add_u32 v202, v201, v3
        v_add_u32 v202, 48, v202
        v_cmp_gt_u32 vcc_lo, s33, v202
        s_and_b32 exec_lo, s36, vcc_lo
        v_mul_lo_u32 v202, s11, v202
        v_add_u32 v203, v200, v204
        v_add_u32 v202, v203, v202
        v_lshlrev_b32 v202, 2, v202
        v_bfe_u32 v176, v136, 16, 1
        v_add3_u32 v176, v136, v176, 0x7fff
        v_cmp_u_f32 vcc_lo, v136, v136
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v176, v176, 0x7fc00000, vcc_lo
        v_bfe_u32 v177, v137, 16, 1
        v_add3_u32 v177, v137, v177, 0x7fff
        v_cmp_u_f32 vcc_lo, v137, v137
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v177, v177, 0x7fc00000, vcc_lo
        v_perm_b32 v136, v177, v176, 0x7060302
        v_bfe_u32 v176, v138, 16, 1
        v_add3_u32 v176, v138, v176, 0x7fff
        v_cmp_u_f32 vcc_lo, v138, v138
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v176, v176, 0x7fc00000, vcc_lo
        v_bfe_u32 v177, v139, 16, 1
        v_add3_u32 v177, v139, v177, 0x7fff
        v_cmp_u_f32 vcc_lo, v139, v139
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v177, v177, 0x7fc00000, vcc_lo
        v_perm_b32 v137, v177, v176, 0x7060302
        v_bfe_u32 v176, v140, 16, 1
        v_add3_u32 v176, v140, v176, 0x7fff
        v_cmp_u_f32 vcc_lo, v140, v140
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v176, v176, 0x7fc00000, vcc_lo
        v_bfe_u32 v177, v141, 16, 1
        v_add3_u32 v177, v141, v177, 0x7fff
        v_cmp_u_f32 vcc_lo, v141, v141
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v177, v177, 0x7fc00000, vcc_lo
        v_perm_b32 v138, v177, v176, 0x7060302
        v_bfe_u32 v176, v142, 16, 1
        v_add3_u32 v176, v142, v176, 0x7fff
        v_cmp_u_f32 vcc_lo, v142, v142
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v176, v176, 0x7fc00000, vcc_lo
        v_bfe_u32 v177, v143, 16, 1
        v_add3_u32 v177, v143, v177, 0x7fff
        v_cmp_u_f32 vcc_lo, v143, v143
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v177, v177, 0x7fc00000, vcc_lo
        v_perm_b32 v139, v177, v176, 0x7060302
        v_lshrrev_b32 v202, 1, v202
        global_store_dwordx4 v202, v[136:139], s[34:35]
        s_mov_b32 exec_lo, s36
        v_add_u32 v202, v201, v3
        v_add_u32 v202, 64, v202
        v_cmp_gt_u32 vcc_lo, s33, v202
        s_and_b32 exec_lo, s36, vcc_lo
        v_mul_lo_u32 v202, s11, v202
        v_add_u32 v203, v200, v204
        v_add_u32 v202, v203, v202
        v_lshlrev_b32 v202, 2, v202
        v_bfe_u32 v176, v144, 16, 1
        v_add3_u32 v176, v144, v176, 0x7fff
        v_cmp_u_f32 vcc_lo, v144, v144
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v176, v176, 0x7fc00000, vcc_lo
        v_bfe_u32 v177, v145, 16, 1
        v_add3_u32 v177, v145, v177, 0x7fff
        v_cmp_u_f32 vcc_lo, v145, v145
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v177, v177, 0x7fc00000, vcc_lo
        v_perm_b32 v144, v177, v176, 0x7060302
        v_bfe_u32 v176, v146, 16, 1
        v_add3_u32 v176, v146, v176, 0x7fff
        v_cmp_u_f32 vcc_lo, v146, v146
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v176, v176, 0x7fc00000, vcc_lo
        v_bfe_u32 v177, v147, 16, 1
        v_add3_u32 v177, v147, v177, 0x7fff
        v_cmp_u_f32 vcc_lo, v147, v147
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v177, v177, 0x7fc00000, vcc_lo
        v_perm_b32 v145, v177, v176, 0x7060302
        v_bfe_u32 v176, v148, 16, 1
        v_add3_u32 v176, v148, v176, 0x7fff
        v_cmp_u_f32 vcc_lo, v148, v148
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v176, v176, 0x7fc00000, vcc_lo
        v_bfe_u32 v177, v149, 16, 1
        v_add3_u32 v177, v149, v177, 0x7fff
        v_cmp_u_f32 vcc_lo, v149, v149
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v177, v177, 0x7fc00000, vcc_lo
        v_perm_b32 v146, v177, v176, 0x7060302
        v_bfe_u32 v176, v150, 16, 1
        v_add3_u32 v176, v150, v176, 0x7fff
        v_cmp_u_f32 vcc_lo, v150, v150
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v176, v176, 0x7fc00000, vcc_lo
        v_bfe_u32 v177, v151, 16, 1
        v_add3_u32 v177, v151, v177, 0x7fff
        v_cmp_u_f32 vcc_lo, v151, v151
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v177, v177, 0x7fc00000, vcc_lo
        v_perm_b32 v147, v177, v176, 0x7060302
        v_lshrrev_b32 v202, 1, v202
        global_store_dwordx4 v202, v[144:147], s[34:35]
        s_mov_b32 exec_lo, s36
        v_add_u32 v202, v201, v3
        v_add_u32 v202, 80, v202
        v_cmp_gt_u32 vcc_lo, s33, v202
        s_and_b32 exec_lo, s36, vcc_lo
        v_mul_lo_u32 v202, s11, v202
        v_add_u32 v203, v200, v204
        v_add_u32 v202, v203, v202
        v_lshlrev_b32 v202, 2, v202
        v_bfe_u32 v176, v152, 16, 1
        v_add3_u32 v176, v152, v176, 0x7fff
        v_cmp_u_f32 vcc_lo, v152, v152
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v176, v176, 0x7fc00000, vcc_lo
        v_bfe_u32 v177, v153, 16, 1
        v_add3_u32 v177, v153, v177, 0x7fff
        v_cmp_u_f32 vcc_lo, v153, v153
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v177, v177, 0x7fc00000, vcc_lo
        v_perm_b32 v152, v177, v176, 0x7060302
        v_bfe_u32 v176, v154, 16, 1
        v_add3_u32 v176, v154, v176, 0x7fff
        v_cmp_u_f32 vcc_lo, v154, v154
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v176, v176, 0x7fc00000, vcc_lo
        v_bfe_u32 v177, v155, 16, 1
        v_add3_u32 v177, v155, v177, 0x7fff
        v_cmp_u_f32 vcc_lo, v155, v155
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v177, v177, 0x7fc00000, vcc_lo
        v_perm_b32 v153, v177, v176, 0x7060302
        v_bfe_u32 v176, v156, 16, 1
        v_add3_u32 v176, v156, v176, 0x7fff
        v_cmp_u_f32 vcc_lo, v156, v156
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v176, v176, 0x7fc00000, vcc_lo
        v_bfe_u32 v177, v157, 16, 1
        v_add3_u32 v177, v157, v177, 0x7fff
        v_cmp_u_f32 vcc_lo, v157, v157
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v177, v177, 0x7fc00000, vcc_lo
        v_perm_b32 v154, v177, v176, 0x7060302
        v_bfe_u32 v176, v158, 16, 1
        v_add3_u32 v176, v158, v176, 0x7fff
        v_cmp_u_f32 vcc_lo, v158, v158
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v176, v176, 0x7fc00000, vcc_lo
        v_bfe_u32 v177, v159, 16, 1
        v_add3_u32 v177, v159, v177, 0x7fff
        v_cmp_u_f32 vcc_lo, v159, v159
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v177, v177, 0x7fc00000, vcc_lo
        v_perm_b32 v155, v177, v176, 0x7060302
        v_lshrrev_b32 v202, 1, v202
        global_store_dwordx4 v202, v[152:155], s[34:35]
        s_mov_b32 exec_lo, s36
        v_add_u32 v202, v201, v3
        v_add_u32 v202, 96, v202
        v_cmp_gt_u32 vcc_lo, s33, v202
        s_and_b32 exec_lo, s36, vcc_lo
        v_mul_lo_u32 v202, s11, v202
        v_add_u32 v203, v200, v204
        v_add_u32 v202, v203, v202
        v_lshlrev_b32 v202, 2, v202
        v_bfe_u32 v176, v160, 16, 1
        v_add3_u32 v176, v160, v176, 0x7fff
        v_cmp_u_f32 vcc_lo, v160, v160
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v176, v176, 0x7fc00000, vcc_lo
        v_bfe_u32 v177, v161, 16, 1
        v_add3_u32 v177, v161, v177, 0x7fff
        v_cmp_u_f32 vcc_lo, v161, v161
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v177, v177, 0x7fc00000, vcc_lo
        v_perm_b32 v160, v177, v176, 0x7060302
        v_bfe_u32 v176, v162, 16, 1
        v_add3_u32 v176, v162, v176, 0x7fff
        v_cmp_u_f32 vcc_lo, v162, v162
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v176, v176, 0x7fc00000, vcc_lo
        v_bfe_u32 v177, v163, 16, 1
        v_add3_u32 v177, v163, v177, 0x7fff
        v_cmp_u_f32 vcc_lo, v163, v163
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v177, v177, 0x7fc00000, vcc_lo
        v_perm_b32 v161, v177, v176, 0x7060302
        v_bfe_u32 v176, v164, 16, 1
        v_add3_u32 v176, v164, v176, 0x7fff
        v_cmp_u_f32 vcc_lo, v164, v164
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v176, v176, 0x7fc00000, vcc_lo
        v_bfe_u32 v177, v165, 16, 1
        v_add3_u32 v177, v165, v177, 0x7fff
        v_cmp_u_f32 vcc_lo, v165, v165
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v177, v177, 0x7fc00000, vcc_lo
        v_perm_b32 v162, v177, v176, 0x7060302
        v_bfe_u32 v176, v166, 16, 1
        v_add3_u32 v176, v166, v176, 0x7fff
        v_cmp_u_f32 vcc_lo, v166, v166
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v176, v176, 0x7fc00000, vcc_lo
        v_bfe_u32 v177, v167, 16, 1
        v_add3_u32 v177, v167, v177, 0x7fff
        v_cmp_u_f32 vcc_lo, v167, v167
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v177, v177, 0x7fc00000, vcc_lo
        v_perm_b32 v163, v177, v176, 0x7060302
        v_lshrrev_b32 v202, 1, v202
        global_store_dwordx4 v202, v[160:163], s[34:35]
        s_mov_b32 exec_lo, s36
        v_add_u32 v202, v201, v3
        v_add_u32 v202, 112, v202
        v_cmp_gt_u32 vcc_lo, s33, v202
        s_and_b32 exec_lo, s36, vcc_lo
        v_mul_lo_u32 v202, s11, v202
        v_add_u32 v203, v200, v204
        v_add_u32 v202, v203, v202
        v_lshlrev_b32 v202, 2, v202
        v_bfe_u32 v176, v168, 16, 1
        v_add3_u32 v176, v168, v176, 0x7fff
        v_cmp_u_f32 vcc_lo, v168, v168
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v176, v176, 0x7fc00000, vcc_lo
        v_bfe_u32 v177, v169, 16, 1
        v_add3_u32 v177, v169, v177, 0x7fff
        v_cmp_u_f32 vcc_lo, v169, v169
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v177, v177, 0x7fc00000, vcc_lo
        v_perm_b32 v168, v177, v176, 0x7060302
        v_bfe_u32 v176, v170, 16, 1
        v_add3_u32 v176, v170, v176, 0x7fff
        v_cmp_u_f32 vcc_lo, v170, v170
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v176, v176, 0x7fc00000, vcc_lo
        v_bfe_u32 v177, v171, 16, 1
        v_add3_u32 v177, v171, v177, 0x7fff
        v_cmp_u_f32 vcc_lo, v171, v171
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v177, v177, 0x7fc00000, vcc_lo
        v_perm_b32 v169, v177, v176, 0x7060302
        v_bfe_u32 v176, v172, 16, 1
        v_add3_u32 v176, v172, v176, 0x7fff
        v_cmp_u_f32 vcc_lo, v172, v172
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v176, v176, 0x7fc00000, vcc_lo
        v_bfe_u32 v177, v173, 16, 1
        v_add3_u32 v177, v173, v177, 0x7fff
        v_cmp_u_f32 vcc_lo, v173, v173
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v177, v177, 0x7fc00000, vcc_lo
        v_perm_b32 v170, v177, v176, 0x7060302
        v_bfe_u32 v176, v174, 16, 1
        v_add3_u32 v176, v174, v176, 0x7fff
        v_cmp_u_f32 vcc_lo, v174, v174
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v176, v176, 0x7fc00000, vcc_lo
        v_bfe_u32 v177, v175, 16, 1
        v_add3_u32 v177, v175, v177, 0x7fff
        v_cmp_u_f32 vcc_lo, v175, v175
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v177, v177, 0x7fc00000, vcc_lo
        v_perm_b32 v171, v177, v176, 0x7060302
        v_lshrrev_b32 v202, 1, v202
        global_store_dwordx4 v202, v[168:171], s[34:35]
.Lnomirror:
        s_mov_b32 exec_lo, s36
.Lepilogue_end:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_endpgm
