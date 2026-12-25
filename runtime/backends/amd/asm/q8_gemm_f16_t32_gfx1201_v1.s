// =============================================================================
// File: q8_gemm_f16_t32_gfx1201_v1.s
// Description: gfx1201 Q8_0 matrix product on half-precision WMMA. The resident layout is ours: a stored Q8_0 block is thirty-four bytes and has no alignment a vector load can use, so a step is rewritten as eight scales followed by the two hundred and fifty-six bytes they scale, which keeps a row a single stream. A biased byte placed in the mantissa of a half reads back as 1152 + q exactly, so the whole dequantization is one mask, one subtraction and one scale.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj q8_gemm_f16_t32_gfx1201_v1.s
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
        s_mul_i32 s17, s16, 128
        s_lshl_b32 s19, s15, 5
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
        v_and_b32 v142, 7, v2
        v_mul_u32_u24 v140, 16, v142
        v_add_u32 v140, s17, v140
        v_lshrrev_b32 v141, 3, v2
        v_mul_u32_u24 v141, 32, v141
        v_add_u32 v141, s19, v141
        v_mov_b32 v132, 0x64006400
        v_mov_b32 v133, 0xe480e480
        v_lshlrev_b32 v143, 3, v4
        v_add_u32 v142, 0, v3
        v_add_u32 v142, v140, v142
        s_cmp_eq_u32 s58, 0
        s_cbranch_scc1 .Lrow_read0
        s_cmp_eq_u32 s58, 1
        s_cbranch_scc0 .Lrow_rotated0
        // the gate's row j and the up's j + width: j = 8 (row / 16) + 4 (row / 8 mod 2) + row mod 4
        v_lshrrev_b32 v146, 4, v142
        v_lshlrev_b32 v146, 3, v146
        v_bfe_u32 v147, v142, 3, 1
        v_lshl_add_u32 v146, v147, 2, v146
        v_and_b32 v147, 3, v142
        v_add_nc_u32 v146, v146, v147
        v_bfe_u32 v147, v142, 2, 1
        v_mul_u32_u24 v147, s48, v147
        v_add_nc_u32 v142, v146, v147
        s_branch .Lrow_read0
.Lrow_rotated0:
        // a head's value i and i + 64, the same pattern inside each head of the rotated rows
        v_and_b32 v146, 0xffffff80, v142
        v_bfe_u32 v147, v142, 4, 3
        v_lshl_add_u32 v146, v147, 3, v146
        v_bfe_u32 v147, v142, 3, 1
        v_lshl_add_u32 v146, v147, 2, v146
        v_and_b32 v147, 3, v142
        v_add_nc_u32 v146, v146, v147
        v_bfe_u32 v147, v142, 2, 1
        v_lshl_add_u32 v146, v147, 6, v146
        v_cmp_gt_u32 vcc_lo, 2304, v142
        v_cndmask_b32 v142, v142, v146, vcc_lo
.Lrow_read0:
        v_lshrrev_b32 v146, s25, v142
        v_mul_lo_u32 v134, s23, v146
        v_and_b32 v146, s27, v142
        v_mul_u32_u24 v146, 272, v146
        v_add_u32 v134, v146, v134
        v_add_u32 v135, v143, v134
        v_add_u32 v135, 16, v135
        // The activation tile is stored lane-major: the sixteen bytes one lane reads for one
        // matrix step sit at sixteen times the lane inside a five-hundred-and-twelve-byte
        // tile, so one instruction fetches that whole tile rather than sixteen rows.
        v_lshlrev_b32 v144, 4, v1
        v_lshrrev_b32 v145, 4, v141
        v_add_u32 v142, 0, v145
        v_mul_lo_u32 v136, s20, v142
        v_add_u32 v136, v144, v136
        v_add_u32 v138, 0x1000, v136
        v_add_u32 v142, 1, v145
        v_mul_lo_u32 v137, s20, v142
        v_add_u32 v137, v144, v137
        v_add_u32 v139, 0x1000, v137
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
        // the first super-block's loads, in the order a super-block before it would have issued them
        global_load_dwordx4 v[148:151], v134, s[6:7]
        global_load_dwordx2 v[8:9], v135, s[6:7] offset:0
        global_load_dwordx2 v[10:11], v135, s[6:7] offset:16
        global_load_dwordx2 v[12:13], v135, s[6:7] offset:32
        global_load_dwordx2 v[14:15], v135, s[6:7] offset:48
        global_load_dwordx2 v[16:17], v135, s[6:7] offset:64
        global_load_dwordx2 v[18:19], v135, s[6:7] offset:80
        global_load_dwordx2 v[20:21], v135, s[6:7] offset:96
        global_load_dwordx2 v[22:23], v135, s[6:7] offset:112
        global_load_dwordx4 v[48:51], v136, s[8:9] offset:0
        global_load_dwordx4 v[56:59], v137, s[8:9] offset:0
        global_load_dwordx4 v[52:55], v136, s[8:9] offset:512
        global_load_dwordx4 v[60:63], v137, s[8:9] offset:512
        global_load_dwordx4 v[64:67], v136, s[8:9] offset:1024
        global_load_dwordx4 v[72:75], v137, s[8:9] offset:1024
        global_load_dwordx4 v[68:71], v136, s[8:9] offset:1536
        global_load_dwordx4 v[76:79], v137, s[8:9] offset:1536
        global_load_dwordx2 v[24:25], v135, s[6:7] offset:128
        global_load_dwordx2 v[26:27], v135, s[6:7] offset:144
        global_load_dwordx2 v[28:29], v135, s[6:7] offset:160
        global_load_dwordx2 v[30:31], v135, s[6:7] offset:176
        global_load_dwordx4 v[80:83], v136, s[8:9] offset:2048
        global_load_dwordx4 v[88:91], v137, s[8:9] offset:2048
        global_load_dwordx4 v[84:87], v136, s[8:9] offset:2560
        global_load_dwordx4 v[92:95], v137, s[8:9] offset:2560
        global_load_dwordx4 v[96:99], v136, s[8:9] offset:3072
        global_load_dwordx4 v[104:107], v137, s[8:9] offset:3072
        global_load_dwordx4 v[100:103], v136, s[8:9] offset:3584
        global_load_dwordx4 v[108:111], v137, s[8:9] offset:3584
        global_load_dwordx2 v[32:33], v135, s[6:7] offset:192
        global_load_dwordx2 v[34:35], v135, s[6:7] offset:208
        global_load_dwordx2 v[36:37], v135, s[6:7] offset:224
        global_load_dwordx2 v[38:39], v135, s[6:7] offset:240
        s_mov_b32 s21, 0
        s_cmp_le_u32 s10, 1
        s_cbranch_scc1 .Llastblock
.Lsuperblock:
        s_wait_loadcnt 0x10
        // this super-block's scales, the next one's landing behind them
        v_mov_b32 v128, v148
        v_mov_b32 v129, v149
        v_mov_b32 v130, v150
        v_mov_b32 v131, v151
        // One mask reaches bytes zero and two of a word, so a register of the
        // operand holds contraction values zero and two rather than zero and one.
        // The activation tile is written in that same order, which is why no byte
        // shuffle appears here.
        v_and_or_b32 v40, v8, s22, v132
        v_lshrrev_b32 v146, 8, v8
        v_and_or_b32 v42, v9, s22, v132
        v_lshrrev_b32 v147, 8, v9
        v_and_or_b32 v41, v146, s22, v132
        v_and_or_b32 v43, v147, s22, v132
        // The seed's own value is removed before the scale is applied. Both
        // `1152 + q` and `q` are exact in half precision, so this subtraction is
        // exact, whereas scaling first cancels away most of a small weight.
        v_pk_add_f16 v40, v40, v133
        v_pk_add_f16 v41, v41, v133
        v_pk_add_f16 v42, v42, v133
        v_pk_add_f16 v43, v43, v133
        v_pk_mul_f16 v40, v40, v128 op_sel:[0,0] op_sel_hi:[1,0]
        v_pk_mul_f16 v41, v41, v128 op_sel:[0,0] op_sel_hi:[1,0]
        v_pk_mul_f16 v42, v42, v128 op_sel:[0,0] op_sel_hi:[1,0]
        v_pk_mul_f16 v43, v43, v128 op_sel:[0,0] op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[112:119], v[40:43], v[48:51], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[40:43], v[56:59], v[120:127]
        // One mask reaches bytes zero and two of a word, so a register of the
        // operand holds contraction values zero and two rather than zero and one.
        // The activation tile is written in that same order, which is why no byte
        // shuffle appears here.
        v_and_or_b32 v40, v10, s22, v132
        v_lshrrev_b32 v146, 8, v10
        v_and_or_b32 v42, v11, s22, v132
        v_lshrrev_b32 v147, 8, v11
        v_and_or_b32 v41, v146, s22, v132
        v_and_or_b32 v43, v147, s22, v132
        // The seed's own value is removed before the scale is applied. Both
        // `1152 + q` and `q` are exact in half precision, so this subtraction is
        // exact, whereas scaling first cancels away most of a small weight.
        v_pk_add_f16 v40, v40, v133
        v_pk_add_f16 v41, v41, v133
        v_pk_add_f16 v42, v42, v133
        v_pk_add_f16 v43, v43, v133
        v_pk_mul_f16 v40, v40, v128 op_sel:[0,0] op_sel_hi:[1,0]
        v_pk_mul_f16 v41, v41, v128 op_sel:[0,0] op_sel_hi:[1,0]
        v_pk_mul_f16 v42, v42, v128 op_sel:[0,0] op_sel_hi:[1,0]
        v_pk_mul_f16 v43, v43, v128 op_sel:[0,0] op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[112:119], v[40:43], v[52:55], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[40:43], v[60:63], v[120:127]
        // One mask reaches bytes zero and two of a word, so a register of the
        // operand holds contraction values zero and two rather than zero and one.
        // The activation tile is written in that same order, which is why no byte
        // shuffle appears here.
        v_and_or_b32 v40, v12, s22, v132
        v_lshrrev_b32 v146, 8, v12
        v_and_or_b32 v42, v13, s22, v132
        v_lshrrev_b32 v147, 8, v13
        v_and_or_b32 v41, v146, s22, v132
        v_and_or_b32 v43, v147, s22, v132
        // The seed's own value is removed before the scale is applied. Both
        // `1152 + q` and `q` are exact in half precision, so this subtraction is
        // exact, whereas scaling first cancels away most of a small weight.
        v_pk_add_f16 v40, v40, v133
        v_pk_add_f16 v41, v41, v133
        v_pk_add_f16 v42, v42, v133
        v_pk_add_f16 v43, v43, v133
        v_pk_mul_f16 v40, v40, v128 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v41, v41, v128 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v42, v42, v128 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v43, v43, v128 op_sel:[0,1] op_sel_hi:[1,1]
        v_wmma_f32_16x16x16_f16 v[112:119], v[40:43], v[64:67], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[40:43], v[72:75], v[120:127]
        // One mask reaches bytes zero and two of a word, so a register of the
        // operand holds contraction values zero and two rather than zero and one.
        // The activation tile is written in that same order, which is why no byte
        // shuffle appears here.
        v_and_or_b32 v40, v14, s22, v132
        v_lshrrev_b32 v146, 8, v14
        v_and_or_b32 v42, v15, s22, v132
        v_lshrrev_b32 v147, 8, v15
        v_and_or_b32 v41, v146, s22, v132
        v_and_or_b32 v43, v147, s22, v132
        // The seed's own value is removed before the scale is applied. Both
        // `1152 + q` and `q` are exact in half precision, so this subtraction is
        // exact, whereas scaling first cancels away most of a small weight.
        v_pk_add_f16 v40, v40, v133
        v_pk_add_f16 v41, v41, v133
        v_pk_add_f16 v42, v42, v133
        v_pk_add_f16 v43, v43, v133
        v_pk_mul_f16 v40, v40, v128 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v41, v41, v128 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v42, v42, v128 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v43, v43, v128 op_sel:[0,1] op_sel_hi:[1,1]
        v_wmma_f32_16x16x16_f16 v[112:119], v[40:43], v[68:71], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[40:43], v[76:79], v[120:127]
        v_add_u32 v134, s26, v134
        v_add_u32 v135, s26, v135
        global_load_dwordx4 v[148:151], v134, s[6:7]
        global_load_dwordx4 v[48:51], v138, s[8:9] offset:0
        global_load_dwordx4 v[56:59], v139, s[8:9] offset:0
        global_load_dwordx4 v[52:55], v138, s[8:9] offset:512
        global_load_dwordx4 v[60:63], v139, s[8:9] offset:512
        global_load_dwordx4 v[64:67], v138, s[8:9] offset:1024
        global_load_dwordx4 v[72:75], v139, s[8:9] offset:1024
        global_load_dwordx4 v[68:71], v138, s[8:9] offset:1536
        global_load_dwordx4 v[76:79], v139, s[8:9] offset:1536
        global_load_dwordx2 v[8:9], v135, s[6:7] offset:0
        global_load_dwordx2 v[10:11], v135, s[6:7] offset:16
        global_load_dwordx2 v[12:13], v135, s[6:7] offset:32
        global_load_dwordx2 v[14:15], v135, s[6:7] offset:48
        s_wait_loadcnt 0x11
        // One mask reaches bytes zero and two of a word, so a register of the
        // operand holds contraction values zero and two rather than zero and one.
        // The activation tile is written in that same order, which is why no byte
        // shuffle appears here.
        v_and_or_b32 v40, v16, s22, v132
        v_lshrrev_b32 v146, 8, v16
        v_and_or_b32 v42, v17, s22, v132
        v_lshrrev_b32 v147, 8, v17
        v_and_or_b32 v41, v146, s22, v132
        v_and_or_b32 v43, v147, s22, v132
        // The seed's own value is removed before the scale is applied. Both
        // `1152 + q` and `q` are exact in half precision, so this subtraction is
        // exact, whereas scaling first cancels away most of a small weight.
        v_pk_add_f16 v40, v40, v133
        v_pk_add_f16 v41, v41, v133
        v_pk_add_f16 v42, v42, v133
        v_pk_add_f16 v43, v43, v133
        v_pk_mul_f16 v40, v40, v129 op_sel:[0,0] op_sel_hi:[1,0]
        v_pk_mul_f16 v41, v41, v129 op_sel:[0,0] op_sel_hi:[1,0]
        v_pk_mul_f16 v42, v42, v129 op_sel:[0,0] op_sel_hi:[1,0]
        v_pk_mul_f16 v43, v43, v129 op_sel:[0,0] op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[112:119], v[40:43], v[80:83], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[40:43], v[88:91], v[120:127]
        // One mask reaches bytes zero and two of a word, so a register of the
        // operand holds contraction values zero and two rather than zero and one.
        // The activation tile is written in that same order, which is why no byte
        // shuffle appears here.
        v_and_or_b32 v40, v18, s22, v132
        v_lshrrev_b32 v146, 8, v18
        v_and_or_b32 v42, v19, s22, v132
        v_lshrrev_b32 v147, 8, v19
        v_and_or_b32 v41, v146, s22, v132
        v_and_or_b32 v43, v147, s22, v132
        // The seed's own value is removed before the scale is applied. Both
        // `1152 + q` and `q` are exact in half precision, so this subtraction is
        // exact, whereas scaling first cancels away most of a small weight.
        v_pk_add_f16 v40, v40, v133
        v_pk_add_f16 v41, v41, v133
        v_pk_add_f16 v42, v42, v133
        v_pk_add_f16 v43, v43, v133
        v_pk_mul_f16 v40, v40, v129 op_sel:[0,0] op_sel_hi:[1,0]
        v_pk_mul_f16 v41, v41, v129 op_sel:[0,0] op_sel_hi:[1,0]
        v_pk_mul_f16 v42, v42, v129 op_sel:[0,0] op_sel_hi:[1,0]
        v_pk_mul_f16 v43, v43, v129 op_sel:[0,0] op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[112:119], v[40:43], v[84:87], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[40:43], v[92:95], v[120:127]
        // One mask reaches bytes zero and two of a word, so a register of the
        // operand holds contraction values zero and two rather than zero and one.
        // The activation tile is written in that same order, which is why no byte
        // shuffle appears here.
        v_and_or_b32 v40, v20, s22, v132
        v_lshrrev_b32 v146, 8, v20
        v_and_or_b32 v42, v21, s22, v132
        v_lshrrev_b32 v147, 8, v21
        v_and_or_b32 v41, v146, s22, v132
        v_and_or_b32 v43, v147, s22, v132
        // The seed's own value is removed before the scale is applied. Both
        // `1152 + q` and `q` are exact in half precision, so this subtraction is
        // exact, whereas scaling first cancels away most of a small weight.
        v_pk_add_f16 v40, v40, v133
        v_pk_add_f16 v41, v41, v133
        v_pk_add_f16 v42, v42, v133
        v_pk_add_f16 v43, v43, v133
        v_pk_mul_f16 v40, v40, v129 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v41, v41, v129 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v42, v42, v129 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v43, v43, v129 op_sel:[0,1] op_sel_hi:[1,1]
        v_wmma_f32_16x16x16_f16 v[112:119], v[40:43], v[96:99], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[40:43], v[104:107], v[120:127]
        // One mask reaches bytes zero and two of a word, so a register of the
        // operand holds contraction values zero and two rather than zero and one.
        // The activation tile is written in that same order, which is why no byte
        // shuffle appears here.
        v_and_or_b32 v40, v22, s22, v132
        v_lshrrev_b32 v146, 8, v22
        v_and_or_b32 v42, v23, s22, v132
        v_lshrrev_b32 v147, 8, v23
        v_and_or_b32 v41, v146, s22, v132
        v_and_or_b32 v43, v147, s22, v132
        // The seed's own value is removed before the scale is applied. Both
        // `1152 + q` and `q` are exact in half precision, so this subtraction is
        // exact, whereas scaling first cancels away most of a small weight.
        v_pk_add_f16 v40, v40, v133
        v_pk_add_f16 v41, v41, v133
        v_pk_add_f16 v42, v42, v133
        v_pk_add_f16 v43, v43, v133
        v_pk_mul_f16 v40, v40, v129 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v41, v41, v129 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v42, v42, v129 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v43, v43, v129 op_sel:[0,1] op_sel_hi:[1,1]
        v_wmma_f32_16x16x16_f16 v[112:119], v[40:43], v[100:103], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[40:43], v[108:111], v[120:127]
        global_load_dwordx4 v[80:83], v138, s[8:9] offset:2048
        global_load_dwordx4 v[88:91], v139, s[8:9] offset:2048
        global_load_dwordx4 v[84:87], v138, s[8:9] offset:2560
        global_load_dwordx4 v[92:95], v139, s[8:9] offset:2560
        global_load_dwordx4 v[96:99], v138, s[8:9] offset:3072
        global_load_dwordx4 v[104:107], v139, s[8:9] offset:3072
        global_load_dwordx4 v[100:103], v138, s[8:9] offset:3584
        global_load_dwordx4 v[108:111], v139, s[8:9] offset:3584
        global_load_dwordx2 v[16:17], v135, s[6:7] offset:64
        global_load_dwordx2 v[18:19], v135, s[6:7] offset:80
        global_load_dwordx2 v[20:21], v135, s[6:7] offset:96
        global_load_dwordx2 v[22:23], v135, s[6:7] offset:112
        s_wait_loadcnt 0x10
        // One mask reaches bytes zero and two of a word, so a register of the
        // operand holds contraction values zero and two rather than zero and one.
        // The activation tile is written in that same order, which is why no byte
        // shuffle appears here.
        v_and_or_b32 v40, v24, s22, v132
        v_lshrrev_b32 v146, 8, v24
        v_and_or_b32 v42, v25, s22, v132
        v_lshrrev_b32 v147, 8, v25
        v_and_or_b32 v41, v146, s22, v132
        v_and_or_b32 v43, v147, s22, v132
        // The seed's own value is removed before the scale is applied. Both
        // `1152 + q` and `q` are exact in half precision, so this subtraction is
        // exact, whereas scaling first cancels away most of a small weight.
        v_pk_add_f16 v40, v40, v133
        v_pk_add_f16 v41, v41, v133
        v_pk_add_f16 v42, v42, v133
        v_pk_add_f16 v43, v43, v133
        v_pk_mul_f16 v40, v40, v130 op_sel:[0,0] op_sel_hi:[1,0]
        v_pk_mul_f16 v41, v41, v130 op_sel:[0,0] op_sel_hi:[1,0]
        v_pk_mul_f16 v42, v42, v130 op_sel:[0,0] op_sel_hi:[1,0]
        v_pk_mul_f16 v43, v43, v130 op_sel:[0,0] op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[112:119], v[40:43], v[48:51], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[40:43], v[56:59], v[120:127]
        // One mask reaches bytes zero and two of a word, so a register of the
        // operand holds contraction values zero and two rather than zero and one.
        // The activation tile is written in that same order, which is why no byte
        // shuffle appears here.
        v_and_or_b32 v40, v26, s22, v132
        v_lshrrev_b32 v146, 8, v26
        v_and_or_b32 v42, v27, s22, v132
        v_lshrrev_b32 v147, 8, v27
        v_and_or_b32 v41, v146, s22, v132
        v_and_or_b32 v43, v147, s22, v132
        // The seed's own value is removed before the scale is applied. Both
        // `1152 + q` and `q` are exact in half precision, so this subtraction is
        // exact, whereas scaling first cancels away most of a small weight.
        v_pk_add_f16 v40, v40, v133
        v_pk_add_f16 v41, v41, v133
        v_pk_add_f16 v42, v42, v133
        v_pk_add_f16 v43, v43, v133
        v_pk_mul_f16 v40, v40, v130 op_sel:[0,0] op_sel_hi:[1,0]
        v_pk_mul_f16 v41, v41, v130 op_sel:[0,0] op_sel_hi:[1,0]
        v_pk_mul_f16 v42, v42, v130 op_sel:[0,0] op_sel_hi:[1,0]
        v_pk_mul_f16 v43, v43, v130 op_sel:[0,0] op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[112:119], v[40:43], v[52:55], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[40:43], v[60:63], v[120:127]
        // One mask reaches bytes zero and two of a word, so a register of the
        // operand holds contraction values zero and two rather than zero and one.
        // The activation tile is written in that same order, which is why no byte
        // shuffle appears here.
        v_and_or_b32 v40, v28, s22, v132
        v_lshrrev_b32 v146, 8, v28
        v_and_or_b32 v42, v29, s22, v132
        v_lshrrev_b32 v147, 8, v29
        v_and_or_b32 v41, v146, s22, v132
        v_and_or_b32 v43, v147, s22, v132
        // The seed's own value is removed before the scale is applied. Both
        // `1152 + q` and `q` are exact in half precision, so this subtraction is
        // exact, whereas scaling first cancels away most of a small weight.
        v_pk_add_f16 v40, v40, v133
        v_pk_add_f16 v41, v41, v133
        v_pk_add_f16 v42, v42, v133
        v_pk_add_f16 v43, v43, v133
        v_pk_mul_f16 v40, v40, v130 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v41, v41, v130 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v42, v42, v130 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v43, v43, v130 op_sel:[0,1] op_sel_hi:[1,1]
        v_wmma_f32_16x16x16_f16 v[112:119], v[40:43], v[64:67], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[40:43], v[72:75], v[120:127]
        // One mask reaches bytes zero and two of a word, so a register of the
        // operand holds contraction values zero and two rather than zero and one.
        // The activation tile is written in that same order, which is why no byte
        // shuffle appears here.
        v_and_or_b32 v40, v30, s22, v132
        v_lshrrev_b32 v146, 8, v30
        v_and_or_b32 v42, v31, s22, v132
        v_lshrrev_b32 v147, 8, v31
        v_and_or_b32 v41, v146, s22, v132
        v_and_or_b32 v43, v147, s22, v132
        // The seed's own value is removed before the scale is applied. Both
        // `1152 + q` and `q` are exact in half precision, so this subtraction is
        // exact, whereas scaling first cancels away most of a small weight.
        v_pk_add_f16 v40, v40, v133
        v_pk_add_f16 v41, v41, v133
        v_pk_add_f16 v42, v42, v133
        v_pk_add_f16 v43, v43, v133
        v_pk_mul_f16 v40, v40, v130 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v41, v41, v130 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v42, v42, v130 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v43, v43, v130 op_sel:[0,1] op_sel_hi:[1,1]
        v_wmma_f32_16x16x16_f16 v[112:119], v[40:43], v[68:71], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[40:43], v[76:79], v[120:127]
        v_add_u32 v136, 8192, v136
        v_add_u32 v138, 8192, v138
        v_add_u32 v137, 8192, v137
        v_add_u32 v139, 8192, v139
        global_load_dwordx4 v[48:51], v136, s[8:9] offset:0
        global_load_dwordx4 v[56:59], v137, s[8:9] offset:0
        global_load_dwordx4 v[52:55], v136, s[8:9] offset:512
        global_load_dwordx4 v[60:63], v137, s[8:9] offset:512
        global_load_dwordx4 v[64:67], v136, s[8:9] offset:1024
        global_load_dwordx4 v[72:75], v137, s[8:9] offset:1024
        global_load_dwordx4 v[68:71], v136, s[8:9] offset:1536
        global_load_dwordx4 v[76:79], v137, s[8:9] offset:1536
        global_load_dwordx2 v[24:25], v135, s[6:7] offset:128
        global_load_dwordx2 v[26:27], v135, s[6:7] offset:144
        global_load_dwordx2 v[28:29], v135, s[6:7] offset:160
        global_load_dwordx2 v[30:31], v135, s[6:7] offset:176
        s_wait_loadcnt 0x10
        // One mask reaches bytes zero and two of a word, so a register of the
        // operand holds contraction values zero and two rather than zero and one.
        // The activation tile is written in that same order, which is why no byte
        // shuffle appears here.
        v_and_or_b32 v40, v32, s22, v132
        v_lshrrev_b32 v146, 8, v32
        v_and_or_b32 v42, v33, s22, v132
        v_lshrrev_b32 v147, 8, v33
        v_and_or_b32 v41, v146, s22, v132
        v_and_or_b32 v43, v147, s22, v132
        // The seed's own value is removed before the scale is applied. Both
        // `1152 + q` and `q` are exact in half precision, so this subtraction is
        // exact, whereas scaling first cancels away most of a small weight.
        v_pk_add_f16 v40, v40, v133
        v_pk_add_f16 v41, v41, v133
        v_pk_add_f16 v42, v42, v133
        v_pk_add_f16 v43, v43, v133
        v_pk_mul_f16 v40, v40, v131 op_sel:[0,0] op_sel_hi:[1,0]
        v_pk_mul_f16 v41, v41, v131 op_sel:[0,0] op_sel_hi:[1,0]
        v_pk_mul_f16 v42, v42, v131 op_sel:[0,0] op_sel_hi:[1,0]
        v_pk_mul_f16 v43, v43, v131 op_sel:[0,0] op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[112:119], v[40:43], v[80:83], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[40:43], v[88:91], v[120:127]
        // One mask reaches bytes zero and two of a word, so a register of the
        // operand holds contraction values zero and two rather than zero and one.
        // The activation tile is written in that same order, which is why no byte
        // shuffle appears here.
        v_and_or_b32 v40, v34, s22, v132
        v_lshrrev_b32 v146, 8, v34
        v_and_or_b32 v42, v35, s22, v132
        v_lshrrev_b32 v147, 8, v35
        v_and_or_b32 v41, v146, s22, v132
        v_and_or_b32 v43, v147, s22, v132
        // The seed's own value is removed before the scale is applied. Both
        // `1152 + q` and `q` are exact in half precision, so this subtraction is
        // exact, whereas scaling first cancels away most of a small weight.
        v_pk_add_f16 v40, v40, v133
        v_pk_add_f16 v41, v41, v133
        v_pk_add_f16 v42, v42, v133
        v_pk_add_f16 v43, v43, v133
        v_pk_mul_f16 v40, v40, v131 op_sel:[0,0] op_sel_hi:[1,0]
        v_pk_mul_f16 v41, v41, v131 op_sel:[0,0] op_sel_hi:[1,0]
        v_pk_mul_f16 v42, v42, v131 op_sel:[0,0] op_sel_hi:[1,0]
        v_pk_mul_f16 v43, v43, v131 op_sel:[0,0] op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[112:119], v[40:43], v[84:87], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[40:43], v[92:95], v[120:127]
        // One mask reaches bytes zero and two of a word, so a register of the
        // operand holds contraction values zero and two rather than zero and one.
        // The activation tile is written in that same order, which is why no byte
        // shuffle appears here.
        v_and_or_b32 v40, v36, s22, v132
        v_lshrrev_b32 v146, 8, v36
        v_and_or_b32 v42, v37, s22, v132
        v_lshrrev_b32 v147, 8, v37
        v_and_or_b32 v41, v146, s22, v132
        v_and_or_b32 v43, v147, s22, v132
        // The seed's own value is removed before the scale is applied. Both
        // `1152 + q` and `q` are exact in half precision, so this subtraction is
        // exact, whereas scaling first cancels away most of a small weight.
        v_pk_add_f16 v40, v40, v133
        v_pk_add_f16 v41, v41, v133
        v_pk_add_f16 v42, v42, v133
        v_pk_add_f16 v43, v43, v133
        v_pk_mul_f16 v40, v40, v131 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v41, v41, v131 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v42, v42, v131 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v43, v43, v131 op_sel:[0,1] op_sel_hi:[1,1]
        v_wmma_f32_16x16x16_f16 v[112:119], v[40:43], v[96:99], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[40:43], v[104:107], v[120:127]
        // One mask reaches bytes zero and two of a word, so a register of the
        // operand holds contraction values zero and two rather than zero and one.
        // The activation tile is written in that same order, which is why no byte
        // shuffle appears here.
        v_and_or_b32 v40, v38, s22, v132
        v_lshrrev_b32 v146, 8, v38
        v_and_or_b32 v42, v39, s22, v132
        v_lshrrev_b32 v147, 8, v39
        v_and_or_b32 v41, v146, s22, v132
        v_and_or_b32 v43, v147, s22, v132
        // The seed's own value is removed before the scale is applied. Both
        // `1152 + q` and `q` are exact in half precision, so this subtraction is
        // exact, whereas scaling first cancels away most of a small weight.
        v_pk_add_f16 v40, v40, v133
        v_pk_add_f16 v41, v41, v133
        v_pk_add_f16 v42, v42, v133
        v_pk_add_f16 v43, v43, v133
        v_pk_mul_f16 v40, v40, v131 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v41, v41, v131 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v42, v42, v131 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v43, v43, v131 op_sel:[0,1] op_sel_hi:[1,1]
        v_wmma_f32_16x16x16_f16 v[112:119], v[40:43], v[100:103], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[40:43], v[108:111], v[120:127]
        global_load_dwordx4 v[80:83], v136, s[8:9] offset:2048
        global_load_dwordx4 v[88:91], v137, s[8:9] offset:2048
        global_load_dwordx4 v[84:87], v136, s[8:9] offset:2560
        global_load_dwordx4 v[92:95], v137, s[8:9] offset:2560
        global_load_dwordx4 v[96:99], v136, s[8:9] offset:3072
        global_load_dwordx4 v[104:107], v137, s[8:9] offset:3072
        global_load_dwordx4 v[100:103], v136, s[8:9] offset:3584
        global_load_dwordx4 v[108:111], v137, s[8:9] offset:3584
        global_load_dwordx2 v[32:33], v135, s[6:7] offset:192
        global_load_dwordx2 v[34:35], v135, s[6:7] offset:208
        global_load_dwordx2 v[36:37], v135, s[6:7] offset:224
        global_load_dwordx2 v[38:39], v135, s[6:7] offset:240
        s_wait_alu 0xfffe
        s_add_u32 s21, s21, 1
        s_wait_alu 0xfffe
        s_add_u32 s24, s21, 1
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s24, s10
        s_cbranch_scc1 .Lsuperblock
.Llastblock:
        // the last super-block, which loads nothing past itself
        s_wait_loadcnt 0x10
        // this super-block's scales, the next one's landing behind them
        v_mov_b32 v128, v148
        v_mov_b32 v129, v149
        v_mov_b32 v130, v150
        v_mov_b32 v131, v151
        // One mask reaches bytes zero and two of a word, so a register of the
        // operand holds contraction values zero and two rather than zero and one.
        // The activation tile is written in that same order, which is why no byte
        // shuffle appears here.
        v_and_or_b32 v40, v8, s22, v132
        v_lshrrev_b32 v146, 8, v8
        v_and_or_b32 v42, v9, s22, v132
        v_lshrrev_b32 v147, 8, v9
        v_and_or_b32 v41, v146, s22, v132
        v_and_or_b32 v43, v147, s22, v132
        // The seed's own value is removed before the scale is applied. Both
        // `1152 + q` and `q` are exact in half precision, so this subtraction is
        // exact, whereas scaling first cancels away most of a small weight.
        v_pk_add_f16 v40, v40, v133
        v_pk_add_f16 v41, v41, v133
        v_pk_add_f16 v42, v42, v133
        v_pk_add_f16 v43, v43, v133
        v_pk_mul_f16 v40, v40, v128 op_sel:[0,0] op_sel_hi:[1,0]
        v_pk_mul_f16 v41, v41, v128 op_sel:[0,0] op_sel_hi:[1,0]
        v_pk_mul_f16 v42, v42, v128 op_sel:[0,0] op_sel_hi:[1,0]
        v_pk_mul_f16 v43, v43, v128 op_sel:[0,0] op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[112:119], v[40:43], v[48:51], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[40:43], v[56:59], v[120:127]
        // One mask reaches bytes zero and two of a word, so a register of the
        // operand holds contraction values zero and two rather than zero and one.
        // The activation tile is written in that same order, which is why no byte
        // shuffle appears here.
        v_and_or_b32 v40, v10, s22, v132
        v_lshrrev_b32 v146, 8, v10
        v_and_or_b32 v42, v11, s22, v132
        v_lshrrev_b32 v147, 8, v11
        v_and_or_b32 v41, v146, s22, v132
        v_and_or_b32 v43, v147, s22, v132
        // The seed's own value is removed before the scale is applied. Both
        // `1152 + q` and `q` are exact in half precision, so this subtraction is
        // exact, whereas scaling first cancels away most of a small weight.
        v_pk_add_f16 v40, v40, v133
        v_pk_add_f16 v41, v41, v133
        v_pk_add_f16 v42, v42, v133
        v_pk_add_f16 v43, v43, v133
        v_pk_mul_f16 v40, v40, v128 op_sel:[0,0] op_sel_hi:[1,0]
        v_pk_mul_f16 v41, v41, v128 op_sel:[0,0] op_sel_hi:[1,0]
        v_pk_mul_f16 v42, v42, v128 op_sel:[0,0] op_sel_hi:[1,0]
        v_pk_mul_f16 v43, v43, v128 op_sel:[0,0] op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[112:119], v[40:43], v[52:55], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[40:43], v[60:63], v[120:127]
        // One mask reaches bytes zero and two of a word, so a register of the
        // operand holds contraction values zero and two rather than zero and one.
        // The activation tile is written in that same order, which is why no byte
        // shuffle appears here.
        v_and_or_b32 v40, v12, s22, v132
        v_lshrrev_b32 v146, 8, v12
        v_and_or_b32 v42, v13, s22, v132
        v_lshrrev_b32 v147, 8, v13
        v_and_or_b32 v41, v146, s22, v132
        v_and_or_b32 v43, v147, s22, v132
        // The seed's own value is removed before the scale is applied. Both
        // `1152 + q` and `q` are exact in half precision, so this subtraction is
        // exact, whereas scaling first cancels away most of a small weight.
        v_pk_add_f16 v40, v40, v133
        v_pk_add_f16 v41, v41, v133
        v_pk_add_f16 v42, v42, v133
        v_pk_add_f16 v43, v43, v133
        v_pk_mul_f16 v40, v40, v128 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v41, v41, v128 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v42, v42, v128 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v43, v43, v128 op_sel:[0,1] op_sel_hi:[1,1]
        v_wmma_f32_16x16x16_f16 v[112:119], v[40:43], v[64:67], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[40:43], v[72:75], v[120:127]
        // One mask reaches bytes zero and two of a word, so a register of the
        // operand holds contraction values zero and two rather than zero and one.
        // The activation tile is written in that same order, which is why no byte
        // shuffle appears here.
        v_and_or_b32 v40, v14, s22, v132
        v_lshrrev_b32 v146, 8, v14
        v_and_or_b32 v42, v15, s22, v132
        v_lshrrev_b32 v147, 8, v15
        v_and_or_b32 v41, v146, s22, v132
        v_and_or_b32 v43, v147, s22, v132
        // The seed's own value is removed before the scale is applied. Both
        // `1152 + q` and `q` are exact in half precision, so this subtraction is
        // exact, whereas scaling first cancels away most of a small weight.
        v_pk_add_f16 v40, v40, v133
        v_pk_add_f16 v41, v41, v133
        v_pk_add_f16 v42, v42, v133
        v_pk_add_f16 v43, v43, v133
        v_pk_mul_f16 v40, v40, v128 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v41, v41, v128 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v42, v42, v128 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v43, v43, v128 op_sel:[0,1] op_sel_hi:[1,1]
        v_wmma_f32_16x16x16_f16 v[112:119], v[40:43], v[68:71], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[40:43], v[76:79], v[120:127]
        global_load_dwordx4 v[48:51], v138, s[8:9] offset:0
        global_load_dwordx4 v[56:59], v139, s[8:9] offset:0
        global_load_dwordx4 v[52:55], v138, s[8:9] offset:512
        global_load_dwordx4 v[60:63], v139, s[8:9] offset:512
        global_load_dwordx4 v[64:67], v138, s[8:9] offset:1024
        global_load_dwordx4 v[72:75], v139, s[8:9] offset:1024
        global_load_dwordx4 v[68:71], v138, s[8:9] offset:1536
        global_load_dwordx4 v[76:79], v139, s[8:9] offset:1536
        s_wait_loadcnt 0xc
        // One mask reaches bytes zero and two of a word, so a register of the
        // operand holds contraction values zero and two rather than zero and one.
        // The activation tile is written in that same order, which is why no byte
        // shuffle appears here.
        v_and_or_b32 v40, v16, s22, v132
        v_lshrrev_b32 v146, 8, v16
        v_and_or_b32 v42, v17, s22, v132
        v_lshrrev_b32 v147, 8, v17
        v_and_or_b32 v41, v146, s22, v132
        v_and_or_b32 v43, v147, s22, v132
        // The seed's own value is removed before the scale is applied. Both
        // `1152 + q` and `q` are exact in half precision, so this subtraction is
        // exact, whereas scaling first cancels away most of a small weight.
        v_pk_add_f16 v40, v40, v133
        v_pk_add_f16 v41, v41, v133
        v_pk_add_f16 v42, v42, v133
        v_pk_add_f16 v43, v43, v133
        v_pk_mul_f16 v40, v40, v129 op_sel:[0,0] op_sel_hi:[1,0]
        v_pk_mul_f16 v41, v41, v129 op_sel:[0,0] op_sel_hi:[1,0]
        v_pk_mul_f16 v42, v42, v129 op_sel:[0,0] op_sel_hi:[1,0]
        v_pk_mul_f16 v43, v43, v129 op_sel:[0,0] op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[112:119], v[40:43], v[80:83], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[40:43], v[88:91], v[120:127]
        // One mask reaches bytes zero and two of a word, so a register of the
        // operand holds contraction values zero and two rather than zero and one.
        // The activation tile is written in that same order, which is why no byte
        // shuffle appears here.
        v_and_or_b32 v40, v18, s22, v132
        v_lshrrev_b32 v146, 8, v18
        v_and_or_b32 v42, v19, s22, v132
        v_lshrrev_b32 v147, 8, v19
        v_and_or_b32 v41, v146, s22, v132
        v_and_or_b32 v43, v147, s22, v132
        // The seed's own value is removed before the scale is applied. Both
        // `1152 + q` and `q` are exact in half precision, so this subtraction is
        // exact, whereas scaling first cancels away most of a small weight.
        v_pk_add_f16 v40, v40, v133
        v_pk_add_f16 v41, v41, v133
        v_pk_add_f16 v42, v42, v133
        v_pk_add_f16 v43, v43, v133
        v_pk_mul_f16 v40, v40, v129 op_sel:[0,0] op_sel_hi:[1,0]
        v_pk_mul_f16 v41, v41, v129 op_sel:[0,0] op_sel_hi:[1,0]
        v_pk_mul_f16 v42, v42, v129 op_sel:[0,0] op_sel_hi:[1,0]
        v_pk_mul_f16 v43, v43, v129 op_sel:[0,0] op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[112:119], v[40:43], v[84:87], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[40:43], v[92:95], v[120:127]
        // One mask reaches bytes zero and two of a word, so a register of the
        // operand holds contraction values zero and two rather than zero and one.
        // The activation tile is written in that same order, which is why no byte
        // shuffle appears here.
        v_and_or_b32 v40, v20, s22, v132
        v_lshrrev_b32 v146, 8, v20
        v_and_or_b32 v42, v21, s22, v132
        v_lshrrev_b32 v147, 8, v21
        v_and_or_b32 v41, v146, s22, v132
        v_and_or_b32 v43, v147, s22, v132
        // The seed's own value is removed before the scale is applied. Both
        // `1152 + q` and `q` are exact in half precision, so this subtraction is
        // exact, whereas scaling first cancels away most of a small weight.
        v_pk_add_f16 v40, v40, v133
        v_pk_add_f16 v41, v41, v133
        v_pk_add_f16 v42, v42, v133
        v_pk_add_f16 v43, v43, v133
        v_pk_mul_f16 v40, v40, v129 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v41, v41, v129 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v42, v42, v129 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v43, v43, v129 op_sel:[0,1] op_sel_hi:[1,1]
        v_wmma_f32_16x16x16_f16 v[112:119], v[40:43], v[96:99], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[40:43], v[104:107], v[120:127]
        // One mask reaches bytes zero and two of a word, so a register of the
        // operand holds contraction values zero and two rather than zero and one.
        // The activation tile is written in that same order, which is why no byte
        // shuffle appears here.
        v_and_or_b32 v40, v22, s22, v132
        v_lshrrev_b32 v146, 8, v22
        v_and_or_b32 v42, v23, s22, v132
        v_lshrrev_b32 v147, 8, v23
        v_and_or_b32 v41, v146, s22, v132
        v_and_or_b32 v43, v147, s22, v132
        // The seed's own value is removed before the scale is applied. Both
        // `1152 + q` and `q` are exact in half precision, so this subtraction is
        // exact, whereas scaling first cancels away most of a small weight.
        v_pk_add_f16 v40, v40, v133
        v_pk_add_f16 v41, v41, v133
        v_pk_add_f16 v42, v42, v133
        v_pk_add_f16 v43, v43, v133
        v_pk_mul_f16 v40, v40, v129 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v41, v41, v129 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v42, v42, v129 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v43, v43, v129 op_sel:[0,1] op_sel_hi:[1,1]
        v_wmma_f32_16x16x16_f16 v[112:119], v[40:43], v[100:103], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[40:43], v[108:111], v[120:127]
        global_load_dwordx4 v[80:83], v138, s[8:9] offset:2048
        global_load_dwordx4 v[88:91], v139, s[8:9] offset:2048
        global_load_dwordx4 v[84:87], v138, s[8:9] offset:2560
        global_load_dwordx4 v[92:95], v139, s[8:9] offset:2560
        global_load_dwordx4 v[96:99], v138, s[8:9] offset:3072
        global_load_dwordx4 v[104:107], v139, s[8:9] offset:3072
        global_load_dwordx4 v[100:103], v138, s[8:9] offset:3584
        global_load_dwordx4 v[108:111], v139, s[8:9] offset:3584
        s_wait_loadcnt 0x8
        // One mask reaches bytes zero and two of a word, so a register of the
        // operand holds contraction values zero and two rather than zero and one.
        // The activation tile is written in that same order, which is why no byte
        // shuffle appears here.
        v_and_or_b32 v40, v24, s22, v132
        v_lshrrev_b32 v146, 8, v24
        v_and_or_b32 v42, v25, s22, v132
        v_lshrrev_b32 v147, 8, v25
        v_and_or_b32 v41, v146, s22, v132
        v_and_or_b32 v43, v147, s22, v132
        // The seed's own value is removed before the scale is applied. Both
        // `1152 + q` and `q` are exact in half precision, so this subtraction is
        // exact, whereas scaling first cancels away most of a small weight.
        v_pk_add_f16 v40, v40, v133
        v_pk_add_f16 v41, v41, v133
        v_pk_add_f16 v42, v42, v133
        v_pk_add_f16 v43, v43, v133
        v_pk_mul_f16 v40, v40, v130 op_sel:[0,0] op_sel_hi:[1,0]
        v_pk_mul_f16 v41, v41, v130 op_sel:[0,0] op_sel_hi:[1,0]
        v_pk_mul_f16 v42, v42, v130 op_sel:[0,0] op_sel_hi:[1,0]
        v_pk_mul_f16 v43, v43, v130 op_sel:[0,0] op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[112:119], v[40:43], v[48:51], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[40:43], v[56:59], v[120:127]
        // One mask reaches bytes zero and two of a word, so a register of the
        // operand holds contraction values zero and two rather than zero and one.
        // The activation tile is written in that same order, which is why no byte
        // shuffle appears here.
        v_and_or_b32 v40, v26, s22, v132
        v_lshrrev_b32 v146, 8, v26
        v_and_or_b32 v42, v27, s22, v132
        v_lshrrev_b32 v147, 8, v27
        v_and_or_b32 v41, v146, s22, v132
        v_and_or_b32 v43, v147, s22, v132
        // The seed's own value is removed before the scale is applied. Both
        // `1152 + q` and `q` are exact in half precision, so this subtraction is
        // exact, whereas scaling first cancels away most of a small weight.
        v_pk_add_f16 v40, v40, v133
        v_pk_add_f16 v41, v41, v133
        v_pk_add_f16 v42, v42, v133
        v_pk_add_f16 v43, v43, v133
        v_pk_mul_f16 v40, v40, v130 op_sel:[0,0] op_sel_hi:[1,0]
        v_pk_mul_f16 v41, v41, v130 op_sel:[0,0] op_sel_hi:[1,0]
        v_pk_mul_f16 v42, v42, v130 op_sel:[0,0] op_sel_hi:[1,0]
        v_pk_mul_f16 v43, v43, v130 op_sel:[0,0] op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[112:119], v[40:43], v[52:55], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[40:43], v[60:63], v[120:127]
        // One mask reaches bytes zero and two of a word, so a register of the
        // operand holds contraction values zero and two rather than zero and one.
        // The activation tile is written in that same order, which is why no byte
        // shuffle appears here.
        v_and_or_b32 v40, v28, s22, v132
        v_lshrrev_b32 v146, 8, v28
        v_and_or_b32 v42, v29, s22, v132
        v_lshrrev_b32 v147, 8, v29
        v_and_or_b32 v41, v146, s22, v132
        v_and_or_b32 v43, v147, s22, v132
        // The seed's own value is removed before the scale is applied. Both
        // `1152 + q` and `q` are exact in half precision, so this subtraction is
        // exact, whereas scaling first cancels away most of a small weight.
        v_pk_add_f16 v40, v40, v133
        v_pk_add_f16 v41, v41, v133
        v_pk_add_f16 v42, v42, v133
        v_pk_add_f16 v43, v43, v133
        v_pk_mul_f16 v40, v40, v130 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v41, v41, v130 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v42, v42, v130 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v43, v43, v130 op_sel:[0,1] op_sel_hi:[1,1]
        v_wmma_f32_16x16x16_f16 v[112:119], v[40:43], v[64:67], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[40:43], v[72:75], v[120:127]
        // One mask reaches bytes zero and two of a word, so a register of the
        // operand holds contraction values zero and two rather than zero and one.
        // The activation tile is written in that same order, which is why no byte
        // shuffle appears here.
        v_and_or_b32 v40, v30, s22, v132
        v_lshrrev_b32 v146, 8, v30
        v_and_or_b32 v42, v31, s22, v132
        v_lshrrev_b32 v147, 8, v31
        v_and_or_b32 v41, v146, s22, v132
        v_and_or_b32 v43, v147, s22, v132
        // The seed's own value is removed before the scale is applied. Both
        // `1152 + q` and `q` are exact in half precision, so this subtraction is
        // exact, whereas scaling first cancels away most of a small weight.
        v_pk_add_f16 v40, v40, v133
        v_pk_add_f16 v41, v41, v133
        v_pk_add_f16 v42, v42, v133
        v_pk_add_f16 v43, v43, v133
        v_pk_mul_f16 v40, v40, v130 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v41, v41, v130 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v42, v42, v130 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v43, v43, v130 op_sel:[0,1] op_sel_hi:[1,1]
        v_wmma_f32_16x16x16_f16 v[112:119], v[40:43], v[68:71], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[40:43], v[76:79], v[120:127]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        // One mask reaches bytes zero and two of a word, so a register of the
        // operand holds contraction values zero and two rather than zero and one.
        // The activation tile is written in that same order, which is why no byte
        // shuffle appears here.
        v_and_or_b32 v40, v32, s22, v132
        v_lshrrev_b32 v146, 8, v32
        v_and_or_b32 v42, v33, s22, v132
        v_lshrrev_b32 v147, 8, v33
        v_and_or_b32 v41, v146, s22, v132
        v_and_or_b32 v43, v147, s22, v132
        // The seed's own value is removed before the scale is applied. Both
        // `1152 + q` and `q` are exact in half precision, so this subtraction is
        // exact, whereas scaling first cancels away most of a small weight.
        v_pk_add_f16 v40, v40, v133
        v_pk_add_f16 v41, v41, v133
        v_pk_add_f16 v42, v42, v133
        v_pk_add_f16 v43, v43, v133
        v_pk_mul_f16 v40, v40, v131 op_sel:[0,0] op_sel_hi:[1,0]
        v_pk_mul_f16 v41, v41, v131 op_sel:[0,0] op_sel_hi:[1,0]
        v_pk_mul_f16 v42, v42, v131 op_sel:[0,0] op_sel_hi:[1,0]
        v_pk_mul_f16 v43, v43, v131 op_sel:[0,0] op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[112:119], v[40:43], v[80:83], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[40:43], v[88:91], v[120:127]
        // One mask reaches bytes zero and two of a word, so a register of the
        // operand holds contraction values zero and two rather than zero and one.
        // The activation tile is written in that same order, which is why no byte
        // shuffle appears here.
        v_and_or_b32 v40, v34, s22, v132
        v_lshrrev_b32 v146, 8, v34
        v_and_or_b32 v42, v35, s22, v132
        v_lshrrev_b32 v147, 8, v35
        v_and_or_b32 v41, v146, s22, v132
        v_and_or_b32 v43, v147, s22, v132
        // The seed's own value is removed before the scale is applied. Both
        // `1152 + q` and `q` are exact in half precision, so this subtraction is
        // exact, whereas scaling first cancels away most of a small weight.
        v_pk_add_f16 v40, v40, v133
        v_pk_add_f16 v41, v41, v133
        v_pk_add_f16 v42, v42, v133
        v_pk_add_f16 v43, v43, v133
        v_pk_mul_f16 v40, v40, v131 op_sel:[0,0] op_sel_hi:[1,0]
        v_pk_mul_f16 v41, v41, v131 op_sel:[0,0] op_sel_hi:[1,0]
        v_pk_mul_f16 v42, v42, v131 op_sel:[0,0] op_sel_hi:[1,0]
        v_pk_mul_f16 v43, v43, v131 op_sel:[0,0] op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[112:119], v[40:43], v[84:87], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[40:43], v[92:95], v[120:127]
        // One mask reaches bytes zero and two of a word, so a register of the
        // operand holds contraction values zero and two rather than zero and one.
        // The activation tile is written in that same order, which is why no byte
        // shuffle appears here.
        v_and_or_b32 v40, v36, s22, v132
        v_lshrrev_b32 v146, 8, v36
        v_and_or_b32 v42, v37, s22, v132
        v_lshrrev_b32 v147, 8, v37
        v_and_or_b32 v41, v146, s22, v132
        v_and_or_b32 v43, v147, s22, v132
        // The seed's own value is removed before the scale is applied. Both
        // `1152 + q` and `q` are exact in half precision, so this subtraction is
        // exact, whereas scaling first cancels away most of a small weight.
        v_pk_add_f16 v40, v40, v133
        v_pk_add_f16 v41, v41, v133
        v_pk_add_f16 v42, v42, v133
        v_pk_add_f16 v43, v43, v133
        v_pk_mul_f16 v40, v40, v131 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v41, v41, v131 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v42, v42, v131 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v43, v43, v131 op_sel:[0,1] op_sel_hi:[1,1]
        v_wmma_f32_16x16x16_f16 v[112:119], v[40:43], v[96:99], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[40:43], v[104:107], v[120:127]
        // One mask reaches bytes zero and two of a word, so a register of the
        // operand holds contraction values zero and two rather than zero and one.
        // The activation tile is written in that same order, which is why no byte
        // shuffle appears here.
        v_and_or_b32 v40, v38, s22, v132
        v_lshrrev_b32 v146, 8, v38
        v_and_or_b32 v42, v39, s22, v132
        v_lshrrev_b32 v147, 8, v39
        v_and_or_b32 v41, v146, s22, v132
        v_and_or_b32 v43, v147, s22, v132
        // The seed's own value is removed before the scale is applied. Both
        // `1152 + q` and `q` are exact in half precision, so this subtraction is
        // exact, whereas scaling first cancels away most of a small weight.
        v_pk_add_f16 v40, v40, v133
        v_pk_add_f16 v41, v41, v133
        v_pk_add_f16 v42, v42, v133
        v_pk_add_f16 v43, v43, v133
        v_pk_mul_f16 v40, v40, v131 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v41, v41, v131 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v42, v42, v131 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v43, v43, v131 op_sel:[0,1] op_sel_hi:[1,1]
        v_wmma_f32_16x16x16_f16 v[112:119], v[40:43], v[100:103], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[40:43], v[108:111], v[120:127]
        s_cmp_eq_u32 s58, 0
        s_cbranch_scc1 .Lrows_out
        // VoxOps' denormal mode for the epilogue's arithmetic
        s_denorm_mode 0xf
        s_mov_b32 s59, exec_lo
        s_cmp_eq_u32 s58, 1
        s_cbranch_scc0 .Lepilogue_rope
        s_lshl_b32 s60, s48, 5
        v_add_nc_u32 v8, v141, v3
        v_cmp_gt_u32 vcc_lo, s45, v8
        s_and_b32 exec_lo, s59, vcc_lo
        // j: the tile's first pair, the lane's four from it
        v_lshrrev_b32 v9, 4, v140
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
        v_add_nc_u32 v8, v141, v3
        v_add_nc_u32 v8, 16, v8
        v_cmp_gt_u32 vcc_lo, s45, v8
        s_and_b32 exec_lo, s59, vcc_lo
        // j: the tile's first pair, the lane's four from it
        v_lshrrev_b32 v9, 4, v140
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
        s_branch .Lepilogue_done
.Lepilogue_rope:
        v_add_nc_u32 v13, 0, v140
        v_add_nc_u32 v8, v141, v3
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
        v_add_nc_u32 v8, v141, v3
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
.Lepilogue_done:
        s_mov_b32 exec_lo, s59
        s_branch .Lepilogue_end
.Lrows_out:
        // the result, token major
        v_lshlrev_b32 v144, 3, v4
        v_add_u32 v142, v141, v3
        v_mul_lo_u32 v142, s11, v142
        v_add_u32 v143, v140, v144
        v_add_u32 v142, v143, v142
        v_lshlrev_b32 v142, 2, v142
        global_store_dwordx4 v142, v[112:115], s[4:5]
        global_store_dwordx4 v142, v[116:119], s[4:5] offset:16
        v_add_u32 v142, v141, v3
        v_add_u32 v142, 16, v142
        v_mul_lo_u32 v142, s11, v142
        v_add_u32 v143, v140, v144
        v_add_u32 v142, v143, v142
        v_lshlrev_b32 v142, 2, v142
        global_store_dwordx4 v142, v[120:123], s[4:5]
        global_store_dwordx4 v142, v[124:127], s[4:5] offset:16
        // **the same rows into the mirror** (the pair scaling series of 2026-12-12), the tile's tokens below the
        // mirror's (the pass's real rows), as f32 rows or, under the BF16 exchange, two bytes a value at half the offset
        s_mov_b32 s36, exec_lo
        s_cmp_eq_u64 s[34:35], 0
        s_cbranch_scc1 .Lnomirror
        s_bitcmp1_b32 s33, 31
        s_cbranch_scc1 .Lmirrorbf16
        s_mov_b32 exec_lo, s36
        v_add_u32 v142, v141, v3
        v_cmp_gt_u32 vcc_lo, s33, v142
        s_and_b32 exec_lo, s36, vcc_lo
        v_mul_lo_u32 v142, s11, v142
        v_add_u32 v143, v140, v144
        v_add_u32 v142, v143, v142
        v_lshlrev_b32 v142, 2, v142
        global_store_dwordx4 v142, v[112:115], s[34:35]
        global_store_dwordx4 v142, v[116:119], s[34:35] offset:16
        s_mov_b32 exec_lo, s36
        v_add_u32 v142, v141, v3
        v_add_u32 v142, 16, v142
        v_cmp_gt_u32 vcc_lo, s33, v142
        s_and_b32 exec_lo, s36, vcc_lo
        v_mul_lo_u32 v142, s11, v142
        v_add_u32 v143, v140, v144
        v_add_u32 v142, v143, v142
        v_lshlrev_b32 v142, 2, v142
        global_store_dwordx4 v142, v[120:123], s[34:35]
        global_store_dwordx4 v142, v[124:127], s[34:35] offset:16
        s_branch .Lnomirror
        // the BF16 exchange: each value rounded to BF16, two bytes a value (MIRROR_BF16)
.Lmirrorbf16:
        s_bitset0_b32 s33, 31
        s_mov_b32 exec_lo, s36
        v_add_u32 v142, v141, v3
        v_cmp_gt_u32 vcc_lo, s33, v142
        s_and_b32 exec_lo, s36, vcc_lo
        v_mul_lo_u32 v142, s11, v142
        v_add_u32 v143, v140, v144
        v_add_u32 v142, v143, v142
        v_lshlrev_b32 v142, 2, v142
        v_bfe_u32 v128, v112, 16, 1
        v_add3_u32 v128, v112, v128, 0x7fff
        v_cmp_u_f32 vcc_lo, v112, v112
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v128, v128, 0x7fc00000, vcc_lo
        v_bfe_u32 v129, v113, 16, 1
        v_add3_u32 v129, v113, v129, 0x7fff
        v_cmp_u_f32 vcc_lo, v113, v113
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v129, v129, 0x7fc00000, vcc_lo
        v_perm_b32 v112, v129, v128, 0x7060302
        v_bfe_u32 v128, v114, 16, 1
        v_add3_u32 v128, v114, v128, 0x7fff
        v_cmp_u_f32 vcc_lo, v114, v114
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v128, v128, 0x7fc00000, vcc_lo
        v_bfe_u32 v129, v115, 16, 1
        v_add3_u32 v129, v115, v129, 0x7fff
        v_cmp_u_f32 vcc_lo, v115, v115
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v129, v129, 0x7fc00000, vcc_lo
        v_perm_b32 v113, v129, v128, 0x7060302
        v_bfe_u32 v128, v116, 16, 1
        v_add3_u32 v128, v116, v128, 0x7fff
        v_cmp_u_f32 vcc_lo, v116, v116
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v128, v128, 0x7fc00000, vcc_lo
        v_bfe_u32 v129, v117, 16, 1
        v_add3_u32 v129, v117, v129, 0x7fff
        v_cmp_u_f32 vcc_lo, v117, v117
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v129, v129, 0x7fc00000, vcc_lo
        v_perm_b32 v114, v129, v128, 0x7060302
        v_bfe_u32 v128, v118, 16, 1
        v_add3_u32 v128, v118, v128, 0x7fff
        v_cmp_u_f32 vcc_lo, v118, v118
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v128, v128, 0x7fc00000, vcc_lo
        v_bfe_u32 v129, v119, 16, 1
        v_add3_u32 v129, v119, v129, 0x7fff
        v_cmp_u_f32 vcc_lo, v119, v119
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v129, v129, 0x7fc00000, vcc_lo
        v_perm_b32 v115, v129, v128, 0x7060302
        v_lshrrev_b32 v142, 1, v142
        global_store_dwordx4 v142, v[112:115], s[34:35]
        s_mov_b32 exec_lo, s36
        v_add_u32 v142, v141, v3
        v_add_u32 v142, 16, v142
        v_cmp_gt_u32 vcc_lo, s33, v142
        s_and_b32 exec_lo, s36, vcc_lo
        v_mul_lo_u32 v142, s11, v142
        v_add_u32 v143, v140, v144
        v_add_u32 v142, v143, v142
        v_lshlrev_b32 v142, 2, v142
        v_bfe_u32 v128, v120, 16, 1
        v_add3_u32 v128, v120, v128, 0x7fff
        v_cmp_u_f32 vcc_lo, v120, v120
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v128, v128, 0x7fc00000, vcc_lo
        v_bfe_u32 v129, v121, 16, 1
        v_add3_u32 v129, v121, v129, 0x7fff
        v_cmp_u_f32 vcc_lo, v121, v121
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v129, v129, 0x7fc00000, vcc_lo
        v_perm_b32 v120, v129, v128, 0x7060302
        v_bfe_u32 v128, v122, 16, 1
        v_add3_u32 v128, v122, v128, 0x7fff
        v_cmp_u_f32 vcc_lo, v122, v122
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v128, v128, 0x7fc00000, vcc_lo
        v_bfe_u32 v129, v123, 16, 1
        v_add3_u32 v129, v123, v129, 0x7fff
        v_cmp_u_f32 vcc_lo, v123, v123
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v129, v129, 0x7fc00000, vcc_lo
        v_perm_b32 v121, v129, v128, 0x7060302
        v_bfe_u32 v128, v124, 16, 1
        v_add3_u32 v128, v124, v128, 0x7fff
        v_cmp_u_f32 vcc_lo, v124, v124
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v128, v128, 0x7fc00000, vcc_lo
        v_bfe_u32 v129, v125, 16, 1
        v_add3_u32 v129, v125, v129, 0x7fff
        v_cmp_u_f32 vcc_lo, v125, v125
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v129, v129, 0x7fc00000, vcc_lo
        v_perm_b32 v122, v129, v128, 0x7060302
        v_bfe_u32 v128, v126, 16, 1
        v_add3_u32 v128, v126, v128, 0x7fff
        v_cmp_u_f32 vcc_lo, v126, v126
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v128, v128, 0x7fc00000, vcc_lo
        v_bfe_u32 v129, v127, 16, 1
        v_add3_u32 v129, v127, v129, 0x7fff
        v_cmp_u_f32 vcc_lo, v127, v127
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v129, v129, 0x7fc00000, vcc_lo
        v_perm_b32 v123, v129, v128, 0x7060302
        v_lshrrev_b32 v142, 1, v142
        global_store_dwordx4 v142, v[120:123], s[34:35]
.Lnomirror:
        s_mov_b32 exec_lo, s36
.Lepilogue_end:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_endpgm
