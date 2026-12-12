// =============================================================================
// File: q8_gemm_f16_t16_gfx1201_v1.s
// Description: gfx1201 Q8_0 matrix product on half-precision WMMA. The resident layout is ours: a stored Q8_0 block is thirty-four bytes and has no alignment a vector load can use, so a step is rewritten as eight scales followed by the two hundred and fifty-six bytes they scale, which keeps a row a single stream. A biased byte placed in the mantissa of a half reads back as 1152 + q exactly, so the whole dequantization is one mask, one subtraction and one scale.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj q8_gemm_f16_t16_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx2 s[12:13], s[0:1], 0x20
        s_load_dword s25, s[0:1], 0x78
        s_load_dwordx2 s[38:39], s[0:1], 0x80
        // s[34:35] the mirror (zero none), s33 its tokens and the BF16 exchange's bit
        s_load_dwordx2 s[34:35], s[0:1], 0x70
        s_load_dword s33, s[0:1], 0x6c
        s_wait_kmcnt 0x0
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
        s_lshl_b32 s19, s15, 4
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
        v_and_b32 v100, 7, v2
        v_mul_u32_u24 v98, 16, v100
        v_add_u32 v98, s17, v98
        v_lshrrev_b32 v99, 3, v2
        v_mul_u32_u24 v99, 16, v99
        v_add_u32 v99, s19, v99
        v_mov_b32 v92, 0x64006400
        v_mov_b32 v93, 0xe480e480
        v_lshlrev_b32 v101, 3, v4
        v_add_u32 v100, 0, v3
        v_add_u32 v100, v98, v100
        v_lshrrev_b32 v104, s25, v100
        v_mul_lo_u32 v94, s23, v104
        v_and_b32 v104, s27, v100
        v_mul_u32_u24 v104, 272, v104
        v_add_u32 v94, v104, v94
        v_add_u32 v95, v101, v94
        v_add_u32 v95, 16, v95
        // The activation tile is stored lane-major: the sixteen bytes one lane reads for one
        // matrix step sit at sixteen times the lane inside a five-hundred-and-twelve-byte
        // tile, so one instruction fetches that whole tile rather than sixteen rows.
        v_lshlrev_b32 v102, 4, v1
        v_lshrrev_b32 v103, 4, v99
        v_add_u32 v100, 0, v103
        v_mul_lo_u32 v96, s20, v100
        v_add_u32 v96, v102, v96
        v_add_u32 v97, 0x1000, v96
        v_mov_b32 v80, 0
        v_mov_b32 v81, 0
        v_mov_b32 v82, 0
        v_mov_b32 v83, 0
        v_mov_b32 v84, 0
        v_mov_b32 v85, 0
        v_mov_b32 v86, 0
        v_mov_b32 v87, 0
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
        global_load_dwordx4 v[88:91], v94, s[6:7]
        // the whole super-block's weights, issued before any of them is waited on
        global_load_dwordx2 v[8:9], v95, s[6:7] offset:0
        global_load_dwordx2 v[10:11], v95, s[6:7] offset:16
        global_load_dwordx2 v[12:13], v95, s[6:7] offset:32
        global_load_dwordx2 v[14:15], v95, s[6:7] offset:48
        global_load_dwordx2 v[16:17], v95, s[6:7] offset:64
        global_load_dwordx2 v[18:19], v95, s[6:7] offset:80
        global_load_dwordx2 v[20:21], v95, s[6:7] offset:96
        global_load_dwordx2 v[22:23], v95, s[6:7] offset:112
        global_load_dwordx2 v[24:25], v95, s[6:7] offset:128
        global_load_dwordx2 v[26:27], v95, s[6:7] offset:144
        global_load_dwordx2 v[28:29], v95, s[6:7] offset:160
        global_load_dwordx2 v[30:31], v95, s[6:7] offset:176
        global_load_dwordx2 v[32:33], v95, s[6:7] offset:192
        global_load_dwordx2 v[34:35], v95, s[6:7] offset:208
        global_load_dwordx2 v[36:37], v95, s[6:7] offset:224
        global_load_dwordx2 v[38:39], v95, s[6:7] offset:240
        // eight blocks of thirty-two, two matrix steps each
        // this bank's sub-blocks, and the only stop they will need
        global_load_dwordx4 v[48:51], v96, s[8:9] offset:0
        global_load_dwordx4 v[52:55], v96, s[8:9] offset:512
        global_load_dwordx4 v[56:59], v96, s[8:9] offset:1024
        global_load_dwordx4 v[60:63], v96, s[8:9] offset:1536
        global_load_dwordx4 v[64:67], v96, s[8:9] offset:2048
        global_load_dwordx4 v[68:71], v96, s[8:9] offset:2560
        global_load_dwordx4 v[72:75], v96, s[8:9] offset:3072
        global_load_dwordx4 v[76:79], v96, s[8:9] offset:3584
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        // One mask reaches bytes zero and two of a word, so a register of the
        // operand holds contraction values zero and two rather than zero and one.
        // The activation tile is written in that same order, which is why no byte
        // shuffle appears here.
        v_and_or_b32 v40, v8, s22, v92
        v_lshrrev_b32 v104, 8, v8
        v_and_or_b32 v42, v9, s22, v92
        v_lshrrev_b32 v105, 8, v9
        v_and_or_b32 v41, v104, s22, v92
        v_and_or_b32 v43, v105, s22, v92
        // The seed's own value is removed before the scale is applied. Both
        // `1152 + q` and `q` are exact in half precision, so this subtraction is
        // exact, whereas scaling first cancels away most of a small weight.
        v_pk_add_f16 v40, v40, v93
        v_pk_add_f16 v41, v41, v93
        v_pk_add_f16 v42, v42, v93
        v_pk_add_f16 v43, v43, v93
        v_pk_mul_f16 v40, v40, v88 op_sel:[0,0] op_sel_hi:[1,0]
        v_pk_mul_f16 v41, v41, v88 op_sel:[0,0] op_sel_hi:[1,0]
        v_pk_mul_f16 v42, v42, v88 op_sel:[0,0] op_sel_hi:[1,0]
        v_pk_mul_f16 v43, v43, v88 op_sel:[0,0] op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[80:87], v[40:43], v[48:51], v[80:87]
        // One mask reaches bytes zero and two of a word, so a register of the
        // operand holds contraction values zero and two rather than zero and one.
        // The activation tile is written in that same order, which is why no byte
        // shuffle appears here.
        v_and_or_b32 v40, v10, s22, v92
        v_lshrrev_b32 v104, 8, v10
        v_and_or_b32 v42, v11, s22, v92
        v_lshrrev_b32 v105, 8, v11
        v_and_or_b32 v41, v104, s22, v92
        v_and_or_b32 v43, v105, s22, v92
        // The seed's own value is removed before the scale is applied. Both
        // `1152 + q` and `q` are exact in half precision, so this subtraction is
        // exact, whereas scaling first cancels away most of a small weight.
        v_pk_add_f16 v40, v40, v93
        v_pk_add_f16 v41, v41, v93
        v_pk_add_f16 v42, v42, v93
        v_pk_add_f16 v43, v43, v93
        v_pk_mul_f16 v40, v40, v88 op_sel:[0,0] op_sel_hi:[1,0]
        v_pk_mul_f16 v41, v41, v88 op_sel:[0,0] op_sel_hi:[1,0]
        v_pk_mul_f16 v42, v42, v88 op_sel:[0,0] op_sel_hi:[1,0]
        v_pk_mul_f16 v43, v43, v88 op_sel:[0,0] op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[80:87], v[40:43], v[52:55], v[80:87]
        // One mask reaches bytes zero and two of a word, so a register of the
        // operand holds contraction values zero and two rather than zero and one.
        // The activation tile is written in that same order, which is why no byte
        // shuffle appears here.
        v_and_or_b32 v40, v12, s22, v92
        v_lshrrev_b32 v104, 8, v12
        v_and_or_b32 v42, v13, s22, v92
        v_lshrrev_b32 v105, 8, v13
        v_and_or_b32 v41, v104, s22, v92
        v_and_or_b32 v43, v105, s22, v92
        // The seed's own value is removed before the scale is applied. Both
        // `1152 + q` and `q` are exact in half precision, so this subtraction is
        // exact, whereas scaling first cancels away most of a small weight.
        v_pk_add_f16 v40, v40, v93
        v_pk_add_f16 v41, v41, v93
        v_pk_add_f16 v42, v42, v93
        v_pk_add_f16 v43, v43, v93
        v_pk_mul_f16 v40, v40, v88 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v41, v41, v88 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v42, v42, v88 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v43, v43, v88 op_sel:[0,1] op_sel_hi:[1,1]
        v_wmma_f32_16x16x16_f16 v[80:87], v[40:43], v[56:59], v[80:87]
        // One mask reaches bytes zero and two of a word, so a register of the
        // operand holds contraction values zero and two rather than zero and one.
        // The activation tile is written in that same order, which is why no byte
        // shuffle appears here.
        v_and_or_b32 v40, v14, s22, v92
        v_lshrrev_b32 v104, 8, v14
        v_and_or_b32 v42, v15, s22, v92
        v_lshrrev_b32 v105, 8, v15
        v_and_or_b32 v41, v104, s22, v92
        v_and_or_b32 v43, v105, s22, v92
        // The seed's own value is removed before the scale is applied. Both
        // `1152 + q` and `q` are exact in half precision, so this subtraction is
        // exact, whereas scaling first cancels away most of a small weight.
        v_pk_add_f16 v40, v40, v93
        v_pk_add_f16 v41, v41, v93
        v_pk_add_f16 v42, v42, v93
        v_pk_add_f16 v43, v43, v93
        v_pk_mul_f16 v40, v40, v88 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v41, v41, v88 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v42, v42, v88 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v43, v43, v88 op_sel:[0,1] op_sel_hi:[1,1]
        v_wmma_f32_16x16x16_f16 v[80:87], v[40:43], v[60:63], v[80:87]
        // One mask reaches bytes zero and two of a word, so a register of the
        // operand holds contraction values zero and two rather than zero and one.
        // The activation tile is written in that same order, which is why no byte
        // shuffle appears here.
        v_and_or_b32 v40, v16, s22, v92
        v_lshrrev_b32 v104, 8, v16
        v_and_or_b32 v42, v17, s22, v92
        v_lshrrev_b32 v105, 8, v17
        v_and_or_b32 v41, v104, s22, v92
        v_and_or_b32 v43, v105, s22, v92
        // The seed's own value is removed before the scale is applied. Both
        // `1152 + q` and `q` are exact in half precision, so this subtraction is
        // exact, whereas scaling first cancels away most of a small weight.
        v_pk_add_f16 v40, v40, v93
        v_pk_add_f16 v41, v41, v93
        v_pk_add_f16 v42, v42, v93
        v_pk_add_f16 v43, v43, v93
        v_pk_mul_f16 v40, v40, v89 op_sel:[0,0] op_sel_hi:[1,0]
        v_pk_mul_f16 v41, v41, v89 op_sel:[0,0] op_sel_hi:[1,0]
        v_pk_mul_f16 v42, v42, v89 op_sel:[0,0] op_sel_hi:[1,0]
        v_pk_mul_f16 v43, v43, v89 op_sel:[0,0] op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[80:87], v[40:43], v[64:67], v[80:87]
        // One mask reaches bytes zero and two of a word, so a register of the
        // operand holds contraction values zero and two rather than zero and one.
        // The activation tile is written in that same order, which is why no byte
        // shuffle appears here.
        v_and_or_b32 v40, v18, s22, v92
        v_lshrrev_b32 v104, 8, v18
        v_and_or_b32 v42, v19, s22, v92
        v_lshrrev_b32 v105, 8, v19
        v_and_or_b32 v41, v104, s22, v92
        v_and_or_b32 v43, v105, s22, v92
        // The seed's own value is removed before the scale is applied. Both
        // `1152 + q` and `q` are exact in half precision, so this subtraction is
        // exact, whereas scaling first cancels away most of a small weight.
        v_pk_add_f16 v40, v40, v93
        v_pk_add_f16 v41, v41, v93
        v_pk_add_f16 v42, v42, v93
        v_pk_add_f16 v43, v43, v93
        v_pk_mul_f16 v40, v40, v89 op_sel:[0,0] op_sel_hi:[1,0]
        v_pk_mul_f16 v41, v41, v89 op_sel:[0,0] op_sel_hi:[1,0]
        v_pk_mul_f16 v42, v42, v89 op_sel:[0,0] op_sel_hi:[1,0]
        v_pk_mul_f16 v43, v43, v89 op_sel:[0,0] op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[80:87], v[40:43], v[68:71], v[80:87]
        // One mask reaches bytes zero and two of a word, so a register of the
        // operand holds contraction values zero and two rather than zero and one.
        // The activation tile is written in that same order, which is why no byte
        // shuffle appears here.
        v_and_or_b32 v40, v20, s22, v92
        v_lshrrev_b32 v104, 8, v20
        v_and_or_b32 v42, v21, s22, v92
        v_lshrrev_b32 v105, 8, v21
        v_and_or_b32 v41, v104, s22, v92
        v_and_or_b32 v43, v105, s22, v92
        // The seed's own value is removed before the scale is applied. Both
        // `1152 + q` and `q` are exact in half precision, so this subtraction is
        // exact, whereas scaling first cancels away most of a small weight.
        v_pk_add_f16 v40, v40, v93
        v_pk_add_f16 v41, v41, v93
        v_pk_add_f16 v42, v42, v93
        v_pk_add_f16 v43, v43, v93
        v_pk_mul_f16 v40, v40, v89 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v41, v41, v89 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v42, v42, v89 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v43, v43, v89 op_sel:[0,1] op_sel_hi:[1,1]
        v_wmma_f32_16x16x16_f16 v[80:87], v[40:43], v[72:75], v[80:87]
        // One mask reaches bytes zero and two of a word, so a register of the
        // operand holds contraction values zero and two rather than zero and one.
        // The activation tile is written in that same order, which is why no byte
        // shuffle appears here.
        v_and_or_b32 v40, v22, s22, v92
        v_lshrrev_b32 v104, 8, v22
        v_and_or_b32 v42, v23, s22, v92
        v_lshrrev_b32 v105, 8, v23
        v_and_or_b32 v41, v104, s22, v92
        v_and_or_b32 v43, v105, s22, v92
        // The seed's own value is removed before the scale is applied. Both
        // `1152 + q` and `q` are exact in half precision, so this subtraction is
        // exact, whereas scaling first cancels away most of a small weight.
        v_pk_add_f16 v40, v40, v93
        v_pk_add_f16 v41, v41, v93
        v_pk_add_f16 v42, v42, v93
        v_pk_add_f16 v43, v43, v93
        v_pk_mul_f16 v40, v40, v89 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v41, v41, v89 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v42, v42, v89 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v43, v43, v89 op_sel:[0,1] op_sel_hi:[1,1]
        v_wmma_f32_16x16x16_f16 v[80:87], v[40:43], v[76:79], v[80:87]
        // this bank's sub-blocks, and the only stop they will need
        global_load_dwordx4 v[48:51], v97, s[8:9] offset:0
        global_load_dwordx4 v[52:55], v97, s[8:9] offset:512
        global_load_dwordx4 v[56:59], v97, s[8:9] offset:1024
        global_load_dwordx4 v[60:63], v97, s[8:9] offset:1536
        global_load_dwordx4 v[64:67], v97, s[8:9] offset:2048
        global_load_dwordx4 v[68:71], v97, s[8:9] offset:2560
        global_load_dwordx4 v[72:75], v97, s[8:9] offset:3072
        global_load_dwordx4 v[76:79], v97, s[8:9] offset:3584
        s_wait_loadcnt 0x0
        // One mask reaches bytes zero and two of a word, so a register of the
        // operand holds contraction values zero and two rather than zero and one.
        // The activation tile is written in that same order, which is why no byte
        // shuffle appears here.
        v_and_or_b32 v40, v24, s22, v92
        v_lshrrev_b32 v104, 8, v24
        v_and_or_b32 v42, v25, s22, v92
        v_lshrrev_b32 v105, 8, v25
        v_and_or_b32 v41, v104, s22, v92
        v_and_or_b32 v43, v105, s22, v92
        // The seed's own value is removed before the scale is applied. Both
        // `1152 + q` and `q` are exact in half precision, so this subtraction is
        // exact, whereas scaling first cancels away most of a small weight.
        v_pk_add_f16 v40, v40, v93
        v_pk_add_f16 v41, v41, v93
        v_pk_add_f16 v42, v42, v93
        v_pk_add_f16 v43, v43, v93
        v_pk_mul_f16 v40, v40, v90 op_sel:[0,0] op_sel_hi:[1,0]
        v_pk_mul_f16 v41, v41, v90 op_sel:[0,0] op_sel_hi:[1,0]
        v_pk_mul_f16 v42, v42, v90 op_sel:[0,0] op_sel_hi:[1,0]
        v_pk_mul_f16 v43, v43, v90 op_sel:[0,0] op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[80:87], v[40:43], v[48:51], v[80:87]
        // One mask reaches bytes zero and two of a word, so a register of the
        // operand holds contraction values zero and two rather than zero and one.
        // The activation tile is written in that same order, which is why no byte
        // shuffle appears here.
        v_and_or_b32 v40, v26, s22, v92
        v_lshrrev_b32 v104, 8, v26
        v_and_or_b32 v42, v27, s22, v92
        v_lshrrev_b32 v105, 8, v27
        v_and_or_b32 v41, v104, s22, v92
        v_and_or_b32 v43, v105, s22, v92
        // The seed's own value is removed before the scale is applied. Both
        // `1152 + q` and `q` are exact in half precision, so this subtraction is
        // exact, whereas scaling first cancels away most of a small weight.
        v_pk_add_f16 v40, v40, v93
        v_pk_add_f16 v41, v41, v93
        v_pk_add_f16 v42, v42, v93
        v_pk_add_f16 v43, v43, v93
        v_pk_mul_f16 v40, v40, v90 op_sel:[0,0] op_sel_hi:[1,0]
        v_pk_mul_f16 v41, v41, v90 op_sel:[0,0] op_sel_hi:[1,0]
        v_pk_mul_f16 v42, v42, v90 op_sel:[0,0] op_sel_hi:[1,0]
        v_pk_mul_f16 v43, v43, v90 op_sel:[0,0] op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[80:87], v[40:43], v[52:55], v[80:87]
        // One mask reaches bytes zero and two of a word, so a register of the
        // operand holds contraction values zero and two rather than zero and one.
        // The activation tile is written in that same order, which is why no byte
        // shuffle appears here.
        v_and_or_b32 v40, v28, s22, v92
        v_lshrrev_b32 v104, 8, v28
        v_and_or_b32 v42, v29, s22, v92
        v_lshrrev_b32 v105, 8, v29
        v_and_or_b32 v41, v104, s22, v92
        v_and_or_b32 v43, v105, s22, v92
        // The seed's own value is removed before the scale is applied. Both
        // `1152 + q` and `q` are exact in half precision, so this subtraction is
        // exact, whereas scaling first cancels away most of a small weight.
        v_pk_add_f16 v40, v40, v93
        v_pk_add_f16 v41, v41, v93
        v_pk_add_f16 v42, v42, v93
        v_pk_add_f16 v43, v43, v93
        v_pk_mul_f16 v40, v40, v90 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v41, v41, v90 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v42, v42, v90 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v43, v43, v90 op_sel:[0,1] op_sel_hi:[1,1]
        v_wmma_f32_16x16x16_f16 v[80:87], v[40:43], v[56:59], v[80:87]
        // One mask reaches bytes zero and two of a word, so a register of the
        // operand holds contraction values zero and two rather than zero and one.
        // The activation tile is written in that same order, which is why no byte
        // shuffle appears here.
        v_and_or_b32 v40, v30, s22, v92
        v_lshrrev_b32 v104, 8, v30
        v_and_or_b32 v42, v31, s22, v92
        v_lshrrev_b32 v105, 8, v31
        v_and_or_b32 v41, v104, s22, v92
        v_and_or_b32 v43, v105, s22, v92
        // The seed's own value is removed before the scale is applied. Both
        // `1152 + q` and `q` are exact in half precision, so this subtraction is
        // exact, whereas scaling first cancels away most of a small weight.
        v_pk_add_f16 v40, v40, v93
        v_pk_add_f16 v41, v41, v93
        v_pk_add_f16 v42, v42, v93
        v_pk_add_f16 v43, v43, v93
        v_pk_mul_f16 v40, v40, v90 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v41, v41, v90 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v42, v42, v90 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v43, v43, v90 op_sel:[0,1] op_sel_hi:[1,1]
        v_wmma_f32_16x16x16_f16 v[80:87], v[40:43], v[60:63], v[80:87]
        // One mask reaches bytes zero and two of a word, so a register of the
        // operand holds contraction values zero and two rather than zero and one.
        // The activation tile is written in that same order, which is why no byte
        // shuffle appears here.
        v_and_or_b32 v40, v32, s22, v92
        v_lshrrev_b32 v104, 8, v32
        v_and_or_b32 v42, v33, s22, v92
        v_lshrrev_b32 v105, 8, v33
        v_and_or_b32 v41, v104, s22, v92
        v_and_or_b32 v43, v105, s22, v92
        // The seed's own value is removed before the scale is applied. Both
        // `1152 + q` and `q` are exact in half precision, so this subtraction is
        // exact, whereas scaling first cancels away most of a small weight.
        v_pk_add_f16 v40, v40, v93
        v_pk_add_f16 v41, v41, v93
        v_pk_add_f16 v42, v42, v93
        v_pk_add_f16 v43, v43, v93
        v_pk_mul_f16 v40, v40, v91 op_sel:[0,0] op_sel_hi:[1,0]
        v_pk_mul_f16 v41, v41, v91 op_sel:[0,0] op_sel_hi:[1,0]
        v_pk_mul_f16 v42, v42, v91 op_sel:[0,0] op_sel_hi:[1,0]
        v_pk_mul_f16 v43, v43, v91 op_sel:[0,0] op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[80:87], v[40:43], v[64:67], v[80:87]
        // One mask reaches bytes zero and two of a word, so a register of the
        // operand holds contraction values zero and two rather than zero and one.
        // The activation tile is written in that same order, which is why no byte
        // shuffle appears here.
        v_and_or_b32 v40, v34, s22, v92
        v_lshrrev_b32 v104, 8, v34
        v_and_or_b32 v42, v35, s22, v92
        v_lshrrev_b32 v105, 8, v35
        v_and_or_b32 v41, v104, s22, v92
        v_and_or_b32 v43, v105, s22, v92
        // The seed's own value is removed before the scale is applied. Both
        // `1152 + q` and `q` are exact in half precision, so this subtraction is
        // exact, whereas scaling first cancels away most of a small weight.
        v_pk_add_f16 v40, v40, v93
        v_pk_add_f16 v41, v41, v93
        v_pk_add_f16 v42, v42, v93
        v_pk_add_f16 v43, v43, v93
        v_pk_mul_f16 v40, v40, v91 op_sel:[0,0] op_sel_hi:[1,0]
        v_pk_mul_f16 v41, v41, v91 op_sel:[0,0] op_sel_hi:[1,0]
        v_pk_mul_f16 v42, v42, v91 op_sel:[0,0] op_sel_hi:[1,0]
        v_pk_mul_f16 v43, v43, v91 op_sel:[0,0] op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[80:87], v[40:43], v[68:71], v[80:87]
        // One mask reaches bytes zero and two of a word, so a register of the
        // operand holds contraction values zero and two rather than zero and one.
        // The activation tile is written in that same order, which is why no byte
        // shuffle appears here.
        v_and_or_b32 v40, v36, s22, v92
        v_lshrrev_b32 v104, 8, v36
        v_and_or_b32 v42, v37, s22, v92
        v_lshrrev_b32 v105, 8, v37
        v_and_or_b32 v41, v104, s22, v92
        v_and_or_b32 v43, v105, s22, v92
        // The seed's own value is removed before the scale is applied. Both
        // `1152 + q` and `q` are exact in half precision, so this subtraction is
        // exact, whereas scaling first cancels away most of a small weight.
        v_pk_add_f16 v40, v40, v93
        v_pk_add_f16 v41, v41, v93
        v_pk_add_f16 v42, v42, v93
        v_pk_add_f16 v43, v43, v93
        v_pk_mul_f16 v40, v40, v91 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v41, v41, v91 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v42, v42, v91 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v43, v43, v91 op_sel:[0,1] op_sel_hi:[1,1]
        v_wmma_f32_16x16x16_f16 v[80:87], v[40:43], v[72:75], v[80:87]
        // One mask reaches bytes zero and two of a word, so a register of the
        // operand holds contraction values zero and two rather than zero and one.
        // The activation tile is written in that same order, which is why no byte
        // shuffle appears here.
        v_and_or_b32 v40, v38, s22, v92
        v_lshrrev_b32 v104, 8, v38
        v_and_or_b32 v42, v39, s22, v92
        v_lshrrev_b32 v105, 8, v39
        v_and_or_b32 v41, v104, s22, v92
        v_and_or_b32 v43, v105, s22, v92
        // The seed's own value is removed before the scale is applied. Both
        // `1152 + q` and `q` are exact in half precision, so this subtraction is
        // exact, whereas scaling first cancels away most of a small weight.
        v_pk_add_f16 v40, v40, v93
        v_pk_add_f16 v41, v41, v93
        v_pk_add_f16 v42, v42, v93
        v_pk_add_f16 v43, v43, v93
        v_pk_mul_f16 v40, v40, v91 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v41, v41, v91 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v42, v42, v91 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v43, v43, v91 op_sel:[0,1] op_sel_hi:[1,1]
        v_wmma_f32_16x16x16_f16 v[80:87], v[40:43], v[76:79], v[80:87]
        v_add_u32 v94, s26, v94
        v_add_u32 v95, s26, v95
        v_add_u32 v96, 8192, v96
        v_add_u32 v97, 8192, v97
        s_add_u32 s21, s21, 1
        s_cmp_lt_u32 s21, s10
        s_cbranch_scc1 .Lsuperblock
        // the result, token major
        v_lshlrev_b32 v102, 3, v4
        v_add_u32 v100, v99, v3
        v_mul_lo_u32 v100, s11, v100
        v_add_u32 v101, v98, v102
        v_add_u32 v100, v101, v100
        v_lshlrev_b32 v100, 2, v100
        global_store_dwordx4 v100, v[80:83], s[4:5]
        global_store_dwordx4 v100, v[84:87], s[4:5] offset:16
        // **the same rows into the mirror** (the pair scaling series of 2026-12-12), the tile's tokens below the
        // mirror's (the pass's real rows), as f32 rows or, under the BF16 exchange, two bytes a value at half the offset
        s_mov_b32 s36, exec_lo
        s_cmp_eq_u64 s[34:35], 0
        s_cbranch_scc1 .Lnomirror
        s_bitcmp1_b32 s33, 31
        s_cbranch_scc1 .Lmirrorbf16
        s_mov_b32 exec_lo, s36
        v_add_u32 v100, v99, v3
        v_cmp_gt_u32 vcc_lo, s33, v100
        s_and_b32 exec_lo, s36, vcc_lo
        v_mul_lo_u32 v100, s11, v100
        v_add_u32 v101, v98, v102
        v_add_u32 v100, v101, v100
        v_lshlrev_b32 v100, 2, v100
        global_store_dwordx4 v100, v[80:83], s[34:35]
        global_store_dwordx4 v100, v[84:87], s[34:35] offset:16
        s_branch .Lnomirror
        // the BF16 exchange: each value rounded to BF16, two bytes a value (MIRROR_BF16)
.Lmirrorbf16:
        s_bitset0_b32 s33, 31
        s_mov_b32 exec_lo, s36
        v_add_u32 v100, v99, v3
        v_cmp_gt_u32 vcc_lo, s33, v100
        s_and_b32 exec_lo, s36, vcc_lo
        v_mul_lo_u32 v100, s11, v100
        v_add_u32 v101, v98, v102
        v_add_u32 v100, v101, v100
        v_lshlrev_b32 v100, 2, v100
        v_bfe_u32 v88, v80, 16, 1
        v_add3_u32 v88, v80, v88, 0x7fff
        v_cmp_u_f32 vcc_lo, v80, v80
        v_cndmask_b32_e64 v88, v88, 0x7fc00000, vcc_lo
        v_bfe_u32 v89, v81, 16, 1
        v_add3_u32 v89, v81, v89, 0x7fff
        v_cmp_u_f32 vcc_lo, v81, v81
        v_cndmask_b32_e64 v89, v89, 0x7fc00000, vcc_lo
        v_perm_b32 v80, v89, v88, 0x7060302
        v_bfe_u32 v88, v82, 16, 1
        v_add3_u32 v88, v82, v88, 0x7fff
        v_cmp_u_f32 vcc_lo, v82, v82
        v_cndmask_b32_e64 v88, v88, 0x7fc00000, vcc_lo
        v_bfe_u32 v89, v83, 16, 1
        v_add3_u32 v89, v83, v89, 0x7fff
        v_cmp_u_f32 vcc_lo, v83, v83
        v_cndmask_b32_e64 v89, v89, 0x7fc00000, vcc_lo
        v_perm_b32 v81, v89, v88, 0x7060302
        v_bfe_u32 v88, v84, 16, 1
        v_add3_u32 v88, v84, v88, 0x7fff
        v_cmp_u_f32 vcc_lo, v84, v84
        v_cndmask_b32_e64 v88, v88, 0x7fc00000, vcc_lo
        v_bfe_u32 v89, v85, 16, 1
        v_add3_u32 v89, v85, v89, 0x7fff
        v_cmp_u_f32 vcc_lo, v85, v85
        v_cndmask_b32_e64 v89, v89, 0x7fc00000, vcc_lo
        v_perm_b32 v82, v89, v88, 0x7060302
        v_bfe_u32 v88, v86, 16, 1
        v_add3_u32 v88, v86, v88, 0x7fff
        v_cmp_u_f32 vcc_lo, v86, v86
        v_cndmask_b32_e64 v88, v88, 0x7fc00000, vcc_lo
        v_bfe_u32 v89, v87, 16, 1
        v_add3_u32 v89, v87, v89, 0x7fff
        v_cmp_u_f32 vcc_lo, v87, v87
        v_cndmask_b32_e64 v89, v89, 0x7fc00000, vcc_lo
        v_perm_b32 v83, v89, v88, 0x7060302
        v_lshrrev_b32 v100, 1, v100
        global_store_dwordx4 v100, v[80:83], s[34:35]
.Lnomirror:
        s_mov_b32 exec_lo, s36
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_endpgm
