// =============================================================================
// File: q8_gemm_f16_t1_gfx1201_v1.s
// Description: gfx1201 Q8_0 matrix product on half-precision WMMA. The resident layout is ours: a stored Q8_0 block is thirty-four bytes and has no alignment a vector load can use, so a step is rewritten as eight scales followed by the two hundred and fifty-six bytes they scale, which keeps a row a single stream. A biased byte placed in the mantissa of a half reads back as 1152 + q exactly, so the whole dequantization is one mask, one subtraction and one scale.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj q8_gemm_f16_t1_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx2 s[12:13], s[0:1], 0x20
        s_load_dword s25, s[0:1], 0x78
        s_load_dwordx2 s[38:39], s[0:1], 0x80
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
        s_mul_i32 s17, s16, 32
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
        v_and_b32 v48, 1, v2
        v_mul_u32_u24 v46, 16, v48
        v_add_u32 v46, s17, v46
        v_lshrrev_b32 v47, 1, v2
        v_mul_u32_u24 v47, 16, v47
        v_add_u32 v47, s19, v47
        v_mov_b32 v40, 0x64006400
        v_mov_b32 v41, 0xe480e480
        v_lshlrev_b32 v49, 3, v4
        v_add_u32 v48, 0, v3
        v_add_u32 v48, v46, v48
        v_lshrrev_b32 v52, s25, v48
        v_mul_lo_u32 v42, s23, v52
        v_and_b32 v52, s27, v48
        v_mul_u32_u24 v52, 272, v52
        v_add_u32 v42, v52, v42
        v_add_u32 v43, v49, v42
        v_add_u32 v43, 16, v43
        // One token, held once: the lane term is which half of the contraction step this
        // lane carries, and every column of the tile reads it.
        v_lshlrev_b32 v44, 4, v4
        v_add_u32 v45, 256, v44
        v_mov_b32 v28, 0
        v_mov_b32 v29, 0
        v_mov_b32 v30, 0
        v_mov_b32 v31, 0
        v_mov_b32 v32, 0
        v_mov_b32 v33, 0
        v_mov_b32 v34, 0
        v_mov_b32 v35, 0
        s_lshr_b32 s42, s10, s38
        s_mul_i32 s43, s41, s42
        s_mul_i32 s40, s43, s26
        s_add_u32 s6, s6, s40
        s_addc_u32 s7, s7, 0
        s_mul_i32 s40, s43, 512
        s_add_u32 s8, s8, s40
        s_addc_u32 s9, s9, 0
        s_mul_i32 s40, s41, s39
        s_add_u32 s4, s4, s40
        s_addc_u32 s5, s5, 0
        s_mov_b32 s10, s42
        s_mov_b32 s21, 0
.Lsuperblock:
        // the eight scales of this lane's row, one load for the whole step
        global_load_dwordx4 v[36:39], v42, s[6:7]
        // eight blocks of thirty-two, two matrix steps each
        global_load_dwordx2 v[8:9], v43, s[6:7] offset:0
        global_load_dwordx2 v[10:11], v43, s[6:7] offset:16
        global_load_dwordx4 v[20:23], v44, s[8:9] offset:0
        // Issuing both steps' tiles before either waits was measured and is slower
        // here, the same way the deeper pipelines of the Q4_K kernel were.
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        // One mask reaches bytes zero and two of a word, so a register of the
        // operand holds contraction values zero and two rather than zero and one.
        // The activation tile is written in that same order, which is why no byte
        // shuffle appears here.
        v_and_or_b32 v12, v8, s22, v40
        v_lshrrev_b32 v52, 8, v8
        v_and_or_b32 v14, v9, s22, v40
        v_lshrrev_b32 v53, 8, v9
        v_and_or_b32 v13, v52, s22, v40
        v_and_or_b32 v15, v53, s22, v40
        // The seed's own value is removed before the scale is applied. Both
        // `1152 + q` and `q` are exact in half precision, so this subtraction is
        // exact, whereas scaling first cancels away most of a small weight.
        v_pk_add_f16 v12, v12, v41
        v_pk_add_f16 v13, v13, v41
        v_pk_add_f16 v14, v14, v41
        v_pk_add_f16 v15, v15, v41
        v_pk_mul_f16 v12, v12, v36 op_sel:[0,0] op_sel_hi:[1,0]
        v_pk_mul_f16 v13, v13, v36 op_sel:[0,0] op_sel_hi:[1,0]
        v_pk_mul_f16 v14, v14, v36 op_sel:[0,0] op_sel_hi:[1,0]
        v_pk_mul_f16 v15, v15, v36 op_sel:[0,0] op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[28:35], v[12:15], v[20:23], v[28:35]
        global_load_dwordx4 v[20:23], v44, s[8:9] offset:32
        // Issuing both steps' tiles before either waits was measured and is slower
        // here, the same way the deeper pipelines of the Q4_K kernel were.
        s_wait_loadcnt 0x0
        // One mask reaches bytes zero and two of a word, so a register of the
        // operand holds contraction values zero and two rather than zero and one.
        // The activation tile is written in that same order, which is why no byte
        // shuffle appears here.
        v_and_or_b32 v12, v10, s22, v40
        v_lshrrev_b32 v52, 8, v10
        v_and_or_b32 v14, v11, s22, v40
        v_lshrrev_b32 v53, 8, v11
        v_and_or_b32 v13, v52, s22, v40
        v_and_or_b32 v15, v53, s22, v40
        // The seed's own value is removed before the scale is applied. Both
        // `1152 + q` and `q` are exact in half precision, so this subtraction is
        // exact, whereas scaling first cancels away most of a small weight.
        v_pk_add_f16 v12, v12, v41
        v_pk_add_f16 v13, v13, v41
        v_pk_add_f16 v14, v14, v41
        v_pk_add_f16 v15, v15, v41
        v_pk_mul_f16 v12, v12, v36 op_sel:[0,0] op_sel_hi:[1,0]
        v_pk_mul_f16 v13, v13, v36 op_sel:[0,0] op_sel_hi:[1,0]
        v_pk_mul_f16 v14, v14, v36 op_sel:[0,0] op_sel_hi:[1,0]
        v_pk_mul_f16 v15, v15, v36 op_sel:[0,0] op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[28:35], v[12:15], v[20:23], v[28:35]
        global_load_dwordx2 v[8:9], v43, s[6:7] offset:32
        global_load_dwordx2 v[10:11], v43, s[6:7] offset:48
        global_load_dwordx4 v[20:23], v44, s[8:9] offset:64
        // Issuing both steps' tiles before either waits was measured and is slower
        // here, the same way the deeper pipelines of the Q4_K kernel were.
        s_wait_loadcnt 0x0
        // One mask reaches bytes zero and two of a word, so a register of the
        // operand holds contraction values zero and two rather than zero and one.
        // The activation tile is written in that same order, which is why no byte
        // shuffle appears here.
        v_and_or_b32 v12, v8, s22, v40
        v_lshrrev_b32 v52, 8, v8
        v_and_or_b32 v14, v9, s22, v40
        v_lshrrev_b32 v53, 8, v9
        v_and_or_b32 v13, v52, s22, v40
        v_and_or_b32 v15, v53, s22, v40
        // The seed's own value is removed before the scale is applied. Both
        // `1152 + q` and `q` are exact in half precision, so this subtraction is
        // exact, whereas scaling first cancels away most of a small weight.
        v_pk_add_f16 v12, v12, v41
        v_pk_add_f16 v13, v13, v41
        v_pk_add_f16 v14, v14, v41
        v_pk_add_f16 v15, v15, v41
        v_pk_mul_f16 v12, v12, v36 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v13, v13, v36 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v14, v14, v36 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v15, v15, v36 op_sel:[0,1] op_sel_hi:[1,1]
        v_wmma_f32_16x16x16_f16 v[28:35], v[12:15], v[20:23], v[28:35]
        global_load_dwordx4 v[20:23], v44, s[8:9] offset:96
        // Issuing both steps' tiles before either waits was measured and is slower
        // here, the same way the deeper pipelines of the Q4_K kernel were.
        s_wait_loadcnt 0x0
        // One mask reaches bytes zero and two of a word, so a register of the
        // operand holds contraction values zero and two rather than zero and one.
        // The activation tile is written in that same order, which is why no byte
        // shuffle appears here.
        v_and_or_b32 v12, v10, s22, v40
        v_lshrrev_b32 v52, 8, v10
        v_and_or_b32 v14, v11, s22, v40
        v_lshrrev_b32 v53, 8, v11
        v_and_or_b32 v13, v52, s22, v40
        v_and_or_b32 v15, v53, s22, v40
        // The seed's own value is removed before the scale is applied. Both
        // `1152 + q` and `q` are exact in half precision, so this subtraction is
        // exact, whereas scaling first cancels away most of a small weight.
        v_pk_add_f16 v12, v12, v41
        v_pk_add_f16 v13, v13, v41
        v_pk_add_f16 v14, v14, v41
        v_pk_add_f16 v15, v15, v41
        v_pk_mul_f16 v12, v12, v36 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v13, v13, v36 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v14, v14, v36 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v15, v15, v36 op_sel:[0,1] op_sel_hi:[1,1]
        v_wmma_f32_16x16x16_f16 v[28:35], v[12:15], v[20:23], v[28:35]
        global_load_dwordx2 v[8:9], v43, s[6:7] offset:64
        global_load_dwordx2 v[10:11], v43, s[6:7] offset:80
        global_load_dwordx4 v[20:23], v44, s[8:9] offset:128
        // Issuing both steps' tiles before either waits was measured and is slower
        // here, the same way the deeper pipelines of the Q4_K kernel were.
        s_wait_loadcnt 0x0
        // One mask reaches bytes zero and two of a word, so a register of the
        // operand holds contraction values zero and two rather than zero and one.
        // The activation tile is written in that same order, which is why no byte
        // shuffle appears here.
        v_and_or_b32 v12, v8, s22, v40
        v_lshrrev_b32 v52, 8, v8
        v_and_or_b32 v14, v9, s22, v40
        v_lshrrev_b32 v53, 8, v9
        v_and_or_b32 v13, v52, s22, v40
        v_and_or_b32 v15, v53, s22, v40
        // The seed's own value is removed before the scale is applied. Both
        // `1152 + q` and `q` are exact in half precision, so this subtraction is
        // exact, whereas scaling first cancels away most of a small weight.
        v_pk_add_f16 v12, v12, v41
        v_pk_add_f16 v13, v13, v41
        v_pk_add_f16 v14, v14, v41
        v_pk_add_f16 v15, v15, v41
        v_pk_mul_f16 v12, v12, v37 op_sel:[0,0] op_sel_hi:[1,0]
        v_pk_mul_f16 v13, v13, v37 op_sel:[0,0] op_sel_hi:[1,0]
        v_pk_mul_f16 v14, v14, v37 op_sel:[0,0] op_sel_hi:[1,0]
        v_pk_mul_f16 v15, v15, v37 op_sel:[0,0] op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[28:35], v[12:15], v[20:23], v[28:35]
        global_load_dwordx4 v[20:23], v44, s[8:9] offset:160
        // Issuing both steps' tiles before either waits was measured and is slower
        // here, the same way the deeper pipelines of the Q4_K kernel were.
        s_wait_loadcnt 0x0
        // One mask reaches bytes zero and two of a word, so a register of the
        // operand holds contraction values zero and two rather than zero and one.
        // The activation tile is written in that same order, which is why no byte
        // shuffle appears here.
        v_and_or_b32 v12, v10, s22, v40
        v_lshrrev_b32 v52, 8, v10
        v_and_or_b32 v14, v11, s22, v40
        v_lshrrev_b32 v53, 8, v11
        v_and_or_b32 v13, v52, s22, v40
        v_and_or_b32 v15, v53, s22, v40
        // The seed's own value is removed before the scale is applied. Both
        // `1152 + q` and `q` are exact in half precision, so this subtraction is
        // exact, whereas scaling first cancels away most of a small weight.
        v_pk_add_f16 v12, v12, v41
        v_pk_add_f16 v13, v13, v41
        v_pk_add_f16 v14, v14, v41
        v_pk_add_f16 v15, v15, v41
        v_pk_mul_f16 v12, v12, v37 op_sel:[0,0] op_sel_hi:[1,0]
        v_pk_mul_f16 v13, v13, v37 op_sel:[0,0] op_sel_hi:[1,0]
        v_pk_mul_f16 v14, v14, v37 op_sel:[0,0] op_sel_hi:[1,0]
        v_pk_mul_f16 v15, v15, v37 op_sel:[0,0] op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[28:35], v[12:15], v[20:23], v[28:35]
        global_load_dwordx2 v[8:9], v43, s[6:7] offset:96
        global_load_dwordx2 v[10:11], v43, s[6:7] offset:112
        global_load_dwordx4 v[20:23], v44, s[8:9] offset:192
        // Issuing both steps' tiles before either waits was measured and is slower
        // here, the same way the deeper pipelines of the Q4_K kernel were.
        s_wait_loadcnt 0x0
        // One mask reaches bytes zero and two of a word, so a register of the
        // operand holds contraction values zero and two rather than zero and one.
        // The activation tile is written in that same order, which is why no byte
        // shuffle appears here.
        v_and_or_b32 v12, v8, s22, v40
        v_lshrrev_b32 v52, 8, v8
        v_and_or_b32 v14, v9, s22, v40
        v_lshrrev_b32 v53, 8, v9
        v_and_or_b32 v13, v52, s22, v40
        v_and_or_b32 v15, v53, s22, v40
        // The seed's own value is removed before the scale is applied. Both
        // `1152 + q` and `q` are exact in half precision, so this subtraction is
        // exact, whereas scaling first cancels away most of a small weight.
        v_pk_add_f16 v12, v12, v41
        v_pk_add_f16 v13, v13, v41
        v_pk_add_f16 v14, v14, v41
        v_pk_add_f16 v15, v15, v41
        v_pk_mul_f16 v12, v12, v37 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v13, v13, v37 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v14, v14, v37 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v15, v15, v37 op_sel:[0,1] op_sel_hi:[1,1]
        v_wmma_f32_16x16x16_f16 v[28:35], v[12:15], v[20:23], v[28:35]
        global_load_dwordx4 v[20:23], v44, s[8:9] offset:224
        // Issuing both steps' tiles before either waits was measured and is slower
        // here, the same way the deeper pipelines of the Q4_K kernel were.
        s_wait_loadcnt 0x0
        // One mask reaches bytes zero and two of a word, so a register of the
        // operand holds contraction values zero and two rather than zero and one.
        // The activation tile is written in that same order, which is why no byte
        // shuffle appears here.
        v_and_or_b32 v12, v10, s22, v40
        v_lshrrev_b32 v52, 8, v10
        v_and_or_b32 v14, v11, s22, v40
        v_lshrrev_b32 v53, 8, v11
        v_and_or_b32 v13, v52, s22, v40
        v_and_or_b32 v15, v53, s22, v40
        // The seed's own value is removed before the scale is applied. Both
        // `1152 + q` and `q` are exact in half precision, so this subtraction is
        // exact, whereas scaling first cancels away most of a small weight.
        v_pk_add_f16 v12, v12, v41
        v_pk_add_f16 v13, v13, v41
        v_pk_add_f16 v14, v14, v41
        v_pk_add_f16 v15, v15, v41
        v_pk_mul_f16 v12, v12, v37 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v13, v13, v37 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v14, v14, v37 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v15, v15, v37 op_sel:[0,1] op_sel_hi:[1,1]
        v_wmma_f32_16x16x16_f16 v[28:35], v[12:15], v[20:23], v[28:35]
        global_load_dwordx2 v[8:9], v43, s[6:7] offset:128
        global_load_dwordx2 v[10:11], v43, s[6:7] offset:144
        global_load_dwordx4 v[20:23], v45, s[8:9] offset:0
        // Issuing both steps' tiles before either waits was measured and is slower
        // here, the same way the deeper pipelines of the Q4_K kernel were.
        s_wait_loadcnt 0x0
        // One mask reaches bytes zero and two of a word, so a register of the
        // operand holds contraction values zero and two rather than zero and one.
        // The activation tile is written in that same order, which is why no byte
        // shuffle appears here.
        v_and_or_b32 v12, v8, s22, v40
        v_lshrrev_b32 v52, 8, v8
        v_and_or_b32 v14, v9, s22, v40
        v_lshrrev_b32 v53, 8, v9
        v_and_or_b32 v13, v52, s22, v40
        v_and_or_b32 v15, v53, s22, v40
        // The seed's own value is removed before the scale is applied. Both
        // `1152 + q` and `q` are exact in half precision, so this subtraction is
        // exact, whereas scaling first cancels away most of a small weight.
        v_pk_add_f16 v12, v12, v41
        v_pk_add_f16 v13, v13, v41
        v_pk_add_f16 v14, v14, v41
        v_pk_add_f16 v15, v15, v41
        v_pk_mul_f16 v12, v12, v38 op_sel:[0,0] op_sel_hi:[1,0]
        v_pk_mul_f16 v13, v13, v38 op_sel:[0,0] op_sel_hi:[1,0]
        v_pk_mul_f16 v14, v14, v38 op_sel:[0,0] op_sel_hi:[1,0]
        v_pk_mul_f16 v15, v15, v38 op_sel:[0,0] op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[28:35], v[12:15], v[20:23], v[28:35]
        global_load_dwordx4 v[20:23], v45, s[8:9] offset:32
        // Issuing both steps' tiles before either waits was measured and is slower
        // here, the same way the deeper pipelines of the Q4_K kernel were.
        s_wait_loadcnt 0x0
        // One mask reaches bytes zero and two of a word, so a register of the
        // operand holds contraction values zero and two rather than zero and one.
        // The activation tile is written in that same order, which is why no byte
        // shuffle appears here.
        v_and_or_b32 v12, v10, s22, v40
        v_lshrrev_b32 v52, 8, v10
        v_and_or_b32 v14, v11, s22, v40
        v_lshrrev_b32 v53, 8, v11
        v_and_or_b32 v13, v52, s22, v40
        v_and_or_b32 v15, v53, s22, v40
        // The seed's own value is removed before the scale is applied. Both
        // `1152 + q` and `q` are exact in half precision, so this subtraction is
        // exact, whereas scaling first cancels away most of a small weight.
        v_pk_add_f16 v12, v12, v41
        v_pk_add_f16 v13, v13, v41
        v_pk_add_f16 v14, v14, v41
        v_pk_add_f16 v15, v15, v41
        v_pk_mul_f16 v12, v12, v38 op_sel:[0,0] op_sel_hi:[1,0]
        v_pk_mul_f16 v13, v13, v38 op_sel:[0,0] op_sel_hi:[1,0]
        v_pk_mul_f16 v14, v14, v38 op_sel:[0,0] op_sel_hi:[1,0]
        v_pk_mul_f16 v15, v15, v38 op_sel:[0,0] op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[28:35], v[12:15], v[20:23], v[28:35]
        global_load_dwordx2 v[8:9], v43, s[6:7] offset:160
        global_load_dwordx2 v[10:11], v43, s[6:7] offset:176
        global_load_dwordx4 v[20:23], v45, s[8:9] offset:64
        // Issuing both steps' tiles before either waits was measured and is slower
        // here, the same way the deeper pipelines of the Q4_K kernel were.
        s_wait_loadcnt 0x0
        // One mask reaches bytes zero and two of a word, so a register of the
        // operand holds contraction values zero and two rather than zero and one.
        // The activation tile is written in that same order, which is why no byte
        // shuffle appears here.
        v_and_or_b32 v12, v8, s22, v40
        v_lshrrev_b32 v52, 8, v8
        v_and_or_b32 v14, v9, s22, v40
        v_lshrrev_b32 v53, 8, v9
        v_and_or_b32 v13, v52, s22, v40
        v_and_or_b32 v15, v53, s22, v40
        // The seed's own value is removed before the scale is applied. Both
        // `1152 + q` and `q` are exact in half precision, so this subtraction is
        // exact, whereas scaling first cancels away most of a small weight.
        v_pk_add_f16 v12, v12, v41
        v_pk_add_f16 v13, v13, v41
        v_pk_add_f16 v14, v14, v41
        v_pk_add_f16 v15, v15, v41
        v_pk_mul_f16 v12, v12, v38 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v13, v13, v38 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v14, v14, v38 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v15, v15, v38 op_sel:[0,1] op_sel_hi:[1,1]
        v_wmma_f32_16x16x16_f16 v[28:35], v[12:15], v[20:23], v[28:35]
        global_load_dwordx4 v[20:23], v45, s[8:9] offset:96
        // Issuing both steps' tiles before either waits was measured and is slower
        // here, the same way the deeper pipelines of the Q4_K kernel were.
        s_wait_loadcnt 0x0
        // One mask reaches bytes zero and two of a word, so a register of the
        // operand holds contraction values zero and two rather than zero and one.
        // The activation tile is written in that same order, which is why no byte
        // shuffle appears here.
        v_and_or_b32 v12, v10, s22, v40
        v_lshrrev_b32 v52, 8, v10
        v_and_or_b32 v14, v11, s22, v40
        v_lshrrev_b32 v53, 8, v11
        v_and_or_b32 v13, v52, s22, v40
        v_and_or_b32 v15, v53, s22, v40
        // The seed's own value is removed before the scale is applied. Both
        // `1152 + q` and `q` are exact in half precision, so this subtraction is
        // exact, whereas scaling first cancels away most of a small weight.
        v_pk_add_f16 v12, v12, v41
        v_pk_add_f16 v13, v13, v41
        v_pk_add_f16 v14, v14, v41
        v_pk_add_f16 v15, v15, v41
        v_pk_mul_f16 v12, v12, v38 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v13, v13, v38 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v14, v14, v38 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v15, v15, v38 op_sel:[0,1] op_sel_hi:[1,1]
        v_wmma_f32_16x16x16_f16 v[28:35], v[12:15], v[20:23], v[28:35]
        global_load_dwordx2 v[8:9], v43, s[6:7] offset:192
        global_load_dwordx2 v[10:11], v43, s[6:7] offset:208
        global_load_dwordx4 v[20:23], v45, s[8:9] offset:128
        // Issuing both steps' tiles before either waits was measured and is slower
        // here, the same way the deeper pipelines of the Q4_K kernel were.
        s_wait_loadcnt 0x0
        // One mask reaches bytes zero and two of a word, so a register of the
        // operand holds contraction values zero and two rather than zero and one.
        // The activation tile is written in that same order, which is why no byte
        // shuffle appears here.
        v_and_or_b32 v12, v8, s22, v40
        v_lshrrev_b32 v52, 8, v8
        v_and_or_b32 v14, v9, s22, v40
        v_lshrrev_b32 v53, 8, v9
        v_and_or_b32 v13, v52, s22, v40
        v_and_or_b32 v15, v53, s22, v40
        // The seed's own value is removed before the scale is applied. Both
        // `1152 + q` and `q` are exact in half precision, so this subtraction is
        // exact, whereas scaling first cancels away most of a small weight.
        v_pk_add_f16 v12, v12, v41
        v_pk_add_f16 v13, v13, v41
        v_pk_add_f16 v14, v14, v41
        v_pk_add_f16 v15, v15, v41
        v_pk_mul_f16 v12, v12, v39 op_sel:[0,0] op_sel_hi:[1,0]
        v_pk_mul_f16 v13, v13, v39 op_sel:[0,0] op_sel_hi:[1,0]
        v_pk_mul_f16 v14, v14, v39 op_sel:[0,0] op_sel_hi:[1,0]
        v_pk_mul_f16 v15, v15, v39 op_sel:[0,0] op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[28:35], v[12:15], v[20:23], v[28:35]
        global_load_dwordx4 v[20:23], v45, s[8:9] offset:160
        // Issuing both steps' tiles before either waits was measured and is slower
        // here, the same way the deeper pipelines of the Q4_K kernel were.
        s_wait_loadcnt 0x0
        // One mask reaches bytes zero and two of a word, so a register of the
        // operand holds contraction values zero and two rather than zero and one.
        // The activation tile is written in that same order, which is why no byte
        // shuffle appears here.
        v_and_or_b32 v12, v10, s22, v40
        v_lshrrev_b32 v52, 8, v10
        v_and_or_b32 v14, v11, s22, v40
        v_lshrrev_b32 v53, 8, v11
        v_and_or_b32 v13, v52, s22, v40
        v_and_or_b32 v15, v53, s22, v40
        // The seed's own value is removed before the scale is applied. Both
        // `1152 + q` and `q` are exact in half precision, so this subtraction is
        // exact, whereas scaling first cancels away most of a small weight.
        v_pk_add_f16 v12, v12, v41
        v_pk_add_f16 v13, v13, v41
        v_pk_add_f16 v14, v14, v41
        v_pk_add_f16 v15, v15, v41
        v_pk_mul_f16 v12, v12, v39 op_sel:[0,0] op_sel_hi:[1,0]
        v_pk_mul_f16 v13, v13, v39 op_sel:[0,0] op_sel_hi:[1,0]
        v_pk_mul_f16 v14, v14, v39 op_sel:[0,0] op_sel_hi:[1,0]
        v_pk_mul_f16 v15, v15, v39 op_sel:[0,0] op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[28:35], v[12:15], v[20:23], v[28:35]
        global_load_dwordx2 v[8:9], v43, s[6:7] offset:224
        global_load_dwordx2 v[10:11], v43, s[6:7] offset:240
        global_load_dwordx4 v[20:23], v45, s[8:9] offset:192
        // Issuing both steps' tiles before either waits was measured and is slower
        // here, the same way the deeper pipelines of the Q4_K kernel were.
        s_wait_loadcnt 0x0
        // One mask reaches bytes zero and two of a word, so a register of the
        // operand holds contraction values zero and two rather than zero and one.
        // The activation tile is written in that same order, which is why no byte
        // shuffle appears here.
        v_and_or_b32 v12, v8, s22, v40
        v_lshrrev_b32 v52, 8, v8
        v_and_or_b32 v14, v9, s22, v40
        v_lshrrev_b32 v53, 8, v9
        v_and_or_b32 v13, v52, s22, v40
        v_and_or_b32 v15, v53, s22, v40
        // The seed's own value is removed before the scale is applied. Both
        // `1152 + q` and `q` are exact in half precision, so this subtraction is
        // exact, whereas scaling first cancels away most of a small weight.
        v_pk_add_f16 v12, v12, v41
        v_pk_add_f16 v13, v13, v41
        v_pk_add_f16 v14, v14, v41
        v_pk_add_f16 v15, v15, v41
        v_pk_mul_f16 v12, v12, v39 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v13, v13, v39 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v14, v14, v39 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v15, v15, v39 op_sel:[0,1] op_sel_hi:[1,1]
        v_wmma_f32_16x16x16_f16 v[28:35], v[12:15], v[20:23], v[28:35]
        global_load_dwordx4 v[20:23], v45, s[8:9] offset:224
        // Issuing both steps' tiles before either waits was measured and is slower
        // here, the same way the deeper pipelines of the Q4_K kernel were.
        s_wait_loadcnt 0x0
        // One mask reaches bytes zero and two of a word, so a register of the
        // operand holds contraction values zero and two rather than zero and one.
        // The activation tile is written in that same order, which is why no byte
        // shuffle appears here.
        v_and_or_b32 v12, v10, s22, v40
        v_lshrrev_b32 v52, 8, v10
        v_and_or_b32 v14, v11, s22, v40
        v_lshrrev_b32 v53, 8, v11
        v_and_or_b32 v13, v52, s22, v40
        v_and_or_b32 v15, v53, s22, v40
        // The seed's own value is removed before the scale is applied. Both
        // `1152 + q` and `q` are exact in half precision, so this subtraction is
        // exact, whereas scaling first cancels away most of a small weight.
        v_pk_add_f16 v12, v12, v41
        v_pk_add_f16 v13, v13, v41
        v_pk_add_f16 v14, v14, v41
        v_pk_add_f16 v15, v15, v41
        v_pk_mul_f16 v12, v12, v39 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v13, v13, v39 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v14, v14, v39 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v15, v15, v39 op_sel:[0,1] op_sel_hi:[1,1]
        v_wmma_f32_16x16x16_f16 v[28:35], v[12:15], v[20:23], v[28:35]
        v_add_u32 v42, s26, v42
        v_add_u32 v43, s26, v43
        v_add_u32 v44, 512, v44
        v_add_u32 v45, 512, v45
        s_add_u32 s21, s21, 1
        s_cmp_lt_u32 s21, s10
        s_cbranch_scc1 .Lsuperblock
        // the result, token major
        // Every column of the tile answered the same token, so only the first is written
        // and the buffer downstream holds one token rather than sixteen copies of it.
        v_cmp_eq_u32 vcc_lo, 0, v3
        s_and_b32 exec_lo, exec_lo, vcc_lo
        v_lshlrev_b32 v50, 3, v4
        v_add_u32 v48, v47, v3
        v_mul_lo_u32 v48, s11, v48
        v_add_u32 v49, v46, v50
        v_add_u32 v48, v49, v48
        v_lshlrev_b32 v48, 2, v48
        global_store_dwordx4 v48, v[28:31], s[4:5]
        global_store_dwordx4 v48, v[32:35], s[4:5] offset:16
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_endpgm
