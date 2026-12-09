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
        // the stream read's fold: s[48:49] counters, s[50:51] out, s[52:53] its half form, s[54:55] c,
        // s56 the fold, s57 the waves a key waits for, s58 the width, s59 the groups a key stands for
        s_load_dwordx8 s[48:55], s[0:1], 0x88
        s_load_dwordx4 s[56:59], s[0:1], 0xa8
        // the product's output, its first slice's plane
        s_load_dwordx2 s[60:61], s[0:1], 0x0
        s_wait_kmcnt 0x0
        s_cmp_eq_u64 s[48:49], 0
        s_cbranch_scc1 .Lfolded
        s_mov_b32 s62, s16
.Lfold_key:
        s_cmp_ge_u32 s62, s59
        s_cbranch_scc0 .Lfold_keyed
        s_sub_u32 s62, s62, s59
        s_branch .Lfold_key
.Lfold_keyed:
        s_mul_i32 s63, s62, 32
        s_cmp_ge_u32 s63, s58
        s_cbranch_scc1 .Lfolded
        // this wave's rows are in the level-two cache before it announces itself
        s_wait_storecnt 0x0
        s_mov_b32 exec_lo, 1
        s_lshl_b32 s64, s62, 2
        v_mov_b32 v5, s64
        v_mov_b32 v6, 1
        global_atomic_add_u32 v7, v5, v6, s[48:49] th:TH_ATOMIC_RETURN scope:SCOPE_DEV
        s_wait_loadcnt 0x0
        v_readfirstlane_b32 s64, v7
        s_add_u32 s64, s64, 1
        s_cmp_lg_u32 s64, s57
        s_cbranch_scc1 .Lfolded
        // the last: the counter back to zero for the next product, every other wave is past it
        v_mov_b32 v6, 0
        global_store_dword v5, v6, s[48:49] scope:SCOPE_DEV
        s_mov_b32 exec_lo, -1
        v_and_b32 v8, 31, v0
        v_add_u32 v8, s63, v8
        v_cmp_gt_u32 vcc_lo, s58, v8
        s_and_b32 exec_lo, exec_lo, vcc_lo
        v_lshlrev_b32 v9, 2, v8
        // StreamOps keeps single-precision denormals; this product flushes them
        s_denorm_mode 0xf
        s_cmp_eq_u32 s56, 2
        s_cbranch_scc1 .Lfold_mix
        // SiLU: the slices' planes (s38 their count as a shift, s39 the bytes between two), all issued, then
        // added in ascending order
        s_lshl_b32 s65, 1, s38
        v_mov_b32 v6, v9
        global_load_dword v10, v6, s[60:61] scope:SCOPE_DEV
        s_cmp_gt_u32 s65, 1
        s_cbranch_scc0 .Lfold_loaded
        v_add_u32 v6, s39, v6
        global_load_dword v11, v6, s[60:61] scope:SCOPE_DEV
        s_cmp_gt_u32 s65, 2
        s_cbranch_scc0 .Lfold_loaded
        v_add_u32 v6, s39, v6
        global_load_dword v12, v6, s[60:61] scope:SCOPE_DEV
        s_cmp_gt_u32 s65, 3
        s_cbranch_scc0 .Lfold_loaded
        v_add_u32 v6, s39, v6
        global_load_dword v13, v6, s[60:61] scope:SCOPE_DEV
        s_cmp_gt_u32 s65, 4
        s_cbranch_scc0 .Lfold_loaded
        v_add_u32 v6, s39, v6
        global_load_dword v14, v6, s[60:61] scope:SCOPE_DEV
        s_cmp_gt_u32 s65, 5
        s_cbranch_scc0 .Lfold_loaded
        v_add_u32 v6, s39, v6
        global_load_dword v15, v6, s[60:61] scope:SCOPE_DEV
        s_cmp_gt_u32 s65, 6
        s_cbranch_scc0 .Lfold_loaded
        v_add_u32 v6, s39, v6
        global_load_dword v16, v6, s[60:61] scope:SCOPE_DEV
        s_cmp_gt_u32 s65, 7
        s_cbranch_scc0 .Lfold_loaded
        v_add_u32 v6, s39, v6
        global_load_dword v17, v6, s[60:61] scope:SCOPE_DEV
        s_cmp_gt_u32 s65, 8
        s_cbranch_scc0 .Lfold_loaded
        v_add_u32 v6, s39, v6
        global_load_dword v18, v6, s[60:61] scope:SCOPE_DEV
        s_cmp_gt_u32 s65, 9
        s_cbranch_scc0 .Lfold_loaded
        v_add_u32 v6, s39, v6
        global_load_dword v19, v6, s[60:61] scope:SCOPE_DEV
        s_cmp_gt_u32 s65, 10
        s_cbranch_scc0 .Lfold_loaded
        v_add_u32 v6, s39, v6
        global_load_dword v20, v6, s[60:61] scope:SCOPE_DEV
        s_cmp_gt_u32 s65, 11
        s_cbranch_scc0 .Lfold_loaded
        v_add_u32 v6, s39, v6
        global_load_dword v21, v6, s[60:61] scope:SCOPE_DEV
        s_cmp_gt_u32 s65, 12
        s_cbranch_scc0 .Lfold_loaded
        v_add_u32 v6, s39, v6
        global_load_dword v22, v6, s[60:61] scope:SCOPE_DEV
        s_cmp_gt_u32 s65, 13
        s_cbranch_scc0 .Lfold_loaded
        v_add_u32 v6, s39, v6
        global_load_dword v23, v6, s[60:61] scope:SCOPE_DEV
        s_cmp_gt_u32 s65, 14
        s_cbranch_scc0 .Lfold_loaded
        v_add_u32 v6, s39, v6
        global_load_dword v24, v6, s[60:61] scope:SCOPE_DEV
        s_cmp_gt_u32 s65, 15
        s_cbranch_scc0 .Lfold_loaded
        v_add_u32 v6, s39, v6
        global_load_dword v25, v6, s[60:61] scope:SCOPE_DEV
.Lfold_loaded:
        s_wait_loadcnt 0x0
        s_cmp_gt_u32 s65, 1
        s_cbranch_scc0 .Lfold_summed
        v_add_f32 v10, v10, v11
        s_cmp_gt_u32 s65, 2
        s_cbranch_scc0 .Lfold_summed
        v_add_f32 v10, v10, v12
        s_cmp_gt_u32 s65, 3
        s_cbranch_scc0 .Lfold_summed
        v_add_f32 v10, v10, v13
        s_cmp_gt_u32 s65, 4
        s_cbranch_scc0 .Lfold_summed
        v_add_f32 v10, v10, v14
        s_cmp_gt_u32 s65, 5
        s_cbranch_scc0 .Lfold_summed
        v_add_f32 v10, v10, v15
        s_cmp_gt_u32 s65, 6
        s_cbranch_scc0 .Lfold_summed
        v_add_f32 v10, v10, v16
        s_cmp_gt_u32 s65, 7
        s_cbranch_scc0 .Lfold_summed
        v_add_f32 v10, v10, v17
        s_cmp_gt_u32 s65, 8
        s_cbranch_scc0 .Lfold_summed
        v_add_f32 v10, v10, v18
        s_cmp_gt_u32 s65, 9
        s_cbranch_scc0 .Lfold_summed
        v_add_f32 v10, v10, v19
        s_cmp_gt_u32 s65, 10
        s_cbranch_scc0 .Lfold_summed
        v_add_f32 v10, v10, v20
        s_cmp_gt_u32 s65, 11
        s_cbranch_scc0 .Lfold_summed
        v_add_f32 v10, v10, v21
        s_cmp_gt_u32 s65, 12
        s_cbranch_scc0 .Lfold_summed
        v_add_f32 v10, v10, v22
        s_cmp_gt_u32 s65, 13
        s_cbranch_scc0 .Lfold_summed
        v_add_f32 v10, v10, v23
        s_cmp_gt_u32 s65, 14
        s_cbranch_scc0 .Lfold_summed
        v_add_f32 v10, v10, v24
        s_cmp_gt_u32 s65, 15
        s_cbranch_scc0 .Lfold_summed
        v_add_f32 v10, v10, v25
.Lfold_summed:
        v_mul_f32 v5, 0xbfb8aa3b, v10
        v_exp_f32 v5, v5
        s_nop 1
        v_add_f32 v5, 1.0, v5
        v_rcp_f32 v6, v5
        s_nop 1
        v_mul_f32 v4, v10, v6
        global_store_dword v9, v4, s[50:51]
        s_cmp_eq_u64 s[52:53], 0
        s_cbranch_scc1 .Lfold_silu_half
        v_cvt_f16_f32 v24, v4
        v_and_b32 v25, 1, v8
        v_lshlrev_b32 v25, 1, v25
        v_bfe_u32 v26, v8, 1, 1
        v_and_b32 v27, -4, v8
        v_or3_b32 v27, v27, v25, v26
        v_lshlrev_b32 v27, 1, v27
        global_store_short v27, v24, s[52:53]
.Lfold_silu_half:
        s_branch .Lfolded
.Lfold_mix:
        // the mean: each branch's sigmoid gate times its normed branch, from the first, then a quarter
        s_mul_i32 s66, s58, 0
        v_add_u32 v6, s66, v8
        v_lshlrev_b32 v6, 2, v6
        global_load_dword v3, v6, s[60:61] scope:SCOPE_DEV
        global_load_dword v4, v6, s[54:55] scope:SCOPE_DEV
        s_wait_loadcnt 0x0
        v_mul_f32 v6, 0xbfb8aa3b, v3
        v_exp_f32 v6, v6
        s_nop 1
        v_add_f32 v6, 1.0, v6
        v_rcp_f32 v5, v6
        s_nop 1
        v_mul_f32 v7, v5, v4
        s_mul_i32 s66, s58, 1
        v_add_u32 v6, s66, v8
        v_lshlrev_b32 v6, 2, v6
        global_load_dword v3, v6, s[60:61] scope:SCOPE_DEV
        global_load_dword v4, v6, s[54:55] scope:SCOPE_DEV
        s_wait_loadcnt 0x0
        v_mul_f32 v6, 0xbfb8aa3b, v3
        v_exp_f32 v6, v6
        s_nop 1
        v_add_f32 v6, 1.0, v6
        v_rcp_f32 v5, v6
        s_nop 1
        v_mul_f32 v5, v5, v4
        v_add_f32 v7, v7, v5
        s_mul_i32 s66, s58, 2
        v_add_u32 v6, s66, v8
        v_lshlrev_b32 v6, 2, v6
        global_load_dword v3, v6, s[60:61] scope:SCOPE_DEV
        global_load_dword v4, v6, s[54:55] scope:SCOPE_DEV
        s_wait_loadcnt 0x0
        v_mul_f32 v6, 0xbfb8aa3b, v3
        v_exp_f32 v6, v6
        s_nop 1
        v_add_f32 v6, 1.0, v6
        v_rcp_f32 v5, v6
        s_nop 1
        v_mul_f32 v5, v5, v4
        v_add_f32 v7, v7, v5
        s_mul_i32 s66, s58, 3
        v_add_u32 v6, s66, v8
        v_lshlrev_b32 v6, 2, v6
        global_load_dword v3, v6, s[60:61] scope:SCOPE_DEV
        global_load_dword v4, v6, s[54:55] scope:SCOPE_DEV
        s_wait_loadcnt 0x0
        v_mul_f32 v6, 0xbfb8aa3b, v3
        v_exp_f32 v6, v6
        s_nop 1
        v_add_f32 v6, 1.0, v6
        v_rcp_f32 v5, v6
        s_nop 1
        v_mul_f32 v5, v5, v4
        v_add_f32 v7, v7, v5
        v_mul_f32 v7, 0x3e800000, v7
        global_store_dword v9, v7, s[50:51]
        s_cmp_eq_u64 s[52:53], 0
        s_cbranch_scc1 .Lfold_mix_half
        v_cvt_f16_f32 v24, v7
        v_and_b32 v25, 1, v8
        v_lshlrev_b32 v25, 1, v25
        v_bfe_u32 v26, v8, 1, 1
        v_and_b32 v27, -4, v8
        v_or3_b32 v27, v27, v25, v26
        v_lshlrev_b32 v27, 1, v27
        global_store_short v27, v24, s[52:53]
.Lfold_mix_half:
.Lfolded:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_endpgm
