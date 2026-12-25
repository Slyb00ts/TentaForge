// =============================================================================
// File: rms_q8_fused_gfx1201_v7.s
// Description: gfx1201 fused RMS normalization and Q8_1 quantization that reads the row once, keeps it in registers through a single-barrier reduction, and divides for all eight of a wave's blocks in one lane-parallel pass; arithmetic is bit-identical to rms_q8_fused_gfx1201_v5.s.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj rms_q8_fused_gfx1201_v7.s
// =============================================================================

// What changed against v5, in two steps, and why none of it moves a bit.
//
// **Step one, the row.** v5 read the same four thousand and ninety-six elements three times. Phase
// one loaded them to square them, phase two loaded them again to scale them, and phase three loaded
// back what phase two had just stored so the quantizer could see them laid out by wave. All three
// used the *same* address: phase three's `(tid >> 5) * 128 + (tid & 31) * 4` is `4 * tid`, which is
// phase one's `tid * 4`, because `(tid >> 5) * 32 + (tid & 31)` is `tid`. The round trip reordered
// nothing and the barrier that protected it protected a value the thread already held. The row now
// stays in v36-v43 from the first load to the last store, the weight is issued beside it so its
// trip to memory overlaps the reduction, and the second barrier is gone with the load it ordered.
//
// **Step two, the divisions.** Measured on the decode step, the quantizer was `155 us/token` of the
// `393 us` this stage costs, and the reduction, the scaling and the sixteen kilobytes of stores
// together were the rest — which is to say the quantizer was most of what could be recovered. Its
// cost was two exact IEEE divisions per Q8_1 block, `amax / 127` and `1 / d`, run *eight times per
// thread* over one value each while thirty-one lanes computed the same answer.
//
// They are now run once, over eight different values at once: each block's largest magnitude is
// placed in its own lane of v19, one division pair covers all eight, and each block reads its own
// scale back out with `v_readlane`. Every lane still evaluates the same instruction sequence on the
// same operand pair it evaluated before, so lane `k` produces exactly the scale block `k` had. The
// multiply that applies it is `scale * value` rather than `value * scale`, which IEEE-754 makes the
// same number. The block's address arithmetic went the same way: `36 * (16k + wave)` is
// `576k + 36 * wave`, so the per-block half is a store offset and the per-wave half is computed
// once.

        .text
        .macro div_f32 output, numerator, denominator, temporary0, temporary1, temporary2, temporary3, temporary4
        v_div_scale_f32 \temporary0, null, \denominator, \denominator, \numerator
        v_rcp_f32 \temporary1, \temporary0
        v_xor_b32 \temporary0, 0x80000000, \temporary0
        v_fma_f32 \temporary2, \temporary0, \temporary1, 1.0
        v_fmac_f32 \temporary1, \temporary2, \temporary1
        v_div_scale_f32 \temporary2, vcc_lo, \numerator, \denominator, \numerator
        v_mul_f32 \temporary3, \temporary2, \temporary1
        v_fma_f32 \temporary4, \temporary0, \temporary3, \temporary2
        v_fmac_f32 \temporary3, \temporary4, \temporary1
        v_fmac_f32 \temporary2, \temporary0, \temporary3
        s_wait_alu 0xfffd
        v_div_fmas_f32 \temporary0, \temporary2, \temporary1, \temporary3
        v_div_fixup_f32 \output, \temporary0, \denominator, \numerator
        .endm


        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx2 s[12:13], s[0:1], 0x20
        s_load_dwordx2 s[20:21], s[0:1], 0x28
        s_waitcnt lgkmcnt(0)
        v_lshlrev_b32 v1, 2, v0
        global_load_dword v36, v1, s[6:7]
        global_load_dword v37, v1, s[6:7] offset:2048
        global_load_dword v38, v1, s[6:7] offset:4096
        global_load_dword v39, v1, s[6:7] offset:6144
        global_load_dword v40, v1, s[6:7] offset:8192
        global_load_dword v41, v1, s[6:7] offset:10240
        global_load_dword v42, v1, s[6:7] offset:12288
        global_load_dword v43, v1, s[6:7] offset:14336
        // The weight is issued here rather than after the reduction. It is the one stream in this
        // kernel that is not already resident, and the reduction below is long enough to cover it.
        global_load_dword v28, v1, s[8:9]
        global_load_dword v29, v1, s[8:9] offset:2048
        global_load_dword v30, v1, s[8:9] offset:4096
        global_load_dword v31, v1, s[8:9] offset:6144
        global_load_dword v32, v1, s[8:9] offset:8192
        global_load_dword v33, v1, s[8:9] offset:10240
        global_load_dword v34, v1, s[8:9] offset:12288
        global_load_dword v35, v1, s[8:9] offset:14336
        s_waitcnt vmcnt(8)
        v_mul_f32 v3, v36, v36
        v_fma_f32 v3, v37, v37, v3
        v_fma_f32 v3, v38, v38, v3
        v_fma_f32 v3, v39, v39, v3
        v_fma_f32 v3, v40, v40, v3
        v_fma_f32 v3, v41, v41, v3
        v_fma_f32 v3, v42, v42, v3
        v_fma_f32 v3, v43, v43, v3
        v_add_f32 v3, v3, v3 row_shr:1 bound_ctrl:0
        v_add_f32 v3, v3, v3 row_shr:2 bound_ctrl:0
        v_add_f32 v3, v3, v3 row_shr:4 bound_ctrl:0
        v_add_f32 v3, v3, v3 row_shr:8 bound_ctrl:0
        v_readlane_b32 s14, v3, 15
        v_mov_b32 v12, s14
        v_add_f32 v3, v3, v12
        v_lshrrev_b32 v13, 5, v0
        v_and_b32 v14, 31, v0
        v_lshlrev_b32 v15, 2, v13
        v_cmp_eq_u32_e32 vcc_lo, 31, v14
        s_and_saveexec_b32 s18, vcc_lo
        ds_store_b32 v15, v3
        s_mov_b32 exec_lo, s18
        s_waitcnt lgkmcnt(0)
        s_barrier_signal -1
        s_barrier_wait 0xffff
        v_and_b32 v16, 15, v14
        v_lshlrev_b32 v16, 2, v16
        ds_load_b32 v17, v16
        s_waitcnt lgkmcnt(0)
        v_add_f32 v17, v17, v17 row_shr:1 bound_ctrl:0
        v_add_f32 v17, v17, v17 row_shr:2 bound_ctrl:0
        v_add_f32 v17, v17, v17 row_shr:4 bound_ctrl:0
        v_add_f32 v17, v17, v17 row_shr:8 bound_ctrl:0
        v_readlane_b32 s15, v17, 15
        s_wait_alu 0xf1ff
        v_mov_b32 v18, s15
        v_mov_b32 v2, 0
        v_cmp_eq_u32_e32 vcc_lo, 0, v0
        s_and_saveexec_b32 s18, vcc_lo
        global_store_dword v2, v18, s[10:11]
        s_mov_b32 exec_lo, s18
        v_mul_f32 v5, s12, v18
        v_add_f32 v5, s13, v5
        v_rsq_f32 v5, v5
        s_waitcnt vmcnt(0)
        v_mul_f32 v36, v36, v5
        v_mul_f32 v36, v36, v28
        global_store_dword v1, v36, s[4:5]
        v_mul_f32 v37, v37, v5
        v_mul_f32 v37, v37, v29
        global_store_dword v1, v37, s[4:5] offset:2048
        v_mul_f32 v38, v38, v5
        v_mul_f32 v38, v38, v30
        global_store_dword v1, v38, s[4:5] offset:4096
        v_mul_f32 v39, v39, v5
        v_mul_f32 v39, v39, v31
        global_store_dword v1, v39, s[4:5] offset:6144
        v_mul_f32 v40, v40, v5
        v_mul_f32 v40, v40, v32
        global_store_dword v1, v40, s[4:5] offset:8192
        v_mul_f32 v41, v41, v5
        v_mul_f32 v41, v41, v33
        global_store_dword v1, v41, s[4:5] offset:10240
        v_mul_f32 v42, v42, v5
        v_mul_f32 v42, v42, v34
        global_store_dword v1, v42, s[4:5] offset:12288
        v_mul_f32 v43, v43, v5
        v_mul_f32 v43, v43, v35
        global_store_dword v1, v43, s[4:5] offset:14336
        // The quantizer reads the row out of the registers the scale was applied in. v5 held
        // the reciprocal square root up to here and is scratch from here on.
        v_lshrrev_b32 v10, 5, v0
        v_and_b32 v11, 31, v0
        // `36 * wave` addresses this wave's first block; the block within the wave's group of
        // eight is a store offset of `576k`, which is at most 4032 and fits the offset field.
        v_mul_lo_u32 v17, 36, v10
        v_add_u32 v18, 4, v17
        v_add_u32 v18, v18, v11
        v_mov_b32 v19, 1.0

        v_and_b32 v4, 0x7fffffff, v36
        v_max_f32 v4, v4, v4 row_shr:1 bound_ctrl:0
        v_max_f32 v4, v4, v4 row_shr:2 bound_ctrl:0
        v_max_f32 v4, v4, v4 row_shr:4 bound_ctrl:0
        v_max_f32 v4, v4, v4 row_shr:8 bound_ctrl:0
        v_readlane_b32 s22, v4, 15
        v_max_f32 v4, v4, s22
        v_readlane_b32 s23, v4, 31
        s_wait_alu 0xf1ff
        v_writelane_b32 v19, s23, 0
        v_and_b32 v4, 0x7fffffff, v37
        v_max_f32 v4, v4, v4 row_shr:1 bound_ctrl:0
        v_max_f32 v4, v4, v4 row_shr:2 bound_ctrl:0
        v_max_f32 v4, v4, v4 row_shr:4 bound_ctrl:0
        v_max_f32 v4, v4, v4 row_shr:8 bound_ctrl:0
        v_readlane_b32 s22, v4, 15
        s_wait_alu 0xf1ff
        v_max_f32 v4, v4, s22
        v_readlane_b32 s23, v4, 31
        s_wait_alu 0xf1ff
        v_writelane_b32 v19, s23, 1
        v_and_b32 v4, 0x7fffffff, v38
        v_max_f32 v4, v4, v4 row_shr:1 bound_ctrl:0
        v_max_f32 v4, v4, v4 row_shr:2 bound_ctrl:0
        v_max_f32 v4, v4, v4 row_shr:4 bound_ctrl:0
        v_max_f32 v4, v4, v4 row_shr:8 bound_ctrl:0
        v_readlane_b32 s22, v4, 15
        s_wait_alu 0xf1ff
        v_max_f32 v4, v4, s22
        v_readlane_b32 s23, v4, 31
        s_wait_alu 0xf1ff
        v_writelane_b32 v19, s23, 2
        v_and_b32 v4, 0x7fffffff, v39
        v_max_f32 v4, v4, v4 row_shr:1 bound_ctrl:0
        v_max_f32 v4, v4, v4 row_shr:2 bound_ctrl:0
        v_max_f32 v4, v4, v4 row_shr:4 bound_ctrl:0
        v_max_f32 v4, v4, v4 row_shr:8 bound_ctrl:0
        v_readlane_b32 s22, v4, 15
        s_wait_alu 0xf1ff
        v_max_f32 v4, v4, s22
        v_readlane_b32 s23, v4, 31
        s_wait_alu 0xf1ff
        v_writelane_b32 v19, s23, 3
        v_and_b32 v4, 0x7fffffff, v40
        v_max_f32 v4, v4, v4 row_shr:1 bound_ctrl:0
        v_max_f32 v4, v4, v4 row_shr:2 bound_ctrl:0
        v_max_f32 v4, v4, v4 row_shr:4 bound_ctrl:0
        v_max_f32 v4, v4, v4 row_shr:8 bound_ctrl:0
        v_readlane_b32 s22, v4, 15
        s_wait_alu 0xf1ff
        v_max_f32 v4, v4, s22
        v_readlane_b32 s23, v4, 31
        s_wait_alu 0xf1ff
        v_writelane_b32 v19, s23, 4
        v_and_b32 v4, 0x7fffffff, v41
        v_max_f32 v4, v4, v4 row_shr:1 bound_ctrl:0
        v_max_f32 v4, v4, v4 row_shr:2 bound_ctrl:0
        v_max_f32 v4, v4, v4 row_shr:4 bound_ctrl:0
        v_max_f32 v4, v4, v4 row_shr:8 bound_ctrl:0
        v_readlane_b32 s22, v4, 15
        s_wait_alu 0xf1ff
        v_max_f32 v4, v4, s22
        v_readlane_b32 s23, v4, 31
        s_wait_alu 0xf1ff
        v_writelane_b32 v19, s23, 5
        v_and_b32 v4, 0x7fffffff, v42
        v_max_f32 v4, v4, v4 row_shr:1 bound_ctrl:0
        v_max_f32 v4, v4, v4 row_shr:2 bound_ctrl:0
        v_max_f32 v4, v4, v4 row_shr:4 bound_ctrl:0
        v_max_f32 v4, v4, v4 row_shr:8 bound_ctrl:0
        v_readlane_b32 s22, v4, 15
        s_wait_alu 0xf1ff
        v_max_f32 v4, v4, s22
        v_readlane_b32 s23, v4, 31
        s_wait_alu 0xf1ff
        v_writelane_b32 v19, s23, 6
        v_and_b32 v4, 0x7fffffff, v43
        v_max_f32 v4, v4, v4 row_shr:1 bound_ctrl:0
        v_max_f32 v4, v4, v4 row_shr:2 bound_ctrl:0
        v_max_f32 v4, v4, v4 row_shr:4 bound_ctrl:0
        v_max_f32 v4, v4, v4 row_shr:8 bound_ctrl:0
        v_readlane_b32 s22, v4, 15
        s_wait_alu 0xf1ff
        v_max_f32 v4, v4, s22
        v_readlane_b32 s23, v4, 31
        s_wait_alu 0xf1ff
        v_writelane_b32 v19, s23, 7

        // one division pair for all eight blocks: lane k carries block k
        v_mov_b32 v5, 0x42fe0000
        div_f32 v6, v19, v5, v8, v9, v12, v13, v14
        v_mov_b32 v5, 0x3f800000
        div_f32 v7, v5, v6, v8, v9, v12, v13, v14
        v_cmp_neq_f32_e32 vcc_lo, 0, v6
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v7, 0, v7, vcc_lo

        v_readlane_b32 s22, v7, 0
        s_wait_alu 0xf1ff
        v_mul_f32 v15, s22, v36
        v_rndne_f32 v15, v15
        v_cvt_i32_f32 v15, v15
        global_store_byte v18, v15, s[20:21] offset:0
        v_readlane_b32 s22, v7, 1
        s_wait_alu 0xf1ff
        v_mul_f32 v15, s22, v37
        v_rndne_f32 v15, v15
        v_cvt_i32_f32 v15, v15
        global_store_byte v18, v15, s[20:21] offset:576
        v_readlane_b32 s22, v7, 2
        s_wait_alu 0xf1ff
        v_mul_f32 v15, s22, v38
        v_rndne_f32 v15, v15
        v_cvt_i32_f32 v15, v15
        global_store_byte v18, v15, s[20:21] offset:1152
        v_readlane_b32 s22, v7, 3
        s_wait_alu 0xf1ff
        v_mul_f32 v15, s22, v39
        v_rndne_f32 v15, v15
        v_cvt_i32_f32 v15, v15
        global_store_byte v18, v15, s[20:21] offset:1728
        v_readlane_b32 s22, v7, 4
        s_wait_alu 0xf1ff
        v_mul_f32 v15, s22, v40
        v_rndne_f32 v15, v15
        v_cvt_i32_f32 v15, v15
        global_store_byte v18, v15, s[20:21] offset:2304
        v_readlane_b32 s22, v7, 5
        s_wait_alu 0xf1ff
        v_mul_f32 v15, s22, v41
        v_rndne_f32 v15, v15
        v_cvt_i32_f32 v15, v15
        global_store_byte v18, v15, s[20:21] offset:2880
        v_readlane_b32 s22, v7, 6
        s_wait_alu 0xf1ff
        v_mul_f32 v15, s22, v42
        v_rndne_f32 v15, v15
        v_cvt_i32_f32 v15, v15
        global_store_byte v18, v15, s[20:21] offset:3456
        v_readlane_b32 s22, v7, 7
        s_wait_alu 0xf1ff
        v_mul_f32 v15, s22, v43
        v_rndne_f32 v15, v15
        v_cvt_i32_f32 v15, v15
        global_store_byte v18, v15, s[20:21] offset:4032

        // the eight block scales, all under one lane-zero mask
        v_cmp_eq_u32_e32 vcc_lo, 0, v11
        s_and_saveexec_b32 s24, vcc_lo
        v_readlane_b32 s22, v6, 0
        s_wait_alu 0xf1ff
        v_mov_b32 v12, s22
        global_store_dword v17, v12, s[20:21] offset:0
        v_readlane_b32 s22, v6, 1
        s_wait_alu 0xf1ff
        v_mov_b32 v12, s22
        global_store_dword v17, v12, s[20:21] offset:576
        v_readlane_b32 s22, v6, 2
        s_wait_alu 0xf1ff
        v_mov_b32 v12, s22
        global_store_dword v17, v12, s[20:21] offset:1152
        v_readlane_b32 s22, v6, 3
        s_wait_alu 0xf1ff
        v_mov_b32 v12, s22
        global_store_dword v17, v12, s[20:21] offset:1728
        v_readlane_b32 s22, v6, 4
        s_wait_alu 0xf1ff
        v_mov_b32 v12, s22
        global_store_dword v17, v12, s[20:21] offset:2304
        v_readlane_b32 s22, v6, 5
        s_wait_alu 0xf1ff
        v_mov_b32 v12, s22
        global_store_dword v17, v12, s[20:21] offset:2880
        v_readlane_b32 s22, v6, 6
        s_wait_alu 0xf1ff
        v_mov_b32 v12, s22
        global_store_dword v17, v12, s[20:21] offset:3456
        v_readlane_b32 s22, v6, 7
        s_wait_alu 0xf1ff
        v_mov_b32 v12, s22
        global_store_dword v17, v12, s[20:21] offset:4032
        s_mov_b32 exec_lo, s24
        s_waitcnt vmcnt(0)
        s_endpgm
