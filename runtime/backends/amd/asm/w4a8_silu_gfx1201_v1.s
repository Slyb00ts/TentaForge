// =============================================================================
// File: w4a8_silu_gfx1201_v1.s
// Description: Project-owned gfx1201 W4A8 SiLU (ADR-0050 amendment of 2026-11-12 §6, TF-P02-138 F3a): the gate-and-up program's SiLU over an array, one thread a value: t = g * -log2(e), the five-FMA 2^f polynomial, E = Q * 2^n, +inf at t >= 128 and +0 below -32, then the IEEE division g / (1 + E), a NaN canonical; denormals kept.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj w4a8_silu_gfx1201_v1.s
// =============================================================================

        .text
        // s[4:5] out, s[6:7] values, s8 count
        s_load_dwordx4 s[4:7], s[0:1], 0x0
        s_load_dword s8, s[0:1], 0x10
        s_wait_kmcnt 0x0
        s_lshl_b32 s9, ttmp9, 8
        v_add_nc_u32 v1, s9, v0
        v_cmp_gt_u32 vcc_lo, s8, v1
        s_and_saveexec_b32 s10, vcc_lo
        s_cbranch_execz .Ls_end
        v_lshlrev_b32 v2, 2, v1
        global_load_dword v3, v2, s[6:7]
        s_wait_loadcnt 0x0
        s_mov_b32 s16, 0x3f31725d
        s_mov_b32 s17, 0x3e75edb4
        s_mov_b32 s18, 0x3d648e33
        s_mov_b32 s19, 0x3c13bcbc
        s_mov_b32 s20, 0x3af4ba64
        v_mul_f32 v5, 0xbfb8aa3b, v3
        v_floor_f32 v6, v5
        v_sub_f32 v7, v5, v6
        v_fma_f32 v8, s20, v7, s19
        v_fma_f32 v8, v8, v7, s18
        v_fma_f32 v8, v8, v7, s17
        v_fma_f32 v8, v8, v7, s16
        v_fma_f32 v8, v8, v7, 1.0
        v_cvt_i32_f32 v6, v6
        v_ldexp_f32 v9, v8, v6
        v_cmp_le_f32 vcc_lo, 0x43000000, v5
        v_cndmask_b32_e64 v9, v9, 0x7f800000, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0xc2000000, v5
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v9, v9, 0, vcc_lo
        v_add_f32 v10, 1.0, v9
        v_div_scale_f32 v11, null, v10, v10, v3
        v_rcp_f32 v12, v11
        v_xor_b32 v11, 0x80000000, v11
        v_fma_f32 v13, v11, v12, 1.0
        v_fmac_f32 v12, v13, v12
        v_div_scale_f32 v13, vcc_lo, v3, v10, v3
        v_mul_f32 v14, v13, v12
        v_fma_f32 v15, v11, v14, v13
        v_fmac_f32 v14, v15, v12
        v_fmac_f32 v13, v11, v14
        s_wait_alu 0xfffd
        v_div_fmas_f32 v11, v13, v12, v14
        v_div_fixup_f32 v4, v11, v10, v3
        v_cmp_u_f32 vcc_lo, v4, v4
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v4, v4, 0x7fc00000, vcc_lo
        global_store_dword v2, v4, s[4:5]
.Ls_end:
        s_endpgm
