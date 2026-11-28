// =============================================================================
// File: dflash_conv_gfx1201_v1.s
// Description: Project-owned gfx1201 DFlash drafter convolution: two taps a channel, each a static weight plus a per-token delta of the channel's group, over the previous and the current row of a draft block, the previous row zero at the block's start.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj dflash_conv_gfx1201_v1.s
// =============================================================================

        .text
        // s[4:5] out, s[6:7] x, s[8:9] weights, s[10:11] coefficients
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        // s12 width, s13 coefficient stride, s14 groups, s15 block mask
        s_load_dwordx4 s[12:15], s[0:1], 0x20
        // s16 group shift, s17 iterations of 256 channels
        s_load_dwordx2 s[16:17], s[0:1], 0x30
        s_wait_kmcnt 0x0
        // the row this workgroup walks
        s_mov_b32 s28, ttmp9
        s_mul_i32 s18, s28, s12
        s_lshl_b32 s18, s18, 2
        // the previous row's byte offset; read only when this row is not a block's first
        s_lshl_b32 s20, s12, 2
        s_sub_u32 s19, s18, s20
        s_and_b32 s21, s28, s15
        // this row's coefficients, and the distance from the current tap's to the previous
        s_mul_i32 s22, s28, s13
        s_lshl_b32 s22, s22, 2
        s_lshl_b32 s23, s14, 2
        s_mov_b32 s26, 0
        v_mov_b32 v1, v0
.Lchannel:
        v_lshlrev_b32 v2, 2, v1
        v_add_u32 v3, s18, v2
        global_load_dword v4, v3, s[6:7]
        v_mov_b32 v5, 0
        s_cmp_eq_u32 s21, 0
        s_cbranch_scc1 .Lfirst
        v_add_u32 v6, s19, v2
        global_load_dword v5, v6, s[6:7]
.Lfirst:
        v_lshlrev_b32 v7, 3, v1
        global_load_dwordx2 v[8:9], v7, s[8:9]
        v_lshrrev_b32 v10, s16, v1
        v_lshlrev_b32 v10, 2, v10
        v_add_u32 v10, s22, v10
        global_load_dword v11, v10, s[10:11]
        v_add_u32 v12, s23, v10
        global_load_dword v13, v12, s[10:11]
        s_wait_loadcnt 0x0
        // w0 + d0 multiplies the previous row, w1 + d1 the current one
        v_add_f32 v8, v8, v13
        v_add_f32 v9, v9, v11
        v_mul_f32 v14, v9, v4
        v_fmac_f32 v14, v8, v5
        global_store_dword v3, v14, s[4:5]
        v_add_u32 v1, 256, v1
        s_add_u32 s26, s26, 1
        s_cmp_lt_u32 s26, s17
        s_cbranch_scc1 .Lchannel
        s_wait_storecnt 0x0
        s_endpgm
