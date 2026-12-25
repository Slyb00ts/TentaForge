// =============================================================================
// File: mx_activation_fp8_maximum_gfx1201_v1.s
// Description: Prototype gfx1201 first half of the E4M3 activation quantization (TF-P02-095 S14, lossy, default off): each of a group of sixteen tokens' largest magnitude over one part of its half-precision activation tiles, the eight waves of a workgroup reduced through the group segment.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj mx_activation_fp8_maximum_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx4 s[4:7], s[0:1], 0x0
        s_load_dword s10, s[0:1], 0x18
        s_load_dword s23, s[0:1], 0x1c
        s_wait_kmcnt 0x0
        v_and_b32 v1, 31, v0
        v_lshrrev_b32 v2, 5, v0
        v_readfirstlane_b32 s13, v2
        // the workgroup is group * parts + part; a part is (steps * 16) / parts tiles
        s_mov_b32 s14, ttmp9
        v_mov_b32 v7, s14
        v_cvt_f32_u32 v5, s23
        v_rcp_iflag_f32 v5, v5
        s_nop 1
        v_mul_f32 v5, 0x3f7ffffc, v5
        v_cvt_f32_u32 v6, v7
        v_mul_f32 v5, v6, v5
        v_trunc_f32 v5, v5
        v_cvt_u32_f32 v5, v5
        v_mul_lo_u32 v6, s23, v5
        v_sub_u32 v6, v7, v6
        v_cmp_ge_u32 vcc_lo, v6, s23
        v_mov_b32 v7, s23
        v_cndmask_b32 v7, 0, v7, vcc_lo
        v_sub_u32 v6, v6, v7
        v_mov_b32 v7, 1
        v_cndmask_b32 v7, 0, v7, vcc_lo
        v_add_u32 v5, v5, v7
        v_readfirstlane_b32 s24, v5
        v_readfirstlane_b32 s25, v6
        s_lshl_b32 s11, s10, 4
        s_mul_i32 s12, s24, s11
        v_mov_b32 v7, s11
        v_cvt_f32_u32 v5, s23
        v_rcp_iflag_f32 v5, v5
        s_nop 1
        v_mul_f32 v5, 0x3f7ffffc, v5
        v_cvt_f32_u32 v6, v7
        v_mul_f32 v5, v6, v5
        v_trunc_f32 v5, v5
        v_cvt_u32_f32 v5, v5
        v_mul_lo_u32 v6, s23, v5
        v_sub_u32 v6, v7, v6
        v_cmp_ge_u32 vcc_lo, v6, s23
        v_mov_b32 v7, s23
        s_wait_alu 0xfffd
        v_cndmask_b32 v7, 0, v7, vcc_lo
        v_sub_u32 v6, v6, v7
        v_mov_b32 v7, 1
        v_cndmask_b32 v7, 0, v7, vcc_lo
        v_add_u32 v5, v5, v7
        v_readfirstlane_b32 s11, v5
        s_mul_i32 s15, s25, s11
        s_wait_alu 0xfffe
        s_add_u32 s12, s12, s15
        v_lshlrev_b32 v3, 4, v1
        v_lshlrev_b32 v4, 3, v1
        v_mov_b32 v5, 0
        s_mov_b32 s14, s13
.Lmaximum:
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s14, s11
        s_cbranch_scc1 .Lmaximum_done
        s_add_u32 s15, s12, s14
        s_wait_alu 0xfffe
        s_lshl_b32 s15, s15, 9
        s_wait_alu 0xfffe
        v_add_u32 v6, s15, v3
        global_load_dwordx4 v[8:11], v6, s[4:5]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_cvt_f32_f16 v12, v8
        v_lshrrev_b32 v13, 16, v8
        v_cvt_f32_f16 v13, v13
        v_maximum_f32 v5, |v12|, v5
        v_maximum_f32 v5, |v13|, v5
        v_cvt_f32_f16 v12, v9
        v_lshrrev_b32 v13, 16, v9
        v_cvt_f32_f16 v13, v13
        v_maximum_f32 v5, |v12|, v5
        v_maximum_f32 v5, |v13|, v5
        v_cvt_f32_f16 v12, v10
        v_lshrrev_b32 v13, 16, v10
        v_cvt_f32_f16 v13, v13
        v_maximum_f32 v5, |v12|, v5
        v_maximum_f32 v5, |v13|, v5
        v_cvt_f32_f16 v12, v11
        v_lshrrev_b32 v13, 16, v11
        v_cvt_f32_f16 v13, v13
        v_maximum_f32 v5, |v12|, v5
        v_maximum_f32 v5, |v13|, v5
        s_add_u32 s14, s14, 8
        s_branch .Lmaximum
.Lmaximum_done:
        // the eight waves' maxima through the group segment, then the token's two halves
        v_lshlrev_b32 v6, 2, v0
        ds_store_b32 v6, v5
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        s_cmp_eq_u32 s13, 0
        s_cbranch_scc0 .Ldone
        v_lshlrev_b32 v6, 2, v1
        v_mov_b32 v5, 0
        ds_load_b32 v7, v6 offset:0
        s_wait_dscnt 0x0
        v_maximum_f32 v5, v7, v5
        ds_load_b32 v7, v6 offset:128
        s_wait_dscnt 0x0
        v_maximum_f32 v5, v7, v5
        ds_load_b32 v7, v6 offset:256
        s_wait_dscnt 0x0
        v_maximum_f32 v5, v7, v5
        ds_load_b32 v7, v6 offset:384
        s_wait_dscnt 0x0
        v_maximum_f32 v5, v7, v5
        ds_load_b32 v7, v6 offset:512
        s_wait_dscnt 0x0
        v_maximum_f32 v5, v7, v5
        ds_load_b32 v7, v6 offset:640
        s_wait_dscnt 0x0
        v_maximum_f32 v5, v7, v5
        ds_load_b32 v7, v6 offset:768
        s_wait_dscnt 0x0
        v_maximum_f32 v5, v7, v5
        ds_load_b32 v7, v6 offset:896
        s_wait_dscnt 0x0
        v_maximum_f32 v5, v7, v5
        s_mov_b32 s28, 0x76543210
        s_mov_b32 s29, 0xfedcba98
        v_permlanex16_b32 v7, v5, s28, s29
        v_maximum_f32 v5, v7, v5
        // this part's sixteen maxima, from the first sixteen lanes
        v_cmp_gt_u32_e32 vcc_lo, 16, v1
        s_and_saveexec_b32 s16, vcc_lo
        s_lshl_b32 s17, ttmp9, 6
        v_lshlrev_b32 v6, 2, v1
        v_add_u32 v6, s17, v6
        global_store_dword v6, v5, s[6:7]
        s_mov_b32 exec_lo, s16
.Ldone:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_endpgm
