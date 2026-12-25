// =============================================================================
// File: nano_coarse_pick_gfx1201_v1.s
// Description: The best of the scored candidates of the Nano head.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj nano_coarse_pick_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        v_and_b32 v0, 31, v0
        v_lshlrev_b32 v1, 2, v0
        s_mov_b32 s40, 0x76543210
        s_mov_b32 s41, 0xfedcba98
        v_lshlrev_b32 v2, 4, v0
        s_mul_i32 s12, ttmp9, 2048
        s_lshl_b32 s13, ttmp9, 4
        s_lshl_b32 s14, ttmp9, 2
        v_mov_b32 v3, 0xff800000
        v_mov_b32 v4, -1
        s_wait_kmcnt 0x0
        s_add_u32 s4, s4, s12
        s_addc_u32 s5, s5, 0
        s_add_u32 s6, s6, s12
        s_addc_u32 s7, s7, 0
        s_add_u32 s8, s8, s13
        s_addc_u32 s9, s9, 0
        s_add_u32 s10, s10, s14
        s_addc_u32 s11, s11, 0
        v_mov_b32 v5, v1
        global_load_dwordx4 v[16:19], v2, s[4:5] offset:0
        global_load_dwordx4 v[20:23], v2, s[4:5] offset:512
        global_load_dwordx4 v[24:27], v2, s[4:5] offset:1024
        global_load_dwordx4 v[28:31], v2, s[4:5] offset:1536
        s_wait_loadcnt 0x0
        v_cmp_gt_f32 vcc_lo, v16, v3
        v_cndmask_b32 v3, v3, v16, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v17, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v17, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v18, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v18, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v19, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v19, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_add_nc_u32 v5, 124, v5
        v_cmp_gt_f32 vcc_lo, v20, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v20, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v21, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v21, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v22, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v22, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v23, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v23, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_add_nc_u32 v5, 124, v5
        v_cmp_gt_f32 vcc_lo, v24, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v24, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v25, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v25, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v26, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v26, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v27, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v27, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_add_nc_u32 v5, 124, v5
        v_cmp_gt_f32 vcc_lo, v28, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v28, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v29, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v29, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v30, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v30, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v31, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v31, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_add_nc_u32 v5, 124, v5
        v_mov_b32 v6, v3
        v_mov_b32_dpp v7, v6 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_max_num_f32 v6, v7, v6
        v_mov_b32_dpp v7, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_max_num_f32 v6, v7, v6
        v_mov_b32_dpp v7, v6 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_max_num_f32 v6, v7, v6
        v_mov_b32_dpp v7, v6 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_max_num_f32 v6, v7, v6
        v_permlanex16_b32 v7, v6, s40, s41
        v_max_num_f32 v6, v7, v6
        v_cmp_eq_f32 vcc_lo, v3, v6
        v_mov_b32 v7, -1
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, v7, v4, vcc_lo
        v_mov_b32_dpp v7, v4 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_min_u32 v4, v7, v4
        v_mov_b32_dpp v7, v4 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_min_u32 v4, v7, v4
        v_mov_b32_dpp v7, v4 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_min_u32 v4, v7, v4
        v_mov_b32_dpp v7, v4 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_min_u32 v4, v7, v4
        v_permlanex16_b32 v7, v4, s40, s41
        v_min_u32 v4, v7, v4
        v_mov_b32 v8, -1
        v_mov_b32 v9, 0
        v_mov_b32 v10, v6
        v_mov_b32 v11, 0
        v_mov_b32 v12, 0
        v_cmp_ne_u32 vcc_lo, -1, v4
        s_wait_alu 0
        s_and_b32 exec_lo, vcc_lo, 1
        s_cbranch_execz nothing
        v_lshlrev_b32 v4, 2, v4
        global_load_dword v8, v4, s[6:7]
        v_mov_b32 v9, 1
        s_wait_loadcnt 0x0
nothing:
        s_mov_b32 exec_lo, 1
        global_store_dwordx4 v12, v[8:11], s[8:9]
        global_store_dword v12, v8, s[10:11]
        s_endpgm
