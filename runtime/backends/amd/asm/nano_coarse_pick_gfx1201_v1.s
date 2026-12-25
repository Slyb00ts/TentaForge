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
        s_mul_i32 s12, ttmp9, 32768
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
        global_load_dwordx4 v[32:35], v2, s[4:5] offset:2048
        global_load_dwordx4 v[36:39], v2, s[4:5] offset:2560
        global_load_dwordx4 v[40:43], v2, s[4:5] offset:3072
        global_load_dwordx4 v[44:47], v2, s[4:5] offset:3584
        global_load_dwordx4 v[48:51], v2, s[4:5] offset:4096
        global_load_dwordx4 v[52:55], v2, s[4:5] offset:4608
        global_load_dwordx4 v[56:59], v2, s[4:5] offset:5120
        global_load_dwordx4 v[60:63], v2, s[4:5] offset:5632
        global_load_dwordx4 v[64:67], v2, s[4:5] offset:6144
        global_load_dwordx4 v[68:71], v2, s[4:5] offset:6656
        global_load_dwordx4 v[72:75], v2, s[4:5] offset:7168
        global_load_dwordx4 v[76:79], v2, s[4:5] offset:7680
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
        v_cmp_gt_f32 vcc_lo, v32, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v32, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v33, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v33, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v34, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v34, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v35, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v35, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_add_nc_u32 v5, 124, v5
        v_cmp_gt_f32 vcc_lo, v36, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v36, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v37, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v37, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v38, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v38, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v39, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v39, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_add_nc_u32 v5, 124, v5
        v_cmp_gt_f32 vcc_lo, v40, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v40, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v41, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v41, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v42, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v42, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v43, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v43, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_add_nc_u32 v5, 124, v5
        v_cmp_gt_f32 vcc_lo, v44, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v44, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v45, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v45, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v46, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v46, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v47, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v47, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_add_nc_u32 v5, 124, v5
        v_cmp_gt_f32 vcc_lo, v48, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v48, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v49, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v49, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v50, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v50, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v51, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v51, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_add_nc_u32 v5, 124, v5
        v_cmp_gt_f32 vcc_lo, v52, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v52, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v53, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v53, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v54, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v54, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v55, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v55, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_add_nc_u32 v5, 124, v5
        v_cmp_gt_f32 vcc_lo, v56, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v56, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v57, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v57, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v58, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v58, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v59, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v59, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_add_nc_u32 v5, 124, v5
        v_cmp_gt_f32 vcc_lo, v60, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v60, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v61, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v61, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v62, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v62, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v63, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v63, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_add_nc_u32 v5, 124, v5
        v_cmp_gt_f32 vcc_lo, v64, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v64, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v65, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v65, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v66, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v66, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v67, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v67, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_add_nc_u32 v5, 124, v5
        v_cmp_gt_f32 vcc_lo, v68, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v68, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v69, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v69, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v70, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v70, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v71, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v71, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_add_nc_u32 v5, 124, v5
        v_cmp_gt_f32 vcc_lo, v72, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v72, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v73, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v73, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v74, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v74, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v75, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v75, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_add_nc_u32 v5, 124, v5
        v_cmp_gt_f32 vcc_lo, v76, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v76, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v77, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v77, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v78, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v78, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v79, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v79, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_add_nc_u32 v5, 124, v5
        global_load_dwordx4 v[16:19], v2, s[4:5] offset:8192
        global_load_dwordx4 v[20:23], v2, s[4:5] offset:8704
        global_load_dwordx4 v[24:27], v2, s[4:5] offset:9216
        global_load_dwordx4 v[28:31], v2, s[4:5] offset:9728
        global_load_dwordx4 v[32:35], v2, s[4:5] offset:10240
        global_load_dwordx4 v[36:39], v2, s[4:5] offset:10752
        global_load_dwordx4 v[40:43], v2, s[4:5] offset:11264
        global_load_dwordx4 v[44:47], v2, s[4:5] offset:11776
        global_load_dwordx4 v[48:51], v2, s[4:5] offset:12288
        global_load_dwordx4 v[52:55], v2, s[4:5] offset:12800
        global_load_dwordx4 v[56:59], v2, s[4:5] offset:13312
        global_load_dwordx4 v[60:63], v2, s[4:5] offset:13824
        global_load_dwordx4 v[64:67], v2, s[4:5] offset:14336
        global_load_dwordx4 v[68:71], v2, s[4:5] offset:14848
        global_load_dwordx4 v[72:75], v2, s[4:5] offset:15360
        global_load_dwordx4 v[76:79], v2, s[4:5] offset:15872
        s_wait_loadcnt 0x0
        v_cmp_gt_f32 vcc_lo, v16, v3
        s_wait_alu 0xfffd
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
        v_cmp_gt_f32 vcc_lo, v32, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v32, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v33, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v33, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v34, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v34, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v35, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v35, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_add_nc_u32 v5, 124, v5
        v_cmp_gt_f32 vcc_lo, v36, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v36, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v37, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v37, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v38, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v38, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v39, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v39, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_add_nc_u32 v5, 124, v5
        v_cmp_gt_f32 vcc_lo, v40, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v40, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v41, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v41, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v42, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v42, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v43, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v43, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_add_nc_u32 v5, 124, v5
        v_cmp_gt_f32 vcc_lo, v44, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v44, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v45, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v45, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v46, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v46, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v47, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v47, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_add_nc_u32 v5, 124, v5
        v_cmp_gt_f32 vcc_lo, v48, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v48, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v49, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v49, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v50, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v50, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v51, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v51, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_add_nc_u32 v5, 124, v5
        v_cmp_gt_f32 vcc_lo, v52, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v52, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v53, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v53, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v54, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v54, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v55, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v55, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_add_nc_u32 v5, 124, v5
        v_cmp_gt_f32 vcc_lo, v56, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v56, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v57, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v57, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v58, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v58, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v59, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v59, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_add_nc_u32 v5, 124, v5
        v_cmp_gt_f32 vcc_lo, v60, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v60, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v61, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v61, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v62, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v62, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v63, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v63, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_add_nc_u32 v5, 124, v5
        v_cmp_gt_f32 vcc_lo, v64, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v64, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v65, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v65, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v66, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v66, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v67, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v67, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_add_nc_u32 v5, 124, v5
        v_cmp_gt_f32 vcc_lo, v68, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v68, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v69, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v69, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v70, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v70, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v71, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v71, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_add_nc_u32 v5, 124, v5
        v_cmp_gt_f32 vcc_lo, v72, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v72, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v73, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v73, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v74, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v74, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v75, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v75, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_add_nc_u32 v5, 124, v5
        v_cmp_gt_f32 vcc_lo, v76, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v76, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v77, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v77, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v78, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v78, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v79, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v79, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_add_nc_u32 v5, 124, v5
        global_load_dwordx4 v[16:19], v2, s[4:5] offset:16384
        global_load_dwordx4 v[20:23], v2, s[4:5] offset:16896
        global_load_dwordx4 v[24:27], v2, s[4:5] offset:17408
        global_load_dwordx4 v[28:31], v2, s[4:5] offset:17920
        global_load_dwordx4 v[32:35], v2, s[4:5] offset:18432
        global_load_dwordx4 v[36:39], v2, s[4:5] offset:18944
        global_load_dwordx4 v[40:43], v2, s[4:5] offset:19456
        global_load_dwordx4 v[44:47], v2, s[4:5] offset:19968
        global_load_dwordx4 v[48:51], v2, s[4:5] offset:20480
        global_load_dwordx4 v[52:55], v2, s[4:5] offset:20992
        global_load_dwordx4 v[56:59], v2, s[4:5] offset:21504
        global_load_dwordx4 v[60:63], v2, s[4:5] offset:22016
        global_load_dwordx4 v[64:67], v2, s[4:5] offset:22528
        global_load_dwordx4 v[68:71], v2, s[4:5] offset:23040
        global_load_dwordx4 v[72:75], v2, s[4:5] offset:23552
        global_load_dwordx4 v[76:79], v2, s[4:5] offset:24064
        s_wait_loadcnt 0x0
        v_cmp_gt_f32 vcc_lo, v16, v3
        s_wait_alu 0xfffd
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
        v_cmp_gt_f32 vcc_lo, v32, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v32, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v33, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v33, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v34, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v34, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v35, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v35, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_add_nc_u32 v5, 124, v5
        v_cmp_gt_f32 vcc_lo, v36, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v36, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v37, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v37, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v38, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v38, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v39, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v39, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_add_nc_u32 v5, 124, v5
        v_cmp_gt_f32 vcc_lo, v40, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v40, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v41, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v41, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v42, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v42, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v43, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v43, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_add_nc_u32 v5, 124, v5
        v_cmp_gt_f32 vcc_lo, v44, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v44, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v45, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v45, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v46, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v46, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v47, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v47, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_add_nc_u32 v5, 124, v5
        v_cmp_gt_f32 vcc_lo, v48, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v48, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v49, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v49, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v50, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v50, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v51, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v51, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_add_nc_u32 v5, 124, v5
        v_cmp_gt_f32 vcc_lo, v52, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v52, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v53, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v53, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v54, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v54, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v55, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v55, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_add_nc_u32 v5, 124, v5
        v_cmp_gt_f32 vcc_lo, v56, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v56, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v57, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v57, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v58, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v58, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v59, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v59, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_add_nc_u32 v5, 124, v5
        v_cmp_gt_f32 vcc_lo, v60, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v60, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v61, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v61, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v62, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v62, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v63, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v63, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_add_nc_u32 v5, 124, v5
        v_cmp_gt_f32 vcc_lo, v64, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v64, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v65, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v65, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v66, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v66, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v67, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v67, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_add_nc_u32 v5, 124, v5
        v_cmp_gt_f32 vcc_lo, v68, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v68, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v69, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v69, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v70, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v70, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v71, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v71, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_add_nc_u32 v5, 124, v5
        v_cmp_gt_f32 vcc_lo, v72, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v72, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v73, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v73, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v74, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v74, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v75, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v75, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_add_nc_u32 v5, 124, v5
        v_cmp_gt_f32 vcc_lo, v76, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v76, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v77, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v77, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v78, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v78, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v79, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v79, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_add_nc_u32 v5, 124, v5
        global_load_dwordx4 v[16:19], v2, s[4:5] offset:24576
        global_load_dwordx4 v[20:23], v2, s[4:5] offset:25088
        global_load_dwordx4 v[24:27], v2, s[4:5] offset:25600
        global_load_dwordx4 v[28:31], v2, s[4:5] offset:26112
        global_load_dwordx4 v[32:35], v2, s[4:5] offset:26624
        global_load_dwordx4 v[36:39], v2, s[4:5] offset:27136
        global_load_dwordx4 v[40:43], v2, s[4:5] offset:27648
        global_load_dwordx4 v[44:47], v2, s[4:5] offset:28160
        global_load_dwordx4 v[48:51], v2, s[4:5] offset:28672
        global_load_dwordx4 v[52:55], v2, s[4:5] offset:29184
        global_load_dwordx4 v[56:59], v2, s[4:5] offset:29696
        global_load_dwordx4 v[60:63], v2, s[4:5] offset:30208
        global_load_dwordx4 v[64:67], v2, s[4:5] offset:30720
        global_load_dwordx4 v[68:71], v2, s[4:5] offset:31232
        global_load_dwordx4 v[72:75], v2, s[4:5] offset:31744
        global_load_dwordx4 v[76:79], v2, s[4:5] offset:32256
        s_wait_loadcnt 0x0
        v_cmp_gt_f32 vcc_lo, v16, v3
        s_wait_alu 0xfffd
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
        v_cmp_gt_f32 vcc_lo, v32, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v32, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v33, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v33, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v34, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v34, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v35, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v35, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_add_nc_u32 v5, 124, v5
        v_cmp_gt_f32 vcc_lo, v36, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v36, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v37, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v37, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v38, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v38, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v39, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v39, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_add_nc_u32 v5, 124, v5
        v_cmp_gt_f32 vcc_lo, v40, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v40, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v41, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v41, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v42, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v42, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v43, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v43, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_add_nc_u32 v5, 124, v5
        v_cmp_gt_f32 vcc_lo, v44, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v44, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v45, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v45, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v46, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v46, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v47, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v47, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_add_nc_u32 v5, 124, v5
        v_cmp_gt_f32 vcc_lo, v48, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v48, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v49, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v49, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v50, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v50, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v51, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v51, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_add_nc_u32 v5, 124, v5
        v_cmp_gt_f32 vcc_lo, v52, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v52, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v53, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v53, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v54, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v54, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v55, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v55, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_add_nc_u32 v5, 124, v5
        v_cmp_gt_f32 vcc_lo, v56, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v56, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v57, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v57, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v58, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v58, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v59, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v59, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_add_nc_u32 v5, 124, v5
        v_cmp_gt_f32 vcc_lo, v60, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v60, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v61, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v61, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v62, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v62, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v63, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v63, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_add_nc_u32 v5, 124, v5
        v_cmp_gt_f32 vcc_lo, v64, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v64, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v65, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v65, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v66, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v66, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v67, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v67, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_add_nc_u32 v5, 124, v5
        v_cmp_gt_f32 vcc_lo, v68, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v68, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v69, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v69, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v70, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v70, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v71, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v71, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_add_nc_u32 v5, 124, v5
        v_cmp_gt_f32 vcc_lo, v72, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v72, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v73, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v73, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v74, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v74, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v75, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v75, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_add_nc_u32 v5, 124, v5
        v_cmp_gt_f32 vcc_lo, v76, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v76, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v77, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v77, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v78, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v78, vcc_lo
        v_cndmask_b32 v4, v4, v5, vcc_lo
        v_add_nc_u32 v5, 1, v5
        v_cmp_gt_f32 vcc_lo, v79, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v79, vcc_lo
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
