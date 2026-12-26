// =============================================================================
// File: nano_sparse_gather_gfx1201_v1.s
// Description: The sums of a Nano row's listed values by the weights of sixteen heads, 128 columns a wave, on the BF16 matrix unit.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj nano_sparse_gather_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx4 s[12:15], s[0:1], 0x20
        v_and_b32 v0, 31, v0
        v_and_b32 v1, 15, v0
        v_lshrrev_b32 v2, 4, v0
        s_mov_b32 s60, 0x07060302
        s_lshr_b32 s16, ttmp9, 1
        s_and_b32 s17, ttmp9, 1
        s_lshl_b32 s19, s16, 2
        s_wait_kmcnt 0x0
        s_load_dword s18, s[8:9], s19
        s_mul_i32 s19, s16, s14
        s_add_u32 s6, s6, s19
        s_addc_u32 s7, s7, 0
        s_lshl_b32 s19, s16, 16
        s_add_u32 s10, s10, s19
        s_addc_u32 s11, s11, 0
        s_lshl_b32 s19, s16, 14
        s_lshl_b32 s20, s17, 9
        s_add_u32 s19, s19, s20
        s_add_u32 s12, s12, s19
        s_addc_u32 s13, s13, 0
        s_lshl_b32 s19, s17, 7
        v_lshlrev_b32 v3, 3, v1
        v_add_nc_u32 v3, s19, v3
        v_add_co_u32 v4, vcc_lo, s4, v3
        v_add_co_ci_u32_e64 v5, vcc_lo, s5, 0, vcc_lo
        v_dual_mov_b32 v32, 0 :: v_dual_mov_b32 v33, 0
        v_dual_mov_b32 v34, 0 :: v_dual_mov_b32 v35, 0
        v_dual_mov_b32 v36, 0 :: v_dual_mov_b32 v37, 0
        v_dual_mov_b32 v38, 0 :: v_dual_mov_b32 v39, 0
        v_dual_mov_b32 v40, 0 :: v_dual_mov_b32 v41, 0
        v_dual_mov_b32 v42, 0 :: v_dual_mov_b32 v43, 0
        v_dual_mov_b32 v44, 0 :: v_dual_mov_b32 v45, 0
        v_dual_mov_b32 v46, 0 :: v_dual_mov_b32 v47, 0
        v_dual_mov_b32 v48, 0 :: v_dual_mov_b32 v49, 0
        v_dual_mov_b32 v50, 0 :: v_dual_mov_b32 v51, 0
        v_dual_mov_b32 v52, 0 :: v_dual_mov_b32 v53, 0
        v_dual_mov_b32 v54, 0 :: v_dual_mov_b32 v55, 0
        v_dual_mov_b32 v56, 0 :: v_dual_mov_b32 v57, 0
        v_dual_mov_b32 v58, 0 :: v_dual_mov_b32 v59, 0
        v_dual_mov_b32 v60, 0 :: v_dual_mov_b32 v61, 0
        v_dual_mov_b32 v62, 0 :: v_dual_mov_b32 v63, 0
        v_dual_mov_b32 v64, 0 :: v_dual_mov_b32 v65, 0
        v_dual_mov_b32 v66, 0 :: v_dual_mov_b32 v67, 0
        v_dual_mov_b32 v68, 0 :: v_dual_mov_b32 v69, 0
        v_dual_mov_b32 v70, 0 :: v_dual_mov_b32 v71, 0
        v_dual_mov_b32 v72, 0 :: v_dual_mov_b32 v73, 0
        v_dual_mov_b32 v74, 0 :: v_dual_mov_b32 v75, 0
        v_dual_mov_b32 v76, 0 :: v_dual_mov_b32 v77, 0
        v_dual_mov_b32 v78, 0 :: v_dual_mov_b32 v79, 0
        v_dual_mov_b32 v80, 0 :: v_dual_mov_b32 v81, 0
        v_dual_mov_b32 v82, 0 :: v_dual_mov_b32 v83, 0
        v_dual_mov_b32 v84, 0 :: v_dual_mov_b32 v85, 0
        v_dual_mov_b32 v86, 0 :: v_dual_mov_b32 v87, 0
        v_dual_mov_b32 v88, 0 :: v_dual_mov_b32 v89, 0
        v_dual_mov_b32 v90, 0 :: v_dual_mov_b32 v91, 0
        v_dual_mov_b32 v92, 0 :: v_dual_mov_b32 v93, 0
        v_dual_mov_b32 v94, 0 :: v_dual_mov_b32 v95, 0
        // v3 the lane's part of a tile's list, v0 its part of a tile's weights, s22 a slot there is
        v_lshlrev_b32 v3, 5, v2
        v_lshlrev_b32 v0, 5, v1
        v_lshl_add_u32 v0, v2, 4, v0
        s_wait_kmcnt 0x0
        s_cmp_eq_u32 s18, 0
        s_cbranch_scc1 .Lstore
        s_load_dword s22, s[6:7], 0x0
        s_mov_b32 s21, s18
        global_load_dwordx4 v[96:99], v3, s[6:7] offset:0
        global_load_dwordx4 v[100:103], v3, s[6:7] offset:16
        global_load_dwordx4 v[104:107], v3, s[6:7] offset:64
        global_load_dwordx4 v[108:111], v3, s[6:7] offset:80
        s_wait_loadcnt 0x0
        s_wait_kmcnt 0x0
        s_cmp_ge_u32 s21, 32
        s_cbranch_scc1 .Lwhole_first
        v_lshlrev_b32 v6, 3, v2
        v_add_nc_u32 v6, 0, v6
        v_cmp_gt_u32 vcc_lo, s21, v6
        s_wait_alu 0xfffd
        v_cndmask_b32 v96, s22, v96, vcc_lo
        v_lshlrev_b32 v6, 3, v2
        v_add_nc_u32 v6, 1, v6
        v_cmp_gt_u32 vcc_lo, s21, v6
        s_wait_alu 0xfffd
        v_cndmask_b32 v97, s22, v97, vcc_lo
        v_lshlrev_b32 v6, 3, v2
        v_add_nc_u32 v6, 2, v6
        v_cmp_gt_u32 vcc_lo, s21, v6
        s_wait_alu 0xfffd
        v_cndmask_b32 v98, s22, v98, vcc_lo
        v_lshlrev_b32 v6, 3, v2
        v_add_nc_u32 v6, 3, v6
        v_cmp_gt_u32 vcc_lo, s21, v6
        s_wait_alu 0xfffd
        v_cndmask_b32 v99, s22, v99, vcc_lo
        v_lshlrev_b32 v6, 3, v2
        v_add_nc_u32 v6, 4, v6
        v_cmp_gt_u32 vcc_lo, s21, v6
        s_wait_alu 0xfffd
        v_cndmask_b32 v100, s22, v100, vcc_lo
        v_lshlrev_b32 v6, 3, v2
        v_add_nc_u32 v6, 5, v6
        v_cmp_gt_u32 vcc_lo, s21, v6
        s_wait_alu 0xfffd
        v_cndmask_b32 v101, s22, v101, vcc_lo
        v_lshlrev_b32 v6, 3, v2
        v_add_nc_u32 v6, 6, v6
        v_cmp_gt_u32 vcc_lo, s21, v6
        s_wait_alu 0xfffd
        v_cndmask_b32 v102, s22, v102, vcc_lo
        v_lshlrev_b32 v6, 3, v2
        v_add_nc_u32 v6, 7, v6
        v_cmp_gt_u32 vcc_lo, s21, v6
        s_wait_alu 0xfffd
        v_cndmask_b32 v103, s22, v103, vcc_lo
        v_lshlrev_b32 v6, 3, v2
        v_add_nc_u32 v6, 16, v6
        v_cmp_gt_u32 vcc_lo, s21, v6
        s_wait_alu 0xfffd
        v_cndmask_b32 v104, s22, v104, vcc_lo
        v_lshlrev_b32 v6, 3, v2
        v_add_nc_u32 v6, 17, v6
        v_cmp_gt_u32 vcc_lo, s21, v6
        s_wait_alu 0xfffd
        v_cndmask_b32 v105, s22, v105, vcc_lo
        v_lshlrev_b32 v6, 3, v2
        v_add_nc_u32 v6, 18, v6
        v_cmp_gt_u32 vcc_lo, s21, v6
        s_wait_alu 0xfffd
        v_cndmask_b32 v106, s22, v106, vcc_lo
        v_lshlrev_b32 v6, 3, v2
        v_add_nc_u32 v6, 19, v6
        v_cmp_gt_u32 vcc_lo, s21, v6
        s_wait_alu 0xfffd
        v_cndmask_b32 v107, s22, v107, vcc_lo
        v_lshlrev_b32 v6, 3, v2
        v_add_nc_u32 v6, 20, v6
        v_cmp_gt_u32 vcc_lo, s21, v6
        s_wait_alu 0xfffd
        v_cndmask_b32 v108, s22, v108, vcc_lo
        v_lshlrev_b32 v6, 3, v2
        v_add_nc_u32 v6, 21, v6
        v_cmp_gt_u32 vcc_lo, s21, v6
        s_wait_alu 0xfffd
        v_cndmask_b32 v109, s22, v109, vcc_lo
        v_lshlrev_b32 v6, 3, v2
        v_add_nc_u32 v6, 22, v6
        v_cmp_gt_u32 vcc_lo, s21, v6
        s_wait_alu 0xfffd
        v_cndmask_b32 v110, s22, v110, vcc_lo
        v_lshlrev_b32 v6, 3, v2
        v_add_nc_u32 v6, 23, v6
        v_cmp_gt_u32 vcc_lo, s21, v6
        s_wait_alu 0xfffd
        v_cndmask_b32 v111, s22, v111, vcc_lo
.Lwhole_first:
        v_mad_co_u64_u32 v[6:7], null, v96, 0x100, v[4:5]
        global_load_dwordx2 v[128:129], v[6:7], off
        v_mad_co_u64_u32 v[6:7], null, v97, 0x100, v[4:5]
        global_load_dwordx2 v[130:131], v[6:7], off
        v_mad_co_u64_u32 v[6:7], null, v98, 0x100, v[4:5]
        global_load_dwordx2 v[132:133], v[6:7], off
        v_mad_co_u64_u32 v[6:7], null, v99, 0x100, v[4:5]
        global_load_dwordx2 v[134:135], v[6:7], off
        v_mad_co_u64_u32 v[6:7], null, v100, 0x100, v[4:5]
        global_load_dwordx2 v[136:137], v[6:7], off
        v_mad_co_u64_u32 v[6:7], null, v101, 0x100, v[4:5]
        global_load_dwordx2 v[138:139], v[6:7], off
        v_mad_co_u64_u32 v[6:7], null, v102, 0x100, v[4:5]
        global_load_dwordx2 v[140:141], v[6:7], off
        v_mad_co_u64_u32 v[6:7], null, v103, 0x100, v[4:5]
        global_load_dwordx2 v[142:143], v[6:7], off
        global_load_dwordx4 v[112:115], v0, s[10:11] offset:0
        v_mad_co_u64_u32 v[6:7], null, v104, 0x100, v[4:5]
        global_load_dwordx2 v[144:145], v[6:7], off
        v_mad_co_u64_u32 v[6:7], null, v105, 0x100, v[4:5]
        global_load_dwordx2 v[146:147], v[6:7], off
        v_mad_co_u64_u32 v[6:7], null, v106, 0x100, v[4:5]
        global_load_dwordx2 v[148:149], v[6:7], off
        v_mad_co_u64_u32 v[6:7], null, v107, 0x100, v[4:5]
        global_load_dwordx2 v[150:151], v[6:7], off
        v_mad_co_u64_u32 v[6:7], null, v108, 0x100, v[4:5]
        global_load_dwordx2 v[152:153], v[6:7], off
        v_mad_co_u64_u32 v[6:7], null, v109, 0x100, v[4:5]
        global_load_dwordx2 v[154:155], v[6:7], off
        v_mad_co_u64_u32 v[6:7], null, v110, 0x100, v[4:5]
        global_load_dwordx2 v[156:157], v[6:7], off
        v_mad_co_u64_u32 v[6:7], null, v111, 0x100, v[4:5]
        global_load_dwordx2 v[158:159], v[6:7], off
        global_load_dwordx4 v[116:119], v0, s[10:11] offset:512
        s_add_u32 s10, s10, 1024
        s_addc_u32 s11, s11, 0
        s_cmp_le_u32 s21, 32
        s_cbranch_scc1 .Llisted_first
        global_load_dwordx4 v[96:99], v3, s[6:7] offset:128
        global_load_dwordx4 v[100:103], v3, s[6:7] offset:144
        global_load_dwordx4 v[104:107], v3, s[6:7] offset:192
        global_load_dwordx4 v[108:111], v3, s[6:7] offset:208
.Llisted_first:
        s_add_u32 s6, s6, 128
        s_addc_u32 s7, s7, 0
        // s18 the positions left from the turn on
.Lturns:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_wait_alu 0xfffe
        s_cmp_le_u32 s18, 32
        s_cbranch_scc1 .Lasked0
        s_sub_u32 s21, s18, 32
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s21, 32
        s_cbranch_scc1 .Lwhole_next0
        v_lshlrev_b32 v6, 3, v2
        v_add_nc_u32 v6, 0, v6
        v_cmp_gt_u32 vcc_lo, s21, v6
        s_wait_alu 0xfffd
        v_cndmask_b32 v96, s22, v96, vcc_lo
        v_lshlrev_b32 v6, 3, v2
        v_add_nc_u32 v6, 1, v6
        v_cmp_gt_u32 vcc_lo, s21, v6
        s_wait_alu 0xfffd
        v_cndmask_b32 v97, s22, v97, vcc_lo
        v_lshlrev_b32 v6, 3, v2
        v_add_nc_u32 v6, 2, v6
        v_cmp_gt_u32 vcc_lo, s21, v6
        s_wait_alu 0xfffd
        v_cndmask_b32 v98, s22, v98, vcc_lo
        v_lshlrev_b32 v6, 3, v2
        v_add_nc_u32 v6, 3, v6
        v_cmp_gt_u32 vcc_lo, s21, v6
        s_wait_alu 0xfffd
        v_cndmask_b32 v99, s22, v99, vcc_lo
        v_lshlrev_b32 v6, 3, v2
        v_add_nc_u32 v6, 4, v6
        v_cmp_gt_u32 vcc_lo, s21, v6
        s_wait_alu 0xfffd
        v_cndmask_b32 v100, s22, v100, vcc_lo
        v_lshlrev_b32 v6, 3, v2
        v_add_nc_u32 v6, 5, v6
        v_cmp_gt_u32 vcc_lo, s21, v6
        s_wait_alu 0xfffd
        v_cndmask_b32 v101, s22, v101, vcc_lo
        v_lshlrev_b32 v6, 3, v2
        v_add_nc_u32 v6, 6, v6
        v_cmp_gt_u32 vcc_lo, s21, v6
        s_wait_alu 0xfffd
        v_cndmask_b32 v102, s22, v102, vcc_lo
        v_lshlrev_b32 v6, 3, v2
        v_add_nc_u32 v6, 7, v6
        v_cmp_gt_u32 vcc_lo, s21, v6
        s_wait_alu 0xfffd
        v_cndmask_b32 v103, s22, v103, vcc_lo
        v_lshlrev_b32 v6, 3, v2
        v_add_nc_u32 v6, 16, v6
        v_cmp_gt_u32 vcc_lo, s21, v6
        s_wait_alu 0xfffd
        v_cndmask_b32 v104, s22, v104, vcc_lo
        v_lshlrev_b32 v6, 3, v2
        v_add_nc_u32 v6, 17, v6
        v_cmp_gt_u32 vcc_lo, s21, v6
        s_wait_alu 0xfffd
        v_cndmask_b32 v105, s22, v105, vcc_lo
        v_lshlrev_b32 v6, 3, v2
        v_add_nc_u32 v6, 18, v6
        v_cmp_gt_u32 vcc_lo, s21, v6
        s_wait_alu 0xfffd
        v_cndmask_b32 v106, s22, v106, vcc_lo
        v_lshlrev_b32 v6, 3, v2
        v_add_nc_u32 v6, 19, v6
        v_cmp_gt_u32 vcc_lo, s21, v6
        s_wait_alu 0xfffd
        v_cndmask_b32 v107, s22, v107, vcc_lo
        v_lshlrev_b32 v6, 3, v2
        v_add_nc_u32 v6, 20, v6
        v_cmp_gt_u32 vcc_lo, s21, v6
        s_wait_alu 0xfffd
        v_cndmask_b32 v108, s22, v108, vcc_lo
        v_lshlrev_b32 v6, 3, v2
        v_add_nc_u32 v6, 21, v6
        v_cmp_gt_u32 vcc_lo, s21, v6
        s_wait_alu 0xfffd
        v_cndmask_b32 v109, s22, v109, vcc_lo
        v_lshlrev_b32 v6, 3, v2
        v_add_nc_u32 v6, 22, v6
        v_cmp_gt_u32 vcc_lo, s21, v6
        s_wait_alu 0xfffd
        v_cndmask_b32 v110, s22, v110, vcc_lo
        v_lshlrev_b32 v6, 3, v2
        v_add_nc_u32 v6, 23, v6
        v_cmp_gt_u32 vcc_lo, s21, v6
        s_wait_alu 0xfffd
        v_cndmask_b32 v111, s22, v111, vcc_lo
.Lwhole_next0:
        v_mad_co_u64_u32 v[6:7], null, v96, 0x100, v[4:5]
        global_load_dwordx2 v[160:161], v[6:7], off
        v_mad_co_u64_u32 v[6:7], null, v97, 0x100, v[4:5]
        global_load_dwordx2 v[162:163], v[6:7], off
        v_mad_co_u64_u32 v[6:7], null, v98, 0x100, v[4:5]
        global_load_dwordx2 v[164:165], v[6:7], off
        v_mad_co_u64_u32 v[6:7], null, v99, 0x100, v[4:5]
        global_load_dwordx2 v[166:167], v[6:7], off
        v_mad_co_u64_u32 v[6:7], null, v100, 0x100, v[4:5]
        global_load_dwordx2 v[168:169], v[6:7], off
        v_mad_co_u64_u32 v[6:7], null, v101, 0x100, v[4:5]
        global_load_dwordx2 v[170:171], v[6:7], off
        v_mad_co_u64_u32 v[6:7], null, v102, 0x100, v[4:5]
        global_load_dwordx2 v[172:173], v[6:7], off
        v_mad_co_u64_u32 v[6:7], null, v103, 0x100, v[4:5]
        global_load_dwordx2 v[174:175], v[6:7], off
        global_load_dwordx4 v[120:123], v0, s[10:11] offset:0
        v_mad_co_u64_u32 v[6:7], null, v104, 0x100, v[4:5]
        global_load_dwordx2 v[176:177], v[6:7], off
        v_mad_co_u64_u32 v[6:7], null, v105, 0x100, v[4:5]
        global_load_dwordx2 v[178:179], v[6:7], off
        v_mad_co_u64_u32 v[6:7], null, v106, 0x100, v[4:5]
        global_load_dwordx2 v[180:181], v[6:7], off
        v_mad_co_u64_u32 v[6:7], null, v107, 0x100, v[4:5]
        global_load_dwordx2 v[182:183], v[6:7], off
        v_mad_co_u64_u32 v[6:7], null, v108, 0x100, v[4:5]
        global_load_dwordx2 v[184:185], v[6:7], off
        v_mad_co_u64_u32 v[6:7], null, v109, 0x100, v[4:5]
        global_load_dwordx2 v[186:187], v[6:7], off
        v_mad_co_u64_u32 v[6:7], null, v110, 0x100, v[4:5]
        global_load_dwordx2 v[188:189], v[6:7], off
        v_mad_co_u64_u32 v[6:7], null, v111, 0x100, v[4:5]
        global_load_dwordx2 v[190:191], v[6:7], off
        global_load_dwordx4 v[124:127], v0, s[10:11] offset:512
        s_add_u32 s10, s10, 1024
        s_addc_u32 s11, s11, 0
        s_cmp_le_u32 s21, 32
        s_cbranch_scc1 .Llisted_next0
        global_load_dwordx4 v[96:99], v3, s[6:7] offset:128
        global_load_dwordx4 v[100:103], v3, s[6:7] offset:144
        global_load_dwordx4 v[104:107], v3, s[6:7] offset:192
        global_load_dwordx4 v[108:111], v3, s[6:7] offset:208
.Llisted_next0:
        s_add_u32 s6, s6, 128
        s_addc_u32 s7, s7, 0
.Lasked0:
        v_cvt_pk_f32_fp8 v[8:9], v128 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v130 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[12:13], v132 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v134 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[16:17], v136 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[18:19], v138 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[20:21], v140 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[22:23], v142 op_sel:[0,0]
        v_perm_b32 v24, v10, v8, s60
        v_perm_b32 v25, v14, v12, s60
        v_perm_b32 v26, v18, v16, s60
        v_perm_b32 v27, v22, v20, s60
        v_wmma_f32_16x16x16_bf16 v[32:39], v[112:115], v[24:27], v[32:39]
        v_perm_b32 v28, v11, v9, s60
        v_perm_b32 v29, v15, v13, s60
        v_perm_b32 v30, v19, v17, s60
        v_perm_b32 v31, v23, v21, s60
        v_wmma_f32_16x16x16_bf16 v[40:47], v[112:115], v[28:31], v[40:47]
        v_cvt_pk_f32_fp8 v[8:9], v128 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[10:11], v130 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v132 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[14:15], v134 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[16:17], v136 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[18:19], v138 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[20:21], v140 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[22:23], v142 op_sel:[1,0]
        v_perm_b32 v24, v10, v8, s60
        v_perm_b32 v25, v14, v12, s60
        v_perm_b32 v26, v18, v16, s60
        v_perm_b32 v27, v22, v20, s60
        v_wmma_f32_16x16x16_bf16 v[48:55], v[112:115], v[24:27], v[48:55]
        v_perm_b32 v28, v11, v9, s60
        v_perm_b32 v29, v15, v13, s60
        v_perm_b32 v30, v19, v17, s60
        v_perm_b32 v31, v23, v21, s60
        v_wmma_f32_16x16x16_bf16 v[56:63], v[112:115], v[28:31], v[56:63]
        v_cvt_pk_f32_fp8 v[8:9], v129 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v131 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[12:13], v133 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v135 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[16:17], v137 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[18:19], v139 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[20:21], v141 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[22:23], v143 op_sel:[0,0]
        v_perm_b32 v24, v10, v8, s60
        v_perm_b32 v25, v14, v12, s60
        v_perm_b32 v26, v18, v16, s60
        v_perm_b32 v27, v22, v20, s60
        v_wmma_f32_16x16x16_bf16 v[64:71], v[112:115], v[24:27], v[64:71]
        v_perm_b32 v28, v11, v9, s60
        v_perm_b32 v29, v15, v13, s60
        v_perm_b32 v30, v19, v17, s60
        v_perm_b32 v31, v23, v21, s60
        v_wmma_f32_16x16x16_bf16 v[72:79], v[112:115], v[28:31], v[72:79]
        v_cvt_pk_f32_fp8 v[8:9], v129 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[10:11], v131 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v133 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[14:15], v135 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[16:17], v137 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[18:19], v139 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[20:21], v141 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[22:23], v143 op_sel:[1,0]
        v_perm_b32 v24, v10, v8, s60
        v_perm_b32 v25, v14, v12, s60
        v_perm_b32 v26, v18, v16, s60
        v_perm_b32 v27, v22, v20, s60
        v_wmma_f32_16x16x16_bf16 v[80:87], v[112:115], v[24:27], v[80:87]
        v_perm_b32 v28, v11, v9, s60
        v_perm_b32 v29, v15, v13, s60
        v_perm_b32 v30, v19, v17, s60
        v_perm_b32 v31, v23, v21, s60
        v_wmma_f32_16x16x16_bf16 v[88:95], v[112:115], v[28:31], v[88:95]
        v_cvt_pk_f32_fp8 v[8:9], v144 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v146 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[12:13], v148 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v150 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[16:17], v152 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[18:19], v154 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[20:21], v156 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[22:23], v158 op_sel:[0,0]
        v_perm_b32 v24, v10, v8, s60
        v_perm_b32 v25, v14, v12, s60
        v_perm_b32 v26, v18, v16, s60
        v_perm_b32 v27, v22, v20, s60
        v_wmma_f32_16x16x16_bf16 v[32:39], v[116:119], v[24:27], v[32:39]
        v_perm_b32 v28, v11, v9, s60
        v_perm_b32 v29, v15, v13, s60
        v_perm_b32 v30, v19, v17, s60
        v_perm_b32 v31, v23, v21, s60
        v_wmma_f32_16x16x16_bf16 v[40:47], v[116:119], v[28:31], v[40:47]
        v_cvt_pk_f32_fp8 v[8:9], v144 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[10:11], v146 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v148 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[14:15], v150 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[16:17], v152 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[18:19], v154 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[20:21], v156 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[22:23], v158 op_sel:[1,0]
        v_perm_b32 v24, v10, v8, s60
        v_perm_b32 v25, v14, v12, s60
        v_perm_b32 v26, v18, v16, s60
        v_perm_b32 v27, v22, v20, s60
        v_wmma_f32_16x16x16_bf16 v[48:55], v[116:119], v[24:27], v[48:55]
        v_perm_b32 v28, v11, v9, s60
        v_perm_b32 v29, v15, v13, s60
        v_perm_b32 v30, v19, v17, s60
        v_perm_b32 v31, v23, v21, s60
        v_wmma_f32_16x16x16_bf16 v[56:63], v[116:119], v[28:31], v[56:63]
        v_cvt_pk_f32_fp8 v[8:9], v145 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v147 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[12:13], v149 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v151 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[16:17], v153 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[18:19], v155 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[20:21], v157 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[22:23], v159 op_sel:[0,0]
        v_perm_b32 v24, v10, v8, s60
        v_perm_b32 v25, v14, v12, s60
        v_perm_b32 v26, v18, v16, s60
        v_perm_b32 v27, v22, v20, s60
        v_wmma_f32_16x16x16_bf16 v[64:71], v[116:119], v[24:27], v[64:71]
        v_perm_b32 v28, v11, v9, s60
        v_perm_b32 v29, v15, v13, s60
        v_perm_b32 v30, v19, v17, s60
        v_perm_b32 v31, v23, v21, s60
        v_wmma_f32_16x16x16_bf16 v[72:79], v[116:119], v[28:31], v[72:79]
        v_cvt_pk_f32_fp8 v[8:9], v145 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[10:11], v147 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v149 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[14:15], v151 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[16:17], v153 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[18:19], v155 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[20:21], v157 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[22:23], v159 op_sel:[1,0]
        v_perm_b32 v24, v10, v8, s60
        v_perm_b32 v25, v14, v12, s60
        v_perm_b32 v26, v18, v16, s60
        v_perm_b32 v27, v22, v20, s60
        v_wmma_f32_16x16x16_bf16 v[80:87], v[116:119], v[24:27], v[80:87]
        v_perm_b32 v28, v11, v9, s60
        v_perm_b32 v29, v15, v13, s60
        v_perm_b32 v30, v19, v17, s60
        v_perm_b32 v31, v23, v21, s60
        v_wmma_f32_16x16x16_bf16 v[88:95], v[116:119], v[28:31], v[88:95]
        s_cmp_le_u32 s18, 32
        s_cbranch_scc1 .Lstore
        s_sub_u32 s18, s18, 32
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_wait_alu 0xfffe
        s_cmp_le_u32 s18, 32
        s_cbranch_scc1 .Lasked1
        s_sub_u32 s21, s18, 32
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s21, 32
        s_cbranch_scc1 .Lwhole_next1
        v_lshlrev_b32 v6, 3, v2
        v_add_nc_u32 v6, 0, v6
        v_cmp_gt_u32 vcc_lo, s21, v6
        s_wait_alu 0xfffd
        v_cndmask_b32 v96, s22, v96, vcc_lo
        v_lshlrev_b32 v6, 3, v2
        v_add_nc_u32 v6, 1, v6
        v_cmp_gt_u32 vcc_lo, s21, v6
        s_wait_alu 0xfffd
        v_cndmask_b32 v97, s22, v97, vcc_lo
        v_lshlrev_b32 v6, 3, v2
        v_add_nc_u32 v6, 2, v6
        v_cmp_gt_u32 vcc_lo, s21, v6
        s_wait_alu 0xfffd
        v_cndmask_b32 v98, s22, v98, vcc_lo
        v_lshlrev_b32 v6, 3, v2
        v_add_nc_u32 v6, 3, v6
        v_cmp_gt_u32 vcc_lo, s21, v6
        s_wait_alu 0xfffd
        v_cndmask_b32 v99, s22, v99, vcc_lo
        v_lshlrev_b32 v6, 3, v2
        v_add_nc_u32 v6, 4, v6
        v_cmp_gt_u32 vcc_lo, s21, v6
        s_wait_alu 0xfffd
        v_cndmask_b32 v100, s22, v100, vcc_lo
        v_lshlrev_b32 v6, 3, v2
        v_add_nc_u32 v6, 5, v6
        v_cmp_gt_u32 vcc_lo, s21, v6
        s_wait_alu 0xfffd
        v_cndmask_b32 v101, s22, v101, vcc_lo
        v_lshlrev_b32 v6, 3, v2
        v_add_nc_u32 v6, 6, v6
        v_cmp_gt_u32 vcc_lo, s21, v6
        s_wait_alu 0xfffd
        v_cndmask_b32 v102, s22, v102, vcc_lo
        v_lshlrev_b32 v6, 3, v2
        v_add_nc_u32 v6, 7, v6
        v_cmp_gt_u32 vcc_lo, s21, v6
        s_wait_alu 0xfffd
        v_cndmask_b32 v103, s22, v103, vcc_lo
        v_lshlrev_b32 v6, 3, v2
        v_add_nc_u32 v6, 16, v6
        v_cmp_gt_u32 vcc_lo, s21, v6
        s_wait_alu 0xfffd
        v_cndmask_b32 v104, s22, v104, vcc_lo
        v_lshlrev_b32 v6, 3, v2
        v_add_nc_u32 v6, 17, v6
        v_cmp_gt_u32 vcc_lo, s21, v6
        s_wait_alu 0xfffd
        v_cndmask_b32 v105, s22, v105, vcc_lo
        v_lshlrev_b32 v6, 3, v2
        v_add_nc_u32 v6, 18, v6
        v_cmp_gt_u32 vcc_lo, s21, v6
        s_wait_alu 0xfffd
        v_cndmask_b32 v106, s22, v106, vcc_lo
        v_lshlrev_b32 v6, 3, v2
        v_add_nc_u32 v6, 19, v6
        v_cmp_gt_u32 vcc_lo, s21, v6
        s_wait_alu 0xfffd
        v_cndmask_b32 v107, s22, v107, vcc_lo
        v_lshlrev_b32 v6, 3, v2
        v_add_nc_u32 v6, 20, v6
        v_cmp_gt_u32 vcc_lo, s21, v6
        s_wait_alu 0xfffd
        v_cndmask_b32 v108, s22, v108, vcc_lo
        v_lshlrev_b32 v6, 3, v2
        v_add_nc_u32 v6, 21, v6
        v_cmp_gt_u32 vcc_lo, s21, v6
        s_wait_alu 0xfffd
        v_cndmask_b32 v109, s22, v109, vcc_lo
        v_lshlrev_b32 v6, 3, v2
        v_add_nc_u32 v6, 22, v6
        v_cmp_gt_u32 vcc_lo, s21, v6
        s_wait_alu 0xfffd
        v_cndmask_b32 v110, s22, v110, vcc_lo
        v_lshlrev_b32 v6, 3, v2
        v_add_nc_u32 v6, 23, v6
        v_cmp_gt_u32 vcc_lo, s21, v6
        s_wait_alu 0xfffd
        v_cndmask_b32 v111, s22, v111, vcc_lo
.Lwhole_next1:
        v_mad_co_u64_u32 v[6:7], null, v96, 0x100, v[4:5]
        global_load_dwordx2 v[128:129], v[6:7], off
        v_mad_co_u64_u32 v[6:7], null, v97, 0x100, v[4:5]
        global_load_dwordx2 v[130:131], v[6:7], off
        v_mad_co_u64_u32 v[6:7], null, v98, 0x100, v[4:5]
        global_load_dwordx2 v[132:133], v[6:7], off
        v_mad_co_u64_u32 v[6:7], null, v99, 0x100, v[4:5]
        global_load_dwordx2 v[134:135], v[6:7], off
        v_mad_co_u64_u32 v[6:7], null, v100, 0x100, v[4:5]
        global_load_dwordx2 v[136:137], v[6:7], off
        v_mad_co_u64_u32 v[6:7], null, v101, 0x100, v[4:5]
        global_load_dwordx2 v[138:139], v[6:7], off
        v_mad_co_u64_u32 v[6:7], null, v102, 0x100, v[4:5]
        global_load_dwordx2 v[140:141], v[6:7], off
        v_mad_co_u64_u32 v[6:7], null, v103, 0x100, v[4:5]
        global_load_dwordx2 v[142:143], v[6:7], off
        global_load_dwordx4 v[112:115], v0, s[10:11] offset:0
        v_mad_co_u64_u32 v[6:7], null, v104, 0x100, v[4:5]
        global_load_dwordx2 v[144:145], v[6:7], off
        v_mad_co_u64_u32 v[6:7], null, v105, 0x100, v[4:5]
        global_load_dwordx2 v[146:147], v[6:7], off
        v_mad_co_u64_u32 v[6:7], null, v106, 0x100, v[4:5]
        global_load_dwordx2 v[148:149], v[6:7], off
        v_mad_co_u64_u32 v[6:7], null, v107, 0x100, v[4:5]
        global_load_dwordx2 v[150:151], v[6:7], off
        v_mad_co_u64_u32 v[6:7], null, v108, 0x100, v[4:5]
        global_load_dwordx2 v[152:153], v[6:7], off
        v_mad_co_u64_u32 v[6:7], null, v109, 0x100, v[4:5]
        global_load_dwordx2 v[154:155], v[6:7], off
        v_mad_co_u64_u32 v[6:7], null, v110, 0x100, v[4:5]
        global_load_dwordx2 v[156:157], v[6:7], off
        v_mad_co_u64_u32 v[6:7], null, v111, 0x100, v[4:5]
        global_load_dwordx2 v[158:159], v[6:7], off
        global_load_dwordx4 v[116:119], v0, s[10:11] offset:512
        s_add_u32 s10, s10, 1024
        s_addc_u32 s11, s11, 0
        s_cmp_le_u32 s21, 32
        s_cbranch_scc1 .Llisted_next1
        global_load_dwordx4 v[96:99], v3, s[6:7] offset:128
        global_load_dwordx4 v[100:103], v3, s[6:7] offset:144
        global_load_dwordx4 v[104:107], v3, s[6:7] offset:192
        global_load_dwordx4 v[108:111], v3, s[6:7] offset:208
.Llisted_next1:
        s_add_u32 s6, s6, 128
        s_addc_u32 s7, s7, 0
.Lasked1:
        v_cvt_pk_f32_fp8 v[8:9], v160 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v162 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[12:13], v164 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v166 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[16:17], v168 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[18:19], v170 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[20:21], v172 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[22:23], v174 op_sel:[0,0]
        v_perm_b32 v24, v10, v8, s60
        v_perm_b32 v25, v14, v12, s60
        v_perm_b32 v26, v18, v16, s60
        v_perm_b32 v27, v22, v20, s60
        v_wmma_f32_16x16x16_bf16 v[32:39], v[120:123], v[24:27], v[32:39]
        v_perm_b32 v28, v11, v9, s60
        v_perm_b32 v29, v15, v13, s60
        v_perm_b32 v30, v19, v17, s60
        v_perm_b32 v31, v23, v21, s60
        v_wmma_f32_16x16x16_bf16 v[40:47], v[120:123], v[28:31], v[40:47]
        v_cvt_pk_f32_fp8 v[8:9], v160 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[10:11], v162 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v164 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[14:15], v166 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[16:17], v168 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[18:19], v170 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[20:21], v172 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[22:23], v174 op_sel:[1,0]
        v_perm_b32 v24, v10, v8, s60
        v_perm_b32 v25, v14, v12, s60
        v_perm_b32 v26, v18, v16, s60
        v_perm_b32 v27, v22, v20, s60
        v_wmma_f32_16x16x16_bf16 v[48:55], v[120:123], v[24:27], v[48:55]
        v_perm_b32 v28, v11, v9, s60
        v_perm_b32 v29, v15, v13, s60
        v_perm_b32 v30, v19, v17, s60
        v_perm_b32 v31, v23, v21, s60
        v_wmma_f32_16x16x16_bf16 v[56:63], v[120:123], v[28:31], v[56:63]
        v_cvt_pk_f32_fp8 v[8:9], v161 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v163 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[12:13], v165 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v167 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[16:17], v169 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[18:19], v171 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[20:21], v173 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[22:23], v175 op_sel:[0,0]
        v_perm_b32 v24, v10, v8, s60
        v_perm_b32 v25, v14, v12, s60
        v_perm_b32 v26, v18, v16, s60
        v_perm_b32 v27, v22, v20, s60
        v_wmma_f32_16x16x16_bf16 v[64:71], v[120:123], v[24:27], v[64:71]
        v_perm_b32 v28, v11, v9, s60
        v_perm_b32 v29, v15, v13, s60
        v_perm_b32 v30, v19, v17, s60
        v_perm_b32 v31, v23, v21, s60
        v_wmma_f32_16x16x16_bf16 v[72:79], v[120:123], v[28:31], v[72:79]
        v_cvt_pk_f32_fp8 v[8:9], v161 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[10:11], v163 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v165 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[14:15], v167 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[16:17], v169 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[18:19], v171 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[20:21], v173 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[22:23], v175 op_sel:[1,0]
        v_perm_b32 v24, v10, v8, s60
        v_perm_b32 v25, v14, v12, s60
        v_perm_b32 v26, v18, v16, s60
        v_perm_b32 v27, v22, v20, s60
        v_wmma_f32_16x16x16_bf16 v[80:87], v[120:123], v[24:27], v[80:87]
        v_perm_b32 v28, v11, v9, s60
        v_perm_b32 v29, v15, v13, s60
        v_perm_b32 v30, v19, v17, s60
        v_perm_b32 v31, v23, v21, s60
        v_wmma_f32_16x16x16_bf16 v[88:95], v[120:123], v[28:31], v[88:95]
        v_cvt_pk_f32_fp8 v[8:9], v176 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v178 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[12:13], v180 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v182 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[16:17], v184 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[18:19], v186 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[20:21], v188 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[22:23], v190 op_sel:[0,0]
        v_perm_b32 v24, v10, v8, s60
        v_perm_b32 v25, v14, v12, s60
        v_perm_b32 v26, v18, v16, s60
        v_perm_b32 v27, v22, v20, s60
        v_wmma_f32_16x16x16_bf16 v[32:39], v[124:127], v[24:27], v[32:39]
        v_perm_b32 v28, v11, v9, s60
        v_perm_b32 v29, v15, v13, s60
        v_perm_b32 v30, v19, v17, s60
        v_perm_b32 v31, v23, v21, s60
        v_wmma_f32_16x16x16_bf16 v[40:47], v[124:127], v[28:31], v[40:47]
        v_cvt_pk_f32_fp8 v[8:9], v176 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[10:11], v178 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v180 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[14:15], v182 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[16:17], v184 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[18:19], v186 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[20:21], v188 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[22:23], v190 op_sel:[1,0]
        v_perm_b32 v24, v10, v8, s60
        v_perm_b32 v25, v14, v12, s60
        v_perm_b32 v26, v18, v16, s60
        v_perm_b32 v27, v22, v20, s60
        v_wmma_f32_16x16x16_bf16 v[48:55], v[124:127], v[24:27], v[48:55]
        v_perm_b32 v28, v11, v9, s60
        v_perm_b32 v29, v15, v13, s60
        v_perm_b32 v30, v19, v17, s60
        v_perm_b32 v31, v23, v21, s60
        v_wmma_f32_16x16x16_bf16 v[56:63], v[124:127], v[28:31], v[56:63]
        v_cvt_pk_f32_fp8 v[8:9], v177 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v179 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[12:13], v181 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[14:15], v183 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[16:17], v185 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[18:19], v187 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[20:21], v189 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[22:23], v191 op_sel:[0,0]
        v_perm_b32 v24, v10, v8, s60
        v_perm_b32 v25, v14, v12, s60
        v_perm_b32 v26, v18, v16, s60
        v_perm_b32 v27, v22, v20, s60
        v_wmma_f32_16x16x16_bf16 v[64:71], v[124:127], v[24:27], v[64:71]
        v_perm_b32 v28, v11, v9, s60
        v_perm_b32 v29, v15, v13, s60
        v_perm_b32 v30, v19, v17, s60
        v_perm_b32 v31, v23, v21, s60
        v_wmma_f32_16x16x16_bf16 v[72:79], v[124:127], v[28:31], v[72:79]
        v_cvt_pk_f32_fp8 v[8:9], v177 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[10:11], v179 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[12:13], v181 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[14:15], v183 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[16:17], v185 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[18:19], v187 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[20:21], v189 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[22:23], v191 op_sel:[1,0]
        v_perm_b32 v24, v10, v8, s60
        v_perm_b32 v25, v14, v12, s60
        v_perm_b32 v26, v18, v16, s60
        v_perm_b32 v27, v22, v20, s60
        v_wmma_f32_16x16x16_bf16 v[80:87], v[124:127], v[24:27], v[80:87]
        v_perm_b32 v28, v11, v9, s60
        v_perm_b32 v29, v15, v13, s60
        v_perm_b32 v30, v19, v17, s60
        v_perm_b32 v31, v23, v21, s60
        v_wmma_f32_16x16x16_bf16 v[88:95], v[124:127], v[28:31], v[88:95]
        s_cmp_le_u32 s18, 32
        s_cbranch_scc1 .Lstore
        s_sub_u32 s18, s18, 32
        s_branch .Lturns
.Lstore:
        // a lane has eight neighbouring columns of eight heads
        v_lshlrev_b32 v3, 13, v2
        v_lshl_add_u32 v3, v1, 5, v3
        v_mov_b32 v8, v32
        v_mov_b32 v9, v40
        v_mov_b32 v10, v48
        v_mov_b32 v11, v56
        v_mov_b32 v12, v64
        v_mov_b32 v13, v72
        v_mov_b32 v14, v80
        v_mov_b32 v15, v88
        global_store_dwordx4 v3, v[8:11], s[12:13] offset:0
        global_store_dwordx4 v3, v[12:15], s[12:13] offset:16
        v_mov_b32 v8, v33
        v_mov_b32 v9, v41
        v_mov_b32 v10, v49
        v_mov_b32 v11, v57
        v_mov_b32 v12, v65
        v_mov_b32 v13, v73
        v_mov_b32 v14, v81
        v_mov_b32 v15, v89
        global_store_dwordx4 v3, v[8:11], s[12:13] offset:1024
        global_store_dwordx4 v3, v[12:15], s[12:13] offset:1040
        v_mov_b32 v8, v34
        v_mov_b32 v9, v42
        v_mov_b32 v10, v50
        v_mov_b32 v11, v58
        v_mov_b32 v12, v66
        v_mov_b32 v13, v74
        v_mov_b32 v14, v82
        v_mov_b32 v15, v90
        global_store_dwordx4 v3, v[8:11], s[12:13] offset:2048
        global_store_dwordx4 v3, v[12:15], s[12:13] offset:2064
        v_mov_b32 v8, v35
        v_mov_b32 v9, v43
        v_mov_b32 v10, v51
        v_mov_b32 v11, v59
        v_mov_b32 v12, v67
        v_mov_b32 v13, v75
        v_mov_b32 v14, v83
        v_mov_b32 v15, v91
        global_store_dwordx4 v3, v[8:11], s[12:13] offset:3072
        global_store_dwordx4 v3, v[12:15], s[12:13] offset:3088
        v_mov_b32 v8, v36
        v_mov_b32 v9, v44
        v_mov_b32 v10, v52
        v_mov_b32 v11, v60
        v_mov_b32 v12, v68
        v_mov_b32 v13, v76
        v_mov_b32 v14, v84
        v_mov_b32 v15, v92
        global_store_dwordx4 v3, v[8:11], s[12:13] offset:4096
        global_store_dwordx4 v3, v[12:15], s[12:13] offset:4112
        v_mov_b32 v8, v37
        v_mov_b32 v9, v45
        v_mov_b32 v10, v53
        v_mov_b32 v11, v61
        v_mov_b32 v12, v69
        v_mov_b32 v13, v77
        v_mov_b32 v14, v85
        v_mov_b32 v15, v93
        global_store_dwordx4 v3, v[8:11], s[12:13] offset:5120
        global_store_dwordx4 v3, v[12:15], s[12:13] offset:5136
        v_mov_b32 v8, v38
        v_mov_b32 v9, v46
        v_mov_b32 v10, v54
        v_mov_b32 v11, v62
        v_mov_b32 v12, v70
        v_mov_b32 v13, v78
        v_mov_b32 v14, v86
        v_mov_b32 v15, v94
        global_store_dwordx4 v3, v[8:11], s[12:13] offset:6144
        global_store_dwordx4 v3, v[12:15], s[12:13] offset:6160
        v_mov_b32 v8, v39
        v_mov_b32 v9, v47
        v_mov_b32 v10, v55
        v_mov_b32 v11, v63
        v_mov_b32 v12, v71
        v_mov_b32 v13, v79
        v_mov_b32 v14, v87
        v_mov_b32 v15, v95
        global_store_dwordx4 v3, v[8:11], s[12:13] offset:7168
        global_store_dwordx4 v3, v[12:15], s[12:13] offset:7184
        s_endpgm
