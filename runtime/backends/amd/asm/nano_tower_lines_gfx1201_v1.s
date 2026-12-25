// =============================================================================
// File: nano_tower_lines_gfx1201_v1.s
// Description: NemoChonk Nano's vision tower: the merged rows in FP16, a place for the break left behind each line of them.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj nano_tower_lines_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx4 s[4:7], s[0:1], 0x0
        s_load_dword s8, s[0:1], 0x10
        s_wait_kmcnt 0x0
        s_mov_b32 s28, ttmp9
        v_mov_b32 v4, s28
        v_cvt_f32_u32 v2, s8
        v_rcp_iflag_f32 v2, v2
        s_nop 1
        v_mul_f32 v2, 0x3f7ffffc, v2
        v_cvt_f32_u32 v3, v4
        v_mul_f32 v2, v3, v2
        v_trunc_f32 v2, v2
        v_cvt_u32_f32 v2, v2
        v_mul_lo_u32 v3, s8, v2
        v_sub_u32 v3, v4, v3
        v_cmp_ge_u32 vcc_lo, v3, s8
        v_mov_b32 v4, s8
        v_cndmask_b32 v4, 0, v4, vcc_lo
        v_sub_u32 v3, v3, v4
        v_mov_b32 v4, 1
        v_cndmask_b32 v4, 0, v4, vcc_lo
        v_add_u32 v2, v2, v4
        v_readfirstlane_b32 s16, v2
        v_readfirstlane_b32 s17, v3
        // s16 the line, a row of the answer more for each one before it
        s_mul_hi_u32 s19, ttmp9, 12288
        s_mul_i32 s18, ttmp9, 12288
        s_add_u32 s4, s4, s18
        s_addc_u32 s5, s5, s19
        s_add_u32 s16, s16, ttmp9
        s_mul_hi_u32 s19, s16, 6144
        s_mul_i32 s18, s16, 6144
        s_add_u32 s6, s6, s18
        s_addc_u32 s7, s7, s19
        v_mul_u32_u24 v1, 384, v0
        v_mul_u32_u24 v2, 192, v0
        global_load_dwordx4 v[64:67], v1, s[4:5] offset:0
        global_load_dwordx4 v[68:71], v1, s[4:5] offset:16
        global_load_dwordx4 v[72:75], v1, s[4:5] offset:32
        global_load_dwordx4 v[76:79], v1, s[4:5] offset:48
        global_load_dwordx4 v[80:83], v1, s[4:5] offset:64
        global_load_dwordx4 v[84:87], v1, s[4:5] offset:80
        global_load_dwordx4 v[88:91], v1, s[4:5] offset:96
        global_load_dwordx4 v[92:95], v1, s[4:5] offset:112
        global_load_dwordx4 v[96:99], v1, s[4:5] offset:128
        global_load_dwordx4 v[100:103], v1, s[4:5] offset:144
        global_load_dwordx4 v[104:107], v1, s[4:5] offset:160
        global_load_dwordx4 v[108:111], v1, s[4:5] offset:176
        global_load_dwordx4 v[112:115], v1, s[4:5] offset:192
        global_load_dwordx4 v[116:119], v1, s[4:5] offset:208
        global_load_dwordx4 v[120:123], v1, s[4:5] offset:224
        global_load_dwordx4 v[124:127], v1, s[4:5] offset:240
        global_load_dwordx4 v[128:131], v1, s[4:5] offset:256
        global_load_dwordx4 v[132:135], v1, s[4:5] offset:272
        global_load_dwordx4 v[136:139], v1, s[4:5] offset:288
        global_load_dwordx4 v[140:143], v1, s[4:5] offset:304
        global_load_dwordx4 v[144:147], v1, s[4:5] offset:320
        global_load_dwordx4 v[148:151], v1, s[4:5] offset:336
        global_load_dwordx4 v[152:155], v1, s[4:5] offset:352
        global_load_dwordx4 v[156:159], v1, s[4:5] offset:368
        s_wait_loadcnt 0x0
        v_fma_mixlo_f16 v64, v64, 1.0, 0
        v_fma_mixhi_f16 v64, v65, 1.0, 0
        v_fma_mixlo_f16 v65, v66, 1.0, 0
        v_fma_mixhi_f16 v65, v67, 1.0, 0
        v_fma_mixlo_f16 v66, v68, 1.0, 0
        v_fma_mixhi_f16 v66, v69, 1.0, 0
        v_fma_mixlo_f16 v67, v70, 1.0, 0
        v_fma_mixhi_f16 v67, v71, 1.0, 0
        v_fma_mixlo_f16 v68, v72, 1.0, 0
        v_fma_mixhi_f16 v68, v73, 1.0, 0
        v_fma_mixlo_f16 v69, v74, 1.0, 0
        v_fma_mixhi_f16 v69, v75, 1.0, 0
        v_fma_mixlo_f16 v70, v76, 1.0, 0
        v_fma_mixhi_f16 v70, v77, 1.0, 0
        v_fma_mixlo_f16 v71, v78, 1.0, 0
        v_fma_mixhi_f16 v71, v79, 1.0, 0
        v_fma_mixlo_f16 v72, v80, 1.0, 0
        v_fma_mixhi_f16 v72, v81, 1.0, 0
        v_fma_mixlo_f16 v73, v82, 1.0, 0
        v_fma_mixhi_f16 v73, v83, 1.0, 0
        v_fma_mixlo_f16 v74, v84, 1.0, 0
        v_fma_mixhi_f16 v74, v85, 1.0, 0
        v_fma_mixlo_f16 v75, v86, 1.0, 0
        v_fma_mixhi_f16 v75, v87, 1.0, 0
        v_fma_mixlo_f16 v76, v88, 1.0, 0
        v_fma_mixhi_f16 v76, v89, 1.0, 0
        v_fma_mixlo_f16 v77, v90, 1.0, 0
        v_fma_mixhi_f16 v77, v91, 1.0, 0
        v_fma_mixlo_f16 v78, v92, 1.0, 0
        v_fma_mixhi_f16 v78, v93, 1.0, 0
        v_fma_mixlo_f16 v79, v94, 1.0, 0
        v_fma_mixhi_f16 v79, v95, 1.0, 0
        v_fma_mixlo_f16 v80, v96, 1.0, 0
        v_fma_mixhi_f16 v80, v97, 1.0, 0
        v_fma_mixlo_f16 v81, v98, 1.0, 0
        v_fma_mixhi_f16 v81, v99, 1.0, 0
        v_fma_mixlo_f16 v82, v100, 1.0, 0
        v_fma_mixhi_f16 v82, v101, 1.0, 0
        v_fma_mixlo_f16 v83, v102, 1.0, 0
        v_fma_mixhi_f16 v83, v103, 1.0, 0
        v_fma_mixlo_f16 v84, v104, 1.0, 0
        v_fma_mixhi_f16 v84, v105, 1.0, 0
        v_fma_mixlo_f16 v85, v106, 1.0, 0
        v_fma_mixhi_f16 v85, v107, 1.0, 0
        v_fma_mixlo_f16 v86, v108, 1.0, 0
        v_fma_mixhi_f16 v86, v109, 1.0, 0
        v_fma_mixlo_f16 v87, v110, 1.0, 0
        v_fma_mixhi_f16 v87, v111, 1.0, 0
        v_fma_mixlo_f16 v88, v112, 1.0, 0
        v_fma_mixhi_f16 v88, v113, 1.0, 0
        v_fma_mixlo_f16 v89, v114, 1.0, 0
        v_fma_mixhi_f16 v89, v115, 1.0, 0
        v_fma_mixlo_f16 v90, v116, 1.0, 0
        v_fma_mixhi_f16 v90, v117, 1.0, 0
        v_fma_mixlo_f16 v91, v118, 1.0, 0
        v_fma_mixhi_f16 v91, v119, 1.0, 0
        v_fma_mixlo_f16 v92, v120, 1.0, 0
        v_fma_mixhi_f16 v92, v121, 1.0, 0
        v_fma_mixlo_f16 v93, v122, 1.0, 0
        v_fma_mixhi_f16 v93, v123, 1.0, 0
        v_fma_mixlo_f16 v94, v124, 1.0, 0
        v_fma_mixhi_f16 v94, v125, 1.0, 0
        v_fma_mixlo_f16 v95, v126, 1.0, 0
        v_fma_mixhi_f16 v95, v127, 1.0, 0
        v_fma_mixlo_f16 v96, v128, 1.0, 0
        v_fma_mixhi_f16 v96, v129, 1.0, 0
        v_fma_mixlo_f16 v97, v130, 1.0, 0
        v_fma_mixhi_f16 v97, v131, 1.0, 0
        v_fma_mixlo_f16 v98, v132, 1.0, 0
        v_fma_mixhi_f16 v98, v133, 1.0, 0
        v_fma_mixlo_f16 v99, v134, 1.0, 0
        v_fma_mixhi_f16 v99, v135, 1.0, 0
        v_fma_mixlo_f16 v100, v136, 1.0, 0
        v_fma_mixhi_f16 v100, v137, 1.0, 0
        v_fma_mixlo_f16 v101, v138, 1.0, 0
        v_fma_mixhi_f16 v101, v139, 1.0, 0
        v_fma_mixlo_f16 v102, v140, 1.0, 0
        v_fma_mixhi_f16 v102, v141, 1.0, 0
        v_fma_mixlo_f16 v103, v142, 1.0, 0
        v_fma_mixhi_f16 v103, v143, 1.0, 0
        v_fma_mixlo_f16 v104, v144, 1.0, 0
        v_fma_mixhi_f16 v104, v145, 1.0, 0
        v_fma_mixlo_f16 v105, v146, 1.0, 0
        v_fma_mixhi_f16 v105, v147, 1.0, 0
        v_fma_mixlo_f16 v106, v148, 1.0, 0
        v_fma_mixhi_f16 v106, v149, 1.0, 0
        v_fma_mixlo_f16 v107, v150, 1.0, 0
        v_fma_mixhi_f16 v107, v151, 1.0, 0
        v_fma_mixlo_f16 v108, v152, 1.0, 0
        v_fma_mixhi_f16 v108, v153, 1.0, 0
        v_fma_mixlo_f16 v109, v154, 1.0, 0
        v_fma_mixhi_f16 v109, v155, 1.0, 0
        v_fma_mixlo_f16 v110, v156, 1.0, 0
        v_fma_mixhi_f16 v110, v157, 1.0, 0
        v_fma_mixlo_f16 v111, v158, 1.0, 0
        v_fma_mixhi_f16 v111, v159, 1.0, 0
        global_store_dwordx4 v2, v[64:67], s[6:7] offset:0
        global_store_dwordx4 v2, v[68:71], s[6:7] offset:16
        global_store_dwordx4 v2, v[72:75], s[6:7] offset:32
        global_store_dwordx4 v2, v[76:79], s[6:7] offset:48
        global_store_dwordx4 v2, v[80:83], s[6:7] offset:64
        global_store_dwordx4 v2, v[84:87], s[6:7] offset:80
        global_store_dwordx4 v2, v[88:91], s[6:7] offset:96
        global_store_dwordx4 v2, v[92:95], s[6:7] offset:112
        global_store_dwordx4 v2, v[96:99], s[6:7] offset:128
        global_store_dwordx4 v2, v[100:103], s[6:7] offset:144
        global_store_dwordx4 v2, v[104:107], s[6:7] offset:160
        global_store_dwordx4 v2, v[108:111], s[6:7] offset:176
        s_endpgm
