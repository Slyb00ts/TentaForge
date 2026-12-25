// =============================================================================
// File: graph_conv_pointwise_gfx1201_v1.s
// Description: Project-owned gfx1201 tensor-graph Conv-11, 1x1 pointwise, NCHW f32, as a wave product: a wave is eight output channels by 64 pixels, two pixels and all eight channels a lane, the weights of four input channels an output channel in scalars, the input values read from the tensor three chunks ahead, no local memory; input channels ascending with one rounded product and one rounded sum a term (dual-issue pairs), then the bias and the F1 Relu select or the SiLU epilogue; single-precision denormals kept.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj graph_conv_pointwise_gfx1201_v1.s
// =============================================================================

        .text
        // the block (see graph_conv.rs)
        s_load_dwordx16 s[4:19], s[0:1], 0x0
        s_load_dwordx16 s[20:35], s[0:1], 0x40
        s_load_dwordx2 s[36:37], s[0:1], 0x80
        s_wait_kmcnt 0x0
        // the flags leave the block's words: the weights take s12 to s63 and s80 to s91
        s_mov_b32 s2, s37
        // the workgroup's tile s39, block s41 and batch s40: (n * blocks + block) * tiles + tile
        s_lshl_b32 s38, ttmp9, 1
        s_mul_hi_u32 s38, s38, s32
        s_lshr_b32 s38, s38, s33
        s_mul_i32 s39, s38, s31
        s_sub_u32 s39, ttmp9, s39
        s_lshl_b32 s40, s38, 1
        s_mul_hi_u32 s40, s40, s29
        s_lshr_b32 s40, s40, s30
        s_mul_i32 s41, s40, s28
        s_sub_u32 s41, s38, s41
        // M, P = Ho * Wo, K = C * kw, the input plane's bytes, the tile's first output channel
        s_mov_b32 s100, s17
        s_mul_i32 s101, s24, s25
        s_mul_i32 s102, s12, s19
        s_mul_i32 s104, s13, s14
        s_lshl_b32 s104, s104, 2
        s_lshl_b32 s95, s39, 3
        // x and dst move to this batch: n * C * H * W and n * M * P elements
        s_mul_i32 s96, s40, s12
        s_mul_i32 s96, s96, s104
        s_add_u32 s6, s6, s96
        s_addc_u32 s7, s7, 0
        s_mul_i32 s96, s40, s100
        s_mul_i32 s96, s96, s101
        s_lshl_b32 s96, s96, 2
        s_add_u32 s4, s4, s96
        s_addc_u32 s5, s5, 0
        // the lane's first pixel, block * 64 + 2 * lane; the lanes that have one, and a second
        s_mul_i32 s41, s41, 64
        v_lshlrev_b32 v1, 1, v0
        v_add_nc_u32 v1, s41, v1
        v_cmp_gt_u32 vcc_lo, s101, v1
        s_and_saveexec_b32 s93, vcc_lo
        s_cbranch_execz .Ldone
        v_add_nc_u32 v3, 1, v1
        v_cmp_gt_u32_e64 s94, s101, v3
        v_lshlrev_b32 v2, 2, v1
        // each channel's row of weights, w + min(m0 + i, M - 1) * K * 4: a channel past the last real one reads the last real one's
        s_sub_u32 s97, s100, 1
        s_add_u32 s96, s95, 0
        s_min_u32 s96, s96, s97
        s_mul_i32 s96, s96, s102
        s_lshl_b32 s96, s96, 2
        s_add_u32 s64, s8, s96
        s_addc_u32 s65, s9, 0
        s_add_u32 s96, s95, 1
        s_min_u32 s96, s96, s97
        s_mul_i32 s96, s96, s102
        s_lshl_b32 s96, s96, 2
        s_add_u32 s66, s8, s96
        s_addc_u32 s67, s9, 0
        s_add_u32 s96, s95, 2
        s_min_u32 s96, s96, s97
        s_mul_i32 s96, s96, s102
        s_lshl_b32 s96, s96, 2
        s_add_u32 s68, s8, s96
        s_addc_u32 s69, s9, 0
        s_add_u32 s96, s95, 3
        s_min_u32 s96, s96, s97
        s_mul_i32 s96, s96, s102
        s_lshl_b32 s96, s96, 2
        s_add_u32 s70, s8, s96
        s_addc_u32 s71, s9, 0
        s_add_u32 s96, s95, 4
        s_min_u32 s96, s96, s97
        s_mul_i32 s96, s96, s102
        s_lshl_b32 s96, s96, 2
        s_add_u32 s72, s8, s96
        s_addc_u32 s73, s9, 0
        s_add_u32 s96, s95, 5
        s_min_u32 s96, s96, s97
        s_mul_i32 s96, s96, s102
        s_lshl_b32 s96, s96, 2
        s_add_u32 s74, s8, s96
        s_addc_u32 s75, s9, 0
        s_add_u32 s96, s95, 6
        s_min_u32 s96, s96, s97
        s_mul_i32 s96, s96, s102
        s_lshl_b32 s96, s96, 2
        s_add_u32 s76, s8, s96
        s_addc_u32 s77, s9, 0
        s_add_u32 s96, s95, 7
        s_min_u32 s96, s96, s97
        s_mul_i32 s96, s96, s102
        s_lshl_b32 s96, s96, 2
        s_add_u32 s78, s8, s96
        s_addc_u32 s79, s9, 0
        // the whole chunks end before the last input channel: (K - 1) & -4
        s_sub_u32 s103, s102, 1
        s_and_b32 s103, s103, -4
        s_mov_b32 s105, 0
        s_mov_b32 s92, 0
        // every accumulator from +0; the products a first channel's pairs add are +0 too
        v_mov_b32 v67, 0
        v_mov_b32 v130, 0
        v_mov_b32 v71, 0
        v_mov_b32 v134, 0
        v_mov_b32 v75, 0
        v_mov_b32 v138, 0
        v_mov_b32 v79, 0
        v_mov_b32 v142, 0
        v_mov_b32 v83, 0
        v_mov_b32 v146, 0
        v_mov_b32 v87, 0
        v_mov_b32 v150, 0
        v_mov_b32 v91, 0
        v_mov_b32 v154, 0
        v_mov_b32 v95, 0
        v_mov_b32 v158, 0
        v_mov_b32 v99, 0
        v_mov_b32 v162, 0
        v_mov_b32 v103, 0
        v_mov_b32 v166, 0
        v_mov_b32 v107, 0
        v_mov_b32 v170, 0
        v_mov_b32 v111, 0
        v_mov_b32 v174, 0
        v_mov_b32 v115, 0
        v_mov_b32 v178, 0
        v_mov_b32 v119, 0
        v_mov_b32 v182, 0
        v_mov_b32 v123, 0
        v_mov_b32 v186, 0
        v_mov_b32 v127, 0
        v_mov_b32 v190, 0
        s_cmp_lt_u32 s105, s103
        s_cbranch_scc0 .Lwhole_done
        s_add_u32 s96, s105, 0
        s_cmp_lt_u32 s96, s103
        s_cbranch_scc0 .Lspent_first_0
        global_load_dwordx2 v[192:193], v2, s[6:7]
        s_add_u32 s6, s6, s104
        s_addc_u32 s7, s7, 0
        global_load_dwordx2 v[196:197], v2, s[6:7]
        s_add_u32 s6, s6, s104
        s_addc_u32 s7, s7, 0
        global_load_dwordx2 v[200:201], v2, s[6:7]
        s_add_u32 s6, s6, s104
        s_addc_u32 s7, s7, 0
        global_load_dwordx2 v[204:205], v2, s[6:7]
        s_add_u32 s6, s6, s104
        s_addc_u32 s7, s7, 0
        s_branch .Lissued_first_0
.Lspent_first_0:
        global_load_dword v192, v2, s[6:7]
        global_load_dword v196, v2, s[6:7]
        global_load_dword v200, v2, s[6:7]
        global_load_dword v204, v2, s[6:7]
.Lissued_first_0:
        s_add_u32 s96, s105, 4
        s_cmp_lt_u32 s96, s103
        s_cbranch_scc0 .Lspent_first_1
        global_load_dwordx2 v[208:209], v2, s[6:7]
        s_add_u32 s6, s6, s104
        s_addc_u32 s7, s7, 0
        global_load_dwordx2 v[212:213], v2, s[6:7]
        s_add_u32 s6, s6, s104
        s_addc_u32 s7, s7, 0
        global_load_dwordx2 v[216:217], v2, s[6:7]
        s_add_u32 s6, s6, s104
        s_addc_u32 s7, s7, 0
        global_load_dwordx2 v[220:221], v2, s[6:7]
        s_add_u32 s6, s6, s104
        s_addc_u32 s7, s7, 0
        s_branch .Lissued_first_1
.Lspent_first_1:
        global_load_dword v208, v2, s[6:7]
        global_load_dword v212, v2, s[6:7]
        global_load_dword v216, v2, s[6:7]
        global_load_dword v220, v2, s[6:7]
.Lissued_first_1:
        s_add_u32 s96, s105, 8
        s_cmp_lt_u32 s96, s103
        s_cbranch_scc0 .Lspent_first_2
        global_load_dwordx2 v[224:225], v2, s[6:7]
        s_add_u32 s6, s6, s104
        s_addc_u32 s7, s7, 0
        global_load_dwordx2 v[228:229], v2, s[6:7]
        s_add_u32 s6, s6, s104
        s_addc_u32 s7, s7, 0
        global_load_dwordx2 v[232:233], v2, s[6:7]
        s_add_u32 s6, s6, s104
        s_addc_u32 s7, s7, 0
        global_load_dwordx2 v[236:237], v2, s[6:7]
        s_add_u32 s6, s6, s104
        s_addc_u32 s7, s7, 0
        s_branch .Lissued_first_2
.Lspent_first_2:
        global_load_dword v224, v2, s[6:7]
        global_load_dword v228, v2, s[6:7]
        global_load_dword v232, v2, s[6:7]
        global_load_dword v236, v2, s[6:7]
.Lissued_first_2:
        s_load_dwordx4 s[12:15], s[64:65], s92
        s_load_dwordx4 s[16:19], s[66:67], s92
        s_load_dwordx4 s[20:23], s[68:69], s92
        s_load_dwordx4 s[24:27], s[70:71], s92
        s_load_dwordx4 s[28:31], s[72:73], s92
        s_load_dwordx4 s[32:35], s[74:75], s92
        s_load_dwordx4 s[36:39], s[76:77], s92
        s_load_dwordx4 s[40:43], s[78:79], s92
        s_add_u32 s92, s92, 16
.Lchunk_0:
        // this chunk's values are in once only the later chunks' are in flight; its weights
        s_wait_loadcnt 0x8
        s_wait_kmcnt 0x0
        s_add_u32 s96, s105, 12
        s_cmp_lt_u32 s96, s103
        s_cbranch_scc0 .Lspent_next_0
        global_load_dwordx2 v[240:241], v2, s[6:7]
        s_add_u32 s6, s6, s104
        s_addc_u32 s7, s7, 0
        global_load_dwordx2 v[244:245], v2, s[6:7]
        s_add_u32 s6, s6, s104
        s_addc_u32 s7, s7, 0
        global_load_dwordx2 v[248:249], v2, s[6:7]
        s_add_u32 s6, s6, s104
        s_addc_u32 s7, s7, 0
        global_load_dwordx2 v[252:253], v2, s[6:7]
        s_add_u32 s6, s6, s104
        s_addc_u32 s7, s7, 0
        s_branch .Lissued_next_0
.Lspent_next_0:
        global_load_dword v240, v2, s[6:7]
        global_load_dword v244, v2, s[6:7]
        global_load_dword v248, v2, s[6:7]
        global_load_dword v252, v2, s[6:7]
.Lissued_next_0:
        s_add_u32 s96, s105, 4
        s_cmp_lt_u32 s96, s103
        s_cbranch_scc0 .Lwalk_0
        s_load_dwordx4 s[44:47], s[64:65], s92
        s_load_dwordx4 s[48:51], s[66:67], s92
        s_load_dwordx4 s[52:55], s[68:69], s92
        s_load_dwordx4 s[56:59], s[70:71], s92
        s_load_dwordx4 s[60:63], s[72:73], s92
        s_load_dwordx4 s[80:83], s[74:75], s92
        s_load_dwordx4 s[84:87], s[76:77], s92
        s_load_dwordx4 s[88:91], s[78:79], s92
        s_add_u32 s92, s92, 16
.Lwalk_0:
        v_dual_mul_f32 v66, s12, v192 :: v_dual_add_f32 v67, v67, v130
        v_dual_mul_f32 v70, s12, v193 :: v_dual_add_f32 v71, v71, v134
        v_dual_mul_f32 v74, s16, v192 :: v_dual_add_f32 v75, v75, v138
        v_dual_mul_f32 v78, s16, v193 :: v_dual_add_f32 v79, v79, v142
        v_dual_mul_f32 v82, s20, v192 :: v_dual_add_f32 v83, v83, v146
        v_dual_mul_f32 v86, s20, v193 :: v_dual_add_f32 v87, v87, v150
        v_dual_mul_f32 v90, s24, v192 :: v_dual_add_f32 v91, v91, v154
        v_dual_mul_f32 v94, s24, v193 :: v_dual_add_f32 v95, v95, v158
        v_dual_mul_f32 v98, s28, v192 :: v_dual_add_f32 v99, v99, v162
        v_dual_mul_f32 v102, s28, v193 :: v_dual_add_f32 v103, v103, v166
        v_dual_mul_f32 v106, s32, v192 :: v_dual_add_f32 v107, v107, v170
        v_dual_mul_f32 v110, s32, v193 :: v_dual_add_f32 v111, v111, v174
        v_dual_mul_f32 v114, s36, v192 :: v_dual_add_f32 v115, v115, v178
        v_dual_mul_f32 v118, s36, v193 :: v_dual_add_f32 v119, v119, v182
        v_dual_mul_f32 v122, s40, v192 :: v_dual_add_f32 v123, v123, v186
        v_dual_mul_f32 v126, s40, v193 :: v_dual_add_f32 v127, v127, v190
        v_dual_mul_f32 v130, s13, v196 :: v_dual_add_f32 v67, v67, v66
        v_dual_mul_f32 v134, s13, v197 :: v_dual_add_f32 v71, v71, v70
        v_dual_mul_f32 v138, s17, v196 :: v_dual_add_f32 v75, v75, v74
        v_dual_mul_f32 v142, s17, v197 :: v_dual_add_f32 v79, v79, v78
        v_dual_mul_f32 v146, s21, v196 :: v_dual_add_f32 v83, v83, v82
        v_dual_mul_f32 v150, s21, v197 :: v_dual_add_f32 v87, v87, v86
        v_dual_mul_f32 v154, s25, v196 :: v_dual_add_f32 v91, v91, v90
        v_dual_mul_f32 v158, s25, v197 :: v_dual_add_f32 v95, v95, v94
        v_dual_mul_f32 v162, s29, v196 :: v_dual_add_f32 v99, v99, v98
        v_dual_mul_f32 v166, s29, v197 :: v_dual_add_f32 v103, v103, v102
        v_dual_mul_f32 v170, s33, v196 :: v_dual_add_f32 v107, v107, v106
        v_dual_mul_f32 v174, s33, v197 :: v_dual_add_f32 v111, v111, v110
        v_dual_mul_f32 v178, s37, v196 :: v_dual_add_f32 v115, v115, v114
        v_dual_mul_f32 v182, s37, v197 :: v_dual_add_f32 v119, v119, v118
        v_dual_mul_f32 v186, s41, v196 :: v_dual_add_f32 v123, v123, v122
        v_dual_mul_f32 v190, s41, v197 :: v_dual_add_f32 v127, v127, v126
        v_dual_mul_f32 v66, s14, v200 :: v_dual_add_f32 v67, v67, v130
        v_dual_mul_f32 v70, s14, v201 :: v_dual_add_f32 v71, v71, v134
        v_dual_mul_f32 v74, s18, v200 :: v_dual_add_f32 v75, v75, v138
        v_dual_mul_f32 v78, s18, v201 :: v_dual_add_f32 v79, v79, v142
        v_dual_mul_f32 v82, s22, v200 :: v_dual_add_f32 v83, v83, v146
        v_dual_mul_f32 v86, s22, v201 :: v_dual_add_f32 v87, v87, v150
        v_dual_mul_f32 v90, s26, v200 :: v_dual_add_f32 v91, v91, v154
        v_dual_mul_f32 v94, s26, v201 :: v_dual_add_f32 v95, v95, v158
        v_dual_mul_f32 v98, s30, v200 :: v_dual_add_f32 v99, v99, v162
        v_dual_mul_f32 v102, s30, v201 :: v_dual_add_f32 v103, v103, v166
        v_dual_mul_f32 v106, s34, v200 :: v_dual_add_f32 v107, v107, v170
        v_dual_mul_f32 v110, s34, v201 :: v_dual_add_f32 v111, v111, v174
        v_dual_mul_f32 v114, s38, v200 :: v_dual_add_f32 v115, v115, v178
        v_dual_mul_f32 v118, s38, v201 :: v_dual_add_f32 v119, v119, v182
        v_dual_mul_f32 v122, s42, v200 :: v_dual_add_f32 v123, v123, v186
        v_dual_mul_f32 v126, s42, v201 :: v_dual_add_f32 v127, v127, v190
        v_dual_mul_f32 v130, s15, v204 :: v_dual_add_f32 v67, v67, v66
        v_dual_mul_f32 v134, s15, v205 :: v_dual_add_f32 v71, v71, v70
        v_dual_mul_f32 v138, s19, v204 :: v_dual_add_f32 v75, v75, v74
        v_dual_mul_f32 v142, s19, v205 :: v_dual_add_f32 v79, v79, v78
        v_dual_mul_f32 v146, s23, v204 :: v_dual_add_f32 v83, v83, v82
        v_dual_mul_f32 v150, s23, v205 :: v_dual_add_f32 v87, v87, v86
        v_dual_mul_f32 v154, s27, v204 :: v_dual_add_f32 v91, v91, v90
        v_dual_mul_f32 v158, s27, v205 :: v_dual_add_f32 v95, v95, v94
        v_dual_mul_f32 v162, s31, v204 :: v_dual_add_f32 v99, v99, v98
        v_dual_mul_f32 v166, s31, v205 :: v_dual_add_f32 v103, v103, v102
        v_dual_mul_f32 v170, s35, v204 :: v_dual_add_f32 v107, v107, v106
        v_dual_mul_f32 v174, s35, v205 :: v_dual_add_f32 v111, v111, v110
        v_dual_mul_f32 v178, s39, v204 :: v_dual_add_f32 v115, v115, v114
        v_dual_mul_f32 v182, s39, v205 :: v_dual_add_f32 v119, v119, v118
        v_dual_mul_f32 v186, s43, v204 :: v_dual_add_f32 v123, v123, v122
        v_dual_mul_f32 v190, s43, v205 :: v_dual_add_f32 v127, v127, v126
        s_add_u32 s105, s105, 4
        s_cmp_lt_u32 s105, s103
        s_cbranch_scc0 .Lwhole_done
.Lchunk_1:
        // this chunk's values are in once only the later chunks' are in flight; its weights
        s_wait_loadcnt 0x8
        s_wait_kmcnt 0x0
        s_add_u32 s96, s105, 12
        s_cmp_lt_u32 s96, s103
        s_cbranch_scc0 .Lspent_next_1
        global_load_dwordx2 v[192:193], v2, s[6:7]
        s_add_u32 s6, s6, s104
        s_addc_u32 s7, s7, 0
        global_load_dwordx2 v[196:197], v2, s[6:7]
        s_add_u32 s6, s6, s104
        s_addc_u32 s7, s7, 0
        global_load_dwordx2 v[200:201], v2, s[6:7]
        s_add_u32 s6, s6, s104
        s_addc_u32 s7, s7, 0
        global_load_dwordx2 v[204:205], v2, s[6:7]
        s_add_u32 s6, s6, s104
        s_addc_u32 s7, s7, 0
        s_branch .Lissued_next_1
.Lspent_next_1:
        global_load_dword v192, v2, s[6:7]
        global_load_dword v196, v2, s[6:7]
        global_load_dword v200, v2, s[6:7]
        global_load_dword v204, v2, s[6:7]
.Lissued_next_1:
        s_add_u32 s96, s105, 4
        s_cmp_lt_u32 s96, s103
        s_cbranch_scc0 .Lwalk_1
        s_load_dwordx4 s[12:15], s[64:65], s92
        s_load_dwordx4 s[16:19], s[66:67], s92
        s_load_dwordx4 s[20:23], s[68:69], s92
        s_load_dwordx4 s[24:27], s[70:71], s92
        s_load_dwordx4 s[28:31], s[72:73], s92
        s_load_dwordx4 s[32:35], s[74:75], s92
        s_load_dwordx4 s[36:39], s[76:77], s92
        s_load_dwordx4 s[40:43], s[78:79], s92
        s_add_u32 s92, s92, 16
.Lwalk_1:
        v_dual_mul_f32 v66, s44, v208 :: v_dual_add_f32 v67, v67, v130
        v_dual_mul_f32 v70, s44, v209 :: v_dual_add_f32 v71, v71, v134
        v_dual_mul_f32 v74, s48, v208 :: v_dual_add_f32 v75, v75, v138
        v_dual_mul_f32 v78, s48, v209 :: v_dual_add_f32 v79, v79, v142
        v_dual_mul_f32 v82, s52, v208 :: v_dual_add_f32 v83, v83, v146
        v_dual_mul_f32 v86, s52, v209 :: v_dual_add_f32 v87, v87, v150
        v_dual_mul_f32 v90, s56, v208 :: v_dual_add_f32 v91, v91, v154
        v_dual_mul_f32 v94, s56, v209 :: v_dual_add_f32 v95, v95, v158
        v_dual_mul_f32 v98, s60, v208 :: v_dual_add_f32 v99, v99, v162
        v_dual_mul_f32 v102, s60, v209 :: v_dual_add_f32 v103, v103, v166
        v_dual_mul_f32 v106, s80, v208 :: v_dual_add_f32 v107, v107, v170
        v_dual_mul_f32 v110, s80, v209 :: v_dual_add_f32 v111, v111, v174
        v_dual_mul_f32 v114, s84, v208 :: v_dual_add_f32 v115, v115, v178
        v_dual_mul_f32 v118, s84, v209 :: v_dual_add_f32 v119, v119, v182
        v_dual_mul_f32 v122, s88, v208 :: v_dual_add_f32 v123, v123, v186
        v_dual_mul_f32 v126, s88, v209 :: v_dual_add_f32 v127, v127, v190
        v_dual_mul_f32 v130, s45, v212 :: v_dual_add_f32 v67, v67, v66
        v_dual_mul_f32 v134, s45, v213 :: v_dual_add_f32 v71, v71, v70
        v_dual_mul_f32 v138, s49, v212 :: v_dual_add_f32 v75, v75, v74
        v_dual_mul_f32 v142, s49, v213 :: v_dual_add_f32 v79, v79, v78
        v_dual_mul_f32 v146, s53, v212 :: v_dual_add_f32 v83, v83, v82
        v_dual_mul_f32 v150, s53, v213 :: v_dual_add_f32 v87, v87, v86
        v_dual_mul_f32 v154, s57, v212 :: v_dual_add_f32 v91, v91, v90
        v_dual_mul_f32 v158, s57, v213 :: v_dual_add_f32 v95, v95, v94
        v_dual_mul_f32 v162, s61, v212 :: v_dual_add_f32 v99, v99, v98
        v_dual_mul_f32 v166, s61, v213 :: v_dual_add_f32 v103, v103, v102
        v_dual_mul_f32 v170, s81, v212 :: v_dual_add_f32 v107, v107, v106
        v_dual_mul_f32 v174, s81, v213 :: v_dual_add_f32 v111, v111, v110
        v_dual_mul_f32 v178, s85, v212 :: v_dual_add_f32 v115, v115, v114
        v_dual_mul_f32 v182, s85, v213 :: v_dual_add_f32 v119, v119, v118
        v_dual_mul_f32 v186, s89, v212 :: v_dual_add_f32 v123, v123, v122
        v_dual_mul_f32 v190, s89, v213 :: v_dual_add_f32 v127, v127, v126
        v_dual_mul_f32 v66, s46, v216 :: v_dual_add_f32 v67, v67, v130
        v_dual_mul_f32 v70, s46, v217 :: v_dual_add_f32 v71, v71, v134
        v_dual_mul_f32 v74, s50, v216 :: v_dual_add_f32 v75, v75, v138
        v_dual_mul_f32 v78, s50, v217 :: v_dual_add_f32 v79, v79, v142
        v_dual_mul_f32 v82, s54, v216 :: v_dual_add_f32 v83, v83, v146
        v_dual_mul_f32 v86, s54, v217 :: v_dual_add_f32 v87, v87, v150
        v_dual_mul_f32 v90, s58, v216 :: v_dual_add_f32 v91, v91, v154
        v_dual_mul_f32 v94, s58, v217 :: v_dual_add_f32 v95, v95, v158
        v_dual_mul_f32 v98, s62, v216 :: v_dual_add_f32 v99, v99, v162
        v_dual_mul_f32 v102, s62, v217 :: v_dual_add_f32 v103, v103, v166
        v_dual_mul_f32 v106, s82, v216 :: v_dual_add_f32 v107, v107, v170
        v_dual_mul_f32 v110, s82, v217 :: v_dual_add_f32 v111, v111, v174
        v_dual_mul_f32 v114, s86, v216 :: v_dual_add_f32 v115, v115, v178
        v_dual_mul_f32 v118, s86, v217 :: v_dual_add_f32 v119, v119, v182
        v_dual_mul_f32 v122, s90, v216 :: v_dual_add_f32 v123, v123, v186
        v_dual_mul_f32 v126, s90, v217 :: v_dual_add_f32 v127, v127, v190
        v_dual_mul_f32 v130, s47, v220 :: v_dual_add_f32 v67, v67, v66
        v_dual_mul_f32 v134, s47, v221 :: v_dual_add_f32 v71, v71, v70
        v_dual_mul_f32 v138, s51, v220 :: v_dual_add_f32 v75, v75, v74
        v_dual_mul_f32 v142, s51, v221 :: v_dual_add_f32 v79, v79, v78
        v_dual_mul_f32 v146, s55, v220 :: v_dual_add_f32 v83, v83, v82
        v_dual_mul_f32 v150, s55, v221 :: v_dual_add_f32 v87, v87, v86
        v_dual_mul_f32 v154, s59, v220 :: v_dual_add_f32 v91, v91, v90
        v_dual_mul_f32 v158, s59, v221 :: v_dual_add_f32 v95, v95, v94
        v_dual_mul_f32 v162, s63, v220 :: v_dual_add_f32 v99, v99, v98
        v_dual_mul_f32 v166, s63, v221 :: v_dual_add_f32 v103, v103, v102
        v_dual_mul_f32 v170, s83, v220 :: v_dual_add_f32 v107, v107, v106
        v_dual_mul_f32 v174, s83, v221 :: v_dual_add_f32 v111, v111, v110
        v_dual_mul_f32 v178, s87, v220 :: v_dual_add_f32 v115, v115, v114
        v_dual_mul_f32 v182, s87, v221 :: v_dual_add_f32 v119, v119, v118
        v_dual_mul_f32 v186, s91, v220 :: v_dual_add_f32 v123, v123, v122
        v_dual_mul_f32 v190, s91, v221 :: v_dual_add_f32 v127, v127, v126
        s_add_u32 s105, s105, 4
        s_cmp_lt_u32 s105, s103
        s_cbranch_scc0 .Lwhole_done
.Lchunk_2:
        // this chunk's values are in once only the later chunks' are in flight; its weights
        s_wait_loadcnt 0x8
        s_wait_kmcnt 0x0
        s_add_u32 s96, s105, 12
        s_cmp_lt_u32 s96, s103
        s_cbranch_scc0 .Lspent_next_2
        global_load_dwordx2 v[208:209], v2, s[6:7]
        s_add_u32 s6, s6, s104
        s_addc_u32 s7, s7, 0
        global_load_dwordx2 v[212:213], v2, s[6:7]
        s_add_u32 s6, s6, s104
        s_addc_u32 s7, s7, 0
        global_load_dwordx2 v[216:217], v2, s[6:7]
        s_add_u32 s6, s6, s104
        s_addc_u32 s7, s7, 0
        global_load_dwordx2 v[220:221], v2, s[6:7]
        s_add_u32 s6, s6, s104
        s_addc_u32 s7, s7, 0
        s_branch .Lissued_next_2
.Lspent_next_2:
        global_load_dword v208, v2, s[6:7]
        global_load_dword v212, v2, s[6:7]
        global_load_dword v216, v2, s[6:7]
        global_load_dword v220, v2, s[6:7]
.Lissued_next_2:
        s_add_u32 s96, s105, 4
        s_cmp_lt_u32 s96, s103
        s_cbranch_scc0 .Lwalk_2
        s_load_dwordx4 s[44:47], s[64:65], s92
        s_load_dwordx4 s[48:51], s[66:67], s92
        s_load_dwordx4 s[52:55], s[68:69], s92
        s_load_dwordx4 s[56:59], s[70:71], s92
        s_load_dwordx4 s[60:63], s[72:73], s92
        s_load_dwordx4 s[80:83], s[74:75], s92
        s_load_dwordx4 s[84:87], s[76:77], s92
        s_load_dwordx4 s[88:91], s[78:79], s92
        s_add_u32 s92, s92, 16
.Lwalk_2:
        v_dual_mul_f32 v66, s12, v224 :: v_dual_add_f32 v67, v67, v130
        v_dual_mul_f32 v70, s12, v225 :: v_dual_add_f32 v71, v71, v134
        v_dual_mul_f32 v74, s16, v224 :: v_dual_add_f32 v75, v75, v138
        v_dual_mul_f32 v78, s16, v225 :: v_dual_add_f32 v79, v79, v142
        v_dual_mul_f32 v82, s20, v224 :: v_dual_add_f32 v83, v83, v146
        v_dual_mul_f32 v86, s20, v225 :: v_dual_add_f32 v87, v87, v150
        v_dual_mul_f32 v90, s24, v224 :: v_dual_add_f32 v91, v91, v154
        v_dual_mul_f32 v94, s24, v225 :: v_dual_add_f32 v95, v95, v158
        v_dual_mul_f32 v98, s28, v224 :: v_dual_add_f32 v99, v99, v162
        v_dual_mul_f32 v102, s28, v225 :: v_dual_add_f32 v103, v103, v166
        v_dual_mul_f32 v106, s32, v224 :: v_dual_add_f32 v107, v107, v170
        v_dual_mul_f32 v110, s32, v225 :: v_dual_add_f32 v111, v111, v174
        v_dual_mul_f32 v114, s36, v224 :: v_dual_add_f32 v115, v115, v178
        v_dual_mul_f32 v118, s36, v225 :: v_dual_add_f32 v119, v119, v182
        v_dual_mul_f32 v122, s40, v224 :: v_dual_add_f32 v123, v123, v186
        v_dual_mul_f32 v126, s40, v225 :: v_dual_add_f32 v127, v127, v190
        v_dual_mul_f32 v130, s13, v228 :: v_dual_add_f32 v67, v67, v66
        v_dual_mul_f32 v134, s13, v229 :: v_dual_add_f32 v71, v71, v70
        v_dual_mul_f32 v138, s17, v228 :: v_dual_add_f32 v75, v75, v74
        v_dual_mul_f32 v142, s17, v229 :: v_dual_add_f32 v79, v79, v78
        v_dual_mul_f32 v146, s21, v228 :: v_dual_add_f32 v83, v83, v82
        v_dual_mul_f32 v150, s21, v229 :: v_dual_add_f32 v87, v87, v86
        v_dual_mul_f32 v154, s25, v228 :: v_dual_add_f32 v91, v91, v90
        v_dual_mul_f32 v158, s25, v229 :: v_dual_add_f32 v95, v95, v94
        v_dual_mul_f32 v162, s29, v228 :: v_dual_add_f32 v99, v99, v98
        v_dual_mul_f32 v166, s29, v229 :: v_dual_add_f32 v103, v103, v102
        v_dual_mul_f32 v170, s33, v228 :: v_dual_add_f32 v107, v107, v106
        v_dual_mul_f32 v174, s33, v229 :: v_dual_add_f32 v111, v111, v110
        v_dual_mul_f32 v178, s37, v228 :: v_dual_add_f32 v115, v115, v114
        v_dual_mul_f32 v182, s37, v229 :: v_dual_add_f32 v119, v119, v118
        v_dual_mul_f32 v186, s41, v228 :: v_dual_add_f32 v123, v123, v122
        v_dual_mul_f32 v190, s41, v229 :: v_dual_add_f32 v127, v127, v126
        v_dual_mul_f32 v66, s14, v232 :: v_dual_add_f32 v67, v67, v130
        v_dual_mul_f32 v70, s14, v233 :: v_dual_add_f32 v71, v71, v134
        v_dual_mul_f32 v74, s18, v232 :: v_dual_add_f32 v75, v75, v138
        v_dual_mul_f32 v78, s18, v233 :: v_dual_add_f32 v79, v79, v142
        v_dual_mul_f32 v82, s22, v232 :: v_dual_add_f32 v83, v83, v146
        v_dual_mul_f32 v86, s22, v233 :: v_dual_add_f32 v87, v87, v150
        v_dual_mul_f32 v90, s26, v232 :: v_dual_add_f32 v91, v91, v154
        v_dual_mul_f32 v94, s26, v233 :: v_dual_add_f32 v95, v95, v158
        v_dual_mul_f32 v98, s30, v232 :: v_dual_add_f32 v99, v99, v162
        v_dual_mul_f32 v102, s30, v233 :: v_dual_add_f32 v103, v103, v166
        v_dual_mul_f32 v106, s34, v232 :: v_dual_add_f32 v107, v107, v170
        v_dual_mul_f32 v110, s34, v233 :: v_dual_add_f32 v111, v111, v174
        v_dual_mul_f32 v114, s38, v232 :: v_dual_add_f32 v115, v115, v178
        v_dual_mul_f32 v118, s38, v233 :: v_dual_add_f32 v119, v119, v182
        v_dual_mul_f32 v122, s42, v232 :: v_dual_add_f32 v123, v123, v186
        v_dual_mul_f32 v126, s42, v233 :: v_dual_add_f32 v127, v127, v190
        v_dual_mul_f32 v130, s15, v236 :: v_dual_add_f32 v67, v67, v66
        v_dual_mul_f32 v134, s15, v237 :: v_dual_add_f32 v71, v71, v70
        v_dual_mul_f32 v138, s19, v236 :: v_dual_add_f32 v75, v75, v74
        v_dual_mul_f32 v142, s19, v237 :: v_dual_add_f32 v79, v79, v78
        v_dual_mul_f32 v146, s23, v236 :: v_dual_add_f32 v83, v83, v82
        v_dual_mul_f32 v150, s23, v237 :: v_dual_add_f32 v87, v87, v86
        v_dual_mul_f32 v154, s27, v236 :: v_dual_add_f32 v91, v91, v90
        v_dual_mul_f32 v158, s27, v237 :: v_dual_add_f32 v95, v95, v94
        v_dual_mul_f32 v162, s31, v236 :: v_dual_add_f32 v99, v99, v98
        v_dual_mul_f32 v166, s31, v237 :: v_dual_add_f32 v103, v103, v102
        v_dual_mul_f32 v170, s35, v236 :: v_dual_add_f32 v107, v107, v106
        v_dual_mul_f32 v174, s35, v237 :: v_dual_add_f32 v111, v111, v110
        v_dual_mul_f32 v178, s39, v236 :: v_dual_add_f32 v115, v115, v114
        v_dual_mul_f32 v182, s39, v237 :: v_dual_add_f32 v119, v119, v118
        v_dual_mul_f32 v186, s43, v236 :: v_dual_add_f32 v123, v123, v122
        v_dual_mul_f32 v190, s43, v237 :: v_dual_add_f32 v127, v127, v126
        s_add_u32 s105, s105, 4
        s_cmp_lt_u32 s105, s103
        s_cbranch_scc0 .Lwhole_done
.Lchunk_3:
        // this chunk's values are in once only the later chunks' are in flight; its weights
        s_wait_loadcnt 0x8
        s_wait_kmcnt 0x0
        s_add_u32 s96, s105, 12
        s_cmp_lt_u32 s96, s103
        s_cbranch_scc0 .Lspent_next_3
        global_load_dwordx2 v[224:225], v2, s[6:7]
        s_add_u32 s6, s6, s104
        s_addc_u32 s7, s7, 0
        global_load_dwordx2 v[228:229], v2, s[6:7]
        s_add_u32 s6, s6, s104
        s_addc_u32 s7, s7, 0
        global_load_dwordx2 v[232:233], v2, s[6:7]
        s_add_u32 s6, s6, s104
        s_addc_u32 s7, s7, 0
        global_load_dwordx2 v[236:237], v2, s[6:7]
        s_add_u32 s6, s6, s104
        s_addc_u32 s7, s7, 0
        s_branch .Lissued_next_3
.Lspent_next_3:
        global_load_dword v224, v2, s[6:7]
        global_load_dword v228, v2, s[6:7]
        global_load_dword v232, v2, s[6:7]
        global_load_dword v236, v2, s[6:7]
.Lissued_next_3:
        s_add_u32 s96, s105, 4
        s_cmp_lt_u32 s96, s103
        s_cbranch_scc0 .Lwalk_3
        s_load_dwordx4 s[12:15], s[64:65], s92
        s_load_dwordx4 s[16:19], s[66:67], s92
        s_load_dwordx4 s[20:23], s[68:69], s92
        s_load_dwordx4 s[24:27], s[70:71], s92
        s_load_dwordx4 s[28:31], s[72:73], s92
        s_load_dwordx4 s[32:35], s[74:75], s92
        s_load_dwordx4 s[36:39], s[76:77], s92
        s_load_dwordx4 s[40:43], s[78:79], s92
        s_add_u32 s92, s92, 16
.Lwalk_3:
        v_dual_mul_f32 v66, s44, v240 :: v_dual_add_f32 v67, v67, v130
        v_dual_mul_f32 v70, s44, v241 :: v_dual_add_f32 v71, v71, v134
        v_dual_mul_f32 v74, s48, v240 :: v_dual_add_f32 v75, v75, v138
        v_dual_mul_f32 v78, s48, v241 :: v_dual_add_f32 v79, v79, v142
        v_dual_mul_f32 v82, s52, v240 :: v_dual_add_f32 v83, v83, v146
        v_dual_mul_f32 v86, s52, v241 :: v_dual_add_f32 v87, v87, v150
        v_dual_mul_f32 v90, s56, v240 :: v_dual_add_f32 v91, v91, v154
        v_dual_mul_f32 v94, s56, v241 :: v_dual_add_f32 v95, v95, v158
        v_dual_mul_f32 v98, s60, v240 :: v_dual_add_f32 v99, v99, v162
        v_dual_mul_f32 v102, s60, v241 :: v_dual_add_f32 v103, v103, v166
        v_dual_mul_f32 v106, s80, v240 :: v_dual_add_f32 v107, v107, v170
        v_dual_mul_f32 v110, s80, v241 :: v_dual_add_f32 v111, v111, v174
        v_dual_mul_f32 v114, s84, v240 :: v_dual_add_f32 v115, v115, v178
        v_dual_mul_f32 v118, s84, v241 :: v_dual_add_f32 v119, v119, v182
        v_dual_mul_f32 v122, s88, v240 :: v_dual_add_f32 v123, v123, v186
        v_dual_mul_f32 v126, s88, v241 :: v_dual_add_f32 v127, v127, v190
        v_dual_mul_f32 v130, s45, v244 :: v_dual_add_f32 v67, v67, v66
        v_dual_mul_f32 v134, s45, v245 :: v_dual_add_f32 v71, v71, v70
        v_dual_mul_f32 v138, s49, v244 :: v_dual_add_f32 v75, v75, v74
        v_dual_mul_f32 v142, s49, v245 :: v_dual_add_f32 v79, v79, v78
        v_dual_mul_f32 v146, s53, v244 :: v_dual_add_f32 v83, v83, v82
        v_dual_mul_f32 v150, s53, v245 :: v_dual_add_f32 v87, v87, v86
        v_dual_mul_f32 v154, s57, v244 :: v_dual_add_f32 v91, v91, v90
        v_dual_mul_f32 v158, s57, v245 :: v_dual_add_f32 v95, v95, v94
        v_dual_mul_f32 v162, s61, v244 :: v_dual_add_f32 v99, v99, v98
        v_dual_mul_f32 v166, s61, v245 :: v_dual_add_f32 v103, v103, v102
        v_dual_mul_f32 v170, s81, v244 :: v_dual_add_f32 v107, v107, v106
        v_dual_mul_f32 v174, s81, v245 :: v_dual_add_f32 v111, v111, v110
        v_dual_mul_f32 v178, s85, v244 :: v_dual_add_f32 v115, v115, v114
        v_dual_mul_f32 v182, s85, v245 :: v_dual_add_f32 v119, v119, v118
        v_dual_mul_f32 v186, s89, v244 :: v_dual_add_f32 v123, v123, v122
        v_dual_mul_f32 v190, s89, v245 :: v_dual_add_f32 v127, v127, v126
        v_dual_mul_f32 v66, s46, v248 :: v_dual_add_f32 v67, v67, v130
        v_dual_mul_f32 v70, s46, v249 :: v_dual_add_f32 v71, v71, v134
        v_dual_mul_f32 v74, s50, v248 :: v_dual_add_f32 v75, v75, v138
        v_dual_mul_f32 v78, s50, v249 :: v_dual_add_f32 v79, v79, v142
        v_dual_mul_f32 v82, s54, v248 :: v_dual_add_f32 v83, v83, v146
        v_dual_mul_f32 v86, s54, v249 :: v_dual_add_f32 v87, v87, v150
        v_dual_mul_f32 v90, s58, v248 :: v_dual_add_f32 v91, v91, v154
        v_dual_mul_f32 v94, s58, v249 :: v_dual_add_f32 v95, v95, v158
        v_dual_mul_f32 v98, s62, v248 :: v_dual_add_f32 v99, v99, v162
        v_dual_mul_f32 v102, s62, v249 :: v_dual_add_f32 v103, v103, v166
        v_dual_mul_f32 v106, s82, v248 :: v_dual_add_f32 v107, v107, v170
        v_dual_mul_f32 v110, s82, v249 :: v_dual_add_f32 v111, v111, v174
        v_dual_mul_f32 v114, s86, v248 :: v_dual_add_f32 v115, v115, v178
        v_dual_mul_f32 v118, s86, v249 :: v_dual_add_f32 v119, v119, v182
        v_dual_mul_f32 v122, s90, v248 :: v_dual_add_f32 v123, v123, v186
        v_dual_mul_f32 v126, s90, v249 :: v_dual_add_f32 v127, v127, v190
        v_dual_mul_f32 v130, s47, v252 :: v_dual_add_f32 v67, v67, v66
        v_dual_mul_f32 v134, s47, v253 :: v_dual_add_f32 v71, v71, v70
        v_dual_mul_f32 v138, s51, v252 :: v_dual_add_f32 v75, v75, v74
        v_dual_mul_f32 v142, s51, v253 :: v_dual_add_f32 v79, v79, v78
        v_dual_mul_f32 v146, s55, v252 :: v_dual_add_f32 v83, v83, v82
        v_dual_mul_f32 v150, s55, v253 :: v_dual_add_f32 v87, v87, v86
        v_dual_mul_f32 v154, s59, v252 :: v_dual_add_f32 v91, v91, v90
        v_dual_mul_f32 v158, s59, v253 :: v_dual_add_f32 v95, v95, v94
        v_dual_mul_f32 v162, s63, v252 :: v_dual_add_f32 v99, v99, v98
        v_dual_mul_f32 v166, s63, v253 :: v_dual_add_f32 v103, v103, v102
        v_dual_mul_f32 v170, s83, v252 :: v_dual_add_f32 v107, v107, v106
        v_dual_mul_f32 v174, s83, v253 :: v_dual_add_f32 v111, v111, v110
        v_dual_mul_f32 v178, s87, v252 :: v_dual_add_f32 v115, v115, v114
        v_dual_mul_f32 v182, s87, v253 :: v_dual_add_f32 v119, v119, v118
        v_dual_mul_f32 v186, s91, v252 :: v_dual_add_f32 v123, v123, v122
        v_dual_mul_f32 v190, s91, v253 :: v_dual_add_f32 v127, v127, v126
        s_add_u32 s105, s105, 4
        s_cmp_lt_u32 s105, s103
        s_cbranch_scc1 .Lchunk_0
.Lwhole_done:
        // the last whole channel's sums (+0 where no chunk was whole)
        v_add_f32 v67, v67, v130
        v_add_f32 v71, v71, v134
        v_add_f32 v75, v75, v138
        v_add_f32 v79, v79, v142
        v_add_f32 v83, v83, v146
        v_add_f32 v87, v87, v150
        v_add_f32 v91, v91, v154
        v_add_f32 v95, v95, v158
        v_add_f32 v99, v99, v162
        v_add_f32 v103, v103, v166
        v_add_f32 v107, v107, v170
        v_add_f32 v111, v111, v174
        v_add_f32 v115, v115, v178
        v_add_f32 v119, v119, v182
        v_add_f32 v123, v123, v186
        v_add_f32 v127, v127, v190
        // the last one to four channels, one at a time, a read a pixel inside the tensor
.Ltail:
        global_load_dword v192, v2, s[6:7]
        s_mov_b32 s96, exec_lo
        s_and_b32 exec_lo, exec_lo, s94
        global_load_dword v193, v2, s[6:7] offset:4
        s_mov_b32 exec_lo, s96
        s_load_dword s12, s[64:65], s92
        s_load_dword s16, s[66:67], s92
        s_load_dword s20, s[68:69], s92
        s_load_dword s24, s[70:71], s92
        s_load_dword s28, s[72:73], s92
        s_load_dword s32, s[74:75], s92
        s_load_dword s36, s[76:77], s92
        s_load_dword s40, s[78:79], s92
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        v_mul_f32 v66, s12, v192
        v_add_f32 v67, v67, v66
        v_mul_f32 v70, s12, v193
        v_add_f32 v71, v71, v70
        v_mul_f32 v74, s16, v192
        v_add_f32 v75, v75, v74
        v_mul_f32 v78, s16, v193
        v_add_f32 v79, v79, v78
        v_mul_f32 v82, s20, v192
        v_add_f32 v83, v83, v82
        v_mul_f32 v86, s20, v193
        v_add_f32 v87, v87, v86
        v_mul_f32 v90, s24, v192
        v_add_f32 v91, v91, v90
        v_mul_f32 v94, s24, v193
        v_add_f32 v95, v95, v94
        v_mul_f32 v98, s28, v192
        v_add_f32 v99, v99, v98
        v_mul_f32 v102, s28, v193
        v_add_f32 v103, v103, v102
        v_mul_f32 v106, s32, v192
        v_add_f32 v107, v107, v106
        v_mul_f32 v110, s32, v193
        v_add_f32 v111, v111, v110
        v_mul_f32 v114, s36, v192
        v_add_f32 v115, v115, v114
        v_mul_f32 v118, s36, v193
        v_add_f32 v119, v119, v118
        v_mul_f32 v122, s40, v192
        v_add_f32 v123, v123, v122
        v_mul_f32 v126, s40, v193
        v_add_f32 v127, v127, v126
        s_add_u32 s6, s6, s104
        s_addc_u32 s7, s7, 0
        s_add_u32 s92, s92, 4
        s_add_u32 s105, s105, 1
        s_cmp_lt_u32 s105, s102
        s_cbranch_scc1 .Ltail
        // the bias, after the whole sum: bias + acc
        s_bitcmp1_b32 s2, 1
        s_cbranch_scc0 .Lunbiased
        s_add_u32 s96, s95, 0
        s_min_u32 s96, s96, s97
        s_lshl_b32 s96, s96, 2
        s_load_dword s12, s[10:11], s96
        s_add_u32 s96, s95, 1
        s_min_u32 s96, s96, s97
        s_lshl_b32 s96, s96, 2
        s_load_dword s16, s[10:11], s96
        s_add_u32 s96, s95, 2
        s_min_u32 s96, s96, s97
        s_lshl_b32 s96, s96, 2
        s_load_dword s20, s[10:11], s96
        s_add_u32 s96, s95, 3
        s_min_u32 s96, s96, s97
        s_lshl_b32 s96, s96, 2
        s_load_dword s24, s[10:11], s96
        s_add_u32 s96, s95, 4
        s_min_u32 s96, s96, s97
        s_lshl_b32 s96, s96, 2
        s_load_dword s28, s[10:11], s96
        s_add_u32 s96, s95, 5
        s_min_u32 s96, s96, s97
        s_lshl_b32 s96, s96, 2
        s_load_dword s32, s[10:11], s96
        s_add_u32 s96, s95, 6
        s_min_u32 s96, s96, s97
        s_lshl_b32 s96, s96, 2
        s_load_dword s36, s[10:11], s96
        s_add_u32 s96, s95, 7
        s_min_u32 s96, s96, s97
        s_lshl_b32 s96, s96, 2
        s_load_dword s40, s[10:11], s96
        s_wait_kmcnt 0x0
        v_add_f32 v67, s12, v67
        v_add_f32 v71, s12, v71
        v_add_f32 v75, s16, v75
        v_add_f32 v79, s16, v79
        v_add_f32 v83, s20, v83
        v_add_f32 v87, s20, v87
        v_add_f32 v91, s24, v91
        v_add_f32 v95, s24, v95
        v_add_f32 v99, s28, v99
        v_add_f32 v103, s28, v103
        v_add_f32 v107, s32, v107
        v_add_f32 v111, s32, v111
        v_add_f32 v115, s36, v115
        v_add_f32 v119, s36, v119
        v_add_f32 v123, s40, v123
        v_add_f32 v127, s40, v127
.Lunbiased:
        // fusion F1: the Relu select
        s_bitcmp1_b32 s2, 0
        s_cbranch_scc0 .Lunrectified
        v_cmp_nge_f32 vcc_lo, 0, v67
        v_cndmask_b32 v67, 0, v67, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v71
        s_wait_alu 0xfffd
        v_cndmask_b32 v71, 0, v71, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v75
        s_wait_alu 0xfffd
        v_cndmask_b32 v75, 0, v75, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v79
        s_wait_alu 0xfffd
        v_cndmask_b32 v79, 0, v79, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v83
        s_wait_alu 0xfffd
        v_cndmask_b32 v83, 0, v83, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v87
        s_wait_alu 0xfffd
        v_cndmask_b32 v87, 0, v87, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v91
        s_wait_alu 0xfffd
        v_cndmask_b32 v91, 0, v91, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v95
        s_wait_alu 0xfffd
        v_cndmask_b32 v95, 0, v95, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v99
        s_wait_alu 0xfffd
        v_cndmask_b32 v99, 0, v99, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v103
        s_wait_alu 0xfffd
        v_cndmask_b32 v103, 0, v103, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v107
        s_wait_alu 0xfffd
        v_cndmask_b32 v107, 0, v107, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v111
        s_wait_alu 0xfffd
        v_cndmask_b32 v111, 0, v111, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v115
        s_wait_alu 0xfffd
        v_cndmask_b32 v115, 0, v115, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v119
        s_wait_alu 0xfffd
        v_cndmask_b32 v119, 0, v119, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v123
        s_wait_alu 0xfffd
        v_cndmask_b32 v123, 0, v123, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v127
        s_wait_alu 0xfffd
        v_cndmask_b32 v127, 0, v127, vcc_lo
.Lunrectified:
        // the tail: the chain's operations on every output, their operands the tile's scalars
        s_bitcmp1_b32 s2, 6
        s_cbranch_scc0 .Lafter_done
        s_load_dwordx4 s[52:55], s[0:1], 0x90
        s_load_dwordx2 s[58:59], s[0:1], 0xa0
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
.Lafter_operation:
        s_and_b32 s55, s52, 15
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s55, 5
        s_cbranch_scc1 .Lafter_unary
        s_load_dwordx2 s[56:57], s[58:59], 0x0
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        s_add_u32 s58, s58, 8
        s_addc_u32 s59, s59, 0
        s_and_b32 s60, s52, 16
        s_wait_alu 0xfffe
        s_lshr_b32 s60, s60, 2
        s_add_u32 s96, s95, 0
        s_min_u32 s96, s96, s97
        s_wait_alu 0xfffe
        s_mul_i32 s96, s96, s60
        s_load_dword s44, s[56:57], s96
        s_add_u32 s96, s95, 1
        s_min_u32 s96, s96, s97
        s_mul_i32 s96, s96, s60
        s_load_dword s45, s[56:57], s96
        s_add_u32 s96, s95, 2
        s_min_u32 s96, s96, s97
        s_mul_i32 s96, s96, s60
        s_load_dword s46, s[56:57], s96
        s_add_u32 s96, s95, 3
        s_min_u32 s96, s96, s97
        s_mul_i32 s96, s96, s60
        s_load_dword s47, s[56:57], s96
        s_add_u32 s96, s95, 4
        s_min_u32 s96, s96, s97
        s_mul_i32 s96, s96, s60
        s_load_dword s48, s[56:57], s96
        s_add_u32 s96, s95, 5
        s_min_u32 s96, s96, s97
        s_mul_i32 s96, s96, s60
        s_load_dword s49, s[56:57], s96
        s_add_u32 s96, s95, 6
        s_min_u32 s96, s96, s97
        s_mul_i32 s96, s96, s60
        s_load_dword s50, s[56:57], s96
        s_add_u32 s96, s95, 7
        s_min_u32 s96, s96, s97
        s_mul_i32 s96, s96, s60
        s_load_dword s51, s[56:57], s96
        s_wait_kmcnt 0x0
        s_cmp_eq_u32 s55, 2
        s_cbranch_scc1 .Lafter_mul
        s_cmp_eq_u32 s55, 3
        s_cbranch_scc1 .Lafter_add_right
        s_cmp_eq_u32 s55, 4
        s_cbranch_scc1 .Lafter_mul_right
        v_mov_b32 v8, s44
        v_add_f32 v67, v67, v8
        v_add_f32 v71, v71, v8
        v_mov_b32 v8, s45
        v_add_f32 v75, v75, v8
        v_add_f32 v79, v79, v8
        v_mov_b32 v8, s46
        v_add_f32 v83, v83, v8
        v_add_f32 v87, v87, v8
        v_mov_b32 v8, s47
        v_add_f32 v91, v91, v8
        v_add_f32 v95, v95, v8
        v_mov_b32 v8, s48
        v_add_f32 v99, v99, v8
        v_add_f32 v103, v103, v8
        v_mov_b32 v8, s49
        v_add_f32 v107, v107, v8
        v_add_f32 v111, v111, v8
        v_mov_b32 v8, s50
        v_add_f32 v115, v115, v8
        v_add_f32 v119, v119, v8
        v_mov_b32 v8, s51
        v_add_f32 v123, v123, v8
        v_add_f32 v127, v127, v8
        s_branch .Lafter_next
.Lafter_mul:
        v_mov_b32 v8, s44
        v_mul_f32 v67, v67, v8
        v_mul_f32 v71, v71, v8
        v_mov_b32 v8, s45
        v_mul_f32 v75, v75, v8
        v_mul_f32 v79, v79, v8
        v_mov_b32 v8, s46
        v_mul_f32 v83, v83, v8
        v_mul_f32 v87, v87, v8
        v_mov_b32 v8, s47
        v_mul_f32 v91, v91, v8
        v_mul_f32 v95, v95, v8
        v_mov_b32 v8, s48
        v_mul_f32 v99, v99, v8
        v_mul_f32 v103, v103, v8
        v_mov_b32 v8, s49
        v_mul_f32 v107, v107, v8
        v_mul_f32 v111, v111, v8
        v_mov_b32 v8, s50
        v_mul_f32 v115, v115, v8
        v_mul_f32 v119, v119, v8
        v_mov_b32 v8, s51
        v_mul_f32 v123, v123, v8
        v_mul_f32 v127, v127, v8
        s_branch .Lafter_next
.Lafter_add_right:
        v_add_f32 v67, s44, v67
        v_add_f32 v71, s44, v71
        v_add_f32 v75, s45, v75
        v_add_f32 v79, s45, v79
        v_add_f32 v83, s46, v83
        v_add_f32 v87, s46, v87
        v_add_f32 v91, s47, v91
        v_add_f32 v95, s47, v95
        v_add_f32 v99, s48, v99
        v_add_f32 v103, s48, v103
        v_add_f32 v107, s49, v107
        v_add_f32 v111, s49, v111
        v_add_f32 v115, s50, v115
        v_add_f32 v119, s50, v119
        v_add_f32 v123, s51, v123
        v_add_f32 v127, s51, v127
        s_branch .Lafter_next
.Lafter_mul_right:
        v_mul_f32 v67, s44, v67
        v_mul_f32 v71, s44, v71
        v_mul_f32 v75, s45, v75
        v_mul_f32 v79, s45, v79
        v_mul_f32 v83, s46, v83
        v_mul_f32 v87, s46, v87
        v_mul_f32 v91, s47, v91
        v_mul_f32 v95, s47, v95
        v_mul_f32 v99, s48, v99
        v_mul_f32 v103, s48, v103
        v_mul_f32 v107, s49, v107
        v_mul_f32 v111, s49, v111
        v_mul_f32 v115, s50, v115
        v_mul_f32 v119, s50, v119
        v_mul_f32 v123, s51, v123
        v_mul_f32 v127, s51, v127
        s_branch .Lafter_next
.Lafter_unary:
        s_cmp_eq_u32 s55, 6
        s_cbranch_scc1 .Lafter_hardsigmoid
        s_cmp_eq_u32 s55, 9
        s_cbranch_scc1 .Lafter_sigmoid
        s_cmp_eq_u32 s55, 7
        s_cbranch_scc1 .Lafter_hardswish
        s_cmp_eq_u32 s55, 8
        s_cbranch_scc1 .Lafter_hardswish_swapped
        s_cmp_eq_u32 s55, 10
        s_cbranch_scc1 .Lafter_sum
        s_cmp_eq_u32 s55, 11
        s_cbranch_scc1 .Lafter_sum_right
        v_cmp_nge_f32 vcc_lo, 0, v67
        s_wait_alu 0xfffd
        v_cndmask_b32 v67, 0, v67, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v71
        s_wait_alu 0xfffd
        v_cndmask_b32 v71, 0, v71, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v75
        s_wait_alu 0xfffd
        v_cndmask_b32 v75, 0, v75, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v79
        s_wait_alu 0xfffd
        v_cndmask_b32 v79, 0, v79, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v83
        s_wait_alu 0xfffd
        v_cndmask_b32 v83, 0, v83, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v87
        s_wait_alu 0xfffd
        v_cndmask_b32 v87, 0, v87, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v91
        s_wait_alu 0xfffd
        v_cndmask_b32 v91, 0, v91, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v95
        s_wait_alu 0xfffd
        v_cndmask_b32 v95, 0, v95, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v99
        s_wait_alu 0xfffd
        v_cndmask_b32 v99, 0, v99, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v103
        s_wait_alu 0xfffd
        v_cndmask_b32 v103, 0, v103, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v107
        s_wait_alu 0xfffd
        v_cndmask_b32 v107, 0, v107, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v111
        s_wait_alu 0xfffd
        v_cndmask_b32 v111, 0, v111, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v115
        s_wait_alu 0xfffd
        v_cndmask_b32 v115, 0, v115, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v119
        s_wait_alu 0xfffd
        v_cndmask_b32 v119, 0, v119, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v123
        s_wait_alu 0xfffd
        v_cndmask_b32 v123, 0, v123, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v127
        s_wait_alu 0xfffd
        v_cndmask_b32 v127, 0, v127, vcc_lo
        s_branch .Lafter_next
.Lafter_hardsigmoid:
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v67, s53, v67
        v_add_f32 v67, s54, v67
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v67
        s_wait_alu 0xfffd
        v_cndmask_b32 v67, 1.0, v67, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v67
        s_wait_alu 0xfffd
        v_cndmask_b32 v67, 0, v67, vcc_lo
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v71, s53, v71
        v_add_f32 v71, s54, v71
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v71
        s_wait_alu 0xfffd
        v_cndmask_b32 v71, 1.0, v71, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v71
        s_wait_alu 0xfffd
        v_cndmask_b32 v71, 0, v71, vcc_lo
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v75, s53, v75
        v_add_f32 v75, s54, v75
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v75
        s_wait_alu 0xfffd
        v_cndmask_b32 v75, 1.0, v75, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v75
        s_wait_alu 0xfffd
        v_cndmask_b32 v75, 0, v75, vcc_lo
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v79, s53, v79
        v_add_f32 v79, s54, v79
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v79
        s_wait_alu 0xfffd
        v_cndmask_b32 v79, 1.0, v79, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v79
        s_wait_alu 0xfffd
        v_cndmask_b32 v79, 0, v79, vcc_lo
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v83, s53, v83
        v_add_f32 v83, s54, v83
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v83
        s_wait_alu 0xfffd
        v_cndmask_b32 v83, 1.0, v83, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v83
        s_wait_alu 0xfffd
        v_cndmask_b32 v83, 0, v83, vcc_lo
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v87, s53, v87
        v_add_f32 v87, s54, v87
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v87
        s_wait_alu 0xfffd
        v_cndmask_b32 v87, 1.0, v87, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v87
        s_wait_alu 0xfffd
        v_cndmask_b32 v87, 0, v87, vcc_lo
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v91, s53, v91
        v_add_f32 v91, s54, v91
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v91
        s_wait_alu 0xfffd
        v_cndmask_b32 v91, 1.0, v91, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v91
        s_wait_alu 0xfffd
        v_cndmask_b32 v91, 0, v91, vcc_lo
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v95, s53, v95
        v_add_f32 v95, s54, v95
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v95
        s_wait_alu 0xfffd
        v_cndmask_b32 v95, 1.0, v95, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v95
        s_wait_alu 0xfffd
        v_cndmask_b32 v95, 0, v95, vcc_lo
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v99, s53, v99
        v_add_f32 v99, s54, v99
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v99
        s_wait_alu 0xfffd
        v_cndmask_b32 v99, 1.0, v99, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v99
        s_wait_alu 0xfffd
        v_cndmask_b32 v99, 0, v99, vcc_lo
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v103, s53, v103
        v_add_f32 v103, s54, v103
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v103
        s_wait_alu 0xfffd
        v_cndmask_b32 v103, 1.0, v103, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v103
        s_wait_alu 0xfffd
        v_cndmask_b32 v103, 0, v103, vcc_lo
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v107, s53, v107
        v_add_f32 v107, s54, v107
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v107
        s_wait_alu 0xfffd
        v_cndmask_b32 v107, 1.0, v107, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v107
        s_wait_alu 0xfffd
        v_cndmask_b32 v107, 0, v107, vcc_lo
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v111, s53, v111
        v_add_f32 v111, s54, v111
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v111
        s_wait_alu 0xfffd
        v_cndmask_b32 v111, 1.0, v111, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v111
        s_wait_alu 0xfffd
        v_cndmask_b32 v111, 0, v111, vcc_lo
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v115, s53, v115
        v_add_f32 v115, s54, v115
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v115
        s_wait_alu 0xfffd
        v_cndmask_b32 v115, 1.0, v115, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v115
        s_wait_alu 0xfffd
        v_cndmask_b32 v115, 0, v115, vcc_lo
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v119, s53, v119
        v_add_f32 v119, s54, v119
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v119
        s_wait_alu 0xfffd
        v_cndmask_b32 v119, 1.0, v119, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v119
        s_wait_alu 0xfffd
        v_cndmask_b32 v119, 0, v119, vcc_lo
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v123, s53, v123
        v_add_f32 v123, s54, v123
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v123
        s_wait_alu 0xfffd
        v_cndmask_b32 v123, 1.0, v123, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v123
        s_wait_alu 0xfffd
        v_cndmask_b32 v123, 0, v123, vcc_lo
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v127, s53, v127
        v_add_f32 v127, s54, v127
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v127
        s_wait_alu 0xfffd
        v_cndmask_b32 v127, 1.0, v127, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v127
        s_wait_alu 0xfffd
        v_cndmask_b32 v127, 0, v127, vcc_lo
        s_branch .Lafter_next
.Lafter_sigmoid:
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v8, 0x80000000, v67
        v_mov_b32 v9, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v8
        s_wait_alu 0xfffd
        v_cndmask_b32 v8, v8, v9, vcc_lo
        v_mov_b32 v9, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v8
        s_wait_alu 0xfffd
        v_cndmask_b32 v8, v8, v9, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v9, 0xfffff000, v8
        v_sub_f32 v10, v8, v9
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v11, 0x3fb8a000, v9
        v_mul_f32 v12, 0x39a3b296, v10
        v_fmac_f32 v12, 0x3fb8a000, v10
        v_fmac_f32 v12, 0x39a3b296, v9
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v13, v11
        v_sub_f32 v11, v11, v13
        v_add_f32 v11, v11, v12
        v_exp_f32 v14, v11
        s_nop 1
        v_cvt_i32_f32 v13, v13
        v_ldexp_f32 v14, v14, v13
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v15, 1.0, v14
        v_rcp_f32 v16, v15
        s_nop 1
        v_fma_f32 v8, -v15, v16, 1.0
        v_fma_f32 v67, v8, v16, v16
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v8, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v14
        s_wait_alu 0xfffd
        v_cndmask_b32 v67, v67, v8, vcc_lo
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v8, 0x80000000, v71
        v_mov_b32 v9, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v8
        s_wait_alu 0xfffd
        v_cndmask_b32 v8, v8, v9, vcc_lo
        v_mov_b32 v9, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v8
        s_wait_alu 0xfffd
        v_cndmask_b32 v8, v8, v9, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v9, 0xfffff000, v8
        v_sub_f32 v10, v8, v9
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v11, 0x3fb8a000, v9
        v_mul_f32 v12, 0x39a3b296, v10
        v_fmac_f32 v12, 0x3fb8a000, v10
        v_fmac_f32 v12, 0x39a3b296, v9
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v13, v11
        v_sub_f32 v11, v11, v13
        v_add_f32 v11, v11, v12
        v_exp_f32 v14, v11
        s_nop 1
        v_cvt_i32_f32 v13, v13
        v_ldexp_f32 v14, v14, v13
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v15, 1.0, v14
        v_rcp_f32 v16, v15
        s_nop 1
        v_fma_f32 v8, -v15, v16, 1.0
        v_fma_f32 v71, v8, v16, v16
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v8, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v14
        s_wait_alu 0xfffd
        v_cndmask_b32 v71, v71, v8, vcc_lo
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v8, 0x80000000, v75
        v_mov_b32 v9, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v8
        s_wait_alu 0xfffd
        v_cndmask_b32 v8, v8, v9, vcc_lo
        v_mov_b32 v9, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v8
        s_wait_alu 0xfffd
        v_cndmask_b32 v8, v8, v9, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v9, 0xfffff000, v8
        v_sub_f32 v10, v8, v9
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v11, 0x3fb8a000, v9
        v_mul_f32 v12, 0x39a3b296, v10
        v_fmac_f32 v12, 0x3fb8a000, v10
        v_fmac_f32 v12, 0x39a3b296, v9
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v13, v11
        v_sub_f32 v11, v11, v13
        v_add_f32 v11, v11, v12
        v_exp_f32 v14, v11
        s_nop 1
        v_cvt_i32_f32 v13, v13
        v_ldexp_f32 v14, v14, v13
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v15, 1.0, v14
        v_rcp_f32 v16, v15
        s_nop 1
        v_fma_f32 v8, -v15, v16, 1.0
        v_fma_f32 v75, v8, v16, v16
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v8, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v14
        s_wait_alu 0xfffd
        v_cndmask_b32 v75, v75, v8, vcc_lo
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v8, 0x80000000, v79
        v_mov_b32 v9, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v8
        s_wait_alu 0xfffd
        v_cndmask_b32 v8, v8, v9, vcc_lo
        v_mov_b32 v9, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v8
        s_wait_alu 0xfffd
        v_cndmask_b32 v8, v8, v9, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v9, 0xfffff000, v8
        v_sub_f32 v10, v8, v9
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v11, 0x3fb8a000, v9
        v_mul_f32 v12, 0x39a3b296, v10
        v_fmac_f32 v12, 0x3fb8a000, v10
        v_fmac_f32 v12, 0x39a3b296, v9
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v13, v11
        v_sub_f32 v11, v11, v13
        v_add_f32 v11, v11, v12
        v_exp_f32 v14, v11
        s_nop 1
        v_cvt_i32_f32 v13, v13
        v_ldexp_f32 v14, v14, v13
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v15, 1.0, v14
        v_rcp_f32 v16, v15
        s_nop 1
        v_fma_f32 v8, -v15, v16, 1.0
        v_fma_f32 v79, v8, v16, v16
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v8, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v14
        s_wait_alu 0xfffd
        v_cndmask_b32 v79, v79, v8, vcc_lo
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v8, 0x80000000, v83
        v_mov_b32 v9, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v8
        s_wait_alu 0xfffd
        v_cndmask_b32 v8, v8, v9, vcc_lo
        v_mov_b32 v9, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v8
        s_wait_alu 0xfffd
        v_cndmask_b32 v8, v8, v9, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v9, 0xfffff000, v8
        v_sub_f32 v10, v8, v9
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v11, 0x3fb8a000, v9
        v_mul_f32 v12, 0x39a3b296, v10
        v_fmac_f32 v12, 0x3fb8a000, v10
        v_fmac_f32 v12, 0x39a3b296, v9
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v13, v11
        v_sub_f32 v11, v11, v13
        v_add_f32 v11, v11, v12
        v_exp_f32 v14, v11
        s_nop 1
        v_cvt_i32_f32 v13, v13
        v_ldexp_f32 v14, v14, v13
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v15, 1.0, v14
        v_rcp_f32 v16, v15
        s_nop 1
        v_fma_f32 v8, -v15, v16, 1.0
        v_fma_f32 v83, v8, v16, v16
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v8, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v14
        s_wait_alu 0xfffd
        v_cndmask_b32 v83, v83, v8, vcc_lo
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v8, 0x80000000, v87
        v_mov_b32 v9, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v8
        s_wait_alu 0xfffd
        v_cndmask_b32 v8, v8, v9, vcc_lo
        v_mov_b32 v9, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v8
        s_wait_alu 0xfffd
        v_cndmask_b32 v8, v8, v9, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v9, 0xfffff000, v8
        v_sub_f32 v10, v8, v9
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v11, 0x3fb8a000, v9
        v_mul_f32 v12, 0x39a3b296, v10
        v_fmac_f32 v12, 0x3fb8a000, v10
        v_fmac_f32 v12, 0x39a3b296, v9
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v13, v11
        v_sub_f32 v11, v11, v13
        v_add_f32 v11, v11, v12
        v_exp_f32 v14, v11
        s_nop 1
        v_cvt_i32_f32 v13, v13
        v_ldexp_f32 v14, v14, v13
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v15, 1.0, v14
        v_rcp_f32 v16, v15
        s_nop 1
        v_fma_f32 v8, -v15, v16, 1.0
        v_fma_f32 v87, v8, v16, v16
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v8, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v14
        s_wait_alu 0xfffd
        v_cndmask_b32 v87, v87, v8, vcc_lo
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v8, 0x80000000, v91
        v_mov_b32 v9, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v8
        s_wait_alu 0xfffd
        v_cndmask_b32 v8, v8, v9, vcc_lo
        v_mov_b32 v9, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v8
        s_wait_alu 0xfffd
        v_cndmask_b32 v8, v8, v9, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v9, 0xfffff000, v8
        v_sub_f32 v10, v8, v9
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v11, 0x3fb8a000, v9
        v_mul_f32 v12, 0x39a3b296, v10
        v_fmac_f32 v12, 0x3fb8a000, v10
        v_fmac_f32 v12, 0x39a3b296, v9
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v13, v11
        v_sub_f32 v11, v11, v13
        v_add_f32 v11, v11, v12
        v_exp_f32 v14, v11
        s_nop 1
        v_cvt_i32_f32 v13, v13
        v_ldexp_f32 v14, v14, v13
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v15, 1.0, v14
        v_rcp_f32 v16, v15
        s_nop 1
        v_fma_f32 v8, -v15, v16, 1.0
        v_fma_f32 v91, v8, v16, v16
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v8, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v14
        s_wait_alu 0xfffd
        v_cndmask_b32 v91, v91, v8, vcc_lo
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v8, 0x80000000, v95
        v_mov_b32 v9, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v8
        s_wait_alu 0xfffd
        v_cndmask_b32 v8, v8, v9, vcc_lo
        v_mov_b32 v9, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v8
        s_wait_alu 0xfffd
        v_cndmask_b32 v8, v8, v9, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v9, 0xfffff000, v8
        v_sub_f32 v10, v8, v9
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v11, 0x3fb8a000, v9
        v_mul_f32 v12, 0x39a3b296, v10
        v_fmac_f32 v12, 0x3fb8a000, v10
        v_fmac_f32 v12, 0x39a3b296, v9
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v13, v11
        v_sub_f32 v11, v11, v13
        v_add_f32 v11, v11, v12
        v_exp_f32 v14, v11
        s_nop 1
        v_cvt_i32_f32 v13, v13
        v_ldexp_f32 v14, v14, v13
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v15, 1.0, v14
        v_rcp_f32 v16, v15
        s_nop 1
        v_fma_f32 v8, -v15, v16, 1.0
        v_fma_f32 v95, v8, v16, v16
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v8, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v14
        s_wait_alu 0xfffd
        v_cndmask_b32 v95, v95, v8, vcc_lo
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v8, 0x80000000, v99
        v_mov_b32 v9, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v8
        s_wait_alu 0xfffd
        v_cndmask_b32 v8, v8, v9, vcc_lo
        v_mov_b32 v9, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v8
        s_wait_alu 0xfffd
        v_cndmask_b32 v8, v8, v9, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v9, 0xfffff000, v8
        v_sub_f32 v10, v8, v9
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v11, 0x3fb8a000, v9
        v_mul_f32 v12, 0x39a3b296, v10
        v_fmac_f32 v12, 0x3fb8a000, v10
        v_fmac_f32 v12, 0x39a3b296, v9
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v13, v11
        v_sub_f32 v11, v11, v13
        v_add_f32 v11, v11, v12
        v_exp_f32 v14, v11
        s_nop 1
        v_cvt_i32_f32 v13, v13
        v_ldexp_f32 v14, v14, v13
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v15, 1.0, v14
        v_rcp_f32 v16, v15
        s_nop 1
        v_fma_f32 v8, -v15, v16, 1.0
        v_fma_f32 v99, v8, v16, v16
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v8, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v14
        s_wait_alu 0xfffd
        v_cndmask_b32 v99, v99, v8, vcc_lo
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v8, 0x80000000, v103
        v_mov_b32 v9, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v8
        s_wait_alu 0xfffd
        v_cndmask_b32 v8, v8, v9, vcc_lo
        v_mov_b32 v9, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v8
        s_wait_alu 0xfffd
        v_cndmask_b32 v8, v8, v9, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v9, 0xfffff000, v8
        v_sub_f32 v10, v8, v9
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v11, 0x3fb8a000, v9
        v_mul_f32 v12, 0x39a3b296, v10
        v_fmac_f32 v12, 0x3fb8a000, v10
        v_fmac_f32 v12, 0x39a3b296, v9
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v13, v11
        v_sub_f32 v11, v11, v13
        v_add_f32 v11, v11, v12
        v_exp_f32 v14, v11
        s_nop 1
        v_cvt_i32_f32 v13, v13
        v_ldexp_f32 v14, v14, v13
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v15, 1.0, v14
        v_rcp_f32 v16, v15
        s_nop 1
        v_fma_f32 v8, -v15, v16, 1.0
        v_fma_f32 v103, v8, v16, v16
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v8, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v14
        s_wait_alu 0xfffd
        v_cndmask_b32 v103, v103, v8, vcc_lo
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v8, 0x80000000, v107
        v_mov_b32 v9, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v8
        s_wait_alu 0xfffd
        v_cndmask_b32 v8, v8, v9, vcc_lo
        v_mov_b32 v9, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v8
        s_wait_alu 0xfffd
        v_cndmask_b32 v8, v8, v9, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v9, 0xfffff000, v8
        v_sub_f32 v10, v8, v9
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v11, 0x3fb8a000, v9
        v_mul_f32 v12, 0x39a3b296, v10
        v_fmac_f32 v12, 0x3fb8a000, v10
        v_fmac_f32 v12, 0x39a3b296, v9
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v13, v11
        v_sub_f32 v11, v11, v13
        v_add_f32 v11, v11, v12
        v_exp_f32 v14, v11
        s_nop 1
        v_cvt_i32_f32 v13, v13
        v_ldexp_f32 v14, v14, v13
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v15, 1.0, v14
        v_rcp_f32 v16, v15
        s_nop 1
        v_fma_f32 v8, -v15, v16, 1.0
        v_fma_f32 v107, v8, v16, v16
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v8, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v14
        s_wait_alu 0xfffd
        v_cndmask_b32 v107, v107, v8, vcc_lo
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v8, 0x80000000, v111
        v_mov_b32 v9, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v8
        s_wait_alu 0xfffd
        v_cndmask_b32 v8, v8, v9, vcc_lo
        v_mov_b32 v9, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v8
        s_wait_alu 0xfffd
        v_cndmask_b32 v8, v8, v9, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v9, 0xfffff000, v8
        v_sub_f32 v10, v8, v9
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v11, 0x3fb8a000, v9
        v_mul_f32 v12, 0x39a3b296, v10
        v_fmac_f32 v12, 0x3fb8a000, v10
        v_fmac_f32 v12, 0x39a3b296, v9
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v13, v11
        v_sub_f32 v11, v11, v13
        v_add_f32 v11, v11, v12
        v_exp_f32 v14, v11
        s_nop 1
        v_cvt_i32_f32 v13, v13
        v_ldexp_f32 v14, v14, v13
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v15, 1.0, v14
        v_rcp_f32 v16, v15
        s_nop 1
        v_fma_f32 v8, -v15, v16, 1.0
        v_fma_f32 v111, v8, v16, v16
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v8, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v14
        s_wait_alu 0xfffd
        v_cndmask_b32 v111, v111, v8, vcc_lo
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v8, 0x80000000, v115
        v_mov_b32 v9, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v8
        s_wait_alu 0xfffd
        v_cndmask_b32 v8, v8, v9, vcc_lo
        v_mov_b32 v9, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v8
        s_wait_alu 0xfffd
        v_cndmask_b32 v8, v8, v9, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v9, 0xfffff000, v8
        v_sub_f32 v10, v8, v9
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v11, 0x3fb8a000, v9
        v_mul_f32 v12, 0x39a3b296, v10
        v_fmac_f32 v12, 0x3fb8a000, v10
        v_fmac_f32 v12, 0x39a3b296, v9
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v13, v11
        v_sub_f32 v11, v11, v13
        v_add_f32 v11, v11, v12
        v_exp_f32 v14, v11
        s_nop 1
        v_cvt_i32_f32 v13, v13
        v_ldexp_f32 v14, v14, v13
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v15, 1.0, v14
        v_rcp_f32 v16, v15
        s_nop 1
        v_fma_f32 v8, -v15, v16, 1.0
        v_fma_f32 v115, v8, v16, v16
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v8, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v14
        s_wait_alu 0xfffd
        v_cndmask_b32 v115, v115, v8, vcc_lo
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v8, 0x80000000, v119
        v_mov_b32 v9, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v8
        s_wait_alu 0xfffd
        v_cndmask_b32 v8, v8, v9, vcc_lo
        v_mov_b32 v9, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v8
        s_wait_alu 0xfffd
        v_cndmask_b32 v8, v8, v9, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v9, 0xfffff000, v8
        v_sub_f32 v10, v8, v9
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v11, 0x3fb8a000, v9
        v_mul_f32 v12, 0x39a3b296, v10
        v_fmac_f32 v12, 0x3fb8a000, v10
        v_fmac_f32 v12, 0x39a3b296, v9
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v13, v11
        v_sub_f32 v11, v11, v13
        v_add_f32 v11, v11, v12
        v_exp_f32 v14, v11
        s_nop 1
        v_cvt_i32_f32 v13, v13
        v_ldexp_f32 v14, v14, v13
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v15, 1.0, v14
        v_rcp_f32 v16, v15
        s_nop 1
        v_fma_f32 v8, -v15, v16, 1.0
        v_fma_f32 v119, v8, v16, v16
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v8, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v14
        s_wait_alu 0xfffd
        v_cndmask_b32 v119, v119, v8, vcc_lo
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v8, 0x80000000, v123
        v_mov_b32 v9, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v8
        s_wait_alu 0xfffd
        v_cndmask_b32 v8, v8, v9, vcc_lo
        v_mov_b32 v9, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v8
        s_wait_alu 0xfffd
        v_cndmask_b32 v8, v8, v9, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v9, 0xfffff000, v8
        v_sub_f32 v10, v8, v9
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v11, 0x3fb8a000, v9
        v_mul_f32 v12, 0x39a3b296, v10
        v_fmac_f32 v12, 0x3fb8a000, v10
        v_fmac_f32 v12, 0x39a3b296, v9
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v13, v11
        v_sub_f32 v11, v11, v13
        v_add_f32 v11, v11, v12
        v_exp_f32 v14, v11
        s_nop 1
        v_cvt_i32_f32 v13, v13
        v_ldexp_f32 v14, v14, v13
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v15, 1.0, v14
        v_rcp_f32 v16, v15
        s_nop 1
        v_fma_f32 v8, -v15, v16, 1.0
        v_fma_f32 v123, v8, v16, v16
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v8, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v14
        s_wait_alu 0xfffd
        v_cndmask_b32 v123, v123, v8, vcc_lo
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v8, 0x80000000, v127
        v_mov_b32 v9, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v8
        s_wait_alu 0xfffd
        v_cndmask_b32 v8, v8, v9, vcc_lo
        v_mov_b32 v9, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v8
        s_wait_alu 0xfffd
        v_cndmask_b32 v8, v8, v9, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v9, 0xfffff000, v8
        v_sub_f32 v10, v8, v9
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v11, 0x3fb8a000, v9
        v_mul_f32 v12, 0x39a3b296, v10
        v_fmac_f32 v12, 0x3fb8a000, v10
        v_fmac_f32 v12, 0x39a3b296, v9
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v13, v11
        v_sub_f32 v11, v11, v13
        v_add_f32 v11, v11, v12
        v_exp_f32 v14, v11
        s_nop 1
        v_cvt_i32_f32 v13, v13
        v_ldexp_f32 v14, v14, v13
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v15, 1.0, v14
        v_rcp_f32 v16, v15
        s_nop 1
        v_fma_f32 v8, -v15, v16, 1.0
        v_fma_f32 v127, v8, v16, v16
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v8, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v14
        s_wait_alu 0xfffd
        v_cndmask_b32 v127, v127, v8, vcc_lo
        s_branch .Lafter_next
.Lafter_sum:
        // the tensor's address in the block, moved as dst has moved to this batch, then to the tile's first channel
        s_load_dwordx2 s[56:57], s[0:1], 0xa8
        s_load_dwordx2 s[44:45], s[0:1], 0x0
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        s_sub_u32 s44, s4, s44
        s_wait_alu 0xfffe
        s_add_u32 s56, s56, s44
        s_addc_u32 s57, s57, 0
        s_mul_i32 s44, s95, s101
        s_wait_alu 0xfffe
        s_lshl_b32 s44, s44, 2
        s_wait_alu 0xfffe
        s_add_u32 s56, s56, s44
        s_addc_u32 s57, s57, 0
        s_lshl_b32 s45, s101, 2
        s_sub_u32 s46, s100, s95
        s_mov_b32 s47, exec_lo
        // four channels at a time: a real channel's two pixels (the second under its mask), then the sums
        s_wait_alu 0xfffe
        s_cmp_le_u32 s46, 0
        s_cbranch_scc1 .Lafter_sum_loaded_0
        global_load_dword v8, v2, s[56:57]
        s_and_b32 exec_lo, s47, s94
        global_load_dword v9, v2, s[56:57] offset:4
        s_mov_b32 exec_lo, s47
        s_add_u32 s56, s56, s45
        s_addc_u32 s57, s57, 0
        s_cmp_le_u32 s46, 1
        s_cbranch_scc1 .Lafter_sum_loaded_0
        global_load_dword v10, v2, s[56:57]
        s_and_b32 exec_lo, s47, s94
        global_load_dword v11, v2, s[56:57] offset:4
        s_mov_b32 exec_lo, s47
        s_wait_alu 0xfffe
        s_add_u32 s56, s56, s45
        s_addc_u32 s57, s57, 0
        s_cmp_le_u32 s46, 2
        s_cbranch_scc1 .Lafter_sum_loaded_0
        global_load_dword v12, v2, s[56:57]
        s_and_b32 exec_lo, s47, s94
        global_load_dword v13, v2, s[56:57] offset:4
        s_mov_b32 exec_lo, s47
        s_wait_alu 0xfffe
        s_add_u32 s56, s56, s45
        s_addc_u32 s57, s57, 0
        s_cmp_le_u32 s46, 3
        s_cbranch_scc1 .Lafter_sum_loaded_0
        global_load_dword v14, v2, s[56:57]
        s_and_b32 exec_lo, s47, s94
        global_load_dword v15, v2, s[56:57] offset:4
        s_mov_b32 exec_lo, s47
        s_wait_alu 0xfffe
        s_add_u32 s56, s56, s45
        s_addc_u32 s57, s57, 0
.Lafter_sum_loaded_0:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_add_f32 v67, v67, v8
        v_add_f32 v71, v71, v9
        v_add_f32 v75, v75, v10
        v_add_f32 v79, v79, v11
        v_add_f32 v83, v83, v12
        v_add_f32 v87, v87, v13
        v_add_f32 v91, v91, v14
        v_add_f32 v95, v95, v15
        s_cmp_le_u32 s46, 4
        s_cbranch_scc1 .Lafter_sum_loaded_1
        global_load_dword v8, v2, s[56:57]
        s_and_b32 exec_lo, s47, s94
        global_load_dword v9, v2, s[56:57] offset:4
        s_mov_b32 exec_lo, s47
        s_wait_alu 0xfffe
        s_add_u32 s56, s56, s45
        s_addc_u32 s57, s57, 0
        s_cmp_le_u32 s46, 5
        s_cbranch_scc1 .Lafter_sum_loaded_1
        global_load_dword v10, v2, s[56:57]
        s_and_b32 exec_lo, s47, s94
        global_load_dword v11, v2, s[56:57] offset:4
        s_mov_b32 exec_lo, s47
        s_wait_alu 0xfffe
        s_add_u32 s56, s56, s45
        s_addc_u32 s57, s57, 0
        s_cmp_le_u32 s46, 6
        s_cbranch_scc1 .Lafter_sum_loaded_1
        global_load_dword v12, v2, s[56:57]
        s_and_b32 exec_lo, s47, s94
        global_load_dword v13, v2, s[56:57] offset:4
        s_mov_b32 exec_lo, s47
        s_wait_alu 0xfffe
        s_add_u32 s56, s56, s45
        s_addc_u32 s57, s57, 0
        s_cmp_le_u32 s46, 7
        s_cbranch_scc1 .Lafter_sum_loaded_1
        global_load_dword v14, v2, s[56:57]
        s_and_b32 exec_lo, s47, s94
        global_load_dword v15, v2, s[56:57] offset:4
        s_mov_b32 exec_lo, s47
        s_wait_alu 0xfffe
        s_add_u32 s56, s56, s45
        s_addc_u32 s57, s57, 0
.Lafter_sum_loaded_1:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_add_f32 v99, v99, v8
        v_add_f32 v103, v103, v9
        v_add_f32 v107, v107, v10
        v_add_f32 v111, v111, v11
        v_add_f32 v115, v115, v12
        v_add_f32 v119, v119, v13
        v_add_f32 v123, v123, v14
        v_add_f32 v127, v127, v15
        s_branch .Lafter_next
.Lafter_sum_right:
        // the tensor's address in the block, moved as dst has moved to this batch, then to the tile's first channel
        s_load_dwordx2 s[56:57], s[0:1], 0xa8
        s_load_dwordx2 s[44:45], s[0:1], 0x0
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        s_sub_u32 s44, s4, s44
        s_wait_alu 0xfffe
        s_add_u32 s56, s56, s44
        s_addc_u32 s57, s57, 0
        s_mul_i32 s44, s95, s101
        s_wait_alu 0xfffe
        s_lshl_b32 s44, s44, 2
        s_wait_alu 0xfffe
        s_add_u32 s56, s56, s44
        s_addc_u32 s57, s57, 0
        s_lshl_b32 s45, s101, 2
        s_sub_u32 s46, s100, s95
        s_mov_b32 s47, exec_lo
        // four channels at a time: a real channel's two pixels (the second under its mask), then the sums
        s_wait_alu 0xfffe
        s_cmp_le_u32 s46, 0
        s_cbranch_scc1 .Lafter_sum_right_loaded_0
        global_load_dword v8, v2, s[56:57]
        s_and_b32 exec_lo, s47, s94
        global_load_dword v9, v2, s[56:57] offset:4
        s_mov_b32 exec_lo, s47
        s_add_u32 s56, s56, s45
        s_addc_u32 s57, s57, 0
        s_cmp_le_u32 s46, 1
        s_cbranch_scc1 .Lafter_sum_right_loaded_0
        global_load_dword v10, v2, s[56:57]
        s_and_b32 exec_lo, s47, s94
        global_load_dword v11, v2, s[56:57] offset:4
        s_mov_b32 exec_lo, s47
        s_wait_alu 0xfffe
        s_add_u32 s56, s56, s45
        s_addc_u32 s57, s57, 0
        s_cmp_le_u32 s46, 2
        s_cbranch_scc1 .Lafter_sum_right_loaded_0
        global_load_dword v12, v2, s[56:57]
        s_and_b32 exec_lo, s47, s94
        global_load_dword v13, v2, s[56:57] offset:4
        s_mov_b32 exec_lo, s47
        s_wait_alu 0xfffe
        s_add_u32 s56, s56, s45
        s_addc_u32 s57, s57, 0
        s_cmp_le_u32 s46, 3
        s_cbranch_scc1 .Lafter_sum_right_loaded_0
        global_load_dword v14, v2, s[56:57]
        s_and_b32 exec_lo, s47, s94
        global_load_dword v15, v2, s[56:57] offset:4
        s_mov_b32 exec_lo, s47
        s_wait_alu 0xfffe
        s_add_u32 s56, s56, s45
        s_addc_u32 s57, s57, 0
.Lafter_sum_right_loaded_0:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_add_f32 v67, v8, v67
        v_add_f32 v71, v9, v71
        v_add_f32 v75, v10, v75
        v_add_f32 v79, v11, v79
        v_add_f32 v83, v12, v83
        v_add_f32 v87, v13, v87
        v_add_f32 v91, v14, v91
        v_add_f32 v95, v15, v95
        s_cmp_le_u32 s46, 4
        s_cbranch_scc1 .Lafter_sum_right_loaded_1
        global_load_dword v8, v2, s[56:57]
        s_and_b32 exec_lo, s47, s94
        global_load_dword v9, v2, s[56:57] offset:4
        s_mov_b32 exec_lo, s47
        s_wait_alu 0xfffe
        s_add_u32 s56, s56, s45
        s_addc_u32 s57, s57, 0
        s_cmp_le_u32 s46, 5
        s_cbranch_scc1 .Lafter_sum_right_loaded_1
        global_load_dword v10, v2, s[56:57]
        s_and_b32 exec_lo, s47, s94
        global_load_dword v11, v2, s[56:57] offset:4
        s_mov_b32 exec_lo, s47
        s_wait_alu 0xfffe
        s_add_u32 s56, s56, s45
        s_addc_u32 s57, s57, 0
        s_cmp_le_u32 s46, 6
        s_cbranch_scc1 .Lafter_sum_right_loaded_1
        global_load_dword v12, v2, s[56:57]
        s_and_b32 exec_lo, s47, s94
        global_load_dword v13, v2, s[56:57] offset:4
        s_mov_b32 exec_lo, s47
        s_wait_alu 0xfffe
        s_add_u32 s56, s56, s45
        s_addc_u32 s57, s57, 0
        s_cmp_le_u32 s46, 7
        s_cbranch_scc1 .Lafter_sum_right_loaded_1
        global_load_dword v14, v2, s[56:57]
        s_and_b32 exec_lo, s47, s94
        global_load_dword v15, v2, s[56:57] offset:4
        s_mov_b32 exec_lo, s47
        s_wait_alu 0xfffe
        s_add_u32 s56, s56, s45
        s_addc_u32 s57, s57, 0
.Lafter_sum_right_loaded_1:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_add_f32 v99, v8, v99
        v_add_f32 v103, v9, v103
        v_add_f32 v107, v10, v107
        v_add_f32 v111, v11, v111
        v_add_f32 v115, v12, v115
        v_add_f32 v119, v13, v119
        v_add_f32 v123, v14, v123
        v_add_f32 v127, v15, v127
        s_branch .Lafter_next
.Lafter_hardswish:
        v_mov_b32 v9, v67
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v9, s53, v9
        v_add_f32 v9, s54, v9
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v9
        s_wait_alu 0xfffd
        v_cndmask_b32 v9, 1.0, v9, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v9
        s_wait_alu 0xfffd
        v_cndmask_b32 v9, 0, v9, vcc_lo
        v_mul_f32 v67, v67, v9
        v_mov_b32 v9, v71
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v9, s53, v9
        v_add_f32 v9, s54, v9
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v9
        s_wait_alu 0xfffd
        v_cndmask_b32 v9, 1.0, v9, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v9
        s_wait_alu 0xfffd
        v_cndmask_b32 v9, 0, v9, vcc_lo
        v_mul_f32 v71, v71, v9
        v_mov_b32 v9, v75
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v9, s53, v9
        v_add_f32 v9, s54, v9
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v9
        s_wait_alu 0xfffd
        v_cndmask_b32 v9, 1.0, v9, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v9
        s_wait_alu 0xfffd
        v_cndmask_b32 v9, 0, v9, vcc_lo
        v_mul_f32 v75, v75, v9
        v_mov_b32 v9, v79
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v9, s53, v9
        v_add_f32 v9, s54, v9
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v9
        s_wait_alu 0xfffd
        v_cndmask_b32 v9, 1.0, v9, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v9
        s_wait_alu 0xfffd
        v_cndmask_b32 v9, 0, v9, vcc_lo
        v_mul_f32 v79, v79, v9
        v_mov_b32 v9, v83
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v9, s53, v9
        v_add_f32 v9, s54, v9
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v9
        s_wait_alu 0xfffd
        v_cndmask_b32 v9, 1.0, v9, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v9
        s_wait_alu 0xfffd
        v_cndmask_b32 v9, 0, v9, vcc_lo
        v_mul_f32 v83, v83, v9
        v_mov_b32 v9, v87
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v9, s53, v9
        v_add_f32 v9, s54, v9
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v9
        s_wait_alu 0xfffd
        v_cndmask_b32 v9, 1.0, v9, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v9
        s_wait_alu 0xfffd
        v_cndmask_b32 v9, 0, v9, vcc_lo
        v_mul_f32 v87, v87, v9
        v_mov_b32 v9, v91
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v9, s53, v9
        v_add_f32 v9, s54, v9
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v9
        s_wait_alu 0xfffd
        v_cndmask_b32 v9, 1.0, v9, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v9
        s_wait_alu 0xfffd
        v_cndmask_b32 v9, 0, v9, vcc_lo
        v_mul_f32 v91, v91, v9
        v_mov_b32 v9, v95
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v9, s53, v9
        v_add_f32 v9, s54, v9
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v9
        s_wait_alu 0xfffd
        v_cndmask_b32 v9, 1.0, v9, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v9
        s_wait_alu 0xfffd
        v_cndmask_b32 v9, 0, v9, vcc_lo
        v_mul_f32 v95, v95, v9
        v_mov_b32 v9, v99
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v9, s53, v9
        v_add_f32 v9, s54, v9
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v9
        s_wait_alu 0xfffd
        v_cndmask_b32 v9, 1.0, v9, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v9
        s_wait_alu 0xfffd
        v_cndmask_b32 v9, 0, v9, vcc_lo
        v_mul_f32 v99, v99, v9
        v_mov_b32 v9, v103
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v9, s53, v9
        v_add_f32 v9, s54, v9
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v9
        s_wait_alu 0xfffd
        v_cndmask_b32 v9, 1.0, v9, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v9
        s_wait_alu 0xfffd
        v_cndmask_b32 v9, 0, v9, vcc_lo
        v_mul_f32 v103, v103, v9
        v_mov_b32 v9, v107
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v9, s53, v9
        v_add_f32 v9, s54, v9
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v9
        s_wait_alu 0xfffd
        v_cndmask_b32 v9, 1.0, v9, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v9
        s_wait_alu 0xfffd
        v_cndmask_b32 v9, 0, v9, vcc_lo
        v_mul_f32 v107, v107, v9
        v_mov_b32 v9, v111
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v9, s53, v9
        v_add_f32 v9, s54, v9
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v9
        s_wait_alu 0xfffd
        v_cndmask_b32 v9, 1.0, v9, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v9
        s_wait_alu 0xfffd
        v_cndmask_b32 v9, 0, v9, vcc_lo
        v_mul_f32 v111, v111, v9
        v_mov_b32 v9, v115
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v9, s53, v9
        v_add_f32 v9, s54, v9
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v9
        s_wait_alu 0xfffd
        v_cndmask_b32 v9, 1.0, v9, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v9
        s_wait_alu 0xfffd
        v_cndmask_b32 v9, 0, v9, vcc_lo
        v_mul_f32 v115, v115, v9
        v_mov_b32 v9, v119
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v9, s53, v9
        v_add_f32 v9, s54, v9
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v9
        s_wait_alu 0xfffd
        v_cndmask_b32 v9, 1.0, v9, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v9
        s_wait_alu 0xfffd
        v_cndmask_b32 v9, 0, v9, vcc_lo
        v_mul_f32 v119, v119, v9
        v_mov_b32 v9, v123
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v9, s53, v9
        v_add_f32 v9, s54, v9
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v9
        s_wait_alu 0xfffd
        v_cndmask_b32 v9, 1.0, v9, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v9
        s_wait_alu 0xfffd
        v_cndmask_b32 v9, 0, v9, vcc_lo
        v_mul_f32 v123, v123, v9
        v_mov_b32 v9, v127
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v9, s53, v9
        v_add_f32 v9, s54, v9
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v9
        s_wait_alu 0xfffd
        v_cndmask_b32 v9, 1.0, v9, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v9
        s_wait_alu 0xfffd
        v_cndmask_b32 v9, 0, v9, vcc_lo
        v_mul_f32 v127, v127, v9
        s_branch .Lafter_next
.Lafter_hardswish_swapped:
        v_mov_b32 v9, v67
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v9, s53, v9
        v_add_f32 v9, s54, v9
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v9
        s_wait_alu 0xfffd
        v_cndmask_b32 v9, 1.0, v9, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v9
        s_wait_alu 0xfffd
        v_cndmask_b32 v9, 0, v9, vcc_lo
        v_mul_f32 v67, v9, v67
        v_mov_b32 v9, v71
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v9, s53, v9
        v_add_f32 v9, s54, v9
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v9
        s_wait_alu 0xfffd
        v_cndmask_b32 v9, 1.0, v9, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v9
        s_wait_alu 0xfffd
        v_cndmask_b32 v9, 0, v9, vcc_lo
        v_mul_f32 v71, v9, v71
        v_mov_b32 v9, v75
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v9, s53, v9
        v_add_f32 v9, s54, v9
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v9
        s_wait_alu 0xfffd
        v_cndmask_b32 v9, 1.0, v9, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v9
        s_wait_alu 0xfffd
        v_cndmask_b32 v9, 0, v9, vcc_lo
        v_mul_f32 v75, v9, v75
        v_mov_b32 v9, v79
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v9, s53, v9
        v_add_f32 v9, s54, v9
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v9
        s_wait_alu 0xfffd
        v_cndmask_b32 v9, 1.0, v9, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v9
        s_wait_alu 0xfffd
        v_cndmask_b32 v9, 0, v9, vcc_lo
        v_mul_f32 v79, v9, v79
        v_mov_b32 v9, v83
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v9, s53, v9
        v_add_f32 v9, s54, v9
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v9
        s_wait_alu 0xfffd
        v_cndmask_b32 v9, 1.0, v9, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v9
        s_wait_alu 0xfffd
        v_cndmask_b32 v9, 0, v9, vcc_lo
        v_mul_f32 v83, v9, v83
        v_mov_b32 v9, v87
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v9, s53, v9
        v_add_f32 v9, s54, v9
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v9
        s_wait_alu 0xfffd
        v_cndmask_b32 v9, 1.0, v9, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v9
        s_wait_alu 0xfffd
        v_cndmask_b32 v9, 0, v9, vcc_lo
        v_mul_f32 v87, v9, v87
        v_mov_b32 v9, v91
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v9, s53, v9
        v_add_f32 v9, s54, v9
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v9
        s_wait_alu 0xfffd
        v_cndmask_b32 v9, 1.0, v9, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v9
        s_wait_alu 0xfffd
        v_cndmask_b32 v9, 0, v9, vcc_lo
        v_mul_f32 v91, v9, v91
        v_mov_b32 v9, v95
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v9, s53, v9
        v_add_f32 v9, s54, v9
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v9
        s_wait_alu 0xfffd
        v_cndmask_b32 v9, 1.0, v9, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v9
        s_wait_alu 0xfffd
        v_cndmask_b32 v9, 0, v9, vcc_lo
        v_mul_f32 v95, v9, v95
        v_mov_b32 v9, v99
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v9, s53, v9
        v_add_f32 v9, s54, v9
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v9
        s_wait_alu 0xfffd
        v_cndmask_b32 v9, 1.0, v9, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v9
        s_wait_alu 0xfffd
        v_cndmask_b32 v9, 0, v9, vcc_lo
        v_mul_f32 v99, v9, v99
        v_mov_b32 v9, v103
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v9, s53, v9
        v_add_f32 v9, s54, v9
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v9
        s_wait_alu 0xfffd
        v_cndmask_b32 v9, 1.0, v9, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v9
        s_wait_alu 0xfffd
        v_cndmask_b32 v9, 0, v9, vcc_lo
        v_mul_f32 v103, v9, v103
        v_mov_b32 v9, v107
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v9, s53, v9
        v_add_f32 v9, s54, v9
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v9
        s_wait_alu 0xfffd
        v_cndmask_b32 v9, 1.0, v9, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v9
        s_wait_alu 0xfffd
        v_cndmask_b32 v9, 0, v9, vcc_lo
        v_mul_f32 v107, v9, v107
        v_mov_b32 v9, v111
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v9, s53, v9
        v_add_f32 v9, s54, v9
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v9
        s_wait_alu 0xfffd
        v_cndmask_b32 v9, 1.0, v9, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v9
        s_wait_alu 0xfffd
        v_cndmask_b32 v9, 0, v9, vcc_lo
        v_mul_f32 v111, v9, v111
        v_mov_b32 v9, v115
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v9, s53, v9
        v_add_f32 v9, s54, v9
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v9
        s_wait_alu 0xfffd
        v_cndmask_b32 v9, 1.0, v9, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v9
        s_wait_alu 0xfffd
        v_cndmask_b32 v9, 0, v9, vcc_lo
        v_mul_f32 v115, v9, v115
        v_mov_b32 v9, v119
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v9, s53, v9
        v_add_f32 v9, s54, v9
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v9
        s_wait_alu 0xfffd
        v_cndmask_b32 v9, 1.0, v9, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v9
        s_wait_alu 0xfffd
        v_cndmask_b32 v9, 0, v9, vcc_lo
        v_mul_f32 v119, v9, v119
        v_mov_b32 v9, v123
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v9, s53, v9
        v_add_f32 v9, s54, v9
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v9
        s_wait_alu 0xfffd
        v_cndmask_b32 v9, 1.0, v9, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v9
        s_wait_alu 0xfffd
        v_cndmask_b32 v9, 0, v9, vcc_lo
        v_mul_f32 v123, v9, v123
        v_mov_b32 v9, v127
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v9, s53, v9
        v_add_f32 v9, s54, v9
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v9
        s_wait_alu 0xfffd
        v_cndmask_b32 v9, 1.0, v9, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v9
        s_wait_alu 0xfffd
        v_cndmask_b32 v9, 0, v9, vcc_lo
        v_mul_f32 v127, v9, v127
.Lafter_next:
        s_lshr_b32 s52, s52, 5
        s_wait_alu 0xfffe
        s_cmp_lg_u32 s52, 0
        s_cbranch_scc1 .Lafter_operation
.Lafter_done:
        // the SiLU epilogue: x * sigmoid(x), the chain's Sigmoid and Mul on the same value
        s_bitcmp1_b32 s2, 4
        s_cbranch_scc0 .Lstore
        s_bitcmp1_b32 s2, 5
        s_cselect_b32 s99, -1, 0
        v_mov_b32 v17, v67
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v8, 0x80000000, v17
        v_mov_b32 v9, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v8
        s_wait_alu 0xfffd
        v_cndmask_b32 v8, v8, v9, vcc_lo
        v_mov_b32 v9, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v8
        s_wait_alu 0xfffd
        v_cndmask_b32 v8, v8, v9, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v9, 0xfffff000, v8
        v_sub_f32 v10, v8, v9
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v11, 0x3fb8a000, v9
        v_mul_f32 v12, 0x39a3b296, v10
        v_fmac_f32 v12, 0x3fb8a000, v10
        v_fmac_f32 v12, 0x39a3b296, v9
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v13, v11
        v_sub_f32 v11, v11, v13
        v_add_f32 v11, v11, v12
        v_exp_f32 v14, v11
        s_nop 1
        v_cvt_i32_f32 v13, v13
        v_ldexp_f32 v14, v14, v13
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v15, 1.0, v14
        v_rcp_f32 v16, v15
        s_nop 1
        v_fma_f32 v8, -v15, v16, 1.0
        v_fma_f32 v17, v8, v16, v16
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v8, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v14
        s_wait_alu 0xfffd
        v_cndmask_b32 v17, v17, v8, vcc_lo
        v_cndmask_b32 v8, v67, v17, s99
        v_cndmask_b32 v9, v17, v67, s99
        v_mul_f32 v67, v8, v9
        v_mov_b32 v17, v71
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v8, 0x80000000, v17
        v_mov_b32 v9, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v8
        s_wait_alu 0xfffd
        v_cndmask_b32 v8, v8, v9, vcc_lo
        v_mov_b32 v9, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v8
        s_wait_alu 0xfffd
        v_cndmask_b32 v8, v8, v9, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v9, 0xfffff000, v8
        v_sub_f32 v10, v8, v9
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v11, 0x3fb8a000, v9
        v_mul_f32 v12, 0x39a3b296, v10
        v_fmac_f32 v12, 0x3fb8a000, v10
        v_fmac_f32 v12, 0x39a3b296, v9
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v13, v11
        v_sub_f32 v11, v11, v13
        v_add_f32 v11, v11, v12
        v_exp_f32 v14, v11
        s_nop 1
        v_cvt_i32_f32 v13, v13
        v_ldexp_f32 v14, v14, v13
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v15, 1.0, v14
        v_rcp_f32 v16, v15
        s_nop 1
        v_fma_f32 v8, -v15, v16, 1.0
        v_fma_f32 v17, v8, v16, v16
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v8, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v14
        s_wait_alu 0xfffd
        v_cndmask_b32 v17, v17, v8, vcc_lo
        v_cndmask_b32 v8, v71, v17, s99
        v_cndmask_b32 v9, v17, v71, s99
        v_mul_f32 v71, v8, v9
        v_mov_b32 v17, v75
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v8, 0x80000000, v17
        v_mov_b32 v9, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v8
        s_wait_alu 0xfffd
        v_cndmask_b32 v8, v8, v9, vcc_lo
        v_mov_b32 v9, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v8
        s_wait_alu 0xfffd
        v_cndmask_b32 v8, v8, v9, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v9, 0xfffff000, v8
        v_sub_f32 v10, v8, v9
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v11, 0x3fb8a000, v9
        v_mul_f32 v12, 0x39a3b296, v10
        v_fmac_f32 v12, 0x3fb8a000, v10
        v_fmac_f32 v12, 0x39a3b296, v9
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v13, v11
        v_sub_f32 v11, v11, v13
        v_add_f32 v11, v11, v12
        v_exp_f32 v14, v11
        s_nop 1
        v_cvt_i32_f32 v13, v13
        v_ldexp_f32 v14, v14, v13
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v15, 1.0, v14
        v_rcp_f32 v16, v15
        s_nop 1
        v_fma_f32 v8, -v15, v16, 1.0
        v_fma_f32 v17, v8, v16, v16
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v8, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v14
        s_wait_alu 0xfffd
        v_cndmask_b32 v17, v17, v8, vcc_lo
        v_cndmask_b32 v8, v75, v17, s99
        v_cndmask_b32 v9, v17, v75, s99
        v_mul_f32 v75, v8, v9
        v_mov_b32 v17, v79
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v8, 0x80000000, v17
        v_mov_b32 v9, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v8
        s_wait_alu 0xfffd
        v_cndmask_b32 v8, v8, v9, vcc_lo
        v_mov_b32 v9, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v8
        s_wait_alu 0xfffd
        v_cndmask_b32 v8, v8, v9, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v9, 0xfffff000, v8
        v_sub_f32 v10, v8, v9
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v11, 0x3fb8a000, v9
        v_mul_f32 v12, 0x39a3b296, v10
        v_fmac_f32 v12, 0x3fb8a000, v10
        v_fmac_f32 v12, 0x39a3b296, v9
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v13, v11
        v_sub_f32 v11, v11, v13
        v_add_f32 v11, v11, v12
        v_exp_f32 v14, v11
        s_nop 1
        v_cvt_i32_f32 v13, v13
        v_ldexp_f32 v14, v14, v13
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v15, 1.0, v14
        v_rcp_f32 v16, v15
        s_nop 1
        v_fma_f32 v8, -v15, v16, 1.0
        v_fma_f32 v17, v8, v16, v16
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v8, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v14
        s_wait_alu 0xfffd
        v_cndmask_b32 v17, v17, v8, vcc_lo
        v_cndmask_b32 v8, v79, v17, s99
        v_cndmask_b32 v9, v17, v79, s99
        v_mul_f32 v79, v8, v9
        v_mov_b32 v17, v83
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v8, 0x80000000, v17
        v_mov_b32 v9, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v8
        s_wait_alu 0xfffd
        v_cndmask_b32 v8, v8, v9, vcc_lo
        v_mov_b32 v9, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v8
        s_wait_alu 0xfffd
        v_cndmask_b32 v8, v8, v9, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v9, 0xfffff000, v8
        v_sub_f32 v10, v8, v9
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v11, 0x3fb8a000, v9
        v_mul_f32 v12, 0x39a3b296, v10
        v_fmac_f32 v12, 0x3fb8a000, v10
        v_fmac_f32 v12, 0x39a3b296, v9
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v13, v11
        v_sub_f32 v11, v11, v13
        v_add_f32 v11, v11, v12
        v_exp_f32 v14, v11
        s_nop 1
        v_cvt_i32_f32 v13, v13
        v_ldexp_f32 v14, v14, v13
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v15, 1.0, v14
        v_rcp_f32 v16, v15
        s_nop 1
        v_fma_f32 v8, -v15, v16, 1.0
        v_fma_f32 v17, v8, v16, v16
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v8, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v14
        s_wait_alu 0xfffd
        v_cndmask_b32 v17, v17, v8, vcc_lo
        v_cndmask_b32 v8, v83, v17, s99
        v_cndmask_b32 v9, v17, v83, s99
        v_mul_f32 v83, v8, v9
        v_mov_b32 v17, v87
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v8, 0x80000000, v17
        v_mov_b32 v9, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v8
        s_wait_alu 0xfffd
        v_cndmask_b32 v8, v8, v9, vcc_lo
        v_mov_b32 v9, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v8
        s_wait_alu 0xfffd
        v_cndmask_b32 v8, v8, v9, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v9, 0xfffff000, v8
        v_sub_f32 v10, v8, v9
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v11, 0x3fb8a000, v9
        v_mul_f32 v12, 0x39a3b296, v10
        v_fmac_f32 v12, 0x3fb8a000, v10
        v_fmac_f32 v12, 0x39a3b296, v9
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v13, v11
        v_sub_f32 v11, v11, v13
        v_add_f32 v11, v11, v12
        v_exp_f32 v14, v11
        s_nop 1
        v_cvt_i32_f32 v13, v13
        v_ldexp_f32 v14, v14, v13
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v15, 1.0, v14
        v_rcp_f32 v16, v15
        s_nop 1
        v_fma_f32 v8, -v15, v16, 1.0
        v_fma_f32 v17, v8, v16, v16
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v8, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v14
        s_wait_alu 0xfffd
        v_cndmask_b32 v17, v17, v8, vcc_lo
        v_cndmask_b32 v8, v87, v17, s99
        v_cndmask_b32 v9, v17, v87, s99
        v_mul_f32 v87, v8, v9
        v_mov_b32 v17, v91
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v8, 0x80000000, v17
        v_mov_b32 v9, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v8
        s_wait_alu 0xfffd
        v_cndmask_b32 v8, v8, v9, vcc_lo
        v_mov_b32 v9, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v8
        s_wait_alu 0xfffd
        v_cndmask_b32 v8, v8, v9, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v9, 0xfffff000, v8
        v_sub_f32 v10, v8, v9
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v11, 0x3fb8a000, v9
        v_mul_f32 v12, 0x39a3b296, v10
        v_fmac_f32 v12, 0x3fb8a000, v10
        v_fmac_f32 v12, 0x39a3b296, v9
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v13, v11
        v_sub_f32 v11, v11, v13
        v_add_f32 v11, v11, v12
        v_exp_f32 v14, v11
        s_nop 1
        v_cvt_i32_f32 v13, v13
        v_ldexp_f32 v14, v14, v13
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v15, 1.0, v14
        v_rcp_f32 v16, v15
        s_nop 1
        v_fma_f32 v8, -v15, v16, 1.0
        v_fma_f32 v17, v8, v16, v16
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v8, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v14
        s_wait_alu 0xfffd
        v_cndmask_b32 v17, v17, v8, vcc_lo
        v_cndmask_b32 v8, v91, v17, s99
        v_cndmask_b32 v9, v17, v91, s99
        v_mul_f32 v91, v8, v9
        v_mov_b32 v17, v95
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v8, 0x80000000, v17
        v_mov_b32 v9, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v8
        s_wait_alu 0xfffd
        v_cndmask_b32 v8, v8, v9, vcc_lo
        v_mov_b32 v9, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v8
        s_wait_alu 0xfffd
        v_cndmask_b32 v8, v8, v9, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v9, 0xfffff000, v8
        v_sub_f32 v10, v8, v9
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v11, 0x3fb8a000, v9
        v_mul_f32 v12, 0x39a3b296, v10
        v_fmac_f32 v12, 0x3fb8a000, v10
        v_fmac_f32 v12, 0x39a3b296, v9
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v13, v11
        v_sub_f32 v11, v11, v13
        v_add_f32 v11, v11, v12
        v_exp_f32 v14, v11
        s_nop 1
        v_cvt_i32_f32 v13, v13
        v_ldexp_f32 v14, v14, v13
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v15, 1.0, v14
        v_rcp_f32 v16, v15
        s_nop 1
        v_fma_f32 v8, -v15, v16, 1.0
        v_fma_f32 v17, v8, v16, v16
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v8, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v14
        s_wait_alu 0xfffd
        v_cndmask_b32 v17, v17, v8, vcc_lo
        v_cndmask_b32 v8, v95, v17, s99
        v_cndmask_b32 v9, v17, v95, s99
        v_mul_f32 v95, v8, v9
        v_mov_b32 v17, v99
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v8, 0x80000000, v17
        v_mov_b32 v9, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v8
        s_wait_alu 0xfffd
        v_cndmask_b32 v8, v8, v9, vcc_lo
        v_mov_b32 v9, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v8
        s_wait_alu 0xfffd
        v_cndmask_b32 v8, v8, v9, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v9, 0xfffff000, v8
        v_sub_f32 v10, v8, v9
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v11, 0x3fb8a000, v9
        v_mul_f32 v12, 0x39a3b296, v10
        v_fmac_f32 v12, 0x3fb8a000, v10
        v_fmac_f32 v12, 0x39a3b296, v9
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v13, v11
        v_sub_f32 v11, v11, v13
        v_add_f32 v11, v11, v12
        v_exp_f32 v14, v11
        s_nop 1
        v_cvt_i32_f32 v13, v13
        v_ldexp_f32 v14, v14, v13
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v15, 1.0, v14
        v_rcp_f32 v16, v15
        s_nop 1
        v_fma_f32 v8, -v15, v16, 1.0
        v_fma_f32 v17, v8, v16, v16
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v8, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v14
        s_wait_alu 0xfffd
        v_cndmask_b32 v17, v17, v8, vcc_lo
        v_cndmask_b32 v8, v99, v17, s99
        v_cndmask_b32 v9, v17, v99, s99
        v_mul_f32 v99, v8, v9
        v_mov_b32 v17, v103
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v8, 0x80000000, v17
        v_mov_b32 v9, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v8
        s_wait_alu 0xfffd
        v_cndmask_b32 v8, v8, v9, vcc_lo
        v_mov_b32 v9, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v8
        s_wait_alu 0xfffd
        v_cndmask_b32 v8, v8, v9, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v9, 0xfffff000, v8
        v_sub_f32 v10, v8, v9
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v11, 0x3fb8a000, v9
        v_mul_f32 v12, 0x39a3b296, v10
        v_fmac_f32 v12, 0x3fb8a000, v10
        v_fmac_f32 v12, 0x39a3b296, v9
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v13, v11
        v_sub_f32 v11, v11, v13
        v_add_f32 v11, v11, v12
        v_exp_f32 v14, v11
        s_nop 1
        v_cvt_i32_f32 v13, v13
        v_ldexp_f32 v14, v14, v13
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v15, 1.0, v14
        v_rcp_f32 v16, v15
        s_nop 1
        v_fma_f32 v8, -v15, v16, 1.0
        v_fma_f32 v17, v8, v16, v16
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v8, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v14
        s_wait_alu 0xfffd
        v_cndmask_b32 v17, v17, v8, vcc_lo
        v_cndmask_b32 v8, v103, v17, s99
        v_cndmask_b32 v9, v17, v103, s99
        v_mul_f32 v103, v8, v9
        v_mov_b32 v17, v107
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v8, 0x80000000, v17
        v_mov_b32 v9, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v8
        s_wait_alu 0xfffd
        v_cndmask_b32 v8, v8, v9, vcc_lo
        v_mov_b32 v9, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v8
        s_wait_alu 0xfffd
        v_cndmask_b32 v8, v8, v9, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v9, 0xfffff000, v8
        v_sub_f32 v10, v8, v9
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v11, 0x3fb8a000, v9
        v_mul_f32 v12, 0x39a3b296, v10
        v_fmac_f32 v12, 0x3fb8a000, v10
        v_fmac_f32 v12, 0x39a3b296, v9
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v13, v11
        v_sub_f32 v11, v11, v13
        v_add_f32 v11, v11, v12
        v_exp_f32 v14, v11
        s_nop 1
        v_cvt_i32_f32 v13, v13
        v_ldexp_f32 v14, v14, v13
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v15, 1.0, v14
        v_rcp_f32 v16, v15
        s_nop 1
        v_fma_f32 v8, -v15, v16, 1.0
        v_fma_f32 v17, v8, v16, v16
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v8, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v14
        s_wait_alu 0xfffd
        v_cndmask_b32 v17, v17, v8, vcc_lo
        v_cndmask_b32 v8, v107, v17, s99
        v_cndmask_b32 v9, v17, v107, s99
        v_mul_f32 v107, v8, v9
        v_mov_b32 v17, v111
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v8, 0x80000000, v17
        v_mov_b32 v9, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v8
        s_wait_alu 0xfffd
        v_cndmask_b32 v8, v8, v9, vcc_lo
        v_mov_b32 v9, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v8
        s_wait_alu 0xfffd
        v_cndmask_b32 v8, v8, v9, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v9, 0xfffff000, v8
        v_sub_f32 v10, v8, v9
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v11, 0x3fb8a000, v9
        v_mul_f32 v12, 0x39a3b296, v10
        v_fmac_f32 v12, 0x3fb8a000, v10
        v_fmac_f32 v12, 0x39a3b296, v9
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v13, v11
        v_sub_f32 v11, v11, v13
        v_add_f32 v11, v11, v12
        v_exp_f32 v14, v11
        s_nop 1
        v_cvt_i32_f32 v13, v13
        v_ldexp_f32 v14, v14, v13
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v15, 1.0, v14
        v_rcp_f32 v16, v15
        s_nop 1
        v_fma_f32 v8, -v15, v16, 1.0
        v_fma_f32 v17, v8, v16, v16
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v8, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v14
        s_wait_alu 0xfffd
        v_cndmask_b32 v17, v17, v8, vcc_lo
        v_cndmask_b32 v8, v111, v17, s99
        v_cndmask_b32 v9, v17, v111, s99
        v_mul_f32 v111, v8, v9
        v_mov_b32 v17, v115
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v8, 0x80000000, v17
        v_mov_b32 v9, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v8
        s_wait_alu 0xfffd
        v_cndmask_b32 v8, v8, v9, vcc_lo
        v_mov_b32 v9, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v8
        s_wait_alu 0xfffd
        v_cndmask_b32 v8, v8, v9, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v9, 0xfffff000, v8
        v_sub_f32 v10, v8, v9
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v11, 0x3fb8a000, v9
        v_mul_f32 v12, 0x39a3b296, v10
        v_fmac_f32 v12, 0x3fb8a000, v10
        v_fmac_f32 v12, 0x39a3b296, v9
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v13, v11
        v_sub_f32 v11, v11, v13
        v_add_f32 v11, v11, v12
        v_exp_f32 v14, v11
        s_nop 1
        v_cvt_i32_f32 v13, v13
        v_ldexp_f32 v14, v14, v13
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v15, 1.0, v14
        v_rcp_f32 v16, v15
        s_nop 1
        v_fma_f32 v8, -v15, v16, 1.0
        v_fma_f32 v17, v8, v16, v16
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v8, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v14
        s_wait_alu 0xfffd
        v_cndmask_b32 v17, v17, v8, vcc_lo
        v_cndmask_b32 v8, v115, v17, s99
        v_cndmask_b32 v9, v17, v115, s99
        v_mul_f32 v115, v8, v9
        v_mov_b32 v17, v119
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v8, 0x80000000, v17
        v_mov_b32 v9, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v8
        s_wait_alu 0xfffd
        v_cndmask_b32 v8, v8, v9, vcc_lo
        v_mov_b32 v9, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v8
        s_wait_alu 0xfffd
        v_cndmask_b32 v8, v8, v9, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v9, 0xfffff000, v8
        v_sub_f32 v10, v8, v9
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v11, 0x3fb8a000, v9
        v_mul_f32 v12, 0x39a3b296, v10
        v_fmac_f32 v12, 0x3fb8a000, v10
        v_fmac_f32 v12, 0x39a3b296, v9
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v13, v11
        v_sub_f32 v11, v11, v13
        v_add_f32 v11, v11, v12
        v_exp_f32 v14, v11
        s_nop 1
        v_cvt_i32_f32 v13, v13
        v_ldexp_f32 v14, v14, v13
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v15, 1.0, v14
        v_rcp_f32 v16, v15
        s_nop 1
        v_fma_f32 v8, -v15, v16, 1.0
        v_fma_f32 v17, v8, v16, v16
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v8, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v14
        s_wait_alu 0xfffd
        v_cndmask_b32 v17, v17, v8, vcc_lo
        v_cndmask_b32 v8, v119, v17, s99
        v_cndmask_b32 v9, v17, v119, s99
        v_mul_f32 v119, v8, v9
        v_mov_b32 v17, v123
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v8, 0x80000000, v17
        v_mov_b32 v9, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v8
        s_wait_alu 0xfffd
        v_cndmask_b32 v8, v8, v9, vcc_lo
        v_mov_b32 v9, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v8
        s_wait_alu 0xfffd
        v_cndmask_b32 v8, v8, v9, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v9, 0xfffff000, v8
        v_sub_f32 v10, v8, v9
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v11, 0x3fb8a000, v9
        v_mul_f32 v12, 0x39a3b296, v10
        v_fmac_f32 v12, 0x3fb8a000, v10
        v_fmac_f32 v12, 0x39a3b296, v9
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v13, v11
        v_sub_f32 v11, v11, v13
        v_add_f32 v11, v11, v12
        v_exp_f32 v14, v11
        s_nop 1
        v_cvt_i32_f32 v13, v13
        v_ldexp_f32 v14, v14, v13
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v15, 1.0, v14
        v_rcp_f32 v16, v15
        s_nop 1
        v_fma_f32 v8, -v15, v16, 1.0
        v_fma_f32 v17, v8, v16, v16
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v8, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v14
        s_wait_alu 0xfffd
        v_cndmask_b32 v17, v17, v8, vcc_lo
        v_cndmask_b32 v8, v123, v17, s99
        v_cndmask_b32 v9, v17, v123, s99
        v_mul_f32 v123, v8, v9
        v_mov_b32 v17, v127
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v8, 0x80000000, v17
        v_mov_b32 v9, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v8
        s_wait_alu 0xfffd
        v_cndmask_b32 v8, v8, v9, vcc_lo
        v_mov_b32 v9, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v8
        s_wait_alu 0xfffd
        v_cndmask_b32 v8, v8, v9, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v9, 0xfffff000, v8
        v_sub_f32 v10, v8, v9
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v11, 0x3fb8a000, v9
        v_mul_f32 v12, 0x39a3b296, v10
        v_fmac_f32 v12, 0x3fb8a000, v10
        v_fmac_f32 v12, 0x39a3b296, v9
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v13, v11
        v_sub_f32 v11, v11, v13
        v_add_f32 v11, v11, v12
        v_exp_f32 v14, v11
        s_nop 1
        v_cvt_i32_f32 v13, v13
        v_ldexp_f32 v14, v14, v13
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v15, 1.0, v14
        v_rcp_f32 v16, v15
        s_nop 1
        v_fma_f32 v8, -v15, v16, 1.0
        v_fma_f32 v17, v8, v16, v16
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v8, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v14
        s_wait_alu 0xfffd
        v_cndmask_b32 v17, v17, v8, vcc_lo
        v_cndmask_b32 v8, v127, v17, s99
        v_cndmask_b32 v9, v17, v127, s99
        v_mul_f32 v127, v8, v9
.Lstore:
        // one store a real output: dst + ((m0 + i) * P + p + j) * 4; the second pixels under their mask
        s_sub_u32 s98, s100, s95
        s_mul_i32 s96, s95, s101
        s_lshl_b32 s96, s96, 2
        s_add_u32 s4, s4, s96
        s_addc_u32 s5, s5, 0
        s_lshl_b32 s97, s101, 2
        s_mov_b32 s96, exec_lo
        s_mov_b32 s8, s4
        s_mov_b32 s9, s5
        s_and_b32 exec_lo, s96, s94
        s_cbranch_scc0 .Lstored_0
        s_wait_alu 0xfffe
        s_cmp_le_u32 s98, 0
        s_cbranch_scc1 .Lstored_0
        v_mov_b32 v8, v67
        v_mov_b32 v9, v71
        global_store_dwordx2 v2, v[8:9], s[8:9]
        s_add_u32 s8, s8, s97
        s_addc_u32 s9, s9, 0
        s_cmp_le_u32 s98, 1
        s_cbranch_scc1 .Lstored_0
        v_mov_b32 v8, v75
        v_mov_b32 v9, v79
        global_store_dwordx2 v2, v[8:9], s[8:9]
        s_add_u32 s8, s8, s97
        s_addc_u32 s9, s9, 0
        s_cmp_le_u32 s98, 2
        s_cbranch_scc1 .Lstored_0
        v_mov_b32 v8, v83
        v_mov_b32 v9, v87
        global_store_dwordx2 v2, v[8:9], s[8:9]
        s_add_u32 s8, s8, s97
        s_addc_u32 s9, s9, 0
        s_cmp_le_u32 s98, 3
        s_cbranch_scc1 .Lstored_0
        v_mov_b32 v8, v91
        v_mov_b32 v9, v95
        global_store_dwordx2 v2, v[8:9], s[8:9]
        s_add_u32 s8, s8, s97
        s_addc_u32 s9, s9, 0
        s_cmp_le_u32 s98, 4
        s_cbranch_scc1 .Lstored_0
        v_mov_b32 v8, v99
        v_mov_b32 v9, v103
        global_store_dwordx2 v2, v[8:9], s[8:9]
        s_add_u32 s8, s8, s97
        s_addc_u32 s9, s9, 0
        s_cmp_le_u32 s98, 5
        s_cbranch_scc1 .Lstored_0
        v_mov_b32 v8, v107
        v_mov_b32 v9, v111
        global_store_dwordx2 v2, v[8:9], s[8:9]
        s_add_u32 s8, s8, s97
        s_addc_u32 s9, s9, 0
        s_cmp_le_u32 s98, 6
        s_cbranch_scc1 .Lstored_0
        v_mov_b32 v8, v115
        v_mov_b32 v9, v119
        global_store_dwordx2 v2, v[8:9], s[8:9]
        s_add_u32 s8, s8, s97
        s_addc_u32 s9, s9, 0
        s_cmp_le_u32 s98, 7
        s_cbranch_scc1 .Lstored_0
        v_mov_b32 v8, v123
        v_mov_b32 v9, v127
        global_store_dwordx2 v2, v[8:9], s[8:9]
        s_add_u32 s8, s8, s97
        s_addc_u32 s9, s9, 0
.Lstored_0:
        s_mov_b32 s8, s4
        s_mov_b32 s9, s5
        s_and_not1_b32 exec_lo, s96, s94
        s_cbranch_scc0 .Ldone
        s_wait_alu 0xfffe
        s_cmp_le_u32 s98, 0
        s_cbranch_scc1 .Ldone
        global_store_dword v2, v67, s[8:9]
        s_add_u32 s8, s8, s97
        s_addc_u32 s9, s9, 0
        s_cmp_le_u32 s98, 1
        s_cbranch_scc1 .Ldone
        global_store_dword v2, v75, s[8:9]
        s_add_u32 s8, s8, s97
        s_addc_u32 s9, s9, 0
        s_cmp_le_u32 s98, 2
        s_cbranch_scc1 .Ldone
        global_store_dword v2, v83, s[8:9]
        s_add_u32 s8, s8, s97
        s_addc_u32 s9, s9, 0
        s_cmp_le_u32 s98, 3
        s_cbranch_scc1 .Ldone
        global_store_dword v2, v91, s[8:9]
        s_add_u32 s8, s8, s97
        s_addc_u32 s9, s9, 0
        s_cmp_le_u32 s98, 4
        s_cbranch_scc1 .Ldone
        global_store_dword v2, v99, s[8:9]
        s_add_u32 s8, s8, s97
        s_addc_u32 s9, s9, 0
        s_cmp_le_u32 s98, 5
        s_cbranch_scc1 .Ldone
        global_store_dword v2, v107, s[8:9]
        s_add_u32 s8, s8, s97
        s_addc_u32 s9, s9, 0
        s_cmp_le_u32 s98, 6
        s_cbranch_scc1 .Ldone
        global_store_dword v2, v115, s[8:9]
        s_add_u32 s8, s8, s97
        s_addc_u32 s9, s9, 0
        s_cmp_le_u32 s98, 7
        s_cbranch_scc1 .Ldone
        global_store_dword v2, v123, s[8:9]
        s_add_u32 s8, s8, s97
        s_addc_u32 s9, s9, 0
.Ldone:
        s_endpgm
