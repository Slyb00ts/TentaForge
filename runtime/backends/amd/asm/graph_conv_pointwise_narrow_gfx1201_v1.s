// =============================================================================
// File: graph_conv_pointwise_narrow_gfx1201_v1.s
// Description: Project-owned gfx1201 tensor-graph Conv-11, 1x1 pointwise, NCHW f32, as a wave product: a wave is four output channels by 64 pixels, two pixels and all four channels a lane, the weights of eight input channels an output channel in scalars, issued two chunks of four ahead, the input values read from the tensor three chunks ahead, no local memory; input channels ascending with one rounded product and one rounded sum a term (dual-issue pairs), then the bias and the F1 Relu select or the SiLU epilogue; single-precision denormals kept.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj graph_conv_pointwise_narrow_gfx1201_v1.s
// =============================================================================

        .text
        // the block (see graph_conv.rs)
        s_load_dwordx16 s[4:19], s[0:1], 0x0
        s_load_dwordx16 s[20:35], s[0:1], 0x40
        s_load_dwordx2 s[36:37], s[0:1], 0x80
        s_wait_kmcnt 0x0
        // the flags leave the block's words: the weights take s12 to s59 and s72 to s87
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
        s_lshl_b32 s95, s39, 2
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
        s_add_u32 s96, s105, 4
        s_cmp_lt_u32 s96, s103
        s_cbranch_scc0 .Lweights_one_first
        s_load_dwordx8 s[12:19], s[64:65], s92
        s_load_dwordx8 s[20:27], s[66:67], s92
        s_load_dwordx8 s[28:35], s[68:69], s92
        s_load_dwordx8 s[36:43], s[70:71], s92
        s_add_u32 s92, s92, 32
        s_branch .Lweights_none_first
.Lweights_one_first:
        s_load_dwordx4 s[12:15], s[64:65], s92
        s_load_dwordx4 s[20:23], s[66:67], s92
        s_load_dwordx4 s[28:31], s[68:69], s92
        s_load_dwordx4 s[36:39], s[70:71], s92
        s_add_u32 s92, s92, 16
.Lweights_none_first:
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
        s_add_u32 s96, s105, 8
        s_cmp_lt_u32 s96, s103
        s_cbranch_scc0 .Lweights_none_next_0
        s_add_u32 s96, s105, 12
        s_cmp_lt_u32 s96, s103
        s_cbranch_scc0 .Lweights_one_next_0
        s_load_dwordx8 s[44:51], s[64:65], s92
        s_load_dwordx8 s[52:59], s[66:67], s92
        s_load_dwordx8 s[72:79], s[68:69], s92
        s_load_dwordx8 s[80:87], s[70:71], s92
        s_add_u32 s92, s92, 32
        s_branch .Lweights_none_next_0
.Lweights_one_next_0:
        s_load_dwordx4 s[44:47], s[64:65], s92
        s_load_dwordx4 s[52:55], s[66:67], s92
        s_load_dwordx4 s[72:75], s[68:69], s92
        s_load_dwordx4 s[80:83], s[70:71], s92
        s_add_u32 s92, s92, 16
.Lweights_none_next_0:
        v_dual_mul_f32 v66, s12, v192 :: v_dual_add_f32 v67, v67, v130
        v_dual_mul_f32 v70, s12, v193 :: v_dual_add_f32 v71, v71, v134
        v_dual_mul_f32 v74, s20, v192 :: v_dual_add_f32 v75, v75, v138
        v_dual_mul_f32 v78, s20, v193 :: v_dual_add_f32 v79, v79, v142
        v_dual_mul_f32 v82, s28, v192 :: v_dual_add_f32 v83, v83, v146
        v_dual_mul_f32 v86, s28, v193 :: v_dual_add_f32 v87, v87, v150
        v_dual_mul_f32 v90, s36, v192 :: v_dual_add_f32 v91, v91, v154
        v_dual_mul_f32 v94, s36, v193 :: v_dual_add_f32 v95, v95, v158
        v_dual_mul_f32 v130, s13, v196 :: v_dual_add_f32 v67, v67, v66
        v_dual_mul_f32 v134, s13, v197 :: v_dual_add_f32 v71, v71, v70
        v_dual_mul_f32 v138, s21, v196 :: v_dual_add_f32 v75, v75, v74
        v_dual_mul_f32 v142, s21, v197 :: v_dual_add_f32 v79, v79, v78
        v_dual_mul_f32 v146, s29, v196 :: v_dual_add_f32 v83, v83, v82
        v_dual_mul_f32 v150, s29, v197 :: v_dual_add_f32 v87, v87, v86
        v_dual_mul_f32 v154, s37, v196 :: v_dual_add_f32 v91, v91, v90
        v_dual_mul_f32 v158, s37, v197 :: v_dual_add_f32 v95, v95, v94
        v_dual_mul_f32 v66, s14, v200 :: v_dual_add_f32 v67, v67, v130
        v_dual_mul_f32 v70, s14, v201 :: v_dual_add_f32 v71, v71, v134
        v_dual_mul_f32 v74, s22, v200 :: v_dual_add_f32 v75, v75, v138
        v_dual_mul_f32 v78, s22, v201 :: v_dual_add_f32 v79, v79, v142
        v_dual_mul_f32 v82, s30, v200 :: v_dual_add_f32 v83, v83, v146
        v_dual_mul_f32 v86, s30, v201 :: v_dual_add_f32 v87, v87, v150
        v_dual_mul_f32 v90, s38, v200 :: v_dual_add_f32 v91, v91, v154
        v_dual_mul_f32 v94, s38, v201 :: v_dual_add_f32 v95, v95, v158
        v_dual_mul_f32 v130, s15, v204 :: v_dual_add_f32 v67, v67, v66
        v_dual_mul_f32 v134, s15, v205 :: v_dual_add_f32 v71, v71, v70
        v_dual_mul_f32 v138, s23, v204 :: v_dual_add_f32 v75, v75, v74
        v_dual_mul_f32 v142, s23, v205 :: v_dual_add_f32 v79, v79, v78
        v_dual_mul_f32 v146, s31, v204 :: v_dual_add_f32 v83, v83, v82
        v_dual_mul_f32 v150, s31, v205 :: v_dual_add_f32 v87, v87, v86
        v_dual_mul_f32 v154, s39, v204 :: v_dual_add_f32 v91, v91, v90
        v_dual_mul_f32 v158, s39, v205 :: v_dual_add_f32 v95, v95, v94
        s_add_u32 s105, s105, 4
        s_cmp_lt_u32 s105, s103
        s_cbranch_scc0 .Lwhole_done
.Lchunk_1:
        // this chunk's values are in once only the later chunks' are in flight; its weights
        s_wait_loadcnt 0x8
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
        v_dual_mul_f32 v66, s16, v208 :: v_dual_add_f32 v67, v67, v130
        v_dual_mul_f32 v70, s16, v209 :: v_dual_add_f32 v71, v71, v134
        v_dual_mul_f32 v74, s24, v208 :: v_dual_add_f32 v75, v75, v138
        v_dual_mul_f32 v78, s24, v209 :: v_dual_add_f32 v79, v79, v142
        v_dual_mul_f32 v82, s32, v208 :: v_dual_add_f32 v83, v83, v146
        v_dual_mul_f32 v86, s32, v209 :: v_dual_add_f32 v87, v87, v150
        v_dual_mul_f32 v90, s40, v208 :: v_dual_add_f32 v91, v91, v154
        v_dual_mul_f32 v94, s40, v209 :: v_dual_add_f32 v95, v95, v158
        v_dual_mul_f32 v130, s17, v212 :: v_dual_add_f32 v67, v67, v66
        v_dual_mul_f32 v134, s17, v213 :: v_dual_add_f32 v71, v71, v70
        v_dual_mul_f32 v138, s25, v212 :: v_dual_add_f32 v75, v75, v74
        v_dual_mul_f32 v142, s25, v213 :: v_dual_add_f32 v79, v79, v78
        v_dual_mul_f32 v146, s33, v212 :: v_dual_add_f32 v83, v83, v82
        v_dual_mul_f32 v150, s33, v213 :: v_dual_add_f32 v87, v87, v86
        v_dual_mul_f32 v154, s41, v212 :: v_dual_add_f32 v91, v91, v90
        v_dual_mul_f32 v158, s41, v213 :: v_dual_add_f32 v95, v95, v94
        v_dual_mul_f32 v66, s18, v216 :: v_dual_add_f32 v67, v67, v130
        v_dual_mul_f32 v70, s18, v217 :: v_dual_add_f32 v71, v71, v134
        v_dual_mul_f32 v74, s26, v216 :: v_dual_add_f32 v75, v75, v138
        v_dual_mul_f32 v78, s26, v217 :: v_dual_add_f32 v79, v79, v142
        v_dual_mul_f32 v82, s34, v216 :: v_dual_add_f32 v83, v83, v146
        v_dual_mul_f32 v86, s34, v217 :: v_dual_add_f32 v87, v87, v150
        v_dual_mul_f32 v90, s42, v216 :: v_dual_add_f32 v91, v91, v154
        v_dual_mul_f32 v94, s42, v217 :: v_dual_add_f32 v95, v95, v158
        v_dual_mul_f32 v130, s19, v220 :: v_dual_add_f32 v67, v67, v66
        v_dual_mul_f32 v134, s19, v221 :: v_dual_add_f32 v71, v71, v70
        v_dual_mul_f32 v138, s27, v220 :: v_dual_add_f32 v75, v75, v74
        v_dual_mul_f32 v142, s27, v221 :: v_dual_add_f32 v79, v79, v78
        v_dual_mul_f32 v146, s35, v220 :: v_dual_add_f32 v83, v83, v82
        v_dual_mul_f32 v150, s35, v221 :: v_dual_add_f32 v87, v87, v86
        v_dual_mul_f32 v154, s43, v220 :: v_dual_add_f32 v91, v91, v90
        v_dual_mul_f32 v158, s43, v221 :: v_dual_add_f32 v95, v95, v94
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
        s_add_u32 s96, s105, 8
        s_cmp_lt_u32 s96, s103
        s_cbranch_scc0 .Lweights_none_next_2
        s_add_u32 s96, s105, 12
        s_cmp_lt_u32 s96, s103
        s_cbranch_scc0 .Lweights_one_next_2
        s_load_dwordx8 s[12:19], s[64:65], s92
        s_load_dwordx8 s[20:27], s[66:67], s92
        s_load_dwordx8 s[28:35], s[68:69], s92
        s_load_dwordx8 s[36:43], s[70:71], s92
        s_add_u32 s92, s92, 32
        s_branch .Lweights_none_next_2
.Lweights_one_next_2:
        s_load_dwordx4 s[12:15], s[64:65], s92
        s_load_dwordx4 s[20:23], s[66:67], s92
        s_load_dwordx4 s[28:31], s[68:69], s92
        s_load_dwordx4 s[36:39], s[70:71], s92
        s_add_u32 s92, s92, 16
.Lweights_none_next_2:
        v_dual_mul_f32 v66, s44, v224 :: v_dual_add_f32 v67, v67, v130
        v_dual_mul_f32 v70, s44, v225 :: v_dual_add_f32 v71, v71, v134
        v_dual_mul_f32 v74, s52, v224 :: v_dual_add_f32 v75, v75, v138
        v_dual_mul_f32 v78, s52, v225 :: v_dual_add_f32 v79, v79, v142
        v_dual_mul_f32 v82, s72, v224 :: v_dual_add_f32 v83, v83, v146
        v_dual_mul_f32 v86, s72, v225 :: v_dual_add_f32 v87, v87, v150
        v_dual_mul_f32 v90, s80, v224 :: v_dual_add_f32 v91, v91, v154
        v_dual_mul_f32 v94, s80, v225 :: v_dual_add_f32 v95, v95, v158
        v_dual_mul_f32 v130, s45, v228 :: v_dual_add_f32 v67, v67, v66
        v_dual_mul_f32 v134, s45, v229 :: v_dual_add_f32 v71, v71, v70
        v_dual_mul_f32 v138, s53, v228 :: v_dual_add_f32 v75, v75, v74
        v_dual_mul_f32 v142, s53, v229 :: v_dual_add_f32 v79, v79, v78
        v_dual_mul_f32 v146, s73, v228 :: v_dual_add_f32 v83, v83, v82
        v_dual_mul_f32 v150, s73, v229 :: v_dual_add_f32 v87, v87, v86
        v_dual_mul_f32 v154, s81, v228 :: v_dual_add_f32 v91, v91, v90
        v_dual_mul_f32 v158, s81, v229 :: v_dual_add_f32 v95, v95, v94
        v_dual_mul_f32 v66, s46, v232 :: v_dual_add_f32 v67, v67, v130
        v_dual_mul_f32 v70, s46, v233 :: v_dual_add_f32 v71, v71, v134
        v_dual_mul_f32 v74, s54, v232 :: v_dual_add_f32 v75, v75, v138
        v_dual_mul_f32 v78, s54, v233 :: v_dual_add_f32 v79, v79, v142
        v_dual_mul_f32 v82, s74, v232 :: v_dual_add_f32 v83, v83, v146
        v_dual_mul_f32 v86, s74, v233 :: v_dual_add_f32 v87, v87, v150
        v_dual_mul_f32 v90, s82, v232 :: v_dual_add_f32 v91, v91, v154
        v_dual_mul_f32 v94, s82, v233 :: v_dual_add_f32 v95, v95, v158
        v_dual_mul_f32 v130, s47, v236 :: v_dual_add_f32 v67, v67, v66
        v_dual_mul_f32 v134, s47, v237 :: v_dual_add_f32 v71, v71, v70
        v_dual_mul_f32 v138, s55, v236 :: v_dual_add_f32 v75, v75, v74
        v_dual_mul_f32 v142, s55, v237 :: v_dual_add_f32 v79, v79, v78
        v_dual_mul_f32 v146, s75, v236 :: v_dual_add_f32 v83, v83, v82
        v_dual_mul_f32 v150, s75, v237 :: v_dual_add_f32 v87, v87, v86
        v_dual_mul_f32 v154, s83, v236 :: v_dual_add_f32 v91, v91, v90
        v_dual_mul_f32 v158, s83, v237 :: v_dual_add_f32 v95, v95, v94
        s_add_u32 s105, s105, 4
        s_cmp_lt_u32 s105, s103
        s_cbranch_scc0 .Lwhole_done
.Lchunk_3:
        // this chunk's values are in once only the later chunks' are in flight; its weights
        s_wait_loadcnt 0x8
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
        v_dual_mul_f32 v66, s48, v240 :: v_dual_add_f32 v67, v67, v130
        v_dual_mul_f32 v70, s48, v241 :: v_dual_add_f32 v71, v71, v134
        v_dual_mul_f32 v74, s56, v240 :: v_dual_add_f32 v75, v75, v138
        v_dual_mul_f32 v78, s56, v241 :: v_dual_add_f32 v79, v79, v142
        v_dual_mul_f32 v82, s76, v240 :: v_dual_add_f32 v83, v83, v146
        v_dual_mul_f32 v86, s76, v241 :: v_dual_add_f32 v87, v87, v150
        v_dual_mul_f32 v90, s84, v240 :: v_dual_add_f32 v91, v91, v154
        v_dual_mul_f32 v94, s84, v241 :: v_dual_add_f32 v95, v95, v158
        v_dual_mul_f32 v130, s49, v244 :: v_dual_add_f32 v67, v67, v66
        v_dual_mul_f32 v134, s49, v245 :: v_dual_add_f32 v71, v71, v70
        v_dual_mul_f32 v138, s57, v244 :: v_dual_add_f32 v75, v75, v74
        v_dual_mul_f32 v142, s57, v245 :: v_dual_add_f32 v79, v79, v78
        v_dual_mul_f32 v146, s77, v244 :: v_dual_add_f32 v83, v83, v82
        v_dual_mul_f32 v150, s77, v245 :: v_dual_add_f32 v87, v87, v86
        v_dual_mul_f32 v154, s85, v244 :: v_dual_add_f32 v91, v91, v90
        v_dual_mul_f32 v158, s85, v245 :: v_dual_add_f32 v95, v95, v94
        v_dual_mul_f32 v66, s50, v248 :: v_dual_add_f32 v67, v67, v130
        v_dual_mul_f32 v70, s50, v249 :: v_dual_add_f32 v71, v71, v134
        v_dual_mul_f32 v74, s58, v248 :: v_dual_add_f32 v75, v75, v138
        v_dual_mul_f32 v78, s58, v249 :: v_dual_add_f32 v79, v79, v142
        v_dual_mul_f32 v82, s78, v248 :: v_dual_add_f32 v83, v83, v146
        v_dual_mul_f32 v86, s78, v249 :: v_dual_add_f32 v87, v87, v150
        v_dual_mul_f32 v90, s86, v248 :: v_dual_add_f32 v91, v91, v154
        v_dual_mul_f32 v94, s86, v249 :: v_dual_add_f32 v95, v95, v158
        v_dual_mul_f32 v130, s51, v252 :: v_dual_add_f32 v67, v67, v66
        v_dual_mul_f32 v134, s51, v253 :: v_dual_add_f32 v71, v71, v70
        v_dual_mul_f32 v138, s59, v252 :: v_dual_add_f32 v75, v75, v74
        v_dual_mul_f32 v142, s59, v253 :: v_dual_add_f32 v79, v79, v78
        v_dual_mul_f32 v146, s79, v252 :: v_dual_add_f32 v83, v83, v82
        v_dual_mul_f32 v150, s79, v253 :: v_dual_add_f32 v87, v87, v86
        v_dual_mul_f32 v154, s87, v252 :: v_dual_add_f32 v91, v91, v90
        v_dual_mul_f32 v158, s87, v253 :: v_dual_add_f32 v95, v95, v94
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
        // the last one to four channels, one at a time, a read a pixel inside the tensor
.Ltail:
        global_load_dword v192, v2, s[6:7]
        s_mov_b32 s96, exec_lo
        s_and_b32 exec_lo, exec_lo, s94
        global_load_dword v193, v2, s[6:7] offset:4
        s_mov_b32 exec_lo, s96
        s_load_dword s12, s[64:65], s92
        s_load_dword s20, s[66:67], s92
        s_load_dword s28, s[68:69], s92
        s_load_dword s36, s[70:71], s92
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        v_mul_f32 v66, s12, v192
        v_add_f32 v67, v67, v66
        v_mul_f32 v70, s12, v193
        v_add_f32 v71, v71, v70
        v_mul_f32 v74, s20, v192
        v_add_f32 v75, v75, v74
        v_mul_f32 v78, s20, v193
        v_add_f32 v79, v79, v78
        v_mul_f32 v82, s28, v192
        v_add_f32 v83, v83, v82
        v_mul_f32 v86, s28, v193
        v_add_f32 v87, v87, v86
        v_mul_f32 v90, s36, v192
        v_add_f32 v91, v91, v90
        v_mul_f32 v94, s36, v193
        v_add_f32 v95, v95, v94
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
        s_load_dword s20, s[10:11], s96
        s_add_u32 s96, s95, 2
        s_min_u32 s96, s96, s97
        s_lshl_b32 s96, s96, 2
        s_load_dword s28, s[10:11], s96
        s_add_u32 s96, s95, 3
        s_min_u32 s96, s96, s97
        s_lshl_b32 s96, s96, 2
        s_load_dword s36, s[10:11], s96
        s_wait_kmcnt 0x0
        v_add_f32 v67, s12, v67
        v_add_f32 v71, s12, v71
        v_add_f32 v75, s20, v75
        v_add_f32 v79, s20, v79
        v_add_f32 v83, s28, v83
        v_add_f32 v87, s28, v87
        v_add_f32 v91, s36, v91
        v_add_f32 v95, s36, v95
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
        s_lshr_b32 s60, s60, 2
        s_add_u32 s96, s95, 0
        s_min_u32 s96, s96, s97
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
.Ldone:
        s_endpgm
