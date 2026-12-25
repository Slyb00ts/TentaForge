// =============================================================================
// File: delta_rule_f16_gfx1201_v1.s
// Description: Project-owned gfx1201 gated delta rule over a whole chunk, one workgroup per recurrence head. The state is held value-major so the thread that owns an output element owns a contiguous row of it, and the chunk is walked inside the program because the state is what makes the recurrence sequential; nothing else about it is.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj delta_rule_f16_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx4 s[12:15], s[0:1], 0x20
        s_load_dwordx4 s[16:19], s[0:1], 0x30
        s_load_dwordx4 s[28:31], s[0:1], 0x40
        s_load_dword s32, s[0:1], 0x50
        // the two coefficient vectors, if the caller wants this pass to form its own decay
        s_load_dwordx4 s[56:59], s[0:1], 0x78
        // what the output normalization this pass carries needs, if the caller wants one
        s_load_dwordx2 s[40:41], s[0:1], 0x58
        s_load_dwordx4 s[48:51], s[0:1], 0x60
        s_load_dwordx2 s[52:53], s[0:1], 0x70
        // where the first token reads the state, if not where every token writes it
        s_load_dwordx2 s[38:39], s[0:1], 0x88
        // the convolution and the tile this pass may carry (TF-P02-095 S22)
        s_load_dwordx2 s[98:99], s[0:1], 0xa0
        s_load_dwordx2 s[100:101], s[0:1], 0xa8
        s_load_dwordx2 s[102:103], s[0:1], 0xb0
        s_load_dwordx2 s[104:105], s[0:1], 0xb8
        s_load_dwordx4 s[60:63], s[0:1], 0x90
        s_wait_kmcnt 0x0
        s_cmp_eq_u64 s[38:39], 0
        s_cselect_b32 s37, 1, 0
        // the row this workgroup serves and the identifier it serves it under
        s_mov_b32 s20, ttmp9
        s_cmp_eq_u32 s63, 0
        s_cbranch_scc1 .Lunfolded
        s_lshl_b32 s96, 1, s62
        s_sub_u32 s96, s96, 1
        s_and_b32 s97, ttmp9, s96
        s_lshr_b32 s20, ttmp9, s62
        s_cmp_lt_u32 s97, s63
        s_cbranch_scc1 .Lrow
        s_endpgm
.Lrow:
        s_lshl_b32 s97, s97, 7
        s_add_u32 s60, s60, s97
        s_addc_u32 s61, s61, 0
        s_load_dwordx16 s[64:79], s[60:61], 0x0
        s_load_dwordx16 s[80:95], s[60:61], 0x40
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        s_add_u32 s4, s4, s64
        s_addc_u32 s5, s5, s65
        s_add_u32 s6, s6, s66
        s_addc_u32 s7, s7, s67
        s_add_u32 s8, s8, s68
        s_addc_u32 s9, s9, s69
        s_add_u32 s12, s12, s70
        s_addc_u32 s13, s13, s71
        s_add_u32 s14, s14, s72
        s_addc_u32 s15, s15, s73
        s_add_u32 s16, s16, s74
        s_addc_u32 s17, s17, s75
        s_add_u32 s18, s18, s76
        s_addc_u32 s19, s19, s77
        s_add_u32 s50, s50, s78
        s_addc_u32 s51, s51, s79
        s_add_u32 s38, s38, s80
        s_addc_u32 s39, s39, s81
        s_add_u32 s98, s98, s82
        s_addc_u32 s99, s99, s83
        s_add_u32 s100, s100, s84
        s_addc_u32 s101, s101, s85
        s_add_u32 s102, s102, s86
        s_addc_u32 s103, s103, s87
        s_add_u32 s104, s104, s88
        s_addc_u32 s105, s105, s89
.Lunfolded:
        // A verify run walks a shadow of the seat's state (TF-P02-021): its first token reads
        // the seat's own state and writes the shadow, so nothing copies the state first. A
        // caller that names no source reads and writes the one state, as before.
        s_cmp_eq_u32 s37, 0
        s_cbranch_scc1 .Lsourced
        s_mov_b64 s[38:39], s[6:7]
.Lsourced:
        // the convolution's words into the fold's registers, free once its entry is added
        s_mov_b64 s[64:65], s[98:99]
        s_mov_b64 s[66:67], s[100:101]
        s_mov_b64 s[68:69], s[102:103]
        s_mov_b64 s[70:71], s[104:105]
        // the recurrence tiles its key heads across its value heads, so this head finds
        // its own key row rather than being handed a repeated copy
        v_mov_b32 v30, s20
        v_cvt_f32_u32 v32, s28
        v_rcp_iflag_f32 v32, v32
        s_nop 1
        v_mul_f32 v32, 0x3f7ffffc, v32
        v_cvt_f32_u32 v34, v30
        v_mul_f32 v32, v34, v32
        v_trunc_f32 v32, v32
        v_cvt_u32_f32 v32, v32
        v_mul_lo_u32 v34, s28, v32
        v_sub_u32 v34, v30, v34
        v_cmp_ge_u32 vcc_lo, v34, s28
        v_mov_b32 v30, s28
        v_cndmask_b32 v30, 0, v30, vcc_lo
        v_sub_u32 v34, v34, v30
        v_mov_b32 v30, 1
        v_cndmask_b32 v30, 0, v30, vcc_lo
        v_add_u32 v32, v32, v30
        v_readfirstlane_b32 s26, v34
        s_mul_i32 s21, s26, s10
        s_mul_i32 s27, s20, s10
        s_mul_i32 s22, s27, s10
        // the element this thread owns, on each side of the step
        v_add_u32 v1, s27, v0
        v_lshlrev_b32 v1, 2, v1
        v_mov_b32 v43, v1
        v_mov_b32 v2, s22
        v_mul_lo_u32 v3, s10, v0
        v_add_u32 v3, v2, v3
        v_lshlrev_b32 v3, 1, v3
        v_mov_b32 v4, s20
        v_lshlrev_b32 v4, 2, v4
        // this head's own slot in the two per-head coefficient vectors, which do not move
        // with the token the way the projections do
        v_mov_b32 v42, s20
        v_lshlrev_b32 v42, 2, v42
        s_lshl_b32 s24, s10, 2
        // three of the four cursors are byte addresses, so their strides are too
        s_lshl_b32 s34, s30, 2
        s_lshl_b32 s35, s31, 2
        s_lshl_b32 s36, s32, 2
        s_mov_b32 s43, s27
        s_mov_b32 s33, 0
        // A state of a hundred and twenty-eight is held in registers for the whole chunk
        // (TF-P02-021, eight clients): read once and written once, where the streamed walk
        // read it twice and wrote it once a token, which a verify run of four paid four
        // times over. The arithmetic is the streamed walk's, instruction for instruction.
        s_branch .Lresident
.Ltoken:
        global_load_dword v5, v4, s[16:17]
        global_load_dword v6, v4, s[18:19]
        global_load_dword v7, v43, s[14:15]
        // The decay and the write strength are two elementwise passes over forty-eight
        // numbers each, and a dispatch costs `1.95 us` whatever it does, so this pass forms
        // them itself when the caller hands it the two coefficient vectors: the decay is a
        // softplus of the projection plus its bias, scaled, and the strength is the logistic
        // of the other projection. A caller that passes neither keeps the old two inputs.
        s_cmp_eq_u64 s[56:57], 0
        s_cbranch_scc1 .Lgiven
        global_load_dword v56, v42, s[56:57]
        global_load_dword v57, v42, s[58:59]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        // past twenty the exponent overflows and the softplus is its own argument
        v_add_f32 v58, v5, v56
        v_mul_f32 v59, 0x3fb8aa3b, v58
        v_exp_f32 v59, v59
        s_nop 1
        v_add_f32 v59, 1.0, v59
        v_log_f32 v59, v59
        s_nop 1
        v_mul_f32 v59, 0x3f317218, v59
        v_cmp_gt_f32 vcc_lo, v58, 0x41a00000
        s_wait_alu 0xfffd
        v_cndmask_b32 v59, v59, v58, vcc_lo
        v_mul_f32 v5, v59, v57
        // and the logistic of the write projection
        v_mul_f32 v60, 0x3fb8aa3b, v6
        v_xor_b32 v60, 0x80000000, v60
        v_exp_f32 v60, v60
        s_nop 1
        v_add_f32 v60, 1.0, v60
        v_rcp_f32 v6, v60
        s_nop 1
.Lgiven:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_mul_f32 v5, 0x3fb8aa3b, v5
        v_exp_f32 v5, v5
        s_nop 1
        // pass one: the decayed read of this row against the key
        v_mov_b32 v8, 0
        s_mov_b32 s23, 0
        v_mov_b32 v9, v3
        v_mov_b32 v10, 0
        // Four elements to a step, and four steps in flight before any of them is waited
        // on. There are as many workgroups here as the model has recurrence heads, which is
        // under two waves to a shader unit, so no other wave exists to cover a memory
        // latency; a wait for every four elements meant thirty-two of them a row, in a row.
.Lreadwide:
        s_add_u32 s44, s23, 32
        s_cmp_gt_u32 s44, s10
        s_cbranch_scc1 .Lreadtail
        s_wait_alu 0xfffe
        v_add_u32 v12, s21, v10
        v_lshlrev_b32 v12, 2, v12
        global_load_dwordx4 v[56:59], v9, s[38:39] offset:0
        global_load_dwordx4 v[88:91], v12, s[12:13] offset:0
        global_load_dwordx4 v[60:63], v9, s[38:39] offset:16
        global_load_dwordx4 v[92:95], v12, s[12:13] offset:16
        global_load_dwordx4 v[64:67], v9, s[38:39] offset:32
        global_load_dwordx4 v[96:99], v12, s[12:13] offset:32
        global_load_dwordx4 v[68:71], v9, s[38:39] offset:48
        global_load_dwordx4 v[100:103], v12, s[12:13] offset:48
        global_load_dwordx4 v[72:75], v9, s[38:39] offset:64
        global_load_dwordx4 v[104:107], v12, s[12:13] offset:64
        global_load_dwordx4 v[76:79], v9, s[38:39] offset:80
        global_load_dwordx4 v[108:111], v12, s[12:13] offset:80
        global_load_dwordx4 v[80:83], v9, s[38:39] offset:96
        global_load_dwordx4 v[112:115], v12, s[12:13] offset:96
        global_load_dwordx4 v[84:87], v9, s[38:39] offset:112
        global_load_dwordx4 v[116:119], v12, s[12:13] offset:112
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_fmac_f32 v8, v56, v88
        v_fmac_f32 v8, v57, v89
        v_fmac_f32 v8, v58, v90
        v_fmac_f32 v8, v59, v91
        v_fmac_f32 v8, v60, v92
        v_fmac_f32 v8, v61, v93
        v_fmac_f32 v8, v62, v94
        v_fmac_f32 v8, v63, v95
        v_fmac_f32 v8, v64, v96
        v_fmac_f32 v8, v65, v97
        v_fmac_f32 v8, v66, v98
        v_fmac_f32 v8, v67, v99
        v_fmac_f32 v8, v68, v100
        v_fmac_f32 v8, v69, v101
        v_fmac_f32 v8, v70, v102
        v_fmac_f32 v8, v71, v103
        v_fmac_f32 v8, v72, v104
        v_fmac_f32 v8, v73, v105
        v_fmac_f32 v8, v74, v106
        v_fmac_f32 v8, v75, v107
        v_fmac_f32 v8, v76, v108
        v_fmac_f32 v8, v77, v109
        v_fmac_f32 v8, v78, v110
        v_fmac_f32 v8, v79, v111
        v_fmac_f32 v8, v80, v112
        v_fmac_f32 v8, v81, v113
        v_fmac_f32 v8, v82, v114
        v_fmac_f32 v8, v83, v115
        v_fmac_f32 v8, v84, v116
        v_fmac_f32 v8, v85, v117
        v_fmac_f32 v8, v86, v118
        v_fmac_f32 v8, v87, v119
        v_add_u32 v9, 128, v9
        v_add_u32 v10, 32, v10
        s_add_u32 s23, s23, 32
        s_branch .Lreadwide
        // what is left when the width is not a multiple of the unrolled step
.Lreadtail:
        s_cmp_lt_u32 s23, s10
        s_cbranch_scc0 .Lreaddone
        global_load_dwordx4 v[20:23], v9, s[38:39]
        s_wait_alu 0xfffe
        v_add_u32 v12, s21, v10
        v_lshlrev_b32 v12, 2, v12
        global_load_dwordx4 v[24:27], v12, s[12:13]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_fmac_f32 v8, v20, v24
        v_fmac_f32 v8, v21, v25
        v_fmac_f32 v8, v22, v26
        v_fmac_f32 v8, v23, v27
        v_add_u32 v9, 16, v9
        v_add_u32 v10, 4, v10
        s_add_u32 s23, s23, 4
        s_branch .Lreadtail
.Lreaddone:
        v_mul_f32 v8, v5, v8
        v_sub_f32 v14, v7, v8
        v_mul_f32 v14, v6, v14
        // pass two: decay the row, add the rank-one term, read it back with the query
        v_mov_b32 v15, 0
        s_mov_b32 s23, 0
        v_mov_b32 v9, v3
        v_mov_b32 v10, 0
.Lwritewide:
        s_add_u32 s44, s23, 32
        s_cmp_gt_u32 s44, s10
        s_cbranch_scc1 .Lwritetail
        s_wait_alu 0xfffe
        v_add_u32 v12, s21, v10
        v_lshlrev_b32 v12, 2, v12
        global_load_dwordx4 v[56:59], v9, s[38:39] offset:0
        global_load_dwordx4 v[88:91], v12, s[12:13] offset:0
        global_load_dwordx4 v[120:123], v12, s[8:9] offset:0
        global_load_dwordx4 v[60:63], v9, s[38:39] offset:16
        global_load_dwordx4 v[92:95], v12, s[12:13] offset:16
        global_load_dwordx4 v[124:127], v12, s[8:9] offset:16
        global_load_dwordx4 v[64:67], v9, s[38:39] offset:32
        global_load_dwordx4 v[96:99], v12, s[12:13] offset:32
        global_load_dwordx4 v[128:131], v12, s[8:9] offset:32
        global_load_dwordx4 v[68:71], v9, s[38:39] offset:48
        global_load_dwordx4 v[100:103], v12, s[12:13] offset:48
        global_load_dwordx4 v[132:135], v12, s[8:9] offset:48
        global_load_dwordx4 v[72:75], v9, s[38:39] offset:64
        global_load_dwordx4 v[104:107], v12, s[12:13] offset:64
        global_load_dwordx4 v[136:139], v12, s[8:9] offset:64
        global_load_dwordx4 v[76:79], v9, s[38:39] offset:80
        global_load_dwordx4 v[108:111], v12, s[12:13] offset:80
        global_load_dwordx4 v[140:143], v12, s[8:9] offset:80
        global_load_dwordx4 v[80:83], v9, s[38:39] offset:96
        global_load_dwordx4 v[112:115], v12, s[12:13] offset:96
        global_load_dwordx4 v[144:147], v12, s[8:9] offset:96
        global_load_dwordx4 v[84:87], v9, s[38:39] offset:112
        global_load_dwordx4 v[116:119], v12, s[12:13] offset:112
        global_load_dwordx4 v[148:151], v12, s[8:9] offset:112
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_mul_f32 v56, v5, v56
        v_fmac_f32 v56, v14, v88
        v_mul_f32 v57, v5, v57
        v_fmac_f32 v57, v14, v89
        v_mul_f32 v58, v5, v58
        v_fmac_f32 v58, v14, v90
        v_mul_f32 v59, v5, v59
        v_fmac_f32 v59, v14, v91
        v_mul_f32 v60, v5, v60
        v_fmac_f32 v60, v14, v92
        v_mul_f32 v61, v5, v61
        v_fmac_f32 v61, v14, v93
        v_mul_f32 v62, v5, v62
        v_fmac_f32 v62, v14, v94
        v_mul_f32 v63, v5, v63
        v_fmac_f32 v63, v14, v95
        v_mul_f32 v64, v5, v64
        v_fmac_f32 v64, v14, v96
        v_mul_f32 v65, v5, v65
        v_fmac_f32 v65, v14, v97
        v_mul_f32 v66, v5, v66
        v_fmac_f32 v66, v14, v98
        v_mul_f32 v67, v5, v67
        v_fmac_f32 v67, v14, v99
        v_mul_f32 v68, v5, v68
        v_fmac_f32 v68, v14, v100
        v_mul_f32 v69, v5, v69
        v_fmac_f32 v69, v14, v101
        v_mul_f32 v70, v5, v70
        v_fmac_f32 v70, v14, v102
        v_mul_f32 v71, v5, v71
        v_fmac_f32 v71, v14, v103
        v_mul_f32 v72, v5, v72
        v_fmac_f32 v72, v14, v104
        v_mul_f32 v73, v5, v73
        v_fmac_f32 v73, v14, v105
        v_mul_f32 v74, v5, v74
        v_fmac_f32 v74, v14, v106
        v_mul_f32 v75, v5, v75
        v_fmac_f32 v75, v14, v107
        v_mul_f32 v76, v5, v76
        v_fmac_f32 v76, v14, v108
        v_mul_f32 v77, v5, v77
        v_fmac_f32 v77, v14, v109
        v_mul_f32 v78, v5, v78
        v_fmac_f32 v78, v14, v110
        v_mul_f32 v79, v5, v79
        v_fmac_f32 v79, v14, v111
        v_mul_f32 v80, v5, v80
        v_fmac_f32 v80, v14, v112
        v_mul_f32 v81, v5, v81
        v_fmac_f32 v81, v14, v113
        v_mul_f32 v82, v5, v82
        v_fmac_f32 v82, v14, v114
        v_mul_f32 v83, v5, v83
        v_fmac_f32 v83, v14, v115
        v_mul_f32 v84, v5, v84
        v_fmac_f32 v84, v14, v116
        v_mul_f32 v85, v5, v85
        v_fmac_f32 v85, v14, v117
        v_mul_f32 v86, v5, v86
        v_fmac_f32 v86, v14, v118
        v_mul_f32 v87, v5, v87
        v_fmac_f32 v87, v14, v119
        global_store_dwordx4 v9, v[56:59], s[6:7] offset:0
        global_store_dwordx4 v9, v[60:63], s[6:7] offset:16
        global_store_dwordx4 v9, v[64:67], s[6:7] offset:32
        global_store_dwordx4 v9, v[68:71], s[6:7] offset:48
        global_store_dwordx4 v9, v[72:75], s[6:7] offset:64
        global_store_dwordx4 v9, v[76:79], s[6:7] offset:80
        global_store_dwordx4 v9, v[80:83], s[6:7] offset:96
        global_store_dwordx4 v9, v[84:87], s[6:7] offset:112
        v_fmac_f32 v15, v56, v120
        v_fmac_f32 v15, v57, v121
        v_fmac_f32 v15, v58, v122
        v_fmac_f32 v15, v59, v123
        v_fmac_f32 v15, v60, v124
        v_fmac_f32 v15, v61, v125
        v_fmac_f32 v15, v62, v126
        v_fmac_f32 v15, v63, v127
        v_fmac_f32 v15, v64, v128
        v_fmac_f32 v15, v65, v129
        v_fmac_f32 v15, v66, v130
        v_fmac_f32 v15, v67, v131
        v_fmac_f32 v15, v68, v132
        v_fmac_f32 v15, v69, v133
        v_fmac_f32 v15, v70, v134
        v_fmac_f32 v15, v71, v135
        v_fmac_f32 v15, v72, v136
        v_fmac_f32 v15, v73, v137
        v_fmac_f32 v15, v74, v138
        v_fmac_f32 v15, v75, v139
        v_fmac_f32 v15, v76, v140
        v_fmac_f32 v15, v77, v141
        v_fmac_f32 v15, v78, v142
        v_fmac_f32 v15, v79, v143
        v_fmac_f32 v15, v80, v144
        v_fmac_f32 v15, v81, v145
        v_fmac_f32 v15, v82, v146
        v_fmac_f32 v15, v83, v147
        v_fmac_f32 v15, v84, v148
        v_fmac_f32 v15, v85, v149
        v_fmac_f32 v15, v86, v150
        v_fmac_f32 v15, v87, v151
        v_add_u32 v9, 128, v9
        v_add_u32 v10, 32, v10
        s_add_u32 s23, s23, 32
        s_branch .Lwritewide
.Lwritetail:
        s_cmp_lt_u32 s23, s10
        s_cbranch_scc0 .Lwritedone
        global_load_dwordx4 v[20:23], v9, s[38:39]
        s_wait_alu 0xfffe
        v_add_u32 v12, s21, v10
        v_lshlrev_b32 v12, 2, v12
        global_load_dwordx4 v[24:27], v12, s[12:13]
        global_load_dwordx4 v[28:31], v12, s[8:9]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_mul_f32 v20, v5, v20
        v_fmac_f32 v20, v14, v24
        v_mul_f32 v21, v5, v21
        v_fmac_f32 v21, v14, v25
        v_mul_f32 v22, v5, v22
        v_fmac_f32 v22, v14, v26
        v_mul_f32 v23, v5, v23
        v_fmac_f32 v23, v14, v27
        global_store_dwordx4 v9, v[20:23], s[6:7]
        v_fmac_f32 v15, v20, v28
        v_fmac_f32 v15, v21, v29
        v_fmac_f32 v15, v22, v30
        v_fmac_f32 v15, v23, v31
        v_add_u32 v9, 16, v9
        v_add_u32 v10, 4, v10
        s_add_u32 s23, s23, 4
        s_branch .Lwritetail
.Lwritedone:
        // The root-mean-square normalization of this head's output, the gate over it and the
        // half-precision form the next product reads all belong to this pass: a workgroup is
        // one head, so the sum they need is its own. A caller that wants none passes no
        // half-precision output and the three are skipped.
        s_cmp_eq_u64 s[52:53], 0
        s_cbranch_scc1 .Lplain
        v_mul_f32 v44, v15, v15
        v_add_f32 v44, v44, v44 row_shr:1 bound_ctrl:0
        v_add_f32 v44, v44, v44 row_shr:2 bound_ctrl:0
        v_add_f32 v44, v44, v44 row_shr:4 bound_ctrl:0
        v_add_f32 v44, v44, v44 row_shr:8 bound_ctrl:0
        v_readlane_b32 s46, v44, 15
        s_wait_alu 0xf1ff
        v_mov_b32 v45, s46
        v_add_f32 v44, v44, v45
        v_readlane_b32 s46, v44, 31
        v_lshrrev_b32 v46, 5, v0
        v_and_b32 v47, 31, v0
        v_lshlrev_b32 v48, 2, v46
        s_wait_alu 0xf1ff
        v_mov_b32 v49, s46
        v_cmp_eq_u32 vcc_lo, 0, v47
        s_and_saveexec_b32 s47, vcc_lo
        ds_store_b32 v48, v49
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s47
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        v_mov_b32 v50, 0
        v_mov_b32 v51, 0
        ds_load_b32 v52, v50 offset:0
        s_wait_dscnt 0x0
        v_add_f32 v51, v51, v52
        ds_load_b32 v52, v50 offset:4
        s_wait_dscnt 0x0
        v_add_f32 v51, v51, v52
        ds_load_b32 v52, v50 offset:8
        s_wait_dscnt 0x0
        v_add_f32 v51, v51, v52
        ds_load_b32 v52, v50 offset:12
        s_wait_dscnt 0x0
        v_add_f32 v51, v51, v52
        v_mul_f32 v51, s41, v51
        v_add_f32 v51, s40, v51
        v_sqrt_f32 v51, v51
        v_rcp_f32 v51, v51
        s_nop 1
        v_lshlrev_b32 v52, 2, v0
        global_load_dword v53, v52, s[48:49]
        global_load_dword v54, v1, s[50:51]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_mul_f32 v15, v51, v15
        v_mul_f32 v15, v53, v15
        // the gate through its own logistic, times what the normalization produced
        v_mul_f32 v55, 0x3fb8aa3b, v54
        v_xor_b32 v55, 0x80000000, v55
        v_exp_f32 v55, v55
        s_nop 1
        v_add_f32 v55, 1.0, v55
        v_rcp_f32 v55, v55
        s_nop 1
        v_mul_f32 v55, v54, v55
        v_mul_f32 v15, v55, v15
        // the half-precision form, in the order a single mask over a packed word produces
        v_cvt_f16_f32 v53, v15
        v_and_b32 v54, -4, v0
        v_and_b32 v55, 1, v0
        v_lshlrev_b32 v55, 1, v55
        v_bfe_u32 v50, v0, 1, 1
        v_or3_b32 v54, v54, v55, v50
        v_add_u32 v54, s43, v54
        v_lshlrev_b32 v54, 1, v54
        global_store_short v54, v53, s[52:53]
        s_barrier_signal -1
        s_barrier_wait -1
.Lplain:
        global_store_dword v1, v15, s[4:5]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        // the next token of the chunk, on the same state, read where it was written
        s_mov_b64 s[38:39], s[6:7]
        s_wait_alu 0xfffe
        s_add_u32 s21, s21, s30
        v_add_u32 v43, s34, v43
        v_add_u32 v1, s35, v1
        v_add_u32 v4, s36, v4
        s_add_u32 s33, s33, 1
        s_cmp_lt_u32 s33, s29
        s_cbranch_scc1 .Ltoken
        s_endpgm
.Lresident:
        // the state rows read whole, staged, and taken back each by its lane
        v_and_b32 v20, 31, v0
        v_mul_u32_u24 v18, 240, v20
        v_sub_u32 v18, v3, v18
        v_lshrrev_b32 v21, 5, v0
        v_mul_u32_u24 v21, 8704, v21
        v_add_u32 v21, 2112, v21
        v_lshrrev_b32 v19, 4, v20
        v_mul_u32_u24 v19, 272, v19
        v_and_b32 v22, 15, v20
        v_lshlrev_b32 v22, 4, v22
        v_add3_u32 v19, v21, v19, v22
        v_mul_u32_u24 v20, 272, v20
        v_add_u32 v20, v21, v20
        global_load_dwordx4 v[61:64], v18, s[38:39] offset:0
        global_load_dwordx4 v[65:68], v18, s[38:39] offset:512
        global_load_dwordx4 v[69:72], v18, s[38:39] offset:1024
        global_load_dwordx4 v[73:76], v18, s[38:39] offset:1536
        global_load_dwordx4 v[77:80], v18, s[38:39] offset:2048
        global_load_dwordx4 v[81:84], v18, s[38:39] offset:2560
        global_load_dwordx4 v[85:88], v18, s[38:39] offset:3072
        global_load_dwordx4 v[89:92], v18, s[38:39] offset:3584
        global_load_dwordx4 v[93:96], v18, s[38:39] offset:4096
        global_load_dwordx4 v[97:100], v18, s[38:39] offset:4608
        global_load_dwordx4 v[101:104], v18, s[38:39] offset:5120
        global_load_dwordx4 v[105:108], v18, s[38:39] offset:5632
        global_load_dwordx4 v[109:112], v18, s[38:39] offset:6144
        global_load_dwordx4 v[113:116], v18, s[38:39] offset:6656
        global_load_dwordx4 v[117:120], v18, s[38:39] offset:7168
        global_load_dwordx4 v[121:124], v18, s[38:39] offset:7680
        s_wait_loadcnt 0x0
        ds_store_b128 v19, v[61:64] offset:0
        ds_store_b128 v19, v[65:68] offset:544
        ds_store_b128 v19, v[69:72] offset:1088
        ds_store_b128 v19, v[73:76] offset:1632
        ds_store_b128 v19, v[77:80] offset:2176
        ds_store_b128 v19, v[81:84] offset:2720
        ds_store_b128 v19, v[85:88] offset:3264
        ds_store_b128 v19, v[89:92] offset:3808
        ds_store_b128 v19, v[93:96] offset:4352
        ds_store_b128 v19, v[97:100] offset:4896
        ds_store_b128 v19, v[101:104] offset:5440
        ds_store_b128 v19, v[105:108] offset:5984
        ds_store_b128 v19, v[109:112] offset:6528
        ds_store_b128 v19, v[113:116] offset:7072
        ds_store_b128 v19, v[117:120] offset:7616
        ds_store_b128 v19, v[121:124] offset:8160
        s_wait_dscnt 0x0
        ds_load_b128 v[189:192], v20 offset:0
        ds_load_b128 v[193:196], v20 offset:16
        ds_load_b128 v[197:200], v20 offset:32
        ds_load_b128 v[201:204], v20 offset:48
        ds_load_b128 v[205:208], v20 offset:64
        ds_load_b128 v[209:212], v20 offset:80
        ds_load_b128 v[213:216], v20 offset:96
        ds_load_b128 v[217:220], v20 offset:112
        ds_load_b128 v[221:224], v20 offset:128
        ds_load_b128 v[225:228], v20 offset:144
        ds_load_b128 v[229:232], v20 offset:160
        ds_load_b128 v[233:236], v20 offset:176
        ds_load_b128 v[237:240], v20 offset:192
        ds_load_b128 v[241:244], v20 offset:208
        ds_load_b128 v[245:248], v20 offset:224
        ds_load_b128 v[249:252], v20 offset:240
        s_wait_dscnt 0x0
        v_lshrrev_b32 v18, 16, v189
        v_cvt_f32_f16 v125, v189
        v_cvt_f32_f16 v126, v18
        v_lshrrev_b32 v18, 16, v190
        v_cvt_f32_f16 v127, v190
        v_cvt_f32_f16 v128, v18
        v_lshrrev_b32 v18, 16, v191
        v_cvt_f32_f16 v129, v191
        v_cvt_f32_f16 v130, v18
        v_lshrrev_b32 v18, 16, v192
        v_cvt_f32_f16 v131, v192
        v_cvt_f32_f16 v132, v18
        v_lshrrev_b32 v18, 16, v193
        v_cvt_f32_f16 v133, v193
        v_cvt_f32_f16 v134, v18
        v_lshrrev_b32 v18, 16, v194
        v_cvt_f32_f16 v135, v194
        v_cvt_f32_f16 v136, v18
        v_lshrrev_b32 v18, 16, v195
        v_cvt_f32_f16 v137, v195
        v_cvt_f32_f16 v138, v18
        v_lshrrev_b32 v18, 16, v196
        v_cvt_f32_f16 v139, v196
        v_cvt_f32_f16 v140, v18
        v_lshrrev_b32 v18, 16, v197
        v_cvt_f32_f16 v141, v197
        v_cvt_f32_f16 v142, v18
        v_lshrrev_b32 v18, 16, v198
        v_cvt_f32_f16 v143, v198
        v_cvt_f32_f16 v144, v18
        v_lshrrev_b32 v18, 16, v199
        v_cvt_f32_f16 v145, v199
        v_cvt_f32_f16 v146, v18
        v_lshrrev_b32 v18, 16, v200
        v_cvt_f32_f16 v147, v200
        v_cvt_f32_f16 v148, v18
        v_lshrrev_b32 v18, 16, v201
        v_cvt_f32_f16 v149, v201
        v_cvt_f32_f16 v150, v18
        v_lshrrev_b32 v18, 16, v202
        v_cvt_f32_f16 v151, v202
        v_cvt_f32_f16 v152, v18
        v_lshrrev_b32 v18, 16, v203
        v_cvt_f32_f16 v153, v203
        v_cvt_f32_f16 v154, v18
        v_lshrrev_b32 v18, 16, v204
        v_cvt_f32_f16 v155, v204
        v_cvt_f32_f16 v156, v18
        v_lshrrev_b32 v18, 16, v205
        v_cvt_f32_f16 v157, v205
        v_cvt_f32_f16 v158, v18
        v_lshrrev_b32 v18, 16, v206
        v_cvt_f32_f16 v159, v206
        v_cvt_f32_f16 v160, v18
        v_lshrrev_b32 v18, 16, v207
        v_cvt_f32_f16 v161, v207
        v_cvt_f32_f16 v162, v18
        v_lshrrev_b32 v18, 16, v208
        v_cvt_f32_f16 v163, v208
        v_cvt_f32_f16 v164, v18
        v_lshrrev_b32 v18, 16, v209
        v_cvt_f32_f16 v165, v209
        v_cvt_f32_f16 v166, v18
        v_lshrrev_b32 v18, 16, v210
        v_cvt_f32_f16 v167, v210
        v_cvt_f32_f16 v168, v18
        v_lshrrev_b32 v18, 16, v211
        v_cvt_f32_f16 v169, v211
        v_cvt_f32_f16 v170, v18
        v_lshrrev_b32 v18, 16, v212
        v_cvt_f32_f16 v171, v212
        v_cvt_f32_f16 v172, v18
        v_lshrrev_b32 v18, 16, v213
        v_cvt_f32_f16 v173, v213
        v_cvt_f32_f16 v174, v18
        v_lshrrev_b32 v18, 16, v214
        v_cvt_f32_f16 v175, v214
        v_cvt_f32_f16 v176, v18
        v_lshrrev_b32 v18, 16, v215
        v_cvt_f32_f16 v177, v215
        v_cvt_f32_f16 v178, v18
        v_lshrrev_b32 v18, 16, v216
        v_cvt_f32_f16 v179, v216
        v_cvt_f32_f16 v180, v18
        v_lshrrev_b32 v18, 16, v217
        v_cvt_f32_f16 v181, v217
        v_cvt_f32_f16 v182, v18
        v_lshrrev_b32 v18, 16, v218
        v_cvt_f32_f16 v183, v218
        v_cvt_f32_f16 v184, v18
        v_lshrrev_b32 v18, 16, v219
        v_cvt_f32_f16 v185, v219
        v_cvt_f32_f16 v186, v18
        v_lshrrev_b32 v18, 16, v220
        v_cvt_f32_f16 v187, v220
        v_cvt_f32_f16 v188, v18
        v_lshrrev_b32 v18, 16, v221
        v_cvt_f32_f16 v189, v221
        v_cvt_f32_f16 v190, v18
        v_lshrrev_b32 v18, 16, v222
        v_cvt_f32_f16 v191, v222
        v_cvt_f32_f16 v192, v18
        v_lshrrev_b32 v18, 16, v223
        v_cvt_f32_f16 v193, v223
        v_cvt_f32_f16 v194, v18
        v_lshrrev_b32 v18, 16, v224
        v_cvt_f32_f16 v195, v224
        v_cvt_f32_f16 v196, v18
        v_lshrrev_b32 v18, 16, v225
        v_cvt_f32_f16 v197, v225
        v_cvt_f32_f16 v198, v18
        v_lshrrev_b32 v18, 16, v226
        v_cvt_f32_f16 v199, v226
        v_cvt_f32_f16 v200, v18
        v_lshrrev_b32 v18, 16, v227
        v_cvt_f32_f16 v201, v227
        v_cvt_f32_f16 v202, v18
        v_lshrrev_b32 v18, 16, v228
        v_cvt_f32_f16 v203, v228
        v_cvt_f32_f16 v204, v18
        v_lshrrev_b32 v18, 16, v229
        v_cvt_f32_f16 v205, v229
        v_cvt_f32_f16 v206, v18
        v_lshrrev_b32 v18, 16, v230
        v_cvt_f32_f16 v207, v230
        v_cvt_f32_f16 v208, v18
        v_lshrrev_b32 v18, 16, v231
        v_cvt_f32_f16 v209, v231
        v_cvt_f32_f16 v210, v18
        v_lshrrev_b32 v18, 16, v232
        v_cvt_f32_f16 v211, v232
        v_cvt_f32_f16 v212, v18
        v_lshrrev_b32 v18, 16, v233
        v_cvt_f32_f16 v213, v233
        v_cvt_f32_f16 v214, v18
        v_lshrrev_b32 v18, 16, v234
        v_cvt_f32_f16 v215, v234
        v_cvt_f32_f16 v216, v18
        v_lshrrev_b32 v18, 16, v235
        v_cvt_f32_f16 v217, v235
        v_cvt_f32_f16 v218, v18
        v_lshrrev_b32 v18, 16, v236
        v_cvt_f32_f16 v219, v236
        v_cvt_f32_f16 v220, v18
        v_lshrrev_b32 v18, 16, v237
        v_cvt_f32_f16 v221, v237
        v_cvt_f32_f16 v222, v18
        v_lshrrev_b32 v18, 16, v238
        v_cvt_f32_f16 v223, v238
        v_cvt_f32_f16 v224, v18
        v_lshrrev_b32 v18, 16, v239
        v_cvt_f32_f16 v225, v239
        v_cvt_f32_f16 v226, v18
        v_lshrrev_b32 v18, 16, v240
        v_cvt_f32_f16 v227, v240
        v_cvt_f32_f16 v228, v18
        v_lshrrev_b32 v18, 16, v241
        v_cvt_f32_f16 v229, v241
        v_cvt_f32_f16 v230, v18
        v_lshrrev_b32 v18, 16, v242
        v_cvt_f32_f16 v231, v242
        v_cvt_f32_f16 v232, v18
        v_lshrrev_b32 v18, 16, v243
        v_cvt_f32_f16 v233, v243
        v_cvt_f32_f16 v234, v18
        v_lshrrev_b32 v18, 16, v244
        v_cvt_f32_f16 v235, v244
        v_cvt_f32_f16 v236, v18
        v_lshrrev_b32 v18, 16, v245
        v_cvt_f32_f16 v237, v245
        v_cvt_f32_f16 v238, v18
        v_lshrrev_b32 v18, 16, v246
        v_cvt_f32_f16 v239, v246
        v_cvt_f32_f16 v240, v18
        v_lshrrev_b32 v18, 16, v247
        v_cvt_f32_f16 v241, v247
        v_cvt_f32_f16 v242, v18
        v_lshrrev_b32 v18, 16, v248
        v_cvt_f32_f16 v243, v248
        v_cvt_f32_f16 v244, v18
        v_lshrrev_b32 v18, 16, v249
        v_cvt_f32_f16 v245, v249
        v_cvt_f32_f16 v246, v18
        v_lshrrev_b32 v18, 16, v250
        v_cvt_f32_f16 v247, v250
        v_cvt_f32_f16 v248, v18
        v_lshrrev_b32 v18, 16, v251
        v_cvt_f32_f16 v249, v251
        v_cvt_f32_f16 v250, v18
        v_lshrrev_b32 v18, 16, v252
        v_cvt_f32_f16 v251, v252
        v_cvt_f32_f16 v252, v18
        // token zero's key and query elements, one of each a thread
        v_lshlrev_b32 v18, 2, v0
        s_wait_alu 0xfffe
        s_lshl_b32 s44, s21, 2
        v_add_u32 v19, s44, v18
        global_load_dword v16, v19, s[12:13]
        global_load_dword v17, v19, s[8:9]
        s_mov_b32 s42, 0
        s_and_b32 s72, s66, 1
        s_and_b32 s66, s66, -2
        s_cmp_eq_u32 s72, 0
        s_cbranch_scc1 .Lrconvset
        v_mov_b32 v253, v19
        v_mov_b32 v254, v43
        v_lshlrev_b32 v89, 2, v253
        v_lshlrev_b32 v90, 2, v254
        s_lshl_b64 s[74:75], s[8:9], 2
        s_add_u32 s74, s74, s68
        s_addc_u32 s75, s75, s69
        global_load_dwordx4 v[29:32], v89, s[74:75]
        s_lshl_b64 s[76:77], s[12:13], 2
        s_add_u32 s76, s76, s68
        s_addc_u32 s77, s77, s69
        global_load_dwordx4 v[37:40], v89, s[76:77]
        s_lshl_b64 s[78:79], s[14:15], 2
        s_add_u32 s78, s78, s68
        s_addc_u32 s79, s79, s69
        global_load_dwordx4 v[9:12], v90, s[78:79]
        // the seat's window, row r of a channel at its token-zero input plus DwR + r rows
        s_mul_i32 s80, s34, 0
        s_add_u32 s80, s64, s80
        s_addc_u32 s81, s65, 0
        s_add_u32 s86, s8, s80
        s_addc_u32 s87, s9, s81
        global_load_dword v20, v253, s[86:87]
        s_add_u32 s88, s12, s80
        s_addc_u32 s89, s13, s81
        global_load_dword v23, v253, s[88:89]
        s_add_u32 s90, s14, s80
        s_addc_u32 s91, s15, s81
        global_load_dword v26, v254, s[90:91]
        s_mul_i32 s80, s34, 1
        s_add_u32 s80, s64, s80
        s_addc_u32 s81, s65, 0
        s_add_u32 s92, s8, s80
        s_addc_u32 s93, s9, s81
        global_load_dword v21, v253, s[92:93]
        s_add_u32 s94, s12, s80
        s_addc_u32 s95, s13, s81
        global_load_dword v24, v253, s[94:95]
        s_add_u32 s96, s14, s80
        s_addc_u32 s97, s15, s81
        global_load_dword v27, v254, s[96:97]
        s_mul_i32 s80, s34, 2
        s_add_u32 s80, s64, s80
        s_addc_u32 s81, s65, 0
        s_add_u32 s98, s8, s80
        s_addc_u32 s99, s9, s81
        global_load_dword v22, v253, s[98:99]
        s_add_u32 s100, s12, s80
        s_addc_u32 s101, s13, s81
        global_load_dword v25, v253, s[100:101]
        s_add_u32 s102, s14, s80
        s_addc_u32 s103, s15, s81
        global_load_dword v28, v254, s[102:103]
        global_load_dword v41, v43, s[14:15]
.Lrconvset:
        // column c of a token in the tile: (c / 8) * 256 bytes, then the lane slot of c mod 8
        // in the order the products read, 0 2 1 3 4 6 5 7, two bytes each
        s_cmp_eq_u32 s72, 0
        s_cbranch_scc1 .Lrtileset
        s_cmp_eq_u64 s[70:71], 0
        s_cbranch_scc1 .Lrtileset
        v_lshrrev_b32 v255, 3, v0
        v_lshlrev_b32 v255, 8, v255
        v_and_b32 v61, 4, v0
        v_and_b32 v62, 1, v0
        v_lshlrev_b32 v62, 1, v62
        v_bfe_u32 v63, v0, 1, 1
        v_or3_b32 v61, v61, v62, v63
        v_lshlrev_b32 v61, 1, v61
        v_add_u32 v255, v255, v61
        // and this workgroup's head, 128 columns on from the run's first: 32 bytes a column
        s_lshl_b32 s73, s27, 5
        v_add_u32 v255, s73, v255
.Lrtileset:
        s_cmp_eq_u64 s[56:57], 0
        s_cbranch_scc1 .Lrcoefficients
        global_load_dword v56, v42, s[56:57]
        global_load_dword v57, v42, s[58:59]
.Lrcoefficients:
        s_cmp_eq_u64 s[52:53], 0
        s_cbranch_scc1 .Lrweight
        v_lshlrev_b32 v52, 2, v0
        global_load_dword v2, v52, s[48:49]
.Lrweight:
        global_load_dword v33, v4, s[16:17]
        global_load_dword v34, v4, s[18:19]
        s_cmp_eq_u32 s72, 0
        s_cbranch_scc0 .Lrvalue0
        global_load_dword v58, v43, s[14:15]
.Lrvalue0:
        s_cmp_eq_u64 s[52:53], 0
        s_cbranch_scc1 .Lrgate0
        global_load_dword v59, v1, s[50:51]
.Lrgate0:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lrtoken:
        s_cmp_eq_u32 s72, 0
        s_cbranch_scc1 .Lrconvdone
        s_wait_loadcnt 0x0
        v_mul_f32 v85, v20, v29
        v_fmac_f32 v85, v21, v30
        v_fmac_f32 v85, v22, v31
        v_fmac_f32 v85, v17, v32
        v_mul_f32 v88, 0x3fb8aa3b, v85
        v_xor_b32 v88, 0x80000000, v88
        v_exp_f32 v88, v88
        s_nop 1
        v_add_f32 v88, 1.0, v88
        v_rcp_f32 v88, v88
        s_nop 1
        v_mul_f32 v85, v85, v88
        v_mov_b32 v20, v21
        v_mov_b32 v21, v22
        v_mov_b32 v22, v17
        v_mul_f32 v86, v23, v37
        v_fmac_f32 v86, v24, v38
        v_fmac_f32 v86, v25, v39
        v_fmac_f32 v86, v16, v40
        v_mul_f32 v88, 0x3fb8aa3b, v86
        v_xor_b32 v88, 0x80000000, v88
        v_exp_f32 v88, v88
        s_nop 1
        v_add_f32 v88, 1.0, v88
        v_rcp_f32 v88, v88
        s_nop 1
        v_mul_f32 v86, v86, v88
        v_mov_b32 v23, v24
        v_mov_b32 v24, v25
        v_mov_b32 v25, v16
        v_mul_f32 v87, v26, v9
        v_fmac_f32 v87, v27, v10
        v_fmac_f32 v87, v28, v11
        v_fmac_f32 v87, v41, v12
        v_mul_f32 v88, 0x3fb8aa3b, v87
        v_xor_b32 v88, 0x80000000, v88
        v_exp_f32 v88, v88
        s_nop 1
        v_add_f32 v88, 1.0, v88
        v_rcp_f32 v88, v88
        s_nop 1
        v_mul_f32 v87, v87, v88
        v_mov_b32 v26, v27
        v_mov_b32 v27, v28
        v_mov_b32 v28, v41
        // the query's and the key's length over the head: each wave's sum to the segment
        v_lshrrev_b32 v94, 5, v0
        v_lshlrev_b32 v94, 2, v94
        v_and_b32 v96, 31, v0
        v_mul_f32 v92, v85, v85
        v_add_f32 v92, v92, v92 row_shr:1 bound_ctrl:0
        v_add_f32 v92, v92, v92 row_shr:2 bound_ctrl:0
        v_add_f32 v92, v92, v92 row_shr:4 bound_ctrl:0
        v_add_f32 v92, v92, v92 row_shr:8 bound_ctrl:0
        v_readlane_b32 s73, v92, 15
        s_wait_alu 0xf1ff
        v_mov_b32 v93, s73
        v_add_f32 v92, v92, v93
        v_readlane_b32 s73, v92, 31
        s_wait_alu 0xf1ff
        v_mov_b32 v95, s73
        v_cmp_eq_u32 vcc_lo, 0, v96
        s_and_saveexec_b32 s80, vcc_lo
        ds_store_b32 v94, v95 offset:16
        s_mov_b32 exec_lo, s80
        v_mul_f32 v92, v86, v86
        v_add_f32 v92, v92, v92 row_shr:1 bound_ctrl:0
        v_add_f32 v92, v92, v92 row_shr:2 bound_ctrl:0
        v_add_f32 v92, v92, v92 row_shr:4 bound_ctrl:0
        v_add_f32 v92, v92, v92 row_shr:8 bound_ctrl:0
        v_readlane_b32 s73, v92, 15
        s_wait_alu 0xf1ff
        v_mov_b32 v93, s73
        v_add_f32 v92, v92, v93
        v_readlane_b32 s73, v92, 31
        s_wait_alu 0xf1ff
        v_mov_b32 v95, s73
        v_cmp_eq_u32 vcc_lo, 0, v96
        s_and_saveexec_b32 s80, vcc_lo
        ds_store_b32 v94, v95 offset:32
        s_mov_b32 exec_lo, s80
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        v_mov_b32 v97, 0
        v_mov_b32 v98, 0
        ds_load_b32 v99, v97 offset:16
        s_wait_dscnt 0x0
        v_add_f32 v98, v98, v99
        ds_load_b32 v99, v97 offset:20
        s_wait_dscnt 0x0
        v_add_f32 v98, v98, v99
        ds_load_b32 v99, v97 offset:24
        s_wait_dscnt 0x0
        v_add_f32 v98, v98, v99
        ds_load_b32 v99, v97 offset:28
        s_wait_dscnt 0x0
        v_add_f32 v98, v98, v99
        // the divisor clamped from below by epsilon, as the convolution clamps it
        v_sqrt_f32 v98, v98
        v_max_f32 v98, s40, v98
        v_rcp_f32 v98, v98
        s_nop 1
        v_mov_b32 v100, 0x3db504f3
        v_mul_f32 v98, v100, v98
        v_mul_f32 v85, v98, v85
        v_mov_b32 v97, 0
        v_mov_b32 v98, 0
        ds_load_b32 v99, v97 offset:32
        s_wait_dscnt 0x0
        v_add_f32 v98, v98, v99
        ds_load_b32 v99, v97 offset:36
        s_wait_dscnt 0x0
        v_add_f32 v98, v98, v99
        ds_load_b32 v99, v97 offset:40
        s_wait_dscnt 0x0
        v_add_f32 v98, v98, v99
        ds_load_b32 v99, v97 offset:44
        s_wait_dscnt 0x0
        v_add_f32 v98, v98, v99
        // the divisor clamped from below by epsilon, as the convolution clamps it
        v_sqrt_f32 v98, v98
        v_max_f32 v98, s40, v98
        v_rcp_f32 v98, v98
        s_nop 1
        v_mov_b32 v100, 1.0
        v_mul_f32 v98, v100, v98
        v_mul_f32 v86, v98, v86
        v_mov_b32 v16, v86
        v_mov_b32 v17, v85
        v_mov_b32 v7, v87
.Lrconvdone:
        // this token's rows into its half of the segment, then every thread reads them
        s_wait_alu 0xfffe
        s_lshl_b32 s45, s42, 10
        s_wait_alu 0xfffe
        s_add_u32 s45, s45, 64
        s_wait_alu 0xfffe
        v_add_u32 v35, s45, v18
        s_wait_loadcnt 0x0
        ds_store_b32 v35, v16
        ds_store_b32 v35, v17 offset:512
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        v_mov_b32 v36, s45
        v_mov_b32 v5, v33
        v_mov_b32 v6, v34
        // a walk that convolves its own inputs already holds this token's value (S22)
        s_cmp_eq_u32 s72, 0
        s_cbranch_scc0 .Lrvalued
        v_mov_b32 v7, v58
.Lrvalued:
        s_cmp_eq_u64 s[56:57], 0
        s_cbranch_scc1 .Lrgiven
        // past twenty the exponent overflows and the softplus is its own argument
        v_add_f32 v61, v5, v56
        v_mul_f32 v62, 0x3fb8aa3b, v61
        v_exp_f32 v62, v62
        s_nop 1
        v_add_f32 v62, 1.0, v62
        v_log_f32 v62, v62
        s_nop 1
        v_mul_f32 v62, 0x3f317218, v62
        v_cmp_gt_f32 vcc_lo, v61, 0x41a00000
        s_wait_alu 0xfffd
        v_cndmask_b32 v62, v62, v61, vcc_lo
        v_mul_f32 v5, v62, v57
        // and the logistic of the write projection
        v_mul_f32 v63, 0x3fb8aa3b, v6
        v_xor_b32 v63, 0x80000000, v63
        v_exp_f32 v63, v63
        s_nop 1
        v_add_f32 v63, 1.0, v63
        v_rcp_f32 v6, v63
        s_nop 1
.Lrgiven:
        v_mul_f32 v5, 0x3fb8aa3b, v5
        v_exp_f32 v5, v5
        s_nop 1
        v_mov_b32 v13, v59
        // the next token's elements, while this one is walked
        s_add_u32 s54, s33, 1
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s54, s29
        s_cbranch_scc0 .Lrnext
        s_cmp_eq_u32 s72, 0
        s_cbranch_scc1 .Lrnoprefetch
        v_add_u32 v89, s34, v43
        global_load_dword v41, v89, s[14:15]
.Lrnoprefetch:
        s_add_u32 s55, s21, s30
        s_wait_alu 0xfffe
        s_lshl_b32 s55, s55, 2
        s_wait_alu 0xfffe
        v_add_u32 v19, s55, v18
        global_load_dword v16, v19, s[12:13]
        global_load_dword v17, v19, s[8:9]
        v_add_u32 v93, s36, v4
        v_add_u32 v94, s34, v43
        v_add_u32 v95, s35, v1
        global_load_dword v33, v93, s[16:17]
        global_load_dword v34, v93, s[18:19]
        s_cmp_eq_u32 s72, 0
        s_cbranch_scc0 .Lrvalue
        global_load_dword v58, v94, s[14:15]
.Lrvalue:
        s_cmp_eq_u64 s[52:53], 0
        s_cbranch_scc1 .Lrgate
        global_load_dword v59, v95, s[50:51]
.Lrgate:
.Lrnext:
        // pass one: the decayed read of this row against the key
        v_mov_b32 v8, 0
        ds_load_b128 v[61:64], v36 offset:0
        ds_load_b128 v[65:68], v36 offset:16
        ds_load_b128 v[69:72], v36 offset:32
        ds_load_b128 v[73:76], v36 offset:48
        ds_load_b128 v[77:80], v36 offset:64
        ds_load_b128 v[81:84], v36 offset:80
        ds_load_b128 v[85:88], v36 offset:96
        ds_load_b128 v[89:92], v36 offset:112
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        v_fmac_f32 v8, v125, v61
        v_fmac_f32 v8, v126, v62
        v_fmac_f32 v8, v127, v63
        v_fmac_f32 v8, v128, v64
        v_fmac_f32 v8, v129, v65
        v_fmac_f32 v8, v130, v66
        v_fmac_f32 v8, v131, v67
        v_fmac_f32 v8, v132, v68
        v_fmac_f32 v8, v133, v69
        v_fmac_f32 v8, v134, v70
        v_fmac_f32 v8, v135, v71
        v_fmac_f32 v8, v136, v72
        v_fmac_f32 v8, v137, v73
        v_fmac_f32 v8, v138, v74
        v_fmac_f32 v8, v139, v75
        v_fmac_f32 v8, v140, v76
        v_fmac_f32 v8, v141, v77
        v_fmac_f32 v8, v142, v78
        v_fmac_f32 v8, v143, v79
        v_fmac_f32 v8, v144, v80
        v_fmac_f32 v8, v145, v81
        v_fmac_f32 v8, v146, v82
        v_fmac_f32 v8, v147, v83
        v_fmac_f32 v8, v148, v84
        v_fmac_f32 v8, v149, v85
        v_fmac_f32 v8, v150, v86
        v_fmac_f32 v8, v151, v87
        v_fmac_f32 v8, v152, v88
        v_fmac_f32 v8, v153, v89
        v_fmac_f32 v8, v154, v90
        v_fmac_f32 v8, v155, v91
        v_fmac_f32 v8, v156, v92
        ds_load_b128 v[61:64], v36 offset:128
        ds_load_b128 v[65:68], v36 offset:144
        ds_load_b128 v[69:72], v36 offset:160
        ds_load_b128 v[73:76], v36 offset:176
        ds_load_b128 v[77:80], v36 offset:192
        ds_load_b128 v[81:84], v36 offset:208
        ds_load_b128 v[85:88], v36 offset:224
        ds_load_b128 v[89:92], v36 offset:240
        s_wait_dscnt 0x0
        v_fmac_f32 v8, v157, v61
        v_fmac_f32 v8, v158, v62
        v_fmac_f32 v8, v159, v63
        v_fmac_f32 v8, v160, v64
        v_fmac_f32 v8, v161, v65
        v_fmac_f32 v8, v162, v66
        v_fmac_f32 v8, v163, v67
        v_fmac_f32 v8, v164, v68
        v_fmac_f32 v8, v165, v69
        v_fmac_f32 v8, v166, v70
        v_fmac_f32 v8, v167, v71
        v_fmac_f32 v8, v168, v72
        v_fmac_f32 v8, v169, v73
        v_fmac_f32 v8, v170, v74
        v_fmac_f32 v8, v171, v75
        v_fmac_f32 v8, v172, v76
        v_fmac_f32 v8, v173, v77
        v_fmac_f32 v8, v174, v78
        v_fmac_f32 v8, v175, v79
        v_fmac_f32 v8, v176, v80
        v_fmac_f32 v8, v177, v81
        v_fmac_f32 v8, v178, v82
        v_fmac_f32 v8, v179, v83
        v_fmac_f32 v8, v180, v84
        v_fmac_f32 v8, v181, v85
        v_fmac_f32 v8, v182, v86
        v_fmac_f32 v8, v183, v87
        v_fmac_f32 v8, v184, v88
        v_fmac_f32 v8, v185, v89
        v_fmac_f32 v8, v186, v90
        v_fmac_f32 v8, v187, v91
        v_fmac_f32 v8, v188, v92
        ds_load_b128 v[61:64], v36 offset:256
        ds_load_b128 v[65:68], v36 offset:272
        ds_load_b128 v[69:72], v36 offset:288
        ds_load_b128 v[73:76], v36 offset:304
        ds_load_b128 v[77:80], v36 offset:320
        ds_load_b128 v[81:84], v36 offset:336
        ds_load_b128 v[85:88], v36 offset:352
        ds_load_b128 v[89:92], v36 offset:368
        s_wait_dscnt 0x0
        v_fmac_f32 v8, v189, v61
        v_fmac_f32 v8, v190, v62
        v_fmac_f32 v8, v191, v63
        v_fmac_f32 v8, v192, v64
        v_fmac_f32 v8, v193, v65
        v_fmac_f32 v8, v194, v66
        v_fmac_f32 v8, v195, v67
        v_fmac_f32 v8, v196, v68
        v_fmac_f32 v8, v197, v69
        v_fmac_f32 v8, v198, v70
        v_fmac_f32 v8, v199, v71
        v_fmac_f32 v8, v200, v72
        v_fmac_f32 v8, v201, v73
        v_fmac_f32 v8, v202, v74
        v_fmac_f32 v8, v203, v75
        v_fmac_f32 v8, v204, v76
        v_fmac_f32 v8, v205, v77
        v_fmac_f32 v8, v206, v78
        v_fmac_f32 v8, v207, v79
        v_fmac_f32 v8, v208, v80
        v_fmac_f32 v8, v209, v81
        v_fmac_f32 v8, v210, v82
        v_fmac_f32 v8, v211, v83
        v_fmac_f32 v8, v212, v84
        v_fmac_f32 v8, v213, v85
        v_fmac_f32 v8, v214, v86
        v_fmac_f32 v8, v215, v87
        v_fmac_f32 v8, v216, v88
        v_fmac_f32 v8, v217, v89
        v_fmac_f32 v8, v218, v90
        v_fmac_f32 v8, v219, v91
        v_fmac_f32 v8, v220, v92
        ds_load_b128 v[61:64], v36 offset:384
        ds_load_b128 v[65:68], v36 offset:400
        ds_load_b128 v[69:72], v36 offset:416
        ds_load_b128 v[73:76], v36 offset:432
        ds_load_b128 v[77:80], v36 offset:448
        ds_load_b128 v[81:84], v36 offset:464
        ds_load_b128 v[85:88], v36 offset:480
        ds_load_b128 v[89:92], v36 offset:496
        s_wait_dscnt 0x0
        v_fmac_f32 v8, v221, v61
        v_fmac_f32 v8, v222, v62
        v_fmac_f32 v8, v223, v63
        v_fmac_f32 v8, v224, v64
        v_fmac_f32 v8, v225, v65
        v_fmac_f32 v8, v226, v66
        v_fmac_f32 v8, v227, v67
        v_fmac_f32 v8, v228, v68
        v_fmac_f32 v8, v229, v69
        v_fmac_f32 v8, v230, v70
        v_fmac_f32 v8, v231, v71
        v_fmac_f32 v8, v232, v72
        v_fmac_f32 v8, v233, v73
        v_fmac_f32 v8, v234, v74
        v_fmac_f32 v8, v235, v75
        v_fmac_f32 v8, v236, v76
        v_fmac_f32 v8, v237, v77
        v_fmac_f32 v8, v238, v78
        v_fmac_f32 v8, v239, v79
        v_fmac_f32 v8, v240, v80
        v_fmac_f32 v8, v241, v81
        v_fmac_f32 v8, v242, v82
        v_fmac_f32 v8, v243, v83
        v_fmac_f32 v8, v244, v84
        v_fmac_f32 v8, v245, v85
        v_fmac_f32 v8, v246, v86
        v_fmac_f32 v8, v247, v87
        v_fmac_f32 v8, v248, v88
        v_fmac_f32 v8, v249, v89
        v_fmac_f32 v8, v250, v90
        v_fmac_f32 v8, v251, v91
        v_fmac_f32 v8, v252, v92
        v_mul_f32 v8, v5, v8
        v_sub_f32 v14, v7, v8
        v_mul_f32 v14, v6, v14
        // pass two: decay the row, add the rank-one term, read it back with the query
        v_mov_b32 v15, 0
        ds_load_b128 v[61:64], v36 offset:0
        ds_load_b128 v[93:96], v36 offset:512
        ds_load_b128 v[65:68], v36 offset:16
        ds_load_b128 v[97:100], v36 offset:528
        ds_load_b128 v[69:72], v36 offset:32
        ds_load_b128 v[101:104], v36 offset:544
        ds_load_b128 v[73:76], v36 offset:48
        ds_load_b128 v[105:108], v36 offset:560
        ds_load_b128 v[77:80], v36 offset:64
        ds_load_b128 v[109:112], v36 offset:576
        ds_load_b128 v[81:84], v36 offset:80
        ds_load_b128 v[113:116], v36 offset:592
        ds_load_b128 v[85:88], v36 offset:96
        ds_load_b128 v[117:120], v36 offset:608
        ds_load_b128 v[89:92], v36 offset:112
        ds_load_b128 v[121:124], v36 offset:624
        s_wait_dscnt 0x0
        v_mul_f32 v125, v5, v125
        v_fmac_f32 v125, v14, v61
        v_mul_f32 v126, v5, v126
        v_fmac_f32 v126, v14, v62
        v_mul_f32 v127, v5, v127
        v_fmac_f32 v127, v14, v63
        v_mul_f32 v128, v5, v128
        v_fmac_f32 v128, v14, v64
        v_mul_f32 v129, v5, v129
        v_fmac_f32 v129, v14, v65
        v_mul_f32 v130, v5, v130
        v_fmac_f32 v130, v14, v66
        v_mul_f32 v131, v5, v131
        v_fmac_f32 v131, v14, v67
        v_mul_f32 v132, v5, v132
        v_fmac_f32 v132, v14, v68
        v_mul_f32 v133, v5, v133
        v_fmac_f32 v133, v14, v69
        v_mul_f32 v134, v5, v134
        v_fmac_f32 v134, v14, v70
        v_mul_f32 v135, v5, v135
        v_fmac_f32 v135, v14, v71
        v_mul_f32 v136, v5, v136
        v_fmac_f32 v136, v14, v72
        v_mul_f32 v137, v5, v137
        v_fmac_f32 v137, v14, v73
        v_mul_f32 v138, v5, v138
        v_fmac_f32 v138, v14, v74
        v_mul_f32 v139, v5, v139
        v_fmac_f32 v139, v14, v75
        v_mul_f32 v140, v5, v140
        v_fmac_f32 v140, v14, v76
        v_mul_f32 v141, v5, v141
        v_fmac_f32 v141, v14, v77
        v_mul_f32 v142, v5, v142
        v_fmac_f32 v142, v14, v78
        v_mul_f32 v143, v5, v143
        v_fmac_f32 v143, v14, v79
        v_mul_f32 v144, v5, v144
        v_fmac_f32 v144, v14, v80
        v_mul_f32 v145, v5, v145
        v_fmac_f32 v145, v14, v81
        v_mul_f32 v146, v5, v146
        v_fmac_f32 v146, v14, v82
        v_mul_f32 v147, v5, v147
        v_fmac_f32 v147, v14, v83
        v_mul_f32 v148, v5, v148
        v_fmac_f32 v148, v14, v84
        v_mul_f32 v149, v5, v149
        v_fmac_f32 v149, v14, v85
        v_mul_f32 v150, v5, v150
        v_fmac_f32 v150, v14, v86
        v_mul_f32 v151, v5, v151
        v_fmac_f32 v151, v14, v87
        v_mul_f32 v152, v5, v152
        v_fmac_f32 v152, v14, v88
        v_mul_f32 v153, v5, v153
        v_fmac_f32 v153, v14, v89
        v_mul_f32 v154, v5, v154
        v_fmac_f32 v154, v14, v90
        v_mul_f32 v155, v5, v155
        v_fmac_f32 v155, v14, v91
        v_mul_f32 v156, v5, v156
        v_fmac_f32 v156, v14, v92
        v_fmac_f32 v15, v125, v93
        v_fmac_f32 v15, v126, v94
        v_fmac_f32 v15, v127, v95
        v_fmac_f32 v15, v128, v96
        v_fmac_f32 v15, v129, v97
        v_fmac_f32 v15, v130, v98
        v_fmac_f32 v15, v131, v99
        v_fmac_f32 v15, v132, v100
        v_fmac_f32 v15, v133, v101
        v_fmac_f32 v15, v134, v102
        v_fmac_f32 v15, v135, v103
        v_fmac_f32 v15, v136, v104
        v_fmac_f32 v15, v137, v105
        v_fmac_f32 v15, v138, v106
        v_fmac_f32 v15, v139, v107
        v_fmac_f32 v15, v140, v108
        v_fmac_f32 v15, v141, v109
        v_fmac_f32 v15, v142, v110
        v_fmac_f32 v15, v143, v111
        v_fmac_f32 v15, v144, v112
        v_fmac_f32 v15, v145, v113
        v_fmac_f32 v15, v146, v114
        v_fmac_f32 v15, v147, v115
        v_fmac_f32 v15, v148, v116
        v_fmac_f32 v15, v149, v117
        v_fmac_f32 v15, v150, v118
        v_fmac_f32 v15, v151, v119
        v_fmac_f32 v15, v152, v120
        v_fmac_f32 v15, v153, v121
        v_fmac_f32 v15, v154, v122
        v_fmac_f32 v15, v155, v123
        v_fmac_f32 v15, v156, v124
        ds_load_b128 v[61:64], v36 offset:128
        ds_load_b128 v[93:96], v36 offset:640
        ds_load_b128 v[65:68], v36 offset:144
        ds_load_b128 v[97:100], v36 offset:656
        ds_load_b128 v[69:72], v36 offset:160
        ds_load_b128 v[101:104], v36 offset:672
        ds_load_b128 v[73:76], v36 offset:176
        ds_load_b128 v[105:108], v36 offset:688
        ds_load_b128 v[77:80], v36 offset:192
        ds_load_b128 v[109:112], v36 offset:704
        ds_load_b128 v[81:84], v36 offset:208
        ds_load_b128 v[113:116], v36 offset:720
        ds_load_b128 v[85:88], v36 offset:224
        ds_load_b128 v[117:120], v36 offset:736
        ds_load_b128 v[89:92], v36 offset:240
        ds_load_b128 v[121:124], v36 offset:752
        s_wait_dscnt 0x0
        v_mul_f32 v157, v5, v157
        v_fmac_f32 v157, v14, v61
        v_mul_f32 v158, v5, v158
        v_fmac_f32 v158, v14, v62
        v_mul_f32 v159, v5, v159
        v_fmac_f32 v159, v14, v63
        v_mul_f32 v160, v5, v160
        v_fmac_f32 v160, v14, v64
        v_mul_f32 v161, v5, v161
        v_fmac_f32 v161, v14, v65
        v_mul_f32 v162, v5, v162
        v_fmac_f32 v162, v14, v66
        v_mul_f32 v163, v5, v163
        v_fmac_f32 v163, v14, v67
        v_mul_f32 v164, v5, v164
        v_fmac_f32 v164, v14, v68
        v_mul_f32 v165, v5, v165
        v_fmac_f32 v165, v14, v69
        v_mul_f32 v166, v5, v166
        v_fmac_f32 v166, v14, v70
        v_mul_f32 v167, v5, v167
        v_fmac_f32 v167, v14, v71
        v_mul_f32 v168, v5, v168
        v_fmac_f32 v168, v14, v72
        v_mul_f32 v169, v5, v169
        v_fmac_f32 v169, v14, v73
        v_mul_f32 v170, v5, v170
        v_fmac_f32 v170, v14, v74
        v_mul_f32 v171, v5, v171
        v_fmac_f32 v171, v14, v75
        v_mul_f32 v172, v5, v172
        v_fmac_f32 v172, v14, v76
        v_mul_f32 v173, v5, v173
        v_fmac_f32 v173, v14, v77
        v_mul_f32 v174, v5, v174
        v_fmac_f32 v174, v14, v78
        v_mul_f32 v175, v5, v175
        v_fmac_f32 v175, v14, v79
        v_mul_f32 v176, v5, v176
        v_fmac_f32 v176, v14, v80
        v_mul_f32 v177, v5, v177
        v_fmac_f32 v177, v14, v81
        v_mul_f32 v178, v5, v178
        v_fmac_f32 v178, v14, v82
        v_mul_f32 v179, v5, v179
        v_fmac_f32 v179, v14, v83
        v_mul_f32 v180, v5, v180
        v_fmac_f32 v180, v14, v84
        v_mul_f32 v181, v5, v181
        v_fmac_f32 v181, v14, v85
        v_mul_f32 v182, v5, v182
        v_fmac_f32 v182, v14, v86
        v_mul_f32 v183, v5, v183
        v_fmac_f32 v183, v14, v87
        v_mul_f32 v184, v5, v184
        v_fmac_f32 v184, v14, v88
        v_mul_f32 v185, v5, v185
        v_fmac_f32 v185, v14, v89
        v_mul_f32 v186, v5, v186
        v_fmac_f32 v186, v14, v90
        v_mul_f32 v187, v5, v187
        v_fmac_f32 v187, v14, v91
        v_mul_f32 v188, v5, v188
        v_fmac_f32 v188, v14, v92
        v_fmac_f32 v15, v157, v93
        v_fmac_f32 v15, v158, v94
        v_fmac_f32 v15, v159, v95
        v_fmac_f32 v15, v160, v96
        v_fmac_f32 v15, v161, v97
        v_fmac_f32 v15, v162, v98
        v_fmac_f32 v15, v163, v99
        v_fmac_f32 v15, v164, v100
        v_fmac_f32 v15, v165, v101
        v_fmac_f32 v15, v166, v102
        v_fmac_f32 v15, v167, v103
        v_fmac_f32 v15, v168, v104
        v_fmac_f32 v15, v169, v105
        v_fmac_f32 v15, v170, v106
        v_fmac_f32 v15, v171, v107
        v_fmac_f32 v15, v172, v108
        v_fmac_f32 v15, v173, v109
        v_fmac_f32 v15, v174, v110
        v_fmac_f32 v15, v175, v111
        v_fmac_f32 v15, v176, v112
        v_fmac_f32 v15, v177, v113
        v_fmac_f32 v15, v178, v114
        v_fmac_f32 v15, v179, v115
        v_fmac_f32 v15, v180, v116
        v_fmac_f32 v15, v181, v117
        v_fmac_f32 v15, v182, v118
        v_fmac_f32 v15, v183, v119
        v_fmac_f32 v15, v184, v120
        v_fmac_f32 v15, v185, v121
        v_fmac_f32 v15, v186, v122
        v_fmac_f32 v15, v187, v123
        v_fmac_f32 v15, v188, v124
        ds_load_b128 v[61:64], v36 offset:256
        ds_load_b128 v[93:96], v36 offset:768
        ds_load_b128 v[65:68], v36 offset:272
        ds_load_b128 v[97:100], v36 offset:784
        ds_load_b128 v[69:72], v36 offset:288
        ds_load_b128 v[101:104], v36 offset:800
        ds_load_b128 v[73:76], v36 offset:304
        ds_load_b128 v[105:108], v36 offset:816
        ds_load_b128 v[77:80], v36 offset:320
        ds_load_b128 v[109:112], v36 offset:832
        ds_load_b128 v[81:84], v36 offset:336
        ds_load_b128 v[113:116], v36 offset:848
        ds_load_b128 v[85:88], v36 offset:352
        ds_load_b128 v[117:120], v36 offset:864
        ds_load_b128 v[89:92], v36 offset:368
        ds_load_b128 v[121:124], v36 offset:880
        s_wait_dscnt 0x0
        v_mul_f32 v189, v5, v189
        v_fmac_f32 v189, v14, v61
        v_mul_f32 v190, v5, v190
        v_fmac_f32 v190, v14, v62
        v_mul_f32 v191, v5, v191
        v_fmac_f32 v191, v14, v63
        v_mul_f32 v192, v5, v192
        v_fmac_f32 v192, v14, v64
        v_mul_f32 v193, v5, v193
        v_fmac_f32 v193, v14, v65
        v_mul_f32 v194, v5, v194
        v_fmac_f32 v194, v14, v66
        v_mul_f32 v195, v5, v195
        v_fmac_f32 v195, v14, v67
        v_mul_f32 v196, v5, v196
        v_fmac_f32 v196, v14, v68
        v_mul_f32 v197, v5, v197
        v_fmac_f32 v197, v14, v69
        v_mul_f32 v198, v5, v198
        v_fmac_f32 v198, v14, v70
        v_mul_f32 v199, v5, v199
        v_fmac_f32 v199, v14, v71
        v_mul_f32 v200, v5, v200
        v_fmac_f32 v200, v14, v72
        v_mul_f32 v201, v5, v201
        v_fmac_f32 v201, v14, v73
        v_mul_f32 v202, v5, v202
        v_fmac_f32 v202, v14, v74
        v_mul_f32 v203, v5, v203
        v_fmac_f32 v203, v14, v75
        v_mul_f32 v204, v5, v204
        v_fmac_f32 v204, v14, v76
        v_mul_f32 v205, v5, v205
        v_fmac_f32 v205, v14, v77
        v_mul_f32 v206, v5, v206
        v_fmac_f32 v206, v14, v78
        v_mul_f32 v207, v5, v207
        v_fmac_f32 v207, v14, v79
        v_mul_f32 v208, v5, v208
        v_fmac_f32 v208, v14, v80
        v_mul_f32 v209, v5, v209
        v_fmac_f32 v209, v14, v81
        v_mul_f32 v210, v5, v210
        v_fmac_f32 v210, v14, v82
        v_mul_f32 v211, v5, v211
        v_fmac_f32 v211, v14, v83
        v_mul_f32 v212, v5, v212
        v_fmac_f32 v212, v14, v84
        v_mul_f32 v213, v5, v213
        v_fmac_f32 v213, v14, v85
        v_mul_f32 v214, v5, v214
        v_fmac_f32 v214, v14, v86
        v_mul_f32 v215, v5, v215
        v_fmac_f32 v215, v14, v87
        v_mul_f32 v216, v5, v216
        v_fmac_f32 v216, v14, v88
        v_mul_f32 v217, v5, v217
        v_fmac_f32 v217, v14, v89
        v_mul_f32 v218, v5, v218
        v_fmac_f32 v218, v14, v90
        v_mul_f32 v219, v5, v219
        v_fmac_f32 v219, v14, v91
        v_mul_f32 v220, v5, v220
        v_fmac_f32 v220, v14, v92
        v_fmac_f32 v15, v189, v93
        v_fmac_f32 v15, v190, v94
        v_fmac_f32 v15, v191, v95
        v_fmac_f32 v15, v192, v96
        v_fmac_f32 v15, v193, v97
        v_fmac_f32 v15, v194, v98
        v_fmac_f32 v15, v195, v99
        v_fmac_f32 v15, v196, v100
        v_fmac_f32 v15, v197, v101
        v_fmac_f32 v15, v198, v102
        v_fmac_f32 v15, v199, v103
        v_fmac_f32 v15, v200, v104
        v_fmac_f32 v15, v201, v105
        v_fmac_f32 v15, v202, v106
        v_fmac_f32 v15, v203, v107
        v_fmac_f32 v15, v204, v108
        v_fmac_f32 v15, v205, v109
        v_fmac_f32 v15, v206, v110
        v_fmac_f32 v15, v207, v111
        v_fmac_f32 v15, v208, v112
        v_fmac_f32 v15, v209, v113
        v_fmac_f32 v15, v210, v114
        v_fmac_f32 v15, v211, v115
        v_fmac_f32 v15, v212, v116
        v_fmac_f32 v15, v213, v117
        v_fmac_f32 v15, v214, v118
        v_fmac_f32 v15, v215, v119
        v_fmac_f32 v15, v216, v120
        v_fmac_f32 v15, v217, v121
        v_fmac_f32 v15, v218, v122
        v_fmac_f32 v15, v219, v123
        v_fmac_f32 v15, v220, v124
        ds_load_b128 v[61:64], v36 offset:384
        ds_load_b128 v[93:96], v36 offset:896
        ds_load_b128 v[65:68], v36 offset:400
        ds_load_b128 v[97:100], v36 offset:912
        ds_load_b128 v[69:72], v36 offset:416
        ds_load_b128 v[101:104], v36 offset:928
        ds_load_b128 v[73:76], v36 offset:432
        ds_load_b128 v[105:108], v36 offset:944
        ds_load_b128 v[77:80], v36 offset:448
        ds_load_b128 v[109:112], v36 offset:960
        ds_load_b128 v[81:84], v36 offset:464
        ds_load_b128 v[113:116], v36 offset:976
        ds_load_b128 v[85:88], v36 offset:480
        ds_load_b128 v[117:120], v36 offset:992
        ds_load_b128 v[89:92], v36 offset:496
        ds_load_b128 v[121:124], v36 offset:1008
        s_wait_dscnt 0x0
        v_mul_f32 v221, v5, v221
        v_fmac_f32 v221, v14, v61
        v_mul_f32 v222, v5, v222
        v_fmac_f32 v222, v14, v62
        v_mul_f32 v223, v5, v223
        v_fmac_f32 v223, v14, v63
        v_mul_f32 v224, v5, v224
        v_fmac_f32 v224, v14, v64
        v_mul_f32 v225, v5, v225
        v_fmac_f32 v225, v14, v65
        v_mul_f32 v226, v5, v226
        v_fmac_f32 v226, v14, v66
        v_mul_f32 v227, v5, v227
        v_fmac_f32 v227, v14, v67
        v_mul_f32 v228, v5, v228
        v_fmac_f32 v228, v14, v68
        v_mul_f32 v229, v5, v229
        v_fmac_f32 v229, v14, v69
        v_mul_f32 v230, v5, v230
        v_fmac_f32 v230, v14, v70
        v_mul_f32 v231, v5, v231
        v_fmac_f32 v231, v14, v71
        v_mul_f32 v232, v5, v232
        v_fmac_f32 v232, v14, v72
        v_mul_f32 v233, v5, v233
        v_fmac_f32 v233, v14, v73
        v_mul_f32 v234, v5, v234
        v_fmac_f32 v234, v14, v74
        v_mul_f32 v235, v5, v235
        v_fmac_f32 v235, v14, v75
        v_mul_f32 v236, v5, v236
        v_fmac_f32 v236, v14, v76
        v_mul_f32 v237, v5, v237
        v_fmac_f32 v237, v14, v77
        v_mul_f32 v238, v5, v238
        v_fmac_f32 v238, v14, v78
        v_mul_f32 v239, v5, v239
        v_fmac_f32 v239, v14, v79
        v_mul_f32 v240, v5, v240
        v_fmac_f32 v240, v14, v80
        v_mul_f32 v241, v5, v241
        v_fmac_f32 v241, v14, v81
        v_mul_f32 v242, v5, v242
        v_fmac_f32 v242, v14, v82
        v_mul_f32 v243, v5, v243
        v_fmac_f32 v243, v14, v83
        v_mul_f32 v244, v5, v244
        v_fmac_f32 v244, v14, v84
        v_mul_f32 v245, v5, v245
        v_fmac_f32 v245, v14, v85
        v_mul_f32 v246, v5, v246
        v_fmac_f32 v246, v14, v86
        v_mul_f32 v247, v5, v247
        v_fmac_f32 v247, v14, v87
        v_mul_f32 v248, v5, v248
        v_fmac_f32 v248, v14, v88
        v_mul_f32 v249, v5, v249
        v_fmac_f32 v249, v14, v89
        v_mul_f32 v250, v5, v250
        v_fmac_f32 v250, v14, v90
        v_mul_f32 v251, v5, v251
        v_fmac_f32 v251, v14, v91
        v_mul_f32 v252, v5, v252
        v_fmac_f32 v252, v14, v92
        v_fmac_f32 v15, v221, v93
        v_fmac_f32 v15, v222, v94
        v_fmac_f32 v15, v223, v95
        v_fmac_f32 v15, v224, v96
        v_fmac_f32 v15, v225, v97
        v_fmac_f32 v15, v226, v98
        v_fmac_f32 v15, v227, v99
        v_fmac_f32 v15, v228, v100
        v_fmac_f32 v15, v229, v101
        v_fmac_f32 v15, v230, v102
        v_fmac_f32 v15, v231, v103
        v_fmac_f32 v15, v232, v104
        v_fmac_f32 v15, v233, v105
        v_fmac_f32 v15, v234, v106
        v_fmac_f32 v15, v235, v107
        v_fmac_f32 v15, v236, v108
        v_fmac_f32 v15, v237, v109
        v_fmac_f32 v15, v238, v110
        v_fmac_f32 v15, v239, v111
        v_fmac_f32 v15, v240, v112
        v_fmac_f32 v15, v241, v113
        v_fmac_f32 v15, v242, v114
        v_fmac_f32 v15, v243, v115
        v_fmac_f32 v15, v244, v116
        v_fmac_f32 v15, v245, v117
        v_fmac_f32 v15, v246, v118
        v_fmac_f32 v15, v247, v119
        v_fmac_f32 v15, v248, v120
        v_fmac_f32 v15, v249, v121
        v_fmac_f32 v15, v250, v122
        v_fmac_f32 v15, v251, v123
        v_fmac_f32 v15, v252, v124
        // The root-mean-square normalization of this head's output, the gate over it and the
        // half-precision form the next product reads all belong to this pass: a workgroup is
        // one head, so the sum they need is its own. A caller that wants none passes no
        // half-precision output and the three are skipped.
        s_cmp_eq_u64 s[52:53], 0
        s_cbranch_scc1 .Lrplain
        v_mul_f32 v44, v15, v15
        v_add_f32 v44, v44, v44 row_shr:1 bound_ctrl:0
        v_add_f32 v44, v44, v44 row_shr:2 bound_ctrl:0
        v_add_f32 v44, v44, v44 row_shr:4 bound_ctrl:0
        v_add_f32 v44, v44, v44 row_shr:8 bound_ctrl:0
        v_readlane_b32 s46, v44, 15
        s_wait_alu 0xf1ff
        v_mov_b32 v45, s46
        v_add_f32 v44, v44, v45
        v_readlane_b32 s46, v44, 31
        v_lshrrev_b32 v46, 5, v0
        v_and_b32 v47, 31, v0
        v_lshlrev_b32 v48, 2, v46
        s_wait_alu 0xf1ff
        v_mov_b32 v49, s46
        v_cmp_eq_u32 vcc_lo, 0, v47
        s_and_saveexec_b32 s47, vcc_lo
        ds_store_b32 v48, v49
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s47
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        v_mov_b32 v50, 0
        v_mov_b32 v51, 0
        ds_load_b32 v52, v50 offset:0
        s_wait_dscnt 0x0
        v_add_f32 v51, v51, v52
        ds_load_b32 v52, v50 offset:4
        s_wait_dscnt 0x0
        v_add_f32 v51, v51, v52
        ds_load_b32 v52, v50 offset:8
        s_wait_dscnt 0x0
        v_add_f32 v51, v51, v52
        ds_load_b32 v52, v50 offset:12
        s_wait_dscnt 0x0
        v_add_f32 v51, v51, v52
        v_mul_f32 v51, s41, v51
        v_add_f32 v51, s40, v51
        v_sqrt_f32 v51, v51
        v_rcp_f32 v51, v51
        s_nop 1
        v_mov_b32 v53, v2
        v_mov_b32 v54, v13
        v_mul_f32 v15, v51, v15
        v_mul_f32 v15, v53, v15
        // the gate through its own logistic, times what the normalization produced
        v_mul_f32 v55, 0x3fb8aa3b, v54
        v_xor_b32 v55, 0x80000000, v55
        v_exp_f32 v55, v55
        s_nop 1
        v_add_f32 v55, 1.0, v55
        v_rcp_f32 v55, v55
        s_nop 1
        v_mul_f32 v55, v54, v55
        v_mul_f32 v15, v55, v15
        // the half-precision form, in the order a single mask over a packed word produces
        v_cvt_f16_f32 v53, v15
        v_and_b32 v54, -4, v0
        v_and_b32 v55, 1, v0
        v_lshlrev_b32 v55, 1, v55
        v_bfe_u32 v50, v0, 1, 1
        v_or3_b32 v54, v54, v55, v50
        v_add_u32 v54, s43, v54
        v_lshlrev_b32 v54, 1, v54
        global_store_short v54, v53, s[52:53]
        s_barrier_signal -1
        s_barrier_wait -1
        // only a walk that convolves writes the tile: a fold moves the words of every walk
        s_cmp_eq_u32 s72, 0
        s_cbranch_scc1 .Lrnotile
        s_cmp_eq_u64 s[70:71], 0
        s_cbranch_scc1 .Lrnotile
        v_cvt_f16_f32 v61, v15
        v_cvt_f32_f16 v62, v61
        v_mov_b32 v63, 0
        v_maximum_f32 v63, |v62|, v63
        v_maximum_f32 v63, v63, v63 row_xmask:1
        v_maximum_f32 v63, v63, v63 row_xmask:2
        v_maximum_f32 v63, v63, v63 row_xmask:4
        v_maximum_f32 v63, v63, v63 row_xmask:8
        s_mov_b32 s96, 0x76543210
        s_mov_b32 s97, 0xfedcba98
        s_wait_alu 0xfffe
        v_permlanex16_b32 v64, v63, s96, s97
        v_maximum_f32 v63, v63, v64
        v_add_u32 v63, 0x200000, v63
        v_bfe_u32 v63, v63, 23, 8
        v_subrev_nc_u32 v63, 129, v63
        v_max_i32 v63, 0xffffff81, v63
        v_add_u32 v65, 127, v63
        v_lshlrev_b32 v65, 23, v65
        v_sub_nc_u32 v66, 127, v63
        v_lshlrev_b32 v66, 23, v66
        s_mov_b32 s73, 0x80000000
        v_mul_f32 v67, v66, |v62|
        v_add_f32 v68, v67, v67
        v_rndne_f32 v68, v68
        v_mul_f32 v68, 0.5, v68
        v_rndne_f32 v69, v67
        v_mul_f32 v70, 0.5, v67
        v_rndne_f32 v70, v70
        v_add_f32 v70, v70, v70
        v_minimum_f32 v70, 0x40c00000, v70
        v_cmp_gt_f32 vcc_lo, 4.0, v67
        s_wait_alu 0xfffd
        v_cndmask_b32 v70, v70, v69, vcc_lo
        v_cmp_gt_f32 vcc_lo, 2.0, v67
        s_wait_alu 0xfffd
        v_cndmask_b32 v70, v70, v68, vcc_lo
        v_mul_f32 v70, v65, v70
        s_wait_alu 0xfffe
        v_and_b32 v71, s73, v62
        v_cmp_neq_f32 vcc_lo, 0, v70
        s_wait_alu 0xfffd
        v_cndmask_b32 v71, 0, v71, vcc_lo
        v_or_b32 v62, v70, v71
        v_cvt_pk_rtz_f16_f32 v61, v62, v62
        // token t of the tile, the run's first token (the word's top sixteen bits) plus this
        // one: (t / 16) * columns * 32 + (t mod 16) * 16 bytes, the columns the output's stride
        s_lshr_b32 s73, s71, 16
        s_wait_alu 0xfffe
        s_add_u32 s73, s73, s33
        s_wait_alu 0xfffe
        s_lshr_b32 s80, s73, 4
        s_mul_i32 s80, s80, s31
        s_lshl_b32 s80, s80, 5
        s_and_b32 s81, s73, 15
        s_lshl_b32 s81, s81, 4
        s_add_u32 s80, s80, s81
        s_and_b32 s83, s71, 0xffff
        s_add_u32 s82, s70, s80
        s_addc_u32 s83, s83, 0
        global_store_short v255, v61, s[82:83]
.Lrnotile:
.Lrplain:
        global_store_dword v1, v15, s[4:5]
        // the next token of the chunk, on the same state, read where it was written
        // the next token's rows go into the other half of the segment
        s_xor_b32 s42, s42, 1
        s_add_u32 s21, s21, s30
        v_add_u32 v43, s34, v43
        v_add_u32 v1, s35, v1
        v_add_u32 v4, s36, v4
        s_add_u32 s33, s33, 1
        s_cmp_lt_u32 s33, s29
        s_cbranch_scc1 .Lrtoken
        s_cmp_eq_u32 s72, 0
        s_cbranch_scc1 .Lrwindowdone
        s_mul_i32 s80, s34, 0
        s_add_u32 s80, s66, s80
        s_addc_u32 s81, s67, 0
        s_add_u32 s86, s8, s80
        s_addc_u32 s87, s9, s81
        global_store_dword v253, v20, s[86:87]
        s_add_u32 s88, s12, s80
        s_addc_u32 s89, s13, s81
        global_store_dword v253, v23, s[88:89]
        s_add_u32 s90, s14, s80
        s_addc_u32 s91, s15, s81
        global_store_dword v254, v26, s[90:91]
        s_mul_i32 s80, s34, 1
        s_add_u32 s80, s66, s80
        s_addc_u32 s81, s67, 0
        s_add_u32 s92, s8, s80
        s_addc_u32 s93, s9, s81
        global_store_dword v253, v21, s[92:93]
        s_add_u32 s94, s12, s80
        s_addc_u32 s95, s13, s81
        global_store_dword v253, v24, s[94:95]
        s_add_u32 s96, s14, s80
        s_addc_u32 s97, s15, s81
        global_store_dword v254, v27, s[96:97]
        s_mul_i32 s80, s34, 2
        s_add_u32 s80, s66, s80
        s_addc_u32 s81, s67, 0
        s_add_u32 s98, s8, s80
        s_addc_u32 s99, s9, s81
        global_store_dword v253, v22, s[98:99]
        s_add_u32 s100, s12, s80
        s_addc_u32 s101, s13, s81
        global_store_dword v253, v25, s[100:101]
        s_add_u32 s102, s14, s80
        s_addc_u32 s103, s15, s81
        global_store_dword v254, v28, s[102:103]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lrwindowdone:
        v_cvt_f16_f32 v18, v125
        v_cvt_f16_f32 v19, v126
        v_pack_b32_f16 v125, v18, v19
        v_cvt_f16_f32 v18, v127
        v_cvt_f16_f32 v19, v128
        v_pack_b32_f16 v126, v18, v19
        v_cvt_f16_f32 v18, v129
        v_cvt_f16_f32 v19, v130
        v_pack_b32_f16 v127, v18, v19
        v_cvt_f16_f32 v18, v131
        v_cvt_f16_f32 v19, v132
        v_pack_b32_f16 v128, v18, v19
        v_cvt_f16_f32 v18, v133
        v_cvt_f16_f32 v19, v134
        v_pack_b32_f16 v129, v18, v19
        v_cvt_f16_f32 v18, v135
        v_cvt_f16_f32 v19, v136
        v_pack_b32_f16 v130, v18, v19
        v_cvt_f16_f32 v18, v137
        v_cvt_f16_f32 v19, v138
        v_pack_b32_f16 v131, v18, v19
        v_cvt_f16_f32 v18, v139
        v_cvt_f16_f32 v19, v140
        v_pack_b32_f16 v132, v18, v19
        v_cvt_f16_f32 v18, v141
        v_cvt_f16_f32 v19, v142
        v_pack_b32_f16 v133, v18, v19
        v_cvt_f16_f32 v18, v143
        v_cvt_f16_f32 v19, v144
        v_pack_b32_f16 v134, v18, v19
        v_cvt_f16_f32 v18, v145
        v_cvt_f16_f32 v19, v146
        v_pack_b32_f16 v135, v18, v19
        v_cvt_f16_f32 v18, v147
        v_cvt_f16_f32 v19, v148
        v_pack_b32_f16 v136, v18, v19
        v_cvt_f16_f32 v18, v149
        v_cvt_f16_f32 v19, v150
        v_pack_b32_f16 v137, v18, v19
        v_cvt_f16_f32 v18, v151
        v_cvt_f16_f32 v19, v152
        v_pack_b32_f16 v138, v18, v19
        v_cvt_f16_f32 v18, v153
        v_cvt_f16_f32 v19, v154
        v_pack_b32_f16 v139, v18, v19
        v_cvt_f16_f32 v18, v155
        v_cvt_f16_f32 v19, v156
        v_pack_b32_f16 v140, v18, v19
        v_cvt_f16_f32 v18, v157
        v_cvt_f16_f32 v19, v158
        v_pack_b32_f16 v141, v18, v19
        v_cvt_f16_f32 v18, v159
        v_cvt_f16_f32 v19, v160
        v_pack_b32_f16 v142, v18, v19
        v_cvt_f16_f32 v18, v161
        v_cvt_f16_f32 v19, v162
        v_pack_b32_f16 v143, v18, v19
        v_cvt_f16_f32 v18, v163
        v_cvt_f16_f32 v19, v164
        v_pack_b32_f16 v144, v18, v19
        v_cvt_f16_f32 v18, v165
        v_cvt_f16_f32 v19, v166
        v_pack_b32_f16 v145, v18, v19
        v_cvt_f16_f32 v18, v167
        v_cvt_f16_f32 v19, v168
        v_pack_b32_f16 v146, v18, v19
        v_cvt_f16_f32 v18, v169
        v_cvt_f16_f32 v19, v170
        v_pack_b32_f16 v147, v18, v19
        v_cvt_f16_f32 v18, v171
        v_cvt_f16_f32 v19, v172
        v_pack_b32_f16 v148, v18, v19
        v_cvt_f16_f32 v18, v173
        v_cvt_f16_f32 v19, v174
        v_pack_b32_f16 v149, v18, v19
        v_cvt_f16_f32 v18, v175
        v_cvt_f16_f32 v19, v176
        v_pack_b32_f16 v150, v18, v19
        v_cvt_f16_f32 v18, v177
        v_cvt_f16_f32 v19, v178
        v_pack_b32_f16 v151, v18, v19
        v_cvt_f16_f32 v18, v179
        v_cvt_f16_f32 v19, v180
        v_pack_b32_f16 v152, v18, v19
        v_cvt_f16_f32 v18, v181
        v_cvt_f16_f32 v19, v182
        v_pack_b32_f16 v153, v18, v19
        v_cvt_f16_f32 v18, v183
        v_cvt_f16_f32 v19, v184
        v_pack_b32_f16 v154, v18, v19
        v_cvt_f16_f32 v18, v185
        v_cvt_f16_f32 v19, v186
        v_pack_b32_f16 v155, v18, v19
        v_cvt_f16_f32 v18, v187
        v_cvt_f16_f32 v19, v188
        v_pack_b32_f16 v156, v18, v19
        v_cvt_f16_f32 v18, v189
        v_cvt_f16_f32 v19, v190
        v_pack_b32_f16 v157, v18, v19
        v_cvt_f16_f32 v18, v191
        v_cvt_f16_f32 v19, v192
        v_pack_b32_f16 v158, v18, v19
        v_cvt_f16_f32 v18, v193
        v_cvt_f16_f32 v19, v194
        v_pack_b32_f16 v159, v18, v19
        v_cvt_f16_f32 v18, v195
        v_cvt_f16_f32 v19, v196
        v_pack_b32_f16 v160, v18, v19
        v_cvt_f16_f32 v18, v197
        v_cvt_f16_f32 v19, v198
        v_pack_b32_f16 v161, v18, v19
        v_cvt_f16_f32 v18, v199
        v_cvt_f16_f32 v19, v200
        v_pack_b32_f16 v162, v18, v19
        v_cvt_f16_f32 v18, v201
        v_cvt_f16_f32 v19, v202
        v_pack_b32_f16 v163, v18, v19
        v_cvt_f16_f32 v18, v203
        v_cvt_f16_f32 v19, v204
        v_pack_b32_f16 v164, v18, v19
        v_cvt_f16_f32 v18, v205
        v_cvt_f16_f32 v19, v206
        v_pack_b32_f16 v165, v18, v19
        v_cvt_f16_f32 v18, v207
        v_cvt_f16_f32 v19, v208
        v_pack_b32_f16 v166, v18, v19
        v_cvt_f16_f32 v18, v209
        v_cvt_f16_f32 v19, v210
        v_pack_b32_f16 v167, v18, v19
        v_cvt_f16_f32 v18, v211
        v_cvt_f16_f32 v19, v212
        v_pack_b32_f16 v168, v18, v19
        v_cvt_f16_f32 v18, v213
        v_cvt_f16_f32 v19, v214
        v_pack_b32_f16 v169, v18, v19
        v_cvt_f16_f32 v18, v215
        v_cvt_f16_f32 v19, v216
        v_pack_b32_f16 v170, v18, v19
        v_cvt_f16_f32 v18, v217
        v_cvt_f16_f32 v19, v218
        v_pack_b32_f16 v171, v18, v19
        v_cvt_f16_f32 v18, v219
        v_cvt_f16_f32 v19, v220
        v_pack_b32_f16 v172, v18, v19
        v_cvt_f16_f32 v18, v221
        v_cvt_f16_f32 v19, v222
        v_pack_b32_f16 v173, v18, v19
        v_cvt_f16_f32 v18, v223
        v_cvt_f16_f32 v19, v224
        v_pack_b32_f16 v174, v18, v19
        v_cvt_f16_f32 v18, v225
        v_cvt_f16_f32 v19, v226
        v_pack_b32_f16 v175, v18, v19
        v_cvt_f16_f32 v18, v227
        v_cvt_f16_f32 v19, v228
        v_pack_b32_f16 v176, v18, v19
        v_cvt_f16_f32 v18, v229
        v_cvt_f16_f32 v19, v230
        v_pack_b32_f16 v177, v18, v19
        v_cvt_f16_f32 v18, v231
        v_cvt_f16_f32 v19, v232
        v_pack_b32_f16 v178, v18, v19
        v_cvt_f16_f32 v18, v233
        v_cvt_f16_f32 v19, v234
        v_pack_b32_f16 v179, v18, v19
        v_cvt_f16_f32 v18, v235
        v_cvt_f16_f32 v19, v236
        v_pack_b32_f16 v180, v18, v19
        v_cvt_f16_f32 v18, v237
        v_cvt_f16_f32 v19, v238
        v_pack_b32_f16 v181, v18, v19
        v_cvt_f16_f32 v18, v239
        v_cvt_f16_f32 v19, v240
        v_pack_b32_f16 v182, v18, v19
        v_cvt_f16_f32 v18, v241
        v_cvt_f16_f32 v19, v242
        v_pack_b32_f16 v183, v18, v19
        v_cvt_f16_f32 v18, v243
        v_cvt_f16_f32 v19, v244
        v_pack_b32_f16 v184, v18, v19
        v_cvt_f16_f32 v18, v245
        v_cvt_f16_f32 v19, v246
        v_pack_b32_f16 v185, v18, v19
        v_cvt_f16_f32 v18, v247
        v_cvt_f16_f32 v19, v248
        v_pack_b32_f16 v186, v18, v19
        v_cvt_f16_f32 v18, v249
        v_cvt_f16_f32 v19, v250
        v_pack_b32_f16 v187, v18, v19
        v_cvt_f16_f32 v18, v251
        v_cvt_f16_f32 v19, v252
        v_pack_b32_f16 v188, v18, v19
        // the state rows staged by their lanes and written whole
        v_and_b32 v20, 31, v0
        v_mul_u32_u24 v18, 240, v20
        v_sub_u32 v18, v3, v18
        v_lshrrev_b32 v21, 5, v0
        v_mul_u32_u24 v21, 8704, v21
        v_add_u32 v21, 2112, v21
        v_lshrrev_b32 v19, 4, v20
        v_mul_u32_u24 v19, 272, v19
        v_and_b32 v22, 15, v20
        v_lshlrev_b32 v22, 4, v22
        v_add3_u32 v19, v21, v19, v22
        v_mul_u32_u24 v20, 272, v20
        v_add_u32 v20, v21, v20
        ds_store_b128 v20, v[125:128] offset:0
        ds_store_b128 v20, v[129:132] offset:16
        ds_store_b128 v20, v[133:136] offset:32
        ds_store_b128 v20, v[137:140] offset:48
        ds_store_b128 v20, v[141:144] offset:64
        ds_store_b128 v20, v[145:148] offset:80
        ds_store_b128 v20, v[149:152] offset:96
        ds_store_b128 v20, v[153:156] offset:112
        ds_store_b128 v20, v[157:160] offset:128
        ds_store_b128 v20, v[161:164] offset:144
        ds_store_b128 v20, v[165:168] offset:160
        ds_store_b128 v20, v[169:172] offset:176
        ds_store_b128 v20, v[173:176] offset:192
        ds_store_b128 v20, v[177:180] offset:208
        ds_store_b128 v20, v[181:184] offset:224
        ds_store_b128 v20, v[185:188] offset:240
        s_wait_dscnt 0x0
        ds_load_b128 v[61:64], v19 offset:0
        ds_load_b128 v[65:68], v19 offset:544
        ds_load_b128 v[69:72], v19 offset:1088
        ds_load_b128 v[73:76], v19 offset:1632
        ds_load_b128 v[77:80], v19 offset:2176
        ds_load_b128 v[81:84], v19 offset:2720
        ds_load_b128 v[85:88], v19 offset:3264
        ds_load_b128 v[89:92], v19 offset:3808
        ds_load_b128 v[93:96], v19 offset:4352
        ds_load_b128 v[97:100], v19 offset:4896
        ds_load_b128 v[101:104], v19 offset:5440
        ds_load_b128 v[105:108], v19 offset:5984
        ds_load_b128 v[109:112], v19 offset:6528
        ds_load_b128 v[113:116], v19 offset:7072
        ds_load_b128 v[117:120], v19 offset:7616
        ds_load_b128 v[121:124], v19 offset:8160
        s_wait_dscnt 0x0
        global_store_dwordx4 v18, v[61:64], s[6:7] offset:0
        global_store_dwordx4 v18, v[65:68], s[6:7] offset:512
        global_store_dwordx4 v18, v[69:72], s[6:7] offset:1024
        global_store_dwordx4 v18, v[73:76], s[6:7] offset:1536
        global_store_dwordx4 v18, v[77:80], s[6:7] offset:2048
        global_store_dwordx4 v18, v[81:84], s[6:7] offset:2560
        global_store_dwordx4 v18, v[85:88], s[6:7] offset:3072
        global_store_dwordx4 v18, v[89:92], s[6:7] offset:3584
        global_store_dwordx4 v18, v[93:96], s[6:7] offset:4096
        global_store_dwordx4 v18, v[97:100], s[6:7] offset:4608
        global_store_dwordx4 v18, v[101:104], s[6:7] offset:5120
        global_store_dwordx4 v18, v[105:108], s[6:7] offset:5632
        global_store_dwordx4 v18, v[109:112], s[6:7] offset:6144
        global_store_dwordx4 v18, v[113:116], s[6:7] offset:6656
        global_store_dwordx4 v18, v[117:120], s[6:7] offset:7168
        global_store_dwordx4 v18, v[121:124], s[6:7] offset:7680
        s_endpgm
