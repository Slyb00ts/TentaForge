// =============================================================================
// File: delta_chunked_gfx1201_v1.s
// Description: Project-owned gfx1201 gated delta rule in chunked form, two workgroups per recurrence head and two values per thread. The state is read twice and written once for a group of sixteen tokens, and everything between is two gram matrices of the group against itself in workgroup memory. That is what takes a prompt off the per-token form, which reads and writes the whole state for every token it sees.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj delta_chunked_gfx1201_v1.s
// =============================================================================

        .text
        // workgroup memory 18688 bytes, 240 registers a thread
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx4 s[12:15], s[0:1], 0x20
        s_load_dwordx4 s[16:19], s[0:1], 0x30
        s_load_dwordx4 s[28:31], s[0:1], 0x40
        s_load_dword s32, s[0:1], 0x50
        s_wait_kmcnt 0x0
        s_lshr_b32 s20, ttmp9, 1
        s_and_b32 s38, ttmp9, 1
        // the recurrence tiles its key heads across its value heads
        v_mov_b32 v138, s20
        v_cvt_f32_u32 v136, s28
        v_rcp_iflag_f32 v136, v136
        s_nop 1
        v_mul_f32 v136, 0x3f7ffffc, v136
        v_cvt_f32_u32 v137, v138
        v_mul_f32 v136, v137, v136
        v_trunc_f32 v136, v136
        v_cvt_u32_f32 v136, v136
        v_mul_lo_u32 v137, s28, v136
        v_sub_u32 v137, v138, v137
        v_cmp_ge_u32 vcc_lo, v137, s28
        v_mov_b32 v138, s28
        v_cndmask_b32 v138, 0, v138, vcc_lo
        v_sub_u32 v137, v137, v138
        v_mov_b32 v138, 1
        v_cndmask_b32 v138, 0, v138, vcc_lo
        v_add_u32 v136, v136, v138
        v_readfirstlane_b32 s26, v137
        s_mul_i32 s21, s26, 128
        s_mul_i32 s27, s20, 128
        s_mul_i32 s22, s27, 128
        s_sub_u32 s23, s29, 1
        // Which pair of values this thread answers and which slice of their rows it holds:
        // four threads to a pair, a quarter of the row each, and their partial sums meet in
        // the permutation network at the end of the pass.
        v_lshrrev_b32 v3, 2, v0
        v_mul_u32_u24 v3, 2, v3
        s_mul_i32 s39, s38, 64
        v_add_u32 v3, s39, v3
        v_and_b32 v4, 3, v0
        v_mov_b32 v1, s22
        v_mul_lo_u32 v2, 128, v3
        v_add_u32 v1, v1, v2
        v_mul_u32_u24 v2, 32, v4
        v_add_u32 v1, v2, v1
        v_lshlrev_b32 v1, 2, v1
        // this thread's own lane of workgroup memory, which is still one element a thread
        v_lshlrev_b32 v2, 2, v0
        // and where in the staged group its slice of the row begins
        v_mul_u32_u24 v5, 2064, v4
        s_mov_b32 s33, 0
.Lgroup:
        // One token per pass, one element per thread. The group is held transposed — the
        // sixteen values of one element together — so the passes below read sixteen of them
        // in one instruction instead of sixteen, and a thread writes its own contiguous run.
        s_add_u32 s35, s33, 0
        s_min_u32 s35, s35, s23
        s_mul_i32 s36, s35, s30
        s_wait_alu 0xfffe
        s_add_u32 s36, s21, s36
        s_wait_alu 0xfffe
        v_add_u32 v136, s36, v0
        v_lshlrev_b32 v136, 2, v136
        global_load_dword v8, v136, s[12:13]
        global_load_dword v40, v136, s[8:9]
        s_add_u32 s35, s33, 1
        s_min_u32 s35, s35, s23
        s_mul_i32 s36, s35, s30
        s_wait_alu 0xfffe
        s_add_u32 s36, s21, s36
        s_wait_alu 0xfffe
        v_add_u32 v136, s36, v0
        v_lshlrev_b32 v136, 2, v136
        global_load_dword v9, v136, s[12:13]
        global_load_dword v41, v136, s[8:9]
        s_add_u32 s35, s33, 2
        s_min_u32 s35, s35, s23
        s_mul_i32 s36, s35, s30
        s_wait_alu 0xfffe
        s_add_u32 s36, s21, s36
        s_wait_alu 0xfffe
        v_add_u32 v136, s36, v0
        v_lshlrev_b32 v136, 2, v136
        global_load_dword v10, v136, s[12:13]
        global_load_dword v42, v136, s[8:9]
        s_add_u32 s35, s33, 3
        s_min_u32 s35, s35, s23
        s_mul_i32 s36, s35, s30
        s_wait_alu 0xfffe
        s_add_u32 s36, s21, s36
        s_wait_alu 0xfffe
        v_add_u32 v136, s36, v0
        v_lshlrev_b32 v136, 2, v136
        global_load_dword v11, v136, s[12:13]
        global_load_dword v43, v136, s[8:9]
        s_add_u32 s35, s33, 4
        s_min_u32 s35, s35, s23
        s_mul_i32 s36, s35, s30
        s_wait_alu 0xfffe
        s_add_u32 s36, s21, s36
        s_wait_alu 0xfffe
        v_add_u32 v136, s36, v0
        v_lshlrev_b32 v136, 2, v136
        global_load_dword v12, v136, s[12:13]
        global_load_dword v44, v136, s[8:9]
        s_add_u32 s35, s33, 5
        s_min_u32 s35, s35, s23
        s_mul_i32 s36, s35, s30
        s_wait_alu 0xfffe
        s_add_u32 s36, s21, s36
        s_wait_alu 0xfffe
        v_add_u32 v136, s36, v0
        v_lshlrev_b32 v136, 2, v136
        global_load_dword v13, v136, s[12:13]
        global_load_dword v45, v136, s[8:9]
        s_add_u32 s35, s33, 6
        s_min_u32 s35, s35, s23
        s_mul_i32 s36, s35, s30
        s_wait_alu 0xfffe
        s_add_u32 s36, s21, s36
        s_wait_alu 0xfffe
        v_add_u32 v136, s36, v0
        v_lshlrev_b32 v136, 2, v136
        global_load_dword v14, v136, s[12:13]
        global_load_dword v46, v136, s[8:9]
        s_add_u32 s35, s33, 7
        s_min_u32 s35, s35, s23
        s_mul_i32 s36, s35, s30
        s_wait_alu 0xfffe
        s_add_u32 s36, s21, s36
        s_wait_alu 0xfffe
        v_add_u32 v136, s36, v0
        v_lshlrev_b32 v136, 2, v136
        global_load_dword v15, v136, s[12:13]
        global_load_dword v47, v136, s[8:9]
        s_add_u32 s35, s33, 8
        s_min_u32 s35, s35, s23
        s_mul_i32 s36, s35, s30
        s_wait_alu 0xfffe
        s_add_u32 s36, s21, s36
        s_wait_alu 0xfffe
        v_add_u32 v136, s36, v0
        v_lshlrev_b32 v136, 2, v136
        global_load_dword v16, v136, s[12:13]
        global_load_dword v48, v136, s[8:9]
        s_add_u32 s35, s33, 9
        s_min_u32 s35, s35, s23
        s_mul_i32 s36, s35, s30
        s_wait_alu 0xfffe
        s_add_u32 s36, s21, s36
        s_wait_alu 0xfffe
        v_add_u32 v136, s36, v0
        v_lshlrev_b32 v136, 2, v136
        global_load_dword v17, v136, s[12:13]
        global_load_dword v49, v136, s[8:9]
        s_add_u32 s35, s33, 10
        s_min_u32 s35, s35, s23
        s_mul_i32 s36, s35, s30
        s_wait_alu 0xfffe
        s_add_u32 s36, s21, s36
        s_wait_alu 0xfffe
        v_add_u32 v136, s36, v0
        v_lshlrev_b32 v136, 2, v136
        global_load_dword v18, v136, s[12:13]
        global_load_dword v50, v136, s[8:9]
        s_add_u32 s35, s33, 11
        s_min_u32 s35, s35, s23
        s_mul_i32 s36, s35, s30
        s_wait_alu 0xfffe
        s_add_u32 s36, s21, s36
        s_wait_alu 0xfffe
        v_add_u32 v136, s36, v0
        v_lshlrev_b32 v136, 2, v136
        global_load_dword v19, v136, s[12:13]
        global_load_dword v51, v136, s[8:9]
        s_add_u32 s35, s33, 12
        s_min_u32 s35, s35, s23
        s_mul_i32 s36, s35, s30
        s_wait_alu 0xfffe
        s_add_u32 s36, s21, s36
        s_wait_alu 0xfffe
        v_add_u32 v136, s36, v0
        v_lshlrev_b32 v136, 2, v136
        global_load_dword v20, v136, s[12:13]
        global_load_dword v52, v136, s[8:9]
        s_add_u32 s35, s33, 13
        s_min_u32 s35, s35, s23
        s_mul_i32 s36, s35, s30
        s_wait_alu 0xfffe
        s_add_u32 s36, s21, s36
        s_wait_alu 0xfffe
        v_add_u32 v136, s36, v0
        v_lshlrev_b32 v136, 2, v136
        global_load_dword v21, v136, s[12:13]
        global_load_dword v53, v136, s[8:9]
        s_add_u32 s35, s33, 14
        s_min_u32 s35, s35, s23
        s_mul_i32 s36, s35, s30
        s_wait_alu 0xfffe
        s_add_u32 s36, s21, s36
        s_wait_alu 0xfffe
        v_add_u32 v136, s36, v0
        v_lshlrev_b32 v136, 2, v136
        global_load_dword v22, v136, s[12:13]
        global_load_dword v54, v136, s[8:9]
        s_add_u32 s35, s33, 15
        s_min_u32 s35, s35, s23
        s_mul_i32 s36, s35, s30
        s_wait_alu 0xfffe
        s_add_u32 s36, s21, s36
        s_wait_alu 0xfffe
        v_add_u32 v136, s36, v0
        v_lshlrev_b32 v136, 2, v136
        global_load_dword v23, v136, s[12:13]
        global_load_dword v55, v136, s[8:9]
        // one wait for all of them, not one for each
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_mul_lo_u32 v136, 64, v0
        // and past the pad of every slice before its own
        v_lshrrev_b32 v137, 5, v0
        v_lshlrev_b32 v137, 4, v137
        v_add_u32 v136, v136, v137
        v_add_u32 v137, 0, v136
        ds_store_b128 v137, v[8:11]
        v_add_u32 v137, 8256, v136
        ds_store_b128 v137, v[40:43]
        v_add_u32 v137, 16, v136
        ds_store_b128 v137, v[12:15]
        v_add_u32 v137, 8272, v136
        ds_store_b128 v137, v[44:47]
        v_add_u32 v137, 32, v136
        ds_store_b128 v137, v[16:19]
        v_add_u32 v137, 8288, v136
        ds_store_b128 v137, v[48:51]
        v_add_u32 v137, 48, v136
        ds_store_b128 v137, v[20:23]
        v_add_u32 v137, 8304, v136
        ds_store_b128 v137, v[52:55]
        // One token to a thread, so the group's decay and write strength cost one memory
        // latency rather than sixteen; the running sum that follows touches no memory.
        v_cmp_lt_u32 vcc_lo, v0, 16
        s_and_saveexec_b32 s34, vcc_lo
        v_add_u32 v136, s33, v0
        v_mov_b32 v137, s29
        v_cmp_lt_u32 vcc_lo, v136, v137
        v_mov_b32 v138, s23
        s_wait_alu 0xfffd
        v_cndmask_b32 v136, v138, v136, vcc_lo
        v_mul_lo_u32 v139, s32, v136
        v_add_u32 v139, s20, v139
        v_lshlrev_b32 v139, 2, v139
        global_load_dword v140, v139, s[16:17]
        global_load_dword v141, v139, s[18:19]
        s_wait_loadcnt 0x0
        // a token past the prompt writes nothing and decays nothing
        v_cndmask_b32 v140, 0, v140, vcc_lo
        v_cndmask_b32 v141, 0, v141, vcc_lo
        v_lshlrev_b32 v142, 2, v0
        v_add_u32 v143, 18560, v142
        ds_store_b32 v143, v140
        v_add_u32 v143, 18624, v142
        ds_store_b32 v143, v141
        // The running sum of the decay is the same sixteen numbers for every token, so each
        // of the sixteen threads reads all of them once and keeps the ones up to its own.
        // Walking them on one thread cost thirty-two workgroup-memory round trips in a row
        // while the other hundred and twenty-seven waited at the barrier behind it.
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        v_mov_b32 v162, 0
        ds_load_b128 v[144:147], v162 offset:18560
        ds_load_b128 v[148:151], v162 offset:18576
        ds_load_b128 v[152:155], v162 offset:18592
        ds_load_b128 v[156:159], v162 offset:18608
        s_wait_dscnt 0x0
        v_mov_b32 v160, v144
        v_cmp_le_u32 vcc_lo, 1, v0
        s_wait_alu 0xfffd
        v_cndmask_b32 v161, 0, v145, vcc_lo
        v_add_f32 v160, v160, v161
        v_cmp_le_u32 vcc_lo, 2, v0
        s_wait_alu 0xfffd
        v_cndmask_b32 v161, 0, v146, vcc_lo
        v_add_f32 v160, v160, v161
        v_cmp_le_u32 vcc_lo, 3, v0
        s_wait_alu 0xfffd
        v_cndmask_b32 v161, 0, v147, vcc_lo
        v_add_f32 v160, v160, v161
        v_cmp_le_u32 vcc_lo, 4, v0
        s_wait_alu 0xfffd
        v_cndmask_b32 v161, 0, v148, vcc_lo
        v_add_f32 v160, v160, v161
        v_cmp_le_u32 vcc_lo, 5, v0
        s_wait_alu 0xfffd
        v_cndmask_b32 v161, 0, v149, vcc_lo
        v_add_f32 v160, v160, v161
        v_cmp_le_u32 vcc_lo, 6, v0
        s_wait_alu 0xfffd
        v_cndmask_b32 v161, 0, v150, vcc_lo
        v_add_f32 v160, v160, v161
        v_cmp_le_u32 vcc_lo, 7, v0
        s_wait_alu 0xfffd
        v_cndmask_b32 v161, 0, v151, vcc_lo
        v_add_f32 v160, v160, v161
        v_cmp_le_u32 vcc_lo, 8, v0
        s_wait_alu 0xfffd
        v_cndmask_b32 v161, 0, v152, vcc_lo
        v_add_f32 v160, v160, v161
        v_cmp_le_u32 vcc_lo, 9, v0
        s_wait_alu 0xfffd
        v_cndmask_b32 v161, 0, v153, vcc_lo
        v_add_f32 v160, v160, v161
        v_cmp_le_u32 vcc_lo, 10, v0
        s_wait_alu 0xfffd
        v_cndmask_b32 v161, 0, v154, vcc_lo
        v_add_f32 v160, v160, v161
        v_cmp_le_u32 vcc_lo, 11, v0
        s_wait_alu 0xfffd
        v_cndmask_b32 v161, 0, v155, vcc_lo
        v_add_f32 v160, v160, v161
        v_cmp_le_u32 vcc_lo, 12, v0
        s_wait_alu 0xfffd
        v_cndmask_b32 v161, 0, v156, vcc_lo
        v_add_f32 v160, v160, v161
        v_cmp_le_u32 vcc_lo, 13, v0
        s_wait_alu 0xfffd
        v_cndmask_b32 v161, 0, v157, vcc_lo
        v_add_f32 v160, v160, v161
        v_cmp_le_u32 vcc_lo, 14, v0
        s_wait_alu 0xfffd
        v_cndmask_b32 v161, 0, v158, vcc_lo
        v_add_f32 v160, v160, v161
        v_cmp_le_u32 vcc_lo, 15, v0
        s_wait_alu 0xfffd
        v_cndmask_b32 v161, 0, v159, vcc_lo
        v_add_f32 v160, v160, v161
        v_add_u32 v143, 18560, v142
        ds_store_b32 v143, v160
        s_mov_b32 exec_lo, s34
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        // the state entering this group, read once, against every key and query in it
        v_mov_b32 v8, 0
        v_mov_b32 v40, 0
        v_mov_b32 v9, 0
        v_mov_b32 v41, 0
        v_mov_b32 v10, 0
        v_mov_b32 v42, 0
        v_mov_b32 v11, 0
        v_mov_b32 v43, 0
        v_mov_b32 v12, 0
        v_mov_b32 v44, 0
        v_mov_b32 v13, 0
        v_mov_b32 v45, 0
        v_mov_b32 v14, 0
        v_mov_b32 v46, 0
        v_mov_b32 v15, 0
        v_mov_b32 v47, 0
        v_mov_b32 v16, 0
        v_mov_b32 v48, 0
        v_mov_b32 v17, 0
        v_mov_b32 v49, 0
        v_mov_b32 v18, 0
        v_mov_b32 v50, 0
        v_mov_b32 v19, 0
        v_mov_b32 v51, 0
        v_mov_b32 v20, 0
        v_mov_b32 v52, 0
        v_mov_b32 v21, 0
        v_mov_b32 v53, 0
        v_mov_b32 v22, 0
        v_mov_b32 v54, 0
        v_mov_b32 v23, 0
        v_mov_b32 v55, 0
        v_mov_b32 v24, 0
        v_mov_b32 v56, 0
        v_mov_b32 v25, 0
        v_mov_b32 v57, 0
        v_mov_b32 v26, 0
        v_mov_b32 v58, 0
        v_mov_b32 v27, 0
        v_mov_b32 v59, 0
        v_mov_b32 v28, 0
        v_mov_b32 v60, 0
        v_mov_b32 v29, 0
        v_mov_b32 v61, 0
        v_mov_b32 v30, 0
        v_mov_b32 v62, 0
        v_mov_b32 v31, 0
        v_mov_b32 v63, 0
        v_mov_b32 v32, 0
        v_mov_b32 v64, 0
        v_mov_b32 v33, 0
        v_mov_b32 v65, 0
        v_mov_b32 v34, 0
        v_mov_b32 v66, 0
        v_mov_b32 v35, 0
        v_mov_b32 v67, 0
        v_mov_b32 v36, 0
        v_mov_b32 v68, 0
        v_mov_b32 v37, 0
        v_mov_b32 v69, 0
        v_mov_b32 v38, 0
        v_mov_b32 v70, 0
        v_mov_b32 v39, 0
        v_mov_b32 v71, 0
        v_mov_b32 v136, v1
        v_mov_b32 v137, v5
        s_mov_b32 s35, 0
        // Two state loads a value are in flight at once, and the second value's run is one
        // row past the first, so it is the same address with an offset on the instruction.
        global_load_dwordx4 v[138:141], v136, s[6:7] offset:0
        global_load_dwordx4 v[216:219], v136, s[6:7] offset:512
.Lproject:
        v_add_u32 v142, 16, v136
        global_load_dwordx4 v[176:179], v142, s[6:7] offset:0
        global_load_dwordx4 v[220:223], v142, s[6:7] offset:512
        // The group's keys and queries for the next element are staged while this one is
        // still being multiplied.
        v_add_u32 v143, 0, v137
        ds_load_b128 v[144:147], v143
        v_add_u32 v143, 8256, v137
        ds_load_b128 v[160:163], v143
        v_add_u32 v143, 16, v137
        ds_load_b128 v[148:151], v143
        v_add_u32 v143, 8272, v137
        ds_load_b128 v[164:167], v143
        v_add_u32 v143, 32, v137
        ds_load_b128 v[152:155], v143
        v_add_u32 v143, 8288, v137
        ds_load_b128 v[168:171], v143
        v_add_u32 v143, 48, v137
        ds_load_b128 v[156:159], v143
        v_add_u32 v143, 8304, v137
        ds_load_b128 v[172:175], v143
        s_wait_loadcnt 0x2
        v_add_u32 v143, 64, v137
        ds_load_b128 v[184:187], v143
        v_add_u32 v143, 8320, v137
        ds_load_b128 v[200:203], v143
        v_add_u32 v143, 80, v137
        ds_load_b128 v[188:191], v143
        v_add_u32 v143, 8336, v137
        ds_load_b128 v[204:207], v143
        v_add_u32 v143, 96, v137
        ds_load_b128 v[192:195], v143
        v_add_u32 v143, 8352, v137
        ds_load_b128 v[208:211], v143
        v_add_u32 v143, 112, v137
        ds_load_b128 v[196:199], v143
        v_add_u32 v143, 8368, v137
        ds_load_b128 v[212:215], v143
        s_wait_dscnt 0x8
        s_wait_kmcnt 0x8
        v_fmac_f32 v8, v138, v144
        v_fmac_f32 v40, v138, v160
        v_fmac_f32 v9, v138, v145
        v_fmac_f32 v41, v138, v161
        v_fmac_f32 v10, v138, v146
        v_fmac_f32 v42, v138, v162
        v_fmac_f32 v11, v138, v147
        v_fmac_f32 v43, v138, v163
        v_fmac_f32 v12, v138, v148
        v_fmac_f32 v44, v138, v164
        v_fmac_f32 v13, v138, v149
        v_fmac_f32 v45, v138, v165
        v_fmac_f32 v14, v138, v150
        v_fmac_f32 v46, v138, v166
        v_fmac_f32 v15, v138, v151
        v_fmac_f32 v47, v138, v167
        v_fmac_f32 v16, v138, v152
        v_fmac_f32 v48, v138, v168
        v_fmac_f32 v17, v138, v153
        v_fmac_f32 v49, v138, v169
        v_fmac_f32 v18, v138, v154
        v_fmac_f32 v50, v138, v170
        v_fmac_f32 v19, v138, v155
        v_fmac_f32 v51, v138, v171
        v_fmac_f32 v20, v138, v156
        v_fmac_f32 v52, v138, v172
        v_fmac_f32 v21, v138, v157
        v_fmac_f32 v53, v138, v173
        v_fmac_f32 v22, v138, v158
        v_fmac_f32 v54, v138, v174
        v_fmac_f32 v23, v138, v159
        v_fmac_f32 v55, v138, v175
        v_fmac_f32 v24, v216, v144
        v_fmac_f32 v56, v216, v160
        v_fmac_f32 v25, v216, v145
        v_fmac_f32 v57, v216, v161
        v_fmac_f32 v26, v216, v146
        v_fmac_f32 v58, v216, v162
        v_fmac_f32 v27, v216, v147
        v_fmac_f32 v59, v216, v163
        v_fmac_f32 v28, v216, v148
        v_fmac_f32 v60, v216, v164
        v_fmac_f32 v29, v216, v149
        v_fmac_f32 v61, v216, v165
        v_fmac_f32 v30, v216, v150
        v_fmac_f32 v62, v216, v166
        v_fmac_f32 v31, v216, v151
        v_fmac_f32 v63, v216, v167
        v_fmac_f32 v32, v216, v152
        v_fmac_f32 v64, v216, v168
        v_fmac_f32 v33, v216, v153
        v_fmac_f32 v65, v216, v169
        v_fmac_f32 v34, v216, v154
        v_fmac_f32 v66, v216, v170
        v_fmac_f32 v35, v216, v155
        v_fmac_f32 v67, v216, v171
        v_fmac_f32 v36, v216, v156
        v_fmac_f32 v68, v216, v172
        v_fmac_f32 v37, v216, v157
        v_fmac_f32 v69, v216, v173
        v_fmac_f32 v38, v216, v158
        v_fmac_f32 v70, v216, v174
        v_fmac_f32 v39, v216, v159
        v_fmac_f32 v71, v216, v175
        v_add_u32 v143, 128, v137
        ds_load_b128 v[144:147], v143
        v_add_u32 v143, 8384, v137
        ds_load_b128 v[160:163], v143
        v_add_u32 v143, 144, v137
        ds_load_b128 v[148:151], v143
        v_add_u32 v143, 8400, v137
        ds_load_b128 v[164:167], v143
        v_add_u32 v143, 160, v137
        ds_load_b128 v[152:155], v143
        v_add_u32 v143, 8416, v137
        ds_load_b128 v[168:171], v143
        v_add_u32 v143, 176, v137
        ds_load_b128 v[156:159], v143
        v_add_u32 v143, 8432, v137
        ds_load_b128 v[172:175], v143
        s_wait_dscnt 0x8
        s_wait_kmcnt 0x8
        v_fmac_f32 v8, v139, v184
        v_fmac_f32 v40, v139, v200
        v_fmac_f32 v9, v139, v185
        v_fmac_f32 v41, v139, v201
        v_fmac_f32 v10, v139, v186
        v_fmac_f32 v42, v139, v202
        v_fmac_f32 v11, v139, v187
        v_fmac_f32 v43, v139, v203
        v_fmac_f32 v12, v139, v188
        v_fmac_f32 v44, v139, v204
        v_fmac_f32 v13, v139, v189
        v_fmac_f32 v45, v139, v205
        v_fmac_f32 v14, v139, v190
        v_fmac_f32 v46, v139, v206
        v_fmac_f32 v15, v139, v191
        v_fmac_f32 v47, v139, v207
        v_fmac_f32 v16, v139, v192
        v_fmac_f32 v48, v139, v208
        v_fmac_f32 v17, v139, v193
        v_fmac_f32 v49, v139, v209
        v_fmac_f32 v18, v139, v194
        v_fmac_f32 v50, v139, v210
        v_fmac_f32 v19, v139, v195
        v_fmac_f32 v51, v139, v211
        v_fmac_f32 v20, v139, v196
        v_fmac_f32 v52, v139, v212
        v_fmac_f32 v21, v139, v197
        v_fmac_f32 v53, v139, v213
        v_fmac_f32 v22, v139, v198
        v_fmac_f32 v54, v139, v214
        v_fmac_f32 v23, v139, v199
        v_fmac_f32 v55, v139, v215
        v_fmac_f32 v24, v217, v184
        v_fmac_f32 v56, v217, v200
        v_fmac_f32 v25, v217, v185
        v_fmac_f32 v57, v217, v201
        v_fmac_f32 v26, v217, v186
        v_fmac_f32 v58, v217, v202
        v_fmac_f32 v27, v217, v187
        v_fmac_f32 v59, v217, v203
        v_fmac_f32 v28, v217, v188
        v_fmac_f32 v60, v217, v204
        v_fmac_f32 v29, v217, v189
        v_fmac_f32 v61, v217, v205
        v_fmac_f32 v30, v217, v190
        v_fmac_f32 v62, v217, v206
        v_fmac_f32 v31, v217, v191
        v_fmac_f32 v63, v217, v207
        v_fmac_f32 v32, v217, v192
        v_fmac_f32 v64, v217, v208
        v_fmac_f32 v33, v217, v193
        v_fmac_f32 v65, v217, v209
        v_fmac_f32 v34, v217, v194
        v_fmac_f32 v66, v217, v210
        v_fmac_f32 v35, v217, v195
        v_fmac_f32 v67, v217, v211
        v_fmac_f32 v36, v217, v196
        v_fmac_f32 v68, v217, v212
        v_fmac_f32 v37, v217, v197
        v_fmac_f32 v69, v217, v213
        v_fmac_f32 v38, v217, v198
        v_fmac_f32 v70, v217, v214
        v_fmac_f32 v39, v217, v199
        v_fmac_f32 v71, v217, v215
        v_add_u32 v143, 192, v137
        ds_load_b128 v[184:187], v143
        v_add_u32 v143, 8448, v137
        ds_load_b128 v[200:203], v143
        v_add_u32 v143, 208, v137
        ds_load_b128 v[188:191], v143
        v_add_u32 v143, 8464, v137
        ds_load_b128 v[204:207], v143
        v_add_u32 v143, 224, v137
        ds_load_b128 v[192:195], v143
        v_add_u32 v143, 8480, v137
        ds_load_b128 v[208:211], v143
        v_add_u32 v143, 240, v137
        ds_load_b128 v[196:199], v143
        v_add_u32 v143, 8496, v137
        ds_load_b128 v[212:215], v143
        s_wait_dscnt 0x8
        s_wait_kmcnt 0x8
        v_fmac_f32 v8, v140, v144
        v_fmac_f32 v40, v140, v160
        v_fmac_f32 v9, v140, v145
        v_fmac_f32 v41, v140, v161
        v_fmac_f32 v10, v140, v146
        v_fmac_f32 v42, v140, v162
        v_fmac_f32 v11, v140, v147
        v_fmac_f32 v43, v140, v163
        v_fmac_f32 v12, v140, v148
        v_fmac_f32 v44, v140, v164
        v_fmac_f32 v13, v140, v149
        v_fmac_f32 v45, v140, v165
        v_fmac_f32 v14, v140, v150
        v_fmac_f32 v46, v140, v166
        v_fmac_f32 v15, v140, v151
        v_fmac_f32 v47, v140, v167
        v_fmac_f32 v16, v140, v152
        v_fmac_f32 v48, v140, v168
        v_fmac_f32 v17, v140, v153
        v_fmac_f32 v49, v140, v169
        v_fmac_f32 v18, v140, v154
        v_fmac_f32 v50, v140, v170
        v_fmac_f32 v19, v140, v155
        v_fmac_f32 v51, v140, v171
        v_fmac_f32 v20, v140, v156
        v_fmac_f32 v52, v140, v172
        v_fmac_f32 v21, v140, v157
        v_fmac_f32 v53, v140, v173
        v_fmac_f32 v22, v140, v158
        v_fmac_f32 v54, v140, v174
        v_fmac_f32 v23, v140, v159
        v_fmac_f32 v55, v140, v175
        v_fmac_f32 v24, v218, v144
        v_fmac_f32 v56, v218, v160
        v_fmac_f32 v25, v218, v145
        v_fmac_f32 v57, v218, v161
        v_fmac_f32 v26, v218, v146
        v_fmac_f32 v58, v218, v162
        v_fmac_f32 v27, v218, v147
        v_fmac_f32 v59, v218, v163
        v_fmac_f32 v28, v218, v148
        v_fmac_f32 v60, v218, v164
        v_fmac_f32 v29, v218, v149
        v_fmac_f32 v61, v218, v165
        v_fmac_f32 v30, v218, v150
        v_fmac_f32 v62, v218, v166
        v_fmac_f32 v31, v218, v151
        v_fmac_f32 v63, v218, v167
        v_fmac_f32 v32, v218, v152
        v_fmac_f32 v64, v218, v168
        v_fmac_f32 v33, v218, v153
        v_fmac_f32 v65, v218, v169
        v_fmac_f32 v34, v218, v154
        v_fmac_f32 v66, v218, v170
        v_fmac_f32 v35, v218, v155
        v_fmac_f32 v67, v218, v171
        v_fmac_f32 v36, v218, v156
        v_fmac_f32 v68, v218, v172
        v_fmac_f32 v37, v218, v157
        v_fmac_f32 v69, v218, v173
        v_fmac_f32 v38, v218, v158
        v_fmac_f32 v70, v218, v174
        v_fmac_f32 v39, v218, v159
        v_fmac_f32 v71, v218, v175
        v_add_u32 v143, 256, v137
        ds_load_b128 v[144:147], v143
        v_add_u32 v143, 8512, v137
        ds_load_b128 v[160:163], v143
        v_add_u32 v143, 272, v137
        ds_load_b128 v[148:151], v143
        v_add_u32 v143, 8528, v137
        ds_load_b128 v[164:167], v143
        v_add_u32 v143, 288, v137
        ds_load_b128 v[152:155], v143
        v_add_u32 v143, 8544, v137
        ds_load_b128 v[168:171], v143
        v_add_u32 v143, 304, v137
        ds_load_b128 v[156:159], v143
        v_add_u32 v143, 8560, v137
        ds_load_b128 v[172:175], v143
        s_wait_dscnt 0x8
        s_wait_kmcnt 0x8
        v_fmac_f32 v8, v141, v184
        v_fmac_f32 v40, v141, v200
        v_fmac_f32 v9, v141, v185
        v_fmac_f32 v41, v141, v201
        v_fmac_f32 v10, v141, v186
        v_fmac_f32 v42, v141, v202
        v_fmac_f32 v11, v141, v187
        v_fmac_f32 v43, v141, v203
        v_fmac_f32 v12, v141, v188
        v_fmac_f32 v44, v141, v204
        v_fmac_f32 v13, v141, v189
        v_fmac_f32 v45, v141, v205
        v_fmac_f32 v14, v141, v190
        v_fmac_f32 v46, v141, v206
        v_fmac_f32 v15, v141, v191
        v_fmac_f32 v47, v141, v207
        v_fmac_f32 v16, v141, v192
        v_fmac_f32 v48, v141, v208
        v_fmac_f32 v17, v141, v193
        v_fmac_f32 v49, v141, v209
        v_fmac_f32 v18, v141, v194
        v_fmac_f32 v50, v141, v210
        v_fmac_f32 v19, v141, v195
        v_fmac_f32 v51, v141, v211
        v_fmac_f32 v20, v141, v196
        v_fmac_f32 v52, v141, v212
        v_fmac_f32 v21, v141, v197
        v_fmac_f32 v53, v141, v213
        v_fmac_f32 v22, v141, v198
        v_fmac_f32 v54, v141, v214
        v_fmac_f32 v23, v141, v199
        v_fmac_f32 v55, v141, v215
        v_fmac_f32 v24, v219, v184
        v_fmac_f32 v56, v219, v200
        v_fmac_f32 v25, v219, v185
        v_fmac_f32 v57, v219, v201
        v_fmac_f32 v26, v219, v186
        v_fmac_f32 v58, v219, v202
        v_fmac_f32 v27, v219, v187
        v_fmac_f32 v59, v219, v203
        v_fmac_f32 v28, v219, v188
        v_fmac_f32 v60, v219, v204
        v_fmac_f32 v29, v219, v189
        v_fmac_f32 v61, v219, v205
        v_fmac_f32 v30, v219, v190
        v_fmac_f32 v62, v219, v206
        v_fmac_f32 v31, v219, v191
        v_fmac_f32 v63, v219, v207
        v_fmac_f32 v32, v219, v192
        v_fmac_f32 v64, v219, v208
        v_fmac_f32 v33, v219, v193
        v_fmac_f32 v65, v219, v209
        v_fmac_f32 v34, v219, v194
        v_fmac_f32 v66, v219, v210
        v_fmac_f32 v35, v219, v195
        v_fmac_f32 v67, v219, v211
        v_fmac_f32 v36, v219, v196
        v_fmac_f32 v68, v219, v212
        v_fmac_f32 v37, v219, v197
        v_fmac_f32 v69, v219, v213
        v_fmac_f32 v38, v219, v198
        v_fmac_f32 v70, v219, v214
        v_fmac_f32 v39, v219, v199
        v_fmac_f32 v71, v219, v215
        v_add_u32 v142, 32, v136
        global_load_dwordx4 v[138:141], v142, s[6:7] offset:0
        global_load_dwordx4 v[216:219], v142, s[6:7] offset:512
        s_wait_loadcnt 0x2
        v_add_u32 v143, 320, v137
        ds_load_b128 v[184:187], v143
        v_add_u32 v143, 8576, v137
        ds_load_b128 v[200:203], v143
        v_add_u32 v143, 336, v137
        ds_load_b128 v[188:191], v143
        v_add_u32 v143, 8592, v137
        ds_load_b128 v[204:207], v143
        v_add_u32 v143, 352, v137
        ds_load_b128 v[192:195], v143
        v_add_u32 v143, 8608, v137
        ds_load_b128 v[208:211], v143
        v_add_u32 v143, 368, v137
        ds_load_b128 v[196:199], v143
        v_add_u32 v143, 8624, v137
        ds_load_b128 v[212:215], v143
        s_wait_dscnt 0x8
        s_wait_kmcnt 0x8
        v_fmac_f32 v8, v176, v144
        v_fmac_f32 v40, v176, v160
        v_fmac_f32 v9, v176, v145
        v_fmac_f32 v41, v176, v161
        v_fmac_f32 v10, v176, v146
        v_fmac_f32 v42, v176, v162
        v_fmac_f32 v11, v176, v147
        v_fmac_f32 v43, v176, v163
        v_fmac_f32 v12, v176, v148
        v_fmac_f32 v44, v176, v164
        v_fmac_f32 v13, v176, v149
        v_fmac_f32 v45, v176, v165
        v_fmac_f32 v14, v176, v150
        v_fmac_f32 v46, v176, v166
        v_fmac_f32 v15, v176, v151
        v_fmac_f32 v47, v176, v167
        v_fmac_f32 v16, v176, v152
        v_fmac_f32 v48, v176, v168
        v_fmac_f32 v17, v176, v153
        v_fmac_f32 v49, v176, v169
        v_fmac_f32 v18, v176, v154
        v_fmac_f32 v50, v176, v170
        v_fmac_f32 v19, v176, v155
        v_fmac_f32 v51, v176, v171
        v_fmac_f32 v20, v176, v156
        v_fmac_f32 v52, v176, v172
        v_fmac_f32 v21, v176, v157
        v_fmac_f32 v53, v176, v173
        v_fmac_f32 v22, v176, v158
        v_fmac_f32 v54, v176, v174
        v_fmac_f32 v23, v176, v159
        v_fmac_f32 v55, v176, v175
        v_fmac_f32 v24, v220, v144
        v_fmac_f32 v56, v220, v160
        v_fmac_f32 v25, v220, v145
        v_fmac_f32 v57, v220, v161
        v_fmac_f32 v26, v220, v146
        v_fmac_f32 v58, v220, v162
        v_fmac_f32 v27, v220, v147
        v_fmac_f32 v59, v220, v163
        v_fmac_f32 v28, v220, v148
        v_fmac_f32 v60, v220, v164
        v_fmac_f32 v29, v220, v149
        v_fmac_f32 v61, v220, v165
        v_fmac_f32 v30, v220, v150
        v_fmac_f32 v62, v220, v166
        v_fmac_f32 v31, v220, v151
        v_fmac_f32 v63, v220, v167
        v_fmac_f32 v32, v220, v152
        v_fmac_f32 v64, v220, v168
        v_fmac_f32 v33, v220, v153
        v_fmac_f32 v65, v220, v169
        v_fmac_f32 v34, v220, v154
        v_fmac_f32 v66, v220, v170
        v_fmac_f32 v35, v220, v155
        v_fmac_f32 v67, v220, v171
        v_fmac_f32 v36, v220, v156
        v_fmac_f32 v68, v220, v172
        v_fmac_f32 v37, v220, v157
        v_fmac_f32 v69, v220, v173
        v_fmac_f32 v38, v220, v158
        v_fmac_f32 v70, v220, v174
        v_fmac_f32 v39, v220, v159
        v_fmac_f32 v71, v220, v175
        v_add_u32 v143, 384, v137
        ds_load_b128 v[144:147], v143
        v_add_u32 v143, 8640, v137
        ds_load_b128 v[160:163], v143
        v_add_u32 v143, 400, v137
        ds_load_b128 v[148:151], v143
        v_add_u32 v143, 8656, v137
        ds_load_b128 v[164:167], v143
        v_add_u32 v143, 416, v137
        ds_load_b128 v[152:155], v143
        v_add_u32 v143, 8672, v137
        ds_load_b128 v[168:171], v143
        v_add_u32 v143, 432, v137
        ds_load_b128 v[156:159], v143
        v_add_u32 v143, 8688, v137
        ds_load_b128 v[172:175], v143
        s_wait_dscnt 0x8
        s_wait_kmcnt 0x8
        v_fmac_f32 v8, v177, v184
        v_fmac_f32 v40, v177, v200
        v_fmac_f32 v9, v177, v185
        v_fmac_f32 v41, v177, v201
        v_fmac_f32 v10, v177, v186
        v_fmac_f32 v42, v177, v202
        v_fmac_f32 v11, v177, v187
        v_fmac_f32 v43, v177, v203
        v_fmac_f32 v12, v177, v188
        v_fmac_f32 v44, v177, v204
        v_fmac_f32 v13, v177, v189
        v_fmac_f32 v45, v177, v205
        v_fmac_f32 v14, v177, v190
        v_fmac_f32 v46, v177, v206
        v_fmac_f32 v15, v177, v191
        v_fmac_f32 v47, v177, v207
        v_fmac_f32 v16, v177, v192
        v_fmac_f32 v48, v177, v208
        v_fmac_f32 v17, v177, v193
        v_fmac_f32 v49, v177, v209
        v_fmac_f32 v18, v177, v194
        v_fmac_f32 v50, v177, v210
        v_fmac_f32 v19, v177, v195
        v_fmac_f32 v51, v177, v211
        v_fmac_f32 v20, v177, v196
        v_fmac_f32 v52, v177, v212
        v_fmac_f32 v21, v177, v197
        v_fmac_f32 v53, v177, v213
        v_fmac_f32 v22, v177, v198
        v_fmac_f32 v54, v177, v214
        v_fmac_f32 v23, v177, v199
        v_fmac_f32 v55, v177, v215
        v_fmac_f32 v24, v221, v184
        v_fmac_f32 v56, v221, v200
        v_fmac_f32 v25, v221, v185
        v_fmac_f32 v57, v221, v201
        v_fmac_f32 v26, v221, v186
        v_fmac_f32 v58, v221, v202
        v_fmac_f32 v27, v221, v187
        v_fmac_f32 v59, v221, v203
        v_fmac_f32 v28, v221, v188
        v_fmac_f32 v60, v221, v204
        v_fmac_f32 v29, v221, v189
        v_fmac_f32 v61, v221, v205
        v_fmac_f32 v30, v221, v190
        v_fmac_f32 v62, v221, v206
        v_fmac_f32 v31, v221, v191
        v_fmac_f32 v63, v221, v207
        v_fmac_f32 v32, v221, v192
        v_fmac_f32 v64, v221, v208
        v_fmac_f32 v33, v221, v193
        v_fmac_f32 v65, v221, v209
        v_fmac_f32 v34, v221, v194
        v_fmac_f32 v66, v221, v210
        v_fmac_f32 v35, v221, v195
        v_fmac_f32 v67, v221, v211
        v_fmac_f32 v36, v221, v196
        v_fmac_f32 v68, v221, v212
        v_fmac_f32 v37, v221, v197
        v_fmac_f32 v69, v221, v213
        v_fmac_f32 v38, v221, v198
        v_fmac_f32 v70, v221, v214
        v_fmac_f32 v39, v221, v199
        v_fmac_f32 v71, v221, v215
        v_add_u32 v143, 448, v137
        ds_load_b128 v[184:187], v143
        v_add_u32 v143, 8704, v137
        ds_load_b128 v[200:203], v143
        v_add_u32 v143, 464, v137
        ds_load_b128 v[188:191], v143
        v_add_u32 v143, 8720, v137
        ds_load_b128 v[204:207], v143
        v_add_u32 v143, 480, v137
        ds_load_b128 v[192:195], v143
        v_add_u32 v143, 8736, v137
        ds_load_b128 v[208:211], v143
        v_add_u32 v143, 496, v137
        ds_load_b128 v[196:199], v143
        v_add_u32 v143, 8752, v137
        ds_load_b128 v[212:215], v143
        s_wait_dscnt 0x8
        s_wait_kmcnt 0x8
        v_fmac_f32 v8, v178, v144
        v_fmac_f32 v40, v178, v160
        v_fmac_f32 v9, v178, v145
        v_fmac_f32 v41, v178, v161
        v_fmac_f32 v10, v178, v146
        v_fmac_f32 v42, v178, v162
        v_fmac_f32 v11, v178, v147
        v_fmac_f32 v43, v178, v163
        v_fmac_f32 v12, v178, v148
        v_fmac_f32 v44, v178, v164
        v_fmac_f32 v13, v178, v149
        v_fmac_f32 v45, v178, v165
        v_fmac_f32 v14, v178, v150
        v_fmac_f32 v46, v178, v166
        v_fmac_f32 v15, v178, v151
        v_fmac_f32 v47, v178, v167
        v_fmac_f32 v16, v178, v152
        v_fmac_f32 v48, v178, v168
        v_fmac_f32 v17, v178, v153
        v_fmac_f32 v49, v178, v169
        v_fmac_f32 v18, v178, v154
        v_fmac_f32 v50, v178, v170
        v_fmac_f32 v19, v178, v155
        v_fmac_f32 v51, v178, v171
        v_fmac_f32 v20, v178, v156
        v_fmac_f32 v52, v178, v172
        v_fmac_f32 v21, v178, v157
        v_fmac_f32 v53, v178, v173
        v_fmac_f32 v22, v178, v158
        v_fmac_f32 v54, v178, v174
        v_fmac_f32 v23, v178, v159
        v_fmac_f32 v55, v178, v175
        v_fmac_f32 v24, v222, v144
        v_fmac_f32 v56, v222, v160
        v_fmac_f32 v25, v222, v145
        v_fmac_f32 v57, v222, v161
        v_fmac_f32 v26, v222, v146
        v_fmac_f32 v58, v222, v162
        v_fmac_f32 v27, v222, v147
        v_fmac_f32 v59, v222, v163
        v_fmac_f32 v28, v222, v148
        v_fmac_f32 v60, v222, v164
        v_fmac_f32 v29, v222, v149
        v_fmac_f32 v61, v222, v165
        v_fmac_f32 v30, v222, v150
        v_fmac_f32 v62, v222, v166
        v_fmac_f32 v31, v222, v151
        v_fmac_f32 v63, v222, v167
        v_fmac_f32 v32, v222, v152
        v_fmac_f32 v64, v222, v168
        v_fmac_f32 v33, v222, v153
        v_fmac_f32 v65, v222, v169
        v_fmac_f32 v34, v222, v154
        v_fmac_f32 v66, v222, v170
        v_fmac_f32 v35, v222, v155
        v_fmac_f32 v67, v222, v171
        v_fmac_f32 v36, v222, v156
        v_fmac_f32 v68, v222, v172
        v_fmac_f32 v37, v222, v157
        v_fmac_f32 v69, v222, v173
        v_fmac_f32 v38, v222, v158
        v_fmac_f32 v70, v222, v174
        v_fmac_f32 v39, v222, v159
        v_fmac_f32 v71, v222, v175
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        v_fmac_f32 v8, v179, v184
        v_fmac_f32 v40, v179, v200
        v_fmac_f32 v9, v179, v185
        v_fmac_f32 v41, v179, v201
        v_fmac_f32 v10, v179, v186
        v_fmac_f32 v42, v179, v202
        v_fmac_f32 v11, v179, v187
        v_fmac_f32 v43, v179, v203
        v_fmac_f32 v12, v179, v188
        v_fmac_f32 v44, v179, v204
        v_fmac_f32 v13, v179, v189
        v_fmac_f32 v45, v179, v205
        v_fmac_f32 v14, v179, v190
        v_fmac_f32 v46, v179, v206
        v_fmac_f32 v15, v179, v191
        v_fmac_f32 v47, v179, v207
        v_fmac_f32 v16, v179, v192
        v_fmac_f32 v48, v179, v208
        v_fmac_f32 v17, v179, v193
        v_fmac_f32 v49, v179, v209
        v_fmac_f32 v18, v179, v194
        v_fmac_f32 v50, v179, v210
        v_fmac_f32 v19, v179, v195
        v_fmac_f32 v51, v179, v211
        v_fmac_f32 v20, v179, v196
        v_fmac_f32 v52, v179, v212
        v_fmac_f32 v21, v179, v197
        v_fmac_f32 v53, v179, v213
        v_fmac_f32 v22, v179, v198
        v_fmac_f32 v54, v179, v214
        v_fmac_f32 v23, v179, v199
        v_fmac_f32 v55, v179, v215
        v_fmac_f32 v24, v223, v184
        v_fmac_f32 v56, v223, v200
        v_fmac_f32 v25, v223, v185
        v_fmac_f32 v57, v223, v201
        v_fmac_f32 v26, v223, v186
        v_fmac_f32 v58, v223, v202
        v_fmac_f32 v27, v223, v187
        v_fmac_f32 v59, v223, v203
        v_fmac_f32 v28, v223, v188
        v_fmac_f32 v60, v223, v204
        v_fmac_f32 v29, v223, v189
        v_fmac_f32 v61, v223, v205
        v_fmac_f32 v30, v223, v190
        v_fmac_f32 v62, v223, v206
        v_fmac_f32 v31, v223, v191
        v_fmac_f32 v63, v223, v207
        v_fmac_f32 v32, v223, v192
        v_fmac_f32 v64, v223, v208
        v_fmac_f32 v33, v223, v193
        v_fmac_f32 v65, v223, v209
        v_fmac_f32 v34, v223, v194
        v_fmac_f32 v66, v223, v210
        v_fmac_f32 v35, v223, v195
        v_fmac_f32 v67, v223, v211
        v_fmac_f32 v36, v223, v196
        v_fmac_f32 v68, v223, v212
        v_fmac_f32 v37, v223, v197
        v_fmac_f32 v69, v223, v213
        v_fmac_f32 v38, v223, v198
        v_fmac_f32 v70, v223, v214
        v_fmac_f32 v39, v223, v199
        v_fmac_f32 v71, v223, v215
        v_add_u32 v136, 32, v136
        v_add_u32 v137, 512, v137
        s_add_u32 s35, s35, 8
        s_cmp_lt_u32 s35, 32
        s_cbranch_scc1 .Lproject
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        // the threads of a value pair meet: a quad of the permutation network is exactly
        // the four of them, so the folds below finish every partial sum at once
        v_add_f32_dpp v8, v8, v8 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v8, v8, v8 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v40, v40, v40 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v40, v40, v40 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v9, v9, v9 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v9, v9, v9 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v41, v41, v41 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v41, v41, v41 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v10, v10, v10 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v10, v10, v10 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v42, v42, v42 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v42, v42, v42 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v11, v11, v11 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v11, v11, v11 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v43, v43, v43 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v43, v43, v43 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v12, v12, v12 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v12, v12, v12 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v44, v44, v44 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v44, v44, v44 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v13, v13, v13 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v13, v13, v13 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v45, v45, v45 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v45, v45, v45 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v14, v14, v14 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v14, v14, v14 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v46, v46, v46 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v46, v46, v46 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v15, v15, v15 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v15, v15, v15 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v47, v47, v47 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v47, v47, v47 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v16, v16, v16 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v16, v16, v16 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v48, v48, v48 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v48, v48, v48 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v17, v17, v17 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v17, v17, v17 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v49, v49, v49 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v49, v49, v49 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v18, v18, v18 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v18, v18, v18 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v50, v50, v50 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v50, v50, v50 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v19, v19, v19 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v19, v19, v19 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v51, v51, v51 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v51, v51, v51 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v20, v20, v20 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v20, v20, v20 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v52, v52, v52 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v52, v52, v52 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v21, v21, v21 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v21, v21, v21 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v53, v53, v53 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v53, v53, v53 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v54, v54, v54 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v54, v54, v54 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v23, v23, v23 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v23, v23, v23 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v55, v55, v55 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v55, v55, v55 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v24, v24, v24 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v24, v24, v24 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v56, v56, v56 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v56, v56, v56 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v25, v25, v25 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v25, v25, v25 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v57, v57, v57 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v57, v57, v57 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v26, v26, v26 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v26, v26, v26 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v58, v58, v58 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v58, v58, v58 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v27, v27, v27 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v27, v27, v27 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v59, v59, v59 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v59, v59, v59 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v28, v28, v28 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v28, v28, v28 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v60, v60, v60 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v60, v60, v60 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v29, v29, v29 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v29, v29, v29 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v61, v61, v61 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v61, v61, v61 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v30, v30, v30 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v30, v30, v30 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v62, v62, v62 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v62, v62, v62 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v31, v31, v31 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v31, v31, v31 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v63, v63, v63 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v63, v63, v63 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v32, v32, v32 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v32, v32, v32 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v64, v64, v64 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v64, v64, v64 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v33, v33, v33 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v33, v33, v33 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v65, v65, v65 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v65, v65, v65 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v34, v34, v34 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v34, v34, v34 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v66, v66, v66 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v66, v66, v66 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v35, v35, v35 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v35, v35, v35 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v67, v67, v67 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v67, v67, v67 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v36, v36, v36 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v36, v36, v36 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v68, v68, v68 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v68, v68, v68 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v37, v37, v37 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v37, v37, v37 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v69, v69, v69 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v69, v69, v69 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v38, v38, v38 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v38, v38, v38 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v70, v70, v70 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v70, v70, v70 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v39, v39, v39 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v39, v39, v39 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v71, v71, v71 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v71, v71, v71 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        // Two entries of each gram to a thread, and they are the two that share a row: the
        // second is the column next to the first, so one pair of reads answers both and the
        // row's own key and query are read once for the two of them. Eight elements are
        // read before any of them is multiplied, which is the whole of what this pass was
        // waiting on: one workgroup-memory latency for every eight, not two for every one.
        // Every address is this thread's row or column plus a constant, so the element the
        // read belongs to is the instruction's own offset and the loop adds nothing.
        v_lshlrev_b32 v144, 1, v0
        v_lshrrev_b32 v142, 4, v144
        v_and_b32 v143, 15, v144
        v_lshlrev_b32 v136, 2, v142
        v_lshlrev_b32 v137, 2, v143
        v_mov_b32 v138, 0
        v_mov_b32 v139, 0
        v_mov_b32 v140, 0
        v_mov_b32 v141, 0
        s_mov_b32 s35, 0
.Lgram:
        ds_load_b32 v152, v136 offset:0
        ds_load_b32 v160, v136 offset:8256
        ds_load_b64 v[168:169], v137 offset:0
        ds_load_b32 v153, v136 offset:64
        ds_load_b32 v161, v136 offset:8320
        ds_load_b64 v[170:171], v137 offset:64
        ds_load_b32 v154, v136 offset:128
        ds_load_b32 v162, v136 offset:8384
        ds_load_b64 v[172:173], v137 offset:128
        ds_load_b32 v155, v136 offset:192
        ds_load_b32 v163, v136 offset:8448
        ds_load_b64 v[174:175], v137 offset:192
        ds_load_b32 v156, v136 offset:256
        ds_load_b32 v164, v136 offset:8512
        ds_load_b64 v[176:177], v137 offset:256
        ds_load_b32 v157, v136 offset:320
        ds_load_b32 v165, v136 offset:8576
        ds_load_b64 v[178:179], v137 offset:320
        ds_load_b32 v158, v136 offset:384
        ds_load_b32 v166, v136 offset:8640
        ds_load_b64 v[180:181], v137 offset:384
        ds_load_b32 v159, v136 offset:448
        ds_load_b32 v167, v136 offset:8704
        ds_load_b64 v[182:183], v137 offset:448
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        v_fmac_f32 v138, v152, v168
        v_fmac_f32 v140, v160, v168
        v_fmac_f32 v139, v152, v169
        v_fmac_f32 v141, v160, v169
        v_fmac_f32 v138, v153, v170
        v_fmac_f32 v140, v161, v170
        v_fmac_f32 v139, v153, v171
        v_fmac_f32 v141, v161, v171
        v_fmac_f32 v138, v154, v172
        v_fmac_f32 v140, v162, v172
        v_fmac_f32 v139, v154, v173
        v_fmac_f32 v141, v162, v173
        v_fmac_f32 v138, v155, v174
        v_fmac_f32 v140, v163, v174
        v_fmac_f32 v139, v155, v175
        v_fmac_f32 v141, v163, v175
        v_fmac_f32 v138, v156, v176
        v_fmac_f32 v140, v164, v176
        v_fmac_f32 v139, v156, v177
        v_fmac_f32 v141, v164, v177
        v_fmac_f32 v138, v157, v178
        v_fmac_f32 v140, v165, v178
        v_fmac_f32 v139, v157, v179
        v_fmac_f32 v141, v165, v179
        v_fmac_f32 v138, v158, v180
        v_fmac_f32 v140, v166, v180
        v_fmac_f32 v139, v158, v181
        v_fmac_f32 v141, v166, v181
        v_fmac_f32 v138, v159, v182
        v_fmac_f32 v140, v167, v182
        v_fmac_f32 v139, v159, v183
        v_fmac_f32 v141, v167, v183
        v_add_u32 v136, 512, v136
        v_add_u32 v137, 512, v137
        s_add_u32 s35, s35, 8
        // the next element opens a lane's slice: step over its pad
        s_and_b32 s36, s35, 31
        s_wait_alu 0xfffe
        s_cmp_eq_u32 s36, 0
        s_cselect_b32 s36, 16, 0
        s_wait_alu 0xfffe
        v_add_u32 v136, s36, v136
        v_add_u32 v137, s36, v137
        s_cmp_lt_u32 s35, 128
        s_cbranch_scc1 .Lgram
        // the decay between the two tokens of the entry, and the triangle it belongs to
        v_lshlrev_b32 v145, 2, v142
        ds_load_b32 v146, v145 offset:18560
        v_lshlrev_b32 v145, 2, v143
        ds_load_b64 v[148:149], v145 offset:18560
        v_add_u32 v151, 1, v143
        s_wait_dscnt 0x0
        v_sub_f32 v150, v146, v148
        v_mul_f32 v150, 0x3fb8aa3b, v150
        v_exp_f32 v150, v150
        s_nop 1
        v_mul_f32 v138, v138, v150
        v_mul_f32 v140, v140, v150
        // the key gram is strictly earlier, the query gram includes the token itself
        v_cmp_lt_u32 vcc_lo, v143, v142
        s_wait_alu 0xfffd
        v_cndmask_b32 v138, 0, v138, vcc_lo
        v_cmp_le_u32 vcc_lo, v143, v142
        s_wait_alu 0xfffd
        v_cndmask_b32 v140, 0, v140, vcc_lo
        v_sub_f32 v150, v146, v149
        v_mul_f32 v150, 0x3fb8aa3b, v150
        v_exp_f32 v150, v150
        s_nop 1
        v_mul_f32 v139, v139, v150
        v_mul_f32 v141, v141, v150
        // the key gram is strictly earlier, the query gram includes the token itself
        v_cmp_lt_u32 vcc_lo, v151, v142
        s_wait_alu 0xfffd
        v_cndmask_b32 v139, 0, v139, vcc_lo
        v_cmp_le_u32 vcc_lo, v151, v142
        s_wait_alu 0xfffd
        v_cndmask_b32 v141, 0, v141, vcc_lo
        // the two entries of a thread are neighbours, so each gram is one store
        v_lshlrev_b32 v145, 3, v0
        ds_store_b64 v145, v[138:139] offset:16512
        ds_store_b64 v145, v[140:141] offset:17536
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        // Every token's correction depends on the ones before it, which is the whole of
        // what makes this recurrent; it is a triangular solve over the group, not over the
        // state, and every thread solves it for both of its values.
        // What the group needs from memory does not depend on the solve, so all of it is
        // asked for before the first token: the values in one round trip instead of one a
        // token, and each gram row in one pair of workgroup-memory reads instead of one read
        // per earlier token. The solve itself is the only thing left sequential.
        v_mov_b32 v6, 0
        s_add_u32 s35, s33, 0
        s_min_u32 s35, s35, s23
        s_mul_i32 s36, s35, s30
        s_wait_alu 0xfffe
        s_add_u32 s36, s27, s36
        // the value is indexed by the value this thread answers, which is not the
        // thread's own number once a head is cut across workgroups
        s_wait_alu 0xfffe
        v_add_u32 v142, s36, v3
        v_lshlrev_b32 v142, 2, v142
        global_load_dword v144, v142, s[14:15] offset:0
        global_load_dword v160, v142, s[14:15] offset:4
        s_add_u32 s35, s33, 1
        s_min_u32 s35, s35, s23
        s_mul_i32 s36, s35, s30
        s_wait_alu 0xfffe
        s_add_u32 s36, s27, s36
        // the value is indexed by the value this thread answers, which is not the
        // thread's own number once a head is cut across workgroups
        s_wait_alu 0xfffe
        v_add_u32 v142, s36, v3
        v_lshlrev_b32 v142, 2, v142
        global_load_dword v145, v142, s[14:15] offset:0
        global_load_dword v161, v142, s[14:15] offset:4
        s_add_u32 s35, s33, 2
        s_min_u32 s35, s35, s23
        s_mul_i32 s36, s35, s30
        s_wait_alu 0xfffe
        s_add_u32 s36, s27, s36
        // the value is indexed by the value this thread answers, which is not the
        // thread's own number once a head is cut across workgroups
        s_wait_alu 0xfffe
        v_add_u32 v142, s36, v3
        v_lshlrev_b32 v142, 2, v142
        global_load_dword v146, v142, s[14:15] offset:0
        global_load_dword v162, v142, s[14:15] offset:4
        s_add_u32 s35, s33, 3
        s_min_u32 s35, s35, s23
        s_mul_i32 s36, s35, s30
        s_wait_alu 0xfffe
        s_add_u32 s36, s27, s36
        // the value is indexed by the value this thread answers, which is not the
        // thread's own number once a head is cut across workgroups
        s_wait_alu 0xfffe
        v_add_u32 v142, s36, v3
        v_lshlrev_b32 v142, 2, v142
        global_load_dword v147, v142, s[14:15] offset:0
        global_load_dword v163, v142, s[14:15] offset:4
        s_add_u32 s35, s33, 4
        s_min_u32 s35, s35, s23
        s_mul_i32 s36, s35, s30
        s_wait_alu 0xfffe
        s_add_u32 s36, s27, s36
        // the value is indexed by the value this thread answers, which is not the
        // thread's own number once a head is cut across workgroups
        s_wait_alu 0xfffe
        v_add_u32 v142, s36, v3
        v_lshlrev_b32 v142, 2, v142
        global_load_dword v148, v142, s[14:15] offset:0
        global_load_dword v164, v142, s[14:15] offset:4
        s_add_u32 s35, s33, 5
        s_min_u32 s35, s35, s23
        s_mul_i32 s36, s35, s30
        s_wait_alu 0xfffe
        s_add_u32 s36, s27, s36
        // the value is indexed by the value this thread answers, which is not the
        // thread's own number once a head is cut across workgroups
        s_wait_alu 0xfffe
        v_add_u32 v142, s36, v3
        v_lshlrev_b32 v142, 2, v142
        global_load_dword v149, v142, s[14:15] offset:0
        global_load_dword v165, v142, s[14:15] offset:4
        s_add_u32 s35, s33, 6
        s_min_u32 s35, s35, s23
        s_mul_i32 s36, s35, s30
        s_wait_alu 0xfffe
        s_add_u32 s36, s27, s36
        // the value is indexed by the value this thread answers, which is not the
        // thread's own number once a head is cut across workgroups
        s_wait_alu 0xfffe
        v_add_u32 v142, s36, v3
        v_lshlrev_b32 v142, 2, v142
        global_load_dword v150, v142, s[14:15] offset:0
        global_load_dword v166, v142, s[14:15] offset:4
        s_add_u32 s35, s33, 7
        s_min_u32 s35, s35, s23
        s_mul_i32 s36, s35, s30
        s_wait_alu 0xfffe
        s_add_u32 s36, s27, s36
        // the value is indexed by the value this thread answers, which is not the
        // thread's own number once a head is cut across workgroups
        s_wait_alu 0xfffe
        v_add_u32 v142, s36, v3
        v_lshlrev_b32 v142, 2, v142
        global_load_dword v151, v142, s[14:15] offset:0
        global_load_dword v167, v142, s[14:15] offset:4
        s_add_u32 s35, s33, 8
        s_min_u32 s35, s35, s23
        s_mul_i32 s36, s35, s30
        s_wait_alu 0xfffe
        s_add_u32 s36, s27, s36
        // the value is indexed by the value this thread answers, which is not the
        // thread's own number once a head is cut across workgroups
        s_wait_alu 0xfffe
        v_add_u32 v142, s36, v3
        v_lshlrev_b32 v142, 2, v142
        global_load_dword v152, v142, s[14:15] offset:0
        global_load_dword v168, v142, s[14:15] offset:4
        s_add_u32 s35, s33, 9
        s_min_u32 s35, s35, s23
        s_mul_i32 s36, s35, s30
        s_wait_alu 0xfffe
        s_add_u32 s36, s27, s36
        // the value is indexed by the value this thread answers, which is not the
        // thread's own number once a head is cut across workgroups
        s_wait_alu 0xfffe
        v_add_u32 v142, s36, v3
        v_lshlrev_b32 v142, 2, v142
        global_load_dword v153, v142, s[14:15] offset:0
        global_load_dword v169, v142, s[14:15] offset:4
        s_add_u32 s35, s33, 10
        s_min_u32 s35, s35, s23
        s_mul_i32 s36, s35, s30
        s_wait_alu 0xfffe
        s_add_u32 s36, s27, s36
        // the value is indexed by the value this thread answers, which is not the
        // thread's own number once a head is cut across workgroups
        s_wait_alu 0xfffe
        v_add_u32 v142, s36, v3
        v_lshlrev_b32 v142, 2, v142
        global_load_dword v154, v142, s[14:15] offset:0
        global_load_dword v170, v142, s[14:15] offset:4
        s_add_u32 s35, s33, 11
        s_min_u32 s35, s35, s23
        s_mul_i32 s36, s35, s30
        s_wait_alu 0xfffe
        s_add_u32 s36, s27, s36
        // the value is indexed by the value this thread answers, which is not the
        // thread's own number once a head is cut across workgroups
        s_wait_alu 0xfffe
        v_add_u32 v142, s36, v3
        v_lshlrev_b32 v142, 2, v142
        global_load_dword v155, v142, s[14:15] offset:0
        global_load_dword v171, v142, s[14:15] offset:4
        s_add_u32 s35, s33, 12
        s_min_u32 s35, s35, s23
        s_mul_i32 s36, s35, s30
        s_wait_alu 0xfffe
        s_add_u32 s36, s27, s36
        // the value is indexed by the value this thread answers, which is not the
        // thread's own number once a head is cut across workgroups
        s_wait_alu 0xfffe
        v_add_u32 v142, s36, v3
        v_lshlrev_b32 v142, 2, v142
        global_load_dword v156, v142, s[14:15] offset:0
        global_load_dword v172, v142, s[14:15] offset:4
        s_add_u32 s35, s33, 13
        s_min_u32 s35, s35, s23
        s_mul_i32 s36, s35, s30
        s_wait_alu 0xfffe
        s_add_u32 s36, s27, s36
        // the value is indexed by the value this thread answers, which is not the
        // thread's own number once a head is cut across workgroups
        s_wait_alu 0xfffe
        v_add_u32 v142, s36, v3
        v_lshlrev_b32 v142, 2, v142
        global_load_dword v157, v142, s[14:15] offset:0
        global_load_dword v173, v142, s[14:15] offset:4
        s_add_u32 s35, s33, 14
        s_min_u32 s35, s35, s23
        s_mul_i32 s36, s35, s30
        s_wait_alu 0xfffe
        s_add_u32 s36, s27, s36
        // the value is indexed by the value this thread answers, which is not the
        // thread's own number once a head is cut across workgroups
        s_wait_alu 0xfffe
        v_add_u32 v142, s36, v3
        v_lshlrev_b32 v142, 2, v142
        global_load_dword v158, v142, s[14:15] offset:0
        global_load_dword v174, v142, s[14:15] offset:4
        s_add_u32 s35, s33, 15
        s_min_u32 s35, s35, s23
        s_mul_i32 s36, s35, s30
        s_wait_alu 0xfffe
        s_add_u32 s36, s27, s36
        // the value is indexed by the value this thread answers, which is not the
        // thread's own number once a head is cut across workgroups
        s_wait_alu 0xfffe
        v_add_u32 v142, s36, v3
        v_lshlrev_b32 v142, 2, v142
        global_load_dword v159, v142, s[14:15] offset:0
        global_load_dword v175, v142, s[14:15] offset:4
        ds_load_b128 v[176:179], v6 offset:18560
        ds_load_b128 v[192:195], v6 offset:18624
        ds_load_b128 v[180:183], v6 offset:18576
        ds_load_b128 v[196:199], v6 offset:18640
        ds_load_b128 v[184:187], v6 offset:18592
        ds_load_b128 v[200:203], v6 offset:18656
        ds_load_b128 v[188:191], v6 offset:18608
        ds_load_b128 v[204:207], v6 offset:18672
        s_wait_dscnt 0x0
        v_mul_f32 v176, 0x3fb8aa3b, v176
        v_mul_f32 v177, 0x3fb8aa3b, v177
        v_mul_f32 v178, 0x3fb8aa3b, v178
        v_mul_f32 v179, 0x3fb8aa3b, v179
        v_mul_f32 v180, 0x3fb8aa3b, v180
        v_mul_f32 v181, 0x3fb8aa3b, v181
        v_mul_f32 v182, 0x3fb8aa3b, v182
        v_mul_f32 v183, 0x3fb8aa3b, v183
        v_mul_f32 v184, 0x3fb8aa3b, v184
        v_mul_f32 v185, 0x3fb8aa3b, v185
        v_mul_f32 v186, 0x3fb8aa3b, v186
        v_mul_f32 v187, 0x3fb8aa3b, v187
        v_mul_f32 v188, 0x3fb8aa3b, v188
        v_mul_f32 v189, 0x3fb8aa3b, v189
        v_mul_f32 v190, 0x3fb8aa3b, v190
        v_mul_f32 v191, 0x3fb8aa3b, v191
        v_exp_f32 v176, v176
        v_exp_f32 v177, v177
        v_exp_f32 v178, v178
        v_exp_f32 v179, v179
        v_exp_f32 v180, v180
        v_exp_f32 v181, v181
        v_exp_f32 v182, v182
        v_exp_f32 v183, v183
        v_exp_f32 v184, v184
        v_exp_f32 v185, v185
        v_exp_f32 v186, v186
        v_exp_f32 v187, v187
        v_exp_f32 v188, v188
        v_exp_f32 v189, v189
        v_exp_f32 v190, v190
        v_exp_f32 v191, v191
        s_nop 1
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        // the gram rows this token reads, both of them in one wait, for both values
        ds_load_b128 v[224:227], v6 offset:17536
        ds_load_b128 v[228:231], v6 offset:17552
        ds_load_b128 v[232:235], v6 offset:17568
        ds_load_b128 v[236:239], v6 offset:17584
        s_wait_dscnt 0x0
        v_fma_f32 v7, -v176, v8, v144
        v_mul_f32 v72, v192, v7
        // and what this token reads back out
        v_mul_f32 v104, v176, v40
        v_fmac_f32 v104, v224, v72
        v_fma_f32 v7, -v176, v24, v160
        v_mul_f32 v88, v192, v7
        // and what this token reads back out
        v_mul_f32 v120, v176, v56
        v_fmac_f32 v120, v224, v88
        // the gram rows this token reads, both of them in one wait, for both values
        ds_load_b128 v[208:211], v6 offset:16576
        ds_load_b128 v[224:227], v6 offset:17600
        ds_load_b128 v[212:215], v6 offset:16592
        ds_load_b128 v[228:231], v6 offset:17616
        ds_load_b128 v[216:219], v6 offset:16608
        ds_load_b128 v[232:235], v6 offset:17632
        ds_load_b128 v[220:223], v6 offset:16624
        ds_load_b128 v[236:239], v6 offset:17648
        s_wait_dscnt 0x0
        v_fma_f32 v7, -v177, v9, v145
        v_fma_f32 v7, -v208, v72, v7
        v_mul_f32 v73, v193, v7
        // and what this token reads back out
        v_mul_f32 v105, v177, v41
        v_fmac_f32 v105, v224, v72
        v_fmac_f32 v105, v225, v73
        v_fma_f32 v7, -v177, v25, v161
        v_fma_f32 v7, -v208, v88, v7
        v_mul_f32 v89, v193, v7
        // and what this token reads back out
        v_mul_f32 v121, v177, v57
        v_fmac_f32 v121, v224, v88
        v_fmac_f32 v121, v225, v89
        // the gram rows this token reads, both of them in one wait, for both values
        ds_load_b128 v[208:211], v6 offset:16640
        ds_load_b128 v[224:227], v6 offset:17664
        ds_load_b128 v[212:215], v6 offset:16656
        ds_load_b128 v[228:231], v6 offset:17680
        ds_load_b128 v[216:219], v6 offset:16672
        ds_load_b128 v[232:235], v6 offset:17696
        ds_load_b128 v[220:223], v6 offset:16688
        ds_load_b128 v[236:239], v6 offset:17712
        s_wait_dscnt 0x0
        v_fma_f32 v7, -v178, v10, v146
        v_fma_f32 v7, -v208, v72, v7
        v_fma_f32 v7, -v209, v73, v7
        v_mul_f32 v74, v194, v7
        // and what this token reads back out
        v_mul_f32 v106, v178, v42
        v_fmac_f32 v106, v224, v72
        v_fmac_f32 v106, v225, v73
        v_fmac_f32 v106, v226, v74
        v_fma_f32 v7, -v178, v26, v162
        v_fma_f32 v7, -v208, v88, v7
        v_fma_f32 v7, -v209, v89, v7
        v_mul_f32 v90, v194, v7
        // and what this token reads back out
        v_mul_f32 v122, v178, v58
        v_fmac_f32 v122, v224, v88
        v_fmac_f32 v122, v225, v89
        v_fmac_f32 v122, v226, v90
        // the gram rows this token reads, both of them in one wait, for both values
        ds_load_b128 v[208:211], v6 offset:16704
        ds_load_b128 v[224:227], v6 offset:17728
        ds_load_b128 v[212:215], v6 offset:16720
        ds_load_b128 v[228:231], v6 offset:17744
        ds_load_b128 v[216:219], v6 offset:16736
        ds_load_b128 v[232:235], v6 offset:17760
        ds_load_b128 v[220:223], v6 offset:16752
        ds_load_b128 v[236:239], v6 offset:17776
        s_wait_dscnt 0x0
        v_fma_f32 v7, -v179, v11, v147
        v_fma_f32 v7, -v208, v72, v7
        v_fma_f32 v7, -v209, v73, v7
        v_fma_f32 v7, -v210, v74, v7
        v_mul_f32 v75, v195, v7
        // and what this token reads back out
        v_mul_f32 v107, v179, v43
        v_fmac_f32 v107, v224, v72
        v_fmac_f32 v107, v225, v73
        v_fmac_f32 v107, v226, v74
        v_fmac_f32 v107, v227, v75
        v_fma_f32 v7, -v179, v27, v163
        v_fma_f32 v7, -v208, v88, v7
        v_fma_f32 v7, -v209, v89, v7
        v_fma_f32 v7, -v210, v90, v7
        v_mul_f32 v91, v195, v7
        // and what this token reads back out
        v_mul_f32 v123, v179, v59
        v_fmac_f32 v123, v224, v88
        v_fmac_f32 v123, v225, v89
        v_fmac_f32 v123, v226, v90
        v_fmac_f32 v123, v227, v91
        // the gram rows this token reads, both of them in one wait, for both values
        ds_load_b128 v[208:211], v6 offset:16768
        ds_load_b128 v[224:227], v6 offset:17792
        ds_load_b128 v[212:215], v6 offset:16784
        ds_load_b128 v[228:231], v6 offset:17808
        ds_load_b128 v[216:219], v6 offset:16800
        ds_load_b128 v[232:235], v6 offset:17824
        ds_load_b128 v[220:223], v6 offset:16816
        ds_load_b128 v[236:239], v6 offset:17840
        s_wait_dscnt 0x0
        v_fma_f32 v7, -v180, v12, v148
        v_fma_f32 v7, -v208, v72, v7
        v_fma_f32 v7, -v209, v73, v7
        v_fma_f32 v7, -v210, v74, v7
        v_fma_f32 v7, -v211, v75, v7
        v_mul_f32 v76, v196, v7
        // and what this token reads back out
        v_mul_f32 v108, v180, v44
        v_fmac_f32 v108, v224, v72
        v_fmac_f32 v108, v225, v73
        v_fmac_f32 v108, v226, v74
        v_fmac_f32 v108, v227, v75
        v_fmac_f32 v108, v228, v76
        v_fma_f32 v7, -v180, v28, v164
        v_fma_f32 v7, -v208, v88, v7
        v_fma_f32 v7, -v209, v89, v7
        v_fma_f32 v7, -v210, v90, v7
        v_fma_f32 v7, -v211, v91, v7
        v_mul_f32 v92, v196, v7
        // and what this token reads back out
        v_mul_f32 v124, v180, v60
        v_fmac_f32 v124, v224, v88
        v_fmac_f32 v124, v225, v89
        v_fmac_f32 v124, v226, v90
        v_fmac_f32 v124, v227, v91
        v_fmac_f32 v124, v228, v92
        // the gram rows this token reads, both of them in one wait, for both values
        ds_load_b128 v[208:211], v6 offset:16832
        ds_load_b128 v[224:227], v6 offset:17856
        ds_load_b128 v[212:215], v6 offset:16848
        ds_load_b128 v[228:231], v6 offset:17872
        ds_load_b128 v[216:219], v6 offset:16864
        ds_load_b128 v[232:235], v6 offset:17888
        ds_load_b128 v[220:223], v6 offset:16880
        ds_load_b128 v[236:239], v6 offset:17904
        s_wait_dscnt 0x0
        v_fma_f32 v7, -v181, v13, v149
        v_fma_f32 v7, -v208, v72, v7
        v_fma_f32 v7, -v209, v73, v7
        v_fma_f32 v7, -v210, v74, v7
        v_fma_f32 v7, -v211, v75, v7
        v_fma_f32 v7, -v212, v76, v7
        v_mul_f32 v77, v197, v7
        // and what this token reads back out
        v_mul_f32 v109, v181, v45
        v_fmac_f32 v109, v224, v72
        v_fmac_f32 v109, v225, v73
        v_fmac_f32 v109, v226, v74
        v_fmac_f32 v109, v227, v75
        v_fmac_f32 v109, v228, v76
        v_fmac_f32 v109, v229, v77
        v_fma_f32 v7, -v181, v29, v165
        v_fma_f32 v7, -v208, v88, v7
        v_fma_f32 v7, -v209, v89, v7
        v_fma_f32 v7, -v210, v90, v7
        v_fma_f32 v7, -v211, v91, v7
        v_fma_f32 v7, -v212, v92, v7
        v_mul_f32 v93, v197, v7
        // and what this token reads back out
        v_mul_f32 v125, v181, v61
        v_fmac_f32 v125, v224, v88
        v_fmac_f32 v125, v225, v89
        v_fmac_f32 v125, v226, v90
        v_fmac_f32 v125, v227, v91
        v_fmac_f32 v125, v228, v92
        v_fmac_f32 v125, v229, v93
        // the gram rows this token reads, both of them in one wait, for both values
        ds_load_b128 v[208:211], v6 offset:16896
        ds_load_b128 v[224:227], v6 offset:17920
        ds_load_b128 v[212:215], v6 offset:16912
        ds_load_b128 v[228:231], v6 offset:17936
        ds_load_b128 v[216:219], v6 offset:16928
        ds_load_b128 v[232:235], v6 offset:17952
        ds_load_b128 v[220:223], v6 offset:16944
        ds_load_b128 v[236:239], v6 offset:17968
        s_wait_dscnt 0x0
        v_fma_f32 v7, -v182, v14, v150
        v_fma_f32 v7, -v208, v72, v7
        v_fma_f32 v7, -v209, v73, v7
        v_fma_f32 v7, -v210, v74, v7
        v_fma_f32 v7, -v211, v75, v7
        v_fma_f32 v7, -v212, v76, v7
        v_fma_f32 v7, -v213, v77, v7
        v_mul_f32 v78, v198, v7
        // and what this token reads back out
        v_mul_f32 v110, v182, v46
        v_fmac_f32 v110, v224, v72
        v_fmac_f32 v110, v225, v73
        v_fmac_f32 v110, v226, v74
        v_fmac_f32 v110, v227, v75
        v_fmac_f32 v110, v228, v76
        v_fmac_f32 v110, v229, v77
        v_fmac_f32 v110, v230, v78
        v_fma_f32 v7, -v182, v30, v166
        v_fma_f32 v7, -v208, v88, v7
        v_fma_f32 v7, -v209, v89, v7
        v_fma_f32 v7, -v210, v90, v7
        v_fma_f32 v7, -v211, v91, v7
        v_fma_f32 v7, -v212, v92, v7
        v_fma_f32 v7, -v213, v93, v7
        v_mul_f32 v94, v198, v7
        // and what this token reads back out
        v_mul_f32 v126, v182, v62
        v_fmac_f32 v126, v224, v88
        v_fmac_f32 v126, v225, v89
        v_fmac_f32 v126, v226, v90
        v_fmac_f32 v126, v227, v91
        v_fmac_f32 v126, v228, v92
        v_fmac_f32 v126, v229, v93
        v_fmac_f32 v126, v230, v94
        // the gram rows this token reads, both of them in one wait, for both values
        ds_load_b128 v[208:211], v6 offset:16960
        ds_load_b128 v[224:227], v6 offset:17984
        ds_load_b128 v[212:215], v6 offset:16976
        ds_load_b128 v[228:231], v6 offset:18000
        ds_load_b128 v[216:219], v6 offset:16992
        ds_load_b128 v[232:235], v6 offset:18016
        ds_load_b128 v[220:223], v6 offset:17008
        ds_load_b128 v[236:239], v6 offset:18032
        s_wait_dscnt 0x0
        v_fma_f32 v7, -v183, v15, v151
        v_fma_f32 v7, -v208, v72, v7
        v_fma_f32 v7, -v209, v73, v7
        v_fma_f32 v7, -v210, v74, v7
        v_fma_f32 v7, -v211, v75, v7
        v_fma_f32 v7, -v212, v76, v7
        v_fma_f32 v7, -v213, v77, v7
        v_fma_f32 v7, -v214, v78, v7
        v_mul_f32 v79, v199, v7
        // and what this token reads back out
        v_mul_f32 v111, v183, v47
        v_fmac_f32 v111, v224, v72
        v_fmac_f32 v111, v225, v73
        v_fmac_f32 v111, v226, v74
        v_fmac_f32 v111, v227, v75
        v_fmac_f32 v111, v228, v76
        v_fmac_f32 v111, v229, v77
        v_fmac_f32 v111, v230, v78
        v_fmac_f32 v111, v231, v79
        v_fma_f32 v7, -v183, v31, v167
        v_fma_f32 v7, -v208, v88, v7
        v_fma_f32 v7, -v209, v89, v7
        v_fma_f32 v7, -v210, v90, v7
        v_fma_f32 v7, -v211, v91, v7
        v_fma_f32 v7, -v212, v92, v7
        v_fma_f32 v7, -v213, v93, v7
        v_fma_f32 v7, -v214, v94, v7
        v_mul_f32 v95, v199, v7
        // and what this token reads back out
        v_mul_f32 v127, v183, v63
        v_fmac_f32 v127, v224, v88
        v_fmac_f32 v127, v225, v89
        v_fmac_f32 v127, v226, v90
        v_fmac_f32 v127, v227, v91
        v_fmac_f32 v127, v228, v92
        v_fmac_f32 v127, v229, v93
        v_fmac_f32 v127, v230, v94
        v_fmac_f32 v127, v231, v95
        // the gram rows this token reads, both of them in one wait, for both values
        ds_load_b128 v[208:211], v6 offset:17024
        ds_load_b128 v[224:227], v6 offset:18048
        ds_load_b128 v[212:215], v6 offset:17040
        ds_load_b128 v[228:231], v6 offset:18064
        ds_load_b128 v[216:219], v6 offset:17056
        ds_load_b128 v[232:235], v6 offset:18080
        ds_load_b128 v[220:223], v6 offset:17072
        ds_load_b128 v[236:239], v6 offset:18096
        s_wait_dscnt 0x0
        v_fma_f32 v7, -v184, v16, v152
        v_fma_f32 v7, -v208, v72, v7
        v_fma_f32 v7, -v209, v73, v7
        v_fma_f32 v7, -v210, v74, v7
        v_fma_f32 v7, -v211, v75, v7
        v_fma_f32 v7, -v212, v76, v7
        v_fma_f32 v7, -v213, v77, v7
        v_fma_f32 v7, -v214, v78, v7
        v_fma_f32 v7, -v215, v79, v7
        v_mul_f32 v80, v200, v7
        // and what this token reads back out
        v_mul_f32 v112, v184, v48
        v_fmac_f32 v112, v224, v72
        v_fmac_f32 v112, v225, v73
        v_fmac_f32 v112, v226, v74
        v_fmac_f32 v112, v227, v75
        v_fmac_f32 v112, v228, v76
        v_fmac_f32 v112, v229, v77
        v_fmac_f32 v112, v230, v78
        v_fmac_f32 v112, v231, v79
        v_fmac_f32 v112, v232, v80
        v_fma_f32 v7, -v184, v32, v168
        v_fma_f32 v7, -v208, v88, v7
        v_fma_f32 v7, -v209, v89, v7
        v_fma_f32 v7, -v210, v90, v7
        v_fma_f32 v7, -v211, v91, v7
        v_fma_f32 v7, -v212, v92, v7
        v_fma_f32 v7, -v213, v93, v7
        v_fma_f32 v7, -v214, v94, v7
        v_fma_f32 v7, -v215, v95, v7
        v_mul_f32 v96, v200, v7
        // and what this token reads back out
        v_mul_f32 v128, v184, v64
        v_fmac_f32 v128, v224, v88
        v_fmac_f32 v128, v225, v89
        v_fmac_f32 v128, v226, v90
        v_fmac_f32 v128, v227, v91
        v_fmac_f32 v128, v228, v92
        v_fmac_f32 v128, v229, v93
        v_fmac_f32 v128, v230, v94
        v_fmac_f32 v128, v231, v95
        v_fmac_f32 v128, v232, v96
        // the gram rows this token reads, both of them in one wait, for both values
        ds_load_b128 v[208:211], v6 offset:17088
        ds_load_b128 v[224:227], v6 offset:18112
        ds_load_b128 v[212:215], v6 offset:17104
        ds_load_b128 v[228:231], v6 offset:18128
        ds_load_b128 v[216:219], v6 offset:17120
        ds_load_b128 v[232:235], v6 offset:18144
        ds_load_b128 v[220:223], v6 offset:17136
        ds_load_b128 v[236:239], v6 offset:18160
        s_wait_dscnt 0x0
        v_fma_f32 v7, -v185, v17, v153
        v_fma_f32 v7, -v208, v72, v7
        v_fma_f32 v7, -v209, v73, v7
        v_fma_f32 v7, -v210, v74, v7
        v_fma_f32 v7, -v211, v75, v7
        v_fma_f32 v7, -v212, v76, v7
        v_fma_f32 v7, -v213, v77, v7
        v_fma_f32 v7, -v214, v78, v7
        v_fma_f32 v7, -v215, v79, v7
        v_fma_f32 v7, -v216, v80, v7
        v_mul_f32 v81, v201, v7
        // and what this token reads back out
        v_mul_f32 v113, v185, v49
        v_fmac_f32 v113, v224, v72
        v_fmac_f32 v113, v225, v73
        v_fmac_f32 v113, v226, v74
        v_fmac_f32 v113, v227, v75
        v_fmac_f32 v113, v228, v76
        v_fmac_f32 v113, v229, v77
        v_fmac_f32 v113, v230, v78
        v_fmac_f32 v113, v231, v79
        v_fmac_f32 v113, v232, v80
        v_fmac_f32 v113, v233, v81
        v_fma_f32 v7, -v185, v33, v169
        v_fma_f32 v7, -v208, v88, v7
        v_fma_f32 v7, -v209, v89, v7
        v_fma_f32 v7, -v210, v90, v7
        v_fma_f32 v7, -v211, v91, v7
        v_fma_f32 v7, -v212, v92, v7
        v_fma_f32 v7, -v213, v93, v7
        v_fma_f32 v7, -v214, v94, v7
        v_fma_f32 v7, -v215, v95, v7
        v_fma_f32 v7, -v216, v96, v7
        v_mul_f32 v97, v201, v7
        // and what this token reads back out
        v_mul_f32 v129, v185, v65
        v_fmac_f32 v129, v224, v88
        v_fmac_f32 v129, v225, v89
        v_fmac_f32 v129, v226, v90
        v_fmac_f32 v129, v227, v91
        v_fmac_f32 v129, v228, v92
        v_fmac_f32 v129, v229, v93
        v_fmac_f32 v129, v230, v94
        v_fmac_f32 v129, v231, v95
        v_fmac_f32 v129, v232, v96
        v_fmac_f32 v129, v233, v97
        // the gram rows this token reads, both of them in one wait, for both values
        ds_load_b128 v[208:211], v6 offset:17152
        ds_load_b128 v[224:227], v6 offset:18176
        ds_load_b128 v[212:215], v6 offset:17168
        ds_load_b128 v[228:231], v6 offset:18192
        ds_load_b128 v[216:219], v6 offset:17184
        ds_load_b128 v[232:235], v6 offset:18208
        ds_load_b128 v[220:223], v6 offset:17200
        ds_load_b128 v[236:239], v6 offset:18224
        s_wait_dscnt 0x0
        v_fma_f32 v7, -v186, v18, v154
        v_fma_f32 v7, -v208, v72, v7
        v_fma_f32 v7, -v209, v73, v7
        v_fma_f32 v7, -v210, v74, v7
        v_fma_f32 v7, -v211, v75, v7
        v_fma_f32 v7, -v212, v76, v7
        v_fma_f32 v7, -v213, v77, v7
        v_fma_f32 v7, -v214, v78, v7
        v_fma_f32 v7, -v215, v79, v7
        v_fma_f32 v7, -v216, v80, v7
        v_fma_f32 v7, -v217, v81, v7
        v_mul_f32 v82, v202, v7
        // and what this token reads back out
        v_mul_f32 v114, v186, v50
        v_fmac_f32 v114, v224, v72
        v_fmac_f32 v114, v225, v73
        v_fmac_f32 v114, v226, v74
        v_fmac_f32 v114, v227, v75
        v_fmac_f32 v114, v228, v76
        v_fmac_f32 v114, v229, v77
        v_fmac_f32 v114, v230, v78
        v_fmac_f32 v114, v231, v79
        v_fmac_f32 v114, v232, v80
        v_fmac_f32 v114, v233, v81
        v_fmac_f32 v114, v234, v82
        v_fma_f32 v7, -v186, v34, v170
        v_fma_f32 v7, -v208, v88, v7
        v_fma_f32 v7, -v209, v89, v7
        v_fma_f32 v7, -v210, v90, v7
        v_fma_f32 v7, -v211, v91, v7
        v_fma_f32 v7, -v212, v92, v7
        v_fma_f32 v7, -v213, v93, v7
        v_fma_f32 v7, -v214, v94, v7
        v_fma_f32 v7, -v215, v95, v7
        v_fma_f32 v7, -v216, v96, v7
        v_fma_f32 v7, -v217, v97, v7
        v_mul_f32 v98, v202, v7
        // and what this token reads back out
        v_mul_f32 v130, v186, v66
        v_fmac_f32 v130, v224, v88
        v_fmac_f32 v130, v225, v89
        v_fmac_f32 v130, v226, v90
        v_fmac_f32 v130, v227, v91
        v_fmac_f32 v130, v228, v92
        v_fmac_f32 v130, v229, v93
        v_fmac_f32 v130, v230, v94
        v_fmac_f32 v130, v231, v95
        v_fmac_f32 v130, v232, v96
        v_fmac_f32 v130, v233, v97
        v_fmac_f32 v130, v234, v98
        // the gram rows this token reads, both of them in one wait, for both values
        ds_load_b128 v[208:211], v6 offset:17216
        ds_load_b128 v[224:227], v6 offset:18240
        ds_load_b128 v[212:215], v6 offset:17232
        ds_load_b128 v[228:231], v6 offset:18256
        ds_load_b128 v[216:219], v6 offset:17248
        ds_load_b128 v[232:235], v6 offset:18272
        ds_load_b128 v[220:223], v6 offset:17264
        ds_load_b128 v[236:239], v6 offset:18288
        s_wait_dscnt 0x0
        v_fma_f32 v7, -v187, v19, v155
        v_fma_f32 v7, -v208, v72, v7
        v_fma_f32 v7, -v209, v73, v7
        v_fma_f32 v7, -v210, v74, v7
        v_fma_f32 v7, -v211, v75, v7
        v_fma_f32 v7, -v212, v76, v7
        v_fma_f32 v7, -v213, v77, v7
        v_fma_f32 v7, -v214, v78, v7
        v_fma_f32 v7, -v215, v79, v7
        v_fma_f32 v7, -v216, v80, v7
        v_fma_f32 v7, -v217, v81, v7
        v_fma_f32 v7, -v218, v82, v7
        v_mul_f32 v83, v203, v7
        // and what this token reads back out
        v_mul_f32 v115, v187, v51
        v_fmac_f32 v115, v224, v72
        v_fmac_f32 v115, v225, v73
        v_fmac_f32 v115, v226, v74
        v_fmac_f32 v115, v227, v75
        v_fmac_f32 v115, v228, v76
        v_fmac_f32 v115, v229, v77
        v_fmac_f32 v115, v230, v78
        v_fmac_f32 v115, v231, v79
        v_fmac_f32 v115, v232, v80
        v_fmac_f32 v115, v233, v81
        v_fmac_f32 v115, v234, v82
        v_fmac_f32 v115, v235, v83
        v_fma_f32 v7, -v187, v35, v171
        v_fma_f32 v7, -v208, v88, v7
        v_fma_f32 v7, -v209, v89, v7
        v_fma_f32 v7, -v210, v90, v7
        v_fma_f32 v7, -v211, v91, v7
        v_fma_f32 v7, -v212, v92, v7
        v_fma_f32 v7, -v213, v93, v7
        v_fma_f32 v7, -v214, v94, v7
        v_fma_f32 v7, -v215, v95, v7
        v_fma_f32 v7, -v216, v96, v7
        v_fma_f32 v7, -v217, v97, v7
        v_fma_f32 v7, -v218, v98, v7
        v_mul_f32 v99, v203, v7
        // and what this token reads back out
        v_mul_f32 v131, v187, v67
        v_fmac_f32 v131, v224, v88
        v_fmac_f32 v131, v225, v89
        v_fmac_f32 v131, v226, v90
        v_fmac_f32 v131, v227, v91
        v_fmac_f32 v131, v228, v92
        v_fmac_f32 v131, v229, v93
        v_fmac_f32 v131, v230, v94
        v_fmac_f32 v131, v231, v95
        v_fmac_f32 v131, v232, v96
        v_fmac_f32 v131, v233, v97
        v_fmac_f32 v131, v234, v98
        v_fmac_f32 v131, v235, v99
        // the gram rows this token reads, both of them in one wait, for both values
        ds_load_b128 v[208:211], v6 offset:17280
        ds_load_b128 v[224:227], v6 offset:18304
        ds_load_b128 v[212:215], v6 offset:17296
        ds_load_b128 v[228:231], v6 offset:18320
        ds_load_b128 v[216:219], v6 offset:17312
        ds_load_b128 v[232:235], v6 offset:18336
        ds_load_b128 v[220:223], v6 offset:17328
        ds_load_b128 v[236:239], v6 offset:18352
        s_wait_dscnt 0x0
        v_fma_f32 v7, -v188, v20, v156
        v_fma_f32 v7, -v208, v72, v7
        v_fma_f32 v7, -v209, v73, v7
        v_fma_f32 v7, -v210, v74, v7
        v_fma_f32 v7, -v211, v75, v7
        v_fma_f32 v7, -v212, v76, v7
        v_fma_f32 v7, -v213, v77, v7
        v_fma_f32 v7, -v214, v78, v7
        v_fma_f32 v7, -v215, v79, v7
        v_fma_f32 v7, -v216, v80, v7
        v_fma_f32 v7, -v217, v81, v7
        v_fma_f32 v7, -v218, v82, v7
        v_fma_f32 v7, -v219, v83, v7
        v_mul_f32 v84, v204, v7
        // and what this token reads back out
        v_mul_f32 v116, v188, v52
        v_fmac_f32 v116, v224, v72
        v_fmac_f32 v116, v225, v73
        v_fmac_f32 v116, v226, v74
        v_fmac_f32 v116, v227, v75
        v_fmac_f32 v116, v228, v76
        v_fmac_f32 v116, v229, v77
        v_fmac_f32 v116, v230, v78
        v_fmac_f32 v116, v231, v79
        v_fmac_f32 v116, v232, v80
        v_fmac_f32 v116, v233, v81
        v_fmac_f32 v116, v234, v82
        v_fmac_f32 v116, v235, v83
        v_fmac_f32 v116, v236, v84
        v_fma_f32 v7, -v188, v36, v172
        v_fma_f32 v7, -v208, v88, v7
        v_fma_f32 v7, -v209, v89, v7
        v_fma_f32 v7, -v210, v90, v7
        v_fma_f32 v7, -v211, v91, v7
        v_fma_f32 v7, -v212, v92, v7
        v_fma_f32 v7, -v213, v93, v7
        v_fma_f32 v7, -v214, v94, v7
        v_fma_f32 v7, -v215, v95, v7
        v_fma_f32 v7, -v216, v96, v7
        v_fma_f32 v7, -v217, v97, v7
        v_fma_f32 v7, -v218, v98, v7
        v_fma_f32 v7, -v219, v99, v7
        v_mul_f32 v100, v204, v7
        // and what this token reads back out
        v_mul_f32 v132, v188, v68
        v_fmac_f32 v132, v224, v88
        v_fmac_f32 v132, v225, v89
        v_fmac_f32 v132, v226, v90
        v_fmac_f32 v132, v227, v91
        v_fmac_f32 v132, v228, v92
        v_fmac_f32 v132, v229, v93
        v_fmac_f32 v132, v230, v94
        v_fmac_f32 v132, v231, v95
        v_fmac_f32 v132, v232, v96
        v_fmac_f32 v132, v233, v97
        v_fmac_f32 v132, v234, v98
        v_fmac_f32 v132, v235, v99
        v_fmac_f32 v132, v236, v100
        // the gram rows this token reads, both of them in one wait, for both values
        ds_load_b128 v[208:211], v6 offset:17344
        ds_load_b128 v[224:227], v6 offset:18368
        ds_load_b128 v[212:215], v6 offset:17360
        ds_load_b128 v[228:231], v6 offset:18384
        ds_load_b128 v[216:219], v6 offset:17376
        ds_load_b128 v[232:235], v6 offset:18400
        ds_load_b128 v[220:223], v6 offset:17392
        ds_load_b128 v[236:239], v6 offset:18416
        s_wait_dscnt 0x0
        v_fma_f32 v7, -v189, v21, v157
        v_fma_f32 v7, -v208, v72, v7
        v_fma_f32 v7, -v209, v73, v7
        v_fma_f32 v7, -v210, v74, v7
        v_fma_f32 v7, -v211, v75, v7
        v_fma_f32 v7, -v212, v76, v7
        v_fma_f32 v7, -v213, v77, v7
        v_fma_f32 v7, -v214, v78, v7
        v_fma_f32 v7, -v215, v79, v7
        v_fma_f32 v7, -v216, v80, v7
        v_fma_f32 v7, -v217, v81, v7
        v_fma_f32 v7, -v218, v82, v7
        v_fma_f32 v7, -v219, v83, v7
        v_fma_f32 v7, -v220, v84, v7
        v_mul_f32 v85, v205, v7
        // and what this token reads back out
        v_mul_f32 v117, v189, v53
        v_fmac_f32 v117, v224, v72
        v_fmac_f32 v117, v225, v73
        v_fmac_f32 v117, v226, v74
        v_fmac_f32 v117, v227, v75
        v_fmac_f32 v117, v228, v76
        v_fmac_f32 v117, v229, v77
        v_fmac_f32 v117, v230, v78
        v_fmac_f32 v117, v231, v79
        v_fmac_f32 v117, v232, v80
        v_fmac_f32 v117, v233, v81
        v_fmac_f32 v117, v234, v82
        v_fmac_f32 v117, v235, v83
        v_fmac_f32 v117, v236, v84
        v_fmac_f32 v117, v237, v85
        v_fma_f32 v7, -v189, v37, v173
        v_fma_f32 v7, -v208, v88, v7
        v_fma_f32 v7, -v209, v89, v7
        v_fma_f32 v7, -v210, v90, v7
        v_fma_f32 v7, -v211, v91, v7
        v_fma_f32 v7, -v212, v92, v7
        v_fma_f32 v7, -v213, v93, v7
        v_fma_f32 v7, -v214, v94, v7
        v_fma_f32 v7, -v215, v95, v7
        v_fma_f32 v7, -v216, v96, v7
        v_fma_f32 v7, -v217, v97, v7
        v_fma_f32 v7, -v218, v98, v7
        v_fma_f32 v7, -v219, v99, v7
        v_fma_f32 v7, -v220, v100, v7
        v_mul_f32 v101, v205, v7
        // and what this token reads back out
        v_mul_f32 v133, v189, v69
        v_fmac_f32 v133, v224, v88
        v_fmac_f32 v133, v225, v89
        v_fmac_f32 v133, v226, v90
        v_fmac_f32 v133, v227, v91
        v_fmac_f32 v133, v228, v92
        v_fmac_f32 v133, v229, v93
        v_fmac_f32 v133, v230, v94
        v_fmac_f32 v133, v231, v95
        v_fmac_f32 v133, v232, v96
        v_fmac_f32 v133, v233, v97
        v_fmac_f32 v133, v234, v98
        v_fmac_f32 v133, v235, v99
        v_fmac_f32 v133, v236, v100
        v_fmac_f32 v133, v237, v101
        // the gram rows this token reads, both of them in one wait, for both values
        ds_load_b128 v[208:211], v6 offset:17408
        ds_load_b128 v[224:227], v6 offset:18432
        ds_load_b128 v[212:215], v6 offset:17424
        ds_load_b128 v[228:231], v6 offset:18448
        ds_load_b128 v[216:219], v6 offset:17440
        ds_load_b128 v[232:235], v6 offset:18464
        ds_load_b128 v[220:223], v6 offset:17456
        ds_load_b128 v[236:239], v6 offset:18480
        s_wait_dscnt 0x0
        v_fma_f32 v7, -v190, v22, v158
        v_fma_f32 v7, -v208, v72, v7
        v_fma_f32 v7, -v209, v73, v7
        v_fma_f32 v7, -v210, v74, v7
        v_fma_f32 v7, -v211, v75, v7
        v_fma_f32 v7, -v212, v76, v7
        v_fma_f32 v7, -v213, v77, v7
        v_fma_f32 v7, -v214, v78, v7
        v_fma_f32 v7, -v215, v79, v7
        v_fma_f32 v7, -v216, v80, v7
        v_fma_f32 v7, -v217, v81, v7
        v_fma_f32 v7, -v218, v82, v7
        v_fma_f32 v7, -v219, v83, v7
        v_fma_f32 v7, -v220, v84, v7
        v_fma_f32 v7, -v221, v85, v7
        v_mul_f32 v86, v206, v7
        // and what this token reads back out
        v_mul_f32 v118, v190, v54
        v_fmac_f32 v118, v224, v72
        v_fmac_f32 v118, v225, v73
        v_fmac_f32 v118, v226, v74
        v_fmac_f32 v118, v227, v75
        v_fmac_f32 v118, v228, v76
        v_fmac_f32 v118, v229, v77
        v_fmac_f32 v118, v230, v78
        v_fmac_f32 v118, v231, v79
        v_fmac_f32 v118, v232, v80
        v_fmac_f32 v118, v233, v81
        v_fmac_f32 v118, v234, v82
        v_fmac_f32 v118, v235, v83
        v_fmac_f32 v118, v236, v84
        v_fmac_f32 v118, v237, v85
        v_fmac_f32 v118, v238, v86
        v_fma_f32 v7, -v190, v38, v174
        v_fma_f32 v7, -v208, v88, v7
        v_fma_f32 v7, -v209, v89, v7
        v_fma_f32 v7, -v210, v90, v7
        v_fma_f32 v7, -v211, v91, v7
        v_fma_f32 v7, -v212, v92, v7
        v_fma_f32 v7, -v213, v93, v7
        v_fma_f32 v7, -v214, v94, v7
        v_fma_f32 v7, -v215, v95, v7
        v_fma_f32 v7, -v216, v96, v7
        v_fma_f32 v7, -v217, v97, v7
        v_fma_f32 v7, -v218, v98, v7
        v_fma_f32 v7, -v219, v99, v7
        v_fma_f32 v7, -v220, v100, v7
        v_fma_f32 v7, -v221, v101, v7
        v_mul_f32 v102, v206, v7
        // and what this token reads back out
        v_mul_f32 v134, v190, v70
        v_fmac_f32 v134, v224, v88
        v_fmac_f32 v134, v225, v89
        v_fmac_f32 v134, v226, v90
        v_fmac_f32 v134, v227, v91
        v_fmac_f32 v134, v228, v92
        v_fmac_f32 v134, v229, v93
        v_fmac_f32 v134, v230, v94
        v_fmac_f32 v134, v231, v95
        v_fmac_f32 v134, v232, v96
        v_fmac_f32 v134, v233, v97
        v_fmac_f32 v134, v234, v98
        v_fmac_f32 v134, v235, v99
        v_fmac_f32 v134, v236, v100
        v_fmac_f32 v134, v237, v101
        v_fmac_f32 v134, v238, v102
        // the gram rows this token reads, both of them in one wait, for both values
        ds_load_b128 v[208:211], v6 offset:17472
        ds_load_b128 v[224:227], v6 offset:18496
        ds_load_b128 v[212:215], v6 offset:17488
        ds_load_b128 v[228:231], v6 offset:18512
        ds_load_b128 v[216:219], v6 offset:17504
        ds_load_b128 v[232:235], v6 offset:18528
        ds_load_b128 v[220:223], v6 offset:17520
        ds_load_b128 v[236:239], v6 offset:18544
        s_wait_dscnt 0x0
        v_fma_f32 v7, -v191, v23, v159
        v_fma_f32 v7, -v208, v72, v7
        v_fma_f32 v7, -v209, v73, v7
        v_fma_f32 v7, -v210, v74, v7
        v_fma_f32 v7, -v211, v75, v7
        v_fma_f32 v7, -v212, v76, v7
        v_fma_f32 v7, -v213, v77, v7
        v_fma_f32 v7, -v214, v78, v7
        v_fma_f32 v7, -v215, v79, v7
        v_fma_f32 v7, -v216, v80, v7
        v_fma_f32 v7, -v217, v81, v7
        v_fma_f32 v7, -v218, v82, v7
        v_fma_f32 v7, -v219, v83, v7
        v_fma_f32 v7, -v220, v84, v7
        v_fma_f32 v7, -v221, v85, v7
        v_fma_f32 v7, -v222, v86, v7
        v_mul_f32 v87, v207, v7
        // and what this token reads back out
        v_mul_f32 v119, v191, v55
        v_fmac_f32 v119, v224, v72
        v_fmac_f32 v119, v225, v73
        v_fmac_f32 v119, v226, v74
        v_fmac_f32 v119, v227, v75
        v_fmac_f32 v119, v228, v76
        v_fmac_f32 v119, v229, v77
        v_fmac_f32 v119, v230, v78
        v_fmac_f32 v119, v231, v79
        v_fmac_f32 v119, v232, v80
        v_fmac_f32 v119, v233, v81
        v_fmac_f32 v119, v234, v82
        v_fmac_f32 v119, v235, v83
        v_fmac_f32 v119, v236, v84
        v_fmac_f32 v119, v237, v85
        v_fmac_f32 v119, v238, v86
        v_fmac_f32 v119, v239, v87
        v_fma_f32 v7, -v191, v39, v175
        v_fma_f32 v7, -v208, v88, v7
        v_fma_f32 v7, -v209, v89, v7
        v_fma_f32 v7, -v210, v90, v7
        v_fma_f32 v7, -v211, v91, v7
        v_fma_f32 v7, -v212, v92, v7
        v_fma_f32 v7, -v213, v93, v7
        v_fma_f32 v7, -v214, v94, v7
        v_fma_f32 v7, -v215, v95, v7
        v_fma_f32 v7, -v216, v96, v7
        v_fma_f32 v7, -v217, v97, v7
        v_fma_f32 v7, -v218, v98, v7
        v_fma_f32 v7, -v219, v99, v7
        v_fma_f32 v7, -v220, v100, v7
        v_fma_f32 v7, -v221, v101, v7
        v_fma_f32 v7, -v222, v102, v7
        v_mul_f32 v103, v207, v7
        // and what this token reads back out
        v_mul_f32 v135, v191, v71
        v_fmac_f32 v135, v224, v88
        v_fmac_f32 v135, v225, v89
        v_fmac_f32 v135, v226, v90
        v_fmac_f32 v135, v227, v91
        v_fmac_f32 v135, v228, v92
        v_fmac_f32 v135, v229, v93
        v_fmac_f32 v135, v230, v94
        v_fmac_f32 v135, v231, v95
        v_fmac_f32 v135, v232, v96
        v_fmac_f32 v135, v233, v97
        v_fmac_f32 v135, v234, v98
        v_fmac_f32 v135, v235, v99
        v_fmac_f32 v135, v236, v100
        v_fmac_f32 v135, v237, v101
        v_fmac_f32 v135, v238, v102
        v_fmac_f32 v135, v239, v103
        // the outputs go out where their tokens sit, once the whole group is solved: a
        // padding token of the last group (its inputs the last real token's) into its own
        // row, so every row of the group the pass reads holds a number (ADR-0063 amendment
        // of 2026-11-08); a real token's row is what it was
        v_cmp_eq_u32 vcc_lo, 0, v4
        s_and_saveexec_b32 s40, vcc_lo
        s_add_u32 s35, s33, 0
        s_mul_i32 s37, s35, s31
        s_wait_alu 0xfffe
        s_add_u32 s37, s27, s37
        s_wait_alu 0xfffe
        v_add_u32 v142, s37, v3
        v_lshlrev_b32 v142, 2, v142
        global_store_dword v142, v104, s[4:5] offset:0
        global_store_dword v142, v120, s[4:5] offset:4
        s_add_u32 s35, s33, 1
        s_mul_i32 s37, s35, s31
        s_wait_alu 0xfffe
        s_add_u32 s37, s27, s37
        s_wait_alu 0xfffe
        v_add_u32 v142, s37, v3
        v_lshlrev_b32 v142, 2, v142
        global_store_dword v142, v105, s[4:5] offset:0
        global_store_dword v142, v121, s[4:5] offset:4
        s_add_u32 s35, s33, 2
        s_mul_i32 s37, s35, s31
        s_wait_alu 0xfffe
        s_add_u32 s37, s27, s37
        s_wait_alu 0xfffe
        v_add_u32 v142, s37, v3
        v_lshlrev_b32 v142, 2, v142
        global_store_dword v142, v106, s[4:5] offset:0
        global_store_dword v142, v122, s[4:5] offset:4
        s_add_u32 s35, s33, 3
        s_mul_i32 s37, s35, s31
        s_wait_alu 0xfffe
        s_add_u32 s37, s27, s37
        s_wait_alu 0xfffe
        v_add_u32 v142, s37, v3
        v_lshlrev_b32 v142, 2, v142
        global_store_dword v142, v107, s[4:5] offset:0
        global_store_dword v142, v123, s[4:5] offset:4
        s_add_u32 s35, s33, 4
        s_mul_i32 s37, s35, s31
        s_wait_alu 0xfffe
        s_add_u32 s37, s27, s37
        s_wait_alu 0xfffe
        v_add_u32 v142, s37, v3
        v_lshlrev_b32 v142, 2, v142
        global_store_dword v142, v108, s[4:5] offset:0
        global_store_dword v142, v124, s[4:5] offset:4
        s_add_u32 s35, s33, 5
        s_mul_i32 s37, s35, s31
        s_wait_alu 0xfffe
        s_add_u32 s37, s27, s37
        s_wait_alu 0xfffe
        v_add_u32 v142, s37, v3
        v_lshlrev_b32 v142, 2, v142
        global_store_dword v142, v109, s[4:5] offset:0
        global_store_dword v142, v125, s[4:5] offset:4
        s_add_u32 s35, s33, 6
        s_mul_i32 s37, s35, s31
        s_wait_alu 0xfffe
        s_add_u32 s37, s27, s37
        s_wait_alu 0xfffe
        v_add_u32 v142, s37, v3
        v_lshlrev_b32 v142, 2, v142
        global_store_dword v142, v110, s[4:5] offset:0
        global_store_dword v142, v126, s[4:5] offset:4
        s_add_u32 s35, s33, 7
        s_mul_i32 s37, s35, s31
        s_wait_alu 0xfffe
        s_add_u32 s37, s27, s37
        s_wait_alu 0xfffe
        v_add_u32 v142, s37, v3
        v_lshlrev_b32 v142, 2, v142
        global_store_dword v142, v111, s[4:5] offset:0
        global_store_dword v142, v127, s[4:5] offset:4
        s_add_u32 s35, s33, 8
        s_mul_i32 s37, s35, s31
        s_wait_alu 0xfffe
        s_add_u32 s37, s27, s37
        s_wait_alu 0xfffe
        v_add_u32 v142, s37, v3
        v_lshlrev_b32 v142, 2, v142
        global_store_dword v142, v112, s[4:5] offset:0
        global_store_dword v142, v128, s[4:5] offset:4
        s_add_u32 s35, s33, 9
        s_mul_i32 s37, s35, s31
        s_wait_alu 0xfffe
        s_add_u32 s37, s27, s37
        s_wait_alu 0xfffe
        v_add_u32 v142, s37, v3
        v_lshlrev_b32 v142, 2, v142
        global_store_dword v142, v113, s[4:5] offset:0
        global_store_dword v142, v129, s[4:5] offset:4
        s_add_u32 s35, s33, 10
        s_mul_i32 s37, s35, s31
        s_wait_alu 0xfffe
        s_add_u32 s37, s27, s37
        s_wait_alu 0xfffe
        v_add_u32 v142, s37, v3
        v_lshlrev_b32 v142, 2, v142
        global_store_dword v142, v114, s[4:5] offset:0
        global_store_dword v142, v130, s[4:5] offset:4
        s_add_u32 s35, s33, 11
        s_mul_i32 s37, s35, s31
        s_wait_alu 0xfffe
        s_add_u32 s37, s27, s37
        s_wait_alu 0xfffe
        v_add_u32 v142, s37, v3
        v_lshlrev_b32 v142, 2, v142
        global_store_dword v142, v115, s[4:5] offset:0
        global_store_dword v142, v131, s[4:5] offset:4
        s_add_u32 s35, s33, 12
        s_mul_i32 s37, s35, s31
        s_wait_alu 0xfffe
        s_add_u32 s37, s27, s37
        s_wait_alu 0xfffe
        v_add_u32 v142, s37, v3
        v_lshlrev_b32 v142, 2, v142
        global_store_dword v142, v116, s[4:5] offset:0
        global_store_dword v142, v132, s[4:5] offset:4
        s_add_u32 s35, s33, 13
        s_mul_i32 s37, s35, s31
        s_wait_alu 0xfffe
        s_add_u32 s37, s27, s37
        s_wait_alu 0xfffe
        v_add_u32 v142, s37, v3
        v_lshlrev_b32 v142, 2, v142
        global_store_dword v142, v117, s[4:5] offset:0
        global_store_dword v142, v133, s[4:5] offset:4
        s_add_u32 s35, s33, 14
        s_mul_i32 s37, s35, s31
        s_wait_alu 0xfffe
        s_add_u32 s37, s27, s37
        s_wait_alu 0xfffe
        v_add_u32 v142, s37, v3
        v_lshlrev_b32 v142, 2, v142
        global_store_dword v142, v118, s[4:5] offset:0
        global_store_dword v142, v134, s[4:5] offset:4
        s_add_u32 s35, s33, 15
        s_mul_i32 s37, s35, s31
        s_wait_alu 0xfffe
        s_add_u32 s37, s27, s37
        s_wait_alu 0xfffe
        v_add_u32 v142, s37, v3
        v_lshlrev_b32 v142, 2, v142
        global_store_dword v142, v119, s[4:5] offset:0
        global_store_dword v142, v135, s[4:5] offset:4
        s_mov_b32 exec_lo, s40
        // the state, read a second time and written once: decayed over the whole group and
        // carrying every correction the group made, each decayed from where it was made
        v_mov_b32 v136, 18620
        ds_load_b32 v137, v136
        s_wait_dscnt 0x0
        v_mov_b32 v136, 18560
        ds_load_b32 v138, v136
        s_wait_dscnt 0x0
        v_sub_f32 v139, v137, v138
        v_mul_f32 v139, 0x3fb8aa3b, v139
        v_exp_f32 v139, v139
        s_nop 1
        v_mul_f32 v104, v139, v72
        v_mul_f32 v120, v139, v88
        v_mov_b32 v136, 18564
        ds_load_b32 v138, v136
        s_wait_dscnt 0x0
        v_sub_f32 v139, v137, v138
        v_mul_f32 v139, 0x3fb8aa3b, v139
        v_exp_f32 v139, v139
        s_nop 1
        v_mul_f32 v105, v139, v73
        v_mul_f32 v121, v139, v89
        v_mov_b32 v136, 18568
        ds_load_b32 v138, v136
        s_wait_dscnt 0x0
        v_sub_f32 v139, v137, v138
        v_mul_f32 v139, 0x3fb8aa3b, v139
        v_exp_f32 v139, v139
        s_nop 1
        v_mul_f32 v106, v139, v74
        v_mul_f32 v122, v139, v90
        v_mov_b32 v136, 18572
        ds_load_b32 v138, v136
        s_wait_dscnt 0x0
        v_sub_f32 v139, v137, v138
        v_mul_f32 v139, 0x3fb8aa3b, v139
        v_exp_f32 v139, v139
        s_nop 1
        v_mul_f32 v107, v139, v75
        v_mul_f32 v123, v139, v91
        v_mov_b32 v136, 18576
        ds_load_b32 v138, v136
        s_wait_dscnt 0x0
        v_sub_f32 v139, v137, v138
        v_mul_f32 v139, 0x3fb8aa3b, v139
        v_exp_f32 v139, v139
        s_nop 1
        v_mul_f32 v108, v139, v76
        v_mul_f32 v124, v139, v92
        v_mov_b32 v136, 18580
        ds_load_b32 v138, v136
        s_wait_dscnt 0x0
        v_sub_f32 v139, v137, v138
        v_mul_f32 v139, 0x3fb8aa3b, v139
        v_exp_f32 v139, v139
        s_nop 1
        v_mul_f32 v109, v139, v77
        v_mul_f32 v125, v139, v93
        v_mov_b32 v136, 18584
        ds_load_b32 v138, v136
        s_wait_dscnt 0x0
        v_sub_f32 v139, v137, v138
        v_mul_f32 v139, 0x3fb8aa3b, v139
        v_exp_f32 v139, v139
        s_nop 1
        v_mul_f32 v110, v139, v78
        v_mul_f32 v126, v139, v94
        v_mov_b32 v136, 18588
        ds_load_b32 v138, v136
        s_wait_dscnt 0x0
        v_sub_f32 v139, v137, v138
        v_mul_f32 v139, 0x3fb8aa3b, v139
        v_exp_f32 v139, v139
        s_nop 1
        v_mul_f32 v111, v139, v79
        v_mul_f32 v127, v139, v95
        v_mov_b32 v136, 18592
        ds_load_b32 v138, v136
        s_wait_dscnt 0x0
        v_sub_f32 v139, v137, v138
        v_mul_f32 v139, 0x3fb8aa3b, v139
        v_exp_f32 v139, v139
        s_nop 1
        v_mul_f32 v112, v139, v80
        v_mul_f32 v128, v139, v96
        v_mov_b32 v136, 18596
        ds_load_b32 v138, v136
        s_wait_dscnt 0x0
        v_sub_f32 v139, v137, v138
        v_mul_f32 v139, 0x3fb8aa3b, v139
        v_exp_f32 v139, v139
        s_nop 1
        v_mul_f32 v113, v139, v81
        v_mul_f32 v129, v139, v97
        v_mov_b32 v136, 18600
        ds_load_b32 v138, v136
        s_wait_dscnt 0x0
        v_sub_f32 v139, v137, v138
        v_mul_f32 v139, 0x3fb8aa3b, v139
        v_exp_f32 v139, v139
        s_nop 1
        v_mul_f32 v114, v139, v82
        v_mul_f32 v130, v139, v98
        v_mov_b32 v136, 18604
        ds_load_b32 v138, v136
        s_wait_dscnt 0x0
        v_sub_f32 v139, v137, v138
        v_mul_f32 v139, 0x3fb8aa3b, v139
        v_exp_f32 v139, v139
        s_nop 1
        v_mul_f32 v115, v139, v83
        v_mul_f32 v131, v139, v99
        v_mov_b32 v136, 18608
        ds_load_b32 v138, v136
        s_wait_dscnt 0x0
        v_sub_f32 v139, v137, v138
        v_mul_f32 v139, 0x3fb8aa3b, v139
        v_exp_f32 v139, v139
        s_nop 1
        v_mul_f32 v116, v139, v84
        v_mul_f32 v132, v139, v100
        v_mov_b32 v136, 18612
        ds_load_b32 v138, v136
        s_wait_dscnt 0x0
        v_sub_f32 v139, v137, v138
        v_mul_f32 v139, 0x3fb8aa3b, v139
        v_exp_f32 v139, v139
        s_nop 1
        v_mul_f32 v117, v139, v85
        v_mul_f32 v133, v139, v101
        v_mov_b32 v136, 18616
        ds_load_b32 v138, v136
        s_wait_dscnt 0x0
        v_sub_f32 v139, v137, v138
        v_mul_f32 v139, 0x3fb8aa3b, v139
        v_exp_f32 v139, v139
        s_nop 1
        v_mul_f32 v118, v139, v86
        v_mul_f32 v134, v139, v102
        v_mov_b32 v136, 18620
        ds_load_b32 v138, v136
        s_wait_dscnt 0x0
        v_sub_f32 v139, v137, v138
        v_mul_f32 v139, 0x3fb8aa3b, v139
        v_exp_f32 v139, v139
        s_nop 1
        v_mul_f32 v119, v139, v87
        v_mul_f32 v135, v139, v103
        v_mul_f32 v137, 0x3fb8aa3b, v137
        v_exp_f32 v137, v137
        s_nop 1
        v_mov_b32 v136, v1
        v_mov_b32 v143, v5
        s_mov_b32 s35, 0
        global_load_dwordx4 v[138:141], v136, s[6:7] offset:0
        global_load_dwordx4 v[216:219], v136, s[6:7] offset:512
.Lcarry:
        v_add_u32 v142, 16, v136
        global_load_dwordx4 v[176:179], v142, s[6:7] offset:0
        global_load_dwordx4 v[220:223], v142, s[6:7] offset:512
        s_wait_loadcnt 0x2
        v_mul_f32 v138, v137, v138
        v_mul_f32 v216, v137, v216
        v_add_u32 v142, 0, v143
        ds_load_b128 v[144:147], v142
        v_add_u32 v142, 16, v143
        ds_load_b128 v[148:151], v142
        v_add_u32 v142, 32, v143
        ds_load_b128 v[152:155], v142
        v_add_u32 v142, 48, v143
        ds_load_b128 v[156:159], v142
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        v_fmac_f32 v138, v144, v104
        v_fmac_f32 v138, v145, v105
        v_fmac_f32 v138, v146, v106
        v_fmac_f32 v138, v147, v107
        v_fmac_f32 v138, v148, v108
        v_fmac_f32 v138, v149, v109
        v_fmac_f32 v138, v150, v110
        v_fmac_f32 v138, v151, v111
        v_fmac_f32 v138, v152, v112
        v_fmac_f32 v138, v153, v113
        v_fmac_f32 v138, v154, v114
        v_fmac_f32 v138, v155, v115
        v_fmac_f32 v138, v156, v116
        v_fmac_f32 v138, v157, v117
        v_fmac_f32 v138, v158, v118
        v_fmac_f32 v138, v159, v119
        v_fmac_f32 v216, v144, v120
        v_fmac_f32 v216, v145, v121
        v_fmac_f32 v216, v146, v122
        v_fmac_f32 v216, v147, v123
        v_fmac_f32 v216, v148, v124
        v_fmac_f32 v216, v149, v125
        v_fmac_f32 v216, v150, v126
        v_fmac_f32 v216, v151, v127
        v_fmac_f32 v216, v152, v128
        v_fmac_f32 v216, v153, v129
        v_fmac_f32 v216, v154, v130
        v_fmac_f32 v216, v155, v131
        v_fmac_f32 v216, v156, v132
        v_fmac_f32 v216, v157, v133
        v_fmac_f32 v216, v158, v134
        v_fmac_f32 v216, v159, v135
        v_mul_f32 v139, v137, v139
        v_mul_f32 v217, v137, v217
        v_add_u32 v142, 64, v143
        ds_load_b128 v[144:147], v142
        v_add_u32 v142, 80, v143
        ds_load_b128 v[148:151], v142
        v_add_u32 v142, 96, v143
        ds_load_b128 v[152:155], v142
        v_add_u32 v142, 112, v143
        ds_load_b128 v[156:159], v142
        s_wait_dscnt 0x0
        v_fmac_f32 v139, v144, v104
        v_fmac_f32 v139, v145, v105
        v_fmac_f32 v139, v146, v106
        v_fmac_f32 v139, v147, v107
        v_fmac_f32 v139, v148, v108
        v_fmac_f32 v139, v149, v109
        v_fmac_f32 v139, v150, v110
        v_fmac_f32 v139, v151, v111
        v_fmac_f32 v139, v152, v112
        v_fmac_f32 v139, v153, v113
        v_fmac_f32 v139, v154, v114
        v_fmac_f32 v139, v155, v115
        v_fmac_f32 v139, v156, v116
        v_fmac_f32 v139, v157, v117
        v_fmac_f32 v139, v158, v118
        v_fmac_f32 v139, v159, v119
        v_fmac_f32 v217, v144, v120
        v_fmac_f32 v217, v145, v121
        v_fmac_f32 v217, v146, v122
        v_fmac_f32 v217, v147, v123
        v_fmac_f32 v217, v148, v124
        v_fmac_f32 v217, v149, v125
        v_fmac_f32 v217, v150, v126
        v_fmac_f32 v217, v151, v127
        v_fmac_f32 v217, v152, v128
        v_fmac_f32 v217, v153, v129
        v_fmac_f32 v217, v154, v130
        v_fmac_f32 v217, v155, v131
        v_fmac_f32 v217, v156, v132
        v_fmac_f32 v217, v157, v133
        v_fmac_f32 v217, v158, v134
        v_fmac_f32 v217, v159, v135
        v_mul_f32 v140, v137, v140
        v_mul_f32 v218, v137, v218
        v_add_u32 v142, 128, v143
        ds_load_b128 v[144:147], v142
        v_add_u32 v142, 144, v143
        ds_load_b128 v[148:151], v142
        v_add_u32 v142, 160, v143
        ds_load_b128 v[152:155], v142
        v_add_u32 v142, 176, v143
        ds_load_b128 v[156:159], v142
        s_wait_dscnt 0x0
        v_fmac_f32 v140, v144, v104
        v_fmac_f32 v140, v145, v105
        v_fmac_f32 v140, v146, v106
        v_fmac_f32 v140, v147, v107
        v_fmac_f32 v140, v148, v108
        v_fmac_f32 v140, v149, v109
        v_fmac_f32 v140, v150, v110
        v_fmac_f32 v140, v151, v111
        v_fmac_f32 v140, v152, v112
        v_fmac_f32 v140, v153, v113
        v_fmac_f32 v140, v154, v114
        v_fmac_f32 v140, v155, v115
        v_fmac_f32 v140, v156, v116
        v_fmac_f32 v140, v157, v117
        v_fmac_f32 v140, v158, v118
        v_fmac_f32 v140, v159, v119
        v_fmac_f32 v218, v144, v120
        v_fmac_f32 v218, v145, v121
        v_fmac_f32 v218, v146, v122
        v_fmac_f32 v218, v147, v123
        v_fmac_f32 v218, v148, v124
        v_fmac_f32 v218, v149, v125
        v_fmac_f32 v218, v150, v126
        v_fmac_f32 v218, v151, v127
        v_fmac_f32 v218, v152, v128
        v_fmac_f32 v218, v153, v129
        v_fmac_f32 v218, v154, v130
        v_fmac_f32 v218, v155, v131
        v_fmac_f32 v218, v156, v132
        v_fmac_f32 v218, v157, v133
        v_fmac_f32 v218, v158, v134
        v_fmac_f32 v218, v159, v135
        v_mul_f32 v141, v137, v141
        v_mul_f32 v219, v137, v219
        v_add_u32 v142, 192, v143
        ds_load_b128 v[144:147], v142
        v_add_u32 v142, 208, v143
        ds_load_b128 v[148:151], v142
        v_add_u32 v142, 224, v143
        ds_load_b128 v[152:155], v142
        v_add_u32 v142, 240, v143
        ds_load_b128 v[156:159], v142
        s_wait_dscnt 0x0
        v_fmac_f32 v141, v144, v104
        v_fmac_f32 v141, v145, v105
        v_fmac_f32 v141, v146, v106
        v_fmac_f32 v141, v147, v107
        v_fmac_f32 v141, v148, v108
        v_fmac_f32 v141, v149, v109
        v_fmac_f32 v141, v150, v110
        v_fmac_f32 v141, v151, v111
        v_fmac_f32 v141, v152, v112
        v_fmac_f32 v141, v153, v113
        v_fmac_f32 v141, v154, v114
        v_fmac_f32 v141, v155, v115
        v_fmac_f32 v141, v156, v116
        v_fmac_f32 v141, v157, v117
        v_fmac_f32 v141, v158, v118
        v_fmac_f32 v141, v159, v119
        v_fmac_f32 v219, v144, v120
        v_fmac_f32 v219, v145, v121
        v_fmac_f32 v219, v146, v122
        v_fmac_f32 v219, v147, v123
        v_fmac_f32 v219, v148, v124
        v_fmac_f32 v219, v149, v125
        v_fmac_f32 v219, v150, v126
        v_fmac_f32 v219, v151, v127
        v_fmac_f32 v219, v152, v128
        v_fmac_f32 v219, v153, v129
        v_fmac_f32 v219, v154, v130
        v_fmac_f32 v219, v155, v131
        v_fmac_f32 v219, v156, v132
        v_fmac_f32 v219, v157, v133
        v_fmac_f32 v219, v158, v134
        v_fmac_f32 v219, v159, v135
        v_add_u32 v142, 0, v136
        global_store_dwordx4 v142, v[138:141], s[6:7] offset:0
        global_store_dwordx4 v142, v[216:219], s[6:7] offset:512
        v_add_u32 v142, 32, v136
        global_load_dwordx4 v[138:141], v142, s[6:7] offset:0
        global_load_dwordx4 v[216:219], v142, s[6:7] offset:512
        s_wait_loadcnt 0x2
        v_mul_f32 v176, v137, v176
        v_mul_f32 v220, v137, v220
        v_add_u32 v142, 256, v143
        ds_load_b128 v[144:147], v142
        v_add_u32 v142, 272, v143
        ds_load_b128 v[148:151], v142
        v_add_u32 v142, 288, v143
        ds_load_b128 v[152:155], v142
        v_add_u32 v142, 304, v143
        ds_load_b128 v[156:159], v142
        s_wait_dscnt 0x0
        v_fmac_f32 v176, v144, v104
        v_fmac_f32 v176, v145, v105
        v_fmac_f32 v176, v146, v106
        v_fmac_f32 v176, v147, v107
        v_fmac_f32 v176, v148, v108
        v_fmac_f32 v176, v149, v109
        v_fmac_f32 v176, v150, v110
        v_fmac_f32 v176, v151, v111
        v_fmac_f32 v176, v152, v112
        v_fmac_f32 v176, v153, v113
        v_fmac_f32 v176, v154, v114
        v_fmac_f32 v176, v155, v115
        v_fmac_f32 v176, v156, v116
        v_fmac_f32 v176, v157, v117
        v_fmac_f32 v176, v158, v118
        v_fmac_f32 v176, v159, v119
        v_fmac_f32 v220, v144, v120
        v_fmac_f32 v220, v145, v121
        v_fmac_f32 v220, v146, v122
        v_fmac_f32 v220, v147, v123
        v_fmac_f32 v220, v148, v124
        v_fmac_f32 v220, v149, v125
        v_fmac_f32 v220, v150, v126
        v_fmac_f32 v220, v151, v127
        v_fmac_f32 v220, v152, v128
        v_fmac_f32 v220, v153, v129
        v_fmac_f32 v220, v154, v130
        v_fmac_f32 v220, v155, v131
        v_fmac_f32 v220, v156, v132
        v_fmac_f32 v220, v157, v133
        v_fmac_f32 v220, v158, v134
        v_fmac_f32 v220, v159, v135
        v_mul_f32 v177, v137, v177
        v_mul_f32 v221, v137, v221
        v_add_u32 v142, 320, v143
        ds_load_b128 v[144:147], v142
        v_add_u32 v142, 336, v143
        ds_load_b128 v[148:151], v142
        v_add_u32 v142, 352, v143
        ds_load_b128 v[152:155], v142
        v_add_u32 v142, 368, v143
        ds_load_b128 v[156:159], v142
        s_wait_dscnt 0x0
        v_fmac_f32 v177, v144, v104
        v_fmac_f32 v177, v145, v105
        v_fmac_f32 v177, v146, v106
        v_fmac_f32 v177, v147, v107
        v_fmac_f32 v177, v148, v108
        v_fmac_f32 v177, v149, v109
        v_fmac_f32 v177, v150, v110
        v_fmac_f32 v177, v151, v111
        v_fmac_f32 v177, v152, v112
        v_fmac_f32 v177, v153, v113
        v_fmac_f32 v177, v154, v114
        v_fmac_f32 v177, v155, v115
        v_fmac_f32 v177, v156, v116
        v_fmac_f32 v177, v157, v117
        v_fmac_f32 v177, v158, v118
        v_fmac_f32 v177, v159, v119
        v_fmac_f32 v221, v144, v120
        v_fmac_f32 v221, v145, v121
        v_fmac_f32 v221, v146, v122
        v_fmac_f32 v221, v147, v123
        v_fmac_f32 v221, v148, v124
        v_fmac_f32 v221, v149, v125
        v_fmac_f32 v221, v150, v126
        v_fmac_f32 v221, v151, v127
        v_fmac_f32 v221, v152, v128
        v_fmac_f32 v221, v153, v129
        v_fmac_f32 v221, v154, v130
        v_fmac_f32 v221, v155, v131
        v_fmac_f32 v221, v156, v132
        v_fmac_f32 v221, v157, v133
        v_fmac_f32 v221, v158, v134
        v_fmac_f32 v221, v159, v135
        v_mul_f32 v178, v137, v178
        v_mul_f32 v222, v137, v222
        v_add_u32 v142, 384, v143
        ds_load_b128 v[144:147], v142
        v_add_u32 v142, 400, v143
        ds_load_b128 v[148:151], v142
        v_add_u32 v142, 416, v143
        ds_load_b128 v[152:155], v142
        v_add_u32 v142, 432, v143
        ds_load_b128 v[156:159], v142
        s_wait_dscnt 0x0
        v_fmac_f32 v178, v144, v104
        v_fmac_f32 v178, v145, v105
        v_fmac_f32 v178, v146, v106
        v_fmac_f32 v178, v147, v107
        v_fmac_f32 v178, v148, v108
        v_fmac_f32 v178, v149, v109
        v_fmac_f32 v178, v150, v110
        v_fmac_f32 v178, v151, v111
        v_fmac_f32 v178, v152, v112
        v_fmac_f32 v178, v153, v113
        v_fmac_f32 v178, v154, v114
        v_fmac_f32 v178, v155, v115
        v_fmac_f32 v178, v156, v116
        v_fmac_f32 v178, v157, v117
        v_fmac_f32 v178, v158, v118
        v_fmac_f32 v178, v159, v119
        v_fmac_f32 v222, v144, v120
        v_fmac_f32 v222, v145, v121
        v_fmac_f32 v222, v146, v122
        v_fmac_f32 v222, v147, v123
        v_fmac_f32 v222, v148, v124
        v_fmac_f32 v222, v149, v125
        v_fmac_f32 v222, v150, v126
        v_fmac_f32 v222, v151, v127
        v_fmac_f32 v222, v152, v128
        v_fmac_f32 v222, v153, v129
        v_fmac_f32 v222, v154, v130
        v_fmac_f32 v222, v155, v131
        v_fmac_f32 v222, v156, v132
        v_fmac_f32 v222, v157, v133
        v_fmac_f32 v222, v158, v134
        v_fmac_f32 v222, v159, v135
        v_mul_f32 v179, v137, v179
        v_mul_f32 v223, v137, v223
        v_add_u32 v142, 448, v143
        ds_load_b128 v[144:147], v142
        v_add_u32 v142, 464, v143
        ds_load_b128 v[148:151], v142
        v_add_u32 v142, 480, v143
        ds_load_b128 v[152:155], v142
        v_add_u32 v142, 496, v143
        ds_load_b128 v[156:159], v142
        s_wait_dscnt 0x0
        v_fmac_f32 v179, v144, v104
        v_fmac_f32 v179, v145, v105
        v_fmac_f32 v179, v146, v106
        v_fmac_f32 v179, v147, v107
        v_fmac_f32 v179, v148, v108
        v_fmac_f32 v179, v149, v109
        v_fmac_f32 v179, v150, v110
        v_fmac_f32 v179, v151, v111
        v_fmac_f32 v179, v152, v112
        v_fmac_f32 v179, v153, v113
        v_fmac_f32 v179, v154, v114
        v_fmac_f32 v179, v155, v115
        v_fmac_f32 v179, v156, v116
        v_fmac_f32 v179, v157, v117
        v_fmac_f32 v179, v158, v118
        v_fmac_f32 v179, v159, v119
        v_fmac_f32 v223, v144, v120
        v_fmac_f32 v223, v145, v121
        v_fmac_f32 v223, v146, v122
        v_fmac_f32 v223, v147, v123
        v_fmac_f32 v223, v148, v124
        v_fmac_f32 v223, v149, v125
        v_fmac_f32 v223, v150, v126
        v_fmac_f32 v223, v151, v127
        v_fmac_f32 v223, v152, v128
        v_fmac_f32 v223, v153, v129
        v_fmac_f32 v223, v154, v130
        v_fmac_f32 v223, v155, v131
        v_fmac_f32 v223, v156, v132
        v_fmac_f32 v223, v157, v133
        v_fmac_f32 v223, v158, v134
        v_fmac_f32 v223, v159, v135
        v_add_u32 v142, 16, v136
        global_store_dwordx4 v142, v[176:179], s[6:7] offset:0
        global_store_dwordx4 v142, v[220:223], s[6:7] offset:512
        v_add_u32 v136, 32, v136
        v_add_u32 v143, 512, v143
        s_add_u32 s35, s35, 8
        s_cmp_lt_u32 s35, 32
        s_cbranch_scc1 .Lcarry
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        s_add_u32 s33, s33, 16
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s33, s29
        s_cbranch_scc1 .Lgroup
        s_endpgm
