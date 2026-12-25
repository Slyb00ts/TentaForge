// =============================================================================
// File: phase_conv_causal_gfx1201_v1.s
// Description: Project-owned gfx1201 body of `conv_causal_gfx1201_v1.s` called by the persistent program (`phases_gfx1201_v1.s`): its workgroup id read from s92, its end a return through s[102:103], its denormal mode its launched form's.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj phase_conv_causal_gfx1201_v1.s
// =============================================================================

        .text
        // 128 threads: the whole workgroup calls it, the waves past them with no lane on, so every wave meets its barriers
        // the launched form's denormal mode (its compute_pgm_rsrc1)
        s_denorm_mode 0xc
        s_load_dwordx8 s[36:43], s[0:1], 0x0
        s_load_dwordx2 s[88:89], s[0:1], 0x20
        s_load_dword s85, s[0:1], 0x28
        s_load_dwordx4 s[44:47], s[0:1], 0x2c
        s_load_dword s80, s[0:1], 0x3c
        s_load_dwordx4 s[76:79], s[0:1], 0x40
        s_wait_kmcnt 0x0
        // the row this workgroup serves and the identifier it serves it under
        s_mov_b32 s74, s92
        s_cmp_eq_u32 s79, 0
        s_cbranch_scc1 .Lunfolded
        s_lshl_b32 s87, 1, s78
        s_sub_u32 s87, s87, 1
        s_and_b32 s84, s92, s87
        s_lshr_b32 s74, s92, s78
        s_cmp_lt_u32 s84, s79
        s_cbranch_scc1 .Lrow
        s_setpc_b64 s[102:103]
.Lrow:
        s_lshl_b32 s84, s84, 7
        s_add_u32 s76, s76, s84
        s_addc_u32 s77, s77, 0
        s_load_dwordx16 s[4:19], s[76:77], 0x0
        s_load_dwordx16 s[20:35], s[76:77], 0x40
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        s_add_u32 s36, s36, s4
        s_addc_u32 s37, s37, s5
        s_add_u32 s38, s38, s6
        s_addc_u32 s39, s39, s7
        s_add_u32 s40, s40, s8
        s_addc_u32 s41, s41, s9
.Lunfolded:
        // **A head's tokens cut into slices** (TF-P02-095 S16): an output reads four inputs
        // and nothing it wrote, so each slice of tokens is its own workgroup and walks only
        // its own tokens, every one computed exactly as before. s52 the slice, s74 the head,
        // s75 the slice's first token and s83 the one past its last.
        s_lshl_b32 s81, 1, s80
        s_sub_u32 s81, s81, 1
        s_and_b32 s52, s74, s81
        s_lshr_b32 s74, s74, s80
        s_add_u32 s82, s85, s81
        s_lshr_b32 s82, s82, s80
        s_wait_alu 0xfffe
        s_mul_i32 s75, s52, s82
        s_add_u32 s83, s75, s82
        s_min_u32 s83, s83, s85
        s_cmp_lt_u32 s75, s83
        s_cbranch_scc0 .Lempty
        s_mul_i32 s2, s74, 128
        s_wait_alu 0xfffe
        v_add_u32 v1, s2, v0
        v_cmp_lt_u32 vcc_lo, v1, s42
        s_and_saveexec_b32 s3, vcc_lo
        v_lshlrev_b32 v2, 2, v1
        s_lshl_b32 s48, s42, 2
        v_mov_b32 v20, v2
        s_wait_alu 0xfffe
        v_add_u32 v21, s48, v20
        v_add_u32 v22, s48, v21
        v_lshlrev_b32 v7, 4, v1
        global_load_dwordx4 v[8:11], v7, s[88:89]
        // the first slice continues the window; a later one reads its three inputs before it
        s_cmp_eq_u32 s75, 0
        s_cbranch_scc0 .Lfromrows
        global_load_dword v4, v20, s[40:41]
        global_load_dword v5, v21, s[40:41]
        global_load_dword v6, v22, s[40:41]
        s_cmp_eq_u32 s80, 0
        s_cbranch_scc1 .Lwindowed
        // Cut into slices, the first one writes the window the next chunk continues from:
        // the chunk's last three inputs, once it has read the window this one continues.
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_sub_u32 s53, s85, 3
        s_wait_alu 0xfffe
        s_mul_i32 s53, s53, s48
        s_wait_alu 0xfffe
        v_add_u32 v23, s53, v2
        global_load_dword v24, v23, s[38:39]
        v_add_u32 v23, s48, v23
        global_load_dword v25, v23, s[38:39]
        v_add_u32 v23, s48, v23
        global_load_dword v26, v23, s[38:39]
        s_wait_loadcnt 0x0
        global_store_dword v20, v24, s[40:41]
        global_store_dword v21, v25, s[40:41]
        global_store_dword v22, v26, s[40:41]
        s_branch .Lwindowed
.Lfromrows:
        s_sub_u32 s53, s75, 3
        s_wait_alu 0xfffe
        s_mul_i32 s53, s53, s48
        s_wait_alu 0xfffe
        v_add_u32 v23, s53, v2
        global_load_dword v4, v23, s[38:39]
        v_add_u32 v23, s48, v23
        global_load_dword v5, v23, s[38:39]
        v_add_u32 v23, s48, v23
        global_load_dword v6, v23, s[38:39]
.Lwindowed:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_mul_i32 s53, s75, s48
        s_wait_alu 0xfffe
        v_add_u32 v13, s53, v2
        s_mov_b32 s86, s75
.Ltoken:
        global_load_dword v3, v13, s[38:39]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_mul_f32 v12, v4, v8
        v_fmac_f32 v12, v5, v9
        v_fmac_f32 v12, v6, v10
        v_fmac_f32 v12, v3, v11
        // the activation belongs to the same pass, because it reads what was just written
        v_mul_f32 v14, 0x3fb8aa3b, v12
        v_xor_b32 v14, 0x80000000, v14
        v_exp_f32 v14, v14
        s_nop 1
        v_add_f32 v14, 1.0, v14
        v_rcp_f32 v14, v14
        s_nop 1
        v_mul_f32 v12, v12, v14
        // The length normalization of a head belongs to this pass: a workgroup owns exactly
        // one head's channels, so the sum it needs is its own and a second dispatch over the
        // same row would only be a launch and a round trip. The value channels take none.
        s_cmp_ge_u32 s74, s47
        s_cbranch_scc1 .Lplain
        v_mul_f32 v15, v12, v12
        v_add_f32 v15, v15, v15 row_shr:1 bound_ctrl:0
        v_add_f32 v15, v15, v15 row_shr:2 bound_ctrl:0
        v_add_f32 v15, v15, v15 row_shr:4 bound_ctrl:0
        v_add_f32 v15, v15, v15 row_shr:8 bound_ctrl:0
        v_readlane_b32 s49, v15, 15
        s_wait_alu 0xf1ff
        v_mov_b32 v16, s49
        v_add_f32 v15, v15, v16
        v_readlane_b32 s49, v15, 31
        v_lshrrev_b32 v17, 5, v0
        v_and_b32 v18, 31, v0
        v_lshlrev_b32 v19, 2, v17
        s_wait_alu 0xf1ff
        v_mov_b32 v23, s49
        v_cmp_eq_u32 vcc_lo, 0, v18
        s_and_saveexec_b32 s50, vcc_lo
        ds_store_b32 v19, v23
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s50
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        v_mov_b32 v24, 0
        v_mov_b32 v25, 0
        ds_load_b32 v26, v24 offset:0
        s_wait_dscnt 0x0
        v_add_f32 v25, v25, v26
        ds_load_b32 v26, v24 offset:4
        s_wait_dscnt 0x0
        v_add_f32 v25, v25, v26
        ds_load_b32 v26, v24 offset:8
        s_wait_dscnt 0x0
        v_add_f32 v25, v25, v26
        ds_load_b32 v26, v24 offset:12
        s_wait_dscnt 0x0
        v_add_f32 v25, v25, v26
        // the divisor is clamped from below rather than having epsilon added to the sum
        v_sqrt_f32 v25, v25
        v_max_f32 v25, s44, v25
        v_rcp_f32 v25, v25
        s_nop 1
        // the query half carries the recurrence's own scale, the key half carries one
        v_mov_b32 v26, 1.0
        v_mov_b32 v27, s45
        s_cmp_lt_u32 s74, s46
        s_cselect_b32 s51, 1, 0
        s_wait_alu 0xfffe
        s_cmp_eq_u32 s51, 0
        s_cbranch_scc1 .Lkeyhalf
        v_mov_b32 v26, v27
.Lkeyhalf:
        v_mul_f32 v25, v26, v25
        v_mul_f32 v12, v25, v12
        s_barrier_signal -1
        s_barrier_wait -1
.Lplain:
        global_store_dword v13, v12, s[36:37]
        v_mov_b32 v4, v5
        v_mov_b32 v5, v6
        v_mov_b32 v6, v3
        v_add_u32 v13, s48, v13
        s_add_u32 s86, s86, 1
        s_cmp_lt_u32 s86, s83
        s_cbranch_scc1 .Ltoken
        // the window the next chunk continues from, when the head is one slice
        s_cmp_eq_u32 s80, 0
        s_cbranch_scc0 .Lsliced
        global_store_dword v20, v4, s[40:41]
        global_store_dword v21, v5, s[40:41]
        global_store_dword v22, v6, s[40:41]
.Lsliced:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Ldone:
        s_mov_b32 exec_lo, s3
.Lempty:
        s_wait_alu 0xfffd
        s_setpc_b64 s[102:103]
