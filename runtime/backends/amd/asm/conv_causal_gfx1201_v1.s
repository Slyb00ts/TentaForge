// =============================================================================
// File: conv_causal_gfx1201_v1.s
// Description: Project-owned gfx1201 causal convolution of the recurrence channels over a whole chunk, with the window carried in device state and the activation folded in. Every thread owns one channel across every tap and every token, so the window lives in registers for the length of the chunk and neither reading it nor advancing it needs a barrier.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj conv_causal_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx2 s[12:13], s[0:1], 0x20
        s_load_dword s14, s[0:1], 0x28
        s_load_dwordx4 s[24:27], s[0:1], 0x2c
        s_load_dword s28, s[0:1], 0x3c
        s_load_dwordx4 s[60:63], s[0:1], 0x40
        s_wait_kmcnt 0x0
        // the row this workgroup serves and the identifier it serves it under
        s_mov_b32 s15, ttmp9
        s_cmp_eq_u32 s63, 0
        s_cbranch_scc1 .Lunfolded
        s_lshl_b32 s96, 1, s62
        s_sub_u32 s96, s96, 1
        s_and_b32 s97, ttmp9, s96
        s_lshr_b32 s15, ttmp9, s62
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
.Lunfolded:
        // **A head's tokens cut into slices** (TF-P02-095 S16): an output reads four inputs
        // and nothing it wrote, so each slice of tokens is its own workgroup and walks only
        // its own tokens, every one computed exactly as before. s30 the slice, s15 the head,
        // s32 the slice's first token and s33 the one past its last.
        s_lshl_b32 s29, 1, s28
        s_sub_u32 s29, s29, 1
        s_and_b32 s30, s15, s29
        s_lshr_b32 s15, s15, s28
        s_add_u32 s31, s14, s29
        s_lshr_b32 s31, s31, s28
        s_mul_i32 s32, s30, s31
        s_add_u32 s33, s32, s31
        s_min_u32 s33, s33, s14
        s_cmp_lt_u32 s32, s33
        s_cbranch_scc0 .Lempty
        s_mul_i32 s16, s15, 128
        v_add_u32 v1, s16, v0
        v_cmp_lt_u32 vcc_lo, v1, s10
        s_and_saveexec_b32 s17, vcc_lo
        s_cbranch_execz .Ldone
        v_lshlrev_b32 v2, 2, v1
        s_lshl_b32 s18, s10, 2
        v_mov_b32 v20, v2
        v_add_u32 v21, s18, v20
        v_add_u32 v22, s18, v21
        v_lshlrev_b32 v7, 4, v1
        global_load_dwordx4 v[8:11], v7, s[12:13]
        // the first slice continues the window; a later one reads its three inputs before it
        s_cmp_eq_u32 s32, 0
        s_cbranch_scc0 .Lfromrows
        global_load_dword v4, v20, s[8:9]
        global_load_dword v5, v21, s[8:9]
        global_load_dword v6, v22, s[8:9]
        s_cmp_eq_u32 s28, 0
        s_cbranch_scc1 .Lwindowed
        // Cut into slices, the first one writes the window the next chunk continues from:
        // the chunk's last three inputs, once it has read the window this one continues.
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_sub_u32 s34, s14, 3
        s_mul_i32 s34, s34, s18
        v_add_u32 v23, s34, v2
        global_load_dword v24, v23, s[6:7]
        v_add_u32 v23, s18, v23
        global_load_dword v25, v23, s[6:7]
        v_add_u32 v23, s18, v23
        global_load_dword v26, v23, s[6:7]
        s_wait_loadcnt 0x0
        global_store_dword v20, v24, s[8:9]
        global_store_dword v21, v25, s[8:9]
        global_store_dword v22, v26, s[8:9]
        s_branch .Lwindowed
.Lfromrows:
        s_sub_u32 s34, s32, 3
        s_mul_i32 s34, s34, s18
        v_add_u32 v23, s34, v2
        global_load_dword v4, v23, s[6:7]
        v_add_u32 v23, s18, v23
        global_load_dword v5, v23, s[6:7]
        v_add_u32 v23, s18, v23
        global_load_dword v6, v23, s[6:7]
.Lwindowed:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_mul_i32 s34, s32, s18
        s_wait_alu 0xfffe
        v_add_u32 v13, s34, v2
        s_mov_b32 s19, s32
.Ltoken:
        global_load_dword v3, v13, s[6:7]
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
        s_cmp_ge_u32 s15, s27
        s_cbranch_scc1 .Lplain
        v_mul_f32 v15, v12, v12
        v_add_f32 v15, v15, v15 row_shr:1 bound_ctrl:0
        v_add_f32 v15, v15, v15 row_shr:2 bound_ctrl:0
        v_add_f32 v15, v15, v15 row_shr:4 bound_ctrl:0
        v_add_f32 v15, v15, v15 row_shr:8 bound_ctrl:0
        v_readlane_b32 s20, v15, 15
        s_wait_alu 0xf1ff
        v_mov_b32 v16, s20
        v_add_f32 v15, v15, v16
        v_readlane_b32 s20, v15, 31
        v_lshrrev_b32 v17, 5, v0
        v_and_b32 v18, 31, v0
        v_lshlrev_b32 v19, 2, v17
        s_wait_alu 0xf1ff
        v_mov_b32 v23, s20
        v_cmp_eq_u32 vcc_lo, 0, v18
        s_and_saveexec_b32 s21, vcc_lo
        ds_store_b32 v19, v23
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s21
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
        v_max_f32 v25, s24, v25
        v_rcp_f32 v25, v25
        s_nop 1
        // the query half carries the recurrence's own scale, the key half carries one
        v_mov_b32 v26, 1.0
        v_mov_b32 v27, s25
        s_cmp_lt_u32 s15, s26
        s_cselect_b32 s23, 1, 0
        s_cmp_eq_u32 s23, 0
        s_cbranch_scc1 .Lkeyhalf
        v_mov_b32 v26, v27
.Lkeyhalf:
        v_mul_f32 v25, v26, v25
        v_mul_f32 v12, v25, v12
        s_barrier_signal -1
        s_barrier_wait -1
.Lplain:
        global_store_dword v13, v12, s[4:5]
        v_mov_b32 v4, v5
        v_mov_b32 v5, v6
        v_mov_b32 v6, v3
        v_add_u32 v13, s18, v13
        s_wait_alu 0xfffe
        s_add_u32 s19, s19, 1
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s19, s33
        s_cbranch_scc1 .Ltoken
        // the window the next chunk continues from, when the head is one slice
        s_cmp_eq_u32 s28, 0
        s_cbranch_scc0 .Lsliced
        global_store_dword v20, v4, s[8:9]
        global_store_dword v21, v5, s[8:9]
        global_store_dword v22, v6, s[8:9]
.Lsliced:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Ldone:
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s17
.Lempty:
        s_endpgm
