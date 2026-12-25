// =============================================================================
// File: rotary_imrope_gfx1201_v1.s
// Description: Project-owned gfx1201 interleaved multi-section rotary (IMROPE) over the leading dimensions of a head in the neox pairing: the rotary_partial program with each pair's position read from a per-row table of three position ids (t, row, column) by its section, so a row of three equal ids is turned as rotary_partial turns it.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj rotary_imrope_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx4 s[12:15], s[0:1], 0x20
        s_load_dwordx4 s[60:63], s[0:1], 0x30
        s_load_dwordx4 s[20:23], s[0:1], 0x40
        s_load_dword s24, s[0:1], 0x50
        s_wait_kmcnt 0x0
        // the row this workgroup serves and the identifier it serves it under
        s_mov_b32 s16, ttmp9
        s_cmp_eq_u32 s63, 0
        s_cbranch_scc1 .Lunfolded
        s_lshl_b32 s96, 1, s62
        s_sub_u32 s96, s96, 1
        s_and_b32 s97, ttmp9, s96
        s_lshr_b32 s16, ttmp9, s62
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
        s_add_u32 s9, s9, s66
.Lunfolded:
        s_lshr_b32 s17, s7, 1
        v_cmp_lt_u32 vcc_lo, v0, s17
        s_and_saveexec_b32 s18, vcc_lo
        s_cbranch_execz .Ldone
        // the row's own position, which is the token this head belongs to
        v_mov_b32 v20, s16
        v_cvt_f32_u32 v3, s8
        v_rcp_iflag_f32 v3, v3
        s_nop 1
        v_mul_f32 v3, 0x3f7ffffc, v3
        v_cvt_f32_u32 v21, v20
        v_mul_f32 v3, v21, v3
        v_trunc_f32 v3, v3
        v_cvt_u32_f32 v3, v3
        v_mul_lo_u32 v21, s8, v3
        v_sub_u32 v21, v20, v21
        v_cmp_ge_u32 vcc_lo, v21, s8
        v_mov_b32 v20, s8
        v_cndmask_b32 v20, 0, v20, vcc_lo
        v_sub_u32 v21, v21, v20
        v_mov_b32 v20, 1
        v_cndmask_b32 v20, 0, v20, vcc_lo
        v_add_u32 v3, v3, v20
        // the pair's section: j % 3 names the stream, three times its length bounds it
        v_mul_lo_u32 v12, 0xaaab, v0
        v_lshrrev_b32 v12, 17, v12
        v_mul_lo_u32 v13, 3, v12
        v_sub_u32 v13, v0, v13
        s_mul_i32 s25, s22, 3
        s_mul_i32 s26, s23, 3
        s_mul_i32 s27, s24, 3
        v_mov_b32 v14, s25
        v_cmp_eq_u32 vcc_lo, 1, v13
        v_mov_b32 v15, s26
        s_wait_alu 0xfffd
        v_cndmask_b32 v14, v14, v15, vcc_lo
        v_cmp_eq_u32 vcc_lo, 2, v13
        v_mov_b32 v15, s27
        s_wait_alu 0xfffd
        v_cndmask_b32 v14, v14, v15, vcc_lo
        v_lshlrev_b32 v15, 2, v13
        // a pair past its section's pairs reads the t stream
        v_cmp_lt_u32 vcc_lo, v0, v14
        s_wait_alu 0xfffd
        v_cndmask_b32 v15, 0, v15, vcc_lo
        // the row's ids, then the one of this pair's stream
        v_lshlrev_b32 v14, 4, v3
        v_add_u32 v14, v14, v15
        global_load_dword v3, v14, s[20:21]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_cvt_f32_u32 v4, v3
        s_cmp_eq_u64 s[14:15], 0
        s_cbranch_scc0 .Ltableangle
        // the angle of this pair: position times the base raised to a negative fraction
        v_cvt_f32_u32 v5, v0
        v_add_f32 v5, v5, v5
        v_mul_f32 v5, s13, v5
        v_mov_b32 v6, s12
        v_log_f32 v6, v6
        s_nop 1
        v_mul_f32 v6, v5, v6
        v_xor_b32 v6, 0x80000000, v6
        v_exp_f32 v6, v6
        s_nop 1
        v_mul_f32 v7, v4, v6
        // the hardware's sine and cosine take turns, not radians
        v_mul_f32 v8, 0x3e22f983, v7
        s_branch .Langleready
.Ltableangle:
        v_lshlrev_b32 v5, 3, v0
        global_load_dwordx2 v[6:7], v5, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_mul_f32 v8, v4, v6
        v_xor_b32 v9, 0x80000000, v8
        v_fma_f32 v9, v4, v6, v9
        v_fma_f32 v9, v4, v7, v9
        v_fract_f32 v8, v8
        v_add_f32 v8, v8, v9
.Langleready:
        v_fract_f32 v9, v8
        v_sin_f32 v10, v9
        v_cos_f32 v11, v9
        s_nop 1
        s_mul_i32 s19, s16, s6
        v_add_u32 v12, s19, v0
        v_lshlrev_b32 v12, 2, v12
        v_add_u32 v13, s17, v0
        v_add_u32 v13, s19, v13
        v_lshlrev_b32 v13, 2, v13
        global_load_dword v14, v12, s[4:5]
        global_load_dword v15, v13, s[4:5]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_mul_f32 v16, v14, v11
        v_mul_f32 v17, v15, v10
        v_sub_f32 v16, v16, v17
        v_mul_f32 v18, v14, v10
        v_mul_f32 v19, v15, v11
        v_add_f32 v18, v18, v19
        global_store_dword v12, v16, s[4:5]
        global_store_dword v13, v18, s[4:5]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Ldone:
        s_mov_b32 exec_lo, s18
        s_endpgm
