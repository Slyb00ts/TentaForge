// =============================================================================
// File: phase_elementwise_gfx1201_v1.s
// Description: Project-owned gfx1201 body of `elementwise_gfx1201_v1.s` called by the persistent program (`phases_gfx1201_v1.s`): its workgroup id read from s92, its end a return through s[102:103], its denormal mode its launched form's.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj phase_elementwise_gfx1201_v1.s
// =============================================================================

        .text
        // 256 threads: the whole workgroup calls it, the waves past them with no lane on, so every wave meets its barriers
        // the launched form's denormal mode (its compute_pgm_rsrc1)
        s_denorm_mode 0xc
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx2 s[76:77], s[0:1], 0x20
        s_load_dwordx4 s[12:15], s[0:1], 0x28
        s_load_dword s84, s[0:1], 0x38
        // the half-precision form the next product reads, when the caller wants this pass to
        // write it: a conversion is a pass over the row this one already holds, and a dispatch
        // of its own for it costs an ordered packet
        s_load_dwordx2 s[80:81], s[0:1], 0x48
        // s[82:83]: the other card's buffer of the half form (zero none), which the half is stored into too
        s_load_dwordx2 s[82:83], s[0:1], 0x50
        // s16: the byte offset of a compressed exchange's scales (operation 8, S19)
        s_load_dword s16, s[0:1], 0x40
        s_wait_kmcnt 0x0
        s_mov_b32 s74, s92
        v_cmp_lt_u32 vcc_lo, v0, s12
        s_and_saveexec_b32 s79, vcc_lo
        s_mul_i32 s2, s74, s12
        s_wait_alu 0xfffe
        v_add_u32 v1, s2, v0
        v_cmp_lt_u32 vcc_lo, v1, s10
        s_and_b32 exec_lo, exec_lo, vcc_lo
        s_mul_i32 s3, s74, s13
        s_wait_alu 0xfffe
        v_add_u32 v2, s3, v0
        v_lshlrev_b32 v2, 2, v2
        s_mul_i32 s3, s74, s14
        s_wait_alu 0xfffe
        v_add_u32 v3, s3, v0
        v_lshlrev_b32 v3, 2, v3
        s_mul_i32 s3, s74, s15
        s_wait_alu 0xfffe
        v_add_u32 v4, s3, v0
        v_lshlrev_b32 v4, 2, v4
        s_mul_i32 s3, s74, s84
        s_wait_alu 0xfffe
        v_add_u32 v5, s3, v0
        v_lshlrev_b32 v5, 2, v5
        // operation 10 packs a BF16 exchange's partial (TF-P02-104), and an addition whose
        // operands name their forms (s16, OPERAND_*) reads them in those forms: own loads
        s_cmp_eq_u32 s11, 10
        s_cbranch_scc1 .Lpackbf16
        s_cmp_eq_u32 s16, 0
        s_cbranch_scc1 .Lloads
        s_cmp_eq_u32 s11, 4
        s_cbranch_scc1 .Loperands
        s_cmp_eq_u32 s11, 7
        s_cbranch_scc1 .Loperands
.Lloads:
        global_load_dword v6, v3, s[6:7]
        global_load_dword v7, v4, s[8:9]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_cmp_eq_u32 s11, 5
        s_cbranch_scc1 .Lscale
        s_cmp_eq_u32 s11, 6
        s_cbranch_scc1 .Laddscale
        s_cmp_eq_u32 s11, 4
        s_cbranch_scc1 .Ladd
        s_cmp_eq_u32 s11, 7
        s_cbranch_scc1 .Ladd3
        s_cmp_eq_u32 s11, 8
        s_cbranch_scc1 .Ladd3compressed
        s_cmp_eq_u32 s11, 9
        s_cbranch_scc1 .Ldecode
        s_cmp_eq_u32 s11, 2
        s_cbranch_scc1 .Ldecay
        // sigmoid of the second source, then a product
        v_mul_f32 v8, 0x3fb8aa3b, v7
        v_xor_b32 v8, 0x80000000, v8
        v_exp_f32 v8, v8
        s_nop 1
        v_add_f32 v8, 1.0, v8
        v_rcp_f32 v8, v8
        s_nop 1
        s_cmp_eq_u32 s11, 1
        s_cbranch_scc0 .Lstore_gate
        v_mul_f32 v8, v7, v8
.Lstore_gate:
        v_mul_f32 v6, v6, v8
        s_branch .Lstore
        // the recurrence decay: a softplus of a sum, scaled
.Ldecay:
        v_add_f32 v9, v6, v7
        v_mul_f32 v8, 0x3fb8aa3b, v9
        v_exp_f32 v8, v8
        s_nop 1
        v_add_f32 v8, 1.0, v8
        v_log_f32 v8, v8
        s_nop 1
        v_mul_f32 v8, 0x3f317218, v8
        // past twenty the exponent overflows and the function is its own argument
        v_cmp_gt_f32 vcc_lo, v9, 0x41a00000
        s_wait_alu 0xfffd
        v_cndmask_b32 v8, v8, v9, vcc_lo
        global_load_dword v10, v5, s[76:77]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_mul_f32 v6, v8, v10
        s_branch .Lstore
.Ladd:
        v_add_f32 v6, v6, v7
        s_branch .Lstore
        // the third source added to the sum of the first two, in that order: the two cards of a
        // tensor-parallel pass sum their partials the same way round and then add the residual
.Ladd3:
        v_add_f32 v6, v6, v7
        global_load_dword v10, v5, s[76:77]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_add_f32 v6, v10, v6
        s_branch .Lstore
        // the same over a compressed exchange (S19): the two partials are E4M3 codes at the
        // element's index under one scale a sixteen at s16 + index / 16 * 4
.Ladd3compressed:
        v_lshrrev_b32 v8, 2, v3
        global_load_ubyte v9, v8, s[6:7]
        v_lshrrev_b32 v12, 6, v3
        v_lshlrev_b32 v12, 2, v12
        v_add_u32 v12, s16, v12
        global_load_dword v13, v12, s[6:7]
        v_lshrrev_b32 v8, 2, v4
        global_load_ubyte v11, v8, s[8:9]
        v_lshrrev_b32 v12, 6, v4
        v_lshlrev_b32 v12, 2, v12
        v_add_u32 v12, s16, v12
        global_load_dword v14, v12, s[8:9]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_cvt_pk_f32_fp8_e64 v[7:8], v9
        v_mul_f32 v6, v13, v7
        v_cvt_pk_f32_fp8_e64 v[7:8], v11
        v_mul_f32 v7, v14, v7
        s_branch .Ladd3
        // operation 9 decodes the first source's compressed exchange alone (ADR-0049 S24-9): its
        // E4M3 code at the element's index times its sixteen's scale at s16 + index / 16 * 4, the
        // value operation 8 adds, so a group past a pair sums the rank tree over it
.Ldecode:
        v_lshrrev_b32 v8, 2, v3
        global_load_ubyte v9, v8, s[6:7]
        v_lshrrev_b32 v12, 6, v3
        v_lshlrev_b32 v12, 2, v12
        v_add_u32 v12, s16, v12
        global_load_dword v13, v12, s[6:7]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_cvt_pk_f32_fp8_e64 v[7:8], v9
        v_mul_f32 v6, v13, v7
        s_branch .Lstore
        // the BF16 exchange (TF-P02-104): each operand of an addition in its own form,
        // an f32 value, a card's own f32 partial rounded to BF16, or a stored BF16 value
.Loperands:
        // both loads in flight before one wait: s75 is a's form, s78 b's
        s_bfe_u32 s75, s16, 0x20000
        s_cmp_eq_u32 s75, 2
        s_cbranch_scc1 .Lstored_a
        global_load_dword v6, v3, s[6:7]
        s_branch .Lissued_a
.Lstored_a:
        v_lshrrev_b32 v8, 1, v3
        global_load_u16 v6, v8, s[6:7]
.Lissued_a:
        s_bfe_u32 s78, s16, 0x20002
        s_cmp_eq_u32 s78, 2
        s_cbranch_scc1 .Lstored_b
        global_load_dword v7, v4, s[8:9]
        s_branch .Lissued_b
.Lstored_b:
        v_lshrrev_b32 v10, 1, v4
        global_load_u16 v7, v10, s[8:9]
.Lissued_b:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_cmp_eq_u32 s75, 2
        s_cbranch_scc1 .Lwiden_a
        s_cmp_eq_u32 s75, 1
        s_cbranch_scc0 .Lread_a
        v_bfe_u32 v9, v6, 16, 1
        v_add3_u32 v9, v6, v9, 0x7fff
        v_cmp_u_f32 vcc_lo, v6, v6
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v9, v9, 0x7fc00000, vcc_lo
        v_and_b32 v6, 0xffff0000, v9
        s_branch .Lread_a
.Lwiden_a:
        v_lshlrev_b32 v6, 16, v6
.Lread_a:
        s_cmp_eq_u32 s78, 2
        s_cbranch_scc1 .Lwiden_b
        s_cmp_eq_u32 s78, 1
        s_cbranch_scc0 .Lread_b
        v_bfe_u32 v9, v7, 16, 1
        v_add3_u32 v9, v7, v9, 0x7fff
        v_cmp_u_f32 vcc_lo, v7, v7
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v9, v9, 0x7fc00000, vcc_lo
        v_and_b32 v7, 0xffff0000, v9
        s_branch .Lread_b
.Lwiden_b:
        v_lshlrev_b32 v7, 16, v7
.Lread_b:
        s_cmp_eq_u32 s11, 4
        s_cbranch_scc1 .Ladd
        s_branch .Ladd3
        // operation 10: bf16(a) packed into the output, two bytes a value, for a partial no
        // product mirrors (the copy road, and every leaf of a group past a pair)
.Lpackbf16:
        global_load_dword v6, v3, s[6:7]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_bfe_u32 v9, v6, 16, 1
        v_add3_u32 v9, v6, v9, 0x7fff
        v_cmp_u_f32 vcc_lo, v6, v6
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v9, v9, 0x7fc00000, vcc_lo
        v_lshrrev_b32 v9, 16, v9
        v_lshrrev_b32 v8, 1, v2
        global_store_short v8, v9, s[4:5]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_branch .Ldone
.Laddscale:
        v_add_f32 v6, v6, v7
.Lscale:
        v_mov_b32 v9, 0
        global_load_dword v10, v9, s[76:77]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_mul_f32 v6, v6, v10
.Lstore:
        global_store_dword v2, v6, s[4:5]
        // The flat half-precision form holds each group of eight in the order a single mask
        // over a packed word produces, which is an involution on the group, so a thread
        // finds its own slot with three bit operations.
        s_cmp_eq_u64 s[80:81], 0
        s_cbranch_scc1 .Lnohalf
        v_cvt_f16_f32 v11, v6
        v_and_b32 v12, 7, v1
        v_and_b32 v13, 1, v12
        v_lshlrev_b32 v13, 1, v13
        v_bfe_u32 v14, v12, 1, 1
        v_and_b32 v15, -4, v1
        v_or3_b32 v15, v15, v13, v14
        v_lshlrev_b32 v15, 1, v15
        global_store_short v15, v11, s[80:81]
        s_cmp_eq_u64 s[82:83], 0
        s_cbranch_scc1 .Lnohalf
        global_store_short v15, v11, s[82:83]
.Lnohalf:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Ldone:
        s_mov_b32 exec_lo, s79
        s_wait_alu 0xfffd
        s_setpc_b64 s[102:103]
