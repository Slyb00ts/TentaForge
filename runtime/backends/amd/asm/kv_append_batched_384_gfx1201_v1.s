// =============================================================================
// File: kv_append_batched_384_gfx1201_v1.s
// Description: Project-owned gfx1201 batched key and value cache append over a cache row of three hundred and eighty-four elements (three key heads of a dense tensor-parallel group's card). The thousand-and-twenty-four-element program's walk with a workgroup of a hundred and twenty-eight threads a key head of a position, the position a scalar division by three, so the block it lives in is still a scalar.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj kv_append_batched_384_gfx1201_v1.s
// =============================================================================

        .text
        // **A workgroup writes one key head of one position, so the block it lives in is a scalar.**
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dword s12, s[0:1], 0x20
        s_load_dword s13, s[0:1], 0x24
        s_load_dwordx2 s[16:17], s[0:1], 0x28
        s_load_dwordx4 s[60:63], s[0:1], 0x30
        s_wait_kmcnt 0x0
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
        s_add_u32 s8, s8, s64
        s_addc_u32 s9, s9, s65
        s_add_u32 s10, s10, s66
        s_addc_u32 s11, s11, s67
        s_add_u32 s16, s16, s68
        s_addc_u32 s17, s17, s69
        s_add_u32 s12, s12, s70
.Lunfolded:
        v_lshl_add_u32 v1, s20, 7, v0
        v_lshlrev_b32 v2, 2, v1
        global_load_dword v3, v2, s[8:9]
        global_load_dword v4, v2, s[10:11]
        // which position of the chunk this workgroup writes, and where its row starts in it
        // a division by three, exact for every identifier below two to the thirty-one
        s_mul_hi_u32 s14, s20, 0xaaaaaaab
        s_lshr_b32 s14, s14, 1
        s_mul_i32 s21, s14, 384
        // where this workgroup's position stands, and where the block table says it lives
        s_add_u32 s14, s12, s14
        s_lshr_b32 s15, s14, 4
        s_lshl_b32 s15, s15, 2
        s_load_dword s18, s[16:17], s15
        s_and_b32 s19, s14, 15
        s_mul_i32 s19, s19, 384
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        s_mul_i32 s18, s18, 6144
        s_add_u32 s18, s18, s19
        s_add_u32 s18, s13, s18
        // the element inside the position's row
        s_wait_alu 0xfffe
        v_subrev_u32 v5, s21, v1
        v_add_u32 v5, s18, v5
        v_lshlrev_b32 v5, 1, v5
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_cvt_f16_f32 v3, v3
        v_cvt_f16_f32 v4, v4
        global_store_short v5, v3, s[4:5]
        global_store_short v5, v4, s[6:7]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_endpgm
