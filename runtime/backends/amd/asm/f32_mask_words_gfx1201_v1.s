// =============================================================================
// File: f32_mask_words_gfx1201_v1.s
// Description: Project-owned gfx1201 drafter head mask: one wave a row of f32 logits, each word of a list inside the row's vocabulary set to negative infinity unless it holds a NaN, so the row's greedy pick never takes a word a draft never proposes.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj f32_mask_words_gfx1201_v1.s
// =============================================================================

        .text
        // s[4:5] the logits, s[6:7] the words, s8 count, s9 the vocabulary
        s_load_dwordx4 s[4:7], s[0:1], 0x0
        s_load_dwordx2 s[8:9], s[0:1], 0x10
        s_wait_kmcnt 0x0
        // this workgroup's row starts at row times the vocabulary's elements
        s_mul_i32 s10, ttmp9, s9
        v_mov_b32 v1, v0
        v_mov_b32 v5, 0xff800000
.Lword:
        // a lane past the list leaves the walk for good
        v_cmp_gt_u32_e32 vcc_lo, s8, v1
        s_and_b32 exec_lo, exec_lo, vcc_lo
        s_cbranch_execz .Ldone
        v_lshlrev_b32 v2, 2, v1
        global_load_dword v3, v2, s[6:7]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        // a word past the vocabulary is no element of the row
        v_cmp_gt_u32_e32 vcc_lo, s9, v3
        s_and_saveexec_b32 s13, vcc_lo
        v_add_u32 v4, s10, v3
        v_lshlrev_b32 v4, 2, v4
        // a NaN stays a NaN: the row's pick then names no token, as on every road
        global_load_dword v6, v4, s[4:5]
        s_wait_loadcnt 0x0
        v_cmp_o_f32_e32 vcc_lo, v6, v6
        s_and_b32 exec_lo, exec_lo, vcc_lo
        global_store_dword v4, v5, s[4:5]
        s_mov_b32 exec_lo, s13
        v_add_u32 v1, 32, v1
        s_branch .Lword
.Ldone:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_endpgm
