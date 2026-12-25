// =============================================================================
// File: chain_ids_gfx1201_v1.s
// Description: Project-owned gfx1201 chained greedy step prologue: each row's token id from the previous pass's pick word of its seat (a pick outside the vocabulary feeds token zero), padding rows from the last real row, and this pass's selection page armed on the card (ABI 44 group 41).
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj chain_ids_gfx1201_v1.s
// =============================================================================

        .text
        // s[4:5] ids, s[6:7] sources, s[8:9] the previous page, s[10:11] this pass's page
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        // s12 rows, s13 width, s14 streams, s15 the vocabulary
        s_load_dwordx4 s[12:15], s[0:1], 0x20
        s_wait_kmcnt 0x0
        // this thread's row, as a word offset; a padding row reads the last real row's source
        v_lshlrev_b32 v1, 2, v0
        s_sub_u32 s16, s12, 1
        v_min_u32 v2, s16, v0
        v_lshlrev_b32 v2, 2, v2
        v_cmp_gt_u32_e32 vcc_lo, s13, v0
        s_and_saveexec_b32 s17, vcc_lo
        global_load_dword v3, v2, s[6:7]
        s_wait_loadcnt 0x0
        // a GIVEN row keeps the host's id
        v_cmp_ne_u32_e32 vcc_lo, 0xffffffff, v3
        s_and_b32 exec_lo, exec_lo, vcc_lo
        v_lshlrev_b32 v4, 2, v3
        global_load_dword v5, v4, s[8:9]
        s_wait_loadcnt 0x0
        // a word outside the vocabulary (the no-token pick) feeds token zero
        v_cmp_gt_u32_e32 vcc_lo, s15, v5
        v_cndmask_b32_e64 v5, 0, v5, vcc_lo
        global_store_dword v1, v5, s[4:5]
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s17
        // arm this pass's page: a stream's word, and its record's reserved word
        v_cmp_gt_u32_e32 vcc_lo, s14, v0
        s_and_saveexec_b32 s17, vcc_lo
        v_mov_b32 v6, -1
        global_store_dword v1, v6, s[10:11]
        v_lshlrev_b32 v7, 4, v0
        v_add_u32 v7, 0x80c, v7
        global_store_dword v7, v6, s[10:11]
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s17
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_endpgm
