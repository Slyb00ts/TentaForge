// =============================================================================
// File: nano_head_kept_gfx1201_v1.s
// Description: The last row of a check that the target keeps, as the first one of a draft behind it, for the Nano head.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj nano_head_kept_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx4 s[12:15], s[0:1], 0x20
        s_load_dwordx2 s[16:17], s[0:1], 0x30
        s_lshl_b32 s18, ttmp9, 6
        s_mov_b32 s44, 1
        s_mov_b32 s45, 1
        s_wait_kmcnt 0x0
        s_load_dwordx16 s[20:35], s[4:5], s18
        s_wait_kmcnt 0x0
        s_lshl_b32 s19, s20, 2
        s_load_dwordx8 s[36:43], s[6:7], s19
        s_wait_kmcnt 0x0
        s_cmp_lt_u32 1, s21
        s_cselect_b32 s46, 1, 0
        s_cmp_eq_u32 s36, s24
        s_cselect_b32 s47, 1, 0
        s_and_b32 s44, s44, s46
        s_and_b32 s44, s44, s47
        s_add_u32 s45, s45, s44
        s_cmp_lt_u32 2, s21
        s_cselect_b32 s46, 1, 0
        s_cmp_eq_u32 s37, s25
        s_cselect_b32 s47, 1, 0
        s_and_b32 s44, s44, s46
        s_and_b32 s44, s44, s47
        s_add_u32 s45, s45, s44
        s_cmp_lt_u32 3, s21
        s_cselect_b32 s46, 1, 0
        s_cmp_eq_u32 s38, s26
        s_cselect_b32 s47, 1, 0
        s_and_b32 s44, s44, s46
        s_and_b32 s44, s44, s47
        s_add_u32 s45, s45, s44
        s_cmp_lt_u32 4, s21
        s_cselect_b32 s46, 1, 0
        s_cmp_eq_u32 s39, s27
        s_cselect_b32 s47, 1, 0
        s_and_b32 s44, s44, s46
        s_and_b32 s44, s44, s47
        s_add_u32 s45, s45, s44
        s_cmp_lt_u32 5, s21
        s_cselect_b32 s46, 1, 0
        s_cmp_eq_u32 s40, s28
        s_cselect_b32 s47, 1, 0
        s_and_b32 s44, s44, s46
        s_and_b32 s44, s44, s47
        s_add_u32 s45, s45, s44
        s_cmp_lt_u32 6, s21
        s_cselect_b32 s46, 1, 0
        s_cmp_eq_u32 s41, s29
        s_cselect_b32 s47, 1, 0
        s_and_b32 s44, s44, s46
        s_and_b32 s44, s44, s47
        s_add_u32 s45, s45, s44
        s_cmp_lt_u32 7, s21
        s_cselect_b32 s46, 1, 0
        s_cmp_eq_u32 s42, s30
        s_cselect_b32 s47, 1, 0
        s_and_b32 s44, s44, s46
        s_and_b32 s44, s44, s47
        s_add_u32 s45, s45, s44
        s_add_u32 s46, s20, s45
        s_sub_u32 s46, s46, 1
        s_add_u32 s47, s23, s45
        s_sub_u32 s47, s47, 1
        s_lshl_b32 s47, s47, 5
        s_load_dwordx8 s[52:59], s[8:9], s47
        s_add_u32 s48, s22, s45
        s_add_u32 s48, s48, 1
        s_lshr_b32 s49, s48, 5
        s_lshl_b32 s49, s49, 4
        s_and_b32 s50, s48, 31
        s_min_u32 s50, s50, 16
        s_add_u32 s49, s49, s50
        s_sub_u32 s50, s48, s49
        s_lshl_b32 s51, ttmp9, 2
        s_lshl_b32 s18, ttmp9, 5
        s_mov_b32 exec_lo, 1
        s_wait_kmcnt 0x0
        v_mov_b32 v0, s51
        v_mov_b32 v1, s18
        v_mov_b32 v2, s48
        v_mov_b32 v3, s49
        v_mov_b32 v4, s50
        v_mov_b32 v5, s46
        v_mov_b32 v8, s52
        v_mov_b32 v9, s53
        v_mov_b32 v10, s54
        v_mov_b32 v11, s55
        v_mov_b32 v12, s56
        v_mov_b32 v13, s57
        v_mov_b32 v14, s58
        v_mov_b32 v15, s59
        global_store_dword v0, v2, s[10:11]
        global_store_dword v0, v3, s[12:13]
        global_store_dword v0, v4, s[14:15]
        global_store_dword v0, v5, s[16:17]
        global_store_dwordx4 v1, v[8:11], s[8:9]
        global_store_dwordx4 v1, v[12:15], s[8:9] offset:16
        s_endpgm
