// =============================================================================
// File: nano_sparse_turn_gfx1201_v1.s
// Description: Nano queries with the heads of a column together.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj nano_sparse_turn_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx4 s[4:7], s[0:1], 0x0
        s_load_dwordx2 s[8:9], s[0:1], 0x10
        v_and_b32 v0, 31, v0
        s_lshl_b32 s10, ttmp9, 8
        v_lshlrev_b32 v0, 3, v0
        v_or_b32 v0, s10, v0
        s_wait_kmcnt 0x0
        s_add_u32 s11, s8, s9
        s_lshl_b32 s12, 1, s8
        s_sub_u32 s12, s12, 1
        s_lshl_b32 s13, 1, s9
        s_sub_u32 s13, s13, 1
        s_lshl_b32 s14, 4, s9
        v_add_nc_u32 v1, 0, v0
        v_lshlrev_b32 v1, 2, v1
        s_wait_alu 0xfffe
        v_lshrrev_b32 v2, s11, v1
        v_lshlrev_b32 v2, s11, v2
        v_lshrrev_b32 v3, s8, v1
        v_and_b32 v3, s13, v3
        v_and_b32 v4, s12, v1
        v_lshlrev_b32 v4, s9, v4
        v_add3_u32 v2, v2, v3, v4
        v_lshlrev_b32 v2, 2, v2
        global_load_dword v16, v2, s[4:5]
        v_add_nc_u32 v2, s14, v2
        global_load_dword v17, v2, s[4:5]
        v_add_nc_u32 v2, s14, v2
        global_load_dword v18, v2, s[4:5]
        v_add_nc_u32 v2, s14, v2
        global_load_dword v19, v2, s[4:5]
        v_add_nc_u32 v1, 1, v0
        v_lshlrev_b32 v1, 2, v1
        v_lshrrev_b32 v2, s11, v1
        v_lshlrev_b32 v2, s11, v2
        v_lshrrev_b32 v3, s8, v1
        v_and_b32 v3, s13, v3
        v_and_b32 v4, s12, v1
        v_lshlrev_b32 v4, s9, v4
        v_add3_u32 v2, v2, v3, v4
        v_lshlrev_b32 v2, 2, v2
        global_load_dword v20, v2, s[4:5]
        v_add_nc_u32 v2, s14, v2
        global_load_dword v21, v2, s[4:5]
        v_add_nc_u32 v2, s14, v2
        global_load_dword v22, v2, s[4:5]
        v_add_nc_u32 v2, s14, v2
        global_load_dword v23, v2, s[4:5]
        v_add_nc_u32 v1, 2, v0
        v_lshlrev_b32 v1, 2, v1
        v_lshrrev_b32 v2, s11, v1
        v_lshlrev_b32 v2, s11, v2
        v_lshrrev_b32 v3, s8, v1
        v_and_b32 v3, s13, v3
        v_and_b32 v4, s12, v1
        v_lshlrev_b32 v4, s9, v4
        v_add3_u32 v2, v2, v3, v4
        v_lshlrev_b32 v2, 2, v2
        global_load_dword v24, v2, s[4:5]
        v_add_nc_u32 v2, s14, v2
        global_load_dword v25, v2, s[4:5]
        v_add_nc_u32 v2, s14, v2
        global_load_dword v26, v2, s[4:5]
        v_add_nc_u32 v2, s14, v2
        global_load_dword v27, v2, s[4:5]
        v_add_nc_u32 v1, 3, v0
        v_lshlrev_b32 v1, 2, v1
        v_lshrrev_b32 v2, s11, v1
        v_lshlrev_b32 v2, s11, v2
        v_lshrrev_b32 v3, s8, v1
        v_and_b32 v3, s13, v3
        v_and_b32 v4, s12, v1
        v_lshlrev_b32 v4, s9, v4
        v_add3_u32 v2, v2, v3, v4
        v_lshlrev_b32 v2, 2, v2
        global_load_dword v28, v2, s[4:5]
        v_add_nc_u32 v2, s14, v2
        global_load_dword v29, v2, s[4:5]
        v_add_nc_u32 v2, s14, v2
        global_load_dword v30, v2, s[4:5]
        v_add_nc_u32 v2, s14, v2
        global_load_dword v31, v2, s[4:5]
        v_add_nc_u32 v1, 4, v0
        v_lshlrev_b32 v1, 2, v1
        v_lshrrev_b32 v2, s11, v1
        v_lshlrev_b32 v2, s11, v2
        v_lshrrev_b32 v3, s8, v1
        v_and_b32 v3, s13, v3
        v_and_b32 v4, s12, v1
        v_lshlrev_b32 v4, s9, v4
        v_add3_u32 v2, v2, v3, v4
        v_lshlrev_b32 v2, 2, v2
        global_load_dword v32, v2, s[4:5]
        v_add_nc_u32 v2, s14, v2
        global_load_dword v33, v2, s[4:5]
        v_add_nc_u32 v2, s14, v2
        global_load_dword v34, v2, s[4:5]
        v_add_nc_u32 v2, s14, v2
        global_load_dword v35, v2, s[4:5]
        v_add_nc_u32 v1, 5, v0
        v_lshlrev_b32 v1, 2, v1
        v_lshrrev_b32 v2, s11, v1
        v_lshlrev_b32 v2, s11, v2
        v_lshrrev_b32 v3, s8, v1
        v_and_b32 v3, s13, v3
        v_and_b32 v4, s12, v1
        v_lshlrev_b32 v4, s9, v4
        v_add3_u32 v2, v2, v3, v4
        v_lshlrev_b32 v2, 2, v2
        global_load_dword v36, v2, s[4:5]
        v_add_nc_u32 v2, s14, v2
        global_load_dword v37, v2, s[4:5]
        v_add_nc_u32 v2, s14, v2
        global_load_dword v38, v2, s[4:5]
        v_add_nc_u32 v2, s14, v2
        global_load_dword v39, v2, s[4:5]
        v_add_nc_u32 v1, 6, v0
        v_lshlrev_b32 v1, 2, v1
        v_lshrrev_b32 v2, s11, v1
        v_lshlrev_b32 v2, s11, v2
        v_lshrrev_b32 v3, s8, v1
        v_and_b32 v3, s13, v3
        v_and_b32 v4, s12, v1
        v_lshlrev_b32 v4, s9, v4
        v_add3_u32 v2, v2, v3, v4
        v_lshlrev_b32 v2, 2, v2
        global_load_dword v40, v2, s[4:5]
        v_add_nc_u32 v2, s14, v2
        global_load_dword v41, v2, s[4:5]
        v_add_nc_u32 v2, s14, v2
        global_load_dword v42, v2, s[4:5]
        v_add_nc_u32 v2, s14, v2
        global_load_dword v43, v2, s[4:5]
        v_add_nc_u32 v1, 7, v0
        v_lshlrev_b32 v1, 2, v1
        v_lshrrev_b32 v2, s11, v1
        v_lshlrev_b32 v2, s11, v2
        v_lshrrev_b32 v3, s8, v1
        v_and_b32 v3, s13, v3
        v_and_b32 v4, s12, v1
        v_lshlrev_b32 v4, s9, v4
        v_add3_u32 v2, v2, v3, v4
        v_lshlrev_b32 v2, 2, v2
        global_load_dword v44, v2, s[4:5]
        v_add_nc_u32 v2, s14, v2
        global_load_dword v45, v2, s[4:5]
        v_add_nc_u32 v2, s14, v2
        global_load_dword v46, v2, s[4:5]
        v_add_nc_u32 v2, s14, v2
        global_load_dword v47, v2, s[4:5]
        v_lshlrev_b32 v0, 4, v0
        s_wait_loadcnt 0x0
        global_store_dwordx4 v0, v[16:19], s[6:7] offset:0
        global_store_dwordx4 v0, v[20:23], s[6:7] offset:16
        global_store_dwordx4 v0, v[24:27], s[6:7] offset:32
        global_store_dwordx4 v0, v[28:31], s[6:7] offset:48
        global_store_dwordx4 v0, v[32:35], s[6:7] offset:64
        global_store_dwordx4 v0, v[36:39], s[6:7] offset:80
        global_store_dwordx4 v0, v[40:43], s[6:7] offset:96
        global_store_dwordx4 v0, v[44:47], s[6:7] offset:112
        s_endpgm
