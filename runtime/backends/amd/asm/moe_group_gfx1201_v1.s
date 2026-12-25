// =============================================================================
// File: moe_group_gfx1201_v1.s
// Description: Project-owned gfx1201 counting sort of a pass's (row, slot) pairs by expert (ADR-0066): one workgroup, one lane an expert, each lane counting its pairs, the tiles of sixteen rows laid out by an ascending prefix over the experts, then each lane placing its pairs in ascending (row, slot) order, so the tile table, the sorted rows and every pair's place are a function of the routes alone; integers only, no atomics.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj moe_group_gfx1201_v1.s
// =============================================================================

        .text
        // s[4:5] routes, s[6:7] tiles, s[8:9] slots, s[10:11] places, s12 rows, s13 tiles,
        // s[14:15] counts
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx4 s[12:15], s[0:1], 0x20
        s_wait_kmcnt 0x0
        // every tile empty and every slot a padding row
        v_mov_b32 v1, -1
        v_mov_b32 v2, -1
        v_mov_b32 v3, -1
        v_mov_b32 v4, -1
        v_lshlrev_b32 v5, 2, v0
        s_mov_b32 s16, 0
.Lfill_tiles:
        global_store_dword v5, v1, s[6:7]
        v_add_nc_u32 v5, 0x100, v5
        s_add_u32 s16, s16, 64
        s_cmp_lt_u32 s16, s13
        s_cbranch_scc1 .Lfill_tiles
        v_lshlrev_b32 v5, 4, v0
        s_lshl_b32 s17, s13, 4
        s_mov_b32 s16, 0
.Lfill_slots:
        global_store_dwordx4 v5, v[1:4], s[8:9]
        v_add_nc_u32 v5, 0x400, v5
        s_add_u32 s16, s16, 256
        s_cmp_lt_u32 s16, s17
        s_cbranch_scc1 .Lfill_slots
        s_wait_storecnt 0x0
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait 0xffff
        // v5 = this expert's pairs
        v_mov_b32 v5, 0
        s_mov_b32 s16, 0
        s_mov_b64 s[18:19], s[4:5]
        s_lshr_b32 s23, s12, 3
        s_cmp_eq_u32 s23, 0
        s_cbranch_scc1 .Lcount_tail
.Lcount_block:
        s_load_dwordx8 s[40:47], s[18:19], 0x0
        s_load_dwordx8 s[48:55], s[18:19], 0x40
        s_load_dwordx8 s[56:63], s[18:19], 0x80
        s_load_dwordx8 s[64:71], s[18:19], 0xc0
        s_load_dwordx8 s[72:79], s[18:19], 0x100
        s_load_dwordx8 s[80:87], s[18:19], 0x140
        s_load_dwordx8 s[88:95], s[18:19], 0x180
        s_load_dwordx8 s[96:103], s[18:19], 0x1c0
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        v_cmp_eq_u32 vcc_lo, s40, v0
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v6, 0, 1, vcc_lo
        v_add_nc_u32 v5, v5, v6
        v_cmp_eq_u32 vcc_lo, s41, v0
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v6, 0, 1, vcc_lo
        v_add_nc_u32 v5, v5, v6
        v_cmp_eq_u32 vcc_lo, s42, v0
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v6, 0, 1, vcc_lo
        v_add_nc_u32 v5, v5, v6
        v_cmp_eq_u32 vcc_lo, s43, v0
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v6, 0, 1, vcc_lo
        v_add_nc_u32 v5, v5, v6
        v_cmp_eq_u32 vcc_lo, s44, v0
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v6, 0, 1, vcc_lo
        v_add_nc_u32 v5, v5, v6
        v_cmp_eq_u32 vcc_lo, s45, v0
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v6, 0, 1, vcc_lo
        v_add_nc_u32 v5, v5, v6
        v_cmp_eq_u32 vcc_lo, s46, v0
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v6, 0, 1, vcc_lo
        v_add_nc_u32 v5, v5, v6
        v_cmp_eq_u32 vcc_lo, s47, v0
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v6, 0, 1, vcc_lo
        v_add_nc_u32 v5, v5, v6
        v_cmp_eq_u32 vcc_lo, s48, v0
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v6, 0, 1, vcc_lo
        v_add_nc_u32 v5, v5, v6
        v_cmp_eq_u32 vcc_lo, s49, v0
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v6, 0, 1, vcc_lo
        v_add_nc_u32 v5, v5, v6
        v_cmp_eq_u32 vcc_lo, s50, v0
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v6, 0, 1, vcc_lo
        v_add_nc_u32 v5, v5, v6
        v_cmp_eq_u32 vcc_lo, s51, v0
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v6, 0, 1, vcc_lo
        v_add_nc_u32 v5, v5, v6
        v_cmp_eq_u32 vcc_lo, s52, v0
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v6, 0, 1, vcc_lo
        v_add_nc_u32 v5, v5, v6
        v_cmp_eq_u32 vcc_lo, s53, v0
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v6, 0, 1, vcc_lo
        v_add_nc_u32 v5, v5, v6
        v_cmp_eq_u32 vcc_lo, s54, v0
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v6, 0, 1, vcc_lo
        v_add_nc_u32 v5, v5, v6
        v_cmp_eq_u32 vcc_lo, s55, v0
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v6, 0, 1, vcc_lo
        v_add_nc_u32 v5, v5, v6
        v_cmp_eq_u32 vcc_lo, s56, v0
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v6, 0, 1, vcc_lo
        v_add_nc_u32 v5, v5, v6
        v_cmp_eq_u32 vcc_lo, s57, v0
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v6, 0, 1, vcc_lo
        v_add_nc_u32 v5, v5, v6
        v_cmp_eq_u32 vcc_lo, s58, v0
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v6, 0, 1, vcc_lo
        v_add_nc_u32 v5, v5, v6
        v_cmp_eq_u32 vcc_lo, s59, v0
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v6, 0, 1, vcc_lo
        v_add_nc_u32 v5, v5, v6
        v_cmp_eq_u32 vcc_lo, s60, v0
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v6, 0, 1, vcc_lo
        v_add_nc_u32 v5, v5, v6
        v_cmp_eq_u32 vcc_lo, s61, v0
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v6, 0, 1, vcc_lo
        v_add_nc_u32 v5, v5, v6
        v_cmp_eq_u32 vcc_lo, s62, v0
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v6, 0, 1, vcc_lo
        v_add_nc_u32 v5, v5, v6
        v_cmp_eq_u32 vcc_lo, s63, v0
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v6, 0, 1, vcc_lo
        v_add_nc_u32 v5, v5, v6
        v_cmp_eq_u32 vcc_lo, s64, v0
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v6, 0, 1, vcc_lo
        v_add_nc_u32 v5, v5, v6
        v_cmp_eq_u32 vcc_lo, s65, v0
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v6, 0, 1, vcc_lo
        v_add_nc_u32 v5, v5, v6
        v_cmp_eq_u32 vcc_lo, s66, v0
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v6, 0, 1, vcc_lo
        v_add_nc_u32 v5, v5, v6
        v_cmp_eq_u32 vcc_lo, s67, v0
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v6, 0, 1, vcc_lo
        v_add_nc_u32 v5, v5, v6
        v_cmp_eq_u32 vcc_lo, s68, v0
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v6, 0, 1, vcc_lo
        v_add_nc_u32 v5, v5, v6
        v_cmp_eq_u32 vcc_lo, s69, v0
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v6, 0, 1, vcc_lo
        v_add_nc_u32 v5, v5, v6
        v_cmp_eq_u32 vcc_lo, s70, v0
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v6, 0, 1, vcc_lo
        v_add_nc_u32 v5, v5, v6
        v_cmp_eq_u32 vcc_lo, s71, v0
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v6, 0, 1, vcc_lo
        v_add_nc_u32 v5, v5, v6
        v_cmp_eq_u32 vcc_lo, s72, v0
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v6, 0, 1, vcc_lo
        v_add_nc_u32 v5, v5, v6
        v_cmp_eq_u32 vcc_lo, s73, v0
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v6, 0, 1, vcc_lo
        v_add_nc_u32 v5, v5, v6
        v_cmp_eq_u32 vcc_lo, s74, v0
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v6, 0, 1, vcc_lo
        v_add_nc_u32 v5, v5, v6
        v_cmp_eq_u32 vcc_lo, s75, v0
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v6, 0, 1, vcc_lo
        v_add_nc_u32 v5, v5, v6
        v_cmp_eq_u32 vcc_lo, s76, v0
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v6, 0, 1, vcc_lo
        v_add_nc_u32 v5, v5, v6
        v_cmp_eq_u32 vcc_lo, s77, v0
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v6, 0, 1, vcc_lo
        v_add_nc_u32 v5, v5, v6
        v_cmp_eq_u32 vcc_lo, s78, v0
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v6, 0, 1, vcc_lo
        v_add_nc_u32 v5, v5, v6
        v_cmp_eq_u32 vcc_lo, s79, v0
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v6, 0, 1, vcc_lo
        v_add_nc_u32 v5, v5, v6
        v_cmp_eq_u32 vcc_lo, s80, v0
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v6, 0, 1, vcc_lo
        v_add_nc_u32 v5, v5, v6
        v_cmp_eq_u32 vcc_lo, s81, v0
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v6, 0, 1, vcc_lo
        v_add_nc_u32 v5, v5, v6
        v_cmp_eq_u32 vcc_lo, s82, v0
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v6, 0, 1, vcc_lo
        v_add_nc_u32 v5, v5, v6
        v_cmp_eq_u32 vcc_lo, s83, v0
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v6, 0, 1, vcc_lo
        v_add_nc_u32 v5, v5, v6
        v_cmp_eq_u32 vcc_lo, s84, v0
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v6, 0, 1, vcc_lo
        v_add_nc_u32 v5, v5, v6
        v_cmp_eq_u32 vcc_lo, s85, v0
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v6, 0, 1, vcc_lo
        v_add_nc_u32 v5, v5, v6
        v_cmp_eq_u32 vcc_lo, s86, v0
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v6, 0, 1, vcc_lo
        v_add_nc_u32 v5, v5, v6
        v_cmp_eq_u32 vcc_lo, s87, v0
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v6, 0, 1, vcc_lo
        v_add_nc_u32 v5, v5, v6
        v_cmp_eq_u32 vcc_lo, s88, v0
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v6, 0, 1, vcc_lo
        v_add_nc_u32 v5, v5, v6
        v_cmp_eq_u32 vcc_lo, s89, v0
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v6, 0, 1, vcc_lo
        v_add_nc_u32 v5, v5, v6
        v_cmp_eq_u32 vcc_lo, s90, v0
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v6, 0, 1, vcc_lo
        v_add_nc_u32 v5, v5, v6
        v_cmp_eq_u32 vcc_lo, s91, v0
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v6, 0, 1, vcc_lo
        v_add_nc_u32 v5, v5, v6
        v_cmp_eq_u32 vcc_lo, s92, v0
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v6, 0, 1, vcc_lo
        v_add_nc_u32 v5, v5, v6
        v_cmp_eq_u32 vcc_lo, s93, v0
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v6, 0, 1, vcc_lo
        v_add_nc_u32 v5, v5, v6
        v_cmp_eq_u32 vcc_lo, s94, v0
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v6, 0, 1, vcc_lo
        v_add_nc_u32 v5, v5, v6
        v_cmp_eq_u32 vcc_lo, s95, v0
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v6, 0, 1, vcc_lo
        v_add_nc_u32 v5, v5, v6
        v_cmp_eq_u32 vcc_lo, s96, v0
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v6, 0, 1, vcc_lo
        v_add_nc_u32 v5, v5, v6
        v_cmp_eq_u32 vcc_lo, s97, v0
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v6, 0, 1, vcc_lo
        v_add_nc_u32 v5, v5, v6
        v_cmp_eq_u32 vcc_lo, s98, v0
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v6, 0, 1, vcc_lo
        v_add_nc_u32 v5, v5, v6
        v_cmp_eq_u32 vcc_lo, s99, v0
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v6, 0, 1, vcc_lo
        v_add_nc_u32 v5, v5, v6
        v_cmp_eq_u32 vcc_lo, s100, v0
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v6, 0, 1, vcc_lo
        v_add_nc_u32 v5, v5, v6
        v_cmp_eq_u32 vcc_lo, s101, v0
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v6, 0, 1, vcc_lo
        v_add_nc_u32 v5, v5, v6
        v_cmp_eq_u32 vcc_lo, s102, v0
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v6, 0, 1, vcc_lo
        v_add_nc_u32 v5, v5, v6
        v_cmp_eq_u32 vcc_lo, s103, v0
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v6, 0, 1, vcc_lo
        v_add_nc_u32 v5, v5, v6
        s_add_u32 s18, s18, 512
        s_addc_u32 s19, s19, 0
        s_add_u32 s16, s16, 8
        s_sub_u32 s23, s23, 1
        s_cmp_lg_u32 s23, 0
        s_cbranch_scc1 .Lcount_block
.Lcount_tail:
        s_cmp_lt_u32 s16, s12
        s_cbranch_scc0 .Lcount_done
.Lcount:
        s_load_dwordx8 s[40:47], s[18:19], 0x0
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        v_cmp_eq_u32 vcc_lo, s40, v0
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v6, 0, 1, vcc_lo
        v_add_nc_u32 v5, v5, v6
        v_cmp_eq_u32 vcc_lo, s41, v0
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v6, 0, 1, vcc_lo
        v_add_nc_u32 v5, v5, v6
        v_cmp_eq_u32 vcc_lo, s42, v0
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v6, 0, 1, vcc_lo
        v_add_nc_u32 v5, v5, v6
        v_cmp_eq_u32 vcc_lo, s43, v0
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v6, 0, 1, vcc_lo
        v_add_nc_u32 v5, v5, v6
        v_cmp_eq_u32 vcc_lo, s44, v0
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v6, 0, 1, vcc_lo
        v_add_nc_u32 v5, v5, v6
        v_cmp_eq_u32 vcc_lo, s45, v0
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v6, 0, 1, vcc_lo
        v_add_nc_u32 v5, v5, v6
        v_cmp_eq_u32 vcc_lo, s46, v0
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v6, 0, 1, vcc_lo
        v_add_nc_u32 v5, v5, v6
        v_cmp_eq_u32 vcc_lo, s47, v0
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v6, 0, 1, vcc_lo
        v_add_nc_u32 v5, v5, v6
        s_add_u32 s18, s18, 64
        s_addc_u32 s19, s19, 0
        s_add_u32 s16, s16, 1
        s_cmp_lt_u32 s16, s12
        s_cbranch_scc1 .Lcount
.Lcount_done:
        // v6 = its tiles, kept in local memory and its count written out
        v_add_nc_u32 v6, 15, v5
        v_lshrrev_b32 v6, 4, v6
        v_lshlrev_b32 v7, 2, v0
        ds_store_b32 v7, v6
        global_store_dword v7, v5, s[14:15]
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait 0xffff
        // v8 = its first tile: the tiles of every expert below it, in ascending order
        v_mov_b32 v8, 0
        v_mov_b32 v12, 0
        ds_load_b128 v[24:27], v12 offset:0
        ds_load_b128 v[28:31], v12 offset:16
        ds_load_b128 v[32:35], v12 offset:32
        ds_load_b128 v[36:39], v12 offset:48
        s_wait_dscnt 0x0
        v_cmp_lt_u32_e64 s20, 0, v0
        v_cndmask_b32_e64 v9, 0, v24, s20
        v_add_nc_u32 v8, v8, v9
        v_cmp_lt_u32_e64 s20, 1, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v25, s20
        v_add_nc_u32 v8, v8, v9
        v_cmp_lt_u32_e64 s20, 2, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v26, s20
        v_add_nc_u32 v8, v8, v9
        v_cmp_lt_u32_e64 s20, 3, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v27, s20
        v_add_nc_u32 v8, v8, v9
        v_cmp_lt_u32_e64 s20, 4, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v28, s20
        v_add_nc_u32 v8, v8, v9
        v_cmp_lt_u32_e64 s20, 5, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v29, s20
        v_add_nc_u32 v8, v8, v9
        v_cmp_lt_u32_e64 s20, 6, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v30, s20
        v_add_nc_u32 v8, v8, v9
        v_cmp_lt_u32_e64 s20, 7, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v31, s20
        v_add_nc_u32 v8, v8, v9
        v_cmp_lt_u32_e64 s20, 8, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v32, s20
        v_add_nc_u32 v8, v8, v9
        v_cmp_lt_u32_e64 s20, 9, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v33, s20
        v_add_nc_u32 v8, v8, v9
        v_cmp_lt_u32_e64 s20, 10, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v34, s20
        v_add_nc_u32 v8, v8, v9
        v_cmp_lt_u32_e64 s20, 11, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v35, s20
        v_add_nc_u32 v8, v8, v9
        v_cmp_lt_u32_e64 s20, 12, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v36, s20
        v_add_nc_u32 v8, v8, v9
        v_cmp_lt_u32_e64 s20, 13, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v37, s20
        v_add_nc_u32 v8, v8, v9
        v_cmp_lt_u32_e64 s20, 14, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v38, s20
        v_add_nc_u32 v8, v8, v9
        v_cmp_lt_u32_e64 s20, 15, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v39, s20
        v_add_nc_u32 v8, v8, v9
        ds_load_b128 v[24:27], v12 offset:64
        ds_load_b128 v[28:31], v12 offset:80
        ds_load_b128 v[32:35], v12 offset:96
        ds_load_b128 v[36:39], v12 offset:112
        s_wait_dscnt 0x0
        v_cmp_lt_u32_e64 s20, 16, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v24, s20
        v_add_nc_u32 v8, v8, v9
        v_cmp_lt_u32_e64 s20, 17, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v25, s20
        v_add_nc_u32 v8, v8, v9
        v_cmp_lt_u32_e64 s20, 18, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v26, s20
        v_add_nc_u32 v8, v8, v9
        v_cmp_lt_u32_e64 s20, 19, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v27, s20
        v_add_nc_u32 v8, v8, v9
        v_cmp_lt_u32_e64 s20, 20, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v28, s20
        v_add_nc_u32 v8, v8, v9
        v_cmp_lt_u32_e64 s20, 21, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v29, s20
        v_add_nc_u32 v8, v8, v9
        v_cmp_lt_u32_e64 s20, 22, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v30, s20
        v_add_nc_u32 v8, v8, v9
        v_cmp_lt_u32_e64 s20, 23, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v31, s20
        v_add_nc_u32 v8, v8, v9
        v_cmp_lt_u32_e64 s20, 24, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v32, s20
        v_add_nc_u32 v8, v8, v9
        v_cmp_lt_u32_e64 s20, 25, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v33, s20
        v_add_nc_u32 v8, v8, v9
        v_cmp_lt_u32_e64 s20, 26, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v34, s20
        v_add_nc_u32 v8, v8, v9
        v_cmp_lt_u32_e64 s20, 27, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v35, s20
        v_add_nc_u32 v8, v8, v9
        v_cmp_lt_u32_e64 s20, 28, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v36, s20
        v_add_nc_u32 v8, v8, v9
        v_cmp_lt_u32_e64 s20, 29, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v37, s20
        v_add_nc_u32 v8, v8, v9
        v_cmp_lt_u32_e64 s20, 30, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v38, s20
        v_add_nc_u32 v8, v8, v9
        v_cmp_lt_u32_e64 s20, 31, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v39, s20
        v_add_nc_u32 v8, v8, v9
        ds_load_b128 v[24:27], v12 offset:128
        ds_load_b128 v[28:31], v12 offset:144
        ds_load_b128 v[32:35], v12 offset:160
        ds_load_b128 v[36:39], v12 offset:176
        s_wait_dscnt 0x0
        v_cmp_lt_u32_e64 s20, 32, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v24, s20
        v_add_nc_u32 v8, v8, v9
        v_cmp_lt_u32_e64 s20, 33, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v25, s20
        v_add_nc_u32 v8, v8, v9
        v_cmp_lt_u32_e64 s20, 34, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v26, s20
        v_add_nc_u32 v8, v8, v9
        v_cmp_lt_u32_e64 s20, 35, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v27, s20
        v_add_nc_u32 v8, v8, v9
        v_cmp_lt_u32_e64 s20, 36, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v28, s20
        v_add_nc_u32 v8, v8, v9
        v_cmp_lt_u32_e64 s20, 37, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v29, s20
        v_add_nc_u32 v8, v8, v9
        v_cmp_lt_u32_e64 s20, 38, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v30, s20
        v_add_nc_u32 v8, v8, v9
        v_cmp_lt_u32_e64 s20, 39, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v31, s20
        v_add_nc_u32 v8, v8, v9
        v_cmp_lt_u32_e64 s20, 40, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v32, s20
        v_add_nc_u32 v8, v8, v9
        v_cmp_lt_u32_e64 s20, 41, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v33, s20
        v_add_nc_u32 v8, v8, v9
        v_cmp_lt_u32_e64 s20, 42, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v34, s20
        v_add_nc_u32 v8, v8, v9
        v_cmp_lt_u32_e64 s20, 43, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v35, s20
        v_add_nc_u32 v8, v8, v9
        v_cmp_lt_u32_e64 s20, 44, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v36, s20
        v_add_nc_u32 v8, v8, v9
        v_cmp_lt_u32_e64 s20, 45, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v37, s20
        v_add_nc_u32 v8, v8, v9
        v_cmp_lt_u32_e64 s20, 46, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v38, s20
        v_add_nc_u32 v8, v8, v9
        v_cmp_lt_u32_e64 s20, 47, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v39, s20
        v_add_nc_u32 v8, v8, v9
        ds_load_b128 v[24:27], v12 offset:192
        ds_load_b128 v[28:31], v12 offset:208
        ds_load_b128 v[32:35], v12 offset:224
        ds_load_b128 v[36:39], v12 offset:240
        s_wait_dscnt 0x0
        v_cmp_lt_u32_e64 s20, 48, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v24, s20
        v_add_nc_u32 v8, v8, v9
        v_cmp_lt_u32_e64 s20, 49, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v25, s20
        v_add_nc_u32 v8, v8, v9
        v_cmp_lt_u32_e64 s20, 50, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v26, s20
        v_add_nc_u32 v8, v8, v9
        v_cmp_lt_u32_e64 s20, 51, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v27, s20
        v_add_nc_u32 v8, v8, v9
        v_cmp_lt_u32_e64 s20, 52, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v28, s20
        v_add_nc_u32 v8, v8, v9
        v_cmp_lt_u32_e64 s20, 53, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v29, s20
        v_add_nc_u32 v8, v8, v9
        v_cmp_lt_u32_e64 s20, 54, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v30, s20
        v_add_nc_u32 v8, v8, v9
        v_cmp_lt_u32_e64 s20, 55, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v31, s20
        v_add_nc_u32 v8, v8, v9
        v_cmp_lt_u32_e64 s20, 56, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v32, s20
        v_add_nc_u32 v8, v8, v9
        v_cmp_lt_u32_e64 s20, 57, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v33, s20
        v_add_nc_u32 v8, v8, v9
        v_cmp_lt_u32_e64 s20, 58, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v34, s20
        v_add_nc_u32 v8, v8, v9
        v_cmp_lt_u32_e64 s20, 59, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v35, s20
        v_add_nc_u32 v8, v8, v9
        v_cmp_lt_u32_e64 s20, 60, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v36, s20
        v_add_nc_u32 v8, v8, v9
        v_cmp_lt_u32_e64 s20, 61, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v37, s20
        v_add_nc_u32 v8, v8, v9
        v_cmp_lt_u32_e64 s20, 62, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v38, s20
        v_add_nc_u32 v8, v8, v9
        v_cmp_lt_u32_e64 s20, 63, v0
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v9, 0, v39, s20
        v_add_nc_u32 v8, v8, v9
        // its tiles named in the table
        v_mov_b32 v10, 0
        s_mov_b32 s21, exec_lo
.Ltiles:
        v_cmp_lt_u32 vcc_lo, v10, v6
        s_and_b32 exec_lo, exec_lo, vcc_lo
        s_cbranch_execz .Ltiles_done
        v_add_nc_u32 v11, v8, v10
        v_lshlrev_b32 v11, 2, v11
        global_store_dword v11, v0, s[6:7]
        v_add_nc_u32 v10, 1, v10
        s_branch .Ltiles
.Ltiles_done:
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s21
        // v10 = its first sorted row, v11 = the pairs placed so far
        v_lshlrev_b32 v10, 4, v8
        v_mov_b32 v11, 0
        s_mov_b32 s16, 0
        s_mov_b64 s[18:19], s[4:5]
        s_lshr_b32 s23, s12, 3
        s_cmp_eq_u32 s23, 0
        s_cbranch_scc1 .Lplace_tail
.Lplace_block:
        s_load_dwordx8 s[40:47], s[18:19], 0x0
        s_load_dwordx8 s[48:55], s[18:19], 0x40
        s_load_dwordx8 s[56:63], s[18:19], 0x80
        s_load_dwordx8 s[64:71], s[18:19], 0xc0
        s_load_dwordx8 s[72:79], s[18:19], 0x100
        s_load_dwordx8 s[80:87], s[18:19], 0x140
        s_load_dwordx8 s[88:95], s[18:19], 0x180
        s_load_dwordx8 s[96:103], s[18:19], 0x1c0
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        // at most one of a row's slots names this expert: v12 = which
        s_mov_b32 s20, 0
        v_mov_b32 v12, 0
        v_cmp_eq_u32 vcc_lo, s40, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 0, vcc_lo
        v_cmp_eq_u32 vcc_lo, s41, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 1, vcc_lo
        v_cmp_eq_u32 vcc_lo, s42, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 2, vcc_lo
        v_cmp_eq_u32 vcc_lo, s43, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 3, vcc_lo
        v_cmp_eq_u32 vcc_lo, s44, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 4, vcc_lo
        v_cmp_eq_u32 vcc_lo, s45, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 5, vcc_lo
        v_cmp_eq_u32 vcc_lo, s46, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 6, vcc_lo
        v_cmp_eq_u32 vcc_lo, s47, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 7, vcc_lo
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s21, s20
        s_cbranch_execz .Lplace_b0_next
        // the pair: the row (the walk's first row and this one's place) times eight, plus the slot
        s_add_u32 s22, s16, 0
        s_wait_alu 0xfffe
        s_lshl_b32 s22, s22, 3
        s_wait_alu 0xfffe
        v_add_nc_u32 v13, s22, v12
        v_add_nc_u32 v14, v10, v11
        v_lshlrev_b32 v15, 2, v14
        global_store_dword v15, v13, s[8:9]
        v_lshlrev_b32 v15, 2, v13
        global_store_dword v15, v14, s[10:11]
        v_add_nc_u32 v11, 1, v11
.Lplace_b0_next:
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s21
        // at most one of a row's slots names this expert: v12 = which
        s_mov_b32 s20, 0
        v_mov_b32 v12, 0
        v_cmp_eq_u32 vcc_lo, s48, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 0, vcc_lo
        v_cmp_eq_u32 vcc_lo, s49, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 1, vcc_lo
        v_cmp_eq_u32 vcc_lo, s50, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 2, vcc_lo
        v_cmp_eq_u32 vcc_lo, s51, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 3, vcc_lo
        v_cmp_eq_u32 vcc_lo, s52, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 4, vcc_lo
        v_cmp_eq_u32 vcc_lo, s53, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 5, vcc_lo
        v_cmp_eq_u32 vcc_lo, s54, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 6, vcc_lo
        v_cmp_eq_u32 vcc_lo, s55, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 7, vcc_lo
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s21, s20
        s_cbranch_execz .Lplace_b1_next
        // the pair: the row (the walk's first row and this one's place) times eight, plus the slot
        s_add_u32 s22, s16, 1
        s_wait_alu 0xfffe
        s_lshl_b32 s22, s22, 3
        s_wait_alu 0xfffe
        v_add_nc_u32 v13, s22, v12
        v_add_nc_u32 v14, v10, v11
        v_lshlrev_b32 v15, 2, v14
        global_store_dword v15, v13, s[8:9]
        v_lshlrev_b32 v15, 2, v13
        global_store_dword v15, v14, s[10:11]
        v_add_nc_u32 v11, 1, v11
.Lplace_b1_next:
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s21
        // at most one of a row's slots names this expert: v12 = which
        s_mov_b32 s20, 0
        v_mov_b32 v12, 0
        v_cmp_eq_u32 vcc_lo, s56, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 0, vcc_lo
        v_cmp_eq_u32 vcc_lo, s57, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 1, vcc_lo
        v_cmp_eq_u32 vcc_lo, s58, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 2, vcc_lo
        v_cmp_eq_u32 vcc_lo, s59, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 3, vcc_lo
        v_cmp_eq_u32 vcc_lo, s60, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 4, vcc_lo
        v_cmp_eq_u32 vcc_lo, s61, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 5, vcc_lo
        v_cmp_eq_u32 vcc_lo, s62, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 6, vcc_lo
        v_cmp_eq_u32 vcc_lo, s63, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 7, vcc_lo
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s21, s20
        s_cbranch_execz .Lplace_b2_next
        // the pair: the row (the walk's first row and this one's place) times eight, plus the slot
        s_add_u32 s22, s16, 2
        s_wait_alu 0xfffe
        s_lshl_b32 s22, s22, 3
        s_wait_alu 0xfffe
        v_add_nc_u32 v13, s22, v12
        v_add_nc_u32 v14, v10, v11
        v_lshlrev_b32 v15, 2, v14
        global_store_dword v15, v13, s[8:9]
        v_lshlrev_b32 v15, 2, v13
        global_store_dword v15, v14, s[10:11]
        v_add_nc_u32 v11, 1, v11
.Lplace_b2_next:
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s21
        // at most one of a row's slots names this expert: v12 = which
        s_mov_b32 s20, 0
        v_mov_b32 v12, 0
        v_cmp_eq_u32 vcc_lo, s64, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 0, vcc_lo
        v_cmp_eq_u32 vcc_lo, s65, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 1, vcc_lo
        v_cmp_eq_u32 vcc_lo, s66, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 2, vcc_lo
        v_cmp_eq_u32 vcc_lo, s67, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 3, vcc_lo
        v_cmp_eq_u32 vcc_lo, s68, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 4, vcc_lo
        v_cmp_eq_u32 vcc_lo, s69, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 5, vcc_lo
        v_cmp_eq_u32 vcc_lo, s70, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 6, vcc_lo
        v_cmp_eq_u32 vcc_lo, s71, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 7, vcc_lo
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s21, s20
        s_cbranch_execz .Lplace_b3_next
        // the pair: the row (the walk's first row and this one's place) times eight, plus the slot
        s_add_u32 s22, s16, 3
        s_wait_alu 0xfffe
        s_lshl_b32 s22, s22, 3
        s_wait_alu 0xfffe
        v_add_nc_u32 v13, s22, v12
        v_add_nc_u32 v14, v10, v11
        v_lshlrev_b32 v15, 2, v14
        global_store_dword v15, v13, s[8:9]
        v_lshlrev_b32 v15, 2, v13
        global_store_dword v15, v14, s[10:11]
        v_add_nc_u32 v11, 1, v11
.Lplace_b3_next:
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s21
        // at most one of a row's slots names this expert: v12 = which
        s_mov_b32 s20, 0
        v_mov_b32 v12, 0
        v_cmp_eq_u32 vcc_lo, s72, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 0, vcc_lo
        v_cmp_eq_u32 vcc_lo, s73, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 1, vcc_lo
        v_cmp_eq_u32 vcc_lo, s74, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 2, vcc_lo
        v_cmp_eq_u32 vcc_lo, s75, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 3, vcc_lo
        v_cmp_eq_u32 vcc_lo, s76, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 4, vcc_lo
        v_cmp_eq_u32 vcc_lo, s77, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 5, vcc_lo
        v_cmp_eq_u32 vcc_lo, s78, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 6, vcc_lo
        v_cmp_eq_u32 vcc_lo, s79, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 7, vcc_lo
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s21, s20
        s_cbranch_execz .Lplace_b4_next
        // the pair: the row (the walk's first row and this one's place) times eight, plus the slot
        s_add_u32 s22, s16, 4
        s_wait_alu 0xfffe
        s_lshl_b32 s22, s22, 3
        s_wait_alu 0xfffe
        v_add_nc_u32 v13, s22, v12
        v_add_nc_u32 v14, v10, v11
        v_lshlrev_b32 v15, 2, v14
        global_store_dword v15, v13, s[8:9]
        v_lshlrev_b32 v15, 2, v13
        global_store_dword v15, v14, s[10:11]
        v_add_nc_u32 v11, 1, v11
.Lplace_b4_next:
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s21
        // at most one of a row's slots names this expert: v12 = which
        s_mov_b32 s20, 0
        v_mov_b32 v12, 0
        v_cmp_eq_u32 vcc_lo, s80, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 0, vcc_lo
        v_cmp_eq_u32 vcc_lo, s81, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 1, vcc_lo
        v_cmp_eq_u32 vcc_lo, s82, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 2, vcc_lo
        v_cmp_eq_u32 vcc_lo, s83, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 3, vcc_lo
        v_cmp_eq_u32 vcc_lo, s84, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 4, vcc_lo
        v_cmp_eq_u32 vcc_lo, s85, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 5, vcc_lo
        v_cmp_eq_u32 vcc_lo, s86, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 6, vcc_lo
        v_cmp_eq_u32 vcc_lo, s87, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 7, vcc_lo
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s21, s20
        s_cbranch_execz .Lplace_b5_next
        // the pair: the row (the walk's first row and this one's place) times eight, plus the slot
        s_add_u32 s22, s16, 5
        s_wait_alu 0xfffe
        s_lshl_b32 s22, s22, 3
        s_wait_alu 0xfffe
        v_add_nc_u32 v13, s22, v12
        v_add_nc_u32 v14, v10, v11
        v_lshlrev_b32 v15, 2, v14
        global_store_dword v15, v13, s[8:9]
        v_lshlrev_b32 v15, 2, v13
        global_store_dword v15, v14, s[10:11]
        v_add_nc_u32 v11, 1, v11
.Lplace_b5_next:
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s21
        // at most one of a row's slots names this expert: v12 = which
        s_mov_b32 s20, 0
        v_mov_b32 v12, 0
        v_cmp_eq_u32 vcc_lo, s88, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 0, vcc_lo
        v_cmp_eq_u32 vcc_lo, s89, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 1, vcc_lo
        v_cmp_eq_u32 vcc_lo, s90, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 2, vcc_lo
        v_cmp_eq_u32 vcc_lo, s91, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 3, vcc_lo
        v_cmp_eq_u32 vcc_lo, s92, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 4, vcc_lo
        v_cmp_eq_u32 vcc_lo, s93, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 5, vcc_lo
        v_cmp_eq_u32 vcc_lo, s94, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 6, vcc_lo
        v_cmp_eq_u32 vcc_lo, s95, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 7, vcc_lo
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s21, s20
        s_cbranch_execz .Lplace_b6_next
        // the pair: the row (the walk's first row and this one's place) times eight, plus the slot
        s_add_u32 s22, s16, 6
        s_wait_alu 0xfffe
        s_lshl_b32 s22, s22, 3
        s_wait_alu 0xfffe
        v_add_nc_u32 v13, s22, v12
        v_add_nc_u32 v14, v10, v11
        v_lshlrev_b32 v15, 2, v14
        global_store_dword v15, v13, s[8:9]
        v_lshlrev_b32 v15, 2, v13
        global_store_dword v15, v14, s[10:11]
        v_add_nc_u32 v11, 1, v11
.Lplace_b6_next:
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s21
        // at most one of a row's slots names this expert: v12 = which
        s_mov_b32 s20, 0
        v_mov_b32 v12, 0
        v_cmp_eq_u32 vcc_lo, s96, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 0, vcc_lo
        v_cmp_eq_u32 vcc_lo, s97, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 1, vcc_lo
        v_cmp_eq_u32 vcc_lo, s98, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 2, vcc_lo
        v_cmp_eq_u32 vcc_lo, s99, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 3, vcc_lo
        v_cmp_eq_u32 vcc_lo, s100, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 4, vcc_lo
        v_cmp_eq_u32 vcc_lo, s101, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 5, vcc_lo
        v_cmp_eq_u32 vcc_lo, s102, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 6, vcc_lo
        v_cmp_eq_u32 vcc_lo, s103, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 7, vcc_lo
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s21, s20
        s_cbranch_execz .Lplace_b7_next
        // the pair: the row (the walk's first row and this one's place) times eight, plus the slot
        s_add_u32 s22, s16, 7
        s_wait_alu 0xfffe
        s_lshl_b32 s22, s22, 3
        s_wait_alu 0xfffe
        v_add_nc_u32 v13, s22, v12
        v_add_nc_u32 v14, v10, v11
        v_lshlrev_b32 v15, 2, v14
        global_store_dword v15, v13, s[8:9]
        v_lshlrev_b32 v15, 2, v13
        global_store_dword v15, v14, s[10:11]
        v_add_nc_u32 v11, 1, v11
.Lplace_b7_next:
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s21
        s_add_u32 s18, s18, 512
        s_addc_u32 s19, s19, 0
        s_add_u32 s16, s16, 8
        s_sub_u32 s23, s23, 1
        s_wait_alu 0xfffe
        s_cmp_lg_u32 s23, 0
        s_cbranch_scc1 .Lplace_block
.Lplace_tail:
        s_cmp_lt_u32 s16, s12
        s_cbranch_scc0 .Lplace_done
.Lplace:
        s_load_dwordx8 s[40:47], s[18:19], 0x0
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        // at most one of a row's slots names this expert: v12 = which
        s_mov_b32 s20, 0
        v_mov_b32 v12, 0
        v_cmp_eq_u32 vcc_lo, s40, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 0, vcc_lo
        v_cmp_eq_u32 vcc_lo, s41, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 1, vcc_lo
        v_cmp_eq_u32 vcc_lo, s42, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 2, vcc_lo
        v_cmp_eq_u32 vcc_lo, s43, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 3, vcc_lo
        v_cmp_eq_u32 vcc_lo, s44, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 4, vcc_lo
        v_cmp_eq_u32 vcc_lo, s45, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 5, vcc_lo
        v_cmp_eq_u32 vcc_lo, s46, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 6, vcc_lo
        v_cmp_eq_u32 vcc_lo, s47, v0
        s_wait_alu 0xfffe
        s_or_b32 s20, s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v12, v12, 7, vcc_lo
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s21, s20
        s_cbranch_execz .Lplace_t_next
        // the pair: the row (the walk's first row and this one's place) times eight, plus the slot
        s_add_u32 s22, s16, 0
        s_wait_alu 0xfffe
        s_lshl_b32 s22, s22, 3
        s_wait_alu 0xfffe
        v_add_nc_u32 v13, s22, v12
        v_add_nc_u32 v14, v10, v11
        v_lshlrev_b32 v15, 2, v14
        global_store_dword v15, v13, s[8:9]
        v_lshlrev_b32 v15, 2, v13
        global_store_dword v15, v14, s[10:11]
        v_add_nc_u32 v11, 1, v11
.Lplace_t_next:
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s21
        s_add_u32 s18, s18, 64
        s_addc_u32 s19, s19, 0
        s_add_u32 s16, s16, 1
        s_cmp_lt_u32 s16, s12
        s_cbranch_scc1 .Lplace
.Lplace_done:
        s_endpgm
