// =============================================================================
// File: dspine_rank_sum_gfx1201_v1.s
// Description: Project-owned gfx1201 DSpine split drafter's exchange sum: four elements a thread of 256, the partials of every rank of the group summed by the rank tree in f32, each BF16 partial widened exactly or each f32 partial read as it is.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj dspine_rank_sum_gfx1201_v1.s
// =============================================================================

        .text
        // s[4:5] out, s[6:7] slots, s8 count, s9 stride, s10 ranks, s11 bf16
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_wait_kmcnt 0x0
        // v1 this thread's group of four; v2 its f32 bytes, v3 its BF16 bytes
        s_lshl_b32 s12, ttmp9, 8
        v_add_u32 v1, s12, v0
        v_lshlrev_b32 v2, 4, v1
        v_lshlrev_b32 v3, 3, v1
        s_cmp_eq_u32 s10, 1
        s_cbranch_scc1 .Lranks1
        s_cmp_eq_u32 s10, 2
        s_cbranch_scc1 .Lranks2
        s_cmp_eq_u32 s10, 3
        s_cbranch_scc1 .Lranks3
        s_cmp_eq_u32 s10, 4
        s_cbranch_scc1 .Lranks4
        s_cmp_eq_u32 s10, 5
        s_cbranch_scc1 .Lranks5
        s_cmp_eq_u32 s10, 6
        s_cbranch_scc1 .Lranks6
        s_cmp_eq_u32 s10, 7
        s_cbranch_scc1 .Lranks7
        s_cmp_eq_u32 s10, 8
        s_cbranch_scc1 .Lranks8
        s_cmp_eq_u32 s10, 9
        s_cbranch_scc1 .Lranks9
        s_cmp_eq_u32 s10, 10
        s_cbranch_scc1 .Lranks10
        s_cmp_eq_u32 s10, 11
        s_cbranch_scc1 .Lranks11
        s_cmp_eq_u32 s10, 12
        s_cbranch_scc1 .Lranks12
        s_cmp_eq_u32 s10, 13
        s_cbranch_scc1 .Lranks13
        s_cmp_eq_u32 s10, 14
        s_cbranch_scc1 .Lranks14
        s_cmp_eq_u32 s10, 15
        s_cbranch_scc1 .Lranks15
        s_cmp_eq_u32 s10, 16
        s_cbranch_scc1 .Lranks16
        s_branch .Ldone
.Lranks1:
        // rank 0 of 1: its slot at slots + 0 stride
        s_mul_i32 s14, s9, 0
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact1_0
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v10, 16, v8
        v_and_b32 v11, 0xffff0000, v8
        v_lshlrev_b32 v12, 16, v9
        v_and_b32 v13, 0xffff0000, v9
        s_branch .Lread1_0
.Lexact1_0:
        global_load_dwordx4 v[10:13], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread1_0:
        global_store_dwordx4 v2, v[10:13], s[4:5]
        s_branch .Ldone
.Lranks2:
        // rank 0 of 2: its slot at slots + 0 stride
        s_mul_i32 s14, s9, 0
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact2_0
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v10, 16, v8
        v_and_b32 v11, 0xffff0000, v8
        v_lshlrev_b32 v12, 16, v9
        v_and_b32 v13, 0xffff0000, v9
        s_branch .Lread2_0
.Lexact2_0:
        global_load_dwordx4 v[10:13], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread2_0:
        // rank 1 of 2: its slot at slots + 1 stride
        s_mul_i32 s14, s9, 1
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact2_1
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v14, 16, v8
        v_and_b32 v15, 0xffff0000, v8
        v_lshlrev_b32 v16, 16, v9
        v_and_b32 v17, 0xffff0000, v9
        s_branch .Lread2_1
.Lexact2_1:
        global_load_dwordx4 v[14:17], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread2_1:
        v_add_f32 v10, v10, v14
        v_add_f32 v11, v11, v15
        v_add_f32 v12, v12, v16
        v_add_f32 v13, v13, v17
        global_store_dwordx4 v2, v[10:13], s[4:5]
        s_branch .Ldone
.Lranks3:
        // rank 0 of 3: its slot at slots + 0 stride
        s_mul_i32 s14, s9, 0
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact3_0
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v10, 16, v8
        v_and_b32 v11, 0xffff0000, v8
        v_lshlrev_b32 v12, 16, v9
        v_and_b32 v13, 0xffff0000, v9
        s_branch .Lread3_0
.Lexact3_0:
        global_load_dwordx4 v[10:13], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread3_0:
        // rank 1 of 3: its slot at slots + 1 stride
        s_mul_i32 s14, s9, 1
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact3_1
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v14, 16, v8
        v_and_b32 v15, 0xffff0000, v8
        v_lshlrev_b32 v16, 16, v9
        v_and_b32 v17, 0xffff0000, v9
        s_branch .Lread3_1
.Lexact3_1:
        global_load_dwordx4 v[14:17], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread3_1:
        v_add_f32 v10, v10, v14
        v_add_f32 v11, v11, v15
        v_add_f32 v12, v12, v16
        v_add_f32 v13, v13, v17
        // rank 2 of 3: its slot at slots + 2 stride
        s_mul_i32 s14, s9, 2
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact3_2
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v14, 16, v8
        v_and_b32 v15, 0xffff0000, v8
        v_lshlrev_b32 v16, 16, v9
        v_and_b32 v17, 0xffff0000, v9
        s_branch .Lread3_2
.Lexact3_2:
        global_load_dwordx4 v[14:17], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread3_2:
        v_add_f32 v10, v10, v14
        v_add_f32 v11, v11, v15
        v_add_f32 v12, v12, v16
        v_add_f32 v13, v13, v17
        global_store_dwordx4 v2, v[10:13], s[4:5]
        s_branch .Ldone
.Lranks4:
        // rank 0 of 4: its slot at slots + 0 stride
        s_mul_i32 s14, s9, 0
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact4_0
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v10, 16, v8
        v_and_b32 v11, 0xffff0000, v8
        v_lshlrev_b32 v12, 16, v9
        v_and_b32 v13, 0xffff0000, v9
        s_branch .Lread4_0
.Lexact4_0:
        global_load_dwordx4 v[10:13], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread4_0:
        // rank 1 of 4: its slot at slots + 1 stride
        s_mul_i32 s14, s9, 1
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact4_1
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v14, 16, v8
        v_and_b32 v15, 0xffff0000, v8
        v_lshlrev_b32 v16, 16, v9
        v_and_b32 v17, 0xffff0000, v9
        s_branch .Lread4_1
.Lexact4_1:
        global_load_dwordx4 v[14:17], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread4_1:
        v_add_f32 v10, v10, v14
        v_add_f32 v11, v11, v15
        v_add_f32 v12, v12, v16
        v_add_f32 v13, v13, v17
        // rank 2 of 4: its slot at slots + 2 stride
        s_mul_i32 s14, s9, 2
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact4_2
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v14, 16, v8
        v_and_b32 v15, 0xffff0000, v8
        v_lshlrev_b32 v16, 16, v9
        v_and_b32 v17, 0xffff0000, v9
        s_branch .Lread4_2
.Lexact4_2:
        global_load_dwordx4 v[14:17], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread4_2:
        // rank 3 of 4: its slot at slots + 3 stride
        s_mul_i32 s14, s9, 3
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact4_3
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v18, 16, v8
        v_and_b32 v19, 0xffff0000, v8
        v_lshlrev_b32 v20, 16, v9
        v_and_b32 v21, 0xffff0000, v9
        s_branch .Lread4_3
.Lexact4_3:
        global_load_dwordx4 v[18:21], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread4_3:
        v_add_f32 v14, v14, v18
        v_add_f32 v15, v15, v19
        v_add_f32 v16, v16, v20
        v_add_f32 v17, v17, v21
        v_add_f32 v10, v10, v14
        v_add_f32 v11, v11, v15
        v_add_f32 v12, v12, v16
        v_add_f32 v13, v13, v17
        global_store_dwordx4 v2, v[10:13], s[4:5]
        s_branch .Ldone
.Lranks5:
        // rank 0 of 5: its slot at slots + 0 stride
        s_mul_i32 s14, s9, 0
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact5_0
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v10, 16, v8
        v_and_b32 v11, 0xffff0000, v8
        v_lshlrev_b32 v12, 16, v9
        v_and_b32 v13, 0xffff0000, v9
        s_branch .Lread5_0
.Lexact5_0:
        global_load_dwordx4 v[10:13], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread5_0:
        // rank 1 of 5: its slot at slots + 1 stride
        s_mul_i32 s14, s9, 1
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact5_1
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v14, 16, v8
        v_and_b32 v15, 0xffff0000, v8
        v_lshlrev_b32 v16, 16, v9
        v_and_b32 v17, 0xffff0000, v9
        s_branch .Lread5_1
.Lexact5_1:
        global_load_dwordx4 v[14:17], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread5_1:
        v_add_f32 v10, v10, v14
        v_add_f32 v11, v11, v15
        v_add_f32 v12, v12, v16
        v_add_f32 v13, v13, v17
        // rank 2 of 5: its slot at slots + 2 stride
        s_mul_i32 s14, s9, 2
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact5_2
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v14, 16, v8
        v_and_b32 v15, 0xffff0000, v8
        v_lshlrev_b32 v16, 16, v9
        v_and_b32 v17, 0xffff0000, v9
        s_branch .Lread5_2
.Lexact5_2:
        global_load_dwordx4 v[14:17], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread5_2:
        v_add_f32 v10, v10, v14
        v_add_f32 v11, v11, v15
        v_add_f32 v12, v12, v16
        v_add_f32 v13, v13, v17
        // rank 3 of 5: its slot at slots + 3 stride
        s_mul_i32 s14, s9, 3
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact5_3
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v14, 16, v8
        v_and_b32 v15, 0xffff0000, v8
        v_lshlrev_b32 v16, 16, v9
        v_and_b32 v17, 0xffff0000, v9
        s_branch .Lread5_3
.Lexact5_3:
        global_load_dwordx4 v[14:17], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread5_3:
        // rank 4 of 5: its slot at slots + 4 stride
        s_mul_i32 s14, s9, 4
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact5_4
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v18, 16, v8
        v_and_b32 v19, 0xffff0000, v8
        v_lshlrev_b32 v20, 16, v9
        v_and_b32 v21, 0xffff0000, v9
        s_branch .Lread5_4
.Lexact5_4:
        global_load_dwordx4 v[18:21], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread5_4:
        v_add_f32 v14, v14, v18
        v_add_f32 v15, v15, v19
        v_add_f32 v16, v16, v20
        v_add_f32 v17, v17, v21
        v_add_f32 v10, v10, v14
        v_add_f32 v11, v11, v15
        v_add_f32 v12, v12, v16
        v_add_f32 v13, v13, v17
        global_store_dwordx4 v2, v[10:13], s[4:5]
        s_branch .Ldone
.Lranks6:
        // rank 0 of 6: its slot at slots + 0 stride
        s_mul_i32 s14, s9, 0
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact6_0
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v10, 16, v8
        v_and_b32 v11, 0xffff0000, v8
        v_lshlrev_b32 v12, 16, v9
        v_and_b32 v13, 0xffff0000, v9
        s_branch .Lread6_0
.Lexact6_0:
        global_load_dwordx4 v[10:13], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread6_0:
        // rank 1 of 6: its slot at slots + 1 stride
        s_mul_i32 s14, s9, 1
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact6_1
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v14, 16, v8
        v_and_b32 v15, 0xffff0000, v8
        v_lshlrev_b32 v16, 16, v9
        v_and_b32 v17, 0xffff0000, v9
        s_branch .Lread6_1
.Lexact6_1:
        global_load_dwordx4 v[14:17], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread6_1:
        v_add_f32 v10, v10, v14
        v_add_f32 v11, v11, v15
        v_add_f32 v12, v12, v16
        v_add_f32 v13, v13, v17
        // rank 2 of 6: its slot at slots + 2 stride
        s_mul_i32 s14, s9, 2
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact6_2
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v14, 16, v8
        v_and_b32 v15, 0xffff0000, v8
        v_lshlrev_b32 v16, 16, v9
        v_and_b32 v17, 0xffff0000, v9
        s_branch .Lread6_2
.Lexact6_2:
        global_load_dwordx4 v[14:17], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread6_2:
        v_add_f32 v10, v10, v14
        v_add_f32 v11, v11, v15
        v_add_f32 v12, v12, v16
        v_add_f32 v13, v13, v17
        // rank 3 of 6: its slot at slots + 3 stride
        s_mul_i32 s14, s9, 3
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact6_3
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v14, 16, v8
        v_and_b32 v15, 0xffff0000, v8
        v_lshlrev_b32 v16, 16, v9
        v_and_b32 v17, 0xffff0000, v9
        s_branch .Lread6_3
.Lexact6_3:
        global_load_dwordx4 v[14:17], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread6_3:
        // rank 4 of 6: its slot at slots + 4 stride
        s_mul_i32 s14, s9, 4
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact6_4
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v18, 16, v8
        v_and_b32 v19, 0xffff0000, v8
        v_lshlrev_b32 v20, 16, v9
        v_and_b32 v21, 0xffff0000, v9
        s_branch .Lread6_4
.Lexact6_4:
        global_load_dwordx4 v[18:21], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread6_4:
        v_add_f32 v14, v14, v18
        v_add_f32 v15, v15, v19
        v_add_f32 v16, v16, v20
        v_add_f32 v17, v17, v21
        // rank 5 of 6: its slot at slots + 5 stride
        s_mul_i32 s14, s9, 5
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact6_5
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v18, 16, v8
        v_and_b32 v19, 0xffff0000, v8
        v_lshlrev_b32 v20, 16, v9
        v_and_b32 v21, 0xffff0000, v9
        s_branch .Lread6_5
.Lexact6_5:
        global_load_dwordx4 v[18:21], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread6_5:
        v_add_f32 v14, v14, v18
        v_add_f32 v15, v15, v19
        v_add_f32 v16, v16, v20
        v_add_f32 v17, v17, v21
        v_add_f32 v10, v10, v14
        v_add_f32 v11, v11, v15
        v_add_f32 v12, v12, v16
        v_add_f32 v13, v13, v17
        global_store_dwordx4 v2, v[10:13], s[4:5]
        s_branch .Ldone
.Lranks7:
        // rank 0 of 7: its slot at slots + 0 stride
        s_mul_i32 s14, s9, 0
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact7_0
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v10, 16, v8
        v_and_b32 v11, 0xffff0000, v8
        v_lshlrev_b32 v12, 16, v9
        v_and_b32 v13, 0xffff0000, v9
        s_branch .Lread7_0
.Lexact7_0:
        global_load_dwordx4 v[10:13], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread7_0:
        // rank 1 of 7: its slot at slots + 1 stride
        s_mul_i32 s14, s9, 1
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact7_1
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v14, 16, v8
        v_and_b32 v15, 0xffff0000, v8
        v_lshlrev_b32 v16, 16, v9
        v_and_b32 v17, 0xffff0000, v9
        s_branch .Lread7_1
.Lexact7_1:
        global_load_dwordx4 v[14:17], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread7_1:
        v_add_f32 v10, v10, v14
        v_add_f32 v11, v11, v15
        v_add_f32 v12, v12, v16
        v_add_f32 v13, v13, v17
        // rank 2 of 7: its slot at slots + 2 stride
        s_mul_i32 s14, s9, 2
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact7_2
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v14, 16, v8
        v_and_b32 v15, 0xffff0000, v8
        v_lshlrev_b32 v16, 16, v9
        v_and_b32 v17, 0xffff0000, v9
        s_branch .Lread7_2
.Lexact7_2:
        global_load_dwordx4 v[14:17], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread7_2:
        // rank 3 of 7: its slot at slots + 3 stride
        s_mul_i32 s14, s9, 3
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact7_3
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v18, 16, v8
        v_and_b32 v19, 0xffff0000, v8
        v_lshlrev_b32 v20, 16, v9
        v_and_b32 v21, 0xffff0000, v9
        s_branch .Lread7_3
.Lexact7_3:
        global_load_dwordx4 v[18:21], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread7_3:
        v_add_f32 v14, v14, v18
        v_add_f32 v15, v15, v19
        v_add_f32 v16, v16, v20
        v_add_f32 v17, v17, v21
        v_add_f32 v10, v10, v14
        v_add_f32 v11, v11, v15
        v_add_f32 v12, v12, v16
        v_add_f32 v13, v13, v17
        // rank 4 of 7: its slot at slots + 4 stride
        s_mul_i32 s14, s9, 4
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact7_4
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v14, 16, v8
        v_and_b32 v15, 0xffff0000, v8
        v_lshlrev_b32 v16, 16, v9
        v_and_b32 v17, 0xffff0000, v9
        s_branch .Lread7_4
.Lexact7_4:
        global_load_dwordx4 v[14:17], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread7_4:
        // rank 5 of 7: its slot at slots + 5 stride
        s_mul_i32 s14, s9, 5
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact7_5
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v18, 16, v8
        v_and_b32 v19, 0xffff0000, v8
        v_lshlrev_b32 v20, 16, v9
        v_and_b32 v21, 0xffff0000, v9
        s_branch .Lread7_5
.Lexact7_5:
        global_load_dwordx4 v[18:21], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread7_5:
        v_add_f32 v14, v14, v18
        v_add_f32 v15, v15, v19
        v_add_f32 v16, v16, v20
        v_add_f32 v17, v17, v21
        // rank 6 of 7: its slot at slots + 6 stride
        s_mul_i32 s14, s9, 6
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact7_6
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v18, 16, v8
        v_and_b32 v19, 0xffff0000, v8
        v_lshlrev_b32 v20, 16, v9
        v_and_b32 v21, 0xffff0000, v9
        s_branch .Lread7_6
.Lexact7_6:
        global_load_dwordx4 v[18:21], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread7_6:
        v_add_f32 v14, v14, v18
        v_add_f32 v15, v15, v19
        v_add_f32 v16, v16, v20
        v_add_f32 v17, v17, v21
        v_add_f32 v10, v10, v14
        v_add_f32 v11, v11, v15
        v_add_f32 v12, v12, v16
        v_add_f32 v13, v13, v17
        global_store_dwordx4 v2, v[10:13], s[4:5]
        s_branch .Ldone
.Lranks8:
        // rank 0 of 8: its slot at slots + 0 stride
        s_mul_i32 s14, s9, 0
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact8_0
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v10, 16, v8
        v_and_b32 v11, 0xffff0000, v8
        v_lshlrev_b32 v12, 16, v9
        v_and_b32 v13, 0xffff0000, v9
        s_branch .Lread8_0
.Lexact8_0:
        global_load_dwordx4 v[10:13], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread8_0:
        // rank 1 of 8: its slot at slots + 1 stride
        s_mul_i32 s14, s9, 1
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact8_1
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v14, 16, v8
        v_and_b32 v15, 0xffff0000, v8
        v_lshlrev_b32 v16, 16, v9
        v_and_b32 v17, 0xffff0000, v9
        s_branch .Lread8_1
.Lexact8_1:
        global_load_dwordx4 v[14:17], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread8_1:
        v_add_f32 v10, v10, v14
        v_add_f32 v11, v11, v15
        v_add_f32 v12, v12, v16
        v_add_f32 v13, v13, v17
        // rank 2 of 8: its slot at slots + 2 stride
        s_mul_i32 s14, s9, 2
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact8_2
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v14, 16, v8
        v_and_b32 v15, 0xffff0000, v8
        v_lshlrev_b32 v16, 16, v9
        v_and_b32 v17, 0xffff0000, v9
        s_branch .Lread8_2
.Lexact8_2:
        global_load_dwordx4 v[14:17], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread8_2:
        // rank 3 of 8: its slot at slots + 3 stride
        s_mul_i32 s14, s9, 3
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact8_3
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v18, 16, v8
        v_and_b32 v19, 0xffff0000, v8
        v_lshlrev_b32 v20, 16, v9
        v_and_b32 v21, 0xffff0000, v9
        s_branch .Lread8_3
.Lexact8_3:
        global_load_dwordx4 v[18:21], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread8_3:
        v_add_f32 v14, v14, v18
        v_add_f32 v15, v15, v19
        v_add_f32 v16, v16, v20
        v_add_f32 v17, v17, v21
        v_add_f32 v10, v10, v14
        v_add_f32 v11, v11, v15
        v_add_f32 v12, v12, v16
        v_add_f32 v13, v13, v17
        // rank 4 of 8: its slot at slots + 4 stride
        s_mul_i32 s14, s9, 4
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact8_4
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v14, 16, v8
        v_and_b32 v15, 0xffff0000, v8
        v_lshlrev_b32 v16, 16, v9
        v_and_b32 v17, 0xffff0000, v9
        s_branch .Lread8_4
.Lexact8_4:
        global_load_dwordx4 v[14:17], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread8_4:
        // rank 5 of 8: its slot at slots + 5 stride
        s_mul_i32 s14, s9, 5
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact8_5
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v18, 16, v8
        v_and_b32 v19, 0xffff0000, v8
        v_lshlrev_b32 v20, 16, v9
        v_and_b32 v21, 0xffff0000, v9
        s_branch .Lread8_5
.Lexact8_5:
        global_load_dwordx4 v[18:21], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread8_5:
        v_add_f32 v14, v14, v18
        v_add_f32 v15, v15, v19
        v_add_f32 v16, v16, v20
        v_add_f32 v17, v17, v21
        // rank 6 of 8: its slot at slots + 6 stride
        s_mul_i32 s14, s9, 6
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact8_6
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v18, 16, v8
        v_and_b32 v19, 0xffff0000, v8
        v_lshlrev_b32 v20, 16, v9
        v_and_b32 v21, 0xffff0000, v9
        s_branch .Lread8_6
.Lexact8_6:
        global_load_dwordx4 v[18:21], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread8_6:
        // rank 7 of 8: its slot at slots + 7 stride
        s_mul_i32 s14, s9, 7
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact8_7
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v22, 16, v8
        v_and_b32 v23, 0xffff0000, v8
        v_lshlrev_b32 v24, 16, v9
        v_and_b32 v25, 0xffff0000, v9
        s_branch .Lread8_7
.Lexact8_7:
        global_load_dwordx4 v[22:25], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread8_7:
        v_add_f32 v18, v18, v22
        v_add_f32 v19, v19, v23
        v_add_f32 v20, v20, v24
        v_add_f32 v21, v21, v25
        v_add_f32 v14, v14, v18
        v_add_f32 v15, v15, v19
        v_add_f32 v16, v16, v20
        v_add_f32 v17, v17, v21
        v_add_f32 v10, v10, v14
        v_add_f32 v11, v11, v15
        v_add_f32 v12, v12, v16
        v_add_f32 v13, v13, v17
        global_store_dwordx4 v2, v[10:13], s[4:5]
        s_branch .Ldone
.Lranks9:
        // rank 0 of 9: its slot at slots + 0 stride
        s_mul_i32 s14, s9, 0
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact9_0
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v10, 16, v8
        v_and_b32 v11, 0xffff0000, v8
        v_lshlrev_b32 v12, 16, v9
        v_and_b32 v13, 0xffff0000, v9
        s_branch .Lread9_0
.Lexact9_0:
        global_load_dwordx4 v[10:13], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread9_0:
        // rank 1 of 9: its slot at slots + 1 stride
        s_mul_i32 s14, s9, 1
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact9_1
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v14, 16, v8
        v_and_b32 v15, 0xffff0000, v8
        v_lshlrev_b32 v16, 16, v9
        v_and_b32 v17, 0xffff0000, v9
        s_branch .Lread9_1
.Lexact9_1:
        global_load_dwordx4 v[14:17], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread9_1:
        v_add_f32 v10, v10, v14
        v_add_f32 v11, v11, v15
        v_add_f32 v12, v12, v16
        v_add_f32 v13, v13, v17
        // rank 2 of 9: its slot at slots + 2 stride
        s_mul_i32 s14, s9, 2
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact9_2
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v14, 16, v8
        v_and_b32 v15, 0xffff0000, v8
        v_lshlrev_b32 v16, 16, v9
        v_and_b32 v17, 0xffff0000, v9
        s_branch .Lread9_2
.Lexact9_2:
        global_load_dwordx4 v[14:17], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread9_2:
        v_add_f32 v10, v10, v14
        v_add_f32 v11, v11, v15
        v_add_f32 v12, v12, v16
        v_add_f32 v13, v13, v17
        // rank 3 of 9: its slot at slots + 3 stride
        s_mul_i32 s14, s9, 3
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact9_3
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v14, 16, v8
        v_and_b32 v15, 0xffff0000, v8
        v_lshlrev_b32 v16, 16, v9
        v_and_b32 v17, 0xffff0000, v9
        s_branch .Lread9_3
.Lexact9_3:
        global_load_dwordx4 v[14:17], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread9_3:
        // rank 4 of 9: its slot at slots + 4 stride
        s_mul_i32 s14, s9, 4
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact9_4
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v18, 16, v8
        v_and_b32 v19, 0xffff0000, v8
        v_lshlrev_b32 v20, 16, v9
        v_and_b32 v21, 0xffff0000, v9
        s_branch .Lread9_4
.Lexact9_4:
        global_load_dwordx4 v[18:21], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread9_4:
        v_add_f32 v14, v14, v18
        v_add_f32 v15, v15, v19
        v_add_f32 v16, v16, v20
        v_add_f32 v17, v17, v21
        v_add_f32 v10, v10, v14
        v_add_f32 v11, v11, v15
        v_add_f32 v12, v12, v16
        v_add_f32 v13, v13, v17
        // rank 5 of 9: its slot at slots + 5 stride
        s_mul_i32 s14, s9, 5
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact9_5
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v14, 16, v8
        v_and_b32 v15, 0xffff0000, v8
        v_lshlrev_b32 v16, 16, v9
        v_and_b32 v17, 0xffff0000, v9
        s_branch .Lread9_5
.Lexact9_5:
        global_load_dwordx4 v[14:17], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread9_5:
        // rank 6 of 9: its slot at slots + 6 stride
        s_mul_i32 s14, s9, 6
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact9_6
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v18, 16, v8
        v_and_b32 v19, 0xffff0000, v8
        v_lshlrev_b32 v20, 16, v9
        v_and_b32 v21, 0xffff0000, v9
        s_branch .Lread9_6
.Lexact9_6:
        global_load_dwordx4 v[18:21], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread9_6:
        v_add_f32 v14, v14, v18
        v_add_f32 v15, v15, v19
        v_add_f32 v16, v16, v20
        v_add_f32 v17, v17, v21
        // rank 7 of 9: its slot at slots + 7 stride
        s_mul_i32 s14, s9, 7
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact9_7
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v18, 16, v8
        v_and_b32 v19, 0xffff0000, v8
        v_lshlrev_b32 v20, 16, v9
        v_and_b32 v21, 0xffff0000, v9
        s_branch .Lread9_7
.Lexact9_7:
        global_load_dwordx4 v[18:21], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread9_7:
        // rank 8 of 9: its slot at slots + 8 stride
        s_mul_i32 s14, s9, 8
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact9_8
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v22, 16, v8
        v_and_b32 v23, 0xffff0000, v8
        v_lshlrev_b32 v24, 16, v9
        v_and_b32 v25, 0xffff0000, v9
        s_branch .Lread9_8
.Lexact9_8:
        global_load_dwordx4 v[22:25], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread9_8:
        v_add_f32 v18, v18, v22
        v_add_f32 v19, v19, v23
        v_add_f32 v20, v20, v24
        v_add_f32 v21, v21, v25
        v_add_f32 v14, v14, v18
        v_add_f32 v15, v15, v19
        v_add_f32 v16, v16, v20
        v_add_f32 v17, v17, v21
        v_add_f32 v10, v10, v14
        v_add_f32 v11, v11, v15
        v_add_f32 v12, v12, v16
        v_add_f32 v13, v13, v17
        global_store_dwordx4 v2, v[10:13], s[4:5]
        s_branch .Ldone
.Lranks10:
        // rank 0 of 10: its slot at slots + 0 stride
        s_mul_i32 s14, s9, 0
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact10_0
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v10, 16, v8
        v_and_b32 v11, 0xffff0000, v8
        v_lshlrev_b32 v12, 16, v9
        v_and_b32 v13, 0xffff0000, v9
        s_branch .Lread10_0
.Lexact10_0:
        global_load_dwordx4 v[10:13], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread10_0:
        // rank 1 of 10: its slot at slots + 1 stride
        s_mul_i32 s14, s9, 1
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact10_1
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v14, 16, v8
        v_and_b32 v15, 0xffff0000, v8
        v_lshlrev_b32 v16, 16, v9
        v_and_b32 v17, 0xffff0000, v9
        s_branch .Lread10_1
.Lexact10_1:
        global_load_dwordx4 v[14:17], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread10_1:
        v_add_f32 v10, v10, v14
        v_add_f32 v11, v11, v15
        v_add_f32 v12, v12, v16
        v_add_f32 v13, v13, v17
        // rank 2 of 10: its slot at slots + 2 stride
        s_mul_i32 s14, s9, 2
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact10_2
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v14, 16, v8
        v_and_b32 v15, 0xffff0000, v8
        v_lshlrev_b32 v16, 16, v9
        v_and_b32 v17, 0xffff0000, v9
        s_branch .Lread10_2
.Lexact10_2:
        global_load_dwordx4 v[14:17], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread10_2:
        v_add_f32 v10, v10, v14
        v_add_f32 v11, v11, v15
        v_add_f32 v12, v12, v16
        v_add_f32 v13, v13, v17
        // rank 3 of 10: its slot at slots + 3 stride
        s_mul_i32 s14, s9, 3
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact10_3
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v14, 16, v8
        v_and_b32 v15, 0xffff0000, v8
        v_lshlrev_b32 v16, 16, v9
        v_and_b32 v17, 0xffff0000, v9
        s_branch .Lread10_3
.Lexact10_3:
        global_load_dwordx4 v[14:17], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread10_3:
        // rank 4 of 10: its slot at slots + 4 stride
        s_mul_i32 s14, s9, 4
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact10_4
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v18, 16, v8
        v_and_b32 v19, 0xffff0000, v8
        v_lshlrev_b32 v20, 16, v9
        v_and_b32 v21, 0xffff0000, v9
        s_branch .Lread10_4
.Lexact10_4:
        global_load_dwordx4 v[18:21], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread10_4:
        v_add_f32 v14, v14, v18
        v_add_f32 v15, v15, v19
        v_add_f32 v16, v16, v20
        v_add_f32 v17, v17, v21
        v_add_f32 v10, v10, v14
        v_add_f32 v11, v11, v15
        v_add_f32 v12, v12, v16
        v_add_f32 v13, v13, v17
        // rank 5 of 10: its slot at slots + 5 stride
        s_mul_i32 s14, s9, 5
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact10_5
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v14, 16, v8
        v_and_b32 v15, 0xffff0000, v8
        v_lshlrev_b32 v16, 16, v9
        v_and_b32 v17, 0xffff0000, v9
        s_branch .Lread10_5
.Lexact10_5:
        global_load_dwordx4 v[14:17], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread10_5:
        // rank 6 of 10: its slot at slots + 6 stride
        s_mul_i32 s14, s9, 6
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact10_6
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v18, 16, v8
        v_and_b32 v19, 0xffff0000, v8
        v_lshlrev_b32 v20, 16, v9
        v_and_b32 v21, 0xffff0000, v9
        s_branch .Lread10_6
.Lexact10_6:
        global_load_dwordx4 v[18:21], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread10_6:
        v_add_f32 v14, v14, v18
        v_add_f32 v15, v15, v19
        v_add_f32 v16, v16, v20
        v_add_f32 v17, v17, v21
        // rank 7 of 10: its slot at slots + 7 stride
        s_mul_i32 s14, s9, 7
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact10_7
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v18, 16, v8
        v_and_b32 v19, 0xffff0000, v8
        v_lshlrev_b32 v20, 16, v9
        v_and_b32 v21, 0xffff0000, v9
        s_branch .Lread10_7
.Lexact10_7:
        global_load_dwordx4 v[18:21], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread10_7:
        v_add_f32 v14, v14, v18
        v_add_f32 v15, v15, v19
        v_add_f32 v16, v16, v20
        v_add_f32 v17, v17, v21
        // rank 8 of 10: its slot at slots + 8 stride
        s_mul_i32 s14, s9, 8
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact10_8
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v18, 16, v8
        v_and_b32 v19, 0xffff0000, v8
        v_lshlrev_b32 v20, 16, v9
        v_and_b32 v21, 0xffff0000, v9
        s_branch .Lread10_8
.Lexact10_8:
        global_load_dwordx4 v[18:21], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread10_8:
        // rank 9 of 10: its slot at slots + 9 stride
        s_mul_i32 s14, s9, 9
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact10_9
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v22, 16, v8
        v_and_b32 v23, 0xffff0000, v8
        v_lshlrev_b32 v24, 16, v9
        v_and_b32 v25, 0xffff0000, v9
        s_branch .Lread10_9
.Lexact10_9:
        global_load_dwordx4 v[22:25], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread10_9:
        v_add_f32 v18, v18, v22
        v_add_f32 v19, v19, v23
        v_add_f32 v20, v20, v24
        v_add_f32 v21, v21, v25
        v_add_f32 v14, v14, v18
        v_add_f32 v15, v15, v19
        v_add_f32 v16, v16, v20
        v_add_f32 v17, v17, v21
        v_add_f32 v10, v10, v14
        v_add_f32 v11, v11, v15
        v_add_f32 v12, v12, v16
        v_add_f32 v13, v13, v17
        global_store_dwordx4 v2, v[10:13], s[4:5]
        s_branch .Ldone
.Lranks11:
        // rank 0 of 11: its slot at slots + 0 stride
        s_mul_i32 s14, s9, 0
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact11_0
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v10, 16, v8
        v_and_b32 v11, 0xffff0000, v8
        v_lshlrev_b32 v12, 16, v9
        v_and_b32 v13, 0xffff0000, v9
        s_branch .Lread11_0
.Lexact11_0:
        global_load_dwordx4 v[10:13], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread11_0:
        // rank 1 of 11: its slot at slots + 1 stride
        s_mul_i32 s14, s9, 1
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact11_1
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v14, 16, v8
        v_and_b32 v15, 0xffff0000, v8
        v_lshlrev_b32 v16, 16, v9
        v_and_b32 v17, 0xffff0000, v9
        s_branch .Lread11_1
.Lexact11_1:
        global_load_dwordx4 v[14:17], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread11_1:
        v_add_f32 v10, v10, v14
        v_add_f32 v11, v11, v15
        v_add_f32 v12, v12, v16
        v_add_f32 v13, v13, v17
        // rank 2 of 11: its slot at slots + 2 stride
        s_mul_i32 s14, s9, 2
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact11_2
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v14, 16, v8
        v_and_b32 v15, 0xffff0000, v8
        v_lshlrev_b32 v16, 16, v9
        v_and_b32 v17, 0xffff0000, v9
        s_branch .Lread11_2
.Lexact11_2:
        global_load_dwordx4 v[14:17], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread11_2:
        v_add_f32 v10, v10, v14
        v_add_f32 v11, v11, v15
        v_add_f32 v12, v12, v16
        v_add_f32 v13, v13, v17
        // rank 3 of 11: its slot at slots + 3 stride
        s_mul_i32 s14, s9, 3
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact11_3
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v14, 16, v8
        v_and_b32 v15, 0xffff0000, v8
        v_lshlrev_b32 v16, 16, v9
        v_and_b32 v17, 0xffff0000, v9
        s_branch .Lread11_3
.Lexact11_3:
        global_load_dwordx4 v[14:17], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread11_3:
        // rank 4 of 11: its slot at slots + 4 stride
        s_mul_i32 s14, s9, 4
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact11_4
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v18, 16, v8
        v_and_b32 v19, 0xffff0000, v8
        v_lshlrev_b32 v20, 16, v9
        v_and_b32 v21, 0xffff0000, v9
        s_branch .Lread11_4
.Lexact11_4:
        global_load_dwordx4 v[18:21], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread11_4:
        v_add_f32 v14, v14, v18
        v_add_f32 v15, v15, v19
        v_add_f32 v16, v16, v20
        v_add_f32 v17, v17, v21
        // rank 5 of 11: its slot at slots + 5 stride
        s_mul_i32 s14, s9, 5
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact11_5
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v18, 16, v8
        v_and_b32 v19, 0xffff0000, v8
        v_lshlrev_b32 v20, 16, v9
        v_and_b32 v21, 0xffff0000, v9
        s_branch .Lread11_5
.Lexact11_5:
        global_load_dwordx4 v[18:21], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread11_5:
        v_add_f32 v14, v14, v18
        v_add_f32 v15, v15, v19
        v_add_f32 v16, v16, v20
        v_add_f32 v17, v17, v21
        v_add_f32 v10, v10, v14
        v_add_f32 v11, v11, v15
        v_add_f32 v12, v12, v16
        v_add_f32 v13, v13, v17
        // rank 6 of 11: its slot at slots + 6 stride
        s_mul_i32 s14, s9, 6
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact11_6
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v14, 16, v8
        v_and_b32 v15, 0xffff0000, v8
        v_lshlrev_b32 v16, 16, v9
        v_and_b32 v17, 0xffff0000, v9
        s_branch .Lread11_6
.Lexact11_6:
        global_load_dwordx4 v[14:17], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread11_6:
        // rank 7 of 11: its slot at slots + 7 stride
        s_mul_i32 s14, s9, 7
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact11_7
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v18, 16, v8
        v_and_b32 v19, 0xffff0000, v8
        v_lshlrev_b32 v20, 16, v9
        v_and_b32 v21, 0xffff0000, v9
        s_branch .Lread11_7
.Lexact11_7:
        global_load_dwordx4 v[18:21], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread11_7:
        v_add_f32 v14, v14, v18
        v_add_f32 v15, v15, v19
        v_add_f32 v16, v16, v20
        v_add_f32 v17, v17, v21
        // rank 8 of 11: its slot at slots + 8 stride
        s_mul_i32 s14, s9, 8
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact11_8
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v18, 16, v8
        v_and_b32 v19, 0xffff0000, v8
        v_lshlrev_b32 v20, 16, v9
        v_and_b32 v21, 0xffff0000, v9
        s_branch .Lread11_8
.Lexact11_8:
        global_load_dwordx4 v[18:21], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread11_8:
        v_add_f32 v14, v14, v18
        v_add_f32 v15, v15, v19
        v_add_f32 v16, v16, v20
        v_add_f32 v17, v17, v21
        // rank 9 of 11: its slot at slots + 9 stride
        s_mul_i32 s14, s9, 9
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact11_9
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v18, 16, v8
        v_and_b32 v19, 0xffff0000, v8
        v_lshlrev_b32 v20, 16, v9
        v_and_b32 v21, 0xffff0000, v9
        s_branch .Lread11_9
.Lexact11_9:
        global_load_dwordx4 v[18:21], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread11_9:
        // rank 10 of 11: its slot at slots + 10 stride
        s_mul_i32 s14, s9, 10
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact11_10
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v22, 16, v8
        v_and_b32 v23, 0xffff0000, v8
        v_lshlrev_b32 v24, 16, v9
        v_and_b32 v25, 0xffff0000, v9
        s_branch .Lread11_10
.Lexact11_10:
        global_load_dwordx4 v[22:25], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread11_10:
        v_add_f32 v18, v18, v22
        v_add_f32 v19, v19, v23
        v_add_f32 v20, v20, v24
        v_add_f32 v21, v21, v25
        v_add_f32 v14, v14, v18
        v_add_f32 v15, v15, v19
        v_add_f32 v16, v16, v20
        v_add_f32 v17, v17, v21
        v_add_f32 v10, v10, v14
        v_add_f32 v11, v11, v15
        v_add_f32 v12, v12, v16
        v_add_f32 v13, v13, v17
        global_store_dwordx4 v2, v[10:13], s[4:5]
        s_branch .Ldone
.Lranks12:
        // rank 0 of 12: its slot at slots + 0 stride
        s_mul_i32 s14, s9, 0
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact12_0
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v10, 16, v8
        v_and_b32 v11, 0xffff0000, v8
        v_lshlrev_b32 v12, 16, v9
        v_and_b32 v13, 0xffff0000, v9
        s_branch .Lread12_0
.Lexact12_0:
        global_load_dwordx4 v[10:13], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread12_0:
        // rank 1 of 12: its slot at slots + 1 stride
        s_mul_i32 s14, s9, 1
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact12_1
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v14, 16, v8
        v_and_b32 v15, 0xffff0000, v8
        v_lshlrev_b32 v16, 16, v9
        v_and_b32 v17, 0xffff0000, v9
        s_branch .Lread12_1
.Lexact12_1:
        global_load_dwordx4 v[14:17], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread12_1:
        v_add_f32 v10, v10, v14
        v_add_f32 v11, v11, v15
        v_add_f32 v12, v12, v16
        v_add_f32 v13, v13, v17
        // rank 2 of 12: its slot at slots + 2 stride
        s_mul_i32 s14, s9, 2
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact12_2
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v14, 16, v8
        v_and_b32 v15, 0xffff0000, v8
        v_lshlrev_b32 v16, 16, v9
        v_and_b32 v17, 0xffff0000, v9
        s_branch .Lread12_2
.Lexact12_2:
        global_load_dwordx4 v[14:17], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread12_2:
        v_add_f32 v10, v10, v14
        v_add_f32 v11, v11, v15
        v_add_f32 v12, v12, v16
        v_add_f32 v13, v13, v17
        // rank 3 of 12: its slot at slots + 3 stride
        s_mul_i32 s14, s9, 3
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact12_3
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v14, 16, v8
        v_and_b32 v15, 0xffff0000, v8
        v_lshlrev_b32 v16, 16, v9
        v_and_b32 v17, 0xffff0000, v9
        s_branch .Lread12_3
.Lexact12_3:
        global_load_dwordx4 v[14:17], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread12_3:
        // rank 4 of 12: its slot at slots + 4 stride
        s_mul_i32 s14, s9, 4
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact12_4
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v18, 16, v8
        v_and_b32 v19, 0xffff0000, v8
        v_lshlrev_b32 v20, 16, v9
        v_and_b32 v21, 0xffff0000, v9
        s_branch .Lread12_4
.Lexact12_4:
        global_load_dwordx4 v[18:21], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread12_4:
        v_add_f32 v14, v14, v18
        v_add_f32 v15, v15, v19
        v_add_f32 v16, v16, v20
        v_add_f32 v17, v17, v21
        // rank 5 of 12: its slot at slots + 5 stride
        s_mul_i32 s14, s9, 5
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact12_5
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v18, 16, v8
        v_and_b32 v19, 0xffff0000, v8
        v_lshlrev_b32 v20, 16, v9
        v_and_b32 v21, 0xffff0000, v9
        s_branch .Lread12_5
.Lexact12_5:
        global_load_dwordx4 v[18:21], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread12_5:
        v_add_f32 v14, v14, v18
        v_add_f32 v15, v15, v19
        v_add_f32 v16, v16, v20
        v_add_f32 v17, v17, v21
        v_add_f32 v10, v10, v14
        v_add_f32 v11, v11, v15
        v_add_f32 v12, v12, v16
        v_add_f32 v13, v13, v17
        // rank 6 of 12: its slot at slots + 6 stride
        s_mul_i32 s14, s9, 6
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact12_6
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v14, 16, v8
        v_and_b32 v15, 0xffff0000, v8
        v_lshlrev_b32 v16, 16, v9
        v_and_b32 v17, 0xffff0000, v9
        s_branch .Lread12_6
.Lexact12_6:
        global_load_dwordx4 v[14:17], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread12_6:
        // rank 7 of 12: its slot at slots + 7 stride
        s_mul_i32 s14, s9, 7
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact12_7
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v18, 16, v8
        v_and_b32 v19, 0xffff0000, v8
        v_lshlrev_b32 v20, 16, v9
        v_and_b32 v21, 0xffff0000, v9
        s_branch .Lread12_7
.Lexact12_7:
        global_load_dwordx4 v[18:21], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread12_7:
        v_add_f32 v14, v14, v18
        v_add_f32 v15, v15, v19
        v_add_f32 v16, v16, v20
        v_add_f32 v17, v17, v21
        // rank 8 of 12: its slot at slots + 8 stride
        s_mul_i32 s14, s9, 8
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact12_8
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v18, 16, v8
        v_and_b32 v19, 0xffff0000, v8
        v_lshlrev_b32 v20, 16, v9
        v_and_b32 v21, 0xffff0000, v9
        s_branch .Lread12_8
.Lexact12_8:
        global_load_dwordx4 v[18:21], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread12_8:
        v_add_f32 v14, v14, v18
        v_add_f32 v15, v15, v19
        v_add_f32 v16, v16, v20
        v_add_f32 v17, v17, v21
        // rank 9 of 12: its slot at slots + 9 stride
        s_mul_i32 s14, s9, 9
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact12_9
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v18, 16, v8
        v_and_b32 v19, 0xffff0000, v8
        v_lshlrev_b32 v20, 16, v9
        v_and_b32 v21, 0xffff0000, v9
        s_branch .Lread12_9
.Lexact12_9:
        global_load_dwordx4 v[18:21], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread12_9:
        // rank 10 of 12: its slot at slots + 10 stride
        s_mul_i32 s14, s9, 10
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact12_10
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v22, 16, v8
        v_and_b32 v23, 0xffff0000, v8
        v_lshlrev_b32 v24, 16, v9
        v_and_b32 v25, 0xffff0000, v9
        s_branch .Lread12_10
.Lexact12_10:
        global_load_dwordx4 v[22:25], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread12_10:
        v_add_f32 v18, v18, v22
        v_add_f32 v19, v19, v23
        v_add_f32 v20, v20, v24
        v_add_f32 v21, v21, v25
        // rank 11 of 12: its slot at slots + 11 stride
        s_mul_i32 s14, s9, 11
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact12_11
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v22, 16, v8
        v_and_b32 v23, 0xffff0000, v8
        v_lshlrev_b32 v24, 16, v9
        v_and_b32 v25, 0xffff0000, v9
        s_branch .Lread12_11
.Lexact12_11:
        global_load_dwordx4 v[22:25], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread12_11:
        v_add_f32 v18, v18, v22
        v_add_f32 v19, v19, v23
        v_add_f32 v20, v20, v24
        v_add_f32 v21, v21, v25
        v_add_f32 v14, v14, v18
        v_add_f32 v15, v15, v19
        v_add_f32 v16, v16, v20
        v_add_f32 v17, v17, v21
        v_add_f32 v10, v10, v14
        v_add_f32 v11, v11, v15
        v_add_f32 v12, v12, v16
        v_add_f32 v13, v13, v17
        global_store_dwordx4 v2, v[10:13], s[4:5]
        s_branch .Ldone
.Lranks13:
        // rank 0 of 13: its slot at slots + 0 stride
        s_mul_i32 s14, s9, 0
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact13_0
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v10, 16, v8
        v_and_b32 v11, 0xffff0000, v8
        v_lshlrev_b32 v12, 16, v9
        v_and_b32 v13, 0xffff0000, v9
        s_branch .Lread13_0
.Lexact13_0:
        global_load_dwordx4 v[10:13], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread13_0:
        // rank 1 of 13: its slot at slots + 1 stride
        s_mul_i32 s14, s9, 1
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact13_1
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v14, 16, v8
        v_and_b32 v15, 0xffff0000, v8
        v_lshlrev_b32 v16, 16, v9
        v_and_b32 v17, 0xffff0000, v9
        s_branch .Lread13_1
.Lexact13_1:
        global_load_dwordx4 v[14:17], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread13_1:
        v_add_f32 v10, v10, v14
        v_add_f32 v11, v11, v15
        v_add_f32 v12, v12, v16
        v_add_f32 v13, v13, v17
        // rank 2 of 13: its slot at slots + 2 stride
        s_mul_i32 s14, s9, 2
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact13_2
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v14, 16, v8
        v_and_b32 v15, 0xffff0000, v8
        v_lshlrev_b32 v16, 16, v9
        v_and_b32 v17, 0xffff0000, v9
        s_branch .Lread13_2
.Lexact13_2:
        global_load_dwordx4 v[14:17], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread13_2:
        // rank 3 of 13: its slot at slots + 3 stride
        s_mul_i32 s14, s9, 3
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact13_3
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v18, 16, v8
        v_and_b32 v19, 0xffff0000, v8
        v_lshlrev_b32 v20, 16, v9
        v_and_b32 v21, 0xffff0000, v9
        s_branch .Lread13_3
.Lexact13_3:
        global_load_dwordx4 v[18:21], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread13_3:
        v_add_f32 v14, v14, v18
        v_add_f32 v15, v15, v19
        v_add_f32 v16, v16, v20
        v_add_f32 v17, v17, v21
        v_add_f32 v10, v10, v14
        v_add_f32 v11, v11, v15
        v_add_f32 v12, v12, v16
        v_add_f32 v13, v13, v17
        // rank 4 of 13: its slot at slots + 4 stride
        s_mul_i32 s14, s9, 4
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact13_4
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v14, 16, v8
        v_and_b32 v15, 0xffff0000, v8
        v_lshlrev_b32 v16, 16, v9
        v_and_b32 v17, 0xffff0000, v9
        s_branch .Lread13_4
.Lexact13_4:
        global_load_dwordx4 v[14:17], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread13_4:
        // rank 5 of 13: its slot at slots + 5 stride
        s_mul_i32 s14, s9, 5
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact13_5
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v18, 16, v8
        v_and_b32 v19, 0xffff0000, v8
        v_lshlrev_b32 v20, 16, v9
        v_and_b32 v21, 0xffff0000, v9
        s_branch .Lread13_5
.Lexact13_5:
        global_load_dwordx4 v[18:21], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread13_5:
        v_add_f32 v14, v14, v18
        v_add_f32 v15, v15, v19
        v_add_f32 v16, v16, v20
        v_add_f32 v17, v17, v21
        // rank 6 of 13: its slot at slots + 6 stride
        s_mul_i32 s14, s9, 6
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact13_6
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v18, 16, v8
        v_and_b32 v19, 0xffff0000, v8
        v_lshlrev_b32 v20, 16, v9
        v_and_b32 v21, 0xffff0000, v9
        s_branch .Lread13_6
.Lexact13_6:
        global_load_dwordx4 v[18:21], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread13_6:
        v_add_f32 v14, v14, v18
        v_add_f32 v15, v15, v19
        v_add_f32 v16, v16, v20
        v_add_f32 v17, v17, v21
        v_add_f32 v10, v10, v14
        v_add_f32 v11, v11, v15
        v_add_f32 v12, v12, v16
        v_add_f32 v13, v13, v17
        // rank 7 of 13: its slot at slots + 7 stride
        s_mul_i32 s14, s9, 7
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact13_7
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v14, 16, v8
        v_and_b32 v15, 0xffff0000, v8
        v_lshlrev_b32 v16, 16, v9
        v_and_b32 v17, 0xffff0000, v9
        s_branch .Lread13_7
.Lexact13_7:
        global_load_dwordx4 v[14:17], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread13_7:
        // rank 8 of 13: its slot at slots + 8 stride
        s_mul_i32 s14, s9, 8
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact13_8
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v18, 16, v8
        v_and_b32 v19, 0xffff0000, v8
        v_lshlrev_b32 v20, 16, v9
        v_and_b32 v21, 0xffff0000, v9
        s_branch .Lread13_8
.Lexact13_8:
        global_load_dwordx4 v[18:21], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread13_8:
        v_add_f32 v14, v14, v18
        v_add_f32 v15, v15, v19
        v_add_f32 v16, v16, v20
        v_add_f32 v17, v17, v21
        // rank 9 of 13: its slot at slots + 9 stride
        s_mul_i32 s14, s9, 9
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact13_9
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v18, 16, v8
        v_and_b32 v19, 0xffff0000, v8
        v_lshlrev_b32 v20, 16, v9
        v_and_b32 v21, 0xffff0000, v9
        s_branch .Lread13_9
.Lexact13_9:
        global_load_dwordx4 v[18:21], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread13_9:
        v_add_f32 v14, v14, v18
        v_add_f32 v15, v15, v19
        v_add_f32 v16, v16, v20
        v_add_f32 v17, v17, v21
        // rank 10 of 13: its slot at slots + 10 stride
        s_mul_i32 s14, s9, 10
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact13_10
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v18, 16, v8
        v_and_b32 v19, 0xffff0000, v8
        v_lshlrev_b32 v20, 16, v9
        v_and_b32 v21, 0xffff0000, v9
        s_branch .Lread13_10
.Lexact13_10:
        global_load_dwordx4 v[18:21], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread13_10:
        // rank 11 of 13: its slot at slots + 11 stride
        s_mul_i32 s14, s9, 11
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact13_11
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v22, 16, v8
        v_and_b32 v23, 0xffff0000, v8
        v_lshlrev_b32 v24, 16, v9
        v_and_b32 v25, 0xffff0000, v9
        s_branch .Lread13_11
.Lexact13_11:
        global_load_dwordx4 v[22:25], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread13_11:
        v_add_f32 v18, v18, v22
        v_add_f32 v19, v19, v23
        v_add_f32 v20, v20, v24
        v_add_f32 v21, v21, v25
        // rank 12 of 13: its slot at slots + 12 stride
        s_mul_i32 s14, s9, 12
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact13_12
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v22, 16, v8
        v_and_b32 v23, 0xffff0000, v8
        v_lshlrev_b32 v24, 16, v9
        v_and_b32 v25, 0xffff0000, v9
        s_branch .Lread13_12
.Lexact13_12:
        global_load_dwordx4 v[22:25], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread13_12:
        v_add_f32 v18, v18, v22
        v_add_f32 v19, v19, v23
        v_add_f32 v20, v20, v24
        v_add_f32 v21, v21, v25
        v_add_f32 v14, v14, v18
        v_add_f32 v15, v15, v19
        v_add_f32 v16, v16, v20
        v_add_f32 v17, v17, v21
        v_add_f32 v10, v10, v14
        v_add_f32 v11, v11, v15
        v_add_f32 v12, v12, v16
        v_add_f32 v13, v13, v17
        global_store_dwordx4 v2, v[10:13], s[4:5]
        s_branch .Ldone
.Lranks14:
        // rank 0 of 14: its slot at slots + 0 stride
        s_mul_i32 s14, s9, 0
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact14_0
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v10, 16, v8
        v_and_b32 v11, 0xffff0000, v8
        v_lshlrev_b32 v12, 16, v9
        v_and_b32 v13, 0xffff0000, v9
        s_branch .Lread14_0
.Lexact14_0:
        global_load_dwordx4 v[10:13], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread14_0:
        // rank 1 of 14: its slot at slots + 1 stride
        s_mul_i32 s14, s9, 1
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact14_1
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v14, 16, v8
        v_and_b32 v15, 0xffff0000, v8
        v_lshlrev_b32 v16, 16, v9
        v_and_b32 v17, 0xffff0000, v9
        s_branch .Lread14_1
.Lexact14_1:
        global_load_dwordx4 v[14:17], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread14_1:
        v_add_f32 v10, v10, v14
        v_add_f32 v11, v11, v15
        v_add_f32 v12, v12, v16
        v_add_f32 v13, v13, v17
        // rank 2 of 14: its slot at slots + 2 stride
        s_mul_i32 s14, s9, 2
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact14_2
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v14, 16, v8
        v_and_b32 v15, 0xffff0000, v8
        v_lshlrev_b32 v16, 16, v9
        v_and_b32 v17, 0xffff0000, v9
        s_branch .Lread14_2
.Lexact14_2:
        global_load_dwordx4 v[14:17], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread14_2:
        // rank 3 of 14: its slot at slots + 3 stride
        s_mul_i32 s14, s9, 3
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact14_3
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v18, 16, v8
        v_and_b32 v19, 0xffff0000, v8
        v_lshlrev_b32 v20, 16, v9
        v_and_b32 v21, 0xffff0000, v9
        s_branch .Lread14_3
.Lexact14_3:
        global_load_dwordx4 v[18:21], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread14_3:
        v_add_f32 v14, v14, v18
        v_add_f32 v15, v15, v19
        v_add_f32 v16, v16, v20
        v_add_f32 v17, v17, v21
        v_add_f32 v10, v10, v14
        v_add_f32 v11, v11, v15
        v_add_f32 v12, v12, v16
        v_add_f32 v13, v13, v17
        // rank 4 of 14: its slot at slots + 4 stride
        s_mul_i32 s14, s9, 4
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact14_4
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v14, 16, v8
        v_and_b32 v15, 0xffff0000, v8
        v_lshlrev_b32 v16, 16, v9
        v_and_b32 v17, 0xffff0000, v9
        s_branch .Lread14_4
.Lexact14_4:
        global_load_dwordx4 v[14:17], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread14_4:
        // rank 5 of 14: its slot at slots + 5 stride
        s_mul_i32 s14, s9, 5
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact14_5
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v18, 16, v8
        v_and_b32 v19, 0xffff0000, v8
        v_lshlrev_b32 v20, 16, v9
        v_and_b32 v21, 0xffff0000, v9
        s_branch .Lread14_5
.Lexact14_5:
        global_load_dwordx4 v[18:21], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread14_5:
        v_add_f32 v14, v14, v18
        v_add_f32 v15, v15, v19
        v_add_f32 v16, v16, v20
        v_add_f32 v17, v17, v21
        // rank 6 of 14: its slot at slots + 6 stride
        s_mul_i32 s14, s9, 6
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact14_6
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v18, 16, v8
        v_and_b32 v19, 0xffff0000, v8
        v_lshlrev_b32 v20, 16, v9
        v_and_b32 v21, 0xffff0000, v9
        s_branch .Lread14_6
.Lexact14_6:
        global_load_dwordx4 v[18:21], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread14_6:
        v_add_f32 v14, v14, v18
        v_add_f32 v15, v15, v19
        v_add_f32 v16, v16, v20
        v_add_f32 v17, v17, v21
        v_add_f32 v10, v10, v14
        v_add_f32 v11, v11, v15
        v_add_f32 v12, v12, v16
        v_add_f32 v13, v13, v17
        // rank 7 of 14: its slot at slots + 7 stride
        s_mul_i32 s14, s9, 7
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact14_7
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v14, 16, v8
        v_and_b32 v15, 0xffff0000, v8
        v_lshlrev_b32 v16, 16, v9
        v_and_b32 v17, 0xffff0000, v9
        s_branch .Lread14_7
.Lexact14_7:
        global_load_dwordx4 v[14:17], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread14_7:
        // rank 8 of 14: its slot at slots + 8 stride
        s_mul_i32 s14, s9, 8
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact14_8
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v18, 16, v8
        v_and_b32 v19, 0xffff0000, v8
        v_lshlrev_b32 v20, 16, v9
        v_and_b32 v21, 0xffff0000, v9
        s_branch .Lread14_8
.Lexact14_8:
        global_load_dwordx4 v[18:21], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread14_8:
        v_add_f32 v14, v14, v18
        v_add_f32 v15, v15, v19
        v_add_f32 v16, v16, v20
        v_add_f32 v17, v17, v21
        // rank 9 of 14: its slot at slots + 9 stride
        s_mul_i32 s14, s9, 9
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact14_9
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v18, 16, v8
        v_and_b32 v19, 0xffff0000, v8
        v_lshlrev_b32 v20, 16, v9
        v_and_b32 v21, 0xffff0000, v9
        s_branch .Lread14_9
.Lexact14_9:
        global_load_dwordx4 v[18:21], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread14_9:
        // rank 10 of 14: its slot at slots + 10 stride
        s_mul_i32 s14, s9, 10
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact14_10
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v22, 16, v8
        v_and_b32 v23, 0xffff0000, v8
        v_lshlrev_b32 v24, 16, v9
        v_and_b32 v25, 0xffff0000, v9
        s_branch .Lread14_10
.Lexact14_10:
        global_load_dwordx4 v[22:25], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread14_10:
        v_add_f32 v18, v18, v22
        v_add_f32 v19, v19, v23
        v_add_f32 v20, v20, v24
        v_add_f32 v21, v21, v25
        v_add_f32 v14, v14, v18
        v_add_f32 v15, v15, v19
        v_add_f32 v16, v16, v20
        v_add_f32 v17, v17, v21
        // rank 11 of 14: its slot at slots + 11 stride
        s_mul_i32 s14, s9, 11
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact14_11
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v18, 16, v8
        v_and_b32 v19, 0xffff0000, v8
        v_lshlrev_b32 v20, 16, v9
        v_and_b32 v21, 0xffff0000, v9
        s_branch .Lread14_11
.Lexact14_11:
        global_load_dwordx4 v[18:21], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread14_11:
        // rank 12 of 14: its slot at slots + 12 stride
        s_mul_i32 s14, s9, 12
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact14_12
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v22, 16, v8
        v_and_b32 v23, 0xffff0000, v8
        v_lshlrev_b32 v24, 16, v9
        v_and_b32 v25, 0xffff0000, v9
        s_branch .Lread14_12
.Lexact14_12:
        global_load_dwordx4 v[22:25], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread14_12:
        v_add_f32 v18, v18, v22
        v_add_f32 v19, v19, v23
        v_add_f32 v20, v20, v24
        v_add_f32 v21, v21, v25
        // rank 13 of 14: its slot at slots + 13 stride
        s_mul_i32 s14, s9, 13
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact14_13
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v22, 16, v8
        v_and_b32 v23, 0xffff0000, v8
        v_lshlrev_b32 v24, 16, v9
        v_and_b32 v25, 0xffff0000, v9
        s_branch .Lread14_13
.Lexact14_13:
        global_load_dwordx4 v[22:25], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread14_13:
        v_add_f32 v18, v18, v22
        v_add_f32 v19, v19, v23
        v_add_f32 v20, v20, v24
        v_add_f32 v21, v21, v25
        v_add_f32 v14, v14, v18
        v_add_f32 v15, v15, v19
        v_add_f32 v16, v16, v20
        v_add_f32 v17, v17, v21
        v_add_f32 v10, v10, v14
        v_add_f32 v11, v11, v15
        v_add_f32 v12, v12, v16
        v_add_f32 v13, v13, v17
        global_store_dwordx4 v2, v[10:13], s[4:5]
        s_branch .Ldone
.Lranks15:
        // rank 0 of 15: its slot at slots + 0 stride
        s_mul_i32 s14, s9, 0
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact15_0
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v10, 16, v8
        v_and_b32 v11, 0xffff0000, v8
        v_lshlrev_b32 v12, 16, v9
        v_and_b32 v13, 0xffff0000, v9
        s_branch .Lread15_0
.Lexact15_0:
        global_load_dwordx4 v[10:13], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread15_0:
        // rank 1 of 15: its slot at slots + 1 stride
        s_mul_i32 s14, s9, 1
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact15_1
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v14, 16, v8
        v_and_b32 v15, 0xffff0000, v8
        v_lshlrev_b32 v16, 16, v9
        v_and_b32 v17, 0xffff0000, v9
        s_branch .Lread15_1
.Lexact15_1:
        global_load_dwordx4 v[14:17], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread15_1:
        v_add_f32 v10, v10, v14
        v_add_f32 v11, v11, v15
        v_add_f32 v12, v12, v16
        v_add_f32 v13, v13, v17
        // rank 2 of 15: its slot at slots + 2 stride
        s_mul_i32 s14, s9, 2
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact15_2
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v14, 16, v8
        v_and_b32 v15, 0xffff0000, v8
        v_lshlrev_b32 v16, 16, v9
        v_and_b32 v17, 0xffff0000, v9
        s_branch .Lread15_2
.Lexact15_2:
        global_load_dwordx4 v[14:17], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread15_2:
        // rank 3 of 15: its slot at slots + 3 stride
        s_mul_i32 s14, s9, 3
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact15_3
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v18, 16, v8
        v_and_b32 v19, 0xffff0000, v8
        v_lshlrev_b32 v20, 16, v9
        v_and_b32 v21, 0xffff0000, v9
        s_branch .Lread15_3
.Lexact15_3:
        global_load_dwordx4 v[18:21], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread15_3:
        v_add_f32 v14, v14, v18
        v_add_f32 v15, v15, v19
        v_add_f32 v16, v16, v20
        v_add_f32 v17, v17, v21
        v_add_f32 v10, v10, v14
        v_add_f32 v11, v11, v15
        v_add_f32 v12, v12, v16
        v_add_f32 v13, v13, v17
        // rank 4 of 15: its slot at slots + 4 stride
        s_mul_i32 s14, s9, 4
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact15_4
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v14, 16, v8
        v_and_b32 v15, 0xffff0000, v8
        v_lshlrev_b32 v16, 16, v9
        v_and_b32 v17, 0xffff0000, v9
        s_branch .Lread15_4
.Lexact15_4:
        global_load_dwordx4 v[14:17], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread15_4:
        // rank 5 of 15: its slot at slots + 5 stride
        s_mul_i32 s14, s9, 5
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact15_5
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v18, 16, v8
        v_and_b32 v19, 0xffff0000, v8
        v_lshlrev_b32 v20, 16, v9
        v_and_b32 v21, 0xffff0000, v9
        s_branch .Lread15_5
.Lexact15_5:
        global_load_dwordx4 v[18:21], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread15_5:
        v_add_f32 v14, v14, v18
        v_add_f32 v15, v15, v19
        v_add_f32 v16, v16, v20
        v_add_f32 v17, v17, v21
        // rank 6 of 15: its slot at slots + 6 stride
        s_mul_i32 s14, s9, 6
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact15_6
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v18, 16, v8
        v_and_b32 v19, 0xffff0000, v8
        v_lshlrev_b32 v20, 16, v9
        v_and_b32 v21, 0xffff0000, v9
        s_branch .Lread15_6
.Lexact15_6:
        global_load_dwordx4 v[18:21], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread15_6:
        // rank 7 of 15: its slot at slots + 7 stride
        s_mul_i32 s14, s9, 7
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact15_7
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v22, 16, v8
        v_and_b32 v23, 0xffff0000, v8
        v_lshlrev_b32 v24, 16, v9
        v_and_b32 v25, 0xffff0000, v9
        s_branch .Lread15_7
.Lexact15_7:
        global_load_dwordx4 v[22:25], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread15_7:
        v_add_f32 v18, v18, v22
        v_add_f32 v19, v19, v23
        v_add_f32 v20, v20, v24
        v_add_f32 v21, v21, v25
        v_add_f32 v14, v14, v18
        v_add_f32 v15, v15, v19
        v_add_f32 v16, v16, v20
        v_add_f32 v17, v17, v21
        v_add_f32 v10, v10, v14
        v_add_f32 v11, v11, v15
        v_add_f32 v12, v12, v16
        v_add_f32 v13, v13, v17
        // rank 8 of 15: its slot at slots + 8 stride
        s_mul_i32 s14, s9, 8
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact15_8
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v14, 16, v8
        v_and_b32 v15, 0xffff0000, v8
        v_lshlrev_b32 v16, 16, v9
        v_and_b32 v17, 0xffff0000, v9
        s_branch .Lread15_8
.Lexact15_8:
        global_load_dwordx4 v[14:17], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread15_8:
        // rank 9 of 15: its slot at slots + 9 stride
        s_mul_i32 s14, s9, 9
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact15_9
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v18, 16, v8
        v_and_b32 v19, 0xffff0000, v8
        v_lshlrev_b32 v20, 16, v9
        v_and_b32 v21, 0xffff0000, v9
        s_branch .Lread15_9
.Lexact15_9:
        global_load_dwordx4 v[18:21], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread15_9:
        v_add_f32 v14, v14, v18
        v_add_f32 v15, v15, v19
        v_add_f32 v16, v16, v20
        v_add_f32 v17, v17, v21
        // rank 10 of 15: its slot at slots + 10 stride
        s_mul_i32 s14, s9, 10
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact15_10
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v18, 16, v8
        v_and_b32 v19, 0xffff0000, v8
        v_lshlrev_b32 v20, 16, v9
        v_and_b32 v21, 0xffff0000, v9
        s_branch .Lread15_10
.Lexact15_10:
        global_load_dwordx4 v[18:21], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread15_10:
        // rank 11 of 15: its slot at slots + 11 stride
        s_mul_i32 s14, s9, 11
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact15_11
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v22, 16, v8
        v_and_b32 v23, 0xffff0000, v8
        v_lshlrev_b32 v24, 16, v9
        v_and_b32 v25, 0xffff0000, v9
        s_branch .Lread15_11
.Lexact15_11:
        global_load_dwordx4 v[22:25], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread15_11:
        v_add_f32 v18, v18, v22
        v_add_f32 v19, v19, v23
        v_add_f32 v20, v20, v24
        v_add_f32 v21, v21, v25
        v_add_f32 v14, v14, v18
        v_add_f32 v15, v15, v19
        v_add_f32 v16, v16, v20
        v_add_f32 v17, v17, v21
        // rank 12 of 15: its slot at slots + 12 stride
        s_mul_i32 s14, s9, 12
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact15_12
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v18, 16, v8
        v_and_b32 v19, 0xffff0000, v8
        v_lshlrev_b32 v20, 16, v9
        v_and_b32 v21, 0xffff0000, v9
        s_branch .Lread15_12
.Lexact15_12:
        global_load_dwordx4 v[18:21], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread15_12:
        // rank 13 of 15: its slot at slots + 13 stride
        s_mul_i32 s14, s9, 13
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact15_13
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v22, 16, v8
        v_and_b32 v23, 0xffff0000, v8
        v_lshlrev_b32 v24, 16, v9
        v_and_b32 v25, 0xffff0000, v9
        s_branch .Lread15_13
.Lexact15_13:
        global_load_dwordx4 v[22:25], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread15_13:
        v_add_f32 v18, v18, v22
        v_add_f32 v19, v19, v23
        v_add_f32 v20, v20, v24
        v_add_f32 v21, v21, v25
        // rank 14 of 15: its slot at slots + 14 stride
        s_mul_i32 s14, s9, 14
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact15_14
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v22, 16, v8
        v_and_b32 v23, 0xffff0000, v8
        v_lshlrev_b32 v24, 16, v9
        v_and_b32 v25, 0xffff0000, v9
        s_branch .Lread15_14
.Lexact15_14:
        global_load_dwordx4 v[22:25], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread15_14:
        v_add_f32 v18, v18, v22
        v_add_f32 v19, v19, v23
        v_add_f32 v20, v20, v24
        v_add_f32 v21, v21, v25
        v_add_f32 v14, v14, v18
        v_add_f32 v15, v15, v19
        v_add_f32 v16, v16, v20
        v_add_f32 v17, v17, v21
        v_add_f32 v10, v10, v14
        v_add_f32 v11, v11, v15
        v_add_f32 v12, v12, v16
        v_add_f32 v13, v13, v17
        global_store_dwordx4 v2, v[10:13], s[4:5]
        s_branch .Ldone
.Lranks16:
        // rank 0 of 16: its slot at slots + 0 stride
        s_mul_i32 s14, s9, 0
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact16_0
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v10, 16, v8
        v_and_b32 v11, 0xffff0000, v8
        v_lshlrev_b32 v12, 16, v9
        v_and_b32 v13, 0xffff0000, v9
        s_branch .Lread16_0
.Lexact16_0:
        global_load_dwordx4 v[10:13], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread16_0:
        // rank 1 of 16: its slot at slots + 1 stride
        s_mul_i32 s14, s9, 1
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact16_1
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v14, 16, v8
        v_and_b32 v15, 0xffff0000, v8
        v_lshlrev_b32 v16, 16, v9
        v_and_b32 v17, 0xffff0000, v9
        s_branch .Lread16_1
.Lexact16_1:
        global_load_dwordx4 v[14:17], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread16_1:
        v_add_f32 v10, v10, v14
        v_add_f32 v11, v11, v15
        v_add_f32 v12, v12, v16
        v_add_f32 v13, v13, v17
        // rank 2 of 16: its slot at slots + 2 stride
        s_mul_i32 s14, s9, 2
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact16_2
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v14, 16, v8
        v_and_b32 v15, 0xffff0000, v8
        v_lshlrev_b32 v16, 16, v9
        v_and_b32 v17, 0xffff0000, v9
        s_branch .Lread16_2
.Lexact16_2:
        global_load_dwordx4 v[14:17], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread16_2:
        // rank 3 of 16: its slot at slots + 3 stride
        s_mul_i32 s14, s9, 3
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact16_3
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v18, 16, v8
        v_and_b32 v19, 0xffff0000, v8
        v_lshlrev_b32 v20, 16, v9
        v_and_b32 v21, 0xffff0000, v9
        s_branch .Lread16_3
.Lexact16_3:
        global_load_dwordx4 v[18:21], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread16_3:
        v_add_f32 v14, v14, v18
        v_add_f32 v15, v15, v19
        v_add_f32 v16, v16, v20
        v_add_f32 v17, v17, v21
        v_add_f32 v10, v10, v14
        v_add_f32 v11, v11, v15
        v_add_f32 v12, v12, v16
        v_add_f32 v13, v13, v17
        // rank 4 of 16: its slot at slots + 4 stride
        s_mul_i32 s14, s9, 4
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact16_4
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v14, 16, v8
        v_and_b32 v15, 0xffff0000, v8
        v_lshlrev_b32 v16, 16, v9
        v_and_b32 v17, 0xffff0000, v9
        s_branch .Lread16_4
.Lexact16_4:
        global_load_dwordx4 v[14:17], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread16_4:
        // rank 5 of 16: its slot at slots + 5 stride
        s_mul_i32 s14, s9, 5
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact16_5
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v18, 16, v8
        v_and_b32 v19, 0xffff0000, v8
        v_lshlrev_b32 v20, 16, v9
        v_and_b32 v21, 0xffff0000, v9
        s_branch .Lread16_5
.Lexact16_5:
        global_load_dwordx4 v[18:21], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread16_5:
        v_add_f32 v14, v14, v18
        v_add_f32 v15, v15, v19
        v_add_f32 v16, v16, v20
        v_add_f32 v17, v17, v21
        // rank 6 of 16: its slot at slots + 6 stride
        s_mul_i32 s14, s9, 6
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact16_6
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v18, 16, v8
        v_and_b32 v19, 0xffff0000, v8
        v_lshlrev_b32 v20, 16, v9
        v_and_b32 v21, 0xffff0000, v9
        s_branch .Lread16_6
.Lexact16_6:
        global_load_dwordx4 v[18:21], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread16_6:
        // rank 7 of 16: its slot at slots + 7 stride
        s_mul_i32 s14, s9, 7
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact16_7
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v22, 16, v8
        v_and_b32 v23, 0xffff0000, v8
        v_lshlrev_b32 v24, 16, v9
        v_and_b32 v25, 0xffff0000, v9
        s_branch .Lread16_7
.Lexact16_7:
        global_load_dwordx4 v[22:25], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread16_7:
        v_add_f32 v18, v18, v22
        v_add_f32 v19, v19, v23
        v_add_f32 v20, v20, v24
        v_add_f32 v21, v21, v25
        v_add_f32 v14, v14, v18
        v_add_f32 v15, v15, v19
        v_add_f32 v16, v16, v20
        v_add_f32 v17, v17, v21
        v_add_f32 v10, v10, v14
        v_add_f32 v11, v11, v15
        v_add_f32 v12, v12, v16
        v_add_f32 v13, v13, v17
        // rank 8 of 16: its slot at slots + 8 stride
        s_mul_i32 s14, s9, 8
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact16_8
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v14, 16, v8
        v_and_b32 v15, 0xffff0000, v8
        v_lshlrev_b32 v16, 16, v9
        v_and_b32 v17, 0xffff0000, v9
        s_branch .Lread16_8
.Lexact16_8:
        global_load_dwordx4 v[14:17], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread16_8:
        // rank 9 of 16: its slot at slots + 9 stride
        s_mul_i32 s14, s9, 9
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact16_9
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v18, 16, v8
        v_and_b32 v19, 0xffff0000, v8
        v_lshlrev_b32 v20, 16, v9
        v_and_b32 v21, 0xffff0000, v9
        s_branch .Lread16_9
.Lexact16_9:
        global_load_dwordx4 v[18:21], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread16_9:
        v_add_f32 v14, v14, v18
        v_add_f32 v15, v15, v19
        v_add_f32 v16, v16, v20
        v_add_f32 v17, v17, v21
        // rank 10 of 16: its slot at slots + 10 stride
        s_mul_i32 s14, s9, 10
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact16_10
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v18, 16, v8
        v_and_b32 v19, 0xffff0000, v8
        v_lshlrev_b32 v20, 16, v9
        v_and_b32 v21, 0xffff0000, v9
        s_branch .Lread16_10
.Lexact16_10:
        global_load_dwordx4 v[18:21], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread16_10:
        // rank 11 of 16: its slot at slots + 11 stride
        s_mul_i32 s14, s9, 11
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact16_11
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v22, 16, v8
        v_and_b32 v23, 0xffff0000, v8
        v_lshlrev_b32 v24, 16, v9
        v_and_b32 v25, 0xffff0000, v9
        s_branch .Lread16_11
.Lexact16_11:
        global_load_dwordx4 v[22:25], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread16_11:
        v_add_f32 v18, v18, v22
        v_add_f32 v19, v19, v23
        v_add_f32 v20, v20, v24
        v_add_f32 v21, v21, v25
        v_add_f32 v14, v14, v18
        v_add_f32 v15, v15, v19
        v_add_f32 v16, v16, v20
        v_add_f32 v17, v17, v21
        // rank 12 of 16: its slot at slots + 12 stride
        s_mul_i32 s14, s9, 12
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact16_12
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v18, 16, v8
        v_and_b32 v19, 0xffff0000, v8
        v_lshlrev_b32 v20, 16, v9
        v_and_b32 v21, 0xffff0000, v9
        s_branch .Lread16_12
.Lexact16_12:
        global_load_dwordx4 v[18:21], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread16_12:
        // rank 13 of 16: its slot at slots + 13 stride
        s_mul_i32 s14, s9, 13
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact16_13
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v22, 16, v8
        v_and_b32 v23, 0xffff0000, v8
        v_lshlrev_b32 v24, 16, v9
        v_and_b32 v25, 0xffff0000, v9
        s_branch .Lread16_13
.Lexact16_13:
        global_load_dwordx4 v[22:25], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread16_13:
        v_add_f32 v18, v18, v22
        v_add_f32 v19, v19, v23
        v_add_f32 v20, v20, v24
        v_add_f32 v21, v21, v25
        // rank 14 of 16: its slot at slots + 14 stride
        s_mul_i32 s14, s9, 14
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact16_14
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v22, 16, v8
        v_and_b32 v23, 0xffff0000, v8
        v_lshlrev_b32 v24, 16, v9
        v_and_b32 v25, 0xffff0000, v9
        s_branch .Lread16_14
.Lexact16_14:
        global_load_dwordx4 v[22:25], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread16_14:
        // rank 15 of 16: its slot at slots + 15 stride
        s_mul_i32 s14, s9, 15
        s_add_u32 s14, s6, s14
        s_addc_u32 s15, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Lexact16_15
        global_load_dwordx2 v[8:9], v3, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v26, 16, v8
        v_and_b32 v27, 0xffff0000, v8
        v_lshlrev_b32 v28, 16, v9
        v_and_b32 v29, 0xffff0000, v9
        s_branch .Lread16_15
.Lexact16_15:
        global_load_dwordx4 v[26:29], v2, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lread16_15:
        v_add_f32 v22, v22, v26
        v_add_f32 v23, v23, v27
        v_add_f32 v24, v24, v28
        v_add_f32 v25, v25, v29
        v_add_f32 v18, v18, v22
        v_add_f32 v19, v19, v23
        v_add_f32 v20, v20, v24
        v_add_f32 v21, v21, v25
        v_add_f32 v14, v14, v18
        v_add_f32 v15, v15, v19
        v_add_f32 v16, v16, v20
        v_add_f32 v17, v17, v21
        v_add_f32 v10, v10, v14
        v_add_f32 v11, v11, v15
        v_add_f32 v12, v12, v16
        v_add_f32 v13, v13, v17
        global_store_dwordx4 v2, v[10:13], s[4:5]
        s_branch .Ldone
.Ldone:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_endpgm
