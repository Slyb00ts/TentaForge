// =============================================================================
// File: moe_route_partials_e256_gfx1201_v1.s
// Description: Project-owned gfx1201 partials of the qwen4exp router (ADR-0068), one workgroup a row and pass of thirty-two experts: each lane's sixteen interleaved terms of ADR-0066's product from +0 in ascending order, each term a separate f32 multiply, stored for the router to fold.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj moe_route_partials_e256_gfx1201_v1.s
// =============================================================================

        .text
        // s[4:5] partials out, s[6:7] hidden rows, s[8:9] router, s10 n
        s_load_dwordx4 s[4:7], s[0:1], 0x0
        s_load_dwordx4 s[8:11], s[0:1], 0x10
        s_wait_kmcnt 0x0
        // s16 = the row, s24 = the pass
        s_mul_hi_u32 s16, ttmp9, 0x1c71c71d
        s_lshr_b32 s16, s16, 0
        s_mul_i32 s24, s16, 9
        s_sub_u32 s24, ttmp9, s24
        s_mul_i32 s22, s16, s10
        s_lshl_b32 s22, s22, 2
        s_add_u32 s18, s6, s22
        s_addc_u32 s19, s7, 0
        s_mul_i32 s22, s16, 16448
        s_add_u32 s4, s4, s22
        s_addc_u32 s5, s5, 0
        s_cmp_lg_u32 s24, 0
        s_cbranch_scc1 .Lnot0
        // v1 = the partial l, v2 = the expert of the first half
        v_and_b32 v1, 15, v0
        v_lshrrev_b32 v2, 4, v0
        // experts 0..32: lane (i, l) sums t_j = Wr[i][j] * h[j] for j = l, l + 16, ...
        v_add_nc_u32 v3, 0, v2
        v_mul_lo_u32 v4, v3, s10
        v_add_nc_u32 v4, v4, v1
        v_lshlrev_b32 v4, 2, v4
        v_lshlrev_b32 v5, 2, v1
        v_mov_b32 v6, 0
        s_mov_b32 s20, 0
.Lterms0:
        global_load_dword v24, v4, s[8:9] offset:0
        global_load_dword v25, v4, s[8:9] offset:64
        global_load_dword v26, v4, s[8:9] offset:128
        global_load_dword v27, v4, s[8:9] offset:192
        global_load_dword v28, v4, s[8:9] offset:256
        global_load_dword v29, v4, s[8:9] offset:320
        global_load_dword v30, v4, s[8:9] offset:384
        global_load_dword v31, v4, s[8:9] offset:448
        global_load_dword v32, v4, s[8:9] offset:512
        global_load_dword v33, v4, s[8:9] offset:576
        global_load_dword v34, v4, s[8:9] offset:640
        global_load_dword v35, v4, s[8:9] offset:704
        global_load_dword v36, v4, s[8:9] offset:768
        global_load_dword v37, v4, s[8:9] offset:832
        global_load_dword v38, v4, s[8:9] offset:896
        global_load_dword v39, v4, s[8:9] offset:960
        global_load_dword v40, v5, s[18:19] offset:0
        global_load_dword v41, v5, s[18:19] offset:64
        global_load_dword v42, v5, s[18:19] offset:128
        global_load_dword v43, v5, s[18:19] offset:192
        global_load_dword v44, v5, s[18:19] offset:256
        global_load_dword v45, v5, s[18:19] offset:320
        global_load_dword v46, v5, s[18:19] offset:384
        global_load_dword v47, v5, s[18:19] offset:448
        global_load_dword v48, v5, s[18:19] offset:512
        global_load_dword v49, v5, s[18:19] offset:576
        global_load_dword v50, v5, s[18:19] offset:640
        global_load_dword v51, v5, s[18:19] offset:704
        global_load_dword v52, v5, s[18:19] offset:768
        global_load_dword v53, v5, s[18:19] offset:832
        global_load_dword v54, v5, s[18:19] offset:896
        global_load_dword v55, v5, s[18:19] offset:960
        s_wait_loadcnt 0x0
        // each term rounded on its own, then added: never fused
        v_mul_f32 v24, v24, v40
        v_add_f32 v6, v6, v24
        v_mul_f32 v25, v25, v41
        v_add_f32 v6, v6, v25
        v_mul_f32 v26, v26, v42
        v_add_f32 v6, v6, v26
        v_mul_f32 v27, v27, v43
        v_add_f32 v6, v6, v27
        v_mul_f32 v28, v28, v44
        v_add_f32 v6, v6, v28
        v_mul_f32 v29, v29, v45
        v_add_f32 v6, v6, v29
        v_mul_f32 v30, v30, v46
        v_add_f32 v6, v6, v30
        v_mul_f32 v31, v31, v47
        v_add_f32 v6, v6, v31
        v_mul_f32 v32, v32, v48
        v_add_f32 v6, v6, v32
        v_mul_f32 v33, v33, v49
        v_add_f32 v6, v6, v33
        v_mul_f32 v34, v34, v50
        v_add_f32 v6, v6, v34
        v_mul_f32 v35, v35, v51
        v_add_f32 v6, v6, v35
        v_mul_f32 v36, v36, v52
        v_add_f32 v6, v6, v36
        v_mul_f32 v37, v37, v53
        v_add_f32 v6, v6, v37
        v_mul_f32 v38, v38, v54
        v_add_f32 v6, v6, v38
        v_mul_f32 v39, v39, v55
        v_add_f32 v6, v6, v39
        v_add_nc_u32 v4, 0x400, v4
        v_add_nc_u32 v5, 0x400, v5
        s_add_u32 s20, s20, 256
        s_cmp_lt_u32 s20, s10
        s_cbranch_scc1 .Lterms0
        v_lshlrev_b32 v7, 4, v3
        v_add_nc_u32 v7, v7, v1
        v_lshlrev_b32 v7, 2, v7
        global_store_dword v7, v6, s[4:5]
        s_endpgm
.Lnot0:
        s_cmp_lg_u32 s24, 1
        s_cbranch_scc1 .Lnot1
        // v1 = the partial l, v2 = the expert of the first half
        v_and_b32 v1, 15, v0
        v_lshrrev_b32 v2, 4, v0
        // experts 32..64: lane (i, l) sums t_j = Wr[i][j] * h[j] for j = l, l + 16, ...
        v_add_nc_u32 v3, 32, v2
        v_mul_lo_u32 v4, v3, s10
        v_add_nc_u32 v4, v4, v1
        v_lshlrev_b32 v4, 2, v4
        v_lshlrev_b32 v5, 2, v1
        v_mov_b32 v6, 0
        s_mov_b32 s20, 0
.Lterms1:
        global_load_dword v24, v4, s[8:9] offset:0
        global_load_dword v25, v4, s[8:9] offset:64
        global_load_dword v26, v4, s[8:9] offset:128
        global_load_dword v27, v4, s[8:9] offset:192
        global_load_dword v28, v4, s[8:9] offset:256
        global_load_dword v29, v4, s[8:9] offset:320
        global_load_dword v30, v4, s[8:9] offset:384
        global_load_dword v31, v4, s[8:9] offset:448
        global_load_dword v32, v4, s[8:9] offset:512
        global_load_dword v33, v4, s[8:9] offset:576
        global_load_dword v34, v4, s[8:9] offset:640
        global_load_dword v35, v4, s[8:9] offset:704
        global_load_dword v36, v4, s[8:9] offset:768
        global_load_dword v37, v4, s[8:9] offset:832
        global_load_dword v38, v4, s[8:9] offset:896
        global_load_dword v39, v4, s[8:9] offset:960
        global_load_dword v40, v5, s[18:19] offset:0
        global_load_dword v41, v5, s[18:19] offset:64
        global_load_dword v42, v5, s[18:19] offset:128
        global_load_dword v43, v5, s[18:19] offset:192
        global_load_dword v44, v5, s[18:19] offset:256
        global_load_dword v45, v5, s[18:19] offset:320
        global_load_dword v46, v5, s[18:19] offset:384
        global_load_dword v47, v5, s[18:19] offset:448
        global_load_dword v48, v5, s[18:19] offset:512
        global_load_dword v49, v5, s[18:19] offset:576
        global_load_dword v50, v5, s[18:19] offset:640
        global_load_dword v51, v5, s[18:19] offset:704
        global_load_dword v52, v5, s[18:19] offset:768
        global_load_dword v53, v5, s[18:19] offset:832
        global_load_dword v54, v5, s[18:19] offset:896
        global_load_dword v55, v5, s[18:19] offset:960
        s_wait_loadcnt 0x0
        // each term rounded on its own, then added: never fused
        v_mul_f32 v24, v24, v40
        v_add_f32 v6, v6, v24
        v_mul_f32 v25, v25, v41
        v_add_f32 v6, v6, v25
        v_mul_f32 v26, v26, v42
        v_add_f32 v6, v6, v26
        v_mul_f32 v27, v27, v43
        v_add_f32 v6, v6, v27
        v_mul_f32 v28, v28, v44
        v_add_f32 v6, v6, v28
        v_mul_f32 v29, v29, v45
        v_add_f32 v6, v6, v29
        v_mul_f32 v30, v30, v46
        v_add_f32 v6, v6, v30
        v_mul_f32 v31, v31, v47
        v_add_f32 v6, v6, v31
        v_mul_f32 v32, v32, v48
        v_add_f32 v6, v6, v32
        v_mul_f32 v33, v33, v49
        v_add_f32 v6, v6, v33
        v_mul_f32 v34, v34, v50
        v_add_f32 v6, v6, v34
        v_mul_f32 v35, v35, v51
        v_add_f32 v6, v6, v35
        v_mul_f32 v36, v36, v52
        v_add_f32 v6, v6, v36
        v_mul_f32 v37, v37, v53
        v_add_f32 v6, v6, v37
        v_mul_f32 v38, v38, v54
        v_add_f32 v6, v6, v38
        v_mul_f32 v39, v39, v55
        v_add_f32 v6, v6, v39
        v_add_nc_u32 v4, 0x400, v4
        v_add_nc_u32 v5, 0x400, v5
        s_add_u32 s20, s20, 256
        s_cmp_lt_u32 s20, s10
        s_cbranch_scc1 .Lterms1
        v_lshlrev_b32 v7, 4, v3
        v_add_nc_u32 v7, v7, v1
        v_lshlrev_b32 v7, 2, v7
        global_store_dword v7, v6, s[4:5]
        s_endpgm
.Lnot1:
        s_cmp_lg_u32 s24, 2
        s_cbranch_scc1 .Lnot2
        // v1 = the partial l, v2 = the expert of the first half
        v_and_b32 v1, 15, v0
        v_lshrrev_b32 v2, 4, v0
        // experts 64..96: lane (i, l) sums t_j = Wr[i][j] * h[j] for j = l, l + 16, ...
        v_add_nc_u32 v3, 64, v2
        v_mul_lo_u32 v4, v3, s10
        v_add_nc_u32 v4, v4, v1
        v_lshlrev_b32 v4, 2, v4
        v_lshlrev_b32 v5, 2, v1
        v_mov_b32 v6, 0
        s_mov_b32 s20, 0
.Lterms2:
        global_load_dword v24, v4, s[8:9] offset:0
        global_load_dword v25, v4, s[8:9] offset:64
        global_load_dword v26, v4, s[8:9] offset:128
        global_load_dword v27, v4, s[8:9] offset:192
        global_load_dword v28, v4, s[8:9] offset:256
        global_load_dword v29, v4, s[8:9] offset:320
        global_load_dword v30, v4, s[8:9] offset:384
        global_load_dword v31, v4, s[8:9] offset:448
        global_load_dword v32, v4, s[8:9] offset:512
        global_load_dword v33, v4, s[8:9] offset:576
        global_load_dword v34, v4, s[8:9] offset:640
        global_load_dword v35, v4, s[8:9] offset:704
        global_load_dword v36, v4, s[8:9] offset:768
        global_load_dword v37, v4, s[8:9] offset:832
        global_load_dword v38, v4, s[8:9] offset:896
        global_load_dword v39, v4, s[8:9] offset:960
        global_load_dword v40, v5, s[18:19] offset:0
        global_load_dword v41, v5, s[18:19] offset:64
        global_load_dword v42, v5, s[18:19] offset:128
        global_load_dword v43, v5, s[18:19] offset:192
        global_load_dword v44, v5, s[18:19] offset:256
        global_load_dword v45, v5, s[18:19] offset:320
        global_load_dword v46, v5, s[18:19] offset:384
        global_load_dword v47, v5, s[18:19] offset:448
        global_load_dword v48, v5, s[18:19] offset:512
        global_load_dword v49, v5, s[18:19] offset:576
        global_load_dword v50, v5, s[18:19] offset:640
        global_load_dword v51, v5, s[18:19] offset:704
        global_load_dword v52, v5, s[18:19] offset:768
        global_load_dword v53, v5, s[18:19] offset:832
        global_load_dword v54, v5, s[18:19] offset:896
        global_load_dword v55, v5, s[18:19] offset:960
        s_wait_loadcnt 0x0
        // each term rounded on its own, then added: never fused
        v_mul_f32 v24, v24, v40
        v_add_f32 v6, v6, v24
        v_mul_f32 v25, v25, v41
        v_add_f32 v6, v6, v25
        v_mul_f32 v26, v26, v42
        v_add_f32 v6, v6, v26
        v_mul_f32 v27, v27, v43
        v_add_f32 v6, v6, v27
        v_mul_f32 v28, v28, v44
        v_add_f32 v6, v6, v28
        v_mul_f32 v29, v29, v45
        v_add_f32 v6, v6, v29
        v_mul_f32 v30, v30, v46
        v_add_f32 v6, v6, v30
        v_mul_f32 v31, v31, v47
        v_add_f32 v6, v6, v31
        v_mul_f32 v32, v32, v48
        v_add_f32 v6, v6, v32
        v_mul_f32 v33, v33, v49
        v_add_f32 v6, v6, v33
        v_mul_f32 v34, v34, v50
        v_add_f32 v6, v6, v34
        v_mul_f32 v35, v35, v51
        v_add_f32 v6, v6, v35
        v_mul_f32 v36, v36, v52
        v_add_f32 v6, v6, v36
        v_mul_f32 v37, v37, v53
        v_add_f32 v6, v6, v37
        v_mul_f32 v38, v38, v54
        v_add_f32 v6, v6, v38
        v_mul_f32 v39, v39, v55
        v_add_f32 v6, v6, v39
        v_add_nc_u32 v4, 0x400, v4
        v_add_nc_u32 v5, 0x400, v5
        s_add_u32 s20, s20, 256
        s_cmp_lt_u32 s20, s10
        s_cbranch_scc1 .Lterms2
        v_lshlrev_b32 v7, 4, v3
        v_add_nc_u32 v7, v7, v1
        v_lshlrev_b32 v7, 2, v7
        global_store_dword v7, v6, s[4:5]
        s_endpgm
.Lnot2:
        s_cmp_lg_u32 s24, 3
        s_cbranch_scc1 .Lnot3
        // v1 = the partial l, v2 = the expert of the first half
        v_and_b32 v1, 15, v0
        v_lshrrev_b32 v2, 4, v0
        // experts 96..128: lane (i, l) sums t_j = Wr[i][j] * h[j] for j = l, l + 16, ...
        v_add_nc_u32 v3, 96, v2
        v_mul_lo_u32 v4, v3, s10
        v_add_nc_u32 v4, v4, v1
        v_lshlrev_b32 v4, 2, v4
        v_lshlrev_b32 v5, 2, v1
        v_mov_b32 v6, 0
        s_mov_b32 s20, 0
.Lterms3:
        global_load_dword v24, v4, s[8:9] offset:0
        global_load_dword v25, v4, s[8:9] offset:64
        global_load_dword v26, v4, s[8:9] offset:128
        global_load_dword v27, v4, s[8:9] offset:192
        global_load_dword v28, v4, s[8:9] offset:256
        global_load_dword v29, v4, s[8:9] offset:320
        global_load_dword v30, v4, s[8:9] offset:384
        global_load_dword v31, v4, s[8:9] offset:448
        global_load_dword v32, v4, s[8:9] offset:512
        global_load_dword v33, v4, s[8:9] offset:576
        global_load_dword v34, v4, s[8:9] offset:640
        global_load_dword v35, v4, s[8:9] offset:704
        global_load_dword v36, v4, s[8:9] offset:768
        global_load_dword v37, v4, s[8:9] offset:832
        global_load_dword v38, v4, s[8:9] offset:896
        global_load_dword v39, v4, s[8:9] offset:960
        global_load_dword v40, v5, s[18:19] offset:0
        global_load_dword v41, v5, s[18:19] offset:64
        global_load_dword v42, v5, s[18:19] offset:128
        global_load_dword v43, v5, s[18:19] offset:192
        global_load_dword v44, v5, s[18:19] offset:256
        global_load_dword v45, v5, s[18:19] offset:320
        global_load_dword v46, v5, s[18:19] offset:384
        global_load_dword v47, v5, s[18:19] offset:448
        global_load_dword v48, v5, s[18:19] offset:512
        global_load_dword v49, v5, s[18:19] offset:576
        global_load_dword v50, v5, s[18:19] offset:640
        global_load_dword v51, v5, s[18:19] offset:704
        global_load_dword v52, v5, s[18:19] offset:768
        global_load_dword v53, v5, s[18:19] offset:832
        global_load_dword v54, v5, s[18:19] offset:896
        global_load_dword v55, v5, s[18:19] offset:960
        s_wait_loadcnt 0x0
        // each term rounded on its own, then added: never fused
        v_mul_f32 v24, v24, v40
        v_add_f32 v6, v6, v24
        v_mul_f32 v25, v25, v41
        v_add_f32 v6, v6, v25
        v_mul_f32 v26, v26, v42
        v_add_f32 v6, v6, v26
        v_mul_f32 v27, v27, v43
        v_add_f32 v6, v6, v27
        v_mul_f32 v28, v28, v44
        v_add_f32 v6, v6, v28
        v_mul_f32 v29, v29, v45
        v_add_f32 v6, v6, v29
        v_mul_f32 v30, v30, v46
        v_add_f32 v6, v6, v30
        v_mul_f32 v31, v31, v47
        v_add_f32 v6, v6, v31
        v_mul_f32 v32, v32, v48
        v_add_f32 v6, v6, v32
        v_mul_f32 v33, v33, v49
        v_add_f32 v6, v6, v33
        v_mul_f32 v34, v34, v50
        v_add_f32 v6, v6, v34
        v_mul_f32 v35, v35, v51
        v_add_f32 v6, v6, v35
        v_mul_f32 v36, v36, v52
        v_add_f32 v6, v6, v36
        v_mul_f32 v37, v37, v53
        v_add_f32 v6, v6, v37
        v_mul_f32 v38, v38, v54
        v_add_f32 v6, v6, v38
        v_mul_f32 v39, v39, v55
        v_add_f32 v6, v6, v39
        v_add_nc_u32 v4, 0x400, v4
        v_add_nc_u32 v5, 0x400, v5
        s_add_u32 s20, s20, 256
        s_cmp_lt_u32 s20, s10
        s_cbranch_scc1 .Lterms3
        v_lshlrev_b32 v7, 4, v3
        v_add_nc_u32 v7, v7, v1
        v_lshlrev_b32 v7, 2, v7
        global_store_dword v7, v6, s[4:5]
        s_endpgm
.Lnot3:
        s_cmp_lg_u32 s24, 4
        s_cbranch_scc1 .Lnot4
        // v1 = the partial l, v2 = the expert of the first half
        v_and_b32 v1, 15, v0
        v_lshrrev_b32 v2, 4, v0
        // experts 128..160: lane (i, l) sums t_j = Wr[i][j] * h[j] for j = l, l + 16, ...
        v_add_nc_u32 v3, 128, v2
        v_mul_lo_u32 v4, v3, s10
        v_add_nc_u32 v4, v4, v1
        v_lshlrev_b32 v4, 2, v4
        v_lshlrev_b32 v5, 2, v1
        v_mov_b32 v6, 0
        s_mov_b32 s20, 0
.Lterms4:
        global_load_dword v24, v4, s[8:9] offset:0
        global_load_dword v25, v4, s[8:9] offset:64
        global_load_dword v26, v4, s[8:9] offset:128
        global_load_dword v27, v4, s[8:9] offset:192
        global_load_dword v28, v4, s[8:9] offset:256
        global_load_dword v29, v4, s[8:9] offset:320
        global_load_dword v30, v4, s[8:9] offset:384
        global_load_dword v31, v4, s[8:9] offset:448
        global_load_dword v32, v4, s[8:9] offset:512
        global_load_dword v33, v4, s[8:9] offset:576
        global_load_dword v34, v4, s[8:9] offset:640
        global_load_dword v35, v4, s[8:9] offset:704
        global_load_dword v36, v4, s[8:9] offset:768
        global_load_dword v37, v4, s[8:9] offset:832
        global_load_dword v38, v4, s[8:9] offset:896
        global_load_dword v39, v4, s[8:9] offset:960
        global_load_dword v40, v5, s[18:19] offset:0
        global_load_dword v41, v5, s[18:19] offset:64
        global_load_dword v42, v5, s[18:19] offset:128
        global_load_dword v43, v5, s[18:19] offset:192
        global_load_dword v44, v5, s[18:19] offset:256
        global_load_dword v45, v5, s[18:19] offset:320
        global_load_dword v46, v5, s[18:19] offset:384
        global_load_dword v47, v5, s[18:19] offset:448
        global_load_dword v48, v5, s[18:19] offset:512
        global_load_dword v49, v5, s[18:19] offset:576
        global_load_dword v50, v5, s[18:19] offset:640
        global_load_dword v51, v5, s[18:19] offset:704
        global_load_dword v52, v5, s[18:19] offset:768
        global_load_dword v53, v5, s[18:19] offset:832
        global_load_dword v54, v5, s[18:19] offset:896
        global_load_dword v55, v5, s[18:19] offset:960
        s_wait_loadcnt 0x0
        // each term rounded on its own, then added: never fused
        v_mul_f32 v24, v24, v40
        v_add_f32 v6, v6, v24
        v_mul_f32 v25, v25, v41
        v_add_f32 v6, v6, v25
        v_mul_f32 v26, v26, v42
        v_add_f32 v6, v6, v26
        v_mul_f32 v27, v27, v43
        v_add_f32 v6, v6, v27
        v_mul_f32 v28, v28, v44
        v_add_f32 v6, v6, v28
        v_mul_f32 v29, v29, v45
        v_add_f32 v6, v6, v29
        v_mul_f32 v30, v30, v46
        v_add_f32 v6, v6, v30
        v_mul_f32 v31, v31, v47
        v_add_f32 v6, v6, v31
        v_mul_f32 v32, v32, v48
        v_add_f32 v6, v6, v32
        v_mul_f32 v33, v33, v49
        v_add_f32 v6, v6, v33
        v_mul_f32 v34, v34, v50
        v_add_f32 v6, v6, v34
        v_mul_f32 v35, v35, v51
        v_add_f32 v6, v6, v35
        v_mul_f32 v36, v36, v52
        v_add_f32 v6, v6, v36
        v_mul_f32 v37, v37, v53
        v_add_f32 v6, v6, v37
        v_mul_f32 v38, v38, v54
        v_add_f32 v6, v6, v38
        v_mul_f32 v39, v39, v55
        v_add_f32 v6, v6, v39
        v_add_nc_u32 v4, 0x400, v4
        v_add_nc_u32 v5, 0x400, v5
        s_add_u32 s20, s20, 256
        s_cmp_lt_u32 s20, s10
        s_cbranch_scc1 .Lterms4
        v_lshlrev_b32 v7, 4, v3
        v_add_nc_u32 v7, v7, v1
        v_lshlrev_b32 v7, 2, v7
        global_store_dword v7, v6, s[4:5]
        s_endpgm
.Lnot4:
        s_cmp_lg_u32 s24, 5
        s_cbranch_scc1 .Lnot5
        // v1 = the partial l, v2 = the expert of the first half
        v_and_b32 v1, 15, v0
        v_lshrrev_b32 v2, 4, v0
        // experts 160..192: lane (i, l) sums t_j = Wr[i][j] * h[j] for j = l, l + 16, ...
        v_add_nc_u32 v3, 160, v2
        v_mul_lo_u32 v4, v3, s10
        v_add_nc_u32 v4, v4, v1
        v_lshlrev_b32 v4, 2, v4
        v_lshlrev_b32 v5, 2, v1
        v_mov_b32 v6, 0
        s_mov_b32 s20, 0
.Lterms5:
        global_load_dword v24, v4, s[8:9] offset:0
        global_load_dword v25, v4, s[8:9] offset:64
        global_load_dword v26, v4, s[8:9] offset:128
        global_load_dword v27, v4, s[8:9] offset:192
        global_load_dword v28, v4, s[8:9] offset:256
        global_load_dword v29, v4, s[8:9] offset:320
        global_load_dword v30, v4, s[8:9] offset:384
        global_load_dword v31, v4, s[8:9] offset:448
        global_load_dword v32, v4, s[8:9] offset:512
        global_load_dword v33, v4, s[8:9] offset:576
        global_load_dword v34, v4, s[8:9] offset:640
        global_load_dword v35, v4, s[8:9] offset:704
        global_load_dword v36, v4, s[8:9] offset:768
        global_load_dword v37, v4, s[8:9] offset:832
        global_load_dword v38, v4, s[8:9] offset:896
        global_load_dword v39, v4, s[8:9] offset:960
        global_load_dword v40, v5, s[18:19] offset:0
        global_load_dword v41, v5, s[18:19] offset:64
        global_load_dword v42, v5, s[18:19] offset:128
        global_load_dword v43, v5, s[18:19] offset:192
        global_load_dword v44, v5, s[18:19] offset:256
        global_load_dword v45, v5, s[18:19] offset:320
        global_load_dword v46, v5, s[18:19] offset:384
        global_load_dword v47, v5, s[18:19] offset:448
        global_load_dword v48, v5, s[18:19] offset:512
        global_load_dword v49, v5, s[18:19] offset:576
        global_load_dword v50, v5, s[18:19] offset:640
        global_load_dword v51, v5, s[18:19] offset:704
        global_load_dword v52, v5, s[18:19] offset:768
        global_load_dword v53, v5, s[18:19] offset:832
        global_load_dword v54, v5, s[18:19] offset:896
        global_load_dword v55, v5, s[18:19] offset:960
        s_wait_loadcnt 0x0
        // each term rounded on its own, then added: never fused
        v_mul_f32 v24, v24, v40
        v_add_f32 v6, v6, v24
        v_mul_f32 v25, v25, v41
        v_add_f32 v6, v6, v25
        v_mul_f32 v26, v26, v42
        v_add_f32 v6, v6, v26
        v_mul_f32 v27, v27, v43
        v_add_f32 v6, v6, v27
        v_mul_f32 v28, v28, v44
        v_add_f32 v6, v6, v28
        v_mul_f32 v29, v29, v45
        v_add_f32 v6, v6, v29
        v_mul_f32 v30, v30, v46
        v_add_f32 v6, v6, v30
        v_mul_f32 v31, v31, v47
        v_add_f32 v6, v6, v31
        v_mul_f32 v32, v32, v48
        v_add_f32 v6, v6, v32
        v_mul_f32 v33, v33, v49
        v_add_f32 v6, v6, v33
        v_mul_f32 v34, v34, v50
        v_add_f32 v6, v6, v34
        v_mul_f32 v35, v35, v51
        v_add_f32 v6, v6, v35
        v_mul_f32 v36, v36, v52
        v_add_f32 v6, v6, v36
        v_mul_f32 v37, v37, v53
        v_add_f32 v6, v6, v37
        v_mul_f32 v38, v38, v54
        v_add_f32 v6, v6, v38
        v_mul_f32 v39, v39, v55
        v_add_f32 v6, v6, v39
        v_add_nc_u32 v4, 0x400, v4
        v_add_nc_u32 v5, 0x400, v5
        s_add_u32 s20, s20, 256
        s_cmp_lt_u32 s20, s10
        s_cbranch_scc1 .Lterms5
        v_lshlrev_b32 v7, 4, v3
        v_add_nc_u32 v7, v7, v1
        v_lshlrev_b32 v7, 2, v7
        global_store_dword v7, v6, s[4:5]
        s_endpgm
.Lnot5:
        s_cmp_lg_u32 s24, 6
        s_cbranch_scc1 .Lnot6
        // v1 = the partial l, v2 = the expert of the first half
        v_and_b32 v1, 15, v0
        v_lshrrev_b32 v2, 4, v0
        // experts 192..224: lane (i, l) sums t_j = Wr[i][j] * h[j] for j = l, l + 16, ...
        v_add_nc_u32 v3, 192, v2
        v_mul_lo_u32 v4, v3, s10
        v_add_nc_u32 v4, v4, v1
        v_lshlrev_b32 v4, 2, v4
        v_lshlrev_b32 v5, 2, v1
        v_mov_b32 v6, 0
        s_mov_b32 s20, 0
.Lterms6:
        global_load_dword v24, v4, s[8:9] offset:0
        global_load_dword v25, v4, s[8:9] offset:64
        global_load_dword v26, v4, s[8:9] offset:128
        global_load_dword v27, v4, s[8:9] offset:192
        global_load_dword v28, v4, s[8:9] offset:256
        global_load_dword v29, v4, s[8:9] offset:320
        global_load_dword v30, v4, s[8:9] offset:384
        global_load_dword v31, v4, s[8:9] offset:448
        global_load_dword v32, v4, s[8:9] offset:512
        global_load_dword v33, v4, s[8:9] offset:576
        global_load_dword v34, v4, s[8:9] offset:640
        global_load_dword v35, v4, s[8:9] offset:704
        global_load_dword v36, v4, s[8:9] offset:768
        global_load_dword v37, v4, s[8:9] offset:832
        global_load_dword v38, v4, s[8:9] offset:896
        global_load_dword v39, v4, s[8:9] offset:960
        global_load_dword v40, v5, s[18:19] offset:0
        global_load_dword v41, v5, s[18:19] offset:64
        global_load_dword v42, v5, s[18:19] offset:128
        global_load_dword v43, v5, s[18:19] offset:192
        global_load_dword v44, v5, s[18:19] offset:256
        global_load_dword v45, v5, s[18:19] offset:320
        global_load_dword v46, v5, s[18:19] offset:384
        global_load_dword v47, v5, s[18:19] offset:448
        global_load_dword v48, v5, s[18:19] offset:512
        global_load_dword v49, v5, s[18:19] offset:576
        global_load_dword v50, v5, s[18:19] offset:640
        global_load_dword v51, v5, s[18:19] offset:704
        global_load_dword v52, v5, s[18:19] offset:768
        global_load_dword v53, v5, s[18:19] offset:832
        global_load_dword v54, v5, s[18:19] offset:896
        global_load_dword v55, v5, s[18:19] offset:960
        s_wait_loadcnt 0x0
        // each term rounded on its own, then added: never fused
        v_mul_f32 v24, v24, v40
        v_add_f32 v6, v6, v24
        v_mul_f32 v25, v25, v41
        v_add_f32 v6, v6, v25
        v_mul_f32 v26, v26, v42
        v_add_f32 v6, v6, v26
        v_mul_f32 v27, v27, v43
        v_add_f32 v6, v6, v27
        v_mul_f32 v28, v28, v44
        v_add_f32 v6, v6, v28
        v_mul_f32 v29, v29, v45
        v_add_f32 v6, v6, v29
        v_mul_f32 v30, v30, v46
        v_add_f32 v6, v6, v30
        v_mul_f32 v31, v31, v47
        v_add_f32 v6, v6, v31
        v_mul_f32 v32, v32, v48
        v_add_f32 v6, v6, v32
        v_mul_f32 v33, v33, v49
        v_add_f32 v6, v6, v33
        v_mul_f32 v34, v34, v50
        v_add_f32 v6, v6, v34
        v_mul_f32 v35, v35, v51
        v_add_f32 v6, v6, v35
        v_mul_f32 v36, v36, v52
        v_add_f32 v6, v6, v36
        v_mul_f32 v37, v37, v53
        v_add_f32 v6, v6, v37
        v_mul_f32 v38, v38, v54
        v_add_f32 v6, v6, v38
        v_mul_f32 v39, v39, v55
        v_add_f32 v6, v6, v39
        v_add_nc_u32 v4, 0x400, v4
        v_add_nc_u32 v5, 0x400, v5
        s_add_u32 s20, s20, 256
        s_cmp_lt_u32 s20, s10
        s_cbranch_scc1 .Lterms6
        v_lshlrev_b32 v7, 4, v3
        v_add_nc_u32 v7, v7, v1
        v_lshlrev_b32 v7, 2, v7
        global_store_dword v7, v6, s[4:5]
        s_endpgm
.Lnot6:
        s_cmp_lg_u32 s24, 7
        s_cbranch_scc1 .Lnot7
        // v1 = the partial l, v2 = the expert of the first half
        v_and_b32 v1, 15, v0
        v_lshrrev_b32 v2, 4, v0
        // experts 224..256: lane (i, l) sums t_j = Wr[i][j] * h[j] for j = l, l + 16, ...
        v_add_nc_u32 v3, 224, v2
        v_mul_lo_u32 v4, v3, s10
        v_add_nc_u32 v4, v4, v1
        v_lshlrev_b32 v4, 2, v4
        v_lshlrev_b32 v5, 2, v1
        v_mov_b32 v6, 0
        s_mov_b32 s20, 0
.Lterms7:
        global_load_dword v24, v4, s[8:9] offset:0
        global_load_dword v25, v4, s[8:9] offset:64
        global_load_dword v26, v4, s[8:9] offset:128
        global_load_dword v27, v4, s[8:9] offset:192
        global_load_dword v28, v4, s[8:9] offset:256
        global_load_dword v29, v4, s[8:9] offset:320
        global_load_dword v30, v4, s[8:9] offset:384
        global_load_dword v31, v4, s[8:9] offset:448
        global_load_dword v32, v4, s[8:9] offset:512
        global_load_dword v33, v4, s[8:9] offset:576
        global_load_dword v34, v4, s[8:9] offset:640
        global_load_dword v35, v4, s[8:9] offset:704
        global_load_dword v36, v4, s[8:9] offset:768
        global_load_dword v37, v4, s[8:9] offset:832
        global_load_dword v38, v4, s[8:9] offset:896
        global_load_dword v39, v4, s[8:9] offset:960
        global_load_dword v40, v5, s[18:19] offset:0
        global_load_dword v41, v5, s[18:19] offset:64
        global_load_dword v42, v5, s[18:19] offset:128
        global_load_dword v43, v5, s[18:19] offset:192
        global_load_dword v44, v5, s[18:19] offset:256
        global_load_dword v45, v5, s[18:19] offset:320
        global_load_dword v46, v5, s[18:19] offset:384
        global_load_dword v47, v5, s[18:19] offset:448
        global_load_dword v48, v5, s[18:19] offset:512
        global_load_dword v49, v5, s[18:19] offset:576
        global_load_dword v50, v5, s[18:19] offset:640
        global_load_dword v51, v5, s[18:19] offset:704
        global_load_dword v52, v5, s[18:19] offset:768
        global_load_dword v53, v5, s[18:19] offset:832
        global_load_dword v54, v5, s[18:19] offset:896
        global_load_dword v55, v5, s[18:19] offset:960
        s_wait_loadcnt 0x0
        // each term rounded on its own, then added: never fused
        v_mul_f32 v24, v24, v40
        v_add_f32 v6, v6, v24
        v_mul_f32 v25, v25, v41
        v_add_f32 v6, v6, v25
        v_mul_f32 v26, v26, v42
        v_add_f32 v6, v6, v26
        v_mul_f32 v27, v27, v43
        v_add_f32 v6, v6, v27
        v_mul_f32 v28, v28, v44
        v_add_f32 v6, v6, v28
        v_mul_f32 v29, v29, v45
        v_add_f32 v6, v6, v29
        v_mul_f32 v30, v30, v46
        v_add_f32 v6, v6, v30
        v_mul_f32 v31, v31, v47
        v_add_f32 v6, v6, v31
        v_mul_f32 v32, v32, v48
        v_add_f32 v6, v6, v32
        v_mul_f32 v33, v33, v49
        v_add_f32 v6, v6, v33
        v_mul_f32 v34, v34, v50
        v_add_f32 v6, v6, v34
        v_mul_f32 v35, v35, v51
        v_add_f32 v6, v6, v35
        v_mul_f32 v36, v36, v52
        v_add_f32 v6, v6, v36
        v_mul_f32 v37, v37, v53
        v_add_f32 v6, v6, v37
        v_mul_f32 v38, v38, v54
        v_add_f32 v6, v6, v38
        v_mul_f32 v39, v39, v55
        v_add_f32 v6, v6, v39
        v_add_nc_u32 v4, 0x400, v4
        v_add_nc_u32 v5, 0x400, v5
        s_add_u32 s20, s20, 256
        s_cmp_lt_u32 s20, s10
        s_cbranch_scc1 .Lterms7
        v_lshlrev_b32 v7, 4, v3
        v_add_nc_u32 v7, v7, v1
        v_lshlrev_b32 v7, 2, v7
        global_store_dword v7, v6, s[4:5]
        s_endpgm
.Lnot7:
        s_cmp_lg_u32 s24, 8
        s_cbranch_scc1 .Lnot8
        // v1 = the partial l, v2 = the expert of the first half
        v_and_b32 v1, 15, v0
        v_lshrrev_b32 v2, 4, v0
        v_cmp_gt_u32 vcc_lo, 16, v0
        s_and_saveexec_b32 s30, vcc_lo
        // experts 256..288: lane (i, l) sums t_j = Wr[i][j] * h[j] for j = l, l + 16, ...
        v_add_nc_u32 v3, 256, v2
        v_mul_lo_u32 v4, v3, s10
        v_add_nc_u32 v4, v4, v1
        v_lshlrev_b32 v4, 2, v4
        v_lshlrev_b32 v5, 2, v1
        v_mov_b32 v6, 0
        s_mov_b32 s20, 0
.Lterms8:
        global_load_dword v24, v4, s[8:9] offset:0
        global_load_dword v25, v4, s[8:9] offset:64
        global_load_dword v26, v4, s[8:9] offset:128
        global_load_dword v27, v4, s[8:9] offset:192
        global_load_dword v28, v4, s[8:9] offset:256
        global_load_dword v29, v4, s[8:9] offset:320
        global_load_dword v30, v4, s[8:9] offset:384
        global_load_dword v31, v4, s[8:9] offset:448
        global_load_dword v32, v4, s[8:9] offset:512
        global_load_dword v33, v4, s[8:9] offset:576
        global_load_dword v34, v4, s[8:9] offset:640
        global_load_dword v35, v4, s[8:9] offset:704
        global_load_dword v36, v4, s[8:9] offset:768
        global_load_dword v37, v4, s[8:9] offset:832
        global_load_dword v38, v4, s[8:9] offset:896
        global_load_dword v39, v4, s[8:9] offset:960
        global_load_dword v40, v5, s[18:19] offset:0
        global_load_dword v41, v5, s[18:19] offset:64
        global_load_dword v42, v5, s[18:19] offset:128
        global_load_dword v43, v5, s[18:19] offset:192
        global_load_dword v44, v5, s[18:19] offset:256
        global_load_dword v45, v5, s[18:19] offset:320
        global_load_dword v46, v5, s[18:19] offset:384
        global_load_dword v47, v5, s[18:19] offset:448
        global_load_dword v48, v5, s[18:19] offset:512
        global_load_dword v49, v5, s[18:19] offset:576
        global_load_dword v50, v5, s[18:19] offset:640
        global_load_dword v51, v5, s[18:19] offset:704
        global_load_dword v52, v5, s[18:19] offset:768
        global_load_dword v53, v5, s[18:19] offset:832
        global_load_dword v54, v5, s[18:19] offset:896
        global_load_dword v55, v5, s[18:19] offset:960
        s_wait_loadcnt 0x0
        // each term rounded on its own, then added: never fused
        v_mul_f32 v24, v24, v40
        v_add_f32 v6, v6, v24
        v_mul_f32 v25, v25, v41
        v_add_f32 v6, v6, v25
        v_mul_f32 v26, v26, v42
        v_add_f32 v6, v6, v26
        v_mul_f32 v27, v27, v43
        v_add_f32 v6, v6, v27
        v_mul_f32 v28, v28, v44
        v_add_f32 v6, v6, v28
        v_mul_f32 v29, v29, v45
        v_add_f32 v6, v6, v29
        v_mul_f32 v30, v30, v46
        v_add_f32 v6, v6, v30
        v_mul_f32 v31, v31, v47
        v_add_f32 v6, v6, v31
        v_mul_f32 v32, v32, v48
        v_add_f32 v6, v6, v32
        v_mul_f32 v33, v33, v49
        v_add_f32 v6, v6, v33
        v_mul_f32 v34, v34, v50
        v_add_f32 v6, v6, v34
        v_mul_f32 v35, v35, v51
        v_add_f32 v6, v6, v35
        v_mul_f32 v36, v36, v52
        v_add_f32 v6, v6, v36
        v_mul_f32 v37, v37, v53
        v_add_f32 v6, v6, v37
        v_mul_f32 v38, v38, v54
        v_add_f32 v6, v6, v38
        v_mul_f32 v39, v39, v55
        v_add_f32 v6, v6, v39
        v_add_nc_u32 v4, 0x400, v4
        v_add_nc_u32 v5, 0x400, v5
        s_add_u32 s20, s20, 256
        s_cmp_lt_u32 s20, s10
        s_cbranch_scc1 .Lterms8
        v_lshlrev_b32 v7, 4, v3
        v_add_nc_u32 v7, v7, v1
        v_lshlrev_b32 v7, 2, v7
        global_store_dword v7, v6, s[4:5]
        s_mov_b32 exec_lo, s30
        s_endpgm
.Lnot8:
        s_endpgm
