// =============================================================================
// File: moe_route_e256_shared_gfx1201_v1.s
// Description: Project-owned gfx1201 router of the routed feed-forward (ADR-0066), one workgroup a row: the qwen4exp router (ADR-0068): two hundred and fifty-six logits and the shared expert's gate logit beside them, each as ADR-0066's product (each term a separate f32 multiply, sixteen interleaved partials from +0 in ascending order, the halving tree), the top eight by descending value with equal values by ascending index and NaN below every number, the chosen written in ascending expert index with p = f32(e / Z), e = f32(tenta-exp v1 (f64(logit - m))) in binary64 without fused multiply-add, Z the ascending sum of every expert's e or of the chosen ones' under the normalisation flag, then w = f32(p * scale); denormals kept.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj moe_route_e256_shared_gfx1201_v1.s
// =============================================================================

        .text
        // s[4:5] routes, s[6:7] hidden rows, s[8:9] router, s10 n, s11 flags, s12 scale,
        // s[14:15] logits or zero
        s_load_dwordx4 s[4:7], s[0:1], 0x0
        s_load_dwordx4 s[8:11], s[0:1], 0x10
        s_load_dword s12, s[0:1], 0x20
        s_load_dwordx2 s[14:15], s[0:1], 0x28
        // s[26:27] the shared expert's gate logits (one f32 a row)
        s_load_dwordx2 s[26:27], s[0:1], 0x30
        s_wait_kmcnt 0x0
        // tenta-exp v1's constants and coefficients, as binary64 SGPR pairs
        s_mov_b32 s40, 0x652b82fe
        s_mov_b32 s41, 0x3ff71547
        s_mov_b32 s42, 0xfee00000
        s_mov_b32 s43, 0x3fe62e42
        s_mov_b32 s44, 0x35793c76
        s_mov_b32 s45, 0x3dea39ef
        s_mov_b32 s46, 0xfefa39ef
        s_mov_b32 s47, 0x40862e42
        s_mov_b32 s48, 0xd52d3052
        s_mov_b32 s49, 0xc0874910
        s_mov_b32 s50, 0x00000000
        s_mov_b32 s51, 0x3ff00000
        s_mov_b32 s52, 0x00000000
        s_mov_b32 s53, 0x3ff00000
        s_mov_b32 s54, 0x00000000
        s_mov_b32 s55, 0x3fe00000
        s_mov_b32 s56, 0x55555555
        s_mov_b32 s57, 0x3fc55555
        s_mov_b32 s58, 0x55555555
        s_mov_b32 s59, 0x3fa55555
        s_mov_b32 s60, 0x11111111
        s_mov_b32 s61, 0x3f811111
        s_mov_b32 s62, 0x16c16c17
        s_mov_b32 s63, 0x3f56c16c
        s_mov_b32 s64, 0x1a01a01a
        s_mov_b32 s65, 0x3f2a01a0
        s_mov_b32 s66, 0x1a01a01a
        s_mov_b32 s67, 0x3efa01a0
        s_mov_b32 s68, 0xa556c734
        s_mov_b32 s69, 0x3ec71de3
        s_mov_b32 s70, 0xb7789f5c
        s_mov_b32 s71, 0x3e927e4f
        s_mov_b32 s72, 0x67f544e4
        s_mov_b32 s73, 0x3e5ae645
        s_mov_b32 s74, 0xeff8d898
        s_mov_b32 s75, 0x3e21eed8
        s_mov_b32 s76, 0x13a86d09
        s_mov_b32 s77, 0x3de61246
        // s16 = the row; s[18:19] = its hidden values
        s_mov_b32 s16, ttmp9
        s_mul_i32 s22, s16, s10
        s_lshl_b32 s22, s22, 2
        s_add_u32 s18, s6, s22
        s_addc_u32 s19, s7, 0
        // the sixteen partials of every scored row from `route_partials`, the row's in pass order, into the
        // local partials: s[28:29] = this row's
        s_load_dwordx2 s[28:29], s[0:1], 0x38
        s_wait_kmcnt 0x0
        s_mul_i32 s22, s16, 16448
        s_add_u32 s28, s28, s22
        s_addc_u32 s29, s29, 0
        // every whole chunk of the workgroup's width loaded before one wait, then stored
        v_lshlrev_b32 v3, 2, v0
        global_load_dword v24, v3, s[28:29] offset:0
        global_load_dword v25, v3, s[28:29] offset:2048
        global_load_dword v26, v3, s[28:29] offset:4096
        global_load_dword v27, v3, s[28:29] offset:6144
        global_load_dword v28, v3, s[28:29] offset:8192
        global_load_dword v29, v3, s[28:29] offset:10240
        global_load_dword v30, v3, s[28:29] offset:12288
        global_load_dword v31, v3, s[28:29] offset:14336
        s_wait_loadcnt 0x0
        ds_store_b32 v3, v24 offset:0
        ds_store_b32 v3, v25 offset:2048
        ds_store_b32 v3, v26 offset:4096
        ds_store_b32 v3, v27 offset:6144
        ds_store_b32 v3, v28 offset:8192
        ds_store_b32 v3, v29 offset:10240
        ds_store_b32 v3, v30 offset:12288
        ds_store_b32 v3, v31 offset:14336
        v_cmp_gt_u32 vcc_lo, 16, v0
        s_and_saveexec_b32 s30, vcc_lo
        global_load_dword v4, v3, s[28:29] offset:16384
        s_wait_loadcnt 0x0
        ds_store_b32 v3, v4 offset:16384
        s_mov_b32 exec_lo, s30
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait 0xffff
        // one lane an expert: the halving tree, the logit and its selection key
        v_cmp_gt_u32 vcc_lo, 256, v0
        s_and_saveexec_b32 s30, vcc_lo
        s_cbranch_execz .Lkeys_done
        v_lshlrev_b32 v7, 6, v0
        ds_load_b128 v[24:27], v7 offset:0
        ds_load_b128 v[28:31], v7 offset:16
        ds_load_b128 v[32:35], v7 offset:32
        ds_load_b128 v[36:39], v7 offset:48
        s_wait_dscnt 0x0
        // eight[k] = a[k] + a[k + 8], four[k] = eight[k] + eight[k + 4],
        // two = (four[0] + four[2], four[1] + four[3]), logit = two[0] + two[1]
        v_add_f32 v40, v24, v32
        v_add_f32 v41, v25, v33
        v_add_f32 v42, v26, v34
        v_add_f32 v43, v27, v35
        v_add_f32 v44, v28, v36
        v_add_f32 v45, v29, v37
        v_add_f32 v46, v30, v38
        v_add_f32 v47, v31, v39
        v_add_f32 v48, v40, v44
        v_add_f32 v49, v41, v45
        v_add_f32 v50, v42, v46
        v_add_f32 v51, v43, v47
        v_add_f32 v52, v48, v50
        v_add_f32 v53, v49, v51
        v_add_f32 v5, v52, v53
        v_lshlrev_b32 v7, 2, v0
        ds_store_b32 v7, v5 offset:16448
        s_cmp_eq_u64 s[14:15], 0
        s_cbranch_scc1 .Lno_logits
        s_lshl_b32 s21, s16, 10
        v_add_nc_u32 v8, s21, v7
        global_store_dword v8, v5, s[14:15]
.Lno_logits:
        // The key orders numbers by value with -0 equal to +0 and every NaN below them: the
        // value plus +0, its bits flipped to an unsigned order, NaN zero. Below it the index
        // reversed, so a larger key64 is an earlier rank and equal values rank by index.
        v_cmp_u_f32_e64 s31, v5, v5
        v_add_f32 v6, 0, v5
        v_ashrrev_i32 v8, 31, v6
        v_or_b32 v8, 0x80000000, v8
        v_xor_b32 v6, v6, v8
        v_cndmask_b32_e64 v6, v6, 0, s31
        v_lshrrev_b32 v9, 24, v6
        v_lshlrev_b32 v8, 8, v6
        v_sub_nc_u32 v10, 255, v0
        v_or_b32 v8, v8, v10
        v_lshlrev_b32 v10, 3, v0
        ds_store_b64 v10, v[8:9] offset:17488
.Lkeys_done:
        s_mov_b32 exec_lo, s30
        // the lane past the experts folds the shared gate's partials by the same tree, raw logit out
        v_cmp_eq_u32 vcc_lo, 256, v0
        s_and_saveexec_b32 s30, vcc_lo
        s_cbranch_execz .Lshared_done
        v_lshlrev_b32 v7, 6, v0
        ds_load_b128 v[24:27], v7 offset:0
        ds_load_b128 v[28:31], v7 offset:16
        ds_load_b128 v[32:35], v7 offset:32
        ds_load_b128 v[36:39], v7 offset:48
        s_wait_dscnt 0x0
        v_add_f32 v40, v24, v32
        v_add_f32 v41, v25, v33
        v_add_f32 v42, v26, v34
        v_add_f32 v43, v27, v35
        v_add_f32 v44, v28, v36
        v_add_f32 v45, v29, v37
        v_add_f32 v46, v30, v38
        v_add_f32 v47, v31, v39
        v_add_f32 v48, v40, v44
        v_add_f32 v49, v41, v45
        v_add_f32 v50, v42, v46
        v_add_f32 v51, v43, v47
        v_add_f32 v52, v48, v50
        v_add_f32 v53, v49, v51
        v_add_f32 v5, v52, v53
        s_lshl_b32 s21, s16, 2
        s_wait_alu 0xfffe
        v_mov_b32 v8, s21
        global_store_dword v8, v5, s[26:27]
.Lshared_done:
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s30
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait 0xffff
        // rank = how many keys are larger; the first-ranked expert's logit is m
        // eight compares a mask each, then eight sums that take a mask as their carry: one wait a group
        v_cmp_gt_u32 vcc_lo, 256, v0
        s_and_saveexec_b32 s30, vcc_lo
        s_cbranch_execz .Lrank_done
        v_mov_b32 v12, 0
        v_mov_b32 v11, 0
        ds_load_b128 v[24:27], v12 offset:17488
        ds_load_b128 v[28:31], v12 offset:17504
        ds_load_b128 v[32:35], v12 offset:17520
        ds_load_b128 v[36:39], v12 offset:17536
        s_wait_dscnt 0x0
        v_cmp_gt_u64_e64 s2, v[24:25], v[8:9]
        v_cmp_gt_u64_e64 s3, v[26:27], v[8:9]
        v_cmp_gt_u64_e64 s24, v[28:29], v[8:9]
        v_cmp_gt_u64_e64 s25, v[30:31], v[8:9]
        v_cmp_gt_u64_e64 s32, v[32:33], v[8:9]
        v_cmp_gt_u64_e64 s33, v[34:35], v[8:9]
        v_cmp_gt_u64_e64 s34, v[36:37], v[8:9]
        v_cmp_gt_u64_e64 s35, v[38:39], v[8:9]
        v_add_co_ci_u32_e64 v11, null, 0, v11, s2
        v_add_co_ci_u32_e64 v11, null, 0, v11, s3
        v_add_co_ci_u32_e64 v11, null, 0, v11, s24
        v_add_co_ci_u32_e64 v11, null, 0, v11, s25
        v_add_co_ci_u32_e64 v11, null, 0, v11, s32
        v_add_co_ci_u32_e64 v11, null, 0, v11, s33
        v_add_co_ci_u32_e64 v11, null, 0, v11, s34
        v_add_co_ci_u32_e64 v11, null, 0, v11, s35
        ds_load_b128 v[24:27], v12 offset:17552
        ds_load_b128 v[28:31], v12 offset:17568
        ds_load_b128 v[32:35], v12 offset:17584
        ds_load_b128 v[36:39], v12 offset:17600
        s_wait_dscnt 0x0
        v_cmp_gt_u64_e64 s2, v[24:25], v[8:9]
        v_cmp_gt_u64_e64 s3, v[26:27], v[8:9]
        v_cmp_gt_u64_e64 s24, v[28:29], v[8:9]
        v_cmp_gt_u64_e64 s25, v[30:31], v[8:9]
        v_cmp_gt_u64_e64 s32, v[32:33], v[8:9]
        v_cmp_gt_u64_e64 s33, v[34:35], v[8:9]
        v_cmp_gt_u64_e64 s34, v[36:37], v[8:9]
        v_cmp_gt_u64_e64 s35, v[38:39], v[8:9]
        s_wait_alu 0xf1ff
        v_add_co_ci_u32_e64 v11, null, 0, v11, s2
        v_add_co_ci_u32_e64 v11, null, 0, v11, s3
        v_add_co_ci_u32_e64 v11, null, 0, v11, s24
        v_add_co_ci_u32_e64 v11, null, 0, v11, s25
        v_add_co_ci_u32_e64 v11, null, 0, v11, s32
        v_add_co_ci_u32_e64 v11, null, 0, v11, s33
        v_add_co_ci_u32_e64 v11, null, 0, v11, s34
        v_add_co_ci_u32_e64 v11, null, 0, v11, s35
        ds_load_b128 v[24:27], v12 offset:17616
        ds_load_b128 v[28:31], v12 offset:17632
        ds_load_b128 v[32:35], v12 offset:17648
        ds_load_b128 v[36:39], v12 offset:17664
        s_wait_dscnt 0x0
        v_cmp_gt_u64_e64 s2, v[24:25], v[8:9]
        v_cmp_gt_u64_e64 s3, v[26:27], v[8:9]
        v_cmp_gt_u64_e64 s24, v[28:29], v[8:9]
        v_cmp_gt_u64_e64 s25, v[30:31], v[8:9]
        v_cmp_gt_u64_e64 s32, v[32:33], v[8:9]
        v_cmp_gt_u64_e64 s33, v[34:35], v[8:9]
        v_cmp_gt_u64_e64 s34, v[36:37], v[8:9]
        v_cmp_gt_u64_e64 s35, v[38:39], v[8:9]
        s_wait_alu 0xf1ff
        v_add_co_ci_u32_e64 v11, null, 0, v11, s2
        v_add_co_ci_u32_e64 v11, null, 0, v11, s3
        v_add_co_ci_u32_e64 v11, null, 0, v11, s24
        v_add_co_ci_u32_e64 v11, null, 0, v11, s25
        v_add_co_ci_u32_e64 v11, null, 0, v11, s32
        v_add_co_ci_u32_e64 v11, null, 0, v11, s33
        v_add_co_ci_u32_e64 v11, null, 0, v11, s34
        v_add_co_ci_u32_e64 v11, null, 0, v11, s35
        ds_load_b128 v[24:27], v12 offset:17680
        ds_load_b128 v[28:31], v12 offset:17696
        ds_load_b128 v[32:35], v12 offset:17712
        ds_load_b128 v[36:39], v12 offset:17728
        s_wait_dscnt 0x0
        v_cmp_gt_u64_e64 s2, v[24:25], v[8:9]
        v_cmp_gt_u64_e64 s3, v[26:27], v[8:9]
        v_cmp_gt_u64_e64 s24, v[28:29], v[8:9]
        v_cmp_gt_u64_e64 s25, v[30:31], v[8:9]
        v_cmp_gt_u64_e64 s32, v[32:33], v[8:9]
        v_cmp_gt_u64_e64 s33, v[34:35], v[8:9]
        v_cmp_gt_u64_e64 s34, v[36:37], v[8:9]
        v_cmp_gt_u64_e64 s35, v[38:39], v[8:9]
        s_wait_alu 0xf1ff
        v_add_co_ci_u32_e64 v11, null, 0, v11, s2
        v_add_co_ci_u32_e64 v11, null, 0, v11, s3
        v_add_co_ci_u32_e64 v11, null, 0, v11, s24
        v_add_co_ci_u32_e64 v11, null, 0, v11, s25
        v_add_co_ci_u32_e64 v11, null, 0, v11, s32
        v_add_co_ci_u32_e64 v11, null, 0, v11, s33
        v_add_co_ci_u32_e64 v11, null, 0, v11, s34
        v_add_co_ci_u32_e64 v11, null, 0, v11, s35
        ds_load_b128 v[24:27], v12 offset:17744
        ds_load_b128 v[28:31], v12 offset:17760
        ds_load_b128 v[32:35], v12 offset:17776
        ds_load_b128 v[36:39], v12 offset:17792
        s_wait_dscnt 0x0
        v_cmp_gt_u64_e64 s2, v[24:25], v[8:9]
        v_cmp_gt_u64_e64 s3, v[26:27], v[8:9]
        v_cmp_gt_u64_e64 s24, v[28:29], v[8:9]
        v_cmp_gt_u64_e64 s25, v[30:31], v[8:9]
        v_cmp_gt_u64_e64 s32, v[32:33], v[8:9]
        v_cmp_gt_u64_e64 s33, v[34:35], v[8:9]
        v_cmp_gt_u64_e64 s34, v[36:37], v[8:9]
        v_cmp_gt_u64_e64 s35, v[38:39], v[8:9]
        s_wait_alu 0xf1ff
        v_add_co_ci_u32_e64 v11, null, 0, v11, s2
        v_add_co_ci_u32_e64 v11, null, 0, v11, s3
        v_add_co_ci_u32_e64 v11, null, 0, v11, s24
        v_add_co_ci_u32_e64 v11, null, 0, v11, s25
        v_add_co_ci_u32_e64 v11, null, 0, v11, s32
        v_add_co_ci_u32_e64 v11, null, 0, v11, s33
        v_add_co_ci_u32_e64 v11, null, 0, v11, s34
        v_add_co_ci_u32_e64 v11, null, 0, v11, s35
        ds_load_b128 v[24:27], v12 offset:17808
        ds_load_b128 v[28:31], v12 offset:17824
        ds_load_b128 v[32:35], v12 offset:17840
        ds_load_b128 v[36:39], v12 offset:17856
        s_wait_dscnt 0x0
        v_cmp_gt_u64_e64 s2, v[24:25], v[8:9]
        v_cmp_gt_u64_e64 s3, v[26:27], v[8:9]
        v_cmp_gt_u64_e64 s24, v[28:29], v[8:9]
        v_cmp_gt_u64_e64 s25, v[30:31], v[8:9]
        v_cmp_gt_u64_e64 s32, v[32:33], v[8:9]
        v_cmp_gt_u64_e64 s33, v[34:35], v[8:9]
        v_cmp_gt_u64_e64 s34, v[36:37], v[8:9]
        v_cmp_gt_u64_e64 s35, v[38:39], v[8:9]
        s_wait_alu 0xf1ff
        v_add_co_ci_u32_e64 v11, null, 0, v11, s2
        v_add_co_ci_u32_e64 v11, null, 0, v11, s3
        v_add_co_ci_u32_e64 v11, null, 0, v11, s24
        v_add_co_ci_u32_e64 v11, null, 0, v11, s25
        v_add_co_ci_u32_e64 v11, null, 0, v11, s32
        v_add_co_ci_u32_e64 v11, null, 0, v11, s33
        v_add_co_ci_u32_e64 v11, null, 0, v11, s34
        v_add_co_ci_u32_e64 v11, null, 0, v11, s35
        ds_load_b128 v[24:27], v12 offset:17872
        ds_load_b128 v[28:31], v12 offset:17888
        ds_load_b128 v[32:35], v12 offset:17904
        ds_load_b128 v[36:39], v12 offset:17920
        s_wait_dscnt 0x0
        v_cmp_gt_u64_e64 s2, v[24:25], v[8:9]
        v_cmp_gt_u64_e64 s3, v[26:27], v[8:9]
        v_cmp_gt_u64_e64 s24, v[28:29], v[8:9]
        v_cmp_gt_u64_e64 s25, v[30:31], v[8:9]
        v_cmp_gt_u64_e64 s32, v[32:33], v[8:9]
        v_cmp_gt_u64_e64 s33, v[34:35], v[8:9]
        v_cmp_gt_u64_e64 s34, v[36:37], v[8:9]
        v_cmp_gt_u64_e64 s35, v[38:39], v[8:9]
        s_wait_alu 0xf1ff
        v_add_co_ci_u32_e64 v11, null, 0, v11, s2
        v_add_co_ci_u32_e64 v11, null, 0, v11, s3
        v_add_co_ci_u32_e64 v11, null, 0, v11, s24
        v_add_co_ci_u32_e64 v11, null, 0, v11, s25
        v_add_co_ci_u32_e64 v11, null, 0, v11, s32
        v_add_co_ci_u32_e64 v11, null, 0, v11, s33
        v_add_co_ci_u32_e64 v11, null, 0, v11, s34
        v_add_co_ci_u32_e64 v11, null, 0, v11, s35
        ds_load_b128 v[24:27], v12 offset:17936
        ds_load_b128 v[28:31], v12 offset:17952
        ds_load_b128 v[32:35], v12 offset:17968
        ds_load_b128 v[36:39], v12 offset:17984
        s_wait_dscnt 0x0
        v_cmp_gt_u64_e64 s2, v[24:25], v[8:9]
        v_cmp_gt_u64_e64 s3, v[26:27], v[8:9]
        v_cmp_gt_u64_e64 s24, v[28:29], v[8:9]
        v_cmp_gt_u64_e64 s25, v[30:31], v[8:9]
        v_cmp_gt_u64_e64 s32, v[32:33], v[8:9]
        v_cmp_gt_u64_e64 s33, v[34:35], v[8:9]
        v_cmp_gt_u64_e64 s34, v[36:37], v[8:9]
        v_cmp_gt_u64_e64 s35, v[38:39], v[8:9]
        s_wait_alu 0xf1ff
        v_add_co_ci_u32_e64 v11, null, 0, v11, s2
        v_add_co_ci_u32_e64 v11, null, 0, v11, s3
        v_add_co_ci_u32_e64 v11, null, 0, v11, s24
        v_add_co_ci_u32_e64 v11, null, 0, v11, s25
        v_add_co_ci_u32_e64 v11, null, 0, v11, s32
        v_add_co_ci_u32_e64 v11, null, 0, v11, s33
        v_add_co_ci_u32_e64 v11, null, 0, v11, s34
        v_add_co_ci_u32_e64 v11, null, 0, v11, s35
        ds_load_b128 v[24:27], v12 offset:18000
        ds_load_b128 v[28:31], v12 offset:18016
        ds_load_b128 v[32:35], v12 offset:18032
        ds_load_b128 v[36:39], v12 offset:18048
        s_wait_dscnt 0x0
        v_cmp_gt_u64_e64 s2, v[24:25], v[8:9]
        v_cmp_gt_u64_e64 s3, v[26:27], v[8:9]
        v_cmp_gt_u64_e64 s24, v[28:29], v[8:9]
        v_cmp_gt_u64_e64 s25, v[30:31], v[8:9]
        v_cmp_gt_u64_e64 s32, v[32:33], v[8:9]
        v_cmp_gt_u64_e64 s33, v[34:35], v[8:9]
        v_cmp_gt_u64_e64 s34, v[36:37], v[8:9]
        v_cmp_gt_u64_e64 s35, v[38:39], v[8:9]
        s_wait_alu 0xf1ff
        v_add_co_ci_u32_e64 v11, null, 0, v11, s2
        v_add_co_ci_u32_e64 v11, null, 0, v11, s3
        v_add_co_ci_u32_e64 v11, null, 0, v11, s24
        v_add_co_ci_u32_e64 v11, null, 0, v11, s25
        v_add_co_ci_u32_e64 v11, null, 0, v11, s32
        v_add_co_ci_u32_e64 v11, null, 0, v11, s33
        v_add_co_ci_u32_e64 v11, null, 0, v11, s34
        v_add_co_ci_u32_e64 v11, null, 0, v11, s35
        ds_load_b128 v[24:27], v12 offset:18064
        ds_load_b128 v[28:31], v12 offset:18080
        ds_load_b128 v[32:35], v12 offset:18096
        ds_load_b128 v[36:39], v12 offset:18112
        s_wait_dscnt 0x0
        v_cmp_gt_u64_e64 s2, v[24:25], v[8:9]
        v_cmp_gt_u64_e64 s3, v[26:27], v[8:9]
        v_cmp_gt_u64_e64 s24, v[28:29], v[8:9]
        v_cmp_gt_u64_e64 s25, v[30:31], v[8:9]
        v_cmp_gt_u64_e64 s32, v[32:33], v[8:9]
        v_cmp_gt_u64_e64 s33, v[34:35], v[8:9]
        v_cmp_gt_u64_e64 s34, v[36:37], v[8:9]
        v_cmp_gt_u64_e64 s35, v[38:39], v[8:9]
        s_wait_alu 0xf1ff
        v_add_co_ci_u32_e64 v11, null, 0, v11, s2
        v_add_co_ci_u32_e64 v11, null, 0, v11, s3
        v_add_co_ci_u32_e64 v11, null, 0, v11, s24
        v_add_co_ci_u32_e64 v11, null, 0, v11, s25
        v_add_co_ci_u32_e64 v11, null, 0, v11, s32
        v_add_co_ci_u32_e64 v11, null, 0, v11, s33
        v_add_co_ci_u32_e64 v11, null, 0, v11, s34
        v_add_co_ci_u32_e64 v11, null, 0, v11, s35
        ds_load_b128 v[24:27], v12 offset:18128
        ds_load_b128 v[28:31], v12 offset:18144
        ds_load_b128 v[32:35], v12 offset:18160
        ds_load_b128 v[36:39], v12 offset:18176
        s_wait_dscnt 0x0
        v_cmp_gt_u64_e64 s2, v[24:25], v[8:9]
        v_cmp_gt_u64_e64 s3, v[26:27], v[8:9]
        v_cmp_gt_u64_e64 s24, v[28:29], v[8:9]
        v_cmp_gt_u64_e64 s25, v[30:31], v[8:9]
        v_cmp_gt_u64_e64 s32, v[32:33], v[8:9]
        v_cmp_gt_u64_e64 s33, v[34:35], v[8:9]
        v_cmp_gt_u64_e64 s34, v[36:37], v[8:9]
        v_cmp_gt_u64_e64 s35, v[38:39], v[8:9]
        s_wait_alu 0xf1ff
        v_add_co_ci_u32_e64 v11, null, 0, v11, s2
        v_add_co_ci_u32_e64 v11, null, 0, v11, s3
        v_add_co_ci_u32_e64 v11, null, 0, v11, s24
        v_add_co_ci_u32_e64 v11, null, 0, v11, s25
        v_add_co_ci_u32_e64 v11, null, 0, v11, s32
        v_add_co_ci_u32_e64 v11, null, 0, v11, s33
        v_add_co_ci_u32_e64 v11, null, 0, v11, s34
        v_add_co_ci_u32_e64 v11, null, 0, v11, s35
        ds_load_b128 v[24:27], v12 offset:18192
        ds_load_b128 v[28:31], v12 offset:18208
        ds_load_b128 v[32:35], v12 offset:18224
        ds_load_b128 v[36:39], v12 offset:18240
        s_wait_dscnt 0x0
        v_cmp_gt_u64_e64 s2, v[24:25], v[8:9]
        v_cmp_gt_u64_e64 s3, v[26:27], v[8:9]
        v_cmp_gt_u64_e64 s24, v[28:29], v[8:9]
        v_cmp_gt_u64_e64 s25, v[30:31], v[8:9]
        v_cmp_gt_u64_e64 s32, v[32:33], v[8:9]
        v_cmp_gt_u64_e64 s33, v[34:35], v[8:9]
        v_cmp_gt_u64_e64 s34, v[36:37], v[8:9]
        v_cmp_gt_u64_e64 s35, v[38:39], v[8:9]
        s_wait_alu 0xf1ff
        v_add_co_ci_u32_e64 v11, null, 0, v11, s2
        v_add_co_ci_u32_e64 v11, null, 0, v11, s3
        v_add_co_ci_u32_e64 v11, null, 0, v11, s24
        v_add_co_ci_u32_e64 v11, null, 0, v11, s25
        v_add_co_ci_u32_e64 v11, null, 0, v11, s32
        v_add_co_ci_u32_e64 v11, null, 0, v11, s33
        v_add_co_ci_u32_e64 v11, null, 0, v11, s34
        v_add_co_ci_u32_e64 v11, null, 0, v11, s35
        ds_load_b128 v[24:27], v12 offset:18256
        ds_load_b128 v[28:31], v12 offset:18272
        ds_load_b128 v[32:35], v12 offset:18288
        ds_load_b128 v[36:39], v12 offset:18304
        s_wait_dscnt 0x0
        v_cmp_gt_u64_e64 s2, v[24:25], v[8:9]
        v_cmp_gt_u64_e64 s3, v[26:27], v[8:9]
        v_cmp_gt_u64_e64 s24, v[28:29], v[8:9]
        v_cmp_gt_u64_e64 s25, v[30:31], v[8:9]
        v_cmp_gt_u64_e64 s32, v[32:33], v[8:9]
        v_cmp_gt_u64_e64 s33, v[34:35], v[8:9]
        v_cmp_gt_u64_e64 s34, v[36:37], v[8:9]
        v_cmp_gt_u64_e64 s35, v[38:39], v[8:9]
        s_wait_alu 0xf1ff
        v_add_co_ci_u32_e64 v11, null, 0, v11, s2
        v_add_co_ci_u32_e64 v11, null, 0, v11, s3
        v_add_co_ci_u32_e64 v11, null, 0, v11, s24
        v_add_co_ci_u32_e64 v11, null, 0, v11, s25
        v_add_co_ci_u32_e64 v11, null, 0, v11, s32
        v_add_co_ci_u32_e64 v11, null, 0, v11, s33
        v_add_co_ci_u32_e64 v11, null, 0, v11, s34
        v_add_co_ci_u32_e64 v11, null, 0, v11, s35
        ds_load_b128 v[24:27], v12 offset:18320
        ds_load_b128 v[28:31], v12 offset:18336
        ds_load_b128 v[32:35], v12 offset:18352
        ds_load_b128 v[36:39], v12 offset:18368
        s_wait_dscnt 0x0
        v_cmp_gt_u64_e64 s2, v[24:25], v[8:9]
        v_cmp_gt_u64_e64 s3, v[26:27], v[8:9]
        v_cmp_gt_u64_e64 s24, v[28:29], v[8:9]
        v_cmp_gt_u64_e64 s25, v[30:31], v[8:9]
        v_cmp_gt_u64_e64 s32, v[32:33], v[8:9]
        v_cmp_gt_u64_e64 s33, v[34:35], v[8:9]
        v_cmp_gt_u64_e64 s34, v[36:37], v[8:9]
        v_cmp_gt_u64_e64 s35, v[38:39], v[8:9]
        s_wait_alu 0xf1ff
        v_add_co_ci_u32_e64 v11, null, 0, v11, s2
        v_add_co_ci_u32_e64 v11, null, 0, v11, s3
        v_add_co_ci_u32_e64 v11, null, 0, v11, s24
        v_add_co_ci_u32_e64 v11, null, 0, v11, s25
        v_add_co_ci_u32_e64 v11, null, 0, v11, s32
        v_add_co_ci_u32_e64 v11, null, 0, v11, s33
        v_add_co_ci_u32_e64 v11, null, 0, v11, s34
        v_add_co_ci_u32_e64 v11, null, 0, v11, s35
        ds_load_b128 v[24:27], v12 offset:18384
        ds_load_b128 v[28:31], v12 offset:18400
        ds_load_b128 v[32:35], v12 offset:18416
        ds_load_b128 v[36:39], v12 offset:18432
        s_wait_dscnt 0x0
        v_cmp_gt_u64_e64 s2, v[24:25], v[8:9]
        v_cmp_gt_u64_e64 s3, v[26:27], v[8:9]
        v_cmp_gt_u64_e64 s24, v[28:29], v[8:9]
        v_cmp_gt_u64_e64 s25, v[30:31], v[8:9]
        v_cmp_gt_u64_e64 s32, v[32:33], v[8:9]
        v_cmp_gt_u64_e64 s33, v[34:35], v[8:9]
        v_cmp_gt_u64_e64 s34, v[36:37], v[8:9]
        v_cmp_gt_u64_e64 s35, v[38:39], v[8:9]
        s_wait_alu 0xf1ff
        v_add_co_ci_u32_e64 v11, null, 0, v11, s2
        v_add_co_ci_u32_e64 v11, null, 0, v11, s3
        v_add_co_ci_u32_e64 v11, null, 0, v11, s24
        v_add_co_ci_u32_e64 v11, null, 0, v11, s25
        v_add_co_ci_u32_e64 v11, null, 0, v11, s32
        v_add_co_ci_u32_e64 v11, null, 0, v11, s33
        v_add_co_ci_u32_e64 v11, null, 0, v11, s34
        v_add_co_ci_u32_e64 v11, null, 0, v11, s35
        ds_load_b128 v[24:27], v12 offset:18448
        ds_load_b128 v[28:31], v12 offset:18464
        ds_load_b128 v[32:35], v12 offset:18480
        ds_load_b128 v[36:39], v12 offset:18496
        s_wait_dscnt 0x0
        v_cmp_gt_u64_e64 s2, v[24:25], v[8:9]
        v_cmp_gt_u64_e64 s3, v[26:27], v[8:9]
        v_cmp_gt_u64_e64 s24, v[28:29], v[8:9]
        v_cmp_gt_u64_e64 s25, v[30:31], v[8:9]
        v_cmp_gt_u64_e64 s32, v[32:33], v[8:9]
        v_cmp_gt_u64_e64 s33, v[34:35], v[8:9]
        v_cmp_gt_u64_e64 s34, v[36:37], v[8:9]
        v_cmp_gt_u64_e64 s35, v[38:39], v[8:9]
        s_wait_alu 0xf1ff
        v_add_co_ci_u32_e64 v11, null, 0, v11, s2
        v_add_co_ci_u32_e64 v11, null, 0, v11, s3
        v_add_co_ci_u32_e64 v11, null, 0, v11, s24
        v_add_co_ci_u32_e64 v11, null, 0, v11, s25
        v_add_co_ci_u32_e64 v11, null, 0, v11, s32
        v_add_co_ci_u32_e64 v11, null, 0, v11, s33
        v_add_co_ci_u32_e64 v11, null, 0, v11, s34
        v_add_co_ci_u32_e64 v11, null, 0, v11, s35
        ds_load_b128 v[24:27], v12 offset:18512
        ds_load_b128 v[28:31], v12 offset:18528
        ds_load_b128 v[32:35], v12 offset:18544
        ds_load_b128 v[36:39], v12 offset:18560
        s_wait_dscnt 0x0
        v_cmp_gt_u64_e64 s2, v[24:25], v[8:9]
        v_cmp_gt_u64_e64 s3, v[26:27], v[8:9]
        v_cmp_gt_u64_e64 s24, v[28:29], v[8:9]
        v_cmp_gt_u64_e64 s25, v[30:31], v[8:9]
        v_cmp_gt_u64_e64 s32, v[32:33], v[8:9]
        v_cmp_gt_u64_e64 s33, v[34:35], v[8:9]
        v_cmp_gt_u64_e64 s34, v[36:37], v[8:9]
        v_cmp_gt_u64_e64 s35, v[38:39], v[8:9]
        s_wait_alu 0xf1ff
        v_add_co_ci_u32_e64 v11, null, 0, v11, s2
        v_add_co_ci_u32_e64 v11, null, 0, v11, s3
        v_add_co_ci_u32_e64 v11, null, 0, v11, s24
        v_add_co_ci_u32_e64 v11, null, 0, v11, s25
        v_add_co_ci_u32_e64 v11, null, 0, v11, s32
        v_add_co_ci_u32_e64 v11, null, 0, v11, s33
        v_add_co_ci_u32_e64 v11, null, 0, v11, s34
        v_add_co_ci_u32_e64 v11, null, 0, v11, s35
        ds_load_b128 v[24:27], v12 offset:18576
        ds_load_b128 v[28:31], v12 offset:18592
        ds_load_b128 v[32:35], v12 offset:18608
        ds_load_b128 v[36:39], v12 offset:18624
        s_wait_dscnt 0x0
        v_cmp_gt_u64_e64 s2, v[24:25], v[8:9]
        v_cmp_gt_u64_e64 s3, v[26:27], v[8:9]
        v_cmp_gt_u64_e64 s24, v[28:29], v[8:9]
        v_cmp_gt_u64_e64 s25, v[30:31], v[8:9]
        v_cmp_gt_u64_e64 s32, v[32:33], v[8:9]
        v_cmp_gt_u64_e64 s33, v[34:35], v[8:9]
        v_cmp_gt_u64_e64 s34, v[36:37], v[8:9]
        v_cmp_gt_u64_e64 s35, v[38:39], v[8:9]
        s_wait_alu 0xf1ff
        v_add_co_ci_u32_e64 v11, null, 0, v11, s2
        v_add_co_ci_u32_e64 v11, null, 0, v11, s3
        v_add_co_ci_u32_e64 v11, null, 0, v11, s24
        v_add_co_ci_u32_e64 v11, null, 0, v11, s25
        v_add_co_ci_u32_e64 v11, null, 0, v11, s32
        v_add_co_ci_u32_e64 v11, null, 0, v11, s33
        v_add_co_ci_u32_e64 v11, null, 0, v11, s34
        v_add_co_ci_u32_e64 v11, null, 0, v11, s35
        ds_load_b128 v[24:27], v12 offset:18640
        ds_load_b128 v[28:31], v12 offset:18656
        ds_load_b128 v[32:35], v12 offset:18672
        ds_load_b128 v[36:39], v12 offset:18688
        s_wait_dscnt 0x0
        v_cmp_gt_u64_e64 s2, v[24:25], v[8:9]
        v_cmp_gt_u64_e64 s3, v[26:27], v[8:9]
        v_cmp_gt_u64_e64 s24, v[28:29], v[8:9]
        v_cmp_gt_u64_e64 s25, v[30:31], v[8:9]
        v_cmp_gt_u64_e64 s32, v[32:33], v[8:9]
        v_cmp_gt_u64_e64 s33, v[34:35], v[8:9]
        v_cmp_gt_u64_e64 s34, v[36:37], v[8:9]
        v_cmp_gt_u64_e64 s35, v[38:39], v[8:9]
        s_wait_alu 0xf1ff
        v_add_co_ci_u32_e64 v11, null, 0, v11, s2
        v_add_co_ci_u32_e64 v11, null, 0, v11, s3
        v_add_co_ci_u32_e64 v11, null, 0, v11, s24
        v_add_co_ci_u32_e64 v11, null, 0, v11, s25
        v_add_co_ci_u32_e64 v11, null, 0, v11, s32
        v_add_co_ci_u32_e64 v11, null, 0, v11, s33
        v_add_co_ci_u32_e64 v11, null, 0, v11, s34
        v_add_co_ci_u32_e64 v11, null, 0, v11, s35
        ds_load_b128 v[24:27], v12 offset:18704
        ds_load_b128 v[28:31], v12 offset:18720
        ds_load_b128 v[32:35], v12 offset:18736
        ds_load_b128 v[36:39], v12 offset:18752
        s_wait_dscnt 0x0
        v_cmp_gt_u64_e64 s2, v[24:25], v[8:9]
        v_cmp_gt_u64_e64 s3, v[26:27], v[8:9]
        v_cmp_gt_u64_e64 s24, v[28:29], v[8:9]
        v_cmp_gt_u64_e64 s25, v[30:31], v[8:9]
        v_cmp_gt_u64_e64 s32, v[32:33], v[8:9]
        v_cmp_gt_u64_e64 s33, v[34:35], v[8:9]
        v_cmp_gt_u64_e64 s34, v[36:37], v[8:9]
        v_cmp_gt_u64_e64 s35, v[38:39], v[8:9]
        s_wait_alu 0xf1ff
        v_add_co_ci_u32_e64 v11, null, 0, v11, s2
        v_add_co_ci_u32_e64 v11, null, 0, v11, s3
        v_add_co_ci_u32_e64 v11, null, 0, v11, s24
        v_add_co_ci_u32_e64 v11, null, 0, v11, s25
        v_add_co_ci_u32_e64 v11, null, 0, v11, s32
        v_add_co_ci_u32_e64 v11, null, 0, v11, s33
        v_add_co_ci_u32_e64 v11, null, 0, v11, s34
        v_add_co_ci_u32_e64 v11, null, 0, v11, s35
        ds_load_b128 v[24:27], v12 offset:18768
        ds_load_b128 v[28:31], v12 offset:18784
        ds_load_b128 v[32:35], v12 offset:18800
        ds_load_b128 v[36:39], v12 offset:18816
        s_wait_dscnt 0x0
        v_cmp_gt_u64_e64 s2, v[24:25], v[8:9]
        v_cmp_gt_u64_e64 s3, v[26:27], v[8:9]
        v_cmp_gt_u64_e64 s24, v[28:29], v[8:9]
        v_cmp_gt_u64_e64 s25, v[30:31], v[8:9]
        v_cmp_gt_u64_e64 s32, v[32:33], v[8:9]
        v_cmp_gt_u64_e64 s33, v[34:35], v[8:9]
        v_cmp_gt_u64_e64 s34, v[36:37], v[8:9]
        v_cmp_gt_u64_e64 s35, v[38:39], v[8:9]
        s_wait_alu 0xf1ff
        v_add_co_ci_u32_e64 v11, null, 0, v11, s2
        v_add_co_ci_u32_e64 v11, null, 0, v11, s3
        v_add_co_ci_u32_e64 v11, null, 0, v11, s24
        v_add_co_ci_u32_e64 v11, null, 0, v11, s25
        v_add_co_ci_u32_e64 v11, null, 0, v11, s32
        v_add_co_ci_u32_e64 v11, null, 0, v11, s33
        v_add_co_ci_u32_e64 v11, null, 0, v11, s34
        v_add_co_ci_u32_e64 v11, null, 0, v11, s35
        ds_load_b128 v[24:27], v12 offset:18832
        ds_load_b128 v[28:31], v12 offset:18848
        ds_load_b128 v[32:35], v12 offset:18864
        ds_load_b128 v[36:39], v12 offset:18880
        s_wait_dscnt 0x0
        v_cmp_gt_u64_e64 s2, v[24:25], v[8:9]
        v_cmp_gt_u64_e64 s3, v[26:27], v[8:9]
        v_cmp_gt_u64_e64 s24, v[28:29], v[8:9]
        v_cmp_gt_u64_e64 s25, v[30:31], v[8:9]
        v_cmp_gt_u64_e64 s32, v[32:33], v[8:9]
        v_cmp_gt_u64_e64 s33, v[34:35], v[8:9]
        v_cmp_gt_u64_e64 s34, v[36:37], v[8:9]
        v_cmp_gt_u64_e64 s35, v[38:39], v[8:9]
        s_wait_alu 0xf1ff
        v_add_co_ci_u32_e64 v11, null, 0, v11, s2
        v_add_co_ci_u32_e64 v11, null, 0, v11, s3
        v_add_co_ci_u32_e64 v11, null, 0, v11, s24
        v_add_co_ci_u32_e64 v11, null, 0, v11, s25
        v_add_co_ci_u32_e64 v11, null, 0, v11, s32
        v_add_co_ci_u32_e64 v11, null, 0, v11, s33
        v_add_co_ci_u32_e64 v11, null, 0, v11, s34
        v_add_co_ci_u32_e64 v11, null, 0, v11, s35
        ds_load_b128 v[24:27], v12 offset:18896
        ds_load_b128 v[28:31], v12 offset:18912
        ds_load_b128 v[32:35], v12 offset:18928
        ds_load_b128 v[36:39], v12 offset:18944
        s_wait_dscnt 0x0
        v_cmp_gt_u64_e64 s2, v[24:25], v[8:9]
        v_cmp_gt_u64_e64 s3, v[26:27], v[8:9]
        v_cmp_gt_u64_e64 s24, v[28:29], v[8:9]
        v_cmp_gt_u64_e64 s25, v[30:31], v[8:9]
        v_cmp_gt_u64_e64 s32, v[32:33], v[8:9]
        v_cmp_gt_u64_e64 s33, v[34:35], v[8:9]
        v_cmp_gt_u64_e64 s34, v[36:37], v[8:9]
        v_cmp_gt_u64_e64 s35, v[38:39], v[8:9]
        s_wait_alu 0xf1ff
        v_add_co_ci_u32_e64 v11, null, 0, v11, s2
        v_add_co_ci_u32_e64 v11, null, 0, v11, s3
        v_add_co_ci_u32_e64 v11, null, 0, v11, s24
        v_add_co_ci_u32_e64 v11, null, 0, v11, s25
        v_add_co_ci_u32_e64 v11, null, 0, v11, s32
        v_add_co_ci_u32_e64 v11, null, 0, v11, s33
        v_add_co_ci_u32_e64 v11, null, 0, v11, s34
        v_add_co_ci_u32_e64 v11, null, 0, v11, s35
        ds_load_b128 v[24:27], v12 offset:18960
        ds_load_b128 v[28:31], v12 offset:18976
        ds_load_b128 v[32:35], v12 offset:18992
        ds_load_b128 v[36:39], v12 offset:19008
        s_wait_dscnt 0x0
        v_cmp_gt_u64_e64 s2, v[24:25], v[8:9]
        v_cmp_gt_u64_e64 s3, v[26:27], v[8:9]
        v_cmp_gt_u64_e64 s24, v[28:29], v[8:9]
        v_cmp_gt_u64_e64 s25, v[30:31], v[8:9]
        v_cmp_gt_u64_e64 s32, v[32:33], v[8:9]
        v_cmp_gt_u64_e64 s33, v[34:35], v[8:9]
        v_cmp_gt_u64_e64 s34, v[36:37], v[8:9]
        v_cmp_gt_u64_e64 s35, v[38:39], v[8:9]
        s_wait_alu 0xf1ff
        v_add_co_ci_u32_e64 v11, null, 0, v11, s2
        v_add_co_ci_u32_e64 v11, null, 0, v11, s3
        v_add_co_ci_u32_e64 v11, null, 0, v11, s24
        v_add_co_ci_u32_e64 v11, null, 0, v11, s25
        v_add_co_ci_u32_e64 v11, null, 0, v11, s32
        v_add_co_ci_u32_e64 v11, null, 0, v11, s33
        v_add_co_ci_u32_e64 v11, null, 0, v11, s34
        v_add_co_ci_u32_e64 v11, null, 0, v11, s35
        ds_load_b128 v[24:27], v12 offset:19024
        ds_load_b128 v[28:31], v12 offset:19040
        ds_load_b128 v[32:35], v12 offset:19056
        ds_load_b128 v[36:39], v12 offset:19072
        s_wait_dscnt 0x0
        v_cmp_gt_u64_e64 s2, v[24:25], v[8:9]
        v_cmp_gt_u64_e64 s3, v[26:27], v[8:9]
        v_cmp_gt_u64_e64 s24, v[28:29], v[8:9]
        v_cmp_gt_u64_e64 s25, v[30:31], v[8:9]
        v_cmp_gt_u64_e64 s32, v[32:33], v[8:9]
        v_cmp_gt_u64_e64 s33, v[34:35], v[8:9]
        v_cmp_gt_u64_e64 s34, v[36:37], v[8:9]
        v_cmp_gt_u64_e64 s35, v[38:39], v[8:9]
        s_wait_alu 0xf1ff
        v_add_co_ci_u32_e64 v11, null, 0, v11, s2
        v_add_co_ci_u32_e64 v11, null, 0, v11, s3
        v_add_co_ci_u32_e64 v11, null, 0, v11, s24
        v_add_co_ci_u32_e64 v11, null, 0, v11, s25
        v_add_co_ci_u32_e64 v11, null, 0, v11, s32
        v_add_co_ci_u32_e64 v11, null, 0, v11, s33
        v_add_co_ci_u32_e64 v11, null, 0, v11, s34
        v_add_co_ci_u32_e64 v11, null, 0, v11, s35
        ds_load_b128 v[24:27], v12 offset:19088
        ds_load_b128 v[28:31], v12 offset:19104
        ds_load_b128 v[32:35], v12 offset:19120
        ds_load_b128 v[36:39], v12 offset:19136
        s_wait_dscnt 0x0
        v_cmp_gt_u64_e64 s2, v[24:25], v[8:9]
        v_cmp_gt_u64_e64 s3, v[26:27], v[8:9]
        v_cmp_gt_u64_e64 s24, v[28:29], v[8:9]
        v_cmp_gt_u64_e64 s25, v[30:31], v[8:9]
        v_cmp_gt_u64_e64 s32, v[32:33], v[8:9]
        v_cmp_gt_u64_e64 s33, v[34:35], v[8:9]
        v_cmp_gt_u64_e64 s34, v[36:37], v[8:9]
        v_cmp_gt_u64_e64 s35, v[38:39], v[8:9]
        s_wait_alu 0xf1ff
        v_add_co_ci_u32_e64 v11, null, 0, v11, s2
        v_add_co_ci_u32_e64 v11, null, 0, v11, s3
        v_add_co_ci_u32_e64 v11, null, 0, v11, s24
        v_add_co_ci_u32_e64 v11, null, 0, v11, s25
        v_add_co_ci_u32_e64 v11, null, 0, v11, s32
        v_add_co_ci_u32_e64 v11, null, 0, v11, s33
        v_add_co_ci_u32_e64 v11, null, 0, v11, s34
        v_add_co_ci_u32_e64 v11, null, 0, v11, s35
        ds_load_b128 v[24:27], v12 offset:19152
        ds_load_b128 v[28:31], v12 offset:19168
        ds_load_b128 v[32:35], v12 offset:19184
        ds_load_b128 v[36:39], v12 offset:19200
        s_wait_dscnt 0x0
        v_cmp_gt_u64_e64 s2, v[24:25], v[8:9]
        v_cmp_gt_u64_e64 s3, v[26:27], v[8:9]
        v_cmp_gt_u64_e64 s24, v[28:29], v[8:9]
        v_cmp_gt_u64_e64 s25, v[30:31], v[8:9]
        v_cmp_gt_u64_e64 s32, v[32:33], v[8:9]
        v_cmp_gt_u64_e64 s33, v[34:35], v[8:9]
        v_cmp_gt_u64_e64 s34, v[36:37], v[8:9]
        v_cmp_gt_u64_e64 s35, v[38:39], v[8:9]
        s_wait_alu 0xf1ff
        v_add_co_ci_u32_e64 v11, null, 0, v11, s2
        v_add_co_ci_u32_e64 v11, null, 0, v11, s3
        v_add_co_ci_u32_e64 v11, null, 0, v11, s24
        v_add_co_ci_u32_e64 v11, null, 0, v11, s25
        v_add_co_ci_u32_e64 v11, null, 0, v11, s32
        v_add_co_ci_u32_e64 v11, null, 0, v11, s33
        v_add_co_ci_u32_e64 v11, null, 0, v11, s34
        v_add_co_ci_u32_e64 v11, null, 0, v11, s35
        ds_load_b128 v[24:27], v12 offset:19216
        ds_load_b128 v[28:31], v12 offset:19232
        ds_load_b128 v[32:35], v12 offset:19248
        ds_load_b128 v[36:39], v12 offset:19264
        s_wait_dscnt 0x0
        v_cmp_gt_u64_e64 s2, v[24:25], v[8:9]
        v_cmp_gt_u64_e64 s3, v[26:27], v[8:9]
        v_cmp_gt_u64_e64 s24, v[28:29], v[8:9]
        v_cmp_gt_u64_e64 s25, v[30:31], v[8:9]
        v_cmp_gt_u64_e64 s32, v[32:33], v[8:9]
        v_cmp_gt_u64_e64 s33, v[34:35], v[8:9]
        v_cmp_gt_u64_e64 s34, v[36:37], v[8:9]
        v_cmp_gt_u64_e64 s35, v[38:39], v[8:9]
        s_wait_alu 0xf1ff
        v_add_co_ci_u32_e64 v11, null, 0, v11, s2
        v_add_co_ci_u32_e64 v11, null, 0, v11, s3
        v_add_co_ci_u32_e64 v11, null, 0, v11, s24
        v_add_co_ci_u32_e64 v11, null, 0, v11, s25
        v_add_co_ci_u32_e64 v11, null, 0, v11, s32
        v_add_co_ci_u32_e64 v11, null, 0, v11, s33
        v_add_co_ci_u32_e64 v11, null, 0, v11, s34
        v_add_co_ci_u32_e64 v11, null, 0, v11, s35
        ds_load_b128 v[24:27], v12 offset:19280
        ds_load_b128 v[28:31], v12 offset:19296
        ds_load_b128 v[32:35], v12 offset:19312
        ds_load_b128 v[36:39], v12 offset:19328
        s_wait_dscnt 0x0
        v_cmp_gt_u64_e64 s2, v[24:25], v[8:9]
        v_cmp_gt_u64_e64 s3, v[26:27], v[8:9]
        v_cmp_gt_u64_e64 s24, v[28:29], v[8:9]
        v_cmp_gt_u64_e64 s25, v[30:31], v[8:9]
        v_cmp_gt_u64_e64 s32, v[32:33], v[8:9]
        v_cmp_gt_u64_e64 s33, v[34:35], v[8:9]
        v_cmp_gt_u64_e64 s34, v[36:37], v[8:9]
        v_cmp_gt_u64_e64 s35, v[38:39], v[8:9]
        s_wait_alu 0xf1ff
        v_add_co_ci_u32_e64 v11, null, 0, v11, s2
        v_add_co_ci_u32_e64 v11, null, 0, v11, s3
        v_add_co_ci_u32_e64 v11, null, 0, v11, s24
        v_add_co_ci_u32_e64 v11, null, 0, v11, s25
        v_add_co_ci_u32_e64 v11, null, 0, v11, s32
        v_add_co_ci_u32_e64 v11, null, 0, v11, s33
        v_add_co_ci_u32_e64 v11, null, 0, v11, s34
        v_add_co_ci_u32_e64 v11, null, 0, v11, s35
        ds_load_b128 v[24:27], v12 offset:19344
        ds_load_b128 v[28:31], v12 offset:19360
        ds_load_b128 v[32:35], v12 offset:19376
        ds_load_b128 v[36:39], v12 offset:19392
        s_wait_dscnt 0x0
        v_cmp_gt_u64_e64 s2, v[24:25], v[8:9]
        v_cmp_gt_u64_e64 s3, v[26:27], v[8:9]
        v_cmp_gt_u64_e64 s24, v[28:29], v[8:9]
        v_cmp_gt_u64_e64 s25, v[30:31], v[8:9]
        v_cmp_gt_u64_e64 s32, v[32:33], v[8:9]
        v_cmp_gt_u64_e64 s33, v[34:35], v[8:9]
        v_cmp_gt_u64_e64 s34, v[36:37], v[8:9]
        v_cmp_gt_u64_e64 s35, v[38:39], v[8:9]
        s_wait_alu 0xf1ff
        v_add_co_ci_u32_e64 v11, null, 0, v11, s2
        v_add_co_ci_u32_e64 v11, null, 0, v11, s3
        v_add_co_ci_u32_e64 v11, null, 0, v11, s24
        v_add_co_ci_u32_e64 v11, null, 0, v11, s25
        v_add_co_ci_u32_e64 v11, null, 0, v11, s32
        v_add_co_ci_u32_e64 v11, null, 0, v11, s33
        v_add_co_ci_u32_e64 v11, null, 0, v11, s34
        v_add_co_ci_u32_e64 v11, null, 0, v11, s35
        ds_load_b128 v[24:27], v12 offset:19408
        ds_load_b128 v[28:31], v12 offset:19424
        ds_load_b128 v[32:35], v12 offset:19440
        ds_load_b128 v[36:39], v12 offset:19456
        s_wait_dscnt 0x0
        v_cmp_gt_u64_e64 s2, v[24:25], v[8:9]
        v_cmp_gt_u64_e64 s3, v[26:27], v[8:9]
        v_cmp_gt_u64_e64 s24, v[28:29], v[8:9]
        v_cmp_gt_u64_e64 s25, v[30:31], v[8:9]
        v_cmp_gt_u64_e64 s32, v[32:33], v[8:9]
        v_cmp_gt_u64_e64 s33, v[34:35], v[8:9]
        v_cmp_gt_u64_e64 s34, v[36:37], v[8:9]
        v_cmp_gt_u64_e64 s35, v[38:39], v[8:9]
        s_wait_alu 0xf1ff
        v_add_co_ci_u32_e64 v11, null, 0, v11, s2
        v_add_co_ci_u32_e64 v11, null, 0, v11, s3
        v_add_co_ci_u32_e64 v11, null, 0, v11, s24
        v_add_co_ci_u32_e64 v11, null, 0, v11, s25
        v_add_co_ci_u32_e64 v11, null, 0, v11, s32
        v_add_co_ci_u32_e64 v11, null, 0, v11, s33
        v_add_co_ci_u32_e64 v11, null, 0, v11, s34
        v_add_co_ci_u32_e64 v11, null, 0, v11, s35
        ds_load_b128 v[24:27], v12 offset:19472
        ds_load_b128 v[28:31], v12 offset:19488
        ds_load_b128 v[32:35], v12 offset:19504
        ds_load_b128 v[36:39], v12 offset:19520
        s_wait_dscnt 0x0
        v_cmp_gt_u64_e64 s2, v[24:25], v[8:9]
        v_cmp_gt_u64_e64 s3, v[26:27], v[8:9]
        v_cmp_gt_u64_e64 s24, v[28:29], v[8:9]
        v_cmp_gt_u64_e64 s25, v[30:31], v[8:9]
        v_cmp_gt_u64_e64 s32, v[32:33], v[8:9]
        v_cmp_gt_u64_e64 s33, v[34:35], v[8:9]
        v_cmp_gt_u64_e64 s34, v[36:37], v[8:9]
        v_cmp_gt_u64_e64 s35, v[38:39], v[8:9]
        s_wait_alu 0xf1ff
        v_add_co_ci_u32_e64 v11, null, 0, v11, s2
        v_add_co_ci_u32_e64 v11, null, 0, v11, s3
        v_add_co_ci_u32_e64 v11, null, 0, v11, s24
        v_add_co_ci_u32_e64 v11, null, 0, v11, s25
        v_add_co_ci_u32_e64 v11, null, 0, v11, s32
        v_add_co_ci_u32_e64 v11, null, 0, v11, s33
        v_add_co_ci_u32_e64 v11, null, 0, v11, s34
        v_add_co_ci_u32_e64 v11, null, 0, v11, s35
        ds_store_b32 v7, v11 offset:19552
        v_cmp_eq_u32 vcc_lo, 0, v11
        s_and_saveexec_b32 s31, vcc_lo
        ds_store_b32 v12, v5 offset:20592
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s31
.Lrank_done:
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s30
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait 0xffff
        // the flag's tail over the chosen experts alone; without it the full tail below
        s_bitcmp1_b32 s11, 0
        s_cbranch_scc0 .Lchosen_skipped
        // each chosen lane: its exponential, its index at its rank
        v_cmp_gt_u32 vcc_lo, 256, v0
        s_and_saveexec_b32 s30, vcc_lo
        s_cbranch_execz .Lchosen_exp_done
        // every expert lane's rank in v23: the exponential takes v11
        v_mov_b32 v23, v11
        v_cmp_gt_u32 vcc_lo, 8, v23
        s_and_b32 exec_lo, exec_lo, vcc_lo
        s_cbranch_execz .Lchosen_exp_done
        v_mov_b32 v12, 0
        ds_load_b32 v13, v12 offset:20592
        s_wait_dscnt 0x0
        v_sub_f32 v5, v5, v13
        v_cvt_f64_f32 v[6:7], v5
        // tenta-exp: the special cases' masks (NaN, above the overflow, below the underflow bound)
        v_cmp_u_f64_e64 s34, v[6:7], v[6:7]
        v_cmp_lt_f64_e64 s35, s[46:47], v[6:7]
        v_cmp_gt_f64_e64 s36, s[48:49], v[6:7]
        // k = floor(x * INV_LN2 + 0.5)
        v_mul_f64 v[8:9], s[40:41], v[6:7]
        v_add_f64 v[8:9], 0.5, v[8:9]
        v_floor_f64 v[8:9], v[8:9]
        v_cvt_i32_f64 v11, v[8:9]
        // r = (x - k * LN2_HI) - k * LN2_LO
        v_mul_f64 v[12:13], s[42:43], v[8:9]
        v_add_f64 v[12:13], v[6:7], -v[12:13]
        v_mul_f64 v[14:15], s[44:45], v[8:9]
        v_add_f64 v[12:13], v[12:13], -v[14:15]
        // Horner from c13 down: p = c13, then p = p * r + c for c12 ... c0
        v_mov_b32 v14, s76
        v_mov_b32 v15, s77
        v_mul_f64 v[14:15], v[14:15], v[12:13]
        v_add_f64 v[14:15], s[74:75], v[14:15]
        v_mul_f64 v[14:15], v[14:15], v[12:13]
        v_add_f64 v[14:15], s[72:73], v[14:15]
        v_mul_f64 v[14:15], v[14:15], v[12:13]
        v_add_f64 v[14:15], s[70:71], v[14:15]
        v_mul_f64 v[14:15], v[14:15], v[12:13]
        v_add_f64 v[14:15], s[68:69], v[14:15]
        v_mul_f64 v[14:15], v[14:15], v[12:13]
        v_add_f64 v[14:15], s[66:67], v[14:15]
        v_mul_f64 v[14:15], v[14:15], v[12:13]
        v_add_f64 v[14:15], s[64:65], v[14:15]
        v_mul_f64 v[14:15], v[14:15], v[12:13]
        v_add_f64 v[14:15], s[62:63], v[14:15]
        v_mul_f64 v[14:15], v[14:15], v[12:13]
        v_add_f64 v[14:15], s[60:61], v[14:15]
        v_mul_f64 v[14:15], v[14:15], v[12:13]
        v_add_f64 v[14:15], s[58:59], v[14:15]
        v_mul_f64 v[14:15], v[14:15], v[12:13]
        v_add_f64 v[14:15], s[56:57], v[14:15]
        v_mul_f64 v[14:15], v[14:15], v[12:13]
        v_add_f64 v[14:15], s[54:55], v[14:15]
        v_mul_f64 v[14:15], v[14:15], v[12:13]
        v_add_f64 v[14:15], s[52:53], v[14:15]
        v_mul_f64 v[14:15], v[14:15], v[12:13]
        v_add_f64 v[14:15], s[50:51], v[14:15]
        // the scaling: v16 = a, v17 = b, then p = (p * 2^a) * 2^b
        v_mov_b32 v16, v11
        v_mov_b32 v17, 0
        v_mov_b32 v18, 0x3ff
        v_add_nc_u32 v22, 0xfffffc01, v11
        v_cmp_lt_i32 vcc_lo, 0x3ff, v11
        v_cndmask_b32 v16, v16, v18, vcc_lo
        v_cndmask_b32 v17, v17, v22, vcc_lo
        v_mov_b32 v18, 0xfffffc18
        v_add_nc_u32 v22, 0x3e8, v11
        v_cmp_gt_i32 vcc_lo, 0xfffffc03, v11
        s_wait_alu 0xfffd
        v_cndmask_b32 v16, v16, v22, vcc_lo
        v_cndmask_b32 v17, v17, v18, vcc_lo
        // 2^a and 2^b from their exponent bits
        v_add_nc_u32 v16, 0x3ff, v16
        v_lshlrev_b32 v19, 20, v16
        v_mov_b32 v18, 0
        v_add_nc_u32 v17, 0x3ff, v17
        v_lshlrev_b32 v21, 20, v17
        v_mov_b32 v20, 0
        v_mul_f64 v[14:15], v[14:15], v[18:19]
        v_mul_f64 v[14:15], v[14:15], v[20:21]
        // below the underflow bound +0, above the overflow bound +inf, NaN itself
        v_cndmask_b32_e64 v14, v14, 0, s36
        v_cndmask_b32_e64 v15, v15, 0, s36
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v14, v14, 0, s35
        v_mov_b32 v22, 0x7ff00000
        v_cndmask_b32_e64 v15, v15, v22, s35
        v_cndmask_b32_e64 v14, v14, v6, s34
        v_cndmask_b32_e64 v15, v15, v7, s34
        v_cvt_f32_f64 v24, v[14:15]
        v_lshlrev_b32 v7, 2, v23
        ds_store_b32 v7, v0 offset:16448
.Lchosen_exp_done:
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s30
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait 0xffff
        // each chosen lane: its slot, the chosen indices below its own, and its exponential there
        v_cmp_gt_u32 vcc_lo, 256, v0
        s_and_saveexec_b32 s30, vcc_lo
        s_cbranch_execz .Lchosen_slot_done
        v_cmp_gt_u32 vcc_lo, 8, v23
        s_and_b32 exec_lo, exec_lo, vcc_lo
        s_cbranch_execz .Lchosen_slot_done
        v_mov_b32 v12, 0
        ds_load_b128 v[28:31], v12 offset:16448
        ds_load_b128 v[32:35], v12 offset:16464
        s_wait_dscnt 0x0
        v_mov_b32 v27, 0
        v_cmp_lt_u32 vcc_lo, v28, v0
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, 1, vcc_lo
        v_add_nc_u32 v27, v27, v60
        v_cmp_lt_u32 vcc_lo, v29, v0
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, 1, vcc_lo
        v_add_nc_u32 v27, v27, v60
        v_cmp_lt_u32 vcc_lo, v30, v0
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, 1, vcc_lo
        v_add_nc_u32 v27, v27, v60
        v_cmp_lt_u32 vcc_lo, v31, v0
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, 1, vcc_lo
        v_add_nc_u32 v27, v27, v60
        v_cmp_lt_u32 vcc_lo, v32, v0
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, 1, vcc_lo
        v_add_nc_u32 v27, v27, v60
        v_cmp_lt_u32 vcc_lo, v33, v0
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, 1, vcc_lo
        v_add_nc_u32 v27, v27, v60
        v_cmp_lt_u32 vcc_lo, v34, v0
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, 1, vcc_lo
        v_add_nc_u32 v27, v27, v60
        v_cmp_lt_u32 vcc_lo, v35, v0
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, 1, vcc_lo
        v_add_nc_u32 v27, v27, v60
        v_lshlrev_b32 v7, 2, v27
        ds_store_b32 v7, v24 offset:16480
.Lchosen_slot_done:
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s30
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait 0xffff
        // each chosen lane: Z the chosen ones' sum in ascending index from +0, p = e / Z, w = p * scale
        v_cmp_gt_u32 vcc_lo, 256, v0
        s_and_saveexec_b32 s30, vcc_lo
        s_cbranch_execz .Lchosen_done
        v_cmp_gt_u32 vcc_lo, 8, v23
        s_and_b32 exec_lo, exec_lo, vcc_lo
        s_cbranch_execz .Lchosen_done
        v_mov_b32 v12, 0
        ds_load_b128 v[28:31], v12 offset:16480
        ds_load_b128 v[32:35], v12 offset:16496
        s_wait_dscnt 0x0
        v_mov_b32 v61, 0
        v_add_f32 v61, v61, v28
        v_add_f32 v61, v61, v29
        v_add_f32 v61, v61, v30
        v_add_f32 v61, v61, v31
        v_add_f32 v61, v61, v32
        v_add_f32 v61, v61, v33
        v_add_f32 v61, v61, v34
        v_add_f32 v61, v61, v35
        v_div_scale_f32 v63, null, v61, v61, v24
        v_rcp_f32 v64, v63
        v_xor_b32 v63, 0x80000000, v63
        v_fma_f32 v65, v63, v64, 1.0
        v_fmac_f32 v64, v65, v64
        v_div_scale_f32 v65, vcc_lo, v24, v61, v24
        v_mul_f32 v66, v65, v64
        v_fma_f32 v67, v63, v66, v65
        v_fmac_f32 v66, v67, v64
        v_fmac_f32 v65, v63, v66
        s_wait_alu 0xfffd
        v_div_fmas_f32 v63, v65, v64, v66
        v_div_fixup_f32 v62, v63, v61, v24
        v_mul_f32 v62, s12, v62
        s_lshl_b32 s21, s16, 6
        v_lshlrev_b32 v63, 2, v27
        s_wait_alu 0xfffe
        v_add_nc_u32 v63, s21, v63
        global_store_dword v63, v0, s[4:5]
        global_store_dword v63, v62, s[4:5] offset:32
        // a one-row pass's sort: this slot's tile, its pair's sorted row and the row's pair
        s_load_dwordx8 s[80:87], s[0:1], 0x40
        s_load_dword s88, s[0:1], 0x60
        s_wait_kmcnt 0x0
        s_cmp_eq_u64 s[80:81], 0
        s_cbranch_scc1 .Lchosen_done
        // the pair p = row * 8 + slot is tile p (a pair a tile, row-major)
        s_lshl_b32 s89, s16, 3
        v_add_nc_u32 v66, s89, v27
        v_lshlrev_b32 v63, 2, v66
        global_store_dword v63, v0, s[80:81]
        v_lshlrev_b32 v64, 4, v66
        global_store_dword v63, v64, s[84:85]
        v_lshlrev_b32 v65, 2, v64
        global_store_dword v65, v66, s[82:83]
.Lchosen_done:
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s30
        s_load_dwordx8 s[80:87], s[0:1], 0x40
        s_load_dword s88, s[0:1], 0x60
        s_wait_kmcnt 0x0
        s_cmp_eq_u64 s[80:81], 0
        s_cbranch_scc1 .Lsorted
        // an expert's count: one where chosen (its rank below eight), zero elsewhere; no counts at zero (a pass
        // of several rows, each row's workgroup laying out its own pairs, writes only those)
        v_lshlrev_b32 v61, 2, v0
        s_cmp_eq_u64 s[86:87], 0
        s_cbranch_scc1 .Lcounted
        v_cmp_gt_u32 vcc_lo, 256, v0
        s_and_saveexec_b32 s31, vcc_lo
        v_cmp_gt_u32 vcc_lo, 8, v23
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, 1, vcc_lo
        global_store_dword v61, v60, s[86:87]
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s31
.Lcounted:
        // the table past the eight chosen tiles empty, to its length
        v_mov_b32 v62, -1
        v_cmp_le_u32 vcc_lo, 8, v0
        v_cmp_gt_u32_e64 s32, s88, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s31, s32
        global_store_dword v61, v62, s[80:81]
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s31
        // every sorted row but the chosen tiles' first a padding row, to the table's rows
        s_lshl_b32 s33, s88, 4
        s_wait_alu 0xfffe
        v_cmp_gt_u32_e64 s32, s33, v0
        v_and_b32 v60, 15, v0
        v_cmp_ne_u32 vcc_lo, 0, v60
        s_mov_b32 s34, vcc_lo
        v_cmp_le_u32 vcc_lo, 128, v0
        s_wait_alu 0xfffe
        s_or_b32 s34, s34, vcc_lo
        s_wait_alu 0xfffe
        s_and_b32 s32, s32, s34
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s31, s32
        global_store_dword v61, v62, s[82:83]
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s31
.Lsorted:
        s_endpgm
.Lchosen_skipped:
        // e = f32(tenta-exp(f64(f32(logit - m)))) of every expert
        v_cmp_gt_u32 vcc_lo, 256, v0
        s_and_saveexec_b32 s30, vcc_lo
        s_cbranch_execz .Lexp_done
        v_mov_b32 v23, v11
        v_mov_b32 v12, 0
        ds_load_b32 v13, v12 offset:20592
        s_wait_dscnt 0x0
        v_sub_f32 v5, v5, v13
        v_cvt_f64_f32 v[6:7], v5
        // tenta-exp: the special cases' masks (NaN, above the overflow, below the underflow bound)
        v_cmp_u_f64_e64 s34, v[6:7], v[6:7]
        v_cmp_lt_f64_e64 s35, s[46:47], v[6:7]
        v_cmp_gt_f64_e64 s36, s[48:49], v[6:7]
        // k = floor(x * INV_LN2 + 0.5)
        v_mul_f64 v[8:9], s[40:41], v[6:7]
        v_add_f64 v[8:9], 0.5, v[8:9]
        v_floor_f64 v[8:9], v[8:9]
        v_cvt_i32_f64 v11, v[8:9]
        // r = (x - k * LN2_HI) - k * LN2_LO
        v_mul_f64 v[12:13], s[42:43], v[8:9]
        v_add_f64 v[12:13], v[6:7], -v[12:13]
        v_mul_f64 v[14:15], s[44:45], v[8:9]
        v_add_f64 v[12:13], v[12:13], -v[14:15]
        // Horner from c13 down: p = c13, then p = p * r + c for c12 ... c0
        v_mov_b32 v14, s76
        v_mov_b32 v15, s77
        v_mul_f64 v[14:15], v[14:15], v[12:13]
        v_add_f64 v[14:15], s[74:75], v[14:15]
        v_mul_f64 v[14:15], v[14:15], v[12:13]
        v_add_f64 v[14:15], s[72:73], v[14:15]
        v_mul_f64 v[14:15], v[14:15], v[12:13]
        v_add_f64 v[14:15], s[70:71], v[14:15]
        v_mul_f64 v[14:15], v[14:15], v[12:13]
        v_add_f64 v[14:15], s[68:69], v[14:15]
        v_mul_f64 v[14:15], v[14:15], v[12:13]
        v_add_f64 v[14:15], s[66:67], v[14:15]
        v_mul_f64 v[14:15], v[14:15], v[12:13]
        v_add_f64 v[14:15], s[64:65], v[14:15]
        v_mul_f64 v[14:15], v[14:15], v[12:13]
        v_add_f64 v[14:15], s[62:63], v[14:15]
        v_mul_f64 v[14:15], v[14:15], v[12:13]
        v_add_f64 v[14:15], s[60:61], v[14:15]
        v_mul_f64 v[14:15], v[14:15], v[12:13]
        v_add_f64 v[14:15], s[58:59], v[14:15]
        v_mul_f64 v[14:15], v[14:15], v[12:13]
        v_add_f64 v[14:15], s[56:57], v[14:15]
        v_mul_f64 v[14:15], v[14:15], v[12:13]
        v_add_f64 v[14:15], s[54:55], v[14:15]
        v_mul_f64 v[14:15], v[14:15], v[12:13]
        v_add_f64 v[14:15], s[52:53], v[14:15]
        v_mul_f64 v[14:15], v[14:15], v[12:13]
        v_add_f64 v[14:15], s[50:51], v[14:15]
        // the scaling: v16 = a, v17 = b, then p = (p * 2^a) * 2^b
        v_mov_b32 v16, v11
        v_mov_b32 v17, 0
        v_mov_b32 v18, 0x3ff
        v_add_nc_u32 v22, 0xfffffc01, v11
        v_cmp_lt_i32 vcc_lo, 0x3ff, v11
        v_cndmask_b32 v16, v16, v18, vcc_lo
        v_cndmask_b32 v17, v17, v22, vcc_lo
        v_mov_b32 v18, 0xfffffc18
        v_add_nc_u32 v22, 0x3e8, v11
        v_cmp_gt_i32 vcc_lo, 0xfffffc03, v11
        s_wait_alu 0xfffd
        v_cndmask_b32 v16, v16, v22, vcc_lo
        v_cndmask_b32 v17, v17, v18, vcc_lo
        // 2^a and 2^b from their exponent bits
        v_add_nc_u32 v16, 0x3ff, v16
        v_lshlrev_b32 v19, 20, v16
        v_mov_b32 v18, 0
        v_add_nc_u32 v17, 0x3ff, v17
        v_lshlrev_b32 v21, 20, v17
        v_mov_b32 v20, 0
        v_mul_f64 v[14:15], v[14:15], v[18:19]
        v_mul_f64 v[14:15], v[14:15], v[20:21]
        // below the underflow bound +0, above the overflow bound +inf, NaN itself
        v_cndmask_b32_e64 v14, v14, 0, s36
        v_cndmask_b32_e64 v15, v15, 0, s36
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v14, v14, 0, s35
        v_mov_b32 v22, 0x7ff00000
        v_cndmask_b32_e64 v15, v15, v22, s35
        v_cndmask_b32_e64 v14, v14, v6, s34
        v_cndmask_b32_e64 v15, v15, v7, s34
        v_cvt_f32_f64 v24, v[14:15]
        v_lshlrev_b32 v7, 2, v0
        ds_store_b32 v7, v24 offset:20656
.Lexp_done:
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s30
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait 0xffff
        // Every lane folds the same sums from +0 in ascending expert index: Z over every
        // expert (v25) and over the chosen (v26, a skipped term adds +0, exact on a sum that
        // is never -0); v27 = the chosen experts below this lane's, its slot.
        v_cmp_gt_u32 vcc_lo, 256, v0
        s_and_saveexec_b32 s30, vcc_lo
        s_cbranch_execz .Lweights_done
        v_mov_b32 v12, 0
        v_mov_b32 v25, 0
        v_mov_b32 v26, 0
        v_mov_b32 v27, 0
        ds_load_b128 v[28:31], v12 offset:19552
        ds_load_b128 v[44:47], v12 offset:20656
        ds_load_b128 v[32:35], v12 offset:19568
        ds_load_b128 v[48:51], v12 offset:20672
        ds_load_b128 v[36:39], v12 offset:19584
        ds_load_b128 v[52:55], v12 offset:20688
        ds_load_b128 v[40:43], v12 offset:19600
        ds_load_b128 v[56:59], v12 offset:20704
        s_wait_dscnt 0x0
        v_add_f32 v25, v25, v44
        v_cmp_gt_u32 vcc_lo, 8, v28
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v44, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 0, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v45
        v_cmp_gt_u32 vcc_lo, 8, v29
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v45, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 1, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v46
        v_cmp_gt_u32 vcc_lo, 8, v30
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v46, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 2, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v47
        v_cmp_gt_u32 vcc_lo, 8, v31
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v47, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 3, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v48
        v_cmp_gt_u32 vcc_lo, 8, v32
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v48, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 4, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v49
        v_cmp_gt_u32 vcc_lo, 8, v33
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v49, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 5, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v50
        v_cmp_gt_u32 vcc_lo, 8, v34
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v50, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 6, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v51
        v_cmp_gt_u32 vcc_lo, 8, v35
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v51, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 7, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v52
        v_cmp_gt_u32 vcc_lo, 8, v36
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v52, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 8, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v53
        v_cmp_gt_u32 vcc_lo, 8, v37
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v53, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 9, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v54
        v_cmp_gt_u32 vcc_lo, 8, v38
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v54, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 10, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v55
        v_cmp_gt_u32 vcc_lo, 8, v39
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v55, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 11, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v56
        v_cmp_gt_u32 vcc_lo, 8, v40
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v56, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 12, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v57
        v_cmp_gt_u32 vcc_lo, 8, v41
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v57, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 13, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v58
        v_cmp_gt_u32 vcc_lo, 8, v42
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v58, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 14, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v59
        v_cmp_gt_u32 vcc_lo, 8, v43
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v59, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 15, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        ds_load_b128 v[28:31], v12 offset:19616
        ds_load_b128 v[44:47], v12 offset:20720
        ds_load_b128 v[32:35], v12 offset:19632
        ds_load_b128 v[48:51], v12 offset:20736
        ds_load_b128 v[36:39], v12 offset:19648
        ds_load_b128 v[52:55], v12 offset:20752
        ds_load_b128 v[40:43], v12 offset:19664
        ds_load_b128 v[56:59], v12 offset:20768
        s_wait_dscnt 0x0
        v_add_f32 v25, v25, v44
        v_cmp_gt_u32 vcc_lo, 8, v28
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v44, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 16, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v45
        v_cmp_gt_u32 vcc_lo, 8, v29
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v45, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 17, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v46
        v_cmp_gt_u32 vcc_lo, 8, v30
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v46, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 18, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v47
        v_cmp_gt_u32 vcc_lo, 8, v31
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v47, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 19, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v48
        v_cmp_gt_u32 vcc_lo, 8, v32
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v48, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 20, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v49
        v_cmp_gt_u32 vcc_lo, 8, v33
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v49, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 21, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v50
        v_cmp_gt_u32 vcc_lo, 8, v34
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v50, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 22, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v51
        v_cmp_gt_u32 vcc_lo, 8, v35
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v51, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 23, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v52
        v_cmp_gt_u32 vcc_lo, 8, v36
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v52, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 24, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v53
        v_cmp_gt_u32 vcc_lo, 8, v37
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v53, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 25, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v54
        v_cmp_gt_u32 vcc_lo, 8, v38
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v54, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 26, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v55
        v_cmp_gt_u32 vcc_lo, 8, v39
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v55, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 27, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v56
        v_cmp_gt_u32 vcc_lo, 8, v40
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v56, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 28, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v57
        v_cmp_gt_u32 vcc_lo, 8, v41
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v57, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 29, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v58
        v_cmp_gt_u32 vcc_lo, 8, v42
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v58, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 30, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v59
        v_cmp_gt_u32 vcc_lo, 8, v43
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v59, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 31, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        ds_load_b128 v[28:31], v12 offset:19680
        ds_load_b128 v[44:47], v12 offset:20784
        ds_load_b128 v[32:35], v12 offset:19696
        ds_load_b128 v[48:51], v12 offset:20800
        ds_load_b128 v[36:39], v12 offset:19712
        ds_load_b128 v[52:55], v12 offset:20816
        ds_load_b128 v[40:43], v12 offset:19728
        ds_load_b128 v[56:59], v12 offset:20832
        s_wait_dscnt 0x0
        v_add_f32 v25, v25, v44
        v_cmp_gt_u32 vcc_lo, 8, v28
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v44, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 32, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v45
        v_cmp_gt_u32 vcc_lo, 8, v29
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v45, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 33, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v46
        v_cmp_gt_u32 vcc_lo, 8, v30
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v46, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 34, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v47
        v_cmp_gt_u32 vcc_lo, 8, v31
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v47, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 35, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v48
        v_cmp_gt_u32 vcc_lo, 8, v32
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v48, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 36, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v49
        v_cmp_gt_u32 vcc_lo, 8, v33
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v49, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 37, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v50
        v_cmp_gt_u32 vcc_lo, 8, v34
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v50, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 38, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v51
        v_cmp_gt_u32 vcc_lo, 8, v35
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v51, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 39, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v52
        v_cmp_gt_u32 vcc_lo, 8, v36
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v52, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 40, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v53
        v_cmp_gt_u32 vcc_lo, 8, v37
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v53, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 41, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v54
        v_cmp_gt_u32 vcc_lo, 8, v38
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v54, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 42, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v55
        v_cmp_gt_u32 vcc_lo, 8, v39
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v55, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 43, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v56
        v_cmp_gt_u32 vcc_lo, 8, v40
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v56, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 44, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v57
        v_cmp_gt_u32 vcc_lo, 8, v41
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v57, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 45, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v58
        v_cmp_gt_u32 vcc_lo, 8, v42
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v58, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 46, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v59
        v_cmp_gt_u32 vcc_lo, 8, v43
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v59, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 47, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        ds_load_b128 v[28:31], v12 offset:19744
        ds_load_b128 v[44:47], v12 offset:20848
        ds_load_b128 v[32:35], v12 offset:19760
        ds_load_b128 v[48:51], v12 offset:20864
        ds_load_b128 v[36:39], v12 offset:19776
        ds_load_b128 v[52:55], v12 offset:20880
        ds_load_b128 v[40:43], v12 offset:19792
        ds_load_b128 v[56:59], v12 offset:20896
        s_wait_dscnt 0x0
        v_add_f32 v25, v25, v44
        v_cmp_gt_u32 vcc_lo, 8, v28
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v44, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 48, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v45
        v_cmp_gt_u32 vcc_lo, 8, v29
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v45, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 49, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v46
        v_cmp_gt_u32 vcc_lo, 8, v30
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v46, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 50, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v47
        v_cmp_gt_u32 vcc_lo, 8, v31
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v47, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 51, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v48
        v_cmp_gt_u32 vcc_lo, 8, v32
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v48, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 52, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v49
        v_cmp_gt_u32 vcc_lo, 8, v33
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v49, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 53, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v50
        v_cmp_gt_u32 vcc_lo, 8, v34
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v50, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 54, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v51
        v_cmp_gt_u32 vcc_lo, 8, v35
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v51, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 55, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v52
        v_cmp_gt_u32 vcc_lo, 8, v36
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v52, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 56, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v53
        v_cmp_gt_u32 vcc_lo, 8, v37
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v53, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 57, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v54
        v_cmp_gt_u32 vcc_lo, 8, v38
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v54, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 58, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v55
        v_cmp_gt_u32 vcc_lo, 8, v39
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v55, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 59, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v56
        v_cmp_gt_u32 vcc_lo, 8, v40
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v56, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 60, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v57
        v_cmp_gt_u32 vcc_lo, 8, v41
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v57, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 61, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v58
        v_cmp_gt_u32 vcc_lo, 8, v42
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v58, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 62, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v59
        v_cmp_gt_u32 vcc_lo, 8, v43
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v59, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 63, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        ds_load_b128 v[28:31], v12 offset:19808
        ds_load_b128 v[44:47], v12 offset:20912
        ds_load_b128 v[32:35], v12 offset:19824
        ds_load_b128 v[48:51], v12 offset:20928
        ds_load_b128 v[36:39], v12 offset:19840
        ds_load_b128 v[52:55], v12 offset:20944
        ds_load_b128 v[40:43], v12 offset:19856
        ds_load_b128 v[56:59], v12 offset:20960
        s_wait_dscnt 0x0
        v_add_f32 v25, v25, v44
        v_cmp_gt_u32 vcc_lo, 8, v28
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v44, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 64, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v45
        v_cmp_gt_u32 vcc_lo, 8, v29
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v45, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 65, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v46
        v_cmp_gt_u32 vcc_lo, 8, v30
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v46, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 66, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v47
        v_cmp_gt_u32 vcc_lo, 8, v31
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v47, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 67, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v48
        v_cmp_gt_u32 vcc_lo, 8, v32
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v48, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 68, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v49
        v_cmp_gt_u32 vcc_lo, 8, v33
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v49, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 69, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v50
        v_cmp_gt_u32 vcc_lo, 8, v34
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v50, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 70, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v51
        v_cmp_gt_u32 vcc_lo, 8, v35
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v51, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 71, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v52
        v_cmp_gt_u32 vcc_lo, 8, v36
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v52, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 72, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v53
        v_cmp_gt_u32 vcc_lo, 8, v37
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v53, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 73, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v54
        v_cmp_gt_u32 vcc_lo, 8, v38
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v54, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 74, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v55
        v_cmp_gt_u32 vcc_lo, 8, v39
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v55, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 75, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v56
        v_cmp_gt_u32 vcc_lo, 8, v40
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v56, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 76, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v57
        v_cmp_gt_u32 vcc_lo, 8, v41
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v57, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 77, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v58
        v_cmp_gt_u32 vcc_lo, 8, v42
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v58, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 78, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v59
        v_cmp_gt_u32 vcc_lo, 8, v43
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v59, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 79, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        ds_load_b128 v[28:31], v12 offset:19872
        ds_load_b128 v[44:47], v12 offset:20976
        ds_load_b128 v[32:35], v12 offset:19888
        ds_load_b128 v[48:51], v12 offset:20992
        ds_load_b128 v[36:39], v12 offset:19904
        ds_load_b128 v[52:55], v12 offset:21008
        ds_load_b128 v[40:43], v12 offset:19920
        ds_load_b128 v[56:59], v12 offset:21024
        s_wait_dscnt 0x0
        v_add_f32 v25, v25, v44
        v_cmp_gt_u32 vcc_lo, 8, v28
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v44, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 80, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v45
        v_cmp_gt_u32 vcc_lo, 8, v29
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v45, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 81, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v46
        v_cmp_gt_u32 vcc_lo, 8, v30
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v46, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 82, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v47
        v_cmp_gt_u32 vcc_lo, 8, v31
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v47, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 83, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v48
        v_cmp_gt_u32 vcc_lo, 8, v32
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v48, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 84, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v49
        v_cmp_gt_u32 vcc_lo, 8, v33
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v49, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 85, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v50
        v_cmp_gt_u32 vcc_lo, 8, v34
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v50, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 86, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v51
        v_cmp_gt_u32 vcc_lo, 8, v35
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v51, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 87, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v52
        v_cmp_gt_u32 vcc_lo, 8, v36
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v52, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 88, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v53
        v_cmp_gt_u32 vcc_lo, 8, v37
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v53, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 89, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v54
        v_cmp_gt_u32 vcc_lo, 8, v38
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v54, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 90, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v55
        v_cmp_gt_u32 vcc_lo, 8, v39
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v55, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 91, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v56
        v_cmp_gt_u32 vcc_lo, 8, v40
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v56, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 92, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v57
        v_cmp_gt_u32 vcc_lo, 8, v41
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v57, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 93, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v58
        v_cmp_gt_u32 vcc_lo, 8, v42
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v58, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 94, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v59
        v_cmp_gt_u32 vcc_lo, 8, v43
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v59, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 95, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        ds_load_b128 v[28:31], v12 offset:19936
        ds_load_b128 v[44:47], v12 offset:21040
        ds_load_b128 v[32:35], v12 offset:19952
        ds_load_b128 v[48:51], v12 offset:21056
        ds_load_b128 v[36:39], v12 offset:19968
        ds_load_b128 v[52:55], v12 offset:21072
        ds_load_b128 v[40:43], v12 offset:19984
        ds_load_b128 v[56:59], v12 offset:21088
        s_wait_dscnt 0x0
        v_add_f32 v25, v25, v44
        v_cmp_gt_u32 vcc_lo, 8, v28
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v44, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 96, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v45
        v_cmp_gt_u32 vcc_lo, 8, v29
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v45, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 97, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v46
        v_cmp_gt_u32 vcc_lo, 8, v30
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v46, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 98, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v47
        v_cmp_gt_u32 vcc_lo, 8, v31
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v47, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 99, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v48
        v_cmp_gt_u32 vcc_lo, 8, v32
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v48, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 100, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v49
        v_cmp_gt_u32 vcc_lo, 8, v33
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v49, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 101, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v50
        v_cmp_gt_u32 vcc_lo, 8, v34
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v50, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 102, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v51
        v_cmp_gt_u32 vcc_lo, 8, v35
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v51, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 103, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v52
        v_cmp_gt_u32 vcc_lo, 8, v36
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v52, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 104, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v53
        v_cmp_gt_u32 vcc_lo, 8, v37
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v53, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 105, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v54
        v_cmp_gt_u32 vcc_lo, 8, v38
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v54, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 106, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v55
        v_cmp_gt_u32 vcc_lo, 8, v39
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v55, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 107, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v56
        v_cmp_gt_u32 vcc_lo, 8, v40
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v56, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 108, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v57
        v_cmp_gt_u32 vcc_lo, 8, v41
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v57, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 109, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v58
        v_cmp_gt_u32 vcc_lo, 8, v42
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v58, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 110, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v59
        v_cmp_gt_u32 vcc_lo, 8, v43
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v59, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 111, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        ds_load_b128 v[28:31], v12 offset:20000
        ds_load_b128 v[44:47], v12 offset:21104
        ds_load_b128 v[32:35], v12 offset:20016
        ds_load_b128 v[48:51], v12 offset:21120
        ds_load_b128 v[36:39], v12 offset:20032
        ds_load_b128 v[52:55], v12 offset:21136
        ds_load_b128 v[40:43], v12 offset:20048
        ds_load_b128 v[56:59], v12 offset:21152
        s_wait_dscnt 0x0
        v_add_f32 v25, v25, v44
        v_cmp_gt_u32 vcc_lo, 8, v28
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v44, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 112, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v45
        v_cmp_gt_u32 vcc_lo, 8, v29
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v45, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 113, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v46
        v_cmp_gt_u32 vcc_lo, 8, v30
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v46, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 114, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v47
        v_cmp_gt_u32 vcc_lo, 8, v31
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v47, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 115, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v48
        v_cmp_gt_u32 vcc_lo, 8, v32
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v48, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 116, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v49
        v_cmp_gt_u32 vcc_lo, 8, v33
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v49, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 117, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v50
        v_cmp_gt_u32 vcc_lo, 8, v34
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v50, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 118, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v51
        v_cmp_gt_u32 vcc_lo, 8, v35
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v51, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 119, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v52
        v_cmp_gt_u32 vcc_lo, 8, v36
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v52, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 120, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v53
        v_cmp_gt_u32 vcc_lo, 8, v37
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v53, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 121, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v54
        v_cmp_gt_u32 vcc_lo, 8, v38
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v54, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 122, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v55
        v_cmp_gt_u32 vcc_lo, 8, v39
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v55, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 123, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v56
        v_cmp_gt_u32 vcc_lo, 8, v40
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v56, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 124, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v57
        v_cmp_gt_u32 vcc_lo, 8, v41
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v57, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 125, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v58
        v_cmp_gt_u32 vcc_lo, 8, v42
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v58, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 126, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v59
        v_cmp_gt_u32 vcc_lo, 8, v43
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v59, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 127, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        ds_load_b128 v[28:31], v12 offset:20064
        ds_load_b128 v[44:47], v12 offset:21168
        ds_load_b128 v[32:35], v12 offset:20080
        ds_load_b128 v[48:51], v12 offset:21184
        ds_load_b128 v[36:39], v12 offset:20096
        ds_load_b128 v[52:55], v12 offset:21200
        ds_load_b128 v[40:43], v12 offset:20112
        ds_load_b128 v[56:59], v12 offset:21216
        s_wait_dscnt 0x0
        v_add_f32 v25, v25, v44
        v_cmp_gt_u32 vcc_lo, 8, v28
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v44, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 128, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v45
        v_cmp_gt_u32 vcc_lo, 8, v29
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v45, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 129, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v46
        v_cmp_gt_u32 vcc_lo, 8, v30
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v46, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 130, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v47
        v_cmp_gt_u32 vcc_lo, 8, v31
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v47, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 131, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v48
        v_cmp_gt_u32 vcc_lo, 8, v32
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v48, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 132, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v49
        v_cmp_gt_u32 vcc_lo, 8, v33
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v49, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 133, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v50
        v_cmp_gt_u32 vcc_lo, 8, v34
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v50, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 134, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v51
        v_cmp_gt_u32 vcc_lo, 8, v35
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v51, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 135, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v52
        v_cmp_gt_u32 vcc_lo, 8, v36
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v52, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 136, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v53
        v_cmp_gt_u32 vcc_lo, 8, v37
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v53, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 137, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v54
        v_cmp_gt_u32 vcc_lo, 8, v38
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v54, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 138, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v55
        v_cmp_gt_u32 vcc_lo, 8, v39
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v55, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 139, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v56
        v_cmp_gt_u32 vcc_lo, 8, v40
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v56, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 140, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v57
        v_cmp_gt_u32 vcc_lo, 8, v41
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v57, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 141, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v58
        v_cmp_gt_u32 vcc_lo, 8, v42
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v58, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 142, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v59
        v_cmp_gt_u32 vcc_lo, 8, v43
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v59, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 143, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        ds_load_b128 v[28:31], v12 offset:20128
        ds_load_b128 v[44:47], v12 offset:21232
        ds_load_b128 v[32:35], v12 offset:20144
        ds_load_b128 v[48:51], v12 offset:21248
        ds_load_b128 v[36:39], v12 offset:20160
        ds_load_b128 v[52:55], v12 offset:21264
        ds_load_b128 v[40:43], v12 offset:20176
        ds_load_b128 v[56:59], v12 offset:21280
        s_wait_dscnt 0x0
        v_add_f32 v25, v25, v44
        v_cmp_gt_u32 vcc_lo, 8, v28
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v44, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 144, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v45
        v_cmp_gt_u32 vcc_lo, 8, v29
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v45, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 145, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v46
        v_cmp_gt_u32 vcc_lo, 8, v30
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v46, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 146, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v47
        v_cmp_gt_u32 vcc_lo, 8, v31
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v47, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 147, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v48
        v_cmp_gt_u32 vcc_lo, 8, v32
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v48, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 148, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v49
        v_cmp_gt_u32 vcc_lo, 8, v33
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v49, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 149, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v50
        v_cmp_gt_u32 vcc_lo, 8, v34
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v50, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 150, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v51
        v_cmp_gt_u32 vcc_lo, 8, v35
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v51, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 151, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v52
        v_cmp_gt_u32 vcc_lo, 8, v36
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v52, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 152, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v53
        v_cmp_gt_u32 vcc_lo, 8, v37
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v53, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 153, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v54
        v_cmp_gt_u32 vcc_lo, 8, v38
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v54, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 154, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v55
        v_cmp_gt_u32 vcc_lo, 8, v39
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v55, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 155, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v56
        v_cmp_gt_u32 vcc_lo, 8, v40
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v56, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 156, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v57
        v_cmp_gt_u32 vcc_lo, 8, v41
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v57, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 157, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v58
        v_cmp_gt_u32 vcc_lo, 8, v42
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v58, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 158, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v59
        v_cmp_gt_u32 vcc_lo, 8, v43
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v59, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 159, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        ds_load_b128 v[28:31], v12 offset:20192
        ds_load_b128 v[44:47], v12 offset:21296
        ds_load_b128 v[32:35], v12 offset:20208
        ds_load_b128 v[48:51], v12 offset:21312
        ds_load_b128 v[36:39], v12 offset:20224
        ds_load_b128 v[52:55], v12 offset:21328
        ds_load_b128 v[40:43], v12 offset:20240
        ds_load_b128 v[56:59], v12 offset:21344
        s_wait_dscnt 0x0
        v_add_f32 v25, v25, v44
        v_cmp_gt_u32 vcc_lo, 8, v28
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v44, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 160, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v45
        v_cmp_gt_u32 vcc_lo, 8, v29
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v45, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 161, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v46
        v_cmp_gt_u32 vcc_lo, 8, v30
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v46, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 162, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v47
        v_cmp_gt_u32 vcc_lo, 8, v31
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v47, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 163, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v48
        v_cmp_gt_u32 vcc_lo, 8, v32
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v48, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 164, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v49
        v_cmp_gt_u32 vcc_lo, 8, v33
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v49, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 165, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v50
        v_cmp_gt_u32 vcc_lo, 8, v34
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v50, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 166, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v51
        v_cmp_gt_u32 vcc_lo, 8, v35
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v51, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 167, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v52
        v_cmp_gt_u32 vcc_lo, 8, v36
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v52, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 168, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v53
        v_cmp_gt_u32 vcc_lo, 8, v37
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v53, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 169, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v54
        v_cmp_gt_u32 vcc_lo, 8, v38
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v54, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 170, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v55
        v_cmp_gt_u32 vcc_lo, 8, v39
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v55, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 171, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v56
        v_cmp_gt_u32 vcc_lo, 8, v40
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v56, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 172, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v57
        v_cmp_gt_u32 vcc_lo, 8, v41
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v57, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 173, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v58
        v_cmp_gt_u32 vcc_lo, 8, v42
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v58, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 174, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v59
        v_cmp_gt_u32 vcc_lo, 8, v43
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v59, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 175, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        ds_load_b128 v[28:31], v12 offset:20256
        ds_load_b128 v[44:47], v12 offset:21360
        ds_load_b128 v[32:35], v12 offset:20272
        ds_load_b128 v[48:51], v12 offset:21376
        ds_load_b128 v[36:39], v12 offset:20288
        ds_load_b128 v[52:55], v12 offset:21392
        ds_load_b128 v[40:43], v12 offset:20304
        ds_load_b128 v[56:59], v12 offset:21408
        s_wait_dscnt 0x0
        v_add_f32 v25, v25, v44
        v_cmp_gt_u32 vcc_lo, 8, v28
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v44, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 176, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v45
        v_cmp_gt_u32 vcc_lo, 8, v29
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v45, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 177, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v46
        v_cmp_gt_u32 vcc_lo, 8, v30
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v46, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 178, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v47
        v_cmp_gt_u32 vcc_lo, 8, v31
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v47, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 179, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v48
        v_cmp_gt_u32 vcc_lo, 8, v32
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v48, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 180, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v49
        v_cmp_gt_u32 vcc_lo, 8, v33
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v49, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 181, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v50
        v_cmp_gt_u32 vcc_lo, 8, v34
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v50, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 182, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v51
        v_cmp_gt_u32 vcc_lo, 8, v35
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v51, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 183, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v52
        v_cmp_gt_u32 vcc_lo, 8, v36
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v52, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 184, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v53
        v_cmp_gt_u32 vcc_lo, 8, v37
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v53, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 185, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v54
        v_cmp_gt_u32 vcc_lo, 8, v38
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v54, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 186, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v55
        v_cmp_gt_u32 vcc_lo, 8, v39
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v55, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 187, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v56
        v_cmp_gt_u32 vcc_lo, 8, v40
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v56, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 188, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v57
        v_cmp_gt_u32 vcc_lo, 8, v41
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v57, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 189, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v58
        v_cmp_gt_u32 vcc_lo, 8, v42
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v58, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 190, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v59
        v_cmp_gt_u32 vcc_lo, 8, v43
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v59, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 191, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        ds_load_b128 v[28:31], v12 offset:20320
        ds_load_b128 v[44:47], v12 offset:21424
        ds_load_b128 v[32:35], v12 offset:20336
        ds_load_b128 v[48:51], v12 offset:21440
        ds_load_b128 v[36:39], v12 offset:20352
        ds_load_b128 v[52:55], v12 offset:21456
        ds_load_b128 v[40:43], v12 offset:20368
        ds_load_b128 v[56:59], v12 offset:21472
        s_wait_dscnt 0x0
        v_add_f32 v25, v25, v44
        v_cmp_gt_u32 vcc_lo, 8, v28
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v44, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 192, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v45
        v_cmp_gt_u32 vcc_lo, 8, v29
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v45, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 193, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v46
        v_cmp_gt_u32 vcc_lo, 8, v30
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v46, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 194, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v47
        v_cmp_gt_u32 vcc_lo, 8, v31
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v47, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 195, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v48
        v_cmp_gt_u32 vcc_lo, 8, v32
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v48, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 196, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v49
        v_cmp_gt_u32 vcc_lo, 8, v33
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v49, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 197, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v50
        v_cmp_gt_u32 vcc_lo, 8, v34
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v50, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 198, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v51
        v_cmp_gt_u32 vcc_lo, 8, v35
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v51, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 199, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v52
        v_cmp_gt_u32 vcc_lo, 8, v36
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v52, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 200, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v53
        v_cmp_gt_u32 vcc_lo, 8, v37
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v53, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 201, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v54
        v_cmp_gt_u32 vcc_lo, 8, v38
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v54, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 202, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v55
        v_cmp_gt_u32 vcc_lo, 8, v39
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v55, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 203, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v56
        v_cmp_gt_u32 vcc_lo, 8, v40
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v56, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 204, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v57
        v_cmp_gt_u32 vcc_lo, 8, v41
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v57, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 205, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v58
        v_cmp_gt_u32 vcc_lo, 8, v42
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v58, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 206, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v59
        v_cmp_gt_u32 vcc_lo, 8, v43
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v59, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 207, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        ds_load_b128 v[28:31], v12 offset:20384
        ds_load_b128 v[44:47], v12 offset:21488
        ds_load_b128 v[32:35], v12 offset:20400
        ds_load_b128 v[48:51], v12 offset:21504
        ds_load_b128 v[36:39], v12 offset:20416
        ds_load_b128 v[52:55], v12 offset:21520
        ds_load_b128 v[40:43], v12 offset:20432
        ds_load_b128 v[56:59], v12 offset:21536
        s_wait_dscnt 0x0
        v_add_f32 v25, v25, v44
        v_cmp_gt_u32 vcc_lo, 8, v28
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v44, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 208, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v45
        v_cmp_gt_u32 vcc_lo, 8, v29
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v45, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 209, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v46
        v_cmp_gt_u32 vcc_lo, 8, v30
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v46, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 210, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v47
        v_cmp_gt_u32 vcc_lo, 8, v31
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v47, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 211, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v48
        v_cmp_gt_u32 vcc_lo, 8, v32
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v48, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 212, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v49
        v_cmp_gt_u32 vcc_lo, 8, v33
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v49, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 213, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v50
        v_cmp_gt_u32 vcc_lo, 8, v34
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v50, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 214, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v51
        v_cmp_gt_u32 vcc_lo, 8, v35
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v51, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 215, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v52
        v_cmp_gt_u32 vcc_lo, 8, v36
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v52, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 216, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v53
        v_cmp_gt_u32 vcc_lo, 8, v37
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v53, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 217, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v54
        v_cmp_gt_u32 vcc_lo, 8, v38
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v54, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 218, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v55
        v_cmp_gt_u32 vcc_lo, 8, v39
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v55, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 219, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v56
        v_cmp_gt_u32 vcc_lo, 8, v40
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v56, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 220, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v57
        v_cmp_gt_u32 vcc_lo, 8, v41
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v57, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 221, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v58
        v_cmp_gt_u32 vcc_lo, 8, v42
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v58, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 222, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v59
        v_cmp_gt_u32 vcc_lo, 8, v43
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v59, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 223, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        ds_load_b128 v[28:31], v12 offset:20448
        ds_load_b128 v[44:47], v12 offset:21552
        ds_load_b128 v[32:35], v12 offset:20464
        ds_load_b128 v[48:51], v12 offset:21568
        ds_load_b128 v[36:39], v12 offset:20480
        ds_load_b128 v[52:55], v12 offset:21584
        ds_load_b128 v[40:43], v12 offset:20496
        ds_load_b128 v[56:59], v12 offset:21600
        s_wait_dscnt 0x0
        v_add_f32 v25, v25, v44
        v_cmp_gt_u32 vcc_lo, 8, v28
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v44, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 224, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v45
        v_cmp_gt_u32 vcc_lo, 8, v29
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v45, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 225, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v46
        v_cmp_gt_u32 vcc_lo, 8, v30
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v46, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 226, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v47
        v_cmp_gt_u32 vcc_lo, 8, v31
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v47, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 227, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v48
        v_cmp_gt_u32 vcc_lo, 8, v32
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v48, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 228, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v49
        v_cmp_gt_u32 vcc_lo, 8, v33
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v49, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 229, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v50
        v_cmp_gt_u32 vcc_lo, 8, v34
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v50, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 230, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v51
        v_cmp_gt_u32 vcc_lo, 8, v35
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v51, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 231, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v52
        v_cmp_gt_u32 vcc_lo, 8, v36
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v52, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 232, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v53
        v_cmp_gt_u32 vcc_lo, 8, v37
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v53, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 233, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v54
        v_cmp_gt_u32 vcc_lo, 8, v38
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v54, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 234, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v55
        v_cmp_gt_u32 vcc_lo, 8, v39
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v55, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 235, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v56
        v_cmp_gt_u32 vcc_lo, 8, v40
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v56, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 236, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v57
        v_cmp_gt_u32 vcc_lo, 8, v41
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v57, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 237, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v58
        v_cmp_gt_u32 vcc_lo, 8, v42
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v58, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 238, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v59
        v_cmp_gt_u32 vcc_lo, 8, v43
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v59, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 239, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        ds_load_b128 v[28:31], v12 offset:20512
        ds_load_b128 v[44:47], v12 offset:21616
        ds_load_b128 v[32:35], v12 offset:20528
        ds_load_b128 v[48:51], v12 offset:21632
        ds_load_b128 v[36:39], v12 offset:20544
        ds_load_b128 v[52:55], v12 offset:21648
        ds_load_b128 v[40:43], v12 offset:20560
        ds_load_b128 v[56:59], v12 offset:21664
        s_wait_dscnt 0x0
        v_add_f32 v25, v25, v44
        v_cmp_gt_u32 vcc_lo, 8, v28
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v44, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 240, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v45
        v_cmp_gt_u32 vcc_lo, 8, v29
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v45, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 241, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v46
        v_cmp_gt_u32 vcc_lo, 8, v30
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v46, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 242, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v47
        v_cmp_gt_u32 vcc_lo, 8, v31
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v47, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 243, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v48
        v_cmp_gt_u32 vcc_lo, 8, v32
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v48, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 244, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v49
        v_cmp_gt_u32 vcc_lo, 8, v33
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v49, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 245, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v50
        v_cmp_gt_u32 vcc_lo, 8, v34
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v50, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 246, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v51
        v_cmp_gt_u32 vcc_lo, 8, v35
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v51, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 247, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v52
        v_cmp_gt_u32 vcc_lo, 8, v36
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v52, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 248, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v53
        v_cmp_gt_u32 vcc_lo, 8, v37
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v53, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 249, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v54
        v_cmp_gt_u32 vcc_lo, 8, v38
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v54, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 250, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v55
        v_cmp_gt_u32 vcc_lo, 8, v39
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v55, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 251, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v56
        v_cmp_gt_u32 vcc_lo, 8, v40
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v56, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 252, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v57
        v_cmp_gt_u32 vcc_lo, 8, v41
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v57, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 253, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v58
        v_cmp_gt_u32 vcc_lo, 8, v42
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v58, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 254, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        v_add_f32 v25, v25, v59
        v_cmp_gt_u32 vcc_lo, 8, v43
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v60, 0, v59, vcc_lo
        v_add_f32 v26, v26, v60
        v_cmp_lt_u32_e64 s32, 255, v0
        s_and_b32 s32, s32, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v60, 0, 1, s32
        v_add_nc_u32 v27, v27, v60
        // Z: the chosen ones' sum under the flag, every expert's otherwise
        s_bitcmp1_b32 s11, 0
        s_cselect_b32 s33, -1, 0
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v61, v25, v26, s33
        // the chosen lanes: p = e / Z correctly rounded, w = p * scale, at the lane's slot
        v_cmp_gt_u32 vcc_lo, 8, v23
        s_and_saveexec_b32 s31, vcc_lo
        v_div_scale_f32 v63, null, v61, v61, v24
        v_rcp_f32 v64, v63
        v_xor_b32 v63, 0x80000000, v63
        v_fma_f32 v65, v63, v64, 1.0
        v_fmac_f32 v64, v65, v64
        v_div_scale_f32 v65, vcc_lo, v24, v61, v24
        v_mul_f32 v66, v65, v64
        v_fma_f32 v67, v63, v66, v65
        v_fmac_f32 v66, v67, v64
        v_fmac_f32 v65, v63, v66
        s_wait_alu 0xfffd
        v_div_fmas_f32 v63, v65, v64, v66
        v_div_fixup_f32 v62, v63, v61, v24
        v_mul_f32 v62, s12, v62
        s_lshl_b32 s21, s16, 6
        v_lshlrev_b32 v63, 2, v27
        s_wait_alu 0xfffe
        v_add_nc_u32 v63, s21, v63
        global_store_dword v63, v0, s[4:5]
        global_store_dword v63, v62, s[4:5] offset:32
        s_mov_b32 exec_lo, s31
.Lweights_done:
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s30
        s_endpgm
