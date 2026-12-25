// =============================================================================
// File: stream_attention_gfx1201_v1.s
// Description: Project-owned gfx1201 dense causal attention of the Flash-Next stream engine (TF-P02-138 F3b): one workgroup a row and key/value head over a seat's half-precision cache in absolute chunks of 256 positions, the head's query heads together (each key and value read once for all of them), each head's chunk scores, maximum and sum over fixed trees, the running maximum and the accumulator rescaled; a row's bits its own.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj stream_attention_gfx1201_v1.s
// =============================================================================

        .text
        // s[4:5] out, s[6:7] q, s[8:9] cache, s[10:11] rows, s12 key/value heads, s13 G,
        // s14 q row stride, s15 q head stride, s16 scale, s17 the key/value heads' magic, s18 a
        // cache position's halves, s19 where its value heads start
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx8 s[12:19], s[0:1], 0x20
        s_wait_kmcnt 0x0
        s_mov_b32 s20, ttmp9
        s_mul_hi_u32 s21, s20, s17
        s_mul_i32 s22, s21, s12
        s_sub_u32 s22, s20, s22
        s_cmp_ge_u32 s22, s12
        s_cbranch_scc0 .La_split
        s_add_u32 s21, s21, 1
        s_sub_u32 s22, s22, s12
.La_split:
        // s21 the row, s22 the key/value head; its first query head and the row's record
        s_lshl_b32 s25, s21, 3
        s_load_dwordx2 s[26:27], s[10:11], s25
        s_mul_i32 s28, s21, s14
        s_mul_i32 s29, s22, s13
        s_mul_i32 s29, s29, s15
        s_add_u32 s28, s28, s29
        s_wait_kmcnt 0x0
        v_lshlrev_b32 v3, 2, v0
        s_cmp_ge_u32 0, s13
        s_cbranch_scc1 .La_qdone
        s_mul_i32 s29, s15, 0
        s_add_u32 s29, s28, s29
        v_add_u32 v1, s29, v0
        v_lshlrev_b32 v1, 2, v1
        global_load_dword v2, v1, s[6:7]
        s_wait_loadcnt 0x0
        ds_store_b32 v3, v2 offset:0
        s_cmp_ge_u32 1, s13
        s_cbranch_scc1 .La_qdone
        s_mul_i32 s29, s15, 1
        s_wait_alu 0xfffe
        s_add_u32 s29, s28, s29
        s_wait_alu 0xfffe
        v_add_u32 v1, s29, v0
        v_lshlrev_b32 v1, 2, v1
        global_load_dword v2, v1, s[6:7]
        s_wait_loadcnt 0x0
        ds_store_b32 v3, v2 offset:1024
        s_cmp_ge_u32 2, s13
        s_cbranch_scc1 .La_qdone
        s_mul_i32 s29, s15, 2
        s_wait_alu 0xfffe
        s_add_u32 s29, s28, s29
        s_wait_alu 0xfffe
        v_add_u32 v1, s29, v0
        v_lshlrev_b32 v1, 2, v1
        global_load_dword v2, v1, s[6:7]
        s_wait_loadcnt 0x0
        ds_store_b32 v3, v2 offset:2048
        s_cmp_ge_u32 3, s13
        s_cbranch_scc1 .La_qdone
        s_mul_i32 s29, s15, 3
        s_wait_alu 0xfffe
        s_add_u32 s29, s28, s29
        s_wait_alu 0xfffe
        v_add_u32 v1, s29, v0
        v_lshlrev_b32 v1, 2, v1
        global_load_dword v2, v1, s[6:7]
        s_wait_loadcnt 0x0
        ds_store_b32 v3, v2 offset:3072
        s_cmp_ge_u32 4, s13
        s_cbranch_scc1 .La_qdone
        s_mul_i32 s29, s15, 4
        s_wait_alu 0xfffe
        s_add_u32 s29, s28, s29
        s_wait_alu 0xfffe
        v_add_u32 v1, s29, v0
        v_lshlrev_b32 v1, 2, v1
        global_load_dword v2, v1, s[6:7]
        s_wait_loadcnt 0x0
        ds_store_b32 v3, v2 offset:4096
        s_cmp_ge_u32 5, s13
        s_cbranch_scc1 .La_qdone
        s_mul_i32 s29, s15, 5
        s_wait_alu 0xfffe
        s_add_u32 s29, s28, s29
        s_wait_alu 0xfffe
        v_add_u32 v1, s29, v0
        v_lshlrev_b32 v1, 2, v1
        global_load_dword v2, v1, s[6:7]
        s_wait_loadcnt 0x0
        ds_store_b32 v3, v2 offset:5120
        s_cmp_ge_u32 6, s13
        s_cbranch_scc1 .La_qdone
        s_mul_i32 s29, s15, 6
        s_wait_alu 0xfffe
        s_add_u32 s29, s28, s29
        s_wait_alu 0xfffe
        v_add_u32 v1, s29, v0
        v_lshlrev_b32 v1, 2, v1
        global_load_dword v2, v1, s[6:7]
        s_wait_loadcnt 0x0
        ds_store_b32 v3, v2 offset:6144
        s_cmp_ge_u32 7, s13
        s_cbranch_scc1 .La_qdone
        s_mul_i32 s29, s15, 7
        s_wait_alu 0xfffe
        s_add_u32 s29, s28, s29
        s_wait_alu 0xfffe
        v_add_u32 v1, s29, v0
        v_lshlrev_b32 v1, 2, v1
        global_load_dword v2, v1, s[6:7]
        s_wait_loadcnt 0x0
        ds_store_b32 v3, v2 offset:7168
        s_cmp_ge_u32 8, s13
        s_cbranch_scc1 .La_qdone
        s_mul_i32 s29, s15, 8
        s_wait_alu 0xfffe
        s_add_u32 s29, s28, s29
        s_wait_alu 0xfffe
        v_add_u32 v1, s29, v0
        v_lshlrev_b32 v1, 2, v1
        global_load_dword v2, v1, s[6:7]
        s_wait_loadcnt 0x0
        ds_store_b32 v3, v2 offset:8192
        s_cmp_ge_u32 9, s13
        s_cbranch_scc1 .La_qdone
        s_mul_i32 s29, s15, 9
        s_wait_alu 0xfffe
        s_add_u32 s29, s28, s29
        s_wait_alu 0xfffe
        v_add_u32 v1, s29, v0
        v_lshlrev_b32 v1, 2, v1
        global_load_dword v2, v1, s[6:7]
        s_wait_loadcnt 0x0
        ds_store_b32 v3, v2 offset:9216
        s_cmp_ge_u32 10, s13
        s_cbranch_scc1 .La_qdone
        s_mul_i32 s29, s15, 10
        s_wait_alu 0xfffe
        s_add_u32 s29, s28, s29
        s_wait_alu 0xfffe
        v_add_u32 v1, s29, v0
        v_lshlrev_b32 v1, 2, v1
        global_load_dword v2, v1, s[6:7]
        s_wait_loadcnt 0x0
        ds_store_b32 v3, v2 offset:10240
        s_cmp_ge_u32 11, s13
        s_cbranch_scc1 .La_qdone
        s_mul_i32 s29, s15, 11
        s_wait_alu 0xfffe
        s_add_u32 s29, s28, s29
        s_wait_alu 0xfffe
        v_add_u32 v1, s29, v0
        v_lshlrev_b32 v1, 2, v1
        global_load_dword v2, v1, s[6:7]
        s_wait_loadcnt 0x0
        ds_store_b32 v3, v2 offset:11264
        s_cmp_ge_u32 12, s13
        s_cbranch_scc1 .La_qdone
        s_mul_i32 s29, s15, 12
        s_wait_alu 0xfffe
        s_add_u32 s29, s28, s29
        s_wait_alu 0xfffe
        v_add_u32 v1, s29, v0
        v_lshlrev_b32 v1, 2, v1
        global_load_dword v2, v1, s[6:7]
        s_wait_loadcnt 0x0
        ds_store_b32 v3, v2 offset:12288
        s_cmp_ge_u32 13, s13
        s_cbranch_scc1 .La_qdone
        s_mul_i32 s29, s15, 13
        s_wait_alu 0xfffe
        s_add_u32 s29, s28, s29
        s_wait_alu 0xfffe
        v_add_u32 v1, s29, v0
        v_lshlrev_b32 v1, 2, v1
        global_load_dword v2, v1, s[6:7]
        s_wait_loadcnt 0x0
        ds_store_b32 v3, v2 offset:13312
        s_cmp_ge_u32 14, s13
        s_cbranch_scc1 .La_qdone
        s_mul_i32 s29, s15, 14
        s_wait_alu 0xfffe
        s_add_u32 s29, s28, s29
        s_wait_alu 0xfffe
        v_add_u32 v1, s29, v0
        v_lshlrev_b32 v1, 2, v1
        global_load_dword v2, v1, s[6:7]
        s_wait_loadcnt 0x0
        ds_store_b32 v3, v2 offset:14336
        s_cmp_ge_u32 15, s13
        s_cbranch_scc1 .La_qdone
        s_mul_i32 s29, s15, 15
        s_wait_alu 0xfffe
        s_add_u32 s29, s28, s29
        s_wait_alu 0xfffe
        v_add_u32 v1, s29, v0
        v_lshlrev_b32 v1, 2, v1
        global_load_dword v2, v1, s[6:7]
        s_wait_loadcnt 0x0
        ds_store_b32 v3, v2 offset:15360
.La_qdone:
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        // the key head's and the value head's first element in a slot, in halves
        s_lshl_b32 s30, s22, 8
        s_add_u32 s31, s30, s19
        s_lshl_b32 s39, s18, 1
        v_mov_b32 v116, 0xff800000
        v_mov_b32 v132, 0
        v_mov_b32 v100, 0
        v_mov_b32 v117, 0xff800000
        v_mov_b32 v133, 0
        v_mov_b32 v101, 0
        v_mov_b32 v118, 0xff800000
        v_mov_b32 v134, 0
        v_mov_b32 v102, 0
        v_mov_b32 v119, 0xff800000
        v_mov_b32 v135, 0
        v_mov_b32 v103, 0
        v_mov_b32 v120, 0xff800000
        v_mov_b32 v136, 0
        v_mov_b32 v104, 0
        v_mov_b32 v121, 0xff800000
        v_mov_b32 v137, 0
        v_mov_b32 v105, 0
        v_mov_b32 v122, 0xff800000
        v_mov_b32 v138, 0
        v_mov_b32 v106, 0
        v_mov_b32 v123, 0xff800000
        v_mov_b32 v139, 0
        v_mov_b32 v107, 0
        v_mov_b32 v124, 0xff800000
        v_mov_b32 v140, 0
        v_mov_b32 v108, 0
        v_mov_b32 v125, 0xff800000
        v_mov_b32 v141, 0
        v_mov_b32 v109, 0
        v_mov_b32 v126, 0xff800000
        v_mov_b32 v142, 0
        v_mov_b32 v110, 0
        v_mov_b32 v127, 0xff800000
        v_mov_b32 v143, 0
        v_mov_b32 v111, 0
        v_mov_b32 v128, 0xff800000
        v_mov_b32 v144, 0
        v_mov_b32 v112, 0
        v_mov_b32 v129, 0xff800000
        v_mov_b32 v145, 0
        v_mov_b32 v113, 0
        v_mov_b32 v130, 0xff800000
        v_mov_b32 v146, 0
        v_mov_b32 v114, 0
        v_mov_b32 v131, 0xff800000
        v_mov_b32 v147, 0
        v_mov_b32 v115, 0
        // v4: the local memory's first byte, a base no load overwrites
        v_mov_b32 v4, 0
        s_mov_b32 s32, 0
.La_chunk:
        s_wait_alu 0xfffe
        s_cmp_gt_u32 s32, s27
        s_cbranch_scc1 .La_final
        v_add_u32 v7, s32, v0
        v_cmp_ge_u32 vcc_lo, s27, v7
        s_and_saveexec_b32 s33, vcc_lo
        v_add_u32 v8, s26, v7
        v_mul_lo_u32 v8, s18, v8
        v_add_u32 v8, s30, v8
        v_lshlrev_b32 v8, 1, v8
        v_mov_b32 v148, 0
        v_mov_b32 v149, 0
        v_mov_b32 v150, 0
        v_mov_b32 v151, 0
        v_mov_b32 v152, 0
        v_mov_b32 v153, 0
        v_mov_b32 v154, 0
        v_mov_b32 v155, 0
        v_mov_b32 v156, 0
        v_mov_b32 v157, 0
        v_mov_b32 v158, 0
        v_mov_b32 v159, 0
        v_mov_b32 v160, 0
        v_mov_b32 v161, 0
        v_mov_b32 v162, 0
        v_mov_b32 v163, 0
        // v10: the query elements' byte offset of this pair of batches of four groups of eight
        v_mov_b32 v10, 0
        s_mov_b32 s34, 0
.La_batch:
        global_load_dwordx4 v[12:15], v8, s[8:9] offset:0
        global_load_dwordx4 v[16:19], v8, s[8:9] offset:16
        global_load_dwordx4 v[20:23], v8, s[8:9] offset:32
        global_load_dwordx4 v[24:27], v8, s[8:9] offset:48
        global_load_dwordx4 v[48:51], v8, s[8:9] offset:64
        global_load_dwordx4 v[52:55], v8, s[8:9] offset:80
        global_load_dwordx4 v[56:59], v8, s[8:9] offset:96
        global_load_dwordx4 v[60:63], v8, s[8:9] offset:112
        s_wait_loadcnt 0x4
        v_cvt_f32_f16 v36, v12
        v_lshrrev_b32 v37, 16, v12
        v_cvt_f32_f16 v37, v37
        v_cvt_f32_f16 v38, v13
        v_lshrrev_b32 v39, 16, v13
        v_cvt_f32_f16 v39, v39
        v_cvt_f32_f16 v40, v14
        v_lshrrev_b32 v41, 16, v14
        v_cvt_f32_f16 v41, v41
        v_cvt_f32_f16 v42, v15
        v_lshrrev_b32 v43, 16, v15
        v_cvt_f32_f16 v43, v43
        ds_load_b128 v[28:31], v10 offset:0
        ds_load_b128 v[32:35], v10 offset:16
        s_cmp_lt_u32 1, s13
        s_cbranch_scc0 .La_q00w0
        ds_load_b128 v[64:67], v10 offset:1024
        ds_load_b128 v[68:71], v10 offset:1040
        s_wait_dscnt 0x2
        s_branch .La_q00f0
.La_q00w0:
        s_wait_dscnt 0x0
.La_q00f0:
        v_fmac_f32 v148, v28, v36
        v_fmac_f32 v148, v29, v37
        v_fmac_f32 v148, v30, v38
        v_fmac_f32 v148, v31, v39
        v_fmac_f32 v148, v32, v40
        v_fmac_f32 v148, v33, v41
        v_fmac_f32 v148, v34, v42
        v_fmac_f32 v148, v35, v43
        s_cmp_le_u32 s13, 1
        s_cbranch_scc1 .La_q00done
        s_cmp_lt_u32 2, s13
        s_cbranch_scc0 .La_q00w1
        ds_load_b128 v[28:31], v10 offset:2048
        ds_load_b128 v[32:35], v10 offset:2064
        s_wait_dscnt 0x2
        s_branch .La_q00f1
.La_q00w1:
        s_wait_dscnt 0x0
.La_q00f1:
        v_fmac_f32 v149, v64, v36
        v_fmac_f32 v149, v65, v37
        v_fmac_f32 v149, v66, v38
        v_fmac_f32 v149, v67, v39
        v_fmac_f32 v149, v68, v40
        v_fmac_f32 v149, v69, v41
        v_fmac_f32 v149, v70, v42
        v_fmac_f32 v149, v71, v43
        s_cmp_le_u32 s13, 2
        s_cbranch_scc1 .La_q00done
        s_cmp_lt_u32 3, s13
        s_cbranch_scc0 .La_q00w2
        ds_load_b128 v[64:67], v10 offset:3072
        ds_load_b128 v[68:71], v10 offset:3088
        s_wait_dscnt 0x2
        s_branch .La_q00f2
.La_q00w2:
        s_wait_dscnt 0x0
.La_q00f2:
        v_fmac_f32 v150, v28, v36
        v_fmac_f32 v150, v29, v37
        v_fmac_f32 v150, v30, v38
        v_fmac_f32 v150, v31, v39
        v_fmac_f32 v150, v32, v40
        v_fmac_f32 v150, v33, v41
        v_fmac_f32 v150, v34, v42
        v_fmac_f32 v150, v35, v43
        s_cmp_le_u32 s13, 3
        s_cbranch_scc1 .La_q00done
        s_cmp_lt_u32 4, s13
        s_cbranch_scc0 .La_q00w3
        ds_load_b128 v[28:31], v10 offset:4096
        ds_load_b128 v[32:35], v10 offset:4112
        s_wait_dscnt 0x2
        s_branch .La_q00f3
.La_q00w3:
        s_wait_dscnt 0x0
.La_q00f3:
        v_fmac_f32 v151, v64, v36
        v_fmac_f32 v151, v65, v37
        v_fmac_f32 v151, v66, v38
        v_fmac_f32 v151, v67, v39
        v_fmac_f32 v151, v68, v40
        v_fmac_f32 v151, v69, v41
        v_fmac_f32 v151, v70, v42
        v_fmac_f32 v151, v71, v43
        s_cmp_le_u32 s13, 4
        s_cbranch_scc1 .La_q00done
        s_cmp_lt_u32 5, s13
        s_cbranch_scc0 .La_q00w4
        ds_load_b128 v[64:67], v10 offset:5120
        ds_load_b128 v[68:71], v10 offset:5136
        s_wait_dscnt 0x2
        s_branch .La_q00f4
.La_q00w4:
        s_wait_dscnt 0x0
.La_q00f4:
        v_fmac_f32 v152, v28, v36
        v_fmac_f32 v152, v29, v37
        v_fmac_f32 v152, v30, v38
        v_fmac_f32 v152, v31, v39
        v_fmac_f32 v152, v32, v40
        v_fmac_f32 v152, v33, v41
        v_fmac_f32 v152, v34, v42
        v_fmac_f32 v152, v35, v43
        s_cmp_le_u32 s13, 5
        s_cbranch_scc1 .La_q00done
        s_cmp_lt_u32 6, s13
        s_cbranch_scc0 .La_q00w5
        ds_load_b128 v[28:31], v10 offset:6144
        ds_load_b128 v[32:35], v10 offset:6160
        s_wait_dscnt 0x2
        s_branch .La_q00f5
.La_q00w5:
        s_wait_dscnt 0x0
.La_q00f5:
        v_fmac_f32 v153, v64, v36
        v_fmac_f32 v153, v65, v37
        v_fmac_f32 v153, v66, v38
        v_fmac_f32 v153, v67, v39
        v_fmac_f32 v153, v68, v40
        v_fmac_f32 v153, v69, v41
        v_fmac_f32 v153, v70, v42
        v_fmac_f32 v153, v71, v43
        s_cmp_le_u32 s13, 6
        s_cbranch_scc1 .La_q00done
        s_cmp_lt_u32 7, s13
        s_cbranch_scc0 .La_q00w6
        ds_load_b128 v[64:67], v10 offset:7168
        ds_load_b128 v[68:71], v10 offset:7184
        s_wait_dscnt 0x2
        s_branch .La_q00f6
.La_q00w6:
        s_wait_dscnt 0x0
.La_q00f6:
        v_fmac_f32 v154, v28, v36
        v_fmac_f32 v154, v29, v37
        v_fmac_f32 v154, v30, v38
        v_fmac_f32 v154, v31, v39
        v_fmac_f32 v154, v32, v40
        v_fmac_f32 v154, v33, v41
        v_fmac_f32 v154, v34, v42
        v_fmac_f32 v154, v35, v43
        s_cmp_le_u32 s13, 7
        s_cbranch_scc1 .La_q00done
        s_cmp_lt_u32 8, s13
        s_cbranch_scc0 .La_q00w7
        ds_load_b128 v[28:31], v10 offset:8192
        ds_load_b128 v[32:35], v10 offset:8208
        s_wait_dscnt 0x2
        s_branch .La_q00f7
.La_q00w7:
        s_wait_dscnt 0x0
.La_q00f7:
        v_fmac_f32 v155, v64, v36
        v_fmac_f32 v155, v65, v37
        v_fmac_f32 v155, v66, v38
        v_fmac_f32 v155, v67, v39
        v_fmac_f32 v155, v68, v40
        v_fmac_f32 v155, v69, v41
        v_fmac_f32 v155, v70, v42
        v_fmac_f32 v155, v71, v43
        s_cmp_le_u32 s13, 8
        s_cbranch_scc1 .La_q00done
        s_cmp_lt_u32 9, s13
        s_cbranch_scc0 .La_q00w8
        ds_load_b128 v[64:67], v10 offset:9216
        ds_load_b128 v[68:71], v10 offset:9232
        s_wait_dscnt 0x2
        s_branch .La_q00f8
.La_q00w8:
        s_wait_dscnt 0x0
.La_q00f8:
        v_fmac_f32 v156, v28, v36
        v_fmac_f32 v156, v29, v37
        v_fmac_f32 v156, v30, v38
        v_fmac_f32 v156, v31, v39
        v_fmac_f32 v156, v32, v40
        v_fmac_f32 v156, v33, v41
        v_fmac_f32 v156, v34, v42
        v_fmac_f32 v156, v35, v43
        s_cmp_le_u32 s13, 9
        s_cbranch_scc1 .La_q00done
        s_cmp_lt_u32 10, s13
        s_cbranch_scc0 .La_q00w9
        ds_load_b128 v[28:31], v10 offset:10240
        ds_load_b128 v[32:35], v10 offset:10256
        s_wait_dscnt 0x2
        s_branch .La_q00f9
.La_q00w9:
        s_wait_dscnt 0x0
.La_q00f9:
        v_fmac_f32 v157, v64, v36
        v_fmac_f32 v157, v65, v37
        v_fmac_f32 v157, v66, v38
        v_fmac_f32 v157, v67, v39
        v_fmac_f32 v157, v68, v40
        v_fmac_f32 v157, v69, v41
        v_fmac_f32 v157, v70, v42
        v_fmac_f32 v157, v71, v43
        s_cmp_le_u32 s13, 10
        s_cbranch_scc1 .La_q00done
        s_cmp_lt_u32 11, s13
        s_cbranch_scc0 .La_q00w10
        ds_load_b128 v[64:67], v10 offset:11264
        ds_load_b128 v[68:71], v10 offset:11280
        s_wait_dscnt 0x2
        s_branch .La_q00f10
.La_q00w10:
        s_wait_dscnt 0x0
.La_q00f10:
        v_fmac_f32 v158, v28, v36
        v_fmac_f32 v158, v29, v37
        v_fmac_f32 v158, v30, v38
        v_fmac_f32 v158, v31, v39
        v_fmac_f32 v158, v32, v40
        v_fmac_f32 v158, v33, v41
        v_fmac_f32 v158, v34, v42
        v_fmac_f32 v158, v35, v43
        s_cmp_le_u32 s13, 11
        s_cbranch_scc1 .La_q00done
        s_cmp_lt_u32 12, s13
        s_cbranch_scc0 .La_q00w11
        ds_load_b128 v[28:31], v10 offset:12288
        ds_load_b128 v[32:35], v10 offset:12304
        s_wait_dscnt 0x2
        s_branch .La_q00f11
.La_q00w11:
        s_wait_dscnt 0x0
.La_q00f11:
        v_fmac_f32 v159, v64, v36
        v_fmac_f32 v159, v65, v37
        v_fmac_f32 v159, v66, v38
        v_fmac_f32 v159, v67, v39
        v_fmac_f32 v159, v68, v40
        v_fmac_f32 v159, v69, v41
        v_fmac_f32 v159, v70, v42
        v_fmac_f32 v159, v71, v43
        s_cmp_le_u32 s13, 12
        s_cbranch_scc1 .La_q00done
        s_cmp_lt_u32 13, s13
        s_cbranch_scc0 .La_q00w12
        ds_load_b128 v[64:67], v10 offset:13312
        ds_load_b128 v[68:71], v10 offset:13328
        s_wait_dscnt 0x2
        s_branch .La_q00f12
.La_q00w12:
        s_wait_dscnt 0x0
.La_q00f12:
        v_fmac_f32 v160, v28, v36
        v_fmac_f32 v160, v29, v37
        v_fmac_f32 v160, v30, v38
        v_fmac_f32 v160, v31, v39
        v_fmac_f32 v160, v32, v40
        v_fmac_f32 v160, v33, v41
        v_fmac_f32 v160, v34, v42
        v_fmac_f32 v160, v35, v43
        s_cmp_le_u32 s13, 13
        s_cbranch_scc1 .La_q00done
        s_cmp_lt_u32 14, s13
        s_cbranch_scc0 .La_q00w13
        ds_load_b128 v[28:31], v10 offset:14336
        ds_load_b128 v[32:35], v10 offset:14352
        s_wait_dscnt 0x2
        s_branch .La_q00f13
.La_q00w13:
        s_wait_dscnt 0x0
.La_q00f13:
        v_fmac_f32 v161, v64, v36
        v_fmac_f32 v161, v65, v37
        v_fmac_f32 v161, v66, v38
        v_fmac_f32 v161, v67, v39
        v_fmac_f32 v161, v68, v40
        v_fmac_f32 v161, v69, v41
        v_fmac_f32 v161, v70, v42
        v_fmac_f32 v161, v71, v43
        s_cmp_le_u32 s13, 14
        s_cbranch_scc1 .La_q00done
        s_cmp_lt_u32 15, s13
        s_cbranch_scc0 .La_q00w14
        ds_load_b128 v[64:67], v10 offset:15360
        ds_load_b128 v[68:71], v10 offset:15376
        s_wait_dscnt 0x2
        s_branch .La_q00f14
.La_q00w14:
        s_wait_dscnt 0x0
.La_q00f14:
        v_fmac_f32 v162, v28, v36
        v_fmac_f32 v162, v29, v37
        v_fmac_f32 v162, v30, v38
        v_fmac_f32 v162, v31, v39
        v_fmac_f32 v162, v32, v40
        v_fmac_f32 v162, v33, v41
        v_fmac_f32 v162, v34, v42
        v_fmac_f32 v162, v35, v43
        s_cmp_le_u32 s13, 15
        s_cbranch_scc1 .La_q00done
        s_wait_dscnt 0x0
        v_fmac_f32 v163, v64, v36
        v_fmac_f32 v163, v65, v37
        v_fmac_f32 v163, v66, v38
        v_fmac_f32 v163, v67, v39
        v_fmac_f32 v163, v68, v40
        v_fmac_f32 v163, v69, v41
        v_fmac_f32 v163, v70, v42
        v_fmac_f32 v163, v71, v43
.La_q00done:
        v_cvt_f32_f16 v36, v16
        v_lshrrev_b32 v37, 16, v16
        v_cvt_f32_f16 v37, v37
        v_cvt_f32_f16 v38, v17
        v_lshrrev_b32 v39, 16, v17
        v_cvt_f32_f16 v39, v39
        v_cvt_f32_f16 v40, v18
        v_lshrrev_b32 v41, 16, v18
        v_cvt_f32_f16 v41, v41
        v_cvt_f32_f16 v42, v19
        v_lshrrev_b32 v43, 16, v19
        v_cvt_f32_f16 v43, v43
        ds_load_b128 v[28:31], v10 offset:32
        ds_load_b128 v[32:35], v10 offset:48
        s_cmp_lt_u32 1, s13
        s_cbranch_scc0 .La_q01w0
        ds_load_b128 v[64:67], v10 offset:1056
        ds_load_b128 v[68:71], v10 offset:1072
        s_wait_dscnt 0x2
        s_branch .La_q01f0
.La_q01w0:
        s_wait_dscnt 0x0
.La_q01f0:
        v_fmac_f32 v148, v28, v36
        v_fmac_f32 v148, v29, v37
        v_fmac_f32 v148, v30, v38
        v_fmac_f32 v148, v31, v39
        v_fmac_f32 v148, v32, v40
        v_fmac_f32 v148, v33, v41
        v_fmac_f32 v148, v34, v42
        v_fmac_f32 v148, v35, v43
        s_cmp_le_u32 s13, 1
        s_cbranch_scc1 .La_q01done
        s_cmp_lt_u32 2, s13
        s_cbranch_scc0 .La_q01w1
        ds_load_b128 v[28:31], v10 offset:2080
        ds_load_b128 v[32:35], v10 offset:2096
        s_wait_dscnt 0x2
        s_branch .La_q01f1
.La_q01w1:
        s_wait_dscnt 0x0
.La_q01f1:
        v_fmac_f32 v149, v64, v36
        v_fmac_f32 v149, v65, v37
        v_fmac_f32 v149, v66, v38
        v_fmac_f32 v149, v67, v39
        v_fmac_f32 v149, v68, v40
        v_fmac_f32 v149, v69, v41
        v_fmac_f32 v149, v70, v42
        v_fmac_f32 v149, v71, v43
        s_cmp_le_u32 s13, 2
        s_cbranch_scc1 .La_q01done
        s_cmp_lt_u32 3, s13
        s_cbranch_scc0 .La_q01w2
        ds_load_b128 v[64:67], v10 offset:3104
        ds_load_b128 v[68:71], v10 offset:3120
        s_wait_dscnt 0x2
        s_branch .La_q01f2
.La_q01w2:
        s_wait_dscnt 0x0
.La_q01f2:
        v_fmac_f32 v150, v28, v36
        v_fmac_f32 v150, v29, v37
        v_fmac_f32 v150, v30, v38
        v_fmac_f32 v150, v31, v39
        v_fmac_f32 v150, v32, v40
        v_fmac_f32 v150, v33, v41
        v_fmac_f32 v150, v34, v42
        v_fmac_f32 v150, v35, v43
        s_cmp_le_u32 s13, 3
        s_cbranch_scc1 .La_q01done
        s_cmp_lt_u32 4, s13
        s_cbranch_scc0 .La_q01w3
        ds_load_b128 v[28:31], v10 offset:4128
        ds_load_b128 v[32:35], v10 offset:4144
        s_wait_dscnt 0x2
        s_branch .La_q01f3
.La_q01w3:
        s_wait_dscnt 0x0
.La_q01f3:
        v_fmac_f32 v151, v64, v36
        v_fmac_f32 v151, v65, v37
        v_fmac_f32 v151, v66, v38
        v_fmac_f32 v151, v67, v39
        v_fmac_f32 v151, v68, v40
        v_fmac_f32 v151, v69, v41
        v_fmac_f32 v151, v70, v42
        v_fmac_f32 v151, v71, v43
        s_cmp_le_u32 s13, 4
        s_cbranch_scc1 .La_q01done
        s_cmp_lt_u32 5, s13
        s_cbranch_scc0 .La_q01w4
        ds_load_b128 v[64:67], v10 offset:5152
        ds_load_b128 v[68:71], v10 offset:5168
        s_wait_dscnt 0x2
        s_branch .La_q01f4
.La_q01w4:
        s_wait_dscnt 0x0
.La_q01f4:
        v_fmac_f32 v152, v28, v36
        v_fmac_f32 v152, v29, v37
        v_fmac_f32 v152, v30, v38
        v_fmac_f32 v152, v31, v39
        v_fmac_f32 v152, v32, v40
        v_fmac_f32 v152, v33, v41
        v_fmac_f32 v152, v34, v42
        v_fmac_f32 v152, v35, v43
        s_cmp_le_u32 s13, 5
        s_cbranch_scc1 .La_q01done
        s_cmp_lt_u32 6, s13
        s_cbranch_scc0 .La_q01w5
        ds_load_b128 v[28:31], v10 offset:6176
        ds_load_b128 v[32:35], v10 offset:6192
        s_wait_dscnt 0x2
        s_branch .La_q01f5
.La_q01w5:
        s_wait_dscnt 0x0
.La_q01f5:
        v_fmac_f32 v153, v64, v36
        v_fmac_f32 v153, v65, v37
        v_fmac_f32 v153, v66, v38
        v_fmac_f32 v153, v67, v39
        v_fmac_f32 v153, v68, v40
        v_fmac_f32 v153, v69, v41
        v_fmac_f32 v153, v70, v42
        v_fmac_f32 v153, v71, v43
        s_cmp_le_u32 s13, 6
        s_cbranch_scc1 .La_q01done
        s_cmp_lt_u32 7, s13
        s_cbranch_scc0 .La_q01w6
        ds_load_b128 v[64:67], v10 offset:7200
        ds_load_b128 v[68:71], v10 offset:7216
        s_wait_dscnt 0x2
        s_branch .La_q01f6
.La_q01w6:
        s_wait_dscnt 0x0
.La_q01f6:
        v_fmac_f32 v154, v28, v36
        v_fmac_f32 v154, v29, v37
        v_fmac_f32 v154, v30, v38
        v_fmac_f32 v154, v31, v39
        v_fmac_f32 v154, v32, v40
        v_fmac_f32 v154, v33, v41
        v_fmac_f32 v154, v34, v42
        v_fmac_f32 v154, v35, v43
        s_cmp_le_u32 s13, 7
        s_cbranch_scc1 .La_q01done
        s_cmp_lt_u32 8, s13
        s_cbranch_scc0 .La_q01w7
        ds_load_b128 v[28:31], v10 offset:8224
        ds_load_b128 v[32:35], v10 offset:8240
        s_wait_dscnt 0x2
        s_branch .La_q01f7
.La_q01w7:
        s_wait_dscnt 0x0
.La_q01f7:
        v_fmac_f32 v155, v64, v36
        v_fmac_f32 v155, v65, v37
        v_fmac_f32 v155, v66, v38
        v_fmac_f32 v155, v67, v39
        v_fmac_f32 v155, v68, v40
        v_fmac_f32 v155, v69, v41
        v_fmac_f32 v155, v70, v42
        v_fmac_f32 v155, v71, v43
        s_cmp_le_u32 s13, 8
        s_cbranch_scc1 .La_q01done
        s_cmp_lt_u32 9, s13
        s_cbranch_scc0 .La_q01w8
        ds_load_b128 v[64:67], v10 offset:9248
        ds_load_b128 v[68:71], v10 offset:9264
        s_wait_dscnt 0x2
        s_branch .La_q01f8
.La_q01w8:
        s_wait_dscnt 0x0
.La_q01f8:
        v_fmac_f32 v156, v28, v36
        v_fmac_f32 v156, v29, v37
        v_fmac_f32 v156, v30, v38
        v_fmac_f32 v156, v31, v39
        v_fmac_f32 v156, v32, v40
        v_fmac_f32 v156, v33, v41
        v_fmac_f32 v156, v34, v42
        v_fmac_f32 v156, v35, v43
        s_cmp_le_u32 s13, 9
        s_cbranch_scc1 .La_q01done
        s_cmp_lt_u32 10, s13
        s_cbranch_scc0 .La_q01w9
        ds_load_b128 v[28:31], v10 offset:10272
        ds_load_b128 v[32:35], v10 offset:10288
        s_wait_dscnt 0x2
        s_branch .La_q01f9
.La_q01w9:
        s_wait_dscnt 0x0
.La_q01f9:
        v_fmac_f32 v157, v64, v36
        v_fmac_f32 v157, v65, v37
        v_fmac_f32 v157, v66, v38
        v_fmac_f32 v157, v67, v39
        v_fmac_f32 v157, v68, v40
        v_fmac_f32 v157, v69, v41
        v_fmac_f32 v157, v70, v42
        v_fmac_f32 v157, v71, v43
        s_cmp_le_u32 s13, 10
        s_cbranch_scc1 .La_q01done
        s_cmp_lt_u32 11, s13
        s_cbranch_scc0 .La_q01w10
        ds_load_b128 v[64:67], v10 offset:11296
        ds_load_b128 v[68:71], v10 offset:11312
        s_wait_dscnt 0x2
        s_branch .La_q01f10
.La_q01w10:
        s_wait_dscnt 0x0
.La_q01f10:
        v_fmac_f32 v158, v28, v36
        v_fmac_f32 v158, v29, v37
        v_fmac_f32 v158, v30, v38
        v_fmac_f32 v158, v31, v39
        v_fmac_f32 v158, v32, v40
        v_fmac_f32 v158, v33, v41
        v_fmac_f32 v158, v34, v42
        v_fmac_f32 v158, v35, v43
        s_cmp_le_u32 s13, 11
        s_cbranch_scc1 .La_q01done
        s_cmp_lt_u32 12, s13
        s_cbranch_scc0 .La_q01w11
        ds_load_b128 v[28:31], v10 offset:12320
        ds_load_b128 v[32:35], v10 offset:12336
        s_wait_dscnt 0x2
        s_branch .La_q01f11
.La_q01w11:
        s_wait_dscnt 0x0
.La_q01f11:
        v_fmac_f32 v159, v64, v36
        v_fmac_f32 v159, v65, v37
        v_fmac_f32 v159, v66, v38
        v_fmac_f32 v159, v67, v39
        v_fmac_f32 v159, v68, v40
        v_fmac_f32 v159, v69, v41
        v_fmac_f32 v159, v70, v42
        v_fmac_f32 v159, v71, v43
        s_cmp_le_u32 s13, 12
        s_cbranch_scc1 .La_q01done
        s_cmp_lt_u32 13, s13
        s_cbranch_scc0 .La_q01w12
        ds_load_b128 v[64:67], v10 offset:13344
        ds_load_b128 v[68:71], v10 offset:13360
        s_wait_dscnt 0x2
        s_branch .La_q01f12
.La_q01w12:
        s_wait_dscnt 0x0
.La_q01f12:
        v_fmac_f32 v160, v28, v36
        v_fmac_f32 v160, v29, v37
        v_fmac_f32 v160, v30, v38
        v_fmac_f32 v160, v31, v39
        v_fmac_f32 v160, v32, v40
        v_fmac_f32 v160, v33, v41
        v_fmac_f32 v160, v34, v42
        v_fmac_f32 v160, v35, v43
        s_cmp_le_u32 s13, 13
        s_cbranch_scc1 .La_q01done
        s_cmp_lt_u32 14, s13
        s_cbranch_scc0 .La_q01w13
        ds_load_b128 v[28:31], v10 offset:14368
        ds_load_b128 v[32:35], v10 offset:14384
        s_wait_dscnt 0x2
        s_branch .La_q01f13
.La_q01w13:
        s_wait_dscnt 0x0
.La_q01f13:
        v_fmac_f32 v161, v64, v36
        v_fmac_f32 v161, v65, v37
        v_fmac_f32 v161, v66, v38
        v_fmac_f32 v161, v67, v39
        v_fmac_f32 v161, v68, v40
        v_fmac_f32 v161, v69, v41
        v_fmac_f32 v161, v70, v42
        v_fmac_f32 v161, v71, v43
        s_cmp_le_u32 s13, 14
        s_cbranch_scc1 .La_q01done
        s_cmp_lt_u32 15, s13
        s_cbranch_scc0 .La_q01w14
        ds_load_b128 v[64:67], v10 offset:15392
        ds_load_b128 v[68:71], v10 offset:15408
        s_wait_dscnt 0x2
        s_branch .La_q01f14
.La_q01w14:
        s_wait_dscnt 0x0
.La_q01f14:
        v_fmac_f32 v162, v28, v36
        v_fmac_f32 v162, v29, v37
        v_fmac_f32 v162, v30, v38
        v_fmac_f32 v162, v31, v39
        v_fmac_f32 v162, v32, v40
        v_fmac_f32 v162, v33, v41
        v_fmac_f32 v162, v34, v42
        v_fmac_f32 v162, v35, v43
        s_cmp_le_u32 s13, 15
        s_cbranch_scc1 .La_q01done
        s_wait_dscnt 0x0
        v_fmac_f32 v163, v64, v36
        v_fmac_f32 v163, v65, v37
        v_fmac_f32 v163, v66, v38
        v_fmac_f32 v163, v67, v39
        v_fmac_f32 v163, v68, v40
        v_fmac_f32 v163, v69, v41
        v_fmac_f32 v163, v70, v42
        v_fmac_f32 v163, v71, v43
.La_q01done:
        v_cvt_f32_f16 v36, v20
        v_lshrrev_b32 v37, 16, v20
        v_cvt_f32_f16 v37, v37
        v_cvt_f32_f16 v38, v21
        v_lshrrev_b32 v39, 16, v21
        v_cvt_f32_f16 v39, v39
        v_cvt_f32_f16 v40, v22
        v_lshrrev_b32 v41, 16, v22
        v_cvt_f32_f16 v41, v41
        v_cvt_f32_f16 v42, v23
        v_lshrrev_b32 v43, 16, v23
        v_cvt_f32_f16 v43, v43
        ds_load_b128 v[28:31], v10 offset:64
        ds_load_b128 v[32:35], v10 offset:80
        s_cmp_lt_u32 1, s13
        s_cbranch_scc0 .La_q02w0
        ds_load_b128 v[64:67], v10 offset:1088
        ds_load_b128 v[68:71], v10 offset:1104
        s_wait_dscnt 0x2
        s_branch .La_q02f0
.La_q02w0:
        s_wait_dscnt 0x0
.La_q02f0:
        v_fmac_f32 v148, v28, v36
        v_fmac_f32 v148, v29, v37
        v_fmac_f32 v148, v30, v38
        v_fmac_f32 v148, v31, v39
        v_fmac_f32 v148, v32, v40
        v_fmac_f32 v148, v33, v41
        v_fmac_f32 v148, v34, v42
        v_fmac_f32 v148, v35, v43
        s_cmp_le_u32 s13, 1
        s_cbranch_scc1 .La_q02done
        s_cmp_lt_u32 2, s13
        s_cbranch_scc0 .La_q02w1
        ds_load_b128 v[28:31], v10 offset:2112
        ds_load_b128 v[32:35], v10 offset:2128
        s_wait_dscnt 0x2
        s_branch .La_q02f1
.La_q02w1:
        s_wait_dscnt 0x0
.La_q02f1:
        v_fmac_f32 v149, v64, v36
        v_fmac_f32 v149, v65, v37
        v_fmac_f32 v149, v66, v38
        v_fmac_f32 v149, v67, v39
        v_fmac_f32 v149, v68, v40
        v_fmac_f32 v149, v69, v41
        v_fmac_f32 v149, v70, v42
        v_fmac_f32 v149, v71, v43
        s_cmp_le_u32 s13, 2
        s_cbranch_scc1 .La_q02done
        s_cmp_lt_u32 3, s13
        s_cbranch_scc0 .La_q02w2
        ds_load_b128 v[64:67], v10 offset:3136
        ds_load_b128 v[68:71], v10 offset:3152
        s_wait_dscnt 0x2
        s_branch .La_q02f2
.La_q02w2:
        s_wait_dscnt 0x0
.La_q02f2:
        v_fmac_f32 v150, v28, v36
        v_fmac_f32 v150, v29, v37
        v_fmac_f32 v150, v30, v38
        v_fmac_f32 v150, v31, v39
        v_fmac_f32 v150, v32, v40
        v_fmac_f32 v150, v33, v41
        v_fmac_f32 v150, v34, v42
        v_fmac_f32 v150, v35, v43
        s_cmp_le_u32 s13, 3
        s_cbranch_scc1 .La_q02done
        s_cmp_lt_u32 4, s13
        s_cbranch_scc0 .La_q02w3
        ds_load_b128 v[28:31], v10 offset:4160
        ds_load_b128 v[32:35], v10 offset:4176
        s_wait_dscnt 0x2
        s_branch .La_q02f3
.La_q02w3:
        s_wait_dscnt 0x0
.La_q02f3:
        v_fmac_f32 v151, v64, v36
        v_fmac_f32 v151, v65, v37
        v_fmac_f32 v151, v66, v38
        v_fmac_f32 v151, v67, v39
        v_fmac_f32 v151, v68, v40
        v_fmac_f32 v151, v69, v41
        v_fmac_f32 v151, v70, v42
        v_fmac_f32 v151, v71, v43
        s_cmp_le_u32 s13, 4
        s_cbranch_scc1 .La_q02done
        s_cmp_lt_u32 5, s13
        s_cbranch_scc0 .La_q02w4
        ds_load_b128 v[64:67], v10 offset:5184
        ds_load_b128 v[68:71], v10 offset:5200
        s_wait_dscnt 0x2
        s_branch .La_q02f4
.La_q02w4:
        s_wait_dscnt 0x0
.La_q02f4:
        v_fmac_f32 v152, v28, v36
        v_fmac_f32 v152, v29, v37
        v_fmac_f32 v152, v30, v38
        v_fmac_f32 v152, v31, v39
        v_fmac_f32 v152, v32, v40
        v_fmac_f32 v152, v33, v41
        v_fmac_f32 v152, v34, v42
        v_fmac_f32 v152, v35, v43
        s_cmp_le_u32 s13, 5
        s_cbranch_scc1 .La_q02done
        s_cmp_lt_u32 6, s13
        s_cbranch_scc0 .La_q02w5
        ds_load_b128 v[28:31], v10 offset:6208
        ds_load_b128 v[32:35], v10 offset:6224
        s_wait_dscnt 0x2
        s_branch .La_q02f5
.La_q02w5:
        s_wait_dscnt 0x0
.La_q02f5:
        v_fmac_f32 v153, v64, v36
        v_fmac_f32 v153, v65, v37
        v_fmac_f32 v153, v66, v38
        v_fmac_f32 v153, v67, v39
        v_fmac_f32 v153, v68, v40
        v_fmac_f32 v153, v69, v41
        v_fmac_f32 v153, v70, v42
        v_fmac_f32 v153, v71, v43
        s_cmp_le_u32 s13, 6
        s_cbranch_scc1 .La_q02done
        s_cmp_lt_u32 7, s13
        s_cbranch_scc0 .La_q02w6
        ds_load_b128 v[64:67], v10 offset:7232
        ds_load_b128 v[68:71], v10 offset:7248
        s_wait_dscnt 0x2
        s_branch .La_q02f6
.La_q02w6:
        s_wait_dscnt 0x0
.La_q02f6:
        v_fmac_f32 v154, v28, v36
        v_fmac_f32 v154, v29, v37
        v_fmac_f32 v154, v30, v38
        v_fmac_f32 v154, v31, v39
        v_fmac_f32 v154, v32, v40
        v_fmac_f32 v154, v33, v41
        v_fmac_f32 v154, v34, v42
        v_fmac_f32 v154, v35, v43
        s_cmp_le_u32 s13, 7
        s_cbranch_scc1 .La_q02done
        s_cmp_lt_u32 8, s13
        s_cbranch_scc0 .La_q02w7
        ds_load_b128 v[28:31], v10 offset:8256
        ds_load_b128 v[32:35], v10 offset:8272
        s_wait_dscnt 0x2
        s_branch .La_q02f7
.La_q02w7:
        s_wait_dscnt 0x0
.La_q02f7:
        v_fmac_f32 v155, v64, v36
        v_fmac_f32 v155, v65, v37
        v_fmac_f32 v155, v66, v38
        v_fmac_f32 v155, v67, v39
        v_fmac_f32 v155, v68, v40
        v_fmac_f32 v155, v69, v41
        v_fmac_f32 v155, v70, v42
        v_fmac_f32 v155, v71, v43
        s_cmp_le_u32 s13, 8
        s_cbranch_scc1 .La_q02done
        s_cmp_lt_u32 9, s13
        s_cbranch_scc0 .La_q02w8
        ds_load_b128 v[64:67], v10 offset:9280
        ds_load_b128 v[68:71], v10 offset:9296
        s_wait_dscnt 0x2
        s_branch .La_q02f8
.La_q02w8:
        s_wait_dscnt 0x0
.La_q02f8:
        v_fmac_f32 v156, v28, v36
        v_fmac_f32 v156, v29, v37
        v_fmac_f32 v156, v30, v38
        v_fmac_f32 v156, v31, v39
        v_fmac_f32 v156, v32, v40
        v_fmac_f32 v156, v33, v41
        v_fmac_f32 v156, v34, v42
        v_fmac_f32 v156, v35, v43
        s_cmp_le_u32 s13, 9
        s_cbranch_scc1 .La_q02done
        s_cmp_lt_u32 10, s13
        s_cbranch_scc0 .La_q02w9
        ds_load_b128 v[28:31], v10 offset:10304
        ds_load_b128 v[32:35], v10 offset:10320
        s_wait_dscnt 0x2
        s_branch .La_q02f9
.La_q02w9:
        s_wait_dscnt 0x0
.La_q02f9:
        v_fmac_f32 v157, v64, v36
        v_fmac_f32 v157, v65, v37
        v_fmac_f32 v157, v66, v38
        v_fmac_f32 v157, v67, v39
        v_fmac_f32 v157, v68, v40
        v_fmac_f32 v157, v69, v41
        v_fmac_f32 v157, v70, v42
        v_fmac_f32 v157, v71, v43
        s_cmp_le_u32 s13, 10
        s_cbranch_scc1 .La_q02done
        s_cmp_lt_u32 11, s13
        s_cbranch_scc0 .La_q02w10
        ds_load_b128 v[64:67], v10 offset:11328
        ds_load_b128 v[68:71], v10 offset:11344
        s_wait_dscnt 0x2
        s_branch .La_q02f10
.La_q02w10:
        s_wait_dscnt 0x0
.La_q02f10:
        v_fmac_f32 v158, v28, v36
        v_fmac_f32 v158, v29, v37
        v_fmac_f32 v158, v30, v38
        v_fmac_f32 v158, v31, v39
        v_fmac_f32 v158, v32, v40
        v_fmac_f32 v158, v33, v41
        v_fmac_f32 v158, v34, v42
        v_fmac_f32 v158, v35, v43
        s_cmp_le_u32 s13, 11
        s_cbranch_scc1 .La_q02done
        s_cmp_lt_u32 12, s13
        s_cbranch_scc0 .La_q02w11
        ds_load_b128 v[28:31], v10 offset:12352
        ds_load_b128 v[32:35], v10 offset:12368
        s_wait_dscnt 0x2
        s_branch .La_q02f11
.La_q02w11:
        s_wait_dscnt 0x0
.La_q02f11:
        v_fmac_f32 v159, v64, v36
        v_fmac_f32 v159, v65, v37
        v_fmac_f32 v159, v66, v38
        v_fmac_f32 v159, v67, v39
        v_fmac_f32 v159, v68, v40
        v_fmac_f32 v159, v69, v41
        v_fmac_f32 v159, v70, v42
        v_fmac_f32 v159, v71, v43
        s_cmp_le_u32 s13, 12
        s_cbranch_scc1 .La_q02done
        s_cmp_lt_u32 13, s13
        s_cbranch_scc0 .La_q02w12
        ds_load_b128 v[64:67], v10 offset:13376
        ds_load_b128 v[68:71], v10 offset:13392
        s_wait_dscnt 0x2
        s_branch .La_q02f12
.La_q02w12:
        s_wait_dscnt 0x0
.La_q02f12:
        v_fmac_f32 v160, v28, v36
        v_fmac_f32 v160, v29, v37
        v_fmac_f32 v160, v30, v38
        v_fmac_f32 v160, v31, v39
        v_fmac_f32 v160, v32, v40
        v_fmac_f32 v160, v33, v41
        v_fmac_f32 v160, v34, v42
        v_fmac_f32 v160, v35, v43
        s_cmp_le_u32 s13, 13
        s_cbranch_scc1 .La_q02done
        s_cmp_lt_u32 14, s13
        s_cbranch_scc0 .La_q02w13
        ds_load_b128 v[28:31], v10 offset:14400
        ds_load_b128 v[32:35], v10 offset:14416
        s_wait_dscnt 0x2
        s_branch .La_q02f13
.La_q02w13:
        s_wait_dscnt 0x0
.La_q02f13:
        v_fmac_f32 v161, v64, v36
        v_fmac_f32 v161, v65, v37
        v_fmac_f32 v161, v66, v38
        v_fmac_f32 v161, v67, v39
        v_fmac_f32 v161, v68, v40
        v_fmac_f32 v161, v69, v41
        v_fmac_f32 v161, v70, v42
        v_fmac_f32 v161, v71, v43
        s_cmp_le_u32 s13, 14
        s_cbranch_scc1 .La_q02done
        s_cmp_lt_u32 15, s13
        s_cbranch_scc0 .La_q02w14
        ds_load_b128 v[64:67], v10 offset:15424
        ds_load_b128 v[68:71], v10 offset:15440
        s_wait_dscnt 0x2
        s_branch .La_q02f14
.La_q02w14:
        s_wait_dscnt 0x0
.La_q02f14:
        v_fmac_f32 v162, v28, v36
        v_fmac_f32 v162, v29, v37
        v_fmac_f32 v162, v30, v38
        v_fmac_f32 v162, v31, v39
        v_fmac_f32 v162, v32, v40
        v_fmac_f32 v162, v33, v41
        v_fmac_f32 v162, v34, v42
        v_fmac_f32 v162, v35, v43
        s_cmp_le_u32 s13, 15
        s_cbranch_scc1 .La_q02done
        s_wait_dscnt 0x0
        v_fmac_f32 v163, v64, v36
        v_fmac_f32 v163, v65, v37
        v_fmac_f32 v163, v66, v38
        v_fmac_f32 v163, v67, v39
        v_fmac_f32 v163, v68, v40
        v_fmac_f32 v163, v69, v41
        v_fmac_f32 v163, v70, v42
        v_fmac_f32 v163, v71, v43
.La_q02done:
        v_cvt_f32_f16 v36, v24
        v_lshrrev_b32 v37, 16, v24
        v_cvt_f32_f16 v37, v37
        v_cvt_f32_f16 v38, v25
        v_lshrrev_b32 v39, 16, v25
        v_cvt_f32_f16 v39, v39
        v_cvt_f32_f16 v40, v26
        v_lshrrev_b32 v41, 16, v26
        v_cvt_f32_f16 v41, v41
        v_cvt_f32_f16 v42, v27
        v_lshrrev_b32 v43, 16, v27
        v_cvt_f32_f16 v43, v43
        ds_load_b128 v[28:31], v10 offset:96
        ds_load_b128 v[32:35], v10 offset:112
        s_cmp_lt_u32 1, s13
        s_cbranch_scc0 .La_q03w0
        ds_load_b128 v[64:67], v10 offset:1120
        ds_load_b128 v[68:71], v10 offset:1136
        s_wait_dscnt 0x2
        s_branch .La_q03f0
.La_q03w0:
        s_wait_dscnt 0x0
.La_q03f0:
        v_fmac_f32 v148, v28, v36
        v_fmac_f32 v148, v29, v37
        v_fmac_f32 v148, v30, v38
        v_fmac_f32 v148, v31, v39
        v_fmac_f32 v148, v32, v40
        v_fmac_f32 v148, v33, v41
        v_fmac_f32 v148, v34, v42
        v_fmac_f32 v148, v35, v43
        s_cmp_le_u32 s13, 1
        s_cbranch_scc1 .La_q03done
        s_cmp_lt_u32 2, s13
        s_cbranch_scc0 .La_q03w1
        ds_load_b128 v[28:31], v10 offset:2144
        ds_load_b128 v[32:35], v10 offset:2160
        s_wait_dscnt 0x2
        s_branch .La_q03f1
.La_q03w1:
        s_wait_dscnt 0x0
.La_q03f1:
        v_fmac_f32 v149, v64, v36
        v_fmac_f32 v149, v65, v37
        v_fmac_f32 v149, v66, v38
        v_fmac_f32 v149, v67, v39
        v_fmac_f32 v149, v68, v40
        v_fmac_f32 v149, v69, v41
        v_fmac_f32 v149, v70, v42
        v_fmac_f32 v149, v71, v43
        s_cmp_le_u32 s13, 2
        s_cbranch_scc1 .La_q03done
        s_cmp_lt_u32 3, s13
        s_cbranch_scc0 .La_q03w2
        ds_load_b128 v[64:67], v10 offset:3168
        ds_load_b128 v[68:71], v10 offset:3184
        s_wait_dscnt 0x2
        s_branch .La_q03f2
.La_q03w2:
        s_wait_dscnt 0x0
.La_q03f2:
        v_fmac_f32 v150, v28, v36
        v_fmac_f32 v150, v29, v37
        v_fmac_f32 v150, v30, v38
        v_fmac_f32 v150, v31, v39
        v_fmac_f32 v150, v32, v40
        v_fmac_f32 v150, v33, v41
        v_fmac_f32 v150, v34, v42
        v_fmac_f32 v150, v35, v43
        s_cmp_le_u32 s13, 3
        s_cbranch_scc1 .La_q03done
        s_cmp_lt_u32 4, s13
        s_cbranch_scc0 .La_q03w3
        ds_load_b128 v[28:31], v10 offset:4192
        ds_load_b128 v[32:35], v10 offset:4208
        s_wait_dscnt 0x2
        s_branch .La_q03f3
.La_q03w3:
        s_wait_dscnt 0x0
.La_q03f3:
        v_fmac_f32 v151, v64, v36
        v_fmac_f32 v151, v65, v37
        v_fmac_f32 v151, v66, v38
        v_fmac_f32 v151, v67, v39
        v_fmac_f32 v151, v68, v40
        v_fmac_f32 v151, v69, v41
        v_fmac_f32 v151, v70, v42
        v_fmac_f32 v151, v71, v43
        s_cmp_le_u32 s13, 4
        s_cbranch_scc1 .La_q03done
        s_cmp_lt_u32 5, s13
        s_cbranch_scc0 .La_q03w4
        ds_load_b128 v[64:67], v10 offset:5216
        ds_load_b128 v[68:71], v10 offset:5232
        s_wait_dscnt 0x2
        s_branch .La_q03f4
.La_q03w4:
        s_wait_dscnt 0x0
.La_q03f4:
        v_fmac_f32 v152, v28, v36
        v_fmac_f32 v152, v29, v37
        v_fmac_f32 v152, v30, v38
        v_fmac_f32 v152, v31, v39
        v_fmac_f32 v152, v32, v40
        v_fmac_f32 v152, v33, v41
        v_fmac_f32 v152, v34, v42
        v_fmac_f32 v152, v35, v43
        s_cmp_le_u32 s13, 5
        s_cbranch_scc1 .La_q03done
        s_cmp_lt_u32 6, s13
        s_cbranch_scc0 .La_q03w5
        ds_load_b128 v[28:31], v10 offset:6240
        ds_load_b128 v[32:35], v10 offset:6256
        s_wait_dscnt 0x2
        s_branch .La_q03f5
.La_q03w5:
        s_wait_dscnt 0x0
.La_q03f5:
        v_fmac_f32 v153, v64, v36
        v_fmac_f32 v153, v65, v37
        v_fmac_f32 v153, v66, v38
        v_fmac_f32 v153, v67, v39
        v_fmac_f32 v153, v68, v40
        v_fmac_f32 v153, v69, v41
        v_fmac_f32 v153, v70, v42
        v_fmac_f32 v153, v71, v43
        s_cmp_le_u32 s13, 6
        s_cbranch_scc1 .La_q03done
        s_cmp_lt_u32 7, s13
        s_cbranch_scc0 .La_q03w6
        ds_load_b128 v[64:67], v10 offset:7264
        ds_load_b128 v[68:71], v10 offset:7280
        s_wait_dscnt 0x2
        s_branch .La_q03f6
.La_q03w6:
        s_wait_dscnt 0x0
.La_q03f6:
        v_fmac_f32 v154, v28, v36
        v_fmac_f32 v154, v29, v37
        v_fmac_f32 v154, v30, v38
        v_fmac_f32 v154, v31, v39
        v_fmac_f32 v154, v32, v40
        v_fmac_f32 v154, v33, v41
        v_fmac_f32 v154, v34, v42
        v_fmac_f32 v154, v35, v43
        s_cmp_le_u32 s13, 7
        s_cbranch_scc1 .La_q03done
        s_cmp_lt_u32 8, s13
        s_cbranch_scc0 .La_q03w7
        ds_load_b128 v[28:31], v10 offset:8288
        ds_load_b128 v[32:35], v10 offset:8304
        s_wait_dscnt 0x2
        s_branch .La_q03f7
.La_q03w7:
        s_wait_dscnt 0x0
.La_q03f7:
        v_fmac_f32 v155, v64, v36
        v_fmac_f32 v155, v65, v37
        v_fmac_f32 v155, v66, v38
        v_fmac_f32 v155, v67, v39
        v_fmac_f32 v155, v68, v40
        v_fmac_f32 v155, v69, v41
        v_fmac_f32 v155, v70, v42
        v_fmac_f32 v155, v71, v43
        s_cmp_le_u32 s13, 8
        s_cbranch_scc1 .La_q03done
        s_cmp_lt_u32 9, s13
        s_cbranch_scc0 .La_q03w8
        ds_load_b128 v[64:67], v10 offset:9312
        ds_load_b128 v[68:71], v10 offset:9328
        s_wait_dscnt 0x2
        s_branch .La_q03f8
.La_q03w8:
        s_wait_dscnt 0x0
.La_q03f8:
        v_fmac_f32 v156, v28, v36
        v_fmac_f32 v156, v29, v37
        v_fmac_f32 v156, v30, v38
        v_fmac_f32 v156, v31, v39
        v_fmac_f32 v156, v32, v40
        v_fmac_f32 v156, v33, v41
        v_fmac_f32 v156, v34, v42
        v_fmac_f32 v156, v35, v43
        s_cmp_le_u32 s13, 9
        s_cbranch_scc1 .La_q03done
        s_cmp_lt_u32 10, s13
        s_cbranch_scc0 .La_q03w9
        ds_load_b128 v[28:31], v10 offset:10336
        ds_load_b128 v[32:35], v10 offset:10352
        s_wait_dscnt 0x2
        s_branch .La_q03f9
.La_q03w9:
        s_wait_dscnt 0x0
.La_q03f9:
        v_fmac_f32 v157, v64, v36
        v_fmac_f32 v157, v65, v37
        v_fmac_f32 v157, v66, v38
        v_fmac_f32 v157, v67, v39
        v_fmac_f32 v157, v68, v40
        v_fmac_f32 v157, v69, v41
        v_fmac_f32 v157, v70, v42
        v_fmac_f32 v157, v71, v43
        s_cmp_le_u32 s13, 10
        s_cbranch_scc1 .La_q03done
        s_cmp_lt_u32 11, s13
        s_cbranch_scc0 .La_q03w10
        ds_load_b128 v[64:67], v10 offset:11360
        ds_load_b128 v[68:71], v10 offset:11376
        s_wait_dscnt 0x2
        s_branch .La_q03f10
.La_q03w10:
        s_wait_dscnt 0x0
.La_q03f10:
        v_fmac_f32 v158, v28, v36
        v_fmac_f32 v158, v29, v37
        v_fmac_f32 v158, v30, v38
        v_fmac_f32 v158, v31, v39
        v_fmac_f32 v158, v32, v40
        v_fmac_f32 v158, v33, v41
        v_fmac_f32 v158, v34, v42
        v_fmac_f32 v158, v35, v43
        s_cmp_le_u32 s13, 11
        s_cbranch_scc1 .La_q03done
        s_cmp_lt_u32 12, s13
        s_cbranch_scc0 .La_q03w11
        ds_load_b128 v[28:31], v10 offset:12384
        ds_load_b128 v[32:35], v10 offset:12400
        s_wait_dscnt 0x2
        s_branch .La_q03f11
.La_q03w11:
        s_wait_dscnt 0x0
.La_q03f11:
        v_fmac_f32 v159, v64, v36
        v_fmac_f32 v159, v65, v37
        v_fmac_f32 v159, v66, v38
        v_fmac_f32 v159, v67, v39
        v_fmac_f32 v159, v68, v40
        v_fmac_f32 v159, v69, v41
        v_fmac_f32 v159, v70, v42
        v_fmac_f32 v159, v71, v43
        s_cmp_le_u32 s13, 12
        s_cbranch_scc1 .La_q03done
        s_cmp_lt_u32 13, s13
        s_cbranch_scc0 .La_q03w12
        ds_load_b128 v[64:67], v10 offset:13408
        ds_load_b128 v[68:71], v10 offset:13424
        s_wait_dscnt 0x2
        s_branch .La_q03f12
.La_q03w12:
        s_wait_dscnt 0x0
.La_q03f12:
        v_fmac_f32 v160, v28, v36
        v_fmac_f32 v160, v29, v37
        v_fmac_f32 v160, v30, v38
        v_fmac_f32 v160, v31, v39
        v_fmac_f32 v160, v32, v40
        v_fmac_f32 v160, v33, v41
        v_fmac_f32 v160, v34, v42
        v_fmac_f32 v160, v35, v43
        s_cmp_le_u32 s13, 13
        s_cbranch_scc1 .La_q03done
        s_cmp_lt_u32 14, s13
        s_cbranch_scc0 .La_q03w13
        ds_load_b128 v[28:31], v10 offset:14432
        ds_load_b128 v[32:35], v10 offset:14448
        s_wait_dscnt 0x2
        s_branch .La_q03f13
.La_q03w13:
        s_wait_dscnt 0x0
.La_q03f13:
        v_fmac_f32 v161, v64, v36
        v_fmac_f32 v161, v65, v37
        v_fmac_f32 v161, v66, v38
        v_fmac_f32 v161, v67, v39
        v_fmac_f32 v161, v68, v40
        v_fmac_f32 v161, v69, v41
        v_fmac_f32 v161, v70, v42
        v_fmac_f32 v161, v71, v43
        s_cmp_le_u32 s13, 14
        s_cbranch_scc1 .La_q03done
        s_cmp_lt_u32 15, s13
        s_cbranch_scc0 .La_q03w14
        ds_load_b128 v[64:67], v10 offset:15456
        ds_load_b128 v[68:71], v10 offset:15472
        s_wait_dscnt 0x2
        s_branch .La_q03f14
.La_q03w14:
        s_wait_dscnt 0x0
.La_q03f14:
        v_fmac_f32 v162, v28, v36
        v_fmac_f32 v162, v29, v37
        v_fmac_f32 v162, v30, v38
        v_fmac_f32 v162, v31, v39
        v_fmac_f32 v162, v32, v40
        v_fmac_f32 v162, v33, v41
        v_fmac_f32 v162, v34, v42
        v_fmac_f32 v162, v35, v43
        s_cmp_le_u32 s13, 15
        s_cbranch_scc1 .La_q03done
        s_wait_dscnt 0x0
        v_fmac_f32 v163, v64, v36
        v_fmac_f32 v163, v65, v37
        v_fmac_f32 v163, v66, v38
        v_fmac_f32 v163, v67, v39
        v_fmac_f32 v163, v68, v40
        v_fmac_f32 v163, v69, v41
        v_fmac_f32 v163, v70, v42
        v_fmac_f32 v163, v71, v43
.La_q03done:
        s_wait_loadcnt 0x0
        v_cvt_f32_f16 v36, v48
        v_lshrrev_b32 v37, 16, v48
        v_cvt_f32_f16 v37, v37
        v_cvt_f32_f16 v38, v49
        v_lshrrev_b32 v39, 16, v49
        v_cvt_f32_f16 v39, v39
        v_cvt_f32_f16 v40, v50
        v_lshrrev_b32 v41, 16, v50
        v_cvt_f32_f16 v41, v41
        v_cvt_f32_f16 v42, v51
        v_lshrrev_b32 v43, 16, v51
        v_cvt_f32_f16 v43, v43
        ds_load_b128 v[28:31], v10 offset:128
        ds_load_b128 v[32:35], v10 offset:144
        s_cmp_lt_u32 1, s13
        s_cbranch_scc0 .La_q10w0
        ds_load_b128 v[64:67], v10 offset:1152
        ds_load_b128 v[68:71], v10 offset:1168
        s_wait_dscnt 0x2
        s_branch .La_q10f0
.La_q10w0:
        s_wait_dscnt 0x0
.La_q10f0:
        v_fmac_f32 v148, v28, v36
        v_fmac_f32 v148, v29, v37
        v_fmac_f32 v148, v30, v38
        v_fmac_f32 v148, v31, v39
        v_fmac_f32 v148, v32, v40
        v_fmac_f32 v148, v33, v41
        v_fmac_f32 v148, v34, v42
        v_fmac_f32 v148, v35, v43
        s_cmp_le_u32 s13, 1
        s_cbranch_scc1 .La_q10done
        s_cmp_lt_u32 2, s13
        s_cbranch_scc0 .La_q10w1
        ds_load_b128 v[28:31], v10 offset:2176
        ds_load_b128 v[32:35], v10 offset:2192
        s_wait_dscnt 0x2
        s_branch .La_q10f1
.La_q10w1:
        s_wait_dscnt 0x0
.La_q10f1:
        v_fmac_f32 v149, v64, v36
        v_fmac_f32 v149, v65, v37
        v_fmac_f32 v149, v66, v38
        v_fmac_f32 v149, v67, v39
        v_fmac_f32 v149, v68, v40
        v_fmac_f32 v149, v69, v41
        v_fmac_f32 v149, v70, v42
        v_fmac_f32 v149, v71, v43
        s_cmp_le_u32 s13, 2
        s_cbranch_scc1 .La_q10done
        s_cmp_lt_u32 3, s13
        s_cbranch_scc0 .La_q10w2
        ds_load_b128 v[64:67], v10 offset:3200
        ds_load_b128 v[68:71], v10 offset:3216
        s_wait_dscnt 0x2
        s_branch .La_q10f2
.La_q10w2:
        s_wait_dscnt 0x0
.La_q10f2:
        v_fmac_f32 v150, v28, v36
        v_fmac_f32 v150, v29, v37
        v_fmac_f32 v150, v30, v38
        v_fmac_f32 v150, v31, v39
        v_fmac_f32 v150, v32, v40
        v_fmac_f32 v150, v33, v41
        v_fmac_f32 v150, v34, v42
        v_fmac_f32 v150, v35, v43
        s_cmp_le_u32 s13, 3
        s_cbranch_scc1 .La_q10done
        s_cmp_lt_u32 4, s13
        s_cbranch_scc0 .La_q10w3
        ds_load_b128 v[28:31], v10 offset:4224
        ds_load_b128 v[32:35], v10 offset:4240
        s_wait_dscnt 0x2
        s_branch .La_q10f3
.La_q10w3:
        s_wait_dscnt 0x0
.La_q10f3:
        v_fmac_f32 v151, v64, v36
        v_fmac_f32 v151, v65, v37
        v_fmac_f32 v151, v66, v38
        v_fmac_f32 v151, v67, v39
        v_fmac_f32 v151, v68, v40
        v_fmac_f32 v151, v69, v41
        v_fmac_f32 v151, v70, v42
        v_fmac_f32 v151, v71, v43
        s_cmp_le_u32 s13, 4
        s_cbranch_scc1 .La_q10done
        s_cmp_lt_u32 5, s13
        s_cbranch_scc0 .La_q10w4
        ds_load_b128 v[64:67], v10 offset:5248
        ds_load_b128 v[68:71], v10 offset:5264
        s_wait_dscnt 0x2
        s_branch .La_q10f4
.La_q10w4:
        s_wait_dscnt 0x0
.La_q10f4:
        v_fmac_f32 v152, v28, v36
        v_fmac_f32 v152, v29, v37
        v_fmac_f32 v152, v30, v38
        v_fmac_f32 v152, v31, v39
        v_fmac_f32 v152, v32, v40
        v_fmac_f32 v152, v33, v41
        v_fmac_f32 v152, v34, v42
        v_fmac_f32 v152, v35, v43
        s_cmp_le_u32 s13, 5
        s_cbranch_scc1 .La_q10done
        s_cmp_lt_u32 6, s13
        s_cbranch_scc0 .La_q10w5
        ds_load_b128 v[28:31], v10 offset:6272
        ds_load_b128 v[32:35], v10 offset:6288
        s_wait_dscnt 0x2
        s_branch .La_q10f5
.La_q10w5:
        s_wait_dscnt 0x0
.La_q10f5:
        v_fmac_f32 v153, v64, v36
        v_fmac_f32 v153, v65, v37
        v_fmac_f32 v153, v66, v38
        v_fmac_f32 v153, v67, v39
        v_fmac_f32 v153, v68, v40
        v_fmac_f32 v153, v69, v41
        v_fmac_f32 v153, v70, v42
        v_fmac_f32 v153, v71, v43
        s_cmp_le_u32 s13, 6
        s_cbranch_scc1 .La_q10done
        s_cmp_lt_u32 7, s13
        s_cbranch_scc0 .La_q10w6
        ds_load_b128 v[64:67], v10 offset:7296
        ds_load_b128 v[68:71], v10 offset:7312
        s_wait_dscnt 0x2
        s_branch .La_q10f6
.La_q10w6:
        s_wait_dscnt 0x0
.La_q10f6:
        v_fmac_f32 v154, v28, v36
        v_fmac_f32 v154, v29, v37
        v_fmac_f32 v154, v30, v38
        v_fmac_f32 v154, v31, v39
        v_fmac_f32 v154, v32, v40
        v_fmac_f32 v154, v33, v41
        v_fmac_f32 v154, v34, v42
        v_fmac_f32 v154, v35, v43
        s_cmp_le_u32 s13, 7
        s_cbranch_scc1 .La_q10done
        s_cmp_lt_u32 8, s13
        s_cbranch_scc0 .La_q10w7
        ds_load_b128 v[28:31], v10 offset:8320
        ds_load_b128 v[32:35], v10 offset:8336
        s_wait_dscnt 0x2
        s_branch .La_q10f7
.La_q10w7:
        s_wait_dscnt 0x0
.La_q10f7:
        v_fmac_f32 v155, v64, v36
        v_fmac_f32 v155, v65, v37
        v_fmac_f32 v155, v66, v38
        v_fmac_f32 v155, v67, v39
        v_fmac_f32 v155, v68, v40
        v_fmac_f32 v155, v69, v41
        v_fmac_f32 v155, v70, v42
        v_fmac_f32 v155, v71, v43
        s_cmp_le_u32 s13, 8
        s_cbranch_scc1 .La_q10done
        s_cmp_lt_u32 9, s13
        s_cbranch_scc0 .La_q10w8
        ds_load_b128 v[64:67], v10 offset:9344
        ds_load_b128 v[68:71], v10 offset:9360
        s_wait_dscnt 0x2
        s_branch .La_q10f8
.La_q10w8:
        s_wait_dscnt 0x0
.La_q10f8:
        v_fmac_f32 v156, v28, v36
        v_fmac_f32 v156, v29, v37
        v_fmac_f32 v156, v30, v38
        v_fmac_f32 v156, v31, v39
        v_fmac_f32 v156, v32, v40
        v_fmac_f32 v156, v33, v41
        v_fmac_f32 v156, v34, v42
        v_fmac_f32 v156, v35, v43
        s_cmp_le_u32 s13, 9
        s_cbranch_scc1 .La_q10done
        s_cmp_lt_u32 10, s13
        s_cbranch_scc0 .La_q10w9
        ds_load_b128 v[28:31], v10 offset:10368
        ds_load_b128 v[32:35], v10 offset:10384
        s_wait_dscnt 0x2
        s_branch .La_q10f9
.La_q10w9:
        s_wait_dscnt 0x0
.La_q10f9:
        v_fmac_f32 v157, v64, v36
        v_fmac_f32 v157, v65, v37
        v_fmac_f32 v157, v66, v38
        v_fmac_f32 v157, v67, v39
        v_fmac_f32 v157, v68, v40
        v_fmac_f32 v157, v69, v41
        v_fmac_f32 v157, v70, v42
        v_fmac_f32 v157, v71, v43
        s_cmp_le_u32 s13, 10
        s_cbranch_scc1 .La_q10done
        s_cmp_lt_u32 11, s13
        s_cbranch_scc0 .La_q10w10
        ds_load_b128 v[64:67], v10 offset:11392
        ds_load_b128 v[68:71], v10 offset:11408
        s_wait_dscnt 0x2
        s_branch .La_q10f10
.La_q10w10:
        s_wait_dscnt 0x0
.La_q10f10:
        v_fmac_f32 v158, v28, v36
        v_fmac_f32 v158, v29, v37
        v_fmac_f32 v158, v30, v38
        v_fmac_f32 v158, v31, v39
        v_fmac_f32 v158, v32, v40
        v_fmac_f32 v158, v33, v41
        v_fmac_f32 v158, v34, v42
        v_fmac_f32 v158, v35, v43
        s_cmp_le_u32 s13, 11
        s_cbranch_scc1 .La_q10done
        s_cmp_lt_u32 12, s13
        s_cbranch_scc0 .La_q10w11
        ds_load_b128 v[28:31], v10 offset:12416
        ds_load_b128 v[32:35], v10 offset:12432
        s_wait_dscnt 0x2
        s_branch .La_q10f11
.La_q10w11:
        s_wait_dscnt 0x0
.La_q10f11:
        v_fmac_f32 v159, v64, v36
        v_fmac_f32 v159, v65, v37
        v_fmac_f32 v159, v66, v38
        v_fmac_f32 v159, v67, v39
        v_fmac_f32 v159, v68, v40
        v_fmac_f32 v159, v69, v41
        v_fmac_f32 v159, v70, v42
        v_fmac_f32 v159, v71, v43
        s_cmp_le_u32 s13, 12
        s_cbranch_scc1 .La_q10done
        s_cmp_lt_u32 13, s13
        s_cbranch_scc0 .La_q10w12
        ds_load_b128 v[64:67], v10 offset:13440
        ds_load_b128 v[68:71], v10 offset:13456
        s_wait_dscnt 0x2
        s_branch .La_q10f12
.La_q10w12:
        s_wait_dscnt 0x0
.La_q10f12:
        v_fmac_f32 v160, v28, v36
        v_fmac_f32 v160, v29, v37
        v_fmac_f32 v160, v30, v38
        v_fmac_f32 v160, v31, v39
        v_fmac_f32 v160, v32, v40
        v_fmac_f32 v160, v33, v41
        v_fmac_f32 v160, v34, v42
        v_fmac_f32 v160, v35, v43
        s_cmp_le_u32 s13, 13
        s_cbranch_scc1 .La_q10done
        s_cmp_lt_u32 14, s13
        s_cbranch_scc0 .La_q10w13
        ds_load_b128 v[28:31], v10 offset:14464
        ds_load_b128 v[32:35], v10 offset:14480
        s_wait_dscnt 0x2
        s_branch .La_q10f13
.La_q10w13:
        s_wait_dscnt 0x0
.La_q10f13:
        v_fmac_f32 v161, v64, v36
        v_fmac_f32 v161, v65, v37
        v_fmac_f32 v161, v66, v38
        v_fmac_f32 v161, v67, v39
        v_fmac_f32 v161, v68, v40
        v_fmac_f32 v161, v69, v41
        v_fmac_f32 v161, v70, v42
        v_fmac_f32 v161, v71, v43
        s_cmp_le_u32 s13, 14
        s_cbranch_scc1 .La_q10done
        s_cmp_lt_u32 15, s13
        s_cbranch_scc0 .La_q10w14
        ds_load_b128 v[64:67], v10 offset:15488
        ds_load_b128 v[68:71], v10 offset:15504
        s_wait_dscnt 0x2
        s_branch .La_q10f14
.La_q10w14:
        s_wait_dscnt 0x0
.La_q10f14:
        v_fmac_f32 v162, v28, v36
        v_fmac_f32 v162, v29, v37
        v_fmac_f32 v162, v30, v38
        v_fmac_f32 v162, v31, v39
        v_fmac_f32 v162, v32, v40
        v_fmac_f32 v162, v33, v41
        v_fmac_f32 v162, v34, v42
        v_fmac_f32 v162, v35, v43
        s_cmp_le_u32 s13, 15
        s_cbranch_scc1 .La_q10done
        s_wait_dscnt 0x0
        v_fmac_f32 v163, v64, v36
        v_fmac_f32 v163, v65, v37
        v_fmac_f32 v163, v66, v38
        v_fmac_f32 v163, v67, v39
        v_fmac_f32 v163, v68, v40
        v_fmac_f32 v163, v69, v41
        v_fmac_f32 v163, v70, v42
        v_fmac_f32 v163, v71, v43
.La_q10done:
        v_cvt_f32_f16 v36, v52
        v_lshrrev_b32 v37, 16, v52
        v_cvt_f32_f16 v37, v37
        v_cvt_f32_f16 v38, v53
        v_lshrrev_b32 v39, 16, v53
        v_cvt_f32_f16 v39, v39
        v_cvt_f32_f16 v40, v54
        v_lshrrev_b32 v41, 16, v54
        v_cvt_f32_f16 v41, v41
        v_cvt_f32_f16 v42, v55
        v_lshrrev_b32 v43, 16, v55
        v_cvt_f32_f16 v43, v43
        ds_load_b128 v[28:31], v10 offset:160
        ds_load_b128 v[32:35], v10 offset:176
        s_cmp_lt_u32 1, s13
        s_cbranch_scc0 .La_q11w0
        ds_load_b128 v[64:67], v10 offset:1184
        ds_load_b128 v[68:71], v10 offset:1200
        s_wait_dscnt 0x2
        s_branch .La_q11f0
.La_q11w0:
        s_wait_dscnt 0x0
.La_q11f0:
        v_fmac_f32 v148, v28, v36
        v_fmac_f32 v148, v29, v37
        v_fmac_f32 v148, v30, v38
        v_fmac_f32 v148, v31, v39
        v_fmac_f32 v148, v32, v40
        v_fmac_f32 v148, v33, v41
        v_fmac_f32 v148, v34, v42
        v_fmac_f32 v148, v35, v43
        s_cmp_le_u32 s13, 1
        s_cbranch_scc1 .La_q11done
        s_cmp_lt_u32 2, s13
        s_cbranch_scc0 .La_q11w1
        ds_load_b128 v[28:31], v10 offset:2208
        ds_load_b128 v[32:35], v10 offset:2224
        s_wait_dscnt 0x2
        s_branch .La_q11f1
.La_q11w1:
        s_wait_dscnt 0x0
.La_q11f1:
        v_fmac_f32 v149, v64, v36
        v_fmac_f32 v149, v65, v37
        v_fmac_f32 v149, v66, v38
        v_fmac_f32 v149, v67, v39
        v_fmac_f32 v149, v68, v40
        v_fmac_f32 v149, v69, v41
        v_fmac_f32 v149, v70, v42
        v_fmac_f32 v149, v71, v43
        s_cmp_le_u32 s13, 2
        s_cbranch_scc1 .La_q11done
        s_cmp_lt_u32 3, s13
        s_cbranch_scc0 .La_q11w2
        ds_load_b128 v[64:67], v10 offset:3232
        ds_load_b128 v[68:71], v10 offset:3248
        s_wait_dscnt 0x2
        s_branch .La_q11f2
.La_q11w2:
        s_wait_dscnt 0x0
.La_q11f2:
        v_fmac_f32 v150, v28, v36
        v_fmac_f32 v150, v29, v37
        v_fmac_f32 v150, v30, v38
        v_fmac_f32 v150, v31, v39
        v_fmac_f32 v150, v32, v40
        v_fmac_f32 v150, v33, v41
        v_fmac_f32 v150, v34, v42
        v_fmac_f32 v150, v35, v43
        s_cmp_le_u32 s13, 3
        s_cbranch_scc1 .La_q11done
        s_cmp_lt_u32 4, s13
        s_cbranch_scc0 .La_q11w3
        ds_load_b128 v[28:31], v10 offset:4256
        ds_load_b128 v[32:35], v10 offset:4272
        s_wait_dscnt 0x2
        s_branch .La_q11f3
.La_q11w3:
        s_wait_dscnt 0x0
.La_q11f3:
        v_fmac_f32 v151, v64, v36
        v_fmac_f32 v151, v65, v37
        v_fmac_f32 v151, v66, v38
        v_fmac_f32 v151, v67, v39
        v_fmac_f32 v151, v68, v40
        v_fmac_f32 v151, v69, v41
        v_fmac_f32 v151, v70, v42
        v_fmac_f32 v151, v71, v43
        s_cmp_le_u32 s13, 4
        s_cbranch_scc1 .La_q11done
        s_cmp_lt_u32 5, s13
        s_cbranch_scc0 .La_q11w4
        ds_load_b128 v[64:67], v10 offset:5280
        ds_load_b128 v[68:71], v10 offset:5296
        s_wait_dscnt 0x2
        s_branch .La_q11f4
.La_q11w4:
        s_wait_dscnt 0x0
.La_q11f4:
        v_fmac_f32 v152, v28, v36
        v_fmac_f32 v152, v29, v37
        v_fmac_f32 v152, v30, v38
        v_fmac_f32 v152, v31, v39
        v_fmac_f32 v152, v32, v40
        v_fmac_f32 v152, v33, v41
        v_fmac_f32 v152, v34, v42
        v_fmac_f32 v152, v35, v43
        s_cmp_le_u32 s13, 5
        s_cbranch_scc1 .La_q11done
        s_cmp_lt_u32 6, s13
        s_cbranch_scc0 .La_q11w5
        ds_load_b128 v[28:31], v10 offset:6304
        ds_load_b128 v[32:35], v10 offset:6320
        s_wait_dscnt 0x2
        s_branch .La_q11f5
.La_q11w5:
        s_wait_dscnt 0x0
.La_q11f5:
        v_fmac_f32 v153, v64, v36
        v_fmac_f32 v153, v65, v37
        v_fmac_f32 v153, v66, v38
        v_fmac_f32 v153, v67, v39
        v_fmac_f32 v153, v68, v40
        v_fmac_f32 v153, v69, v41
        v_fmac_f32 v153, v70, v42
        v_fmac_f32 v153, v71, v43
        s_cmp_le_u32 s13, 6
        s_cbranch_scc1 .La_q11done
        s_cmp_lt_u32 7, s13
        s_cbranch_scc0 .La_q11w6
        ds_load_b128 v[64:67], v10 offset:7328
        ds_load_b128 v[68:71], v10 offset:7344
        s_wait_dscnt 0x2
        s_branch .La_q11f6
.La_q11w6:
        s_wait_dscnt 0x0
.La_q11f6:
        v_fmac_f32 v154, v28, v36
        v_fmac_f32 v154, v29, v37
        v_fmac_f32 v154, v30, v38
        v_fmac_f32 v154, v31, v39
        v_fmac_f32 v154, v32, v40
        v_fmac_f32 v154, v33, v41
        v_fmac_f32 v154, v34, v42
        v_fmac_f32 v154, v35, v43
        s_cmp_le_u32 s13, 7
        s_cbranch_scc1 .La_q11done
        s_cmp_lt_u32 8, s13
        s_cbranch_scc0 .La_q11w7
        ds_load_b128 v[28:31], v10 offset:8352
        ds_load_b128 v[32:35], v10 offset:8368
        s_wait_dscnt 0x2
        s_branch .La_q11f7
.La_q11w7:
        s_wait_dscnt 0x0
.La_q11f7:
        v_fmac_f32 v155, v64, v36
        v_fmac_f32 v155, v65, v37
        v_fmac_f32 v155, v66, v38
        v_fmac_f32 v155, v67, v39
        v_fmac_f32 v155, v68, v40
        v_fmac_f32 v155, v69, v41
        v_fmac_f32 v155, v70, v42
        v_fmac_f32 v155, v71, v43
        s_cmp_le_u32 s13, 8
        s_cbranch_scc1 .La_q11done
        s_cmp_lt_u32 9, s13
        s_cbranch_scc0 .La_q11w8
        ds_load_b128 v[64:67], v10 offset:9376
        ds_load_b128 v[68:71], v10 offset:9392
        s_wait_dscnt 0x2
        s_branch .La_q11f8
.La_q11w8:
        s_wait_dscnt 0x0
.La_q11f8:
        v_fmac_f32 v156, v28, v36
        v_fmac_f32 v156, v29, v37
        v_fmac_f32 v156, v30, v38
        v_fmac_f32 v156, v31, v39
        v_fmac_f32 v156, v32, v40
        v_fmac_f32 v156, v33, v41
        v_fmac_f32 v156, v34, v42
        v_fmac_f32 v156, v35, v43
        s_cmp_le_u32 s13, 9
        s_cbranch_scc1 .La_q11done
        s_cmp_lt_u32 10, s13
        s_cbranch_scc0 .La_q11w9
        ds_load_b128 v[28:31], v10 offset:10400
        ds_load_b128 v[32:35], v10 offset:10416
        s_wait_dscnt 0x2
        s_branch .La_q11f9
.La_q11w9:
        s_wait_dscnt 0x0
.La_q11f9:
        v_fmac_f32 v157, v64, v36
        v_fmac_f32 v157, v65, v37
        v_fmac_f32 v157, v66, v38
        v_fmac_f32 v157, v67, v39
        v_fmac_f32 v157, v68, v40
        v_fmac_f32 v157, v69, v41
        v_fmac_f32 v157, v70, v42
        v_fmac_f32 v157, v71, v43
        s_cmp_le_u32 s13, 10
        s_cbranch_scc1 .La_q11done
        s_cmp_lt_u32 11, s13
        s_cbranch_scc0 .La_q11w10
        ds_load_b128 v[64:67], v10 offset:11424
        ds_load_b128 v[68:71], v10 offset:11440
        s_wait_dscnt 0x2
        s_branch .La_q11f10
.La_q11w10:
        s_wait_dscnt 0x0
.La_q11f10:
        v_fmac_f32 v158, v28, v36
        v_fmac_f32 v158, v29, v37
        v_fmac_f32 v158, v30, v38
        v_fmac_f32 v158, v31, v39
        v_fmac_f32 v158, v32, v40
        v_fmac_f32 v158, v33, v41
        v_fmac_f32 v158, v34, v42
        v_fmac_f32 v158, v35, v43
        s_cmp_le_u32 s13, 11
        s_cbranch_scc1 .La_q11done
        s_cmp_lt_u32 12, s13
        s_cbranch_scc0 .La_q11w11
        ds_load_b128 v[28:31], v10 offset:12448
        ds_load_b128 v[32:35], v10 offset:12464
        s_wait_dscnt 0x2
        s_branch .La_q11f11
.La_q11w11:
        s_wait_dscnt 0x0
.La_q11f11:
        v_fmac_f32 v159, v64, v36
        v_fmac_f32 v159, v65, v37
        v_fmac_f32 v159, v66, v38
        v_fmac_f32 v159, v67, v39
        v_fmac_f32 v159, v68, v40
        v_fmac_f32 v159, v69, v41
        v_fmac_f32 v159, v70, v42
        v_fmac_f32 v159, v71, v43
        s_cmp_le_u32 s13, 12
        s_cbranch_scc1 .La_q11done
        s_cmp_lt_u32 13, s13
        s_cbranch_scc0 .La_q11w12
        ds_load_b128 v[64:67], v10 offset:13472
        ds_load_b128 v[68:71], v10 offset:13488
        s_wait_dscnt 0x2
        s_branch .La_q11f12
.La_q11w12:
        s_wait_dscnt 0x0
.La_q11f12:
        v_fmac_f32 v160, v28, v36
        v_fmac_f32 v160, v29, v37
        v_fmac_f32 v160, v30, v38
        v_fmac_f32 v160, v31, v39
        v_fmac_f32 v160, v32, v40
        v_fmac_f32 v160, v33, v41
        v_fmac_f32 v160, v34, v42
        v_fmac_f32 v160, v35, v43
        s_cmp_le_u32 s13, 13
        s_cbranch_scc1 .La_q11done
        s_cmp_lt_u32 14, s13
        s_cbranch_scc0 .La_q11w13
        ds_load_b128 v[28:31], v10 offset:14496
        ds_load_b128 v[32:35], v10 offset:14512
        s_wait_dscnt 0x2
        s_branch .La_q11f13
.La_q11w13:
        s_wait_dscnt 0x0
.La_q11f13:
        v_fmac_f32 v161, v64, v36
        v_fmac_f32 v161, v65, v37
        v_fmac_f32 v161, v66, v38
        v_fmac_f32 v161, v67, v39
        v_fmac_f32 v161, v68, v40
        v_fmac_f32 v161, v69, v41
        v_fmac_f32 v161, v70, v42
        v_fmac_f32 v161, v71, v43
        s_cmp_le_u32 s13, 14
        s_cbranch_scc1 .La_q11done
        s_cmp_lt_u32 15, s13
        s_cbranch_scc0 .La_q11w14
        ds_load_b128 v[64:67], v10 offset:15520
        ds_load_b128 v[68:71], v10 offset:15536
        s_wait_dscnt 0x2
        s_branch .La_q11f14
.La_q11w14:
        s_wait_dscnt 0x0
.La_q11f14:
        v_fmac_f32 v162, v28, v36
        v_fmac_f32 v162, v29, v37
        v_fmac_f32 v162, v30, v38
        v_fmac_f32 v162, v31, v39
        v_fmac_f32 v162, v32, v40
        v_fmac_f32 v162, v33, v41
        v_fmac_f32 v162, v34, v42
        v_fmac_f32 v162, v35, v43
        s_cmp_le_u32 s13, 15
        s_cbranch_scc1 .La_q11done
        s_wait_dscnt 0x0
        v_fmac_f32 v163, v64, v36
        v_fmac_f32 v163, v65, v37
        v_fmac_f32 v163, v66, v38
        v_fmac_f32 v163, v67, v39
        v_fmac_f32 v163, v68, v40
        v_fmac_f32 v163, v69, v41
        v_fmac_f32 v163, v70, v42
        v_fmac_f32 v163, v71, v43
.La_q11done:
        v_cvt_f32_f16 v36, v56
        v_lshrrev_b32 v37, 16, v56
        v_cvt_f32_f16 v37, v37
        v_cvt_f32_f16 v38, v57
        v_lshrrev_b32 v39, 16, v57
        v_cvt_f32_f16 v39, v39
        v_cvt_f32_f16 v40, v58
        v_lshrrev_b32 v41, 16, v58
        v_cvt_f32_f16 v41, v41
        v_cvt_f32_f16 v42, v59
        v_lshrrev_b32 v43, 16, v59
        v_cvt_f32_f16 v43, v43
        ds_load_b128 v[28:31], v10 offset:192
        ds_load_b128 v[32:35], v10 offset:208
        s_cmp_lt_u32 1, s13
        s_cbranch_scc0 .La_q12w0
        ds_load_b128 v[64:67], v10 offset:1216
        ds_load_b128 v[68:71], v10 offset:1232
        s_wait_dscnt 0x2
        s_branch .La_q12f0
.La_q12w0:
        s_wait_dscnt 0x0
.La_q12f0:
        v_fmac_f32 v148, v28, v36
        v_fmac_f32 v148, v29, v37
        v_fmac_f32 v148, v30, v38
        v_fmac_f32 v148, v31, v39
        v_fmac_f32 v148, v32, v40
        v_fmac_f32 v148, v33, v41
        v_fmac_f32 v148, v34, v42
        v_fmac_f32 v148, v35, v43
        s_cmp_le_u32 s13, 1
        s_cbranch_scc1 .La_q12done
        s_cmp_lt_u32 2, s13
        s_cbranch_scc0 .La_q12w1
        ds_load_b128 v[28:31], v10 offset:2240
        ds_load_b128 v[32:35], v10 offset:2256
        s_wait_dscnt 0x2
        s_branch .La_q12f1
.La_q12w1:
        s_wait_dscnt 0x0
.La_q12f1:
        v_fmac_f32 v149, v64, v36
        v_fmac_f32 v149, v65, v37
        v_fmac_f32 v149, v66, v38
        v_fmac_f32 v149, v67, v39
        v_fmac_f32 v149, v68, v40
        v_fmac_f32 v149, v69, v41
        v_fmac_f32 v149, v70, v42
        v_fmac_f32 v149, v71, v43
        s_cmp_le_u32 s13, 2
        s_cbranch_scc1 .La_q12done
        s_cmp_lt_u32 3, s13
        s_cbranch_scc0 .La_q12w2
        ds_load_b128 v[64:67], v10 offset:3264
        ds_load_b128 v[68:71], v10 offset:3280
        s_wait_dscnt 0x2
        s_branch .La_q12f2
.La_q12w2:
        s_wait_dscnt 0x0
.La_q12f2:
        v_fmac_f32 v150, v28, v36
        v_fmac_f32 v150, v29, v37
        v_fmac_f32 v150, v30, v38
        v_fmac_f32 v150, v31, v39
        v_fmac_f32 v150, v32, v40
        v_fmac_f32 v150, v33, v41
        v_fmac_f32 v150, v34, v42
        v_fmac_f32 v150, v35, v43
        s_cmp_le_u32 s13, 3
        s_cbranch_scc1 .La_q12done
        s_cmp_lt_u32 4, s13
        s_cbranch_scc0 .La_q12w3
        ds_load_b128 v[28:31], v10 offset:4288
        ds_load_b128 v[32:35], v10 offset:4304
        s_wait_dscnt 0x2
        s_branch .La_q12f3
.La_q12w3:
        s_wait_dscnt 0x0
.La_q12f3:
        v_fmac_f32 v151, v64, v36
        v_fmac_f32 v151, v65, v37
        v_fmac_f32 v151, v66, v38
        v_fmac_f32 v151, v67, v39
        v_fmac_f32 v151, v68, v40
        v_fmac_f32 v151, v69, v41
        v_fmac_f32 v151, v70, v42
        v_fmac_f32 v151, v71, v43
        s_cmp_le_u32 s13, 4
        s_cbranch_scc1 .La_q12done
        s_cmp_lt_u32 5, s13
        s_cbranch_scc0 .La_q12w4
        ds_load_b128 v[64:67], v10 offset:5312
        ds_load_b128 v[68:71], v10 offset:5328
        s_wait_dscnt 0x2
        s_branch .La_q12f4
.La_q12w4:
        s_wait_dscnt 0x0
.La_q12f4:
        v_fmac_f32 v152, v28, v36
        v_fmac_f32 v152, v29, v37
        v_fmac_f32 v152, v30, v38
        v_fmac_f32 v152, v31, v39
        v_fmac_f32 v152, v32, v40
        v_fmac_f32 v152, v33, v41
        v_fmac_f32 v152, v34, v42
        v_fmac_f32 v152, v35, v43
        s_cmp_le_u32 s13, 5
        s_cbranch_scc1 .La_q12done
        s_cmp_lt_u32 6, s13
        s_cbranch_scc0 .La_q12w5
        ds_load_b128 v[28:31], v10 offset:6336
        ds_load_b128 v[32:35], v10 offset:6352
        s_wait_dscnt 0x2
        s_branch .La_q12f5
.La_q12w5:
        s_wait_dscnt 0x0
.La_q12f5:
        v_fmac_f32 v153, v64, v36
        v_fmac_f32 v153, v65, v37
        v_fmac_f32 v153, v66, v38
        v_fmac_f32 v153, v67, v39
        v_fmac_f32 v153, v68, v40
        v_fmac_f32 v153, v69, v41
        v_fmac_f32 v153, v70, v42
        v_fmac_f32 v153, v71, v43
        s_cmp_le_u32 s13, 6
        s_cbranch_scc1 .La_q12done
        s_cmp_lt_u32 7, s13
        s_cbranch_scc0 .La_q12w6
        ds_load_b128 v[64:67], v10 offset:7360
        ds_load_b128 v[68:71], v10 offset:7376
        s_wait_dscnt 0x2
        s_branch .La_q12f6
.La_q12w6:
        s_wait_dscnt 0x0
.La_q12f6:
        v_fmac_f32 v154, v28, v36
        v_fmac_f32 v154, v29, v37
        v_fmac_f32 v154, v30, v38
        v_fmac_f32 v154, v31, v39
        v_fmac_f32 v154, v32, v40
        v_fmac_f32 v154, v33, v41
        v_fmac_f32 v154, v34, v42
        v_fmac_f32 v154, v35, v43
        s_cmp_le_u32 s13, 7
        s_cbranch_scc1 .La_q12done
        s_cmp_lt_u32 8, s13
        s_cbranch_scc0 .La_q12w7
        ds_load_b128 v[28:31], v10 offset:8384
        ds_load_b128 v[32:35], v10 offset:8400
        s_wait_dscnt 0x2
        s_branch .La_q12f7
.La_q12w7:
        s_wait_dscnt 0x0
.La_q12f7:
        v_fmac_f32 v155, v64, v36
        v_fmac_f32 v155, v65, v37
        v_fmac_f32 v155, v66, v38
        v_fmac_f32 v155, v67, v39
        v_fmac_f32 v155, v68, v40
        v_fmac_f32 v155, v69, v41
        v_fmac_f32 v155, v70, v42
        v_fmac_f32 v155, v71, v43
        s_cmp_le_u32 s13, 8
        s_cbranch_scc1 .La_q12done
        s_cmp_lt_u32 9, s13
        s_cbranch_scc0 .La_q12w8
        ds_load_b128 v[64:67], v10 offset:9408
        ds_load_b128 v[68:71], v10 offset:9424
        s_wait_dscnt 0x2
        s_branch .La_q12f8
.La_q12w8:
        s_wait_dscnt 0x0
.La_q12f8:
        v_fmac_f32 v156, v28, v36
        v_fmac_f32 v156, v29, v37
        v_fmac_f32 v156, v30, v38
        v_fmac_f32 v156, v31, v39
        v_fmac_f32 v156, v32, v40
        v_fmac_f32 v156, v33, v41
        v_fmac_f32 v156, v34, v42
        v_fmac_f32 v156, v35, v43
        s_cmp_le_u32 s13, 9
        s_cbranch_scc1 .La_q12done
        s_cmp_lt_u32 10, s13
        s_cbranch_scc0 .La_q12w9
        ds_load_b128 v[28:31], v10 offset:10432
        ds_load_b128 v[32:35], v10 offset:10448
        s_wait_dscnt 0x2
        s_branch .La_q12f9
.La_q12w9:
        s_wait_dscnt 0x0
.La_q12f9:
        v_fmac_f32 v157, v64, v36
        v_fmac_f32 v157, v65, v37
        v_fmac_f32 v157, v66, v38
        v_fmac_f32 v157, v67, v39
        v_fmac_f32 v157, v68, v40
        v_fmac_f32 v157, v69, v41
        v_fmac_f32 v157, v70, v42
        v_fmac_f32 v157, v71, v43
        s_cmp_le_u32 s13, 10
        s_cbranch_scc1 .La_q12done
        s_cmp_lt_u32 11, s13
        s_cbranch_scc0 .La_q12w10
        ds_load_b128 v[64:67], v10 offset:11456
        ds_load_b128 v[68:71], v10 offset:11472
        s_wait_dscnt 0x2
        s_branch .La_q12f10
.La_q12w10:
        s_wait_dscnt 0x0
.La_q12f10:
        v_fmac_f32 v158, v28, v36
        v_fmac_f32 v158, v29, v37
        v_fmac_f32 v158, v30, v38
        v_fmac_f32 v158, v31, v39
        v_fmac_f32 v158, v32, v40
        v_fmac_f32 v158, v33, v41
        v_fmac_f32 v158, v34, v42
        v_fmac_f32 v158, v35, v43
        s_cmp_le_u32 s13, 11
        s_cbranch_scc1 .La_q12done
        s_cmp_lt_u32 12, s13
        s_cbranch_scc0 .La_q12w11
        ds_load_b128 v[28:31], v10 offset:12480
        ds_load_b128 v[32:35], v10 offset:12496
        s_wait_dscnt 0x2
        s_branch .La_q12f11
.La_q12w11:
        s_wait_dscnt 0x0
.La_q12f11:
        v_fmac_f32 v159, v64, v36
        v_fmac_f32 v159, v65, v37
        v_fmac_f32 v159, v66, v38
        v_fmac_f32 v159, v67, v39
        v_fmac_f32 v159, v68, v40
        v_fmac_f32 v159, v69, v41
        v_fmac_f32 v159, v70, v42
        v_fmac_f32 v159, v71, v43
        s_cmp_le_u32 s13, 12
        s_cbranch_scc1 .La_q12done
        s_cmp_lt_u32 13, s13
        s_cbranch_scc0 .La_q12w12
        ds_load_b128 v[64:67], v10 offset:13504
        ds_load_b128 v[68:71], v10 offset:13520
        s_wait_dscnt 0x2
        s_branch .La_q12f12
.La_q12w12:
        s_wait_dscnt 0x0
.La_q12f12:
        v_fmac_f32 v160, v28, v36
        v_fmac_f32 v160, v29, v37
        v_fmac_f32 v160, v30, v38
        v_fmac_f32 v160, v31, v39
        v_fmac_f32 v160, v32, v40
        v_fmac_f32 v160, v33, v41
        v_fmac_f32 v160, v34, v42
        v_fmac_f32 v160, v35, v43
        s_cmp_le_u32 s13, 13
        s_cbranch_scc1 .La_q12done
        s_cmp_lt_u32 14, s13
        s_cbranch_scc0 .La_q12w13
        ds_load_b128 v[28:31], v10 offset:14528
        ds_load_b128 v[32:35], v10 offset:14544
        s_wait_dscnt 0x2
        s_branch .La_q12f13
.La_q12w13:
        s_wait_dscnt 0x0
.La_q12f13:
        v_fmac_f32 v161, v64, v36
        v_fmac_f32 v161, v65, v37
        v_fmac_f32 v161, v66, v38
        v_fmac_f32 v161, v67, v39
        v_fmac_f32 v161, v68, v40
        v_fmac_f32 v161, v69, v41
        v_fmac_f32 v161, v70, v42
        v_fmac_f32 v161, v71, v43
        s_cmp_le_u32 s13, 14
        s_cbranch_scc1 .La_q12done
        s_cmp_lt_u32 15, s13
        s_cbranch_scc0 .La_q12w14
        ds_load_b128 v[64:67], v10 offset:15552
        ds_load_b128 v[68:71], v10 offset:15568
        s_wait_dscnt 0x2
        s_branch .La_q12f14
.La_q12w14:
        s_wait_dscnt 0x0
.La_q12f14:
        v_fmac_f32 v162, v28, v36
        v_fmac_f32 v162, v29, v37
        v_fmac_f32 v162, v30, v38
        v_fmac_f32 v162, v31, v39
        v_fmac_f32 v162, v32, v40
        v_fmac_f32 v162, v33, v41
        v_fmac_f32 v162, v34, v42
        v_fmac_f32 v162, v35, v43
        s_cmp_le_u32 s13, 15
        s_cbranch_scc1 .La_q12done
        s_wait_dscnt 0x0
        v_fmac_f32 v163, v64, v36
        v_fmac_f32 v163, v65, v37
        v_fmac_f32 v163, v66, v38
        v_fmac_f32 v163, v67, v39
        v_fmac_f32 v163, v68, v40
        v_fmac_f32 v163, v69, v41
        v_fmac_f32 v163, v70, v42
        v_fmac_f32 v163, v71, v43
.La_q12done:
        v_cvt_f32_f16 v36, v60
        v_lshrrev_b32 v37, 16, v60
        v_cvt_f32_f16 v37, v37
        v_cvt_f32_f16 v38, v61
        v_lshrrev_b32 v39, 16, v61
        v_cvt_f32_f16 v39, v39
        v_cvt_f32_f16 v40, v62
        v_lshrrev_b32 v41, 16, v62
        v_cvt_f32_f16 v41, v41
        v_cvt_f32_f16 v42, v63
        v_lshrrev_b32 v43, 16, v63
        v_cvt_f32_f16 v43, v43
        ds_load_b128 v[28:31], v10 offset:224
        ds_load_b128 v[32:35], v10 offset:240
        s_cmp_lt_u32 1, s13
        s_cbranch_scc0 .La_q13w0
        ds_load_b128 v[64:67], v10 offset:1248
        ds_load_b128 v[68:71], v10 offset:1264
        s_wait_dscnt 0x2
        s_branch .La_q13f0
.La_q13w0:
        s_wait_dscnt 0x0
.La_q13f0:
        v_fmac_f32 v148, v28, v36
        v_fmac_f32 v148, v29, v37
        v_fmac_f32 v148, v30, v38
        v_fmac_f32 v148, v31, v39
        v_fmac_f32 v148, v32, v40
        v_fmac_f32 v148, v33, v41
        v_fmac_f32 v148, v34, v42
        v_fmac_f32 v148, v35, v43
        s_cmp_le_u32 s13, 1
        s_cbranch_scc1 .La_q13done
        s_cmp_lt_u32 2, s13
        s_cbranch_scc0 .La_q13w1
        ds_load_b128 v[28:31], v10 offset:2272
        ds_load_b128 v[32:35], v10 offset:2288
        s_wait_dscnt 0x2
        s_branch .La_q13f1
.La_q13w1:
        s_wait_dscnt 0x0
.La_q13f1:
        v_fmac_f32 v149, v64, v36
        v_fmac_f32 v149, v65, v37
        v_fmac_f32 v149, v66, v38
        v_fmac_f32 v149, v67, v39
        v_fmac_f32 v149, v68, v40
        v_fmac_f32 v149, v69, v41
        v_fmac_f32 v149, v70, v42
        v_fmac_f32 v149, v71, v43
        s_cmp_le_u32 s13, 2
        s_cbranch_scc1 .La_q13done
        s_cmp_lt_u32 3, s13
        s_cbranch_scc0 .La_q13w2
        ds_load_b128 v[64:67], v10 offset:3296
        ds_load_b128 v[68:71], v10 offset:3312
        s_wait_dscnt 0x2
        s_branch .La_q13f2
.La_q13w2:
        s_wait_dscnt 0x0
.La_q13f2:
        v_fmac_f32 v150, v28, v36
        v_fmac_f32 v150, v29, v37
        v_fmac_f32 v150, v30, v38
        v_fmac_f32 v150, v31, v39
        v_fmac_f32 v150, v32, v40
        v_fmac_f32 v150, v33, v41
        v_fmac_f32 v150, v34, v42
        v_fmac_f32 v150, v35, v43
        s_cmp_le_u32 s13, 3
        s_cbranch_scc1 .La_q13done
        s_cmp_lt_u32 4, s13
        s_cbranch_scc0 .La_q13w3
        ds_load_b128 v[28:31], v10 offset:4320
        ds_load_b128 v[32:35], v10 offset:4336
        s_wait_dscnt 0x2
        s_branch .La_q13f3
.La_q13w3:
        s_wait_dscnt 0x0
.La_q13f3:
        v_fmac_f32 v151, v64, v36
        v_fmac_f32 v151, v65, v37
        v_fmac_f32 v151, v66, v38
        v_fmac_f32 v151, v67, v39
        v_fmac_f32 v151, v68, v40
        v_fmac_f32 v151, v69, v41
        v_fmac_f32 v151, v70, v42
        v_fmac_f32 v151, v71, v43
        s_cmp_le_u32 s13, 4
        s_cbranch_scc1 .La_q13done
        s_cmp_lt_u32 5, s13
        s_cbranch_scc0 .La_q13w4
        ds_load_b128 v[64:67], v10 offset:5344
        ds_load_b128 v[68:71], v10 offset:5360
        s_wait_dscnt 0x2
        s_branch .La_q13f4
.La_q13w4:
        s_wait_dscnt 0x0
.La_q13f4:
        v_fmac_f32 v152, v28, v36
        v_fmac_f32 v152, v29, v37
        v_fmac_f32 v152, v30, v38
        v_fmac_f32 v152, v31, v39
        v_fmac_f32 v152, v32, v40
        v_fmac_f32 v152, v33, v41
        v_fmac_f32 v152, v34, v42
        v_fmac_f32 v152, v35, v43
        s_cmp_le_u32 s13, 5
        s_cbranch_scc1 .La_q13done
        s_cmp_lt_u32 6, s13
        s_cbranch_scc0 .La_q13w5
        ds_load_b128 v[28:31], v10 offset:6368
        ds_load_b128 v[32:35], v10 offset:6384
        s_wait_dscnt 0x2
        s_branch .La_q13f5
.La_q13w5:
        s_wait_dscnt 0x0
.La_q13f5:
        v_fmac_f32 v153, v64, v36
        v_fmac_f32 v153, v65, v37
        v_fmac_f32 v153, v66, v38
        v_fmac_f32 v153, v67, v39
        v_fmac_f32 v153, v68, v40
        v_fmac_f32 v153, v69, v41
        v_fmac_f32 v153, v70, v42
        v_fmac_f32 v153, v71, v43
        s_cmp_le_u32 s13, 6
        s_cbranch_scc1 .La_q13done
        s_cmp_lt_u32 7, s13
        s_cbranch_scc0 .La_q13w6
        ds_load_b128 v[64:67], v10 offset:7392
        ds_load_b128 v[68:71], v10 offset:7408
        s_wait_dscnt 0x2
        s_branch .La_q13f6
.La_q13w6:
        s_wait_dscnt 0x0
.La_q13f6:
        v_fmac_f32 v154, v28, v36
        v_fmac_f32 v154, v29, v37
        v_fmac_f32 v154, v30, v38
        v_fmac_f32 v154, v31, v39
        v_fmac_f32 v154, v32, v40
        v_fmac_f32 v154, v33, v41
        v_fmac_f32 v154, v34, v42
        v_fmac_f32 v154, v35, v43
        s_cmp_le_u32 s13, 7
        s_cbranch_scc1 .La_q13done
        s_cmp_lt_u32 8, s13
        s_cbranch_scc0 .La_q13w7
        ds_load_b128 v[28:31], v10 offset:8416
        ds_load_b128 v[32:35], v10 offset:8432
        s_wait_dscnt 0x2
        s_branch .La_q13f7
.La_q13w7:
        s_wait_dscnt 0x0
.La_q13f7:
        v_fmac_f32 v155, v64, v36
        v_fmac_f32 v155, v65, v37
        v_fmac_f32 v155, v66, v38
        v_fmac_f32 v155, v67, v39
        v_fmac_f32 v155, v68, v40
        v_fmac_f32 v155, v69, v41
        v_fmac_f32 v155, v70, v42
        v_fmac_f32 v155, v71, v43
        s_cmp_le_u32 s13, 8
        s_cbranch_scc1 .La_q13done
        s_cmp_lt_u32 9, s13
        s_cbranch_scc0 .La_q13w8
        ds_load_b128 v[64:67], v10 offset:9440
        ds_load_b128 v[68:71], v10 offset:9456
        s_wait_dscnt 0x2
        s_branch .La_q13f8
.La_q13w8:
        s_wait_dscnt 0x0
.La_q13f8:
        v_fmac_f32 v156, v28, v36
        v_fmac_f32 v156, v29, v37
        v_fmac_f32 v156, v30, v38
        v_fmac_f32 v156, v31, v39
        v_fmac_f32 v156, v32, v40
        v_fmac_f32 v156, v33, v41
        v_fmac_f32 v156, v34, v42
        v_fmac_f32 v156, v35, v43
        s_cmp_le_u32 s13, 9
        s_cbranch_scc1 .La_q13done
        s_cmp_lt_u32 10, s13
        s_cbranch_scc0 .La_q13w9
        ds_load_b128 v[28:31], v10 offset:10464
        ds_load_b128 v[32:35], v10 offset:10480
        s_wait_dscnt 0x2
        s_branch .La_q13f9
.La_q13w9:
        s_wait_dscnt 0x0
.La_q13f9:
        v_fmac_f32 v157, v64, v36
        v_fmac_f32 v157, v65, v37
        v_fmac_f32 v157, v66, v38
        v_fmac_f32 v157, v67, v39
        v_fmac_f32 v157, v68, v40
        v_fmac_f32 v157, v69, v41
        v_fmac_f32 v157, v70, v42
        v_fmac_f32 v157, v71, v43
        s_cmp_le_u32 s13, 10
        s_cbranch_scc1 .La_q13done
        s_cmp_lt_u32 11, s13
        s_cbranch_scc0 .La_q13w10
        ds_load_b128 v[64:67], v10 offset:11488
        ds_load_b128 v[68:71], v10 offset:11504
        s_wait_dscnt 0x2
        s_branch .La_q13f10
.La_q13w10:
        s_wait_dscnt 0x0
.La_q13f10:
        v_fmac_f32 v158, v28, v36
        v_fmac_f32 v158, v29, v37
        v_fmac_f32 v158, v30, v38
        v_fmac_f32 v158, v31, v39
        v_fmac_f32 v158, v32, v40
        v_fmac_f32 v158, v33, v41
        v_fmac_f32 v158, v34, v42
        v_fmac_f32 v158, v35, v43
        s_cmp_le_u32 s13, 11
        s_cbranch_scc1 .La_q13done
        s_cmp_lt_u32 12, s13
        s_cbranch_scc0 .La_q13w11
        ds_load_b128 v[28:31], v10 offset:12512
        ds_load_b128 v[32:35], v10 offset:12528
        s_wait_dscnt 0x2
        s_branch .La_q13f11
.La_q13w11:
        s_wait_dscnt 0x0
.La_q13f11:
        v_fmac_f32 v159, v64, v36
        v_fmac_f32 v159, v65, v37
        v_fmac_f32 v159, v66, v38
        v_fmac_f32 v159, v67, v39
        v_fmac_f32 v159, v68, v40
        v_fmac_f32 v159, v69, v41
        v_fmac_f32 v159, v70, v42
        v_fmac_f32 v159, v71, v43
        s_cmp_le_u32 s13, 12
        s_cbranch_scc1 .La_q13done
        s_cmp_lt_u32 13, s13
        s_cbranch_scc0 .La_q13w12
        ds_load_b128 v[64:67], v10 offset:13536
        ds_load_b128 v[68:71], v10 offset:13552
        s_wait_dscnt 0x2
        s_branch .La_q13f12
.La_q13w12:
        s_wait_dscnt 0x0
.La_q13f12:
        v_fmac_f32 v160, v28, v36
        v_fmac_f32 v160, v29, v37
        v_fmac_f32 v160, v30, v38
        v_fmac_f32 v160, v31, v39
        v_fmac_f32 v160, v32, v40
        v_fmac_f32 v160, v33, v41
        v_fmac_f32 v160, v34, v42
        v_fmac_f32 v160, v35, v43
        s_cmp_le_u32 s13, 13
        s_cbranch_scc1 .La_q13done
        s_cmp_lt_u32 14, s13
        s_cbranch_scc0 .La_q13w13
        ds_load_b128 v[28:31], v10 offset:14560
        ds_load_b128 v[32:35], v10 offset:14576
        s_wait_dscnt 0x2
        s_branch .La_q13f13
.La_q13w13:
        s_wait_dscnt 0x0
.La_q13f13:
        v_fmac_f32 v161, v64, v36
        v_fmac_f32 v161, v65, v37
        v_fmac_f32 v161, v66, v38
        v_fmac_f32 v161, v67, v39
        v_fmac_f32 v161, v68, v40
        v_fmac_f32 v161, v69, v41
        v_fmac_f32 v161, v70, v42
        v_fmac_f32 v161, v71, v43
        s_cmp_le_u32 s13, 14
        s_cbranch_scc1 .La_q13done
        s_cmp_lt_u32 15, s13
        s_cbranch_scc0 .La_q13w14
        ds_load_b128 v[64:67], v10 offset:15584
        ds_load_b128 v[68:71], v10 offset:15600
        s_wait_dscnt 0x2
        s_branch .La_q13f14
.La_q13w14:
        s_wait_dscnt 0x0
.La_q13f14:
        v_fmac_f32 v162, v28, v36
        v_fmac_f32 v162, v29, v37
        v_fmac_f32 v162, v30, v38
        v_fmac_f32 v162, v31, v39
        v_fmac_f32 v162, v32, v40
        v_fmac_f32 v162, v33, v41
        v_fmac_f32 v162, v34, v42
        v_fmac_f32 v162, v35, v43
        s_cmp_le_u32 s13, 15
        s_cbranch_scc1 .La_q13done
        s_wait_dscnt 0x0
        v_fmac_f32 v163, v64, v36
        v_fmac_f32 v163, v65, v37
        v_fmac_f32 v163, v66, v38
        v_fmac_f32 v163, v67, v39
        v_fmac_f32 v163, v68, v40
        v_fmac_f32 v163, v69, v41
        v_fmac_f32 v163, v70, v42
        v_fmac_f32 v163, v71, v43
.La_q13done:
        v_add_u32 v8, 0x80, v8
        v_add_u32 v10, 0x100, v10
        s_add_u32 s34, s34, 1
        s_cmp_lt_u32 s34, 4
        s_cbranch_scc1 .La_batch
        v_mul_f32 v148, s16, v148
        v_mul_f32 v149, s16, v149
        v_mul_f32 v150, s16, v150
        v_mul_f32 v151, s16, v151
        v_mul_f32 v152, s16, v152
        v_mul_f32 v153, s16, v153
        v_mul_f32 v154, s16, v154
        v_mul_f32 v155, s16, v155
        v_mul_f32 v156, s16, v156
        v_mul_f32 v157, s16, v157
        v_mul_f32 v158, s16, v158
        v_mul_f32 v159, s16, v159
        v_mul_f32 v160, s16, v160
        v_mul_f32 v161, s16, v161
        v_mul_f32 v162, s16, v162
        v_mul_f32 v163, s16, v163
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s33
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v148, 0xff800000, v148, vcc_lo
        v_cndmask_b32_e64 v149, 0xff800000, v149, vcc_lo
        v_cndmask_b32_e64 v150, 0xff800000, v150, vcc_lo
        v_cndmask_b32_e64 v151, 0xff800000, v151, vcc_lo
        v_cndmask_b32_e64 v152, 0xff800000, v152, vcc_lo
        v_cndmask_b32_e64 v153, 0xff800000, v153, vcc_lo
        v_cndmask_b32_e64 v154, 0xff800000, v154, vcc_lo
        v_cndmask_b32_e64 v155, 0xff800000, v155, vcc_lo
        v_cndmask_b32_e64 v156, 0xff800000, v156, vcc_lo
        v_cndmask_b32_e64 v157, 0xff800000, v157, vcc_lo
        v_cndmask_b32_e64 v158, 0xff800000, v158, vcc_lo
        v_cndmask_b32_e64 v159, 0xff800000, v159, vcc_lo
        v_cndmask_b32_e64 v160, 0xff800000, v160, vcc_lo
        v_cndmask_b32_e64 v161, 0xff800000, v161, vcc_lo
        v_cndmask_b32_e64 v162, 0xff800000, v162, vcc_lo
        v_cndmask_b32_e64 v163, 0xff800000, v163, vcc_lo
        s_cmp_ge_u32 0, s13
        s_cbranch_scc1 .La_s1
        ds_store_b32 v3, v148 offset:16384
        s_cmp_ge_u32 1, s13
        s_cbranch_scc1 .La_s1
        ds_store_b32 v3, v149 offset:17408
        s_cmp_ge_u32 2, s13
        s_cbranch_scc1 .La_s1
        ds_store_b32 v3, v150 offset:18432
        s_cmp_ge_u32 3, s13
        s_cbranch_scc1 .La_s1
        ds_store_b32 v3, v151 offset:19456
        s_cmp_ge_u32 4, s13
        s_cbranch_scc1 .La_s1
        ds_store_b32 v3, v152 offset:20480
        s_cmp_ge_u32 5, s13
        s_cbranch_scc1 .La_s1
        ds_store_b32 v3, v153 offset:21504
        s_cmp_ge_u32 6, s13
        s_cbranch_scc1 .La_s1
        ds_store_b32 v3, v154 offset:22528
        s_cmp_ge_u32 7, s13
        s_cbranch_scc1 .La_s1
        ds_store_b32 v3, v155 offset:23552
        s_cmp_ge_u32 8, s13
        s_cbranch_scc1 .La_s1
        ds_store_b32 v3, v156 offset:24576
        s_cmp_ge_u32 9, s13
        s_cbranch_scc1 .La_s1
        ds_store_b32 v3, v157 offset:25600
        s_cmp_ge_u32 10, s13
        s_cbranch_scc1 .La_s1
        ds_store_b32 v3, v158 offset:26624
        s_cmp_ge_u32 11, s13
        s_cbranch_scc1 .La_s1
        ds_store_b32 v3, v159 offset:27648
        s_cmp_ge_u32 12, s13
        s_cbranch_scc1 .La_s1
        ds_store_b32 v3, v160 offset:28672
        s_cmp_ge_u32 13, s13
        s_cbranch_scc1 .La_s1
        ds_store_b32 v3, v161 offset:29696
        s_cmp_ge_u32 14, s13
        s_cbranch_scc1 .La_s1
        ds_store_b32 v3, v162 offset:30720
        s_cmp_ge_u32 15, s13
        s_cbranch_scc1 .La_s1
        ds_store_b32 v3, v163 offset:31744
.La_s1:
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        v_cmp_gt_u32 vcc_lo, 128, v0
        s_and_saveexec_b32 s35, vcc_lo
        s_cmp_ge_u32 0, s13
        s_cbranch_scc1 .La_max128l
        ds_load_b32 v12, v3 offset:16384
        ds_load_b32 v13, v3 offset:16896
        s_cmp_ge_u32 1, s13
        s_cbranch_scc1 .La_max128l
        ds_load_b32 v14, v3 offset:17408
        ds_load_b32 v15, v3 offset:17920
        s_cmp_ge_u32 2, s13
        s_cbranch_scc1 .La_max128l
        ds_load_b32 v16, v3 offset:18432
        ds_load_b32 v17, v3 offset:18944
        s_cmp_ge_u32 3, s13
        s_cbranch_scc1 .La_max128l
        ds_load_b32 v18, v3 offset:19456
        ds_load_b32 v19, v3 offset:19968
        s_cmp_ge_u32 4, s13
        s_cbranch_scc1 .La_max128l
        ds_load_b32 v20, v3 offset:20480
        ds_load_b32 v21, v3 offset:20992
        s_cmp_ge_u32 5, s13
        s_cbranch_scc1 .La_max128l
        ds_load_b32 v22, v3 offset:21504
        ds_load_b32 v23, v3 offset:22016
        s_cmp_ge_u32 6, s13
        s_cbranch_scc1 .La_max128l
        ds_load_b32 v24, v3 offset:22528
        ds_load_b32 v25, v3 offset:23040
        s_cmp_ge_u32 7, s13
        s_cbranch_scc1 .La_max128l
        ds_load_b32 v26, v3 offset:23552
        ds_load_b32 v27, v3 offset:24064
        s_cmp_ge_u32 8, s13
        s_cbranch_scc1 .La_max128l
        ds_load_b32 v28, v3 offset:24576
        ds_load_b32 v29, v3 offset:25088
        s_cmp_ge_u32 9, s13
        s_cbranch_scc1 .La_max128l
        ds_load_b32 v30, v3 offset:25600
        ds_load_b32 v31, v3 offset:26112
        s_cmp_ge_u32 10, s13
        s_cbranch_scc1 .La_max128l
        ds_load_b32 v32, v3 offset:26624
        ds_load_b32 v33, v3 offset:27136
        s_cmp_ge_u32 11, s13
        s_cbranch_scc1 .La_max128l
        ds_load_b32 v34, v3 offset:27648
        ds_load_b32 v35, v3 offset:28160
        s_cmp_ge_u32 12, s13
        s_cbranch_scc1 .La_max128l
        ds_load_b32 v36, v3 offset:28672
        ds_load_b32 v37, v3 offset:29184
        s_cmp_ge_u32 13, s13
        s_cbranch_scc1 .La_max128l
        ds_load_b32 v38, v3 offset:29696
        ds_load_b32 v39, v3 offset:30208
        s_cmp_ge_u32 14, s13
        s_cbranch_scc1 .La_max128l
        ds_load_b32 v40, v3 offset:30720
        ds_load_b32 v41, v3 offset:31232
        s_cmp_ge_u32 15, s13
        s_cbranch_scc1 .La_max128l
        ds_load_b32 v42, v3 offset:31744
        ds_load_b32 v43, v3 offset:32256
.La_max128l:
        s_wait_dscnt 0x0
        s_cmp_ge_u32 0, s13
        s_cbranch_scc1 .La_max128s
        v_max_f32 v12, v12, v13
        ds_store_b32 v3, v12 offset:16384
        s_cmp_ge_u32 1, s13
        s_cbranch_scc1 .La_max128s
        v_max_f32 v14, v14, v15
        ds_store_b32 v3, v14 offset:17408
        s_cmp_ge_u32 2, s13
        s_cbranch_scc1 .La_max128s
        v_max_f32 v16, v16, v17
        ds_store_b32 v3, v16 offset:18432
        s_cmp_ge_u32 3, s13
        s_cbranch_scc1 .La_max128s
        v_max_f32 v18, v18, v19
        ds_store_b32 v3, v18 offset:19456
        s_cmp_ge_u32 4, s13
        s_cbranch_scc1 .La_max128s
        v_max_f32 v20, v20, v21
        ds_store_b32 v3, v20 offset:20480
        s_cmp_ge_u32 5, s13
        s_cbranch_scc1 .La_max128s
        v_max_f32 v22, v22, v23
        ds_store_b32 v3, v22 offset:21504
        s_cmp_ge_u32 6, s13
        s_cbranch_scc1 .La_max128s
        v_max_f32 v24, v24, v25
        ds_store_b32 v3, v24 offset:22528
        s_cmp_ge_u32 7, s13
        s_cbranch_scc1 .La_max128s
        v_max_f32 v26, v26, v27
        ds_store_b32 v3, v26 offset:23552
        s_cmp_ge_u32 8, s13
        s_cbranch_scc1 .La_max128s
        v_max_f32 v28, v28, v29
        ds_store_b32 v3, v28 offset:24576
        s_cmp_ge_u32 9, s13
        s_cbranch_scc1 .La_max128s
        v_max_f32 v30, v30, v31
        ds_store_b32 v3, v30 offset:25600
        s_cmp_ge_u32 10, s13
        s_cbranch_scc1 .La_max128s
        v_max_f32 v32, v32, v33
        ds_store_b32 v3, v32 offset:26624
        s_cmp_ge_u32 11, s13
        s_cbranch_scc1 .La_max128s
        v_max_f32 v34, v34, v35
        ds_store_b32 v3, v34 offset:27648
        s_cmp_ge_u32 12, s13
        s_cbranch_scc1 .La_max128s
        v_max_f32 v36, v36, v37
        ds_store_b32 v3, v36 offset:28672
        s_cmp_ge_u32 13, s13
        s_cbranch_scc1 .La_max128s
        v_max_f32 v38, v38, v39
        ds_store_b32 v3, v38 offset:29696
        s_cmp_ge_u32 14, s13
        s_cbranch_scc1 .La_max128s
        v_max_f32 v40, v40, v41
        ds_store_b32 v3, v40 offset:30720
        s_cmp_ge_u32 15, s13
        s_cbranch_scc1 .La_max128s
        v_max_f32 v42, v42, v43
        ds_store_b32 v3, v42 offset:31744
.La_max128s:
        s_mov_b32 exec_lo, s35
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        v_cmp_gt_u32 vcc_lo, 64, v0
        s_and_saveexec_b32 s35, vcc_lo
        s_cmp_ge_u32 0, s13
        s_cbranch_scc1 .La_max64l
        ds_load_b32 v12, v3 offset:16384
        ds_load_b32 v13, v3 offset:16640
        s_cmp_ge_u32 1, s13
        s_cbranch_scc1 .La_max64l
        ds_load_b32 v14, v3 offset:17408
        ds_load_b32 v15, v3 offset:17664
        s_cmp_ge_u32 2, s13
        s_cbranch_scc1 .La_max64l
        ds_load_b32 v16, v3 offset:18432
        ds_load_b32 v17, v3 offset:18688
        s_cmp_ge_u32 3, s13
        s_cbranch_scc1 .La_max64l
        ds_load_b32 v18, v3 offset:19456
        ds_load_b32 v19, v3 offset:19712
        s_cmp_ge_u32 4, s13
        s_cbranch_scc1 .La_max64l
        ds_load_b32 v20, v3 offset:20480
        ds_load_b32 v21, v3 offset:20736
        s_cmp_ge_u32 5, s13
        s_cbranch_scc1 .La_max64l
        ds_load_b32 v22, v3 offset:21504
        ds_load_b32 v23, v3 offset:21760
        s_cmp_ge_u32 6, s13
        s_cbranch_scc1 .La_max64l
        ds_load_b32 v24, v3 offset:22528
        ds_load_b32 v25, v3 offset:22784
        s_cmp_ge_u32 7, s13
        s_cbranch_scc1 .La_max64l
        ds_load_b32 v26, v3 offset:23552
        ds_load_b32 v27, v3 offset:23808
        s_cmp_ge_u32 8, s13
        s_cbranch_scc1 .La_max64l
        ds_load_b32 v28, v3 offset:24576
        ds_load_b32 v29, v3 offset:24832
        s_cmp_ge_u32 9, s13
        s_cbranch_scc1 .La_max64l
        ds_load_b32 v30, v3 offset:25600
        ds_load_b32 v31, v3 offset:25856
        s_cmp_ge_u32 10, s13
        s_cbranch_scc1 .La_max64l
        ds_load_b32 v32, v3 offset:26624
        ds_load_b32 v33, v3 offset:26880
        s_cmp_ge_u32 11, s13
        s_cbranch_scc1 .La_max64l
        ds_load_b32 v34, v3 offset:27648
        ds_load_b32 v35, v3 offset:27904
        s_cmp_ge_u32 12, s13
        s_cbranch_scc1 .La_max64l
        ds_load_b32 v36, v3 offset:28672
        ds_load_b32 v37, v3 offset:28928
        s_cmp_ge_u32 13, s13
        s_cbranch_scc1 .La_max64l
        ds_load_b32 v38, v3 offset:29696
        ds_load_b32 v39, v3 offset:29952
        s_cmp_ge_u32 14, s13
        s_cbranch_scc1 .La_max64l
        ds_load_b32 v40, v3 offset:30720
        ds_load_b32 v41, v3 offset:30976
        s_cmp_ge_u32 15, s13
        s_cbranch_scc1 .La_max64l
        ds_load_b32 v42, v3 offset:31744
        ds_load_b32 v43, v3 offset:32000
.La_max64l:
        s_wait_dscnt 0x0
        s_cmp_ge_u32 0, s13
        s_cbranch_scc1 .La_max64s
        v_max_f32 v12, v12, v13
        ds_store_b32 v3, v12 offset:16384
        s_cmp_ge_u32 1, s13
        s_cbranch_scc1 .La_max64s
        v_max_f32 v14, v14, v15
        ds_store_b32 v3, v14 offset:17408
        s_cmp_ge_u32 2, s13
        s_cbranch_scc1 .La_max64s
        v_max_f32 v16, v16, v17
        ds_store_b32 v3, v16 offset:18432
        s_cmp_ge_u32 3, s13
        s_cbranch_scc1 .La_max64s
        v_max_f32 v18, v18, v19
        ds_store_b32 v3, v18 offset:19456
        s_cmp_ge_u32 4, s13
        s_cbranch_scc1 .La_max64s
        v_max_f32 v20, v20, v21
        ds_store_b32 v3, v20 offset:20480
        s_cmp_ge_u32 5, s13
        s_cbranch_scc1 .La_max64s
        v_max_f32 v22, v22, v23
        ds_store_b32 v3, v22 offset:21504
        s_cmp_ge_u32 6, s13
        s_cbranch_scc1 .La_max64s
        v_max_f32 v24, v24, v25
        ds_store_b32 v3, v24 offset:22528
        s_cmp_ge_u32 7, s13
        s_cbranch_scc1 .La_max64s
        v_max_f32 v26, v26, v27
        ds_store_b32 v3, v26 offset:23552
        s_cmp_ge_u32 8, s13
        s_cbranch_scc1 .La_max64s
        v_max_f32 v28, v28, v29
        ds_store_b32 v3, v28 offset:24576
        s_cmp_ge_u32 9, s13
        s_cbranch_scc1 .La_max64s
        v_max_f32 v30, v30, v31
        ds_store_b32 v3, v30 offset:25600
        s_cmp_ge_u32 10, s13
        s_cbranch_scc1 .La_max64s
        v_max_f32 v32, v32, v33
        ds_store_b32 v3, v32 offset:26624
        s_cmp_ge_u32 11, s13
        s_cbranch_scc1 .La_max64s
        v_max_f32 v34, v34, v35
        ds_store_b32 v3, v34 offset:27648
        s_cmp_ge_u32 12, s13
        s_cbranch_scc1 .La_max64s
        v_max_f32 v36, v36, v37
        ds_store_b32 v3, v36 offset:28672
        s_cmp_ge_u32 13, s13
        s_cbranch_scc1 .La_max64s
        v_max_f32 v38, v38, v39
        ds_store_b32 v3, v38 offset:29696
        s_cmp_ge_u32 14, s13
        s_cbranch_scc1 .La_max64s
        v_max_f32 v40, v40, v41
        ds_store_b32 v3, v40 offset:30720
        s_cmp_ge_u32 15, s13
        s_cbranch_scc1 .La_max64s
        v_max_f32 v42, v42, v43
        ds_store_b32 v3, v42 offset:31744
.La_max64s:
        s_mov_b32 exec_lo, s35
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        v_cmp_gt_u32 vcc_lo, 32, v0
        s_and_saveexec_b32 s35, vcc_lo
        s_cmp_ge_u32 0, s13
        s_cbranch_scc1 .La_max32l
        ds_load_b32 v12, v3 offset:16384
        ds_load_b32 v13, v3 offset:16512
        s_cmp_ge_u32 1, s13
        s_cbranch_scc1 .La_max32l
        ds_load_b32 v14, v3 offset:17408
        ds_load_b32 v15, v3 offset:17536
        s_cmp_ge_u32 2, s13
        s_cbranch_scc1 .La_max32l
        ds_load_b32 v16, v3 offset:18432
        ds_load_b32 v17, v3 offset:18560
        s_cmp_ge_u32 3, s13
        s_cbranch_scc1 .La_max32l
        ds_load_b32 v18, v3 offset:19456
        ds_load_b32 v19, v3 offset:19584
        s_cmp_ge_u32 4, s13
        s_cbranch_scc1 .La_max32l
        ds_load_b32 v20, v3 offset:20480
        ds_load_b32 v21, v3 offset:20608
        s_cmp_ge_u32 5, s13
        s_cbranch_scc1 .La_max32l
        ds_load_b32 v22, v3 offset:21504
        ds_load_b32 v23, v3 offset:21632
        s_cmp_ge_u32 6, s13
        s_cbranch_scc1 .La_max32l
        ds_load_b32 v24, v3 offset:22528
        ds_load_b32 v25, v3 offset:22656
        s_cmp_ge_u32 7, s13
        s_cbranch_scc1 .La_max32l
        ds_load_b32 v26, v3 offset:23552
        ds_load_b32 v27, v3 offset:23680
        s_cmp_ge_u32 8, s13
        s_cbranch_scc1 .La_max32l
        ds_load_b32 v28, v3 offset:24576
        ds_load_b32 v29, v3 offset:24704
        s_cmp_ge_u32 9, s13
        s_cbranch_scc1 .La_max32l
        ds_load_b32 v30, v3 offset:25600
        ds_load_b32 v31, v3 offset:25728
        s_cmp_ge_u32 10, s13
        s_cbranch_scc1 .La_max32l
        ds_load_b32 v32, v3 offset:26624
        ds_load_b32 v33, v3 offset:26752
        s_cmp_ge_u32 11, s13
        s_cbranch_scc1 .La_max32l
        ds_load_b32 v34, v3 offset:27648
        ds_load_b32 v35, v3 offset:27776
        s_cmp_ge_u32 12, s13
        s_cbranch_scc1 .La_max32l
        ds_load_b32 v36, v3 offset:28672
        ds_load_b32 v37, v3 offset:28800
        s_cmp_ge_u32 13, s13
        s_cbranch_scc1 .La_max32l
        ds_load_b32 v38, v3 offset:29696
        ds_load_b32 v39, v3 offset:29824
        s_cmp_ge_u32 14, s13
        s_cbranch_scc1 .La_max32l
        ds_load_b32 v40, v3 offset:30720
        ds_load_b32 v41, v3 offset:30848
        s_cmp_ge_u32 15, s13
        s_cbranch_scc1 .La_max32l
        ds_load_b32 v42, v3 offset:31744
        ds_load_b32 v43, v3 offset:31872
.La_max32l:
        s_wait_dscnt 0x0
        s_cmp_ge_u32 0, s13
        s_cbranch_scc1 .La_max32s
        v_max_f32 v12, v12, v13
        ds_store_b32 v3, v12 offset:16384
        s_cmp_ge_u32 1, s13
        s_cbranch_scc1 .La_max32s
        v_max_f32 v14, v14, v15
        ds_store_b32 v3, v14 offset:17408
        s_cmp_ge_u32 2, s13
        s_cbranch_scc1 .La_max32s
        v_max_f32 v16, v16, v17
        ds_store_b32 v3, v16 offset:18432
        s_cmp_ge_u32 3, s13
        s_cbranch_scc1 .La_max32s
        v_max_f32 v18, v18, v19
        ds_store_b32 v3, v18 offset:19456
        s_cmp_ge_u32 4, s13
        s_cbranch_scc1 .La_max32s
        v_max_f32 v20, v20, v21
        ds_store_b32 v3, v20 offset:20480
        s_cmp_ge_u32 5, s13
        s_cbranch_scc1 .La_max32s
        v_max_f32 v22, v22, v23
        ds_store_b32 v3, v22 offset:21504
        s_cmp_ge_u32 6, s13
        s_cbranch_scc1 .La_max32s
        v_max_f32 v24, v24, v25
        ds_store_b32 v3, v24 offset:22528
        s_cmp_ge_u32 7, s13
        s_cbranch_scc1 .La_max32s
        v_max_f32 v26, v26, v27
        ds_store_b32 v3, v26 offset:23552
        s_cmp_ge_u32 8, s13
        s_cbranch_scc1 .La_max32s
        v_max_f32 v28, v28, v29
        ds_store_b32 v3, v28 offset:24576
        s_cmp_ge_u32 9, s13
        s_cbranch_scc1 .La_max32s
        v_max_f32 v30, v30, v31
        ds_store_b32 v3, v30 offset:25600
        s_cmp_ge_u32 10, s13
        s_cbranch_scc1 .La_max32s
        v_max_f32 v32, v32, v33
        ds_store_b32 v3, v32 offset:26624
        s_cmp_ge_u32 11, s13
        s_cbranch_scc1 .La_max32s
        v_max_f32 v34, v34, v35
        ds_store_b32 v3, v34 offset:27648
        s_cmp_ge_u32 12, s13
        s_cbranch_scc1 .La_max32s
        v_max_f32 v36, v36, v37
        ds_store_b32 v3, v36 offset:28672
        s_cmp_ge_u32 13, s13
        s_cbranch_scc1 .La_max32s
        v_max_f32 v38, v38, v39
        ds_store_b32 v3, v38 offset:29696
        s_cmp_ge_u32 14, s13
        s_cbranch_scc1 .La_max32s
        v_max_f32 v40, v40, v41
        ds_store_b32 v3, v40 offset:30720
        s_cmp_ge_u32 15, s13
        s_cbranch_scc1 .La_max32s
        v_max_f32 v42, v42, v43
        ds_store_b32 v3, v42 offset:31744
.La_max32s:
        s_mov_b32 exec_lo, s35
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        v_cmp_gt_u32 vcc_lo, 16, v0
        s_and_saveexec_b32 s35, vcc_lo
        s_cmp_ge_u32 0, s13
        s_cbranch_scc1 .La_max16l
        ds_load_b32 v12, v3 offset:16384
        ds_load_b32 v13, v3 offset:16448
        s_cmp_ge_u32 1, s13
        s_cbranch_scc1 .La_max16l
        ds_load_b32 v14, v3 offset:17408
        ds_load_b32 v15, v3 offset:17472
        s_cmp_ge_u32 2, s13
        s_cbranch_scc1 .La_max16l
        ds_load_b32 v16, v3 offset:18432
        ds_load_b32 v17, v3 offset:18496
        s_cmp_ge_u32 3, s13
        s_cbranch_scc1 .La_max16l
        ds_load_b32 v18, v3 offset:19456
        ds_load_b32 v19, v3 offset:19520
        s_cmp_ge_u32 4, s13
        s_cbranch_scc1 .La_max16l
        ds_load_b32 v20, v3 offset:20480
        ds_load_b32 v21, v3 offset:20544
        s_cmp_ge_u32 5, s13
        s_cbranch_scc1 .La_max16l
        ds_load_b32 v22, v3 offset:21504
        ds_load_b32 v23, v3 offset:21568
        s_cmp_ge_u32 6, s13
        s_cbranch_scc1 .La_max16l
        ds_load_b32 v24, v3 offset:22528
        ds_load_b32 v25, v3 offset:22592
        s_cmp_ge_u32 7, s13
        s_cbranch_scc1 .La_max16l
        ds_load_b32 v26, v3 offset:23552
        ds_load_b32 v27, v3 offset:23616
        s_cmp_ge_u32 8, s13
        s_cbranch_scc1 .La_max16l
        ds_load_b32 v28, v3 offset:24576
        ds_load_b32 v29, v3 offset:24640
        s_cmp_ge_u32 9, s13
        s_cbranch_scc1 .La_max16l
        ds_load_b32 v30, v3 offset:25600
        ds_load_b32 v31, v3 offset:25664
        s_cmp_ge_u32 10, s13
        s_cbranch_scc1 .La_max16l
        ds_load_b32 v32, v3 offset:26624
        ds_load_b32 v33, v3 offset:26688
        s_cmp_ge_u32 11, s13
        s_cbranch_scc1 .La_max16l
        ds_load_b32 v34, v3 offset:27648
        ds_load_b32 v35, v3 offset:27712
        s_cmp_ge_u32 12, s13
        s_cbranch_scc1 .La_max16l
        ds_load_b32 v36, v3 offset:28672
        ds_load_b32 v37, v3 offset:28736
        s_cmp_ge_u32 13, s13
        s_cbranch_scc1 .La_max16l
        ds_load_b32 v38, v3 offset:29696
        ds_load_b32 v39, v3 offset:29760
        s_cmp_ge_u32 14, s13
        s_cbranch_scc1 .La_max16l
        ds_load_b32 v40, v3 offset:30720
        ds_load_b32 v41, v3 offset:30784
        s_cmp_ge_u32 15, s13
        s_cbranch_scc1 .La_max16l
        ds_load_b32 v42, v3 offset:31744
        ds_load_b32 v43, v3 offset:31808
.La_max16l:
        s_wait_dscnt 0x0
        s_cmp_ge_u32 0, s13
        s_cbranch_scc1 .La_max16s
        v_max_f32 v12, v12, v13
        ds_store_b32 v3, v12 offset:16384
        s_cmp_ge_u32 1, s13
        s_cbranch_scc1 .La_max16s
        v_max_f32 v14, v14, v15
        ds_store_b32 v3, v14 offset:17408
        s_cmp_ge_u32 2, s13
        s_cbranch_scc1 .La_max16s
        v_max_f32 v16, v16, v17
        ds_store_b32 v3, v16 offset:18432
        s_cmp_ge_u32 3, s13
        s_cbranch_scc1 .La_max16s
        v_max_f32 v18, v18, v19
        ds_store_b32 v3, v18 offset:19456
        s_cmp_ge_u32 4, s13
        s_cbranch_scc1 .La_max16s
        v_max_f32 v20, v20, v21
        ds_store_b32 v3, v20 offset:20480
        s_cmp_ge_u32 5, s13
        s_cbranch_scc1 .La_max16s
        v_max_f32 v22, v22, v23
        ds_store_b32 v3, v22 offset:21504
        s_cmp_ge_u32 6, s13
        s_cbranch_scc1 .La_max16s
        v_max_f32 v24, v24, v25
        ds_store_b32 v3, v24 offset:22528
        s_cmp_ge_u32 7, s13
        s_cbranch_scc1 .La_max16s
        v_max_f32 v26, v26, v27
        ds_store_b32 v3, v26 offset:23552
        s_cmp_ge_u32 8, s13
        s_cbranch_scc1 .La_max16s
        v_max_f32 v28, v28, v29
        ds_store_b32 v3, v28 offset:24576
        s_cmp_ge_u32 9, s13
        s_cbranch_scc1 .La_max16s
        v_max_f32 v30, v30, v31
        ds_store_b32 v3, v30 offset:25600
        s_cmp_ge_u32 10, s13
        s_cbranch_scc1 .La_max16s
        v_max_f32 v32, v32, v33
        ds_store_b32 v3, v32 offset:26624
        s_cmp_ge_u32 11, s13
        s_cbranch_scc1 .La_max16s
        v_max_f32 v34, v34, v35
        ds_store_b32 v3, v34 offset:27648
        s_cmp_ge_u32 12, s13
        s_cbranch_scc1 .La_max16s
        v_max_f32 v36, v36, v37
        ds_store_b32 v3, v36 offset:28672
        s_cmp_ge_u32 13, s13
        s_cbranch_scc1 .La_max16s
        v_max_f32 v38, v38, v39
        ds_store_b32 v3, v38 offset:29696
        s_cmp_ge_u32 14, s13
        s_cbranch_scc1 .La_max16s
        v_max_f32 v40, v40, v41
        ds_store_b32 v3, v40 offset:30720
        s_cmp_ge_u32 15, s13
        s_cbranch_scc1 .La_max16s
        v_max_f32 v42, v42, v43
        ds_store_b32 v3, v42 offset:31744
.La_max16s:
        s_mov_b32 exec_lo, s35
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        v_cmp_gt_u32 vcc_lo, 8, v0
        s_and_saveexec_b32 s35, vcc_lo
        s_cmp_ge_u32 0, s13
        s_cbranch_scc1 .La_max8l
        ds_load_b32 v12, v3 offset:16384
        ds_load_b32 v13, v3 offset:16416
        s_cmp_ge_u32 1, s13
        s_cbranch_scc1 .La_max8l
        ds_load_b32 v14, v3 offset:17408
        ds_load_b32 v15, v3 offset:17440
        s_cmp_ge_u32 2, s13
        s_cbranch_scc1 .La_max8l
        ds_load_b32 v16, v3 offset:18432
        ds_load_b32 v17, v3 offset:18464
        s_cmp_ge_u32 3, s13
        s_cbranch_scc1 .La_max8l
        ds_load_b32 v18, v3 offset:19456
        ds_load_b32 v19, v3 offset:19488
        s_cmp_ge_u32 4, s13
        s_cbranch_scc1 .La_max8l
        ds_load_b32 v20, v3 offset:20480
        ds_load_b32 v21, v3 offset:20512
        s_cmp_ge_u32 5, s13
        s_cbranch_scc1 .La_max8l
        ds_load_b32 v22, v3 offset:21504
        ds_load_b32 v23, v3 offset:21536
        s_cmp_ge_u32 6, s13
        s_cbranch_scc1 .La_max8l
        ds_load_b32 v24, v3 offset:22528
        ds_load_b32 v25, v3 offset:22560
        s_cmp_ge_u32 7, s13
        s_cbranch_scc1 .La_max8l
        ds_load_b32 v26, v3 offset:23552
        ds_load_b32 v27, v3 offset:23584
        s_cmp_ge_u32 8, s13
        s_cbranch_scc1 .La_max8l
        ds_load_b32 v28, v3 offset:24576
        ds_load_b32 v29, v3 offset:24608
        s_cmp_ge_u32 9, s13
        s_cbranch_scc1 .La_max8l
        ds_load_b32 v30, v3 offset:25600
        ds_load_b32 v31, v3 offset:25632
        s_cmp_ge_u32 10, s13
        s_cbranch_scc1 .La_max8l
        ds_load_b32 v32, v3 offset:26624
        ds_load_b32 v33, v3 offset:26656
        s_cmp_ge_u32 11, s13
        s_cbranch_scc1 .La_max8l
        ds_load_b32 v34, v3 offset:27648
        ds_load_b32 v35, v3 offset:27680
        s_cmp_ge_u32 12, s13
        s_cbranch_scc1 .La_max8l
        ds_load_b32 v36, v3 offset:28672
        ds_load_b32 v37, v3 offset:28704
        s_cmp_ge_u32 13, s13
        s_cbranch_scc1 .La_max8l
        ds_load_b32 v38, v3 offset:29696
        ds_load_b32 v39, v3 offset:29728
        s_cmp_ge_u32 14, s13
        s_cbranch_scc1 .La_max8l
        ds_load_b32 v40, v3 offset:30720
        ds_load_b32 v41, v3 offset:30752
        s_cmp_ge_u32 15, s13
        s_cbranch_scc1 .La_max8l
        ds_load_b32 v42, v3 offset:31744
        ds_load_b32 v43, v3 offset:31776
.La_max8l:
        s_wait_dscnt 0x0
        s_cmp_ge_u32 0, s13
        s_cbranch_scc1 .La_max8s
        v_max_f32 v12, v12, v13
        ds_store_b32 v3, v12 offset:16384
        s_cmp_ge_u32 1, s13
        s_cbranch_scc1 .La_max8s
        v_max_f32 v14, v14, v15
        ds_store_b32 v3, v14 offset:17408
        s_cmp_ge_u32 2, s13
        s_cbranch_scc1 .La_max8s
        v_max_f32 v16, v16, v17
        ds_store_b32 v3, v16 offset:18432
        s_cmp_ge_u32 3, s13
        s_cbranch_scc1 .La_max8s
        v_max_f32 v18, v18, v19
        ds_store_b32 v3, v18 offset:19456
        s_cmp_ge_u32 4, s13
        s_cbranch_scc1 .La_max8s
        v_max_f32 v20, v20, v21
        ds_store_b32 v3, v20 offset:20480
        s_cmp_ge_u32 5, s13
        s_cbranch_scc1 .La_max8s
        v_max_f32 v22, v22, v23
        ds_store_b32 v3, v22 offset:21504
        s_cmp_ge_u32 6, s13
        s_cbranch_scc1 .La_max8s
        v_max_f32 v24, v24, v25
        ds_store_b32 v3, v24 offset:22528
        s_cmp_ge_u32 7, s13
        s_cbranch_scc1 .La_max8s
        v_max_f32 v26, v26, v27
        ds_store_b32 v3, v26 offset:23552
        s_cmp_ge_u32 8, s13
        s_cbranch_scc1 .La_max8s
        v_max_f32 v28, v28, v29
        ds_store_b32 v3, v28 offset:24576
        s_cmp_ge_u32 9, s13
        s_cbranch_scc1 .La_max8s
        v_max_f32 v30, v30, v31
        ds_store_b32 v3, v30 offset:25600
        s_cmp_ge_u32 10, s13
        s_cbranch_scc1 .La_max8s
        v_max_f32 v32, v32, v33
        ds_store_b32 v3, v32 offset:26624
        s_cmp_ge_u32 11, s13
        s_cbranch_scc1 .La_max8s
        v_max_f32 v34, v34, v35
        ds_store_b32 v3, v34 offset:27648
        s_cmp_ge_u32 12, s13
        s_cbranch_scc1 .La_max8s
        v_max_f32 v36, v36, v37
        ds_store_b32 v3, v36 offset:28672
        s_cmp_ge_u32 13, s13
        s_cbranch_scc1 .La_max8s
        v_max_f32 v38, v38, v39
        ds_store_b32 v3, v38 offset:29696
        s_cmp_ge_u32 14, s13
        s_cbranch_scc1 .La_max8s
        v_max_f32 v40, v40, v41
        ds_store_b32 v3, v40 offset:30720
        s_cmp_ge_u32 15, s13
        s_cbranch_scc1 .La_max8s
        v_max_f32 v42, v42, v43
        ds_store_b32 v3, v42 offset:31744
.La_max8s:
        s_mov_b32 exec_lo, s35
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        v_cmp_gt_u32 vcc_lo, 4, v0
        s_and_saveexec_b32 s35, vcc_lo
        s_cmp_ge_u32 0, s13
        s_cbranch_scc1 .La_max4l
        ds_load_b32 v12, v3 offset:16384
        ds_load_b32 v13, v3 offset:16400
        s_cmp_ge_u32 1, s13
        s_cbranch_scc1 .La_max4l
        ds_load_b32 v14, v3 offset:17408
        ds_load_b32 v15, v3 offset:17424
        s_cmp_ge_u32 2, s13
        s_cbranch_scc1 .La_max4l
        ds_load_b32 v16, v3 offset:18432
        ds_load_b32 v17, v3 offset:18448
        s_cmp_ge_u32 3, s13
        s_cbranch_scc1 .La_max4l
        ds_load_b32 v18, v3 offset:19456
        ds_load_b32 v19, v3 offset:19472
        s_cmp_ge_u32 4, s13
        s_cbranch_scc1 .La_max4l
        ds_load_b32 v20, v3 offset:20480
        ds_load_b32 v21, v3 offset:20496
        s_cmp_ge_u32 5, s13
        s_cbranch_scc1 .La_max4l
        ds_load_b32 v22, v3 offset:21504
        ds_load_b32 v23, v3 offset:21520
        s_cmp_ge_u32 6, s13
        s_cbranch_scc1 .La_max4l
        ds_load_b32 v24, v3 offset:22528
        ds_load_b32 v25, v3 offset:22544
        s_cmp_ge_u32 7, s13
        s_cbranch_scc1 .La_max4l
        ds_load_b32 v26, v3 offset:23552
        ds_load_b32 v27, v3 offset:23568
        s_cmp_ge_u32 8, s13
        s_cbranch_scc1 .La_max4l
        ds_load_b32 v28, v3 offset:24576
        ds_load_b32 v29, v3 offset:24592
        s_cmp_ge_u32 9, s13
        s_cbranch_scc1 .La_max4l
        ds_load_b32 v30, v3 offset:25600
        ds_load_b32 v31, v3 offset:25616
        s_cmp_ge_u32 10, s13
        s_cbranch_scc1 .La_max4l
        ds_load_b32 v32, v3 offset:26624
        ds_load_b32 v33, v3 offset:26640
        s_cmp_ge_u32 11, s13
        s_cbranch_scc1 .La_max4l
        ds_load_b32 v34, v3 offset:27648
        ds_load_b32 v35, v3 offset:27664
        s_cmp_ge_u32 12, s13
        s_cbranch_scc1 .La_max4l
        ds_load_b32 v36, v3 offset:28672
        ds_load_b32 v37, v3 offset:28688
        s_cmp_ge_u32 13, s13
        s_cbranch_scc1 .La_max4l
        ds_load_b32 v38, v3 offset:29696
        ds_load_b32 v39, v3 offset:29712
        s_cmp_ge_u32 14, s13
        s_cbranch_scc1 .La_max4l
        ds_load_b32 v40, v3 offset:30720
        ds_load_b32 v41, v3 offset:30736
        s_cmp_ge_u32 15, s13
        s_cbranch_scc1 .La_max4l
        ds_load_b32 v42, v3 offset:31744
        ds_load_b32 v43, v3 offset:31760
.La_max4l:
        s_wait_dscnt 0x0
        s_cmp_ge_u32 0, s13
        s_cbranch_scc1 .La_max4s
        v_max_f32 v12, v12, v13
        ds_store_b32 v3, v12 offset:16384
        s_cmp_ge_u32 1, s13
        s_cbranch_scc1 .La_max4s
        v_max_f32 v14, v14, v15
        ds_store_b32 v3, v14 offset:17408
        s_cmp_ge_u32 2, s13
        s_cbranch_scc1 .La_max4s
        v_max_f32 v16, v16, v17
        ds_store_b32 v3, v16 offset:18432
        s_cmp_ge_u32 3, s13
        s_cbranch_scc1 .La_max4s
        v_max_f32 v18, v18, v19
        ds_store_b32 v3, v18 offset:19456
        s_cmp_ge_u32 4, s13
        s_cbranch_scc1 .La_max4s
        v_max_f32 v20, v20, v21
        ds_store_b32 v3, v20 offset:20480
        s_cmp_ge_u32 5, s13
        s_cbranch_scc1 .La_max4s
        v_max_f32 v22, v22, v23
        ds_store_b32 v3, v22 offset:21504
        s_cmp_ge_u32 6, s13
        s_cbranch_scc1 .La_max4s
        v_max_f32 v24, v24, v25
        ds_store_b32 v3, v24 offset:22528
        s_cmp_ge_u32 7, s13
        s_cbranch_scc1 .La_max4s
        v_max_f32 v26, v26, v27
        ds_store_b32 v3, v26 offset:23552
        s_cmp_ge_u32 8, s13
        s_cbranch_scc1 .La_max4s
        v_max_f32 v28, v28, v29
        ds_store_b32 v3, v28 offset:24576
        s_cmp_ge_u32 9, s13
        s_cbranch_scc1 .La_max4s
        v_max_f32 v30, v30, v31
        ds_store_b32 v3, v30 offset:25600
        s_cmp_ge_u32 10, s13
        s_cbranch_scc1 .La_max4s
        v_max_f32 v32, v32, v33
        ds_store_b32 v3, v32 offset:26624
        s_cmp_ge_u32 11, s13
        s_cbranch_scc1 .La_max4s
        v_max_f32 v34, v34, v35
        ds_store_b32 v3, v34 offset:27648
        s_cmp_ge_u32 12, s13
        s_cbranch_scc1 .La_max4s
        v_max_f32 v36, v36, v37
        ds_store_b32 v3, v36 offset:28672
        s_cmp_ge_u32 13, s13
        s_cbranch_scc1 .La_max4s
        v_max_f32 v38, v38, v39
        ds_store_b32 v3, v38 offset:29696
        s_cmp_ge_u32 14, s13
        s_cbranch_scc1 .La_max4s
        v_max_f32 v40, v40, v41
        ds_store_b32 v3, v40 offset:30720
        s_cmp_ge_u32 15, s13
        s_cbranch_scc1 .La_max4s
        v_max_f32 v42, v42, v43
        ds_store_b32 v3, v42 offset:31744
.La_max4s:
        s_mov_b32 exec_lo, s35
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        v_cmp_gt_u32 vcc_lo, 2, v0
        s_and_saveexec_b32 s35, vcc_lo
        s_cmp_ge_u32 0, s13
        s_cbranch_scc1 .La_max2l
        ds_load_b32 v12, v3 offset:16384
        ds_load_b32 v13, v3 offset:16392
        s_cmp_ge_u32 1, s13
        s_cbranch_scc1 .La_max2l
        ds_load_b32 v14, v3 offset:17408
        ds_load_b32 v15, v3 offset:17416
        s_cmp_ge_u32 2, s13
        s_cbranch_scc1 .La_max2l
        ds_load_b32 v16, v3 offset:18432
        ds_load_b32 v17, v3 offset:18440
        s_cmp_ge_u32 3, s13
        s_cbranch_scc1 .La_max2l
        ds_load_b32 v18, v3 offset:19456
        ds_load_b32 v19, v3 offset:19464
        s_cmp_ge_u32 4, s13
        s_cbranch_scc1 .La_max2l
        ds_load_b32 v20, v3 offset:20480
        ds_load_b32 v21, v3 offset:20488
        s_cmp_ge_u32 5, s13
        s_cbranch_scc1 .La_max2l
        ds_load_b32 v22, v3 offset:21504
        ds_load_b32 v23, v3 offset:21512
        s_cmp_ge_u32 6, s13
        s_cbranch_scc1 .La_max2l
        ds_load_b32 v24, v3 offset:22528
        ds_load_b32 v25, v3 offset:22536
        s_cmp_ge_u32 7, s13
        s_cbranch_scc1 .La_max2l
        ds_load_b32 v26, v3 offset:23552
        ds_load_b32 v27, v3 offset:23560
        s_cmp_ge_u32 8, s13
        s_cbranch_scc1 .La_max2l
        ds_load_b32 v28, v3 offset:24576
        ds_load_b32 v29, v3 offset:24584
        s_cmp_ge_u32 9, s13
        s_cbranch_scc1 .La_max2l
        ds_load_b32 v30, v3 offset:25600
        ds_load_b32 v31, v3 offset:25608
        s_cmp_ge_u32 10, s13
        s_cbranch_scc1 .La_max2l
        ds_load_b32 v32, v3 offset:26624
        ds_load_b32 v33, v3 offset:26632
        s_cmp_ge_u32 11, s13
        s_cbranch_scc1 .La_max2l
        ds_load_b32 v34, v3 offset:27648
        ds_load_b32 v35, v3 offset:27656
        s_cmp_ge_u32 12, s13
        s_cbranch_scc1 .La_max2l
        ds_load_b32 v36, v3 offset:28672
        ds_load_b32 v37, v3 offset:28680
        s_cmp_ge_u32 13, s13
        s_cbranch_scc1 .La_max2l
        ds_load_b32 v38, v3 offset:29696
        ds_load_b32 v39, v3 offset:29704
        s_cmp_ge_u32 14, s13
        s_cbranch_scc1 .La_max2l
        ds_load_b32 v40, v3 offset:30720
        ds_load_b32 v41, v3 offset:30728
        s_cmp_ge_u32 15, s13
        s_cbranch_scc1 .La_max2l
        ds_load_b32 v42, v3 offset:31744
        ds_load_b32 v43, v3 offset:31752
.La_max2l:
        s_wait_dscnt 0x0
        s_cmp_ge_u32 0, s13
        s_cbranch_scc1 .La_max2s
        v_max_f32 v12, v12, v13
        ds_store_b32 v3, v12 offset:16384
        s_cmp_ge_u32 1, s13
        s_cbranch_scc1 .La_max2s
        v_max_f32 v14, v14, v15
        ds_store_b32 v3, v14 offset:17408
        s_cmp_ge_u32 2, s13
        s_cbranch_scc1 .La_max2s
        v_max_f32 v16, v16, v17
        ds_store_b32 v3, v16 offset:18432
        s_cmp_ge_u32 3, s13
        s_cbranch_scc1 .La_max2s
        v_max_f32 v18, v18, v19
        ds_store_b32 v3, v18 offset:19456
        s_cmp_ge_u32 4, s13
        s_cbranch_scc1 .La_max2s
        v_max_f32 v20, v20, v21
        ds_store_b32 v3, v20 offset:20480
        s_cmp_ge_u32 5, s13
        s_cbranch_scc1 .La_max2s
        v_max_f32 v22, v22, v23
        ds_store_b32 v3, v22 offset:21504
        s_cmp_ge_u32 6, s13
        s_cbranch_scc1 .La_max2s
        v_max_f32 v24, v24, v25
        ds_store_b32 v3, v24 offset:22528
        s_cmp_ge_u32 7, s13
        s_cbranch_scc1 .La_max2s
        v_max_f32 v26, v26, v27
        ds_store_b32 v3, v26 offset:23552
        s_cmp_ge_u32 8, s13
        s_cbranch_scc1 .La_max2s
        v_max_f32 v28, v28, v29
        ds_store_b32 v3, v28 offset:24576
        s_cmp_ge_u32 9, s13
        s_cbranch_scc1 .La_max2s
        v_max_f32 v30, v30, v31
        ds_store_b32 v3, v30 offset:25600
        s_cmp_ge_u32 10, s13
        s_cbranch_scc1 .La_max2s
        v_max_f32 v32, v32, v33
        ds_store_b32 v3, v32 offset:26624
        s_cmp_ge_u32 11, s13
        s_cbranch_scc1 .La_max2s
        v_max_f32 v34, v34, v35
        ds_store_b32 v3, v34 offset:27648
        s_cmp_ge_u32 12, s13
        s_cbranch_scc1 .La_max2s
        v_max_f32 v36, v36, v37
        ds_store_b32 v3, v36 offset:28672
        s_cmp_ge_u32 13, s13
        s_cbranch_scc1 .La_max2s
        v_max_f32 v38, v38, v39
        ds_store_b32 v3, v38 offset:29696
        s_cmp_ge_u32 14, s13
        s_cbranch_scc1 .La_max2s
        v_max_f32 v40, v40, v41
        ds_store_b32 v3, v40 offset:30720
        s_cmp_ge_u32 15, s13
        s_cbranch_scc1 .La_max2s
        v_max_f32 v42, v42, v43
        ds_store_b32 v3, v42 offset:31744
.La_max2s:
        s_mov_b32 exec_lo, s35
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        v_cmp_gt_u32 vcc_lo, 1, v0
        s_and_saveexec_b32 s35, vcc_lo
        s_cmp_ge_u32 0, s13
        s_cbranch_scc1 .La_max1l
        ds_load_b32 v12, v3 offset:16384
        ds_load_b32 v13, v3 offset:16388
        s_cmp_ge_u32 1, s13
        s_cbranch_scc1 .La_max1l
        ds_load_b32 v14, v3 offset:17408
        ds_load_b32 v15, v3 offset:17412
        s_cmp_ge_u32 2, s13
        s_cbranch_scc1 .La_max1l
        ds_load_b32 v16, v3 offset:18432
        ds_load_b32 v17, v3 offset:18436
        s_cmp_ge_u32 3, s13
        s_cbranch_scc1 .La_max1l
        ds_load_b32 v18, v3 offset:19456
        ds_load_b32 v19, v3 offset:19460
        s_cmp_ge_u32 4, s13
        s_cbranch_scc1 .La_max1l
        ds_load_b32 v20, v3 offset:20480
        ds_load_b32 v21, v3 offset:20484
        s_cmp_ge_u32 5, s13
        s_cbranch_scc1 .La_max1l
        ds_load_b32 v22, v3 offset:21504
        ds_load_b32 v23, v3 offset:21508
        s_cmp_ge_u32 6, s13
        s_cbranch_scc1 .La_max1l
        ds_load_b32 v24, v3 offset:22528
        ds_load_b32 v25, v3 offset:22532
        s_cmp_ge_u32 7, s13
        s_cbranch_scc1 .La_max1l
        ds_load_b32 v26, v3 offset:23552
        ds_load_b32 v27, v3 offset:23556
        s_cmp_ge_u32 8, s13
        s_cbranch_scc1 .La_max1l
        ds_load_b32 v28, v3 offset:24576
        ds_load_b32 v29, v3 offset:24580
        s_cmp_ge_u32 9, s13
        s_cbranch_scc1 .La_max1l
        ds_load_b32 v30, v3 offset:25600
        ds_load_b32 v31, v3 offset:25604
        s_cmp_ge_u32 10, s13
        s_cbranch_scc1 .La_max1l
        ds_load_b32 v32, v3 offset:26624
        ds_load_b32 v33, v3 offset:26628
        s_cmp_ge_u32 11, s13
        s_cbranch_scc1 .La_max1l
        ds_load_b32 v34, v3 offset:27648
        ds_load_b32 v35, v3 offset:27652
        s_cmp_ge_u32 12, s13
        s_cbranch_scc1 .La_max1l
        ds_load_b32 v36, v3 offset:28672
        ds_load_b32 v37, v3 offset:28676
        s_cmp_ge_u32 13, s13
        s_cbranch_scc1 .La_max1l
        ds_load_b32 v38, v3 offset:29696
        ds_load_b32 v39, v3 offset:29700
        s_cmp_ge_u32 14, s13
        s_cbranch_scc1 .La_max1l
        ds_load_b32 v40, v3 offset:30720
        ds_load_b32 v41, v3 offset:30724
        s_cmp_ge_u32 15, s13
        s_cbranch_scc1 .La_max1l
        ds_load_b32 v42, v3 offset:31744
        ds_load_b32 v43, v3 offset:31748
.La_max1l:
        s_wait_dscnt 0x0
        s_cmp_ge_u32 0, s13
        s_cbranch_scc1 .La_max1s
        v_max_f32 v12, v12, v13
        ds_store_b32 v3, v12 offset:16384
        s_cmp_ge_u32 1, s13
        s_cbranch_scc1 .La_max1s
        v_max_f32 v14, v14, v15
        ds_store_b32 v3, v14 offset:17408
        s_cmp_ge_u32 2, s13
        s_cbranch_scc1 .La_max1s
        v_max_f32 v16, v16, v17
        ds_store_b32 v3, v16 offset:18432
        s_cmp_ge_u32 3, s13
        s_cbranch_scc1 .La_max1s
        v_max_f32 v18, v18, v19
        ds_store_b32 v3, v18 offset:19456
        s_cmp_ge_u32 4, s13
        s_cbranch_scc1 .La_max1s
        v_max_f32 v20, v20, v21
        ds_store_b32 v3, v20 offset:20480
        s_cmp_ge_u32 5, s13
        s_cbranch_scc1 .La_max1s
        v_max_f32 v22, v22, v23
        ds_store_b32 v3, v22 offset:21504
        s_cmp_ge_u32 6, s13
        s_cbranch_scc1 .La_max1s
        v_max_f32 v24, v24, v25
        ds_store_b32 v3, v24 offset:22528
        s_cmp_ge_u32 7, s13
        s_cbranch_scc1 .La_max1s
        v_max_f32 v26, v26, v27
        ds_store_b32 v3, v26 offset:23552
        s_cmp_ge_u32 8, s13
        s_cbranch_scc1 .La_max1s
        v_max_f32 v28, v28, v29
        ds_store_b32 v3, v28 offset:24576
        s_cmp_ge_u32 9, s13
        s_cbranch_scc1 .La_max1s
        v_max_f32 v30, v30, v31
        ds_store_b32 v3, v30 offset:25600
        s_cmp_ge_u32 10, s13
        s_cbranch_scc1 .La_max1s
        v_max_f32 v32, v32, v33
        ds_store_b32 v3, v32 offset:26624
        s_cmp_ge_u32 11, s13
        s_cbranch_scc1 .La_max1s
        v_max_f32 v34, v34, v35
        ds_store_b32 v3, v34 offset:27648
        s_cmp_ge_u32 12, s13
        s_cbranch_scc1 .La_max1s
        v_max_f32 v36, v36, v37
        ds_store_b32 v3, v36 offset:28672
        s_cmp_ge_u32 13, s13
        s_cbranch_scc1 .La_max1s
        v_max_f32 v38, v38, v39
        ds_store_b32 v3, v38 offset:29696
        s_cmp_ge_u32 14, s13
        s_cbranch_scc1 .La_max1s
        v_max_f32 v40, v40, v41
        ds_store_b32 v3, v40 offset:30720
        s_cmp_ge_u32 15, s13
        s_cbranch_scc1 .La_max1s
        v_max_f32 v42, v42, v43
        ds_store_b32 v3, v42 offset:31744
.La_max1s:
        s_mov_b32 exec_lo, s35
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        // each head: the new maximum, the rescale, its chunk's weights
        s_cmp_ge_u32 0, s13
        s_cbranch_scc1 .La_w
        ds_load_b32 v11, v4 offset:16384
        s_wait_dscnt 0x0
        v_max_f32 v14, v116, v11
        v_sub_f32 v15, v116, v14
        v_exp_f32 v15, v15
        s_nop 1
        v_sub_f32 v16, v148, v14
        v_exp_f32 v16, v16
        s_nop 1
        v_mov_b32 v116, v14
        v_mul_f32 v132, v132, v15
        v_mul_f32 v100, v100, v15
        v_mov_b32 v164, v16
        s_cmp_ge_u32 1, s13
        s_cbranch_scc1 .La_w
        ds_load_b32 v11, v4 offset:17408
        s_wait_dscnt 0x0
        v_max_f32 v14, v117, v11
        v_sub_f32 v15, v117, v14
        v_exp_f32 v15, v15
        s_nop 1
        v_sub_f32 v16, v149, v14
        v_exp_f32 v16, v16
        s_nop 1
        v_mov_b32 v117, v14
        v_mul_f32 v133, v133, v15
        v_mul_f32 v101, v101, v15
        v_mov_b32 v165, v16
        s_cmp_ge_u32 2, s13
        s_cbranch_scc1 .La_w
        ds_load_b32 v11, v4 offset:18432
        s_wait_dscnt 0x0
        v_max_f32 v14, v118, v11
        v_sub_f32 v15, v118, v14
        v_exp_f32 v15, v15
        s_nop 1
        v_sub_f32 v16, v150, v14
        v_exp_f32 v16, v16
        s_nop 1
        v_mov_b32 v118, v14
        v_mul_f32 v134, v134, v15
        v_mul_f32 v102, v102, v15
        v_mov_b32 v166, v16
        s_cmp_ge_u32 3, s13
        s_cbranch_scc1 .La_w
        ds_load_b32 v11, v4 offset:19456
        s_wait_dscnt 0x0
        v_max_f32 v14, v119, v11
        v_sub_f32 v15, v119, v14
        v_exp_f32 v15, v15
        s_nop 1
        v_sub_f32 v16, v151, v14
        v_exp_f32 v16, v16
        s_nop 1
        v_mov_b32 v119, v14
        v_mul_f32 v135, v135, v15
        v_mul_f32 v103, v103, v15
        v_mov_b32 v167, v16
        s_cmp_ge_u32 4, s13
        s_cbranch_scc1 .La_w
        ds_load_b32 v11, v4 offset:20480
        s_wait_dscnt 0x0
        v_max_f32 v14, v120, v11
        v_sub_f32 v15, v120, v14
        v_exp_f32 v15, v15
        s_nop 1
        v_sub_f32 v16, v152, v14
        v_exp_f32 v16, v16
        s_nop 1
        v_mov_b32 v120, v14
        v_mul_f32 v136, v136, v15
        v_mul_f32 v104, v104, v15
        v_mov_b32 v168, v16
        s_cmp_ge_u32 5, s13
        s_cbranch_scc1 .La_w
        ds_load_b32 v11, v4 offset:21504
        s_wait_dscnt 0x0
        v_max_f32 v14, v121, v11
        v_sub_f32 v15, v121, v14
        v_exp_f32 v15, v15
        s_nop 1
        v_sub_f32 v16, v153, v14
        v_exp_f32 v16, v16
        s_nop 1
        v_mov_b32 v121, v14
        v_mul_f32 v137, v137, v15
        v_mul_f32 v105, v105, v15
        v_mov_b32 v169, v16
        s_cmp_ge_u32 6, s13
        s_cbranch_scc1 .La_w
        ds_load_b32 v11, v4 offset:22528
        s_wait_dscnt 0x0
        v_max_f32 v14, v122, v11
        v_sub_f32 v15, v122, v14
        v_exp_f32 v15, v15
        s_nop 1
        v_sub_f32 v16, v154, v14
        v_exp_f32 v16, v16
        s_nop 1
        v_mov_b32 v122, v14
        v_mul_f32 v138, v138, v15
        v_mul_f32 v106, v106, v15
        v_mov_b32 v170, v16
        s_cmp_ge_u32 7, s13
        s_cbranch_scc1 .La_w
        ds_load_b32 v11, v4 offset:23552
        s_wait_dscnt 0x0
        v_max_f32 v14, v123, v11
        v_sub_f32 v15, v123, v14
        v_exp_f32 v15, v15
        s_nop 1
        v_sub_f32 v16, v155, v14
        v_exp_f32 v16, v16
        s_nop 1
        v_mov_b32 v123, v14
        v_mul_f32 v139, v139, v15
        v_mul_f32 v107, v107, v15
        v_mov_b32 v171, v16
        s_cmp_ge_u32 8, s13
        s_cbranch_scc1 .La_w
        ds_load_b32 v11, v4 offset:24576
        s_wait_dscnt 0x0
        v_max_f32 v14, v124, v11
        v_sub_f32 v15, v124, v14
        v_exp_f32 v15, v15
        s_nop 1
        v_sub_f32 v16, v156, v14
        v_exp_f32 v16, v16
        s_nop 1
        v_mov_b32 v124, v14
        v_mul_f32 v140, v140, v15
        v_mul_f32 v108, v108, v15
        v_mov_b32 v172, v16
        s_cmp_ge_u32 9, s13
        s_cbranch_scc1 .La_w
        ds_load_b32 v11, v4 offset:25600
        s_wait_dscnt 0x0
        v_max_f32 v14, v125, v11
        v_sub_f32 v15, v125, v14
        v_exp_f32 v15, v15
        s_nop 1
        v_sub_f32 v16, v157, v14
        v_exp_f32 v16, v16
        s_nop 1
        v_mov_b32 v125, v14
        v_mul_f32 v141, v141, v15
        v_mul_f32 v109, v109, v15
        v_mov_b32 v173, v16
        s_cmp_ge_u32 10, s13
        s_cbranch_scc1 .La_w
        ds_load_b32 v11, v4 offset:26624
        s_wait_dscnt 0x0
        v_max_f32 v14, v126, v11
        v_sub_f32 v15, v126, v14
        v_exp_f32 v15, v15
        s_nop 1
        v_sub_f32 v16, v158, v14
        v_exp_f32 v16, v16
        s_nop 1
        v_mov_b32 v126, v14
        v_mul_f32 v142, v142, v15
        v_mul_f32 v110, v110, v15
        v_mov_b32 v174, v16
        s_cmp_ge_u32 11, s13
        s_cbranch_scc1 .La_w
        ds_load_b32 v11, v4 offset:27648
        s_wait_dscnt 0x0
        v_max_f32 v14, v127, v11
        v_sub_f32 v15, v127, v14
        v_exp_f32 v15, v15
        s_nop 1
        v_sub_f32 v16, v159, v14
        v_exp_f32 v16, v16
        s_nop 1
        v_mov_b32 v127, v14
        v_mul_f32 v143, v143, v15
        v_mul_f32 v111, v111, v15
        v_mov_b32 v175, v16
        s_cmp_ge_u32 12, s13
        s_cbranch_scc1 .La_w
        ds_load_b32 v11, v4 offset:28672
        s_wait_dscnt 0x0
        v_max_f32 v14, v128, v11
        v_sub_f32 v15, v128, v14
        v_exp_f32 v15, v15
        s_nop 1
        v_sub_f32 v16, v160, v14
        v_exp_f32 v16, v16
        s_nop 1
        v_mov_b32 v128, v14
        v_mul_f32 v144, v144, v15
        v_mul_f32 v112, v112, v15
        v_mov_b32 v176, v16
        s_cmp_ge_u32 13, s13
        s_cbranch_scc1 .La_w
        ds_load_b32 v11, v4 offset:29696
        s_wait_dscnt 0x0
        v_max_f32 v14, v129, v11
        v_sub_f32 v15, v129, v14
        v_exp_f32 v15, v15
        s_nop 1
        v_sub_f32 v16, v161, v14
        v_exp_f32 v16, v16
        s_nop 1
        v_mov_b32 v129, v14
        v_mul_f32 v145, v145, v15
        v_mul_f32 v113, v113, v15
        v_mov_b32 v177, v16
        s_cmp_ge_u32 14, s13
        s_cbranch_scc1 .La_w
        ds_load_b32 v11, v4 offset:30720
        s_wait_dscnt 0x0
        v_max_f32 v14, v130, v11
        v_sub_f32 v15, v130, v14
        v_exp_f32 v15, v15
        s_nop 1
        v_sub_f32 v16, v162, v14
        v_exp_f32 v16, v16
        s_nop 1
        v_mov_b32 v130, v14
        v_mul_f32 v146, v146, v15
        v_mul_f32 v114, v114, v15
        v_mov_b32 v178, v16
        s_cmp_ge_u32 15, s13
        s_cbranch_scc1 .La_w
        ds_load_b32 v11, v4 offset:31744
        s_wait_dscnt 0x0
        v_max_f32 v14, v131, v11
        v_sub_f32 v15, v131, v14
        v_exp_f32 v15, v15
        s_nop 1
        v_sub_f32 v16, v163, v14
        v_exp_f32 v16, v16
        s_nop 1
        v_mov_b32 v131, v14
        v_mul_f32 v147, v147, v15
        v_mul_f32 v115, v115, v15
        v_mov_b32 v179, v16
.La_w:
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        // each position's weights, a row of the transposed table, and the trees' leaves
        v_lshlrev_b32 v9, 6, v0
        s_cmp_ge_u32 0, s13
        s_cbranch_scc1 .La_s2
        ds_store_b32 v9, v164 offset:32768
        ds_store_b32 v3, v164 offset:16384
        s_cmp_ge_u32 1, s13
        s_cbranch_scc1 .La_s2
        ds_store_b32 v9, v165 offset:32772
        ds_store_b32 v3, v165 offset:17408
        s_cmp_ge_u32 2, s13
        s_cbranch_scc1 .La_s2
        ds_store_b32 v9, v166 offset:32776
        ds_store_b32 v3, v166 offset:18432
        s_cmp_ge_u32 3, s13
        s_cbranch_scc1 .La_s2
        ds_store_b32 v9, v167 offset:32780
        ds_store_b32 v3, v167 offset:19456
        s_cmp_ge_u32 4, s13
        s_cbranch_scc1 .La_s2
        ds_store_b32 v9, v168 offset:32784
        ds_store_b32 v3, v168 offset:20480
        s_cmp_ge_u32 5, s13
        s_cbranch_scc1 .La_s2
        ds_store_b32 v9, v169 offset:32788
        ds_store_b32 v3, v169 offset:21504
        s_cmp_ge_u32 6, s13
        s_cbranch_scc1 .La_s2
        ds_store_b32 v9, v170 offset:32792
        ds_store_b32 v3, v170 offset:22528
        s_cmp_ge_u32 7, s13
        s_cbranch_scc1 .La_s2
        ds_store_b32 v9, v171 offset:32796
        ds_store_b32 v3, v171 offset:23552
        s_cmp_ge_u32 8, s13
        s_cbranch_scc1 .La_s2
        ds_store_b32 v9, v172 offset:32800
        ds_store_b32 v3, v172 offset:24576
        s_cmp_ge_u32 9, s13
        s_cbranch_scc1 .La_s2
        ds_store_b32 v9, v173 offset:32804
        ds_store_b32 v3, v173 offset:25600
        s_cmp_ge_u32 10, s13
        s_cbranch_scc1 .La_s2
        ds_store_b32 v9, v174 offset:32808
        ds_store_b32 v3, v174 offset:26624
        s_cmp_ge_u32 11, s13
        s_cbranch_scc1 .La_s2
        ds_store_b32 v9, v175 offset:32812
        ds_store_b32 v3, v175 offset:27648
        s_cmp_ge_u32 12, s13
        s_cbranch_scc1 .La_s2
        ds_store_b32 v9, v176 offset:32816
        ds_store_b32 v3, v176 offset:28672
        s_cmp_ge_u32 13, s13
        s_cbranch_scc1 .La_s2
        ds_store_b32 v9, v177 offset:32820
        ds_store_b32 v3, v177 offset:29696
        s_cmp_ge_u32 14, s13
        s_cbranch_scc1 .La_s2
        ds_store_b32 v9, v178 offset:32824
        ds_store_b32 v3, v178 offset:30720
        s_cmp_ge_u32 15, s13
        s_cbranch_scc1 .La_s2
        ds_store_b32 v9, v179 offset:32828
        ds_store_b32 v3, v179 offset:31744
.La_s2:
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        v_cmp_gt_u32 vcc_lo, 128, v0
        s_and_saveexec_b32 s35, vcc_lo
        s_cmp_ge_u32 0, s13
        s_cbranch_scc1 .La_sum128l
        ds_load_b32 v12, v3 offset:16384
        ds_load_b32 v13, v3 offset:16896
        s_cmp_ge_u32 1, s13
        s_cbranch_scc1 .La_sum128l
        ds_load_b32 v14, v3 offset:17408
        ds_load_b32 v15, v3 offset:17920
        s_cmp_ge_u32 2, s13
        s_cbranch_scc1 .La_sum128l
        ds_load_b32 v16, v3 offset:18432
        ds_load_b32 v17, v3 offset:18944
        s_cmp_ge_u32 3, s13
        s_cbranch_scc1 .La_sum128l
        ds_load_b32 v18, v3 offset:19456
        ds_load_b32 v19, v3 offset:19968
        s_cmp_ge_u32 4, s13
        s_cbranch_scc1 .La_sum128l
        ds_load_b32 v20, v3 offset:20480
        ds_load_b32 v21, v3 offset:20992
        s_cmp_ge_u32 5, s13
        s_cbranch_scc1 .La_sum128l
        ds_load_b32 v22, v3 offset:21504
        ds_load_b32 v23, v3 offset:22016
        s_cmp_ge_u32 6, s13
        s_cbranch_scc1 .La_sum128l
        ds_load_b32 v24, v3 offset:22528
        ds_load_b32 v25, v3 offset:23040
        s_cmp_ge_u32 7, s13
        s_cbranch_scc1 .La_sum128l
        ds_load_b32 v26, v3 offset:23552
        ds_load_b32 v27, v3 offset:24064
        s_cmp_ge_u32 8, s13
        s_cbranch_scc1 .La_sum128l
        ds_load_b32 v28, v3 offset:24576
        ds_load_b32 v29, v3 offset:25088
        s_cmp_ge_u32 9, s13
        s_cbranch_scc1 .La_sum128l
        ds_load_b32 v30, v3 offset:25600
        ds_load_b32 v31, v3 offset:26112
        s_cmp_ge_u32 10, s13
        s_cbranch_scc1 .La_sum128l
        ds_load_b32 v32, v3 offset:26624
        ds_load_b32 v33, v3 offset:27136
        s_cmp_ge_u32 11, s13
        s_cbranch_scc1 .La_sum128l
        ds_load_b32 v34, v3 offset:27648
        ds_load_b32 v35, v3 offset:28160
        s_cmp_ge_u32 12, s13
        s_cbranch_scc1 .La_sum128l
        ds_load_b32 v36, v3 offset:28672
        ds_load_b32 v37, v3 offset:29184
        s_cmp_ge_u32 13, s13
        s_cbranch_scc1 .La_sum128l
        ds_load_b32 v38, v3 offset:29696
        ds_load_b32 v39, v3 offset:30208
        s_cmp_ge_u32 14, s13
        s_cbranch_scc1 .La_sum128l
        ds_load_b32 v40, v3 offset:30720
        ds_load_b32 v41, v3 offset:31232
        s_cmp_ge_u32 15, s13
        s_cbranch_scc1 .La_sum128l
        ds_load_b32 v42, v3 offset:31744
        ds_load_b32 v43, v3 offset:32256
.La_sum128l:
        s_wait_dscnt 0x0
        s_cmp_ge_u32 0, s13
        s_cbranch_scc1 .La_sum128s
        v_add_f32 v12, v12, v13
        ds_store_b32 v3, v12 offset:16384
        s_cmp_ge_u32 1, s13
        s_cbranch_scc1 .La_sum128s
        v_add_f32 v14, v14, v15
        ds_store_b32 v3, v14 offset:17408
        s_cmp_ge_u32 2, s13
        s_cbranch_scc1 .La_sum128s
        v_add_f32 v16, v16, v17
        ds_store_b32 v3, v16 offset:18432
        s_cmp_ge_u32 3, s13
        s_cbranch_scc1 .La_sum128s
        v_add_f32 v18, v18, v19
        ds_store_b32 v3, v18 offset:19456
        s_cmp_ge_u32 4, s13
        s_cbranch_scc1 .La_sum128s
        v_add_f32 v20, v20, v21
        ds_store_b32 v3, v20 offset:20480
        s_cmp_ge_u32 5, s13
        s_cbranch_scc1 .La_sum128s
        v_add_f32 v22, v22, v23
        ds_store_b32 v3, v22 offset:21504
        s_cmp_ge_u32 6, s13
        s_cbranch_scc1 .La_sum128s
        v_add_f32 v24, v24, v25
        ds_store_b32 v3, v24 offset:22528
        s_cmp_ge_u32 7, s13
        s_cbranch_scc1 .La_sum128s
        v_add_f32 v26, v26, v27
        ds_store_b32 v3, v26 offset:23552
        s_cmp_ge_u32 8, s13
        s_cbranch_scc1 .La_sum128s
        v_add_f32 v28, v28, v29
        ds_store_b32 v3, v28 offset:24576
        s_cmp_ge_u32 9, s13
        s_cbranch_scc1 .La_sum128s
        v_add_f32 v30, v30, v31
        ds_store_b32 v3, v30 offset:25600
        s_cmp_ge_u32 10, s13
        s_cbranch_scc1 .La_sum128s
        v_add_f32 v32, v32, v33
        ds_store_b32 v3, v32 offset:26624
        s_cmp_ge_u32 11, s13
        s_cbranch_scc1 .La_sum128s
        v_add_f32 v34, v34, v35
        ds_store_b32 v3, v34 offset:27648
        s_cmp_ge_u32 12, s13
        s_cbranch_scc1 .La_sum128s
        v_add_f32 v36, v36, v37
        ds_store_b32 v3, v36 offset:28672
        s_cmp_ge_u32 13, s13
        s_cbranch_scc1 .La_sum128s
        v_add_f32 v38, v38, v39
        ds_store_b32 v3, v38 offset:29696
        s_cmp_ge_u32 14, s13
        s_cbranch_scc1 .La_sum128s
        v_add_f32 v40, v40, v41
        ds_store_b32 v3, v40 offset:30720
        s_cmp_ge_u32 15, s13
        s_cbranch_scc1 .La_sum128s
        v_add_f32 v42, v42, v43
        ds_store_b32 v3, v42 offset:31744
.La_sum128s:
        s_mov_b32 exec_lo, s35
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        v_cmp_gt_u32 vcc_lo, 64, v0
        s_and_saveexec_b32 s35, vcc_lo
        s_cmp_ge_u32 0, s13
        s_cbranch_scc1 .La_sum64l
        ds_load_b32 v12, v3 offset:16384
        ds_load_b32 v13, v3 offset:16640
        s_cmp_ge_u32 1, s13
        s_cbranch_scc1 .La_sum64l
        ds_load_b32 v14, v3 offset:17408
        ds_load_b32 v15, v3 offset:17664
        s_cmp_ge_u32 2, s13
        s_cbranch_scc1 .La_sum64l
        ds_load_b32 v16, v3 offset:18432
        ds_load_b32 v17, v3 offset:18688
        s_cmp_ge_u32 3, s13
        s_cbranch_scc1 .La_sum64l
        ds_load_b32 v18, v3 offset:19456
        ds_load_b32 v19, v3 offset:19712
        s_cmp_ge_u32 4, s13
        s_cbranch_scc1 .La_sum64l
        ds_load_b32 v20, v3 offset:20480
        ds_load_b32 v21, v3 offset:20736
        s_cmp_ge_u32 5, s13
        s_cbranch_scc1 .La_sum64l
        ds_load_b32 v22, v3 offset:21504
        ds_load_b32 v23, v3 offset:21760
        s_cmp_ge_u32 6, s13
        s_cbranch_scc1 .La_sum64l
        ds_load_b32 v24, v3 offset:22528
        ds_load_b32 v25, v3 offset:22784
        s_cmp_ge_u32 7, s13
        s_cbranch_scc1 .La_sum64l
        ds_load_b32 v26, v3 offset:23552
        ds_load_b32 v27, v3 offset:23808
        s_cmp_ge_u32 8, s13
        s_cbranch_scc1 .La_sum64l
        ds_load_b32 v28, v3 offset:24576
        ds_load_b32 v29, v3 offset:24832
        s_cmp_ge_u32 9, s13
        s_cbranch_scc1 .La_sum64l
        ds_load_b32 v30, v3 offset:25600
        ds_load_b32 v31, v3 offset:25856
        s_cmp_ge_u32 10, s13
        s_cbranch_scc1 .La_sum64l
        ds_load_b32 v32, v3 offset:26624
        ds_load_b32 v33, v3 offset:26880
        s_cmp_ge_u32 11, s13
        s_cbranch_scc1 .La_sum64l
        ds_load_b32 v34, v3 offset:27648
        ds_load_b32 v35, v3 offset:27904
        s_cmp_ge_u32 12, s13
        s_cbranch_scc1 .La_sum64l
        ds_load_b32 v36, v3 offset:28672
        ds_load_b32 v37, v3 offset:28928
        s_cmp_ge_u32 13, s13
        s_cbranch_scc1 .La_sum64l
        ds_load_b32 v38, v3 offset:29696
        ds_load_b32 v39, v3 offset:29952
        s_cmp_ge_u32 14, s13
        s_cbranch_scc1 .La_sum64l
        ds_load_b32 v40, v3 offset:30720
        ds_load_b32 v41, v3 offset:30976
        s_cmp_ge_u32 15, s13
        s_cbranch_scc1 .La_sum64l
        ds_load_b32 v42, v3 offset:31744
        ds_load_b32 v43, v3 offset:32000
.La_sum64l:
        s_wait_dscnt 0x0
        s_cmp_ge_u32 0, s13
        s_cbranch_scc1 .La_sum64s
        v_add_f32 v12, v12, v13
        ds_store_b32 v3, v12 offset:16384
        s_cmp_ge_u32 1, s13
        s_cbranch_scc1 .La_sum64s
        v_add_f32 v14, v14, v15
        ds_store_b32 v3, v14 offset:17408
        s_cmp_ge_u32 2, s13
        s_cbranch_scc1 .La_sum64s
        v_add_f32 v16, v16, v17
        ds_store_b32 v3, v16 offset:18432
        s_cmp_ge_u32 3, s13
        s_cbranch_scc1 .La_sum64s
        v_add_f32 v18, v18, v19
        ds_store_b32 v3, v18 offset:19456
        s_cmp_ge_u32 4, s13
        s_cbranch_scc1 .La_sum64s
        v_add_f32 v20, v20, v21
        ds_store_b32 v3, v20 offset:20480
        s_cmp_ge_u32 5, s13
        s_cbranch_scc1 .La_sum64s
        v_add_f32 v22, v22, v23
        ds_store_b32 v3, v22 offset:21504
        s_cmp_ge_u32 6, s13
        s_cbranch_scc1 .La_sum64s
        v_add_f32 v24, v24, v25
        ds_store_b32 v3, v24 offset:22528
        s_cmp_ge_u32 7, s13
        s_cbranch_scc1 .La_sum64s
        v_add_f32 v26, v26, v27
        ds_store_b32 v3, v26 offset:23552
        s_cmp_ge_u32 8, s13
        s_cbranch_scc1 .La_sum64s
        v_add_f32 v28, v28, v29
        ds_store_b32 v3, v28 offset:24576
        s_cmp_ge_u32 9, s13
        s_cbranch_scc1 .La_sum64s
        v_add_f32 v30, v30, v31
        ds_store_b32 v3, v30 offset:25600
        s_cmp_ge_u32 10, s13
        s_cbranch_scc1 .La_sum64s
        v_add_f32 v32, v32, v33
        ds_store_b32 v3, v32 offset:26624
        s_cmp_ge_u32 11, s13
        s_cbranch_scc1 .La_sum64s
        v_add_f32 v34, v34, v35
        ds_store_b32 v3, v34 offset:27648
        s_cmp_ge_u32 12, s13
        s_cbranch_scc1 .La_sum64s
        v_add_f32 v36, v36, v37
        ds_store_b32 v3, v36 offset:28672
        s_cmp_ge_u32 13, s13
        s_cbranch_scc1 .La_sum64s
        v_add_f32 v38, v38, v39
        ds_store_b32 v3, v38 offset:29696
        s_cmp_ge_u32 14, s13
        s_cbranch_scc1 .La_sum64s
        v_add_f32 v40, v40, v41
        ds_store_b32 v3, v40 offset:30720
        s_cmp_ge_u32 15, s13
        s_cbranch_scc1 .La_sum64s
        v_add_f32 v42, v42, v43
        ds_store_b32 v3, v42 offset:31744
.La_sum64s:
        s_mov_b32 exec_lo, s35
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        v_cmp_gt_u32 vcc_lo, 32, v0
        s_and_saveexec_b32 s35, vcc_lo
        s_cmp_ge_u32 0, s13
        s_cbranch_scc1 .La_sum32l
        ds_load_b32 v12, v3 offset:16384
        ds_load_b32 v13, v3 offset:16512
        s_cmp_ge_u32 1, s13
        s_cbranch_scc1 .La_sum32l
        ds_load_b32 v14, v3 offset:17408
        ds_load_b32 v15, v3 offset:17536
        s_cmp_ge_u32 2, s13
        s_cbranch_scc1 .La_sum32l
        ds_load_b32 v16, v3 offset:18432
        ds_load_b32 v17, v3 offset:18560
        s_cmp_ge_u32 3, s13
        s_cbranch_scc1 .La_sum32l
        ds_load_b32 v18, v3 offset:19456
        ds_load_b32 v19, v3 offset:19584
        s_cmp_ge_u32 4, s13
        s_cbranch_scc1 .La_sum32l
        ds_load_b32 v20, v3 offset:20480
        ds_load_b32 v21, v3 offset:20608
        s_cmp_ge_u32 5, s13
        s_cbranch_scc1 .La_sum32l
        ds_load_b32 v22, v3 offset:21504
        ds_load_b32 v23, v3 offset:21632
        s_cmp_ge_u32 6, s13
        s_cbranch_scc1 .La_sum32l
        ds_load_b32 v24, v3 offset:22528
        ds_load_b32 v25, v3 offset:22656
        s_cmp_ge_u32 7, s13
        s_cbranch_scc1 .La_sum32l
        ds_load_b32 v26, v3 offset:23552
        ds_load_b32 v27, v3 offset:23680
        s_cmp_ge_u32 8, s13
        s_cbranch_scc1 .La_sum32l
        ds_load_b32 v28, v3 offset:24576
        ds_load_b32 v29, v3 offset:24704
        s_cmp_ge_u32 9, s13
        s_cbranch_scc1 .La_sum32l
        ds_load_b32 v30, v3 offset:25600
        ds_load_b32 v31, v3 offset:25728
        s_cmp_ge_u32 10, s13
        s_cbranch_scc1 .La_sum32l
        ds_load_b32 v32, v3 offset:26624
        ds_load_b32 v33, v3 offset:26752
        s_cmp_ge_u32 11, s13
        s_cbranch_scc1 .La_sum32l
        ds_load_b32 v34, v3 offset:27648
        ds_load_b32 v35, v3 offset:27776
        s_cmp_ge_u32 12, s13
        s_cbranch_scc1 .La_sum32l
        ds_load_b32 v36, v3 offset:28672
        ds_load_b32 v37, v3 offset:28800
        s_cmp_ge_u32 13, s13
        s_cbranch_scc1 .La_sum32l
        ds_load_b32 v38, v3 offset:29696
        ds_load_b32 v39, v3 offset:29824
        s_cmp_ge_u32 14, s13
        s_cbranch_scc1 .La_sum32l
        ds_load_b32 v40, v3 offset:30720
        ds_load_b32 v41, v3 offset:30848
        s_cmp_ge_u32 15, s13
        s_cbranch_scc1 .La_sum32l
        ds_load_b32 v42, v3 offset:31744
        ds_load_b32 v43, v3 offset:31872
.La_sum32l:
        s_wait_dscnt 0x0
        s_cmp_ge_u32 0, s13
        s_cbranch_scc1 .La_sum32s
        v_add_f32 v12, v12, v13
        ds_store_b32 v3, v12 offset:16384
        s_cmp_ge_u32 1, s13
        s_cbranch_scc1 .La_sum32s
        v_add_f32 v14, v14, v15
        ds_store_b32 v3, v14 offset:17408
        s_cmp_ge_u32 2, s13
        s_cbranch_scc1 .La_sum32s
        v_add_f32 v16, v16, v17
        ds_store_b32 v3, v16 offset:18432
        s_cmp_ge_u32 3, s13
        s_cbranch_scc1 .La_sum32s
        v_add_f32 v18, v18, v19
        ds_store_b32 v3, v18 offset:19456
        s_cmp_ge_u32 4, s13
        s_cbranch_scc1 .La_sum32s
        v_add_f32 v20, v20, v21
        ds_store_b32 v3, v20 offset:20480
        s_cmp_ge_u32 5, s13
        s_cbranch_scc1 .La_sum32s
        v_add_f32 v22, v22, v23
        ds_store_b32 v3, v22 offset:21504
        s_cmp_ge_u32 6, s13
        s_cbranch_scc1 .La_sum32s
        v_add_f32 v24, v24, v25
        ds_store_b32 v3, v24 offset:22528
        s_cmp_ge_u32 7, s13
        s_cbranch_scc1 .La_sum32s
        v_add_f32 v26, v26, v27
        ds_store_b32 v3, v26 offset:23552
        s_cmp_ge_u32 8, s13
        s_cbranch_scc1 .La_sum32s
        v_add_f32 v28, v28, v29
        ds_store_b32 v3, v28 offset:24576
        s_cmp_ge_u32 9, s13
        s_cbranch_scc1 .La_sum32s
        v_add_f32 v30, v30, v31
        ds_store_b32 v3, v30 offset:25600
        s_cmp_ge_u32 10, s13
        s_cbranch_scc1 .La_sum32s
        v_add_f32 v32, v32, v33
        ds_store_b32 v3, v32 offset:26624
        s_cmp_ge_u32 11, s13
        s_cbranch_scc1 .La_sum32s
        v_add_f32 v34, v34, v35
        ds_store_b32 v3, v34 offset:27648
        s_cmp_ge_u32 12, s13
        s_cbranch_scc1 .La_sum32s
        v_add_f32 v36, v36, v37
        ds_store_b32 v3, v36 offset:28672
        s_cmp_ge_u32 13, s13
        s_cbranch_scc1 .La_sum32s
        v_add_f32 v38, v38, v39
        ds_store_b32 v3, v38 offset:29696
        s_cmp_ge_u32 14, s13
        s_cbranch_scc1 .La_sum32s
        v_add_f32 v40, v40, v41
        ds_store_b32 v3, v40 offset:30720
        s_cmp_ge_u32 15, s13
        s_cbranch_scc1 .La_sum32s
        v_add_f32 v42, v42, v43
        ds_store_b32 v3, v42 offset:31744
.La_sum32s:
        s_mov_b32 exec_lo, s35
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        v_cmp_gt_u32 vcc_lo, 16, v0
        s_and_saveexec_b32 s35, vcc_lo
        s_cmp_ge_u32 0, s13
        s_cbranch_scc1 .La_sum16l
        ds_load_b32 v12, v3 offset:16384
        ds_load_b32 v13, v3 offset:16448
        s_cmp_ge_u32 1, s13
        s_cbranch_scc1 .La_sum16l
        ds_load_b32 v14, v3 offset:17408
        ds_load_b32 v15, v3 offset:17472
        s_cmp_ge_u32 2, s13
        s_cbranch_scc1 .La_sum16l
        ds_load_b32 v16, v3 offset:18432
        ds_load_b32 v17, v3 offset:18496
        s_cmp_ge_u32 3, s13
        s_cbranch_scc1 .La_sum16l
        ds_load_b32 v18, v3 offset:19456
        ds_load_b32 v19, v3 offset:19520
        s_cmp_ge_u32 4, s13
        s_cbranch_scc1 .La_sum16l
        ds_load_b32 v20, v3 offset:20480
        ds_load_b32 v21, v3 offset:20544
        s_cmp_ge_u32 5, s13
        s_cbranch_scc1 .La_sum16l
        ds_load_b32 v22, v3 offset:21504
        ds_load_b32 v23, v3 offset:21568
        s_cmp_ge_u32 6, s13
        s_cbranch_scc1 .La_sum16l
        ds_load_b32 v24, v3 offset:22528
        ds_load_b32 v25, v3 offset:22592
        s_cmp_ge_u32 7, s13
        s_cbranch_scc1 .La_sum16l
        ds_load_b32 v26, v3 offset:23552
        ds_load_b32 v27, v3 offset:23616
        s_cmp_ge_u32 8, s13
        s_cbranch_scc1 .La_sum16l
        ds_load_b32 v28, v3 offset:24576
        ds_load_b32 v29, v3 offset:24640
        s_cmp_ge_u32 9, s13
        s_cbranch_scc1 .La_sum16l
        ds_load_b32 v30, v3 offset:25600
        ds_load_b32 v31, v3 offset:25664
        s_cmp_ge_u32 10, s13
        s_cbranch_scc1 .La_sum16l
        ds_load_b32 v32, v3 offset:26624
        ds_load_b32 v33, v3 offset:26688
        s_cmp_ge_u32 11, s13
        s_cbranch_scc1 .La_sum16l
        ds_load_b32 v34, v3 offset:27648
        ds_load_b32 v35, v3 offset:27712
        s_cmp_ge_u32 12, s13
        s_cbranch_scc1 .La_sum16l
        ds_load_b32 v36, v3 offset:28672
        ds_load_b32 v37, v3 offset:28736
        s_cmp_ge_u32 13, s13
        s_cbranch_scc1 .La_sum16l
        ds_load_b32 v38, v3 offset:29696
        ds_load_b32 v39, v3 offset:29760
        s_cmp_ge_u32 14, s13
        s_cbranch_scc1 .La_sum16l
        ds_load_b32 v40, v3 offset:30720
        ds_load_b32 v41, v3 offset:30784
        s_cmp_ge_u32 15, s13
        s_cbranch_scc1 .La_sum16l
        ds_load_b32 v42, v3 offset:31744
        ds_load_b32 v43, v3 offset:31808
.La_sum16l:
        s_wait_dscnt 0x0
        s_cmp_ge_u32 0, s13
        s_cbranch_scc1 .La_sum16s
        v_add_f32 v12, v12, v13
        ds_store_b32 v3, v12 offset:16384
        s_cmp_ge_u32 1, s13
        s_cbranch_scc1 .La_sum16s
        v_add_f32 v14, v14, v15
        ds_store_b32 v3, v14 offset:17408
        s_cmp_ge_u32 2, s13
        s_cbranch_scc1 .La_sum16s
        v_add_f32 v16, v16, v17
        ds_store_b32 v3, v16 offset:18432
        s_cmp_ge_u32 3, s13
        s_cbranch_scc1 .La_sum16s
        v_add_f32 v18, v18, v19
        ds_store_b32 v3, v18 offset:19456
        s_cmp_ge_u32 4, s13
        s_cbranch_scc1 .La_sum16s
        v_add_f32 v20, v20, v21
        ds_store_b32 v3, v20 offset:20480
        s_cmp_ge_u32 5, s13
        s_cbranch_scc1 .La_sum16s
        v_add_f32 v22, v22, v23
        ds_store_b32 v3, v22 offset:21504
        s_cmp_ge_u32 6, s13
        s_cbranch_scc1 .La_sum16s
        v_add_f32 v24, v24, v25
        ds_store_b32 v3, v24 offset:22528
        s_cmp_ge_u32 7, s13
        s_cbranch_scc1 .La_sum16s
        v_add_f32 v26, v26, v27
        ds_store_b32 v3, v26 offset:23552
        s_cmp_ge_u32 8, s13
        s_cbranch_scc1 .La_sum16s
        v_add_f32 v28, v28, v29
        ds_store_b32 v3, v28 offset:24576
        s_cmp_ge_u32 9, s13
        s_cbranch_scc1 .La_sum16s
        v_add_f32 v30, v30, v31
        ds_store_b32 v3, v30 offset:25600
        s_cmp_ge_u32 10, s13
        s_cbranch_scc1 .La_sum16s
        v_add_f32 v32, v32, v33
        ds_store_b32 v3, v32 offset:26624
        s_cmp_ge_u32 11, s13
        s_cbranch_scc1 .La_sum16s
        v_add_f32 v34, v34, v35
        ds_store_b32 v3, v34 offset:27648
        s_cmp_ge_u32 12, s13
        s_cbranch_scc1 .La_sum16s
        v_add_f32 v36, v36, v37
        ds_store_b32 v3, v36 offset:28672
        s_cmp_ge_u32 13, s13
        s_cbranch_scc1 .La_sum16s
        v_add_f32 v38, v38, v39
        ds_store_b32 v3, v38 offset:29696
        s_cmp_ge_u32 14, s13
        s_cbranch_scc1 .La_sum16s
        v_add_f32 v40, v40, v41
        ds_store_b32 v3, v40 offset:30720
        s_cmp_ge_u32 15, s13
        s_cbranch_scc1 .La_sum16s
        v_add_f32 v42, v42, v43
        ds_store_b32 v3, v42 offset:31744
.La_sum16s:
        s_mov_b32 exec_lo, s35
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        v_cmp_gt_u32 vcc_lo, 8, v0
        s_and_saveexec_b32 s35, vcc_lo
        s_cmp_ge_u32 0, s13
        s_cbranch_scc1 .La_sum8l
        ds_load_b32 v12, v3 offset:16384
        ds_load_b32 v13, v3 offset:16416
        s_cmp_ge_u32 1, s13
        s_cbranch_scc1 .La_sum8l
        ds_load_b32 v14, v3 offset:17408
        ds_load_b32 v15, v3 offset:17440
        s_cmp_ge_u32 2, s13
        s_cbranch_scc1 .La_sum8l
        ds_load_b32 v16, v3 offset:18432
        ds_load_b32 v17, v3 offset:18464
        s_cmp_ge_u32 3, s13
        s_cbranch_scc1 .La_sum8l
        ds_load_b32 v18, v3 offset:19456
        ds_load_b32 v19, v3 offset:19488
        s_cmp_ge_u32 4, s13
        s_cbranch_scc1 .La_sum8l
        ds_load_b32 v20, v3 offset:20480
        ds_load_b32 v21, v3 offset:20512
        s_cmp_ge_u32 5, s13
        s_cbranch_scc1 .La_sum8l
        ds_load_b32 v22, v3 offset:21504
        ds_load_b32 v23, v3 offset:21536
        s_cmp_ge_u32 6, s13
        s_cbranch_scc1 .La_sum8l
        ds_load_b32 v24, v3 offset:22528
        ds_load_b32 v25, v3 offset:22560
        s_cmp_ge_u32 7, s13
        s_cbranch_scc1 .La_sum8l
        ds_load_b32 v26, v3 offset:23552
        ds_load_b32 v27, v3 offset:23584
        s_cmp_ge_u32 8, s13
        s_cbranch_scc1 .La_sum8l
        ds_load_b32 v28, v3 offset:24576
        ds_load_b32 v29, v3 offset:24608
        s_cmp_ge_u32 9, s13
        s_cbranch_scc1 .La_sum8l
        ds_load_b32 v30, v3 offset:25600
        ds_load_b32 v31, v3 offset:25632
        s_cmp_ge_u32 10, s13
        s_cbranch_scc1 .La_sum8l
        ds_load_b32 v32, v3 offset:26624
        ds_load_b32 v33, v3 offset:26656
        s_cmp_ge_u32 11, s13
        s_cbranch_scc1 .La_sum8l
        ds_load_b32 v34, v3 offset:27648
        ds_load_b32 v35, v3 offset:27680
        s_cmp_ge_u32 12, s13
        s_cbranch_scc1 .La_sum8l
        ds_load_b32 v36, v3 offset:28672
        ds_load_b32 v37, v3 offset:28704
        s_cmp_ge_u32 13, s13
        s_cbranch_scc1 .La_sum8l
        ds_load_b32 v38, v3 offset:29696
        ds_load_b32 v39, v3 offset:29728
        s_cmp_ge_u32 14, s13
        s_cbranch_scc1 .La_sum8l
        ds_load_b32 v40, v3 offset:30720
        ds_load_b32 v41, v3 offset:30752
        s_cmp_ge_u32 15, s13
        s_cbranch_scc1 .La_sum8l
        ds_load_b32 v42, v3 offset:31744
        ds_load_b32 v43, v3 offset:31776
.La_sum8l:
        s_wait_dscnt 0x0
        s_cmp_ge_u32 0, s13
        s_cbranch_scc1 .La_sum8s
        v_add_f32 v12, v12, v13
        ds_store_b32 v3, v12 offset:16384
        s_cmp_ge_u32 1, s13
        s_cbranch_scc1 .La_sum8s
        v_add_f32 v14, v14, v15
        ds_store_b32 v3, v14 offset:17408
        s_cmp_ge_u32 2, s13
        s_cbranch_scc1 .La_sum8s
        v_add_f32 v16, v16, v17
        ds_store_b32 v3, v16 offset:18432
        s_cmp_ge_u32 3, s13
        s_cbranch_scc1 .La_sum8s
        v_add_f32 v18, v18, v19
        ds_store_b32 v3, v18 offset:19456
        s_cmp_ge_u32 4, s13
        s_cbranch_scc1 .La_sum8s
        v_add_f32 v20, v20, v21
        ds_store_b32 v3, v20 offset:20480
        s_cmp_ge_u32 5, s13
        s_cbranch_scc1 .La_sum8s
        v_add_f32 v22, v22, v23
        ds_store_b32 v3, v22 offset:21504
        s_cmp_ge_u32 6, s13
        s_cbranch_scc1 .La_sum8s
        v_add_f32 v24, v24, v25
        ds_store_b32 v3, v24 offset:22528
        s_cmp_ge_u32 7, s13
        s_cbranch_scc1 .La_sum8s
        v_add_f32 v26, v26, v27
        ds_store_b32 v3, v26 offset:23552
        s_cmp_ge_u32 8, s13
        s_cbranch_scc1 .La_sum8s
        v_add_f32 v28, v28, v29
        ds_store_b32 v3, v28 offset:24576
        s_cmp_ge_u32 9, s13
        s_cbranch_scc1 .La_sum8s
        v_add_f32 v30, v30, v31
        ds_store_b32 v3, v30 offset:25600
        s_cmp_ge_u32 10, s13
        s_cbranch_scc1 .La_sum8s
        v_add_f32 v32, v32, v33
        ds_store_b32 v3, v32 offset:26624
        s_cmp_ge_u32 11, s13
        s_cbranch_scc1 .La_sum8s
        v_add_f32 v34, v34, v35
        ds_store_b32 v3, v34 offset:27648
        s_cmp_ge_u32 12, s13
        s_cbranch_scc1 .La_sum8s
        v_add_f32 v36, v36, v37
        ds_store_b32 v3, v36 offset:28672
        s_cmp_ge_u32 13, s13
        s_cbranch_scc1 .La_sum8s
        v_add_f32 v38, v38, v39
        ds_store_b32 v3, v38 offset:29696
        s_cmp_ge_u32 14, s13
        s_cbranch_scc1 .La_sum8s
        v_add_f32 v40, v40, v41
        ds_store_b32 v3, v40 offset:30720
        s_cmp_ge_u32 15, s13
        s_cbranch_scc1 .La_sum8s
        v_add_f32 v42, v42, v43
        ds_store_b32 v3, v42 offset:31744
.La_sum8s:
        s_mov_b32 exec_lo, s35
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        v_cmp_gt_u32 vcc_lo, 4, v0
        s_and_saveexec_b32 s35, vcc_lo
        s_cmp_ge_u32 0, s13
        s_cbranch_scc1 .La_sum4l
        ds_load_b32 v12, v3 offset:16384
        ds_load_b32 v13, v3 offset:16400
        s_cmp_ge_u32 1, s13
        s_cbranch_scc1 .La_sum4l
        ds_load_b32 v14, v3 offset:17408
        ds_load_b32 v15, v3 offset:17424
        s_cmp_ge_u32 2, s13
        s_cbranch_scc1 .La_sum4l
        ds_load_b32 v16, v3 offset:18432
        ds_load_b32 v17, v3 offset:18448
        s_cmp_ge_u32 3, s13
        s_cbranch_scc1 .La_sum4l
        ds_load_b32 v18, v3 offset:19456
        ds_load_b32 v19, v3 offset:19472
        s_cmp_ge_u32 4, s13
        s_cbranch_scc1 .La_sum4l
        ds_load_b32 v20, v3 offset:20480
        ds_load_b32 v21, v3 offset:20496
        s_cmp_ge_u32 5, s13
        s_cbranch_scc1 .La_sum4l
        ds_load_b32 v22, v3 offset:21504
        ds_load_b32 v23, v3 offset:21520
        s_cmp_ge_u32 6, s13
        s_cbranch_scc1 .La_sum4l
        ds_load_b32 v24, v3 offset:22528
        ds_load_b32 v25, v3 offset:22544
        s_cmp_ge_u32 7, s13
        s_cbranch_scc1 .La_sum4l
        ds_load_b32 v26, v3 offset:23552
        ds_load_b32 v27, v3 offset:23568
        s_cmp_ge_u32 8, s13
        s_cbranch_scc1 .La_sum4l
        ds_load_b32 v28, v3 offset:24576
        ds_load_b32 v29, v3 offset:24592
        s_cmp_ge_u32 9, s13
        s_cbranch_scc1 .La_sum4l
        ds_load_b32 v30, v3 offset:25600
        ds_load_b32 v31, v3 offset:25616
        s_cmp_ge_u32 10, s13
        s_cbranch_scc1 .La_sum4l
        ds_load_b32 v32, v3 offset:26624
        ds_load_b32 v33, v3 offset:26640
        s_cmp_ge_u32 11, s13
        s_cbranch_scc1 .La_sum4l
        ds_load_b32 v34, v3 offset:27648
        ds_load_b32 v35, v3 offset:27664
        s_cmp_ge_u32 12, s13
        s_cbranch_scc1 .La_sum4l
        ds_load_b32 v36, v3 offset:28672
        ds_load_b32 v37, v3 offset:28688
        s_cmp_ge_u32 13, s13
        s_cbranch_scc1 .La_sum4l
        ds_load_b32 v38, v3 offset:29696
        ds_load_b32 v39, v3 offset:29712
        s_cmp_ge_u32 14, s13
        s_cbranch_scc1 .La_sum4l
        ds_load_b32 v40, v3 offset:30720
        ds_load_b32 v41, v3 offset:30736
        s_cmp_ge_u32 15, s13
        s_cbranch_scc1 .La_sum4l
        ds_load_b32 v42, v3 offset:31744
        ds_load_b32 v43, v3 offset:31760
.La_sum4l:
        s_wait_dscnt 0x0
        s_cmp_ge_u32 0, s13
        s_cbranch_scc1 .La_sum4s
        v_add_f32 v12, v12, v13
        ds_store_b32 v3, v12 offset:16384
        s_cmp_ge_u32 1, s13
        s_cbranch_scc1 .La_sum4s
        v_add_f32 v14, v14, v15
        ds_store_b32 v3, v14 offset:17408
        s_cmp_ge_u32 2, s13
        s_cbranch_scc1 .La_sum4s
        v_add_f32 v16, v16, v17
        ds_store_b32 v3, v16 offset:18432
        s_cmp_ge_u32 3, s13
        s_cbranch_scc1 .La_sum4s
        v_add_f32 v18, v18, v19
        ds_store_b32 v3, v18 offset:19456
        s_cmp_ge_u32 4, s13
        s_cbranch_scc1 .La_sum4s
        v_add_f32 v20, v20, v21
        ds_store_b32 v3, v20 offset:20480
        s_cmp_ge_u32 5, s13
        s_cbranch_scc1 .La_sum4s
        v_add_f32 v22, v22, v23
        ds_store_b32 v3, v22 offset:21504
        s_cmp_ge_u32 6, s13
        s_cbranch_scc1 .La_sum4s
        v_add_f32 v24, v24, v25
        ds_store_b32 v3, v24 offset:22528
        s_cmp_ge_u32 7, s13
        s_cbranch_scc1 .La_sum4s
        v_add_f32 v26, v26, v27
        ds_store_b32 v3, v26 offset:23552
        s_cmp_ge_u32 8, s13
        s_cbranch_scc1 .La_sum4s
        v_add_f32 v28, v28, v29
        ds_store_b32 v3, v28 offset:24576
        s_cmp_ge_u32 9, s13
        s_cbranch_scc1 .La_sum4s
        v_add_f32 v30, v30, v31
        ds_store_b32 v3, v30 offset:25600
        s_cmp_ge_u32 10, s13
        s_cbranch_scc1 .La_sum4s
        v_add_f32 v32, v32, v33
        ds_store_b32 v3, v32 offset:26624
        s_cmp_ge_u32 11, s13
        s_cbranch_scc1 .La_sum4s
        v_add_f32 v34, v34, v35
        ds_store_b32 v3, v34 offset:27648
        s_cmp_ge_u32 12, s13
        s_cbranch_scc1 .La_sum4s
        v_add_f32 v36, v36, v37
        ds_store_b32 v3, v36 offset:28672
        s_cmp_ge_u32 13, s13
        s_cbranch_scc1 .La_sum4s
        v_add_f32 v38, v38, v39
        ds_store_b32 v3, v38 offset:29696
        s_cmp_ge_u32 14, s13
        s_cbranch_scc1 .La_sum4s
        v_add_f32 v40, v40, v41
        ds_store_b32 v3, v40 offset:30720
        s_cmp_ge_u32 15, s13
        s_cbranch_scc1 .La_sum4s
        v_add_f32 v42, v42, v43
        ds_store_b32 v3, v42 offset:31744
.La_sum4s:
        s_mov_b32 exec_lo, s35
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        v_cmp_gt_u32 vcc_lo, 2, v0
        s_and_saveexec_b32 s35, vcc_lo
        s_cmp_ge_u32 0, s13
        s_cbranch_scc1 .La_sum2l
        ds_load_b32 v12, v3 offset:16384
        ds_load_b32 v13, v3 offset:16392
        s_cmp_ge_u32 1, s13
        s_cbranch_scc1 .La_sum2l
        ds_load_b32 v14, v3 offset:17408
        ds_load_b32 v15, v3 offset:17416
        s_cmp_ge_u32 2, s13
        s_cbranch_scc1 .La_sum2l
        ds_load_b32 v16, v3 offset:18432
        ds_load_b32 v17, v3 offset:18440
        s_cmp_ge_u32 3, s13
        s_cbranch_scc1 .La_sum2l
        ds_load_b32 v18, v3 offset:19456
        ds_load_b32 v19, v3 offset:19464
        s_cmp_ge_u32 4, s13
        s_cbranch_scc1 .La_sum2l
        ds_load_b32 v20, v3 offset:20480
        ds_load_b32 v21, v3 offset:20488
        s_cmp_ge_u32 5, s13
        s_cbranch_scc1 .La_sum2l
        ds_load_b32 v22, v3 offset:21504
        ds_load_b32 v23, v3 offset:21512
        s_cmp_ge_u32 6, s13
        s_cbranch_scc1 .La_sum2l
        ds_load_b32 v24, v3 offset:22528
        ds_load_b32 v25, v3 offset:22536
        s_cmp_ge_u32 7, s13
        s_cbranch_scc1 .La_sum2l
        ds_load_b32 v26, v3 offset:23552
        ds_load_b32 v27, v3 offset:23560
        s_cmp_ge_u32 8, s13
        s_cbranch_scc1 .La_sum2l
        ds_load_b32 v28, v3 offset:24576
        ds_load_b32 v29, v3 offset:24584
        s_cmp_ge_u32 9, s13
        s_cbranch_scc1 .La_sum2l
        ds_load_b32 v30, v3 offset:25600
        ds_load_b32 v31, v3 offset:25608
        s_cmp_ge_u32 10, s13
        s_cbranch_scc1 .La_sum2l
        ds_load_b32 v32, v3 offset:26624
        ds_load_b32 v33, v3 offset:26632
        s_cmp_ge_u32 11, s13
        s_cbranch_scc1 .La_sum2l
        ds_load_b32 v34, v3 offset:27648
        ds_load_b32 v35, v3 offset:27656
        s_cmp_ge_u32 12, s13
        s_cbranch_scc1 .La_sum2l
        ds_load_b32 v36, v3 offset:28672
        ds_load_b32 v37, v3 offset:28680
        s_cmp_ge_u32 13, s13
        s_cbranch_scc1 .La_sum2l
        ds_load_b32 v38, v3 offset:29696
        ds_load_b32 v39, v3 offset:29704
        s_cmp_ge_u32 14, s13
        s_cbranch_scc1 .La_sum2l
        ds_load_b32 v40, v3 offset:30720
        ds_load_b32 v41, v3 offset:30728
        s_cmp_ge_u32 15, s13
        s_cbranch_scc1 .La_sum2l
        ds_load_b32 v42, v3 offset:31744
        ds_load_b32 v43, v3 offset:31752
.La_sum2l:
        s_wait_dscnt 0x0
        s_cmp_ge_u32 0, s13
        s_cbranch_scc1 .La_sum2s
        v_add_f32 v12, v12, v13
        ds_store_b32 v3, v12 offset:16384
        s_cmp_ge_u32 1, s13
        s_cbranch_scc1 .La_sum2s
        v_add_f32 v14, v14, v15
        ds_store_b32 v3, v14 offset:17408
        s_cmp_ge_u32 2, s13
        s_cbranch_scc1 .La_sum2s
        v_add_f32 v16, v16, v17
        ds_store_b32 v3, v16 offset:18432
        s_cmp_ge_u32 3, s13
        s_cbranch_scc1 .La_sum2s
        v_add_f32 v18, v18, v19
        ds_store_b32 v3, v18 offset:19456
        s_cmp_ge_u32 4, s13
        s_cbranch_scc1 .La_sum2s
        v_add_f32 v20, v20, v21
        ds_store_b32 v3, v20 offset:20480
        s_cmp_ge_u32 5, s13
        s_cbranch_scc1 .La_sum2s
        v_add_f32 v22, v22, v23
        ds_store_b32 v3, v22 offset:21504
        s_cmp_ge_u32 6, s13
        s_cbranch_scc1 .La_sum2s
        v_add_f32 v24, v24, v25
        ds_store_b32 v3, v24 offset:22528
        s_cmp_ge_u32 7, s13
        s_cbranch_scc1 .La_sum2s
        v_add_f32 v26, v26, v27
        ds_store_b32 v3, v26 offset:23552
        s_cmp_ge_u32 8, s13
        s_cbranch_scc1 .La_sum2s
        v_add_f32 v28, v28, v29
        ds_store_b32 v3, v28 offset:24576
        s_cmp_ge_u32 9, s13
        s_cbranch_scc1 .La_sum2s
        v_add_f32 v30, v30, v31
        ds_store_b32 v3, v30 offset:25600
        s_cmp_ge_u32 10, s13
        s_cbranch_scc1 .La_sum2s
        v_add_f32 v32, v32, v33
        ds_store_b32 v3, v32 offset:26624
        s_cmp_ge_u32 11, s13
        s_cbranch_scc1 .La_sum2s
        v_add_f32 v34, v34, v35
        ds_store_b32 v3, v34 offset:27648
        s_cmp_ge_u32 12, s13
        s_cbranch_scc1 .La_sum2s
        v_add_f32 v36, v36, v37
        ds_store_b32 v3, v36 offset:28672
        s_cmp_ge_u32 13, s13
        s_cbranch_scc1 .La_sum2s
        v_add_f32 v38, v38, v39
        ds_store_b32 v3, v38 offset:29696
        s_cmp_ge_u32 14, s13
        s_cbranch_scc1 .La_sum2s
        v_add_f32 v40, v40, v41
        ds_store_b32 v3, v40 offset:30720
        s_cmp_ge_u32 15, s13
        s_cbranch_scc1 .La_sum2s
        v_add_f32 v42, v42, v43
        ds_store_b32 v3, v42 offset:31744
.La_sum2s:
        s_mov_b32 exec_lo, s35
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        v_cmp_gt_u32 vcc_lo, 1, v0
        s_and_saveexec_b32 s35, vcc_lo
        s_cmp_ge_u32 0, s13
        s_cbranch_scc1 .La_sum1l
        ds_load_b32 v12, v3 offset:16384
        ds_load_b32 v13, v3 offset:16388
        s_cmp_ge_u32 1, s13
        s_cbranch_scc1 .La_sum1l
        ds_load_b32 v14, v3 offset:17408
        ds_load_b32 v15, v3 offset:17412
        s_cmp_ge_u32 2, s13
        s_cbranch_scc1 .La_sum1l
        ds_load_b32 v16, v3 offset:18432
        ds_load_b32 v17, v3 offset:18436
        s_cmp_ge_u32 3, s13
        s_cbranch_scc1 .La_sum1l
        ds_load_b32 v18, v3 offset:19456
        ds_load_b32 v19, v3 offset:19460
        s_cmp_ge_u32 4, s13
        s_cbranch_scc1 .La_sum1l
        ds_load_b32 v20, v3 offset:20480
        ds_load_b32 v21, v3 offset:20484
        s_cmp_ge_u32 5, s13
        s_cbranch_scc1 .La_sum1l
        ds_load_b32 v22, v3 offset:21504
        ds_load_b32 v23, v3 offset:21508
        s_cmp_ge_u32 6, s13
        s_cbranch_scc1 .La_sum1l
        ds_load_b32 v24, v3 offset:22528
        ds_load_b32 v25, v3 offset:22532
        s_cmp_ge_u32 7, s13
        s_cbranch_scc1 .La_sum1l
        ds_load_b32 v26, v3 offset:23552
        ds_load_b32 v27, v3 offset:23556
        s_cmp_ge_u32 8, s13
        s_cbranch_scc1 .La_sum1l
        ds_load_b32 v28, v3 offset:24576
        ds_load_b32 v29, v3 offset:24580
        s_cmp_ge_u32 9, s13
        s_cbranch_scc1 .La_sum1l
        ds_load_b32 v30, v3 offset:25600
        ds_load_b32 v31, v3 offset:25604
        s_cmp_ge_u32 10, s13
        s_cbranch_scc1 .La_sum1l
        ds_load_b32 v32, v3 offset:26624
        ds_load_b32 v33, v3 offset:26628
        s_cmp_ge_u32 11, s13
        s_cbranch_scc1 .La_sum1l
        ds_load_b32 v34, v3 offset:27648
        ds_load_b32 v35, v3 offset:27652
        s_cmp_ge_u32 12, s13
        s_cbranch_scc1 .La_sum1l
        ds_load_b32 v36, v3 offset:28672
        ds_load_b32 v37, v3 offset:28676
        s_cmp_ge_u32 13, s13
        s_cbranch_scc1 .La_sum1l
        ds_load_b32 v38, v3 offset:29696
        ds_load_b32 v39, v3 offset:29700
        s_cmp_ge_u32 14, s13
        s_cbranch_scc1 .La_sum1l
        ds_load_b32 v40, v3 offset:30720
        ds_load_b32 v41, v3 offset:30724
        s_cmp_ge_u32 15, s13
        s_cbranch_scc1 .La_sum1l
        ds_load_b32 v42, v3 offset:31744
        ds_load_b32 v43, v3 offset:31748
.La_sum1l:
        s_wait_dscnt 0x0
        s_cmp_ge_u32 0, s13
        s_cbranch_scc1 .La_sum1s
        v_add_f32 v12, v12, v13
        ds_store_b32 v3, v12 offset:16384
        s_cmp_ge_u32 1, s13
        s_cbranch_scc1 .La_sum1s
        v_add_f32 v14, v14, v15
        ds_store_b32 v3, v14 offset:17408
        s_cmp_ge_u32 2, s13
        s_cbranch_scc1 .La_sum1s
        v_add_f32 v16, v16, v17
        ds_store_b32 v3, v16 offset:18432
        s_cmp_ge_u32 3, s13
        s_cbranch_scc1 .La_sum1s
        v_add_f32 v18, v18, v19
        ds_store_b32 v3, v18 offset:19456
        s_cmp_ge_u32 4, s13
        s_cbranch_scc1 .La_sum1s
        v_add_f32 v20, v20, v21
        ds_store_b32 v3, v20 offset:20480
        s_cmp_ge_u32 5, s13
        s_cbranch_scc1 .La_sum1s
        v_add_f32 v22, v22, v23
        ds_store_b32 v3, v22 offset:21504
        s_cmp_ge_u32 6, s13
        s_cbranch_scc1 .La_sum1s
        v_add_f32 v24, v24, v25
        ds_store_b32 v3, v24 offset:22528
        s_cmp_ge_u32 7, s13
        s_cbranch_scc1 .La_sum1s
        v_add_f32 v26, v26, v27
        ds_store_b32 v3, v26 offset:23552
        s_cmp_ge_u32 8, s13
        s_cbranch_scc1 .La_sum1s
        v_add_f32 v28, v28, v29
        ds_store_b32 v3, v28 offset:24576
        s_cmp_ge_u32 9, s13
        s_cbranch_scc1 .La_sum1s
        v_add_f32 v30, v30, v31
        ds_store_b32 v3, v30 offset:25600
        s_cmp_ge_u32 10, s13
        s_cbranch_scc1 .La_sum1s
        v_add_f32 v32, v32, v33
        ds_store_b32 v3, v32 offset:26624
        s_cmp_ge_u32 11, s13
        s_cbranch_scc1 .La_sum1s
        v_add_f32 v34, v34, v35
        ds_store_b32 v3, v34 offset:27648
        s_cmp_ge_u32 12, s13
        s_cbranch_scc1 .La_sum1s
        v_add_f32 v36, v36, v37
        ds_store_b32 v3, v36 offset:28672
        s_cmp_ge_u32 13, s13
        s_cbranch_scc1 .La_sum1s
        v_add_f32 v38, v38, v39
        ds_store_b32 v3, v38 offset:29696
        s_cmp_ge_u32 14, s13
        s_cbranch_scc1 .La_sum1s
        v_add_f32 v40, v40, v41
        ds_store_b32 v3, v40 offset:30720
        s_cmp_ge_u32 15, s13
        s_cbranch_scc1 .La_sum1s
        v_add_f32 v42, v42, v43
        ds_store_b32 v3, v42 offset:31744
.La_sum1s:
        s_mov_b32 exec_lo, s35
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        s_cmp_ge_u32 0, s13
        s_cbranch_scc1 .La_l
        ds_load_b32 v11, v4 offset:16384
        s_wait_dscnt 0x0
        v_add_f32 v132, v132, v11
        s_cmp_ge_u32 1, s13
        s_cbranch_scc1 .La_l
        ds_load_b32 v11, v4 offset:17408
        s_wait_dscnt 0x0
        v_add_f32 v133, v133, v11
        s_cmp_ge_u32 2, s13
        s_cbranch_scc1 .La_l
        ds_load_b32 v11, v4 offset:18432
        s_wait_dscnt 0x0
        v_add_f32 v134, v134, v11
        s_cmp_ge_u32 3, s13
        s_cbranch_scc1 .La_l
        ds_load_b32 v11, v4 offset:19456
        s_wait_dscnt 0x0
        v_add_f32 v135, v135, v11
        s_cmp_ge_u32 4, s13
        s_cbranch_scc1 .La_l
        ds_load_b32 v11, v4 offset:20480
        s_wait_dscnt 0x0
        v_add_f32 v136, v136, v11
        s_cmp_ge_u32 5, s13
        s_cbranch_scc1 .La_l
        ds_load_b32 v11, v4 offset:21504
        s_wait_dscnt 0x0
        v_add_f32 v137, v137, v11
        s_cmp_ge_u32 6, s13
        s_cbranch_scc1 .La_l
        ds_load_b32 v11, v4 offset:22528
        s_wait_dscnt 0x0
        v_add_f32 v138, v138, v11
        s_cmp_ge_u32 7, s13
        s_cbranch_scc1 .La_l
        ds_load_b32 v11, v4 offset:23552
        s_wait_dscnt 0x0
        v_add_f32 v139, v139, v11
        s_cmp_ge_u32 8, s13
        s_cbranch_scc1 .La_l
        ds_load_b32 v11, v4 offset:24576
        s_wait_dscnt 0x0
        v_add_f32 v140, v140, v11
        s_cmp_ge_u32 9, s13
        s_cbranch_scc1 .La_l
        ds_load_b32 v11, v4 offset:25600
        s_wait_dscnt 0x0
        v_add_f32 v141, v141, v11
        s_cmp_ge_u32 10, s13
        s_cbranch_scc1 .La_l
        ds_load_b32 v11, v4 offset:26624
        s_wait_dscnt 0x0
        v_add_f32 v142, v142, v11
        s_cmp_ge_u32 11, s13
        s_cbranch_scc1 .La_l
        ds_load_b32 v11, v4 offset:27648
        s_wait_dscnt 0x0
        v_add_f32 v143, v143, v11
        s_cmp_ge_u32 12, s13
        s_cbranch_scc1 .La_l
        ds_load_b32 v11, v4 offset:28672
        s_wait_dscnt 0x0
        v_add_f32 v144, v144, v11
        s_cmp_ge_u32 13, s13
        s_cbranch_scc1 .La_l
        ds_load_b32 v11, v4 offset:29696
        s_wait_dscnt 0x0
        v_add_f32 v145, v145, v11
        s_cmp_ge_u32 14, s13
        s_cbranch_scc1 .La_l
        ds_load_b32 v11, v4 offset:30720
        s_wait_dscnt 0x0
        v_add_f32 v146, v146, v11
        s_cmp_ge_u32 15, s13
        s_cbranch_scc1 .La_l
        ds_load_b32 v11, v4 offset:31744
        s_wait_dscnt 0x0
        v_add_f32 v147, v147, v11
.La_l:
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        // the chunk's positions: at most 256, at most to the row's own
        s_sub_u32 s35, s27, s32
        s_add_u32 s35, s35, 1
        s_min_u32 s35, s35, 256
        s_add_u32 s36, s26, s32
        s_wait_alu 0xfffe
        s_mul_i32 s36, s36, s18
        s_wait_alu 0xfffe
        s_add_u32 s36, s36, s31
        s_wait_alu 0xfffe
        v_add_u32 v17, s36, v0
        v_lshlrev_b32 v17, 1, v17
        v_mov_b32 v18, 32768
        s_mov_b32 s37, 0
        // eight positions at a time: their values in flight together, each position's weights loaded
        // while the position before adds its own (banks v180.. and v28..), positions in ascending order
        s_lshl_b32 s40, s39, 3
.La_pv8:
        s_wait_alu 0xfffe
        s_add_u32 s36, s37, 8
        s_wait_alu 0xfffe
        s_cmp_gt_u32 s36, s35
        s_cbranch_scc1 .La_pv
        v_mov_b32 v12, v17
        global_load_u16 v20, v12, s[8:9]
        v_add_u32 v12, s39, v12
        global_load_u16 v21, v12, s[8:9]
        v_add_u32 v12, s39, v12
        global_load_u16 v22, v12, s[8:9]
        v_add_u32 v12, s39, v12
        global_load_u16 v23, v12, s[8:9]
        v_add_u32 v12, s39, v12
        global_load_u16 v24, v12, s[8:9]
        v_add_u32 v12, s39, v12
        global_load_u16 v25, v12, s[8:9]
        v_add_u32 v12, s39, v12
        global_load_u16 v26, v12, s[8:9]
        v_add_u32 v12, s39, v12
        global_load_u16 v27, v12, s[8:9]
        ds_load_b128 v[180:183], v18 offset:0
        ds_load_b128 v[184:187], v18 offset:16
        ds_load_b128 v[188:191], v18 offset:32
        ds_load_b128 v[192:195], v18 offset:48
        ds_load_b128 v[28:31], v18 offset:64
        ds_load_b128 v[32:35], v18 offset:80
        ds_load_b128 v[36:39], v18 offset:96
        ds_load_b128 v[40:43], v18 offset:112
        s_wait_dscnt 0x4
        s_wait_loadcnt 0x7
        v_cvt_f32_f16 v20, v20
        s_cmp_ge_u32 0, s13
        s_cbranch_scc1 .La_pv8h0
        v_fmac_f32 v100, v180, v20
        s_cmp_ge_u32 1, s13
        s_cbranch_scc1 .La_pv8h0
        v_fmac_f32 v101, v181, v20
        s_cmp_ge_u32 2, s13
        s_cbranch_scc1 .La_pv8h0
        v_fmac_f32 v102, v182, v20
        s_cmp_ge_u32 3, s13
        s_cbranch_scc1 .La_pv8h0
        v_fmac_f32 v103, v183, v20
        s_cmp_ge_u32 4, s13
        s_cbranch_scc1 .La_pv8h0
        v_fmac_f32 v104, v184, v20
        s_cmp_ge_u32 5, s13
        s_cbranch_scc1 .La_pv8h0
        v_fmac_f32 v105, v185, v20
        s_cmp_ge_u32 6, s13
        s_cbranch_scc1 .La_pv8h0
        v_fmac_f32 v106, v186, v20
        s_cmp_ge_u32 7, s13
        s_cbranch_scc1 .La_pv8h0
        v_fmac_f32 v107, v187, v20
        s_cmp_ge_u32 8, s13
        s_cbranch_scc1 .La_pv8h0
        v_fmac_f32 v108, v188, v20
        s_cmp_ge_u32 9, s13
        s_cbranch_scc1 .La_pv8h0
        v_fmac_f32 v109, v189, v20
        s_cmp_ge_u32 10, s13
        s_cbranch_scc1 .La_pv8h0
        v_fmac_f32 v110, v190, v20
        s_cmp_ge_u32 11, s13
        s_cbranch_scc1 .La_pv8h0
        v_fmac_f32 v111, v191, v20
        s_cmp_ge_u32 12, s13
        s_cbranch_scc1 .La_pv8h0
        v_fmac_f32 v112, v192, v20
        s_cmp_ge_u32 13, s13
        s_cbranch_scc1 .La_pv8h0
        v_fmac_f32 v113, v193, v20
        s_cmp_ge_u32 14, s13
        s_cbranch_scc1 .La_pv8h0
        v_fmac_f32 v114, v194, v20
        s_cmp_ge_u32 15, s13
        s_cbranch_scc1 .La_pv8h0
        v_fmac_f32 v115, v195, v20
.La_pv8h0:
        ds_load_b128 v[180:183], v18 offset:128
        ds_load_b128 v[184:187], v18 offset:144
        ds_load_b128 v[188:191], v18 offset:160
        ds_load_b128 v[192:195], v18 offset:176
        s_wait_dscnt 0x4
        s_wait_loadcnt 0x6
        v_cvt_f32_f16 v21, v21
        s_cmp_ge_u32 0, s13
        s_cbranch_scc1 .La_pv8h1
        v_fmac_f32 v100, v28, v21
        s_cmp_ge_u32 1, s13
        s_cbranch_scc1 .La_pv8h1
        v_fmac_f32 v101, v29, v21
        s_cmp_ge_u32 2, s13
        s_cbranch_scc1 .La_pv8h1
        v_fmac_f32 v102, v30, v21
        s_cmp_ge_u32 3, s13
        s_cbranch_scc1 .La_pv8h1
        v_fmac_f32 v103, v31, v21
        s_cmp_ge_u32 4, s13
        s_cbranch_scc1 .La_pv8h1
        v_fmac_f32 v104, v32, v21
        s_cmp_ge_u32 5, s13
        s_cbranch_scc1 .La_pv8h1
        v_fmac_f32 v105, v33, v21
        s_cmp_ge_u32 6, s13
        s_cbranch_scc1 .La_pv8h1
        v_fmac_f32 v106, v34, v21
        s_cmp_ge_u32 7, s13
        s_cbranch_scc1 .La_pv8h1
        v_fmac_f32 v107, v35, v21
        s_cmp_ge_u32 8, s13
        s_cbranch_scc1 .La_pv8h1
        v_fmac_f32 v108, v36, v21
        s_cmp_ge_u32 9, s13
        s_cbranch_scc1 .La_pv8h1
        v_fmac_f32 v109, v37, v21
        s_cmp_ge_u32 10, s13
        s_cbranch_scc1 .La_pv8h1
        v_fmac_f32 v110, v38, v21
        s_cmp_ge_u32 11, s13
        s_cbranch_scc1 .La_pv8h1
        v_fmac_f32 v111, v39, v21
        s_cmp_ge_u32 12, s13
        s_cbranch_scc1 .La_pv8h1
        v_fmac_f32 v112, v40, v21
        s_cmp_ge_u32 13, s13
        s_cbranch_scc1 .La_pv8h1
        v_fmac_f32 v113, v41, v21
        s_cmp_ge_u32 14, s13
        s_cbranch_scc1 .La_pv8h1
        v_fmac_f32 v114, v42, v21
        s_cmp_ge_u32 15, s13
        s_cbranch_scc1 .La_pv8h1
        v_fmac_f32 v115, v43, v21
.La_pv8h1:
        ds_load_b128 v[28:31], v18 offset:192
        ds_load_b128 v[32:35], v18 offset:208
        ds_load_b128 v[36:39], v18 offset:224
        ds_load_b128 v[40:43], v18 offset:240
        s_wait_dscnt 0x4
        s_wait_loadcnt 0x5
        v_cvt_f32_f16 v22, v22
        s_cmp_ge_u32 0, s13
        s_cbranch_scc1 .La_pv8h2
        v_fmac_f32 v100, v180, v22
        s_cmp_ge_u32 1, s13
        s_cbranch_scc1 .La_pv8h2
        v_fmac_f32 v101, v181, v22
        s_cmp_ge_u32 2, s13
        s_cbranch_scc1 .La_pv8h2
        v_fmac_f32 v102, v182, v22
        s_cmp_ge_u32 3, s13
        s_cbranch_scc1 .La_pv8h2
        v_fmac_f32 v103, v183, v22
        s_cmp_ge_u32 4, s13
        s_cbranch_scc1 .La_pv8h2
        v_fmac_f32 v104, v184, v22
        s_cmp_ge_u32 5, s13
        s_cbranch_scc1 .La_pv8h2
        v_fmac_f32 v105, v185, v22
        s_cmp_ge_u32 6, s13
        s_cbranch_scc1 .La_pv8h2
        v_fmac_f32 v106, v186, v22
        s_cmp_ge_u32 7, s13
        s_cbranch_scc1 .La_pv8h2
        v_fmac_f32 v107, v187, v22
        s_cmp_ge_u32 8, s13
        s_cbranch_scc1 .La_pv8h2
        v_fmac_f32 v108, v188, v22
        s_cmp_ge_u32 9, s13
        s_cbranch_scc1 .La_pv8h2
        v_fmac_f32 v109, v189, v22
        s_cmp_ge_u32 10, s13
        s_cbranch_scc1 .La_pv8h2
        v_fmac_f32 v110, v190, v22
        s_cmp_ge_u32 11, s13
        s_cbranch_scc1 .La_pv8h2
        v_fmac_f32 v111, v191, v22
        s_cmp_ge_u32 12, s13
        s_cbranch_scc1 .La_pv8h2
        v_fmac_f32 v112, v192, v22
        s_cmp_ge_u32 13, s13
        s_cbranch_scc1 .La_pv8h2
        v_fmac_f32 v113, v193, v22
        s_cmp_ge_u32 14, s13
        s_cbranch_scc1 .La_pv8h2
        v_fmac_f32 v114, v194, v22
        s_cmp_ge_u32 15, s13
        s_cbranch_scc1 .La_pv8h2
        v_fmac_f32 v115, v195, v22
.La_pv8h2:
        ds_load_b128 v[180:183], v18 offset:256
        ds_load_b128 v[184:187], v18 offset:272
        ds_load_b128 v[188:191], v18 offset:288
        ds_load_b128 v[192:195], v18 offset:304
        s_wait_dscnt 0x4
        s_wait_loadcnt 0x4
        v_cvt_f32_f16 v23, v23
        s_cmp_ge_u32 0, s13
        s_cbranch_scc1 .La_pv8h3
        v_fmac_f32 v100, v28, v23
        s_cmp_ge_u32 1, s13
        s_cbranch_scc1 .La_pv8h3
        v_fmac_f32 v101, v29, v23
        s_cmp_ge_u32 2, s13
        s_cbranch_scc1 .La_pv8h3
        v_fmac_f32 v102, v30, v23
        s_cmp_ge_u32 3, s13
        s_cbranch_scc1 .La_pv8h3
        v_fmac_f32 v103, v31, v23
        s_cmp_ge_u32 4, s13
        s_cbranch_scc1 .La_pv8h3
        v_fmac_f32 v104, v32, v23
        s_cmp_ge_u32 5, s13
        s_cbranch_scc1 .La_pv8h3
        v_fmac_f32 v105, v33, v23
        s_cmp_ge_u32 6, s13
        s_cbranch_scc1 .La_pv8h3
        v_fmac_f32 v106, v34, v23
        s_cmp_ge_u32 7, s13
        s_cbranch_scc1 .La_pv8h3
        v_fmac_f32 v107, v35, v23
        s_cmp_ge_u32 8, s13
        s_cbranch_scc1 .La_pv8h3
        v_fmac_f32 v108, v36, v23
        s_cmp_ge_u32 9, s13
        s_cbranch_scc1 .La_pv8h3
        v_fmac_f32 v109, v37, v23
        s_cmp_ge_u32 10, s13
        s_cbranch_scc1 .La_pv8h3
        v_fmac_f32 v110, v38, v23
        s_cmp_ge_u32 11, s13
        s_cbranch_scc1 .La_pv8h3
        v_fmac_f32 v111, v39, v23
        s_cmp_ge_u32 12, s13
        s_cbranch_scc1 .La_pv8h3
        v_fmac_f32 v112, v40, v23
        s_cmp_ge_u32 13, s13
        s_cbranch_scc1 .La_pv8h3
        v_fmac_f32 v113, v41, v23
        s_cmp_ge_u32 14, s13
        s_cbranch_scc1 .La_pv8h3
        v_fmac_f32 v114, v42, v23
        s_cmp_ge_u32 15, s13
        s_cbranch_scc1 .La_pv8h3
        v_fmac_f32 v115, v43, v23
.La_pv8h3:
        ds_load_b128 v[28:31], v18 offset:320
        ds_load_b128 v[32:35], v18 offset:336
        ds_load_b128 v[36:39], v18 offset:352
        ds_load_b128 v[40:43], v18 offset:368
        s_wait_dscnt 0x4
        s_wait_loadcnt 0x3
        v_cvt_f32_f16 v24, v24
        s_cmp_ge_u32 0, s13
        s_cbranch_scc1 .La_pv8h4
        v_fmac_f32 v100, v180, v24
        s_cmp_ge_u32 1, s13
        s_cbranch_scc1 .La_pv8h4
        v_fmac_f32 v101, v181, v24
        s_cmp_ge_u32 2, s13
        s_cbranch_scc1 .La_pv8h4
        v_fmac_f32 v102, v182, v24
        s_cmp_ge_u32 3, s13
        s_cbranch_scc1 .La_pv8h4
        v_fmac_f32 v103, v183, v24
        s_cmp_ge_u32 4, s13
        s_cbranch_scc1 .La_pv8h4
        v_fmac_f32 v104, v184, v24
        s_cmp_ge_u32 5, s13
        s_cbranch_scc1 .La_pv8h4
        v_fmac_f32 v105, v185, v24
        s_cmp_ge_u32 6, s13
        s_cbranch_scc1 .La_pv8h4
        v_fmac_f32 v106, v186, v24
        s_cmp_ge_u32 7, s13
        s_cbranch_scc1 .La_pv8h4
        v_fmac_f32 v107, v187, v24
        s_cmp_ge_u32 8, s13
        s_cbranch_scc1 .La_pv8h4
        v_fmac_f32 v108, v188, v24
        s_cmp_ge_u32 9, s13
        s_cbranch_scc1 .La_pv8h4
        v_fmac_f32 v109, v189, v24
        s_cmp_ge_u32 10, s13
        s_cbranch_scc1 .La_pv8h4
        v_fmac_f32 v110, v190, v24
        s_cmp_ge_u32 11, s13
        s_cbranch_scc1 .La_pv8h4
        v_fmac_f32 v111, v191, v24
        s_cmp_ge_u32 12, s13
        s_cbranch_scc1 .La_pv8h4
        v_fmac_f32 v112, v192, v24
        s_cmp_ge_u32 13, s13
        s_cbranch_scc1 .La_pv8h4
        v_fmac_f32 v113, v193, v24
        s_cmp_ge_u32 14, s13
        s_cbranch_scc1 .La_pv8h4
        v_fmac_f32 v114, v194, v24
        s_cmp_ge_u32 15, s13
        s_cbranch_scc1 .La_pv8h4
        v_fmac_f32 v115, v195, v24
.La_pv8h4:
        ds_load_b128 v[180:183], v18 offset:384
        ds_load_b128 v[184:187], v18 offset:400
        ds_load_b128 v[188:191], v18 offset:416
        ds_load_b128 v[192:195], v18 offset:432
        s_wait_dscnt 0x4
        s_wait_loadcnt 0x2
        v_cvt_f32_f16 v25, v25
        s_cmp_ge_u32 0, s13
        s_cbranch_scc1 .La_pv8h5
        v_fmac_f32 v100, v28, v25
        s_cmp_ge_u32 1, s13
        s_cbranch_scc1 .La_pv8h5
        v_fmac_f32 v101, v29, v25
        s_cmp_ge_u32 2, s13
        s_cbranch_scc1 .La_pv8h5
        v_fmac_f32 v102, v30, v25
        s_cmp_ge_u32 3, s13
        s_cbranch_scc1 .La_pv8h5
        v_fmac_f32 v103, v31, v25
        s_cmp_ge_u32 4, s13
        s_cbranch_scc1 .La_pv8h5
        v_fmac_f32 v104, v32, v25
        s_cmp_ge_u32 5, s13
        s_cbranch_scc1 .La_pv8h5
        v_fmac_f32 v105, v33, v25
        s_cmp_ge_u32 6, s13
        s_cbranch_scc1 .La_pv8h5
        v_fmac_f32 v106, v34, v25
        s_cmp_ge_u32 7, s13
        s_cbranch_scc1 .La_pv8h5
        v_fmac_f32 v107, v35, v25
        s_cmp_ge_u32 8, s13
        s_cbranch_scc1 .La_pv8h5
        v_fmac_f32 v108, v36, v25
        s_cmp_ge_u32 9, s13
        s_cbranch_scc1 .La_pv8h5
        v_fmac_f32 v109, v37, v25
        s_cmp_ge_u32 10, s13
        s_cbranch_scc1 .La_pv8h5
        v_fmac_f32 v110, v38, v25
        s_cmp_ge_u32 11, s13
        s_cbranch_scc1 .La_pv8h5
        v_fmac_f32 v111, v39, v25
        s_cmp_ge_u32 12, s13
        s_cbranch_scc1 .La_pv8h5
        v_fmac_f32 v112, v40, v25
        s_cmp_ge_u32 13, s13
        s_cbranch_scc1 .La_pv8h5
        v_fmac_f32 v113, v41, v25
        s_cmp_ge_u32 14, s13
        s_cbranch_scc1 .La_pv8h5
        v_fmac_f32 v114, v42, v25
        s_cmp_ge_u32 15, s13
        s_cbranch_scc1 .La_pv8h5
        v_fmac_f32 v115, v43, v25
.La_pv8h5:
        ds_load_b128 v[28:31], v18 offset:448
        ds_load_b128 v[32:35], v18 offset:464
        ds_load_b128 v[36:39], v18 offset:480
        ds_load_b128 v[40:43], v18 offset:496
        s_wait_dscnt 0x4
        s_wait_loadcnt 0x1
        v_cvt_f32_f16 v26, v26
        s_cmp_ge_u32 0, s13
        s_cbranch_scc1 .La_pv8h6
        v_fmac_f32 v100, v180, v26
        s_cmp_ge_u32 1, s13
        s_cbranch_scc1 .La_pv8h6
        v_fmac_f32 v101, v181, v26
        s_cmp_ge_u32 2, s13
        s_cbranch_scc1 .La_pv8h6
        v_fmac_f32 v102, v182, v26
        s_cmp_ge_u32 3, s13
        s_cbranch_scc1 .La_pv8h6
        v_fmac_f32 v103, v183, v26
        s_cmp_ge_u32 4, s13
        s_cbranch_scc1 .La_pv8h6
        v_fmac_f32 v104, v184, v26
        s_cmp_ge_u32 5, s13
        s_cbranch_scc1 .La_pv8h6
        v_fmac_f32 v105, v185, v26
        s_cmp_ge_u32 6, s13
        s_cbranch_scc1 .La_pv8h6
        v_fmac_f32 v106, v186, v26
        s_cmp_ge_u32 7, s13
        s_cbranch_scc1 .La_pv8h6
        v_fmac_f32 v107, v187, v26
        s_cmp_ge_u32 8, s13
        s_cbranch_scc1 .La_pv8h6
        v_fmac_f32 v108, v188, v26
        s_cmp_ge_u32 9, s13
        s_cbranch_scc1 .La_pv8h6
        v_fmac_f32 v109, v189, v26
        s_cmp_ge_u32 10, s13
        s_cbranch_scc1 .La_pv8h6
        v_fmac_f32 v110, v190, v26
        s_cmp_ge_u32 11, s13
        s_cbranch_scc1 .La_pv8h6
        v_fmac_f32 v111, v191, v26
        s_cmp_ge_u32 12, s13
        s_cbranch_scc1 .La_pv8h6
        v_fmac_f32 v112, v192, v26
        s_cmp_ge_u32 13, s13
        s_cbranch_scc1 .La_pv8h6
        v_fmac_f32 v113, v193, v26
        s_cmp_ge_u32 14, s13
        s_cbranch_scc1 .La_pv8h6
        v_fmac_f32 v114, v194, v26
        s_cmp_ge_u32 15, s13
        s_cbranch_scc1 .La_pv8h6
        v_fmac_f32 v115, v195, v26
.La_pv8h6:
        s_wait_dscnt 0x0
        s_wait_loadcnt 0x0
        v_cvt_f32_f16 v27, v27
        s_cmp_ge_u32 0, s13
        s_cbranch_scc1 .La_pv8h7
        v_fmac_f32 v100, v28, v27
        s_cmp_ge_u32 1, s13
        s_cbranch_scc1 .La_pv8h7
        v_fmac_f32 v101, v29, v27
        s_cmp_ge_u32 2, s13
        s_cbranch_scc1 .La_pv8h7
        v_fmac_f32 v102, v30, v27
        s_cmp_ge_u32 3, s13
        s_cbranch_scc1 .La_pv8h7
        v_fmac_f32 v103, v31, v27
        s_cmp_ge_u32 4, s13
        s_cbranch_scc1 .La_pv8h7
        v_fmac_f32 v104, v32, v27
        s_cmp_ge_u32 5, s13
        s_cbranch_scc1 .La_pv8h7
        v_fmac_f32 v105, v33, v27
        s_cmp_ge_u32 6, s13
        s_cbranch_scc1 .La_pv8h7
        v_fmac_f32 v106, v34, v27
        s_cmp_ge_u32 7, s13
        s_cbranch_scc1 .La_pv8h7
        v_fmac_f32 v107, v35, v27
        s_cmp_ge_u32 8, s13
        s_cbranch_scc1 .La_pv8h7
        v_fmac_f32 v108, v36, v27
        s_cmp_ge_u32 9, s13
        s_cbranch_scc1 .La_pv8h7
        v_fmac_f32 v109, v37, v27
        s_cmp_ge_u32 10, s13
        s_cbranch_scc1 .La_pv8h7
        v_fmac_f32 v110, v38, v27
        s_cmp_ge_u32 11, s13
        s_cbranch_scc1 .La_pv8h7
        v_fmac_f32 v111, v39, v27
        s_cmp_ge_u32 12, s13
        s_cbranch_scc1 .La_pv8h7
        v_fmac_f32 v112, v40, v27
        s_cmp_ge_u32 13, s13
        s_cbranch_scc1 .La_pv8h7
        v_fmac_f32 v113, v41, v27
        s_cmp_ge_u32 14, s13
        s_cbranch_scc1 .La_pv8h7
        v_fmac_f32 v114, v42, v27
        s_cmp_ge_u32 15, s13
        s_cbranch_scc1 .La_pv8h7
        v_fmac_f32 v115, v43, v27
.La_pv8h7:
        v_add_u32 v17, s40, v17
        v_add_u32 v18, 512, v18
        s_add_u32 s37, s37, 8
        s_branch .La_pv8
.La_pv:
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s37, s35
        s_cbranch_scc0 .La_chunkdone
        global_load_u16 v20, v17, s[8:9]
        ds_load_b128 v[180:183], v18 offset:0
        ds_load_b128 v[184:187], v18 offset:16
        ds_load_b128 v[188:191], v18 offset:32
        ds_load_b128 v[192:195], v18 offset:48
        s_wait_loadcnt 0x0
        s_wait_dscnt 0x0
        v_cvt_f32_f16 v20, v20
        s_cmp_ge_u32 0, s13
        s_cbranch_scc1 .La_pvh
        v_fmac_f32 v100, v180, v20
        s_cmp_ge_u32 1, s13
        s_cbranch_scc1 .La_pvh
        v_fmac_f32 v101, v181, v20
        s_cmp_ge_u32 2, s13
        s_cbranch_scc1 .La_pvh
        v_fmac_f32 v102, v182, v20
        s_cmp_ge_u32 3, s13
        s_cbranch_scc1 .La_pvh
        v_fmac_f32 v103, v183, v20
        s_cmp_ge_u32 4, s13
        s_cbranch_scc1 .La_pvh
        v_fmac_f32 v104, v184, v20
        s_cmp_ge_u32 5, s13
        s_cbranch_scc1 .La_pvh
        v_fmac_f32 v105, v185, v20
        s_cmp_ge_u32 6, s13
        s_cbranch_scc1 .La_pvh
        v_fmac_f32 v106, v186, v20
        s_cmp_ge_u32 7, s13
        s_cbranch_scc1 .La_pvh
        v_fmac_f32 v107, v187, v20
        s_cmp_ge_u32 8, s13
        s_cbranch_scc1 .La_pvh
        v_fmac_f32 v108, v188, v20
        s_cmp_ge_u32 9, s13
        s_cbranch_scc1 .La_pvh
        v_fmac_f32 v109, v189, v20
        s_cmp_ge_u32 10, s13
        s_cbranch_scc1 .La_pvh
        v_fmac_f32 v110, v190, v20
        s_cmp_ge_u32 11, s13
        s_cbranch_scc1 .La_pvh
        v_fmac_f32 v111, v191, v20
        s_cmp_ge_u32 12, s13
        s_cbranch_scc1 .La_pvh
        v_fmac_f32 v112, v192, v20
        s_cmp_ge_u32 13, s13
        s_cbranch_scc1 .La_pvh
        v_fmac_f32 v113, v193, v20
        s_cmp_ge_u32 14, s13
        s_cbranch_scc1 .La_pvh
        v_fmac_f32 v114, v194, v20
        s_cmp_ge_u32 15, s13
        s_cbranch_scc1 .La_pvh
        v_fmac_f32 v115, v195, v20
.La_pvh:
        v_add_u32 v17, s39, v17
        v_add_u32 v18, 64, v18
        s_add_u32 s37, s37, 1
        s_branch .La_pv
.La_chunkdone:
        s_add_u32 s32, s32, 256
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        s_branch .La_chunk
.La_final:
        // out[row][(kv head · G + h) · 256 + d] = acc_h / total_h
        s_mul_i32 s38, s21, s12
        s_wait_alu 0xfffe
        s_mul_i32 s38, s38, s13
        s_mul_i32 s40, s22, s13
        s_wait_alu 0xfffe
        s_add_u32 s38, s38, s40
        s_cmp_ge_u32 0, s13
        s_cbranch_scc1 .La_out
        v_rcp_f32 v132, v132
        s_nop 1
        v_mul_f32 v100, v100, v132
        s_wait_alu 0xfffe
        s_add_u32 s41, s38, 0
        s_wait_alu 0xfffe
        s_lshl_b32 s41, s41, 8
        s_wait_alu 0xfffe
        v_add_u32 v19, s41, v0
        v_lshlrev_b32 v19, 2, v19
        global_store_dword v19, v100, s[4:5]
        s_cmp_ge_u32 1, s13
        s_cbranch_scc1 .La_out
        v_rcp_f32 v133, v133
        s_nop 1
        v_mul_f32 v101, v101, v133
        s_add_u32 s41, s38, 1
        s_wait_alu 0xfffe
        s_lshl_b32 s41, s41, 8
        s_wait_alu 0xfffe
        v_add_u32 v19, s41, v0
        v_lshlrev_b32 v19, 2, v19
        global_store_dword v19, v101, s[4:5]
        s_cmp_ge_u32 2, s13
        s_cbranch_scc1 .La_out
        v_rcp_f32 v134, v134
        s_nop 1
        v_mul_f32 v102, v102, v134
        s_add_u32 s41, s38, 2
        s_wait_alu 0xfffe
        s_lshl_b32 s41, s41, 8
        s_wait_alu 0xfffe
        v_add_u32 v19, s41, v0
        v_lshlrev_b32 v19, 2, v19
        global_store_dword v19, v102, s[4:5]
        s_cmp_ge_u32 3, s13
        s_cbranch_scc1 .La_out
        v_rcp_f32 v135, v135
        s_nop 1
        v_mul_f32 v103, v103, v135
        s_add_u32 s41, s38, 3
        s_wait_alu 0xfffe
        s_lshl_b32 s41, s41, 8
        s_wait_alu 0xfffe
        v_add_u32 v19, s41, v0
        v_lshlrev_b32 v19, 2, v19
        global_store_dword v19, v103, s[4:5]
        s_cmp_ge_u32 4, s13
        s_cbranch_scc1 .La_out
        v_rcp_f32 v136, v136
        s_nop 1
        v_mul_f32 v104, v104, v136
        s_add_u32 s41, s38, 4
        s_wait_alu 0xfffe
        s_lshl_b32 s41, s41, 8
        s_wait_alu 0xfffe
        v_add_u32 v19, s41, v0
        v_lshlrev_b32 v19, 2, v19
        global_store_dword v19, v104, s[4:5]
        s_cmp_ge_u32 5, s13
        s_cbranch_scc1 .La_out
        v_rcp_f32 v137, v137
        s_nop 1
        v_mul_f32 v105, v105, v137
        s_add_u32 s41, s38, 5
        s_wait_alu 0xfffe
        s_lshl_b32 s41, s41, 8
        s_wait_alu 0xfffe
        v_add_u32 v19, s41, v0
        v_lshlrev_b32 v19, 2, v19
        global_store_dword v19, v105, s[4:5]
        s_cmp_ge_u32 6, s13
        s_cbranch_scc1 .La_out
        v_rcp_f32 v138, v138
        s_nop 1
        v_mul_f32 v106, v106, v138
        s_add_u32 s41, s38, 6
        s_wait_alu 0xfffe
        s_lshl_b32 s41, s41, 8
        s_wait_alu 0xfffe
        v_add_u32 v19, s41, v0
        v_lshlrev_b32 v19, 2, v19
        global_store_dword v19, v106, s[4:5]
        s_cmp_ge_u32 7, s13
        s_cbranch_scc1 .La_out
        v_rcp_f32 v139, v139
        s_nop 1
        v_mul_f32 v107, v107, v139
        s_add_u32 s41, s38, 7
        s_wait_alu 0xfffe
        s_lshl_b32 s41, s41, 8
        s_wait_alu 0xfffe
        v_add_u32 v19, s41, v0
        v_lshlrev_b32 v19, 2, v19
        global_store_dword v19, v107, s[4:5]
        s_cmp_ge_u32 8, s13
        s_cbranch_scc1 .La_out
        v_rcp_f32 v140, v140
        s_nop 1
        v_mul_f32 v108, v108, v140
        s_add_u32 s41, s38, 8
        s_wait_alu 0xfffe
        s_lshl_b32 s41, s41, 8
        s_wait_alu 0xfffe
        v_add_u32 v19, s41, v0
        v_lshlrev_b32 v19, 2, v19
        global_store_dword v19, v108, s[4:5]
        s_cmp_ge_u32 9, s13
        s_cbranch_scc1 .La_out
        v_rcp_f32 v141, v141
        s_nop 1
        v_mul_f32 v109, v109, v141
        s_add_u32 s41, s38, 9
        s_wait_alu 0xfffe
        s_lshl_b32 s41, s41, 8
        s_wait_alu 0xfffe
        v_add_u32 v19, s41, v0
        v_lshlrev_b32 v19, 2, v19
        global_store_dword v19, v109, s[4:5]
        s_cmp_ge_u32 10, s13
        s_cbranch_scc1 .La_out
        v_rcp_f32 v142, v142
        s_nop 1
        v_mul_f32 v110, v110, v142
        s_add_u32 s41, s38, 10
        s_wait_alu 0xfffe
        s_lshl_b32 s41, s41, 8
        s_wait_alu 0xfffe
        v_add_u32 v19, s41, v0
        v_lshlrev_b32 v19, 2, v19
        global_store_dword v19, v110, s[4:5]
        s_cmp_ge_u32 11, s13
        s_cbranch_scc1 .La_out
        v_rcp_f32 v143, v143
        s_nop 1
        v_mul_f32 v111, v111, v143
        s_add_u32 s41, s38, 11
        s_wait_alu 0xfffe
        s_lshl_b32 s41, s41, 8
        s_wait_alu 0xfffe
        v_add_u32 v19, s41, v0
        v_lshlrev_b32 v19, 2, v19
        global_store_dword v19, v111, s[4:5]
        s_cmp_ge_u32 12, s13
        s_cbranch_scc1 .La_out
        v_rcp_f32 v144, v144
        s_nop 1
        v_mul_f32 v112, v112, v144
        s_add_u32 s41, s38, 12
        s_wait_alu 0xfffe
        s_lshl_b32 s41, s41, 8
        s_wait_alu 0xfffe
        v_add_u32 v19, s41, v0
        v_lshlrev_b32 v19, 2, v19
        global_store_dword v19, v112, s[4:5]
        s_cmp_ge_u32 13, s13
        s_cbranch_scc1 .La_out
        v_rcp_f32 v145, v145
        s_nop 1
        v_mul_f32 v113, v113, v145
        s_add_u32 s41, s38, 13
        s_wait_alu 0xfffe
        s_lshl_b32 s41, s41, 8
        s_wait_alu 0xfffe
        v_add_u32 v19, s41, v0
        v_lshlrev_b32 v19, 2, v19
        global_store_dword v19, v113, s[4:5]
        s_cmp_ge_u32 14, s13
        s_cbranch_scc1 .La_out
        v_rcp_f32 v146, v146
        s_nop 1
        v_mul_f32 v114, v114, v146
        s_add_u32 s41, s38, 14
        s_wait_alu 0xfffe
        s_lshl_b32 s41, s41, 8
        s_wait_alu 0xfffe
        v_add_u32 v19, s41, v0
        v_lshlrev_b32 v19, 2, v19
        global_store_dword v19, v114, s[4:5]
        s_cmp_ge_u32 15, s13
        s_cbranch_scc1 .La_out
        v_rcp_f32 v147, v147
        s_nop 1
        v_mul_f32 v115, v115, v147
        s_add_u32 s41, s38, 15
        s_wait_alu 0xfffe
        s_lshl_b32 s41, s41, 8
        s_wait_alu 0xfffe
        v_add_u32 v19, s41, v0
        v_lshlrev_b32 v19, 2, v19
        global_store_dword v19, v115, s[4:5]
.La_out:
        s_endpgm
