// =============================================================================
// File: fp8_channel_r64_t64_gfx1201_v1.s
// Description: Project-owned gfx1201 FP8 W8A8 decode, verify and short-prompt product of a release's FP8 matrices as released (resident code 199, fp8-e4m3-channel, TF-P02-139) on v_wmma_f32_16x16x16_fp8_fp8: 4 waves of sixteen rows each over 64 tokens; the prompt product's fragment order and accumulation, every global load two steps ahead in a ring of eight slabs, codes and activations staged through the group segment one barrier a slab.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj fp8_channel_r64_t64_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx2 s[12:13], s[0:1], 0x20
        s_load_dwordx2 s[30:31], s[0:1], 0x38
        s_load_dwordx2 s[36:37], s[0:1], 0x40
        s_load_dword s32, s[0:1], 0x50
        s_load_dword s25, s[0:1], 0x78
        s_load_dwordx2 s[34:35], s[0:1], 0x70
        s_load_dword s33, s[0:1], 0x6c
        s_load_dword s41, s[0:1], 0x98
        s_wait_kmcnt 0x0
        v_and_b32 v1, 31, v0
        v_lshrrev_b32 v2, 5, v0
        v_and_b32 v3, 15, v1
        v_lshrrev_b32 v4, 4, v1
        v_readfirstlane_b32 s28, v2
        s_mov_b32 s14, ttmp9
        s_and_b32 s15, s14, s13
        s_lshr_b32 s16, s14, s12
        s_mul_i32 s17, s16, 64
        s_lshl_b32 s19, s15, 6
        // A shift of zero is row-major and anything else is a group stride with an offset
        // inside it, exactly as for the other resident products.
        s_mul_i32 s18, s10, 256
        s_lshl_b32 s18, s18, s25
        s_lshl_b32 s26, 256, s25
        s_lshl_b32 s27, 1, s25
        s_add_i32 s27, s27, -1
        // the staging row t / 2 and half t % 2, and its step-zero codes of its half
        v_lshrrev_b32 v5, 1, v0
        v_and_b32 v6, 1, v0
        v_add_u32 v9, s17, v5
        v_lshrrev_b32 v10, s25, v9
        v_mul_lo_u32 v91, s18, v10
        v_and_b32 v10, s27, v9
        v_mul_u32_u24 v10, 256, v10
        v_add_u32 v91, v10, v91
        v_lshlrev_b32 v11, 5, v6
        v_add_u32 v91, v11, v91
        // the activations' cursor: token tile (t * b) / 1024 of the workgroup's, byte
        // (t * b) % 1024 of a slab's kilobyte of it, from the workgroup's first token tile
        s_lshl_b32 s20, s10, 12
        s_mul_i32 s39, s15, 4
        s_mul_i32 s39, s39, s20
        s_add_u32 s42, s8, s39
        s_addc_u32 s43, s9, 0
        v_lshlrev_b32 v11, 5, v0
        v_lshrrev_b32 v12, 10, v11
        v_and_b32 v11, 0x3ff, v11
        v_mul_lo_u32 v90, s20, v12
        v_add_u32 v90, v11, v90
        // steps zero and one: the ring's eight slabs
        global_load_dwordx4 v[192:195], v91, s[6:7] offset:0
        global_load_dwordx4 v[196:199], v91, s[6:7] offset:16
        global_load_dwordx4 v[128:131], v90, s[42:43] offset:0
        global_load_dwordx4 v[132:135], v90, s[42:43] offset:16
        v_add_u32 v90, 0x400, v90
        global_load_dwordx4 v[200:203], v91, s[6:7] offset:64
        global_load_dwordx4 v[204:207], v91, s[6:7] offset:80
        global_load_dwordx4 v[136:139], v90, s[42:43] offset:0
        global_load_dwordx4 v[140:143], v90, s[42:43] offset:16
        v_add_u32 v90, 0x400, v90
        global_load_dwordx4 v[208:211], v91, s[6:7] offset:128
        global_load_dwordx4 v[212:215], v91, s[6:7] offset:144
        global_load_dwordx4 v[144:147], v90, s[42:43] offset:0
        global_load_dwordx4 v[148:151], v90, s[42:43] offset:16
        v_add_u32 v90, 0x400, v90
        global_load_dwordx4 v[216:219], v91, s[6:7] offset:192
        global_load_dwordx4 v[220:223], v91, s[6:7] offset:208
        global_load_dwordx4 v[152:155], v90, s[42:43] offset:0
        global_load_dwordx4 v[156:159], v90, s[42:43] offset:16
        v_add_u32 v90, 0x400, v90
        v_add_u32 v91, s26, v91
        global_load_dwordx4 v[224:227], v91, s[6:7] offset:0
        global_load_dwordx4 v[228:231], v91, s[6:7] offset:16
        global_load_dwordx4 v[160:163], v90, s[42:43] offset:0
        global_load_dwordx4 v[164:167], v90, s[42:43] offset:16
        v_add_u32 v90, 0x400, v90
        global_load_dwordx4 v[232:235], v91, s[6:7] offset:64
        global_load_dwordx4 v[236:239], v91, s[6:7] offset:80
        global_load_dwordx4 v[168:171], v90, s[42:43] offset:0
        global_load_dwordx4 v[172:175], v90, s[42:43] offset:16
        v_add_u32 v90, 0x400, v90
        global_load_dwordx4 v[240:243], v91, s[6:7] offset:128
        global_load_dwordx4 v[244:247], v91, s[6:7] offset:144
        global_load_dwordx4 v[176:179], v90, s[42:43] offset:0
        global_load_dwordx4 v[180:183], v90, s[42:43] offset:16
        v_add_u32 v90, 0x400, v90
        global_load_dwordx4 v[248:251], v91, s[6:7] offset:192
        global_load_dwordx4 v[252:255], v91, s[6:7] offset:208
        global_load_dwordx4 v[184:187], v90, s[42:43] offset:0
        global_load_dwordx4 v[188:191], v90, s[42:43] offset:16
        v_add_u32 v90, 0x400, v90
        // the staging stores: row tile r / 16, lane r % 16, the half's groups at 512 h; the activations'
        v_lshrrev_b32 v11, 4, v5
        v_lshlrev_b32 v11, 10, v11
        v_and_b32 v12, 15, v5
        v_lshl_add_u32 v11, v12, 3, v11
        v_lshlrev_b32 v12, 9, v6
        v_add_u32 v85, v12, v11
        v_lshlrev_b32 v86, 5, v0
        v_add_u32 v86, 4096, v86
        // the fragment reads: the wave's row tile, and the tokens' tiles after the rows'
        s_lshl_b32 s39, s28, 10
        v_lshlrev_b32 v88, 3, v1
        v_add_u32 v87, s39, v88
        v_add_u32 v88, 4096, v88
        v_mov_b32 v16, 0
        v_mov_b32 v17, 0
        v_mov_b32 v18, 0
        v_mov_b32 v19, 0
        v_mov_b32 v20, 0
        v_mov_b32 v21, 0
        v_mov_b32 v22, 0
        v_mov_b32 v23, 0
        v_mov_b32 v24, 0
        v_mov_b32 v25, 0
        v_mov_b32 v26, 0
        v_mov_b32 v27, 0
        v_mov_b32 v28, 0
        v_mov_b32 v29, 0
        v_mov_b32 v30, 0
        v_mov_b32 v31, 0
        v_mov_b32 v32, 0
        v_mov_b32 v33, 0
        v_mov_b32 v34, 0
        v_mov_b32 v35, 0
        v_mov_b32 v36, 0
        v_mov_b32 v37, 0
        v_mov_b32 v38, 0
        v_mov_b32 v39, 0
        v_mov_b32 v40, 0
        v_mov_b32 v41, 0
        v_mov_b32 v42, 0
        v_mov_b32 v43, 0
        v_mov_b32 v44, 0
        v_mov_b32 v45, 0
        v_mov_b32 v46, 0
        v_mov_b32 v47, 0
        // pairs of steps that load the pair after them: steps / 2 - 1 of them
        s_lshr_b32 s21, s10, 1
        s_wait_alu 0xfffe
        s_add_i32 s21, s21, -1
.Lpair:
        s_wait_alu 0xfffe
        s_cmp_eq_u32 s21, 0
        s_cbranch_scc1 .Ltail
        s_wait_loadcnt 0x1c
        // slab 0: the row's two groups, eight codes a lane, and the activation share
        ds_store_b64 v85, v[192:193] offset:0
        ds_store_b64 v85, v[194:195] offset:128
        ds_store_b64 v85, v[196:197] offset:256
        ds_store_b64 v85, v[198:199] offset:384
        ds_store_b128 v86, v[128:131] offset:0
        ds_store_b128 v86, v[132:135] offset:16
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        // slab 0 two steps on
        v_add_u32 v91, s26, v91
        global_load_dwordx4 v[192:195], v91, s[6:7] offset:0
        global_load_dwordx4 v[196:199], v91, s[6:7] offset:16
        global_load_dwordx4 v[128:131], v90, s[42:43] offset:0
        global_load_dwordx4 v[132:135], v90, s[42:43] offset:16
        v_add_u32 v90, 0x400, v90
        ds_load_b64 v[48:49], v87 offset:0
        ds_load_b64 v[52:53], v88 offset:0
        ds_load_b64 v[54:55], v88 offset:1024
        ds_load_b64 v[56:57], v88 offset:2048
        ds_load_b64 v[58:59], v88 offset:3072
        ds_load_b64 v[50:51], v87 offset:256
        ds_load_b64 v[60:61], v88 offset:256
        ds_load_b64 v[62:63], v88 offset:1280
        ds_load_b64 v[64:65], v88 offset:2304
        ds_load_b64 v[66:67], v88 offset:3328
        s_wait_dscnt 0x5
        v_wmma_f32_16x16x16_fp8_fp8 v[16:23], v[48:49], v[52:53], v[16:23]
        v_wmma_f32_16x16x16_fp8_fp8 v[24:31], v[48:49], v[54:55], v[24:31]
        v_wmma_f32_16x16x16_fp8_fp8 v[32:39], v[48:49], v[56:57], v[32:39]
        v_wmma_f32_16x16x16_fp8_fp8 v[40:47], v[48:49], v[58:59], v[40:47]
        ds_load_b64 v[48:49], v87 offset:512
        ds_load_b64 v[52:53], v88 offset:512
        ds_load_b64 v[54:55], v88 offset:1536
        ds_load_b64 v[56:57], v88 offset:2560
        ds_load_b64 v[58:59], v88 offset:3584
        s_wait_dscnt 0x5
        v_wmma_f32_16x16x16_fp8_fp8 v[16:23], v[50:51], v[60:61], v[16:23]
        v_wmma_f32_16x16x16_fp8_fp8 v[24:31], v[50:51], v[62:63], v[24:31]
        v_wmma_f32_16x16x16_fp8_fp8 v[32:39], v[50:51], v[64:65], v[32:39]
        v_wmma_f32_16x16x16_fp8_fp8 v[40:47], v[50:51], v[66:67], v[40:47]
        ds_load_b64 v[50:51], v87 offset:768
        ds_load_b64 v[60:61], v88 offset:768
        ds_load_b64 v[62:63], v88 offset:1792
        ds_load_b64 v[64:65], v88 offset:2816
        ds_load_b64 v[66:67], v88 offset:3840
        s_wait_dscnt 0x5
        v_wmma_f32_16x16x16_fp8_fp8 v[16:23], v[48:49], v[52:53], v[16:23]
        v_wmma_f32_16x16x16_fp8_fp8 v[24:31], v[48:49], v[54:55], v[24:31]
        v_wmma_f32_16x16x16_fp8_fp8 v[32:39], v[48:49], v[56:57], v[32:39]
        v_wmma_f32_16x16x16_fp8_fp8 v[40:47], v[48:49], v[58:59], v[40:47]
        s_wait_dscnt 0x0
        v_wmma_f32_16x16x16_fp8_fp8 v[16:23], v[50:51], v[60:61], v[16:23]
        v_wmma_f32_16x16x16_fp8_fp8 v[24:31], v[50:51], v[62:63], v[24:31]
        v_wmma_f32_16x16x16_fp8_fp8 v[32:39], v[50:51], v[64:65], v[32:39]
        v_wmma_f32_16x16x16_fp8_fp8 v[40:47], v[50:51], v[66:67], v[40:47]
        s_wait_loadcnt 0x1c
        // slab 1: the row's two groups, eight codes a lane, and the activation share
        ds_store_b64 v85, v[200:201] offset:8192
        ds_store_b64 v85, v[202:203] offset:8320
        ds_store_b64 v85, v[204:205] offset:8448
        ds_store_b64 v85, v[206:207] offset:8576
        ds_store_b128 v86, v[136:139] offset:8192
        ds_store_b128 v86, v[140:143] offset:8208
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        // slab 1 two steps on
        global_load_dwordx4 v[200:203], v91, s[6:7] offset:64
        global_load_dwordx4 v[204:207], v91, s[6:7] offset:80
        global_load_dwordx4 v[136:139], v90, s[42:43] offset:0
        global_load_dwordx4 v[140:143], v90, s[42:43] offset:16
        v_add_u32 v90, 0x400, v90
        ds_load_b64 v[48:49], v87 offset:8192
        ds_load_b64 v[52:53], v88 offset:8192
        ds_load_b64 v[54:55], v88 offset:9216
        ds_load_b64 v[56:57], v88 offset:10240
        ds_load_b64 v[58:59], v88 offset:11264
        ds_load_b64 v[50:51], v87 offset:8448
        ds_load_b64 v[60:61], v88 offset:8448
        ds_load_b64 v[62:63], v88 offset:9472
        ds_load_b64 v[64:65], v88 offset:10496
        ds_load_b64 v[66:67], v88 offset:11520
        s_wait_dscnt 0x5
        v_wmma_f32_16x16x16_fp8_fp8 v[16:23], v[48:49], v[52:53], v[16:23]
        v_wmma_f32_16x16x16_fp8_fp8 v[24:31], v[48:49], v[54:55], v[24:31]
        v_wmma_f32_16x16x16_fp8_fp8 v[32:39], v[48:49], v[56:57], v[32:39]
        v_wmma_f32_16x16x16_fp8_fp8 v[40:47], v[48:49], v[58:59], v[40:47]
        ds_load_b64 v[48:49], v87 offset:8704
        ds_load_b64 v[52:53], v88 offset:8704
        ds_load_b64 v[54:55], v88 offset:9728
        ds_load_b64 v[56:57], v88 offset:10752
        ds_load_b64 v[58:59], v88 offset:11776
        s_wait_dscnt 0x5
        v_wmma_f32_16x16x16_fp8_fp8 v[16:23], v[50:51], v[60:61], v[16:23]
        v_wmma_f32_16x16x16_fp8_fp8 v[24:31], v[50:51], v[62:63], v[24:31]
        v_wmma_f32_16x16x16_fp8_fp8 v[32:39], v[50:51], v[64:65], v[32:39]
        v_wmma_f32_16x16x16_fp8_fp8 v[40:47], v[50:51], v[66:67], v[40:47]
        ds_load_b64 v[50:51], v87 offset:8960
        ds_load_b64 v[60:61], v88 offset:8960
        ds_load_b64 v[62:63], v88 offset:9984
        ds_load_b64 v[64:65], v88 offset:11008
        ds_load_b64 v[66:67], v88 offset:12032
        s_wait_dscnt 0x5
        v_wmma_f32_16x16x16_fp8_fp8 v[16:23], v[48:49], v[52:53], v[16:23]
        v_wmma_f32_16x16x16_fp8_fp8 v[24:31], v[48:49], v[54:55], v[24:31]
        v_wmma_f32_16x16x16_fp8_fp8 v[32:39], v[48:49], v[56:57], v[32:39]
        v_wmma_f32_16x16x16_fp8_fp8 v[40:47], v[48:49], v[58:59], v[40:47]
        s_wait_dscnt 0x0
        v_wmma_f32_16x16x16_fp8_fp8 v[16:23], v[50:51], v[60:61], v[16:23]
        v_wmma_f32_16x16x16_fp8_fp8 v[24:31], v[50:51], v[62:63], v[24:31]
        v_wmma_f32_16x16x16_fp8_fp8 v[32:39], v[50:51], v[64:65], v[32:39]
        v_wmma_f32_16x16x16_fp8_fp8 v[40:47], v[50:51], v[66:67], v[40:47]
        s_wait_loadcnt 0x1c
        // slab 2: the row's two groups, eight codes a lane, and the activation share
        ds_store_b64 v85, v[208:209] offset:0
        ds_store_b64 v85, v[210:211] offset:128
        ds_store_b64 v85, v[212:213] offset:256
        ds_store_b64 v85, v[214:215] offset:384
        ds_store_b128 v86, v[144:147] offset:0
        ds_store_b128 v86, v[148:151] offset:16
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        // slab 2 two steps on
        global_load_dwordx4 v[208:211], v91, s[6:7] offset:128
        global_load_dwordx4 v[212:215], v91, s[6:7] offset:144
        global_load_dwordx4 v[144:147], v90, s[42:43] offset:0
        global_load_dwordx4 v[148:151], v90, s[42:43] offset:16
        v_add_u32 v90, 0x400, v90
        ds_load_b64 v[48:49], v87 offset:0
        ds_load_b64 v[52:53], v88 offset:0
        ds_load_b64 v[54:55], v88 offset:1024
        ds_load_b64 v[56:57], v88 offset:2048
        ds_load_b64 v[58:59], v88 offset:3072
        ds_load_b64 v[50:51], v87 offset:256
        ds_load_b64 v[60:61], v88 offset:256
        ds_load_b64 v[62:63], v88 offset:1280
        ds_load_b64 v[64:65], v88 offset:2304
        ds_load_b64 v[66:67], v88 offset:3328
        s_wait_dscnt 0x5
        v_wmma_f32_16x16x16_fp8_fp8 v[16:23], v[48:49], v[52:53], v[16:23]
        v_wmma_f32_16x16x16_fp8_fp8 v[24:31], v[48:49], v[54:55], v[24:31]
        v_wmma_f32_16x16x16_fp8_fp8 v[32:39], v[48:49], v[56:57], v[32:39]
        v_wmma_f32_16x16x16_fp8_fp8 v[40:47], v[48:49], v[58:59], v[40:47]
        ds_load_b64 v[48:49], v87 offset:512
        ds_load_b64 v[52:53], v88 offset:512
        ds_load_b64 v[54:55], v88 offset:1536
        ds_load_b64 v[56:57], v88 offset:2560
        ds_load_b64 v[58:59], v88 offset:3584
        s_wait_dscnt 0x5
        v_wmma_f32_16x16x16_fp8_fp8 v[16:23], v[50:51], v[60:61], v[16:23]
        v_wmma_f32_16x16x16_fp8_fp8 v[24:31], v[50:51], v[62:63], v[24:31]
        v_wmma_f32_16x16x16_fp8_fp8 v[32:39], v[50:51], v[64:65], v[32:39]
        v_wmma_f32_16x16x16_fp8_fp8 v[40:47], v[50:51], v[66:67], v[40:47]
        ds_load_b64 v[50:51], v87 offset:768
        ds_load_b64 v[60:61], v88 offset:768
        ds_load_b64 v[62:63], v88 offset:1792
        ds_load_b64 v[64:65], v88 offset:2816
        ds_load_b64 v[66:67], v88 offset:3840
        s_wait_dscnt 0x5
        v_wmma_f32_16x16x16_fp8_fp8 v[16:23], v[48:49], v[52:53], v[16:23]
        v_wmma_f32_16x16x16_fp8_fp8 v[24:31], v[48:49], v[54:55], v[24:31]
        v_wmma_f32_16x16x16_fp8_fp8 v[32:39], v[48:49], v[56:57], v[32:39]
        v_wmma_f32_16x16x16_fp8_fp8 v[40:47], v[48:49], v[58:59], v[40:47]
        s_wait_dscnt 0x0
        v_wmma_f32_16x16x16_fp8_fp8 v[16:23], v[50:51], v[60:61], v[16:23]
        v_wmma_f32_16x16x16_fp8_fp8 v[24:31], v[50:51], v[62:63], v[24:31]
        v_wmma_f32_16x16x16_fp8_fp8 v[32:39], v[50:51], v[64:65], v[32:39]
        v_wmma_f32_16x16x16_fp8_fp8 v[40:47], v[50:51], v[66:67], v[40:47]
        s_wait_loadcnt 0x1c
        // slab 3: the row's two groups, eight codes a lane, and the activation share
        ds_store_b64 v85, v[216:217] offset:8192
        ds_store_b64 v85, v[218:219] offset:8320
        ds_store_b64 v85, v[220:221] offset:8448
        ds_store_b64 v85, v[222:223] offset:8576
        ds_store_b128 v86, v[152:155] offset:8192
        ds_store_b128 v86, v[156:159] offset:8208
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        // slab 3 two steps on
        global_load_dwordx4 v[216:219], v91, s[6:7] offset:192
        global_load_dwordx4 v[220:223], v91, s[6:7] offset:208
        global_load_dwordx4 v[152:155], v90, s[42:43] offset:0
        global_load_dwordx4 v[156:159], v90, s[42:43] offset:16
        v_add_u32 v90, 0x400, v90
        ds_load_b64 v[48:49], v87 offset:8192
        ds_load_b64 v[52:53], v88 offset:8192
        ds_load_b64 v[54:55], v88 offset:9216
        ds_load_b64 v[56:57], v88 offset:10240
        ds_load_b64 v[58:59], v88 offset:11264
        ds_load_b64 v[50:51], v87 offset:8448
        ds_load_b64 v[60:61], v88 offset:8448
        ds_load_b64 v[62:63], v88 offset:9472
        ds_load_b64 v[64:65], v88 offset:10496
        ds_load_b64 v[66:67], v88 offset:11520
        s_wait_dscnt 0x5
        v_wmma_f32_16x16x16_fp8_fp8 v[16:23], v[48:49], v[52:53], v[16:23]
        v_wmma_f32_16x16x16_fp8_fp8 v[24:31], v[48:49], v[54:55], v[24:31]
        v_wmma_f32_16x16x16_fp8_fp8 v[32:39], v[48:49], v[56:57], v[32:39]
        v_wmma_f32_16x16x16_fp8_fp8 v[40:47], v[48:49], v[58:59], v[40:47]
        ds_load_b64 v[48:49], v87 offset:8704
        ds_load_b64 v[52:53], v88 offset:8704
        ds_load_b64 v[54:55], v88 offset:9728
        ds_load_b64 v[56:57], v88 offset:10752
        ds_load_b64 v[58:59], v88 offset:11776
        s_wait_dscnt 0x5
        v_wmma_f32_16x16x16_fp8_fp8 v[16:23], v[50:51], v[60:61], v[16:23]
        v_wmma_f32_16x16x16_fp8_fp8 v[24:31], v[50:51], v[62:63], v[24:31]
        v_wmma_f32_16x16x16_fp8_fp8 v[32:39], v[50:51], v[64:65], v[32:39]
        v_wmma_f32_16x16x16_fp8_fp8 v[40:47], v[50:51], v[66:67], v[40:47]
        ds_load_b64 v[50:51], v87 offset:8960
        ds_load_b64 v[60:61], v88 offset:8960
        ds_load_b64 v[62:63], v88 offset:9984
        ds_load_b64 v[64:65], v88 offset:11008
        ds_load_b64 v[66:67], v88 offset:12032
        s_wait_dscnt 0x5
        v_wmma_f32_16x16x16_fp8_fp8 v[16:23], v[48:49], v[52:53], v[16:23]
        v_wmma_f32_16x16x16_fp8_fp8 v[24:31], v[48:49], v[54:55], v[24:31]
        v_wmma_f32_16x16x16_fp8_fp8 v[32:39], v[48:49], v[56:57], v[32:39]
        v_wmma_f32_16x16x16_fp8_fp8 v[40:47], v[48:49], v[58:59], v[40:47]
        s_wait_dscnt 0x0
        v_wmma_f32_16x16x16_fp8_fp8 v[16:23], v[50:51], v[60:61], v[16:23]
        v_wmma_f32_16x16x16_fp8_fp8 v[24:31], v[50:51], v[62:63], v[24:31]
        v_wmma_f32_16x16x16_fp8_fp8 v[32:39], v[50:51], v[64:65], v[32:39]
        v_wmma_f32_16x16x16_fp8_fp8 v[40:47], v[50:51], v[66:67], v[40:47]
        s_wait_loadcnt 0x1c
        // slab 4: the row's two groups, eight codes a lane, and the activation share
        ds_store_b64 v85, v[224:225] offset:0
        ds_store_b64 v85, v[226:227] offset:128
        ds_store_b64 v85, v[228:229] offset:256
        ds_store_b64 v85, v[230:231] offset:384
        ds_store_b128 v86, v[160:163] offset:0
        ds_store_b128 v86, v[164:167] offset:16
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        // slab 4 two steps on
        v_add_u32 v91, s26, v91
        global_load_dwordx4 v[224:227], v91, s[6:7] offset:0
        global_load_dwordx4 v[228:231], v91, s[6:7] offset:16
        global_load_dwordx4 v[160:163], v90, s[42:43] offset:0
        global_load_dwordx4 v[164:167], v90, s[42:43] offset:16
        v_add_u32 v90, 0x400, v90
        ds_load_b64 v[48:49], v87 offset:0
        ds_load_b64 v[52:53], v88 offset:0
        ds_load_b64 v[54:55], v88 offset:1024
        ds_load_b64 v[56:57], v88 offset:2048
        ds_load_b64 v[58:59], v88 offset:3072
        ds_load_b64 v[50:51], v87 offset:256
        ds_load_b64 v[60:61], v88 offset:256
        ds_load_b64 v[62:63], v88 offset:1280
        ds_load_b64 v[64:65], v88 offset:2304
        ds_load_b64 v[66:67], v88 offset:3328
        s_wait_dscnt 0x5
        v_wmma_f32_16x16x16_fp8_fp8 v[16:23], v[48:49], v[52:53], v[16:23]
        v_wmma_f32_16x16x16_fp8_fp8 v[24:31], v[48:49], v[54:55], v[24:31]
        v_wmma_f32_16x16x16_fp8_fp8 v[32:39], v[48:49], v[56:57], v[32:39]
        v_wmma_f32_16x16x16_fp8_fp8 v[40:47], v[48:49], v[58:59], v[40:47]
        ds_load_b64 v[48:49], v87 offset:512
        ds_load_b64 v[52:53], v88 offset:512
        ds_load_b64 v[54:55], v88 offset:1536
        ds_load_b64 v[56:57], v88 offset:2560
        ds_load_b64 v[58:59], v88 offset:3584
        s_wait_dscnt 0x5
        v_wmma_f32_16x16x16_fp8_fp8 v[16:23], v[50:51], v[60:61], v[16:23]
        v_wmma_f32_16x16x16_fp8_fp8 v[24:31], v[50:51], v[62:63], v[24:31]
        v_wmma_f32_16x16x16_fp8_fp8 v[32:39], v[50:51], v[64:65], v[32:39]
        v_wmma_f32_16x16x16_fp8_fp8 v[40:47], v[50:51], v[66:67], v[40:47]
        ds_load_b64 v[50:51], v87 offset:768
        ds_load_b64 v[60:61], v88 offset:768
        ds_load_b64 v[62:63], v88 offset:1792
        ds_load_b64 v[64:65], v88 offset:2816
        ds_load_b64 v[66:67], v88 offset:3840
        s_wait_dscnt 0x5
        v_wmma_f32_16x16x16_fp8_fp8 v[16:23], v[48:49], v[52:53], v[16:23]
        v_wmma_f32_16x16x16_fp8_fp8 v[24:31], v[48:49], v[54:55], v[24:31]
        v_wmma_f32_16x16x16_fp8_fp8 v[32:39], v[48:49], v[56:57], v[32:39]
        v_wmma_f32_16x16x16_fp8_fp8 v[40:47], v[48:49], v[58:59], v[40:47]
        s_wait_dscnt 0x0
        v_wmma_f32_16x16x16_fp8_fp8 v[16:23], v[50:51], v[60:61], v[16:23]
        v_wmma_f32_16x16x16_fp8_fp8 v[24:31], v[50:51], v[62:63], v[24:31]
        v_wmma_f32_16x16x16_fp8_fp8 v[32:39], v[50:51], v[64:65], v[32:39]
        v_wmma_f32_16x16x16_fp8_fp8 v[40:47], v[50:51], v[66:67], v[40:47]
        s_wait_loadcnt 0x1c
        // slab 5: the row's two groups, eight codes a lane, and the activation share
        ds_store_b64 v85, v[232:233] offset:8192
        ds_store_b64 v85, v[234:235] offset:8320
        ds_store_b64 v85, v[236:237] offset:8448
        ds_store_b64 v85, v[238:239] offset:8576
        ds_store_b128 v86, v[168:171] offset:8192
        ds_store_b128 v86, v[172:175] offset:8208
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        // slab 5 two steps on
        global_load_dwordx4 v[232:235], v91, s[6:7] offset:64
        global_load_dwordx4 v[236:239], v91, s[6:7] offset:80
        global_load_dwordx4 v[168:171], v90, s[42:43] offset:0
        global_load_dwordx4 v[172:175], v90, s[42:43] offset:16
        v_add_u32 v90, 0x400, v90
        ds_load_b64 v[48:49], v87 offset:8192
        ds_load_b64 v[52:53], v88 offset:8192
        ds_load_b64 v[54:55], v88 offset:9216
        ds_load_b64 v[56:57], v88 offset:10240
        ds_load_b64 v[58:59], v88 offset:11264
        ds_load_b64 v[50:51], v87 offset:8448
        ds_load_b64 v[60:61], v88 offset:8448
        ds_load_b64 v[62:63], v88 offset:9472
        ds_load_b64 v[64:65], v88 offset:10496
        ds_load_b64 v[66:67], v88 offset:11520
        s_wait_dscnt 0x5
        v_wmma_f32_16x16x16_fp8_fp8 v[16:23], v[48:49], v[52:53], v[16:23]
        v_wmma_f32_16x16x16_fp8_fp8 v[24:31], v[48:49], v[54:55], v[24:31]
        v_wmma_f32_16x16x16_fp8_fp8 v[32:39], v[48:49], v[56:57], v[32:39]
        v_wmma_f32_16x16x16_fp8_fp8 v[40:47], v[48:49], v[58:59], v[40:47]
        ds_load_b64 v[48:49], v87 offset:8704
        ds_load_b64 v[52:53], v88 offset:8704
        ds_load_b64 v[54:55], v88 offset:9728
        ds_load_b64 v[56:57], v88 offset:10752
        ds_load_b64 v[58:59], v88 offset:11776
        s_wait_dscnt 0x5
        v_wmma_f32_16x16x16_fp8_fp8 v[16:23], v[50:51], v[60:61], v[16:23]
        v_wmma_f32_16x16x16_fp8_fp8 v[24:31], v[50:51], v[62:63], v[24:31]
        v_wmma_f32_16x16x16_fp8_fp8 v[32:39], v[50:51], v[64:65], v[32:39]
        v_wmma_f32_16x16x16_fp8_fp8 v[40:47], v[50:51], v[66:67], v[40:47]
        ds_load_b64 v[50:51], v87 offset:8960
        ds_load_b64 v[60:61], v88 offset:8960
        ds_load_b64 v[62:63], v88 offset:9984
        ds_load_b64 v[64:65], v88 offset:11008
        ds_load_b64 v[66:67], v88 offset:12032
        s_wait_dscnt 0x5
        v_wmma_f32_16x16x16_fp8_fp8 v[16:23], v[48:49], v[52:53], v[16:23]
        v_wmma_f32_16x16x16_fp8_fp8 v[24:31], v[48:49], v[54:55], v[24:31]
        v_wmma_f32_16x16x16_fp8_fp8 v[32:39], v[48:49], v[56:57], v[32:39]
        v_wmma_f32_16x16x16_fp8_fp8 v[40:47], v[48:49], v[58:59], v[40:47]
        s_wait_dscnt 0x0
        v_wmma_f32_16x16x16_fp8_fp8 v[16:23], v[50:51], v[60:61], v[16:23]
        v_wmma_f32_16x16x16_fp8_fp8 v[24:31], v[50:51], v[62:63], v[24:31]
        v_wmma_f32_16x16x16_fp8_fp8 v[32:39], v[50:51], v[64:65], v[32:39]
        v_wmma_f32_16x16x16_fp8_fp8 v[40:47], v[50:51], v[66:67], v[40:47]
        s_wait_loadcnt 0x1c
        // slab 6: the row's two groups, eight codes a lane, and the activation share
        ds_store_b64 v85, v[240:241] offset:0
        ds_store_b64 v85, v[242:243] offset:128
        ds_store_b64 v85, v[244:245] offset:256
        ds_store_b64 v85, v[246:247] offset:384
        ds_store_b128 v86, v[176:179] offset:0
        ds_store_b128 v86, v[180:183] offset:16
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        // slab 6 two steps on
        global_load_dwordx4 v[240:243], v91, s[6:7] offset:128
        global_load_dwordx4 v[244:247], v91, s[6:7] offset:144
        global_load_dwordx4 v[176:179], v90, s[42:43] offset:0
        global_load_dwordx4 v[180:183], v90, s[42:43] offset:16
        v_add_u32 v90, 0x400, v90
        ds_load_b64 v[48:49], v87 offset:0
        ds_load_b64 v[52:53], v88 offset:0
        ds_load_b64 v[54:55], v88 offset:1024
        ds_load_b64 v[56:57], v88 offset:2048
        ds_load_b64 v[58:59], v88 offset:3072
        ds_load_b64 v[50:51], v87 offset:256
        ds_load_b64 v[60:61], v88 offset:256
        ds_load_b64 v[62:63], v88 offset:1280
        ds_load_b64 v[64:65], v88 offset:2304
        ds_load_b64 v[66:67], v88 offset:3328
        s_wait_dscnt 0x5
        v_wmma_f32_16x16x16_fp8_fp8 v[16:23], v[48:49], v[52:53], v[16:23]
        v_wmma_f32_16x16x16_fp8_fp8 v[24:31], v[48:49], v[54:55], v[24:31]
        v_wmma_f32_16x16x16_fp8_fp8 v[32:39], v[48:49], v[56:57], v[32:39]
        v_wmma_f32_16x16x16_fp8_fp8 v[40:47], v[48:49], v[58:59], v[40:47]
        ds_load_b64 v[48:49], v87 offset:512
        ds_load_b64 v[52:53], v88 offset:512
        ds_load_b64 v[54:55], v88 offset:1536
        ds_load_b64 v[56:57], v88 offset:2560
        ds_load_b64 v[58:59], v88 offset:3584
        s_wait_dscnt 0x5
        v_wmma_f32_16x16x16_fp8_fp8 v[16:23], v[50:51], v[60:61], v[16:23]
        v_wmma_f32_16x16x16_fp8_fp8 v[24:31], v[50:51], v[62:63], v[24:31]
        v_wmma_f32_16x16x16_fp8_fp8 v[32:39], v[50:51], v[64:65], v[32:39]
        v_wmma_f32_16x16x16_fp8_fp8 v[40:47], v[50:51], v[66:67], v[40:47]
        ds_load_b64 v[50:51], v87 offset:768
        ds_load_b64 v[60:61], v88 offset:768
        ds_load_b64 v[62:63], v88 offset:1792
        ds_load_b64 v[64:65], v88 offset:2816
        ds_load_b64 v[66:67], v88 offset:3840
        s_wait_dscnt 0x5
        v_wmma_f32_16x16x16_fp8_fp8 v[16:23], v[48:49], v[52:53], v[16:23]
        v_wmma_f32_16x16x16_fp8_fp8 v[24:31], v[48:49], v[54:55], v[24:31]
        v_wmma_f32_16x16x16_fp8_fp8 v[32:39], v[48:49], v[56:57], v[32:39]
        v_wmma_f32_16x16x16_fp8_fp8 v[40:47], v[48:49], v[58:59], v[40:47]
        s_wait_dscnt 0x0
        v_wmma_f32_16x16x16_fp8_fp8 v[16:23], v[50:51], v[60:61], v[16:23]
        v_wmma_f32_16x16x16_fp8_fp8 v[24:31], v[50:51], v[62:63], v[24:31]
        v_wmma_f32_16x16x16_fp8_fp8 v[32:39], v[50:51], v[64:65], v[32:39]
        v_wmma_f32_16x16x16_fp8_fp8 v[40:47], v[50:51], v[66:67], v[40:47]
        s_wait_loadcnt 0x1c
        // slab 7: the row's two groups, eight codes a lane, and the activation share
        ds_store_b64 v85, v[248:249] offset:8192
        ds_store_b64 v85, v[250:251] offset:8320
        ds_store_b64 v85, v[252:253] offset:8448
        ds_store_b64 v85, v[254:255] offset:8576
        ds_store_b128 v86, v[184:187] offset:8192
        ds_store_b128 v86, v[188:191] offset:8208
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        // slab 7 two steps on
        global_load_dwordx4 v[248:251], v91, s[6:7] offset:192
        global_load_dwordx4 v[252:255], v91, s[6:7] offset:208
        global_load_dwordx4 v[184:187], v90, s[42:43] offset:0
        global_load_dwordx4 v[188:191], v90, s[42:43] offset:16
        v_add_u32 v90, 0x400, v90
        ds_load_b64 v[48:49], v87 offset:8192
        ds_load_b64 v[52:53], v88 offset:8192
        ds_load_b64 v[54:55], v88 offset:9216
        ds_load_b64 v[56:57], v88 offset:10240
        ds_load_b64 v[58:59], v88 offset:11264
        ds_load_b64 v[50:51], v87 offset:8448
        ds_load_b64 v[60:61], v88 offset:8448
        ds_load_b64 v[62:63], v88 offset:9472
        ds_load_b64 v[64:65], v88 offset:10496
        ds_load_b64 v[66:67], v88 offset:11520
        s_wait_dscnt 0x5
        v_wmma_f32_16x16x16_fp8_fp8 v[16:23], v[48:49], v[52:53], v[16:23]
        v_wmma_f32_16x16x16_fp8_fp8 v[24:31], v[48:49], v[54:55], v[24:31]
        v_wmma_f32_16x16x16_fp8_fp8 v[32:39], v[48:49], v[56:57], v[32:39]
        v_wmma_f32_16x16x16_fp8_fp8 v[40:47], v[48:49], v[58:59], v[40:47]
        ds_load_b64 v[48:49], v87 offset:8704
        ds_load_b64 v[52:53], v88 offset:8704
        ds_load_b64 v[54:55], v88 offset:9728
        ds_load_b64 v[56:57], v88 offset:10752
        ds_load_b64 v[58:59], v88 offset:11776
        s_wait_dscnt 0x5
        v_wmma_f32_16x16x16_fp8_fp8 v[16:23], v[50:51], v[60:61], v[16:23]
        v_wmma_f32_16x16x16_fp8_fp8 v[24:31], v[50:51], v[62:63], v[24:31]
        v_wmma_f32_16x16x16_fp8_fp8 v[32:39], v[50:51], v[64:65], v[32:39]
        v_wmma_f32_16x16x16_fp8_fp8 v[40:47], v[50:51], v[66:67], v[40:47]
        ds_load_b64 v[50:51], v87 offset:8960
        ds_load_b64 v[60:61], v88 offset:8960
        ds_load_b64 v[62:63], v88 offset:9984
        ds_load_b64 v[64:65], v88 offset:11008
        ds_load_b64 v[66:67], v88 offset:12032
        s_wait_dscnt 0x5
        v_wmma_f32_16x16x16_fp8_fp8 v[16:23], v[48:49], v[52:53], v[16:23]
        v_wmma_f32_16x16x16_fp8_fp8 v[24:31], v[48:49], v[54:55], v[24:31]
        v_wmma_f32_16x16x16_fp8_fp8 v[32:39], v[48:49], v[56:57], v[32:39]
        v_wmma_f32_16x16x16_fp8_fp8 v[40:47], v[48:49], v[58:59], v[40:47]
        s_wait_dscnt 0x0
        v_wmma_f32_16x16x16_fp8_fp8 v[16:23], v[50:51], v[60:61], v[16:23]
        v_wmma_f32_16x16x16_fp8_fp8 v[24:31], v[50:51], v[62:63], v[24:31]
        v_wmma_f32_16x16x16_fp8_fp8 v[32:39], v[50:51], v[64:65], v[32:39]
        v_wmma_f32_16x16x16_fp8_fp8 v[40:47], v[50:51], v[66:67], v[40:47]
        s_add_i32 s21, s21, -1
        s_branch .Lpair
.Ltail:
        s_wait_loadcnt 0x1c
        // slab 0: the row's two groups, eight codes a lane, and the activation share
        ds_store_b64 v85, v[192:193] offset:0
        ds_store_b64 v85, v[194:195] offset:128
        ds_store_b64 v85, v[196:197] offset:256
        ds_store_b64 v85, v[198:199] offset:384
        ds_store_b128 v86, v[128:131] offset:0
        ds_store_b128 v86, v[132:135] offset:16
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        ds_load_b64 v[48:49], v87 offset:0
        ds_load_b64 v[52:53], v88 offset:0
        ds_load_b64 v[54:55], v88 offset:1024
        ds_load_b64 v[56:57], v88 offset:2048
        ds_load_b64 v[58:59], v88 offset:3072
        ds_load_b64 v[50:51], v87 offset:256
        ds_load_b64 v[60:61], v88 offset:256
        ds_load_b64 v[62:63], v88 offset:1280
        ds_load_b64 v[64:65], v88 offset:2304
        ds_load_b64 v[66:67], v88 offset:3328
        s_wait_dscnt 0x5
        v_wmma_f32_16x16x16_fp8_fp8 v[16:23], v[48:49], v[52:53], v[16:23]
        v_wmma_f32_16x16x16_fp8_fp8 v[24:31], v[48:49], v[54:55], v[24:31]
        v_wmma_f32_16x16x16_fp8_fp8 v[32:39], v[48:49], v[56:57], v[32:39]
        v_wmma_f32_16x16x16_fp8_fp8 v[40:47], v[48:49], v[58:59], v[40:47]
        ds_load_b64 v[48:49], v87 offset:512
        ds_load_b64 v[52:53], v88 offset:512
        ds_load_b64 v[54:55], v88 offset:1536
        ds_load_b64 v[56:57], v88 offset:2560
        ds_load_b64 v[58:59], v88 offset:3584
        s_wait_dscnt 0x5
        v_wmma_f32_16x16x16_fp8_fp8 v[16:23], v[50:51], v[60:61], v[16:23]
        v_wmma_f32_16x16x16_fp8_fp8 v[24:31], v[50:51], v[62:63], v[24:31]
        v_wmma_f32_16x16x16_fp8_fp8 v[32:39], v[50:51], v[64:65], v[32:39]
        v_wmma_f32_16x16x16_fp8_fp8 v[40:47], v[50:51], v[66:67], v[40:47]
        ds_load_b64 v[50:51], v87 offset:768
        ds_load_b64 v[60:61], v88 offset:768
        ds_load_b64 v[62:63], v88 offset:1792
        ds_load_b64 v[64:65], v88 offset:2816
        ds_load_b64 v[66:67], v88 offset:3840
        s_wait_dscnt 0x5
        v_wmma_f32_16x16x16_fp8_fp8 v[16:23], v[48:49], v[52:53], v[16:23]
        v_wmma_f32_16x16x16_fp8_fp8 v[24:31], v[48:49], v[54:55], v[24:31]
        v_wmma_f32_16x16x16_fp8_fp8 v[32:39], v[48:49], v[56:57], v[32:39]
        v_wmma_f32_16x16x16_fp8_fp8 v[40:47], v[48:49], v[58:59], v[40:47]
        s_wait_dscnt 0x0
        v_wmma_f32_16x16x16_fp8_fp8 v[16:23], v[50:51], v[60:61], v[16:23]
        v_wmma_f32_16x16x16_fp8_fp8 v[24:31], v[50:51], v[62:63], v[24:31]
        v_wmma_f32_16x16x16_fp8_fp8 v[32:39], v[50:51], v[64:65], v[32:39]
        v_wmma_f32_16x16x16_fp8_fp8 v[40:47], v[50:51], v[66:67], v[40:47]
        s_wait_loadcnt 0x18
        // slab 1: the row's two groups, eight codes a lane, and the activation share
        ds_store_b64 v85, v[200:201] offset:8192
        ds_store_b64 v85, v[202:203] offset:8320
        ds_store_b64 v85, v[204:205] offset:8448
        ds_store_b64 v85, v[206:207] offset:8576
        ds_store_b128 v86, v[136:139] offset:8192
        ds_store_b128 v86, v[140:143] offset:8208
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        ds_load_b64 v[48:49], v87 offset:8192
        ds_load_b64 v[52:53], v88 offset:8192
        ds_load_b64 v[54:55], v88 offset:9216
        ds_load_b64 v[56:57], v88 offset:10240
        ds_load_b64 v[58:59], v88 offset:11264
        ds_load_b64 v[50:51], v87 offset:8448
        ds_load_b64 v[60:61], v88 offset:8448
        ds_load_b64 v[62:63], v88 offset:9472
        ds_load_b64 v[64:65], v88 offset:10496
        ds_load_b64 v[66:67], v88 offset:11520
        s_wait_dscnt 0x5
        v_wmma_f32_16x16x16_fp8_fp8 v[16:23], v[48:49], v[52:53], v[16:23]
        v_wmma_f32_16x16x16_fp8_fp8 v[24:31], v[48:49], v[54:55], v[24:31]
        v_wmma_f32_16x16x16_fp8_fp8 v[32:39], v[48:49], v[56:57], v[32:39]
        v_wmma_f32_16x16x16_fp8_fp8 v[40:47], v[48:49], v[58:59], v[40:47]
        ds_load_b64 v[48:49], v87 offset:8704
        ds_load_b64 v[52:53], v88 offset:8704
        ds_load_b64 v[54:55], v88 offset:9728
        ds_load_b64 v[56:57], v88 offset:10752
        ds_load_b64 v[58:59], v88 offset:11776
        s_wait_dscnt 0x5
        v_wmma_f32_16x16x16_fp8_fp8 v[16:23], v[50:51], v[60:61], v[16:23]
        v_wmma_f32_16x16x16_fp8_fp8 v[24:31], v[50:51], v[62:63], v[24:31]
        v_wmma_f32_16x16x16_fp8_fp8 v[32:39], v[50:51], v[64:65], v[32:39]
        v_wmma_f32_16x16x16_fp8_fp8 v[40:47], v[50:51], v[66:67], v[40:47]
        ds_load_b64 v[50:51], v87 offset:8960
        ds_load_b64 v[60:61], v88 offset:8960
        ds_load_b64 v[62:63], v88 offset:9984
        ds_load_b64 v[64:65], v88 offset:11008
        ds_load_b64 v[66:67], v88 offset:12032
        s_wait_dscnt 0x5
        v_wmma_f32_16x16x16_fp8_fp8 v[16:23], v[48:49], v[52:53], v[16:23]
        v_wmma_f32_16x16x16_fp8_fp8 v[24:31], v[48:49], v[54:55], v[24:31]
        v_wmma_f32_16x16x16_fp8_fp8 v[32:39], v[48:49], v[56:57], v[32:39]
        v_wmma_f32_16x16x16_fp8_fp8 v[40:47], v[48:49], v[58:59], v[40:47]
        s_wait_dscnt 0x0
        v_wmma_f32_16x16x16_fp8_fp8 v[16:23], v[50:51], v[60:61], v[16:23]
        v_wmma_f32_16x16x16_fp8_fp8 v[24:31], v[50:51], v[62:63], v[24:31]
        v_wmma_f32_16x16x16_fp8_fp8 v[32:39], v[50:51], v[64:65], v[32:39]
        v_wmma_f32_16x16x16_fp8_fp8 v[40:47], v[50:51], v[66:67], v[40:47]
        s_wait_loadcnt 0x14
        // slab 2: the row's two groups, eight codes a lane, and the activation share
        ds_store_b64 v85, v[208:209] offset:0
        ds_store_b64 v85, v[210:211] offset:128
        ds_store_b64 v85, v[212:213] offset:256
        ds_store_b64 v85, v[214:215] offset:384
        ds_store_b128 v86, v[144:147] offset:0
        ds_store_b128 v86, v[148:151] offset:16
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        ds_load_b64 v[48:49], v87 offset:0
        ds_load_b64 v[52:53], v88 offset:0
        ds_load_b64 v[54:55], v88 offset:1024
        ds_load_b64 v[56:57], v88 offset:2048
        ds_load_b64 v[58:59], v88 offset:3072
        ds_load_b64 v[50:51], v87 offset:256
        ds_load_b64 v[60:61], v88 offset:256
        ds_load_b64 v[62:63], v88 offset:1280
        ds_load_b64 v[64:65], v88 offset:2304
        ds_load_b64 v[66:67], v88 offset:3328
        s_wait_dscnt 0x5
        v_wmma_f32_16x16x16_fp8_fp8 v[16:23], v[48:49], v[52:53], v[16:23]
        v_wmma_f32_16x16x16_fp8_fp8 v[24:31], v[48:49], v[54:55], v[24:31]
        v_wmma_f32_16x16x16_fp8_fp8 v[32:39], v[48:49], v[56:57], v[32:39]
        v_wmma_f32_16x16x16_fp8_fp8 v[40:47], v[48:49], v[58:59], v[40:47]
        ds_load_b64 v[48:49], v87 offset:512
        ds_load_b64 v[52:53], v88 offset:512
        ds_load_b64 v[54:55], v88 offset:1536
        ds_load_b64 v[56:57], v88 offset:2560
        ds_load_b64 v[58:59], v88 offset:3584
        s_wait_dscnt 0x5
        v_wmma_f32_16x16x16_fp8_fp8 v[16:23], v[50:51], v[60:61], v[16:23]
        v_wmma_f32_16x16x16_fp8_fp8 v[24:31], v[50:51], v[62:63], v[24:31]
        v_wmma_f32_16x16x16_fp8_fp8 v[32:39], v[50:51], v[64:65], v[32:39]
        v_wmma_f32_16x16x16_fp8_fp8 v[40:47], v[50:51], v[66:67], v[40:47]
        ds_load_b64 v[50:51], v87 offset:768
        ds_load_b64 v[60:61], v88 offset:768
        ds_load_b64 v[62:63], v88 offset:1792
        ds_load_b64 v[64:65], v88 offset:2816
        ds_load_b64 v[66:67], v88 offset:3840
        s_wait_dscnt 0x5
        v_wmma_f32_16x16x16_fp8_fp8 v[16:23], v[48:49], v[52:53], v[16:23]
        v_wmma_f32_16x16x16_fp8_fp8 v[24:31], v[48:49], v[54:55], v[24:31]
        v_wmma_f32_16x16x16_fp8_fp8 v[32:39], v[48:49], v[56:57], v[32:39]
        v_wmma_f32_16x16x16_fp8_fp8 v[40:47], v[48:49], v[58:59], v[40:47]
        s_wait_dscnt 0x0
        v_wmma_f32_16x16x16_fp8_fp8 v[16:23], v[50:51], v[60:61], v[16:23]
        v_wmma_f32_16x16x16_fp8_fp8 v[24:31], v[50:51], v[62:63], v[24:31]
        v_wmma_f32_16x16x16_fp8_fp8 v[32:39], v[50:51], v[64:65], v[32:39]
        v_wmma_f32_16x16x16_fp8_fp8 v[40:47], v[50:51], v[66:67], v[40:47]
        s_wait_loadcnt 0x10
        // slab 3: the row's two groups, eight codes a lane, and the activation share
        ds_store_b64 v85, v[216:217] offset:8192
        ds_store_b64 v85, v[218:219] offset:8320
        ds_store_b64 v85, v[220:221] offset:8448
        ds_store_b64 v85, v[222:223] offset:8576
        ds_store_b128 v86, v[152:155] offset:8192
        ds_store_b128 v86, v[156:159] offset:8208
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        ds_load_b64 v[48:49], v87 offset:8192
        ds_load_b64 v[52:53], v88 offset:8192
        ds_load_b64 v[54:55], v88 offset:9216
        ds_load_b64 v[56:57], v88 offset:10240
        ds_load_b64 v[58:59], v88 offset:11264
        ds_load_b64 v[50:51], v87 offset:8448
        ds_load_b64 v[60:61], v88 offset:8448
        ds_load_b64 v[62:63], v88 offset:9472
        ds_load_b64 v[64:65], v88 offset:10496
        ds_load_b64 v[66:67], v88 offset:11520
        s_wait_dscnt 0x5
        v_wmma_f32_16x16x16_fp8_fp8 v[16:23], v[48:49], v[52:53], v[16:23]
        v_wmma_f32_16x16x16_fp8_fp8 v[24:31], v[48:49], v[54:55], v[24:31]
        v_wmma_f32_16x16x16_fp8_fp8 v[32:39], v[48:49], v[56:57], v[32:39]
        v_wmma_f32_16x16x16_fp8_fp8 v[40:47], v[48:49], v[58:59], v[40:47]
        ds_load_b64 v[48:49], v87 offset:8704
        ds_load_b64 v[52:53], v88 offset:8704
        ds_load_b64 v[54:55], v88 offset:9728
        ds_load_b64 v[56:57], v88 offset:10752
        ds_load_b64 v[58:59], v88 offset:11776
        s_wait_dscnt 0x5
        v_wmma_f32_16x16x16_fp8_fp8 v[16:23], v[50:51], v[60:61], v[16:23]
        v_wmma_f32_16x16x16_fp8_fp8 v[24:31], v[50:51], v[62:63], v[24:31]
        v_wmma_f32_16x16x16_fp8_fp8 v[32:39], v[50:51], v[64:65], v[32:39]
        v_wmma_f32_16x16x16_fp8_fp8 v[40:47], v[50:51], v[66:67], v[40:47]
        ds_load_b64 v[50:51], v87 offset:8960
        ds_load_b64 v[60:61], v88 offset:8960
        ds_load_b64 v[62:63], v88 offset:9984
        ds_load_b64 v[64:65], v88 offset:11008
        ds_load_b64 v[66:67], v88 offset:12032
        s_wait_dscnt 0x5
        v_wmma_f32_16x16x16_fp8_fp8 v[16:23], v[48:49], v[52:53], v[16:23]
        v_wmma_f32_16x16x16_fp8_fp8 v[24:31], v[48:49], v[54:55], v[24:31]
        v_wmma_f32_16x16x16_fp8_fp8 v[32:39], v[48:49], v[56:57], v[32:39]
        v_wmma_f32_16x16x16_fp8_fp8 v[40:47], v[48:49], v[58:59], v[40:47]
        s_wait_dscnt 0x0
        v_wmma_f32_16x16x16_fp8_fp8 v[16:23], v[50:51], v[60:61], v[16:23]
        v_wmma_f32_16x16x16_fp8_fp8 v[24:31], v[50:51], v[62:63], v[24:31]
        v_wmma_f32_16x16x16_fp8_fp8 v[32:39], v[50:51], v[64:65], v[32:39]
        v_wmma_f32_16x16x16_fp8_fp8 v[40:47], v[50:51], v[66:67], v[40:47]
        s_wait_loadcnt 0xc
        // slab 4: the row's two groups, eight codes a lane, and the activation share
        ds_store_b64 v85, v[224:225] offset:0
        ds_store_b64 v85, v[226:227] offset:128
        ds_store_b64 v85, v[228:229] offset:256
        ds_store_b64 v85, v[230:231] offset:384
        ds_store_b128 v86, v[160:163] offset:0
        ds_store_b128 v86, v[164:167] offset:16
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        ds_load_b64 v[48:49], v87 offset:0
        ds_load_b64 v[52:53], v88 offset:0
        ds_load_b64 v[54:55], v88 offset:1024
        ds_load_b64 v[56:57], v88 offset:2048
        ds_load_b64 v[58:59], v88 offset:3072
        ds_load_b64 v[50:51], v87 offset:256
        ds_load_b64 v[60:61], v88 offset:256
        ds_load_b64 v[62:63], v88 offset:1280
        ds_load_b64 v[64:65], v88 offset:2304
        ds_load_b64 v[66:67], v88 offset:3328
        s_wait_dscnt 0x5
        v_wmma_f32_16x16x16_fp8_fp8 v[16:23], v[48:49], v[52:53], v[16:23]
        v_wmma_f32_16x16x16_fp8_fp8 v[24:31], v[48:49], v[54:55], v[24:31]
        v_wmma_f32_16x16x16_fp8_fp8 v[32:39], v[48:49], v[56:57], v[32:39]
        v_wmma_f32_16x16x16_fp8_fp8 v[40:47], v[48:49], v[58:59], v[40:47]
        ds_load_b64 v[48:49], v87 offset:512
        ds_load_b64 v[52:53], v88 offset:512
        ds_load_b64 v[54:55], v88 offset:1536
        ds_load_b64 v[56:57], v88 offset:2560
        ds_load_b64 v[58:59], v88 offset:3584
        s_wait_dscnt 0x5
        v_wmma_f32_16x16x16_fp8_fp8 v[16:23], v[50:51], v[60:61], v[16:23]
        v_wmma_f32_16x16x16_fp8_fp8 v[24:31], v[50:51], v[62:63], v[24:31]
        v_wmma_f32_16x16x16_fp8_fp8 v[32:39], v[50:51], v[64:65], v[32:39]
        v_wmma_f32_16x16x16_fp8_fp8 v[40:47], v[50:51], v[66:67], v[40:47]
        ds_load_b64 v[50:51], v87 offset:768
        ds_load_b64 v[60:61], v88 offset:768
        ds_load_b64 v[62:63], v88 offset:1792
        ds_load_b64 v[64:65], v88 offset:2816
        ds_load_b64 v[66:67], v88 offset:3840
        s_wait_dscnt 0x5
        v_wmma_f32_16x16x16_fp8_fp8 v[16:23], v[48:49], v[52:53], v[16:23]
        v_wmma_f32_16x16x16_fp8_fp8 v[24:31], v[48:49], v[54:55], v[24:31]
        v_wmma_f32_16x16x16_fp8_fp8 v[32:39], v[48:49], v[56:57], v[32:39]
        v_wmma_f32_16x16x16_fp8_fp8 v[40:47], v[48:49], v[58:59], v[40:47]
        s_wait_dscnt 0x0
        v_wmma_f32_16x16x16_fp8_fp8 v[16:23], v[50:51], v[60:61], v[16:23]
        v_wmma_f32_16x16x16_fp8_fp8 v[24:31], v[50:51], v[62:63], v[24:31]
        v_wmma_f32_16x16x16_fp8_fp8 v[32:39], v[50:51], v[64:65], v[32:39]
        v_wmma_f32_16x16x16_fp8_fp8 v[40:47], v[50:51], v[66:67], v[40:47]
        s_wait_loadcnt 0x8
        // slab 5: the row's two groups, eight codes a lane, and the activation share
        ds_store_b64 v85, v[232:233] offset:8192
        ds_store_b64 v85, v[234:235] offset:8320
        ds_store_b64 v85, v[236:237] offset:8448
        ds_store_b64 v85, v[238:239] offset:8576
        ds_store_b128 v86, v[168:171] offset:8192
        ds_store_b128 v86, v[172:175] offset:8208
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        ds_load_b64 v[48:49], v87 offset:8192
        ds_load_b64 v[52:53], v88 offset:8192
        ds_load_b64 v[54:55], v88 offset:9216
        ds_load_b64 v[56:57], v88 offset:10240
        ds_load_b64 v[58:59], v88 offset:11264
        ds_load_b64 v[50:51], v87 offset:8448
        ds_load_b64 v[60:61], v88 offset:8448
        ds_load_b64 v[62:63], v88 offset:9472
        ds_load_b64 v[64:65], v88 offset:10496
        ds_load_b64 v[66:67], v88 offset:11520
        s_wait_dscnt 0x5
        v_wmma_f32_16x16x16_fp8_fp8 v[16:23], v[48:49], v[52:53], v[16:23]
        v_wmma_f32_16x16x16_fp8_fp8 v[24:31], v[48:49], v[54:55], v[24:31]
        v_wmma_f32_16x16x16_fp8_fp8 v[32:39], v[48:49], v[56:57], v[32:39]
        v_wmma_f32_16x16x16_fp8_fp8 v[40:47], v[48:49], v[58:59], v[40:47]
        ds_load_b64 v[48:49], v87 offset:8704
        ds_load_b64 v[52:53], v88 offset:8704
        ds_load_b64 v[54:55], v88 offset:9728
        ds_load_b64 v[56:57], v88 offset:10752
        ds_load_b64 v[58:59], v88 offset:11776
        s_wait_dscnt 0x5
        v_wmma_f32_16x16x16_fp8_fp8 v[16:23], v[50:51], v[60:61], v[16:23]
        v_wmma_f32_16x16x16_fp8_fp8 v[24:31], v[50:51], v[62:63], v[24:31]
        v_wmma_f32_16x16x16_fp8_fp8 v[32:39], v[50:51], v[64:65], v[32:39]
        v_wmma_f32_16x16x16_fp8_fp8 v[40:47], v[50:51], v[66:67], v[40:47]
        ds_load_b64 v[50:51], v87 offset:8960
        ds_load_b64 v[60:61], v88 offset:8960
        ds_load_b64 v[62:63], v88 offset:9984
        ds_load_b64 v[64:65], v88 offset:11008
        ds_load_b64 v[66:67], v88 offset:12032
        s_wait_dscnt 0x5
        v_wmma_f32_16x16x16_fp8_fp8 v[16:23], v[48:49], v[52:53], v[16:23]
        v_wmma_f32_16x16x16_fp8_fp8 v[24:31], v[48:49], v[54:55], v[24:31]
        v_wmma_f32_16x16x16_fp8_fp8 v[32:39], v[48:49], v[56:57], v[32:39]
        v_wmma_f32_16x16x16_fp8_fp8 v[40:47], v[48:49], v[58:59], v[40:47]
        s_wait_dscnt 0x0
        v_wmma_f32_16x16x16_fp8_fp8 v[16:23], v[50:51], v[60:61], v[16:23]
        v_wmma_f32_16x16x16_fp8_fp8 v[24:31], v[50:51], v[62:63], v[24:31]
        v_wmma_f32_16x16x16_fp8_fp8 v[32:39], v[50:51], v[64:65], v[32:39]
        v_wmma_f32_16x16x16_fp8_fp8 v[40:47], v[50:51], v[66:67], v[40:47]
        s_wait_loadcnt 0x4
        // slab 6: the row's two groups, eight codes a lane, and the activation share
        ds_store_b64 v85, v[240:241] offset:0
        ds_store_b64 v85, v[242:243] offset:128
        ds_store_b64 v85, v[244:245] offset:256
        ds_store_b64 v85, v[246:247] offset:384
        ds_store_b128 v86, v[176:179] offset:0
        ds_store_b128 v86, v[180:183] offset:16
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        ds_load_b64 v[48:49], v87 offset:0
        ds_load_b64 v[52:53], v88 offset:0
        ds_load_b64 v[54:55], v88 offset:1024
        ds_load_b64 v[56:57], v88 offset:2048
        ds_load_b64 v[58:59], v88 offset:3072
        ds_load_b64 v[50:51], v87 offset:256
        ds_load_b64 v[60:61], v88 offset:256
        ds_load_b64 v[62:63], v88 offset:1280
        ds_load_b64 v[64:65], v88 offset:2304
        ds_load_b64 v[66:67], v88 offset:3328
        s_wait_dscnt 0x5
        v_wmma_f32_16x16x16_fp8_fp8 v[16:23], v[48:49], v[52:53], v[16:23]
        v_wmma_f32_16x16x16_fp8_fp8 v[24:31], v[48:49], v[54:55], v[24:31]
        v_wmma_f32_16x16x16_fp8_fp8 v[32:39], v[48:49], v[56:57], v[32:39]
        v_wmma_f32_16x16x16_fp8_fp8 v[40:47], v[48:49], v[58:59], v[40:47]
        ds_load_b64 v[48:49], v87 offset:512
        ds_load_b64 v[52:53], v88 offset:512
        ds_load_b64 v[54:55], v88 offset:1536
        ds_load_b64 v[56:57], v88 offset:2560
        ds_load_b64 v[58:59], v88 offset:3584
        s_wait_dscnt 0x5
        v_wmma_f32_16x16x16_fp8_fp8 v[16:23], v[50:51], v[60:61], v[16:23]
        v_wmma_f32_16x16x16_fp8_fp8 v[24:31], v[50:51], v[62:63], v[24:31]
        v_wmma_f32_16x16x16_fp8_fp8 v[32:39], v[50:51], v[64:65], v[32:39]
        v_wmma_f32_16x16x16_fp8_fp8 v[40:47], v[50:51], v[66:67], v[40:47]
        ds_load_b64 v[50:51], v87 offset:768
        ds_load_b64 v[60:61], v88 offset:768
        ds_load_b64 v[62:63], v88 offset:1792
        ds_load_b64 v[64:65], v88 offset:2816
        ds_load_b64 v[66:67], v88 offset:3840
        s_wait_dscnt 0x5
        v_wmma_f32_16x16x16_fp8_fp8 v[16:23], v[48:49], v[52:53], v[16:23]
        v_wmma_f32_16x16x16_fp8_fp8 v[24:31], v[48:49], v[54:55], v[24:31]
        v_wmma_f32_16x16x16_fp8_fp8 v[32:39], v[48:49], v[56:57], v[32:39]
        v_wmma_f32_16x16x16_fp8_fp8 v[40:47], v[48:49], v[58:59], v[40:47]
        s_wait_dscnt 0x0
        v_wmma_f32_16x16x16_fp8_fp8 v[16:23], v[50:51], v[60:61], v[16:23]
        v_wmma_f32_16x16x16_fp8_fp8 v[24:31], v[50:51], v[62:63], v[24:31]
        v_wmma_f32_16x16x16_fp8_fp8 v[32:39], v[50:51], v[64:65], v[32:39]
        v_wmma_f32_16x16x16_fp8_fp8 v[40:47], v[50:51], v[66:67], v[40:47]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        // slab 7: the row's two groups, eight codes a lane, and the activation share
        ds_store_b64 v85, v[248:249] offset:8192
        ds_store_b64 v85, v[250:251] offset:8320
        ds_store_b64 v85, v[252:253] offset:8448
        ds_store_b64 v85, v[254:255] offset:8576
        ds_store_b128 v86, v[184:187] offset:8192
        ds_store_b128 v86, v[188:191] offset:8208
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        ds_load_b64 v[48:49], v87 offset:8192
        ds_load_b64 v[52:53], v88 offset:8192
        ds_load_b64 v[54:55], v88 offset:9216
        ds_load_b64 v[56:57], v88 offset:10240
        ds_load_b64 v[58:59], v88 offset:11264
        ds_load_b64 v[50:51], v87 offset:8448
        ds_load_b64 v[60:61], v88 offset:8448
        ds_load_b64 v[62:63], v88 offset:9472
        ds_load_b64 v[64:65], v88 offset:10496
        ds_load_b64 v[66:67], v88 offset:11520
        s_wait_dscnt 0x5
        v_wmma_f32_16x16x16_fp8_fp8 v[16:23], v[48:49], v[52:53], v[16:23]
        v_wmma_f32_16x16x16_fp8_fp8 v[24:31], v[48:49], v[54:55], v[24:31]
        v_wmma_f32_16x16x16_fp8_fp8 v[32:39], v[48:49], v[56:57], v[32:39]
        v_wmma_f32_16x16x16_fp8_fp8 v[40:47], v[48:49], v[58:59], v[40:47]
        ds_load_b64 v[48:49], v87 offset:8704
        ds_load_b64 v[52:53], v88 offset:8704
        ds_load_b64 v[54:55], v88 offset:9728
        ds_load_b64 v[56:57], v88 offset:10752
        ds_load_b64 v[58:59], v88 offset:11776
        s_wait_dscnt 0x5
        v_wmma_f32_16x16x16_fp8_fp8 v[16:23], v[50:51], v[60:61], v[16:23]
        v_wmma_f32_16x16x16_fp8_fp8 v[24:31], v[50:51], v[62:63], v[24:31]
        v_wmma_f32_16x16x16_fp8_fp8 v[32:39], v[50:51], v[64:65], v[32:39]
        v_wmma_f32_16x16x16_fp8_fp8 v[40:47], v[50:51], v[66:67], v[40:47]
        ds_load_b64 v[50:51], v87 offset:8960
        ds_load_b64 v[60:61], v88 offset:8960
        ds_load_b64 v[62:63], v88 offset:9984
        ds_load_b64 v[64:65], v88 offset:11008
        ds_load_b64 v[66:67], v88 offset:12032
        s_wait_dscnt 0x5
        v_wmma_f32_16x16x16_fp8_fp8 v[16:23], v[48:49], v[52:53], v[16:23]
        v_wmma_f32_16x16x16_fp8_fp8 v[24:31], v[48:49], v[54:55], v[24:31]
        v_wmma_f32_16x16x16_fp8_fp8 v[32:39], v[48:49], v[56:57], v[32:39]
        v_wmma_f32_16x16x16_fp8_fp8 v[40:47], v[48:49], v[58:59], v[40:47]
        s_wait_dscnt 0x0
        v_wmma_f32_16x16x16_fp8_fp8 v[16:23], v[50:51], v[60:61], v[16:23]
        v_wmma_f32_16x16x16_fp8_fp8 v[24:31], v[50:51], v[62:63], v[24:31]
        v_wmma_f32_16x16x16_fp8_fp8 v[32:39], v[50:51], v[64:65], v[32:39]
        v_wmma_f32_16x16x16_fp8_fp8 v[40:47], v[50:51], v[66:67], v[40:47]
        // each value times its row's scale and then its token's
        v_add_u32 v80, s19, v3
        v_lshlrev_b32 v81, 2, v80
        global_load_dword v96, v81, s[30:31] offset:0
        global_load_dword v97, v81, s[30:31] offset:64
        global_load_dword v98, v81, s[30:31] offset:128
        global_load_dword v99, v81, s[30:31] offset:192
        s_lshl_b32 s40, s28, 4
        s_add_u32 s40, s40, s17
        v_lshlrev_b32 v82, 3, v4
        v_add_u32 v82, s40, v82
        v_lshlrev_b32 v83, 2, v82
        global_load_dwordx4 v[104:107], v83, s[36:37] offset:0
        global_load_dwordx4 v[108:111], v83, s[36:37] offset:16
        s_wait_loadcnt 0x0
        v_mul_f32 v16, v16, v104
        v_mul_f32 v16, v16, v96
        v_mul_f32 v17, v17, v105
        v_mul_f32 v17, v17, v96
        v_mul_f32 v18, v18, v106
        v_mul_f32 v18, v18, v96
        v_mul_f32 v19, v19, v107
        v_mul_f32 v19, v19, v96
        v_mul_f32 v20, v20, v108
        v_mul_f32 v20, v20, v96
        v_mul_f32 v21, v21, v109
        v_mul_f32 v21, v21, v96
        v_mul_f32 v22, v22, v110
        v_mul_f32 v22, v22, v96
        v_mul_f32 v23, v23, v111
        v_mul_f32 v23, v23, v96
        v_mul_f32 v24, v24, v104
        v_mul_f32 v24, v24, v97
        v_mul_f32 v25, v25, v105
        v_mul_f32 v25, v25, v97
        v_mul_f32 v26, v26, v106
        v_mul_f32 v26, v26, v97
        v_mul_f32 v27, v27, v107
        v_mul_f32 v27, v27, v97
        v_mul_f32 v28, v28, v108
        v_mul_f32 v28, v28, v97
        v_mul_f32 v29, v29, v109
        v_mul_f32 v29, v29, v97
        v_mul_f32 v30, v30, v110
        v_mul_f32 v30, v30, v97
        v_mul_f32 v31, v31, v111
        v_mul_f32 v31, v31, v97
        v_mul_f32 v32, v32, v104
        v_mul_f32 v32, v32, v98
        v_mul_f32 v33, v33, v105
        v_mul_f32 v33, v33, v98
        v_mul_f32 v34, v34, v106
        v_mul_f32 v34, v34, v98
        v_mul_f32 v35, v35, v107
        v_mul_f32 v35, v35, v98
        v_mul_f32 v36, v36, v108
        v_mul_f32 v36, v36, v98
        v_mul_f32 v37, v37, v109
        v_mul_f32 v37, v37, v98
        v_mul_f32 v38, v38, v110
        v_mul_f32 v38, v38, v98
        v_mul_f32 v39, v39, v111
        v_mul_f32 v39, v39, v98
        v_mul_f32 v40, v40, v104
        v_mul_f32 v40, v40, v99
        v_mul_f32 v41, v41, v105
        v_mul_f32 v41, v41, v99
        v_mul_f32 v42, v42, v106
        v_mul_f32 v42, v42, v99
        v_mul_f32 v43, v43, v107
        v_mul_f32 v43, v43, v99
        v_mul_f32 v44, v44, v108
        v_mul_f32 v44, v44, v99
        v_mul_f32 v45, v45, v109
        v_mul_f32 v45, v45, v99
        v_mul_f32 v46, v46, v110
        v_mul_f32 v46, v46, v99
        v_mul_f32 v47, v47, v111
        v_mul_f32 v47, v47, v99
        // the result, token major: added to what the output holds when s32 says so, for the
        // tokens below s41 (zero: every token of the tile; a single step's row is token zero)
        s_cmp_eq_u32 s41, 0
        s_cselect_b32 s41, -1, s41
        s_cmp_eq_u32 s32, 0
        s_cbranch_scc1 .Lstore
        v_add_u32 v83, 0, v80
        s_wait_alu 0xfffe
        v_cmp_gt_u32_e32 vcc_lo, s41, v83
        s_and_saveexec_b32 s44, vcc_lo
        v_add_u32 v83, 0, v80
        v_mul_lo_u32 v83, s11, v83
        v_add_u32 v83, v82, v83
        v_lshlrev_b32 v83, 2, v83
        global_load_dwordx4 v[112:115], v83, s[4:5] offset:0
        global_load_dwordx4 v[116:119], v83, s[4:5] offset:16
        s_wait_loadcnt 0x0
        v_add_f32 v16, v16, v112
        v_add_f32 v17, v17, v113
        v_add_f32 v18, v18, v114
        v_add_f32 v19, v19, v115
        v_add_f32 v20, v20, v116
        v_add_f32 v21, v21, v117
        v_add_f32 v22, v22, v118
        v_add_f32 v23, v23, v119
        global_store_dwordx4 v83, v[16:19], s[4:5]
        global_store_dwordx4 v83, v[20:23], s[4:5] offset:16
        s_mov_b32 exec_lo, s44
        v_add_u32 v83, 16, v80
        v_cmp_gt_u32_e32 vcc_lo, s41, v83
        s_and_saveexec_b32 s44, vcc_lo
        v_add_u32 v83, 16, v80
        v_mul_lo_u32 v83, s11, v83
        v_add_u32 v83, v82, v83
        v_lshlrev_b32 v83, 2, v83
        global_load_dwordx4 v[112:115], v83, s[4:5] offset:0
        global_load_dwordx4 v[116:119], v83, s[4:5] offset:16
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_add_f32 v24, v24, v112
        v_add_f32 v25, v25, v113
        v_add_f32 v26, v26, v114
        v_add_f32 v27, v27, v115
        v_add_f32 v28, v28, v116
        v_add_f32 v29, v29, v117
        v_add_f32 v30, v30, v118
        v_add_f32 v31, v31, v119
        global_store_dwordx4 v83, v[24:27], s[4:5]
        global_store_dwordx4 v83, v[28:31], s[4:5] offset:16
        s_mov_b32 exec_lo, s44
        v_add_u32 v83, 32, v80
        v_cmp_gt_u32_e32 vcc_lo, s41, v83
        s_and_saveexec_b32 s44, vcc_lo
        v_add_u32 v83, 32, v80
        v_mul_lo_u32 v83, s11, v83
        v_add_u32 v83, v82, v83
        v_lshlrev_b32 v83, 2, v83
        global_load_dwordx4 v[112:115], v83, s[4:5] offset:0
        global_load_dwordx4 v[116:119], v83, s[4:5] offset:16
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_add_f32 v32, v32, v112
        v_add_f32 v33, v33, v113
        v_add_f32 v34, v34, v114
        v_add_f32 v35, v35, v115
        v_add_f32 v36, v36, v116
        v_add_f32 v37, v37, v117
        v_add_f32 v38, v38, v118
        v_add_f32 v39, v39, v119
        global_store_dwordx4 v83, v[32:35], s[4:5]
        global_store_dwordx4 v83, v[36:39], s[4:5] offset:16
        s_mov_b32 exec_lo, s44
        v_add_u32 v83, 48, v80
        v_cmp_gt_u32_e32 vcc_lo, s41, v83
        s_and_saveexec_b32 s44, vcc_lo
        v_add_u32 v83, 48, v80
        v_mul_lo_u32 v83, s11, v83
        v_add_u32 v83, v82, v83
        v_lshlrev_b32 v83, 2, v83
        global_load_dwordx4 v[112:115], v83, s[4:5] offset:0
        global_load_dwordx4 v[116:119], v83, s[4:5] offset:16
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_add_f32 v40, v40, v112
        v_add_f32 v41, v41, v113
        v_add_f32 v42, v42, v114
        v_add_f32 v43, v43, v115
        v_add_f32 v44, v44, v116
        v_add_f32 v45, v45, v117
        v_add_f32 v46, v46, v118
        v_add_f32 v47, v47, v119
        global_store_dwordx4 v83, v[40:43], s[4:5]
        global_store_dwordx4 v83, v[44:47], s[4:5] offset:16
        s_mov_b32 exec_lo, s44
        s_branch .Lstored
.Lstore:
        v_add_u32 v83, 0, v80
        s_wait_alu 0xfffe
        v_cmp_gt_u32_e32 vcc_lo, s41, v83
        s_and_saveexec_b32 s44, vcc_lo
        v_add_u32 v83, 0, v80
        v_mul_lo_u32 v83, s11, v83
        v_add_u32 v83, v82, v83
        v_lshlrev_b32 v83, 2, v83
        global_store_dwordx4 v83, v[16:19], s[4:5]
        global_store_dwordx4 v83, v[20:23], s[4:5] offset:16
        s_mov_b32 exec_lo, s44
        v_add_u32 v83, 16, v80
        v_cmp_gt_u32_e32 vcc_lo, s41, v83
        s_and_saveexec_b32 s44, vcc_lo
        v_add_u32 v83, 16, v80
        v_mul_lo_u32 v83, s11, v83
        v_add_u32 v83, v82, v83
        v_lshlrev_b32 v83, 2, v83
        global_store_dwordx4 v83, v[24:27], s[4:5]
        global_store_dwordx4 v83, v[28:31], s[4:5] offset:16
        s_mov_b32 exec_lo, s44
        v_add_u32 v83, 32, v80
        v_cmp_gt_u32_e32 vcc_lo, s41, v83
        s_and_saveexec_b32 s44, vcc_lo
        v_add_u32 v83, 32, v80
        v_mul_lo_u32 v83, s11, v83
        v_add_u32 v83, v82, v83
        v_lshlrev_b32 v83, 2, v83
        global_store_dwordx4 v83, v[32:35], s[4:5]
        global_store_dwordx4 v83, v[36:39], s[4:5] offset:16
        s_mov_b32 exec_lo, s44
        v_add_u32 v83, 48, v80
        v_cmp_gt_u32_e32 vcc_lo, s41, v83
        s_and_saveexec_b32 s44, vcc_lo
        v_add_u32 v83, 48, v80
        v_mul_lo_u32 v83, s11, v83
        v_add_u32 v83, v82, v83
        v_lshlrev_b32 v83, 2, v83
        global_store_dwordx4 v83, v[40:43], s[4:5]
        global_store_dwordx4 v83, v[44:47], s[4:5] offset:16
        s_mov_b32 exec_lo, s44
.Lstored:
        // the mirror holds the tokens below its row count: f32 rows, or BF16 values
        s_cmp_eq_u64 s[34:35], 0
        s_cbranch_scc1 .Lnomirror
        s_bitcmp1_b32 s33, 31
        s_cbranch_scc1 .Lmirrorbf16
        v_add_u32 v83, 0, v80
        v_cmp_gt_u32_e32 vcc_lo, s33, v83
        s_and_saveexec_b32 s39, vcc_lo
        v_mul_lo_u32 v83, s11, v83
        v_add_u32 v83, v82, v83
        v_lshlrev_b32 v83, 2, v83
        global_store_dwordx4 v83, v[16:19], s[34:35]
        global_store_dwordx4 v83, v[20:23], s[34:35] offset:16
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s39
        v_add_u32 v83, 16, v80
        v_cmp_gt_u32_e32 vcc_lo, s33, v83
        s_and_saveexec_b32 s39, vcc_lo
        v_mul_lo_u32 v83, s11, v83
        v_add_u32 v83, v82, v83
        v_lshlrev_b32 v83, 2, v83
        global_store_dwordx4 v83, v[24:27], s[34:35]
        global_store_dwordx4 v83, v[28:31], s[34:35] offset:16
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s39
        v_add_u32 v83, 32, v80
        v_cmp_gt_u32_e32 vcc_lo, s33, v83
        s_and_saveexec_b32 s39, vcc_lo
        v_mul_lo_u32 v83, s11, v83
        v_add_u32 v83, v82, v83
        v_lshlrev_b32 v83, 2, v83
        global_store_dwordx4 v83, v[32:35], s[34:35]
        global_store_dwordx4 v83, v[36:39], s[34:35] offset:16
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s39
        v_add_u32 v83, 48, v80
        v_cmp_gt_u32_e32 vcc_lo, s33, v83
        s_and_saveexec_b32 s39, vcc_lo
        v_mul_lo_u32 v83, s11, v83
        v_add_u32 v83, v82, v83
        v_lshlrev_b32 v83, 2, v83
        global_store_dwordx4 v83, v[40:43], s[34:35]
        global_store_dwordx4 v83, v[44:47], s[34:35] offset:16
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s39
        s_branch .Lnomirror
        // the BF16 exchange: each value rounded to BF16, two bytes a value (MIRROR_BF16)
.Lmirrorbf16:
        s_bitset0_b32 s33, 31
        v_add_u32 v83, 0, v80
        v_cmp_gt_u32_e32 vcc_lo, s33, v83
        s_and_saveexec_b32 s39, vcc_lo
        v_mul_lo_u32 v83, s11, v83
        v_add_u32 v83, v82, v83
        v_lshlrev_b32 v83, 2, v83
        v_bfe_u32 v120, v16, 16, 1
        v_add3_u32 v120, v16, v120, 0x7fff
        v_cmp_u_f32 vcc_lo, v16, v16
        v_cndmask_b32_e64 v120, v120, 0x7fc00000, vcc_lo
        v_bfe_u32 v121, v17, 16, 1
        v_add3_u32 v121, v17, v121, 0x7fff
        v_cmp_u_f32 vcc_lo, v17, v17
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v121, v121, 0x7fc00000, vcc_lo
        v_perm_b32 v16, v121, v120, 0x7060302
        v_bfe_u32 v120, v18, 16, 1
        v_add3_u32 v120, v18, v120, 0x7fff
        v_cmp_u_f32 vcc_lo, v18, v18
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v120, v120, 0x7fc00000, vcc_lo
        v_bfe_u32 v121, v19, 16, 1
        v_add3_u32 v121, v19, v121, 0x7fff
        v_cmp_u_f32 vcc_lo, v19, v19
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v121, v121, 0x7fc00000, vcc_lo
        v_perm_b32 v17, v121, v120, 0x7060302
        v_bfe_u32 v120, v20, 16, 1
        v_add3_u32 v120, v20, v120, 0x7fff
        v_cmp_u_f32 vcc_lo, v20, v20
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v120, v120, 0x7fc00000, vcc_lo
        v_bfe_u32 v121, v21, 16, 1
        v_add3_u32 v121, v21, v121, 0x7fff
        v_cmp_u_f32 vcc_lo, v21, v21
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v121, v121, 0x7fc00000, vcc_lo
        v_perm_b32 v18, v121, v120, 0x7060302
        v_bfe_u32 v120, v22, 16, 1
        v_add3_u32 v120, v22, v120, 0x7fff
        v_cmp_u_f32 vcc_lo, v22, v22
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v120, v120, 0x7fc00000, vcc_lo
        v_bfe_u32 v121, v23, 16, 1
        v_add3_u32 v121, v23, v121, 0x7fff
        v_cmp_u_f32 vcc_lo, v23, v23
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v121, v121, 0x7fc00000, vcc_lo
        v_perm_b32 v19, v121, v120, 0x7060302
        v_lshrrev_b32 v83, 1, v83
        global_store_dwordx4 v83, v[16:19], s[34:35]
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s39
        v_add_u32 v83, 16, v80
        v_cmp_gt_u32_e32 vcc_lo, s33, v83
        s_and_saveexec_b32 s39, vcc_lo
        v_mul_lo_u32 v83, s11, v83
        v_add_u32 v83, v82, v83
        v_lshlrev_b32 v83, 2, v83
        v_bfe_u32 v120, v24, 16, 1
        v_add3_u32 v120, v24, v120, 0x7fff
        v_cmp_u_f32 vcc_lo, v24, v24
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v120, v120, 0x7fc00000, vcc_lo
        v_bfe_u32 v121, v25, 16, 1
        v_add3_u32 v121, v25, v121, 0x7fff
        v_cmp_u_f32 vcc_lo, v25, v25
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v121, v121, 0x7fc00000, vcc_lo
        v_perm_b32 v24, v121, v120, 0x7060302
        v_bfe_u32 v120, v26, 16, 1
        v_add3_u32 v120, v26, v120, 0x7fff
        v_cmp_u_f32 vcc_lo, v26, v26
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v120, v120, 0x7fc00000, vcc_lo
        v_bfe_u32 v121, v27, 16, 1
        v_add3_u32 v121, v27, v121, 0x7fff
        v_cmp_u_f32 vcc_lo, v27, v27
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v121, v121, 0x7fc00000, vcc_lo
        v_perm_b32 v25, v121, v120, 0x7060302
        v_bfe_u32 v120, v28, 16, 1
        v_add3_u32 v120, v28, v120, 0x7fff
        v_cmp_u_f32 vcc_lo, v28, v28
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v120, v120, 0x7fc00000, vcc_lo
        v_bfe_u32 v121, v29, 16, 1
        v_add3_u32 v121, v29, v121, 0x7fff
        v_cmp_u_f32 vcc_lo, v29, v29
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v121, v121, 0x7fc00000, vcc_lo
        v_perm_b32 v26, v121, v120, 0x7060302
        v_bfe_u32 v120, v30, 16, 1
        v_add3_u32 v120, v30, v120, 0x7fff
        v_cmp_u_f32 vcc_lo, v30, v30
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v120, v120, 0x7fc00000, vcc_lo
        v_bfe_u32 v121, v31, 16, 1
        v_add3_u32 v121, v31, v121, 0x7fff
        v_cmp_u_f32 vcc_lo, v31, v31
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v121, v121, 0x7fc00000, vcc_lo
        v_perm_b32 v27, v121, v120, 0x7060302
        v_lshrrev_b32 v83, 1, v83
        global_store_dwordx4 v83, v[24:27], s[34:35]
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s39
        v_add_u32 v83, 32, v80
        v_cmp_gt_u32_e32 vcc_lo, s33, v83
        s_and_saveexec_b32 s39, vcc_lo
        v_mul_lo_u32 v83, s11, v83
        v_add_u32 v83, v82, v83
        v_lshlrev_b32 v83, 2, v83
        v_bfe_u32 v120, v32, 16, 1
        v_add3_u32 v120, v32, v120, 0x7fff
        v_cmp_u_f32 vcc_lo, v32, v32
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v120, v120, 0x7fc00000, vcc_lo
        v_bfe_u32 v121, v33, 16, 1
        v_add3_u32 v121, v33, v121, 0x7fff
        v_cmp_u_f32 vcc_lo, v33, v33
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v121, v121, 0x7fc00000, vcc_lo
        v_perm_b32 v32, v121, v120, 0x7060302
        v_bfe_u32 v120, v34, 16, 1
        v_add3_u32 v120, v34, v120, 0x7fff
        v_cmp_u_f32 vcc_lo, v34, v34
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v120, v120, 0x7fc00000, vcc_lo
        v_bfe_u32 v121, v35, 16, 1
        v_add3_u32 v121, v35, v121, 0x7fff
        v_cmp_u_f32 vcc_lo, v35, v35
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v121, v121, 0x7fc00000, vcc_lo
        v_perm_b32 v33, v121, v120, 0x7060302
        v_bfe_u32 v120, v36, 16, 1
        v_add3_u32 v120, v36, v120, 0x7fff
        v_cmp_u_f32 vcc_lo, v36, v36
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v120, v120, 0x7fc00000, vcc_lo
        v_bfe_u32 v121, v37, 16, 1
        v_add3_u32 v121, v37, v121, 0x7fff
        v_cmp_u_f32 vcc_lo, v37, v37
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v121, v121, 0x7fc00000, vcc_lo
        v_perm_b32 v34, v121, v120, 0x7060302
        v_bfe_u32 v120, v38, 16, 1
        v_add3_u32 v120, v38, v120, 0x7fff
        v_cmp_u_f32 vcc_lo, v38, v38
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v120, v120, 0x7fc00000, vcc_lo
        v_bfe_u32 v121, v39, 16, 1
        v_add3_u32 v121, v39, v121, 0x7fff
        v_cmp_u_f32 vcc_lo, v39, v39
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v121, v121, 0x7fc00000, vcc_lo
        v_perm_b32 v35, v121, v120, 0x7060302
        v_lshrrev_b32 v83, 1, v83
        global_store_dwordx4 v83, v[32:35], s[34:35]
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s39
        v_add_u32 v83, 48, v80
        v_cmp_gt_u32_e32 vcc_lo, s33, v83
        s_and_saveexec_b32 s39, vcc_lo
        v_mul_lo_u32 v83, s11, v83
        v_add_u32 v83, v82, v83
        v_lshlrev_b32 v83, 2, v83
        v_bfe_u32 v120, v40, 16, 1
        v_add3_u32 v120, v40, v120, 0x7fff
        v_cmp_u_f32 vcc_lo, v40, v40
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v120, v120, 0x7fc00000, vcc_lo
        v_bfe_u32 v121, v41, 16, 1
        v_add3_u32 v121, v41, v121, 0x7fff
        v_cmp_u_f32 vcc_lo, v41, v41
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v121, v121, 0x7fc00000, vcc_lo
        v_perm_b32 v40, v121, v120, 0x7060302
        v_bfe_u32 v120, v42, 16, 1
        v_add3_u32 v120, v42, v120, 0x7fff
        v_cmp_u_f32 vcc_lo, v42, v42
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v120, v120, 0x7fc00000, vcc_lo
        v_bfe_u32 v121, v43, 16, 1
        v_add3_u32 v121, v43, v121, 0x7fff
        v_cmp_u_f32 vcc_lo, v43, v43
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v121, v121, 0x7fc00000, vcc_lo
        v_perm_b32 v41, v121, v120, 0x7060302
        v_bfe_u32 v120, v44, 16, 1
        v_add3_u32 v120, v44, v120, 0x7fff
        v_cmp_u_f32 vcc_lo, v44, v44
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v120, v120, 0x7fc00000, vcc_lo
        v_bfe_u32 v121, v45, 16, 1
        v_add3_u32 v121, v45, v121, 0x7fff
        v_cmp_u_f32 vcc_lo, v45, v45
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v121, v121, 0x7fc00000, vcc_lo
        v_perm_b32 v42, v121, v120, 0x7060302
        v_bfe_u32 v120, v46, 16, 1
        v_add3_u32 v120, v46, v120, 0x7fff
        v_cmp_u_f32 vcc_lo, v46, v46
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v120, v120, 0x7fc00000, vcc_lo
        v_bfe_u32 v121, v47, 16, 1
        v_add3_u32 v121, v47, v121, 0x7fff
        v_cmp_u_f32 vcc_lo, v47, v47
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v121, v121, 0x7fc00000, vcc_lo
        v_perm_b32 v43, v121, v120, 0x7060302
        v_lshrrev_b32 v83, 1, v83
        global_store_dwordx4 v83, v[40:43], s[34:35]
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s39
.Lnomirror:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_endpgm
