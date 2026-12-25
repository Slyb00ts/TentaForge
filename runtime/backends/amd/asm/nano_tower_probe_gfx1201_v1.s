// =============================================================================
// File: nano_tower_probe_gfx1201_v1.s
// Description: NemoChonk Nano's vision tower: the instructions the interpreter is held to the card by.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj nano_tower_probe_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx4 s[4:7], s[0:1], 0x0
        s_lshl_b32 s8, ttmp9, 5
        v_add_u32 v1, s8, v0
        v_mul_u32_u24 v2, 80, v1
        v_mul_u32_u24 v3, 96, v1
        s_wait_kmcnt 0x0
        global_load_dwordx4 v[8:11], v2, s[4:5]
        global_load_dwordx4 v[12:15], v2, s[4:5] offset:16
        global_load_dwordx4 v[16:19], v2, s[4:5] offset:32
        global_load_dwordx4 v[20:23], v2, s[4:5] offset:48
        global_load_dwordx4 v[24:27], v2, s[4:5] offset:64
        global_load_tr_b128 v[28:31], v2, s[4:5]
        s_wait_loadcnt 0x0
        v_wmma_f32_16x16x16_f16 v[16:23], v[8:11], v[12:15], v[16:23]
        v_fma_mix_f32 v32, v27, 1.0, 0 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v33, v27, 1.0, v26 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v34, v27, 1.0, v26 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_mov_b32 v35, v26
        v_fma_mixlo_f16 v35, v24, 1.0, 0
        v_mov_b32 v36, v26
        v_fma_mixhi_f16 v36, v25, 1.0, 0
        v_maximum3_f32 v37, |v24|, |v25|, |v26|
        v_maximum3_f32 v38, v24, |v25|, |v26|
        v_rsq_f32 v39, v24
        v_and_b32 v40, 0x7fffffff, v26
        v_rsq_f32 v40, v40
        v_cmp_class_f32 s21, v24, 0x203
        v_cndmask_b32_e64 v41, 0, 1, s21
        v_cmp_class_f32 s21, v25, 0x203
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v42, 0, 1, s21
        v_mov_b32 v43, 1
        v_cmp_eq_u32 vcc_lo, 0, v27
        s_cbranch_vccz .Lno_lane
        v_mov_b32 v43, 2
.Lno_lane:
        global_store_dwordx4 v3, v[16:19], s[6:7] offset:0
        global_store_dwordx4 v3, v[20:23], s[6:7] offset:16
        global_store_dwordx4 v3, v[28:31], s[6:7] offset:32
        global_store_dwordx4 v3, v[32:35], s[6:7] offset:48
        global_store_dwordx4 v3, v[36:39], s[6:7] offset:64
        global_store_dwordx4 v3, v[40:43], s[6:7] offset:80
        s_endpgm
