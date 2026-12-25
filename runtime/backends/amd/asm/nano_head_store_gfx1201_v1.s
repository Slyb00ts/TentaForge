// =============================================================================
// File: nano_head_store_gfx1201_v1.s
// Description: The halves of one row's key and value in its seat's ring of the Nano head.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj nano_head_store_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx4 s[4:7], s[0:1], 0x0
        s_load_dwordx2 s[8:9], s[0:1], 0x10
        v_and_b32 v0, 31, v0
        v_lshlrev_b32 v1, 5, v0
        v_lshlrev_b32 v2, 4, v0
        s_lshl_b32 s14, ttmp9, 5
        s_wait_kmcnt 0x0
        s_add_u32 s8, s8, s14
        s_addc_u32 s9, s9, 0
        s_load_dwordx4 s[12:15], s[8:9], 0x8
        s_mul_i32 s46, ttmp9, 1024
        s_add_u32 s4, s4, s46
        s_addc_u32 s5, s5, 0
        s_mul_i32 s46, ttmp9, 1024
        s_add_u32 s6, s6, s46
        s_addc_u32 s7, s7, 0
        global_load_dwordx4 v[8:11], v1, s[4:5] offset:0
        global_load_dwordx4 v[12:15], v1, s[4:5] offset:16
        global_load_dwordx4 v[16:19], v1, s[6:7] offset:0
        global_load_dwordx4 v[20:23], v1, s[6:7] offset:16
        s_wait_kmcnt 0x0
        s_mul_i32 s14, s14, 512
        s_add_u32 s12, s12, s14
        s_addc_u32 s13, s13, 0
        s_wait_loadcnt 0x0
        v_cvt_f16_f32 v24.l, v8
        v_cvt_f16_f32 v24.h, v9
        v_cvt_f16_f32 v25.l, v10
        v_cvt_f16_f32 v25.h, v11
        v_cvt_f16_f32 v26.l, v12
        v_cvt_f16_f32 v26.h, v13
        v_cvt_f16_f32 v27.l, v14
        v_cvt_f16_f32 v27.h, v15
        v_cvt_f16_f32 v28.l, v16
        v_cvt_f16_f32 v28.h, v17
        v_cvt_f16_f32 v29.l, v18
        v_cvt_f16_f32 v29.h, v19
        v_cvt_f16_f32 v30.l, v20
        v_cvt_f16_f32 v30.h, v21
        v_cvt_f16_f32 v31.l, v22
        v_cvt_f16_f32 v31.h, v23
        global_store_dwordx4 v2, v[24:27], s[12:13]
        global_store_dwordx4 v2, v[28:31], s[12:13] offset:1048576
        s_endpgm
