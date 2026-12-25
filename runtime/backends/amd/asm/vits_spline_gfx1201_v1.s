// =============================================================================
// File: vits_spline_gfx1201_v1.s
// Description: Project-owned gfx1201 Piper VITS inverse rational-quadratic spline with linear tails, f32, one token a thread: the widths' and heights' softmax with the contract's exp, the knots summed in order, the derivatives' softplus with the contract's exp and ln, the bin search, then the quadratic root with correctly rounded square root and quotients, each step the CPU voice's; single- and double-precision denormals kept.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj vits_spline_gfx1201_v1.s
// =============================================================================

        .text
        // s[4:5] z, s[6:7] h, s[8:9] dst, s10 T, s11 scale, s12 the boundary's argument
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dword s12, s[0:1], 0x20
        s_wait_kmcnt 0x0
        // the element this thread writes: the workgroup's first, then the lane
        s_lshl_b32 s20, ttmp9, 8
        v_add_u32 v1, s20, v0
        v_cmp_gt_u32 vcc_lo, s10, v1
        s_and_saveexec_b32 s21, vcc_lo
        s_cbranch_execz .Ldone
        v_lshlrev_b32 v2, 2, v1
        s_lshl_b32 s22, s10, 2
        global_load_dword v3, v2, s[4:5]
        // the widths, scaled; their knots
        s_mul_i32 s23, s22, 0
        v_add_nc_u32 v4, s23, v2
        global_load_dword v11, v4, s[6:7]
        v_add_nc_u32 v4, s22, v4
        global_load_dword v12, v4, s[6:7]
        v_add_nc_u32 v4, s22, v4
        global_load_dword v13, v4, s[6:7]
        v_add_nc_u32 v4, s22, v4
        global_load_dword v14, v4, s[6:7]
        v_add_nc_u32 v4, s22, v4
        global_load_dword v15, v4, s[6:7]
        v_add_nc_u32 v4, s22, v4
        global_load_dword v16, v4, s[6:7]
        v_add_nc_u32 v4, s22, v4
        global_load_dword v17, v4, s[6:7]
        v_add_nc_u32 v4, s22, v4
        global_load_dword v18, v4, s[6:7]
        v_add_nc_u32 v4, s22, v4
        global_load_dword v19, v4, s[6:7]
        v_add_nc_u32 v4, s22, v4
        global_load_dword v20, v4, s[6:7]
        v_add_nc_u32 v4, s22, v4
        s_wait_loadcnt 0x0
        v_mul_f32 v11, s11, v11
        v_mul_f32 v12, s11, v12
        v_mul_f32 v13, s11, v13
        v_mul_f32 v14, s11, v14
        v_mul_f32 v15, s11, v15
        v_mul_f32 v16, s11, v16
        v_mul_f32 v17, s11, v17
        v_mul_f32 v18, s11, v18
        v_mul_f32 v19, s11, v19
        v_mul_f32 v20, s11, v20
        // the maximum from -inf (a NaN is ignored, as f32::max does)
        v_mov_b32 v44, 0xff800000
        v_max_num_f32 v44, v44, v11
        v_max_num_f32 v44, v44, v12
        v_max_num_f32 v44, v44, v13
        v_max_num_f32 v44, v44, v14
        v_max_num_f32 v44, v44, v15
        v_max_num_f32 v44, v44, v16
        v_max_num_f32 v44, v44, v17
        v_max_num_f32 v44, v44, v18
        v_max_num_f32 v44, v44, v19
        v_max_num_f32 v44, v44, v20
        // e = exp(v - max), summed from +0 in order
        v_mov_b32 v45, 0
        v_sub_f32 v11, v11, v44
        v_cvt_f64_f32 v[64:65], v11
        // tenta-exp: NaN, above the overflow and below the underflow bound
        v_cmp_u_f64_e64 s40, v[64:65], v[64:65]
        v_mov_b32 v68, 0xfefa39ef
        v_mov_b32 v69, 0x40862e42
        v_cmp_lt_f64_e64 s41, v[68:69], v[64:65]
        v_mov_b32 v68, 0xd52d3052
        v_mov_b32 v69, 0xc0874910
        v_cmp_gt_f64_e64 s42, v[68:69], v[64:65]
        // k = floor(x * INV_LN2 + 0.5)
        v_mov_b32 v68, 0x652b82fe
        v_mov_b32 v69, 0x3ff71547
        v_mul_f64 v[70:71], v[68:69], v[64:65]
        v_add_f64 v[70:71], 0.5, v[70:71]
        v_floor_f64 v[70:71], v[70:71]
        v_cvt_i32_f64 v80, v[70:71]
        // r = (x - k * LN2_HI) - k * LN2_LO
        v_mov_b32 v68, 0xfee00000
        v_mov_b32 v69, 0x3fe62e42
        v_mul_f64 v[72:73], v[68:69], v[70:71]
        v_add_f64 v[72:73], v[64:65], -v[72:73]
        v_mov_b32 v68, 0x35793c76
        v_mov_b32 v69, 0x3dea39ef
        v_mul_f64 v[74:75], v[68:69], v[70:71]
        v_add_f64 v[72:73], v[72:73], -v[74:75]
        // Horner from c13 down: p = c13, then p = p * r + c
        v_mov_b32 v66, 0x13a86d09
        v_mov_b32 v67, 0x3de61246
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0xeff8d898
        v_mov_b32 v69, 0x3e21eed8
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x67f544e4
        v_mov_b32 v69, 0x3e5ae645
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0xb7789f5c
        v_mov_b32 v69, 0x3e927e4f
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0xa556c734
        v_mov_b32 v69, 0x3ec71de3
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x1a01a01a
        v_mov_b32 v69, 0x3efa01a0
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x1a01a01a
        v_mov_b32 v69, 0x3f2a01a0
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x16c16c17
        v_mov_b32 v69, 0x3f56c16c
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x11111111
        v_mov_b32 v69, 0x3f811111
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x55555555
        v_mov_b32 v69, 0x3fa55555
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x55555555
        v_mov_b32 v69, 0x3fc55555
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x00000000
        v_mov_b32 v69, 0x3fe00000
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x00000000
        v_mov_b32 v69, 0x3ff00000
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x00000000
        v_mov_b32 v69, 0x3ff00000
        v_add_f64 v[66:67], v[68:69], v[66:67]
        // the scaling: (p * 2^a) * 2^b, (a, b) the reference's three branches
        v_mov_b32 v74, v80
        v_mov_b32 v75, 0
        v_mov_b32 v81, 0x3ff
        v_add_nc_u32 v78, 0xfffffc01, v80
        v_cmp_lt_i32 vcc_lo, 0x3ff, v80
        v_cndmask_b32 v74, v74, v81, vcc_lo
        v_cndmask_b32 v75, v75, v78, vcc_lo
        v_mov_b32 v81, 0xfffffc18
        v_add_nc_u32 v78, 0x3e8, v80
        v_cmp_gt_i32 vcc_lo, 0xfffffc03, v80
        s_wait_alu 0xfffd
        v_cndmask_b32 v74, v74, v78, vcc_lo
        v_cndmask_b32 v75, v75, v81, vcc_lo
        v_add_nc_u32 v74, 0x3ff, v74
        v_lshlrev_b32 v77, 20, v74
        v_mov_b32 v76, 0
        v_add_nc_u32 v75, 0x3ff, v75
        v_lshlrev_b32 v79, 20, v75
        v_mov_b32 v78, 0
        v_mul_f64 v[66:67], v[66:67], v[76:77]
        v_mul_f64 v[66:67], v[66:67], v[78:79]
        // below the underflow bound +0, above the overflow bound +inf, NaN itself
        v_cndmask_b32_e64 v66, v66, 0, s42
        v_cndmask_b32_e64 v67, v67, 0, s42
        v_cndmask_b32_e64 v66, v66, 0, s41
        v_mov_b32 v81, 0x7ff00000
        v_cndmask_b32_e64 v67, v67, v81, s41
        v_cndmask_b32_e64 v66, v66, v64, s40
        v_cndmask_b32_e64 v67, v67, v65, s40
        v_cvt_f32_f64 v11, v[66:67]
        v_add_f32 v45, v45, v11
        v_sub_f32 v12, v12, v44
        v_cvt_f64_f32 v[64:65], v12
        // tenta-exp: NaN, above the overflow and below the underflow bound
        v_cmp_u_f64_e64 s40, v[64:65], v[64:65]
        v_mov_b32 v68, 0xfefa39ef
        v_mov_b32 v69, 0x40862e42
        v_cmp_lt_f64_e64 s41, v[68:69], v[64:65]
        v_mov_b32 v68, 0xd52d3052
        v_mov_b32 v69, 0xc0874910
        v_cmp_gt_f64_e64 s42, v[68:69], v[64:65]
        // k = floor(x * INV_LN2 + 0.5)
        v_mov_b32 v68, 0x652b82fe
        v_mov_b32 v69, 0x3ff71547
        v_mul_f64 v[70:71], v[68:69], v[64:65]
        v_add_f64 v[70:71], 0.5, v[70:71]
        v_floor_f64 v[70:71], v[70:71]
        v_cvt_i32_f64 v80, v[70:71]
        // r = (x - k * LN2_HI) - k * LN2_LO
        v_mov_b32 v68, 0xfee00000
        v_mov_b32 v69, 0x3fe62e42
        v_mul_f64 v[72:73], v[68:69], v[70:71]
        v_add_f64 v[72:73], v[64:65], -v[72:73]
        v_mov_b32 v68, 0x35793c76
        v_mov_b32 v69, 0x3dea39ef
        v_mul_f64 v[74:75], v[68:69], v[70:71]
        v_add_f64 v[72:73], v[72:73], -v[74:75]
        // Horner from c13 down: p = c13, then p = p * r + c
        v_mov_b32 v66, 0x13a86d09
        v_mov_b32 v67, 0x3de61246
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0xeff8d898
        v_mov_b32 v69, 0x3e21eed8
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x67f544e4
        v_mov_b32 v69, 0x3e5ae645
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0xb7789f5c
        v_mov_b32 v69, 0x3e927e4f
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0xa556c734
        v_mov_b32 v69, 0x3ec71de3
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x1a01a01a
        v_mov_b32 v69, 0x3efa01a0
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x1a01a01a
        v_mov_b32 v69, 0x3f2a01a0
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x16c16c17
        v_mov_b32 v69, 0x3f56c16c
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x11111111
        v_mov_b32 v69, 0x3f811111
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x55555555
        v_mov_b32 v69, 0x3fa55555
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x55555555
        v_mov_b32 v69, 0x3fc55555
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x00000000
        v_mov_b32 v69, 0x3fe00000
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x00000000
        v_mov_b32 v69, 0x3ff00000
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x00000000
        v_mov_b32 v69, 0x3ff00000
        v_add_f64 v[66:67], v[68:69], v[66:67]
        // the scaling: (p * 2^a) * 2^b, (a, b) the reference's three branches
        v_mov_b32 v74, v80
        v_mov_b32 v75, 0
        v_mov_b32 v81, 0x3ff
        v_add_nc_u32 v78, 0xfffffc01, v80
        v_cmp_lt_i32 vcc_lo, 0x3ff, v80
        s_wait_alu 0xfffd
        v_cndmask_b32 v74, v74, v81, vcc_lo
        v_cndmask_b32 v75, v75, v78, vcc_lo
        v_mov_b32 v81, 0xfffffc18
        v_add_nc_u32 v78, 0x3e8, v80
        v_cmp_gt_i32 vcc_lo, 0xfffffc03, v80
        s_wait_alu 0xfffd
        v_cndmask_b32 v74, v74, v78, vcc_lo
        v_cndmask_b32 v75, v75, v81, vcc_lo
        v_add_nc_u32 v74, 0x3ff, v74
        v_lshlrev_b32 v77, 20, v74
        v_mov_b32 v76, 0
        v_add_nc_u32 v75, 0x3ff, v75
        v_lshlrev_b32 v79, 20, v75
        v_mov_b32 v78, 0
        v_mul_f64 v[66:67], v[66:67], v[76:77]
        v_mul_f64 v[66:67], v[66:67], v[78:79]
        // below the underflow bound +0, above the overflow bound +inf, NaN itself
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v66, v66, 0, s42
        v_cndmask_b32_e64 v67, v67, 0, s42
        v_cndmask_b32_e64 v66, v66, 0, s41
        v_mov_b32 v81, 0x7ff00000
        v_cndmask_b32_e64 v67, v67, v81, s41
        v_cndmask_b32_e64 v66, v66, v64, s40
        v_cndmask_b32_e64 v67, v67, v65, s40
        v_cvt_f32_f64 v12, v[66:67]
        v_add_f32 v45, v45, v12
        v_sub_f32 v13, v13, v44
        v_cvt_f64_f32 v[64:65], v13
        // tenta-exp: NaN, above the overflow and below the underflow bound
        v_cmp_u_f64_e64 s40, v[64:65], v[64:65]
        v_mov_b32 v68, 0xfefa39ef
        v_mov_b32 v69, 0x40862e42
        v_cmp_lt_f64_e64 s41, v[68:69], v[64:65]
        v_mov_b32 v68, 0xd52d3052
        v_mov_b32 v69, 0xc0874910
        v_cmp_gt_f64_e64 s42, v[68:69], v[64:65]
        // k = floor(x * INV_LN2 + 0.5)
        v_mov_b32 v68, 0x652b82fe
        v_mov_b32 v69, 0x3ff71547
        v_mul_f64 v[70:71], v[68:69], v[64:65]
        v_add_f64 v[70:71], 0.5, v[70:71]
        v_floor_f64 v[70:71], v[70:71]
        v_cvt_i32_f64 v80, v[70:71]
        // r = (x - k * LN2_HI) - k * LN2_LO
        v_mov_b32 v68, 0xfee00000
        v_mov_b32 v69, 0x3fe62e42
        v_mul_f64 v[72:73], v[68:69], v[70:71]
        v_add_f64 v[72:73], v[64:65], -v[72:73]
        v_mov_b32 v68, 0x35793c76
        v_mov_b32 v69, 0x3dea39ef
        v_mul_f64 v[74:75], v[68:69], v[70:71]
        v_add_f64 v[72:73], v[72:73], -v[74:75]
        // Horner from c13 down: p = c13, then p = p * r + c
        v_mov_b32 v66, 0x13a86d09
        v_mov_b32 v67, 0x3de61246
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0xeff8d898
        v_mov_b32 v69, 0x3e21eed8
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x67f544e4
        v_mov_b32 v69, 0x3e5ae645
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0xb7789f5c
        v_mov_b32 v69, 0x3e927e4f
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0xa556c734
        v_mov_b32 v69, 0x3ec71de3
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x1a01a01a
        v_mov_b32 v69, 0x3efa01a0
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x1a01a01a
        v_mov_b32 v69, 0x3f2a01a0
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x16c16c17
        v_mov_b32 v69, 0x3f56c16c
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x11111111
        v_mov_b32 v69, 0x3f811111
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x55555555
        v_mov_b32 v69, 0x3fa55555
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x55555555
        v_mov_b32 v69, 0x3fc55555
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x00000000
        v_mov_b32 v69, 0x3fe00000
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x00000000
        v_mov_b32 v69, 0x3ff00000
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x00000000
        v_mov_b32 v69, 0x3ff00000
        v_add_f64 v[66:67], v[68:69], v[66:67]
        // the scaling: (p * 2^a) * 2^b, (a, b) the reference's three branches
        v_mov_b32 v74, v80
        v_mov_b32 v75, 0
        v_mov_b32 v81, 0x3ff
        v_add_nc_u32 v78, 0xfffffc01, v80
        v_cmp_lt_i32 vcc_lo, 0x3ff, v80
        s_wait_alu 0xfffd
        v_cndmask_b32 v74, v74, v81, vcc_lo
        v_cndmask_b32 v75, v75, v78, vcc_lo
        v_mov_b32 v81, 0xfffffc18
        v_add_nc_u32 v78, 0x3e8, v80
        v_cmp_gt_i32 vcc_lo, 0xfffffc03, v80
        s_wait_alu 0xfffd
        v_cndmask_b32 v74, v74, v78, vcc_lo
        v_cndmask_b32 v75, v75, v81, vcc_lo
        v_add_nc_u32 v74, 0x3ff, v74
        v_lshlrev_b32 v77, 20, v74
        v_mov_b32 v76, 0
        v_add_nc_u32 v75, 0x3ff, v75
        v_lshlrev_b32 v79, 20, v75
        v_mov_b32 v78, 0
        v_mul_f64 v[66:67], v[66:67], v[76:77]
        v_mul_f64 v[66:67], v[66:67], v[78:79]
        // below the underflow bound +0, above the overflow bound +inf, NaN itself
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v66, v66, 0, s42
        v_cndmask_b32_e64 v67, v67, 0, s42
        v_cndmask_b32_e64 v66, v66, 0, s41
        v_mov_b32 v81, 0x7ff00000
        v_cndmask_b32_e64 v67, v67, v81, s41
        v_cndmask_b32_e64 v66, v66, v64, s40
        v_cndmask_b32_e64 v67, v67, v65, s40
        v_cvt_f32_f64 v13, v[66:67]
        v_add_f32 v45, v45, v13
        v_sub_f32 v14, v14, v44
        v_cvt_f64_f32 v[64:65], v14
        // tenta-exp: NaN, above the overflow and below the underflow bound
        v_cmp_u_f64_e64 s40, v[64:65], v[64:65]
        v_mov_b32 v68, 0xfefa39ef
        v_mov_b32 v69, 0x40862e42
        v_cmp_lt_f64_e64 s41, v[68:69], v[64:65]
        v_mov_b32 v68, 0xd52d3052
        v_mov_b32 v69, 0xc0874910
        v_cmp_gt_f64_e64 s42, v[68:69], v[64:65]
        // k = floor(x * INV_LN2 + 0.5)
        v_mov_b32 v68, 0x652b82fe
        v_mov_b32 v69, 0x3ff71547
        v_mul_f64 v[70:71], v[68:69], v[64:65]
        v_add_f64 v[70:71], 0.5, v[70:71]
        v_floor_f64 v[70:71], v[70:71]
        v_cvt_i32_f64 v80, v[70:71]
        // r = (x - k * LN2_HI) - k * LN2_LO
        v_mov_b32 v68, 0xfee00000
        v_mov_b32 v69, 0x3fe62e42
        v_mul_f64 v[72:73], v[68:69], v[70:71]
        v_add_f64 v[72:73], v[64:65], -v[72:73]
        v_mov_b32 v68, 0x35793c76
        v_mov_b32 v69, 0x3dea39ef
        v_mul_f64 v[74:75], v[68:69], v[70:71]
        v_add_f64 v[72:73], v[72:73], -v[74:75]
        // Horner from c13 down: p = c13, then p = p * r + c
        v_mov_b32 v66, 0x13a86d09
        v_mov_b32 v67, 0x3de61246
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0xeff8d898
        v_mov_b32 v69, 0x3e21eed8
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x67f544e4
        v_mov_b32 v69, 0x3e5ae645
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0xb7789f5c
        v_mov_b32 v69, 0x3e927e4f
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0xa556c734
        v_mov_b32 v69, 0x3ec71de3
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x1a01a01a
        v_mov_b32 v69, 0x3efa01a0
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x1a01a01a
        v_mov_b32 v69, 0x3f2a01a0
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x16c16c17
        v_mov_b32 v69, 0x3f56c16c
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x11111111
        v_mov_b32 v69, 0x3f811111
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x55555555
        v_mov_b32 v69, 0x3fa55555
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x55555555
        v_mov_b32 v69, 0x3fc55555
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x00000000
        v_mov_b32 v69, 0x3fe00000
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x00000000
        v_mov_b32 v69, 0x3ff00000
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x00000000
        v_mov_b32 v69, 0x3ff00000
        v_add_f64 v[66:67], v[68:69], v[66:67]
        // the scaling: (p * 2^a) * 2^b, (a, b) the reference's three branches
        v_mov_b32 v74, v80
        v_mov_b32 v75, 0
        v_mov_b32 v81, 0x3ff
        v_add_nc_u32 v78, 0xfffffc01, v80
        v_cmp_lt_i32 vcc_lo, 0x3ff, v80
        s_wait_alu 0xfffd
        v_cndmask_b32 v74, v74, v81, vcc_lo
        v_cndmask_b32 v75, v75, v78, vcc_lo
        v_mov_b32 v81, 0xfffffc18
        v_add_nc_u32 v78, 0x3e8, v80
        v_cmp_gt_i32 vcc_lo, 0xfffffc03, v80
        s_wait_alu 0xfffd
        v_cndmask_b32 v74, v74, v78, vcc_lo
        v_cndmask_b32 v75, v75, v81, vcc_lo
        v_add_nc_u32 v74, 0x3ff, v74
        v_lshlrev_b32 v77, 20, v74
        v_mov_b32 v76, 0
        v_add_nc_u32 v75, 0x3ff, v75
        v_lshlrev_b32 v79, 20, v75
        v_mov_b32 v78, 0
        v_mul_f64 v[66:67], v[66:67], v[76:77]
        v_mul_f64 v[66:67], v[66:67], v[78:79]
        // below the underflow bound +0, above the overflow bound +inf, NaN itself
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v66, v66, 0, s42
        v_cndmask_b32_e64 v67, v67, 0, s42
        v_cndmask_b32_e64 v66, v66, 0, s41
        v_mov_b32 v81, 0x7ff00000
        v_cndmask_b32_e64 v67, v67, v81, s41
        v_cndmask_b32_e64 v66, v66, v64, s40
        v_cndmask_b32_e64 v67, v67, v65, s40
        v_cvt_f32_f64 v14, v[66:67]
        v_add_f32 v45, v45, v14
        v_sub_f32 v15, v15, v44
        v_cvt_f64_f32 v[64:65], v15
        // tenta-exp: NaN, above the overflow and below the underflow bound
        v_cmp_u_f64_e64 s40, v[64:65], v[64:65]
        v_mov_b32 v68, 0xfefa39ef
        v_mov_b32 v69, 0x40862e42
        v_cmp_lt_f64_e64 s41, v[68:69], v[64:65]
        v_mov_b32 v68, 0xd52d3052
        v_mov_b32 v69, 0xc0874910
        v_cmp_gt_f64_e64 s42, v[68:69], v[64:65]
        // k = floor(x * INV_LN2 + 0.5)
        v_mov_b32 v68, 0x652b82fe
        v_mov_b32 v69, 0x3ff71547
        v_mul_f64 v[70:71], v[68:69], v[64:65]
        v_add_f64 v[70:71], 0.5, v[70:71]
        v_floor_f64 v[70:71], v[70:71]
        v_cvt_i32_f64 v80, v[70:71]
        // r = (x - k * LN2_HI) - k * LN2_LO
        v_mov_b32 v68, 0xfee00000
        v_mov_b32 v69, 0x3fe62e42
        v_mul_f64 v[72:73], v[68:69], v[70:71]
        v_add_f64 v[72:73], v[64:65], -v[72:73]
        v_mov_b32 v68, 0x35793c76
        v_mov_b32 v69, 0x3dea39ef
        v_mul_f64 v[74:75], v[68:69], v[70:71]
        v_add_f64 v[72:73], v[72:73], -v[74:75]
        // Horner from c13 down: p = c13, then p = p * r + c
        v_mov_b32 v66, 0x13a86d09
        v_mov_b32 v67, 0x3de61246
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0xeff8d898
        v_mov_b32 v69, 0x3e21eed8
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x67f544e4
        v_mov_b32 v69, 0x3e5ae645
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0xb7789f5c
        v_mov_b32 v69, 0x3e927e4f
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0xa556c734
        v_mov_b32 v69, 0x3ec71de3
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x1a01a01a
        v_mov_b32 v69, 0x3efa01a0
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x1a01a01a
        v_mov_b32 v69, 0x3f2a01a0
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x16c16c17
        v_mov_b32 v69, 0x3f56c16c
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x11111111
        v_mov_b32 v69, 0x3f811111
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x55555555
        v_mov_b32 v69, 0x3fa55555
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x55555555
        v_mov_b32 v69, 0x3fc55555
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x00000000
        v_mov_b32 v69, 0x3fe00000
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x00000000
        v_mov_b32 v69, 0x3ff00000
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x00000000
        v_mov_b32 v69, 0x3ff00000
        v_add_f64 v[66:67], v[68:69], v[66:67]
        // the scaling: (p * 2^a) * 2^b, (a, b) the reference's three branches
        v_mov_b32 v74, v80
        v_mov_b32 v75, 0
        v_mov_b32 v81, 0x3ff
        v_add_nc_u32 v78, 0xfffffc01, v80
        v_cmp_lt_i32 vcc_lo, 0x3ff, v80
        s_wait_alu 0xfffd
        v_cndmask_b32 v74, v74, v81, vcc_lo
        v_cndmask_b32 v75, v75, v78, vcc_lo
        v_mov_b32 v81, 0xfffffc18
        v_add_nc_u32 v78, 0x3e8, v80
        v_cmp_gt_i32 vcc_lo, 0xfffffc03, v80
        s_wait_alu 0xfffd
        v_cndmask_b32 v74, v74, v78, vcc_lo
        v_cndmask_b32 v75, v75, v81, vcc_lo
        v_add_nc_u32 v74, 0x3ff, v74
        v_lshlrev_b32 v77, 20, v74
        v_mov_b32 v76, 0
        v_add_nc_u32 v75, 0x3ff, v75
        v_lshlrev_b32 v79, 20, v75
        v_mov_b32 v78, 0
        v_mul_f64 v[66:67], v[66:67], v[76:77]
        v_mul_f64 v[66:67], v[66:67], v[78:79]
        // below the underflow bound +0, above the overflow bound +inf, NaN itself
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v66, v66, 0, s42
        v_cndmask_b32_e64 v67, v67, 0, s42
        v_cndmask_b32_e64 v66, v66, 0, s41
        v_mov_b32 v81, 0x7ff00000
        v_cndmask_b32_e64 v67, v67, v81, s41
        v_cndmask_b32_e64 v66, v66, v64, s40
        v_cndmask_b32_e64 v67, v67, v65, s40
        v_cvt_f32_f64 v15, v[66:67]
        v_add_f32 v45, v45, v15
        v_sub_f32 v16, v16, v44
        v_cvt_f64_f32 v[64:65], v16
        // tenta-exp: NaN, above the overflow and below the underflow bound
        v_cmp_u_f64_e64 s40, v[64:65], v[64:65]
        v_mov_b32 v68, 0xfefa39ef
        v_mov_b32 v69, 0x40862e42
        v_cmp_lt_f64_e64 s41, v[68:69], v[64:65]
        v_mov_b32 v68, 0xd52d3052
        v_mov_b32 v69, 0xc0874910
        v_cmp_gt_f64_e64 s42, v[68:69], v[64:65]
        // k = floor(x * INV_LN2 + 0.5)
        v_mov_b32 v68, 0x652b82fe
        v_mov_b32 v69, 0x3ff71547
        v_mul_f64 v[70:71], v[68:69], v[64:65]
        v_add_f64 v[70:71], 0.5, v[70:71]
        v_floor_f64 v[70:71], v[70:71]
        v_cvt_i32_f64 v80, v[70:71]
        // r = (x - k * LN2_HI) - k * LN2_LO
        v_mov_b32 v68, 0xfee00000
        v_mov_b32 v69, 0x3fe62e42
        v_mul_f64 v[72:73], v[68:69], v[70:71]
        v_add_f64 v[72:73], v[64:65], -v[72:73]
        v_mov_b32 v68, 0x35793c76
        v_mov_b32 v69, 0x3dea39ef
        v_mul_f64 v[74:75], v[68:69], v[70:71]
        v_add_f64 v[72:73], v[72:73], -v[74:75]
        // Horner from c13 down: p = c13, then p = p * r + c
        v_mov_b32 v66, 0x13a86d09
        v_mov_b32 v67, 0x3de61246
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0xeff8d898
        v_mov_b32 v69, 0x3e21eed8
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x67f544e4
        v_mov_b32 v69, 0x3e5ae645
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0xb7789f5c
        v_mov_b32 v69, 0x3e927e4f
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0xa556c734
        v_mov_b32 v69, 0x3ec71de3
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x1a01a01a
        v_mov_b32 v69, 0x3efa01a0
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x1a01a01a
        v_mov_b32 v69, 0x3f2a01a0
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x16c16c17
        v_mov_b32 v69, 0x3f56c16c
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x11111111
        v_mov_b32 v69, 0x3f811111
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x55555555
        v_mov_b32 v69, 0x3fa55555
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x55555555
        v_mov_b32 v69, 0x3fc55555
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x00000000
        v_mov_b32 v69, 0x3fe00000
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x00000000
        v_mov_b32 v69, 0x3ff00000
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x00000000
        v_mov_b32 v69, 0x3ff00000
        v_add_f64 v[66:67], v[68:69], v[66:67]
        // the scaling: (p * 2^a) * 2^b, (a, b) the reference's three branches
        v_mov_b32 v74, v80
        v_mov_b32 v75, 0
        v_mov_b32 v81, 0x3ff
        v_add_nc_u32 v78, 0xfffffc01, v80
        v_cmp_lt_i32 vcc_lo, 0x3ff, v80
        s_wait_alu 0xfffd
        v_cndmask_b32 v74, v74, v81, vcc_lo
        v_cndmask_b32 v75, v75, v78, vcc_lo
        v_mov_b32 v81, 0xfffffc18
        v_add_nc_u32 v78, 0x3e8, v80
        v_cmp_gt_i32 vcc_lo, 0xfffffc03, v80
        s_wait_alu 0xfffd
        v_cndmask_b32 v74, v74, v78, vcc_lo
        v_cndmask_b32 v75, v75, v81, vcc_lo
        v_add_nc_u32 v74, 0x3ff, v74
        v_lshlrev_b32 v77, 20, v74
        v_mov_b32 v76, 0
        v_add_nc_u32 v75, 0x3ff, v75
        v_lshlrev_b32 v79, 20, v75
        v_mov_b32 v78, 0
        v_mul_f64 v[66:67], v[66:67], v[76:77]
        v_mul_f64 v[66:67], v[66:67], v[78:79]
        // below the underflow bound +0, above the overflow bound +inf, NaN itself
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v66, v66, 0, s42
        v_cndmask_b32_e64 v67, v67, 0, s42
        v_cndmask_b32_e64 v66, v66, 0, s41
        v_mov_b32 v81, 0x7ff00000
        v_cndmask_b32_e64 v67, v67, v81, s41
        v_cndmask_b32_e64 v66, v66, v64, s40
        v_cndmask_b32_e64 v67, v67, v65, s40
        v_cvt_f32_f64 v16, v[66:67]
        v_add_f32 v45, v45, v16
        v_sub_f32 v17, v17, v44
        v_cvt_f64_f32 v[64:65], v17
        // tenta-exp: NaN, above the overflow and below the underflow bound
        v_cmp_u_f64_e64 s40, v[64:65], v[64:65]
        v_mov_b32 v68, 0xfefa39ef
        v_mov_b32 v69, 0x40862e42
        v_cmp_lt_f64_e64 s41, v[68:69], v[64:65]
        v_mov_b32 v68, 0xd52d3052
        v_mov_b32 v69, 0xc0874910
        v_cmp_gt_f64_e64 s42, v[68:69], v[64:65]
        // k = floor(x * INV_LN2 + 0.5)
        v_mov_b32 v68, 0x652b82fe
        v_mov_b32 v69, 0x3ff71547
        v_mul_f64 v[70:71], v[68:69], v[64:65]
        v_add_f64 v[70:71], 0.5, v[70:71]
        v_floor_f64 v[70:71], v[70:71]
        v_cvt_i32_f64 v80, v[70:71]
        // r = (x - k * LN2_HI) - k * LN2_LO
        v_mov_b32 v68, 0xfee00000
        v_mov_b32 v69, 0x3fe62e42
        v_mul_f64 v[72:73], v[68:69], v[70:71]
        v_add_f64 v[72:73], v[64:65], -v[72:73]
        v_mov_b32 v68, 0x35793c76
        v_mov_b32 v69, 0x3dea39ef
        v_mul_f64 v[74:75], v[68:69], v[70:71]
        v_add_f64 v[72:73], v[72:73], -v[74:75]
        // Horner from c13 down: p = c13, then p = p * r + c
        v_mov_b32 v66, 0x13a86d09
        v_mov_b32 v67, 0x3de61246
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0xeff8d898
        v_mov_b32 v69, 0x3e21eed8
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x67f544e4
        v_mov_b32 v69, 0x3e5ae645
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0xb7789f5c
        v_mov_b32 v69, 0x3e927e4f
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0xa556c734
        v_mov_b32 v69, 0x3ec71de3
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x1a01a01a
        v_mov_b32 v69, 0x3efa01a0
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x1a01a01a
        v_mov_b32 v69, 0x3f2a01a0
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x16c16c17
        v_mov_b32 v69, 0x3f56c16c
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x11111111
        v_mov_b32 v69, 0x3f811111
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x55555555
        v_mov_b32 v69, 0x3fa55555
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x55555555
        v_mov_b32 v69, 0x3fc55555
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x00000000
        v_mov_b32 v69, 0x3fe00000
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x00000000
        v_mov_b32 v69, 0x3ff00000
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x00000000
        v_mov_b32 v69, 0x3ff00000
        v_add_f64 v[66:67], v[68:69], v[66:67]
        // the scaling: (p * 2^a) * 2^b, (a, b) the reference's three branches
        v_mov_b32 v74, v80
        v_mov_b32 v75, 0
        v_mov_b32 v81, 0x3ff
        v_add_nc_u32 v78, 0xfffffc01, v80
        v_cmp_lt_i32 vcc_lo, 0x3ff, v80
        s_wait_alu 0xfffd
        v_cndmask_b32 v74, v74, v81, vcc_lo
        v_cndmask_b32 v75, v75, v78, vcc_lo
        v_mov_b32 v81, 0xfffffc18
        v_add_nc_u32 v78, 0x3e8, v80
        v_cmp_gt_i32 vcc_lo, 0xfffffc03, v80
        s_wait_alu 0xfffd
        v_cndmask_b32 v74, v74, v78, vcc_lo
        v_cndmask_b32 v75, v75, v81, vcc_lo
        v_add_nc_u32 v74, 0x3ff, v74
        v_lshlrev_b32 v77, 20, v74
        v_mov_b32 v76, 0
        v_add_nc_u32 v75, 0x3ff, v75
        v_lshlrev_b32 v79, 20, v75
        v_mov_b32 v78, 0
        v_mul_f64 v[66:67], v[66:67], v[76:77]
        v_mul_f64 v[66:67], v[66:67], v[78:79]
        // below the underflow bound +0, above the overflow bound +inf, NaN itself
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v66, v66, 0, s42
        v_cndmask_b32_e64 v67, v67, 0, s42
        v_cndmask_b32_e64 v66, v66, 0, s41
        v_mov_b32 v81, 0x7ff00000
        v_cndmask_b32_e64 v67, v67, v81, s41
        v_cndmask_b32_e64 v66, v66, v64, s40
        v_cndmask_b32_e64 v67, v67, v65, s40
        v_cvt_f32_f64 v17, v[66:67]
        v_add_f32 v45, v45, v17
        v_sub_f32 v18, v18, v44
        v_cvt_f64_f32 v[64:65], v18
        // tenta-exp: NaN, above the overflow and below the underflow bound
        v_cmp_u_f64_e64 s40, v[64:65], v[64:65]
        v_mov_b32 v68, 0xfefa39ef
        v_mov_b32 v69, 0x40862e42
        v_cmp_lt_f64_e64 s41, v[68:69], v[64:65]
        v_mov_b32 v68, 0xd52d3052
        v_mov_b32 v69, 0xc0874910
        v_cmp_gt_f64_e64 s42, v[68:69], v[64:65]
        // k = floor(x * INV_LN2 + 0.5)
        v_mov_b32 v68, 0x652b82fe
        v_mov_b32 v69, 0x3ff71547
        v_mul_f64 v[70:71], v[68:69], v[64:65]
        v_add_f64 v[70:71], 0.5, v[70:71]
        v_floor_f64 v[70:71], v[70:71]
        v_cvt_i32_f64 v80, v[70:71]
        // r = (x - k * LN2_HI) - k * LN2_LO
        v_mov_b32 v68, 0xfee00000
        v_mov_b32 v69, 0x3fe62e42
        v_mul_f64 v[72:73], v[68:69], v[70:71]
        v_add_f64 v[72:73], v[64:65], -v[72:73]
        v_mov_b32 v68, 0x35793c76
        v_mov_b32 v69, 0x3dea39ef
        v_mul_f64 v[74:75], v[68:69], v[70:71]
        v_add_f64 v[72:73], v[72:73], -v[74:75]
        // Horner from c13 down: p = c13, then p = p * r + c
        v_mov_b32 v66, 0x13a86d09
        v_mov_b32 v67, 0x3de61246
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0xeff8d898
        v_mov_b32 v69, 0x3e21eed8
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x67f544e4
        v_mov_b32 v69, 0x3e5ae645
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0xb7789f5c
        v_mov_b32 v69, 0x3e927e4f
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0xa556c734
        v_mov_b32 v69, 0x3ec71de3
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x1a01a01a
        v_mov_b32 v69, 0x3efa01a0
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x1a01a01a
        v_mov_b32 v69, 0x3f2a01a0
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x16c16c17
        v_mov_b32 v69, 0x3f56c16c
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x11111111
        v_mov_b32 v69, 0x3f811111
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x55555555
        v_mov_b32 v69, 0x3fa55555
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x55555555
        v_mov_b32 v69, 0x3fc55555
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x00000000
        v_mov_b32 v69, 0x3fe00000
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x00000000
        v_mov_b32 v69, 0x3ff00000
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x00000000
        v_mov_b32 v69, 0x3ff00000
        v_add_f64 v[66:67], v[68:69], v[66:67]
        // the scaling: (p * 2^a) * 2^b, (a, b) the reference's three branches
        v_mov_b32 v74, v80
        v_mov_b32 v75, 0
        v_mov_b32 v81, 0x3ff
        v_add_nc_u32 v78, 0xfffffc01, v80
        v_cmp_lt_i32 vcc_lo, 0x3ff, v80
        s_wait_alu 0xfffd
        v_cndmask_b32 v74, v74, v81, vcc_lo
        v_cndmask_b32 v75, v75, v78, vcc_lo
        v_mov_b32 v81, 0xfffffc18
        v_add_nc_u32 v78, 0x3e8, v80
        v_cmp_gt_i32 vcc_lo, 0xfffffc03, v80
        s_wait_alu 0xfffd
        v_cndmask_b32 v74, v74, v78, vcc_lo
        v_cndmask_b32 v75, v75, v81, vcc_lo
        v_add_nc_u32 v74, 0x3ff, v74
        v_lshlrev_b32 v77, 20, v74
        v_mov_b32 v76, 0
        v_add_nc_u32 v75, 0x3ff, v75
        v_lshlrev_b32 v79, 20, v75
        v_mov_b32 v78, 0
        v_mul_f64 v[66:67], v[66:67], v[76:77]
        v_mul_f64 v[66:67], v[66:67], v[78:79]
        // below the underflow bound +0, above the overflow bound +inf, NaN itself
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v66, v66, 0, s42
        v_cndmask_b32_e64 v67, v67, 0, s42
        v_cndmask_b32_e64 v66, v66, 0, s41
        v_mov_b32 v81, 0x7ff00000
        v_cndmask_b32_e64 v67, v67, v81, s41
        v_cndmask_b32_e64 v66, v66, v64, s40
        v_cndmask_b32_e64 v67, v67, v65, s40
        v_cvt_f32_f64 v18, v[66:67]
        v_add_f32 v45, v45, v18
        v_sub_f32 v19, v19, v44
        v_cvt_f64_f32 v[64:65], v19
        // tenta-exp: NaN, above the overflow and below the underflow bound
        v_cmp_u_f64_e64 s40, v[64:65], v[64:65]
        v_mov_b32 v68, 0xfefa39ef
        v_mov_b32 v69, 0x40862e42
        v_cmp_lt_f64_e64 s41, v[68:69], v[64:65]
        v_mov_b32 v68, 0xd52d3052
        v_mov_b32 v69, 0xc0874910
        v_cmp_gt_f64_e64 s42, v[68:69], v[64:65]
        // k = floor(x * INV_LN2 + 0.5)
        v_mov_b32 v68, 0x652b82fe
        v_mov_b32 v69, 0x3ff71547
        v_mul_f64 v[70:71], v[68:69], v[64:65]
        v_add_f64 v[70:71], 0.5, v[70:71]
        v_floor_f64 v[70:71], v[70:71]
        v_cvt_i32_f64 v80, v[70:71]
        // r = (x - k * LN2_HI) - k * LN2_LO
        v_mov_b32 v68, 0xfee00000
        v_mov_b32 v69, 0x3fe62e42
        v_mul_f64 v[72:73], v[68:69], v[70:71]
        v_add_f64 v[72:73], v[64:65], -v[72:73]
        v_mov_b32 v68, 0x35793c76
        v_mov_b32 v69, 0x3dea39ef
        v_mul_f64 v[74:75], v[68:69], v[70:71]
        v_add_f64 v[72:73], v[72:73], -v[74:75]
        // Horner from c13 down: p = c13, then p = p * r + c
        v_mov_b32 v66, 0x13a86d09
        v_mov_b32 v67, 0x3de61246
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0xeff8d898
        v_mov_b32 v69, 0x3e21eed8
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x67f544e4
        v_mov_b32 v69, 0x3e5ae645
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0xb7789f5c
        v_mov_b32 v69, 0x3e927e4f
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0xa556c734
        v_mov_b32 v69, 0x3ec71de3
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x1a01a01a
        v_mov_b32 v69, 0x3efa01a0
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x1a01a01a
        v_mov_b32 v69, 0x3f2a01a0
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x16c16c17
        v_mov_b32 v69, 0x3f56c16c
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x11111111
        v_mov_b32 v69, 0x3f811111
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x55555555
        v_mov_b32 v69, 0x3fa55555
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x55555555
        v_mov_b32 v69, 0x3fc55555
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x00000000
        v_mov_b32 v69, 0x3fe00000
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x00000000
        v_mov_b32 v69, 0x3ff00000
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x00000000
        v_mov_b32 v69, 0x3ff00000
        v_add_f64 v[66:67], v[68:69], v[66:67]
        // the scaling: (p * 2^a) * 2^b, (a, b) the reference's three branches
        v_mov_b32 v74, v80
        v_mov_b32 v75, 0
        v_mov_b32 v81, 0x3ff
        v_add_nc_u32 v78, 0xfffffc01, v80
        v_cmp_lt_i32 vcc_lo, 0x3ff, v80
        s_wait_alu 0xfffd
        v_cndmask_b32 v74, v74, v81, vcc_lo
        v_cndmask_b32 v75, v75, v78, vcc_lo
        v_mov_b32 v81, 0xfffffc18
        v_add_nc_u32 v78, 0x3e8, v80
        v_cmp_gt_i32 vcc_lo, 0xfffffc03, v80
        s_wait_alu 0xfffd
        v_cndmask_b32 v74, v74, v78, vcc_lo
        v_cndmask_b32 v75, v75, v81, vcc_lo
        v_add_nc_u32 v74, 0x3ff, v74
        v_lshlrev_b32 v77, 20, v74
        v_mov_b32 v76, 0
        v_add_nc_u32 v75, 0x3ff, v75
        v_lshlrev_b32 v79, 20, v75
        v_mov_b32 v78, 0
        v_mul_f64 v[66:67], v[66:67], v[76:77]
        v_mul_f64 v[66:67], v[66:67], v[78:79]
        // below the underflow bound +0, above the overflow bound +inf, NaN itself
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v66, v66, 0, s42
        v_cndmask_b32_e64 v67, v67, 0, s42
        v_cndmask_b32_e64 v66, v66, 0, s41
        v_mov_b32 v81, 0x7ff00000
        v_cndmask_b32_e64 v67, v67, v81, s41
        v_cndmask_b32_e64 v66, v66, v64, s40
        v_cndmask_b32_e64 v67, v67, v65, s40
        v_cvt_f32_f64 v19, v[66:67]
        v_add_f32 v45, v45, v19
        v_sub_f32 v20, v20, v44
        v_cvt_f64_f32 v[64:65], v20
        // tenta-exp: NaN, above the overflow and below the underflow bound
        v_cmp_u_f64_e64 s40, v[64:65], v[64:65]
        v_mov_b32 v68, 0xfefa39ef
        v_mov_b32 v69, 0x40862e42
        v_cmp_lt_f64_e64 s41, v[68:69], v[64:65]
        v_mov_b32 v68, 0xd52d3052
        v_mov_b32 v69, 0xc0874910
        v_cmp_gt_f64_e64 s42, v[68:69], v[64:65]
        // k = floor(x * INV_LN2 + 0.5)
        v_mov_b32 v68, 0x652b82fe
        v_mov_b32 v69, 0x3ff71547
        v_mul_f64 v[70:71], v[68:69], v[64:65]
        v_add_f64 v[70:71], 0.5, v[70:71]
        v_floor_f64 v[70:71], v[70:71]
        v_cvt_i32_f64 v80, v[70:71]
        // r = (x - k * LN2_HI) - k * LN2_LO
        v_mov_b32 v68, 0xfee00000
        v_mov_b32 v69, 0x3fe62e42
        v_mul_f64 v[72:73], v[68:69], v[70:71]
        v_add_f64 v[72:73], v[64:65], -v[72:73]
        v_mov_b32 v68, 0x35793c76
        v_mov_b32 v69, 0x3dea39ef
        v_mul_f64 v[74:75], v[68:69], v[70:71]
        v_add_f64 v[72:73], v[72:73], -v[74:75]
        // Horner from c13 down: p = c13, then p = p * r + c
        v_mov_b32 v66, 0x13a86d09
        v_mov_b32 v67, 0x3de61246
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0xeff8d898
        v_mov_b32 v69, 0x3e21eed8
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x67f544e4
        v_mov_b32 v69, 0x3e5ae645
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0xb7789f5c
        v_mov_b32 v69, 0x3e927e4f
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0xa556c734
        v_mov_b32 v69, 0x3ec71de3
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x1a01a01a
        v_mov_b32 v69, 0x3efa01a0
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x1a01a01a
        v_mov_b32 v69, 0x3f2a01a0
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x16c16c17
        v_mov_b32 v69, 0x3f56c16c
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x11111111
        v_mov_b32 v69, 0x3f811111
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x55555555
        v_mov_b32 v69, 0x3fa55555
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x55555555
        v_mov_b32 v69, 0x3fc55555
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x00000000
        v_mov_b32 v69, 0x3fe00000
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x00000000
        v_mov_b32 v69, 0x3ff00000
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x00000000
        v_mov_b32 v69, 0x3ff00000
        v_add_f64 v[66:67], v[68:69], v[66:67]
        // the scaling: (p * 2^a) * 2^b, (a, b) the reference's three branches
        v_mov_b32 v74, v80
        v_mov_b32 v75, 0
        v_mov_b32 v81, 0x3ff
        v_add_nc_u32 v78, 0xfffffc01, v80
        v_cmp_lt_i32 vcc_lo, 0x3ff, v80
        s_wait_alu 0xfffd
        v_cndmask_b32 v74, v74, v81, vcc_lo
        v_cndmask_b32 v75, v75, v78, vcc_lo
        v_mov_b32 v81, 0xfffffc18
        v_add_nc_u32 v78, 0x3e8, v80
        v_cmp_gt_i32 vcc_lo, 0xfffffc03, v80
        s_wait_alu 0xfffd
        v_cndmask_b32 v74, v74, v78, vcc_lo
        v_cndmask_b32 v75, v75, v81, vcc_lo
        v_add_nc_u32 v74, 0x3ff, v74
        v_lshlrev_b32 v77, 20, v74
        v_mov_b32 v76, 0
        v_add_nc_u32 v75, 0x3ff, v75
        v_lshlrev_b32 v79, 20, v75
        v_mov_b32 v78, 0
        v_mul_f64 v[66:67], v[66:67], v[76:77]
        v_mul_f64 v[66:67], v[66:67], v[78:79]
        // below the underflow bound +0, above the overflow bound +inf, NaN itself
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v66, v66, 0, s42
        v_cndmask_b32_e64 v67, v67, 0, s42
        v_cndmask_b32_e64 v66, v66, 0, s41
        v_mov_b32 v81, 0x7ff00000
        v_cndmask_b32_e64 v67, v67, v81, s41
        v_cndmask_b32_e64 v66, v66, v64, s40
        v_cndmask_b32_e64 v67, v67, v65, s40
        v_cvt_f32_f64 v20, v[66:67]
        v_add_f32 v45, v45, v20
        // the width bins: MIN + (1 - MIN * bins) * (e / sum), each step rounded
        v_mov_b32 v46, 0x3f7d70a4
        v_div_scale_f32 v48, null, v45, v45, v11
        v_rcp_f32 v49, v48
        v_xor_b32 v48, 0x80000000, v48
        v_fma_f32 v50, v48, v49, 1.0
        v_fmac_f32 v49, v50, v49
        v_div_scale_f32 v50, vcc_lo, v11, v45, v11
        v_mul_f32 v51, v50, v49
        v_fma_f32 v52, v48, v51, v50
        v_fmac_f32 v51, v52, v49
        v_fmac_f32 v50, v48, v51
        s_wait_alu 0xfffd
        v_div_fmas_f32 v48, v50, v49, v51
        v_div_fixup_f32 v47, v48, v45, v11
        v_mul_f32 v47, v46, v47
        v_add_f32 v11, 0x3a83126f, v47
        v_div_scale_f32 v48, null, v45, v45, v12
        v_rcp_f32 v49, v48
        v_xor_b32 v48, 0x80000000, v48
        v_fma_f32 v50, v48, v49, 1.0
        v_fmac_f32 v49, v50, v49
        v_div_scale_f32 v50, vcc_lo, v12, v45, v12
        v_mul_f32 v51, v50, v49
        v_fma_f32 v52, v48, v51, v50
        v_fmac_f32 v51, v52, v49
        v_fmac_f32 v50, v48, v51
        s_wait_alu 0xfffd
        v_div_fmas_f32 v48, v50, v49, v51
        v_div_fixup_f32 v47, v48, v45, v12
        v_mul_f32 v47, v46, v47
        v_add_f32 v12, 0x3a83126f, v47
        v_div_scale_f32 v48, null, v45, v45, v13
        v_rcp_f32 v49, v48
        v_xor_b32 v48, 0x80000000, v48
        v_fma_f32 v50, v48, v49, 1.0
        v_fmac_f32 v49, v50, v49
        v_div_scale_f32 v50, vcc_lo, v13, v45, v13
        v_mul_f32 v51, v50, v49
        v_fma_f32 v52, v48, v51, v50
        v_fmac_f32 v51, v52, v49
        v_fmac_f32 v50, v48, v51
        s_wait_alu 0xfffd
        v_div_fmas_f32 v48, v50, v49, v51
        v_div_fixup_f32 v47, v48, v45, v13
        v_mul_f32 v47, v46, v47
        v_add_f32 v13, 0x3a83126f, v47
        v_div_scale_f32 v48, null, v45, v45, v14
        v_rcp_f32 v49, v48
        v_xor_b32 v48, 0x80000000, v48
        v_fma_f32 v50, v48, v49, 1.0
        v_fmac_f32 v49, v50, v49
        v_div_scale_f32 v50, vcc_lo, v14, v45, v14
        v_mul_f32 v51, v50, v49
        v_fma_f32 v52, v48, v51, v50
        v_fmac_f32 v51, v52, v49
        v_fmac_f32 v50, v48, v51
        s_wait_alu 0xfffd
        v_div_fmas_f32 v48, v50, v49, v51
        v_div_fixup_f32 v47, v48, v45, v14
        v_mul_f32 v47, v46, v47
        v_add_f32 v14, 0x3a83126f, v47
        v_div_scale_f32 v48, null, v45, v45, v15
        v_rcp_f32 v49, v48
        v_xor_b32 v48, 0x80000000, v48
        v_fma_f32 v50, v48, v49, 1.0
        v_fmac_f32 v49, v50, v49
        v_div_scale_f32 v50, vcc_lo, v15, v45, v15
        v_mul_f32 v51, v50, v49
        v_fma_f32 v52, v48, v51, v50
        v_fmac_f32 v51, v52, v49
        v_fmac_f32 v50, v48, v51
        s_wait_alu 0xfffd
        v_div_fmas_f32 v48, v50, v49, v51
        v_div_fixup_f32 v47, v48, v45, v15
        v_mul_f32 v47, v46, v47
        v_add_f32 v15, 0x3a83126f, v47
        v_div_scale_f32 v48, null, v45, v45, v16
        v_rcp_f32 v49, v48
        v_xor_b32 v48, 0x80000000, v48
        v_fma_f32 v50, v48, v49, 1.0
        v_fmac_f32 v49, v50, v49
        v_div_scale_f32 v50, vcc_lo, v16, v45, v16
        v_mul_f32 v51, v50, v49
        v_fma_f32 v52, v48, v51, v50
        v_fmac_f32 v51, v52, v49
        v_fmac_f32 v50, v48, v51
        s_wait_alu 0xfffd
        v_div_fmas_f32 v48, v50, v49, v51
        v_div_fixup_f32 v47, v48, v45, v16
        v_mul_f32 v47, v46, v47
        v_add_f32 v16, 0x3a83126f, v47
        v_div_scale_f32 v48, null, v45, v45, v17
        v_rcp_f32 v49, v48
        v_xor_b32 v48, 0x80000000, v48
        v_fma_f32 v50, v48, v49, 1.0
        v_fmac_f32 v49, v50, v49
        v_div_scale_f32 v50, vcc_lo, v17, v45, v17
        v_mul_f32 v51, v50, v49
        v_fma_f32 v52, v48, v51, v50
        v_fmac_f32 v51, v52, v49
        v_fmac_f32 v50, v48, v51
        s_wait_alu 0xfffd
        v_div_fmas_f32 v48, v50, v49, v51
        v_div_fixup_f32 v47, v48, v45, v17
        v_mul_f32 v47, v46, v47
        v_add_f32 v17, 0x3a83126f, v47
        v_div_scale_f32 v48, null, v45, v45, v18
        v_rcp_f32 v49, v48
        v_xor_b32 v48, 0x80000000, v48
        v_fma_f32 v50, v48, v49, 1.0
        v_fmac_f32 v49, v50, v49
        v_div_scale_f32 v50, vcc_lo, v18, v45, v18
        v_mul_f32 v51, v50, v49
        v_fma_f32 v52, v48, v51, v50
        v_fmac_f32 v51, v52, v49
        v_fmac_f32 v50, v48, v51
        s_wait_alu 0xfffd
        v_div_fmas_f32 v48, v50, v49, v51
        v_div_fixup_f32 v47, v48, v45, v18
        v_mul_f32 v47, v46, v47
        v_add_f32 v18, 0x3a83126f, v47
        v_div_scale_f32 v48, null, v45, v45, v19
        v_rcp_f32 v49, v48
        v_xor_b32 v48, 0x80000000, v48
        v_fma_f32 v50, v48, v49, 1.0
        v_fmac_f32 v49, v50, v49
        v_div_scale_f32 v50, vcc_lo, v19, v45, v19
        v_mul_f32 v51, v50, v49
        v_fma_f32 v52, v48, v51, v50
        v_fmac_f32 v51, v52, v49
        v_fmac_f32 v50, v48, v51
        s_wait_alu 0xfffd
        v_div_fmas_f32 v48, v50, v49, v51
        v_div_fixup_f32 v47, v48, v45, v19
        v_mul_f32 v47, v46, v47
        v_add_f32 v19, 0x3a83126f, v47
        v_div_scale_f32 v48, null, v45, v45, v20
        v_rcp_f32 v49, v48
        v_xor_b32 v48, 0x80000000, v48
        v_fma_f32 v50, v48, v49, 1.0
        v_fmac_f32 v49, v50, v49
        v_div_scale_f32 v50, vcc_lo, v20, v45, v20
        v_mul_f32 v51, v50, v49
        v_fma_f32 v52, v48, v51, v50
        v_fmac_f32 v51, v52, v49
        v_fmac_f32 v50, v48, v51
        s_wait_alu 0xfffd
        v_div_fmas_f32 v48, v50, v49, v51
        v_div_fixup_f32 v47, v48, v45, v20
        v_mul_f32 v47, v46, v47
        v_add_f32 v20, 0x3a83126f, v47
        // the knots: cumulative from +0, then 10 * c - 5; the ends exactly -5 and 5
        v_mov_b32 v45, 0
        v_add_f32 v45, v45, v11
        v_mul_f32 v47, 0x41200000, v45
        v_subrev_f32 v11, 0x40a00000, v47
        v_add_f32 v45, v45, v12
        v_mul_f32 v47, 0x41200000, v45
        v_subrev_f32 v12, 0x40a00000, v47
        v_add_f32 v45, v45, v13
        v_mul_f32 v47, 0x41200000, v45
        v_subrev_f32 v13, 0x40a00000, v47
        v_add_f32 v45, v45, v14
        v_mul_f32 v47, 0x41200000, v45
        v_subrev_f32 v14, 0x40a00000, v47
        v_add_f32 v45, v45, v15
        v_mul_f32 v47, 0x41200000, v45
        v_subrev_f32 v15, 0x40a00000, v47
        v_add_f32 v45, v45, v16
        v_mul_f32 v47, 0x41200000, v45
        v_subrev_f32 v16, 0x40a00000, v47
        v_add_f32 v45, v45, v17
        v_mul_f32 v47, 0x41200000, v45
        v_subrev_f32 v17, 0x40a00000, v47
        v_add_f32 v45, v45, v18
        v_mul_f32 v47, 0x41200000, v45
        v_subrev_f32 v18, 0x40a00000, v47
        v_add_f32 v45, v45, v19
        v_mul_f32 v47, 0x41200000, v45
        v_subrev_f32 v19, 0x40a00000, v47
        v_add_f32 v45, v45, v20
        v_mul_f32 v47, 0x41200000, v45
        v_subrev_f32 v20, 0x40a00000, v47
        v_mov_b32 v10, 0xc0a00000
        v_mov_b32 v20, 0x40a00000
        // the heights, scaled; their knots
        s_mul_i32 s23, s22, 10
        s_wait_alu 0xfffe
        v_add_nc_u32 v4, s23, v2
        global_load_dword v22, v4, s[6:7]
        v_add_nc_u32 v4, s22, v4
        global_load_dword v23, v4, s[6:7]
        v_add_nc_u32 v4, s22, v4
        global_load_dword v24, v4, s[6:7]
        v_add_nc_u32 v4, s22, v4
        global_load_dword v25, v4, s[6:7]
        v_add_nc_u32 v4, s22, v4
        global_load_dword v26, v4, s[6:7]
        v_add_nc_u32 v4, s22, v4
        global_load_dword v27, v4, s[6:7]
        v_add_nc_u32 v4, s22, v4
        global_load_dword v28, v4, s[6:7]
        v_add_nc_u32 v4, s22, v4
        global_load_dword v29, v4, s[6:7]
        v_add_nc_u32 v4, s22, v4
        global_load_dword v30, v4, s[6:7]
        v_add_nc_u32 v4, s22, v4
        global_load_dword v31, v4, s[6:7]
        v_add_nc_u32 v4, s22, v4
        s_wait_loadcnt 0x0
        v_mul_f32 v22, s11, v22
        v_mul_f32 v23, s11, v23
        v_mul_f32 v24, s11, v24
        v_mul_f32 v25, s11, v25
        v_mul_f32 v26, s11, v26
        v_mul_f32 v27, s11, v27
        v_mul_f32 v28, s11, v28
        v_mul_f32 v29, s11, v29
        v_mul_f32 v30, s11, v30
        v_mul_f32 v31, s11, v31
        // the maximum from -inf (a NaN is ignored, as f32::max does)
        v_mov_b32 v44, 0xff800000
        v_max_num_f32 v44, v44, v22
        v_max_num_f32 v44, v44, v23
        v_max_num_f32 v44, v44, v24
        v_max_num_f32 v44, v44, v25
        v_max_num_f32 v44, v44, v26
        v_max_num_f32 v44, v44, v27
        v_max_num_f32 v44, v44, v28
        v_max_num_f32 v44, v44, v29
        v_max_num_f32 v44, v44, v30
        v_max_num_f32 v44, v44, v31
        // e = exp(v - max), summed from +0 in order
        v_mov_b32 v45, 0
        v_sub_f32 v22, v22, v44
        v_cvt_f64_f32 v[64:65], v22
        // tenta-exp: NaN, above the overflow and below the underflow bound
        v_cmp_u_f64_e64 s40, v[64:65], v[64:65]
        v_mov_b32 v68, 0xfefa39ef
        v_mov_b32 v69, 0x40862e42
        v_cmp_lt_f64_e64 s41, v[68:69], v[64:65]
        v_mov_b32 v68, 0xd52d3052
        v_mov_b32 v69, 0xc0874910
        v_cmp_gt_f64_e64 s42, v[68:69], v[64:65]
        // k = floor(x * INV_LN2 + 0.5)
        v_mov_b32 v68, 0x652b82fe
        v_mov_b32 v69, 0x3ff71547
        v_mul_f64 v[70:71], v[68:69], v[64:65]
        v_add_f64 v[70:71], 0.5, v[70:71]
        v_floor_f64 v[70:71], v[70:71]
        v_cvt_i32_f64 v80, v[70:71]
        // r = (x - k * LN2_HI) - k * LN2_LO
        v_mov_b32 v68, 0xfee00000
        v_mov_b32 v69, 0x3fe62e42
        v_mul_f64 v[72:73], v[68:69], v[70:71]
        v_add_f64 v[72:73], v[64:65], -v[72:73]
        v_mov_b32 v68, 0x35793c76
        v_mov_b32 v69, 0x3dea39ef
        v_mul_f64 v[74:75], v[68:69], v[70:71]
        v_add_f64 v[72:73], v[72:73], -v[74:75]
        // Horner from c13 down: p = c13, then p = p * r + c
        v_mov_b32 v66, 0x13a86d09
        v_mov_b32 v67, 0x3de61246
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0xeff8d898
        v_mov_b32 v69, 0x3e21eed8
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x67f544e4
        v_mov_b32 v69, 0x3e5ae645
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0xb7789f5c
        v_mov_b32 v69, 0x3e927e4f
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0xa556c734
        v_mov_b32 v69, 0x3ec71de3
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x1a01a01a
        v_mov_b32 v69, 0x3efa01a0
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x1a01a01a
        v_mov_b32 v69, 0x3f2a01a0
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x16c16c17
        v_mov_b32 v69, 0x3f56c16c
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x11111111
        v_mov_b32 v69, 0x3f811111
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x55555555
        v_mov_b32 v69, 0x3fa55555
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x55555555
        v_mov_b32 v69, 0x3fc55555
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x00000000
        v_mov_b32 v69, 0x3fe00000
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x00000000
        v_mov_b32 v69, 0x3ff00000
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x00000000
        v_mov_b32 v69, 0x3ff00000
        v_add_f64 v[66:67], v[68:69], v[66:67]
        // the scaling: (p * 2^a) * 2^b, (a, b) the reference's three branches
        v_mov_b32 v74, v80
        v_mov_b32 v75, 0
        v_mov_b32 v81, 0x3ff
        v_add_nc_u32 v78, 0xfffffc01, v80
        v_cmp_lt_i32 vcc_lo, 0x3ff, v80
        s_wait_alu 0xfffd
        v_cndmask_b32 v74, v74, v81, vcc_lo
        v_cndmask_b32 v75, v75, v78, vcc_lo
        v_mov_b32 v81, 0xfffffc18
        v_add_nc_u32 v78, 0x3e8, v80
        v_cmp_gt_i32 vcc_lo, 0xfffffc03, v80
        s_wait_alu 0xfffd
        v_cndmask_b32 v74, v74, v78, vcc_lo
        v_cndmask_b32 v75, v75, v81, vcc_lo
        v_add_nc_u32 v74, 0x3ff, v74
        v_lshlrev_b32 v77, 20, v74
        v_mov_b32 v76, 0
        v_add_nc_u32 v75, 0x3ff, v75
        v_lshlrev_b32 v79, 20, v75
        v_mov_b32 v78, 0
        v_mul_f64 v[66:67], v[66:67], v[76:77]
        v_mul_f64 v[66:67], v[66:67], v[78:79]
        // below the underflow bound +0, above the overflow bound +inf, NaN itself
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v66, v66, 0, s42
        v_cndmask_b32_e64 v67, v67, 0, s42
        v_cndmask_b32_e64 v66, v66, 0, s41
        v_mov_b32 v81, 0x7ff00000
        v_cndmask_b32_e64 v67, v67, v81, s41
        v_cndmask_b32_e64 v66, v66, v64, s40
        v_cndmask_b32_e64 v67, v67, v65, s40
        v_cvt_f32_f64 v22, v[66:67]
        v_add_f32 v45, v45, v22
        v_sub_f32 v23, v23, v44
        v_cvt_f64_f32 v[64:65], v23
        // tenta-exp: NaN, above the overflow and below the underflow bound
        v_cmp_u_f64_e64 s40, v[64:65], v[64:65]
        v_mov_b32 v68, 0xfefa39ef
        v_mov_b32 v69, 0x40862e42
        v_cmp_lt_f64_e64 s41, v[68:69], v[64:65]
        v_mov_b32 v68, 0xd52d3052
        v_mov_b32 v69, 0xc0874910
        v_cmp_gt_f64_e64 s42, v[68:69], v[64:65]
        // k = floor(x * INV_LN2 + 0.5)
        v_mov_b32 v68, 0x652b82fe
        v_mov_b32 v69, 0x3ff71547
        v_mul_f64 v[70:71], v[68:69], v[64:65]
        v_add_f64 v[70:71], 0.5, v[70:71]
        v_floor_f64 v[70:71], v[70:71]
        v_cvt_i32_f64 v80, v[70:71]
        // r = (x - k * LN2_HI) - k * LN2_LO
        v_mov_b32 v68, 0xfee00000
        v_mov_b32 v69, 0x3fe62e42
        v_mul_f64 v[72:73], v[68:69], v[70:71]
        v_add_f64 v[72:73], v[64:65], -v[72:73]
        v_mov_b32 v68, 0x35793c76
        v_mov_b32 v69, 0x3dea39ef
        v_mul_f64 v[74:75], v[68:69], v[70:71]
        v_add_f64 v[72:73], v[72:73], -v[74:75]
        // Horner from c13 down: p = c13, then p = p * r + c
        v_mov_b32 v66, 0x13a86d09
        v_mov_b32 v67, 0x3de61246
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0xeff8d898
        v_mov_b32 v69, 0x3e21eed8
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x67f544e4
        v_mov_b32 v69, 0x3e5ae645
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0xb7789f5c
        v_mov_b32 v69, 0x3e927e4f
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0xa556c734
        v_mov_b32 v69, 0x3ec71de3
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x1a01a01a
        v_mov_b32 v69, 0x3efa01a0
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x1a01a01a
        v_mov_b32 v69, 0x3f2a01a0
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x16c16c17
        v_mov_b32 v69, 0x3f56c16c
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x11111111
        v_mov_b32 v69, 0x3f811111
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x55555555
        v_mov_b32 v69, 0x3fa55555
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x55555555
        v_mov_b32 v69, 0x3fc55555
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x00000000
        v_mov_b32 v69, 0x3fe00000
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x00000000
        v_mov_b32 v69, 0x3ff00000
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x00000000
        v_mov_b32 v69, 0x3ff00000
        v_add_f64 v[66:67], v[68:69], v[66:67]
        // the scaling: (p * 2^a) * 2^b, (a, b) the reference's three branches
        v_mov_b32 v74, v80
        v_mov_b32 v75, 0
        v_mov_b32 v81, 0x3ff
        v_add_nc_u32 v78, 0xfffffc01, v80
        v_cmp_lt_i32 vcc_lo, 0x3ff, v80
        s_wait_alu 0xfffd
        v_cndmask_b32 v74, v74, v81, vcc_lo
        v_cndmask_b32 v75, v75, v78, vcc_lo
        v_mov_b32 v81, 0xfffffc18
        v_add_nc_u32 v78, 0x3e8, v80
        v_cmp_gt_i32 vcc_lo, 0xfffffc03, v80
        s_wait_alu 0xfffd
        v_cndmask_b32 v74, v74, v78, vcc_lo
        v_cndmask_b32 v75, v75, v81, vcc_lo
        v_add_nc_u32 v74, 0x3ff, v74
        v_lshlrev_b32 v77, 20, v74
        v_mov_b32 v76, 0
        v_add_nc_u32 v75, 0x3ff, v75
        v_lshlrev_b32 v79, 20, v75
        v_mov_b32 v78, 0
        v_mul_f64 v[66:67], v[66:67], v[76:77]
        v_mul_f64 v[66:67], v[66:67], v[78:79]
        // below the underflow bound +0, above the overflow bound +inf, NaN itself
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v66, v66, 0, s42
        v_cndmask_b32_e64 v67, v67, 0, s42
        v_cndmask_b32_e64 v66, v66, 0, s41
        v_mov_b32 v81, 0x7ff00000
        v_cndmask_b32_e64 v67, v67, v81, s41
        v_cndmask_b32_e64 v66, v66, v64, s40
        v_cndmask_b32_e64 v67, v67, v65, s40
        v_cvt_f32_f64 v23, v[66:67]
        v_add_f32 v45, v45, v23
        v_sub_f32 v24, v24, v44
        v_cvt_f64_f32 v[64:65], v24
        // tenta-exp: NaN, above the overflow and below the underflow bound
        v_cmp_u_f64_e64 s40, v[64:65], v[64:65]
        v_mov_b32 v68, 0xfefa39ef
        v_mov_b32 v69, 0x40862e42
        v_cmp_lt_f64_e64 s41, v[68:69], v[64:65]
        v_mov_b32 v68, 0xd52d3052
        v_mov_b32 v69, 0xc0874910
        v_cmp_gt_f64_e64 s42, v[68:69], v[64:65]
        // k = floor(x * INV_LN2 + 0.5)
        v_mov_b32 v68, 0x652b82fe
        v_mov_b32 v69, 0x3ff71547
        v_mul_f64 v[70:71], v[68:69], v[64:65]
        v_add_f64 v[70:71], 0.5, v[70:71]
        v_floor_f64 v[70:71], v[70:71]
        v_cvt_i32_f64 v80, v[70:71]
        // r = (x - k * LN2_HI) - k * LN2_LO
        v_mov_b32 v68, 0xfee00000
        v_mov_b32 v69, 0x3fe62e42
        v_mul_f64 v[72:73], v[68:69], v[70:71]
        v_add_f64 v[72:73], v[64:65], -v[72:73]
        v_mov_b32 v68, 0x35793c76
        v_mov_b32 v69, 0x3dea39ef
        v_mul_f64 v[74:75], v[68:69], v[70:71]
        v_add_f64 v[72:73], v[72:73], -v[74:75]
        // Horner from c13 down: p = c13, then p = p * r + c
        v_mov_b32 v66, 0x13a86d09
        v_mov_b32 v67, 0x3de61246
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0xeff8d898
        v_mov_b32 v69, 0x3e21eed8
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x67f544e4
        v_mov_b32 v69, 0x3e5ae645
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0xb7789f5c
        v_mov_b32 v69, 0x3e927e4f
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0xa556c734
        v_mov_b32 v69, 0x3ec71de3
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x1a01a01a
        v_mov_b32 v69, 0x3efa01a0
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x1a01a01a
        v_mov_b32 v69, 0x3f2a01a0
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x16c16c17
        v_mov_b32 v69, 0x3f56c16c
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x11111111
        v_mov_b32 v69, 0x3f811111
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x55555555
        v_mov_b32 v69, 0x3fa55555
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x55555555
        v_mov_b32 v69, 0x3fc55555
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x00000000
        v_mov_b32 v69, 0x3fe00000
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x00000000
        v_mov_b32 v69, 0x3ff00000
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x00000000
        v_mov_b32 v69, 0x3ff00000
        v_add_f64 v[66:67], v[68:69], v[66:67]
        // the scaling: (p * 2^a) * 2^b, (a, b) the reference's three branches
        v_mov_b32 v74, v80
        v_mov_b32 v75, 0
        v_mov_b32 v81, 0x3ff
        v_add_nc_u32 v78, 0xfffffc01, v80
        v_cmp_lt_i32 vcc_lo, 0x3ff, v80
        s_wait_alu 0xfffd
        v_cndmask_b32 v74, v74, v81, vcc_lo
        v_cndmask_b32 v75, v75, v78, vcc_lo
        v_mov_b32 v81, 0xfffffc18
        v_add_nc_u32 v78, 0x3e8, v80
        v_cmp_gt_i32 vcc_lo, 0xfffffc03, v80
        s_wait_alu 0xfffd
        v_cndmask_b32 v74, v74, v78, vcc_lo
        v_cndmask_b32 v75, v75, v81, vcc_lo
        v_add_nc_u32 v74, 0x3ff, v74
        v_lshlrev_b32 v77, 20, v74
        v_mov_b32 v76, 0
        v_add_nc_u32 v75, 0x3ff, v75
        v_lshlrev_b32 v79, 20, v75
        v_mov_b32 v78, 0
        v_mul_f64 v[66:67], v[66:67], v[76:77]
        v_mul_f64 v[66:67], v[66:67], v[78:79]
        // below the underflow bound +0, above the overflow bound +inf, NaN itself
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v66, v66, 0, s42
        v_cndmask_b32_e64 v67, v67, 0, s42
        v_cndmask_b32_e64 v66, v66, 0, s41
        v_mov_b32 v81, 0x7ff00000
        v_cndmask_b32_e64 v67, v67, v81, s41
        v_cndmask_b32_e64 v66, v66, v64, s40
        v_cndmask_b32_e64 v67, v67, v65, s40
        v_cvt_f32_f64 v24, v[66:67]
        v_add_f32 v45, v45, v24
        v_sub_f32 v25, v25, v44
        v_cvt_f64_f32 v[64:65], v25
        // tenta-exp: NaN, above the overflow and below the underflow bound
        v_cmp_u_f64_e64 s40, v[64:65], v[64:65]
        v_mov_b32 v68, 0xfefa39ef
        v_mov_b32 v69, 0x40862e42
        v_cmp_lt_f64_e64 s41, v[68:69], v[64:65]
        v_mov_b32 v68, 0xd52d3052
        v_mov_b32 v69, 0xc0874910
        v_cmp_gt_f64_e64 s42, v[68:69], v[64:65]
        // k = floor(x * INV_LN2 + 0.5)
        v_mov_b32 v68, 0x652b82fe
        v_mov_b32 v69, 0x3ff71547
        v_mul_f64 v[70:71], v[68:69], v[64:65]
        v_add_f64 v[70:71], 0.5, v[70:71]
        v_floor_f64 v[70:71], v[70:71]
        v_cvt_i32_f64 v80, v[70:71]
        // r = (x - k * LN2_HI) - k * LN2_LO
        v_mov_b32 v68, 0xfee00000
        v_mov_b32 v69, 0x3fe62e42
        v_mul_f64 v[72:73], v[68:69], v[70:71]
        v_add_f64 v[72:73], v[64:65], -v[72:73]
        v_mov_b32 v68, 0x35793c76
        v_mov_b32 v69, 0x3dea39ef
        v_mul_f64 v[74:75], v[68:69], v[70:71]
        v_add_f64 v[72:73], v[72:73], -v[74:75]
        // Horner from c13 down: p = c13, then p = p * r + c
        v_mov_b32 v66, 0x13a86d09
        v_mov_b32 v67, 0x3de61246
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0xeff8d898
        v_mov_b32 v69, 0x3e21eed8
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x67f544e4
        v_mov_b32 v69, 0x3e5ae645
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0xb7789f5c
        v_mov_b32 v69, 0x3e927e4f
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0xa556c734
        v_mov_b32 v69, 0x3ec71de3
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x1a01a01a
        v_mov_b32 v69, 0x3efa01a0
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x1a01a01a
        v_mov_b32 v69, 0x3f2a01a0
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x16c16c17
        v_mov_b32 v69, 0x3f56c16c
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x11111111
        v_mov_b32 v69, 0x3f811111
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x55555555
        v_mov_b32 v69, 0x3fa55555
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x55555555
        v_mov_b32 v69, 0x3fc55555
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x00000000
        v_mov_b32 v69, 0x3fe00000
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x00000000
        v_mov_b32 v69, 0x3ff00000
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x00000000
        v_mov_b32 v69, 0x3ff00000
        v_add_f64 v[66:67], v[68:69], v[66:67]
        // the scaling: (p * 2^a) * 2^b, (a, b) the reference's three branches
        v_mov_b32 v74, v80
        v_mov_b32 v75, 0
        v_mov_b32 v81, 0x3ff
        v_add_nc_u32 v78, 0xfffffc01, v80
        v_cmp_lt_i32 vcc_lo, 0x3ff, v80
        s_wait_alu 0xfffd
        v_cndmask_b32 v74, v74, v81, vcc_lo
        v_cndmask_b32 v75, v75, v78, vcc_lo
        v_mov_b32 v81, 0xfffffc18
        v_add_nc_u32 v78, 0x3e8, v80
        v_cmp_gt_i32 vcc_lo, 0xfffffc03, v80
        s_wait_alu 0xfffd
        v_cndmask_b32 v74, v74, v78, vcc_lo
        v_cndmask_b32 v75, v75, v81, vcc_lo
        v_add_nc_u32 v74, 0x3ff, v74
        v_lshlrev_b32 v77, 20, v74
        v_mov_b32 v76, 0
        v_add_nc_u32 v75, 0x3ff, v75
        v_lshlrev_b32 v79, 20, v75
        v_mov_b32 v78, 0
        v_mul_f64 v[66:67], v[66:67], v[76:77]
        v_mul_f64 v[66:67], v[66:67], v[78:79]
        // below the underflow bound +0, above the overflow bound +inf, NaN itself
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v66, v66, 0, s42
        v_cndmask_b32_e64 v67, v67, 0, s42
        v_cndmask_b32_e64 v66, v66, 0, s41
        v_mov_b32 v81, 0x7ff00000
        v_cndmask_b32_e64 v67, v67, v81, s41
        v_cndmask_b32_e64 v66, v66, v64, s40
        v_cndmask_b32_e64 v67, v67, v65, s40
        v_cvt_f32_f64 v25, v[66:67]
        v_add_f32 v45, v45, v25
        v_sub_f32 v26, v26, v44
        v_cvt_f64_f32 v[64:65], v26
        // tenta-exp: NaN, above the overflow and below the underflow bound
        v_cmp_u_f64_e64 s40, v[64:65], v[64:65]
        v_mov_b32 v68, 0xfefa39ef
        v_mov_b32 v69, 0x40862e42
        v_cmp_lt_f64_e64 s41, v[68:69], v[64:65]
        v_mov_b32 v68, 0xd52d3052
        v_mov_b32 v69, 0xc0874910
        v_cmp_gt_f64_e64 s42, v[68:69], v[64:65]
        // k = floor(x * INV_LN2 + 0.5)
        v_mov_b32 v68, 0x652b82fe
        v_mov_b32 v69, 0x3ff71547
        v_mul_f64 v[70:71], v[68:69], v[64:65]
        v_add_f64 v[70:71], 0.5, v[70:71]
        v_floor_f64 v[70:71], v[70:71]
        v_cvt_i32_f64 v80, v[70:71]
        // r = (x - k * LN2_HI) - k * LN2_LO
        v_mov_b32 v68, 0xfee00000
        v_mov_b32 v69, 0x3fe62e42
        v_mul_f64 v[72:73], v[68:69], v[70:71]
        v_add_f64 v[72:73], v[64:65], -v[72:73]
        v_mov_b32 v68, 0x35793c76
        v_mov_b32 v69, 0x3dea39ef
        v_mul_f64 v[74:75], v[68:69], v[70:71]
        v_add_f64 v[72:73], v[72:73], -v[74:75]
        // Horner from c13 down: p = c13, then p = p * r + c
        v_mov_b32 v66, 0x13a86d09
        v_mov_b32 v67, 0x3de61246
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0xeff8d898
        v_mov_b32 v69, 0x3e21eed8
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x67f544e4
        v_mov_b32 v69, 0x3e5ae645
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0xb7789f5c
        v_mov_b32 v69, 0x3e927e4f
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0xa556c734
        v_mov_b32 v69, 0x3ec71de3
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x1a01a01a
        v_mov_b32 v69, 0x3efa01a0
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x1a01a01a
        v_mov_b32 v69, 0x3f2a01a0
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x16c16c17
        v_mov_b32 v69, 0x3f56c16c
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x11111111
        v_mov_b32 v69, 0x3f811111
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x55555555
        v_mov_b32 v69, 0x3fa55555
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x55555555
        v_mov_b32 v69, 0x3fc55555
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x00000000
        v_mov_b32 v69, 0x3fe00000
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x00000000
        v_mov_b32 v69, 0x3ff00000
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x00000000
        v_mov_b32 v69, 0x3ff00000
        v_add_f64 v[66:67], v[68:69], v[66:67]
        // the scaling: (p * 2^a) * 2^b, (a, b) the reference's three branches
        v_mov_b32 v74, v80
        v_mov_b32 v75, 0
        v_mov_b32 v81, 0x3ff
        v_add_nc_u32 v78, 0xfffffc01, v80
        v_cmp_lt_i32 vcc_lo, 0x3ff, v80
        s_wait_alu 0xfffd
        v_cndmask_b32 v74, v74, v81, vcc_lo
        v_cndmask_b32 v75, v75, v78, vcc_lo
        v_mov_b32 v81, 0xfffffc18
        v_add_nc_u32 v78, 0x3e8, v80
        v_cmp_gt_i32 vcc_lo, 0xfffffc03, v80
        s_wait_alu 0xfffd
        v_cndmask_b32 v74, v74, v78, vcc_lo
        v_cndmask_b32 v75, v75, v81, vcc_lo
        v_add_nc_u32 v74, 0x3ff, v74
        v_lshlrev_b32 v77, 20, v74
        v_mov_b32 v76, 0
        v_add_nc_u32 v75, 0x3ff, v75
        v_lshlrev_b32 v79, 20, v75
        v_mov_b32 v78, 0
        v_mul_f64 v[66:67], v[66:67], v[76:77]
        v_mul_f64 v[66:67], v[66:67], v[78:79]
        // below the underflow bound +0, above the overflow bound +inf, NaN itself
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v66, v66, 0, s42
        v_cndmask_b32_e64 v67, v67, 0, s42
        v_cndmask_b32_e64 v66, v66, 0, s41
        v_mov_b32 v81, 0x7ff00000
        v_cndmask_b32_e64 v67, v67, v81, s41
        v_cndmask_b32_e64 v66, v66, v64, s40
        v_cndmask_b32_e64 v67, v67, v65, s40
        v_cvt_f32_f64 v26, v[66:67]
        v_add_f32 v45, v45, v26
        v_sub_f32 v27, v27, v44
        v_cvt_f64_f32 v[64:65], v27
        // tenta-exp: NaN, above the overflow and below the underflow bound
        v_cmp_u_f64_e64 s40, v[64:65], v[64:65]
        v_mov_b32 v68, 0xfefa39ef
        v_mov_b32 v69, 0x40862e42
        v_cmp_lt_f64_e64 s41, v[68:69], v[64:65]
        v_mov_b32 v68, 0xd52d3052
        v_mov_b32 v69, 0xc0874910
        v_cmp_gt_f64_e64 s42, v[68:69], v[64:65]
        // k = floor(x * INV_LN2 + 0.5)
        v_mov_b32 v68, 0x652b82fe
        v_mov_b32 v69, 0x3ff71547
        v_mul_f64 v[70:71], v[68:69], v[64:65]
        v_add_f64 v[70:71], 0.5, v[70:71]
        v_floor_f64 v[70:71], v[70:71]
        v_cvt_i32_f64 v80, v[70:71]
        // r = (x - k * LN2_HI) - k * LN2_LO
        v_mov_b32 v68, 0xfee00000
        v_mov_b32 v69, 0x3fe62e42
        v_mul_f64 v[72:73], v[68:69], v[70:71]
        v_add_f64 v[72:73], v[64:65], -v[72:73]
        v_mov_b32 v68, 0x35793c76
        v_mov_b32 v69, 0x3dea39ef
        v_mul_f64 v[74:75], v[68:69], v[70:71]
        v_add_f64 v[72:73], v[72:73], -v[74:75]
        // Horner from c13 down: p = c13, then p = p * r + c
        v_mov_b32 v66, 0x13a86d09
        v_mov_b32 v67, 0x3de61246
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0xeff8d898
        v_mov_b32 v69, 0x3e21eed8
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x67f544e4
        v_mov_b32 v69, 0x3e5ae645
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0xb7789f5c
        v_mov_b32 v69, 0x3e927e4f
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0xa556c734
        v_mov_b32 v69, 0x3ec71de3
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x1a01a01a
        v_mov_b32 v69, 0x3efa01a0
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x1a01a01a
        v_mov_b32 v69, 0x3f2a01a0
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x16c16c17
        v_mov_b32 v69, 0x3f56c16c
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x11111111
        v_mov_b32 v69, 0x3f811111
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x55555555
        v_mov_b32 v69, 0x3fa55555
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x55555555
        v_mov_b32 v69, 0x3fc55555
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x00000000
        v_mov_b32 v69, 0x3fe00000
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x00000000
        v_mov_b32 v69, 0x3ff00000
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x00000000
        v_mov_b32 v69, 0x3ff00000
        v_add_f64 v[66:67], v[68:69], v[66:67]
        // the scaling: (p * 2^a) * 2^b, (a, b) the reference's three branches
        v_mov_b32 v74, v80
        v_mov_b32 v75, 0
        v_mov_b32 v81, 0x3ff
        v_add_nc_u32 v78, 0xfffffc01, v80
        v_cmp_lt_i32 vcc_lo, 0x3ff, v80
        s_wait_alu 0xfffd
        v_cndmask_b32 v74, v74, v81, vcc_lo
        v_cndmask_b32 v75, v75, v78, vcc_lo
        v_mov_b32 v81, 0xfffffc18
        v_add_nc_u32 v78, 0x3e8, v80
        v_cmp_gt_i32 vcc_lo, 0xfffffc03, v80
        s_wait_alu 0xfffd
        v_cndmask_b32 v74, v74, v78, vcc_lo
        v_cndmask_b32 v75, v75, v81, vcc_lo
        v_add_nc_u32 v74, 0x3ff, v74
        v_lshlrev_b32 v77, 20, v74
        v_mov_b32 v76, 0
        v_add_nc_u32 v75, 0x3ff, v75
        v_lshlrev_b32 v79, 20, v75
        v_mov_b32 v78, 0
        v_mul_f64 v[66:67], v[66:67], v[76:77]
        v_mul_f64 v[66:67], v[66:67], v[78:79]
        // below the underflow bound +0, above the overflow bound +inf, NaN itself
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v66, v66, 0, s42
        v_cndmask_b32_e64 v67, v67, 0, s42
        v_cndmask_b32_e64 v66, v66, 0, s41
        v_mov_b32 v81, 0x7ff00000
        v_cndmask_b32_e64 v67, v67, v81, s41
        v_cndmask_b32_e64 v66, v66, v64, s40
        v_cndmask_b32_e64 v67, v67, v65, s40
        v_cvt_f32_f64 v27, v[66:67]
        v_add_f32 v45, v45, v27
        v_sub_f32 v28, v28, v44
        v_cvt_f64_f32 v[64:65], v28
        // tenta-exp: NaN, above the overflow and below the underflow bound
        v_cmp_u_f64_e64 s40, v[64:65], v[64:65]
        v_mov_b32 v68, 0xfefa39ef
        v_mov_b32 v69, 0x40862e42
        v_cmp_lt_f64_e64 s41, v[68:69], v[64:65]
        v_mov_b32 v68, 0xd52d3052
        v_mov_b32 v69, 0xc0874910
        v_cmp_gt_f64_e64 s42, v[68:69], v[64:65]
        // k = floor(x * INV_LN2 + 0.5)
        v_mov_b32 v68, 0x652b82fe
        v_mov_b32 v69, 0x3ff71547
        v_mul_f64 v[70:71], v[68:69], v[64:65]
        v_add_f64 v[70:71], 0.5, v[70:71]
        v_floor_f64 v[70:71], v[70:71]
        v_cvt_i32_f64 v80, v[70:71]
        // r = (x - k * LN2_HI) - k * LN2_LO
        v_mov_b32 v68, 0xfee00000
        v_mov_b32 v69, 0x3fe62e42
        v_mul_f64 v[72:73], v[68:69], v[70:71]
        v_add_f64 v[72:73], v[64:65], -v[72:73]
        v_mov_b32 v68, 0x35793c76
        v_mov_b32 v69, 0x3dea39ef
        v_mul_f64 v[74:75], v[68:69], v[70:71]
        v_add_f64 v[72:73], v[72:73], -v[74:75]
        // Horner from c13 down: p = c13, then p = p * r + c
        v_mov_b32 v66, 0x13a86d09
        v_mov_b32 v67, 0x3de61246
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0xeff8d898
        v_mov_b32 v69, 0x3e21eed8
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x67f544e4
        v_mov_b32 v69, 0x3e5ae645
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0xb7789f5c
        v_mov_b32 v69, 0x3e927e4f
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0xa556c734
        v_mov_b32 v69, 0x3ec71de3
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x1a01a01a
        v_mov_b32 v69, 0x3efa01a0
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x1a01a01a
        v_mov_b32 v69, 0x3f2a01a0
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x16c16c17
        v_mov_b32 v69, 0x3f56c16c
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x11111111
        v_mov_b32 v69, 0x3f811111
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x55555555
        v_mov_b32 v69, 0x3fa55555
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x55555555
        v_mov_b32 v69, 0x3fc55555
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x00000000
        v_mov_b32 v69, 0x3fe00000
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x00000000
        v_mov_b32 v69, 0x3ff00000
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x00000000
        v_mov_b32 v69, 0x3ff00000
        v_add_f64 v[66:67], v[68:69], v[66:67]
        // the scaling: (p * 2^a) * 2^b, (a, b) the reference's three branches
        v_mov_b32 v74, v80
        v_mov_b32 v75, 0
        v_mov_b32 v81, 0x3ff
        v_add_nc_u32 v78, 0xfffffc01, v80
        v_cmp_lt_i32 vcc_lo, 0x3ff, v80
        s_wait_alu 0xfffd
        v_cndmask_b32 v74, v74, v81, vcc_lo
        v_cndmask_b32 v75, v75, v78, vcc_lo
        v_mov_b32 v81, 0xfffffc18
        v_add_nc_u32 v78, 0x3e8, v80
        v_cmp_gt_i32 vcc_lo, 0xfffffc03, v80
        s_wait_alu 0xfffd
        v_cndmask_b32 v74, v74, v78, vcc_lo
        v_cndmask_b32 v75, v75, v81, vcc_lo
        v_add_nc_u32 v74, 0x3ff, v74
        v_lshlrev_b32 v77, 20, v74
        v_mov_b32 v76, 0
        v_add_nc_u32 v75, 0x3ff, v75
        v_lshlrev_b32 v79, 20, v75
        v_mov_b32 v78, 0
        v_mul_f64 v[66:67], v[66:67], v[76:77]
        v_mul_f64 v[66:67], v[66:67], v[78:79]
        // below the underflow bound +0, above the overflow bound +inf, NaN itself
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v66, v66, 0, s42
        v_cndmask_b32_e64 v67, v67, 0, s42
        v_cndmask_b32_e64 v66, v66, 0, s41
        v_mov_b32 v81, 0x7ff00000
        v_cndmask_b32_e64 v67, v67, v81, s41
        v_cndmask_b32_e64 v66, v66, v64, s40
        v_cndmask_b32_e64 v67, v67, v65, s40
        v_cvt_f32_f64 v28, v[66:67]
        v_add_f32 v45, v45, v28
        v_sub_f32 v29, v29, v44
        v_cvt_f64_f32 v[64:65], v29
        // tenta-exp: NaN, above the overflow and below the underflow bound
        v_cmp_u_f64_e64 s40, v[64:65], v[64:65]
        v_mov_b32 v68, 0xfefa39ef
        v_mov_b32 v69, 0x40862e42
        v_cmp_lt_f64_e64 s41, v[68:69], v[64:65]
        v_mov_b32 v68, 0xd52d3052
        v_mov_b32 v69, 0xc0874910
        v_cmp_gt_f64_e64 s42, v[68:69], v[64:65]
        // k = floor(x * INV_LN2 + 0.5)
        v_mov_b32 v68, 0x652b82fe
        v_mov_b32 v69, 0x3ff71547
        v_mul_f64 v[70:71], v[68:69], v[64:65]
        v_add_f64 v[70:71], 0.5, v[70:71]
        v_floor_f64 v[70:71], v[70:71]
        v_cvt_i32_f64 v80, v[70:71]
        // r = (x - k * LN2_HI) - k * LN2_LO
        v_mov_b32 v68, 0xfee00000
        v_mov_b32 v69, 0x3fe62e42
        v_mul_f64 v[72:73], v[68:69], v[70:71]
        v_add_f64 v[72:73], v[64:65], -v[72:73]
        v_mov_b32 v68, 0x35793c76
        v_mov_b32 v69, 0x3dea39ef
        v_mul_f64 v[74:75], v[68:69], v[70:71]
        v_add_f64 v[72:73], v[72:73], -v[74:75]
        // Horner from c13 down: p = c13, then p = p * r + c
        v_mov_b32 v66, 0x13a86d09
        v_mov_b32 v67, 0x3de61246
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0xeff8d898
        v_mov_b32 v69, 0x3e21eed8
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x67f544e4
        v_mov_b32 v69, 0x3e5ae645
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0xb7789f5c
        v_mov_b32 v69, 0x3e927e4f
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0xa556c734
        v_mov_b32 v69, 0x3ec71de3
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x1a01a01a
        v_mov_b32 v69, 0x3efa01a0
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x1a01a01a
        v_mov_b32 v69, 0x3f2a01a0
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x16c16c17
        v_mov_b32 v69, 0x3f56c16c
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x11111111
        v_mov_b32 v69, 0x3f811111
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x55555555
        v_mov_b32 v69, 0x3fa55555
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x55555555
        v_mov_b32 v69, 0x3fc55555
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x00000000
        v_mov_b32 v69, 0x3fe00000
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x00000000
        v_mov_b32 v69, 0x3ff00000
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x00000000
        v_mov_b32 v69, 0x3ff00000
        v_add_f64 v[66:67], v[68:69], v[66:67]
        // the scaling: (p * 2^a) * 2^b, (a, b) the reference's three branches
        v_mov_b32 v74, v80
        v_mov_b32 v75, 0
        v_mov_b32 v81, 0x3ff
        v_add_nc_u32 v78, 0xfffffc01, v80
        v_cmp_lt_i32 vcc_lo, 0x3ff, v80
        s_wait_alu 0xfffd
        v_cndmask_b32 v74, v74, v81, vcc_lo
        v_cndmask_b32 v75, v75, v78, vcc_lo
        v_mov_b32 v81, 0xfffffc18
        v_add_nc_u32 v78, 0x3e8, v80
        v_cmp_gt_i32 vcc_lo, 0xfffffc03, v80
        s_wait_alu 0xfffd
        v_cndmask_b32 v74, v74, v78, vcc_lo
        v_cndmask_b32 v75, v75, v81, vcc_lo
        v_add_nc_u32 v74, 0x3ff, v74
        v_lshlrev_b32 v77, 20, v74
        v_mov_b32 v76, 0
        v_add_nc_u32 v75, 0x3ff, v75
        v_lshlrev_b32 v79, 20, v75
        v_mov_b32 v78, 0
        v_mul_f64 v[66:67], v[66:67], v[76:77]
        v_mul_f64 v[66:67], v[66:67], v[78:79]
        // below the underflow bound +0, above the overflow bound +inf, NaN itself
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v66, v66, 0, s42
        v_cndmask_b32_e64 v67, v67, 0, s42
        v_cndmask_b32_e64 v66, v66, 0, s41
        v_mov_b32 v81, 0x7ff00000
        v_cndmask_b32_e64 v67, v67, v81, s41
        v_cndmask_b32_e64 v66, v66, v64, s40
        v_cndmask_b32_e64 v67, v67, v65, s40
        v_cvt_f32_f64 v29, v[66:67]
        v_add_f32 v45, v45, v29
        v_sub_f32 v30, v30, v44
        v_cvt_f64_f32 v[64:65], v30
        // tenta-exp: NaN, above the overflow and below the underflow bound
        v_cmp_u_f64_e64 s40, v[64:65], v[64:65]
        v_mov_b32 v68, 0xfefa39ef
        v_mov_b32 v69, 0x40862e42
        v_cmp_lt_f64_e64 s41, v[68:69], v[64:65]
        v_mov_b32 v68, 0xd52d3052
        v_mov_b32 v69, 0xc0874910
        v_cmp_gt_f64_e64 s42, v[68:69], v[64:65]
        // k = floor(x * INV_LN2 + 0.5)
        v_mov_b32 v68, 0x652b82fe
        v_mov_b32 v69, 0x3ff71547
        v_mul_f64 v[70:71], v[68:69], v[64:65]
        v_add_f64 v[70:71], 0.5, v[70:71]
        v_floor_f64 v[70:71], v[70:71]
        v_cvt_i32_f64 v80, v[70:71]
        // r = (x - k * LN2_HI) - k * LN2_LO
        v_mov_b32 v68, 0xfee00000
        v_mov_b32 v69, 0x3fe62e42
        v_mul_f64 v[72:73], v[68:69], v[70:71]
        v_add_f64 v[72:73], v[64:65], -v[72:73]
        v_mov_b32 v68, 0x35793c76
        v_mov_b32 v69, 0x3dea39ef
        v_mul_f64 v[74:75], v[68:69], v[70:71]
        v_add_f64 v[72:73], v[72:73], -v[74:75]
        // Horner from c13 down: p = c13, then p = p * r + c
        v_mov_b32 v66, 0x13a86d09
        v_mov_b32 v67, 0x3de61246
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0xeff8d898
        v_mov_b32 v69, 0x3e21eed8
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x67f544e4
        v_mov_b32 v69, 0x3e5ae645
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0xb7789f5c
        v_mov_b32 v69, 0x3e927e4f
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0xa556c734
        v_mov_b32 v69, 0x3ec71de3
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x1a01a01a
        v_mov_b32 v69, 0x3efa01a0
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x1a01a01a
        v_mov_b32 v69, 0x3f2a01a0
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x16c16c17
        v_mov_b32 v69, 0x3f56c16c
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x11111111
        v_mov_b32 v69, 0x3f811111
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x55555555
        v_mov_b32 v69, 0x3fa55555
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x55555555
        v_mov_b32 v69, 0x3fc55555
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x00000000
        v_mov_b32 v69, 0x3fe00000
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x00000000
        v_mov_b32 v69, 0x3ff00000
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x00000000
        v_mov_b32 v69, 0x3ff00000
        v_add_f64 v[66:67], v[68:69], v[66:67]
        // the scaling: (p * 2^a) * 2^b, (a, b) the reference's three branches
        v_mov_b32 v74, v80
        v_mov_b32 v75, 0
        v_mov_b32 v81, 0x3ff
        v_add_nc_u32 v78, 0xfffffc01, v80
        v_cmp_lt_i32 vcc_lo, 0x3ff, v80
        s_wait_alu 0xfffd
        v_cndmask_b32 v74, v74, v81, vcc_lo
        v_cndmask_b32 v75, v75, v78, vcc_lo
        v_mov_b32 v81, 0xfffffc18
        v_add_nc_u32 v78, 0x3e8, v80
        v_cmp_gt_i32 vcc_lo, 0xfffffc03, v80
        s_wait_alu 0xfffd
        v_cndmask_b32 v74, v74, v78, vcc_lo
        v_cndmask_b32 v75, v75, v81, vcc_lo
        v_add_nc_u32 v74, 0x3ff, v74
        v_lshlrev_b32 v77, 20, v74
        v_mov_b32 v76, 0
        v_add_nc_u32 v75, 0x3ff, v75
        v_lshlrev_b32 v79, 20, v75
        v_mov_b32 v78, 0
        v_mul_f64 v[66:67], v[66:67], v[76:77]
        v_mul_f64 v[66:67], v[66:67], v[78:79]
        // below the underflow bound +0, above the overflow bound +inf, NaN itself
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v66, v66, 0, s42
        v_cndmask_b32_e64 v67, v67, 0, s42
        v_cndmask_b32_e64 v66, v66, 0, s41
        v_mov_b32 v81, 0x7ff00000
        v_cndmask_b32_e64 v67, v67, v81, s41
        v_cndmask_b32_e64 v66, v66, v64, s40
        v_cndmask_b32_e64 v67, v67, v65, s40
        v_cvt_f32_f64 v30, v[66:67]
        v_add_f32 v45, v45, v30
        v_sub_f32 v31, v31, v44
        v_cvt_f64_f32 v[64:65], v31
        // tenta-exp: NaN, above the overflow and below the underflow bound
        v_cmp_u_f64_e64 s40, v[64:65], v[64:65]
        v_mov_b32 v68, 0xfefa39ef
        v_mov_b32 v69, 0x40862e42
        v_cmp_lt_f64_e64 s41, v[68:69], v[64:65]
        v_mov_b32 v68, 0xd52d3052
        v_mov_b32 v69, 0xc0874910
        v_cmp_gt_f64_e64 s42, v[68:69], v[64:65]
        // k = floor(x * INV_LN2 + 0.5)
        v_mov_b32 v68, 0x652b82fe
        v_mov_b32 v69, 0x3ff71547
        v_mul_f64 v[70:71], v[68:69], v[64:65]
        v_add_f64 v[70:71], 0.5, v[70:71]
        v_floor_f64 v[70:71], v[70:71]
        v_cvt_i32_f64 v80, v[70:71]
        // r = (x - k * LN2_HI) - k * LN2_LO
        v_mov_b32 v68, 0xfee00000
        v_mov_b32 v69, 0x3fe62e42
        v_mul_f64 v[72:73], v[68:69], v[70:71]
        v_add_f64 v[72:73], v[64:65], -v[72:73]
        v_mov_b32 v68, 0x35793c76
        v_mov_b32 v69, 0x3dea39ef
        v_mul_f64 v[74:75], v[68:69], v[70:71]
        v_add_f64 v[72:73], v[72:73], -v[74:75]
        // Horner from c13 down: p = c13, then p = p * r + c
        v_mov_b32 v66, 0x13a86d09
        v_mov_b32 v67, 0x3de61246
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0xeff8d898
        v_mov_b32 v69, 0x3e21eed8
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x67f544e4
        v_mov_b32 v69, 0x3e5ae645
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0xb7789f5c
        v_mov_b32 v69, 0x3e927e4f
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0xa556c734
        v_mov_b32 v69, 0x3ec71de3
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x1a01a01a
        v_mov_b32 v69, 0x3efa01a0
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x1a01a01a
        v_mov_b32 v69, 0x3f2a01a0
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x16c16c17
        v_mov_b32 v69, 0x3f56c16c
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x11111111
        v_mov_b32 v69, 0x3f811111
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x55555555
        v_mov_b32 v69, 0x3fa55555
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x55555555
        v_mov_b32 v69, 0x3fc55555
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x00000000
        v_mov_b32 v69, 0x3fe00000
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x00000000
        v_mov_b32 v69, 0x3ff00000
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x00000000
        v_mov_b32 v69, 0x3ff00000
        v_add_f64 v[66:67], v[68:69], v[66:67]
        // the scaling: (p * 2^a) * 2^b, (a, b) the reference's three branches
        v_mov_b32 v74, v80
        v_mov_b32 v75, 0
        v_mov_b32 v81, 0x3ff
        v_add_nc_u32 v78, 0xfffffc01, v80
        v_cmp_lt_i32 vcc_lo, 0x3ff, v80
        s_wait_alu 0xfffd
        v_cndmask_b32 v74, v74, v81, vcc_lo
        v_cndmask_b32 v75, v75, v78, vcc_lo
        v_mov_b32 v81, 0xfffffc18
        v_add_nc_u32 v78, 0x3e8, v80
        v_cmp_gt_i32 vcc_lo, 0xfffffc03, v80
        s_wait_alu 0xfffd
        v_cndmask_b32 v74, v74, v78, vcc_lo
        v_cndmask_b32 v75, v75, v81, vcc_lo
        v_add_nc_u32 v74, 0x3ff, v74
        v_lshlrev_b32 v77, 20, v74
        v_mov_b32 v76, 0
        v_add_nc_u32 v75, 0x3ff, v75
        v_lshlrev_b32 v79, 20, v75
        v_mov_b32 v78, 0
        v_mul_f64 v[66:67], v[66:67], v[76:77]
        v_mul_f64 v[66:67], v[66:67], v[78:79]
        // below the underflow bound +0, above the overflow bound +inf, NaN itself
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v66, v66, 0, s42
        v_cndmask_b32_e64 v67, v67, 0, s42
        v_cndmask_b32_e64 v66, v66, 0, s41
        v_mov_b32 v81, 0x7ff00000
        v_cndmask_b32_e64 v67, v67, v81, s41
        v_cndmask_b32_e64 v66, v66, v64, s40
        v_cndmask_b32_e64 v67, v67, v65, s40
        v_cvt_f32_f64 v31, v[66:67]
        v_add_f32 v45, v45, v31
        // the height bins: MIN + (1 - MIN * bins) * (e / sum), each step rounded
        v_mov_b32 v46, 0x3f7d70a4
        v_div_scale_f32 v48, null, v45, v45, v22
        v_rcp_f32 v49, v48
        v_xor_b32 v48, 0x80000000, v48
        v_fma_f32 v50, v48, v49, 1.0
        v_fmac_f32 v49, v50, v49
        v_div_scale_f32 v50, vcc_lo, v22, v45, v22
        v_mul_f32 v51, v50, v49
        v_fma_f32 v52, v48, v51, v50
        v_fmac_f32 v51, v52, v49
        v_fmac_f32 v50, v48, v51
        s_wait_alu 0xfffd
        v_div_fmas_f32 v48, v50, v49, v51
        v_div_fixup_f32 v47, v48, v45, v22
        v_mul_f32 v47, v46, v47
        v_add_f32 v22, 0x3a83126f, v47
        v_div_scale_f32 v48, null, v45, v45, v23
        v_rcp_f32 v49, v48
        v_xor_b32 v48, 0x80000000, v48
        v_fma_f32 v50, v48, v49, 1.0
        v_fmac_f32 v49, v50, v49
        v_div_scale_f32 v50, vcc_lo, v23, v45, v23
        v_mul_f32 v51, v50, v49
        v_fma_f32 v52, v48, v51, v50
        v_fmac_f32 v51, v52, v49
        v_fmac_f32 v50, v48, v51
        s_wait_alu 0xfffd
        v_div_fmas_f32 v48, v50, v49, v51
        v_div_fixup_f32 v47, v48, v45, v23
        v_mul_f32 v47, v46, v47
        v_add_f32 v23, 0x3a83126f, v47
        v_div_scale_f32 v48, null, v45, v45, v24
        v_rcp_f32 v49, v48
        v_xor_b32 v48, 0x80000000, v48
        v_fma_f32 v50, v48, v49, 1.0
        v_fmac_f32 v49, v50, v49
        v_div_scale_f32 v50, vcc_lo, v24, v45, v24
        v_mul_f32 v51, v50, v49
        v_fma_f32 v52, v48, v51, v50
        v_fmac_f32 v51, v52, v49
        v_fmac_f32 v50, v48, v51
        s_wait_alu 0xfffd
        v_div_fmas_f32 v48, v50, v49, v51
        v_div_fixup_f32 v47, v48, v45, v24
        v_mul_f32 v47, v46, v47
        v_add_f32 v24, 0x3a83126f, v47
        v_div_scale_f32 v48, null, v45, v45, v25
        v_rcp_f32 v49, v48
        v_xor_b32 v48, 0x80000000, v48
        v_fma_f32 v50, v48, v49, 1.0
        v_fmac_f32 v49, v50, v49
        v_div_scale_f32 v50, vcc_lo, v25, v45, v25
        v_mul_f32 v51, v50, v49
        v_fma_f32 v52, v48, v51, v50
        v_fmac_f32 v51, v52, v49
        v_fmac_f32 v50, v48, v51
        s_wait_alu 0xfffd
        v_div_fmas_f32 v48, v50, v49, v51
        v_div_fixup_f32 v47, v48, v45, v25
        v_mul_f32 v47, v46, v47
        v_add_f32 v25, 0x3a83126f, v47
        v_div_scale_f32 v48, null, v45, v45, v26
        v_rcp_f32 v49, v48
        v_xor_b32 v48, 0x80000000, v48
        v_fma_f32 v50, v48, v49, 1.0
        v_fmac_f32 v49, v50, v49
        v_div_scale_f32 v50, vcc_lo, v26, v45, v26
        v_mul_f32 v51, v50, v49
        v_fma_f32 v52, v48, v51, v50
        v_fmac_f32 v51, v52, v49
        v_fmac_f32 v50, v48, v51
        s_wait_alu 0xfffd
        v_div_fmas_f32 v48, v50, v49, v51
        v_div_fixup_f32 v47, v48, v45, v26
        v_mul_f32 v47, v46, v47
        v_add_f32 v26, 0x3a83126f, v47
        v_div_scale_f32 v48, null, v45, v45, v27
        v_rcp_f32 v49, v48
        v_xor_b32 v48, 0x80000000, v48
        v_fma_f32 v50, v48, v49, 1.0
        v_fmac_f32 v49, v50, v49
        v_div_scale_f32 v50, vcc_lo, v27, v45, v27
        v_mul_f32 v51, v50, v49
        v_fma_f32 v52, v48, v51, v50
        v_fmac_f32 v51, v52, v49
        v_fmac_f32 v50, v48, v51
        s_wait_alu 0xfffd
        v_div_fmas_f32 v48, v50, v49, v51
        v_div_fixup_f32 v47, v48, v45, v27
        v_mul_f32 v47, v46, v47
        v_add_f32 v27, 0x3a83126f, v47
        v_div_scale_f32 v48, null, v45, v45, v28
        v_rcp_f32 v49, v48
        v_xor_b32 v48, 0x80000000, v48
        v_fma_f32 v50, v48, v49, 1.0
        v_fmac_f32 v49, v50, v49
        v_div_scale_f32 v50, vcc_lo, v28, v45, v28
        v_mul_f32 v51, v50, v49
        v_fma_f32 v52, v48, v51, v50
        v_fmac_f32 v51, v52, v49
        v_fmac_f32 v50, v48, v51
        s_wait_alu 0xfffd
        v_div_fmas_f32 v48, v50, v49, v51
        v_div_fixup_f32 v47, v48, v45, v28
        v_mul_f32 v47, v46, v47
        v_add_f32 v28, 0x3a83126f, v47
        v_div_scale_f32 v48, null, v45, v45, v29
        v_rcp_f32 v49, v48
        v_xor_b32 v48, 0x80000000, v48
        v_fma_f32 v50, v48, v49, 1.0
        v_fmac_f32 v49, v50, v49
        v_div_scale_f32 v50, vcc_lo, v29, v45, v29
        v_mul_f32 v51, v50, v49
        v_fma_f32 v52, v48, v51, v50
        v_fmac_f32 v51, v52, v49
        v_fmac_f32 v50, v48, v51
        s_wait_alu 0xfffd
        v_div_fmas_f32 v48, v50, v49, v51
        v_div_fixup_f32 v47, v48, v45, v29
        v_mul_f32 v47, v46, v47
        v_add_f32 v29, 0x3a83126f, v47
        v_div_scale_f32 v48, null, v45, v45, v30
        v_rcp_f32 v49, v48
        v_xor_b32 v48, 0x80000000, v48
        v_fma_f32 v50, v48, v49, 1.0
        v_fmac_f32 v49, v50, v49
        v_div_scale_f32 v50, vcc_lo, v30, v45, v30
        v_mul_f32 v51, v50, v49
        v_fma_f32 v52, v48, v51, v50
        v_fmac_f32 v51, v52, v49
        v_fmac_f32 v50, v48, v51
        s_wait_alu 0xfffd
        v_div_fmas_f32 v48, v50, v49, v51
        v_div_fixup_f32 v47, v48, v45, v30
        v_mul_f32 v47, v46, v47
        v_add_f32 v30, 0x3a83126f, v47
        v_div_scale_f32 v48, null, v45, v45, v31
        v_rcp_f32 v49, v48
        v_xor_b32 v48, 0x80000000, v48
        v_fma_f32 v50, v48, v49, 1.0
        v_fmac_f32 v49, v50, v49
        v_div_scale_f32 v50, vcc_lo, v31, v45, v31
        v_mul_f32 v51, v50, v49
        v_fma_f32 v52, v48, v51, v50
        v_fmac_f32 v51, v52, v49
        v_fmac_f32 v50, v48, v51
        s_wait_alu 0xfffd
        v_div_fmas_f32 v48, v50, v49, v51
        v_div_fixup_f32 v47, v48, v45, v31
        v_mul_f32 v47, v46, v47
        v_add_f32 v31, 0x3a83126f, v47
        // the knots: cumulative from +0, then 10 * c - 5; the ends exactly -5 and 5
        v_mov_b32 v45, 0
        v_add_f32 v45, v45, v22
        v_mul_f32 v47, 0x41200000, v45
        v_subrev_f32 v22, 0x40a00000, v47
        v_add_f32 v45, v45, v23
        v_mul_f32 v47, 0x41200000, v45
        v_subrev_f32 v23, 0x40a00000, v47
        v_add_f32 v45, v45, v24
        v_mul_f32 v47, 0x41200000, v45
        v_subrev_f32 v24, 0x40a00000, v47
        v_add_f32 v45, v45, v25
        v_mul_f32 v47, 0x41200000, v45
        v_subrev_f32 v25, 0x40a00000, v47
        v_add_f32 v45, v45, v26
        v_mul_f32 v47, 0x41200000, v45
        v_subrev_f32 v26, 0x40a00000, v47
        v_add_f32 v45, v45, v27
        v_mul_f32 v47, 0x41200000, v45
        v_subrev_f32 v27, 0x40a00000, v47
        v_add_f32 v45, v45, v28
        v_mul_f32 v47, 0x41200000, v45
        v_subrev_f32 v28, 0x40a00000, v47
        v_add_f32 v45, v45, v29
        v_mul_f32 v47, 0x41200000, v45
        v_subrev_f32 v29, 0x40a00000, v47
        v_add_f32 v45, v45, v30
        v_mul_f32 v47, 0x41200000, v45
        v_subrev_f32 v30, 0x40a00000, v47
        v_add_f32 v45, v45, v31
        v_mul_f32 v47, 0x41200000, v45
        v_subrev_f32 v31, 0x40a00000, v47
        v_mov_b32 v21, 0xc0a00000
        v_mov_b32 v31, 0x40a00000
        // the derivatives: MIN + ln(1 + exp(v)), the ends from the boundary's argument
        s_mul_i32 s23, s22, 20
        s_wait_alu 0xfffe
        v_add_nc_u32 v4, s23, v2
        global_load_dword v33, v4, s[6:7]
        v_add_nc_u32 v4, s22, v4
        global_load_dword v34, v4, s[6:7]
        v_add_nc_u32 v4, s22, v4
        global_load_dword v35, v4, s[6:7]
        v_add_nc_u32 v4, s22, v4
        global_load_dword v36, v4, s[6:7]
        v_add_nc_u32 v4, s22, v4
        global_load_dword v37, v4, s[6:7]
        v_add_nc_u32 v4, s22, v4
        global_load_dword v38, v4, s[6:7]
        v_add_nc_u32 v4, s22, v4
        global_load_dword v39, v4, s[6:7]
        v_add_nc_u32 v4, s22, v4
        global_load_dword v40, v4, s[6:7]
        v_add_nc_u32 v4, s22, v4
        global_load_dword v41, v4, s[6:7]
        v_add_nc_u32 v4, s22, v4
        s_wait_loadcnt 0x0
        v_mov_b32 v32, s12
        v_mov_b32 v42, s12
        v_cvt_f64_f32 v[64:65], v32
        // tenta-exp: NaN, above the overflow and below the underflow bound
        v_cmp_u_f64_e64 s40, v[64:65], v[64:65]
        v_mov_b32 v68, 0xfefa39ef
        v_mov_b32 v69, 0x40862e42
        v_cmp_lt_f64_e64 s41, v[68:69], v[64:65]
        v_mov_b32 v68, 0xd52d3052
        v_mov_b32 v69, 0xc0874910
        v_cmp_gt_f64_e64 s42, v[68:69], v[64:65]
        // k = floor(x * INV_LN2 + 0.5)
        v_mov_b32 v68, 0x652b82fe
        v_mov_b32 v69, 0x3ff71547
        v_mul_f64 v[70:71], v[68:69], v[64:65]
        v_add_f64 v[70:71], 0.5, v[70:71]
        v_floor_f64 v[70:71], v[70:71]
        v_cvt_i32_f64 v80, v[70:71]
        // r = (x - k * LN2_HI) - k * LN2_LO
        v_mov_b32 v68, 0xfee00000
        v_mov_b32 v69, 0x3fe62e42
        v_mul_f64 v[72:73], v[68:69], v[70:71]
        v_add_f64 v[72:73], v[64:65], -v[72:73]
        v_mov_b32 v68, 0x35793c76
        v_mov_b32 v69, 0x3dea39ef
        v_mul_f64 v[74:75], v[68:69], v[70:71]
        v_add_f64 v[72:73], v[72:73], -v[74:75]
        // Horner from c13 down: p = c13, then p = p * r + c
        v_mov_b32 v66, 0x13a86d09
        v_mov_b32 v67, 0x3de61246
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0xeff8d898
        v_mov_b32 v69, 0x3e21eed8
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x67f544e4
        v_mov_b32 v69, 0x3e5ae645
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0xb7789f5c
        v_mov_b32 v69, 0x3e927e4f
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0xa556c734
        v_mov_b32 v69, 0x3ec71de3
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x1a01a01a
        v_mov_b32 v69, 0x3efa01a0
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x1a01a01a
        v_mov_b32 v69, 0x3f2a01a0
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x16c16c17
        v_mov_b32 v69, 0x3f56c16c
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x11111111
        v_mov_b32 v69, 0x3f811111
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x55555555
        v_mov_b32 v69, 0x3fa55555
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x55555555
        v_mov_b32 v69, 0x3fc55555
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x00000000
        v_mov_b32 v69, 0x3fe00000
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x00000000
        v_mov_b32 v69, 0x3ff00000
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x00000000
        v_mov_b32 v69, 0x3ff00000
        v_add_f64 v[66:67], v[68:69], v[66:67]
        // the scaling: (p * 2^a) * 2^b, (a, b) the reference's three branches
        v_mov_b32 v74, v80
        v_mov_b32 v75, 0
        v_mov_b32 v81, 0x3ff
        v_add_nc_u32 v78, 0xfffffc01, v80
        v_cmp_lt_i32 vcc_lo, 0x3ff, v80
        s_wait_alu 0xfffd
        v_cndmask_b32 v74, v74, v81, vcc_lo
        v_cndmask_b32 v75, v75, v78, vcc_lo
        v_mov_b32 v81, 0xfffffc18
        v_add_nc_u32 v78, 0x3e8, v80
        v_cmp_gt_i32 vcc_lo, 0xfffffc03, v80
        s_wait_alu 0xfffd
        v_cndmask_b32 v74, v74, v78, vcc_lo
        v_cndmask_b32 v75, v75, v81, vcc_lo
        v_add_nc_u32 v74, 0x3ff, v74
        v_lshlrev_b32 v77, 20, v74
        v_mov_b32 v76, 0
        v_add_nc_u32 v75, 0x3ff, v75
        v_lshlrev_b32 v79, 20, v75
        v_mov_b32 v78, 0
        v_mul_f64 v[66:67], v[66:67], v[76:77]
        v_mul_f64 v[66:67], v[66:67], v[78:79]
        // below the underflow bound +0, above the overflow bound +inf, NaN itself
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v66, v66, 0, s42
        v_cndmask_b32_e64 v67, v67, 0, s42
        v_cndmask_b32_e64 v66, v66, 0, s41
        v_mov_b32 v81, 0x7ff00000
        v_cndmask_b32_e64 v67, v67, v81, s41
        v_cndmask_b32_e64 v66, v66, v64, s40
        v_cndmask_b32_e64 v67, v67, v65, s40
        v_cvt_f32_f64 v32, v[66:67]
        v_add_f32 v32, 1.0, v32
        // ln of an argument at least one: u = m * 2^e, m in [sqrt2/2, sqrt2)
        v_cvt_f64_f32 v[64:65], v32
        v_bfe_u32 v80, v65, 20, 11
        v_add_nc_u32 v80, 0xfffffc01, v80
        v_mov_b32 v66, v64
        v_and_b32 v67, 0x000fffff, v65
        v_or_b32 v67, 0x3ff00000, v67
        v_mov_b32 v78, 0x667f3bcd
        v_mov_b32 v79, 0x3ff6a09e
        v_cmp_lt_f64_e64 s40, v[78:79], v[66:67]
        v_mul_f64 v[68:69], 0.5, v[66:67]
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v66, v66, v68, s40
        v_cndmask_b32_e64 v67, v67, v69, s40
        v_add_nc_u32 v81, 1, v80
        v_cndmask_b32_e64 v80, v80, v81, s40
        // s = (m - 1) / (m + 1); ln m = (2 s) * P(s * s)
        v_add_f64 v[68:69], -1.0, v[66:67]
        v_add_f64 v[70:71], 1.0, v[66:67]
        v_div_scale_f64 v[84:85], null, v[70:71], v[70:71], v[68:69]
        v_rcp_f64 v[86:87], v[84:85]
        s_nop 3
        v_fma_f64 v[88:89], -v[84:85], v[86:87], 1.0
        v_fma_f64 v[86:87], v[86:87], v[88:89], v[86:87]
        v_fma_f64 v[88:89], -v[84:85], v[86:87], 1.0
        v_fma_f64 v[86:87], v[86:87], v[88:89], v[86:87]
        v_div_scale_f64 v[90:91], vcc_lo, v[68:69], v[70:71], v[68:69]
        v_mul_f64 v[92:93], v[90:91], v[86:87]
        v_fma_f64 v[94:95], -v[84:85], v[92:93], v[90:91]
        v_fma_f64 v[92:93], v[94:95], v[86:87], v[92:93]
        v_fma_f64 v[94:95], -v[84:85], v[92:93], v[90:91]
        s_wait_alu 0xfffd
        v_div_fmas_f64 v[94:95], v[94:95], v[86:87], v[92:93]
        v_div_fixup_f64 v[72:73], v[94:95], v[70:71], v[68:69]
        v_mul_f64 v[74:75], v[72:73], v[72:73]
        v_mov_b32 v76, 0x590b2164
        v_mov_b32 v77, 0x3fa642c8
        v_mul_f64 v[76:77], v[76:77], v[74:75]
        v_mov_b32 v78, 0x18618618
        v_mov_b32 v79, 0x3fa86186
        v_add_f64 v[76:77], v[78:79], v[76:77]
        v_mul_f64 v[76:77], v[76:77], v[74:75]
        v_mov_b32 v78, 0xbca1af28
        v_mov_b32 v79, 0x3faaf286
        v_add_f64 v[76:77], v[78:79], v[76:77]
        v_mul_f64 v[76:77], v[76:77], v[74:75]
        v_mov_b32 v78, 0x1e1e1e1e
        v_mov_b32 v79, 0x3fae1e1e
        v_add_f64 v[76:77], v[78:79], v[76:77]
        v_mul_f64 v[76:77], v[76:77], v[74:75]
        v_mov_b32 v78, 0x11111111
        v_mov_b32 v79, 0x3fb11111
        v_add_f64 v[76:77], v[78:79], v[76:77]
        v_mul_f64 v[76:77], v[76:77], v[74:75]
        v_mov_b32 v78, 0x13b13b14
        v_mov_b32 v79, 0x3fb3b13b
        v_add_f64 v[76:77], v[78:79], v[76:77]
        v_mul_f64 v[76:77], v[76:77], v[74:75]
        v_mov_b32 v78, 0x745d1746
        v_mov_b32 v79, 0x3fb745d1
        v_add_f64 v[76:77], v[78:79], v[76:77]
        v_mul_f64 v[76:77], v[76:77], v[74:75]
        v_mov_b32 v78, 0x1c71c71c
        v_mov_b32 v79, 0x3fbc71c7
        v_add_f64 v[76:77], v[78:79], v[76:77]
        v_mul_f64 v[76:77], v[76:77], v[74:75]
        v_mov_b32 v78, 0x92492492
        v_mov_b32 v79, 0x3fc24924
        v_add_f64 v[76:77], v[78:79], v[76:77]
        v_mul_f64 v[76:77], v[76:77], v[74:75]
        v_mov_b32 v78, 0x9999999a
        v_mov_b32 v79, 0x3fc99999
        v_add_f64 v[76:77], v[78:79], v[76:77]
        v_mul_f64 v[76:77], v[76:77], v[74:75]
        v_mov_b32 v78, 0x55555555
        v_mov_b32 v79, 0x3fd55555
        v_add_f64 v[76:77], v[78:79], v[76:77]
        v_mul_f64 v[76:77], v[76:77], v[74:75]
        v_mov_b32 v78, 0x00000000
        v_mov_b32 v79, 0x3ff00000
        v_add_f64 v[76:77], v[78:79], v[76:77]
        v_add_f64 v[72:73], v[72:73], v[72:73]
        v_mul_f64 v[76:77], v[72:73], v[76:77]
        // ln u = e * LN2_HI + (e * LN2_LO + ln m)
        v_cvt_f64_i32 v[68:69], v80
        v_mov_b32 v78, 0x35793c76
        v_mov_b32 v79, 0x3dea39ef
        v_mul_f64 v[70:71], v[68:69], v[78:79]
        v_add_f64 v[70:71], v[70:71], v[76:77]
        v_mov_b32 v78, 0xfee00000
        v_mov_b32 v79, 0x3fe62e42
        v_mul_f64 v[74:75], v[68:69], v[78:79]
        v_add_f64 v[82:83], v[74:75], v[70:71]
        v_cvt_f32_f64 v32, v[82:83]
        // +inf answers itself
        v_cmp_eq_f32_e64 s40, 0x7f800000, v32
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v32, v32, v32, s40
        v_add_f32 v32, 0x3a83126f, v32
        v_cvt_f64_f32 v[64:65], v33
        // tenta-exp: NaN, above the overflow and below the underflow bound
        v_cmp_u_f64_e64 s40, v[64:65], v[64:65]
        v_mov_b32 v68, 0xfefa39ef
        v_mov_b32 v69, 0x40862e42
        v_cmp_lt_f64_e64 s41, v[68:69], v[64:65]
        v_mov_b32 v68, 0xd52d3052
        v_mov_b32 v69, 0xc0874910
        v_cmp_gt_f64_e64 s42, v[68:69], v[64:65]
        // k = floor(x * INV_LN2 + 0.5)
        v_mov_b32 v68, 0x652b82fe
        v_mov_b32 v69, 0x3ff71547
        v_mul_f64 v[70:71], v[68:69], v[64:65]
        v_add_f64 v[70:71], 0.5, v[70:71]
        v_floor_f64 v[70:71], v[70:71]
        v_cvt_i32_f64 v80, v[70:71]
        // r = (x - k * LN2_HI) - k * LN2_LO
        v_mov_b32 v68, 0xfee00000
        v_mov_b32 v69, 0x3fe62e42
        v_mul_f64 v[72:73], v[68:69], v[70:71]
        v_add_f64 v[72:73], v[64:65], -v[72:73]
        v_mov_b32 v68, 0x35793c76
        v_mov_b32 v69, 0x3dea39ef
        v_mul_f64 v[74:75], v[68:69], v[70:71]
        v_add_f64 v[72:73], v[72:73], -v[74:75]
        // Horner from c13 down: p = c13, then p = p * r + c
        v_mov_b32 v66, 0x13a86d09
        v_mov_b32 v67, 0x3de61246
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0xeff8d898
        v_mov_b32 v69, 0x3e21eed8
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x67f544e4
        v_mov_b32 v69, 0x3e5ae645
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0xb7789f5c
        v_mov_b32 v69, 0x3e927e4f
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0xa556c734
        v_mov_b32 v69, 0x3ec71de3
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x1a01a01a
        v_mov_b32 v69, 0x3efa01a0
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x1a01a01a
        v_mov_b32 v69, 0x3f2a01a0
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x16c16c17
        v_mov_b32 v69, 0x3f56c16c
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x11111111
        v_mov_b32 v69, 0x3f811111
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x55555555
        v_mov_b32 v69, 0x3fa55555
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x55555555
        v_mov_b32 v69, 0x3fc55555
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x00000000
        v_mov_b32 v69, 0x3fe00000
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x00000000
        v_mov_b32 v69, 0x3ff00000
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x00000000
        v_mov_b32 v69, 0x3ff00000
        v_add_f64 v[66:67], v[68:69], v[66:67]
        // the scaling: (p * 2^a) * 2^b, (a, b) the reference's three branches
        v_mov_b32 v74, v80
        v_mov_b32 v75, 0
        v_mov_b32 v81, 0x3ff
        v_add_nc_u32 v78, 0xfffffc01, v80
        v_cmp_lt_i32 vcc_lo, 0x3ff, v80
        s_wait_alu 0xfffd
        v_cndmask_b32 v74, v74, v81, vcc_lo
        v_cndmask_b32 v75, v75, v78, vcc_lo
        v_mov_b32 v81, 0xfffffc18
        v_add_nc_u32 v78, 0x3e8, v80
        v_cmp_gt_i32 vcc_lo, 0xfffffc03, v80
        s_wait_alu 0xfffd
        v_cndmask_b32 v74, v74, v78, vcc_lo
        v_cndmask_b32 v75, v75, v81, vcc_lo
        v_add_nc_u32 v74, 0x3ff, v74
        v_lshlrev_b32 v77, 20, v74
        v_mov_b32 v76, 0
        v_add_nc_u32 v75, 0x3ff, v75
        v_lshlrev_b32 v79, 20, v75
        v_mov_b32 v78, 0
        v_mul_f64 v[66:67], v[66:67], v[76:77]
        v_mul_f64 v[66:67], v[66:67], v[78:79]
        // below the underflow bound +0, above the overflow bound +inf, NaN itself
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v66, v66, 0, s42
        v_cndmask_b32_e64 v67, v67, 0, s42
        v_cndmask_b32_e64 v66, v66, 0, s41
        v_mov_b32 v81, 0x7ff00000
        v_cndmask_b32_e64 v67, v67, v81, s41
        v_cndmask_b32_e64 v66, v66, v64, s40
        v_cndmask_b32_e64 v67, v67, v65, s40
        v_cvt_f32_f64 v33, v[66:67]
        v_add_f32 v33, 1.0, v33
        // ln of an argument at least one: u = m * 2^e, m in [sqrt2/2, sqrt2)
        v_cvt_f64_f32 v[64:65], v33
        v_bfe_u32 v80, v65, 20, 11
        v_add_nc_u32 v80, 0xfffffc01, v80
        v_mov_b32 v66, v64
        v_and_b32 v67, 0x000fffff, v65
        v_or_b32 v67, 0x3ff00000, v67
        v_mov_b32 v78, 0x667f3bcd
        v_mov_b32 v79, 0x3ff6a09e
        v_cmp_lt_f64_e64 s40, v[78:79], v[66:67]
        v_mul_f64 v[68:69], 0.5, v[66:67]
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v66, v66, v68, s40
        v_cndmask_b32_e64 v67, v67, v69, s40
        v_add_nc_u32 v81, 1, v80
        v_cndmask_b32_e64 v80, v80, v81, s40
        // s = (m - 1) / (m + 1); ln m = (2 s) * P(s * s)
        v_add_f64 v[68:69], -1.0, v[66:67]
        v_add_f64 v[70:71], 1.0, v[66:67]
        v_div_scale_f64 v[84:85], null, v[70:71], v[70:71], v[68:69]
        v_rcp_f64 v[86:87], v[84:85]
        s_nop 3
        v_fma_f64 v[88:89], -v[84:85], v[86:87], 1.0
        v_fma_f64 v[86:87], v[86:87], v[88:89], v[86:87]
        v_fma_f64 v[88:89], -v[84:85], v[86:87], 1.0
        v_fma_f64 v[86:87], v[86:87], v[88:89], v[86:87]
        v_div_scale_f64 v[90:91], vcc_lo, v[68:69], v[70:71], v[68:69]
        v_mul_f64 v[92:93], v[90:91], v[86:87]
        v_fma_f64 v[94:95], -v[84:85], v[92:93], v[90:91]
        v_fma_f64 v[92:93], v[94:95], v[86:87], v[92:93]
        v_fma_f64 v[94:95], -v[84:85], v[92:93], v[90:91]
        s_wait_alu 0xfffd
        v_div_fmas_f64 v[94:95], v[94:95], v[86:87], v[92:93]
        v_div_fixup_f64 v[72:73], v[94:95], v[70:71], v[68:69]
        v_mul_f64 v[74:75], v[72:73], v[72:73]
        v_mov_b32 v76, 0x590b2164
        v_mov_b32 v77, 0x3fa642c8
        v_mul_f64 v[76:77], v[76:77], v[74:75]
        v_mov_b32 v78, 0x18618618
        v_mov_b32 v79, 0x3fa86186
        v_add_f64 v[76:77], v[78:79], v[76:77]
        v_mul_f64 v[76:77], v[76:77], v[74:75]
        v_mov_b32 v78, 0xbca1af28
        v_mov_b32 v79, 0x3faaf286
        v_add_f64 v[76:77], v[78:79], v[76:77]
        v_mul_f64 v[76:77], v[76:77], v[74:75]
        v_mov_b32 v78, 0x1e1e1e1e
        v_mov_b32 v79, 0x3fae1e1e
        v_add_f64 v[76:77], v[78:79], v[76:77]
        v_mul_f64 v[76:77], v[76:77], v[74:75]
        v_mov_b32 v78, 0x11111111
        v_mov_b32 v79, 0x3fb11111
        v_add_f64 v[76:77], v[78:79], v[76:77]
        v_mul_f64 v[76:77], v[76:77], v[74:75]
        v_mov_b32 v78, 0x13b13b14
        v_mov_b32 v79, 0x3fb3b13b
        v_add_f64 v[76:77], v[78:79], v[76:77]
        v_mul_f64 v[76:77], v[76:77], v[74:75]
        v_mov_b32 v78, 0x745d1746
        v_mov_b32 v79, 0x3fb745d1
        v_add_f64 v[76:77], v[78:79], v[76:77]
        v_mul_f64 v[76:77], v[76:77], v[74:75]
        v_mov_b32 v78, 0x1c71c71c
        v_mov_b32 v79, 0x3fbc71c7
        v_add_f64 v[76:77], v[78:79], v[76:77]
        v_mul_f64 v[76:77], v[76:77], v[74:75]
        v_mov_b32 v78, 0x92492492
        v_mov_b32 v79, 0x3fc24924
        v_add_f64 v[76:77], v[78:79], v[76:77]
        v_mul_f64 v[76:77], v[76:77], v[74:75]
        v_mov_b32 v78, 0x9999999a
        v_mov_b32 v79, 0x3fc99999
        v_add_f64 v[76:77], v[78:79], v[76:77]
        v_mul_f64 v[76:77], v[76:77], v[74:75]
        v_mov_b32 v78, 0x55555555
        v_mov_b32 v79, 0x3fd55555
        v_add_f64 v[76:77], v[78:79], v[76:77]
        v_mul_f64 v[76:77], v[76:77], v[74:75]
        v_mov_b32 v78, 0x00000000
        v_mov_b32 v79, 0x3ff00000
        v_add_f64 v[76:77], v[78:79], v[76:77]
        v_add_f64 v[72:73], v[72:73], v[72:73]
        v_mul_f64 v[76:77], v[72:73], v[76:77]
        // ln u = e * LN2_HI + (e * LN2_LO + ln m)
        v_cvt_f64_i32 v[68:69], v80
        v_mov_b32 v78, 0x35793c76
        v_mov_b32 v79, 0x3dea39ef
        v_mul_f64 v[70:71], v[68:69], v[78:79]
        v_add_f64 v[70:71], v[70:71], v[76:77]
        v_mov_b32 v78, 0xfee00000
        v_mov_b32 v79, 0x3fe62e42
        v_mul_f64 v[74:75], v[68:69], v[78:79]
        v_add_f64 v[82:83], v[74:75], v[70:71]
        v_cvt_f32_f64 v33, v[82:83]
        // +inf answers itself
        v_cmp_eq_f32_e64 s40, 0x7f800000, v33
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v33, v33, v33, s40
        v_add_f32 v33, 0x3a83126f, v33
        v_cvt_f64_f32 v[64:65], v34
        // tenta-exp: NaN, above the overflow and below the underflow bound
        v_cmp_u_f64_e64 s40, v[64:65], v[64:65]
        v_mov_b32 v68, 0xfefa39ef
        v_mov_b32 v69, 0x40862e42
        v_cmp_lt_f64_e64 s41, v[68:69], v[64:65]
        v_mov_b32 v68, 0xd52d3052
        v_mov_b32 v69, 0xc0874910
        v_cmp_gt_f64_e64 s42, v[68:69], v[64:65]
        // k = floor(x * INV_LN2 + 0.5)
        v_mov_b32 v68, 0x652b82fe
        v_mov_b32 v69, 0x3ff71547
        v_mul_f64 v[70:71], v[68:69], v[64:65]
        v_add_f64 v[70:71], 0.5, v[70:71]
        v_floor_f64 v[70:71], v[70:71]
        v_cvt_i32_f64 v80, v[70:71]
        // r = (x - k * LN2_HI) - k * LN2_LO
        v_mov_b32 v68, 0xfee00000
        v_mov_b32 v69, 0x3fe62e42
        v_mul_f64 v[72:73], v[68:69], v[70:71]
        v_add_f64 v[72:73], v[64:65], -v[72:73]
        v_mov_b32 v68, 0x35793c76
        v_mov_b32 v69, 0x3dea39ef
        v_mul_f64 v[74:75], v[68:69], v[70:71]
        v_add_f64 v[72:73], v[72:73], -v[74:75]
        // Horner from c13 down: p = c13, then p = p * r + c
        v_mov_b32 v66, 0x13a86d09
        v_mov_b32 v67, 0x3de61246
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0xeff8d898
        v_mov_b32 v69, 0x3e21eed8
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x67f544e4
        v_mov_b32 v69, 0x3e5ae645
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0xb7789f5c
        v_mov_b32 v69, 0x3e927e4f
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0xa556c734
        v_mov_b32 v69, 0x3ec71de3
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x1a01a01a
        v_mov_b32 v69, 0x3efa01a0
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x1a01a01a
        v_mov_b32 v69, 0x3f2a01a0
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x16c16c17
        v_mov_b32 v69, 0x3f56c16c
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x11111111
        v_mov_b32 v69, 0x3f811111
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x55555555
        v_mov_b32 v69, 0x3fa55555
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x55555555
        v_mov_b32 v69, 0x3fc55555
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x00000000
        v_mov_b32 v69, 0x3fe00000
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x00000000
        v_mov_b32 v69, 0x3ff00000
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x00000000
        v_mov_b32 v69, 0x3ff00000
        v_add_f64 v[66:67], v[68:69], v[66:67]
        // the scaling: (p * 2^a) * 2^b, (a, b) the reference's three branches
        v_mov_b32 v74, v80
        v_mov_b32 v75, 0
        v_mov_b32 v81, 0x3ff
        v_add_nc_u32 v78, 0xfffffc01, v80
        v_cmp_lt_i32 vcc_lo, 0x3ff, v80
        s_wait_alu 0xfffd
        v_cndmask_b32 v74, v74, v81, vcc_lo
        v_cndmask_b32 v75, v75, v78, vcc_lo
        v_mov_b32 v81, 0xfffffc18
        v_add_nc_u32 v78, 0x3e8, v80
        v_cmp_gt_i32 vcc_lo, 0xfffffc03, v80
        s_wait_alu 0xfffd
        v_cndmask_b32 v74, v74, v78, vcc_lo
        v_cndmask_b32 v75, v75, v81, vcc_lo
        v_add_nc_u32 v74, 0x3ff, v74
        v_lshlrev_b32 v77, 20, v74
        v_mov_b32 v76, 0
        v_add_nc_u32 v75, 0x3ff, v75
        v_lshlrev_b32 v79, 20, v75
        v_mov_b32 v78, 0
        v_mul_f64 v[66:67], v[66:67], v[76:77]
        v_mul_f64 v[66:67], v[66:67], v[78:79]
        // below the underflow bound +0, above the overflow bound +inf, NaN itself
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v66, v66, 0, s42
        v_cndmask_b32_e64 v67, v67, 0, s42
        v_cndmask_b32_e64 v66, v66, 0, s41
        v_mov_b32 v81, 0x7ff00000
        v_cndmask_b32_e64 v67, v67, v81, s41
        v_cndmask_b32_e64 v66, v66, v64, s40
        v_cndmask_b32_e64 v67, v67, v65, s40
        v_cvt_f32_f64 v34, v[66:67]
        v_add_f32 v34, 1.0, v34
        // ln of an argument at least one: u = m * 2^e, m in [sqrt2/2, sqrt2)
        v_cvt_f64_f32 v[64:65], v34
        v_bfe_u32 v80, v65, 20, 11
        v_add_nc_u32 v80, 0xfffffc01, v80
        v_mov_b32 v66, v64
        v_and_b32 v67, 0x000fffff, v65
        v_or_b32 v67, 0x3ff00000, v67
        v_mov_b32 v78, 0x667f3bcd
        v_mov_b32 v79, 0x3ff6a09e
        v_cmp_lt_f64_e64 s40, v[78:79], v[66:67]
        v_mul_f64 v[68:69], 0.5, v[66:67]
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v66, v66, v68, s40
        v_cndmask_b32_e64 v67, v67, v69, s40
        v_add_nc_u32 v81, 1, v80
        v_cndmask_b32_e64 v80, v80, v81, s40
        // s = (m - 1) / (m + 1); ln m = (2 s) * P(s * s)
        v_add_f64 v[68:69], -1.0, v[66:67]
        v_add_f64 v[70:71], 1.0, v[66:67]
        v_div_scale_f64 v[84:85], null, v[70:71], v[70:71], v[68:69]
        v_rcp_f64 v[86:87], v[84:85]
        s_nop 3
        v_fma_f64 v[88:89], -v[84:85], v[86:87], 1.0
        v_fma_f64 v[86:87], v[86:87], v[88:89], v[86:87]
        v_fma_f64 v[88:89], -v[84:85], v[86:87], 1.0
        v_fma_f64 v[86:87], v[86:87], v[88:89], v[86:87]
        v_div_scale_f64 v[90:91], vcc_lo, v[68:69], v[70:71], v[68:69]
        v_mul_f64 v[92:93], v[90:91], v[86:87]
        v_fma_f64 v[94:95], -v[84:85], v[92:93], v[90:91]
        v_fma_f64 v[92:93], v[94:95], v[86:87], v[92:93]
        v_fma_f64 v[94:95], -v[84:85], v[92:93], v[90:91]
        s_wait_alu 0xfffd
        v_div_fmas_f64 v[94:95], v[94:95], v[86:87], v[92:93]
        v_div_fixup_f64 v[72:73], v[94:95], v[70:71], v[68:69]
        v_mul_f64 v[74:75], v[72:73], v[72:73]
        v_mov_b32 v76, 0x590b2164
        v_mov_b32 v77, 0x3fa642c8
        v_mul_f64 v[76:77], v[76:77], v[74:75]
        v_mov_b32 v78, 0x18618618
        v_mov_b32 v79, 0x3fa86186
        v_add_f64 v[76:77], v[78:79], v[76:77]
        v_mul_f64 v[76:77], v[76:77], v[74:75]
        v_mov_b32 v78, 0xbca1af28
        v_mov_b32 v79, 0x3faaf286
        v_add_f64 v[76:77], v[78:79], v[76:77]
        v_mul_f64 v[76:77], v[76:77], v[74:75]
        v_mov_b32 v78, 0x1e1e1e1e
        v_mov_b32 v79, 0x3fae1e1e
        v_add_f64 v[76:77], v[78:79], v[76:77]
        v_mul_f64 v[76:77], v[76:77], v[74:75]
        v_mov_b32 v78, 0x11111111
        v_mov_b32 v79, 0x3fb11111
        v_add_f64 v[76:77], v[78:79], v[76:77]
        v_mul_f64 v[76:77], v[76:77], v[74:75]
        v_mov_b32 v78, 0x13b13b14
        v_mov_b32 v79, 0x3fb3b13b
        v_add_f64 v[76:77], v[78:79], v[76:77]
        v_mul_f64 v[76:77], v[76:77], v[74:75]
        v_mov_b32 v78, 0x745d1746
        v_mov_b32 v79, 0x3fb745d1
        v_add_f64 v[76:77], v[78:79], v[76:77]
        v_mul_f64 v[76:77], v[76:77], v[74:75]
        v_mov_b32 v78, 0x1c71c71c
        v_mov_b32 v79, 0x3fbc71c7
        v_add_f64 v[76:77], v[78:79], v[76:77]
        v_mul_f64 v[76:77], v[76:77], v[74:75]
        v_mov_b32 v78, 0x92492492
        v_mov_b32 v79, 0x3fc24924
        v_add_f64 v[76:77], v[78:79], v[76:77]
        v_mul_f64 v[76:77], v[76:77], v[74:75]
        v_mov_b32 v78, 0x9999999a
        v_mov_b32 v79, 0x3fc99999
        v_add_f64 v[76:77], v[78:79], v[76:77]
        v_mul_f64 v[76:77], v[76:77], v[74:75]
        v_mov_b32 v78, 0x55555555
        v_mov_b32 v79, 0x3fd55555
        v_add_f64 v[76:77], v[78:79], v[76:77]
        v_mul_f64 v[76:77], v[76:77], v[74:75]
        v_mov_b32 v78, 0x00000000
        v_mov_b32 v79, 0x3ff00000
        v_add_f64 v[76:77], v[78:79], v[76:77]
        v_add_f64 v[72:73], v[72:73], v[72:73]
        v_mul_f64 v[76:77], v[72:73], v[76:77]
        // ln u = e * LN2_HI + (e * LN2_LO + ln m)
        v_cvt_f64_i32 v[68:69], v80
        v_mov_b32 v78, 0x35793c76
        v_mov_b32 v79, 0x3dea39ef
        v_mul_f64 v[70:71], v[68:69], v[78:79]
        v_add_f64 v[70:71], v[70:71], v[76:77]
        v_mov_b32 v78, 0xfee00000
        v_mov_b32 v79, 0x3fe62e42
        v_mul_f64 v[74:75], v[68:69], v[78:79]
        v_add_f64 v[82:83], v[74:75], v[70:71]
        v_cvt_f32_f64 v34, v[82:83]
        // +inf answers itself
        v_cmp_eq_f32_e64 s40, 0x7f800000, v34
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v34, v34, v34, s40
        v_add_f32 v34, 0x3a83126f, v34
        v_cvt_f64_f32 v[64:65], v35
        // tenta-exp: NaN, above the overflow and below the underflow bound
        v_cmp_u_f64_e64 s40, v[64:65], v[64:65]
        v_mov_b32 v68, 0xfefa39ef
        v_mov_b32 v69, 0x40862e42
        v_cmp_lt_f64_e64 s41, v[68:69], v[64:65]
        v_mov_b32 v68, 0xd52d3052
        v_mov_b32 v69, 0xc0874910
        v_cmp_gt_f64_e64 s42, v[68:69], v[64:65]
        // k = floor(x * INV_LN2 + 0.5)
        v_mov_b32 v68, 0x652b82fe
        v_mov_b32 v69, 0x3ff71547
        v_mul_f64 v[70:71], v[68:69], v[64:65]
        v_add_f64 v[70:71], 0.5, v[70:71]
        v_floor_f64 v[70:71], v[70:71]
        v_cvt_i32_f64 v80, v[70:71]
        // r = (x - k * LN2_HI) - k * LN2_LO
        v_mov_b32 v68, 0xfee00000
        v_mov_b32 v69, 0x3fe62e42
        v_mul_f64 v[72:73], v[68:69], v[70:71]
        v_add_f64 v[72:73], v[64:65], -v[72:73]
        v_mov_b32 v68, 0x35793c76
        v_mov_b32 v69, 0x3dea39ef
        v_mul_f64 v[74:75], v[68:69], v[70:71]
        v_add_f64 v[72:73], v[72:73], -v[74:75]
        // Horner from c13 down: p = c13, then p = p * r + c
        v_mov_b32 v66, 0x13a86d09
        v_mov_b32 v67, 0x3de61246
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0xeff8d898
        v_mov_b32 v69, 0x3e21eed8
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x67f544e4
        v_mov_b32 v69, 0x3e5ae645
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0xb7789f5c
        v_mov_b32 v69, 0x3e927e4f
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0xa556c734
        v_mov_b32 v69, 0x3ec71de3
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x1a01a01a
        v_mov_b32 v69, 0x3efa01a0
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x1a01a01a
        v_mov_b32 v69, 0x3f2a01a0
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x16c16c17
        v_mov_b32 v69, 0x3f56c16c
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x11111111
        v_mov_b32 v69, 0x3f811111
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x55555555
        v_mov_b32 v69, 0x3fa55555
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x55555555
        v_mov_b32 v69, 0x3fc55555
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x00000000
        v_mov_b32 v69, 0x3fe00000
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x00000000
        v_mov_b32 v69, 0x3ff00000
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x00000000
        v_mov_b32 v69, 0x3ff00000
        v_add_f64 v[66:67], v[68:69], v[66:67]
        // the scaling: (p * 2^a) * 2^b, (a, b) the reference's three branches
        v_mov_b32 v74, v80
        v_mov_b32 v75, 0
        v_mov_b32 v81, 0x3ff
        v_add_nc_u32 v78, 0xfffffc01, v80
        v_cmp_lt_i32 vcc_lo, 0x3ff, v80
        s_wait_alu 0xfffd
        v_cndmask_b32 v74, v74, v81, vcc_lo
        v_cndmask_b32 v75, v75, v78, vcc_lo
        v_mov_b32 v81, 0xfffffc18
        v_add_nc_u32 v78, 0x3e8, v80
        v_cmp_gt_i32 vcc_lo, 0xfffffc03, v80
        s_wait_alu 0xfffd
        v_cndmask_b32 v74, v74, v78, vcc_lo
        v_cndmask_b32 v75, v75, v81, vcc_lo
        v_add_nc_u32 v74, 0x3ff, v74
        v_lshlrev_b32 v77, 20, v74
        v_mov_b32 v76, 0
        v_add_nc_u32 v75, 0x3ff, v75
        v_lshlrev_b32 v79, 20, v75
        v_mov_b32 v78, 0
        v_mul_f64 v[66:67], v[66:67], v[76:77]
        v_mul_f64 v[66:67], v[66:67], v[78:79]
        // below the underflow bound +0, above the overflow bound +inf, NaN itself
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v66, v66, 0, s42
        v_cndmask_b32_e64 v67, v67, 0, s42
        v_cndmask_b32_e64 v66, v66, 0, s41
        v_mov_b32 v81, 0x7ff00000
        v_cndmask_b32_e64 v67, v67, v81, s41
        v_cndmask_b32_e64 v66, v66, v64, s40
        v_cndmask_b32_e64 v67, v67, v65, s40
        v_cvt_f32_f64 v35, v[66:67]
        v_add_f32 v35, 1.0, v35
        // ln of an argument at least one: u = m * 2^e, m in [sqrt2/2, sqrt2)
        v_cvt_f64_f32 v[64:65], v35
        v_bfe_u32 v80, v65, 20, 11
        v_add_nc_u32 v80, 0xfffffc01, v80
        v_mov_b32 v66, v64
        v_and_b32 v67, 0x000fffff, v65
        v_or_b32 v67, 0x3ff00000, v67
        v_mov_b32 v78, 0x667f3bcd
        v_mov_b32 v79, 0x3ff6a09e
        v_cmp_lt_f64_e64 s40, v[78:79], v[66:67]
        v_mul_f64 v[68:69], 0.5, v[66:67]
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v66, v66, v68, s40
        v_cndmask_b32_e64 v67, v67, v69, s40
        v_add_nc_u32 v81, 1, v80
        v_cndmask_b32_e64 v80, v80, v81, s40
        // s = (m - 1) / (m + 1); ln m = (2 s) * P(s * s)
        v_add_f64 v[68:69], -1.0, v[66:67]
        v_add_f64 v[70:71], 1.0, v[66:67]
        v_div_scale_f64 v[84:85], null, v[70:71], v[70:71], v[68:69]
        v_rcp_f64 v[86:87], v[84:85]
        s_nop 3
        v_fma_f64 v[88:89], -v[84:85], v[86:87], 1.0
        v_fma_f64 v[86:87], v[86:87], v[88:89], v[86:87]
        v_fma_f64 v[88:89], -v[84:85], v[86:87], 1.0
        v_fma_f64 v[86:87], v[86:87], v[88:89], v[86:87]
        v_div_scale_f64 v[90:91], vcc_lo, v[68:69], v[70:71], v[68:69]
        v_mul_f64 v[92:93], v[90:91], v[86:87]
        v_fma_f64 v[94:95], -v[84:85], v[92:93], v[90:91]
        v_fma_f64 v[92:93], v[94:95], v[86:87], v[92:93]
        v_fma_f64 v[94:95], -v[84:85], v[92:93], v[90:91]
        s_wait_alu 0xfffd
        v_div_fmas_f64 v[94:95], v[94:95], v[86:87], v[92:93]
        v_div_fixup_f64 v[72:73], v[94:95], v[70:71], v[68:69]
        v_mul_f64 v[74:75], v[72:73], v[72:73]
        v_mov_b32 v76, 0x590b2164
        v_mov_b32 v77, 0x3fa642c8
        v_mul_f64 v[76:77], v[76:77], v[74:75]
        v_mov_b32 v78, 0x18618618
        v_mov_b32 v79, 0x3fa86186
        v_add_f64 v[76:77], v[78:79], v[76:77]
        v_mul_f64 v[76:77], v[76:77], v[74:75]
        v_mov_b32 v78, 0xbca1af28
        v_mov_b32 v79, 0x3faaf286
        v_add_f64 v[76:77], v[78:79], v[76:77]
        v_mul_f64 v[76:77], v[76:77], v[74:75]
        v_mov_b32 v78, 0x1e1e1e1e
        v_mov_b32 v79, 0x3fae1e1e
        v_add_f64 v[76:77], v[78:79], v[76:77]
        v_mul_f64 v[76:77], v[76:77], v[74:75]
        v_mov_b32 v78, 0x11111111
        v_mov_b32 v79, 0x3fb11111
        v_add_f64 v[76:77], v[78:79], v[76:77]
        v_mul_f64 v[76:77], v[76:77], v[74:75]
        v_mov_b32 v78, 0x13b13b14
        v_mov_b32 v79, 0x3fb3b13b
        v_add_f64 v[76:77], v[78:79], v[76:77]
        v_mul_f64 v[76:77], v[76:77], v[74:75]
        v_mov_b32 v78, 0x745d1746
        v_mov_b32 v79, 0x3fb745d1
        v_add_f64 v[76:77], v[78:79], v[76:77]
        v_mul_f64 v[76:77], v[76:77], v[74:75]
        v_mov_b32 v78, 0x1c71c71c
        v_mov_b32 v79, 0x3fbc71c7
        v_add_f64 v[76:77], v[78:79], v[76:77]
        v_mul_f64 v[76:77], v[76:77], v[74:75]
        v_mov_b32 v78, 0x92492492
        v_mov_b32 v79, 0x3fc24924
        v_add_f64 v[76:77], v[78:79], v[76:77]
        v_mul_f64 v[76:77], v[76:77], v[74:75]
        v_mov_b32 v78, 0x9999999a
        v_mov_b32 v79, 0x3fc99999
        v_add_f64 v[76:77], v[78:79], v[76:77]
        v_mul_f64 v[76:77], v[76:77], v[74:75]
        v_mov_b32 v78, 0x55555555
        v_mov_b32 v79, 0x3fd55555
        v_add_f64 v[76:77], v[78:79], v[76:77]
        v_mul_f64 v[76:77], v[76:77], v[74:75]
        v_mov_b32 v78, 0x00000000
        v_mov_b32 v79, 0x3ff00000
        v_add_f64 v[76:77], v[78:79], v[76:77]
        v_add_f64 v[72:73], v[72:73], v[72:73]
        v_mul_f64 v[76:77], v[72:73], v[76:77]
        // ln u = e * LN2_HI + (e * LN2_LO + ln m)
        v_cvt_f64_i32 v[68:69], v80
        v_mov_b32 v78, 0x35793c76
        v_mov_b32 v79, 0x3dea39ef
        v_mul_f64 v[70:71], v[68:69], v[78:79]
        v_add_f64 v[70:71], v[70:71], v[76:77]
        v_mov_b32 v78, 0xfee00000
        v_mov_b32 v79, 0x3fe62e42
        v_mul_f64 v[74:75], v[68:69], v[78:79]
        v_add_f64 v[82:83], v[74:75], v[70:71]
        v_cvt_f32_f64 v35, v[82:83]
        // +inf answers itself
        v_cmp_eq_f32_e64 s40, 0x7f800000, v35
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v35, v35, v35, s40
        v_add_f32 v35, 0x3a83126f, v35
        v_cvt_f64_f32 v[64:65], v36
        // tenta-exp: NaN, above the overflow and below the underflow bound
        v_cmp_u_f64_e64 s40, v[64:65], v[64:65]
        v_mov_b32 v68, 0xfefa39ef
        v_mov_b32 v69, 0x40862e42
        v_cmp_lt_f64_e64 s41, v[68:69], v[64:65]
        v_mov_b32 v68, 0xd52d3052
        v_mov_b32 v69, 0xc0874910
        v_cmp_gt_f64_e64 s42, v[68:69], v[64:65]
        // k = floor(x * INV_LN2 + 0.5)
        v_mov_b32 v68, 0x652b82fe
        v_mov_b32 v69, 0x3ff71547
        v_mul_f64 v[70:71], v[68:69], v[64:65]
        v_add_f64 v[70:71], 0.5, v[70:71]
        v_floor_f64 v[70:71], v[70:71]
        v_cvt_i32_f64 v80, v[70:71]
        // r = (x - k * LN2_HI) - k * LN2_LO
        v_mov_b32 v68, 0xfee00000
        v_mov_b32 v69, 0x3fe62e42
        v_mul_f64 v[72:73], v[68:69], v[70:71]
        v_add_f64 v[72:73], v[64:65], -v[72:73]
        v_mov_b32 v68, 0x35793c76
        v_mov_b32 v69, 0x3dea39ef
        v_mul_f64 v[74:75], v[68:69], v[70:71]
        v_add_f64 v[72:73], v[72:73], -v[74:75]
        // Horner from c13 down: p = c13, then p = p * r + c
        v_mov_b32 v66, 0x13a86d09
        v_mov_b32 v67, 0x3de61246
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0xeff8d898
        v_mov_b32 v69, 0x3e21eed8
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x67f544e4
        v_mov_b32 v69, 0x3e5ae645
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0xb7789f5c
        v_mov_b32 v69, 0x3e927e4f
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0xa556c734
        v_mov_b32 v69, 0x3ec71de3
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x1a01a01a
        v_mov_b32 v69, 0x3efa01a0
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x1a01a01a
        v_mov_b32 v69, 0x3f2a01a0
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x16c16c17
        v_mov_b32 v69, 0x3f56c16c
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x11111111
        v_mov_b32 v69, 0x3f811111
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x55555555
        v_mov_b32 v69, 0x3fa55555
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x55555555
        v_mov_b32 v69, 0x3fc55555
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x00000000
        v_mov_b32 v69, 0x3fe00000
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x00000000
        v_mov_b32 v69, 0x3ff00000
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x00000000
        v_mov_b32 v69, 0x3ff00000
        v_add_f64 v[66:67], v[68:69], v[66:67]
        // the scaling: (p * 2^a) * 2^b, (a, b) the reference's three branches
        v_mov_b32 v74, v80
        v_mov_b32 v75, 0
        v_mov_b32 v81, 0x3ff
        v_add_nc_u32 v78, 0xfffffc01, v80
        v_cmp_lt_i32 vcc_lo, 0x3ff, v80
        s_wait_alu 0xfffd
        v_cndmask_b32 v74, v74, v81, vcc_lo
        v_cndmask_b32 v75, v75, v78, vcc_lo
        v_mov_b32 v81, 0xfffffc18
        v_add_nc_u32 v78, 0x3e8, v80
        v_cmp_gt_i32 vcc_lo, 0xfffffc03, v80
        s_wait_alu 0xfffd
        v_cndmask_b32 v74, v74, v78, vcc_lo
        v_cndmask_b32 v75, v75, v81, vcc_lo
        v_add_nc_u32 v74, 0x3ff, v74
        v_lshlrev_b32 v77, 20, v74
        v_mov_b32 v76, 0
        v_add_nc_u32 v75, 0x3ff, v75
        v_lshlrev_b32 v79, 20, v75
        v_mov_b32 v78, 0
        v_mul_f64 v[66:67], v[66:67], v[76:77]
        v_mul_f64 v[66:67], v[66:67], v[78:79]
        // below the underflow bound +0, above the overflow bound +inf, NaN itself
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v66, v66, 0, s42
        v_cndmask_b32_e64 v67, v67, 0, s42
        v_cndmask_b32_e64 v66, v66, 0, s41
        v_mov_b32 v81, 0x7ff00000
        v_cndmask_b32_e64 v67, v67, v81, s41
        v_cndmask_b32_e64 v66, v66, v64, s40
        v_cndmask_b32_e64 v67, v67, v65, s40
        v_cvt_f32_f64 v36, v[66:67]
        v_add_f32 v36, 1.0, v36
        // ln of an argument at least one: u = m * 2^e, m in [sqrt2/2, sqrt2)
        v_cvt_f64_f32 v[64:65], v36
        v_bfe_u32 v80, v65, 20, 11
        v_add_nc_u32 v80, 0xfffffc01, v80
        v_mov_b32 v66, v64
        v_and_b32 v67, 0x000fffff, v65
        v_or_b32 v67, 0x3ff00000, v67
        v_mov_b32 v78, 0x667f3bcd
        v_mov_b32 v79, 0x3ff6a09e
        v_cmp_lt_f64_e64 s40, v[78:79], v[66:67]
        v_mul_f64 v[68:69], 0.5, v[66:67]
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v66, v66, v68, s40
        v_cndmask_b32_e64 v67, v67, v69, s40
        v_add_nc_u32 v81, 1, v80
        v_cndmask_b32_e64 v80, v80, v81, s40
        // s = (m - 1) / (m + 1); ln m = (2 s) * P(s * s)
        v_add_f64 v[68:69], -1.0, v[66:67]
        v_add_f64 v[70:71], 1.0, v[66:67]
        v_div_scale_f64 v[84:85], null, v[70:71], v[70:71], v[68:69]
        v_rcp_f64 v[86:87], v[84:85]
        s_nop 3
        v_fma_f64 v[88:89], -v[84:85], v[86:87], 1.0
        v_fma_f64 v[86:87], v[86:87], v[88:89], v[86:87]
        v_fma_f64 v[88:89], -v[84:85], v[86:87], 1.0
        v_fma_f64 v[86:87], v[86:87], v[88:89], v[86:87]
        v_div_scale_f64 v[90:91], vcc_lo, v[68:69], v[70:71], v[68:69]
        v_mul_f64 v[92:93], v[90:91], v[86:87]
        v_fma_f64 v[94:95], -v[84:85], v[92:93], v[90:91]
        v_fma_f64 v[92:93], v[94:95], v[86:87], v[92:93]
        v_fma_f64 v[94:95], -v[84:85], v[92:93], v[90:91]
        s_wait_alu 0xfffd
        v_div_fmas_f64 v[94:95], v[94:95], v[86:87], v[92:93]
        v_div_fixup_f64 v[72:73], v[94:95], v[70:71], v[68:69]
        v_mul_f64 v[74:75], v[72:73], v[72:73]
        v_mov_b32 v76, 0x590b2164
        v_mov_b32 v77, 0x3fa642c8
        v_mul_f64 v[76:77], v[76:77], v[74:75]
        v_mov_b32 v78, 0x18618618
        v_mov_b32 v79, 0x3fa86186
        v_add_f64 v[76:77], v[78:79], v[76:77]
        v_mul_f64 v[76:77], v[76:77], v[74:75]
        v_mov_b32 v78, 0xbca1af28
        v_mov_b32 v79, 0x3faaf286
        v_add_f64 v[76:77], v[78:79], v[76:77]
        v_mul_f64 v[76:77], v[76:77], v[74:75]
        v_mov_b32 v78, 0x1e1e1e1e
        v_mov_b32 v79, 0x3fae1e1e
        v_add_f64 v[76:77], v[78:79], v[76:77]
        v_mul_f64 v[76:77], v[76:77], v[74:75]
        v_mov_b32 v78, 0x11111111
        v_mov_b32 v79, 0x3fb11111
        v_add_f64 v[76:77], v[78:79], v[76:77]
        v_mul_f64 v[76:77], v[76:77], v[74:75]
        v_mov_b32 v78, 0x13b13b14
        v_mov_b32 v79, 0x3fb3b13b
        v_add_f64 v[76:77], v[78:79], v[76:77]
        v_mul_f64 v[76:77], v[76:77], v[74:75]
        v_mov_b32 v78, 0x745d1746
        v_mov_b32 v79, 0x3fb745d1
        v_add_f64 v[76:77], v[78:79], v[76:77]
        v_mul_f64 v[76:77], v[76:77], v[74:75]
        v_mov_b32 v78, 0x1c71c71c
        v_mov_b32 v79, 0x3fbc71c7
        v_add_f64 v[76:77], v[78:79], v[76:77]
        v_mul_f64 v[76:77], v[76:77], v[74:75]
        v_mov_b32 v78, 0x92492492
        v_mov_b32 v79, 0x3fc24924
        v_add_f64 v[76:77], v[78:79], v[76:77]
        v_mul_f64 v[76:77], v[76:77], v[74:75]
        v_mov_b32 v78, 0x9999999a
        v_mov_b32 v79, 0x3fc99999
        v_add_f64 v[76:77], v[78:79], v[76:77]
        v_mul_f64 v[76:77], v[76:77], v[74:75]
        v_mov_b32 v78, 0x55555555
        v_mov_b32 v79, 0x3fd55555
        v_add_f64 v[76:77], v[78:79], v[76:77]
        v_mul_f64 v[76:77], v[76:77], v[74:75]
        v_mov_b32 v78, 0x00000000
        v_mov_b32 v79, 0x3ff00000
        v_add_f64 v[76:77], v[78:79], v[76:77]
        v_add_f64 v[72:73], v[72:73], v[72:73]
        v_mul_f64 v[76:77], v[72:73], v[76:77]
        // ln u = e * LN2_HI + (e * LN2_LO + ln m)
        v_cvt_f64_i32 v[68:69], v80
        v_mov_b32 v78, 0x35793c76
        v_mov_b32 v79, 0x3dea39ef
        v_mul_f64 v[70:71], v[68:69], v[78:79]
        v_add_f64 v[70:71], v[70:71], v[76:77]
        v_mov_b32 v78, 0xfee00000
        v_mov_b32 v79, 0x3fe62e42
        v_mul_f64 v[74:75], v[68:69], v[78:79]
        v_add_f64 v[82:83], v[74:75], v[70:71]
        v_cvt_f32_f64 v36, v[82:83]
        // +inf answers itself
        v_cmp_eq_f32_e64 s40, 0x7f800000, v36
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v36, v36, v36, s40
        v_add_f32 v36, 0x3a83126f, v36
        v_cvt_f64_f32 v[64:65], v37
        // tenta-exp: NaN, above the overflow and below the underflow bound
        v_cmp_u_f64_e64 s40, v[64:65], v[64:65]
        v_mov_b32 v68, 0xfefa39ef
        v_mov_b32 v69, 0x40862e42
        v_cmp_lt_f64_e64 s41, v[68:69], v[64:65]
        v_mov_b32 v68, 0xd52d3052
        v_mov_b32 v69, 0xc0874910
        v_cmp_gt_f64_e64 s42, v[68:69], v[64:65]
        // k = floor(x * INV_LN2 + 0.5)
        v_mov_b32 v68, 0x652b82fe
        v_mov_b32 v69, 0x3ff71547
        v_mul_f64 v[70:71], v[68:69], v[64:65]
        v_add_f64 v[70:71], 0.5, v[70:71]
        v_floor_f64 v[70:71], v[70:71]
        v_cvt_i32_f64 v80, v[70:71]
        // r = (x - k * LN2_HI) - k * LN2_LO
        v_mov_b32 v68, 0xfee00000
        v_mov_b32 v69, 0x3fe62e42
        v_mul_f64 v[72:73], v[68:69], v[70:71]
        v_add_f64 v[72:73], v[64:65], -v[72:73]
        v_mov_b32 v68, 0x35793c76
        v_mov_b32 v69, 0x3dea39ef
        v_mul_f64 v[74:75], v[68:69], v[70:71]
        v_add_f64 v[72:73], v[72:73], -v[74:75]
        // Horner from c13 down: p = c13, then p = p * r + c
        v_mov_b32 v66, 0x13a86d09
        v_mov_b32 v67, 0x3de61246
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0xeff8d898
        v_mov_b32 v69, 0x3e21eed8
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x67f544e4
        v_mov_b32 v69, 0x3e5ae645
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0xb7789f5c
        v_mov_b32 v69, 0x3e927e4f
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0xa556c734
        v_mov_b32 v69, 0x3ec71de3
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x1a01a01a
        v_mov_b32 v69, 0x3efa01a0
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x1a01a01a
        v_mov_b32 v69, 0x3f2a01a0
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x16c16c17
        v_mov_b32 v69, 0x3f56c16c
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x11111111
        v_mov_b32 v69, 0x3f811111
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x55555555
        v_mov_b32 v69, 0x3fa55555
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x55555555
        v_mov_b32 v69, 0x3fc55555
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x00000000
        v_mov_b32 v69, 0x3fe00000
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x00000000
        v_mov_b32 v69, 0x3ff00000
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x00000000
        v_mov_b32 v69, 0x3ff00000
        v_add_f64 v[66:67], v[68:69], v[66:67]
        // the scaling: (p * 2^a) * 2^b, (a, b) the reference's three branches
        v_mov_b32 v74, v80
        v_mov_b32 v75, 0
        v_mov_b32 v81, 0x3ff
        v_add_nc_u32 v78, 0xfffffc01, v80
        v_cmp_lt_i32 vcc_lo, 0x3ff, v80
        s_wait_alu 0xfffd
        v_cndmask_b32 v74, v74, v81, vcc_lo
        v_cndmask_b32 v75, v75, v78, vcc_lo
        v_mov_b32 v81, 0xfffffc18
        v_add_nc_u32 v78, 0x3e8, v80
        v_cmp_gt_i32 vcc_lo, 0xfffffc03, v80
        s_wait_alu 0xfffd
        v_cndmask_b32 v74, v74, v78, vcc_lo
        v_cndmask_b32 v75, v75, v81, vcc_lo
        v_add_nc_u32 v74, 0x3ff, v74
        v_lshlrev_b32 v77, 20, v74
        v_mov_b32 v76, 0
        v_add_nc_u32 v75, 0x3ff, v75
        v_lshlrev_b32 v79, 20, v75
        v_mov_b32 v78, 0
        v_mul_f64 v[66:67], v[66:67], v[76:77]
        v_mul_f64 v[66:67], v[66:67], v[78:79]
        // below the underflow bound +0, above the overflow bound +inf, NaN itself
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v66, v66, 0, s42
        v_cndmask_b32_e64 v67, v67, 0, s42
        v_cndmask_b32_e64 v66, v66, 0, s41
        v_mov_b32 v81, 0x7ff00000
        v_cndmask_b32_e64 v67, v67, v81, s41
        v_cndmask_b32_e64 v66, v66, v64, s40
        v_cndmask_b32_e64 v67, v67, v65, s40
        v_cvt_f32_f64 v37, v[66:67]
        v_add_f32 v37, 1.0, v37
        // ln of an argument at least one: u = m * 2^e, m in [sqrt2/2, sqrt2)
        v_cvt_f64_f32 v[64:65], v37
        v_bfe_u32 v80, v65, 20, 11
        v_add_nc_u32 v80, 0xfffffc01, v80
        v_mov_b32 v66, v64
        v_and_b32 v67, 0x000fffff, v65
        v_or_b32 v67, 0x3ff00000, v67
        v_mov_b32 v78, 0x667f3bcd
        v_mov_b32 v79, 0x3ff6a09e
        v_cmp_lt_f64_e64 s40, v[78:79], v[66:67]
        v_mul_f64 v[68:69], 0.5, v[66:67]
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v66, v66, v68, s40
        v_cndmask_b32_e64 v67, v67, v69, s40
        v_add_nc_u32 v81, 1, v80
        v_cndmask_b32_e64 v80, v80, v81, s40
        // s = (m - 1) / (m + 1); ln m = (2 s) * P(s * s)
        v_add_f64 v[68:69], -1.0, v[66:67]
        v_add_f64 v[70:71], 1.0, v[66:67]
        v_div_scale_f64 v[84:85], null, v[70:71], v[70:71], v[68:69]
        v_rcp_f64 v[86:87], v[84:85]
        s_nop 3
        v_fma_f64 v[88:89], -v[84:85], v[86:87], 1.0
        v_fma_f64 v[86:87], v[86:87], v[88:89], v[86:87]
        v_fma_f64 v[88:89], -v[84:85], v[86:87], 1.0
        v_fma_f64 v[86:87], v[86:87], v[88:89], v[86:87]
        v_div_scale_f64 v[90:91], vcc_lo, v[68:69], v[70:71], v[68:69]
        v_mul_f64 v[92:93], v[90:91], v[86:87]
        v_fma_f64 v[94:95], -v[84:85], v[92:93], v[90:91]
        v_fma_f64 v[92:93], v[94:95], v[86:87], v[92:93]
        v_fma_f64 v[94:95], -v[84:85], v[92:93], v[90:91]
        s_wait_alu 0xfffd
        v_div_fmas_f64 v[94:95], v[94:95], v[86:87], v[92:93]
        v_div_fixup_f64 v[72:73], v[94:95], v[70:71], v[68:69]
        v_mul_f64 v[74:75], v[72:73], v[72:73]
        v_mov_b32 v76, 0x590b2164
        v_mov_b32 v77, 0x3fa642c8
        v_mul_f64 v[76:77], v[76:77], v[74:75]
        v_mov_b32 v78, 0x18618618
        v_mov_b32 v79, 0x3fa86186
        v_add_f64 v[76:77], v[78:79], v[76:77]
        v_mul_f64 v[76:77], v[76:77], v[74:75]
        v_mov_b32 v78, 0xbca1af28
        v_mov_b32 v79, 0x3faaf286
        v_add_f64 v[76:77], v[78:79], v[76:77]
        v_mul_f64 v[76:77], v[76:77], v[74:75]
        v_mov_b32 v78, 0x1e1e1e1e
        v_mov_b32 v79, 0x3fae1e1e
        v_add_f64 v[76:77], v[78:79], v[76:77]
        v_mul_f64 v[76:77], v[76:77], v[74:75]
        v_mov_b32 v78, 0x11111111
        v_mov_b32 v79, 0x3fb11111
        v_add_f64 v[76:77], v[78:79], v[76:77]
        v_mul_f64 v[76:77], v[76:77], v[74:75]
        v_mov_b32 v78, 0x13b13b14
        v_mov_b32 v79, 0x3fb3b13b
        v_add_f64 v[76:77], v[78:79], v[76:77]
        v_mul_f64 v[76:77], v[76:77], v[74:75]
        v_mov_b32 v78, 0x745d1746
        v_mov_b32 v79, 0x3fb745d1
        v_add_f64 v[76:77], v[78:79], v[76:77]
        v_mul_f64 v[76:77], v[76:77], v[74:75]
        v_mov_b32 v78, 0x1c71c71c
        v_mov_b32 v79, 0x3fbc71c7
        v_add_f64 v[76:77], v[78:79], v[76:77]
        v_mul_f64 v[76:77], v[76:77], v[74:75]
        v_mov_b32 v78, 0x92492492
        v_mov_b32 v79, 0x3fc24924
        v_add_f64 v[76:77], v[78:79], v[76:77]
        v_mul_f64 v[76:77], v[76:77], v[74:75]
        v_mov_b32 v78, 0x9999999a
        v_mov_b32 v79, 0x3fc99999
        v_add_f64 v[76:77], v[78:79], v[76:77]
        v_mul_f64 v[76:77], v[76:77], v[74:75]
        v_mov_b32 v78, 0x55555555
        v_mov_b32 v79, 0x3fd55555
        v_add_f64 v[76:77], v[78:79], v[76:77]
        v_mul_f64 v[76:77], v[76:77], v[74:75]
        v_mov_b32 v78, 0x00000000
        v_mov_b32 v79, 0x3ff00000
        v_add_f64 v[76:77], v[78:79], v[76:77]
        v_add_f64 v[72:73], v[72:73], v[72:73]
        v_mul_f64 v[76:77], v[72:73], v[76:77]
        // ln u = e * LN2_HI + (e * LN2_LO + ln m)
        v_cvt_f64_i32 v[68:69], v80
        v_mov_b32 v78, 0x35793c76
        v_mov_b32 v79, 0x3dea39ef
        v_mul_f64 v[70:71], v[68:69], v[78:79]
        v_add_f64 v[70:71], v[70:71], v[76:77]
        v_mov_b32 v78, 0xfee00000
        v_mov_b32 v79, 0x3fe62e42
        v_mul_f64 v[74:75], v[68:69], v[78:79]
        v_add_f64 v[82:83], v[74:75], v[70:71]
        v_cvt_f32_f64 v37, v[82:83]
        // +inf answers itself
        v_cmp_eq_f32_e64 s40, 0x7f800000, v37
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v37, v37, v37, s40
        v_add_f32 v37, 0x3a83126f, v37
        v_cvt_f64_f32 v[64:65], v38
        // tenta-exp: NaN, above the overflow and below the underflow bound
        v_cmp_u_f64_e64 s40, v[64:65], v[64:65]
        v_mov_b32 v68, 0xfefa39ef
        v_mov_b32 v69, 0x40862e42
        v_cmp_lt_f64_e64 s41, v[68:69], v[64:65]
        v_mov_b32 v68, 0xd52d3052
        v_mov_b32 v69, 0xc0874910
        v_cmp_gt_f64_e64 s42, v[68:69], v[64:65]
        // k = floor(x * INV_LN2 + 0.5)
        v_mov_b32 v68, 0x652b82fe
        v_mov_b32 v69, 0x3ff71547
        v_mul_f64 v[70:71], v[68:69], v[64:65]
        v_add_f64 v[70:71], 0.5, v[70:71]
        v_floor_f64 v[70:71], v[70:71]
        v_cvt_i32_f64 v80, v[70:71]
        // r = (x - k * LN2_HI) - k * LN2_LO
        v_mov_b32 v68, 0xfee00000
        v_mov_b32 v69, 0x3fe62e42
        v_mul_f64 v[72:73], v[68:69], v[70:71]
        v_add_f64 v[72:73], v[64:65], -v[72:73]
        v_mov_b32 v68, 0x35793c76
        v_mov_b32 v69, 0x3dea39ef
        v_mul_f64 v[74:75], v[68:69], v[70:71]
        v_add_f64 v[72:73], v[72:73], -v[74:75]
        // Horner from c13 down: p = c13, then p = p * r + c
        v_mov_b32 v66, 0x13a86d09
        v_mov_b32 v67, 0x3de61246
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0xeff8d898
        v_mov_b32 v69, 0x3e21eed8
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x67f544e4
        v_mov_b32 v69, 0x3e5ae645
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0xb7789f5c
        v_mov_b32 v69, 0x3e927e4f
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0xa556c734
        v_mov_b32 v69, 0x3ec71de3
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x1a01a01a
        v_mov_b32 v69, 0x3efa01a0
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x1a01a01a
        v_mov_b32 v69, 0x3f2a01a0
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x16c16c17
        v_mov_b32 v69, 0x3f56c16c
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x11111111
        v_mov_b32 v69, 0x3f811111
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x55555555
        v_mov_b32 v69, 0x3fa55555
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x55555555
        v_mov_b32 v69, 0x3fc55555
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x00000000
        v_mov_b32 v69, 0x3fe00000
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x00000000
        v_mov_b32 v69, 0x3ff00000
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x00000000
        v_mov_b32 v69, 0x3ff00000
        v_add_f64 v[66:67], v[68:69], v[66:67]
        // the scaling: (p * 2^a) * 2^b, (a, b) the reference's three branches
        v_mov_b32 v74, v80
        v_mov_b32 v75, 0
        v_mov_b32 v81, 0x3ff
        v_add_nc_u32 v78, 0xfffffc01, v80
        v_cmp_lt_i32 vcc_lo, 0x3ff, v80
        s_wait_alu 0xfffd
        v_cndmask_b32 v74, v74, v81, vcc_lo
        v_cndmask_b32 v75, v75, v78, vcc_lo
        v_mov_b32 v81, 0xfffffc18
        v_add_nc_u32 v78, 0x3e8, v80
        v_cmp_gt_i32 vcc_lo, 0xfffffc03, v80
        s_wait_alu 0xfffd
        v_cndmask_b32 v74, v74, v78, vcc_lo
        v_cndmask_b32 v75, v75, v81, vcc_lo
        v_add_nc_u32 v74, 0x3ff, v74
        v_lshlrev_b32 v77, 20, v74
        v_mov_b32 v76, 0
        v_add_nc_u32 v75, 0x3ff, v75
        v_lshlrev_b32 v79, 20, v75
        v_mov_b32 v78, 0
        v_mul_f64 v[66:67], v[66:67], v[76:77]
        v_mul_f64 v[66:67], v[66:67], v[78:79]
        // below the underflow bound +0, above the overflow bound +inf, NaN itself
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v66, v66, 0, s42
        v_cndmask_b32_e64 v67, v67, 0, s42
        v_cndmask_b32_e64 v66, v66, 0, s41
        v_mov_b32 v81, 0x7ff00000
        v_cndmask_b32_e64 v67, v67, v81, s41
        v_cndmask_b32_e64 v66, v66, v64, s40
        v_cndmask_b32_e64 v67, v67, v65, s40
        v_cvt_f32_f64 v38, v[66:67]
        v_add_f32 v38, 1.0, v38
        // ln of an argument at least one: u = m * 2^e, m in [sqrt2/2, sqrt2)
        v_cvt_f64_f32 v[64:65], v38
        v_bfe_u32 v80, v65, 20, 11
        v_add_nc_u32 v80, 0xfffffc01, v80
        v_mov_b32 v66, v64
        v_and_b32 v67, 0x000fffff, v65
        v_or_b32 v67, 0x3ff00000, v67
        v_mov_b32 v78, 0x667f3bcd
        v_mov_b32 v79, 0x3ff6a09e
        v_cmp_lt_f64_e64 s40, v[78:79], v[66:67]
        v_mul_f64 v[68:69], 0.5, v[66:67]
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v66, v66, v68, s40
        v_cndmask_b32_e64 v67, v67, v69, s40
        v_add_nc_u32 v81, 1, v80
        v_cndmask_b32_e64 v80, v80, v81, s40
        // s = (m - 1) / (m + 1); ln m = (2 s) * P(s * s)
        v_add_f64 v[68:69], -1.0, v[66:67]
        v_add_f64 v[70:71], 1.0, v[66:67]
        v_div_scale_f64 v[84:85], null, v[70:71], v[70:71], v[68:69]
        v_rcp_f64 v[86:87], v[84:85]
        s_nop 3
        v_fma_f64 v[88:89], -v[84:85], v[86:87], 1.0
        v_fma_f64 v[86:87], v[86:87], v[88:89], v[86:87]
        v_fma_f64 v[88:89], -v[84:85], v[86:87], 1.0
        v_fma_f64 v[86:87], v[86:87], v[88:89], v[86:87]
        v_div_scale_f64 v[90:91], vcc_lo, v[68:69], v[70:71], v[68:69]
        v_mul_f64 v[92:93], v[90:91], v[86:87]
        v_fma_f64 v[94:95], -v[84:85], v[92:93], v[90:91]
        v_fma_f64 v[92:93], v[94:95], v[86:87], v[92:93]
        v_fma_f64 v[94:95], -v[84:85], v[92:93], v[90:91]
        s_wait_alu 0xfffd
        v_div_fmas_f64 v[94:95], v[94:95], v[86:87], v[92:93]
        v_div_fixup_f64 v[72:73], v[94:95], v[70:71], v[68:69]
        v_mul_f64 v[74:75], v[72:73], v[72:73]
        v_mov_b32 v76, 0x590b2164
        v_mov_b32 v77, 0x3fa642c8
        v_mul_f64 v[76:77], v[76:77], v[74:75]
        v_mov_b32 v78, 0x18618618
        v_mov_b32 v79, 0x3fa86186
        v_add_f64 v[76:77], v[78:79], v[76:77]
        v_mul_f64 v[76:77], v[76:77], v[74:75]
        v_mov_b32 v78, 0xbca1af28
        v_mov_b32 v79, 0x3faaf286
        v_add_f64 v[76:77], v[78:79], v[76:77]
        v_mul_f64 v[76:77], v[76:77], v[74:75]
        v_mov_b32 v78, 0x1e1e1e1e
        v_mov_b32 v79, 0x3fae1e1e
        v_add_f64 v[76:77], v[78:79], v[76:77]
        v_mul_f64 v[76:77], v[76:77], v[74:75]
        v_mov_b32 v78, 0x11111111
        v_mov_b32 v79, 0x3fb11111
        v_add_f64 v[76:77], v[78:79], v[76:77]
        v_mul_f64 v[76:77], v[76:77], v[74:75]
        v_mov_b32 v78, 0x13b13b14
        v_mov_b32 v79, 0x3fb3b13b
        v_add_f64 v[76:77], v[78:79], v[76:77]
        v_mul_f64 v[76:77], v[76:77], v[74:75]
        v_mov_b32 v78, 0x745d1746
        v_mov_b32 v79, 0x3fb745d1
        v_add_f64 v[76:77], v[78:79], v[76:77]
        v_mul_f64 v[76:77], v[76:77], v[74:75]
        v_mov_b32 v78, 0x1c71c71c
        v_mov_b32 v79, 0x3fbc71c7
        v_add_f64 v[76:77], v[78:79], v[76:77]
        v_mul_f64 v[76:77], v[76:77], v[74:75]
        v_mov_b32 v78, 0x92492492
        v_mov_b32 v79, 0x3fc24924
        v_add_f64 v[76:77], v[78:79], v[76:77]
        v_mul_f64 v[76:77], v[76:77], v[74:75]
        v_mov_b32 v78, 0x9999999a
        v_mov_b32 v79, 0x3fc99999
        v_add_f64 v[76:77], v[78:79], v[76:77]
        v_mul_f64 v[76:77], v[76:77], v[74:75]
        v_mov_b32 v78, 0x55555555
        v_mov_b32 v79, 0x3fd55555
        v_add_f64 v[76:77], v[78:79], v[76:77]
        v_mul_f64 v[76:77], v[76:77], v[74:75]
        v_mov_b32 v78, 0x00000000
        v_mov_b32 v79, 0x3ff00000
        v_add_f64 v[76:77], v[78:79], v[76:77]
        v_add_f64 v[72:73], v[72:73], v[72:73]
        v_mul_f64 v[76:77], v[72:73], v[76:77]
        // ln u = e * LN2_HI + (e * LN2_LO + ln m)
        v_cvt_f64_i32 v[68:69], v80
        v_mov_b32 v78, 0x35793c76
        v_mov_b32 v79, 0x3dea39ef
        v_mul_f64 v[70:71], v[68:69], v[78:79]
        v_add_f64 v[70:71], v[70:71], v[76:77]
        v_mov_b32 v78, 0xfee00000
        v_mov_b32 v79, 0x3fe62e42
        v_mul_f64 v[74:75], v[68:69], v[78:79]
        v_add_f64 v[82:83], v[74:75], v[70:71]
        v_cvt_f32_f64 v38, v[82:83]
        // +inf answers itself
        v_cmp_eq_f32_e64 s40, 0x7f800000, v38
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v38, v38, v38, s40
        v_add_f32 v38, 0x3a83126f, v38
        v_cvt_f64_f32 v[64:65], v39
        // tenta-exp: NaN, above the overflow and below the underflow bound
        v_cmp_u_f64_e64 s40, v[64:65], v[64:65]
        v_mov_b32 v68, 0xfefa39ef
        v_mov_b32 v69, 0x40862e42
        v_cmp_lt_f64_e64 s41, v[68:69], v[64:65]
        v_mov_b32 v68, 0xd52d3052
        v_mov_b32 v69, 0xc0874910
        v_cmp_gt_f64_e64 s42, v[68:69], v[64:65]
        // k = floor(x * INV_LN2 + 0.5)
        v_mov_b32 v68, 0x652b82fe
        v_mov_b32 v69, 0x3ff71547
        v_mul_f64 v[70:71], v[68:69], v[64:65]
        v_add_f64 v[70:71], 0.5, v[70:71]
        v_floor_f64 v[70:71], v[70:71]
        v_cvt_i32_f64 v80, v[70:71]
        // r = (x - k * LN2_HI) - k * LN2_LO
        v_mov_b32 v68, 0xfee00000
        v_mov_b32 v69, 0x3fe62e42
        v_mul_f64 v[72:73], v[68:69], v[70:71]
        v_add_f64 v[72:73], v[64:65], -v[72:73]
        v_mov_b32 v68, 0x35793c76
        v_mov_b32 v69, 0x3dea39ef
        v_mul_f64 v[74:75], v[68:69], v[70:71]
        v_add_f64 v[72:73], v[72:73], -v[74:75]
        // Horner from c13 down: p = c13, then p = p * r + c
        v_mov_b32 v66, 0x13a86d09
        v_mov_b32 v67, 0x3de61246
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0xeff8d898
        v_mov_b32 v69, 0x3e21eed8
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x67f544e4
        v_mov_b32 v69, 0x3e5ae645
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0xb7789f5c
        v_mov_b32 v69, 0x3e927e4f
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0xa556c734
        v_mov_b32 v69, 0x3ec71de3
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x1a01a01a
        v_mov_b32 v69, 0x3efa01a0
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x1a01a01a
        v_mov_b32 v69, 0x3f2a01a0
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x16c16c17
        v_mov_b32 v69, 0x3f56c16c
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x11111111
        v_mov_b32 v69, 0x3f811111
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x55555555
        v_mov_b32 v69, 0x3fa55555
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x55555555
        v_mov_b32 v69, 0x3fc55555
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x00000000
        v_mov_b32 v69, 0x3fe00000
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x00000000
        v_mov_b32 v69, 0x3ff00000
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x00000000
        v_mov_b32 v69, 0x3ff00000
        v_add_f64 v[66:67], v[68:69], v[66:67]
        // the scaling: (p * 2^a) * 2^b, (a, b) the reference's three branches
        v_mov_b32 v74, v80
        v_mov_b32 v75, 0
        v_mov_b32 v81, 0x3ff
        v_add_nc_u32 v78, 0xfffffc01, v80
        v_cmp_lt_i32 vcc_lo, 0x3ff, v80
        s_wait_alu 0xfffd
        v_cndmask_b32 v74, v74, v81, vcc_lo
        v_cndmask_b32 v75, v75, v78, vcc_lo
        v_mov_b32 v81, 0xfffffc18
        v_add_nc_u32 v78, 0x3e8, v80
        v_cmp_gt_i32 vcc_lo, 0xfffffc03, v80
        s_wait_alu 0xfffd
        v_cndmask_b32 v74, v74, v78, vcc_lo
        v_cndmask_b32 v75, v75, v81, vcc_lo
        v_add_nc_u32 v74, 0x3ff, v74
        v_lshlrev_b32 v77, 20, v74
        v_mov_b32 v76, 0
        v_add_nc_u32 v75, 0x3ff, v75
        v_lshlrev_b32 v79, 20, v75
        v_mov_b32 v78, 0
        v_mul_f64 v[66:67], v[66:67], v[76:77]
        v_mul_f64 v[66:67], v[66:67], v[78:79]
        // below the underflow bound +0, above the overflow bound +inf, NaN itself
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v66, v66, 0, s42
        v_cndmask_b32_e64 v67, v67, 0, s42
        v_cndmask_b32_e64 v66, v66, 0, s41
        v_mov_b32 v81, 0x7ff00000
        v_cndmask_b32_e64 v67, v67, v81, s41
        v_cndmask_b32_e64 v66, v66, v64, s40
        v_cndmask_b32_e64 v67, v67, v65, s40
        v_cvt_f32_f64 v39, v[66:67]
        v_add_f32 v39, 1.0, v39
        // ln of an argument at least one: u = m * 2^e, m in [sqrt2/2, sqrt2)
        v_cvt_f64_f32 v[64:65], v39
        v_bfe_u32 v80, v65, 20, 11
        v_add_nc_u32 v80, 0xfffffc01, v80
        v_mov_b32 v66, v64
        v_and_b32 v67, 0x000fffff, v65
        v_or_b32 v67, 0x3ff00000, v67
        v_mov_b32 v78, 0x667f3bcd
        v_mov_b32 v79, 0x3ff6a09e
        v_cmp_lt_f64_e64 s40, v[78:79], v[66:67]
        v_mul_f64 v[68:69], 0.5, v[66:67]
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v66, v66, v68, s40
        v_cndmask_b32_e64 v67, v67, v69, s40
        v_add_nc_u32 v81, 1, v80
        v_cndmask_b32_e64 v80, v80, v81, s40
        // s = (m - 1) / (m + 1); ln m = (2 s) * P(s * s)
        v_add_f64 v[68:69], -1.0, v[66:67]
        v_add_f64 v[70:71], 1.0, v[66:67]
        v_div_scale_f64 v[84:85], null, v[70:71], v[70:71], v[68:69]
        v_rcp_f64 v[86:87], v[84:85]
        s_nop 3
        v_fma_f64 v[88:89], -v[84:85], v[86:87], 1.0
        v_fma_f64 v[86:87], v[86:87], v[88:89], v[86:87]
        v_fma_f64 v[88:89], -v[84:85], v[86:87], 1.0
        v_fma_f64 v[86:87], v[86:87], v[88:89], v[86:87]
        v_div_scale_f64 v[90:91], vcc_lo, v[68:69], v[70:71], v[68:69]
        v_mul_f64 v[92:93], v[90:91], v[86:87]
        v_fma_f64 v[94:95], -v[84:85], v[92:93], v[90:91]
        v_fma_f64 v[92:93], v[94:95], v[86:87], v[92:93]
        v_fma_f64 v[94:95], -v[84:85], v[92:93], v[90:91]
        s_wait_alu 0xfffd
        v_div_fmas_f64 v[94:95], v[94:95], v[86:87], v[92:93]
        v_div_fixup_f64 v[72:73], v[94:95], v[70:71], v[68:69]
        v_mul_f64 v[74:75], v[72:73], v[72:73]
        v_mov_b32 v76, 0x590b2164
        v_mov_b32 v77, 0x3fa642c8
        v_mul_f64 v[76:77], v[76:77], v[74:75]
        v_mov_b32 v78, 0x18618618
        v_mov_b32 v79, 0x3fa86186
        v_add_f64 v[76:77], v[78:79], v[76:77]
        v_mul_f64 v[76:77], v[76:77], v[74:75]
        v_mov_b32 v78, 0xbca1af28
        v_mov_b32 v79, 0x3faaf286
        v_add_f64 v[76:77], v[78:79], v[76:77]
        v_mul_f64 v[76:77], v[76:77], v[74:75]
        v_mov_b32 v78, 0x1e1e1e1e
        v_mov_b32 v79, 0x3fae1e1e
        v_add_f64 v[76:77], v[78:79], v[76:77]
        v_mul_f64 v[76:77], v[76:77], v[74:75]
        v_mov_b32 v78, 0x11111111
        v_mov_b32 v79, 0x3fb11111
        v_add_f64 v[76:77], v[78:79], v[76:77]
        v_mul_f64 v[76:77], v[76:77], v[74:75]
        v_mov_b32 v78, 0x13b13b14
        v_mov_b32 v79, 0x3fb3b13b
        v_add_f64 v[76:77], v[78:79], v[76:77]
        v_mul_f64 v[76:77], v[76:77], v[74:75]
        v_mov_b32 v78, 0x745d1746
        v_mov_b32 v79, 0x3fb745d1
        v_add_f64 v[76:77], v[78:79], v[76:77]
        v_mul_f64 v[76:77], v[76:77], v[74:75]
        v_mov_b32 v78, 0x1c71c71c
        v_mov_b32 v79, 0x3fbc71c7
        v_add_f64 v[76:77], v[78:79], v[76:77]
        v_mul_f64 v[76:77], v[76:77], v[74:75]
        v_mov_b32 v78, 0x92492492
        v_mov_b32 v79, 0x3fc24924
        v_add_f64 v[76:77], v[78:79], v[76:77]
        v_mul_f64 v[76:77], v[76:77], v[74:75]
        v_mov_b32 v78, 0x9999999a
        v_mov_b32 v79, 0x3fc99999
        v_add_f64 v[76:77], v[78:79], v[76:77]
        v_mul_f64 v[76:77], v[76:77], v[74:75]
        v_mov_b32 v78, 0x55555555
        v_mov_b32 v79, 0x3fd55555
        v_add_f64 v[76:77], v[78:79], v[76:77]
        v_mul_f64 v[76:77], v[76:77], v[74:75]
        v_mov_b32 v78, 0x00000000
        v_mov_b32 v79, 0x3ff00000
        v_add_f64 v[76:77], v[78:79], v[76:77]
        v_add_f64 v[72:73], v[72:73], v[72:73]
        v_mul_f64 v[76:77], v[72:73], v[76:77]
        // ln u = e * LN2_HI + (e * LN2_LO + ln m)
        v_cvt_f64_i32 v[68:69], v80
        v_mov_b32 v78, 0x35793c76
        v_mov_b32 v79, 0x3dea39ef
        v_mul_f64 v[70:71], v[68:69], v[78:79]
        v_add_f64 v[70:71], v[70:71], v[76:77]
        v_mov_b32 v78, 0xfee00000
        v_mov_b32 v79, 0x3fe62e42
        v_mul_f64 v[74:75], v[68:69], v[78:79]
        v_add_f64 v[82:83], v[74:75], v[70:71]
        v_cvt_f32_f64 v39, v[82:83]
        // +inf answers itself
        v_cmp_eq_f32_e64 s40, 0x7f800000, v39
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v39, v39, v39, s40
        v_add_f32 v39, 0x3a83126f, v39
        v_cvt_f64_f32 v[64:65], v40
        // tenta-exp: NaN, above the overflow and below the underflow bound
        v_cmp_u_f64_e64 s40, v[64:65], v[64:65]
        v_mov_b32 v68, 0xfefa39ef
        v_mov_b32 v69, 0x40862e42
        v_cmp_lt_f64_e64 s41, v[68:69], v[64:65]
        v_mov_b32 v68, 0xd52d3052
        v_mov_b32 v69, 0xc0874910
        v_cmp_gt_f64_e64 s42, v[68:69], v[64:65]
        // k = floor(x * INV_LN2 + 0.5)
        v_mov_b32 v68, 0x652b82fe
        v_mov_b32 v69, 0x3ff71547
        v_mul_f64 v[70:71], v[68:69], v[64:65]
        v_add_f64 v[70:71], 0.5, v[70:71]
        v_floor_f64 v[70:71], v[70:71]
        v_cvt_i32_f64 v80, v[70:71]
        // r = (x - k * LN2_HI) - k * LN2_LO
        v_mov_b32 v68, 0xfee00000
        v_mov_b32 v69, 0x3fe62e42
        v_mul_f64 v[72:73], v[68:69], v[70:71]
        v_add_f64 v[72:73], v[64:65], -v[72:73]
        v_mov_b32 v68, 0x35793c76
        v_mov_b32 v69, 0x3dea39ef
        v_mul_f64 v[74:75], v[68:69], v[70:71]
        v_add_f64 v[72:73], v[72:73], -v[74:75]
        // Horner from c13 down: p = c13, then p = p * r + c
        v_mov_b32 v66, 0x13a86d09
        v_mov_b32 v67, 0x3de61246
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0xeff8d898
        v_mov_b32 v69, 0x3e21eed8
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x67f544e4
        v_mov_b32 v69, 0x3e5ae645
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0xb7789f5c
        v_mov_b32 v69, 0x3e927e4f
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0xa556c734
        v_mov_b32 v69, 0x3ec71de3
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x1a01a01a
        v_mov_b32 v69, 0x3efa01a0
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x1a01a01a
        v_mov_b32 v69, 0x3f2a01a0
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x16c16c17
        v_mov_b32 v69, 0x3f56c16c
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x11111111
        v_mov_b32 v69, 0x3f811111
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x55555555
        v_mov_b32 v69, 0x3fa55555
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x55555555
        v_mov_b32 v69, 0x3fc55555
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x00000000
        v_mov_b32 v69, 0x3fe00000
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x00000000
        v_mov_b32 v69, 0x3ff00000
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x00000000
        v_mov_b32 v69, 0x3ff00000
        v_add_f64 v[66:67], v[68:69], v[66:67]
        // the scaling: (p * 2^a) * 2^b, (a, b) the reference's three branches
        v_mov_b32 v74, v80
        v_mov_b32 v75, 0
        v_mov_b32 v81, 0x3ff
        v_add_nc_u32 v78, 0xfffffc01, v80
        v_cmp_lt_i32 vcc_lo, 0x3ff, v80
        s_wait_alu 0xfffd
        v_cndmask_b32 v74, v74, v81, vcc_lo
        v_cndmask_b32 v75, v75, v78, vcc_lo
        v_mov_b32 v81, 0xfffffc18
        v_add_nc_u32 v78, 0x3e8, v80
        v_cmp_gt_i32 vcc_lo, 0xfffffc03, v80
        s_wait_alu 0xfffd
        v_cndmask_b32 v74, v74, v78, vcc_lo
        v_cndmask_b32 v75, v75, v81, vcc_lo
        v_add_nc_u32 v74, 0x3ff, v74
        v_lshlrev_b32 v77, 20, v74
        v_mov_b32 v76, 0
        v_add_nc_u32 v75, 0x3ff, v75
        v_lshlrev_b32 v79, 20, v75
        v_mov_b32 v78, 0
        v_mul_f64 v[66:67], v[66:67], v[76:77]
        v_mul_f64 v[66:67], v[66:67], v[78:79]
        // below the underflow bound +0, above the overflow bound +inf, NaN itself
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v66, v66, 0, s42
        v_cndmask_b32_e64 v67, v67, 0, s42
        v_cndmask_b32_e64 v66, v66, 0, s41
        v_mov_b32 v81, 0x7ff00000
        v_cndmask_b32_e64 v67, v67, v81, s41
        v_cndmask_b32_e64 v66, v66, v64, s40
        v_cndmask_b32_e64 v67, v67, v65, s40
        v_cvt_f32_f64 v40, v[66:67]
        v_add_f32 v40, 1.0, v40
        // ln of an argument at least one: u = m * 2^e, m in [sqrt2/2, sqrt2)
        v_cvt_f64_f32 v[64:65], v40
        v_bfe_u32 v80, v65, 20, 11
        v_add_nc_u32 v80, 0xfffffc01, v80
        v_mov_b32 v66, v64
        v_and_b32 v67, 0x000fffff, v65
        v_or_b32 v67, 0x3ff00000, v67
        v_mov_b32 v78, 0x667f3bcd
        v_mov_b32 v79, 0x3ff6a09e
        v_cmp_lt_f64_e64 s40, v[78:79], v[66:67]
        v_mul_f64 v[68:69], 0.5, v[66:67]
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v66, v66, v68, s40
        v_cndmask_b32_e64 v67, v67, v69, s40
        v_add_nc_u32 v81, 1, v80
        v_cndmask_b32_e64 v80, v80, v81, s40
        // s = (m - 1) / (m + 1); ln m = (2 s) * P(s * s)
        v_add_f64 v[68:69], -1.0, v[66:67]
        v_add_f64 v[70:71], 1.0, v[66:67]
        v_div_scale_f64 v[84:85], null, v[70:71], v[70:71], v[68:69]
        v_rcp_f64 v[86:87], v[84:85]
        s_nop 3
        v_fma_f64 v[88:89], -v[84:85], v[86:87], 1.0
        v_fma_f64 v[86:87], v[86:87], v[88:89], v[86:87]
        v_fma_f64 v[88:89], -v[84:85], v[86:87], 1.0
        v_fma_f64 v[86:87], v[86:87], v[88:89], v[86:87]
        v_div_scale_f64 v[90:91], vcc_lo, v[68:69], v[70:71], v[68:69]
        v_mul_f64 v[92:93], v[90:91], v[86:87]
        v_fma_f64 v[94:95], -v[84:85], v[92:93], v[90:91]
        v_fma_f64 v[92:93], v[94:95], v[86:87], v[92:93]
        v_fma_f64 v[94:95], -v[84:85], v[92:93], v[90:91]
        s_wait_alu 0xfffd
        v_div_fmas_f64 v[94:95], v[94:95], v[86:87], v[92:93]
        v_div_fixup_f64 v[72:73], v[94:95], v[70:71], v[68:69]
        v_mul_f64 v[74:75], v[72:73], v[72:73]
        v_mov_b32 v76, 0x590b2164
        v_mov_b32 v77, 0x3fa642c8
        v_mul_f64 v[76:77], v[76:77], v[74:75]
        v_mov_b32 v78, 0x18618618
        v_mov_b32 v79, 0x3fa86186
        v_add_f64 v[76:77], v[78:79], v[76:77]
        v_mul_f64 v[76:77], v[76:77], v[74:75]
        v_mov_b32 v78, 0xbca1af28
        v_mov_b32 v79, 0x3faaf286
        v_add_f64 v[76:77], v[78:79], v[76:77]
        v_mul_f64 v[76:77], v[76:77], v[74:75]
        v_mov_b32 v78, 0x1e1e1e1e
        v_mov_b32 v79, 0x3fae1e1e
        v_add_f64 v[76:77], v[78:79], v[76:77]
        v_mul_f64 v[76:77], v[76:77], v[74:75]
        v_mov_b32 v78, 0x11111111
        v_mov_b32 v79, 0x3fb11111
        v_add_f64 v[76:77], v[78:79], v[76:77]
        v_mul_f64 v[76:77], v[76:77], v[74:75]
        v_mov_b32 v78, 0x13b13b14
        v_mov_b32 v79, 0x3fb3b13b
        v_add_f64 v[76:77], v[78:79], v[76:77]
        v_mul_f64 v[76:77], v[76:77], v[74:75]
        v_mov_b32 v78, 0x745d1746
        v_mov_b32 v79, 0x3fb745d1
        v_add_f64 v[76:77], v[78:79], v[76:77]
        v_mul_f64 v[76:77], v[76:77], v[74:75]
        v_mov_b32 v78, 0x1c71c71c
        v_mov_b32 v79, 0x3fbc71c7
        v_add_f64 v[76:77], v[78:79], v[76:77]
        v_mul_f64 v[76:77], v[76:77], v[74:75]
        v_mov_b32 v78, 0x92492492
        v_mov_b32 v79, 0x3fc24924
        v_add_f64 v[76:77], v[78:79], v[76:77]
        v_mul_f64 v[76:77], v[76:77], v[74:75]
        v_mov_b32 v78, 0x9999999a
        v_mov_b32 v79, 0x3fc99999
        v_add_f64 v[76:77], v[78:79], v[76:77]
        v_mul_f64 v[76:77], v[76:77], v[74:75]
        v_mov_b32 v78, 0x55555555
        v_mov_b32 v79, 0x3fd55555
        v_add_f64 v[76:77], v[78:79], v[76:77]
        v_mul_f64 v[76:77], v[76:77], v[74:75]
        v_mov_b32 v78, 0x00000000
        v_mov_b32 v79, 0x3ff00000
        v_add_f64 v[76:77], v[78:79], v[76:77]
        v_add_f64 v[72:73], v[72:73], v[72:73]
        v_mul_f64 v[76:77], v[72:73], v[76:77]
        // ln u = e * LN2_HI + (e * LN2_LO + ln m)
        v_cvt_f64_i32 v[68:69], v80
        v_mov_b32 v78, 0x35793c76
        v_mov_b32 v79, 0x3dea39ef
        v_mul_f64 v[70:71], v[68:69], v[78:79]
        v_add_f64 v[70:71], v[70:71], v[76:77]
        v_mov_b32 v78, 0xfee00000
        v_mov_b32 v79, 0x3fe62e42
        v_mul_f64 v[74:75], v[68:69], v[78:79]
        v_add_f64 v[82:83], v[74:75], v[70:71]
        v_cvt_f32_f64 v40, v[82:83]
        // +inf answers itself
        v_cmp_eq_f32_e64 s40, 0x7f800000, v40
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v40, v40, v40, s40
        v_add_f32 v40, 0x3a83126f, v40
        v_cvt_f64_f32 v[64:65], v41
        // tenta-exp: NaN, above the overflow and below the underflow bound
        v_cmp_u_f64_e64 s40, v[64:65], v[64:65]
        v_mov_b32 v68, 0xfefa39ef
        v_mov_b32 v69, 0x40862e42
        v_cmp_lt_f64_e64 s41, v[68:69], v[64:65]
        v_mov_b32 v68, 0xd52d3052
        v_mov_b32 v69, 0xc0874910
        v_cmp_gt_f64_e64 s42, v[68:69], v[64:65]
        // k = floor(x * INV_LN2 + 0.5)
        v_mov_b32 v68, 0x652b82fe
        v_mov_b32 v69, 0x3ff71547
        v_mul_f64 v[70:71], v[68:69], v[64:65]
        v_add_f64 v[70:71], 0.5, v[70:71]
        v_floor_f64 v[70:71], v[70:71]
        v_cvt_i32_f64 v80, v[70:71]
        // r = (x - k * LN2_HI) - k * LN2_LO
        v_mov_b32 v68, 0xfee00000
        v_mov_b32 v69, 0x3fe62e42
        v_mul_f64 v[72:73], v[68:69], v[70:71]
        v_add_f64 v[72:73], v[64:65], -v[72:73]
        v_mov_b32 v68, 0x35793c76
        v_mov_b32 v69, 0x3dea39ef
        v_mul_f64 v[74:75], v[68:69], v[70:71]
        v_add_f64 v[72:73], v[72:73], -v[74:75]
        // Horner from c13 down: p = c13, then p = p * r + c
        v_mov_b32 v66, 0x13a86d09
        v_mov_b32 v67, 0x3de61246
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0xeff8d898
        v_mov_b32 v69, 0x3e21eed8
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x67f544e4
        v_mov_b32 v69, 0x3e5ae645
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0xb7789f5c
        v_mov_b32 v69, 0x3e927e4f
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0xa556c734
        v_mov_b32 v69, 0x3ec71de3
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x1a01a01a
        v_mov_b32 v69, 0x3efa01a0
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x1a01a01a
        v_mov_b32 v69, 0x3f2a01a0
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x16c16c17
        v_mov_b32 v69, 0x3f56c16c
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x11111111
        v_mov_b32 v69, 0x3f811111
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x55555555
        v_mov_b32 v69, 0x3fa55555
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x55555555
        v_mov_b32 v69, 0x3fc55555
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x00000000
        v_mov_b32 v69, 0x3fe00000
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x00000000
        v_mov_b32 v69, 0x3ff00000
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x00000000
        v_mov_b32 v69, 0x3ff00000
        v_add_f64 v[66:67], v[68:69], v[66:67]
        // the scaling: (p * 2^a) * 2^b, (a, b) the reference's three branches
        v_mov_b32 v74, v80
        v_mov_b32 v75, 0
        v_mov_b32 v81, 0x3ff
        v_add_nc_u32 v78, 0xfffffc01, v80
        v_cmp_lt_i32 vcc_lo, 0x3ff, v80
        s_wait_alu 0xfffd
        v_cndmask_b32 v74, v74, v81, vcc_lo
        v_cndmask_b32 v75, v75, v78, vcc_lo
        v_mov_b32 v81, 0xfffffc18
        v_add_nc_u32 v78, 0x3e8, v80
        v_cmp_gt_i32 vcc_lo, 0xfffffc03, v80
        s_wait_alu 0xfffd
        v_cndmask_b32 v74, v74, v78, vcc_lo
        v_cndmask_b32 v75, v75, v81, vcc_lo
        v_add_nc_u32 v74, 0x3ff, v74
        v_lshlrev_b32 v77, 20, v74
        v_mov_b32 v76, 0
        v_add_nc_u32 v75, 0x3ff, v75
        v_lshlrev_b32 v79, 20, v75
        v_mov_b32 v78, 0
        v_mul_f64 v[66:67], v[66:67], v[76:77]
        v_mul_f64 v[66:67], v[66:67], v[78:79]
        // below the underflow bound +0, above the overflow bound +inf, NaN itself
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v66, v66, 0, s42
        v_cndmask_b32_e64 v67, v67, 0, s42
        v_cndmask_b32_e64 v66, v66, 0, s41
        v_mov_b32 v81, 0x7ff00000
        v_cndmask_b32_e64 v67, v67, v81, s41
        v_cndmask_b32_e64 v66, v66, v64, s40
        v_cndmask_b32_e64 v67, v67, v65, s40
        v_cvt_f32_f64 v41, v[66:67]
        v_add_f32 v41, 1.0, v41
        // ln of an argument at least one: u = m * 2^e, m in [sqrt2/2, sqrt2)
        v_cvt_f64_f32 v[64:65], v41
        v_bfe_u32 v80, v65, 20, 11
        v_add_nc_u32 v80, 0xfffffc01, v80
        v_mov_b32 v66, v64
        v_and_b32 v67, 0x000fffff, v65
        v_or_b32 v67, 0x3ff00000, v67
        v_mov_b32 v78, 0x667f3bcd
        v_mov_b32 v79, 0x3ff6a09e
        v_cmp_lt_f64_e64 s40, v[78:79], v[66:67]
        v_mul_f64 v[68:69], 0.5, v[66:67]
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v66, v66, v68, s40
        v_cndmask_b32_e64 v67, v67, v69, s40
        v_add_nc_u32 v81, 1, v80
        v_cndmask_b32_e64 v80, v80, v81, s40
        // s = (m - 1) / (m + 1); ln m = (2 s) * P(s * s)
        v_add_f64 v[68:69], -1.0, v[66:67]
        v_add_f64 v[70:71], 1.0, v[66:67]
        v_div_scale_f64 v[84:85], null, v[70:71], v[70:71], v[68:69]
        v_rcp_f64 v[86:87], v[84:85]
        s_nop 3
        v_fma_f64 v[88:89], -v[84:85], v[86:87], 1.0
        v_fma_f64 v[86:87], v[86:87], v[88:89], v[86:87]
        v_fma_f64 v[88:89], -v[84:85], v[86:87], 1.0
        v_fma_f64 v[86:87], v[86:87], v[88:89], v[86:87]
        v_div_scale_f64 v[90:91], vcc_lo, v[68:69], v[70:71], v[68:69]
        v_mul_f64 v[92:93], v[90:91], v[86:87]
        v_fma_f64 v[94:95], -v[84:85], v[92:93], v[90:91]
        v_fma_f64 v[92:93], v[94:95], v[86:87], v[92:93]
        v_fma_f64 v[94:95], -v[84:85], v[92:93], v[90:91]
        s_wait_alu 0xfffd
        v_div_fmas_f64 v[94:95], v[94:95], v[86:87], v[92:93]
        v_div_fixup_f64 v[72:73], v[94:95], v[70:71], v[68:69]
        v_mul_f64 v[74:75], v[72:73], v[72:73]
        v_mov_b32 v76, 0x590b2164
        v_mov_b32 v77, 0x3fa642c8
        v_mul_f64 v[76:77], v[76:77], v[74:75]
        v_mov_b32 v78, 0x18618618
        v_mov_b32 v79, 0x3fa86186
        v_add_f64 v[76:77], v[78:79], v[76:77]
        v_mul_f64 v[76:77], v[76:77], v[74:75]
        v_mov_b32 v78, 0xbca1af28
        v_mov_b32 v79, 0x3faaf286
        v_add_f64 v[76:77], v[78:79], v[76:77]
        v_mul_f64 v[76:77], v[76:77], v[74:75]
        v_mov_b32 v78, 0x1e1e1e1e
        v_mov_b32 v79, 0x3fae1e1e
        v_add_f64 v[76:77], v[78:79], v[76:77]
        v_mul_f64 v[76:77], v[76:77], v[74:75]
        v_mov_b32 v78, 0x11111111
        v_mov_b32 v79, 0x3fb11111
        v_add_f64 v[76:77], v[78:79], v[76:77]
        v_mul_f64 v[76:77], v[76:77], v[74:75]
        v_mov_b32 v78, 0x13b13b14
        v_mov_b32 v79, 0x3fb3b13b
        v_add_f64 v[76:77], v[78:79], v[76:77]
        v_mul_f64 v[76:77], v[76:77], v[74:75]
        v_mov_b32 v78, 0x745d1746
        v_mov_b32 v79, 0x3fb745d1
        v_add_f64 v[76:77], v[78:79], v[76:77]
        v_mul_f64 v[76:77], v[76:77], v[74:75]
        v_mov_b32 v78, 0x1c71c71c
        v_mov_b32 v79, 0x3fbc71c7
        v_add_f64 v[76:77], v[78:79], v[76:77]
        v_mul_f64 v[76:77], v[76:77], v[74:75]
        v_mov_b32 v78, 0x92492492
        v_mov_b32 v79, 0x3fc24924
        v_add_f64 v[76:77], v[78:79], v[76:77]
        v_mul_f64 v[76:77], v[76:77], v[74:75]
        v_mov_b32 v78, 0x9999999a
        v_mov_b32 v79, 0x3fc99999
        v_add_f64 v[76:77], v[78:79], v[76:77]
        v_mul_f64 v[76:77], v[76:77], v[74:75]
        v_mov_b32 v78, 0x55555555
        v_mov_b32 v79, 0x3fd55555
        v_add_f64 v[76:77], v[78:79], v[76:77]
        v_mul_f64 v[76:77], v[76:77], v[74:75]
        v_mov_b32 v78, 0x00000000
        v_mov_b32 v79, 0x3ff00000
        v_add_f64 v[76:77], v[78:79], v[76:77]
        v_add_f64 v[72:73], v[72:73], v[72:73]
        v_mul_f64 v[76:77], v[72:73], v[76:77]
        // ln u = e * LN2_HI + (e * LN2_LO + ln m)
        v_cvt_f64_i32 v[68:69], v80
        v_mov_b32 v78, 0x35793c76
        v_mov_b32 v79, 0x3dea39ef
        v_mul_f64 v[70:71], v[68:69], v[78:79]
        v_add_f64 v[70:71], v[70:71], v[76:77]
        v_mov_b32 v78, 0xfee00000
        v_mov_b32 v79, 0x3fe62e42
        v_mul_f64 v[74:75], v[68:69], v[78:79]
        v_add_f64 v[82:83], v[74:75], v[70:71]
        v_cvt_f32_f64 v41, v[82:83]
        // +inf answers itself
        v_cmp_eq_f32_e64 s40, 0x7f800000, v41
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v41, v41, v41, s40
        v_add_f32 v41, 0x3a83126f, v41
        v_cvt_f64_f32 v[64:65], v42
        // tenta-exp: NaN, above the overflow and below the underflow bound
        v_cmp_u_f64_e64 s40, v[64:65], v[64:65]
        v_mov_b32 v68, 0xfefa39ef
        v_mov_b32 v69, 0x40862e42
        v_cmp_lt_f64_e64 s41, v[68:69], v[64:65]
        v_mov_b32 v68, 0xd52d3052
        v_mov_b32 v69, 0xc0874910
        v_cmp_gt_f64_e64 s42, v[68:69], v[64:65]
        // k = floor(x * INV_LN2 + 0.5)
        v_mov_b32 v68, 0x652b82fe
        v_mov_b32 v69, 0x3ff71547
        v_mul_f64 v[70:71], v[68:69], v[64:65]
        v_add_f64 v[70:71], 0.5, v[70:71]
        v_floor_f64 v[70:71], v[70:71]
        v_cvt_i32_f64 v80, v[70:71]
        // r = (x - k * LN2_HI) - k * LN2_LO
        v_mov_b32 v68, 0xfee00000
        v_mov_b32 v69, 0x3fe62e42
        v_mul_f64 v[72:73], v[68:69], v[70:71]
        v_add_f64 v[72:73], v[64:65], -v[72:73]
        v_mov_b32 v68, 0x35793c76
        v_mov_b32 v69, 0x3dea39ef
        v_mul_f64 v[74:75], v[68:69], v[70:71]
        v_add_f64 v[72:73], v[72:73], -v[74:75]
        // Horner from c13 down: p = c13, then p = p * r + c
        v_mov_b32 v66, 0x13a86d09
        v_mov_b32 v67, 0x3de61246
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0xeff8d898
        v_mov_b32 v69, 0x3e21eed8
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x67f544e4
        v_mov_b32 v69, 0x3e5ae645
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0xb7789f5c
        v_mov_b32 v69, 0x3e927e4f
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0xa556c734
        v_mov_b32 v69, 0x3ec71de3
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x1a01a01a
        v_mov_b32 v69, 0x3efa01a0
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x1a01a01a
        v_mov_b32 v69, 0x3f2a01a0
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x16c16c17
        v_mov_b32 v69, 0x3f56c16c
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x11111111
        v_mov_b32 v69, 0x3f811111
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x55555555
        v_mov_b32 v69, 0x3fa55555
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x55555555
        v_mov_b32 v69, 0x3fc55555
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x00000000
        v_mov_b32 v69, 0x3fe00000
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x00000000
        v_mov_b32 v69, 0x3ff00000
        v_add_f64 v[66:67], v[68:69], v[66:67]
        v_mul_f64 v[66:67], v[66:67], v[72:73]
        v_mov_b32 v68, 0x00000000
        v_mov_b32 v69, 0x3ff00000
        v_add_f64 v[66:67], v[68:69], v[66:67]
        // the scaling: (p * 2^a) * 2^b, (a, b) the reference's three branches
        v_mov_b32 v74, v80
        v_mov_b32 v75, 0
        v_mov_b32 v81, 0x3ff
        v_add_nc_u32 v78, 0xfffffc01, v80
        v_cmp_lt_i32 vcc_lo, 0x3ff, v80
        s_wait_alu 0xfffd
        v_cndmask_b32 v74, v74, v81, vcc_lo
        v_cndmask_b32 v75, v75, v78, vcc_lo
        v_mov_b32 v81, 0xfffffc18
        v_add_nc_u32 v78, 0x3e8, v80
        v_cmp_gt_i32 vcc_lo, 0xfffffc03, v80
        s_wait_alu 0xfffd
        v_cndmask_b32 v74, v74, v78, vcc_lo
        v_cndmask_b32 v75, v75, v81, vcc_lo
        v_add_nc_u32 v74, 0x3ff, v74
        v_lshlrev_b32 v77, 20, v74
        v_mov_b32 v76, 0
        v_add_nc_u32 v75, 0x3ff, v75
        v_lshlrev_b32 v79, 20, v75
        v_mov_b32 v78, 0
        v_mul_f64 v[66:67], v[66:67], v[76:77]
        v_mul_f64 v[66:67], v[66:67], v[78:79]
        // below the underflow bound +0, above the overflow bound +inf, NaN itself
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v66, v66, 0, s42
        v_cndmask_b32_e64 v67, v67, 0, s42
        v_cndmask_b32_e64 v66, v66, 0, s41
        v_mov_b32 v81, 0x7ff00000
        v_cndmask_b32_e64 v67, v67, v81, s41
        v_cndmask_b32_e64 v66, v66, v64, s40
        v_cndmask_b32_e64 v67, v67, v65, s40
        v_cvt_f32_f64 v42, v[66:67]
        v_add_f32 v42, 1.0, v42
        // ln of an argument at least one: u = m * 2^e, m in [sqrt2/2, sqrt2)
        v_cvt_f64_f32 v[64:65], v42
        v_bfe_u32 v80, v65, 20, 11
        v_add_nc_u32 v80, 0xfffffc01, v80
        v_mov_b32 v66, v64
        v_and_b32 v67, 0x000fffff, v65
        v_or_b32 v67, 0x3ff00000, v67
        v_mov_b32 v78, 0x667f3bcd
        v_mov_b32 v79, 0x3ff6a09e
        v_cmp_lt_f64_e64 s40, v[78:79], v[66:67]
        v_mul_f64 v[68:69], 0.5, v[66:67]
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v66, v66, v68, s40
        v_cndmask_b32_e64 v67, v67, v69, s40
        v_add_nc_u32 v81, 1, v80
        v_cndmask_b32_e64 v80, v80, v81, s40
        // s = (m - 1) / (m + 1); ln m = (2 s) * P(s * s)
        v_add_f64 v[68:69], -1.0, v[66:67]
        v_add_f64 v[70:71], 1.0, v[66:67]
        v_div_scale_f64 v[84:85], null, v[70:71], v[70:71], v[68:69]
        v_rcp_f64 v[86:87], v[84:85]
        s_nop 3
        v_fma_f64 v[88:89], -v[84:85], v[86:87], 1.0
        v_fma_f64 v[86:87], v[86:87], v[88:89], v[86:87]
        v_fma_f64 v[88:89], -v[84:85], v[86:87], 1.0
        v_fma_f64 v[86:87], v[86:87], v[88:89], v[86:87]
        v_div_scale_f64 v[90:91], vcc_lo, v[68:69], v[70:71], v[68:69]
        v_mul_f64 v[92:93], v[90:91], v[86:87]
        v_fma_f64 v[94:95], -v[84:85], v[92:93], v[90:91]
        v_fma_f64 v[92:93], v[94:95], v[86:87], v[92:93]
        v_fma_f64 v[94:95], -v[84:85], v[92:93], v[90:91]
        s_wait_alu 0xfffd
        v_div_fmas_f64 v[94:95], v[94:95], v[86:87], v[92:93]
        v_div_fixup_f64 v[72:73], v[94:95], v[70:71], v[68:69]
        v_mul_f64 v[74:75], v[72:73], v[72:73]
        v_mov_b32 v76, 0x590b2164
        v_mov_b32 v77, 0x3fa642c8
        v_mul_f64 v[76:77], v[76:77], v[74:75]
        v_mov_b32 v78, 0x18618618
        v_mov_b32 v79, 0x3fa86186
        v_add_f64 v[76:77], v[78:79], v[76:77]
        v_mul_f64 v[76:77], v[76:77], v[74:75]
        v_mov_b32 v78, 0xbca1af28
        v_mov_b32 v79, 0x3faaf286
        v_add_f64 v[76:77], v[78:79], v[76:77]
        v_mul_f64 v[76:77], v[76:77], v[74:75]
        v_mov_b32 v78, 0x1e1e1e1e
        v_mov_b32 v79, 0x3fae1e1e
        v_add_f64 v[76:77], v[78:79], v[76:77]
        v_mul_f64 v[76:77], v[76:77], v[74:75]
        v_mov_b32 v78, 0x11111111
        v_mov_b32 v79, 0x3fb11111
        v_add_f64 v[76:77], v[78:79], v[76:77]
        v_mul_f64 v[76:77], v[76:77], v[74:75]
        v_mov_b32 v78, 0x13b13b14
        v_mov_b32 v79, 0x3fb3b13b
        v_add_f64 v[76:77], v[78:79], v[76:77]
        v_mul_f64 v[76:77], v[76:77], v[74:75]
        v_mov_b32 v78, 0x745d1746
        v_mov_b32 v79, 0x3fb745d1
        v_add_f64 v[76:77], v[78:79], v[76:77]
        v_mul_f64 v[76:77], v[76:77], v[74:75]
        v_mov_b32 v78, 0x1c71c71c
        v_mov_b32 v79, 0x3fbc71c7
        v_add_f64 v[76:77], v[78:79], v[76:77]
        v_mul_f64 v[76:77], v[76:77], v[74:75]
        v_mov_b32 v78, 0x92492492
        v_mov_b32 v79, 0x3fc24924
        v_add_f64 v[76:77], v[78:79], v[76:77]
        v_mul_f64 v[76:77], v[76:77], v[74:75]
        v_mov_b32 v78, 0x9999999a
        v_mov_b32 v79, 0x3fc99999
        v_add_f64 v[76:77], v[78:79], v[76:77]
        v_mul_f64 v[76:77], v[76:77], v[74:75]
        v_mov_b32 v78, 0x55555555
        v_mov_b32 v79, 0x3fd55555
        v_add_f64 v[76:77], v[78:79], v[76:77]
        v_mul_f64 v[76:77], v[76:77], v[74:75]
        v_mov_b32 v78, 0x00000000
        v_mov_b32 v79, 0x3ff00000
        v_add_f64 v[76:77], v[78:79], v[76:77]
        v_add_f64 v[72:73], v[72:73], v[72:73]
        v_mul_f64 v[76:77], v[72:73], v[76:77]
        // ln u = e * LN2_HI + (e * LN2_LO + ln m)
        v_cvt_f64_i32 v[68:69], v80
        v_mov_b32 v78, 0x35793c76
        v_mov_b32 v79, 0x3dea39ef
        v_mul_f64 v[70:71], v[68:69], v[78:79]
        v_add_f64 v[70:71], v[70:71], v[76:77]
        v_mov_b32 v78, 0xfee00000
        v_mov_b32 v79, 0x3fe62e42
        v_mul_f64 v[74:75], v[68:69], v[78:79]
        v_add_f64 v[82:83], v[74:75], v[70:71]
        v_cvt_f32_f64 v42, v[82:83]
        // +inf answers itself
        v_cmp_eq_f32_e64 s40, 0x7f800000, v42
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v42, v42, v42, s40
        v_add_f32 v42, 0x3a83126f, v42
        // the bin: how many edges are <= x, less one, at most bins - 1; the last edge + 1e-6
        v_mov_b32 v44, 0
        v_cmp_le_f32 vcc_lo, v21, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v46, 0, 1, vcc_lo
        v_add_nc_u32 v44, v44, v46
        v_cmp_le_f32 vcc_lo, v22, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v46, 0, 1, vcc_lo
        v_add_nc_u32 v44, v44, v46
        v_cmp_le_f32 vcc_lo, v23, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v46, 0, 1, vcc_lo
        v_add_nc_u32 v44, v44, v46
        v_cmp_le_f32 vcc_lo, v24, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v46, 0, 1, vcc_lo
        v_add_nc_u32 v44, v44, v46
        v_cmp_le_f32 vcc_lo, v25, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v46, 0, 1, vcc_lo
        v_add_nc_u32 v44, v44, v46
        v_cmp_le_f32 vcc_lo, v26, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v46, 0, 1, vcc_lo
        v_add_nc_u32 v44, v44, v46
        v_cmp_le_f32 vcc_lo, v27, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v46, 0, 1, vcc_lo
        v_add_nc_u32 v44, v44, v46
        v_cmp_le_f32 vcc_lo, v28, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v46, 0, 1, vcc_lo
        v_add_nc_u32 v44, v44, v46
        v_cmp_le_f32 vcc_lo, v29, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v46, 0, 1, vcc_lo
        v_add_nc_u32 v44, v44, v46
        v_cmp_le_f32 vcc_lo, v30, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v46, 0, 1, vcc_lo
        v_add_nc_u32 v44, v44, v46
        v_add_f32 v45, 0x358637bd, v31
        v_cmp_le_f32 vcc_lo, v45, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v46, 0, 1, vcc_lo
        v_add_nc_u32 v44, v44, v46
        v_max_u32 v44, 1, v44
        v_add_nc_u32 v44, -1, v44
        v_min_u32 v44, 9, v44
        // cw, cw+1, ch, ch+1, d0, d1 of the bin, by selects
        v_mov_b32 v45, v10
        v_mov_b32 v46, v11
        v_mov_b32 v47, v21
        v_mov_b32 v48, v22
        v_mov_b32 v49, v32
        v_mov_b32 v50, v33
        v_cmp_eq_u32 vcc_lo, 1, v44
        s_wait_alu 0xfffd
        v_cndmask_b32 v45, v45, v11, vcc_lo
        v_cndmask_b32 v46, v46, v12, vcc_lo
        v_cndmask_b32 v47, v47, v22, vcc_lo
        v_cndmask_b32 v48, v48, v23, vcc_lo
        v_cndmask_b32 v49, v49, v33, vcc_lo
        v_cndmask_b32 v50, v50, v34, vcc_lo
        v_cmp_eq_u32 vcc_lo, 2, v44
        s_wait_alu 0xfffd
        v_cndmask_b32 v45, v45, v12, vcc_lo
        v_cndmask_b32 v46, v46, v13, vcc_lo
        v_cndmask_b32 v47, v47, v23, vcc_lo
        v_cndmask_b32 v48, v48, v24, vcc_lo
        v_cndmask_b32 v49, v49, v34, vcc_lo
        v_cndmask_b32 v50, v50, v35, vcc_lo
        v_cmp_eq_u32 vcc_lo, 3, v44
        s_wait_alu 0xfffd
        v_cndmask_b32 v45, v45, v13, vcc_lo
        v_cndmask_b32 v46, v46, v14, vcc_lo
        v_cndmask_b32 v47, v47, v24, vcc_lo
        v_cndmask_b32 v48, v48, v25, vcc_lo
        v_cndmask_b32 v49, v49, v35, vcc_lo
        v_cndmask_b32 v50, v50, v36, vcc_lo
        v_cmp_eq_u32 vcc_lo, 4, v44
        s_wait_alu 0xfffd
        v_cndmask_b32 v45, v45, v14, vcc_lo
        v_cndmask_b32 v46, v46, v15, vcc_lo
        v_cndmask_b32 v47, v47, v25, vcc_lo
        v_cndmask_b32 v48, v48, v26, vcc_lo
        v_cndmask_b32 v49, v49, v36, vcc_lo
        v_cndmask_b32 v50, v50, v37, vcc_lo
        v_cmp_eq_u32 vcc_lo, 5, v44
        s_wait_alu 0xfffd
        v_cndmask_b32 v45, v45, v15, vcc_lo
        v_cndmask_b32 v46, v46, v16, vcc_lo
        v_cndmask_b32 v47, v47, v26, vcc_lo
        v_cndmask_b32 v48, v48, v27, vcc_lo
        v_cndmask_b32 v49, v49, v37, vcc_lo
        v_cndmask_b32 v50, v50, v38, vcc_lo
        v_cmp_eq_u32 vcc_lo, 6, v44
        s_wait_alu 0xfffd
        v_cndmask_b32 v45, v45, v16, vcc_lo
        v_cndmask_b32 v46, v46, v17, vcc_lo
        v_cndmask_b32 v47, v47, v27, vcc_lo
        v_cndmask_b32 v48, v48, v28, vcc_lo
        v_cndmask_b32 v49, v49, v38, vcc_lo
        v_cndmask_b32 v50, v50, v39, vcc_lo
        v_cmp_eq_u32 vcc_lo, 7, v44
        s_wait_alu 0xfffd
        v_cndmask_b32 v45, v45, v17, vcc_lo
        v_cndmask_b32 v46, v46, v18, vcc_lo
        v_cndmask_b32 v47, v47, v28, vcc_lo
        v_cndmask_b32 v48, v48, v29, vcc_lo
        v_cndmask_b32 v49, v49, v39, vcc_lo
        v_cndmask_b32 v50, v50, v40, vcc_lo
        v_cmp_eq_u32 vcc_lo, 8, v44
        s_wait_alu 0xfffd
        v_cndmask_b32 v45, v45, v18, vcc_lo
        v_cndmask_b32 v46, v46, v19, vcc_lo
        v_cndmask_b32 v47, v47, v29, vcc_lo
        v_cndmask_b32 v48, v48, v30, vcc_lo
        v_cndmask_b32 v49, v49, v40, vcc_lo
        v_cndmask_b32 v50, v50, v41, vcc_lo
        v_cmp_eq_u32 vcc_lo, 9, v44
        s_wait_alu 0xfffd
        v_cndmask_b32 v45, v45, v19, vcc_lo
        v_cndmask_b32 v46, v46, v20, vcc_lo
        v_cndmask_b32 v47, v47, v30, vcc_lo
        v_cndmask_b32 v48, v48, v31, vcc_lo
        v_cndmask_b32 v49, v49, v41, vcc_lo
        v_cndmask_b32 v50, v50, v42, vcc_lo
        // bw = cw1 - cw, bh = ch1 - ch, delta = bh / bw
        v_sub_f32 v51, v46, v45
        v_sub_f32 v52, v48, v47
        v_div_scale_f32 v10, null, v51, v51, v52
        v_rcp_f32 v11, v10
        v_xor_b32 v10, 0x80000000, v10
        v_fma_f32 v12, v10, v11, 1.0
        v_fmac_f32 v11, v12, v11
        v_div_scale_f32 v12, vcc_lo, v52, v51, v52
        v_mul_f32 v13, v12, v11
        v_fma_f32 v14, v10, v13, v12
        v_fmac_f32 v13, v14, v11
        v_fmac_f32 v12, v10, v13
        s_wait_alu 0xfffd
        v_div_fmas_f32 v10, v12, v11, v13
        v_div_fixup_f32 v53, v10, v51, v52
        // X = (d0 + d1) - 2 delta; inside = x - ch
        v_add_f32 v55, v49, v50
        v_add_f32 v59, v53, v53
        v_sub_f32 v55, v55, v59
        v_sub_f32 v54, v3, v47
        // a = inside * X + bh * (delta - d0)
        v_mul_f32 v56, v54, v55
        v_sub_f32 v59, v53, v49
        v_mul_f32 v59, v52, v59
        v_add_f32 v56, v56, v59
        // b = bh * d0 - inside * X
        v_mul_f32 v57, v52, v49
        v_mul_f32 v59, v54, v55
        v_sub_f32 v57, v57, v59
        // c = -delta * inside
        v_mul_f32 v58, -v53, v54
        // disc = max(b * b - (4 a) * c, 0)
        v_mul_f32 v59, v57, v57
        v_mul_f32 v60, 4.0, v56
        v_mul_f32 v60, v60, v58
        v_sub_f32 v59, v59, v60
        v_max_num_f32 v59, 0, v59
        // sqrt: an argument below 2^-96 is scaled by 2^32 first
        v_cmp_gt_f32 vcc_lo, 0x0f800000, v59
        s_mov_b32 s24, vcc_lo
        v_mul_f32 v10, 0x4f800000, v59
        s_wait_alu 0xfffd
        v_cndmask_b32 v59, v59, v10, vcc_lo
        // s = v_sqrt_f32(x), within one ulp; its neighbours and their residuals
        v_sqrt_f32 v10, v59
        s_nop 1
        v_add_nc_u32 v11, -1, v10
        v_fma_f32 v13, -v11, v10, v59
        v_add_nc_u32 v12, 1, v10
        v_fma_f32 v14, -v12, v10, v59
        // s = residual(s-) <= 0 ? s- : s; then s = residual(s+) > 0 ? s+ : s
        v_cmp_ge_f32 vcc_lo, 0, v13
        s_wait_alu 0xfffd
        v_cndmask_b32 v10, v10, v11, vcc_lo
        v_cmp_lt_f32 vcc_lo, 0, v14
        s_wait_alu 0xfffd
        v_cndmask_b32 v10, v10, v12, vcc_lo
        // the scale undone where it was applied
        v_mul_f32 v11, 0x37800000, v10
        s_mov_b32 vcc_lo, s24
        s_wait_alu 0xfffe
        v_cndmask_b32 v10, v10, v11, vcc_lo
        // a zero or +inf argument answers itself
        v_mov_b32 v11, 0x260
        v_cmp_class_f32 vcc_lo, v59, v11
        s_wait_alu 0xfffd
        v_cndmask_b32 v59, v10, v59, vcc_lo
        // root = (2 c) / ((-b) - sqrt(disc)); y = root * bw + cw
        v_sub_f32 v60, -v57, v59
        v_add_f32 v58, v58, v58
        v_div_scale_f32 v10, null, v60, v60, v58
        v_rcp_f32 v11, v10
        v_xor_b32 v10, 0x80000000, v10
        v_fma_f32 v12, v10, v11, 1.0
        v_fmac_f32 v11, v12, v11
        v_div_scale_f32 v12, vcc_lo, v58, v60, v58
        v_mul_f32 v13, v12, v11
        v_fma_f32 v14, v10, v13, v12
        v_fmac_f32 v13, v14, v11
        v_fmac_f32 v12, v10, v13
        s_wait_alu 0xfffd
        v_div_fmas_f32 v10, v12, v11, v13
        v_div_fixup_f32 v59, v10, v60, v58
        v_mul_f32 v59, v59, v51
        v_add_f32 v59, v59, v45
        // outside [-5, 5] (or NaN) the input itself
        v_cmp_le_f32_e64 s25, 0xc0a00000, v3
        v_cmp_ge_f32_e64 s26, 0x40a00000, v3
        s_and_b32 vcc_lo, s25, s26
        s_wait_alu 0xfffe
        v_cndmask_b32 v3, v3, v59, vcc_lo
        global_store_dword v2, v3, s[8:9]
.Ldone:
        s_endpgm
