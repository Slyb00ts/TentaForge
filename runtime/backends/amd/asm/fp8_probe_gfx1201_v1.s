// =============================================================================
// File: fp8_probe_gfx1201_v1.s
// Description: Single-wave gfx1201 probe of the eight-bit float converts, checking on hardware what `v_cvt_pk_fp8_f32` and `v_cvt_pk_bf8_f32` round a single-precision value to, against the exhaustive reference in `tenta-state`.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj fp8_probe_gfx1201_v1.s
// =============================================================================

// The contract, stated because the kernel does not check it: `pairs` is a whole number of waves.
// A tail would need an execution mask and this probe exists to read one instruction's rounding, not
// to demonstrate a mask; the host pads instead.
//
// **Two regions out, not one word.** The first version packed both converts into one dword with a
// shift, and `e5m2` then disagreed with the reference on a thousand values out of a thousand and
// twenty-four while `e4m3` disagreed on two — which is the shape of a reader bug and not of a
// rounding difference. Each convert now writes its own dword into its own half of the output and
// nothing is combined: `e4m3` pairs at `out + 4*pair`, `e5m2` pairs at `out + 4*pairs + 4*pair`.
// The destinations are zeroed first, so whatever half a convert does not write reads as zero rather
// than as whatever the register held.

        .text
        s_load_dwordx4 s[4:7], s[0:1], 0x0
        s_load_dword s8, s[0:1], 0x10
        s_waitcnt lgkmcnt(0)
        v_and_b32 v1, 31, v0
        s_lshr_b32 s9, s8, 5
        s_mov_b32 s10, 0
        v_lshlrev_b32 v2, 3, v1
        v_lshlrev_b32 v3, 2, v1
        s_lshl_b32 s11, s8, 2
        v_add_u32 v8, s11, v3
.Lround:
        global_load_dwordx2 v[4:5], v2, s[6:7]
        v_mov_b32 v6, 0
        v_mov_b32 v7, 0
        s_waitcnt vmcnt(0)
        v_cvt_pk_fp8_f32 v6, v4, v5
        v_cvt_pk_bf8_f32 v7, v4, v5
        global_store_dword v3, v6, s[4:5]
        global_store_dword v8, v7, s[4:5]
        s_waitcnt vmcnt(0)
        v_add_u32 v2, 0x100, v2
        v_add_u32 v3, 0x80, v3
        v_add_u32 v8, 0x80, v8
        s_add_u32 s10, s10, 1
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s10, s9
        s_cbranch_scc1 .Lround
        s_endpgm
