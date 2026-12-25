// =============================================================================
// File: fp4_probe_gfx1201_v1.s
// Description: Single-wave gfx1201 probe of the four-bit float unpack, checking on hardware that the sequence which builds a half-precision number out of an `e2m1` code answers what `tenta-state`'s table says, on all sixteen codes.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj fp4_probe_gfx1201_v1.s
// =============================================================================

// **There is no four-bit float convert on this board**, so the unpack is arithmetic and the
// arithmetic is this: an `e2m1` code carries a sign, two exponent bits `E` and one mantissa bit `M`,
// and for `E` above zero its value is `(1 + M/2) * 2^(E-1)` — which is exactly a half-precision
// number with exponent field `E + 14` and mantissa field `M << 9`. So the bits are built rather than
// looked up, in a handful of shifts.
//
// `E == 0` is the one case the formula does not cover: the format has no implicit leading one there
// and the value is `M/2`, so it is zero or a half. Those two are patched in with a compare and a
// select rather than by branching, because lanes taking different sides of a branch is a branch
// taken once a side.
//
// Eight codes a dword in, eight single-precision values out — single and not half, so the host reads
// what it compares without unpacking anything of its own. A probe that needed its own reader is how
// the eight-bit probe of this card first disagreed with its reference on a thousand values.
//
// `dwords` is a whole number of waves; the kernel takes no tail and the host pads.

        .text
        s_load_dwordx4 s[4:7], s[0:1], 0x0
        s_load_dword s8, s[0:1], 0x10
        s_waitcnt lgkmcnt(0)
        v_and_b32 v1, 31, v0
        s_lshr_b32 s9, s8, 5
        s_mov_b32 s10, 0
        v_lshlrev_b32 v2, 2, v1
        v_lshlrev_b32 v3, 5, v1
.Lround:
        global_load_dword v4, v2, s[6:7]
        s_waitcnt vmcnt(0)
        s_mov_b32 s11, 0
        v_mov_b32 v9, v3
.Lnibble:
        v_and_b32 v5, 15, v4
        v_and_b32 v6, 8, v5
        v_lshlrev_b32 v6, 12, v6
        v_lshrrev_b32 v7, 1, v5
        v_and_b32 v7, 3, v7
        v_and_b32 v8, 1, v5
        v_add_u32 v10, 14, v7
        v_lshlrev_b32 v10, 10, v10
        v_lshl_or_b32 v10, v8, 9, v10
        v_or_b32 v10, v6, v10
        v_lshlrev_b32 v11, 11, v8
        v_mul_lo_u32 v11, 7, v11
        v_or_b32 v11, v6, v11
        v_cmp_eq_u32 vcc_lo, 0, v7
        s_wait_alu 0xfffd
        v_cndmask_b32 v10, v10, v11, vcc_lo
        v_cvt_f32_f16 v10, v10
        global_store_dword v9, v10, s[4:5]
        v_lshrrev_b32 v4, 4, v4
        v_add_u32 v9, 4, v9
        s_add_u32 s11, s11, 1
        s_cmp_lt_u32 s11, 8
        s_cbranch_scc1 .Lnibble
        s_waitcnt vmcnt(0)
        v_add_u32 v2, 0x80, v2
        v_add_u32 v3, 0x400, v3
        s_add_u32 s10, s10, 1
        s_cmp_lt_u32 s10, s9
        s_cbranch_scc1 .Lround
        s_endpgm
