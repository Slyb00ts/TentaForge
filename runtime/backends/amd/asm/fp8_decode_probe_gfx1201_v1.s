// =============================================================================
// File: fp8_decode_probe_gfx1201_v1.s
// Description: Single-wave gfx1201 probe of v_cvt_pk_f32_fp8 in both op_sel positions, over every code an eight-bit float names. The value reader of a narrow cache runs this instruction once per pair of elements, and which two bytes of a dword each op_sel takes is the whole of what it has to get right.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj fp8_decode_probe_gfx1201_v1.s
// =============================================================================

// **Why the other direction needed its own probe.**
//
// `fp8_probe_gfx1201_v1.s` proved the *encode*: `v_cvt_pk_fp8_f32` against the reference, over a
// sweep of a thousand and twenty-four single-precision values a format, and it found a rounding
// disagreement that turned out to be the reference's. It says nothing about reading a code back,
// and nothing at all about `op_sel` — which the encode does not take and the reader cannot do
// without.
//
// **A reader takes two bytes at a time and there are four in a register.** `v_cvt_pk_f32_fp8`
// converts one sixteen-bit half of its source into two single-precision values, and `op_sel:[1,0]`
// is what reaches the other half. A kernel that had the two the wrong way round would still convert
// every byte and still produce a number for every element — the elements would simply be in the
// wrong places, which is a defect no tolerance finds and no unit test reaches.
//
// The whole format is two hundred and fifty-six codes, so this is **exhaustive** rather than swept:
// every code, in both halves, compared with `tenta_state::encoding::codec::e4m3_to_f32` bit for bit.

        .text
        s_load_dwordx4 s[4:7], s[0:1], 0x0
        s_wait_kmcnt 0x0
        // eight codes a lane, two dwords, and the thirty-two f32 they become
        v_lshlrev_b32 v1, 3, v0
        global_load_dwordx2 v[2:3], v1, s[6:7]
        v_lshlrev_b32 v10, 5, v0
        s_wait_loadcnt 0x0
        // the low half of the first dword, then its high half
        v_cvt_pk_f32_fp8 v[4:5], v2
        v_cvt_pk_f32_fp8 v[6:7], v2 op_sel:[1,0]
        global_store_dwordx4 v10, v[4:7], s[4:5]
        v_cvt_pk_f32_fp8 v[4:5], v3
        v_cvt_pk_f32_fp8 v[6:7], v3 op_sel:[1,0]
        global_store_dwordx4 v10, v[4:7], s[4:5] offset:16
        s_wait_storecnt 0x0
        s_endpgm
