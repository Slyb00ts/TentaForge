// =============================================================================
// File: int4_dot_probe_gfx1201_v1.s
// Description: Project-owned gfx1201 probe of the INT4 key dot product the resident cache reader will run: nibbles widened to bytes, four v_dot4_i32_iu8 against an INT8 query, the bias of an unsigned widening removed once, and the two scales applied once. Ten instructions for sixteen elements, where the half-precision path it replaces pays sixteen v_fma_mix_f32.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj int4_dot_probe_gfx1201_v1.s
// =============================================================================

// **Why the widening is unsigned and the sign comes back as a bias.**
//
// A nibble holds `n` in `0..16` standing for the signed `s = n` below eight and `n - 16` above it.
// Sign-extending each byte would need a per-byte subtract, and a plain `v_sub_u32` borrows between
// bytes whenever a byte is under eight — which is most of them. So the widening stays unsigned and the
// sign comes back as a bias. **The bias has to be uniform, and `n - 8` is not it**: the offset is
// sixteen for the codes above seven and nothing for the rest, which depends on the data. Flipping the
// nibble's own top bit makes it uniform, because `(n ^ 8) - 8` is `n` below eight and `n - 16` above:
//
//     sum(q_i * s_i) = sum(q_i * (n_i ^ 8)) - 8 * sum(q_i)
//
// The flip is one instruction per dword of nibbles rather than one per byte, because `0x88888888` is
// the top bit of every nibble at once — and it is applied before the mask, so both halves get it.
// The first version of this probe used `n - 8` and every one of the sixty-four lanes disagreed.
//
// `sum(q_i)` is a constant of the query and the lane, not of the position, so in the reader it is
// computed once and the inner loop pays nothing for it. It is computed here so the probe proves it.
//
// **Why the element order is interleaved.** Widening a dword of eight nibbles gives `x & 0x0f0f0f0f`
// holding elements `0,2,4,6` and `(x >> 4) & 0x0f0f0f0f` holding `1,3,5,7`. The query is laid out to
// match, which in the reader is one shuffle while the query is already going through local memory.

        .text
        s_load_dwordx4 s[4:7], s[0:1], 0x0
        s_load_dwordx2 s[8:9], s[0:1], 0x10
        s_load_dword s10, s[0:1], 0x18
        s_wait_kmcnt 0x0
        // this lane's sixteen elements: eight nibble bytes, four query dwords, half a block's scale
        v_lshlrev_b32 v1, 3, v0
        v_lshlrev_b32 v2, 4, v0
        v_lshrrev_b32 v3, 1, v0
        v_lshlrev_b32 v3, 1, v3
        v_add_u32 v3, 0x200, v3
        v_lshlrev_b32 v4, 2, v0
        global_load_dwordx2 v[8:9], v1, s[6:7]
        global_load_dwordx4 v[12:15], v2, s[8:9]
        global_load_ushort v23, v3, s[6:7]
        v_mov_b32 v22, 0x01010101
        s_wait_loadcnt 0x0
        // eight nibbles a dword become eight bytes across two, evens then odds, each biased by eight
        v_xor_b32 v8, 0x88888888, v8
        v_xor_b32 v9, 0x88888888, v9
        v_and_b32 v16, 0x0f0f0f0f, v8
        v_lshrrev_b32 v17, 4, v8
        v_and_b32 v17, 0x0f0f0f0f, v17
        v_and_b32 v18, 0x0f0f0f0f, v9
        v_lshrrev_b32 v19, 4, v9
        v_and_b32 v19, 0x0f0f0f0f, v19
        // the whole sixteen-element product, four instructions
        v_mov_b32 v20, 0
        v_dot4_i32_iu8 v20, v12, v16, v20 neg_lo:[1,0,0]
        v_dot4_i32_iu8 v20, v13, v17, v20 neg_lo:[1,0,0]
        v_dot4_i32_iu8 v20, v14, v18, v20 neg_lo:[1,0,0]
        v_dot4_i32_iu8 v20, v15, v19, v20 neg_lo:[1,0,0]
        // the bias of the unsigned widening: eight times the query's own sum over these elements
        v_mov_b32 v21, 0
        v_dot4_i32_iu8 v21, v12, v22, v21 neg_lo:[1,0,0]
        v_dot4_i32_iu8 v21, v13, v22, v21 neg_lo:[1,0,0]
        v_dot4_i32_iu8 v21, v14, v22, v21 neg_lo:[1,0,0]
        v_dot4_i32_iu8 v21, v15, v22, v21 neg_lo:[1,0,0]
        v_lshlrev_b32 v21, 3, v21
        v_sub_u32 v20, v20, v21
        // and the two scales, once
        v_cvt_f32_i32 v25, v20
        v_cvt_f32_f16 v24, v23
        v_mul_f32 v25, v25, v24
        v_mul_f32 v25, s10, v25
        global_store_dword v4, v25, s[4:5]
        s_wait_storecnt 0x0
        s_endpgm
