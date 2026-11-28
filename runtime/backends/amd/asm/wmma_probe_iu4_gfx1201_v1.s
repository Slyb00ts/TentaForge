// =============================================================================
// File: wmma_probe_iu4_gfx1201_v1.s
// Description: Single-wave gfx1201 probe executing one v_wmma_i32_16x16x32_iu4 over lane-major operand buffers, so the four-bit matrix layout is read off the hardware rather than assumed. Both operands are signed, which is how the resident cache would feed it.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj wmma_probe_iu4_gfx1201_v1.s
// =============================================================================

// **Why this is a second probe and not a reading of the first.**
//
// `wmma_probe_gfx1201_v1.s` established the eight-bit layout: which lane and which byte of an
// operand carry which element of the matrix. The four-bit instruction is not that instruction with
// narrower elements — its `K` is thirty-two rather than sixteen, so a lane carries twice as many
// depth positions in the same eight bytes, and where the second sixteen land is exactly what nobody
// here knows. A kernel written against a guess about that would be wrong in a way no unit test
// reaches: it would compute a product, and the product would be of the wrong pairs.
//
// The shape is the first probe's shape on purpose. A lane loads eight bytes of each operand from a
// buffer the caller lays out lane-major, so a one-hot value at a known buffer position is a one-hot
// at a known lane and nibble, and where it appears in the accumulator is the answer.

        .text
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_wait_kmcnt 0x0
        v_mov_b32 v22, v0
        v_lshlrev_b32 v20, 3, v22
        global_load_dwordx2 v[8:9], v20, s[6:7]
        global_load_dwordx2 v[10:11], v20, s[8:9]
        v_mov_b32 v0, 0
        v_mov_b32 v1, 0
        v_mov_b32 v2, 0
        v_mov_b32 v3, 0
        v_mov_b32 v4, 0
        v_mov_b32 v5, 0
        v_mov_b32 v6, 0
        v_mov_b32 v7, 0
        s_wait_loadcnt 0x0
        // Both operands signed, because that is what a key cache and a query hold. `neg_lo` is the
        // per-operand signedness bit here and not a negation.
        v_wmma_i32_16x16x32_iu4 v[0:7], v[8:9], v[10:11], v[0:7] neg_lo:[1,1,0]
        v_lshlrev_b32 v21, 5, v22
        global_store_dwordx4 v21, v[0:3], s[4:5]
        global_store_dwordx4 v21, v[4:7], s[4:5] offset:16
        s_wait_storecnt 0x0
        s_endpgm
