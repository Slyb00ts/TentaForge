// =============================================================================
// File: wmma_probe_fp8_gfx1201_v1.s
// Description: Single-wave gfx1201 probe executing one v_wmma_f32_16x16x16_fp8_fp8 over lane-major operand buffers, so the eight-bit float matrix layout is read off the hardware rather than assumed. Both operands are e4m3, which is how a narrow value cache would feed it.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj wmma_probe_fp8_gfx1201_v1.s
// =============================================================================

// **Why an eight-bit float needs its own probe.**
//
// `wmma_probe_gfx1201_v1.s` established the `iu8` layout and `wmma_probe_iu4_gfx1201_v1.s` the
// `iu4` one. Neither answers for this instruction. Its operands are **two registers** rather than
// four, its depth is sixteen rather than the thirty-two the four-bit product contracts over, and
// its accumulator is single precision rather than integer — so which byte of which lane carries
// which element is a third question and not a reading of either answer.
//
// It matters because the prompt attention over a narrow value cache would feed this instruction
// from a **transposing load**, which moves sixteen-bit units and therefore moves eight-bit values in
// pairs. Whether the two halves of a unit land in adjacent depth positions or in adjacent columns
// decides whether the split that follows the load is one `v_perm_b32` a register or something else
// entirely — and a kernel written against a guess would compute a product of the wrong pairs.
//
// The shape is the other two probes' shape on purpose. A lane loads eight bytes of each operand
// from a buffer the caller lays out lane-major, so a one-hot value at a known buffer position is a
// one-hot at a known lane and byte, and where it appears in the accumulator is the answer.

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
        // No signedness bit: an eight-bit float carries its own sign, and the format of each operand
        // is named by the instruction rather than by a modifier.
        v_wmma_f32_16x16x16_fp8_fp8 v[0:7], v[8:9], v[10:11], v[0:7]
        v_lshlrev_b32 v21, 5, v22
        global_store_dwordx4 v21, v[0:3], s[4:5]
        global_store_dwordx4 v21, v[4:7], s[4:5] offset:16
        s_wait_storecnt 0x0
        s_endpgm
