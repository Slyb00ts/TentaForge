// =============================================================================
// File: gemma4_scale_add_gfx1201_v1.s
// Description: Project-owned gfx1201 scaled sum of Gemma 4 (ADR-0016 amendment of 2026-12-02, slice 5): one lane a value, out = (x + y) * s, or x * s without the add, in binary32 with each operation rounded once; the CPU oracle's bits, denormals kept.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj gemma4_scale_add_gfx1201_v1.s
// =============================================================================

        .text
        // s[4:5] out, s[6:7] x, s[8:9] y, s10 count, s11 s, s12 add
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dword s12, s[0:1], 0x20
        s_wait_kmcnt 0x0
        s_lshl_b32 s13, ttmp9, 8
        v_add_nc_u32 v1, s13, v0
        v_cmp_gt_u32 vcc_lo, s10, v1
        s_and_saveexec_b32 s14, vcc_lo
        s_cbranch_execz .Ls_end
        v_lshlrev_b32 v2, 2, v1
        global_load_dword v3, v2, s[6:7]
        s_cmp_eq_u32 s12, 0
        s_cbranch_scc1 .Ls_scale
        global_load_dword v4, v2, s[8:9]
        s_wait_loadcnt 0x0
        v_add_f32 v3, v3, v4
.Ls_scale:
        s_wait_loadcnt 0x0
        v_mul_f32 v3, s11, v3
        global_store_dword v2, v3, s[4:5]
.Ls_end:
        s_endpgm
