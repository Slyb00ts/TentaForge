// =============================================================================
// File: wmma_throughput_gfx1201_v1.s
// Description: gfx1201 INT8 WMMA issue-rate probe running four independent accumulator chains so the measurement reflects throughput rather than accumulator latency.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj wmma_throughput_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_waitcnt lgkmcnt(0)
        v_mov_b32 v40, v0
        v_and_b32 v41, 31, v40
        v_lshlrev_b32 v20, 3, v41
        global_load_dwordx2 v[8:9], v20, s[6:7]
        global_load_dwordx2 v[10:11], v20, s[8:9]
        v_mov_b32 v48, 0
        v_mov_b32 v49, 0
        v_mov_b32 v50, 0
        v_mov_b32 v51, 0
        v_mov_b32 v52, 0
        v_mov_b32 v53, 0
        v_mov_b32 v54, 0
        v_mov_b32 v55, 0
        v_mov_b32 v56, 0
        v_mov_b32 v57, 0
        v_mov_b32 v58, 0
        v_mov_b32 v59, 0
        v_mov_b32 v60, 0
        v_mov_b32 v61, 0
        v_mov_b32 v62, 0
        v_mov_b32 v63, 0
        v_mov_b32 v64, 0
        v_mov_b32 v65, 0
        v_mov_b32 v66, 0
        v_mov_b32 v67, 0
        v_mov_b32 v68, 0
        v_mov_b32 v69, 0
        v_mov_b32 v70, 0
        v_mov_b32 v71, 0
        v_mov_b32 v72, 0
        v_mov_b32 v73, 0
        v_mov_b32 v74, 0
        v_mov_b32 v75, 0
        v_mov_b32 v76, 0
        v_mov_b32 v77, 0
        v_mov_b32 v78, 0
        v_mov_b32 v79, 0
        s_waitcnt vmcnt(0)
        s_mov_b32 s12, 0
.Lloop:
        v_wmma_i32_16x16x16_iu8 v[48:55], v[8:9], v[10:11], v[48:55] neg_lo:[0,1,0]
        v_wmma_i32_16x16x16_iu8 v[56:63], v[8:9], v[10:11], v[56:63] neg_lo:[0,1,0]
        v_wmma_i32_16x16x16_iu8 v[64:71], v[8:9], v[10:11], v[64:71] neg_lo:[0,1,0]
        v_wmma_i32_16x16x16_iu8 v[72:79], v[8:9], v[10:11], v[72:79] neg_lo:[0,1,0]
        s_add_u32 s12, s12, 1
        s_cmp_lt_u32 s12, s10
        s_cbranch_scc1 .Lloop
        v_add_u32 v48, v48, v56
        v_add_u32 v49, v49, v64
        v_add_u32 v50, v50, v72
        v_lshlrev_b32 v21, 4, v41
        v_cmp_eq_u32_e32 vcc_lo, 0, v40
        s_and_saveexec_b32 s13, vcc_lo
        global_store_dwordx4 v21, v[48:51], s[4:5]
        s_waitcnt vmcnt(0)
        s_mov_b32 exec_lo, s13
        s_endpgm
