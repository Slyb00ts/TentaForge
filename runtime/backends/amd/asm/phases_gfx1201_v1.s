// =============================================================================
// File: phases_gfx1201_v1.s
// Description: Project-owned gfx1201 persistent program: one grid of resident workgroups walks a phase table, each phase a launched program's body called in place over that program's workgroups, a grid barrier where the launched plan waited.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj phases_gfx1201_v1.s
// =============================================================================

        .text
        // launched as the card's resident grid of 512-thread workgroups (a power of two), every one resident at once
        // s[90:91] the table, s104 the phases, s98 the grid, s94 this workgroup, s95 its pair of waves;
        // no vector instruction reads a register from s92 on, s[0:1] or s[74:89] (guard::QUIET): what the loop
        // counts with lies there, so no body before it asks for a guard
        s_load_b64 s[90:91], s[0:1], 0x0
        s_load_b32 s104, s[0:1], 0x8
        s_load_b32 s98, s[0:1], 0xc
        s_mov_b32 s94, ttmp9
        v_mov_b32 v184, v0
        s_mov_b64 s[2:3], s[0:1]
        v_mov_b32 v185, s2
        v_mov_b32 v186, s3
        v_readfirstlane_b32 s95, v0
        s_lshr_b32 s95, s95, 6
        s_wait_kmcnt 0x0
        s_mov_b32 s96, 0
        s_add_u32 s100, s90, 64
        s_addc_u32 s101, s91, 0
.Lphase:
        s_cmp_ge_u32 s96, s104
        s_cbranch_scc1 .Lexit
        // s99 the phase's workgroups, s97 its flags
        s_load_b64 s[76:77], s[100:101], 0x8
        s_wait_kmcnt 0x0
        s_mov_b32 s99, s76
        s_mov_b32 s97, s77
        s_bitcmp1_b32 s97, 1
        s_cbranch_scc0 .Lmet
        s_mov_b32 exec_lo, -1
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        global_wb scope:SCOPE_DEV
        s_wait_storecnt 0x0
        s_barrier_signal -1
        s_barrier_wait 0xffff
        // the first wave arrives for the workgroup
        v_readfirstlane_b32 s76, v184
        s_cmp_lg_u32 s76, 0
        s_cbranch_scc1 .Larrived
        s_mov_b32 exec_lo, 1
        v_mov_b32 v1, 0
        v_mov_b32 v2, 1
        global_atomic_add_u32 v3, v1, v2, s[90:91] th:TH_ATOMIC_RETURN scope:SCOPE_DEV
        s_wait_loadcnt 0x0
        v_readfirstlane_b32 s76, v3
        // the round's end: (old & !(grid - 1)) + grid
        s_sub_u32 s77, s98, 1
        s_and_not1_b32 s76, s76, s77
        s_add_u32 s76, s76, s98
        // the wait is bounded: every few polls the record, a failure there ending it; past the bound the
        // barrier records its own failure (the phase, then the code) and goes on
        s_mov_b32 s78, 0
.Lspin:
        global_load_b32 v3, v1, s[90:91] scope:SCOPE_DEV
        s_wait_loadcnt 0x0
        v_readfirstlane_b32 s77, v3
        s_sub_u32 s77, s77, s76
        s_cmp_lt_i32 s77, 0
        s_cbranch_scc0 .Lround
        s_add_u32 s78, s78, 1
        s_and_b32 s79, s78, 63
        s_cmp_lg_u32 s79, 0
        s_cbranch_scc1 .Lspin
        v_readfirstlane_b32 s6, v185
        v_readfirstlane_b32 s7, v186
        s_load_b64 s[6:7], s[6:7], 0x10
        s_wait_kmcnt 0x0
        global_load_b32 v3, v1, s[6:7] offset:0 scope:SCOPE_SYS
        s_wait_loadcnt 0x0
        v_readfirstlane_b32 s79, v3
        s_cmp_lg_u32 s79, 0
        s_cbranch_scc1 .Lround
        s_cmp_lt_u32 s78, 0x1000000
        s_cbranch_scc1 .Lspin
        s_mov_b32 s2, s96
        s_wait_alu 0xfffe
        v_mov_b32 v3, s2
        global_store_b32 v1, v3, s[6:7] offset:4 scope:SCOPE_SYS
        s_wait_storecnt 0x0
        v_mov_b32 v3, 1
        global_store_b32 v1, v3, s[6:7] offset:0 scope:SCOPE_SYS
        s_wait_storecnt 0x0
.Lround:
        s_mov_b32 exec_lo, -1
.Larrived:
        s_barrier_signal -1
        s_barrier_wait 0xffff
        global_inv scope:SCOPE_DEV
        s_dcache_inv
        s_wait_loadcnt 0x0
        s_wait_kmcnt 0x0
.Lmet:
        // a narrow body: (pair * grid + workgroup - base) mod eight grids, a step of eight grids;
        // a wide one: (workgroup - base) mod the grid, a step of the grid
        s_lshr_b32 s77, s97, 16
        s_bitcmp1_b32 s97, 0
        s_cbranch_scc1 .Lwide
        s_mul_i32 s92, s95, s98
        s_add_u32 s92, s92, s94
        s_lshl_b32 s105, s98, 3
        s_mul_i32 s93, s95, 3072
        s_branch .Lplaced
.Lwide:
        s_mov_b32 s92, s94
        s_mov_b32 s105, s98
        s_mov_b32 s93, 0
.Lplaced:
        s_sub_u32 s92, s92, s77
        s_sub_u32 s76, s105, 1
        s_and_b32 s92, s92, s76
.Lsweep:
        s_cmp_ge_u32 s92, s99
        s_cbranch_scc1 .Lswept
        // every lane, whatever mask the last body returned with (a body may end with one lane on)
        s_mov_b32 exec_lo, -1
        // the phase's argument block: table + entries + phases * entry + phase * block
        s_mul_i32 s76, s96, 192
        s_mul_i32 s77, s104, 16
        s_add_u32 s76, s76, s77
        s_add_u32 s76, s76, 64
        s_add_u32 s0, s90, s76
        s_addc_u32 s1, s91, 0
        // or the driver's own words, at the flags' offset
        s_bitcmp1_b32 s97, 2
        s_cbranch_scc0 .Ltabled
        v_readfirstlane_b32 s0, v185
        v_readfirstlane_b32 s1, v186
        s_lshr_b32 s76, s97, 8
        s_and_b32 s76, s76, 0xff
        s_lshl_b32 s76, s76, 3
        s_add_u32 s0, s0, s76
        s_addc_u32 s1, s1, 0
.Ltabled:
        s_load_b64 s[86:87], s[100:101], 0x0
        s_bitcmp1_b32 s97, 0
        s_cbranch_scc1 .Lwhole
        v_and_b32 v0, 63, v184
        // a one-wave body: the pair's second wave skips the call
        s_bitcmp1_b32 s97, 3
        s_cbranch_scc0 .Lcall
        s_mov_b32 exec_lo, -1
        v_readfirstlane_b32 s76, v184
        s_bitcmp1_b32 s76, 5
        s_cbranch_scc1 .Litem
        s_branch .Lcall
.Lwhole:
        v_mov_b32 v0, v184
        // a body of fewer threads: the pairs of waves past its live pairs are called with no lane on
        s_bfe_u32 s76, s97, 0x40004
        s_cmp_eq_u32 s76, 0
        s_cbranch_scc1 .Lcall
        v_readfirstlane_b32 s77, v184
        s_lshr_b32 s77, s77, 6
        s_cmp_lt_u32 s77, s76
        s_cbranch_scc1 .Lcall
        s_mov_b32 exec_lo, 0
        s_wait_kmcnt 0x0
        s_wait_alu 0xf1ff
        s_swappc_b64 s[102:103], s[86:87]
        s_branch .Litem
.Lcall:
        s_mov_b32 exec_lo, -1
        s_wait_kmcnt 0x0
        s_wait_alu 0xf1ff
        s_swappc_b64 s[102:103], s[86:87]
        // a one-wave call counted in the record
        s_bitcmp1_b32 s97, 3
        s_cbranch_scc0 .Litem
        s_mov_b32 exec_lo, 1
        v_readfirstlane_b32 s0, v185
        v_readfirstlane_b32 s1, v186
        s_load_b64 s[2:3], s[0:1], 0x10
        v_mov_b32 v1, 0
        v_mov_b32 v2, 1
        s_wait_kmcnt 0x0
        global_atomic_add_u32 v1, v2, s[2:3] offset:8 scope:SCOPE_DEV
.Litem:
        s_add_u32 s92, s92, s105
        s_branch .Lsweep
.Lswept:
        s_add_u32 s96, s96, 1
        s_add_u32 s100, s100, 16
        s_addc_u32 s101, s101, 0
        s_branch .Lphase
.Lexit:
        s_endpgm
