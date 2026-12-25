// =============================================================================
// File: sync_probe_gfx1201_v1.s
// Description: Project-owned gfx1201 stage 0 probe of the persistent-kernel road: a one-way flag ping-pong between two cards' uncached words, or a barrier over every resident workgroup of a grid, timed by the real-time clock across its rounds.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj sync_probe_gfx1201_v1.s
// =============================================================================

        .text
        // s[4:5] the own word, s[6:7] the peer's, s8 the rounds, s9 the mode, s[10:11] the clock words, s12 the grid
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dword s12, s[0:1], 0x20
        s_wait_kmcnt 0x0
        s_mov_b32 s13, ttmp9
        s_mov_b32 exec_lo, 1
        v_mov_b32 v0, 0
        v_mov_b32 v1, 1
        s_mov_b32 s20, 1
        s_mov_b64 s[22:23], 0
        s_cmp_eq_u32 s8, 0
        s_cbranch_scc1 .Lend
        s_bitcmp1_b32 s9, 8
        s_cbranch_scc1 .Lbarrier
.Lround:
        s_bitcmp1_b32 s9, 0
        s_cbranch_scc1 .Lwait
        v_mov_b32 v2, s20
        global_store_b32 v0, v2, s[6:7] scope:SCOPE_SYS
        s_wait_storecnt 0x0
.Lwait:
        s_mov_b32 s26, 0
.Lpoll:
        global_load_b32 v3, v0, s[4:5] scope:SCOPE_SYS
        s_wait_loadcnt 0x0
        v_readfirstlane_b32 s21, v3
        s_cmp_ge_u32 s21, s20
        s_cbranch_scc1 .Lmet
        s_add_u32 s26, s26, 1
        s_cmp_lt_u32 s26, 0x1000000
        s_cbranch_scc1 .Lpoll
        s_branch .Lstranded
.Lmet:
        s_bitcmp1_b32 s9, 0
        s_cbranch_scc0 .Lraised
        v_mov_b32 v2, s20
        global_store_b32 v0, v2, s[6:7] scope:SCOPE_SYS
        s_wait_storecnt 0x0
.Lraised:
        s_cmp_eq_u32 s20, 64
        s_cbranch_scc0 .Lnext
        s_sendmsg_rtn_b64 s[22:23], sendmsg(MSG_RTN_GET_REALTIME)
        s_wait_kmcnt 0x0
.Lnext:
        s_add_u32 s20, s20, 1
        s_wait_alu 0xfffe
        s_cmp_le_u32 s20, s8
        s_cbranch_scc1 .Lround
        s_branch .Lend
.Lbarrier:
        s_mov_b32 s24, s12
.Larrive:
        global_wb scope:SCOPE_DEV
        s_wait_storecnt 0x0
        global_atomic_add_u32 v0, v1, s[4:5] scope:SCOPE_DEV
        s_mov_b32 s26, 0
.Lspin:
        global_load_b32 v3, v0, s[4:5] scope:SCOPE_DEV
        s_wait_loadcnt 0x0
        v_readfirstlane_b32 s21, v3
        s_cmp_ge_u32 s21, s24
        s_cbranch_scc1 .Lspun
        s_add_u32 s26, s26, 1
        s_cmp_lt_u32 s26, 0x1000000
        s_cbranch_scc1 .Lspin
        s_branch .Lstranded
.Lspun:
        global_inv scope:SCOPE_DEV
        s_cmp_eq_u32 s20, 64
        s_cbranch_scc0 .Lcounted
        s_sendmsg_rtn_b64 s[22:23], sendmsg(MSG_RTN_GET_REALTIME)
        s_wait_kmcnt 0x0
.Lcounted:
        s_add_u32 s24, s24, s12
        s_add_u32 s20, s20, 1
        s_cmp_le_u32 s20, s8
        s_cbranch_scc1 .Larrive
        s_branch .Lend
        // a wait that gave up: the clock's first word is the stranded mark
.Lstranded:
        s_mov_b32 s22, 0xffffffff
        s_mov_b32 s23, 0xffffffff
.Lend:
        // the first workgroup writes the clock after the warm rounds and after the last
        s_cmp_eq_u32 s13, 0
        s_cbranch_scc0 .Ldone
        s_sendmsg_rtn_b64 s[24:25], sendmsg(MSG_RTN_GET_REALTIME)
        s_wait_kmcnt 0x0
        v_mov_b32 v4, s22
        v_mov_b32 v5, s23
        v_mov_b32 v6, s24
        v_mov_b32 v7, s25
        global_store_b128 v0, v[4:7], s[10:11] scope:SCOPE_SYS
        s_wait_storecnt 0x0
.Ldone:
        s_endpgm
