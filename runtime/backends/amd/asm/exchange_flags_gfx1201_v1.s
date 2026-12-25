// =============================================================================
// File: exchange_flags_gfx1201_v1.s
// Description: Project-owned gfx1201 tensor-group handoff: one wave raises this exchange's count on every peer and waits until every peer has raised it into this card's uncached flags, bounded by the real-time clock, writing a sticky failure record instead when the budget passes or a peer failed.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj exchange_flags_gfx1201_v1.s
// =============================================================================

        .text
        // s[4:5] this card's block, s6 the count, s8 the mode, s9 the budget
        s_load_dwordx4 s[4:7], s[0:1], 0x0
        s_load_dwordx2 s[8:9], s[0:1], 0x10
        s_wait_kmcnt 0x0
        s_bitcmp1_b32 s8, 0
        s_cbranch_scc0 .Lno_raise
        // the raise (tenta_tensor_parallel::flags): this card's flag on every peer's block
        s_or_b32 s17, s4, s5
        s_cmp_eq_u32 s17, 0
        s_cbranch_scc1 .Lraise_end
        global_wb scope:SCOPE_SYS
        s_wait_storecnt 0x0
        s_mov_b32 s16, exec_lo
        s_mov_b32 exec_lo, 1
        v_mov_b32 v0, 0
        global_load_b32 v1, v0, s[4:5] offset:20 scope:SCOPE_SYS
        global_load_b32 v2, v0, s[4:5] offset:24 scope:SCOPE_SYS
        s_wait_loadcnt 0x0
        v_readfirstlane_b32 s18, v1
        v_readfirstlane_b32 s19, v2
        s_add_u32 s21, s19, 1
        s_lshl_b32 s21, s21, 6
        v_mov_b32 v3, s21
        v_mov_b32 v4, s6
        s_mov_b32 s20, 0
.Lraise_peer:
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s20, s18
        s_cbranch_scc1 .Lraise_done
        s_cmp_eq_u32 s20, s19
        s_cbranch_scc1 .Lraise_next
        s_lshl_b32 s21, s20, 3
        s_wait_alu 0xfffe
        s_add_u32 s21, s21, 2112
        s_wait_alu 0xfffe
        v_mov_b32 v1, s21
        global_load_b64 v[1:2], v1, s[4:5] scope:SCOPE_SYS
        s_wait_loadcnt 0x0
        v_readfirstlane_b32 s22, v1
        v_readfirstlane_b32 s23, v2
        // the table holds the peer's block as its distance from this one
        s_add_u32 s22, s22, s4
        s_addc_u32 s23, s23, s5
        global_store_b32 v3, v4, s[22:23] scope:SCOPE_SYS
.Lraise_next:
        s_add_u32 s20, s20, 1
        s_branch .Lraise_peer
.Lraise_done:
        s_wait_storecnt 0x0
        s_mov_b32 exec_lo, s16
.Lraise_end:
.Lno_raise:
        s_bitcmp1_b32 s8, 1
        s_cbranch_scc0 .Lno_wait
        // the wait (tenta_tensor_parallel::flags): every peer's flag past the count, then fresh reads
        s_or_b32 s17, s4, s5
        s_cmp_eq_u32 s17, 0
        s_cbranch_scc1 .Lwait_end
        s_mov_b32 s16, exec_lo
        s_mov_b32 exec_lo, 1
        v_mov_b32 v0, 0
        global_load_b32 v1, v0, s[4:5] offset:8 scope:SCOPE_SYS
        global_load_b32 v2, v0, s[4:5] offset:20 scope:SCOPE_SYS
        global_load_b32 v3, v0, s[4:5] offset:24 scope:SCOPE_SYS
        s_wait_loadcnt 0x0
        v_readfirstlane_b32 s17, v1
        s_cmp_lg_u32 s17, 0
        s_cbranch_scc1 .Lwait_done
        v_readfirstlane_b32 s18, v2
        v_readfirstlane_b32 s19, v3
        s_sendmsg_rtn_b64 s[22:23], sendmsg(MSG_RTN_GET_REALTIME)
        s_wait_kmcnt 0x0
        s_add_u32 s22, s22, s9
        s_addc_u32 s23, s23, 0
        s_mov_b32 s20, 0
.Lwait_peer:
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s20, s18
        s_cbranch_scc1 .Lwait_done
        s_cmp_eq_u32 s20, s19
        s_cbranch_scc1 .Lwait_next
        s_add_u32 s17, s20, 1
        s_wait_alu 0xfffe
        s_lshl_b32 s17, s17, 6
        s_wait_alu 0xfffe
        v_mov_b32 v4, s17
        s_mov_b32 s21, 0
.Lwait_poll:
        global_load_b32 v1, v4, s[4:5] scope:SCOPE_SYS
        s_wait_loadcnt 0x0
        v_readfirstlane_b32 s17, v1
        s_sub_u32 s17, s17, s6
        s_wait_alu 0xfffe
        s_cmp_ge_i32 s17, 0
        s_cbranch_scc1 .Lwait_next
        s_add_u32 s21, s21, 1
        s_wait_alu 0xfffe
        s_and_b32 s17, s21, 63
        s_wait_alu 0xfffe
        s_cmp_lg_u32 s17, 0
        s_cbranch_scc1 .Lwait_clock
        // the peer's record, through its block in the table
        s_lshl_b32 s17, s20, 3
        s_wait_alu 0xfffe
        s_add_u32 s17, s17, 2112
        s_wait_alu 0xfffe
        v_mov_b32 v1, s17
        global_load_b64 v[1:2], v1, s[4:5] scope:SCOPE_SYS
        s_wait_loadcnt 0x0
        v_readfirstlane_b32 s24, v1
        v_readfirstlane_b32 s25, v2
        s_add_u32 s24, s24, s4
        s_addc_u32 s25, s25, s5
        global_load_b32 v1, v0, s[24:25] offset:8 scope:SCOPE_SYS
        s_wait_loadcnt 0x0
        v_readfirstlane_b32 s17, v1
        s_cmp_lg_u32 s17, 0
        s_mov_b32 s17, 2
        s_cbranch_scc1 .Lwait_fail
.Lwait_clock:
        s_sendmsg_rtn_b64 s[24:25], sendmsg(MSG_RTN_GET_REALTIME)
        s_wait_kmcnt 0x0
        // a borrow out of deadline - now: the budget has passed
        s_sub_u32 s24, s22, s24
        s_subb_u32 s25, s23, s25
        s_mov_b32 s17, 1
        s_cbranch_scc1 .Lwait_fail
        s_sleep 1
        s_branch .Lwait_poll
.Lwait_next:
        s_add_u32 s20, s20, 1
        s_branch .Lwait_peer
        // the record: the count and the peer first, the code last
.Lwait_fail:
        v_mov_b32 v1, s6
        v_mov_b32 v2, s20
        global_store_b32 v0, v1, s[4:5] offset:12 scope:SCOPE_SYS
        global_store_b32 v0, v2, s[4:5] offset:16 scope:SCOPE_SYS
        s_wait_storecnt 0x0
        s_wait_alu 0xfffe
        v_mov_b32 v1, s17
        global_store_b32 v0, v1, s[4:5] offset:8 scope:SCOPE_SYS
        s_wait_storecnt 0x0
.Lwait_done:
        global_inv scope:SCOPE_SYS
        s_mov_b32 exec_lo, s16
.Lwait_end:
.Lno_wait:
        s_endpgm
