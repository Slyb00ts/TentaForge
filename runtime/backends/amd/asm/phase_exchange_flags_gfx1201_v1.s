// =============================================================================
// File: phase_exchange_flags_gfx1201_v1.s
// Description: Project-owned gfx1201 body of `exchange_flags_gfx1201_v1.s` called by the persistent program (`phases_gfx1201_v1.s`): its workgroup id read from s92, its end a return through s[102:103], its denormal mode its launched form's.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj phase_exchange_flags_gfx1201_v1.s
// =============================================================================

        .text
        // one wave: the driver calls it from a pair's first wave alone (FLAG_ONE_WAVE)
        // the launched form's denormal mode (its compute_pgm_rsrc1)
        s_denorm_mode 0xc
        // s[4:5] this card's block, s6 the count, s80 the mode, s81 the budget
        s_load_dwordx4 s[4:7], s[0:1], 0x0
        s_load_dwordx2 s[80:81], s[0:1], 0x10
        s_wait_kmcnt 0x0
        s_bitcmp1_b32 s80, 0
        s_cbranch_scc0 .Lno_raise
        // the raise (tenta_tensor_parallel::flags): this card's flag on every peer's block
        s_or_b32 s2, s4, s5
        s_wait_alu 0xfffe
        s_cmp_eq_u32 s2, 0
        s_cbranch_scc1 .Lraise_end
        global_wb scope:SCOPE_SYS
        s_wait_storecnt 0x0
        s_mov_b32 s79, exec_lo
        s_mov_b32 exec_lo, 1
        v_mov_b32 v0, 0
        global_load_b32 v1, v0, s[4:5] offset:20 scope:SCOPE_SYS
        global_load_b32 v2, v0, s[4:5] offset:24 scope:SCOPE_SYS
        s_wait_loadcnt 0x0
        v_readfirstlane_b32 s82, v1
        v_readfirstlane_b32 s78, v2
        s_add_u32 s8, s78, 1
        s_wait_alu 0xfffe
        s_lshl_b32 s8, s8, 6
        s_wait_alu 0xfffe
        v_mov_b32 v3, s8
        v_mov_b32 v4, s6
        s_mov_b32 s3, 0
.Lraise_peer:
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s3, s82
        s_cbranch_scc1 .Lraise_done
        s_cmp_eq_u32 s3, s78
        s_cbranch_scc1 .Lraise_next
        s_lshl_b32 s8, s3, 3
        s_wait_alu 0xfffe
        s_add_u32 s8, s8, 2112
        s_wait_alu 0xfffe
        v_mov_b32 v1, s8
        global_load_b64 v[1:2], v1, s[4:5] scope:SCOPE_SYS
        s_wait_loadcnt 0x0
        v_readfirstlane_b32 s74, v1
        v_readfirstlane_b32 s75, v2
        // the table holds the peer's block as its distance from this one
        s_add_u32 s74, s74, s4
        s_addc_u32 s75, s75, s5
        global_store_b32 v3, v4, s[74:75] scope:SCOPE_SYS
.Lraise_next:
        s_add_u32 s3, s3, 1
        s_branch .Lraise_peer
.Lraise_done:
        s_wait_storecnt 0x0
        s_mov_b32 exec_lo, s79
.Lraise_end:
.Lno_raise:
        s_bitcmp1_b32 s80, 1
        s_cbranch_scc0 .Lno_wait
        // the wait (tenta_tensor_parallel::flags): every peer's flag past the count, then fresh reads
        s_or_b32 s2, s4, s5
        s_wait_alu 0xfffe
        s_cmp_eq_u32 s2, 0
        s_cbranch_scc1 .Lwait_end
        s_mov_b32 s79, exec_lo
        s_mov_b32 exec_lo, 1
        v_mov_b32 v0, 0
        global_load_b32 v1, v0, s[4:5] offset:8 scope:SCOPE_SYS
        global_load_b32 v2, v0, s[4:5] offset:20 scope:SCOPE_SYS
        global_load_b32 v3, v0, s[4:5] offset:24 scope:SCOPE_SYS
        s_wait_loadcnt 0x0
        v_readfirstlane_b32 s2, v1
        s_cmp_lg_u32 s2, 0
        s_cbranch_scc1 .Lwait_done
        v_readfirstlane_b32 s82, v2
        v_readfirstlane_b32 s78, v3
        s_sendmsg_rtn_b64 s[74:75], sendmsg(MSG_RTN_GET_REALTIME)
        s_wait_kmcnt 0x0
        s_add_u32 s74, s74, s81
        s_addc_u32 s75, s75, 0
        s_mov_b32 s3, 0
.Lwait_peer:
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s3, s82
        s_cbranch_scc1 .Lwait_done
        s_cmp_eq_u32 s3, s78
        s_cbranch_scc1 .Lwait_next
        s_add_u32 s2, s3, 1
        s_wait_alu 0xfffe
        s_lshl_b32 s2, s2, 6
        s_wait_alu 0xfffe
        v_mov_b32 v4, s2
        s_mov_b32 s8, 0
.Lwait_poll:
        global_load_b32 v1, v4, s[4:5] scope:SCOPE_SYS
        s_wait_loadcnt 0x0
        v_readfirstlane_b32 s2, v1
        s_sub_u32 s2, s2, s6
        s_wait_alu 0xfffe
        s_cmp_ge_i32 s2, 0
        s_cbranch_scc1 .Lwait_next
        s_add_u32 s8, s8, 1
        s_wait_alu 0xfffe
        s_and_b32 s2, s8, 63
        s_wait_alu 0xfffe
        s_cmp_lg_u32 s2, 0
        s_cbranch_scc1 .Lwait_clock
        // the peer's record, through its block in the table
        s_lshl_b32 s2, s3, 3
        s_wait_alu 0xfffe
        s_add_u32 s2, s2, 2112
        s_wait_alu 0xfffe
        v_mov_b32 v1, s2
        global_load_b64 v[1:2], v1, s[4:5] scope:SCOPE_SYS
        s_wait_loadcnt 0x0
        v_readfirstlane_b32 s76, v1
        v_readfirstlane_b32 s77, v2
        s_add_u32 s76, s76, s4
        s_addc_u32 s77, s77, s5
        global_load_b32 v1, v0, s[76:77] offset:8 scope:SCOPE_SYS
        s_wait_loadcnt 0x0
        v_readfirstlane_b32 s2, v1
        s_cmp_lg_u32 s2, 0
        s_mov_b32 s2, 2
        s_cbranch_scc1 .Lwait_fail
.Lwait_clock:
        s_sendmsg_rtn_b64 s[76:77], sendmsg(MSG_RTN_GET_REALTIME)
        s_wait_kmcnt 0x0
        // a borrow out of deadline - now: the budget has passed
        s_sub_u32 s76, s74, s76
        s_subb_u32 s77, s75, s77
        s_mov_b32 s2, 1
        s_cbranch_scc1 .Lwait_fail
        s_sleep 1
        s_branch .Lwait_poll
.Lwait_next:
        s_add_u32 s3, s3, 1
        s_branch .Lwait_peer
        // the record: the count and the peer first, the code last
.Lwait_fail:
        v_mov_b32 v1, s6
        v_mov_b32 v2, s3
        global_store_b32 v0, v1, s[4:5] offset:12 scope:SCOPE_SYS
        global_store_b32 v0, v2, s[4:5] offset:16 scope:SCOPE_SYS
        s_wait_storecnt 0x0
        s_wait_alu 0xfffe
        v_mov_b32 v1, s2
        global_store_b32 v0, v1, s[4:5] offset:8 scope:SCOPE_SYS
        s_wait_storecnt 0x0
.Lwait_done:
        global_inv scope:SCOPE_SYS
        s_mov_b32 exec_lo, s79
.Lwait_end:
.Lno_wait:
        s_wait_alu 0xf1ff
        s_setpc_b64 s[102:103]
