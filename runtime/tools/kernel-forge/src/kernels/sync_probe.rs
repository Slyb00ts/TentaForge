// =============================================================================
// File: sync_probe.rs
// Description: The persistent-kernel road's stage 0 probe (the pair decode series of 2026-12-17): one program whose
//              mode word picks a one-way flag ping-pong between two cards' uncached words or a barrier over every
//              resident workgroup of a grid, each timed by the real-time clock across its rounds. A diagnostic's
//              program, held by `kernels::sync_probe_device_tests`; no served plan names it.
// Example: kernel-forge --emit sync-probe backends/amd/asm backends/amd/src/emitter sync_probe
// =============================================================================

use crate::asm::Source;

/// **The rounds a probe runs before it starts its clock**: the other card's dispatch, or the grid's last workgroup,
/// may start later than the first; the clock covers only the rounds after these.
pub const WARM_ROUNDS: u32 = 64;

/// **The polls one wait takes before the probe gives up**: a peer that never opened or submitted, or a workgroup that
/// never became resident, leaves the probe's waits to end here, its clock words the [`STRANDED`] mark, never a card
/// spinning for ever.
pub const WAIT_POLLS: u32 = 1 << 24;

/// The clock's first word a probe whose wait gave up writes (no real-time clock reads it).
pub const STRANDED: u32 = u32::MAX;

/// **The probe** (one wave a workgroup, lane zero alone): arguments `+0` the word this card's waits read (a flag word
/// of uncached memory, or the barrier's counter, zero at the start), `+8` the peer's flag word (the ping-pong's), `+16`
/// the rounds, `+20` the mode (bit 0 this card's rank in the ping-pong, bit 8 the barrier), `+24` the host words the
/// first workgroup writes the clock into (its value after [`WARM_ROUNDS`] rounds and after the last), `+32` the
/// workgroups of the grid (the barrier's).
///
/// The ping-pong: round `i` (from one), rank zero raises `i` into the peer's word and waits until its own word holds
/// `i`; rank one waits for `i` and then raises it, so a round is two one-way flags. The barrier: round `k`, every
/// workgroup releases at device scope, adds one to the counter, waits until it holds `k · workgroups` and acquires.
/// Every wait gives up after [`WAIT_POLLS`] polls, and the probe then ends with its first clock word [`STRANDED`].
pub fn write() -> String {
    let mut out = Source::new(
        "sync_probe_gfx1201_v1.s",
        "Project-owned gfx1201 stage 0 probe of the persistent-kernel road: a one-way flag ping-pong between two cards' uncached words, or a barrier over every resident workgroup of a grid, timed by the real-time clock across its rounds.",
    );
    out.comment("s[4:5] the own word, s[6:7] the peer's, s8 the rounds, s9 the mode, s[10:11] the clock words, s12 the grid");
    out.line("s_load_dwordx8 s[4:11], s[0:1], 0x0");
    out.line("s_load_dword s12, s[0:1], 0x20");
    out.line("s_wait_kmcnt 0x0");
    out.line("s_mov_b32 s13, ttmp9");
    out.line("s_mov_b32 exec_lo, 1");
    out.line("v_mov_b32 v0, 0");
    out.line("v_mov_b32 v1, 1");
    out.line("s_mov_b32 s20, 1");
    out.line("s_mov_b64 s[22:23], 0");
    out.line("s_cmp_eq_u32 s8, 0");
    out.line("s_cbranch_scc1 .Lend");
    out.line("s_bitcmp1_b32 s9, 8");
    out.line("s_cbranch_scc1 .Lbarrier");
    // the ping-pong
    out.label(".Lround");
    out.line("s_bitcmp1_b32 s9, 0");
    out.line("s_cbranch_scc1 .Lwait");
    out.line("v_mov_b32 v2, s20");
    out.line("global_store_b32 v0, v2, s[6:7] scope:SCOPE_SYS");
    out.line("s_wait_storecnt 0x0");
    out.label(".Lwait");
    out.line("s_mov_b32 s26, 0");
    out.label(".Lpoll");
    out.line("global_load_b32 v3, v0, s[4:5] scope:SCOPE_SYS");
    out.line("s_wait_loadcnt 0x0");
    out.line("v_readfirstlane_b32 s21, v3");
    out.line("s_cmp_ge_u32 s21, s20");
    out.line("s_cbranch_scc1 .Lmet");
    out.line("s_add_u32 s26, s26, 1");
    out.line(&format!("s_cmp_lt_u32 s26, {WAIT_POLLS:#x}"));
    out.line("s_cbranch_scc1 .Lpoll");
    out.line("s_branch .Lstranded");
    out.label(".Lmet");
    out.line("s_bitcmp1_b32 s9, 0");
    out.line("s_cbranch_scc0 .Lraised");
    out.line("v_mov_b32 v2, s20");
    out.line("global_store_b32 v0, v2, s[6:7] scope:SCOPE_SYS");
    out.line("s_wait_storecnt 0x0");
    out.label(".Lraised");
    out.line(&format!("s_cmp_eq_u32 s20, {WARM_ROUNDS}"));
    out.line("s_cbranch_scc0 .Lnext");
    out.line("s_sendmsg_rtn_b64 s[22:23], sendmsg(MSG_RTN_GET_REALTIME)");
    out.line("s_wait_kmcnt 0x0");
    out.label(".Lnext");
    out.line("s_add_u32 s20, s20, 1");
    out.line("s_cmp_le_u32 s20, s8");
    out.line("s_cbranch_scc1 .Lround");
    out.line("s_branch .Lend");
    // the barrier
    out.label(".Lbarrier");
    out.line("s_mov_b32 s24, s12");
    out.label(".Larrive");
    out.line("global_wb scope:SCOPE_DEV");
    out.line("s_wait_storecnt 0x0");
    out.line("global_atomic_add_u32 v0, v1, s[4:5] scope:SCOPE_DEV");
    out.line("s_mov_b32 s26, 0");
    out.label(".Lspin");
    out.line("global_load_b32 v3, v0, s[4:5] scope:SCOPE_DEV");
    out.line("s_wait_loadcnt 0x0");
    out.line("v_readfirstlane_b32 s21, v3");
    out.line("s_cmp_ge_u32 s21, s24");
    out.line("s_cbranch_scc1 .Lspun");
    out.line("s_add_u32 s26, s26, 1");
    out.line(&format!("s_cmp_lt_u32 s26, {WAIT_POLLS:#x}"));
    out.line("s_cbranch_scc1 .Lspin");
    out.line("s_branch .Lstranded");
    out.label(".Lspun");
    out.line("global_inv scope:SCOPE_DEV");
    out.line(&format!("s_cmp_eq_u32 s20, {WARM_ROUNDS}"));
    out.line("s_cbranch_scc0 .Lcounted");
    out.line("s_sendmsg_rtn_b64 s[22:23], sendmsg(MSG_RTN_GET_REALTIME)");
    out.line("s_wait_kmcnt 0x0");
    out.label(".Lcounted");
    out.line("s_add_u32 s24, s24, s12");
    out.line("s_add_u32 s20, s20, 1");
    out.line("s_cmp_le_u32 s20, s8");
    out.line("s_cbranch_scc1 .Larrive");
    out.line("s_branch .Lend");
    out.comment("a wait that gave up: the clock's first word is the stranded mark");
    out.label(".Lstranded");
    out.line(&format!("s_mov_b32 s22, {STRANDED:#x}"));
    out.line(&format!("s_mov_b32 s23, {STRANDED:#x}"));
    out.label(".Lend");
    out.comment("the first workgroup writes the clock after the warm rounds and after the last");
    out.line("s_cmp_eq_u32 s13, 0");
    out.line("s_cbranch_scc0 .Ldone");
    out.line("s_sendmsg_rtn_b64 s[24:25], sendmsg(MSG_RTN_GET_REALTIME)");
    out.line("s_wait_kmcnt 0x0");
    out.line("v_mov_b32 v4, s22");
    out.line("v_mov_b32 v5, s23");
    out.line("v_mov_b32 v6, s24");
    out.line("v_mov_b32 v7, s25");
    out.line("global_store_b128 v0, v[4:7], s[10:11] scope:SCOPE_SYS");
    out.line("s_wait_storecnt 0x0");
    out.label(".Ldone");
    out.line("s_endpgm");
    out.finish()
}
