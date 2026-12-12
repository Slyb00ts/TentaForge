// =============================================================================
// File: exchange_flags.rs
// Description: A tensor group's in-kernel handoff (`tenta_tensor_parallel::flags`): one wave that raises a
//              segment's exchange on every peer and waits for every peer's, a dispatch of its own at the
//              segment's end in place of the barrier packet that cut the queue.
// Example: kernel-forge --emit exchange-flags backends/amd/asm backends/amd/src/emitter exchange_flags
// =============================================================================

use crate::asm::Source;

/// **Polls of a flag between two reads of its peer's failure record**: a peer's record is a read across the bus, so
/// the wait reads it once every this many polls of its own flag rather than every poll.
const FAILURE_POLLS: u32 = 64;

/// **The handoff as a dispatch of its own** (a segment's end): the raise and the wait in one wave, by the mode word's
/// bits (bit 0 the raise, bit 1 the wait).
///
/// Arguments: this card's block at `+0`, the count at `+8` (`tenta_tensor_parallel::flags::HandoffWords`), the mode
/// at `+16`, the wait's budget in ticks of the real-time clock at `+20`.
pub fn write() -> String {
    let mut out = Source::new(
        "exchange_flags_gfx1201_v1.s",
        "Project-owned gfx1201 tensor-group handoff: one wave raises this exchange's count on every peer and waits until every peer has raised it into this card's uncached flags, bounded by the real-time clock, writing a sticky failure record instead when the budget passes or a peer failed.",
    );
    out.comment("s[4:5] this card's block, s6 the count, s8 the mode, s9 the budget");
    out.line("s_load_dwordx4 s[4:7], s[0:1], 0x0");
    out.line("s_load_dwordx2 s[8:9], s[0:1], 0x10");
    out.line("s_waitcnt lgkmcnt(0)");
    let registers = Registers {
        block: 4,
        count: 6,
        budget: 9,
        scalars: 16,
        vectors: 0,
    };
    out.line("s_bitcmp1_b32 s8, 0");
    out.line("s_cbranch_scc0 .Lno_raise");
    raise(&mut out, registers);
    out.label(".Lno_raise");
    out.line("s_bitcmp1_b32 s8, 1");
    out.line("s_cbranch_scc0 .Lno_wait");
    wait(&mut out, registers);
    out.label(".Lno_wait");
    out.line("s_endpgm");
    out.finish()
}

/// The block's words the program reads (`tenta_tensor_parallel::flags`).
const RANKS: u32 = 20;
const OWN_RANK: u32 = 24;
const PEER_TABLE: u32 = 64 * 33;

/// **The registers a part of the handoff is given**: the block's pair, the count's and the budget's registers, ten
/// scalar registers from an even `scalars` and six vector registers from `vectors`, all free where it runs.
#[derive(Clone, Copy, Debug)]
struct Registers {
    /// The first of the block's two scalar registers.
    block: usize,
    count: usize,
    /// The wait's budget in ticks of the real-time clock.
    budget: usize,
    scalars: usize,
    vectors: usize,
}

/// **The raise** (after the copies into the peers' slots, which it writes back at system scope first): stores `count` into this card's flag on every peer's block, through the block's table, reading nothing
/// but the group's size and this card's rank before it, as vLLM's one-stage all-reduce stores its flag. Nothing runs
/// where the block is zero. The failure record is the wait's alone: a card whose wait failed raises still, and its
/// host fences the group by the record once the step ends. Every lane's work is the first lane's; the wave's
/// execution mask is restored at its end.
fn raise(out: &mut Source, registers: Registers) {
    let Registers {
        block,
        count,
        scalars: s,
        vectors: v,
        ..
    } = registers;
    let blk = format!("s[{}:{}]", block, block + 1);
    out.comment("the raise (tenta_tensor_parallel::flags): this card's flag on every peer's block");
    out.line(&format!("s_or_b32 s{}, s{block}, s{}", s + 1, block + 1));
    out.line(&format!("s_cmp_eq_u32 s{}, 0", s + 1));
    out.line("s_cbranch_scc1 .Lraise_end");
    // **the raise's own release** (the review of `8cadc9756`, M1 and M3): the handoff keeps its packet's barrier, so
    // every packet before it has ended, and their writes into the peers' slots leave this card's caches here, at
    // system scope, before any flag announces them, on every road that publishes the handoff (whatever its packet's
    // release, and whichever earlier copy finished last)
    out.line("global_wb scope:SCOPE_SYS");
    out.line("s_wait_storecnt 0x0");
    out.line(&format!("s_mov_b32 s{s}, exec_lo"));
    out.line("s_mov_b32 exec_lo, 1");
    out.line(&format!("v_mov_b32 v{v}, 0"));
    out.line(&format!(
        "global_load_b32 v{}, v{v}, {blk} offset:{RANKS} scope:SCOPE_SYS",
        v + 1
    ));
    out.line(&format!(
        "global_load_b32 v{}, v{v}, {blk} offset:{OWN_RANK} scope:SCOPE_SYS",
        v + 2
    ));
    out.line("s_wait_loadcnt 0x0");
    // s+2 the ranks, s+3 this card's rank, s+4 the rank walked, s+6..s+7 a peer's block
    out.line(&format!("v_readfirstlane_b32 s{}, v{}", s + 2, v + 1));
    out.line(&format!("v_readfirstlane_b32 s{}, v{}", s + 3, v + 2));
    out.line(&format!("s_add_u32 s{}, s{}, 1", s + 5, s + 3));
    out.line(&format!("s_lshl_b32 s{0}, s{0}, 6", s + 5));
    out.line(&format!("v_mov_b32 v{}, s{}", v + 3, s + 5));
    out.line(&format!("v_mov_b32 v{}, s{count}", v + 4));
    out.line(&format!("s_mov_b32 s{}, 0", s + 4));
    out.label(".Lraise_peer");
    out.line(&format!("s_cmp_ge_u32 s{}, s{}", s + 4, s + 2));
    out.line("s_cbranch_scc1 .Lraise_done");
    out.line(&format!("s_cmp_eq_u32 s{}, s{}", s + 4, s + 3));
    out.line("s_cbranch_scc1 .Lraise_next");
    out.line(&format!("s_lshl_b32 s{}, s{}, 3", s + 5, s + 4));
    out.line(&format!("s_add_u32 s{0}, s{0}, {PEER_TABLE}", s + 5));
    out.line(&format!("v_mov_b32 v{}, s{}", v + 1, s + 5));
    out.line(&format!(
        "global_load_b64 v[{}:{}], v{}, {blk} scope:SCOPE_SYS",
        v + 1,
        v + 2,
        v + 1
    ));
    out.line("s_wait_loadcnt 0x0");
    out.line(&format!("v_readfirstlane_b32 s{}, v{}", s + 6, v + 1));
    out.line(&format!("v_readfirstlane_b32 s{}, v{}", s + 7, v + 2));
    out.comment("the table holds the peer's block as its distance from this one");
    out.line(&format!("s_add_u32 s{0}, s{0}, s{block}", s + 6));
    out.line(&format!("s_addc_u32 s{0}, s{0}, s{1}", s + 7, block + 1));
    out.line(&format!(
        "global_store_b32 v{}, v{}, s[{}:{}] scope:SCOPE_SYS",
        v + 3,
        v + 4,
        s + 6,
        s + 7
    ));
    out.label(".Lraise_next");
    out.line(&format!("s_add_u32 s{0}, s{0}, 1", s + 4));
    out.line("s_branch .Lraise_peer");
    out.label(".Lraise_done");
    out.line("s_wait_storecnt 0x0");
    out.line(&format!("s_mov_b32 exec_lo, s{s}"));
    out.label(".Lraise_end");
}

/// **The wait** (before the segment that reads the peers' slots): this wave waits until the
/// flag every peer raises into this card's block has passed `count`, in rank order, then invalidates its caches at
/// system scope. A failure record standing ends it at once; a peer's record (read every [`FAILURE_POLLS`] polls of
/// its flag) or the budget's ticks of the real-time clock writes this card's record (the count and the peer, then
/// the code: 2 a failed peer, 1 the budget) and ends it. A wave whose wait failed reads whatever its slots hold: the
/// host fences the step by the record before anything it wrote is read. Nothing runs where the block is zero.
fn wait(out: &mut Source, registers: Registers) {
    let Registers {
        block,
        count,
        budget,
        scalars: s,
        vectors: v,
    } = registers;
    let blk = format!("s[{}:{}]", block, block + 1);
    let end = ".Lwait_end";
    let done = ".Lwait_done";
    let looped = ".Lwait_peer";
    let poll = ".Lwait_poll";
    let clock = ".Lwait_clock";
    let next = ".Lwait_next";
    let fail = ".Lwait_fail";
    out.comment("the wait (tenta_tensor_parallel::flags): every peer's flag past the count, then fresh reads");
    out.line(&format!("s_or_b32 s{}, s{block}, s{}", s + 1, block + 1));
    out.line(&format!("s_cmp_eq_u32 s{}, 0", s + 1));
    out.line(&format!("s_cbranch_scc1 {end}"));
    out.line(&format!("s_mov_b32 s{s}, exec_lo"));
    out.line("s_mov_b32 exec_lo, 1");
    out.line(&format!("v_mov_b32 v{v}, 0"));
    out.line(&format!(
        "global_load_b32 v{}, v{v}, {blk} offset:8 scope:SCOPE_SYS",
        v + 1
    ));
    out.line(&format!(
        "global_load_b32 v{}, v{v}, {blk} offset:{RANKS} scope:SCOPE_SYS",
        v + 2
    ));
    out.line(&format!(
        "global_load_b32 v{}, v{v}, {blk} offset:{OWN_RANK} scope:SCOPE_SYS",
        v + 3
    ));
    out.line("s_wait_loadcnt 0x0");
    out.line(&format!("v_readfirstlane_b32 s{}, v{}", s + 1, v + 1));
    out.line(&format!("s_cmp_lg_u32 s{}, 0", s + 1));
    out.line(&format!("s_cbranch_scc1 {done}"));
    // s+2 the ranks, s+3 this card's rank, s+4 the rank walked, s+5 the polls, s[6:7] the deadline, s[8:9] now
    out.line(&format!("v_readfirstlane_b32 s{}, v{}", s + 2, v + 2));
    out.line(&format!("v_readfirstlane_b32 s{}, v{}", s + 3, v + 3));
    out.line(&format!(
        "s_sendmsg_rtn_b64 s[{}:{}], sendmsg(MSG_RTN_GET_REALTIME)",
        s + 6,
        s + 7
    ));
    out.line("s_wait_kmcnt 0x0");
    out.line(&format!("s_add_u32 s{0}, s{0}, s{budget}", s + 6));
    out.line(&format!("s_addc_u32 s{0}, s{0}, 0", s + 7));
    out.line(&format!("s_mov_b32 s{}, 0", s + 4));
    out.label(looped);
    out.line(&format!("s_cmp_ge_u32 s{}, s{}", s + 4, s + 2));
    out.line(&format!("s_cbranch_scc1 {done}"));
    out.line(&format!("s_cmp_eq_u32 s{}, s{}", s + 4, s + 3));
    out.line(&format!("s_cbranch_scc1 {next}"));
    out.line(&format!("s_add_u32 s{}, s{}, 1", s + 1, s + 4));
    out.line(&format!("s_lshl_b32 s{0}, s{0}, 6", s + 1));
    out.line(&format!("v_mov_b32 v{}, s{}", v + 4, s + 1));
    out.line(&format!("s_mov_b32 s{}, 0", s + 5));
    out.label(poll);
    out.line(&format!(
        "global_load_b32 v{}, v{}, {blk} scope:SCOPE_SYS",
        v + 1,
        v + 4
    ));
    out.line("s_wait_loadcnt 0x0");
    out.line(&format!("v_readfirstlane_b32 s{}, v{}", s + 1, v + 1));
    out.line(&format!("s_sub_u32 s{0}, s{0}, s{count}", s + 1));
    out.line(&format!("s_cmp_ge_i32 s{}, 0", s + 1));
    out.line(&format!("s_cbranch_scc1 {next}"));
    out.line(&format!("s_add_u32 s{0}, s{0}, 1", s + 5));
    out.line(&format!(
        "s_and_b32 s{}, s{}, {}",
        s + 1,
        s + 5,
        FAILURE_POLLS - 1
    ));
    out.line(&format!("s_cmp_lg_u32 s{}, 0", s + 1));
    out.line(&format!("s_cbranch_scc1 {clock}"));
    out.comment("the peer's record, through its block in the table");
    out.line(&format!("s_lshl_b32 s{}, s{}, 3", s + 1, s + 4));
    out.line(&format!("s_add_u32 s{0}, s{0}, {PEER_TABLE}", s + 1));
    out.line(&format!("v_mov_b32 v{}, s{}", v + 1, s + 1));
    out.line(&format!(
        "global_load_b64 v[{}:{}], v{}, {blk} scope:SCOPE_SYS",
        v + 1,
        v + 2,
        v + 1
    ));
    out.line("s_wait_loadcnt 0x0");
    out.line(&format!("v_readfirstlane_b32 s{}, v{}", s + 8, v + 1));
    out.line(&format!("v_readfirstlane_b32 s{}, v{}", s + 9, v + 2));
    out.line(&format!("s_add_u32 s{0}, s{0}, s{block}", s + 8));
    out.line(&format!("s_addc_u32 s{0}, s{0}, s{1}", s + 9, block + 1));
    out.line(&format!(
        "global_load_b32 v{}, v{v}, s[{}:{}] offset:8 scope:SCOPE_SYS",
        v + 1,
        s + 8,
        s + 9
    ));
    out.line("s_wait_loadcnt 0x0");
    out.line(&format!("v_readfirstlane_b32 s{}, v{}", s + 1, v + 1));
    out.line(&format!("s_cmp_lg_u32 s{}, 0", s + 1));
    out.line(&format!("s_mov_b32 s{}, 2", s + 1));
    out.line(&format!("s_cbranch_scc1 {fail}"));
    out.label(clock);
    out.line(&format!(
        "s_sendmsg_rtn_b64 s[{}:{}], sendmsg(MSG_RTN_GET_REALTIME)",
        s + 8,
        s + 9
    ));
    out.line("s_wait_kmcnt 0x0");
    out.comment("a borrow out of deadline - now: the budget has passed");
    out.line(&format!("s_sub_u32 s{0}, s{1}, s{0}", s + 8, s + 6));
    out.line(&format!("s_subb_u32 s{0}, s{1}, s{0}", s + 9, s + 7));
    out.line(&format!("s_mov_b32 s{}, 1", s + 1));
    out.line(&format!("s_cbranch_scc1 {fail}"));
    out.line("s_sleep 1");
    out.line(&format!("s_branch {poll}"));
    out.label(next);
    out.line(&format!("s_add_u32 s{0}, s{0}, 1", s + 4));
    out.line(&format!("s_branch {looped}"));
    out.comment("the record: the count and the peer first, the code last");
    out.label(fail);
    out.line(&format!("v_mov_b32 v{}, s{count}", v + 1));
    out.line(&format!("v_mov_b32 v{}, s{}", v + 2, s + 4));
    out.line(&format!(
        "global_store_b32 v{v}, v{}, {blk} offset:12 scope:SCOPE_SYS",
        v + 1
    ));
    out.line(&format!(
        "global_store_b32 v{v}, v{}, {blk} offset:16 scope:SCOPE_SYS",
        v + 2
    ));
    out.line("s_wait_storecnt 0x0");
    out.line(&format!("v_mov_b32 v{}, s{}", v + 1, s + 1));
    out.line(&format!(
        "global_store_b32 v{v}, v{}, {blk} offset:8 scope:SCOPE_SYS",
        v + 1
    ));
    out.line("s_wait_storecnt 0x0");
    out.label(done);
    out.line("global_inv scope:SCOPE_SYS");
    out.line(&format!("s_mov_b32 exec_lo, s{s}"));
    out.label(end);
}
