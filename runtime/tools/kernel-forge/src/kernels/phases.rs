//! **The persistent program road** (TF-P02-140, stage 1 of the megakernel plan, 2026-12-17): one launch a rank walks a
//! phase table, each phase a launched program's own body called in place, a grid barrier where the launched plan had a
//! dependent dispatch.
//!
//! - **The driver** (`phases_gfx1201_v1.s`) is a grid of workgroups of [`WIDE_THREADS`] threads, every one resident at
//!   once: the runner sizes it, a power of two, from the card's topology and the driver's occupancy (192 registers a
//!   lane: one workgroup a CU, 64 on the R9700). Its argument block names the table
//!   (`+0x00`), the phase count (`+0x08`) and the grid (`+0x0c`). The table holds the barrier's counter at `+0`, the
//!   phase entries from [`TABLE_ENTRIES`] ([`ENTRY_BYTES`] each: the body's code address, its workgroup count, its
//!   flags) and then each phase's argument block ([`BLOCK_BYTES`] each), the block the launched program would read.
//!   A phase whose words change call to call (an exchange's count) reads its block from the driver's own argument
//!   block instead ([`FLAG_OWN_BLOCK`]), so a table is written once and read by every step that runs it.
//! - **A body** (`phase_<program>_gfx1201_v1.s`) is a launched program's text with its workgroup id read from `s92`
//!   in place of `ttmp9`, its end a return through `s[102:103]` in place of `s_endpgm`, and its own denormal mode set
//!   at its entry (its launched form's `compute_pgm_rsrc1`). A body of [`NARROW_THREADS`] threads is walked by each of
//!   the eight pairs of waves of a driver's workgroup, its thread id `tid & 63` and its local memory moved by its
//!   pair's share ([`LANE_SPILL_BYTES`]); a body of [`WIDE_THREADS`] threads by the whole workgroup.
//! - **Which workgroup walks which item changes nothing**: an item is the launched program's workgroup id, its work
//!   and its reductions its own, so a phase's bits are its launch's.
//! - **The barrier** is stage 0's (`sync_probe`): every wave's writes back at device scope, the workgroup met, its
//!   first wave adding one to the counter and waiting for the round's last arrival, the workgroup met again, then the
//!   vector and scalar caches invalidated. The round is read from the counter's own answer (`(old & !(G - 1)) + G`,
//!   wrapping), so the counter is never reset.
//!
//! - **The barrier never waits without end**: past [`BARRIER_POLLS`] polls, or once the runner's record holds a
//!   failure, it writes [`BARRIER_TIMED_OUT`] into the record (named by the arguments' [`RECORD_WORD`]) and goes on, so
//!   a grid some of whose workgroups never became resident ends and the host fences the card by the record. The
//!   host folds only where its target's row proves the whole grid resident and one queue of the card owns the road.
//! - **A one-wave body** (`ExchangeFlags`) is called by a pair's first wave alone ([`FLAG_ONE_WAVE`]), and each call
//!   is counted in the record.
//!
//! The driver keeps `s[90:105]` and `v184..v187` (the thread id in `v184`, its argument block's address in
//! `v185:v186`); no body may name them (asserted when a body is written).

use crate::asm::Source;
use crate::kernels::{exchange_flags, gemm_q4, gemm_q8, moe};

/// A wide body's threads, the driver's workgroup.
pub const WIDE_THREADS: u32 = 512;
/// A narrow body's threads: a pair of waves.
pub const NARROW_THREADS: u32 = 64;
/// A narrow body's local memory a pair of waves (the expert GLU's per-lane spill).
pub const LANE_SPILL_BYTES: u32 = gemm_q4::EXPERTS_GLU_GROUP_SEGMENT as u32;
/// The driver's local memory: eight pairs' spills, or the router's whole segment (the host's `PHASES_GROUP_SEGMENT`).
#[cfg(test)]
pub const GROUP_SEGMENT: u32 = 8 * LANE_SPILL_BYTES;
/// Where the phase entries start in a table: past the counter's line.
pub const TABLE_ENTRIES: u32 = 64;
/// One phase entry: code address (`u64`), workgroups (`u32`), flags (`u32`).
pub const ENTRY_BYTES: u32 = 16;
/// One phase's argument block.
pub const BLOCK_BYTES: u32 = 192;
/// Flag: the body is [`WIDE_THREADS`] threads.
pub const FLAG_WIDE: u32 = 1;
/// Flag: the phase waits for every phase before it (a grid barrier), as its launch carried the barrier bit.
pub const FLAG_BARRIER: u32 = 2;
/// Where a phase's first workgroup lands: the flags' high half, a slot of the driver (`pair * grid + workgroup`) for
/// a narrow body, a workgroup for a wide one. Phases that ran beside each other start past each other's items, as
/// their launches ran on cards' other units.
pub const FLAG_BASE_SHIFT: u32 = 16;
/// Flag: the phase's argument block lies in the driver's own argument block, [`OWN_BLOCK_SHIFT`]'s byte of the flags
/// naming its offset in words, not in the table (an exchange's count changes call to call).
pub const FLAG_OWN_BLOCK: u32 = 4;
/// Where the offset of a phase's block in the driver's own arguments lies in the flags, in eight-byte words.
pub const OWN_BLOCK_SHIFT: u32 = 8;
/// Flag: the body is one wave (a launched program of 32 threads): only the first wave of a pair calls it, and every
/// call is counted in the runner's record ([`RECORD_CALLS`]).
pub const FLAG_ONE_WAVE: u32 = 8;
/// Where the driver's own arguments name the runner's record, a line of the card's memory the host reads after a pass:
/// the code of a failed barrier ([`RECORD_CODE`]), its phase ([`RECORD_PHASE`]) and the one-wave calls made.
pub const RECORD_WORD: u32 = 0x10;
pub const RECORD_CODE: u32 = 0;
pub const RECORD_PHASE: u32 = 4;
pub const RECORD_CALLS: u32 = 8;
/// The record's code of a barrier whose round did not come within [`BARRIER_POLLS`]: a workgroup that never became
/// resident, or a failure recorded elsewhere. The host fences the card by it; it is never cleared.
pub const BARRIER_TIMED_OUT: u32 = 1;
/// The polls of the counter a barrier makes before it records its failure and goes on (seconds of polls; a round
/// comes within a few).
pub const BARRIER_POLLS: u32 = 1 << 24;
/// A waiting barrier reads the record every this many polls, so a failure recorded elsewhere ends its wait.
const RECORD_EVERY: u32 = 64;
/// The vector registers the driver keeps its argument block's address in (the same in every lane).
const OWN_ARGUMENTS_VGPR: u32 = DRIVER_VGPR + 1;
/// The first scalar and vector register the driver keeps.
pub const DRIVER_SGPR: u32 = 90;
pub const DRIVER_VGPR: u32 = 184;

/// **The bodies the driver can call**: each a launched program of the one-row routed block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Body {
    /// `Q8GemmF16T1`: the shared expert's one-row products (folded).
    Q8T1,
    /// `MoeRoutePartialsE256`: the router's partial logits.
    RoutePartials,
    /// `MoeRouteE256Shared`: the route, its sort and the shared gate's logit.
    Route,
    /// `Q4GemmF16ExpertsGluT1`: the routed experts' gate and up with their activation.
    ExpertsGlu,
    /// `Q4GemmF16ExpertsT1`: the routed experts' down product and the combine.
    ExpertsDown,
    /// `ExchangeFlags`: a tensor group's in-kernel handoff, the raise and the wait, after the phase that wrote the
    /// peers' slots.
    ExchangeFlags,
}

impl Body {
    #[cfg(test)]
    pub const ALL: [Self; 6] = [
        Self::Q8T1,
        Self::RoutePartials,
        Self::Route,
        Self::ExpertsGlu,
        Self::ExpertsDown,
        Self::ExchangeFlags,
    ];

    /// The launched program's text, from the same writer its own source of record is.
    fn launched(self) -> String {
        match self {
            Self::Q8T1 => gemm_q8::write_hoisted(1, 1, true, true),
            Self::RoutePartials => moe::route_partials(),
            Self::Route => moe::route_for(moe::QWEN4_ROUTE_EXPERTS, true),
            Self::ExpertsGlu => gemm_q4::write_experts_flat(gemm_q4::FlatExperts::Glu),
            Self::ExpertsDown => gemm_q4::write_experts_flat(gemm_q4::FlatExperts::Down),
            Self::ExchangeFlags => exchange_flags::write(),
        }
    }

    /// The launched program's file, which names the body's.
    pub const fn launched_file(self) -> &'static str {
        match self {
            Self::Q8T1 => "q8_gemm_f16_t1_gfx1201_v1.s",
            Self::RoutePartials => "moe_route_partials_e256_gfx1201_v1.s",
            Self::Route => "moe_route_e256_shared_gfx1201_v1.s",
            Self::ExpertsGlu => "q4_gemm_f16_experts_glu_t1_gfx1201_v1.s",
            Self::ExpertsDown => "q4_gemm_f16_experts_t1_gfx1201_v1.s",
            Self::ExchangeFlags => "exchange_flags_gfx1201_v1.s",
        }
    }

    pub const fn file(self) -> &'static str {
        match self {
            Self::Q8T1 => "phase_q8_gemm_f16_t1_gfx1201_v1.s",
            Self::RoutePartials => "phase_moe_route_partials_e256_gfx1201_v1.s",
            Self::Route => "phase_moe_route_e256_shared_gfx1201_v1.s",
            Self::ExpertsGlu => "phase_q4_gemm_f16_experts_glu_t1_gfx1201_v1.s",
            Self::ExpertsDown => "phase_q4_gemm_f16_experts_t1_gfx1201_v1.s",
            Self::ExchangeFlags => "phase_exchange_flags_gfx1201_v1.s",
        }
    }

    /// The launched form's `MODE[7:4]` (its `compute_pgm_rsrc1` bits 16 to 19): the products flush `f32` denormals,
    /// the router and its partials keep them. The AMD crate holds it against the launched spec.
    pub const fn denorm_mode(self) -> u32 {
        match self {
            Self::Q8T1 | Self::ExpertsGlu | Self::ExpertsDown | Self::ExchangeFlags => 0xc,
            Self::RoutePartials | Self::Route => 0xf,
        }
    }

    /// Whether the body is the driver's whole workgroup.
    pub const fn wide(self) -> bool {
        matches!(self, Self::Route)
    }

    /// Whether the body is one wave (its launch is 32 threads): a pair's second wave never calls it.
    pub const fn one_wave(self) -> bool {
        matches!(self, Self::ExchangeFlags)
    }
}

/// The highest register of `kind` (`s` or `v`) the text names, single or in a range.
fn highest(text: &str, kind: char) -> u32 {
    let mut most = 0;
    let bytes: Vec<char> = text.chars().collect();
    let mut at = 0;
    while at < bytes.len() {
        let boundary = at == 0 || !(bytes[at - 1].is_ascii_alphanumeric() || bytes[at - 1] == '_');
        if boundary && bytes[at] == kind {
            let mut end = at + 1;
            if end < bytes.len() && bytes[end] == '[' {
                end += 1;
            }
            let start = end;
            while end < bytes.len() && (bytes[end].is_ascii_digit() || bytes[end] == ':') {
                end += 1;
            }
            let digits: String = bytes[start..end].iter().collect();
            let after = bytes.get(end).copied().unwrap_or(' ');
            if !digits.is_empty() && !(after.is_ascii_alphanumeric() || after == '_') {
                for number in digits.split(':') {
                    if let Ok(number) = number.parse::<u32>() {
                        most = most.max(number);
                    }
                }
            }
            at = end.max(at + 1);
        } else {
            at += 1;
        }
    }
    most
}

/// **A body the driver calls**: the launched text with its workgroup id, its end and its local memory moved.
pub fn called(body: Body) -> String {
    let launched = body.launched();
    let code: Vec<&str> = launched
        .lines()
        .skip_while(|line| line.trim() != ".text")
        .skip(1)
        .collect();
    let joined = code.join("\n");
    assert!(
        highest(&joined, 's') < DRIVER_SGPR && highest(&joined, 'v') < DRIVER_VGPR,
        "{body:?} names a register the driver keeps"
    );
    assert!(
        !joined.contains("ttmp")
            || joined.matches("ttmp").count() == joined.matches("ttmp9").count(),
        "{body:?} reads a trap register other than the workgroup id"
    );
    assert!(
        body.wide() || !joined.contains("s_barrier"),
        "{body:?}: a narrow body meets no workgroup"
    );
    assert!(joined.contains("s_endpgm"), "{body:?} ends nowhere");
    let mut out = Source::new(
        body.file(),
        &format!(
            "Project-owned gfx1201 body of `{}` called by the persistent program (`phases_gfx1201_v1.s`): its workgroup id read from s92, its end a return through s[102:103], its denormal mode its launched form's.",
            body.launched_file()
        ),
    );
    if body.one_wave() {
        out.comment("one wave: the driver calls it from a pair's first wave alone (FLAG_ONE_WAVE)");
    }
    out.comment("the launched form's denormal mode (its compute_pgm_rsrc1)");
    out.line(&format!("s_denorm_mode {:#x}", body.denorm_mode()));
    let mut spills = 0;
    for line in code {
        let replaced = line
            .replace("ttmp9", "s92")
            .replace("s_endpgm", "s_setpc_b64 s[102:103]");
        out.raw(&replaced);
        if body == Body::ExpertsGlu && line.trim() == "v_lshlrev_b32 v140, 2, v0" {
            out.comment("this pair of waves' share of the driver's local memory");
            out.line("v_add_u32 v140, s93, v140");
            spills += 1;
        }
    }
    let ds = joined
        .lines()
        .filter(|line| line.trim_start().starts_with("ds_"))
        .count();
    assert!(
        body.wide() || ds == 0 || spills > 0,
        "{body:?}: a narrow body's local memory has no pair's share"
    );
    out.finish()
}

/// **The driver**: the phase loop, each phase's walk of its workgroups and the grid barrier.
pub fn driver() -> String {
    let mut out = Source::new(
        "phases_gfx1201_v1.s",
        "Project-owned gfx1201 persistent program: one grid of resident workgroups walks a phase table, each phase a launched program's body called in place over that program's workgroups, a grid barrier where the launched plan waited.",
    );
    out.comment(&format!(
        "launched as the card's resident grid of {WIDE_THREADS}-thread workgroups (a power of two), every one resident at once"
    ));
    out.comment("s[90:91] the table, s104 the phases, s98 the grid, s94 this workgroup, s95 its pair of waves");
    out.line("s_load_b64 s[90:91], s[0:1], 0x0");
    out.line("s_load_b32 s104, s[0:1], 0x8");
    out.line("s_load_b32 s98, s[0:1], 0xc");
    out.line("s_mov_b32 s94, ttmp9");
    out.line(&format!("v_mov_b32 v{DRIVER_VGPR}, v0"));
    out.line(&format!("v_mov_b32 v{OWN_ARGUMENTS_VGPR}, s0"));
    out.line(&format!("v_mov_b32 v{}, s1", OWN_ARGUMENTS_VGPR + 1));
    out.line("v_readfirstlane_b32 s95, v0");
    out.line("s_lshr_b32 s95, s95, 6");
    out.line("s_wait_kmcnt 0x0");
    out.line("s_mov_b32 s96, 0");
    out.line(&format!("s_add_u32 s100, s90, {TABLE_ENTRIES}"));
    out.line("s_addc_u32 s101, s91, 0");
    out.label(".Lphase");
    out.line("s_cmp_ge_u32 s96, s104");
    out.line("s_cbranch_scc1 .Lexit");
    out.comment("s99 the phase's workgroups, s97 its flags");
    out.line("s_load_b64 s[2:3], s[100:101], 0x8");
    out.line("s_wait_kmcnt 0x0");
    out.line("s_mov_b32 s99, s2");
    out.line("s_mov_b32 s97, s3");
    out.line(&format!(
        "s_bitcmp1_b32 s97, {}",
        FLAG_BARRIER.trailing_zeros()
    ));
    out.line("s_cbranch_scc0 .Lmet");
    barrier(&mut out);
    out.label(".Lmet");
    out.comment(
        "a narrow body: (pair * grid + workgroup - base) mod eight grids, a step of eight grids;",
    );
    out.comment("a wide one: (workgroup - base) mod the grid, a step of the grid");
    out.line(&format!("s_lshr_b32 s3, s97, {FLAG_BASE_SHIFT}"));
    out.line(&format!(
        "s_bitcmp1_b32 s97, {}",
        FLAG_WIDE.trailing_zeros()
    ));
    out.line("s_cbranch_scc1 .Lwide");
    out.line("s_mul_i32 s92, s95, s98");
    out.line("s_add_u32 s92, s92, s94");
    out.line("s_lshl_b32 s105, s98, 3");
    out.line(&format!("s_mul_i32 s93, s95, {LANE_SPILL_BYTES}"));
    out.line("s_branch .Lplaced");
    out.label(".Lwide");
    out.line("s_mov_b32 s92, s94");
    out.line("s_mov_b32 s105, s98");
    out.line("s_mov_b32 s93, 0");
    out.label(".Lplaced");
    out.line("s_sub_u32 s92, s92, s3");
    out.line("s_sub_u32 s2, s105, 1");
    out.line("s_and_b32 s92, s92, s2");
    out.label(".Lsweep");
    out.line("s_cmp_ge_u32 s92, s99");
    out.line("s_cbranch_scc1 .Lswept");
    out.comment(
        "every lane, whatever mask the last body returned with (a body may end with one lane on)",
    );
    out.line("s_mov_b32 exec_lo, -1");
    out.comment("the phase's argument block: table + entries + phases * entry + phase * block");
    out.line(&format!("s_mul_i32 s2, s96, {BLOCK_BYTES}"));
    out.line(&format!("s_mul_i32 s3, s104, {ENTRY_BYTES}"));
    out.line("s_add_u32 s2, s2, s3");
    out.line(&format!("s_add_u32 s2, s2, {TABLE_ENTRIES}"));
    out.line("s_add_u32 s0, s90, s2");
    out.line("s_addc_u32 s1, s91, 0");
    out.comment("or the driver's own words, at the flags' offset");
    out.line(&format!(
        "s_bitcmp1_b32 s97, {}",
        FLAG_OWN_BLOCK.trailing_zeros()
    ));
    out.line("s_cbranch_scc0 .Ltabled");
    out.line(&format!("v_readfirstlane_b32 s0, v{OWN_ARGUMENTS_VGPR}"));
    out.line(&format!(
        "v_readfirstlane_b32 s1, v{}",
        OWN_ARGUMENTS_VGPR + 1
    ));
    out.line(&format!("s_lshr_b32 s2, s97, {OWN_BLOCK_SHIFT}"));
    out.line("s_and_b32 s2, s2, 0xff");
    out.line("s_lshl_b32 s2, s2, 3");
    out.line("s_add_u32 s0, s0, s2");
    out.line("s_addc_u32 s1, s1, 0");
    out.label(".Ltabled");
    out.line("s_load_b64 s[86:87], s[100:101], 0x0");
    out.line(&format!(
        "s_bitcmp1_b32 s97, {}",
        FLAG_WIDE.trailing_zeros()
    ));
    out.line("s_cbranch_scc1 .Lwhole");
    out.line(&format!(
        "v_and_b32 v0, {}, v{DRIVER_VGPR}",
        NARROW_THREADS - 1
    ));
    out.comment("a one-wave body: the pair's second wave skips the call");
    out.line(&format!(
        "s_bitcmp1_b32 s97, {}",
        FLAG_ONE_WAVE.trailing_zeros()
    ));
    out.line("s_cbranch_scc0 .Lcall");
    out.line("s_mov_b32 exec_lo, -1");
    out.line(&format!("v_readfirstlane_b32 s2, v{DRIVER_VGPR}"));
    out.line("s_bitcmp1_b32 s2, 5");
    out.line("s_cbranch_scc1 .Litem");
    out.line("s_branch .Lcall");
    out.label(".Lwhole");
    out.line(&format!("v_mov_b32 v0, v{DRIVER_VGPR}"));
    out.label(".Lcall");
    out.line("s_mov_b32 exec_lo, -1");
    out.line("s_wait_kmcnt 0x0");
    out.line("s_swappc_b64 s[102:103], s[86:87]");
    out.comment("a one-wave call counted in the record");
    out.line(&format!(
        "s_bitcmp1_b32 s97, {}",
        FLAG_ONE_WAVE.trailing_zeros()
    ));
    out.line("s_cbranch_scc0 .Litem");
    out.line("s_mov_b32 exec_lo, 1");
    out.line(&format!("v_readfirstlane_b32 s0, v{OWN_ARGUMENTS_VGPR}"));
    out.line(&format!(
        "v_readfirstlane_b32 s1, v{}",
        OWN_ARGUMENTS_VGPR + 1
    ));
    out.line(&format!("s_load_b64 s[2:3], s[0:1], {RECORD_WORD:#x}"));
    out.line("v_mov_b32 v1, 0");
    out.line("v_mov_b32 v2, 1");
    out.line("s_wait_kmcnt 0x0");
    out.line(&format!(
        "global_atomic_add_u32 v1, v2, s[2:3] offset:{RECORD_CALLS} scope:SCOPE_DEV"
    ));
    out.label(".Litem");
    out.line("s_add_u32 s92, s92, s105");
    out.line("s_branch .Lsweep");
    out.label(".Lswept");
    out.line("s_add_u32 s96, s96, 1");
    out.line(&format!("s_add_u32 s100, s100, {ENTRY_BYTES}"));
    out.line("s_addc_u32 s101, s101, 0");
    out.line("s_branch .Lphase");
    out.label(".Lexit");
    out.line("s_endpgm");
    out.finish()
}

/// **The grid barrier** (stage 0's): every write back at device scope, the workgroup met, the first wave's arrival
/// and wait for the round, the workgroup met again, the caches invalidated.
fn barrier(out: &mut Source) {
    // a body's registers: nothing the driver keeps lives in them between two phases
    let (zero, one, seen) = (1, 2, 3);
    out.line("s_mov_b32 exec_lo, -1");
    out.line("s_wait_loadcnt 0x0");
    out.line("s_wait_storecnt 0x0");
    out.line("s_wait_dscnt 0x0");
    out.line("s_wait_kmcnt 0x0");
    out.line("global_wb scope:SCOPE_DEV");
    out.line("s_wait_storecnt 0x0");
    out.line("s_barrier_signal -1");
    out.line("s_barrier_wait 0xffff");
    out.comment("the first wave arrives for the workgroup");
    out.line(&format!("v_readfirstlane_b32 s2, v{DRIVER_VGPR}"));
    out.line("s_cmp_lg_u32 s2, 0");
    out.line("s_cbranch_scc1 .Larrived");
    out.line("s_mov_b32 exec_lo, 1");
    out.line(&format!("v_mov_b32 v{zero}, 0"));
    out.line(&format!("v_mov_b32 v{one}, 1"));
    out.line(&format!(
        "global_atomic_add_u32 v{seen}, v{zero}, v{one}, s[90:91] th:TH_ATOMIC_RETURN scope:SCOPE_DEV"
    ));
    out.line("s_wait_loadcnt 0x0");
    out.line(&format!("v_readfirstlane_b32 s2, v{seen}"));
    out.comment("the round's end: (old & !(grid - 1)) + grid");
    out.line("s_sub_u32 s3, s98, 1");
    out.line("s_and_not1_b32 s2, s2, s3");
    out.line("s_add_u32 s2, s2, s98");
    out.comment("the wait is bounded: every few polls the record, a failure there ending it; past the bound the");
    out.comment("barrier records its own failure (the phase, then the code) and goes on");
    out.line("s_mov_b32 s4, 0");
    out.label(".Lspin");
    out.line(&format!(
        "global_load_b32 v{seen}, v{zero}, s[90:91] scope:SCOPE_DEV"
    ));
    out.line("s_wait_loadcnt 0x0");
    out.line(&format!("v_readfirstlane_b32 s3, v{seen}"));
    out.line("s_sub_u32 s3, s3, s2");
    out.line("s_cmp_lt_i32 s3, 0");
    out.line("s_cbranch_scc0 .Lround");
    out.line("s_add_u32 s4, s4, 1");
    out.line(&format!("s_and_b32 s5, s4, {}", RECORD_EVERY - 1));
    out.line("s_cmp_lg_u32 s5, 0");
    out.line("s_cbranch_scc1 .Lspin");
    out.line(&format!("v_readfirstlane_b32 s6, v{OWN_ARGUMENTS_VGPR}"));
    out.line(&format!(
        "v_readfirstlane_b32 s7, v{}",
        OWN_ARGUMENTS_VGPR + 1
    ));
    out.line(&format!("s_load_b64 s[6:7], s[6:7], {RECORD_WORD:#x}"));
    out.line("s_wait_kmcnt 0x0");
    out.line(&format!(
        "global_load_b32 v{seen}, v{zero}, s[6:7] offset:{RECORD_CODE} scope:SCOPE_SYS"
    ));
    out.line("s_wait_loadcnt 0x0");
    out.line(&format!("v_readfirstlane_b32 s5, v{seen}"));
    out.line("s_cmp_lg_u32 s5, 0");
    out.line("s_cbranch_scc1 .Lround");
    out.line(&format!("s_cmp_lt_u32 s4, {BARRIER_POLLS:#x}"));
    out.line("s_cbranch_scc1 .Lspin");
    out.line(&format!("v_mov_b32 v{seen}, s96"));
    out.line(&format!(
        "global_store_b32 v{zero}, v{seen}, s[6:7] offset:{RECORD_PHASE} scope:SCOPE_SYS"
    ));
    out.line("s_wait_storecnt 0x0");
    out.line(&format!("v_mov_b32 v{seen}, {BARRIER_TIMED_OUT}"));
    out.line(&format!(
        "global_store_b32 v{zero}, v{seen}, s[6:7] offset:{RECORD_CODE} scope:SCOPE_SYS"
    ));
    out.line("s_wait_storecnt 0x0");
    out.label(".Lround");
    out.line("s_mov_b32 exec_lo, -1");
    out.label(".Larrived");
    out.line("s_barrier_signal -1");
    out.line("s_barrier_wait 0xffff");
    out.line("global_inv scope:SCOPE_DEV");
    out.line("s_dcache_inv");
    out.line("s_wait_loadcnt 0x0");
    out.line("s_wait_kmcnt 0x0");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_body_is_written_with_its_registers_clear_of_the_drivers() {
        for body in Body::ALL {
            let text = called(body);
            assert!(
                !text.contains("ttmp9") && !text.contains("s_endpgm"),
                "{body:?}"
            );
            assert!(text.contains("s_setpc_b64 s[102:103]"), "{body:?}");
        }
        assert_eq!(
            called(Body::ExpertsGlu)
                .matches("v_add_u32 v140, s93, v140")
                .count(),
            3
        );
        assert!(GROUP_SEGMENT as usize >= crate::kernels::moe::QWEN4_ROUTE_GROUP_SEGMENT);
    }

    #[test]
    fn the_highest_register_reads_singles_and_ranges() {
        assert_eq!(
            highest("v_mov_b32 v3, s[10:13]\n s_mov_b32 s7, ttmp9", 's'),
            13
        );
        assert_eq!(highest("global_load v[4:7], v190, s[2:3]", 'v'), 190);
        assert_eq!(highest("s_wait_loadcnt 0x0", 's'), 0);
    }
}
