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
//!   pair's share ([`LANE_SPILL_BYTES`]); a body of [`WIDE_THREADS`] threads by the whole workgroup. A body of 128 or
//!   256 threads (stage 2: the stream's norm, the convolution) is called by the whole workgroup too, the pairs of
//!   waves past its threads with no lane on ([`LIVE_PAIRS_SHIFT`]), so every wave meets its barriers and only its own
//!   threads write; such a body keeps no `s_cbranch_execz`, which would take a wave with no lane on past them.
//! - **A body's scalar registers clear the driver's**: a launched text naming `s90` or past it (the convolution's row
//!   fold) has those registers renamed below them, whole and aligned ([`below_the_driver`]); no instruction changes.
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
use crate::kernels::{copy_flat, exchange_flags, gemm_bf16, gemm_q4, gemm_q8, moe, small, stream};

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
/// Where a wide body's live pairs of waves lie in the flags (four bits, stage 2): zero, every wave of the workgroup; else
/// the pairs its launch's threads fill, the waves past them called with no lane on. A body of fewer threads than the
/// workgroup meets its workgroup's barriers with every wave, the masked waves writing nothing.
pub const LIVE_PAIRS_SHIFT: u32 = 4;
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
    /// `StreamNorm` (stage 2): the four-branch stream's norm, its fused write and a pair's received partial; 256
    /// threads, called by the whole workgroup with its last eight waves masked.
    StreamNorm,
    /// `Bf16GemmF16T1` (stage 2): the stream's BF16 read products and the mixer's BF16 in-projection, one row.
    Bf16T1,
    /// `ConvCausal` (stage 2): the recurrent layer's causal convolution and its key and query norms; 128 threads,
    /// called by the whole workgroup with its last twelve waves masked.
    ConvCausal,
    /// `PrefetchLines` (stage 2): a load-only read of the planes the segment behind a flag wait reads, beside the
    /// wait.
    Prefetch,
    /// `Elementwise` (stage 2): the element operations (the attention's output gate, the residual additions); 256
    /// threads, called by the whole workgroup with its last eight waves masked.
    Elementwise,
}

impl Body {
    #[cfg(test)]
    pub const ALL: [Self; 11] = [
        Self::Q8T1,
        Self::RoutePartials,
        Self::Route,
        Self::ExpertsGlu,
        Self::ExpertsDown,
        Self::ExchangeFlags,
        Self::StreamNorm,
        Self::Bf16T1,
        Self::ConvCausal,
        Self::Prefetch,
        Self::Elementwise,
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
            Self::StreamNorm => stream::norm(),
            Self::Bf16T1 => gemm_bf16::write(1),
            Self::ConvCausal => small::conv_causal(),
            Self::Prefetch => copy_flat::write_prefetch(),
            Self::Elementwise => small::elementwise(),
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
            Self::StreamNorm => "stream_norm_gfx1201_v1.s",
            Self::Bf16T1 => "bf16_gemm_f16_t1_gfx1201_v1.s",
            Self::ConvCausal => "conv_causal_gfx1201_v1.s",
            Self::Prefetch => "prefetch_lines_gfx1201_v1.s",
            Self::Elementwise => "elementwise_gfx1201_v1.s",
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
            Self::StreamNorm => "phase_stream_norm_gfx1201_v1.s",
            Self::Bf16T1 => "phase_bf16_gemm_f16_t1_gfx1201_v1.s",
            Self::ConvCausal => "phase_conv_causal_gfx1201_v1.s",
            Self::Prefetch => "phase_prefetch_lines_gfx1201_v1.s",
            Self::Elementwise => "phase_elementwise_gfx1201_v1.s",
        }
    }

    /// The launched form's `MODE[7:4]` (its `compute_pgm_rsrc1` bits 16 to 19): the products and the convolution
    /// flush `f32` denormals, the router, its partials and the stream's norm keep them. The AMD crate holds it against
    /// the launched spec.
    pub const fn denorm_mode(self) -> u32 {
        match self {
            Self::Q8T1
            | Self::ExpertsGlu
            | Self::ExpertsDown
            | Self::ExchangeFlags
            | Self::Bf16T1
            | Self::ConvCausal
            | Self::Prefetch
            | Self::Elementwise => 0xc,
            Self::RoutePartials | Self::Route | Self::StreamNorm => 0xf,
        }
    }

    /// The launched program's threads: [`NARROW_THREADS`] (a pair of waves walks it), 32 (one wave), or more (the
    /// whole workgroup calls it, the waves past its threads with no lane on).
    pub const fn threads(self) -> u32 {
        match self {
            Self::Route => WIDE_THREADS,
            Self::StreamNorm | Self::Elementwise => 256,
            Self::ConvCausal => 128,
            Self::ExchangeFlags => 32,
            Self::Q8T1
            | Self::RoutePartials
            | Self::ExpertsGlu
            | Self::ExpertsDown
            | Self::Bf16T1
            | Self::Prefetch => NARROW_THREADS,
        }
    }

    /// Whether the body is the driver's whole workgroup.
    pub const fn wide(self) -> bool {
        self.threads() > NARROW_THREADS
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

/// The scalar registers a text names, each operand as written: a single register or a range.
fn scalar_operands(text: &str) -> Vec<(u32, u32)> {
    let bytes: Vec<char> = text.chars().collect();
    let mut operands = Vec::new();
    let mut at = 0;
    while at < bytes.len() {
        let boundary = at == 0 || !(bytes[at - 1].is_ascii_alphanumeric() || bytes[at - 1] == '_');
        if boundary && bytes[at] == 's' {
            let mut end = at + 1;
            let ranged = bytes.get(end) == Some(&'[');
            if ranged {
                end += 1;
            }
            let start = end;
            while end < bytes.len() && (bytes[end].is_ascii_digit() || bytes[end] == ':') {
                end += 1;
            }
            let digits: String = bytes[start..end].iter().collect();
            let after = bytes.get(end).copied().unwrap_or(' ');
            let closed = !ranged || after == ']';
            if !digits.is_empty() && closed && !(after.is_ascii_alphanumeric() || after == '_') {
                let numbers: Vec<u32> = digits.split(':').filter_map(|n| n.parse().ok()).collect();
                if let (Some(&first), Some(&last)) = (numbers.first(), numbers.last()) {
                    operands.push((first, last));
                }
            }
            at = end.max(at + 1);
        } else {
            at += 1;
        }
    }
    operands
}

/// The scalar registers of a body no vector instruction reads, and the ones left to the rest (`guard::QUIET`).
const STILL: std::ops::Range<u32> = 74..DRIVER_SGPR;
const LOUD: std::ops::Range<u32> = 2..74;

/// Scalar registers of a text that move as one: some operand names two of them at once.
struct Group {
    first: u32,
    last: u32,
    /// The widest operand's alignment: four registers past two, else its own width.
    align: u32,
    /// Whether a vector instruction reads one of them.
    vector: bool,
    /// The operands that name them.
    named: usize,
}

/// The groups of `text`'s scalar registers, its comments left out.
fn groups(text: &str) -> Vec<Group> {
    let mut groups: Vec<Group> = Vec::new();
    for line in text.lines().filter(|own| !own.trim().starts_with("//")) {
        let read = crate::guard::vector_reads(line);
        for (first, last) in scalar_operands(line) {
            let width = last - first + 1;
            let mut own = Group {
                first,
                last,
                align: if width > 2 { 4 } else { width },
                vector: (first..=last).any(|register| read >> register & 1 == 1),
                named: 1,
            };
            groups.retain(|other| {
                let apart = own.first > other.last || other.first > own.last;
                if !apart {
                    own.first = own.first.min(other.first);
                    own.last = own.last.max(other.last);
                    own.align = own.align.max(other.align);
                    own.vector |= other.vector;
                    own.named += other.named;
                }
                apart
            });
            groups.push(own);
        }
    }
    groups
}

/// **A launched text's scalar registers below the driver's, and apart**: every body runs in one wave behind the others,
/// so a register pair any body reads by a vector instruction needs a guard behind each scalar write in all of them.
/// What only the scalar unit reads therefore moves into [`STILL`], the registers most named first, and everything else
/// into [`LOUD`]; the arguments' address stays `s[0:1]`. Renaming changes no instruction, so no bit.
fn apart(text: &str) -> String {
    let (mut loud, mut still): (Vec<Group>, Vec<Group>) = groups(text)
        .into_iter()
        .filter(|own| {
            assert!(
                own.first > 0 || own.last <= 1 && !own.vector,
                "the arguments' address"
            );
            own.first > 1
        })
        .partition(|own| own.vector);
    let mut taken = 0u128;
    let mut moves: Vec<(u32, u32, u32)> = Vec::new();
    let mut place = |own: &Group, zone: std::ops::Range<u32>| {
        let width = own.last - own.first + 1;
        let run = ((1u128 << width) - 1) << zone.start;
        let to = (0..(zone.end - zone.start + 1).saturating_sub(width)).find(|&at| {
            (zone.start + at) % own.align == own.first % own.align && taken & run << at == 0
        });
        to.map(|at| {
            taken |= run << at;
            moves.push((own.first, own.last, zone.start + at));
        })
    };
    still.sort_by_key(|own| (std::cmp::Reverse(own.named), own.first));
    still.retain(|own| place(own, STILL).is_none());
    loud.append(&mut still);
    loud.sort_by_key(|own| (std::cmp::Reverse(own.last - own.first), own.first));
    for own in &loud {
        place(own, LOUD).unwrap_or_else(|| {
            panic!(
                "no free run for s[{}:{}] below the driver's",
                own.first, own.last
            )
        });
    }
    let moved = |register: u32| {
        moves
            .iter()
            .find(|(lo, hi, _)| register >= *lo && register <= *hi)
            .map_or(register, |(lo, _, to)| to + register - lo)
    };
    let bytes: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len());
    let mut at = 0;
    while at < bytes.len() {
        let boundary = at == 0 || !(bytes[at - 1].is_ascii_alphanumeric() || bytes[at - 1] == '_');
        if boundary && bytes[at] == 's' {
            let mut end = at + 1;
            let ranged = bytes.get(end) == Some(&'[');
            if ranged {
                end += 1;
            }
            let start = end;
            while end < bytes.len() && (bytes[end].is_ascii_digit() || bytes[end] == ':') {
                end += 1;
            }
            let digits: String = bytes[start..end].iter().collect();
            let after = bytes.get(end).copied().unwrap_or(' ');
            let closed = !ranged || after == ']';
            if !digits.is_empty() && closed && !(after.is_ascii_alphanumeric() || after == '_') {
                let numbers: Vec<String> = digits
                    .split(':')
                    .map(|n| {
                        n.parse::<u32>()
                            .map_or_else(|_| n.to_string(), |n| moved(n).to_string())
                    })
                    .collect();
                if ranged {
                    out.push_str(&format!("s[{}]", numbers.join(":")));
                    at = end + 1;
                } else {
                    out.push('s');
                    out.push_str(&numbers.join(":"));
                    at = end;
                }
                continue;
            }
            out.push(bytes[at]);
            at += 1;
        } else {
            out.push(bytes[at]);
            at += 1;
        }
    }
    out
}

/// **A body the driver calls**: the launched text with its workgroup id, its end and its local memory moved.
pub fn called(body: Body) -> String {
    let launched = body.launched();
    let code: Vec<String> = apart(
        &launched
            .lines()
            .skip_while(|line| line.trim() != ".text")
            .skip(1)
            .collect::<Vec<_>>()
            .join("\n"),
    )
    .lines()
    .map(str::to_string)
    .collect();
    let masked = body.wide() && body.threads() < WIDE_THREADS;
    // a masked wave has no lane on, so a skip over a wave with none would take it past its workgroup's barriers: the
    // body keeps no such skip (a wave with no lane on writes nothing either way)
    let code: Vec<&str> = code
        .iter()
        .map(String::as_str)
        .filter(|line| !(masked && line.trim_start().starts_with("s_cbranch_execz")))
        .collect();
    let joined = code.join("\n");
    assert!(
        !masked
            || !joined.lines().any(|line| {
                let line = line.trim_start();
                line.starts_with("s_mov_b32 exec_lo, -1")
                    || line.starts_with("s_mov_b32 exec_lo, 1")
                    || line.starts_with("s_or_b32 exec_lo")
            }),
        "{body:?}: a masked wave would turn its lanes on"
    );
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
    if masked {
        out.comment(&format!(
            "{} threads: the whole workgroup calls it, the waves past them with no lane on, so every wave meets its barriers",
            body.threads()
        ));
    }
    out.comment("the launched form's denormal mode (its compute_pgm_rsrc1)");
    out.line(&format!("s_denorm_mode {:#x}", body.denorm_mode()));
    let mut spills = 0;
    let share = LOUD
        .rev()
        .find(|own| {
            scalar_operands(&joined)
                .iter()
                .all(|&(first, last)| *own < first || *own > last)
        })
        .expect("a scalar register a vector instruction may read");
    for line in code {
        let replaced = line
            .replace("ttmp9", "s92")
            .replace("s_endpgm", "s_setpc_b64 s[102:103]");
        out.raw(&replaced);
        if body == Body::ExpertsGlu && line.trim() == "v_lshlrev_b32 v140, 2, v0" {
            out.comment("this pair of waves' share of the driver's local memory");
            out.line(&format!("s_mov_b32 s{share}, s93"));
            out.line(&format!("v_add_u32 v140, s{share}, v140"));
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
    out.comment("s[90:91] the table, s104 the phases, s98 the grid, s94 this workgroup, s95 its pair of waves;");
    out.comment("no vector instruction reads a register from s92 on, s[0:1] or s[74:89] (guard::QUIET): what the loop");
    out.comment("counts with lies there, so no body before it asks for a guard");
    out.line("s_load_b64 s[90:91], s[0:1], 0x0");
    out.line("s_load_b32 s104, s[0:1], 0x8");
    out.line("s_load_b32 s98, s[0:1], 0xc");
    out.line("s_mov_b32 s94, ttmp9");
    out.line(&format!("v_mov_b32 v{DRIVER_VGPR}, v0"));
    out.line("s_mov_b64 s[2:3], s[0:1]");
    out.line(&format!("v_mov_b32 v{OWN_ARGUMENTS_VGPR}, s2"));
    out.line(&format!("v_mov_b32 v{}, s3", OWN_ARGUMENTS_VGPR + 1));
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
    out.line("s_load_b64 s[76:77], s[100:101], 0x8");
    out.line("s_wait_kmcnt 0x0");
    out.line("s_mov_b32 s99, s76");
    out.line("s_mov_b32 s97, s77");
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
    out.line(&format!("s_lshr_b32 s77, s97, {FLAG_BASE_SHIFT}"));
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
    out.line("s_sub_u32 s92, s92, s77");
    out.line("s_sub_u32 s76, s105, 1");
    out.line("s_and_b32 s92, s92, s76");
    out.label(".Lsweep");
    out.line("s_cmp_ge_u32 s92, s99");
    out.line("s_cbranch_scc1 .Lswept");
    out.comment(
        "every lane, whatever mask the last body returned with (a body may end with one lane on)",
    );
    out.line("s_mov_b32 exec_lo, -1");
    out.comment("the phase's argument block: table + entries + phases * entry + phase * block");
    out.line(&format!("s_mul_i32 s76, s96, {BLOCK_BYTES}"));
    out.line(&format!("s_mul_i32 s77, s104, {ENTRY_BYTES}"));
    out.line("s_add_u32 s76, s76, s77");
    out.line(&format!("s_add_u32 s76, s76, {TABLE_ENTRIES}"));
    out.line("s_add_u32 s0, s90, s76");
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
    out.line(&format!("s_lshr_b32 s76, s97, {OWN_BLOCK_SHIFT}"));
    out.line("s_and_b32 s76, s76, 0xff");
    out.line("s_lshl_b32 s76, s76, 3");
    out.line("s_add_u32 s0, s0, s76");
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
    out.line(&format!("v_readfirstlane_b32 s76, v{DRIVER_VGPR}"));
    out.line("s_bitcmp1_b32 s76, 5");
    out.line("s_cbranch_scc1 .Litem");
    out.line("s_branch .Lcall");
    out.label(".Lwhole");
    out.line(&format!("v_mov_b32 v0, v{DRIVER_VGPR}"));
    out.comment("a body of fewer threads: the pairs of waves past its live pairs are called with no lane on");
    out.line(&format!(
        "s_bfe_u32 s76, s97, {:#x}",
        LIVE_PAIRS_SHIFT | (4 << 16)
    ));
    out.line("s_cmp_eq_u32 s76, 0");
    out.line("s_cbranch_scc1 .Lcall");
    out.line(&format!("v_readfirstlane_b32 s77, v{DRIVER_VGPR}"));
    out.line("s_lshr_b32 s77, s77, 6");
    out.line("s_cmp_lt_u32 s77, s76");
    out.line("s_cbranch_scc1 .Lcall");
    out.line("s_mov_b32 exec_lo, 0");
    out.line("s_wait_kmcnt 0x0");
    out.line("s_swappc_b64 s[102:103], s[86:87]");
    out.line("s_branch .Litem");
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
    out.line(&format!("v_readfirstlane_b32 s76, v{DRIVER_VGPR}"));
    out.line("s_cmp_lg_u32 s76, 0");
    out.line("s_cbranch_scc1 .Larrived");
    out.line("s_mov_b32 exec_lo, 1");
    out.line(&format!("v_mov_b32 v{zero}, 0"));
    out.line(&format!("v_mov_b32 v{one}, 1"));
    out.line(&format!(
        "global_atomic_add_u32 v{seen}, v{zero}, v{one}, s[90:91] th:TH_ATOMIC_RETURN scope:SCOPE_DEV"
    ));
    out.line("s_wait_loadcnt 0x0");
    out.line(&format!("v_readfirstlane_b32 s76, v{seen}"));
    out.comment("the round's end: (old & !(grid - 1)) + grid");
    out.line("s_sub_u32 s77, s98, 1");
    out.line("s_and_not1_b32 s76, s76, s77");
    out.line("s_add_u32 s76, s76, s98");
    out.comment("the wait is bounded: every few polls the record, a failure there ending it; past the bound the");
    out.comment("barrier records its own failure (the phase, then the code) and goes on");
    out.line("s_mov_b32 s78, 0");
    out.label(".Lspin");
    out.line(&format!(
        "global_load_b32 v{seen}, v{zero}, s[90:91] scope:SCOPE_DEV"
    ));
    out.line("s_wait_loadcnt 0x0");
    out.line(&format!("v_readfirstlane_b32 s77, v{seen}"));
    out.line("s_sub_u32 s77, s77, s76");
    out.line("s_cmp_lt_i32 s77, 0");
    out.line("s_cbranch_scc0 .Lround");
    out.line("s_add_u32 s78, s78, 1");
    out.line(&format!("s_and_b32 s79, s78, {}", RECORD_EVERY - 1));
    out.line("s_cmp_lg_u32 s79, 0");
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
    out.line(&format!("v_readfirstlane_b32 s79, v{seen}"));
    out.line("s_cmp_lg_u32 s79, 0");
    out.line("s_cbranch_scc1 .Lround");
    out.line(&format!("s_cmp_lt_u32 s78, {BARRIER_POLLS:#x}"));
    out.line("s_cbranch_scc1 .Lspin");
    out.line("s_mov_b32 s2, s96");
    out.line(&format!("v_mov_b32 v{seen}, s2"));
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
            called(Body::ExpertsGlu).matches(", s93\n").count(),
            3,
            "each load of a pair's share"
        );
        assert!(GROUP_SEGMENT as usize >= crate::kernels::moe::QWEN4_ROUTE_GROUP_SEGMENT);
        assert!(GROUP_SEGMENT as usize >= crate::kernels::stream::NORM_GROUP_SEGMENT);
        // the masked bodies keep no skip over a wave with no lane on
        assert!(!called(Body::ConvCausal).contains("s_cbranch_execz"));
    }

    /// **What a vector instruction reads and what only the scalar unit reads lie apart**, in every body and the driver.
    #[test]
    fn no_vector_instruction_reads_a_quiet_register() {
        let texts = Body::ALL.map(called).into_iter().chain([driver()]);
        for text in texts {
            for line in text.lines() {
                let read = crate::guard::vector_reads(line);
                assert_eq!(read & crate::guard::QUIET, 0, "{line}");
            }
        }
        let moved = apart("s_add_u32 s4, s4, s5\nv_mov_b32 v0, s6\ns_load_dword s7, s[0:1], 0x0");
        assert_eq!(
            moved,
            "s_add_u32 s74, s74, s75\nv_mov_b32 v0, s2\ns_load_dword s76, s[0:1], 0x0"
        );
    }

    /// **The driver's scalar registers are moved out of a body whole**: a range keeps its width and alignment, its
    /// single registers move with it, and nothing else changes.
    #[test]
    fn a_bodys_registers_past_the_drivers_move_below_them_whole() {
        let text = "s_load_dwordx16 s[80:95], s[60:61], 0x40\ns_add_u32 s4, s4, s85\ns_lshl_b32 s96, 1, s62\ns_and_b32 s97, s92, s96\ns_mov_b32 s2, s3";
        let moved = apart(text);
        assert!(highest(&moved, 's') < DRIVER_SGPR, "{moved}");
        assert!(groups(&moved).iter().all(|own| !own.vector), "{moved}");
        let range = scalar_operands(&moved)[0];
        assert_eq!(range.1 - range.0, 15);
        assert_eq!(range.0 % 4, 0);
        let first = scalar_operands(moved.lines().nth(1).expect("a line"))[2];
        assert_eq!(first.0, range.0 + 5);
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
