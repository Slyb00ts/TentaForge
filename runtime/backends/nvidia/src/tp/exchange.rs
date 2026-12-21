// =============================================================================
// File: exchange.rs
// Description: The all-reduce of a tensor group's partial sums with no host in the loop, one kernel an epoch, in
//              two variants that add by the same balanced rank tree. Pairwise (the default, groups of 2, 4 and 8):
//              in steps at distance 1, 2, 4 every rank writes its data into one peer's parity-double-buffered
//              inbox, raises that peer's step word and adds what its own inbox received, so it reads nothing across
//              the links. Pull (groups of 3, 5, 6, 7): every rank copies its
//              partial into its own inbox, raises its ready word in every rank's flag block, waits until every rank
//              is ready and reads every rank's inbox across the peer mappings. Either way a rank raises its consumed
//              word in every rank's flag block at the end, which every rank waits for two epochs later before it
//              writes that inbox half again. Every wait is on the card's own memory. The epoch is a word of the
//              card's own flag block, so a recorded graph of a step's launches replays with no argument changing.
//              Every wait is bounded: a rank whose wait runs out of its budget records the word it waited on, tells
//              every other rank to stop, and its kernels end; the host reads the record after the step. Beside
//              the all-reduce, pairwise groups run its two halves apart: a reduce-scatter by rows (each rank ends
//              owning whole rows summed by the rank tree) and an in-place gather by rows of byte arrays (the
//              owners' MXFP4 codes and scales, or f32 rows).
// Example: let exchanges = flag_group(&cards, capacity, ExchangeWire::Bf16)?; exchanges[r].all_reduce(&partial, n, Some(&stream))?;
// =============================================================================

use std::fmt::Write;
use std::sync::Arc;

use tenta_tensor_parallel::partition::{TreeOperand, rank_tree_adds};

use crate::driver::{Arg, Card, DeviceBuffer, Function, LoadedModule, PinnedBuffer, Stream};
use crate::emitter::KernelPrelude;
use crate::engine::{ColumnField, EngineError, Exchange};
use crate::kernel::ArgKind;

type R<T> = Result<T, EngineError>;

fn fail<E: std::fmt::Debug>(e: E) -> EngineError {
    EngineError(format!("{e:?}"))
}

/// Word of a flag block that rank `q` raises to the epoch whose partial its own inbox holds: `READY + q`.
const READY: u32 = 0;
/// Word rank `q` raises to the epoch whose inboxes (and sums) it has read, so this card may overwrite those halves
/// two epochs later: `CONSUMED + q`.
const CONSUMED: u32 = 8;
/// Word rank `q` raises, in a two-shot epoch, to the epoch whose slice sums its inbox holds: `SUMMED + q`.
const SUMMED: u32 = 16;
/// The arrival counters of the kernel's blocks after its copy, its slice sums and its reads. The last block to
/// arrive is the one whose arrival makes the counter a multiple of the grid, so a counter some epochs skip stays
/// right.
const COPIED_BLOCKS: u32 = 24;
const SUMMED_BLOCKS: u32 = 25;
const CONSUMED_BLOCKS: u32 = 26;
/// The epoch of this rank's last all-reduce, in its own flag block: a kernel's blocks read it at their start and run
/// the epoch after it, and the last block to have consumed raises it, so the epoch lives on the card and a recorded
/// graph of a step replays with the epochs moving on.
const EPOCH: u32 = 27;
/// **The stop record** of a rank, in its own flag block: [`STOPPED`] is zero while the rank's exchange runs, else one
/// past the flag word whose wait ran out of the budget (`READY + q`, `CONSUMED + q` or `SUMMED + q`: rank `q` never
/// raised it; a pairwise step word as `STEP_WORDS + 32 (8 code + q) + block`, see [`wait_step`]); [`STOPPED_BY`] is
/// one past the rank whose wait ran out, written by that rank into every other rank's block; [`STOPPED_EPOCH`] the
/// epoch the wait was for and [`STOPPED_SEEN`] what the word held. A rank whose [`STOPPED`] or [`STOPPED_BY`] is set
/// runs no further exchange: every later kernel of it ends at its first wait.
const STOPPED: u32 = 28;
const STOPPED_BY: u32 = 29;
const STOPPED_EPOCH: u32 = 30;
const STOPPED_SEEN: u32 = 31;
/// The arrival counter of the pairwise kernel's blocks: `atom.inc` wraps it to zero at the last block of the grid,
/// whose size follows the length of the all-reduce.
const PUSHED_BLOCKS: u32 = 32;
/// **The pairwise kernel's step words**: word `STEP_WORDS + 32 c + b` of a rank's flag block is raised by block `b`
/// of the rank's peer of step code `c` to the epoch whose data that block wrote into this rank's inbox. Code `c` is
/// `s` for the reducing step at distance `2^s` and [`GATHER`]` + s` for the gathering one.
const STEP_WORDS: u32 = 64;
const GATHER: u32 = 4;
/// The most blocks a pairwise kernel runs (one step word each a step code).
const PUSH_BLOCKS: u32 = 32;
const FLAG_BYTES: usize = 4 * (STEP_WORDS + 8 * PUSH_BLOCKS) as usize;
/// **How long a rank waits on one flag word before it stops the group**: 5 s of the card's global nanosecond
/// timer, against the microseconds a wait takes when every rank runs (`TENTA_NVIDIA_TP_WAIT_MS` sets another, for
/// tests). A rank that died, returned or never launched its part of the step leaves the others waiting at most this
/// long (once a first rank stops, it tells the others, which stop at their next check).
pub(crate) const EXCHANGE_WAIT_BUDGET_NS: u64 = 5_000_000_000;
/// Flag reads of a wait between two looks at the stop words and the timer (a read takes about a microsecond, so a
/// look every few hundred microseconds): a wait met within them, as every wait of a running group is, never looks,
/// and a look's own reads cannot delay noticing a raised word.
const SPINS_PER_CHECK: u32 = 256;
/// Blocks of the kernel: few enough to be resident at once (a block waits for the others' arrival); each block
/// walks the elements with a grid stride.
const EXCHANGE_BLOCKS: u32 = 32;
const EXCHANGE_THREADS: u32 = 256;
/// The widest group the flag block holds words for.
const MAX_RANKS: usize = 8;

/// Thread zero waits until every rank's `word` of this card's flag block is at least `bound` (a register or an
/// immediate), then the block meets it. Every [`SPINS_PER_CHECK`] reads of a word it looks at this rank's stop words
/// and at the timer: a rank another stopped, or a wait past the budget `%rd63` from its first look, stops the block;
/// a wait that ran out first records itself ([`STOPPED`]) and raises [`STOPPED_BY`] in every other rank's block. The
/// block's barrier carries thread zero's stop to every thread, and a stopped block leaves the kernel (`quit`).
fn wait_all(ptx: &mut String, rank: usize, ranks: usize, word: u32, bound: &str, tag: &str) {
    let words: Vec<String> = (0..ranks)
        .map(|peer| {
            let w = word as usize + peer;
            format!(
                "    add.s64 %rd62, %rd{rank}, {};\n    mov.u32 %spin, 0;\n    mov.u32 %word, {};",
                4 * w,
                w + 1
            )
        })
        .collect();
    wait_words(ptx, rank, ranks, &words, bound, "%rd63", tag);
}

/// [`wait_all`] over the words each of `words` points `%rd62` at (`%word` one past the word the stop record names,
/// `%spin` zero), the budget in register `budget`.
fn wait_words(
    ptx: &mut String,
    rank: usize,
    ranks: usize,
    words: &[String],
    bound: &str,
    budget: &str,
    tag: &str,
) {
    let _ = writeln!(
        ptx,
        "    mov.u32 %stop, 0;\n    setp.ne.u32 %p, %r1, 0;\n    @%p bra {tag}_bar;\n    mov.u64 %rd58, 0;"
    );
    for (peer, setup) in words.iter().enumerate() {
        let _ = writeln!(ptx, "{setup}\n{tag}{peer}:");
        let _ = writeln!(
            ptx,
            "    ld.acquire.sys.global.u32 %v, [%rd62];\n    setp.ge.u32 %q, %v, {bound};\n    @%q bra {tag}{peer}_met;"
        );
        let _ = writeln!(
            ptx,
            "    add.u32 %spin, %spin, 1;\n    and.b32 %sa, %spin, {};\n    setp.ne.u32 %q, %sa, 0;\n    @%q bra {tag}{peer};",
            SPINS_PER_CHECK - 1
        );
        let _ = writeln!(
            ptx,
            "    ld.volatile.global.v2.u32 {{%sa, %sb}}, [%rd{rank}+{}];\n    or.b32 %sa, %sa, %sb;\n    setp.ne.u32 %q, %sa, 0;\n    @%q bra {tag}_stopped;",
            4 * STOPPED
        );
        let _ = writeln!(
            ptx,
            "    mov.u64 %rd59, %globaltimer;\n    setp.eq.u64 %q, %rd58, 0;\n    @%q add.u64 %rd58, %rd59, {budget};\n    setp.lt.u64 %q, %rd59, %rd58;\n    @%q bra {tag}{peer};\n    bra {tag}_late;\n{tag}{peer}_met:"
        );
    }
    let _ = writeln!(ptx, "    bra {tag}_bar;\n{tag}_late:");
    // the budget ran out on word `%word - 1`: the first block of this rank to see it records it, then every other
    // rank is told
    let _ = writeln!(
        ptx,
        "    add.s64 %rd59, %rd{rank}, {};\n    atom.global.cas.b32 %sa, [%rd59], 0, %word;\n    setp.ne.u32 %q, %sa, 0;\n    @%q bra {tag}_stopped;",
        4 * STOPPED
    );
    let _ = writeln!(
        ptx,
        "    mov.u32 %sb, {bound};\n    st.volatile.global.u32 [%rd{rank}+{}], %sb;\n    st.volatile.global.u32 [%rd{rank}+{}], %v;\n    fence.sc.sys;\n    mov.u32 %sb, {};",
        4 * STOPPED_EPOCH,
        4 * STOPPED_SEEN,
        rank + 1
    );
    for other in (0..ranks).filter(|&other| other != rank) {
        let _ = writeln!(
            ptx,
            "    st.release.sys.global.u32 [%rd{other}+{}], %sb;",
            4 * STOPPED_BY
        );
    }
    let _ = writeln!(
        ptx,
        "{tag}_stopped:\n    mov.u32 %stop, 1;\n{tag}_bar:\n    setp.ne.u32 %q, %stop, 0;\n    bar.red.or.pred %q, 0, %q;\n    @%q bra quit;"
    );
}

/// After the blocks' work: block barrier, then the last block to arrive on this card's `counter` raises word
/// `word + rank` of every rank's flag block to the epoch (and, with `advance`, this card's [`EPOCH`] word: every
/// block has read it by then, as every block arrived after its start).
fn arrive(
    ptx: &mut String,
    rank: usize,
    ranks: usize,
    counter: u32,
    word: u32,
    tag: &str,
    advance: bool,
) {
    let _ = writeln!(
        ptx,
        "    bar.sync 0;\n    setp.ne.u32 %p, %r1, 0;\n    @%p bra {tag}_done;"
    );
    ptx.push_str("    fence.sc.sys;\n");
    let _ = writeln!(ptx, "    add.s64 %rd60, %rd{rank}, {};", 4 * counter);
    ptx.push_str("    atom.add.acq_rel.sys.global.u32 %old, [%rd60], 1;\n");
    ptx.push_str("    mov.u32 %r2, %nctaid.x;\n    add.u32 %old, %old, 1;\n    rem.u32 %target, %old, %r2;\n");
    let _ = writeln!(
        ptx,
        "    setp.ne.u32 %p, %target, 0;\n    @%p bra {tag}_done;"
    );
    for peer in 0..ranks {
        let _ = writeln!(
            ptx,
            "    add.s64 %rd61, %rd{peer}, {};\n    st.release.sys.global.u32 [%rd61], %r3;",
            4 * (word as usize + rank)
        );
    }
    if advance {
        let _ = writeln!(
            ptx,
            "    st.relaxed.gpu.global.u32 [%rd{rank}+{}], %r3;",
            4 * EPOCH
        );
    }
    let _ = writeln!(ptx, "{tag}_done:");
}

/// The grid-stride walk over the elements `[%r13, %r14)`: `%r8` the element, `%r9` the stride, `%rd52` the
/// element's byte offset, `%r11` the element in the parity's half; the loop body runs between this and
/// [`walk_end`].
fn walk_begin(ptx: &mut String, tag: &str) {
    ptx.push_str("    mov.u32 %r6, %ctaid.x;\n    mov.u32 %r7, %ntid.x;\n    mad.lo.u32 %r8, %r6, %r7, %r1;\n");
    ptx.push_str("    add.u32 %r8, %r8, %r13;\n");
    ptx.push_str("    mov.u32 %r9, %nctaid.x;\n    mul.lo.u32 %r9, %r9, %r7;\n");
    let _ = writeln!(
        ptx,
        "{tag}:\n    setp.ge.u32 %p, %r8, %r14;\n    @%p bra {tag}_end;"
    );
    ptx.push_str("    mul.wide.u32 %rd52, %r8, 4;\n    add.u32 %r11, %r10, %r8;\n    mul.wide.u32 %rd51, %r11, 4;\n");
}

fn walk_end(ptx: &mut String, tag: &str) {
    let _ = writeln!(
        ptx,
        "    add.u32 %r8, %r8, %r9;\n    bra {tag};\n{tag}_end:"
    );
}

/// [`walk_begin`] over quads of four elements: `%r8` the quad, `%rd52` its byte offset in the partial, `%rd51` its byte
/// offset in the parity's half.
fn walk_begin_v4(ptx: &mut String, tag: &str) {
    ptx.push_str("    mov.u32 %r6, %ctaid.x;\n    mov.u32 %r7, %ntid.x;\n    mad.lo.u32 %r8, %r6, %r7, %r1;\n");
    ptx.push_str("    add.u32 %r8, %r8, %r13;\n");
    ptx.push_str("    mov.u32 %r9, %nctaid.x;\n    mul.lo.u32 %r9, %r9, %r7;\n");
    let _ = writeln!(
        ptx,
        "{tag}:\n    setp.ge.u32 %p, %r8, %r14;\n    @%p bra {tag}_end;"
    );
    ptx.push_str("    mul.wide.u32 %rd52, %r8, 16;\n    shl.b32 %r11, %r8, 2;\n    add.u32 %r11, %r10, %r11;\n    mul.wide.u32 %rd51, %r11, 4;\n");
}

/// `[%r13, %r14)` := rank `q`'s slice of the `n / 4` quads (`%r4` holds `n`).
fn slice_of_v4(ptx: &mut String, q: usize, ranks: usize) {
    let _ = writeln!(
        ptx,
        "    shr.u32 %r16, %r4, 2;\n    mul.lo.u32 %r13, %r16, {q};\n    div.u32 %r13, %r13, {ranks};\n    mul.lo.u32 %r14, %r16, {};\n    div.u32 %r14, %r14, {ranks};",
        q + 1
    );
}

/// The rank tree over `%f0..%f{ranks-1}`; returns the register of the root.
fn tree(
    ptx: &mut String,
    ranks: usize,
    adds: &[tenta_tensor_parallel::partition::TreeAdd],
) -> usize {
    let node = |operand: TreeOperand| match operand {
        TreeOperand::Leaf(leaf) => leaf,
        TreeOperand::Node(index) => ranks + index,
    };
    for (index, add) in adds.iter().enumerate() {
        let _ = writeln!(
            ptx,
            "    add.rn.f32 %f{}, %f{}, %f{};",
            ranks + index,
            node(add.left),
            node(add.right)
        );
    }
    if adds.is_empty() {
        0
    } else {
        ranks + adds.len() - 1
    }
}

/// `all_reduce(partial, inbox0.., n, cap, flags0..)` of rank `rank`. A rank's inbox is its partial's copies
/// `[parity][cap]` f32 then its slice sums `[parity][cap]`, epoch `e` (one past this card's [`EPOCH`] word) using
/// parity `e & 1`.
///
/// One-shot:
/// 1. waits until every rank consumed epoch `e - 2` (nothing to wait for in the first two);
/// 2. copies the `n` f32 of `partial` into its own inbox's half of the parity;
/// 3. the last block raises its ready word in every rank's flag block;
/// 4. waits until every rank's ready word is `e`;
/// 5. adds every rank's half of the parity (read across the peer mappings) by the rank tree into `partial`;
/// 6. the last block raises its consumed word in every rank's flag block.
///
/// Two-shot (`two_shot`, for long partials: each card reads `2 (N - 1) / N` of a partial instead of `N - 1`): step
/// 5 adds only the rank's own slice, into `partial` and its sums half; the last block raises its summed word; once
/// every rank's summed word is `e` it reads every other slice from its owner's sums; then step 6. Every element is
/// the same rank-tree sum of the same partials either way.
///
/// Storing into every peer's inbox instead (and reading only the own) measured three to five times slower on four
/// 3090s behind one host bridge: a card's peer stores to more than one card at once collapse in throughput, its
/// peer loads do not.
///
/// Every wait is bounded by the `budget` parameter (nanoseconds; see [`wait_all`]). With `fault` (fault injection,
/// `--diagnostics nvidia-tp-fault`) the rank runs no exchange from that epoch on: its kernels end at once, as a rank
/// that stopped would.
fn exchange_kernel(rank: usize, ranks: usize, two_shot: bool, fault: Option<u32>) -> R<String> {
    let adds = rank_tree_adds(ranks).map_err(fail)?;
    let mut ptx = prologue(rank, ranks, fault, 24, 64, &[]);
    // the parity's half, in elements: (e & 1) * cap; the sums' half 2 * cap past it
    ptx.push_str("    and.b32 %r10, %r3, 1;\n    mul.lo.u32 %r10, %r10, %r5;\n");
    ptx.push_str("    shl.b32 %r15, %r5, 3;\n    cvt.u64.u32 %rd56, %r15;\n");
    // 1
    ptx.push_str(
        "    setp.gt.u32 %q, %r3, 2;\n    sub.u32 %t, %r3, 2;\n    selp.u32 %t, %t, 0, %q;\n",
    );
    wait_all(&mut ptx, rank, ranks, CONSUMED, "%t", "free");
    // 2
    if two_shot {
        ptx.push_str("    shr.u32 %r14, %r4, 2;\n    mov.u32 %r13, 0;\n");
        walk_begin_v4(&mut ptx, "copy");
        ptx.push_str("    add.s64 %rd53, %rd40, %rd52;\n    ld.global.v4.f32 {%f0, %f1, %f2, %f3}, [%rd53];\n");
        let _ = writeln!(
            ptx,
            "    add.s64 %rd54, %rd{}, %rd51;\n    st.global.v4.f32 [%rd54], {{%f0, %f1, %f2, %f3}};",
            10 + rank
        );
    } else {
        ptx.push_str("    mov.u32 %r13, 0;\n    mov.u32 %r14, %r4;\n");
        walk_begin(&mut ptx, "copy");
        ptx.push_str("    add.s64 %rd53, %rd40, %rd52;\n    ld.global.f32 %f0, [%rd53];\n");
        let _ = writeln!(
            ptx,
            "    add.s64 %rd54, %rd{}, %rd51;\n    st.global.f32 [%rd54], %f0;",
            10 + rank
        );
    }
    walk_end(&mut ptx, "copy");
    // 3
    arrive(&mut ptx, rank, ranks, COPIED_BLOCKS, READY, "copied", false);
    // 4
    wait_all(&mut ptx, rank, ranks, READY, "%r3", "ready");
    // 5: every rank's copy of the elements this rank sums, read across the peer mappings
    if two_shot {
        slice_of_v4(&mut ptx, rank, ranks);
        walk_begin_v4(&mut ptx, "sum");
        for q in 0..ranks {
            let _ = writeln!(
                ptx,
                "    add.s64 %rd{}, %rd{}, %rd51;\n    ld.global.cg.v4.f32 {{%f{}, %f{}, %f{}, %f{}}}, [%rd{}];",
                20 + q,
                10 + q,
                4 * q,
                4 * q + 1,
                4 * q + 2,
                4 * q + 3,
                20 + q
            );
        }
        let node = |operand: TreeOperand| match operand {
            TreeOperand::Leaf(leaf) => 4 * leaf,
            TreeOperand::Node(index) => 4 * (ranks + index),
        };
        for (index, add) in adds.iter().enumerate() {
            for c in 0..4 {
                let _ = writeln!(
                    ptx,
                    "    add.rn.f32 %f{}, %f{}, %f{};",
                    4 * (ranks + index) + c,
                    node(add.left) + c,
                    node(add.right) + c
                );
            }
        }
        let root = if adds.is_empty() {
            0
        } else {
            4 * (ranks + adds.len() - 1)
        };
        let _ = writeln!(
            ptx,
            "    add.s64 %rd55, %rd40, %rd52;\n    st.global.v4.f32 [%rd55], {{%f{}, %f{}, %f{}, %f{}}};",
            root,
            root + 1,
            root + 2,
            root + 3
        );
        let _ = writeln!(
            ptx,
            "    add.s64 %rd57, %rd{}, %rd51;\n    add.s64 %rd57, %rd57, %rd56;\n    st.global.v4.f32 [%rd57], {{%f{}, %f{}, %f{}, %f{}}};",
            10 + rank,
            root,
            root + 1,
            root + 2,
            root + 3
        );
        walk_end(&mut ptx, "sum");
        arrive(
            &mut ptx,
            rank,
            ranks,
            SUMMED_BLOCKS,
            SUMMED,
            "summed",
            false,
        );
        wait_all(&mut ptx, rank, ranks, SUMMED, "%r3", "sums");
        // every other rank's slice from its owner's sums
        for q in (0..ranks).filter(|&q| q != rank) {
            slice_of_v4(&mut ptx, q, ranks);
            let tag = format!("gather{q}");
            walk_begin_v4(&mut ptx, &tag);
            let _ = writeln!(
                ptx,
                "    add.s64 %rd57, %rd{}, %rd51;\n    add.s64 %rd57, %rd57, %rd56;\n    ld.global.cg.v4.f32 {{%f0, %f1, %f2, %f3}}, [%rd57];",
                10 + q
            );
            ptx.push_str("    add.s64 %rd55, %rd40, %rd52;\n    st.global.v4.f32 [%rd55], {%f0, %f1, %f2, %f3};\n");
            walk_end(&mut ptx, &tag);
        }
    } else {
        walk_begin(&mut ptx, "sum");
        for q in 0..ranks {
            let _ = writeln!(
                ptx,
                "    add.s64 %rd{}, %rd{}, %rd51;\n    ld.global.cg.f32 %f{q}, [%rd{}];",
                20 + q,
                10 + q,
                20 + q
            );
        }
        let root = tree(&mut ptx, ranks, &adds);
        let _ = writeln!(
            ptx,
            "    add.s64 %rd55, %rd40, %rd52;\n    st.global.f32 [%rd55], %f{root};"
        );
        walk_end(&mut ptx, "sum");
    }
    // 6
    arrive(
        &mut ptx,
        rank,
        ranks,
        CONSUMED_BLOCKS,
        CONSUMED,
        "consumed",
        true,
    );
    ptx.push_str("quit:\n    ret;\n}\n");
    Ok(ptx)
}

/// The entry, parameters and registers both variants share, `%r<r_regs>` and `%rd<rd_regs>` declared, through the
/// injected fault's check: `%rd63` the budget, `%rd{q}` rank `q`'s flag block, `%rd{10 + q}` its inbox, `%rd40` the
/// partial, `%r3` the epoch, `%r4` the length, `%r5` the `cap` argument, `%r1` the thread. `extra` parameters follow
/// the budget (the row kernels' widths and second field); the caller loads them.
fn prologue(
    rank: usize,
    ranks: usize,
    fault: Option<u32>,
    r_regs: usize,
    rd_regs: usize,
    extra: &[&str],
) -> String {
    let mut ptx = String::new();
    ptx.push_str(".version 7.8\n.target sm_86\n.address_size 64\n\n.visible .entry all_reduce(\n");
    let mut params = vec![".u64 partial".to_string()];
    params.extend((0..ranks).map(|q| format!(".u64 inbox{q}")));
    params.extend([".u32 n", ".u32 cap"].map(String::from));
    params.extend((0..ranks).map(|q| format!(".u64 flags{q}")));
    params.push(".u64 budget".to_string());
    params.extend(extra.iter().map(|p| (*p).to_string()));
    let params: Vec<String> = params.iter().map(|p| format!("    .param {p}")).collect();
    ptx.push_str(&params.join(",\n"));
    ptx.push_str("\n)\n{\n");
    let _ = writeln!(
        ptx,
        "    .reg .pred %p, %q;\n    .reg .b32 %r<{r_regs}>, %v, %t, %old, %target;"
    );
    let _ = writeln!(ptx, "    .reg .b64 %rd<{rd_regs}>;\n    .reg .f32 %f<96>;");
    ptx.push_str("    .reg .b32 %sa, %sb, %spin, %stop, %word;\n    .reg .b32 %h<4>;\n    .reg .b16 %hb<2>;\n");
    ptx.push_str("    ld.param.u64 %rd63, [budget];\n");
    for q in 0..ranks {
        let _ = writeln!(ptx, "    ld.param.u64 %rd{q}, [flags{q}];");
        let _ = writeln!(ptx, "    ld.param.u64 %rd{}, [inbox{q}];", 10 + q);
    }
    ptx.push_str("    ld.param.u64 %rd40, [partial];\n");
    let _ = writeln!(
        ptx,
        "    ld.relaxed.gpu.global.u32 %r3, [%rd{rank}+{}];\n    add.u32 %r3, %r3, 1;",
        4 * EPOCH
    );
    ptx.push_str("    ld.param.u32 %r4, [n];\n    ld.param.u32 %r5, [cap];\n");
    ptx.push_str("    mov.u32 %r1, %tid.x;\n");
    if let Some(epoch) = fault {
        let _ = writeln!(ptx, "    setp.ge.u32 %p, %r3, {epoch};\n    @%p bra quit;");
    }
    ptx
}

/// **One reducing step of a rank's pairwise exchange.** At distance `2^level` the rank and `peer` hold the same
/// segment `base` of level `level` (the `2^level` segments the units are cut into, `segment`); the rank writes the
/// half `send` of it (a segment of level `level + 1`) into the peer's inbox and adds the half `keep` it received,
/// its own value the left operand when `own_left`. The gathering step of the same level writes `keep` back and
/// receives `send`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PairStep {
    level: u32,
    peer: usize,
    base: u32,
    keep: u32,
    send: u32,
    own_left: bool,
}

/// The reducing steps of `rank` in a group of `ranks` (2, 4 or 8), level 0 first. The rank tree of a power of two
/// pairs the leaves `(0, 1), (2, 3), ..` first and the lower half of every subtree is its left operand, so the step
/// at distance `2^s` adds the subtree sums of level `s` exactly as the tree does.
///
/// # Errors
/// A group that is not a power of two in `2..=8`, or a rank outside it.
fn pairwise_steps(rank: usize, ranks: usize) -> R<Vec<PairStep>> {
    if !(2..=MAX_RANKS).contains(&ranks) || !ranks.is_power_of_two() || rank >= ranks {
        return Err(EngineError(format!(
            "a pairwise exchange of rank {rank} of {ranks} (2, 4 or 8 ranks)"
        )));
    }
    let mut base = 0;
    Ok((0..ranks.trailing_zeros())
        .map(|level| {
            let bit = u32::from((rank >> level) & 1 == 1);
            let step = PairStep {
                level,
                peer: rank ^ (1 << level),
                base,
                keep: 2 * base + bit,
                send: 2 * base + 1 - bit,
                own_left: bit == 0,
            };
            base = step.keep;
            step
        })
        .collect())
}

/// Units `[lo, hi)` of segment `index` of level `level` when `units` are cut into `2^level` segments; a segment's two
/// halves are segments `2 index` and `2 index + 1` of the next level.
#[cfg(test)]
const fn segment(units: u32, level: u32, index: u32) -> (u32, u32) {
    ((units * index) >> level, (units * (index + 1)) >> level)
}

/// `[%r13, %r14)` := segment `index` of level `level` of the `%r16` quads.
fn segment_ptx(ptx: &mut String, level: u32, index: u32) {
    let _ = writeln!(
        ptx,
        "    mul.lo.u32 %r13, %r16, {index};\n    shr.b32 %r13, %r13, {level};\n    mul.lo.u32 %r14, %r16, {};\n    shr.b32 %r14, %r14, {level};",
        index + 1
    );
}

/// The walk of units `[%r13, %r14)` in which unit `u` is always thread `u mod T` of the grid (`%r20` the thread,
/// `%r21` the grid's threads), so on every rank and at every step one thread holds a unit and the block of a step
/// word wrote or reads exactly the units its peer's same block did: `%r8` the unit, `%rd52` its byte offset in the
/// partial (`bytes` a unit), `%rd51` its byte offset in the step's area (`%rd42` past the unit `%r15`).
fn units_begin(ptx: &mut String, tag: &str, bytes: u32, area_bytes: u32) {
    ptx.push_str("    rem.u32 %r23, %r13, %r21;\n    sub.u32 %r8, %r20, %r23;\n    setp.lt.u32 %p, %r20, %r23;\n    @%p add.u32 %r8, %r8, %r21;\n    add.u32 %r8, %r8, %r13;\n");
    let _ = writeln!(
        ptx,
        "{tag}:\n    setp.ge.u32 %p, %r8, %r14;\n    @%p bra {tag}_end;\n    mul.wide.u32 %rd52, %r8, {bytes};\n    sub.u32 %r24, %r8, %r15;\n    mul.wide.u32 %rd51, %r24, {area_bytes};\n    add.s64 %rd51, %rd51, %rd42;"
    );
}

fn units_end(ptx: &mut String, tag: &str) {
    let _ = writeln!(
        ptx,
        "    add.u32 %r8, %r8, %r21;\n    bra {tag};\n{tag}_end:"
    );
}

/// The registers of `width` f32 from register `first` on: `{%f0, %f1, %f2, %f3}` or `%f0`.
fn regs(first: usize, width: usize) -> String {
    if width == 1 {
        format!("%f{first}")
    } else {
        let names: Vec<String> = (first..first + width).map(|f| format!("%f{f}")).collect();
        format!("{{{}}}", names.join(", "))
    }
}

/// `ld`/`st` of `width` f32 (`.v4` for four).
fn vector(width: usize) -> &'static str {
    if width == 4 { ".v4" } else { "" }
}

/// **What a pairwise exchange carries between cards**: each value rounded to BF16 (the default: the range of the `f32`,
/// so no partial overflows), rounded to f16 (a developer plan value: three more mantissa bits, a range of 65,504) or the
/// partials' exact `f32` (`--exchange-precision f32`, a plan entry). A quad crosses in eight bytes over a
/// 16-bit wire, and a rank adds its own value rounded as it rounds what it sends, so every rank of a pair adds the same
/// two numbers in the same order and the group's sums stay one on every rank; the last level's sum is rounded once
/// more, so a result is the same whether the one-shot, the two-shot or the reduce-scatter produced it. A tail element
/// past the quads crosses as the rounded value's `f32`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExchangeWire {
    F32,
    Bf16,
    F16,
}

impl ExchangeWire {
    /// The bytes `width` values take in a peer's area.
    const fn area_bytes(self, width: usize) -> u32 {
        match (self, width) {
            (Self::Bf16 | Self::F16, 4) => 8,
            _ => 4 * width as u32,
        }
    }

    /// Whether the wire carries 16-bit values.
    const fn narrow(self) -> bool {
        !matches!(self, Self::F32)
    }

    /// The wire's word.
    pub const fn name(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::Bf16 => "bf16",
            Self::F16 => "f16",
        }
    }

    /// The precision plan's encoding of the wire (fixed codes: `f32` 0, BF16 1, FP16 2).
    pub(crate) const fn plan_encoding(self) -> u32 {
        match self {
            Self::F32 => 0,
            Self::Bf16 => 1,
            Self::F16 => 2,
        }
    }
}

/// Rounds the `width` f32 of registers `%f{first}..` to the wire's 16 bits in place (round to nearest, ties to even),
/// the packed pairs left in `%h0` and `%h1` for a quad.
fn round_wire(ptx: &mut String, wire: ExchangeWire, first: usize, width: usize) {
    let pack = match wire {
        ExchangeWire::Bf16 => "cvt.rn.bf16x2.f32",
        ExchangeWire::F16 => "cvt.rn.f16x2.f32",
        ExchangeWire::F32 => return,
    };
    if width == 4 {
        let _ = writeln!(
            ptx,
            "    {pack} %h0, %f{}, %f{first};\n    {pack} %h1, %f{}, %f{};",
            first + 1,
            first + 3,
            first + 2
        );
        expand_wire(ptx, wire, first);
    } else {
        let _ = writeln!(ptx, "    {pack} %h2, %f{first}, %f{first};");
        match wire {
            ExchangeWire::Bf16 => {
                let _ = writeln!(
                    ptx,
                    "    and.b32 %h2, %h2, 0xFFFF0000;\n    mov.b32 %f{first}, %h2;"
                );
            }
            _ => {
                let _ = writeln!(
                    ptx,
                    "    mov.b32 {{%hb0, %hb1}}, %h2;\n    cvt.f32.f16 %f{first}, %hb0;"
                );
            }
        }
    }
}

/// The four f32 of the 16-bit pairs in `%h0` and `%h1`, into registers `%f{first}..`.
fn expand_wire(ptx: &mut String, wire: ExchangeWire, first: usize) {
    for (pair, f) in [(0, first), (1, first + 2)] {
        if wire == ExchangeWire::Bf16 {
            let _ = writeln!(
                ptx,
                "    shl.b32 %h2, %h{pair}, 16;\n    mov.b32 %f{f}, %h2;\n    and.b32 %h3, %h{pair}, 0xFFFF0000;\n    mov.b32 %f{}, %h3;",
                f + 1
            );
        } else {
            let _ = writeln!(
                ptx,
                "    mov.b32 {{%hb0, %hb1}}, %h{pair};\n    cvt.f32.f16 %f{f}, %hb0;\n    cvt.f32.f16 %f{}, %hb1;",
                f + 1
            );
        }
    }
}

/// The units of the walk set up before: each one's `width` f32 of the partial written into `peer`'s area. Over a BF16
/// wire the values cross rounded, and with `round_own` the rank keeps the rounded values in its partial too (the
/// gathering steps: every rank then holds the bits the owner sent).
fn send_units(
    ptx: &mut String,
    peer: usize,
    width: usize,
    wire: ExchangeWire,
    round_own: bool,
    tag: &str,
) {
    units_begin(ptx, tag, 4 * width as u32, wire.area_bytes(width));
    let v = vector(width);
    let _ = writeln!(
        ptx,
        "    add.s64 %rd53, %rd40, %rd52;\n    ld.global{v}.f32 {}, [%rd53];\n    add.s64 %rd54, %rd{}, %rd51;",
        regs(0, width),
        10 + peer,
    );
    match wire {
        ExchangeWire::F32 => {
            let _ = writeln!(ptx, "    st.global{v}.f32 [%rd54], {};", regs(0, width));
        }
        ExchangeWire::Bf16 | ExchangeWire::F16 => {
            round_wire(ptx, wire, 0, width);
            if width == 4 {
                ptx.push_str("    st.global.v2.b32 [%rd54], {%h0, %h1};\n");
            } else {
                let _ = writeln!(ptx, "    st.global.f32 [%rd54], %f0;");
            }
            if round_own {
                let _ = writeln!(ptx, "    st.global{v}.f32 [%rd53], {};", regs(0, width));
            }
        }
    }
    units_end(ptx, tag);
}

/// The units of the walk set up before: the partial's value and what this rank's area received, added with the
/// rank's own value the left operand when `own_left`, into the partial (a 16-bit wire rounds the sum once more when it
/// is the last level's, so a result is the same whichever kernel produced it); without `add`, what was received is
/// copied.
fn take_units(
    ptx: &mut String,
    rank: usize,
    width: usize,
    add: Option<(bool, bool)>,
    wire: ExchangeWire,
    tag: &str,
) {
    units_begin(ptx, tag, 4 * width as u32, wire.area_bytes(width));
    let v = vector(width);
    let _ = writeln!(ptx, "    add.s64 %rd55, %rd{}, %rd51;", 10 + rank);
    if wire.narrow() && width == 4 {
        ptx.push_str("    ld.global.cg.v2.b32 {%h0, %h1}, [%rd55];\n");
        expand_wire(ptx, wire, 4);
    } else {
        let _ = writeln!(ptx, "    ld.global.cg{v}.f32 {}, [%rd55];", regs(4, width));
    }
    combine_received(ptx, width, add, wire);
    units_end(ptx, tag);
}

/// What follows the load of a received unit (`%f4..` its values): the partial's value and the received one added, with
/// the rank's own value the left operand when `own_left`, into the partial (a 16-bit wire rounds the sum once more when
/// it is the last level's); without `add`, what was received is copied.
fn combine_received(ptx: &mut String, width: usize, add: Option<(bool, bool)>, wire: ExchangeWire) {
    let v = vector(width);
    ptx.push_str("    add.s64 %rd53, %rd40, %rd52;\n");
    match add {
        Some((own_left, last)) => {
            let _ = writeln!(ptx, "    ld.global{v}.f32 {}, [%rd53];", regs(0, width));
            round_wire(ptx, wire, 0, width);
            for c in 0..width {
                let (left, right) = if own_left { (c, 4 + c) } else { (4 + c, c) };
                let _ = writeln!(ptx, "    add.rn.f32 %f{}, %f{left}, %f{right};", 8 + c);
            }
            if last {
                round_wire(ptx, wire, 8, width);
            }
            let _ = writeln!(ptx, "    st.global{v}.f32 [%rd53], {};", regs(8, width));
        }
        None => {
            let _ = writeln!(ptx, "    st.global{v}.f32 [%rd53], {};", regs(4, width));
        }
    }
}

/// The block's writes of this step are done: thread zero raises step word `code` of this block in `peer`'s flag
/// block to the epoch.
fn signal(ptx: &mut String, peer: usize, code: u32, tag: &str) {
    let _ = writeln!(
        ptx,
        "    bar.sync 0;\n    setp.ne.u32 %p, %r1, 0;\n    @%p bra {tag}_sent;\n    mul.wide.u32 %rd66, %r22, 4;\n    add.s64 %rd66, %rd66, {};\n    add.s64 %rd66, %rd66, %rd{peer};\n    st.release.sys.global.u32 [%rd66], %r3;\n{tag}_sent:",
        4 * (STEP_WORDS + PUSH_BLOCKS * code)
    );
}

/// The block waits until its step word `code` in this card's flag block is the epoch, raised by `peer`. The `order`th
/// wait of the kernel has `order / 16` of the budget more, so a rank that waits on a peer which itself waits on a
/// stopped rank is told by that peer before its own budget runs out, and the record names the stopped rank. The stop
/// record names the word as `STEP_WORDS + 32 (8 code + peer) + block`.
fn wait_step(
    ptx: &mut String,
    rank: usize,
    ranks: usize,
    peer: usize,
    code: u32,
    order: u32,
    tag: &str,
) {
    let _ = writeln!(
        ptx,
        "    shr.u64 %rd57, %rd63, 4;\n    mul.lo.u64 %rd57, %rd57, {order};\n    add.u64 %rd57, %rd57, %rd63;"
    );
    let setup = format!(
        "    mul.wide.u32 %rd62, %r22, 4;\n    add.s64 %rd62, %rd62, {};\n    add.s64 %rd62, %rd62, %rd{rank};\n    mov.u32 %spin, 0;\n    add.u32 %word, %r22, {};",
        4 * (STEP_WORDS + PUSH_BLOCKS * code),
        STEP_WORDS + PUSH_BLOCKS * (8 * code + peer as u32) + 1
    );
    wait_words(ptx, rank, ranks, &[setup], "%r3", "%rd57", tag);
}

/// The units of the walk set up before, in-band: each one's quad (four f32 of the partial, rounded to the 16-bit wire)
/// written into `peer`'s area as one 16-byte line `{pair, epoch, pair, epoch}`, so the receiver learns that the line has
/// arrived from the line itself.
fn send_lines(ptx: &mut String, peer: usize, wire: ExchangeWire, tag: &str) {
    units_begin(ptx, tag, 16, 16);
    let _ = writeln!(
        ptx,
        "    add.s64 %rd53, %rd40, %rd52;\n    ld.global.v4.f32 {}, [%rd53];\n    add.s64 %rd54, %rd{}, %rd51;",
        regs(0, 4),
        10 + peer,
    );
    round_wire(ptx, wire, 0, 4);
    ptx.push_str("    st.volatile.global.v4.b32 [%rd54], {%h0, %r3, %h1, %r3};\n");
    units_end(ptx, tag);
}

/// The units of the walk set up before, in-band: each one's line in this rank's own area is read until both of its
/// flag words hold the epoch (the two pairs of a line were written with them, as one store), then added as
/// [`take_units`] adds a received quad. A thread waits at most the budget `%rd57` from its first look and ends the
/// moment a stop is recorded: it then records the stop as [`wait_words`] does (naming the step word `%word`, told to
/// every other rank) and leaves its units; the block meets after the units and quits if any thread stopped.
fn take_lines(
    ptx: &mut String,
    rank: usize,
    ranks: usize,
    add: (bool, bool),
    wire: ExchangeWire,
    tag: &str,
) {
    units_begin(ptx, tag, 16, 16);
    let _ = writeln!(ptx, "    add.s64 %rd55, %rd{}, %rd51;", 10 + rank);
    let _ = writeln!(
        ptx,
        "{tag}_poll:\n    ld.volatile.global.v4.b32 {{%la, %lb, %lc, %ld}}, [%rd55];\n    setp.eq.u32 %p, %lb, %r3;\n    setp.eq.u32 %q, %ld, %r3;\n    and.pred %p, %p, %q;\n    @%p bra {tag}_got;"
    );
    let _ = writeln!(
        ptx,
        "    add.u32 %spin, %spin, 1;\n    and.b32 %sa, %spin, {};\n    setp.ne.u32 %q, %sa, 0;\n    @%q bra {tag}_poll;",
        SPINS_PER_CHECK - 1
    );
    let _ = writeln!(
        ptx,
        "    ld.volatile.global.v2.u32 {{%sa, %sb}}, [%rd{rank}+{}];\n    or.b32 %sa, %sa, %sb;\n    setp.ne.u32 %q, %sa, 0;\n    @%q bra {tag}_stopped;",
        4 * STOPPED
    );
    let _ = writeln!(
        ptx,
        "    mov.u64 %rd59, %globaltimer;\n    setp.eq.u64 %q, %rd58, 0;\n    @%q add.u64 %rd58, %rd59, %rd57;\n    setp.lt.u64 %q, %rd59, %rd58;\n    @%q bra {tag}_poll;"
    );
    // the budget ran out: the first thread of this rank to see it records the word, then every other rank is told
    let _ = writeln!(
        ptx,
        "    setp.ne.u32 %q, %lb, %r3;\n    selp.u32 %v, %lb, %ld, %q;\n    add.s64 %rd59, %rd{rank}, {};\n    atom.global.cas.b32 %sa, [%rd59], 0, %word;\n    setp.ne.u32 %q, %sa, 0;\n    @%q bra {tag}_stopped;",
        4 * STOPPED
    );
    let _ = writeln!(
        ptx,
        "    st.volatile.global.u32 [%rd{rank}+{}], %r3;\n    st.volatile.global.u32 [%rd{rank}+{}], %v;\n    fence.sc.sys;\n    mov.u32 %sb, {};",
        4 * STOPPED_EPOCH,
        4 * STOPPED_SEEN,
        rank + 1
    );
    for other in (0..ranks).filter(|&other| other != rank) {
        let _ = writeln!(
            ptx,
            "    st.release.sys.global.u32 [%rd{other}+{}], %sb;",
            4 * STOPPED_BY
        );
    }
    let _ = writeln!(
        ptx,
        "{tag}_stopped:\n    mov.u32 %stop, 1;\n    bra {tag}_end;\n{tag}_got:"
    );
    ptx.push_str("    mov.b32 %h0, %la;\n    mov.b32 %h1, %lc;\n");
    expand_wire(ptx, wire, 4);
    combine_received(ptx, 4, Some(add), wire);
    units_end(ptx, tag);
}

/// **The in-band all-reduce of rank `rank`** (pairwise, one-shot, a 16-bit wire, a whole number of quads): the kernel of
/// [`push_kernel`] whose steps carry no step word. A quad crosses as a 16-byte line holding its two pairs of 16-bit values
/// and the epoch twice, so the receiver finds a line arrived by reading the line (a store of a line is seen whole or
/// not at all at the grain of its two eight-byte halves, each with its flag), and the sender's block neither fences
/// nor meets before it signals. Two assumptions are empirical, as in NCCL's LL protocol: a 16-byte store and load are
/// atomic at the grain of their two eight-byte halves on sm_86 over PCIe (PTX promises no single-copy atomicity for
/// vectors; the free-running test, run long and on real cards, is the check), and a payload of an earlier kernel in the
/// same area (the reduce-scatter and the gather share the inbox) never has both flag words equal to the current epoch
/// by accident, a chance of about 2^-64 for data. The adds, their order and the rounding are the one-shot kernel's; the epochs, the
/// parities, the wait for the consumed words and the arrival at the end are too.
fn lines_kernel(rank: usize, ranks: usize, fault: Option<u32>, wire: ExchangeWire) -> R<String> {
    if !wire.narrow() {
        return Err(EngineError(
            "an in-band exchange needs a 16-bit wire".into(),
        ));
    }
    let steps = pairwise_steps(rank, ranks)?;
    let levels = steps.len() as u32;
    let mut ptx = prologue(rank, ranks, fault, 32, 72, &[]).replacen(
        "    ld.param.u64 %rd63, [budget];\n",
        "    .reg .b32 %la, %lb, %lc, %ld;\n    ld.param.u64 %rd63, [budget];\n",
        1,
    );
    push_start(&mut ptx, rank, ranks, levels);
    ptx.push_str("    mov.u32 %r15, 0;\n");
    for step in &steps {
        let s = step.level;
        level_area(&mut ptx, s);
        ptx.push_str("    mov.u32 %r13, 0;\n    mov.u32 %r14, %r16;\n");
        send_lines(&mut ptx, step.peer, wire, &format!("lsend{s}"));
        // the budget of the wait: later steps have more, as in `wait_step`
        let _ = writeln!(
            ptx,
            "    shr.u64 %rd57, %rd63, 4;\n    mul.lo.u64 %rd57, %rd57, {s};\n    add.u64 %rd57, %rd57, %rd63;\n    mov.u64 %rd58, 0;\n    mov.u32 %spin, 0;\n    mov.u32 %stop, 0;\n    add.u32 %word, %r22, {};",
            STEP_WORDS + PUSH_BLOCKS * (8 * s + step.peer as u32) + 1
        );
        take_lines(
            &mut ptx,
            rank,
            ranks,
            (step.own_left, s + 1 == levels),
            wire,
            &format!("ltake{s}"),
        );
        ptx.push_str(
            "    setp.ne.u32 %q, %stop, 0;\n    bar.red.or.pred %q, 0, %q;\n    @%q bra quit;\n",
        );
    }
    push_end(&mut ptx, rank, ranks);
    Ok(ptx)
}

/// **`all_reduce` of rank `rank`, pairwise** (groups of 2, 4 and 8; same parameters as [`exchange_kernel`], `cap` a
/// multiple of `4 * ranks`). A rank's inbox is `[parity][max(levels, 2) * cap]` f32, epoch `e` using parity
/// `e & 1`. Every block, on the units the walk gives it ([`units_begin`]):
///
/// 1. waits until every rank consumed epoch `e - 2`;
/// 2. one-shot: at each level, writes its whole partial into the peer's area of the level (`level * cap` f32 in),
///    raises the peer's step word, waits for its own and adds what it received into the partial;
/// 3. two-shot (whole quads only): the reducing steps write the `send` half of the segment, quads at their place in
///    the segment `base` within the level's area (`2 cap - 2 cap / 2^level` f32 in), and add the `keep` half, so the
///    rank ends holding segment `keep` of the last level summed; the gathering steps, last level first, write the
///    rank's segment `keep` to the same peer and copy the `send` segment it received into the partial;
/// 4. the last block raises its consumed word in every rank's flag block and advances the epoch.
///
/// Every element's adds are the rank tree's ([`pairwise_steps`]), so the bits are the pull kernel's. A rank reads
/// only its own card's memory, and writes into one peer at a time. A rank whose stop words are set runs nothing.
fn push_kernel(
    rank: usize,
    ranks: usize,
    two_shot: bool,
    fault: Option<u32>,
    wire: ExchangeWire,
) -> R<String> {
    let steps = pairwise_steps(rank, ranks)?;
    let levels = steps.len() as u32;
    let mut ptx = prologue(rank, ranks, fault, 32, 72, &[]);
    push_start(&mut ptx, rank, ranks, levels);
    if two_shot {
        let area = |ptx: &mut String, level: u32| {
            if level == 0 {
                ptx.push_str("    mov.u64 %rd42, %rd41;\n");
            } else {
                let _ = writeln!(
                    ptx,
                    "    shr.u32 %r17, %r5, {};\n    shl.b32 %r18, %r5, 1;\n    sub.u32 %r17, %r18, %r17;\n    mul.wide.u32 %rd43, %r17, 4;\n    add.s64 %rd42, %rd41, %rd43;",
                    level - 1
                );
            }
        };
        let start = |ptx: &mut String, step: &PairStep| {
            let _ = writeln!(
                ptx,
                "    mul.lo.u32 %r15, %r16, {};\n    shr.b32 %r15, %r15, {};",
                step.base, step.level
            );
        };
        for step in &steps {
            let s = step.level;
            area(&mut ptx, s);
            start(&mut ptx, step);
            segment_ptx(&mut ptx, s + 1, step.send);
            send_units(&mut ptx, step.peer, 4, wire, false, &format!("rsend{s}"));
            signal(&mut ptx, step.peer, s, &format!("rsig{s}"));
            wait_step(&mut ptx, rank, ranks, step.peer, s, s, &format!("rwait{s}"));
            segment_ptx(&mut ptx, s + 1, step.keep);
            take_units(
                &mut ptx,
                rank,
                4,
                Some((step.own_left, s + 1 == levels)),
                wire,
                &format!("radd{s}"),
            );
        }
        for (order, step) in steps.iter().rev().enumerate() {
            let s = step.level;
            area(&mut ptx, s);
            start(&mut ptx, step);
            segment_ptx(&mut ptx, s + 1, step.keep);
            send_units(&mut ptx, step.peer, 4, wire, true, &format!("gsend{s}"));
            signal(&mut ptx, step.peer, GATHER + s, &format!("gsig{s}"));
            wait_step(
                &mut ptx,
                rank,
                ranks,
                step.peer,
                GATHER + s,
                levels + order as u32,
                &format!("gwait{s}"),
            );
            segment_ptx(&mut ptx, s + 1, step.send);
            take_units(&mut ptx, rank, 4, None, wire, &format!("gcopy{s}"));
        }
    } else {
        ptx.push_str("    mov.u32 %r15, 0;\n");
        // the whole quads, then the one to three elements past them
        let whole = "    mov.u32 %r13, 0;\n    mov.u32 %r14, %r16;\n";
        let tail = "    shl.b32 %r13, %r16, 2;\n    mov.u32 %r14, %r4;\n";
        for step in &steps {
            let s = step.level;
            let _ = writeln!(
                ptx,
                "    mul.wide.u32 %rd43, %r5, {};\n    add.s64 %rd42, %rd41, %rd43;",
                4 * s
            );
            ptx.push_str(whole);
            send_units(&mut ptx, step.peer, 4, wire, false, &format!("osend{s}"));
            ptx.push_str(tail);
            send_units(&mut ptx, step.peer, 1, wire, false, &format!("otsend{s}"));
            signal(&mut ptx, step.peer, s, &format!("osig{s}"));
            wait_step(&mut ptx, rank, ranks, step.peer, s, s, &format!("owait{s}"));
            ptx.push_str(whole);
            take_units(
                &mut ptx,
                rank,
                4,
                Some((step.own_left, s + 1 == levels)),
                wire,
                &format!("oadd{s}"),
            );
            ptx.push_str(tail);
            take_units(
                &mut ptx,
                rank,
                1,
                Some((step.own_left, s + 1 == levels)),
                wire,
                &format!("otadd{s}"),
            );
        }
    }
    push_end(&mut ptx, rank, ranks);
    Ok(ptx)
}

/// The start every pairwise kernel shares, after its prologue: a rank whose stop words are set runs nothing; `%r22`
/// the block, `%r20` the thread in the grid and `%r21` the grid's threads; `%rd41` the byte offset of the epoch's
/// parity among the inbox's `max(levels, 2)` areas a parity; `%r16` the quads of the length; then the wait until
/// every rank consumed epoch `e - 2`.
fn push_start(ptx: &mut String, rank: usize, ranks: usize, levels: u32) {
    let areas = levels.max(2);
    let _ = writeln!(
        ptx,
        "    ld.volatile.global.v2.u32 {{%sa, %sb}}, [%rd{rank}+{}];\n    or.b32 %sa, %sa, %sb;\n    setp.ne.u32 %q, %sa, 0;\n    @%q bra quit;",
        4 * STOPPED
    );
    ptx.push_str("    mov.u32 %r22, %ctaid.x;\n    mov.u32 %r7, %ntid.x;\n    mad.lo.u32 %r20, %r22, %r7, %r1;\n    mov.u32 %r21, %nctaid.x;\n    mul.lo.u32 %r21, %r21, %r7;\n");
    // the parity's areas, in bytes: (e & 1) * areas * cap * 4
    let _ = writeln!(
        ptx,
        "    and.b32 %r10, %r3, 1;\n    mul.lo.u32 %r10, %r10, {areas};\n    mul.wide.u32 %rd41, %r10, %r5;\n    shl.b64 %rd41, %rd41, 2;\n    shr.u32 %r16, %r4, 2;"
    );
    ptx.push_str(
        "    setp.gt.u32 %q, %r3, 2;\n    sub.u32 %t, %r3, 2;\n    selp.u32 %t, %t, 0, %q;\n",
    );
    wait_all(ptx, rank, ranks, CONSUMED, "%t", "free");
}

/// The end every pairwise kernel shares: every block has read what it received, and the last to arrive on the card
/// (an arrival counted at the card's own scope) releases the consumed words, one system fence ahead of the stores, and
/// the epoch.
fn push_end(ptx: &mut String, rank: usize, ranks: usize) {
    let _ = writeln!(
        ptx,
        "    bar.sync 0;\n    setp.ne.u32 %p, %r1, 0;\n    @%p bra quit;\n    add.s64 %rd60, %rd{rank}, {};\n    mov.u32 %r2, %nctaid.x;\n    sub.u32 %r2, %r2, 1;\n    atom.acq_rel.gpu.global.inc.u32 %old, [%rd60], %r2;\n    setp.ne.u32 %p, %old, %r2;\n    @%p bra quit;\n    fence.acq_rel.sys;",
        4 * PUSHED_BLOCKS
    );
    for peer in 0..ranks {
        let _ = writeln!(
            ptx,
            "    add.s64 %rd61, %rd{peer}, {};\n    st.relaxed.sys.global.u32 [%rd61], %r3;",
            4 * (CONSUMED as usize + rank)
        );
    }
    let _ = writeln!(
        ptx,
        "    st.relaxed.gpu.global.u32 [%rd{rank}+{}], %r3;\nquit:\n    ret;\n}}",
        4 * EPOCH
    );
}

/// **The row counts a fused all-reduce takes** ([`fused_prelude`]): one block a row, each with its own step word, at most
/// [`PUSH_BLOCKS`]. A lone row is left to the separate exchange, whose blocks share its units: one block walking a whole
/// row and its norm alone ran a lone decode row 1.5 % slower served, where eight rows ran 2.3 % faster fused (the bits
/// are the same either way, `a_fused_norm_is_the_all_reduce_then_the_norm`).
pub(crate) const FUSED_ROWS: std::ops::RangeInclusive<u32> = 2..=PUSH_BLOCKS;

/// **The rows from which a pair's Gemma 4 pass runs its exchanges beside its products** (`DenseEngine`'s
/// `ExchangeOverlap`): vLLM 0.34 splits a step into two micro-batches from 512 prefill tokens
/// (`dbo_prefill_token_threshold`). Below it a span's product re-reads the weights for too few rows; a decode pass (at
/// most 128 rows, 32 fused) never takes it.
pub(crate) const OVERLAP_FROM_ROWS: u32 = 512;

/// **The spans of rows such a pass is cut into** after each layer's attention: span `s`'s all-reduce runs beside span
/// `s + 1`'s product, and only the last span's feed-forward exchange stands alone. Two, as vLLM's two micro-batches:
/// on a 3090 pair four spans of a 1,024-row pass ran its 2K prompt 3 % slower than two (traced, a diagnostic), each
/// span's products re-reading the weights for a quarter of the rows while the all-reduce's blocks take the SMs beside
/// them.
pub(crate) const OVERLAP_SPANS: usize = 2;

/// **The one-shot all-reduce of a pair's rank `rank`, run by a row kernel ahead of its own work** (a [`KernelPrelude`]:
/// `crate::emitter::kernels::rms_norm::add_rms_quantize_after_f32`, the Gemma 4 sandwiches): the kernel's block `b`
/// (256 threads, at most [`FUSED_ROWS`] blocks) exchanges row `b` of the outer kernel's parameter `partial` (`w` f32 a
/// row, the outer kernel's `w`, a multiple of 4) with the peer's block `b` and leaves the pair's sum in it, then the
/// kernel's norm reads it after a barrier. The protocol is [`push_kernel`]'s one-shot step, the units of row `b` walked by
/// the block's own threads: the epoch from this card's [`EPOCH`] word, the parity's area, the wait for the consumed words of
/// epoch `e - 2`, each quad rounded to the wire into the peer's area at its place in the pass, the block's step word raised
/// in the peer's flag block, the wait for its own, the add (the rank's own value the left operand on rank zero, the sum
/// rounded once more on a 16-bit wire), and the last block's arrival raising the consumed words and the epoch. A row's sum
/// is so every other kernel's sum of it, bit for bit, and every wait is bounded by the budget; a stopped rank's blocks
/// leave the kernel at its `quit`. Parameters `x_inbox0, x_inbox1, x_cap, x_flags0, x_flags1, x_budget`
/// ([`FlagExchange::fused_arguments`]).
///
/// # Errors
/// A rank outside a pair.
pub(crate) fn fused_prelude(
    rank: usize,
    wire: ExchangeWire,
    fault: Option<u32>,
    partial: &str,
) -> R<KernelPrelude> {
    let ranks = 2;
    let steps = pairwise_steps(rank, ranks)?;
    let step = steps[0];
    let mut ptx = String::from("{\n");
    ptx.push_str("    .reg .pred %p, %q;\n    .reg .b32 %r<32>, %v, %t, %old, %target;\n    .reg .b64 %rd<72>;\n");
    ptx.push_str("    .reg .f32 %f<16>;\n    .reg .b32 %sa, %sb, %spin, %stop, %word;\n    .reg .b32 %h<4>;\n    .reg .b16 %hb<2>;\n");
    ptx.push_str("    ld.param.u64 %rd63, [x_budget];\n");
    for q in 0..ranks {
        let _ = writeln!(ptx, "    ld.param.u64 %rd{q}, [x_flags{q}];");
        let _ = writeln!(ptx, "    ld.param.u64 %rd{}, [x_inbox{q}];", 10 + q);
    }
    let _ = writeln!(ptx, "    ld.param.u64 %rd40, [{partial}];");
    let _ = writeln!(
        ptx,
        "    ld.relaxed.gpu.global.u32 %r3, [%rd{rank}+{}];\n    add.u32 %r3, %r3, 1;",
        4 * EPOCH
    );
    ptx.push_str("    ld.param.u32 %r5, [x_cap];\n    mov.u32 %r1, %tid.x;\n");
    if let Some(epoch) = fault {
        let _ = writeln!(ptx, "    setp.ge.u32 %p, %r3, {epoch};\n    @%p bra quit;");
    }
    let _ = writeln!(
        ptx,
        "    ld.volatile.global.v2.u32 {{%sa, %sb}}, [%rd{rank}+{}];\n    or.b32 %sa, %sa, %sb;\n    setp.ne.u32 %q, %sa, 0;\n    @%q bra quit;",
        4 * STOPPED
    );
    // the block is the row: its step word is the block's, and its units are walked by its own threads
    ptx.push_str(
        "    mov.u32 %r22, %ctaid.x;\n    mov.u32 %r20, %r1;\n    mov.u32 %r21, %ntid.x;\n",
    );
    // the parity's areas, in bytes: (e & 1) * 2 * cap * 4 (a pair's one level, two areas a parity)
    ptx.push_str("    and.b32 %r10, %r3, 1;\n    mul.lo.u32 %r10, %r10, 2;\n    mul.wide.u32 %rd41, %r10, %r5;\n    shl.b64 %rd41, %rd41, 2;\n    mov.u64 %rd42, %rd41;\n");
    ptx.push_str(
        "    setp.gt.u32 %q, %r3, 2;\n    sub.u32 %t, %r3, 2;\n    selp.u32 %t, %t, 0, %q;\n",
    );
    wait_all(&mut ptx, rank, ranks, CONSUMED, "%t", "x_free");
    // the row's quads [b w / 4, (b + 1) w / 4), at their place in the pass
    ptx.push_str("    ld.param.u32 %r16, [w];\n    shr.u32 %r16, %r16, 2;\n    mul.lo.u32 %r13, %r22, %r16;\n    add.u32 %r14, %r13, %r16;\n    mov.u32 %r15, 0;\n");
    send_units(&mut ptx, step.peer, 4, wire, false, "x_send");
    signal(&mut ptx, step.peer, 0, "x_sig");
    wait_step(&mut ptx, rank, ranks, step.peer, 0, 0, "x_wait");
    take_units(
        &mut ptx,
        rank,
        4,
        Some((step.own_left, true)),
        wire,
        "x_add",
    );
    // the last block to arrive releases the consumed words and the epoch; every thread then meets its block
    let _ = writeln!(
        ptx,
        "    bar.sync 0;\n    setp.ne.u32 %p, %r1, 0;\n    @%p bra x_arrived;\n    add.s64 %rd60, %rd{rank}, {};\n    mov.u32 %r2, %nctaid.x;\n    sub.u32 %r2, %r2, 1;\n    atom.acq_rel.gpu.global.inc.u32 %old, [%rd60], %r2;\n    setp.ne.u32 %p, %old, %r2;\n    @%p bra x_arrived;\n    fence.acq_rel.sys;",
        4 * PUSHED_BLOCKS
    );
    for peer in 0..ranks {
        let _ = writeln!(
            ptx,
            "    add.s64 %rd61, %rd{peer}, {};\n    st.relaxed.sys.global.u32 [%rd61], %r3;",
            4 * (CONSUMED as usize + rank)
        );
    }
    let _ = writeln!(
        ptx,
        "    st.relaxed.gpu.global.u32 [%rd{rank}+{}], %r3;\nx_arrived:\n    bar.sync 0;\n}}",
        4 * EPOCH
    );
    let mut params: Vec<(String, ArgKind)> = (0..ranks)
        .map(|q| (format!("x_inbox{q}"), ArgKind::U64))
        .collect();
    params.push(("x_cap".into(), ArgKind::U32));
    params.extend((0..ranks).map(|q| (format!("x_flags{q}"), ArgKind::U64)));
    params.push(("x_budget".into(), ArgKind::U64));
    Ok(KernelPrelude { params, text: ptx })
}

/// `[%r13, %r14)` := the units of rows `segment(rows, level, index)` (`%r4` the rows), `per` units a row.
fn row_segment_ptx(ptx: &mut String, level: u32, index: u32, per: &str) {
    let _ = writeln!(
        ptx,
        "    mul.lo.u32 %r13, %r4, {index};\n    shr.b32 %r13, %r13, {level};\n    mul.lo.u32 %r13, %r13, {per};\n    mul.lo.u32 %r14, %r4, {};\n    shr.b32 %r14, %r14, {level};\n    mul.lo.u32 %r14, %r14, {per};",
        index + 1
    );
}

/// `%rd42` := the byte offset of area `level` of the epoch's parity (`level * cap` f32 in).
fn level_area(ptx: &mut String, level: u32) {
    let _ = writeln!(
        ptx,
        "    mul.wide.u32 %rd43, %r5, {};\n    add.s64 %rd42, %rd41, %rd43;",
        4 * level
    );
}

/// The rows `[lo, hi)` rank `rank` of a pairwise group of `ranks` owns of `rows` after [`scatter_kernel`]: segment
/// `keep` of its last reducing step, at the deepest level, of the rows.
///
/// # Errors
/// A group the pairwise exchange does not run.
pub(crate) fn owned_rows(rank: usize, ranks: usize, rows: u32) -> R<(u32, u32)> {
    let steps = pairwise_steps(rank, ranks)?;
    let last = steps.last().ok_or("a pairwise group of one rank")?;
    let level = steps.len() as u32;
    let index = u64::from(last.keep);
    let rows = u64::from(rows);
    let cut = |i: u64| u32::try_from((rows * i) >> level).unwrap_or(u32::MAX);
    Ok((cut(index), cut(index + 1)))
}

/// **The reduce-scatter by rows of rank `rank`, pairwise** (groups of 2, 4 and 8): `partial` holds `n` rows of
/// `row_quads` quads of f32; the reducing steps of the two-shot all-reduce ([`push_kernel`]) over segments of whole
/// rows (`segment(rows, level, index)`), each step's received half at its own place in the step's area (`level *
/// cap` f32 in, as the one-shot's), so the rank ends holding its rows ([`owned_rows`]) summed by the rank tree and
/// every other row of `partial` partly summed. Every element of the owned rows has the adds of the all-reduce, in
/// the same order. The waits, stop record, parity and consumed words are the pairwise kernel's.
fn scatter_kernel(rank: usize, ranks: usize, fault: Option<u32>, wire: ExchangeWire) -> R<String> {
    let steps = pairwise_steps(rank, ranks)?;
    let levels = steps.len() as u32;
    let mut ptx = prologue(rank, ranks, fault, 32, 72, &[".u32 row_quads"]);
    ptx.push_str("    ld.param.u32 %r25, [row_quads];\n");
    push_start(&mut ptx, rank, ranks, levels);
    ptx.push_str("    mov.u32 %r15, 0;\n");
    for step in &steps {
        let s = step.level;
        level_area(&mut ptx, s);
        row_segment_ptx(&mut ptx, s + 1, step.send, "%r25");
        send_units(&mut ptx, step.peer, 4, wire, false, &format!("ssend{s}"));
        signal(&mut ptx, step.peer, s, &format!("ssig{s}"));
        wait_step(&mut ptx, rank, ranks, step.peer, s, s, &format!("swait{s}"));
        row_segment_ptx(&mut ptx, s + 1, step.keep, "%r25");
        take_units(
            &mut ptx,
            rank,
            4,
            Some((step.own_left, s + 1 == levels)),
            wire,
            &format!("sadd{s}"),
        );
    }
    push_end(&mut ptx, rank, ranks);
    Ok(ptx)
}

/// **The gather by rows of rank `rank`, pairwise**, in place: two row-major arrays of `n` rows (`partial`, `units0`
/// sixteen-byte units a row, and `field1`, `units1`; `units1` zero for one array), each rank holding its own rows
/// ([`owned_rows`]); the gathering steps of the two-shot all-reduce, deepest level first, over segments of whole
/// rows: at distance `2^s` the rank writes its segment `keep` of both arrays into the peer's area of level `s`
/// (`partial`'s units at their own place, `field1`'s past every row of `partial`) and copies the `send` segment it
/// received into its arrays. Bytes are moved, never computed, so every rank ends with every rank's rows.
fn gather_kernel(rank: usize, ranks: usize, fault: Option<u32>) -> R<String> {
    let steps = pairwise_steps(rank, ranks)?;
    let levels = steps.len() as u32;
    let mut ptx = prologue(
        rank,
        ranks,
        fault,
        32,
        72,
        &[".u64 field1", ".u32 units0", ".u32 units1"],
    );
    ptx.push_str("    ld.param.u64 %rd44, [field1];\n    ld.param.u32 %r25, [units0];\n    ld.param.u32 %r26, [units1];\n    mov.u64 %rd45, %rd40;\n");
    // the byte offset of `field1` in an area: every row of `partial` before it
    ptx.push_str("    mul.lo.u32 %r27, %r4, %r25;\n    mul.wide.u32 %rd46, %r27, 16;\n");
    push_start(&mut ptx, rank, ranks, levels);
    ptx.push_str("    mov.u32 %r15, 0;\n");
    for (order, step) in steps.iter().rev().enumerate() {
        let s = step.level;
        let fields = |ptx: &mut String, index: u32, f: &dyn Fn(&mut String, &str)| {
            level_area(ptx, s);
            row_segment_ptx(ptx, s + 1, index, "%r25");
            ptx.push_str("    mov.u64 %rd40, %rd45;\n");
            f(ptx, "a");
            row_segment_ptx(ptx, s + 1, index, "%r26");
            ptx.push_str("    mov.u64 %rd40, %rd44;\n    add.s64 %rd42, %rd42, %rd46;\n");
            f(ptx, "b");
        };
        fields(&mut ptx, step.keep, &|ptx, field| {
            send_units(
                ptx,
                step.peer,
                4,
                ExchangeWire::F32,
                false,
                &format!("gsend{s}{field}"),
            );
        });
        signal(&mut ptx, step.peer, GATHER + s, &format!("gsig{s}"));
        wait_step(
            &mut ptx,
            rank,
            ranks,
            step.peer,
            GATHER + s,
            order as u32,
            &format!("gwait{s}"),
        );
        fields(&mut ptx, step.send, &|ptx, field| {
            take_units(
                ptx,
                rank,
                4,
                None,
                ExchangeWire::F32,
                &format!("gcopy{s}{field}"),
            );
        });
    }
    push_end(&mut ptx, rank, ranks);
    Ok(ptx)
}

/// The most arrays one gather by columns moves ([`columns_kernel`]): an attended row's codes, scales and sums.
const COLUMN_FIELDS: usize = 3;

/// **The gather by columns of rank `rank` inside its pair `{2k, 2k + 1}`** of a pairwise group of `ranks` (the whole
/// group on a pair; past it a grid's key-head group of two sequence slices, ADR-0049 amendment of 2026-12-19): up to
/// [`COLUMN_FIELDS`] arrays, each `own{f}` of `n` rows of `units{f}` sixteen-byte units (the rank's columns, rows
/// packed) and `whole{f}` of `n` rows of `2 units{f}` units; rank `r`'s columns of a row land at units
/// `(r mod 2) units{f}..(r mod 2 + 1) units{f}` of that row of `whole{f}` on both ranks of the pair. The rank writes
/// every array's packed rows into its level-0 peer's area of level 0, one after another (`own0` is the kernel's
/// `partial`), and its own columns straight into its own `whole`; raises the gathering step's word, waits for its own,
/// and copies what it received into its `whole` at the peer's columns. Bytes are moved, never computed, and no rank
/// writes outside its pair. The waits, stop record, parity (over the group's own levels) and consumed words are the
/// pairwise kernel's, every rank of the group taking the epoch, so the epochs it takes interleave with every other
/// kernel of the exchange. A unit is the same thread of the grid on both ranks ([`units_begin`]), so the block that
/// raises a step word wrote exactly the units its peer's same block copies.
///
/// # Errors
/// A group the pairwise exchange does not run.
fn columns_kernel(rank: usize, ranks: usize, fault: Option<u32>) -> R<String> {
    let steps = pairwise_steps(rank, ranks)?;
    let levels = u32::try_from(steps.len()).map_err(fail)?;
    let step = steps
        .first()
        .ok_or_else(|| EngineError(format!("a gather by columns of {ranks} ranks")))?;
    let mut params: Vec<String> = (1..COLUMN_FIELDS).map(|f| format!(".u64 own{f}")).collect();
    params.extend((0..COLUMN_FIELDS).map(|f| format!(".u64 whole{f}")));
    params.extend((0..COLUMN_FIELDS).map(|f| format!(".u32 units{f}")));
    let params: Vec<&str> = params.iter().map(String::as_str).collect();
    let mut ptx = prologue(rank, ranks, fault, 40, 72, &params);
    // `own{f}` in %rd44 + f (own0 is `partial`), `whole{f}` in %rd47 + f, `units{f}` in %r25 + f; `%rd67` a field's
    // place in the area
    ptx.push_str("    mov.u64 %rd44, %rd40;\n");
    for f in 1..COLUMN_FIELDS {
        let _ = writeln!(ptx, "    ld.param.u64 %rd{}, [own{f}];", 44 + f);
    }
    for f in 0..COLUMN_FIELDS {
        let _ = writeln!(
            ptx,
            "    ld.param.u64 %rd{}, [whole{f}];\n    ld.param.u32 %r{}, [units{f}];",
            47 + f,
            25 + f
        );
    }
    push_start(&mut ptx, rank, ranks, levels);
    level_area(&mut ptx, 0);
    ptx.push_str("    mov.u32 %r15, 0;\n");
    // the units of field `f` and its place in the area: every row of the fields before it
    let field = |ptx: &mut String, f: usize| {
        ptx.push_str("    mov.u64 %rd67, 0;\n");
        for before in 0..f {
            let _ = writeln!(
                ptx,
                "    mul.lo.u32 %r28, %r4, %r{};\n    mul.wide.u32 %rd68, %r28, 16;\n    add.s64 %rd67, %rd67, %rd68;",
                25 + before
            );
        }
        let _ = writeln!(
            ptx,
            "    mov.u32 %r13, 0;\n    mul.lo.u32 %r14, %r4, %r{};",
            25 + f
        );
    };
    // `%rd56` := the address in `whole{f}` of unit `%r8` of the packed rows at the columns of rank `columns`
    let whole_unit = |ptx: &mut String, f: usize, columns: usize| {
        let _ = writeln!(
            ptx,
            "    div.u32 %r29, %r8, %r{units};\n    mul.lo.u32 %r30, %r29, %r{units};\n    sub.u32 %r30, %r8, %r30;\n    \
             mul.lo.u32 %r31, %r{units}, {columns};\n    add.u32 %r30, %r30, %r31;\n    shl.b32 %r31, %r{units}, 1;\n    \
             mad.lo.u32 %r30, %r29, %r31, %r30;\n    mul.wide.u32 %rd56, %r30, 16;\n    add.s64 %rd56, %rd{whole}, %rd56;",
            units = 25 + f,
            whole = 47 + f
        );
    };
    for f in 0..COLUMN_FIELDS {
        field(&mut ptx, f);
        let tag = format!("csend{f}");
        units_begin(&mut ptx, &tag, 16, 16);
        let _ = writeln!(
            ptx,
            "    add.s64 %rd51, %rd51, %rd67;\n    add.s64 %rd53, %rd{}, %rd52;\n    ld.global.v4.b32 {{%r32, %r33, %r34, %r35}}, [%rd53];\n    \
             add.s64 %rd54, %rd{}, %rd51;\n    st.global.v4.b32 [%rd54], {{%r32, %r33, %r34, %r35}};",
            44 + f,
            10 + step.peer
        );
        whole_unit(&mut ptx, f, rank % 2);
        ptx.push_str("    st.global.v4.b32 [%rd56], {%r32, %r33, %r34, %r35};\n");
        units_end(&mut ptx, &tag);
    }
    signal(&mut ptx, step.peer, GATHER, "csig");
    wait_step(&mut ptx, rank, ranks, step.peer, GATHER, 0, "cwait");
    for f in 0..COLUMN_FIELDS {
        field(&mut ptx, f);
        let tag = format!("ctake{f}");
        units_begin(&mut ptx, &tag, 16, 16);
        let _ = writeln!(
            ptx,
            "    add.s64 %rd51, %rd51, %rd67;\n    add.s64 %rd55, %rd{}, %rd51;\n    ld.global.cg.v4.b32 {{%r32, %r33, %r34, %r35}}, [%rd55];",
            10 + rank
        );
        whole_unit(&mut ptx, f, step.peer % 2);
        ptx.push_str("    st.global.v4.b32 [%rd56], {%r32, %r33, %r34, %r35};\n");
        units_end(&mut ptx, &tag);
    }
    push_end(&mut ptx, rank, ranks);
    Ok(ptx)
}

/// **The blocks of a pairwise all-reduce of `elements`**: one a 8,192 quads (two-shot: 16,384, its steps carrying
/// half and a quarter of the partial) between 8 and [`PUSH_BLOCKS`] (two-shot: 16), and no more than one a 256
/// quads. More blocks writing at once across the links slow every one of them: on four 3090s the two-shot of 256
/// rows of 5120 took 379 us on 16 blocks, 517 on 32 and 1,182 on 64, and the one-shot of 8 rows 35 us on 8 blocks
/// against 49 on 32.
fn push_blocks(elements: u32, two_shot: bool) -> u32 {
    let quads = elements.div_ceil(4);
    let (per, most) = if two_shot {
        (16_384, 16)
    } else {
        (8_192, PUSH_BLOCKS)
    };
    (quads / per)
        .clamp(8, most)
        .min(quads.div_ceil(EXCHANGE_THREADS))
        .max(1)
}

/// Elements from which a pull all-reduce runs two-shot (16 decode rows of a 5120 hidden width do, one does not).
const TWO_SHOT_FROM: u32 = 16_384;

/// Elements from which a pairwise all-reduce of more than two ranks runs two-shot (32 rows of a 5120 hidden width
/// do, 16 do not); a pair runs one-shot at every length, one step that moves what two-shot's two do. On four 3090s
/// the one-shot of 16 rows took 51 us against two-shot's 54, of 32 rows 80 against 74.
pub(crate) const PUSH_TWO_SHOT_FROM: u32 = 163_840;

/// Elements up to which a pairwise all-reduce over a 16-bit wire runs in-band ([`lines_kernel`]), a multiple of four (2 decode rows of a 5120
/// hidden width: on four 3090s it wins at 1 and 2 rows and loses from 3, its lines being twice the bytes).
const INBAND_UP_TO: u32 = 2 * 5120;

/// The `cap` of the pairwise kernels for partials of up to `capacity` f32: a whole number of quads for every segment of
/// the deepest level.
const fn push_stride(capacity: usize, ranks: usize) -> usize {
    capacity.next_multiple_of(4 * ranks)
}

/// Bytes of one rank's inbox for partials of up to `capacity` f32 in a group of `ranks`, either variant: two
/// parities of two halves (pull), or of `max(levels, 2)` areas of the pairwise stride.
const fn inbox_bytes(capacity: usize, ranks: usize) -> usize {
    let levels = ranks.next_power_of_two().trailing_zeros() as usize;
    let areas = if levels > 2 { levels } else { 2 };
    let pull = 4 * capacity;
    let push = 2 * areas * push_stride(capacity, ranks);
    4 * if push > pull { push } else { pull }
}

/// The device bytes one rank of a group of `ranks` allocates for its exchange of partials of up to `capacity` f32:
/// its inbox and its flag block, each at what its allocation takes on a discrete card (`held::held_bytes`: the flag
/// block a granule; a card that shares the host's memory is its machine's one, so no group runs on one). The kernels'
/// modules hold nothing the card's free memory shows.
pub(crate) fn rank_bytes(capacity: usize, ranks: usize) -> u64 {
    crate::engine::held::held_bytes(
        [inbox_bytes(capacity, ranks) as u64, FLAG_BYTES as u64],
        false,
    )
}

/// **Which kernels a group's all-reduce runs.** Both add by the rank tree, so the bits are the same.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Variant {
    /// Every rank copies its partial into its own inbox and reads every rank's across the peer mappings.
    Pull,
    /// Pairwise steps: every rank writes into one peer's inbox at a time and reads only its own card's memory
    /// (groups of 2, 4 and 8).
    Push,
}

/// The variant a group of `ranks` runs: [`Variant::Push`] for 2, 4 and 8 ranks, [`Variant::Pull`] for the others.
pub(crate) fn variant(ranks: usize) -> Variant {
    if !ranks.is_power_of_two() {
        Variant::Pull
    } else {
        Variant::Push
    }
}

/// One rank's end of the flag all-reduce.
pub(crate) struct FlagExchange {
    rank: usize,
    ranks: usize,
    pieces: u32,
    variant: Variant,
    /// What the partials cross as.
    wire: ExchangeWire,
    one_shot: Function,
    two_shot: Function,
    /// The in-band one-shot ([`lines_kernel`]) and the length in f32 up to which it runs: a pairwise group with a 16-bit
    /// wire.
    inband: Option<(Function, u32)>,
    /// The reduce-scatter and the gather by rows ([`scatter_kernel`], [`gather_kernel`]): pairwise groups only.
    rows: Option<(Function, Function)>,
    /// The gather by columns inside every pair of ranks ([`columns_kernel`]): the pushing variant's.
    columns: Option<Function>,
    /// Rows from which [`Exchange::owned_rows`] answers (see [`scatter_default`]).
    scatter_from: Option<u32>,
    _modules: Vec<Arc<LoadedModule>>,
    _inbox: DeviceBuffer,
    flag_block: DeviceBuffer,
    /// Every rank's inbox and flag block, in rank order (this rank's own among them).
    inboxes: Vec<u64>,
    flags: Vec<u64>,
    capacity: u32,
    /// The kernels' `cap` argument: the capacity (pull) or [`push_stride`] (pairwise).
    stride: u32,
    /// The bound of every wait, in nanoseconds of the card's global timer.
    budget: u64,
    /// The epoch from which this rank runs no exchange (fault injection), as every kernel of it was built.
    fault: Option<u32>,
}

/// **What the host reads of a rank's flag block after a step**: its epoch and its stop record (see [`STOPPED`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StopRecord {
    pub(crate) epoch: u32,
    stopped: u32,
    stopped_by: u32,
    stopped_epoch: u32,
    stopped_seen: u32,
}

impl StopRecord {
    /// The record of an exchange that runs at `epoch` (a host test's rank).
    #[cfg(test)]
    pub(crate) const fn running(epoch: u32) -> Self {
        Self {
            epoch,
            stopped: 0,
            stopped_by: 0,
            stopped_epoch: 0,
            stopped_seen: 0,
        }
    }

    /// Whether this rank's exchange stopped.
    pub(crate) const fn stopped(&self) -> bool {
        self.stopped != 0 || self.stopped_by != 0
    }

    /// Whether this rank's own wait ran out (it is not only told by another).
    pub(crate) const fn timed_out(&self) -> bool {
        self.stopped != 0
    }

    /// The record of rank `rank` in words, or `None` while its exchange runs.
    pub(crate) fn describe(&self, rank: usize) -> Option<String> {
        if self.stopped > STEP_WORDS {
            let word = self.stopped - 1 - STEP_WORDS;
            let block = word % PUSH_BLOCKS;
            let peer = word / PUSH_BLOCKS % 8;
            let code = word / PUSH_BLOCKS / 8;
            let (name, step, level) = match code {
                0 => ("ready", "reducing", 0),
                c if c < GATHER => ("summed", "reducing", c),
                c => ("gathered", "gathering", c - GATHER),
            };
            Some(format!(
                "rank {rank} timed out waiting for rank {peer} at its {name} word (the {step} step at distance {}, \
                 block {block}) of all-reduce epoch {}, which held {}",
                1 << level,
                self.stopped_epoch,
                self.stopped_seen
            ))
        } else if self.stopped != 0 {
            let word = self.stopped - 1;
            let (name, base) = match word {
                w if w < CONSUMED => ("ready", READY),
                w if w < SUMMED => ("consumed", CONSUMED),
                _ => ("summed", SUMMED),
            };
            Some(format!(
                "rank {rank} timed out waiting for rank {} at its {name} word (flag word {word}) of all-reduce epoch {}, \
                 which held {}",
                word - base,
                self.stopped_epoch,
                self.stopped_seen
            ))
        } else if self.stopped_by != 0 {
            Some(format!(
                "rank {rank} stopped by rank {}, whose wait timed out",
                self.stopped_by - 1
            ))
        } else {
            None
        }
    }
}

/// The wait budget a group is built with: [`EXCHANGE_WAIT_BUDGET_NS`] unless `TENTA_NVIDIA_TP_WAIT_MS` names
/// another (milliseconds, at least one).
pub(crate) fn wait_budget() -> u64 {
    std::env::var("TENTA_NVIDIA_TP_WAIT_MS")
        .ok()
        .and_then(|ms| ms.trim().parse::<u64>().ok())
        .filter(|&ms| ms > 0)
        .map_or(EXCHANGE_WAIT_BUDGET_NS, |ms| ms.saturating_mul(1_000_000))
}

/// **Rows from which a pass's two reductions a layer run by rows** (a reduce-scatter, each rank adding the residual
/// and taking the norm and the quantiser on its own rows, then a gather of the codes) instead of an all-reduce, for a
/// group of `ranks`. Never below the group's size (a rank of fewer rows would own none).
/// **Where the reductions by rows are the faster, measured**: a pair of RTX 3090s (1, 3) from 64 rows, where a
/// reduce-scatter and a gather of the codes take 59.9 us against the all-reduce's 71.7 (163.3 against 248.7 at
/// 256 rows), while at 8 to 32 rows the two kernels' latency costs more than the bytes they save (decode steps of
/// 8 and 16 rows 1.1-1.6 ms slower, of 32 rows even); and four (0, 1, 3, 4) from 24 rows: the prompt passes of 256
/// rows (32 clients of 512-token prompts, cache and speculation off: 405 to 448 output tok/s) and the decode steps
/// of 24 to 56 rows (`tp_step`, two alternating rounds: 24 rows 22.05-22.84 -> 21.31-21.41 ms, 32 rows 24.79-24.92 ->
/// 23.83-23.91, 48 rows 35.83-35.89 -> 33.28-33.99), while 8 and 16 rows lose (14.76 -> 16.42, 18.94 -> 19.21 ms)
/// and 20 rows are even. Groups of eight have not been measured and keep the all-reduce.
const fn scatter_default(ranks: usize) -> Option<u32> {
    match ranks {
        2 => Some(64),
        4 => Some(24),
        _ => None,
    }
}

/// The exchanges of a group over `cards` (rank `r` on `cards[r]`) carrying `wire`, each for partials of up to `capacity`
/// f32: peer access between every pair, each rank's inbox and flag block, and its kernel.
///
/// Every wait is bounded by `TENTA_NVIDIA_TP_WAIT_MS` or [`EXCHANGE_WAIT_BUDGET_NS`]; `--diagnostics nvidia-tp-fault`
/// injects a fault (`crate::diagnostics::tp_fault`).
///
/// # Errors
/// A group outside `2..=8`, a refused peer access, allocation or module load.
pub(crate) fn flag_group(
    cards: &[Arc<Card>],
    capacity: usize,
    wire: ExchangeWire,
) -> R<Vec<FlagExchange>> {
    flag_group_with(
        cards,
        capacity,
        wait_budget(),
        crate::diagnostics::tp_fault_at(),
        variant(cards.len()),
        wire,
    )
}

/// **The wire of a group of `ranks`**: the 16-bit BF16 one by default (owner decision of 2026-10-31); `wanted`, the
/// wire a precision plan asks for, replaces it. The narrow wire is built for the pairwise exchange, so a group on the pull exchange (a size that is
/// no power of two) carries `f32`.
pub(crate) fn wire_for(ranks: usize, wanted: Option<ExchangeWire>) -> ExchangeWire {
    let wire = wanted.unwrap_or(ExchangeWire::Bf16);
    if variant(ranks) == Variant::Pull {
        ExchangeWire::F32
    } else {
        wire
    }
}

/// Admission shared by placement and exchange construction.
pub(crate) fn admit_ranks(ranks: usize) -> R<()> {
    if !(2..=MAX_RANKS).contains(&ranks) {
        return Err(EngineError(format!(
            "a flag exchange of {ranks} ranks (2 to {MAX_RANKS})"
        )));
    }
    Ok(())
}

/// Capacity and pairwise stride before allocating any inbox.
pub(super) fn dimensions(capacity: usize, ranks: usize, variant: Variant) -> R<(u32, u32)> {
    admit_ranks(ranks)?;
    let capacity = u32::try_from(capacity).map_err(fail)?;
    if u64::from(capacity) * 4 * ranks as u64 > u64::from(u32::MAX) {
        return Err(EngineError(format!(
            "an inbox of four halves of {capacity} elements overflows its index"
        )));
    }
    let stride = match variant {
        Variant::Pull => capacity,
        Variant::Push => {
            pairwise_steps(0, ranks)?;
            u32::try_from(push_stride(capacity as usize, ranks)).map_err(fail)?
        }
    };
    Ok((capacity, stride))
}

/// [`flag_group`] running `variant` with every wait bounded by `budget` nanoseconds and, with
/// `fault = Some((rank, epoch))`, that rank running no exchange from that epoch on.
///
/// # Errors
/// As [`flag_group`], and a pairwise group of other than 2, 4 or 8 ranks.
pub(super) fn flag_group_with(
    cards: &[Arc<Card>],
    capacity: usize,
    budget: u64,
    fault: Option<(usize, u32)>,
    variant: Variant,
    wire: ExchangeWire,
) -> R<Vec<FlagExchange>> {
    let ranks = cards.len();
    if wire.narrow() && variant == Variant::Pull {
        return Err(EngineError(
            "the 16-bit exchange is built for the pairwise exchange only".into(),
        ));
    }
    let (capacity, stride) = dimensions(capacity, ranks, variant)?;
    for a in cards {
        for b in cards {
            if !Arc::ptr_eq(a, b) {
                a.enable_peer_access(b).map_err(fail)?;
            }
        }
    }
    let mut owned = Vec::new();
    for card in cards {
        let inbox = card
            .alloc(inbox_bytes(capacity as usize, ranks))
            .map_err(fail)?;
        inbox.fill(0).map_err(fail)?;
        let flags = card.alloc(FLAG_BYTES).map_err(fail)?;
        flags.fill(0).map_err(fail)?;
        owned.push((inbox, flags));
    }
    let inboxes: Vec<u64> = owned.iter().map(|(inbox, _)| inbox.address()).collect();
    let flags: Vec<u64> = owned.iter().map(|(_, flags)| flags.address()).collect();
    let pieces = crate::emitter::kernels::mxfp4_gemm_s8::CANONICAL_PIECES / ranks as u32;
    let scatter_from = scatter_default(ranks);
    cards
        .iter()
        .zip(owned)
        .enumerate()
        .map(|(rank, (card, (inbox, own_flags)))| {
            let fault = fault.filter(|&(at, _)| at == rank).map(|(_, epoch)| epoch);
            let kernel = |rank, ranks, two_shot, fault| match variant {
                Variant::Pull => exchange_kernel(rank, ranks, two_shot, fault),
                Variant::Push => push_kernel(rank, ranks, two_shot, fault, wire),
            };
            let one = card
                .load_ptx(&kernel(rank, ranks, false, fault)?)
                .map_err(fail)?;
            let two = card
                .load_ptx(&kernel(rank, ranks, true, fault)?)
                .map_err(fail)?;
            let mut modules = vec![one, two];
            let inband = if variant == Variant::Push && wire.narrow() {
                let lines = card
                    .load_ptx(&lines_kernel(rank, ranks, fault, wire)?)
                    .map_err(fail)?;
                let function = lines.function("all_reduce").map_err(fail)?;
                modules.push(lines);
                Some((function, INBAND_UP_TO))
            } else {
                None
            };
            let rows = match variant {
                Variant::Pull => None,
                Variant::Push => {
                    let scatter = card
                        .load_ptx(&scatter_kernel(rank, ranks, fault, wire)?)
                        .map_err(fail)?;
                    let gather = card
                        .load_ptx(&gather_kernel(rank, ranks, fault)?)
                        .map_err(fail)?;
                    let functions = (
                        scatter.function("all_reduce").map_err(fail)?,
                        gather.function("all_reduce").map_err(fail)?,
                    );
                    modules.extend([scatter, gather]);
                    Some(functions)
                }
            };
            let columns = if variant == Variant::Push {
                let module = card
                    .load_ptx(&columns_kernel(rank, ranks, fault)?)
                    .map_err(fail)?;
                let function = module.function("all_reduce").map_err(fail)?;
                modules.push(module);
                Some(function)
            } else {
                None
            };
            Ok(FlagExchange {
                rank,
                ranks,
                pieces,
                variant,
                wire,
                one_shot: modules[0].function("all_reduce").map_err(fail)?,
                two_shot: modules[1].function("all_reduce").map_err(fail)?,
                inband,
                rows,
                columns,
                scatter_from,
                _modules: modules,
                _inbox: inbox,
                flag_block: own_flags,
                inboxes: inboxes.clone(),
                flags: flags.clone(),
                capacity,
                stride,
                budget,
                fault,
            })
        })
        .collect()
}

impl FlagExchange {
    /// What the partials cross as.
    pub(crate) const fn wire(&self) -> ExchangeWire {
        self.wire
    }

    /// Queues the one-shot or (`two_shot`, whole quads only) two-shot kernel over `elements` of `partial`.
    fn launch(
        &self,
        partial: &DeviceBuffer,
        elements: u32,
        two_shot: bool,
        stream: Option<&Stream>,
    ) -> R<()> {
        let args = self.arguments(partial, elements);
        let blocks = match self.variant {
            Variant::Pull => EXCHANGE_BLOCKS,
            Variant::Push => push_blocks(elements, two_shot),
        };
        let kernel = if two_shot {
            &self.two_shot
        } else {
            &self.one_shot
        };
        kernel
            .launch([blocks, 1, 1], [EXCHANGE_THREADS, 1, 1], 0, &args, stream)
            .map_err(fail)?;
        Ok(())
    }

    /// The common arguments of every kernel, `partial` first and `n` its length (elements or rows).
    fn arguments<'a>(&self, partial: &'a DeviceBuffer, n: u32) -> Vec<Arg<'a>> {
        let mut args = vec![Arg::Ptr(partial)];
        args.extend(self.inboxes.iter().map(|&a| Arg::U64(a)));
        args.extend([Arg::U32(n), Arg::U32(self.stride)]);
        args.extend(self.flags.iter().map(|&a| Arg::U64(a)));
        args.push(Arg::U64(self.budget));
        args
    }

    /// The kernels by rows, or the refusal of a group that has none.
    fn row_kernels(&self) -> R<&(Function, Function)> {
        self.rows.as_ref().ok_or_else(|| {
            EngineError(format!(
                "rank {} of a {:?} exchange has no reduce-scatter by rows",
                self.rank, self.variant
            ))
        })
    }

    /// This rank's index in its group.
    #[cfg(test)]
    const fn rank(&self) -> usize {
        self.rank
    }

    /// This rank's epoch and stop record, read from its flag block (once its card has finished its queued work, the
    /// figures every kernel left).
    ///
    /// # Errors
    /// A driver refusal.
    pub(crate) fn record(&self) -> R<StopRecord> {
        let mut words = [0u8; STOP_RECORD_BYTES];
        self.flag_block
            .view(4 * EPOCH as usize, words.len())
            .map_err(fail)?
            .read(&mut words)
            .map_err(fail)?;
        Ok(StopRecord::of_words(&words))
    }
}

/// The bytes of a rank's epoch and stop record in its flag block (five words from [`EPOCH`]).
pub(crate) const STOP_RECORD_BYTES: usize = 20;

impl StopRecord {
    /// The record of the five words from [`EPOCH`] of a flag block, as they were read.
    pub(crate) fn of_words(words: &[u8; STOP_RECORD_BYTES]) -> Self {
        let word = |i: usize| {
            u32::from_le_bytes([
                words[4 * i],
                words[4 * i + 1],
                words[4 * i + 2],
                words[4 * i + 3],
            ])
        };
        Self {
            epoch: word(0),
            stopped: word(1),
            stopped_by: word(2),
            stopped_epoch: word(3),
            stopped_seen: word(4),
        }
    }
}

impl Exchange for FlagExchange {
    fn pieces(&self) -> u32 {
        self.pieces
    }

    fn ranks(&self) -> usize {
        self.ranks
    }

    fn all_reduce(
        &mut self,
        partial: &DeviceBuffer,
        elements: u32,
        stream: Option<&Stream>,
    ) -> R<()> {
        if elements > self.capacity || elements as usize * 4 > partial.len() {
            return Err(EngineError(format!(
                "an all-reduce of {elements} elements past the exchange's {} (rank {})",
                self.capacity, self.rank
            )));
        }
        let two_shot = elements.is_multiple_of(4)
            && match self.variant {
                Variant::Pull => elements >= TWO_SHOT_FROM,
                Variant::Push => self.ranks > 2 && elements >= PUSH_TWO_SHOT_FROM,
            };
        if !two_shot
            && elements.is_multiple_of(4)
            && let Some((function, up_to)) = &self.inband
            && elements <= *up_to
        {
            let args = self.arguments(partial, elements);
            return function
                .launch(
                    [push_blocks(elements, false), 1, 1],
                    [EXCHANGE_THREADS, 1, 1],
                    0,
                    &args,
                    stream,
                )
                .map_err(fail);
        }
        self.launch(partial, elements, two_shot, stream)
    }

    fn row_space(&self) -> Option<(u32, u32)> {
        self.rows.as_ref().map(|_| (self.capacity, self.stride))
    }

    fn owned_rows(&self, rows: u32) -> Option<(u32, u32)> {
        let from = self.scatter_from?;
        (self.rows.is_some() && rows >= from.max(self.ranks as u32))
            .then(|| owned_rows(self.rank, self.ranks, rows).ok())
            .flatten()
    }

    fn reduce_scatter(
        &mut self,
        partial: &DeviceBuffer,
        rows: u32,
        width: u32,
        stream: Option<&Stream>,
    ) -> R<()> {
        let elements = u64::from(rows) * u64::from(width);
        if !width.is_multiple_of(4)
            || elements > u64::from(self.capacity)
            || elements * 4 > partial.len() as u64
        {
            return Err(EngineError(format!(
                "a reduce-scatter of {rows} rows of {width} past the exchange's {} elements (rank {})",
                self.capacity, self.rank
            )));
        }
        let mut args = self.arguments(partial, rows);
        args.push(Arg::U32(width / 4));
        let blocks = push_blocks(elements as u32, true);
        self.row_kernels()?
            .0
            .launch([blocks, 1, 1], [EXCHANGE_THREADS, 1, 1], 0, &args, stream)
            .map_err(fail)
    }

    fn gather(
        &mut self,
        fields: &[(&DeviceBuffer, u32)],
        rows: u32,
        stream: Option<&Stream>,
    ) -> R<()> {
        let [(first, bytes0), rest @ ..] = fields else {
            return Err(EngineError("a gather of no array".into()));
        };
        let (second, bytes1) = match rest {
            [] => (*first, 0),
            [(second, bytes)] => (*second, *bytes),
            _ => return Err(EngineError("a gather of more than two arrays".into())),
        };
        let whole = |bytes: u32, buffer: &DeviceBuffer| {
            bytes.is_multiple_of(16) && u64::from(rows) * u64::from(bytes) <= buffer.len() as u64
        };
        let area = 4 * u64::from(self.stride);
        if !whole(*bytes0, first)
            || !whole(bytes1, second)
            || u64::from(rows) * u64::from(bytes0 + bytes1) > area
        {
            return Err(EngineError(format!(
                "a gather of {rows} rows of {bytes0} and {bytes1} bytes past the exchange's area of {area} (rank {})",
                self.rank
            )));
        }
        let mut args = self.arguments(first, rows);
        args.extend([
            Arg::Ptr(second),
            Arg::U32(bytes0 / 16),
            Arg::U32(bytes1 / 16),
        ]);
        let units = rows * (bytes0 + bytes1) / 16;
        let blocks = push_blocks(4 * units, true);
        self.row_kernels()?
            .1
            .launch([blocks, 1, 1], [EXCHANGE_THREADS, 1, 1], 0, &args, stream)
            .map_err(fail)
    }

    fn gather_columns(
        &mut self,
        fields: &[ColumnField<'_>],
        rows: u32,
        stream: Option<&Stream>,
    ) -> R<()> {
        let refused = |why: &str| {
            EngineError(format!(
                "a gather by columns of {rows} rows on rank {} of {}: {why}",
                self.rank, self.ranks
            ))
        };
        let Some(kernel) = self.columns.as_ref() else {
            return Err(refused("the gather by columns is the pushing exchange's"));
        };
        let Some(first) = fields.first() else {
            return Err(refused("no array"));
        };
        if fields.len() > COLUMN_FIELDS {
            return Err(refused("more arrays than the kernel moves"));
        }
        let mut units = [0_u32; COLUMN_FIELDS];
        for (slot, field) in units.iter_mut().zip(fields) {
            let own = u64::from(rows) * u64::from(field.bytes);
            if !field.bytes.is_multiple_of(16)
                || own > field.own.len() as u64
                || own * 2 > field.whole.len() as u64
            {
                return Err(refused(
                    "a row's columns are not whole sixteen-byte units inside both arrays",
                ));
            }
            *slot = field.bytes / 16;
        }
        let total = u64::from(rows) * u64::from(units.iter().sum::<u32>());
        if total * 16 > 4 * u64::from(self.stride) {
            return Err(refused("past the exchange's area"));
        }
        let mut args = self.arguments(first.own, rows);
        for f in 1..COLUMN_FIELDS {
            args.push(Arg::Ptr(fields.get(f).map_or(first.own, |field| field.own)));
        }
        for f in 0..COLUMN_FIELDS {
            args.push(Arg::Ptr(
                fields.get(f).map_or(first.whole, |field| field.whole),
            ));
        }
        args.extend(units.map(Arg::U32));
        let blocks = push_blocks(4 * u32::try_from(total).map_err(fail)?, true);
        kernel
            .launch([blocks, 1, 1], [EXCHANGE_THREADS, 1, 1], 0, &args, stream)
            .map_err(fail)
    }

    fn check(&self) -> R<()> {
        match self.record()?.describe(self.rank) {
            None => Ok(()),
            Some(why) => Err(EngineError(format!("the exchange stopped: {why}"))),
        }
    }

    fn record(&self) -> R<StopRecord> {
        Self::record(self)
    }

    fn fused_prelude(&self, partial: &str) -> R<Option<KernelPrelude>> {
        if self.variant != Variant::Push || self.ranks != 2 {
            return Ok(None);
        }
        fused_prelude(self.rank, self.wire, self.fault, partial).map(Some)
    }

    fn fused_arguments(&self) -> Vec<Arg<'static>> {
        let mut args: Vec<Arg<'static>> = self.inboxes.iter().map(|&a| Arg::U64(a)).collect();
        args.push(Arg::U32(self.stride));
        args.extend(self.flags.iter().map(|&a| Arg::U64(a)));
        args.push(Arg::U64(self.budget));
        args
    }

    fn queue_record(&self, into: &PinnedBuffer, at: usize, stream: &Stream) -> R<()> {
        self.flag_block
            .view(4 * EPOCH as usize, STOP_RECORD_BYTES)
            .and_then(|view| view.read_async(into, at, stream))
            .map_err(fail)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::driver::Driver;
    use tenta_tensor_parallel::partition::{ExchangeAlgorithm, all_reduce};

    /// **A rank's exchange is priced as its two allocations take the card**: the inbox at its bytes rounded to the 2 MiB
    /// granule and the flag block a granule. A pair's 1,024-row pass of a 4,096-wide model (4,194,304 partials) holds
    /// 69,206,016 B, the fall the RTX 3090 measured at the group's exchange (Bielik 7B, 2026-12-07). **Mutation caught:**
    /// the flag block priced at its 1,280 bytes.
    #[test]
    fn a_ranks_exchange_is_priced_as_its_allocations_take() {
        assert_eq!(inbox_bytes(1024 * 4096, 2), 64 << 20);
        assert_eq!(rank_bytes(1024 * 4096, 2), (64 << 20) + (2 << 20));
    }

    #[test]
    fn the_kernel_names_every_rank_and_adds_by_the_rank_tree() {
        for ranks in [2, 4, 8] {
            let kernel = exchange_kernel(1, ranks, false, None).unwrap();
            assert_eq!(kernel.matches("add.rn.f32").count(), ranks - 1);
            // waits on its own flag block only: two waits of every rank's word
            assert_eq!(kernel.matches("ld.acquire.sys").count(), 2 * ranks);
            assert_eq!(kernel.matches("add.s64 %rd62, %rd1,").count(), 2 * ranks);
            // raises its words in every rank's block, copies into its own inbox, reads every rank's
            assert_eq!(
                kernel
                    .matches("st.release.sys.global.u32 [%rd61], %r3")
                    .count(),
                2 * ranks
            );
            assert_eq!(kernel.matches("[%rd54], %f0").count(), 1);
            assert_eq!(kernel.matches("%rd11, %rd51;").count(), 2);
            assert_eq!(kernel.matches("ld.global.cg.f32").count(), ranks);
            // two-shot: its slice from every rank, then every other slice from its owner
            let two = exchange_kernel(1, ranks, true, None).unwrap();
            assert_eq!(two.matches("ld.global.cg.v4.f32").count(), 2 * ranks - 1);
            assert_eq!(two.matches("ld.acquire.sys").count(), 3 * ranks);
            assert_eq!(two.matches("add.rn.f32").count(), 4 * (ranks - 1));
        }
        assert!(
            exchange_kernel(0, 4, false, None)
                .unwrap()
                .contains("add.rn.f32 %f6, %f4, %f5;")
        );
    }

    /// Every wait is bounded: each looks at the timer, a wait that runs out records its word and tells every other
    /// rank (never its own block), and every block leaves at its barrier once stopped; a fault only on its rank.
    #[test]
    fn every_wait_is_bounded_and_tells_the_others() {
        for (ranks, two_shot, waits) in [(2, false, 2), (4, false, 2), (4, true, 3), (8, true, 3)] {
            let kernel = exchange_kernel(1, ranks, two_shot, None).unwrap();
            assert_eq!(
                kernel.matches("mov.u64 %rd59, %globaltimer;").count(),
                waits * ranks
            );
            assert_eq!(kernel.matches("atom.global.cas.b32").count(), waits);
            assert_eq!(kernel.matches("[%rd1+116]").count(), 0);
            for other in (0..ranks).filter(|&q| q != 1) {
                assert_eq!(kernel.matches(&format!("[%rd{other}+116]")).count(), waits);
            }
            assert_eq!(
                kernel
                    .matches("bar.red.or.pred %q, 0, %q;\n    @%q bra quit;")
                    .count(),
                waits
            );
            assert!(kernel.contains("ld.param.u64 %rd63, [budget];"));
            assert!(!kernel.contains("bra quit;\n    .reg"));
            let faulty = exchange_kernel(1, ranks, two_shot, Some(9)).unwrap();
            assert!(faulty.contains("setp.ge.u32 %p, %r3, 9;\n    @%p bra quit;"));
            assert!(!kernel.contains("%r3, 9;"));
        }
    }

    #[test]
    fn a_stop_record_names_the_rank_and_the_word() {
        let record = StopRecord {
            epoch: 260,
            stopped: 1 + READY + 3,
            stopped_by: 0,
            stopped_epoch: 261,
            stopped_seen: 260,
        };
        assert!(record.stopped() && record.timed_out());
        assert_eq!(
            record.describe(0).unwrap(),
            "rank 0 timed out waiting for rank 3 at its ready word (flag word 3) of all-reduce epoch 261, which held 260"
        );
        let told = StopRecord {
            stopped: 0,
            stopped_by: 1,
            ..record
        };
        assert!(told.stopped() && !told.timed_out());
        assert_eq!(
            told.describe(2).unwrap(),
            "rank 2 stopped by rank 0, whose wait timed out"
        );
        let consumed = StopRecord {
            stopped: 1 + CONSUMED + 1,
            ..record
        };
        assert!(
            consumed
                .describe(3)
                .unwrap()
                .contains("for rank 1 at its consumed word (flag word 9)")
        );
        let running = StopRecord { stopped: 0, ..told };
        let running = StopRecord {
            stopped_by: 0,
            ..running
        };
        assert!(!running.stopped() && running.describe(0).is_none());
    }

    /// What the pairwise kernels leave in every rank's partial, on the host: the same steps, segments, operand order
    /// and copies as [`push_kernel`] (one-shot over every element, two-shot over whole quads).
    fn pairwise_model(partials: &[Vec<f32>], two_shot: bool) -> Vec<Vec<f32>> {
        let ranks = partials.len();
        let n = partials[0].len();
        let ranks_steps: Vec<Vec<PairStep>> = (0..ranks)
            .map(|rank| pairwise_steps(rank, ranks).unwrap())
            .collect();
        // every rank's step of each level
        let levels: Vec<Vec<PairStep>> = (0..ranks.trailing_zeros() as usize)
            .map(|level| ranks_steps.iter().map(|steps| steps[level]).collect())
            .collect();
        let mut held = partials.to_vec();
        let quads = u32::try_from(n / 4).unwrap();
        let elements = |level: u32, index: u32| {
            let (lo, hi) = segment(quads, level, index);
            4 * lo as usize..4 * hi as usize
        };
        for steps in &levels {
            let before = held.clone();
            for (rank, own) in held.iter_mut().enumerate() {
                let step = steps[rank];
                let range = if two_shot {
                    let peer = steps[step.peer];
                    assert_eq!((peer.base, peer.send), (step.base, step.keep));
                    elements(step.level + 1, step.keep)
                } else {
                    0..n
                };
                for i in range {
                    let (mine, theirs) = (before[rank][i], before[step.peer][i]);
                    let (left, right) = if step.own_left {
                        (mine, theirs)
                    } else {
                        (theirs, mine)
                    };
                    own[i] = left + right;
                }
            }
        }
        if two_shot {
            for steps in levels.iter().rev() {
                let before = held.clone();
                for (rank, own) in held.iter_mut().enumerate() {
                    let step = steps[rank];
                    assert_eq!(steps[step.peer].keep, step.send);
                    for i in elements(step.level + 1, step.send) {
                        own[i] = before[step.peer][i];
                    }
                }
            }
        }
        held
    }

    /// **The pairwise steps add by the rank tree**: on random partials of 2, 4 and 8 ranks, every rank of the host
    /// model of both pairwise kernels holds exactly the bits the pull kernels' rank-tree reference does, at lengths
    /// that are and are not whole quads and whose quads do and do not divide among the ranks.
    #[test]
    fn the_pairwise_steps_sum_by_the_rank_tree() {
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut random = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let bits = (state >> 32) as u32;
            // spread the exponents so the order of the adds shows in the bits
            f32::from_bits((bits & 0x807f_ffff) | ((100 + (bits >> 23) % 56) << 23))
        };
        for ranks in [2, 4, 8] {
            for n in [
                1usize, 3, 4, 7, 52, 5120, 5124, 16_384, 16_388, 20_004, 81_920,
            ] {
                let partials: Vec<Vec<f32>> = (0..ranks)
                    .map(|_| (0..n).map(|_| random()).collect())
                    .collect();
                let want = all_reduce(&partials, ExchangeAlgorithm::OneShot).unwrap();
                let shots: &[bool] = if n.is_multiple_of(4) {
                    &[false, true]
                } else {
                    &[false]
                };
                for &two_shot in shots {
                    let got = pairwise_model(&partials, two_shot);
                    for (rank, values) in got.iter().enumerate() {
                        assert!(
                            bytes(values) == bytes(&want[rank]),
                            "ranks={ranks} n={n} two_shot={two_shot}: rank {rank} differs"
                        );
                    }
                }
            }
        }
        assert!(pairwise_steps(0, 3).is_err() && pairwise_steps(4, 4).is_err());
        assert_eq!(
            pairwise_steps(5, 8).unwrap(),
            vec![
                PairStep {
                    level: 0,
                    peer: 4,
                    base: 0,
                    keep: 1,
                    send: 0,
                    own_left: false
                },
                PairStep {
                    level: 1,
                    peer: 7,
                    base: 1,
                    keep: 2,
                    send: 3,
                    own_left: true
                },
                PairStep {
                    level: 2,
                    peer: 1,
                    base: 2,
                    keep: 5,
                    send: 4,
                    own_left: false
                },
            ]
        );
    }

    /// The pairwise kernels write only into the inboxes of the rank's peers at distance 1, 2, 4 (one a step), read
    /// only this rank's own inbox, wait on their own flag block only, add once an element a level, and every wait is
    /// bounded and tells the others.
    #[test]
    fn the_pairwise_kernel_writes_one_peer_a_step_and_reads_its_own_memory() {
        for ranks in [2usize, 4, 8] {
            let levels = ranks.trailing_zeros() as usize;
            let rank = 1;
            for two_shot in [false, true] {
                let kernel = push_kernel(rank, ranks, two_shot, None, ExchangeWire::F32).unwrap();
                for q in 0..ranks {
                    let into = kernel
                        .matches(&format!("add.s64 %rd54, %rd{}, %rd51;", 10 + q))
                        .count();
                    let peer = q != rank && (q ^ rank).is_power_of_two();
                    assert_eq!(into, if peer { 2 } else { 0 }, "ranks={ranks} q={q}");
                    let from = kernel
                        .matches(&format!("add.s64 %rd55, %rd{}, %rd51;", 10 + q))
                        .count();
                    assert_eq!(from, if q == rank { 2 * levels } else { 0 });
                }
                assert_eq!(
                    kernel.matches("ld.global.cg").count(),
                    kernel.matches("[%rd55]").count()
                );
                assert_eq!(
                    kernel.matches("add.rn.f32").count(),
                    if two_shot { 4 * levels } else { 5 * levels }
                );
                let waits = 1 + if two_shot { 2 * levels } else { levels };
                assert_eq!(kernel.matches("atom.global.cas.b32").count(), waits);
                assert_eq!(
                    kernel.matches("mov.u64 %rd59, %globaltimer;").count(),
                    ranks + waits - 1
                );
                assert_eq!(kernel.matches("ld.acquire.sys").count(), ranks + waits - 1);
                assert_eq!(
                    kernel
                        .matches("st.release.sys.global.u32 [%rd66], %r3")
                        .count(),
                    waits - 1
                );
                assert_eq!(kernel.matches("[%rd1+116]").count(), 0);
                let faulty =
                    push_kernel(rank, ranks, two_shot, Some(9), ExchangeWire::F32).unwrap();
                assert!(faulty.contains("setp.ge.u32 %p, %r3, 9;\n    @%p bra quit;"));
            }
        }
    }

    /// **The kernels by rows**: the reduce-scatter takes the reducing steps alone (one add a value a level, in the
    /// pairwise kernel's operand order), the gather the gathering steps alone and computes nothing; each step writes
    /// into one peer and waits on its own card, every wait bounded, a fault on its rank only. The owned rows of every
    /// rank tile every row count, each rank's in the segment its last reducing step keeps.
    #[test]
    fn the_kernels_by_rows_take_one_half_of_the_pairwise_steps_each() {
        for ranks in [2usize, 4, 8] {
            let levels = ranks.trailing_zeros() as usize;
            for rank in 0..ranks {
                let scatter = scatter_kernel(rank, ranks, None, ExchangeWire::F32).unwrap();
                let gather = gather_kernel(rank, ranks, None).unwrap();
                assert_eq!(scatter.matches("add.rn.f32").count(), 4 * levels);
                assert_eq!(gather.matches("add.rn.f32").count(), 0);
                for (kernel, waits) in [(&scatter, levels), (&gather, levels)] {
                    assert_eq!(
                        kernel
                            .matches("st.release.sys.global.u32 [%rd66], %r3")
                            .count(),
                        waits
                    );
                    assert_eq!(
                        kernel.matches("mov.u64 %rd59, %globaltimer;").count(),
                        ranks + waits
                    );
                    // a wait that runs out tells every other rank, never its own block
                    assert_eq!(kernel.matches(&format!("[%rd{rank}+116]")).count(), 0);
                    for other in (0..ranks).filter(|&q| q != rank) {
                        assert_eq!(
                            kernel.matches(&format!("[%rd{other}+116]")).count(),
                            waits + 1
                        );
                    }
                }
                for (step, want) in pairwise_steps(rank, ranks).unwrap().iter().zip(0..) {
                    assert_eq!(step.level, want);
                    let own = |left: bool| {
                        if left {
                            "%f8, %f0, %f4;"
                        } else {
                            "%f8, %f4, %f0;"
                        }
                    };
                    assert!(scatter.contains(own(step.own_left)));
                }
                // the gather's two arrays: the second past every row of the first in an area
                assert!(gather.contains("mul.lo.u32 %r27, %r4, %r25;"));
                let faulty = scatter_kernel(rank, ranks, Some(9), ExchangeWire::F32).unwrap();
                assert!(faulty.contains("setp.ge.u32 %p, %r3, 9;\n    @%p bra quit;"));
                assert!(!scatter.contains("%r3, 9;"));
                let faulty = gather_kernel(rank, ranks, Some(9)).unwrap();
                assert!(faulty.contains("setp.ge.u32 %p, %r3, 9;\n    @%p bra quit;"));
            }
            for rows in 0..300u32 {
                let mut owned: Vec<(u32, u32)> = (0..ranks)
                    .map(|r| owned_rows(r, ranks, rows).unwrap())
                    .collect();
                owned.sort_unstable();
                assert_eq!((owned[0].0, owned[ranks - 1].1), (0, rows));
                assert!(owned.windows(2).all(|w| w[0].1 == w[1].0));
                assert!(
                    owned
                        .iter()
                        .all(|(lo, hi)| hi - lo <= rows.div_ceil(ranks as u32))
                );
            }
        }
        // four ranks: rank 1 keeps the upper half at distance 1, then the lower quarter of it
        assert_eq!(owned_rows(1, 4, 32).unwrap(), (16, 24));
        assert_eq!(owned_rows(2, 4, 32).unwrap(), (8, 16));
        assert!(owned_rows(0, 3, 32).is_err());
    }

    #[test]
    fn a_stop_record_names_a_pairwise_step() {
        let record = StopRecord {
            epoch: 53,
            stopped: 1 + STEP_WORDS + PUSH_BLOCKS * (8 * GATHER + 8 + 2) + 5,
            stopped_by: 0,
            stopped_epoch: 54,
            stopped_seen: 53,
        };
        assert_eq!(
            record.describe(0).unwrap(),
            "rank 0 timed out waiting for rank 2 at its gathered word (the gathering step at distance 2, block 5) of \
             all-reduce epoch 54, which held 53"
        );
        let ready = StopRecord {
            stopped: 1 + STEP_WORDS + PUSH_BLOCKS * 3,
            ..record
        };
        assert!(ready.describe(2).unwrap().starts_with(
            "rank 2 timed out waiting for rank 3 at its ready word (the reducing step at distance 1"
        ));
    }

    fn partial(rank: usize, epoch: u32, i: usize) -> f32 {
        let h = (i as u32).wrapping_mul(2_654_435_761)
            ^ epoch.wrapping_mul(977).wrapping_add(rank as u32 * 40_503);
        (((h >> 8) & 0xffff) as i32 - 32_768) as f32 * (1.0 / 64.0) + 1.0e-3 * rank as f32
    }

    fn bytes(values: &[f32]) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    /// Every epoch of varying length: the host writes each rank's partial, all ranks all-reduce, every rank holds
    /// the bits of the rank-tree reference; then free-running epochs with no host between them.
    fn check(driver: &Arc<Driver>, ordinals: &[u32], variant: Variant) {
        let cards: Vec<Arc<Card>> = ordinals
            .iter()
            .map(|&o| driver.open(o).expect("open"))
            .collect();
        let capacity = 16 * 5120;
        let mut group = flag_group_with(
            &cards,
            capacity,
            EXCHANGE_WAIT_BUDGET_NS,
            None,
            variant,
            ExchangeWire::F32,
        )
        .expect("group");
        let partials: Vec<DeviceBuffer> = cards
            .iter()
            .map(|card| card.alloc(capacity * 4).unwrap())
            .collect();
        for (epoch, n) in [
            5120usize, 81_920, 1, 16_387, 77, 81_920, 20_001, 5120, 3, 16_384, 16_388, 40_964, 6,
        ]
        .into_iter()
        .enumerate()
        {
            let data: Vec<Vec<f32>> = (0..cards.len())
                .map(|r| (0..n).map(|i| partial(r, epoch as u32, i)).collect())
                .collect();
            for (buffer, values) in partials.iter().zip(&data) {
                buffer.write(&bytes(values)).unwrap();
            }
            for (exchange, buffer) in group.iter_mut().zip(&partials) {
                exchange
                    .all_reduce(buffer, n as u32, None)
                    .expect("all-reduce");
            }
            for card in &cards {
                card.synchronize().expect("synchronize");
            }
            let want = bytes(&all_reduce(&data, ExchangeAlgorithm::OneShot).unwrap()[0]);
            for (exchange, buffer) in group.iter().zip(&partials) {
                let mut got = vec![0u8; n * 4];
                buffer.read(&mut got).unwrap();
                assert!(
                    got == want,
                    "{variant:?} ranks={} epoch {epoch} n={n}: rank {} differs",
                    cards.len(),
                    exchange.rank()
                );
            }
        }
        // free-running: each epoch reduces the last one's sums again; only the end is read back
        let n = 5120usize;
        let mut data: Vec<Vec<f32>> = (0..cards.len())
            .map(|r| (0..n).map(|i| partial(r, 99, i) * 1.0e-6).collect())
            .collect();
        for (buffer, values) in partials.iter().zip(&data) {
            buffer.write(&bytes(values)).unwrap();
        }
        // few enough epochs that the sums (a factor of `ranks` an epoch) stay finite
        let epochs = 24u32;
        for _ in 0..epochs {
            for (exchange, buffer) in group.iter_mut().zip(&partials) {
                exchange
                    .all_reduce(buffer, n as u32, None)
                    .expect("all-reduce");
            }
        }
        for card in &cards {
            card.synchronize().expect("synchronize");
        }
        for _ in 0..epochs {
            let sum = all_reduce(&data, ExchangeAlgorithm::OneShot).unwrap()[0].clone();
            data = vec![sum; cards.len()];
        }
        let want = bytes(&data[0]);
        for buffer in &partials {
            let mut got = vec![0u8; n * 4];
            buffer.read(&mut got).unwrap();
            assert!(
                got == want,
                "{variant:?} ranks={}: free-running differs",
                cards.len()
            );
        }
        // the latency of a free-running all-reduce of one decode row (values no longer checked)
        let timed = 2000u32;
        let started = std::time::Instant::now();
        for _ in 0..timed {
            for (exchange, buffer) in group.iter_mut().zip(&partials) {
                exchange
                    .all_reduce(buffer, n as u32, None)
                    .expect("all-reduce");
            }
        }
        for card in &cards {
            card.synchronize().expect("synchronize");
        }
        let seconds = started.elapsed().as_secs_f64();
        eprintln!(
            "{variant:?} ranks={} n={n}: {:.1} us per all-reduce (the host issuing every rank's launch in turn)",
            cards.len(),
            seconds / f64::from(timed) * 1e6
        );
    }

    /// **Eight ranks emulated on fewer cards**: rank `r` on card `r mod cards`, each rank's thread queueing on a stream
    /// of its own so the ranks of one card run at once. Both variants, one- and two-shot lengths: every rank holds the
    /// rank-tree reference's bits. A check of the bits of the eight-rank kernels, not of eight cards' links.
    #[test]
    #[ignore = "opens cards 1, 3, 4 and 5 (or TENTA_NVIDIA_TP_CARDS; CUDA_DEVICE_ORDER=PCI_BUS_ID)"]
    fn eight_ranks_emulated_match_the_rank_tree_reference() {
        let Some(ordinals) = super::super::tests::cards_or_skip(2) else {
            return;
        };
        let driver = Driver::load().expect("libcuda loads");
        let opened: Vec<Arc<Card>> = ordinals
            .iter()
            .map(|&o| driver.open(o).expect("open"))
            .collect();
        let ranks = 8;
        let cards: Vec<Arc<Card>> = (0..ranks)
            .map(|r| Arc::clone(&opened[r % opened.len()]))
            .collect();
        let capacity = 40 * 5120;
        let partials: Vec<DeviceBuffer> = cards
            .iter()
            .map(|card| card.alloc(capacity * 4).unwrap())
            .collect();
        for variant in [Variant::Pull, Variant::Push] {
            let group = flag_group_with(
                &cards,
                capacity,
                EXCHANGE_WAIT_BUDGET_NS,
                None,
                variant,
                ExchangeWire::F32,
            )
            .expect("group");
            for (epoch, n) in [5120usize, 1, 77, 163_840, 163_844, 81_920, 3, 204_800, 5120]
                .into_iter()
                .enumerate()
            {
                let data: Vec<Vec<f32>> = (0..ranks)
                    .map(|r| (0..n).map(|i| partial(r, epoch as u32, i)).collect())
                    .collect();
                for (buffer, values) in partials.iter().zip(&data) {
                    buffer.write(&bytes(values)).unwrap();
                }
                for card in &opened {
                    card.synchronize().unwrap();
                }
                std::thread::scope(|scope| {
                    for ((exchange, buffer), card) in group.iter().zip(&partials).zip(&cards) {
                        scope.spawn(move || {
                            let stream = card
                                .create_stream(crate::driver::StreamKind::blocking())
                                .unwrap();
                            let two_shot = n.is_multiple_of(4) && n >= PUSH_TWO_SHOT_FROM as usize;
                            exchange
                                .launch(buffer, n as u32, two_shot, Some(&stream))
                                .unwrap();
                            stream.synchronize().unwrap();
                        });
                    }
                });
                let want = bytes(&all_reduce(&data, ExchangeAlgorithm::OneShot).unwrap()[0]);
                for (exchange, buffer) in group.iter().zip(&partials) {
                    assert!(!exchange.record().unwrap().stopped());
                    let mut got = vec![0u8; n * 4];
                    buffer.read(&mut got).unwrap();
                    assert!(
                        got == want,
                        "{variant:?} eight ranks epoch {epoch} n={n}: rank {} differs",
                        exchange.rank()
                    );
                }
            }
            eprintln!(
                "{variant:?}: eight ranks on {} cards bit-identical",
                opened.len()
            );
        }
    }

    /// **The time of one free-running all-reduce** at decode and prompt widths of a 5120 hidden width, each variant
    /// one-shot and two-shot: one host thread a card on its own stream (so the ranks' launches overlap as a step's
    /// do), 1,000 back-to-back all-reduces (200 from 128 rows) after 50 untimed, the slowest rank's mean. Every
    /// record must stay clean. A measurement, not a check of the bits.
    #[test]
    #[ignore = "opens cards 1, 3, 4 and 5 (or TENTA_NVIDIA_TP_CARDS; CUDA_DEVICE_ORDER=PCI_BUS_ID)"]
    fn flag_all_reduce_timing() {
        let Some(ordinals) = super::super::tests::cards_or_skip(2) else {
            return;
        };
        let driver = Driver::load().expect("libcuda loads");
        let cards: Vec<Arc<Card>> = ordinals
            .iter()
            .map(|&o| driver.open(o).expect("open"))
            .collect();
        let capacity = 256 * 5120;
        let partials: Vec<DeviceBuffer> = cards
            .iter()
            .map(|card| {
                let buffer = card.alloc(capacity * 4).unwrap();
                buffer.fill(0).unwrap();
                buffer
            })
            .collect();
        for variant in [Variant::Pull, Variant::Push] {
            let group = flag_group_with(
                &cards,
                capacity,
                EXCHANGE_WAIT_BUDGET_NS,
                None,
                variant,
                if variant == Variant::Push {
                    wire_for(cards.len(), None)
                } else {
                    ExchangeWire::F32
                },
            )
            .expect("group");
            for rows in [1u32, 8, 16, 32, 64, 128, 256] {
                let n = rows * 5120;
                let reps = if rows >= 128 { 200 } else { 1000 };
                for two_shot in [false, true] {
                    let barrier = std::sync::Barrier::new(cards.len());
                    let times: Vec<f64> = std::thread::scope(|scope| {
                        let handles: Vec<_> = group
                            .iter()
                            .zip(&partials)
                            .zip(&cards)
                            .map(|((exchange, buffer), card)| {
                                let barrier = &barrier;
                                scope.spawn(move || {
                                    let stream = card
                                        .create_stream(crate::driver::StreamKind::blocking())
                                        .unwrap();
                                    for _ in 0..50 {
                                        exchange
                                            .launch(buffer, n, two_shot, Some(&stream))
                                            .unwrap();
                                    }
                                    stream.synchronize().unwrap();
                                    barrier.wait();
                                    let started = std::time::Instant::now();
                                    for _ in 0..reps {
                                        exchange
                                            .launch(buffer, n, two_shot, Some(&stream))
                                            .unwrap();
                                    }
                                    stream.synchronize().unwrap();
                                    started.elapsed().as_secs_f64() / f64::from(reps) * 1e6
                                })
                            })
                            .collect();
                        handles.into_iter().map(|h| h.join().unwrap()).collect()
                    });
                    for exchange in &group {
                        assert!(!exchange.record().unwrap().stopped());
                    }
                    let worst = times.iter().copied().fold(0.0, f64::max);
                    eprintln!(
                        "timing {variant:?} {:?} cards={ordinals:?} rows={rows} bytes={} {}: {worst:.1} us per all-reduce",
                        group[0].wire(),
                        n * 4,
                        if two_shot { "two-shot" } else { "one-shot" },
                    );
                }
            }
        }
    }

    /// **The pairwise exchange is the faster at every row count**: for 1 to 256 rows of 5120, each variant as
    /// `all_reduce` chooses one- or two-shot, the slowest rank's mean of 200 free-running all-reduces after 20 (one
    /// host thread and stream a card); the pairwise one must take less time at every count.
    #[test]
    #[ignore = "opens cards 1, 3, 4 and 5 (or TENTA_NVIDIA_TP_CARDS; CUDA_DEVICE_ORDER=PCI_BUS_ID)"]
    fn the_pairwise_exchange_is_faster_at_every_row_count() {
        let Some(ordinals) = super::super::tests::cards_or_skip(2) else {
            return;
        };
        let driver = Driver::load().expect("libcuda loads");
        let cards: Vec<Arc<Card>> = ordinals
            .iter()
            .map(|&o| driver.open(o).expect("open"))
            .collect();
        let capacity = 256 * 5120;
        let partials: Vec<DeviceBuffer> = cards
            .iter()
            .map(|card| {
                let buffer = card.alloc(capacity * 4).unwrap();
                buffer.fill(0).unwrap();
                buffer
            })
            .collect();
        let mut groups: Vec<Vec<FlagExchange>> = [Variant::Pull, Variant::Push]
            .into_iter()
            .map(|variant| {
                flag_group_with(
                    &cards,
                    capacity,
                    EXCHANGE_WAIT_BUDGET_NS,
                    None,
                    variant,
                    ExchangeWire::F32,
                )
                .expect("group")
            })
            .collect();
        let mut slower = Vec::new();
        for rows in 1..=256u32 {
            let n = rows * 5120;
            let mut times = [0.0f64; 2];
            for (time, group) in times.iter_mut().zip(&mut groups) {
                let barrier = std::sync::Barrier::new(cards.len());
                *time = std::thread::scope(|scope| {
                    let handles: Vec<_> = group
                        .iter_mut()
                        .zip(&partials)
                        .zip(&cards)
                        .map(|((exchange, buffer), card)| {
                            let barrier = &barrier;
                            scope.spawn(move || {
                                let stream = card
                                    .create_stream(crate::driver::StreamKind::blocking())
                                    .unwrap();
                                for _ in 0..20 {
                                    exchange.all_reduce(buffer, n, Some(&stream)).unwrap();
                                }
                                stream.synchronize().unwrap();
                                barrier.wait();
                                let started = std::time::Instant::now();
                                for _ in 0..200 {
                                    exchange.all_reduce(buffer, n, Some(&stream)).unwrap();
                                }
                                stream.synchronize().unwrap();
                                started.elapsed().as_secs_f64() / 200.0 * 1e6
                            })
                        })
                        .collect();
                    handles
                        .into_iter()
                        .map(|h| h.join().unwrap())
                        .fold(0.0, f64::max)
                });
                for exchange in group.iter() {
                    assert!(!exchange.record().unwrap().stopped());
                }
            }
            eprintln!(
                "sweep cards={ordinals:?} rows={rows}: pull {:.1} us, pairwise {:.1} us",
                times[0], times[1]
            );
            if times[1] >= times[0] {
                slower.push(rows);
            }
        }
        assert!(
            slower.is_empty(),
            "the pairwise exchange is not faster at rows {slower:?}"
        );
    }

    /// The BF16 value nearest `x` (ties to even), as an f32.
    fn bf16(x: f32) -> f32 {
        let bits = x.to_bits();
        if x.is_nan() {
            return x;
        }
        f32::from_bits(bits.wrapping_add(0x7fff + ((bits >> 16) & 1)) & 0xffff_0000)
    }

    /// The f16 value nearest `x` (ties to even), as an f32.
    fn f16(x: f32) -> f32 {
        if !x.is_finite() {
            return x;
        }
        if x.abs() >= 65_520.0 {
            return f32::INFINITY.copysign(x);
        }
        if x.abs() < 6.103_515_6e-5 {
            return (x * 16_777_216.0).round_ties_even() / 16_777_216.0;
        }
        let bits = x.to_bits();
        f32::from_bits(bits.wrapping_add(0x0fff + ((bits >> 13) & 1)) & !0x1fff)
    }

    /// `x` rounded to what `wire` carries.
    fn round_to(wire: ExchangeWire, x: f32) -> f32 {
        match wire {
            ExchangeWire::Bf16 => bf16(x),
            ExchangeWire::F16 => f16(x),
            ExchangeWire::F32 => x,
        }
    }

    /// The rank tree's sum with both operands of every add rounded to the wire's 16 bits: what a 16-bit wire adds.
    fn wire_tree(wire: ExchangeWire, values: &[f32]) -> f32 {
        match values {
            [] => 0.0,
            [only] => *only,
            _ => {
                let (low, high) = values.split_at(values.len().div_ceil(2));
                round_to(wire, wire_tree(wire, low)) + round_to(wire, wire_tree(wire, high))
            }
        }
    }

    /// **A 16-bit wire (BF16 and f16) answers the rank tree of rounded operands, rounded once more, alike on every
    /// rank and whichever kernel runs**: on a pair and four ranks (real cards, or ranks sharing a card on their own
    /// streams), one-shot lengths with tails, two-shot lengths and reductions by rows (the owner's rows), epochs
    /// interleaved.
    #[test]
    #[ignore = "opens cards 1, 3, 4 and 5 (or TENTA_NVIDIA_TP_CARDS; CUDA_DEVICE_ORDER=PCI_BUS_ID)"]
    fn the_16_bit_wires_answer_the_rank_tree_of_rounded_operands() {
        let Some(ordinals) = super::super::tests::cards_or_skip(2) else {
            return;
        };
        let driver = Driver::load().expect("libcuda loads");
        let opened: Vec<Arc<Card>> = ordinals
            .iter()
            .map(|&o| driver.open(o).expect("open"))
            .collect();
        let width = 5120usize;
        let capacity = 64 * width;
        for (wire, ranks) in [ExchangeWire::Bf16, ExchangeWire::F16]
            .into_iter()
            .flat_map(|wire| [(wire, 2usize), (wire, 4)])
        {
            let cards: Vec<Arc<Card>> = (0..ranks)
                .map(|r| Arc::clone(&opened[r % opened.len()]))
                .collect();
            let mut group = flag_group_with(
                &cards,
                capacity,
                EXCHANGE_WAIT_BUDGET_NS,
                None,
                Variant::Push,
                wire,
            )
            .expect("group");
            let partials: Vec<DeviceBuffer> = cards
                .iter()
                .map(|c| c.alloc(capacity * 4).unwrap())
                .collect();
            for (epoch, (n, by_rows)) in [
                (5120usize, false),
                (81_923, false),
                (3, false),
                (8 * 5120, false),
                (2 * 5120, false),
                (8 * 5120 + 4, false),
                (4, false),
                (32 * 5120, true),
                (64 * 5120, false),
                (40 * 5120, false),
                (24 * 5120, true),
                (16_387, false),
                (64 * 5120, true),
            ]
            .into_iter()
            .enumerate()
            {
                let epoch = epoch as u32;
                let data: Vec<Vec<f32>> = (0..ranks)
                    .map(|r| (0..n).map(|i| partial(r, epoch, i)).collect())
                    .collect();
                for (buffer, values) in partials.iter().zip(&data) {
                    buffer.write(&bytes(values)).unwrap();
                }
                for card in &opened {
                    card.synchronize().unwrap();
                }
                let rows = (n / width) as u32;
                on_streams(&mut group, &cards, |rank, exchange, stream| {
                    if by_rows {
                        exchange
                            .reduce_scatter(&partials[rank], rows, width as u32, Some(stream))
                            .unwrap();
                    } else {
                        exchange
                            .all_reduce(&partials[rank], n as u32, Some(stream))
                            .unwrap();
                    }
                });
                let want: Vec<f32> = (0..n)
                    .map(|i| {
                        let values: Vec<f32> = data.iter().map(|d| d[i]).collect();
                        round_to(wire, wire_tree(wire, &values))
                    })
                    .collect();
                let want = bytes(&want);
                for (rank, buffer) in partials.iter().enumerate() {
                    assert!(!group[rank].record().unwrap().stopped());
                    let mut got = vec![0u8; n * 4];
                    buffer.read(&mut got).unwrap();
                    let range = if by_rows {
                        let (lo, hi) = owned_rows(rank, ranks, rows).unwrap();
                        lo as usize * width * 4..hi as usize * width * 4
                    } else {
                        0..n * 4
                    };
                    assert!(
                        got[range.clone()] == want[range],
                        "{wire:?} {ranks} ranks n={n} by rows {by_rows}: rank {rank} differs"
                    );
                }
            }
        }
    }

    /// **The in-band all-reduce, free-running**: many rounds of back-to-back all-reduces with no host between them (every
    /// epoch reduces the sums of the last again), each round's end equal to the host's rank tree of rounded operands
    /// bit for bit, over a pair and four ranks, one and two decode rows (the in-band kernel's lengths) and longer ones the legacy kernel takes between them.
    #[test]
    #[ignore = "opens cards 1, 3, 4 and 5 (or TENTA_NVIDIA_TP_CARDS; CUDA_DEVICE_ORDER=PCI_BUS_ID)"]
    fn the_in_band_all_reduce_runs_free_over_many_epochs() {
        let Some(ordinals) = super::super::tests::cards_or_skip(2) else {
            return;
        };
        let driver = Driver::load().expect("libcuda loads");
        let opened: Vec<Arc<Card>> = ordinals
            .iter()
            .map(|&o| driver.open(o).expect("open"))
            .collect();
        let capacity = 16 * 5120;
        for (wire, ranks) in [
            (ExchangeWire::Bf16, 2usize),
            (ExchangeWire::Bf16, 4),
            (ExchangeWire::F16, 4),
        ] {
            // ranks that share a card and run free of the host can stall each other (the legacy kernels too): real cards only
            if ranks > opened.len() {
                continue;
            }
            let cards: Vec<Arc<Card>> = opened[..ranks].to_vec();
            let mut group = flag_group_with(
                &cards,
                capacity,
                EXCHANGE_WAIT_BUDGET_NS,
                None,
                Variant::Push,
                wire,
            )
            .expect("group");
            assert!(group.iter().all(|exchange| exchange.inband.is_some()));
            let partials: Vec<DeviceBuffer> = cards
                .iter()
                .map(|c| c.alloc(capacity * 4).unwrap())
                .collect();
            for round in 0..300u32 {
                let n = [5120usize, 8 * 5120, 2 * 5120, 5124, 2 * 5120 + 4][round as usize % 5];
                let mut data: Vec<Vec<f32>> = (0..ranks)
                    .map(|r| {
                        (0..n)
                            .map(|i| partial(r, round, i) * 1.0e-6)
                            .collect::<Vec<f32>>()
                    })
                    .collect();
                for (buffer, values) in partials.iter().zip(&data) {
                    buffer.write(&bytes(values)).unwrap();
                }
                for card in &opened {
                    card.synchronize().unwrap();
                }
                let epochs = 12;
                on_streams(&mut group, &cards, |rank, exchange, stream| {
                    for _ in 0..epochs {
                        exchange
                            .all_reduce(&partials[rank], n as u32, Some(stream))
                            .unwrap();
                    }
                });
                for _ in 0..epochs {
                    let sum: Vec<f32> = (0..n)
                        .map(|i| {
                            let values: Vec<f32> = data.iter().map(|d| d[i]).collect();
                            round_to(wire, wire_tree(wire, &values))
                        })
                        .collect();
                    data = vec![sum; ranks];
                }
                let want = bytes(&data[0]);
                for (rank, buffer) in partials.iter().enumerate() {
                    let record = group[rank].record().unwrap();
                    assert!(
                        !record.stopped(),
                        "{wire:?} {ranks} ranks round {round} n={n}: {:?}",
                        record.describe(rank)
                    );
                    let mut got = vec![0u8; n * 4];
                    buffer.read(&mut got).unwrap();
                    assert!(
                        got == want,
                        "{wire:?} {ranks} ranks round {round} n={n}: rank {rank} differs"
                    );
                }
            }
        }
    }

    /// Runs `call` for every rank of `group` at once, each on a host thread and a stream of its own (so ranks that
    /// share a card, as an emulated group's do, run together), and waits for every one.
    fn on_streams(
        group: &mut [FlagExchange],
        cards: &[Arc<Card>],
        call: impl Fn(usize, &mut FlagExchange, &Stream) + Sync,
    ) {
        std::thread::scope(|scope| {
            for ((rank, exchange), card) in group.iter_mut().enumerate().zip(cards) {
                let call = &call;
                scope.spawn(move || {
                    let stream = card
                        .create_stream(crate::driver::StreamKind::blocking())
                        .unwrap();
                    call(rank, exchange, &stream);
                    stream.synchronize().unwrap();
                });
            }
        });
    }

    /// The bytes of row-major `rows` of `width` bytes in which row `r` is a function of the rank that owns it, the
    /// field and the epoch, and every other row of the rank the filler `0xa5`.
    fn owned_bytes(rank: usize, ranks: usize, rows: u32, width: usize, seed: u32) -> Vec<u8> {
        let (lo, hi) = owned_rows(rank, ranks, rows).unwrap();
        (0..rows as usize * width)
            .map(|i| {
                let row = (i / width) as u32;
                if (lo..hi).contains(&row) {
                    ((i as u32).wrapping_mul(2_654_435_761) ^ seed.wrapping_mul(977)) as u8
                } else {
                    0xa5
                }
            })
            .collect()
    }

    /// **The reduce-scatter and the gather by rows are the rank tree's bits and the owners' bytes**, on a pair and
    /// on four ranks (real cards, or two ranks a card on their own streams when fewer are named) and eight ranks
    /// emulated: for row counts 1 to 256 (rows a rank does not divide, ranks owning none), each rank's own rows after
    /// `reduce_scatter` are the reference all-reduce's rows bit for bit, the owned rows tile the pass, and a gather
    /// of two code-like arrays (2,560 and 160 bytes a row) and of one f32 array (20,480) leaves every rank every
    /// owner's bytes; the epochs interleave with all-reduces, so the parities and consumed words are shared.
    #[test]
    #[ignore = "opens cards 1, 3, 4 and 5 (or TENTA_NVIDIA_TP_CARDS; CUDA_DEVICE_ORDER=PCI_BUS_ID)"]
    fn the_reductions_by_rows_match_the_rank_tree_reference() {
        let Some(ordinals) = super::super::tests::cards_or_skip(2) else {
            return;
        };
        let driver = Driver::load().expect("libcuda loads");
        let opened: Vec<Arc<Card>> = ordinals
            .iter()
            .map(|&o| driver.open(o).expect("open"))
            .collect();
        let width = 5120usize;
        let capacity = 256 * width;
        for ranks in [2usize, 4, 8] {
            let cards: Vec<Arc<Card>> = (0..ranks)
                .map(|r| Arc::clone(&opened[r % opened.len()]))
                .collect();
            let mut group = flag_group_with(
                &cards,
                capacity,
                EXCHANGE_WAIT_BUDGET_NS,
                None,
                Variant::Push,
                ExchangeWire::F32,
            )
            .expect("group");
            let partials: Vec<DeviceBuffer> = cards
                .iter()
                .map(|c| c.alloc(capacity * 4).unwrap())
                .collect();
            let codes: Vec<DeviceBuffer> =
                cards.iter().map(|c| c.alloc(256 * 2560).unwrap()).collect();
            let scales: Vec<DeviceBuffer> =
                cards.iter().map(|c| c.alloc(256 * 160).unwrap()).collect();
            for (epoch, rows) in [1u32, 8, 3, 256, 5, 32, 2, 16, 7, 33, 4, 100, 64, 13]
                .into_iter()
                .enumerate()
            {
                let epoch = epoch as u32;
                let n = rows as usize * width;
                // the owned rows tile the pass in rank order of their segments
                let mut owned: Vec<(u32, u32)> = (0..ranks)
                    .map(|r| owned_rows(r, ranks, rows).unwrap())
                    .collect();
                owned.sort_unstable();
                assert_eq!(owned.first().unwrap().0, 0);
                assert_eq!(owned.last().unwrap().1, rows);
                assert!(owned.windows(2).all(|w| w[0].1 == w[1].0));
                let data: Vec<Vec<f32>> = (0..ranks)
                    .map(|r| (0..n).map(|i| partial(r, epoch, i)).collect())
                    .collect();
                for (buffer, values) in partials.iter().zip(&data) {
                    buffer.write(&bytes(values)).unwrap();
                }
                // an all-reduce of other partials between, so the row kernels share the epochs
                for card in &opened {
                    card.synchronize().unwrap();
                }
                on_streams(&mut group, &cards, |_, exchange, stream| {
                    exchange
                        .reduce_scatter(
                            &partials[exchange.rank()],
                            rows,
                            width as u32,
                            Some(stream),
                        )
                        .unwrap();
                });
                let want = bytes(&all_reduce(&data, ExchangeAlgorithm::OneShot).unwrap()[0]);
                for (rank, buffer) in partials.iter().enumerate() {
                    assert!(!group[rank].record().unwrap().stopped());
                    let (lo, hi) = owned_rows(rank, ranks, rows).unwrap();
                    let range = lo as usize * width * 4..hi as usize * width * 4;
                    let mut got = vec![0u8; n * 4];
                    buffer.read(&mut got).unwrap();
                    assert!(
                        got[range.clone()] == want[range],
                        "{ranks} ranks rows={rows}: rank {rank}'s own rows differ"
                    );
                }
                // the gather of two arrays, then of the f32 rows, each rank holding its own rows
                let fields = [(2560usize, &codes), (160, &scales)];
                for (field, (bytes_a_row, buffers)) in fields.iter().enumerate() {
                    for (rank, buffer) in buffers.iter().enumerate() {
                        buffer
                            .write(&owned_bytes(
                                rank,
                                ranks,
                                rows,
                                *bytes_a_row,
                                epoch * 8 + field as u32,
                            ))
                            .unwrap();
                    }
                }
                for card in &opened {
                    card.synchronize().unwrap();
                }
                on_streams(&mut group, &cards, |rank, exchange, stream| {
                    exchange
                        .gather(
                            &[(&codes[rank], 2560), (&scales[rank], 160)],
                            rows,
                            Some(stream),
                        )
                        .unwrap();
                });
                on_streams(&mut group, &cards, |rank, exchange, stream| {
                    exchange
                        .gather(&[(&partials[rank], (width * 4) as u32)], rows, Some(stream))
                        .unwrap();
                });
                let records: Vec<StopRecord> = group.iter().map(|x| x.record().unwrap()).collect();
                assert!(
                    records.iter().all(|r| !r.stopped()),
                    "{ranks} ranks rows={rows}: a gather stopped: {records:?}"
                );
                for (field, (bytes_a_row, buffers)) in fields.iter().enumerate() {
                    let mut whole = vec![0u8; rows as usize * bytes_a_row];
                    for rank in 0..ranks {
                        let mine =
                            owned_bytes(rank, ranks, rows, *bytes_a_row, epoch * 8 + field as u32);
                        let (lo, hi) = owned_rows(rank, ranks, rows).unwrap();
                        let range = lo as usize * bytes_a_row..hi as usize * bytes_a_row;
                        whole[range.clone()].copy_from_slice(&mine[range]);
                    }
                    for (rank, buffer) in buffers.iter().enumerate() {
                        let mut got = vec![0u8; whole.len()];
                        buffer.read(&mut got).unwrap();
                        let bad: Vec<usize> =
                            (0..whole.len()).filter(|&i| got[i] != whole[i]).collect();
                        assert!(
                            bad.is_empty(),
                            "{ranks} ranks rows={rows} field {field}: rank {rank} misses an owner's bytes: {} of {} \
                             differ, first at {:?}, last at {:?}, owners {:?}",
                            bad.len(),
                            whole.len(),
                            bad.first(),
                            bad.last(),
                            (0..ranks)
                                .map(|r| owned_rows(r, ranks, rows).unwrap())
                                .collect::<Vec<_>>()
                        );
                    }
                }
                for (rank, buffer) in partials.iter().enumerate() {
                    assert!(!group[rank].record().unwrap().stopped());
                    let mut got = vec![0u8; n * 4];
                    buffer.read(&mut got).unwrap();
                    assert!(
                        got == want,
                        "{ranks} ranks rows={rows}: rank {rank}'s gathered sums differ"
                    );
                }
                // and an all-reduce on the same epochs
                for (buffer, values) in partials.iter().zip(&data) {
                    buffer.write(&bytes(values)).unwrap();
                }
                for card in &opened {
                    card.synchronize().unwrap();
                }
                on_streams(&mut group, &cards, |rank, exchange, stream| {
                    exchange
                        .all_reduce(&partials[rank], n as u32, Some(stream))
                        .unwrap();
                });
                for buffer in &partials {
                    let mut got = vec![0u8; n * 4];
                    buffer.read(&mut got).unwrap();
                    assert!(
                        got == want,
                        "{ranks} ranks rows={rows}: the all-reduce after differs"
                    );
                }
            }
            eprintln!(
                "{ranks} ranks on {} cards: reductions by rows bit-identical",
                opened.len()
            );
        }
    }

    /// **The gather by columns leaves both ranks of every pair `{2k, 2k + 1}` each other's columns at their places**,
    /// on a pair and on four ranks (the grid's key-head groups of two sequence slices): three arrays of an attended
    /// row's shapes (2,048 codes, 256 bytes of scales and 256 of sums a rank a row, Bielik 7B's share), each rank's own
    /// rows packed, for row counts 1 to 128; both ranks' `whole` arrays of a pair are its first rank's columns then its
    /// second's of every row, byte for byte, nothing of the other pair, and bytes past the rows stay untouched. The epochs
    /// interleave with all-reduces of the whole group, so the parities and consumed words are the other kernels'.
    ///
    /// **Mutation (run):** the received units stored at the rank's own columns (`whole_unit(.., rank % 2)` in the take
    /// loop): every row's peer columns are missing on both ranks.
    #[test]
    #[ignore = "opens cards 1, 3, 4 and 5 (or TENTA_NVIDIA_TP_CARDS; CUDA_DEVICE_ORDER=PCI_BUS_ID)"]
    fn the_gather_by_columns_places_every_ranks_columns() {
        let Some(ordinals) = super::super::tests::cards_or_skip(2) else {
            return;
        };
        let driver = Driver::load().expect("libcuda loads");
        let opened: Vec<Arc<Card>> = ordinals
            .iter()
            .map(|&o| driver.open(o).expect("open"))
            .collect();
        for ranks in [2usize, 4] {
            gather_columns_on(&opened, ranks);
        }
    }

    /// The gather by columns of [`the_gather_by_columns_places_every_ranks_columns`] on a group of `ranks` over `opened`
    /// (rank `r` on card `r mod` the cards).
    fn gather_columns_on(opened: &[Arc<Card>], ranks: usize) {
        let cards: Vec<Arc<Card>> = (0..ranks)
            .map(|r| Arc::clone(&opened[r % opened.len()]))
            .collect();
        let (hidden, most) = (4096usize, 128usize);
        let mut group = flag_group_with(
            &cards,
            most * hidden,
            EXCHANGE_WAIT_BUDGET_NS,
            None,
            Variant::Push,
            ExchangeWire::F32,
        )
        .expect("group");
        let widths = [2048usize, 256, 256];
        let own: Vec<Vec<DeviceBuffer>> = cards
            .iter()
            .map(|c| widths.iter().map(|w| c.alloc(most * w).unwrap()).collect())
            .collect();
        let whole: Vec<Vec<DeviceBuffer>> = cards
            .iter()
            .map(|c| {
                widths
                    .iter()
                    .map(|w| c.alloc(most * 2 * w + 64).unwrap())
                    .collect()
            })
            .collect();
        let partials: Vec<DeviceBuffer> = cards
            .iter()
            .map(|c| c.alloc(most * hidden * 4).unwrap())
            .collect();
        let fill = |rank: usize, field: usize, epoch: u32, len: usize| -> Vec<u8> {
            (0..len)
                .map(|i| {
                    ((i as u32).wrapping_mul(2_654_435_761)
                        ^ (epoch * 8 + field as u32).wrapping_mul(977)
                        ^ (rank as u32).wrapping_mul(40_503)) as u8
                })
                .collect()
        };
        for (epoch, rows) in [1u32, 7, 128, 2, 33, 16, 100, 3].into_iter().enumerate() {
            let epoch = epoch as u32;
            let n = rows as usize;
            for rank in 0..ranks {
                for (field, width) in widths.iter().enumerate() {
                    own[rank][field]
                        .write(&fill(rank, field, epoch, most * width))
                        .unwrap();
                    whole[rank][field]
                        .write(&vec![0xa5; most * 2 * width + 64])
                        .unwrap();
                }
            }
            let data: Vec<Vec<f32>> = (0..ranks)
                .map(|r| (0..n * hidden).map(|i| partial(r, epoch, i)).collect())
                .collect();
            for (buffer, values) in partials.iter().zip(&data) {
                buffer.write(&bytes(values)).unwrap();
            }
            for card in opened {
                card.synchronize().unwrap();
            }
            // an all-reduce, the gather, and an all-reduce again on the same exchange
            on_streams(&mut group, &cards, |rank, exchange, stream| {
                exchange
                    .all_reduce(&partials[rank], (n * hidden) as u32, Some(stream))
                    .unwrap();
                let fields: Vec<ColumnField<'_>> = (0..3)
                    .map(|f| ColumnField {
                        own: &own[rank][f],
                        whole: &whole[rank][f],
                        bytes: widths[f] as u32,
                    })
                    .collect();
                exchange
                    .gather_columns(&fields, rows, Some(stream))
                    .unwrap();
                exchange
                    .all_reduce(&partials[rank], (n * hidden) as u32, Some(stream))
                    .unwrap();
            });
            let records: Vec<StopRecord> = group.iter().map(|x| x.record().unwrap()).collect();
            assert!(
                records.iter().all(|r| !r.stopped()),
                "{ranks} ranks, rows={rows}: an exchange stopped: {records:?}"
            );
            for (field, width) in widths.iter().enumerate() {
                for (rank, buffers) in whole.iter().enumerate() {
                    let pair = rank - rank % 2;
                    let mut want = vec![0xa5u8; most * 2 * width + 64];
                    for row in 0..n {
                        for place in 0..2 {
                            let source = fill(pair + place, field, epoch, most * width);
                            want[row * 2 * width + place * width..][..*width]
                                .copy_from_slice(&source[row * width..][..*width]);
                        }
                    }
                    let mut got = vec![0u8; want.len()];
                    buffers[field].read(&mut got).unwrap();
                    let bad: Vec<usize> = (0..want.len()).filter(|&i| got[i] != want[i]).collect();
                    assert!(
                        bad.is_empty(),
                        "{ranks} ranks, rows={rows} field {field}: rank {rank} holds {} wrong bytes of {}, first at {:?}",
                        bad.len(),
                        want.len(),
                        bad.first()
                    );
                }
            }
            // the sums of the second all-reduce: the reference's of the first's sums on every rank
            let once = all_reduce(&data, ExchangeAlgorithm::OneShot).unwrap();
            let again: Vec<Vec<f32>> = vec![once[0].clone(); ranks];
            let want = bytes(&all_reduce(&again, ExchangeAlgorithm::OneShot).unwrap()[0]);
            for (rank, buffer) in partials.iter().enumerate() {
                let mut got = vec![0u8; n * hidden * 4];
                buffer.read(&mut got).unwrap();
                assert!(
                    got == want,
                    "{ranks} ranks, rows={rows}: rank {rank}'s all-reduce beside the gather differs"
                );
            }
        }
        eprintln!(
            "the gather by columns places every rank's columns inside its pair of {ranks} ranks"
        );
    }

    /// **A rank that stops ends the reductions by rows within the budget**: the last rank runs no exchange from
    /// epoch 3 on (a gather of codes, after a reduce-scatter and a gather), on a pair and on four ranks; every rank's
    /// card finishes the epochs it was given within the budget and the look interval, every survivor is stopped, the
    /// first to time out names the faulty rank, the later kernels end at once, and a new group on the same cards
    /// reduces right.
    #[test]
    #[ignore = "opens cards 1, 3, 4 and 5 (or TENTA_NVIDIA_TP_CARDS; CUDA_DEVICE_ORDER=PCI_BUS_ID)"]
    fn a_rank_that_stops_ends_the_reductions_by_rows_within_the_budget() {
        let Some(ordinals) = super::super::tests::cards_or_skip(2) else {
            return;
        };
        let driver = Driver::load().expect("libcuda loads");
        let opened: Vec<Arc<Card>> = ordinals
            .iter()
            .map(|&o| driver.open(o).expect("open"))
            .collect();
        let budget = std::time::Duration::from_millis(250);
        let (rows, width) = (32u32, 5120u32);
        let capacity = (rows * width) as usize;
        for ranks in [2usize, 4] {
            let cards: Vec<Arc<Card>> = (0..ranks)
                .map(|r| Arc::clone(&opened[r % opened.len()]))
                .collect();
            let faulty = ranks - 1;
            let partials: Vec<DeviceBuffer> = cards
                .iter()
                .map(|c| c.alloc(capacity * 4).unwrap())
                .collect();
            let codes: Vec<DeviceBuffer> = cards
                .iter()
                .map(|c| c.alloc((rows * width / 2) as usize).unwrap())
                .collect();
            let scales: Vec<DeviceBuffer> = cards
                .iter()
                .map(|c| c.alloc((rows * width / 32) as usize).unwrap())
                .collect();
            let epoch = |group: &mut [FlagExchange], cards: &[Arc<Card>], e: u32| {
                on_streams(group, cards, |rank, exchange, stream| {
                    if e % 2 == 1 {
                        exchange
                            .gather(
                                &[(&codes[rank], width / 2), (&scales[rank], width / 32)],
                                rows,
                                Some(stream),
                            )
                            .unwrap();
                    } else {
                        exchange
                            .reduce_scatter(&partials[rank], rows, width, Some(stream))
                            .unwrap();
                    }
                });
            };
            let budget_ns = u64::try_from(budget.as_nanos()).unwrap();
            let mut group = flag_group_with(
                &cards,
                capacity,
                budget_ns,
                Some((faulty, 3)),
                Variant::Push,
                ExchangeWire::F32,
            )
            .expect("group");
            for e in 1..=2 {
                epoch(&mut group, &cards, e);
                assert!(
                    group.iter().all(|x| !x.record().unwrap().stopped()),
                    "epoch {e}"
                );
            }
            let started = std::time::Instant::now();
            epoch(&mut group, &cards, 3);
            let took = started.elapsed();
            let records: Vec<StopRecord> = group.iter().map(|x| x.record().unwrap()).collect();
            for (rank, record) in records.iter().enumerate() {
                eprintln!(
                    "rows ranks={ranks}: rank {rank} after {:.1} ms: {}",
                    took.as_secs_f64() * 1e3,
                    record.describe(rank).unwrap_or_else(|| "running".into())
                );
                assert!(record.stopped(), "rank {rank} was not stopped");
            }
            assert!(
                took >= budget && took < budget + std::time::Duration::from_millis(400),
                "{took:?}"
            );
            let named: Vec<String> = records
                .iter()
                .enumerate()
                .filter(|(_, r)| r.timed_out())
                .map(|(rank, r)| r.describe(rank).unwrap())
                .collect();
            assert!(!named.is_empty());
            assert!(
                named
                    .iter()
                    .any(|why| why.contains(&format!("waiting for rank {faulty} at its"))),
                "{named:?}"
            );
            let started = std::time::Instant::now();
            for e in 4..=6 {
                epoch(&mut group, &cards, e);
            }
            assert!(
                started.elapsed() < std::time::Duration::from_millis(100),
                "later kernels waited"
            );
            // a new group reduces right
            let mut group = flag_group_with(
                &cards,
                capacity,
                EXCHANGE_WAIT_BUDGET_NS,
                None,
                Variant::Push,
                ExchangeWire::F32,
            )
            .expect("a new group");
            let n = capacity;
            let data: Vec<Vec<f32>> = (0..ranks)
                .map(|r| (0..n).map(|i| partial(r, 5, i)).collect())
                .collect();
            for (buffer, values) in partials.iter().zip(&data) {
                buffer.write(&bytes(values)).unwrap();
            }
            for card in &opened {
                card.synchronize().unwrap();
            }
            epoch(&mut group, &cards, 2);
            let want = bytes(&all_reduce(&data, ExchangeAlgorithm::OneShot).unwrap()[0]);
            for (rank, buffer) in partials.iter().enumerate() {
                let (lo, hi) = owned_rows(rank, ranks, rows).unwrap();
                let range = (lo * width * 4) as usize..(hi * width * 4) as usize;
                let mut got = vec![0u8; n * 4];
                buffer.read(&mut got).unwrap();
                assert!(
                    got[range.clone()] == want[range],
                    "the new group's rows differ"
                );
            }
        }
    }

    /// **The time of the reductions by rows against the all-reduce**, free-running as [`flag_all_reduce_timing`]
    /// (one host thread and stream a card, 1,000 after 50, 200 from 128 rows; the slowest rank's mean): the
    /// all-reduce as `all_reduce` chooses, the reduce-scatter of the same f32 rows, the gather of their MXFP4 codes
    /// and scales (`5120 / 2` and `5120 / 32` bytes a row) and the gather of f32 rows.
    #[test]
    #[ignore = "opens cards 1, 3, 4 and 5 (or TENTA_NVIDIA_TP_CARDS; CUDA_DEVICE_ORDER=PCI_BUS_ID)"]
    fn reductions_by_rows_timing() {
        let Some(ordinals) = super::super::tests::cards_or_skip(2) else {
            return;
        };
        let driver = Driver::load().expect("libcuda loads");
        let cards: Vec<Arc<Card>> = ordinals
            .iter()
            .map(|&o| driver.open(o).expect("open"))
            .collect();
        let width = 5120u32;
        let capacity = 1024 * width as usize;
        let alloc = |bytes: usize| -> Vec<DeviceBuffer> {
            cards
                .iter()
                .map(|card| {
                    let b = card.alloc(bytes).unwrap();
                    b.fill(0).unwrap();
                    b
                })
                .collect()
        };
        let (partials, codes, scales) =
            (alloc(capacity * 4), alloc(1024 * 2560), alloc(1024 * 160));
        let mut group = flag_group_with(
            &cards,
            capacity,
            EXCHANGE_WAIT_BUDGET_NS,
            None,
            Variant::Push,
            wire_for(cards.len(), None),
        )
        .expect("group");
        for rows in [1u32, 2, 3, 4, 8, 16, 24, 32, 64, 128, 256, 512, 1024] {
            let reps = if rows >= 128 { 200u32 } else { 1000 };
            let mut line = format!(
                "rows timing {:?} cards={ordinals:?} rows={rows}:",
                group[0].wire()
            );
            for what in ["all-reduce", "reduce-scatter", "gather codes", "gather f32"] {
                let barrier = std::sync::Barrier::new(cards.len());
                let times = std::sync::Mutex::new(Vec::new());
                on_streams(&mut group, &cards, |rank, exchange, stream| {
                    let once = |exchange: &mut FlagExchange| match what {
                        "all-reduce" => exchange
                            .all_reduce(&partials[rank], rows * width, Some(stream))
                            .unwrap(),
                        "reduce-scatter" => exchange
                            .reduce_scatter(&partials[rank], rows, width, Some(stream))
                            .unwrap(),
                        "gather codes" => exchange
                            .gather(
                                &[(&codes[rank], 2560), (&scales[rank], 160)],
                                rows,
                                Some(stream),
                            )
                            .unwrap(),
                        _ => exchange
                            .gather(&[(&partials[rank], width * 4)], rows, Some(stream))
                            .unwrap(),
                    };
                    for _ in 0..50 {
                        once(exchange);
                    }
                    stream.synchronize().unwrap();
                    barrier.wait();
                    let started = std::time::Instant::now();
                    for _ in 0..reps {
                        once(exchange);
                    }
                    stream.synchronize().unwrap();
                    times
                        .lock()
                        .unwrap()
                        .push(started.elapsed().as_secs_f64() / f64::from(reps) * 1e6);
                });
                for exchange in &group {
                    assert!(!exchange.record().unwrap().stopped());
                }
                let worst = times.into_inner().unwrap().into_iter().fold(0.0, f64::max);
                line.push_str(&format!(" {what} {worst:.1} us;"));
            }
            eprintln!("{line}");
        }
    }

    #[test]
    #[ignore = "opens cards 1, 3, 4 and 5 (or TENTA_NVIDIA_TP_CARDS; CUDA_DEVICE_ORDER=PCI_BUS_ID)"]
    fn flag_all_reduce_matches_the_rank_tree_reference() {
        let Some(cards) = super::super::tests::cards_or_skip(2) else {
            return;
        };
        let driver = Driver::load().expect("libcuda loads");
        for variant in [Variant::Pull, Variant::Push] {
            check(&driver, &cards[..2], variant);
            check(&driver, &cards, variant);
        }
    }

    /// **Fault injection**: the last rank runs no exchange from epoch 4 on. Every survivor's card finishes within
    /// the budget (plus the look interval and the host), at least one survivor's record names the faulty rank and
    /// its ready word, the faulty rank is told, later all-reduces end at once, and a new group on the same cards sums
    /// right.
    fn fault(
        driver: &Arc<Driver>,
        ordinals: &[u32],
        n: usize,
        variant: Variant,
        wire: ExchangeWire,
    ) {
        let cards: Vec<Arc<Card>> = ordinals
            .iter()
            .map(|&o| driver.open(o).expect("open"))
            .collect();
        let ranks = cards.len();
        let faulty = ranks - 1;
        let budget = std::time::Duration::from_millis(250);
        let capacity = 16 * 5120;
        let partials: Vec<DeviceBuffer> = cards
            .iter()
            .map(|card| card.alloc(capacity * 4).unwrap())
            .collect();
        let reduce = |group: &mut [FlagExchange], epoch: u32| -> Vec<Vec<f32>> {
            let data: Vec<Vec<f32>> = (0..ranks)
                .map(|r| (0..n).map(|i| partial(r, epoch, i)).collect())
                .collect();
            for (buffer, values) in partials.iter().zip(&data) {
                buffer.write(&bytes(values)).unwrap();
            }
            for (exchange, buffer) in group.iter_mut().zip(&partials) {
                exchange
                    .all_reduce(buffer, n as u32, None)
                    .expect("all-reduce");
            }
            data
        };
        {
            let budget_ns = u64::try_from(budget.as_nanos()).unwrap();
            let mut group = flag_group_with(
                &cards,
                capacity,
                budget_ns,
                Some((faulty, 4)),
                variant,
                wire,
            )
            .expect("group");
            for epoch in 1..=3 {
                reduce(&mut group, epoch);
                for card in &cards {
                    card.synchronize().expect("synchronize");
                }
                for exchange in &group {
                    assert!(
                        !exchange.record().unwrap().stopped(),
                        "epoch {epoch}: stopped early"
                    );
                }
            }
            let started = std::time::Instant::now();
            for epoch in 4..=8 {
                reduce(&mut group, epoch);
            }
            let mut finished = Vec::new();
            for card in &cards {
                card.synchronize()
                    .expect("a stopped exchange ends its kernels cleanly");
                finished.push(started.elapsed());
            }
            let records: Vec<StopRecord> = group
                .iter()
                .map(|exchange| exchange.record().unwrap())
                .collect();
            for (rank, record) in records.iter().enumerate() {
                eprintln!(
                    "{variant:?} ranks={ranks} n={n}: rank {rank} card done after {:.1} ms: {}",
                    finished[rank].as_secs_f64() * 1e3,
                    record.describe(rank).unwrap_or_else(|| "running".into())
                );
                assert!(record.stopped(), "rank {rank} was not stopped");
                assert!(
                    finished[rank] < budget + std::time::Duration::from_millis(400),
                    "rank {rank} took {:?} against a budget of {budget:?}",
                    finished[rank]
                );
            }
            let named = records
                .iter()
                .enumerate()
                .filter(|(_, record)| record.timed_out())
                .map(|(rank, record)| record.describe(rank).unwrap())
                .collect::<Vec<_>>();
            assert!(!named.is_empty(), "no survivor timed out");
            assert!(
                named.iter().all(
                    |why| why.contains(&format!("waiting for rank {faulty} at its ready word"))
                ),
                "{named:?}"
            );
            assert!(!records[faulty].timed_out() && records[faulty].stopped());
            assert!(
                finished[..faulty].iter().all(|&t| t >= budget),
                "a survivor stopped before its budget: {finished:?}"
            );
        }
        // the cards still work: a new group sums right
        let mut group = flag_group_with(
            &cards,
            capacity,
            EXCHANGE_WAIT_BUDGET_NS,
            None,
            variant,
            wire,
        )
        .expect("a new group");
        let data = reduce(&mut group, 1);
        for card in &cards {
            card.synchronize().expect("synchronize");
        }
        let want: Vec<f32> = (0..n)
            .map(|i| {
                let values: Vec<f32> = data.iter().map(|d| d[i]).collect();
                round_to(wire, wire_tree(wire, &values))
            })
            .collect();
        let want = bytes(&want);
        for buffer in &partials {
            let mut got = vec![0u8; n * 4];
            buffer.read(&mut got).unwrap();
            assert!(got == want, "the new group's sum differs");
        }
    }

    #[test]
    #[ignore = "opens cards 1, 3, 4 and 5 (or TENTA_NVIDIA_TP_CARDS; CUDA_DEVICE_ORDER=PCI_BUS_ID)"]
    fn a_rank_that_stops_ends_every_survivors_wait_within_the_budget() {
        let Some(cards) = super::super::tests::cards_or_skip(2) else {
            return;
        };
        let driver = Driver::load().expect("libcuda loads");
        for variant in [Variant::Pull, Variant::Push] {
            for n in [5120, 81_920] {
                fault(&driver, &cards[..2], n, variant, ExchangeWire::F32);
                fault(&driver, &cards, n, variant, ExchangeWire::F32);
            }
        }
        // the in-band kernel (a 16-bit wire, a decode row) stops, names the rank and ends within the budget too
        for n in [5120, 2 * 5120] {
            fault(&driver, &cards[..2], n, Variant::Push, ExchangeWire::Bf16);
            fault(&driver, &cards, n, Variant::Push, ExchangeWire::Bf16);
        }
    }

    /// **A pair's fused norms are the all-reduce and the norm one after another, bit for bit** (ignored: two cards,
    /// `TENTA_NVIDIA_TP_CARDS`, `CUDA_DEVICE_ORDER=PCI_BUS_ID`): under the BF16 and the `f32` wire, for 1 to the most of
    /// [`FUSED_ROWS`] rows of 4,096 (a lone row too, which the programs leave to the separate road), each of the four norms a pair's program runs behind its exchange's prelude
    /// ([`fused_prelude`]: the Llama-family program's residual norm and quantiser, Gemma 4's sandwich, scaled sandwich
    /// and plain sandwich) leaves on both ranks the residual, the codes and the scales the separate all-reduce and the
    /// separate kernel leave, from the same partials; both ranks hold the same bits, and every epoch moves on as the
    /// separate road's. **Mutation (run):** the 16-bit wire's sum left unrounded (the last level's `true` of
    /// [`fused_prelude`]'s add made `false`): BF16's residual norm differs from the separate road's at one row.
    #[test]
    #[ignore = "opens two cards (TENTA_NVIDIA_TP_CARDS; CUDA_DEVICE_ORDER=PCI_BUS_ID)"]
    fn a_fused_norm_is_the_all_reduce_then_the_norm() {
        use crate::emitter::kernels::gemma4_kernels::{
            ActivationBlocks, SandwichThen, gemma4_sandwich_f32, register_columns,
        };
        use crate::emitter::kernels::rms_norm::{add_rms_quantize_after_f32, rms_quantize_f32};
        use crate::kernel::Target;
        let Some(ordinals) = super::super::tests::cards_or_skip(2) else {
            return;
        };
        let driver = Driver::load().expect("libcuda loads");
        let opened: Vec<Arc<Card>> = ordinals
            .iter()
            .take(2)
            .map(|&o| driver.open(o).expect("open"))
            .collect();
        let cards: Vec<Arc<Card>> = (0..2)
            .map(|r| Arc::clone(&opened[r % opened.len()]))
            .collect();
        let target = Target::Sm86;
        let (hidden, most) = (4096usize, *FUSED_ROWS.end() as usize);
        let words = most * hidden;
        for wire in [ExchangeWire::Bf16, ExchangeWire::F32] {
            let mut group = flag_group_with(
                &cards,
                128 * hidden,
                EXCHANGE_WAIT_BUDGET_NS,
                None,
                Variant::Push,
                wire,
            )
            .expect("group");
            // (separate, fused) a kind, each rank its own fused kernel
            let kinds = ["llama", "sandwich", "sandwich-scaled", "sandwich-plain"];
            let mut modules = Vec::new();
            let kernels: Vec<Vec<(Function, Function)>> = (0..2)
                .map(|rank| {
                    let built = |partial: &str| {
                        group[rank]
                            .fused_prelude(partial)
                            .expect("a pair's prelude")
                            .expect("a pair has one")
                    };
                    let (add, u) = (built("add"), built("u"));
                    let columns = register_columns(hidden as u32);
                    let pairs = [
                        (
                            rms_quantize_f32(target, true).unwrap(),
                            add_rms_quantize_after_f32(target, &add).unwrap(),
                        ),
                        (
                            gemma4_sandwich_f32(
                                target,
                                SandwichThen::Norm,
                                false,
                                columns,
                                ActivationBlocks::Q8,
                                None,
                            )
                            .unwrap(),
                            gemma4_sandwich_f32(
                                target,
                                SandwichThen::Norm,
                                false,
                                columns,
                                ActivationBlocks::Q8,
                                Some(&u),
                            )
                            .unwrap(),
                        ),
                        (
                            gemma4_sandwich_f32(
                                target,
                                SandwichThen::Norm,
                                true,
                                columns,
                                ActivationBlocks::Q8,
                                None,
                            )
                            .unwrap(),
                            gemma4_sandwich_f32(
                                target,
                                SandwichThen::Norm,
                                true,
                                columns,
                                ActivationBlocks::Q8,
                                Some(&u),
                            )
                            .unwrap(),
                        ),
                        (
                            gemma4_sandwich_f32(
                                target,
                                SandwichThen::Plain,
                                false,
                                columns,
                                ActivationBlocks::Q8,
                                None,
                            )
                            .unwrap(),
                            gemma4_sandwich_f32(
                                target,
                                SandwichThen::Plain,
                                false,
                                columns,
                                ActivationBlocks::Q8,
                                Some(&u),
                            )
                            .unwrap(),
                        ),
                    ];
                    pairs
                        .into_iter()
                        .map(|(separate, fused)| {
                            let mut load = |kernel: crate::emitter::PtxKernel| {
                                let module =
                                    cards[rank].load_ptx(kernel.image.text()).expect("ptx");
                                let function =
                                    module.function(&kernel.descriptor.name).expect("entry");
                                modules.push(module);
                                function
                            };
                            (load(separate), load(fused))
                        })
                        .collect()
                })
                .collect();
            // x, partial, gain, next gain, then three outputs, on each rank
            let buffers: Vec<Vec<DeviceBuffer>> = cards
                .iter()
                .map(|card| (0..7).map(|_| card.alloc(words * 4).unwrap()).collect())
                .collect();
            let gain: Vec<f32> = (0..hidden).map(|i| 0.5 + (i % 7) as f32 * 0.125).collect();
            let next: Vec<f32> = (0..hidden)
                .map(|i| 1.25 - (i % 5) as f32 * 0.0625)
                .collect();
            let residual: Vec<f32> = (0..words).map(|i| partial(7, 3, i) * 0.25).collect();
            let mut epoch = 0;
            for rows in [1usize, 2, 3, 5, 8, 16, 31, 32] {
                for (kind, name) in kinds.iter().enumerate() {
                    epoch += 1;
                    let mut roads: Vec<Vec<u8>> = Vec::new();
                    for fused in [false, true] {
                        for (rank, own) in buffers.iter().enumerate() {
                            let data: Vec<f32> =
                                (0..words).map(|i| partial(rank, epoch, i)).collect();
                            own[0].write(&bytes(&residual)).unwrap();
                            own[1].write(&bytes(&data)).unwrap();
                            own[2].write(&bytes(&gain)).unwrap();
                            own[3].write(&bytes(&next)).unwrap();
                            for out in &own[4..] {
                                out.fill(0).unwrap();
                            }
                        }
                        for card in &opened {
                            card.synchronize().unwrap();
                        }
                        on_streams(&mut group, &cards, |rank, exchange, stream| {
                            let b = &buffers[rank];
                            let mut args: Vec<Arg<'_>> = if kind == 0 {
                                vec![
                                    Arg::Ptr(&b[0]),
                                    Arg::Ptr(&b[1]),
                                    Arg::Ptr(&b[2]),
                                    Arg::Ptr(&b[4]),
                                    Arg::Ptr(&b[5]),
                                    Arg::Ptr(&b[6]),
                                    Arg::U32(hidden as u32),
                                    Arg::U32(1.0e-5_f32.to_bits()),
                                ]
                            } else {
                                vec![
                                    Arg::Ptr(&b[0]),
                                    Arg::Ptr(&b[1]),
                                    Arg::Ptr(&b[2]),
                                    Arg::Ptr(&b[3]),
                                    Arg::Ptr(&b[4]),
                                    Arg::Ptr(&b[5]),
                                    Arg::U32(hidden as u32),
                                    Arg::U32(1.0e-6_f32.to_bits()),
                                    Arg::U32(0.75_f32.to_bits()),
                                ]
                            };
                            let (separate, together) = &kernels[rank][kind];
                            let kernel = if fused {
                                args.extend(exchange.fused_arguments());
                                together
                            } else {
                                exchange
                                    .all_reduce(&b[1], (rows * hidden) as u32, Some(stream))
                                    .unwrap();
                                separate
                            };
                            kernel
                                .launch([rows as u32, 1, 1], [256, 1, 1], 0, &args, Some(stream))
                                .unwrap();
                        });
                        let mut held = Vec::new();
                        for (rank, own) in buffers.iter().enumerate() {
                            assert!(group[rank].record().unwrap().describe(rank).is_none());
                            let mut rank_bytes = Vec::new();
                            // the residual and the three outputs
                            for at in [0, 4, 5, 6] {
                                let mut out = vec![0u8; own[at].len()];
                                own[at].read(&mut out).unwrap();
                                rank_bytes.extend_from_slice(&out);
                            }
                            held.push(rank_bytes);
                        }
                        assert_eq!(
                            held[0],
                            held[1],
                            "{} {name} rows {rows} fused {fused}: the ranks differ",
                            wire.name()
                        );
                        roads.push(held.swap_remove(0));
                    }
                    assert!(
                        roads[0] == roads[1],
                        "{} {name}: {rows} rows fused differ from the all-reduce and the norm",
                        wire.name()
                    );
                }
            }
            let records: Vec<StopRecord> = group.iter().map(|g| g.record().unwrap()).collect();
            assert_eq!(records[0].epoch, records[1].epoch);
            println!(
                "{}: the four fused norms at 1 to {most} rows answer the all-reduce and the norm, bit for bit, epoch {}",
                wire.name(),
                records[0].epoch
            );
        }
    }
}
