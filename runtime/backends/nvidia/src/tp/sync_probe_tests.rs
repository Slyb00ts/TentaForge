// =============================================================================
// File: sync_probe_tests.rs
// Description: The persistent-kernel road's stage 0 on NVIDIA (the pair decode analysis of 2026-12-17, its section 6.6),
//              a diagnostic: what a one-way flag between two cards costs inside running kernels (a ping-pong of peer
//              stores, each card's thread polling its own memory), what a barrier over 64 resident blocks up to the
//              card's resident maximum of one cooperative grid costs, and what a dependent launch costs beside them, on
//              one stream and as a node of a recorded graph. Every figure is the device's clock (`%globaltimer`) over
//              10,000 rounds after 64 warm ones, best of five; each probe has a negative control that must strand.
// Example: CUDA_DEVICE_ORDER=PCI_BUS_ID TENTA_NVIDIA_TP_CARDS=0,1 cargo test --release -p tenta-backend-nvidia
//          --features nvidia --lib sync_probe -- --ignored --nocapture --test-threads=1
// =============================================================================

use std::sync::Arc;
use std::time::Instant;

use crate::driver::{Arg, Card, DeviceBuffer, Driver, LoadedModule, StreamKind};

/// Rounds a probe runs before its clock starts.
const WARM_ROUNDS: u32 = 64;
/// Rounds timed after the warm ones.
const TIMED_ROUNDS: u32 = 10_000;
/// Every round a probe runs.
const ROUNDS: u32 = WARM_ROUNDS + TIMED_ROUNDS;
/// How long a probe's wait may spin before it gives up (a peer or a block that never arrives).
const BUDGET_NS: u64 = 2_000_000_000;
/// A negative control's budget: it must give up, so it is short.
const CONTROL_BUDGET_NS: u64 = 100_000_000;
/// Runs a figure is the best of.
const RUNS: usize = 5;
/// Bytes from a card's flag word to its payload word (separate 128-byte lines).
const PAYLOAD_AT: u64 = 128;

/// The probes. Each records into its `out`: the start clock (`%globaltimer`, ns) at the first timed round, the end clock
/// after the last, the payload mismatches (flag), the round a wait gave up at (+24), the SM clock (`%clock64`) at the
/// start and the end (+32, +40) and a gave-up mark (+48).
const HEADER: &str = r"
.version 7.8
.target sm_80
.address_size 64

.shared .align 4 .u32 probe_stop;
";

/// The flag probe, one entry a [`FlagForm`] (`@NAME@`, `@SEND@` its store of a round to the peer).
const FLAG_PROBE: &str = r"
.visible .entry flag_probe_@NAME@(
    .param .u64 own, .param .u64 peer, .param .u64 own_data, .param .u64 peer_data,
    .param .u32 rounds, .param .u32 rank, .param .u64 out, .param .u64 budget)
{
    .reg .pred %p<4>;
    .reg .b32 %r<12>;
    .reg .b64 %d<16>;
    mov.u32 %r0, %tid.x;
    setp.ne.u32 %p0, %r0, 0;
    @%p0 bra F_DONE;
    ld.param.u64 %d0, [own];
    ld.param.u64 %d1, [peer];
    ld.param.u64 %d2, [own_data];
    ld.param.u64 %d3, [peer_data];
    ld.param.u32 %r1, [rounds];
    ld.param.u32 %r2, [rank];
    ld.param.u64 %d4, [out];
    ld.param.u64 %d5, [budget];
    mov.u64 %d6, %globaltimer;
    add.u64 %d7, %d6, %d5;
    mov.u32 %r3, 0;
    mov.u32 %r4, 1;
    mov.u64 %d8, 0;
    mov.u64 %d9, 0;
    setp.eq.u32 %p2, %r2, 0;
F_LOOP:
    setp.gt.u32 %p1, %r4, %r1;
    @%p1 bra F_FINISH;
    setp.ne.u32 %p1, %r4, FIRST;
    @%p1 bra F_SKIP;
    mov.u64 %d8, %globaltimer;
    mov.u64 %d9, %clock64;
F_SKIP:
    @!%p2 bra F_WAIT;
F_SEND:
@SEND@
    @!%p2 bra F_NEXT;
F_WAIT:
    mov.u32 %r5, 0;
F_SPIN:
    ld.volatile.global.u32 %r6, [%d0];
    setp.eq.u32 %p1, %r6, %r4;
    @%p1 bra F_GOT;
    add.u32 %r5, %r5, 1;
    and.b32 %r7, %r5, 255;
    setp.ne.u32 %p1, %r7, 0;
    @%p1 bra F_SPIN;
    mov.u64 %d10, %globaltimer;
    setp.lt.u64 %p1, %d10, %d7;
    @%p1 bra F_SPIN;
    st.global.u32 [%d4+24], %r4;
    mov.u32 %r10, 1;
    st.global.u32 [%d4+48], %r10;
    bra F_DONE;
F_GOT:
    ld.volatile.global.u32 %r8, [%d2];
    setp.ne.u32 %p1, %r8, %r4;
    selp.u32 %r9, 1, 0, %p1;
    add.u32 %r3, %r3, %r9;
    @!%p2 bra F_SEND;
F_NEXT:
    add.u32 %r4, %r4, 1;
    bra F_LOOP;
F_FINISH:
    mov.u64 %d12, %globaltimer;
    mov.u64 %d13, %clock64;
    st.global.u64 [%d4], %d8;
    st.global.u64 [%d4+8], %d12;
    st.global.u32 [%d4+16], %r3;
    st.global.u64 [%d4+32], %d9;
    st.global.u64 [%d4+40], %d13;
F_DONE:
    ret;
}
";

/// The barrier probe, one entry a [`BarrierForm`] (`@NAME@`, `@ARRIVE@`, `@POLL@`, `@ACQUIRE@`).
const BARRIER_PROBE: &str = r"
.visible .entry barrier_probe_@NAME@(
    .param .u64 counter, .param .u32 rounds, .param .u32 extra, .param .u64 out, .param .u64 budget)
{
    .reg .pred %p<4>;
    .reg .b32 %r<16>;
    .reg .b64 %d<12>;
    mov.u32 %r0, %tid.x;
    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %nctaid.x;
    ld.param.u64 %d0, [counter];
    ld.param.u32 %r3, [rounds];
    ld.param.u32 %r4, [extra];
    ld.param.u64 %d1, [out];
    ld.param.u64 %d2, [budget];
    add.u32 %r2, %r2, %r4;
    mov.u64 %d3, %globaltimer;
    add.u64 %d4, %d3, %d2;
    setp.eq.u32 %p0, %r0, 0;
    or.b32 %r5, %r0, %r1;
    setp.eq.u32 %p3, %r5, 0;
    mov.u32 %r6, 1;
    mov.u32 %r7, 0;
    mov.u64 %d5, 0;
    mov.u64 %d6, 0;
    mov.u32 %r13, 0;
    @%p0 st.shared.u32 [probe_stop], %r13;
    bar.sync 0;
B_LOOP:
    setp.gt.u32 %p1, %r6, %r3;
    @%p1 bra B_FINISH;
    setp.eq.u32 %p1, %r6, FIRST;
    and.pred %p1, %p1, %p3;
    @!%p1 bra B_SKIP;
    mov.u64 %d5, %globaltimer;
    mov.u64 %d6, %clock64;
B_SKIP:
    add.u32 %r7, %r7, %r2;
    @!%p0 bra B_MET;
@ARRIVE@
    mov.u32 %r9, 0;
B_SPIN:
@POLL@
    setp.ge.u32 %p1, %r10, %r7;
    @%p1 bra B_ACQ;
    add.u32 %r9, %r9, 1;
    and.b32 %r11, %r9, 255;
    setp.ne.u32 %p1, %r11, 0;
    @%p1 bra B_SPIN;
    mov.u64 %d7, %globaltimer;
    setp.lt.u64 %p1, %d7, %d4;
    @%p1 bra B_SPIN;
    mov.u32 %r13, 1;
    st.shared.u32 [probe_stop], %r13;
    st.global.u32 [%d1+24], %r6;
    st.global.u32 [%d1+48], %r13;
    bra B_MET;
B_ACQ:
@ACQUIRE@
B_MET:
    bar.sync 0;
    ld.shared.u32 %r12, [probe_stop];
    setp.ne.u32 %p1, %r12, 0;
    @%p1 bra B_DONE;
    add.u32 %r6, %r6, 1;
    bra B_LOOP;
B_FINISH:
    @!%p3 bra B_DONE;
    mov.u64 %d9, %globaltimer;
    mov.u64 %d10, %clock64;
    st.global.u64 [%d1], %d5;
    st.global.u64 [%d1+8], %d9;
    st.global.u64 [%d1+32], %d6;
    st.global.u64 [%d1+40], %d10;
B_DONE:
    ret;
}
";

/// The dependent launch's stamp (block 0's thread 0 writes the clock at its start) and the spin that lets the host
/// queue ahead.
const LAUNCH_PROBES: &str = r"
.visible .entry stamp(.param .u64 out, .param .u32 at)
{
    .reg .pred %p0;
    .reg .b32 %r<2>;
    .reg .b64 %d<3>;
    mov.u32 %r0, %tid.x;
    mov.u32 %r1, %ctaid.x;
    or.b32 %r0, %r0, %r1;
    setp.ne.u32 %p0, %r0, 0;
    @%p0 bra S_DONE;
    ld.param.u64 %d0, [out];
    ld.param.u32 %r1, [at];
    mov.u64 %d1, %globaltimer;
    mad.wide.u32 %d2, %r1, 8, %d0;
    st.global.u64 [%d2], %d1;
S_DONE:
    ret;
}

.visible .entry spin(.param .u64 ns)
{
    .reg .pred %p0;
    .reg .b64 %t<3>;
    ld.param.u64 %t1, [ns];
    mov.u64 %t0, %globaltimer;
    add.u64 %t1, %t0, %t1;
P_SPIN:
    mov.u64 %t2, %globaltimer;
    setp.lt.u64 %p0, %t2, %t1;
    @%p0 bra P_SPIN;
    ret;
}
";

/// What one probe recorded.
#[derive(Debug)]
struct Record {
    start: u64,
    end: u64,
    mismatches: u32,
    gave_up_at: Option<u32>,
    cycles: u64,
}

impl Record {
    fn read(out: &DeviceBuffer) -> Record {
        let mut bytes = [0u8; 64];
        out.read(&mut bytes).expect("the record reads");
        let word = |at: usize| u64::from_le_bytes(bytes[at..at + 8].try_into().expect("8 bytes"));
        let half = |at: usize| u32::from_le_bytes(bytes[at..at + 4].try_into().expect("4 bytes"));
        Record {
            start: word(0),
            end: word(8),
            mismatches: half(16),
            gave_up_at: (half(48) != 0).then(|| half(24)),
            cycles: word(40).wrapping_sub(word(32)),
        }
    }

    /// Microseconds a timed round took, and the SM cycles.
    fn round(&self) -> (f64, f64) {
        assert!(
            self.gave_up_at.is_none() && self.end > self.start && self.start > 0,
            "the probe ran its rounds: {self:?}"
        );
        let rounds = f64::from(TIMED_ROUNDS);
        (
            (self.end - self.start) as f64 / 1e3 / rounds,
            self.cycles as f64 / rounds,
        )
    }
}

/// **How a flag probe stores a round into the peer**: the payload word, then the flag word, ordered by one of the memory
/// model's ways, or (`Unordered`, a measurement only) by none.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FlagForm {
    /// The payload, `fence.sc.sys`, the flag (relaxed at system scope): the stage 0 plan's form.
    Fence,
    /// The payload, then the flag by `st.release.sys`.
    Release,
    /// The flag word is the payload (a round's tag in the data, as the exchange's in-band road): one store.
    InBand,
    /// The payload, then the flag, relaxed, with no order between them: not a valid exchange, its mismatches counted.
    Unordered,
}

impl FlagForm {
    const ALL: [Self; 4] = [Self::Fence, Self::Release, Self::InBand, Self::Unordered];

    fn name(self) -> &'static str {
        match self {
            Self::Fence => "fence",
            Self::Release => "release",
            Self::InBand => "inband",
            Self::Unordered => "unordered",
        }
    }

    fn send(self) -> &'static str {
        match self {
            Self::Fence => {
                "    st.global.u32 [%d3], %r4;\n    fence.sc.sys;\n    st.relaxed.sys.global.u32 [%d1], %r4;"
            }
            Self::Release => {
                "    st.global.u32 [%d3], %r4;\n    st.release.sys.global.u32 [%d1], %r4;"
            }
            Self::InBand => "    st.relaxed.sys.global.u32 [%d1], %r4;",
            Self::Unordered => {
                "    st.global.u32 [%d3], %r4;\n    st.relaxed.sys.global.u32 [%d1], %r4;"
            }
        }
    }
}

/// **How a barrier probe's blocks arrive and wait**.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BarrierForm {
    /// `fence.acq_rel.gpu`, a relaxed `atom.add`, relaxed polls, the fence again (cooperative groups' grid sync).
    Fence,
    /// `red.release.gpu.add`, then `ld.acquire.gpu` polls, no fence.
    ReleaseAcquire,
}

impl BarrierForm {
    const ALL: [Self; 2] = [Self::Fence, Self::ReleaseAcquire];

    fn name(self) -> &'static str {
        match self {
            Self::Fence => "fence",
            Self::ReleaseAcquire => "release_acquire",
        }
    }

    fn lines(self) -> [&'static str; 3] {
        match self {
            Self::Fence => [
                "    fence.acq_rel.gpu;\n    atom.relaxed.gpu.global.add.u32 %r8, [%d0], 1;",
                "    ld.relaxed.gpu.global.u32 %r10, [%d0];",
                "    fence.acq_rel.gpu;",
            ],
            Self::ReleaseAcquire => [
                "    red.release.gpu.global.add.u32 [%d0], 1;",
                "    ld.acquire.gpu.global.u32 %r10, [%d0];",
                "",
            ],
        }
    }
}

fn module(card: &Arc<Card>) -> Arc<LoadedModule> {
    let mut text = HEADER.to_owned();
    for form in FlagForm::ALL {
        text += &FLAG_PROBE
            .replace("@NAME@", form.name())
            .replace("@SEND@", form.send());
    }
    for form in BarrierForm::ALL {
        let [arrive, poll, acquire] = form.lines();
        text += &BARRIER_PROBE
            .replace("@NAME@", form.name())
            .replace("@ARRIVE@", arrive)
            .replace("@POLL@", poll)
            .replace("@ACQUIRE@", acquire);
    }
    text += LAUNCH_PROBES;
    card.load_ptx(&text.replace("FIRST", &(WARM_ROUNDS + 1).to_string()))
        .expect("the probes build")
}

fn cards(least: usize) -> Option<Vec<Arc<Card>>> {
    let ordinals = super::tests::cards_or_skip(least)?;
    let driver = Driver::load().expect("libcuda loads");
    Some(
        ordinals[..least]
            .iter()
            .map(|&o| driver.open(o).expect("the card opens"))
            .collect(),
    )
}

/// One flag ping-pong of `rounds` over the two cards (or rank 0 alone where `alone`): rank 0 stores its round into rank
/// 1's payload word, fences at system scope and raises rank 1's flag word, then polls its own flag word until rank 1
/// raises it back the same way; each rank checks the payload beside a flag it saw. Answers both ranks' records.
fn ping_pong(
    form: FlagForm,
    cards: &[Arc<Card>],
    modules: &[Arc<LoadedModule>],
    boxes: &[DeviceBuffer],
    outs: &[DeviceBuffer],
    alone: bool,
    budget: u64,
) -> Vec<Record> {
    for buffer in boxes.iter().chain(outs) {
        buffer.fill(0).expect("zeroed");
    }
    // a fill of card memory may return before it lands: a card's zeroing landing after the peer's first flag would erase
    // it and strand both ranks at round 1, so both cards finish their fills before either probe starts
    for card in cards {
        card.synchronize().expect("the fills land");
    }
    let ranks = if alone { 1 } else { 2 };
    std::thread::scope(|scope| {
        let handles: Vec<_> = (0..ranks)
            .map(|rank| {
                let (card, module) = (&cards[rank], &modules[rank]);
                let (own, peer) = (boxes[rank].address(), boxes[1 - rank].address());
                // the in-band form's payload is its flag word
                let payload = if form == FlagForm::InBand {
                    0
                } else {
                    PAYLOAD_AT
                };
                let out = &outs[rank];
                scope.spawn(move || {
                    let stream = card
                        .create_stream(StreamKind::blocking())
                        .expect("a stream");
                    module
                        .function(&format!("flag_probe_{}", form.name()))
                        .expect("the flag probe")
                        .launch(
                            [1, 1, 1],
                            [32, 1, 1],
                            0,
                            &[
                                Arg::U64(own),
                                Arg::U64(peer),
                                Arg::U64(own + payload),
                                Arg::U64(peer + payload),
                                Arg::U32(ROUNDS),
                                Arg::U32(rank as u32),
                                Arg::Ptr(out),
                                Arg::U64(budget),
                            ],
                            Some(&stream),
                        )
                        .expect("the launch");
                    stream.synchronize().expect("the probe ends");
                })
            })
            .collect();
        for handle in handles {
            handle.join().expect("the rank's thread");
        }
    });
    outs[..ranks].iter().map(Record::read).collect()
}

/// **A one-way flag between two cards inside running kernels**: rank 0 and rank 1 ping-pong 10,064 rounds over peer
/// stores (`fence.sc.sys` between the payload and the flag) and polls of their own memory (`ld.volatile`); a round is
/// two one-way flags, in each [`FlagForm`]. Printed: the one-way latency (half a round), best of five; every payload
/// beside a flag must be that round's (but the unordered form's, counted). The negative control (rank 0 with no peer
/// running) must give up.
#[test]
#[ignore = "needs two cards with peer access (TENTA_NVIDIA_TP_CARDS): a diagnostic, run by hand"]
fn a_one_way_flag_between_two_cards() {
    let Some(cards) = cards(2) else {
        return;
    };
    cards[0].enable_peer_access(&cards[1]).expect("peer access");
    cards[1].enable_peer_access(&cards[0]).expect("peer access");
    let modules: Vec<_> = cards.iter().map(module).collect();
    let boxes: Vec<DeviceBuffer> = cards.iter().map(|c| c.alloc(256).expect("a box")).collect();
    let outs: Vec<DeviceBuffer> = cards
        .iter()
        .map(|c| c.alloc(64).expect("a record"))
        .collect();
    for form in FlagForm::ALL {
        let control = ping_pong(
            form,
            &cards,
            &modules,
            &boxes,
            &outs,
            true,
            CONTROL_BUDGET_NS,
        );
        assert_eq!(
            control[0].gave_up_at,
            Some(1),
            "the negative control: rank 0 with no peer must give up at its first round ({form:?})"
        );
        println!(
            "sync-probe flag form={} control: rank 0 alone gave up at round 1",
            form.name()
        );
        let mut best = f64::MAX;
        for _ in 0..RUNS {
            let records = ping_pong(form, &cards, &modules, &boxes, &outs, false, BUDGET_NS);
            // a positive run whose wait gave up is printed, not hidden, and the form must still have run whole
            if records.iter().any(|r| r.gave_up_at.is_some()) {
                println!("sync-probe flag form={} gave up: {records:?}", form.name());
                continue;
            }
            let (round, cycles) = records[0].round();
            assert_eq!(records[1].gave_up_at, None, "rank 1 ran its rounds");
            let mismatches: Vec<u32> = records.iter().map(|r| r.mismatches).collect();
            if form != FlagForm::Unordered {
                assert_eq!(
                    mismatches,
                    [0, 0],
                    "{form:?}: every payload beside a flag is its round's"
                );
            }
            println!(
                "sync-probe flag form={} round_us={round:.3} one_way_us={:.3} cycles_a_round={cycles:.0} \
                 mismatches={mismatches:?}",
                form.name(),
                round / 2.0
            );
            best = best.min(round / 2.0);
        }
        assert!(
            best < f64::MAX,
            "{form:?}: no run of the ping-pong ran whole"
        );
        println!(
            "sync-probe flag form={} one_way_us_best={best:.3}",
            form.name()
        );
    }
}

/// **A barrier over every block of one cooperative grid, against a dependent launch**: 64 blocks up to the card's
/// resident maximum of one warp each arrive at a device-scope counter (`fence.acq_rel.gpu`, a relaxed add, a poll, the
/// fence again) round after round; printed: a barrier's time, best of five. The negative control (one arrival more than
/// the grid's blocks) must give up; each in two forms ([`BarrierForm`]). Then the distance between the starts of
/// dependent launches of a kernel of 1, 64 and 256 one-warp blocks (block 0 stamps; the next starts once every block
/// ended): 10,064 on one stream behind a 50 ms spin (so the host queues ahead), and the same as nodes of one graph.
#[test]
#[ignore = "needs one card (the first of TENTA_NVIDIA_TP_CARDS): a diagnostic, run by hand"]
fn a_grid_barrier_against_a_dependent_launch() {
    let Some(cards) = cards(1) else {
        return;
    };
    let card = &cards[0];
    let module = module(card);
    let stream = card
        .create_stream(StreamKind::blocking())
        .expect("a stream");
    let counter = card.alloc(256).expect("a counter");
    let out = card.alloc(64).expect("a record");
    let run = |form: BarrierForm, blocks: u32, extra: u32, budget: u64| -> Record {
        let barrier = module
            .function(&format!("barrier_probe_{}", form.name()))
            .expect("the barrier probe");
        counter.fill(0).expect("zeroed");
        out.fill(0).expect("zeroed");
        barrier
            .launch_cooperative(
                [blocks, 1, 1],
                [32, 1, 1],
                &[
                    Arg::Ptr(&counter),
                    Arg::U32(ROUNDS),
                    Arg::U32(extra),
                    Arg::Ptr(&out),
                    Arg::U64(budget),
                ],
                &stream,
            )
            .unwrap_or_else(|e| panic!("a cooperative launch of {blocks} blocks: {e:?}"));
        stream.synchronize().expect("the probe ends");
        Record::read(&out)
    };
    let sms = card.info().multiprocessors;
    for form in BarrierForm::ALL {
        let control = run(form, 64, 1, CONTROL_BUDGET_NS);
        assert_eq!(
            control.gave_up_at,
            Some(1),
            "the negative control: a barrier waiting for one block more than the grid must give up ({form:?})"
        );
        println!(
            "sync-probe barrier form={} control: 64 blocks waiting for 65 gave up at round 1",
            form.name()
        );
        // a one-warp block: sm_86 keeps at most 16 blocks a multiprocessor
        for blocks in [64, sms, 128, 256, 4 * sms, 16 * sms] {
            let mut best = (f64::MAX, 0.0);
            for _ in 0..RUNS {
                let (us, cycles) = run(form, blocks, 0, BUDGET_NS).round();
                if us < best.0 {
                    best = (us, cycles);
                }
            }
            println!(
                "sync-probe barrier form={} blocks={blocks} barrier_us_best={:.3} cycles={:.0}",
                form.name(),
                best.0,
                best.1
            );
        }
    }

    let stamp = module.function("stamp").expect("the stamp");
    let spin = module.function("spin").expect("the spin");
    let stamps = card.alloc(ROUNDS as usize * 8).expect("the stamps");
    let distance = || -> f64 {
        let mut bytes = vec![0u8; ROUNDS as usize * 8];
        stamps.read(&mut bytes).expect("the stamps read");
        let at =
            |i: usize| u64::from_le_bytes(bytes[8 * i..8 * i + 8].try_into().expect("8 bytes"));
        let (first, last) = (at(WARM_ROUNDS as usize), at(ROUNDS as usize - 1));
        assert!(last > first && first > 0, "every stamp ran");
        (last - first) as f64 / 1e3 / f64::from(TIMED_ROUNDS - 1)
    };
    for blocks in [1_u32, 64, 256] {
        let mut best = (f64::MAX, 0.0);
        for _ in 0..RUNS {
            stamps.fill(0).expect("zeroed");
            spin.launch(
                [1, 1, 1],
                [32, 1, 1],
                0,
                &[Arg::U64(50_000_000)],
                Some(&stream),
            )
            .expect("the spin");
            let queued = Instant::now();
            for at in 0..ROUNDS {
                stamp
                    .launch(
                        [blocks, 1, 1],
                        [32, 1, 1],
                        0,
                        &[Arg::Ptr(&stamps), Arg::U32(at)],
                        Some(&stream),
                    )
                    .expect("a stamp");
            }
            let host = queued.elapsed().as_secs_f64() * 1e6 / f64::from(ROUNDS);
            stream.synchronize().expect("the stamps end");
            let us = distance();
            if us < best.0 {
                best = (us, host);
            }
        }
        println!(
            "sync-probe launch stream blocks={blocks} launch_us_best={:.3} host_queue_us={:.3}",
            best.0, best.1
        );
        let capture = stream
            .begin_capture()
            .expect("the capture begins")
            .expect("the capture gate is free");
        for at in 0..ROUNDS {
            stamp
                .launch(
                    [blocks, 1, 1],
                    [32, 1, 1],
                    0,
                    &[Arg::Ptr(&stamps), Arg::U32(at)],
                    Some(&stream),
                )
                .expect("a captured stamp");
        }
        let graph = capture
            .end()
            .expect("the capture ends")
            .instantiate()
            .expect("the graph instantiates");
        let mut best = f64::MAX;
        for _ in 0..RUNS {
            stamps.fill(0).expect("zeroed");
            graph.launch(&stream).expect("the graph");
            stream.synchronize().expect("the graph ends");
            best = best.min(distance());
        }
        println!("sync-probe launch graph blocks={blocks} node_us_best={best:.3}");
    }
}
