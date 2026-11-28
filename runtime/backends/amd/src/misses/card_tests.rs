// =============================================================================
// File: card_tests.rs
// Description: The host side of the tiered experts on the R9700 (TF-P02-138 F3d, gaps G8 and G9): a kernel reads registered user pages and writes into them, bytes checked; the card's read and write rates over user pages, one card and both at once; the mailbox round trip of a real Flash-Next-shaped expert — the card writes the turn, the queue waits in a barrier-AND while the CPU computes it with tenta-w4a8, the card reads the result back — bit-equal to the reference, and its latency at 1/2/4/8 rows; the miss workers' read rate idle and while the cards are busy.
// Example: cargo test --release -p tenta-backend-amd --lib misses::card_tests -- --ignored --nocapture --test-threads=1
// =============================================================================

//! Every test here opens `/dev/kfd` and is `#[ignore]`d: a card runs one GPU process at a time, so
//! they run only inside a measurement window. The figures they print are diagnostic, not gate
//! results; the bit checks are assertions.

use super::homes::{HomesLayout, HostHomes};
use super::mailbox::{MailboxGeometry, MissMailbox, MissRequest, STATUS_OK};
use super::workers::{MailboxPages, MissWorkers, UnitHomes};
use crate::discovery::Device;
use crate::kernels::chunk::{COPY_QUAD_BYTES, COPY_QUADS_PER_WORKGROUP};
use crate::kernels::program::{Dispatch, Program};
use crate::kernels::qwen::DispatchRunner;
use crate::memory::{MemoryBuffer, MemoryKind};
use crate::submit::NativeContext;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tenta_w4a8::{ExpertShape, pack_plane, plane_bytes, unit_bytes};

/// A splitmix64 stream: inputs are a function of their seed alone.
struct Stir(u64);

impl Stir {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn bytes(&mut self, length: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(length + 8);
        while out.len() < length {
            out.extend_from_slice(&self.next().to_le_bytes());
        }
        out.truncate(length);
        out
    }
}

/// One `CopyFlat` of `bytes` (a whole number of quads) from `source` to `destination`.
fn copy(destination: u64, source: u64, bytes: usize, barrier: bool) -> Dispatch {
    assert!(bytes.is_multiple_of(COPY_QUAD_BYTES));
    let quads = bytes / COPY_QUAD_BYTES;
    Dispatch {
        program: Program::CopyFlat,
        barrier,
        workgroups: quads.div_ceil(COPY_QUADS_PER_WORKGROUP) as u32,
        arguments: vec![(0, destination), (8, source), (16, quads as u64)],
    }
}

/// The best of `passes` timed submissions of `plan`, in seconds.
fn best(runner: &mut DispatchRunner, plan: &[Dispatch], passes: usize) -> f64 {
    runner.submit(plan).expect("a warm-up submission");
    (0..passes)
        .map(|_| runner.submit(plan).expect("a submission").as_secs_f64())
        .fold(f64::INFINITY, f64::min)
}

/// **A kernel reads registered user pages and writes into them** (gap G9): 64 MiB of host pages
/// with a pattern, copied by `CopyFlat` into card memory and from there into coherent user pages,
/// every byte checked on the host; then the rates, over 1 GiB, of the card reading cached and
/// uncached user pages, writing user pages, and card memory to card memory beside them.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn a_kernel_reads_and_writes_registered_user_pages() {
    let mut runner = DispatchRunner::open_unprobed().expect("the card opens");
    let length = 64 << 20;
    let pattern = Stir(0x5eed).bytes(length);
    let (mut source, locked) =
        MemoryBuffer::allocate_user_pages(runner.context(), length as u64, MemoryKind::UserPages)
            .expect("user pages");
    source.write(0, &pattern).expect("the pattern");
    let device = runner.allocate_device(length as u64).expect("card memory");
    let (written, _) = MemoryBuffer::allocate_user_pages(
        runner.context(),
        length as u64,
        MemoryKind::UserPagesCoherent,
    )
    .expect("coherent user pages");
    runner
        .submit(&[
            copy(device.va(), source.va(), length, true),
            copy(written.va(), device.va(), length, true),
        ])
        .expect("the copies");
    let mut back = vec![0u8; length];
    written
        .shared_pages()
        .expect("shared")
        .read(0, &mut back)
        .expect("read back");
    assert!(
        back == pattern,
        "the bytes the card wrote into user pages are not the pattern"
    );
    println!(
        "user pages: 64 MiB read by the card and written back, every byte equal (locked: {locked:?})"
    );

    let big = 1usize << 30;
    let (host_cached, _) =
        MemoryBuffer::allocate_user_pages(runner.context(), big as u64, MemoryKind::UserPages)
            .expect("1 GiB of user pages");
    let (host_uncached, _) = MemoryBuffer::allocate_user_pages(
        runner.context(),
        big as u64,
        MemoryKind::UserPagesCoherent,
    )
    .expect("1 GiB of coherent user pages");
    let card_a = runner.allocate_device(big as u64).expect("card memory");
    let card_b = runner.allocate_device(big as u64).expect("card memory");
    let rate = |seconds: f64| big as f64 / seconds / 1e9;
    let cases = [
        (
            "card reads user pages (cached)",
            copy(card_a.va(), host_cached.va(), big, true),
        ),
        (
            "card reads user pages (uncached)",
            copy(card_a.va(), host_uncached.va(), big, true),
        ),
        (
            "card writes user pages (cached)",
            copy(host_cached.va(), card_a.va(), big, true),
        ),
        (
            "card writes user pages (uncached)",
            copy(host_uncached.va(), card_a.va(), big, true),
        ),
        (
            "card memory to card memory",
            copy(card_b.va(), card_a.va(), big, true),
        ),
    ];
    for (name, plan) in cases {
        let seconds = best(&mut runner, std::slice::from_ref(&plan), 5);
        println!(
            "{name}: 1 GiB in {:.2} ms, {:.1} GB/s",
            seconds * 1e3,
            rate(seconds)
        );
    }
}

/// **Both cards read their own user pages at once** (ADR-0068 §4.3's contention case): each card
/// copies 1 GiB out of its own registered pages into its memory, the two submissions started
/// together; the rate of each alone and of both together.
#[test]
#[ignore = "opens /dev/kfd: both R9700s, under the cards' locks"]
fn both_cards_read_user_pages_at_once() {
    let big = 1usize << 30;
    // A runner is not `Send`: each card's thread opens its own and the phases meet at a barrier
    // (card 0 alone, card 1 alone, then both at once, three times).
    let barrier = std::sync::Barrier::new(2);
    let run = |device: Device, me: usize| {
        let mut runner =
            DispatchRunner::open_unprobed_on(NativeContext::open(device).expect("the card opens"))
                .expect("a runner");
        let (pages, _) =
            MemoryBuffer::allocate_user_pages(runner.context(), big as u64, MemoryKind::UserPages)
                .expect("user pages");
        let card = runner.allocate_device(big as u64).expect("card memory");
        let plan = vec![copy(card.va(), pages.va(), big, true)];
        runner.submit(&plan).expect("a warm-up");
        let mut alone = 0.0;
        for phase in 0..2 {
            barrier.wait();
            if phase == me {
                alone = big as f64 / best(&mut runner, &plan, 5) / 1e9;
            }
            barrier.wait();
        }
        let mut together = Vec::new();
        for _ in 0..3 {
            barrier.wait();
            let started = Instant::now();
            runner.submit(&plan).expect("a submission");
            together.push(big as f64 / started.elapsed().as_secs_f64() / 1e9);
        }
        (alone, together)
    };
    let (first, second) = std::thread::scope(|scope| {
        let a = scope.spawn(|| run(Device::First, 0));
        let b = scope.spawn(|| run(Device::Second, 1));
        (a.join().expect("card 0"), b.join().expect("card 1"))
    });
    println!(
        "alone: card 0 {:.1} GB/s, card 1 {:.1} GB/s",
        first.0, second.0
    );
    for (a, b) in first.1.iter().zip(&second.1) {
        println!(
            "together: card 0 {a:.1} GB/s, card 1 {b:.1} GB/s, sum {:.1} GB/s",
            a + b
        );
    }
}

/// A Flash-Next-shaped expert's canonical planes and its unit bytes.
struct Unit {
    gate_up: (Vec<u8>, Vec<u8>),
    down: (Vec<u8>, Vec<u8>),
    bytes: Vec<u8>,
}

fn unit(shape: ExpertShape, seed: u64) -> Unit {
    let mut stir = Stir(seed);
    let mut plane = |rows: usize, columns: usize| -> (Vec<u8>, Vec<u8>) {
        let codes = (0..rows * columns)
            .map(|_| (stir.next() % 16) as u8)
            .collect();
        let scales = (0..rows * columns / 32)
            .map(|_| 120 + (stir.next() % 12) as u8)
            .collect();
        (codes, scales)
    };
    let gate_up = plane(2 * shape.intermediate, shape.hidden);
    let down = plane(shape.hidden, shape.intermediate);
    let gate_up_bytes = plane_bytes(2 * shape.intermediate, shape.hidden).expect("a plane");
    let down_bytes = plane_bytes(shape.hidden, shape.intermediate).expect("a plane");
    let mut bytes = vec![0u8; unit_bytes(shape.hidden, shape.intermediate).expect("a unit")];
    pack_plane(
        &gate_up.0,
        &gate_up.1,
        2 * shape.intermediate,
        shape.hidden,
        &mut bytes[..gate_up_bytes],
    )
    .expect("packed");
    pack_plane(
        &down.0,
        &down.1,
        shape.hidden,
        shape.intermediate,
        &mut bytes[gate_up_bytes..gate_up_bytes + down_bytes],
    )
    .expect("packed");
    Unit {
        gate_up,
        down,
        bytes,
    }
}

/// One turn's bytes as the card writes them: the activation rows, the request records, the header.
fn turn_bytes(
    g: MailboxGeometry,
    turn: usize,
    requests: &[MissRequest],
    rows: &[(Vec<i8>, Vec<f32>)],
) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let mut activations = Vec::with_capacity(rows.len() * g.activation_row_bytes());
    for (codes, scales) in rows {
        activations.extend(codes.iter().map(|c| *c as u8));
        for scale in scales {
            activations.extend_from_slice(&scale.to_le_bytes());
        }
    }
    let mut records = Vec::with_capacity(requests.len() * 32);
    for request in requests {
        records.extend_from_slice(&request.encode());
    }
    let mut header = vec![0u8; 64];
    header[..4].copy_from_slice(&(turn as u32).to_le_bytes());
    header[4..8].copy_from_slice(&(requests.len() as u32).to_le_bytes());
    (activations, records, header)
}

/// **The round trip on the card**: for each turn of one submission the card copies the turn's
/// activation rows, requests and header (staged in its own memory) into the mailbox, the queue turns
/// to the host, and after the barrier the card copies the result rows and the status back into its
/// memory.
struct RoundTrip {
    runner: DispatchRunner,
    mailbox: Arc<MissMailbox>,
    homes: Arc<HostHomes>,
    units: Vec<((usize, usize), Unit)>,
    workers: MissWorkers,
}

fn activation(stir: &mut Stir, hidden: usize) -> (Vec<i8>, Vec<f32>) {
    let values: Vec<f32> = (0..hidden)
        .map(|_| (stir.next() >> 40) as f32 / (1u64 << 24) as f32 * 4.0 - 2.0)
        .collect();
    tenta_reference::w4a8::q8b32(&values)
}

impl RoundTrip {
    fn open(device: Device, geometry: MailboxGeometry, units: usize) -> Self {
        let shape = ExpertShape::FLASH_NEXT;
        let runner =
            DispatchRunner::open_unprobed_on(NativeContext::open(device).expect("the card opens"))
                .expect("a runner");
        let mailbox =
            Arc::new(MissMailbox::allocate(runner.context(), geometry).expect("a mailbox"));
        let layout = HomesLayout {
            layers: 48,
            experts: 512,
            shape,
            rank: 0,
            ranks: 1,
        };
        let homed: Vec<(usize, usize)> = (0..units).map(|i| (i % 48, (i * 37) % 512)).collect();
        let mut homes = HostHomes::allocate(runner.context(), layout, &homed).expect("homes");
        let mut made = Vec::new();
        for (slot, at) in homed.iter().enumerate() {
            let unit = unit(shape, 1000 + slot as u64);
            homes.write_unit(slot, &unit.bytes).expect("a unit");
            made.push((*at, unit));
        }
        let homes = Arc::new(homes);
        let cores = super::cores::MissCores::for_this_machine(2).expect("cores");
        let rank = match device {
            Device::First => 0,
            Device::Second => 1,
        };
        let workers = MissWorkers::start(
            Arc::clone(&mailbox) as Arc<dyn MailboxPages>,
            Arc::clone(&homes) as Arc<dyn UnitHomes>,
            cores.group(rank),
        )
        .expect("workers");
        println!(
            "card {rank}: miss cores {:?} (leader pinned: {}), homes {} units, {} MiB, locked {:?}",
            workers.cores(),
            workers.pinned(),
            homes.slots(),
            homes.registered_bytes() >> 20,
            homes.locked()
        );
        Self {
            runner,
            mailbox,
            homes,
            units: made,
            workers,
        }
    }

    /// Runs one submission of `turns`, each with `requests` (activation rows `rows` for every
    /// turn), with or without the turns to the host; the card-side result rows of every turn.
    fn run(
        &mut self,
        requests: &[Vec<MissRequest>],
        rows: &[Vec<(Vec<i8>, Vec<f32>)>],
        turn: bool,
    ) -> (Duration, Vec<Vec<f32>>, Vec<u32>, u64) {
        let g = self.mailbox.geometry();
        let turns = requests.len();
        let stage_turn = g.activation_row_bytes() * g.rows + g.requests * 32 + 64;
        let mut staged = self
            .runner
            .allocate_device((stage_turn * turns) as u64)
            .expect("staging");
        let result_bytes = g.rows * g.result_row_bytes() + 64;
        let out = self
            .runner
            .allocate_device((result_bytes * turns) as u64)
            .expect("outputs");
        let base = self.mailbox.va();
        let mut plan = Vec::new();
        for t in 0..turns {
            let (activations, records, header) = turn_bytes(g, t, &requests[t], &rows[t]);
            let at = t * stage_turn;
            staged.write(at, &activations).expect("staged rows");
            staged
                .write(at + g.activation_row_bytes() * g.rows, &records)
                .expect("staged requests");
            staged
                .write(
                    at + g.activation_row_bytes() * g.rows + g.requests * 32,
                    &header,
                )
                .expect("staged header");
            plan.push(copy(
                base + g.activation_row(0) as u64,
                staged.va() + at as u64,
                activations.len(),
                true,
            ));
            plan.push(copy(
                base + g.requests_at() as u64,
                staged.va() + (at + g.activation_row_bytes() * g.rows) as u64,
                records.len().max(32),
                false,
            ));
            plan.push(copy(
                base + g.header() as u64,
                staged.va() + (at + g.activation_row_bytes() * g.rows + g.requests * 32) as u64,
                64,
                false,
            ));
            if turn {
                self.runner
                    .turn_to_host_after(
                        plan.len() - 1,
                        base + g.posted(t) as u64,
                        base + g.done(t) as u64,
                    )
                    .expect("a turn");
            }
            let used: usize = requests[t]
                .iter()
                .map(|r| (r.result_row + r.rows) as usize)
                .max()
                .unwrap_or(1);
            plan.push(copy(
                out.va() + (t * result_bytes) as u64,
                base + g.result_row(0) as u64,
                used * g.result_row_bytes(),
                true,
            ));
            plan.push(copy(
                out.va() + (t * result_bytes + g.rows * g.result_row_bytes()) as u64,
                base + g.status() as u64,
                64,
                false,
            ));
        }
        if turn {
            self.workers.begin_step(turns).expect("armed");
        }
        let took = self.runner.submit(&plan).expect("the submission");
        let mut statuses = Vec::new();
        let mut answer_ns = 0;
        if turn {
            let report = self
                .workers
                .finish_step(Duration::from_secs(30))
                .expect("a report");
            assert!(report.ok(), "{report:?}");
            answer_ns = report.answer_ns;
        }
        let mut results = Vec::new();
        for (t, turn_requests) in requests.iter().enumerate() {
            let mut status = [0u8; 8];
            out.read(
                t * result_bytes + g.rows * g.result_row_bytes(),
                &mut status,
            )
            .expect("status");
            statuses.push(u32::from_le_bytes([
                status[4], status[5], status[6], status[7],
            ]));
            for request in turn_requests {
                for row in 0..request.rows as usize {
                    let values = out
                        .read_f32(
                            t * result_bytes
                                + (request.result_row as usize + row) * g.result_row_bytes(),
                            g.hidden,
                        )
                        .expect("a result row");
                    results.push(values);
                }
            }
        }
        (took, results, statuses, answer_ns)
    }

    fn reference(&self, request: &MissRequest, row: &(Vec<i8>, Vec<f32>)) -> Vec<f32> {
        let unit = &self
            .units
            .iter()
            .find(|(at, _)| *at == (request.layer as usize, request.expert as usize))
            .expect("homed")
            .1;
        tenta_reference::w4a8::expert(
            (&unit.gate_up.0, &unit.gate_up.1),
            (&unit.down.0, &unit.down.1),
            ExpertShape::FLASH_NEXT.intermediate,
            &row.0,
            &row.1,
        )
    }
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

/// **A real expert round-trips through the mailbox, bit-equal to the reference** (gap G8): the card
/// writes each turn's activation rows, requests and header into the mailbox, the queue waits in a
/// barrier-AND while the CPU computes the experts with `tenta-w4a8`, and the card copies the
/// results back into its own memory; every row read back from the card equals
/// `tenta_reference::w4a8::expert` of its row, bit for bit, at 1, 2, 4 and 8 rows and with two
/// requests a turn. Then the latency of one synchronous miss: the submission with its turns
/// against the same submission without them, per turn, at 1/2/4/8 rows.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn a_real_expert_round_trips_through_the_mailbox_bit_equal() {
    let geometry = MailboxGeometry::flash_next(16, 2, 16);
    let mut trip = RoundTrip::open(Device::First, geometry, 64);
    let mut stir = Stir(42);
    let homed: Vec<(usize, usize)> = trip.units.iter().map(|(at, _)| *at).collect();
    let at = |i: usize| homed[i];
    let mut requests = Vec::new();
    let mut rows = Vec::new();
    for (t, n) in [1u32, 2, 4, 8].into_iter().enumerate() {
        let (a, b) = (at(2 * t), at(2 * t + 1));
        requests.push(vec![
            MissRequest {
                layer: a.0 as u32,
                expert: a.1 as u32,
                rows: n,
                activation_row: 0,
                result_row: 0,
            },
            MissRequest {
                layer: b.0 as u32,
                expert: b.1 as u32,
                rows: n,
                activation_row: 8,
                result_row: 8,
            },
        ]);
        rows.push(
            (0..16)
                .map(|_| activation(&mut stir, 2560))
                .collect::<Vec<_>>(),
        );
    }
    let (_, results, statuses, _) = trip.run(&requests, &rows, true);
    assert!(statuses.iter().all(|s| *s == STATUS_OK), "{statuses:?}");
    let mut index = 0;
    for (t, turn) in requests.iter().enumerate() {
        for request in turn {
            for row in 0..request.rows as usize {
                let expected =
                    trip.reference(request, &rows[t][request.activation_row as usize + row]);
                assert_eq!(
                    bits(&results[index]),
                    bits(&expected),
                    "turn {t} {request:?} row {row}"
                );
                index += 1;
            }
        }
    }
    println!("round trip: {index} rows read back from the card, every bit the reference's");

    // Latency: 16 turns of one request each, distinct cold units, against the same plan untimed by turns.
    println!("| rows | submission with 16 turns | without | per turn | answer (CPU) per turn |");
    println!("|---:|---:|---:|---:|---:|");
    for n in [1u32, 2, 4, 8] {
        let mut with = f64::INFINITY;
        let mut without = f64::INFINITY;
        let mut answer = f64::INFINITY;
        for pass in 0..6 {
            let requests: Vec<Vec<MissRequest>> = (0..16)
                .map(|t| {
                    let u = at((pass * 16 + t) % homed.len());
                    vec![MissRequest {
                        layer: u.0 as u32,
                        expert: u.1 as u32,
                        rows: n,
                        activation_row: 0,
                        result_row: 0,
                    }]
                })
                .collect();
            let rows: Vec<Vec<_>> = (0..16)
                .map(|_| (0..n).map(|_| activation(&mut stir, 2560)).collect())
                .collect();
            let (took, _, _, answer_ns) = trip.run(&requests, &rows, true);
            let (plain, _, _, _) = trip.run(&requests, &rows, false);
            with = with.min(took.as_secs_f64());
            without = without.min(plain.as_secs_f64());
            answer = answer.min(answer_ns as f64 / 16.0);
        }
        println!(
            "| {n} | {:.1} us | {:.1} us | {:.1} us | {:.1} us |",
            with * 1e6,
            without * 1e6,
            (with - without) / 16.0 * 1e6,
            answer / 1e3
        );
    }
    assert!(trip.homes.slots() == 64);
}

/// One turn played from the host on real mailbox pages (the card's words, written by the host):
/// what the CPU's side costs with no card in the loop.
fn host_turn(mailbox: &MissMailbox, requests: &[MissRequest], rows: &[(Vec<i8>, Vec<f32>)]) {
    use std::sync::atomic::Ordering;
    let g = mailbox.geometry();
    let view = mailbox.shared().expect("a view");
    for (row, (codes, scales)) in rows.iter().enumerate() {
        let at = g.activation_row(row);
        let bytes: Vec<u8> = codes.iter().map(|c| *c as u8).collect();
        view.write(at, &bytes).expect("codes");
        view.write_f32s(at + g.hidden, scales).expect("scales");
    }
    for (index, request) in requests.iter().enumerate() {
        view.write(g.requests_at() + index * 32, &request.encode())
            .expect("a request");
    }
    view.store_u32(g.header(), 0, Ordering::Relaxed)
        .expect("turn");
    view.store_u32(g.header() + 4, requests.len() as u32, Ordering::Relaxed)
        .expect("count");
    view.store_u64(g.posted(0) + 8, 0, Ordering::Release)
        .expect("posted");
    while view
        .load_u64(g.done(0) + 8, Ordering::Acquire)
        .expect("done")
        != 0
    {
        std::hint::spin_loop();
    }
}

/// **The miss workers' read rate, idle and beside busy cards** (ADR-0068 §15's host budget): one
/// turn of eight requests of one row each, every unit distinct and cold (128 units, 334 MB, past
/// the L3), answered by card 0's group (seven cores of CCD 0) — with both cards idle, with both
/// copying card memory to card memory (a decode's MoE phase), and with both pulling 1 GiB runs of
/// their own user pages (the prefill ring's contention, ADR-0068 §7). Also one unit at 1/2/4/8 rows
/// and the cost of admitting a unit's planes (`Expert::from_unit`) cold.
#[test]
#[ignore = "opens /dev/kfd: both R9700s, under the cards' locks"]
fn the_miss_workers_read_rate_idle_and_beside_busy_cards() {
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    let geometry = MailboxGeometry::flash_next(1, 8, 8);
    let trip = RoundTrip::open(Device::First, geometry, 128);
    let homed: Vec<(usize, usize)> = trip.units.iter().map(|(at, _)| *at).collect();
    let mut stir = Stir(7);
    let unit_bytes = unit_bytes(2560, 640).expect("a unit") as f64;
    let next = std::cell::Cell::new(0usize);
    let measure = |label: &str, trip: &RoundTrip, stir: &mut Stir| {
        let mut rates = Vec::new();
        for _ in 0..12 {
            let requests: Vec<MissRequest> = (0..8)
                .map(|i| {
                    let u = homed[next.get() % homed.len()];
                    next.set(next.get() + 1);
                    MissRequest {
                        layer: u.0 as u32,
                        expert: u.1 as u32,
                        rows: 1,
                        activation_row: 0,
                        result_row: i,
                    }
                })
                .collect();
            let rows = vec![activation(stir, 2560)];
            trip.workers.begin_step(1).expect("armed");
            host_turn(&trip.mailbox, &requests, &rows);
            let report = trip
                .workers
                .finish_step(Duration::from_secs(10))
                .expect("a report");
            assert!(report.ok(), "{report:?}");
            rates.push(8.0 * unit_bytes / report.answer_ns as f64);
        }
        rates.sort_by(f64::total_cmp);
        println!(
            "{label}: eight cold units a turn, median {:.1} GB/s (min {:.1}, max {:.1})",
            rates[rates.len() / 2],
            rates[0],
            rates[rates.len() - 1]
        );
    };
    measure("cards idle", &trip, &mut stir);

    // One unit at 1/2/4/8 rows, idle: the CPU's side of one synchronous miss.
    println!("| rows | answer of one cold unit (CPU) |");
    println!("|---:|---:|");
    for n in [1u32, 2, 4, 8] {
        let mut times = Vec::new();
        for _ in 0..16 {
            let u = homed[next.get() % homed.len()];
            next.set(next.get() + 1);
            let request = MissRequest {
                layer: u.0 as u32,
                expert: u.1 as u32,
                rows: n,
                activation_row: 0,
                result_row: 0,
            };
            let rows: Vec<_> = (0..n).map(|_| activation(&mut stir, 2560)).collect();
            trip.workers.begin_step(1).expect("armed");
            host_turn(&trip.mailbox, &[request], &rows);
            times.push(
                trip.workers
                    .finish_step(Duration::from_secs(10))
                    .expect("report")
                    .answer_ns,
            );
        }
        times.sort_unstable();
        println!("| {n} | {:.1} us (median of 16) |", times[8] as f64 / 1e3);
    }
    let mut admit = Vec::new();
    for _ in 0..16 {
        let u = homed[next.get() % homed.len()];
        next.set(next.get() + 1);
        let bytes = trip.homes.unit(u.0, u.1).expect("homed");
        let started = Instant::now();
        let expert =
            tenta_w4a8::Expert::from_unit(bytes, ExpertShape::FLASH_NEXT).expect("admitted");
        admit.push(started.elapsed().as_nanos());
        std::hint::black_box(expert);
    }
    admit.sort_unstable();
    println!(
        "admitting a cold unit's planes (Expert::from_unit, one thread): {:.1} us median",
        admit[8] as f64 / 1e3
    );

    // A plain one-thread read of cold units: the host's memory rate as one core sees it, beside
    // the workers' figure, so a slowdown can be told apart from scheduling.
    let probe = |label: &str| {
        let mut rates = Vec::new();
        for _ in 0..8 {
            let u = homed[next.get() % homed.len()];
            next.set(next.get() + 1);
            let bytes = trip.homes.unit(u.0, u.1).expect("homed");
            let started = Instant::now();
            let sum = bytes.as_chunks::<8>().0.iter().fold(0u64, |sum, word| {
                sum.wrapping_add(u64::from_le_bytes(*word))
            });
            std::hint::black_box(sum);
            rates.push(bytes.len() as f64 / started.elapsed().as_nanos() as f64);
        }
        rates.sort_by(f64::total_cmp);
        println!(
            "{label}: one core reading a cold unit, median {:.1} GB/s",
            rates[4]
        );
    };
    probe("cards idle");

    // Both cards busy, each in its own thread (a runner is not `Send`): the threads asleep with a
    // runner open, then copying card memory to card memory, then pulling their own user pages;
    // the copying phases once unpinned and once with each card's thread pinned to its CCD's kept
    // core (0 and 8 on the 7950X).
    for (label, work, pin) in [
        ("both cards open and asleep", 0u8, false),
        ("both cards copying card memory", 1, false),
        (
            "both cards copying card memory, host threads on the kept cores",
            1,
            true,
        ),
        ("both cards pulling their user pages", 2, false),
        (
            "both cards pulling their user pages, host threads on the kept cores",
            2,
            true,
        ),
    ] {
        let stop = AtomicBool::new(false);
        let ready = AtomicU64::new(0);
        let submitted = AtomicU64::new(0);
        std::thread::scope(|scope| {
            for (index, device) in [Device::First, Device::Second].into_iter().enumerate() {
                let (stop, ready, submitted) = (&stop, &ready, &submitted);
                scope.spawn(move || {
                    if pin {
                        super::workers::pin_to_cpu(index * 8);
                    }
                    let mut runner = DispatchRunner::open_unprobed_on(
                        NativeContext::open(device).expect("the card opens"),
                    )
                    .expect("a runner");
                    let big = 1usize << 30;
                    let card_a = runner.allocate_device(big as u64).expect("card memory");
                    let source = if work == 2 {
                        MemoryBuffer::allocate_user_pages(
                            runner.context(),
                            big as u64,
                            MemoryKind::UserPages,
                        )
                        .expect("user pages")
                        .0
                    } else {
                        runner.allocate_device(big as u64).expect("card memory")
                    };
                    let plan = vec![copy(card_a.va(), source.va(), big, true)];
                    runner.submit(&plan).expect("a warm-up");
                    ready.fetch_add(1, Ordering::Release);
                    while !stop.load(Ordering::Acquire) {
                        if work == 0 {
                            std::thread::sleep(Duration::from_millis(5));
                        } else {
                            runner.submit(&plan).expect("busy");
                            submitted.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                });
            }
            while ready.load(Ordering::Acquire) < 2 {
                std::thread::sleep(Duration::from_millis(10));
            }
            std::thread::sleep(Duration::from_millis(50));
            let started = Instant::now();
            let before = submitted.load(Ordering::Relaxed);
            measure(label, &trip, &mut stir);
            probe(label);
            let copies = submitted.load(Ordering::Relaxed) - before;
            println!(
                "{label}: {copies} copies of 1 GiB in {:.0} ms beside it",
                started.elapsed().as_secs_f64() * 1e3
            );
            stop.store(true, Ordering::Release);
        });
    }
}

/// The `/proc/vmstat` counters that name page migration and huge-page work, for telling a stall
/// of the host's pages apart from a bandwidth limit.
fn vmstat() -> Vec<(String, u64)> {
    let text = std::fs::read_to_string("/proc/vmstat").unwrap_or_default();
    text.lines()
        .filter_map(|line| line.split_once(' '))
        .filter(|(name, _)| {
            [
                "pgmigrate_success",
                "compact_stall",
                "compact_migrate_scanned",
                "thp_collapse_alloc",
                "thp_fault_alloc",
                "thp_split_pmd",
                "numa_pages_migrated",
            ]
            .contains(name)
        })
        .map(|(name, value)| (name.to_owned(), value.trim().parse().unwrap_or(0)))
        .collect()
}

fn vmstat_moved(before: &[(String, u64)], after: &[(String, u64)]) -> String {
    before
        .iter()
        .zip(after)
        .filter(|((_, a), (_, b))| a != b)
        .map(|((name, a), (_, b))| format!("{name} +{}", b - a))
        .collect::<Vec<_>>()
        .join(", ")
}

/// **The miss workers beside cards pulling host pages, diagnosed** (window 2 found the group's rate
/// falling from 57 to 3 GB/s while both cards pulled their own user pages, though one core's plain
/// read only fell from 55 to 34 GB/s): the cards' user pages allocated and settled two seconds
/// before the homes exist, then the group's rate and a one-core group's rate, each with the page
/// migration and huge-page counters it moved.
#[test]
#[ignore = "opens /dev/kfd: both R9700s, under the cards' locks"]
fn the_miss_workers_beside_cards_pulling_host_pages() {
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    let go = AtomicBool::new(false);
    let stop = AtomicBool::new(false);
    let ready = AtomicU64::new(0);
    let submitted = AtomicU64::new(0);
    std::thread::scope(|scope| {
        for (index, device) in [Device::First, Device::Second].into_iter().enumerate() {
            let (go, stop, ready, submitted) = (&go, &stop, &ready, &submitted);
            scope.spawn(move || {
                super::workers::pin_to_cpu(index * 8);
                let mut runner = DispatchRunner::open_unprobed_on(
                    NativeContext::open(device).expect("the card opens"),
                )
                .expect("a runner");
                let big = 1usize << 30;
                let card = runner.allocate_device(big as u64).expect("card memory");
                let (pages, _) = MemoryBuffer::allocate_user_pages(
                    runner.context(),
                    big as u64,
                    MemoryKind::UserPages,
                )
                .expect("user pages");
                let plan = vec![copy(card.va(), pages.va(), big, true)];
                runner.submit(&plan).expect("a warm-up");
                ready.fetch_add(1, Ordering::Release);
                while !go.load(Ordering::Acquire) {
                    std::thread::sleep(Duration::from_millis(5));
                }
                while !stop.load(Ordering::Acquire) {
                    runner.submit(&plan).expect("busy");
                    submitted.fetch_add(1, Ordering::Relaxed);
                }
            });
        }
        while ready.load(Ordering::Acquire) < 2 {
            std::thread::sleep(Duration::from_millis(10));
        }
        std::thread::sleep(Duration::from_secs(2));
        let geometry = MailboxGeometry::flash_next(1, 8, 8);
        let trip = RoundTrip::open(Device::First, geometry, 128);
        let homed: Vec<(usize, usize)> = trip.units.iter().map(|(at, _)| *at).collect();
        let solo_mailbox =
            Arc::new(MissMailbox::allocate(trip.runner.context(), geometry).expect("a mailbox"));
        let solo = MissWorkers::start(
            Arc::clone(&solo_mailbox) as Arc<dyn MailboxPages>,
            Arc::clone(&trip.homes) as Arc<dyn UnitHomes>,
            &[1],
        )
        .expect("one-core workers");
        std::thread::sleep(Duration::from_secs(2));
        let mut stir = Stir(11);
        let unit = unit_bytes(2560, 640).expect("a unit") as f64;
        let mut next = 0usize;
        let mut rate = |workers: &MissWorkers, mailbox: &MissMailbox, stir: &mut Stir| {
            let mut rates = Vec::new();
            for _ in 0..12 {
                let requests: Vec<MissRequest> = (0..8u32)
                    .map(|i| {
                        let u = homed[next % homed.len()];
                        next += 1;
                        MissRequest {
                            layer: u.0 as u32,
                            expert: u.1 as u32,
                            rows: 1,
                            activation_row: 0,
                            result_row: i,
                        }
                    })
                    .collect();
                let rows = vec![activation(stir, 2560)];
                workers.begin_step(1).expect("armed");
                host_turn(mailbox, &requests, &rows);
                let report = workers
                    .finish_step(Duration::from_secs(30))
                    .expect("a report");
                assert!(report.ok(), "{report:?}");
                rates.push(8.0 * unit / report.answer_ns as f64);
            }
            rates.sort_by(f64::total_cmp);
            (rates[6], rates[0], rates[11])
        };
        for (label, busy) in [
            ("idle", false),
            ("both cards pulling their user pages", true),
        ] {
            go.store(busy, Ordering::Release);
            std::thread::sleep(Duration::from_millis(500));
            let before = vmstat();
            let copies = submitted.load(Ordering::Relaxed);
            let started = Instant::now();
            let group = rate(&trip.workers, &trip.mailbox, &mut stir);
            let middle = vmstat();
            let one = rate(&solo, &solo_mailbox, &mut stir);
            let after = vmstat();
            println!(
                "{label}: the group of {} cores {:.1} GB/s (min {:.1}, max {:.1}); vmstat {}",
                trip.workers.cores().len(),
                group.0,
                group.1,
                group.2,
                vmstat_moved(&before, &middle)
            );
            println!(
                "{label}: one core {:.1} GB/s (min {:.1}, max {:.1}); vmstat {}; {} copies in {:.0} ms",
                one.0,
                one.1,
                one.2,
                vmstat_moved(&middle, &after),
                submitted.load(Ordering::Relaxed) - copies,
                started.elapsed().as_secs_f64() * 1e3
            );
        }
        stop.store(true, Ordering::Release);
        go.store(true, Ordering::Release);
    });
}
