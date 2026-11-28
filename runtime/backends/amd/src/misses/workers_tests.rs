// =============================================================================
// File: workers_tests.rs
// Description: The miss mailbox protocol against a fake card (ADR-0068 §6.1-§6.2, gap G8): a host thread plays the card's side word for word (the header, the requests, the activation rows, the posted signal; then the wait on the done signal and the read of the status and results), and every answer is held bit for bit to the independent reference expert; the hostile turns each answer their status and still lower the done signal.
// Example: cargo test -p tenta-backend-amd --lib misses::workers -- --nocapture
// =============================================================================

use super::homes::HomesLayout;
use super::mailbox::{
    MailboxGeometry, MissRequest, STATUS_ABANDONED, STATUS_BAD_HEADER, STATUS_BAD_REQUEST,
    STATUS_NOT_HOMED, STATUS_OK,
};
use super::workers::{MailboxPages, MissWorkers, UnitHomes};
use crate::memory::SharedPages;
use std::io;
use std::sync::Arc;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};
use tenta_w4a8::{ExpertShape, pack_plane, plane_bytes, unit_bytes};

/// A mailbox in host memory: the same layout and words a card's pages hold.
struct HostMailbox {
    words: Vec<AtomicU64>,
    geometry: MailboxGeometry,
}

impl HostMailbox {
    fn new(geometry: MailboxGeometry) -> Arc<Self> {
        let words = (0..geometry.bytes() / 8)
            .map(|_| AtomicU64::new(0))
            .collect();
        let mailbox = Arc::new(Self { words, geometry });
        let view = mailbox.view().expect("a view");
        for turn in 0..geometry.turns {
            for signal in [geometry.posted(turn), geometry.done(turn)] {
                view.store_u64(signal, 1, Ordering::Relaxed).expect("kind");
            }
        }
        mailbox
    }
}

impl MailboxPages for HostMailbox {
    fn geometry(&self) -> MailboxGeometry {
        self.geometry
    }
    fn view(&self) -> io::Result<SharedPages<'_>> {
        Ok(SharedPages::over_words(&self.words))
    }
}

/// Homes in host memory: canonical planes packed into units, with the canonical bytes kept for the
/// reference.
struct VecHomes {
    layout: HomesLayout,
    units: Vec<((usize, usize), Vec<u8>, Canonical)>,
}

#[derive(Clone)]
struct Canonical {
    gate_up: (Vec<u8>, Vec<u8>),
    down: (Vec<u8>, Vec<u8>),
}

impl UnitHomes for VecHomes {
    fn layout(&self) -> HomesLayout {
        self.layout
    }
    fn unit(&self, layer: usize, expert: usize) -> Option<&[u8]> {
        self.units
            .iter()
            .find(|(at, _, _)| *at == (layer, expert))
            .map(|(_, bytes, _)| bytes.as_slice())
    }
}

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
}

fn canonical_plane(stir: &mut Stir, rows: usize, columns: usize) -> (Vec<u8>, Vec<u8>) {
    let codes = (0..rows * columns)
        .map(|_| (stir.next() % 16) as u8)
        .collect();
    // Scales around one, so the outputs stay finite and varied.
    let scales = (0..rows * columns / 32)
        .map(|_| 120 + (stir.next() % 12) as u8)
        .collect();
    (codes, scales)
}

fn homes(shape: ExpertShape, rank: usize, ranks: usize, units: &[(usize, usize)]) -> Arc<VecHomes> {
    let layout = HomesLayout {
        layers: 4,
        experts: 16,
        shape,
        rank,
        ranks,
    };
    let unit = unit_bytes(shape.hidden, shape.intermediate).expect("a unit");
    let gate_up_bytes = plane_bytes(2 * shape.intermediate, shape.hidden).expect("a plane");
    let down_bytes = plane_bytes(shape.hidden, shape.intermediate).expect("a plane");
    let units = units
        .iter()
        .map(|&(layer, expert)| {
            let mut stir = Stir((layer * 1000 + expert) as u64);
            let gate_up = canonical_plane(&mut stir, 2 * shape.intermediate, shape.hidden);
            let down = canonical_plane(&mut stir, shape.hidden, shape.intermediate);
            let mut bytes = vec![0u8; unit];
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
            ((layer, expert), bytes, Canonical { gate_up, down })
        })
        .collect();
    Arc::new(VecHomes { layout, units })
}

/// One activation row as the card writes it: `Q8B32` codes and scales of a random row.
fn activation(stir: &mut Stir, hidden: usize) -> (Vec<i8>, Vec<f32>) {
    let values: Vec<f32> = (0..hidden)
        .map(|_| (stir.next() >> 40) as f32 / (1u64 << 24) as f32 * 4.0 - 2.0)
        .collect();
    tenta_reference::w4a8::q8b32(&values)
}

/// **The card's side of one turn**, word for word: the rows, the requests, the header, then the
/// posted signal released (the barrier's release at system scope); then the wait on the done
/// signal (the barrier-AND's acquire) and the read of the status and the result rows.
fn card_turn(
    view: &SharedPages<'_>,
    g: MailboxGeometry,
    turn: usize,
    header_turn: u32,
    requests: &[MissRequest],
    rows: &[(Vec<i8>, Vec<f32>)],
) -> (u32, Vec<Vec<f32>>) {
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
    view.store_u32(g.header(), header_turn, Ordering::Relaxed)
        .expect("turn");
    view.store_u32(g.header() + 4, requests.len() as u32, Ordering::Relaxed)
        .expect("count");
    view.store_u64(g.posted(turn) + 8, 0, Ordering::Release)
        .expect("posted");
    let started = Instant::now();
    while view
        .load_u64(g.done(turn) + 8, Ordering::Acquire)
        .expect("done")
        != 0
    {
        assert!(
            started.elapsed() < Duration::from_secs(60),
            "turn {turn} never answered"
        );
        std::hint::spin_loop();
    }
    assert_eq!(
        view.load_u32(g.status(), Ordering::Acquire)
            .expect("status turn"),
        turn as u32
    );
    let status = view
        .load_u32(g.status() + 4, Ordering::Acquire)
        .expect("status");
    let used = requests
        .iter()
        .map(|r| (r.result_row + r.rows) as usize)
        .max()
        .unwrap_or(0);
    let results = (0..used)
        .map(|row| {
            let mut out = vec![0f32; g.hidden];
            view.read_f32s(g.result_row(row), &mut out)
                .expect("a result row");
            out
        })
        .collect();
    (status, results)
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

/// **Every answer is the reference expert's, bit for bit**, alone and split over the group, for one
/// to eight rows a request and several requests a turn: the fake card writes each turn, the workers
/// answer it, and each result row equals `tenta_reference::w4a8::expert` of its own activation row
/// (ADR-0002's independent definition). Then a second step on the same workers, to show the turns
/// re-arm.
///
/// **Mutation.** Gather a split's columns at the wrong offset, quantize the intermediate from the
/// wrong row, or write a request's rows from the wrong result row: the bits differ.
#[test]
fn a_turn_answers_the_reference_expert_bit_for_bit() {
    let shape = ExpertShape {
        hidden: 256,
        intermediate: 96,
    };
    let units = [(0, 1), (1, 3), (3, 15), (2, 5)];
    let homes = homes(shape, 1, 2, &units);
    let geometry = MailboxGeometry {
        turns: 3,
        requests: 4,
        rows: 16,
        hidden: shape.hidden,
    };
    for cores in [Vec::new(), vec![0, 1, 2, 3]] {
        let mailbox = HostMailbox::new(geometry);
        let workers = MissWorkers::start(
            Arc::clone(&mailbox) as Arc<dyn MailboxPages>,
            Arc::clone(&homes) as Arc<dyn UnitHomes>,
            &cores,
        )
        .expect("workers");
        let view = mailbox.view().expect("a view");
        let mut stir = Stir(77);
        for step in 0..2 {
            workers.begin_step(geometry.turns).expect("armed");
            for turn in 0..geometry.turns {
                let rows: Vec<_> = (0..12)
                    .map(|_| activation(&mut stir, shape.hidden))
                    .collect();
                let (a, b) = (units[turn % 4], units[(turn + 1 + step) % 4]);
                let requests = [
                    MissRequest {
                        layer: a.0 as u32,
                        expert: a.1 as u32,
                        rows: 1 + turn as u32,
                        activation_row: 0,
                        result_row: 0,
                    },
                    MissRequest {
                        layer: b.0 as u32,
                        expert: b.1 as u32,
                        rows: 8,
                        activation_row: 4,
                        result_row: 4,
                    },
                ];
                let (status, results) =
                    card_turn(&view, geometry, turn, turn as u32, &requests, &rows);
                assert_eq!(status, STATUS_OK, "step {step} turn {turn}");
                for request in &requests {
                    let canonical = &homes
                        .units
                        .iter()
                        .find(|(at, _, _)| *at == (request.layer as usize, request.expert as usize))
                        .expect("homed")
                        .2;
                    for row in 0..request.rows as usize {
                        let (codes, scales) = &rows[request.activation_row as usize + row];
                        let expected = tenta_reference::w4a8::expert(
                            (&canonical.gate_up.0, &canonical.gate_up.1),
                            (&canonical.down.0, &canonical.down.1),
                            shape.intermediate,
                            codes,
                            scales,
                        );
                        assert_eq!(
                            bits(&results[request.result_row as usize + row]),
                            bits(&expected),
                            "cores {cores:?} step {step} turn {turn} request {request:?} row {row}"
                        );
                    }
                }
            }
            let report = workers
                .finish_step(Duration::from_secs(30))
                .expect("a report");
            assert!(report.ok(), "{report:?}");
            assert_eq!(report.turns, 3);
            assert_eq!(report.requests, 6);
        }
    }
}

/// **A whole Flash-Next expert at one, four and eight rows** over the machine's miss cores, held to
/// the reference: the shape the served model computes.
#[test]
fn a_flash_next_expert_answers_the_reference_on_the_miss_cores() {
    let shape = ExpertShape::FLASH_NEXT;
    let homes = homes(shape, 0, 2, &[(2, 6)]);
    let geometry = MailboxGeometry::flash_next(1, 1, 8);
    let cores = crate::misses::cores::MissCores::for_this_machine(1).expect("cores");
    let mailbox = HostMailbox::new(geometry);
    let workers = MissWorkers::start(
        Arc::clone(&mailbox) as Arc<dyn MailboxPages>,
        Arc::clone(&homes) as Arc<dyn UnitHomes>,
        cores.group(0),
    )
    .expect("workers");
    let view = mailbox.view().expect("a view");
    let canonical = homes.units[0].2.clone();
    let mut stir = Stir(5);
    for rows in [1u32, 4, 8] {
        workers.begin_step(1).expect("armed");
        let activations: Vec<_> = (0..rows)
            .map(|_| activation(&mut stir, shape.hidden))
            .collect();
        let request = MissRequest {
            layer: 2,
            expert: 6,
            rows,
            activation_row: 0,
            result_row: 0,
        };
        let (status, results) = card_turn(&view, geometry, 0, 0, &[request], &activations);
        assert_eq!(status, STATUS_OK);
        for (row, (codes, scales)) in activations.iter().enumerate() {
            let expected = tenta_reference::w4a8::expert(
                (&canonical.gate_up.0, &canonical.gate_up.1),
                (&canonical.down.0, &canonical.down.1),
                shape.intermediate,
                codes,
                scales,
            );
            assert_eq!(
                bits(&results[row]),
                bits(&expected),
                "rows {rows} row {row}"
            );
        }
        assert!(
            workers
                .finish_step(Duration::from_secs(30))
                .expect("report")
                .ok()
        );
    }
}

/// **A hostile turn answers its status and still lowers its done signal**, and the next turn of the
/// same step is answered as usual: a header naming another turn, too many requests, a nonzero
/// reserved word, overlapping results, an expert the rank does not own, one it does not home, a
/// layer past the model.
///
/// **Mutation.** Return early without lowering the done signal, or compute before admitting every
/// request: the fake card waits forever or reads a result for a refused turn.
#[test]
fn a_hostile_turn_is_refused_and_the_card_still_moves_on() {
    let shape = ExpertShape {
        hidden: 64,
        intermediate: 32,
    };
    let homes = homes(shape, 0, 2, &[(0, 0), (1, 2)]);
    let geometry = MailboxGeometry {
        turns: 9,
        requests: 2,
        rows: 4,
        hidden: shape.hidden,
    };
    let mailbox = HostMailbox::new(geometry);
    let workers = MissWorkers::start(
        Arc::clone(&mailbox) as Arc<dyn MailboxPages>,
        Arc::clone(&homes) as Arc<dyn UnitHomes>,
        &[],
    )
    .expect("workers");
    let view = mailbox.view().expect("a view");
    let mut stir = Stir(9);
    let rows: Vec<_> = (0..4)
        .map(|_| activation(&mut stir, shape.hidden))
        .collect();
    let r = |layer, expert, rows, result_row| MissRequest {
        layer,
        expert,
        rows,
        activation_row: 0,
        result_row,
    };
    workers.begin_step(geometry.turns).expect("armed");
    let cases: [(u32, Vec<MissRequest>, u32); 9] = [
        (7, vec![r(0, 0, 1, 0)], STATUS_BAD_HEADER),
        (
            1,
            vec![r(0, 0, 1, 0), r(1, 2, 1, 1), r(1, 2, 1, 2)],
            STATUS_BAD_HEADER,
        ),
        (2, vec![r(0, 0, 2, 0), r(1, 2, 2, 1)], STATUS_BAD_REQUEST),
        (3, vec![r(0, 1, 1, 0)], STATUS_BAD_REQUEST),
        (4, vec![r(0, 2, 1, 0)], STATUS_NOT_HOMED),
        (5, vec![r(4, 0, 1, 0)], STATUS_BAD_REQUEST),
        (6, vec![r(0, 0, 0, 0)], STATUS_BAD_REQUEST),
        (7, vec![r(0, 0, 4, 0)], STATUS_OK),
        (8, vec![], STATUS_OK),
    ];
    for (turn, (header, requests, expected)) in cases.iter().enumerate() {
        let (status, _) = card_turn(&view, geometry, turn, *header, requests, &rows);
        assert_eq!(status, *expected, "turn {turn}");
    }
    // A nonzero reserved word, written by hand past the codec, on a step of its own.
    let report = workers
        .finish_step(Duration::from_secs(10))
        .expect("a report");
    assert_eq!((report.failed_turn, report.status), (0, STATUS_BAD_HEADER));
    assert_eq!(report.turns, 9);
    workers.begin_step(1).expect("armed");
    let mut record = r(0, 0, 1, 0).encode();
    record[28] = 1;
    view.write(geometry.requests_at(), &record)
        .expect("a record");
    view.store_u32(geometry.header(), 0, Ordering::Relaxed)
        .expect("turn");
    view.store_u32(geometry.header() + 4, 1, Ordering::Relaxed)
        .expect("count");
    view.store_u64(geometry.posted(0) + 8, 0, Ordering::Release)
        .expect("posted");
    let report = workers
        .finish_step(Duration::from_secs(10))
        .expect("a report");
    assert_eq!(report.status, STATUS_BAD_REQUEST);
    assert_eq!(
        view.load_u64(geometry.done(0) + 8, Ordering::Acquire)
            .expect("done"),
        0
    );
}

/// **A step the card never posts is cancelled**: every done signal falls, the report says abandoned,
/// and the workers take the next step.
#[test]
fn a_cancelled_step_lowers_every_done_signal() {
    let shape = ExpertShape {
        hidden: 64,
        intermediate: 32,
    };
    let homes = homes(shape, 0, 1, &[(0, 0)]);
    let geometry = MailboxGeometry {
        turns: 4,
        requests: 1,
        rows: 1,
        hidden: shape.hidden,
    };
    let mailbox = HostMailbox::new(geometry);
    let workers = MissWorkers::start(
        Arc::clone(&mailbox) as Arc<dyn MailboxPages>,
        Arc::clone(&homes) as Arc<dyn UnitHomes>,
        &[],
    )
    .expect("workers");
    let view = mailbox.view().expect("a view");
    workers.begin_step(4).expect("armed");
    assert!(workers.begin_step(4).is_err(), "a step already in flight");
    assert!(
        workers.finish_step(Duration::from_millis(20)).is_err(),
        "nothing posted"
    );
    let report = workers
        .cancel_step(Duration::from_secs(10))
        .expect("a report");
    assert_eq!(report.status, STATUS_ABANDONED);
    assert_eq!(report.turns, 0);
    for turn in 0..4 {
        assert_eq!(
            view.load_u64(geometry.done(turn) + 8, Ordering::Acquire)
                .expect("done"),
            0
        );
    }
    workers.begin_step(1).expect("the next step");
    let mut stir = Stir(3);
    let rows = vec![activation(&mut stir, shape.hidden)];
    let request = MissRequest {
        layer: 0,
        expert: 0,
        rows: 1,
        activation_row: 0,
        result_row: 0,
    };
    let (status, _) = card_turn(&view, geometry, 0, 0, &[request], &rows);
    assert_eq!(status, STATUS_OK);
    assert!(
        workers
            .finish_step(Duration::from_secs(10))
            .expect("report")
            .ok()
    );
}
