// =============================================================================
// File: ring_records_device_tests.rs
// Description: A drafter's rings as records of the one byte budget (the memory plan's S4b): the published DFlash 2 and DSpine drafters fed the same captured rows with rings backed at their load and with rings mapped from a budget when a seat takes one hold the same bits in every seat's ring; a ring the budget cannot give leaves its seat without a context and takes nothing; a ring given back stays mapped and is reused, and given back to the budget only when asked.
// Example: cargo test --release -p tenta-backend-amd --features amd --lib ring_records_device -- --ignored --nocapture --test-threads=1
// =============================================================================

//! **What the ring records promise** (`kernels::ring_cache`): under the one byte budget a drafter's
//! ring is one record (every layer's keys and values and a tail block, in whole granules) mapped when
//! a seat's first append takes it, every kernel reading it through the same block table at the same
//! offsets from a layer's base as a ring backed at the load. So a seat's context, the keys and values
//! its ring holds, is the same bits in both housings, through slides of its window (both drafters'
//! windows slide here). A take the budget cannot back is answered with nothing taken: the seat
//! proposes nothing, never a fence.
//!
//! **Inputs**: the published drafters in the drafter cache of the card machine; the captured rows are
//! random (the claim is equality of two housings over the same rows).

use std::path::Path;

use super::dflash::{AppendRun, DFlashDrafter};
use super::drafter::Drafter;
use super::dspine::DSpineDrafter;
use super::qwen::DispatchRunner;
use super::ring_cache::RingMode;
use crate::memory::{MemoryBuffer, MemoryKind, PoolLedger};

fn dflash2_file() -> &'static str {
    tenta_test_models::path("drafter-cache/incoai-qwen3.8-27b-dflash2-fp8")
}
fn dspine_file() -> &'static str {
    tenta_test_models::path("drafter-cache/tencent-qwen3.8-27b-dspine-b16")
}
/// The 27B's prompt pass.
const PASS: usize = 2048;
const GRANULE: u64 = crate::kernels::chunk::DEVICE_ALLOCATION_GRANULE_BYTES;
/// Seat 0 appends past both drafters' windows (4,608 and 12,288 positions), so both slide; seat 1
/// appends a prompt, a verify run and one token.
const PASSES: [(usize, usize); 13] = [
    (0, 2048),
    (1, 16),
    (0, 2048),
    (1, 2048),
    (0, 2048),
    (0, 512),
    (0, 2048),
    (0, 2048),
    (0, 2048),
    (0, 2048),
    (0, 16),
    (1, 1),
    (0, 1),
];

fn words(count: usize, mut seed: u32) -> Vec<u32> {
    (0..count)
        .map(|_| {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed
        })
        .collect()
}

/// `count` finite values in about [-4, 4), as a residual's rows are.
fn residual_rows(count: usize, seed: u32) -> Vec<u8> {
    words(count, seed)
        .into_iter()
        .flat_map(|word| ((word >> 8) as f32 / (1 << 21) as f32 - 4.0).to_le_bytes())
        .collect()
}

fn ledger(bytes: u64) -> PoolLedger {
    PoolLedger::alone(bytes, GRANULE)
}

fn mapped(ledger: &PoolLedger) -> u64 {
    ledger.own_mapped()
}

/// **Appends `count` captured rows of one pass to `seat`**, when its context is known (a seat whose
/// take found no ring is forgotten and appends nothing until its sequence starts again). Answers
/// whether the run was appended.
fn append(
    runner: &mut DispatchRunner,
    drafter: &mut Drafter,
    captured: &mut [MemoryBuffer],
    (seat, count): (usize, usize),
    seed: u32,
) -> bool {
    let Some(first) = drafter.held(seat) else {
        return false;
    };
    let d = drafter.model_dim();
    let layers: Vec<usize> = drafter
        .target_layers()
        .iter()
        .map(|layer| *layer as usize)
        .collect();
    for (index, rows) in captured.iter_mut().enumerate() {
        rows.write(0, &residual_rows(count * d, seed ^ index as u32))
            .expect("captured rows");
    }
    let mut plan = Vec::new();
    for (index, layer) in layers.iter().enumerate() {
        plan.extend(
            drafter
                .stash_plan(*layer, captured[index].va(), count)
                .expect("a capture"),
        );
    }
    let run = AppendRun {
        seat,
        first,
        row: 0,
        length: count,
    };
    let mut tail = drafter.stashed_capture_plan(count).expect("a projection");
    tail.extend(drafter.append_plan(count, &[run]).expect("an append"));
    drafter.fold_plan(&mut tail);
    plan.extend(tail);
    runner.submit(&plan).expect("the pass runs");
    drafter.settle_appended(&[run]);
    drafter.has_ring(seat)
}

fn captured(runner: &DispatchRunner, drafter: &Drafter) -> Vec<MemoryBuffer> {
    (0..drafter.target_layers().len())
        .map(|_| {
            MemoryBuffer::allocate(
                runner.context(),
                (PASS * drafter.model_dim() * 4) as u64,
                MemoryKind::DeviceData,
            )
            .expect("a layer's rows")
        })
        .collect()
}

/// **Both housings of one drafter**: every seat's ring the same bits after [`PASSES`]; then, under a
/// budget of one ring, a second seat's take is refused with nothing taken, a ring given back stays
/// mapped and is reused, and the spare ring goes back to the budget only when asked.
fn rings_are_records(name: &str, mut make: impl FnMut(&DispatchRunner, RingMode) -> Drafter) {
    let mut runner = DispatchRunner::open().expect("a card");
    let mut seats = Vec::new();
    for mode in [RingMode::Buffers, RingMode::Records] {
        let mut drafter = make(&runner, mode);
        drafter.unhouse();
        drafter.house(runner.context(), None).expect("housed");
        let budget = ledger(64 * 1024 * GRANULE);
        if mode == RingMode::Records {
            drafter
                .draw_rings_on(Some(budget.clone()))
                .expect("drawn on the budget");
            assert_eq!(mapped(&budget), 0, "{name}: no ring mapped before a take");
        }
        drafter.reset();
        let mut rows = captured(&runner, &drafter);
        for (pass, &run) in PASSES.iter().enumerate() {
            assert!(
                append(
                    &mut runner,
                    &mut drafter,
                    &mut rows,
                    run,
                    0x2545_f491 ^ pass as u32
                ),
                "{name} {mode:?}: pass {pass} appended"
            );
        }
        let stride = drafter.ring_cache().stride();
        if mode == RingMode::Records {
            assert_eq!(mapped(&budget), 2 * stride, "{name}: two rings mapped");
            assert_eq!(stride % GRANULE, 0, "{name}: a record is whole granules");
        }
        let held: Vec<Option<usize>> = (0..2).map(|seat| drafter.held(seat)).collect();
        let bytes: Vec<Vec<u8>> = (0..2)
            .map(|seat| drafter.seat_ring_bytes(seat).expect("a ring read back"))
            .collect();
        seats.push((held, bytes, stride));
    }
    let (backed, records) = (&seats[0], &seats[1]);
    let differing: usize = (0..2)
        .map(|seat| {
            backed.1[seat]
                .iter()
                .zip(&records.1[seat])
                .filter(|(a, b)| a != b)
                .count()
        })
        .sum();
    println!(
        "ring-records {name}: ring bytes {} a seat, held {:?}, record stride {} (a ring's own {}), differing={differing}",
        backed.1[0].len(),
        backed.0,
        records.2,
        backed.2
    );
    assert_eq!(backed.0, records.0, "{name}: the positions held");
    assert_eq!(
        backed.0[0],
        Some(7 * 2048 + 512 + 16 + 1),
        "{name}: every pass appended"
    );
    assert_eq!(
        differing, 0,
        "{name}: a ring byte differs between the housings"
    );

    // **A budget of one ring**: the second seat finds no room and takes nothing
    let mut drafter = make(&runner, RingMode::Records);
    drafter.unhouse();
    drafter.house(runner.context(), None).expect("housed");
    let stride = drafter.ring_cache().stride();
    let budget = ledger(stride + stride / 2 / GRANULE * GRANULE);
    drafter
        .draw_rings_on(Some(budget.clone()))
        .expect("drawn on the budget");
    drafter.reset();
    let mut rows = captured(&runner, &drafter);
    assert!(append(&mut runner, &mut drafter, &mut rows, (0, 16), 1));
    assert_eq!(mapped(&budget), stride, "{name}: one ring mapped");
    assert!(
        !append(&mut runner, &mut drafter, &mut rows, (1, 16), 2),
        "{name}: no room for a second ring"
    );
    assert_eq!(drafter.held(1), None, "{name}: the seat drafts nothing");
    assert_eq!(
        drafter.ring_cache().no_room(),
        1,
        "{name}: the refusal is counted"
    );
    assert_eq!(
        mapped(&budget),
        stride,
        "{name}: nothing taken by the refusal"
    );
    // seat 0's sequence ends: its ring goes back to the pool and stays mapped
    drafter.truncate(0, 0);
    assert_eq!(
        mapped(&budget),
        stride,
        "{name}: a ring given back stays mapped"
    );
    drafter.truncate(1, 0);
    assert!(
        append(&mut runner, &mut drafter, &mut rows, (1, 16), 3),
        "{name}: the spare ring is reused"
    );
    assert_eq!(mapped(&budget), stride, "{name}: reused, not mapped again");
    drafter.truncate(1, 0);
    runner.wait_behind().expect("the card waited");
    assert_eq!(
        drafter.give_back_spare_rings().expect("given back"),
        1,
        "{name}: one spare ring"
    );
    assert_eq!(
        mapped(&budget),
        0,
        "{name}: the spare ring's bytes are the budget's again"
    );
    println!(
        "ring-records {name}: one-ring budget refused the second seat, reused the spare, gave it back"
    );
}

/// **The DFlash 2 drafter's rings hold the same bits as records of the one byte budget** (the memory
/// plan's S4b), and a ring the budget cannot give takes nothing.
///
/// **Mutation caught:** a record without its tail, a slide copying at the ring's own stride, a take that
/// does not prefer a mapped free ring, or a refused take that keeps the ring.
#[test]
#[ignore = "opens /dev/kfd and reads the published DFlash 2 drafter from the card machine"]
fn a_dflash_drafters_rings_are_records_of_the_one_budget() {
    let config = std::fs::read(Path::new(dflash2_file()).join("config.json")).expect("config");
    let weights =
        std::fs::read(Path::new(dflash2_file()).join("model.safetensors")).expect("weights");
    let image = tenta_serving::dflash::DFlashImage::convert_published(&config, &weights, 16)
        .expect("converted");
    drop(weights);
    rings_are_records("dflash2", |runner, mode| {
        let (card, tables) =
            DFlashDrafter::upload(runner.context(), &image.shape, &image.bytes).expect("uploaded");
        Drafter::DFlash(
            DFlashDrafter::with_rings(
                runner.context(),
                image.shape.clone(),
                card,
                tables,
                (2, PASS, 2),
                mode,
            )
            .expect("resident"),
        )
    });
}

/// **The DSpine drafter's rings hold the same bits as records of the one byte budget** (the memory
/// plan's S4b), and a ring the budget cannot give takes nothing.
///
/// **Mutation caught:** as the DFlash test's.
#[test]
#[ignore = "opens /dev/kfd and reads the published DSpine drafter from the card machine"]
fn a_dspine_drafters_rings_are_records_of_the_one_budget() {
    let config = std::fs::read(Path::new(dspine_file()).join("config.json")).expect("config");
    let weights =
        std::fs::read(Path::new(dspine_file()).join("model.safetensors")).expect("weights");
    let image = tenta_serving::dspine::DSpineImage::convert(
        &config,
        &weights,
        tenta_execution_artifact::DSpineEncoding::Q8_0,
        16,
    )
    .expect("converted");
    drop(weights);
    rings_are_records("dspine", |runner, mode| {
        Drafter::DSpine(
            DSpineDrafter::new_with_rings(
                runner.context(),
                image.shape.clone(),
                &image.bytes,
                (2, PASS, 2),
                mode,
            )
            .expect("resident"),
        )
    });
}
