// =============================================================================
// File: rewinding_store_card_tests.rs
// Description: A host key/value store, and a disk tier below it, under a pool whose seats rewind, on card 0 (ADR-0069 amendment of 2026-11-25): OLMoE's idle seat spilled to the store (and sunk to the tier), reused at a base inside a block below the card and stepped below what it holds, every row the bits of a pool that spilled nothing.
// Example: cargo test --release -p tenta-backend-amd --features amd --lib plugin::rewinding_store_card_tests -- --ignored --nocapture --test-threads=1
// =============================================================================

//! **What the test holds** (decision 10 of the amendment: a cut and a fill move bytes and map
//! blocks; no kernel, order or split changes): a request served across a spilled block and reused
//! on its seat at a base inside it has the rows of the same request on a pool that spilled
//! nothing.
//!
//! **The script** (three seats of OLMoE-1B-7B, the mixed engine's attention-only schedule, one
//! card): seat 1 writes a prompt, decodes and goes idle with its blocks (its promise released, as
//! a warm seat waits for a reuse); seats 2 and 3 write theirs. Then seat 1 is reused three times,
//! each below what it holds:
//!
//! 1. **cut by the host inside a block and stepped from there** (`truncate_seat` to a position
//!    that is no block boundary, then steps from it): the block the cut ends inside fills back
//!    before the pass (`StepWrite::InFlight`, the ordinary `BUSY`);
//! 2. **a prompt chunk at an earlier block boundary, with no truncation**: the blocks from that
//!    base are cut by the device (`StepWrite::Cut`) and nothing fills (the card refused this
//!    model a prompt chunk off the sixteen-position grid, which is the block's:
//!    `admit_group_origin`);
//! 3. **a step inside an earlier block, with no truncation**: the device cuts the blocks past its
//!    base and the block the base lies inside fills back.
//!
//! It runs twice on fresh loads: once with every block on the card (the reference), once with a
//! host store and the card's budget held to one extent of every arena, where seats 2 and 3 can
//! write only by what the idle seat 1 gives to the store. Every row of the two runs is held equal
//! bit for bit, and the streamed run is held to have spilled seat 1 past every base, to have
//! waited for a fill at the first and the third reuse and to keep every block from the one each
//! reuse began in on the card.
//!
//! **With a disk tier below the store** (plan role 21; the second test): four seats write beside
//! seat 1 instead of two, and the store is one extent of every arena (the smallest this pool
//! cuts), less than the five prompts leave below the card, so the idle seat's oldest blocks sink
//! to the tier's file, past the block the host cuts inside. The first reuse is then the served road of a seat that rewinds over the
//! tier: the host's cut gives the deep slots past it back, the kept blocks rise before the pass
//! (`SeatPool::rise_before_step`, the ordinary `BUSY`) and the block the cut ends inside fills
//! back; no block of a stepping seat stays deep. The same rows are held.
//!
//! SKIPPED (it prints so and passes) when the frozen file is absent.

use super::executor;
use super::routed_card_tests::{load_olmoe, model_path};
use super::vision_card_tests::{Host, Resident, argmax};
use std::time::{Duration, Instant};
use tenta_device::plugin::Status;
use tenta_device::plugin::hosting::{BackendAdapter, TrustedModelTransport};
use tenta_device::plugin::repr::RefusalReasonRepr;

/// The host store of the streamed run: room for far more than the script moves there.
const HOST_STORE_BYTES: u64 = 4 << 30;

/// The host store above a disk tier: one extent of every arena, the smallest this pool cuts (a
/// store below one extent reserves nothing), and less than five prompts leave below the card.
const SHALLOW_STORE_BYTES: u64 = 1 << 30;

/// The seats that write beside seat 1: two over a store, four where blocks must sink below it.
const fn writers(wide: bool) -> &'static [u32] {
    if wide { &[2, 3, 4, 5] } else { &[2, 3] }
}

/// The disk tier below it: room for far more than the script sinks.
const DISK_STORE_BYTES: u64 = 4 << 30;

/// What lies below the card's pool in a run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Below {
    /// Every block on the card (the reference).
    Nothing,
    /// A host store.
    Store,
    /// A small host store and a disk tier below it.
    Disk,
}

/// The positions of each seat's first prompt.
const PROMPT: usize = 3_600;

/// A cache block's positions on this engine.
const BLOCK: usize = crate::kernels::chunk::KV_BLOCK_POSITIONS;

/// **Where the host cuts seat 1 for its first reuse**: inside block 62, no block boundary.
const HOST_CUT: usize = 1_000;

/// **Where seat 1's second reuse writes a prompt chunk with no truncation**: the start of block
/// 31, below what the first reuse left it holding.
const CHUNK_BASE: usize = 31 * BLOCK;

/// **Where seat 1's third reuse steps with no truncation**: inside block 15.
const STEP_BASE: usize = 250;

/// The tokens the second reuse's chunks write from their base.
const TAIL: usize = 400;

/// The steps a reuse decodes.
const STEPS: usize = 24;

/// The longest a refused word is asked again before the test gives up on it.
const WORD_WAIT: Duration = Duration::from_secs(120);

/// The words a run asked again, by the sentence that refused them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Waits {
    /// `a step is in flight: a-transfer-in-flight`: a block filling back, or rising from the tier.
    pub(super) fills: usize,
    /// `pool_room_short`: the room a spill is making.
    pub(super) room: usize,
}

/// **Whether a refused word waits**, counted: the room road's memory record (`pool_room_short`),
/// or a fill or a rise in flight, whose record is its own sentence under `OTHER`. Anything else
/// fails the test by name.
pub(super) fn waits(host: &mut Host, refused: Status, what: &str, counted: &mut Waits) {
    let record = host
        .adapter
        .refusal_reason(host.device)
        .expect("the device's reason");
    let text = record.text().unwrap_or("").to_owned();
    assert_eq!(refused, Status::BUSY, "{what} refused: {text}");
    if (counted.fills + counted.room + 1).is_power_of_two() {
        eprintln!(
            "rewinding store: {what} waits, record {} {text:?}",
            record.code
        );
    }
    if text.contains("pool_room_short") {
        counted.room += 1;
    } else {
        assert!(
            text.contains("a-transfer-in-flight") && record.code != RefusalReasonRepr::MEMORY,
            "{what} waits for something that is no fill or rise in flight: {} {text}",
            record.code
        );
        counted.fills += 1;
    }
    std::thread::sleep(Duration::from_millis(1));
}

/// `tokens` on `slot` from `base` in chunks of 256, each chunk asked again while it waits; the
/// last chunk's row.
pub(super) fn write(
    host: &mut Host,
    text: &Resident,
    slot: u32,
    base: usize,
    tokens: &[u32],
    vocabulary: usize,
    counted: &mut Waits,
) -> Vec<f32> {
    let mut first = 0_usize;
    let mut last = None;
    for piece in tokens.chunks(crate::kernels::working::CHUNK_TOKENS) {
        let decides = first + piece.len() == tokens.len();
        let started = Instant::now();
        last = loop {
            match host.prefill(
                text,
                slot,
                (base + first) as u64,
                piece,
                decides,
                vocabulary,
            ) {
                Ok(row) => break row,
                Err(refused) => {
                    assert!(
                        started.elapsed() < WORD_WAIT,
                        "seat {slot}'s chunk at {} still waits after {WORD_WAIT:?}",
                        base + first
                    );
                    waits(host, refused, "a prompt chunk", counted);
                }
            }
        };
        first += piece.len();
    }
    last.expect("the last chunk's row")
}

/// `count` greedy steps of `slot` from `next` at `at`, each asked again while it waits; their rows.
pub(super) fn decode(
    host: &mut Host,
    text: &Resident,
    slot: u32,
    (mut next, mut at): (u32, usize),
    count: usize,
    vocabulary: usize,
    counted: &mut Waits,
) -> Vec<Vec<f32>> {
    let mut rows = Vec::with_capacity(count);
    for _ in 0..count {
        let started = Instant::now();
        let row = loop {
            match host.step(text, slot, next, at as u64, vocabulary) {
                Ok(row) => break row,
                Err(refused) => {
                    assert!(
                        started.elapsed() < WORD_WAIT,
                        "seat {slot}'s step at {at} still waits after {WORD_WAIT:?}"
                    );
                    waits(host, refused, "a step", counted);
                }
            }
        };
        next = argmax(&row);
        at += 1;
        rows.push(row);
    }
    rows
}

/// A prompt of `length` ordinary tokens, its own for each `salt`.
pub(super) fn tokens_of(salt: usize, length: usize) -> Vec<u32> {
    (0..length)
        .map(|at| 300 + ((salt * 131 + at * 17) % 20_000) as u32)
        .collect()
}

/// `(seat's leading blocks below the card, its blocks below the card, its blocks)` on the one
/// card; a block in the disk tier is below the card too.
pub(super) fn tier(text: &Resident, seat: usize) -> (usize, usize, usize) {
    executor::host_tier_for_a_test(text.model.0.raw, seat).expect("the card's pool")[0].1
}

/// `(seat's leading blocks in the disk tier, its blocks there)`; zeros with no tier.
fn deep(text: &Resident, seat: usize) -> (usize, usize) {
    (
        executor::deep_leading_for_a_test(text.model.0.raw, seat).expect("the card's pool"),
        executor::disk_tier_for_a_test(text.model.0.raw, seat)
            .expect("the card's pool")
            .2,
    )
}

/// What one run read and what it waited for.
struct Run {
    rows: Vec<Vec<f32>>,
    /// The waits of the three reuses: the host's cut, the device's at a block's start, the
    /// device's inside a block.
    reuse: [Waits; 3],
}

/// **One run of the script** (the module's doc): a run with anything `below` cuts the host store
/// (and the disk tier) and holds the card's budget to one extent of every arena; `wide` is the
/// disk tier's script and its reference's (four seats beside seat 1).
fn script(below: Below, wide: bool, file: &std::path::Path) -> Run {
    let seats = writers(wide).len() as u32 + 2;
    let streamed = below != Below::Nothing;
    let _lock = executor::plugin_lock();
    executor::reset();
    super::resident::one_budget_for_tests::set(true);
    super::resident::kv_host_store_for_tests::set(match below {
        Below::Nothing => 0,
        Below::Store => HOST_STORE_BYTES,
        Below::Disk => SHALLOW_STORE_BYTES,
    });
    super::resident::kv_disk_store_for_tests::set(
        (below == Below::Disk).then_some((DISK_STORE_BYTES, false)),
    );
    let mut host = Host::open();
    if below == Below::Disk {
        // the build directory: a real disk under the checkout, and the tier's file has no name
        host.disk_directory =
            Some(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target"));
    }
    let (text, vocabulary) = load_olmoe(&mut host, file, seats, 4_096);
    super::resident::one_budget_for_tests::set(false);
    super::resident::kv_host_store_for_tests::set(0);
    super::resident::kv_disk_store_for_tests::set(None);
    let workspace = host.seat(&text, 0);
    for slot in 0..seats {
        assert_eq!(
            host.adapter
                .acquire_seat(&workspace)
                .expect("an answer")
                .seat,
            slot
        );
    }
    let cards = executor::host_tier_for_a_test(text.model.0.raw, 1).expect("the card's pool");
    assert_eq!(
        cards[0].0.is_some(),
        streamed,
        "a model whose seats rewind cuts the host store it was granted, and none unasked: {:?}",
        cards[0].0
    );
    // one extent of every arena holds 8,192 positions of this model: two of the three prompts
    let held = if streamed {
        let keep = cards[0].2 + (256 << 20);
        executor::hold_budget_for_a_test(text.model.0.raw, Some(keep), &[]).expect("held")
    } else {
        Vec::new()
    };
    let promise = |host: &mut Host, slot: u32, positions: usize| {
        let seat = host.seat(&text, slot);
        let reservation = host
            .adapter
            .reserve_seat(&seat, positions as u64)
            .expect("the promise");
        assert_eq!(reservation.granted, 1, "the pool promises {positions}");
    };
    let mut rows = Vec::new();
    let mut counted = Waits::default();
    // seat 1: a prompt, a few steps, then idle with its blocks (no promise)
    host.fresh_seat(&text, 1, (PROMPT + 64) as u64);
    let first = tokens_of(1, PROMPT);
    let row = write(&mut host, &text, 1, 0, &first, vocabulary, &mut counted);
    let next = argmax(&row);
    rows.push(row);
    rows.extend(decode(
        &mut host,
        &text,
        1,
        (next, PROMPT),
        8,
        vocabulary,
        &mut counted,
    ));
    host.adapter
        .reserve_seat(&host.seat(&text, 1), 0)
        .expect("the promise released");
    // the seats beside it write theirs: past the card's one extent only by what seat 1 gives (and,
    // past the store, by what sinks)
    for &slot in writers(wide) {
        host.fresh_seat(&text, slot, (PROMPT + 64) as u64);
        let prompt = tokens_of(slot as usize, PROMPT);
        rows.push(write(
            &mut host,
            &text,
            slot,
            0,
            &prompt,
            vocabulary,
            &mut counted,
        ));
    }
    let (leading, in_store, blocks) = tier(&text, 1);
    let sunk = deep(&text, 1);
    eprintln!(
        "rewinding store ({below:?}): seat 1 idle holds {blocks} blocks, {in_store} below the \
         card ({leading} leading), {} in the disk tier ({} leading); waits so far {counted:?}",
        sunk.1, sunk.0
    );
    if streamed {
        assert!(
            leading > HOST_CUT / BLOCK && leading == in_store,
            "the idle seat's oldest blocks left for the store, past the block the host cuts \
             inside: {leading} leading of {in_store} below the card, block {}",
            HOST_CUT / BLOCK
        );
        assert_eq!(counted.fills, 0, "nothing fills before a seat is reused");
    } else {
        assert_eq!(in_store, 0, "a pool with no store spills nothing");
    }
    if below == Below::Disk {
        assert!(
            sunk.0 > HOST_CUT / BLOCK,
            "the idle seat's oldest blocks sank to the tier, past the block the host cuts \
             inside: {sunk:?}, block {}",
            HOST_CUT / BLOCK
        );
    } else {
        assert_eq!(sunk, (0, 0), "no tier, nothing sunk");
    }
    // 1. the host cuts seat 1 inside block 62 and steps from there
    let mut reuse = [Waits::default(); 3];
    host.adapter
        .truncate_seat(&host.seat(&text, 1), HOST_CUT as u64)
        .expect("the host's cut");
    // a whole prompt's promise over a store with room for it; beside four promised seats the card
    // and a one-extent store have no room for one, so there the promise is what the three reuses
    // reach (a larger free room also fills more of the seat back than the block the cut ends
    // inside, which the counts below would then read)
    promise(
        &mut host,
        1,
        if wide {
            HOST_CUT + STEPS + 64
        } else {
            PROMPT + 64
        },
    );
    rows.extend(decode(
        &mut host,
        &text,
        1,
        (911, HOST_CUT),
        STEPS,
        vocabulary,
        &mut reuse[0],
    ));
    let (leading, in_store, blocks) = tier(&text, 1);
    eprintln!(
        "rewinding store ({below:?}): after the host's cut at {HOST_CUT} seat 1 holds \
         {blocks} blocks, {in_store} below the card ({leading} leading), {:?} in the disk tier; \
         waits {:?}",
        deep(&text, 1),
        reuse[0]
    );
    assert_eq!(
        deep(&text, 1).1,
        0,
        "no block of a seat that stepped stays in the disk tier"
    );
    assert_eq!(blocks, (HOST_CUT + STEPS).div_ceil(BLOCK));
    if streamed {
        assert!(
            reuse[0].fills > 0,
            "the block the host's cut ends inside filled back before the pass: {:?}",
            reuse[0]
        );
        assert_eq!(
            (leading, in_store),
            (HOST_CUT / BLOCK, HOST_CUT / BLOCK),
            "every block from the one the steps began inside is the card's, the blocks below it \
             stay in the store"
        );
    }
    // 2. a prompt chunk at the start of block 31, with no truncation: the device cuts
    let tail = tokens_of(11, TAIL);
    let row = write(
        &mut host,
        &text,
        1,
        CHUNK_BASE,
        &tail,
        vocabulary,
        &mut reuse[1],
    );
    let next = argmax(&row);
    rows.push(row);
    rows.extend(decode(
        &mut host,
        &text,
        1,
        (next, CHUNK_BASE + TAIL),
        STEPS,
        vocabulary,
        &mut reuse[1],
    ));
    let (leading, in_store, blocks) = tier(&text, 1);
    eprintln!(
        "rewinding store ({below:?}): after the chunk at {CHUNK_BASE} seat 1 holds \
         {blocks} blocks, {in_store} below the card ({leading} leading), {:?} in the disk tier; \
         waits {:?}",
        deep(&text, 1),
        reuse[1]
    );
    assert_eq!(
        deep(&text, 1).1,
        0,
        "no block of a seat that stepped stays in the disk tier"
    );
    if streamed {
        assert_eq!(
            (leading, in_store, reuse[1].fills),
            (CHUNK_BASE / BLOCK, CHUNK_BASE / BLOCK, 0),
            "the blocks from the chunk's base were cut and written on the card, nothing filled \
             or rose (the base is a block's start and the seat's blocks rose at its first reuse), \
             the blocks below it stay in the store"
        );
    }
    // 3. a step inside block 15, with no truncation: the device cuts and the block fills back
    rows.extend(decode(
        &mut host,
        &text,
        1,
        (922, STEP_BASE),
        STEPS,
        vocabulary,
        &mut reuse[2],
    ));
    let (leading, in_store, blocks) = tier(&text, 1);
    eprintln!(
        "rewinding store ({below:?}): after the step at {STEP_BASE} seat 1 holds \
         {blocks} blocks, {in_store} below the card ({leading} leading), {:?} in the disk tier; \
         waits {:?}",
        deep(&text, 1),
        reuse[2]
    );
    assert_eq!(
        deep(&text, 1).1,
        0,
        "no block of a seat that stepped stays in the disk tier"
    );
    if streamed {
        assert!(
            reuse[2].fills > 0,
            "the block the step began inside filled back before the pass: {:?}",
            reuse[2]
        );
        assert_eq!(
            (leading, in_store, blocks),
            (
                STEP_BASE / BLOCK,
                STEP_BASE / BLOCK,
                (STEP_BASE + STEPS).div_ceil(BLOCK)
            ),
            "the seat holds what its steps wrote over the store blocks below their base, and \
             nothing of before the cut"
        );
    }
    // the seats beside it still answer over what they hold
    for &slot in writers(wide) {
        rows.extend(decode(
            &mut host,
            &text,
            slot,
            (700 + slot, PROMPT),
            4,
            vocabulary,
            &mut counted,
        ));
    }
    if streamed {
        executor::hold_budget_for_a_test(text.model.0.raw, None, &held).expect("released");
    } else {
        assert_eq!(
            (counted, reuse),
            (Waits::default(), [Waits::default(); 3]),
            "a pool with no store waits for nothing"
        );
    }
    drop(host);
    executor::reset();
    Run { rows, reuse }
}

/// **A seat that rewinds, reused at a base inside a spilled block and stepped below what it
/// holds, answers the rows of a pool that spilled nothing** (ADR-0069 amendment of 2026-11-25,
/// decision 10).
///
/// **Mutation.** Skip the word in `ScheduleEngine::card_room_for`, or answer a fill in flight as
/// ready: the streamed run's first reuse counts no fill and the test fails there (both run on the
/// card, 2026-11-25). **What catches them is the count, not the rows**: with the word skipped and
/// the count assertions off, the 92 rows are still equal, because AMD's store slots are host
/// pages mapped on the card and a pass at rest writes them in place (the seat then keeps 63 of
/// its 64 blocks in the store through all three reuses). The rule the counts hold is decision 1
/// (no pass writes a block below the card); the lost write it guards against, a spill in flight
/// of a block the step writes, is scripted in `tenta-pool-runtime`'s `write_roads_*` tests.
#[test]
#[ignore = "opens /dev/kfd and needs the 4.2 GB OLMoE file; card 0 under its lock"]
fn a_rewinding_seat_reused_inside_a_spilled_block_answers_the_resident_rows() {
    let Some(file) = model_path() else {
        return;
    };
    compare(Below::Store, false, &file);
}

/// **The same seat over a disk tier below a small host store** (plan role 21): its oldest blocks
/// sink past the block the host cuts inside, rise before the pass of its reuse and answer the
/// rows of a pool that spilled nothing; no block of a seat that stepped stays in the tier.
///
/// **Mutation (run on the card, 2026-11-25).** Skip `rise_for_pass` for a seat that rewinds in
/// `ScheduleEngine::card_room_for`: the first reuse's step is refused by the writes' word itself
/// (`the pool manager's fault: seat 1's step at 1000 begins inside block 62, below the card, and
/// no fill takes it with nothing in flight`), which fills a store slot and never a deep one, and
/// the test fails there.
#[test]
#[ignore = "opens /dev/kfd and needs the 4.2 GB OLMoE file; card 0 under its lock"]
fn a_rewinding_seat_reused_inside_a_sunk_block_answers_the_resident_rows() {
    let Some(file) = model_path() else {
        return;
    };
    compare(Below::Disk, true, &file);
}

/// The reference run against the run with `below` under the pool: every row bit for bit.
fn compare(below: Below, wide: bool, file: &std::path::Path) {
    let resident = script(Below::Nothing, wide, file);
    let streamed = script(below, wide, file);
    assert_eq!(resident.rows.len(), streamed.rows.len());
    for (index, (a, b)) in resident.rows.iter().zip(&streamed.rows).enumerate() {
        assert!(
            a.iter().all(|value| value.is_finite()),
            "row {index} is finite"
        );
        assert!(
            a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits()),
            "row {index} of the {below:?} run differs from the resident run's"
        );
    }
    eprintln!(
        "rewinding store ({below:?}): {} rows equal; the run's reuses waited {:?}",
        resident.rows.len(),
        streamed.reuse
    );
}
