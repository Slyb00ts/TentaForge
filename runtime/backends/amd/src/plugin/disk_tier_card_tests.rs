// =============================================================================
// File: disk_tier_card_tests.rs
// Description: The disk tier below a card's host store on the card (ADR-0069 amendment of 2026-11-23, step 3; ABI 66 plan role
//              kv-disk-store and group 46): three contexts that together pass the card and the host store, so the seats that
//              do not step sink to the tier's file and rise before their own steps, every row the all-resident run's bit for
//              bit, alone and in a batch.
// Example: cargo test --release -p tenta-backend-amd --lib plugin::disk_tier_card_tests -- --ignored --nocapture --test-threads=1
// =============================================================================

//! **The script** (four seats, as a server runs turns): seat 3 writes a short prompt and stays
//! live. Seats 1, 2 and 0 in turn are promised and write a long prompt each, decode alone and
//! beside seat 3, and end their turn (the promise released, the blocks kept for the next turn);
//! then each has a second turn. It runs twice on fresh loads of the 27B: once with every block on
//! the card (the reference), once with the card's budget held to about one extent of every arena,
//! a host store of one and a disk tier below it. The three long contexts together pass the card
//! and the store more than twice, so each turn's promise is granted against the blocks of the seats nobody
//! holds a promise for, which can sink (`BlockTable::room_for`, the amendment's decisions 5 and
//! 6); the idle contexts sink to the tier while the live one prompts or steps, and each rises
//! before its own next step: that step is refused with the ordinary `BUSY` (the refusal `a step
//! is in flight: a-transfer-in-flight`, its own record under `OTHER`, or the room road's
//! `pool_room_short` while a sink makes the store slot a spill or a rise needs) and asked again,
//! as a server's round does. Every row the two runs read is held equal bit for bit: a row sunk
//! and risen is the row that never left the card, alone and inside a batch.
//!
//! **The store is cut smaller than one long context**, so a context rises by the exchange
//! (`tenta_pool_runtime::deep_roads`): a rise lands in a store slot only, and a seat whose blocks
//! below the store pass what the store can free has its own store blocks filled onto the card
//! while the idle seats' card blocks leave through the store for the tier. With a store of two
//! extents (the run of 2026-11-23) no word took that road; with this one the same script answered
//! `pool_room_short ... the store has no slot for them now` without end before the exchange.

use super::async_card_tests::try_load_qwen_spanning;
use super::executor;
use super::host_tier_card_tests::served_fp8_plan;
use super::vision_card_tests::{Host, Resident, argmax, path};
use std::time::{Duration, Instant};
use tenta_device::plugin::Status;
use tenta_device::plugin::hosting::{BackendAdapter, TrustedModelTransport};
use tenta_device::plugin::repr::{
    BatchedStepRepr, CommitVerifiedRepr, RefusalReasonRepr, VerifyRunInput, WorkspacePolicyRepr,
};

/// The host store of the streamed run: one extent of every arena, less than one long context.
const HOST_STORE_BYTES: u64 = 1 << 30;

/// The disk tier below it: room for far more than the script sinks.
const DISK_STORE_BYTES: u64 = 4 << 30;

/// The longest a refused word is asked again before the test gives up on it.
const WORD_WAIT: Duration = Duration::from_secs(120);

/// The words the streamed run asked again, by the sentence that refused them.
#[derive(Clone, Copy, Debug, Default)]
struct Waits {
    rises: usize,
    room: usize,
}

/// **Whether a refused word waits**, counted: the ordinary `BUSY` of the room a sink or a spill is
/// making (the room road's memory record, `pool_room_short`), or of a rise in flight, whose
/// record is its own sentence under `OTHER` (`StepInFlight`'s rule: the record a host reads after
/// a step is that step's own, and a wait with no memory record makes a server give nothing).
/// Anything else fails the test by name.
fn waits(host: &mut Host, refused: Status, what: &str, counted: &mut Waits) {
    let record = host
        .adapter
        .refusal_reason(host.device)
        .expect("the device's reason");
    let text = record.text().unwrap_or("").to_owned();
    assert_eq!(refused, Status::BUSY, "{what} refused: {text}");
    // (the first waits and every power of two after them: a wait that never ends names itself)
    if (counted.rises + counted.room + 1).is_power_of_two() {
        eprintln!("disk tier: {what} waits, record {} {text:?}", record.code);
    }
    if text.contains("pool_room_short") {
        counted.room += 1;
    } else {
        assert!(
            record.code != RefusalReasonRepr::MEMORY,
            "{what} waits for a rise with a memory record, which a server reads as a want for \
             room: {text}"
        );
        counted.rises += 1;
    }
    std::thread::sleep(Duration::from_millis(2));
}

/// A whole prompt on `slot` in chunks of 2,048, each chunk asked again while it waits.
fn prompt(
    host: &mut Host,
    text: &Resident,
    slot: u32,
    tokens: &[u32],
    vocabulary: usize,
    counted: &mut Waits,
) -> Vec<f32> {
    let mut first = 0_usize;
    let mut last = None;
    for piece in tokens.chunks(2_048) {
        let decides = first + piece.len() == tokens.len();
        let started = Instant::now();
        last = loop {
            match host.prefill(text, slot, first as u64, piece, decides, vocabulary) {
                Ok(row) => break row,
                Err(refused) => {
                    assert!(
                        started.elapsed() < WORD_WAIT,
                        "seat {slot}'s chunk at {first} still waits after {WORD_WAIT:?}"
                    );
                    waits(host, refused, "a prompt chunk", counted);
                }
            }
        };
        first += piece.len();
    }
    last.expect("the prompt's row")
}

/// One batched step of `at` (`(slot, token, position)` each), asked again while it waits.
fn steps(
    host: &mut Host,
    text: &Resident,
    at: &[(u32, u32, u64)],
    vocabulary: usize,
    counted: &mut Waits,
) -> Vec<Vec<f32>> {
    let seat = host.seat(text, 0);
    let entries: Vec<BatchedStepRepr> = at
        .iter()
        .map(|&(slot, token, position)| BatchedStepRepr {
            struct_size: std::mem::size_of::<BatchedStepRepr>(),
            slot,
            token,
            position,
        })
        .collect();
    let started = Instant::now();
    loop {
        let mut rows = vec![vec![0.0_f32; vocabulary]; at.len()];
        let mut presence = vec![0_u8; at.len()];
        let answered = {
            let mut views: Vec<&mut [f32]> = rows.iter_mut().map(Vec::as_mut_slice).collect();
            host.adapter
                .step_rows(text.executable, &seat, &entries, &mut views, &mut presence)
                .map_err(|refusal| refusal.status())
        };
        match answered {
            Ok(_) => return rows,
            Err(refused) => {
                assert!(
                    started.elapsed() < WORD_WAIT,
                    "the step of {at:?} still waits after {WORD_WAIT:?}"
                );
                waits(host, refused, "a batched step", counted);
            }
        }
    }
}

/// `(the tier's slots, its free slots, the seat's blocks in it, blocks sunk and risen)`.
fn tier(text: &Resident, seat: usize) -> (usize, usize, usize, u64) {
    executor::disk_tier_for_a_test(text.model.0.raw, seat).expect("the card's pool")
}

/// What one run read, and what the streamed one waited for and moved.
struct Run {
    rows: Vec<Vec<f32>>,
    prompts: Duration,
    decode: Duration,
    waits: Waits,
    shifted: u64,
}

/// **One run of the script**: `streamed` holds the card's budget and cuts the host store and the
/// disk tier below it; `fp8` loads with the served plan's FP8 cache, else the half-precision one.
fn script(streamed: bool, fp8: bool, long: usize, qwen: &std::path::Path) -> Run {
    let _lock = executor::plugin_lock();
    executor::reset();
    super::resident::one_budget_for_tests::set(true);
    super::resident::kv_host_store_for_tests::set(if streamed { HOST_STORE_BYTES } else { 0 });
    super::resident::kv_disk_store_for_tests::set(streamed.then_some((DISK_STORE_BYTES, false)));
    let mut host = Host::open();
    if fp8 {
        host.plan = Some(served_fp8_plan());
    }
    if streamed {
        // the build directory: a real disk under the checkout, and the tier's file has no name
        host.disk_directory =
            Some(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target"));
    }
    let loaded = try_load_qwen_spanning(&mut host, qwen, 4, (long + 8_192) as u64, false, 2_048);
    super::resident::one_budget_for_tests::set(false);
    super::resident::kv_host_store_for_tests::set(0);
    super::resident::kv_disk_store_for_tests::set(None);
    let (text, vocabulary, prompts) =
        loaded.unwrap_or_else(|(refusal, detail)| panic!("sealed: {refusal:?}: {detail}"));
    let workspace = host.seat(&text, 0);
    for slot in 0..4 {
        assert_eq!(
            host.adapter
                .acquire_seat(&workspace)
                .expect("an answer")
                .seat,
            slot
        );
    }
    let (slots, free, ..) = tier(&text, 1);
    assert_eq!(
        slots > 0,
        streamed,
        "the disk tier is cut exactly when asked: {slots} slots"
    );
    assert_eq!(free, slots, "an empty tier");
    let held = if streamed {
        let extent = executor::host_tier_for_a_test(text.model.0.raw, 1).expect("the pool")[0].2;
        let keep = extent + (512 << 20);
        executor::hold_budget_for_a_test(text.model.0.raw, Some(keep), &[]).expect("held")
    } else {
        Vec::new()
    };
    let cycle = |skip: usize, count: usize| -> Vec<u32> {
        prompts
            .iter()
            .flatten()
            .copied()
            .cycle()
            .skip(skip)
            .take(count)
            .collect()
    };
    let short = cycle(7, 3_000);
    let longs = [cycle(29, long), cycle(0, long), cycle(13, long)];
    let mut counted = Waits::default();
    let mut rows = Vec::new();
    let mut next = [0_u32; 4];
    let mut at = [0_u64; 4];
    let mut prompts_took = Duration::ZERO;
    let mut decode = Duration::ZERO;
    let below = |seats: &[usize]| -> usize { seats.iter().map(|&seat| tier(&text, seat).2).sum() };
    // a turn's promise, as a server asks it: the positions the seat will hold at the turn's end
    let promise = |host: &mut Host, slot: u32, positions: u64| {
        let answered = host
            .adapter
            .reserve_seat(&host.seat(&text, slot), positions)
            .expect("an answer");
        assert_eq!(
            answered.granted,
            1,
            "seat {slot} is promised {positions} positions (the blocks of the seats nobody holds \
             a promise for are room as far as they sink): {} blocks wanted, {} available; the \
             tier's (slots, free, the seat's blocks, shifted) for seats 0..4: {:?}",
            answered.blocks_wanted,
            answered.blocks_available,
            (0..4).map(|seat| tier(&text, seat)).collect::<Vec<_>>()
        );
    };
    // seat 3 stays live through the script
    promise(&mut host, 3, short.len() as u64 + 512);
    let started = Instant::now();
    let row = prompt(&mut host, &text, 3, &short, vocabulary, &mut counted);
    prompts_took += started.elapsed();
    next[3] = argmax(&row);
    at[3] = short.len() as u64;
    rows.push(row);
    // (the seat of the turn, and whether the turn opens with its prompt)
    let turns: [(u32, bool); 6] = [
        (1, true),
        (2, true),
        (0, true),
        (1, false),
        (2, false),
        (0, false),
    ];
    for (turn, (slot, opens)) in turns.into_iter().enumerate() {
        let seat = slot as usize;
        let opening = opens.then(|| &longs[seat]);
        // the long seats whose turn it is not
        let idle: Vec<usize> = (0..3).filter(|other| *other != seat).collect();
        match opening {
            Some(tokens) => {
                promise(&mut host, slot, tokens.len() as u64 + 512);
                let started = Instant::now();
                let row = prompt(&mut host, &text, slot, tokens, vocabulary, &mut counted);
                prompts_took += started.elapsed();
                next[seat] = argmax(&row);
                at[seat] = tokens.len() as u64;
                rows.push(row);
            }
            None => promise(&mut host, slot, at[seat] + 512),
        }
        for seats in [&[slot][..], &[slot, 3][..]] {
            for _ in 0..8 {
                let entries: Vec<(u32, u32, u64)> = seats
                    .iter()
                    .map(|&slot| (slot, next[slot as usize], at[slot as usize]))
                    .collect();
                let started = Instant::now();
                let answered = steps(&mut host, &text, &entries, vocabulary, &mut counted);
                decode += started.elapsed();
                for (&slot, row) in seats.iter().zip(answered) {
                    next[slot as usize] = argmax(&row);
                    at[slot as usize] += 1;
                    rows.push(row);
                }
                if streamed {
                    let stepped: Vec<usize> = seats.iter().map(|&slot| slot as usize).collect();
                    assert_eq!(
                        below(&stepped),
                        0,
                        "turn {turn}: a seat that stepped holds no block in the tier: {seats:?}"
                    );
                }
            }
        }
        if streamed && turn > 1 {
            // three long contexts pass the card and the store: from the third turn on the idle
            // ones lie partly in the tier while the live one holds its blocks
            assert!(
                below(&idle) > 0,
                "turn {turn}: while seat {slot} steps, the idle seats {idle:?} lie partly in the \
                 tier: {} blocks",
                below(&idle)
            );
            eprintln!(
                "disk tier: turn {turn}, seat {slot}: the idle seats {idle:?} hold {} blocks in \
                 the tier",
                below(&idle)
            );
        }
        // the turn ends: the promise goes back, the blocks stay for the seat's next turn
        host.adapter
            .reserve_seat(&host.seat(&text, slot), 0)
            .expect("the promise released");
    }
    let (slots, free, _, shifted) = tier(&text, 1);
    if streamed {
        eprintln!(
            "disk tier (fp8 cache {fp8}): {slots} slots, {free} free at the end, {shifted} blocks \
             sunk and risen; words asked again: {counted:?}"
        );
        assert!(
            shifted > 0 && counted.rises > 0,
            "the script sank blocks and a step waited for its rise: {shifted} shifted, {counted:?}"
        );
        executor::hold_budget_for_a_test(text.model.0.raw, None, &held).expect("released");
    }
    drop(host);
    executor::reset();
    Run {
        rows,
        prompts: prompts_took,
        decode,
        waits: counted,
        shifted,
    }
}

fn compare(fp8: bool, long: usize) {
    let qwen = path(
        "TENTA_QWEN38_MXFP4",
        tenta_test_models::path("bench/qwen38-27b-mxfp4-w4a4.gguf"),
    );
    let resident = script(false, fp8, long, &qwen);
    let streamed = script(true, fp8, long, &qwen);
    assert_eq!(resident.rows.len(), streamed.rows.len());
    for (index, (a, b)) in resident.rows.iter().zip(&streamed.rows).enumerate() {
        assert!(
            a.iter().all(|value| value.is_finite()),
            "row {index} is finite"
        );
        assert!(
            a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits()),
            "row {index} of the run over the disk tier differs from the resident run's"
        );
    }
    assert_eq!(resident.shifted, 0, "the resident run has no tier");
    eprintln!(
        "disk tier ({} cache): {} rows equal; prompts 3000 + 3 x {long} tokens [diagnostic]: \
         resident prompts {:?} decode {:?}; over the tier prompts {:?} decode {:?} ({} blocks sunk \
         and risen, {:?})",
        if fp8 { "fp8" } else { "f16" },
        resident.rows.len(),
        resident.prompts,
        resident.decode,
        streamed.prompts,
        streamed.decode,
        streamed.shifted,
        streamed.waits,
    );
}

/// **A pool with a disk tier names its stage window in every arena** (decision 8's layout, before
/// any seat is staged): a pool cut with a host store and a tier below it has a window within the
/// tier's slots, behind the store's blocks, and a kernel reads at each attention layer's own
/// address what the host wrote into that layer's set (`ScheduleEngine::stage_window_probe`); a
/// pool without a tier has none. **The window's sets come out of the store's bytes** (step 6c):
/// a store of two of this pool's chunks keeps one and names a window, and a store of one chunk
/// keeps it and names none, which is how the tier's two tests below run.
#[test]
#[ignore = "opens /dev/kfd and needs qwen38-27b-mxfp4-w4a4.gguf (TENTA_QWEN38_MXFP4)"]
fn a_pool_with_a_disk_tier_names_its_stage_window_in_every_arena() {
    let qwen = path(
        "TENTA_QWEN38_MXFP4",
        tenta_test_models::path("bench/qwen38-27b-mxfp4-w4a4.gguf"),
    );
    // (the host store's bytes: none and no tier, one chunk of this pool, two)
    for store in [0, HOST_STORE_BYTES, 2 * HOST_STORE_BYTES] {
        let streamed = store > 0;
        let _lock = executor::plugin_lock();
        executor::reset();
        super::resident::one_budget_for_tests::set(true);
        super::resident::kv_host_store_for_tests::set(store);
        super::resident::kv_disk_store_for_tests::set(
            streamed.then_some((DISK_STORE_BYTES, false)),
        );
        let mut host = Host::open();
        if streamed {
            host.disk_directory =
                Some(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target"));
        }
        let loaded = try_load_qwen_spanning(&mut host, &qwen, 4, 32_192, false, 2_048);
        super::resident::one_budget_for_tests::set(false);
        super::resident::kv_host_store_for_tests::set(0);
        super::resident::kv_disk_store_for_tests::set(None);
        let (text, ..) =
            loaded.unwrap_or_else(|(refusal, detail)| panic!("sealed: {refusal:?}: {detail}"));
        let (tier_slots, ..) = tier(&text, 0);
        let window = executor::stage_window_for_a_test(text.model.0.raw).expect("the probe");
        eprintln!("stage window (store={store}): tier_slots={tier_slots} window={window:?}");
        assert_eq!(tier_slots > 0, streamed, "a tier where one is asked");
        match window {
            None => assert!(
                store <= HOST_STORE_BYTES,
                "a store of two chunks keeps one and names a window"
            ),
            Some((slots, first)) => {
                assert!(
                    store > HOST_STORE_BYTES,
                    "no tier, no window; one chunk, no bytes for a window's sets"
                );
                assert!(slots > 0 && slots <= tier_slots, "within the tier's slots");
                assert!(first > 0, "behind the card's and the store's blocks");
            }
        }
    }
}

/// The card's whole `P` of the staged run: with the host store, less than the long context.
const STAGED_POOL_BYTES: u64 = 2 << 30;

/// The most a stored run's words are asked again for room: a record's one spill and its cut take
/// a handful of asks, a spill and a fill taking turns thousands.
const VERIFY_WAITS_MOST: usize = 200;

/// Where the long context of a [`staged_script`] run lies.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum LongPool {
    /// Every block on the card: no store, no tier, the card's whole budget.
    Resident,
    /// A card `P` of [`STAGED_POOL_BYTES`] and a host store that holds the rest: no tier.
    Stored,
    /// The same `P`, a store of [`HOST_STORE_BYTES`] and the disk tier: the context passes the card
    /// and the store, and is staged.
    Staged,
}

/// **One run of the staged script** (decision 8 of ADR-0069's amendment of 2026-11-23): seat 1
/// writes a short prompt and stays live; seat 0 is promised and writes one prompt of `long`
/// tokens, then decodes alone and beside seat 1. `staged` cuts the pool so that the long
/// context alone passes the card's `P` and the host store together: its promise is granted
/// over the disk tier, its oldest blocks sink while it prompts and stay on the tier while it
/// steps, read through the stage window a layer at a time. The other run holds every block on
/// the card.
///
/// **`verify` asks verify runs of four and of sixteen tokens on both seats**, each committed to
/// its first token. A staged run's are refused: a staged seat verifies no run (the engine
/// answers the verify word's wait, which a host reads as a plain round), since a pool whose
/// staged seat filled the card and the store has no record's room to give.
fn staged_script(
    pool: LongPool,
    verify: bool,
    fp8: bool,
    long: usize,
    qwen: &std::path::Path,
) -> Run {
    let staged = pool == LongPool::Staged;
    let _lock = executor::plugin_lock();
    executor::reset();
    super::resident::one_budget_for_tests::set(true);
    super::resident::kv_host_store_for_tests::set(match pool {
        LongPool::Resident => 0,
        LongPool::Stored => 4 * HOST_STORE_BYTES,
        LongPool::Staged => HOST_STORE_BYTES,
    });
    super::resident::kv_disk_store_for_tests::set(staged.then_some((DISK_STORE_BYTES, false)));
    let mut host = Host::open();
    if fp8 {
        host.plan = Some(served_fp8_plan());
    }
    if pool != LongPool::Resident {
        host.pool = Some((WorkspacePolicyRepr::POOL_ONE_BUDGET, STAGED_POOL_BYTES));
    }
    if staged {
        host.disk_directory =
            Some(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target"));
    }
    let loaded = try_load_qwen_spanning(&mut host, qwen, 2, (long + 8_192) as u64, false, 2_048);
    super::resident::one_budget_for_tests::set(false);
    super::resident::kv_host_store_for_tests::set(0);
    super::resident::kv_disk_store_for_tests::set(None);
    let (text, vocabulary, prompts) =
        loaded.unwrap_or_else(|(refusal, detail)| panic!("sealed: {refusal:?}: {detail}"));
    let workspace = host.seat(&text, 0);
    for slot in 0..2 {
        assert_eq!(
            host.adapter
                .acquire_seat(&workspace)
                .expect("an answer")
                .seat,
            slot
        );
    }
    let cycle = |skip: usize, count: usize| -> Vec<u32> {
        prompts
            .iter()
            .flatten()
            .copied()
            .cycle()
            .skip(skip)
            .take(count)
            .collect()
    };
    let (short, longer) = (cycle(7, 3_000), cycle(29, long));
    let mut counted = Waits::default();
    let mut rows = Vec::new();
    let mut next = [0_u32; 2];
    let mut at = [0_u64; 2];
    let promise = |host: &mut Host, slot: u32, positions: u64| {
        let answered = host
            .adapter
            .reserve_seat(&host.seat(&text, slot), positions)
            .expect("an answer");
        assert_eq!(
            answered.granted,
            1,
            "seat {slot} is promised {positions} positions: {} blocks wanted, {} available; the \
             tier's (slots, free, the seat's blocks, shifted): {:?}",
            answered.blocks_wanted,
            answered.blocks_available,
            tier(&text, slot as usize)
        );
    };
    // the seat's blocks on the tier
    let below = |seat: usize| tier(&text, seat).2;
    promise(&mut host, 1, short.len() as u64 + 512);
    let started = Instant::now();
    let row = prompt(&mut host, &text, 1, &short, vocabulary, &mut counted);
    next[1] = argmax(&row);
    at[1] = short.len() as u64;
    rows.push(row);
    promise(&mut host, 0, long as u64 + 512);
    let row = prompt(&mut host, &text, 0, &longer, vocabulary, &mut counted);
    let prompts_took = started.elapsed();
    next[0] = argmax(&row);
    at[0] = long as u64;
    rows.push(row);
    if staged {
        assert!(
            below(0) > 0 && below(1) == 0,
            "the long context lies partly on the tier after its prompt and the short one does \
             not: {} and {} blocks",
            below(0),
            below(1)
        );
        eprintln!(
            "staged seat: {} of its blocks on the tier after a prompt of {long} tokens",
            below(0)
        );
    }
    let started = Instant::now();
    for seats in [&[0_u32][..], &[0, 1][..]] {
        for _ in 0..8 {
            let entries: Vec<(u32, u32, u64)> = seats
                .iter()
                .map(|&slot| (slot, next[slot as usize], at[slot as usize]))
                .collect();
            let answered = steps(&mut host, &text, &entries, vocabulary, &mut counted);
            for (&slot, row) in seats.iter().zip(answered) {
                next[slot as usize] = argmax(&row);
                at[slot as usize] += 1;
                rows.push(row);
            }
            if staged {
                assert!(
                    below(0) > 0,
                    "the staged seat stepped with blocks on the tier"
                );
            }
        }
    }
    // a verify run of four tokens on each seat, then one of sixteen, each committed to its first
    for width in if verify { &[4_usize, 16][..] } else { &[] } {
        let width = *width;
        let runs: Vec<Vec<u32>> = [0_usize, 1]
            .iter()
            .map(|&slot| {
                std::iter::once(next[slot])
                    .chain((1..width as u32).map(|at| 110 * at))
                    .collect()
            })
            .collect();
        let inputs: Vec<VerifyRunInput<'_>> = [0_usize, 1]
            .iter()
            .zip(&runs)
            .map(|(&slot, tokens)| VerifyRunInput {
                slot: slot as u32,
                first_position: at[slot],
                tokens,
            })
            .collect();
        let mut verified = vec![vec![0.0_f32; vocabulary]; 2 * width];
        if pool == LongPool::Staged {
            // a staged seat verifies no run: refused as the verify word's wait, never as a
            // record short (a host gives an idle seat for that), with nothing taken for the
            // other seat's run, and the seats step on as if never asked
            let refused = {
                let mut views: Vec<&mut [f32]> =
                    verified.iter_mut().map(Vec::as_mut_slice).collect();
                host.adapter
                    .verify_rows(text.executable, &workspace, &inputs, &mut views)
                    .map_err(|refusal| refusal.status())
                    .expect_err("a verify run on a staged seat was answered")
            };
            let record = host
                .adapter
                .refusal_reason(host.device)
                .expect("the device's reason");
            let said = record.text().unwrap_or("").to_owned();
            assert_eq!(refused, Status::BUSY, "{said}");
            assert!(
                said.starts_with("the verify word waits: seat 0 is staged from the disk tier")
                    && !said.contains("verify shadow needs a record")
                    && !said.contains("records-short")
                    && !said.contains("pool_room_short"),
                "a staged seat's verify is the verify word's wait and names no shortage: {} \
                 {said:?}",
                record.code
            );
            continue;
        }
        let began = Instant::now();
        loop {
            let answered = {
                let mut views: Vec<&mut [f32]> =
                    verified.iter_mut().map(Vec::as_mut_slice).collect();
                host.adapter
                    .verify_rows(text.executable, &workspace, &inputs, &mut views)
                    .map_err(|refusal| refusal.status())
            };
            match answered {
                Ok(_) => break,
                Err(refused) => {
                    assert!(
                        began.elapsed() < WORD_WAIT,
                        "the verify of {width} still waits after {WORD_WAIT:?}"
                    );
                    waits(&mut host, refused, "a verify run", &mut counted);
                }
            }
        }
        let commits: Vec<CommitVerifiedRepr> = [0_u32, 1]
            .iter()
            .map(|&slot| CommitVerifiedRepr {
                struct_size: std::mem::size_of::<CommitVerifiedRepr>(),
                slot,
                reserved: 0,
                kept: 1,
            })
            .collect();
        host.adapter
            .commit_verified(&workspace, &commits)
            .expect("the commit");
        next[0] = argmax(&verified[0]);
        next[1] = argmax(&verified[width]);
        at[0] += 1;
        at[1] += 1;
        rows.extend(verified);
    }
    for _ in 0..4 {
        let entries = [(0, next[0], at[0])];
        let answered = steps(&mut host, &text, &entries, vocabulary, &mut counted);
        for row in answered {
            next[0] = argmax(&row);
            at[0] += 1;
            rows.push(row);
        }
    }
    let decode = started.elapsed();
    let (slots, free, held, shifted) = tier(&text, 0);
    if staged {
        eprintln!(
            "staged seat (fp8 cache {fp8}): the tier's {slots} slots, {free} free, {held} the \
             seat's at the end, {shifted} blocks sunk; words asked again: {counted:?}"
        );
        assert!(
            held > 0 && shifted > 0,
            "the staged seat ends with blocks on the tier: {held} held, {shifted} sunk"
        );
    } else {
        assert_eq!(slots, 0, "the resident run has no tier");
    }
    drop(host);
    executor::reset();
    Run {
        rows,
        prompts: prompts_took,
        decode,
        waits: counted,
        shifted,
    }
}

fn compare_staged(pool: LongPool, verify: bool, fp8: bool, long: usize) {
    let qwen = path(
        "TENTA_QWEN38_MXFP4",
        tenta_test_models::path("bench/qwen38-27b-mxfp4-w4a4.gguf"),
    );
    // (a staged seat verifies no run, so the run it is held to asks none)
    let resident = staged_script(
        LongPool::Resident,
        verify && pool != LongPool::Staged,
        fp8,
        long,
        &qwen,
    );
    let staged = staged_script(pool, verify, fp8, long, &qwen);
    assert_eq!(resident.rows.len(), staged.rows.len());
    for (index, (a, b)) in resident.rows.iter().zip(&staged.rows).enumerate() {
        assert!(
            a.iter().all(|value| value.is_finite()),
            "row {index} is finite"
        );
        assert!(
            a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits()),
            "row {index} of the {pool:?} run differs from the resident run's"
        );
    }
    if pool == LongPool::Stored {
        assert!(
            staged.waits.room <= VERIFY_WAITS_MOST,
            "the stored run's words were asked again {} times for room",
            staged.waits.room
        );
    }
    eprintln!(
        "{pool:?} seat ({} cache, verify {verify}): {} rows equal; prompts 3000 + {long} tokens \
         [diagnostic]: resident prompts {:?} steps {:?}; this run prompts {:?} steps {:?} ({} \
         blocks sunk, {:?})",
        if fp8 { "fp8" } else { "f16" },
        resident.rows.len(),
        resident.prompts,
        resident.decode,
        staged.prompts,
        staged.decode,
        staged.shifted,
        staged.waits,
    );
}

/// **One request whose own window passes the card and the host store is staged from the disk
/// tier, every row the resident run's** (decision 8): the half-precision cache, a context of
/// 56K positions over a card `P` of 2 GiB and a store of 1 GiB. Each prompt's deciding row, the
/// steps alone and the steps in a batch with a resident seat.
#[test]
#[ignore = "opens /dev/kfd and needs qwen38-27b-mxfp4-w4a4.gguf (TENTA_QWEN38_MXFP4)"]
fn a_seat_past_the_card_and_the_store_steps_staged_with_the_resident_rows() {
    compare_staged(LongPool::Staged, false, false, 56_000);
}

/// **The same over the served FP8 cache**: twice the positions in the same bytes.
#[test]
#[ignore = "opens /dev/kfd and needs qwen38-27b-mxfp4-w4a4.gguf (TENTA_QWEN38_MXFP4)"]
fn a_seat_past_the_card_and_the_fp8_store_steps_staged_with_the_resident_rows() {
    compare_staged(LongPool::Staged, false, true, 112_000);
}

/// **A verify run asked with no drafter attached finds its shadows in a full pool under a host
/// store** (the served run of 2026-11-23): the long context fills the card's `P` and lies partly
/// in the store, and verify runs of four and of sixteen tokens on both seats each take a shadow
/// record from the budget. The record's road spills blocks off the top extents and cuts them;
/// the fill-back must leave those blocks alone, which it does once the engine charges its seats
/// their shadows (`ScheduleEngine::verifies_take_shadows` after the first run asked). Every
/// row, the verified ones too, is the resident run's.
///
/// **Mutation.** Leave the lookup's runs out of `verifies_take_shadows` (the engine before): the
/// record's spill and the fill-back take the same blocks in turn and the verify words are asked
/// thousands of times (12,568 on 2026-11-23, against 5), past [`VERIFY_WAITS_MOST`]. The
/// fill-back's own rule is held without a card by
/// `spill_roads_the_fill_back_leaves_a_records_cut_its_blocks`.
#[test]
#[ignore = "opens /dev/kfd and needs qwen38-27b-mxfp4-w4a4.gguf (TENTA_QWEN38_MXFP4)"]
fn a_verify_with_no_drafter_finds_its_shadows_in_a_full_pool_under_a_store() {
    compare_staged(LongPool::Stored, true, false, 56_000);
}

/// **A staged seat verifies no run** (decision 8): a verify round naming the staged seat is
/// refused as the verify word's wait (`BUSY`, no shortage named, so a host steps the round plain
/// and gives no seat for it), nothing taken for the other seat's run; the seats then step on
/// with the resident run's rows.
///
/// **Mutation.** Let the verify word take a staged seat's run: it waits for a record a pool whose
/// staged seat filled the card and the store never gives (the run of 2026-11-23, 120 s).
#[test]
#[ignore = "opens /dev/kfd and needs qwen38-27b-mxfp4-w4a4.gguf (TENTA_QWEN38_MXFP4)"]
fn a_staged_seat_verifies_no_run_and_steps_on() {
    compare_staged(LongPool::Staged, true, false, 56_000);
}

/// **One card, the half-precision cache**: one extent of every arena is about 16K positions, the
/// store 32K, and the four contexts hold 75K.
#[test]
#[ignore = "opens /dev/kfd and needs qwen38-27b-mxfp4-w4a4.gguf (TENTA_QWEN38_MXFP4)"]
fn seats_sunk_to_the_disk_tier_and_risen_step_with_the_resident_rows_alone_and_in_a_batch() {
    compare(false, 24_000);
}

/// **One card, the served FP8 cache**: an FP8 block is half a half-precision one, so the same bytes
/// hold twice the positions and the long prompts are twice as long.
#[test]
#[ignore = "opens /dev/kfd and needs qwen38-27b-mxfp4-w4a4.gguf (TENTA_QWEN38_MXFP4)"]
fn seats_sunk_to_the_fp8_disk_tier_and_risen_step_with_the_resident_rows_alone_and_in_a_batch() {
    compare(true, 48_000);
}
