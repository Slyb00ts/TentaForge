// =============================================================================
// File: dense_disk_tier_card_tests.rs
// Description: One request of the dense engine staged from the key/value disk tier, on card 0 (ADR-0069 amendment of 2026-11-25, step 3, slice (f); decision 8 of the amendment of 2026-11-23): Bielik 7B's long context, and Gemma 4 E2B's over its own program's staged waves, passes the card and the host store and answers the rows of a pool that holds every block.
// Example: cargo test --release -p tenta-backend-amd --features amd --lib plugin::dense_disk_tier_card_tests -- --ignored --nocapture --test-threads=1
// =============================================================================

//! **The script** (two seats): seat 1 writes a short prompt and stays live. Seat 0 is promised
//! and writes one prompt of [`LONG`] tokens, then decodes alone and in a batch with seat 1; at
//! the end both seats write a chunk in one packed prompt pass and step twice more. It runs twice
//! on fresh loads of Bielik 7B. The reference holds every block on the card. The
//! staged run is cut under a `P` of 2 GiB with a host store of 1 GiB and a disk tier below it:
//! the long context alone passes the card and the store, so its promise is granted over the
//! tier, its oldest blocks sink while it prompts and stay on the tier while it steps, and every
//! pass reads them through the stage window a layer at a time
//! (`kernels::schedule::kv_stage::submit_staged_pass`, the mixed engine's road over this
//! engine's plan). Every row the two runs read is held equal bit for bit.
//!
//! **A staged seat verifies no run** on this engine either: the verify word answers its ordinary
//! wait, names no shortage, and the seats step on.
//!
//! **Gemma 4 E2B runs the same script** over its program of the same engine (its budgets scaled
//! to its blocks so the card and the store hold the same counts): its waves are published as
//! staged passes by the one rule over the rows its dispatches read
//! (`kernels::schedule::kv_stage::stage_marks`), the last two rows kept in their sets to the
//! wave's end for the shared layers.
//!
//! The sink and the rise of idle seats under this engine are held by
//! `dense_store_card_tests::a_dense_seat_reused_inside_a_sunk_block_answers_the_resident_rows`.

use super::async_card_tests::try_load_qwen_spanning;
use super::executor;
use super::rewinding_store_card_tests::{Waits, tokens_of, waits, write};
use super::vision_card_tests::{Host, Resident, argmax};
use std::time::{Duration, Instant};
use tenta_device::plugin::Status;
use tenta_device::plugin::hosting::{BackendAdapter, TrustedModelTransport};
use tenta_device::plugin::repr::{
    BatchedStepRepr, PrecisionRoleRepr, PrefillChunkInput, VerifyRunInput, WorkspacePolicyRepr,
    precision_role as role,
};

/// `P` of the staged run: 767 blocks of this model.
const STAGED_BUDGET: u64 = 2 << 30;

/// The host store of the staged run: with the card, fewer blocks than the long context holds.
const HOST_STORE_BYTES: u64 = 1 << 30;

/// The disk tier below it: room for far more than the long context.
const DISK_STORE_BYTES: u64 = 8 << 30;

/// `P` of the reference: every block of the script on the card.
const RESIDENT_BUDGET: u64 = 6 << 30;

/// The long context: 1,500 blocks, past the card's and the store's together.
const LONG: usize = 24_000;

/// The short context beside it.
const SHORT: usize = 3_000;

/// A seat's window.
const WINDOW: u64 = 28_672;

/// The dense engine's prompt pass.
const PASS: u64 = 256;

/// The tokens each seat's chunk of the packed prompt pass writes (inside the engine's head tile).
const PACKED: usize = 96;

/// The longest a refused word is asked again before the test gives up on it.
const WORD_WAIT: Duration = Duration::from_secs(120);

/// One batched step of `at` (`(slot, token, position)` each), asked again while it waits.
pub(super) fn steps(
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

/// One `prefill_rows` call of `chunks` (`(slot, first position, tokens)`, each deciding), asked
/// again while it waits: the engine packs distinct seats' chunks into one pass.
pub(super) fn packed(
    host: &mut Host,
    text: &Resident,
    chunks: &[(u32, u64, &[u32])],
    vocabulary: usize,
    counted: &mut Waits,
) -> Vec<Vec<f32>> {
    let seat = host.seat(text, 0);
    let inputs: Vec<PrefillChunkInput<'_>> = chunks
        .iter()
        .map(|&(slot, first_position, tokens)| PrefillChunkInput {
            slot,
            decides: true,
            decode_row: false,
            first_position,
            tokens,
            prompt_end: first_position + tokens.len() as u64,
        })
        .collect();
    let started = Instant::now();
    loop {
        let mut rows = vec![vec![0.0_f32; vocabulary]; chunks.len()];
        let answered = {
            let mut views: Vec<&mut [f32]> = rows.iter_mut().map(Vec::as_mut_slice).collect();
            host.adapter
                .prefill_rows(text.executable, &seat, &inputs, &mut views)
                .map_err(|refusal| refusal.status())
        };
        match answered {
            Ok(_) => return rows,
            Err(refused) => {
                assert!(
                    started.elapsed() < WORD_WAIT,
                    "the packed prompt pass still waits after {WORD_WAIT:?}"
                );
                waits(host, refused, "a packed prompt pass", counted);
            }
        }
    }
}

/// What one run read and how long its two halves took.
struct Run {
    rows: Vec<Vec<f32>>,
    prompts: Duration,
    decode: Duration,
    waits: Waits,
    shifted: u64,
}

/// **The model a run of the script loads**: Bielik 7B from its file, or Gemma 4 E2B or 12B.
#[derive(Clone, Copy)]
enum Staged<'a> {
    Bielik(&'a std::path::Path),
    Gemma4,
    Gemma4Twelve,
}

/// The Gemma 4 12B file the staged script reads.
const TWELVE: &str = "bench/gemma-4-12b-it-qat-q4_0.gguf";

impl Staged<'_> {
    /// **`bytes` of Bielik's card budget as this model's, beside both seats' rings**: a Gemma 4 pool's block is one
    /// lane's slots (E2B's three rows of 512, 9/256 of Bielik 7B's budget a block), so the card holds the same blocks of
    /// the full lanes, and on top of them the two seats' rings, which live on the card and never stage (E2B's two rings
    /// a seat, each `seat_lanes::ring_blocks` of its window and the 256-row prompt word: 49 blocks).
    ///
    /// **The 12B's are its own** (two rows of 2,048, 262,144 bytes a block): its twenty rings of 81 blocks a seat keep
    /// a request of [`LONG`] on the card, so its script is longer ([`Self::long`]) and its card holds both seats' rings
    /// (3,240 blocks), the short seat's full lane, a few hundred of the long one's and the stage window's slots
    /// ([`Self::stored`]): the long context then passes the card and the store and its blocks below the store fit the
    /// window. The reference holds every block.
    const fn scaled(self, bytes: u64) -> u64 {
        match self {
            Self::Bielik(_) => bytes,
            Self::Gemma4 => {
                bytes / 256 * 9
                    + 2 * 2
                        * tenta_pool_runtime::ring_blocks(
                            512,
                            crate::kernels::gemma4::GEMMA4_WAVE_ROWS,
                            crate::kernels::chunk::KV_BLOCK_POSITIONS,
                        ) as u64
                        * 98_304
            }
            Self::Gemma4Twelve if bytes == STAGED_BUDGET => 4_400 * 262_144,
            Self::Gemma4Twelve => 7_400 * 262_144,
        }
    }

    /// **The long context and a seat's window**: [`LONG`] in [`WINDOW`], the 12B's 44,000 tokens in 49,152 (2,750
    /// blocks of its full lane, past its card and its store beside the short seat's rings).
    const fn long(self) -> (usize, u64) {
        match self {
            Self::Gemma4Twelve => (44_000, 49_152),
            Self::Bielik(_) | Self::Gemma4 => (LONG, WINDOW),
        }
    }

    /// **`bytes` of Bielik's host store as this model's**: the role's bytes hold the store's chunks and the stage
    /// window's sets beside them (`kv_budget::store_beside_stage_sets`), so they are kept at one-lane E2B's 9/64, where
    /// the window's slots hold the long context's blocks below the store (at 3/64 the window is 512 slots, short of
    /// them, and the promise is refused, not staged); the 12B's are 768 MiB, a window of slots past the short seat's
    /// blocks (a staged request's blocks below the store pass what its card leaves it by more than those).
    const fn stored(self, bytes: u64) -> u64 {
        match self {
            Self::Bielik(_) => bytes,
            Self::Gemma4 => bytes / 64 * 9,
            Self::Gemma4Twelve => bytes / 4 * 3,
        }
    }

    /// The model's name in a line.
    const fn name(self) -> &'static str {
        match self {
            Self::Bielik(_) => "dense",
            Self::Gemma4 => "gemma4",
            Self::Gemma4Twelve => "gemma4-12b",
        }
    }
}

/// **One run of the script** (the module's doc); `staged` cuts the store and the tier under the
/// smaller `P`.
fn script(staged: bool, model: Staged<'_>) -> Run {
    let _lock = executor::plugin_lock();
    executor::reset();
    super::resident::kv_host_store_for_tests::set(if staged {
        model.stored(HOST_STORE_BYTES)
    } else {
        0
    });
    super::resident::kv_disk_store_for_tests::set(staged.then_some((DISK_STORE_BYTES, false)));
    // (the 12B on card 1, the Gemma 4 program's card; the others on card 0)
    let mut host = match model {
        Staged::Gemma4Twelve => Host::open_card(crate::discovery::Device::Second),
        Staged::Bielik(_) | Staged::Gemma4 => Host::open(),
    };
    host.plan = Some(vec![PrecisionRoleRepr::request(
        role::POOL_ACCOUNTING,
        PrecisionRoleRepr::REQUIRED,
        PrecisionRoleRepr::NATIVE,
        [1, 0, 0, 0],
    )]);
    let (long_tokens, window) = model.long();
    host.pool = Some((
        WorkspacePolicyRepr::POOL_ONE_BUDGET,
        model.scaled(if staged {
            STAGED_BUDGET
        } else {
            RESIDENT_BUDGET
        }),
    ));
    if staged {
        // the build directory: a real disk under the checkout, and the tier's file has no name
        host.disk_directory =
            Some(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target"));
    }
    let loaded = match model {
        Staged::Bielik(file) => try_load_qwen_spanning(&mut host, file, 2, window, false, PASS)
            .map(|(text, vocabulary, _)| (text, vocabulary)),
        Staged::Gemma4 => {
            super::host_tier_card_tests::gemma4_roads::load_gemma4(&mut host, 2, window)
        }
        Staged::Gemma4Twelve => super::host_tier_card_tests::gemma4_roads::load_gemma4_file(
            &mut host, TWELVE, 2, window,
        ),
    };
    super::resident::kv_host_store_for_tests::set(0);
    super::resident::kv_disk_store_for_tests::set(None);
    let (text, vocabulary) =
        loaded.unwrap_or_else(|(refusal, detail)| panic!("sealed: {refusal:?}: {detail}"));
    let name = model.name();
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
    // `(the tier's slots, its free slots, the seat's blocks in it, blocks sunk and risen)`
    let tier = |seat: usize| {
        executor::disk_tier_for_a_test(text.model.0.raw, seat).expect("the card's pool")
    };
    assert_eq!(
        tier(0).0 > 0,
        staged,
        "the dense pool cuts the disk tier it was granted, and none unasked"
    );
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
            tier(slot as usize)
        );
    };
    let (short, long) = (tokens_of(7, SHORT), tokens_of(29, long_tokens));
    let mut counted = Waits::default();
    let mut rows = Vec::new();
    let mut next = [0_u32; 2];
    let mut at = [0_u64; 2];
    promise(&mut host, 1, SHORT as u64 + 512);
    let started = Instant::now();
    let row = write(&mut host, &text, 1, 0, &short, vocabulary, &mut counted);
    next[1] = argmax(&row);
    at[1] = SHORT as u64;
    rows.push(row);
    // **promised exactly what the script maps**, its 20 steps and the packed pass's padded run:
    // the table counts a staged seat's unmapped promise against the card and the store, so a
    // seat beside it maps nothing new until that promise is mapped (a server swaps such a
    // request out until the staged one ends; no host does that here)
    let reach = long_tokens + 20 + crate::kernels::chunk::HEAD_TOKENS;
    promise(&mut host, 0, reach as u64);
    let row = write(&mut host, &text, 0, 0, &long, vocabulary, &mut counted);
    let prompts = started.elapsed();
    next[0] = argmax(&row);
    at[0] = long_tokens as u64;
    rows.push(row);
    if staged {
        assert!(
            tier(0).2 > 0 && tier(1).2 == 0,
            "the long context lies partly on the tier after its prompt and the short one does \
             not: {} and {} blocks",
            tier(0).2,
            tier(1).2
        );
        eprintln!(
            "{name} staged seat: {} of its blocks on the tier after a prompt of {long_tokens} tokens",
            tier(0).2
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
                    tier(0).2 > 0,
                    "the staged seat stepped with blocks on the tier"
                );
            }
        }
    }
    if staged {
        // a staged seat verifies no run: refused as the verify word's wait, never as a shortage
        // (a host gives an idle seat for that), and the seats step on as if never asked
        let run = [next[0], 110, 220, 330];
        let inputs = [VerifyRunInput {
            slot: 0,
            first_position: at[0],
            tokens: &run,
        }];
        let mut verified = vec![vec![0.0_f32; vocabulary]; run.len()];
        let refused = {
            let mut views: Vec<&mut [f32]> = verified.iter_mut().map(Vec::as_mut_slice).collect();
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
                && !said.contains("records-short")
                && !said.contains("pool_room_short"),
            "a staged seat's verify is the verify word's wait and names no shortage: {} {said:?}",
            record.code
        );
    }
    for _ in 0..4 {
        let entries = [(0, next[0], at[0])];
        for row in steps(&mut host, &text, &entries, vocabulary, &mut counted) {
            next[0] = argmax(&row);
            at[0] += 1;
            rows.push(row);
        }
    }
    let decode = started.elapsed();
    // **one packed prompt pass of both seats' next chunks** (TF-P02-100): the staged seat's run
    // beside a resident seat's in one pass, then both step on what it wrote
    let tails = [tokens_of(41, PACKED), tokens_of(43, PACKED)];
    let chunks = [(0_u32, at[0], &tails[0][..]), (1, at[1], &tails[1][..])];
    let answered = packed(&mut host, &text, &chunks, vocabulary, &mut counted);
    for (slot, row) in answered.into_iter().enumerate() {
        next[slot] = argmax(&row);
        at[slot] += PACKED as u64;
        rows.push(row);
    }
    for _ in 0..2 {
        let entries = [(0, next[0], at[0]), (1, next[1], at[1])];
        let answered = steps(&mut host, &text, &entries, vocabulary, &mut counted);
        for (slot, row) in answered.into_iter().enumerate() {
            next[slot] = argmax(&row);
            at[slot] += 1;
            rows.push(row);
        }
    }
    let (slots, free, held, shifted) = tier(0);
    if staged {
        eprintln!(
            "{name} staged seat: the tier's {slots} slots, {free} free, {held} the seat's at the \
             end, {shifted} blocks sunk; words asked again: {counted:?}"
        );
        assert!(
            held > 0 && shifted > 0,
            "the staged seat ends with blocks on the tier: {held} held, {shifted} sunk"
        );
    } else {
        assert_eq!(slots, 0, "the resident run has no tier");
        assert_eq!(
            counted,
            Waits::default(),
            "a pool with no store waits for nothing"
        );
    }
    drop(host);
    executor::reset();
    Run {
        rows,
        prompts,
        decode,
        waits: counted,
        shifted,
    }
}

/// **One request of the dense engine whose own window passes the card and the host store is
/// staged from the disk tier, every row the resident run's** (decision 8 of ADR-0069's amendment
/// of 2026-11-23, over the dense engine by slice (f) of the amendment of 2026-11-25): a context
/// of 24,000 positions over a card `P` of 2 GiB and a store of 1 GiB. Each prompt's deciding
/// row, the steps alone and the steps in a batch with a resident seat.
///
/// SKIPPED (it prints so and passes) when the file is absent.
#[test]
#[ignore = "opens /dev/kfd and needs bielik-7b-Q4_K_M.gguf (TENTA_DENSE); card 0 under its lock"]
fn a_dense_seat_past_the_card_and_the_store_steps_staged_with_the_resident_rows() {
    let file = std::path::PathBuf::from(
        std::env::var("TENTA_DENSE")
            .unwrap_or_else(|_| tenta_test_models::path("bench/bielik-7b-Q4_K_M.gguf").to_owned()),
    );
    if !file.exists() {
        eprintln!("SKIPPED: {} is absent", file.display());
        return;
    }
    compare(Staged::Bielik(&file));
}

/// **Gemma 4 E2B's request past the card and the store steps staged with the resident rows** (the coordinator's
/// order of 2026-12-03, the staged pass of Gemma 4's program): the same script over the model's own program, its waves
/// published as staged passes by the one rule over the rows they read.
///
/// SKIPPED (it prints so and passes) when the file is absent.
#[test]
#[ignore = "opens /dev/kfd and needs gemma-4-E2B_q4_0-it.gguf; card 0 under its lock"]
fn a_gemma4_seat_past_the_card_and_the_store_steps_staged_with_the_resident_rows() {
    if !std::path::Path::new(tenta_test_models::path("bench/gemma-4-E2B_q4_0-it.gguf")).exists() {
        eprintln!("SKIPPED: Gemma 4 E2B's file is absent");
        return;
    }
    compare(Staged::Gemma4);
}

/// **Gemma 4 12B's request past the card and the store steps staged with the resident rows** (the review of
/// 2026-12-05): its full layers share rows 5 and 26 four a row, so a wave reads those rows again six layers apart, a
/// load each time into the set the rows' window names (`KvRows::stage_sets`); the same script, every row the resident
/// run's.
///
/// SKIPPED (it prints so and passes) when the file is absent.
#[test]
#[ignore = "opens /dev/kfd and needs gemma-4-12b-it-qat-q4_0.gguf; card 1 under its lock"]
fn a_gemma4_12b_seat_past_the_card_and_the_store_steps_staged_with_the_resident_rows() {
    if !std::path::Path::new(tenta_test_models::path(TWELVE)).exists() {
        eprintln!("SKIPPED: Gemma 4 12B's file is absent");
        return;
    }
    compare(Staged::Gemma4Twelve);
}

/// The script resident, then staged, every row equal bit for bit.
fn compare(model: Staged<'_>) {
    let name = model.name();
    let (long_tokens, _) = model.long();
    let resident = script(false, model);
    let staged = script(true, model);
    assert_eq!(resident.rows.len(), staged.rows.len());
    for (index, (a, b)) in resident.rows.iter().zip(&staged.rows).enumerate() {
        assert!(
            a.iter().all(|value| value.is_finite()),
            "row {index} is finite"
        );
        assert!(
            a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits()),
            "row {index} of the staged run differs from the resident run's"
        );
    }
    eprintln!(
        "{name} staged seat: {} rows equal; prompts {SHORT} + {long_tokens} tokens [diagnostic]: resident \
         prompts {:?} steps {:?}; staged prompts {:?} steps {:?} ({} blocks sunk, {:?})",
        resident.rows.len(),
        resident.prompts,
        resident.decode,
        staged.prompts,
        staged.decode,
        staged.shifted,
        staged.waits,
    );
}
