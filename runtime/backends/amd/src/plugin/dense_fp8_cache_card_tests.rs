// =============================================================================
// File: dense_fp8_cache_card_tests.rs
// Description: The one-path rule under the dense engine's FP8 key and value cache, on card 0, and its half-precision twin on card 1 (ADR-0050 amendment of 2026-11-27): Bielik 7B loaded with a plan that requires the FP8 cache, twin seats holding one prompt, one written and stepped alone and the other in packed prompt passes and batched steps beside other seats; every row of the twins equal bit for bit.
// Example: cargo test --release -p tenta-backend-amd --features amd --lib plugin::dense_fp8_cache_card_tests -- --ignored --nocapture --test-threads=1
// =============================================================================

//! **Twin seats.** Seat 0 and seat 1 hold the same prompt, written in the same chunks. Seat 0
//! writes each chunk in a pass of its own and steps alone. Seat 1 writes each chunk in a packed
//! prompt pass beside three other seats' chunks of other lengths at other positions, and steps
//! inside batches of two to eight seats, in both orders. A key's scale is a function of its own
//! position and head, a value's code of its own element, and every reader folds a row's history
//! in the order its own position asks for, so nothing of a pass may reach a row: every row the
//! twins read is held equal bit for bit, the prompt's and the steps'.
//!
//! **And the rows are the FP8 cache's.** The same script runs over the half-precision cache: the
//! lone seat's prompt rows of the two runs are near each other (the cache is lossy, not another model)
//! and not equal (the pool the plan answered FP8 for holds FP8).
//!
//! The FP8 cache's blocks below the card (a host store, a disk tier) are held by
//! `dense_store_card_tests::a_dense_fp8_seat_reused_inside_a_spilled_block_answers_the_resident_rows`
//! and its disk twin.

use super::async_card_tests::try_load_qwen_spanning;
use super::dense_disk_tier_card_tests::{packed, steps};
use super::executor;
use super::rewinding_store_card_tests::{Waits, tokens_of};
use super::vision_card_tests::{Host, argmax};
use tenta_core_types::encoding_code::{PLAN_FP8_E4M3, PLAN_FP16};
use tenta_device::plugin::hosting::TrustedModelTransport;
use tenta_device::plugin::repr::{PrecisionRoleRepr, WorkspacePolicyRepr, precision_role as role};

/// The seats of the script: the twins and six beside them.
const SEATS: u32 = 8;

const WINDOW: u64 = 8_192;

/// The dense engine's prompt pass.
const PASS: u64 = 256;

/// `P` over the FP8 cache: room for every seat's prompt and steps on the card. The
/// half-precision run takes twice this.
const BUDGET: u64 = 2 << 30;

/// The twins' prompt: past a slice's positions of the decode attention, ending inside a block.
const TWIN: usize = 1_500;

/// The tokens a chunk of the twins' prompt writes: seven tiles, inside the engine's head tile.
const TWIN_CHUNK: usize = 112;

/// The tokens a chunk of each seat beside the twin writes in the packed passes (seats 2, 3, 4).
const BESIDE_CHUNKS: [usize; 3] = [128, 80, 96];

/// The first layer the span's second card holds (of Bielik 7B's 40).
const SPAN_AT: u32 = 16;

/// Where the script's model lies.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Placed {
    /// Whole on card 0.
    OneCard,
    /// Whole on card 1.
    SecondCard,
    /// Spanned by layers over the pair, the second card from [`SPAN_AT`].
    ByLayers,
    /// A tensor group of the pair: each rank holds four of the eight key heads.
    TensorGroup,
}

/// The steps the twins decode.
const STEPS: usize = 24;

/// The least cosine between a prompt row over the FP8 cache and the same row over half precision
/// (the run of 2026-11-27 read 0.9995 at least over the fourteen).
const NEAR: f64 = 0.998;

/// The plan: one byte budget and the key and value cache of `encoding`, required.
fn cache_plan(encoding: u32) -> Vec<PrecisionRoleRepr> {
    // (a plan's roles ascend)
    let mut plan: Vec<PrecisionRoleRepr> = [role::KV_CACHE_KEY, role::KV_CACHE_VALUE]
        .map(|cache| {
            PrecisionRoleRepr::request(cache, PrecisionRoleRepr::REQUIRED, encoding, [0; 4])
        })
        .to_vec();
    plan.push(PrecisionRoleRepr::request(
        role::POOL_ACCOUNTING,
        PrecisionRoleRepr::REQUIRED,
        PrecisionRoleRepr::NATIVE,
        [1, 0, 0, 0],
    ));
    plan
}

fn equal(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits())
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let dot = |a: &[f32], b: &[f32]| -> f64 {
        a.iter()
            .zip(b)
            .map(|(a, b)| f64::from(*a) * f64::from(*b))
            .sum()
    };
    dot(a, b) / (dot(a, a).sqrt() * dot(b, b).sqrt())
}

/// **A row of the dense engine under the FP8 cache is the same alone and in any pass, and it is
/// the FP8 cache's** (the module's doc).
///
/// **Mutations (run on the card, 2026-11-27).** Half the waves of the batched append's grid
/// (`kv_stage_for`): every other position of a chunk is never written and the prompt rows are
/// not near half precision's. The half-precision cut under a plan that asked for FP8
/// (`PendingLoad`'s whole-card cut): the effective plan no longer answers FP8.
///
/// SKIPPED (it prints so and passes) when the file is absent.
#[test]
#[ignore = "opens /dev/kfd and needs bielik-7b-Q4_K_M.gguf (TENTA_DENSE); card 0 under its lock"]
fn a_dense_fp8_row_is_the_same_alone_and_in_any_pass() {
    let file = std::path::PathBuf::from(
        std::env::var("TENTA_DENSE")
            .unwrap_or_else(|_| tenta_test_models::path("bench/bielik-7b-Q4_K_M.gguf").to_owned()),
    );
    if !file.exists() {
        eprintln!("SKIPPED: {} is absent", file.display());
        return;
    }
    compare(Placed::OneCard, &file);
}

/// **A row of the dense engine over the half-precision cache is the same alone and in any pass, on card 1**: the
/// script's twins, seat 0's steps each a lone row (converted and read flat, `chunk::lone_row_reads_flat`) and seat
/// 1's inside batches of two to eight seats (the tile), every row equal bit for bit; Bielik 7B and 11B.
///
/// **Mutation (run on the card, 2026-12-06).** The lone row's gated activation written flat while its down product
/// reads the tile's column zero (`flat_row_stage` answering the tile-column program): the first lone step's row
/// differs from its twin's.
///
/// A file that is absent is SKIPPED (it prints so).
#[test]
#[ignore = "opens /dev/kfd on card 1 and needs bielik-7b-Q4_K_M.gguf and bielik-11b-Q4_K_M.gguf"]
fn a_dense_row_is_the_same_alone_and_in_any_pass_on_card_1() {
    for name in [
        "bench/bielik-7b-Q4_K_M.gguf",
        "bench/bielik-11b-Q4_K_M.gguf",
    ] {
        let file = std::path::PathBuf::from(tenta_test_models::path(name));
        if !file.exists() {
            eprintln!("SKIPPED: {} is absent", file.display());
            continue;
        }
        let rows = twins(PLAN_FP16, Placed::SecondCard, &file);
        assert!(
            rows.iter()
                .all(|row| row.iter().all(|value| value.is_finite()))
        );
    }
}

/// **And where the model is spanned by layers over the pair**: each stage attends every key head
/// of its layers and holds their FP8 blocks on its card.
///
/// **Mutation (run on the cards, 2026-11-27).** The half-precision cut of a stage under a plan
/// that asked for FP8 (`cut_dense_stages`): the effective plan no longer answers FP8.
///
/// SKIPPED (it prints so and passes) when the file is absent.
#[test]
#[ignore = "opens /dev/kfd and needs bielik-7b-Q4_K_M.gguf (TENTA_DENSE); both cards under their locks"]
fn a_dense_fp8_row_of_a_span_by_layers_is_the_same_alone_and_in_any_pass() {
    let file = std::path::PathBuf::from(
        std::env::var("TENTA_DENSE")
            .unwrap_or_else(|_| tenta_test_models::path("bench/bielik-7b-Q4_K_M.gguf").to_owned()),
    );
    if !file.exists() {
        eprintln!("SKIPPED: {} is absent", file.display());
        return;
    }
    compare(Placed::ByLayers, &file);
}

/// **And where the model is a tensor group of the pair**: each rank attends its four key heads
/// through the share's FP8 programs over an FP8 cache row of its own heads, and a row of the group
/// is the same alone and in any pass.
///
/// **Mutations (run on the cards, 2026-11-27).** A rank's cut left at half precision under a plan
/// that asked for FP8 (`cut_dense_stages`): the effective plan no longer answers FP8. Half the
/// waves of a share's append (`fp8_append_workgroups`): the second half of every chunk is never
/// written and the prompt rows are not near half precision's.
///
/// SKIPPED (it prints so and passes) when the file is absent.
#[test]
#[ignore = "opens /dev/kfd and needs bielik-7b-Q4_K_M.gguf (TENTA_DENSE); both cards under their locks"]
fn a_dense_fp8_row_of_a_tensor_group_is_the_same_alone_and_in_any_pass() {
    let file = std::path::PathBuf::from(
        std::env::var("TENTA_DENSE")
            .unwrap_or_else(|_| tenta_test_models::path("bench/bielik-7b-Q4_K_M.gguf").to_owned()),
    );
    if !file.exists() {
        eprintln!("SKIPPED: {} is absent", file.display());
        return;
    }
    compare(Placed::TensorGroup, &file);
}

/// The script over the FP8 cache and over half precision, where `placed` says: the prompt rows
/// of the two near and not equal.
fn compare(placed: Placed, file: &std::path::Path) {
    let fp8 = twins(PLAN_FP8_E4M3, placed, file);
    let half = twins(PLAN_FP16, placed, file);
    // the prompt's rows: the same tokens in both runs (the steps follow each run's own picks)
    let nearest = fp8
        .iter()
        .zip(&half)
        .map(|(a, b)| cosine(a, b))
        .fold(f64::INFINITY, f64::min);
    let same = fp8.iter().zip(&half).filter(|(a, b)| equal(a, b)).count();
    eprintln!(
        "dense fp8 cache ({placed:?}): against half precision the least cosine of {} prompt \
         rows is {nearest:.6}, {same} rows equal",
        fp8.len()
    );
    assert_eq!(same, 0, "a row over the FP8 cache is not half precision's");
    assert!(
        nearest >= NEAR,
        "a row over the FP8 cache is near half precision's: {nearest}"
    );
}

/// **One run of the script** under a cache of `encoding`, where `placed` says: the lone seat's
/// prompt rows (every row of the script, the steps' too, is held equal to its twin's here).
fn twins(encoding: u32, placed: Placed, file: &std::path::Path) -> Vec<Vec<f32>> {
    let _lock = executor::plugin_lock();
    executor::reset();
    let mut host = match placed {
        Placed::OneCard => Host::open(),
        Placed::SecondCard => Host::open_card(crate::discovery::Device::Second),
        Placed::ByLayers | Placed::TensorGroup => Host::open_pair(),
    };
    host.plan = Some(cache_plan(encoding));
    host.pool = Some((
        WorkspacePolicyRepr::POOL_ONE_BUDGET,
        if encoding == PLAN_FP8_E4M3 {
            BUDGET
        } else {
            2 * BUDGET
        },
    ));
    host.layers_span = (placed == Placed::ByLayers).then_some(SPAN_AT);
    let (text, vocabulary, _) = try_load_qwen_spanning(
        &mut host,
        file,
        SEATS,
        WINDOW,
        placed == Placed::TensorGroup,
        PASS,
    )
    .unwrap_or_else(|(refusal, detail)| panic!("sealed: {refusal:?}: {detail}"));
    let pools = executor::dense_pools_for_a_test(text.model.0.raw);
    assert_eq!(
        pools.len(),
        if matches!(placed, Placed::OneCard | Placed::SecondCard) {
            1
        } else {
            2
        },
        "the cards that hold a pool: {pools:?}"
    );
    // the model holds the cache the plan required
    let seat = host.seat(&text, 0);
    let mut answer = vec![cache_plan(encoding)[0]; 32];
    let answered = host
        .adapter
        .get_precision_plan(&seat, &mut answer)
        .expect("the effective plan");
    for cache in [role::KV_CACHE_KEY, role::KV_CACHE_VALUE] {
        let entry = answer[..answered as usize]
            .iter()
            .find(|entry| entry.role == cache)
            .expect("a cache entry");
        assert_eq!(entry.encoding, encoding, "role {cache} is the cache asked");
    }
    let twin = tokens_of(7, TWIN);
    let rounds = TWIN.div_ceil(TWIN_CHUNK);
    let beside: Vec<Vec<u32>> = BESIDE_CHUNKS
        .iter()
        .enumerate()
        .map(|(index, chunk)| tokens_of(20 + index, rounds * chunk))
        .collect();
    for slot in 0..SEATS {
        host.fresh_seat(&text, slot, (TWIN + STEPS + 64) as u64);
    }
    let mut waited = Waits::default();
    let mut read = Vec::new();
    // the prompt: seat 0 a chunk a pass, seat 1 the same chunk in a packed pass beside seats
    // 2, 3 and 4, its place in the pass moving every round
    let mut picks = (0, 0);
    for (round, piece) in twin.chunks(TWIN_CHUNK).enumerate() {
        let base = (round * TWIN_CHUNK) as u64;
        let alone = packed(
            &mut host,
            &text,
            &[(0, base, piece)],
            vocabulary,
            &mut waited,
        );
        let mut chunks: Vec<(u32, u64, &[u32])> = beside
            .iter()
            .zip(BESIDE_CHUNKS)
            .enumerate()
            .map(|(index, (tokens, chunk))| {
                (
                    index as u32 + 2,
                    (round * chunk) as u64,
                    &tokens[round * chunk..(round + 1) * chunk],
                )
            })
            .collect();
        let place = round % (chunks.len() + 1);
        chunks.insert(place, (1, base, piece));
        let together = packed(&mut host, &text, &chunks, vocabulary, &mut waited);
        assert!(
            alone[0].iter().all(|value| value.is_finite()),
            "prompt chunk {round}: a finite row"
        );
        assert!(
            equal(&alone[0], &together[place]),
            "prompt chunk {round}: seat 1 at place {place} of a packed pass differs from seat 0 \
             alone"
        );
        picks = (argmax(&alone[0]), argmax(&together[place]));
        read.extend(alone);
    }
    assert_eq!(picks.0, picks.1);
    // seats 5, 6 and 7 hold short prompts of their own
    let mut next = vec![0_u32; SEATS as usize];
    let mut at = vec![0_u64; SEATS as usize];
    (next[0], next[1]) = picks;
    (at[0], at[1]) = (TWIN as u64, TWIN as u64);
    for (index, (tokens, chunk)) in beside.iter().zip(BESIDE_CHUNKS).enumerate() {
        next[index + 2] = tokens[index];
        at[index + 2] = (rounds * chunk) as u64;
    }
    for slot in 5..SEATS {
        let tokens = tokens_of(40 + slot as usize, 96);
        let row = packed(
            &mut host,
            &text,
            &[(slot, 0, &tokens)],
            vocabulary,
            &mut waited,
        );
        next[slot as usize] = argmax(&row[0]);
        at[slot as usize] = 96;
    }
    // the steps: seat 0 alone, seat 1 inside batches of two to eight seats
    let sizes = [2_usize, 3, 5, 7];
    for step in 0..STEPS {
        let size = sizes[step % sizes.len()];
        let alone = steps(
            &mut host,
            &text,
            &[(0, next[0], at[0])],
            vocabulary,
            &mut waited,
        );
        let mut batch: Vec<(u32, u32, u64)> = (1..=size as u32)
            .map(|slot| (slot, next[slot as usize], at[slot as usize]))
            .collect();
        if step % 2 == 1 {
            batch.reverse();
        }
        let rows = steps(&mut host, &text, &batch, vocabulary, &mut waited);
        let place = batch
            .iter()
            .position(|entry| entry.0 == 1)
            .expect("the twin rides in the batch");
        assert!(
            alone[0].iter().all(|value| value.is_finite()),
            "step {step}: a finite row"
        );
        assert!(
            equal(&alone[0], &rows[place]),
            "step {step}: seat 1 in a batch of {size} differs from seat 0 alone"
        );
        let pick = argmax(&alone[0]);
        for (entry, row) in batch.iter().zip(&rows) {
            let slot = entry.0 as usize;
            next[slot] = if slot == 1 { pick } else { argmax(row) };
            at[slot] += 1;
        }
        next[0] = pick;
        at[0] += 1;
    }
    eprintln!(
        "dense fp8 cache (plan code {encoding}, {placed:?}): {rounds} prompt chunks and {STEPS} \
         steps of the twins equal; waits {waited:?}"
    );
    drop(host);
    executor::reset();
    read
}
