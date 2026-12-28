// =============================================================================
// File: host_tier_card_tests.rs
// Description: The one byte budget's pool with a host tier on the card (the memory plan's section 3.6b, ABI 50 plan role
//              kv-host-store): a context past what the card's budget backs keeps its oldest blocks in registered host pages
//              the kernels read over the link, and every row of its prompt chunks, batched decode steps and verify runs is the
//              all-resident run's bit for bit, on one card and on the tensor pair.
// Example: cargo test --release -p tenta-backend-amd --lib plugin::host_tier_card_tests -- --ignored --nocapture --test-threads=1
// =============================================================================

//! **The script** (two seats): seat 2 writes a short prompt, seat 1 a long one in chunks of 2,048; both decode together;
//! a verify run of four tokens on each, committed to its first; more decode together; seat 1's request ends, it is cut
//! to nothing and seat 2 decodes alone (the streaming contract of 2026-11-15: a seat that runs the card's budget dry
//! spills its own oldest unshared blocks below the first one its step writes into the host store, and only where that
//! is not enough the other seats' oldest, least recently used first, each below its own keep tail (the owner's plain
//! LRU rule); here the seat's own blocks are always enough, so no other seat's block moves; the store is registered
//! in chunks on demand). It runs twice on fresh loads of the 27B: once with every block on the card (the reference), once with a
//! host tier and the card's budget held to about one extent of every arena beside the seats' records, so the long prompt
//! and what follows make the seat that needs a block spill its own oldest ones to the store. Every row the two runs read is held equal bit for bit, the streamed run's
//! host tier is held to hold seat 1's oldest blocks while it lives (the tier is a prefix of the row), and the times of the
//! prompts and the decode steps are printed (diagnostic). On one card the streamed run's decode steps and verify runs read
//! the store prefix through the KV ring (`kernels::schedule::kv_stream`), FP8 and half-precision caches alike, on one
//! card and on the pair; prompts read it in place.

use super::async_card_tests::try_load_qwen_spanning;
use super::executor;
use super::vision_card_tests::{Host, Resident, argmax, path};
use std::time::{Duration, Instant};
use tenta_core_types::encoding_code::PLAN_FP8_E4M3;
use tenta_device::plugin::Status;
use tenta_device::plugin::hosting::{BackendAdapter, TrustedModelTransport};
use tenta_device::plugin::repr::RefusalReasonRepr;
use tenta_device::plugin::repr::{
    BatchedStepRepr, CommitVerifiedRepr, PrecisionRoleRepr, SeatImageRepr, TRANSFER_DONE,
    TRANSFER_FAILED, TRANSFER_KIND_EXPORT, TRANSFER_KIND_IMPORT, TRANSFER_PENDING,
    TransferSegmentRepr, TransferStateRepr, VerifyRunInput, precision_role as role,
};

/// The host tier the streamed run cuts: room for far more than the script moves there.
const HOST_STORE_BYTES: u64 = 8 << 30;

/// What one run read and how long its parts took.
struct Run {
    rows: Vec<Vec<f32>>,
    prompt: Duration,
    decode: Duration,
    decode_steps: usize,
    /// The steps of both seats together (the streamed seat's), and their time.
    decode_two: Duration,
    decode_two_steps: usize,
    /// `(passes streamed, layer blocks copied, bytes of P its banks hold)` of each card's KV ring.
    ring: Vec<Option<(u64, u64, u64)>>,
}

fn steps(
    host: &mut Host,
    text: &Resident,
    at: &[(u32, u32, u64)],
    vocabulary: usize,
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
    let mut rows = vec![vec![0.0_f32; vocabulary]; at.len()];
    let mut presence = vec![0_u8; at.len()];
    {
        let mut views: Vec<&mut [f32]> = rows.iter_mut().map(Vec::as_mut_slice).collect();
        if let Err(refused) =
            host.adapter
                .step_rows(text.executable, &seat, &entries, &mut views, &mut presence)
        {
            let record = host.adapter.refusal_reason(host.device).ok();
            rank_extents(text, "a refused step");
            panic!(
                "a batched step: {refused:?}: {:?}",
                record.as_ref().and_then(|record| record.text())
            );
        }
    }
    rows
}

#[allow(clippy::type_complexity)]
fn tier(
    text: &Resident,
    seat: usize,
) -> Vec<(
    Option<(usize, usize, u64, u64, u64)>,
    (usize, usize, usize),
    u64,
)> {
    executor::host_tier_for_a_test(text.model.0.raw, seat).expect("the cards' pools")
}

/// **Where a run keeps its blocks**: all on the card, past the card's budget in the host store read in
/// place, or in the host store read through the KV ring (decode steps and verify runs; one card, the FP8
/// cache).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Road {
    Resident,
    InPlace,
    Ring,
}

/// **The plan `tenta serve` sends for the 27B MXFP4 file at `auto`**: E4M3 prompt activations, prompt
/// attention and cache (`fp8_prompt_card_tests::served_plan`).
pub(super) fn served_fp8_plan() -> Vec<PrecisionRoleRepr> {
    let preferred =
        |id, code| PrecisionRoleRepr::request(id, PrecisionRoleRepr::PREFERRED, code, [0; 4]);
    vec![
        preferred(role::PROMPT_ACTIVATION, PLAN_FP8_E4M3),
        preferred(role::ATTENTION_QK, PLAN_FP8_E4M3),
        preferred(role::ATTENTION_PV, PLAN_FP8_E4M3),
        preferred(role::KV_CACHE_KEY, PLAN_FP8_E4M3),
        preferred(role::KV_CACHE_VALUE, PLAN_FP8_E4M3),
    ]
}

/// **One run of the script**: every road but [`Road::Resident`] cuts the host tier and holds the
/// budget; `fp8` loads with the served plan's FP8 cache, else the default half-precision one.
fn script(pair: bool, road: Road, fp8: bool, long: usize, qwen: &std::path::Path) -> Run {
    let streamed = road != Road::Resident;
    let _lock = executor::plugin_lock();
    executor::reset();
    super::resident::one_budget_for_tests::set(true);
    super::resident::kv_host_store_for_tests::set(if streamed { HOST_STORE_BYTES } else { 0 });
    crate::kernels::schedule::kv_stream::kv_ring_for_tests::set(road != Road::InPlace);
    let mut host = if pair {
        Host::open_pair()
    } else {
        Host::open()
    };
    if fp8 {
        host.plan = Some(served_fp8_plan());
    }
    let loaded = try_load_qwen_spanning(&mut host, qwen, 4, (long + 8_192) as u64, pair, 2_048);
    super::resident::one_budget_for_tests::set(false);
    super::resident::kv_host_store_for_tests::set(0);
    crate::kernels::schedule::kv_stream::kv_ring_for_tests::set(true);
    let (text, vocabulary, prompts) =
        loaded.unwrap_or_else(|(refusal, detail)| panic!("sealed: {refusal:?}: {detail}"));
    let workspace = host.seat(&text, 0);
    let ledger = executor::backend()
        .get_stage_ledger(&workspace, 0)
        .expect("the ledger");
    eprintln!(
        "host tier load ({road:?}, fp8 cache {fp8}): card_before={} weights={} weights_on_card={} \
         weights_in_host={} cache_on_card={} on_card_total={}",
        ledger.card_before,
        ledger.weights,
        ledger.weights_on_card,
        ledger.weights_in_host,
        ledger.cache_on_card,
        ledger.on_card_total
    );
    for slot in 0..3 {
        assert_eq!(
            host.adapter
                .acquire_seat(&workspace)
                .expect("an answer")
                .seat,
            slot
        );
    }
    let cards = tier(&text, 1);
    assert!(
        cards.iter().all(|(tier, ..)| tier.is_some() == streamed),
        "the host tier is cut exactly when asked: {:?}",
        cards.iter().map(|card| card.0).collect::<Vec<_>>()
    );
    // the budget held to one extent of every arena and a margin for the verify shadows (an extent
    // of every arena is a GiB, so the margin backs no second one)
    let held = if streamed {
        let keep = cards[0].2 + (512 << 20);
        executor::hold_budget_for_a_test(text.model.0.raw, Some(keep), &[]).expect("held")
    } else {
        Vec::new()
    };
    let long_prompt: Vec<u32> = prompts
        .iter()
        .flatten()
        .copied()
        .cycle()
        .take(long)
        .collect();
    let short_prompt: Vec<u32> = prompts
        .iter()
        .flatten()
        .copied()
        .cycle()
        .skip(7)
        .take(3_000)
        .collect();
    let mut rows = Vec::new();
    let mut next = [0_u32; 3];
    let mut at = [0_u64; 3];
    let started = Instant::now();
    host.fresh_seat(&text, 2, short_prompt.len() as u64 + 512);
    let row = host
        .prompt(&text, 2, &short_prompt, 2_048, vocabulary)
        .expect("the short prompt");
    next[2] = argmax(&row);
    at[2] = short_prompt.len() as u64;
    rows.push(row);
    host.fresh_seat(&text, 1, long_prompt.len() as u64 + 512);
    let row = host
        .prompt(&text, 1, &long_prompt, 2_048, vocabulary)
        .expect("the long prompt");
    next[1] = argmax(&row);
    at[1] = long_prompt.len() as u64;
    rows.push(row);
    let prompt = started.elapsed();
    if streamed {
        // the seat that ran the card dry spilled its own oldest blocks; seat 2 kept every block
        for (card, ((tier, (leading, in_host, blocks), _), (_, (_, short_host, _), _))) in
            tier(&text, 1).iter().zip(tier(&text, 2)).enumerate()
        {
            let (held, ..) = tier.expect("a host store");
            assert!(
                held > 0
                    && *in_host > 0
                    && leading == in_host
                    && in_host < blocks
                    && short_host == 0,
                "card {card}: the long prompt keeps its oldest blocks in the store and its newest on \
                 the card, and its own blocks were enough, so no other seat's block moved: {held} held \
                 there, the seat's first \
                 {leading} of {in_host} store blocks of {blocks}, seat 2's {short_host}"
            );
        }
    }
    let mut decode = Duration::ZERO;
    let mut decode_steps = 0;
    let mut decode_two = Duration::ZERO;
    let mut decode_two_steps = 0;
    let mut together = |host: &mut Host,
                        next: &mut [u32; 3],
                        at: &mut [u64; 3],
                        seats: &[u32],
                        count: usize,
                        rows: &mut Vec<Vec<f32>>| {
        for _ in 0..count {
            let entries: Vec<(u32, u32, u64)> = seats
                .iter()
                .map(|&slot| (slot, next[slot as usize], at[slot as usize]))
                .collect();
            let started = Instant::now();
            let answered = steps(host, &text, &entries, vocabulary);
            decode += started.elapsed();
            decode_steps += 1;
            if seats.len() > 1 {
                decode_two += started.elapsed();
                decode_two_steps += 1;
            }
            for (&slot, row) in seats.iter().zip(answered) {
                next[slot as usize] = argmax(&row);
                at[slot as usize] += 1;
                rows.push(row);
            }
        }
    };
    together(&mut host, &mut next, &mut at, &[1, 2], 40, &mut rows);
    // a verify run of four tokens on each seat, then one of sixteen (a DSpine round's width, which
    // the shared attention programs carry), each committed to its first
    for width in [4_usize, 16] {
        let runs: Vec<Vec<u32>> = [1_usize, 2]
            .iter()
            .map(|&slot| {
                std::iter::once(next[slot])
                    .chain((1..width as u32).map(|at| 110 * at))
                    .collect()
            })
            .collect();
        let inputs: Vec<VerifyRunInput<'_>> = [1_usize, 2]
            .iter()
            .zip(&runs)
            .map(|(&slot, tokens)| VerifyRunInput {
                slot: slot as u32,
                first_position: at[slot],
                tokens,
            })
            .collect();
        let mut verified = vec![vec![0.0_f32; vocabulary]; 2 * width];
        {
            let mut views: Vec<&mut [f32]> = verified.iter_mut().map(Vec::as_mut_slice).collect();
            host.adapter
                .verify_rows(text.executable, &workspace, &inputs, &mut views)
                .expect("verify_rows");
        }
        let commits: Vec<CommitVerifiedRepr> = [1_u32, 2]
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
        next[1] = argmax(&verified[0]);
        next[2] = argmax(&verified[width]);
        at[1] += 1;
        at[2] += 1;
        rows.extend(verified);
    }
    together(&mut host, &mut next, &mut at, &[1, 2], 40, &mut rows);
    // seat 1 cut to nothing: its store blocks go back to the store, and seat 2 decodes alone
    host.adapter
        .release_seat(&host.seat(&text, 1))
        .expect("the long request ends");
    host.adapter
        .truncate_seat(&host.seat(&text, 1), 0)
        .expect("cut to nothing");
    together(&mut host, &mut next, &mut at, &[2], 40, &mut rows);
    if streamed {
        for (card, (tier, (_, in_host, blocks), _)) in tier(&text, 2).iter().enumerate() {
            let (held, slots, bytes, spilled, chunks) = tier.expect("a host store");
            eprintln!(
                "card {card}: host store of {slots} blocks, {chunks} chunks registered ({bytes} bytes); \
                 {spilled} blocks spilled; {held} held there at the end, seat 2's {in_host} of {blocks}"
            );
            assert!(
                spilled > 0,
                "card {card}: the script spilled blocks to the store"
            );
            assert_eq!(
                held, *in_host,
                "card {card}: seat 1's store blocks went back with it, seat 2's are the store's"
            );
        }
        executor::hold_budget_for_a_test(text.model.0.raw, None, &held).expect("released");
    }
    let ring = executor::kv_ring_for_a_test(text.model.0.raw).expect("the cards' rings");
    for (card, ring) in ring.iter().enumerate() {
        eprintln!(
            "card {card} ({road:?}): kv ring (passes streamed, layer blocks copied, bytes of P): {ring:?}"
        );
    }
    if road == Road::Ring && !crate::diagnostics::dispatch_timing_on() {
        // one card cuts a ring from P beside its store, and its stepping passes stream through it
        // (a priced timing submits every dispatch alone and reads the store in place)
        assert!(
            ring.iter()
                .all(|ring| ring.is_some_and(|(passes, copied, _)| passes > 0 && copied > 0)),
            "the streamed run's decode and verify passes read the store through the ring: {ring:?}"
        );
    } else if road != Road::Ring {
        assert!(
            ring.iter().all(Option::is_none),
            "only the ring's road cuts a ring: {ring:?}"
        );
    }
    drop(host);
    executor::reset();
    Run {
        rows,
        prompt,
        decode,
        decode_steps,
        decode_two,
        decode_two_steps,
        ring,
    }
}

fn bit_equal(reference: &Run, other: &Run, name: &str) {
    assert_eq!(reference.rows.len(), other.rows.len());
    for (index, (a, b)) in reference.rows.iter().zip(&other.rows).enumerate() {
        assert!(
            a.iter().all(|value| value.is_finite()),
            "row {index} is finite"
        );
        assert!(
            a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits()),
            "row {index} of the {name} run differs from the resident run's"
        );
    }
}

fn line(name: &str, run: &Run) -> String {
    format!(
        "{name}: prompts {:?}, {} decode steps {:?} a step, the {} steps of both seats {:?} a step, ring {:?}",
        run.prompt,
        run.decode_steps,
        run.decode / run.decode_steps.max(1) as u32,
        run.decode_two_steps,
        run.decode_two / run.decode_two_steps.max(1) as u32,
        run.ring,
    )
}

/// **The roads of one configuration**: resident, then the host store read in place, then (one card,
/// the FP8 cache) the host store read through the KV ring; every row of every road the resident
/// road's bit for bit.
fn compare(pair: bool, fp8: bool, long: usize) {
    let qwen = path(
        "TENTA_QWEN38_MXFP4",
        tenta_test_models::path("bench/qwen38-27b-mxfp4-w4a4.gguf"),
    );
    let resident = script(pair, Road::Resident, fp8, long, &qwen);
    let in_place = script(pair, Road::InPlace, fp8, long, &qwen);
    bit_equal(&resident, &in_place, "in-place");
    let ring = Some(script(pair, Road::Ring, fp8, long, &qwen));
    if let Some(ring) = ring.as_ref() {
        bit_equal(&resident, ring, "ring");
    }
    eprintln!(
        "host tier ({}, {} cache): {} rows equal; prompts {long} + 3000 tokens [diagnostic]",
        if pair { "pair" } else { "one card" },
        if fp8 { "fp8" } else { "f16" },
        resident.rows.len(),
    );
    eprintln!("  {}", line("resident", &resident));
    eprintln!("  {}", line("in place", &in_place));
    if let Some(ring) = ring.as_ref() {
        eprintln!("  {}", line("ring", ring));
    }
}

/// **One card**: the served 27B MXFP4 file; one extent of every arena is about 16K positions.
#[test]
#[ignore = "opens /dev/kfd and needs qwen38-27b-mxfp4-w4a4.gguf (TENTA_QWEN38_MXFP4)"]
fn a_context_past_the_card_reads_its_oldest_blocks_from_host_memory_with_the_same_rows() {
    compare(false, false, 24_000);
}

/// **One card, the served FP8 cache**: the decode steps and verify runs read the store's oldest
/// slices through the KV ring, every row the resident run's and the in-place run's.
#[test]
#[ignore = "opens /dev/kfd and needs qwen38-27b-mxfp4-w4a4.gguf (TENTA_QWEN38_MXFP4)"]
fn a_context_past_the_card_streams_its_oldest_blocks_through_the_kv_ring_with_the_same_rows() {
    // an FP8 block is half a half-precision one: one extent of every arena is about 32K positions
    compare(false, true, 40_000);
}

/// **The tensor pair**: every rank moves the same blocks of its own key heads; one extent of every
/// arena is about 32K positions a rank.
#[test]
#[ignore = "opens /dev/kfd on both cards and needs qwen38-27b-mxfp4-w4a4.gguf (TENTA_QWEN38_MXFP4)"]
fn a_context_past_the_card_reads_its_oldest_blocks_from_host_memory_with_the_same_rows_on_the_pair()
{
    compare(true, false, 40_000);
}

/// **The tensor pair, the served FP8 cache**: resident, in place and through each rank's KV ring; one
/// extent of every arena is about 64K positions a rank.
#[test]
#[ignore = "opens /dev/kfd on both cards and needs qwen38-27b-mxfp4-w4a4.gguf (TENTA_QWEN38_MXFP4)"]
fn a_context_past_the_card_reads_its_oldest_fp8_blocks_from_host_memory_with_the_same_rows_on_the_pair()
 {
    compare(true, true, 72_000);
}

/// **Diagnostic: what each program costs on one card, resident against spilled** (the in-place reads'
/// price by program): the same script with the backend's dispatch timing on (`--diagnostics
/// dispatch-timing`'s instrument), whose sums each engine prints as it drops. Serialized dispatches, so
/// its times are no measure of a step; only the programs' shares are read.
#[test]
#[ignore = "diagnostic; opens /dev/kfd and needs qwen38-27b-mxfp4-w4a4.gguf (TENTA_QWEN38_MXFP4)"]
fn diagnostic_the_programs_a_spilled_context_pays_for_on_one_card() {
    crate::diagnostics::dispatch_timing();
    compare(false, false, 24_000);
}

/// **The same diagnostic with the streamed run first**: whether the second load of the process
/// finds the first one's card memory given back (a weight fit read before the release would put
/// weights in host memory and slow whichever run is second).
#[test]
#[ignore = "diagnostic; opens /dev/kfd and needs qwen38-27b-mxfp4-w4a4.gguf (TENTA_QWEN38_MXFP4)"]
fn diagnostic_the_streamed_run_first_on_one_card() {
    let qwen = path(
        "TENTA_QWEN38_MXFP4",
        tenta_test_models::path("bench/qwen38-27b-mxfp4-w4a4.gguf"),
    );
    let streamed = script(false, Road::InPlace, false, 24_000, &qwen);
    let resident = script(false, Road::Resident, false, 24_000, &qwen);
    eprintln!(
        "host tier (one card, streamed first): prompts: streamed {:?}, resident {:?}; decode: \
         streamed {:?} a step, resident {:?} a step [diagnostic]",
        streamed.prompt,
        resident.prompt,
        streamed.decode / streamed.decode_steps.max(1) as u32,
        resident.decode / resident.decode_steps.max(1) as u32,
    );
}

/// **Review M1's condition, one run of it**: seat 2 writes a prompt of 510 tokens (its 32 blocks), seat 1 a
/// long one that fills the card; on the streamed roads every promise is cut to what its seat holds and every
/// free card block is mapped to the idle seat 0, so seat 2's verify run of 16 rows from position 510 (mapped
/// through its last row, block 32) spills seat 2's own 32 blocks, the block its first two rows write in among
/// them. Answers the verify rows and seat 2's next eight steps.
fn verify_over_a_spilled_first_block(
    road: Road,
    pair: bool,
    fp8: bool,
    qwen: &std::path::Path,
) -> Vec<Vec<f32>> {
    // one extent of every arena: about 32K positions on one card, 64K on a pair rank (half that
    // under the half-precision cache)
    let long: usize = match (pair, fp8) {
        (true, true) => 72_000,
        (false, true) | (true, false) => 40_000,
        (false, false) => 24_000,
    };
    const SHORT: usize = 510;
    let streamed = road != Road::Resident;
    let _lock = executor::plugin_lock();
    executor::reset();
    super::resident::one_budget_for_tests::set(true);
    super::resident::kv_host_store_for_tests::set(if streamed { HOST_STORE_BYTES } else { 0 });
    crate::kernels::schedule::kv_stream::kv_ring_for_tests::set(road != Road::InPlace);
    let mut host = if pair {
        Host::open_pair()
    } else {
        Host::open()
    };
    if fp8 {
        host.plan = Some(served_fp8_plan());
    }
    let loaded = try_load_qwen_spanning(&mut host, qwen, 4, (long + 8_192) as u64, pair, 2_048);
    super::resident::one_budget_for_tests::set(false);
    super::resident::kv_host_store_for_tests::set(0);
    crate::kernels::schedule::kv_stream::kv_ring_for_tests::set(true);
    let (text, vocabulary, prompts) =
        loaded.unwrap_or_else(|(refusal, detail)| panic!("sealed: {refusal:?}: {detail}"));
    let workspace = host.seat(&text, 0);
    for slot in 0..3 {
        assert_eq!(
            host.adapter
                .acquire_seat(&workspace)
                .expect("an answer")
                .seat,
            slot
        );
    }
    let held = if streamed {
        let keep = tier(&text, 1)[0].2 + (512 << 20);
        executor::hold_budget_for_a_test(text.model.0.raw, Some(keep), &[]).expect("held")
    } else {
        Vec::new()
    };
    let tokens = |skip: usize, take: usize| -> Vec<u32> {
        prompts
            .iter()
            .flatten()
            .copied()
            .cycle()
            .skip(skip)
            .take(take)
            .collect()
    };
    let (short, long_prompt) = (tokens(7, SHORT), tokens(0, long));
    host.fresh_seat(&text, 2, SHORT as u64);
    let row = host
        .prompt(&text, 2, &short, 2_048, vocabulary)
        .expect("the short prompt");
    let mut next = argmax(&row);
    let mut at = SHORT as u64;
    host.fresh_seat(&text, 1, long as u64);
    host.prompt(&text, 1, &long_prompt, 2_048, vocabulary)
        .expect("the long prompt");
    let (_, (_, _, short_blocks), _) = tier(&text, 2)[0];
    eprintln!("m1 ({road:?}): seat 2 holds {short_blocks} blocks after its prompt of {SHORT}");
    if streamed {
        // no promise outstanding, then no free card block: seat 2's next block is made by its own spill
        for (slot, positions) in [(1_u32, long as u64), (2, SHORT as u64)] {
            host.adapter
                .reserve_seat(&host.seat(&text, slot), positions)
                .expect("the promise cut to what the seat holds");
        }
        let drained = executor::drain_free_kv_blocks_for_a_test(text.model.0.raw, 0)
            .expect("the free blocks mapped to seat 0");
        eprintln!("m1 ({road:?}): free card blocks before and after the drain {drained:?}");
        assert!(drained.iter().all(|(_, after)| *after == 0), "{drained:?}");
    }
    let mut rows = Vec::new();
    let run: Vec<u32> = std::iter::once(next)
        .chain((1..16_u32).map(|at| 110 * at))
        .collect();
    let inputs = [VerifyRunInput {
        slot: 2,
        first_position: at,
        tokens: &run,
    }];
    let mut verified = vec![vec![0.0_f32; vocabulary]; run.len()];
    {
        let mut views: Vec<&mut [f32]> = verified.iter_mut().map(Vec::as_mut_slice).collect();
        host.adapter
            .verify_rows(text.executable, &workspace, &inputs, &mut views)
            .expect("verify_rows");
    }
    if streamed {
        for (card, (_, (leading, in_host, blocks), _)) in tier(&text, 2).into_iter().enumerate() {
            eprintln!(
                "m1 ({road:?}): card {card}: after the verify's mapping seat 2's first {leading} of \
                 {blocks} blocks are in the store ({in_host} there); its run writes from block {}",
                at as usize / 16
            );
            assert!(
                leading > at as usize / 16,
                "the condition: the block the verify run first writes in is a store block at the pass"
            );
        }
    }
    host.adapter
        .commit_verified(
            &workspace,
            &[CommitVerifiedRepr {
                struct_size: std::mem::size_of::<CommitVerifiedRepr>(),
                slot: 2,
                reserved: 0,
                kept: 1,
            }],
        )
        .expect("the commit");
    next = argmax(&verified[0]);
    at += 1;
    rows.extend(verified);
    for _ in 0..8 {
        let row = steps(&mut host, &text, &[(2, next, at)], vocabulary)
            .pop()
            .expect("a row");
        next = argmax(&row);
        at += 1;
        rows.push(row);
    }
    let ring = executor::kv_ring_for_a_test(text.model.0.raw).expect("the cards' rings");
    eprintln!("m1 ({road:?}): kv ring {ring:?}");
    if streamed {
        executor::hold_budget_for_a_test(text.model.0.raw, None, &held).expect("released");
    }
    drop(host);
    executor::reset();
    rows
}

/// **Review M1 on the card** (the FP8 cache: the half cache's ring span stops at least one whole slice,
/// 4,096 positions or more, short of a row's reach, so it never holds a position a run writes; its
/// cut is the same `place_seats` bound): a verify run whose first written block is a store block at the pass reads
/// its own rows' keys, through the KV ring as in place, every row the resident run's bit for bit (the
/// ring stages no block the pass writes).
fn verify_over_a_spilled_first_block_on(pair: bool, fp8: bool) {
    let qwen = path(
        "TENTA_QWEN38_MXFP4",
        tenta_test_models::path("bench/qwen38-27b-mxfp4-w4a4.gguf"),
    );
    let resident = verify_over_a_spilled_first_block(Road::Resident, pair, fp8, &qwen);
    let in_place = verify_over_a_spilled_first_block(Road::InPlace, pair, fp8, &qwen);
    let ring = verify_over_a_spilled_first_block(Road::Ring, pair, fp8, &qwen);
    let differing = |other: &[Vec<f32>]| -> Vec<usize> {
        resident
            .iter()
            .zip(other)
            .enumerate()
            .filter(|(_, (a, b))| {
                a.iter()
                    .zip(b.iter())
                    .any(|(a, b)| a.to_bits() != b.to_bits())
            })
            .map(|(index, _)| index)
            .collect()
    };
    let (in_place_differ, ring_differ) = (differing(&in_place), differing(&ring));
    eprintln!(
        "m1 ({}, {} cache): {} rows; differing from resident: in place {in_place_differ:?}, ring {ring_differ:?}",
        if pair { "pair" } else { "one card" },
        if fp8 { "fp8" } else { "f16" },
        resident.len()
    );
    assert!(resident.iter().flatten().all(|value| value.is_finite()));
    assert!(
        in_place_differ.is_empty(),
        "the in-place road reads its own rows"
    );
    assert!(ring_differ.is_empty(), "the ring road reads its own rows");
}

/// One card.
#[test]
#[ignore = "opens /dev/kfd and needs qwen38-27b-mxfp4-w4a4.gguf (TENTA_QWEN38_MXFP4)"]
fn a_verify_run_over_a_spilled_first_block_reads_its_own_rows_through_the_kv_ring() {
    verify_over_a_spilled_first_block_on(false, true);
}

/// **The half cache over a short seat's spilled first blocks** (the F16 review's H1): the same script
/// under the half-precision cache, where seat 2's rows reach fewer than 8,192 positions (one slice):
/// its store prefix gives no ring span, so the pass stages nothing and reads in place; the rows equal
/// the resident run's on every road.
#[test]
#[ignore = "opens /dev/kfd and needs qwen38-27b-mxfp4-w4a4.gguf (TENTA_QWEN38_MXFP4)"]
fn a_short_seat_over_its_spilled_first_f16_blocks_reads_in_place_with_the_same_rows() {
    verify_over_a_spilled_first_block_on(false, false);
}

/// The same on the tensor pair.
#[test]
#[ignore = "opens /dev/kfd on both cards and needs qwen38-27b-mxfp4-w4a4.gguf (TENTA_QWEN38_MXFP4)"]
fn a_short_seat_over_its_spilled_first_f16_blocks_reads_in_place_with_the_same_rows_on_the_pair() {
    verify_over_a_spilled_first_block_on(true, false);
}

/// The tensor pair: every rank spills the same blocks of its own key heads.
#[test]
#[ignore = "opens /dev/kfd on both cards and needs qwen38-27b-mxfp4-w4a4.gguf (TENTA_QWEN38_MXFP4)"]
fn a_verify_run_over_a_spilled_first_block_reads_its_own_rows_through_the_kv_ring_on_the_pair() {
    verify_over_a_spilled_first_block_on(true, true);
}

/// **A refused segment of a streamed pass leaves no copy spinning** (the pair slice's review M1 and M2,
/// one card): with the long prompt's oldest blocks in the store, a batched step whose fourth segment
/// is refused before it is published (a scripted failure) fails within a bounded time, its copies
/// released (every gate opened, the consumed signals past their armed value), and the ring is given up:
/// the next streamed pass reads in place, and the model unloads at once.
#[test]
#[ignore = "opens /dev/kfd and needs qwen38-27b-mxfp4-w4a4.gguf (TENTA_QWEN38_MXFP4)"]
fn a_refused_segment_gives_the_kv_ring_up_without_a_spinning_copy() {
    use crate::kernels::schedule::kv_stream::kv_ring_for_tests;
    const LONG: usize = 40_000;
    let qwen = path(
        "TENTA_QWEN38_MXFP4",
        tenta_test_models::path("bench/qwen38-27b-mxfp4-w4a4.gguf"),
    );
    let _lock = executor::plugin_lock();
    executor::reset();
    super::resident::one_budget_for_tests::set(true);
    super::resident::kv_host_store_for_tests::set(HOST_STORE_BYTES);
    let mut host = Host::open();
    host.plan = Some(served_fp8_plan());
    let loaded = try_load_qwen_spanning(&mut host, &qwen, 4, (LONG + 8_192) as u64, false, 2_048);
    super::resident::one_budget_for_tests::set(false);
    super::resident::kv_host_store_for_tests::set(0);
    let (text, vocabulary, prompts) =
        loaded.unwrap_or_else(|(refusal, detail)| panic!("sealed: {refusal:?}: {detail}"));
    let workspace = host.seat(&text, 0);
    for slot in 0..3 {
        assert_eq!(
            host.adapter
                .acquire_seat(&workspace)
                .expect("an answer")
                .seat,
            slot
        );
    }
    let keep = tier(&text, 1)[0].2 + (512 << 20);
    let held = executor::hold_budget_for_a_test(text.model.0.raw, Some(keep), &[]).expect("held");
    let long: Vec<u32> = prompts
        .iter()
        .flatten()
        .copied()
        .cycle()
        .take(LONG)
        .collect();
    host.fresh_seat(&text, 1, LONG as u64 + 512);
    let row = host
        .prompt(&text, 1, &long, 2_048, vocabulary)
        .expect("the long prompt");
    let (mut next, mut at) = (argmax(&row), LONG as u64);
    for _ in 0..2 {
        let row = steps(&mut host, &text, &[(1, next, at)], vocabulary)
            .pop()
            .expect("a row");
        next = argmax(&row);
        at += 1;
    }
    let ring = executor::kv_ring_for_a_test(text.model.0.raw).expect("the ring");
    assert!(
        ring[0].is_some_and(|(passes, ..)| passes >= 2),
        "the steps stream: {ring:?}"
    );
    kv_ring_for_tests::fail_segment(Some(3));
    let started = Instant::now();
    let failed = {
        let seat = host.seat(&text, 0);
        let entries = [BatchedStepRepr {
            struct_size: std::mem::size_of::<BatchedStepRepr>(),
            slot: 1,
            token: next,
            position: at,
        }];
        let mut rows = [vec![0.0_f32; vocabulary]];
        let mut presence = [0_u8; 1];
        let mut views: Vec<&mut [f32]> = rows.iter_mut().map(Vec::as_mut_slice).collect();
        host.adapter
            .step_rows(text.executable, &seat, &entries, &mut views, &mut presence)
    };
    let failed_in = started.elapsed();
    kv_ring_for_tests::fail_segment(None);
    eprintln!("refused segment: the step answered {failed:?} in {failed_in:?}");
    assert!(failed.is_err(), "the refused segment fails the step");
    assert!(failed_in < Duration::from_secs(5), "{failed_in:?}");
    let ring = executor::kv_ring_for_a_test(text.model.0.raw).expect("the ring");
    assert!(ring[0].is_none(), "the failed ring is given up: {ring:?}");
    executor::hold_budget_for_a_test(text.model.0.raw, None, &held).expect("released");
    let started = Instant::now();
    drop(host);
    executor::reset();
    let unloaded = started.elapsed();
    eprintln!("refused segment: unloaded in {unloaded:?}");
    assert!(unloaded < Duration::from_secs(30), "{unloaded:?}");
}

/// The device's last group 39 record: its code and its detail.
fn last_record(host: &mut Host) -> (u32, String) {
    let record = host
        .adapter
        .refusal_reason(host.device)
        .expect("the device's reason");
    (record.code, record.text().unwrap_or("").to_owned())
}

/// **An attach of `handle`, which nobody published, into the empty `slot`**: a miss answered 0 that
/// leaves its own record (`other`, naming the handle), so a later word's record is told apart from it.
fn attach_absent(host: &mut Host, text: &Resident, slot: u32, handle: u64) {
    let attached = host
        .adapter
        .attach_prefix(&share(host, text, slot, handle, 2_048))
        .expect("an attach of an absent handle answers OK");
    assert_eq!(attached, 0, "nothing attaches");
    let (code, detail) = last_record(host);
    assert_eq!(code, RefusalReasonRepr::OTHER, "{detail}");
    assert_eq!(
        detail,
        format!(
            "the import missed: no prefix this request may attach is held under handle {handle} \
             for 2048 positions"
        )
    );
}

/// The positions of the prefix script's long prompt: twenty prompt passes of 2,048 (the snapshot grid), past one
/// extent of every arena under the FP8 cache (about 32K positions), so its oldest blocks are in the store.
const PREFIX_LONG: usize = 40_960;

/// The steps each seat of the prefix script takes after its prompt, its attach or its import.
const PREFIX_STEPS: usize = 8;

/// **A share of `slot`'s prefix of `positions` under `handle`**, scoped to every request.
pub(super) fn share(
    host: &Host,
    text: &Resident,
    slot: u32,
    handle: u64,
    positions: u64,
) -> tenta_device::plugin::repr::PrefixShareRepr {
    let seat = host.seat(text, slot);
    tenta_device::plugin::repr::PrefixShareRepr {
        struct_size: std::mem::size_of::<tenta_device::plugin::repr::PrefixShareRepr>(),
        security: seat.security,
        device_incarnation: seat.device_incarnation,
        model: seat.model,
        workspace: seat.workspace,
        slot,
        scope: tenta_device::plugin::repr::PrefixShareRepr::SCOPE_ALL,
        handle,
        positions,
        owner_tenant: 1,
        owner_context: 1,
    }
}

/// A group 30 window of `share`.
pub(super) fn transfer(
    share: tenta_device::plugin::repr::PrefixShareRepr,
    offset: u64,
    image_bytes: u64,
) -> tenta_device::plugin::repr::PrefixTransferRepr {
    tenta_device::plugin::repr::PrefixTransferRepr {
        struct_size: std::mem::size_of::<tenta_device::plugin::repr::PrefixTransferRepr>(),
        share,
        offset,
        image_bytes,
    }
}

/// `count` single steps of `slot` from `token` at `position`, each next token its row's argmax.
fn walk(
    host: &mut Host,
    text: &Resident,
    slot: u32,
    (mut token, mut position): (u32, u64),
    vocabulary: usize,
    count: usize,
) -> Vec<Vec<f32>> {
    let mut rows = Vec::with_capacity(count);
    for _ in 0..count {
        let row = steps(host, text, &[(slot, token, position)], vocabulary)
            .pop()
            .expect("a row");
        token = argmax(&row);
        position += 1;
        rows.push(row);
    }
    rows
}

/// **Exports the handle `handle` (shared from `slot`) in the host's windows**, timed, and holds the image to the copy program's
/// reference read of the same blocks and pages (the image before the staging banks, the async tier-move design's A0):
/// byte for byte the same image. Answers the image.
fn export_and_check(host: &mut Host, text: &Resident, (slot, handle): (u32, u64)) -> Vec<u8> {
    export_and_check_of(host, text, (slot, handle), PREFIX_LONG as u64)
}

/// [`export_and_check`] of a handle of `positions` positions.
fn export_and_check_of(
    host: &mut Host,
    text: &Resident,
    (slot, handle): (u32, u64),
    positions: u64,
) -> Vec<u8> {
    let exported = share(host, text, slot, handle, positions);
    let size = host
        .adapter
        .export_prefix(&transfer(exported, 0, 0), &mut [])
        .expect("the size query");
    assert!(
        size > 2 * crate::kernels::transfer::TRANSFER_STAGING_BYTES,
        "an image of {size} bytes runs through both banks several times"
    );
    // the destination's pages touched before the clock starts, as the host's reused window is
    let mut image = vec![1_u8; size as usize];
    let started = Instant::now();
    let bytes = host
        .adapter
        .export_prefix(&transfer(exported, 0, 0), &mut [])
        .expect("the export query");
    assert_eq!(bytes, size, "the prefix exports");
    let window = tenta_device::plugin::repr::PREFIX_TRANSFER_WINDOW_BYTES as u64;
    let mut offset = 0;
    while offset < bytes {
        let length = window.min(bytes - offset);
        let read = host
            .adapter
            .export_prefix(
                &transfer(exported, offset, bytes),
                &mut image[offset as usize..(offset + length) as usize],
            )
            .expect("an export window");
        assert_eq!(read, bytes);
        offset += length;
    }
    let seconds = started.elapsed().as_secs_f64();
    eprintln!(
        "prefix: exported {bytes} bytes in {seconds:.3} s ({:.2} GB/s)",
        bytes as f64 / seconds / 1e9
    );
    let reference = executor::reference_image_for_a_test(text.model.0.raw, exported.handle)
        .expect("the reference read");
    assert_eq!(reference.len(), image.len(), "the image's length");
    let first = image
        .iter()
        .zip(&reference)
        .position(|(banked, read)| banked != read);
    assert!(
        first.is_none(),
        "the banks' image differs from the copy program's read from byte {first:?}"
    );
    image
}

/// **Imports `image` into the empty seat `slot` under `handle` in the host's windows**, timed; the import lands at the prefix's
/// positions.
fn import_whole(host: &mut Host, text: &Resident, (slot, handle): (u32, u64), image: &[u8]) {
    import_whole_of(host, text, (slot, handle), PREFIX_LONG as u64, image);
}

/// [`import_whole`] of an image of `positions` positions.
fn import_whole_of(
    host: &mut Host,
    text: &Resident,
    (slot, handle): (u32, u64),
    positions: u64,
    image: &[u8],
) {
    let imported = share(host, text, slot, handle, positions);
    let bytes = image.len() as u64;
    let window = tenta_device::plugin::repr::PREFIX_TRANSFER_WINDOW_BYTES as u64;
    let started = Instant::now();
    let mut offset = 0;
    let mut answered = 0;
    while offset < bytes {
        let length = window.min(bytes - offset);
        answered = host
            .adapter
            .import_prefix(
                &transfer(imported, offset, bytes),
                &image[offset as usize..(offset + length) as usize],
            )
            .expect("an import window");
        offset += length;
    }
    let seconds = started.elapsed().as_secs_f64();
    eprintln!(
        "prefix: imported {bytes} bytes in {seconds:.3} s ({:.2} GB/s)",
        bytes as f64 / seconds / 1e9
    );
    assert_eq!(answered, imported.positions, "the import lands");
}

/// **The prefix moved whole** (no host store, the served FP8 cache): seat 1 writes a prompt of [`PREFIX_LONG`]
/// positions, its prefix is published with its snapshot and the seat cut to nothing; the prefix is exported in
/// windows through the cards' staging banks (held to the copy program's read byte for byte), dropped (a demotion),
/// imported into seat 0 and refused at an out-of-order window (the seat then holds nothing on any card), and
/// imported again whole into the empty seat 0, which steps the cold run's tokens. Answers the prompt row and seat 0's steps, as
/// [`prefix_over_the_store`]'s resident road answers the prompt row and seat 1's.
fn prefix_moved_whole(pair: bool, mover: Mover, qwen: &std::path::Path) -> Vec<Vec<f32>> {
    let _lock = executor::plugin_lock();
    executor::reset();
    super::resident::one_budget_for_tests::set(true);
    let mut host = if pair {
        Host::open_pair()
    } else {
        Host::open()
    };
    host.plan = Some(served_fp8_plan());
    let loaded = try_load_qwen_spanning(
        &mut host,
        qwen,
        4,
        (PREFIX_LONG + 8_192) as u64,
        pair,
        2_048,
    );
    super::resident::one_budget_for_tests::set(false);
    let (text, vocabulary, prompts) =
        loaded.unwrap_or_else(|(refusal, detail)| panic!("sealed: {refusal:?}: {detail}"));
    let workspace = host.seat(&text, 0);
    for slot in 0..3 {
        assert_eq!(
            host.adapter
                .acquire_seat(&workspace)
                .expect("an answer")
                .seat,
            slot
        );
    }
    host.adapter
        .set_snapshot_budget(&workspace, 4 << 30)
        .expect("the snapshot budget");
    rank_extents(&text, "loaded");
    let long: Vec<u32> = prompts
        .iter()
        .flatten()
        .copied()
        .cycle()
        .take(PREFIX_LONG)
        .collect();
    host.fresh_seat(&text, 1, PREFIX_LONG as u64 + 64);
    let row = host
        .prompt(&text, 1, &long, 2_048, vocabulary)
        .expect("the long prompt");
    rank_extents(&text, "after the long prompt");
    let first = (argmax(&row), PREFIX_LONG as u64);
    let published = host
        .adapter
        .publish_prefix(&share(&host, &text, 1, 1, PREFIX_LONG as u64))
        .expect("publish_prefix");
    assert_eq!(published, 1, "the prefix publishes");
    host.adapter
        .release_seat(&host.seat(&text, 1))
        .expect("the request ends");
    host.adapter
        .truncate_seat(&host.seat(&text, 1), 0)
        .expect("cut to nothing");
    rank_extents(&text, "seat 1 cut to nothing");
    if mover == Mover::Async {
        let rows =
            prefix_moved_asynchronously(&mut host, &text, (row, first), vocabulary, &prompts);
        drop(host);
        executor::reset();
        return rows;
    }
    if mover == Mover::AsyncWindows {
        let rows = prefix_imported_in_windows(&mut host, &text, (row, first), vocabulary, &prompts);
        drop(host);
        executor::reset();
        return rows;
    }
    if mover == Mover::AsyncRefusedOnCardOne {
        import_refused_on_card_one(&mut host, &text);
        drop(host);
        executor::reset();
        return vec![row];
    }
    let image = export_and_check(&mut host, &text, (1, 1));
    // a second export of the same handle through the same banks is the same image
    let again = export_and_check(&mut host, &text, (1, 1));
    assert!(again == image, "a second export is the same image");
    // demoted: the handle goes, its blocks with it, and the image comes back into the empty seat 0
    host.adapter
        .drop_prefix(&share(&host, &text, 0, 1, 0))
        .expect("drop_prefix");
    // **a refused window rolls the import back** (review L8): the first window maps seat 0 on every card, a window
    // out of order is refused, and the seat then holds nothing on any card
    let window = tenta_device::plugin::repr::PREFIX_TRANSFER_WINDOW_BYTES;
    let rolled = share(&host, &text, 0, 2, PREFIX_LONG as u64);
    let size = image.len() as u64;
    let first_window = host
        .adapter
        .import_prefix(&transfer(rolled, 0, size), &image[..window])
        .expect("the first window");
    assert_eq!(first_window, 0, "a first window answers 0");
    let mapped: Vec<usize> = tier(&text, 0).iter().map(|card| card.1.2).collect();
    eprintln!("prefix: the first window mapped {mapped:?} blocks of seat 0, card by card");
    assert!(
        mapped.iter().all(|blocks| *blocks > 0),
        "the first window maps the seat on every card"
    );
    assert!(
        host.adapter
            .import_prefix(
                &transfer(rolled, 2 * window as u64, size),
                &image[2 * window..3 * window],
            )
            .is_err(),
        "a window out of order is refused"
    );
    let left: Vec<usize> = tier(&text, 0).iter().map(|card| card.1.2).collect();
    assert!(
        left.iter().all(|blocks| *blocks == 0),
        "the refused import left seat 0 holding {left:?}"
    );
    // **a group 30 miss leaves its own record** (no room: `other`), answered at the window that
    // completes its image: an image of one page is not this model's for its positions; and an attach
    // of a handle nobody holds leaves its own
    attach_absent(&mut host, &text, 0, 77);
    let page = 4_096_usize;
    let missed = host
        .adapter
        .import_prefix(&transfer(rolled, 0, page as u64), &image[..page])
        .expect("a miss answers OK");
    assert_eq!(missed, 0, "an image that is not this model's misses");
    let (code, detail) = last_record(&mut host);
    assert_eq!(code, RefusalReasonRepr::OTHER, "{detail}");
    assert!(detail.starts_with("the import missed: "), "{detail}");
    import_whole(&mut host, &text, (0, 2), &image);
    // **an image into a seat that is not empty is the caller's `INVALID`, recorded with no room**, and
    // the seat keeps every position (its steps below are the cold run's)
    let held = host
        .adapter
        .import_prefix(
            &transfer(share(&host, &text, 0, 3, PREFIX_LONG as u64), 0, size),
            &image[..window],
        )
        .expect_err("seat 0 holds positions");
    assert_eq!(held.status(), Status::INVALID, "{held:?}");
    assert_eq!(
        last_record(&mut host),
        (
            RefusalReasonRepr::OTHER,
            "the import was refused: an image is imported into a seat that holds positions"
                .to_owned()
        )
    );
    host.adapter
        .reserve_seat(&host.seat(&text, 0), PREFIX_LONG as u64 + 64)
        .expect("the promise");
    let mut rows = vec![row];
    rows.extend(walk(&mut host, &text, 0, first, vocabulary, PREFIX_STEPS));
    drop(host);
    executor::reset();
    rows
}

/// **The rows of a moved prefix are the cold run's** (`moved` the prompt row and the imported seat's steps).
fn moved_rows_are_cold(cold: &[Vec<f32>], moved: &[Vec<f32>]) {
    assert_eq!(cold.len(), 1 + PREFIX_STEPS);
    assert_eq!(moved.len(), 1 + PREFIX_STEPS);
    assert!(cold.iter().flatten().all(|value| value.is_finite()));
    let equal = |a: &[f32], b: &[f32]| a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits());
    assert!(equal(&cold[0], &moved[0]), "the prompt row");
    let differing: Vec<usize> = (0..PREFIX_STEPS)
        .filter(|&step| !equal(&cold[1 + step], &moved[1 + step]))
        .collect();
    eprintln!("prefix: the imported seat's steps differing from the cold run's: {differing:?}");
    assert!(
        differing.is_empty(),
        "the imported seat steps the cold run's rows"
    );
}

/// **Whether a pair's ranks back their key/value extents apart** (a reading;
/// `amd-storeless-import-backing-20261121.md`): since ADR-0069 slice 2b-6 it asserts they do not. The
/// group has one `P`, but each rank backs from its own card's `budget_free` (what else that card maps
/// inside `P`, or a hold: in this load card 1's reads 33,554,432 B more than card 0's), and before
/// ADR-0069 slice 2b-6 (the decided change b) nothing held a rank to what another can back.
/// Card 1's budget is held to what it has backed, as a card whose `budget_free` is spent, and seat 0
/// is promised 4,096 positions on the group: card 0 backs the extents the promise lacks, card 1
/// cannot, the group refuses and card 0's grant is put back (`reserve_on_every_stage`); then the hold
/// is given back and the same promise asked again. Every point prints `tenta rank_extents`, and the
/// promise's times are printed.
#[test]
#[ignore = "opens /dev/kfd on both cards and needs qwen38-27b-mxfp4-w4a4.gguf (TENTA_QWEN38_MXFP4)"]
fn diagnostic_a_pairs_ranks_back_extents_apart_where_one_ranks_budget_is_spent() {
    let qwen = path(
        "TENTA_QWEN38_MXFP4",
        tenta_test_models::path("bench/qwen38-27b-mxfp4-w4a4.gguf"),
    );
    let _lock = executor::plugin_lock();
    executor::reset();
    super::resident::one_budget_for_tests::set(true);
    let mut host = Host::open_pair();
    host.plan = Some(served_fp8_plan());
    let loaded = try_load_qwen_spanning(&mut host, &qwen, 4, 16_384, true, 2_048);
    super::resident::one_budget_for_tests::set(false);
    let (text, ..) =
        loaded.unwrap_or_else(|(refusal, detail)| panic!("sealed: {refusal:?}: {detail}"));
    let workspace = host.seat(&text, 0);
    host.adapter.acquire_seat(&workspace).expect("an answer");
    let raw = text.model.0.raw;
    let first = rank_extents(&text, "loaded");
    let held = executor::hold_budget_on_card_for_a_test(raw, 1, 0).expect("card 1 held");
    let seat = host.seat(&text, 0);
    let started = Instant::now();
    let refused = host
        .adapter
        .reserve_seat(&seat, 4_096)
        .expect("an answer")
        .granted;
    let refused_ms = started.elapsed().as_secs_f64() * 1e3;
    let apart = rank_extents(
        &text,
        &format!(
            "a promise card 1's spent budget cannot back granted={refused} ms={refused_ms:.2}"
        ),
    );
    executor::hold_budget_for_a_test(raw, None, &[0, held]).expect("released");
    let started = Instant::now();
    let granted = host
        .adapter
        .reserve_seat(&seat, 4_096)
        .expect("an answer")
        .granted;
    let granted_ms = started.elapsed().as_secs_f64() * 1e3;
    let again = rank_extents(
        &text,
        &format!(
            "the same promise with card 1's budget given back granted={granted} ms={granted_ms:.2}"
        ),
    );
    eprintln!(
        "tenta rank_divergence loaded_agree={first} refused_promise_agree={apart} \
         granted_promise_agree={again} held_on_card_1={held}"
    );
    // **after ADR-0069 slice 2b-6** (the group's one map) the ranks back alike at every point: card
    // 0 backs no extent card 1's spent budget cannot
    assert!(
        first && apart && again,
        "the ranks back one map: loaded={first} refused={apart} granted={again}"
    );
    drop(host);
    executor::reset();
}

/// **An import into a pool with no host store backs the extents its image needs, at its first
/// window** (2026-11-21, `amd-storeless-import-backing-20261121.md`): the 27B on one card or the pair,
/// one byte budget, the served FP8 cache, no store. Seat 1 writes [`PREFIX_LONG`] positions (2,560
/// blocks), publishes them as handle 1 and is cut to nothing; the handle is kept, so its blocks stay in
/// use and the backed extents' free blocks (about 1,471 past the 2,560) are short of a second copy,
/// while the budget holds gigabytes more (held as the test's precondition, on every card). The image is
/// exported asynchronously (held to the copy program's read), then imported whole asynchronously into
/// seat 0 (group 44) and in the host's windows into seat 2 (group 30): each backs the extents of every
/// arena it lacks, and none where the backed free blocks hold it, the ranks the same count. Seat 3
/// attaches handle 1 (the cold rows); seats 0, 2 and 3 then step the same [`PREFIX_STEPS`] rows bit
/// for bit.
///
/// Before both, one card's budget is held to what it has backed (card 0 alone, card 1 of the pair):
/// group 44 refuses the import `BUSY` and group 30 misses it, both naming the bytes short, with no
/// extent backed on any card and the seats empty (the group asks every card before any backs).
///
/// **On main's code before the fix** a pool with no store backed nothing for an import: group 44's
/// window zero answered `BUSY` with the bytes short (`import_bytes_short` counted the backed free
/// blocks alone), and group 30 missed at `admit_import`.
fn storeless_import_backs_its_extents(pair: bool) {
    let qwen = path(
        "TENTA_QWEN38_MXFP4",
        tenta_test_models::path("bench/qwen38-27b-mxfp4-w4a4.gguf"),
    );
    let _lock = executor::plugin_lock();
    executor::reset();
    super::resident::one_budget_for_tests::set(true);
    let mut host = if pair {
        Host::open_pair()
    } else {
        Host::open()
    };
    host.plan = Some(served_fp8_plan());
    let loaded = try_load_qwen_spanning(
        &mut host,
        &qwen,
        4,
        (PREFIX_LONG + 8_192) as u64,
        pair,
        2_048,
    );
    super::resident::one_budget_for_tests::set(false);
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
    host.adapter
        .set_snapshot_budget(&workspace, 4 << 30)
        .expect("the snapshot budget");
    let long: Vec<u32> = prompts
        .iter()
        .flatten()
        .copied()
        .cycle()
        .take(PREFIX_LONG)
        .collect();
    host.fresh_seat(&text, 1, PREFIX_LONG as u64 + 64);
    let row = host
        .prompt(&text, 1, &long, 2_048, vocabulary)
        .expect("the long prompt");
    let first = (argmax(&row), PREFIX_LONG as u64);
    assert_eq!(
        host.adapter
            .publish_prefix(&share(&host, &text, 1, 1, PREFIX_LONG as u64))
            .expect("publish_prefix"),
        1,
        "the prefix publishes"
    );
    host.adapter
        .release_seat(&host.seat(&text, 1))
        .expect("the request ends");
    host.adapter
        .truncate_seat(&host.seat(&text, 1), 0)
        .expect("cut to nothing");
    let blocks = PREFIX_LONG / crate::kernels::chunk::KV_BLOCK_POSITIONS;
    let raw = text.model.0.raw;
    let backing = |at: &str| {
        rank_extents(&text, at);
        executor::kv_backing_for_a_test(raw)
            .expect("the cards' backing")
            .into_iter()
            .map(|card| card.expect("a pool under the one byte budget"))
            .collect::<Vec<_>>()
    };
    let in_use = || -> Vec<usize> {
        executor::seat_blocks_for_a_test(raw, 0)
            .expect("the seat's blocks")
            .iter()
            .map(|card| card.1)
            .collect()
    };
    let before = backing("handle 1 held, seat 1 cut");
    let used = in_use();
    let extent_bytes = executor::account_for_a_test(raw).expect("the accounts");
    for (card, ((backed, limit, free), used)) in before.iter().zip(&used).enumerate() {
        eprintln!(
            "storeless: card {card} backed={backed} limit={limit} in_use={used} budget_free={free} \
             account={:?}",
            extent_bytes[card]
        );
        assert!(
            limit - used < blocks,
            "card {card}: the backed free blocks ({}) are short of the image's {blocks}, so the import \
             must back an extent",
            limit - used
        );
        assert!(
            *free > 4 << 30,
            "card {card}: the budget holds more ({free} bytes free)"
        );
    }
    let image = async_export_and_check(&mut host, &text, (1, 1), PREFIX_LONG as u64);
    // **one card's budget spent: both imports refused with nothing backed on any card** (the group
    // asks every card before any backs): card 0 alone, card 1 of the pair
    let spent = usize::from(pair);
    let held = executor::hold_budget_on_card_for_a_test(raw, spent, 0).expect("the card held");
    let size = image.len() as u64;
    let into0 = Imported::Prefix(share(&host, &text, 0, 2, PREFIX_LONG as u64));
    let refused44 = enqueue_window(&mut host, &text, into0, &image, (0, size), 31)
        .err()
        .expect("group 44 refuses an import a spent card cannot back");
    let (code44, detail44) = last_record(&mut host);
    let held44 = backing("group 44 refused beside a spent card");
    let window = tenta_device::plugin::repr::PREFIX_TRANSFER_WINDOW_BYTES as u64;
    let imported = share(&host, &text, 2, 3, PREFIX_LONG as u64);
    let (mut offset, mut answered) = (0, u64::MAX);
    while offset < size {
        let length = window.min(size - offset);
        answered = host
            .adapter
            .import_prefix(
                &transfer(imported, offset, size),
                &image[offset as usize..(offset + length) as usize],
            )
            .expect("a group 30 window");
        offset += length;
    }
    let (code30, detail30) = last_record(&mut host);
    let held30 = backing("group 30 missed beside a spent card");
    eprintln!(
        "storeless: card {spent} spent: group 44 {:?} code={code44} {detail44:?}; group 30 answered \
         {answered} code={code30} {detail30:?}",
        refused44.status()
    );
    assert_eq!(
        refused44.status(),
        Status::BUSY,
        "group 44's wait: {detail44}"
    );
    assert!(detail44.contains("bytes_short="), "{detail44}");
    assert_eq!(answered, 0, "group 30's import is a miss: {detail30}");
    assert!(detail30.contains("bytes_short="), "{detail30}");
    for cards in [&held44, &held30] {
        assert_eq!(
            cards.iter().map(|card| card.0).collect::<Vec<_>>(),
            before.iter().map(|card| card.0).collect::<Vec<_>>(),
            "nothing backed on any card"
        );
    }
    for slot in [0, 2] {
        assert!(
            seat_blocks(&text, slot)
                .iter()
                .all(|card| card.0.is_empty()),
            "seat {slot} holds nothing after the refusal"
        );
    }
    let mut give_back = vec![0; before.len()];
    give_back[spent] = held;
    executor::hold_budget_for_a_test(raw, None, &give_back).expect("released");
    // group 44, whole, into seat 0
    let started = Instant::now();
    async_import(&mut host, &text, (0, 2), PREFIX_LONG as u64, &image, None);
    let group44_ms = started.elapsed().as_secs_f64() * 1e3;
    let after44 = backing("seat 0 imported by group 44");
    let used44 = in_use();
    // group 30, in the host's windows, into seat 2
    let started = Instant::now();
    import_whole_of(&mut host, &text, (2, 3), PREFIX_LONG as u64, &image);
    let group30_ms = started.elapsed().as_secs_f64() * 1e3;
    let after30 = backing("seat 2 imported by group 30");
    eprintln!(
        "storeless: group 44 imported in {group44_ms:.1} ms, group 30 in {group30_ms:.1} ms; backed \
         {:?} -> {:?} -> {:?}",
        before.iter().map(|card| card.0).collect::<Vec<_>>(),
        after44.iter().map(|card| card.0).collect::<Vec<_>>(),
        after30.iter().map(|card| card.0).collect::<Vec<_>>(),
    );
    for (card, ((was, _, _), (now, _, _))) in before.iter().zip(&after44).enumerate() {
        assert!(
            now > was,
            "card {card}: the group 44 import backed an extent"
        );
    }
    // group 30 backs only where the backed free blocks are short of the image (one card's 2,016-block
    // extents are; a pair rank's 4,032-block ones hold it after group 44's extent), never more
    for (card, (((was, limit, _), (now, _, _)), used)) in
        after44.iter().zip(&after30).zip(&used44).enumerate()
    {
        if limit - used < blocks {
            assert!(
                now > was,
                "card {card}: the group 30 import backed an extent"
            );
        } else {
            assert_eq!(
                now, was,
                "card {card}: the group 30 import fits the backed free blocks and backs nothing"
            );
        }
    }
    let counts =
        |cards: &[(usize, usize, u64)]| cards.iter().map(|card| card.0).collect::<Vec<_>>();
    for cards in [&after44, &after30] {
        let counts = counts(cards);
        assert!(
            counts.windows(2).all(|pair| pair[0] == pair[1]),
            "every card backed as many extents: {counts:?}"
        );
    }
    // the cold rows: handle 1 attached into seat 3
    assert_eq!(
        host.adapter
            .attach_prefix(&share(&host, &text, 3, 1, PREFIX_LONG as u64))
            .expect("attach_prefix"),
        PREFIX_LONG as u64
    );
    let mut runs = Vec::new();
    for slot in [3, 0, 2] {
        host.adapter
            .reserve_seat(&host.seat(&text, slot), PREFIX_LONG as u64 + 64)
            .expect("the promise");
        runs.push(walk(
            &mut host,
            &text,
            slot,
            first,
            vocabulary,
            PREFIX_STEPS,
        ));
    }
    let equal = |a: &[Vec<f32>], b: &[Vec<f32>]| {
        a.len() == b.len()
            && a.iter()
                .zip(b)
                .all(|(a, b)| a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits()))
    };
    assert!(runs[0].iter().flatten().all(|value| value.is_finite()));
    eprintln!(
        "storeless: seat 0 (group 44) steps the cold rows: {}; seat 2 (group 30): {}",
        equal(&runs[0], &runs[1]),
        equal(&runs[0], &runs[2])
    );
    assert!(
        equal(&runs[0], &runs[1]) && equal(&runs[0], &runs[2]),
        "both imported seats step the attached seat's rows bit for bit"
    );
    drop(host);
    executor::reset();
}

#[test]
#[ignore = "opens /dev/kfd and needs qwen38-27b-mxfp4-w4a4.gguf (TENTA_QWEN38_MXFP4)"]
fn an_import_with_no_host_store_backs_the_extents_its_image_needs_with_the_cold_rows() {
    storeless_import_backs_its_extents(false);
}

#[test]
#[ignore = "opens /dev/kfd on both cards and needs qwen38-27b-mxfp4-w4a4.gguf (TENTA_QWEN38_MXFP4)"]
fn an_import_with_no_host_store_backs_the_extents_its_image_needs_with_the_cold_rows_on_the_pair() {
    storeless_import_backs_its_extents(true);
}

/// **The pair's placement report answers its fullest card's room** (the group report rule,
/// `tenta_pool_runtime::group_report`): with card 1's budget held to nothing past what it has backed, card
/// 1 can map fewer blocks than card 0, and the report's `free` is card 1's, not the first card's. The
/// store's slots are the same on both cards, and the free slots the least.
#[test]
#[ignore = "opens /dev/kfd on both cards and needs qwen38-27b-mxfp4-w4a4.gguf (TENTA_QWEN38_MXFP4)"]
fn the_pairs_placement_report_answers_its_fullest_cards_room() {
    let qwen = path(
        "TENTA_QWEN38_MXFP4",
        tenta_test_models::path("bench/qwen38-27b-mxfp4-w4a4.gguf"),
    );
    let _lock = executor::plugin_lock();
    executor::reset();
    super::resident::one_budget_for_tests::set(true);
    super::resident::kv_host_store_for_tests::set(HOST_STORE_BYTES);
    let mut host = Host::open_pair();
    host.plan = Some(served_fp8_plan());
    let loaded = try_load_qwen_spanning(&mut host, &qwen, 4, 16_384, true, 2_048);
    super::resident::one_budget_for_tests::set(false);
    super::resident::kv_host_store_for_tests::set(0);
    let (text, ..) =
        loaded.unwrap_or_else(|(refusal, detail)| panic!("sealed: {refusal:?}: {detail}"));
    let workspace = host.seat(&text, 0);
    host.adapter.acquire_seat(&workspace).expect("an answer");
    let raw = text.model.0.raw;
    let report = |host: &mut Host| {
        host.adapter
            .get_seat_capacity(&host.seat(&text, 0))
            .expect("the seat's capacity")
            .1
    };
    let least = |frees: &[usize], blocks: u64| {
        frees
            .iter()
            .map(|free| *free as u64)
            .min()
            .unwrap_or(0)
            .min(blocks)
    };
    let before = report(&mut host);
    let frees = executor::card_free_blocks_for_a_test(raw);
    eprintln!(
        "group report: blocks={} free={} store_blocks={} store_free={}, each card's free {frees:?}",
        before.blocks, before.free, before.store_blocks, before.store_free
    );
    assert_eq!(frees.len(), 2, "both cards' mixed engines");
    assert!(before.store_blocks > 0, "a host store on the pair");
    assert_eq!(before.free, least(&frees, before.blocks));
    let held = executor::hold_budget_on_card_for_a_test(raw, 1, 0).expect("card 1 held");
    let frees = executor::card_free_blocks_for_a_test(raw);
    let after = report(&mut host);
    eprintln!(
        "group report with card 1 held ({held} bytes): free={} store_free={}, each card's free {frees:?}",
        after.free, after.store_free
    );
    assert!(
        frees[1] < frees[0],
        "card 1 is the fuller card now: {frees:?}"
    );
    assert_eq!(
        after.free,
        (frees[1] as u64).min(after.blocks),
        "the report answers the fuller card's free blocks, not the first card's"
    );
    assert_eq!(
        after.store_blocks, before.store_blocks,
        "one store on both cards"
    );
    assert!(after.store_free <= after.store_blocks);
    // a group's spills land inside their word (ABI 62): nothing is ever leaving on the pair
    assert_eq!(
        (before.leaving, after.leaving),
        (0, 0),
        "no spill job on a tensor group's ranks"
    );
    executor::hold_budget_for_a_test(raw, None, &[0, held]).expect("released");
    drop(host);
    executor::reset();
}

/// **A long prefix moved whole through the staging banks is the copy program's image and imports with the cold
/// rows** (one card, the served FP8 cache, an image several times both banks).
#[test]
#[ignore = "opens /dev/kfd and needs qwen38-27b-mxfp4-w4a4.gguf (TENTA_QWEN38_MXFP4)"]
fn a_prefix_image_through_the_banks_is_the_copy_programs_and_imports_with_the_cold_rows() {
    let qwen = path(
        "TENTA_QWEN38_MXFP4",
        tenta_test_models::path("bench/qwen38-27b-mxfp4-w4a4.gguf"),
    );
    let cold = prefix_over_the_store(Road::Resident, Mover::Windows, false, &qwen);
    let moved = prefix_moved_whole(false, Mover::Windows, &qwen);
    moved_rows_are_cold(&cold, &moved);
}

/// **The same on the tensor pair**: each card's part through its own banks.
#[test]
#[ignore = "opens /dev/kfd on both cards and needs qwen38-27b-mxfp4-w4a4.gguf (TENTA_QWEN38_MXFP4)"]
fn a_prefix_image_through_the_banks_is_the_copy_programs_and_imports_with_the_cold_rows_on_the_pair()
 {
    let qwen = path(
        "TENTA_QWEN38_MXFP4",
        tenta_test_models::path("bench/qwen38-27b-mxfp4-w4a4.gguf"),
    );
    let cold = prefix_over_the_store(Road::Resident, Mover::Windows, true, &qwen);
    let moved = prefix_moved_whole(true, Mover::Windows, &qwen);
    moved_rows_are_cold(&cold, &moved);
}

/// **The prefix script** (the NVMe-tier measurement's bug of 2026-11-17: a seat holding store blocks published nothing,
/// so a long context never reached the prefix cache): seat 1 writes a prompt of [`PREFIX_LONG`] positions and answers
/// its row. On the resident road seat 1 then steps [`PREFIX_STEPS`] tokens: the cold run. On the streamed road (the
/// host store, the budget held to one extent of every arena, the served FP8 cache through the KV ring) seat 1's oldest
/// blocks are in the store; its prefix is published with its snapshot (the store blocks shared), attached to seat 2,
/// which steps the cold run's tokens, then exported in windows and imported into seat 0, which steps them too: the
/// import maps its blocks in parts, the card's room first, so its own oldest blocks land in the store as a prefill's
/// would. Answers the prompt row and every seat's steps, in that order (one run of steps on the resident road, two on
/// the streamed one).
fn prefix_over_the_store(
    road: Road,
    mover: Mover,
    pair: bool,
    qwen: &std::path::Path,
) -> Vec<Vec<f32>> {
    prefix_over_the_store_of(road, mover, pair, PREFIX_LONG, qwen)
}

/// [`prefix_over_the_store`] over a prompt of `long` positions (a whole number of 2,048-position passes).
fn prefix_over_the_store_of(
    road: Road,
    mover: Mover,
    pair: bool,
    long: usize,
    qwen: &std::path::Path,
) -> Vec<Vec<f32>> {
    let streamed = road != Road::Resident;
    let _lock = executor::plugin_lock();
    executor::reset();
    super::resident::one_budget_for_tests::set(true);
    super::resident::kv_host_store_for_tests::set(if streamed { HOST_STORE_BYTES } else { 0 });
    crate::kernels::schedule::kv_stream::kv_ring_for_tests::set(road != Road::InPlace);
    let mut host = if pair {
        Host::open_pair()
    } else {
        Host::open()
    };
    host.plan = Some(served_fp8_plan());
    let loaded = try_load_qwen_spanning(&mut host, qwen, 4, (long + 8_192) as u64, pair, 2_048);
    super::resident::one_budget_for_tests::set(false);
    super::resident::kv_host_store_for_tests::set(0);
    crate::kernels::schedule::kv_stream::kv_ring_for_tests::set(true);
    let (text, vocabulary, prompts) =
        loaded.unwrap_or_else(|(refusal, detail)| panic!("sealed: {refusal:?}: {detail}"));
    let workspace = host.seat(&text, 0);
    for slot in 0..3 {
        assert_eq!(
            host.adapter
                .acquire_seat(&workspace)
                .expect("an answer")
                .seat,
            slot
        );
    }
    host.adapter
        .set_snapshot_budget(&workspace, 4 << 30)
        .expect("the snapshot budget");
    let keep = tier(&text, 1)[0].2 + (512 << 20);
    let mut held = if streamed {
        executor::hold_budget_for_a_test(text.model.0.raw, Some(keep), &[]).expect("held")
    } else {
        Vec::new()
    };
    let tokens: Vec<u32> = prompts
        .iter()
        .flatten()
        .copied()
        .cycle()
        .take(long)
        .collect();
    host.fresh_seat(&text, 1, long as u64 + 64);
    let row = host
        .prompt(&text, 1, &tokens, 2_048, vocabulary)
        .expect("the long prompt");
    let first = (argmax(&row), long as u64);
    let mut rows = vec![row];
    if !streamed {
        rows.extend(walk(&mut host, &text, 1, first, vocabulary, PREFIX_STEPS));
        drop(host);
        executor::reset();
        return rows;
    }
    let (_, (leading, in_host, blocks), _) = tier(&text, 1)[0];
    eprintln!(
        "prefix: seat 1's first {leading} of {blocks} blocks are in the store ({in_host} there)"
    );
    assert!(
        leading > 0,
        "the long prompt spilled its oldest blocks to the store"
    );
    // published with its snapshot, the store blocks shared
    let published = host
        .adapter
        .publish_prefix(&share(&host, &text, 1, 1, long as u64))
        .expect("publish_prefix");
    assert_eq!(
        published, 1,
        "a seat holding store blocks publishes its prefix"
    );
    // the cut seat leaves its blocks to the handle; the budget gives the card one more extent for the steps
    host.adapter
        .release_seat(&host.seat(&text, 1))
        .expect("the request ends");
    host.adapter
        .truncate_seat(&host.seat(&text, 1), 0)
        .expect("cut to nothing");
    executor::hold_budget_for_a_test(text.model.0.raw, None, &held).expect("released");
    held = executor::hold_budget_for_a_test(text.model.0.raw, Some(keep), &[]).expect("held");
    let attached = host
        .adapter
        .attach_prefix(&share(&host, &text, 2, 1, long as u64))
        .expect("attach_prefix");
    assert_eq!(attached, long as u64);
    let (_, (leading, in_host, blocks), _) = tier(&text, 2)[0];
    eprintln!(
        "prefix: seat 2 attached {blocks} blocks, its first {leading} in the store ({in_host} there)"
    );
    assert!(leading > 0, "the attach maps the store blocks in place");
    host.adapter
        .reserve_seat(&host.seat(&text, 2), long as u64 + 64)
        .expect("the promise");
    rows.extend(walk(&mut host, &text, 2, first, vocabulary, PREFIX_STEPS));
    // exported (the store blocks read where they lie), then imported into the empty seat 0
    match mover {
        Mover::Windows => {
            let image = export_and_check_of(&mut host, &text, (1, 1), long as u64);
            import_whole_of(&mut host, &text, (0, 2), long as u64, &image);
        }
        Mover::Async | Mover::AsyncRefusedOnCardOne => {
            let image = async_export_and_check(&mut host, &text, (1, 1), long as u64);
            import_beside_a_spill(&mut host, &text, long as u64, &image, vocabulary);
        }
        // in windows of 256 MiB, four in flight: the store's lead placed at the first window
        Mover::AsyncWindows => {
            let image = async_export_and_check(&mut host, &text, (1, 1), long as u64);
            let into = Imported::Prefix(share(&host, &text, 0, 2, long as u64));
            let (answer, windows) =
                import_rest_in_windows(&mut host, &text, into, &image, (0, 256 << 20), 91);
            assert_eq!((answer.landed, answer.positions), (1, long as u64));
            eprintln!(
                "prefix: the image of {} bytes over the store imported in {windows} windows",
                image.len()
            );
        }
    }
    let (_, (leading, in_host, blocks), _) = tier(&text, 0)[0];
    eprintln!(
        "prefix: seat 0 imported {blocks} blocks, its first {leading} in the store ({in_host} there)"
    );
    assert!(
        leading > 0,
        "the import mapped in parts, its own oldest blocks spilled to the store"
    );
    // **the placement report's store figures** (ABI 61): the store's slots and the slots no block holds, one
    // rank's (every card holds the same store table), beside `blocks` and `free` that stay the card's
    let (capacity, report) = host
        .adapter
        .get_seat_capacity(&host.seat(&text, 0))
        .expect("the seat's capacity");
    let cards = tier(&text, 0);
    let (store_held, slots, ..) = cards[0].0.expect("a host tier");
    eprintln!(
        "prefix: the placement report: blocks={} free={} store_blocks={} store_free={} (store held {store_held} of \
         {slots}), pool_blocks={}",
        report.blocks, report.free, report.store_blocks, report.store_free, capacity.pool_blocks
    );
    assert_eq!(report.store_blocks, slots as u64, "the store's slots");
    assert_eq!(
        report.store_free,
        (slots - store_held) as u64,
        "the store's free slots are its slots less the blocks it holds"
    );
    assert!(store_held > 0 && report.store_free < report.store_blocks);
    // **no host word asked a spill** (ABI 62's `leaving`): the import's own spills and the watermark's
    // spill ahead of need are no room on its way to the host, whether they still copy or not
    assert_eq!(
        report.leaving, 0,
        "only spill_prefix's jobs leave for the host"
    );
    assert_eq!(
        report.blocks + report.store_blocks,
        capacity.pool_blocks,
        "the report's blocks are the card's alone"
    );
    assert!(
        report.free <= report.blocks,
        "the report's free blocks are the card's"
    );
    assert!(
        cards
            .iter()
            .all(|card| card.0.map(|tier| (tier.0, tier.1)) == Some((store_held, slots))),
        "every card holds the same store"
    );
    host.adapter
        .reserve_seat(&host.seat(&text, 0), long as u64 + 64)
        .expect("the promise");
    rows.extend(walk(&mut host, &text, 0, first, vocabulary, PREFIX_STEPS));
    if mover == Mover::Async && !pair {
        held = chain_beside_a_dry_pool(&mut host, &text, held, &prompts, vocabulary);
    }
    let ring = executor::kv_ring_for_a_test(text.model.0.raw).expect("the ring");
    eprintln!("prefix ({road:?}): kv ring {ring:?}");
    executor::hold_budget_for_a_test(text.model.0.raw, None, &held).expect("released");
    drop(host);
    executor::reset();
    rows
}

/// **A long prefix whose oldest blocks are in the host store is published, attached and moved as an image, with the
/// cold run's rows** (one card, the served FP8 cache): the attached seat's steps and the imported seat's steps are the
/// cold run's bit for bit, through the KV ring.
#[test]
#[ignore = "opens /dev/kfd and needs qwen38-27b-mxfp4-w4a4.gguf (TENTA_QWEN38_MXFP4)"]
fn a_prefix_over_store_blocks_attaches_and_moves_as_an_image_with_the_cold_rows() {
    let qwen = path(
        "TENTA_QWEN38_MXFP4",
        tenta_test_models::path("bench/qwen38-27b-mxfp4-w4a4.gguf"),
    );
    let cold = prefix_over_the_store(Road::Resident, Mover::Windows, false, &qwen);
    let streamed = prefix_over_the_store(Road::Ring, Mover::Windows, false, &qwen);
    assert_eq!(cold.len(), 1 + PREFIX_STEPS);
    assert_eq!(streamed.len(), 1 + 2 * PREFIX_STEPS);
    assert!(cold.iter().flatten().all(|value| value.is_finite()));
    let equal = |a: &[f32], b: &[f32]| a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits());
    assert!(equal(&cold[0], &streamed[0]), "the prompt row");
    for (name, from) in [("attached", 1), ("imported", 1 + PREFIX_STEPS)] {
        let differing: Vec<usize> = (0..PREFIX_STEPS)
            .filter(|&step| !equal(&cold[1 + step], &streamed[from + step]))
            .collect();
        eprintln!("prefix: the {name} seat's steps differing from the cold run's: {differing:?}");
        assert!(
            differing.is_empty(),
            "the {name} seat steps the cold run's rows"
        );
    }
}

// ---- asynchronous moves (ABI 54 group 44, the async tier-move design's A1) ----------------------------------------

/// **How a test moves a prefix image**: group 30's windows through the cards' banks, or group 44's moves straight between
/// the cards and registered regions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mover {
    Windows,
    Async,
    /// Asynchronously in chains of windows (ABI 60): a prefix and a seat image.
    AsyncWindows,
    /// Asynchronously, card 1's import map refused on purpose (the review's H2).
    AsyncRefusedOnCardOne,
}

/// The bytes of one registered region of the async moves: the host's chunk (its H1 pool).
const REGION_BYTES: u64 = 256 << 20;

/// **Regions for an image of `size` bytes and the segments the move names**, lent by the backend as the serving host's
/// move pool is (ABI 76): each segment one page into a region of its
/// own and two pages and 1,000 bytes short of the region's end, so no segment edge falls on a block's, a layer's or a
/// card's edge; the last segment is the image's remainder.
pub(super) fn regions_for(
    host: &mut Host,
    text: &Resident,
    size: u64,
) -> (Vec<u64>, Vec<TransferSegmentRepr>) {
    let workspace = host.seat(text, 0);
    let length = REGION_BYTES - 3 * 4096 - 1000;
    let (mut ids, mut segments, mut left) = (Vec::new(), Vec::new(), size);
    while left > 0 {
        // the production road (ABI 76): the backend lends the chunk from driver-owned memory mapped into every card
        let id = host
            .adapter
            .lend_region(&workspace, REGION_BYTES)
            .expect("a lent region");
        let piece = left.min(length);
        segments.push(TransferSegmentRepr {
            region: id,
            offset: 4096,
            length: piece,
        });
        ids.push(id);
        left -= piece;
    }
    (ids, segments)
}

/// The image `segments` hold, read out of the regions once the move is collected.
pub(super) fn read_segments(
    host: &mut Host,
    text: &Resident,
    segments: &[TransferSegmentRepr],
) -> Vec<u8> {
    let workspace = host.seat(text, 0);
    let mut image = Vec::new();
    for segment in segments {
        let part = host
            .adapter
            .share_transfer_region(&workspace, segment.region, (segment.offset, segment.length))
            .expect("the segment's bytes");
        image.extend_from_slice(part.bytes());
    }
    image
}

/// `image` written into `segments` before an import is enqueued.
pub(super) fn write_segments(
    host: &mut Host,
    text: &Resident,
    segments: &[TransferSegmentRepr],
    image: &[u8],
) {
    let workspace = host.seat(text, 0);
    let mut done = 0;
    for segment in segments {
        let bytes = host
            .adapter
            .transfer_region(&workspace, segment.region)
            .expect("the region to write");
        let (at, length) = (segment.offset as usize, segment.length as usize);
        bytes[at..at + length].copy_from_slice(&image[done..done + length]);
        done += length;
    }
    assert_eq!(done, image.len());
}

pub(super) fn unregister(host: &mut Host, text: &Resident, ids: &[u64]) {
    let workspace = host.seat(text, 0);
    for id in ids {
        host.adapter
            .unregister_region(&workspace, *id)
            .expect("the region given up");
    }
}

/// **A seat stepped beside a move**: a prompt of `tokens` on `slot`, then `count` steps, each next token its row's argmax.
/// [`Self::advance`] runs one word of it (the prompt, then a step at a time).
pub(super) struct Beside {
    slot: u32,
    tokens: Vec<u32>,
    count: usize,
    next: Option<(u32, u64)>,
    pub(super) rows: Vec<Vec<f32>>,
}

impl Beside {
    pub(super) fn new(slot: u32, tokens: Vec<u32>, count: usize) -> Self {
        Self {
            slot,
            tokens,
            count,
            next: None,
            rows: Vec::new(),
        }
    }

    /// One word of the seat's script; `false` once it is done.
    fn advance(&mut self, host: &mut Host, text: &Resident, vocabulary: usize) -> bool {
        if self.rows.len() > self.count {
            return false;
        }
        let row = match self.next {
            None => {
                host.fresh_seat(text, self.slot, self.tokens.len() as u64 + 64);
                rank_extents(text, "before the beside prompt");
                match host.prompt(text, self.slot, &self.tokens, 2_048, vocabulary) {
                    Ok(row) => {
                        rank_extents(text, "after the beside prompt");
                        row
                    }
                    Err(refused) => {
                        let record = host.adapter.refusal_reason(host.device).ok();
                        rank_extents(text, "a refused beside prompt");
                        panic!(
                            "the beside prompt: {refused:?}: {:?}",
                            record.as_ref().and_then(|record| record.text())
                        );
                    }
                }
            }
            Some((token, position)) => {
                steps(host, text, &[(self.slot, token, position)], vocabulary)
                    .pop()
                    .expect("a row")
            }
        };
        let position = self.next.map_or(self.tokens.len() as u64, |(_, at)| at + 1);
        self.next = Some((argmax(&row), position));
        self.rows.push(row);
        true
    }

    /// The whole script run alone.
    pub(super) fn alone(
        mut self,
        host: &mut Host,
        text: &Resident,
        vocabulary: usize,
    ) -> Vec<Vec<f32>> {
        while self.advance(host, text, vocabulary) {}
        self.rows
    }
}

/// **Waits `ticket` out, polling at every word of `beside`** (and spinning on the poll once it is done): answers the
/// last state, how many polls found the move pending, and how many of `beside`'s words ran while it was.
pub(super) fn wait_move(
    host: &mut Host,
    text: &Resident,
    ticket: u64,
    image_bytes: u64,
    mut beside: Option<(&mut Beside, usize)>,
) -> (TransferStateRepr, usize, usize) {
    let workspace = host.seat(text, 0);
    let started = Instant::now();
    let (mut pending, mut stepped) = (0, 0);
    loop {
        let state = host
            .adapter
            .poll_transfer(&workspace, ticket)
            .expect("a poll");
        assert!(state.bytes_moved <= image_bytes);
        if state.state != TRANSFER_PENDING {
            // the seat beside finishes its script after the move
            if let Some((seat, vocabulary)) = beside.as_mut() {
                while seat.advance(host, text, *vocabulary) {}
            }
            return (state, pending, stepped);
        }
        pending += 1;
        let ran = match beside.as_mut() {
            Some((seat, vocabulary)) => seat.advance(host, text, *vocabulary),
            None => false,
        };
        if ran {
            stepped += 1;
        } else {
            std::thread::yield_now();
        }
        assert!(
            started.elapsed() < Duration::from_secs(120),
            "transfer {ticket} still pending"
        );
    }
}

/// **Exports the handle `handle` (shared from `slot`, `positions` long) asynchronously into registered regions**, its
/// size learnt from group 30's query, and holds it to the copy program's reference read (byte for byte the image
/// group 30 moves): the handle is held while the move is in flight (`drop_prefix` refused), and the collect answers
/// a landed export. Answers the image.
fn async_export_and_check(
    host: &mut Host,
    text: &Resident,
    (slot, handle): (u32, u64),
    positions: u64,
) -> Vec<u8> {
    let exported = share(host, text, slot, handle, positions);
    let size = host
        .adapter
        .export_prefix(&transfer(exported, 0, 0), &mut [])
        .expect("the size query");
    assert!(size > 0, "the prefix exports");
    let (ids, segments) = regions_for(host, text, size);
    let ticket = 11;
    let started = Instant::now();
    host.adapter
        .enqueue_export_prefix(&transfer(exported, 0, size), &segments, ticket)
        .expect("the export enqueued");
    let enqueued = started.elapsed();
    assert!(
        host.adapter
            .drop_prefix(&share(host, text, 0, handle, 0))
            .is_err(),
        "a handle being exported is held"
    );
    let (state, pending, _) = wait_move(host, text, ticket, size, None);
    let seconds = started.elapsed().as_secs_f64();
    assert_eq!(state.state, TRANSFER_DONE, "{state:?}");
    assert_eq!(state.bytes_moved, size);
    let answer = host
        .adapter
        .collect_transfer(&host.seat(text, 0), ticket)
        .expect("the export collected");
    assert_eq!(
        (answer.kind, answer.landed, answer.image_bytes),
        (TRANSFER_KIND_EXPORT, 1, size)
    );
    eprintln!(
        "async: exported {size} bytes over {} segments: enqueued in {:.1} ms, done in {seconds:.3} s ({:.2} GB/s), \
         {pending} polls pending",
        segments.len(),
        enqueued.as_secs_f64() * 1e3,
        size as f64 / seconds / 1e9
    );
    let image = read_segments(host, text, &segments);
    unregister(host, text, &ids);
    // the dense engine has no reference read (its group 30 image is held by its own test); any other
    // refusal or fault of the read fails here, with its text, before a lost model fails a later word
    let reference = match executor::reference_image_for_a_test(text.model.0.raw, handle) {
        Ok(reference) => Some(reference),
        Err(error) if error.to_string() == "not the mixed engine" => None,
        Err(error) => {
            panic!("the copy program's reference read of handle {handle} failed: {error}")
        }
    };
    if let Some(reference) = reference {
        let first = image
            .iter()
            .zip(&reference)
            .position(|(moved, read)| moved != read);
        assert_eq!(reference.len(), image.len(), "the image's length");
        assert!(
            first.is_none(),
            "the async image differs from the copy program's read from byte {first:?}"
        );
    }
    image
}

/// **Imports `image` asynchronously into the empty seat `slot` under `handle`** (`positions` long): while the move is
/// pending every word naming the seat is refused (a reservation, a release), `beside` steps another seat at every poll;
/// the collect answers the seat standing at the image's positions.
fn async_import(
    host: &mut Host,
    text: &Resident,
    (slot, handle): (u32, u64),
    positions: u64,
    image: &[u8],
    beside: Option<(&mut Beside, usize)>,
) {
    let imported = share(host, text, slot, handle, positions);
    let size = image.len() as u64;
    let (ids, segments) = regions_for(host, text, size);
    write_segments(host, text, &segments, image);
    let ticket = 12;
    let started = Instant::now();
    rank_extents(text, "before the async import");
    if let Err(refused) =
        host.adapter
            .enqueue_import_prefix(&transfer(imported, 0, size), &segments, ticket)
    {
        let record = host.adapter.refusal_reason(host.device).ok();
        rank_extents(text, "a refused async import");
        panic!(
            "the import enqueued: {refused:?}: {:?}",
            record.as_ref().and_then(|record| record.text())
        );
    }
    rank_extents(text, "the async import enqueued");
    let enqueued = started.elapsed();
    assert!(
        host.adapter
            .reserve_seat(&host.seat(text, slot), positions + 64)
            .is_err(),
        "an import-pending seat takes no reservation"
    );
    assert!(
        host.adapter.release_seat(&host.seat(text, slot)).is_err(),
        "an import-pending seat is not released"
    );
    let (state, pending, stepped) = wait_move(host, text, ticket, size, beside);
    let seconds = started.elapsed().as_secs_f64();
    assert_eq!(state.state, TRANSFER_DONE, "{state:?}");
    let answer = host
        .adapter
        .collect_transfer(&host.seat(text, 0), ticket)
        .expect("the import collected");
    rank_extents(text, "the async import collected");
    assert_eq!(
        (answer.kind, answer.landed, answer.positions),
        (TRANSFER_KIND_IMPORT, 1, positions)
    );
    eprintln!(
        "async: imported {size} bytes in {seconds:.3} s (enqueued in {:.1} ms, {pending} polls pending, {stepped} \
         words of the seat beside ran while it was)",
        enqueued.as_secs_f64() * 1e3
    );
    unregister(host, text, &ids);
    imported_image_digest(host, text, ("async", slot, positions), image);
}

/// The SHA-256 of `bytes`, in hex.
fn sha256_hex(bytes: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    Sha256::digest(bytes)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

/// **Where an import wrote** (ADR-0069 slice 3a-1, the note's H7 C): the prefix the import left in `slot`
/// (`positions` long) is published under a handle of its own, exported through group 30, and dropped again; the
/// export's SHA-256 is the imported image's. Printed `image_digest road=.. imported=.. exported=.. bytes=..`.
fn imported_image_digest(
    host: &mut Host,
    text: &Resident,
    (road, slot, positions): (&str, u32, u64),
    image: &[u8],
) {
    const DIGEST_HANDLE: u64 = 990;
    let exported = share(host, text, slot, DIGEST_HANDLE, positions);
    let published = host
        .adapter
        .publish_prefix(&exported)
        .expect("the imported prefix publishes");
    assert_eq!(published, 1, "the imported prefix publishes");
    let bytes = host
        .adapter
        .export_prefix(&transfer(exported, 0, 0), &mut [])
        .expect("the export query");
    let mut again = vec![0_u8; bytes as usize];
    let window = tenta_device::plugin::repr::PREFIX_TRANSFER_WINDOW_BYTES as u64;
    let mut offset = 0;
    while offset < bytes {
        let length = window.min(bytes - offset);
        host.adapter
            .export_prefix(
                &transfer(exported, offset, bytes),
                &mut again[offset as usize..(offset + length) as usize],
            )
            .expect("an export window");
        offset += length;
    }
    host.adapter
        .drop_prefix(&share(host, text, 0, DIGEST_HANDLE, 0))
        .expect("the digest's handle dropped");
    let (imported, exported) = (sha256_hex(image), sha256_hex(&again));
    eprintln!(
        "image_digest road={road} imported={imported} exported={exported} bytes={}",
        image.len()
    );
    let first = image.iter().zip(&again).position(|(a, b)| a != b);
    assert!(
        imported == exported,
        "the imported seat's prefix exports another image ({} against {} bytes, first byte apart {first:?})",
        again.len(),
        image.len()
    );
}

/// **A cancelled import rolls back**: enqueued into the empty seat `slot` and cancelled at once, it drains what it
/// submitted, answers `FAILED`, and its collect answers nothing landed with the seat holding nothing on any card.
fn async_import_cancelled(
    host: &mut Host,
    text: &Resident,
    (slot, handle): (u32, u64),
    positions: u64,
    image: &[u8],
) {
    let imported = share(host, text, slot, handle, positions);
    let size = image.len() as u64;
    let (ids, segments) = regions_for(host, text, size);
    write_segments(host, text, &segments, image);
    let ticket = 13;
    host.adapter
        .enqueue_import_prefix(&transfer(imported, 0, size), &segments, ticket)
        .expect("the import enqueued");
    host.adapter
        .cancel_transfer(&host.seat(text, 0), ticket)
        .expect("the cancel");
    // a cancel is the host's own: neither its poll nor its collect writes a record
    attach_absent(host, text, (slot + 1) % 3, 79);
    let (state, _, _) = wait_move(host, text, ticket, size, None);
    assert_eq!(state.state, TRANSFER_FAILED, "{state:?}");
    let answer = host
        .adapter
        .collect_transfer(&host.seat(text, 0), ticket)
        .expect("the cancelled import collected");
    assert_eq!((answer.landed, answer.positions), (0, 0));
    assert!(
        last_record(host).1.contains("handle 79"),
        "a cancel wrote {:?}",
        last_record(host)
    );
    // the mixed engine's pool says what the seat holds; the dense engine's next import into it says it is empty
    if let Ok(cards) = executor::host_tier_for_a_test(text.model.0.raw, slot as usize) {
        let left: Vec<usize> = cards.iter().map(|card| card.1.2).collect();
        eprintln!(
            "async: the cancelled import left seat {slot} holding {left:?} blocks, card by card"
        );
        assert!(left.iter().all(|blocks| *blocks == 0), "{left:?}");
    }
    unregister(host, text, &ids);
    async_import_missed(host, text, (slot, handle), positions, image);
}

/// **A group 44 miss keeps its reason in its move and notes it once**: an image of one page that is
/// not this model's for its positions is enqueued (`OK`), its first poll answers `FAILED` and leaves
/// the miss's record (no room: `other`); another word's record then stands through the collect,
/// which answers nothing landed and notes nothing again.
fn async_import_missed(
    host: &mut Host,
    text: &Resident,
    (slot, handle): (u32, u64),
    positions: u64,
    image: &[u8],
) {
    let missed = share(host, text, slot, handle, positions);
    let page = 4_096_u64;
    let (ids, segments) = regions_for(host, text, page);
    write_segments(host, text, &segments, &image[..page as usize]);
    let ticket = 14;
    host.adapter
        .enqueue_import_prefix(&transfer(missed, 0, page), &segments, ticket)
        .expect("a miss is enqueued");
    let (state, _, _) = wait_move(host, text, ticket, page, None);
    assert_eq!(
        (state.state, state.code),
        (TRANSFER_FAILED, Status::INVALID.0),
        "{state:?}"
    );
    let (code, detail) = last_record(host);
    assert_eq!(code, RefusalReasonRepr::OTHER, "{detail}");
    assert!(detail.starts_with("the import missed: "), "{detail}");
    attach_absent(host, text, (slot + 1) % 3, 80);
    let answer = host
        .adapter
        .collect_transfer(&host.seat(text, 0), ticket)
        .expect("the missed import collected");
    assert_eq!((answer.landed, answer.positions), (0, 0));
    assert!(
        last_record(host).1.contains("handle 80"),
        "the collect noted the miss again: {:?}",
        last_record(host)
    );
    unregister(host, text, &ids);
}

/// The prompt a seat stepped beside a move writes: about 1,500 tokens of the script's prompts.
fn beside_tokens(prompts: &[Vec<u32>]) -> Vec<u32> {
    prompts
        .iter()
        .flatten()
        .copied()
        .cycle()
        .take(1_536)
        .collect()
}

/// **The async road of [`prefix_moved_whole`]**, once seat 1's prefix is published and the seat cut: a seat stepped
/// alone (seat 2, the reference); the prefix exported asynchronously into registered regions while seat 2 runs its
/// script again beside it (the same rows), held to group 30's image and the copy program's read; the handle dropped;
/// an import into seat 0 cancelled (the seat holds nothing); the image imported asynchronously into seat 0 while seat
/// 2 runs its script again (the same rows); seat 0's steps (the cold run's, held by the caller); then seat 0's context
/// exported as a seat image asynchronously (group 43's image byte for byte) and imported into seat 1, whose next step
/// is seat 0's. Answers the prompt row and seat 0's steps.
fn prefix_moved_asynchronously(
    host: &mut Host,
    text: &Resident,
    (row, first): (Vec<f32>, (u32, u64)),
    vocabulary: usize,
    prompts: &[Vec<u32>],
) -> Vec<Vec<f32>> {
    // the imports land in seat 0, the slot every batched word's context names: the host keeps only
    // the moving seat busy, so seat 2 steps beside it
    let solo = Beside::new(2, beside_tokens(prompts), PREFIX_STEPS).alone(host, text, vocabulary);
    // the export, the seat beside stepping at every poll
    let windows = export_and_check(host, text, (1, 1));
    let mut beside = Beside::new(2, beside_tokens(prompts), PREFIX_STEPS);
    let exported = share(host, text, 1, 1, PREFIX_LONG as u64);
    let size = windows.len() as u64;
    let (ids, segments) = regions_for(host, text, size);
    host.adapter
        .enqueue_export_prefix(&transfer(exported, 0, size), &segments, 21)
        .expect("the export enqueued");
    let (state, pending, stepped) =
        wait_move(host, text, 21, size, Some((&mut beside, vocabulary)));
    assert_eq!(state.state, TRANSFER_DONE, "{state:?}");
    let answer = host
        .adapter
        .collect_transfer(&host.seat(text, 0), 21)
        .expect("the export collected");
    assert_eq!(answer.landed, 1);
    eprintln!(
        "async: the export beside seat 2: {pending} polls pending, {stepped} of its words ran while it was"
    );
    let image = read_segments(host, text, &segments);
    unregister(host, text, &ids);
    let first_differing = image.iter().zip(&windows).position(|(a, b)| a != b);
    assert!(
        image.len() == windows.len() && first_differing.is_none(),
        "the async image is group 30's from byte {first_differing:?}"
    );
    let rows_equal = |a: &[Vec<f32>], b: &[Vec<f32>]| {
        a.len() == b.len()
            && a.iter()
                .zip(b)
                .all(|(a, b)| a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits()))
    };
    assert!(
        rows_equal(&beside.rows, &solo),
        "the seat stepped beside the export answers its rows alone"
    );
    // once more through the checked helper (the reference read, the held handle)
    let again = async_export_and_check(host, text, (1, 1), PREFIX_LONG as u64);
    assert!(again == image, "a second async export is the same image");
    // in windows (ABI 55): each recomputed from the held handle, laid end to end the same image
    let windowed = prefix_exported_in_windows(host, text, (1, 1), PREFIX_LONG as u64, size);
    let differing = windowed.iter().zip(&image).position(|(a, b)| a != b);
    assert!(
        windowed.len() == image.len() && differing.is_none(),
        "the windows laid end to end are the whole image from byte {differing:?}"
    );
    host.adapter
        .drop_prefix(&share(host, text, 0, 1, 0))
        .expect("drop_prefix");
    async_import_cancelled(host, text, (0, 2), PREFIX_LONG as u64, &image);
    let mut beside = Beside::new(2, beside_tokens(prompts), PREFIX_STEPS);
    async_import(
        host,
        text,
        (0, 2),
        PREFIX_LONG as u64,
        &image,
        Some((&mut beside, vocabulary)),
    );
    assert!(
        rows_equal(&beside.rows, &solo),
        "the seat stepped beside the import answers its rows alone"
    );
    host.adapter
        .reserve_seat(&host.seat(text, 0), PREFIX_LONG as u64 + 64)
        .expect("the promise");
    let mut rows = vec![row];
    rows.extend(walk(host, text, 0, first, vocabulary, PREFIX_STEPS));
    // the seat image of seat 0, moved asynchronously into seat 1
    let stands = PREFIX_LONG as u64 + PREFIX_STEPS as u64;
    let next = (argmax(rows.last().expect("a step")), stands);
    seat_image_moved_asynchronously(host, text, (0, 1), stands, next, vocabulary);
    rows
}

/// **What an import chain's windows name** (ABI 60): a prefix share, or a seat and the range's length.
#[derive(Clone, Copy)]
pub(super) enum Imported {
    Prefix(tenta_device::plugin::repr::PrefixShareRepr),
    Seat(tenta_device::plugin::repr::SeatContextRepr, u64),
}

/// **One window of an import chain in flight**: its ticket, its regions, and where it lies.
pub(super) struct ImportWindow {
    ticket: u64,
    ids: Vec<u64>,
    offset: u64,
    length: u64,
}

/// **Enqueues the window `(offset, length)` of `image` as `ticket`**, from regions of its own written
/// with its bytes; a refusal gives the regions back and answers the adapter's refusal.
pub(super) fn enqueue_window(
    host: &mut Host,
    text: &Resident,
    imported: Imported,
    image: &[u8],
    (offset, length): (u64, u64),
    ticket: u64,
) -> Result<ImportWindow, tenta_device::plugin::PluginRefusal> {
    let size = image.len() as u64;
    let (ids, segments) = regions_for(host, text, length);
    write_segments(
        host,
        text,
        &segments,
        &image[offset as usize..(offset + length) as usize],
    );
    let answered = match imported {
        Imported::Prefix(share) => {
            host.adapter
                .enqueue_import_prefix(&transfer(share, offset, size), &segments, ticket)
        }
        Imported::Seat(seat, len) => host.adapter.enqueue_import_seat(
            &seat_image(seat, len, offset, size),
            &segments,
            ticket,
        ),
    };
    rank_extents(
        text,
        &format!(
            "import window ticket={ticket} offset={offset} enqueued={}",
            answered.is_ok()
        ),
    );
    match answered {
        Ok(()) => Ok(ImportWindow {
            ticket,
            ids,
            offset,
            length,
        }),
        Err(refusal) => {
            let record = host.adapter.refusal_reason(host.device).ok();
            eprintln!(
                "tenta import window ticket={ticket} refused: {refusal:?}: {:?}",
                record.as_ref().and_then(|record| record.text())
            );
            unregister(host, text, &ids);
            Err(refusal)
        }
    }
}

/// **Waits a window out and collects it**; answers the collect. Its regions go to `kept`, given back once no
/// move is in flight (a card with any job pending keeps every region, `unregister_region` `BUSY`).
pub(super) fn collect_window(
    host: &mut Host,
    text: &Resident,
    window: ImportWindow,
    kept: &mut Vec<u64>,
) -> tenta_device::plugin::repr::TransferAnswerRepr {
    let _ = wait_move(host, text, window.ticket, window.length, None);
    let answer = host
        .adapter
        .collect_transfer(&host.seat(text, 0), window.ticket)
        .expect("an import window collected");
    rank_extents(
        text,
        &format!(
            "import window ticket={} collected landed={}",
            window.ticket, answer.landed
        ),
    );
    assert_eq!(
        (answer.kind, answer.offset, answer.length),
        (TRANSFER_KIND_IMPORT, window.offset, window.length)
    );
    kept.extend(window.ids);
    answer
}

/// **The windows of one import a seat has in flight in these tests**: the limit AMD states (ABI 60).
const IMPORT_WINDOWS: usize = 4;

/// **Imports the image from `offset` on in windows of `window` bytes, four in flight**, collected in
/// order: every window short of the image's end lands with no positions; answers the last collect and
/// the windows moved. What a prefix's windows wrote is read back over group 30.
fn import_rest_in_windows(
    host: &mut Host,
    text: &Resident,
    imported: Imported,
    image: &[u8],
    from: (u64, u64),
    ticket: u64,
) -> (tenta_device::plugin::repr::TransferAnswerRepr, usize) {
    let (last, windows) = import_windows(host, text, imported, image, from, ticket);
    if let Imported::Prefix(share) = imported
        && last.positions > 0
    {
        imported_image_digest(host, text, ("windows", share.slot, share.positions), image);
    }
    (last, windows)
}

/// The windows of [`import_rest_in_windows`], for an engine that moves its images over group 44 alone.
pub(super) fn import_windows(
    host: &mut Host,
    text: &Resident,
    imported: Imported,
    image: &[u8],
    (mut offset, window): (u64, u64),
    mut ticket: u64,
) -> (tenta_device::plugin::repr::TransferAnswerRepr, usize) {
    let size = image.len() as u64;
    let mut flying = std::collections::VecDeque::new();
    let mut kept = Vec::new();
    let mut last = None;
    let mut windows = 0;
    while offset < size || !flying.is_empty() {
        while offset < size && flying.len() < IMPORT_WINDOWS {
            let length = window.min(size - offset);
            flying.push_back(
                enqueue_window(host, text, imported, image, (offset, length), ticket)
                    .expect("a window of the chain enqueued"),
            );
            offset += length;
            ticket += 1;
        }
        let Some(oldest) = flying.pop_front() else {
            break;
        };
        let end = oldest.offset + oldest.length;
        let answer = collect_window(host, text, oldest, &mut kept);
        windows += 1;
        assert_eq!(answer.landed, 1, "window {windows} lands");
        if end < size {
            assert_eq!(
                answer.positions, 0,
                "a window short of the end lands no positions"
            );
        }
        last = Some(answer);
    }
    unregister(host, text, &kept);
    (last.expect("a window"), windows)
}

/// The seat's blocks on every card, and every card's blocks in use.
fn seat_blocks(text: &Resident, slot: u32) -> Vec<(Vec<u32>, usize)> {
    executor::seat_blocks_for_a_test(text.model.0.raw, slot as usize).expect("the seat's blocks")
}

/// **Every rank's backed key/value extents at `at`** (the cap's second attempt, 2026-11-21): each card's
/// extents backed, the blocks its table may hand out, its blocks in use, the budget's free bytes and
/// its own mapped bytes, printed `tenta rank_extents at=.. backed=a,b limit=a,b in_use=a,b
/// budget_free=a,b own_mapped=a,b agree=yes|no`; answers whether every rank backed as many extents.
/// A model of another engine prints nothing and answers `true`.
fn rank_extents(text: &Resident, at: &str) -> bool {
    let raw = text.model.0.raw;
    let Ok(backing) = executor::kv_backing_for_a_test(raw) else {
        return true;
    };
    let in_use: Vec<usize> = executor::seat_blocks_for_a_test(raw, 0)
        .map(|cards| cards.iter().map(|card| card.1).collect())
        .unwrap_or_default();
    let own: Vec<u64> = executor::account_for_a_test(raw)
        .map(|cards| {
            cards
                .iter()
                .map(|card| card.map_or(0, |reading| reading.0))
                .collect()
        })
        .unwrap_or_default();
    let list = |values: Vec<String>| values.join(",");
    let backed: Vec<Option<usize>> = backing.iter().map(|card| card.map(|card| card.0)).collect();
    let agree = backed.windows(2).all(|pair| pair[0] == pair[1]);
    eprintln!(
        "tenta rank_extents at={at} backed={} limit={} in_use={} budget_free={} own_mapped={} agree={}",
        list(
            backed
                .iter()
                .map(|card| card.map_or("-".to_owned(), |b| b.to_string()))
                .collect()
        ),
        list(
            backing
                .iter()
                .map(|card| card.map_or("-".to_owned(), |c| c.1.to_string()))
                .collect()
        ),
        list(in_use.iter().map(ToString::to_string).collect()),
        list(
            backing
                .iter()
                .map(|card| card.map_or("-".to_owned(), |c| c.2.to_string()))
                .collect()
        ),
        list(own.iter().map(ToString::to_string).collect()),
        if agree { "yes" } else { "no" }
    );
    agree
}

/// **Eight moves in flight across three seats** (ABI 54, 55 and 60 beside one another, the model's
/// `max_in_flight`): seat 2 writes a prompt of one chunk (2,048 positions) and publishes it as handle 5,
/// whose image is exported asynchronously (held to the copy program's read); then four windows of seat
/// 0's import chain, two of seat 3's and two export windows of handle 5, every one enqueued before any is
/// collected, and a ninth refused. Every move lands, the export windows are the image's bytes, both chains
/// land the rest, and seats 0 and 3 step the row seat 2 steps (the prefix's cold seat) bit for bit. Then
/// seats 0, 3 and 2 are cut to nothing and the handle dropped. (A small prefix beside handle 1: on a pool
/// with no host store each import's first window backs the extents its image needs past the backed free
/// blocks, `ScheduleEngine::back_storeless_import`.)
fn moves_beside_one_another(
    host: &mut Host,
    text: &Resident,
    vocabulary: usize,
    prompts: &[Vec<u32>],
) {
    const POSITIONS: u64 = 2_048;
    let workspace = host.seat(text, 0);
    let third = host
        .adapter
        .acquire_seat(&workspace)
        .expect("an answer")
        .seat;
    let tokens: Vec<u32> = prompts
        .iter()
        .flatten()
        .copied()
        .cycle()
        .take(POSITIONS as usize)
        .collect();
    host.fresh_seat(text, 2, POSITIONS + 64);
    rank_extents(text, "moves beside one another: before seat 2's prompt");
    let row = host
        .prompt(text, 2, &tokens, 2_048, vocabulary)
        .expect("seat 2's prompt");
    rank_extents(text, "moves beside one another: after seat 2's prompt");
    let first = (argmax(&row), POSITIONS);
    let published = host
        .adapter
        .publish_prefix(&share(host, text, 2, 5, POSITIONS))
        .expect("publish_prefix");
    assert_eq!(published, 1, "seat 2's prefix publishes");
    let image = async_export_and_check(host, text, (2, 5), POSITIONS);
    let size = image.len() as u64;
    // at least eight windows of the image
    let window = (size / 8 / 4096).max(1) * 4096;
    let exported = share(host, text, 2, 5, POSITIONS);
    let zero = Imported::Prefix(share(host, text, 0, 6, POSITIONS));
    let other = Imported::Prefix(share(host, text, third, 7, POSITIONS));
    let mut kept = Vec::new();
    let started = Instant::now();
    let zero_windows: Vec<ImportWindow> = (0..IMPORT_WINDOWS as u64)
        .map(|at| {
            enqueue_window(host, text, zero, &image, (at * window, window), 201 + at)
                .expect("a window of seat 0's chain")
        })
        .collect();
    let other_windows: Vec<ImportWindow> = (0..2_u64)
        .map(|at| {
            enqueue_window(host, text, other, &image, (at * window, window), 211 + at)
                .expect("a window of the other seat's chain")
        })
        .collect();
    let mut exports = Vec::new();
    for at in 0..2_u64 {
        let (ids, segments) = regions_for(host, text, window);
        host.adapter
            .enqueue_export_prefix(&transfer(exported, at * window, size), &segments, 221 + at)
            .expect("an export window beside the imports");
        exports.push((221 + at, at * window, ids, segments));
    }
    assert!(
        enqueue_window(host, text, other, &image, (2 * window, window), 213).is_err(),
        "a ninth move is refused"
    );
    let enqueued = started.elapsed();
    for (ticket, offset, ids, segments) in exports {
        let (state, _, _) = wait_move(host, text, ticket, window, None);
        assert_eq!(state.state, TRANSFER_DONE, "{state:?}");
        let answer = host
            .adapter
            .collect_transfer(&host.seat(text, 0), ticket)
            .expect("an export window collected");
        assert_eq!(answer.landed, 1);
        let bytes = read_segments(host, text, &segments);
        assert!(
            bytes[..] == image[offset as usize..(offset + window) as usize],
            "an export window moved beside seven others is the image's bytes"
        );
        kept.extend(ids);
    }
    for window in zero_windows.into_iter().chain(other_windows) {
        let answer = collect_window(host, text, window, &mut kept);
        assert_eq!((answer.landed, answer.positions), (1, 0));
    }
    let seconds = started.elapsed().as_secs_f64();
    unregister(host, text, &kept);
    eprintln!(
        "windows: eight moves in flight across three seats (4 + 2 import windows, 2 export windows of {window} bytes \
         of a {size}-byte image): enqueued in {:.1} ms, all landed in {seconds:.3} s",
        enqueued.as_secs_f64() * 1e3
    );
    let (answer, _) = import_rest_in_windows(
        host,
        text,
        zero,
        &image,
        (IMPORT_WINDOWS as u64 * window, window),
        231,
    );
    assert_eq!(answer.positions, POSITIONS);
    let (answer, _) = import_rest_in_windows(host, text, other, &image, (2 * window, window), 251);
    assert_eq!(answer.positions, POSITIONS);
    for slot in [0, third] {
        host.adapter
            .reserve_seat(&host.seat(text, slot), POSITIONS + 64)
            .expect("the promise");
    }
    let rows = steps(
        host,
        text,
        &[
            (2, first.0, first.1),
            (0, first.0, first.1),
            (third, first.0, first.1),
        ],
        vocabulary,
    );
    let equal = |a: &[f32], b: &[f32]| a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits());
    eprintln!(
        "windows: the seats imported beside eight moves step the cold seat's row: {} and {}",
        equal(&rows[0], &rows[1]),
        equal(&rows[0], &rows[2])
    );
    assert!(
        rows[0].iter().all(|value| value.is_finite())
            && equal(&rows[0], &rows[1])
            && equal(&rows[0], &rows[2]),
        "both imported seats step the prefix's cold seat's row bit for bit"
    );
    for slot in [0, third, 2] {
        host.adapter
            .truncate_seat(&host.seat(text, slot), 0)
            .expect("cut to nothing");
    }
    host.adapter
        .drop_prefix(&share(host, text, 0, 5, 0))
        .expect("drop_prefix");
}

/// **The async road in chains of windows** (ABI 60), once seat 1's prefix is published and the seat cut:
/// the prefix exported asynchronously (held to the copy program's read) and dropped; then imported into
/// seat 0 in windows of an odd size: the first window maps every block on every card, a window out of
/// order between windows is refused `INVALID` with the chain standing (the seat's blocks unchanged, its
/// promise and step refused), two windows go in flight and the later is cancelled, which ends the chain
/// with the seat holding nothing and the pool's blocks in use as before; four windows go in flight, a
/// fifth is refused, and the first fails alone, which ends the chain with every later window's copies
/// settled at the give-back and the seat empty; then imported again in windows
/// of 256 MiB, four in flight, seat 2's prompt released and the pool relocated between two windows (the
/// importing seat's blocks unmoved), landing at the last window; seat 0's steps (the cold run's, held by
/// the caller); then seat 0's context moved as a seat image into seat 1 in chains of windows (one ended
/// by a truncate between windows, one landing), whose next step is seat 0's. Answers the prompt row and
/// seat 0's steps.
fn prefix_imported_in_windows(
    host: &mut Host,
    text: &Resident,
    (row, first): (Vec<f32>, (u32, u64)),
    vocabulary: usize,
    prompts: &[Vec<u32>],
) -> Vec<Vec<f32>> {
    let image = async_export_and_check(host, text, (1, 1), PREFIX_LONG as u64);
    moves_beside_one_another(host, text, vocabulary, prompts);
    host.adapter
        .drop_prefix(&share(host, text, 0, 1, 0))
        .expect("drop_prefix");
    let size = image.len() as u64;
    let into = Imported::Prefix(share(host, text, 0, 2, PREFIX_LONG as u64));
    let in_use = |text: &Resident| -> Vec<usize> {
        seat_blocks(text, 0).iter().map(|card| card.1).collect()
    };
    let before = in_use(text);
    let mut kept = Vec::new();
    // an odd window: a chain refused out of order, then cancelled mid-way
    let odd = (100 << 20) + 3 * 4096;
    assert!(
        size > 3 * odd,
        "an image of {size} bytes is several odd windows"
    );
    let started = Instant::now();
    let w0 = enqueue_window(host, text, into, &image, (0, odd), 41).expect("the first window");
    let answer = collect_window(host, text, w0, &mut kept);
    assert_eq!((answer.landed, answer.positions), (1, 0));
    let mapped = seat_blocks(text, 0);
    eprintln!(
        "windows: the first window of {odd} bytes mapped {:?} blocks of seat 0 in {:.1} ms, card by card",
        mapped.iter().map(|card| card.0.len()).collect::<Vec<_>>(),
        started.elapsed().as_secs_f64() * 1e3
    );
    assert!(
        mapped
            .iter()
            .all(|card| card.0.len() == PREFIX_LONG / crate::kernels::chunk::KV_BLOCK_POSITIONS),
        "the first window maps every block of the seat on every card"
    );
    let wrong = enqueue_window(host, text, into, &image, (2 * odd, odd), 42)
        .err()
        .expect("a window out of order is refused");
    assert_eq!(
        wrong.status(),
        tenta_device::plugin::status::Status::INVALID
    );
    assert!(
        host.adapter
            .reserve_seat(&host.seat(text, 0), PREFIX_LONG as u64 + 64)
            .is_err(),
        "a seat its chain holds takes no promise between windows"
    );
    assert!(
        steps_refused(host, text, 0, first, vocabulary),
        "a seat its chain holds takes no step between windows"
    );
    assert!(
        seat_blocks(text, 0) == mapped,
        "the refused window left the chain standing"
    );
    let w1 = enqueue_window(host, text, into, &image, (odd, odd), 43).expect("the next window");
    let w2 = enqueue_window(host, text, into, &image, (2 * odd, odd), 44)
        .expect("a second window in flight");
    host.adapter
        .cancel_transfer(&host.seat(text, 0), 44)
        .expect("the cancel");
    let a1 = collect_window(host, text, w1, &mut kept);
    let a2 = collect_window(host, text, w2, &mut kept);
    unregister(host, text, &std::mem::take(&mut kept));
    eprintln!(
        "windows: cancelled mid-chain: the windows collected landed {} and {}",
        a1.landed, a2.landed
    );
    assert_eq!(
        (a2.landed, a2.positions),
        (0, 0),
        "the cancelled window lands nothing"
    );
    let left = seat_blocks(text, 0);
    assert!(
        left.iter().all(|card| card.0.is_empty()),
        "the cancelled chain gave seat 0 back empty: {left:?}"
    );
    assert_eq!(
        in_use(text),
        before,
        "the pool holds what it held before the chain"
    );
    // four windows in flight, the first failing alone: the chain ends at its collect, every later
    // window's copies waited before the seat goes back, so nothing writes the blocks after it
    let flying: Vec<ImportWindow> = (0..IMPORT_WINDOWS as u64)
        .map(|at| {
            enqueue_window(host, text, into, &image, (at * odd, odd), 61 + at)
                .expect("a window of four in flight")
        })
        .collect();
    assert!(
        enqueue_window(host, text, into, &image, (4 * odd, odd), 65).is_err(),
        "a fifth window in flight is refused"
    );
    executor::fail_window_for_a_test(text.model.0.raw, 61);
    let mut flying = flying.into_iter();
    let failed = collect_window(
        host,
        text,
        flying.next().expect("the first window"),
        &mut kept,
    );
    let (idle, _) = executor::transfers_settled_for_a_test(text.model.0.raw, &[]);
    let left = seat_blocks(text, 0);
    eprintln!(
        "windows: the first of four windows failed: landed {}, every card's copies settled at the give-back: {idle}",
        failed.landed
    );
    assert_eq!(failed.landed, 0, "the failed window lands nothing");
    assert!(
        idle,
        "no copy of a later window is pending once the seat is given back"
    );
    assert!(
        left.iter().all(|card| card.0.is_empty()),
        "the failed chain gave seat 0 back empty: {left:?}"
    );
    for window in flying {
        let answer = collect_window(host, text, window, &mut kept);
        assert_eq!(
            (answer.landed, answer.positions),
            (0, 0),
            "a later window of an ended chain"
        );
    }
    unregister(host, text, &std::mem::take(&mut kept));
    assert_eq!(
        in_use(text),
        before,
        "the pool holds what it held before the chain"
    );
    // windows of 256 MiB, four in flight; seat 2's prompt released and the pool relocated between two
    // windows
    let mut beside = Beside::new(2, beside_tokens(prompts), 0);
    assert!(beside.advance(host, text, vocabulary), "seat 2's prompt");
    let window = 256 << 20;
    let started = Instant::now();
    let mut flying: std::collections::VecDeque<ImportWindow> = (0..IMPORT_WINDOWS as u64)
        .map(|at| {
            enqueue_window(host, text, into, &image, (at * window, window), 51 + at)
                .expect("a window of four in flight")
        })
        .collect();
    let answer = collect_window(host, text, flying.pop_front().expect("a window"), &mut kept);
    assert_eq!((answer.landed, answer.positions), (1, 0));
    let mapped = seat_blocks(text, 0);
    let span = |blocks: &[u32]| (blocks.iter().min().copied(), blocks.iter().max().copied());
    eprintln!(
        "windows: between windows seat 0 holds blocks {:?}, seat 2 {:?} (card 0), backing {:?}",
        span(&mapped[0].0),
        span(&seat_blocks(text, 2)[0].0),
        executor::kv_backing_for_a_test(text.model.0.raw).expect("the backing")
    );
    host.adapter
        .release_seat(&host.seat(text, 2))
        .expect("seat 2's request ends between the windows");
    for window in flying {
        let answer = collect_window(host, text, window, &mut kept);
        assert_eq!((answer.landed, answer.positions), (1, 0));
    }
    unregister(host, text, &std::mem::take(&mut kept));
    let (relocated, _) =
        executor::relocate_kv_for_a_test(text.model.0.raw).expect("the relocation");
    let after = seat_blocks(text, 0);
    eprintln!(
        "windows: seat 2 released between windows, the relocation moved {relocated:?} (blocks, extents) \
         card by card; seat 0's blocks unmoved: {}",
        after.iter().zip(&mapped).all(|(a, b)| a.0 == b.0)
    );
    assert!(
        after.iter().zip(&mapped).all(|(a, b)| a.0 == b.0),
        "no release or relocation moves an import chain's blocks between its windows"
    );
    let (answer, windows) = import_rest_in_windows(
        host,
        text,
        into,
        &image,
        (IMPORT_WINDOWS as u64 * window, window),
        55,
    );
    let seconds = started.elapsed().as_secs_f64();
    assert_eq!(
        (answer.landed, answer.positions),
        (1, PREFIX_LONG as u64),
        "the last window lands the seat at the prefix's positions"
    );
    eprintln!(
        "windows: the prefix of {size} bytes imported in {} windows of {window} bytes in {seconds:.3} s ({:.2} GB/s)",
        windows + IMPORT_WINDOWS,
        size as f64 / seconds / 1e9
    );
    host.adapter
        .reserve_seat(&host.seat(text, 0), PREFIX_LONG as u64 + 64)
        .expect("the promise");
    let mut rows = vec![row];
    rows.extend(walk(host, text, 0, first, vocabulary, PREFIX_STEPS));
    let stands = PREFIX_LONG as u64 + PREFIX_STEPS as u64;
    let next = (argmax(rows.last().expect("a step")), stands);
    seat_imported_in_windows(host, text, (0, 1), stands, next, vocabulary);
    rows
}

/// **A seat image imported in chains of windows** (ABI 60): `from`'s whole context (`stands`
/// positions) read by group 43's windows; a chain into the empty seat `into` ended by a truncate between
/// its windows (the seat then holding nothing); the image imported in odd windows, four in flight, the
/// seat landing at the last; `into`'s step of `next` answers `from`'s row bit for bit.
fn seat_imported_in_windows(
    host: &mut Host,
    text: &Resident,
    (from, into): (u32, u32),
    stands: u64,
    (token, position): (u32, u64),
    vocabulary: usize,
) {
    let size = host
        .adapter
        .export_seat(&seat_image(host.seat(text, from), stands, 0, 0), &mut [])
        .expect("the seat image query");
    assert!(size > 0, "seat {from} moves as an image");
    let window = tenta_device::plugin::repr::PREFIX_TRANSFER_WINDOW_BYTES as u64;
    let mut image = vec![0_u8; size as usize];
    let mut offset = 0;
    while offset < size {
        let length = window.min(size - offset);
        host.adapter
            .export_seat(
                &seat_image(host.seat(text, from), stands, offset, size),
                &mut image[offset as usize..(offset + length) as usize],
            )
            .expect("a seat image window");
        offset += length;
    }
    // an export chain of `from` with a relocation between its windows (ABI 55): every window is planned
    // from the seat's blocks at its enqueue, and a relocation copies a block whole before its row moves,
    // so the windows laid end to end are group 43's image wherever the blocks went
    let third = size.div_ceil(3).next_multiple_of(4096);
    let mut chained = Vec::with_capacity(size as usize);
    let (mut offset, mut ticket) = (0, 85);
    let mut moved_between = Vec::new();
    while offset < size {
        let length = third.min(size - offset);
        let (ids, segments) = regions_for(host, text, length);
        host.adapter
            .enqueue_export_seat(
                &seat_image(host.seat(text, from), stands, offset, size),
                &segments,
                ticket,
            )
            .expect("an export window enqueued");
        let (state, _, _) = wait_move(host, text, ticket, length, None);
        assert_eq!(state.state, TRANSFER_DONE, "{state:?}");
        host.adapter
            .collect_transfer(&host.seat(text, 0), ticket)
            .expect("an export window collected");
        chained.extend(read_segments(host, text, &segments));
        unregister(host, text, &ids);
        offset += length;
        ticket += 1;
        if offset < size {
            let before = seat_blocks(text, from);
            let (relocated, _) =
                executor::relocate_kv_for_a_test(text.model.0.raw).expect("the relocation");
            let after = seat_blocks(text, from);
            moved_between.push((
                relocated,
                after
                    .iter()
                    .zip(&before)
                    .map(|(a, b)| a.0.iter().zip(&b.0).filter(|(x, y)| x != y).count())
                    .collect::<Vec<_>>(),
            ));
        }
    }
    let first = chained.iter().zip(&image).position(|(a, b)| a != b);
    eprintln!(
        "windows: seat {from} exported in a chain with a relocation between its windows: (moved, extents) and \
         seat {from}'s blocks renumbered, card by card: {moved_between:?}; the image is group 43's: {}",
        first.is_none() && chained.len() == image.len()
    );
    assert!(
        chained.len() == image.len() && first.is_none(),
        "an export chain relocated between its windows is group 43's image from byte {first:?}"
    );
    host.adapter
        .truncate_seat(&host.seat(text, into), 0)
        .expect("cut to nothing");
    let imported = Imported::Seat(host.seat(text, into), stands);
    let mut kept = Vec::new();
    let odd = (96 << 20) + 5 * 4096;
    let w0 = enqueue_window(host, text, imported, &image, (0, odd), 81).expect("the first window");
    let answer = collect_window(host, text, w0, &mut kept);
    assert_eq!((answer.landed, answer.positions), (1, 0));
    assert!(
        steps_refused(host, text, into, (token, position), vocabulary),
        "a seat its chain holds takes no step between windows"
    );
    // a truncate to positions past what the chain's seat holds (nothing yet: its positions land at the
    // last window) is admitted, and ends the chain too
    host.adapter
        .truncate_seat(&host.seat(text, into), 5)
        .expect("a truncate between windows ends the chain");
    unregister(host, text, &kept);
    let left = seat_blocks(text, into);
    assert!(
        left.iter().all(|card| card.0.is_empty()),
        "the abandoned chain's seat holds {left:?}"
    );
    let started = Instant::now();
    let (answer, windows) = import_rest_in_windows(host, text, imported, &image, (0, odd), 82);
    assert_eq!(
        (answer.landed, answer.positions),
        (1, stands),
        "the last window lands the seat at the range's end"
    );
    eprintln!(
        "windows: seat {from}'s image of {size} bytes imported into seat {into} in {windows} windows of {odd} \
         bytes in {:.3} s",
        started.elapsed().as_secs_f64()
    );
    host.adapter
        .reserve_seat(&host.seat(text, into), stands + 64)
        .expect("the promise");
    let rows = steps(
        host,
        text,
        &[(from, token, position), (into, token, position)],
        vocabulary,
    );
    let equal = rows[0]
        .iter()
        .zip(&rows[1])
        .all(|(a, b)| a.to_bits() == b.to_bits());
    eprintln!(
        "windows: seat {into}, imported in windows from seat {from}'s image, steps its row: {equal}"
    );
    assert!(equal, "the imported seat steps the exported seat's row");
}

/// **A seat's image read by group 43's windows into registered regions' own spans** (what the host's sink does where
/// its image lies in the move pool's chunks, `image_export::WholeImage::lend`): each window's buffer is a lent
/// region's bytes, so a card copies its stretch of the window straight into the region and the host copies nothing
/// but the header (`CardTransfer::land`). The first window holds the header before the first card's bytes, a window
/// of two cards holds both, and a region's last window is shorter than the others (each a whole number of the
/// image's sixteen-byte quads, as the host's windows are). Answers the regions' bytes laid end to end.
///
/// **Mutation (run on the card).** Answer `Ok` from `AmdBanks::land` without enqueuing its copies: the regions keep
/// their zeros past the header and the caller's comparison fails, so the bytes compared were landed, not read out of a
/// bank.
fn seat_image_landed_in_regions(
    host: &mut Host,
    text: &Resident,
    from: u32,
    (stands, size): (u64, u64),
) -> Vec<u8> {
    let workspace = host.seat(text, 0);
    // regions whose stretch of the image begins a page in and runs to the region's end
    let (mut ids, mut segments, mut left) = (Vec::new(), Vec::new(), size);
    while left > 0 {
        let id = host
            .adapter
            .register_region(
                &workspace,
                tenta_device::plugin::ffi::TransferRegion::zeroed(REGION_BYTES).expect("pages"),
            )
            .expect("a region");
        let length = left.min(REGION_BYTES - 4096);
        segments.push(TransferSegmentRepr {
            region: id,
            offset: 4096,
            length,
        });
        ids.push(id);
        left -= length;
    }
    let window = tenta_device::plugin::repr::PREFIX_TRANSFER_WINDOW_BYTES as u64;
    let mut offset = 0;
    for segment in &segments {
        let mut writer = host
            .adapter
            .region_writer(&workspace, segment.region)
            .expect("a region lent to the export");
        let (mut at, end) = (segment.offset, segment.offset + segment.length);
        while at < end {
            let length = window.min(end - at);
            host.adapter
                .export_seat(
                    &seat_image(host.seat(text, from), stands, offset, size),
                    &mut writer.bytes_mut()[at as usize..(at + length) as usize],
                )
                .expect("a seat image window landed in its region");
            at += length;
            offset += length;
        }
        drop(writer);
    }
    assert_eq!(offset, size, "the windows cover the image");
    let image = read_segments(host, text, &segments);
    unregister(host, text, &ids);
    image
}

/// A group 43 word over `slot`'s whole context of `len` positions.
fn seat_image(
    seat: tenta_device::plugin::repr::SeatContextRepr,
    len: u64,
    offset: u64,
    image_bytes: u64,
) -> SeatImageRepr {
    SeatImageRepr {
        struct_size: std::mem::size_of::<SeatImageRepr>(),
        seat,
        start: 0,
        len,
        offset,
        image_bytes,
        flags: 0,
        reserved: 0,
    }
}

/// **A seat's image moved asynchronously is group 43's**: `from`'s whole context (`stands` positions) read by group
/// 43's windows and exported asynchronously into registered regions, the two images byte for byte the same; imported
/// asynchronously into the empty seat `into`, whose step of `next` answers `from`'s row bit for bit.
fn seat_image_moved_asynchronously(
    host: &mut Host,
    text: &Resident,
    (from, into): (u32, u32),
    stands: u64,
    (token, position): (u32, u64),
    vocabulary: usize,
) {
    let size = host
        .adapter
        .export_seat(&seat_image(host.seat(text, from), stands, 0, 0), &mut [])
        .expect("the seat image query");
    assert!(size > 0, "seat {from} moves as an image");
    let window = tenta_device::plugin::repr::PREFIX_TRANSFER_WINDOW_BYTES as u64;
    let mut windows = vec![0_u8; size as usize];
    let mut offset = 0;
    while offset < size {
        let length = window.min(size - offset);
        host.adapter
            .export_seat(
                &seat_image(host.seat(text, from), stands, offset, size),
                &mut windows[offset as usize..(offset + length) as usize],
            )
            .expect("a seat image window");
        offset += length;
    }
    let (ids, segments) = regions_for(host, text, size);
    host.adapter
        .enqueue_export_seat(
            &seat_image(host.seat(text, from), stands, 0, size),
            &segments,
            31,
        )
        .expect("the seat export enqueued");
    assert!(
        steps_refused(host, text, from, (token, position), vocabulary),
        "an export-pending seat takes no step"
    );
    let (state, _, _) = wait_move(host, text, 31, size, None);
    assert_eq!(state.state, TRANSFER_DONE, "{state:?}");
    let answer = host
        .adapter
        .collect_transfer(&host.seat(text, 0), 31)
        .expect("the seat export collected");
    assert_eq!((answer.kind, answer.landed), (TRANSFER_KIND_EXPORT, 1));
    let image = read_segments(host, text, &segments);
    unregister(host, text, &ids);
    let first = image.iter().zip(&windows).position(|(a, b)| a != b);
    assert!(
        image.len() == windows.len() && first.is_none(),
        "the async seat image is group 43's from byte {first:?}"
    );
    eprintln!("async: seat {from}'s image of {size} bytes is group 43's");
    // in a chain of windows (ABI 55), another seat stepping between them and the chained seat held
    let chained = seat_exported_in_a_chain(
        host,
        text,
        from,
        (stands, size),
        (token, position),
        vocabulary,
    );
    let first = chained.iter().zip(&windows).position(|(a, b)| a != b);
    assert!(
        chained.len() == windows.len() && first.is_none(),
        "the chain's windows laid end to end are group 43's image from byte {first:?}"
    );
    // group 43's windows again, each one a lent region's own span: the cards copy straight into it
    let landed = seat_image_landed_in_regions(host, text, from, (stands, size));
    let first = landed.iter().zip(&windows).position(|(a, b)| a != b);
    assert!(
        landed.len() == windows.len() && first.is_none(),
        "the windows landed in regions are group 43's image from byte {first:?}"
    );
    eprintln!(
        "landed: seat {from}'s image of {size} bytes, copied by the cards into regions, is group 43's"
    );
    host.adapter
        .truncate_seat(&host.seat(text, into), 0)
        .expect("cut to nothing");
    let (ids, segments) = regions_for(host, text, size);
    write_segments(host, text, &segments, &image);
    host.adapter
        .enqueue_import_seat(
            &seat_image(host.seat(text, into), stands, 0, size),
            &segments,
            32,
        )
        .expect("the seat import enqueued");
    let (state, _, _) = wait_move(host, text, 32, size, None);
    assert_eq!(state.state, TRANSFER_DONE, "{state:?}");
    let answer = host
        .adapter
        .collect_transfer(&host.seat(text, 0), 32)
        .expect("the seat import collected");
    assert_eq!(
        (answer.kind, answer.landed, answer.positions),
        (TRANSFER_KIND_IMPORT, 1, stands)
    );
    unregister(host, text, &ids);
    host.adapter
        .reserve_seat(&host.seat(text, into), stands + 64)
        .expect("the promise");
    let rows = steps(
        host,
        text,
        &[(from, token, position), (into, token, position)],
        vocabulary,
    );
    let equal = rows[0]
        .iter()
        .zip(&rows[1])
        .all(|(a, b)| a.to_bits() == b.to_bits());
    eprintln!("async: seat {into}, imported from seat {from}'s image, steps its row: {equal}");
    assert!(equal, "the imported seat steps the exported seat's row");
    // a chain abandoned between windows by a release (ABI 55): the seat released, its blocks back
    let stands = stands + 1;
    let size = host
        .adapter
        .export_seat(&seat_image(host.seat(text, into), stands, 0, 0), &mut [])
        .expect("the seat image query");
    let window = size.div_ceil(3).next_multiple_of(4096);
    let (ids, segments) = regions_for(host, text, window);
    host.adapter
        .enqueue_export_seat(
            &seat_image(host.seat(text, into), stands, 0, size),
            &segments,
            51,
        )
        .expect("the chain's first window");
    let (state, _, _) = wait_move(host, text, 51, window, None);
    assert_eq!(state.state, TRANSFER_DONE, "{state:?}");
    let answer = host
        .adapter
        .collect_transfer(&host.seat(text, 0), 51)
        .expect("the first window collected");
    assert_eq!((answer.offset, answer.length), (0, window));
    unregister(host, text, &ids);
    assert!(
        steps_refused(host, text, into, (token, position + 1), vocabulary),
        "a seat a chain holds takes no step between windows"
    );
    host.adapter
        .release_seat(&host.seat(text, into))
        .expect("a release between windows ends the chain");
    host.adapter
        .truncate_seat(&host.seat(text, into), 0)
        .expect("cut to nothing");
    let left: Vec<usize> = tier(text, into as usize)
        .iter()
        .map(|card| card.1.2)
        .collect();
    eprintln!("async: the abandoned chain's seat {into} holds {left:?} blocks, card by card");
    assert!(left.iter().all(|blocks| *blocks == 0), "{left:?}");
}

/// **A prefix exported in windows** (ABI 55): windows of a third of the image, each its own move
/// into its own regions, recomputed from the held handle at its enqueue; answers them laid end to
/// end, each collect naming its own window.
fn prefix_exported_in_windows(
    host: &mut Host,
    text: &Resident,
    (slot, handle): (u32, u64),
    positions: u64,
    size: u64,
) -> Vec<u8> {
    let exported = share(host, text, slot, handle, positions);
    let window = size.div_ceil(3).next_multiple_of(4096);
    let mut image = Vec::with_capacity(size as usize);
    let mut offset = 0;
    let mut ticket = 61;
    while offset < size {
        let length = window.min(size - offset);
        let (ids, segments) = regions_for(host, text, length);
        host.adapter
            .enqueue_export_prefix(&transfer(exported, offset, size), &segments, ticket)
            .expect("an export window enqueued");
        let (state, _, _) = wait_move(host, text, ticket, length, None);
        assert_eq!(state.state, TRANSFER_DONE, "{state:?}");
        assert_eq!(state.bytes_moved, length, "a poll counts the window");
        let answer = host
            .adapter
            .collect_transfer(&host.seat(text, 0), ticket)
            .expect("an export window collected");
        assert_eq!(
            (
                answer.landed,
                answer.image_bytes,
                answer.offset,
                answer.length
            ),
            (1, size, offset, length)
        );
        image.extend(read_segments(host, text, &segments));
        unregister(host, text, &ids);
        offset += length;
        ticket += 1;
    }
    eprintln!("async: the prefix exported in windows of {window} bytes");
    image
}

/// **A seat exported in a chain of windows** (ABI 55): a third of the image a window, each starting
/// where the last ended; between windows the chained seat's step answers `BUSY` and seat 2 steps
/// beside it; a window out of order is refused. Answers the windows laid end to end.
fn seat_exported_in_a_chain(
    host: &mut Host,
    text: &Resident,
    from: u32,
    (stands, size): (u64, u64),
    (token, position): (u32, u64),
    vocabulary: usize,
) -> Vec<u8> {
    let window = size.div_ceil(3).next_multiple_of(4096);
    let mut image = Vec::with_capacity(size as usize);
    let mut offset = 0;
    let mut ticket = 71;
    let mut beside = 0;
    while offset < size {
        let length = window.min(size - offset);
        let (ids, segments) = regions_for(host, text, length);
        if offset > 0 {
            // a window that does not start where the last ended is refused with no effect
            // one page, so the refusal is the chain's rule and not the window's length
            let page = [TransferSegmentRepr {
                region: segments[0].region,
                offset: segments[0].offset,
                length: 4096,
            }];
            let wrong = host.adapter.enqueue_export_seat(
                &seat_image(host.seat(text, from), stands, offset + 4096, size),
                &page,
                ticket,
            );
            assert!(wrong.is_err(), "a window out of order is refused");
        }
        host.adapter
            .enqueue_export_seat(
                &seat_image(host.seat(text, from), stands, offset, size),
                &segments,
                ticket,
            )
            .expect("a chain window enqueued");
        let (state, _, _) = wait_move(host, text, ticket, length, None);
        assert_eq!(state.state, TRANSFER_DONE, "{state:?}");
        let answer = host
            .adapter
            .collect_transfer(&host.seat(text, 0), ticket)
            .expect("a chain window collected");
        assert_eq!((answer.offset, answer.length), (offset, length));
        image.extend(read_segments(host, text, &segments));
        unregister(host, text, &ids);
        offset += length;
        ticket += 1;
        if offset < size {
            assert!(
                steps_refused(host, text, from, (token, position), vocabulary),
                "a seat its chain holds takes no step between windows"
            );
            // another seat steps beside the held one
            host.step(
                text,
                2,
                1,
                (1_536 + PREFIX_STEPS + beside) as u64,
                vocabulary,
            )
            .expect("another seat steps between the chain's windows");
            beside += 1;
        }
    }
    eprintln!(
        "async: seat {from} exported in a chain of windows of {window} bytes, seat 2 stepping {beside} times between them"
    );
    image
}

/// Whether a step of `slot` is refused now.
fn steps_refused(
    host: &mut Host,
    text: &Resident,
    slot: u32,
    (token, position): (u32, u64),
    vocabulary: usize,
) -> bool {
    host.step(text, slot, token, position, vocabulary).is_err()
}

/// **A long prefix moved asynchronously is group 30's image and imports with the cold rows** (one card, the served
/// FP8 cache): the export and the import run while another seat steps its own rows, a cancelled import rolls back,
/// and a seat's image moves as group 43's.
#[test]
#[ignore = "opens /dev/kfd and needs qwen38-27b-mxfp4-w4a4.gguf (TENTA_QWEN38_MXFP4)"]
fn a_prefix_moved_asynchronously_is_group_30s_image_and_imports_with_the_cold_rows() {
    let qwen = path(
        "TENTA_QWEN38_MXFP4",
        tenta_test_models::path("bench/qwen38-27b-mxfp4-w4a4.gguf"),
    );
    let cold = prefix_over_the_store(Road::Resident, Mover::Windows, false, &qwen);
    let moved = prefix_moved_whole(false, Mover::Async, &qwen);
    moved_rows_are_cold(&cold, &moved);
}

/// **The same on the tensor pair**: one ticket over both cards, each card's part by its own copy engine.
#[test]
#[ignore = "opens /dev/kfd on both cards and needs qwen38-27b-mxfp4-w4a4.gguf (TENTA_QWEN38_MXFP4)"]
fn a_prefix_moved_asynchronously_is_group_30s_image_and_imports_with_the_cold_rows_on_the_pair() {
    let qwen = path(
        "TENTA_QWEN38_MXFP4",
        tenta_test_models::path("bench/qwen38-27b-mxfp4-w4a4.gguf"),
    );
    let cold = prefix_over_the_store(Road::Resident, Mover::Windows, true, &qwen);
    let moved = prefix_moved_whole(true, Mover::Async, &qwen);
    moved_rows_are_cold(&cold, &moved);
}

/// **A long prefix and a seat image imported in chains of windows land with the cold rows** (ABI 60, one card, the
/// served FP8 cache): windows of 256 MiB and of an odd size, four in flight (the first of four failing alone); a window out of order refused with the chain
/// standing; a cancel mid-chain giving the seat back empty; a release and a relocation between windows moving none of
/// the importing seat's blocks; a truncate between windows ending a seat image's chain.
#[test]
#[ignore = "opens /dev/kfd and needs qwen38-27b-mxfp4-w4a4.gguf (TENTA_QWEN38_MXFP4)"]
fn a_prefix_and_a_seat_imported_in_windows_land_with_the_cold_rows() {
    let qwen = path(
        "TENTA_QWEN38_MXFP4",
        tenta_test_models::path("bench/qwen38-27b-mxfp4-w4a4.gguf"),
    );
    let cold = prefix_over_the_store(Road::Resident, Mover::Windows, false, &qwen);
    let moved = prefix_moved_whole(false, Mover::AsyncWindows, &qwen);
    moved_rows_are_cold(&cold, &moved);
}

/// **The same on the tensor pair**: every block of both cards mapped at the first window, a window reaching one card or
/// both.
#[test]
#[ignore = "opens /dev/kfd on both cards and needs qwen38-27b-mxfp4-w4a4.gguf (TENTA_QWEN38_MXFP4)"]
fn a_prefix_and_a_seat_imported_in_windows_land_with_the_cold_rows_on_the_pair() {
    let qwen = path(
        "TENTA_QWEN38_MXFP4",
        tenta_test_models::path("bench/qwen38-27b-mxfp4-w4a4.gguf"),
    );
    let cold = prefix_over_the_store(Road::Resident, Mover::Windows, true, &qwen);
    let moved = prefix_moved_whole(true, Mover::AsyncWindows, &qwen);
    moved_rows_are_cold(&cold, &moved);
}

// ---- a placement read between the windows of an import, beside a parked piece (fix (a) of 2026-11-20) -------------

/// The card's one byte budget of the parked-read test's two Qwen 3.5 0.8B models, both models'.
const PARKED_P: u64 = 4 << 30;
/// The ids each workspace of that test holds.
const PARKED_IDS: u32 = 4;
/// The prefix the reading model imports: one prompt pass of 2,048 positions (one snapshot point).
const PARKED_PREFIX: u64 = 2_048;
/// What one Qwen 3.5 0.8B state record is charged of the budget, so what each credit gives back: 20 MiB.
const PARKED_RECORD: u64 = 20 << 20;

/// **One placement read of `reader`'s pool** (`get_seat_capacity` on the anchor seat, the report the host's
/// `advance_import_chain` refreshes between windows), timed: whether a card held a parked piece as it began (the read's
/// parked branch: `settle_beside`, `credit_card_parked`, the sweep), the wall time, and the report, held sane at every
/// read (`free <= blocks`, `store_free <= store_blocks`, `leaving <= blocks`). Printed `placement_read label=..
/// parked=.. elapsed_ms=..` (a figure for the next slice, never asserted).
fn placement_read(
    host: &mut Host,
    reader: &Resident,
    label: &str,
) -> (
    bool,
    Duration,
    tenta_device::plugin::repr::PlacementReportRepr,
) {
    let parked = executor::card_parked_for_a_test(reader.model.0.raw).expect("the reader's cards");
    let started = Instant::now();
    let (_, report) = host
        .adapter
        .get_seat_capacity(&host.seat(reader, 0))
        .expect("the placement report");
    let elapsed = started.elapsed();
    eprintln!(
        "placement_read label={label} parked={parked} elapsed_ms={:.3} blocks={} free={} store_blocks={} \
         store_free={} leaving={} still_parked={}",
        elapsed.as_secs_f64() * 1e3,
        report.blocks,
        report.free,
        report.store_blocks,
        report.store_free,
        report.leaving,
        executor::card_parked_for_a_test(reader.model.0.raw).expect("the reader's cards")
    );
    assert!(report.free <= report.blocks, "{label}: {report:?}");
    assert!(
        report.store_free <= report.store_blocks,
        "{label}: {report:?}"
    );
    assert!(report.leaving <= report.blocks, "{label}: {report:?}");
    (parked, elapsed, report)
}

/// **Every card's own mapped bytes of `model`'s account of the card's one budget** (a retired record parked on a card
/// stays in it until it is credited).
fn own_mapped(model: &Resident) -> Vec<u64> {
    executor::account_for_a_test(model.model.0.raw)
        .expect("the cards")
        .iter()
        .map(|card| card.expect("an account of the card").0)
        .collect()
}

/// Whether every card's figure of `now` is below `parked`'s: the parked piece was credited on every card.
fn credited_on_every_card(parked: &[u64], now: &[u64]) -> bool {
    parked.len() == now.len() && parked.iter().zip(now).all(|(parked, now)| now < parked)
}

/// **Holds a credit to exactly one state record on every card**: `parked`'s figure less `now`'s is [`PARKED_RECORD`].
fn credited_one_record(piece: &str, parked: &[u64], now: &[u64]) {
    let fell: Vec<u64> = parked
        .iter()
        .zip(now)
        .map(|(parked, now)| parked.saturating_sub(*now))
        .collect();
    assert!(
        parked.len() == now.len() && fell.iter().all(|&fell| fell == PARKED_RECORD),
        "piece {piece}'s credit gave back {fell:?} B, one record is {PARKED_RECORD}: {parked:?} -> {now:?}"
    );
}

/// **A placement read between the windows of an import, beside a parked piece** (the reading of fix (a), 2026-11-21):
/// two Qwen 3.5 0.8B models under one `P`, the reader X (one card, or with `pair` a tensor pair over both cards) and Y,
/// always whole on the first card (a tensor group's ranks give no spare record back at a retire, `trim_shared_tail`, so
/// only a one-card model's record parks; on the pair Y's record parks on X's rank 0's card, which X's `card_parked()`
/// reads). X writes a prompt of 2,048 positions on seat 0, publishes it, exports it asynchronously (the image) and walks
/// seat 0 on (the cold rows); then X imports the image into seat 1 in a group 44 chain of four windows, reading its
/// placement report (as the host's `advance_import_chain` reads it between windows) with one of Y's retired records
/// parked on the card behind X's committed copy queue:
///
/// - **window 0 in flight** (piece A, Y's seat 0, retired right after window 0's enqueue): a read at once, and a read
///   half a second later with the window still uncollected;
/// - **between window 0's collect and window 1's enqueue** (piece B, Y's seat 1, retired beside X's handle exported again
///   asynchronously and not polled): since the card-wide advance (slice 3a-3b) Y's own retire reads X's finished
///   copies, so the record parks behind nothing and the read finds nothing parked;
/// - **window 1 in flight, then between its collect and window 2's enqueue** (piece C, Y's seat 2, retired behind
///   window 1): a read in flight and one after the collect;
/// - windows 2 and 3 with a read in flight and after each collect (nothing parked: the unswept reads' figure).
///
/// Every window is accepted and lands; no read moves seat 1's blocks; each piece is credited by a read after the copies
/// it waited behind completed (Y's account falls each time) and nothing stays parked; the seat stands at the image's
/// positions, its prefix exports the image byte for byte, and its steps are the cold seat's bit for bit; X's second
/// export collects as if nothing had touched it, the image again. Every read's wall time is printed (never asserted).
fn placement_reads_between_import_windows(pair: bool) {
    use tenta_device::plugin::repr::WorkspacePolicyRepr;
    let qwen = path(
        "TENTA_QWEN35_08B",
        tenta_test_models::path("bench/Qwen3.5-0.8B-Q4_K_M.gguf"),
    );
    let _lock = executor::plugin_lock();
    executor::reset();
    let mut host = if pair {
        Host::open_pair()
    } else {
        Host::open()
    };
    host.plan = Some(vec![
        PrecisionRoleRepr::request(
            role::PROMPT_PASS,
            PrecisionRoleRepr::PREFERRED,
            PrecisionRoleRepr::NATIVE,
            [PARKED_PREFIX, 0, 0, 0],
        ),
        PrecisionRoleRepr::request(
            role::POOL_ACCOUNTING,
            PrecisionRoleRepr::REQUIRED,
            PrecisionRoleRepr::NATIVE,
            [1, 0, 0, 0],
        ),
    ]);
    host.pool = Some((WorkspacePolicyRepr::POOL_ONE_BUDGET, PARKED_P));
    let load = |host: &mut Host, tensor: bool| {
        try_load_qwen_spanning(host, &qwen, PARKED_IDS, 8_192, tensor, PARKED_PREFIX)
            .unwrap_or_else(|(refusal, detail)| panic!("sealed: {refusal:?}: {detail}"))
    };
    let (x, vocabulary, prompts) = load(&mut host, pair);
    let (y, _, _) = load(&mut host, false);
    let committed = |model: &Resident| {
        executor::copy_queue_committed_for_a_test(model.model.0.raw)
            .expect("the model's card")
            .map(|(_, committed)| committed)
    };
    let parked = |model: &Resident| {
        executor::card_parked_for_a_test(model.model.0.raw).expect("the model's cards")
    };
    let long: Vec<u32> = prompts
        .iter()
        .flatten()
        .copied()
        .cycle()
        .take(PARKED_PREFIX as usize)
        .collect();
    // ---- X: seat 0's prefix published and exported (the image), seat 0 walked on (the cold rows) ---------------
    let x_workspace = host.seat(&x, 0);
    for slot in 0..2_u32 {
        let answer = host.adapter.acquire_seat(&x_workspace).expect("an answer");
        assert_eq!(answer.seat, slot, "the lowest free id");
    }
    host.adapter
        .set_snapshot_budget(&x_workspace, 1 << 30)
        .expect("X's snapshot budget");
    host.fresh_seat(&x, 0, PARKED_PREFIX + 64);
    let row = host
        .prompt(&x, 0, &long, PARKED_PREFIX as usize, vocabulary)
        .expect("X's prompt");
    let first = (argmax(&row), PARKED_PREFIX);
    let x_share = share(&host, &x, 0, 1, PARKED_PREFIX);
    assert_eq!(
        host.adapter
            .publish_prefix(&x_share)
            .expect("publish_prefix"),
        1,
        "X's prefix publishes"
    );
    let image = async_export_and_check(&mut host, &x, (0, 1), PARKED_PREFIX);
    let size = image.len() as u64;
    let cold = walk(&mut host, &x, 0, first, vocabulary, PREFIX_STEPS);
    // the regions of X's second export of the handle (piece B's committed queue)
    let (export_ids, export_segments) = regions_for(&mut host, &x, size);
    // ---- Y: three seats prompted and released, each retired between the chain's windows ------------------------
    let y_workspace = host.seat(&y, 0);
    for slot in 0..3_u32 {
        let answer = host.adapter.acquire_seat(&y_workspace).expect("an answer");
        assert_eq!(answer.seat, slot, "the lowest free id");
        let prompt = &prompts[slot as usize];
        host.fresh_seat(&y, slot, prompt.len() as u64 + 16);
        host.prompt(&y, slot, prompt, PARKED_PREFIX as usize, vocabulary)
            .expect("Y's prompt");
        host.adapter
            .release_seat(&host.seat(&y, slot))
            .expect("Y's request ends");
    }
    // ---- the chain: four windows into X's seat 1 ----------------------------------------------------------------
    let window = (size / 4).div_ceil(4096) * 4096;
    assert!(
        size > 3 * window && size <= 4 * window,
        "an image of {size} bytes is four windows of {window}"
    );
    let into = Imported::Prefix(share(&host, &x, 1, 2, PARKED_PREFIX));
    let mut kept = Vec::new();
    let mut reads: Vec<(String, bool, Duration)> = Vec::new();
    let mut read_at = |host: &mut Host, label: &str| {
        let (was_parked, elapsed, _) = placement_read(host, &x, label);
        reads.push((label.to_owned(), was_parked, elapsed));
        was_parked
    };
    // window 0 in flight, Y's seat 0 retired behind it (piece A)
    let y_start = own_mapped(&y);
    let w0 = enqueue_window(&mut host, &x, into, &image, (0, window), 71).expect("window 0");
    assert_eq!(
        committed(&x),
        Some(true),
        "X's copy queue stands committed by window 0: the setup holds"
    );
    assert!(!parked(&x), "nothing is parked before Y's seat 0 retires");
    host.adapter
        .retire_seat(&host.seat(&y, 0))
        .expect("Y's seat 0 retired");
    let piece_a = own_mapped(&y);
    assert!(parked(&x), "Y's record parks behind X's window 0");
    let mapped = seat_blocks(&x, 1);
    assert!(
        mapped.iter().all(|card| card.0.len() as u64
            == PARKED_PREFIX / crate::kernels::chunk::KV_BLOCK_POSITIONS as u64),
        "window 0 maps every block of seat 1 on every card: {mapped:?}"
    );
    assert!(
        read_at(&mut host, "w0-in-flight"),
        "the read with window 0 in flight runs the parked branch"
    );
    // whether the read at once credits depends on whether window 0's copies have finished: printed, not asserted
    let a_at_once = credited_on_every_card(&piece_a, &own_mapped(&y));
    eprintln!("placement_read piece=A credited_at=w0-in-flight:{a_at_once}");
    // the window's copies have long finished on the card; it is still not collected
    std::thread::sleep(Duration::from_millis(500));
    let began_parked = read_at(&mut host, "w0-in-flight-later");
    assert!(
        a_at_once || began_parked,
        "piece A still parked opens the parked branch of the later read"
    );
    credited_one_record("A", &piece_a, &own_mapped(&y));
    eprintln!(
        "placement_read piece=A credited_by=w0-in-flight-later:{}",
        !a_at_once
    );
    assert!(
        seat_blocks(&x, 1) == mapped,
        "the reads moved none of seat 1's blocks"
    );
    let answer = collect_window(&mut host, &x, w0, &mut kept);
    assert_eq!((answer.landed, answer.positions), (1, 0), "window 0 lands");
    // between window 0's collect and window 1's enqueue: X's handle exported again, not polled; Y's seat 1 retired
    host.adapter
        .enqueue_export_prefix(&transfer(x_share, 0, size), &export_segments, 91)
        .expect("X's second export enqueued");
    std::thread::sleep(Duration::from_millis(500));
    assert_eq!(
        committed(&x),
        Some(true),
        "X's copy queue stands committed by its export until a word of the card reads it"
    );
    assert!(
        !parked(&x),
        "nothing is parked before Y's seat 1 retires: piece A was credited by a read"
    );
    // **Y's own word reads X's finished copies** (the card-wide advance, ADR-0069 step 3 slice 3a-3b: every word that
    // names a model reads the other models' copies on its cards): an export nobody polled no longer leaves X's queue
    // committed, so the record Y gives back parks behind nothing (before 3a-3b it parked until a read swept it)
    let before_b = own_mapped(&y);
    host.adapter
        .retire_seat(&host.seat(&y, 1))
        .expect("Y's seat 1 retired");
    assert_eq!(
        committed(&x),
        Some(false),
        "Y's retire read X's completions: X's copy queue is idle for the card"
    );
    assert!(
        !parked(&x),
        "Y's record parks behind nothing: X's finished export holds no card"
    );
    assert!(
        !read_at(&mut host, "w0-collected-w1-not-enqueued"),
        "the read between the windows finds nothing parked"
    );
    credited_one_record("B", &before_b, &own_mapped(&y));
    assert!(
        seat_blocks(&x, 1) == mapped,
        "the read moved none of seat 1's blocks"
    );
    // window 1 in flight, Y's seat 2 retired behind it (piece C), a read in flight and one after its collect
    let w1 = enqueue_window(&mut host, &x, into, &image, (window, window), 72).expect("window 1");
    assert_eq!(
        committed(&x),
        Some(true),
        "X's copy queue stands committed by window 1"
    );
    assert!(!parked(&x), "nothing is parked before Y's seat 2 retires");
    host.adapter
        .retire_seat(&host.seat(&y, 2))
        .expect("Y's seat 2 retired");
    let piece_c = own_mapped(&y);
    assert!(parked(&x), "Y's record parks behind X's window 1");
    assert!(
        read_at(&mut host, "w1-in-flight"),
        "the read with window 1 in flight runs the parked branch"
    );
    // as for piece A: whether the read at once credits depends on the copies, printed, not asserted
    let c_at_once = credited_on_every_card(&piece_c, &own_mapped(&y));
    eprintln!("placement_read piece=C credited_at=w1-in-flight:{c_at_once}");
    assert!(
        seat_blocks(&x, 1) == mapped,
        "the read moved none of seat 1's blocks"
    );
    let answer = collect_window(&mut host, &x, w1, &mut kept);
    assert_eq!((answer.landed, answer.positions), (1, 0), "window 1 lands");
    // the collect's polls credit nothing: a piece the read in flight left is still parked here, and this read credits it
    let began_parked = read_at(&mut host, "w1-collected-w2-not-enqueued");
    assert!(
        c_at_once || began_parked,
        "piece C left by the read in flight is still parked after the collect and opens this read's parked branch"
    );
    credited_one_record("C", &piece_c, &own_mapped(&y));
    eprintln!(
        "placement_read piece=C credited_by=w1-collected-w2-not-enqueued:{}",
        !c_at_once
    );
    assert!(!parked(&x), "nothing stays parked");
    let y_end = own_mapped(&y);
    assert!(
        y_start.len() == y_end.len()
            && y_start
                .iter()
                .zip(&y_end)
                .all(|(start, end)| start.checked_sub(*end) == Some(3 * PARKED_RECORD)),
        "Y's account is its figure before the retires less three records: {y_start:?} -> {y_end:?}"
    );
    // windows 2 and 3, nothing parked: the unswept reads
    let mut last = None;
    for (at, ticket) in [(2_u64, 73_u64), (3, 74)] {
        let offset = at * window;
        let length = window.min(size - offset);
        let flying = enqueue_window(&mut host, &x, into, &image, (offset, length), ticket)
            .expect("a later window");
        read_at(&mut host, &format!("w{at}-in-flight"));
        assert!(
            seat_blocks(&x, 1) == mapped,
            "the read moved none of seat 1's blocks"
        );
        let answer = collect_window(&mut host, &x, flying, &mut kept);
        assert_eq!(answer.landed, 1, "window {at} lands");
        read_at(&mut host, &format!("w{at}-collected"));
        last = Some(answer);
    }
    let last = last.expect("the last window");
    assert_eq!(
        last.positions, PARKED_PREFIX,
        "the last window lands seat 1 at the image's positions"
    );
    assert!(
        seat_blocks(&x, 1) == mapped,
        "seat 1 holds the blocks window 0 mapped"
    );
    // ---- X's second export answers as if nothing had touched it -------------------------------------------------
    let (state, _, _) = wait_move(&mut host, &x, 91, size, None);
    assert_eq!(state.state, TRANSFER_DONE, "{state:?}");
    assert_eq!(state.bytes_moved, size);
    let answer = host
        .adapter
        .collect_transfer(&x_workspace, 91)
        .expect("X's second export collected");
    assert_eq!((answer.landed, answer.image_bytes), (1, size));
    assert!(
        read_segments(&mut host, &x, &export_segments) == image,
        "the second export is the image"
    );
    unregister(&mut host, &x, &export_ids);
    unregister(&mut host, &x, &kept);
    host.adapter
        .drop_prefix(&share(&host, &x, 0, 1, 0))
        .expect("drop_prefix");
    // ---- the imported seat: its prefix exports the image, its steps are the cold seat's --------------------------
    imported_image_digest(&mut host, &x, ("parked-reads", 1, PARKED_PREFIX), &image);
    host.adapter
        .reserve_seat(&host.seat(&x, 1), PARKED_PREFIX + 64)
        .expect("the promise");
    let moved = walk(&mut host, &x, 1, first, vocabulary, PREFIX_STEPS);
    let equal = |a: &[f32], b: &[f32]| a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits());
    let differing: Vec<usize> = (0..PREFIX_STEPS)
        .filter(|&step| !equal(&cold[step], &moved[step]))
        .collect();
    eprintln!(
        "placement_read: the imported seat's steps differing from the cold seat's: {differing:?}"
    );
    assert!(cold.iter().flatten().all(|value| value.is_finite()));
    assert!(
        differing.is_empty(),
        "the imported seat steps the cold seat's rows"
    );
    eprintln!(
        "placement_read summary pair={pair} image_bytes={size} window={window} reads={}",
        reads
            .iter()
            .map(|(label, parked, elapsed)| format!(
                "{label}:parked={parked}:{:.3}ms",
                elapsed.as_secs_f64() * 1e3
            ))
            .collect::<Vec<_>>()
            .join(",")
    );
    drop(host);
    executor::reset();
}

/// **A placement read between the windows of an import, beside a parked piece, breaks nothing** (one card): see
/// [`placement_reads_between_import_windows`].
///
/// **Mutation.** Remove the sweep from `get_seat_capacity`'s parked branch: piece A is not credited by the later read
/// (Y's account keeps it) and this fails.
#[test]
#[ignore = "opens /dev/kfd and needs Qwen3.5-0.8B-Q4_K_M.gguf (TENTA_QWEN35_08B)"]
fn a_placement_read_between_import_windows_beside_a_parked_record_breaks_nothing() {
    placement_reads_between_import_windows(false);
}

/// **The same with the reader a tensor pair over both cards**: Y's records park on the pair's first card, which the
/// pair's reads read.
#[test]
#[ignore = "opens /dev/kfd on both cards and needs Qwen3.5-0.8B-Q4_K_M.gguf (TENTA_QWEN35_08B)"]
fn a_placement_read_between_import_windows_beside_a_parked_record_breaks_nothing_on_the_pair() {
    placement_reads_between_import_windows(true);
}

// ---- the same reads beside the 27B drafting ahead (a diagnostic: the cost the settle-epoch slice is weighed by) -----

/// The card's one byte budget of the diagnostic below, both models' accounts of it: under what the card has free at
/// the 27B's cut (a first workspace with less free than `P` keeps a budget of its own, and nothing it gives back
/// parks), past what the 27B, its drafter's rings and the 0.8B's two 49K seats hold (8 GiB left the import short).
const AHEAD_P: u64 = 11 << 30;
/// The ids the 27B's workspace holds (seat 0 drafts).
const AHEAD_IDS: u32 = 4;
/// The ids the 0.8B's workspace holds: seat 0 writes the prefix, seat 1 imports it, seats 2-7 are retired one by one
/// (the parked pieces, one 20 MiB state record each).
const AHEAD_X_IDS: u32 = 8;
/// The prefix the 0.8B imports beside the 27B: 24 prompt passes of 2,048, so its image (about 624 MB) moves in four
/// windows of about 156 MB.
const AHEAD_PREFIX: u64 = 49_152;

/// One import window of the diagnostic below, written into its regions before it is enqueued: its ticket, offset and
/// length, its regions and its segments.
type PreparedWindow = (u64, u64, u64, Vec<u64>, Vec<TransferSegmentRepr>);

/// **One round of the 27B's drafting seat as `tenta serve` runs it**: `draft` (which reads the draft run ahead, waiting
/// for it if it is still on the card), `verify_greedy` over the anchor and every proposal (which enqueues the next
/// round's draft ahead and leaves it committed on the card), `commit_verified` of what the picks confirm. Answers the
/// draft's and the verify's wall times and the tokens kept; moves `(anchor, position)` on.
fn drafting_round(
    host: &mut Host,
    target: &Resident,
    (anchor, position): &mut (u32, u64),
) -> (Duration, Duration, u64) {
    use tenta_device::plugin::repr::GreedyPickRepr;
    let seat = host.seat(target, 0);
    let mut proposals = [0_u32; 15];
    let started = Instant::now();
    let written = host
        .adapter
        .draft(target.executable, &seat, *anchor, &mut proposals)
        .unwrap_or_else(|refusal| panic!("a draft: {refusal:?}: {}", host.refusal_detail()))
        as usize;
    let drafted = started.elapsed();
    let tokens: Vec<u32> = std::iter::once(*anchor)
        .chain(proposals[..written].iter().copied())
        .collect();
    let mut picks = vec![
        GreedyPickRepr {
            token: u32::MAX,
            candidates: 0,
            value: 0,
            reserved: 0,
        };
        tokens.len()
    ];
    let started = Instant::now();
    let answered = host
        .adapter
        .verify_greedy(
            target.executable,
            &seat,
            &[VerifyRunInput {
                slot: 0,
                first_position: *position,
                tokens: &tokens,
            }],
            &[1],
            &mut [],
            &mut picks,
        )
        .expect("verify_greedy");
    let verified = started.elapsed();
    assert_eq!(answered, tokens.len() as u64, "every verified row");
    let mut kept = 0;
    while kept + 1 < tokens.len() && tokens[kept + 1] == picks[kept].token {
        kept += 1;
    }
    let correction = picks[kept].token;
    host.adapter
        .commit_verified(
            &seat,
            &[CommitVerifiedRepr {
                struct_size: std::mem::size_of::<CommitVerifiedRepr>(),
                slot: 0,
                reserved: 0,
                kept: kept as u64 + 1,
            }],
        )
        .expect("the round commits");
    *anchor = correction;
    *position += kept as u64 + 1;
    (drafted, verified, kept as u64 + 1)
}

/// **Diagnostic: the 0.8B's placement reads between its import windows beside the 27B drafting ahead** (the cell the
/// open item "AMD's placement read re-settles between import windows" names, 2026-11-21): one card, one `P` of
/// [`AHEAD_P`]. The 27B MXFP4 with the published DSpine drafter attached (made as the drafter load makes it) drafts on
/// seat 0 a round a turn, each round leaving its next draft ahead committed on the card's compute queue. Beside it the
/// Qwen 3.5 0.8B (X) writes a prefix of [`AHEAD_PREFIX`] positions on seat 0, publishes and exports it, gives seat 0
/// back, and imports the image into seat 1 in four windows enqueued at once (the backend's four in flight); its seats
/// 2-7 were prompted and released, and are retired one at a time, each record parking on the card while X's copy queue
/// is committed. (A retired 27B seat is no piece here: its retire waits its own draft ahead first, and its record, the
/// verify shadow's too, given back while parked leaves the next draft short of its shadow, `pool_room_short`.) A turn
/// is: the 27B's round, (one of X's seats retired, where nothing is parked and one is left), X's placement read (timed:
/// the read the host's `advance_import_chain` makes every turn), then X's oldest window polled and collected once done.
/// Four phases, each read printed `ahead_read phase=.. turn=.. parked=.. credited=.. copy_committed=.. elapsed_ms=..`
/// (beside them the `setup` and `freed` lines, and the reads `chain-enqueued` and `chain-enqueued-again` right after the
/// four windows are enqueued, the second with no turn between):
///
/// - `baseline`: nothing parked, no chain (the unswept read beside a draft ahead);
/// - `parked`: a piece parked behind an export of X's not polled, no chain (the read that credits after waiting the
///   draft ahead, fix (a)'s served figure);
/// - `chain`: the four windows in flight, pieces parked one after another;
/// - `after`: the chain done, nothing parked.
///
/// Held: every window lands, the last at the prefix's positions; nothing is parked once the chain is done and a read
/// has swept. Every time is printed, never asserted.
#[test]
#[ignore = "diagnostic; opens /dev/kfd and needs qwen38-27b-mxfp4-w4a4.gguf (TENTA_QWEN38_MXFP4), the published DSpine \
            drafter (TENTA_DSPINE_DIR) and Qwen3.5-0.8B-Q4_K_M.gguf (TENTA_QWEN35_08B)"]
fn diagnostic_placement_reads_between_import_windows_beside_the_27b_drafting_ahead() {
    use tenta_device::plugin::repr::WorkspacePolicyRepr;
    let big = path(
        "TENTA_QWEN38_MXFP4",
        tenta_test_models::path("bench/qwen38-27b-mxfp4-w4a4.gguf"),
    );
    let dspine = path(
        "TENTA_DSPINE_DIR",
        tenta_test_models::path("drafter-cache/tencent-qwen3.8-27b-dspine-b16"),
    );
    let small = path(
        "TENTA_QWEN35_08B",
        tenta_test_models::path("bench/Qwen3.5-0.8B-Q4_K_M.gguf"),
    );
    let _lock = executor::plugin_lock();
    executor::reset();
    // the backend's own lines: `placement_credit .. waited_ms=`, the retires' `pool_ledger .. state_record=`, the drafts
    crate::diagnostics::seat_trace();
    let mut host = Host::open();
    host.plan = Some(vec![
        PrecisionRoleRepr::request(
            role::PROMPT_PASS,
            PrecisionRoleRepr::PREFERRED,
            PrecisionRoleRepr::NATIVE,
            [2_048, 0, 0, 0],
        ),
        PrecisionRoleRepr::request(
            role::POOL_ACCOUNTING,
            PrecisionRoleRepr::REQUIRED,
            PrecisionRoleRepr::NATIVE,
            [1, 0, 0, 0],
        ),
    ]);
    host.pool = Some((WorkspacePolicyRepr::POOL_ONE_BUDGET, AHEAD_P));
    // ---- the 27B and its drafter, then the 0.8B beside them -----------------------------------------------------
    let (z, z_vocabulary, z_prompts) =
        try_load_qwen_spanning(&mut host, &big, AHEAD_IDS, 8_192, false, 2_048)
            .unwrap_or_else(|(refusal, detail)| panic!("the 27B sealed: {refusal:?}: {detail}"));
    let z_workspace = host.seat(&z, 0);
    let (drafter, _) = executor::load_dspine_for_a_test(&z_workspace, &dspine, AHEAD_IDS as usize)
        .expect("the drafter");
    executor::backend()
        .attach_drafter(&z_workspace, &drafter)
        .expect("the drafter attached");
    let (x, x_vocabulary, x_prompts) =
        try_load_qwen_spanning(&mut host, &small, AHEAD_X_IDS, 65_536, false, 2_048)
            .unwrap_or_else(|(refusal, detail)| panic!("the 0.8B sealed: {refusal:?}: {detail}"));
    let parked = |model: &Resident| {
        executor::card_parked_for_a_test(model.model.0.raw).expect("the model's cards")
    };
    let copy_committed = |model: &Resident| {
        executor::copy_queue_committed_for_a_test(model.model.0.raw)
            .expect("the model's card")
            .is_some_and(|(_, committed)| committed)
    };
    // ---- the 27B: seat 0 prompted and drafting -------------------------------------------------------------------
    assert_eq!(
        host.adapter
            .acquire_seat(&z_workspace)
            .expect("an answer")
            .seat,
        0
    );
    let z_long: Vec<u32> = z_prompts
        .iter()
        .flatten()
        .copied()
        .cycle()
        .take(1_024)
        .collect();
    host.fresh_seat(&z, 0, 1_024 + 2_048);
    let row = host
        .prompt(&z, 0, &z_long, 2_048, z_vocabulary)
        .expect("the 27B's drafting prompt");
    let mut drafting = (argmax(&row), 1_024_u64);
    // ---- X: seat 0's prefix written, published and exported (the image) ----------------------------------------
    let x_workspace = host.seat(&x, 0);
    for slot in 0..AHEAD_X_IDS {
        let answer = host.adapter.acquire_seat(&x_workspace).expect("an answer");
        assert_eq!(answer.seat, slot, "the lowest free id");
    }
    for slot in 2..AHEAD_X_IDS {
        let prompt = &x_prompts[slot as usize % x_prompts.len()];
        host.fresh_seat(&x, slot, prompt.len() as u64 + 16);
        host.prompt(&x, slot, prompt, 2_048, x_vocabulary)
            .expect("X's short prompt");
        host.adapter
            .release_seat(&host.seat(&x, slot))
            .expect("the request ends");
    }
    let mut retirable: Vec<u32> = (2..AHEAD_X_IDS).collect();
    host.adapter
        .set_snapshot_budget(&x_workspace, 1 << 30)
        .expect("X's snapshot budget");
    let x_long: Vec<u32> = x_prompts
        .iter()
        .flatten()
        .copied()
        .cycle()
        .take(AHEAD_PREFIX as usize)
        .collect();
    host.fresh_seat(&x, 0, AHEAD_PREFIX + 64);
    host.prompt(&x, 0, &x_long, 2_048, x_vocabulary)
        .expect("X's prompt");
    let x_share = share(&host, &x, 0, 1, AHEAD_PREFIX);
    assert_eq!(
        host.adapter
            .publish_prefix(&x_share)
            .expect("publish_prefix"),
        1,
        "X's prefix publishes"
    );
    let image = async_export_and_check(&mut host, &x, (0, 1), AHEAD_PREFIX);
    let size = image.len() as u64;
    let window = (size / 4).div_ceil(4096) * 4096;
    eprintln!("ahead_setup image_bytes={size} window={window}");
    // every piece the setup parked credited before the phases start
    let _ = placement_read(&mut host, &x, "setup");
    assert!(!parked(&x), "nothing parked before the phases");
    let mut reads: Vec<(String, bool, bool, Duration)> = Vec::new();
    let mut rounds: Vec<(Duration, Duration, u64)> = Vec::new();
    // one turn: the 27B's round, one of X's seats retired where asked, X's read; answers what the read credited
    let mut turn = |host: &mut Host,
                    phase: &str,
                    at: usize,
                    retire: bool,
                    retirable: &mut Vec<u32>,
                    drafting: &mut (u32, u64)| {
        let (drafted, verified, kept) = drafting_round(host, &z, drafting);
        rounds.push((drafted, verified, kept));
        if retire && !parked(&x) && !retirable.is_empty() {
            let slot = retirable.remove(0);
            host.adapter
                .retire_seat(&host.seat(&x, slot))
                .expect("one of X's seats retired");
        }
        let before = own_mapped(&x);
        let committed = copy_committed(&x);
        let (was_parked, elapsed, _) = placement_read(host, &x, &format!("{phase}-{at}"));
        let after = own_mapped(&x);
        let credited = before
            .iter()
            .zip(&after)
            .map(|(b, a)| b.saturating_sub(*a))
            .sum::<u64>();
        eprintln!(
            "ahead_read phase={phase} turn={at} parked={was_parked} credited={credited} copy_committed={committed} \
             still_parked={} elapsed_ms={:.3} round_draft_ms={:.2} round_verify_ms={:.2} round_kept={kept}",
            parked(&x),
            elapsed.as_secs_f64() * 1e3,
            drafted.as_secs_f64() * 1e3,
            verified.as_secs_f64() * 1e3
        );
        reads.push((format!("{phase}-{at}"), was_parked, credited > 0, elapsed));
        credited
    };
    // ---- baseline: nothing parked, no chain ---------------------------------------------------------------------
    for at in 0..4 {
        turn(
            &mut host,
            "baseline",
            at,
            false,
            &mut retirable,
            &mut drafting,
        );
    }
    // ---- parked: a piece parked behind X's copy queue (an export not polled, fix (a)'s), no chain ------------------
    let (export_ids, export_segments) = regions_for(&mut host, &x, size);
    for (at, ticket) in [(0_usize, 91_u64), (1, 92)] {
        host.adapter
            .enqueue_export_prefix(&transfer(x_share, 0, size), &export_segments, ticket)
            .expect("X's export enqueued");
        std::thread::sleep(Duration::from_millis(100));
        assert!(
            copy_committed(&x),
            "X's copy queue stands committed: the setup holds"
        );
        let credited = turn(&mut host, "parked", at, true, &mut retirable, &mut drafting);
        eprintln!("ahead_parked turn={at} credited={credited}");
        let (state, _, _) = wait_move(&mut host, &x, ticket, size, None);
        assert_eq!(state.state, TRANSFER_DONE, "{state:?}");
        host.adapter
            .collect_transfer(&x_workspace, ticket)
            .expect("X's export collected");
    }
    unregister(&mut host, &x, &export_ids);
    // ---- X's seat 0 and its handle given back, seat 1 promised the import's blocks; what that parks swept -----------
    host.adapter
        .drop_prefix(&share(&host, &x, 0, 1, 0))
        .expect("drop_prefix");
    host.adapter
        .release_seat(&host.seat(&x, 0))
        .expect("X's seat 0 released");
    // seat 1's promise backs the import's blocks (a fresh seat's pool room is its backed blocks alone)
    let promise = host
        .adapter
        .reserve_seat(&host.seat(&x, 1), AHEAD_PREFIX + 64)
        .expect("seat 1's promise");
    assert_eq!(promise.granted, 1, "the budget backs seat 1's import");
    let (_, _, freed) = placement_read(&mut host, &x, "freed");
    eprintln!(
        "ahead_freed card_free={} card_free_present={} cache_bytes={}",
        freed.card_free, freed.card_free_present, freed.cache_bytes
    );
    // ---- chain: four windows in flight into X's seat 1, pieces parked one after another --------------------------
    let x_into = share(&host, &x, 1, 2, AHEAD_PREFIX);
    let mut flying = std::collections::VecDeque::new();
    let mut kept = Vec::new();
    // the four windows' regions written first, so the enqueues follow each other at once
    let prepared: Vec<PreparedWindow> = (81_u64..85)
        .enumerate()
        .map(|(index, ticket)| {
            let offset = index as u64 * window;
            let length = window.min(size - offset);
            let (ids, segments) = regions_for(&mut host, &x, length);
            write_segments(
                &mut host,
                &x,
                &segments,
                &image[offset as usize..(offset + length) as usize],
            );
            (ticket, offset, length, ids, segments)
        })
        .collect();
    // **the read with the four windows' copies just enqueued** (the barren case, if the copies outlast the draft
    // ahead the read waits): the 27B's round, one of X's seats retired (it parks behind the draft ahead and the
    // copies), the four enqueues, the read
    drafting_round(&mut host, &z, &mut drafting);
    let slot = retirable.remove(0);
    host.adapter
        .retire_seat(&host.seat(&x, slot))
        .expect("one of X's seats retired");
    let before = own_mapped(&x);
    let started = Instant::now();
    for (index, (ticket, offset, length, ids, segments)) in prepared.into_iter().enumerate() {
        if let Err(refusal) =
            host.adapter
                .enqueue_import_prefix(&transfer(x_into, offset, size), &segments, ticket)
        {
            panic!(
                "window {index} refused: {refusal:?}: {}",
                host.refusal_detail()
            );
        }
        flying.push_back(ImportWindow {
            ticket,
            ids,
            offset,
            length,
        });
    }
    let enqueued = started.elapsed();
    let committed = copy_committed(&x);
    let (was_parked, elapsed, _) = placement_read(&mut host, &x, "chain-enqueued");
    let credited: u64 = before
        .iter()
        .zip(&own_mapped(&x))
        .map(|(b, a)| b.saturating_sub(*a))
        .sum();
    eprintln!(
        "ahead_read phase=chain-enqueued turn=0 parked={was_parked} credited={credited} copy_committed={committed} \
         still_parked={} elapsed_ms={:.3}",
        parked(&x),
        elapsed.as_secs_f64() * 1e3
    );
    // and once more at once, no round between (a second read of the same turn, whatever the first left parked)
    let committed = copy_committed(&x);
    let (was_parked, elapsed, _) = placement_read(&mut host, &x, "chain-enqueued-again");
    eprintln!(
        "ahead_read phase=chain-enqueued-again turn=0 parked={was_parked} copy_committed={committed} still_parked={} \
         elapsed_ms={:.3}",
        parked(&x),
        elapsed.as_secs_f64() * 1e3
    );
    let mut at = 0;
    let mut last = None;
    while let Some(oldest) = flying.front() {
        turn(&mut host, "chain", at, true, &mut retirable, &mut drafting);
        at += 1;
        let state = host
            .adapter
            .poll_transfer(&x_workspace, oldest.ticket)
            .expect("a poll");
        if state.state == TRANSFER_DONE {
            let oldest = flying.pop_front().expect("the oldest window");
            let answer = host
                .adapter
                .collect_transfer(&x_workspace, oldest.ticket)
                .expect("a window collected");
            assert_eq!(answer.landed, 1, "a window lands");
            eprintln!(
                "ahead_collect ticket={} turn={} at_ms={:.1}",
                oldest.ticket,
                at,
                started.elapsed().as_secs_f64() * 1e3
            );
            kept.extend(oldest.ids);
            last = Some(answer);
        } else {
            assert_ne!(state.state, TRANSFER_FAILED, "{state:?}");
        }
        assert!(at < 2_000, "the chain lands");
    }
    let chain = started.elapsed();
    let last = last.expect("the last window");
    assert_eq!(
        last.positions, AHEAD_PREFIX,
        "the chain lands seat 1 at the prefix"
    );
    // after the chain: turns until nothing is parked
    for after in 0..4 {
        turn(
            &mut host,
            "after",
            after,
            false,
            &mut retirable,
            &mut drafting,
        );
    }
    assert!(
        !parked(&x),
        "nothing stays parked once a read swept after the chain"
    );
    // the windows' regions go with the host (a card with a job of any model's pending keeps every region)
    drop(kept);
    let summary = |phase: &str| {
        let of: Vec<&(String, bool, bool, Duration)> = reads
            .iter()
            .filter(|(label, ..)| label.starts_with(phase))
            .collect();
        let swept: Vec<f64> = of
            .iter()
            .filter(|(_, parked, ..)| *parked)
            .map(|(.., elapsed)| elapsed.as_secs_f64() * 1e3)
            .collect();
        let barren = of
            .iter()
            .filter(|(_, parked, credited, _)| *parked && !credited)
            .count();
        format!(
            "{phase}: reads={} swept={} barren={} swept_ms={:?}",
            of.len(),
            swept.len(),
            barren,
            swept
                .iter()
                .map(|ms| format!("{ms:.2}"))
                .collect::<Vec<_>>()
        )
    };
    let (draft_ms, verify_ms): (Vec<f64>, Vec<f64>) = rounds
        .iter()
        .map(|(draft, verify, _)| (draft.as_secs_f64() * 1e3, verify.as_secs_f64() * 1e3))
        .unzip();
    eprintln!(
        "ahead_summary image_bytes={size} window={window} enqueue_ms={:.1} chain_ms={:.1} chain_turns={at} \
         rounds={} mean_draft_ms={:.2} mean_verify_ms={:.2} mean_kept={:.2}\n  {}\n  {}\n  {}\n  {}",
        enqueued.as_secs_f64() * 1e3,
        chain.as_secs_f64() * 1e3,
        rounds.len(),
        draft_ms.iter().sum::<f64>() / draft_ms.len() as f64,
        verify_ms.iter().sum::<f64>() / verify_ms.len() as f64,
        rounds.iter().map(|(.., kept)| *kept as f64).sum::<f64>() / rounds.len() as f64,
        summary("baseline"),
        summary("parked"),
        summary("chain"),
        summary("after")
    );
    drop(host);
    executor::reset();
}

/// **A prefix over store blocks moved asynchronously** (one card, the host store, the KV ring): the export reads the
/// store blocks where they lie, the import maps in parts with its own oldest blocks in the store, and the imported
/// seat steps the cold rows; `pair` the same on the tensor pair.
fn prefix_over_the_store_moved_asynchronously(pair: bool, mover: Mover) {
    let qwen = path(
        "TENTA_QWEN38_MXFP4",
        tenta_test_models::path("bench/qwen38-27b-mxfp4-w4a4.gguf"),
    );
    let cold = prefix_over_the_store(Road::Resident, Mover::Windows, pair, &qwen);
    let streamed = prefix_over_the_store(Road::Ring, mover, pair, &qwen);
    assert_eq!(streamed.len(), 1 + 2 * PREFIX_STEPS);
    let equal = |a: &[f32], b: &[f32]| a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits());
    assert!(equal(&cold[0], &streamed[0]), "the prompt row");
    for (name, from) in [("attached", 1), ("imported", 1 + PREFIX_STEPS)] {
        let differing: Vec<usize> = (0..PREFIX_STEPS)
            .filter(|&step| !equal(&cold[1 + step], &streamed[from + step]))
            .collect();
        eprintln!(
            "async store: the {name} seat's steps differing from the cold run's: {differing:?}"
        );
        assert!(
            differing.is_empty(),
            "the {name} seat steps the cold run's rows"
        );
    }
}

#[test]
#[ignore = "opens /dev/kfd and needs qwen38-27b-mxfp4-w4a4.gguf (TENTA_QWEN38_MXFP4)"]
fn a_prefix_over_store_blocks_moves_asynchronously_with_the_cold_rows() {
    prefix_over_the_store_moved_asynchronously(false, Mover::Async);
}

/// **A prefix over store blocks imported in windows** (ABI 60, one card, the host store, the KV ring): the split between
/// the card and the store made at the first window and kept for the chain, the lead's store slots written in place by
/// later windows, and the imported seat steps the cold rows.
#[test]
#[ignore = "opens /dev/kfd and needs qwen38-27b-mxfp4-w4a4.gguf (TENTA_QWEN38_MXFP4)"]
fn a_prefix_over_store_blocks_imported_in_windows_with_the_cold_rows() {
    prefix_over_the_store_moved_asynchronously(false, Mover::AsyncWindows);
}

/// The coordinator's item 3: store blocks on the pair, moved by group 30's windows and asynchronously.
#[test]
#[ignore = "opens /dev/kfd on both cards and needs qwen38-27b-mxfp4-w4a4.gguf (TENTA_QWEN38_MXFP4)"]
fn a_prefix_over_store_blocks_moves_with_the_cold_rows_on_the_pair() {
    let qwen = path(
        "TENTA_QWEN38_MXFP4",
        tenta_test_models::path("bench/qwen38-27b-mxfp4-w4a4.gguf"),
    );
    // a rank's extent of every arena under the FP8 cache is about 64K positions: the prompt passes it
    let long = 2 * PREFIX_LONG;
    let cold = prefix_over_the_store_of(Road::Resident, Mover::Windows, true, long, &qwen);
    let equal = |a: &[f32], b: &[f32]| a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits());
    for mover in [Mover::Windows, Mover::Async] {
        let streamed = prefix_over_the_store_of(Road::InPlace, mover, true, long, &qwen);
        assert!(equal(&cold[0], &streamed[0]), "the prompt row");
        for (name, from) in [("attached", 1), ("imported", 1 + PREFIX_STEPS)] {
            let differing: Vec<usize> = (0..PREFIX_STEPS)
                .filter(|&step| !equal(&cold[1 + step], &streamed[from + step]))
                .collect();
            eprintln!("pair store ({mover:?}): the {name} seat's steps differing: {differing:?}");
            assert!(
                differing.is_empty(),
                "the {name} seat steps the cold run's rows"
            );
        }
    }
}

/// The positions of the dense script's prompt: two prompt passes of 2,048.
const DENSE_PROMPT: usize = 4_096;

/// **The dense engine's prefix moved by group 30's windows and asynchronously** (Bielik 7B `Q4_K_M`, the smallest dense
/// model on the bench, one card): seat 1 writes a prompt of [`DENSE_PROMPT`] positions, publishes it and steps the
/// cold run; the prefix is exported by group 30's windows and asynchronously (the same image); an asynchronous import
/// into seat 1 is cancelled (the seat is empty: the next import into it is admitted), then seat 1 imports it
/// asynchronously beside seat 2's script (the same rows as alone), and seat 3 imports it by group 30's windows; both
/// step the cold run's rows.
#[test]
#[ignore = "opens /dev/kfd and needs bielik-7b-Q4_K_M.gguf (TENTA_DENSE)"]
fn a_dense_prefix_moves_by_windows_and_asynchronously_with_the_cold_rows() {
    let dense = path(
        "TENTA_DENSE",
        tenta_test_models::path("bench/bielik-7b-Q4_K_M.gguf"),
    );
    let _lock = executor::plugin_lock();
    executor::reset();
    let mut host = Host::open();
    let loaded = try_load_qwen_spanning(&mut host, &dense, 4, 8_192, false, 2_048);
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
    let long: Vec<u32> = prompts
        .iter()
        .flatten()
        .copied()
        .cycle()
        .take(DENSE_PROMPT)
        .collect();
    host.fresh_seat(&text, 1, DENSE_PROMPT as u64 + 64);
    let row = host
        .prompt(&text, 1, &long, 2_048, vocabulary)
        .expect("the prompt");
    let first = (argmax(&row), DENSE_PROMPT as u64);
    let published = host
        .adapter
        .publish_prefix(&share(&host, &text, 1, 1, DENSE_PROMPT as u64))
        .expect("publish_prefix");
    assert_eq!(published, 1, "the prefix publishes");
    let cold = walk(&mut host, &text, 1, first, vocabulary, PREFIX_STEPS);
    host.adapter
        .release_seat(&host.seat(&text, 1))
        .expect("the request ends");
    host.adapter
        .truncate_seat(&host.seat(&text, 1), 0)
        .expect("cut to nothing");
    // group 30's windows
    let exported = share(&host, &text, 1, 1, DENSE_PROMPT as u64);
    let size = host
        .adapter
        .export_prefix(&transfer(exported, 0, 0), &mut [])
        .expect("the size query");
    assert!(size > 0, "the dense prefix exports");
    let window = tenta_device::plugin::repr::PREFIX_TRANSFER_WINDOW_BYTES as u64;
    let mut windows = vec![0_u8; size as usize];
    let mut offset = 0;
    while offset < size {
        let length = window.min(size - offset);
        host.adapter
            .export_prefix(
                &transfer(exported, offset, size),
                &mut windows[offset as usize..(offset + length) as usize],
            )
            .expect("an export window");
        offset += length;
    }
    let image = async_export_and_check(&mut host, &text, (1, 1), DENSE_PROMPT as u64);
    let first_differing = image.iter().zip(&windows).position(|(a, b)| a != b);
    assert!(
        image.len() == windows.len() && first_differing.is_none(),
        "the dense async image is group 30's from byte {first_differing:?}"
    );
    eprintln!("dense: the image of {size} bytes moves the same by windows and asynchronously");
    host.adapter
        .drop_prefix(&share(&host, &text, 0, 1, 0))
        .expect("drop_prefix");
    async_import_cancelled(&mut host, &text, (1, 2), DENSE_PROMPT as u64, &image);
    let solo =
        Beside::new(2, beside_tokens(&prompts), PREFIX_STEPS).alone(&mut host, &text, vocabulary);
    let mut beside = Beside::new(2, beside_tokens(&prompts), PREFIX_STEPS);
    async_import(
        &mut host,
        &text,
        (1, 2),
        DENSE_PROMPT as u64,
        &image,
        Some((&mut beside, vocabulary)),
    );
    let rows_equal = |a: &[Vec<f32>], b: &[Vec<f32>]| {
        a.len() == b.len()
            && a.iter()
                .zip(b)
                .all(|(a, b)| a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits()))
    };
    assert!(
        rows_equal(&beside.rows, &solo),
        "the seat beside the import answers its rows alone"
    );
    host.adapter
        .reserve_seat(&host.seat(&text, 1), DENSE_PROMPT as u64 + 64)
        .expect("the promise");
    let moved = walk(&mut host, &text, 1, first, vocabulary, PREFIX_STEPS);
    assert!(
        rows_equal(&moved, &cold),
        "the async import steps the cold rows"
    );
    // group 30's windows into seat 3
    host.adapter
        .truncate_seat(&host.seat(&text, 3), 0)
        .expect("cut to nothing");
    let imported = share(&host, &text, 3, 3, DENSE_PROMPT as u64);
    let mut offset = 0;
    let mut answered = 0;
    while offset < size {
        let length = window.min(size - offset);
        answered = host
            .adapter
            .import_prefix(
                &transfer(imported, offset, size),
                &image[offset as usize..(offset + length) as usize],
            )
            .expect("an import window");
        offset += length;
    }
    assert_eq!(answered, DENSE_PROMPT as u64, "the windowed import lands");
    host.adapter
        .reserve_seat(&host.seat(&text, 3), DENSE_PROMPT as u64 + 64)
        .expect("the promise");
    let windowed = walk(&mut host, &text, 3, first, vocabulary, PREFIX_STEPS);
    assert!(
        rows_equal(&windowed, &cold),
        "the windowed import steps the cold rows"
    );
    eprintln!("dense: both imports step the cold run's rows");
    drop(host);
    executor::reset();
}

/// **Card 1's import map refused on the pair** (the review's H2): the image of seat 1's published prefix is exported
/// asynchronously, then imported into seat 0 with card 1's map refused on purpose after card 0 began its job. The
/// enqueue is refused and the model fenced, as group 30's import is, and card 0's job has ended with every copy waited
/// before the answer: every region is given back at once (`unregister_region` answers `BUSY` while a card has a job
/// pending or a registration has not retired).
fn import_refused_on_card_one(host: &mut Host, text: &Resident) {
    let image = async_export_and_check(host, text, (1, 1), PREFIX_LONG as u64);
    host.adapter
        .drop_prefix(&share(host, text, 0, 1, 0))
        .expect("drop_prefix");
    let size = image.len() as u64;
    let (ids, segments) = regions_for(host, text, size);
    write_segments(host, text, &segments, &image);
    crate::kernels::transfer::import_map_failure_for_tests::fail_call(Some(1));
    let refused = host.adapter.enqueue_import_prefix(
        &transfer(share(host, text, 0, 2, PREFIX_LONG as u64), 0, size),
        &segments,
        41,
    );
    crate::kernels::transfer::import_map_failure_for_tests::fail_call(None);
    eprintln!("async: card 1's map refused: the enqueue answered {refused:?}");
    assert!(refused.is_err(), "the enqueue is refused");
    // the host fenced the model on the refusal; the backend is asked past it
    let (idle, given) = executor::transfers_settled_for_a_test(text.model.0.raw, &ids);
    eprintln!(
        "async: after the refused import every card idle: {idle}; regions given back: {given:?}"
    );
    assert!(idle, "card 0's job ended before the enqueue answered");
    assert!(
        given.iter().all(|given| *given),
        "every region is given back at once: nothing still reads it"
    );
}

/// **An import beside a spill** (the review's M1 and M3): the image is imported asynchronously into seat 0 while seat 2
/// (the attached seat, its oldest blocks in the store, the budget held to one extent) steps on past its blocks, so its
/// steps spill its own blocks to the store: the spill neither waits for the move nor moves any block of the importing
/// seat, whose blocks stand where the import mapped them until it lands, and the import lands at its positions.
fn import_beside_a_spill(
    host: &mut Host,
    text: &Resident,
    positions: u64,
    image: &[u8],
    vocabulary: usize,
) {
    let imported = share(host, text, 0, 2, positions);
    let size = image.len() as u64;
    let (ids, segments) = regions_for(host, text, size);
    write_segments(host, text, &segments, image);
    let ticket = 15;
    host.adapter
        .enqueue_import_prefix(&transfer(imported, 0, size), &segments, ticket)
        .expect("the import enqueued");
    let mapped = tier(text, 0)[0].1;
    let store_before = tier(text, 0)[0].0.map(|store| store.0);
    // seat 2 stands at its prompt and its steps; it steps on, a block at a time past its last
    let stands = positions + PREFIX_STEPS as u64;
    let started = Instant::now();
    walk(host, text, 2, (1, stands), vocabulary, 48);
    let stepped = started.elapsed();
    let workspace = host.seat(text, 0);
    let pending = host
        .adapter
        .poll_transfer(&workspace, ticket)
        .expect("a poll")
        .state
        == TRANSFER_PENDING;
    let after = tier(text, 0)[0].1;
    eprintln!(
        "async: seat 2 stepped 48 tokens beside seat 0's import in {:.1} ms (still pending after them: {pending}); \
         seat 0 held {mapped:?} before and {after:?} after; store held {store_before:?} -> {:?}",
        stepped.as_secs_f64() * 1e3,
        tier(text, 0)[0].0.map(|store| store.0)
    );
    assert_eq!(
        mapped, after,
        "no spill moves a block of the importing seat"
    );
    let (state, _, _) = wait_move(host, text, ticket, size, None);
    assert_eq!(state.state, TRANSFER_DONE, "{state:?}");
    let answer = host
        .adapter
        .collect_transfer(&workspace, ticket)
        .expect("the import collected");
    assert_eq!((answer.landed, answer.positions), (1, positions));
    unregister(host, text, &ids);
}

/// **Card 1's import map refused on the pair ends card 0's job and gives every region back** (the review's H2).
#[test]
#[ignore = "opens /dev/kfd on both cards and needs qwen38-27b-mxfp4-w4a4.gguf (TENTA_QWEN38_MXFP4)"]
fn a_refused_import_on_card_one_ends_card_zeros_job_before_it_answers_on_the_pair() {
    let qwen = path(
        "TENTA_QWEN38_MXFP4",
        tenta_test_models::path("bench/qwen38-27b-mxfp4-w4a4.gguf"),
    );
    prefix_moved_whole(true, Mover::AsyncRefusedOnCardOne, &qwen);
}

/// **A seat's export chain survives another seat running the budget dry between its windows** (the ABI
/// 55 review's M1, one card under a host store): seat 1 writes a short prompt (its blocks on the card),
/// its whole image is read by group 43's windows, a chain of its windows opens, and between windows the
/// budget is held to nothing while seat 3 starts a prompt, so the records it takes make room by spilling
/// the least recently used seats' blocks to the store (`make_kv_room_for`). The chained seat, the least
/// recent of all, is never chosen: its blocks stay on the card and the chain finishes, its windows laid
/// end to end group 43's image. Answers the budget's new hold.
fn chain_beside_a_dry_pool(
    host: &mut Host,
    text: &Resident,
    held: Vec<u64>,
    prompts: &[Vec<u32>],
    vocabulary: usize,
) -> Vec<u64> {
    let raw = text.model.0.raw;
    let short: Vec<u32> = prompts
        .iter()
        .flatten()
        .copied()
        .cycle()
        .take(2_048)
        .collect();
    host.fresh_seat(text, 1, 2_048 + 64);
    host.prompt(text, 1, &short, 2_048, vocabulary)
        .expect("seat 1's prompt");
    let (_, (leading, _, blocks), _) = tier(text, 1)[0];
    assert_eq!(leading, 0, "seat 1's blocks are all on the card");
    let stands = 2_048;
    let size = host
        .adapter
        .export_seat(&seat_image(host.seat(text, 1), stands, 0, 0), &mut [])
        .expect("the seat image query");
    assert!(size > 0, "seat 1 moves as an image");
    let window = tenta_device::plugin::repr::PREFIX_TRANSFER_WINDOW_BYTES as u64;
    let mut whole = vec![0_u8; size as usize];
    let mut at = 0;
    while at < size {
        let length = window.min(size - at);
        host.adapter
            .export_seat(
                &seat_image(host.seat(text, 1), stands, at, size),
                &mut whole[at as usize..(at + length) as usize],
            )
            .expect("a seat image window");
        at += length;
    }
    let piece = size.div_ceil(2).next_multiple_of(4096);
    let mut chained = Vec::with_capacity(size as usize);
    let mut offset = 0;
    let mut ticket = 81;
    let mut held = held;
    let mut store = None;
    while offset < size {
        let length = piece.min(size - offset);
        let (ids, segments) = regions_for(host, text, length);
        host.adapter
            .enqueue_export_seat(
                &seat_image(host.seat(text, 1), stands, offset, size),
                &segments,
                ticket,
            )
            .expect("a chain window enqueued");
        let (state, _, _) = wait_move(host, text, ticket, length, None);
        assert_eq!(state.state, TRANSFER_DONE, "{state:?}");
        host.adapter
            .collect_transfer(&host.seat(text, 0), ticket)
            .expect("a chain window collected");
        chained.extend(read_segments(host, text, &segments));
        unregister(host, text, &ids);
        offset += length;
        ticket += 1;
        if offset < size && store.is_none() {
            // between the windows: the budget held to nothing, and seat 3's prompt takes its records
            let before = tier(text, 1)[0].0.map(|store| store.0);
            executor::hold_budget_for_a_test(raw, None, &held).expect("released");
            held = executor::hold_budget_for_a_test(raw, Some(0), &[]).expect("held to nothing");
            let acquired = host
                .adapter
                .acquire_seat(&host.seat(text, 0))
                .map(|answer| answer.seat);
            let started = host
                .prompt(text, 3, &short[..512], 512, vocabulary)
                .map(|_| ());
            let after = tier(text, 1)[0].0.map(|store| store.0);
            eprintln!(
                "async: between the chain's windows seat 3 (acquired {acquired:?}) started a prompt over a dry \
                 budget: {started:?}; the store held {before:?} blocks before and {after:?} after"
            );
            store = Some((before, after));
        }
    }
    let (_, (leading, _, still), _) = tier(text, 1)[0];
    eprintln!(
        "async: the chained seat 1 held {blocks} blocks, {still} after, {leading} of them in the store"
    );
    assert_eq!(
        (leading, still),
        (0, blocks),
        "no spill chose the chained seat"
    );
    let first = chained.iter().zip(&whole).position(|(a, b)| a != b);
    assert!(
        chained.len() == whole.len() && first.is_none(),
        "the chain finished beside a dry budget with group 43's image (from byte {first:?})"
    );
    held
}

// ---- the phases of asynchronous moves beside a streaming seat (the NVMe stall cell, 2026-11-17) ---

/// The streaming seat's prompt, and the filler seat's that takes the room an import then spills.
const STREAM_PROMPT: usize = 16_384;
const FILLER_PROMPT: usize = 8_192;
/// The steps the streaming seat may take in all.
const STREAM_STEPS: usize = 2_000;

/// What the streaming seat did while one move ran: its steps' times and the largest gap between two.
struct BesideTiming {
    steps: Vec<f64>,
    gap_max: f64,
}

/// **Waits out move `ticket`, the streaming seat `beside` stepping at every poll**, from the end of the
/// word that enqueued it (`last_step`, when the seat last stepped before that word): the seat's step
/// times and its largest gap, the enqueue word's included; answers them and the time to done.
fn stream_beside(
    host: &mut Host,
    text: &Resident,
    ticket: u64,
    beside: &mut Beside,
    vocabulary: usize,
    last_step: Instant,
) -> (BesideTiming, f64) {
    let started = Instant::now();
    let mut gaps = vec![last_step.elapsed().as_secs_f64() * 1e3];
    let mut steps = Vec::new();
    let mut previous = Instant::now();
    loop {
        let polled = host
            .adapter
            .poll_transfer(&host.seat(text, 0), ticket)
            .expect("a poll");
        if polled.state != TRANSFER_PENDING {
            assert_eq!(polled.state, TRANSFER_DONE, "{polled:?}");
            break;
        }
        let at = Instant::now();
        assert!(
            beside.advance(host, text, vocabulary),
            "the streaming seat ran out of steps"
        );
        steps.push(at.elapsed().as_secs_f64() * 1e3);
        gaps.push(previous.elapsed().as_secs_f64() * 1e3);
        previous = Instant::now();
    }
    let gap_max = gaps.iter().copied().fold(0.0_f64, f64::max);
    (
        BesideTiming { steps, gap_max },
        started.elapsed().as_secs_f64() * 1e3,
    )
}

/// One move's line: what its enqueue word took, when it was done, and the streaming seat beside it.
fn move_line(name: &str, enqueue_ms: f64, done_ms: f64, timing: &BesideTiming, alone_ms: f64) {
    let mean = timing.steps.iter().sum::<f64>() / timing.steps.len().max(1) as f64;
    let most = timing.steps.iter().copied().fold(0.0_f64, f64::max);
    eprintln!(
        "move phases: {name} enqueue_ms={enqueue_ms:.1} done_ms={done_ms:.1} steps_during={} \
         step_mean_ms={mean:.1} step_max_ms={most:.1} gap_max_ms={:.1} (step alone {alone_ms:.1} ms)",
        timing.steps.len(),
        timing.gap_max
    );
}

/// **What asynchronous moves of a `long`-position prefix hold beside a streaming seat, and for how long**
/// (one card, the served FP8 cache, a host store): the regions' registration and release for the image
/// and for a 1.25 GB one; seat 1's published prefix exported while seat 2 streams; the prefix dropped and
/// the image imported into seat 0 with the room free; then imported again with the room taken (a filler
/// seat beside, the budget held), so the import spills the seats beside it. Each move's enqueue word,
/// time to done and the streaming seat's steps and largest gap on stderr, beside each import's
/// `tenta-backend-amd import_map` phase line.
fn move_phases(long: usize) {
    let qwen = path(
        "TENTA_QWEN38_MXFP4",
        tenta_test_models::path("bench/qwen38-27b-mxfp4-w4a4.gguf"),
    );
    let _lock = executor::plugin_lock();
    executor::reset();
    super::resident::one_budget_for_tests::set(true);
    super::resident::kv_host_store_for_tests::set(HOST_STORE_BYTES);
    let mut host = Host::open();
    host.plan = Some(served_fp8_plan());
    let loaded = try_load_qwen_spanning(&mut host, &qwen, 4, (long + 8_192) as u64, false, 2_048);
    super::resident::one_budget_for_tests::set(false);
    super::resident::kv_host_store_for_tests::set(0);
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
    host.adapter
        .set_snapshot_budget(&workspace, 4 << 30)
        .expect("the snapshot budget");
    let tokens = |count: usize| -> Vec<u32> {
        prompts
            .iter()
            .flatten()
            .copied()
            .cycle()
            .take(count)
            .collect()
    };
    // seat 2 streams: its prompt and its first steps, then its step time alone
    let mut beside = Beside::new(2, tokens(STREAM_PROMPT), STREAM_STEPS);
    for _ in 0..8 {
        beside.advance(&mut host, &text, vocabulary);
    }
    let alone = (0..16)
        .map(|_| {
            let at = Instant::now();
            beside.advance(&mut host, &text, vocabulary);
            at.elapsed().as_secs_f64() * 1e3
        })
        .sum::<f64>()
        / 16.0;
    // seat 1's long prompt, published
    host.fresh_seat(&text, 1, long as u64 + 64);
    host.prompt(&text, 1, &tokens(long), 2_048, vocabulary)
        .expect("the long prompt");
    assert_eq!(
        host.adapter
            .publish_prefix(&share(&host, &text, 1, 1, long as u64))
            .expect("publish_prefix"),
        1
    );
    let exported = share(&host, &text, 1, 1, long as u64);
    let size = host
        .adapter
        .export_prefix(&transfer(exported, 0, 0), &mut [])
        .expect("the size query");
    // the registrations: a fresh image's regions and a 1.25 GB one's, each given back
    for bytes in [1_247_412_288_u64, size] {
        let at = Instant::now();
        let (ids, _) = regions_for(&mut host, &text, bytes);
        let registered = at.elapsed().as_secs_f64() * 1e3;
        let at = Instant::now();
        unregister(&mut host, &text, &ids);
        eprintln!(
            "move phases: register bytes={bytes} regions={} register_ms={registered:.1} \
             unregister_ms={:.1}",
            ids.len(),
            at.elapsed().as_secs_f64() * 1e3
        );
    }
    let (ids, segments) = regions_for(&mut host, &text, size);
    // the export beside the streaming seat
    beside.advance(&mut host, &text, vocabulary);
    let last_step = Instant::now();
    let at = Instant::now();
    host.adapter
        .enqueue_export_prefix(&transfer(exported, 0, size), &segments, 41)
        .expect("the export enqueued");
    let enqueued = at.elapsed().as_secs_f64() * 1e3;
    let (timing, done) = stream_beside(&mut host, &text, 41, &mut beside, vocabulary, last_step);
    host.adapter
        .collect_transfer(&host.seat(&text, 0), 41)
        .expect("the export collected");
    move_line(
        &format!("export long={long} image={size}"),
        enqueued,
        done,
        &timing,
        alone,
    );
    // seat 1 gone, its prefix dropped: the import finds its room free
    host.adapter
        .release_seat(&host.seat(&text, 1))
        .expect("the request ends");
    host.adapter
        .truncate_seat(&host.seat(&text, 1), 0)
        .expect("cut to nothing");
    host.adapter
        .drop_prefix(&share(&host, &text, 0, 1, 0))
        .expect("drop_prefix");
    let import = |host: &mut Host, beside: &mut Beside, name: &str, ticket: u64| {
        beside.advance(host, &text, vocabulary);
        let last_step = Instant::now();
        let at = Instant::now();
        host.adapter
            .enqueue_import_prefix(
                &transfer(share(host, &text, 0, 2, long as u64), 0, size),
                &segments,
                ticket,
            )
            .expect("the import enqueued");
        let enqueued = at.elapsed().as_secs_f64() * 1e3;
        let (timing, done) = stream_beside(host, &text, ticket, beside, vocabulary, last_step);
        let at = Instant::now();
        let answer = host
            .adapter
            .collect_transfer(&host.seat(&text, 0), ticket)
            .expect("the import collected");
        assert_eq!(answer.landed, 1);
        move_line(
            &format!(
                "{name} long={long} collect_ms={:.1}",
                at.elapsed().as_secs_f64() * 1e3
            ),
            enqueued,
            done,
            &timing,
            alone,
        );
    };
    import(&mut host, &mut beside, "import room-free", 42);
    // the imported seat cut back, a filler seat takes room, the budget held: the next import spills
    host.adapter
        .release_seat(&host.seat(&text, 0))
        .expect("the imported request ends");
    host.adapter
        .truncate_seat(&host.seat(&text, 0), 0)
        .expect("cut to nothing");
    host.fresh_seat(&text, 3, FILLER_PROMPT as u64 + 64);
    host.prompt(&text, 3, &tokens(FILLER_PROMPT), 2_048, vocabulary)
        .expect("the filler prompt");
    let held = executor::hold_budget_for_a_test(text.model.0.raw, Some(0), &[]).expect("held");
    import(&mut host, &mut beside, "import room-taken", 43);
    executor::hold_budget_for_a_test(text.model.0.raw, None, &held).expect("released");
    let ring = executor::kv_ring_for_a_test(text.model.0.raw).expect("the ring");
    eprintln!("move phases: kv ring after the moves {ring:?}");
    unregister(&mut host, &text, &ids);
    drop(host);
    executor::reset();
}

/// **The phases of a 155K-position prefix's export and imports beside a streaming seat** (the NVMe
/// stall cell's 155K image).
#[test]
#[ignore = "diagnostic: opens /dev/kfd and needs qwen38-27b-mxfp4-w4a4.gguf (TENTA_QWEN38_MXFP4)"]
fn diagnostic_the_phases_of_a_155k_prefixs_moves_beside_a_streaming_seat() {
    move_phases(155_648);
}

/// **What registering a transfer region costs on the plugin word, fresh or with its pages touched
/// ahead** (the host's move pool, ac3aaae49): `chunks` regions of [`REGION_BYTES`] made
/// `TransferRegion::zeroed` (pages faulted in by the registration) or `TransferRegion::touched` (every
/// page written beforehand, off the word), registered on the Qwen 3.5 0.8B's workspace and then given
/// back; each region's making, registering and release timed, and the totals, on stderr.
fn register_kinds(host: &mut Host, text: &Resident, chunks: usize) {
    let workspace = host.seat(text, 0);
    for touched in [false, true] {
        let (mut made, mut registered, mut released) = (Vec::new(), Vec::new(), Vec::new());
        let mut ids = Vec::new();
        for _ in 0..chunks {
            let at = Instant::now();
            let region = if touched {
                tenta_device::plugin::ffi::TransferRegion::touched(REGION_BYTES)
            } else {
                tenta_device::plugin::ffi::TransferRegion::zeroed(REGION_BYTES)
            }
            .expect("pages");
            made.push(at.elapsed().as_secs_f64() * 1e3);
            let at = Instant::now();
            ids.push(
                host.adapter
                    .register_region(&workspace, region)
                    .expect("a region"),
            );
            registered.push(at.elapsed().as_secs_f64() * 1e3);
        }
        for id in ids {
            let at = Instant::now();
            host.adapter
                .unregister_region(&workspace, id)
                .expect("given back");
            released.push(at.elapsed().as_secs_f64() * 1e3);
        }
        let total = |values: &[f64]| values.iter().sum::<f64>();
        let most = |values: &[f64]| values.iter().copied().fold(0.0_f64, f64::max);
        eprintln!(
            "register kinds: kind={} chunks={chunks} bytes={} make_ms={:.1} (chunk max {:.1}) \
             register_ms={:.1} (chunk mean {:.1}, max {:.1}) unregister_ms={:.1} (chunk mean {:.1}, \
             max {:.1})",
            if touched { "touched" } else { "zeroed" },
            chunks as u64 * REGION_BYTES,
            total(&made),
            most(&made),
            total(&registered),
            total(&registered) / chunks as f64,
            most(&registered),
            total(&released),
            total(&released) / chunks as f64,
            most(&released),
        );
    }
}

/// **Registering 5 and 20 regions of 256 MiB, fresh against touched ahead** (1.25 GB and 5.3 GB).
#[test]
#[ignore = "diagnostic: opens /dev/kfd and needs Qwen3.5-0.8B-Q4_K_M.gguf (TENTA_QWEN35_08B)"]
fn diagnostic_registering_fresh_or_touched_regions() {
    let small = path(
        "TENTA_QWEN35_08B",
        tenta_test_models::path("bench/Qwen3.5-0.8B-Q4_K_M.gguf"),
    );
    let _lock = executor::plugin_lock();
    executor::reset();
    let mut host = Host::open();
    let (text, ..) = try_load_qwen_spanning(&mut host, &small, 2, 8_192, false, 2_048)
        .unwrap_or_else(|(refusal, detail)| panic!("sealed: {refusal:?}: {detail}"));
    // a first registration warms the road (the KFD's own first-use costs)
    register_kinds(&mut host, &text, 1);
    for chunks in [5, 20] {
        register_kinds(&mut host, &text, chunks);
    }
    drop(host);
    executor::reset();
}

/// **An image larger than the card's room lands with its leading blocks in the host store, nothing
/// spilled** (the RAM-tier cell's 226K turn, 2026-11-18): seat 1's 155,648-position prompt published,
/// its next steps taken (the cold rows), exported into registered regions; seat 1 gone, the card's
/// extents given back and the budget held to about half the image; then the image imported into seat
/// 0 while seat 2 streams. The import's phase line shows the lead `stored` and `spilled=0`; the move
/// is done well under a second; the streaming seat never stalls; seat 0's steps are the cold rows
/// (its leading blocks read in place or through the KV ring). Raw lines on stderr.
///
/// **Mutation.** Map the image on the card part by part and spill the parts (the road before): the
/// phase line shows `spilled` past zero and the move takes seconds.
#[test]
#[ignore = "opens /dev/kfd and needs qwen38-27b-mxfp4-w4a4.gguf (TENTA_QWEN38_MXFP4)"]
fn an_image_past_the_cards_room_lands_its_lead_in_the_store_with_the_cold_rows() {
    image_into_the_store(false, 155_648, 2);
}

/// **The host store is reserved whole at load, and a 5.9 GB lead lands in it with no registration
/// in any word** (the owner's decision of 2026-11-18: host memory for the tiers is reserved at start):
/// the load places, faults in and registers every chunk of the store (`tenta-backend-amd
/// kv_host_store asked=.. reserved=..`), so a 225,280-position image with the card held to a quarter
/// of it, about 5.9 GB in the store, is enqueued at once (no `BUSY`); no enqueue word over 20 ms, no
/// gap of the streaming seat over 50 ms past its step, and the cold rows after.
///
/// **Mutation.** Leave a chunk of the store unregistered at load, or register it in the word: the
/// load's figures part, or the enqueue word holds the thread.
#[test]
#[ignore = "opens /dev/kfd and needs qwen38-27b-mxfp4-w4a4.gguf (TENTA_QWEN38_MXFP4)"]
fn a_store_reserved_at_load_takes_a_six_gigabyte_lead_with_no_wait_and_the_cold_rows() {
    image_into_the_store(false, 225_280, 4);
}

/// **[`an_image_past_the_cards_room_lands_its_lead_in_the_store_with_the_cold_rows`] beside a DSpine
/// drafter** (its rings records of the one budget, which the promised seats still want): the card's
/// room is priced and backed with the same reservation, so the split holds and the import lands.
#[test]
#[ignore = "opens /dev/kfd and needs qwen38-27b-mxfp4-w4a4.gguf and the published DSpine drafter"]
fn an_image_past_the_cards_room_lands_its_lead_in_the_store_beside_a_drafter() {
    image_into_the_store(true, 155_648, 2);
}

/// The road of the tests above: a `long`-position image, the card held to `1 / part` of it, a DSpine
/// drafter attached where `drafter`.
fn image_into_the_store(drafter: bool, long: usize, part: u64) {
    const STEPS: usize = 8;
    let qwen = path(
        "TENTA_QWEN38_MXFP4",
        tenta_test_models::path("bench/qwen38-27b-mxfp4-w4a4.gguf"),
    );
    let _lock = executor::plugin_lock();
    executor::reset();
    super::resident::one_budget_for_tests::set(true);
    super::resident::kv_host_store_for_tests::set(HOST_STORE_BYTES);
    let mut host = Host::open();
    host.plan = Some(served_fp8_plan());
    let loaded = try_load_qwen_spanning(&mut host, &qwen, 4, (long + 8_192) as u64, false, 2_048);
    super::resident::one_budget_for_tests::set(false);
    super::resident::kv_host_store_for_tests::set(0);
    let (text, vocabulary, prompts) =
        loaded.unwrap_or_else(|(refusal, detail)| panic!("sealed: {refusal:?}: {detail}"));
    if drafter {
        executor::attach_dspine_for_a_test(
            text.model.0.raw,
            std::path::Path::new(tenta_test_models::path(
                "drafter-cache/tencent-qwen3.8-27b-dspine-b16",
            )),
            4,
        )
        .expect("the DSpine drafter attached");
    }
    // the store reserved and registered whole at load: every chunk the layout cut is registered
    let (store, _, _) = tier(&text, 0)[0];
    let (_, slots, bytes, _, chunks) = store.expect("a host store");
    eprintln!(
        "into store: the store holds {slots} slots, {chunks} chunks registered ({bytes} bytes) at load"
    );
    assert!(chunks > 0 && bytes > 0, "the store is registered at load");
    assert_eq!(
        bytes % chunks,
        0,
        "every chunk is registered in every arena: {bytes} bytes over {chunks} chunks"
    );
    let workspace = host.seat(&text, 0);
    for slot in 0..3 {
        assert_eq!(
            host.adapter
                .acquire_seat(&workspace)
                .expect("an answer")
                .seat,
            slot
        );
    }
    host.adapter
        .set_snapshot_budget(&workspace, 4 << 30)
        .expect("the snapshot budget");
    let tokens = |count: usize| -> Vec<u32> {
        prompts
            .iter()
            .flatten()
            .copied()
            .cycle()
            .take(count)
            .collect()
    };
    let mut beside = Beside::new(2, tokens(STREAM_PROMPT), STREAM_STEPS);
    for _ in 0..8 {
        beside.advance(&mut host, &text, vocabulary);
    }
    host.fresh_seat(&text, 1, long as u64 + 64);
    let row = host
        .prompt(&text, 1, &tokens(long), 2_048, vocabulary)
        .expect("the long prompt");
    let first = (argmax(&row), long as u64);
    assert_eq!(
        host.adapter
            .publish_prefix(&share(&host, &text, 1, 1, long as u64))
            .expect("publish_prefix"),
        1
    );
    let cold = walk(&mut host, &text, 1, first, vocabulary, STEPS);
    let exported = share(&host, &text, 1, 1, long as u64);
    let size = host
        .adapter
        .export_prefix(&transfer(exported, 0, 0), &mut [])
        .expect("the size query");
    eprintln!(
        "into store: KFD system memory held {} of a bound of {:?} before the regions of {size} bytes",
        crate::memory::system_bound::held(),
        crate::memory::system_bound::bound()
    );
    let (ids, segments) = regions_for(&mut host, &text, size);
    host.adapter
        .enqueue_export_prefix(&transfer(exported, 0, size), &segments, 51)
        .expect("the export enqueued");
    let (state, ..) = wait_move(&mut host, &text, 51, size, None);
    assert_eq!(state.state, TRANSFER_DONE, "{state:?}");
    host.adapter
        .collect_transfer(&host.seat(&text, 0), 51)
        .expect("the export collected");
    host.adapter
        .release_seat(&host.seat(&text, 1))
        .expect("the request ends");
    host.adapter
        .truncate_seat(&host.seat(&text, 1), 0)
        .expect("cut to nothing");
    host.adapter
        .drop_prefix(&share(&host, &text, 0, 1, 0))
        .expect("drop_prefix");
    let (given, _) = executor::relocate_kv_for_a_test(text.model.0.raw).expect("given back");
    // the card's budget held to `1 / part` of the image: the rest of it must land in the store
    let held =
        executor::hold_budget_for_a_test(text.model.0.raw, Some(size / part), &[]).expect("held");
    eprintln!("into store: image={size} bytes, extents given back {given:?}, held {held:?}");
    beside.advance(&mut host, &text, vocabulary);
    let alone = (0..8)
        .map(|_| {
            let at = Instant::now();
            beside.advance(&mut host, &text, vocabulary);
            at.elapsed().as_secs_f64() * 1e3
        })
        .sum::<f64>()
        / 8.0;
    // the import asked again at every word of the streaming seat while its store chunks register
    let waited = Instant::now();
    let (mut words, mut gap_waiting, mut busy) = (Vec::new(), 0.0_f64, 0_usize);
    let mut previous = Instant::now();
    let enqueued = loop {
        let at = Instant::now();
        let asked = host.adapter.enqueue_import_prefix(
            &transfer(share(&host, &text, 0, 2, long as u64), 0, size),
            &segments,
            52,
        );
        let word = at.elapsed().as_secs_f64() * 1e3;
        words.push(word);
        match asked {
            Ok(()) => break word,
            Err(refusal) if refusal.status() == tenta_device::plugin::Status::BUSY => {
                busy += 1;
                assert!(
                    waited.elapsed() < Duration::from_secs(60),
                    "the import still waits: {refusal:?}"
                );
                let at = Instant::now();
                beside.advance(&mut host, &text, vocabulary);
                let step = at.elapsed().as_secs_f64() * 1e3;
                if step > alone + 20.0 {
                    eprintln!(
                        "into store: a streaming step took {step:.1} ms while the import waited"
                    );
                }
                gap_waiting = gap_waiting.max(previous.elapsed().as_secs_f64() * 1e3);
                previous = Instant::now();
            }
            Err(refusal) => panic!("the import refused: {refusal:?}"),
        }
    };
    eprintln!(
        "into store: the import's words {:?}",
        words
            .iter()
            .map(|word| format!("{word:.1}"))
            .collect::<Vec<_>>()
    );
    eprintln!(
        "into store: the import waited {busy} words over {:.1} ms (word max {:.1} ms, the \
         streaming seat's largest gap meanwhile {gap_waiting:.1} ms)",
        waited.elapsed().as_secs_f64() * 1e3,
        words.iter().copied().fold(0.0_f64, f64::max)
    );
    let last_step = Instant::now();
    let (timing, done) = stream_beside(&mut host, &text, 52, &mut beside, vocabulary, last_step);
    let answer = host
        .adapter
        .collect_transfer(&host.seat(&text, 0), 52)
        .expect("the import collected");
    assert_eq!(answer.landed, 1);
    move_line(
        &format!("import into store drafter={drafter} long={long} image={size}"),
        enqueued,
        done,
        &timing,
        alone,
    );
    let (_, (leading, in_host, blocks), _) = tier(&text, 0)[0];
    eprintln!(
        "into store: seat 0's first {leading} of {blocks} blocks are in the store ({in_host} there)"
    );
    assert!(leading > 0, "the image's lead landed in the store");
    // the store registered at load: nothing waits for a chunk
    assert_eq!(busy, 0, "the import waited for the store");
    let word_max = words.iter().copied().fold(0.0_f64, f64::max);
    assert!(
        word_max < 20.0,
        "a word of the import held the thread {word_max:.1} ms"
    );
    // the copies run on the card's copy engine at about 24 GB/s: a 7.65 GB image is about 330 ms
    assert!(done < 2_000.0, "the copies took {done:.1} ms");
    assert!(
        timing.gap_max.max(gap_waiting) < alone + 50.0,
        "the streaming seat stalled {:.1} ms (alone {alone:.1})",
        timing.gap_max.max(gap_waiting)
    );
    host.adapter
        .reserve_seat(&host.seat(&text, 0), long as u64 + 64)
        .expect("the promise");
    let image = read_segments(&mut host, &text, &segments);
    imported_image_digest(&mut host, &text, ("into-store", 0, long as u64), &image);
    let imported = walk(&mut host, &text, 0, first, vocabulary, STEPS);
    let equal = |a: &[f32], b: &[f32]| a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits());
    let differing: Vec<usize> = (0..STEPS)
        .filter(|&step| !equal(&cold[step], &imported[step]))
        .collect();
    eprintln!("into store: the imported seat's steps differing from the cold run's: {differing:?}");
    assert!(
        differing.is_empty(),
        "the imported seat steps the cold rows"
    );
    executor::hold_budget_for_a_test(text.model.0.raw, None, &held).expect("released");
    unregister(&mut host, &text, &ids);
    drop(host);
    executor::reset();
}

/// **An import whose card room idle seats hold lands after their spill jobs, its card share the whole
/// image, with the cold rows** (the served RAM cell of 2026-11-18, where a restored seat's room was made
/// by spilling idle seats on the compute queue inside the import's word: `import_room_slow blocks=2176
/// ms=7047.7`, the other client stalled up to 64 s, and the restored seat landed mostly in the store):
/// one card, the served FP8 cache, a host store; a 65,536-position prefix exported and dropped; an idle
/// seat (no promise) holding a 65,536-position context; the card's budget held to half the image, so the
/// image fits on the card only once the idle seat's blocks move to the store. The import waits (`BUSY`,
/// `spill_landing`) while the idle seat's spill runs on the transfer queue beside the streaming seat's
/// steps, then lands with every block on the card; the idle seat's blocks are in the store; no word over
/// 20 ms, no gap of the streaming seat over 50 ms past its step, and the imported seat steps the cold
/// rows; the idle seat then steps the rows it stepped before its spill.
///
/// **Mutation.** Spill the idle seat on the compute queue inside the import's word (the road before):
/// that word takes seconds and this fails; commit a spill before its copies landed: the idle seat's
/// rows differ.
#[test]
#[ignore = "opens /dev/kfd and needs qwen38-27b-mxfp4-w4a4.gguf (TENTA_QWEN38_MXFP4)"]
fn an_import_beside_idle_seats_lands_after_their_spill_jobs_with_the_cold_rows() {
    const LONG: usize = 65_536;
    const STEPS: usize = 8;
    let qwen = path(
        "TENTA_QWEN38_MXFP4",
        tenta_test_models::path("bench/qwen38-27b-mxfp4-w4a4.gguf"),
    );
    let _lock = executor::plugin_lock();
    executor::reset();
    super::resident::one_budget_for_tests::set(true);
    super::resident::kv_host_store_for_tests::set(HOST_STORE_BYTES);
    let mut host = Host::open();
    host.plan = Some(served_fp8_plan());
    let loaded = try_load_qwen_spanning(&mut host, &qwen, 4, (LONG + 8_192) as u64, false, 2_048);
    super::resident::one_budget_for_tests::set(false);
    super::resident::kv_host_store_for_tests::set(0);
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
    host.adapter
        .set_snapshot_budget(&workspace, 4 << 30)
        .expect("the snapshot budget");
    let tokens = |count: usize, skip: usize| -> Vec<u32> {
        prompts
            .iter()
            .flatten()
            .copied()
            .cycle()
            .skip(skip)
            .take(count)
            .collect()
    };
    let mut beside = Beside::new(2, tokens(STREAM_PROMPT, 0), STREAM_STEPS);
    for _ in 0..8 {
        beside.advance(&mut host, &text, vocabulary);
    }
    // the prefix: published, its cold rows walked, exported and dropped
    host.fresh_seat(&text, 1, LONG as u64 + 64);
    let row = host
        .prompt(&text, 1, &tokens(LONG, 0), 2_048, vocabulary)
        .expect("the long prompt");
    let first = (argmax(&row), LONG as u64);
    assert_eq!(
        host.adapter
            .publish_prefix(&share(&host, &text, 1, 1, LONG as u64))
            .expect("publish_prefix"),
        1
    );
    let cold = walk(&mut host, &text, 1, first, vocabulary, STEPS);
    let exported = share(&host, &text, 1, 1, LONG as u64);
    let size = host
        .adapter
        .export_prefix(&transfer(exported, 0, 0), &mut [])
        .expect("the size query");
    let (ids, segments) = regions_for(&mut host, &text, size);
    host.adapter
        .enqueue_export_prefix(&transfer(exported, 0, size), &segments, 61)
        .expect("the export enqueued");
    let (state, ..) = wait_move(&mut host, &text, 61, size, None);
    assert_eq!(state.state, TRANSFER_DONE, "{state:?}");
    host.adapter
        .collect_transfer(&host.seat(&text, 0), 61)
        .expect("the export collected");
    host.adapter
        .release_seat(&host.seat(&text, 1))
        .expect("the request ends");
    host.adapter
        .truncate_seat(&host.seat(&text, 1), 0)
        .expect("cut to nothing");
    host.adapter
        .drop_prefix(&share(&host, &text, 0, 1, 0))
        .expect("drop_prefix");
    // the idle seat: its context's steps walked once for their rows, the context written again (a
    // recurrent seat does not rewind) and left with no promise
    host.fresh_seat(&text, 3, LONG as u64 + 64);
    let row = host
        .prompt(&text, 3, &tokens(LONG, 7), 2_048, vocabulary)
        .expect("the idle seat's prompt");
    let idle_first = (argmax(&row), LONG as u64);
    let idle_rows = walk(&mut host, &text, 3, idle_first, vocabulary, STEPS);
    host.fresh_seat(&text, 3, LONG as u64 + 64);
    let row = host
        .prompt(&text, 3, &tokens(LONG, 7), 2_048, vocabulary)
        .expect("the idle seat's prompt again");
    assert_eq!((argmax(&row), LONG as u64), idle_first);
    host.adapter
        .reserve_seat(&host.seat(&text, 3), 0)
        .expect("the idle seat's promise given back");
    let (given, _) = executor::relocate_kv_for_a_test(text.model.0.raw).expect("given back");
    let held =
        executor::hold_budget_for_a_test(text.model.0.raw, Some(size / 2), &[]).expect("held");
    let (_, (_, idle_in_host_before, idle_blocks), _) = tier(&text, 3)[0];
    eprintln!(
        "idle spill: image={size} bytes, extents given back {given:?}, held {held:?}, the idle \
         seat holds {idle_blocks} blocks ({idle_in_host_before} in the store)"
    );
    beside.advance(&mut host, &text, vocabulary);
    let alone = (0..8)
        .map(|_| {
            let at = Instant::now();
            beside.advance(&mut host, &text, vocabulary);
            at.elapsed().as_secs_f64() * 1e3
        })
        .sum::<f64>()
        / 8.0;
    let waited = Instant::now();
    let (mut words, mut gap_waiting, mut busy) = (Vec::new(), 0.0_f64, 0_usize);
    let mut previous = Instant::now();
    let enqueued = loop {
        let at = Instant::now();
        let asked = host.adapter.enqueue_import_prefix(
            &transfer(share(&host, &text, 0, 2, LONG as u64), 0, size),
            &segments,
            62,
        );
        let word = at.elapsed().as_secs_f64() * 1e3;
        words.push(word);
        match asked {
            Ok(()) => break word,
            Err(refusal) if refusal.status() == tenta_device::plugin::Status::BUSY => {
                busy += 1;
                assert!(
                    waited.elapsed() < Duration::from_secs(60),
                    "the import still waits: {refusal:?}"
                );
                beside.advance(&mut host, &text, vocabulary);
                gap_waiting = gap_waiting.max(previous.elapsed().as_secs_f64() * 1e3);
                previous = Instant::now();
            }
            Err(refusal) => panic!("the import refused: {refusal:?}"),
        }
    };
    eprintln!(
        "idle spill: the import waited {busy} words over {:.1} ms (word max {:.1} ms, the \
         streaming seat's largest gap meanwhile {gap_waiting:.1} ms, alone {alone:.1} ms)",
        waited.elapsed().as_secs_f64() * 1e3,
        words.iter().copied().fold(0.0_f64, f64::max)
    );
    let last_step = Instant::now();
    let (timing, done) = stream_beside(&mut host, &text, 62, &mut beside, vocabulary, last_step);
    let answer = host
        .adapter
        .collect_transfer(&host.seat(&text, 0), 62)
        .expect("the import collected");
    assert_eq!(answer.landed, 1);
    move_line(
        &format!("import beside an idle seat long={LONG} image={size}"),
        enqueued,
        done,
        &timing,
        alone,
    );
    let (_, (leading, in_host, blocks), _) = tier(&text, 0)[0];
    let (_, (_, idle_in_host, idle_blocks), _) = tier(&text, 3)[0];
    eprintln!(
        "idle spill: seat 0's first {leading} of {blocks} blocks are in the store ({in_host} \
         there); the idle seat holds {idle_in_host} of its {idle_blocks} blocks in the store"
    );
    assert!(
        busy > 0,
        "the import never waited for the idle seat's spill"
    );
    assert_eq!(in_host, 0, "the image's card share is the whole image");
    assert!(
        idle_in_host > idle_in_host_before,
        "the idle seat's blocks moved to the store"
    );
    let word_max = words.iter().copied().fold(0.0_f64, f64::max);
    assert!(
        word_max < 20.0,
        "a word of the import held the thread {word_max:.1} ms"
    );
    assert!(
        timing.gap_max.max(gap_waiting) < alone + 50.0,
        "the streaming seat stalled {:.1} ms (alone {alone:.1})",
        timing.gap_max.max(gap_waiting)
    );
    host.adapter
        .reserve_seat(&host.seat(&text, 0), LONG as u64 + 64)
        .expect("the promise");
    let image = read_segments(&mut host, &text, &segments);
    imported_image_digest(&mut host, &text, ("beside-idle", 0, LONG as u64), &image);
    let imported = walk(&mut host, &text, 0, first, vocabulary, STEPS);
    let equal = |a: &[f32], b: &[f32]| a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits());
    let differing: Vec<usize> = (0..STEPS)
        .filter(|&step| !equal(&cold[step], &imported[step]))
        .collect();
    assert!(
        differing.is_empty(),
        "the imported seat steps the cold rows (differing {differing:?})"
    );
    // the idle seat, its oldest blocks now in the store, steps from its context: its rows are the
    // ones the same context stepped before any spill
    host.adapter
        .reserve_seat(&host.seat(&text, 3), LONG as u64 + 64)
        .expect("the idle seat's promise");
    let again = walk(&mut host, &text, 3, idle_first, vocabulary, STEPS);
    let differing: Vec<usize> = (0..STEPS)
        .filter(|&step| !equal(&idle_rows[step], &again[step]))
        .collect();
    assert!(
        differing.is_empty(),
        "the spilled idle seat steps its own rows (differing {differing:?})"
    );
    executor::hold_budget_for_a_test(text.model.0.raw, None, &held).expect("released");
    unregister(&mut host, &text, &ids);
    drop(host);
    executor::reset();
}

/// **A dead prefix spills to the host store before an import, so the import lands on the card, and the
/// spilled prefix attaches later with the cold rows from the store** (ABI 59 `spill_prefix`): one card, the
/// served FP8 cache, a host store reserved at load. A 65,536-position prefix is published by seat 1 and left
/// with no seat (the request over, the seat cut to nothing), after the seat's own spill moved 256 of its frozen
/// blocks (only its row maps them beside the handle) and `get_prefix_holding` answers the handle's card blocks
/// alone; a second prefix of the same length is exported
/// and dropped; the card's budget is held to half the image, so the image lands wholly on the card only
/// where the dead prefix's blocks go to the store first. `spill_prefix` plans every one of them (an SDMA job,
/// no wait in the word), the streaming seat's words settle the job, and the import then lands with no block
/// in the store, stepping the cold rows; the spilled prefix attached to another seat steps its own cold rows
/// read from the store; once seat 0's request is over, the fill-back moves it onto the card and it steps its
/// next cold rows from there. **The placement report's `leaving`** (ABI 62) is zero after `spill_seat` (it lands in
/// its word), the planned blocks right after `spill_prefix`, and zero once the job committed, which the report word
/// alone does, its card blocks then free.
///
/// **Mutation.** Answer `spill_prefix` zero (the road before), or plan store slots or seat-mapped blocks: the
/// planned count fails; count store slots in `get_prefix_holding`: the holding fails; leave frozen blocks on the
/// card at a seat's spill: the seat spill fails; leave `fill_ahead` out: the fill-back's wait fails; commit a
/// fill before its copies land: the filled rows differ; answer `leaving` zero (the slice before): the planned figure
/// fails; leave the report word without the commit (`settle_spills_for_a_report`): the landing wait fails.
#[test]
#[ignore = "opens /dev/kfd and needs qwen38-27b-mxfp4-w4a4.gguf (TENTA_QWEN38_MXFP4)"]
fn a_dead_prefix_spills_before_an_import_and_attaches_later_with_the_cold_rows() {
    const LONG: usize = 65_536;
    const STEPS: usize = 8;
    const SEAT_SPILL: u64 = 256;
    let qwen = path(
        "TENTA_QWEN38_MXFP4",
        tenta_test_models::path("bench/qwen38-27b-mxfp4-w4a4.gguf"),
    );
    let _lock = executor::plugin_lock();
    executor::reset();
    super::resident::one_budget_for_tests::set(true);
    super::resident::kv_host_store_for_tests::set(HOST_STORE_BYTES);
    let mut host = Host::open();
    host.plan = Some(served_fp8_plan());
    let loaded = try_load_qwen_spanning(&mut host, &qwen, 4, (LONG + 8_192) as u64, false, 2_048);
    super::resident::one_budget_for_tests::set(false);
    super::resident::kv_host_store_for_tests::set(0);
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
    host.adapter
        .set_snapshot_budget(&workspace, 4 << 30)
        .expect("the snapshot budget");
    let tokens = |count: usize, skip: usize| -> Vec<u32> {
        prompts
            .iter()
            .flatten()
            .copied()
            .cycle()
            .skip(skip)
            .take(count)
            .collect()
    };
    let mut beside = Beside::new(2, tokens(STREAM_PROMPT, 0), STREAM_STEPS);
    for _ in 0..8 {
        beside.advance(&mut host, &text, vocabulary);
    }
    // the dead prefix: published by seat 1, its cold rows walked, the seat cut to nothing
    host.fresh_seat(&text, 1, LONG as u64 + 64);
    let row = host
        .prompt(&text, 1, &tokens(LONG, 3), 2_048, vocabulary)
        .expect("the dead prefix's prompt");
    let dead_first = (argmax(&row), LONG as u64);
    assert_eq!(
        host.adapter
            .publish_prefix(&share(&host, &text, 1, 1, LONG as u64))
            .expect("publish_prefix"),
        1
    );
    let dead_cold = walk(&mut host, &text, 1, dead_first, vocabulary, 2 * STEPS);
    // the seat's spill moves the published prefix's frozen blocks only its own row maps, the handle's
    // list renamed (`BlockTable::spill_frozen_blocks`, on for one whole card)
    let seat_spilled = host
        .adapter
        .spill_seat(&host.seat(&text, 1), SEAT_SPILL)
        .expect("spill_seat");
    eprintln!("dead prefix: the publishing seat's spill moved {seat_spilled} frozen blocks");
    assert_eq!(
        seat_spilled, SEAT_SPILL,
        "a seat spills the frozen blocks only its row maps beside the handle"
    );
    let report = |host: &mut Host| {
        host.adapter
            .get_seat_capacity(&host.seat(&text, 0))
            .expect("the seat's capacity")
            .1
    };
    assert_eq!(
        report(&mut host).leaving,
        0,
        "spill_seat lands inside its word on this backend: nothing leaving"
    );
    host.adapter
        .release_seat(&host.seat(&text, 1))
        .expect("the request ends");
    host.adapter
        .truncate_seat(&host.seat(&text, 1), 0)
        .expect("cut to nothing");
    // the handle is the last holder of its card blocks alone: the store slots free no card room
    let holding = host
        .adapter
        .get_prefix_holding(&share(&host, &text, 1, 1, 0))
        .expect("get_prefix_holding");
    let dead_blocks = (LONG / 16) as u64;
    assert_eq!(
        holding.handle_freeable,
        dead_blocks - seat_spilled,
        "the holding counts the handle's card blocks, never its store slots"
    );
    // the image: a second prefix published by seat 3, its cold rows walked, exported and dropped
    host.fresh_seat(&text, 3, LONG as u64 + 64);
    let row = host
        .prompt(&text, 3, &tokens(LONG, 11), 2_048, vocabulary)
        .expect("the image's prompt");
    let first = (argmax(&row), LONG as u64);
    assert_eq!(
        host.adapter
            .publish_prefix(&share(&host, &text, 3, 2, LONG as u64))
            .expect("publish_prefix"),
        1
    );
    let cold = walk(&mut host, &text, 3, first, vocabulary, STEPS);
    let exported = share(&host, &text, 3, 2, LONG as u64);
    let size = host
        .adapter
        .export_prefix(&transfer(exported, 0, 0), &mut [])
        .expect("the size query");
    let (ids, segments) = regions_for(&mut host, &text, size);
    host.adapter
        .enqueue_export_prefix(&transfer(exported, 0, size), &segments, 71)
        .expect("the export enqueued");
    let (state, ..) = wait_move(&mut host, &text, 71, size, None);
    assert_eq!(state.state, TRANSFER_DONE, "{state:?}");
    host.adapter
        .collect_transfer(&host.seat(&text, 0), 71)
        .expect("the export collected");
    host.adapter
        .release_seat(&host.seat(&text, 3))
        .expect("the request ends");
    host.adapter
        .truncate_seat(&host.seat(&text, 3), 0)
        .expect("cut to nothing");
    host.adapter
        .drop_prefix(&share(&host, &text, 0, 2, 0))
        .expect("drop_prefix");
    let (given, _) = executor::relocate_kv_for_a_test(text.model.0.raw).expect("given back");
    let held =
        executor::hold_budget_for_a_test(text.model.0.raw, Some(size / 2), &[]).expect("held");
    eprintln!("dead prefix: image={size} bytes, extents given back {given:?}, held {held:?}");
    // the dead prefix's blocks planned into the store: an SDMA job, the word not waiting
    let at = Instant::now();
    let planned = host
        .adapter
        .spill_prefix(&share(&host, &text, 0, 1, 0), u64::MAX / 2)
        .expect("spill_prefix");
    let word = at.elapsed().as_secs_f64() * 1e3;
    eprintln!("dead prefix: spill_prefix planned {planned} blocks in a word of {word:.1} ms");
    assert_eq!(
        planned,
        dead_blocks - seat_spilled,
        "every card block of the dead prefix is planned, none of its store slots"
    );
    assert!(word < 20.0, "the spill's word held the thread {word:.1} ms");
    // **the report says the blocks leaving** (ABI 62) from spill_prefix's answer until the job commits,
    // and the report word itself commits it once landed (an otherwise idle server's host asks nothing else)
    let asked = report(&mut host);
    eprintln!(
        "dead prefix: the report after spill_prefix: leaving={} free={} blocks={}",
        asked.leaving, asked.free, asked.blocks
    );
    assert_eq!(
        asked.leaving, planned,
        "every planned card block is leaving until the job commits"
    );
    let landing = Instant::now();
    let landed = loop {
        let now = report(&mut host);
        if now.leaving == 0 {
            break now;
        }
        assert!(
            now.leaving <= planned,
            "leaving only falls: {} of {planned}",
            now.leaving
        );
        assert!(
            landing.elapsed() < Duration::from_secs(10),
            "the spill still leaving: {} blocks",
            now.leaving
        );
        std::thread::sleep(Duration::from_millis(1));
    };
    eprintln!(
        "dead prefix: nothing leaving after {:.1} ms of report words alone, free {} -> {}",
        landing.elapsed().as_secs_f64() * 1e3,
        asked.free,
        landed.free
    );
    assert!(
        landed.free > asked.free,
        "the committed blocks are the card's free blocks: {} -> {}",
        asked.free,
        landed.free
    );
    assert_eq!(
        host.adapter
            .spill_prefix(&share(&host, &text, 0, 1, 0), 1)
            .expect("spill_prefix"),
        0,
        "planned blocks are planned once"
    );
    assert_eq!(
        host.adapter
            .spill_prefix(&share(&host, &text, 0, 9, 0), 1)
            .expect("spill_prefix"),
        0,
        "an absent handle answers zero"
    );
    // the import, asked at every word of the streaming seat until the spill has landed
    let waited = Instant::now();
    let mut words = Vec::new();
    loop {
        let at = Instant::now();
        let asked = host.adapter.enqueue_import_prefix(
            &transfer(share(&host, &text, 0, 3, LONG as u64), 0, size),
            &segments,
            72,
        );
        words.push(at.elapsed().as_secs_f64() * 1e3);
        match asked {
            Ok(()) => break,
            Err(refusal) if refusal.status() == tenta_device::plugin::Status::BUSY => {
                assert!(
                    waited.elapsed() < Duration::from_secs(60),
                    "the import still waits: {refusal:?}"
                );
                beside.advance(&mut host, &text, vocabulary);
            }
            Err(refusal) => panic!("the import refused: {refusal:?}"),
        }
    }
    let last_step = Instant::now();
    let (timing, done) = stream_beside(&mut host, &text, 72, &mut beside, vocabulary, last_step);
    host.adapter
        .collect_transfer(&host.seat(&text, 0), 72)
        .expect("the import collected");
    // the request the image was restored for is promised at once (as the host seats it)
    host.adapter
        .reserve_seat(&host.seat(&text, 0), LONG as u64 + 64)
        .expect("the promise");
    let (_, (leading, in_host, blocks), _) = tier(&text, 0)[0];
    let word_max = words.iter().copied().fold(0.0_f64, f64::max);
    eprintln!(
        "dead prefix: the import's {} words (max {word_max:.1} ms), done in {done:.1} ms, the streaming \
         seat's largest gap {:.1} ms; seat 0's first {leading} of {blocks} blocks in the store ({in_host} \
         there)",
        words.len(),
        timing.gap_max
    );
    assert_eq!(in_host, 0, "the import lands on the card");
    assert_eq!(
        host.adapter
            .get_prefix_holding(&share(&host, &text, 1, 1, 0))
            .expect("get_prefix_holding")
            .handle_freeable,
        0,
        "the spilled prefix frees no card block"
    );
    assert!(
        word_max < 20.0,
        "a word of the import held the thread {word_max:.1} ms"
    );
    let image = read_segments(&mut host, &text, &segments);
    imported_image_digest(&mut host, &text, ("dead-prefix", 0, LONG as u64), &image);
    let imported = walk(&mut host, &text, 0, first, vocabulary, STEPS);
    let equal = |a: &[f32], b: &[f32]| a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits());
    assert!(
        (0..STEPS).all(|step| equal(&cold[step], &imported[step])),
        "the imported seat steps the cold rows"
    );
    // the spilled prefix attached to seat 1 again: its blocks read from the store, its own cold rows
    executor::hold_budget_for_a_test(text.model.0.raw, None, &held).expect("released");
    host.fresh_seat(&text, 1, LONG as u64 + 64);
    let attached = host
        .adapter
        .attach_prefix(&share(&host, &text, 1, 1, LONG as u64))
        .expect("attach_prefix");
    assert!(attached > 0, "the spilled prefix attaches");
    let (_, (_, attached_in_host, _), _) = tier(&text, 1)[0];
    eprintln!("dead prefix: the attached prefix holds {attached_in_host} blocks in the store");
    assert_eq!(
        attached_in_host as u64, dead_blocks,
        "the attached prefix's blocks are the store's"
    );
    let again = walk(&mut host, &text, 1, dead_first, vocabulary, STEPS);
    assert!(
        (0..STEPS).all(|step| equal(&dead_cold[step], &again[step])),
        "the spilled prefix steps its cold rows from the store"
    );
    // the card given room (seat 0's request over): the fill-back moves the attached prefix's store
    // blocks onto the card as a job, newest first, committed at rest by a later word
    host.adapter
        .release_seat(&host.seat(&text, 0))
        .expect("the request ends");
    host.adapter
        .truncate_seat(&host.seat(&text, 0), 0)
        .expect("cut to nothing");
    let filling = Instant::now();
    loop {
        // the fill's jobs start and commit on the model's words: past the streaming seat's script
        // it steps on, so the wait never hangs on a script that ended before the fill did
        if !beside.advance(&mut host, &text, vocabulary) {
            let (token, position) = beside.next.expect("the streaming seat stands");
            let row = steps(
                &mut host,
                &text,
                &[(beside.slot, token, position)],
                vocabulary,
            )
            .pop()
            .expect("a row");
            beside.next = Some((argmax(&row), position + 1));
        }
        let (_, (_, in_store, _), _) = tier(&text, 1)[0];
        if in_store == 0 {
            break;
        }
        assert!(
            filling.elapsed() < Duration::from_secs(30),
            "the fill-back left {in_store} blocks in the store (card free blocks {:?})",
            executor::card_free_blocks_for_a_test(text.model.0.raw)
        );
    }
    eprintln!(
        "dead prefix: the fill-back moved the prefix onto the card in {:.1} ms",
        filling.elapsed().as_secs_f64() * 1e3
    );
    let next = (argmax(&again[STEPS - 1]), LONG as u64 + STEPS as u64);
    let filled = walk(&mut host, &text, 1, next, vocabulary, STEPS);
    assert!(
        (0..STEPS).all(|step| equal(&dead_cold[STEPS + step], &filled[step])),
        "the filled prefix steps its cold rows from the card"
    );
    unregister(&mut host, &text, &ids);
    drop(host);
    executor::reset();
}

/// The positions of the never-fits test's prefix: eight prompt passes of 2,048 (the snapshot grid),
/// 1,024 blocks of the 0.8B's half cache, about 201 MB.
const NEVER_LONG: usize = 16_384;

/// The never-fits test's `@budget` (ABI 52 `pool-accounting`'s `parameters[1]`): `P` stays 4 GiB, the
/// model's own account a fraction of the image.
const NEVER_CAP: u64 = 128 << 20;

/// **One state record of the 0.8B in the budget** (20 MiB in whole granules): the whole of the fixed
/// part the rule counts for an import into one seat on a pool with no KV ring, pinned so a rule that
/// over-counts it (another seat's record, say) fails here, where the boundary below, read off the
/// same rule's record, could not tell.
const NEVER_RECORD: u64 = 20 << 20;

/// The never-fits test's `@budget` beside a host store, whose KV ring (about 98 MiB of the 0.8B's
/// banks) is fixed in the budget too.
const NEVER_STORE_CAP: u64 = 256 << 20;

/// The plan of a never-fits load: the prompt pass, the one byte budget with the model's cap (`0` none),
/// and a host key/value store of `store` bytes where not zero.
fn never_fits_plan(cap: u64, store: u64) -> Vec<PrecisionRoleRepr> {
    let mut plan = vec![
        PrecisionRoleRepr::request(
            role::PROMPT_PASS,
            PrecisionRoleRepr::PREFERRED,
            PrecisionRoleRepr::NATIVE,
            [2_048, 0, 0, 0],
        ),
        PrecisionRoleRepr::request(
            role::POOL_ACCOUNTING,
            PrecisionRoleRepr::REQUIRED,
            PrecisionRoleRepr::NATIVE,
            [1, cap, 0, 0],
        ),
    ];
    if store > 0 {
        plan.push(PrecisionRoleRepr::request(
            role::KV_HOST_STORE,
            PrecisionRoleRepr::REQUIRED,
            PrecisionRoleRepr::NATIVE,
            [store, 0, 0, 0],
        ));
    }
    plan
}

/// **The 0.8B loaded under `P` of 4 GiB and `plan`**, its seats 0 to 2 acquired and a snapshot budget
/// set: the text, its vocabulary and its prompts.
fn never_fits_load(
    host: &mut Host,
    qwen: &std::path::Path,
    plan: Vec<PrecisionRoleRepr>,
) -> (Resident, usize, Vec<Vec<u32>>) {
    host.plan = Some(plan);
    host.pool = Some((
        tenta_device::plugin::repr::WorkspacePolicyRepr::POOL_ONE_BUDGET,
        4 << 30,
    ));
    let (text, vocabulary, prompts) = try_load_qwen_spanning(host, qwen, 4, 32_768, false, 2_048)
        .unwrap_or_else(|(refusal, detail)| panic!("sealed: {refusal:?}: {detail}"));
    let workspace = host.seat(&text, 0);
    for slot in 0..3 {
        assert_eq!(
            host.adapter
                .acquire_seat(&workspace)
                .expect("an answer")
                .seat,
            slot
        );
    }
    host.adapter
        .set_snapshot_budget(&workspace, 1 << 30)
        .expect("the snapshot budget");
    (text, vocabulary, prompts)
}

/// **The record an import that never fits leaves**: code `OTHER` (never `memory`, which a host reads
/// as a want for room) and the sentence `import-never-fits: image_blocks=1024 ..` under the cap.
fn assert_never_fits_record(host: &mut Host, road: &str, cap: u64) -> String {
    assert_never_fits_record_of(
        host,
        road,
        (NEVER_LONG / crate::kernels::chunk::KV_BLOCK_POSITIONS, cap),
    )
}

/// [`assert_never_fits_record`] of an image of `blocks` blocks.
fn assert_never_fits_record_of(host: &mut Host, road: &str, (blocks, cap): (usize, u64)) -> String {
    let (code, detail) = last_record(host);
    eprintln!("never fits: {road}: code={code} {detail}");
    assert_eq!(code, RefusalReasonRepr::OTHER, "{road}: {detail}");
    assert!(
        detail.starts_with(&format!("import-never-fits: image_blocks={blocks} "))
            && detail.contains(&format!(" budget={cap} ")),
        "{road}: {detail}"
    );
    detail
}

/// **A group 44 enqueue of an image that never fits is a move that answers `FAILED`**, nothing
/// moved: the enqueue is taken, the poll answers `FAILED` with the rule's record (noted at the poll),
/// and the collect answers landed 0; the record is cleared first (an absent handle's attach leaves
/// its own), so the row cannot pass on an earlier road's record.
fn assert_enqueue_never_fits(
    host: &mut Host,
    text: &Resident,
    imported: Imported,
    image: &[u8],
    (length, cap): (u64, u64),
    road: &str,
) -> String {
    attach_absent(host, text, 2, 77);
    let window = enqueue_window(host, text, imported, image, (0, length), 900)
        .unwrap_or_else(|refusal| panic!("{road}: the enqueue was refused: {refusal:?}"));
    let (state, ..) = wait_move(host, text, 900, length, None);
    assert_eq!(state.state, TRANSFER_FAILED, "{road}: {state:?}");
    let detail = assert_never_fits_record(host, road, cap);
    let answer = host
        .adapter
        .collect_transfer(&host.seat(text, 0), 900)
        .expect("the failed move collected");
    assert_eq!(
        (answer.landed, answer.positions),
        (0, 0),
        "{road}: nothing landed"
    );
    unregister(host, text, &window.ids);
    assert_eq!(
        seat_blocks(text, 2)[0].0.len(),
        0,
        "{road}: the seat holds nothing"
    );
    detail
}

/// **Seat 1's whole image after a prompt of `tokens`** (group 43's windows), the seat cut to nothing
/// after.
fn seat_image_of(host: &mut Host, text: &Resident, tokens: &[u32], vocabulary: usize) -> Vec<u8> {
    let long = tokens.len() as u64;
    host.fresh_seat(text, 1, long + 64);
    host.prompt(text, 1, tokens, 2_048, vocabulary)
        .expect("the prompt");
    let size = host
        .adapter
        .export_seat(&seat_image(host.seat(text, 1), long, 0, 0), &mut [])
        .expect("the seat image query");
    assert!(size > 0, "seat 1 moves as an image");
    let window = tenta_device::plugin::repr::PREFIX_TRANSFER_WINDOW_BYTES as u64;
    let mut bytes = vec![0_u8; size as usize];
    let mut offset = 0;
    while offset < size {
        let length = window.min(size - offset);
        host.adapter
            .export_seat(
                &seat_image(host.seat(text, 1), long, offset, size),
                &mut bytes[offset as usize..(offset + length) as usize],
            )
            .expect("a seat image window");
        offset += length;
    }
    host.adapter
        .truncate_seat(&host.seat(text, 1), 0)
        .expect("cut to nothing");
    bytes
}

/// **Group 43's import of `bytes` (a seat image of `positions`) into seat 2**, in windows: the
/// completing window's answer.
fn import_seat_whole(
    host: &mut Host,
    text: &Resident,
    positions: u64,
    bytes: &[u8],
) -> tenta_device::plugin::repr::SeatImageAnswerRepr {
    let size = bytes.len() as u64;
    let window = tenta_device::plugin::repr::PREFIX_TRANSFER_WINDOW_BYTES as u64;
    let mut offset = 0;
    let mut last = None;
    while offset < size {
        let length = window.min(size - offset);
        last = Some(
            host.adapter
                .import_seat(
                    &seat_image(host.seat(text, 2), positions, offset, size),
                    &bytes[offset as usize..(offset + length) as usize],
                )
                .expect("a seat image window answers"),
        );
        offset += length;
    }
    last.expect("a window")
}

/// **An import of an image the model's budget can never hold is a miss of its own, never a wait**
/// (the rule of 2026-11-20, [`crate::kernels::schedule::ImportFit`]): on one R9700 the Qwen 3.5 0.8B
/// writes a prompt of [`NEVER_LONG`] positions under `P` of 4 GiB, and its prefix image (group 30) and
/// its seat image (group 43) are taken, the prefix imported back into another, promised seat (the
/// image lands: the control). Loaded again with the same `P` and an `@budget` of [`NEVER_CAP`]: group
/// 30's import answers 0 with the record `OTHER` `import-never-fits: ..`; group 44's whole import, its
/// first window of a chain and its seat import are moves that answer `FAILED` with that record,
/// collected landed 0; group 43's seat import answers no positions and no pool code with the same
/// record; the record is cleared before every road. **The boundary**: seat images of exactly
/// `can_hold` blocks (the figure that load's record names) and of one position more, imported under
/// the same cap with seats 0 and 1 retired (every other holding of the account gone, as the rule
/// reads it; with their records held the first answers the pools' room short, `bytes_short=` one
/// extent, a wait): the first lands, the second is the rule's miss. Beside a host store (its KV ring's
/// banks fixed in the budget, so the cap is [`NEVER_STORE_CAP`]): with a store too small for the lead
/// (32 MiB, one chunk) group 44 still misses, the store named; with one that holds it (512 MiB) the
/// same image is enqueued and lands, its lead in the store.
///
/// **Mutation.** Leave the store out of the rule: the last phase is refused. Over-count the fixed
/// part (a record for every seat id): group 30's record names `fixed` past [`NEVER_RECORD`] (the
/// boundary alone, read off that record, would move with it and still pass).
#[test]
#[ignore = "opens /dev/kfd and needs Qwen3.5-0.8B-Q4_K_M.gguf (TENTA_QWEN35_08B)"]
fn an_image_the_budget_can_never_hold_is_a_miss_of_its_own_never_a_wait() {
    let qwen = path(
        "TENTA_QWEN35_08B",
        tenta_test_models::path("bench/Qwen3.5-0.8B-Q4_K_M.gguf"),
    );
    let long = NEVER_LONG as u64;
    let _lock = executor::plugin_lock();
    executor::reset();
    // the images, under a budget that holds them
    let mut host = Host::open();
    let (text, vocabulary, prompts) = never_fits_load(&mut host, &qwen, never_fits_plan(0, 0));
    let tokens: Vec<u32> = prompts
        .iter()
        .flatten()
        .copied()
        .cycle()
        .take(NEVER_LONG)
        .collect();
    host.fresh_seat(&text, 1, long + 64);
    host.prompt(&text, 1, &tokens, 2_048, vocabulary)
        .expect("the long prompt");
    let seat_size = host
        .adapter
        .export_seat(&seat_image(host.seat(&text, 1), long, 0, 0), &mut [])
        .expect("the seat image query");
    assert!(seat_size > 0, "seat 1 moves as an image");
    let mut seat_bytes = vec![0_u8; seat_size as usize];
    let window = tenta_device::plugin::repr::PREFIX_TRANSFER_WINDOW_BYTES as u64;
    let mut offset = 0;
    while offset < seat_size {
        let length = window.min(seat_size - offset);
        host.adapter
            .export_seat(
                &seat_image(host.seat(&text, 1), long, offset, seat_size),
                &mut seat_bytes[offset as usize..(offset + length) as usize],
            )
            .expect("a seat image window");
        offset += length;
    }
    assert_eq!(
        host.adapter
            .publish_prefix(&share(&host, &text, 1, 1, long))
            .expect("publish_prefix"),
        1
    );
    let exported = share(&host, &text, 1, 1, long);
    let size = host
        .adapter
        .export_prefix(&transfer(exported, 0, 0), &mut [])
        .expect("the size query");
    let mut image = vec![0_u8; size as usize];
    let mut offset = 0;
    while offset < size {
        let length = window.min(size - offset);
        host.adapter
            .export_prefix(
                &transfer(exported, offset, size),
                &mut image[offset as usize..(offset + length) as usize],
            )
            .expect("an export window");
        offset += length;
    }
    eprintln!("never fits: prefix image {size} bytes, seat image {seat_size} bytes");
    // the host promises a seat its image's positions before it imports (the pool backs them)
    assert_eq!(
        host.adapter
            .reserve_seat(&host.seat(&text, 2), long + 64)
            .expect("the promise")
            .granted,
        1
    );
    let control = share(&host, &text, 2, 2, long);
    let mut offset = 0;
    let mut answered = 0;
    while offset < size {
        let length = window.min(size - offset);
        answered = host
            .adapter
            .import_prefix(
                &transfer(control, offset, size),
                &image[offset as usize..(offset + length) as usize],
            )
            .expect("an import window answers");
        offset += length;
    }
    let (code, detail) = last_record(&mut host);
    assert_eq!(answered, long, "the control lands: code={code} {detail}");
    drop(host);
    executor::reset();

    // under the cap and no store: every road refuses by the rule, nothing moved
    let mut host = Host::open();
    let (text, _, _) = never_fits_load(&mut host, &qwen, never_fits_plan(NEVER_CAP, 0));
    let imported = share(&host, &text, 2, 3, long);
    attach_absent(&mut host, &text, 2, 77);
    let mut offset = 0;
    let mut answered = u64::MAX;
    while offset < size {
        let length = window.min(size - offset);
        answered = host
            .adapter
            .import_prefix(
                &transfer(imported, offset, size),
                &image[offset as usize..(offset + length) as usize],
            )
            .expect("an import window answers");
        offset += length;
    }
    assert_eq!(
        answered, 0,
        "group 30's import of an image that never fits is a miss"
    );
    let group_30 = assert_never_fits_record(&mut host, "group 30", NEVER_CAP);
    assert!(
        group_30.contains(&format!(" fixed={NEVER_RECORD} ")),
        "the fixed part is the importing seat's record alone: {group_30}"
    );
    assert_eq!(
        seat_blocks(&text, 2)[0].0.len(),
        0,
        "the seat holds nothing after the miss"
    );
    assert_enqueue_never_fits(
        &mut host,
        &text,
        Imported::Prefix(imported),
        &image,
        (size, NEVER_CAP),
        "group 44 whole",
    );
    let first_window = (32_u64 << 20).min(size);
    assert!(
        first_window < size,
        "the chain's first window is short of the image"
    );
    assert_enqueue_never_fits(
        &mut host,
        &text,
        Imported::Prefix(imported),
        &image,
        (first_window, NEVER_CAP),
        "group 44 first window",
    );
    let seat = host.seat(&text, 2);
    assert_enqueue_never_fits(
        &mut host,
        &text,
        Imported::Seat(seat, long),
        &seat_bytes,
        (seat_size, NEVER_CAP),
        "group 44 seat",
    );
    attach_absent(&mut host, &text, 2, 77);
    let last = import_seat_whole(&mut host, &text, long, &seat_bytes);
    assert_eq!(
        (last.positions, last.exhausted),
        (0, 0),
        "group 43's import of an image that never fits is a miss, no pool short"
    );
    assert_never_fits_record(&mut host, "group 43", NEVER_CAP);
    assert_eq!(
        seat_blocks(&text, 2)[0].0.len(),
        0,
        "the seat holds nothing"
    );
    drop(host);
    executor::reset();

    // the boundary: seat images of exactly `can_hold` blocks and of one position more
    let can_hold: usize = group_30
        .split_whitespace()
        .find_map(|word| word.strip_prefix("can_hold="))
        .and_then(|figure| figure.parse().ok())
        .expect("the record names can_hold");
    let edge = can_hold * crate::kernels::chunk::KV_BLOCK_POSITIONS;
    let mut host = Host::open();
    let (text, vocabulary, _) = never_fits_load(&mut host, &qwen, never_fits_plan(0, 0));
    let fits = seat_image_of(&mut host, &text, &tokens[..edge], vocabulary);
    let over = seat_image_of(&mut host, &text, &tokens[..=edge], vocabulary);
    drop(host);
    executor::reset();
    let mut host = Host::open();
    let (text, _, _) = never_fits_load(&mut host, &qwen, never_fits_plan(NEVER_CAP, 0));
    // every other holding of the account given back (the rule's "with every other holding gone"):
    // seats 0 and 1 retired, so their state records go back to the budget
    for slot in [1, 0] {
        host.adapter
            .retire_seat(&host.seat(&text, slot))
            .expect("an idle seat retired");
    }
    attach_absent(&mut host, &text, 2, 77);
    let landed = import_seat_whole(&mut host, &text, edge as u64, &fits);
    let (code, detail) = last_record(&mut host);
    eprintln!(
        "never fits: the boundary, {can_hold} blocks ({edge} positions): positions={} exhausted={} \
         code={code} {detail}",
        landed.positions, landed.exhausted
    );
    assert_eq!(
        (landed.positions, landed.exhausted),
        (edge as u64, 0),
        "an image of exactly can_hold blocks lands: code={code} {detail}"
    );
    host.adapter
        .truncate_seat(&host.seat(&text, 2), 0)
        .expect("cut to nothing");
    attach_absent(&mut host, &text, 2, 77);
    let missed = import_seat_whole(&mut host, &text, edge as u64 + 1, &over);
    assert_eq!(
        (missed.positions, missed.exhausted),
        (0, 0),
        "one position past can_hold is the rule's miss"
    );
    let detail = assert_never_fits_record_of(
        &mut host,
        "group 43 past the boundary",
        (can_hold + 1, NEVER_CAP),
    );
    assert!(
        detail.contains(&format!(
            "image_blocks={} can_hold={can_hold} ",
            can_hold + 1
        )),
        "{detail}"
    );
    drop(host);
    executor::reset();

    // a store too small for the lead: still never, the store counted
    let mut host = Host::open();
    let (text, _, _) =
        never_fits_load(&mut host, &qwen, never_fits_plan(NEVER_STORE_CAP, 32 << 20));
    let imported = share(&host, &text, 2, 3, long);
    let detail = assert_enqueue_never_fits(
        &mut host,
        &text,
        Imported::Prefix(imported),
        &image,
        (size, NEVER_STORE_CAP),
        "group 44 beside a small store",
    );
    assert!(
        !detail.contains(" store=0 "),
        "the store is counted: {detail}"
    );
    drop(host);
    executor::reset();

    // a store that holds the lead: the same image lands, its lead in the store
    let mut host = Host::open();
    let (text, _, _) = never_fits_load(
        &mut host,
        &qwen,
        never_fits_plan(NEVER_STORE_CAP, 512 << 20),
    );
    let imported = share(&host, &text, 2, 3, long);
    let (ids, segments) = regions_for(&mut host, &text, size);
    write_segments(&mut host, &text, &segments, &image);
    let started = Instant::now();
    let enqueued = loop {
        match host
            .adapter
            .enqueue_import_prefix(&transfer(imported, 0, size), &segments, 901)
        {
            Ok(()) => break true,
            Err(refusal) if refusal.status() == Status::BUSY => {
                assert!(
                    started.elapsed() < Duration::from_secs(30),
                    "the import still waits: {refusal:?}"
                );
                std::thread::sleep(Duration::from_millis(20));
            }
            Err(refusal) => panic!("an image the store holds was refused: {refusal:?}"),
        }
    };
    assert!(enqueued);
    let (state, ..) = wait_move(&mut host, &text, 901, size, None);
    assert_eq!(state.state, TRANSFER_DONE, "{state:?}");
    let answer = host
        .adapter
        .collect_transfer(&host.seat(&text, 0), 901)
        .expect("the import collected");
    assert_eq!((answer.landed, answer.positions), (1, long));
    let (_, (leading, _, blocks), _) = tier(&text, 2)[0];
    eprintln!(
        "never fits: beside a store that holds it, {leading} of {blocks} blocks in the store"
    );
    assert!(leading > 0, "the image's lead is in the store");
    unregister(&mut host, &text, &ids);
    drop(host);
    executor::reset();
}

pub(super) mod gemma4_roads;
