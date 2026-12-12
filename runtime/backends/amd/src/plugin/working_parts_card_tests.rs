// =============================================================================
// File: working_parts_card_tests.rs
// Description: The memory contract's C6 on the card: the 27B MXFP4 file loaded at the server's defaults under the one byte budget (128 ids, the whole 262,144-position window, the FP8 plan `tenta serve` sends), on one card and on the tensor pair; the working set's parts the placement words answer before the load held to what each card's ledger reads after it, within a granule; and the start of `tenta serve`'s cell (the drafter attached, a host store's KV ring), each card's fall held to the parts the host names.
// Example: cargo test --release -p tenta-backend-amd --lib plugin::working_parts_card_tests -- --ignored --nocapture --test-threads=1
// =============================================================================

//! **The parts are the allocations** (ABI 51, `evidence/TF-P02-104/memory-contract-every-backend-20261116.md`
//! C6): `plan_working_set_bytes` answers the working set's bytes, its charge and its parts (code and
//! tables, the pass's scratch) before anything is loaded; the load is then made with that plan and
//! workspace, and each card's ledger reads what the engine really cut. On a pair each rank's answer is
//! its group's (`working_set_in_mode` at the group's size, what group 25 answers) beside its exchange
//! (`exchange_device_bytes`, group 25's `exchange_bytes`). The plan priced a pass's 256 step rows where
//! the cut cut the ids' 128 (434,941,952 bytes a card) and 256 MiB of exchange where a rank holds
//! 189,399,040, until 2026-11-16.

use super::async_card_tests::try_load_qwen_spanning;
use super::executor;
use super::vision_card_tests::{Host, path};
use tenta_core_types::encoding_code::{PLAN_FP8_E4M3, PLAN_MXFP4};
use tenta_device::plugin::hosting::{BackendAdapter, TrustedModelTransport};
use tenta_device::plugin::repr::{PrecisionRoleRepr, WorkspacePolicyRepr, precision_role as role};

/// The server's id bound (`tenta serve capacity=dynamic pool=one-budget id_bound=128`).
const IDS: u32 = 128;
/// The served window at the server's defaults (the file's context).
const WINDOW: u64 = 262_144;
/// The FP8 prompt mode's pass.
const CHUNK: u64 = crate::kernels::precision::FP8_PROMPT_PASS as u64;
/// The one byte budget's `P` of the load (any figure: nothing of it is mapped at the seal).
const BUDGET: u64 = 2 << 30;

/// **The plan `tenta serve` sends the 27B MXFP4 file at its defaults** (its start line): E4M3 prompt
/// activations, attention and cache, and the one byte budget (`pool-accounting` 1).
fn served_plan() -> Vec<PrecisionRoleRepr> {
    let preferred =
        |id, code| PrecisionRoleRepr::request(id, PrecisionRoleRepr::PREFERRED, code, [0; 4]);
    vec![
        preferred(role::PROMPT_ACTIVATION, PLAN_FP8_E4M3),
        preferred(role::ATTENTION_QK, PLAN_FP8_E4M3),
        preferred(role::ATTENTION_PV, PLAN_FP8_E4M3),
        preferred(role::KV_CACHE_KEY, PLAN_FP8_E4M3),
        preferred(role::KV_CACHE_VALUE, PLAN_FP8_E4M3),
        PrecisionRoleRepr::request(
            role::POOL_ACCOUNTING,
            PrecisionRoleRepr::REQUIRED,
            PrecisionRoleRepr::NATIVE,
            [1, 0, 0, 0],
        ),
    ]
}

/// What this process holds on `card` outside any model, as the ledger's working set counts it.
fn held_outside(card: &crate::submit::NativeContext) -> u64 {
    card.resident().on_the_card() - card.retention_report().parked_on_the_card()
}

fn parts_are_the_allocations(pair: bool) {
    let granule = crate::kernels::chunk::CHARGE.granule();
    let qwen = path(
        "TENTA_QWEN38_MXFP4",
        tenta_test_models::path("bench/qwen38-27b-mxfp4-w4a4.gguf"),
    );
    let _lock = executor::plugin_lock();
    executor::reset();
    let mut host = if pair {
        Host::open_pair()
    } else {
        Host::open()
    };
    let plan = served_plan();
    host.plan = Some(plan.clone());
    host.pool = Some((WorkspacePolicyRepr::POOL_ONE_BUDGET, BUDGET));
    let mut original = tenta_serving::model::ModelAdmissionBody::prepare();
    assert!(tenta_serving::model::AdmittedModel::admit(
        &mut original,
        &qwen
    ));
    let snapshot = original
        .model()
        .expect("the admitted model")
        .snapshot()
        .expect("a snapshot");
    let shape = super::tests::snapshot_repr(&snapshot).shape;
    // **the answer before the load**: the placement word on one card; a rank's, its group's
    let answer = host
        .adapter
        .plan_working_set(
            host.device,
            &shape,
            None,
            None,
            u64::from(IDS),
            WINDOW,
            &plan,
        )
        .expect("the working set under the plan");
    assert_eq!(answer.admit(), Ok(()));
    assert_eq!(
        answer.attributed_bytes(),
        answer.budgeted,
        "the parts are the charge"
    );
    let model_shape = super::placement::shape_of(&shape).expect("the shape");
    let (planned, _) =
        super::precision::resolve_plan(&plan, Some(&model_shape)).expect("the plan resolves");
    let precision = crate::kernels::precision::ModelPrecision::resolve(planned).expect("resolved");
    let cards: Vec<crate::submit::NativeContext> = if pair {
        vec![
            crate::submit::NativeContext::open(crate::discovery::Device::First).expect("card 0"),
            crate::submit::NativeContext::open(crate::discovery::Device::Second).expect("card 1"),
        ]
    } else {
        vec![crate::submit::NativeContext::open(crate::discovery::Device::First).expect("card 0")]
    };
    let rank = pair.then(|| {
        let card = &cards[0];
        super::placement::working_set_in_mode(
            tenta_cache::one_budget::PoolMode::OneBudget,
            &shape,
            u64::from(IDS),
            WINDOW,
            &precision,
            card.profile().cwsr_size,
            card.memory_totals().device_total,
            Some((2, None)),
        )
        .expect("a rank's working set")
    });
    let exchange = if pair {
        crate::kernels::schedule::exchange_device_bytes(
            precision.pass,
            model_shape.hidden,
            model_shape.vocabulary,
            2,
            granule,
            true,
        )
    } else {
        0
    };
    // what an earlier load of this process left parked is retired first, so nothing it gives back
    // moves the figures read across this load
    for card in &cards {
        let _ = card.retention().retire_parked();
    }
    let before: Vec<u64> = cards.iter().map(held_outside).collect();
    // **what each class of each card's ledger held before the load** (ADR-0069 step 2a)
    let classes_before: Vec<crate::memory::retention::ClassBacked> = cards
        .iter()
        .map(crate::submit::NativeContext::class_backed)
        .collect();
    let backed_before: Vec<u64> = cards
        .iter()
        .map(|card| card.device_ledger().backed())
        .collect();
    let on_card_before: Vec<u64> = cards
        .iter()
        .map(|card| card.resident().on_the_card())
        .collect();
    let text = match try_load_qwen_spanning(&mut host, &qwen, IDS, WINDOW, pair, CHUNK) {
        Ok((text, ..)) => text,
        Err((refusal, detail)) => panic!("sealed: {refusal:?}: {detail}"),
    };
    let seat = host.seat(&text, 0);
    let expected = rank.unwrap_or(answer);
    for (stage, held_before) in before.iter().enumerate() {
        let ledger = if pair {
            host.adapter
                .get_stage_ledger(&seat, stage as u32)
                .expect("the rank's ledger")
        } else {
            host.adapter
                .get_placement_ledger(&seat)
                .expect("the ledger")
        };
        let working = ledger.working - held_before - ledger.parked_card;
        println!(
            "c6 card={stage} pair={pair} ledger_working={working} answered_bytes={} budgeted={} \
             code={} pass_scratch={} exchange={exchange} allocations={} cache={} weights={} \
             unaccounted={} (one-card answer: bytes={} budgeted={})",
            expected.bytes,
            expected.budgeted,
            expected.code_bytes,
            expected.pass_scratch_bytes,
            expected.allocations,
            ledger.cache,
            ledger.weights_on_card,
            ledger.unaccounted,
            answer.bytes,
            answer.budgeted
        );
        // the working set and the exchange the card holds are the answer's, within a granule
        let priced = expected.bytes + exchange;
        assert!(
            priced.abs_diff(working) < granule,
            "card {stage}: priced {priced} (working {} exchange {exchange}), the ledger reads {working}",
            expected.bytes
        );
        // the charge is the ledger's bytes, each allocation rounded to the granule, and no more
        assert!(expected.budgeted + exchange + granule >= working);
        assert!(
            expected.budgeted + exchange - working < (expected.allocations + 5) * granule,
            "card {stage}: the charge passes the bytes by more than the rounding"
        );
        // **what moved of each class of the card's one ledger** (ADR-0069 step 2a): the weights
        // class is the arena's card piece, granule-charged; the fixed class is the working set and
        // what the load left parked, each allocation granule-charged; the memory API's class holds no
        // card byte; the pool's account is the rest of what the ledger holds; and every byte the
        // card took is on the ledger exactly once
        let card = &cards[stage];
        let now = card.class_backed();
        let was = classes_before[stage];
        let (weights_class, fixed_class, ordinary_class) = (
            now.weights - was.weights,
            now.fixed - was.fixed,
            now.ordinary - was.ordinary,
        );
        let ledger_moved = card.device_ledger().backed() - backed_before[stage];
        let pool_moved = ledger_moved - weights_class - fixed_class - ordinary_class;
        let on_card_moved = card.resident().on_the_card() - on_card_before[stage];
        println!(
            "c6-classes card={stage} pair={pair} weights_class={weights_class} \
             fixed_class={fixed_class} ordinary_class={ordinary_class} pool={pool_moved} \
             ledger_backed={ledger_moved} on_card={on_card_moved} parked_card={} \
             weights_on_card={} cache_on_card={} working={working} budgeted={} card_says={}",
            ledger.parked_card,
            ledger.weights_on_card,
            ledger.cache_on_card,
            expected.budgeted + exchange,
            ledger.card_says
        );
        assert!(
            weights_class >= ledger.weights_on_card
                && weights_class - ledger.weights_on_card < granule,
            "card {stage}: the weights class {weights_class} is not the arena's card piece {}",
            ledger.weights_on_card
        );
        assert_eq!(
            ordinary_class, 0,
            "card {stage}: the memory API holds no card byte"
        );
        assert!(
            fixed_class + granule > working + ledger.parked_card
                && fixed_class
                    < working + ledger.parked_card + (expected.allocations + 5) * granule,
            "card {stage}: the fixed class {fixed_class} is not the working set {working} and the \
             parked {} at the granule",
            ledger.parked_card
        );
        assert!(
            pool_moved >= ledger.cache_on_card && pool_moved - ledger.cache_on_card < granule,
            "card {stage}: the pool's account {pool_moved} is not the pool's card bytes {}",
            ledger.cache_on_card
        );
        assert!(
            ledger_moved >= on_card_moved,
            "card {stage}: the ledger holds {ledger_moved} of the {on_card_moved} the card took"
        );
    }
    executor::reset();
}

/// **One card at the server's defaults: the parts answered are the bytes the card holds.**
///
/// **Mutation.** Price the step buffers at a pass's rows under one budget (434,941,952 bytes more),
/// or drop the zero seed from the cut or the price: the answer passes the ledger by more than a
/// granule, or falls under it.
#[test]
#[ignore = "opens /dev/kfd and needs the 27B MXFP4 W4A4 file (TENTA_QWEN38_MXFP4, default <test models>/bench/qwen38-27b-mxfp4-w4a4.gguf); card 0 under its lock"]
fn the_working_set_parts_are_what_one_card_allocates() {
    parts_are_the_allocations(false);
}

/// **The pair at the server's defaults: each rank's answer and exchange are the bytes its card
/// holds.**
///
/// **Mutation.** Answer the pair's 256 MiB exchange figure, or leave the split head's logits rows
/// out of it: a card's ledger passes the price, or the price passes it by more than a granule.
#[test]
#[ignore = "opens /dev/kfd on both cards and needs the 27B MXFP4 W4A4 file (TENTA_QWEN38_MXFP4); both cards under their locks"]
fn the_working_set_parts_are_what_each_rank_of_the_pair_allocates() {
    parts_are_the_allocations(true);
}

/// The host key/value store the start cell's plan grants (role 19): any store opens the cut's KV ring,
/// whose banks are records of `P` and whose copy queue is the card's.
const STORE: u64 = 1 << 30;

/// **The plan `tenta serve` sends at the start cell's defaults**: [`served_plan`] and the two roles the
/// server writes beside it there, the model's lossy decode head (the W4A4 export's declared `auto`,
/// whose verify passes the drafter's attach builds an MXFP4 copy of the head for) and a host
/// key/value store.
fn start_plan() -> Vec<PrecisionRoleRepr> {
    let mut plan = served_plan();
    plan.push(PrecisionRoleRepr::request(
        role::VOCABULARY_HEAD,
        PrecisionRoleRepr::PREFERRED,
        PLAN_MXFP4,
        [0; 4],
    ));
    plan.push(PrecisionRoleRepr::request(
        role::KV_HOST_STORE,
        PrecisionRoleRepr::REQUIRED,
        PrecisionRoleRepr::NATIVE,
        [STORE, 0, 0, 0],
    ));
    // a plan's rows in role order, as the host writes them
    plan.sort_by_key(|row| row.role);
    plan
}

/// **A card's free memory once the driver's figure has settled**: read every 50 ms until ten reads in a
/// row agree (half a second), at most 30 seconds. The driver counts freed pages some hundreds of
/// milliseconds after the free returns.
fn settled_free(card: &crate::submit::NativeContext) -> u64 {
    let read = || super::placement::device_free(card).expect("the card's free memory");
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
    let (mut last, mut agreeing) = (read(), 0);
    while agreeing < 10 {
        assert!(
            std::time::Instant::now() < deadline,
            "the card's free memory did not settle in 30 seconds (last {last})"
        );
        std::thread::sleep(std::time::Duration::from_millis(50));
        let now = read();
        agreeing = if now == last { agreeing + 1 } else { 0 };
        last = now;
    }
    last
}

/// **What each card's free memory fell by across `tenta serve`'s start, against the parts the host
/// names** (the memory contract's C6 as the server's `vram_parts` line reads it, 2026-11-21): the
/// target loaded at the start cell's plan beside a host store, then the published DSpine drafter made
/// as the drafter load makes it and attached (one card lends it its rows and builds the head's copy; the
/// pair splits it over both cards, every card its share and its copy of its share of the head). The
/// fall is the card's own figure ([`super::placement::device_free`], what the host's `held` falls by);
/// the parts are what the host sums for the card: the weights uploaded, the working set's charge and
/// the exchange, the drafter's charge as the host plans it, and the pool's mapped bytes read at the same
/// instant. The fall may pass them only by the weight arena's own rounding to a granule.
fn start_parts_are_the_fall(pair: bool) {
    use crate::plugin::capability;
    let granule = crate::kernels::chunk::CHARGE.granule();
    let qwen = path(
        "TENTA_QWEN38_MXFP4",
        tenta_test_models::path("bench/qwen38-27b-mxfp4-w4a4.gguf"),
    );
    let dspine = path(
        "TENTA_DSPINE_DIR",
        tenta_test_models::path("drafter-cache/tencent-qwen3.8-27b-dspine-b16"),
    );
    let _lock = executor::plugin_lock();
    executor::reset();
    let mut host = if pair {
        Host::open_pair()
    } else {
        Host::open()
    };
    let plan = start_plan();
    host.plan = Some(plan.clone());
    host.pool = Some((WorkspacePolicyRepr::POOL_ONE_BUDGET, BUDGET));
    let mut original = tenta_serving::model::ModelAdmissionBody::prepare();
    assert!(tenta_serving::model::AdmittedModel::admit(
        &mut original,
        &qwen
    ));
    let snapshot = original
        .model()
        .expect("the admitted model")
        .snapshot()
        .expect("a snapshot");
    let shape = super::tests::snapshot_repr(&snapshot).shape;
    let answer = host
        .adapter
        .plan_working_set(
            host.device,
            &shape,
            None,
            None,
            u64::from(IDS),
            WINDOW,
            &plan,
        )
        .expect("the working set under the plan");
    let model_shape = super::placement::shape_of(&shape).expect("the shape");
    let (planned, _) =
        super::precision::resolve_plan(&plan, Some(&model_shape)).expect("the plan resolves");
    let precision = crate::kernels::precision::ModelPrecision::resolve(planned).expect("resolved");
    let cards: Vec<crate::submit::NativeContext> = if pair {
        vec![
            crate::submit::NativeContext::open(crate::discovery::Device::First).expect("card 0"),
            crate::submit::NativeContext::open(crate::discovery::Device::Second).expect("card 1"),
        ]
    } else {
        vec![crate::submit::NativeContext::open(crate::discovery::Device::First).expect("card 0")]
    };
    // the working set the host charges a card: the one card's answer, or a rank's (group 25's) beside
    // the group's exchange
    let (working, exchange) = if pair {
        let card = &cards[0];
        (
            super::placement::working_set_in_mode(
                tenta_cache::one_budget::PoolMode::OneBudget,
                &shape,
                u64::from(IDS),
                WINDOW,
                &precision,
                card.profile().cwsr_size,
                card.memory_totals().device_total,
                Some((2, None)),
            )
            .expect("a rank's working set")
            .budgeted,
            crate::kernels::schedule::exchange_device_bytes(
                precision.pass,
                model_shape.hidden,
                model_shape.vocabulary,
                2,
                granule,
                true,
            ),
        )
    } else {
        (answer.budgeted, 0)
    };
    // what an earlier test of this process left parked is retired, and the card's figure read once it has
    // settled: the driver counts a retired unit's pages free some hundreds of milliseconds after the
    // retirement returns (20.3 GB free right after the pair test's 191 units were retired, 33.9 GB a quarter
    // of a second later), so a figure read at once moved by them across the load. The figure after the
    // load is read settled too, with nothing retired first: what the load left parked stays in its fall.
    let before: Vec<u64> = cards
        .iter()
        .map(|card| {
            let _ = card.retention().retire_parked();
            settled_free(card)
        })
        .collect();
    let text = match try_load_qwen_spanning(&mut host, &qwen, IDS, WINDOW, pair, CHUNK) {
        Ok((text, ..)) => text,
        Err((refusal, detail)) => panic!("sealed: {refusal:?}: {detail}"),
    };
    let seat = host.seat(&text, 0);
    let ledger = |host: &mut Host, stage: usize| {
        if pair {
            host.adapter
                .get_stage_ledger(&seat, stage as u32)
                .expect("the rank's ledger")
        } else {
            host.adapter
                .get_placement_ledger(&seat)
                .expect("the ledger")
        }
    };
    // the weights the host names: the target's arena on each card, before the drafter's image joins it
    let weights: Vec<u64> = (0..cards.len())
        .map(|stage| ledger(&mut host, stage).weights_on_card)
        .collect();
    // **the drafter as the drafter load makes it, attached**: the attach lends it the one card's rows,
    // or splits it over the pair
    let (drafter, drafter_shape) =
        executor::load_dspine_for_a_test(&seat, &dspine, IDS as usize).expect("the drafter");
    executor::backend()
        .attach_drafter(&seat, &drafter)
        .expect("the drafter attached");
    for card in &cards {
        let _ = card.retention().retire_parked();
    }
    // **the drafter's charge a card, as the host plans it** (`DrafterPlan::held_on`): its fixed part
    // under the one byte budget (one card), or the rank's share of the split (the pair), and the copy
    // of the card's share of the head the lossy decode head's attach builds on every card
    let copy = capability::lossy_head_copy_device_bytes(
        model_shape.vocabulary as u64,
        model_shape.hidden as u64,
        cards.len() as u64,
    );
    let drafter_charges: Vec<u64> = if pair {
        capability::dspine_split_one_budget_bytes(&drafter_shape, IDS as usize, CHUNK as usize, 2)
            .expect("the split's charges")
            .0
            .iter()
            .map(|share| share + copy)
            .collect()
    } else {
        vec![
            capability::dspine_drafter_one_budget_bytes(
                &drafter_shape,
                IDS as usize,
                CHUNK as usize,
            )
            .expect("the drafter's fixed part")
            .0 + copy,
        ]
    };
    let mut gaps = Vec::with_capacity(cards.len());
    for (stage, card) in cards.iter().enumerate() {
        let now = ledger(&mut host, stage);
        let fall = before[stage] - settled_free(card);
        let named =
            weights[stage] + working + exchange + drafter_charges[stage] + now.cache_on_card;
        assert_eq!(
            now.parked_card, 0,
            "card {stage}: nothing is left parked after the start's retirement"
        );
        let gap = i128::from(fall) - i128::from(named);
        println!(
            "c6-start card={stage} pair={pair} fall={fall} weights={} working={working} \
             exchange={exchange} drafter={} pool={} parked_card={} named={named} gap={gap} \
             granule={granule}",
            weights[stage], drafter_charges[stage], now.cache_on_card, now.parked_card
        );
        gaps.push((fall, named, gap));
    }
    // every card printed before any is held to its parts
    for (stage, (fall, named, gap)) in gaps.into_iter().enumerate() {
        assert!(
            (0..i128::from(granule)).contains(&gap),
            "card {stage}: the card fell {fall} bytes across the start, the parts name {named} \
             (gap {gap}): a holding no part names, or a part the card does not hold"
        );
    }
    executor::reset();
}

/// **One card, `tenta serve`'s start: what the card fell by is what its parts name.**
///
/// **Mutation.** Leave the drafter's ring seed out of its price, or cut the KV ring's copy queue's two
/// placeholder areas on the card again: the card falls two or four mebibytes past its parts. Read the
/// card's free memory at once instead of settled (`settled_free`): run after the pair's test, the card
/// falls 13.6 GB short of its parts.
#[test]
#[ignore = "opens /dev/kfd and needs the 27B MXFP4 W4A4 file (TENTA_QWEN38_MXFP4) and the published DSpine drafter (TENTA_DSPINE_DIR); card 0 under its lock"]
fn the_start_parts_are_what_one_card_falls_by() {
    start_parts_are_the_fall(false);
}

/// **The pair, `tenta serve`'s start: what each card fell by is what its parts name**, the drafter split
/// over both.
///
/// **Mutation.** As one card's, on every card.
#[test]
#[ignore = "opens /dev/kfd on both cards and needs the 27B MXFP4 W4A4 file (TENTA_QWEN38_MXFP4) and the published DSpine drafter (TENTA_DSPINE_DIR); both cards under their locks"]
fn the_start_parts_are_what_each_card_of_the_pair_falls_by() {
    start_parts_are_the_fall(true);
}

/// The one byte budget's `P` of the span test's loads, and its ids and window.
const SPAN_BUDGET: u64 = 8 << 30;
/// 64 ids of 32,768 positions are 2^17 blocks of windows, past what `P` backs over a stage's layers,
/// so the range is `P`'s and not the id bound's (and a fit would cut each card its own).
const SPAN_IDS: u32 = 64;
const SPAN_WINDOW: u64 = 32_768;
/// Where the span by layers puts its second card (the server's `span road=layers ends 36,64`).
const SPAN_END: u32 = 36;

/// The 27B MXFP4 loaded under the one byte budget (`POOL_ONE_BUDGET`), on one card or spanned by
/// layers over the pair; a 2,048-token prompt on seat 1 and 64 greedy steps, every row answered,
/// and each card's ledger printed (and, spanned, each stage's held to the budget).
fn span_rows(spanned: bool) -> Vec<Vec<f32>> {
    use super::vision_card_tests::argmax;
    let qwen = path(
        "TENTA_QWEN38_MXFP4",
        tenta_test_models::path("bench/qwen38-27b-mxfp4-w4a4.gguf"),
    );
    let _lock = executor::plugin_lock();
    executor::reset();
    let mut host = if spanned {
        Host::open_pair()
    } else {
        Host::open()
    };
    host.plan = Some(served_plan());
    host.pool = Some((WorkspacePolicyRepr::POOL_ONE_BUDGET, SPAN_BUDGET));
    host.layers_span = spanned.then_some(SPAN_END);
    let (text, vocabulary, prompts) =
        match try_load_qwen_spanning(&mut host, &qwen, SPAN_IDS, SPAN_WINDOW, false, CHUNK) {
            Ok(loaded) => loaded,
            Err((refusal, detail)) => panic!("sealed: {refusal:?}: {detail}"),
        };
    // **every card's pool is the range `P` backs over the most attention layers a card caches**
    let pools = executor::pool_ranges_for_a_test(text.model.0.raw);
    let counts: Vec<usize> = pools.iter().map(|pool| pool.1).collect();
    let most = crate::kernels::schedule::span_range_layers(&counts);
    for (card, (blocks, layers, key, value, whole)) in pools.iter().enumerate() {
        let expected = crate::kernels::schedule::ScheduleEngine::budget_range_for_a_test(
            SPAN_BUDGET,
            most,
            [*key as u64, *value as u64],
            (*whole).min(tenta_cache::BlockTable::MOST_ADDRESSABLE_BLOCKS),
        );
        println!(
            "span={spanned} card={card} pool_blocks={blocks} layers={layers} range={expected} \
             whole={whole}"
        );
        if spanned {
            assert_eq!(*blocks, expected, "card {card} cut the span's one range");
            assert!(
                expected < *whole,
                "the range is P's, below the id bound's windows"
            );
        }
    }
    let prompt: Vec<u32> = prompts
        .iter()
        .flatten()
        .copied()
        .cycle()
        .take(2_048)
        .collect();
    host.fresh_seat(&text, 1, 2_048 + 64 + 16);
    let mut rows = vec![
        host.prompt(&text, 1, &prompt, CHUNK as usize, vocabulary)
            .expect("the prompt"),
    ];
    for position in (2_048_u64..).take(64) {
        let token = argmax(rows.last().expect("a row"));
        rows.push(
            host.step(&text, 1, token, position, vocabulary)
                .expect("a step"),
        );
    }
    // each card's cache, read once the prompt and the steps mapped it, within `P`
    let seat = host.seat(&text, 0);
    for stage in 0..if spanned { 2 } else { 1 } {
        let ledger = if spanned {
            host.adapter
                .get_stage_ledger(&seat, stage)
                .expect("the stage's ledger")
        } else {
            host.adapter
                .get_placement_ledger(&seat)
                .expect("the ledger")
        };
        println!(
            "span={spanned} stage={stage} weights_on_card={} cache={} cache_on_card={} working={} \
             on_card_total={} card_says={}",
            ledger.weights_on_card,
            ledger.cache,
            ledger.cache_on_card,
            ledger.working,
            ledger.on_card_total,
            ledger.card_says
        );
        assert!(
            ledger.cache_on_card <= SPAN_BUDGET,
            "stage {stage} holds {} bytes of cache, past the budget",
            ledger.cache_on_card
        );
    }
    drop(host);
    executor::reset();
    rows
}

/// **A span by layers of the 27B under the one byte budget seals and steps one card's rows** (the span
/// under one budget, 2026-11-17): the two stages cut one table from the host's one `P` (the seal's
/// `one_pool` held), each stage's cache within `P`, and the prompt's row and 64 greedy steps are the
/// one-card load's bit for bit.
///
/// **Mutation.** Price each stage's range over its own attention layers: the stages cut different
/// tables and the seal refuses the span.
#[test]
#[ignore = "opens /dev/kfd on both cards and needs the 27B MXFP4 W4A4 file (TENTA_QWEN38_MXFP4); both cards under their locks"]
fn a_span_by_layers_under_one_budget_seals_and_steps_one_cards_rows() {
    let one = span_rows(false);
    let span = span_rows(true);
    assert_eq!(one.len(), span.len());
    let equal = |a: &[f32], b: &[f32]| a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits());
    let differing: Vec<usize> = (0..one.len())
        .filter(|&row| !equal(&one[row], &span[row]))
        .collect();
    println!("span: rows differing from one card's: {differing:?}");
    assert!(differing.is_empty(), "the span steps one card's rows");
}

/// **How a dense card test loads Bielik 7B**: the card's fitted pool, or the one byte budget on one
/// card or spanned by layers over the pair at layer [`DENSE_SPAN_AT`].
#[derive(Clone, Copy, Debug)]
enum DenseLoad {
    Fitted,
    OneBudget,
    SpanOneBudget,
}

/// The one byte budget's `P` the dense card tests name: under it one card's range (`P` over its 40
/// layers, each arena with its slack and granule) and the span's (`P` over the larger stage's 24)
/// are both below the eight seats' whole windows (4,096 blocks), so `P` and not the windows cuts
/// them.
const DENSE_BUDGET: u64 = 2 << 30;
const DENSE_SEATS: u32 = 8;
const DENSE_WINDOW: u64 = 8_192;
/// The dense engine's prompt pass (`prompt-pass=native:256` on the server's start line).
const DENSE_PASS: u64 = 256;
/// Bielik 7B's layers, and the first layer the span's second card holds.
const DENSE_LAYERS: usize = 40;
const DENSE_SPAN_AT: usize = 16;

/// The range the host's `P` backs over `layers` of Bielik 7B (8 key heads of 128 a card).
fn dense_range(layers: usize) -> usize {
    crate::kernels::chunk::dense_budget_blocks(
        DENSE_BUDGET,
        layers,
        (DENSE_SEATS as usize, DENSE_WINDOW as usize),
        crate::kernels::chunk::DenseHeads::WHOLE.kv_elements(),
        crate::kernels::catalogue::CacheStreams::HALF,
    )
    .expect("a range")
}

/// Bielik 7B (the dense engine) loaded as `load` asks; a 2,048-token prompt on seat 1 and 64 greedy
/// steps, every row answered. The cards' pool blocks are printed and held to the load's range.
fn dense_rows(load: DenseLoad) -> Vec<Vec<f32>> {
    use super::vision_card_tests::argmax;
    let dense = path(
        "TENTA_DENSE",
        tenta_test_models::path("bench/bielik-7b-Q4_K_M.gguf"),
    );
    let _lock = executor::plugin_lock();
    executor::reset();
    let spanned = matches!(load, DenseLoad::SpanOneBudget);
    let mut host = if spanned {
        Host::open_pair()
    } else {
        Host::open()
    };
    if matches!(load, DenseLoad::Fitted) {
        host.pool = Some((WorkspacePolicyRepr::POOL_FIT_DEVICE, 0));
    } else {
        host.plan = Some(vec![PrecisionRoleRepr::request(
            role::POOL_ACCOUNTING,
            PrecisionRoleRepr::REQUIRED,
            PrecisionRoleRepr::NATIVE,
            [1, 0, 0, 0],
        )]);
        host.pool = Some((WorkspacePolicyRepr::POOL_ONE_BUDGET, DENSE_BUDGET));
    }
    host.layers_span = spanned.then_some(DENSE_SPAN_AT as u32);
    let (text, vocabulary, prompts) = match try_load_qwen_spanning(
        &mut host,
        &dense,
        DENSE_SEATS,
        DENSE_WINDOW,
        false,
        DENSE_PASS,
    ) {
        Ok(loaded) => loaded,
        Err((refusal, detail)) => panic!("{load:?} sealed: {refusal:?}: {detail}"),
    };
    let pools = executor::dense_pools_for_a_test(text.model.0.raw);
    println!("dense {load:?} pool blocks by card: {pools:?}");
    match load {
        DenseLoad::Fitted => assert!(
            pools.len() == 1 && pools[0] > dense_range(DENSE_LAYERS),
            "the fitted pool is the card's, past P's range"
        ),
        DenseLoad::OneBudget => {
            assert_eq!(pools, vec![dense_range(DENSE_LAYERS)], "P over every layer")
        }
        DenseLoad::SpanOneBudget => assert_eq!(
            pools,
            vec![dense_range(DENSE_SPAN_AT.max(DENSE_LAYERS - DENSE_SPAN_AT)); 2],
            "the stages cut one table, P over a stage's layers"
        ),
    }
    // **every card's pool is charged within `P`** (review M1): the ledger's cache bytes of each
    if !matches!(load, DenseLoad::Fitted) {
        let seat = host.seat(&text, 0);
        for card in 0..pools.len() {
            let ledger = if spanned {
                host.adapter.get_stage_ledger(&seat, card as u32)
            } else {
                host.adapter.get_placement_ledger(&seat)
            }
            .expect("the ledger");
            println!(
                "dense {load:?} card={card} cache={} p={DENSE_BUDGET}",
                ledger.cache
            );
            assert!(
                ledger.cache <= DENSE_BUDGET,
                "card {card}: the pool within P"
            );
        }
    }
    let prompt: Vec<u32> = prompts
        .iter()
        .flatten()
        .copied()
        .cycle()
        .take(2_048)
        .collect();
    host.fresh_seat(&text, 1, 2_048 + 64 + 16);
    let mut rows = vec![
        host.prompt(&text, 1, &prompt, 2_048, vocabulary)
            .expect("the prompt"),
    ];
    for position in (2_048_u64..).take(64) {
        let token = argmax(rows.last().expect("a row"));
        rows.push(
            host.step(&text, 1, token, position, vocabulary)
                .expect("a step"),
        );
    }
    drop(host);
    executor::reset();
    rows
}

/// **The dense engine under the one byte budget cuts its pool from `P` and steps the fitted pool's
/// rows** (Bielik 7B): on one card the pool is the range `P` backs over every layer, not the card's
/// fit; spanned by layers over the pair both stages cut the one range `P` backs over a stage's
/// layers; the prompt's row and 64 greedy steps of both are the fitted one-card load's bit for bit.
///
/// **Mutation.** Leave one card's pool at the card's fit, or give each stage its own: the pool
/// assertions fail (or the span's seal refuses its different tables).
#[test]
#[ignore = "opens /dev/kfd on both cards and needs bielik-7b-Q4_K_M.gguf (TENTA_DENSE); both cards under their locks"]
fn the_dense_engine_under_one_budget_cuts_p_and_steps_the_fitted_rows() {
    let fitted = dense_rows(DenseLoad::Fitted);
    let equal = |a: &[f32], b: &[f32]| a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits());
    for load in [DenseLoad::OneBudget, DenseLoad::SpanOneBudget] {
        let rows = dense_rows(load);
        let differing: Vec<usize> = (0..fitted.len())
            .filter(|&row| !equal(&fitted[row], &rows[row]))
            .collect();
        println!("dense {load:?}: rows differing from the fitted pool's: {differing:?}");
        assert!(
            differing.is_empty(),
            "{load:?} steps the fitted pool's rows"
        );
    }
}

/// **Each stage of a span by layers holds the working set `plan_stage_working_set` answers for it**
/// (ABI 56): `file` over the pair, its second card from layer `end`, `seats` ids of `window` under
/// `plan` and `pool`; the stages' answers asked before the load, each stage's ledger read after it,
/// its working set within a granule of its answer's bytes and under its charge, the receiving
/// stage's peer seam in its `exchange_bytes` and the first stage's none. The model's one answer is
/// printed beside them.
fn stages_hold_their_answers(
    file: &std::path::Path,
    plan: &[PrecisionRoleRepr],
    pool: (u32, u64),
    (seats, window, chunk): (u32, u64, u64),
    end: u32,
) {
    let granule = crate::kernels::chunk::CHARGE.granule();
    let _lock = executor::plugin_lock();
    executor::reset();
    let mut host = Host::open_pair();
    host.pool = Some(pool);
    host.plan = Some(plan.to_vec());
    host.layers_span = Some(end);
    let mut original = tenta_serving::model::ModelAdmissionBody::prepare();
    assert!(tenta_serving::model::AdmittedModel::admit(
        &mut original,
        file
    ));
    let snapshot = original
        .model()
        .expect("the admitted model")
        .snapshot()
        .expect("a snapshot");
    let shape = super::tests::snapshot_repr(&snapshot).shape;
    let whole = host
        .adapter
        .plan_working_set(
            host.device,
            &shape,
            None,
            None,
            u64::from(seats),
            window,
            plan,
        )
        .expect("the model's working set");
    let peer = host.peer().expect("the pair");
    let layers = u32::try_from(shape.layers).expect("the layers");
    let answers = host
        .adapter
        .plan_stage_working_set(
            host.device,
            &shape,
            None,
            None,
            u64::from(seats),
            window,
            plan,
            &[
                tenta_device::plugin::repr::DeviceStageRepr::new(host.device, end),
                tenta_device::plugin::repr::DeviceStageRepr::new(peer, layers),
            ],
        )
        .expect("the stages' working sets");
    assert_eq!(answers.len(), 2);
    let cards = [
        crate::submit::NativeContext::open(crate::discovery::Device::First).expect("card 0"),
        crate::submit::NativeContext::open(crate::discovery::Device::Second).expect("card 1"),
    ];
    let before: Vec<u64> = cards.iter().map(held_outside).collect();
    let text = match try_load_qwen_spanning(&mut host, file, seats, window, false, chunk) {
        Ok((text, ..)) => text,
        Err((refusal, detail)) => panic!("sealed: {refusal:?}: {detail}"),
    };
    let seat = host.seat(&text, 0);
    for (stage, held_before) in before.iter().enumerate() {
        let ledger = host
            .adapter
            .get_stage_ledger(&seat, stage as u32)
            .expect("the stage's ledger");
        let working = ledger
            .working
            .saturating_sub(held_before + ledger.parked_card);
        let answer = answers[stage];
        println!(
            "stage working set file={} stage={stage} ledger_working={working} answered_bytes={} \
             budgeted={} code={} pass_scratch={} exchange={} host_held={} allocations={} (model: \
             bytes={} budgeted={} host_held={}) cache={} weights={} unaccounted={}",
            file.display(),
            answer.bytes,
            answer.budgeted,
            answer.code_bytes,
            answer.pass_scratch_bytes,
            answer.exchange_bytes,
            answer.host_held_bytes,
            answer.allocations,
            whole.bytes,
            whole.budgeted,
            whole.host_held_bytes,
            ledger.cache,
            ledger.weights_on_card,
            ledger.unaccounted,
        );
        assert_eq!(answer.admit(), Ok(()));
        assert!(
            answer.bytes.abs_diff(working) < granule,
            "stage {stage}: answered {} bytes, the ledger reads {working}",
            answer.bytes
        );
        assert!(
            answer.budgeted + granule >= working,
            "stage {stage}: the charge {} under the ledger's {working}",
            answer.budgeted
        );
        assert_eq!(
            answer.exchange_bytes > 0,
            stage > 0,
            "stage {stage}: the peer seam is the receiving stage's exchange"
        );
        // every stage's port holds one slot of the seam in host memory (review M1)
        assert!(
            answer.host_held_bytes > 0 && whole.host_held_bytes != answer.host_held_bytes,
            "stage {stage}: the port's host bytes, {}",
            answer.host_held_bytes
        );
    }
    drop(host);
    executor::reset();
}

/// **A dense span's count road: every stage holds its own answer** (Bielik 7B over the pair at layer
/// 20 of 40, the server's 74 seats of 32,768 and its declared pool of 344,576 positions, the start
/// line of `tenta serve --devices 0,1`): the runner charged on every stage's card, the receiving
/// stage's three 4 MiB seam slots in its exchange.
///
/// **Mutation.** Leave the seam out of the receiving stage's answer (the model-wide figure, as before
/// ABI 56), or the runner out of the count road's charge: stage 1's ledger passes its answer.
#[test]
#[ignore = "opens /dev/kfd on both cards and needs bielik-7b-Q4_K_M.gguf (TENTA_DENSE); both cards under their locks"]
fn a_dense_spans_count_road_stages_hold_their_answer() {
    let dense = path(
        "TENTA_DENSE",
        tenta_test_models::path("bench/bielik-7b-Q4_K_M.gguf"),
    );
    stages_hold_their_answers(
        &dense,
        &[PrecisionRoleRepr::request(
            role::PROMPT_PASS,
            PrecisionRoleRepr::PREFERRED,
            PrecisionRoleRepr::NATIVE,
            [DENSE_PASS, 0, 0, 0],
        )],
        (WorkspacePolicyRepr::POOL_POSITIONS, 344_576),
        (74, 32_768, DENSE_PASS),
        20,
    );
}

/// **A mixed span under the one byte budget: every stage holds its own answer** (the 27B MXFP4 over
/// the pair at layer 36, the served plan, 64 ids of 32,768): each stage's own recurrent layers'
/// buffers (stage zero 27 of 48, stage one 21), the receiving stage's 755 MB seam in its exchange.
///
/// **Mutation.** Price every stage at the model's recurrent layers, or leave the seam out: a stage's
/// ledger leaves its answer by more than a granule.
#[test]
#[ignore = "opens /dev/kfd on both cards and needs the 27B MXFP4 W4A4 file (TENTA_QWEN38_MXFP4); both cards under their locks"]
fn a_mixed_spans_stages_hold_their_answer_under_one_budget() {
    let qwen = path(
        "TENTA_QWEN38_MXFP4",
        tenta_test_models::path("bench/qwen38-27b-mxfp4-w4a4.gguf"),
    );
    stages_hold_their_answers(
        &qwen,
        &served_plan(),
        (WorkspacePolicyRepr::POOL_ONE_BUDGET, SPAN_BUDGET),
        (SPAN_IDS, SPAN_WINDOW, CHUNK),
        SPAN_END,
    );
}

/// **Two dense pools on one card share its one byte budget, each backing what its promises need**
/// (review H1 of 2026-11-17, and the several-models check of 2026-11-25): two Bielik 7B under the
/// same `P` on card 0 both seal, since a pool whole on its card backs nothing at its cut (the
/// ledger's `cache` of each is zero). The first's promise of a whole window maps its extents, a
/// grant of the card's account within `P`; the second's promise of a whole window then finds `P`
/// short and is answered so, while a prompt's promise is granted and its prompt and steps answer
/// the first's rows bit for bit. Once the first releases its seat its backed tail goes back to
/// the card (`trim_shared_tail`), and the second is promised the whole window.
///
/// **Mutation.** Back the whole pool at the cut (`back_the_whole_pool` for a model whole on its
/// card): the second load is refused, `one_budget refused`. Leave the dense engine out of
/// `trim_shared_tails`: the first's `cache` stays after its release.
#[test]
#[ignore = "opens /dev/kfd and needs bielik-7b-Q4_K_M.gguf (TENTA_DENSE); card 0 under its lock"]
fn two_dense_pools_on_one_card_share_its_one_budget() {
    use super::vision_card_tests::argmax;
    let dense = path(
        "TENTA_DENSE",
        tenta_test_models::path("bench/bielik-7b-Q4_K_M.gguf"),
    );
    let _lock = executor::plugin_lock();
    executor::reset();
    let mut host = Host::open();
    host.plan = Some(vec![PrecisionRoleRepr::request(
        role::POOL_ACCOUNTING,
        PrecisionRoleRepr::REQUIRED,
        PrecisionRoleRepr::NATIVE,
        [1, 0, 0, 0],
    )]);
    host.pool = Some((WorkspacePolicyRepr::POOL_ONE_BUDGET, DENSE_BUDGET));
    let load = |host: &mut Host, which: &str| match try_load_qwen_spanning(
        host,
        &dense,
        DENSE_SEATS,
        DENSE_WINDOW,
        false,
        DENSE_PASS,
    ) {
        Ok(loaded) => loaded,
        Err((refusal, detail)) => panic!("the {which} sealed: {refusal:?}: {detail}"),
    };
    let (first, vocabulary, prompts) = load(&mut host, "first");
    let (second, ..) = load(&mut host, "second");
    let cache = |host: &mut Host, model: &super::vision_card_tests::Resident| {
        let seat = host.seat(model, 0);
        host.adapter
            .get_placement_ledger(&seat)
            .expect("the ledger")
            .cache
    };
    let promise = |host: &mut Host, model: &super::vision_card_tests::Resident, positions: u64| {
        let seat = host.seat(model, 0);
        host.adapter
            .reserve_seat(&seat, positions)
            .expect("an answer")
            .granted
            == 1
    };
    println!(
        "dense pair: at the cut cache first={} second={} p={DENSE_BUDGET}",
        cache(&mut host, &first),
        cache(&mut host, &second)
    );
    assert_eq!(
        (cache(&mut host, &first), cache(&mut host, &second)),
        (0, 0),
        "a pool whole on its card backs nothing at its cut"
    );
    assert!(
        promise(&mut host, &first, DENSE_WINDOW),
        "the first's whole window"
    );
    let held = cache(&mut host, &first);
    println!("dense pair: the first's window mapped cache={held}");
    assert!(held > 0 && held <= DENSE_BUDGET, "a grant within P");
    assert!(
        !promise(&mut host, &second, DENSE_WINDOW),
        "a second whole window was promised beside the first's under one P"
    );
    assert!(
        promise(&mut host, &second, 2_048 + 64 + 16),
        "a prompt's promise beside the first's window"
    );
    let both = cache(&mut host, &first) + cache(&mut host, &second);
    println!("dense pair: both mapped {both}");
    assert!(
        both <= DENSE_BUDGET,
        "the two pools within the card's one P"
    );
    let prompt: Vec<u32> = prompts
        .iter()
        .flatten()
        .copied()
        .cycle()
        .take(2_048)
        .collect();
    let mut answers = Vec::new();
    for model in [&first, &second] {
        let mut rows = vec![
            host.prompt(model, 0, &prompt, 2_048, vocabulary)
                .expect("the prompt"),
        ];
        for position in (2_048_u64..).take(16) {
            let token = argmax(rows.last().expect("a row"));
            rows.push(
                host.step(model, 0, token, position, vocabulary)
                    .expect("a step"),
            );
        }
        answers.push(rows);
    }
    let differing: Vec<usize> = (0..answers[0].len())
        .filter(|&row| {
            answers[0][row]
                .iter()
                .zip(&answers[1][row])
                .any(|(a, b)| a.to_bits() != b.to_bits())
        })
        .collect();
    println!("dense pair: rows differing between the two pools: {differing:?}");
    assert!(differing.is_empty(), "the two pools step the same rows");
    let seat = host.seat(&first, 0);
    host.adapter.release_seat(&seat).expect("released");
    let after = cache(&mut host, &first);
    println!("dense pair: the first released, cache {held} -> {after}");
    assert!(
        after < held,
        "the first's backed tail went back to the card"
    );
    assert!(
        promise(&mut host, &second, DENSE_WINDOW),
        "the second's whole window, once the first gave its tail back"
    );
    drop(host);
    executor::reset();
}

/// **A dense tensor group under the one byte budget cuts every rank from `P`** (review M3,
/// 2026-11-17): Bielik 7B over the pair as a group (every rank over every layer, its share of the
/// key heads), each rank's pool the range `P` backs in the widest share's row, the same on both,
/// each card's cache within `P`; a prompt and steps answer.
///
/// **Mutation.** Keep the group's extent as it was (the card's fit): a rank's cache passes `P`.
#[test]
#[ignore = "opens /dev/kfd on both cards and needs bielik-7b-Q4_K_M.gguf (TENTA_DENSE); both cards under their locks"]
fn a_dense_tensor_group_under_one_budget_cuts_every_rank_from_p() {
    use super::vision_card_tests::argmax;
    let dense = path(
        "TENTA_DENSE",
        tenta_test_models::path("bench/bielik-7b-Q4_K_M.gguf"),
    );
    let _lock = executor::plugin_lock();
    executor::reset();
    let mut host = Host::open_pair();
    host.plan = Some(vec![PrecisionRoleRepr::request(
        role::POOL_ACCOUNTING,
        PrecisionRoleRepr::REQUIRED,
        PrecisionRoleRepr::NATIVE,
        [1, 0, 0, 0],
    )]);
    host.pool = Some((WorkspacePolicyRepr::POOL_ONE_BUDGET, DENSE_BUDGET));
    let (text, vocabulary, prompts) = match try_load_qwen_spanning(
        &mut host,
        &dense,
        DENSE_SEATS,
        DENSE_WINDOW,
        true,
        DENSE_PASS,
    ) {
        Ok(loaded) => loaded,
        Err((refusal, detail)) => panic!("sealed: {refusal:?}: {detail}"),
    };
    let pools = executor::dense_pools_for_a_test(text.model.0.raw);
    // a rank caches its half of the eight key heads
    let expected = crate::kernels::chunk::dense_budget_blocks(
        DENSE_BUDGET,
        DENSE_LAYERS,
        (DENSE_SEATS as usize, DENSE_WINDOW as usize),
        crate::kernels::chunk::DenseHeads::WHOLE.kv_elements() / 2,
        crate::kernels::catalogue::CacheStreams::HALF,
    )
    .expect("a range");
    println!("dense group pool blocks by rank: {pools:?} (expected {expected})");
    assert_eq!(pools, vec![expected; 2]);
    let seat = host.seat(&text, 0);
    for rank in 0..2 {
        let ledger = host
            .adapter
            .get_stage_ledger(&seat, rank)
            .expect("the rank's ledger");
        println!(
            "dense group rank={rank} cache={} p={DENSE_BUDGET}",
            ledger.cache
        );
        assert!(
            ledger.cache <= DENSE_BUDGET,
            "rank {rank}: the pool within P"
        );
    }
    let prompt: Vec<u32> = prompts
        .iter()
        .flatten()
        .copied()
        .cycle()
        .take(512)
        .collect();
    host.fresh_seat(&text, 1, 512 + 16 + 16);
    let mut row = host
        .prompt(&text, 1, &prompt, 512, vocabulary)
        .expect("the prompt");
    for position in (512_u64..).take(16) {
        row = host
            .step(&text, 1, argmax(&row), position, vocabulary)
            .expect("a step");
    }
    assert!(row.iter().all(|value| value.is_finite()), "a finite row");
    drop(host);
    executor::reset();
}
