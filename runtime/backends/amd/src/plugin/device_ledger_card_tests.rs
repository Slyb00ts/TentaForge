// =============================================================================
// File: device_ledger_card_tests.rs
// Description: Two models on one card under one byte budget (the memory plan's A12): the 27B MXFP4 file and the Qwen 3.5 0.8B loaded beside each other, each workspace an account of the card's one ledger; a long request of the 27B takes room the idle 0.8B has not mapped, the 0.8B is refused while it is held and served after the 27B's release gives its tail back, and every text is the text of each model alone under the same P.
// Example: cargo test --release -p tenta-backend-amd --lib plugin::device_ledger_card_tests -- --ignored --nocapture --test-threads=1
// =============================================================================

//! **One P, two models.** Each model is first served alone under `P` (its texts the reference), the
//! plugin reset between; then both are loaded under the same `P`. The 0.8B answers its prompt and is
//! released (its tail goes back: another workspace shares the card), the 27B is promised a long
//! request that takes more than half of `P`, the 0.8B's promise is refused while that request holds
//! its room, the 27B answers, its release gives the room back, and the 0.8B answers again. No
//! equal split of `P` could hold the 27B's request.

use super::async_card_tests::try_load_qwen_spanning;
use super::executor;
use super::vision_card_tests::{Host, Resident, argmax, path};
use tenta_device::plugin::hosting::TrustedModelTransport;
use tenta_device::plugin::repr::{PrecisionRoleRepr, WorkspacePolicyRepr, precision_role as role};

/// The card's one byte budget, every model's.
const P: u64 = 4 << 30;
/// The ids each workspace holds.
const IDS: u32 = 4;
/// The window each model serves.
const WINDOW: u64 = 65_536;
/// The prompt pass both models are cut for.
const CHUNK: u64 = 2_048;
/// The 27B's long request: its prompt and its promise (the promise backs its extents at once).
const LONG_PROMPT: usize = 40_000;
const LONG_PROMISE: u64 = 54_000;
/// The 0.8B's promise.
const SHORT_PROMISE: u64 = 4_096;
/// Greedy tokens a request answers.
const TOKENS: usize = 32;

/// The one byte budget, and the prompt pass both models cut (an exact plan's pass is shorter).
fn plan() -> Vec<PrecisionRoleRepr> {
    vec![
        PrecisionRoleRepr::request(
            role::PROMPT_PASS,
            PrecisionRoleRepr::PREFERRED,
            PrecisionRoleRepr::NATIVE,
            [CHUNK, 0, 0, 0],
        ),
        PrecisionRoleRepr::request(
            role::POOL_ACCOUNTING,
            PrecisionRoleRepr::REQUIRED,
            PrecisionRoleRepr::NATIVE,
            [1, 0, 0, 0],
        ),
    ]
}

struct Model {
    resident: Resident,
    vocabulary: usize,
    prompts: Vec<Vec<u32>>,
}

fn load(host: &mut Host, file: &std::path::Path) -> Model {
    let (resident, vocabulary, prompts) =
        try_load_qwen_spanning(host, file, IDS, WINDOW, false, CHUNK)
            .unwrap_or_else(|(refusal, detail)| panic!("sealed: {refusal:?}: {detail}"));
    let workspace = host.seat(&resident, 0);
    assert_eq!(
        host.adapter
            .acquire_seat(&workspace)
            .expect("an answer")
            .seat,
        0
    );
    Model {
        resident,
        vocabulary,
        prompts,
    }
}

/// `(own mapped, may still take, the card's mapped, shared)` of the model's one card.
fn account(model: &Model) -> (u64, u64, u64, bool) {
    executor::account_for_a_test(model.resident.model.0.raw).expect("the model's cards")[0]
        .expect("a pool under the one byte budget")
}

/// Whether a promise of `positions` on seat 0 is granted (nothing is cut first: the seat holds
/// nothing between requests).
fn promise(host: &mut Host, model: &Model, positions: u64) -> bool {
    let seat = host.seat(&model.resident, 0);
    let answer = host
        .adapter
        .reserve_seat(&seat, positions)
        .expect("an answer");
    eprintln!(
        "tenta device_ledger promise positions={positions} granted={} answer={answer:?} account={:?}",
        answer.granted,
        account(model)
    );
    answer.granted == 1
}

/// The greedy answer of `prompt` on seat 0 under a promise already granted; the seat released
/// after it. Answers the tokens and the model's own mapped bytes before the release.
fn answer(host: &mut Host, model: &Model, prompt: &[u32]) -> (Vec<u32>, u64) {
    let started = std::time::Instant::now();
    let mut row = host
        .prompt(&model.resident, 0, prompt, CHUNK as usize, model.vocabulary)
        .expect("the prompt");
    let prefill = started.elapsed();
    let mut tokens = Vec::with_capacity(TOKENS);
    for step in 0..TOKENS {
        let token = argmax(&row);
        tokens.push(token);
        if step + 1 < TOKENS {
            row = host
                .step(
                    &model.resident,
                    0,
                    token,
                    (prompt.len() + step) as u64,
                    model.vocabulary,
                )
                .expect("a step");
        }
    }
    let held = account(model).0;
    eprintln!(
        "tenta device_ledger answer prompt={} prefill_ms={} own_mapped={held} tokens={tokens:?}",
        prompt.len(),
        prefill.as_millis()
    );
    let seat = host.seat(&model.resident, 0);
    host.adapter.release_seat(&seat).expect("released");
    (tokens, held)
}

fn host() -> Host {
    executor::reset();
    let mut host = Host::open();
    host.plan = Some(plan());
    host.pool = Some((WorkspacePolicyRepr::POOL_ONE_BUDGET, P));
    host
}

fn long_prompt(model: &Model) -> Vec<u32> {
    model
        .prompts
        .iter()
        .flatten()
        .copied()
        .cycle()
        .take(LONG_PROMPT)
        .collect()
}

#[test]
#[ignore = "opens /dev/kfd and needs qwen38-27b-mxfp4-w4a4.gguf and Qwen3.5-0.8B-Q4_K_M.gguf"]
fn two_models_on_one_card_share_its_one_byte_budget() {
    let big = path(
        "TENTA_QWEN38_MXFP4",
        tenta_test_models::path("bench/qwen38-27b-mxfp4-w4a4.gguf"),
    );
    let small = path(
        "TENTA_QWEN35_08B",
        tenta_test_models::path("bench/Qwen3.5-0.8B-Q4_K_M.gguf"),
    );
    let _lock = executor::plugin_lock();
    let card =
        || crate::submit::NativeContext::open(crate::discovery::Device::First).expect("card 0");
    // **each model alone under P**: the reference texts
    let (long_alone, short_alone) = {
        let mut host = host();
        let model = load(&mut host, &big);
        assert_eq!(card().device_ledger().accounts(), 1);
        assert!(!account(&model).3, "alone on its card");
        let prompt = long_prompt(&model);
        assert!(
            promise(&mut host, &model, LONG_PROMISE),
            "alone, the promise fits P"
        );
        let (long, held) = answer(&mut host, &model, &prompt);
        eprintln!("tenta device_ledger alone=27b own_mapped={held} p={P}");
        drop(host);
        let mut host = self::host();
        let model = load(&mut host, &small);
        let prompt = model.prompts[1].clone();
        assert!(promise(&mut host, &model, SHORT_PROMISE));
        let (short, held) = answer(&mut host, &model, &prompt);
        eprintln!("tenta device_ledger alone=0.8b own_mapped={held} p={P}");
        drop(host);
        (long, short)
    };
    executor::reset();
    assert_eq!(
        card().device_ledger().accounts(),
        0,
        "the budget went with its last account"
    );
    // **both under the one P of the card**
    let mut host = host();
    eprintln!(
        "tenta device_ledger blocking before={}",
        card().retention_report().blocking_queues()
    );
    let large = load(&mut host, &big);
    eprintln!(
        "tenta device_ledger blocking after_27b={}",
        card().retention_report().blocking_queues()
    );
    let little = load(&mut host, &small);
    eprintln!(
        "tenta device_ledger blocking after_08b={}",
        card().retention_report().blocking_queues()
    );
    assert_eq!(
        card().device_ledger().accounts(),
        2,
        "one account a workspace"
    );
    assert!(
        account(&large).3 && account(&little).3,
        "both share the card"
    );
    // the 27B is warmed up with a short request, as a server is before it serves
    let warm = large.prompts[0].clone();
    assert!(promise(&mut host, &large, SHORT_PROMISE));
    let _ = answer(&mut host, &large, &warm);
    // the 0.8B answers first, alone in its use of P, and its release gives its tail back
    let prompt = little.prompts[1].clone();
    assert!(promise(&mut host, &little, SHORT_PROMISE));
    let (short, held) = answer(&mut host, &little, &prompt);
    eprintln!(
        "tenta device_ledger blocking after_answer={}",
        card().retention_report().blocking_queues()
    );
    assert_eq!(short, short_alone, "the 0.8B's text beside the 27B");
    let (idle, ..) = account(&little);
    eprintln!("tenta device_ledger beside=0.8b own_mapped={held} idle_mapped={idle}");
    assert!(
        idle < held,
        "the release gave the 0.8B's tail back: {idle} of {held}"
    );
    // the 27B's long request takes the room the idle 0.8B has not mapped: past half of P
    assert!(
        promise(&mut host, &large, LONG_PROMISE),
        "the long promise fits beside the idle model"
    );
    let (own, ..) = account(&large);
    assert!(
        own > P / 2,
        "the long request holds {own} bytes, past an equal split of {P}"
    );
    // the 0.8B is refused while that request holds its room
    assert!(
        !promise(&mut host, &little, SHORT_PROMISE),
        "the 0.8B's promise past what the 27B left: {:?}",
        account(&little)
    );
    let prompt = long_prompt(&large);
    let (long, held) = answer(&mut host, &large, &prompt);
    assert_eq!(long, long_alone, "the 27B's text beside the 0.8B");
    let (_, _, card_mapped, _) = account(&large);
    eprintln!("tenta device_ledger beside=27b own_mapped={held} p={P}");
    assert!(held > P / 2 && held <= P);
    // the 27B's release gave its tail back: the 0.8B is promised and answers its own text
    let (after, ..) = account(&large);
    eprintln!(
        "tenta device_ledger released=27b own_mapped={after} card_mapped={card_mapped} \
         little_may_take={}",
        account(&little).1
    );
    assert!(
        after < held / 2,
        "the release gave the 27B's tail back: {after} of {held}"
    );
    assert!(
        promise(&mut host, &little, SHORT_PROMISE),
        "the 0.8B after the give-back"
    );
    let (again, _) = answer(&mut host, &little, &prompt_of(&little));
    assert_eq!(again, short_alone, "the 0.8B's text after the give-back");
    assert!(account(&large).2 <= P, "the card never maps past P");
    // the budget goes with the last workspace of the card once the card has retired what the
    // workspaces gave back (their pieces keep their accounts until then, ADR-0032): what the next
    // load's cut does, a drain and a sweep
    drop(host);
    executor::reset();
    let _ = card().retention().retire_parked();
    let _ = card().parked_credits().sweep();
    assert_eq!(
        card().device_ledger().accounts(),
        0,
        "the budget went with its last account"
    );
}

fn prompt_of(model: &Model) -> Vec<u32> {
    model.prompts[1].clone()
}

// ---- the seat spill on the host's word (ABI 56 `spill_seat`) -------------------------------------

/// The 27B's host key/value store under `P` (ABI 50 role `kv-host-store`).
const SPILL_STORE: u64 = 8 << 30;
/// The 27B's request whose seat is spilled, and the blocks the host's word asks for.
const SPILL_PROMPT: usize = 16_384;
const SPILL_ASK: u64 = 512;
/// The greedy steps after the prompt (and after the spill).
const SPILL_STEPS: usize = 16;

/// **Every queue card 0's retention owner tracks, and its parked units**, on stderr under `at`: what a
/// drain waits for (a queue committed without a proven completion blocks every retirement).
fn queues(at: &str) {
    let card = crate::submit::NativeContext::open(crate::discovery::Device::First).expect("card 0");
    let snapshot = card.retention().snapshot();
    eprintln!(
        "tenta retention at=\"{at}\" queues={:?} parked={} last_drain={:?}",
        snapshot.queues,
        snapshot.parked.len(),
        snapshot.last_drain
    );
}

/// What a spill on the host's word did: the blocks it moved, the 27B's own mapped bytes before and
/// after it, and the seat's leading blocks in the store.
#[derive(Debug)]
struct Spilled {
    moved: u64,
    mapped_before: u64,
    mapped_after: u64,
    leading: usize,
    /// The layer blocks the KV ring copied from the store for the steps after the spill.
    ring_copied: u64,
}

/// **The 27B beside the 0.8B under one `P`, its seat 0 spilled on the host's word or not**: the 27B
/// loaded with a host store, the 0.8B beside it (another workspace of the card, so the spill gives
/// its freed extents back to the card's ledger), a 16K prompt on the 27B's seat 0, then (with
/// `spill`) `spill_seat` of 512 blocks, then 16 greedy steps; every row answered.
fn spill_run(spill: bool, small_serves: bool) -> (Vec<Vec<f32>>, Option<Spilled>) {
    let big = path(
        "TENTA_QWEN38_MXFP4",
        tenta_test_models::path("bench/qwen38-27b-mxfp4-w4a4.gguf"),
    );
    let small = path(
        "TENTA_QWEN35_08B",
        tenta_test_models::path("bench/Qwen3.5-0.8B-Q4_K_M.gguf"),
    );
    let _lock = executor::plugin_lock();
    let mut host = host();
    let mut with_store = plan();
    with_store.push(PrecisionRoleRepr::request(
        role::KV_HOST_STORE,
        PrecisionRoleRepr::REQUIRED,
        PrecisionRoleRepr::NATIVE,
        [SPILL_STORE, 0, 0, 0],
    ));
    host.plan = Some(with_store);
    let big = load(&mut host, &big);
    host.plan = Some(plan());
    queues("the 27B loaded");
    let small = load(&mut host, &small);
    queues("the 0.8B loaded and its seat 0 acquired");
    if small_serves {
        // the 0.8B answers a short request first
        assert!(
            promise(&mut host, &small, SHORT_PROMISE),
            "the 0.8B's promise"
        );
        let short: Vec<u32> = small
            .prompts
            .iter()
            .flatten()
            .copied()
            .cycle()
            .take(512)
            .collect();
        let _ = answer(&mut host, &small, &short);
        queues("the 0.8B served");
    }
    assert!(
        promise(&mut host, &big, SPILL_PROMPT as u64 + 64),
        "the 27B's promise"
    );
    let prompt: Vec<u32> = big
        .prompts
        .iter()
        .flatten()
        .copied()
        .cycle()
        .take(SPILL_PROMPT)
        .collect();
    let mut rows = vec![
        host.prompt(&big.resident, 0, &prompt, CHUNK as usize, big.vocabulary)
            .expect("the prompt"),
    ];
    queues("the 27B's prompt written");
    let spilled = spill.then(|| {
        let mapped_before = account(&big).0;
        let moved = host
            .adapter
            .spill_seat(&host.seat(&big.resident, 0), SPILL_ASK)
            .expect("the spill");
        let mapped_after = account(&big).0;
        queues("the 27B's seat spilled");
        let leading = executor::host_tier_for_a_test(big.resident.model.0.raw, 0)
            .expect("the card's tier")[0]
            .1
            .0;
        let spilled = Spilled {
            moved,
            mapped_before,
            mapped_after,
            leading,
            ring_copied: 0,
        };
        eprintln!("tenta spill_seat {spilled:?} account={:?}", account(&big));
        spilled
    });
    for step in 0..SPILL_STEPS {
        let token = argmax(rows.last().expect("a row"));
        rows.push(
            host.step(
                &big.resident,
                0,
                token,
                (SPILL_PROMPT + step) as u64,
                big.vocabulary,
            )
            .expect("a step"),
        );
    }
    // the steps read the moved blocks from the store, through the KV ring
    let spilled = spilled.map(|spilled| Spilled {
        ring_copied: executor::kv_ring_for_a_test(big.resident.model.0.raw).expect("the ring")[0]
            .map_or(0, |(_, copied, _)| copied),
        ..spilled
    });
    drop(host);
    executor::reset();
    (rows, spilled)
}

/// **A seat spilled on the host's word moves its oldest blocks to the store, gives their room back to
/// the card's ledger and steps the same rows** (ABI 56 `spill_seat`, for another account's
/// shortfall): beside the 0.8B under one `P`, the 27B's 16K seat spills 512 of its oldest blocks,
/// the seat's leading blocks in the store are the ones moved, the 27B's own mapped bytes fall by the
/// extents they freed, and its 16 greedy steps after the spill are the unspilled run's bit for bit.
///
/// **Mutation.** Spill without giving the extents back (no trim): the mapped bytes do not fall, and
/// this fails; read a moved block from its old card place: a row differs.
#[test]
#[ignore = "opens /dev/kfd and needs qwen38-27b-mxfp4-w4a4.gguf and Qwen3.5-0.8B-Q4_K_M.gguf"]
fn a_seat_spilled_on_the_hosts_word_gives_its_room_back_and_steps_the_same_rows() {
    let (kept, none) = spill_run(false, false);
    assert!(none.is_none());
    let (spilled_rows, spilled) = spill_run(true, false);
    let spilled = spilled.expect("the spill's readings");
    assert!(
        spilled.moved > 0 && spilled.moved <= SPILL_ASK,
        "{spilled:?}"
    );
    assert_eq!(
        spilled.leading as u64, spilled.moved,
        "the seat's oldest blocks"
    );
    assert!(
        spilled.ring_copied > 0,
        "the steps read the moved blocks from the store: {spilled:?}"
    );
    assert!(
        spilled.mapped_after < spilled.mapped_before,
        "the freed extents went back to the card's ledger: {spilled:?}"
    );
    let equal = |a: &[f32], b: &[f32]| a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits());
    let differing: Vec<usize> = (0..kept.len())
        .filter(|&row| !equal(&kept[row], &spilled_rows[row]))
        .collect();
    eprintln!("tenta spill_seat rows differing from the unspilled run's: {differing:?}");
    assert!(differing.is_empty(), "the spilled seat steps the same rows");
}

// ---- room given to another model leaves the giver's account (2026-11-19) ------------------------

/// The 27B's staying request on seat 0: its prompt (1,024 blocks of 16 positions) and promise.
const STAYING_PROMPT: usize = 16_384;
/// The 27B's idle seat 1: its prompt (256 blocks, past the keep tail of the 2,048-token pass's 129
/// blocks, so a spill has blocks to move) and its promise while it is written.
const IDLE_PROMPT: usize = 4_096;
/// What each spill on the host's word asks.
const ROOM_ASK: u64 = 16;

/// What the giver's account read across one word: `(answer, own mapped before, own mapped after,
/// the seat's leading blocks in the store after it)`.
type Across = (u64, u64, u64, usize);

/// **What the room words did on the 27B beside the 0.8B**: an idle seat's spill, a live seat's spill
/// and a retirement.
#[derive(Debug)]
struct RoomWords {
    idle_spill: Across,
    live_spill: Across,
    retire: (u64, u64),
}

/// **The 27B beside the 0.8B under one `P`, its staying seat 0 stepped with the room words between
/// or not**: seat 0 is promised and written a 16K prompt; with `words`, seat 1 is written a 4K
/// prompt and left idle (its promise given back, its blocks kept), spilled on the host's word for
/// 16 blocks, seat 0 (live) is asked the same, and a fresh seat 2 is acquired and retired; then seat
/// 0 takes 16 greedy steps. Answers seat 0's rows and the words' readings.
fn room_run(words: bool) -> (Vec<Vec<f32>>, Option<RoomWords>) {
    let big = path(
        "TENTA_QWEN38_MXFP4",
        tenta_test_models::path("bench/qwen38-27b-mxfp4-w4a4.gguf"),
    );
    let small = path(
        "TENTA_QWEN35_08B",
        tenta_test_models::path("bench/Qwen3.5-0.8B-Q4_K_M.gguf"),
    );
    let _lock = executor::plugin_lock();
    let mut host = host();
    let mut with_store = plan();
    with_store.push(PrecisionRoleRepr::request(
        role::KV_HOST_STORE,
        PrecisionRoleRepr::REQUIRED,
        PrecisionRoleRepr::NATIVE,
        [SPILL_STORE, 0, 0, 0],
    ));
    host.plan = Some(with_store);
    let big = load(&mut host, &big);
    host.plan = Some(plan());
    let small = load(&mut host, &small);
    assert!(account(&big).3 && account(&small).3, "both share the card");
    let cycled = |count: usize| -> Vec<u32> {
        big.prompts
            .iter()
            .flatten()
            .copied()
            .cycle()
            .take(count)
            .collect()
    };
    assert!(
        promise(&mut host, &big, STAYING_PROMPT as u64 + 64),
        "seat 0's promise"
    );
    let mut rows = vec![
        host.prompt(
            &big.resident,
            0,
            &cycled(STAYING_PROMPT),
            CHUNK as usize,
            big.vocabulary,
        )
        .expect("seat 0's prompt"),
    ];
    let leading = |seat: usize| {
        executor::host_tier_for_a_test(big.resident.model.0.raw, seat).expect("the tier")[0]
            .1
            .0
    };
    let words = words.then(|| {
        let workspace = host.seat(&big.resident, 0);
        assert_eq!(
            host.adapter
                .acquire_seat(&workspace)
                .expect("an answer")
                .seat,
            1
        );
        let idle = host.seat(&big.resident, 1);
        let promised = host
            .adapter
            .reserve_seat(&idle, IDLE_PROMPT as u64 + 64)
            .expect("an answer");
        assert_eq!(promised.granted, 1, "seat 1's promise");
        let _ = host
            .prompt(
                &big.resident,
                1,
                &cycled(IDLE_PROMPT),
                CHUNK as usize,
                big.vocabulary,
            )
            .expect("seat 1's prompt");
        // the request ended: its promise goes, its blocks stay (an idle warm seat)
        let _ = host
            .adapter
            .reserve_seat(&idle, 0)
            .expect("the promise given back");
        let across = |host: &mut Host, slot: u32| -> Across {
            let before = account(&big).0;
            let answer = host
                .adapter
                .spill_seat(&host.seat(&big.resident, slot), ROOM_ASK)
                .expect("the spill");
            (answer, before, account(&big).0, leading(slot as usize))
        };
        let idle_spill = across(&mut host, 1);
        let live_spill = across(&mut host, 0);
        let acquired = host
            .adapter
            .acquire_seat(&workspace)
            .expect("an answer")
            .seat;
        assert_eq!(acquired, 2);
        let before = account(&big).0;
        host.adapter
            .retire_seat(&host.seat(&big.resident, 2))
            .expect("retired");
        let retire = (before, account(&big).0);
        let words = RoomWords {
            idle_spill,
            live_spill,
            retire,
        };
        eprintln!("tenta room_words {words:?} account={:?}", account(&big));
        words
    });
    for step in 0..SPILL_STEPS {
        let token = argmax(rows.last().expect("a row"));
        rows.push(
            host.step(
                &big.resident,
                0,
                token,
                (STAYING_PROMPT + step) as u64,
                big.vocabulary,
            )
            .expect("a step"),
        );
    }
    drop(host);
    executor::reset();
    (rows, words)
}

/// **Room given to another model leaves the giver's account** (the two-model cell of 2026-11-19):
/// beside the 0.8B under one `P`,
/// - an idle 27B seat's spill whose freed blocks sit inside an extent the 27B still needs moves its
///   blocks to the store and answers zero (nothing left the account, so nothing is said given);
/// - a live seat asked the same moves nothing (its request would read the blocks from host memory
///   for no room);
/// - a retired seat's record goes back to the card at the retirement, not at the next release;
/// - and the staying seat 0's 16 steps after them are a run without them bit for bit.
///
/// **Mutation.** Answer a spill's moved blocks whatever was given: the idle spill answers 16; spill a
/// live seat that frees no extent: its leading blocks are in the store; retire without the trim: the
/// account does not fall; relocate a block without its row: a step's row differs.
#[test]
#[ignore = "opens /dev/kfd and needs qwen38-27b-mxfp4-w4a4.gguf and Qwen3.5-0.8B-Q4_K_M.gguf"]
fn room_given_to_another_model_leaves_the_givers_account() {
    let (kept, none) = room_run(false);
    assert!(none.is_none());
    let (rows, words) = room_run(true);
    let words = words.expect("the words' readings");
    let (answer, before, after, leading) = words.idle_spill;
    assert!(
        leading > 0,
        "the idle seat's blocks moved to the store: {words:?}"
    );
    assert_eq!(
        (answer, after),
        (0, before),
        "a spill inside a needed extent gives no room and says none: {words:?}"
    );
    let (answer, before, after, leading) = words.live_spill;
    assert_eq!(
        (answer, after, leading),
        (0, before, 0),
        "a live seat that frees no extent is not spilled: {words:?}"
    );
    let (before, after) = words.retire;
    assert!(
        after < before,
        "the retired seat's record went back at the retirement: {words:?}"
    );
    let equal = |a: &[f32], b: &[f32]| a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits());
    let differing: Vec<usize> = (0..kept.len())
        .filter(|&row| !equal(&kept[row], &rows[row]))
        .collect();
    eprintln!("tenta room_words rows differing from the run without them: {differing:?}");
    assert!(differing.is_empty(), "the staying seat steps the same rows");
}
