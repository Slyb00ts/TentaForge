// =============================================================================
// File: encoder_one_budget_card_tests.rs
// Description: AMD text encoders (EmbeddingGemma 2 Q8, Llama Nemotron Embed and Rerank 1B v2 Q8) under the one byte budget (ABI 50 `POOL_ONE_BUDGET`, plan role 18 `pool-accounting` with an ABI 52 account cap) on the card: every input's mean hidden row (the reranker's last-position hidden row its score row reads) bit for bit the one a workspace of fitted seats answers, alone and in a burst of 64; the working set priced with no slope in the ids and its ABI 51 parts the bytes the card holds; a `P` that cannot back one encoder pass refused by name at the seal.
// Example: cargo test --release -p tenta-backend-amd --lib plugin::encoder_one_budget_card_tests -- --ignored --nocapture --test-threads=1
// =============================================================================

//! **An encoder-only server under one byte budget** (`capacity=dynamic pool=one-budget
//! id_bound=128`, as NVIDIA's and the Apple GPU's). An encoder's seat holds no positions between
//! passes, so its ids are the passes' width and the pool is backed a pass at a time from `P`: the
//! host writes `POOL_ONE_BUDGET` with `P`, 128 ids and `pool-accounting` `[1, cap, 0, 0]`; these
//! tests load each file that way and the way the host loads it today (a fitted seat count over a
//! pool cut at its size), and hold every answer of the second to the first.

use super::executor;
use super::vision_card_tests::{Host, Resident, path};
use tenta_device::plugin::hosting::{BackendAdapter, TrustedModelTransport};
use tenta_device::plugin::repr::{
    EncodeInput, EncodeOutput, ModelShapeRepr, PrecisionRoleRepr, WorkspacePolicyRepr,
    precision_role as role,
};

/// The one-budget server's id bound (`tenta serve capacity=dynamic pool=one-budget id_bound=128`).
const IDS: u32 = 128;
/// A seat count as the host's fit derives today for a server of encoders on AMD.
const FITTED_SEATS: u32 = 64;
/// The one byte budget's `P`, and the bytes a fitted pool is cut at.
const BUDGET: u64 = 4 << 30;
/// The model's own account cap (`pool-accounting` `parameters[1]`, ABI 52), below `P`.
const CAP: u64 = 2 << 30;
/// The burst's inputs.
const BURST: usize = 64;
/// The widest window either encoder is served at here (Nemotron's pass cap).
const MOST_WINDOW: u64 = 8_192;

/// How a load's workspace is cut.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Pool {
    /// The host's road today: a fitted seat count over a pool of `BUDGET` bytes cut at its size.
    Fitted,
    /// `POOL_ONE_BUDGET` with `P = BUDGET`, 128 ids and `pool-accounting` `[1, CAP, 0, 0]`.
    OneBudget,
}

/// `pool-accounting` naming the one byte budget, capped at `cap` (zero: none).
fn pool_accounting(cap: u64) -> PrecisionRoleRepr {
    PrecisionRoleRepr::request(
        role::POOL_ACCOUNTING,
        PrecisionRoleRepr::REQUIRED,
        PrecisionRoleRepr::NATIVE,
        [1, cap, 0, 0],
    )
}

/// Sixty-four texts of different lengths (about 20 to 400 tokens), the burst a client sends.
fn texts() -> Vec<String> {
    const SENTENCES: [&str; 16] = [
        "The lighthouse keeper counted the waves every night and wrote their number in a ledger.",
        "A compiler translates a whole program before it runs, while an interpreter reads it line by line.",
        "Rayleigh scattering makes the noon sky blue and the long path of light at sunset makes it red.",
        "The river froze early that winter, and the village children skated to the mill and back.",
        "Gradient descent follows the slope of the loss downhill, one small step after another.",
        "She packed three books, a lantern and a loaf of rye bread for the walk across the moor.",
        "Memory bandwidth, not arithmetic, bounds the speed of most large language model decoding.",
        "The committee postponed its vote until the auditors had checked every invoice of the year.",
        "Bees dance to tell the hive where the flowers are and how far the field lies from home.",
        "An embedding maps a sentence to a point so that sentences of similar meaning lie close.",
        "The old clock in the station hall gained a minute every week and nobody ever set it right.",
        "Photosynthesis turns light, water and carbon dioxide into sugar and releases oxygen.",
        "The orchestra tuned to the oboe's A before the conductor raised his baton in the dark.",
        "A hash table finds a key in constant time on average by spreading keys over buckets.",
        "Glaciers carve valleys shaped like a U, rivers valleys shaped like a V, given enough time.",
        "The baker rose at four, lit the oven and shaped two hundred rolls before the town woke.",
    ];
    (0..BURST)
        .map(|index| {
            let repeats = 1 + index % 5;
            (0..repeats * 3)
                .map(|step| SENTENCES[(index + step * 7) % SENTENCES.len()])
                .collect::<Vec<_>>()
                .join(" ")
        })
        .collect()
}

/// The hidden rows' bits a model answered (mean or last position).
type Rows = Vec<Vec<u32>>;

fn bits(rows: &[Vec<f32>]) -> Rows {
    rows.iter()
        .map(|row| row.iter().map(|value| value.to_bits()).collect())
        .collect()
}

/// The file, admitted.
fn admitted(file: &std::path::Path) -> tenta_serving::model::ModelAdmissionBody {
    let mut original = tenta_serving::model::ModelAdmissionBody::prepare();
    assert!(
        tenta_serving::model::AdmittedModel::admit(&mut original, file),
        "{:?}",
        original.refusal()
    );
    original
}

/// **Loads the admitted model through the words** over `seats` ids of `window` positions, under the
/// pool and plan `host` names, as the host's serving executor does.
fn load(
    host: &mut Host,
    original: &tenta_serving::model::ModelAdmissionBody,
    window: u64,
    seats: u32,
) -> Result<Resident, super::async_card_tests::SealRefused> {
    let model = original.model().expect("the admitted model");
    let snapshot = model.snapshot().expect("a snapshot");
    let schema = tenta_plan::BindingSchema::seal(
        tenta_plan::BindingSchemaId::new("decode-v1").expect("a schema id"),
        tenta_plan::BindingSchemaVersion::new(1),
        Vec::new(),
        Vec::new(),
    )
    .expect("a sealed schema");
    let produced =
        tenta_serving::producer::ManifestProducer::produce(model, &schema).expect("a manifest");
    host.try_load_spanning(
        produced.manifest(),
        &super::tests::snapshot_repr(&snapshot),
        window,
        snapshot.shape().vocabulary as u64 * 4,
        seats,
        crate::kernels::working::CHUNK_TOKENS as u64,
        false,
        |write| {
            produced
                .upload(model, |chunk| -> Result<(), Box<dyn std::error::Error>> {
                    write(chunk.component, chunk.offset, chunk.bytes, chunk.hash)
                        .map_err(|error| format!("{error:?}"))?;
                    Ok(())
                })
                .expect("every chunk was written");
            Ok(())
        },
    )
}

/// The burst's texts as `original`'s tokenizer encodes them, framed as the model declares (else
/// unframed, as `--framing` writes).
fn burst_tokens(original: &tenta_serving::model::ModelAdmissionBody) -> Vec<Vec<u32>> {
    use tenta_serving::ports::{PromptEncoder, PromptText};
    let model = original.model().expect("the admitted model");
    let encoder = model
        .encoder()
        .or_else(|_| model.encoder_without_framing())
        .expect("an encoder");
    texts()
        .iter()
        .map(|text| encoder.encode(&PromptText::content(text)).expect("encoded"))
        .collect()
}

/// What this process holds on the first card outside any model, as the ledger counts it.
fn held_on_the_card(card: &crate::submit::NativeContext) -> u64 {
    card.resident().on_the_card() - card.retention_report().parked_on_the_card()
}

/// One model loaded under `pool`, its inputs, and what its seat answers.
struct Encoded {
    alone: Rows,
    burst: Rows,
    /// One input encoded on the last id of the workspace.
    last_id: Vec<u32>,
    /// The card's mapped (one budget) or cut (fitted) pool bytes after the burst.
    cache: u64,
}

/// **Loads `file` under `pool` and encodes the burst**, one input at a time and all 64 in one call,
/// holding the working set's answer before the load to the card's ledger after it (ABI 51's gap
/// rule, as `working_parts_card_tests`), and under one budget the answer at one id to the answer
/// at 128 (no slope in the ids) and the effective plan's echo of the cap.
fn encoded(file: &std::path::Path, pool: Pool, output: EncodeOutput<'static>) -> Encoded {
    let granule = crate::kernels::chunk::CHARGE.granule();
    executor::reset();
    let mut host = Host::open();
    let original = admitted(file);
    let snapshot = original
        .model()
        .expect("the admitted model")
        .snapshot()
        .expect("a snapshot");
    let shape: ModelShapeRepr = super::tests::snapshot_repr(&snapshot).shape;
    let hidden = snapshot.shape().hidden;
    let window = (snapshot.shape().context as u64).min(MOST_WINDOW);
    let chunk = crate::kernels::working::CHUNK_TOKENS as u64;
    let (seats, plan) = match pool {
        Pool::Fitted => {
            host.pool = Some((WorkspacePolicyRepr::POOL_FIT_BUDGET, BUDGET));
            (FITTED_SEATS, Vec::new())
        }
        Pool::OneBudget => {
            host.pool = Some((WorkspacePolicyRepr::POOL_ONE_BUDGET, BUDGET));
            (IDS, vec![pool_accounting(CAP)])
        }
    };
    host.plan = (!plan.is_empty()).then(|| plan.clone());
    // **the answer before the load**, and under one budget the same answer at one id
    // (a load with no plan is priced by ABI 14's word at its pass)
    let answer = if plan.is_empty() {
        host.adapter
            .working_set(host.device, &shape, u64::from(seats), window, chunk)
    } else {
        host.adapter.plan_working_set(
            host.device,
            &shape,
            None,
            None,
            u64::from(seats),
            window,
            &plan,
        )
    }
    .expect("the working set");
    assert_eq!(answer.admit(), Ok(()));
    if pool == Pool::OneBudget {
        let at_one = host
            .adapter
            .plan_working_set(host.device, &shape, None, None, 1, window, &plan)
            .expect("the working set at one id");
        assert_eq!(at_one, answer, "a slope in the ids under one budget");
        let at_many = host
            .adapter
            .plan_working_set(host.device, &shape, None, None, 1_024, window, &plan)
            .expect("the working set at 1,024 ids");
        assert_eq!(at_many, answer, "a slope in the ids under one budget");
        assert_eq!(
            answer.attributed_bytes(),
            answer.budgeted,
            "the parts are the charge"
        );
    }
    let card = crate::submit::NativeContext::open(crate::discovery::Device::First).expect("card 0");
    let held_before = held_on_the_card(&card);
    let resident = load(&mut host, &original, window, seats)
        .unwrap_or_else(|(refusal, detail)| panic!("sealed: {refusal:?}: {detail}"));
    let seat = host.seat(&resident, 0);
    // **the parts are the allocations** (ABI 51): the ledger's working set is the answer's, within
    // a granule, and its charge passes it by no more than the rounding
    let ledger = host
        .adapter
        .get_placement_ledger(&seat)
        .expect("the ledger");
    let working = ledger.working - held_before - ledger.parked_card;
    println!(
        "encoder_one_budget model={} pool={pool:?} seats={seats} window={window} \
         ledger_working={working} answered_bytes={} budgeted={} code={} pass_scratch={} \
         allocations={} cache={} weights={} unaccounted={}",
        file.display(),
        answer.bytes,
        answer.budgeted,
        answer.code_bytes,
        answer.pass_scratch_bytes,
        answer.allocations,
        ledger.cache,
        ledger.weights_on_card,
        ledger.unaccounted
    );
    assert!(
        answer.bytes.abs_diff(working) < granule,
        "priced {}, the ledger reads {working}",
        answer.bytes
    );
    if pool == Pool::OneBudget {
        // under one budget the charge holds every allocation in whole granules (a pool of seats on
        // one card leaves the runner to its baseline)
        assert!(answer.budgeted + granule >= working);
        assert!(
            answer.budgeted - working.min(answer.budgeted) < (answer.allocations + 5) * granule,
            "the charge passes the bytes by more than the rounding"
        );
        // **the cap is taken** (ABI 52): the effective plan echoes `[1, cap, 0, 0]`
        let mut effective = vec![pool_accounting(0); 32];
        let count = host
            .adapter
            .get_precision_plan(&seat, &mut effective)
            .expect("the effective plan");
        let row = effective[..count as usize]
            .iter()
            .find(|row| row.role == role::POOL_ACCOUNTING)
            .expect("pool-accounting is in the effective plan");
        assert_eq!(row.parameters, [1, CAP, 0, 0]);
        // nothing of `P` is mapped before a pass
        assert_eq!(
            ledger.cache, 0,
            "a one-budget encoder maps nothing before a pass"
        );
    }
    let tokens = burst_tokens(&original);
    let lengths: Vec<usize> = tokens.iter().map(Vec::len).collect();
    println!(
        "encoder_one_budget tokens min={} max={} total={}",
        lengths.iter().min().unwrap_or(&0),
        lengths.iter().max().unwrap_or(&0),
        lengths.iter().sum::<usize>()
    );
    let mut run = |slot: u32, inputs: &[Vec<u32>]| -> Vec<Vec<f32>> {
        let seat = host.seat(&resident, slot);
        let requests: Vec<EncodeInput<'_>> = inputs
            .iter()
            .map(|tokens| EncodeInput { tokens, output })
            .collect();
        let mut rows = vec![vec![0.0_f32; hidden]; inputs.len()];
        let mut destinations: Vec<&mut [f32]> = rows.iter_mut().map(Vec::as_mut_slice).collect();
        let answered = host
            .adapter
            .encode(resident.executable, &seat, &requests, &mut destinations)
            .unwrap_or_else(|refusal| panic!("encoded: {refusal:?}: {}", host.refusal_detail()));
        assert_eq!(answered, inputs.len() as u64);
        assert!(
            rows.iter()
                .all(|row| row.iter().all(|value| value.is_finite())
                    && row.iter().any(|value| *value != 0.0)),
            "a row of no number or all zeros"
        );
        rows
    };
    let alone: Vec<Vec<f32>> = tokens
        .iter()
        .flat_map(|input| run(0, std::slice::from_ref(input)))
        .collect();
    let burst = run(0, &tokens);
    let last = run(seats - 1, std::slice::from_ref(&tokens[BURST - 1]));
    let after = host
        .adapter
        .get_placement_ledger(&seat)
        .expect("the ledger after the burst");
    println!(
        "encoder_one_budget model={} pool={pool:?} cache_after_burst={} held_blocks={}",
        file.display(),
        after.cache,
        host.adapter
            .get_seat_capacity(&seat)
            .map(|(capacity, _)| capacity.held_blocks)
            .unwrap_or(u64::MAX)
    );
    if pool == Pool::OneBudget {
        // a pass's extents stay mapped for the next pass, within `P` and the cap
        assert!(after.cache > 0 && after.cache <= CAP, "{}", after.cache);
    }
    executor::reset();
    Encoded {
        alone: bits(&alone),
        burst: bits(&burst),
        last_id: bits(&last).remove(0),
        cache: after.cache,
    }
}

/// **`file` under one byte budget answers the fitted workspace's bits**, alone and in a burst of
/// 64, and a burst's rows are its inputs' alone.
fn the_same_bits_under_one_budget(variable: &str, default: &str, output: EncodeOutput<'static>) {
    let file = path(variable, default);
    let _lock = executor::plugin_lock();
    let fitted = encoded(&file, Pool::Fitted, output);
    let budget = encoded(&file, Pool::OneBudget, output);
    assert_eq!(
        fitted.burst, fitted.alone,
        "fitted: a burst's row is not its input's alone"
    );
    assert_eq!(
        budget.alone, fitted.alone,
        "one budget answers another row alone"
    );
    assert_eq!(
        budget.burst, fitted.burst,
        "one budget answers another row in the burst"
    );
    assert_eq!(
        budget.last_id,
        fitted.alone[BURST - 1],
        "the last id answers another row"
    );
    assert_eq!(fitted.last_id, fitted.alone[BURST - 1]);
    println!(
        "encoder_one_budget verdict=pass model={} rows={} alone+burst bit-identical; cache fitted={} \
         one_budget={}",
        file.display(),
        BURST,
        fitted.cache,
        budget.cache
    );
}

/// **EmbeddingGemma 2 Q8 under one byte budget answers the fitted workspace's bits.**
///
/// **Mutation.** Hand an empty record to the clearing again (`clear_carried_states_of` without its
/// empty-range skip): the first encode under one budget crosses as `DEVICE_LOST` ("a slot with no
/// memory behind it", 2026-11-17); price the step buffers by the asked ids under one budget: the
/// slope assertion fails; drop the cap from the cut: the effective plan's echo fails.
#[test]
#[ignore = "opens /dev/kfd and needs the canonical EmbeddingGemma 2 Q8 file (TENTA_GEMMA2_Q8, default <test models>/bench/embeddinggemma-2-Q8_0-canonical.gguf); card 0 under its lock"]
fn embeddinggemma_answers_the_same_bits_under_one_budget() {
    the_same_bits_under_one_budget(
        "TENTA_GEMMA2_Q8",
        tenta_test_models::path("bench/embeddinggemma-2-Q8_0-canonical.gguf"),
        EncodeOutput::MeanHidden,
    );
}

/// **Llama Nemotron Embed 1B v2 Q8 under one byte budget answers the fitted workspace's bits.**
#[test]
#[ignore = "opens /dev/kfd and needs the Llama Nemotron Embed 1B v2 Q8 file (TENTA_NEMOTRON_EMBED_Q8, default <test models>/hf-embed/converted/llama-nemotron-embed-1b-v2-Q8_0.gguf); card 0 under its lock"]
fn nemotron_embed_answers_the_same_bits_under_one_budget() {
    the_same_bits_under_one_budget(
        "TENTA_NEMOTRON_EMBED_Q8",
        tenta_test_models::path("hf-embed/converted/llama-nemotron-embed-1b-v2-Q8_0.gguf"),
        EncodeOutput::MeanHidden,
    );
}

/// **Llama Nemotron Rerank 1B v2 Q8 under one byte budget answers the fitted workspace's bits**:
/// the last position's hidden row each pair's score is read from (`Head::ScoreRow` on the host).
#[test]
#[ignore = "opens /dev/kfd and needs the Llama Nemotron Rerank 1B v2 Q8 file (TENTA_NEMOTRON_RERANK_Q8, default <test models>/hf-embed/converted/llama-nemotron-rerank-1b-v2-Q8_0.gguf); card 0 under its lock"]
fn nemotron_rerank_answers_the_same_bits_under_one_budget() {
    the_same_bits_under_one_budget(
        "TENTA_NEMOTRON_RERANK_Q8",
        tenta_test_models::path("hf-embed/converted/llama-nemotron-rerank-1b-v2-Q8_0.gguf"),
        EncodeOutput::Hidden,
    );
}

/// **A `P` that cannot back one encoder request is refused by name at the seal, and takes
/// nothing**: Nemotron's packed reservation of 8,192 positions needs every arena's extents for 512
/// blocks, which 96 MiB cannot back, though it backs one extent of every arena; the card holds the
/// same bytes before the load began and after its refusal.
///
/// **Mutation.** Charge one extent for an encoder's one request again: the seal takes the load
/// and the first long burst finds no room.
#[test]
#[ignore = "opens /dev/kfd and needs the Llama Nemotron Embed 1B v2 Q8 file (TENTA_NEMOTRON_EMBED_Q8); card 0 under its lock"]
fn a_budget_short_of_one_encoder_request_is_refused_at_the_seal_and_takes_nothing() {
    let file = path(
        "TENTA_NEMOTRON_EMBED_Q8",
        tenta_test_models::path("hf-embed/converted/llama-nemotron-embed-1b-v2-Q8_0.gguf"),
    );
    let _lock = executor::plugin_lock();
    executor::reset();
    let mut host = Host::open();
    host.pool = Some((WorkspacePolicyRepr::POOL_ONE_BUDGET, 96 << 20));
    host.plan = Some(vec![pool_accounting(0)]);
    let original = admitted(&file);
    let card = crate::submit::NativeContext::open(crate::discovery::Device::First).expect("card 0");
    let before = held_on_the_card(&card);
    let Err((refusal, detail)) = load(&mut host, &original, MOST_WINDOW, IDS) else {
        panic!("a P of 96 MiB sealed an encoder whose reservation needs more");
    };
    let after = held_on_the_card(&card);
    println!(
        "encoder_one_budget short_p refusal={refusal:?} held_before={before} held_after={after} \
         detail={detail}"
    );
    assert!(
        detail.contains("cannot serve one request"),
        "refused for another reason: {detail}"
    );
    assert_eq!(after, before, "a refused seal left bytes on the card");
    executor::reset();
}

/// **An encode the card cannot back now waits `BUSY`, by name, with nothing run** (ABI 50): Gemma
/// under one budget, every block its account reaches promised to other seats of the model, answers
/// a burst `BUSY` with the device's record a memory reason ("the encode word waits"), the encode's
/// seat holding nothing and every destination as the caller wrote it; once the other seats are
/// released the same burst answers the rows it answered before they were promised.
///
/// **Mutation.** Answer the shortfall `INVALID` again, or ask the room group by group instead of
/// for the widest group before any pass: the status, or the untouched destinations, fail.
#[test]
#[ignore = "opens /dev/kfd and needs the canonical EmbeddingGemma 2 Q8 file (TENTA_GEMMA2_Q8); card 0 under its lock"]
fn an_encode_the_card_cannot_back_now_waits_by_name_with_nothing_run() {
    use tenta_device::plugin::Status;
    use tenta_device::plugin::repr::RefusalReasonRepr;
    let file = path(
        "TENTA_GEMMA2_Q8",
        tenta_test_models::path("bench/embeddinggemma-2-Q8_0-canonical.gguf"),
    );
    let _lock = executor::plugin_lock();
    executor::reset();
    let mut host = Host::open();
    host.pool = Some((WorkspacePolicyRepr::POOL_ONE_BUDGET, BUDGET));
    host.plan = Some(vec![pool_accounting(CAP)]);
    let original = admitted(&file);
    let hidden = original
        .model()
        .expect("the admitted model")
        .snapshot()
        .expect("a snapshot")
        .shape()
        .hidden;
    let resident = load(&mut host, &original, MOST_WINDOW, IDS)
        .unwrap_or_else(|(refusal, detail)| panic!("sealed: {refusal:?}: {detail}"));
    let tokens = burst_tokens(&original);
    let requests: Vec<EncodeInput<'_>> = tokens
        .iter()
        .map(|tokens| EncodeInput {
            tokens,
            output: EncodeOutput::MeanHidden,
        })
        .collect();
    const SENTINEL: f32 = -7.25;
    let encode = |host: &mut Host| {
        let seat = host.seat(&resident, 0);
        let mut rows = vec![vec![SENTINEL; hidden]; requests.len()];
        let mut destinations: Vec<&mut [f32]> = rows.iter_mut().map(Vec::as_mut_slice).collect();
        let answer = host
            .adapter
            .encode(resident.executable, &seat, &requests, &mut destinations);
        (answer, rows)
    };
    let (first, before) = encode(&mut host);
    first.expect("the burst before the other seats' promises");
    // **every block the account reaches promised to other seats**, a window a seat at most
    let reach = executor::one_budget_reach_for_a_test(resident.model.0.raw)
        .expect("the model")
        .expect("a one-budget pool");
    let window_blocks = (MOST_WINDOW as usize).div_ceil(crate::kernels::chunk::KV_BLOCK_POSITIONS);
    let mut promised = Vec::new();
    let mut left = reach;
    for slot in 1..IDS {
        if left == 0 {
            break;
        }
        let take = left.min(window_blocks);
        let seat = host.seat(&resident, slot);
        let answer = host
            .adapter
            .reserve_seat(
                &seat,
                (take * crate::kernels::chunk::KV_BLOCK_POSITIONS) as u64,
            )
            .expect("the promise word");
        if answer.granted == 0 {
            // the account's last blocks: what is left is less than one block of a promise
            break;
        }
        promised.push(seat);
        left -= take;
    }
    println!(
        "encoder_one_budget busy reach_blocks={reach} promised_seats={} left_blocks={left}",
        promised.len()
    );
    let (refused, untouched) = encode(&mut host);
    let refusal = refused.expect_err("an encode the card cannot back now");
    assert_eq!(refusal.status(), Status::BUSY, "{refusal:?}");
    let record = host
        .adapter
        .refusal_reason(host.device)
        .expect("the device's record");
    let detail = String::from_utf8_lossy(&record.detail[..record.detail_len as usize]).into_owned();
    println!(
        "encoder_one_budget busy refusal={refusal:?} code={} detail={detail}",
        record.code
    );
    assert_eq!(record.code, RefusalReasonRepr::MEMORY);
    assert!(detail.starts_with("the encode word waits:"), "{detail}");
    assert!(
        untouched
            .iter()
            .flatten()
            .all(|value| value.to_bits() == SENTINEL.to_bits()),
        "a refused encode wrote a destination"
    );
    let held = host
        .adapter
        .get_seat_capacity(&host.seat(&resident, 0))
        .expect("the seat's capacity")
        .0
        .held_blocks;
    assert_eq!(held, 0, "the refused encode's seat holds blocks");
    for seat in &promised {
        host.adapter.release_seat(seat).expect("released");
    }
    let (again, after) = encode(&mut host);
    again.expect("the burst once the promises are gone");
    assert_eq!(bits(&after), bits(&before), "the burst answers other rows");
    println!("encoder_one_budget busy verdict=pass rows={}", after.len());
    executor::reset();
}
