// =============================================================================
// File: nano/tests.rs
// Description: What a load of NemoChonk Nano is admitted with and refused by, over values and without a card, and a client that fails beside others on the cards.
// Example: cargo test -p tenta-backend-amd --features amd --lib plugin::nano::tests
// =============================================================================

use super::*;
use crate::kernels::nemochonk::host_tests::{made_exact_quote, made_quote};
use crate::kernels::nemochonk::release_device_tests::manifest;
use crate::plugin::precision::SINGLE_TERM;
use tenta_core_types::encoding_code::PLAN_MXFP4;

const R9700: u32 = crate::discovery::R9700_GFX_TARGET_VERSION;

fn policy() -> Policy {
    Policy {
        struct_size: std::mem::size_of::<Policy>(),
        pool_kind: Policy::POOL_ONE_BUDGET,
        pool_reserved: 0,
        pool_value: 4 << 30,
        weights_on_card_kind: Policy::WEIGHTS_FIT,
        weights_on_card_value: 0,
        kv_in_host: 0,
        seats: 1,
        seats_reserved: 0,
        selected_context: WINDOW as u64,
        prefill_chunk_tokens: 256,
    }
}

fn required(id: u32, encoding: u32, parameters: [u64; 4]) -> Role {
    Role::request(id, Role::REQUIRED, encoding, parameters)
}

fn preferred(id: u32, encoding: u32, parameters: [u64; 4]) -> Role {
    Role::request(id, Role::PREFERRED, encoding, parameters)
}

/// The cache pair every plan of this model has to require, with `more` behind it.
pub(in crate::plugin) fn plan_with(more: &[Role]) -> Vec<Role> {
    let pair = [role::KV_CACHE_KEY, role::KV_CACHE_VALUE];
    let pair = pair.map(|id| required(id, PLAN_FP8_E4M3, [0; 4]));
    [&pair, more].concat()
}

/// Any seats of at most the model's window on the cards, and nothing else.
#[test]
fn a_workspace_the_engine_does_not_serve_is_refused_by_name() {
    type Change = fn(&mut Policy);
    let served: [Change; 5] = [
        |_| {},
        |policy| policy.seats = 128,
        |policy| policy.selected_context = 1,
        |policy| policy.pool_kind = Policy::POOL_WHOLE,
        |policy| policy.weights_on_card_kind = Policy::WEIGHTS_AT_MOST,
    ];
    for change in served {
        let mut policy = policy();
        change(&mut policy);
        admit_policy(&policy).unwrap();
    }
    let refused: [(Change, &str); 6] = [
        (|policy| policy.seats = 0, "no seat"),
        (|policy| policy.selected_context = 0, "0 positions"),
        (
            |policy| policy.selected_context = WINDOW as u64 + 1,
            "1048577 positions",
        ),
        (|policy| policy.kv_in_host = 1, "host memory"),
        (
            |policy| policy.pool_kind = Policy::POOL_FIT_DEVICE,
            "a pool of kind",
        ),
        (
            |policy| policy.pool_kind = Policy::POOL_POSITIONS,
            "a pool of kind",
        ),
    ];
    for (change, named) in refused {
        let mut policy = policy();
        change(&mut policy);
        let refusal = admit_policy(&policy).unwrap_err().to_string();
        assert!(refusal.contains(named), "{named}: {refusal}");
    }
}

/// Two different R9700s, in either order.
#[test]
fn only_a_pair_of_r9700s_is_admitted() {
    admit_cards(&[(7, R9700), (9, R9700)]).unwrap();
    admit_cards(&[(9, R9700), (7, R9700)]).unwrap();
    let others = [
        (vec![], "a group of 0"),
        (vec![(7, R9700)], "a group of 1"),
        (vec![(7, R9700), (8, R9700), (9, R9700)], "a group of 3"),
        (vec![(7, R9700), (7, R9700)], "named twice"),
        (vec![(7, R9700), (9, R9700 - 1)], "card 9 is of target"),
        (vec![(7, 0), (9, R9700)], "card 7 is of target"),
    ];
    for (cards, named) in others {
        let refusal = admit_cards(&cards).unwrap_err();
        assert!(matches!(refusal, AmdPluginRefusal::SpanRefused(_)));
        assert!(refusal.to_string().contains(named), "{named}: {refusal}");
    }
}

/// The FP8 cache pair has to be required, and is answered as asked with the native arithmetic beside it.
#[test]
fn a_plan_has_to_require_the_fp8_cache() {
    let (precision, answers) = resolve_plan(&plan_with(&[])).unwrap();
    assert_eq!(
        precision.cache,
        crate::kernels::catalogue::CacheStreams::FP8
    );
    assert!(answers.iter().zip(plan_with(&[])).all(|(answer, asked)| {
        (answer.role, answer.encoding, answer.reason)
            == (asked.role, PLAN_FP8_E4M3, Role::REASON_HONOURED)
    }));
    let key = required(role::KV_CACHE_KEY, PLAN_FP8_E4M3, [0; 4]);
    let value =
        |requirement| Role::request(role::KV_CACHE_VALUE, requirement, PLAN_FP8_E4M3, [0; 4]);
    for plan in [
        vec![],
        vec![key],
        vec![key, value(Role::PREFERRED)],
        vec![key, required(role::KV_CACHE_VALUE, 2, [0; 4])],
        vec![
            key,
            required(role::KV_CACHE_VALUE, PLAN_FP8_E4M3, [1, 0, 0, 0]),
        ],
    ] {
        assert!(resolve_plan(&plan).unwrap_err().contains("FP8 E4M3"));
    }
}

/// Every other role is answered with what the engine does: a required one it does not compute refuses the plan, and a
/// preferred one falls back to the native arithmetic and says so.
#[test]
fn a_role_the_engine_does_not_compute_is_never_taken_silently() {
    let not_computed = [
        (role::PROMPT_ACTIVATION, PLAN_FP8_E4M3, [0; 4]),
        // Only one term is a prompt of this engine, and no step reads any.
        (role::PROMPT_ACTIVATION, PLAN_BF16, [0; 4]),
        (role::PROMPT_ACTIVATION, PLAN_BF16, [2, 0, 0, 0]),
        (role::PROMPT_ACTIVATION, PLAN_BF16, [1, 1, 0, 0]),
        (role::DECODE_ACTIVATION, PLAN_BF16, SINGLE_TERM),
        (role::DECODE_ACTIVATION, PLAN_FP8_E4M3, [0; 4]),
        (role::TENSOR_PARALLEL_EXCHANGE, PLAN_FP8_E4M3, [0; 4]),
        (role::RECURRENT_STATE, PLAN_MXFP4, [0; 4]),
        (role::KV_HOST_STORE, Role::NATIVE, [1 << 30, 0, 0, 0]),
        (role::KV_DISK_STORE, Role::NATIVE, [1 << 30, 0, 0, 0]),
        (role::LONE_DECODE_ROW, Role::NATIVE, [1, 0, 0, 0]),
        (role::PROMPT_PASS, Role::NATIVE, [3, 0, 0, 0]),
        (u32::MAX, Role::NATIVE, [0; 4]),
    ];
    for (id, encoding, parameters) in not_computed {
        let why = resolve_plan(&plan_with(&[required(id, encoding, parameters)])).unwrap_err();
        assert!(why.contains("does not compute"), "role {id}: {why}");
        let plan = plan_with(&[preferred(id, encoding, parameters)]);
        let (precision, answers) = resolve_plan(&plan).unwrap();
        let answer = answers[2];
        assert_eq!(
            (answer.role, answer.encoding),
            (id, Role::NATIVE),
            "role {id}"
        );
        assert_eq!(answer.parameters, [0; 4], "role {id}");
        assert_ne!(answer.reason, Role::REASON_HONOURED, "role {id}");
        let native = resolve_plan(&plan_with(&[])).unwrap().0;
        assert_eq!(precision.pass, native.pass, "role {id}");
    }
    let budget = required(role::POOL_ACCOUNTING, Role::NATIVE, [1, 0, 0, 0]);
    let pass = required(role::PROMPT_PASS, Role::NATIVE, [256, 0, 0, 0]);
    let exchange = required(role::TENSOR_PARALLEL_EXCHANGE, 0, [0; 4]);
    let moves = required(role::MOVE_POOL, Role::NATIVE, [1 << 30, 0, 0, 0]);
    let plan = plan_with(&[budget, pass, exchange, moves]);
    let (precision, answers) = resolve_plan(&plan).unwrap();
    assert_eq!(precision.pass, 256);
    assert!(answers.iter().all(|it| it.reason == Role::REASON_HONOURED));
}

/// INT8 activations of a prompt and INT16 ones of a step are the plan's to ask. A load that has no products for them refuses
/// the plan that requires them, and answers the one that prefers them with its own arithmetic.
#[test]
fn codes_are_taken_where_the_load_has_their_products() {
    type Coded = fn(&Role) -> bool;
    let (coded, exact) = (made_quote(4096), made_exact_quote(4096));
    let kinds: [(u32, u32, Coded, &str); 2] = [
        (
            role::PROMPT_ACTIVATION,
            PLAN_Q8_BLOCKS,
            codes_a_prompt,
            "INT8 prompt",
        ),
        (
            role::DECODE_ACTIVATION,
            PLAN_INT16,
            codes_a_step,
            "INT16 decode",
        ),
    ];
    for ((id, encoding, taken, named), ask) in kinds
        .into_iter()
        .flat_map(|kind| [required, preferred].map(|ask| (kind, ask)))
    {
        let codes = |parameters| resolve_plan(&plan_with(&[ask(id, encoding, parameters)]));
        let (_, answers) = codes([0; 4]).unwrap();
        assert!(taken(&answers[2]));
        assert_eq!(answers[2].reason, Role::REASON_HONOURED);
        assert_eq!(settled(answers.clone(), &coded).unwrap(), answers);
        let other = settled(answers.clone(), &exact);
        if answers[2].requirement == Role::REQUIRED {
            let why = other.unwrap_err();
            assert!(why.contains(&format!("requires {named}")), "{why}");
            // a parameter the encoding does not have
            assert!(codes([1, 0, 0, 0]).is_err());
            continue;
        }
        let other = other.unwrap();
        assert_eq!(other[..2], answers[..2]);
        assert_eq!(
            (other[2].encoding, other[2].parameters, other[2].reason),
            (Role::NATIVE, [0; 4], Role::REASON_NOT_COMPUTED)
        );
        let (_, answers) = codes([1, 0, 0, 0]).unwrap();
        assert!(!taken(&answers[2]));
    }
}

/// A plan that asks for verify lanes gets them where the load has room for a verify's rows, and one that names none or asks
/// for zero gets a load without that room.
#[test]
fn lanes_are_taken_where_a_verify_has_room() {
    let (coded, exact) = (made_quote(4096), made_exact_quote(4096));
    let answers = |ask: fn(u32, u32, [u64; 4]) -> Role, lanes| {
        resolve_plan(&plan_with(&[ask(
            role::VERIFY_LANES,
            Role::NATIVE,
            [lanes, 0, 0, 0],
        )]))
        .unwrap()
        .1
    };
    let asked = answers(preferred, 8);
    assert!(verifies(&asked[2]) && asked[2].reason == Role::REASON_HONOURED);
    assert_eq!(settled(asked.clone(), &coded).unwrap(), asked);
    let without = settled(asked, &exact).unwrap();
    assert!(!verifies(&without[2]) && without[2].reason == Role::REASON_NOT_COMPUTED);
    let why = settled(answers(required, 8), &exact).unwrap_err();
    assert!(why.contains("requires verify lanes"), "{why}");
    let none = answers(required, 0);
    assert_eq!(settled(none.clone(), &exact).unwrap(), none);
    assert!(
        ![none, resolve_plan(&plan_with(&[])).unwrap().1]
            .iter()
            .flatten()
            .any(verifies)
    );
    for odd in [
        required(role::VERIFY_LANES, PLAN_FP8_E4M3, [0; 4]),
        required(role::VERIFY_LANES, Role::NATIVE, [8, 1, 0, 0]),
    ] {
        assert!(
            resolve_plan(&plan_with(&[odd]))
                .unwrap_err()
                .contains("does not compute")
        );
    }
}

/// The original release has BF16 matrices beside its MXFP4 experts. A plan that prefers INT16 steps gets the exact ones, and says
/// so, with ample room and without. One that requires them gets them where they fit, and is told what is missing where not.
#[test]
fn a_file_with_bf16_matrices_codes_its_steps_only_on_demand() {
    let manifest = manifest();
    let room = |cards: [u64; 2]| NemochonkAllowance {
        cards: cards.to_vec(),
        weights: None,
        host: u64::MAX,
    };
    let ample = room([u64::MAX; 2]);
    let load = |entries: &[Role], room: &NemochonkAllowance| {
        let plan = plan_with(entries);
        let (_, answers) = resolve_plan(&plan).unwrap();
        let quote = priced(&manifest, room, ([4, 4], 3072), (&plan, &answers)).unwrap();
        (settled(answers, &quote), quote)
    };
    let steps =
        |ask: fn(u32, u32, [u64; 4]) -> Role| ask(role::DECODE_ACTIVATION, PLAN_INT16, [0; 4]);
    let lanes =
        |ask: fn(u32, u32, [u64; 4]) -> Role| ask(role::VERIFY_LANES, Role::NATIVE, [8, 0, 0, 0]);

    let (answers, exact) = load(&[steps(preferred), lanes(preferred)], &ample);
    assert!(!exact.coded() && !exact.tries());
    for answer in &answers.unwrap()[2..] {
        assert_eq!(
            (answer.encoding, answer.parameters, answer.reason),
            (Role::NATIVE, [0; 4], Role::REASON_NOT_COMPUTED)
        );
    }
    let (answers, quote) = load(&[steps(required), lanes(preferred)], &ample);
    assert!(quote.coded() && quote.tries());
    assert!(answers.unwrap().iter().all(Role::honoured));

    let refused = |entries: &[Role], room: &NemochonkAllowance, what: &str, why: &str| {
        let said = load(entries, room).0.unwrap_err();
        assert!(
            said.starts_with(&format!("the plan requires {what}, but ")),
            "{said}"
        );
        assert!(said.contains(why), "{said}");
    };
    let exact_steps = "only with INT16 decode steps, and this load runs exact ones";
    refused(
        &[steps(preferred), lanes(required)],
        &ample,
        "verify lanes",
        exact_steps,
    );
    let prompt = required(role::PROMPT_ACTIVATION, PLAN_Q8_BLOCKS, [0; 4]);
    let no_kernel = "no kernel of that kind for a matrix type in this file";
    refused(&[prompt], &ample, "INT8 prompt activations", no_kernel);
    // Cards with room for the exact step alone.
    let held = exact.cards().unwrap();
    let least = room([0, 1].map(|rank| held[rank].total().unwrap()));
    let no_room = "memory does not fit beside the weights and the seats";
    refused(
        &[steps(required)],
        &least,
        "INT16 decode activations",
        no_room,
    );
    let (answers, quote) = load(&[steps(preferred)], &least);
    assert!(!quote.coded() && answers.unwrap()[2].encoding == Role::NATIVE);
}

/// A prompt on one BF16 term is a plan's to ask, required or preferred, and only over the original release. It takes no byte more
/// of either card or of the host than the exact one and leaves the seats their window, with ample room and with just enough. Any other
/// file is told why not before a card is opened, or answers a plan that prefers it with the exact prompt. No plan gets it unasked.
#[test]
fn a_bf16_prompt_is_the_original_releases_on_demand() {
    let manifest = manifest();
    let room = |cards: [u64; 2]| NemochonkAllowance {
        cards: cards.to_vec(),
        weights: None,
        host: u64::MAX,
    };
    let load = |entries: &[Role], room: &NemochonkAllowance| {
        let plan = plan_with(entries);
        let (_, answers) = resolve_plan(&plan).unwrap();
        let quote = priced(&manifest, room, ([4, 1], 3072), (&plan, &answers)).unwrap();
        (settled(answers, &quote).unwrap(), quote)
    };
    let (_, exact) = load(&[], &room([u64::MAX; 2]));
    assert!(!exact.single());
    let held = exact.cards().unwrap();
    let least = [0, 1].map(|rank| held[rank].total().unwrap());
    let bytes = |quote: &NemochonkQuote| {
        let cards = quote.cards().unwrap();
        let cards = cards.iter().map(|card| {
            let parts = [card.weights, card.working, card.tables];
            (parts, card.seats)
        });
        (cards.collect::<Vec<_>>(), quote.host(), quote.window())
    };
    for ask in [required, preferred] {
        let single = ask(role::PROMPT_ACTIVATION, PLAN_BF16, SINGLE_TERM);
        for room in [room([u64::MAX; 2]), room(least)] {
            let (answers, quote) = load(&[single], &room);
            assert!(quote.single() && !quote.units() && !quote.coded());
            assert!(quote.arranged_as(&exact));
            assert_eq!(bytes(&quote), bytes(&exact));
            assert_eq!(
                (
                    answers[2].encoding,
                    answers[2].parameters,
                    answers[2].reason
                ),
                (PLAN_BF16, SINGLE_TERM, Role::REASON_HONOURED)
            );
        }
        let (_, answers) = resolve_plan(&plan_with(&[single])).unwrap();
        for other in [made_quote(4096), made_exact_quote(4096)] {
            let settled = settled(answers.clone(), &other);
            if answers[2].requirement == Role::REQUIRED {
                let why = settled.unwrap_err();
                assert!(why.contains("requires BF16 prompt activations"), "{why}");
                assert!(why.contains("original release"), "{why}");
                continue;
            }
            let settled = settled.unwrap();
            assert_eq!(settled[..2], answers[..2]);
            assert_eq!(
                (
                    settled[2].encoding,
                    settled[2].parameters,
                    settled[2].reason
                ),
                (Role::NATIVE, [0; 4], Role::REASON_NOT_COMPUTED)
            );
        }
    }
}

/// The original release loaded over both cards as the host loads it, under a plan with `more` and seats of 2,048 positions.
fn released(seats: u32, more: &[Role]) -> NanoResidentPair {
    use tenta_execution_artifact::{
        AdmittedSourceDescriptor, BindingSchemaExpectation, COMPONENT_METADATA,
        lookup_resident_profile,
    };
    use tenta_serving::producer::{OriginalModelProduction, WeightBridges};
    use tenta_serving::{ManifestProducer, ServingRefusal};
    let path = tenta_test_models::path("NemoChonk-Nano-95B-A7B-Preview/release");
    let schema = ManifestProducer::decoder_binding_schema().unwrap();
    let mut original = OriginalModelProduction::prepare(
        tenta_serving::moe_artifact::RoutedEngine::Declared,
        tenta_serving::products::ProductTable::of_backend(
            tenta_serving::graph::AMD_REALIZATION_ID,
            WeightBridges::NONE,
        ),
    );
    let admitted = ManifestProducer::admit_and_produce(&mut original, path.as_ref(), &schema);
    let refusal = original.refusal().map(|cause| cause.to_string());
    assert!(admitted, "{refusal:?}");
    let (model, produced) = (original.model().unwrap(), original.produced().unwrap());
    let manifest = produced.manifest();
    let snapshot = crate::plugin::tests::snapshot_repr(&model.nano_target_snapshot().unwrap());
    let context = ResidentMetadataContext {
        profile: lookup_resident_profile(&manifest.profile).unwrap(),
        manifest: Some(manifest),
        admitted_source: &AdmittedSourceDescriptor {
            identity: snapshot.source_artifact_hash.to_hash().unwrap(),
            length: snapshot.source_artifact_length,
        },
        expected_model_snapshot: &snapshot.snapshot_hash.to_hash().unwrap(),
        expected_binding_schema: &BindingSchemaExpectation {
            id: manifest.binding_schema_id.clone(),
            version: manifest.binding_schema_version,
            hash: manifest.binding_schema_hash.clone(),
        },
    };
    let cards = crate::discovery::Device::present().into_iter();
    let cards = cards.map(|device| NativeContext::open(device).unwrap());
    let policy = Policy {
        pool_value: 2 << 30,
        seats,
        selected_context: 2048,
        ..policy()
    };
    let budget = required(role::POOL_ACCOUNTING, Role::NATIVE, [1, 0, 0, 0]);
    let mut load = NanoLoad::open(
        cards.collect(),
        &context,
        &manifest.content_address().unwrap(),
        produced.metadata(),
        (&policy, &[]),
        &plan_with(&[more, &[budget]].concat()),
    )
    .unwrap();
    let sent = produced.upload(model, |part| {
        if part.component != COMPONENT_METADATA {
            load.put(part.component, part.offset, part.bytes, &part.hash)
                .unwrap();
        }
        Ok::<_, ServingRefusal>(())
    });
    sent.unwrap();
    load.finish().unwrap()
}

/// **A seat that meets a value that is no number in a BF16 prompt ends alone, through the words a host's calls come by.** Three
/// clients' prompts share a call, and the state of one of them is no number. It is answered by `NaN` rows, in the call and in the
/// step behind it, and the others by the bits they have without it. The engine goes on, and the seat is as new once emptied.
///
/// **Mutation caught:** a plan that loads the exact prompt, under which such a state ends the model for all clients.
#[test]
#[ignore = "opens /dev/kfd on both R9700s and needs the original safetensors of NemoChonk-Nano-95B-A7B-Preview"]
fn a_client_that_fails_in_a_bf16_prompt_fails_alone() {
    use crate::kernels::nemochonk::device_tests::{digest, story};
    use crate::memory::MemoryKind;
    const FIRST: usize = 256;
    let single = required(role::PROMPT_ACTIVATION, PLAN_BF16, SINGLE_TERM);
    let mut pair = released(3, &[single]);
    assert!(pair.single_prompt() && !pair.codes_prompt() && !pair.codes_steps());
    let ids = [0, 1, 2].map(|seat| {
        let mut ids = story(700);
        ids.rotate_left(seat);
        ids
    });
    let begin = |pair: &mut NanoResidentPair| {
        for (seat, ids) in ids.iter().enumerate() {
            pair.empty(seat).unwrap();
            assert_eq!(pair.acquire(seat).unwrap(), None);
            assert_eq!(pair.reserve(seat, 1024, 0).unwrap(), None);
            pair.run((seat, 0), &ids[..FIRST], None, false).unwrap();
        }
    };
    // The rows of the rest of the three prompts in one call, and those of a step behind them.
    let call = |pair: &mut NanoResidentPair| {
        let chunks = [0, 1, 2].map(|seat| NanoChunk {
            seat,
            first: FIRST as u64,
            tokens: &ids[seat][FIRST..],
            last: true,
            prompt_end: None,
        });
        let (prompts, _) = pair.prompt(&chunks, None).unwrap().unwrap();
        let width = prompts.iter().flatten().next().unwrap().len();
        let mut rows = vec![vec![0.; width]; 6];
        for (row, prompt) in rows.iter_mut().zip(&prompts) {
            put_prompt(&mut RowAnswer::Row(row), prompt.as_deref()).unwrap();
        }
        let steps = [0, 1, 2].map(|seat| NanoStep {
            seat,
            position: pair.position(seat),
            token: 7 + seat as u32,
        });
        let mut into = rows[3..].iter_mut();
        let mut into = std::array::from_fn::<_, 3, _>(|_| RowAnswer::Row(into.next().unwrap()));
        pair.step(&steps, &mut into).unwrap();
        rows
    };
    begin(&mut pair);
    let known = call(&mut pair);
    assert!(known.iter().flatten().all(|word| word.is_finite()));
    let known = known.iter().map(|row| digest(row)).collect::<Vec<_>>();
    for (ill, rank) in [(1, 0), (0, 1), (2, 1)] {
        begin(&mut pair);
        let pages = pair.held.cards.iter().zip(pair.target.record_bytes());
        let pages = pages.map(|(card, bytes)| {
            MemoryBuffer::allocate(card, bytes as u64, MemoryKind::HostData).unwrap()
        });
        let mut pages = pages.collect::<Vec<_>>();
        let places = pages.iter().map(MemoryBuffer::va).collect::<Vec<_>>();
        pair.target.save_record(ill, FIRST, &places).unwrap();
        pair.target.land().unwrap();
        pages[rank].write(0, &f32::NAN.to_le_bytes()).unwrap();
        pair.target.load_record(ill, FIRST, &places).unwrap();
        let rows = call(&mut pair);
        for (at, row) in rows.iter().enumerate() {
            if at % 3 == ill {
                assert!(row.iter().all(|word| word.is_nan()), "row {at} of {ill}");
            } else {
                assert!(digest(row) == known[at], "row {at} beside seat {ill}");
            }
        }
        assert!(!pair.target.failed());
        println!("seat {ill} ended alone by card {rank}'s state");
    }
    begin(&mut pair);
    let again = call(&mut pair);
    assert!(again.iter().map(|row| digest(row)).eq(known));
}

/// **A crowd drafts whatever its seats hold**: the rows of two tokens beside each of 32 seats have room in the scratch of the
/// load, and a verify of the host is no wider than that room. Seats of 5K positions left no budget for a loan, and not one round
/// of theirs drafted.
///
/// **Mutation caught:** a room out of the seats' budget, a host told of a wider verify, or a draft that does not count the seats
/// beside it.
#[test]
fn a_crowd_drafts_whatever_its_seats_hold() {
    use super::drafting::depth_beside;
    use crate::kernels::nemochonk::{DRAFTS, UNSURE_ROWS};
    let quote = made_quote(4096);
    assert!(quote.tries());
    assert_eq!(
        crate::plugin::resident::NANO_VERIFY_CALL_ROWS,
        UNSURE_ROWS as u64
    );
    let depths = [1, 4, 5, 8, 9, 16, 32].map(|seats| depth_beside(UNSURE_ROWS, seats, DRAFTS));
    assert_eq!(depths, [5, 5, 5, 5, 5, 5, 2]);
    assert!(
        [1, 4, 5, 8, 9, 16, 32]
            .iter()
            .zip(depths)
            .all(|(seats, depth)| seats * (depth + 1) <= UNSURE_ROWS)
    );
    assert_eq!(
        [(1, 2), (0, 3)].map(|(seats, depth)| depth_beside(UNSURE_ROWS, seats, depth)),
        [2, 0]
    );
}

/// Under one byte budget the cards have to hold one whole window, and cut whole that of every seat.
#[test]
fn the_seats_of_a_budget_share_it() {
    assert_eq!(
        [true, false].map(|budget| counted(32, budget)),
        [[32, 1], [32, 32]]
    );
}

/// A seat whose values are no numbers answers with none, whatever it was asked, and never with a token.
#[test]
fn a_row_with_no_number_answers_no_token() {
    let mut row = [0.; 4];
    put(&mut RowAnswer::Row(&mut row), StepAnswer::NoNumber).unwrap();
    assert!(row.iter().all(|word| word.is_nan()));
    put_prompt(&mut RowAnswer::Row(&mut row), Some(&[1., 2., 3., 4.])).unwrap();
    assert_eq!(row, [1., 2., 3., 4.]);
    put_prompt(&mut RowAnswer::Row(&mut row), None).unwrap();
    assert!(row.iter().all(|word| word.is_nan()));
    assert!(put(&mut RowAnswer::Row(&mut row), StepAnswer::Row(vec![0.; 3])).is_err());
    let mut pick = GreedyPickRepr::of_row(&[0., 1.]);
    put(&mut RowAnswer::Pick(&mut pick), StepAnswer::NoNumber).unwrap();
    assert_eq!(pick.token, GreedyPickRepr::NONE_TOKEN);
    put_prompt(&mut RowAnswer::Pick(&mut pick), Some(&[0., 2., 1.])).unwrap();
    assert_eq!(pick.token, 1);
    put_prompt(&mut RowAnswer::Pick(&mut pick), None).unwrap();
    assert_eq!(pick.token, GreedyPickRepr::NONE_TOKEN);
}

/// The capability names the types the engine has a program or a decoder for, and the profile's other types stay out.
#[test]
fn the_capability_is_what_the_engine_reads() {
    use crate::kernels::nemochonk::reads_type;
    use tenta_core_types::encoding_code::capability_advertises;
    // Each type of the profile, as GGUF numbers it and as a manifest stores it.
    let formats = [
        (0, 0),
        (8, 9),
        (12, 3),
        (13, 120),
        (14, 4),
        (16, 148),
        (17, 150),
        (18, 154),
        (19, 158),
        (21, 156),
        (22, 152),
        (23, 132),
        (30, 1),
        (39, 180),
    ];
    let (fixed, registry, classes) = capability();
    for (gguf, stored) in formats {
        let offered = capability_advertises(fixed, &registry, stored);
        assert_eq!(offered, reads_type(gguf), "type {gguf}, encoding {stored}");
    }
    let offered = (0..512).filter(|&code| capability_advertises(fixed, &registry, code));
    assert_eq!(offered.count(), READ_ENCODINGS.len());
    assert_eq!(classes, 1 << 7);
}

/// A seat is charged in whole granules, and a card's room is what the driver, the other workspaces and the runner leave.
#[test]
fn a_seat_and_a_cards_room_are_counted_in_full() {
    let granule = DEVICE_ALLOCATION_GRANULE_BYTES;
    let held = NemochonkHolding {
        weights: 5,
        seats: [granule, 1, granule + 1],
        working: 7,
        tables: 9,
    };
    assert_eq!(seat_charge(&held), 4 * granule);
    let free = DRIVER_HEADROOM_BYTES + 100;
    assert_eq!(card_room(free, 0, 0), 100);
    assert_eq!(card_room(free, 60, 30), 10);
    for (promised, runner) in [(101, 0), (60, 60), (u64::MAX, u64::MAX)] {
        assert_eq!(card_room(free, promised, runner), 0);
    }
    assert_eq!(card_room(DRIVER_HEADROOM_BYTES - 1, 0, 0), 0);
}

/// A seat is as long as the budgets of both cards hold, whichever is the shorter one, and as asked where they hold that.
#[test]
fn a_seat_is_as_long_as_the_budgets_hold() {
    let price = |positions| Ok(made_quote(positions as usize));
    let charged = |positions: u64| {
        let cards = made_quote(positions as usize).cards().unwrap();
        cards.iter().map(seat_charge).collect::<Vec<_>>()
    };
    let window = WINDOW as u64;
    let long = |asked, left: &[u64]| longest_seat(asked, left, price).unwrap().window();
    for asked in [1, 255, 256, 257, 2048, 262_144, window] {
        assert_eq!(long(asked, &charged(asked)), asked);
        assert_eq!(long(asked, &[u64::MAX; 2]), asked);
    }
    for (rank, least) in [(0, 200_000), (1, 100_000), (1, 700_001)] {
        let mut left = [u64::MAX; 2];
        left[rank] = charged(least)[rank];
        let held = long(window, &left);
        assert!(held % 256 == 0 && held + 256 > least, "{held} for {least}");
        assert!(charged(held)[rank] <= left[rank] && charged(held + 256)[rank] > left[rank]);
        // The seat is no longer than asked, and a budget of nothing leaves one step, which the grant then refuses.
        assert_eq!(long(1000, &left), 1000);
    }
    assert_eq!(long(window, &[0, u64::MAX]), 256);
}

/// A seat stops before the window that would change how the target lies on the cards, and the refusal of the shortest
/// one is the load's.
#[test]
fn a_longer_window_changes_nothing_but_the_seat() {
    let tight = |positions: u64| {
        if positions > 50_000 {
            return Err(unanswered("no room"));
        }
        Ok(made_quote(positions as usize))
    };
    let held = longest_seat(WINDOW as u64, &[u64::MAX; 2], tight).unwrap();
    assert_eq!(held.window(), 49_920);
    let refusal = longest_seat(WINDOW as u64, &[u64::MAX; 2], |_| {
        Err(unanswered("no room"))
    });
    assert!(refusal.unwrap_err().to_string().contains("no room"));
    let exact = made_exact_quote(4096);
    assert!(
        !exact.arranged_as(&made_quote(4096)) && made_quote(256).arranged_as(&made_quote(4096))
    );
}

/// A run goes on where the seat stands or starts again at zero.
#[test]
fn a_run_starts_at_zero_or_where_the_seat_stands() {
    for (first, position) in [(0, 0), (0, 40), (40, 40)] {
        admit_first(first, position).unwrap();
    }
    for (first, position) in [(1, 0), (39, 40), (41, 40)] {
        let refusal = admit_first(first, position).unwrap_err();
        assert!(matches!(refusal, AmdPluginRefusal::StepRefused(_)));
    }
}

/// Only an engine that broke off ends its model, and the first cause stays.
#[test]
fn a_broken_engine_fences_its_model_once() {
    let mut fenced = None;
    assert!(fencing(&mut fenced, Ok(())).is_ok());
    assert!(fencing::<()>(&mut fenced, Err(nano_refused("verify pass"))).is_err());
    assert_eq!(fenced, None);
    for cause in ["first", "second"] {
        assert!(fencing::<()>(&mut fenced, Err(lost(&io::Error::other(cause)))).is_err());
    }
    assert_eq!(fenced.as_deref(), Some("first"));
}

/// **What a cache keeps of a BF16 prompt is never found by an exact one, nor by another kind of prompt.** The keys come from the
/// effective plan, so this holds the plan this backend answers to the host's rule over it. A plan that prefers the BF16 prompt
/// and gets the exact one has the exact one's key.
///
/// **Mutation caught:** the prompt reported as the exact one, or without the one term that makes it a composition of its own.
#[test]
fn a_one_term_prompt_has_cache_keys_of_its_own() {
    use crate::kernels::catalogue::CacheStreams;
    use crate::kernels::precision::ModelPrecision;
    use crate::plugin::precision::{ModelReport, effective_plan};
    use tenta_core_types::encoding_code::{PLAN_BF16 as BF16, PLAN_Q8_BLOCKS as Q8_BLOCKS};
    use tenta_serving::composition::activation_versions;
    use tenta_serving::prefix_cache::{PrefixScope, root_key};
    use tenta_serving::prefix_tiers::pins_digest;
    let base = tenta_serving::fixture::versions();
    let nano = ModelReport {
        coded_prompt: Some(false),
        coded_decode: Some(false),
        ..ModelReport::of(ModelPrecision::EXACT, &[], CacheStreams::FP8, 256)
    };
    let coded = ModelReport {
        coded_prompt: Some(true),
        ..nano
    };
    let single = ModelReport {
        single_prompt: true,
        ..nano
    };
    let asked = |encoding, parameters| {
        let id = role::PROMPT_ACTIVATION;
        [Role::request(id, Role::PREFERRED, encoding, parameters)]
    };
    let one = asked(BF16, SINGLE_TERM);
    let keys = |report: &ModelReport, plan: &[Role]| {
        // what the host answers for an AMD card: its BF16 bits are pinned to no architecture
        let architecture = || Ok(None);
        let pins =
            activation_versions(&base, &effective_plan(report, plan), architecture).expect("pins");
        let scope = PrefixScope::Context {
            tenant: 1,
            context: 7,
        };
        (root_key(&pins, scope), pins_digest(&pins, &[0; 32]))
    };
    let (exact, bf16) = (keys(&nano, &[]), keys(&single, &one));
    let int8 = keys(&coded, &asked(Q8_BLOCKS, [0; 4]));
    assert_eq!(keys(&nano, &one), exact);
    for (left, right) in [(&exact, &bf16), (&exact, &int8), (&bf16, &int8)] {
        assert_ne!(left.0, right.0);
        assert_ne!(left.1, right.1);
    }
}
