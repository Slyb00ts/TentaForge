// =============================================================================
// File: nano/tests.rs
// Description: What a load of NemoChonk Nano over CUDA is admitted with, cut to and refused by, over values and without a card.
// Example: cargo test -p tenta-backend-nvidia --features nvidia --lib plugin::nano::tests
// =============================================================================

use super::*;
use tenta_core_types::encoding_code::PLAN_MXFP4;

const WINDOW: u64 = 1_048_576;

fn policy(pool_kind: u32, pool_value: u64) -> Policy {
    Policy {
        struct_size: std::mem::size_of::<Policy>(),
        pool_kind,
        pool_reserved: 0,
        pool_value,
        weights_on_card_kind: Policy::WEIGHTS_FIT,
        weights_on_card_value: 0,
        kv_in_host: 0,
        seats: 1,
        seats_reserved: 0,
        selected_context: WINDOW,
        prefill_chunk_tokens: 512,
    }
}

fn plan_with(more: &[Role]) -> Vec<Role> {
    [&cache_pair(), more].concat()
}

/// One seat of 1 to 1,048,576 positions, its pool whole or under the byte budget.
#[test]
fn a_workspace_the_engine_does_not_serve_is_refused_by_name() {
    type Change = fn(&mut Policy);
    let refused: [(Change, &str); 7] = [
        (|policy| policy.seats = 0, "0 seats"),
        (|policy| policy.seats = 2, "2 seats"),
        (|policy| policy.selected_context = 0, "0 positions"),
        (
            |policy| policy.selected_context = WINDOW + 1,
            "1048577 positions",
        ),
        (|policy| policy.kv_in_host = 1, "host memory"),
        (|policy| policy.prefill_chunk_tokens = 0, "no rows"),
        (
            |policy| policy.pool_kind = Policy::POOL_FIT_DEVICE,
            "a pool of kind",
        ),
    ];
    for (change, named) in refused {
        let mut policy = policy(Policy::POOL_WHOLE, 0);
        limits(&policy).unwrap();
        change(&mut policy);
        let refusal = limits(&policy).unwrap_err().to_string();
        assert!(refusal.contains(named), "{named}: {refusal}");
    }
}

/// The byte budget holds the recurrent state first, then as many blocks as are left, and never more than the window.
#[test]
fn a_byte_budget_is_the_state_and_the_blocks_it_has_left() {
    let window = WINDOW / BLOCK as u64;
    let beside = state_bytes(&LAYERS).unwrap() + CACHE_PLANES * CLASS_GRANULE;
    let block = block_bytes().unwrap();
    // 64 bytes of keys, 512 of values and 64 of index a position, over eight sparse layers
    assert_eq!(block, 5_120 * BLOCK as u64);
    let blocks = |bytes| {
        limits(&policy(Policy::POOL_ONE_BUDGET, bytes)).map(|limits| {
            assert_eq!(limits.max_blocks as u64, window);
            assert_eq!((limits.seats, limits.verify_lanes), (1, 0));
            limits.pool_blocks as u64
        })
    };
    assert_eq!(blocks(beside + block).unwrap(), 1);
    assert_eq!(blocks(beside + 40 * block - 1).unwrap(), 39);
    assert_eq!(blocks(u64::MAX).unwrap(), window);
    for short in [0, beside, beside + block - 1] {
        let refusal = blocks(short).unwrap_err().to_string();
        assert!(refusal.contains("no room"), "{short}: {refusal}");
    }
    let whole = limits(&policy(Policy::POOL_WHOLE, 0)).unwrap();
    assert_eq!(whole.pool_blocks as u64, window);
    // The host cuts a span by layers to whole blocks of positions.
    let cut = |positions| limits(&policy(Policy::POOL_POSITIONS, positions));
    assert_eq!(cut(40 * BLOCK as u64).unwrap().pool_blocks, 40);
    assert_eq!(cut(2 * WINDOW).unwrap().pool_blocks as u64, window);
    assert!(cut(0).is_err());
}

/// The stages of a span hold the state and the cache of one card between them.
#[test]
fn stages_divide_the_seat() {
    for ends in [&[20, 40][..], &[13, 27, 40], &[8, 18, 28, 40]] {
        let stages = stage_layers(Some(ends));
        let cache = |layers| cache_bytes(layers, BLOCK, 1).unwrap().iter().sum::<u64>();
        assert_eq!(
            stages.iter().map(cache).sum::<u64>(),
            block_bytes().unwrap()
        );
        let state = |layers| state_bytes(layers).unwrap();
        assert!(stages.iter().map(state).sum::<u64>() >= state(&LAYERS));
    }
    assert_eq!(stage_layers(None), [LAYERS]);
}

/// The price of a block is the cache's own planes, and only the FP8 pair has one.
#[test]
fn a_block_is_priced_as_the_cache_is_cut() {
    const FP8: u32 = KvBlockBytesRepr::ENCODING_FP8_E4M3;
    let price = kv_block_bytes(FP8, FP8).unwrap();
    let layer = price.key_bytes_per_block + price.value_bytes_per_block;
    assert_eq!(layer * price.cache_layers, block_bytes().unwrap());
    let planes = cache_bytes(&LAYERS, WINDOW as usize, 1).unwrap();
    assert_eq!(
        planes.iter().sum::<u64>(),
        layer * price.cache_layers * (WINDOW / BLOCK as u64)
    );
    for pair in [(FP8, 1), (1, FP8), (1, 1), (0, 0)] {
        kv_block_bytes(pair.0, pair.1).unwrap_err();
    }
}

/// The FP8 cache pair has to be required, and is answered as asked.
#[test]
fn a_plan_has_to_require_the_fp8_cache() {
    let answers = resolve_plan(&plan_with(&[])).unwrap();
    assert!(answers.iter().zip(plan_with(&[])).all(|(answer, asked)| {
        (answer.role, answer.encoding, answer.reason)
            == (asked.role, PLAN_FP8_E4M3, Role::REASON_HONOURED)
    }));
    let [key, value] = cache_pair();
    let preferred = Role::request(value.role, Role::PREFERRED, PLAN_FP8_E4M3, [0; 4]);
    let half = Role::request(value.role, Role::REQUIRED, 2, [0; 4]);
    let with_a_parameter = Role::request(value.role, Role::REQUIRED, PLAN_FP8_E4M3, [1, 0, 0, 0]);
    for plan in [
        vec![],
        vec![key],
        vec![key, preferred],
        vec![key, half],
        vec![key, with_a_parameter],
    ] {
        assert!(resolve_plan(&plan).unwrap_err().contains("FP8 E4M3"));
    }
}

/// A required role the engine does not compute refuses the plan, and a preferred one falls back and says so.
#[test]
fn a_role_the_engine_does_not_compute_is_never_taken_silently() {
    let not_computed = [
        (role::PROMPT_ACTIVATION, 2, [0; 4]),
        (role::DECODE_ACTIVATION, 2, [0; 4]),
        (role::ATTENTION_ACCUMULATE, 2, [0; 4]),
        (role::RECURRENT_STATE, PLAN_MXFP4, [0; 4]),
        (role::VERIFY_LANES, Role::NATIVE, [1, 0, 0, 0]),
        (role::KV_HOST_STORE, Role::NATIVE, [1 << 30, 0, 0, 0]),
        (role::MOVE_POOL, Role::NATIVE, [1 << 30, 0, 0, 0]),
        (role::KV_DISK_STORE, Role::NATIVE, [1 << 30, 0, 0, 0]),
        (u32::MAX, Role::NATIVE, [0; 4]),
    ];
    for (id, encoding, parameters) in not_computed {
        let entry = |requirement| Role::request(id, requirement, encoding, parameters);
        let why = resolve_plan(&plan_with(&[entry(Role::REQUIRED)])).unwrap_err();
        assert!(why.contains("does not compute"), "role {id}: {why}");
        let answer = resolve_plan(&plan_with(&[entry(Role::PREFERRED)])).unwrap()[2];
        assert_eq!((answer.role, answer.encoding), (id, Role::NATIVE));
        assert_eq!(answer.parameters, [0; 4], "role {id}");
        assert_ne!(answer.reason, Role::REASON_HONOURED, "role {id}");
    }
    let computed = [
        (role::POOL_ACCOUNTING, [1, 0, 0, 0]),
        (role::PROMPT_PASS, [512, 0, 0, 0]),
        (role::RECURRENT_STATE, [0; 4]),
        (role::VERIFY_LANES, [0; 4]),
        (role::HOST_REGISTRATIONS, [1 << 33, 1 << 30, 0, 0]),
    ]
    .map(|(id, parameters)| {
        let encoding = if id == role::RECURRENT_STATE {
            0
        } else {
            Role::NATIVE
        };
        Role::request(id, Role::REQUIRED, encoding, parameters)
    });
    let answers = resolve_plan(&plan_with(&computed)).unwrap();
    assert!(answers.iter().all(|it| it.reason == Role::REASON_HONOURED));
}

/// A prompt's INT8 activations have a scale a block of 32: the plan names them, and the seat it is cut to computes them.
#[test]
fn a_prompt_reads_codes_only_where_the_plan_asks_for_them() {
    let asked = |requirement, parameters| {
        plan_with(&[Role::request(
            role::PROMPT_ACTIVATION,
            requirement,
            PLAN_Q8_BLOCKS,
            parameters,
        )])
    };
    let coded = |plan: &[Role]| {
        let answers = resolve_plan(plan).unwrap();
        (
            answers[2..].to_vec(),
            seat_plan(BLOCK, (plan, &answers), None).coded_prompt,
        )
    };
    let plan = asked(Role::REQUIRED, [0; 4]);
    let (answers, computed) = coded(&plan);
    assert!(computed);
    assert_eq!(answers[0].reason, Role::REASON_HONOURED);
    assert_eq!(
        (answers[0].encoding, answers[0].parameters),
        (PLAN_Q8_BLOCKS, [0; 4])
    );
    assert!(!coded(&plan_with(&[])).1);
    for parameters in [[1, 0, 0, 0], [0, 1, 0, 0]] {
        resolve_plan(&asked(Role::REQUIRED, parameters)).unwrap_err();
        assert!(!coded(&asked(Role::PREFERRED, parameters)).1);
    }
}

/// Another shape is not this model, whatever tokens a file suppresses.
#[test]
fn the_model_is_named_by_its_whole_shape() {
    let shape = ModelShapeRepr::nemochonk_nano();
    let engine = engine_shape(&shape).unwrap();
    assert_eq!((engine.layers, engine.interval), (40, 5));
    let mut other = shape;
    other.gdp[0] ^= 1;
    assert!(!is_nano(&other));
    assert!(engine_shape(&other).is_err());
}

/// The host fences an answer whose weights pass the card, so a model that spans cards must not answer one.
#[test]
fn a_model_past_one_card_leaves_its_weights_to_the_manifest() {
    let card = 24 << 30;
    for (weights, answered) in [
        (card - 1, card - 1),
        (card, card),
        (card + 1, 0),
        (53 << 30, 0),
    ] {
        assert_eq!(one_cards_weights(weights, Some(card)), answered);
        assert_eq!(one_cards_weights(weights, None), weights);
    }
}
