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

/// A follower has 30 bytes less than the first card. A loan must leave
/// 40 bytes of promised work on each of them, including the follower.
#[test]
fn a_follower_keeps_the_same_room_for_promises() {
    let own: Vec<_> = (0..4)
        .map(|_| {
            Arc::new(
                tenta_cache::device_ledger::DeviceLedger::new()
                    .account(100, 1)
                    .unwrap(),
            )
        })
        .collect();
    own[2].mapped(own[2].request(30).unwrap());
    assert_eq!(group_loan(&own, 60), 30);
    assert_eq!(group_loan(&own, 30), 0);
    assert_eq!(group_loan(&own[..1], 60), 60);
    assert_eq!(group_loan(&[], 60), 60);
}

/// Up to 128 seats of 1 to 1,048,576 positions, their pool whole or under the byte budget.
#[test]
fn a_workspace_the_engine_does_not_serve_is_refused_by_name() {
    type Change = fn(&mut Policy);
    let refused: [(Change, &str); 7] = [
        (|policy| policy.seats = 0, "0 seats"),
        (|policy| policy.seats = 129, "129 seats"),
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

/// The byte budget holds the recurrent state of a seat first, then as many blocks as are left, and never more than the
/// windows of the seats.
#[test]
fn a_byte_budget_is_the_state_and_the_blocks_it_has_left() {
    let window = WINDOW / BLOCK as u64;
    let beside = state_bytes(&LAYERS).unwrap() + FIXED_SLACK;
    let block = block_bytes(&LAYERS);
    // 256 bytes each of keys and values and 128 of index per position, over the eight sparse layers and the head
    assert_eq!(block, 5_760 * BLOCK as u64);
    assert_eq!(crate::nano_group::RANK_BLOCK_BYTES, 5_120 * BLOCK);
    let blocks = |bytes| {
        limits(&policy(Policy::POOL_ONE_BUDGET, bytes)).map(|limits| {
            assert_eq!(limits.max_blocks as u64, window);
            assert_eq!((limits.seats, limits.verify_lanes), (1, 1));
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
    // 128 seats share the pool, and each may take a whole window of it.
    let many = |pool_kind, pool_value| {
        limits(&Policy {
            seats: 128,
            ..policy(pool_kind, pool_value)
        })
        .unwrap()
    };
    let shared = many(Policy::POOL_ONE_BUDGET, beside + 40 * block);
    assert_eq!((shared.seats, shared.pool_blocks), (128, 40));
    assert_eq!(shared.max_blocks as u64, window);
    // the block table names 2^17 blocks, however many the budget holds
    let table = many(Policy::POOL_ONE_BUDGET, u64::MAX);
    assert_eq!(table.pool_blocks, 1 << 17);
    let whole = many(Policy::POOL_WHOLE, 0);
    assert_eq!(whole.pool_blocks as u64, 128 * window);
}

/// A pool below the window takes nothing from the room of the scores: a load binds the window that its price names.
#[test]
fn a_small_pool_binds_the_window_that_was_priced() {
    let limits = limits(&policy(Policy::POOL_POSITIONS, 280_000)).unwrap();
    assert!(limits.pool_blocks < limits.max_blocks);
    let window = usize::try_from(WINDOW).unwrap() / BLOCK;
    for (cards, shared) in [(1, false), (4, false), (4, true)] {
        let places = bound_places(&limits, cards, shared, false);
        // a block of a group holds the positions of as many as it has cards
        let window = if shared { window / cards } else { window };
        assert_eq!((places.window, places.blocks), (window, limits.pool_blocks));
    }
}

/// A whole pool over the cards of a group holds the window of every seat, also a window that is no multiple of the group's
/// block, and a smaller one no more than the host has priced.
#[test]
fn a_whole_pool_over_n_cards_holds_the_window_of_every_seat() {
    // 129 blocks of the host a seat, 33 of a group of four and 65 of a pair
    let of = |pool_kind, pool_value| {
        let policy = Policy {
            seats: 4,
            selected_context: 2_064,
            ..policy(pool_kind, pool_value)
        };
        (limits(&policy).unwrap(), policy)
    };
    let pool =
        |(limits, policy): &(EngineLimits, Policy), cards| group_pool_blocks(limits, policy, cards);
    let whole = of(Policy::POOL_WHOLE, 0);
    assert_eq!((whole.0.max_blocks, whole.0.pool_blocks), (129, 516));
    // the host cuts a fitted pool to whole blocks of the group a seat
    let fitted = of(Policy::POOL_POSITIONS, 512 * BLOCK as u64);
    for (cards, window) in [(2, 65), (4, 33)] {
        assert_eq!(pool(&whole, cards), 4 * window);
        assert_eq!(pool(&fitted, cards), 4 * window);
    }
    let short = of(Policy::POOL_POSITIONS, 480 * BLOCK as u64);
    assert_eq!(pool(&short, 4), 120);
    // never less than one window
    let least = of(Policy::POOL_POSITIONS, 16 * BLOCK as u64);
    assert_eq!(pool(&least, 4), 33);
    // a card's byte budget: a block of the group costs a card what one of sixteen positions costs a card alone
    for (cards, budget, blocks) in [(2, 60_000_000, 66), (4, 40_000_000, 129)] {
        assert_eq!(pool(&of(Policy::POOL_ONE_BUDGET, budget), cards), blocks);
    }
    for (cards, window) in [(2, 65), (4, 33)] {
        let wide = of(Policy::POOL_ONE_BUDGET, 1 << 32);
        assert_eq!(pool(&wide, cards), 4 * window);
    }
}

/// Compaction sends changed rows at byte offsets in the shared table, including its slack entry.
#[test]
fn a_relocated_row_reaches_the_same_seat_on_one_card_and_a_group() {
    use crate::engine::pool_device::engine_row_of;
    for (positions, ranks, stride) in [
        (262_144, None, 65_540),
        (262_144, Some(4), 16_388),
        (2_064, Some(4), 136),
    ] {
        let limits = limits(&Policy {
            seats: 2,
            selected_context: positions,
            ..policy(Policy::POOL_WHOLE, 0)
        })
        .unwrap();
        let width = row_blocks(&limits, ranks);
        let (seat, row) = engine_row_of(stride, &7_u32.to_le_bytes(), width).unwrap();
        assert_eq!((seat, row.len(), row[0]), (1, width, 7));
    }
}

/// A table row names a seat's blocks and repeats the last one to its end.
#[test]
fn a_table_row_names_blocks_up_to_the_first_repeat() {
    let row = |blocks: &[u32]| {
        let bytes: Vec<_> = blocks
            .iter()
            .flat_map(|block| block.to_le_bytes())
            .collect();
        crate::engine::pool_device::engine_row(&bytes, 6)
    };
    for blocks in [&[][..], &[3], &[3, 0], &[0, 1, 2], &[5, 4, 3, 2, 1, 0]] {
        assert_eq!(blocks_of(&row(blocks)), blocks);
        assert_eq!(blocks_of(blocks), blocks);
    }
}

/// The rows of a round and the chunks of a prompt call are kept in their order, and a run keeps its last row alone.
#[test]
fn a_row_is_answered_from_the_scores_that_its_pass_kept() {
    let rows = |answered: Answered| [0, 1, 2].map(|row| answered.kept(row));
    assert_eq!(rows(Answered::Nothing), [None; 3]);
    assert_eq!(rows(Answered::Rows(2)), [Some(0), Some(1), None]);
    assert_eq!(rows(Answered::Last(1)), [None, Some(0), None]);
}

/// The stages of a span hold the state and the cache of one card between them.
#[test]
fn stages_divide_the_seat() {
    for ends in [&[20, 40][..], &[13, 27, 40], &[8, 18, 28, 40]] {
        let stages = stage_layers(Some(ends));
        let cache = stages.iter().map(block_bytes).sum::<u64>();
        assert_eq!(cache, block_bytes(&LAYERS));
        let state = |layers| state_bytes(layers).unwrap();
        assert!(stages.iter().map(state).sum::<u64>() >= state(&LAYERS));
    }
    assert_eq!(stage_layers(None), [LAYERS]);
    assert_eq!(block_bytes(&(34..40)), 2 * 10_240);
    check_stage(&(34..40)).unwrap();
    // The last target sparse layer is 36. The head alone cannot make this a valid stage.
    assert_eq!(block_bytes(&(37..40)), 10_240);
    assert!(check_stage(&(37..40)).is_err());
}

/// The price of a block is the cache's own planes, and only the FP8 pair has one.
#[test]
fn a_block_is_priced_as_the_cache_is_cut() {
    const FP8: u32 = KvBlockBytesRepr::ENCODING_FP8_E4M3;
    let price = kv_block_bytes(FP8, FP8).unwrap();
    let layer = price.key_bytes_per_block + price.value_bytes_per_block;
    assert_eq!(layer * price.cache_layers, block_bytes(&LAYERS));
    // The blocks that the block table names.
    assert_eq!(price.most_pool_bytes, 131_072 * block_bytes(&LAYERS));
    // Keys of 256 bytes a position with index rows of 128, and values of 256, of nine layers over the shape's eight.
    assert_eq!(price.key_bytes_per_block, 432 * BLOCK as u64);
    assert_eq!(price.value_bytes_per_block, 288 * BLOCK as u64);
    for pair in [(FP8, 1), (1, FP8), (1, 1), (0, 0)] {
        kv_block_bytes(pair.0, pair.1).unwrap_err();
    }
}

/// The FP8 cache pair has to be required, and is answered as asked.
#[test]
fn a_plan_has_to_require_the_fp8_cache() {
    let answers = resolve_plan(&plan_with(&[]), RTX_3090).unwrap();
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
        assert!(
            resolve_plan(&plan, RTX_3090)
                .unwrap_err()
                .contains("FP8 E4M3")
        );
    }
}

/// The manifests of the files that a group runs: made ones, with BF16 and with `Q8_0` projections.
fn group_files() -> [ExecutionManifest; 2] {
    use tenta_model_formats::QuantizationType;
    [QuantizationType::Bf16, QuantizationType::Q8_0]
        .map(|kind| crate::nano_arena::raw_tests::made_manifest(kind.ggml_type()))
}

/// **The load and the quote of a group answer by the file they are given.** Over BF16 projections `f32` activations are
/// honoured and an INT8 prompt is refused, over `Q8_0` ones the other way round, and a file of neither is refused.
///
/// **Mutation caught:** answers of one form for every file at either seam, which took an INT8 prompt over the release.
#[test]
fn a_group_answers_by_the_matrices_of_its_file() {
    let load = CudaNanoLoad {
        group: Some(Vec::new()),
        ..CudaNanoLoad::default()
    };
    let pair = [tenta_device::plugin::repr::KvBlockBytesRepr::ENCODING_FP8_E4M3; 2].into();
    let query = tenta_device::plugin::repr::TensorPlacementQueryRepr::new(4, pair, 2, 4096, 0);
    let native = Role::request(
        role::PROMPT_ACTIVATION,
        Role::REQUIRED,
        Role::NATIVE,
        [0; 4],
    );
    let coded = Role {
        encoding: PLAN_Q8_BLOCKS,
        ..native
    };
    let [raw, blocks] = group_files();
    for (file, honoured, refused) in [(&raw, native, coded), (&blocks, coded, native)] {
        let plan = plan_with(&[honoured]);
        let own = load.resolve(file, &plan, RTX_3090).unwrap()[2];
        assert_eq!(
            (own.encoding, own.reason),
            (honoured.encoding, Role::REASON_HONOURED)
        );
        let ranks = tensor_placement(file, &query, &plan, RTX_3090).unwrap();
        assert_eq!(ranks.len(), 4);
        let plan = plan_with(&[refused]);
        let why = load.resolve(file, &plan, RTX_3090).unwrap_err();
        assert!(why.contains("does not compute over"), "{why}");
        let quoted = tensor_placement(file, &query, &plan, RTX_3090).unwrap_err();
        assert!(quoted.to_string().contains(&why), "{quoted}");
    }
    // one card reads Q5_K projections, and no chain does
    let other = crate::nano_arena::raw_tests::made_manifest(13);
    let plan = plan_with(&[]);
    assert_eq!(
        load.resolve(&other, &plan, RTX_3090).unwrap_err(),
        group::NO_FORM
    );
    assert!(tensor_placement(&other, &query, &plan, RTX_3090).is_err());
    let mut load = CudaNanoLoad::default();
    assert!(load.share(&other, Vec::new()).is_err());
    assert!(!load.spans());
    assert!(load.share(&raw, Vec::new()).is_ok());
}

/// A group starts with a quote per card. The same role must survive both quotes,
/// while a lone load and an integrated card still refuse it.
#[test]
fn the_first_quote_prices_the_groups_move_pool_without_granting_a_load() {
    let pool = Role::request(
        role::MOVE_POOL,
        Role::REQUIRED,
        Role::NATIVE,
        [4 << 30, 0, 0, 0],
    );
    let plan = plan_with(&[pool]);
    let quoted = resolve_working_set(&plan, RTX_3090, false).unwrap();
    assert_eq!(quoted[2].parameters, pool.parameters);
    assert_eq!(quoted[2].reason, Role::REASON_HONOURED);
    let files = group_files();
    for file in &files {
        let group = group::resolve_group_plan(file, &plan).unwrap();
        assert_eq!(group[2].parameters, quoted[2].parameters);
        assert_eq!(group[2].reason, quoted[2].reason);
    }
    assert!(resolve_plan(&plan, RTX_3090).is_err());
    assert!(resolve_working_set(&plan, Some((12, 1)), true).is_err());
    for parameters in [[0; 4], [4 << 30, 1, 0, 0]] {
        let invalid = plan_with(&[Role { parameters, ..pool }]);
        assert!(resolve_working_set(&invalid, RTX_3090, false).is_err());
        for file in &files {
            assert!(group::resolve_group_plan(file, &invalid).is_err());
        }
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
        (role::VERIFY_LANES, Role::NATIVE, [8, 1, 0, 0]),
        (role::PROMPT_PASS, Role::NATIVE, [2_048, 0, 6_144, 0]),
        (role::KV_HOST_STORE, Role::NATIVE, [1 << 30, 0, 0, 0]),
        (role::MOVE_POOL, Role::NATIVE, [1 << 30, 0, 0, 0]),
        (role::KV_DISK_STORE, Role::NATIVE, [1 << 30, 0, 0, 0]),
        (u32::MAX, Role::NATIVE, [0; 4]),
    ];
    for (id, encoding, parameters) in not_computed {
        let entry = |requirement| Role::request(id, requirement, encoding, parameters);
        let why = resolve_plan(&plan_with(&[entry(Role::REQUIRED)]), RTX_3090).unwrap_err();
        assert!(why.contains("does not compute"), "role {id}: {why}");
        let answer = resolve_plan(&plan_with(&[entry(Role::PREFERRED)]), RTX_3090).unwrap()[2];
        assert_eq!((answer.role, answer.encoding), (id, Role::NATIVE));
        assert_eq!(answer.parameters, [0; 4], "role {id}");
        assert_ne!(answer.reason, Role::REASON_HONOURED, "role {id}");
    }
    // the prefixes of a tensor group move, over the host's registered memory
    let pool = |bytes| {
        Role::request(
            role::MOVE_POOL,
            Role::REQUIRED,
            Role::NATIVE,
            [bytes, 0, 0, 0],
        )
    };
    for file in group_files() {
        let answer = group::resolve_group_plan(&file, &plan_with(&[pool(1 << 30)])).unwrap()[2];
        assert_eq!(answer.reason, Role::REASON_HONOURED);
        assert_eq!(answer.parameters, [1 << 30, 0, 0, 0]);
    }
    let computed = [
        (role::POOL_ACCOUNTING, [1, 0, 0, 0]),
        (role::PROMPT_PASS, [512, 0, 0, 0]),
        (role::PROMPT_PASS, [2_048, 0, 4_096, 0]),
        (role::PROMPT_PASS, [2_048, 0, 8_192, 0]),
        (role::RECURRENT_STATE, [0; 4]),
        (role::VERIFY_LANES, [0; 4]),
        (role::VERIFY_LANES, [8, 0, 0, 0]),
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
    let answers = resolve_plan(&plan_with(&computed), RTX_3090).unwrap();
    assert!(answers.iter().all(|it| it.reason == Role::REASON_HONOURED));
}

/// The compute capability of the RTX 3090.
const RTX_3090: Option<(u32, u32)> = Some((8, 6));

/// A prompt's INT8 activations and a decode row's 16-bit ones have a scale a block of 32: the plan names either, and the seat
/// it is cut to computes that one.
#[test]
fn a_road_reads_codes_only_where_the_plan_asks_for_them() {
    for (role, encoding, own) in [
        (role::PROMPT_ACTIVATION, PLAN_Q8_BLOCKS, [true, false]),
        (role::DECODE_ACTIVATION, PLAN_INT16, [false, true]),
    ] {
        let asked = |requirement, encoding, parameters| {
            plan_with(&[Role::request(role, requirement, encoding, parameters)])
        };
        let coded = |plan: &[Role]| {
            let answers = resolve_plan(plan, RTX_3090).unwrap();
            let seat = seat_plan(NanoSeatPlaces::alone(BLOCK), (&answers, RTX_3090), None);
            (answers[2], [seat.coded_prompt, seat.coded_turns])
        };
        for requirement in [Role::REQUIRED, Role::PREFERRED] {
            let (answer, computed) = coded(&asked(requirement, encoding, [0; 4]));
            assert_eq!(computed, own);
            assert_eq!(answer.reason, Role::REASON_HONOURED);
            assert_eq!((answer.encoding, answer.parameters), (encoding, [0; 4]));
            let exact = coded(&asked(requirement, Role::NATIVE, [0; 4]));
            assert_eq!(exact.1, [false; 2]);
        }
        // a scale of another block, or the other road's codes
        let other = PLAN_Q8_BLOCKS + PLAN_INT16 - encoding;
        for (encoding, parameters) in [
            (encoding, [1, 0, 0, 0]),
            (encoding, [0, 1, 0, 0]),
            (other, [0; 4]),
        ] {
            resolve_plan(&asked(Role::REQUIRED, encoding, parameters), RTX_3090).unwrap_err();
            let (answer, computed) = coded(&asked(Role::PREFERRED, encoding, parameters));
            assert_eq!(computed, [false; 2]);
            assert_eq!(answer.reason, Role::REASON_NOT_COMPUTED);
        }
    }
    let answers = resolve_plan(&plan_with(&[]), RTX_3090).unwrap();
    let seat = seat_plan(NanoSeatPlaces::alone(BLOCK), (&answers, RTX_3090), None);
    assert_eq!([seat.coded_prompt, seat.coded_turns], [false; 2]);
}

/// **No load rounds a prompt yet, and each request is told so**: a required one by name, and a preferred one by the exact plan that it
/// gets, before any weight is known. Both answers are those of every card and every file, the release among them.
#[test]
fn a_rounded_prompt_is_refused_by_name_or_answered_exact() {
    let rounded =
        |need, parameters| Role::request(role::PROMPT_ACTIVATION, need, PLAN_BF16, parameters);
    let one = [1, 0, 0, 0];
    let file = crate::nano_arena::raw_tests::made_manifest(30);
    for target in [Some((12, 1)), RTX_3090, Some((8, 9)), None] {
        let required = plan_with(&[rounded(Role::REQUIRED, one)]);
        let preferred = plan_with(&[rounded(Role::PREFERRED, one)]);
        for integrated in [false, true] {
            let why = resolve_working_set(&required, target, integrated).unwrap_err();
            assert_eq!(why, NO_ROUNDED_PROMPT);
            let own = resolve_working_set(&preferred, target, integrated).unwrap()[2];
            assert_eq!((own.encoding, own.parameters), (Role::NATIVE, [0; 4]));
            assert_eq!(own.reason, Role::REASON_NOT_COMPUTED);
        }
        let load = CudaNanoLoad::default();
        assert_eq!(
            load.resolve(&file, &required, target).unwrap_err(),
            NO_ROUNDED_PROMPT
        );
        let answers = load.resolve(&file, &preferred, target).unwrap();
        assert_eq!(answers[2].reason, Role::REASON_NOT_COMPUTED);
        let seat = seat_plan(NanoSeatPlaces::alone(BLOCK), (&answers, target), None);
        assert_eq!([seat.coded_prompt, seat.coded_turns], [false; 2]);
        // the same encoding with other words is another request
        for parameters in [[0; 4], [2, 0, 0, 0], [1, 1, 0, 0]] {
            let other = plan_with(&[rounded(Role::REQUIRED, parameters)]);
            let why = resolve_plan(&other, target).unwrap_err();
            assert!(why.contains("with parameters"), "{why}");
        }
    }
    let group = resolve_group_plan(&file, &plan_with(&[rounded(Role::REQUIRED, one)]));
    assert_eq!(group.unwrap_err(), NO_ROUNDED_PROMPT);
    let group = resolve_group_plan(&file, &plan_with(&[rounded(Role::PREFERRED, one)])).unwrap();
    assert_eq!(group[2].reason, Role::REASON_NOT_COMPUTED);
}

/// **A lone prompt's run has the blocks of the word its plan offers**, and one block where the plan offers none or spans cards.
///
/// **Mutation caught:** a run as wide as the widest word whatever the plan offers, whose scratch no price has room for; or a
/// word that the sealed model does not name, so that the host runs the blocks one by one.
#[test]
fn a_run_is_as_wide_as_the_word_its_plan_offers() {
    for (offered, own) in [(8_192, 4), (4_096, 2), (0, 1)] {
        let pass = Role::request(
            role::PROMPT_PASS,
            Role::PREFERRED,
            Role::NATIVE,
            [2_048, 0, offered, 0],
        );
        let answers = resolve_plan(&plan_with(&[pass]), Some((12, 1))).unwrap();
        let slices = |ends| {
            seat_plan(
                NanoSeatPlaces::alone(BLOCK),
                (&answers, Some((12, 1))),
                ends,
            )
            .slices
        };
        assert_eq!([slices(None), slices(Some(&[20, 52][..]))], [own, 1]);
        // the sealed model names the word it holds, which the host's rules read
        assert_eq!(run_rows(slices(None)), offered);
    }
    let answers = resolve_plan(&plan_with(&[]), Some((12, 1))).unwrap();
    assert_eq!(
        seat_plan(
            NanoSeatPlaces::alone(BLOCK),
            (&answers, Some((12, 1))),
            None
        )
        .slices,
        1
    );
}

/// **A plan's answers name what the file has.** The BF16 trunk of the release has no program over codes and no copy: of its
/// plan the experts' codes stand, the copy is not in the model, and a required one is refused. The same plan over a `Q8_0` trunk
/// keeps every answer.
///
/// **Mutation caught:** the copy answered as computed from the plan alone, which reported one that the load never made.
#[test]
fn a_raw_trunk_is_never_answered_with_a_copy_or_with_codes_it_does_not_read() {
    use tenta_model_formats::QuantizationType;
    let of = |kind: QuantizationType| {
        let manifest = crate::nano_arena::raw_tests::made_manifest(kind.ggml_type());
        let coded = NanoCodeReach::of(&manifest.tensors);
        (manifest, coded)
    };
    let [raw, blocks] = [QuantizationType::Bf16, QuantizationType::Q8_0].map(of);
    assert_eq!((raw.1.projections, raw.1.spans, raw.1.turns), (0, 0, 0));
    assert_eq!(raw.1.experts, 28);
    assert!(blocks.1.projections >= blocks.1.spans && blocks.1.spans > 0);
    assert_eq!(blocks.1.experts, 28);

    let prompt = |need| Role::request(role::PROMPT_ACTIVATION, need, PLAN_Q8_BLOCKS, [0; 4]);
    let copied = [u64::from(PLAN_Q8_BLOCKS), role::WEIGHT_COPY_PROMPT, 0, 0];
    let copy = |need| Role::request(role::WEIGHT_COPY, need, PLAN_Q8_BLOCKS, copied);
    let turns = |need| Role::request(role::DECODE_ACTIVATION, need, PLAN_INT16, [0; 4]);
    let gb10 = Some((12, 1));
    let load = CudaNanoLoad::default();
    let answer = |file: &ExecutionManifest, more: &[Role], target| {
        let answers = load.resolve(file, &plan_with(more), target)?;
        Ok::<_, String>(answers[2..].to_vec())
    };
    let words = |file: &(ExecutionManifest, NanoCodeReach), more: &[Role], target| {
        let mut load = CudaNanoLoad::default();
        let answers = load.resolve(&file.0, &plan_with(more), target).unwrap();
        load.plan(&answers);
        let seat = seat_plan(NanoSeatPlaces::alone(BLOCK), (&answers, target), None);
        assert_eq!(seat.copies.spans, load.copies_spans());
        let held = NanoHolding::of(&file.0, &seat, (&[u64::MAX], u64::MAX)).unwrap()[0];
        let target = target.and_then(|c| crate::engine::target_of_capability(c).ok());
        activation_words((&held, load.copies_spans()), &file.1, target)
    };

    let preferred = [prompt(Role::PREFERRED), copy(Role::PREFERRED)];
    for target in [gb10, RTX_3090] {
        let own = answer(&raw.0, &preferred, target).unwrap();
        assert_eq!(
            (own[0].encoding, own[0].reason),
            (PLAN_Q8_BLOCKS, Role::REASON_HONOURED)
        );
        assert_eq!((own[1].encoding, own[1].parameters), (Role::NATIVE, [0; 4]));
        assert_eq!(own[1].reason, Role::REASON_NOT_IN_MODEL);
        let required = [prompt(Role::PREFERRED), copy(Role::REQUIRED)];
        let why = answer(&raw.0, &required, target).unwrap_err();
        assert!(why.contains("weight-copy"), "{why}");
        assert_eq!(
            words(&raw, &preferred, target),
            ("int8-experts", "exact", 0)
        );

        let own = answer(&blocks.0, &required, target).unwrap();
        assert!(own.iter().all(|own| own.reason == Role::REASON_HONOURED));
        assert_eq!(own[1].parameters, copied);
        let said = words(&blocks, &preferred, target);
        assert_eq!(said, ("int8", "exact", blocks.1.spans));
    }
    // only the RTX cards read a decode row's experts in codes
    let turns = [turns(Role::REQUIRED)];
    assert_eq!(words(&raw, &turns, RTX_3090), ("exact", "int16-experts", 0));
    assert!(
        answer(&raw.0, &turns, gb10)
            .unwrap_err()
            .contains("decode-activation")
    );
    assert_eq!(words(&blocks, &turns, RTX_3090), ("exact", "int16", 0));
    assert_eq!(
        words(&blocks, &turns, gb10),
        ("exact", "int16-projections", 0)
    );
    assert_eq!(words(&raw, &[], gb10), ("exact", "exact", 0));
}

/// Only the GB10 keeps copies turned by columns, for decode rows whose products are exact.
#[test]
fn the_turned_copies_are_those_of_exact_decode_rows_on_the_gb10() {
    let codes = Role::request(role::DECODE_ACTIVATION, Role::REQUIRED, PLAN_INT16, [0; 4]);
    for (target, plan, own) in [
        (Some((12, 1)), plan_with(&[]), true),
        (Some((12, 1)), plan_with(&[codes]), false),
        (RTX_3090, plan_with(&[]), false),
        (None, plan_with(&[]), false),
    ] {
        let answers = resolve_plan(&plan, target).unwrap();
        let seat = seat_plan(NanoSeatPlaces::alone(BLOCK), (&answers, target), None);
        assert_eq!(seat.copies.turned, own, "{target:?}");
    }
}

/// The GB10 and a target nobody measured decode over 16-bit codes only where the plan requires them. A prompt has no such
/// choice.
#[test]
fn a_preferred_code_of_a_decode_row_is_taken_where_it_gains() {
    for (target, gains) in [
        (RTX_3090, true),
        (Some((8, 9)), true),
        (Some((12, 1)), false),
        (Some((10, 0)), false),
        (None, false),
    ] {
        for (role, encoding, preferred) in [
            (role::DECODE_ACTIVATION, PLAN_INT16, gains),
            (role::PROMPT_ACTIVATION, PLAN_Q8_BLOCKS, true),
        ] {
            for (requirement, taken) in [(Role::REQUIRED, true), (Role::PREFERRED, preferred)] {
                let entry = Role::request(role, requirement, encoding, [0; 4]);
                let answer = resolve_plan(&plan_with(&[entry]), target).unwrap()[2];
                let expected = match taken {
                    true => (encoding, Role::REASON_HONOURED),
                    false => (Role::NATIVE, Role::REASON_NOT_COMPUTED),
                };
                assert_eq!((answer.encoding, answer.reason), expected, "{target:?}");
            }
        }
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

/// **Mutation caught.** Leaving [`FIRST_PASSES`] out of the price, pricing one target's figure on another, or one figure for
/// a stage of any length.
#[test]
fn what_the_driver_takes_behind_the_load_is_priced_by_target_and_layers() {
    let (rtx, spark) = (Some((8, 6)), Some((12, 1)));
    for (target, layers, mib) in [(rtx, 10, 80), (rtx, 21, 168), (spark, LAYERS.len(), 136)] {
        let kept = crate::plugin::runtime_overhead::runtime_overhead_bytes(target);
        assert_eq!(code_bytes(target, layers), [kept + (mib << 20)]);
    }
    assert!(code_bytes(Some((8, 0)), LAYERS.len()).is_empty());
    assert!(code_bytes(None, LAYERS.len()).is_empty());
}

/// A seat is published at every other end of a cache block, and the host is told that a prompt may be cut there and that one
/// place inside it is kept.
#[test]
fn a_seat_is_published_at_every_other_block() {
    use tenta_device::plugin::repr::SnapshotStoreRepr as Store;
    let engine = CudaNanoEngine::on_no_card();
    let store = crate::plugin::sharing::PrefixShares::default().store(&engine);
    assert_eq!(
        (store.grid_positions, store.flags, store.residence),
        (
            32,
            Store::FLAG_STANDING_CUT_EXACT | Store::FLAG_IN_PASS_SNAPSHOTS,
            Store::RESIDENCE_HOST
        )
    );
    assert!(store.grid_positions.is_multiple_of(BLOCK as u64));
}

/// The host hears of a span whose stage failed: every word that asks the engine finds it lost, with the failure that ended it.
#[test]
fn a_span_that_failed_is_told_to_the_host() {
    use crate::plugin::serving::StepEngine;
    use crate::plugin::span::NvidiaResidentEngine;
    let engine = CudaNanoEngine::on_no_card();
    let NanoCards::Layers(span) = &engine.span else {
        unreachable!()
    };
    assert_eq!(engine.lost(), None);
    span.fail();
    let engine = NvidiaResidentEngine::Nano(Box::new(engine));
    let lost = StepEngine::lost(&engine);
    assert_eq!(lost.as_deref(), Some("a stage that a test failed"));
}

/// **A seat that lost its numbers is published on no road.** To the prefix cache it is a miss that takes neither a page nor a block,
/// whether the store has page-locked pages or none, and whoever asks the engine for the state itself is refused by name on the queued
/// road and on the one that waits. The page that was offered stays as it was and takes the next seat's state, from which another seat
/// goes on.
///
/// **Mutation caught:** a state that leaves before the words of its rows are read, or a refusal behind which the waiting road is tried.
#[cfg(any(target_os = "linux", target_os = "windows"))]
#[test]
#[ignore = "opens card 0 and makes a whole target in its memory (59 GB)"]
fn a_seat_without_numbers_is_published_on_no_road() {
    use crate::nano_cards::NANO_ROAD_REFUSED;
    use crate::plugin::seats::NvidiaSeatPool;
    use crate::plugin::serving::{engine_failed, take_interior_page, take_page};
    use crate::plugin::sharing::PrefixShares;
    use tenta_device::plugin::repr::{
        ModelHandle, PrefixShareRepr, SecurityEnvelope, WorkspaceHandle,
    };
    const AT: usize = 1056;
    const LONG: usize = 2100;
    let Some((mut span, count)) = crate::nano_arena::raw_tests::on_a_card::rounded_target() else {
        return;
    };
    let card = Arc::clone(span.card(0).unwrap());
    let halves = [tenta_quant::f32_to_fp16(f32::INFINITY).to_le_bytes(); 3072];
    let row = card.alloc(2 * 3072).unwrap();
    row.write(halves.as_flattened()).unwrap();
    let mut seats = NvidiaSeatPool::new(count, 4096, count * 256, 1).unwrap();
    // two seats that end at the boundary and two that pass it, the second of each with a row of no numbers
    let ends = [AT, AT, LONG, LONG];
    for (seat, end) in ends.into_iter().enumerate() {
        assert_eq!(seats.reserve(seat, end).unwrap(), None);
        seats.map_and_row(seat, end).unwrap();
        let blocks = seats.blocks_of(seat, end.div_ceil(BLOCK)).unwrap();
        span.place_seat(seat, &blocks).unwrap();
        span.reset(seat).unwrap();
        span.keeps_at(seat, (end > AT).then_some(AT));
        let token = |at: usize| (1000 + (at + 977 * seat) * 7919 % 90_000) as u32;
        let mut tokens: Vec<_> = (0..end).map(|at| RowToken::Id(token(at))).collect();
        if seat % 2 == 1 {
            tokens[AT - 1] = RowToken::Placed(row.address());
        }
        let chunk = crate::nano_arena::SeatRows {
            seat,
            tokens: &tokens,
        };
        assert!(!span.prompt(&[chunk], &[], None).unwrap());
        seats.set_held(seat, end);
    }
    let mut engine = CudaNanoEngine::of_span(span, count);
    engine.limits.pool_blocks = count * 256;
    let bytes = engine.snapshot_page_bytes();
    let share = |slot: usize, handle: u64| PrefixShareRepr {
        struct_size: std::mem::size_of::<PrefixShareRepr>(),
        security: SecurityEnvelope {
            security_context: 1,
            tenant: 1,
        },
        device_incarnation: 1,
        model: ModelHandle::new(1, 1),
        workspace: WorkspaceHandle::new(1, 1),
        slot: slot as u32,
        scope: PrefixShareRepr::SCOPE_TENANT,
        handle,
        positions: AT as u64,
        owner_tenant: 1,
        owner_context: 1,
    };
    for pinned in [true, false] {
        let mut shares = PrefixShares::default();
        shares.set_budget(2 * bytes).unwrap();
        if pinned {
            shares.prepare_pool(&engine);
            assert_eq!(shares.filled().unwrap().registered, 2);
        }
        let free = seats.free_blocks();
        for turn in 0..3 {
            for sick in [1, 3] {
                let own = share(sick, 10 * turn + sick as u64);
                assert_eq!(shares.publish(&mut seats, &engine, &own).unwrap(), 0);
                assert!(shares.page_spot(own.handle).is_err());
            }
        }
        assert_eq!((shares.store(&engine).held, seats.free_blocks()), (0, free));
        // the budget still has both of its pages
        for (seat, to) in [(0, 4), (2, 5)] {
            let own = share(seat, 100 + seat as u64);
            assert_eq!(shares.publish(&mut seats, &engine, &own).unwrap(), 1);
            let locked = shares.page_spot(own.handle).is_ok();
            assert_eq!(locked, pinned, "the road of seat {seat}");
            let state = match seat {
                0 => take_page(&engine, seat).unwrap(),
                _ => take_interior_page(&engine, seat, AT as u32, AT as u64).unwrap(),
            };
            let other = PrefixShareRepr {
                slot: to as u32,
                ..own
            };
            let attached = shares.attach(&mut seats, &mut engine, &other, |_, _| Ok(()));
            assert_eq!(attached.unwrap(), AT as u64);
            assert!(take_page(&engine, to).unwrap() == state, "seat {to}");
            assert_eq!(shares.drop_handle(&mut seats, &own).unwrap(), 1);
            seats.release(to).unwrap();
        }
    }
    let mut page = card.alloc_pinned(bytes as usize).unwrap();
    page.as_mut_slice().fill(0xa5);
    let page = Arc::new(page);
    let refused = [
        engine.snapshot_slot_async(1, &page).err(),
        engine.snapshot_slot_async(3, &page).err(),
        engine.snapshot_interior_async(3, AT as u32, &page).err(),
        take_page(&engine, 1).err(),
        take_page(&engine, 3).err(),
        take_interior_page(&engine, 3, AT as u32, AT as u64).err(),
    ];
    for (road, why) in refused.into_iter().enumerate() {
        let why = why.unwrap_or_else(|| panic!("road {road} copied a state"));
        assert!(why.0.starts_with(NANO_ROAD_REFUSED), "{}", why.0);
        let crossed = engine_failed("engine-snapshot-slot")(why);
        assert!(matches!(crossed, NvidiaRefusal::NotComputed(_)));
    }
    card.synchronize().unwrap();
    assert!(page.as_slice().iter().all(|&byte| byte == 0xa5));
    let copy = engine.snapshot_slot_async(0, &page).unwrap();
    let Some(SnapshotCopy::Nano(copy)) = copy else {
        unreachable!()
    };
    copy.wait().unwrap();
    assert!(page.as_slice() == take_page(&engine, 0).unwrap());
    assert_eq!(engine.lost(), None);
}

/// **A seat that lost its numbers leaves by no word of the adapter**, asked right behind its prompt, before the words of its rows
/// are read. The served model is the one that the host's words reach.
///
/// - **An image of a seat** is a miss for every seat of this model, at the query: no window is read, and a window that is asked for
///   all the same stays as it was. So no piece of one can be seen.
/// - **A parked copy** is refused by name. No byte of the store is written, no handle has a copy, and the seat stays as it stood
///   with its blocks, which its release gives back.
/// - **The seats beside it** write, are parked and come back: one that waited in host memory goes on with the scores of one that
///   never left. The seat id of the sick one serves the next prompt.
///
/// **Not as it should be yet:** each refusal holds the range that it was given for the store's life, as a copy does that failed on
/// its way. The room that is left is today's, and `RANGES` of it is due.
///
/// **Mutation caught:** a state that leaves before the words of its rows are read, or an image that is answered with a length.
#[cfg(any(target_os = "linux", target_os = "windows"))]
#[test]
#[ignore = "opens card 0 and makes a whole target in its memory (59 GB)"]
fn a_seat_without_numbers_leaves_by_no_word_of_the_adapter() {
    use crate::plugin::serving::ServedModel;
    use crate::plugin::span::NvidiaResidentEngine;
    use crate::plugin::stream_chunk_run_card_tests::chunks_of;
    use tenta_device::plugin::repr::{
        BatchedStepRepr, ModelHandle, SeatContextRepr, SeatImageRepr, SecurityEnvelope,
        WorkspaceHandle,
    };
    type Served = ServedModel<NvidiaResidentEngine>;
    /// The positions of a seat, which end inside a block.
    const LONG: usize = 1050;
    const SEAT_BLOCKS: usize = LONG.div_ceil(BLOCK);
    /// The copies that the store has room for, and the refusals.
    const RANGES: usize = 4;
    const REFUSALS: usize = 2;
    const SICK: u32 = 1;
    let Some((span, count)) = crate::nano_arena::raw_tests::on_a_card::rounded_target() else {
        return;
    };
    let card = Arc::clone(span.card(0).unwrap());
    let halves = [tenta_quant::f32_to_fp16(f32::INFINITY).to_le_bytes(); 3072];
    let row = card.alloc(2 * 3072).unwrap();
    row.write(halves.as_flattened()).unwrap();
    let mut engine = CudaNanoEngine::of_span(span, count);
    let limits = EngineLimits {
        pool_blocks: count * 256,
        max_blocks: 256,
        ..engine.limits
    };
    engine.limits = limits;
    let shape = engine_shape(&ModelShapeRepr::nemochonk_nano()).unwrap();
    let engine = NvidiaResidentEngine::Nano(Box::new(engine));
    let mut served = ServedModel::new(engine, &shape, &limits).unwrap();
    fn nano(served: &mut Served) -> &mut CudaNanoEngine {
        let NvidiaResidentEngine::Nano(engine) = served.engine_mut() else {
            unreachable!()
        };
        engine
    }
    let token = |at: usize| (1000 + at * 7919 % 90_000) as u32;
    let text: Vec<u32> = (0..LONG).map(token).collect();
    let prompt = |served: &mut Served, slot: u32| {
        let promise = served.reserve_seat(slot, 4096).unwrap();
        assert_eq!(promise.granted, 1);
        let word = chunks_of(slot, &text, 0, &[LONG], false, 4096);
        served.prefill_rows(&word, &mut []).unwrap();
    };
    let step = |served: &mut Served, slot: u32, at: usize| -> Vec<u32> {
        let step = BatchedStepRepr {
            struct_size: std::mem::size_of::<BatchedStepRepr>(),
            slot,
            token: token(at),
            position: at as u64,
        };
        let bytes = served.row_bytes();
        let row = served.decode_batched(&[step], &mut [0], bytes).unwrap();
        assert!(row.iter().all(|score| score.is_finite()), "seat {slot}");
        row.iter().map(|score| score.to_bits()).collect()
    };

    for slot in 0..5 {
        assert_eq!(served.acquire_seat().unwrap().seat, slot);
    }
    let one = nano(&mut served).seat_bytes(SEAT_BLOCKS);
    let budget = RANGES as u64 * one;
    served.set_prefix_store_budget(0, budget).unwrap();
    let store = nano(&mut served).store.as_mut().unwrap();
    Arc::get_mut(store).unwrap().as_mut_slice().fill(0xa5);
    for slot in [0, 2] {
        prompt(&mut served, slot);
    }
    nano(&mut served).placed = vec![PlacedRow {
        slot: SICK,
        position: LONG as u32 - 3,
        at: row.address(),
    }];
    let free = served.seats().free_blocks();
    prompt(&mut served, SICK);
    nano(&mut served).placed.clear();
    let taken = free - served.seats().free_blocks();
    let blocks = served.seats().blocks_of(1, SEAT_BLOCKS).unwrap();

    // the words of a parked copy, the first of them before anybody has read what the rows raised
    for refusal in 0..REFUSALS {
        let refused = served.park_prefix(SICK, LONG as u64, 10 + refusal as u64);
        let Err(NvidiaRefusal::NotComputed(why)) = refused else {
            panic!("{refused:?}")
        };
        assert!(why.starts_with(crate::nano_cards::NANO_ROAD_REFUSED));
        let handle = 10 + refusal as u64;
        assert_eq!(served.unpark_prefix(4, handle).unwrap(), 0);
        assert!(!served.drop_parked_prefix(SICK, handle).unwrap());
        assert_eq!(served.seats().held(1), LONG);
        assert_eq!(served.seats().blocks_of(1, SEAT_BLOCKS).unwrap(), blocks);
    }
    card.synchronize().unwrap();
    let store = Arc::clone(nano(&mut served).store.as_ref().unwrap());
    assert!(store.as_slice().iter().all(|&byte| byte == 0xa5));

    // the words of an image, for the sick seat and for one that is well
    let limits = served.seat_image_limits(0).unwrap();
    assert_eq!(limits.max_image_bytes, 0, "the host asks for none");
    let bare = one + 192;
    let mut window = vec![0xa5_u8; 4096];
    for slot in [SICK, 0] {
        let mut image = SeatImageRepr {
            struct_size: std::mem::size_of::<SeatImageRepr>(),
            seat: SeatContextRepr {
                struct_size: std::mem::size_of::<SeatContextRepr>(),
                security: SecurityEnvelope {
                    security_context: 1,
                    tenant: 1,
                },
                device_incarnation: 1,
                model: ModelHandle::new(1, 1),
                workspace: WorkspaceHandle::new(1, 1),
                slot,
                waiting: 0,
            },
            start: 0,
            len: LONG as u64,
            offset: 0,
            image_bytes: 0,
            flags: 0,
            reserved: 0,
        };
        assert_eq!(served.export_seat(&image, &mut []).unwrap(), 0);
        image.image_bytes = bare;
        for offset in [0, 192, bare - 4096] {
            image.offset = offset;
            assert_eq!(served.export_seat(&image, &mut window).unwrap(), 0);
        }
        image.offset = 0;
        assert!(served.enqueue_export_seat(&image, &[], 77).is_err());
        assert!(served.poll_transfer(77).is_err(), "no move was begun");
    }
    assert!(window.iter().all(|&byte| byte == 0xa5));

    // the seats beside it: seat 0 waits in host memory and comes back as seat 4, seat 2 stays
    let state = nano(&mut served).snapshot_slot(0).unwrap();
    assert!(served.park_prefix(0, LONG as u64, 20).unwrap());
    let beside = step(&mut served, 2, LONG);
    served.release_seat(0).unwrap();
    assert_eq!(served.reserve_seat(4, 4096).unwrap().granted, 1);
    assert_eq!(served.unpark_prefix(4, 20).unwrap(), LONG as u64);
    assert!(nano(&mut served).snapshot_slot(4).unwrap() == state);
    assert!(step(&mut served, 4, LONG) == beside);
    assert!(step(&mut served, 4, LONG + 1) == step(&mut served, 2, LONG + 1));
    assert!(served.drop_parked_prefix(4, 20).unwrap());

    // the end of the sick seat gives its blocks back, and its id serves the next prompt
    let free = served.seats().free_blocks();
    served.release_seat(SICK).unwrap();
    assert_eq!(served.seats().free_blocks(), free + taken);
    prompt(&mut served, SICK);
    assert!(nano(&mut served).snapshot_slot(1).unwrap() == state);
    let parked = (0..=RANGES as u64).map(|n| served.park_prefix(SICK, LONG as u64, 30 + n));
    let room = parked.filter(|landed| *landed.as_ref().unwrap()).count();
    println!("{room} of {RANGES} ranges are left behind {REFUSALS} refusals");
    assert_eq!(room, RANGES - REFUSALS, "{RANGES} are due");
    assert!(step(&mut served, SICK, LONG) == beside);
    assert_eq!(nano(&mut served).lost(), None);
}
