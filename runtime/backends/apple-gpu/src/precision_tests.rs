// =============================================================================
// File: precision_tests.rs
// Description: The pool block costs of the two cache pairs (fp16/fp16 and fp8-e4m3/fp8-e4m3), and
//              every other pair refused.
// Example: cargo test --release -p tenta-backend-apple-gpu --features apple-gpu precision -- --include-ignored
// =============================================================================

use crate::placement::kv_block_bytes;
use tenta_device::plugin::repr::{KvBlockBytesRepr as Kv, ModelShapeRepr};

/// **A pool block costs, for each pair, what its two planes cost**: half 2 bytes a value; FP8 a byte
/// and a scale a head. Every other pair (four-bit keys included) is refused.
#[test]
fn a_block_costs_what_the_two_planes_of_its_pair_cost() {
    let shape = ModelShapeRepr {
        recurrence_present: 0,
        head_dim: 128,
        kv_elements: 1024,
        ..crate::plugin_tests::qwen35_shape(32, 2_560, 9_216, 16, 4, 32)
    };
    let cost = |keys, values| kv_block_bytes(&shape, keys, values);
    let half = 16 * 1024 * 2;
    let fp16 = cost(Kv::ENCODING_FP16, Kv::ENCODING_FP16).expect("half");
    assert_eq!(
        (fp16.key_bytes_per_block, fp16.value_bytes_per_block),
        (half, half)
    );
    let fp8 = cost(Kv::ENCODING_FP8_E4M3, Kv::ENCODING_FP8_E4M3).expect("fp8");
    assert_eq!(fp8.key_bytes_per_block, 16 * (1024 + 8 * 4));
    assert_eq!(fp8.value_bytes_per_block, fp8.key_bytes_per_block);
    // Pairs no pool is cut in.
    assert!(cost(Kv::ENCODING_INT4, Kv::ENCODING_FP16).is_err());
    assert!(cost(Kv::ENCODING_INT4, Kv::ENCODING_FP8_E4M3).is_err());
    assert!(cost(Kv::ENCODING_FP16, Kv::ENCODING_INT4).is_err());
    assert!(cost(Kv::ENCODING_FP16, Kv::ENCODING_FP8_E4M3).is_err());
    assert!(cost(Kv::ENCODING_INT4, Kv::ENCODING_INT4).is_err());
    let narrow_head = ModelShapeRepr {
        head_dim: 80,
        kv_elements: 640,
        ..shape
    };
    assert!(kv_block_bytes(&narrow_head, Kv::ENCODING_FP8_E4M3, Kv::ENCODING_FP8_E4M3).is_ok());
}

/// **The W8A8 prompt product is an operator's required `int8` prompt activation, on a decoder**
/// (owner decision of 2026-11-09, `--prompt-precision w8a8`): the prompt-activation row advertises
/// the registry's row-major `int8` and the native-only rows do not; a required entry on a hybrid
/// shape turns the product on and the effective plan answers `int8`; a preferred one is answered
/// native (`not-computed`) and leaves it off; a required one on a role that is native only, or on an
/// encoder's shape, is refused by name; no plan leaves it off.
///
/// **Mutation caught:** the row left native only, `int8` advertised on the decode activation, a
/// preferred entry turning the product on, an encoder admitted, or the effective plan answering
/// native while the product runs.
#[test]
fn the_w8a8_prompt_product_is_a_required_int8_entry_on_a_decoder() {
    use crate::precision::{capability_rows, resolve_plan};
    use tenta_core_types::encoding_code::PLAN_INT8;
    use tenta_device::plugin::repr::{PrecisionRoleRepr as Role, precision_role as role};
    let rows = capability_rows();
    let row = |id: u32| *rows.iter().find(|row| row.role == id).expect("a row");
    assert!(row(role::PROMPT_ACTIVATION).computes(PLAN_INT8));
    assert!(row(role::PROMPT_ACTIVATION).computes(Role::NATIVE));
    // the decode's `int8` is Muse Glimmer's per-token road alone (`muse_glimmers_int8_road_is_a_preferred_int8_pair`)
    assert!(row(role::DECODE_ACTIVATION).computes(PLAN_INT8));
    for id in [
        role::WEIGHT_STORAGE,
        role::VOCABULARY_HEAD,
        role::ATTENTION_QK,
        role::ATTENTION_PV,
    ] {
        assert!(!row(id).computes(PLAN_INT8), "role {id} is native only");
    }
    for row in &rows {
        row.admit().expect("a row the host admits");
    }
    let ask = |id: u32, requirement: u32| Role::request(id, requirement, PLAN_INT8, [0; 4]);
    let hybrid = crate::plugin_tests::qwen35_shape(24, 1_024, 3_584, 8, 2, 16);
    let planned = resolve_plan(
        &[ask(role::PROMPT_ACTIVATION, Role::REQUIRED)],
        Some(&hybrid),
    )
    .expect("the W8A8 product on a hybrid shape");
    assert!(planned.prompt_int8);
    assert_eq!(
        (planned.answers[0].encoding, planned.answers[0].reason),
        (PLAN_INT8, Role::REASON_HONOURED)
    );
    let effective = planned.effective(512, crate::precision::PromptProduct::Int8, None);
    let prompt = effective
        .iter()
        .find(|entry| entry.role == role::PROMPT_ACTIVATION)
        .expect("the prompt entry");
    assert_eq!(
        (prompt.encoding, prompt.requirement),
        (PLAN_INT8, Role::REQUIRED)
    );
    let preferred = resolve_plan(
        &[ask(role::PROMPT_ACTIVATION, Role::PREFERRED)],
        Some(&hybrid),
    )
    .expect("a preference is not a requirement");
    assert!(!preferred.prompt_int8);
    assert_eq!(
        (preferred.answers[0].encoding, preferred.answers[0].reason),
        (Role::NATIVE, Role::REASON_NOT_COMPUTED)
    );
    assert!(
        preferred
            .effective(512, crate::precision::PromptProduct::Native, None)
            .iter()
            .all(|entry| entry.encoding != PLAN_INT8)
    );
    assert!(
        resolve_plan(
            &[ask(role::DECODE_ACTIVATION, Role::REQUIRED)],
            Some(&hybrid)
        )
        .is_err()
    );
    let nemotron = ModelShapeRepr {
        layers: 16,
        hidden: 2_048,
        feed_forward: 8_192,
        query_heads: 32,
        kv_heads: 8,
        head_dim: 64,
        rotary_dim: 64,
        kv_elements: 512,
        vocabulary: 128_256,
        context: 131_072,
        rope_base_bits: 500_000.0_f32.to_bits(),
        epsilon_bits: 1.0e-5_f32.to_bits(),
        recurrence_present: 0,
        ..hybrid
    };
    assert!(crate::encoder_layout::EncoderFamily::of(&nemotron).is_some());
    let refused = resolve_plan(
        &[ask(role::PROMPT_ACTIVATION, Role::REQUIRED)],
        Some(&nemotron),
    )
    .expect_err("an encoder computes no W8A8 prompt product");
    assert!(refused.contains("encoder"), "{refused}");
    assert!(
        !resolve_plan(&[], Some(&hybrid))
            .expect("no plan")
            .prompt_int8
    );
}

/// **`pool-accounting` names the one-budget accounting in its one spelling** (ABI 50, ADR-0050
/// amendment of 2026-11-14): the row lists role 18 native with `parameters[0]` exactly 1 and the host
/// admits every row; a required entry `NATIVE` with 1 resolves to one budget, is answered honoured
/// with its 1 echoed and stands in the effective plan as asked, every answer and plan the host's rules
/// admit; a plan that does not name it resolves to the other accounting and its effective plan has no
/// entry for the role (it has no zero); the accounting prices the working set as
/// `PoolMode::OneBudget`, the other as `PoolMode::Seats`, byte for byte.
///
/// **Mutation caught:** the row left out or widened past 1, the entry answered not computed or
/// without its 1, the role written into the effective plan of a load that did not name it, or the
/// accounting dropped from the pool mode.
#[test]
fn the_pool_accounting_role_names_the_one_budget_accounting() {
    use crate::placement::PoolMode;
    use crate::precision::{capability_rows, resolve_plan};
    use tenta_device::plugin::GroupFunction;
    use tenta_device::plugin::repr::{
        PrecisionRoleRepr as Role, admit_effective_plan, admit_precision_answer,
        admit_precision_capabilities, admit_precision_plan, precision_role as role,
    };
    let rows = capability_rows();
    admit_precision_capabilities(&rows).expect("rows the host admits");
    let row = rows
        .iter()
        .find(|row| row.role == role::POOL_ACCOUNTING)
        .expect("the accounting's row");
    assert!(row.computes(Role::NATIVE));
    assert_eq!((row.parameter_min, row.parameter_max), (1, 1));
    let hybrid = crate::plugin_tests::qwen35_shape(24, 1_024, 3_584, 8, 2, 16);
    let accounting = Role::request(
        role::POOL_ACCOUNTING,
        Role::REQUIRED,
        Role::NATIVE,
        [1, 0, 0, 0],
    );
    let plan = [accounting];
    admit_precision_plan(&plan, GroupFunction::SetPrecisionPlan).expect("the host's plan");
    let planned = resolve_plan(&plan, Some(&hybrid)).expect("the one-budget accounting");
    assert!(planned.one_budget);
    assert_eq!(planned.pool_mode(), PoolMode::OneBudget);
    admit_precision_answer(&plan, &planned.answers, GroupFunction::SetPrecisionPlan)
        .expect("an answer the host admits");
    assert_eq!(
        (planned.answers[0].parameters, planned.answers[0].reason),
        ([1, 0, 0, 0], Role::REASON_HONOURED)
    );
    let effective = planned.effective(512, crate::precision::PromptProduct::Native, None);
    admit_effective_plan(&effective, GroupFunction::GetPrecisionPlan).expect("an effective plan");
    let entry = effective
        .iter()
        .find(|entry| entry.role == role::POOL_ACCOUNTING)
        .expect("the accounting's entry");
    assert_eq!(
        (entry.requirement, entry.encoding, entry.parameters),
        (Role::REQUIRED, Role::NATIVE, [1, 0, 0, 0])
    );
    assert_eq!(planned.account_cap, 0, "no cap where the plan names none");
    // **a model's `@budget` caps its own account** (ABI 52, `parameters[1]`): taken and echoed in the effective plan; a
    // parameter past it is refused
    let capped_plan = [Role::request(
        role::POOL_ACCOUNTING,
        Role::REQUIRED,
        Role::NATIVE,
        [1, 6 << 30, 0, 0],
    )];
    admit_precision_plan(&capped_plan, GroupFunction::SetPrecisionPlan).expect("the host's plan");
    let capped = resolve_plan(&capped_plan, Some(&hybrid)).expect("a capped account");
    assert!(capped.one_budget);
    assert_eq!(capped.account_cap, 6 << 30);
    admit_precision_answer(
        &capped_plan,
        &capped.answers,
        GroupFunction::SetPrecisionPlan,
    )
    .expect("an answer the host admits");
    let echoed = capped.effective(512, crate::precision::PromptProduct::Native, None);
    admit_effective_plan(&echoed, GroupFunction::GetPrecisionPlan).expect("an effective plan");
    assert_eq!(
        echoed
            .iter()
            .find(|entry| entry.role == role::POOL_ACCOUNTING)
            .map(|entry| entry.parameters),
        Some([1, 6 << 30, 0, 0]),
        "the cap is echoed"
    );
    assert!(
        resolve_plan(
            &[Role::request(
                role::POOL_ACCOUNTING,
                Role::REQUIRED,
                Role::NATIVE,
                [1, 0, 7, 0],
            )],
            Some(&hybrid),
        )
        .is_err(),
        "a third parameter is refused"
    );
    let other = resolve_plan(&[], Some(&hybrid)).expect("no plan");
    assert!(!other.one_budget);
    assert_eq!(other.pool_mode(), PoolMode::Seats);
    let effective = other.effective(512, crate::precision::PromptProduct::Native, None);
    admit_effective_plan(&effective, GroupFunction::GetPrecisionPlan).expect("an effective plan");
    assert!(
        effective
            .iter()
            .all(|entry| entry.role != role::POOL_ACCOUNTING),
        "no entry for an accounting the plan did not name"
    );
    let priced = |mode| {
        crate::placement::working_set(mode, &hybrid, 1024, 1024, 512, 16_384)
            .expect("a working set")
    };
    assert_eq!(
        priced(other.pool_mode()),
        crate::placement::working_set(
            crate::placement::PoolMode::Seats,
            &hybrid,
            1024,
            1024,
            512,
            16_384
        )
        .expect("the wire")
    );
    assert!(priced(planned.pool_mode()).bytes < priced(other.pool_mode()).bytes);
}

/// **The effective plan answers the code the cache runs, asked or not** (2026-11-19): the host prices a pool block
/// from `get_precision_plan`'s key and value roles at the seal, so a cache that was asked FP8 and runs half precision
/// must not read `NATIVE` there (it would be priced as the FP8 pair). Three cases: nothing asked, FP8 asked and held,
/// FP8 preferred on a shape whose heads cannot hold it; then a mismatched pair, and the engines that cut a
/// half-precision cache whatever a plan asks (an encoder, a speech or voice model, a vision tower). A role that says
/// honoured answers what was asked; a downgrade answers half precision's code at both words, with one reason.
///
/// **Mutation.** Answer `NATIVE` for a half cache in `effective`: the first and the third case fail.
#[test]
fn the_effective_plan_answers_the_code_the_cache_runs() {
    use crate::precision::resolve_plan;
    use tenta_core_types::encoding_code::{PLAN_FP8_E4M3, PLAN_FP16};
    use tenta_device::plugin::repr::{PrecisionRoleRepr as Role, precision_role as role};
    let cache_roles = |plan: &crate::precision::LoadPrecision| -> Vec<u32> {
        plan.effective(512, crate::precision::PromptProduct::Native, None)
            .iter()
            .filter(|entry| matches!(entry.role, role::KV_CACHE_KEY | role::KV_CACHE_VALUE))
            .map(|entry| entry.encoding)
            .collect()
    };
    let fp8 = |requirement: u32| {
        [role::KV_CACHE_KEY, role::KV_CACHE_VALUE]
            .map(|id| Role::request(id, requirement, PLAN_FP8_E4M3, [0; 4]))
    };
    // a head of 128 elements holds the FP8 cache; one of 12 does not
    let holds = ModelShapeRepr {
        recurrence_present: 0,
        head_dim: 128,
        kv_elements: 1024,
        ..crate::plugin_tests::qwen35_shape(32, 2_560, 9_216, 16, 4, 32)
    };
    let cannot = ModelShapeRepr {
        head_dim: 12,
        kv_elements: 96,
        ..holds
    };
    // nothing asked: half precision, by its code
    let unasked = resolve_plan(&[], Some(&holds)).expect("no plan");
    assert_eq!(cache_roles(&unasked), [PLAN_FP16, PLAN_FP16]);
    // FP8 asked and held
    let held = resolve_plan(&fp8(Role::REQUIRED), Some(&holds)).expect("the FP8 cache");
    assert_eq!(cache_roles(&held), [PLAN_FP8_E4M3, PLAN_FP8_E4M3]);
    assert!(
        held.answers.iter().all(
            |answer| (answer.encoding, answer.reason) == (PLAN_FP8_E4M3, Role::REASON_HONOURED)
        )
    );
    // nothing asked: the effective entries are unnamed and honoured
    assert!(
        unasked
            .effective(512, crate::precision::PromptProduct::Native, None)
            .iter()
            .filter(|entry| matches!(entry.role, role::KV_CACHE_KEY | role::KV_CACHE_VALUE))
            .all(
                |entry| (entry.requirement, entry.reason) == (Role::UNNAMED, Role::REASON_HONOURED)
            )
    );
    // FP8 preferred where the heads cannot hold it: both words answer half precision's code, not honoured
    let downgraded = resolve_plan(&fp8(Role::PREFERRED), Some(&cannot)).expect("a preference");
    assert!(
        downgraded.answers.iter().all(
            |answer| (answer.encoding, answer.reason) == (PLAN_FP16, Role::REASON_NOT_IN_MODEL)
        )
    );
    // a pair this backend does not compute as a pair (FP8 keys beside half values), preferred: half precision,
    // the FP8 entry answered not computed with the code that runs, the FP16 entry honoured
    let mismatched = resolve_plan(
        &[
            Role::request(role::KV_CACHE_KEY, Role::PREFERRED, PLAN_FP8_E4M3, [0; 4]),
            Role::request(role::KV_CACHE_VALUE, Role::PREFERRED, PLAN_FP16, [0; 4]),
        ],
        Some(&holds),
    )
    .expect("a preference");
    assert_eq!(
        mismatched
            .answers
            .iter()
            .map(|answer| (answer.encoding, answer.reason))
            .collect::<Vec<_>>(),
        [
            (PLAN_FP16, Role::REASON_NOT_COMPUTED),
            (PLAN_FP16, Role::REASON_HONOURED)
        ]
    );
    assert_eq!(cache_roles(&mismatched), [PLAN_FP16, PLAN_FP16]);
    // **an engine that cuts a half-precision cache whatever a plan asks**: an encoder's shape, and a speech model,
    // a vision tower or a voice by the manifest's schedule class. FP8 preferred answers half precision's code with
    // NOT_IN_MODEL at both words; FP8 required is refused by name
    let encoder = ModelShapeRepr {
        recurrence_present: 0,
        layers: 16,
        hidden: 2048,
        feed_forward: 8192,
        query_heads: 32,
        kv_heads: 8,
        head_dim: 64,
        rotary_dim: 64,
        kv_elements: 512,
        vocabulary: 128_256,
        context: 131_072,
        rope_base_bits: 500_000.0_f32.to_bits(),
        epsilon_bits: 1.0e-5_f32.to_bits(),
        ..holds
    };
    assert!(crate::encoder_layout::EncoderFamily::of(&encoder).is_some());
    assert!(
        crate::placement::CacheKind::Fp8.holds(&encoder),
        "its heads could hold the FP8 cache: the engine is why it runs half precision"
    );
    let side = [
        Some(crate::model_load::SPEECH_SCHEDULE_CLASS),
        Some(crate::model_load::VOICE_SCHEDULE_CLASS),
    ];
    let mixed = Some(tenta_schedule::mixed::SCHEDULE_MIXED);
    for (shape, class) in [(&encoder, None), (&encoder, mixed)]
        .into_iter()
        .chain(side.map(|class| (&holds, class)))
    {
        let half = crate::precision::resolve_plan_of(&fp8(Role::PREFERRED), Some(shape), class)
            .expect("a preference");
        assert!(
            half.answers
                .iter()
                .all(|answer| (answer.encoding, answer.reason)
                    == (PLAN_FP16, Role::REASON_NOT_IN_MODEL)),
            "class {class:?}"
        );
        assert_eq!(cache_roles(&half), [PLAN_FP16, PLAN_FP16]);
        assert!(
            half.effective(512, crate::precision::PromptProduct::Native, None)
                .iter()
                .filter(|entry| matches!(entry.role, role::KV_CACHE_KEY | role::KV_CACHE_VALUE))
                .all(|entry| entry.reason == Role::REASON_NOT_IN_MODEL)
        );
    }
    // required: refused by name, an encoder with or without its class, and a speech model, a tower and a voice
    for (shape, class) in [(&encoder, None), (&encoder, mixed)]
        .into_iter()
        .chain(side.map(|class| (&holds, class)))
    {
        let refused = crate::precision::resolve_plan_of(&fp8(Role::REQUIRED), Some(shape), class)
            .expect_err("a required FP8 cache on an engine that cuts half precision");
        assert!(
            refused.contains("half-precision cache"),
            "{class:?}: {refused}"
        );
    }
    // an encoder family's shape under the dense schedule is a decoder: it takes the FP8 cache
    assert_eq!(
        cache_roles(
            &crate::precision::resolve_plan_of(&fp8(Role::REQUIRED), Some(&encoder), Some(0))
                .expect("a dense decoder")
        ),
        [PLAN_FP8_E4M3, PLAN_FP8_E4M3]
    );
    // a decoder of the dense or the mixed schedule still takes it
    for class in [Some(0), Some(tenta_schedule::mixed::SCHEDULE_MIXED)] {
        assert_eq!(
            cache_roles(
                &crate::precision::resolve_plan_of(&fp8(Role::REQUIRED), Some(&holds), class)
                    .expect("a decoder")
            ),
            [PLAN_FP8_E4M3, PLAN_FP8_E4M3]
        );
    }
    assert_eq!(cache_roles(&downgraded), [PLAN_FP16, PLAN_FP16]);
    // with the reason the load-time answer gave, not a new one
    assert!(
        downgraded
            .effective(512, crate::precision::PromptProduct::Native, None)
            .iter()
            .filter(|entry| matches!(entry.role, role::KV_CACHE_KEY | role::KV_CACHE_VALUE))
            .all(|entry| entry.reason == Role::REASON_NOT_IN_MODEL)
    );
}

/// **The key/value disk tier's role is listed, and held for a model whose seats rewind too** (`kv-disk-store`, ABI 66;
/// ADR-0069 B3 and its amendment of 2026-11-25): every step family that binds the pool's blocks reads a seat on disk
/// through the stream window, so the rows hold role 21; a recurrent model's plan naming it holds its bytes, and so does a
/// model with no recurrence (its steps ask the shared write word first); a plan that names nothing gives no entry.
///
/// **Mutation.** Drop the row: the first assertion fails. Refuse role 21 for a dense model again: the dense plan fails.
#[test]
fn the_kv_disk_store_role_is_listed_and_held_for_a_model_whose_seats_rewind() {
    use crate::precision::{capability_rows, resolve_plan};
    use tenta_device::plugin::GroupFunction;
    use tenta_device::plugin::repr::{
        PrecisionRoleRepr as Role, admit_precision_capabilities, admit_precision_plan,
        precision_role as role,
    };
    let rows = capability_rows();
    admit_precision_capabilities(&rows).expect("rows the host admits");
    assert!(
        rows.iter().any(|row| row.role == role::KV_DISK_STORE),
        "the disk tier's row is listed"
    );
    let hybrid = crate::plugin_tests::qwen35_shape(24, 1_024, 3_584, 8, 2, 16);
    let plan = [Role::request(
        role::KV_DISK_STORE,
        Role::REQUIRED,
        Role::NATIVE,
        [64 << 30, 0, 0, 0],
    )];
    admit_precision_plan(&plan, GroupFunction::SetPrecisionPlan).expect("the host's plan");
    let held = resolve_plan(&plan, Some(&hybrid)).expect("a recurrent model holds a disk tier");
    assert_eq!(held.kv_disk_bytes, Some(64 << 30));
    assert_eq!(
        held.kv_disk_seal,
        role::KV_DISK_SEAL_NONE,
        "unsealed by default"
    );
    // **the seal** (`parameters[1]`, ADR-0050 amendment of 2026-11-23): asked, kept and echoed beside the bytes
    for seal in [role::KV_DISK_SEAL_NONE, role::KV_DISK_SEAL_AES_256_GCM] {
        let asked = [Role::request(
            role::KV_DISK_STORE,
            Role::REQUIRED,
            Role::NATIVE,
            [64 << 30, seal, 0, 0],
        )];
        admit_precision_plan(&asked, GroupFunction::SetPrecisionPlan).expect("the host's plan");
        let held = resolve_plan(&asked, Some(&hybrid)).expect("the seal asked");
        assert_eq!(
            (held.kv_disk_bytes, held.kv_disk_seal),
            (Some(64 << 30), seal)
        );
        let answer = held
            .answers
            .iter()
            .find(|answer| answer.role == role::KV_DISK_STORE)
            .expect("the answer");
        assert!(answer.honoured());
        assert_eq!(
            answer.parameters,
            [64 << 30, seal, 0, 0],
            "the answer echoes both"
        );
        let effective = held
            .effective(512, crate::precision::PromptProduct::Native, None)
            .into_iter()
            .find(|entry| entry.role == role::KV_DISK_STORE)
            .expect("the effective entry");
        assert_eq!(
            effective.parameters,
            [64 << 30, seal, 0, 0],
            "the effective plan echoes both"
        );
    }
    let unknown = [Role::request(
        role::KV_DISK_STORE,
        Role::REQUIRED,
        Role::NATIVE,
        [64 << 30, 2, 0, 0],
    )];
    assert!(
        resolve_plan(&unknown, Some(&hybrid)).is_err(),
        "a seal the amendment does not name is refused"
    );
    let mut dense = hybrid;
    dense.recurrence_present = 0;
    let held =
        resolve_plan(&plan, Some(&dense)).expect("a pool whose seats rewind holds a disk tier");
    assert_eq!(held.kv_disk_bytes, Some(64 << 30));
    let none = resolve_plan(&[], Some(&hybrid)).expect("no plan");
    assert_eq!(none.kv_disk_bytes, None);
    assert!(
        none.effective(512, crate::precision::PromptProduct::Native, None)
            .iter()
            .all(|entry| entry.role != role::KV_DISK_STORE),
        "no entry for a disk tier the plan did not name"
    );
}

/// **A graph load computes one binary16 term an operand, `f32`, or nothing else** (ADR-0050 amendment of 2026-12-01): the
/// speech plans the host sends resolve to their terms; the operand pairs (`FP16` with `parameters[0]` = 0) and any other
/// format are not computed (a required one refused, a preferred one answered `f32`, not computed, which the host admits and
/// pins as `--precision exact`), a binary16 arena (the storage word) is not computed either, a role a graph has no part for is
/// honoured only as `NATIVE`, and the two activation roles name one format.
#[test]
fn a_graph_load_computes_one_operand_term_or_f32_and_nothing_else() {
    use crate::precision::{ONE_OPERAND_TERM, resolve_graph_plan};
    let resolve_graph_plan_on = |plan: &[Role]| resolve_graph_plan(plan, true);
    use tenta_core_types::encoding_code::{PLAN_FP16, PLAN_INT8};
    use tenta_device::plugin::repr::{PrecisionRoleRepr as Role, precision_role as role};
    let both = |requirement: u32, encoding: u32, terms: u64| {
        [role::PROMPT_ACTIVATION, role::DECODE_ACTIVATION]
            .map(|which| Role::request(which, requirement, encoding, [terms, 0, 0, 0]))
    };
    let honoured = |answers: &[Role]| answers.iter().all(|a| a.reason == Role::REASON_HONOURED);
    // The host's three speech plans.
    for requirement in [Role::PREFERRED, Role::REQUIRED] {
        let (terms, answers) =
            resolve_graph_plan_on(&both(requirement, PLAN_FP16, 1)).expect("one term");
        assert_eq!(terms, ONE_OPERAND_TERM);
        assert!(honoured(&answers));
        assert_eq!(
            (answers[0].encoding, answers[0].parameters[0]),
            (PLAN_FP16, 1)
        );
        let (terms, answers) = resolve_graph_plan_on(&both(requirement, 0, 0)).expect("f32");
        assert_eq!(terms, 0);
        assert!(honoured(&answers));
    }
    assert_eq!(resolve_graph_plan_on(&[]).expect("no plan").0, 0);
    // The pairs and other formats: refused where required, f32 (not computed) where preferred, the operands as they are. The
    // host admits that answer, and its pin is `--precision exact`'s, whose bits it computes.
    let exact = both(Role::REQUIRED, 0, 0);
    let (_, exact_answers) = resolve_graph_plan_on(&exact).expect("exact");
    let pin_of = |answers: &[Role]| {
        tenta_serving::composition::graph_conv_configuration(
            &tenta_core_types::ContentHash::new(
                tenta_core_types::SchemaId::new("a-graph", 1).expect("schema"),
                [7; 32],
            ),
            answers,
        )
        .expect("pin")
    };
    for (encoding, terms) in [(PLAN_FP16, 0), (PLAN_FP16, 2), (PLAN_INT8, 0)] {
        assert!(resolve_graph_plan_on(&both(Role::REQUIRED, encoding, terms)).is_err());
        let asked = both(Role::PREFERRED, encoding, terms);
        let (got, answers) = resolve_graph_plan_on(&asked).expect("preferred");
        assert_eq!(got, 0, "encoding {encoding} terms {terms}");
        assert!(answers.iter().all(
            |a| (a.encoding, a.parameters, a.reason) == (0, [0; 4], Role::REASON_NOT_COMPUTED)
        ));
        assert_eq!(
            tenta_device::plugin::repr::admit_precision_answer(
                &asked,
                &answers,
                tenta_device::plugin::groups::GroupFunction::SetPrecisionPlan
            ),
            Ok(())
        );
        assert_eq!(pin_of(&answers), pin_of(&exact_answers));
    }
    // A preferred pair decides nothing: beside a computed one term (preferred or required, in either order) the pass is one term
    // and the pair is answered NATIVE, not computed.
    let pair_then_one = [
        Role::request(role::PROMPT_ACTIVATION, Role::PREFERRED, PLAN_FP16, [0; 4]),
        Role::request(
            role::DECODE_ACTIVATION,
            Role::PREFERRED,
            PLAN_FP16,
            [1, 0, 0, 0],
        ),
    ];
    let one_then_pair = [
        Role::request(
            role::PROMPT_ACTIVATION,
            Role::PREFERRED,
            PLAN_FP16,
            [1, 0, 0, 0],
        ),
        Role::request(role::DECODE_ACTIVATION, Role::PREFERRED, PLAN_FP16, [0; 4]),
    ];
    let pair_then_required_one = [
        pair_then_one[0],
        Role::request(
            role::DECODE_ACTIVATION,
            Role::REQUIRED,
            PLAN_FP16,
            [1, 0, 0, 0],
        ),
    ];
    for (plan, pair) in [
        (&pair_then_one, 0),
        (&one_then_pair, 1),
        (&pair_then_required_one, 0),
    ] {
        let (terms, answers) = resolve_graph_plan_on(plan).expect("the pass is one term");
        assert_eq!(terms, ONE_OPERAND_TERM);
        assert_eq!(
            (answers[pair].encoding, answers[pair].reason),
            (Role::NATIVE, Role::REASON_NOT_COMPUTED)
        );
        assert_eq!(answers[1 - pair].reason, Role::REASON_HONOURED);
        assert_eq!(
            tenta_device::plugin::repr::admit_precision_answer(
                plan,
                &answers,
                tenta_device::plugin::groups::GroupFunction::SetPrecisionPlan
            ),
            Ok(())
        );
    }
    // One format for the two roles: a preferred second one that differs is coupled, a required one refused.
    let mixed = [
        Role::request(
            role::PROMPT_ACTIVATION,
            Role::PREFERRED,
            PLAN_FP16,
            [1, 0, 0, 0],
        ),
        Role::request(role::DECODE_ACTIVATION, Role::PREFERRED, 0, [0; 4]),
    ];
    let (terms, answers) = resolve_graph_plan_on(&mixed).expect("coupled");
    assert_eq!(terms, ONE_OPERAND_TERM);
    assert_eq!(answers[1].reason, Role::REASON_COUPLED);
    let mixed_required = [
        mixed[0],
        Role::request(role::DECODE_ACTIVATION, Role::REQUIRED, 0, [0; 4]),
    ];
    assert!(resolve_graph_plan_on(&mixed_required).is_err());
    // A role a graph has no part for: NATIVE only.
    let cache = |encoding, requirement| {
        [Role::request(
            role::KV_CACHE_KEY,
            requirement,
            encoding,
            [0; 4],
        )]
    };
    assert!(honoured(
        &resolve_graph_plan_on(&cache(Role::NATIVE, Role::REQUIRED))
            .expect("native")
            .1
    ));
    assert!(resolve_graph_plan_on(&cache(PLAN_FP16, Role::REQUIRED)).is_err());
    assert_eq!(
        resolve_graph_plan_on(&cache(PLAN_FP16, Role::PREFERRED))
            .expect("preferred")
            .1[0]
            .reason,
        Role::REASON_NOT_IN_MODEL
    );
    // NATIVE and f32 are one format: NATIVE beside one term is coupled, two f32 entries whatever their parameters are one.
    let native_then_one = [
        Role::request(
            role::PROMPT_ACTIVATION,
            Role::PREFERRED,
            Role::NATIVE,
            [0; 4],
        ),
        Role::request(
            role::DECODE_ACTIVATION,
            Role::PREFERRED,
            PLAN_FP16,
            [1, 0, 0, 0],
        ),
    ];
    let (terms, answers) = resolve_graph_plan_on(&native_then_one).expect("coupled");
    assert_eq!(terms, 0);
    assert_eq!(
        (answers[0].reason, answers[1].reason),
        (Role::REASON_HONOURED, Role::REASON_COUPLED)
    );
    let f32_twice = [
        Role::request(role::PROMPT_ACTIVATION, Role::REQUIRED, 0, [0; 4]),
        Role::request(role::DECODE_ACTIVATION, Role::REQUIRED, 0, [7, 0, 0, 0]),
    ];
    assert!(honoured(
        &resolve_graph_plan_on(&f32_twice).expect("one format").1
    ));
    // A device whose one-term library did not compile computes no term: refused where required, f32 where preferred.
    assert!(resolve_graph_plan(&both(Role::REQUIRED, PLAN_FP16, 1), false).is_err());
    let (terms, answers) =
        resolve_graph_plan(&both(Role::PREFERRED, PLAN_FP16, 1), false).expect("preferred");
    assert_eq!(terms, 0);
    assert!(answers.iter().all(|a| (a.encoding, a.parameters, a.reason)
        == (0, [0; 4], Role::REASON_NOT_COMPUTED)));
    // The storage word (ADR-0050 amendment of 2026-12-02): a binary16 arena is not computed here, so it is never echoed as honoured:
    // refused where required, `f32` not computed where preferred.
    let stored = |requirement: u32| {
        [role::PROMPT_ACTIVATION, role::DECODE_ACTIVATION]
            .map(|which| Role::request(which, requirement, PLAN_FP16, [1, 1, 0, 0]))
    };
    assert!(resolve_graph_plan_on(&stored(Role::REQUIRED)).is_err());
    // the Conv a half storage starts at (the amendment of 2026-12-04) stands only beside storage 1: refused where required
    for terms in [0, 1] {
        let from = [role::PROMPT_ACTIVATION, role::DECODE_ACTIVATION]
            .map(|which| Role::request(which, Role::REQUIRED, PLAN_FP16, [terms, 1, 34, 0]));
        let refusal = resolve_graph_plan_on(&from).expect_err("the Conv is not computed");
        assert!(refusal.contains("prompt-activation"), "{refusal}");
    }
    let (terms, answers) = resolve_graph_plan_on(&stored(Role::PREFERRED)).expect("preferred");
    assert_eq!(terms, 0);
    assert!(answers.iter().all(|a| (a.encoding, a.parameters, a.reason)
        == (0, [0; 4], Role::REASON_NOT_COMPUTED)));
    assert!(crate::precision::asks_one_term(&both(
        Role::PREFERRED,
        PLAN_FP16,
        1
    )));
    assert!(!crate::precision::asks_one_term(&both(
        Role::PREFERRED,
        PLAN_FP16,
        0
    )));
    // A role no one knows.
    assert!(resolve_graph_plan_on(&[Role::request(9_999, Role::REQUIRED, 0, [0; 4])]).is_err());
    assert_eq!(
        resolve_graph_plan_on(&[Role::request(9_999, Role::PREFERRED, 0, [0; 4])])
            .expect("unknown")
            .1[0]
            .reason,
        Role::REASON_UNKNOWN_ROLE
    );
}

/// **Gemma 4's plan admits the W8A8 prompt product and the disk tier it reads**: a required W8A8 prompt product resolves
/// on every closed Gemma 4 text shape, its prompt activation `int8` (the program rewrites its `Q4_0` planes,
/// `engine::gemma4::gemma4_i8_candidates`); a key/value disk tier is honoured (its pass reads the stream window,
/// `kv_stream::encode_gemma4_attention`); a plan naming neither resolves.
///
/// A preferred `int8` entry (the model's default where the host's table lists its layout) is honoured on Gemma 4 alone (a
/// hybrid's preferred entry stays native, `the_w8a8_prompt_product_is_a_required_int8_entry_on_a_decoder`'s cell).
///
/// **Mutation.** Refuse the W8A8 plan for Gemma 4 in `resolve_plan_of`: its resolution errs and this fails. Drop
/// `preferred_on_gemma4`: the preferred answer is native and this fails.
#[test]
fn gemma4_admits_the_w8a8_prompt_and_the_disk_tier_in_its_plan() {
    use crate::precision::resolve_plan;
    use tenta_core_types::encoding_code::PLAN_INT8;
    use tenta_device::plugin::repr::{PrecisionRoleRepr as Role, precision_role as role};
    for (shape, _) in tenta_execution_artifact::gemma4_text_shapes().expect("the closed shapes") {
        let repr = crate::placement::shape_repr(&shape);
        let int8 = resolve_plan(
            &[Role::request(
                role::PROMPT_ACTIVATION,
                Role::REQUIRED,
                PLAN_INT8,
                [0; 4],
            )],
            Some(&repr),
        )
        .expect("Gemma 4 computes the W8A8 prompt product");
        assert!(int8.prompt_int8, "the plan's prompt activation is int8");
        assert!(int8.prompt_int8_required);
        // the model's default (the host's table, ADR-0050 amendment of 2026-12-07): a preferred entry is honoured, the
        // effective plan names what the cut engine runs, `not-computed` where it fell back to the half product
        let preferred = resolve_plan(
            &[Role::request(
                role::PROMPT_ACTIVATION,
                Role::PREFERRED,
                PLAN_INT8,
                [0; 4],
            )],
            Some(&repr),
        )
        .expect("a preferred W8A8 prompt on Gemma 4");
        assert!(preferred.prompt_int8 && !preferred.prompt_int8_required);
        assert_eq!(
            (preferred.answers[0].encoding, preferred.answers[0].reason),
            (PLAN_INT8, Role::REASON_HONOURED)
        );
        let prompt_of = |runs: bool| {
            let entry = preferred
                .effective(
                    512,
                    if runs {
                        crate::precision::PromptProduct::Int8
                    } else {
                        crate::precision::PromptProduct::Native
                    },
                    None,
                )
                .into_iter()
                .find(|entry| entry.role == role::PROMPT_ACTIVATION)
                .expect("the prompt entry");
            (entry.encoding, entry.reason)
        };
        assert_eq!(prompt_of(true), (PLAN_INT8, Role::REASON_HONOURED));
        assert_eq!(prompt_of(false), (Role::NATIVE, Role::REASON_NOT_COMPUTED));
        resolve_plan(
            &[Role::request(
                role::KV_DISK_STORE,
                Role::REQUIRED,
                Role::NATIVE,
                [64 << 30, 0, 0, 0],
            )],
            Some(&repr),
        )
        .expect("Gemma 4 reads the disk tier through its stream window");
        resolve_plan(&[], Some(&repr)).expect("a plan naming neither");
    }
}

/// **Muse Glimmer's per-token INT8 road is a preferred `int8` pair** (ADR-0050 amendment of 2026-12-19): on its shape a
/// preferred `int8` `decode-activation` entry is taken beside the prompt's and answered honoured at plan time; the
/// effective plan answers both `int8` where the cut engine runs the road and both `NATIVE`, `not-computed`, where it does
/// not; a required decode entry is refused by name, and on a Gemma 4 shape the decode entry is answered not computed.
///
/// **Mutation caught:** the decode row's `INT8` dropped from the capabilities (the entry answered not computed on Muse
/// Glimmer), the decode ask taken off its shape, a required one admitted, or the effective plan answering the decode
/// `int8` where the road does not run.
#[test]
fn muse_glimmers_int8_road_is_a_preferred_int8_pair() {
    use crate::precision::{PromptProduct, resolve_plan};
    use tenta_core_types::encoding_code::PLAN_INT8;
    use tenta_device::plugin::repr::{PrecisionRoleRepr as Role, precision_role as role};
    let block = tenta_execution_artifact::muse_glimmer_30b_block();
    let repr = crate::placement::shape_repr(&block.model_shape().expect("the closed shape"));
    let pair = |decode: u32| {
        [
            Role::request(role::PROMPT_ACTIVATION, Role::PREFERRED, PLAN_INT8, [0; 4]),
            Role::request(role::DECODE_ACTIVATION, decode, PLAN_INT8, [0; 4]),
        ]
    };
    let road = resolve_plan(&pair(Role::PREFERRED), Some(&repr)).expect("the road's plan");
    assert!(road.prompt_int8 && road.decode_int8 && !road.prompt_int8_required);
    assert!(
        road.answers
            .iter()
            .all(|answer| (answer.encoding, answer.reason) == (PLAN_INT8, Role::REASON_HONOURED))
    );
    let answered = |runs: bool| {
        road.effective(
            512,
            if runs {
                PromptProduct::Int8
            } else {
                PromptProduct::Native
            },
            None,
        )
        .into_iter()
        .filter(|entry| {
            matches!(
                entry.role,
                role::PROMPT_ACTIVATION | role::DECODE_ACTIVATION
            )
        })
        .map(|entry| (entry.encoding, entry.reason))
        .collect::<Vec<_>>()
    };
    assert_eq!(answered(true), vec![(PLAN_INT8, Role::REASON_HONOURED); 2]);
    assert_eq!(
        answered(false),
        vec![(Role::NATIVE, Role::REASON_NOT_COMPUTED); 2]
    );
    let refused =
        resolve_plan(&pair(Role::REQUIRED), Some(&repr)).expect_err("a required decode entry");
    assert!(refused.contains("decode-activation"), "{refused}");
    // a Gemma 4 shape takes the W8A8 prompt and answers the decode entry not computed
    let (shape, _) = tenta_execution_artifact::gemma4_text_shapes()
        .expect("the closed shapes")
        .into_iter()
        .next()
        .expect("a Gemma 4 shape");
    let gemma4 = resolve_plan(
        &pair(Role::PREFERRED),
        Some(&crate::placement::shape_repr(&shape)),
    )
    .expect("Gemma 4's plan");
    assert!(gemma4.prompt_int8 && !gemma4.decode_int8);
    assert_eq!(
        (gemma4.answers[1].encoding, gemma4.answers[1].reason),
        (Role::NATIVE, Role::REASON_NOT_COMPUTED)
    );
}

/// **The Stream program's prompt roads in the plan** (ADR-0050 amendment of 2026-12-10, proposed): the default prompt entry
/// (native, preferred) leaves the experts' bf16 operands on and the effective plan answers `BF16`, so the start line names
/// them; `--prompt-precision exact` (native, required) asks the `f32` road and the effective plan answers native.
///
/// **Mutation caught:** the default answered native (the start line saying `exact` over bf16 operands), or an operator's
/// `exact` left on the bf16 road.
#[test]
fn the_stream_programs_prompt_roads_are_named_in_the_plan() {
    use crate::precision::{PromptProduct, resolve_plan};
    use tenta_core_types::encoding_code::PLAN_BF16;
    use tenta_device::plugin::repr::{PrecisionRoleRepr as Role, precision_role as role};
    let hybrid = crate::plugin_tests::qwen35_shape(24, 1_024, 3_584, 8, 2, 16);
    let prompt_of = |requirement: u32, product: PromptProduct| {
        let planned = resolve_plan(
            &[Role::request(
                role::PROMPT_ACTIVATION,
                requirement,
                Role::NATIVE,
                [0; 4],
            )],
            Some(&hybrid),
        )
        .expect("a plan");
        let entry = planned
            .effective(512, product, None)
            .into_iter()
            .find(|entry| entry.role == role::PROMPT_ACTIVATION)
            .expect("the prompt entry");
        (planned.prompt_exact, entry.encoding)
    };
    assert_eq!(
        prompt_of(Role::PREFERRED, PromptProduct::Bf16),
        (false, PLAN_BF16),
        "the default: bf16 operands, answered BF16"
    );
    assert_eq!(
        prompt_of(Role::REQUIRED, PromptProduct::Native),
        (true, Role::NATIVE),
        "--prompt-precision exact: the f32 road, answered native"
    );
}

/// **`--prompt-precision bf16` is the Stream program's word alone** (ADR-0050 amendment of 2026-12-13): a required `BF16`
/// prompt entry turns the bf16 activation road and its `f32` recurrent state on for schedule class 5, is refused by name
/// for any other schedule or with a parameter, and the default asks neither.
///
/// **Mutation caught:** the road or the `f32` state on by default, or the word admitted for another schedule.
#[test]
fn the_bf16_activation_road_is_the_stream_programs_word() {
    use crate::precision::resolve_plan_of;
    use tenta_core_types::encoding_code::PLAN_BF16;
    use tenta_device::plugin::repr::{PrecisionRoleRepr as Role, precision_role as role};
    let shape = crate::plugin_tests::qwen35_shape(24, 1_024, 3_584, 8, 2, 16);
    let stream = Some(tenta_execution_artifact::STREAM_SCHEDULE_CLASS);
    let bf16 = |parameters: [u64; 4]| {
        [Role::request(
            role::PROMPT_ACTIVATION,
            Role::REQUIRED,
            PLAN_BF16,
            parameters,
        )]
    };
    let asked = resolve_plan_of(&bf16([0; 4]), Some(&shape), stream).expect("the word");
    assert!(asked.prompt_bf16 && asked.stream_state_f32() && !asked.prompt_exact);
    let plain = resolve_plan_of(&[], Some(&shape), stream).expect("the default");
    assert!(!plain.prompt_bf16 && !plain.stream_state_f32());
    let other = resolve_plan_of(
        &bf16([0; 4]),
        Some(&shape),
        Some(tenta_execution_artifact::STREAM_SCHEDULE_CLASS + 1),
    )
    .expect_err("another schedule");
    assert!(other.contains("Metal Stream program"), "{other}");
    resolve_plan_of(&bf16([1, 0, 0, 0]), Some(&shape), stream).expect_err("a parameter");
    // the host table's preferred default: taken on the Stream program, deciding nothing elsewhere
    let preferred = [Role::request(
        role::PROMPT_ACTIVATION,
        Role::PREFERRED,
        PLAN_BF16,
        [0; 4],
    )];
    let listed = resolve_plan_of(&preferred, Some(&shape), stream).expect("the default");
    assert!(listed.prompt_bf16 && listed.stream_state_f32());
    let elsewhere = resolve_plan_of(
        &preferred,
        Some(&shape),
        Some(tenta_execution_artifact::STREAM_SCHEDULE_CLASS + 1),
    )
    .expect("a preferred entry is never refused");
    assert!(!elsewhere.prompt_bf16 && !elsewhere.stream_state_f32());
    // **a declined entry says so** (the review's M2): at plan time and in the effective plan, `NATIVE`, not computed; the
    // road taken answers `BF16`, honoured
    let prompt_entry = |plan: &[Role]| {
        *plan
            .iter()
            .find(|entry| entry.role == role::PROMPT_ACTIVATION)
            .expect("the prompt entry")
    };
    let declined = |entry: Role| (entry.encoding, entry.reason);
    let not_computed = (Role::NATIVE, Role::REASON_NOT_COMPUTED);
    assert_eq!(declined(prompt_entry(&elsewhere.answers)), not_computed);
    assert_eq!(
        declined(prompt_entry(&elsewhere.effective(
            512,
            crate::precision::PromptProduct::Native,
            None
        ))),
        not_computed
    );
    assert_eq!(
        declined(prompt_entry(&listed.answers)),
        (PLAN_BF16, Role::REASON_HONOURED)
    );
    assert_eq!(
        declined(prompt_entry(&listed.effective(
            512,
            crate::precision::PromptProduct::Bf16,
            None
        ))),
        (PLAN_BF16, Role::REASON_HONOURED)
    );
    // beside the FP8 cache (the road reads a half pool): a preferred entry declined, a required one refused
    let beside_fp8 = |requirement: u32| {
        let fp8 = tenta_core_types::encoding_code::PLAN_FP8_E4M3;
        resolve_plan_of(
            &[
                Role::request(role::PROMPT_ACTIVATION, requirement, PLAN_BF16, [0; 4]),
                Role::request(role::KV_CACHE_KEY, Role::PREFERRED, fp8, [0; 4]),
                Role::request(role::KV_CACHE_VALUE, Role::PREFERRED, fp8, [0; 4]),
            ],
            Some(&shape),
            stream,
        )
    };
    let fp8_preferred = beside_fp8(Role::PREFERRED).expect("a preference");
    assert_eq!(fp8_preferred.cache, crate::placement::CacheKind::Fp8);
    assert!(!fp8_preferred.stream_state_f32());
    assert_eq!(declined(prompt_entry(&fp8_preferred.answers)), not_computed);
    let refused = beside_fp8(Role::REQUIRED).expect_err("required beside the FP8 cache");
    assert!(refused.contains("half pool"), "{refused}");
    // **the metadata's decision at the load** (the review's M3): a model the road does not run keeps the half state, its
    // preferred entry answered not computed (the expert operands' bf16 still named where they run) and a required one
    // refused by name; a model it runs keeps the road
    let mut decided = listed.clone();
    assert_eq!(decided.stream_road_runs(true), Ok(true));
    decided.decide_stream_road(false).expect("a preference");
    assert!(!decided.prompt_bf16 && !decided.stream_state_f32());
    assert_eq!(declined(prompt_entry(&decided.answers)), not_computed);
    let effective =
        prompt_entry(&decided.effective(512, crate::precision::PromptProduct::Bf16, None));
    assert_eq!(
        (effective.encoding, effective.reason),
        (PLAN_BF16, Role::REASON_NOT_COMPUTED)
    );
    let refused = asked
        .stream_road_runs(false)
        .expect_err("a required road the metadata does not run");
    assert!(refused.contains("bf16"), "{refused}");
    let mut kept = asked.clone();
    kept.decide_stream_road(true)
        .expect("a model the road runs");
    assert!(kept.stream_state_f32());
}

/// **The widest word a seat is offered** (`prompt-pass` `parameters[2]`, ADR-0050 amendment of 2026-12-08): zero names
/// none; a word of the Stream program's table (`STREAM_WIDE_PASS_WORDS`) is kept and echoed in the answer and the
/// effective plan, which the host admits; any other word is refused by name, preferred or required.
#[test]
fn a_seats_offered_prompt_word_is_one_of_the_stream_programs_words() {
    use crate::precision::resolve_plan;
    use crate::stream_program::STREAM_WIDE_PASS_WORDS;
    use tenta_device::plugin::GroupFunction;
    use tenta_device::plugin::repr::{
        PrecisionRoleRepr as Role, admit_effective_plan, admit_precision_answer,
        admit_precision_plan, precision_role as role,
    };
    let hybrid = crate::plugin_tests::qwen35_shape(24, 1_024, 3_584, 8, 2, 16);
    let ask = |requirement: u32, offered: u64| {
        [Role::request(
            role::PROMPT_PASS,
            requirement,
            Role::NATIVE,
            [512, 0, offered, 0],
        )]
    };
    let none = resolve_plan(&ask(Role::PREFERRED, 0), Some(&hybrid)).expect("no word offered");
    assert_eq!(none.offered, None);
    for word in STREAM_WIDE_PASS_WORDS {
        let plan = ask(Role::PREFERRED, word);
        admit_precision_plan(&plan, GroupFunction::SetPrecisionPlan).expect("the host's plan");
        let planned = resolve_plan(&plan, Some(&hybrid)).expect("an offered word");
        assert_eq!(planned.offered, Some(word));
        assert_eq!(planned.pass, Some(512));
        assert_eq!(
            (planned.answers[0].parameters, planned.answers[0].reason),
            ([512, 0, word, 0], Role::REASON_HONOURED)
        );
        admit_precision_answer(&plan, &planned.answers, GroupFunction::SetPrecisionPlan)
            .expect("an answer the host admits");
        let effective = planned.effective(512, crate::precision::PromptProduct::Native, None);
        admit_effective_plan(&effective, GroupFunction::GetPrecisionPlan)
            .expect("an effective plan");
        let entry = effective
            .iter()
            .find(|entry| entry.role == role::PROMPT_PASS)
            .expect("the prompt pass");
        assert_eq!(
            entry.parameters,
            [512, crate::placement::METAL_REUSE_GRID, word, 0]
        );
    }
    for word in [256, 512, 1_024, 3_072, 16_384] {
        for requirement in [Role::PREFERRED, Role::REQUIRED] {
            let refused = resolve_plan(&ask(requirement, word), Some(&hybrid))
                .expect_err("a word the program does not run");
            assert!(
                refused.contains("widest word"),
                "the refusal names the word: {refused}"
            );
        }
    }
}

#[test]
fn nano_declines_device_verification_without_changing_unplanned_engines() {
    use crate::precision::resolve_plan;
    use tenta_device::plugin::repr::{PrecisionRoleRepr as Role, precision_role as role};
    let plan = resolve_plan(&[], None).unwrap();
    for lanes in [None, Some(0), Some(3)] {
        let entries = plan.effective(256, crate::precision::PromptProduct::Native, lanes);
        let row = entries.iter().find(|r| r.role == role::VERIFY_LANES);
        assert_eq!(
            row.map(|r| (r.encoding, r.parameters)),
            lanes.map(|n| (Role::NATIVE, [n, 0, 0, 0]))
        );
    }
}
