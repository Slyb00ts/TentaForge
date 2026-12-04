// =============================================================================
// File: seats_tests.rs
// Description: Platform-independent tests of the seat arithmetic of groups 15 and 16 on Metal
//              (TF-P02-077 slice S2): the pool a workspace policy cuts, the working set of several
//              seats, and the placement ledger the ABI's own rules admit. They run in the Linux
//              workspace gate.
// Example: cargo test -p tenta-backend-apple-gpu seats_tests
// =============================================================================

use crate::placement::{self, METAL_BLOCK_POSITIONS, SeatPlan};
use crate::refusal::AppleRefusal;
use tenta_device::plugin::repr::{
    KvBlockBytesRepr, ModelShapeRepr, PlacementLedgerRepr, WorkspacePolicyRepr,
};

/// The M4's page.
const PAGE: u64 = 16_384;

/// A Bielik-7B-like dense shape: 32 layers, width 4096, a key-value row of 1 024 elements.
fn dense() -> ModelShapeRepr {
    ModelShapeRepr {
        struct_size: std::mem::size_of::<ModelShapeRepr>(),
        layers: 32,
        hidden: 4096,
        feed_forward: 14_336,
        query_heads: 32,
        kv_heads: 8,
        head_dim: 128,
        kv_elements: 1024,
        rotary_dim: 128,
        rope_base_bits: 10_000.0_f32.to_bits(),
        epsilon_bits: 1e-5_f32.to_bits(),
        context: 32_768,
        vocabulary: 32_000,
        recurrence_present: 0,
        recurrence_reserved: 0,
        recurrence_state: 0,
        recurrence_key_heads: 0,
        recurrence_value_heads: 0,
        recurrence_conv_kernel: 0,
        recurrence_full_attention_interval: 0,
        moe: ::tenta_device::plugin::repr::MoeShapeRepr::NONE,
        stream: ::tenta_device::plugin::repr::StreamShapeRepr::NONE,
    }
}

fn policy(kind: u32, value: u64, seats: u32, window: u64) -> WorkspacePolicyRepr {
    WorkspacePolicyRepr {
        struct_size: std::mem::size_of::<WorkspacePolicyRepr>(),
        pool_kind: kind,
        pool_reserved: 0,
        pool_value: value,
        weights_on_card_kind: WorkspacePolicyRepr::WEIGHTS_FIT,
        weights_on_card_value: 0,
        kv_in_host: 0,
        seats,
        seats_reserved: 0,
        selected_context: window,
        prefill_chunk_tokens: 512,
    }
}

/// **A workspace's seats share one pool its policy sizes** (group 15): whole is every seat's
/// window; positions is that many positions in whole blocks, never more than whole; a fitted pool
/// is what the free figure holds past the headroom, the engine of every seat at one block and a verify's partials at the
/// window past that block's, in whole blocks of every cached layer's key and value, never more than whole. A fitted pool with no free figure, a pool
/// of no block and an unknown kind are refused.
///
/// **Mutation.** Size whole by one seat, round positions down, forget the headroom, the engine or the window's partials,
/// let a fitted pool pass whole, or answer a pool of none: this fails.
#[test]
fn a_workspace_cuts_its_seats_over_a_pool_its_policy_sizes() {
    let shape = dense();
    let plan = |policy: &WorkspacePolicyRepr, free: Option<u64>| {
        placement::seat_plan(
            policy,
            &shape,
            free,
            1 << 30,
            PAGE,
            placement::CacheKind::Half,
        )
    };
    // 1000 positions are 63 blocks of 16; two seats share 126.
    assert_eq!(
        plan(&policy(WorkspacePolicyRepr::POOL_WHOLE, 0, 2, 1000), None).expect("whole"),
        SeatPlan {
            seats: 2,
            window: 1000,
            pool_blocks: 126,
            cache: crate::placement::CacheKind::Half,
            budget: None,
            account_cap: 0,
            owner: 0,
        }
    );
    assert_eq!(
        plan(
            &policy(WorkspacePolicyRepr::POOL_POSITIONS, 100, 2, 1000),
            None
        )
        .expect("positions")
        .pool_blocks,
        7
    );
    assert_eq!(
        plan(
            &policy(WorkspacePolicyRepr::POOL_POSITIONS, 1 << 40, 2, 1000),
            None
        )
        .expect("positions past whole")
        .pool_blocks,
        126
    );
    // Every cached layer's key and value for one block of 16 positions: 32 × 2 × 16 × 1024 × 2 B.
    let per_block = 2_097_152_u64;
    let block = placement::kv_block_bytes(
        &shape,
        KvBlockBytesRepr::ENCODING_FP16,
        KvBlockBytesRepr::ENCODING_FP16,
    )
    .expect("a block");
    assert_eq!(
        (block.key_bytes_per_block + block.value_bytes_per_block) * block.cache_layers,
        per_block
    );
    // The engine with both seats at one block each.
    let engine = placement::engine_buffers(&shape, 2, METAL_BLOCK_POSITIONS, 512)
        .expect("both seats' conservative allocation list")
        .iter()
        .map(|bytes| placement::charged(*bytes, PAGE))
        .sum::<u64>();
    // The engine keeps a verify's partials at the window, where the one-block list priced them at one block, so the fit
    // leaves them room past it (the verify's partials priced side by side, 2026-12-04)
    let partials = |positions: u64| {
        placement::charged(
            placement::verify_partials_bytes(
                shape.query_heads,
                shape.hidden / shape.query_heads,
                positions,
            )
            .expect("the partials"),
            PAGE,
        )
    };
    let past = |window: u64| partials(window) - partials(METAL_BLOCK_POSITIONS);
    let engine = engine + past(1000);
    let free = (1 << 30) + engine + 3 * per_block + per_block - 1;
    let fit = policy(WorkspacePolicyRepr::POOL_FIT_DEVICE, 0, 2, 1000);
    assert_eq!(plan(&fit, Some(free)).expect("fitted").pool_blocks, 3);
    assert_eq!(
        plan(&fit, Some(u64::MAX))
            .expect("fitted past whole")
            .pool_blocks,
        126
    );
    // a long window's partials past the one-block list's are taken out of the fit too
    let long = policy(WorkspacePolicyRepr::POOL_FIT_DEVICE, 0, 2, 32_768);
    let more = past(32_768) - past(1000);
    assert!(more > per_block, "{more}");
    assert_eq!(
        plan(&long, Some(free + more)).expect("fitted").pool_blocks,
        3
    );
    assert_eq!(
        plan(&long, Some(free + more - per_block))
            .expect("fitted")
            .pool_blocks,
        2
    );
    // A budget below the free figure is the budget.
    let budget = policy(
        WorkspacePolicyRepr::POOL_FIT_BUDGET,
        (1 << 30) + engine + 5 * per_block,
        2,
        1000,
    );
    assert_eq!(
        plan(&budget, Some(u64::MAX)).expect("budget").pool_blocks,
        5
    );
    assert!(matches!(
        plan(&fit, None),
        Err(AppleRefusal::PlacementUnanswered(_))
    ));
    assert!(matches!(
        plan(&fit, Some((1 << 30) + engine + per_block - 1)),
        Err(AppleRefusal::PlacementUnanswered(_))
    ));
    assert!(matches!(
        plan(&policy(9, 0, 1, 1000), None),
        Err(AppleRefusal::MalformedStruct(_))
    ));
}

/// **A one-budget workspace is an address range under `P`** (ABI 50, `POOL_ONE_BUDGET`): its pool's
/// blocks are the whole window of every id (cut at the table's ceiling), no free figure is read, and
/// `P` is the plan's budget, the bytes the engine cuts its caches within and draws every record from;
/// its mode is `PoolMode::OneBudget`. Every other pool kind's plan has no budget and is
/// `PoolMode::Seats`. No shape decides the plan: an encoder's shape gets the same range and budget.
///
/// **Mutation.** Fit a one-budget pool to the free figure, leave its budget out, hand a budget to
/// another kind, or map another kind to one budget: this fails.
#[test]
fn a_one_budget_workspace_is_an_address_range_under_its_budget() {
    use crate::placement::PoolMode;
    let shape = dense();
    let plan = |policy: &WorkspacePolicyRepr, shape: &ModelShapeRepr, free: Option<u64>| {
        placement::seat_plan(
            policy,
            shape,
            free,
            1 << 30,
            PAGE,
            placement::CacheKind::Half,
        )
    };
    let p = 3 << 30;
    // two ids of 1,000 positions: 126 blocks, the whole of both windows
    let small = policy(WorkspacePolicyRepr::POOL_ONE_BUDGET, p, 2, 1000);
    assert_eq!(placement::pool_mode(&small), PoolMode::OneBudget);
    assert_eq!(
        plan(&small, &shape, None).expect("one budget"),
        SeatPlan {
            seats: 2,
            window: 1000,
            pool_blocks: 126,
            cache: crate::placement::CacheKind::Half,
            budget: Some(p),
            account_cap: 0,
            owner: 0,
        }
    );
    // 1,024 ids of 32,768 positions are 2,097,152 blocks of address, cut at the table's ceiling
    let wide = policy(WorkspacePolicyRepr::POOL_ONE_BUDGET, p, 1024, 32_768);
    let cut = plan(&wide, &shape, None).expect("a wide id bound");
    assert_eq!(
        cut.pool_blocks,
        tenta_cache::capacity::BlockTable::MOST_ADDRESSABLE_BLOCKS
    );
    assert_eq!((cut.seats, cut.budget), (1024, Some(p)));
    for kind in [
        WorkspacePolicyRepr::POOL_WHOLE,
        WorkspacePolicyRepr::POOL_POSITIONS,
        WorkspacePolicyRepr::POOL_FIT_DEVICE,
        WorkspacePolicyRepr::POOL_FIT_BUDGET,
    ] {
        let other = policy(kind, p, 2, 1000);
        assert_eq!(placement::pool_mode(&other), PoolMode::Seats, "kind {kind}");
        assert_eq!(
            plan(&other, &shape, Some(u64::MAX))
                .expect("another kind")
                .budget,
            None,
            "kind {kind}"
        );
    }
    // the plan is the policy's alone, whatever engine the shape runs on (no shape decides it): a
    // Qwen3 encoder's shape gets the same address range and budget, and cuts its one pass from it
    let mut encoder = dense();
    encoder.layers = 28;
    encoder.hidden = 1024;
    encoder.feed_forward = 3072;
    encoder.query_heads = 16;
    encoder.vocabulary = 151_669;
    encoder.context = 40_960;
    encoder.rope_base_bits = 1e6_f32.to_bits();
    encoder.epsilon_bits = 1e-6_f32.to_bits();
    assert!(crate::encoder_layout::EncoderFamily::of(&encoder).is_some());
    let one = plan(
        &policy(WorkspacePolicyRepr::POOL_ONE_BUDGET, p, 2, 1024),
        &encoder,
        None,
    )
    .expect("a one-budget encoder plan");
    assert_eq!((one.pool_blocks, one.budget), (128, Some(p)));
}

/// The non-KV working set keeps every seat's block table and ONE resident set of recurrent
/// states/windows, which the engine allocates at the cut; every seat past the first cuts a state of
/// its own when it is taken (`acquire_seat`), and the working set prices those `seats - 1` states as
/// a slope a seat (the `--vram` ceiling cuts the pool beside them; the host's seat probe subtracts
/// what one more slot's working set prices, so nothing is charged twice). Every seat, the first
/// included, also keeps a verify checkpoint from its first verify on, priced the same way. KV cache
/// grows independently; it never enters the working-set prediction.
///
/// **Mutation.** Size the pool by one seat, allocate a cache buffer per seat, leave the seats' states
/// or checkpoints out, or charge the first seat a state beside the resident set: this fails.
#[test]
fn the_working_set_charges_every_seat_a_table_row_and_the_hybrid_its_seats_states() {
    let shape = dense();
    let one = placement::working_set(
        crate::placement::PoolMode::Seats,
        &shape,
        1,
        1024,
        512,
        PAGE,
    )
    .expect("one seat");
    let two = placement::working_set(
        crate::placement::PoolMode::Seats,
        &shape,
        2,
        1024,
        512,
        PAGE,
    )
    .expect("two seats");
    assert_eq!(two.allocations, one.allocations);
    assert_eq!(
        two.budgeted, one.budgeted,
        "both block-table rows fit the same page"
    );
    let all_one = placement::engine_buffers(&shape, 1, 1024, 512).expect("one full list");
    let all_two = placement::engine_buffers(&shape, 2, 1024, 512).expect("two full list");
    assert_eq!(
        all_two.iter().sum::<u64>() - all_one.iter().sum::<u64>(),
        64 * 2_097_152 + 65 * 4
    );
    assert!(matches!(
        placement::working_set(
            crate::placement::PoolMode::Seats,
            &shape,
            0,
            1024,
            512,
            PAGE
        ),
        Err(AppleRefusal::PlacementUnanswered(_))
    ));
    let mut hybrid = shape;
    hybrid.recurrence_present = 1;
    hybrid.recurrence_state = 128;
    hybrid.recurrence_key_heads = 16;
    hybrid.recurrence_value_heads = 32;
    hybrid.recurrence_conv_kernel = 4;
    hybrid.recurrence_full_attention_interval = 4;
    hybrid.head_dim = 256;
    hybrid.kv_heads = 4;
    hybrid.kv_elements = 1024;
    let one = placement::working_set(
        crate::placement::PoolMode::Seats,
        &hybrid,
        1,
        1024,
        512,
        PAGE,
    )
    .expect("one hybrid seat");
    let two = placement::working_set(
        crate::placement::PoolMode::Seats,
        &hybrid,
        2,
        1024,
        512,
        PAGE,
    )
    .expect("two hybrid seats");
    // A second seat adds its 24 recurrent layers' state (32 heads x 128 x 128 halves, 1,048,576
    // bytes) and window (3 rows x 8,192 channels of floats, 98,304 bytes), 27,525,120 bytes, priced
    // and cut when it is taken: 48 buffers; its block-table row fits the page.
    const A_SEAT: u64 = 24 * (1_048_576 + 98_304);
    // Its verify checkpoint is a copy of that state and window, then per recurrent layer 32 rows of
    // the 8,192 convolution channels (1,048,576 bytes) and two of the 32 value heads' gates (4,096
    // bytes each, a page apiece): 53,477,376 bytes.
    const A_VERIFY: u64 = A_SEAT + 24 * (1_048_576 + 2 * PAGE);
    // a seat's state is 48 buffers and its checkpoint 120 (the state and window again, then three a layer): each
    // is an allocation, charged in whole pages
    assert_eq!(two.allocations, one.allocations + 48 + 120);
    assert_eq!(two.budgeted, one.budgeted + A_SEAT + A_VERIFY);
    let many = placement::working_set(
        crate::placement::PoolMode::Seats,
        &hybrid,
        128,
        1024,
        512,
        PAGE,
    )
    .expect("128 hybrid seats");
    assert_eq!(many.allocations, one.allocations + 127 * (48 + 120));
    assert!(many.budgeted >= one.budgeted + 127 * (A_SEAT + A_VERIFY));
    assert!(
        many.budgeted < one.budgeted + 127 * (A_SEAT + A_VERIFY) + 4 * PAGE,
        "plus block-table rows"
    );
}

/// **Under one budget the working set has no slope in the seats but the two tables an id holds**
/// (the memory plan's S2, `PoolMode::OneBudget`): a seat's recurrent state and verify checkpoint are
/// records of the pool's budget, so the working set at 1,024 ids is the working set at one plus
/// exactly the named id-bound term, `id_bound_table_bytes` (the block table and the pick buffers,
/// each in whole pages), dense and hybrid. Every pool kind on the wire keeps today's answer, byte for
/// byte: `working_set` is `PoolMode::Seats`, the dense engine's answer is the same under both modes,
/// and the hybrid's differs by exactly every seat's state (the one resident set the engine cuts with
/// its caches is the first seat's, a record of `P` under one budget, its buffers no allocation of the
/// working set) and every seat's checkpoint. **The parts** (ABI 51): under one budget they are the
/// whole charge; on the wire what they leave is those states and checkpoints.
///
/// **Mutation.** Price a seat's state, the resident set or a checkpoint under one budget, drop them
/// from today's answer, size a cache buffer by the seats, leave a table out of its named term, or
/// answer a part short: this fails.
#[test]
fn under_one_budget_the_working_set_grows_only_by_the_tables_an_id_holds() {
    use crate::placement::PoolMode;
    let shape = dense();
    let mut hybrid = shape;
    hybrid.recurrence_present = 1;
    hybrid.recurrence_state = 128;
    hybrid.recurrence_key_heads = 16;
    hybrid.recurrence_value_heads = 32;
    hybrid.recurrence_conv_kernel = 4;
    hybrid.recurrence_full_attention_interval = 4;
    hybrid.head_dim = 256;
    hybrid.kv_heads = 4;
    hybrid.kv_elements = 1024;
    // the same figures as the test above: a seat's state and its checkpoint on this hybrid shape
    const A_SEAT: u64 = 24 * (1_048_576 + 98_304);
    const A_VERIFY: u64 = A_SEAT + 24 * (1_048_576 + 2 * PAGE);
    let named =
        |seats: u64| placement::id_bound_table_bytes(seats, 1024, PAGE).expect("the id tables");
    let ask = |mode: PoolMode, shape: &tenta_device::plugin::repr::ModelShapeRepr, seats: u64| {
        placement::working_set(mode, shape, seats, 1024, 512, PAGE).expect("a working set")
    };
    // the resident set's buffers: a state and a window a recurrent layer of the hybrid's 24
    const RESIDENT_BUFFERS: u64 = 2 * 24;
    for (shape, records) in [(shape, 0), (hybrid, 1)] {
        let one = ask(PoolMode::OneBudget, &shape, 1);
        let many = ask(PoolMode::OneBudget, &shape, 1024);
        assert_eq!(many.allocations, one.allocations);
        assert_eq!(
            many.budgeted - one.budgeted,
            named(1024) - named(1),
            "no slope but the named id-bound tables"
        );
        // **the charge is at most the bytes and a page an allocation, at every seat count** (the host's rule for a
        // charged working set, `smallest_cache_of_reports`): the seats' states and checkpoints are allocations
        for seats in 1..=128 {
            for mode in [PoolMode::Seats, PoolMode::OneBudget] {
                let set = ask(mode, &shape, seats);
                assert!(
                    set.budgeted <= set.bytes + set.allocations * PAGE,
                    "{seats} seats under {mode:?}: charged {} for {} bytes in {} allocations",
                    set.budgeted,
                    set.bytes,
                    set.allocations
                );
            }
        }
        for seats in [1, 2, 1024] {
            let wire = placement::working_set(
                crate::placement::PoolMode::Seats,
                &shape,
                seats,
                1024,
                512,
                PAGE,
            )
            .expect("the wire");
            assert_eq!(wire, ask(PoolMode::Seats, &shape, seats), "today's answer");
            let pooled = ask(PoolMode::OneBudget, &shape, seats);
            // the resident set, and every seat's own state (past the first) and checkpoint: 48 and 120 buffers
            assert_eq!(
                wire.allocations - pooled.allocations,
                records * (RESIDENT_BUFFERS + (seats - 1) * 48 + seats * 120)
            );
            assert_eq!(
                wire.budgeted - pooled.budgeted,
                records * seats * (A_SEAT + A_VERIFY),
                "today's answer is one budget's plus the seats' records ({seats} seats)"
            );
            assert_eq!(
                pooled.attributed_bytes(),
                pooled.budgeted,
                "under one budget the parts are the charge"
            );
            assert_eq!(
                (wire.pass_scratch_bytes, wire.code_bytes),
                (pooled.pass_scratch_bytes, pooled.code_bytes),
                "the parts are the same on the wire"
            );
            assert_eq!(
                wire.budgeted - wire.attributed_bytes(),
                records * seats * (A_SEAT + A_VERIFY),
                "on the wire the parts leave the seats' states and checkpoints"
            );
            assert!(pooled.pass_scratch_bytes > 0 && pooled.code_bytes > 0);
        }
    }
}

/// **The placement ledger of one memory is one the ABI admits** (group 16): the weights on the
/// device are the arena less what a disk tier streams, nothing is in host memory, the cache is all
/// on the device, and every derived figure follows — with and without a disk tier, consistent or
/// not, and with the device's free figure grown since the cut.
///
/// **Mutation.** Count the streamed bytes as on the device, put the cache in host memory, or derive
/// `working` without the cache: `PlacementLedgerRepr::admit` refuses and this fails.
#[test]
fn the_placement_ledger_is_one_the_abi_admits() {
    for (before, now, weights, disk, cache, total) in [
        (10_000_u64, 4_000_u64, 5_000_u64, 0_u64, 600_u64, 5_900_u64),
        (10_000, 7_000, 5_000, 3_000, 600, 2_900),
        // Less on the device than the arena and the cache: not consistent, and still a ledger.
        (10_000, 9_000, 5_000, 0, 600, 1_000),
        // The device's free figure grew since the cut.
        (1_000, 9_000, 5_000, 0, 600, 5_900),
    ] {
        let ledger = placement::ledger(before, now, (weights, disk), cache, total);
        ledger
            .admit(disk)
            .unwrap_or_else(|refusal| panic!("{before}/{now}/{disk}: {refusal}"));
        assert_eq!(ledger.weights_on_card, weights - disk);
        assert_eq!(ledger.weights_in_host, 0);
        assert_eq!((ledger.cache_on_card, ledger.cache_in_host), (cache, 0));
        assert_eq!(
            ledger.consistent == 1,
            weights - disk + cache <= total,
            "{before}/{now}/{disk}"
        );
        assert_eq!(
            ledger.queue_quarantine_kind,
            PlacementLedgerRepr::QUARANTINE_NONE
        );
    }
}

#[test]
fn batch_capacity_refuses_before_mapping_and_preserves_other_seats_promises() {
    use tenta_cache::capacity::{BlockTable, CacheGeometry};

    let geometry = CacheGeometry::new(64, 2, 8, 16).expect("two seats");
    let mut map = BlockTable::pooled(geometry, 1).expect("one block");
    let before = map.clone();
    assert!(placement::admit_batch_capacity(&map, &[(0, 1), (1, 1)]).is_err());
    assert_eq!(map, before, "a refused batch mapped a block");
    placement::admit_batch_capacity(&map, &[(1, 1)]).expect("one seat fits");
    assert_eq!(map, before, "admission changed the map");
    map.reserve(1, 16).expect("seat 1's promise");
    assert!(placement::admit_batch_capacity(&map, &[(0, 1)]).is_err());
    placement::admit_batch_capacity(&map, &[(1, 1)]).expect("its own promise");
    map.map_through(1, 1).expect("one mapped block");
    placement::admit_batch_capacity(&map, &[(1, 16)]).expect("decode inside its held block");
    assert!(placement::admit_batch_capacity(&map, &[(1, 17)]).is_err());

    let mut map = BlockTable::pooled(geometry, 3).expect("three blocks");
    map.reserve(0, 32).expect("two blocks promised to seat 0");
    placement::admit_batch_capacity(&map, &[(1, 1), (0, 17)]).expect("all three fit");
    assert!(placement::admit_batch_capacity(&map, &[(1, 17), (0, 1)]).is_err());
    assert_eq!(map.free_blocks(), 3, "admission consumed capacity");
}

/// **A fitted pool is cut to what the shared block table can address.** A small model on a large
/// device fits more than `BlockTable::MOST_ADDRESSABLE_BLOCKS` blocks (Qwen3.5 0.8B over half of
/// 128 GiB was 291,915), which `BlockTable::pooled` refuses and so refused the seal; the plan now
/// stops at the ceiling.
///
/// **Mutation.** Drop the clamp in `seat_plan`: the pool is the whole fit and this fails.
#[test]
fn a_fitted_pool_stops_at_the_tables_ceiling() {
    let shape = dense();
    let fit = policy(WorkspacePolicyRepr::POOL_FIT_DEVICE, 0, 128, 262_144);
    let plan = placement::seat_plan(
        &fit,
        &shape,
        Some(1 << 46),
        0,
        PAGE,
        placement::CacheKind::Half,
    )
    .expect("a plan on a very large device");
    assert_eq!(
        plan.pool_blocks,
        tenta_cache::capacity::BlockTable::MOST_ADDRESSABLE_BLOCKS
    );
}

#[test]
fn qwen3_encoder_sizes_cover_head_norms_the_selected_window_and_fitted_cache() {
    for (layers, hidden, ff, heads, vectors) in
        [(28, 1024, 3072, 16, 65664), (36, 2560, 9728, 32, 196224)]
    {
        let mut shape = dense();
        shape.layers = layers;
        shape.hidden = hidden;
        shape.feed_forward = ff;
        shape.query_heads = heads;
        shape.vocabulary = 151669;
        shape.context = 40960;
        shape.rope_base_bits = 1e6_f32.to_bits();
        shape.epsilon_bits = 1e-6_f32.to_bits();
        let buffers = placement::engine_buffers(&shape, 2, 1024, 512).expect("closed Qwen3 shape");
        assert_eq!(buffers.len() as u64, 2 * layers + 24);
        // one pass of the 1,024-position window, whatever the two seats (the memory plan's S1a)
        let cache_each = 1024 * 1024 * 2;
        assert_eq!(
            placement::engine_buffers(&shape, 64, 1024, 512).expect("64 seats")[0],
            cache_each,
            "the caches do not grow with the seats"
        );
        assert!(
            buffers[..(2 * layers) as usize]
                .iter()
                .all(|bytes| *bytes == cache_each)
        );
        assert_eq!(buffers[(2 * layers) as usize], vectors * 4);
        assert_eq!(buffers[(2 * layers + 1) as usize], 65 * 2 * 4);
        let widths = [
            hidden,
            hidden,
            hidden,
            heads * 128,
            1024,
            1024,
            heads * 128,
            1024,
            0,
            heads * 128,
            hidden,
            ff,
            ff,
            ff,
            0,
            0,
            hidden,
        ];
        let expected: Vec<u64> = widths
            .into_iter()
            .map(|width| (1024 * width * 4).max(4))
            // The result holds a row for each input a packed pass takes (64).
            .chain([hidden * 4 * 64, 151669 * 4 * 64, 1024 * 4])
            // The half copy of a product's input, as wide as the widest one.
            .chain([1024 * hidden.max(heads * 128).max(ff) * 2])
            // The row map: two words a row, five a tile (a tile a 64 rows and one a packed input).
            .chain([(2 * 1024 + (1024 / 64 + 64) * 5) * 4])
            .collect();
        assert_eq!(&buffers[(2 * layers + 2) as usize..], expected);
        let mut fit = policy(WorkspacePolicyRepr::POOL_FIT_BUDGET, 1, 2, 1024);
        let scratch: u64 = buffers[(2 * layers) as usize..]
            .iter()
            .map(|bytes| placement::charged(*bytes, PAGE))
            .sum();
        // the whole list, its caches one pass of the window (64 blocks), whatever the two seats
        let caches = 2 * layers * placement::charged(cache_each, PAGE);
        let minimum = scratch + caches;
        fit.pool_value = minimum - 1;
        assert!(
            placement::seat_plan(
                &fit,
                &shape,
                Some(1 << 34),
                0,
                PAGE,
                placement::CacheKind::Half
            )
            .is_err()
        );
        fit.pool_value = minimum;
        let admitted = placement::seat_plan(
            &fit,
            &shape,
            Some(1 << 34),
            0,
            PAGE,
            placement::CacheKind::Half,
        )
        .expect("the scratch and one pass's caches");
        assert_eq!(admitted.pool_blocks, 64, "one pass of the window");
        assert_eq!(
            admitted.window, 1024,
            "fitting KV must not shrink selected scratch"
        );
    }
}

/// **A load's accounting is its workspace's** (ABI 50): the one-budget accounting
/// (`pool-accounting`) beside `POOL_ONE_BUDGET` and the other beside every other kind are admitted;
/// either mismatch is refused `INVALID` (where a plan is set, and again at the cut for a load that
/// set none).
///
/// **Mutation.** Admit either mismatch, or refuse a match: this fails.
#[test]
fn a_loads_accounting_is_its_workspaces() {
    use crate::placement::{PoolMode, accounting_is_the_workspaces};
    let one = policy(WorkspacePolicyRepr::POOL_ONE_BUDGET, 1 << 30, 1024, 1024);
    accounting_is_the_workspaces(PoolMode::OneBudget, &one).expect("one budget beside one budget");
    let refused = accounting_is_the_workspaces(PoolMode::Seats, &one)
        .expect_err("a load without the accounting on a one-budget workspace");
    assert_eq!(
        refused.status(),
        tenta_device::plugin::status::Status::INVALID
    );
    for kind in [
        WorkspacePolicyRepr::POOL_WHOLE,
        WorkspacePolicyRepr::POOL_POSITIONS,
        WorkspacePolicyRepr::POOL_FIT_DEVICE,
        WorkspacePolicyRepr::POOL_FIT_BUDGET,
    ] {
        let other = policy(kind, 1 << 30, 2, 1024);
        accounting_is_the_workspaces(PoolMode::Seats, &other).expect("the other accounting");
        let refused = accounting_is_the_workspaces(PoolMode::OneBudget, &other)
            .expect_err("the one-budget accounting on another kind");
        assert_eq!(
            refused.status(),
            tenta_device::plugin::status::Status::INVALID,
            "kind {kind}"
        );
    }
}
