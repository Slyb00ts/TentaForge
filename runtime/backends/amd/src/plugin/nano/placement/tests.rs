// =============================================================================
// File: nano/placement/tests.rs
// Description: The placement answers of NemoChonk Nano, held to the wire's own rules and to the load's price, without a card.
// Example: cargo test -p tenta-backend-amd --features amd --lib plugin::nano::placement::tests
// =============================================================================

use super::*;
use crate::kernels::nemochonk::WINDOW;
use crate::kernels::nemochonk::host_tests::made_quote;
use crate::plugin::nano::tests::plan_with;
use tenta_device::plugin::groups::GroupFunction;
use tenta_device::plugin::repr::{ModelShapeRepr, admit_tensor_placement};

const FP8: u32 = Block::ENCODING_FP8_E4M3;
const RUNNER: [u64; 3] = [5 << 20, 4096, 1];
const SEAT_POSITIONS: usize = 1 << 18;
const PAIR: Query = Query::new(2, (FP8, FP8), 1, SEAT_POSITIONS as u64, 0);

fn manifest() -> (&'static [u8], ContentHashRepr) {
    let hash = tenta_core_types::ContentHash::new(
        tenta_core_types::SchemaId::new("tentaforge-execution-manifest", 1).unwrap(),
        [7; 32],
    );
    (b"no manifest", ContentHashRepr::of(&hash).unwrap())
}

/// The blocks of a window cost what the load allocates for it, on one card and on each of the pair.
#[test]
fn a_block_costs_what_the_seats_planes_hold() {
    let shape = ModelShapeRepr::nemochonk_nano();
    let answer = crate::plugin::placement::kv_block_bytes(&shape, FP8, FP8).unwrap();
    answer.admit(FP8, FP8, shape.layers).unwrap();
    assert_eq!(
        (answer.key_bytes_per_block, answer.value_bytes_per_block),
        (6144, 4096)
    );
    let quote = made_quote(SEAT_POSITIONS);
    let parts = card_parts(&quote, RUNNER.to_vec(), PoolMode::OneBudget).unwrap();
    let blocks = SEAT_POSITIONS as u64 / answer.block_positions;
    let ranks = ranks(&quote, &answer, parts).unwrap();
    for (rank, held) in ranks.iter().zip(quote.cards().unwrap()) {
        let pool = answer.cache_layers * blocks * rank.cache_bytes_per_block;
        assert_eq!(pool, held.seats[1]);
    }
    for (key, value) in [(1, 1), (2, FP8), (FP8, 1), (1, FP8)] {
        let refusal = crate::plugin::placement::kv_block_bytes(&shape, key, value).unwrap_err();
        assert!(refusal.to_string().contains("FP8 E4M3 alone"), "{refusal}");
    }
}

/// Every byte the busier card opens is in one named part, but for the records and the lists of a pool cut whole.
#[test]
fn a_working_set_names_every_part() {
    let quote = made_quote(SEAT_POSITIONS);
    let price = |mode| figures(&card_parts(&quote, RUNNER.to_vec(), mode).unwrap()).unwrap();
    let (budget, whole) = (price(PoolMode::OneBudget), price(PoolMode::Seats));
    for answer in [budget, whole] {
        answer.admit().unwrap();
        assert_eq!(answer.host_held_bytes, quote.host());
        assert_eq!(answer.device_weight_bytes, 0);
        assert!(answer.code_bytes > 0 && answer.exchange_bytes > 0);
    }
    assert_eq!(budget.attributed_bytes(), budget.budgeted);
    let cards = quote.cards().unwrap();
    let runner = RUNNER.map(|bytes| bytes.next_multiple_of(4096));
    let code = runner.iter().sum::<u64>();
    let busier = cards.iter().map(|held| held.working).max().unwrap();
    assert_eq!(budget.bytes, busier + code);
    // With the seats' state another card may be the busier one.
    let states = cards
        .iter()
        .map(|held| held.working + held.seats[0] + held.seats[2] + held.waiting);
    assert_eq!(whole.bytes, states.max().unwrap() + code);
}

/// What a host is told of the model's window holds for every seat. Only the second card has planes for a choice of
/// positions, so where seats are too short for one it holds less than the host was told, by less than two granules.
#[test]
fn a_window_moves_no_working_set() {
    let working = |positions| {
        let held = made_quote(positions).cards().unwrap();
        held.iter().map(|held| held.working).collect::<Vec<_>>()
    };
    let (longest, chosen, attended) = (working(WINDOW), working(2304), working(2048));
    assert_eq!(longest, chosen);
    assert_eq!(longest[0], attended[0]);
    let busier = |held: &[u64]| held.iter().copied().max().unwrap();
    let spare = busier(&longest) - busier(&attended);
    assert!(
        attended[1] < longest[1] && spare < 2 << 21,
        "{longest:?}, {attended:?}"
    );
}

/// The pair's answer is one a host admits: each card's own weights, one working set, and the exchange beside it.
#[test]
fn the_pairs_answer_is_the_loads_price() {
    let quote = made_quote(SEAT_POSITIONS);
    let shape = ModelShapeRepr::nemochonk_nano();
    let parts = card_parts(&quote, RUNNER.to_vec(), PoolMode::OneBudget).unwrap();
    let whole = figures(&parts).unwrap();
    let answer = ranks(&quote, &block(FP8, FP8).unwrap(), parts).unwrap();
    admit_tensor_placement(&PAIR, shape.kv_heads, &answer).unwrap();
    // Half of the keys and the values of sixteen positions on each card, and their index rows on the last one.
    assert_eq!(
        [&answer[0], &answer[1]].map(|rank| rank.cache_bytes_per_block),
        [4096, 6144]
    );
    for (rank, held) in answer.iter().zip(quote.cards().unwrap()) {
        assert_eq!(rank.weight_bytes, held.weights);
        assert_eq!((rank.key_groups, rank.slices), (1, 2));
        assert_eq!(rank.exchange_bytes, whole.exchange_bytes);
        assert_eq!(rank.working_budgeted + rank.exchange_bytes, whole.budgeted);
    }
}

/// A seat, a plan or a manifest the engine does not take is refused before anything is priced.
#[test]
fn a_question_the_engine_does_not_serve_is_refused_by_name() {
    let plan = plan_with(&[]);
    let longest = SEAT_POSITIONS as u64;
    for (window, named) in [
        ((0, longest), "no seat"),
        ((1, 0), "0 positions"),
        ((1, WINDOW as u64 + 1), "1048577 positions"),
    ] {
        let refusal = quoted(manifest(), window, &plan).unwrap_err().to_string();
        assert!(refusal.contains(named), "{named}: {refusal}");
    }
    let why = quoted(manifest(), (1, longest), &[]).unwrap().unwrap_err();
    assert!(why.contains("FP8 E4M3"), "{why}");
    let refusal = quoted(manifest(), (1, longest), &plan).unwrap_err();
    assert!(matches!(refusal, AmdPluginRefusal::ModelManifest(_)));
}

/// The words that read a periodic shape give this one no figure.
#[test]
fn the_periodic_words_refuse_the_shape_by_name() {
    let shape = ModelShapeRepr::nemochonk_nano();
    assert!(shape.admit_for(GroupFunction::GetKvBlockBytes).is_err());
    let words = [
        crate::plugin::placement::working_set(&shape, 1, 256, 256, None).map(drop),
        crate::plugin::placement::streaming_window(&shape, 2, 0).map(drop),
    ];
    for answer in words {
        let refusal = answer.unwrap_err().to_string();
        assert!(refusal.contains("NemoChonk Nano pair alone"), "{refusal}");
    }
}
