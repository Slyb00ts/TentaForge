// =============================================================================
// File: round_clock.rs
// Description: the round clock restarts where a request is seated after the loop had no live seat,
//              so a round that spans an idle moment never prices a round. Fixture only, no card.
// =============================================================================

use super::*;
use crate::execute::DecodedRow;

const VOCAB: u32 = 8;

/// One greedy step of `slot` at `position`.
fn step(executor: &mut AdapterModelStepExecutor, slot: RequestSlotId, position: u64) {
    match executor
        .decode_greedy(slot, 1, position)
        .expect("a greedy step")
    {
        DecodedRow::Pick(_) => {}
        _ => panic!("a marked seat was not answered its pick"),
    }
}

/// **A round that spans an idle moment prices nothing** (a lone Gemma 4 31B request 10 s after the one before it,
/// 2026-12-11: its first round read 10,047 ms, verify was priced at seconds a token, and the request drafted 14 rounds
/// where a cold one drafted 121): one seat steps, the loop sleeps with no seat live, the clock is restarted as a seating
/// after it restarts it, and the steps after are priced as the steps before, never with the sleep in them.
///
/// **Mutation caught.** `restart_round_clock` leaving the open round: the round from the last step before the sleep to
/// the first after it is recorded, and the plain price passes the sleep's share.
#[test]
fn a_round_that_spans_an_idle_moment_prices_nothing() {
    let slot = RequestSlotId::new(0);
    let (mut fixture, mut executor, _binding, port, workspace) = create_model_bound_parts_seated(
        VOCAB,
        Behaviour::conforming(),
        conforming_tables(),
        1,
        &|_| {},
    );
    executor.open_request(slot, false);
    executor.select_row_argmax(slot, true);
    for position in 0..4 {
        step(&mut executor, slot, position);
    }
    let before = executor
        .plain_round_seconds_for_test(1)
        .expect("the steps before the sleep were priced");
    let sleep = std::time::Duration::from_millis(400);
    std::thread::sleep(sleep);
    crate::execute::ModelStepExecutor::restart_round_clock(&mut executor);
    for position in 4..8 {
        step(&mut executor, slot, position);
    }
    let after = executor
        .plain_round_seconds_for_test(1)
        .expect("the steps after the sleep were priced");
    assert!(
        after < before + sleep.as_secs_f64() / 20.0,
        "a round spanning the sleep was priced: {before:.4} s before, {after:.4} s after"
    );
    std::mem::forget((port, workspace));
    fixture.shutdown();
}
