// =============================================================================
// File: chained_non_rewinding.rs
// Description: ABI 44 group 41 (chained greedy steps) on seats that cannot rewind: the host
//              adopts the step in flight instead of cutting it back. Fixture only, no card.
// =============================================================================
//
// The fixture's seats are made recurrent-shaped (`Behaviour::seats_never_rewind`): a seat that has
// stepped steps again only exactly where it stands, a truncation into its positions is refused and
// a park of any count but its own is a miss. So a step the host ran twice, skipped, cut back or
// parked at the wrong count fails the call that did it, and every stream below is also compared
// with the unchained road's, byte for byte.
//
// Design: `evidence/TF-P02-104/chained-greedy-hybrid-adoption-design-20261106.md`.

use super::*;
use crate::execute::{DecodedRow, DraftRun, PreparedRows};
use crate::ports::PromptTurn;
use crate::request::ServingRequest;
use tenta_device::plugin::repr::GreedyPickRepr;
use tenta_request_runtime::sample::RowPick;

const VOCAB: u32 = 8;

/// A bound executor over a fixture whose seats cannot rewind, `seats` seats, chaining or not.
fn non_rewinding(
    seats: u32,
    behaviour: Behaviour,
    chained: bool,
) -> (ConformingFixture, AdapterModelStepExecutor) {
    let mut behaviour = behaviour;
    behaviour.seats_never_rewind = true;
    let (fixture, mut executor, _binding, port, workspace) =
        create_model_bound_parts_seated(VOCAB, behaviour, conforming_tables(), seats, &|_| {});
    std::mem::forget((port, workspace));
    executor.set_rewinds(false);
    executor.set_chained_greedy(chained);
    (fixture, executor)
}

/// Opens a request that does not draft on `slot`, marked for the argmax.
fn open_plain(executor: &mut AdapterModelStepExecutor, slot: RequestSlotId) {
    executor.open_request(slot, false);
    executor.select_row_argmax(slot, true);
}

/// One greedy step of `slot`, answered by the device's pick.
fn greedy(
    executor: &mut AdapterModelStepExecutor,
    slot: RequestSlotId,
    token: u32,
    position: u64,
) -> RowPick {
    match executor
        .decode_greedy(slot, token, position)
        .expect("a greedy step")
    {
        DecodedRow::Sampled(_) => panic!("a greedy step was answered a sampled pick"),
        DecodedRow::Pick(pick) => pick,
        DecodedRow::Row(_) => panic!("a marked seat was answered a row"),
    }
}

/// A seat and its pick as bits.
type SeatPick = (u32, (u32, u32, u32));

/// A pick as bits, for byte-for-byte comparison.
fn bits(pick: &RowPick) -> (u32, u32, u32) {
    (pick.token, pick.candidates, pick.value.to_bits())
}

/// The positions the fixture stepped `slot` at, in order, every call.
fn stepped_positions(slot: u32) -> Vec<u64> {
    fixture::batched_steps()
        .iter()
        .flatten()
        .filter(|(at, _, _)| *at == slot)
        .map(|(_, _, position)| *position)
        .collect()
}

/// No position of `slot` was stepped twice: a recurrent state folds each position once.
fn assert_each_position_once(slot: u32) {
    let positions = stepped_positions(slot);
    let mut unique = positions.clone();
    unique.sort_unstable();
    unique.dedup();
    assert_eq!(
        unique.len(),
        positions.len(),
        "seat {slot} stepped a position twice: {positions:?}"
    );
}

/// **A seat that cannot rewind keeps the chained step a settle meets and answers the picks of the
/// unchained road** (ABI 44): one seat over forty steps, another seat's prompt chunk every seventh
/// step (a word the chain does not ride, which settles it). The settled step is adopted: the seat
/// stands one position ahead, its next step is answered from the adopted pick, the chain resumes
/// behind it, and no position is ever stepped twice.
///
/// **Mutation caught.** Settling by discarding instead of adopting (dropping the picks, the seat
/// left one step ahead): the next step is run again at a position the seat has already folded, the
/// fixture refuses it and the test fails; cutting the seat back (`truncate_seat`) is refused too.
#[test]
fn a_seat_that_cannot_rewind_adopts_its_chained_step_and_answers_the_unchained_picks() {
    let slot = RequestSlotId::new(0);
    let other = RequestSlotId::new(1);
    let mut runs = Vec::new();
    for chained in [false, true] {
        let (mut fixture, mut executor) = non_rewinding(2, Behaviour::conforming(), chained);
        open_plain(&mut executor, slot);
        executor.open_request(other, false);
        assert_eq!(executor.reserve_seat(other, 64).expect("an answer"), None);
        let mut token = 3_u32;
        let mut prompt_at = 0_u64;
        let mut run = Vec::new();
        for position in 5_u64..45 {
            let pick = greedy(&mut executor, slot, token, position);
            run.push(bits(&pick));
            token = pick.token;
            if position % 7 == 0 {
                executor
                    .prefill(other, &[1, 2], prompt_at, false)
                    .expect("another seat's prompt chunk");
                prompt_at += 2;
                if chained {
                    assert_eq!(executor.chain_in_flight(), None, "the prefill settled it");
                    assert!(
                        executor.stands_ahead(slot),
                        "the settled step was adopted, not discarded"
                    );
                }
            } else if chained {
                assert_eq!(
                    executor.chain_in_flight(),
                    Some(position + 1),
                    "the next step is in flight again"
                );
            }
        }
        assert_each_position_once(0);
        if chained {
            assert_eq!(executor.chained_discovery(), Some(true));
        }
        executor.release_seat(slot).expect("released");
        assert!(!executor.stands_ahead(slot), "the release took the seat");
        runs.push(run);
        fixture.shutdown();
    }
    assert_eq!(runs[0], runs[1], "chained picks equal the unchained road's");
}

/// **Eight seats that cannot rewind batched through the chain answer the unchained road's picks,
/// through a seat leaving, another seat's prompt mid-stream and that seat joining** (ABI 44):
/// a release of a seat of the chain and a prefill of a seat outside it each settle the round in
/// flight, which every other seat adopts, and the next batched round is served from the adopted
/// picks with the round after already in flight.
///
/// **Mutation caught.** Serving a batched round from adopted picks without enqueueing the round
/// after (`holds_only_adopted_of` ignored), or adopting a seat's pick for another seat, fails the
/// equality; dispatching the batch over adopted seats steps a position twice and the fixture
/// refuses it.
#[test]
fn eight_seats_that_cannot_rewind_ride_the_chain_through_a_release_a_prefill_and_a_join() {
    let slots: Vec<RequestSlotId> = (0..9).map(RequestSlotId::new).collect();
    let mut runs: Vec<Vec<SeatPick>> = Vec::new();
    for chained in [false, true] {
        let (mut fixture, mut executor) = non_rewinding(10, Behaviour::conforming(), chained);
        for slot in &slots {
            open_plain(&mut executor, *slot);
        }
        // seat -> (next token, next position); seat 8 prefills and joins later
        let mut state: Vec<Option<(u32, u64)>> = (0..9_u32)
            .map(|seat| (seat < 8).then_some((seat % VOCAB, 4 + u64::from(seat))))
            .collect();
        let mut run = Vec::new();
        for round in 0..20_u32 {
            if round == 6 {
                // seat 3's request ends mid-chain: its seat goes with the step in flight
                executor.release_seat(slots[3]).expect("released");
                state[3] = None;
            }
            if round == 9 {
                assert_eq!(
                    executor.reserve_seat(slots[8], 16).expect("an answer"),
                    None
                );
                executor
                    .prefill(slots[8], &[1, 2, 3], 0, true)
                    .expect("a prompt beside the chain");
                if chained {
                    assert_eq!(executor.chain_in_flight(), None, "the prefill settled it");
                }
            }
            if round == 11 {
                state[8] = Some((7, 3));
            }
            let steps: Vec<BatchedStep> = slots
                .iter()
                .zip(&state)
                .filter_map(|(slot, next)| {
                    next.map(|(token, position)| BatchedStep {
                        slot: *slot,
                        token,
                        position,
                    })
                })
                .collect();
            executor.decode_batched(&steps).expect("the batch");
            if chained {
                assert!(
                    executor.chain_in_flight().is_some(),
                    "round {round}: the round after is in flight"
                );
            }
            for step in &steps {
                let pick = greedy(&mut executor, step.slot, step.token, step.position);
                run.push((step.slot.get(), bits(&pick)));
                state[step.slot.get() as usize] = Some((pick.token, step.position + 1));
            }
        }
        for seat in 0..9 {
            assert_each_position_once(seat);
        }
        for (slot, next) in slots.iter().zip(&state) {
            if next.is_some() {
                executor.release_seat(*slot).expect("released");
            }
        }
        assert_eq!(executor.chain_in_flight(), None);
        runs.push(run);
        fixture.shutdown();
    }
    assert_eq!(
        runs[0], runs[1],
        "chained rounds answer the unchained road's picks"
    );
}

/// **A row of nothing but NaN on one seat of a chained round of four seats that cannot rewind ends
/// that seat alone** (hazard 5, the no-token rows amendment of 2026-11-06): the seat's step is
/// answered with no token on both roads, its request ends (here: its seat released), its chained
/// step behind the pick that is no token answers no token at the collect and the seat is poisoned
/// until that release; every other seat goes on and answers, round for round, exactly what the
/// unchained road answers. A single seat's chained NaN pick is poisoned likewise. **The same with a
/// masked word in the row** (ABI 85: `[-inf, NaN, ...]`, a suppressed word's only number written out):
/// the pick names word zero beside no candidate, which is no token, so the seat ends and the chained
/// step behind it, run on word zero, is poisoned as well.
///
/// **Mutation caught.** Settling the whole round when one pick is no token, or poisoning every seat
/// of a round whose collect carried a row of no token (the ticket-wide refusal it replaces): the
/// other seats' next steps refuse and the test fails. Reading a greedy pick's token without its
/// candidates (`ChainPick::token`): the masked row's seat steps again on word zero from the round in
/// flight and the test fails.
#[test]
fn a_nan_row_on_one_chained_seat_ends_that_seat_alone() {
    for masked in [false, true] {
        a_nan_row_on_one_chained_seat_ends_that_seat_alone_with(masked);
    }
}

fn a_nan_row_on_one_chained_seat_ends_that_seat_alone_with(masked: bool) {
    let slots: Vec<RequestSlotId> = (0..4).map(RequestSlotId::new).collect();
    let nan_seat = 2_u32;
    let mut runs: Vec<Vec<SeatPick>> = Vec::new();
    for chained in [false, true] {
        let mut behaviour = Behaviour::conforming();
        behaviour.nan_rows_of_seat = Some((nan_seat, 9));
        behaviour.nan_rows_keep_a_masked_word = masked;
        let (mut fixture, mut executor) = non_rewinding(4, behaviour, chained);
        for slot in &slots {
            open_plain(&mut executor, *slot);
        }
        let mut state: Vec<Option<(u32, u64)>> =
            (0..4_u32).map(|seat| Some((seat + 1, 5))).collect();
        let mut run = Vec::new();
        let mut ended = false;
        for _round in 0..14 {
            let steps: Vec<BatchedStep> = slots
                .iter()
                .zip(&state)
                .filter_map(|(slot, next)| {
                    next.map(|(token, position)| BatchedStep {
                        slot: *slot,
                        token,
                        position,
                    })
                })
                .collect();
            executor.decode_batched(&steps).expect("the batch");
            for step in &steps {
                let pick = greedy(&mut executor, step.slot, step.token, step.position);
                run.push((step.slot.get(), bits(&pick)));
                if pick.token == GreedyPickRepr::NONE_TOKEN || pick.candidates == 0 {
                    // the request ends on a row with no candidate, and its seat goes
                    assert_eq!(step.slot.get(), nan_seat, "another seat's row was NaN");
                    assert_eq!(
                        pick.token,
                        if masked {
                            0
                        } else {
                            GreedyPickRepr::NONE_TOKEN
                        },
                        "the pick of the row with no candidate"
                    );
                    if chained {
                        assert!(
                            executor
                                .decode_greedy(step.slot, 0, step.position + 1)
                                .is_err(),
                            "the seat behind a pick that is no token stepped again"
                        );
                    }
                    executor.release_seat(step.slot).expect("released");
                    state[step.slot.get() as usize] = None;
                    ended = true;
                } else {
                    state[step.slot.get() as usize] = Some((pick.token, step.position + 1));
                }
            }
        }
        assert!(ended, "the NaN seat never ended, so this says nothing");
        for (slot, next) in slots.iter().zip(&state) {
            if next.is_some() {
                executor.release_seat(*slot).expect("released");
            }
        }
        runs.push(run);
        fixture.shutdown();
    }
    assert_eq!(
        runs[0], runs[1],
        "every other seat answers the unchained road's picks"
    );

    // One seat alone: every chained pick no token, the step behind it answers no token too.
    let slot = RequestSlotId::new(0);
    let mut behaviour = Behaviour::conforming();
    behaviour.chained_picks_are_not_tokens = true;
    let (mut fixture, mut executor) = non_rewinding(2, behaviour, true);
    open_plain(&mut executor, slot);
    let pick = greedy(&mut executor, slot, 3, 5);
    assert_eq!(pick.token, GreedyPickRepr::NONE_TOKEN, "the NaN row's pick");
    assert!(
        executor.decode_greedy(slot, 1, 6).is_err(),
        "a seat behind a pick that is no token stepped again"
    );
    executor.release_seat(slot).expect("released");
    fixture.shutdown();
}

/// **An adopted pick with no candidate is answered as it is and starts no chain behind it** (the review of `9edf74d9b`):
/// one seat that cannot rewind, its rows masked from position 12 (ABI 85: word zero at negative infinity, nothing else a
/// number), another seat's prompt chunk settling the chain while the step at 12 is in flight. The settled step is adopted
/// with its record (word zero, no candidate); the seat's step at 12 is answered that record, the unchained road's bit for
/// bit, and no chained round is enqueued behind it, since the record chooses no token (`GreedyPickRepr::chosen`).
///
/// **Mutation caught.** Admitting an adopted pick by its token word alone (`pick.token != NONE_TOKEN`, the rule before
/// the review): the step at 12 is answered from the adopted pick inside a chained round, which enqueues the round after
/// on word zero, and a chain stands in flight.
#[test]
fn an_adopted_pick_with_no_candidate_is_answered_and_chains_nothing() {
    let slot = RequestSlotId::new(0);
    let other = RequestSlotId::new(1);
    let masked_from = 12_u64;
    let mut runs = Vec::new();
    for chained in [false, true] {
        let mut behaviour = Behaviour::conforming();
        behaviour.nan_rows_of_seat = Some((slot.get(), masked_from));
        behaviour.nan_rows_keep_a_masked_word = true;
        let (mut fixture, mut executor) = non_rewinding(2, behaviour, chained);
        open_plain(&mut executor, slot);
        executor.open_request(other, false);
        assert_eq!(executor.reserve_seat(other, 64).expect("an answer"), None);
        let mut token = 3_u32;
        let mut run = Vec::new();
        for position in 5_u64..=masked_from {
            let pick = greedy(&mut executor, slot, token, position);
            run.push(bits(&pick));
            token = pick.token;
            if position + 1 == masked_from {
                if chained {
                    assert_eq!(
                        executor.chain_in_flight(),
                        Some(masked_from),
                        "the masked step is in flight"
                    );
                }
                executor
                    .prefill(other, &[1, 2], 0, false)
                    .expect("another seat's prompt chunk");
                if chained {
                    assert_eq!(executor.chain_in_flight(), None, "the prefill settled it");
                    assert!(executor.stands_ahead(slot), "the masked step was adopted");
                }
            }
        }
        let last = run.last().copied().expect("a pick");
        assert_eq!(
            last,
            (0, 0, f32::NEG_INFINITY.to_bits()),
            "the masked row's record: word zero, no candidate"
        );
        assert_eq!(
            executor.chain_in_flight(),
            None,
            "a chain was enqueued behind a pick that chooses no token"
        );
        assert_each_position_once(slot.get());
        executor.release_seat(slot).expect("released");
        runs.push(run);
        fixture.shutdown();
    }
    assert_eq!(
        runs[0], runs[1],
        "the adopted record is the unchained road's"
    );
}

/// **A batch that names a seat a settle poisons is not dispatched past the settle** (the review of `9edf74d9b`): five
/// seats that cannot rewind, seat 2's rows masked from position 9 (no candidate). Four seats ride the chain; once seat
/// 2's pick has no candidate, its step behind it already ran on the device on word zero. The next batch names seat 2
/// again beside a seat the chain never carried, so the round settles: the three others' steps are adopted and answered
/// from their picks, the settle poisons seat 2, and the rest of the batch (seat 2 and the fresh seat) is not dispatched:
/// seat 2's own step refuses as a poisoned seat and the fresh seat steps alone. Every other seat answers the unchained road's picks.
///
/// **Mutation caught.** No check of the rest after the settle (`any_poisoned(&rest)`): the rest is dispatched with seat
/// 2 at a position it has already folded, the fixture refuses it and the batch fails.
#[test]
fn a_batch_retried_after_a_settle_leaves_the_seat_it_poisoned_out() {
    let slots: Vec<RequestSlotId> = (0..5).map(RequestSlotId::new).collect();
    let masked_seat = 2_u32;
    let masked_from = 9_u64;
    let fresh = slots[4];
    let mut runs: Vec<Vec<SeatPick>> = Vec::new();
    for chained in [false, true] {
        let mut behaviour = Behaviour::conforming();
        behaviour.nan_rows_of_seat = Some((masked_seat, masked_from));
        behaviour.nan_rows_keep_a_masked_word = true;
        let (mut fixture, mut executor) = non_rewinding(5, behaviour, chained);
        for slot in &slots {
            open_plain(&mut executor, *slot);
        }
        let mut state: Vec<(u32, u64)> = (0..5_u32).map(|seat| (seat + 1, 5)).collect();
        let mut run = Vec::new();
        let mut retried = false;
        for _round in 0..8 {
            let ended = !retried && state[masked_seat as usize].1 > masked_from;
            let steps: Vec<BatchedStep> = slots
                .iter()
                .zip(&state)
                .filter(|(slot, _)| ended || **slot != fresh)
                .map(|(slot, (token, position))| BatchedStep {
                    slot: *slot,
                    token: *token,
                    position: *position,
                })
                .collect();
            if ended {
                retried = true;
            }
            executor.decode_batched(&steps).expect("the batch");
            for step in &steps {
                if step.slot.get() == masked_seat && step.position > masked_from {
                    if chained {
                        let refused = executor
                            .decode_greedy(step.slot, step.token, step.position)
                            .expect_err(
                                "the seat behind a pick that chooses no token stepped again",
                            );
                        assert!(
                            format!("{refused:?}").contains("release it"),
                            "refused as a poisoned seat: {refused:?}"
                        );
                    }
                    executor.release_seat(step.slot).expect("released");
                    state[masked_seat as usize].1 = u64::MAX;
                    continue;
                }
                let pick = greedy(&mut executor, step.slot, step.token, step.position);
                if step.slot.get() != masked_seat {
                    run.push((step.slot.get(), bits(&pick)));
                }
                state[step.slot.get() as usize] = (pick.token, step.position + 1);
            }
            if state[masked_seat as usize].1 == u64::MAX {
                break;
            }
        }
        assert!(retried, "the batch was never retried, so this says nothing");
        for slot in &slots {
            if *slot != RequestSlotId::new(masked_seat) {
                executor.release_seat(*slot).expect("released");
            }
        }
        runs.push(run);
        fixture.shutdown();
    }
    assert_eq!(
        runs[0], runs[1],
        "every other seat answers the unchained road's picks"
    );
}

/// **A verify round leaves out a seat its own settle poisons and verifies the healthy runs** (the review of
/// `8bdb5ba7b`, High 2): seat 0 rides the chain, its rows masked from position 9 (no candidate), so its chained step at
/// 10 ran behind a pick that is no token. A verify round names it beside two prompted seats: the round's settle poisons
/// seat 0, which is left out, the two healthy runs are verified as one round, and seat 0's own step refuses as a
/// poisoned seat.
///
/// **Mutation caught.** No recheck after the settle (the round as offered): the call names seat 0, the fixture refuses
/// the position it has already folded (a device would verify over its undefined state), and nothing is prepared.
#[test]
fn a_verify_round_leaves_out_a_seat_its_settle_poisoned() {
    let masked = RequestSlotId::new(0);
    let healthy = [RequestSlotId::new(1), RequestSlotId::new(2)];
    let masked_from = 9_u64;
    let mut behaviour = Behaviour::conforming();
    behaviour.nan_rows_of_seat = Some((masked.get(), masked_from));
    behaviour.nan_rows_keep_a_masked_word = true;
    let (mut fixture, mut executor) = non_rewinding(3, behaviour, true);
    for slot in healthy {
        assert_eq!(executor.reserve_seat(slot, 16).expect("an answer"), None);
        for (position, token) in [(0_u64, 11_u32), (1, 12)] {
            executor
                .decode(slot, token, position)
                .expect("a prompt step");
        }
    }
    open_plain(&mut executor, masked);
    let mut token = 3_u32;
    let mut last = None;
    for position in 5_u64..=masked_from {
        let pick = greedy(&mut executor, masked, token, position);
        token = pick.token;
        last = Some(pick);
    }
    assert_eq!(
        last.map(|pick| pick.candidates),
        Some(0),
        "the masked row's pick has no candidate"
    );
    assert_eq!(
        executor.chain_in_flight(),
        Some(masked_from + 1),
        "the step behind it ran on the device"
    );
    let runs = [
        DraftRun {
            slot: masked,
            position: masked_from + 1,
            tokens: vec![0],
        },
        DraftRun {
            slot: healthy[0],
            position: 2,
            tokens: vec![21, 22, 23],
        },
        DraftRun {
            slot: healthy[1],
            position: 2,
            tokens: vec![31, 32],
        },
    ];
    assert_eq!(
        executor.prepare_verify_batch(&runs).expect("an answer"),
        2,
        "the healthy runs are the round"
    );
    assert_eq!(executor.verify_run(&runs[1]).expect("held rows").len(), 3);
    assert_eq!(executor.verify_run(&runs[2]).expect("held rows").len(), 2);
    let refused = executor
        .decode_greedy(masked, 0, masked_from + 1)
        .expect_err("the poisoned seat stepped");
    assert!(
        format!("{refused:?}").contains("release it"),
        "refused as a poisoned seat: {refused:?}"
    );
    for slot in [masked, healthy[0], healthy[1]] {
        executor.release_seat(slot).expect("released");
    }
    fixture.shutdown();
}

/// **A poisoned seat keeps its mark through a truncation the backend refuses** (the review of `8bdb5ba7b`, High 3):
/// seat 0's chained step at 10 ran behind a pick with no candidate (rows masked from 9), and the settle poisons it. A
/// truncation into its positions is refused (a seat that cannot rewind), so the seat is still poisoned and its next step
/// refuses by name; a truncation to nothing, which the backend accepts, clears the mark and the seat steps from zero.
///
/// **Mutation caught.** Clearing the mark before the backend's answer (the truncation's body before the review): the
/// refused truncation leaves the seat unmarked and its step at 11 runs over a state nothing can say.
#[test]
fn a_poisoned_seat_keeps_its_mark_through_a_refused_truncation() {
    let masked = RequestSlotId::new(0);
    let masked_from = 9_u64;
    let mut behaviour = Behaviour::conforming();
    behaviour.nan_rows_of_seat = Some((masked.get(), masked_from));
    behaviour.nan_rows_keep_a_masked_word = true;
    let (mut fixture, mut executor) = non_rewinding(2, behaviour, true);
    open_plain(&mut executor, masked);
    let mut token = 3_u32;
    for position in 5_u64..=masked_from {
        token = greedy(&mut executor, masked, token, position).token;
    }
    assert_eq!(executor.chain_in_flight(), Some(masked_from + 1));
    assert!(
        executor.truncate_seat(masked, 7).is_err(),
        "a seat that cannot rewind refuses a truncation into its positions"
    );
    let refused = executor
        .decode_greedy(masked, 0, masked_from + 2)
        .expect_err("the poisoned seat stepped after a refused truncation");
    assert!(
        format!("{refused:?}").contains("release it"),
        "refused as a poisoned seat: {refused:?}"
    );
    executor
        .truncate_seat(masked, 0)
        .expect("a truncation to nothing");
    fixture::nan_rows_of_seat(None);
    assert_eq!(executor.reserve_seat(masked, 16).expect("an answer"), None);
    executor
        .decode(masked, 11, 0)
        .expect("a seat truncated to nothing steps from zero");
    executor.release_seat(masked).expect("released");
    fixture.shutdown();
}

/// **A refused chained enqueue (`BUSY`) falls back to the unchained road, mid-stream and with a
/// step adopted** (ABI 44): while the backend declines, nothing is in flight, an adopted step is
/// still answered from its pick (never run again), and once it accepts again the chain resumes;
/// every pick equals the unchained road's.
#[test]
fn a_busy_chained_enqueue_falls_back_to_the_unchained_road_on_a_seat_that_cannot_rewind() {
    let slot = RequestSlotId::new(0);
    let other = RequestSlotId::new(1);
    let mut runs = Vec::new();
    for chained in [false, true] {
        let (mut fixture, mut executor) = non_rewinding(2, Behaviour::conforming(), chained);
        open_plain(&mut executor, slot);
        executor.open_request(other, false);
        assert_eq!(executor.reserve_seat(other, 64).expect("an answer"), None);
        let mut token = 2_u32;
        let mut run = Vec::new();
        for position in 3_u64..33 {
            if position == 10 {
                // a step adopted, then the backend declines every chained enqueue
                executor
                    .prefill(other, &[1], 0, false)
                    .expect("another seat's prompt chunk");
                fixture::chained_enqueue_is_busy(true);
            }
            if position == 20 {
                fixture::chained_enqueue_is_busy(false);
            }
            let pick = greedy(&mut executor, slot, token, position);
            run.push(bits(&pick));
            token = pick.token;
            if chained && (10..20).contains(&position) {
                assert_eq!(executor.chain_in_flight(), None, "{position}: declined");
            }
            if chained && position >= 21 {
                assert!(executor.chain_in_flight().is_some(), "{position}: resumed");
            }
        }
        assert_each_position_once(0);
        executor.release_seat(slot).expect("released");
        runs.push(run);
        fixture.shutdown();
    }
    assert_eq!(runs[0], runs[1], "the fallback answers the unchained picks");
}

/// **A declined chain's adopted steps answer only their own seats; the round's other seats run as one pass** (the Gemma 4
/// 31B pair at 32 clients, 2026-12-08): two seats ride the chain, a prompt chunk settles it (both adopt their step in
/// flight), the backend declines the chained enqueue of a round that names the two adopted seats beside two seats the
/// chain never carried (as a Gemma 4 seat that drafts refuses a round it is in) and would take one seat's alone. The two
/// adopted steps are answered from their picks and the two others by one batched call; every pick equals the unchained
/// road's.
///
/// **Mutation caught.** Answering the round with the adopted count alone (`PreparedRows::still_held`'s figure, the
/// adapter before 2026-12-08): the two seats outside the chain each run a pass of one row. Letting a step adopted from
/// the round of two ride a chain of its own (`HeldPick::together` ignored): each adopted seat runs a chained pass of one
/// row. Either way the round's calls are more than its one batch.
#[test]
fn a_declined_chains_adopted_steps_leave_the_rounds_other_seats_one_pass() {
    let slots: Vec<RequestSlotId> = (0..5).map(RequestSlotId::new).collect();
    let mut runs: Vec<Vec<SeatPick>> = Vec::new();
    for chained in [false, true] {
        let (mut fixture, mut executor) = non_rewinding(6, Behaviour::conforming(), chained);
        for slot in &slots[..4] {
            open_plain(&mut executor, *slot);
        }
        executor.open_request(slots[4], false);
        assert_eq!(
            executor.reserve_seat(slots[4], 64).expect("an answer"),
            None
        );
        // seats 0 and 1 decode from the start, seats 2 and 3 join once the chain was declined
        let mut state: Vec<Option<(u32, u64)>> = vec![Some((1, 4)), Some((2, 5)), None, None];
        let mut run = Vec::new();
        for round in 0..8_u32 {
            if round == 4 {
                executor
                    .prefill(slots[4], &[1, 2], 0, false)
                    .expect("a prompt chunk beside the chain");
                fixture::chained_enqueue_is_busy(true);
                state[2] = Some((3, 6));
                state[3] = Some((4, 7));
            }
            let steps: Vec<BatchedStep> = slots
                .iter()
                .zip(&state)
                .filter_map(|(slot, next)| {
                    next.map(|(token, position)| BatchedStep {
                        slot: *slot,
                        token,
                        position,
                    })
                })
                .collect();
            let calls = fixture::batched_steps().len();
            assert_eq!(
                executor.decode_batched(&steps).expect("the batch"),
                steps.len(),
                "round {round}: every step of the round is answered"
            );
            fixture::chained_enqueue_is_busy(false);
            for step in &steps {
                let pick = greedy(&mut executor, step.slot, step.token, step.position);
                run.push((step.slot.get(), bits(&pick)));
                state[step.slot.get() as usize] = Some((pick.token, step.position + 1));
            }
            if round == 4 {
                let widths: Vec<usize> = fixture::batched_steps()[calls..]
                    .iter()
                    .map(Vec::len)
                    .collect();
                let expected = if chained { vec![2] } else { vec![4] };
                assert_eq!(
                    widths, expected,
                    "chained={chained}: the round's device calls"
                );
            }
        }
        for seat in 0..4 {
            assert_each_position_once(seat);
        }
        for slot in &slots[..4] {
            executor.release_seat(*slot).expect("released");
        }
        runs.push(run);
        fixture.shutdown();
    }
    assert_eq!(
        runs[0], runs[1],
        "the round answers the unchained road's picks"
    );
}

/// **A chained seat that cannot rewind is swapped out with its adopted step and comes back to
/// take it** (hazard 1, ADR-0055): the park settles the chain, the seat is parked where it stands
/// (one position past its request, the fixture refusing any other count) with the step's pick,
/// and after the swap-in the request takes that step from the pick and the stream goes on equal
/// to the unchained road's, which parks at the request's own position.
///
/// **Mutation caught.** Parking at the request's position: the fixture's park misses (the seat
/// stands one further) and the swap is refused. Dropping the pick at the park instead of carrying
/// it: the step is run again after the swap-in at a position already folded, and refused.
#[test]
fn a_chained_seat_that_cannot_rewind_is_swapped_with_its_adopted_step() {
    let slot = RequestSlotId::new(0);
    let handle = 900_u64;
    let mut runs = Vec::new();
    for chained in [false, true] {
        let (mut fixture, mut executor) = non_rewinding(2, Behaviour::conforming(), chained);
        open_plain(&mut executor, slot);
        let mut token = 4_u32;
        let mut run = Vec::new();
        for position in 6_u64..30 {
            if position == 15 {
                assert!(
                    executor
                        .swap_out_seat(slot, position as usize, handle)
                        .expect("a swap"),
                    "the swap landed"
                );
                assert!(!executor.stands_ahead(slot), "the seat went with the swap");
                assert_eq!(
                    executor
                        .swap_in_seat(slot, handle, position as usize)
                        .expect("a swap-in"),
                    Some(position as usize),
                    "the seat came back at its request's position"
                );
            }
            let pick = greedy(&mut executor, slot, token, position);
            run.push(bits(&pick));
            token = pick.token;
        }
        assert_each_position_once(0);
        executor.release_seat(slot).expect("released");
        runs.push(run);
        fixture.shutdown();
    }
    assert_eq!(
        runs[0], runs[1],
        "the swapped stream equals the unchained one"
    );
}

/// **A seat id reused after a release never sees the old request's adopted pick** (requirement a):
/// the release drops it with the seat, the next request's open moves the slot's epoch, and a first
/// step of the new request naming exactly the triple the old pick was held for runs on the device.
/// A seat its last request left ahead and did not release is poisoned at the next open rather than
/// stepped on.
#[test]
fn a_reused_seat_never_takes_the_last_requests_adopted_pick() {
    let slot = RequestSlotId::new(0);
    let other = RequestSlotId::new(1);
    let (mut fixture, mut executor) = non_rewinding(2, Behaviour::conforming(), true);
    open_plain(&mut executor, slot);
    executor.open_request(other, false);
    assert_eq!(executor.reserve_seat(other, 64).expect("an answer"), None);
    let first = greedy(&mut executor, slot, 3, 5);
    executor
        .prefill(other, &[1], 0, false)
        .expect("another seat's prompt chunk");
    assert!(
        executor.stands_ahead(slot),
        "the step in flight was adopted"
    );
    // the request ends; its seat is released with the adopted step
    executor.release_seat(slot).expect("released");
    assert!(!executor.stands_ahead(slot));
    open_plain(&mut executor, slot);
    let before = fixture::batched_steps().len();
    let fresh = greedy(&mut executor, slot, first.token, 6);
    assert!(
        fixture::batched_steps().len() > before,
        "the new request's first step was answered without a device step"
    );
    assert_eq!(
        fresh.token,
        GreedyPickRepr::of_row(&expected_row(VOCAB, 0, first.token, 6)).token,
        "the new request's first step is its own"
    );

    // A seat left ahead without a release is poisoned at the next open.
    executor
        .prefill(other, &[2], 1, false)
        .expect("another seat's prompt chunk");
    assert!(executor.stands_ahead(slot));
    open_plain(&mut executor, slot);
    assert!(
        executor.decode_greedy(slot, fresh.token, 7).is_err(),
        "a seat standing ahead of a new request was stepped on"
    );
    executor.release_seat(slot).expect("released");
    fixture.shutdown();
}

/// **A request open drops what its slot held, and an adopted pick is never dropped silently** (requirement a, hazard
/// 2): an open drops the slot's picks; an adopted pick survives the take of the step before it and the batch that still
/// asks that step, and one dropped untaken is reported: here, rows of seats that rewind (the default), as a step to cut
/// the seat back to (ADR-0062 amendment of 2026-12-05 on the chained pick kept beside a prompt chunk).
#[test]
fn an_open_drops_the_slots_picks_and_adopted_ones_are_never_dropped_silently() {
    let step = |slot: u32, token: u32, position: u64| BatchedStep {
        slot: RequestSlotId::new(slot),
        token,
        position,
    };
    let pick = |token: u32| RowPick {
        token,
        candidates: 8,
        value: 1.0,
    };
    let mut prepared = PreparedRows::new();
    prepared.hold_pick(step(0, 1, 5), pick(2));
    prepared.open_slot(RequestSlotId::new(0));
    assert_eq!(
        prepared.take_pick(RequestSlotId::new(0), 1, 5),
        None,
        "a pick held for the last request on the seat was handed to the next"
    );
    assert!(prepared.take_dropped_ahead().is_empty());

    // an ordinary pick of step 5 with the chain's adopted step 6 behind it
    prepared.hold_pick(step(0, 1, 5), pick(2));
    prepared.adopt_pick(step(0, 2, 6), pick(3));
    assert_eq!(prepared.still_held(&[step(0, 1, 5)]), Some(2));
    assert_eq!(
        prepared.take_pick(RequestSlotId::new(0), 1, 5),
        Some(pick(2).into())
    );
    assert!(
        prepared.holds_adopted(RequestSlotId::new(0)),
        "the step behind it"
    );
    assert_eq!(
        prepared.take_pick(RequestSlotId::new(0), 2, 6),
        Some(pick(3).into())
    );
    assert!(prepared.take_dropped_ahead().is_empty());

    // an adopted pick nobody asks for, or asked for at another token, is reported
    prepared.adopt_pick(step(1, 2, 6), pick(3));
    assert_eq!(prepared.still_held(&[step(0, 4, 9)]), None);
    assert_eq!(prepared.take_cut_back(), vec![step(1, 2, 6)]);
    prepared.adopt_pick(step(1, 2, 6), pick(3));
    assert_eq!(prepared.take_pick(RequestSlotId::new(1), 5, 6), None);
    assert_eq!(prepared.take_cut_back(), vec![step(1, 2, 6)]);
    // an open over an adopted pick is reported; a release (drop) is not
    prepared.adopt_pick(step(1, 2, 6), pick(3));
    prepared.open_slot(RequestSlotId::new(1));
    assert_eq!(prepared.take_cut_back(), vec![step(1, 2, 6)]);
    prepared.adopt_pick(step(1, 2, 6), pick(3));
    prepared.drop_slot(RequestSlotId::new(1));
    assert!(prepared.take_cut_back().is_empty());
    // none of it poisons a seat that rewinds
    assert!(prepared.take_dropped_ahead().is_empty());
}

/// **A request that may draft never chains on seats that cannot rewind, and a seat whose step a
/// chain adopted is not offered to a verify round** (hazard 4): a drafting request takes the
/// unchained road from its first step; with a plain seat's step adopted, a verify round naming it
/// is not prepared (each seat then steps or verifies on its own) and the plain seat's step is
/// still answered from its pick, without a device step.
#[test]
fn a_drafting_seat_never_chains_and_an_adopted_seat_is_not_offered_to_a_verify_round() {
    let plain = RequestSlotId::new(0);
    let drafting = RequestSlotId::new(1);
    let (mut fixture, mut executor) = non_rewinding(2, Behaviour::conforming(), true);
    executor.open_request(drafting, true);
    executor.select_row_argmax(drafting, true);
    let mut token = 1_u32;
    for position in 2_u64..8 {
        token = greedy(&mut executor, drafting, token, position).token;
        assert_eq!(executor.chain_in_flight(), None, "a drafting seat chained");
    }
    assert_eq!(executor.chained_discovery(), None, "nothing was enqueued");

    open_plain(&mut executor, plain);
    let first = greedy(&mut executor, plain, 3, 5);
    assert_eq!(executor.chain_in_flight(), Some(6));
    let runs = [
        DraftRun {
            slot: plain,
            position: 6,
            tokens: vec![first.token],
        },
        DraftRun {
            slot: drafting,
            position: 8,
            tokens: vec![token, 2],
        },
    ];
    assert_eq!(
        executor.prepare_verify_batch(&runs).expect("an answer"),
        0,
        "a verify round was prepared over a seat whose step already ran"
    );
    assert!(executor.stands_ahead(plain), "the step was adopted");
    let before = fixture::batched_steps().len();
    let _second = greedy(&mut executor, plain, first.token, 6);
    // the step was answered from its pick, and as one of a round it rides no chain of its own
    let logged = fixture::batched_steps();
    assert_eq!(
        logged.get(before..).map(<[_]>::len),
        Some(0),
        "the adopted step ran again: {logged:?}"
    );
    assert_each_position_once(0);
    executor.release_seat(plain).expect("released");
    executor.release_seat(drafting).expect("released");
    fixture.shutdown();
}

/// **Seats that stand one step ahead cost the others of their round nothing** (NemoChonk Nano on two R9700s, 37 seats,
/// 2026-12-26): two answers that have just begun each step alone and chain their next step, three seats that may draft stand
/// beside them. The round is one batched call of the three, whether a verify was offered first or not, the two take what is
/// held for them without a device step, and the round after is one call of all five. Seats that rewind ride
/// the chain, and none of their calls is one seat's. Every road answers the picks of the unchained one.
///
/// **Mutation caught.** Answering the round with the adopted count (`beside_adopted` never set): the three step one by one.
/// Leaving the adopted steps free to ride chains of their own (`PreparedRows::answer_together` empty): each of the two runs a
/// pass of its own in every round. A verify that says nothing of the adopted steps: `verify_beside_adopted` is false and this
/// fails.
#[test]
fn two_seats_a_step_ahead_leave_the_rounds_others_one_pass() {
    for rewinds in [false, true] {
        let unchained = two_seats_beside_three(rewinds, false, false);
        for verify in [false, true] {
            assert_eq!(
                two_seats_beside_three(rewinds, true, verify),
                unchained,
                "rewinds={rewinds}, verify={verify}: the unchained road's picks"
            );
        }
    }
}

/// [`two_seats_a_step_ahead_leave_the_rounds_others_one_pass`]'s rounds on one road, and every pick they answered.
fn two_seats_beside_three(rewinds: bool, chained: bool, verify: bool) -> Vec<SeatPick> {
    let slots: Vec<RequestSlotId> = (0..5).map(RequestSlotId::new).collect();
    let (mut fixture, mut executor) = if rewinds {
        let (fixture, mut executor, _binding, port, workspace) = create_model_bound_parts_seated(
            VOCAB,
            Behaviour::conforming(),
            conforming_tables(),
            6,
            &|_| {},
        );
        std::mem::forget((port, workspace));
        executor.set_rewinds(true);
        executor.set_chained_greedy(chained);
        (fixture, executor)
    } else {
        non_rewinding(6, Behaviour::conforming(), chained)
    };
    let mut state: Vec<(u32, u64)> = (0..5).map(|seat| (seat, 4 + u64::from(seat))).collect();
    let mut run = Vec::new();
    for slot in &slots[2..] {
        executor.open_request(*slot, true);
        executor.select_row_argmax(*slot, true);
    }
    for (slot, next) in slots.iter().zip(&mut state).take(2) {
        open_plain(&mut executor, *slot);
        let pick = greedy(&mut executor, *slot, next.0, next.1);
        run.push((slot.get(), bits(&pick)));
        *next = (pick.token, next.1 + 1);
    }
    let ahead = chained && !rewinds;
    for round in 0..4 {
        let steps: Vec<BatchedStep> = slots
            .iter()
            .zip(&state)
            .map(|(slot, (token, position))| BatchedStep {
                slot: *slot,
                token: *token,
                position: *position,
            })
            .collect();
        let calls = fixture::batched_steps().len();
        if verify && ahead && round == 0 {
            let runs: Vec<DraftRun> = steps
                .iter()
                .map(|step| DraftRun {
                    slot: step.slot,
                    position: step.position,
                    tokens: if step.slot.get() < 2 {
                        vec![step.token]
                    } else {
                        vec![step.token, 2]
                    },
                })
                .collect();
            assert_eq!(executor.prepare_verify_batch(&runs).expect("an answer"), 0);
            assert!(executor.verify_beside_adopted());
        }
        assert_eq!(executor.decode_batched(&steps).expect("the batch"), 5);
        for (step, next) in steps.iter().zip(&mut state) {
            let pick = greedy(&mut executor, step.slot, step.token, step.position);
            run.push((step.slot.get(), bits(&pick)));
            *next = (pick.token, step.position + 1);
        }
        let widths: Vec<usize> = fixture::batched_steps()[calls..]
            .iter()
            .map(Vec::len)
            .collect();
        let road = format!("rewinds={rewinds}, chained={chained}, verify={verify}, round {round}");
        if rewinds {
            // (such a round rides the chain: its fresh seats' pass, and the round after in one of all five)
            assert!(
                !widths.is_empty() && widths.iter().all(|width| *width >= 4),
                "{road}: {widths:?}"
            );
        } else {
            let expected = if ahead && round == 0 { 3 } else { 5 };
            assert_eq!(widths, [expected], "{road}: the round's device calls");
        }
    }
    if !rewinds {
        for seat in 0..5 {
            assert_each_position_once(seat);
        }
    }
    for slot in &slots {
        executor.release_seat(*slot).expect("released");
    }
    fixture.shutdown();
    run
}

/// **A seat the break-even held undrafted settles its chained step before it drafts again** (the review of cda89ea68,
/// Medium 1): a plain seat that cannot rewind rides the chain, its next step in flight; told it drafts again
/// (`resume_drafting`), the executor collects the chain and adopts the step, so nothing stays in flight, the seat stands
/// one step ahead, its verify from the step's position is its ordinary steps (no row, no device word), and that step is
/// answered from the adopted pick: no position is stepped twice.
///
/// **Mutation caught.** Turning the seat to drafting without the settle: the chained step is still in flight after the
/// resume and this fails.
#[test]
fn a_resumed_seat_settles_its_chained_step_before_it_drafts() {
    let seat = RequestSlotId::new(0);
    let (mut fixture, mut executor) = non_rewinding(2, Behaviour::conforming(), true);
    open_plain(&mut executor, seat);
    let first = greedy(&mut executor, seat, 3, 5);
    assert_eq!(
        executor.chain_in_flight(),
        Some(6),
        "the next step rides the chain"
    );
    executor.resume_drafting(seat);
    assert_eq!(
        executor.chain_in_flight(),
        None,
        "the resume left the chained step in flight"
    );
    assert!(executor.stands_ahead(seat), "the step was adopted");
    let before = fixture::batched_steps().len();
    let run = DraftRun {
        slot: seat,
        position: 6,
        tokens: vec![first.token, 2, 3],
    };
    assert!(
        executor.verify_run(&run).expect("an answer").is_empty(),
        "a verify ran over the adopted step"
    );
    let _second = greedy(&mut executor, seat, first.token, 6);
    assert_eq!(
        fixture::batched_steps().len(),
        before,
        "the adopted step ran again"
    );
    assert_each_position_once(0);
    executor.release_seat(seat).expect("released");
    fixture.shutdown();
}

/// **An open without a release never hands the last request's held pick to the next request on the
/// seat** (requirement a): the open's drop is the one request boundary a held pick is keyed against.
/// A batch holds a pick for seat 0's next step; the request ends without taking it and keeps its
/// seat warm (no release); the next request opens on the seat and asks exactly that triple, and its
/// step runs on the device.
///
/// **Mutation caught.** Dropping nothing at the open (`PreparedRows::open_slot` without its drop):
/// the old pick is handed to the new request without a device step and this fails.
#[test]
fn an_open_without_a_release_never_hands_the_last_requests_pick_to_the_next() {
    let (mut fixture, mut executor, _binding) = create_model_bound_executor_with_seats(VOCAB, 4);
    executor.set_chained_greedy(false);
    let (first, second) = (RequestSlotId::new(0), RequestSlotId::new(1));
    open_plain(&mut executor, first);
    open_plain(&mut executor, second);
    let steps = [
        BatchedStep {
            slot: first,
            token: 1,
            position: 5,
        },
        BatchedStep {
            slot: second,
            token: 2,
            position: 7,
        },
    ];
    assert_eq!(executor.decode_batched(&steps).expect("the batch"), 2);
    let _ = greedy(&mut executor, second, 2, 7);
    // seat 0's request ends without its step; the next request opens on the warm seat
    open_plain(&mut executor, first);
    let before = fixture::batched_steps().len();
    let _ = greedy(&mut executor, first, 1, 5);
    assert_eq!(
        fixture::batched_steps().len(),
        before + 1,
        "the new request was answered from the last request's pick"
    );
    fixture.shutdown();
}

/// **A seat whose release is refused after its park landed is poisoned, not stepped one position
/// short** (finding 5): the swap of a chained seat that cannot rewind parks it one position past
/// its request with its adopted pick, the release that follows is refused, the parked copy goes
/// back, and the seat, standing ahead with its pick gone, refuses its next step by name.
///
/// **Mutation caught.** Not poisoning on the refused release: the next step starts its own chain at
/// a position the seat has already folded and the fixture's refusal, not the poison, answers it.
#[test]
fn a_refused_release_after_a_park_poisons_a_seat_standing_ahead() {
    let slot = RequestSlotId::new(0);
    let (mut fixture, mut executor) = non_rewinding(2, Behaviour::conforming(), true);
    open_plain(&mut executor, slot);
    let mut token = 4_u32;
    for position in 6_u64..12 {
        token = greedy(&mut executor, slot, token, position).token;
    }
    assert_eq!(executor.chain_in_flight(), Some(12));
    fixture::refuse_only(Some(
        tenta_device::plugin::groups::GroupFunction::ReleaseSeat,
    ));
    assert!(
        executor.swap_out_seat(slot, 12, 900).is_err(),
        "the refused release is the swap's refusal"
    );
    fixture::refuse_only(None);
    let refused = executor
        .decode_greedy(slot, token, 12)
        .expect_err("a seat left ahead stepped");
    assert!(
        refused.to_string().contains("did not commit"),
        "the seat was not poisoned: {refused}"
    );
    executor.release_seat(slot).expect("released");
    fixture.shutdown();
}

/// **A seat already poisoned stays poisoned when its release is refused** (review 2, low 1): a seat
/// behind a pick that is no token is poisoned, its release is refused by the backend, and
/// `forget_verifies` must not have cleared the mark, so the seat still refuses its next step by name.
///
/// **Mutation caught.** Reading the poisoned mark after `forget_verifies` in `release_seat`: the
/// refused release leaves the seat unmarked and the next step is let through to a state nothing knows.
#[test]
fn a_poisoned_seat_whose_release_is_refused_stays_poisoned() {
    let slot = RequestSlotId::new(0);
    let mut behaviour = Behaviour::conforming();
    behaviour.chained_picks_are_not_tokens = true;
    let (mut fixture, mut executor) = non_rewinding(2, behaviour, true);
    open_plain(&mut executor, slot);
    let pick = greedy(&mut executor, slot, 3, 5);
    assert_eq!(pick.token, GreedyPickRepr::NONE_TOKEN, "the NaN row's pick");
    assert!(
        executor.decode_greedy(slot, 1, 6).is_err(),
        "a seat behind a pick that is no token stepped again"
    );
    fixture::refuse_only(Some(
        tenta_device::plugin::groups::GroupFunction::ReleaseSeat,
    ));
    assert!(
        executor.release_seat(slot).is_err(),
        "the release was refused"
    );
    fixture::refuse_only(None);
    let refused = executor
        .decode_greedy(slot, 1, 6)
        .expect_err("a poisoned seat stepped after its refused release");
    assert!(
        refused.to_string().contains("did not commit"),
        "the seat was unmarked by the refused release: {refused}"
    );
    executor.release_seat(slot).expect("released");
    fixture.shutdown();
}

/// **A request that ends on a chained seat that cannot rewind leaves the seat warm, described at
/// every token it committed** (review 2, finding 2): the step in flight is collected and its pick
/// dropped without poisoning, and the seat holds the prompt and all the request's tokens, one
/// position more than the unchained road, whose last token is never fed. The next request on the
/// seat finds it resident, not released.
///
/// **Mutation caught.** Releasing the seat at the end of the request (the old rule): nothing is
/// resident and the count is `None`.
#[test]
fn a_chained_request_leaves_its_seat_warm_at_every_token() {
    let mut counts = Vec::new();
    for chained in [false, true] {
        let (mut fixture, concrete, shared) =
            driver_executor(2, false, chained, Behaviour::conforming(), None);
        let mut driver = crate::tests::BatchingDriver::over_shaped(
            shared,
            quota_of(2),
            None,
            crate::fixture::configuration_with_ceiling(8).expect("a configuration"),
            |runtime| runtime,
        )
        .expect("a driver");
        let request = ServingRequest::generation(
            crate::tests::credential(),
            crate::fixture::MODEL,
            vec![PromptTurn::of("user", "Witaj Witaj Witaj")],
        );
        let answer = one_request(&mut driver, &request);
        let resident = driver.runtime.resident_positions(RequestSlotId::new(0));
        counts.push((answer.3 + answer.1.len(), resident));
        drop(driver);
        drop(concrete);
        fixture.shutdown();
    }
    let (described, unchained) = counts[0];
    assert_eq!(unchained, Some(described - 1), "the unchained road");
    assert_eq!(
        counts[1].1,
        Some(described),
        "the chained road leaves the seat resident at every token: {counts:?}"
    );
}

// ---- through the concurrent driver ----------------------------------------------------------

/// One run of [`driver_run`].
#[derive(Clone, Copy)]
struct DriverCell<'a> {
    seats: u32,
    chained: bool,
    /// Requests whose client leaves after a few fragments (`peer_gone`).
    leaving: &'a [u32],
    /// The end-of-sequence token, when one is set.
    eos: Option<u32>,
    /// Whether one more request is seated after a few turns (its prompt prefilled beside the chain).
    late: bool,
    /// The concrete model's `max_tokens`.
    ceiling: u64,
    /// The seat (and first position) whose rows are nothing but `NaN` on both roads.
    nan_rows_of_seat: Option<(u32, u64)>,
    /// Whether the fixture's seats can rewind (the dense road) or not (the recurrent road).
    rewinds: bool,
}

impl DriverCell<'_> {
    /// `seats` plain greedy requests to the fixture's four-token ceiling.
    const fn plain(seats: u32) -> Self {
        Self {
            seats,
            chained: true,
            leaving: &[],
            eos: None,
            late: false,
            ceiling: 4,
            nan_rows_of_seat: None,
            rewinds: false,
        }
    }
}

/// One answer as the client reads it: request id, tokens (whose count is the usage's completion
/// tokens), stop reason, prompt tokens, reused prompt tokens and text.
type Answered = (u64, Vec<u32>, String, usize, usize, String);

/// What a run answered and what the tenant's governor holds after it.
#[derive(Debug, PartialEq)]
struct DriverRun {
    answers: Vec<Answered>,
    /// Every request refused, by request id.
    failed: Vec<u64>,
    /// The tenant's governor after the run: tokens settled in the window, requests admitted in it,
    /// requests still holding concurrency.
    governor: (u64, u32, u32),
}

/// What a run told beside its answers.
struct DriverTold {
    /// What the executor discovered about group 41.
    discovered: Option<bool>,
}

/// The answers a driver gave, sorted by request.
fn answers_of(driver: &mut crate::tests::BatchingDriver) -> Vec<Answered> {
    let mut answers: Vec<Answered> = driver
        .serving
        .take_answers()
        .into_iter()
        .map(|answer| {
            (
                answer.request().get(),
                answer.committed_tokens().to_vec(),
                format!("{:?}", answer.stop_reason()),
                answer.prompt_tokens(),
                answer.reused_prefix_tokens(),
                answer.text().to_owned(),
            )
        })
        .collect();
    answers.sort();
    answers
}

/// The tenant's governor figures of a driver.
fn governor_of(driver: &crate::tests::BatchingDriver) -> (u64, u32, u32) {
    let governor = driver.serving.entry().governor();
    let tenant = crate::fixture::tenant();
    (
        governor.tokens_in_window(tenant),
        governor.requests_in_window(tenant),
        governor.in_flight(tenant),
    )
}

/// A bound executor over a fixture whose seats cannot rewind (or do), shared with a driver.
fn driver_executor(
    workspace_seats: u32,
    rewinds: bool,
    chained: bool,
    behaviour: Behaviour,
    eos: Option<u32>,
) -> (
    ConformingFixture,
    Rc<RefCell<AdapterModelStepExecutor>>,
    SharedExecutor,
) {
    let mut behaviour = behaviour;
    behaviour.seats_never_rewind = !rewinds;
    let (fixture, mut executor, _binding, port, workspace) = create_model_bound_parts_seated(
        16,
        behaviour,
        conforming_tables(),
        workspace_seats,
        &move |options| {
            if let Some(eos) = eos {
                options.eos_token = Some(eos);
            }
        },
    );
    std::mem::forget((port, workspace));
    executor.set_rewinds(rewinds);
    executor.set_chained_greedy(chained);
    let concrete = Rc::new(RefCell::new(executor));
    let shared: SharedExecutor = Rc::clone(&concrete) as SharedExecutor;
    (fixture, concrete, shared)
}

/// A quota of `seats` concurrent requests and room to spare otherwise.
fn quota_of(seats: u32) -> crate::quota::TenantQuota {
    crate::quota::TenantQuota::of(
        1_024,
        60,
        seats,
        1 << 20,
        crate::fixture::AUTHORIZATION_HORIZON_SECONDS,
    )
    .expect("a quota for every seat")
}

/// **Greedy requests to their end through the concurrent driver** over the bound adapter executor
/// and a fixture whose seats cannot rewind, chaining as `cell` says.
fn driver_run(cell: &DriverCell<'_>) -> (DriverRun, DriverTold) {
    let mut behaviour = Behaviour::conforming();
    behaviour.nan_rows_of_seat = cell.nan_rows_of_seat;
    let (mut fixture, concrete, shared) = driver_executor(
        cell.seats + 1,
        cell.rewinds,
        cell.chained,
        behaviour,
        cell.eos,
    );
    let mut driver = crate::tests::BatchingDriver::over_shaped(
        shared,
        quota_of(cell.seats + 1),
        None,
        crate::fixture::configuration_with_ceiling(cell.ceiling).expect("a configuration"),
        |runtime| runtime,
    )
    .expect("a driver");
    for seat in 0..cell.seats {
        if cell.leaving.contains(&seat) {
            driver
                .seat_generation_over(Box::new(LeavesAfterFragments { after: 3, sent: 0 }))
                .expect("a leaving request is seated");
        } else {
            driver.seat_generation().expect("a request is seated");
        }
    }
    if cell.late {
        for _ in 0..(4 * cell.seats.max(1)) {
            driver.advance().expect("a turn");
        }
        driver.seat_generation().expect("a late request is seated");
    }
    driver.run().expect("every request runs to its end");
    let answers = answers_of(&mut driver);
    let mut failed: Vec<u64> = driver
        .serving
        .take_failures()
        .into_iter()
        .map(|(request, _)| request.get())
        .collect();
    failed.sort_unstable();
    let governor = governor_of(&driver);
    let told = DriverTold {
        discovered: concrete.borrow().chained_discovery(),
    };
    drop(driver);
    drop(concrete);
    fixture.shutdown();
    (
        DriverRun {
            answers,
            failed,
            governor,
        },
        told,
    )
}

/// Both roads of one cell: unchained, then chained.
fn both_driver_roads(cell: &DriverCell<'_>) -> (DriverRun, DriverRun, DriverTold) {
    let (unchained, _) = driver_run(&DriverCell {
        chained: false,
        ..*cell
    });
    let (chained, told) = driver_run(&DriverCell {
        chained: true,
        ..*cell
    });
    (unchained, chained, told)
}

/// **Through the concurrent driver, greedy requests on seats that cannot rewind answer the same
/// chained as unchained** (ABI 44): one and eight seats, and eight with a ninth request seated
/// mid-stream (its prompt prefilled beside the chain, which the prefill settles and the other seats
/// adopt). Tokens (the usage's completion tokens), stop reasons, prompt and reused counts, text and
/// the tenant's governor figures (tokens settled, requests admitted, none left in flight) are equal,
/// nothing is refused, and the chained runs did chain.
#[test]
fn greedy_requests_on_seats_that_cannot_rewind_answer_the_same_chained_through_the_driver() {
    for (seats, late) in [(1_u32, false), (8, false), (8, true)] {
        let (unchained, chained, told) = both_driver_roads(&DriverCell {
            late,
            ..DriverCell::plain(seats)
        });
        let expected = seats as usize + usize::from(late);
        assert_eq!(
            unchained.answers.len(),
            expected,
            "{seats} seats: {unchained:?}"
        );
        assert!(
            unchained.answers.iter().all(|answer| !answer.1.is_empty()),
            "{seats} seats: a request answered nothing"
        );
        assert_eq!(
            unchained.governor.2, 0,
            "a request left holding concurrency"
        );
        assert_eq!(chained, unchained, "{seats} seats, late {late}");
        assert_eq!(
            told.discovered,
            Some(true),
            "{seats} seats: nothing chained"
        );
    }
}

/// **A request that ends on its end-of-sequence token with a chained step in flight answers and is
/// settled as on the unchained road** (ABI 44 accounting rule), one and eight seats: the step in
/// flight is never output or counted (tokens, stop reason, prompt count and text equal) and the
/// governor settles the same tokens for the same requests; its seat is released, not cut back (the
/// fixture refuses a cut into a seat that cannot rewind, which would fail the request).
#[test]
fn a_request_ending_with_a_chained_step_in_flight_answers_as_the_unchained_road() {
    let (probe, _) = driver_run(&DriverCell {
        chained: false,
        ..DriverCell::plain(1)
    });
    let tokens = &probe.answers.first().expect("an answer").1;
    assert!(
        tokens.len() >= 3,
        "the probe answered too little: {tokens:?}"
    );
    let eos = tokens[1];
    for seats in [1_u32, 8] {
        let (unchained, chained, told) = both_driver_roads(&DriverCell {
            eos: Some(eos),
            ..DriverCell::plain(seats)
        });
        assert!(unchained.failed.is_empty(), "{seats} seats: {unchained:?}");
        assert!(
            unchained
                .answers
                .iter()
                .any(|answer| answer.1.len() < tokens.len()),
            "{seats} seats: no request ended on the end of sequence, so this says nothing"
        );
        assert_eq!(chained, unchained, "{seats} seats");
        assert_eq!(told.discovered, Some(true));
    }
}

/// **A client that leaves with a chained step in flight is cancelled and settled as on the
/// unchained road** (`peer_gone`), one and eight seats: its seat is released with the step, every
/// other request answers exactly what the unchained run answers, and the governor's figures equal.
#[test]
fn a_client_leaving_with_a_chained_step_in_flight_is_cancelled_as_on_the_unchained_road() {
    for (seats, leaving) in [(1_u32, vec![0_u32]), (8, vec![2, 5])] {
        let (unchained, chained, told) = both_driver_roads(&DriverCell {
            leaving: &leaving,
            ..DriverCell::plain(seats)
        });
        assert_eq!(
            unchained.failed.len(),
            leaving.len(),
            "{seats} seats: the leaving clients were cancelled: {unchained:?}"
        );
        assert_eq!(chained, unchained, "{seats} seats");
        assert_eq!(told.discovered, Some(true));
    }
}

/// **Through the driver, one request whose row turns to nothing but `NaN` mid-stream fails alone**
/// (the no-token rows amendment of 2026-11-06), three and eight seats: on both roads exactly that
/// request is refused and every other request answers, and is settled, byte for byte as on the
/// unchained road.
///
/// **Mutation caught.** Poisoning every seat of a round whose chained collect carried a row of no
/// token: the other requests fail on the chained road and the equality breaks.
#[test]
fn a_nan_row_through_the_driver_fails_that_request_alone() {
    let (probe, _) = driver_run(&DriverCell {
        chained: false,
        ..DriverCell::plain(1)
    });
    let prompt = probe.answers.first().expect("an answer").3 as u64;
    for (seats, rewinds) in [(3_u32, false), (8, false), (3, true), (8, true)] {
        let (unchained, chained, told) = both_driver_roads(&DriverCell {
            ceiling: 12,
            nan_rows_of_seat: Some((1, prompt + 2)),
            rewinds,
            ..DriverCell::plain(seats)
        });
        assert_eq!(
            unchained.failed.len(),
            1,
            "{seats} seats, rewinds {rewinds}: one request fails on a NaN row: {unchained:?}"
        );
        assert_eq!(
            unchained.answers.len(),
            seats as usize - 1,
            "{seats} seats, rewinds {rewinds}: every other request answered"
        );
        assert_eq!(chained, unchained, "{seats} seats, rewinds {rewinds}");
        assert_eq!(told.discovered, Some(true));
    }
}

/// One request through `driver`, to its end.
fn one_request(driver: &mut crate::tests::BatchingDriver, request: &ServingRequest) -> Answered {
    driver.seat_request(request).expect("seated");
    driver.run().expect("ran");
    answers_of(driver).pop().expect("an answer")
}

/// **A repeated prompt and a second turn of a conversation, one after the other on one driver**, as
/// chaining says, on seats that rewind or not: each answer with its reused prompt tokens, and the
/// governor after both.
fn reuse_pairs(rewinds: bool, chained: bool) -> (Vec<Answered>, (u64, u32, u32)) {
    let (mut fixture, concrete, shared) =
        driver_executor(2, rewinds, chained, Behaviour::conforming(), None);
    let mut driver = crate::tests::BatchingDriver::over_shaped(
        shared,
        quota_of(2),
        None,
        crate::fixture::configuration_with_ceiling(8).expect("a configuration"),
        |runtime| runtime.on_live_grid(16),
    )
    .expect("a driver");
    let content = "Witaj ".repeat(80);
    let long = ServingRequest::generation(
        crate::tests::credential(),
        crate::fixture::MODEL,
        vec![PromptTurn::of("user", &content)],
    );
    let mut answers = vec![
        one_request(&mut driver, &long),
        one_request(&mut driver, &long),
    ];
    let reply = answers[1].5.clone();
    let follow_up = ServingRequest::generation(
        crate::tests::credential(),
        crate::fixture::MODEL,
        vec![
            PromptTurn::of("user", &content),
            PromptTurn::of("assistant", &reply),
            PromptTurn::of("user", "Jeszcze raz"),
        ],
    );
    answers.push(one_request(&mut driver, &follow_up));
    let governor = governor_of(&driver);
    drop(driver);
    drop(concrete);
    fixture.shutdown();
    (answers, governor)
}

/// **A repeated prompt and a multi-turn pair answer, reuse and settle the same with chaining on as
/// off** (requirement D4), on seats that rewind and on seats that cannot: the reused prompt tokens
/// of every request, its answer and the governor's figures are equal. On seats that rewind the
/// pairs do reuse (so the comparison says something); on seats that cannot, a warm seat is reused
/// only whole, which neither a repeated prompt nor this second turn continues, and both roads reuse
/// nothing (see `evidence/TF-P02-104/chained-greedy-hybrid-host-20261106.md`, the warm seat item).
#[test]
fn repeated_prompts_and_a_second_turn_reuse_the_same_chained_as_unchained() {
    for rewinds in [true, false] {
        let (unchained, unchained_governor) = reuse_pairs(rewinds, false);
        let (chained, chained_governor) = reuse_pairs(rewinds, true);
        if rewinds {
            assert!(
                unchained.iter().skip(1).any(|answer| answer.4 > 0),
                "seats that rewind reused nothing, so this says nothing: {unchained:?}"
            );
        }
        assert_eq!(chained, unchained, "rewinds {rewinds}");
        assert_eq!(chained_governor, unchained_governor, "rewinds {rewinds}");
    }
}

/// **A request that ends with a batch's entry still held for a seat that cannot rewind releases the seat** (the rule
/// after the chain of 2026-11-20). A plain batch prepares a pick for two seats; one takes its step, the other's
/// request ends before its turn. That seat holds a prepared step and stands ahead; nothing is handed back (only a
/// chain's adopted pick is); the release gives the seat back and it stands ahead of nothing.
///
/// **Mutation caught.** `stands_ahead` answering only for an adopted pick; `take_ahead` handing a batch's entry
/// back.
#[test]
fn a_seat_that_cannot_rewind_holding_a_batchs_entry_stands_ahead_and_is_released() {
    let (mut fixture, mut executor) = non_rewinding(4, Behaviour::conforming(), false);
    let (ended, other) = (RequestSlotId::new(0), RequestSlotId::new(1));
    for slot in [ended, other] {
        open_plain(&mut executor, slot);
    }
    let steps = [
        BatchedStep {
            slot: ended,
            token: 1,
            position: 6,
        },
        BatchedStep {
            slot: other,
            token: 2,
            position: 6,
        },
    ];
    assert_eq!(executor.decode_batched(&steps).expect("the batch"), 2);
    let _ = greedy(&mut executor, other, 2, 6);
    assert!(executor.holds_prepared_step(ended));
    assert!(executor.stands_ahead(ended));
    assert!(
        !executor.stands_ahead(other),
        "a taken step leaves nothing ahead"
    );
    assert_eq!(
        executor.take_ahead(ended),
        None,
        "a batch's entry is never handed back"
    );
    assert!(
        executor.stands_ahead(ended),
        "so the seat is one to release"
    );
    executor.release_seat(ended).expect("released");
    assert!(!executor.stands_ahead(ended));
    assert!(!executor.holds_prepared_step(ended));
    executor.release_seat(other).expect("released");
    fixture.shutdown();
}

/// **A request ended over a verify round's plain step leaves a seat to release, and the release ends the verify**
/// (the review of d0f5aad97, High 2, and of 7413bc621, Medium 2): a verify round stores a one-token run as a prepared
/// entry and owes its commit; where the request ends before its step takes it the seat stands ahead (on any model),
/// nothing is handed back, and the release, which ends the waiting verify on the backend, leaves a seat a new request
/// steps on from zero.
///
/// **Mutation caught.** `stands_ahead` ignoring the owed commit: the seat is described warm while the backend holds
/// it verify-pending.
#[test]
fn a_request_ended_over_a_verify_rounds_plain_step_releases_its_seat() {
    let (mut fixture, mut executor) = non_rewinding(2, Behaviour::conforming(), false);
    let [drafted, plain] = two_prompted_seats(&mut executor);
    let runs = [
        DraftRun {
            slot: drafted,
            position: 2,
            tokens: vec![21, 22, 23],
        },
        DraftRun {
            slot: plain,
            position: 2,
            tokens: vec![31],
        },
    ];
    assert_eq!(executor.prepare_verify_batch(&runs).expect("a pass"), 2);
    assert_eq!(executor.verify_run(&runs[0]).expect("held rows").len(), 3);
    executor.commit_verified(drafted, 1).expect("kept one");
    // the plain seat's request ends without taking its step
    assert!(
        executor.stands_ahead(plain),
        "the plain step ran on the device and its commit is owed"
    );
    assert_eq!(executor.take_ahead(plain), None);
    executor.release_seat(plain).expect("released");
    assert!(!executor.stands_ahead(plain));
    // the released seat is a new request's from zero, with no verify waited on
    assert_eq!(executor.reserve_seat(plain, 16).expect("an answer"), None);
    executor
        .decode(plain, 11, 0)
        .expect("a released seat steps from zero");
    executor.release_seat(drafted).expect("released");
    executor.release_seat(plain).expect("released");
    fixture.shutdown();
}
