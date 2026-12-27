// =============================================================================
// File: tests/speculation_gate.rs
// Description: The speculation round gate (TF-P02-130): a round is a plain batched step or a
//              verify round, and each seat's draft in it, as decided by what each serves at the
//              round's own seats — a plain step's tokens a second against a verify round's
//              expected committed tokens (from each seat's measured acceptance) over its measured
//              seconds. Pure-function cases at the TF-P02-127 prices of the AMD tensor pair, and
//              the scripted executor driven through the concurrent driver.
// =============================================================================

use super::speculation_policy::{Run, script, speculating_world};
use super::{ScriptedSteps, credential};
use crate::concurrent::Turn;
use crate::execute::{
    ROUND_GATE_MARGIN, ROUND_PROBE_BUDGET, RoundPrices, VerifyRoundPrice, VerifyRoundSample,
    blended_rate, lane_unpriced_applies, lane_unpriced_length, probe_budget_rounds,
    probe_state_after, round_draft_lengths,
};
use crate::fixture::MODEL;
use crate::ports::PromptTurn;
use crate::request::ServingRequest;

/// Rows a round may hold: two verify calls of 64.
const MOST_ROWS: usize = 128;

/// About 0.36 ms a verify row on the pair at the serving shape (TF-P02-127).
const ROW_SECONDS: f64 = 0.000_36;

/// Prices of a plain step of `plain` seconds and verify rounds of `(calls, drafted rows,
/// seconds, slope)`.
fn prices(plain: f64, verify: &[(usize, f64, f64, Option<f64>)]) -> RoundPrices {
    RoundPrices {
        pass_rows: 0,
        plain,
        verify: verify
            .iter()
            .map(|&(calls, extra_rows, seconds, slope)| VerifyRoundPrice {
                calls,
                extra_rows,
                seconds,
                slope,
            })
            .collect(),
    }
}

/// Eight seats on the pair: a 21 ms plain step, a 44 ms verify round of three drafts a seat
/// (32 rows, one call).
fn eight_seats() -> RoundPrices {
    prices(0.021, &[(1, 24.0, 0.044, Some(ROW_SECONDS))])
}

/// 32 seats on the pair: a 45 ms plain step (574.7 tok/s served with prompts beside it), a 70 ms
/// round of one draft a seat (64 rows, one call) and a 100 ms round of two (96 rows, two calls:
/// the share the old policy drafted, -14 %).
fn thirty_two_seats() -> RoundPrices {
    prices(
        0.045,
        &[(1, 32.0, 0.070, Some(ROW_SECONDS)), (2, 64.0, 0.100, None)],
    )
}

/// Sixteen seats: a 30 ms plain step, a 45 ms verify round of 32 drafted rows.
fn sixteen_seats() -> RoundPrices {
    prices(0.030, &[(1, 32.0, 0.045, Some(ROW_SECONDS))])
}

/// **Eight clients draft at 70% acceptance and take plain steps at 43%.** At 70% a round of
/// three drafts a seat commits 20.3 tokens in 44 ms (460 tok/s) against eight in 21 ms (381); at
/// 43% the best verify round serves 308 tok/s, and the plain step wins.
///
/// **Mutation.** Let the gate ignore the rates (every token worth one): the 43% case drafts and
/// this fails.
#[test]
fn eight_clients_draft_at_seventy_percent_and_step_plainly_at_forty_three() {
    assert_eq!(
        round_draft_lengths(&[0.70; 8], 3, MOST_ROWS, &eight_seats(), (false, 0), 1.0),
        vec![3; 8]
    );
    assert_eq!(
        round_draft_lengths(&[0.43; 8], 3, MOST_ROWS, &eight_seats(), (false, 0), 1.0),
        vec![0; 8]
    );
    assert_eq!(
        round_draft_lengths(&[0.43; 8], 3, MOST_ROWS, &eight_seats(), (true, 0), 1.0),
        vec![0; 8],
        "a gate that drafted keeps drafting at a loss"
    );
}

/// **A ramp with prompts still being written drafts only where the tokens it gains pay for their
/// delay** (TF-P02-104, 2026-11-14). Eight seats at 70 % acceptance: the round of three drafts a
/// seat commits 20.26 tokens in 44 ms against the plain step's eight in 21 ms. Each request still
/// writing its prompt counts as one more seat that takes one token either way, so the round must
/// serve `(E + waiting) / v` above `(seats + waiting) / p` (with the margin on a gate that stood on
/// plain): two waiting requests serve 505.9 against 500.0 and draft, three serve 528.7 against 550.0
/// and step plainly, and so do more; a gate already drafting needs no margin and stops at four
/// (551.4 against 571.4). Nothing waiting is the rule as before; a verify round no dearer than the
/// plain step delays nobody.
///
/// **Mutation.** Leave the waiting requests out of the price: the three-request ramp drafts and
/// this fails. Charge each waiting request the whole verify round: two waiting requests step
/// plainly and this fails.
#[test]
fn a_ramp_with_prompts_waiting_drafts_only_where_the_gain_pays_their_delay() {
    let draft = |waiting: usize, drafting: bool| {
        round_draft_lengths(
            &[0.70; 8],
            3,
            MOST_ROWS,
            &eight_seats(),
            (drafting, waiting),
            1.0,
        )
    };
    assert_eq!(draft(0, false), vec![3; 8]);
    assert_eq!(
        draft(2, false),
        vec![3; 8],
        "the gain pays two requests' delay"
    );
    for waiting in [3, 4, 8, 24] {
        assert_eq!(draft(waiting, false), vec![0; 8], "{waiting} waiting");
    }
    assert_eq!(draft(2, true), vec![3; 8]);
    assert_eq!(
        draft(3, true),
        vec![3; 8],
        "drafting needs no margin: 528.7 > 523.8"
    );
    assert_eq!(draft(4, true), vec![0; 8], "551.4 < 571.4");
    // A verify round that costs no more than the plain step delays nobody.
    let cheap = prices(0.021, &[(1, 24.0, 0.021, Some(ROW_SECONDS))]);
    assert_eq!(
        round_draft_lengths(&[0.70; 8], 3, MOST_ROWS, &cheap, (false, 24), 1.0),
        round_draft_lengths(&[0.70; 8], 3, MOST_ROWS, &cheap, (false, 0), 1.0),
    );
}

/// **32 clients take plain steps at the acceptance they serve at, and never a second call.** At
/// 43% the share of two drafts (two calls, 100 ms) serves 517 tok/s and one draft a seat (one
/// call, 70 ms) 654, against 711 for the plain step: plain. At 70% one draft a seat in one call
/// serves 777 tok/s, more than plain by more than the margin, so the gate drafts exactly that —
/// every seat one token, 64 rows, one call — and not the two calls of its share.
///
/// **Mutation.** Count every round as one call (`verify_round_calls_of` answering one): the 70%
/// case takes two drafts a seat along the one-call slope, 96 rows, and this fails.
#[test]
fn thirty_two_clients_step_plainly_and_never_open_a_second_call() {
    assert_eq!(
        round_draft_lengths(
            &[0.43; 32],
            2,
            MOST_ROWS,
            &thirty_two_seats(),
            (false, 0),
            1.0
        ),
        vec![0; 32]
    );
    let lengths = round_draft_lengths(
        &[0.70; 32],
        2,
        MOST_ROWS,
        &thirty_two_seats(),
        (false, 0),
        1.0,
    );
    assert_eq!(lengths, vec![1; 32]);
    assert!(32 + lengths.iter().sum::<usize>() <= 64);
}

/// **Hysteresis around the crossover.** Eight seats whose one-draft round serves 2.9% more than
/// the plain step: a gate on plain steps stays there (it asks for [`ROUND_GATE_MARGIN`] more), a
/// gate that drafts keeps drafting; at 1% less, a gate that drafts goes back to plain steps.
///
/// **Mutation.** Drop the margin (`needed = plain` on both sides): the first case drafts and this
/// fails. Apply it on both sides: the second case steps plainly and this fails.
#[test]
fn the_gate_changes_side_only_past_the_margin() {
    let plain = 0.021;
    let served_plain = 8.0 / plain;
    let near = |ratio: f64| prices(plain, &[(1, 8.0, 16.0 / (served_plain * ratio), None)]);
    const { assert!(ROUND_GATE_MARGIN > 0.029) };
    assert_eq!(
        round_draft_lengths(&[1.0; 8], 1, MOST_ROWS, &near(1.029), (false, 0), 1.0),
        vec![0; 8]
    );
    assert_eq!(
        round_draft_lengths(&[1.0; 8], 1, MOST_ROWS, &near(1.029), (true, 0), 1.0),
        vec![1; 8]
    );
    assert_eq!(
        round_draft_lengths(&[1.0; 8], 1, MOST_ROWS, &near(0.99), (true, 0), 1.0),
        vec![0; 8]
    );
}

/// **A mixed round drafts for the seats whose drafts pay, and only if the round is worth it.**
/// Sixteen seats, eight copying their document (95%) and eight whose drafts are never accepted:
/// the copies draft their share, the others add no row. One copy beside fifteen that never
/// accept is not worth a verify round's premium: plain. Copies beside seats at 43%: those draft
/// one token each, the rows that still raise the round's rate.
///
/// **Mutation.** Draft every seat to the same length (the best length of the most accepted seat
/// for all): the never-accepted seats draft and this fails.
#[test]
fn a_mixed_round_drafts_only_for_the_seats_that_pay() {
    let mut rates = vec![0.95; 8];
    rates.extend([0.0; 8]);
    let lengths = round_draft_lengths(&rates, 3, MOST_ROWS, &sixteen_seats(), (false, 0), 1.0);
    assert_eq!(&lengths[..8], &[3; 8]);
    assert_eq!(&lengths[8..], &[0; 8]);

    let mut rates = vec![0.95];
    rates.extend([0.0; 15]);
    assert_eq!(
        round_draft_lengths(&rates, 3, MOST_ROWS, &sixteen_seats(), (false, 0), 1.0),
        vec![0; 16]
    );

    let mut rates = vec![0.95; 8];
    rates.extend([0.43; 8]);
    let lengths = round_draft_lengths(&rates, 3, MOST_ROWS, &sixteen_seats(), (false, 0), 1.0);
    assert_eq!(&lengths[..8], &[3; 8]);
    assert!(
        lengths[8..].iter().all(|length| *length == 1),
        "{lengths:?}"
    );
}

/// **A verify round is priced by its own calls, a call more or less at a plain step's price, and
/// never below a plain step.** With no measured price at all, or no plain price at these seats
/// yet, the round is plain (which measures it).
///
/// **Mutation.** Drop the slope from `RoundPrices::verify_seconds`: the narrow round is priced as
/// the measured one and this fails. Drop the slope's bound: the noisy round is priced at 2 ms and
/// this fails.
#[test]
fn a_verify_round_is_priced_by_its_calls() {
    let two_calls = prices(0.045, &[(2, 64.0, 0.100, None)]);
    let one = two_calls.verify_seconds(32, 1).expect("priced");
    assert!((one - 0.055).abs() < 1e-12, "{one}");
    assert!((two_calls.verify_seconds(10, 1).expect("priced") - 0.055).abs() < 1e-12);
    let cheap = prices(0.045, &[(1, 8.0, 0.030, None)]);
    assert!((cheap.verify_seconds(8, 1).expect("priced") - 0.045).abs() < 1e-12);
    let sloped = thirty_two_seats();
    let narrow = sloped.verify_seconds(16, 1).expect("priced");
    assert!(
        (narrow - (0.070 - 16.0 * ROW_SECONDS)).abs() < 1e-12,
        "{narrow}"
    );
    // A slope fitted over a few rows' difference (19 ms a row, seen on the pair at sixteen seats)
    // is held to the premium a drafted row: (89.3 - 30.9) / 46.4 ms.
    let noisy = prices(0.0309, &[(1, 46.4, 0.0893, Some(0.019))]);
    let most = (0.0893 - 0.0309) / 46.4;
    let narrow = noisy.verify_seconds(16, 1).expect("priced");
    assert!((narrow - (0.0893 - 30.4 * most)).abs() < 1e-9, "{narrow}");
    assert_eq!(RoundPrices::default().verify_seconds(8, 1), None);
    assert_eq!(
        round_draft_lengths(
            &[1.0; 8],
            3,
            MOST_ROWS,
            &RoundPrices::default(),
            (true, 0),
            1.0
        ),
        vec![0; 8]
    );
}

/// **The coordinated probe costs at most 1% of the plain rounds between two probes.** At 32
/// seats a probe of every seat's share costs 100 ms against 45: it waits 123 plain rounds, and
/// its 55 ms premium is under 1% of them. A verify round no dearer than a plain step waits for
/// nothing more than the old period.
///
/// **Mutation.** Answer the budget in rounds without the plain step (`(verify - plain) /
/// ROUND_PROBE_BUDGET`): the period is two rounds and this fails.
#[test]
fn the_probe_costs_under_one_percent() {
    for (plain, verify) in [(0.045, 0.100), (0.021, 0.044), (0.030, 0.300)] {
        let rounds = probe_budget_rounds(plain, verify);
        let share = (verify - plain) / (rounds as f64 * plain);
        assert!(
            share <= ROUND_PROBE_BUDGET + 1e-12,
            "{plain} {verify}: {share}"
        );
    }
    assert_eq!(probe_budget_rounds(0.045, 0.100), 123);
    assert_eq!(probe_budget_rounds(0.045, 0.040), 0);
}

/// `scripts.len()` greedy requests over a verifying, drafting executor whose seat `i` drafts
/// wrong at `wrong[i]`, each request's own price `(row, fixed)` and the gate's `whole` prices by
/// seat count, run to the end.
fn gated(
    scripts: &[Vec<u32>],
    wrong: &[usize],
    (row_cost, fixed): (f64, f64),
    whole: &[(usize, RoundPrices)],
    speculating: bool,
) -> Run {
    let clients = u32::try_from(scripts.len()).expect("clients");
    let steps = ScriptedSteps::new(Vec::new())
        .holding(scripts.to_vec())
        .not_rewinding()
        .verifying()
        .drafting_per_seat(wrong.to_vec())
        .pricing_rows(row_cost)
        .pricing_rounds(fixed)
        .cutting_rounds(2)
        .pricing_whole_rounds(whole.to_vec());
    let mut world = speculating_world(steps, clients, 32, speculating);
    for _ in 0..clients {
        world
            .seat(&ServingRequest::generation(
                credential(),
                MODEL,
                vec![PromptTurn::of("user", "Witaj")],
            ))
            .expect("a request is seated");
    }
    loop {
        let turn = world.advance().expect("a round");
        if turn == Turn::Idle || world.serving.in_flight() == 0 {
            break;
        }
    }
    let mut answers: Vec<(u32, Vec<u32>)> = world
        .serving
        .take_answers()
        .iter()
        .map(|answer| (answer.slot().get(), answer.committed_tokens().to_vec()))
        .collect();
    answers.sort();
    let passes = world
        .steps
        .borrow()
        .verify_passes
        .iter()
        .map(|pass| {
            pass.iter()
                .map(|(slot, _, tokens)| (*slot, tokens.len()))
                .collect()
        })
        .collect();
    (answers, passes)
}

/// Each request's own price, optimistic as the per-request policy is beside many seats: rows
/// free and a tenth of a plain step a round. On its own every request here drafts.
const OWN_PRICE: (f64, f64) = (0.0, 0.1);

/// **32 clients, four of whose drafts are always accepted and 28 never: the gate takes plain
/// steps, where the four would draft at their own price, and every answer is speculation off's.**
/// Eight drafted tokens beside 32 seats serve 652 tok/s against the plain step's 711. The first
/// round drafts (nothing is measured yet: every token assumed accepted); from then on no verify
/// pass.
///
/// **Mutation.** Drop the driver's `gate_round` call (`offer_batched_decode`): every request
/// drafts at its own price, verify passes in most rounds, and this fails.
#[test]
fn thirty_two_clients_the_gate_takes_plain_steps() {
    let scripts: Vec<Vec<u32>> = (0..32).map(|seat| script(seat, 40)).collect();
    let wrong: Vec<usize> = (0..32).map(|seat| if seat < 4 { 99 } else { 0 }).collect();
    let whole = [(32, thirty_two_seats())];
    let (plain, plain_passes) = gated(&scripts, &wrong, OWN_PRICE, &whole, false);
    let (speculated, passes) = gated(&scripts, &wrong, OWN_PRICE, &whole, true);
    assert!(plain_passes.is_empty());
    assert_eq!(plain.len(), 32);
    assert_eq!(speculated, plain, "speculation changed an answer");
    assert!(
        passes.len() <= 2,
        "{} verify passes at 32 clients: {passes:?}",
        passes.len()
    );
}

/// **Eight clients whose drafts are all accepted draft in every round, and every answer is
/// speculation off's.**
///
/// **Mutation.** Let the gate answer plain whatever it measures: no verify pass, and this fails.
#[test]
fn eight_clients_the_gate_drafts() {
    let scripts: Vec<Vec<u32>> = (0..8).map(|seat| script(seat, 40)).collect();
    let wrong = vec![99; 8];
    let whole = [(8, eight_seats())];
    let (plain, _) = gated(&scripts, &wrong, OWN_PRICE, &whole, false);
    let (speculated, passes) = gated(&scripts, &wrong, OWN_PRICE, &whole, true);
    assert_eq!(speculated, plain, "speculation changed an answer");
    let full = passes
        .iter()
        .filter(|pass| pass.len() == 8 && pass.iter().all(|&(_, length)| length > 1))
        .count();
    assert!(
        full >= 5,
        "eight clients hardly drafted together: {passes:?}"
    );
}

/// **Sixteen clients, eight copying their document and eight whose drafts are never accepted:
/// the copies draft their share; the others, once a draft of theirs was rejected, at most two tokens
/// while their estimate falls from the pooled rate (the steady pool's seed, `GATE_POOL_PRIOR_TRIALS`, weighs one
/// rejection as no verdict: a single token before it); and every answer is speculation off's.**
///
/// **Mutation.** Give every seat of a drafting round the round's longest length in
/// `round_draft_lengths`: the never-accepted seats draft as much as the copies and this fails.
#[test]
fn sixteen_clients_only_the_copies_draft() {
    let scripts: Vec<Vec<u32>> = (0..16).map(|seat| script(seat, 40)).collect();
    let wrong: Vec<usize> = (0..16).map(|seat| if seat < 8 { 99 } else { 0 }).collect();
    let whole = [(16, sixteen_seats())];
    let (plain, _) = gated(&scripts, &wrong, OWN_PRICE, &whole, false);
    let (speculated, passes) = gated(&scripts, &wrong, OWN_PRICE, &whole, true);
    assert_eq!(speculated, plain, "speculation changed an answer");
    let drafted = |slots: std::ops::Range<u32>| -> usize {
        passes
            .iter()
            .flatten()
            .filter(|(at, _)| slots.contains(at))
            .map(|&(_, length)| length - 1)
            .sum()
    };
    let (copies, others) = (drafted(0..8), drafted(8..16));
    assert!(copies >= 8 * 5, "the copies hardly drafted: {passes:?}");
    assert!(
        others * 2 <= copies,
        "never-accepted seats drafted {others} tokens against the copies' {copies}: {passes:?}"
    );
    // Before their first verify nothing is measured and each request drafts its share.
    for pass in passes.iter().skip(2) {
        for &(at, length) in pass {
            assert!(
                at < 8 || length <= 3,
                "a never-accepted seat drafted {} tokens: {pass:?}",
                length - 1
            );
        }
    }
}

/// **A plain step at a seat count not measured yet is priced along the measured counts' line.**
/// 8 seats at 25 ms and 16 at 31.6: 12 seats 28.3, 32 seats 44.8; one count measured stands alone.
///
/// Only near a measured count is it read off the line; farther, at the estimate that favours plain
/// steps.
///
/// **Mutation.** Price it at the nearest count alone: 32 seats answer 31.6 and this fails. Read
/// it off the line however far: 32 seats are priced and this fails.
#[test]
fn a_plain_step_at_a_new_seat_count_follows_the_measured_ones() {
    use crate::execute::plain_seconds_at_for_test as plain;
    let measured = [(8, 0.025), (16, 0.0316)];
    assert!((plain(&measured, 16).expect("measured") - 0.0316).abs() < 1e-12);
    assert!((plain(&measured, 12).expect("priced") - 0.0283).abs() < 1e-9);
    assert!((plain(&measured, 32).expect("priced") - 0.0448).abs() < 1e-9);
    assert!((plain(&[(8, 0.025)], 32).expect("priced") - 0.025).abs() < 1e-12);
    assert_eq!(plain(&[], 8), None);
    // Only near a measured count: half the seats, at least one.
    use crate::execute::plain_seconds_near_for_test as near;
    assert!(near(&measured, 32).is_some());
    assert_eq!(near(&measured, 40), None);
    assert_eq!(
        near(&[(2, 0.020), (3, 0.0205)], 32),
        None,
        "32 seats read off 2 and 3"
    );
    assert_eq!(near(&[(2, 0.020)], 5), None);
    assert!(near(&[(2, 0.020)], 4).is_some());
    // Farther, the estimate that favours plain steps: the nearest count's own price above it, the
    // line below it.
    use crate::execute::plain_seconds_low_for_test as low;
    assert!((low(&[(2, 0.020), (3, 0.021)], 32).expect("priced") - 0.021).abs() < 1e-12);
    assert!((low(&[(16, 0.0316), (32, 0.043)], 4).expect("priced") - 0.023_05).abs() < 1e-9);
}

/// **A verify round that serves less than the gate expected is not chosen again.** At 32 seats a
/// round of one draft a seat at 70% is expected to serve 777 tok/s against 711 plain, more than
/// the margin: drafted. Verify rounds that served 80% of what was expected (measured on the pair:
/// 552 tok/s against 576 for plain steps) scale that to 622: plain steps.
///
/// **Mutation.** Ignore `calibration` in `round_draft_choice`: the round drafts and this fails.
#[test]
fn a_verify_round_that_served_less_than_expected_is_not_chosen_again() {
    let rates = [0.70; 32];
    assert_eq!(
        round_draft_lengths(&rates, 2, MOST_ROWS, &thirty_two_seats(), (false, 0), 1.0),
        vec![1; 32]
    );
    assert_eq!(
        round_draft_lengths(&rates, 2, MOST_ROWS, &thirty_two_seats(), (true, 0), 0.8),
        vec![0; 32]
    );
}

/// **One rejected draft does not make a seat a never-accepting one.** Beside two trials at the
/// pooled 65%, a seat whose only draft was rejected reads 43%; ten rejections read 10%; a seat
/// nobody has measured reads the pooled rate, and before anything is measured every token counts.
///
/// **Mutation.** Read a seat's own counts alone: the one rejection reads 0% and this fails.
#[test]
fn a_seat_is_read_beside_the_pooled_rate() {
    let pooled = (6.5, 3.5);
    assert!((blended_rate(Some((0.0, 1.0)), pooled) - 1.3 / 3.0).abs() < 1e-12);
    assert!((blended_rate(Some((0.0, 10.0)), pooled) - 1.3 / 12.0).abs() < 1e-12);
    assert!((blended_rate(None, pooled) - 0.65).abs() < 1e-12);
    assert!((blended_rate(None, (0.0, 0.0)) - 1.0).abs() < 1e-12);
}

/// **A verify round is read against what the gate expected of that round, not of another.** A
/// round is closed when the next dispatch starts, so its sample arrives two gathers after the gate
/// decided it: the gate names each expectation by the dispatch that opens its round. A sample of a
/// round the gate expected nothing of (a request had just joined) moves nothing; the round it did
/// expect, served at 80%, moves the calibration half way (beside the prior's one round); the same
/// sample read twice counts once.
///
/// **Mutation.** Read a sample against the latest expectation whatever its dispatch (in
/// `SpeculationTally::calibrate`): the joined round's 50% is read and this fails.
#[test]
fn a_verify_round_is_read_against_its_own_expectation() {
    use crate::execute::calibration_after_for_test as after;
    let sample = |dispatch, committed| VerifyRoundSample {
        dispatch,
        seats: 8,
        committed,
        seconds: 1.0,
        warm: true,
        followed: None,
    };
    let expected = [(5, 8, 100.0)];
    assert!((after(&expected, &[sample(4, 50)], 8) - 1.0).abs() < 1e-12);
    assert!((after(&expected, &[sample(4, 50), sample(5, 80)], 8) - 0.9).abs() < 1e-12);
    assert!((after(&expected, &[sample(5, 80), sample(5, 80)], 8) - 0.9).abs() < 1e-12);
}

/// **A request's own longer draft never takes a gated verify round past the calls the gate
/// priced.** 32 clients whose drafts are all accepted, a one-call round of one draft a seat
/// (64 rows, 70 ms) priced above a two-call round of two (96 rows, 130 ms): the gate chooses one
/// draft a seat. At their own price every request would draft its share of two, 96 rows over two
/// calls; held to the room in the gate's one call, every round stays at 64 rows. Every answer is
/// speculation off's.
///
/// **Mutation.** Let a seat's own price take it past the gate's room (`more` unbounded in
/// `draft_limit`): rounds of 96 rows and this fails.
#[test]
fn thirty_two_clients_a_gated_round_stays_within_its_calls() {
    let scripts: Vec<Vec<u32>> = (0..32).map(|seat| script(seat, 40)).collect();
    let wrong = vec![99; 32];
    let one_call = prices(
        0.045,
        &[(1, 32.0, 0.070, Some(ROW_SECONDS)), (2, 64.0, 0.130, None)],
    );
    let whole = [(32, one_call)];
    let (plain, _) = gated(&scripts, &wrong, OWN_PRICE, &whole, false);
    let (speculated, passes) = gated(&scripts, &wrong, OWN_PRICE, &whole, true);
    assert_eq!(speculated, plain, "speculation changed an answer");
    let rows = |pass: &Vec<(u32, usize)>| pass.iter().map(|&(_, length)| length).sum::<usize>();
    assert!(passes.len() >= 5, "32 clients hardly verified: {passes:?}");
    assert!(
        passes.iter().all(|pass| rows(pass) <= 64),
        "a gated round took a second call: {passes:?}"
    );
}

/// A probe that drafted for no seat verified nothing: the count restarts and the backoff doubles,
/// so the gate decides again instead of staying open (295 of ~315 rounds at 32 clients on the
/// GB10). Fails if the due plain round only adds one to the count.
#[test]
fn a_probe_that_verified_nothing_is_spent_and_backs_off() {
    let (count, backoff) = probe_state_after(50, 1, false, 32, true, false);
    assert_eq!((count, backoff), (0, 2));
    let (count, backoff) = probe_state_after(50, 4, false, 32, true, false);
    assert_eq!((count, backoff), (0, 8));
    // Not due: the count grows; a verify round resets it; one seat leaves it alone.
    assert_eq!(probe_state_after(3, 2, false, 32, false, false), (4, 2));
    assert_eq!(probe_state_after(50, 2, true, 32, true, false), (0, 2));
    assert_eq!(probe_state_after(3, 2, false, 1, true, false), (3, 2));
    // (a probe that found no memory for its rows restarts the count and is asked again as soon)
    assert_eq!(probe_state_after(50, 4, false, 32, true, true), (0, 4));
}

/// A probe or an unpriced round where verify lanes limit the seats drafts at most three tokens a
/// seat, never the whole share; without lanes the length is untouched (AMD). Fails if the cap is
/// dropped or applied without lanes.
#[test]
fn a_lane_limited_probe_or_unpriced_round_drafts_short() {
    assert_eq!(lane_unpriced_length(15, true), 3);
    assert_eq!(lane_unpriced_length(2, true), 2);
    assert_eq!(lane_unpriced_length(15, false), 15);
}

/// One live request keeps its full draft where lanes limit seats and the round is unpriced; two or
/// more are capped. Fails if the cap applies to a lone request (GB10 1 client 41.1 -> 28.4 tok/s).
#[test]
fn one_live_request_keeps_its_full_draft_beside_lanes() {
    assert!(!lane_unpriced_applies(true, true, 1));
    assert!(lane_unpriced_applies(true, true, 2));
    assert!(!lane_unpriced_applies(false, true, 32));
    assert!(!lane_unpriced_applies(true, false, 32));
    assert_eq!(
        lane_unpriced_length(15, lane_unpriced_applies(true, true, 1)),
        15
    );
}

/// **32 clients whose drafts are never accepted and a gate with no whole-round price: the probe
/// drafts, prices the next decision, and the rounds after it step plainly, so verify passes stay
/// rare and every answer is speculation off's.**
///
/// **Mutation.** Leave a spent probe due (`probe_state_after` keeping the count): the gate stays
/// open and every round verifies, and this fails.
#[test]
fn thirty_two_clients_without_prices_probe_then_step_plainly() {
    let scripts: Vec<Vec<u32>> = (0..32).map(|seat| script(seat, 120)).collect();
    let wrong = vec![0; 32];
    let (plain, _) = gated(&scripts, &wrong, OWN_PRICE, &[], false);
    let (speculated, passes) = gated(&scripts, &wrong, OWN_PRICE, &[], true);
    assert_eq!(speculated, plain, "speculation changed an answer");
    assert!(!passes.is_empty(), "the probe never drafted");
    assert!(
        passes.iter().flatten().all(|&(_, length)| length <= 3),
        "an unpriced round drafted past the lane cap: {passes:?}"
    );
    assert!(
        passes.len() <= 12,
        "{} verify passes: the gate stayed open",
        passes.len()
    );
}
