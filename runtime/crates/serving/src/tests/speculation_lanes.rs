// =============================================================================
// File: tests/speculation_lanes.rs
// Description: The speculation shaper honours the verify lanes a backend answered (TF-P02-134,
//              ADR-0050 amendment of 2026-10-28): at most that many runs of more than one token
//              a round, the seats whose drafts are worth most holding them; no verify at all
//              with none; a round the backend still refuses `VerifyLanesFull` offered again with
//              fewer runs; and nothing changed for a backend that sizes no lanes. Pure-function
//              cases and the scripted executor driven through the concurrent driver.
// =============================================================================

use super::speculation_policy::{script, speculating_world};
use super::{ScriptedSteps, credential};
use crate::concurrent::Turn;
use crate::execute::{
    DraftRun, RoundPrices, SpeculationCounts, VerifyRoundPrice, answered_verify_lanes, lane_cut,
    lane_holders, multi_token_runs,
};
use crate::fixture::MODEL;
use crate::ports::PromptTurn;
use crate::request::ServingRequest;
use tenta_device::plugin::repr::{PrecisionRoleRepr as Role, precision_role};
use tenta_executor::slot::RequestSlotId;

/// The lanes the host asks an NVIDIA backend for while it speculates (`SPECULATING_REQUESTS`).
const LANES: usize = 8;

/// Each request's own price, optimistic as the per-request policy is beside many seats: rows
/// free and a tenth of a plain step a round. On its own every request here drafts.
const OWN_PRICE: (f64, f64) = (0.0, 0.1);

/// What one scripted run left behind.
struct Laned {
    /// Each request's committed tokens by slot.
    answers: Vec<(u32, Vec<u32>)>,
    /// Every verify pass, as `(slot, run length)` per run.
    passes: Vec<Vec<(u32, usize)>>,
    /// Every batched round the executor refused `VerifyLanesFull`, as `(slot, run length)`.
    refusals: Vec<Vec<(u32, usize)>>,
    /// The most seats that ever waited at once with a run of more than one token.
    most_pending: usize,
    /// Every plain batch the executor was offered, as its seats; the verifies seats asked alone while the budget was
    /// short of records.
    plain_batches: Vec<Vec<u32>>,
    lone_refused: usize,
    /// Every draft the executor was asked for.
    draft_asks: usize,
    /// Every seat the device was told the gate let go (`let_go_drafting`, ABI 86).
    let_go_told: Vec<u32>,
    /// The runtime's counters.
    counts: Option<SpeculationCounts>,
    /// How often room came back that no request's end tells of (`room_gives`).
    room_gives: u64,
    /// Why each request did not speculate, by slot.
    off_reasons: Vec<Option<&'static str>>,
}

/// How a scripted run is set up.
#[derive(Clone, Default)]
struct Setup {
    /// The lanes the executor answers, `None` for none sized.
    lanes: Option<usize>,
    /// Drafted batched rounds the executor refuses `VerifyLanesFull` whatever their lanes.
    busy: usize,
    /// The runs of more than one token the budget has records for, and for how many refused offers.
    fit: Option<(usize, usize)>,
    /// Whether a refusal for records names the runs the budget cannot back.
    named: bool,
    /// Draft words that answer the ordinary `BUSY`.
    busy_drafts: usize,
    /// The seats the drafter holds no ring for.
    ringless: Vec<usize>,
    /// The round gate's whole-round prices (TF-P02-130), empty for the gate off.
    whole: Vec<(usize, RoundPrices)>,
    /// Whether the seats rewind (a dense model), which may speculate a step a row.
    rewinding: bool,
    /// The requests, by the order they are seated, that constrain their answer to JSON and so
    /// never speculate.
    constrained: Vec<usize>,
}

/// `scripts.len()` greedy requests over a verifying, drafting executor whose seat `i` drafts
/// wrong at `wrong[i]`, run to the end.
fn laned(scripts: &[Vec<u32>], wrong: &[usize], setup: &Setup, speculating: bool) -> Laned {
    let clients = u32::try_from(scripts.len()).expect("clients");
    let mut steps = ScriptedSteps::new(Vec::new()).holding(scripts.to_vec());
    if !setup.rewinding {
        steps = steps.not_rewinding();
    }
    let mut steps = steps
        .verifying()
        .drafting_per_seat(wrong.to_vec())
        .pricing_rows(OWN_PRICE.0)
        .pricing_rounds(OWN_PRICE.1)
        .cutting_rounds(2)
        .pricing_whole_rounds(setup.whole.clone())
        .busy_for(setup.busy);
    if let Some((fit, offers)) = setup.fit {
        steps = steps.fitting_records(fit, offers);
    }
    if setup.named {
        steps = steps.naming_runs_short();
    }
    if setup.busy_drafts > 0 {
        steps = steps.busy_drafting(setup.busy_drafts);
    }
    if !setup.ringless.is_empty() {
        steps = steps.ringless_for(setup.ringless.clone());
    }
    if let Some(lanes) = setup.lanes {
        steps = steps.holding_lanes(lanes);
    }
    let mut world = speculating_world(steps, clients, 32, speculating);
    for client in 0..scripts.len() {
        let mut request =
            ServingRequest::generation(credential(), MODEL, vec![PromptTurn::of("user", "Witaj")]);
        if setup.constrained.contains(&client) {
            request = request
                .with_response_format(tenta_request_runtime::intake::ResponseFormat::JsonObject);
        }
        world.seat(&request).expect("a request is seated");
    }
    loop {
        let turn = world.advance().expect("a round");
        if turn == Turn::Idle || world.serving.in_flight() == 0 {
            break;
        }
    }
    let finished = world.serving.take_answers();
    let mut answers: Vec<(u32, Vec<u32>)> = finished
        .iter()
        .map(|answer| (answer.slot().get(), answer.committed_tokens().to_vec()))
        .collect();
    answers.sort();
    let off_reasons = finished
        .iter()
        .map(|answer| {
            world
                .runtime
                .take_request_speculation(answer.request())
                .and_then(|mine| mine.off_reason)
        })
        .collect();
    let steps = world.steps.borrow();
    Laned {
        answers,
        passes: steps
            .verify_passes
            .iter()
            .map(|pass| {
                pass.iter()
                    .map(|(slot, _, tokens)| (*slot, tokens.len()))
                    .collect()
            })
            .collect(),
        refusals: steps.lane_refusals.clone(),
        most_pending: steps.most_pending_multi,
        plain_batches: steps
            .offered
            .iter()
            .map(|batch| batch.iter().map(|(slot, ..)| *slot).collect())
            .collect(),
        lone_refused: steps.lone_refused,
        draft_asks: steps.draft_limits.len(),
        let_go_told: steps.let_go_told.clone(),
        counts: world.runtime.speculation_counts(),
        room_gives: world.runtime.room_gives(),
        off_reasons,
    }
}

/// The slots of a pass whose run is more than one token: the seats that drafted.
fn drafting(pass: &[(u32, usize)]) -> Vec<u32> {
    let mut slots: Vec<u32> = pass
        .iter()
        .filter(|&&(_, length)| length > 1)
        .map(|&(slot, _)| slot)
        .collect();
    slots.sort_unstable();
    slots
}

/// Whether seat `seat` of [`twenty_seats`] is one whose drafts are always accepted: the odd
/// seats under sixteen, so the round's first eight seats are half of each kind.
fn accepted(seat: u32) -> bool {
    seat % 2 == 1 && seat < 16
}

/// Twenty seats of 40 tokens whose drafts are accepted by the slot: eight always
/// ([`accepted`]), twelve never (their drafts are wrong at the first token).
fn twenty_seats() -> (Vec<Vec<u32>>, Vec<usize>) {
    let scripts: Vec<Vec<u32>> = (0..20).map(|seat| script(seat, 40)).collect();
    let wrong: Vec<usize> = (0..20u32)
        .map(|seat| if accepted(seat) { 99 } else { 0 })
        .collect();
    (scripts, wrong)
}

/// Asserts what eight lanes over twenty drafting seats must give, gate on or off.
fn eight_lanes_of_twenty(setup: &Setup) {
    let (scripts, wrong) = twenty_seats();
    let plain = laned(&scripts, &wrong, setup, false);
    let run = laned(&scripts, &wrong, setup, true);
    assert!(plain.passes.is_empty(), "speculation off verified");
    assert_eq!(plain.answers.len(), 20);
    assert_eq!(run.answers, plain.answers, "speculation changed an answer");
    // **The shaper never offers more than the lanes**: not one round handed back.
    assert!(
        run.refusals.is_empty(),
        "rounds of more drafts than lanes were offered: {:?}",
        run.refusals
    );
    assert!(
        run.most_pending <= LANES,
        "{} seats held a lane at once",
        run.most_pending
    );
    for pass in &run.passes {
        assert!(drafting(pass).len() <= LANES, "{pass:?}");
    }
    // **The eight best hold them**: once each seat's acceptance is measured, every round that
    // still carries all eight always-accepted seats (beside the others) drafts for them alone.
    let best: Vec<u32> = (0..20).filter(|seat| accepted(*seat)).collect();
    let wide: Vec<&Vec<(u32, usize)>> = run
        .passes
        .iter()
        .filter(|pass| {
            best.iter()
                .all(|seat| pass.iter().any(|(slot, _)| slot == seat))
        })
        .filter(|pass| pass.len() > LANES)
        .collect();
    let settled: Vec<&&Vec<(u32, usize)>> = wide.iter().skip(4).collect();
    assert!(
        settled.len() >= 3,
        "twenty seats hardly verified together: {:?}",
        run.passes
    );
    for pass in &settled {
        assert!(
            drafting(pass).iter().all(|slot| accepted(*slot)),
            "a never-accepted seat held a lane: {pass:?}"
        );
    }
    let full = settled.iter().filter(|pass| drafting(pass) == best).count();
    assert!(
        full >= 3,
        "the eight best seats hardly drafted together: {:?}",
        run.passes
    );
    let counts = run.counts.expect("speculation is on");
    assert_eq!(counts.lanes, Some(LANES));
    assert!(counts.lane_limited_rounds > 0);
    assert_eq!(counts.lane_cuts, 0);
}

/// **Lane-limited and never priced, the round is plain** (TF-P02-130): twenty seats over eight
/// lanes in a world with no verify price take ordinary steps, every answer is speculation off's,
/// and not one verify pass is run. Before, each request decided alone and drafted within the lanes
/// whatever it cost (150 against 175 tok/s with speculation off on the GB10 at 32 clients).
///
/// **Mutation.** Return `None` from the gate's unpriced branch whatever the lanes: the lane
/// holders draft and verify, and this fails.
#[test]
fn eight_lanes_twenty_clients_unpriced_take_plain_steps() {
    let (scripts, wrong) = twenty_seats();
    let setup = Setup {
        lanes: Some(LANES),
        ..Setup::default()
    };
    let plain = laned(&scripts, &wrong, &setup, false);
    let run = laned(&scripts, &wrong, &setup, true);
    assert_eq!(run.answers, plain.answers, "speculation changed an answer");
    assert!(
        run.passes.is_empty(),
        "an unpriced lane-limited round verified: {:?}",
        run.passes
    );
}

/// **The same with the round gate on** (TF-P02-130): its verify rounds stay within the lanes.
///
/// **Mutation.** Drop the shaper (`holds_lane` answering `true`): rounds of twenty drafts are
/// handed back and this fails.
#[test]
fn eight_lanes_twenty_clients_with_the_round_gate() {
    let row = 0.000_36;
    let whole = vec![(
        20,
        RoundPrices {
            call_rows: 0,
            plain: 0.030,
            verify: vec![VerifyRoundPrice {
                calls: 1,
                extra_rows: 24.0,
                seconds: 0.040,
                slope: Some(row),
            }],
        },
    )];
    eight_lanes_of_twenty(&Setup {
        lanes: Some(LANES),
        whole,
        ..Setup::default()
    });
}

/// **The round gate prices the round the lanes allow** (TF-P02-130): twenty seats whose drafts
/// are all accepted, one draft a seat. Twenty drafted rows serve 1,000 tok/s against the plain
/// step's 667 and the gate drafts; one lane lets one seat draft one row, 525 tok/s, and the gate
/// takes plain steps: not one verify pass.
///
/// **Mutation.** Price every seat at its own rate in `round_gate` whatever its lane: the gate
/// expects the twenty-row round, drafts, and the lane's one seat verifies alone; this fails.
#[test]
fn the_gate_prices_the_round_the_lanes_allow() {
    let scripts: Vec<Vec<u32>> = (0..20).map(|seat| script(seat, 40)).collect();
    let wrong = vec![99; 20];
    let whole = vec![(
        20,
        RoundPrices {
            call_rows: 0,
            plain: 0.030,
            verify: vec![VerifyRoundPrice {
                calls: 1,
                extra_rows: 20.0,
                seconds: 0.040,
                slope: Some(0.0),
            }],
        },
    )];
    let unlimited = laned(
        &scripts,
        &wrong,
        &Setup {
            whole: whole.clone(),
            ..Setup::default()
        },
        true,
    );
    assert!(
        unlimited.passes.len() >= 5,
        "without lanes the gate hardly drafted: {:?}",
        unlimited.passes
    );
    let one = laned(
        &scripts,
        &wrong,
        &Setup {
            lanes: Some(1),
            whole,
            ..Setup::default()
        },
        true,
    );
    assert_eq!(
        one.answers, unlimited.answers,
        "speculation changed an answer"
    );
    let wide = one.passes.iter().filter(|pass| pass.len() > 1).count();
    let alone = one.passes.iter().filter(|pass| pass.len() == 1).count();
    assert_eq!(
        (wide, alone),
        (0, 0),
        "the gate drafted a round one lane cannot pay: {:?}",
        one.passes
    );
}

/// **No lane, no verify**: an executor that answers zero lanes is never asked for a draft or a
/// verify, recurrent seats and seats that rewind alike, and every answer is speculation off's.
///
/// **Mutation.** Drop the zero-lane test where a flow opens (`no_lanes`, both lines): every
/// request drafts, its runs are verified on their own or a step a row, and this fails.
#[test]
fn zero_lanes_never_verify() {
    let (scripts, wrong) = twenty_seats();
    for rewinding in [false, true] {
        let setup = Setup {
            lanes: Some(0),
            rewinding,
            ..Setup::default()
        };
        let plain = laned(&scripts, &wrong, &setup, false);
        let run = laned(&scripts, &wrong, &setup, true);
        assert_eq!(run.answers, plain.answers, "speculation changed an answer");
        assert!(
            run.passes.is_empty(),
            "verified with no lane: {:?}",
            run.passes
        );
        assert!(run.refusals.is_empty());
        assert_eq!(run.draft_asks, 0, "a draft was asked for with no lane");
        let counts = run.counts.expect("speculation is on");
        assert_eq!(
            (counts.verify_steps, counts.drafted),
            (0, 0),
            "rewinding={rewinding}"
        );
        assert_eq!(counts.lanes, Some(0));
        assert_eq!(
            counts.lane_limited_rounds, 0,
            "a round counted as limited with no lane"
        );
        assert_eq!(run.off_reasons.len(), 20);
        assert!(
            run.off_reasons
                .iter()
                .all(|why| *why == Some("the backend holds no verify lanes (verify-lanes 0)")),
            "{:?}",
            run.off_reasons
        );
    }
}

/// **A round the backend still refuses `VerifyLanesFull` is offered again with fewer runs, and no
/// request fails.** Eight clients over eight lanes (no limit by count), the backend's own `BUSY`
/// on the first drafted round: the runtime offers the same seats with one draft fewer ([`lane_cut`]: the last drafted
/// run cut to its first token), which runs as one pass.
///
/// **Mutation.** Answer `Ok(0)` on `VerifyLanesFull` in the runtime's `prepare_verify_batch`
/// instead of cutting: no pass is the refused round cut and this fails. Offer the same round
/// again: the busy fixture refuses it too and the cut is not fewer, which this fails as well.
#[test]
fn a_busy_round_is_offered_again_with_fewer_runs() {
    let scripts: Vec<Vec<u32>> = (0..8).map(|seat| script(seat, 40)).collect();
    let wrong = vec![99; 8];
    let setup = Setup {
        lanes: Some(LANES),
        busy: 1,
        ..Setup::default()
    };
    let plain = laned(&scripts, &wrong, &setup, false);
    let run = laned(&scripts, &wrong, &setup, true);
    assert_eq!(run.answers.len(), 8, "a request failed");
    assert_eq!(run.answers, plain.answers, "speculation changed an answer");
    let [refused] = run.refusals.as_slice() else {
        panic!("one refused round expected: {:?}", run.refusals);
    };
    let multi = drafting(refused).len();
    assert!(multi >= 2, "{refused:?}");
    // The round's seats with one draft fewer: offered and run as one pass.
    let seats = |offer: &[(u32, usize)]| offer.iter().map(|(slot, _)| *slot).collect::<Vec<_>>();
    let cut = run
        .passes
        .iter()
        .find(|pass| seats(pass) == seats(refused) && drafting(pass).len() < multi)
        .unwrap_or_else(|| panic!("no pass is the refused round cut: {:?}", run.passes));
    assert_eq!(
        drafting(cut).len(),
        multi - 1,
        "{cut:?} against {refused:?}"
    );
    let counts = run.counts.expect("speculation is on");
    assert_eq!(counts.lane_cuts, 1);
}

/// **A round the backend refuses whatever it is offered is cut while it holds a draft, then
/// stepped as the plain round, and never loops**: every offer of a round after the first is the
/// same seats with fewer drafts, no offer holds no draft, no request fails and every answer is
/// still speculation off's.
///
/// **Mutation.** Drop the guard that gives up when a cut keeps no draft (`multi_token_runs(cut) > 0`):
/// the round's plain runs, refused, are offered forever and this hangs.
#[test]
fn a_round_refused_again_and_again_is_cut_each_time() {
    let scripts: Vec<Vec<u32>> = (0..8).map(|seat| script(seat, 40)).collect();
    // The first two seats' drafts are never accepted, so once measured they run their one token
    // ahead of the drafting seats: a round's last cut is a prefix of two plain runs.
    let wrong: Vec<usize> = (0..8).map(|seat| if seat < 2 { 0 } else { 99 }).collect();
    let setup = Setup {
        lanes: Some(LANES),
        busy: usize::MAX,
        ..Setup::default()
    };
    let plain = laned(&scripts, &wrong, &setup, false);
    let run = laned(&scripts, &wrong, &setup, true);
    assert_eq!(run.answers.len(), 8, "a request failed");
    assert_eq!(run.answers, plain.answers, "speculation changed an answer");
    // Within one round: each refused offer is the last one's seats with fewer drafts. A round
    // starts again with an offer that holds no fewer drafts.
    let seats = |offer: &[(u32, usize)]| offer.iter().map(|(slot, _)| *slot).collect::<Vec<_>>();
    let mut cuts = 0;
    for pair in run.refusals.windows(2) {
        let [first, next] = pair else { continue };
        if seats(next) == seats(first) && drafting(next).len() < drafting(first).len() {
            cuts += 1;
        }
    }
    assert!(
        cuts >= 3,
        "no round was cut again and again: {:?}",
        run.refusals
    );
    // A cut that keeps no draft is the plain round, never offered.
    assert!(
        run.refusals.iter().all(|offer| !drafting(offer).is_empty()),
        "{:?}",
        run.refusals
    );
}

/// The refused offers of one round each: an offer that is no shorter prefix of the one before it starts a round.
fn refused_rounds(refusals: &[Vec<(u32, usize)>]) -> Vec<Vec<&Vec<(u32, usize)>>> {
    let mut rounds: Vec<Vec<&Vec<(u32, usize)>>> = Vec::new();
    for offer in refusals {
        match rounds.last_mut() {
            Some(round)
                if round
                    .last()
                    .is_some_and(|last| offer.len() < last.len() && last.starts_with(offer)) =>
            {
                round.push(offer);
            }
            _ => rounds.push(vec![offer]),
        }
    }
    rounds
}

/// **A round short of records is cut to the round that fits, in two cuts** (the 3090's lanes experiment of 2026-11-19:
/// `records-short bytes=<N> need=lane` at a round's first verify call, offered again 5,468 times for 87 passes; and
/// the review of d62617c82: one cut of one run left eight runs with room for five without a single verify). The
/// budget backs five runs of eight: the round is refused at eight runs and at seven, the two refusals' bytes say
/// what a run takes, and the third offer is the five-run round, which runs. No round is refused a third time, the
/// seats past the cut ask no verify of their own, and every answer is speculation off's.
///
/// **Mutation.** Cut a run a refusal as for lanes: rounds are refused three times. Leave the seats past the cut
/// their drafts: they ask alone and are refused.
#[test]
fn a_round_short_of_records_is_cut_to_the_round_that_fits() {
    let scripts: Vec<Vec<u32>> = (0..8).map(|seat| script(seat, 40)).collect();
    let wrong = vec![99; 8];
    let setup = Setup {
        lanes: Some(LANES),
        fit: Some((5, usize::MAX)),
        ..Setup::default()
    };
    let plain = laned(&scripts, &wrong, &setup, false);
    let run = laned(&scripts, &wrong, &setup, true);
    assert_eq!(run.answers.len(), 8, "a request failed");
    assert_eq!(run.answers, plain.answers, "speculation changed an answer");
    let rounds = refused_rounds(&run.refusals);
    assert!(!rounds.is_empty(), "no round was short");
    for round in &rounds {
        assert!(
            round.len() <= 2,
            "a round was refused a third time: {round:?}"
        );
    }
    assert!(
        run.passes.iter().any(|pass| drafting(pass).len() == 5),
        "the round that fits never ran: {:?}",
        run.passes
    );
    assert!(
        run.passes.iter().all(|pass| drafting(pass).len() <= 5),
        "{:?}",
        run.passes
    );
    assert_eq!(
        run.lone_refused, 0,
        "a seat past the cut asked its own verify"
    );
}

/// **A round nothing of which fits steps plain as one batch, and the next round may draft again**: the budget backs
/// no run for one round (two refused offers: eight runs, seven, and the bytes say none fits), the round is one plain
/// batch of its eight seats with no verify asked alone, and the rounds after it verify as batched passes. Lanes other
/// runs hold are still cut again and again (`a_round_refused_again_and_again_is_cut_each_time`, unchanged).
///
/// **Mutation.** Do not form the plain batch (drop `round_steps_plain` in the driver): no batch of eight is offered.
/// Keep the round's drafts: the seats ask alone and are refused.
#[test]
fn a_round_nothing_fits_is_one_plain_batch_and_the_next_drafts() {
    let scripts: Vec<Vec<u32>> = (0..8).map(|seat| script(seat, 40)).collect();
    let wrong = vec![99; 8];
    let setup = Setup {
        lanes: Some(LANES),
        fit: Some((0, 2)),
        ..Setup::default()
    };
    let plain = laned(&scripts, &wrong, &setup, false);
    let run = laned(&scripts, &wrong, &setup, true);
    assert_eq!(run.answers, plain.answers, "speculation changed an answer");
    assert_eq!(run.refusals.len(), 2, "{:?}", run.refusals);
    assert!(
        run.plain_batches.iter().any(|batch| batch.len() == 8),
        "the short round was not one plain batch: {:?}",
        run.plain_batches
    );
    assert_eq!(
        run.lone_refused, 0,
        "a seat of the plain round asked its own verify"
    );
    assert!(
        run.passes.iter().any(|pass| drafting(pass).len() >= 2),
        "no batched verify round after the plain one: {:?}",
        run.passes
    );
    let counts = run.counts.expect("speculation is on");
    assert!(counts.gate_plain_rounds >= 1, "{counts:?}");
}

/// **Where the record names the runs the budget cannot back, the round is cut once** (AMD's `shadows_short=<K>`: it
/// names one record's bytes a refusal, so two refusals' bytes say nothing): eight runs, room for five, the record says
/// three are short, and the second offer is the five-run round. One refusal a round, no verify asked alone.
///
/// **Mutation.** Ignore the record's count: a round is refused twice.
#[test]
fn a_round_short_by_a_named_count_is_cut_once() {
    let scripts: Vec<Vec<u32>> = (0..8).map(|seat| script(seat, 40)).collect();
    let wrong = vec![99; 8];
    let setup = Setup {
        lanes: Some(LANES),
        fit: Some((5, usize::MAX)),
        named: true,
        ..Setup::default()
    };
    let plain = laned(&scripts, &wrong, &setup, false);
    let run = laned(&scripts, &wrong, &setup, true);
    assert_eq!(run.answers, plain.answers, "speculation changed an answer");
    let rounds = refused_rounds(&run.refusals);
    assert!(!rounds.is_empty(), "no round was short");
    for round in &rounds {
        assert_eq!(round.len(), 1, "a round was refused again: {round:?}");
    }
    assert!(
        run.passes.iter().any(|pass| drafting(pass).len() == 5),
        "the round that fits never ran: {:?}",
        run.passes
    );
    assert_eq!(
        run.lone_refused, 0,
        "a seat past the cut asked its own verify"
    );
}

/// **On a backend that sizes no lanes a round short of records is cut once by the record's count, or is one plain
/// batch** (AMD's road: its round call takes no part and says what it was short of): with the count named
/// (`shadows_short=3` of eight runs) the second offer is the five-run round and it runs; with none, the round is one
/// plain batch of its eight seats. Either way no seat asks a verify of its own.
///
/// **Mutation run.** Delete the runtime's arm for a round no part of which was taken (`Ok(0)` with a shortage read):
/// neither the cut round nor the plain batch is seen.
#[test]
fn a_backend_without_lanes_cuts_by_the_count_or_steps_plain() {
    let scripts: Vec<Vec<u32>> = (0..8).map(|seat| script(seat, 40)).collect();
    let wrong = vec![99; 8];
    let named = Setup {
        fit: Some((5, usize::MAX)),
        named: true,
        ..Setup::default()
    };
    let plain = laned(&scripts, &wrong, &named, false);
    let run = laned(&scripts, &wrong, &named, true);
    assert_eq!(run.answers, plain.answers, "speculation changed an answer");
    for round in refused_rounds(&run.refusals) {
        assert_eq!(round.len(), 1, "a round was refused again: {round:?}");
    }
    assert!(
        run.passes.iter().any(|pass| drafting(pass).len() == 5),
        "the round that fits never ran: {:?}",
        run.passes
    );
    assert_eq!(
        run.lone_refused, 0,
        "a seat past the cut asked its own verify"
    );
    let unnamed = Setup {
        fit: Some((5, 1)),
        ..Setup::default()
    };
    let run = laned(&scripts, &wrong, &unnamed, true);
    assert_eq!(run.answers, plain.answers, "speculation changed an answer");
    assert_eq!(run.refusals.len(), 1, "{:?}", run.refusals);
    assert!(
        run.plain_batches.iter().any(|batch| batch.len() == 8),
        "the short round was not one plain batch: {:?}",
        run.plain_batches
    );
    assert_eq!(
        run.lone_refused, 0,
        "a seat of the plain round asked its own verify"
    );
}

/// **A draft word answering the ordinary `BUSY` is this round's, never the drafter given up for the request** (the
/// review of 2982c71e1: the reading was the device's record, which AMD's draft word does not write, so a request's
/// first refused draft dropped its drafter for good): the first drafts of the run are refused `BUSY` with no record,
/// and the requests draft and verify all the same afterwards.
///
/// **Mutation run.** Read the record instead of the status (`records_short_noted`): no request asks its drafter again.
#[test]
fn a_draft_word_answering_busy_is_this_rounds() {
    let scripts: Vec<Vec<u32>> = (0..8).map(|seat| script(seat, 40)).collect();
    let wrong = vec![99; 8];
    let setup = Setup {
        busy_drafts: 8,
        ..Setup::default()
    };
    let plain = laned(&scripts, &wrong, &setup, false);
    let run = laned(&scripts, &wrong, &setup, true);
    assert_eq!(run.answers, plain.answers, "speculation changed an answer");
    // every request went on asking its drafter: eight refused asks, then many more (eight in all where the first
    // refusal gives the drafter up, the requests then drafting by prompt lookup alone)
    assert!(
        run.draft_asks > 24,
        "the drafter was given up after a busy draft: {} asks",
        run.draft_asks
    );
}

/// **How many runs fit is read off two refusals' bytes**, and never guessed.
#[test]
fn the_runs_that_fit_are_read_off_the_bytes() {
    use crate::execute::runs_that_fit;
    // the first refusal: one run fewer
    assert_eq!(runs_that_fit(None, (8, 300)), Some(7));
    // eight runs short of 300, seven short of 200: a run takes 100, two more must go
    assert_eq!(runs_that_fit(Some((8, 300)), (7, 200)), Some(5));
    // the 3090's figures: 5 lanes short at eight runs, 4 at seven: three fit
    assert_eq!(
        runs_that_fit(Some((8, 503_316_480)), (7, 402_653_184)),
        Some(3)
    );
    // nothing fits
    assert_eq!(runs_that_fit(Some((8, 800)), (7, 700)), Some(0));
    // a shortage that is not whole runs rounds up
    assert_eq!(runs_that_fit(Some((8, 250)), (7, 150)), Some(5));
    // the figures do not say: no bytes named, bytes that did not fall, no run dropped
    assert_eq!(runs_that_fit(Some((8, 0)), (7, 0)), None);
    assert_eq!(runs_that_fit(Some((8, 300)), (7, 300)), None);
    assert_eq!(runs_that_fit(Some((8, 300)), (8, 200)), None);
}

/// **The gate lets go of seats that propose nothing** (the 3090's eight-client cell of 2026-11-19, through the
/// runtime: the request's ask, the tally's yield and the gate's budget together): eight seats. With a ring for every
/// seat the gate verifies; with a ring for two of the eight, the six seats whose answers are empty are given no draft
/// round after round and are let go (`SEAT_LET_GO_ROUNDS`), and the rounds after that are the two drafting seats'
/// beside six plain rows; a seat any rounds leave plain eight times in a row is let go too. Every answer is speculation
/// off's.
///
/// **The device is told each seat let go at once** (ABI 86, `let_go_drafting`): once a seat, the seats the counter
/// counts, and none where nothing was let go; a seat never told would wait out the device's idle count, its rows fed to
/// the drafter and its steps held off the chain.
///
/// **Mutation.** Price every seat at a yield of one in `round_gate`: the six seats are given drafts, none is let go,
/// and the let-go assertion fails. Drop the gate's `let_go_drafting` beside its `stop_drafting`: the told seats fall
/// short of the count and this fails. Answer `device_room_gives` alone in `room_gives`: the queue's wake fails.
#[test]
fn the_gate_lets_go_of_seats_that_propose_nothing() {
    let scripts: Vec<Vec<u32>> = (0..8).map(|seat| script(seat, 120)).collect();
    let wrong = vec![999; 8];
    let whole = vec![(
        8,
        RoundPrices {
            call_rows: 0,
            plain: 0.021,
            verify: vec![VerifyRoundPrice {
                calls: 1,
                extra_rows: 24.0,
                seconds: 0.044,
                slope: Some(0.000_36),
            }],
        },
    )];
    let every_ring = Setup {
        whole: whole.clone(),
        ..Setup::default()
    };
    let two_rings = Setup {
        whole,
        ringless: (2..8).collect(),
        ..Setup::default()
    };
    let plain = laned(&scripts, &wrong, &every_ring, false);
    let all = laned(&scripts, &wrong, &every_ring, true);
    let mixed = laned(&scripts, &wrong, &two_rings, true);
    assert_eq!(all.answers, plain.answers, "speculation changed an answer");
    assert_eq!(
        mixed.answers, plain.answers,
        "speculation changed an answer"
    );
    let rounds = |run: &Laned| {
        let counts = run.counts.expect("speculation is on");
        (counts.gate_verify_rounds, counts.gate_plain_rounds)
    };
    let (all_verify, all_plain) = rounds(&all);
    let (mixed_verify, mixed_plain) = rounds(&mixed);
    let let_go = |run: &Laned| run.counts.expect("speculation is on").gate_let_go;
    eprintln!(
        "all={all_verify}/{all_plain} mixed={mixed_verify}/{mixed_plain} let_go={}/{}",
        let_go(&all),
        let_go(&mixed)
    );
    assert!(
        all_verify > all_plain,
        "every ring: {all_verify} verify, {all_plain} plain"
    );
    assert_eq!(let_go(&all), 0, "a seat that proposes was let go");
    // the six seats that propose nothing, and the two ring seats too once the rounds left them plain eight times
    assert!(
        let_go(&mixed) >= 6,
        "two rings of eight: {} seats let go",
        let_go(&mixed)
    );
    assert!(all.let_go_told.is_empty(), "{:?}", all.let_go_told);
    let mut told = mixed.let_go_told.clone();
    told.sort_unstable();
    told.dedup();
    assert_eq!(
        told.len(),
        mixed.let_go_told.len(),
        "a seat told twice: {:?}",
        mixed.let_go_told
    );
    assert_eq!(
        told.len() as u64,
        let_go(&mixed),
        "the device was not told every seat let go: {told:?}"
    );
    // what wakes the head of a serve loop's queue: every seat let go, and nothing where none was
    assert_eq!(mixed.room_gives, let_go(&mixed), "the queue is not woken");
    assert_eq!((all.room_gives, plain.room_gives), (0, 0));
}

/// **Only requests that may draft compete for the lanes**: twenty seats, twelve of whose requests
/// constrain their answer and never speculate, eight that draft and are always accepted. The
/// eight fit eight lanes, so no round is lane-limited and every one of them drafts beside the
/// others; every answer is speculation off's.
///
/// **Mutation.** Rank every ready seat for the lanes (drop the `drafting_seats` filter in
/// `gate_round`): the constrained seats, never measured, hold the lanes and nobody drafts.
#[test]
fn only_seats_that_may_draft_compete_for_lanes() {
    let scripts: Vec<Vec<u32>> = (0..20).map(|seat| script(seat, 40)).collect();
    let wrong = vec![99; 20];
    let setup = Setup {
        lanes: Some(LANES),
        constrained: (0..12).collect(),
        ..Setup::default()
    };
    let plain = laned(&scripts, &wrong, &setup, false);
    let run = laned(&scripts, &wrong, &setup, true);
    assert_eq!(run.answers, plain.answers, "speculation changed an answer");
    assert!(run.refusals.is_empty(), "{:?}", run.refusals);
    let full = run
        .passes
        .iter()
        .filter(|pass| drafting(pass).len() == LANES)
        .count();
    assert!(
        full >= 3,
        "the eight drafting seats hardly drafted together: {:?}",
        run.passes
    );
    let counts = run.counts.expect("speculation is on");
    assert_eq!(counts.lane_limited_rounds, 0);
}

/// **A backend that sizes no lanes is shaped exactly as before**: twenty clients with no lane
/// answered and with more lanes than seats verify the same passes, draft the same tokens and
/// answer the same, and no round is lane-limited.
///
/// **Mutation.** Read `None` as zero lanes in `gate_round` (`tally.lanes.get().unwrap_or(0)`):
/// no seat drafts beside another and this fails.
#[test]
fn no_lane_limit_changes_nothing() {
    let (scripts, wrong) = twenty_seats();
    let unlimited = laned(&scripts, &wrong, &Setup::default(), true);
    let roomy = laned(
        &scripts,
        &wrong,
        &Setup {
            lanes: Some(20),
            ..Setup::default()
        },
        true,
    );
    assert_eq!(unlimited.answers, roomy.answers);
    assert_eq!(unlimited.passes, roomy.passes);
    assert!(
        unlimited
            .passes
            .iter()
            .any(|pass| drafting(pass).len() > LANES)
    );
    let (none, twenty) = (
        unlimited.counts.expect("speculation is on"),
        roomy.counts.expect("speculation is on"),
    );
    assert_eq!((none.lanes, none.lane_limited_rounds), (None, 0));
    assert_eq!((twenty.lanes, twenty.lane_limited_rounds), (Some(20), 0));
    assert_eq!(
        (none.verify_steps, none.drafted, none.accepted),
        (twenty.verify_steps, twenty.drafted, twenty.accepted)
    );
}

/// **The lane holders are the seats of highest acceptance, the least measured first among equal
/// rates, then round order; none while the seats fit the lanes.**
///
/// **Mutation.** Sort ascending: the worst seats hold the lanes and this fails. Drop the trials
/// from the order: the rejected seats 0 and 2 keep the lanes from the untried 4 and 5.
#[test]
fn lane_holders_are_the_most_accepted_seats() {
    let seats: Vec<RequestSlotId> = (0..5).map(RequestSlotId::new).collect();
    let rates = [0.2, 0.9, 0.5, 0.9, f64::NAN];
    let trials = [3.0; 5];
    assert_eq!(lane_holders(&seats, &rates, &trials, 5), None);
    assert_eq!(lane_holders(&seats, &rates, &trials, 9), None);
    assert_eq!(
        lane_holders(&seats, &rates, &trials, 3),
        Some(vec![seats[1], seats[3], seats[2]])
    );
    assert_eq!(lane_holders(&seats, &rates, &trials, 0), Some(Vec::new()));
    let seats: Vec<RequestSlotId> = (0..6).map(RequestSlotId::new).collect();
    assert_eq!(
        lane_holders(&seats, &[0.0; 6], &[1.0, 0.5, 1.0, 0.5, 0.0, 0.0], 2),
        Some(vec![seats[4], seats[5]])
    );
}

/// **A cut keeps the longest prefix with at most the lanes' runs of more than one token.**
#[test]
fn a_lane_cut_holds_no_more_drafts_than_lanes_and_keeps_every_run() {
    let run = |slot: u32, length: usize| DraftRun {
        slot: RequestSlotId::new(slot),
        position: 1,
        tokens: vec![1; length],
    };
    let runs = [run(0, 3), run(1, 1), run(2, 2), run(3, 1), run(4, 4)];
    let lengths = |lanes| {
        lane_cut(&runs, lanes)
            .iter()
            .map(|run| run.tokens.len())
            .collect::<Vec<_>>()
    };
    assert_eq!(multi_token_runs(&runs), 3);
    assert_eq!(lengths(3), vec![3, 1, 2, 1, 4]);
    assert_eq!(lengths(2), vec![3, 1, 2, 1, 1]);
    assert_eq!(lengths(1), vec![3, 1, 1, 1, 1]);
    assert_eq!(lengths(0), vec![1; 5]);
}

/// **The lanes are read off the effective plan's `verify-lanes` entry**: its first parameter;
/// none without one.
///
/// **Mutation.** Read the role's asked count (`requirement`) or the first entry of the plan: the
/// plan below answers another number and this fails.
#[test]
fn the_lanes_are_the_effective_plans_answer() {
    let entry = |role: u32, lanes: u64| {
        let asked = Role::request(role, Role::PREFERRED, Role::NATIVE, [lanes, 0, 0, 0]);
        Role::answer(
            &asked,
            Role::NATIVE,
            [lanes, 0, 0, 0],
            Role::REASON_HONOURED,
        )
    };
    assert_eq!(answered_verify_lanes(&[]), None);
    assert_eq!(
        answered_verify_lanes(&[entry(precision_role::PROMPT_PASS, 256)]),
        None
    );
    assert_eq!(
        answered_verify_lanes(&[
            entry(precision_role::PROMPT_PASS, 256),
            entry(precision_role::VERIFY_LANES, 8)
        ]),
        Some(8)
    );
    assert_eq!(
        answered_verify_lanes(&[entry(precision_role::VERIFY_LANES, 0)]),
        Some(0)
    );
}

/// **The words a laned round gate asks the device are today's** (ADR-0069 step 6, the review of S6-0: the pinned worlds
/// never hold lanes, so `lane_holders` and `lane_cut` and the round gate past its early return were not pinned). Twenty
/// seats over eight lanes with the round gate priced (the world of
/// [`eight_lanes_twenty_clients_with_the_round_gate`]): every verify pass, every refused round, every plain batch and every
/// answer, pinned as one digest; the run verifies, within the lanes.
///
/// **Mutation (run).** Hand out one lane fewer (`take(lanes - 1)` in `lane_holders`): the holders move and the digest with
/// them. (Ranking ties by the most-measured seat first is not seen here: the twenty seats' rates never tie once measured.)
#[test]
fn the_words_a_laned_round_gate_asks_are_todays() {
    let (scripts, wrong) = twenty_seats();
    let whole = vec![(
        20,
        RoundPrices {
            call_rows: 0,
            plain: 0.030,
            verify: vec![VerifyRoundPrice {
                calls: 1,
                extra_rows: 24.0,
                seconds: 0.040,
                slope: Some(0.000_36),
            }],
        },
    )];
    let run = laned(
        &scripts,
        &wrong,
        &Setup {
            lanes: Some(LANES),
            whole,
            ..Setup::default()
        },
        true,
    );
    assert!(!run.passes.is_empty(), "the laned world verified nothing");
    let words = format!(
        "passes={:?}\nrefusals={:?}\nplain_batches={:?}\nanswers={:?}",
        run.passes, run.refusals, run.plain_batches, run.answers
    );
    let digest = words.bytes().fold(0xcbf2_9ce4_8422_2325_u64, |hash, byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
    });
    // pinned 2026-11-21 on main at ca0ca7f1b; again 2026-12-09, when a seat given no draft for eight gate rounds in a
    // row is let go (`SEAT_LET_GO_ROUNDS`); and on 2026-12-25 over scripts that repeat nothing, by the code before copies of
    // the text were gated and the code after it alike
    assert_eq!(
        digest, 17_526_365_216_714_910_412,
        "the words a laned round gate asks moved: {words}"
    );
}
