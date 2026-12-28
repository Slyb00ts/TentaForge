// =============================================================================
// File: tests/speculation_policy.rs
// Description: The speculation policy beside other requests (TF-P02-124): a round another
//              request's draft made a verify pass charges a request only its own rows, so a
//              request whose drafts are accepted less often still drafts in it; a request alone
//              still pays the whole round, and a request whose drafts never pay adds no rows.
//              Pure-function cases at the TF-P02-122 measured prices, and the scripted executor
//              driven through the concurrent driver.
// =============================================================================

use super::{
    AUTHORIZATION_HORIZON_SECONDS, ConcurrentWorld, SCRIPT_END_OF_SEQUENCE, ScriptedSteps,
    credential, tenant,
};
use crate::auth::AuthenticationGate;
use crate::concurrent::{ConcurrentServing, Turn};
use crate::entry::ServingEntry;
use crate::execute::{
    adaptive_draft_length, adaptive_draft_length_beside_verify, lone_probe_length,
};
use crate::fixture::MODEL;
use crate::ports::PromptTurn;
use crate::quota::{TenantGovernor, TenantQuota};
use crate::request::ServingRequest;

/// What TF-P02-122 measured on Qwen 3.8 27B MXFP4 + DFlash 2 over the tensor pair at eight
/// clients: a 24 ms plain round, about 0.36 ms a verify row (0.015 of it) and a verify round's
/// premium beyond its rows of about 11 ms (0.47 of it); each request's share of a 32-row round is
/// three drafted tokens.
const ROW_COST: f64 = 0.015;
const FIXED_COST: f64 = 0.47;
const SHARE: usize = 3;

/// Decayed counts that read as acceptance `rate`.
fn accepting(rate: f64) -> Option<(f64, f64)> {
    Some((rate * 10.0, (1.0 - rate) * 10.0))
}

/// **The TF-P02-122 straggler drafts beside seven drafting requests.** At 43% acceptance its
/// share of three tokens does not pay a verify round's fixed price on its own, so alone in the
/// decision it declines; beside a round that verifies anyway its rows are all it pays and it
/// drafts. A request at 70% drafts either way.
///
/// **Mutation.** Value a run of one row at `1` beside a verify round (the old price, in
/// `adaptive_draft_length_beside_verify`): the straggler declines again and this fails.
#[test]
fn the_straggler_drafts_beside_a_round_that_verifies_anyway() {
    let straggler = accepting(0.43);
    assert_eq!(
        adaptive_draft_length(SHARE, straggler, Some(ROW_COST), FIXED_COST, (8, 0), false),
        0,
        "the measured straggler no longer declines on its own, so this case says nothing"
    );
    let beside =
        adaptive_draft_length_beside_verify(SHARE, straggler, Some(ROW_COST), FIXED_COST, 8);
    assert!(
        beside >= 1,
        "the straggler declined beside a verify round: {beside}"
    );
    let others = accepting(0.70);
    assert!(adaptive_draft_length(SHARE, others, Some(ROW_COST), FIXED_COST, (8, 0), false) >= 1);
    assert!(adaptive_draft_length_beside_verify(SHARE, others, Some(ROW_COST), FIXED_COST, 8) >= 1);
}

/// **A request whose drafts are never accepted adds no rows beside a verify round**, at eight
/// clients and at 32, however cheap the rows: what declining keeps is real (32 clients lost 3.7%
/// with every request drafting, TF-P02-122). Nor does one whose rows cost more than its tokens.
///
/// **Mutation.** Answer `limit` from `adaptive_draft_length_beside_verify` whatever the price:
/// every case here drafts and this fails.
#[test]
fn a_draft_that_never_pays_adds_no_rows_beside_a_verify_round() {
    for live in [8, 32] {
        for row_cost in [0.0, ROW_COST] {
            assert_eq!(
                adaptive_draft_length_beside_verify(
                    SHARE,
                    accepting(0.0),
                    Some(row_cost),
                    FIXED_COST,
                    live
                ),
                0,
                "live={live} row_cost={row_cost}"
            );
        }
    }
    // At 32 clients a row costing a tenth of a plain round costs each request 3.2 of its share:
    // 30% acceptance is far from paying for it.
    assert_eq!(
        adaptive_draft_length_beside_verify(1, accepting(0.3), Some(0.1), FIXED_COST, 32),
        0
    );
}

/// **A request alone pays the whole round, so its acceptance decides** (the lone straggler): at
/// 43% acceptance a cheap round is worth its whole share and a dear one none of it.
///
/// **Mutation.** Drop `fixed` from the denominator of `best_draft_length`: the dear round drafts.
#[test]
fn a_request_alone_drafts_only_while_the_round_pays() {
    let straggler = accepting(0.43);
    assert!(adaptive_draft_length(15, straggler, Some(0.01), 0.1, (1, 0), false) >= 1);
    assert_eq!(
        adaptive_draft_length(15, straggler, Some(0.01), 1.0, (1, 0), false),
        0
    );
}

/// `clients` requests of one tenant at once over `steps`, of up to `ceiling` tokens each, with
/// batching and speculation on or off.
pub(super) fn speculating_world(
    steps: ScriptedSteps,
    clients: u32,
    ceiling: u64,
    speculating: bool,
) -> ConcurrentWorld {
    // (the gate past its opening: these worlds answer at most `ceiling` tokens, 32 for most, the opening's length)
    speculating_world_opening(steps, clients, ceiling, speculating, 0)
}

/// [`speculating_world`] with an opening of `opening` generated tokens (`GATE_OPENING_TOKENS`): its verifies feed the
/// openings' pool, the ones past it the steady pool.
pub(super) fn speculating_world_opening(
    steps: ScriptedSteps,
    clients: u32,
    ceiling: u64,
    speculating: bool,
    opening: u64,
) -> ConcurrentWorld {
    let mut world = ConcurrentWorld::built(steps, crate::execute::PrefixSharing::Disabled, true)
        .expect("a batching world");
    world.runtime = world
        .runtime
        .speculating(speculating)
        .with_gate_opening(opening);
    let entry = ServingEntry::new(
        AuthenticationGate::new().expect("a gate"),
        crate::fixture::configuration_with_ceiling(ceiling).expect("a configuration"),
        TenantGovernor::new().with(
            tenant(),
            TenantQuota::of(
                clients * 64,
                60,
                clients,
                1 << 30,
                AUTHORIZATION_HORIZON_SECONDS,
            )
            .expect("a quota"),
        ),
    );
    world.serving = ConcurrentServing::over(entry, &world.runtime).expect("a driver");
    world
}

/// What one scripted run answers: each request's committed tokens by slot, and every verify
/// pass as `(slot, run length)` per run.
pub(super) type Run = (Vec<(u32, Vec<u32>)>, Vec<Vec<(u32, usize)>>);

/// `scripts.len()` greedy requests over a verifying, drafting executor whose seat `i` drafts
/// wrong at `wrong[i]`, rows priced at `row_cost` and rounds at `fixed`, run to the end.
fn scripted(scripts: &[Vec<u32>], wrong: &[usize], prices: (f64, f64), speculating: bool) -> Run {
    scripted_cut(scripts, wrong, prices, 1, speculating)
}

/// [`scripted`] over an executor whose verify round may make `calls` calls.
fn scripted_cut(
    scripts: &[Vec<u32>],
    wrong: &[usize],
    (row_cost, fixed): (f64, f64),
    calls: usize,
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
        .cutting_rounds(calls);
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

/// Seat `seat`'s script: `length` tokens of the fixture's vocabulary, then the end of sequence.
pub(super) fn script(seat: usize, length: usize) -> Vec<u32> {
    let text = never_repeating(PLACES);
    let from = seat * 7 % PLACES;
    let mut tokens: Vec<u32> = text[..PLACES]
        .iter()
        .copied()
        .cycle()
        .skip(from)
        .take(length)
        .collect();
    tokens.push(SCRIPT_END_OF_SEQUENCE);
    tokens
}

/// The tokens after which [`never_repeating`] has said every three neighbours once.
const PLACES: usize = (SCRIPT_END_OF_SEQUENCE as usize).pow(3);

/// Verify passes in which `slot` ran its next token alone while another seat verified a draft.
fn plain_beside_drafts(passes: &[Vec<(u32, usize)>], slot: u32) -> usize {
    passes
        .iter()
        .filter(|pass| {
            pass.iter().any(|&(at, length)| at == slot && length == 1)
                && pass.iter().any(|&(at, length)| at != slot && length > 1)
        })
        .count()
}

/// **Eight clients, one straggler: it drafts in the rounds the others verify, and every answer
/// is speculation off's.** Seat 0's drafts are wrong at their second token (about half accepted),
/// the other seven's never; at the TF-P02-122 prices the straggler's share does not pay a round on
/// its own. Before TF-P02-124 it took a run of one row in every round the others drafted.
///
/// **Mutation.** Drop the driver's second gather (`offer_batched_decode`): seat 0 runs one row
/// beside the others' drafts in most rounds and this fails.
#[test]
fn eight_clients_the_straggler_drafts_beside_the_others() {
    let scripts: Vec<Vec<u32>> = (0..8).map(|seat| script(seat, 40)).collect();
    let mut wrong = vec![99; 8];
    wrong[0] = 1;
    // At half its drafts accepted, the straggler's share of three pays `1.875 / 1.96` of a plain
    // step on its own and `1.875 / 1.96` against `1 / 1.6` beside a round that verifies anyway.
    let prices = (ROW_COST, 0.6);
    let (plain, plain_passes) = scripted(&scripts, &wrong, prices, false);
    let (speculated, passes) = scripted(&scripts, &wrong, prices, true);
    assert!(plain_passes.is_empty(), "speculation off verified");
    assert_eq!(plain.len(), 8);
    assert_eq!(speculated, plain, "speculation changed an answer");
    let straggler_drafts = passes
        .iter()
        .filter(|pass| pass.iter().any(|&(slot, length)| slot == 0 && length > 1))
        .count();
    let lonely = plain_beside_drafts(&passes, 0);
    // The last positions of an answer leave no room to draft: at most one such round.
    assert!(
        lonely <= 1,
        "the straggler ran one row beside drafting seats in {lonely} rounds \
         (drafted in {straggler_drafts}): {passes:?}"
    );
    assert!(
        straggler_drafts >= 5,
        "the straggler hardly drafted: {passes:?}"
    );
}

/// **32 clients, four of whose drafts are never accepted: those four add no rows, and every
/// answer is speculation off's.** Their first draft is proposed (no acceptance is measured yet)
/// and rejected; from then on a draft of theirs commits nothing beside the round it would widen.
///
/// **Mutation.** Answer `limit` from `adaptive_draft_length_beside_verify`: the four draft beside
/// every verify round and this fails.
#[test]
fn thirty_two_clients_a_draft_that_never_pays_stays_one_row() {
    let scripts: Vec<Vec<u32>> = (0..32).map(|seat| script(seat, 40)).collect();
    let mut wrong = vec![99; 32];
    for seat in [3, 11, 19, 27] {
        wrong[seat] = 0;
    }
    let prices = (ROW_COST, FIXED_COST);
    let (plain, _) = scripted(&scripts, &wrong, prices, false);
    let (speculated, passes) = scripted(&scripts, &wrong, prices, true);
    assert_eq!(plain.len(), 32);
    assert_eq!(speculated, plain, "speculation changed an answer");
    for slot in [3_u32, 11, 19, 27] {
        let drafted = passes
            .iter()
            .filter(|pass| pass.iter().any(|&(at, length)| at == slot && length > 1))
            .count();
        assert!(
            drafted <= 1,
            "slot {slot} drafted {drafted} times with every draft rejected"
        );
    }
    let others_drafted = passes
        .iter()
        .filter(|pass| pass.iter().any(|&(at, length)| at == 0 && length > 1))
        .count();
    assert!(others_drafted >= 5, "the accepted seats hardly drafted");
}

/// **A round is priced at its own seat count, or the nearest one measured both ways.** When a
/// request finishes, the seat count it leaves has often never been measured; before TF-P02-124
/// that left the costs unknown and every request on plain steps until the coordinated probe.
///
/// **Mutation.** Answer `seats` only when it was measured (`priced_seats`): the unmeasured counts
/// answer `None` and this fails. Let a lone request fall back too: it answers `Some(4)` and fails.
#[test]
fn a_round_is_priced_at_the_nearest_measured_seat_count() {
    use crate::execute::priced_seats_for_test as priced;
    // Plain steps measured at 1, 4, 7 and 8 seats, verify passes at 1, 4 and 8.
    let plain = [1, 4, 7, 8];
    let verify = [1, 4, 8];
    assert_eq!(priced(&plain, &verify, 8), Some(8));
    assert_eq!(
        priced(&plain, &verify, 7),
        Some(8),
        "7 has no verify measured"
    );
    assert_eq!(
        priced(&plain, &verify, 6),
        Some(8),
        "4 and 8 are equally near: the wider"
    );
    assert_eq!(priced(&plain, &verify, 5), Some(4));
    // Beside others, never a lone request's prices; alone, only its own.
    assert_eq!(priced(&plain, &verify, 2), Some(4));
    assert_eq!(priced(&plain, &verify, 1), Some(1));
    assert_eq!(priced(&plain, &[4, 8], 1), None);
    assert_eq!(priced(&plain, &[], 2), None);
}

/// **A request asked again beside a verify round never opens another verify call.** 32 clients
/// over rounds of up to two 64-row calls: eight accept every draft and draft their share of three,
/// 24 accept half and decline on their own, so the round holds 56 rows, one call. Each of the 24
/// would draft one token at its own rows' price, but only eight rows are left in that call; a
/// row past it opens a second call, a whole pass the row price does not cover (TF-P02-124: 32
/// clients fell from 535 to 488 tok/s on the pair). Every answer is speculation off's.
///
/// **Mutation.** Give a request asked again its whole limit, not the room left
/// (`limit.min(room)` in `draft_limit`): rounds of 80 rows, two calls, and this fails.
#[test]
fn thirty_two_clients_asked_again_stay_within_the_rounds_calls() {
    let scripts: Vec<Vec<u32>> = (0..32).map(|seat| script(seat, 40)).collect();
    let wrong: Vec<usize> = (0..32).map(|seat| if seat < 8 { 99 } else { 1 }).collect();
    let prices = (ROW_COST, 0.6);
    let (plain, _) = scripted_cut(&scripts, &wrong, prices, 2, false);
    let (speculated, passes) = scripted_cut(&scripts, &wrong, prices, 2, true);
    assert_eq!(plain.len(), 32);
    assert_eq!(speculated, plain, "speculation changed an answer");
    let rows = |pass: &Vec<(u32, usize)>| pass.iter().map(|&(_, length)| length).sum::<usize>();
    let joined = passes
        .iter()
        .filter(|pass| pass.iter().any(|&(slot, length)| slot >= 8 && length > 1))
        .count();
    let wide = passes.iter().filter(|pass| rows(pass) > 64).count();
    // The first round drafts every share (no acceptance is measured yet): two calls once.
    assert!(wide <= 1, "{wide} rounds took a second call: {passes:?}");
    assert!(
        joined >= 5,
        "the requests asked again hardly drafted: {passes:?}"
    );
}

/// What one marked-or-not scripted run answered: the committed tokens by slot, every verify pass, what speculation and
/// the round gate counted, how many picks the executor handed out, how many of them it had swept into a verify pass, and how
/// many plain steps it answered with a whole row.
type MarkedRun = (
    Run,
    Option<crate::execute::SpeculationCounts>,
    u64,
    u64,
    u64,
);

/// [`scripted`] over an executor that answers a marked seat with its pick or not (`picking`), returning the
/// speculation tally as well.
fn scripted_marked(
    scripts: &[Vec<u32>],
    wrong: &[usize],
    prices: (f64, f64),
    picking: bool,
) -> MarkedRun {
    let clients = u32::try_from(scripts.len()).expect("clients");
    let mut steps = ScriptedSteps::new(Vec::new())
        .holding(scripts.to_vec())
        .not_rewinding()
        .verifying()
        .drafting_per_seat(wrong.to_vec())
        .pricing_rows(prices.0)
        .pricing_rounds(prices.1)
        .cutting_rounds(1);
    if picking {
        steps = steps.picking();
    }
    let mut world = speculating_world(steps, clients, 32, true);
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
    let counts = world.runtime.speculation_counts();
    let picks = world.steps.borrow().picks_delivered;
    let swept = world.steps.borrow().swept_marked;
    let decoded = world.steps.borrow().decoded.len() as u64;
    ((answers, passes), counts, picks, swept, decoded - picks)
}

/// **A marked seat's plain steps and its prompt-lookup verify rounds commit the unmarked road's tokens and count the
/// same speculation** (ADR-0063, AMD's conditions 2 and 4): scripted seats whose drafts are accepted, rejected at a
/// position and cut off by the end of the sequence (a seat that ends with a draft pending) run at one seat and at
/// several, with the executor answering a marked seat with the pick of its row or not. The committed tokens, every verify
/// pass, the verify steps, the drafted, accepted and row counts and the round gate's plain and verify rounds, which are
/// what the gate prices from, are equal with the mark on and off; and the marked runs really took the pick road, in every
/// plain step, the one right behind a verify too.
///
/// **Mutation.** Hand a seat a pick of the wrong token (the highest index of a tie), or mark a seat during its walk:
/// a request commits another token or a verify pass differs. Leave a seat unmarked while the places of its last verify's rows
/// stand, though each was read: the step behind that verify is answered with a row.
#[test]
fn a_marked_seat_commits_the_unmarked_tokens_and_leaves_the_speculation_tally_alone() {
    // (scripts, where each seat drafts wrong, row price and round price): cheap rounds draft everywhere, dear ones make the
    // gate step plainly and verify only to probe, so plain steps and verify rounds interleave
    let eight = |length: usize| (0..8).map(|seat| script(seat, length)).collect::<Vec<_>>();
    type Case = (Vec<Vec<u32>>, Vec<usize>, (f64, f64));
    let cases: [Case; 5] = [
        (
            vec![script(0, 24), script(1, 24)],
            vec![usize::MAX, usize::MAX],
            (0.015, 0.47),
        ),
        (
            eight(30),
            vec![usize::MAX, 4, 9, usize::MAX, 6, 12, usize::MAX, 3],
            (0.3, 3.0),
        ),
        (eight(30), vec![usize::MAX; 8], (0.1, 1.0)),
        // seats whose drafts are always wrong stop drafting while the others still do: they are swept into the
        // others' verify passes as runs of one
        (
            vec![script(0, 30), script(1, 30), script(2, 30), script(3, 30)],
            vec![usize::MAX, 0, usize::MAX, 0],
            (0.015, 0.47),
        ),
        // seats whose sequences end inside their drafts
        (
            vec![script(0, 6), script(1, 22), script(2, 9), script(3, 30)],
            vec![usize::MAX; 4],
            (0.2, 2.0),
        ),
    ];
    let mut interleaved = false;
    let mut swept = false;
    for (scripts, wrong, prices) in cases {
        let plain = scripted_marked(&scripts, &wrong, prices, false);
        let marked = scripted_marked(&scripts, &wrong, prices, true);
        assert_eq!(plain.2, 0, "the unmarked run took the pick road");
        assert_eq!(marked.4, 0, "plain steps of marked seats read a row");
        assert_eq!(
            marked.0,
            plain.0,
            "{} seats: tokens or verify passes moved",
            scripts.len()
        );
        let (plain_counts, marked_counts) = (
            plain.1.expect("speculation counts"),
            marked.1.expect("speculation counts"),
        );
        interleaved |= marked.2 > 0 && plain_counts.verify_steps > 0;
        // a verify pass of a run of one beside a drafted run: a plain seat swept in because another seat drafted
        swept |=
            marked.3 > 0
                && plain.0.1.iter().any(|pass| {
                    pass.iter().any(|(_, n)| *n == 1) && pass.iter().any(|(_, n)| *n > 1)
                });
        assert_eq!(
            marked_counts,
            plain_counts,
            "{} seats: the tally or the gate's counts moved with the mark",
            scripts.len()
        );
    }
    assert!(
        interleaved,
        "no case both verified drafts and answered a step with a pick, so lookup never interleaved with marked steps"
    );
    assert!(
        swept,
        "no marked seat was swept into a verify pass as a run of one beside a drafted run, so the sweep path was never taken"
    );
}

/// **A step may be answered with the device's pick once every row of the verify before it was read**, and no sooner: a row that
/// is left is the next step's own answer.
///
/// **Mutation.** Ask whether the places are gone, and no step behind a verify is; answer yes always, and a seat in its walk is.
#[test]
fn a_verify_is_read_once_no_row_of_it_is_left() {
    let read = crate::execute::verified_rows_read_for_test;
    assert!(read(&[]), "no verify");
    assert!(read(&[false, false, false]), "places of rows taken");
    assert!(!read(&[false, false, true]), "the last row is left");
    assert!(!read(&[true]), "a row nobody took");
}

/// What a verify-pick run left behind: the answers and passes, the speculation counts, the slots of the runs answered with
/// picks, and how many of those picks were of a row with no number in it.
type VerifyPickRun = (
    Run,
    Option<crate::execute::SpeculationCounts>,
    Vec<u32>,
    u64,
);

/// [`scripted_marked`] for the verify word: the executor answers the multi-token runs of marked seats with picks
/// (`picking`), seat `nan.0`'s `nan.1`-th row is nothing but `NaN`, and the seats named by `sampled` ask for a
/// temperature (those are never marked).
fn scripted_verify_picks(
    scripts: &[Vec<u32>],
    wrong: &[usize],
    nan: Option<(usize, usize)>,
    sampled: &[bool],
    picking: bool,
) -> VerifyPickRun {
    let clients = u32::try_from(scripts.len()).expect("clients");
    let mut steps = ScriptedSteps::new(Vec::new())
        .holding(scripts.to_vec())
        .not_rewinding()
        .verifying()
        .drafting_per_seat(wrong.to_vec())
        .pricing_rows(0.015)
        .pricing_rounds(0.47)
        .cutting_rounds(1);
    if picking {
        steps = steps.verify_picking();
    }
    if let Some((seat, read)) = nan {
        steps = steps.nan_row_at(seat, read);
    }
    let mut world = speculating_world(steps, clients, 32, true);
    for seat in 0..scripts.len() {
        let mut request =
            ServingRequest::generation(credential(), MODEL, vec![PromptTurn::of("user", "Witaj")]);
        if sampled.get(seat).copied().unwrap_or(false) {
            request = request
                .overriding(crate::config::ConfigKey::TemperatureMilli, 700)
                .with_seed(7);
        }
        world.seat(&request).expect("a request is seated");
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
    let counts = world.runtime.speculation_counts();
    let runs = world.steps.borrow().verify_pick_runs.clone();
    let none = world.steps.borrow().verify_none_picks;
    ((answers, passes), counts, runs, none)
}

/// **A verify walk over the picks of its rows accepts, corrects and commits what the walk over the rows does** (ADR-0063,
/// ABI 33 `verify_greedy`): scripted greedy seats whose drafts are accepted, rejected at a position and cut off by the end
/// of the sequence run at one seat and at several, with the executor answering a marked seat's verify runs with the
/// picks of their rows or not. The committed tokens, every verify pass's shape and the speculation tally are equal with
/// the picks on and off, and the picks really crossed.
///
/// **Mutation.** Compare a draft token with the pick's candidate count instead of its token, or take the bonus from the
/// first row's pick: a request commits another token or the tally differs.
#[test]
fn a_verify_walk_over_picks_commits_the_rows_tokens_and_leaves_the_tally_alone() {
    let eight = |length: usize| (0..8).map(|seat| script(seat, length)).collect::<Vec<_>>();
    let cases: [(Vec<Vec<u32>>, Vec<usize>); 3] = [
        (vec![script(0, 24), script(1, 24)], vec![usize::MAX; 2]),
        (
            eight(30),
            vec![usize::MAX, 4, 9, usize::MAX, 6, 12, usize::MAX, 3],
        ),
        (
            vec![script(0, 6), script(1, 22), script(2, 9), script(3, 30)],
            vec![usize::MAX; 4],
        ),
    ];
    for (scripts, wrong) in cases {
        let off = scripted_verify_picks(&scripts, &wrong, None, &[], false);
        let on = scripted_verify_picks(&scripts, &wrong, None, &[], true);
        assert!(off.2.is_empty(), "the rows road took picks");
        assert!(
            !on.2.is_empty(),
            "{} seats: no verify run took picks",
            scripts.len()
        );
        assert_eq!(
            on.0,
            off.0,
            "{} seats: tokens or pass shapes moved",
            scripts.len()
        );
        assert_eq!(
            on.1,
            off.1,
            "{} seats: the tally or the gate's counts moved",
            scripts.len()
        );
    }
}

/// **A pick of a row with no number in it is never accepted nor emitted, and the request ends as the row road ends it**:
/// seat zero's third row is nothing but `NaN`, so the walk over rows (`argmax` answers `None`) and the walk over picks
/// (`NONE_TOKEN`) stop there accepting and correcting nothing, and step 19 refuses the row the same way.
///
/// **Mutation.** Read `NONE_TOKEN` as a token: the walk compares it with a draft token or emits it, and the answers differ.
#[test]
fn a_nan_only_pick_is_never_accepted_nor_emitted() {
    let scripts = vec![script(0, 24), script(1, 24)];
    let wrong = vec![usize::MAX; 2];
    let off = scripted_verify_picks(&scripts, &wrong, Some((0, 7)), &[], false);
    let on = scripted_verify_picks(&scripts, &wrong, Some((0, 7)), &[], true);
    assert!(on.3 > 0, "no pick of a NaN-only row crossed");
    assert_eq!(on.0, off.0, "tokens or pass shapes moved");
    assert_eq!(on.1, off.1, "the tally moved");
    assert!(
        on.0.0.iter().all(
            |(_, tokens)| !tokens.contains(&tenta_request_runtime::sample::RowPick::NONE_TOKEN)
        ),
        "a NONE_TOKEN was emitted"
    );
}

/// **A row with no number behind accepted drafts leaves the seat where its request stands** (2026-12-27): on a device that
/// folds each step the request ends by that row's own refusal, wherever in a run the row lies, and never as a seat asked to
/// rewind; its neighbour's answer is whole.
///
/// **Mutation.** Keep the row on the seat: the next step stands one behind it and the device refuses it.
#[test]
fn a_row_with_no_number_behind_accepted_drafts_ends_its_request_by_its_own_name() {
    let mut behind_drafts = 0;
    // (a run may reach past its answer's end, so each script goes on behind it)
    let [spoilt, neighbour] = [0, 1].map(|seat| [script(seat, 24), script(seat, 24)].concat());
    for read in 1..16 {
        let steps = ScriptedSteps::new(Vec::new())
            .holding(vec![spoilt.clone(), neighbour.clone()])
            .not_rewinding()
            .folding()
            .verifying()
            .drafting_per_seat(vec![usize::MAX; 2])
            .pricing_rows(0.015)
            .pricing_rounds(0.47)
            .verify_picking()
            .nan_row_at(0, read);
        let mut world = speculating_world(steps, 2, 32, true);
        for _ in 0..2 {
            let turns = vec![PromptTurn::of("user", "Witaj")];
            let request = ServingRequest::generation(credential(), MODEL, turns);
            world.seat(&request).expect("a request is seated");
        }
        while world.advance().expect("a round") != Turn::Idle && world.serving.in_flight() > 0 {}
        let answers = world.serving.take_answers();
        let failures = world.serving.take_failures();
        let (seated, refused) = (world.serving.in_flight(), &failures);
        let folds = world.steps.borrow().fold_refusals.clone();
        assert_eq!(
            (answers.len(), refused.len()),
            (1, 1),
            "read {read}: {seated} still seated, {refused:?}, {folds:?}"
        );
        assert_eq!(
            answers[0].committed_tokens(),
            &neighbour[..24],
            "read {read}"
        );
        let named = format!("{:?}", failures[0].1);
        assert!(
            named.contains("OutputTransformAnswerRefused"),
            "read {read}: {named}"
        );
        let steps = world.steps.borrow();
        assert!(
            steps.fold_refusals.is_empty(),
            "read {read}: {:?}",
            steps.fold_refusals
        );
        behind_drafts += u32::from(
            steps
                .commits
                .iter()
                .any(|(slot, kept)| *slot == 0 && *kept > 1),
        );
    }
    assert!(behind_drafts > 0, "no such row lay behind accepted drafts");
}

/// **A mixed round: greedy and sampled seats in the same verify calls.** Seats one and three ask for a temperature, so their
/// requests carry no mark and their runs cross as rows while the greedy seats' cross as picks; the answers, the pass
/// shapes and the tally are the rows road's.
///
/// **Mutation.** Mark a sampled seat: its run is answered with picks, `select_pick_for_walk` refuses it and this fails.
#[test]
fn a_mixed_round_answers_greedy_runs_with_picks_and_sampled_runs_with_rows() {
    let scripts: Vec<Vec<u32>> = (0..4).map(|seat| script(seat, 30)).collect();
    let wrong = vec![usize::MAX, 5, usize::MAX, 8];
    let sampled = [false, true, false, true];
    let off = scripted_verify_picks(&scripts, &wrong, None, &sampled, false);
    let on = scripted_verify_picks(&scripts, &wrong, None, &sampled, true);
    assert!(!on.2.is_empty(), "no greedy run took picks");
    let mut slots = on.2.clone();
    slots.sort_unstable();
    slots.dedup();
    assert_eq!(slots, vec![0, 2], "only the greedy seats' runs took picks");
    assert_eq!(on.0, off.0, "tokens or pass shapes moved");
    assert_eq!(on.1, off.1, "the tally moved");
}

/// **A request alone in its round with prompts waiting drafts only where its tokens pay their
/// delay** (TF-P02-104, 2026-11-14: the round gate's rule where the gate has no price at one seat).
/// At 90 % acceptance, a drafter pass of 0.3 plain steps and 0.01 a row, eight drafts commit 6.13
/// tokens in 1.38 plain steps: alone they draft; with ten prompts waiting they still serve
/// (6.13 + 10) / 1.38 = 11.69 against 11; with twenty, 18.9 against 21, a plain step. Beside other
/// requests the gate decides and the request's own price ignores the waiting prompts.
///
/// **Mutation.** Leave the waiting prompts out: twenty waiting draft eight and this fails.
#[test]
fn a_lone_request_with_prompts_waiting_drafts_only_where_its_tokens_pay_their_delay() {
    let often = Some((9.0, 1.0));
    assert_eq!(
        adaptive_draft_length(8, often, Some(0.01), 0.3, (1, 0), false),
        8
    );
    assert_eq!(
        adaptive_draft_length(8, often, Some(0.01), 0.3, (1, 10), false),
        8
    );
    assert_eq!(
        adaptive_draft_length(8, often, Some(0.01), 0.3, (1, 20), false),
        0
    );
    assert_eq!(
        adaptive_draft_length(8, often, Some(0.01), 0.3, (8, 20), false),
        adaptive_draft_length(8, often, Some(0.01), 0.3, (8, 0), false),
        "beside others the waiting prompts are the gate's"
    );
}

/// What one run under a drafter's break-even answers: the run, the speculation tally, every `stop_drafting` (`false`)
/// and `resume_drafting` (`true`) the executor was told, and the seats in the order they were opened.
struct BreakEvenRun {
    run: Run,
    counts: Option<crate::execute::SpeculationCounts>,
    told: Vec<(u32, bool)>,
    opened: Vec<u32>,
}

/// `scripts.len()` greedy requests over a verifying executor whose drafts go wrong at their `wrong`-th token, at the
/// TF-P02-122 row price, with the drafter's break-even at `points` (none for `None`): the first `early` requests are
/// seated and run until the runtime has measured `accepted` accepted tokens, then the others join; run to the end.
fn breaking_even(
    scripts: &[Vec<u32>],
    (points, wrong): (Option<&'static [(usize, f64)]>, usize),
    (early, accepted): (usize, u64),
    speculating: bool,
) -> BreakEvenRun {
    breaking_even_opening(scripts, (points, wrong), (early, accepted), speculating, 0)
}

/// [`breaking_even`] with an opening of `opening` generated tokens ([`speculating_world_opening`]).
fn breaking_even_opening(
    scripts: &[Vec<u32>],
    (points, wrong): (Option<&'static [(usize, f64)]>, usize),
    (early, accepted): (usize, u64),
    speculating: bool,
    opening: u64,
) -> BreakEvenRun {
    let clients = u32::try_from(scripts.len()).expect("clients");
    let mut steps = ScriptedSteps::new(Vec::new())
        .holding(scripts.to_vec())
        .not_rewinding()
        .verifying()
        .drafting_per_seat(vec![wrong; scripts.len()])
        .pricing_rows(ROW_COST)
        .pricing_rounds(0.2)
        .cutting_rounds(1);
    if let Some(points) = points {
        steps = steps.breaking_even(points);
    }
    let mut world = speculating_world_opening(steps, clients, 32, speculating, opening);
    let request =
        || ServingRequest::generation(credential(), MODEL, vec![PromptTurn::of("user", "Witaj")]);
    for _ in 0..early {
        world.seat(&request()).expect("a request is seated");
    }
    if early < scripts.len() {
        while world
            .runtime
            .speculation_counts()
            .is_some_and(|counts| counts.accepted < accepted)
        {
            let turn = world.advance().expect("a round");
            assert_ne!(
                turn,
                Turn::Idle,
                "the early requests ended before they measured"
            );
        }
        for _ in early..scripts.len() {
            world.seat(&request()).expect("a request is seated");
        }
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
    let steps = world.steps.borrow();
    let passes = steps
        .verify_passes
        .iter()
        .map(|pass| {
            pass.iter()
                .map(|(slot, _, tokens)| (*slot, tokens.len()))
                .collect()
        })
        .collect();
    BreakEvenRun {
        run: (answers, passes),
        counts: world.runtime.speculation_counts(),
        told: steps.drafting_told.clone(),
        opened: steps.opened.iter().map(|(slot, _)| *slot).collect(),
    }
}

/// Whether `slot` drafted in a verify pass of `passes`.
fn drafted_in(passes: &[Vec<(u32, usize)>], slot: u32) -> bool {
    passes
        .iter()
        .any(|pass| pass.iter().any(|&(at, length)| at == slot && length > 1))
}

/// **Past the drafter's break-even a seat that has not drafted starts undrafted** (2026-12-10, vLLM 0.34's batch-size
/// schedule): eight requests at once over a drafter that breaks even at four seats, every draft of theirs accepted had
/// it been made. Nothing is measured, so no seat drafts: no verify pass of more than four runs carries a draft, the
/// executor is told each seat drafts nothing (so their rounds ride the chain), the tally counts eight seats held, and
/// every answer is speculation off's.
///
/// **Mutation.** Take the rule out (`hold_past_break_even` holding nothing): the first round drafts every seat's share
/// at the unmeasured rate of one, and this fails.
#[test]
fn past_the_break_even_a_seat_that_has_not_drafted_starts_undrafted() {
    let scripts: Vec<Vec<u32>> = (0..8).map(|seat| script(seat, 40)).collect();
    let plain = breaking_even(&scripts, (Some(&[(4, 0.5)]), 99), (8, 0), false);
    let held = breaking_even(&scripts, (Some(&[(4, 0.5)]), 99), (8, 0), true);
    assert_eq!(held.run.0.len(), 8);
    assert_eq!(held.run.0, plain.run.0, "speculation changed an answer");
    let wide_drafts = held
        .run
        .1
        .iter()
        .filter(|pass| pass.len() > 4 && pass.iter().any(|&(_, length)| length > 1))
        .count();
    assert_eq!(
        wide_drafts, 0,
        "a seat drafted past the break-even: {:?}",
        held.run.1
    );
    let mut stopped: Vec<u32> = held
        .told
        .iter()
        .filter(|(_, resumed)| !resumed)
        .map(|(slot, _)| *slot)
        .collect();
    stopped.sort_unstable();
    assert_eq!(stopped, (0..8).collect::<Vec<u32>>(), "{:?}", held.told);
    assert_eq!(held.counts.map(|counts| counts.gate_undrafted), Some(8));
}

/// **A seat held past the break-even drafts once the measured acceptance pays, and once the load falls to the break-even;
/// a seat that drafted is the gate's as before.** Two requests run alone (at the break-even of two seats) until their
/// drafts are measured (three tokens of four accepted), then two more join, four seats past it:
/// - where the row asks an acceptance the measured one meets (`(2, 0.5)`), the newcomers draft beside the others and
///   are never held;
/// - where it asks one never met (`(2, 1.5)`), the measured pool is under the row's tie at their seating, so the
///   newcomers are let go there (2026-12-17, `SpeculationTally::lets_go_at_seating`: opened as requests that do not
///   speculate, nothing told to stop or resume) and never draft, while the first two draft on.
///
/// Every answer is speculation off's.
///
/// **Mutations.** Hold a seat whatever the measured acceptance (`pays` false past the break-even): the newcomers never
/// draft under the first row. Hold seats that drafted: the first two stop drafting under the second row. Take the
/// seating's rule out: the newcomers are held and draft once the first two end.
#[test]
fn a_seat_past_the_break_even_drafts_once_the_measured_acceptance_pays() {
    let scripts: Vec<Vec<u32>> = (0..4)
        .map(|seat| script(seat, if seat < 2 { 32 } else { 40 }))
        .collect();
    let plain = breaking_even(&scripts, (None, 3), (4, 0), false);
    for (points, pays) in [(&[(2_usize, 0.5_f64)][..], true), (&[(2, 1.5)][..], false)] {
        let run = breaking_even(&scripts, (Some(points), 3), (2, 6), true);
        assert_eq!(
            run.run.0, plain.run.0,
            "speculation changed an answer ({points:?})"
        );
        let (early, late) = run.opened.split_at(2);
        let passes = &run.run.1;
        if !pays {
            for slot in late {
                assert!(
                    !drafted_in(passes, *slot),
                    "newcomer {slot} drafted after its seating's let-go: {passes:?}"
                );
            }
            for slot in early {
                assert!(
                    drafted_in(passes, *slot),
                    "seat {slot} never drafted: {passes:?}"
                );
            }
            assert!(run.told.is_empty(), "{:?}", run.told);
            assert_eq!(run.counts.map(|counts| counts.gate_let_go), Some(2));
            continue;
        }
        // the passes after the newcomers joined, while the first two were live
        let joined = passes
            .iter()
            .position(|pass| {
                late.iter()
                    .any(|slot| pass.iter().any(|&(at, _)| at == *slot))
            })
            .expect("the newcomers verified");
        let beside: Vec<_> = passes[joined..]
            .iter()
            .take_while(|pass| {
                early
                    .iter()
                    .any(|slot| pass.iter().any(|&(at, _)| at == *slot))
            })
            .cloned()
            .collect();
        let after: Vec<_> = passes[joined + beside.len()..].to_vec();
        for slot in late {
            assert_eq!(
                drafted_in(&beside, *slot),
                pays,
                "newcomer {slot} beside the first two ({points:?}): {passes:?}"
            );
            assert!(
                drafted_in(&after, *slot),
                "newcomer {slot} never drafted after the first two ({points:?}): {passes:?}"
            );
        }
        for slot in early {
            assert!(
                drafted_in(&beside, *slot),
                "seat {slot}, measured, stopped drafting ({points:?}): {passes:?}"
            );
        }
        let told_late = |resumed: bool| {
            late.iter()
                .filter(|slot| run.told.contains(&(**slot, resumed)))
                .count()
        };
        if pays {
            assert!(run.told.is_empty(), "{:?}", run.told);
        } else {
            assert_eq!(
                (told_late(false), told_late(true)),
                (2, 2),
                "{:?}",
                run.told
            );
            assert!(
                early
                    .iter()
                    .all(|slot| !run.told.iter().any(|(at, _)| at == slot))
            );
        }
    }
}

/// **With the opening on, the steady pool alone lets the newcomers past the break-even draft** (the review of ae7acd1cb,
/// its Medium: the gate's worlds set no opening): two requests run alone with an opening of eight tokens until their
/// steady rounds are measured (three tokens of four accepted), then two more join, four seats past a row of `(2, 0.5)`.
/// The first two's verifies in their opening feed the openings' pool and the ones past it the steady pool, which pays:
/// the newcomers draft beside the first two, nothing is let go and the executor is told nothing; every answer is
/// speculation off's.
///
/// **Mutations.** Never mark a seat steady (`note_position` answering its opening): the steady pool is never measured,
/// so the newcomers are held. Feed every verify to the openings' pool: the same.
#[test]
fn with_the_opening_on_the_steady_pool_lets_the_newcomers_draft() {
    let scripts: Vec<Vec<u32>> = (0..4)
        .map(|seat| script(seat, if seat < 2 { 32 } else { 40 }))
        .collect();
    let plain = breaking_even(&scripts, (None, 3), (4, 0), false);
    let run = breaking_even_opening(&scripts, (Some(&[(2, 0.5)]), 3), (2, 30), true, 8);
    assert_eq!(run.run.0, plain.run.0, "speculation changed an answer");
    let (early, late) = run.opened.split_at(2);
    let passes = &run.run.1;
    let joined = passes
        .iter()
        .position(|pass| {
            late.iter()
                .any(|slot| pass.iter().any(|&(at, _)| at == *slot))
        })
        .expect("the newcomers verified");
    let beside: Vec<_> = passes[joined..]
        .iter()
        .take_while(|pass| {
            early
                .iter()
                .any(|slot| pass.iter().any(|&(at, _)| at == *slot))
        })
        .cloned()
        .collect();
    for slot in late {
        assert!(
            drafted_in(&beside, *slot),
            "newcomer {slot} held beside a steady pool that pays: {passes:?}"
        );
    }
    assert!(run.told.is_empty(), "{:?}", run.told);
    assert_eq!(run.counts.map(|counts| counts.gate_let_go), Some(0));
}

/// **At or below the drafter's break-even the gate drafts as it always did**: four requests over a drafter that breaks
/// even at four seats run the same verify passes and answers as with no row at all, they do draft, and the executor is
/// told nothing.
///
/// **Mutation.** Hold seats at the break-even (`live <= first` answering a need in `acceptance_beside`): no seat drafts
/// and this fails.
#[test]
fn at_the_break_even_the_gate_drafts_as_before() {
    let scripts: Vec<Vec<u32>> = (0..4).map(|seat| script(seat, 40)).collect();
    let before = breaking_even(&scripts, (None, 99), (4, 0), true);
    let row = breaking_even(&scripts, (Some(&[(4, 0.5), (8, 0.9)]), 99), (4, 0), true);
    assert_eq!(row.run, before.run);
    assert!(
        (0..4).all(|slot| drafted_in(&row.run.1, slot)),
        "{:?}",
        row.run.1
    );
    assert!(row.told.is_empty(), "{:?}", row.told);
    assert_eq!(row.counts.map(|counts| counts.gate_undrafted), Some(0));
}

/// **A load that falls to half is probed again at the next round of several seats, even where the round before it had
/// no decode seat and no break-even row is set**: four requests finish, the load falls, and the gate is asked about a round
/// of no seat (a new request still awaits its first token); the executor is then asked for the coordinated probe.
///
/// **Mutation.** Clear the pending probe on `seats.iter().all(..)` alone (an empty round and no row hold everything):
/// the probe is lost and this fails.
#[test]
fn a_fallen_load_is_probed_after_a_round_of_no_decode_seat() {
    use crate::ports::FlowRuntime;
    let scripts: Vec<Vec<u32>> = (0..5).map(|seat| script(seat, 8)).collect();
    let steps = ScriptedSteps::new(Vec::new())
        .holding(scripts)
        .not_rewinding()
        .verifying()
        .drafting_per_seat(vec![99; 5])
        .pricing_rows(ROW_COST)
        .pricing_rounds(0.2)
        .cutting_rounds(1);
    let mut world = speculating_world(steps, 5, 32, true);
    let request =
        || ServingRequest::generation(credential(), MODEL, vec![PromptTurn::of("user", "Witaj")]);
    for _ in 0..4 {
        world.seat(&request()).expect("a request is seated");
    }
    loop {
        let turn = world.advance().expect("a round");
        if turn == Turn::Idle || world.serving.in_flight() == 0 {
            break;
        }
    }
    world.serving.take_answers();
    world.runtime.ask_a_probe_for_test();
    world.runtime.gate_round(Some(&[]));
    assert_eq!(world.steps.borrow().reprobes, 1, "the probe was lost");
}

/// **The gate says when a prompt's pieces hold the round its probe is due in** ([`ModelStepExecutor::note_probe_held`]): with a
/// cut prompt waiting once a round, with none never.
///
/// **Mutation.** The word left out, or said of a round that may draft.
#[test]
fn a_probe_due_beside_a_cut_prompt_is_said_to_be_held() {
    use crate::ports::FlowRuntime;
    let steps = ScriptedSteps::new(Vec::new())
        .holding((0..2).map(|seat| script(seat, 40)).collect())
        .not_rewinding()
        .verifying()
        .drafting_per_seat(vec![99; 2])
        .pricing_rows(ROW_COST)
        .pricing_rounds(0.2)
        .cutting_rounds(1);
    let mut world = speculating_world(steps, 2, 32, true);
    for _ in 0..2 {
        let turn = vec![PromptTurn::of("user", "Witaj")];
        let request = ServingRequest::generation(credential(), MODEL, turn);
        world.seat(&request).expect("a request is seated");
    }
    while world.steps.borrow().opened.len() < 2 {
        assert_ne!(world.advance().expect("a round"), Turn::Idle);
    }
    world.steps.borrow_mut().probe_due = true;
    let seats: Vec<_> = (0..2)
        .map(tenta_executor::slot::RequestSlotId::new)
        .collect();
    for (waits, held) in [(false, 0), (true, 1), (false, 1), (true, 2)] {
        world.runtime.note_cut_prompt_waits(waits);
        world.runtime.gate_round(Some(&seats));
        assert_eq!(world.steps.borrow().probes_held.get(), held, "{waits}");
    }
}

/// **A fallen load's probe waits through the rounds the break-even holds undrafted and is asked at the first round with
/// a seat that drafts** (the review of cda89ea68, Medium 2): four requests past a break-even of two that is never met
/// are held undrafted; the load is marked fallen and the held rounds ask no probe; once the two short requests end (the
/// load at the break-even) the two left drafting again, and the probe is asked then, exactly once. The fall that marked
/// it had moved the load's reference down already, so nothing else would ask it.
///
/// **Mutation caught.** Clearing the pending probe on a held round: the probe is lost and this fails.
#[test]
fn a_fallen_loads_probe_waits_for_a_round_that_drafts() {
    use crate::ports::FlowRuntime;
    let scripts: Vec<Vec<u32>> = (0..4)
        .map(|seat| script(seat, if seat < 2 { 8 } else { 40 }))
        .collect();
    let steps = ScriptedSteps::new(Vec::new())
        .holding(scripts)
        .not_rewinding()
        .verifying()
        .drafting_per_seat(vec![99; 4])
        .pricing_rows(ROW_COST)
        .pricing_rounds(0.2)
        .cutting_rounds(1)
        .breaking_even(&[(2, 1.5)]);
    let mut world = speculating_world(steps, 4, 32, true);
    let request =
        || ServingRequest::generation(credential(), MODEL, vec![PromptTurn::of("user", "Witaj")]);
    for _ in 0..4 {
        world.seat(&request()).expect("a request is seated");
    }
    let held = |world: &ConcurrentWorld| {
        world
            .runtime
            .speculation_counts()
            .map_or(0, |counts| counts.gate_undrafted)
    };
    while held(&world) < 4 {
        assert_ne!(world.advance().expect("a round"), Turn::Idle);
    }
    world.runtime.ask_a_probe_for_test();
    let seats: Vec<tenta_executor::slot::RequestSlotId> = world
        .steps
        .borrow()
        .opened
        .iter()
        .map(|(slot, _)| tenta_executor::slot::RequestSlotId::new(*slot))
        .collect();
    world.runtime.gate_round(Some(&seats));
    assert_eq!(
        world.steps.borrow().reprobes,
        0,
        "a held round asked the probe"
    );
    loop {
        let turn = world.advance().expect("a round");
        if turn == Turn::Idle || world.serving.in_flight() == 0 {
            break;
        }
    }
    let told = world.steps.borrow().drafting_told.clone();
    assert!(
        told.iter().any(|(_, resumed)| *resumed),
        "no seat drafted again at the break-even: {told:?}"
    );
    assert_eq!(world.steps.borrow().reprobes, 1, "the probe was lost");
}

/// **A lone seat its acceptance holds probes at its break-even length** (2026-12-15, the coordinator's option (a)): a
/// verify round whose fixed price passes a plain step (1.1 of one) cannot pay with one draft, so a probe of one draft
/// never showed an answer whose opening accepted little paying later (the R9700 pair's 32K code answer: 123 against 126
/// t/s off, 157 before). A probe at the length its price would choose at the break-even acceptance, accepted whole,
/// lifts the request's acceptance past the break-even; a probe of one draft does not. Prose, whose drafts are all
/// rejected, still stops after its probes: a lone request held plain in a world priced so proposes its probes at the
/// break-even length and verifies no more than its opening and its two probes.
///
/// **Mutation caught:** a probe of one draft (`lone_probe_length` answering `limit.min(1)`): the probe passes carry two
/// rows and this fails.
#[test]
fn a_held_lone_seat_probes_at_its_break_even_length() {
    const FIXED: f64 = 1.1;
    let probe = lone_probe_length(15, Some(ROW_COST), FIXED, (1, 0));
    assert!(probe >= 2, "{probe}");
    // at the break-even acceptance the price drafts, just below it does not
    assert_eq!(lone_probe_length(15, None, FIXED, (1, 0)), 1);
    assert_eq!(lone_probe_length(0, Some(ROW_COST), FIXED, (1, 0)), 0);
    // no acceptance pays a draft at a fixed price of 100 plain steps: one draft, as before
    assert_eq!(lone_probe_length(15, Some(ROW_COST), 100.0, (1, 0)), 1);
    // an opening of two rounds whose drafts were rejected at their first token, as the executor tallies them
    let decay = |(successes, failures): (f64, f64), accepted: f64, failed: f64| {
        (successes * 0.9 + accepted, failures * 0.9 + failed)
    };
    let opening = decay(decay((0.0, 0.0), 0.0, 1.0), 0.0, 1.0);
    let held = |acceptance| {
        adaptive_draft_length(15, Some(acceptance), Some(ROW_COST), FIXED, (1, 0), false) == 0
    };
    assert!(held(opening));
    // one probe at the break-even length, accepted whole: the request drafts again
    assert!(
        !held(decay(opening, probe as f64, 0.0)),
        "the break-even probe did not lift it"
    );
    // a probe of one draft, accepted: still held plain
    assert!(held(decay(opening, 1.0, 0.0)));
    // prose on a world priced so: its probes propose the break-even length, and it verifies no more after them
    let steps = ScriptedSteps::new(Vec::new())
        .holding(vec![script(0, 160), script(1, 160)])
        .not_rewinding()
        .verifying()
        .drafting_per_seat(vec![0; 2])
        .pricing_rows(ROW_COST)
        .pricing_rounds(FIXED)
        .cutting_rounds(1);
    let mut world = speculating_world(steps, 2, 32, true);
    let request =
        ServingRequest::generation(credential(), MODEL, vec![PromptTurn::of("user", "Witaj")]);
    world.seat(&request).expect("a request is seated");
    loop {
        let turn = world.advance().expect("a round");
        if turn == Turn::Idle || world.serving.in_flight() == 0 {
            break;
        }
    }
    let passes: Vec<usize> = world
        .steps
        .borrow()
        .verify_passes
        .iter()
        .flatten()
        .map(|(_, _, tokens)| tokens.len())
        .collect();
    assert_eq!(
        passes.len(),
        3,
        "the opening and two probes, then plain: {passes:?}"
    );
    assert!(
        passes[1..].iter().all(|&rows| rows == probe + 1),
        "probes not at the break-even length {probe}: {passes:?}"
    );
}

/// **A lone request spends the round that is asked for on another draft length, and no other round and no token moves**
/// (`DraftPrice`, ADR-0062 amendment of 2026-12-24): one request or two at once, of whose drafts three hold,
/// with and without a price asked for behind the second verify. Alone the third verify is two rows narrower and the rounds
/// before it are the same; beside another request nothing is.
///
/// **Mutations caught.** The length changed whatever was asked; the lone rule asked beside another request.
#[test]
fn a_lone_request_drafts_another_length_where_a_price_is_asked_for() {
    let run = |clients: u32, asked: Option<usize>| {
        let mut steps = ScriptedSteps::new(Vec::new())
            .holding(vec![script(0, 160), script(1, 160)])
            .not_rewinding()
            .verifying()
            .drafting_per_seat(vec![3; 2])
            .pricing_rows(ROW_COST)
            .pricing_rounds(0.2)
            .cutting_rounds(1);
        if let Some(passes) = asked {
            steps = steps.asking_for_a_price(passes);
        }
        let mut world = speculating_world(steps, 2, 32, true);
        let request =
            ServingRequest::generation(credential(), MODEL, vec![PromptTurn::of("user", "Witaj")]);
        for _ in 0..clients {
            world.seat(&request).expect("a request is seated");
        }
        loop {
            let turn = world.advance().expect("a round");
            if turn == Turn::Idle || world.serving.in_flight() == 0 {
                break;
            }
        }
        let texts: Vec<Vec<u32>> = world
            .serving
            .take_answers()
            .iter()
            .map(|answer| answer.committed_tokens().to_vec())
            .collect();
        let rows: Vec<Vec<usize>> = world
            .steps
            .borrow()
            .verify_passes
            .iter()
            .map(|pass| pass.iter().map(|(_, _, tokens)| tokens.len()).collect())
            .collect();
        (texts, rows)
    };
    let (texts, rows) = run(1, None);
    let (asked_texts, asked_rows) = run(1, Some(2));
    assert_eq!(texts, asked_texts);
    assert!(rows.len() > 3 && rows[2][0] > 3, "{rows:?}");
    assert_eq!(rows[..2], asked_rows[..2]);
    assert_eq!(rows[2][0], asked_rows[2][0] + 2, "{rows:?} {asked_rows:?}");
    assert_eq!(run(2, None), run(2, Some(2)));
}

/// **A lone request whose rounds have a price for every depth drafts five tokens, everybody else three** (ADR-0062 amendment
/// of 2026-12-25): every draft holds, and a verify of a seat holds six rows. The prices stand behind the second verify, so the
/// first two rounds are as short as everywhere. No text changes.
///
/// **Mutations caught.** Five drafts beside another request, or before a price is known: both cost more than they give.
#[test]
fn a_lone_request_drafts_five_tokens_only_at_a_price_for_every_depth() {
    let run = |clients: u32, rounds: Option<[f64; 5]>| {
        let steps = ScriptedSteps::new(Vec::new())
            .holding(vec![script(0, 160), script(1, 160)])
            .not_rewinding()
            .verifying()
            .drafting_per_seat(vec![7; 2])
            .pricing_rows(ROW_COST)
            .pricing_rounds(0.2)
            .cutting_rounds(1)
            .pricing_depths(6, rounds);
        let mut world = speculating_world(steps, 2, 32, true);
        let request =
            ServingRequest::generation(credential(), MODEL, vec![PromptTurn::of("user", "Witaj")]);
        for _ in 0..clients {
            world.seat(&request).expect("a request is seated");
        }
        loop {
            let turn = world.advance().expect("a round");
            if turn == Turn::Idle || world.serving.in_flight() == 0 {
                break;
            }
        }
        let texts: Vec<Vec<u32>> = world
            .serving
            .take_answers()
            .iter()
            .map(|answer| answer.committed_tokens().to_vec())
            .collect();
        let steps = world.steps.borrow();
        let rows = steps.verify_passes.iter();
        let rows = rows.map(|pass| pass.iter().map(|(_, _, tokens)| tokens.len()).max());
        (
            texts,
            rows.map(|most| most.unwrap_or(0)).collect::<Vec<_>>(),
        )
    };
    let priced = Some([1.4, 1.6, 1.8, 2.0, 2.2]);
    let (texts, rows) = run(1, priced);
    let (plain_texts, three) = run(1, None);
    assert_eq!(texts, plain_texts);
    assert!(rows[..2].iter().all(|&own| own <= 4), "{rows:?}");
    assert!(rows[2..].contains(&6), "{rows:?}");
    assert_eq!(three.iter().max(), Some(&4), "{three:?}");
    let (_, beside) = run(2, priced);
    assert_eq!(beside.iter().max(), Some(&4), "{beside:?}");
}

/// **A lone seat its acceptance holds plain stays on the chain between its probes** (2026-12-15): one request whose
/// every draft is rejected is held plain by its own price; the driver gathers each position's draft twice, and the
/// second gather answered from the kept choice had cleared the hold, so the next position took the seat off the chain
/// (`resume_drafting`) and the one after put it back: on one R9700 Qwen4-35B-A3B's prose rode the chain every other
/// token, 9.5 ms a token against 8.8. The seat is told to draft again only at its bounded probes.
///
/// **Mutation caught.** Clearing the hold whatever the kept choice (`draft_of`'s reset unconditional): the seat is told
/// to resume about once every two positions and this fails.
#[test]
fn a_lone_seat_held_by_its_acceptance_stays_chained_between_probes() {
    let run = |speculating: bool| {
        let steps = ScriptedSteps::new(Vec::new())
            .holding(vec![script(0, 160), script(1, 160)])
            .not_rewinding()
            .verifying()
            .drafting_per_seat(vec![0; 2])
            .pricing_rows(ROW_COST)
            .pricing_rounds(0.2)
            .cutting_rounds(1);
        let mut world = speculating_world(steps, 2, 32, speculating);
        let request =
            ServingRequest::generation(credential(), MODEL, vec![PromptTurn::of("user", "Witaj")]);
        world.seat(&request).expect("a request is seated");
        loop {
            let turn = world.advance().expect("a round");
            if turn == Turn::Idle || world.serving.in_flight() == 0 {
                break;
            }
        }
        let answers: Vec<Vec<u32>> = world
            .serving
            .take_answers()
            .iter()
            .map(|answer| answer.committed_tokens().to_vec())
            .collect();
        let told = world.steps.borrow().drafting_told.clone();
        (answers, told)
    };
    let (held, told) = run(true);
    let (plain, _) = run(false);
    assert_eq!(held, plain, "speculation changed the answer");
    let resumed = told.iter().filter(|(_, resumed)| *resumed).count();
    let chained = told.iter().filter(|(_, resumed)| !*resumed).count();
    assert!(chained > 0, "the held seat never rode the chain: {told:?}");
    assert!(
        resumed <= 4,
        "the held seat left the chain {resumed} times in 160 tokens: {told:?}"
    );
}

/// A script of `length` tokens in which no three tokens in a row come twice, so whatever a two-token match copies is wrong
/// from its first token.
fn never_repeating(length: usize) -> Vec<u32> {
    let mut seen = std::collections::HashSet::new();
    let mut tokens = vec![0_u32, 0];
    while tokens.len() < length {
        let last = [tokens[tokens.len() - 2], tokens[tokens.len() - 1]];
        let next = (0..SCRIPT_END_OF_SEQUENCE)
            .rev()
            .find(|&token| seen.insert([last[0], last[1], token]))
            .expect("a token that did not follow these two");
        tokens.push(next);
    }
    tokens.push(SCRIPT_END_OF_SEQUENCE);
    tokens
}

/// A script that repeats every twenty tokens, no eight of them twice within a period.
fn repeating(length: usize) -> Vec<u32> {
    let period = [
        4_u32, 2, 5, 2, 5, 5, 5, 4, 0, 3, 1, 5, 0, 1, 0, 2, 3, 1, 3, 4,
    ];
    let mut tokens: Vec<u32> = period.iter().copied().cycle().take(length).collect();
    tokens.push(SCRIPT_END_OF_SEQUENCE);
    tokens
}

/// Two seats of these scripts over a drafter whose every draft is wrong at its first token, a verify priced at 2.1 plain
/// steps, so that a lone request's drafter spends its last probe within the first tokens.
fn lost_drafter(scripts: [Vec<u32>; 2]) -> ScriptedSteps {
    ScriptedSteps::new(Vec::new())
        .holding(scripts.to_vec())
        .verifying()
        .drafting_per_seat(vec![0; 2])
        .pricing_rows(ROW_COST)
        .pricing_rounds(1.1)
        .cutting_rounds(1)
}

/// Runs a world to its end: the texts by seat, and what its speculation counted.
fn run_out(world: &mut ConcurrentWorld) -> (Vec<Vec<u32>>, crate::execute::SpeculationCounts) {
    let mut texts = Vec::new();
    loop {
        let turn = world.advance().expect("a round");
        for answer in world.serving.take_answers() {
            texts.push((answer.slot().get(), answer.committed_tokens().to_vec()));
        }
        if turn == Turn::Idle || world.serving.in_flight() == 0 {
            break;
        }
    }
    let failures: Vec<_> = world.serving.take_failures();
    assert!(failures.is_empty(), "{failures:?}");
    texts.sort();
    let counts = world.runtime.speculation_counts().unwrap_or_default();
    (texts.into_iter().map(|(_, text)| text).collect(), counts)
}

fn a_request() -> ServingRequest {
    ServingRequest::generation(credential(), MODEL, vec![PromptTurn::of("user", "Witaj")])
}

/// **A request whose drafter's drafts lost copies what its text repeats** (ADR-0062 amendment of 2026-12-25 on a copy before a
/// head), whether its seat rewinds or not: every draft of the drafter is wrong at its first token, and a verify costs 2.1 plain
/// steps, so its last probe is spent within the first tokens. A text that repeats nothing copies nothing. No text changes.
///
/// **Mutation caught.** A hold of the drafter's drafts that holds the copies too: nothing is copied behind the first tokens.
#[test]
fn a_lone_request_whose_drafter_lost_copies_from_its_text() {
    for rewinding in [true, false] {
        let run = |script: Vec<u32>, speculating: bool| {
            let mut steps = lost_drafter([script.clone(), script]);
            if !rewinding {
                steps = steps.not_rewinding();
            }
            let mut world = speculating_world(steps, 2, 160, speculating);
            world.seat(&a_request()).expect("a request is seated");
            let (texts, counts) = run_out(&mut world);
            let word = (1..64).find_map(|request| {
                let request = tenta_core_types::RequestId::new(request).ok()?;
                Some(world.runtime.take_request_speculation(request)?.undrafted())
            });
            (texts, counts, word.unwrap_or_default())
        };
        let (plain, ..) = run(repeating(160), false);
        let (texts, counts, _) = run(repeating(160), true);
        assert_eq!(texts, plain);
        assert!(counts.lookup_accepted > 100, "{counts:?}");
        assert!(counts.lookup_steps < 20, "{counts:?}");
        let (plain, ..) = run(never_repeating(160), false);
        let (texts, counts, word) = run(never_repeating(160), true);
        assert_eq!(texts, plain);
        assert_eq!(counts.lookup_steps, 0, "{counts:?}");
        // (the request's line in the serve log says why it stepped without a draft)
        let held = word
            .strip_prefix("held:")
            .or_else(|| word.strip_prefix("let-go:"));
        assert!(
            held.is_some_and(|count| count.parse::<u64>().is_ok_and(|count| count > 100)),
            "{word}"
        );
    }
}

/// **What its drafter keeps moves a request's copies and never its text** (2026-12-26): a text that repeats, over drafters that keep
/// none to four of a draft's tokens, for one request and for two beside each other.
///
/// **Mutation caught.** A copy's tokens committed unverified.
#[test]
fn a_copy_against_any_drafter_leaves_the_text() {
    for seats in 1..=2 {
        let run = |kept: usize, speculating: bool| {
            // (a run of drafts reaches past the end)
            let script = |length| [repeating(length), vec![0; 40]].concat();
            let steps = lost_drafter([script(160), script(130)])
                .drafting_per_seat(vec![kept; 2])
                .pricing_rounds(0.4)
                .cutting_rounds(4);
            let mut world = speculating_world(steps, 2, 160, speculating);
            for _ in 0..seats {
                world.seat(&a_request()).expect("a request is seated");
            }
            run_out(&mut world)
        };
        let (plain, _) = run(0, false);
        assert_eq!(plain.len(), seats);
        for kept in 0..=4 {
            let (texts, counts) = run(kept, true);
            assert_eq!(texts, plain, "{kept} kept: {counts:?}");
            assert!(counts.lookup_accepted > 0, "{kept} kept: {counts:?}");
        }
    }
}

/// **A lone seat leaves its chain only for a copy that pays for the step the chain ran ahead.** At a plain step of 10 ms and a
/// round of copies of 12, two tokens that hold six times in ten are copied off the chain and not on it, a long run on it too,
/// and a price of 40 ms is what stood against the long run, never against the two tokens.
///
/// **Mutations caught.** The step left out of the price; the token the chain writes counted as copied; every likely copy taken
/// for one the price stood against.
#[test]
fn a_copy_pays_for_the_step_the_chain_ran_ahead() {
    let slot = tenta_executor::slot::RequestSlotId::new(0);
    let ask = |chained: bool, seconds: f64, holds: &[f64]| {
        let mut steps = ScriptedSteps::new(Vec::new()).timing_lone_rounds(0.01, seconds);
        steps.copies_said.push((0, 1, 1));
        if chained {
            steps.rewinds = false;
            steps.held_picks.push((0, 7, 9));
        }
        let executor: crate::execute::SharedExecutor =
            std::rc::Rc::new(std::cell::RefCell::new(steps));
        let offer = crate::execute::CopyOffer {
            position: 9,
            holds: holds.to_vec(),
            untried: false,
            drafts_kept: None,
        };
        let offers = std::collections::HashMap::from([(slot, offer)]);
        let tally = crate::execute::SpeculationTally::default();
        crate::execute::copy_lengths(&executor, &tally, &[slot], None, &offers)
    };
    let (short, long) = ([0.6, 0.36], [0.9, 0.85, 0.8, 0.75, 0.7]);
    assert_eq!(ask(false, 0.012, &short).0, [2]);
    assert_eq!(ask(true, 0.012, &short), (vec![0], false));
    assert_eq!(ask(true, 0.012, &long).0, [4]);
    assert_eq!(ask(true, 0.04, &long), (vec![0], true));
    assert_eq!(ask(true, 0.04, &short), (vec![0], false));
}

/// **Several seats leave their plain steps only for copies that pay for the turn** (2026-12-26): eight seats at a plain step of
/// 17 ms and a round of copies of 25. One likely token a seat is copied where the turn costs nothing and not where it costs
/// 17 ms, five are copied there too, and a price of 80 ms is what stood against the five, never against the one.
///
/// **Mutations caught.** The turn left out of the price; every likely copy taken for one the price stood against.
#[test]
fn copies_of_several_seats_pay_for_the_turn_from_plain_steps() {
    let seats: Vec<_> = (0..8)
        .map(tenta_executor::slot::RequestSlotId::new)
        .collect();
    let ask = |turn: f64, seconds: f64, holds: &[f64]| {
        let mut steps = ScriptedSteps::new(Vec::new())
            .timing_lone_rounds(0.017, seconds)
            .turning_to_copies(turn);
        steps.copies_said.push((0, 1, 1));
        let executor: crate::execute::SharedExecutor =
            std::rc::Rc::new(std::cell::RefCell::new(steps));
        let offer = |slot| {
            let offer = crate::execute::CopyOffer {
                position: 9,
                holds: holds.to_vec(),
                untried: false,
                drafts_kept: None,
            };
            (slot, offer)
        };
        let offers = seats.iter().copied().map(offer).collect();
        let tally = crate::execute::SpeculationTally::default();
        let (lengths, stood) =
            crate::execute::copy_lengths(&executor, &tally, &seats, Some(&[]), &offers);
        (lengths.iter().sum::<usize>(), stood)
    };
    let (short, long) = ([0.7], [0.95, 0.9, 0.85, 0.8, 0.75]);
    assert_eq!(ask(0.0, 0.025, &short).0, 8);
    assert_eq!(ask(0.017, 0.025, &short), (0, false));
    assert_eq!(ask(0.017, 0.025, &long).0, 40);
    assert_eq!(ask(0.017, 0.08, &long), (0, true));
}

/// **A copy nothing but its length speaks for is worth half beside others** (2026-12-26, Qwen4-35B-A3B asked about a text on one
/// R9700: eight seats paid for copies that kept 28 % of their tokens). One seat's seven tokens are copied beside seven plain
/// steps once a match held in its text, not before; where all eight hold one they are copied at once, and so by a seat alone.
///
/// **Mutations caught.** The first match trusted beside others; the doubt put on a seat alone; a copy never tried never made.
#[test]
fn an_untried_copy_is_worth_half_beside_others() {
    let ask = |seats: u32, copying: usize, untried: bool| {
        let seats: Vec<_> = (0..seats)
            .map(tenta_executor::slot::RequestSlotId::new)
            .collect();
        let mut steps = ScriptedSteps::new(Vec::new()).timing_lone_rounds(0.017, 0.02);
        steps.copies_said.push((0, 1, 1));
        let executor: crate::execute::SharedExecutor =
            std::rc::Rc::new(std::cell::RefCell::new(steps));
        let offer = |slot| {
            let offer = crate::execute::CopyOffer {
                position: 9,
                holds: (1..=7).map(|tokens| 0.9_f64.powi(tokens)).collect(),
                untried,
                drafts_kept: None,
            };
            (slot, offer)
        };
        let offers = seats.iter().copied().take(copying).map(offer).collect();
        let tally = crate::execute::SpeculationTally::default();
        let gate = Some(&[][..]);
        let (lengths, _) = crate::execute::copy_lengths(&executor, &tally, &seats, gate, &offers);
        lengths.iter().sum::<usize>()
    };
    assert_eq!(ask(8, 1, false), 7);
    assert_eq!(ask(8, 1, true), 0);
    assert_eq!(ask(8, 8, true), 56);
    assert_eq!(ask(1, 1, true), 7);
}

/// **In a round of drafts a copy beats what its seat's drafter would keep and most of what it would lose** (2026-12-26, NemoChonk Nano,
/// eight clients on one M5 Max: the head keeps 75 of 100 drafts, copies let through on a slightly better guess took that to 70 and
/// the burst was 1.7 % slower). Three tokens kept eight times in ten do not take the place of three drafts kept three times in
/// four, three that hold 97 times in 100 do.
///
/// **Mutation caught.** The lost drafts left out.
#[test]
fn a_copy_beside_drafts_beats_most_of_what_they_lose() {
    let seats: Vec<_> = (0..2)
        .map(tenta_executor::slot::RequestSlotId::new)
        .collect();
    let ask = |held: f64| {
        let mut steps = ScriptedSteps::new(Vec::new()).timing_lone_rounds(0.017, 0.02);
        steps.copies_said.push((0, 1, 1));
        let executor: crate::execute::SharedExecutor =
            std::rc::Rc::new(std::cell::RefCell::new(steps));
        let offer = |slot| {
            let offer = crate::execute::CopyOffer {
                position: 9,
                holds: (1..=3).map(|tokens| held.powi(tokens)).collect(),
                untried: false,
                drafts_kept: None,
            };
            (slot, offer)
        };
        let offers = seats.iter().copied().map(offer).collect();
        let tally = crate::execute::SpeculationTally::default();
        for slot in &seats {
            tally.may_draft(*slot);
            tally.drafter_kept(*slot, 300.0, 100.0);
        }
        let gate: Vec<_> = seats.iter().map(|slot| (*slot, 3)).collect();
        crate::execute::copy_lengths(&executor, &tally, &seats, Some(&gate), &offers).0
    };
    assert_eq!(ask(0.8), [0, 0]);
    assert_eq!(ask(0.97), [3, 3]);
}

/// **Copies stay in the pass that a round's drafts fill, unless a further one pays as a whole** (2026-12-27, NemoChonk Nano, sixteen
/// requests on one GB10): a pass holds 32 rows, so many as sixteen requests with a draft each. One takes 103 ms, two 144 with
/// four rows in the second and 1.3 more for each further one. The copies of two requests are no reason for a second pass, those
/// of all sixteen are, and where a call is one pass the copies take its rows as before.
///
/// **Mutations caught.** The room counted in the rows of a call; no further pass ever opened; one opened whatever it takes.
#[test]
fn copies_stay_in_the_pass_that_the_drafts_fill() {
    use crate::execute::VerifyRoundPrice;
    let seats: Vec<_> = (0..16)
        .map(tenta_executor::slot::RequestSlotId::new)
        .collect();
    let rows = |copying: usize, pass_rows: usize| {
        let price = |calls, extra_rows, seconds, slope| VerifyRoundPrice {
            calls,
            extra_rows,
            seconds,
            slope: Some(slope),
        };
        let mut steps = ScriptedSteps::new(Vec::new())
            .timing_lone_rounds(0.06, 0.103)
            .pricing_whole_rounds(vec![(
                16,
                crate::execute::RoundPrices {
                    plain: 0.06,
                    verify: vec![price(1, 16.0, 0.103, 0.0005), price(2, 20.0, 0.144, 0.0013)],
                    pass_rows,
                },
            )]);
        steps.verifies = true;
        steps.copies_said.push((0, 1, 1));
        let executor: crate::execute::SharedExecutor =
            std::rc::Rc::new(std::cell::RefCell::new(steps));
        let offer = |slot| {
            let offer = crate::execute::CopyOffer {
                position: 9,
                holds: (1..=3).map(|tokens| 0.98_f64.powi(tokens)).collect(),
                untried: false,
                drafts_kept: None,
            };
            (slot, offer)
        };
        let offers = seats.iter().copied().take(copying).map(offer).collect();
        let tally = crate::execute::SpeculationTally::default();
        for slot in &seats {
            tally.may_draft(*slot);
            tally.drafter_kept(*slot, 70.0, 30.0);
        }
        tally.leave_room(if pass_rows == 0 { 32 } else { 0 });
        let gate: Vec<_> = seats.iter().map(|slot| (*slot, 1)).collect();
        let (lengths, _) =
            crate::execute::copy_lengths(&executor, &tally, &seats, Some(&gate), &offers);
        // (a request that copies nothing checks its one draft)
        16 + lengths.iter().map(|copied| (*copied).max(1)).sum::<usize>()
    };
    assert_eq!((rows(2, 32), rows(2, 0)), (32, 36));
    assert_eq!((rows(16, 32), rows(16, 0)), (64, 64));
}

/// **A round no gate decided is a round of copies where each seat that may draft holds one** (2026-12-26, Gemma 4 12B on one
/// R9700: one seat of seven might draft, and eight rounds of 81 ms followed each other beside a plain step of 17). At a price of
/// 80 ms nothing is copied and the price stood against it; at 25 every copy runs; a seat that may draft and holds no copy
/// verifies its draft anyway, and the others copy beside it.
///
/// **Mutations caught.** The copies of such a round weighed row by row, as beside drafts; a seat that steps plain weighed against
/// drafts it does not make.
#[test]
fn a_round_no_gate_decided_weighs_its_copies_whole() {
    let seats: Vec<_> = (0..7)
        .map(tenta_executor::slot::RequestSlotId::new)
        .collect();
    let ask = |seconds: f64, drafts_only: bool| {
        let mut steps = ScriptedSteps::new(Vec::new()).timing_lone_rounds(0.017, seconds);
        steps.copies_said.push((0, 1, 1));
        let executor: crate::execute::SharedExecutor =
            std::rc::Rc::new(std::cell::RefCell::new(steps));
        let offer = |slot| {
            let offer = crate::execute::CopyOffer {
                position: 9,
                holds: vec![0.99, 0.98, 0.97],
                untried: false,
                drafts_kept: None,
            };
            (slot, offer)
        };
        let copying = seats.iter().copied().skip(usize::from(drafts_only));
        let offers = copying.map(offer).collect();
        let tally = crate::execute::SpeculationTally::default();
        tally.may_draft(seats[0]);
        // (a seat that steps plain gives no draft up, however well its drafter did)
        for slot in &seats {
            tally.drafter_kept(*slot, 400.0, 0.0);
        }
        let (lengths, stood) =
            crate::execute::copy_lengths(&executor, &tally, &seats, None, &offers);
        (lengths.iter().sum::<usize>(), stood)
    };
    assert_eq!(ask(0.08, false), (0, true));
    assert_eq!(ask(0.025, false).0, 21);
    assert!(ask(0.08, true).0 > 0);
}

/// **A request copies beside others, with a drafter that never held**: eight requests, four whose texts repeat and four whose do
/// not. Only the four copy, and every text is the one of speculation off.
///
/// **Mutation caught.** The copies of a round left to a lone request: nothing is copied.
#[test]
fn requests_copy_beside_others_that_have_nothing_to_copy() {
    let scripts = |speculating: bool| {
        let texts: Vec<Vec<u32>> = (0..8)
            .map(|seat| {
                if seat < 4 {
                    repeating(96)
                } else {
                    script(seat, 96)
                }
            })
            .collect();
        let steps = ScriptedSteps::new(Vec::new())
            .holding(texts)
            .not_rewinding()
            .verifying()
            .drafting_per_seat(vec![0; 8])
            .pricing_rows(ROW_COST)
            .pricing_rounds(1.1)
            .cutting_rounds(1);
        let mut world = speculating_world(steps, 8, 96, speculating);
        for _ in 0..8 {
            world.seat(&a_request()).expect("a request is seated");
        }
        let (texts, counts) = run_out(&mut world);
        let copied: std::collections::BTreeSet<u32> = world
            .steps
            .borrow()
            .copies_said
            .iter()
            .map(|said| said.0)
            .collect();
        (texts, counts, copied)
    };
    let (plain, ..) = scripts(false);
    let (texts, counts, copied) = scripts(true);
    assert_eq!(texts, plain);
    assert_eq!(copied.into_iter().collect::<Vec<_>>(), [0, 1, 2, 3]);
    assert!(counts.lookup_accepted > 4 * 40, "{counts:?}");
}

/// **A seat promised undrafted costs the others neither their copies nor their chain** (two R9700s, 2026-12-26: NemoChonk Nano,
/// 14 seats, four refused offers a round, each cutting another seat's copy, and most rounds plain at the end): eight requests
/// whose texts repeat, four of them promised undrafted. Each such seat is refused a handful of times in its whole request, the
/// other four copy as if it were not there, on a backend that sizes lanes and on one that does not, and a lone such request is
/// asked as seldom. Every text is the one of speculation off.
///
/// **Mutations caught.** The refused seat's run left in the round and another cut for it; its drafts asked again the round
/// after; the refusal of a lone verify not noted.
#[test]
fn a_seat_promised_undrafted_leaves_the_others_their_copies() {
    let run = |seats: u32, undrafted: Vec<u32>, lanes: Option<usize>, speculating: bool| {
        let mut steps = ScriptedSteps::new(Vec::new())
            .holding(vec![repeating(400); 8])
            .not_rewinding()
            .verifying()
            .drafting_per_seat(vec![0; 8])
            .pricing_rows(ROW_COST)
            .pricing_rounds(1.1)
            .cutting_rounds(1)
            // (the backends give such a seat no ring either: its drafter answers nothing)
            .ringless_for(undrafted.iter().map(|seat| *seat as usize).collect())
            .promising_undrafted(undrafted);
        if let Some(lanes) = lanes {
            steps = steps.holding_lanes(lanes);
        }
        let mut world = speculating_world(steps, 8, 400, speculating);
        for _ in 0..seats {
            world.seat(&a_request()).expect("a request is seated");
        }
        let (texts, counts) = run_out(&mut world);
        let steps = world.steps.borrow();
        let refused = (steps.lane_refusals.len(), steps.lone_refused);
        // (where the first verify that ran stood, by its last seat)
        let first = steps
            .verify_passes
            .first()
            .and_then(|pass| pass.last())
            .map(|run| run.1);
        (texts, counts.lookup_accepted, refused, first)
    };
    for lanes in [Some(8), None] {
        let (plain, ..) = run(8, Vec::new(), lanes, false);
        let (texts, four, refused, first) = run(8, vec![0, 1, 2, 3], lanes, true);
        assert_eq!(texts, plain);
        // (plain for 32 rounds, then 64, 128, 256: at most six tries in this many rounds)
        assert!(
            (4..=4 * 6).contains(&refused.0) && refused.1 == 0,
            "{lanes:?}: {refused:?}"
        );
        let (texts, eight, none, undisturbed) = run(8, Vec::new(), lanes, true);
        assert_eq!((texts, none), (plain, (0, 0)));
        assert_eq!(
            first, undisturbed,
            "{lanes:?}: the others' first copies did not run"
        );
        assert!(
            four * 10 >= eight * 4,
            "{lanes:?}: four seats copied {four}, eight {eight}"
        );
    }
    let (plain, ..) = run(1, Vec::new(), Some(8), false);
    let (texts, copied, refused, _) = run(1, vec![0], Some(8), true);
    assert_eq!((texts, copied), (plain, 0));
    assert!(
        refused.0 == 0 && (1..=5).contains(&refused.1),
        "{refused:?}"
    );
}

/// **Seats that leave a verify no room are not asked in every round** (NemoChonk Nano on two R9700s, 32 clients, 2026-12-26:
/// 23,654 refused offers in one start, 966 tokens a second beside main's 1,358): eight requests whose texts repeat on a backend
/// that refuses every verify of eight seats and names no reason. They are refused a handful of times and step plain; once the
/// shortest has ended the other seven copy at once. Every text is that of speculation off.
///
/// **Mutations caught.** The refusal forgotten at the next round: hundreds of refused offers. The wait kept once a seat has
/// gone: the seven copy two thirds of what seven alone do.
#[test]
fn seats_that_leave_a_verify_no_room_are_not_asked_every_round() {
    let run = |seats: usize, crowded: usize, speculating: bool| {
        let mut texts = vec![repeating(400); 8];
        // (it ends just behind a try, so a wait it leaves behind is a long one)
        texts[0] = repeating(66);
        // (a run of copies reaches past the end)
        texts[0].extend([0; 40]);
        let steps = ScriptedSteps::new(Vec::new())
            .holding(texts.split_off(8 - seats))
            .not_rewinding()
            .verifying()
            .drafting_per_seat(vec![0; seats])
            .pricing_rows(ROW_COST)
            .pricing_rounds(1.1)
            .cutting_rounds(1)
            .holding_lanes(8)
            .crowded_from(crowded);
        let mut world = speculating_world(steps, seats as u32, 400, speculating);
        for _ in 0..seats {
            world.seat(&a_request()).expect("a request is seated");
        }
        let (texts, counts) = run_out(&mut world);
        let refused = world.steps.borrow().lane_refusals.len();
        (texts, counts.lookup_accepted, refused)
    };
    let (plain, ..) = run(8, usize::MAX, false);
    let (texts, copied, refused) = run(8, 8, true);
    assert_eq!(texts, plain);
    // (plain for 8 rounds, then twice as many up to 64: eleven tries in the 520 rounds of eight seats, each cut run by run)
    // (fewer than eight, and room that comes back would wait hundreds of rounds for its first check)
    assert!((8 * 8..=11 * 8).contains(&refused), "{refused}");
    let (_, seven, none) = run(7, 8, true);
    assert_eq!(none, 0);
    assert!(copied * 4 >= seven * 3, "{copied} copied beside {seven}");
}

/// **A round of long copies the pool's blocks do not hold runs with shorter ones** (Gemma 4 12B on one R9700, 2026-12-26: 233
/// rounds of long copies refused one after the other, each stepped plain, 384 tok/s became 250): two requests whose texts
/// repeat, on a pool that holds no run past a decode word. Every refused round is offered once more and copies, on a backend
/// that sizes lanes and on one that does not, and the texts are those of speculation off.
///
/// **Mutation caught.** The refused round not offered again: no seat copies past the refusals.
#[test]
fn a_round_whose_long_copies_find_no_blocks_copies_shorter() {
    let run = |rows: usize, lanes: Option<usize>, speculating: bool| {
        let mut steps = ScriptedSteps::new(Vec::new())
            .holding(vec![repeating(400); 2])
            .not_rewinding()
            .verifying()
            .drafting_per_seat(vec![0; 2])
            .pricing_rows(ROW_COST / 100.0)
            .pricing_rounds(1.1)
            .cutting_rounds(1)
            // (a verify whose rows cost nothing more: the longest copy pays; and two seats whose drafter's drafts never do)
            .timing_lone_rounds(0.010, 0.012)
            .breaking_even(&[(1, 1.1)])
            .holding_runs_of(rows);
        if let Some(lanes) = lanes {
            steps = steps.holding_lanes(lanes);
        }
        let mut world = speculating_world(steps, 2, 400, speculating);
        for _ in 0..2 {
            world.seat(&a_request()).expect("a request is seated");
        }
        let (texts, counts) = run_out(&mut world);
        let steps = world.steps.borrow();
        let longest = steps
            .verify_passes
            .iter()
            .flatten()
            .map(|run| run.2.len())
            .max();
        (
            texts,
            counts.lookup_accepted,
            steps.lane_refusals.len(),
            longest.unwrap_or(0),
        )
    };
    for lanes in [Some(8), None] {
        let (plain, ..) = run(usize::MAX, lanes, false);
        let (texts, free, none, longest) = run(usize::MAX, lanes, true);
        assert_eq!((texts, none), (plain.clone(), 0));
        assert!(longest > tenta_pool_runtime::RING_CHAIN, "{longest}");
        let (texts, copied, refused, longest) = run(tenta_pool_runtime::RING_CHAIN, lanes, true);
        assert_eq!(texts, plain);
        assert!(refused > 0 && longest <= tenta_pool_runtime::RING_CHAIN);
        assert!(copied * 10 >= free * 7, "{lanes:?}: {copied} of {free}");
    }
}

/// **Seats that copy at every position step plain now and then**, so the plain step their copies are weighed against stays the one
/// of now: eight requests whose texts repeat, and a plain price that ages after six verify passes.
///
/// **Mutation caught.** Leave the age out of the choice: every pass from the first copy to the end of the texts copies.
#[test]
fn seats_that_copy_all_the_time_measure_the_plain_step_again() {
    let run = |speculating: bool, ages: usize| {
        let steps = ScriptedSteps::new(Vec::new())
            .holding(vec![repeating(400); 8])
            .not_rewinding()
            .verifying()
            .drafting_per_seat(vec![0; 8])
            .pricing_rows(ROW_COST)
            .pricing_rounds(1.1)
            .cutting_rounds(1)
            .aging_the_plain_price(ages);
        let mut world = speculating_world(steps, 8, 400, speculating);
        for _ in 0..8 {
            world.seat(&a_request()).expect("a request is seated");
        }
        let (texts, _) = run_out(&mut world);
        let steps = world.steps.borrow();
        let copies: std::collections::BTreeSet<u64> =
            steps.copies_said.iter().map(|said| said.1).collect();
        (texts, steps.offered.len(), copies.len())
    };
    let (plain, ..) = run(false, usize::MAX);
    let (texts, never, copied) = run(true, usize::MAX);
    assert_eq!(texts, plain);
    let (texts, aged, _) = run(true, 6);
    assert_eq!(texts, plain);
    assert!(copied > 12, "{copied}");
    assert!(
        aged > never,
        "{aged} batches of plain steps, {never} without an age"
    );
}

/// **Copies that lose by time stop once a round of them was measured**: every copy is kept whole, and a round that checks one
/// takes the time of forty plain steps, more than any copy gives.
///
/// **Mutation caught.** Copies chosen at the estimate whatever was measured: the request copies at a loss to its end.
#[test]
fn copies_that_lose_by_time_stop_at_the_first_measured_round() {
    let script = repeating(400);
    let steps = lost_drafter([script.clone(), script.clone()]).timing_lone_rounds(0.01, 0.4);
    let mut world = speculating_world(steps, 2, 400, true);
    world.seat(&a_request()).expect("a request is seated");
    let (texts, counts) = run_out(&mut world);
    assert_eq!(texts[0], script[..400]);
    assert_eq!(counts.lookup_steps, 1, "{counts:?}");
}

/// **A round of copies keeps the gap of the seats that copy nothing, and spends it where all copy** (2026-12-26, 32 clients on one
/// GB10: rounds of 157 to 247 ms beside plain steps of 101): eight seats at a plain step of 100 ms and a gap of 125.
///
/// **Mutation caught.** The gap of the card not handed to the choice.
#[test]
fn a_seat_without_a_copy_waits_no_longer_than_the_gap() {
    let seats: Vec<_> = (0..8)
        .map(tenta_executor::slot::RequestSlotId::new)
        .collect();
    let copied = |copying: usize, gap: Option<u64>| {
        let mut steps = ScriptedSteps::new(Vec::new()).timing_lone_rounds(0.1, 0.1);
        steps.gap = gap.map(std::time::Duration::from_millis);
        let executor: crate::execute::SharedExecutor =
            std::rc::Rc::new(std::cell::RefCell::new(steps));
        let offer = |slot| {
            let offer = crate::execute::CopyOffer {
                position: 9,
                holds: vec![0.98; 6],
                untried: false,
                drafts_kept: None,
            };
            (slot, offer)
        };
        let offers = seats.iter().copied().take(copying).map(offer).collect();
        let tally = crate::execute::SpeculationTally::default();
        let (lengths, _) =
            crate::execute::copy_lengths(&executor, &tally, &seats, Some(&[]), &offers);
        lengths.iter().sum::<usize>()
    };
    assert!(copied(4, None) > 18, "{}", copied(4, None));
    let kept = copied(4, Some(125));
    // (115 ms and 4.375 a row)
    assert!(kept <= 2, "{kept}");
    assert_eq!(copied(8, Some(125)), copied(8, None));
}

/// **A card as its round logs show it**, for a replay of the gate; times are milliseconds.
#[derive(Clone, Copy)]
struct Card {
    /// A plain step queued ahead, and a check, by their rows.
    plain: &'static [(f64, f64)],
    verify: &'static [(f64, f64)],
    /// What a plain round takes more where a request may draft, so that none is queued ahead.
    unqueued: f64,
    /// What the first check behind plain rounds takes more: the head reads what it owes.
    cold: f64,
    /// What the server takes that for until its first check: a figure left by another load.
    believed: f64,
    /// The rows of one pass, zero where a check is one.
    pass_rows: usize,
    /// The segments of a prompt of 1K between plain rounds, and one's time.
    segments: usize,
    segment: f64,
    /// What a running request may wait, where the gate is told.
    gap: Option<f64>,
    /// The first rounds of the server, in which no check of several requests finds memory for its rows.
    roomless: usize,
}

/// Two R9700s, NemoChonk Nano MXFP4, 1K prompts, read off AMD's round logs of 2026-12-27.
const R9700_PAIR: Card = Card {
    plain: &[
        (1.0, 7.5),
        (8.0, 11.5),
        (16.0, 15.5),
        (32.0, 23.0),
        (64.0, 40.0),
    ],
    verify: &[
        (8.0, 12.5),
        (16.0, 17.0),
        (32.0, 26.0),
        (64.0, 42.0),
        (128.0, 76.0),
    ],
    unqueued: 2.2,
    cold: 0.0,
    believed: 0.0,
    pass_rows: 0,
    segments: 1,
    segment: 100.0,
    gap: None,
    roomless: 0,
};

/// One GB10, the same release, `gt-gnew.log` and `gt-gone.log` of 2026-12-27: a check of more than 32 rows is two passes.
const GB10: Card = Card {
    plain: &[
        (1.0, 25.6),
        (3.0, 29.3),
        (5.0, 37.6),
        (8.0, 43.8),
        (16.0, 60.4),
        (32.0, 99.1),
        (64.0, 180.0),
    ],
    verify: &[
        (2.0, 27.4),
        (4.0, 34.4),
        (6.0, 40.0),
        (10.0, 52.0),
        (16.0, 63.3),
        (20.0, 79.0),
        (26.0, 98.0),
        (32.0, 103.0),
        (32.5, 144.0),
        (36.0, 153.0),
        (40.0, 163.0),
        (48.0, 168.0),
        (64.0, 185.0),
        (128.0, 370.0),
    ],
    unqueued: 1.5,
    cold: 19.0,
    believed: 0.0,
    pass_rows: 32,
    segments: 6,
    segment: 58.0,
    gap: None,
    roomless: 0,
};

/// Seconds of a step over `rows` rows on `card`, `verify` for a round that checks drafts.
fn card_seconds(card: Card, rows: usize, verify: bool) -> f64 {
    let points = if verify { card.verify } else { card.plain };
    let at = rows as f64;
    let pair = points
        .windows(2)
        .find(|pair| at <= pair[1].0)
        .unwrap_or(&points[points.len() - 2..]);
    let ((x0, y0), (x1, y1)) = (pair[0], pair[1]);
    (y0 + (y1 - y0) * (at - x0) / (x1 - x0)).max(y0.min(y1) * 0.5) / 1e3
}

/// Whether a replay says what each request drafts.
static SAYS_RUNS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The words of [`drawn_text`], and behind them the end of a text.
const DRAWN_WORDS: u32 = 400;

/// Words enough that a drawn text says hardly any two of them twice, so that nothing is copied from it.
fn drawn_words() -> &'static [&'static [u8]] {
    static WORDS: std::sync::OnceLock<Vec<&'static [u8]>> = std::sync::OnceLock::new();
    WORDS.get_or_init(|| {
        let word = |at: u32| -> &'static [u8] { format!(" w{at}").into_bytes().leak() };
        (0..=DRAWN_WORDS).map(word).collect()
    })
}

/// A text of `length` words drawn for `seat`, its end, and the words a draft that runs past the end is checked against.
fn drawn_text(seat: usize, length: usize) -> Vec<u32> {
    let mut z = seat as u64 + 1;
    let words = (0..length).map(|_| {
        z = z
            .wrapping_mul(0x5851_F42D_4C95_7F2D)
            .wrapping_add(0x1405_7B7E_F767_814F);
        ((z >> 33) % u64::from(DRAWN_WORDS)) as u32
    });
    words
        .chain([DRAWN_WORDS])
        .chain(0..crate::execute::DRAFTER_MAX_DRAFT as u32 + 1)
        .collect()
}

/// `loads` one behind another, each of so many closed loops of `turns` answers a loop, under `points`; the head is right with
/// the chance `hits`, a request the next of them: tokens a second by [`card_seconds`], the verify rounds, the drafts and the
/// verify rounds longer than the gap, 125 ms where the card states none.
fn replayed(
    card: Card,
    loads: &[usize],
    turns: usize,
    hits: &[f64],
    points: Option<&'static [(usize, f64)]>,
    speculating: bool,
) -> (f64, usize, u64, usize) {
    let clients = loads.iter().copied().max().expect("a load");
    let scripts: Vec<Vec<u32>> = (0..clients)
        .map(|seat| drawn_text(seat, 160 + seat * 222 / clients))
        .collect();
    // (a plain round is priced as the ones that ran: dearer until one was queued ahead)
    let whole = |ahead: bool| -> Vec<(usize, crate::execute::RoundPrices)> {
        [1, 2, 4, 8, 16, 32]
            .into_iter()
            .map(|seats| {
                let wide = card_seconds(card, seats * 3, true);
                let round = card_seconds(card, seats * 2, true);
                let mut verify = vec![tenta_schedule::planner::VerifyRoundPrice {
                    calls: 1,
                    extra_rows: seats as f64,
                    seconds: round,
                    slope: Some((wide - round) / seats as f64),
                }];
                if card.pass_rows > 0 {
                    // (rounds of one pass and of two, each with the rows and the slope of its own)
                    let rows = (seats * 2).min(card.pass_rows);
                    let at = |rows: usize| card_seconds(card, rows, true);
                    let slope = (at(rows) - at(rows * 3 / 4)) / (rows - rows * 3 / 4).max(1) as f64;
                    verify = vec![
                        tenta_schedule::planner::VerifyRoundPrice {
                            calls: 1,
                            extra_rows: rows.saturating_sub(seats) as f64,
                            seconds: at(rows),
                            slope: Some(slope),
                        },
                        tenta_schedule::planner::VerifyRoundPrice {
                            calls: 2,
                            extra_rows: (card.pass_rows + 4).saturating_sub(seats) as f64,
                            seconds: at(card.pass_rows + 4),
                            slope: Some(0.0013),
                        },
                    ];
                }
                let prices = crate::execute::RoundPrices {
                    plain: card_seconds(card, seats, false)
                        + if ahead { 0.0 } else { card.unqueued / 1e3 },
                    verify,
                    pass_rows: if card.pass_rows == 0 {
                        128
                    } else {
                        card.pass_rows
                    },
                };
                (seats, prices)
            })
            .collect()
    };
    let mut steps = ScriptedSteps::over(drawn_words(), DRAWN_WORDS, Vec::new())
        .holding(scripts)
        .not_rewinding()
        .verifying()
        .drafting_per_seat(vec![0; clients])
        .hitting_each(hits)
        .paying_a_pass_a_token()
        .pricing_rows(0.12)
        .pricing_rounds(0.2)
        .cutting_rounds(2)
        .packing_prefill()
        .cutting_passes(card.segments)
        .pricing_whole_rounds(whole(false));
    if let Some(points) = points {
        steps = steps.breaking_even(points);
    }
    if card.roomless > 0 {
        steps = steps.holding_lanes(clients).crowded_from(2);
    }
    steps.gap = card
        .gap
        .map(|gap| std::time::Duration::from_secs_f64(gap / 1e3));
    let seats = u32::try_from(clients).expect("clients");
    let mut world = speculating_world_opening(steps, seats, 470, speculating, 32);
    // (every prompt beside decoders goes in segments, a plain round between two of them)
    world
        .serving
        .set_rules(&tenta_schedule::planner::BackendRules {
            decode_gap: Some(std::time::Duration::from_millis(125)),
            prompt_cut: Some(0),
            ..tenta_schedule::planner::BackendRules::UNBATCHED
        });
    let request =
        || ServingRequest::generation(credential(), MODEL, vec![PromptTurn::of("user", "Witaj")]);
    let mut loads = loads.iter().copied();
    let mut open = loads.next().expect("a load");
    let mut left = open * turns;
    let (mut seconds, mut tokens, mut rounds) = (0.0, 0_usize, 0_usize);
    let mut went_ahead = false;
    let mut round = tenta_speculative::CrowdRound {
        dispatch: 1,
        seats: 0,
        tokens: 0,
        seconds: 0.0,
        verify: false,
    };
    // (plain rounds off and on the chain: their seconds, how many)
    let mut spent = [0.0_f64; 4];
    // (checks of one request beside others: its part of the round's check was lost)
    let mut alone = 0_usize;
    let mut long = 0_usize;
    // (the requests so far, and those whose prompt is written)
    let (mut seated, mut written) = (0_usize, 0_usize);
    // (whether the last round checked; the checks of more than one pass; the prompts' seconds)
    let (mut warm, mut wide, mut prompts) = (false, 0_usize, 0.0);
    loop {
        // (a warm load: the loops that ended are begun again at once, the last ones are not counted)
        while left > 0 && world.serving.in_flight() < open {
            world.seat(&request()).expect("a request is seated");
            seated += 1;
            left -= 1;
            if left == 0
                && let Some(next) = loads.next()
            {
                (open, left) = (next, next * turns);
            }
        }
        if left == 0 || world.serving.in_flight() == 0 {
            break;
        }
        let (passes, commits, ran, segments) = {
            let steps = world.steps.borrow();
            (
                steps.verify_passes.len(),
                steps.commits.len(),
                steps.order.len(),
                steps.cut_calls.len(),
            )
        };
        let (before, checked) = (seconds, rounds);
        let turn = world.advance().expect("a round");
        let steps = world.steps.borrow();
        // (a request whose prompt is not written yet takes no part in a round)
        written += steps.order[ran..]
            .iter()
            .filter(|(_, kind)| *kind == super::StepKind::Prefill)
            .count();
        let live = (world.serving.in_flight() + written)
            .saturating_sub(seated)
            .max(1);
        for pass in &steps.verify_passes[passes..] {
            if SAYS_RUNS.load(std::sync::atomic::Ordering::Relaxed) {
                let runs = pass.iter().map(|(seat, _, run)| (*seat, run.len() - 1));
                println!("runs {:?}", runs.collect::<Vec<_>>());
            }
            alone += usize::from(pass.len() == 1 && live > 1);
            let rows = pass.iter().map(|(_, _, run)| run.len()).sum::<usize>();
            let second = card.pass_rows > 0 && rows > card.pass_rows;
            wide += usize::from(second);
            let cold = if warm { 0.0 } else { card.cold / 1e3 };
            let took = card_seconds(card, rows, true) + cold;
            // (the prices are lines through the measured points, 2 ms off at most)
            long += usize::from(took * 1e3 > card.gap.map_or(125.0, |gap| gap + 2.0));
            seconds += took;
            warm = true;
            rounds += 1;
        }
        // (a plain round is one step of every seat: each seat's step is its share of one)
        let stepped = steps.order[ran..]
            .iter()
            .filter(|(_, kind)| *kind == super::StepKind::Decode)
            .count();
        warm &= stepped == 0;
        let cold = if warm { 0.0 } else { card.cold / 1e3 };
        // (a request that left says nothing of the ones that step)
        let ahead = !steps.order[ran..]
            .iter()
            .any(|(seat, _)| steps.may_draft.contains(seat));
        let plain = card_seconds(card, live, false) + if ahead { 0.0 } else { card.unqueued / 1e3 };
        seconds += stepped as f64 * plain / live as f64;
        spent[usize::from(ahead)] += stepped as f64 * plain / live as f64;
        spent[2 + usize::from(ahead)] += stepped as f64 / live as f64;
        tokens += stepped;
        let kept = steps.commits[commits..].iter().map(|(_, kept)| *kept);
        tokens += usize::try_from(kept.sum::<u64>()).expect("tokens");
        let kept: u64 = steps.commits[commits..].iter().map(|(_, kept)| *kept).sum();
        // (a prompt's time is told apart from the round it rode)
        let wrote: usize = steps.cut_calls[segments..].iter().map(Vec::len).sum();
        let wrote = wrote as f64 * card.segment / 1e3;
        drop(steps);
        let first = rounds == 0 && !warm;
        let told = if first { card.believed / 1e3 } else { 0.0 };
        world.steps.borrow_mut().cold_check = told.max(cold);
        // (a round is told once it is whole: its seats step or commit a turn each)
        let (took, checks) = (seconds - before, rounds > checked);
        let ended = round.verify || round.tokens >= round.seats as u64;
        if took > 0.0 && round.seats > 1 && (checks || ended) {
            world.steps.borrow_mut().crowd_round = Some(round);
            round.dispatch += 1;
            if round.dispatch == card.roomless as u64 + 1 {
                // (nothing judged the drafts of rounds that had no room for a check)
                let counts = world.runtime.speculation_counts();
                assert_eq!(counts.map_or(0, |counts| counts.gate_undrafted), 0);
                world.steps.borrow_mut().crowded_from = usize::MAX;
            }
            (round.tokens, round.seconds, round.verify) = (0, 0.0, false);
        }
        round.seats = live;
        round.tokens += stepped as u64 + kept;
        round.seconds += took;
        round.verify |= checks;
        seconds += wrote;
        prompts += wrote;
        if ahead && stepped > 0 && !went_ahead {
            went_ahead = true;
            world.steps.borrow_mut().whole_round_prices = whole(true);
        }
        drop(world.serving.take_answers());
        assert_ne!(turn, Turn::Idle);
    }
    let drafted = world
        .runtime
        .speculation_counts()
        .map_or(0, |counts| counts.drafted);
    println!(
        "-- x{clients} right {hits:?} row {} spec {speculating}: tokens {tokens} seconds {seconds:.2}, plain off the chain {:.2} s in {:.0}, on it {:.2} s in {:.0}, checks {rounds} ({alone} of one request, {wide} of two passes, {long} past the gap) drafts {drafted}, prompts {prompts:.1} s",
        points.is_some(),
        spent[0],
        spent[2],
        spent[1],
        spent[3]
    );
    (tokens as f64 / seconds, rounds, drafted, long)
}

/// What the gate makes of loads that are busy from their first request on, beside one draft a request in every round.
fn replay_busy_loads(name: &str, card: Card, row: &'static [(usize, f64)], loads: &[Busy]) {
    let one_rate = &|(clients, hits): &Busy| {
        let turns = if clients.len() > 1 { 2 } else { 3 };
        let off = replayed(card, clients, turns, hits, None, false);
        let past = replayed(card, clients, turns, hits, Some(row), true);
        let gate = replayed(card, clients, turns, hits, None, true);
        let right = hits.iter().sum::<f64>() / hits.len() as f64;
        let n = clients[0];
        let one = (1.0 + right) * card_seconds(card, n, false) / card_seconds(card, n * 2, true);
        let mut said = hits.iter().map(f64::to_string).collect::<Vec<_>>();
        if said.len() > 4 {
            said.truncate(3);
            said.push(format!(".. mean {right:.2}"));
        }
        format!(
            "== {name} x{clients:?} right {}: plain {:>5.0} | row {:+6.1} % ({}, {}) | gate {:+6.1} % ({}, {}) | one each {:+6.1} %\n",
            said.join(" "),
            off.0,
            (past.0 / off.0 - 1.0) * 100.0,
            past.1,
            past.2,
            (gate.0 / off.0 - 1.0) * 100.0,
            gate.1,
            gate.2,
            (one - 1.0) * 100.0
        )
    };
    let said: String = std::thread::scope(|scope| {
        let rates: Vec<_> = loads
            .iter()
            .map(|load| scope.spawn(move || one_rate(load)))
            .collect();
        rates
            .into_iter()
            .map(|rate| rate.join().expect("a replay"))
            .collect()
    });
    print!("{said}");
}

/// **A load that is busy from its first request on finds out whether its drafts pay**, on the measured round times of two
/// R9700s: past the row's first point nobody would have drafted. Drafts that do not pay cost it little.
///
/// **Mutations.** No look at the other side; a look the round gate may hold plain.
#[test]
fn a_busy_load_finds_out_whether_its_drafts_pay() {
    for (hits, least, most) in [(0.9, 1.2, 2.0), (0.3, 0.97, 1.0)] {
        let plain = replayed(R9700_PAIR, &[8], 2, &[hits], None, false).0;
        let (served, checks, ..) = replayed(R9700_PAIR, &[8], 2, &[hits], Some(R9700_ROW), true);
        let served = served / plain;
        assert!(served > least && served < most, "{hits}: {served}");
        assert!(checks >= 8, "a look of {checks} checks at {hits}");
    }
}

/// **A round that checks drafts keeps the gap of its requests** ([`tenta_schedule::planner::RoundPrices::rows_within`]), on the
/// measured round times of one GB10, where a check of more than 32 rows takes 144 ms and more and the first one behind plain
/// rounds 19 ms more than its price. Twenty requests then check the twelve drafts that one pass holds: more tokens than plain
/// rounds, where a draft each lost by it.
///
/// **Mutations.** The gap not handed to the round's rows; the first check at the price of the others.
#[test]
fn a_round_of_drafts_keeps_the_gap() {
    let keeps = Card {
        gap: Some(125.0),
        ..GB10
    };
    // (a full pass of 103 ms keeps this one, and the first check behind plain rounds does not)
    let tight = Card {
        gap: Some(118.0),
        ..GB10
    };
    let runs = [
        (keeps, 20, 0.9, false),
        (keeps, 20, 0.9, true),
        (GB10, 20, 0.9, true),
        (keeps, 20, 0.3, true),
        (tight, 16, 0.9, true),
    ];
    let [plain, kept, free, poor, tight] = std::thread::scope(|scope| {
        runs.map(|(card, clients, hits, speculating)| {
            scope.spawn(move || replayed(card, &[clients], 2, &[hits], None, speculating))
        })
        .map(|run| run.join().expect("a replay"))
    });
    assert!(free.3 > 0, "no check is long without the limit");
    assert_eq!((kept.3, poor.3), (0, 0), "of {} and {}", kept.1, poor.1);
    assert!(tight.3 == 0 && tight.1 > 0, "{tight:?}");
    assert!(kept.0 > plain.0 && kept.0 > free.0, "{kept:?} {free:?}");
    assert!(poor.0 > plain.0 * 0.96, "{poor:?} {plain:?}");
}

/// **A figure for the first check that is too high does not shut the checks out for good** (`SHUT_OUT_ROUNDS`): it is learned from
/// checks alone. Twelve requests on one GB10 whose server takes the head's reading for 80 ms, where it is 19, check their
/// drafts all the same and serve more than plain rounds; no check is longer than the gap.
///
/// **Mutation caught.** The smallest check never let through: the load runs no check at all.
#[test]
fn a_wrong_price_does_not_shut_the_checks_out() {
    let misled = Card {
        gap: Some(125.0),
        believed: 80.0,
        ..GB10
    };
    let [plain, misled] = std::thread::scope(|scope| {
        [false, true]
            .map(|drafts| scope.spawn(move || replayed(misled, &[12], 2, &[0.9], None, drafts)))
            .map(|run| run.join().expect("a replay"))
    });
    assert!(misled.1 > 8 && misled.0 > plain.0, "{misled:?} {plain:?}");
    assert_eq!(misled.3, 0, "{misled:?}");
}

/// **Checks refused for want of memory do not teach the gate that drafts lose** (`SpeculationTally::note_no_room`): eight requests
/// on two R9700s whose checks find no room in the server's first 130 rounds of some 600 draft from then on, nearly as if room
/// had always been there. 32 requests of 5K had each of their ten probes refused and ran without one check (2026-12-27).
///
/// **Mutation caught.** The rounds without room read by the load's record.
#[test]
fn refused_checks_do_not_leave_the_drafts_off() {
    let crowded = Card {
        roomless: 130,
        ..R9700_PAIR
    };
    let [plain, free, back] = std::thread::scope(|scope| {
        [(R9700_PAIR, false), (R9700_PAIR, true), (crowded, true)]
            .map(|(card, drafts)| {
                scope.spawn(move || replayed(card, &[8], 4, &[0.9], None, drafts))
            })
            .map(|run| run.join().expect("a replay"))
    });
    println!("plain {plain:?} free {free:?} back {back:?}");
    assert!(back.1 * 10 >= free.1 * 7, "{back:?} {free:?}");
    assert!(back.0 > plain.0, "{back:?} {plain:?}");
}

/// The clients of each load and the hit rates its requests take in turn.
type Busy = (Vec<usize>, Vec<f64>);

/// The hit rates of the 28 requests of 1K that drafted at 16 clients and T = 0.7 on two R9700s (2026-12-27), as they came apart
/// by request, shuffled.
const SERVED_WARM: [f64; 28] = [
    0.93, 0.67, 0.98, 0.72, 0.99, 0.65, 0.77, 0.96, 0.74, 0.88, 0.98, 0.66, 0.97, 0.76, 0.92, 0.65,
    0.99, 0.73, 0.96, 0.67, 0.81, 0.97, 0.72, 0.98, 0.76, 0.94, 0.87, 0.96,
];

fn replay_a_busy_load(name: &str, card: Card, row: &'static [(usize, f64)], clients: usize) {
    let mut loads: Vec<Busy> = [0.3, 0.5, 0.65, 0.8, 0.9]
        .map(|hits| (vec![clients], vec![hits]))
        .to_vec();
    let mut one_poor = vec![0.8; clients];
    one_poor[clients / 2] = 0.3;
    loads.push((vec![clients], vec![0.8, 0.3]));
    loads.push((vec![clients], one_poor));
    loads.push((vec![clients], SERVED_WARM.to_vec()));
    replay_busy_loads(name, card, row, &loads);
}

const R9700_ROW: &[(usize, f64)] = &[(4, 0.52), (8, 0.57)];
const GB10_ROW: &[(usize, f64)] = &[(4, 0.54), (8, 0.70)];

/// A replay, not a rule, a load a test so that they run beside one another.
macro_rules! busy_loads {
    ($($name:ident: $card:expr, $row:expr, $clients:expr;)*) => {$(
        #[test]
        #[ignore = "a replay of measured round times, read by an engineer"]
        fn $name() {
            replay_a_busy_load(stringify!($card), $card, $row, $clients);
        }
    )*};
}
busy_loads! {
    busy_r9700_4: R9700_PAIR, R9700_ROW, 4;
    busy_r9700_8: R9700_PAIR, R9700_ROW, 8;
    busy_r9700_16: R9700_PAIR, R9700_ROW, 16;
    busy_r9700_32: R9700_PAIR, R9700_ROW, 32;
    busy_gb10_4: GB10, GB10_ROW, 4;
    busy_gb10_8: GB10, GB10_ROW, 8;
    busy_gb10_16: GB10, GB10_ROW, 16;
    busy_gb10_32: GB10, GB10_ROW, 32;
}

#[test]
#[ignore = "a replay of measured round times, read by an engineer"]
fn busy_sizes_that_change() {
    let loads: Vec<Busy> = [0.3, 0.65, 0.8, 0.9]
        .map(|hits| (vec![8, 16, 8], vec![hits]))
        .into_iter()
        .chain([(vec![8, 16, 8], SERVED_WARM.to_vec())])
        .collect();
    replay_busy_loads("R9700_PAIR", R9700_PAIR, R9700_ROW, &loads);
    replay_busy_loads("GB10", GB10, GB10_ROW, &loads);
}

/// Every decision of the gate over one such load.
#[test]
#[ignore = "a replay of measured round times, read by an engineer"]
fn traced_r9700_16() {
    crate::execute::trace_speculation_gate();
    SAYS_RUNS.store(true, std::sync::atomic::Ordering::Relaxed);
    let said = replayed(R9700_PAIR, &[16], 2, &[0.8], Some(R9700_ROW), true);
    println!("== {said:?}");
}
