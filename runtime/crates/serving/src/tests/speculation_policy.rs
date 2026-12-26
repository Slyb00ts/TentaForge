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
                clients * 4,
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
    let mut tokens: Vec<u32> = (0..length)
        .map(|step| u32::try_from((seat * 3 + step * 7) % 5).expect("a token"))
        .collect();
    tokens.push(SCRIPT_END_OF_SEQUENCE);
    tokens
}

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

/// **A lone request whose drafter's drafts lost keeps its prompt lookup, judged by its own counts** (ADR-0062 amendment of
/// 2026-12-25): every draft of the drafter is wrong at its first token, and a verify costs 2.1 plain steps, so its last
/// probe is spent within the first tokens. Where seats rewind, the device is told once that the drafter is done, and what
/// the text repeats is copied from there on; where they cannot, the request steps plain to its end as before. A text that
/// repeats nothing is let go within [`crate::execute::LOOKUP_ALONE_QUIET`] tokens of the turn. No text changes.
///
/// **Mutations caught.** No turn to lookup, or one where seats cannot rewind; lookup judged by the drafter's lost counts (it
/// never drafts); no end of a lookup that keeps nothing (its probes go on to the end of the text).
#[test]
fn a_lone_request_whose_drafter_lost_keeps_its_prompt_lookup() {
    let run = |script: Vec<u32>, rewinding: bool, speculating: bool| {
        let mut steps = lost_drafter([script.clone(), script]);
        if !rewinding {
            steps = steps.not_rewinding();
        }
        let mut world = speculating_world(steps, 2, 160, speculating);
        world.seat(&a_request()).expect("a request is seated");
        let (texts, counts) = run_out(&mut world);
        let gone = world.steps.borrow().let_go_told.len();
        (texts, gone, counts)
    };
    let (plain, ..) = run(repeating(160), true, false);
    let (texts, gone, counts) = run(repeating(160), true, true);
    assert_eq!(texts, plain);
    assert_eq!((gone, counts.gate_let_go), (1, 0), "{counts:?}");
    assert!(counts.lookup_accepted > 80, "{counts:?}");
    let (texts, gone, counts) = run(repeating(160), false, true);
    assert_eq!(texts, plain);
    assert_eq!((gone, counts.lookup_accepted), (0, 0), "{counts:?}");
    let (plain, ..) = run(never_repeating(160), true, false);
    let (texts, gone, counts) = run(never_repeating(160), true, true);
    assert_eq!(texts, plain);
    assert_eq!(
        (gone, counts.lookup_accepted, counts.gate_let_go),
        (1, 0, 1),
        "{counts:?}"
    );
}

/// **The tokens a turned request writes beside another are no quiet of its lookup** (the review of 2026-12-25): it turned
/// alone, wrote more than [`crate::execute::LOOKUP_ALONE_QUIET`] tokens that repeat nothing beside a second request, and
/// alone again it still copies what its text repeats.
///
/// **Mutation caught.** The mark left where the request turned: it is let go for good at its first position alone.
#[test]
fn a_request_that_turned_to_lookup_keeps_it_past_a_neighbour() {
    let mut own = never_repeating(64);
    own.pop();
    own.extend(own.clone());
    own.extend(own.clone());
    let mut world = speculating_world(
        lost_drafter([own.clone(), never_repeating(60)]),
        2,
        160,
        true,
    );
    world.seat(&a_request()).expect("the first request");
    while world.steps.borrow().let_go_told.is_empty() {
        assert_ne!(
            world.advance().expect("a round"),
            Turn::Idle,
            "it never turned"
        );
    }
    world.seat(&a_request()).expect("its neighbour");
    let (texts, counts) = run_out(&mut world);
    assert_eq!(texts.len(), 2);
    assert_eq!(texts[0], own[..160]);
    assert_eq!(counts.gate_let_go, 0, "{counts:?}");
    assert!(counts.lookup_accepted > 20, "{counts:?}");
}

/// **A lookup that loses by time is stopped though its rounds are cold** (the review of 2026-12-25): every copy is kept
/// whole, and a verify round takes the time of forty plain steps, more than any copy gives. The gate holds the request after
/// its first rounds, probes twice and lets it go.
///
/// **Mutation caught.** Cold rounds left out of the time gate, as a drafter's are: the request copies at a loss to its end.
#[test]
fn a_lookup_that_loses_by_time_is_let_go_though_its_rounds_are_cold() {
    let script = repeating(400);
    let steps = lost_drafter([script.clone(), script.clone()]).timing_lone_rounds(0.01, 0.4);
    let mut world = speculating_world(steps, 2, 400, true);
    world.seat(&a_request()).expect("a request is seated");
    let (texts, counts) = run_out(&mut world);
    assert_eq!(texts[0], script[..400]);
    assert_eq!(counts.gate_let_go, 1, "{counts:?}");
    assert!((1..=8).contains(&counts.lookup_steps), "{counts:?}");
}
