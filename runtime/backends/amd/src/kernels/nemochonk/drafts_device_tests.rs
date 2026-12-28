// =============================================================================
// File: drafts_device_tests.rs
// Description: A loaded NemoChonk target with its own prediction head on two real cards: drafted texts against plain ones, drafts beside others against drafts alone, and the pace of both.
// Example: cargo test --release -p tenta-backend-amd nemochonk::drafts_device_tests -- --ignored --nocapture --test-threads=1
// =============================================================================

use super::block_device_tests::UNIT_FILE;
use super::decode_device_tests::{coded, own};
use super::drafts::{DRAFTS, HEAD_SEATS, HeadRun, Readout, Readouts};
use super::head_device_tests::published;
use super::prefix_device_tests::Kept;
use super::prompt::SeatPrompt;
use super::round::{StepAnswer, StepAsk, StepToken};
use super::step::{MOST_STEP_ROWS, MOST_STEP_SEATS};
use super::target::{NemochonkTarget, StepAsked};
use super::unsure::UNSURE_ROWS;
use super::verify_device_tests::Spoiled;
use crate::memory::{MemoryBuffer, MemoryKind};
use std::time::{Duration, Instant};

fn with_head(seats: usize, positions: usize) -> (NemochonkTarget, MemoryBuffer) {
    let mut target = coded(UNIT_FILE, seats, positions);
    let (head, image, _) = published(&target.grid.cards_mut().last_mut().unwrap().runner);
    let clock = Instant::now();
    target.attach_head(&head, image.va()).unwrap();
    println!("attached in {:.2} s", clock.elapsed().as_secs_f64());
    (target, image)
}

/// The best token of a row.
fn best(row: &[f32]) -> u32 {
    let most = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    row.iter().position(|own| *own == most).unwrap() as u32
}

fn picks(answers: Vec<StepAnswer>) -> Vec<u32> {
    let pick = |answer| match answer {
        StepAnswer::Greedy(pick) => pick.token,
        _ => panic!("no pick"),
    };
    answers.into_iter().map(pick).collect()
}

/// What a test keeps of a seat for the head.
struct Drafting {
    /// The rows the head has not read, with their positions.
    owed: Vec<(usize, u32, Option<Readout>)>,
    /// The readout of the last position, and the token behind it.
    last: Readout,
    next: u32,
    /// The position of that token.
    position: usize,
    text: Vec<u32>,
}

/// Runs the prompts, all of them in one call, and answers their first tokens and, where asked, the readout of the last position.
fn prompted(
    target: &mut NemochonkTarget,
    prompts: &[Vec<u32>],
    reads: bool,
) -> Vec<(u32, Option<Readout>)> {
    prompted_from(target, 0, prompts, reads)
}

/// The same with the first prompt in the seat `first`.
fn prompted_from(
    target: &mut NemochonkTarget,
    first: usize,
    prompts: &[Vec<u32>],
    reads: bool,
) -> Vec<(u32, Option<Readout>)> {
    let places = (first..first + prompts.len()).map(|seat| {
        target.reset(seat).unwrap();
        reads.then(|| target.readouts(1, 0).unwrap())
    });
    let places = places.collect::<Vec<_>>();
    let runs = prompts.iter().zip(&places).enumerate();
    let runs = runs.map(|(seat, (tokens, places))| SeatPrompt {
        seat: first + seat,
        tokens,
        last: true,
        left: places.as_ref().map(Readouts::left),
        before: None,
        kept: None,
    });
    let rows = target
        .prompt(&runs.collect::<Vec<_>>(), None)
        .unwrap()
        .unwrap();
    let rows = rows.into_iter().zip(places);
    rows.map(|(row, places)| {
        let last = places.map(|places| places.each().remove(0));
        (best(&row.expect("a row of numbers")), last)
    })
    .collect()
}

/// `count` tokens of every seat by plain steps.
fn plain(target: &mut NemochonkTarget, prompts: &[Vec<u32>], count: usize) -> Vec<Vec<u32>> {
    let first = prompted(target, prompts, false);
    let mut texts = first
        .into_iter()
        .map(|(token, _)| vec![token])
        .collect::<Vec<_>>();
    for _ in 1..count {
        let rows = texts.iter().enumerate().map(|(seat, text)| StepAsked {
            seat,
            token: StepToken::Given(*text.last().unwrap()),
            ask: StepAsk::Greedy,
            left: None,
        });
        let answers = target.step(&rows.collect::<Vec<_>>()).unwrap();
        for (text, pick) in texts.iter_mut().zip(picks(answers)) {
            text.push(pick);
        }
    }
    texts
}

/// Gives a seat at `position` the blocks its next draft writes to, as a request's promise does.
fn lends(target: &mut NemochonkTarget, seat: usize, position: usize) {
    let short = target.promise(seat, position + 1 + DRAFTS, 0).unwrap();
    assert_eq!(short, None);
}

/// Seats whose prompts have run. The head has read them behind every block.
fn drafting(target: &mut NemochonkTarget, prompts: &[Vec<u32>]) -> Vec<Drafting> {
    drafting_from(target, 0, prompts)
}

/// The same with the first prompt in the seat `begin`.
fn drafting_from(
    target: &mut NemochonkTarget,
    begin: usize,
    prompts: &[Vec<u32>],
) -> Vec<Drafting> {
    let first = prompted_from(target, begin, prompts, true);
    for (seat, ids) in (begin..).zip(prompts) {
        lends(target, seat, ids.len());
    }
    let seats = prompts
        .iter()
        .zip(first)
        .map(|(ids, (next, last))| Drafting {
            owed: Vec::new(),
            last: last.unwrap(),
            next,
            position: ids.len(),
            text: vec![next],
        });
    seats.collect()
}

fn run_of(seat: usize, own: &Drafting, wants: usize, ends: bool) -> HeadRun<'_> {
    let rows = own
        .owed
        .iter()
        .map(|(position, token, before)| (*position, *token, before.as_ref()));
    HeadRun {
        seat,
        rows: rows
            .chain([(own.position, own.next, Some(&own.last))])
            .collect(),
        wants,
        ends,
    }
}

/// How the rounds of [`drafted`] went: all of them, and the times and the tokens of those that every seat was in.
#[derive(Default)]
struct Pace {
    rounds: usize,
    full: usize,
    tokens: usize,
    draft: Duration,
    whole: Duration,
}

/// `count` tokens of every seat, of which `wants` says how many each round drafts, and `ends` whether an unsure head drafts
/// fewer.
fn drafted(
    target: &mut NemochonkTarget,
    prompts: &[Vec<u32>],
    count: usize,
    ends: bool,
    wants: impl Fn(usize, usize) -> usize,
) -> (Vec<Vec<u32>>, Pace) {
    let mut seats = drafting(target, prompts);
    let mut pace = Pace::default();
    while seats.iter().any(|own| own.text.len() < count) {
        let going = seats
            .iter()
            .enumerate()
            .filter(|(_, own)| own.text.len() < count);
        let going = going.map(|(seat, _)| seat).collect::<Vec<_>>();
        for &seat in &going {
            lends(target, seat, seats[seat].position);
        }
        let began = Instant::now();
        let mut told = vec![None; going.len()];
        for (going, all) in going.chunks(HEAD_SEATS).zip(told.chunks_mut(HEAD_SEATS)) {
            let runs = going
                .iter()
                .map(|&seat| run_of(seat, &seats[seat], wants(seat, pace.rounds), ends));
            let runs = runs.filter(|run| run.wants > 0).collect::<Vec<_>>();
            if runs.is_empty() {
                continue;
            }
            for (run, own) in runs.iter().zip(target.draft(&runs).unwrap()) {
                assert!(!own.no_number && own.tokens.len() <= run.wants);
                assert!(ends || own.tokens.len() == run.wants);
                let at = going.iter().position(|&seat| seat == run.seat).unwrap();
                all[at] = Some(own.tokens);
            }
        }
        let read = told.iter().map(Option::is_some).collect::<Vec<_>>();
        let drafts = told.into_iter().map(Option::unwrap_or_default);
        let drafts = drafts.collect::<Vec<_>>();
        let draft = began.elapsed();
        let mut asked = Vec::new();
        let mut left = Vec::new();
        for (&seat, drafts) in going.iter().zip(&drafts) {
            let places = target.readouts(1 + drafts.len(), 0).unwrap();
            assert_eq!(places.rows(), 1 + drafts.len());
            let tokens = [seats[seat].next].into_iter().chain(drafts.iter().copied());
            let own = places.left();
            asked.push(
                tokens
                    .enumerate()
                    .map(|(row, token)| StepAsked {
                        seat,
                        token: StepToken::Given(token),
                        ask: StepAsk::Greedy,
                        left: Some(own.part(row..row + 1)),
                    })
                    .collect::<Vec<_>>(),
            );
            left.push(places.each());
        }
        let mut calls = Vec::new();
        let mut call = Vec::new();
        for (at, rows) in asked.iter().enumerate() {
            call.extend_from_slice(rows);
            let next = asked.get(at + 1).map_or(UNSURE_ROWS + 1, Vec::len);
            if call.len() + next > UNSURE_ROWS {
                calls.push(std::mem::take(&mut call));
            }
        }
        let mut calls = calls.into_iter();
        let mut answers = Vec::new().into_iter();
        let mut kept = Vec::new();
        let mut stay = 0;
        for (((&seat, drafts), left), read) in going.iter().zip(&drafts).zip(left).zip(read) {
            // The rows of one call at a time wait for what stays of them.
            if answers.len() == 0 {
                target.keep(&kept[stay..]).unwrap();
                stay = kept.len();
                answers = picks(target.verify(&calls.next().unwrap(), &[]).unwrap()).into_iter();
            }
            let picks = answers.by_ref().take(left.len()).collect::<Vec<_>>();
            let held = drafts
                .iter()
                .zip(&picks)
                .take_while(|(draft, pick)| draft == pick)
                .count();
            kept.push((seat, 1 + held));
            let own = &mut seats[seat];
            if read {
                own.owed.clear();
            } else {
                own.owed
                    .push((own.position, own.next, Some(own.last.clone())));
            }
            own.owed.extend(
                (0..held).map(|at| (own.position + 1 + at, drafts[at], Some(left[at].clone()))),
            );
            own.position += 1 + held;
            own.last = left[held].clone();
            own.next = picks[held];
            own.text.extend(&picks[..=held]);
        }
        target.keep(&kept[stay..]).unwrap();
        pace.rounds += 1;
        if kept.len() == seats.len() {
            pace.full += 1;
            pace.tokens += kept.iter().map(|(_, rows)| rows).sum::<usize>();
            pace.draft += draft;
            pace.whole += began.elapsed();
        }
    }
    let texts = seats.into_iter().map(|mut own| {
        own.text.truncate(count);
        own.text
    });
    (texts.collect(), pace)
}

/// Prompts of mixed lengths, one of them on both sides of the position from which the index chooses.
fn prompts(seats: usize) -> Vec<Vec<u32>> {
    let length = |seat: usize| match seat % 8 {
        0 => 38,
        1 => 2040 + seat,
        2 => 1,
        3 => 700 + 13 * seat,
        4 => 255 + seat / 8,
        _ => 60 + 29 * seat,
    };
    (0..seats).map(|seat| own(seat, length(seat))).collect()
}

/// Seats that draft to uneven depths have the texts of plain steps, also where an unsure head ends a draft. A seat's draft is the
/// same alone and beside others; where the head may end it, a lone seat's goes on by one token at most, the one that is made
/// already and holds from the chance of its target on.
#[test]
#[ignore = "opens /dev/kfd on both RDNA4 cards and needs NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf and its prediction head"]
fn drafted_texts_are_the_plain_ones() {
    const COUNT: usize = 40;
    let (mut target, _image) = with_head(MOST_STEP_SEATS, 4096);
    let prompts = prompts(MOST_STEP_SEATS);
    let known = plain(&mut target, &prompts, COUNT);
    for (seats, ends) in [
        (1, false),
        (5, true),
        (MOST_STEP_SEATS, true),
        (MOST_STEP_SEATS, false),
    ] {
        let depth = |seat: usize, round: usize| {
            if seats == 1 {
                DRAFTS
            } else {
                (seat + round) % (DRAFTS + 1)
            }
        };
        let (texts, pace) = drafted(&mut target, &prompts[..seats], COUNT, ends, depth);
        for (seat, (text, known)) in texts.iter().zip(&known).enumerate() {
            assert_eq!(
                text,
                known,
                "seat {seat} of {seats}, {} tokens",
                prompts[seat].len()
            );
        }
        println!(
            "{seats} seats, ended by the head {ends}: {COUNT} tokens each in {} rounds",
            pace.rounds
        );
    }
    let [alone, together] = [1, MOST_STEP_SEATS].map(|beside| {
        let seats = drafting(&mut target, &prompts);
        target.written_by(beside);
        let runs = seats
            .iter()
            .enumerate()
            .map(|(seat, own)| run_of(seat, own, 1 + seat % DRAFTS, seat % 2 == 0));
        let runs = runs.collect::<Vec<_>>();
        let told = runs.chunks(beside).map(|runs| target.draft(runs).unwrap());
        told.collect::<Vec<_>>().concat()
    });
    let mut further = 0;
    for (seat, (alone, together)) in alone.iter().zip(&together).enumerate() {
        let shared = together.tokens.len();
        let more = alone.tokens.len() - shared;
        assert!(
            more <= usize::from(seat % 2 == 0),
            "seat {seat}: {more} more"
        );
        assert_eq!(alone.tokens[..shared], together.tokens, "seat {seat}");
        assert_eq!(alone.no_number, together.no_number, "seat {seat}");
        further += more;
    }
    assert!(further > 0, "no draft shows the lone seat's chance");
}

/// What the passes of the head share in turn with the scores of their choice is never alive beside them: a draft is the same with
/// words that are no number laid between them (`planes_in_one_place_are_never_alive_together`), alone and beside others, also
/// where the choice takes turns, and so are the texts of the rounds.
#[test]
#[ignore = "opens /dev/kfd on both RDNA4 cards and needs NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf and its prediction head"]
fn a_draft_reads_nothing_of_a_choice() {
    const COUNT: usize = 12;
    let (mut target, _image) = with_head(MOST_STEP_SEATS, 4096);
    let prompts = prompts(MOST_STEP_SEATS);
    let depth = |seat: usize, round: usize| (seat + round) % (DRAFTS + 1);
    let told = |target: &mut NemochonkTarget, beside: usize| {
        let seats = drafting(target, &prompts);
        let runs = seats.iter().enumerate();
        let runs = runs.map(|(seat, own)| run_of(seat, own, DRAFTS, false));
        let runs = runs.collect::<Vec<_>>();
        let told = runs.chunks(beside).map(|runs| target.draft(runs).unwrap());
        told.collect::<Vec<_>>().concat()
    };
    let alone = told(&mut target, 1);
    let texts = plain(&mut target, &prompts, COUNT);
    for turn in [usize::MAX, 5] {
        let spoiled = Spoiled::over(&mut target, turn);
        for beside in [1, MOST_STEP_SEATS] {
            assert_eq!(
                told(&mut target, beside),
                alone,
                "{beside} seats, turns of {turn}"
            );
        }
        let (own, _) = drafted(&mut target, &prompts, COUNT, false, depth);
        assert_eq!(own, texts, "turns of {turn}");
        spoiled.end(&mut target);
    }
}

/// A draft whose tokens are refused leaves rows behind the seat's own. The next draft writes over them before it reads them:
/// the same draft twice behind each other has the same bits, behind a short prompt, where the choice begins and behind it.
#[test]
#[ignore = "opens /dev/kfd on both RDNA4 cards and needs NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf and its prediction head"]
fn a_refused_draft_is_never_read() {
    let (mut target, _image) = with_head(2, 6144);
    for length in [900, 2045, 2049, 5000] {
        let seats = drafting(&mut target, &[own(0, length)]);
        let [first, again] = [(); 2].map(|()| {
            let told = target
                .draft(&[run_of(0, &seats[0], DRAFTS, false)])
                .unwrap();
            (told, target.shares(DRAFTS).unwrap())
        });
        assert_eq!(first, again, "behind {length} tokens");
    }
}

/// A seat whose list still names blocks of a longer prompt it had, which have no memory any more, drafts beside one that sees
/// further than its own blocks go and one that sees less, and each as alone.
#[test]
#[ignore = "opens /dev/kfd on both RDNA4 cards and needs NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf and its prediction head"]
fn a_short_seat_drafts_beside_longer_ones() {
    let (mut target, _image) = with_head(3, 24 * 1024);
    // Blocks behind each other, so that the last ones are all the second seat's.
    for (seat, positions) in [(0, 20_100), (1, 14_100)] {
        assert_eq!(target.promise(seat, positions, 0).unwrap(), None);
    }
    let mut seats = drafting(&mut target, &[own(0, 20_000), own(1, 14_000)]);
    assert_eq!(target.promise(1, 0, 0).unwrap(), None);
    target.reset(1).unwrap();
    seats.pop();
    assert!(target.seats.bare() > 0, "the head has all its memory still");
    seats.extend(drafting_from(&mut target, 1, &[own(1, 2_100), own(2, 40)]));
    let mut told = |runs: &[usize]| {
        let runs = runs
            .iter()
            .map(|&seat| run_of(seat, &seats[seat], DRAFTS, false));
        target.draft(&runs.collect::<Vec<_>>()).unwrap()
    };
    let alone = [0, 1, 2].map(|seat| told(&[seat]).remove(0));
    assert_eq!(told(&[0, 1, 2]), alone);
}

/// A seat that begins with another's blocks drafts to the bit as one that has read the whole prompt itself, and so does one
/// whose prompt came in several calls: the blocks carry the head's rows, and the readout in front of a call its first one. A
/// handle of the plugin keeps no readout, so there the first row behind it is stored beside zeros.
#[test]
#[ignore = "opens /dev/kfd on both RDNA4 cards and needs NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf and its prediction head"]
fn a_seat_behind_a_prefix_drafts_like_one_that_read_it() {
    let (mut target, _image) = with_head(3, 8192);
    for length in [1500, 6000] {
        let ids = own(0, length);
        let cold = drafting(&mut target, std::slice::from_ref(&ids)).remove(0);
        let told = target.draft(&[run_of(0, &cold, DRAFTS, false)]).unwrap();
        let known = (told, target.shares(DRAFTS).unwrap());
        // In calls of whole chunks, of which each leaves the readout the next one reads in front of its first row.
        let cut = length / 2 / 512 * 512;
        target.reset(1).unwrap();
        let mut before = None::<Readout>;
        let mut handle = None;
        let mut row = None;
        for tokens in [&ids[..cut], &ids[cut..]] {
            let places = target.readouts(1, 0).unwrap();
            let run = SeatPrompt {
                seat: 1,
                tokens,
                last: true,
                left: Some(places.left()),
                before: before.as_ref(),
                kept: None,
            };
            row = target.prompt(&[run], None).unwrap().unwrap().remove(0);
            before = Some(places.each().remove(0));
            if handle.is_none() {
                handle = Some((Kept::of(&mut target, 1), before.clone()));
            }
        }
        let next = best(&row.unwrap());
        assert_eq!(next, cold.next);
        let own = Drafting {
            owed: Vec::new(),
            last: before.unwrap(),
            next,
            position: length,
            text: Vec::new(),
        };
        lends(&mut target, 1, length);
        let told = target.draft(&[run_of(1, &own, DRAFTS, false)]).unwrap();
        assert_eq!(
            (told, target.shares(DRAFTS).unwrap()),
            known,
            "in two calls"
        );
        // Behind the blocks of the first call.
        let (prefix, before) = handle.unwrap();
        assert!(target.acquire(2).unwrap());
        prefix.begins(&mut target, 2);
        let places = target.readouts(1, 0).unwrap();
        let run = SeatPrompt {
            seat: 2,
            tokens: &ids[cut..],
            last: true,
            left: Some(places.left()),
            before: before.as_ref(),
            kept: None,
        };
        let row = target.prompt(&[run], None).unwrap().unwrap().remove(0);
        let own = Drafting {
            last: places.each().remove(0),
            next: best(&row.unwrap()),
            ..own
        };
        lends(&mut target, 2, length);
        let told = target.draft(&[run_of(2, &own, DRAFTS, false)]).unwrap();
        assert_eq!(
            (told, target.shares(DRAFTS).unwrap()),
            known,
            "behind a prefix"
        );
    }
}

/// What the head has read of a seat's next row stays through a smaller promise, whose blocks end in front of that row, and goes
/// with a seat that leaves the cards: the draft behind the next step is the one of a seat that kept all of its blocks.
#[test]
#[ignore = "opens /dev/kfd on both RDNA4 cards and needs NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf and its prediction head"]
fn a_seat_that_gives_blocks_or_leaves_drafts_on() {
    const LENGTH: usize = 1536;
    let (mut target, _image) = with_head(4, 4096);
    let prompts = [own(0, LENGTH), own(0, LENGTH)];
    let seats = drafting(&mut target, &prompts);
    for (seat, own) in seats.iter().enumerate() {
        target.draft(&[run_of(seat, own, DRAFTS, false)]).unwrap();
    }
    // The second seat's promise ends where the row begins that both have drafted behind.
    assert_eq!(target.promise(1, LENGTH, 0).unwrap(), None);
    assert_eq!(target.held_blocks(1), LENGTH / 32 + 1);
    target.prompt_block(3, &own(3, 700), false).unwrap();
    let places = [0, 1].map(|_| target.readouts(1, 0).unwrap());
    let rows = [0, 1].map(|seat: usize| StepAsked {
        seat,
        token: StepToken::Given(seats[seat].next),
        ask: StepAsk::Greedy,
        left: Some(places[seat].left()),
    });
    let next = picks(target.step(&rows).unwrap());
    let told = places.into_iter().zip(next).map(|(places, next)| Drafting {
        owed: Vec::new(),
        last: places.each().remove(0),
        next,
        position: LENGTH + 1,
        text: Vec::new(),
    });
    let seats = told.collect::<Vec<_>>();
    let told = |target: &mut NemochonkTarget, seat: usize, own: &Drafting| {
        lends(target, seat, own.position);
        let told = target.draft(&[run_of(seat, own, DRAFTS, false)]).unwrap();
        (told, target.shares(DRAFTS).unwrap())
    };
    let known = told(&mut target, 0, &seats[0]);
    assert_eq!(told(&mut target, 1, &seats[1]), known, "given blocks");
    // Away, and back in another seat and in other blocks.
    let bytes = target.seat_bytes(LENGTH + 1);
    let cards = target.grid.cards.iter().zip(bytes);
    let pages = cards.map(|(card, bytes)| {
        let context = card.runner.context();
        MemoryBuffer::allocate(context, bytes as u64, MemoryKind::HostData).unwrap()
    });
    let pages = pages.collect::<Vec<_>>();
    let places = pages.iter().map(MemoryBuffer::va).collect::<Vec<_>>();
    target.save_seat(1, LENGTH + 1, &places).unwrap();
    target.retire(1).unwrap();
    target.prompt_block(3, &own(5, 700), false).unwrap();
    target.load_seat(2, (LENGTH + 1, false), &places).unwrap();
    assert_eq!(told(&mut target, 2, &seats[1]), known, "away and back");
}

/// **A draft made behind a check before anybody has read it is the one made once the check is read**, to the bit of how sure the
/// head is: behind proposals that are kept, refused ones and a row alone, of seats of which some are short, some choose their
/// positions and some pass from one to the other.
#[test]
#[ignore = "opens /dev/kfd on both RDNA4 cards and needs NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf and its prediction head"]
fn a_draft_behind_a_check_is_the_one_behind_its_answers() {
    // The second time with words that are no number between the planes that share memory.
    for spoiled in [false, true] {
        drafts_behind_checks(spoiled);
    }
}

fn drafts_behind_checks(spoiled: bool) {
    const ROUNDS: usize = 24;
    let lengths = [700, 2030, 5000, 41, 1311];
    let (mut target, _image) = with_head(lengths.len(), 8192);
    let spoiled = spoiled.then(|| Spoiled::over(&mut target, 2));
    let prompts = { lengths.iter().enumerate() }.map(|(seat, &length)| own(seat, length));
    let mut seats = drafting(&mut target, &prompts.collect::<Vec<_>>());
    let every = (0..seats.len()).collect::<Vec<_>>();
    let mut proposed = vec![None::<u32>; seats.len()];
    let (mut kept_whole, mut cut) = (0, 0);
    for round in 0..ROUNDS {
        // Every seat's next token has been read by the head, as a draft leaves it.
        let runs = seats.iter().enumerate();
        let runs = runs.map(|(seat, own)| run_of(seat, own, 1, true));
        let runs = runs.collect::<Vec<_>>();
        let first = target.draft(&runs).unwrap();
        drop(runs);
        if round == 0 {
            proposed = first
                .iter()
                .map(|told| told.tokens.first().copied())
                .collect();
        }
        let mut places = Vec::new();
        let mut asked = Vec::new();
        let mut tokens = Vec::new();
        for (seat, own) in seats.iter().enumerate() {
            lends(&mut target, seat, own.position + 1);
            let guess = match (seat + round) % 4 {
                0 => Some(17 + round as u32),
                1 if seat > 2 => None,
                _ => proposed[seat],
            };
            let run = [Some(own.next), guess].into_iter().flatten();
            let run = run.collect::<Vec<_>>();
            let left = target.readouts(run.len(), 0).unwrap();
            asked.extend(run.iter().enumerate().map(|(at, &token)| StepAsked {
                seat,
                token: StepToken::Given(token),
                ask: StepAsk::Greedy,
                left: Some(left.left().part(at..at + 1)),
            }));
            places.push(left.each());
            tokens.push(run);
        }
        let mut answers = picks(target.verify(&asked, &every).unwrap()).into_iter();
        let mut stays = Vec::new();
        for (seat, run) in tokens.iter().enumerate() {
            let picks = answers.by_ref().take(run.len()).collect::<Vec<_>>();
            let kept = 1 + run[1..]
                .iter()
                .zip(&picks)
                .take_while(|(a, b)| a == b)
                .count();
            kept_whole += usize::from(kept == 2);
            cut += usize::from(kept < run.len());
            stays.push((seat, kept));
            let own = &mut seats[seat];
            let places = &places[seat];
            // The rows of the run that stay but for its last pick, which stands behind them.
            own.owed = (1..kept)
                .map(|at| {
                    (
                        own.position + at,
                        picks[at - 1],
                        Some(places[at - 1].clone()),
                    )
                })
                .collect();
            (own.last, own.next) = (places[kept - 1].clone(), picks[kept - 1]);
            own.position += kept;
        }
        target.keep(&stays).unwrap();
        let mut told = target.drafted_ahead().unwrap();
        told.sort_by_key(|&(seat, _)| seat);
        // (a draft answers its runs in an order of its own)
        let sorted = |target: &NemochonkTarget, ahead: bool| {
            let mut bits = target.head_picks(ahead, seats.len()).unwrap();
            bits.sort_unstable();
            bits
        };
        let bits = sorted(&target, true);
        let runs = seats.iter().enumerate();
        let runs = runs.map(|(seat, own)| run_of(seat, own, 1, true));
        let known = target.draft(&runs.collect::<Vec<_>>()).unwrap();
        assert_eq!(bits, sorted(&target, false), "round {round}");
        let known = known.into_iter().enumerate().collect::<Vec<_>>();
        assert_eq!(told, known, "round {round}");
        proposed = known
            .iter()
            .map(|(_, told)| told.tokens.first().copied())
            .collect();
        seats.iter_mut().for_each(|own| own.owed.clear());
        assert!(target.drafted_ahead().unwrap().is_empty(), "told once");
    }
    println!("diagnostic: {kept_whole} proposals kept, {cut} refused");
    assert!(kept_whole > 0 && cut > 0);
    if let Some(spoiled) = spoiled {
        spoiled.end(&mut target);
    }
}

/// How many scripts a run with uneven depths builds, and what one costs the host.
#[test]
#[ignore = "a diagnostic: opens /dev/kfd on both RDNA4 cards and needs NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf and its prediction head"]
fn uneven_drafts_build_scripts() {
    let (mut target, _image) = with_head(MOST_STEP_SEATS, 4096);
    for seats in [2, 8, 32] {
        let prompts = (0..seats)
            .map(|seat| own(seat, 400 + 11 * seat))
            .collect::<Vec<_>>();
        for _ in 0..2 {
            target.steps.built = Default::default();
            let uneven = |seat: usize, round: usize| (seat * 5 + round * 3) % (DRAFTS + 1);
            let (_, pace) = drafted(&mut target, &prompts, 64, false, uneven);
            let (built, took) = target.steps.built;
            println!(
                "diagnostic: {seats} seats, uneven: {built} scripts built in {} rounds, {:.2} ms each, {:.2} ms a round of {:.2} ms",
                pace.rounds,
                took.as_secs_f64() * 1e3 / built.max(1) as f64,
                took.as_secs_f64() * 1e3 / pace.rounds as f64,
                pace.whole.as_secs_f64() * 1e3 / pace.rounds as f64,
            );
        }
    }
}

/// How fast seats decode by the depth of their drafts, over a text the model goes on with, and where the head ends them. The
/// rounds that every seat is in count, those behind a seat's end do not.
#[test]
#[ignore = "a rate: opens /dev/kfd on both RDNA4 cards and needs NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf and its prediction head"]
fn the_pace_of_drafts() {
    const COUNT: usize = 160;
    let (mut target, _image) = with_head(MOST_STEP_SEATS, 4096);
    for seats in [1, 2, 4, 8, 16, 32] {
        let prompts = (0..seats)
            .map(|seat| own(seat, 400 + 11 * seat))
            .collect::<Vec<_>>();
        let arms = (1..=DRAFTS).map(|depth| (depth, false));
        let arms = arms.chain([(DRAFTS.min(3), true), (DRAFTS, true)]);
        for (depth, ends) in arms.filter(|(depth, _)| seats * (1 + depth) <= MOST_STEP_ROWS) {
            let (_, pace) = drafted(&mut target, &prompts, COUNT, ends, |_, _| depth);
            let tokens = pace.tokens as f64;
            let each = |time: Duration| time.as_secs_f64() * 1e3 / pace.full as f64;
            println!(
                "diagnostic: {seats} seats, {depth} deep, ended by the head {ends}: {:.1} tok/s, {:.2} tokens a round and seat, draft {:.2} ms, verify {:.2} ms, round {:.2} ms",
                tokens / pace.whole.as_secs_f64(),
                tokens / pace.full as f64 / seats as f64,
                each(pace.draft),
                each(pace.whole - pace.draft),
                each(pace.whole),
            );
        }
    }
}

/// What the readouts of a round cost while no seat drafts: rounds that leave none, that leave each row by a copy of its own, and
/// that leave all rows by one copy, in turns, each with the next round queued.
#[test]
#[ignore = "a rate: opens /dev/kfd on both RDNA4 cards and needs NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf and its prediction head"]
fn the_pace_of_rounds_beside_a_resting_head() {
    const ROUNDS: usize = 40;
    const TURNS: usize = 10;
    const ARMS: [&str; 3] = ["none", "each", "together"];
    let (mut target, _image) = with_head(MOST_STEP_SEATS, 4096);
    for seats in [8, 16, 32] {
        let prompts = (0..seats)
            .map(|seat| own(seat, 300 + 11 * seat))
            .collect::<Vec<_>>();
        let first = prompted(&mut target, &prompts, false);
        let mut next = first.iter().map(|(token, _)| *token).collect::<Vec<_>>();
        let mut kept = std::collections::VecDeque::new();
        let mut took = [const { Vec::new() }; ARMS.len()];
        for turn in 0..TURNS * ARMS.len() {
            let arm = match (turn / ARMS.len()) % 2 {
                0 => turn % ARMS.len(),
                _ => ARMS.len() - 1 - turn % ARMS.len(),
            };
            let mut round = |target: &NemochonkTarget, token: &dyn Fn(usize) -> StepToken| {
                let places = match arm {
                    0 => None,
                    // Every other place, so that no two rows lie behind each other.
                    1 => target.readouts(2 * seats, 0),
                    _ => target.readouts(seats, 0),
                };
                let left = places.as_ref().map(Readouts::left);
                let apart = left.map_or(0, |left| left.rows() / seats);
                assert_eq!(apart, arm % 2 * 2 + arm / 2, "too few places are free");
                let rows = (0..seats).map(|seat| StepAsked {
                    seat,
                    token: token(seat),
                    ask: StepAsk::Greedy,
                    left: left.map(|left| left.part(seat * apart..seat * apart + 1)),
                });
                let rows = rows.collect::<Vec<_>>();
                kept.push_back(places);
                // A round that lands has at most one other behind it.
                if kept.len() > 4 {
                    kept.pop_front();
                }
                rows
            };
            let rows = round(&target, &|seat| StepToken::Given(next[seat]));
            let clock = Instant::now();
            target.start(&rows).unwrap();
            for _ in 1..ROUNDS {
                let rows = round(&target, &StepToken::Picked);
                target.start(&rows).unwrap();
                target.finish().unwrap();
            }
            next = picks(target.finish().unwrap().0);
            took[arm].push(clock.elapsed().as_secs_f64() * 1e3 / ROUNDS as f64);
        }
        for (name, took) in ARMS.iter().zip(&mut took) {
            took.sort_by(f64::total_cmp);
            println!(
                "diagnostic: {seats} seats, readouts {name}: median {:.3} ms a round, from {:.3} to {:.3}",
                (took[TURNS / 2 - 1] + took[TURNS / 2]) / 2.,
                took[0],
                took[TURNS - 1],
            );
        }
    }
}

/// The cards' own time of every stage of one drafted round: the head's passes, the verify, and the rows that stay (a diagnostic).
#[test]
#[ignore = "a diagnostic: opens /dev/kfd on both RDNA4 cards and needs NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf and its prediction head"]
fn the_stages_of_drafts() {
    crate::diagnostics::gpu_stamps();
    crate::diagnostics::timing_grid();
    crate::diagnostics::gpu_timeline(0);
    let (mut target, _image) = with_head(MOST_STEP_SEATS, 4096);
    for (seats, depth) in [(1, 3), (8, 1), (16, 1), (16, 2), (32, 1)] {
        let prompts = (0..seats)
            .map(|seat| own(seat, 400 + 11 * seat))
            .collect::<Vec<_>>();
        let (_, pace) = drafted(&mut target, &prompts, 40, false, |seat, round| {
            if (seat, round) == (0, 10) {
                eprintln!("ROUND seats={seats} depth={depth}");
                crate::kernels::restart_gpu_stamps();
            }
            depth
        });
        eprintln!("ENDED seats={seats} depth={depth} rounds={}", pace.rounds);
    }
}
