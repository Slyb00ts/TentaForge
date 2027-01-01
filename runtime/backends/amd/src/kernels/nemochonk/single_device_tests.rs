// =============================================================================
// File: single_device_tests.rs
// Description: Prompts of the original Nano release over one BF16 term on two real cards: a row's own bits, the end of a seat alone, the fixed texts against the exact products, and where a block's time goes.
// Example: TENTA_TEST_MODELS=/models cargo test --release -p tenta-backend-amd --features amd --lib kernels::nemochonk::single_device_tests -- --ignored --nocapture --test-threads=1
// =============================================================================

use super::decode_device_tests::own;
use super::device_tests::{cards, digest};
use super::plan::{Share, routed_picks};
use super::plan_tests::Noise;
use super::prefix_device_tests::Kept;
use super::prompt::SeatPrompt;
use super::release_device_tests::{released_exactly, released_single};
use super::target::{Forward, NemochonkTarget, PairCards};
use super::verify_device_tests::runs_that_stay;
use super::{BLOCK_ROWS, GATES, LATENT_WORDS, STREAM_WORDS};
use crate::kernels::program::Dispatch;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::time::{Duration, Instant};
use tenta_schedule::routed::routed_order;

/// What the launches of blocks that the host leads took, by the part of a layer, and a fault word a test sets.
#[derive(Default)]
pub(super) struct Watch {
    part: Option<(&'static str, Instant)>,
    /// From the start of a part to that of the next one, and how much of it a launch was under way.
    spent: BTreeMap<&'static str, [Duration; 2]>,
    /// The launches so far whose fault words are read, and the launch behind which a word of a card is set: its number, the
    /// card and the row.
    noting: usize,
    strike: Option<(usize, usize, usize)>,
    /// Where a test asks for it, the launches since then.
    trace: Option<Vec<Traced>>,
    /// The launch of the trace that gets a fault, the card, and what it is.
    trial: Option<(usize, usize, Trial)>,
}

/// A launch: the part of the layer, and each card with its products that read activations and those that write some.
type Traced = (&'static str, Vec<(usize, [usize; 2])>);

/// A fault in one launch on one card.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Trial {
    /// The word of this row is set behind the launch.
    Word(usize),
    /// So many words of the launch's rows from the first one on are as large as BF16 holds: their sums pass the largest number, and
    /// the activation makes 256 and 0 of them.
    Rows(usize, usize),
}

impl Watch {
    pub(super) fn begins(&mut self, part: &'static str) {
        self.ends();
        self.part = Some((part, Instant::now()));
    }
    fn ends(&mut self) {
        if let Some((part, began)) = self.part.take() {
            self.spent.entry(part).or_default()[0] += began.elapsed();
        }
    }
    pub(super) fn cards(&mut self, time: Duration) {
        if let Some((part, _)) = self.part {
            self.spent.entry(part).or_default()[1] += time;
        }
    }
    /// Writes a launch down, and answers the fault it is to have and the card.
    pub(super) fn notes(&mut self, cards: Vec<(usize, [usize; 2])>) -> Option<(usize, Trial)> {
        let trace = self.trace.as_mut()?;
        let due = self.trial.filter(|(at, ..)| *at == trace.len());
        trace.push((self.part.map_or("", |(part, _)| part), cards));
        let (_, rank, trial) = due?;
        self.trial = None;
        Some((rank, trial))
    }
    /// The word to set behind this launch. Where the card has no part in it, the next launch gets it.
    pub(super) fn strikes(&mut self, plans: &[(usize, Vec<Dispatch>)]) -> Option<(usize, usize)> {
        let at = self.noting;
        self.noting += 1;
        let due = self
            .strike
            .filter(|(launch, rank, _)| at >= *launch && plans.iter().any(|(of, _)| of == rank));
        let (_, rank, row) = due?;
        self.strike = None;
        Some((rank, row))
    }
}

/// A prompt's last row, and the row of a step behind it, which reads all of the seat's state.
fn answered(target: &mut NemochonkTarget, seat: usize, last: &[f32]) -> [String; 2] {
    let next = target.decode(&[(seat, 900)]).unwrap().remove(0).unwrap();
    [digest(last), digest(&next)]
}

fn prompted(target: &mut NemochonkTarget, seat: usize, tokens: &[u32], most: usize) -> [String; 2] {
    target.reset(seat).unwrap();
    let last = target.prompt_blocks_of(seat, tokens, true, most).unwrap();
    answered(target, seat, &last.unwrap())
}

const LENGTHS: [usize; 3] = [300, 700, 2300];

/// A row over one BF16 term has its own bits: for blocks of any number of rows, in any seat, beside other prompts of a call, behind
/// another prompt of the seat, and with the cards in the other order. An exact prompt in between has the bits of a load that
/// knows nothing of the other products, and so has every step behind it.
#[test]
#[ignore = "opens /dev/kfd on both RDNA4 cards and needs the original safetensors of NemoChonk-Nano-95B-A7B-Preview"]
fn a_bf16_prompt_has_the_bits_of_its_rows_alone() {
    const SHAPE: (usize, usize) = (4, 3072);
    let ids = [0, 1, 2].map(|seat| own(seat, LENGTHS[seat]));
    let all = |target: &mut NemochonkTarget| {
        [0, 1, 2].map(|seat| prompted(target, seat, &ids[seat], 256))
    };
    let exact = all(&mut released_exactly(cards(), SHAPE.0, SHAPE.1));
    let mut known = None;
    for turned in [false, true] {
        let mut order = cards();
        if turned {
            order.reverse();
        }
        let mut target = released_single(order, SHAPE, false);
        let single = all(&mut target);
        let states = [0, 1].map(|seat| target.state_digests(seat).unwrap());
        target.prompt_in_bf16(false);
        assert!(all(&mut target) == exact, "turned {turned}: exact");
        target.prompt_in_bf16(true);
        assert!(all(&mut target) == single, "turned {turned}: behind exact");
        assert!(
            (0..3).all(|at| single[at] != exact[at]),
            "nothing was rounded"
        );
        let known = known.get_or_insert_with(|| (single.clone(), states.clone()));
        assert!(known.0 == single, "turned {turned}");
        // The states lie by cards, and the same heads are on the first and the second one in either order.
        assert!(known.1 == states, "turned {turned}: a state");
        for (at, cuts) in [(0, &[1, 7][..]), (1, &[64, 128, 255]), (2, &[255])] {
            for &most in cuts {
                let found = prompted(&mut target, 3, &ids[at], most);
                assert!(found == single[at], "{} by {most}", LENGTHS[at]);
            }
        }
        for seats in [[3, 1, 0], [2, 0, 3]] {
            for seat in seats {
                target.reset(seat).unwrap();
            }
            let runs = [0, 1, 2].map(|at| run(seats[at], &ids[at]));
            let rows = target.prompt(&runs, None).unwrap().unwrap();
            for (at, row) in rows.into_iter().enumerate() {
                let found = answered(&mut target, seats[at], &row.unwrap());
                assert!(found == single[at], "{at} in a call over {seats:?}");
            }
        }
        println!("turned {turned}: {} launches", target.grid.watch.noting);
    }
}

fn run(seat: usize, tokens: &[u32]) -> SeatPrompt<'_> {
    SeatPrompt {
        seat,
        tokens,
        last: true,
        left: None,
        before: None,
        kept: None,
    }
}

/// Rows of drafts behind a prompt over one BF16 term are the steps behind it.
#[test]
#[ignore = "opens /dev/kfd on both RDNA4 cards and needs the original safetensors of NemoChonk-Nano-95B-A7B-Preview"]
fn rows_behind_a_bf16_prompt_that_stay_are_as_many_steps() {
    runs_that_stay(released_single(cards(), (32, 3072), true));
}

/// A fault word ends its seat and nothing else, whichever launch of whichever block finds it on whichever card, and so does a
/// state that is no number, which the output product of the next block meets behind a write of the state. The others of the call
/// and a shared prefix keep their bits. The seat gives nothing away, and once it is emptied it is as good as new. Under the
/// exact plan such a state still ends the target.
#[test]
#[ignore = "opens /dev/kfd on both RDNA4 cards and needs the original safetensors of NemoChonk-Nano-95B-A7B-Preview"]
fn a_noted_row_ends_its_seat_alone() {
    const SHARED: usize = 512;
    let mut target = released_single(cards(), (4, 3072), false);
    // A seat has its record before it takes a prefix.
    assert!(target.acquire(0).unwrap());
    let prefix = own(5, SHARED);
    target.prompt_block(3, &prefix, false).unwrap();
    let kept = Kept::of(&mut target, 3);
    let ids = [0, 1, 2].map(|seat| own(seat, 640));
    let begin = |target: &mut NemochonkTarget| {
        kept.begins(target, 0);
        for seat in [1, 2] {
            target.reset(seat).unwrap();
            target.prompt_block(seat, &ids[seat][..70], false).unwrap();
        }
    };
    let call = |target: &mut NemochonkTarget| {
        let runs =
            [0, 1, 2].map(|seat| run(seat, if seat == 0 { &ids[0] } else { &ids[seat][70..] }));
        target.prompt(&runs, None).unwrap().unwrap()
    };
    begin(&mut target);
    let before = target.grid.watch.noting;
    let rows = call(&mut target);
    let launches = target.grid.watch.noting - before;
    let known = [0, 1, 2].map(|seat| answered(&mut target, seat, rows[seat].as_ref().unwrap()));
    // The blocks of a call are of one seat each, three of every one here.
    let places = [
        0,
        1,
        launches / 9 - 1,
        launches / 2,
        launches - launches / 9,
        launches - 1,
    ];
    let struck = places
        .iter()
        .flat_map(|&at| [0, 1].map(|rank| Some((at, rank))));
    for struck in struck.chain([None, None]).enumerate() {
        let (case, struck) = struck;
        begin(&mut target);
        let asked = match struck {
            Some((at, rank)) => {
                let at = target.grid.watch.noting + at;
                target.grid.watch.strike = Some((at, rank, 69));
                None
            }
            None => {
                let ill = case % 3;
                target.spoil(case % 2, ill).unwrap();
                Some(ill)
            }
        };
        let rows = call(&mut target);
        let ended = (0..3)
            .filter(|&seat| target.ended(seat))
            .collect::<Vec<_>>();
        if struck.is_some_and(|(at, rank)| at == launches - 1 && rank == 1) {
            // The last launch of all is the first card's alone, and no other one comes behind it.
            assert!(ended.is_empty() && target.grid.watch.strike.take().is_some());
            continue;
        }
        let [ill] = ended[..] else {
            panic!("case {case}: {ended:?} ended")
        };
        assert!(asked.is_none_or(|asked| asked == ill), "case {case}");
        assert!(!target.failed() && rows[ill].is_none());
        assert!(target.decode(&[(ill, 1)]).unwrap()[0].is_none());
        // All three stand at the end of a block of positions, where a seat that goes on can be kept.
        for seat in 0..3 {
            let kept = target.admit_shared(seat, target.position(seat));
            assert_eq!(kept.is_err(), seat == ill, "case {case}: seat {seat}");
        }
        assert!(target.share_prefix(ill, target.position(ill)).is_err());
        for seat in (0..3).filter(|&seat| seat != ill) {
            let found = answered(&mut target, seat, rows[seat].as_ref().unwrap());
            assert!(
                found == known[seat],
                "case {case}: seat {seat} beside {ill}"
            );
        }
        // The ill seat again, with the prefix where it had that one.
        begin(&mut target);
        let (first, seat) = (if ill == 0 { 0 } else { 70 }, ill);
        let last = target
            .prompt_block(seat, &ids[seat][first..], true)
            .unwrap();
        let found = answered(&mut target, seat, &last.unwrap());
        assert!(found == known[seat], "case {case}: seat {seat} again");
        println!("case {case}, {struck:?}: seat {ill} ended alone");
    }
    // The exact products have no fault words: the same state ends the target.
    begin(&mut target);
    target.prompt_in_bf16(false);
    target.spoil(0, 1).unwrap();
    assert!(target.prompt(&[run(1, &ids[1][70..])], None).is_err() && target.failed());
}

/// A card that fails to drop its answers behind a noted row is no fault of the seat: the target ends and says why, also where the card
/// in front of it has dropped its own.
#[test]
#[ignore = "opens /dev/kfd on both RDNA4 cards and needs the original safetensors of NemoChonk-Nano-95B-A7B-Preview"]
fn answers_that_cannot_be_dropped_end_the_target() {
    let ids = own(0, 90);
    for stuck in [1, 0] {
        let mut target = released_single(cards(), (2, 1024), false);
        // With both cards in order the same fault ends the seat alone, and the next one is well.
        let known = prompted(&mut target, 1, &ids, 256);
        let at = target.grid.watch.noting + 3;
        target.grid.watch.strike = Some((at, 0, 5));
        let rows = target.prompt(&[run(0, &ids)], None).unwrap().unwrap();
        assert!(rows[0].is_none() && target.ended(0) && !target.failed());
        assert!(prompted(&mut target, 1, &ids, 256) == known);
        target.reset(0).unwrap();
        target.grid.cards_mut()[stuck].stuck = true;
        let at = target.grid.watch.noting + 3;
        target.grid.watch.strike = Some((at, 0, 5));
        let why = target.prompt(&[run(0, &ids)], None).err();
        let why = why.unwrap_or_else(|| panic!("card {stuck}: taken for a fault of the seat"));
        assert!(why.to_string().contains("keeps its answers"), "{why}");
        assert!(target.failed() && !target.grid.noted);
        // What the card in front of it has dropped is gone, and nothing else runs on the target.
        let dropped = |rank: usize| {
            let [_, copied] = target.grid.answers(rank).unwrap();
            copied.iter().all(|&word| f32::from_bits(word).is_nan())
        };
        assert_eq!([0, 1].map(dropped), [stuck == 1, false]);
        assert!(target.prompt(&[run(1, &ids)], None).is_err());
        println!("card {stuck} keeps its answers: {why}");
    }
}

/// The marks of a card's staged answers in front of a launch are all there, and the host's copies are no numbers.
fn nothing_answered(target: &NemochonkTarget) {
    for rank in 0..2 {
        let [staged, copied] = target.grid.answers(rank).unwrap();
        assert!(staged.iter().all(|&word| word == PairCards::MARK));
        assert!(copied.iter().all(|&word| f32::from_bits(word).is_nan()));
    }
}

/// An up product that notes a row on either card, by a word a test sets or by sums that the activation would hide, is the last
/// launch of its block: no down product starts on any card. The seat has ended and gives nothing away, its neighbour in the call
/// keeps its bits, and so does the seat once it is emptied.
#[test]
#[ignore = "opens /dev/kfd on both RDNA4 cards and needs the original safetensors of NemoChonk-Nano-95B-A7B-Preview"]
fn no_down_starts_behind_a_noted_up_of_either_card() {
    let mut target = released_single(cards(), (2, 3072), false);
    let ids = [0, 1].map(|seat| own(seat, 300));
    let known = [0, 1].map(|seat| prompted(&mut target, seat, &ids[seat], 256));
    let alone = |target: &mut NemochonkTarget| {
        target.reset(0).unwrap();
        target.grid.watch.trace = Some(Vec::new());
        let row = target.prompt(&[run(0, &ids[0])], None).unwrap().unwrap();
        (row[0].is_some(), target.grid.watch.trace.take().unwrap())
    };
    let (whole, trace) = alone(&mut target);
    assert!(whole);
    let (mut cases, mut shared) = (Vec::new(), 0);
    for (part, rank) in [("dense", 0), ("routed", 0), ("routed", 1)] {
        let ups = trace.iter().enumerate().filter_map(|(at, (of, cards))| {
            let mut cards = cards.iter();
            let own = cards.find(|(card, own)| *card == rank && own[1] > 0)?;
            (*of == part).then_some((at, own.1[1]))
        });
        let ups = ups.collect::<Vec<_>>();
        let width = if part == "dense" { 3072 } else { 768 };
        for (at, _) in [ups[0], ups[ups.len() - 1]] {
            cases.extend([Trial::Word(5), Trial::Rows(5 * width, width)].map(|of| (at, rank, of)));
        }
        // The first row of the card's part of the shared pair beside experts, in a block of 256.
        let mut both = ups[..ups.len() / 2].iter().filter(|(_, count)| *count == 2);
        if let Some((at, _)) = both.next() {
            cases.push((*at, rank, Trial::Rows(256 * 768, 3072)));
            shared += 1;
        }
    }
    assert!(shared > 0);
    for (at, rank, trial) in cases {
        target.grid.watch.trial = Some((at, rank, trial));
        let (whole, ran) = alone(&mut target);
        let case = format!("launch {at}, card {rank}, {trial:?}");
        assert!(!whole && target.ended(0) && !target.failed(), "{case}");
        assert_eq!(ran.len(), at + 1, "{case}");
        nothing_answered(&target);
        assert!(target.decode(&[(0, 1)]).unwrap()[0].is_none(), "{case}");
        assert!(target.share_prefix(0, target.position(0)).is_err());
        // The same in a call of two seats, whose blocks take turns.
        for seat in [0, 1] {
            target.reset(seat).unwrap();
        }
        target.grid.watch.trace = Some(Vec::new());
        target.grid.watch.trial = Some((at, rank, trial));
        let runs = [0, 1].map(|seat| run(seat, &ids[seat]));
        let rows = target.prompt(&runs, None).unwrap().unwrap();
        target.grid.watch.trace = None;
        let ill = usize::from(target.ended(1));
        assert!(target.ended(ill) && !target.ended(1 - ill), "{case}");
        assert!(rows[ill].is_none() && !target.failed(), "{case}");
        let well = answered(&mut target, 1 - ill, rows[1 - ill].as_ref().unwrap());
        assert!(well == known[1 - ill], "{case}: beside seat {ill}");
        let again = prompted(&mut target, ill, &ids[ill], 256);
        assert!(again == known[ill], "{case}: seat {ill} again");
        println!("{case}: nothing started behind it, seat {ill} of two ended alone");
    }
    for pair in trace.windows(2) {
        // What a card writes, the next launch reads.
        for (rank, [_, writes]) in &pair[0].1 {
            let mut next = pair[1].1.iter();
            let reads = next.find(|(of, _)| of == rank).map_or(0, |(_, own)| own[0]);
            assert_eq!(reads, *writes, "{pair:?}");
        }
    }
}

/// A block whose picks are all on the first card and need two waves of the real experts: the second wave's ups run beside the first
/// one's downs, its downs behind the words of those, and a fault of either card or wave is the last launch.
#[test]
#[ignore = "opens /dev/kfd on both RDNA4 cards and needs the original safetensors of NemoChonk-Nano-95B-A7B-Preview"]
fn a_second_wave_waits_for_its_own_fault_words() {
    let mut target = released_single(cards(), (1, 3072), false);
    let NemochonkTarget { grid, layers, .. } = &mut target;
    let mut routed = layers.iter().filter_map(|layer| match &layer.forward {
        Forward::Routed(layer) => Some(layer),
        _ => None,
    });
    let layer = routed.next().unwrap();
    // 2,560 picks of the first card's experts: as many as can have seventeen rows, which take two tiles, and
    // one or two rows for the others.
    let mut left = layer.experts.iter().enumerate();
    let mut left = left
        .by_ref()
        .filter_map(|(id, pair)| (pair.up.rank == 0).then_some((1, id as u32)))
        .collect::<Vec<_>>();
    let more = BLOCK_ROWS * GATES - left.len();
    let (full, rest) = left.split_at_mut(more / 16);
    full.iter_mut().for_each(|(rows, _)| *rows = 17);
    rest[..more % 16].iter_mut().for_each(|(rows, _)| *rows = 2);
    let mut ids = Vec::new();
    for _ in 0..BLOCK_ROWS {
        left.sort_unstable_by(|a, b| b.cmp(a));
        let mut own = left[..GATES].iter_mut();
        let mut own = own
            .by_ref()
            .map(|(rows, id)| {
                assert!(*rows > 0);
                *rows -= 1;
                *id
            })
            .collect::<Vec<_>>();
        own.sort_unstable();
        ids.extend(own);
    }
    let order = routed_order(&ids, GATES, layer.experts.len(), 32).unwrap();
    let half = BLOCK_ROWS / 2;
    let shares = [0..half, half..BLOCK_ROWS];
    let shares = shares.into_iter().zip(&layer.shared);
    let shares = shares.map(|(rows, &pair)| Share { rows, pair });
    let shares = shares.collect::<Vec<_>>();
    let buffers = [0, 1].map(|rank: usize| grid.cards_mut()[rank].buffers());
    let picks = routed_picks(BLOCK_ROWS, &order, &shares, &layer.experts, &buffers).unwrap();
    let rows = Noise(0x3a).row(BLOCK_ROWS * LATENT_WORDS + half * STREAM_WORDS, 1.);
    let mut go = |trial: Option<(usize, usize, Trial)>| {
        for rank in 0..2 {
            grid.give(rank, 0, &rows).unwrap();
        }
        grid.mark().unwrap();
        grid.watch.trace = Some(Vec::new());
        grid.watch.trial = trial;
        let done = grid.picked(&picks);
        let trace = grid.watch.trace.take().unwrap();
        let trace = trace.into_iter().map(|(_, cards)| cards);
        let answers = [0, 1].map(|rank| grid.answers(rank).unwrap());
        (done.is_ok(), trace.collect::<Vec<_>>(), answers)
    };
    let (done, trace, known) = go(None);
    // Of each card the products that read activations and those that write some: the shared pair and the experts.
    let waves = [
        vec![(0, [0, 2]), (1, [0, 1])],
        vec![(0, [2, 1]), (1, [1, 0])],
        vec![(0, [1, 0])],
    ];
    assert!(done && trace == waves, "{trace:?}");
    let used = [0, 1].map(|rank: usize| picks[rank].used);
    for rank in 0..2 {
        let [staged, copied] = &known[rank];
        assert!(copied[..used[rank]] == staged[..used[rank]]);
        assert!(!staged[..used[rank]].contains(&PairCards::MARK));
    }
    let latent = Trial::Rows(5 * LATENT_WORDS, LATENT_WORDS);
    let shared = Trial::Rows(BLOCK_ROWS * LATENT_WORDS, STREAM_WORDS);
    for (at, rank, trial) in [
        (0, 0, latent),
        (0, 0, shared),
        (0, 1, shared),
        (0, 1, Trial::Word(200)),
        (1, 0, Trial::Word(200)),
        (1, 1, Trial::Word(200)),
    ] {
        let case = format!("launch {at}, card {rank}, {trial:?}");
        let (done, ran, answers) = go(Some((at, rank, trial)));
        assert!(!done && ran == waves[..=at], "{case}: {ran:?}");
        for (rank, [staged, copied]) in answers.iter().enumerate() {
            assert!(copied.iter().all(|&word| f32::from_bits(word).is_nan()));
            let last = &staged[used[rank] - LATENT_WORDS..used[rank]];
            let marked = last.iter().all(|&word| word == PairCards::MARK);
            assert_eq!(marked, at == 0 || rank == 0, "{case}: card {rank}");
            assert!(at > 0 || staged.iter().all(|&word| word == PairCards::MARK));
        }
        println!("{case}: {} of 3 launches ran", at + 1);
    }
    let (done, trace, again) = go(None);
    assert!(done && trace == waves);
    for rank in 0..2 {
        assert!(again[rank][1][..used[rank]] == known[rank][1][..used[rank]]);
    }
}

/// The fixed texts of `evidence/TF-P02-142/apple-release-fp16-20270101.md`: eight ordinary cells, then nine of code. A cell is a
/// name, the tokens of the prompt, and the tokens that are scored.
const TEXTS: [(&str, usize, usize); 17] = [
    ("readme", 512, 511),
    ("english", 1024, 512),
    ("english", 3001, 512),
    ("english", 8192, 512),
    ("rust", 4096, 512),
    ("tools", 5000, 512),
    ("polish", 2048, 512),
    ("repeat", 1024, 256),
    ("c-python", 4096, 512),
    ("c-shell", 6144, 512),
    ("c-web", 8192, 512),
    ("code", 8192, 512),
    ("c-jslib", 10_240, 512),
    ("c-c", 12_288, 512),
    ("c-cpp", 16_384, 512),
    ("c-metal", 20_480, 512),
    ("c-rustlong", 27_648, 512),
];
const ORDINARY: usize = 8;
const TEXTS_HASH: &str = "cf4faecd0aaa931df250fadce91c8573e738cd3544b0b05d6565700096dd6009";

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

/// The token numbers of every cell, from `<name>.ids` in one of the directories that `TENTA_TEST_TEXTS` names.
fn texts() -> Vec<Vec<u32>> {
    let paths = std::env::var_os("TENTA_TEST_TEXTS").expect("the directories of the texts");
    let (mut all, mut list) = (Vec::new(), Vec::new());
    for (at, (name, prompt, scored)) in TEXTS.into_iter().enumerate() {
        let file = std::env::split_paths(&paths).map(|path| path.join(format!("{name}.ids")));
        let file = { file }.find(|file| file.is_file()).expect(name);
        let text = std::fs::read_to_string(file).unwrap();
        let ids = text.trim().split(',').take(prompt + scored);
        let ids = ids.collect::<Vec<_>>();
        assert_eq!(ids.len(), prompt + scored, "{name}");
        let hash = hex(&Sha256::digest(ids.join(",")));
        let suite = ["ordinary", "code"][usize::from(at >= ORDINARY)];
        list.push(format!(
            "[\"{suite}\",\"{name}\",{prompt},{scored},\"{hash}\"]"
        ));
        all.push(ids.iter().map(|id| id.parse().unwrap()).collect());
    }
    let hash = Sha256::digest(format!("[{}]", list.join(",")));
    assert_eq!(hex(&hash), TEXTS_HASH, "other texts");
    all
}

/// How a row did on the token that follows: its cost in nats, the likeliest token, and how far the next one lies behind.
#[derive(Clone, Copy)]
struct Scored {
    cost: f64,
    best: usize,
    margin: f32,
}

fn scored(row: &[f32], next: u32) -> Scored {
    let mut best = 0;
    for (at, value) in row.iter().enumerate() {
        if *value > row[best] {
            best = at;
        }
    }
    let peak = f64::from(row[best]);
    let others = row.iter().enumerate().filter(|(at, _)| *at != best);
    let second = others.map(|(_, value)| *value).fold(f32::MIN, f32::max);
    let mass = row.iter().map(|&value| (f64::from(value) - peak).exp());
    let cost = mass.sum::<f64>().ln() + peak - f64::from(row[next as usize]);
    assert!(cost.is_finite());
    Scored {
        cost,
        best,
        margin: row[best] - second,
    }
}

/// Every cell's rows: the prompt's last one, then those of exact steps that are given the text.
fn costs(target: &mut NemochonkTarget, cells: &[(usize, &[u32])]) -> Vec<Vec<Scored>> {
    let mut all = Vec::new();
    for (seat, (prompt, ids)) in cells.iter().enumerate() {
        target.reset(seat).unwrap();
        let last = target.prompt_block(seat, &ids[..*prompt], true).unwrap();
        all.push(vec![scored(&last.unwrap(), ids[*prompt])]);
    }
    for step in 0.. {
        let going = cells.iter().enumerate();
        let going = going.filter(|(_, (prompt, ids))| prompt + step + 1 < ids.len());
        let asked = going.map(|(seat, (prompt, ids))| (seat, ids[prompt + step]));
        let asked = asked.collect::<Vec<_>>();
        if asked.is_empty() {
            break;
        }
        let rows = target.decode(&asked).unwrap();
        let found = std::thread::scope(|scope| {
            let own = asked.iter().zip(&rows).map(|(&(seat, _), row)| {
                let (prompt, ids) = cells[seat];
                let next = ids[prompt + step + 1];
                scope.spawn(move || (seat, scored(row.as_ref().unwrap(), next)))
            });
            let own = own.collect::<Vec<_>>().into_iter();
            own.map(|one| one.join().unwrap()).collect::<Vec<_>>()
        });
        for (seat, one) in found {
            all[seat].push(one);
        }
    }
    all
}

/// The contract's guard: on each of the two fixed sets the prompt over one BF16 term costs at most 0.5 % more nats than the exact one.
/// The steps behind either prompt are exact.
#[test]
#[ignore = "opens /dev/kfd on both RDNA4 cards and needs the original safetensors of NemoChonk-Nano-95B-A7B-Preview and TENTA_TEST_TEXTS"]
fn the_fixed_texts_cost_no_more_behind_a_bf16_prompt() {
    let texts = texts();
    let mut target = released_single(cards(), (12, 32_768), false);
    let cells = TEXTS.iter().zip(&texts);
    let cells = cells.map(|((_, prompt, _), ids)| (*prompt, ids.as_slice()));
    let cells = cells.collect::<Vec<_>>();
    let mut sides = [Vec::new(), Vec::new()];
    for part in [&cells[..12], &cells[12..]] {
        for (single, side) in [false, true].into_iter().zip(&mut sides) {
            let clock = Instant::now();
            target.prompt_in_bf16(single);
            side.extend(costs(&mut target, part));
            eprintln!("bf16 {single}: {:.0} s", clock.elapsed().as_secs_f64());
        }
        // What the second part needs, the first one's seats hold.
        for seat in 0..12 {
            target.reset(seat).unwrap();
        }
    }
    let [exact, single] = &sides;
    println!(
        "| Text / prefix | S | E NLL | B NLL | change | E hits | B hits | Changes | Margin | First / E / B |"
    );
    let mut sums = [[0.; 2]; 2];
    for (at, (name, prompt, count)) in TEXTS.into_iter().enumerate() {
        let (exact, single) = (&exact[at], &single[at]);
        assert_eq!([exact.len(), single.len()], [count; 2], "{name}");
        let next = |row: usize| texts[at][prompt + row] as usize;
        let cost = [exact, single].map(|side| side.iter().map(|row| row.cost).sum::<f64>());
        let hits = [exact, single].map(|side| {
            let own = side.iter().enumerate();
            own.filter(|(row, one)| one.best == next(*row)).count()
        });
        let other = exact.iter().zip(single).enumerate();
        let other = other.filter(|(_, (e, b))| e.best != b.best);
        let other = other.collect::<Vec<_>>();
        let margin = other.iter().map(|(_, (e, _))| e.margin).fold(0., f32::max);
        let first = other.first().map_or("—".to_owned(), |(row, (e, b))| {
            format!("{} / {} / {}", prompt + row, e.best, b.best)
        });
        println!(
            "| {name} / {prompt} | {count} | {:.4} | {:.4} | {:+.3}% | {} | {} | {} | {margin:.4} | {first} |",
            cost[0],
            cost[1],
            (cost[1] / cost[0] - 1.) * 100.,
            hits[0],
            hits[1],
            other.len()
        );
        for (sum, cost) in sums[usize::from(at >= ORDINARY)].iter_mut().zip(cost) {
            *sum += cost;
        }
    }
    for (set, [exact, single]) in ["Ordinary", "Code"].into_iter().zip(sums) {
        let change = (single / exact - 1.) * 100.;
        println!("| {set} | | {exact:.4} | {single:.4} | {change:+.3}% |");
    }
    for [exact, single] in sums {
        assert!(single <= exact * 1.005, "{single} nats behind {exact}");
    }
}

/// Where the time of full blocks goes, exact and over one BF16 term in turns. A diagnostic, not a benchmark: no server is involved.
#[test]
#[ignore = "a rate: opens /dev/kfd on both RDNA4 cards and needs the original safetensors of NemoChonk-Nano-95B-A7B-Preview"]
fn the_parts_of_a_block() {
    const BLOCKS: usize = 4;
    let mut target = released_single(cards(), (2, 4096), false);
    let median = |times: &mut Vec<f64>| {
        times.sort_by(f64::total_cmp);
        times[times.len() / 2]
    };
    for rows in [64, 96, 112, 128, 256] {
        let ids = own(0, rows * BLOCKS);
        let mut all: BTreeMap<(bool, &str), [Vec<f64>; 2]> = BTreeMap::new();
        for round in 0..7 {
            for single in [round % 2 == 0, round % 2 != 0] {
                target.prompt_in_bf16(single);
                target.reset(0).unwrap();
                target.grid.watch.spent.clear();
                let clock = Instant::now();
                target.prompt_blocks_of(0, &ids, false, rows).unwrap();
                let whole = clock.elapsed();
                target.grid.watch.ends();
                let spent = std::mem::take(&mut target.grid.watch.spent);
                let launched = spent.values().map(|time| time[1]).sum();
                let parts = spent.into_iter().chain([("whole", [whole, launched])]);
                // The first round warms up.
                for (part, times) in parts.filter(|_| round > 0) {
                    let of = all.entry((single, part)).or_default();
                    for (of, time) in of.iter_mut().zip(times) {
                        of.push(time.as_secs_f64() * 1e3 / BLOCKS as f64);
                    }
                }
            }
        }
        for ((single, part), mut times) in all {
            let least = times[0].iter().copied().fold(f64::MAX, f64::min);
            let most = times[0].iter().copied().fold(0., f64::max);
            let [all, cards] = times.each_mut().map(median);
            println!(
                "{rows} rows, bf16 {single}, {part}: {all:.2} ms a block ({least:.2} to {most:.2}), launches {cards:.2}, beside them {:.2}",
                all - cards
            );
        }
    }
}
