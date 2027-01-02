// =============================================================================
// File: nano_raw_wide_tests.rs
// Description: Passes of several blocks under the BF16 prompt plan: their bits, their pauses, a sick row and their time.
// Example: cargo test --release -p tenta-backend-nvidia --lib --features nvidia raw_tests::wide -- --ignored
// =============================================================================

//! A lone prompt of more than a block runs as slices of a block that read the experts together. The cut moves no bit, so every
//! test here holds such a pass to the same rows in calls of a block, which are passes of their own.

use super::on_a_card::{
    Prompts, SeatLeft, Seats, TEXTS, free, given_back, ids, open_for, release_for, sealed,
    sealed_release, text,
};
use super::*;
use crate::nano_arena::operators::span_tests as spans;
use crate::nano_attention::POSITIONS;
use std::time::{Duration, Instant};

const BLOCK: usize = 2048;
/// The seats and the positions of each that the tests of the spans ask for, and the copies of their records.
const PLACES: [usize; 3] = [spans::SEATS, spans::WINDOW * POSITIONS, 10];

fn seats(span: NanoSpan) -> Seats {
    Seats {
        span,
        count: PLACES[0],
        window: PLACES[1],
    }
}

/// Calls that end at the multiples of `width`.
fn calls(rows: usize, width: usize) -> Vec<usize> {
    let starts = (0..rows).step_by(width);
    starts.map(|at| width.min(rows - at)).collect()
}

/// A prompt alone, in calls of so many rows, and the passes that it took.
fn reads(seats: &mut Seats, tokens: &[RowToken], cuts: &[usize]) -> (SeatLeft, usize) {
    let before = seats.span.prompt_passes();
    let left = seats.reads(0, tokens, cuts);
    (left, seats.span.prompt_passes() - before)
}

/// A prompt of each length, whole against its blocks: the pick, the scores, the state, and every cached row. `slices` blocks go
/// into one pass.
fn holds_lengths(seats: &mut Seats, tokens: &[RowToken], lengths: &[usize], slices: usize) {
    for &rows in lengths {
        let own = &tokens[..rows];
        let (blocks, count) = reads(seats, own, &calls(rows, BLOCK));
        assert_eq!(count, rows.div_ceil(BLOCK));
        let (whole, count) = reads(seats, own, &[rows]);
        assert_eq!(count, rows.div_ceil(slices * BLOCK), "{rows} rows");
        assert_eq!(whole.apart(&blocks), [""; 0], "{rows} rows");
        // passes that start inside a block
        let (whole, _) = reads(seats, own, &[700, rows - 701, 1]);
        assert_eq!(whole.apart(&blocks), [""; 0], "{rows} rows from 700 on");
    }
}

/// The prompt of [`loses_its_seat`], the state that it keeps, and its rows that are spoiled in turn: the ends of every slice, both
/// sides of the kept state, and the last row.
const ROWS: usize = 7000;
const KEPT: usize = 4128;
const SPOILED: [usize; 9] = [0, 2047, 2048, 4095, 4127, 4128, 6143, 6144, ROWS - 1];

/// **A row that the products do not take loses its own seat alone in a pass of several blocks too**: no pick, no state on any road
/// and no byte of an offered page. In every other turn the pass stands behind each of its steps while a neighbour decodes, whose
/// rows keep their bits. The seat's next life is a whole one.
fn loses_its_seat(seats: &mut Seats) {
    let began = Instant::now();
    let card = Arc::clone(seats.span.card(0).unwrap());
    const ROW: usize = 2 * 3072;
    let values = [f32::INFINITY, f32::NAN, f32::NEG_INFINITY];
    let halves = values.map(|v| vec![tenta_quant::f32_to_fp16(v).to_le_bytes(); ROW / 2]);
    let rows = card.alloc(values.len() * ROW).unwrap();
    rows.write(&halves.concat().concat()).unwrap();
    const UNTOUCHED: u8 = 0xa5;
    let offer = |bytes: usize| {
        let mut page = card.alloc_pinned(bytes).unwrap();
        page.as_mut_slice().fill(UNTOUCHED);
        Arc::new(page)
    };
    let page = offer(seats.span.page_bytes());
    let store = offer(seats.span.seat_bytes(ROWS.div_ceil(POSITIONS)));
    let (sick, other) = (0, 1);
    let prompt = ids(sick, ROWS);
    let (alone, _) = reads(seats, &prompt, &calls(ROWS, BLOCK));
    let begin = |seats: &mut Seats| {
        seats.reads(other, &ids(other, 300), &[300]);
    };
    let step = |seats: &mut Seats, row: usize| {
        let row = SpanRow {
            seat: other,
            position: seats.span.position(other),
            token: SpanToken::Id(5000 + row as u32),
        };
        seats.span.step(&[row]).unwrap()[0]
    };
    begin(seats);
    let decoded: Vec<_> = (0..400).map(|row| step(seats, row)).collect();
    let none = tenta_device::plugin::repr::GreedyPickRepr::of_row(&[f32::NAN]);
    let none = [none.token, none.candidates, none.value, none.reserved];
    for (turn, &row) in SPOILED.iter().enumerate() {
        for budget in [None, Some(Duration::ZERO)] {
            let what = format!("row {row}, {budget:?}");
            let mut spoiled = prompt.clone();
            let at = (turn % values.len() * ROW) as u64;
            spoiled[row] = RowToken::Placed(rows.address() + at);
            begin(seats);
            seats.fresh(sick);
            seats.span.keeps_at(sick, Some(KEPT));
            let chunk = [SeatRows {
                seat: sick,
                tokens: &spoiled,
            }];
            let mut stood = 0;
            while seats.span.prompt(&chunk, &[0], budget).unwrap() {
                assert_eq!(step(seats, stood), decoded[stood], "{what}");
                stood += 1;
            }
            assert_eq!(stood > 100, budget.is_some(), "{what}: stood {stood} times");
            if turn % 2 == 0 {
                assert_eq!(seats.span.prompt_picks().unwrap(), [none], "{what}");
            }
            seats.gives_nothing((sick, ROWS), KEPT, [&page, &store], &what);
            seats.span.settle().unwrap();
            let untouched = |page: &[u8]| page.iter().all(|&byte| byte == UNTOUCHED);
            assert!(
                untouched(page.as_slice()) && untouched(store.as_slice()),
                "{what}"
            );
            assert!(seats.span.stands_whole(other).unwrap());
            assert_eq!(step(seats, stood), decoded[stood], "behind {what}");
        }
        let (left, _) = reads(seats, &prompt, &[ROWS]);
        assert_eq!(left.apart(&alone), [""; 0], "behind row {row}");
    }
    seats.fresh(sick);
    println!("sick rows in {:.1} s", began.elapsed().as_secs_f64());
}

/// **Passes of several blocks over a made file** leave what its blocks alone do, for prompts that end anywhere, go on anywhere and
/// keep a state anywhere, whatever runs while they stand. A failed step ends the span. `passes` are those of each chunk of the
/// long prompts at so many blocks a pass.
fn holds_passes(file: &(Vec<Made>, Sealed), prompts: Prompts, passes: &[(usize, [usize; 8])]) {
    let before = free();
    let Some((span, _)) = open_for(file, prompts, (PLACES, 1)) else {
        return;
    };
    let mut narrow = seats(span);
    let began = Instant::now();
    let long = spans::long(&mut narrow.span, None);
    let beside = spans::beside(&mut narrow.span, None);
    let ended = spans::ended(&mut narrow.span);
    println!("blocks alone in {:.1} s", began.elapsed().as_secs_f64());
    given_back(narrow, before);
    for &(slices, passes) in passes {
        let (span, _) = open_for(file, prompts, (PLACES, slices)).unwrap();
        let mut wide = seats(span);
        let began = Instant::now();
        let mut counts = Vec::new();
        assert!(spans::long(&mut wide.span, Some(&mut counts)) == long);
        assert_eq!(counts, passes);
        for budget in [None, Some(Duration::ZERO), Some(Duration::from_millis(20))] {
            assert!(
                spans::beside(&mut wide.span, budget) == beside,
                "{budget:?}"
            );
        }
        spans::holds_kept(&mut wide.span, &ended);
        let took = began.elapsed().as_secs_f64();
        println!("{slices} blocks a pass in {took:.1} s");
        if prompts == Prompts::Rounded {
            loses_its_seat(&mut wide);
            let lengths = [2049, 4096, 4097, 6145, 16_384, 16_385];
            holds_lengths(&mut wide, &ids(0, 17_000), &lengths, slices);
        }
        spans::fails(&mut wide.span, (slices == 8).then_some(Duration::ZERO));
        let took = began.elapsed().as_secs_f64();
        println!("{slices} blocks a pass, all in {took:.1} s");
        given_back(wide, before);
    }
}

#[test]
#[ignore = "opens card 0 and makes a whole target in its memory (60 GB), three times"]
fn a_wide_rounded_pass_has_the_bits_of_its_blocks() {
    let passes = [(2, [3, 1, 1, 1, 2, 1, 5, 1]), (8, [1, 1, 1, 1, 1, 1, 2, 1])];
    holds_passes(&sealed_release(), Prompts::Rounded, &passes);
}

/// The same of prompts in codes, whose passes go through the same steps.
#[test]
#[ignore = "opens card 0 and makes a whole target in its memory (62 GB), three times"]
fn a_wide_coded_pass_has_the_bits_of_its_blocks() {
    let passes = [(2, [3, 1, 1, 1, 2, 1, 5, 1]), (8, [1, 1, 1, 1, 1, 1, 2, 1])];
    holds_passes(&sealed(Q8_0), Prompts::Coded, &passes);
}

/// The tokens of the longest forced text.
fn longest() -> Option<Vec<RowToken>> {
    let own = TEXTS.iter().max_by_key(|own| own.1)?;
    let ids = text(*own)?;
    Some(ids.into_iter().map(RowToken::Id).collect())
}

/// **The release's own weights over a real text, four blocks a pass**: the bits of its blocks, and a sick row that loses its seat.
#[test]
#[ignore = "opens card 0 and reads NemoChonk Nano's original release, 63 GB"]
fn the_release_runs_several_blocks_a_pass() {
    let Some(tokens) = longest() else {
        skipped!("nothing was compared, the forced texts are not in this tree");
        return;
    };
    let original = tests::read_target("whole/release");
    let before = free();
    let places = [PLACES[0], PLACES[1]];
    let mut seats = seats(release_for(&original, Prompts::Rounded, (places, 4)));
    holds_lengths(&mut seats, &tokens, &[3000, 8192, 12_289, 17_999], 4);
    loses_its_seat(&mut seats);
    given_back(seats, before);
}

/// The seconds from a fresh seat to the pick behind a prompt in calls of so many blocks.
fn timed(seats: &mut Seats, tokens: &[RowToken], blocks: usize) -> f64 {
    seats.span.reset(0).unwrap();
    seats.span.settle().unwrap();
    let began = Instant::now();
    let mut at = 0;
    for rows in calls(tokens.len(), blocks * BLOCK) {
        let chunk = SeatRows {
            seat: 0,
            tokens: &tokens[at..][..rows],
        };
        at += rows;
        let scored: &[usize] = if at == tokens.len() { &[0] } else { &[] };
        assert!(!seats.span.prompt(&[chunk], scored, None).unwrap());
    }
    seats.span.prompt_picks().unwrap();
    began.elapsed().as_secs_f64()
}

/// **What passes of more blocks save**, over the release and a real text: a prompt of 16,384 rows in calls of one block to eight, which
/// take turns. The wait for the card is included and nothing else of a server is.
#[test]
#[ignore = "opens card 0, reads NemoChonk Nano's original release, 63 GB, and takes the time"]
fn the_time_of_several_blocks_a_pass() {
    const ROWS: usize = 16_384;
    const WIDTHS: [usize; 4] = [1, 2, 4, 8];
    const TURNS: usize = 6;
    let Some(tokens) = longest() else {
        skipped!("nothing was timed, the forced texts are not in this tree");
        return;
    };
    let original = tests::read_target("whole/release");
    let places = [PLACES[0], PLACES[1]];
    let mut seats = seats(release_for(&original, Prompts::Rounded, (places, 8)));
    let mut times = WIDTHS.map(|_| Vec::new());
    for turn in 0..=TURNS {
        for place in 0..WIDTHS.len() {
            let own = (turn + place) % WIDTHS.len();
            let took = timed(&mut seats, &tokens[..ROWS], WIDTHS[own]);
            // the first turn warms the card up
            if turn > 0 {
                times[own].push(took);
            }
        }
    }
    for (blocks, times) in WIDTHS.iter().zip(&mut times) {
        let all: Vec<_> = times.iter().map(|took| format!("{took:.3}")).collect();
        times.sort_by(f64::total_cmp);
        let middle = (times[TURNS / 2 - 1] + times[TURNS / 2]) / 2.;
        println!(
            "{blocks} blocks a pass: {middle:.3} s, {:.0} rows a second, of {}",
            ROWS as f64 / middle,
            all.join(" ")
        );
    }
}

/// Where the time of such a prompt goes, kernel by kernel, in calls of one block and of eight. Two events stand around every launch,
/// so the sums are a diagnosis and no rate. Run it alone: the profile stays on in its process.
#[test]
#[ignore = "opens card 0, reads NemoChonk Nano's original release, 63 GB, and profiles the whole process"]
fn the_kernels_of_several_blocks_a_pass() {
    let Some(tokens) = longest() else {
        skipped!("nothing was timed, the forced texts are not in this tree");
        return;
    };
    crate::diagnostics::kernel_profile();
    let original = tests::read_target("whole/release");
    let places = [PLACES[0], PLACES[1]];
    let mut seats = seats(release_for(&original, Prompts::Rounded, (places, 8)));
    for blocks in [1, 8] {
        timed(&mut seats, &tokens[..16_384], blocks);
        crate::driver::profile::reset();
        let took = timed(&mut seats, &tokens[..16_384], blocks);
        let rows = crate::driver::profile::report().unwrap();
        let sum: f64 = rows.iter().map(|row| row.2).sum();
        println!("{blocks} blocks a pass: {took:.3} s, kernels {sum:.0} ms");
        for (name, launches, ms) in rows {
            println!("{blocks} {name} {launches} {ms:.1}");
        }
    }
}
