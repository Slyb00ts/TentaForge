// =============================================================================
// File: block_device_tests.rs
// Description: The NemoChonk prompt blocks on the integer matrix unit over a loaded target: the same bits under every cut, and close to the exact products.
// Example: cargo test --release -p tenta-backend-amd --features amd --lib kernels::nemochonk::block_device_tests -- --ignored --nocapture --test-threads=1
// =============================================================================

use super::block::UNIT_ROWS;
use super::device_tests::{SEAT, digest, loaded_over, loaded_under, story};
use super::matrix::CodeWidth;
use super::step::MOST_STEP_SEATS;
use super::target::NemochonkTarget;
use std::time::Instant;

pub(super) const UNIT_FILE: &str = "whole/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf";
/// Its projections are `Q8_0` and `Q6_K`, its experts MXFP4, `IQ3_S` and `IQ3_XXS`, and four index keys BF16.
const MIXED_FILE: &str = "whole/NemoChonk-Nano-95B-A7B-Preview-UD-Q3_K_XL.gguf";
/// Its projections are `Q8_0`, `Q6_K`, `Q5_K`, `Q4_K` and `IQ4_XS`, and its experts `IQ2_XXS`, `IQ2_XS`, `IQ2_S` and
/// `IQ1_S`. Its exact prompt goes token by token.
pub(super) const SMALL_FILE: &str = "whole/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf";

fn on_units(file: &str, positions: usize) -> NemochonkTarget {
    let (target, _) = loaded_over(file, usize::MAX, true, (1, positions));
    assert!(target.codes_prompt(), "the file or the cards take no units");
    target
}

/// The natural logarithms of a row's softmax.
fn log_shares(row: &[f32]) -> Vec<f64> {
    let peak = row.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
    let mass = row.iter().map(|&v| f64::from(v - peak).exp()).sum::<f64>();
    let shares = row.iter().map(|&v| f64::from(v - peak) - mass.ln());
    shares.collect()
}

/// The nats that the shares of a row lie from those of another one.
pub(super) fn apart(row: &[f32], other: &[f32]) -> f64 {
    let (row, other) = (log_shares(row), log_shares(other));
    let distance = row.iter().zip(&other).map(|(a, b)| a.exp() * (a - b));
    distance.sum()
}

/// The last rows of the exact products over prompts of these lengths. A target on the units cannot say them, since its
/// experts' downs may lie by their columns.
fn exact_rows<const N: usize>(file: &str, positions: usize, lengths: [usize; N]) -> [Vec<f32>; N] {
    let (mut target, _) = loaded_over(file, usize::MAX, false, (1, positions));
    lengths.map(|length| {
        target.reset(0).unwrap();
        let row = target.prompt_block(0, &story(length), true);
        row.unwrap().unwrap()
    })
}

/// The prompt of `length` tokens in one go and under every other cut has one answer and leaves one seat, and the answer is
/// near the `exact` one.
fn cut_alike(
    target: &mut NemochonkTarget,
    (length, exact): (usize, &[f32]),
    cuts: &[(usize, &[usize])],
) {
    let ids = story(length);
    let mut known = None;
    for &(most, ends) in [(UNIT_ROWS, &[][..]), (UNIT_ROWS, &[])].iter().chain(cuts) {
        target.reset(0).unwrap();
        let clock = Instant::now();
        let (mut first, mut row) = (0, None);
        for &end in ends.iter().chain([&length]) {
            let last = end == length;
            let part = target.prompt_blocks_of(0, &ids[first..end], last, most);
            row = part.unwrap();
            first = end;
        }
        let took = clock.elapsed().as_secs_f64();
        let row = row.unwrap();
        let seen = (digest(&row), target.state_digests(0).unwrap());
        eprintln!(
            "units: {length} tokens in blocks of {most} cut at {ends:?}: {} and {:.1} tokens a second (diagnostic)",
            &seen.0[..16],
            length as f64 / took
        );
        let (known, _) = known.get_or_insert_with(|| (seen.clone(), row));
        assert_eq!(
            *known, seen,
            "{length} tokens in blocks of {most} cut at {ends:?}"
        );
    }
    let (_, coded) = known.unwrap();
    let distance = apart(exact, &coded);
    eprintln!("units: {length} tokens: {distance:.6} nats from the exact products");
    assert!(distance < 0.1, "{length} tokens: {distance}");
}

/// Prompts whose rows see all of their positions.
#[test]
#[ignore = "opens /dev/kfd on both RDNA4 cards and needs NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"]
fn a_block_on_the_units_does_not_depend_on_its_cut() {
    // The second card has rows of its own from the 33rd one on.
    let lengths = [39, 1024, 1792];
    let exact = exact_rows(UNIT_FILE, SEAT, lengths);
    let mut target = on_units(UNIT_FILE, SEAT);
    for (length, exact) in lengths.into_iter().zip(&exact) {
        let cuts = [
            (100, &[][..]),
            (UNIT_ROWS, &[17, length - 1]),
            (1024, &[length / 2]),
        ];
        cut_alike(&mut target, (length, exact), &cuts);
    }
}

/// Prompts whose later rows see what the index chooses for them, cut before, at and behind the first of them.
#[test]
#[ignore = "opens /dev/kfd on both RDNA4 cards and needs NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"]
fn a_block_that_chooses_does_not_depend_on_its_cut() {
    let [short, long] = exact_rows(UNIT_FILE, 6000, [2049, 5003]);
    let mut target = on_units(UNIT_FILE, 6000);
    let cuts = [(1024, &[2048][..]), (2048, &[]), (300, &[1])];
    cut_alike(&mut target, (2049, &short), &cuts);
    cut_alike(
        &mut target,
        (5003, &long),
        &[
            (100, &[]),
            (1024, &[]),
            (2048, &[]),
            (UNIT_ROWS, &[2047, 2050, 5002]),
            (777, &[3000]),
        ],
    );
    assert!(target.wide(), "no block was wide");
}

/// Seats have the memory of the wide blocks as soon as they are short of it, and the prompts then run in blocks of
/// [`UNIT_ROWS`] with the same bits.
#[test]
#[ignore = "opens /dev/kfd on both RDNA4 cards and needs NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"]
fn seats_take_the_memory_of_the_wide_blocks() {
    const LENGTH: usize = 5003;
    // Too little for every seat, also with nothing lent.
    const BUDGET: u64 = 520 << 20;
    let shape = (MOST_STEP_SEATS, 6144);
    let (mut target, _) = loaded_under(UNIT_FILE, usize::MAX, true, shape, Some(BUDGET));
    let ids = story(LENGTH);
    let seen = |target: &mut NemochonkTarget| {
        target.reset(0).unwrap();
        let row = target.prompt_block(0, &ids, true).unwrap().unwrap();
        (digest(&row), target.state_digests(0).unwrap())
    };
    assert!(target.acquire(0).unwrap());
    let known = seen(&mut target);
    assert!(target.wide());
    for turn in 0..2 {
        let full = (1..MOST_STEP_SEATS).find(|&seat| !target.acquire(seat).unwrap());
        let full = full.expect("a budget that is short of a seat");
        assert!(!target.wide(), "turn {turn}: seat {full} found no memory");
        assert_eq!(seen(&mut target), known, "turn {turn}: in two blocks");
        assert!(!target.wide());
        for seat in 1..full {
            target.retire(seat).unwrap();
        }
        assert_eq!(seen(&mut target), known, "turn {turn}: in one block");
        assert!(target.wide());
    }
}

/// **Cached prefixes that fill the pool give way to the memory of the wide blocks**: a lone long prompt that opens is short of it for as
/// long as the host gives one, and has it then. A host with none to give seats the prompt all the same, a prompt of one block asks for
/// nothing, and neither does one beside another promised seat. The bits are the same with the memory and without.
#[test]
#[ignore = "opens /dev/kfd on both RDNA4 cards and needs NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"]
fn prefixes_give_way_to_the_wide_blocks() {
    const LENGTH: usize = 5003;
    const BUDGET: u64 = 3 << 29;
    const PREFIX: usize = 16_384;
    const LONG: usize = 60_000;
    // the window is so long that the bytes end the pool, not the blocks of its seats
    let shape = (4, 1 << 17);
    let (mut target, _) = loaded_under(UNIT_FILE, usize::MAX, true, shape, Some(BUDGET));
    let ids = story(LENGTH);
    let cold = story(PREFIX);
    let seen = |target: &mut NemochonkTarget| {
        let row = target.prompt_block(0, &ids, true).unwrap().unwrap();
        let known = (
            digest(&row),
            target.state_digests(0).unwrap(),
            target.wide(),
        );
        target.reset(0).unwrap();
        assert!(target.promise(0, 0, 0).unwrap().is_none());
        known
    };
    assert!((0..2).all(|seat| target.acquire(seat).unwrap()));
    assert!(target.promise(0, LENGTH + 32, 0).unwrap().is_none());
    let (row, state, wide) = seen(&mut target);
    assert!(wide, "an empty pool has the memory");
    // prefixes until the pool has no block for another one
    let mut prefixes = Vec::new();
    while target.promise(1, PREFIX, 1).unwrap().is_none() && target.blocks()[1] > 0 {
        target.prompt_block(1, &cold, false).unwrap();
        prefixes.push(target.share_prefix(1, PREFIX).unwrap());
        target.reset(1).unwrap();
        target.promise(1, 0, 0).unwrap();
    }
    target.promise(1, 0, 0).unwrap();
    assert!(prefixes.len() > 4, "{} prefixes", prefixes.len());
    assert!(!target.wide(), "the pool is full");
    // there is room for the prompt and none for the memory beside it: a host with nothing to give is asked once
    target.drop_prefix(&prefixes.remove(0)).unwrap();
    assert!(target.promise(0, 2048, 0).unwrap().is_none(), "one block");
    target.promise(0, 0, 0).unwrap();
    assert!(
        target.promise(0, LENGTH + 32, 0).unwrap().is_some(),
        "it asks"
    );
    assert!(target.promise(0, LENGTH + 32, 0).unwrap().is_none(), "once");
    assert_eq!(seen(&mut target), (row.clone(), state.clone(), false));
    // nor does one that opens beside a promised seat
    assert!(target.promise(1, 16, 0).unwrap().is_none());
    assert!(target.promise(0, LENGTH + 32, 0).unwrap().is_none());
    target.promise(0, 0, 0).unwrap();
    target.promise(1, 0, 0).unwrap();
    let before = prefixes.len();
    while let Some(short) = target.promise(0, LENGTH + 32, 0).unwrap() {
        assert!(short.wanted > short.free);
        let prefix = prefixes.pop().expect("prefixes that hold what it lacks");
        target.drop_prefix(&prefix).unwrap();
    }
    eprintln!("{} of {before} prefixes gave way", before - prefixes.len());
    assert!(!prefixes.is_empty() && prefixes.len() < before);
    assert_eq!(seen(&mut target), (row, state, true));
    // a longer prompt behind it keeps the memory that the blocks still have: prefixes make room for its positions
    let long = story(LONG);
    while target.promise(0, LONG + 32, 0).unwrap().is_some() {
        let prefix = prefixes.pop().expect("prefixes that hold what it lacks");
        target.drop_prefix(&prefix).unwrap();
    }
    assert!(
        target.wide(),
        "the memory went to the prompt's own positions"
    );
    assert!(target.prompt_block(0, &long, true).unwrap().is_some());
    assert!(target.wide() && !prefixes.is_empty());
}

/// The same over a file whose matrices have many stored types, with prompts on both sides of the choice.
fn mixed_types(file: &str) {
    let lengths = [39, 1024, 2600];
    let exact = exact_rows(file, 6000, lengths);
    let mut target = on_units(file, 6000);
    let cuts = [
        [(100, &[17][..]), (UNIT_ROWS, &[38])],
        [(100, &[]), (UNIT_ROWS, &[17, 1023])],
        [(300, &[]), (UNIT_ROWS, &[2047, 2050])],
    ];
    for (row, cuts) in lengths.into_iter().zip(&exact).zip(cuts) {
        cut_alike(&mut target, (row.0, row.1), &cuts);
    }
}

#[test]
#[ignore = "opens /dev/kfd on both RDNA4 cards and needs NemoChonk-Nano-95B-A7B-Preview-UD-Q3_K_XL.gguf"]
fn a_block_of_mixed_types_does_not_depend_on_its_cut() {
    mixed_types(MIXED_FILE);
}

#[test]
#[ignore = "opens /dev/kfd on both RDNA4 cards and needs NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf"]
fn a_block_of_two_bit_types_does_not_depend_on_its_cut() {
    mixed_types(SMALL_FILE);
}

/// The time of a block of each length behind two that warm the cards and the host up. A diagnostic rate, not a benchmark:
/// no server is involved.
#[test]
#[ignore = "opens /dev/kfd on both RDNA4 cards and needs NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"]
fn the_diagnostic_rate_of_the_units() {
    let mut target = on_units(UNIT_FILE, 28_672 + 256);
    for length in [39, 256, 1024, 2048, 4096, 8192, 28_672] {
        let ids = story(length);
        let mut taken = Vec::new();
        for round in 0..9 {
            target.reset(0).unwrap();
            let clock = Instant::now();
            target.prompt_block(0, &ids, true).unwrap().unwrap();
            if round >= 2 {
                taken.push(clock.elapsed().as_secs_f64() * 1e3);
            }
        }
        taken.sort_by(f64::total_cmp);
        let median = taken[taken.len() / 2];
        let rate = length as f64 / median * 1e3;
        eprintln!(
            "diagnostic rate: tokens={length} median_ms={median:.3} tokens_a_second={rate:.1}"
        );
    }
}

/// The cards' own time of every stage of a block, and of every wait in it, behind `behind` tokens of the same prompt
/// (`--diagnostics gpu-stamps` and `gpu-timeline`; a diagnostic, never a gate).
fn stages_behind(behind: usize) {
    crate::diagnostics::gpu_stamps();
    crate::diagnostics::timing_grid();
    crate::diagnostics::gpu_timeline(0);
    let mut target = on_units(UNIT_FILE, behind + 2 * UNIT_ROWS);
    let ids = story(behind + UNIT_ROWS);
    let (before, block) = ids.split_at(behind);
    let warm = if behind == 0 { 6 } else { 1 };
    for round in 0..warm + 2 {
        target.reset(0).unwrap();
        if !before.is_empty() {
            target.prompt_block(0, before, false).unwrap();
        }
        if round >= warm {
            // What was stamped so far goes, and the rounds behind it are printed in order.
            crate::kernels::restart_gpu_stamps();
        }
        target.prompt_block(0, block, true).unwrap().unwrap();
    }
}

#[test]
#[ignore = "opens /dev/kfd on both RDNA4 cards and needs NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"]
fn the_stages_of_a_block() {
    stages_behind(0);
}

#[test]
#[ignore = "opens /dev/kfd on both RDNA4 cards and needs NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"]
fn the_stages_of_a_late_block() {
    stages_behind(24_576);
}

/// Blocks over codes of two bytes: every cut has the same bits, and the last row lies near the exact products'.
#[test]
#[ignore = "opens /dev/kfd: the pair of R9700, under the cards' locks"]
fn wide_blocks_do_not_depend_on_their_cut() {
    let [exact] = exact_rows(UNIT_FILE, 8192, [200]);
    let mut target = on_units(UNIT_FILE, 8192);
    let ids = story(200);
    let mut known = None;
    for most in [32, 1, 7, 200] {
        target.reset(0).unwrap();
        target.coded_by(CodeWidth::Int16);
        let row = target
            .prompt_blocks_of(0, &ids, true, most)
            .unwrap()
            .unwrap();
        let seen = (digest(&row), target.state_digests(0).unwrap());
        eprintln!("wide: blocks of {most}: {}", &seen.0[..16]);
        let (known, _) = known.get_or_insert_with(|| (seen.clone(), row));
        assert_eq!(*known, seen, "blocks of {most}");
    }
    let (_, wide) = known.unwrap();
    target.reset(0).unwrap();
    target.coded_by(CodeWidth::Int8);
    let narrow = target.prompt_block(0, &ids, true).unwrap().unwrap();
    for (name, row) in [("two bytes", wide), ("one byte", narrow)] {
        let distance = apart(&exact, &row);
        eprintln!("wide: {name}: {distance:.9} nats from the exact products");
    }
}
