// =============================================================================
// File: block_device_tests.rs
// Description: The NemoChonk prompt blocks on the integer matrix unit over a loaded target: the same bits under every cut, and close to the exact products.
// Example: cargo test --release -p tenta-backend-amd --features amd --lib kernels::nemochonk::block_device_tests -- --ignored --nocapture --test-threads=1
// =============================================================================

use super::block::UNIT_ROWS;
use super::device_tests::{SEAT, digest, loaded_over, story};
use super::target::NemochonkTarget;
use std::time::Instant;

const FILE: &str = "whole/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf";
/// Its projections are `Q8_0` and `Q6_K`, its experts MXFP4, `IQ3_S` and `IQ3_XXS`, and four index keys BF16.
const MIXED_FILE: &str = "whole/NemoChonk-Nano-95B-A7B-Preview-UD-Q3_K_XL.gguf";
/// Its projections are `Q8_0`, `Q6_K`, `Q5_K`, `Q4_K` and `IQ4_XS`, and its experts `IQ2_XXS`, `IQ2_XS`, `IQ2_S` and
/// `IQ1_S`. Its exact prompt goes token by token.
const SMALL_FILE: &str = "whole/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf";

fn on_units(file: &str, positions: usize) -> NemochonkTarget {
    let (target, _) = loaded_over(file, usize::MAX, true, positions);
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

/// The prompt of `length` tokens in one go and under every other cut has one answer and leaves one seat, and the answer is
/// near the one of the exact products.
fn cut_alike(target: &mut NemochonkTarget, length: usize, cuts: &[(usize, &[usize])]) {
    let ids = story(length);
    let mut known = None;
    for &(most, ends) in [(UNIT_ROWS, &[][..]), (UNIT_ROWS, &[])].iter().chain(cuts) {
        target.reset().unwrap();
        let clock = Instant::now();
        let (mut first, mut row) = (0, None);
        for &end in ends.iter().chain([&length]) {
            let last = end == length;
            let part = target.prompt_blocks_of(&ids[first..end], last, most);
            row = part.unwrap();
            first = end;
        }
        let took = clock.elapsed().as_secs_f64();
        let row = row.unwrap();
        let seen = (digest(&row), target.state_digests().unwrap());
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
    let units = target.with_units(None);
    target.reset().unwrap();
    let exact = target.prompt_block(&ids, true).unwrap().unwrap();
    target.with_units(units);
    let (exact, coded) = (log_shares(&exact), log_shares(&coded));
    let distance = exact.iter().zip(&coded).map(|(a, b)| a.exp() * (a - b));
    let distance = distance.sum::<f64>();
    eprintln!("units: {length} tokens: {distance:.6} nats from the exact products");
    assert!(distance < 0.1, "{length} tokens: {distance}");
}

/// Prompts whose rows see all of their positions.
#[test]
#[ignore = "opens /dev/kfd on both RDNA4 cards and needs NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"]
fn a_block_on_the_units_does_not_depend_on_its_cut() {
    let mut target = on_units(FILE, SEAT);
    for length in [39, 1024, 1792] {
        let cuts = [
            (100, &[][..]),
            (UNIT_ROWS, &[17, length - 1]),
            (UNIT_ROWS, &[length / 2]),
        ];
        cut_alike(&mut target, length, &cuts);
    }
}

/// Prompts whose later rows see what the index chooses for them, cut before, at and behind the first of them.
#[test]
#[ignore = "opens /dev/kfd on both RDNA4 cards and needs NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"]
fn a_block_that_chooses_does_not_depend_on_its_cut() {
    let mut target = on_units(FILE, 6000);
    cut_alike(&mut target, 2049, &[(UNIT_ROWS, &[2048]), (300, &[1])]);
    cut_alike(
        &mut target,
        5003,
        &[(100, &[]), (UNIT_ROWS, &[2047, 2050, 5002]), (777, &[3000])],
    );
}

/// The same over a file whose matrices have many stored types, with prompts on both sides of the choice.
fn mixed_types(file: &str) {
    let mut target = on_units(file, 6000);
    for (length, cuts) in [
        (39, [(100, &[17][..]), (UNIT_ROWS, &[38])]),
        (1024, [(100, &[]), (UNIT_ROWS, &[17, 1023])]),
        (2600, [(300, &[]), (UNIT_ROWS, &[2047, 2050])]),
    ] {
        cut_alike(&mut target, length, &cuts);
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
    let mut target = on_units(FILE, 8192);
    for length in [39, 256, 1024, 1792, 8192] {
        let ids = story(length);
        let mut taken = Vec::new();
        for round in 0..9 {
            target.reset().unwrap();
            let clock = Instant::now();
            target.prompt_block(&ids, true).unwrap().unwrap();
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

/// The cards' own time of every stage of a block of 1,024 rows, and of every wait in it (`--diagnostics gpu-stamps` and
/// `gpu-timeline`; a diagnostic, never a gate).
#[test]
#[ignore = "opens /dev/kfd on both RDNA4 cards and needs NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"]
fn the_stages_of_a_block() {
    crate::diagnostics::gpu_stamps();
    crate::diagnostics::timing_grid();
    crate::diagnostics::gpu_timeline(0);
    let mut target = on_units(FILE, SEAT);
    let ids = story(UNIT_ROWS);
    for round in 0..8 {
        if round == 6 {
            // What was stamped so far goes, and the two rounds behind it are printed in order.
            crate::kernels::restart_gpu_stamps();
        }
        target.reset().unwrap();
        target.prompt_block(&ids, true).unwrap().unwrap();
    }
}
