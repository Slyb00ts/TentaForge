// =============================================================================
// File: nemochonk_release.rs
// Description: NemoChonk Nano from its original safetensors release through the plugin tables on Metal: the matrices stay in the
//              release's own types, and the logits and greedy tokens are held to an independent CPU calculation over the same files.
// Example: cargo test --release -p tenta-backend-apple-gpu --features apple-gpu --lib real_model_tests::nemochonk_nano_release_ -- --ignored --nocapture --test-threads=1
// =============================================================================

//! The controls are of `evidence/TF-P02-142/native-tekken-v15-20261231.md`: a NumPy reader of the release's shards and the
//! equations of the scalar reference, in FP64 and FP32 over unit E4M3 keys and values. They share no code with the engine or
//! with the release reader. Every time printed here is a diagnostic of this harness.

use super::nemochonk_group31::{
    CHUNK, Cut, END, PROMPT, Report, VOCABULARY, WINDOW, extended, open_on_half_units, pick,
    prompt, prompt_clock_of, ran, rows_keep_their_bits, step, with_nano,
};
use super::*;
use crate::nano_price::{PromptUnits, working_set};
use std::time::Instant;
use tenta_device::plugin::repr::precision_role;

/// The release's directory, its seven files together.
const FILES: &str = "whole/release";
const FILES_BYTES: u64 = 63_329_284_335;

/// `Hello` at high effort, as the release's own tokenizer writes it.
pub(super) const HELLO: [u32; 16] = [
    1, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 34037, 23665, 37, 3, 21424, 4,
];
/// The greatest logit behind each of them.
const HELLO_BEST: [u32; 16] = [
    1035, 1032, 4803, 1322, 1058, 1294, 1482, 1058, 1418, 1913, 4784, 1073, 1327, 32909, 1044, 34,
];
/// The logarithm of the summed exponentials behind so many of them, FP64 over E4M3 keys and values.
const HELLO_SUMS: [(usize, f64); 3] = [(1, 13.314647150), (3, 15.123044550), (16, 35.517476213)];
/// How far the exact plan may lie from them. The same calculation in FP32 lies 3e-6 away and the one over wide keys and
/// values, another cache, 1.6e-2.
const EXACT_WITHIN: f64 = 2e-3;
/// How far the plan with FP16 prompt rows may lie from them, chosen before its first run: its attention, its route weights and
/// its cache's norm are `f32` where the exact passes' are wider, and a prompt's row enters every product rounded to FP16.
const HALF_WITHIN: f64 = 5e-2;
/// The negative log likelihood of the second token behind the first.
const SECOND_TOKEN: f64 = 16.449569456;
/// What follows greedily.
const THOUGHT: [u32; 3] = [34, 1073, 2731];
/// The thought opened and closed behind the prompt, and the whole answer then.
const CLOSED: [u32; 2] = [34, 35];
const ANSWER: [u32; 10] = [21424, 1033, 4989, 2093, 1408, 5485, 2072, 13785, 1063, END];

pub(super) fn directory() -> PathBuf {
    let path = PathBuf::from(tenta_test_models::path(FILES));
    let files = std::fs::read_dir(&path).expect("the release's directory");
    let bytes = files
        .map(|file| file.and_then(|file| std::fs::metadata(file.path())))
        .map(|file| file.expect("a file of the release").len())
        .sum::<u64>();
    assert_eq!(bytes, FILES_BYTES, "another release at {}", path.display());
    path
}

/// The logarithm of a row's summed exponentials.
fn log_sum(row: &[f32]) -> f64 {
    let most = f64::from(row.iter().copied().fold(f32::NEG_INFINITY, f32::max));
    let sum = row.iter().map(|&own| (f64::from(own) - most).exp());
    most + sum.sum::<f64>().ln()
}

/// **The matrices of the engine lie in the types of the release**: BF16, the gates' and vectors' F32, and MXFP4 in the
/// orders `nano_order` lays without changing a code or a scale. A Q8 matrix would show as type 8 or its laid order.
fn keeps_its_types(stepping: &mut Stepping, report: &mut Report) {
    use crate::nano_price::{BANDED, COLUMNS};
    let types = with_nano(stepping, |engine| engine.stored_types());
    eprintln!("nano release types={types:?}");
    let own = [0, 30, BANDED, COLUMNS];
    report.holds(
        types.contains(&30)
            && types.contains(&BANDED)
            && types.contains(&COLUMNS)
            && types.iter().all(|code| own.contains(code)),
        || format!("matrices of types {types:?}"),
    );
}

/// The controls of the greeting, one position at a time: the best token behind every one, the sums within `within`, and what
/// follows greedily.
fn holds_the_controls(stepping: &mut Stepping, report: &mut Report, within: f64) {
    let mut rows = vec![prompt(stepping, 0, &HELLO[..1], 1)];
    for (at, &token) in HELLO.iter().enumerate().skip(1) {
        rows.push(step(stepping, 0, token, at));
    }
    let best = rows.iter().map(|row| pick(row)).collect::<Vec<_>>();
    report.holds(best == HELLO_BEST, || {
        format!("the greeting's best tokens {best:?}")
    });
    for (behind, wanted) in HELLO_SUMS {
        let own = log_sum(&row_floats(&rows[behind - 1]));
        eprintln!(
            "nano release behind={behind} log_sum={own:.9} control={wanted:.9} off={:.3e}",
            own - wanted
        );
        report.holds((own - wanted).abs() <= within, || {
            format!("log sum {own} behind {behind} tokens, wanted {wanted}")
        });
    }
    let first = row_floats(&rows[0]);
    let second = log_sum(&first) - f64::from(first[HELLO[1] as usize]);
    eprintln!(
        "nano release second_token={second:.9} control={SECOND_TOKEN:.9} off={:.3e}",
        second - SECOND_TOKEN
    );
    report.holds((second - SECOND_TOKEN).abs() <= within, || {
        format!("the second token's likelihood {second}")
    });
    let mut greedy = |tokens: &[u32], wanted: &[u32]| {
        let mut row = prompt(stepping, 0, tokens, tokens.len());
        let whole = row.clone();
        let mut told = vec![pick(&row)];
        while told.len() < wanted.len() {
            let at = tokens.len() + told.len() - 1;
            row = step(stepping, 0, told[told.len() - 1], at);
            told.push(pick(&row));
        }
        eprintln!("nano release prompt={} greedy={told:?}", tokens.len());
        report.holds(told == wanted, || {
            format!("{told:?} behind {} tokens, wanted {wanted:?}", tokens.len())
        });
        whole
    };
    let whole = greedy(&HELLO, &THOUGHT);
    greedy(&[&HELLO[..], &CLOSED].concat(), &ANSWER);
    let own = log_sum(&row_floats(&whole));
    let wanted = HELLO_SUMS[2].1;
    eprintln!(
        "nano release whole_prompt_log_sum={own:.9} off={:.3e}",
        own - wanted
    );
    report.holds((own - wanted).abs() <= within, || {
        format!("log sum {own} behind the whole prompt, wanted {wanted}")
    });
    assert_eq!(whole.len(), VOCABULARY * 4);
}

/// **The exact plan over the release answers the CPU's controls**, its prompt whole and row by row with the same bits.
pub(super) fn exact_answers_the_controls() {
    let _plugin = executor::plugin_lock();
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    executor::reset();
    let mut stepping = super::nemochonk_group31::open_exact(&directory());
    let mut report = Report::default();
    keeps_its_types(&mut stepping, &mut report);
    holds_the_controls(&mut stepping, &mut report, EXACT_WITHIN);
    drop(stepping);
    executor::reset();
    report.end("release, exact");
}

/// The effective plan a server would print: the prompt on FP16 rows with one term an operand, the decode rows native.
fn runs_the_half_plan(stepping: &mut Stepping, report: &mut Report) {
    let mut roles = [PrecisionRoleRepr::UNWRITTEN; 32];
    let seat = stepping.seat(0);
    let count = stepping.adapter.get_precision_plan(&seat, &mut roles);
    let count = count.expect("the effective plan") as usize;
    let of = |id: u32| {
        let own = roles[..count].iter().find(|entry| entry.role == id);
        own.map(|own| (own.encoding, own.parameters, own.reason))
    };
    let prompt = of(precision_role::PROMPT_ACTIVATION);
    let decode = of(precision_role::DECODE_ACTIVATION);
    eprintln!("nano release effective prompt={prompt:?} decode={decode:?}");
    let priced = |units| {
        let own = working_set(crate::placement::PoolMode::OneBudget, 33, 16_384, units);
        own.expect("a price").0.budgeted
    };
    eprintln!(
        "nano release working_set exact={} fp16={}",
        priced(PromptUnits::Exact),
        priced(PromptUnits::Half)
    );
    let kept = PrecisionRoleRepr::REASON_HONOURED;
    let half = tenta_core_types::encoding_code::PLAN_FP16;
    report.holds(prompt == Some((half, [1, 0, 0, 0], kept)), || {
        format!("the effective prompt entry {prompt:?}")
    });
    report.holds(
        decode.is_some_and(|own| own.0 == PrecisionRoleRepr::NATIVE),
        || format!("the effective decode entry {decode:?}"),
    );
}

/// **The release with FP16 prompt rows answers the CPU's controls**, over the release's own types, under the plan it says.
pub(super) fn half_answers_the_controls() {
    let _plugin = executor::plugin_lock();
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    executor::reset();
    let mut stepping = open_on_half_units(&directory(), WINDOW);
    let mut report = Report::default();
    runs_the_half_plan(&mut stepping, &mut report);
    keeps_its_types(&mut stepping, &mut report);
    holds_the_controls(&mut stepping, &mut report, HALF_WITHIN);
    drop(stepping);
    executor::reset();
    report.end("release, fp16 prompt");
}

/// **A row of the release has its own bits under FP16 prompt rows**, however it is cut and whatever runs beside it.
pub(super) fn half_rows_keep_their_bits() {
    let _plugin = executor::plugin_lock();
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    executor::reset();
    let mut stepping = open_on_half_units(&directory(), WINDOW);
    let mut report = Report::default();
    rows_keep_their_bits(&mut stepping, &mut report);
    drop(stepping);
    executor::reset();
    report.end("release, fp16 prompt, bits");
}

/// The natural logarithms of a row's probabilities.
fn log_shares(row: &[u8]) -> Vec<f64> {
    assert_eq!(row.len(), VOCABULARY * 4);
    let row = row_floats(row);
    assert!(row.iter().all(|v| v.is_finite()));
    let sum = log_sum(&row);
    row.iter().map(|&own| f64::from(own) - sum).collect()
}

/// M5 Max observations for the two ways of feeding each prompt. Columns are the number of matching picks out of 33,
/// the widest loss of a chosen logit in the exact row, mean KL, exact NLL and candidate NLL. These regressions include
/// the disagreements. The release quality decision uses independent continuations, never the exact plan's own picks.
const M5_COMPARISONS: [[&str; 2]; 4] = [
    [
        "33 0.0000 1.671e-4 0.172224 0.171752",
        "33 0.0000 1.580e-4 0.172224 0.171350",
    ],
    [
        "32 0.2024 1.152e-2 0.241333 0.257606",
        "33 0.0000 1.613e-3 0.241333 0.228282",
    ],
    [
        "32 0.0131 3.171e-3 0.954217 0.969601",
        "33 0.0000 2.662e-3 0.954217 0.966000",
    ],
    [
        "31 0.0681 3.285e-3 0.276426 0.271024",
        "32 0.0681 1.569e-3 0.276426 0.279716",
    ],
];

/// Feed the same greedy tokens after each prompt, once read in FP16 rows and once in decode rows. The comparison
/// separates prompt rounding from later arithmetic and reaches beyond a 2,048-position pass.
pub(super) fn half_beside_exact() {
    const STEPS: usize = 32;
    let _plugin = executor::plugin_lock();
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let spread = |count: u32| (0..count).map(|at| 1_000 + at.wrapping_mul(7_919) % 60_000);
    let prompts = [
        PROMPT.to_vec(),
        extended(700),
        spread(1_000).collect::<Vec<_>>(),
        extended(2_138),
    ];
    executor::reset();
    let mut stepping = super::nemochonk_group31::open_exact(&directory());
    let exact = prompts.each_ref().map(|tokens| {
        let mut rows = vec![prompt(&mut stepping, 0, tokens, CHUNK)];
        for at in 0..STEPS {
            let token = pick(&rows[at]);
            rows.push(step(&mut stepping, 0, token, tokens.len() + at));
        }
        rows
    });
    drop(stepping);
    executor::reset();
    let mut stepping = open_on_half_units(&directory(), WINDOW);
    let model = stepping.seat(0).model.0.raw;
    let m5 = executor::backend()
        .with_engine(model, |_, device, _| {
            device.metal().identity().name == "Apple M5 Max"
        })
        .expect("an engine");
    assert_eq!(prompts.len(), M5_COMPARISONS.len());
    for (case, (tokens, exact)) in prompts.iter().zip(&exact).enumerate() {
        for (route, fed) in ["fp16 prompt", "decode rows"].into_iter().enumerate() {
            let mut row = if fed == "fp16 prompt" {
                prompt(&mut stepping, 0, tokens, CHUNK)
            } else {
                let mut row = prompt(&mut stepping, 0, &tokens[..1], 1);
                for (at, &token) in tokens.iter().enumerate().skip(1) {
                    row = step(&mut stepping, 0, token, at);
                }
                row
            };
            let (mut same, mut apart, mut likelihood) = (0, 0.0_f64, [0.0_f64; 2]);
            let mut widest = 0.0_f64;
            for (at, wanted) in exact.iter().enumerate() {
                let (own, held) = (log_shares(&row), log_shares(wanted));
                let (told, best) = (pick(&row), pick(wanted));
                same += usize::from(told == best);
                widest = widest.max(held[best as usize] - held[told as usize]);
                let shares = held.iter().zip(&own);
                apart += shares.map(|(p, q)| p.exp() * (p - q)).sum::<f64>();
                likelihood[0] -= held[best as usize];
                likelihood[1] -= own[best as usize];
                if at < STEPS {
                    row = step(&mut stepping, 0, best, tokens.len() + at);
                }
            }
            let rows = exact.len();
            assert_eq!(rows, STEPS + 1);
            let kl = apart / rows as f64;
            let [reference, candidate] = likelihood.map(|sum| sum / rows as f64);
            assert!(
                kl.is_finite() && kl >= -1.0e-12 && reference.is_finite() && candidate.is_finite()
            );
            eprintln!(
                "nano release beside exact prompt={} fed={fed:?} rows={rows} same_pick={same} widest_gap={widest:.4} \
                 mean_kl={:.3e} nll_exact={:.6} nll_own={:.6}",
                tokens.len(),
                kl,
                reference,
                candidate
            );
            if m5 {
                let observation =
                    format!("{same} {widest:.4} {kl:.3e} {reference:.6} {candidate:.6}");
                assert_eq!(
                    observation,
                    M5_COMPARISONS[case][route],
                    "{} tokens as {fed}",
                    tokens.len()
                );
            }
        }
    }
    drop(stepping);
    executor::reset();
}

/// A diagnostic of the prompt's passes and the decode steps behind them over the release, not a served speed.
pub(super) fn half_prompt_clock(cut: Cut) {
    prompt_clock_of(cut, |window| open_on_half_units(&directory(), window));
}

/// **What a decode step of one to four seats costs over the release** (diagnostic, prints `NANODECODE`), each seat behind
/// a prompt of its own and following its greedy text. That text is read first, and the digest is of its every row, so two
/// builds that print the same one answered the same bits. The timed steps then run behind one another and the device picks:
/// with a row's digest and pick on the host between them the device idled and a lone step took 34 ms in place of 19.
pub(super) fn decode_clock() {
    use std::hash::{DefaultHasher, Hash, Hasher};
    const STEPS: usize = 64;
    const ROUNDS: usize = 5;
    const SEATS: usize = 4;
    let _plugin = executor::plugin_lock();
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    executor::reset();
    let mut stepping = open_on_half_units(&directory(), WINDOW);
    let prompts: [_; SEATS] = std::array::from_fn(|seat| extended(200 + 61 * seat));
    let started_over = |stepping: &mut Stepping, seats: usize| {
        let prompts = prompts[..seats].iter().zip(0..);
        let rows = prompts.map(|(own, seat)| prompt(stepping, seat, own, CHUNK));
        rows.collect::<Vec<_>>()
    };
    let asked = |seats: usize, at: usize, tokens: &[Vec<u32>]| {
        let held = prompts[..seats].iter().zip(tokens).zip(0..);
        let asked = held.map(|((own, tokens), seat)| (seat, tokens[at], (own.len() + at) as u64));
        asked.collect::<Vec<_>>()
    };
    let mut rows = started_over(&mut stepping, SEATS);
    let mut texts = vec![Vec::new(); SEATS];
    for at in 0..STEPS {
        for (text, row) in texts.iter_mut().zip(&rows) {
            text.push(pick(row));
        }
        rows = ran("a decode step", stepping.rows_of(&asked(SEATS, at, &texts)));
    }
    for seats in 1..=SEATS {
        started_over(&mut stepping, seats);
        let mut digest = DefaultHasher::new();
        for at in 0..STEPS {
            ran("a decode step", stepping.rows_of(&asked(seats, at, &texts))).hash(&mut digest);
        }
        eprintln!("NANODECODE seats={seats} digest={:016x}", digest.finish());
    }
    for round in 0..ROUNDS {
        for seats in 1..=SEATS {
            started_over(&mut stepping, seats);
            let steps = (0..STEPS).map(|at| {
                let asked = asked(seats, at, &texts);
                let started = Instant::now();
                ran(
                    "a decode step",
                    stepping.greedy_of(&asked, &[1; SEATS][..seats]),
                );
                started.elapsed().as_secs_f64() * 1e3
            });
            let mut spent = steps.collect::<Vec<_>>();
            spent.sort_by(f64::total_cmp);
            let (middle, mean) = (spent[STEPS / 2], spent.iter().sum::<f64>() / STEPS as f64);
            eprintln!(
                "NANODECODE round={round} seats={seats} median_ms={middle:.3} mean_ms={mean:.3}"
            );
        }
    }
    drop(stepping);
    executor::reset();
}
