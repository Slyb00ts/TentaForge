// =============================================================================
// File: speculative_pick_device_tests.rs
// Description: The speculative pick program (ABI 46 group 42) on the card against `SpeculativePickRepr::of_row`: adversarial and model-shaped rows under many parameters and proposals, every record and selection word equal, every row's answer the same alone and beside other rows, and the answered tokens distributed as the target's nucleus.
// Example: cargo test -p tenta-backend-amd --features amd --lib speculative_pick -- --ignored --nocapture
// =============================================================================

//! **What the speculative pick program promises**: its record is `SpeculativePickRepr::of_row` of
//! the row it judged under the row's own parameters and proposal, word for word (token, verdict and
//! candidates), and its selection word is the record's token. The rows are built to break a program
//! that is wrong about the nucleus: a boundary inside a run of equal values (cut by the mass and by
//! top-k, so the last tie inside is found by index), ties at the peak, signed zeros, subnormal
//! values, `NaN` and both infinities, a flat row, lengths that end inside a sweep, top-k bounds of
//! one, twenty and forty and none, and nucleus masses from almost nothing to one; the proposals are
//! a drafter near the target, one equal to it on its candidates, and point masses on the peak and
//! far down the ranking, so the kept and the residual verdicts are both answered many times. A
//! row's answer is a function of its row, parameters and proposal alone: sixty-four rows judged
//! side by side, in the reverse order and alone all answer `of_row`. Over four thousand counters of
//! one row the answered tokens follow the target's nucleus distribution `p_t` and the drafter's
//! token is kept as often as `sum min(p_t, p_d)` says.

use super::program::{Dispatch, Program};
use super::qwen::{DispatchRunner, JudgedProposal, speculative_pick_arguments};
use tenta_device::plugin::repr::{
    DraftProposalRepr, SPECULATIVE_KEPT, SPECULATIVE_RESIDUAL, SamplingParamsRepr,
    SpeculativePickRepr,
};

const VOCABULARY: usize = 248_320;

struct Stir(u64);

impl Stir {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0 >> 17
    }

    /// A value in `[0, 1)`.
    fn unit(&mut self) -> f32 {
        (self.next() % 1_000_000) as f32 / 1_000_000.0
    }
}

/// A row shaped like a model's: a long tail around zero and a few tokens well above it.
fn model_row(stir: &mut Stir, length: usize, spread: f32) -> Vec<f32> {
    let mut row: Vec<f32> = (0..length).map(|_| (stir.unit() - 0.5) * spread).collect();
    for lead in 0..6 {
        let at = (stir.next() as usize) % length;
        row[at] = 12.0 - lead as f32 * 0.75 + stir.unit() * 0.1;
    }
    row
}

fn rows() -> Vec<(&'static str, Vec<f32>)> {
    let mut stir = Stir(0x5eed_5a3d);
    let mut rows = vec![
        ("model", model_row(&mut stir, VOCABULARY, 16.0)),
        ("model-wide", model_row(&mut stir, VOCABULARY, 4.0)),
        ("flat", vec![0.5_f32; VOCABULARY]),
    ];
    let mut tied = model_row(&mut stir, VOCABULARY, 8.0);
    for at in [3, 259, 70_001, 200_000, VOCABULARY - 1] {
        tied[at] = 20.0;
    }
    rows.push(("tied-peak", tied));
    // the nucleus boundary inside a run of 3,000 equal values, found by index
    let mut run = model_row(&mut stir, VOCABULARY, 6.0);
    run[1_234] = 9.5;
    for at in (7..VOCABULARY).step_by(80).take(3_000) {
        run[at] = 9.0;
    }
    rows.push(("tied-run", run));
    let mut zeros = vec![-0.0_f32; VOCABULARY];
    for at in [5, 999, 100_000] {
        zeros[at] = 0.0;
    }
    zeros[17] = -1.0;
    rows.push(("signed-zeros", zeros));
    rows.push((
        "subnormal",
        (0..VOCABULARY)
            .map(|i| f32::from_bits(1 + (i as u32 * 2_654_435_761) % 0x007f_ffff))
            .collect(),
    ));
    let mut levels: Vec<f32> = (0..VOCABULARY)
        .map(|_| match stir.next() % 97 {
            0 | 1 => f32::NEG_INFINITY,
            word => (word % 9) as f32 * 0.25,
        })
        .collect();
    levels[123] = 2.0;
    rows.push(("levels", levels));
    let mut nan = model_row(&mut stir, VOCABULARY, 8.0);
    nan[100_001] = f32::NAN;
    rows.push(("nan", nan));
    let mut infinite = model_row(&mut stir, VOCABULARY, 8.0);
    infinite[7] = f32::INFINITY;
    rows.push(("positive-infinity", infinite));
    rows.push(("negative-infinity", vec![f32::NEG_INFINITY; VOCABULARY]));
    for length in [17_usize, 257, 2_049, 65_537, 151_936, 262_144] {
        let name: &'static str = Box::leak(format!("length-{length}").into_boxed_str());
        rows.push((name, model_row(&mut stir, length, 6.0)));
    }
    rows
}

fn parameters() -> Vec<SamplingParamsRepr> {
    let mut list = Vec::new();
    for (temperature, top_p, top_k) in [
        (1.0_f32, 0.95_f32, 20_u32),
        (0.7, 0.8, 20),
        (1.0, 1.0, 0),
        (0.7, 0.8, 0),
        (2.0, 0.99, 0),
        (0.1, 0.95, 0),
        (1.0, 1.0e-6, 0),
        (1.0, 0.95, 1),
        (1.5, 0.5, 40),
        (1.0, 0.9, 2_000),
    ] {
        list.push(SamplingParamsRepr {
            temperature,
            top_p,
            top_k,
            soft_cap: 0.0,
            seed: 0x1234_5678_9abc_def0 ^ u64::from(top_k) ^ (list.len() as u64) << 40,
            position: 8_191 + list.len() as u64,
        });
    }
    list
}

/// The sixteen largest finite elements of `row`, in rank order.
fn top_sixteen(row: &[f32]) -> Vec<u32> {
    let mut best: Vec<(f32, u32)> = Vec::with_capacity(17);
    for (index, value) in row.iter().enumerate() {
        if !value.is_finite() {
            continue;
        }
        let place = best
            .iter()
            .position(|(held, at)| *value > *held || (*value == *held && (index as u32) < *at))
            .unwrap_or(best.len());
        if place < 16 {
            best.insert(place, (*value, index as u32));
            best.truncate(16);
        }
    }
    best.iter().map(|(_, index)| *index).collect()
}

/// Proposals for `row`: a drafter near the target (its sixteen candidates, perturbed), one equal to
/// it on them, and point masses on its first and second candidates and on a token far down.
fn proposals(row: &[f32], params: &SamplingParamsRepr, stir: &mut Stir) -> Vec<DraftProposalRepr> {
    let top = top_sixteen(row);
    if top.is_empty() {
        return vec![DraftProposalRepr::point(0)];
    }
    let exact: Vec<f32> = top.iter().map(|i| row[*i as usize]).collect();
    let perturbed: Vec<f32> = exact
        .iter()
        .map(|value| value + (stir.unit() - 0.5) * 2.0)
        .collect();
    let mut list = Vec::new();
    for scores in [&perturbed, &exact] {
        for counter in 0..3 {
            if let Some(record) =
                DraftProposalRepr::drawn(&top, scores, &params.at_row(counter * 7))
            {
                list.push(record);
            }
        }
    }
    list.push(DraftProposalRepr::point(top[0]));
    if let Some(second) = top.get(1) {
        list.push(DraftProposalRepr::point(*second));
    }
    list.push(DraftProposalRepr::point((row.len() / 3) as u32));
    list
}

fn bytes_of(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

fn record_of(bytes: &[u8]) -> SpeculativePickRepr {
    let word = |at: usize| u32::from_le_bytes(bytes[at..at + 4].try_into().expect("four bytes"));
    SpeculativePickRepr {
        token: word(0),
        verdict: word(4),
        candidates: word(8),
        reserved: word(12),
    }
}

/// **Every row under every parameter set and proposal, one dispatch each, in plans of up to 64**:
/// the record is `of_row`'s and the selection word its token; proposals the definition judges as
/// none are the sampled pick program's (not dispatched here).
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn the_speculative_pick_program_answers_of_row() {
    let mut runner = DispatchRunner::open().expect("a card");
    let mut stir = Stir(91);
    let (mut wrong, mut kept, mut residual, mut none, mut checked) =
        (Vec::new(), 0_usize, 0_usize, 0_usize, 0_usize);
    for (name, row) in &rows() {
        let mut input = runner
            .allocate_device((row.len() * 4) as u64)
            .expect("the row");
        input.write(0, &bytes_of(row)).expect("written");
        let mut cases = Vec::new();
        for params in parameters() {
            for proposal in proposals(row, &params, &mut stir) {
                if let Some(judge) = JudgedProposal::of(&proposal, &params, row.len()) {
                    cases.push((params, proposal, judge));
                }
            }
        }
        for batch in cases.chunks(64) {
            let mut words = runner.allocate(4_096).expect("the words");
            words.write(0, &[0xa5; 4_096]).expect("armed");
            let plan: Vec<Dispatch> = batch
                .iter()
                .enumerate()
                .map(|(at, (params, _, judge))| Dispatch {
                    program: Program::F32SpeculativePick,
                    barrier: at == 0,
                    workgroups: 1,
                    arguments: speculative_pick_arguments(
                        words.va() + (at * 4) as u64,
                        input.va(),
                        row.len(),
                        words.va() + 1_024 + (at * 16) as u64,
                        params,
                        judge,
                    ),
                })
                .collect();
            runner.submit(&plan).expect("submitted");
            let mut answered = vec![0_u8; 4_096];
            words.read(0, &mut answered).expect("read");
            for (at, (params, proposal, _)) in batch.iter().enumerate() {
                let expected = SpeculativePickRepr::of_row(row, params, Some(proposal));
                let record = record_of(&answered[1_024 + at * 16..1_024 + at * 16 + 16]);
                let word =
                    u32::from_le_bytes(answered[at * 4..at * 4 + 4].try_into().expect("four"));
                if record != expected || word != expected.token {
                    println!(
                        "speculative-pick row={name} params={params:?} proposal={} \
                         expected={expected:?} record={record:?} word={word}",
                        proposal.token
                    );
                    wrong.push(format!("{name}/{}/{}", params.position, proposal.token));
                }
                if record
                    .admit(
                        u32::try_from(row.len()).expect("a length"),
                        Some(proposal.token),
                    )
                    .is_err()
                {
                    wrong.push(format!("{name} admission"));
                }
                kept += usize::from(expected.verdict == SPECULATIVE_KEPT);
                residual += usize::from(expected.verdict == SPECULATIVE_RESIDUAL);
                none += usize::from(expected.verdict == u32::MAX);
                checked += 1;
            }
        }
    }
    println!(
        "speculative-pick records={checked} kept={kept} residual={residual} none={none} wrong={}",
        wrong.len()
    );
    assert!(wrong.is_empty(), "answered wrongly: {wrong:?}");
    assert!(kept > 100 && residual > 100 && none > 10);
}

/// **A row's answer is its own, alone and beside others** (the one-path rule): sixty-four rows,
/// each with parameters, a counter and a proposal of its own, judged in one plan side by side; then
/// in the reverse order, and each alone in a plan of its own. Every answer is `of_row`'s.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn a_rows_speculative_pick_is_the_same_alone_and_beside_other_rows() {
    const ROWS: usize = 64;
    let mut runner = DispatchRunner::open().expect("a card");
    let mut stir = Stir(77);
    let mut logits = Vec::with_capacity(ROWS * VOCABULARY);
    for row in 0..ROWS {
        logits.extend(model_row(
            &mut stir,
            VOCABULARY,
            4.0 + (row % 5) as f32 * 3.0,
        ));
    }
    let mut cases = Vec::with_capacity(ROWS);
    for row in 0..ROWS {
        let values = &logits[row * VOCABULARY..(row + 1) * VOCABULARY];
        let params = SamplingParamsRepr {
            temperature: [1.0, 0.7, 1.3, 0.9][row % 4],
            top_p: [0.95, 0.8, 1.0, 0.5][row % 4],
            top_k: [20, 20, 0, 40][row % 4],
            soft_cap: 0.0,
            seed: row as u64 * 1_000_003,
            position: 100 + row as u64,
        };
        let proposal = proposals(values, &params, &mut stir)
            .into_iter()
            .find(|proposal| JudgedProposal::of(proposal, &params, VOCABULARY).is_some())
            .expect("a judged proposal");
        let judge = JudgedProposal::of(&proposal, &params, VOCABULARY).expect("judged");
        cases.push((params, proposal, judge));
    }
    let mut input = runner
        .allocate_device((logits.len() * 4) as u64)
        .expect("the rows");
    input.write(0, &bytes_of(&logits)).expect("written");
    let words = runner.allocate(4_096).expect("the words");
    let dispatch = |row: usize, first: bool| Dispatch {
        program: Program::F32SpeculativePick,
        barrier: first,
        workgroups: 1,
        arguments: speculative_pick_arguments(
            words.va() + (row * 4) as u64,
            input.va() + (row * VOCABULARY * 4) as u64,
            VOCABULARY,
            words.va() + 1_024 + (row * 16) as u64,
            &cases[row].0,
            &cases[row].2,
        ),
    };
    let read = |words: &crate::memory::MemoryBuffer, row: usize| {
        let mut answered = vec![0_u8; 4_096];
        words.read(0, &mut answered).expect("read");
        record_of(&answered[1_024 + row * 16..1_024 + row * 16 + 16])
    };
    let together: Vec<Dispatch> = (0..ROWS).map(|row| dispatch(row, row == 0)).collect();
    runner.submit(&together).expect("submitted");
    let side_by_side: Vec<SpeculativePickRepr> = (0..ROWS).map(|row| read(&words, row)).collect();
    let reversed: Vec<Dispatch> = (0..ROWS)
        .rev()
        .map(|row| dispatch(row, row == ROWS - 1))
        .collect();
    runner.submit(&reversed).expect("submitted");
    let backwards: Vec<SpeculativePickRepr> = (0..ROWS).map(|row| read(&words, row)).collect();
    let mut verdicts = [0_usize; 3];
    for row in 0..ROWS {
        runner.submit(&[dispatch(row, true)]).expect("submitted");
        let alone = read(&words, row);
        let expected = SpeculativePickRepr::of_row(
            &logits[row * VOCABULARY..(row + 1) * VOCABULARY],
            &cases[row].0,
            Some(&cases[row].1),
        );
        assert_eq!(alone, expected, "row {row} alone");
        assert_eq!(side_by_side[row], expected, "row {row} beside the others");
        assert_eq!(backwards[row], expected, "row {row} in the reverse order");
        if let Some(count) = verdicts.get_mut(expected.verdict as usize) {
            *count += 1;
        }
    }
    println!(
        "speculative-pick rows={ROWS} alone, beside and reversed equal to of_row; kept={} \
         residual={}",
        verdicts[0], verdicts[1]
    );
}

/// **The answered tokens follow the target's distribution** (the guarantee rejection sampling
/// exists for), on the card: one model-shaped row under `T = 1`, `top_p = 0.95`, `top_k = 20`, a
/// drafter whose candidates are the target's sixteen largest under perturbed scores, 4,096
/// counters. Each counter draws the proposal from the drafter as `draft_sampled` would, the card
/// judges it, and the histogram of the answered tokens is held to `p_t` by a chi-square within the
/// 0.001 quantile; the share of kept proposals is held to `sum min(p_t, p_d)` within four standard
/// deviations.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn the_answered_tokens_follow_the_targets_nucleus() {
    const COUNTERS: usize = 4_096;
    let mut runner = DispatchRunner::open().expect("a card");
    let mut stir = Stir(4_242);
    let mut row = model_row(&mut stir, VOCABULARY, 6.0);
    // a nucleus of several comparable tokens, so p_t and p_d differ on many of them
    for (lead, at) in [11_usize, 2_000, 9_999, 40_000, 77_777, 123_456, 200_001]
        .iter()
        .enumerate()
    {
        row[*at] = 9.0 - lead as f32 * 0.4;
    }
    let base = SamplingParamsRepr {
        temperature: 1.0,
        top_p: 0.95,
        top_k: 20,
        soft_cap: 0.0,
        seed: 0xdead_beef,
        position: 0,
    };
    let top = top_sixteen(&row);
    let scores: Vec<f32> = top
        .iter()
        .enumerate()
        .map(|(rank, i)| row[*i as usize] + if rank % 2 == 0 { 0.6 } else { -0.6 })
        .collect();
    let mut input = runner
        .allocate_device((row.len() * 4) as u64)
        .expect("the row");
    input.write(0, &bytes_of(&row)).expect("written");
    let words = runner.allocate(4_096).expect("the words");
    let mut counts = std::collections::BTreeMap::<u32, usize>::new();
    let mut kept = 0_usize;
    let mut sum_min = 0.0_f64;
    for chunk in 0..COUNTERS / 64 {
        let cases: Vec<(SamplingParamsRepr, DraftProposalRepr, JudgedProposal)> = (0..64)
            .map(|at| {
                let params = SamplingParamsRepr {
                    position: (chunk * 64 + at) as u64,
                    ..base
                };
                let proposal = DraftProposalRepr::drawn(&top, &scores, &params).expect("drawn");
                let judge = JudgedProposal::of(&proposal, &params, VOCABULARY).expect("judged");
                (params, proposal, judge)
            })
            .collect();
        let plan: Vec<Dispatch> = cases
            .iter()
            .enumerate()
            .map(|(at, (params, _, judge))| Dispatch {
                program: Program::F32SpeculativePick,
                barrier: at == 0,
                workgroups: 1,
                arguments: speculative_pick_arguments(
                    words.va() + (at * 4) as u64,
                    input.va(),
                    VOCABULARY,
                    words.va() + 1_024 + (at * 16) as u64,
                    params,
                    judge,
                ),
            })
            .collect();
        runner.submit(&plan).expect("submitted");
        let mut answered = vec![0_u8; 4_096];
        words.read(0, &mut answered).expect("read");
        for (at, (params, proposal, _)) in cases.iter().enumerate() {
            let record = record_of(&answered[1_024 + at * 16..1_024 + at * 16 + 16]);
            assert_eq!(
                record,
                SpeculativePickRepr::of_row(&row, params, Some(proposal)),
                "counter {}",
                params.position
            );
            *counts.entry(record.token).or_default() += 1;
            kept += usize::from(record.verdict == SPECULATIVE_KEPT);
            if chunk == 0 && at == 0 {
                sum_min =
                    tenta_device::plugin::repr::speculative_acceptance(&row, params, proposal)
                        .expect("an acceptance")
                        .0;
            }
        }
    }
    // p_t: the target's nucleus weights, the definition's own transform of the row
    let mut weights: Vec<(u32, f64)> = Vec::new();
    let mut held = 0.0;
    for id in &top {
        let point = DraftProposalRepr::point(*id);
        let (_, equality, _) =
            tenta_device::plugin::repr::speculative_acceptance(&row, &base, &point)
                .expect("an acceptance");
        weights.push((*id, equality));
        held += equality;
    }
    let n = COUNTERS as f64;
    let mut chi = 0.0;
    let mut bins = 0;
    let mut other_expected = n * (1.0 - held).max(0.0);
    let mut other_seen = counts.values().sum::<usize>() as f64;
    for (id, probability) in &weights {
        let seen = *counts.get(id).unwrap_or(&0) as f64;
        other_seen -= seen;
        let expected = n * probability;
        if expected >= 5.0 {
            chi += (seen - expected).powi(2) / expected;
            bins += 1;
        } else {
            other_expected += expected;
            other_seen += seen;
        }
    }
    if other_expected >= 5.0 {
        chi += (other_seen - other_expected).powi(2) / other_expected;
        bins += 1;
    }
    let dof = f64::from(bins - 1);
    // the 0.001 upper quantile of chi-square, Wilson-Hilferty
    let z = 3.09;
    let bound = dof * (1.0 - 2.0 / (9.0 * dof) + z * (2.0 / (9.0 * dof)).sqrt()).powi(3);
    let rate = kept as f64 / n;
    let deviation = (sum_min * (1.0 - sum_min) / n).sqrt();
    println!(
        "speculative-pick distribution: counters={COUNTERS} bins={bins} chi2={chi:.2} \
         bound={bound:.2} kept={rate:.4} sum_min={sum_min:.4} tokens={}",
        counts.len()
    );
    assert!(
        chi < bound,
        "chi-square {chi} against {bound} on {bins} bins"
    );
    assert!(
        (rate - sum_min).abs() < 4.0 * deviation + 1.0e-3,
        "kept {rate} against sum min {sum_min}"
    );
}
