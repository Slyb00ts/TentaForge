// =============================================================================
// File: judged_pick_tests.rs
// Description: `judge_rows_f32` against `SpeculativePickRepr::of_row` on the device: awkward and model-shaped rows under many
//              parameters and proposals, a row's record the same alone, beside others and in reverse, the answered tokens
//              distributed as the target's nucleus, and the kernel's time beside the plain draw's.
// Example: cargo test -p tenta-backend-apple-gpu --features apple-gpu --lib judged_pick -- --ignored --nocapture
// =============================================================================

//! **What the judged pick promises**: its record is the one definition's, word for word, whatever stands beside the row.
//! The rows are the ones AMD's program is held to (`speculative_pick_device_tests.rs`): a nucleus boundary inside a run of
//! equal values, ties at the peak, both zeros, subnormals, a NaN, both infinities, a flat row, widths that end inside a
//! sweep.

use tenta_device::plugin::repr::{
    DraftProposalRepr, SPECULATIVE_KEPT, SPECULATIVE_RESIDUAL, SamplingParamsRepr,
    SpeculativePickRepr,
};

use crate::device_tests::{Opened, f32_bytes, filled, open, sample_params_bytes};
use crate::engine::picks::JudgedDraft;
use crate::shape::{JUDGED_DRAFT_BYTES, SampleShape};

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
fn model_row(stir: &mut Stir, width: usize, spread: f32) -> Vec<f32> {
    let mut row: Vec<f32> = (0..width).map(|_| (stir.unit() - 0.5) * spread).collect();
    for lead in 0..6 {
        let at = (stir.next() as usize) % width;
        row[at] = 12.0 - lead as f32 * 0.75 + stir.unit() * 0.1;
    }
    row
}

/// The rows of one width.
fn rows(stir: &mut Stir, width: usize) -> Vec<Vec<f32>> {
    let mut rows = vec![
        model_row(stir, width, 16.0),
        model_row(stir, width, 4.0),
        vec![0.5_f32; width],
    ];
    let mut tied = model_row(stir, width, 8.0);
    for at in [3, 259, 70_001, 200_000, width - 1] {
        if let Some(own) = tied.get_mut(at) {
            *own = 20.0;
        }
    }
    rows.push(tied);
    // the nucleus boundary inside a run of equal values, found by index
    let mut run = model_row(stir, width, 6.0);
    for own in run.iter_mut().skip(7).step_by(80).take(3_000) {
        *own = 9.0;
    }
    rows.push(run);
    let mut zeros = vec![-0.0_f32; width];
    for own in zeros.iter_mut().skip(5).step_by(997) {
        *own = 0.0;
    }
    zeros[width / 2] = -1.0;
    rows.push(zeros);
    let subnormal =
        |i: usize| f32::from_bits(1 + (i as u32).wrapping_mul(2_654_435_761) % 0x007f_ffff);
    rows.push((0..width).map(subnormal).collect());
    let mut levels: Vec<f32> = (0..width)
        .map(|_| match stir.next() % 97 {
            0 | 1 => f32::NEG_INFINITY,
            word => (word % 9) as f32 * 0.25,
        })
        .collect();
    levels[width / 3] = 2.0;
    rows.push(levels);
    let mut nan = model_row(stir, width, 8.0);
    nan[width / 4] = f32::NAN;
    rows.push(nan);
    let mut infinite = model_row(stir, width, 8.0);
    infinite[width - 1] = f32::INFINITY;
    rows.push(infinite);
    rows.push(vec![f32::NEG_INFINITY; width]);
    rows
}

fn parameters() -> Vec<SamplingParamsRepr> {
    let sets = [
        (1.0_f32, 0.95_f32, 20_u32),
        (0.7, 0.95, 0),
        (1.0, 1.0, 0),
        (0.7, 0.8, 0),
        (2.0, 0.99, 0),
        (0.1, 0.95, 0),
        (1.0, 1.0e-6, 0),
        (1.0, 0.95, 1),
        (1.5, 0.5, 40),
        (1.0, 0.9, 2_000),
    ];
    let own = sets.iter().enumerate();
    own.map(|(at, &(temperature, top_p, top_k))| SamplingParamsRepr {
        temperature,
        top_p,
        top_k,
        soft_cap: 0.0,
        seed: 0x1234_5678_9abc_def0 ^ u64::from(top_k) ^ (at as u64) << 40,
        position: 8_191 + at as u64,
    })
    .collect()
}

/// The sixteen largest finite elements of `row`, in rank order.
fn top_sixteen(row: &[f32]) -> Vec<u32> {
    let mut best: Vec<(f32, u32)> = Vec::with_capacity(17);
    for (index, value) in row.iter().enumerate().filter(|(_, own)| own.is_finite()) {
        let place = best.iter().position(|(held, _)| value > held);
        let place = place.unwrap_or(best.len());
        if place < 16 {
            best.insert(place, (*value, index as u32));
            best.truncate(16);
        }
    }
    best.iter().map(|(_, index)| *index).collect()
}

/// Proposals for `row`: a drafter near the target, one equal to it on its candidates, and point masses on the first two
/// candidates and far down the ranking.
fn proposals(row: &[f32], params: &SamplingParamsRepr, stir: &mut Stir) -> Vec<DraftProposalRepr> {
    let top = top_sixteen(row);
    let mut list = vec![DraftProposalRepr::point((row.len() / 3) as u32)];
    list.extend(top.iter().take(2).map(|own| DraftProposalRepr::point(*own)));
    let exact: Vec<f32> = top.iter().map(|own| row[*own as usize]).collect();
    let perturbed: Vec<f32> = exact
        .iter()
        .map(|own| own + (stir.unit() - 0.5) * 2.0)
        .collect();
    for scores in [&perturbed, &exact] {
        for counter in 0..2 {
            let at = params.at_row(counter * 7);
            list.extend(DraftProposalRepr::drawn(&top, scores, &at));
        }
    }
    list
}

/// One row to judge: which, under what, against which draft.
type Case = (u32, SamplingParamsRepr, DraftProposalRepr);

/// The buffers of a launch over `cases`: the list, its shape and the records.
fn launch(
    opened: &Opened,
    width: usize,
    cases: &[Case],
) -> (
    crate::device::MetalBuffer,
    SampleShape,
    crate::device::MetalBuffer,
) {
    let mut list: Vec<u8> = cases.iter().flat_map(|own| own.0.to_le_bytes()).collect();
    list.resize(list.len().next_multiple_of(8), 0);
    let params_offset = list.len() as u32;
    list.extend(cases.iter().flat_map(|own| sample_params_bytes(&own.1)));
    for (_, params, draft) in cases {
        let mut record = [0; JUDGED_DRAFT_BYTES];
        let own = JudgedDraft::of(params, Some(draft)).expect("a draft the definition judges");
        own.write(&mut record);
        list.extend(record);
    }
    let shape =
        SampleShape::new(cases.len() as u32, width as u32, 0, 0, params_offset).expect("a shape");
    let records = opened
        .device
        .allocate(shape.output_bytes())
        .expect("records");
    (filled(&opened.device, &list), shape, records)
}

/// The device's records of `cases`, in their order.
fn judged(
    opened: &Opened,
    values: &crate::device::MetalBuffer,
    width: usize,
    cases: &[Case],
) -> Vec<SpeculativePickRepr> {
    let (list, shape, mut records) = launch(opened, width, cases);
    let picks = &opened.kernels.picks;
    let dispatch = picks.judge_rows_f32(shape, values, &list, &mut records);
    opened
        .device
        .run(&[dispatch.expect("a dispatch")])
        .expect("it runs");
    let word = |own: &[u8; 16], at: usize| u32::from_le_bytes([0, 1, 2, 3].map(|b| own[at + b]));
    let own = records.as_bytes().as_chunks::<16>().0.iter();
    own.map(|own| SpeculativePickRepr {
        token: word(own, 0),
        verdict: word(own, 4),
        candidates: word(own, 8),
        reserved: word(own, 12),
    })
    .collect()
}

/// **`judge_rows_f32` is `SpeculativePickRepr::of_row` word for word**, a row's record the same beside sixty-three others,
/// in the reverse order and alone.
///
/// **Mutation.** A nucleus cut one element early or late, a tie broken by the higher index, a residual that forgets a
/// candidate, a product kept to 64 bits, or another purpose of the counter: this fails.
#[test]
#[ignore = "opens the Metal device"]
fn judged_pick_is_the_definition_word_for_word() {
    let Some(opened) = open() else { return };
    let mut stir = Stir(0x5eed_5a3d);
    let (mut kept, mut residual, mut none, mut checked) = (0, 0, 0, 0);
    for width in [
        17_usize, 257, 1_025, 2_049, 65_537, 151_936, VOCABULARY, 262_144,
    ] {
        let rows = rows(&mut stir, width);
        let bytes: Vec<u8> = rows.iter().flat_map(|row| f32_bytes(row)).collect();
        let values = filled(&opened.device, &bytes);
        let mut cases: Vec<(Case, SpeculativePickRepr)> = Vec::new();
        for (index, row) in rows.iter().enumerate() {
            for params in parameters() {
                for draft in proposals(row, &params, &mut stir) {
                    if JudgedDraft::of(&params, Some(&draft)).is_some() {
                        let want = SpeculativePickRepr::of_row(row, &params, Some(&draft));
                        cases.push(((index as u32, params, draft), want));
                    }
                }
            }
        }
        for own in cases.chunks(64) {
            let (asked, want): (Vec<Case>, Vec<SpeculativePickRepr>) = own.iter().copied().unzip();
            let got = judged(&opened, &values, width, &asked);
            for ((case, want), got) in asked.iter().zip(&want).zip(&got) {
                assert_eq!(
                    got, want,
                    "width {width} row {} {:?} {:?}",
                    case.0, case.1, case.2
                );
                kept += usize::from(want.verdict == SPECULATIVE_KEPT);
                residual += usize::from(want.verdict == SPECULATIVE_RESIDUAL);
                none += usize::from(want.verdict == u32::MAX);
                checked += 1;
            }
            let reversed: Vec<Case> = asked.iter().rev().copied().collect();
            let again = judged(&opened, &values, width, &reversed);
            assert!(
                again.iter().rev().eq(want.iter()),
                "width {width}: reversed"
            );
            let alone = judged(&opened, &values, width, &asked[..1]);
            assert_eq!(alone[0], want[0], "width {width}: alone");
        }
    }
    eprintln!(
        "JUDGED {checked} rows: {kept} kept, {residual} of the residual, {none} with no number"
    );
    assert!(
        kept > 500 && residual > 500 && none > 100,
        "every verdict was answered"
    );
}

/// **The answered tokens follow the target's nucleus whatever the drafter is**, and the draft is kept as often as
/// `sum min(p_t, p_d)` says: four thousand counters of one row, the draft drawn anew at each.
#[test]
#[ignore = "opens the Metal device"]
fn judged_pick_answers_the_targets_distribution() {
    let Some(opened) = open() else { return };
    let mut stir = Stir(0x5eed_0777);
    let row = model_row(&mut stir, 2_048, 3.0);
    let top = top_sixteen(&row);
    let scores: Vec<f32> = top
        .iter()
        .map(|own| row[*own as usize] * 0.6 + stir.unit() * 2.0)
        .collect();
    let values = filled(&opened.device, &f32_bytes(&row));
    let params = SamplingParamsRepr {
        temperature: 1.3,
        top_p: 0.95,
        top_k: 0,
        soft_cap: 0.0,
        seed: 77,
        position: 0,
    };
    const DRAWS: u64 = 4_096;
    let cases: Vec<Case> = (0..DRAWS)
        .map(|at| {
            let own = params.at_row(at);
            let draft = DraftProposalRepr::drawn(&top, &scores, &own).expect("a draft");
            (0, own, draft)
        })
        .collect();
    let (chance, _, _) =
        tenta_device::plugin::repr::speculative_acceptance(&row, &params, &cases[0].2)
            .expect("a chance");
    let got: Vec<SpeculativePickRepr> = cases
        .chunks(64)
        .flat_map(|own| judged(&opened, &values, row.len(), own))
        .collect();
    let whole: Vec<u32> = (0..DRAWS)
        .map(|at| {
            let own = SamplingParamsRepr {
                seed: 78,
                ..params.at_row(at)
            };
            tenta_device::plugin::repr::SampledPickRepr::of_row(&row, &own).token
        })
        .collect();
    let kept = got
        .iter()
        .filter(|own| own.verdict == SPECULATIVE_KEPT)
        .count() as f64;
    let share = kept / DRAWS as f64;
    eprintln!("JUDGED kept {share:.3} of the drafts, {chance:.3} expected");
    assert!(
        (share - chance).abs() < 0.03,
        "kept {share}, expected {chance}"
    );
    for token in top {
        let judged = got.iter().filter(|own| own.token == token).count() as f64 / DRAWS as f64;
        let drawn = whole.iter().filter(|own| **own == token).count() as f64 / DRAWS as f64;
        eprintln!("JUDGED token {token}: {judged:.4} judged, {drawn:.4} drawn");
        assert!(
            (judged - drawn).abs() < 0.04,
            "token {token}: {judged} against {drawn}"
        );
    }
}

/// The judged pick's time beside the plain draw's over rows shaped like a model's (a figure for the note, no bound).
#[test]
#[ignore = "opens the Metal device"]
fn judged_pick_speed() {
    let Some(opened) = open() else { return };
    let mut stir = Stir(0x5eed_71e1);
    let rows: Vec<Vec<f32>> = (0..16)
        .map(|_| model_row(&mut stir, VOCABULARY, 6.0))
        .collect();
    let bytes: Vec<u8> = rows.iter().flat_map(|row| f32_bytes(row)).collect();
    let values = filled(&opened.device, &bytes);
    let params = SamplingParamsRepr {
        temperature: 0.7,
        top_p: 0.95,
        top_k: 0,
        soft_cap: 0.0,
        seed: 5,
        position: 9,
    };
    for count in [1_usize, 5, 15] {
        // a draft far down the ranking is refused, so the residual is walked: the longest road
        let own = |at: usize| {
            (
                at as u32,
                params,
                DraftProposalRepr::point(top_sixteen(&rows[at])[5]),
            )
        };
        let cases: Vec<Case> = (0..count).map(own).collect();
        let (list, shape, mut records) = launch(&opened, VOCABULARY, &cases);
        for judge in [false, true] {
            let mut best = f64::MAX;
            for _ in 0..30 {
                let picks = &opened.kernels.picks;
                let dispatch = if judge {
                    picks.judge_rows_f32(shape, &values, &list, &mut records)
                } else {
                    picks.sample_rows_f32(shape, &values, &list, &mut records)
                };
                let report = opened
                    .device
                    .run(&[dispatch.expect("a dispatch")])
                    .expect("it runs");
                best = best.min(report.gpu_seconds);
            }
            let name = if judge { "judged" } else { "drawn" };
            eprintln!("JUDGED {count} rows {name}: {:.0} us", best * 1e6);
        }
    }
}
