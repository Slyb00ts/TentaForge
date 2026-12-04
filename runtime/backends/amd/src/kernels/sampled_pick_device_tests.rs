// =============================================================================
// File: sampled_pick_device_tests.rs
// Description: The sampled pick program (ABI 45 group 42) on the card against `SampledPickRepr::of_row`: adversarial and model-shaped rows under many parameters, every record and selection word equal, and every row's answer the same alone and beside other rows.
// Example: cargo test -p tenta-backend-amd --features amd --lib sampled_pick -- --ignored --nocapture
// =============================================================================

//! **What the sampled pick program promises**: its record is `SampledPickRepr::of_row` of the row
//! it drew from under the row's own parameters, word for word, and its selection word is the
//! record's token. The rows are built to break a program that is wrong about the definition: ties
//! at the peak and across the draw order, signed zeros, subnormal and tiny values, `NaN`, positive
//! and negative infinity, a flat row (the widest nucleus), a peaked one (the narrowest), lengths
//! that end inside a sweep, top-k bounds of one, a few and none, and nucleus masses from almost
//! nothing to one. A row's answer is a function of its row and parameters alone: the same row is
//! drawn alone and beside 63 others in one plan, and both answers are its `of_row`.

use super::program::{Dispatch, Program};
use super::qwen::{DispatchRunner, sampled_pick_arguments};
use tenta_device::plugin::repr::{SampledPickRepr, SamplingParamsRepr};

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
    for length in [1_usize, 7, 255, 257, 2_049, 65_537, 151_936, 262_144] {
        let name: &'static str = Box::leak(format!("length-{length}").into_boxed_str());
        rows.push((name, model_row(&mut stir, length, 6.0)));
    }
    rows
}

fn parameters() -> Vec<SamplingParamsRepr> {
    let mut list = Vec::new();
    for (temperature, top_p, top_k) in [
        (1.0_f32, 0.95_f32, 0_u32),
        (1.0, 1.0, 0),
        (0.7, 0.8, 0),
        (2.0, 0.99, 0),
        (0.1, 0.95, 0),
        (1.0, 1.0e-6, 0),
        (1.0, 0.95, 1),
        (1.0, 1.0, 3),
        (1.5, 0.5, 40),
    ] {
        list.push(SamplingParamsRepr {
            temperature,
            top_p,
            top_k,
            soft_cap: 0.0,
            seed: 0x1234_5678_9abc_def0 ^ u64::from(top_k),
            position: 8_191 + list.len() as u64,
        });
    }
    list
}

fn bytes_of(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

fn record_of(bytes: &[u8]) -> SampledPickRepr {
    let word = |at: usize| u32::from_le_bytes(bytes[at..at + 4].try_into().expect("four bytes"));
    SampledPickRepr {
        token: word(0),
        candidates: word(4),
        draws: word(8),
        reserved: word(12),
    }
}

/// **Every row under every parameter set, one dispatch each, all in one plan**: the record is
/// `of_row`'s and the selection word its token.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn the_sampled_pick_program_answers_of_row() {
    let mut runner = DispatchRunner::open().expect("a card");
    let rows = rows();
    let parameters = parameters();
    let mut wrong = Vec::new();
    for (name, row) in &rows {
        let mut input = runner
            .allocate_device((row.len() * 4) as u64)
            .expect("the row");
        input.write(0, &bytes_of(row)).expect("written");
        let mut words = runner.allocate(4_096).expect("the words");
        words.write(0, &[0xa5; 4_096]).expect("armed");
        let plan: Vec<Dispatch> = parameters
            .iter()
            .enumerate()
            .map(|(at, params)| Dispatch {
                program: Program::F32SampledPick,
                barrier: at == 0,
                workgroups: 1,
                arguments: sampled_pick_arguments(
                    words.va() + (at * 4) as u64,
                    input.va(),
                    row.len(),
                    words.va() + 1_024 + (at * 16) as u64,
                    params,
                ),
            })
            .collect();
        runner.submit(&plan).expect("submitted");
        let mut answered = vec![0_u8; 4_096];
        words.read(0, &mut answered).expect("read");
        for (at, params) in parameters.iter().enumerate() {
            let expected = SampledPickRepr::of_row(row, params);
            let record = record_of(&answered[1_024 + at * 16..1_024 + at * 16 + 16]);
            let word = u32::from_le_bytes(answered[at * 4..at * 4 + 4].try_into().expect("four"));
            println!(
                "sampled-pick row={name} length={} params={at} expected={expected:?} \
                 record={record:?} word={word}",
                row.len()
            );
            if record != expected || word != expected.token {
                wrong.push(format!("{name}/{at}"));
            }
            if record
                .admit(u32::try_from(row.len()).expect("a length"))
                .is_err()
            {
                wrong.push(format!("{name}/{at} admission"));
            }
        }
    }
    assert!(wrong.is_empty(), "answered wrongly: {wrong:?}");
}

/// **A row's answer is its own, alone and beside others** (the one-path rule): sixty-four rows,
/// each with parameters of its own and a counter of its own, drawn in one plan side by side; then
/// each row alone, in a plan of its own, and in the reverse order. Every answer is `of_row`'s, so
/// the three are equal; four hundred counters of one model row besides, every one `of_row`'s.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn a_rows_sampled_pick_is_the_same_alone_and_beside_other_rows() {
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
    let parameters: Vec<SamplingParamsRepr> = (0..ROWS)
        .map(|row| SamplingParamsRepr {
            temperature: [1.0, 0.6, 1.3, 0.9][row % 4],
            top_p: [0.95, 0.9, 1.0, 0.5][row % 4],
            top_k: [0, 0, 20, 0][row % 4],
            soft_cap: 0.0,
            seed: row as u64 * 1_000_003,
            position: 100 + row as u64,
        })
        .collect();
    let mut input = runner
        .allocate_device((logits.len() * 4) as u64)
        .expect("the rows");
    input.write(0, &bytes_of(&logits)).expect("written");
    let words = runner.allocate(4_096).expect("the words");
    let dispatch = |row: usize, first: bool| Dispatch {
        program: Program::F32SampledPick,
        barrier: first,
        workgroups: 1,
        arguments: sampled_pick_arguments(
            words.va() + (row * 4) as u64,
            input.va() + (row * VOCABULARY * 4) as u64,
            VOCABULARY,
            words.va() + 1_024 + (row * 16) as u64,
            &parameters[row],
        ),
    };
    let read = |words: &crate::memory::MemoryBuffer, row: usize| {
        let mut answered = vec![0_u8; 4_096];
        words.read(0, &mut answered).expect("read");
        record_of(&answered[1_024 + row * 16..1_024 + row * 16 + 16])
    };
    let together: Vec<Dispatch> = (0..ROWS).map(|row| dispatch(row, row == 0)).collect();
    runner.submit(&together).expect("submitted");
    let side_by_side: Vec<SampledPickRepr> = (0..ROWS).map(|row| read(&words, row)).collect();
    let reversed: Vec<Dispatch> = (0..ROWS)
        .rev()
        .map(|row| dispatch(row, row == ROWS - 1))
        .collect();
    runner.submit(&reversed).expect("submitted");
    let backwards: Vec<SampledPickRepr> = (0..ROWS).map(|row| read(&words, row)).collect();
    for row in 0..ROWS {
        runner.submit(&[dispatch(row, true)]).expect("submitted");
        let alone = read(&words, row);
        let expected = SampledPickRepr::of_row(
            &logits[row * VOCABULARY..(row + 1) * VOCABULARY],
            &parameters[row],
        );
        assert_eq!(alone, expected, "row {row} alone");
        assert_eq!(side_by_side[row], expected, "row {row} beside the others");
        assert_eq!(backwards[row], expected, "row {row} in the reverse order");
    }
    // one row, four hundred counters
    let row = &logits[..VOCABULARY];
    let mut distinct = std::collections::BTreeSet::new();
    for chunk in 0..(400 / ROWS + 1) {
        let counters: Vec<SamplingParamsRepr> = (0..ROWS)
            .map(|at| SamplingParamsRepr {
                position: (chunk * ROWS + at) as u64,
                ..parameters[0]
            })
            .collect();
        let plan: Vec<Dispatch> = counters
            .iter()
            .enumerate()
            .map(|(at, params)| Dispatch {
                program: Program::F32SampledPick,
                barrier: at == 0,
                workgroups: 1,
                arguments: sampled_pick_arguments(
                    words.va() + (at * 4) as u64,
                    input.va(),
                    VOCABULARY,
                    words.va() + 1_024 + (at * 16) as u64,
                    params,
                ),
            })
            .collect();
        runner.submit(&plan).expect("submitted");
        for (at, params) in counters.iter().enumerate() {
            let record = read(&words, at);
            assert_eq!(
                record,
                SampledPickRepr::of_row(row, params),
                "counter {}",
                params.position
            );
            distinct.insert(record.token);
        }
    }
    println!(
        "sampled-pick rows={ROWS} alone, beside and reversed equal to of_row; one row's {} counters \
         drew {} distinct tokens",
        (400 / ROWS + 1) * ROWS,
        distinct.len()
    );
}
