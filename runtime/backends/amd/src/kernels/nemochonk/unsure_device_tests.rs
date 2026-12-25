// =============================================================================
// File: unsure_device_tests.rs
// Description: Card tests of the recurrence over rows that may be taken back: the bits of the same rows stepped one after another, records that stay as they are, and records that take the rows that stay.
// Example: cargo test --release -p tenta-backend-amd nemochonk::unsure_device_tests -- --ignored --test-threads=1
// =============================================================================

use super::matrix_device_tests::{read, runner};
use super::plan_tests::Noise;
use super::seats::ENTRY_BYTES;
use super::step::{StepDelta, StepMix};
use super::unsure::{Run, UnsureDelta, UnsureMix};
use crate::kernels::program::Dispatch;
use crate::kernels::qwen::DispatchRunner;
use crate::memory::MemoryBuffer;

/// The heads of a card of a pair, and the words of a row of their projections, rates and answers.
const HEADS: usize = 12;
const CHANNELS: usize = HEADS * 704;
const RATES: usize = HEADS * 4;
const ANSWERS: usize = HEADS * 64;
/// Bytes of a record of one layer: its states, then its past rows.
const STATES: usize = HEADS * 64 * 128 * 4;
const PAST: usize = 3 * CHANNELS * 4;
const RECORD: usize = STATES + PAST;

fn bytes_of(words: &[f32]) -> Vec<u8> {
    words.iter().flat_map(|word| word.to_le_bytes()).collect()
}

fn on_card(runner: &DispatchRunner, bytes: &[u8]) -> MemoryBuffer {
    let mut buffer = runner
        .allocate_device((bytes.len() + 16 * 1024) as u64)
        .unwrap();
    buffer.write(0, bytes).unwrap();
    buffer
}

fn floats(bytes: &[u8]) -> Vec<f32> {
    let words = bytes.as_chunks::<4>().0.iter();
    words.map(|&word| f32::from_le_bytes(word)).collect()
}

/// Rows of the rates a step computes: the exponent of a decay, then three strengths, a plane of heads each.
fn rates(noise: &mut Noise, rows: usize) -> Vec<f32> {
    let decay = noise.row(rows * HEADS, 0.1);
    let strengths = noise.row(rows * 3 * HEADS, 0.5);
    let mut rates = Vec::with_capacity(rows * RATES);
    for row in 0..rows {
        rates.extend(decay[row * HEADS..][..HEADS].iter().map(|x| -x.abs()));
        rates.extend(
            strengths[row * 3 * HEADS..][..3 * HEADS]
                .iter()
                .map(|x| x.abs()),
        );
    }
    rates
}

/// The planes of a layer's rows on the card.
struct Layer {
    projected: MemoryBuffer,
    taps: MemoryBuffer,
    rates: MemoryBuffer,
    mixed: MemoryBuffer,
    answers: MemoryBuffer,
}

impl Layer {
    /// The two packets of one row of one seat, whose record both step.
    fn step(&self, row: usize, entry: u64) -> [Dispatch; 2] {
        let at = |plane: &MemoryBuffer, words: usize| plane.va() + (row * words * 4) as u64;
        let mix = StepMix {
            mixed: at(&self.mixed, CHANNELS),
            projected: at(&self.projected, CHANNELS),
            entries: entry,
            taps: self.taps.va(),
            heads: HEADS,
            history: STATES,
            rows: 1,
        };
        let delta = StepDelta {
            mixed: at(&self.mixed, CHANNELS),
            rates: at(&self.rates, RATES),
            entries: entry,
            to: at(&self.answers, ANSWERS),
            heads: HEADS,
            state: 0,
            rows: 1,
        };
        [mix.packet().unwrap(), delta.packet().unwrap()]
    }
    fn unsure(
        &self,
        [mixed, walked]: [u64; 2],
        [rows, runs]: [usize; 2],
        kept: bool,
    ) -> [Dispatch; 2] {
        let mix = UnsureMix {
            mixed: self.mixed.va(),
            projected: self.projected.va(),
            runs: mixed,
            taps: self.taps.va(),
            heads: HEADS,
            history: STATES,
            count: rows,
            kept,
        };
        let delta = UnsureDelta {
            mixed: self.mixed.va(),
            rates: self.rates.va(),
            runs: walked,
            to: self.answers.va(),
            heads: HEADS,
            state: 0,
            count: runs,
            kept,
        };
        [mix.packet().unwrap(), delta.packet().unwrap()]
    }
    fn left(&self, runner: &mut DispatchRunner, rows: usize) -> [Vec<u8>; 2] {
        [
            read(runner, &self.mixed, rows * CHANNELS * 4),
            read(runner, &self.answers, rows * ANSWERS * 4),
        ]
    }
}

/// Runs of every length a verify has, in one launch, against the same rows stepped one by one.
#[test]
#[ignore = "runs on a card"]
fn rows_that_may_be_taken_back_have_the_bits_of_rows_stepped_one_by_one() {
    let mut runner = runner();
    let mut noise = Noise(0x51de);
    let lengths = [1, 4, 2, 6, 3, 1, 5];
    let keeps = [1, 2, 0, 6, 1, 0, 4];
    let rows = lengths.iter().sum::<usize>();
    let layer = Layer {
        projected: on_card(&runner, &bytes_of(&noise.row(rows * CHANNELS, 2.))),
        taps: on_card(&runner, &bytes_of(&noise.row(CHANNELS * 4, 1.))),
        rates: on_card(&runner, &bytes_of(&rates(&mut noise, rows))),
        mixed: on_card(&runner, &vec![0; rows * CHANNELS * 4]),
        answers: on_card(&runner, &vec![0; rows * ANSWERS * 4]),
    };
    let records = lengths.map(|_| bytes_of(&noise.row(RECORD / 4, 0.7)));
    let seats = records.each_ref().map(|record| on_card(&runner, record));
    let mut first = 0;
    let runs = lengths.iter().zip(&seats).map(|(&rows, seat)| {
        first += rows;
        Run {
            record: seat.va(),
            first: first - rows,
            rows,
        }
    });
    let runs = runs.collect::<Vec<_>>();
    // More runs than seats, as a pass has them.
    let tables =
        [Run::mixed(&runs), Run::walked(&runs, rows)].map(|table| on_card(&runner, &table));
    let tables = tables.each_ref().map(MemoryBuffer::va);
    runner
        .submit(&layer.unsure(tables, [rows; 2], false))
        .unwrap();
    let together = layer.left(&mut runner, rows);
    for (seat, record) in seats.iter().zip(&records) {
        assert!(read(&mut runner, seat, RECORD) == *record, "a record moved");
    }
    // What each seat's record is behind so many of its rows, stepped one by one.
    let mut behind = Vec::new();
    for (run, record) in runs.iter().zip(&records) {
        let seat = on_card(&runner, record);
        let mut entry = seat.va().to_le_bytes().to_vec();
        entry.resize(ENTRY_BYTES, 0);
        let entry = on_card(&runner, &entry);
        let mut left = vec![record.clone()];
        for row in run.first..run.first + run.rows {
            runner.submit(&layer.step(row, entry.va())).unwrap();
            left.push(read(&mut runner, &seat, RECORD));
        }
        behind.push(left);
    }
    let alone = layer.left(&mut runner, rows);
    for (what, words, (card, step)) in [
        ("mixed", CHANNELS, (&together[0], &alone[0])),
        ("answers", ANSWERS, (&together[1], &alone[1])),
    ] {
        for row in 0..rows {
            let [card, step] =
                [card, step].map(|plane| floats(&plane[row * words * 4..][..words * 4]));
            assert!(step.iter().all(|x| x.is_finite()) && step.iter().any(|x| *x != 0.));
            let bits = |row: &[f32]| row.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            assert!(bits(&card) == bits(&step), "{what} of row {row}");
        }
    }
    // The rows that stay go into the records.
    let kept = runs
        .iter()
        .zip(keeps)
        .map(|(run, rows)| Run { rows, ..*run });
    let kept = kept.collect::<Vec<_>>();
    let ends = Run::ends(&kept);
    let count = ends.len() / 16;
    let tables = [ends, Run::walked(&kept, kept.len())].map(|table| on_card(&runner, &table));
    let tables = tables.each_ref().map(MemoryBuffer::va);
    let mut packets = layer.unsure(tables, [count, kept.len()], true);
    // Neither reads what the other writes.
    packets[1].barrier = false;
    runner.submit(&packets).unwrap();
    for (at, ((seat, kept), left)) in seats.iter().zip(keeps).zip(&behind).enumerate() {
        let record = read(&mut runner, seat, RECORD);
        for (part, name) in [(0..STATES, "state"), (STATES..RECORD, "past rows")] {
            assert!(
                record[part.clone()] == left[kept][part],
                "the {name} of seat {at} behind {kept} rows"
            );
        }
    }
}
