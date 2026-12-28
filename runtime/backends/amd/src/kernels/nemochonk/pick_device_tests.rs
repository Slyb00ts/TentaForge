// =============================================================================
// File: pick_device_tests.rs
// Description: A Nano readout split across two local buffers, every intermediate peak and final greedy record checked against the host and the full pick.
// Example: cargo test --release -p tenta-backend-amd --lib nemochonk::pick_device_tests -- --ignored --nocapture
// =============================================================================

use super::matrix_device_tests::runner;
use super::pick::{GreedyRows, HALF, PeakSource, ROW_BYTES, greedy, local, peaks};
use super::plan::past;
use super::plan_tests::Noise;
use super::step::MOST_STEP_ROWS;
use crate::kernels::program::{Dispatch, Program};
use crate::kernels::qwen::{PICK_SHARE_BYTES, argmax_pick_spread};
use crate::kernels::selection::PICK_RECORDS_OFFSET;
use tenta_device::plugin::repr::GreedyPickRepr;

const WIDTH: usize = HALF * 2;
const PART: usize = 2048;
const BYTES: usize = WIDTH * 4;
const PAGE: usize = 4096;

fn logits(row: usize) -> Vec<f32> {
    let mut values = vec![f32::NEG_INFINITY; WIDTH];
    if row == 29 || row == 30 {
        let tiny = f32::from_bits(1);
        values[HALF - 1] = if row == 29 { -tiny } else { 0. };
        values[HALF] = if row == 29 { -0. } else { tiny };
        return values;
    }
    if row == 45 {
        values[63] = 4.;
        values[64] = 4.;
        return values;
    }
    match row % 16 {
        0 => values.fill(f32::NAN),
        1 => {}
        2 => values[..HALF].fill(f32::NAN),
        3 => values[HALF..].fill(f32::NAN),
        4 => {
            values[HALF - 1] = -0.;
            values[HALF] = 0.;
        }
        5 => {
            values[PART] = 0.;
            values[WIDTH - 1] = -0.;
        }
        6 => {
            values[HALF - 2] = 3.;
            values[HALF + 13] = 3.;
        }
        7 => values[HALF] = 10.,
        8 => values[HALF - 1] = 10.,
        9 => {
            values[HALF + 1] = f32::INFINITY;
            values[WIDTH - 1] = f32::INFINITY;
        }
        10 => values.fill(-0.),
        11 => {
            values[..HALF].fill(f32::NAN);
            values[WIDTH - 1] = 7.;
        }
        12 => {
            values[HALF..].fill(f32::NAN);
            values[0] = 7.;
        }
        _ => {
            let mut noise = Noise(row as u64 + 1);
            values = noise.row(WIDTH, 20.);
            // In each group force the winner into a different stripe, lane and word.
            for group in values.as_chunks_mut::<PART>().0 {
                group[noise.next() as usize % PART] = 31.;
            }
        }
    }
    values
}

fn record(row: &[f32]) -> [u32; 4] {
    let answer = GreedyPickRepr::of_row(row);
    [answer.token, answer.candidates, answer.value, 0]
}

fn words<const N: usize>(bytes: &[u8]) -> [u32; N] {
    std::array::from_fn(|i| u32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap()))
}

/// Both halves on the same card here so the packet geometry can be tested independently of
/// transport. Reuse the planes under a different mask, including all four 32-row boundaries.
#[test]
#[ignore = "opens /dev/kfd on one R9700"]
fn every_readout_peak_and_greedy_word_agree_with_the_full_row() {
    let mut runner = runner();
    let rows = MOST_STEP_ROWS;
    let mut first = runner.allocate_device((rows * BYTES) as u64).unwrap();
    let mut second = runner.allocate_device((rows * BYTES / 2) as u64).unwrap();
    let mut page = runner.allocate(PAGE as u64).unwrap();
    let shares = runner
        .allocate_device((rows * PICK_SHARE_BYTES) as u64)
        .unwrap();
    let mut old = Vec::new();
    for at in 0..rows {
        let row = logits(at);
        first.write_f32(at * BYTES, &row).unwrap();
        second.write_f32(at * BYTES / 2, &row[HALF..]).unwrap();
        let (workgroups, arguments) = argmax_pick_spread(
            past(page.va(), at),
            past(first.va(), at * WIDTH),
            WIDTH,
            page.va() + (PICK_RECORDS_OFFSET + at * 16) as u64,
            shares.va() + (at * PICK_SHARE_BYTES) as u64,
        );
        old.push(Dispatch {
            program: Program::F32ArgmaxPick,
            barrier: at == 0,
            workgroups,
            arguments,
        });
    }
    runner.submit(&old).unwrap();
    let mut original = [0; PAGE];
    page.read(0, &mut original).unwrap();
    let mut partials = runner.allocate_device((rows * ROW_BYTES) as u64).unwrap();
    // Try both ways to make an answer, the assembled whole row and two separate readouts.
    // The part on the peer must really be copied for a row outside the mask.
    for (mixed, paired) in [(true, false), (false, false), (true, true), (false, true)] {
        let selected = |at: usize| !mixed || at.is_multiple_of(3) || at == rows - 1;
        let mask = GreedyRows::over((0..rows).map(selected));
        let mut packets = if paired {
            if mixed {
                for at in (0..rows).filter(|&at| !selected(at)) {
                    first
                        .write(at * BYTES + BYTES / 2, &vec![0x5a; BYTES / 2])
                        .unwrap();
                }
            }
            [PeakSource::Lower, PeakSource::Peer(second.va())]
                .into_iter()
                .map(|source| {
                    let mut packet = peaks(rows, first.va(), partials.va(), source).unwrap();
                    mask.set(&mut packet);
                    packet
                })
                .collect()
        } else {
            local(rows, first.va(), partials.va(), mask).unwrap()
        };
        packets[1].barrier = false;
        packets.push(
            greedy(
                rows,
                partials.va(),
                page.va(),
                page.va() + PICK_RECORDS_OFFSET as u64,
                mask,
            )
            .unwrap(),
        );
        page.write(0, &[0xa5; PAGE]).unwrap();
        partials.write(0, &vec![0xa5; rows * ROW_BYTES]).unwrap();
        runner.submit(&packets).unwrap();
        let mut actual = [0; PAGE];
        page.read(0, &mut actual).unwrap();
        for at in 0..rows {
            let row = logits(at);
            let word = at * 4;
            let position = PICK_RECORDS_OFFSET + at * 16;
            let back = at * BYTES + BYTES / 2;
            if !selected(at) {
                assert_eq!(&actual[word..word + 4], &[0xa5; 4]);
                assert_eq!(&actual[position..position + 16], &[0xa5; 16]);
                let whole = first.read_f32(back, HALF).unwrap();
                assert!(
                    whole
                        .iter()
                        .zip(&row[HALF..])
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "full row {at}"
                );
                continue;
            }
            let mut parts = [0; ROW_BYTES];
            partials.read(at * ROW_BYTES, &mut parts).unwrap();
            for (i, group) in row.as_chunks::<PART>().0.iter().enumerate() {
                let [token, count, value, _] = record(group);
                let index = if token == GreedyPickRepr::NONE_TOKEN {
                    0x7ffff
                } else {
                    token + (i * PART) as u32
                };
                let bad = group.iter().any(|&x| x.is_nan() || x == f32::INFINITY);
                let packed = index | (count << 19) | (u32::from(bad) << 31);
                assert_eq!(
                    words(&parts[i * 8..]),
                    [packed, value],
                    "row {at}, group {i}"
                );
            }
            let expected = record(&row);
            assert_eq!(words(&actual[word..]), [expected[0]], "word of row {at}");
            assert_eq!(words(&actual[position..]), expected, "record of row {at}");
            // The general pick flushes subnormal inputs in comparisons. Nano keeps their order,
            // as the prompt's host pick does. Check those two rows against the definition above.
            if !matches!(at, 29 | 30) {
                assert_eq!(
                    words(&original[word..]),
                    [expected[0]],
                    "full word of row {at}"
                );
                assert_eq!(
                    words(&original[position..]),
                    expected,
                    "full record of row {at}"
                );
            }
        }
    }
}
