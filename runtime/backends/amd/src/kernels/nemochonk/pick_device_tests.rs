// =============================================================================
// File: pick_device_tests.rs
// Description: Nano peaks, greedy records, draws and point judgments against the host, alone and in mixed batches on one card and two.
// Example: cargo test --release -p tenta-backend-amd --lib nemochonk::pick_device_tests -- --ignored --nocapture
// =============================================================================

use super::matrix_device_tests::runner;
use super::pick::{HALF, PeakSource, PickRows, ROW_BYTES, greedy, local, peaks};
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
        let mask = PickRows::over((0..rows).map(selected));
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
/// Both the row on its own and the same row inside a full step. Reuse the parameter
/// banks and scratch, and leave holes for a cut or a general proposal in a mixed step.
#[test]
#[ignore = "opens /dev/kfd on one R9700 and then both"]
fn the_lane_sums_draw_the_same_word_alone_and_together() -> std::io::Result<()> {
    for ranks in [1, 2, 4] {
        sampled_on(ranks)?;
    }
    Ok(())
}

fn sampled_on(shards: usize) -> std::io::Result<()> {
    // Four local shards on the first card exercise the order past two ranks.
    let count = if shards == 4 { 1 } else { shards };
    use super::plan::copied_quads;
    use super::round::{NextToken, StepAsk, StepToken, submit_step};
    use super::sample::{self, DrawGroup, DrawRank};
    use super::script::{Joint, Script, Signals, finished, submitted};
    use crate::discovery::Device;
    use crate::kernels::qwen::{DispatchRunner, JudgedProposal};
    use crate::submit::NativeContext;
    use tenta_device::plugin::repr::{
        DraftProposalRepr, SampledPickRepr, SamplingParamsRepr, SpeculativePickRepr,
    };

    let contexts = [Device::First, Device::Second]
        .into_iter()
        .take(count)
        .map(NativeContext::open)
        .collect::<std::io::Result<Vec<_>>>()?;
    let mut runners = contexts
        .iter()
        .cloned()
        .map(DispatchRunner::open_unprobed_on)
        .collect::<std::io::Result<Vec<_>>>()?;
    let alloc = |rank: usize, bytes: usize| {
        Joint::of(
            runners[rank].allocate_device(bytes as u64)?,
            contexts.get(1 - rank),
        )
    };
    let mut scores = alloc(0, MOST_STEP_ROWS * BYTES)?;
    let mut second = alloc(count - 1, MOST_STEP_ROWS * BYTES / 2)?;
    let shares = alloc(0, MOST_STEP_ROWS * ROW_BYTES)?;
    let mut params = (0..shards)
        .map(|rank| alloc(rank % count, MOST_STEP_ROWS * sample::PARAM_BYTES))
        .collect::<std::io::Result<Vec<_>>>()?;
    let work = (0..shards)
        .map(|rank| alloc(rank % count, sample::room(MOST_STEP_ROWS, shards)))
        .collect::<std::io::Result<Vec<_>>>()?;
    let mut signals = Signals::open(&contexts[0], contexts.get(1), sample::SIGNALS + 2)?;
    let mut page = runners[0].allocate(PAGE as u64)?;
    let mut expected = Vec::new();
    let mut asks = Vec::new();
    let mut noise = Noise(94103);
    for at in 0..MOST_STEP_ROWS {
        let p = SamplingParamsRepr {
            temperature: [0.7, 1., 1.9][at % 3],
            top_p: 1.,
            top_k: 0,
            soft_cap: 0.,
            seed: !noise.next(),
            position: at as u64 * 1741 + ((at as u64) << 40),
        };
        let mut row = if at < 32 {
            logits(at)
        } else {
            noise.row(WIDTH, 20.)
        };
        let mut x = noise.next() as u32 % WIDTH as u32;
        match at {
            32..=34 => row.fill(0.),
            35..=38 => {
                row.fill(f32::NEG_INFINITY);
                let id = if at < 37 { HALF - 1 } else { HALF };
                row[id] = 1.;
                if at % 2 == 1 {
                    x = id as u32;
                }
            }
            39..=43 => {
                row.fill(f32::NEG_INFINITY);
                row[31] = 1.;
                row[HALF + 31] = 1.;
                x = 31;
            }
            44..=47 => {
                row.fill(f32::NEG_INFINITY);
                row[WIDTH - 1] = 0.;
                row[0] = -0.;
                x = (WIDTH - 1) as u32;
            }
            _ if at >= 48 && at % 5 == 1 => row[x as usize] = 28.,
            _ => {}
        }
        let (ask, record) = if at % 3 == 2 {
            let answer = SampledPickRepr::of_row(&row, &p);
            (
                StepAsk::Sampled(p),
                [answer.token, answer.candidates, answer.draws, 0],
            )
        } else {
            let proposal = DraftProposalRepr::point(x);
            let judge = JudgedProposal::of(&proposal, &p, WIDTH).unwrap();
            let answer = SpeculativePickRepr::of_row(&row, &p, Some(&proposal));
            (
                StepAsk::Judged(p, judge),
                [answer.token, answer.verdict, answer.candidates, 0],
            )
        };
        scores.buffer.write_f32(at * BYTES, &row)?;
        second.buffer.write_f32(at * BYTES / 2, &row[HALF..])?;
        asks.push(NextToken {
            seat: 0,
            position: 0,
            token: StepToken::Given(1),
            ask,
            left: None,
        });
        expected.push(record);
    }
    let all = std::iter::once((0, MOST_STEP_ROWS, false));
    let solo = (0..MOST_STEP_ROWS).map(|i| (i, 1, false));
    for (first, rows, mixed) in all.chain(solo).chain([(0, MOST_STEP_ROWS, true)]) {
        let slice = &mut asks[first..first + rows];
        if mixed {
            for (at, row) in slice.iter_mut().enumerate() {
                if at % 4 == 0 {
                    match &mut row.ask {
                        StepAsk::Sampled(p) => p.top_p = 0.95,
                        StepAsk::Judged(p, _) if at % 8 == 0 => p.soft_cap = 3.,
                        StepAsk::Judged(p, _) => p.top_k = 40,
                        _ => unreachable!(),
                    }
                }
            }
        }
        let mask = sample::selected(slice);
        let bytes = sample::parameters(slice);
        for p in &mut params {
            p.buffer.write(0, &bytes)?;
        }
        let low = past(scores.buffer.va(), first * WIDTH);
        let high = past(second.buffer.va(), first * HALF);
        let parts = shares.buffer.va();
        let ranks = (0..shards)
            .map(|rank| DrawRank {
                logits: if count == 1 {
                    past(low, rank * (WIDTH / shards))
                } else if rank == 0 {
                    low
                } else {
                    high
                },
                stride: if count == 1 { WIDTH } else { WIDTH >> rank },
                params: params[rank].buffer.va(),
                work: work[rank].buffer.va(),
            })
            .collect::<Vec<_>>();
        let mut scripts = (0..2 * count)
            .map(|_| Script::default())
            .collect::<Vec<_>>();
        if count == 1 {
            scripts[0].stage(local(rows, low, parts, mask)?);
        } else {
            let mut lower = peaks(rows, low, parts, PeakSource::Lower)?;
            let mut upper = peaks(rows, low, parts, PeakSource::Peer(high))?;
            mask.set(&mut lower);
            mask.set(&mut upper);
            scripts[0].stage([lower]);
            scripts[2].stage([upper]);
            scripts[2].step_post(signals.va())?;
            scripts[2].stage([copied_quads(high, high, 1)?]);
            scripts[0].wait(signals.va())?;
        }
        let group = DrawGroup {
            ranks: &ranks,
            rows,
            mask,
            peaks: parts,
            words: page.va(),
            records: page.va() + PICK_RECORDS_OFFSET as u64,
        };
        if shards == count {
            group.append(&mut scripts, super::script::signal_at(signals.va(), 2))?;
        } else {
            group.on_one_queue(&mut scripts[0]);
        }
        page.write(0, &[0x5a; PAGE])?;
        signals.raise()?;
        let scripts = scripts.into_iter().step_by(2).collect::<Vec<_>>();
        let mut queues = runners.iter_mut();
        let (tickets, mut outcome) = submit_step(
            &scripts,
            |script| {
                let queue = queues
                    .next()
                    .ok_or_else(|| super::refused("a draw test without its queue"))?;
                submitted(queue, &script.whole(), None)
            },
            |script| signals.release_posts(script),
        );
        // A queue that started can still owe a peer a post. Drain all started queues, even on a refusal.
        for ((runner, script), ticket) in runners.iter_mut().zip(&scripts).zip(&tickets).rev() {
            let waited = finished(runner, ticket, &script.plan, None);
            if waited.is_err() {
                outcome = outcome.and(signals.release_posts(script));
            }
            outcome = outcome.and(waited);
        }
        outcome?;
        let mut answer = [0; PAGE];
        page.read(0, &mut answer)?;
        for at in 0..rows {
            let record = if mixed && at % 4 == 0 {
                [0x5a5a5a5a; 4]
            } else {
                expected[first + at]
            };
            assert_eq!(
                words(&answer[at * 4..]),
                [record[0]],
                "{count} cards, {shards} ranks, row {first}+{at}, mixed {mixed}"
            );
            assert_eq!(
                words(&answer[PICK_RECORDS_OFFSET + at * 16..]),
                record,
                "{count} cards, {shards} ranks, row {first}+{at}, mixed {mixed}"
            );
        }
    }
    Ok(())
}
