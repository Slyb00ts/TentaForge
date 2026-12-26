// =============================================================================
// File: rows_device_tests.rs
// Description: The programs between the products of a NemoChonk prompt block against the host's rows, bit for bit, and their rates.
// Example: cargo test --release -p tenta-backend-amd --features amd --lib kernels::nemochonk::rows_device_tests -- --ignored --nocapture --test-threads=1
// =============================================================================

use super::block::UNIT_ROWS;
use super::host::{Attended, fold_row};
use super::matrix::{CodeWidth, NO_ROW, TILE_ROWS};
use super::matrix_device_tests::{assert_tiled, floats, read, runner};
use super::plan::{
    HEAD_WORDS, HeadPlanes, KEY_WORDS, Lines, PART_ROWS, ProductMatrix, RecurrentHome, SeatRows,
    Sheet, TileStorage, over_rows,
};
use super::plan_tests::Noise;
use super::price::TAPS;
use super::rows::{
    Change, ExpertJoin, ExpertReduction, ExpertSums, POWERS, READ_BEHIND, Read, ReadCopies,
    VISIT_WORDS, Visit, folded, prompt_stream_bytes, stream_bytes,
};
use super::sparse::HEADS;
use super::step::StepNorm;
use super::step_device_tests::gate_and_norm;
use super::{GATES, LATENT_WORDS, QUERY_WORDS, STREAM_WORDS};
use crate::kernels::program::{Dispatch, Program};
use crate::kernels::qwen::{DispatchRunner, conv_arguments, norm_arguments};
use crate::memory::MemoryBuffer;
use tenta_schedule::nemochonk::{normalized_latent, read_streams, write_streams};

pub(super) fn small(noise: &mut Noise, words: usize) -> Vec<f32> {
    (0..words)
        .map(|_| {
            let size = f32::from((noise.next() % 4001) as i16 - 2000) / 1000.;
            size * 2_f32.powi((noise.next() % 9) as i32 - 6)
        })
        .collect()
}

pub(super) fn on_card(runner: &DispatchRunner, words: &[f32]) -> MemoryBuffer {
    let bytes = words.len() * 4 + READ_BEHIND;
    let mut buffer = runner.allocate_device(bytes as u64).unwrap();
    buffer.write_f32(0, words).unwrap();
    buffer
}

pub(super) fn plane(runner: &DispatchRunner, bytes: usize) -> MemoryBuffer {
    runner
        .allocate_device((bytes + READ_BEHIND) as u64)
        .unwrap()
}

pub(super) fn same(what: &str, card: &[f32], host: &[f32]) {
    assert_eq!(card.len(), host.len(), "{what}");
    for (i, (a, b)) in card.iter().zip(host).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "{what}: word {i} is {a}, not {b}");
    }
}

/// The place of a stream's word: a row's three streams by turns of sixteen columns.
fn stream_word(row: usize, stream: usize, column: usize) -> usize {
    row * 3 * STREAM_WORDS + (column / 16 * 3 + stream) * 16 + column % 16
}

#[test]
#[ignore = "runs on a card"]
fn a_steps_visit_has_the_bits_of_the_hosts_rows() {
    let mut runner = runner();
    let mut noise = Noise(0x51ab);
    for rows in [1, 32, 37, 64] {
        let packet = |visit: &Visit| visit.stepped(ReadCopies::default(), 0);
        let first = small(&mut noise, rows * STREAM_WORDS);
        let updates = [(); 2].map(|()| small(&mut noise, rows * STREAM_WORDS));
        let words = small(&mut noise, VISIT_WORDS);
        let gains = [(); 2].map(|()| small(&mut noise, STREAM_WORDS));
        let streams = plane(&runner, stream_bytes(rows));
        let start = on_card(&runner, &first);
        let [one, two] = updates.each_ref().map(|row| on_card(&runner, row));
        let constants = on_card(&runner, &words);
        let gain = gains.each_ref().map(|gain| on_card(&runner, gain));
        let reads = [(); 2].map(|()| plane(&runner, rows * STREAM_WORDS * 4));
        let mut fault = runner.allocate_device(4096).unwrap();
        fault.write(0, &[0; 256]).unwrap();
        let [x, y] = [0, 1].map(|i| Read {
            to: reads[i].va(),
            gain: gain[i].va(),
        });
        let visit = |update: &MemoryBuffer, change, shortcut| Visit {
            streams: streams.va(),
            update: update.va(),
            change,
            read: x,
            shortcut,
            constants: constants.va(),
            fault: fault.va(),
            rows,
        };
        let second = Some(two.va());
        let steps = [
            (visit(&start, Change::Start, Some(y)), None, true),
            (
                visit(&one, Change::Update { second: None }, None),
                Some(&updates[0]),
                false,
            ),
            (visit(&one, Change::Update { second }, Some(y)), None, true),
        ];
        let mut held = (0..rows)
            .map(|row| [&first[row * STREAM_WORDS..][..STREAM_WORDS]; 3].map(<[f32]>::to_vec))
            .collect::<Vec<_>>();
        for (step, (visit, update, both)) in steps.into_iter().enumerate() {
            runner.submit(&[packet(&visit).unwrap()]).unwrap();
            let bytes = rows * STREAM_WORDS * 4;
            let [x, y] = [0, 1].map(|i| floats(&read(&mut runner, &reads[i], bytes)));
            let kept = floats(&read(&mut runner, &streams, stream_bytes(rows)));
            for (row, held) in held.iter_mut().enumerate() {
                let own = row * STREAM_WORDS..(row + 1) * STREAM_WORDS;
                if step > 0 {
                    let update = match update {
                        Some(update) => update[own.clone()].to_vec(),
                        None => updates[0][own.clone()]
                            .iter()
                            .zip(&updates[1][own.clone()])
                            .map(|(a, b)| a + b)
                            .collect(),
                    };
                    let old = held.each_ref().map(Vec::as_slice);
                    let new = write_streams(old, &words[..9], &words[9..12], &update).unwrap();
                    *held = new.map(|row| row.to_vec());
                }
                let now = held.each_ref().map(Vec::as_slice);
                let host = read_streams(now, &words[12..15], &gains[0]).unwrap();
                same(&format!("read {step} of row {row}"), &x[own.clone()], &host);
                if both {
                    let host = read_streams(now, &words[15..18], &gains[1]).unwrap();
                    same(&format!("shortcut {step} of row {row}"), &y[own], &host);
                }
                for (stream, held) in held.iter().enumerate() {
                    for (column, value) in held.iter().enumerate().step_by(7) {
                        let word = kept[stream_word(row, stream, column)];
                        assert_eq!(
                            word.to_bits(),
                            value.to_bits(),
                            "stream {stream} of row {row}"
                        );
                    }
                }
            }
            assert_eq!(read(&mut runner, &fault, 256), [0; 256]);
        }
        // one word that is no number, and only the fault of its row says so
        let mut poisoned = updates[0].clone();
        poisoned[rows * STREAM_WORDS - 1] = f32::INFINITY;
        let poisoned = on_card(&runner, &poisoned);
        let visit = visit(&poisoned, Change::Update { second: None }, None);
        runner.submit(&[packet(&visit).unwrap()]).unwrap();
        let faults = read(&mut runner, &fault, 256);
        let ill = (0..64).flat_map(|at| u32::from(at + 1 == rows).to_le_bytes());
        assert_eq!(faults, ill.collect::<Vec<_>>(), "{rows} rows");
    }
}

/// **A row's three residual streams in a prompt block**: BF16 values, and the definition of what a visit does with them.
struct HeldRow([Vec<f32>; 3]);

/// The nearest BF16 value, and of two that are as near the one whose last bit is zero.
fn halved(value: f32) -> f32 {
    let bits = value.to_bits();
    f32::from_bits(bits.wrapping_add(0x7fff + (bits >> 16 & 1)) & 0xffff_0000)
}

/// The energy of a row: each of 64 lanes sums the squares of its columns by fused steps in ascending order, eight columns of
/// every 256 of its half of the row, and the lanes join at the distances 1, 2, 8, 4 and 16, then the halves.
fn energy(row: &[f32]) -> f32 {
    let halves = row.chunks(STREAM_WORDS / 2).map(|half| {
        let mut lanes = [0_f32; 32];
        for sweep in half.chunks(256) {
            for (sum, own) in lanes.iter_mut().zip(sweep.chunks(8)) {
                *sum = own.iter().fold(*sum, |sum, x| x.mul_add(*x, sum));
            }
        }
        for far in [1, 2, 8, 4, 16] {
            lanes = std::array::from_fn(|lane| lanes[lane] + lanes[lane ^ far]);
        }
        lanes[0]
    });
    halves.sum()
}

impl HeldRow {
    /// The streams behind the update, and before they are rounded.
    fn updated(&self, words: &[f32], update: &[f32]) -> [Vec<f32>; 3] {
        let [a, b, c] = &self.0;
        std::array::from_fn(|stream| {
            let mix = &words[3 * stream..][..3];
            let gain = words[9 + stream];
            let columns = a.iter().zip(b).zip(c).zip(update);
            columns
                .map(|(((a, b), c), update)| {
                    let mixed = c.mul_add(mix[2], b.mul_add(mix[1], mix[0] * a));
                    update.mul_add(gain, mixed)
                })
                .collect()
        })
    }

    /// A normalized read of streams that are not rounded yet.
    fn read([a, b, c]: &[Vec<f32>; 3], by: &[f32], gain: &[f32]) -> Vec<f32> {
        let mixed = a.iter().zip(b).zip(c);
        let mixed = mixed.map(|((a, b), c)| c.mul_add(by[2], b.mul_add(by[1], by[0] * a)));
        let mixed = mixed.collect::<Vec<_>>();
        let scale = 1. / (energy(&mixed) / STREAM_WORDS as f32 + 1e-5).sqrt();
        let normed = mixed.iter().zip(gain);
        normed.map(|(x, gain)| x * scale * gain).collect()
    }
}

/// A visit of a prompt block leaves the definition's streams, reads and codes, whatever it is asked to leave and wherever a row
/// lies in its block, and the places of a tile behind the last row hold zeros.
#[test]
#[ignore = "runs on a card"]
fn a_prompts_visit_has_the_bits_of_its_definition() {
    let mut runner = runner();
    let mut noise = Noise(0x7b16);
    for rows in [1, 8, 9, 37, 64] {
        let updates = [(); 3].map(|()| small(&mut noise, rows * STREAM_WORDS));
        let words = small(&mut noise, VISIT_WORDS);
        let gains = [(); 2].map(|()| small(&mut noise, STREAM_WORDS));
        let streams = plane(&runner, prompt_stream_bytes(rows));
        let update = updates.each_ref().map(|row| on_card(&runner, row));
        let constants = on_card(&runner, &words);
        let gain = gains.each_ref().map(|gain| on_card(&runner, gain));
        let tile_bytes = rows.div_ceil(TILE_ROWS) * CodeWidth::Int8.tile_bytes(STREAM_WORDS);
        let mut reads = [(); 2].map(|()| plane(&runner, rows * STREAM_WORDS * 4));
        let mut tiles = [(); 2].map(|()| plane(&runner, tile_bytes));
        let mut fault = runner.allocate_device(4096).unwrap();
        fault.write(0, &[0; 256]).unwrap();
        let mut held = (0..rows)
            .map(|_| HeldRow([(); 3].map(|()| Vec::new())))
            .collect::<Vec<_>>();
        // what each visit adds, whether it has a shortcut, and whether it leaves rows and codes
        let steps = [
            (Change::Start, 0, true, (true, true)),
            (Change::Update { second: None }, 1, false, (false, true)),
            (
                Change::Update {
                    second: Some(update[2].va()),
                },
                1,
                true,
                (true, true),
            ),
            (Change::Update { second: None }, 2, true, (true, false)),
        ];
        for (step, (change, added, both, (row, codes))) in steps.into_iter().enumerate() {
            let used = 1 + usize::from(both);
            for buffer in reads.iter_mut() {
                buffer
                    .write(0, &vec![0x55; rows * STREAM_WORDS * 4])
                    .unwrap();
            }
            for buffer in &mut tiles {
                buffer.write(0, &vec![0x55; tile_bytes]).unwrap();
            }
            let [x, y] = [0, 1].map(|i| Read {
                to: if row { reads[i].va() } else { 0 },
                gain: gain[i].va(),
            });
            let visit = Visit {
                streams: streams.va(),
                update: update[added].va(),
                change,
                read: x,
                shortcut: both.then_some(y),
                constants: constants.va(),
                fault: fault.va(),
                rows,
            };
            let places = [0, 1].map(|i| if codes && i < used { tiles[i].va() } else { 0 });
            runner.submit(&[visit.packet(places).unwrap()]).unwrap();
            let bytes = rows * STREAM_WORDS * 4;
            let rows_left = [0, 1].map(|i| floats(&read(&mut runner, &reads[i], bytes)));
            let kept = read(&mut runner, &streams, prompt_stream_bytes(rows));
            let mut wanted = [Vec::new(), Vec::new()];
            for (at, held) in held.iter_mut().enumerate() {
                let own = at * STREAM_WORDS..(at + 1) * STREAM_WORDS;
                let mut add = updates[added][own.clone()].to_vec();
                if let Change::Update { second: Some(_) } = change {
                    let second = &updates[2][own.clone()];
                    add.iter_mut().zip(second).for_each(|(a, b)| *a += b);
                }
                let new = match change {
                    Change::Start => [(); 3].map(|()| add.clone()),
                    Change::Update { .. } => held.updated(&words, &add),
                };
                for (i, wanted) in wanted.iter_mut().enumerate().take(used) {
                    let host = HeldRow::read(&new, &words[12 + 3 * i..][..3], &gains[i]);
                    if row {
                        let what = format!("read {i} of step {step}, row {at} of {rows}");
                        same(&what, &rows_left[i][own.clone()], &host);
                    }
                    wanted.extend(host);
                }
                *held = HeldRow(new.map(|new| new.into_iter().map(halved).collect()));
                for (stream, held) in held.0.iter().enumerate() {
                    for (column, value) in held.iter().enumerate() {
                        let word = at * 3 * STREAM_WORDS
                            + (column / 256 * 3 + stream) * 256
                            + column % 256;
                        let word = kept[2 * word..][..2].try_into().unwrap();
                        assert_eq!(
                            u32::from(u16::from_le_bytes(word)) << 16,
                            value.to_bits(),
                            "stream {stream}, column {column} of row {at} of {rows}, step {step}"
                        );
                    }
                }
            }
            for i in 0..2 {
                let left = read(&mut runner, &tiles[i], tile_bytes);
                if codes && i < used {
                    let what = format!("codes {i} of step {step}, {rows} rows");
                    assert_tiled(&what, &left, &wanted[i], STREAM_WORDS, CodeWidth::Int8);
                } else {
                    assert!(
                        left.iter().all(|&byte| byte == 0x55),
                        "codes {i} of step {step}"
                    );
                }
                if !row || i >= used {
                    assert!(rows_left[i].iter().all(|x| x.to_bits() == 0x5555_5555));
                }
            }
            assert_eq!(read(&mut runner, &fault, 256), [0; 256]);
        }
        // one word that is no number, and only the fault of its row says so
        let mut poisoned = updates[0].clone();
        poisoned[rows * STREAM_WORDS - 1] = f32::INFINITY;
        let poisoned = on_card(&runner, &poisoned);
        let visit = Visit {
            streams: streams.va(),
            update: poisoned.va(),
            change: Change::Update { second: None },
            read: Read {
                to: reads[0].va(),
                gain: gain[0].va(),
            },
            shortcut: None,
            constants: constants.va(),
            fault: fault.va(),
            rows,
        };
        runner
            .submit(&[visit.packet([tiles[0].va(), 0]).unwrap()])
            .unwrap();
        let faults = read(&mut runner, &fault, 256);
        let ill = (0..64).flat_map(|at| u32::from(at + 1 == rows).to_le_bytes());
        assert_eq!(faults, ill.collect::<Vec<_>>(), "{rows} rows");
    }
}

/// Each card sums the experts it has in the order the row lists them, and the join adds the two parts and normalizes them as
/// the host does. A row may have all of its experts on one card, and a sum that is no number sets the fault of its row alone.
#[test]
#[ignore = "runs on a card"]
fn a_reduction_over_two_cards_has_the_bits_of_the_hosts_rows() {
    let mut runner = runner();
    let mut noise = Noise(0x77);
    let rows = 45;
    let slots = rows * GATES;
    let picks = small(&mut noise, slots * LATENT_WORDS);
    let weights = small(&mut noise, slots)
        .iter()
        .map(|w| w.abs())
        .collect::<Vec<_>>();
    let gain = small(&mut noise, LATENT_WORDS);
    let mut places = (0..slots as u32).collect::<Vec<_>>();
    for i in (1..slots).rev() {
        places.swap(i, noise.next() as usize % (i + 1));
    }
    // The first row has all its experts on the first card, the next one on the second, and the others by chance.
    let owner = (0..slots).map(|slot| match slot / GATES {
        row @ 0..2 => row,
        _ => noise.next() as usize % 2,
    });
    let owner = owner.collect::<Vec<_>>();
    let expert = |slot: usize| &picks[places[slot] as usize * LATENT_WORDS..][..LATENT_WORDS];
    let mut parts = Vec::new();
    for rank in 0..2 {
        let named = places.iter().zip(&owner);
        let named = named
            .map(|(&place, &owner)| f32::from_bits(if owner == rank { place } else { NO_ROW }));
        let named = named.collect::<Vec<_>>();
        let buffers = [&picks, &named, &weights].map(|words| on_card(&runner, words));
        let output = plane(&runner, rows * LATENT_WORDS * 4);
        let packet = ExpertReduction {
            picks: buffers[0].va(),
            places: buffers[1].va(),
            weights: buffers[2].va(),
            output: output.va(),
            rows,
        };
        runner.submit(&[packet.packet().unwrap()]).unwrap();
        let card = floats(&read(&mut runner, &output, rows * LATENT_WORDS * 4));
        let mut host = vec![0_f32; rows * LATENT_WORDS];
        for slot in (0..slots).filter(|&slot| owner[slot] == rank) {
            let sums = host[slot / GATES * LATENT_WORDS..][..LATENT_WORDS].iter_mut();
            sums.zip(expert(slot))
                .for_each(|(sum, value)| *sum += value * weights[slot]);
        }
        same(&format!("the part of card {rank}"), &card, &host);
        parts.push((output, host));
    }
    let norm = on_card(&runner, &gain);
    let output = plane(&runner, rows * LATENT_WORDS * 4);
    let mut fault = runner.allocate_device(4096).unwrap();
    fault.write(0, &[0; 256]).unwrap();
    let join = |parts: [u64; 2]| ExpertJoin {
        parts,
        output: output.va(),
        gain: norm.va(),
        fault: fault.va(),
        rows,
    };
    let [one, two] = [0, 1].map(|rank| parts[rank].0.va());
    let packet = join([one, two]).packet().unwrap();
    runner.submit(&[packet]).unwrap();
    let card = floats(&read(&mut runner, &output, rows * LATENT_WORDS * 4));
    let ones = [1., 1., 0., 0., 0., 0., 0., 0., 0., 0.];
    let nothing = [0.; LATENT_WORDS];
    for row in 0..rows {
        let own = row * LATENT_WORDS..(row + 1) * LATENT_WORDS;
        let [one, two] = [0, 1].map(|rank| &parts[rank].1[own.clone()]);
        let mut sums = [&nothing[..]; GATES];
        (sums[0], sums[1]) = (one, two);
        let host = normalized_latent(&ones, &sums, &gain).unwrap();
        same(&format!("row {row}"), &card[own], &host);
    }
    assert_eq!(read(&mut runner, &fault, 256), [0; 256]);
    // a word that is no number in the last row of the second part
    let mut poisoned = parts[1].1.clone();
    poisoned[rows * LATENT_WORDS - 1] = f32::INFINITY;
    let poisoned = on_card(&runner, &poisoned);
    let packet = join([one, poisoned.va()]).packet().unwrap();
    runner.submit(&[packet]).unwrap();
    let ill = (0..64).flat_map(|at| u32::from(at + 1 == rows).to_le_bytes());
    let faults = read(&mut runner, &fault, 256);
    assert_eq!(faults, ill.collect::<Vec<_>>());
}

/// The convolution and its norm in one program leave what the two programs of the other engines leave, and the same past
/// rows, however many waves walk the block.
#[test]
#[ignore = "runs on a card"]
fn mixed_rows_have_the_bits_of_the_convolution_and_the_norm() {
    let mut runner = runner();
    let mut noise = Noise(0x3c0f);
    let heads = 0..12;
    let planes = HeadPlanes::over(&heads, UNIT_ROWS);
    let channels = planes.projected.stride;
    let taps = on_card(&runner, &small(&mut noise, channels * TAPS.2));
    let held = small(&mut noise, channels * 3);
    let words = planes.words();
    for rows in [1, 2, 3, 31, 32, 33, 64, 97, PART_ROWS] {
        let x = small(&mut noise, rows * channels);
        let sides = [(); 2].map(|()| {
            let mut room = plane(&runner, words * 4);
            room.write_f32(planes.projected.first * 4, &x).unwrap();
            (room, on_card(&runner, &held))
        });
        let entry = [sides[0].1.va(), 0].map(u64::to_le_bytes);
        let mut place = plane(&runner, 16);
        place.write(0, entry.as_flattened()).unwrap();
        let [one, two] = &sides;
        let home = RecurrentHome {
            heads: heads.clone(),
            ordinal: 0,
            inputs: Default::default(),
            planes: one.0.va(),
            state: 0,
            history: 0,
            conv: taps.va(),
            gain: 0,
        };
        let at = |plane: usize| two.0.va() + (plane * 4) as u64;
        let convolved = at(planes.convolved.first);
        let conv = conv_arguments(
            convolved,
            at(planes.projected.first),
            two.1.va(),
            taps.va(),
            channels,
            TAPS.2,
            rows,
            0.,
            1.,
            0,
            0,
        );
        let vectors = 4 * heads.len();
        let norm = norm_arguments(
            convolved, convolved, 0, 128, 1e-6, 1., 0, 0, vectors, channels, 0, 0,
        );
        let packet = |program, groups: usize, arguments| Dispatch {
            program,
            barrier: true,
            workgroups: groups as u32,
            arguments,
        };
        let seat = SeatRows {
            rows: 0..rows,
            entry: place.va(),
            kept: None,
        };
        let mut plan = home.mixing(&[seat], &planes).unwrap();
        plan.push(packet(Program::ConvCausal, channels / 128, conv));
        plan.push(packet(Program::RmsRow, rows * vectors, norm));
        runner.submit(&plan).unwrap();
        let mut left = |buffer: &MemoryBuffer, first: usize, words: usize| {
            floats(&read(&mut runner, buffer, (first + words) * 4))[first..].to_vec()
        };
        let first = planes.convolved.first;
        let [mine, theirs] = sides.each_ref().map(|(room, past)| {
            (
                left(room, first, rows * channels),
                left(past, 0, 3 * channels),
            )
        });
        same(&format!("{rows} mixed rows"), &mine.0, &theirs.0);
        same(&format!("the past of {rows} rows"), &mine.1, &theirs.1);
    }
}

/// What one or two cards left of a block's rows: some heads far below the other card's, some of no position.
#[test]
#[ignore = "runs on a card"]
fn a_folded_row_has_the_bits_of_the_hosts_fold() {
    let mut runner = runner();
    let mut noise = Noise(0xf01d);
    let powers = POWERS.iter().flat_map(|word| word.to_le_bytes());
    let mut table = runner.allocate_device(4096).unwrap();
    table.write(0, &powers.collect::<Vec<_>>()).unwrap();
    for (rows, ranks) in [(1, 1), (33, 2), (256, 2)] {
        let left = (0..ranks).map(|rank| {
            let mut values = small(&mut noise, rows * QUERY_WORDS);
            let mut marks = Vec::with_capacity(rows * 2 * HEADS);
            for head in 0..rows * HEADS {
                if rank == 1 && noise.next().is_multiple_of(7) {
                    marks.extend([f32::NEG_INFINITY, 0.]);
                    values[head * 256..][..256].fill(0.);
                    continue;
                }
                let reach = if noise.next().is_multiple_of(5) {
                    300.
                } else {
                    3.
                };
                marks.extend([noise.row(1, reach)[0], 1. + noise.row(1, 40.)[0].abs()]);
            }
            (values, marks)
        });
        let left = left.collect::<Vec<_>>();
        let on = left
            .iter()
            .map(|(values, marks)| (on_card(&runner, values), on_card(&runner, marks)))
            .collect::<Vec<_>>();
        let sums = on.iter().map(|(values, marks)| ExpertSums {
            values: values.va(),
            marks: marks.va(),
        });
        let sums = sums.collect::<Vec<_>>();
        let heads = plane(&runner, rows * ExpertSums::ROW_BYTES);
        let second = sums.get(1).copied();
        let tile_bytes = rows.div_ceil(TILE_ROWS) * CodeWidth::Int16.tile_bytes(QUERY_WORDS);
        let tiles = on_card(&runner, &vec![0.; tile_bytes / 4]);
        let to = (heads.va(), tiles.va());
        let packet = folded(sums[0], second, to, table.va(), rows).unwrap();
        runner.submit(&[packet]).unwrap();
        let card = floats(&read(&mut runner, &heads, rows * ExpertSums::ROW_BYTES));
        let tiles = read(&mut runner, &tiles, tile_bytes);
        assert_tiled(
            &format!("{rows} folded rows"),
            &tiles,
            &card,
            QUERY_WORDS,
            CodeWidth::Int16,
        );
        for (row, card) in card.chunks(QUERY_WORDS).enumerate() {
            let parts = left.iter().map(|(values, marks)| {
                let marks = &marks[row * 2 * HEADS..][..2 * HEADS];
                Attended::of(marks, &values[row * QUERY_WORDS..][..QUERY_WORDS])
            });
            let mut host = vec![0.; QUERY_WORDS];
            fold_row(&parts.collect::<Option<Vec<_>>>().unwrap(), &mut host).unwrap();
            same(&format!("row {row} of {rows} on {ranks}"), card, &host);
        }
    }
}

/// One row of the delta rule for the state of one value, in the order of the lanes: each adds its four products, then five
/// additions pair the lanes.
fn lanes_dot(state: &[f32], key: &[f32]) -> f32 {
    let mut sums: [f32; 32] = std::array::from_fn(|lane| {
        let (s, k) = (&state[4 * lane..][..4], &key[4 * lane..][..4]);
        (1..4).fold(s[0] * k[0], |sum, i| s[i].mul_add(k[i], sum))
    });
    for distance in [8, 4, 2, 1, 16] {
        sums = std::array::from_fn(|lane| sums[lane] + sums[lane ^ distance]);
    }
    sums[0]
}

/// The delta rule over the rows of a block: the answers and the state of the seat have the bits of the host's rows. The
/// decays are ones, whose exponent is exact on the card too.
#[test]
#[ignore = "runs on a card"]
fn a_delta_rule_has_the_bits_of_the_hosts_rows() {
    let mut runner = runner();
    let mut noise = Noise(29);
    for (heads, rows) in [(12, 1), (4, 3), (12, 4), (8, 5), (12, 70), (24, 9)] {
        let (keys, values) = (heads * KEY_WORDS, heads * HEAD_WORDS);
        let row_words = 4 * keys + 3 * values;
        let mixed = noise.row(rows * row_words, 0.2);
        let rates = (0..rows * 4 * heads).map(|i| {
            if i % (4 * heads) < heads {
                0.
            } else {
                f32::from((noise.next() % 1000) as i16) / 1000.
            }
        });
        let rates = rates.collect::<Vec<_>>();
        let mut held = noise.row(values * KEY_WORDS, 0.5);
        // The state lies behind another part of the record.
        let front = 64;
        let mut stored = noise.row(front, 1.);
        stored.extend(&held);
        let record = on_card(&runner, &stored);
        let mut entry = plane(&runner, 64);
        entry.write(0, &record.va().to_le_bytes()).unwrap();
        let (mixed_on, rates_on) = (on_card(&runner, &mixed), on_card(&runner, &rates));
        let out = plane(&runner, rows * values * 4);
        let packet = Dispatch {
            program: Program::NanoDelta,
            barrier: true,
            workgroups: (values / 8) as u32,
            arguments: vec![
                (0, mixed_on.va()),
                (8, rates_on.va()),
                (16, entry.va()),
                (24, out.va()),
                (32, heads as u64 | ((rows as u64) << 32)),
                (40, (front * 4) as u64),
            ],
        };
        runner.submit(&[packet]).unwrap();
        let mut answers = Vec::with_capacity(rows * values);
        for (mixed, rates) in mixed.chunks(row_words).zip(rates.chunks(4 * heads)) {
            for (i, state) in held.chunks_mut(KEY_WORDS).enumerate() {
                let head = i / HEAD_WORDS;
                let key = |c: usize| &mixed[c * keys + head * KEY_WORDS..][..KEY_WORDS];
                for c in 0..3 {
                    let value = mixed[4 * keys + c * values + i];
                    let error =
                        rates[(c + 1) * heads + head] * (value - lanes_dot(state, key(c + 1)));
                    for (s, k) in state.iter_mut().zip(key(c + 1)) {
                        *s = error.mul_add(*k, *s);
                    }
                }
                answers.push(f32::from_bits(0x3db5_04f3) * lanes_dot(state, key(0)));
            }
        }
        let what = format!("{rows} rows of {heads} heads");
        let card = floats(&read(&mut runner, &out, rows * values * 4));
        same(&format!("the answers of {what}"), &card, &answers);
        let card = floats(&read(&mut runner, &record, (front + held.len()) * 4));
        same(
            &format!("the record of {what}"),
            &card[..front],
            &stored[..front],
        );
        same(&format!("the state of {what}"), &card[front..], &held);
    }
}

/// The recurrence of a block's seats behind its products: as a block walks it, in parts of the rows, and with one packet of
/// the convolution and one of the delta rule for all rows of a seat.
struct Recurrence {
    planes: HeadPlanes,
    room: MemoryBuffer,
    records: Vec<MemoryBuffer>,
    /// The packets name it.
    _entries: MemoryBuffer,
    /// Where the programs of [`Self::at_once`] leave the gated rows.
    gated: MemoryBuffer,
    home: RecurrentHome,
    seats: Vec<SeatRows>,
}

impl Recurrence {
    const HEADS: usize = 12;
    const RECORD: usize = Self::HEADS * (HEAD_WORDS * KEY_WORDS + 3 * 704);

    fn new(runner: &DispatchRunner, noise: &mut Noise, runs: &[usize], loaded: (u64, u64)) -> Self {
        let heads = 0..Self::HEADS;
        let planes = HeadPlanes::stepped(&heads, UNIT_ROWS);
        let mut room = plane(runner, planes.words() * 4);
        room.zero().unwrap();
        let rows = runs.iter().sum::<usize>();
        for from in [planes.projected, planes.beta, planes.gate, planes.rates] {
            let words = small(noise, rows * from.stride);
            // an exponent is not above zero
            let words = words.into_iter().map(|word| {
                if from.first == planes.rates.first {
                    -word.abs()
                } else {
                    word
                }
            });
            room.write_f32(from.first * 4, &words.collect::<Vec<_>>())
                .unwrap();
        }
        room.write_f32(planes.ones * 4, &[1.; 256]).unwrap();
        let records = runs
            .iter()
            .map(|_| on_card(runner, &small(noise, Self::RECORD)))
            .collect::<Vec<_>>();
        let mut entries = plane(runner, 64 * runs.len());
        let mut end = 0;
        let seats = runs
            .iter()
            .zip(&records)
            .enumerate()
            .map(|(at, (rows, record))| {
                entries.write(64 * at, &record.va().to_le_bytes()).unwrap();
                end += rows;
                SeatRows {
                    rows: end - rows..end,
                    entry: entries.va() + 64 * at as u64,
                    kept: None,
                }
            });
        let seats = seats.collect();
        let home = RecurrentHome {
            heads,
            ordinal: 0,
            inputs: Default::default(),
            planes: room.va(),
            state: 0,
            history: Self::HEADS * HEAD_WORDS * KEY_WORDS * 4,
            conv: loaded.0,
            gain: loaded.1,
        };
        let gated = plane(runner, rows * planes.delta.stride * 4);
        Self {
            planes,
            room,
            records,
            _entries: entries,
            gated,
            home,
            seats,
        }
    }

    fn normed(&self) -> Lines {
        Lines {
            first: self.home.planes + (self.planes.normed.first * 4) as u64,
            stride: self.planes.normed.stride,
        }
    }

    fn in_parts(&self) -> Vec<Vec<Dispatch>> {
        let mut stages = vec![self.home.mixing(&self.seats, &self.planes).unwrap()];
        stages.extend(
            self.home
                .stepping(&self.seats, &self.planes, self.normed(), |_| Ok(Vec::new()))
                .unwrap(),
        );
        stages
    }

    fn at_once(&self) -> Vec<Vec<Dispatch>> {
        let (home, planes, rows) = (
            &self.home,
            &self.planes,
            self.seats.last().unwrap().rows.end,
        );
        let at = |first: usize| home.planes + (first * 4) as u64;
        let pair = |low: usize, high: usize| low as u64 | ((high as u64) << 32);
        let packet = |program, groups: usize, arguments| Dispatch {
            program,
            barrier: false,
            workgroups: groups as u32,
            arguments,
        };
        let mixed = self.seats.iter().map(|seat| {
            let slices = seat.rows.len().div_ceil(32).next_power_of_two();
            packet(
                Program::NanoRowsMix,
                planes.projected.stride / 128 * slices,
                vec![
                    (0x00, at(planes.convolved.row(seat.rows.start))),
                    (0x08, at(planes.projected.row(seat.rows.start))),
                    (0x10, seat.entry),
                    (0x18, home.conv),
                    (0x20, pair(planes.projected.stride, seat.rows.len())),
                    (0x28, pair(4 * Self::HEADS, slices.ilog2() as usize)),
                    (0x30, home.history as u64),
                ],
            )
        });
        let stepped = self.seats.iter().map(|seat| {
            packet(
                Program::NanoDelta,
                Self::HEADS * HEAD_WORDS / 8,
                vec![
                    (0, at(planes.convolved.row(seat.rows.start))),
                    (8, at(planes.rates.row(seat.rows.start))),
                    (16, seat.entry),
                    (24, at(planes.delta.row(seat.rows.start))),
                    (32, pair(Self::HEADS, seat.rows.len())),
                    (40, 0),
                ],
            )
        });
        let beta = Lines {
            first: at(planes.beta.first),
            stride: planes.beta.stride,
        };
        let norm = StepNorm {
            answers: at(planes.delta.first),
            gates: at(planes.gate.first),
            gains: home.gain,
            to: self.normed(),
            tiles: (0, 0),
            heads: home.heads.clone(),
            rows,
        };
        let [gate, norm] = gate_and_norm(&norm, self.gated.va());
        vec![
            mixed.collect(),
            vec![home.strengths(rows, planes, beta, at(planes.ones)).unwrap()],
            stepped.collect(),
            vec![gate],
            vec![norm],
        ]
    }
}

/// One plan of stages, each behind the one before it.
fn behind_each_other(stages: Vec<Vec<Dispatch>>) -> Vec<Dispatch> {
    let marked = |stage: Vec<Dispatch>| {
        stage.into_iter().enumerate().map(|(at, packet)| Dispatch {
            barrier: at == 0,
            ..packet
        })
    };
    stages.into_iter().flat_map(marked).collect()
}

/// **The parts a block walks its recurrence in change no bit**: neither of the normed rows nor of what the seats keep, for
/// seats of less than a part, of whole parts and of some rows more.
///
/// **Mutation caught:** a part that reads the convolved rows of the part behind it, or starts from another one's past.
#[test]
#[ignore = "runs on a card"]
fn a_recurrence_in_parts_has_the_bits_of_one_at_once() {
    let mut runner = runner();
    let mut noise = Noise(0x9a27);
    let conv = on_card(
        &runner,
        &small(&mut noise, Recurrence::HEADS * 704 * TAPS.2),
    );
    let gain = on_card(&runner, &small(&mut noise, Recurrence::HEADS * HEAD_WORDS));
    for runs in [
        &[PART_ROWS + 1][..],
        &[1, 3 * PART_ROWS - 40, 2, 300],
        &[4 * PART_ROWS],
    ] {
        let mut left = [true, false].map(|parts| {
            let own = Recurrence::new(&runner, &mut Noise(0x51de), runs, (conv.va(), gain.va()));
            let stages = if parts { own.in_parts() } else { own.at_once() };
            runner.submit(&behind_each_other(stages)).unwrap();
            let rows = runs.iter().sum::<usize>() * own.planes.normed.stride;
            let normed = floats(&read(
                &mut runner,
                &own.room,
                (own.planes.normed.first + rows) * 4,
            ));
            let kept = own
                .records
                .iter()
                .map(|record| floats(&read(&mut runner, record, Recurrence::RECORD * 4)));
            let kept = kept.collect::<Vec<_>>().concat();
            (normed[own.planes.normed.first..].to_vec(), kept)
        });
        let (whole, parts) = (std::mem::take(&mut left[1]), std::mem::take(&mut left[0]));
        assert!(
            whole.0.iter().all(|word| word.is_finite()) && whole.0.iter().any(|word| *word != 0.)
        );
        same(&format!("the normed rows of {runs:?}"), &parts.0, &whole.0);
        same(&format!("the records of {runs:?}"), &parts.1, &whole.1);
    }
}

/// Diagnostic rates of the recurrence behind its products, each plan sixteen times behind itself.
#[test]
#[ignore = "runs on a card"]
fn rates_of_a_recurrence() {
    let mut runner = runner();
    let mut noise = Noise(5);
    let conv = on_card(
        &runner,
        &small(&mut noise, Recurrence::HEADS * 704 * TAPS.2),
    );
    let gain = on_card(&runner, &small(&mut noise, Recurrence::HEADS * HEAD_WORDS));
    for rows in [512, 1024, UNIT_ROWS] {
        let own = Recurrence::new(&runner, &mut noise, &[rows], (conv.va(), gain.va()));
        let mut pace = |name: &str, stages: Vec<Vec<Dispatch>>| {
            let plan = behind_each_other(vec![stages; 16].concat());
            let best = (0..6).map(|_| runner.submit(&plan).unwrap()).min();
            let own = best.unwrap().as_secs_f64() * 1e6 / 16.;
            println!("{rows} rows, {name}: {own:.1} us");
        };
        let whole = own.at_once();
        let names = [
            "the convolution",
            "the strengths",
            "the delta rule",
            "the gate",
            "the norm",
        ];
        for (name, stage) in names.iter().zip(&whole) {
            pace(name, vec![stage.clone()]);
        }
        let parts = own.in_parts();
        pace("the gate with the norm", parts[parts.len() - 1..].to_vec());
        pace("all of them at once", whole);
        pace("the stages of a block", parts);
    }
}

fn time(runner: &mut DispatchRunner, name: &str, plan: Vec<Dispatch>) {
    let best = (0..8).map(|_| runner.submit(&plan).unwrap()).min();
    println!("{name}: {:.3} ms", best.unwrap().as_secs_f64() * 1e3);
}

/// Diagnostic rates over 1,024 rows, the best of eight.
#[test]
#[ignore = "runs on a card"]
fn rates_of_the_rows() {
    let mut runner = runner();
    let mut noise = Noise(3);
    let rows = 1024;
    let wide = plane(&runner, rows * STREAM_WORDS * 4);
    let zeros = |runner: &DispatchRunner, bytes: usize| {
        let mut buffer = plane(runner, bytes);
        buffer.zero().unwrap();
        buffer
    };
    let planes = [(); 4].map(|()| zeros(&runner, rows * QUERY_WORDS * 4));
    let streams = zeros(&runner, prompt_stream_bytes(rows));
    let words = on_card(&runner, &small(&mut noise, STREAM_WORDS));
    let fault = zeros(&runner, rows * 4);
    let to = |i: usize| Read {
        to: planes[i].va(),
        gain: words.va(),
    };
    let codes = [planes[3].va(), planes[3].va() + (4 << 20)];
    let hidden = Read { to: 0, ..to(0) };
    for (name, second, read, shortcut, tiles) in [
        ("a visit for a pair", None, hidden, None, [codes[0], 0]),
        (
            "a visit with two addends for a mixer",
            Some(wide.va()),
            to(0),
            Some(to(1)),
            codes,
        ),
    ] {
        let visit = Visit {
            streams: streams.va(),
            update: planes[2].va(),
            change: Change::Update { second },
            read,
            shortcut,
            constants: words.va(),
            fault: fault.va(),
            rows,
        };
        time(&mut runner, name, vec![visit.packet(tiles).unwrap()]);
    }
    let slots = rows * GATES;
    let picks = zeros(&runner, slots * LATENT_WORDS * 4);
    let places = (0..slots as u32).map(|slot| f32::from_bits(slot * 7919 % slots as u32));
    let places = on_card(&runner, &places.collect::<Vec<_>>());
    let reduction = ExpertReduction {
        picks: picks.va(),
        places: places.va(),
        weights: picks.va(),
        output: planes[0].va(),
        rows,
    };
    let join = ExpertJoin {
        parts: [planes[0].va(), planes[1].va()],
        output: planes[2].va(),
        gain: words.va(),
        fault: fault.va(),
        rows,
    };
    for (name, packet) in [
        ("a card's part of a reduction", reduction.packet()),
        ("the join of two parts", join.packet()),
    ] {
        time(&mut runner, name, vec![packet.unwrap()]);
    }
    let powers = zeros(&runner, 256);
    let left = [(); 2].map(|()| zeros(&runner, rows * QUERY_WORDS * 4));
    let sums = ExpertSums {
        values: left[0].va(),
        marks: left[1].va(),
    };
    let fold = folded(sums, Some(sums), (planes[1].va(), 0), powers.va(), rows);
    time(&mut runner, "the fold", vec![fold.unwrap()]);
    let heads = 12;
    let record = zeros(&runner, heads * HEAD_WORDS * KEY_WORDS * 4);
    let mut entry = plane(&runner, 64);
    entry.write(0, &record.va().to_le_bytes()).unwrap();
    let mixed = zeros(&runner, rows * heads * 704 * 4);
    let delta = Dispatch {
        program: Program::NanoDelta,
        barrier: true,
        workgroups: (heads * HEAD_WORDS / 8) as u32,
        arguments: vec![
            (0, mixed.va()),
            (8, planes[1].va()),
            (16, entry.va()),
            (24, planes[2].va()),
            (32, heads as u64 | ((rows as u64) << 32)),
            (40, 0),
        ],
    };
    time(&mut runner, "the delta rule of twelve heads", vec![delta]);
    let mut table = plane(&runner, 1 << 16);
    for (name, count) in [("a router", 512), ("the decays", 24)] {
        let weights = zeros(&runner, count * STREAM_WORDS * 4);
        let matrix = ProductMatrix {
            rank: 0,
            rows: count,
            columns: STREAM_WORDS,
            weights: weights.va(),
            map: 0,
            storage: TileStorage::of(0).unwrap(),
            skipped: 0,
        };
        let mut sheet = Sheet::at(table.va());
        let line = |first: u64, stride: usize| Lines { first, stride };
        let from = line(wide.va(), STREAM_WORDS);
        let to = line(planes[0].va(), count);
        let packet = over_rows(&mut sheet, &[matrix], rows, from, to, false).unwrap();
        table.write(0, &sheet.bytes()).unwrap();
        time(&mut runner, name, packet.into_iter().collect());
    }
}
