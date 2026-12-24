// =============================================================================
// File: rows_device_tests.rs
// Description: The programs between the products of a NemoChonk prompt block against the host's rows, bit for bit, and their rates.
// Example: cargo test --release -p tenta-backend-amd --features amd --lib kernels::nemochonk::rows_device_tests -- --ignored --nocapture --test-threads=1
// =============================================================================

use super::block::UNIT_ROWS;
use super::host::{Attended, fold_row};
use super::matrix::{CodeWidth, TILE_ROWS};
use super::matrix_device_tests::{assert_tiled, floats, read, runner};
use super::plan::{HeadPlanes, RecurrentHome};
use super::plan_tests::Noise;
use super::price::TAPS;
use super::rows::{
    Change, ExpertReduction, ExpertSums, POWERS, READ_BEHIND, Read, ReadTiles, VISIT_WORDS, Visit,
    folded, stream_bytes,
};
use super::sparse::HEADS;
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
fn a_visit_has_the_bits_of_the_hosts_rows() {
    let mut runner = runner();
    let mut noise = Noise(0x51ab);
    for (rows, stepped) in [(1, true), (32, true), (1, false), (37, false), (64, false)] {
        let packet = |visit: &Visit| {
            if stepped {
                visit.stepped(ReadTiles::default())
            } else {
                visit.packet()
            }
        };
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

#[test]
#[ignore = "runs on a card"]
fn a_reduction_has_the_bits_of_the_hosts_rows() {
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
    let named = places
        .iter()
        .map(|&place| f32::from_bits(place))
        .collect::<Vec<_>>();
    let buffers = [&picks, &named, &weights, &gain].map(|words| on_card(&runner, words));
    let output = plane(&runner, rows * LATENT_WORDS * 4);
    let mut fault = runner.allocate_device(4096).unwrap();
    fault.write(0, &[0; 64]).unwrap();
    let packet = ExpertReduction {
        picks: buffers[0].va(),
        places: buffers[1].va(),
        weights: buffers[2].va(),
        output: output.va(),
        gain: buffers[3].va(),
        fault: fault.va(),
        rows,
    };
    runner.submit(&[packet.packet().unwrap()]).unwrap();
    let card = floats(&read(&mut runner, &output, rows * LATENT_WORDS * 4));
    for row in 0..rows {
        let slots = row * GATES..(row + 1) * GATES;
        let ordered: [&[f32]; GATES] = std::array::from_fn(|gate| {
            &picks[places[slots.start + gate] as usize * LATENT_WORDS..][..LATENT_WORDS]
        });
        let host = normalized_latent(weights[slots].try_into().unwrap(), &ordered, &gain).unwrap();
        same(
            &format!("row {row}"),
            &card[row * LATENT_WORDS..][..LATENT_WORDS],
            &host,
        );
    }
    assert_eq!(read(&mut runner, &fault, 4), [0; 4]);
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
    for rows in [1, 2, 3, 31, 32, 33, 64, 97, 1000] {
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
        let seat = super::plan::SeatRows {
            rows: 0..rows,
            entry: place.va(),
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
        assert_tiled(&format!("{rows} folded rows"), &tiles, &card, QUERY_WORDS);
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
    let streams = zeros(&runner, stream_bytes(rows));
    let words = on_card(&runner, &small(&mut noise, STREAM_WORDS));
    let fault = zeros(&runner, 64);
    let to = |i: usize| Read {
        to: planes[i].va(),
        gain: words.va(),
    };
    for (name, second, shortcut) in [
        ("a visit with one read", None, None),
        (
            "a visit with two addends and two reads",
            Some(wide.va()),
            Some(to(1)),
        ),
    ] {
        let visit = Visit {
            streams: streams.va(),
            update: planes[2].va(),
            change: Change::Update { second },
            read: to(0),
            shortcut,
            constants: words.va(),
            fault: fault.va(),
            rows,
        };
        time(&mut runner, name, vec![visit.packet().unwrap()]);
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
        gain: words.va(),
        fault: fault.va(),
        rows,
    };
    time(
        &mut runner,
        "a reduction",
        vec![reduction.packet().unwrap()],
    );
    let powers = zeros(&runner, 256);
    let left = [(); 2].map(|()| zeros(&runner, rows * QUERY_WORDS * 4));
    let sums = ExpertSums {
        values: left[0].va(),
        marks: left[1].va(),
    };
    let fold = folded(sums, Some(sums), (planes[1].va(), 0), powers.va(), rows);
    time(&mut runner, "the fold", vec![fold.unwrap()]);
}
