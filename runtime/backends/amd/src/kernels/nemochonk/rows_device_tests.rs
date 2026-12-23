// =============================================================================
// File: rows_device_tests.rs
// Description: The programs between the products of a NemoChonk prompt block against the host's rows, bit for bit, and their rates.
// Example: cargo test --release -p tenta-backend-amd --features amd --lib kernels::nemochonk::rows_device_tests -- --ignored --nocapture --test-threads=1
// =============================================================================

use super::block::UNIT_ROWS;
use super::host::fold_row;
use super::matrix_device_tests::{floats, read, runner};
use super::plan::{
    BlockBuffers, HeadPlanes, RecurrentHome, SparseHome, partial_batch, partial_stage,
};
use super::plan_tests::Noise;
use super::price::TAPS;
use super::rows::{
    Change, ExpertReduction, ExpertSums, POWERS, READ_BEHIND, Read, VISIT_WORDS, Visit, attended,
    folded, stream_bytes,
};
use super::{GATES, LATENT_WORDS, QUERY_WORDS, SEAT_POSITIONS, STREAM_WORDS};
use crate::kernels::program::{Dispatch, Program};
use crate::kernels::qwen::{DispatchRunner, conv_arguments, norm_arguments};
use crate::memory::MemoryBuffer;
use tenta_schedule::nemochonk::{normalized_latent, read_streams, write_streams};
use tenta_tensor_parallel::partition::slice_positions;

fn small(noise: &mut Noise, words: usize) -> Vec<f32> {
    (0..words)
        .map(|_| {
            let size = f32::from((noise.next() % 4001) as i16 - 2000) / 1000.;
            size * 2_f32.powi((noise.next() % 9) as i32 - 6)
        })
        .collect()
}

fn on_card(runner: &DispatchRunner, words: &[f32]) -> MemoryBuffer {
    let bytes = words.len() * 4 + READ_BEHIND;
    let mut buffer = runner.allocate_device(bytes as u64).unwrap();
    buffer.write_f32(0, words).unwrap();
    buffer
}

fn plane(runner: &DispatchRunner, bytes: usize) -> MemoryBuffer {
    runner
        .allocate_device((bytes + READ_BEHIND) as u64)
        .unwrap()
}

fn same(what: &str, card: &[f32], host: &[f32]) {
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
    for rows in [1, 37, 64] {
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
        fault.write(0, &[0; 64]).unwrap();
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
            runner.submit(&[visit.packet().unwrap()]).unwrap();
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
            assert_eq!(read(&mut runner, &fault, 4), [0; 4]);
        }
        // one word that is no number, and only the fault says so
        let mut poisoned = updates[0].clone();
        poisoned[rows * STREAM_WORDS - 1] = f32::INFINITY;
        let poisoned = on_card(&runner, &poisoned);
        let packet = visit(&poisoned, Change::Update { second: None }, None).packet();
        runner.submit(&[packet.unwrap()]).unwrap();
        assert_eq!(read(&mut runner, &fault, 4), [1, 0, 0, 0]);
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
        let [one, two] = &sides;
        let home = RecurrentHome {
            heads: heads.clone(),
            inputs: Default::default(),
            planes: one.0.va(),
            state: 0,
            history: one.1.va(),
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
        let plan = [
            home.mixing(rows, &planes).unwrap(),
            packet(Program::ConvCausal, channels / 128, conv),
            packet(Program::RmsRow, rows * vectors, norm),
        ];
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

/// Queries, and keys and values of random numbers in E4M3, over two slices of one card's memory.
#[test]
#[ignore = "runs on a card"]
fn an_attended_row_has_the_bits_of_the_partials_and_the_hosts_fold() {
    let mut runner = runner();
    let mut noise = Noise(0xa77e);
    let powers = POWERS
        .iter()
        .flat_map(|word| word.to_le_bytes())
        .collect::<Vec<_>>();
    let mut table = runner.allocate_device(4096).unwrap();
    table.write(0, &powers).unwrap();
    for (first, rows, ranks) in [
        (0, 70, 2),
        (0, 33, 1),
        (1011, 5, 1),
        (2020, 28, 2),
        (640, 3, 2),
    ] {
        let room = SEAT_POSITIONS / 2;
        let queries = small(&mut noise, rows * QUERY_WORDS);
        let on = on_card(&runner, &queries);
        let mut codes = |bytes: usize| {
            let codes = (0..bytes).map(|_| {
                let code = noise.next() as u8;
                if code & 0x7f == 0x7f { code - 1 } else { code }
            });
            let codes = codes.collect::<Vec<_>>();
            let mut buffer = runner.allocate_device(bytes as u64).unwrap();
            buffer.write(0, &codes).unwrap();
            buffer
        };
        let homes = (0..ranks)
            .map(|_| (codes(room * 256), codes(room * 256)))
            .collect::<Vec<_>>();
        let left = (0..ranks)
            .map(|_| {
                (
                    plane(&runner, rows * ExpertSums::ROW_BYTES),
                    plane(&runner, rows * ExpertSums::MARK_BYTES),
                )
            })
            .collect::<Vec<_>>();
        let sums = left.iter().map(|(values, marks)| ExpertSums {
            values: values.va(),
            marks: marks.va(),
        });
        let sums = sums.collect::<Vec<_>>();
        let mut seen = Vec::new();
        let mut plan = Vec::new();
        for rank in 0..ranks {
            let counts = (0..rows).map(|row| slice_positions(first + row + 1, rank, ranks) as u32);
            let counts = counts.map(f32::from_bits).collect::<Vec<_>>();
            seen.push(on_card(&runner, &counts));
            let home = (homes[rank].0.va(), homes[rank].1.va());
            let to = sums[rank];
            plan.push(attended(on.va(), home, seen[rank].va(), to, table.va(), rows).unwrap());
        }
        let heads = plane(&runner, rows * ExpertSums::ROW_BYTES);
        let second = sums.get(1).copied();
        plan.push(folded(sums[0], second, heads.va(), table.va(), rows).unwrap());
        runner.submit(&plan).unwrap();
        let card = floats(&read(&mut runner, &heads, rows * ExpertSums::ROW_BYTES));

        // the exact chain: a packet of partials a row, folded by the host
        let mut input = runner
            .allocate_device(((SEAT_POSITIONS + rows * QUERY_WORDS) * 4) as u64)
            .unwrap();
        let positions = (0..SEAT_POSITIONS as u32).flat_map(u32::to_le_bytes);
        input.write(0, &positions.collect::<Vec<_>>()).unwrap();
        let results = runner
            .allocate_device((super::plan::RESULT_WORDS * 4) as u64)
            .unwrap();
        let mut next = 0;
        while next < rows {
            let batch = partial_batch(first, next..rows, ranks).unwrap();
            let taken = next..next + batch.places.len();
            let own = &queries[taken.start * QUERY_WORDS..taken.end * QUERY_WORDS];
            input.write_f32(SEAT_POSITIONS * 4, own).unwrap();
            let mut raw = Vec::new();
            for rank in 0..ranks {
                let home = SparseHome {
                    keys: homes[rank].0.va(),
                    values: homes[rank].1.va(),
                    room,
                };
                let seen = taken.clone().zip(&batch.places);
                let seen = seen.map(|(row, places)| (first + row + 1, places[rank]));
                let buffers = BlockBuffers {
                    input: input.va(),
                    hidden: 0,
                    results: results.va(),
                };
                let stage =
                    partial_stage((rank, ranks), buffers, home, &seen.collect::<Vec<_>>()).unwrap();
                if stage.is_empty() {
                    raw.push(Vec::new());
                    continue;
                }
                runner.submit(&stage).unwrap();
                raw.push(floats(&read(&mut runner, &results, batch.used[rank] * 4)));
            }
            for (i, row) in taken.clone().enumerate() {
                let parts = (0..ranks).map(|rank| {
                    let from = batch.places[i][rank];
                    let visible = first + row + 1;
                    let words = super::plan::partial_words(rank, ranks, visible);
                    (
                        slice_positions(visible, rank, ranks),
                        &raw[rank][from..from + words],
                    )
                });
                let mut host = vec![0.; QUERY_WORDS];
                fold_row(&parts.collect::<Vec<_>>(), &mut host).unwrap();
                let card = &card[row * QUERY_WORDS..][..QUERY_WORDS];
                same(&format!("row {row} behind {first} on {ranks}"), card, &host);
            }
            next = taken.end;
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
    let cache = zeros(&runner, SEAT_POSITIONS * 256);
    let powers = zeros(&runner, 256);
    let left = [(); 2].map(|()| zeros(&runner, rows * QUERY_WORDS * 4));
    let sums = ExpertSums {
        values: left[0].va(),
        marks: left[1].va(),
    };
    for first in [0, 1024] {
        let seen = (0..rows).map(|row| slice_positions(first + row + 1, 0, 2) as u32);
        let seen = on_card(&runner, &seen.map(f32::from_bits).collect::<Vec<_>>());
        let homes = (cache.va(), cache.va());
        let packet = attended(planes[1].va(), homes, seen.va(), sums, powers.va(), rows);
        time(
            &mut runner,
            &format!("the attention behind {first}"),
            vec![packet.unwrap()],
        );
    }
    let fold = folded(sums, Some(sums), planes[1].va(), powers.va(), rows);
    time(&mut runner, "the fold", vec![fold.unwrap()]);
}
