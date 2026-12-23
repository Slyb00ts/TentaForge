// =============================================================================
// File: sparse_device_tests.rs
// Description: Each program of NemoChonk's sparse attention against its host definition, bit for bit, and their rates.
// Example: cargo test --release -p tenta-backend-amd --features amd --lib kernels::nemochonk::sparse_device_tests -- --ignored --nocapture --test-threads=1
// =============================================================================

use super::matrix_device_tests::{floats, read, runner};
use super::plan::past;
use super::plan_tests::Noise;
use super::rows::{ExpertSums, READ_BEHIND};
use super::sparse::{
    Choice, DOT_BYTES, HEADS, INDEX_WORDS, LIST_BYTES, Listed, ListedAttention,
    NANO_CHOSEN_POSITIONS, NANO_INDEX_COLUMNS, NANO_INDEX_HEADS, SCORED_POSITIONS, normed, turned,
};
use super::sparse_tests::{self, COLUMNS, codes, wide};
use super::{QUERY_WORDS, STREAM_WORDS};
use crate::kernels::program::Dispatch;
use crate::kernels::qwen::DispatchRunner;
use crate::memory::MemoryBuffer;

fn on_card(runner: &DispatchRunner, bytes: &[u8]) -> MemoryBuffer {
    let mut buffer = plane(runner, bytes.len());
    buffer.write(0, bytes).unwrap();
    buffer
}

fn plane(runner: &DispatchRunner, bytes: usize) -> MemoryBuffer {
    runner
        .allocate_device((bytes + READ_BEHIND) as u64)
        .unwrap()
}

fn bytes_of(words: &[f32]) -> Vec<u8> {
    words.iter().flat_map(|word| word.to_le_bytes()).collect()
}

fn words_of(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|word| word.to_le_bytes()).collect()
}

fn same(what: &str, card: &[f32], host: &[f32]) {
    assert_eq!(card.len(), host.len(), "{what}");
    for (i, (a, b)) in card.iter().zip(host).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "{what}: word {i} is {a}, not {b}");
    }
}

#[test]
#[ignore = "runs on a card"]
fn normed_and_turned_rows_have_the_bits_of_the_host() {
    let mut runner = runner();
    let mut noise = Noise(0x4e0a);
    for rows in [1, 5, 67] {
        let x = wide(&mut noise, rows * STREAM_WORDS);
        let x = x.iter().map(|x| x + 0.25).collect::<Vec<_>>();
        let [gain, bias] = [(); 2].map(|()| wide(&mut noise, STREAM_WORDS));
        let from = on_card(&runner, &bytes_of(&x));
        let sides = [&gain, &bias].map(|words| on_card(&runner, &bytes_of(words)));
        let to = plane(&runner, rows * STREAM_WORDS * 4);
        let sides = sides.each_ref().map(MemoryBuffer::va);
        let packet = normed(from.va(), sides, to.va(), rows).unwrap();
        runner.submit(&[packet]).unwrap();
        let card = floats(&read(&mut runner, &to, rows * STREAM_WORDS * 4));
        for (row, x) in x.chunks(STREAM_WORDS).enumerate() {
            let host = sparse_tests::normed(x, &gain, &bias);
            same(
                &format!("normed row {row} of {rows}"),
                &card[row * STREAM_WORDS..][..STREAM_WORDS],
                &host,
            );
        }
        for (heads, words) in [(HEADS, QUERY_WORDS), (NANO_INDEX_HEADS, INDEX_WORDS)] {
            let shape = (heads, words / heads);
            // as many whole rows as the words make
            let rows = rows * STREAM_WORDS / words;
            if rows == 0 {
                continue;
            }
            let packet = turned(from.va(), to.va(), shape, rows).unwrap();
            runner.submit(&[packet]).unwrap();
            let card = floats(&read(&mut runner, &to, rows * words * 4));
            for (row, x) in x.chunks_exact(words).enumerate() {
                let host = sparse_tests::turned(x, heads);
                same(
                    &format!("turned row {row} of {heads} heads"),
                    &card[row * words..][..words],
                    &host,
                );
            }
        }
    }
}

struct Chosen {
    lists: [MemoryBuffer; 2],
    counts: [MemoryBuffer; 2],
}

impl Chosen {
    fn room(runner: &DispatchRunner, rows: usize) -> Self {
        Self {
            lists: [(); 2].map(|()| plane(runner, rows * LIST_BYTES)),
            counts: [(); 2].map(|()| plane(runner, rows * 4)),
        }
    }
    fn listed(&self) -> [Listed; 2] {
        [0, 1].map(|card| Listed {
            lists: self.lists[card].va(),
            stride: LIST_BYTES,
            counts: self.counts[card].va(),
        })
    }
}

/// Rows that see from a few positions to all of them, over scores of many values, of a few, and of one.
#[test]
#[ignore = "runs on a card"]
fn a_choice_has_the_positions_of_the_host() {
    let mut runner = runner();
    let mut noise = Noise(0x5c03);
    for (first, rows, flat) in [
        (2049_usize, 3, 0),
        (1, 1, 0),
        (2045, 9, 1),
        (5000, 33, 0),
        (40_000, 2, 2),
        (40_001, 5, 0),
        (9000, 2, 3),
    ] {
        let last = first + rows - 1;
        let stride = last.next_multiple_of(SCORED_POSITIONS) + 2 * SCORED_POSITIONS;
        let mut index = codes(&mut noise, stride * NANO_INDEX_COLUMNS);
        match flat {
            // a few different keys, then one, then keys whose dots are zero
            1 | 2 => {
                let kinds = if flat == 1 { 7 } else { 1 };
                for at in kinds..stride {
                    let from = noise.next() as usize % kinds * NANO_INDEX_COLUMNS;
                    index.copy_within(from..from + NANO_INDEX_COLUMNS, at * NANO_INDEX_COLUMNS);
                }
            }
            3 => index.fill(0x80),
            _ => {}
        }
        let queries = wide(&mut noise, rows * INDEX_WORDS);
        let weights = wide(&mut noise, rows * NANO_INDEX_HEADS);
        let turned = queries
            .chunks(INDEX_WORDS)
            .flat_map(|row| sparse_tests::turned(row, NANO_INDEX_HEADS))
            .collect::<Vec<_>>();
        let on = [
            on_card(&runner, &index),
            on_card(&runner, &bytes_of(&turned)),
            on_card(&runner, &bytes_of(&weights)),
        ];
        let visible = (first..first + rows).map(|n| n as u32).collect::<Vec<_>>();
        let seen = on_card(&runner, &words_of(&visible));
        let scores = plane(&runner, rows * stride * 4);
        let fault = on_card(&runner, &[0; 64]);
        let chosen = Chosen::room(&runner, rows);
        let choice = Choice {
            index: on[0].va(),
            queries: on[1].va(),
            weights: on[2].va(),
            scores: scores.va(),
            stride,
            visible: seen.va(),
            lists: chosen.listed(),
            fault: fault.va(),
            rows,
        };
        runner.submit(&choice.packets(last).unwrap()).unwrap();
        let words = |bytes: Vec<u8>| -> Vec<u32> {
            let words = bytes.as_chunks::<4>().0.iter();
            words.map(|word| u32::from_le_bytes(*word)).collect()
        };
        let scored = words(read(&mut runner, &scores, rows * stride * 4));
        let counts = [0, 1].map(|card| words(read(&mut runner, &chosen.counts[card], rows * 4)));
        let lists =
            [0, 1].map(|card| words(read(&mut runner, &chosen.lists[card], rows * LIST_BYTES)));
        for row in 0..rows {
            let what = format!("row {row} behind {first}, kind {flat}");
            let query = &queries[row * INDEX_WORDS..][..INDEX_WORDS];
            let weights = &weights[row * NANO_INDEX_HEADS..][..NANO_INDEX_HEADS];
            let host = (0..first + row)
                .map(|at| {
                    sparse_tests::score(
                        query,
                        weights,
                        &index[at * NANO_INDEX_COLUMNS..][..NANO_INDEX_COLUMNS],
                    )
                })
                .collect::<Vec<_>>();
            assert_eq!(
                scored[row * stride..][..first + row],
                host[..],
                "scores of {what}"
            );
            for (card, host) in sparse_tests::choice(&host).into_iter().enumerate() {
                assert_eq!(
                    counts[card][row] as usize,
                    host.len(),
                    "card {card} of {what}"
                );
                assert_eq!(
                    lists[card][row * NANO_CHOSEN_POSITIONS..][..host.len()],
                    host[..],
                    "card {card} of {what}"
                );
            }
        }
        assert_eq!(read(&mut runner, &fault, 4), [0; 4]);
        // a query that is no number, and only the fault says so
        let mut poisoned = turned.clone();
        poisoned[(rows - 1) * INDEX_WORDS] = f32::NAN;
        let poisoned = on_card(&runner, &bytes_of(&poisoned));
        let choice = Choice {
            queries: poisoned.va(),
            ..choice
        };
        runner.submit(&choice.packets(last).unwrap()).unwrap();
        assert_eq!(read(&mut runner, &fault, 4), [1, 0, 0, 0], "{first} {flat}");
    }
}

/// Lists of no positions, of a few and of the most, by themselves and as one shared list.
#[test]
#[ignore = "runs on a card"]
fn an_attended_row_has_the_bits_of_the_host() {
    let mut runner = runner();
    let mut noise = Noise(0xa77e);
    let room = 5000;
    let (keys, values) = (
        codes(&mut noise, room * COLUMNS),
        codes(&mut noise, room * COLUMNS),
    );
    // the cache ends with its last position
    let home = [&keys, &values].map(|codes| {
        let mut buffer = runner.allocate_device(codes.len() as u64).unwrap();
        buffer.write(0, codes).unwrap();
        buffer
    });
    let own = [1, 0, 2048, 31, 32, 33, 63, 64, 65, 1023, 1500, 15, 16, 17];
    for (lengths, shared) in [(&own[..], false), (&own[..1], false), (&own[2..9], true)] {
        let rows = lengths.len();
        let queries = wide(&mut noise, rows * QUERY_WORDS);
        // peaks that stand out make weights that vanish
        let queries = queries
            .iter()
            .enumerate()
            .map(|(i, q)| if i / 256 % 5 == 0 { q * 400. } else { *q });
        let queries = queries.collect::<Vec<_>>();
        let turned = queries
            .chunks(QUERY_WORDS)
            .flat_map(|row| sparse_tests::turned(row, HEADS))
            .collect::<Vec<_>>();
        let lists = lengths.iter().map(|&count| {
            if shared {
                return (0..count as u32).collect::<Vec<_>>();
            }
            let mut all = (0..room as u32).collect::<Vec<_>>();
            for i in 0..count {
                all.swap(i, i + noise.next() as usize % (room - i));
            }
            all.truncate(count);
            all.sort_unstable();
            all
        });
        let lists = lists.collect::<Vec<_>>();
        // what lies behind a list names nothing
        let mut table = vec![
            u32::MAX;
            if shared {
                NANO_CHOSEN_POSITIONS
            } else {
                rows * NANO_CHOSEN_POSITIONS
            }
        ];
        for (row, list) in lists.iter().enumerate() {
            let at = if shared {
                0
            } else {
                row * NANO_CHOSEN_POSITIONS
            };
            table[at..at + list.len()].copy_from_slice(list);
        }
        let counts = lengths.iter().map(|&count| count as u32);
        let on = [
            on_card(&runner, &bytes_of(&turned)),
            on_card(&runner, &words_of(&table)),
            on_card(&runner, &words_of(&counts.collect::<Vec<_>>())),
        ];
        let left = [
            rows * DOT_BYTES,
            rows * ExpertSums::ROW_BYTES,
            rows * ExpertSums::MARK_BYTES,
        ]
        .map(|bytes| plane(&runner, bytes));
        let attention = ListedAttention {
            queries: on[0].va(),
            home: (home[0].va(), home[1].va()),
            listed: Listed {
                lists: on[1].va(),
                stride: if shared { 0 } else { LIST_BYTES },
                counts: on[2].va(),
            },
            dots: left[0].va(),
            to: ExpertSums {
                values: left[1].va(),
                marks: left[2].va(),
            },
            rows,
            longest: lengths.iter().copied().max().unwrap(),
            apart: false,
        };
        runner.submit(&attention.packets().unwrap()).unwrap();
        let sums = floats(&read(&mut runner, &left[1], rows * ExpertSums::ROW_BYTES));
        let marks = floats(&read(&mut runner, &left[2], rows * ExpertSums::MARK_BYTES));
        for (row, list) in lists.iter().enumerate() {
            let query = &queries[row * QUERY_WORDS..][..QUERY_WORDS];
            let (host, host_marks) = sparse_tests::attended(query, &keys, &values, list);
            let what = format!("a list of {}", list.len());
            same(&what, &marks[row * 2 * HEADS..][..2 * HEADS], &host_marks);
            same(&what, &sums[row * QUERY_WORDS..][..QUERY_WORDS], &host);
        }
        // each row alone, its runs summed beside one another and joined on the card
        for (row, &length) in lengths.iter().enumerate() {
            let longest = length.max(1);
            let parts = ListedAttention::parts(longest);
            let runs = plane(&runner, parts * ExpertSums::ROW_BYTES);
            let lone = ListedAttention {
                queries: past(attention.queries, row * QUERY_WORDS),
                listed: attention.listed.behind(row),
                to: ExpertSums {
                    values: runs.va(),
                    ..attention.to
                },
                rows: 1,
                longest,
                apart: true,
                ..attention
            };
            let plan = lone.stages().unwrap().concat();
            assert_eq!(plan.len(), 3 + usize::from(parts > 1));
            runner.submit(&plan).unwrap();
            let whole = floats(&read(&mut runner, &runs, ExpertSums::ROW_BYTES));
            let what = format!("the runs of a list of {length}");
            same(&what, &whole, &sums[row * QUERY_WORDS..][..QUERY_WORDS]);
        }
    }
}

fn time(runner: &mut DispatchRunner, name: &str, plan: &[Dispatch]) {
    let best = (0..8).map(|_| runner.submit(plan).unwrap()).min();
    println!("{name}: {:.3} ms", best.unwrap().as_secs_f64() * 1e3);
}

/// Diagnostic rates, the best of eight.
#[test]
#[ignore = "runs on a card"]
fn rates_of_the_sparse_attention() {
    let mut runner = runner();
    let mut noise = Noise(9);
    for (rows, positions) in [
        (256, 4096),
        (256, 32_768),
        (256, 262_144),
        (1, 32_768),
        (1, 262_144),
    ] {
        let some = codes(&mut noise, 1 << 16);
        let mut index = plane(&runner, positions * NANO_INDEX_COLUMNS);
        for at in (0..positions * NANO_INDEX_COLUMNS).step_by(some.len()) {
            index.write(at, &some).unwrap();
        }
        let queries = on_card(&runner, &bytes_of(&wide(&mut noise, rows * QUERY_WORDS)));
        let weights = on_card(
            &runner,
            &bytes_of(&wide(&mut noise, rows * NANO_INDEX_HEADS)),
        );
        let visible = on_card(&runner, &words_of(&vec![positions as u32; rows]));
        let scores = plane(&runner, rows * positions * 4);
        let fault = on_card(&runner, &[0; 64]);
        let chosen = Chosen::room(&runner, rows);
        let choice = Choice {
            index: index.va(),
            queries: queries.va(),
            weights: weights.va(),
            scores: scores.va(),
            stride: positions,
            visible: visible.va(),
            lists: chosen.listed(),
            fault: fault.va(),
            rows,
        };
        let plan = choice.packets(positions).unwrap();
        for (name, part) in [("scores", &plan[..1]), ("choice", &plan[1..])] {
            time(
                &mut runner,
                &format!("{name} of {rows} rows over {positions}"),
                part,
            );
        }
        let mut home = plane(&runner, positions / 2 * COLUMNS);
        home.zero().unwrap();
        for at in (0..positions / 2 * COLUMNS).step_by(some.len()) {
            home.write(at, &some).unwrap();
        }
        let left = [
            rows * DOT_BYTES,
            rows.max(16) * ExpertSums::ROW_BYTES,
            rows * ExpertSums::MARK_BYTES,
        ]
        .map(|bytes| plane(&runner, bytes));
        let attention = ListedAttention {
            queries: queries.va(),
            home: (home.va(), home.va()),
            listed: chosen.listed()[0],
            dots: left[0].va(),
            to: ExpertSums {
                values: left[1].va(),
                marks: left[2].va(),
            },
            rows,
            longest: NANO_CHOSEN_POSITIONS,
            apart: rows == 1,
        };
        let plan = attention.stages().unwrap().concat();
        for (name, part) in [
            ("dots", &plan[..1]),
            ("weights", &plan[1..2]),
            ("sums", &plan[2..3]),
            ("all", &plan[..]),
        ] {
            time(&mut runner, &format!("  {name} of {rows} rows"), part);
        }
    }
}
