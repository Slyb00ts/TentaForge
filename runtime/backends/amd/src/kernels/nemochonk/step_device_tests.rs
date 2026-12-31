// =============================================================================
// File: step_device_tests.rs
// Description: What a card decides for the rows of a NemoChonk step against what the host decides for each of them alone, bit for bit: the embeddings, the experts and their rows, the exponents of the decays, the cache rows, the products of a list, and the sums of a norm.
// Example: cargo test --release -p tenta-backend-amd --features amd --lib kernels::nemochonk::step_device_tests -- --ignored --nocapture --test-threads=1
// =============================================================================

use super::device_tests::{made_blocks, table_of};
use super::host::{Decays, IndexNorm, StoredRowDecoder};
use super::matrix::{CodeWidth, Leaves, NO_ROW, NO_TILE, PART_WORDS, TILE_ROWS, part_records};
use super::matrix_device_tests::{assert_tiled, floats, read, runner};
use super::plan::{
    DECAYS, DELTA_WORDS, HEAD_WORDS, HeadPlanes, LISTED_BYTES, Lines, Product, ProductMatrix,
    STORAGES, copied_quads, listed_products, lone_product, past,
};
use super::plan_tests::Noise;
use super::rows::{
    Change, POWERS, Read, ReadCopies, StepReduction, VISIT_WORDS, Visit, stream_bytes,
};
use super::seats::{CacheBlock, ENTRY_BYTES};
use super::step::{
    GatheredCounts, GatheredRecords, MOST_RECORDS, MOST_STEP_ROWS, RECORDS_BYTES, RoutedLists,
    SLOTS_BYTES, StepGather, StepNorm, StepRates, StepRoute, StepStore, embedded, embeds, gathered,
    gathered_downs,
};
use super::{GATES, LATENT_WORDS, NANO, PAIR_CARDS, PAIR_WORDS, STREAM_WORDS, own_experts};
use crate::discovery::Device;
use crate::kernels::program::{Dispatch, Program};
use crate::kernels::qwen::{DispatchRunner, ElementwiseOp, elementwise_flat};
use crate::kernels::stream::{self, NormStrides};
use crate::memory::MemoryBuffer;
use crate::submit::NativeContext;
use tenta_execution_artifact::NEMOCHONK_EXPERTS;
use tenta_schedule::nemochonk::{expert_route, normalized_latent, read_streams, write_streams};

/// Bytes behind a table that a program may read past its end.
const BEHIND: usize = 16 * 1024;

fn on_card(runner: &DispatchRunner, bytes: &[u8]) -> MemoryBuffer {
    let room = bytes.len() + BEHIND;
    let mut buffer = runner.allocate_device(room as u64).unwrap();
    buffer.write(0, bytes).unwrap();
    buffer
}

fn row_on_card(runner: &DispatchRunner, row: &[f32]) -> MemoryBuffer {
    let bytes = row.iter().flat_map(|word| word.to_le_bytes());
    on_card(runner, &bytes.collect::<Vec<_>>())
}

fn longs(bytes: &[u8]) -> Vec<u64> {
    let words = bytes.as_chunks::<8>().0.iter();
    words.map(|&word| u64::from_le_bytes(word)).collect()
}

/// Routers' scores of every reach, with ties inside a wave's lane and between lanes, and the corrections of a layer.
fn scores(noise: &mut Noise, case: usize) -> [Vec<f32>; 2] {
    let reach = [0.01, 1., 6., 30., 87.4, 200., 1e9][case % 7];
    let mut scores = noise.row(NEMOCHONK_EXPERTS, reach);
    let mut corrections = noise.row(NEMOCHONK_EXPERTS, [0., 0.05, 1.][case % 3]);
    if case.is_multiple_of(4) {
        // Few numbers, so that many experts share one.
        scores
            .iter_mut()
            .for_each(|v| *v = (*v / reach * 3.).round() * reach / 3.);
        corrections
            .iter_mut()
            .for_each(|v| *v = (*v * 8.).round() / 8.);
    }
    if case == 9 {
        scores.fill(-0.);
        corrections.fill(0.);
    }
    if case == 10 {
        // No expert has a share worth its weight.
        scores.fill(-1e30);
    }
    [scores, corrections]
}

/// The words of a buffer.
fn words(bytes: &[u8]) -> Vec<u32> {
    let words = bytes.as_chunks::<4>().0.iter();
    words.map(|&word| u32::from_le_bytes(word)).collect()
}

fn words_on_card(runner: &DispatchRunner, words: &[u32]) -> MemoryBuffer {
    let bytes = words.iter().flat_map(|word| word.to_le_bytes());
    on_card(runner, &bytes.collect::<Vec<_>>())
}

/// [`words`], for a test whose own words have that name.
fn rows_words(bytes: &[u8]) -> Vec<u32> {
    words(bytes)
}

/// How many rows the tests take at once.
const COUNTS: [usize; 4] = [1, 2, 13, MOST_STEP_ROWS];

#[test]
#[ignore = "runs on a card"]
fn embeddings_have_the_bits_of_the_host() {
    const TOKENS: usize = 64;
    let mut runner = runner();
    let mut noise = Noise(0xe3be);
    for storage in STORAGES {
        let Some(program) = embeds(storage.code) else {
            continue;
        };
        let matrix = ProductMatrix {
            rank: 0,
            rows: TOKENS,
            columns: STREAM_WORDS,
            weights: 0,
            map: 0,
            storage,
            skipped: 0,
        };
        let stride = matrix.stride();
        let stored = made_blocks(&mut noise, storage, TOKENS * stride, false);
        let table = on_card(&runner, &stored);
        let decoder = StoredRowDecoder::of(storage.code).unwrap().unwrap();
        for count in COUNTS {
            let tokens = (0..count).map(|_| (noise.next() % TOKENS as u64) as u32);
            let tokens = tokens.collect::<Vec<_>>();
            let ids = words_on_card(&runner, &tokens);
            let to = row_on_card(&runner, &vec![f32::NAN; count * STREAM_WORDS + 4]);
            let packet = embedded(program, ids.va(), (table.va(), stride), to.va(), count);
            runner.submit(&[packet.unwrap()]).unwrap();
            let card = floats(&read(&mut runner, &to, (count * STREAM_WORDS + 4) * 4));
            let mut host = vec![0.; STREAM_WORDS];
            for (row, &token) in tokens.iter().enumerate() {
                decoder
                    .decode(&stored[token as usize * stride..][..stride], &mut host)
                    .unwrap();
                for (i, (card, host)) in card[row * STREAM_WORDS..].iter().zip(&host).enumerate() {
                    let what =
                        format!("type {}, {count} rows, row {row}, column {i}", storage.code);
                    assert_eq!(
                        card.to_bits(),
                        host.to_bits(),
                        "{what}: {card:e} for {host:e}"
                    );
                }
            }
            assert!(card[count * STREAM_WORDS..].iter().all(|v| v.is_nan()));
        }
    }
}

/// Every value a BF16 word can be, zeros of both signs, the ends of the range and what is no number among them, on every card.
/// The table lies in host memory at its whole length, as a target's does, and the last rows of it are read too.
#[test]
#[ignore = "runs on every card"]
fn bf16_embeddings_have_every_stored_bit_on_every_card() {
    const TOKENS: usize = NANO.vocabulary;
    const STRIDE: usize = STREAM_WORDS * 2;
    /// The rows that hold every word once, and then some again.
    const FULL: usize = (1usize << 16).div_ceil(STREAM_WORDS);
    const GUARD: u32 = 0x7fc0_1234;
    let program = embeds(30).expect("a program for BF16");
    let decoder = StoredRowDecoder::of(30).unwrap().unwrap();
    let made = |row: usize| {
        let words = (0..STREAM_WORDS).map(move |column| (row * STREAM_WORDS + column) as u16);
        words.flat_map(u16::to_le_bytes).collect::<Vec<_>>()
    };
    let cards = Device::present();
    assert!(!cards.is_empty());
    for card in cards {
        println!("every word on {card:?}");
        let mut runner =
            DispatchRunner::open_unprobed_on(NativeContext::open(card).unwrap()).unwrap();
        let mut table = runner.allocate((TOKENS * STRIDE) as u64).unwrap();
        // The first rows of the table and the last ones, each with every word.
        let kept = (0..FULL).chain(TOKENS - FULL..TOKENS).collect::<Vec<_>>();
        for &token in &kept {
            table.write(token * STRIDE, &made(token % FULL)).unwrap();
        }
        for count in COUNTS {
            for first in (0..kept.len()).step_by(count) {
                let tokens =
                    (0..count).map(|row| kept[kept.len() - 1 - (first + row) % kept.len()]);
                let tokens = tokens.map(|token| token as u32).collect::<Vec<_>>();
                let ids = words_on_card(&runner, &tokens);
                let guarded = vec![GUARD; (count + 2) * STREAM_WORDS];
                let to = words_on_card(&runner, &guarded);
                let rows = to.va() + (STREAM_WORDS * 4) as u64;
                let packet = embedded(program, ids.va(), (table.va(), STRIDE), rows, count);
                runner.submit(&[packet.unwrap()]).unwrap();
                let card = words(&read(&mut runner, &to, guarded.len() * 4));
                let (before, rest) = card.split_at(STREAM_WORDS);
                let (rows, behind) = rest.split_at(count * STREAM_WORDS);
                assert!(before.iter().chain(behind).all(|&word| word == GUARD));
                let mut host = vec![0.; STREAM_WORDS];
                for (row, &token) in rows.chunks(STREAM_WORDS).zip(&tokens) {
                    let stored = made(token as usize % FULL);
                    // The host refuses a row with a value that is no number. On the card the row's first visit meets it.
                    let mut words = stored.as_chunks::<2>().0.iter();
                    let numbers = words.all(|&word| u16::from_le_bytes(word) & 0x7f80 != 0x7f80);
                    assert_eq!(decoder.decode(&stored, &mut host).is_some(), numbers);
                    for (column, (&card, host)) in row.iter().zip(&host).enumerate() {
                        let word = u16::from_le_bytes([stored[column * 2], stored[column * 2 + 1]]);
                        assert_eq!(
                            card,
                            u32::from(word) << 16,
                            "{count} rows, {token}, {column}"
                        );
                        assert_eq!(card, host.to_bits(), "{count} rows, {token}, {column}");
                    }
                }
            }
        }
    }
}

#[test]
#[ignore = "runs on a card"]
fn a_route_has_the_bits_of_the_host() {
    let mut runner = runner();
    let mut noise = Noise(0x0a11);
    let powers = POWERS.iter().flat_map(|word| word.to_le_bytes());
    let powers = on_card(&runner, &powers.collect::<Vec<_>>());
    // Made-up addresses: an expert's two on its own card, and zeros on the other one.
    let places = (0..NEMOCHONK_EXPERTS).flat_map(|expert| {
        let own = [0, 1].map(|half| 0x0012_3400_0000_0000 + (expert * 512 + half * 256) as u64);
        if expert % 3 == 0 {
            [0, 0, own[0], own[1]]
        } else {
            [own[0], own[1], 0, 0]
        }
    });
    let places = places.collect::<Vec<u64>>();
    let bytes = places.iter().flat_map(|place| place.to_le_bytes());
    let table = on_card(&runner, &bytes.collect::<Vec<_>>());
    let mark = |word: usize| 0xabcd_0000 + word as u64;
    let marks = (0..4 * GATES).flat_map(|word| mark(word).to_le_bytes());
    let marks = marks.collect::<Vec<_>>();
    for case in 0..56 {
        let count = COUNTS[case % 4];
        let [_, corrections] = scores(&mut noise, case);
        // Every row but one of a crowd has a route. That one has a score that is no number.
        let ill = (count > 2).then_some(case % count);
        let mut rows = (0..count).map(|row| {
            let [scores, _] = scores(&mut noise, case + row * 5);
            scores
        });
        let mut rows = rows.by_ref().collect::<Vec<_>>();
        if let Some(ill) = ill {
            rows[ill][case * 9] = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY][case % 3];
        }
        let buffers = [&rows.concat(), &corrections].map(|row| row_on_card(&runner, row));
        let lists = [(); 2].map(|()| on_card(&runner, &marks));
        let weights = row_on_card(&runner, &vec![f32::NAN; count * GATES + 2]);
        let picks = words_on_card(&runner, &vec![u32::MAX; count * GATES + 2]);
        let fault = words_on_card(&runner, &vec![0; count + 2]);
        let paired = case % 5 != 1;
        let listed = count == 1;
        let route = StepRoute {
            scores: buffers[0].va(),
            corrections: buffers[1].va(),
            lists: listed.then_some(RoutedLists {
                places: table.va(),
                lists: [lists[0].va(), if paired { lists[1].va() } else { 0 }],
            }),
            weights: weights.va(),
            picks: picks.va(),
            fault: fault.va(),
            powers: powers.va(),
            rows: count,
        };
        runner.submit(&[route.packet().unwrap()]).unwrap();
        let card = floats(&read(&mut runner, &weights, (count * GATES + 2) * 4));
        let named = words(&read(&mut runner, &picks, (count * GATES + 2) * 4));
        let faults = words(&read(&mut runner, &fault, (count + 2) * 4));
        assert!(
            card[count * GATES..].iter().all(|v| v.is_nan()),
            "case {case}"
        );
        assert_eq!(named[count * GATES..], [u32::MAX; 2], "case {case}");
        assert_eq!(faults[count..], [0; 2], "case {case}");
        for (row, scores) in rows.iter().enumerate() {
            let named = &named[row * GATES..][..GATES];
            assert_eq!(
                faults[row],
                u32::from(ill == Some(row)),
                "case {case}, row {row}"
            );
            let Some((experts, shares)) = expert_route(scores, &corrections) else {
                // The packets behind it still find experts of the layer.
                assert_eq!(ill, Some(row));
                assert!(
                    named
                        .iter()
                        .all(|&expert| expert < NEMOCHONK_EXPERTS as u32)
                );
                continue;
            };
            assert!(
                experts
                    .iter()
                    .zip(named)
                    .all(|(&host, &card)| host as u32 == card),
                "case {case}, row {row}"
            );
            for (gate, (card, host)) in card[row * GATES..].iter().zip(shares).enumerate() {
                assert_eq!(
                    card.to_bits(),
                    host.to_bits(),
                    "case {case}, row {row}, gate {gate}"
                );
            }
            for (rank, list) in lists.iter().enumerate() {
                let list = longs(&read(&mut runner, list, 4 * GATES * 8));
                for (word, &place) in list.iter().enumerate() {
                    let (entry, input) = (word / 2, word % 2 == 1);
                    let want = if input || !listed || (rank == 1 && !paired) {
                        mark(word)
                    } else {
                        places[experts[entry % GATES] * 4 + rank * 2 + entry / GATES]
                    };
                    assert_eq!(place, want, "case {case}, card {rank}, word {word}");
                }
            }
        }
    }
    // A correction that is no number ends every row, and the lists of a lone one still name matrices of the table.
    for count in [1, 5] {
        let [_, mut corrections] = scores(&mut noise, 2);
        corrections[511] = f32::NAN;
        let rows = noise.row(count * NEMOCHONK_EXPERTS, 6.);
        let buffers = [&rows, &corrections].map(|row| row_on_card(&runner, row));
        let list = on_card(&runner, &marks);
        let fault = words_on_card(&runner, &vec![0; count + 1]);
        let [weights, picks] = [(); 2].map(|()| row_on_card(&runner, &vec![0.; count * GATES]));
        let route = StepRoute {
            scores: buffers[0].va(),
            corrections: buffers[1].va(),
            lists: (count == 1).then_some(RoutedLists {
                places: table.va(),
                lists: [list.va(), 0],
            }),
            weights: weights.va(),
            picks: picks.va(),
            fault: fault.va(),
            powers: powers.va(),
            rows: count,
        };
        runner.submit(&[route.packet().unwrap()]).unwrap();
        let faults = words(&read(&mut runner, &fault, (count + 1) * 4));
        assert_eq!(faults[..count], vec![1; count]);
        assert_eq!(faults[count], 0);
        if count == 1 {
            let list = longs(&read(&mut runner, &list, 4 * GATES * 8));
            assert!(list.iter().step_by(2).all(|place| places.contains(place)));
        }
    }
}

/// Every expert that a row picked has a tile for sixteen of its rows on its own card, in their order, and a record for two
/// tiles, and each pick has the place that the rows of all experts give it.
#[test]
#[ignore = "runs on a card"]
fn the_rows_of_each_expert_lie_in_their_order() {
    let mut runner = runner();
    let mut noise = Noise(0x6a78);
    for case in 0..48 {
        let rows = [1, 2, 13, 17, 32, 33, 64, 97, MOST_STEP_ROWS][case % 9];
        // From rows that share all their experts to rows that share few.
        let reach = [10, 11, 24, 90, 512][case % 5];
        let picks = (0..rows).flat_map(|_| {
            let mut own = Vec::<u32>::new();
            while own.len() < GATES {
                let expert = (noise.next() % reach) as u32 * [1, 37][case % 2] % 512;
                if !own.contains(&expert) {
                    own.push(expert);
                }
            }
            own
        });
        let picks = picks.collect::<Vec<_>>();
        let picks_at = words_on_card(&runner, &picks);
        // The order of the definition: by expert, and then by row.
        let mut order = (0..picks.len())
            .map(|at| (picks[at], at / GATES, at))
            .collect::<Vec<_>>();
        order.sort_unstable();
        let [first, second] = [0, 1].map(|rank| own_experts(rank, PAIR_CARDS));
        let banks = [(0, 256), (256, 256), (0, first), (first, second), (0, 512)];
        let width = CodeWidth::Int16;
        let most = [width.record_rows(), width.turned_rows()];
        for ((first, count), down_rows) in banks.iter().flat_map(|&b| most.map(|rows| (b, rows))) {
            // All experts on one card have more tiles than slots, or more records than places, for this many rows.
            if gathered(rows, count).1 > NEMOCHONK_EXPERTS
                || gathered_downs(rows, count, down_rows) > MOST_RECORDS
            {
                continue;
            }
            let own = (0..count).flat_map(|i| [(i as u64) << 20, ((i as u64) << 20) + 0x9_0000]);
            let own = own.flat_map(u64::to_le_bytes).collect::<Vec<_>>();
            let own = on_card(&runner, &own);
            let marks = vec![0x7777_7777_u32; RECORDS_BYTES / 4];
            let [ups, downs] = [(); 2].map(|()| words_on_card(&runner, &marks));
            let slots = words_on_card(&runner, &vec![0x7777_7777; SLOTS_BYTES / 4]);
            let places = words_on_card(&runner, &vec![0x7777_7777; rows * GATES + 2]);
            let gather = StepGather {
                picks: picks_at.va(),
                own: own.va(),
                records: GatheredRecords {
                    ups: ups.va(),
                    downs: downs.va(),
                    slots: slots.va(),
                },
                places: places.va(),
                first,
                count,
                rows,
                down_rows,
            };
            runner.submit(&[gather.packet().unwrap()]).unwrap();
            let GatheredCounts {
                ups: up_records,
                downs: down_records,
                tiles,
            } = gather.counts();
            let [ups, downs] =
                [&ups, &downs].map(|of| words(&read(&mut runner, of, RECORDS_BYTES)));
            let slots = words(&read(&mut runner, &slots, SLOTS_BYTES));
            let placed = words(&read(&mut runner, &places, (rows * GATES + 2) * 4));
            for (place, &(_, _, at)) in order.iter().enumerate() {
                assert_eq!(placed[at], place as u32, "case {case}, pick {at}");
            }
            assert_eq!(placed[rows * GATES..], [0x7777_7777; 2]);
            let latent = (LATENT_WORDS * 4) as u64;
            let mut want = [const { Vec::new() }; 2];
            let mut held = Vec::new();
            let own = |expert: &u32| (first..first + count).contains(&(*expert as usize));
            let mut base = 0;
            for its in order.chunk_by(|a, b| a.0 == b.0) {
                let behind = base;
                base += its.len();
                if !own(&its[0].0) {
                    continue;
                }
                let place = (its[0].0 as usize - first) as u64 * (1 << 20);
                let part = (held.len() / TILE_ROWS, its.len());
                let up = (place, (part.0 * width.tile_bytes(PAIR_WORDS)) as u64);
                let down = (place + 0x9_0000, behind as u64 * latent);
                let rows = Leaves::Rows {
                    stride: LATENT_WORDS,
                };
                let [ups, downs] = &mut want;
                let up_rows = (PAIR_WORDS, width.record_rows());
                part_records(ups, up, part, (Leaves::Activated, width), up_rows).unwrap();
                let down_rows = (LATENT_WORDS, down_rows);
                part_records(downs, down, part, (rows, width), down_rows).unwrap();
                held.extend(its.iter().map(|&(_, row, _)| row as u32));
                held.resize(held.len().next_multiple_of(TILE_ROWS), NO_ROW);
            }
            assert!(held.len() <= tiles * TILE_ROWS && want[0].len() <= up_records * PART_WORDS);
            held.resize(tiles * TILE_ROWS, NO_TILE);
            assert_eq!(slots[..held.len()], held, "case {case}: slots");
            assert!(slots[held.len()..].iter().all(|&slot| slot == 0x7777_7777));
            let all = [(&ups, up_records), (&downs, down_records)];
            for ((records_of, records), mut want) in all.into_iter().zip(want) {
                let filled = want.len();
                want.resize(records * PART_WORDS, 0);
                let own = &records_of[..want.len()];
                assert_eq!(own[..filled], want[..filled], "case {case}: records");
                // Behind them only the count of rows is read.
                assert!(
                    own[filled..]
                        .chunks(PART_WORDS)
                        .all(|record| record[5] == 0)
                );
                let behind = &records_of[want.len()..];
                assert!(behind.iter().all(|&word| word == 0x7777_7777));
            }
        }
    }
}

#[test]
#[ignore = "runs on a card"]
fn exponents_have_the_bits_of_the_host() {
    let mut runner = runner();
    let mut noise = Noise(0xdeca);
    for (case, reach) in [0., 1e-4, 0.01, 0.05, 1., 40.].into_iter().enumerate() {
        let alpha = noise.row(DECAYS * STREAM_WORDS, reach);
        let mut bias = noise.row(DECAYS, 12.);
        (bias[1], bias[6], bias[23]) = (900., -900., 0.);
        let decay = noise.row(DECAYS, 2550.);
        let decays = Decays::checked(alpha.clone(), bias.clone(), decay.clone()).unwrap();
        let count = COUNTS[case % 4];
        let x = noise.row(count * STREAM_WORDS, 2.);
        let from = row_on_card(&runner, &x);
        let host = x
            .as_chunks::<STREAM_WORDS>()
            .0
            .iter()
            .map(|x| decays.exponents(x));
        let host = host.collect::<Vec<_>>();
        for heads in [0..24, 0..12, 12..24, 20..24] {
            let tables = [
                &alpha[heads.start * STREAM_WORDS..heads.end * STREAM_WORDS],
                &bias[heads.clone()],
                &decay[heads.clone()],
            ];
            let table = tables.map(|table| row_on_card(&runner, table));
            let stride = heads.len() * 4 + case;
            let to = row_on_card(&runner, &vec![f32::NAN; count * stride]);
            let rates = StepRates {
                from: from.va(),
                table: table.each_ref().map(MemoryBuffer::va),
                to: to.va(),
                stride,
                heads: heads.len(),
                rows: count,
            };
            runner.submit(&[rates.packet().unwrap()]).unwrap();
            let card = floats(&read(&mut runner, &to, count * stride * 4));
            for (row, (card, host)) in card.chunks(stride).zip(&host).enumerate() {
                for (card, (head, host)) in card.iter().zip(heads.clone().zip(&host[heads.clone()]))
                {
                    let what = format!("case {case}, row {row}, head {head} of {heads:?}");
                    assert_eq!(
                        card.to_bits(),
                        host.to_bits(),
                        "{what}: {card:e} for {host:e}"
                    );
                }
                assert!(card[heads.len()..].iter().all(|v| v.is_nan()), "{heads:?}");
            }
        }
    }
}

#[test]
#[ignore = "runs on a card"]
fn a_stored_position_has_the_bits_of_the_host() {
    const CODES: [usize; 3] = [256, 256, 128];
    let mut runner = runner();
    let mut noise = Noise(0x5703);
    let norm = [noise.row(128, 1.), noise.row(128, 0.5)];
    let tables = norm.each_ref().map(|row| row_on_card(&runner, row));
    let [gain, bias] = norm;
    let host = IndexNorm::checked(gain, bias).unwrap();
    let mut sizes = vec![0., 1e-6, 0.004, 0.02, 0.3, 3., 60., 447.9, 463.9, 480., 1e6];
    sizes.extend((0..24).map(|power| 2f32.powi(power - 14)));
    let mut made = sizes.iter().map(|&size| {
        let mut rows = CODES.map(|words| noise.row(words, size));
        // Halves between two codes, and both zeros.
        for (i, word) in rows[0].iter_mut().enumerate().take(64) {
            *word = f32::from(i as u8 + 128) * 2f32.powi(i as i32 % 20 - 14);
        }
        (rows[1][3], rows[1][4]) = (0., -0.);
        rows
    });
    let mut made = made.by_ref().collect::<Vec<_>>();
    for (plane, word) in [(0, 0), (1, 255), (2, 64)] {
        let mut rows = CODES.map(|words| noise.row(words, 1.));
        rows[plane][word] = f32::NAN;
        made.insert(7 * plane + 3, rows);
    }
    for (case, shape) in [
        CacheBlock::of(0, 2),
        CacheBlock::of(1, 2),
        CacheBlock::of(0, 1),
        CacheBlock::HEAD,
    ]
    .into_iter()
    .enumerate()
    {
        for (group, rows) in made.chunks([1, 13, 32, 29][case]).enumerate() {
            // The head's part of a block is one layer's.
            let ordinal = if shape == CacheBlock::HEAD {
                0
            } else {
                (group + 3 * case) % 8
            };
            // Every row has a block of its own, and its position a place in it.
            let bytes = CacheBlock::SCRAP_BYTES;
            let blocks = on_card(&runner, &vec![0xee; rows.len() * bytes]);
            let within = |row: usize| (row * 5 + case) % shape.places;
            let entries = (0..rows.len()).flat_map(|row| {
                let block = blocks.va() + (row * bytes) as u64;
                [
                    1,
                    2,
                    block + (within(row) * 256) as u64,
                    block + (within(row) * 128) as u64,
                ]
            });
            let entries = entries.flat_map(u64::to_le_bytes).collect::<Vec<_>>();
            assert_eq!(entries.len(), rows.len() * ENTRY_BYTES);
            let entries = on_card(&runner, &entries);
            let planes = std::array::from_fn::<_, 3, _>(|plane| {
                let all = rows.iter().flat_map(|row| row[plane].iter().copied());
                row_on_card(&runner, &all.collect::<Vec<_>>())
            });
            let fault = words_on_card(&runner, &vec![0; rows.len() + 1]);
            let store = StepStore {
                codes: planes.each_ref().map(MemoryBuffer::va),
                norm: tables.each_ref().map(MemoryBuffer::va),
                entries: entries.va(),
                shape,
                ordinal,
                fault: fault.va(),
                rows: rows.len(),
            };
            runner.submit(&[store.packet().unwrap()]).unwrap();
            let faults = words(&read(&mut runner, &fault, (rows.len() + 1) * 4));
            let mut left = read(&mut runner, &blocks, rows.len() * bytes);
            assert_eq!(faults[rows.len()], 0);
            for (row, rows) in rows.iter().enumerate() {
                let want = host.stored_row(&rows[0], &rows[1], &rows[2]);
                assert_eq!(
                    faults[row],
                    u32::from(want.is_none()),
                    "case {case}, row {row}"
                );
                let mut from = 0;
                for (first, step, count) in [
                    (shape.keys(ordinal), 256, 256),
                    (shape.values(ordinal), 256, 256),
                    (shape.index(ordinal), 128, 128),
                ] {
                    let first = row * bytes + first + within(row) * step;
                    let codes = &mut left[first..first + count];
                    if let Some(want) = &want {
                        assert_eq!(
                            codes,
                            &want[from..from + count],
                            "case {case}, row {row}, code {from}"
                        );
                    }
                    codes.fill(0xee);
                    from += count;
                }
            }
            assert!(
                left.iter().all(|&code| code == 0xee),
                "written past the codes"
            );
        }
    }
}

/// A packet over a list leaves what a packet for each of its matrices leaves, and nothing for an entry of none.
#[test]
#[ignore = "runs on a card"]
fn a_list_has_the_bits_of_its_products() {
    let mut runner = runner();
    let mut noise = Noise(0x1157);
    for storage in STORAGES {
        let map = table_of(&mut runner, storage);
        for (columns, rows, activated) in [(768, 36, true), (768, 4, false), (4096, 20, false)] {
            let one = ProductMatrix {
                rank: 0,
                rows,
                columns,
                weights: 0,
                map: map.as_ref().map_or(0, MemoryBuffer::va),
                storage,
                skipped: 0,
            };
            let bytes = rows * one.stride();
            let stored = made_blocks(&mut noise, storage, GATES * bytes, false);
            let weights = on_card(&runner, &stored);
            let inputs = row_on_card(&runner, &noise.row(GATES * columns, 4.));
            let entries = (0..GATES).map(|gate| {
                // In another order than they lie, and three of none.
                let matrix = weights.va() + ((gate * 7 % GATES) * bytes) as u64;
                let input = inputs.va() + ((gate * 3 % GATES) * columns * 4) as u64;
                (if gate % 4 == 1 { 0 } else { matrix }, input)
            });
            let entries = entries.collect::<Vec<_>>();
            let list = entries.iter().flat_map(|&(matrix, input)| [matrix, input]);
            let list = list.flat_map(u64::to_le_bytes).collect::<Vec<_>>();
            assert_eq!(list.len(), GATES * LISTED_BYTES);
            let list = on_card(&runner, &list);
            let empty = vec![f32::NAN; GATES * rows + 4];
            let [listed, alone] = [(); 2].map(|()| row_on_card(&runner, &empty));
            let any = ProductMatrix {
                weights: weights.va(),
                ..one
            };
            let mut plan = vec![listed_products(any, list.va(), listed.va(), activated).unwrap()];
            for (gate, &(matrix, input)) in entries.iter().enumerate().filter(|(_, of)| of.0 != 0) {
                let product = Product {
                    matrix: ProductMatrix {
                        weights: matrix,
                        ..one
                    },
                    input,
                    output: alone.va() + (gate * rows * 4) as u64,
                };
                plan.push(lone_product(product, activated).unwrap());
            }
            runner.submit(&plan).unwrap();
            let [listed, alone] =
                [&listed, &alone].map(|of| floats(&read(&mut runner, of, empty.len() * 4)));
            for (word, (a, b)) in listed.iter().zip(&alone).enumerate() {
                let none = word >= GATES * rows || word / rows % 4 == 1;
                assert_eq!(b.is_nan(), none, "type {}, word {word}", storage.code);
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "type {}, {columns} columns, word {word}: {a:e} for {b:e}",
                    storage.code
                );
            }
        }
    }
}

/// Rows whose squares sum in every way a chain can go: even sizes, a few that outweigh the rest, sizes over many powers
/// of two, few digits with ties at every step, one value alone at either end, and nothing at all.
fn uneven(noise: &mut Noise, words: usize, case: usize) -> Vec<f32> {
    let mut row = noise.row(words, [1., 1e-6, 300., 1e9][case / 8 % 4]);
    for (i, v) in row.iter_mut().enumerate() {
        match case % 8 {
            1 if i % 401 != 7 => *v *= 1e-3,
            2 => *v *= 2_f32.powi((i * 7919 % 41) as i32 - 30),
            3 => *v = (*v * 4.).round() / 4.,
            4 => *v *= (words - i) as f32 / words as f32,
            5 if i > 0 => *v = 0.,
            6 if i + 1 < words => *v *= 1e-4,
            7 => *v = 0.,
            _ => {}
        }
    }
    row
}

/// The strict sum of the squares is guessed in parts and settled, so the values here are chosen to miss.
#[test]
#[ignore = "runs on a card"]
fn a_visit_of_a_step_has_the_bits_of_the_host() {
    let mut runner = runner();
    let mut noise = Noise(0x7157);
    for turn in 0..192 {
        // Every case runs with one wave a row and with many.
        let (case, program) = (
            turn / 2,
            [Program::NanoStepVisit, Program::NanoLoneVisit][turn % 2],
        );
        // The last cases have one read, and every other one of them starts the streams.
        let (start, alone) = (case >= 64 && case % 8 >= 4, case >= 64);
        let count = COUNTS[case % 4];
        let ill = (count > 2).then_some(case % count);
        let words = noise.row(VISIT_WORDS, 1.);
        let gain = noise.row(STREAM_WORDS, 2.);
        let old = (0..count)
            .map(|row| std::array::from_fn(|_| uneven(&mut noise, STREAM_WORDS, case + row)))
            .collect::<Vec<[Vec<f32>; 3]>>();
        let mut updates = (0..count).map(|row| uneven(&mut noise, STREAM_WORDS, case + row));
        let mut updates = updates.by_ref().collect::<Vec<_>>();
        if let Some(ill) = ill {
            updates[ill][case * 40 % STREAM_WORDS] = f32::NAN;
        }
        // What other products left of the update: none, a second row, a third, or both, added in that order.
        let more = [1, 2].map(|bit| {
            let asked = !start && (case / 4) & bit != 0;
            asked.then(|| {
                { 0..count }
                    .map(|row| uneven(&mut noise, STREAM_WORDS, case + row + bit))
                    .collect::<Vec<_>>()
            })
        });
        let more_at = { more.each_ref() }.map(|rows| {
            rows.as_ref()
                .map(|rows| row_on_card(&runner, &rows.concat()))
        });
        let [second, third] = more_at
            .each_ref()
            .map(|rows| rows.as_ref().map(MemoryBuffer::va));
        let laid = old.iter().flat_map(|old| {
            (0..STREAM_WORDS / 16).flat_map(move |turn| {
                { old.iter() }.flat_map(move |row| row[turn * 16..][..16].iter().copied())
            })
        });
        let streams = row_on_card(&runner, &laid.collect::<Vec<_>>());
        let [update_at, words_at, gain_at] =
            [&updates.concat(), &words, &gain].map(|row| row_on_card(&runner, row));
        let reads =
            [(); 2].map(|()| row_on_card(&runner, &vec![f32::NAN; count * STREAM_WORDS + 4]));
        let fault = on_card(&runner, &[0; 4 * (MOST_STEP_ROWS + 1)]);
        let [read_at, shortcut] = reads.each_ref().map(|row| Read {
            to: row.va(),
            gain: gain_at.va(),
        });
        let visit = Visit {
            streams: streams.va(),
            update: update_at.va(),
            change: if start {
                Change::Start
            } else {
                Change::Update { second }
            },
            read: read_at,
            shortcut: (!alone).then_some(shortcut),
            constants: words_at.va(),
            fault: fault.va(),
            rows: count,
        };
        let tile_bytes = count.div_ceil(TILE_ROWS) * CodeWidth::Int16.tile_bytes(STREAM_WORDS);
        let tiles = [(); 3].map(|()| on_card(&runner, &vec![0; tile_bytes]));
        let [one, two, shortcut] = tiles.each_ref().map(MemoryBuffer::va);
        // Every other time the first read goes to a second card too.
        let twin = row_on_card(&runner, &vec![f32::NAN; count * STREAM_WORDS + 4]);
        let twice = case / 16 % 2 == 1;
        let to = ReadCopies {
            tiles: [one, two],
            row: if twice { twin.va() } else { 0 },
            shortcut,
        };
        let packet = Dispatch {
            program,
            ..visit.stepped(to, third.unwrap_or(0)).unwrap()
        };
        runner.submit(&[packet]).unwrap();
        let asked = if alone { 2 } else { 3 };
        for (tiles, plane) in tiles.iter().zip([0, 0, 1]).take(asked) {
            let rows = floats(&read(&mut runner, &reads[plane], count * STREAM_WORDS * 4));
            let tiles = read(&mut runner, tiles, tile_bytes);
            assert_tiled(
                &format!("case {case}, read {plane}"),
                &tiles,
                &rows,
                STREAM_WORDS,
                CodeWidth::Int16,
            );
        }
        if alone {
            let left = read(&mut runner, &reads[1], count * STREAM_WORDS * 4);
            assert!(floats(&left).iter().all(|value| value.is_nan()), "{case}");
            let left = read(&mut runner, &tiles[2], tile_bytes);
            assert!(left.iter().all(|&byte| byte == 0), "{case}");
        }
        let written = floats(&read(&mut runner, &streams, count * stream_bytes(1)));
        let bytes = (count * STREAM_WORDS + 4) * 4;
        let [first, twin] = [&reads[0], &twin].map(|plane| read(&mut runner, plane, bytes));
        if twice {
            assert!(first == twin, "case {case}: the first read's copy");
        } else {
            assert!(floats(&twin).iter().all(|value| value.is_nan()), "{case}");
        }
        let faults = rows_words(&read(&mut runner, &fault, 4 * (count + 1)));
        for rows in more.iter().flatten() {
            for (update, more) in updates.iter_mut().zip(rows) {
                for (sum, more) in update.iter_mut().zip(more) {
                    *sum += more;
                }
            }
        }
        for (row, (old, update)) in old.iter().zip(&updates).enumerate() {
            assert_eq!(
                faults[row],
                u32::from(ill == Some(row)),
                "case {case}, row {row}"
            );
            if ill == Some(row) {
                continue;
            }
            let old = old.each_ref().map(Vec::as_slice);
            let new = if start {
                [(); 3].map(|()| update.clone())
            } else {
                let new = write_streams(old, &words[..9], &words[9..12], update).unwrap();
                new.map(|row| row.to_vec())
            };
            let new = new.each_ref().map(Vec::as_slice);
            for (stream, new) in new.iter().enumerate() {
                for (column, host) in new.iter().enumerate() {
                    let at = 3 * STREAM_WORDS * row + column / 16 * 48 + 16 * stream + column % 16;
                    let what = format!("case {case}, row {row}, stream {stream}, column {column}");
                    assert_eq!(written[at].to_bits(), host.to_bits(), "{what}");
                }
            }
            for (which, plane) in reads.iter().enumerate().take(asked - 1) {
                let card = floats(&read(&mut runner, plane, (count * STREAM_WORDS + 4) * 4));
                let mix = &words[12 + 3 * which..][..3];
                let host = read_streams(new, mix, &gain).unwrap();
                for (i, (card, host)) in card[row * STREAM_WORDS..].iter().zip(host).enumerate() {
                    let what = format!("case {case}, row {row}, read {which}, column {i}");
                    assert_eq!(card.to_bits(), host.to_bits(), "{what}: {card}, not {host}");
                }
                assert!(
                    card[count * STREAM_WORDS..].iter().all(|v| v.is_nan()),
                    "{case}"
                );
            }
        }
        assert_eq!(faults[count], 0, "case {case}");
    }
}

#[test]
#[ignore = "runs on a card"]
fn a_reduction_of_a_step_has_the_bits_of_the_host() {
    let mut runner = runner();
    let mut noise = Noise(0x9a17);
    for turn in 0..128 {
        // Every case runs with one wave a row and with many.
        let (case, program) = (
            turn / 2,
            [Program::NanoStepCombine, Program::NanoLoneCombine][turn % 2],
        );
        let count = COUNTS[case % 4];
        let picks =
            (0..count * GATES).flat_map(|i| uneven(&mut noise, LATENT_WORDS, case + i / GATES));
        let mut picks = picks.collect::<Vec<_>>();
        let weights = noise
            .row(count * GATES, 1.)
            .into_iter()
            .map(f32::abs)
            .collect::<Vec<_>>();
        let gain = noise.row(LATENT_WORDS, 2.);
        // The rows of a crowd lie by their experts, here in an order of no meaning.
        let places = (0..count * GATES)
            .map(|at| (at * 7 + case) % (count * GATES))
            .collect::<Vec<_>>();
        let ill = (count > 2).then_some(case % count);
        if let Some(ill) = ill {
            picks[places[ill * GATES + 3] * LATENT_WORDS + 5] = f32::INFINITY;
        }
        let named = places.iter().map(|&place| place as u32).collect::<Vec<_>>();
        let named = words_on_card(&runner, &named);
        let [picks_at, weights_at, gain_at] =
            [&picks, &weights, &gain].map(|row| row_on_card(&runner, row));
        let output = row_on_card(&runner, &vec![f32::NAN; count * LATENT_WORDS + 4]);
        let fault = on_card(&runner, &[0; 4 * (MOST_STEP_ROWS + 1)]);
        let reduction = StepReduction {
            picks: picks_at.va(),
            places: named.va(),
            weights: weights_at.va(),
            output: output.va(),
            gain: gain_at.va(),
            fault: fault.va(),
            rows: count,
        };
        let tile_bytes = count.div_ceil(TILE_ROWS) * CodeWidth::Int16.tile_bytes(LATENT_WORDS);
        let tiles = on_card(&runner, &vec![0; tile_bytes]);
        let packet = Dispatch {
            program,
            ..reduction.packet(tiles.va()).unwrap()
        };
        runner.submit(&[packet]).unwrap();
        let rows = floats(&read(&mut runner, &output, count * LATENT_WORDS * 4));
        let tiles = read(&mut runner, &tiles, tile_bytes);
        assert_tiled(
            &format!("case {case}"),
            &tiles,
            &rows,
            LATENT_WORDS,
            CodeWidth::Int16,
        );
        let faults = words(&read(&mut runner, &fault, 4 * (count + 1)));
        let card = floats(&read(&mut runner, &output, (count * LATENT_WORDS + 4) * 4));
        for row in 0..count {
            assert_eq!(
                faults[row],
                u32::from(ill == Some(row)),
                "case {case}, row {row}"
            );
            if ill == Some(row) {
                continue;
            }
            let ordered: [&[f32]; GATES] = std::array::from_fn(|gate| {
                &picks[places[row * GATES + gate] * LATENT_WORDS..][..LATENT_WORDS]
            });
            let weights = weights[row * GATES..][..GATES].try_into().unwrap();
            let host = normalized_latent(weights, &ordered, &gain).unwrap();
            for (i, (card, host)) in card[row * LATENT_WORDS..].iter().zip(host).enumerate() {
                assert_eq!(
                    card.to_bits(),
                    host.to_bits(),
                    "case {case}, row {row}, column {i}"
                );
            }
        }
        assert!(
            card[count * LATENT_WORDS..].iter().all(|v| v.is_nan()),
            "{case}"
        );
        assert_eq!(faults[count], 0, "case {case}");
    }
}

/// The gate and the norm of a card's heads by the programs any elementwise product and any norm run: the gated rows go to
/// `gated`.
pub(super) fn gate_and_norm(norm: &StepNorm, gated: u64) -> [Dispatch; 2] {
    let (heads, rows) = (norm.heads.len(), norm.rows);
    let count = rows * heads * HEAD_WORDS;
    let packet = |program, workgroups: u32, arguments| Dispatch {
        program,
        barrier: true,
        workgroups,
        arguments,
    };
    let gate = elementwise_flat(
        gated,
        norm.answers,
        norm.gates,
        0,
        count,
        ElementwiseOp::SiluGate,
    );
    let strides = |row: usize| NormStrides {
        row,
        group: HEAD_WORDS,
    };
    let normed = stream::norm(
        norm.to.first,
        gated,
        norm.gains,
        HEAD_WORDS,
        heads,
        rows,
        strides(heads * HEAD_WORDS),
        strides(norm.to.stride),
        heads,
        1e-5,
        None,
    );
    let normed = normed.unwrap();
    [
        packet(Program::Elementwise, count.div_ceil(256) as u32, gate),
        packet(Program::StreamNorm, normed.workgroups, normed.arguments),
    ]
}

/// The gate and the norm in one program leave what two programs leave, and the tiles of all heads.
#[test]
#[ignore = "runs on a card"]
fn a_normed_head_has_the_bits_of_the_gate_and_the_norm() {
    let mut runner = runner();
    let mut noise = Noise(0x40e3);
    let stride = DELTA_WORDS;
    for case in 0..32 {
        let count = COUNTS[case % 4];
        let normed = [(); 3].map(|()| row_on_card(&runner, &vec![f32::NAN; count * stride]));
        let tile = CodeWidth::Int16.tile_bytes(stride);
        let tiles = [(); 2].map(|()| on_card(&runner, &vec![0; count.div_ceil(TILE_ROWS) * tile]));
        for heads in [0..12, 12..24] {
            let planes = HeadPlanes::over(&heads, count);
            let mut held = vec![0.; planes.words()];
            for plane in [planes.delta, planes.gate] {
                let rows = (0..count).flat_map(|row| uneven(&mut noise, plane.stride, case + row));
                held[plane.first..][..count * plane.stride]
                    .copy_from_slice(&rows.collect::<Vec<_>>());
            }
            if case % 5 == 4 {
                held[planes.delta.first + case] = f32::NAN;
            }
            let on = row_on_card(&runner, &held);
            let gain = row_on_card(&runner, &noise.row(heads.len() * HEAD_WORDS, 2.));
            let gated = row_on_card(&runner, &vec![0.; count * planes.delta.stride]);
            let first = heads.start * HEAD_WORDS;
            let to = |plane: usize| Lines {
                first: past(normed[plane].va(), first),
                stride,
            };
            let merged = |to, tiles: u64| StepNorm {
                answers: past(on.va(), planes.delta.first),
                gates: past(on.va(), planes.gate.first),
                gains: gain.va(),
                to,
                tiles: (tiles, tile),
                heads: heads.clone(),
                rows: count,
            };
            let [gate, norm] = gate_and_norm(&merged(to(0), 0), gated.va());
            let plan = [
                gate,
                norm,
                merged(to(1), tiles[0].va()).packet().unwrap(),
                merged(Lines { first: 0, stride }, tiles[1].va())
                    .packet()
                    .unwrap(),
            ];
            runner.submit(&plan).unwrap();
        }
        let [theirs, mine, none] = normed
            .each_ref()
            .map(|of| floats(&read(&mut runner, of, count * stride * 4)));
        for (word, (a, b)) in mine.iter().zip(&theirs).enumerate() {
            let same = a.to_bits() == b.to_bits() || a.is_nan() && b.is_nan();
            assert!(same, "case {case}, word {word}: {a:e}, not {b:e}");
        }
        assert!(none.iter().all(|v| v.is_nan()));
        for tiles in &tiles {
            let tiles = read(&mut runner, tiles, count.div_ceil(TILE_ROWS) * tile);
            assert_tiled(
                &format!("case {case}"),
                &tiles,
                &mine,
                stride,
                CodeWidth::Int16,
            );
        }
    }
}

/// Diagnostic: what a launch of the small programs between the products of a step costs, in microseconds. `warm` is one of
/// a row of launches, `cold` one behind a copy of 64 MB, which leaves nothing of it in a cache of the card.
#[test]
#[ignore = "runs on a card"]
fn rates_of_the_programs_between_products() {
    let mut runner = runner();
    let zeros = |bytes: usize| {
        let mut buffer = runner.allocate_device((bytes + BEHIND) as u64).unwrap();
        buffer.zero().unwrap();
        buffer
    };
    let most = MOST_STEP_ROWS;
    let far = 64 << 20;
    let [from, to] = [(); 2].map(|()| zeros(far));
    let streams = zeros(stream_bytes(most));
    let planes = [(); 6].map(|()| zeros(most * STREAM_WORDS * 4));
    let picks = zeros(most * GATES * LATENT_WORDS * 4);
    let mut noise = Noise(0x4a7e);
    let scores = row_on_card(&runner, &noise.row(most * NEMOCHONK_EXPERTS, 6.));
    let words = row_on_card(&runner, &noise.row(STREAM_WORDS, 1.));
    let powers = POWERS.iter().flat_map(|word| word.to_le_bytes());
    let powers = on_card(&runner, &powers.collect::<Vec<_>>());
    let named = (0..most * GATES).map(|at| (at * 37 % NEMOCHONK_EXPERTS) as u32);
    let named = words_on_card(&runner, &named.collect::<Vec<_>>());
    let lines = [(); 4].map(|()| zeros(RECORDS_BYTES.max(SLOTS_BYTES)));
    let own = zeros(NEMOCHONK_EXPERTS * 16);
    let fault = zeros(most * 4);
    let read_of = |at: usize| Read {
        to: planes[at].va(),
        gain: words.va(),
    };
    let steps = |rows: usize| {
        let visit = Visit {
            streams: streams.va(),
            update: planes[2].va(),
            change: Change::Update {
                second: Some(planes[3].va()),
            },
            read: read_of(0),
            shortcut: Some(read_of(1)),
            constants: words.va(),
            fault: fault.va(),
            rows,
        };
        let copies = ReadCopies {
            tiles: [planes[4].va(), 0],
            row: 0,
            shortcut: planes[5].va(),
        };
        let route = StepRoute {
            scores: scores.va(),
            corrections: scores.va(),
            lists: None,
            weights: planes[0].va(),
            picks: planes[1].va(),
            fault: fault.va(),
            powers: powers.va(),
            rows,
        };
        let gather = StepGather {
            picks: named.va(),
            own: own.va(),
            records: GatheredRecords {
                ups: lines[0].va(),
                downs: lines[1].va(),
                slots: lines[2].va(),
            },
            places: lines[3].va(),
            first: 0,
            count: NEMOCHONK_EXPERTS / 2,
            rows,
            down_rows: CodeWidth::Int16.turned_rows(),
        };
        let reduction = StepReduction {
            picks: picks.va(),
            places: named.va(),
            weights: words.va(),
            output: planes[0].va(),
            gain: words.va(),
            fault: fault.va(),
            rows,
        };
        [
            ("visit", visit.stepped(copies, 0)),
            ("route", route.packet()),
            ("gather", gather.packet()),
            ("combine", reduction.packet(planes[4].va())),
        ]
    };
    let mut best = |plan: &[Dispatch]| {
        let took = (0..12).map(|_| runner.submit(plan).unwrap()).min();
        took.unwrap().as_secs_f64() * 1e6
    };
    let copy = || copied_quads(to.va(), from.va(), far / 16).unwrap();
    const TURNS: usize = 24;
    let copies = best(&(0..TURNS).map(|_| copy()).collect::<Vec<_>>());
    for rows in [1, 4, 32, 64, most] {
        for (name, packet) in steps(rows) {
            let packet = packet.unwrap();
            let warm = |turns: usize| vec![packet.clone(); turns];
            let warm = (best(&warm(TURNS + 1)) - best(&warm(1))) / TURNS as f64;
            let cold = { 0..TURNS }.flat_map(|_| [copy(), packet.clone()]);
            let cold = (best(&cold.collect::<Vec<_>>()) - copies) / TURNS as f64;
            println!("{name}, {rows} rows: warm {warm:.1} us, cold {cold:.1} us");
        }
    }
}
