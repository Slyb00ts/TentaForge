// =============================================================================
// File: lone_device_tests.rs
// Description: What a card decides for one NemoChonk row against what the host decides for a prompt block, bit for bit: the experts, the exponents of the decays, the cache row, the products of a list, and the sums of a norm.
// Example: cargo test --release -p tenta-backend-amd --features amd --lib kernels::nemochonk::lone_device_tests -- --ignored --nocapture --test-threads=1
// =============================================================================

use super::device_tests::{made_blocks, table_of};
use super::host::{Decays, IndexNorm};
use super::lone::{LoneRates, LoneRoute, LoneStore};
use super::matrix_device_tests::{floats, read, runner};
use super::plan::{
    DECAYS, LISTED_BYTES, Product, ProductMatrix, STORAGES, listed_products, lone_product,
};
use super::plan_tests::Noise;
use super::rows::{Change, ExpertReduction, POWERS, Read, VISIT_WORDS, Visit, stream_bytes};
use super::{GATES, LATENT_WORDS, STREAM_WORDS};
use crate::kernels::qwen::DispatchRunner;
use crate::memory::MemoryBuffer;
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
        let [scores, corrections] = scores(&mut noise, case);
        let buffers = [&scores, &corrections].map(|row| row_on_card(&runner, row));
        let lists = [(); 2].map(|()| on_card(&runner, &marks));
        let weights = row_on_card(&runner, &[f32::NAN; GATES + 2]);
        let fault = on_card(&runner, &[0; 64]);
        let paired = case % 5 != 1;
        let route = LoneRoute {
            scores: buffers[0].va(),
            corrections: buffers[1].va(),
            places: table.va(),
            lists: [lists[0].va(), if paired { lists[1].va() } else { 0 }],
            weights: weights.va(),
            fault: fault.va(),
            powers: powers.va(),
        };
        runner.submit(&[route.packet().unwrap()]).unwrap();
        let (experts, shares) = expert_route(&scores, &corrections).unwrap();
        let card = floats(&read(&mut runner, &weights, (GATES + 2) * 4));
        for (gate, (card, host)) in card.iter().zip(shares).enumerate() {
            assert_eq!(card.to_bits(), host.to_bits(), "case {case}, gate {gate}");
        }
        assert!(card[GATES..].iter().all(|v| v.is_nan()), "case {case}");
        for (rank, list) in lists.iter().enumerate() {
            let list = longs(&read(&mut runner, list, 4 * GATES * 8));
            for (word, &place) in list.iter().enumerate() {
                let (entry, input) = (word / 2, word % 2 == 1);
                let want = if input || (rank == 1 && !paired) {
                    mark(word)
                } else {
                    places[experts[entry % GATES] * 4 + rank * 2 + entry / GATES]
                };
                assert_eq!(place, want, "case {case}, card {rank}, word {word}");
            }
        }
        assert_eq!(read(&mut runner, &fault, 4), [0; 4], "case {case}");
    }
    // A word that is no number, wherever it is.
    for (word, value) in [(0, f32::NAN), (77, f32::INFINITY), (511, f32::NEG_INFINITY)] {
        for plane in 0..2 {
            let mut rows = scores(&mut noise, 2);
            rows[plane][word] = value;
            assert!(expert_route(&rows[0], &rows[1]).is_none());
            let buffers = rows.each_ref().map(|row| row_on_card(&runner, row));
            let list = on_card(&runner, &marks);
            let fault = on_card(&runner, &[0; 64]);
            let weights = row_on_card(&runner, &[0.; GATES]);
            let route = LoneRoute {
                scores: buffers[0].va(),
                corrections: buffers[1].va(),
                places: table.va(),
                lists: [list.va(), 0],
                weights: weights.va(),
                fault: fault.va(),
                powers: powers.va(),
            };
            runner.submit(&[route.packet().unwrap()]).unwrap();
            assert_eq!(
                read(&mut runner, &fault, 4),
                [1, 0, 0, 0],
                "{word}: {value}"
            );
            // The packets behind it still find matrices of the table.
            let list = longs(&read(&mut runner, &list, 4 * GATES * 8));
            assert!(list.iter().step_by(2).all(|place| places.contains(place)));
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
        let x = noise.row(STREAM_WORDS, 2.);
        let row = row_on_card(&runner, &x);
        let host = decays.exponents(&x);
        for heads in [0..24, 0..12, 12..24, 20..24] {
            let tables = [
                &alpha[heads.start * STREAM_WORDS..heads.end * STREAM_WORDS],
                &bias[heads.clone()],
                &decay[heads.clone()],
            ];
            let [weights, bias, decay] = tables.map(|table| row_on_card(&runner, table));
            let to = row_on_card(&runner, &[f32::NAN; DECAYS + 4]);
            let rates = LoneRates {
                row: row.va(),
                weights: weights.va(),
                bias: bias.va(),
                decay: decay.va(),
                to: to.va(),
                heads: heads.len(),
            };
            runner.submit(&[rates.packet().unwrap()]).unwrap();
            let card = floats(&read(&mut runner, &to, (DECAYS + 4) * 4));
            for (head, host) in heads.clone().zip(&host[heads.clone()]) {
                let card = card[head - heads.start];
                assert_eq!(
                    card.to_bits(),
                    host.to_bits(),
                    "case {case}, head {head} of {heads:?}: {card:e} for {host:e}"
                );
            }
            assert!(card[heads.len()..].iter().all(|v| v.is_nan()), "{heads:?}");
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
    let mut store = |rows: &[Vec<f32>; 3]| {
        let buffers = rows.each_ref().map(|row| row_on_card(&runner, row));
        let to = CODES.map(|codes| on_card(&runner, &vec![0xee; codes + 16]));
        let fault = on_card(&runner, &[0; 64]);
        let packet = LoneStore {
            rows: buffers.each_ref().map(MemoryBuffer::va),
            norm: tables.each_ref().map(MemoryBuffer::va),
            fault: fault.va(),
        }
        .packet([0; 3]);
        let mut packet = packet.unwrap();
        LoneStore::redirect(&mut packet, to.each_ref().map(MemoryBuffer::va)).unwrap();
        runner.submit(&[packet]).unwrap();
        let mut codes = Vec::new();
        for (to, count) in to.iter().zip(CODES) {
            let left = read(&mut runner, to, count + 16);
            assert_eq!(left[count..], [0xee; 16], "written past the codes");
            codes.extend_from_slice(&left[..count]);
        }
        (codes, read(&mut runner, &fault, 4)[0])
    };
    let mut sizes = vec![0., 1e-6, 0.004, 0.02, 0.3, 3., 60., 447.9, 463.9, 480., 1e6];
    sizes.extend((0..24).map(|power| 2f32.powi(power - 14)));
    for size in sizes {
        let mut rows = CODES.map(|words| noise.row(words, size));
        // Halves between two codes, and both zeros.
        for (i, word) in rows[0].iter_mut().enumerate().take(64) {
            *word = f32::from(i as u8 + 128) * 2f32.powi(i as i32 % 20 - 14);
        }
        (rows[1][3], rows[1][4]) = (0., -0.);
        let want = host.stored_row(&rows[0], &rows[1], &rows[2]).unwrap();
        let (codes, fault) = store(&rows);
        assert_eq!(
            (codes.as_slice(), fault),
            (want.as_slice(), 0),
            "values up to {size}"
        );
    }
    for (plane, word) in [(0, 0), (1, 255), (2, 64)] {
        let mut rows = CODES.map(|words| noise.row(words, 1.));
        rows[plane][word] = f32::NAN;
        assert!(host.stored_row(&rows[0], &rows[1], &rows[2]).is_none());
        assert_eq!(store(&rows).1, 1, "plane {plane}");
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
fn a_lone_visit_has_the_bits_of_the_host() {
    let mut runner = runner();
    let mut noise = Noise(0x7157);
    let room = |runner: &DispatchRunner| row_on_card(runner, &[f32::NAN; STREAM_WORDS + 4]);
    for case in 0..64 {
        let old: [Vec<f32>; 3] = std::array::from_fn(|_| uneven(&mut noise, STREAM_WORDS, case));
        let update = uneven(&mut noise, STREAM_WORDS, case);
        let words = noise.row(VISIT_WORDS, 1.);
        let gain = noise.row(STREAM_WORDS, 2.);
        let laid = (0..STREAM_WORDS / 16).flat_map(|turn| {
            { old.iter() }.flat_map(move |row| row[turn * 16..][..16].iter().copied())
        });
        let streams = row_on_card(&runner, &laid.collect::<Vec<_>>());
        let [update_at, words_at, gain_at] =
            [&update, &words, &gain].map(|row| row_on_card(&runner, row));
        let reads = [(); 2].map(|()| room(&runner));
        let fault = on_card(&runner, &[0; 64]);
        let [read_at, shortcut] = reads.each_ref().map(|row| Read {
            to: row.va(),
            gain: gain_at.va(),
        });
        let visit = Visit {
            streams: streams.va(),
            update: update_at.va(),
            change: Change::Update { second: None },
            read: read_at,
            shortcut: Some(shortcut),
            constants: words_at.va(),
            fault: fault.va(),
            rows: 1,
        };
        runner.submit(&[visit.lone().unwrap()]).unwrap();
        let rows = old.each_ref().map(Vec::as_slice);
        let new = write_streams(rows, &words[..9], &words[9..12], &update).unwrap();
        let new = new.each_ref().map(<[f32; STREAM_WORDS]>::as_slice);
        for (which, plane) in reads.iter().enumerate() {
            let card = floats(&read(&mut runner, plane, (STREAM_WORDS + 4) * 4));
            let mix = &words[12 + 3 * which..][..3];
            let host = read_streams(new, mix, &gain).unwrap();
            for (i, (card, host)) in card.iter().zip(host).enumerate() {
                let what = format!("case {case}, read {which}, column {i}");
                assert_eq!(card.to_bits(), host.to_bits(), "{what}: {card}, not {host}");
            }
            assert!(card[STREAM_WORDS..].iter().all(|v| v.is_nan()), "{case}");
        }
        assert_eq!(read(&mut runner, &fault, 4), [0; 4], "case {case}");
        assert_eq!(stream_bytes(1), 3 * STREAM_WORDS * 4);
    }
}

#[test]
#[ignore = "runs on a card"]
fn a_lone_reduction_has_the_bits_of_the_host() {
    let mut runner = runner();
    let mut noise = Noise(0x9a17);
    for case in 0..64 {
        let picks = (0..GATES).flat_map(|_| uneven(&mut noise, LATENT_WORDS, case));
        let picks = picks.collect::<Vec<_>>();
        let weights: [f32; GATES] = std::array::from_fn(|_| noise.row(1, 1.)[0].abs());
        let gain = noise.row(LATENT_WORDS, 2.);
        let places: [usize; GATES] = std::array::from_fn(|gate| (gate * 7 + case) % GATES);
        let named = places.map(|place| f32::from_bits(place as u32));
        let [picks_at, named, weights_at, gain_at] =
            [&picks[..], &named, &weights, &gain].map(|row| row_on_card(&runner, row));
        let output = row_on_card(&runner, &[f32::NAN; LATENT_WORDS + 4]);
        let fault = on_card(&runner, &[0; 64]);
        let reduction = ExpertReduction {
            picks: picks_at.va(),
            places: named.va(),
            weights: weights_at.va(),
            output: output.va(),
            gain: gain_at.va(),
            fault: fault.va(),
            rows: 1,
        };
        runner.submit(&[reduction.lone().unwrap()]).unwrap();
        let ordered = places.map(|place| &picks[place * LATENT_WORDS..][..LATENT_WORDS]);
        let host = normalized_latent(&weights, &ordered, &gain).unwrap();
        let card = floats(&read(&mut runner, &output, (LATENT_WORDS + 4) * 4));
        for (i, (card, host)) in card.iter().zip(host).enumerate() {
            assert_eq!(card.to_bits(), host.to_bits(), "case {case}, column {i}");
        }
        assert!(card[LATENT_WORDS..].iter().all(|v| v.is_nan()), "{case}");
        assert_eq!(read(&mut runner, &fault, 4), [0; 4], "case {case}");
    }
}
