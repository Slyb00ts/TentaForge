// =============================================================================
// File: tests.rs
// Description: The chain of a Nano tensor group as text: its jobs, its rounding and its bounds.
// Example: cargo test -p tenta-backend-nvidia --features nvidia nano_chain
// =============================================================================

use super::*;

#[test]
fn the_chain_is_one_kernel_of_whole_jobs() {
    for target in [Target::Sm86, Target::Sm89] {
        let kernel = nano_chain(target).unwrap();
        let bounds = &kernel.descriptor.bounds;
        assert_eq!(bounds.exact_block, Some([THREADS, 1, 1]));
        assert_eq!(bounds.max_local_bytes, 0);
        assert!(bounds.static_shared_bytes <= 8 << 10);
        let text = kernel.image.text();
        for op in Op::ALL {
            assert_eq!(text.matches(&format!("\nop_{}:", op as u32)).count(), 1);
        }
        nano_chain_scores(target).unwrap();
        for fp4 in [false, true] {
            nano_chain_arrange(target, fp4).unwrap();
        }
    }
}

#[test]
fn a_launch_has_a_block_a_job_and_an_arrangement_every_tile() {
    assert_eq!(nano_chain_grid(7).unwrap().grid, [7, 1, 1]);
    assert!(nano_chain_grid(0).is_none());
    assert_eq!(nano_chain_arrange_grid(32, 24).unwrap().grid, [3, 1, 1]);
    assert!(nano_chain_arrange_grid(24, 24).is_none() && nano_chain_arrange_grid(0, 3).is_none());
}

#[test]
fn the_fields_of_a_job_do_not_meet() {
    let mut words = vec![false; JOB / 4];
    let mut take = |at: usize, bytes: usize| {
        for word in &mut words[at / 4..(at + bytes) / 4] {
            assert!(!std::mem::replace(word, true), "{at}");
        }
    };
    for at in [field::OP, field::DONE, field::EXCHANGE, field::FLAGS] {
        take(at, 4);
    }
    for at in field::WAITS {
        take(at, 8);
    }
    for at in field::A {
        take(at, 8);
    }
    for at in field::N {
        take(at, 4);
    }
    assert!(words.into_iter().all(|taken| taken));
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
mod card {
    use super::super::experts::EXPERTS;
    use super::super::jobs::{Job, Planes, Steps};
    use super::super::select::tests::{Bench, Chance, floats, words};
    use super::*;
    use crate::driver::DeviceBuffer;

    /// The energies of a row whose root mean square is near `root`.
    fn energies_of(root: f32) -> Vec<f32> {
        vec![root * root * WIDTH as f32 / TILES as f32; TILES as usize]
    }

    /// The header of a pass of one row at position zero, whose block is the first of `cache`.
    fn first_row(bench: &Bench, blocks: &DeviceBuffer, cache: &DeviceBuffer) -> DeviceBuffer {
        let mut header = vec![0_u8; MOST_ROWS * (RUN + ROW)];
        let to = &mut header[MOST_ROWS * RUN..][..ROW];
        for (at, address) in [(row::BLOCKS, blocks), (row::CACHE, cache)] {
            to[at..][..8].copy_from_slice(&address.address().to_le_bytes());
        }
        bench.put(&header)
    }

    /// The best word of a row is the first of its greatest scores, also where the factor makes one score of two sums.
    #[test]
    #[ignore = "opens card 0"]
    fn the_best_word_is_the_first_of_the_greatest_scores() {
        const WORDS: usize = 8192;
        const FIRST: usize = 3 * WORDS;
        let bench = Bench::open();
        let header = bench.zeros(MOST_ROWS * (RUN + ROW));
        let mut chance = Chance(0x1234_5678_9abc_def1);
        let mut apart = 0;
        for case in 0..64 {
            // a few sums that lie next to each other among smaller ones, and a factor that has room for fewer numbers there
            let near = 1.75 + chance.number() * 0.2;
            let mut sums: Vec<f32> = (0..WORDS).map(|_| chance.number()).collect();
            for _ in 0..12 {
                let word = chance.next() as usize % WORDS;
                sums[word] = f32::from_bits(near.to_bits() + chance.next() as u32 % 3);
            }
            let candidates: Vec<_> = sums
                .chunks(16)
                .enumerate()
                .flat_map(|(group, own)| {
                    let most = own.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let at = own.iter().position(|&sum| sum == most).unwrap();
                    [most.to_bits(), (FIRST + 16 * group + at) as u32]
                })
                .flat_map(u32::to_le_bytes)
                .collect();
            let energies = bench.numbers(&energies_of(1.33 + case as f32 / 400.));
            let (candidates, own) = (bench.put(&candidates), bench.numbers(&sums));
            let answer = bench.zeros(ANSWER);
            let from = [&candidates, &energies, &own, &answer].map(DeviceBuffer::address);
            let job = Job::best(from, [WORDS / 16, FIRST], 0);
            bench.run(vec![vec![job]], &header, 1);
            let answer = words(&answer);
            let factor = f32::from_bits(answer[2]);
            let first = |of: &dyn Fn(f32) -> f32| {
                let most = sums.iter().map(|&sum| of(sum)).fold(f32::MIN, f32::max);
                (sums.iter().position(|&sum| of(sum) == most).unwrap(), most)
            };
            let (word, score) = first(&|sum| sum * factor);
            apart += usize::from(word != first(&|sum| sum).0);
            let found = [answer[1], answer[0]];
            assert_eq!(found, [(FIRST + word) as u32, score.to_bits()], "{case}");
        }
        assert!(apart > 0, "no case has two sums of one score");
    }

    /// One expert's score without a number leaves the row no weight that is one, whoever is chosen.
    #[test]
    #[ignore = "opens card 0"]
    fn a_score_without_a_number_leaves_a_row_no_weights() {
        let bench = Bench::open();
        let header = bench.zeros(MOST_ROWS * (RUN + ROW));
        let energies = bench.numbers(&energies_of(1.));
        for (expert, bias) in [
            (None, false),
            (Some(7), false),
            (Some(500), false),
            (Some(33), true),
        ] {
            let [mut scores, mut biases] = [(); 2].map(|()| vec![0_f32; EXPERTS as usize]);
            if let Some(expert) = expert {
                let own = if bias { &mut biases } else { &mut scores };
                own[expert] = f32::NAN;
            }
            let [scores, biases] = [scores, biases].map(|own| bench.numbers(&own));
            let record = bench.zeros(PICK_ROW);
            let [scores, energies, biases, to] =
                [&scores, &energies, &biases, &record].map(DeviceBuffer::address);
            let job = Job::pick(scores, energies, biases, to, 0);
            bench.run(vec![vec![job]], &header, 1);
            let (names, weights) = (words(&record), floats(&record));
            assert!(names[..PICKS].iter().all(|&name| name < EXPERTS));
            let weights = &weights[PICKS..];
            match expert {
                Some(_) => assert!(weights.iter().all(|weight| weight.is_nan()), "{weights:?}"),
                None => assert!(weights.iter().all(|weight| *weight > 0.), "{weights:?}"),
            }
        }
    }

    /// A row that brings a value without a number to the cache has no number behind its attention, though the cache's codes are read as
    /// numbers, all of them.
    #[test]
    #[ignore = "opens card 0"]
    fn a_row_without_a_number_in_the_cache_is_spoilt() {
        const CHANNELS: usize = 256;
        const COLUMNS: usize = CACHE_ROW + CHUNK_HEADS * CHANNELS;
        const OWN_TILES: usize = CHANNELS / TILE;
        let bench = Bench::open();
        let energies = bench.numbers(&energies_of(1.));
        let norm = bench.numbers(&vec![1.; 2 * (CACHE_ROW - 2 * CHANNELS)]);
        let blocks = bench.zeros(4);
        let mut chance = Chance(99);
        let values: Vec<f32> = (0..PIECES * COLUMNS).map(|_| chance.number()).collect();
        // no channel, then one of the key, of the value and of the selection's key
        let channels = [3, CHANNELS + 77, 2 * CHANNELS + 100];
        let spoils = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY];
        let spoilt = channels.map(|channel| spoils.map(|value| Some((channel, value))));
        for channel in [None].into_iter().chain(spoilt.into_iter().flatten()) {
            let mut values = values.clone();
            if let Some((channel, value)) = channel {
                values[2 * COLUMNS + channel] = value;
            }
            let raw = bench.numbers(&values);
            let cache = bench.zeros(LAYER_BLOCK);
            let header = first_row(&bench, &blocks, &cache);
            let [choice, record] = [CHOICE, RECORD].map(|bytes| bench.zeros(bytes));
            let codes = bench.zeros(OWN_TILES * TILE_CODES);
            let scales = bench.zeros(OWN_TILES * TILE_SCALES);
            let [raw, energies, norm, choice, record] =
                [&raw, &energies, &norm, &choice, &record].map(DeviceBuffer::address);
            let layer = Planes {
                at: 0,
                block: LAYER_BLOCK,
            };
            let steps = Steps {
                codes: OWN_TILES * TILE_CODES,
                scales: OWN_TILES * TILE_SCALES,
            };
            let to = [&codes, &scales].map(DeviceBuffer::address);
            let queries = raw + 4 * CACHE_ROW as u64;
            let keep = Job::keep([raw, energies, norm, choice], 4 * COLUMNS, layer, 0);
            let attend = Job::attend(
                [queries, energies, record, choice],
                4 * COLUMNS,
                layer,
                [0, 0, RECORD],
            );
            let fold = Job::fold([record, choice], to, steps, 0);
            bench.run(vec![vec![keep], vec![attend], vec![fold]], &header, 1);
            let scales = floats(&scales);
            for tile in 0..OWN_TILES {
                let scale = scales[tile * GROUP];
                assert_eq!(scale.is_nan(), channel.is_some(), "{channel:?}: {scale}");
            }
        }
    }
}
