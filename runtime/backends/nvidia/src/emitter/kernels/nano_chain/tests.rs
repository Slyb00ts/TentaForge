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
        nano_chain_arrange(target).unwrap();
    }
}

#[test]
fn pairing_the_byte_planes_uses_fewer_matrix_instructions_with_the_same_jobs() {
    for target in [Target::Sm86, Target::Sm89] {
        let wide = nano_chain(target).unwrap();
        let count = wide.image.text().matches("mma.sync.").count();
        for timed in [false, true] {
            let paired = nano_chain_few(target, timed).unwrap();
            let bounds = &paired.descriptor.bounds;
            assert_eq!(bounds.exact_block, wide.descriptor.bounds.exact_block);
            assert_eq!(
                bounds.static_shared_bytes,
                wide.descriptor.bounds.static_shared_bytes
            );
            assert_eq!(bounds.max_local_bytes, 0);
            let text = paired.image.text();
            let instructions = text.matches("mma.sync.").count();
            assert!(instructions > 0 && instructions < count);
            for op in Op::ALL {
                assert_eq!(text.matches(&format!("\nop_{}:", op as u32)).count(), 1);
            }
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
    use super::super::jobs::{
        CacheSlice, FoldRecords, Folded, Folds, Job, Leaves, Planes, Product, Steps,
    };
    use super::super::select::tests::{Bench, Chance, floats, words};
    use super::*;
    use crate::driver::{Arg, DeviceBuffer};
    use crate::emitter::kernels::kv_e4m3::e4m3_decode_bits;
    use crate::emitter::kernels::nemochonk::int8::{int8_threads, int8_threads_grid};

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
                bits: BLOCK_POSITIONS.trailing_zeros(),
            };
            let slice = CacheSlice { index: 0, of: 1 };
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
                slice,
                [0, 0, RECORD],
            );
            let from = FoldRecords {
                values: record,
                heads: record + 4 * CHANNELS as u64,
                step: RECORD,
                count: Folds::Runs(slice),
            };
            let fold = Job::fold(&from, choice, Folded::Codes { to, steps }, 0);
            bench.run(vec![vec![keep], vec![attend], vec![fold]], &header, 1);
            let scales = floats(&scales);
            for tile in 0..OWN_TILES {
                let scale = scales[tile * GROUP];
                assert_eq!(scale.is_nan(), channel.is_some(), "{channel:?}: {scale}");
            }
        }
    }

    /// The product of a part of a matrix, rows and columns that lie among the others of the whole one, has the bits of the
    /// definition over the file's rows, for passes of one group of rows and of more.
    #[test]
    #[ignore = "opens card 0"]
    fn a_part_of_a_whole_matrix_has_the_sums_of_the_files_rows() {
        const COLUMNS: usize = 1024;
        const HEIGHT: usize = 128;
        const TILES: usize = COLUMNS / TILE;
        const ROWS: usize = 11;
        let bench = Bench::open();
        let mut chance = Chance(0x0bad_cafe_dead_beef);
        let file: Vec<u8> = (0..HEIGHT * TILES)
            .flat_map(|_| {
                let scale = 0x1000 + (chance.next() % 0x0c00) as u16;
                let codes = (0..32).map(|_| chance.next() as u8).collect::<Vec<_>>();
                scale.to_le_bytes().into_iter().chain(codes)
            })
            .collect();
        let block = |row: usize, tile: usize| &file[(row * TILES + tile) * 34..][..34];
        let laid = bench.zeros(file.len());
        let program = int8_threads(bench.target()).unwrap();
        let grid = int8_threads_grid([COLUMNS as u32, HEIGHT as u32]).unwrap();
        let from = bench.put(&file);
        let args = [Arg::Ptr(&from), Arg::Ptr(&laid), Arg::U32(COLUMNS as u32)];
        bench.launch(&program, &grid, &args);

        // the rows of the pass as two planes of codes with a scale a tile
        let steps = Steps {
            codes: TILES * TILE_CODES,
            scales: TILES * TILE_SCALES,
        };
        let groups = ROWS.div_ceil(GROUP);
        let mut codes = vec![0_u8; groups * steps.codes];
        let mut scales = vec![0_u8; groups * steps.scales];
        let mut planes = vec![[0_i32; 2]; ROWS * COLUMNS];
        let mut factors = vec![0_f32; ROWS * TILES];
        for row in 0..ROWS {
            for tile in 0..TILES {
                let factor = (1.5 + chance.number()) * 1e-4;
                factors[row * TILES + tile] = factor;
                let at = row / GROUP * steps.scales + tile * TILE_SCALES + row % GROUP * 4;
                scales[at..at + 4].copy_from_slice(&factor.to_le_bytes());
                let cell = row / GROUP * steps.codes + tile * TILE_CODES + row % GROUP * 64;
                for column in 0..TILE {
                    let two = [0; 2].map(|_: i32| i32::from(chance.next() as i8));
                    planes[row * COLUMNS + tile * TILE + column] = two;
                    let at = cell + column / 4 % 4 * 16 + column / 16 * 4 + column % 4;
                    codes[at] = two[0] as u8;
                    codes[at + 8] = two[1] as u8;
                }
            }
        }
        let (codes, scales) = (bench.put(&codes), bench.put(&scales));
        let header = bench.zeros(MOST_ROWS * (RUN + ROW));
        for (first, columns) in [(0, 0..COLUMNS), (32, 256..768), (64, 640..896)] {
            let tiles = columns.start / TILE..columns.end / TILE;
            for rows in [1, 8, ROWS] {
                let step = 4 * HEIGHT;
                let out = bench.zeros(ROWS * step);
                let at = |bytes: usize, buffer: &DeviceBuffer| buffer.address() + bytes as u64;
                let jobs = (first / 32..HEIGHT / 32).map(|job| {
                    let part = job * 2 * TILES * TILE_Q8 + tiles.start * TILE_Q8;
                    Job::product(
                        false,
                        &Product {
                            weights: at(part, &laid),
                            unit: TILES * TILE_Q8,
                            tiles: tiles.len(),
                            codes: at(tiles.start * TILE_CODES, &codes),
                            scales: at(tiles.start * TILE_SCALES, &scales),
                            steps,
                            pick: 0,
                            expert: 0,
                            row: None,
                            leaves: Leaves::Rows {
                                to: at(job * 32 * 4, &out),
                                step,
                            },
                        },
                    )
                });
                bench.run(vec![jobs.collect()], &header, rows);
                let found = floats(&out);
                let (found, rest) = found.as_chunks::<HEIGHT>();
                assert!(rest.is_empty());
                for (row, found) in found.iter().enumerate() {
                    for (line, found) in found.iter().enumerate() {
                        let sum = tiles.clone().fold(0_f32, |sum, tile| {
                            let block = block(line, tile);
                            let whole = [0, 1].map(|plane| {
                                let own = &planes[row * COLUMNS + tile * TILE..][..TILE];
                                let own = own.iter().zip(&block[2..]);
                                let sum: i32 = own
                                    .map(|(two, &code)| two[plane] * i32::from(code as i8))
                                    .sum();
                                sum as f32
                            });
                            let whole = whole[0].mul_add(256., whole[1]);
                            let scale = u16::from_le_bytes([block[0], block[1]]);
                            let by = tenta_quant::fp16_to_f32(scale) * factors[row * TILES + tile];
                            whole.mul_add(by, sum)
                        });
                        let sum = if row < rows && line >= first { sum } else { 0. };
                        let case = format!("{columns:?} of row {line} by row {row} of {rows}");
                        assert_eq!(found.to_bits(), sum.to_bits(), "{case}");
                    }
                }
            }
        }
    }

    /// A row has the same bits whether one, two or four cards keep the positions that it attends to, and those bits are near the
    /// definition's: behind the first position, on both sides of a piece's and a block's end, at the last position that sees all
    /// others and behind a choice that gives the slices unequal parts.
    #[test]
    #[ignore = "opens card 0"]
    fn a_row_attends_alike_over_one_two_and_four_cards() {
        const CHANNELS: usize = 256;
        const COLUMNS: usize = CACHE_ROW + CHUNK_HEADS * CHANNELS;
        const OWN_TILES: usize = CHUNK_HEADS * CHANNELS / TILE;
        const RUNS: usize = select::SEEN / CHUNK;
        const LINE: usize = 4 * CHANNELS;
        const APART: usize = CHUNK_HEADS * (LINE + 16);
        let to_value = BLOCK_POSITIONS * CHANNELS;
        let bench = Bench::open();
        let mut chance = Chance(0x5151_7e57_0b5e_55ed);
        let energies = bench.numbers(&energies_of(1.));
        let norm = bench.numbers(&vec![1.; 2 * (CACHE_ROW - 2 * CHANNELS)]);
        let values: Vec<f32> = (0..PIECES * COLUMNS).map(|_| chance.number()).collect();
        let raw = bench.numbers(&values);
        for visible in [1, 16, 17, 64, 65, 1000, select::SEEN, 5000] {
            let codes: Vec<u8> = (0..visible * 2 * CHANNELS)
                .map(|_| chance.next() as u8 & 0xbf)
                .collect();
            // the list of a choice has nearly nothing of the last slice, and always the row's own position
            let own = visible - 1;
            let slice_of = |position: usize| position / BLOCK_POSITIONS % SLICES;
            let list: Vec<usize> = if visible > select::SEEN {
                let mut of_last = 0;
                let few = (0..own).filter(|&at| {
                    let last = slice_of(at) == SLICES - 1;
                    of_last += usize::from(last);
                    !last || of_last < 4
                });
                few.take(select::SEEN - 1).chain([own]).collect()
            } else {
                (0..visible).collect()
            };
            let mut choice = vec![0_u8; CHOICE];
            if visible > select::SEEN {
                let mut begins = 0;
                for slice in 0..SLICES {
                    let kept: Vec<_> = list.iter().filter(|&&at| slice_of(at) == slice).collect();
                    for (i, &&at) in kept.iter().enumerate() {
                        let to = select::SLICED + 4 * (begins + i);
                        choice[to..to + 4].copy_from_slice(&(at as u32).to_le_bytes());
                    }
                    let place = select::OF_SLICE + 8 * slice;
                    choice[place..place + 4].copy_from_slice(&(begins as u32).to_le_bytes());
                    choice[place + 4..place + 8]
                        .copy_from_slice(&(kept.len() as u32).to_le_bytes());
                    begins += kept.len();
                }
            }
            let answers = [1, 2, 4].map(|ranks| {
                let bits = (BLOCK_POSITIONS * ranks).trailing_zeros();
                let blocks = visible.div_ceil(BLOCK_POSITIONS * ranks);
                // the seat's blocks lie in the reverse of their order
                let table: Vec<_> = (0..blocks as u32)
                    .rev()
                    .flat_map(u32::to_le_bytes)
                    .collect();
                let table = bench.put(&table);
                let slices = bench.zeros(SLICES * APART);
                let place = |position: usize| {
                    let block = blocks - 1 - position / (BLOCK_POSITIONS * ranks);
                    block * LAYER_BLOCK + position % BLOCK_POSITIONS * CHANNELS
                };
                let layer = Planes {
                    at: 0,
                    block: LAYER_BLOCK,
                    bits,
                };
                let mut row_codes = Vec::new();
                for rank in 0..ranks {
                    let mut plane = vec![0_u8; blocks * LAYER_BLOCK];
                    let keeps = |position: usize| position / BLOCK_POSITIONS % ranks == rank;
                    for position in (0..own).filter(|&position| keeps(position)) {
                        let from = &codes[position * 2 * CHANNELS..][..2 * CHANNELS];
                        let to = place(position);
                        plane[to..to + CHANNELS].copy_from_slice(&from[..CHANNELS]);
                        plane[to + to_value..][..CHANNELS].copy_from_slice(&from[CHANNELS..]);
                    }
                    let cache = bench.put(&plane);
                    let mut header = vec![0_u8; MOST_ROWS * (RUN + ROW)];
                    let to = &mut header[MOST_ROWS * RUN..][..ROW];
                    for (at, address) in [(row::BLOCKS, &table), (row::CACHE, &cache)] {
                        to[at..][..8].copy_from_slice(&address.address().to_le_bytes());
                    }
                    for at in [row::POSITION, row::LAST] {
                        to[at..][..4].copy_from_slice(&(own as u32).to_le_bytes());
                    }
                    let header = bench.put(&header);
                    let choice = bench.put(&choice);
                    let records = bench.zeros(SLICES * CHUNK_HEADS * RUNS * RECORD);
                    let [raw, energies, norm, choice, records] =
                        [&raw, &energies, &norm, &choice, &records].map(DeviceBuffer::address);
                    let keep = Job::keep([raw, energies, norm, choice], 4 * COLUMNS, layer, 0);
                    let queries = raw + 4 * CACHE_ROW as u64;
                    let kept = || (0..SLICES).filter(|slice| slice % ranks == rank);
                    let of = |slice: usize, head: usize, run: usize| {
                        let index = (slice * CHUNK_HEADS + head) * RUNS + run;
                        records + (index * RECORD) as u64
                    };
                    let named = |index: usize| CacheSlice { index, of: SLICES };
                    let attends = kept().flat_map(|slice| {
                        (0..RUNS).map(move |run| {
                            Job::attend(
                                [queries, energies, of(slice, 0, run), choice],
                                4 * COLUMNS,
                                layer,
                                named(slice),
                                [0, run * CHUNK, RUNS * RECORD],
                            )
                        })
                    });
                    let folds = kept().flat_map(|slice| {
                        let to = slices.address() + (slice * APART) as u64;
                        (0..CHUNK_HEADS).map(move |head| {
                            let values = of(slice, head, 0);
                            let from = FoldRecords {
                                values,
                                heads: values + LINE as u64,
                                step: RECORD,
                                count: Folds::Runs(named(slice)),
                            };
                            let to = Folded::Record {
                                values: to + (head * LINE) as u64,
                                head: to + (CHUNK_HEADS * LINE + 16 * head) as u64,
                            };
                            Job::fold(&from, choice, to, 0)
                        })
                    });
                    let stages = vec![vec![keep], attends.collect(), folds.collect()];
                    bench.run_as(rank as u32, stages, &header, 1);
                    // the row's own position goes to the card that keeps it, and nothing else changes on any
                    let mut after = vec![0; plane.len()];
                    cache.read(&mut after).unwrap();
                    if keeps(own) {
                        let to = place(own);
                        let index = blocks - 1 - own / (BLOCK_POSITIONS * ranks);
                        let index = index * LAYER_BLOCK
                            + 2 * to_value
                            + own % BLOCK_POSITIONS * (CACHE_ROW - 2 * CHANNELS);
                        for (from, bytes) in [
                            (to, CHANNELS),
                            (to + to_value, CHANNELS),
                            (index, CACHE_ROW - 2 * CHANNELS),
                        ] {
                            row_codes.extend_from_slice(&after[from..from + bytes]);
                            after[from..from + bytes].fill(0);
                        }
                    }
                    assert!(
                        after == plane,
                        "{visible} positions, card {rank} of {ranks}"
                    );
                }
                let made = [
                    bench.zeros(OWN_TILES * TILE_CODES),
                    bench.zeros(OWN_TILES * TILE_SCALES),
                ];
                let [none, header] = [CHOICE, MOST_ROWS * (RUN + ROW)].map(|n| bench.zeros(n));
                let steps = Steps {
                    codes: OWN_TILES * TILE_CODES,
                    scales: OWN_TILES * TILE_SCALES,
                };
                let folds = (0..CHUNK_HEADS).map(|head| {
                    let from = FoldRecords {
                        values: slices.address() + (head * LINE) as u64,
                        heads: slices.address() + (CHUNK_HEADS * LINE + 16 * head) as u64,
                        step: APART,
                        count: Folds::Slices,
                    };
                    let tile = head * CHANNELS / TILE;
                    let to = [
                        made[0].address() + (tile * TILE_CODES) as u64,
                        made[1].address() + (tile * TILE_SCALES) as u64,
                    ];
                    Job::fold(&from, none.address(), Folded::Codes { to, steps }, 0)
                });
                bench.run(vec![folds.collect()], &header, 1);
                (words(&made[0]), words(&made[1]), row_codes)
            });
            let [one, two, four] = &answers;
            assert_eq!(one.2.len(), CACHE_ROW, "{visible} positions");
            assert!(one == two && one == four, "{visible} positions");
            let number = |code: u8| f64::from(e4m3_decode_bits(code).unwrap());
            let turn = 1. / (1_f64 + 1e-5).sqrt();
            let (bytes, scales) = (&one.0, &one.1);
            for head in 0..CHUNK_HEADS {
                let query: Vec<f64> = (0..CHANNELS)
                    .map(|i| {
                        let column = CACHE_ROW + head * CHANNELS + i;
                        let pieces = (0..PIECES).map(|n| f64::from(values[n * COLUMNS + column]));
                        pieces.sum::<f64>() * turn / 16.
                    })
                    .collect();
                let code = |at: usize, i: usize| {
                    let all = &codes[at * 2 * CHANNELS..];
                    number(if at == own { one.2[i] } else { all[i] })
                };
                let scores: Vec<f64> = list
                    .iter()
                    .map(|&at| (0..CHANNELS).map(|i| query[i] * code(at, i)).sum())
                    .collect();
                let mass: f64 = scores.iter().map(|score: &f64| score.exp()).sum();
                for i in (0..CHANNELS).step_by(5) {
                    let weighed = list.iter().zip(&scores);
                    let want = weighed.map(|(&at, score)| score.exp() * code(at, CHANNELS + i));
                    let want = want.sum::<f64>() / mass;
                    let tile = (head * CHANNELS + i) / TILE;
                    let column = i % TILE;
                    let at = tile * TILE_CODES
                        + (column >> 2 & 3) * 16
                        + (column >> 4) * 4
                        + (column & 3);
                    let byte = |at: usize| (bytes[at / 4] >> (8 * (at % 4))) as u8 as i8;
                    let code = i32::from(byte(at)) * 256 + i32::from(byte(at + 8));
                    let found = f64::from(code) * f64::from(f32::from_bits(scales[tile * GROUP]));
                    let away = (found - want).abs();
                    assert!(
                        away < 1e-3,
                        "{visible} positions, head {head}: {found} for {want}"
                    );
                }
            }
        }
    }
}
