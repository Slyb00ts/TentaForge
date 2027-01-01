// =============================================================================
// File: tests.rs
// Description: The positions that a row of a sparse Nano layer chooses, on a real card against the host's definition.
// Example: cargo test -p tenta-backend-nvidia --features nvidia nano_chain::select -- --ignored
// =============================================================================

use super::super::jobs::{Job, Planes};
use super::*;
use crate::driver::{Arg, Card, DeviceBuffer, Driver, ModuleMap};
use crate::emitter::kernels::kv_e4m3::e4m3_decode_bits;
use std::sync::Arc;
use tenta_tensor_parallel::nemochonk::selected_positions;

const WIDE: usize = WIDTH as usize;
const TILED: usize = TILES as usize;

/// Numbers that look like chance and are the same in every run.
pub(in super::super) struct Chance(pub u64);

impl Chance {
    pub fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    /// Between minus one and one.
    pub fn number(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1 << 23) as f32 - 1.
    }
}

pub(in super::super) struct Bench {
    card: Arc<Card>,
    chain: Arc<crate::driver::LoadedKernel>,
}

impl Bench {
    pub fn open() -> Self {
        Self::of(RowForm::Codes)
    }

    /// A card with the chain of rows in this form.
    pub fn of(form: RowForm) -> Self {
        let card = Driver::load().unwrap().open(0).unwrap();
        let target = crate::engine::target_of(&card).unwrap();
        let kernel = match form {
            RowForm::Codes => nano_chain(target),
            RowForm::Numbers => nano_chain_numbers(target),
        };
        let kernel = kernel.unwrap();
        let chain = ModuleMap::new()
            .load(&card, &kernel.descriptor, &kernel.image)
            .unwrap();
        Self { card, chain }
    }

    /// Run another kernel.
    pub fn launch(&self, kernel: &PtxKernel, grid: &LaunchConfig, args: &[Arg<'_>]) {
        let modules = ModuleMap::new();
        let program = modules.load(&self.card, &kernel.descriptor, &kernel.image);
        program.unwrap().launch(grid, args, None).unwrap();
        self.card.synchronize().unwrap();
    }

    pub fn target(&self) -> Target {
        crate::engine::target_of(&self.card).unwrap()
    }

    pub fn put(&self, bytes: &[u8]) -> DeviceBuffer {
        let buffer = self.card.alloc(bytes.len().max(4)).unwrap();
        buffer.write(bytes).unwrap();
        buffer
    }

    pub fn numbers(&self, numbers: &[f32]) -> DeviceBuffer {
        let bytes: Vec<_> = numbers.iter().flat_map(|x| x.to_le_bytes()).collect();
        self.put(&bytes)
    }

    pub fn zeros(&self, bytes: usize) -> DeviceBuffer {
        self.put(&vec![0; bytes])
    }

    /// Run stages of jobs one behind another.
    pub fn run(&self, stages: Vec<Vec<Job>>, header: &DeviceBuffer, rows: usize) {
        self.run_as(0, stages, header, rows);
    }

    /// Run them as the card of this rank would.
    pub fn run_as(&self, rank: u32, stages: Vec<Vec<Job>>, header: &DeviceBuffer, rows: usize) {
        let mut jobs = Vec::new();
        let mut behind = 0;
        for (counter, stage) in stages.into_iter().enumerate() {
            let count = stage.len();
            jobs.extend(stage.into_iter().map(|job| {
                let job = job.counts(counter);
                match counter.checked_sub(1) {
                    Some(before) => job.behind(0, before, behind),
                    None => job,
                }
            }));
            behind = count;
        }
        let bytes: Vec<u8> = jobs.iter().flat_map(|job| *job.bytes()).collect();
        let table = self.put(&bytes);
        let list = (0..jobs.len() as u32).flat_map(u32::to_le_bytes);
        let list = self.put(&list.collect::<Vec<_>>());
        let [counters, lost, peers] = [256, 4, 64].map(|bytes| self.zeros(bytes));
        let mut args = vec![
            Arg::Ptr(&table),
            Arg::Ptr(&list),
            Arg::Ptr(&counters),
            Arg::Ptr(&lost),
            Arg::Ptr(header),
            Arg::Ptr(&peers),
            Arg::Ptr(&peers),
        ];
        // the rank, a group of one that hears nobody, all rows, the stamp of the pass and no jobs left out
        args.extend([rank, 1, rows as u32, 0, 7, 0].map(Arg::U32));
        args.extend([0; CUTS].map(Arg::U32));
        self.chain
            .launch(&nano_chain_grid(jobs.len()).unwrap(), &args, None)
            .unwrap();
        self.card.synchronize().unwrap();
        assert_eq!(words(&lost), [0], "a lost pass");
    }
}

pub(in super::super) fn words(buffer: &DeviceBuffer) -> Vec<u32> {
    let mut bytes = vec![0; buffer.len()];
    buffer.read(&mut bytes).unwrap();
    bytes
        .as_chunks()
        .0
        .iter()
        .map(|&b| u32::from_le_bytes(b))
        .collect()
}

pub(in super::super) fn floats(buffer: &DeviceBuffer) -> Vec<f32> {
    words(buffer).into_iter().map(f32::from_bits).collect()
}

/// The keys of the selection over many positions.
#[derive(Clone, Copy, Debug)]
enum Keys {
    /// All different.
    Many,
    /// One of five, so most of the scores stand together with others.
    Few,
    /// All zero: every score is.
    None,
}

/// Rows of one seat choose the positions of the definition, whatever their scores are and whoever runs beside them, and have them by
/// slices.
#[test]
#[ignore = "opens card 0"]
fn rows_choose_the_positions_of_the_definition() {
    const ROWS: usize = 3;
    let bench = Bench::open();
    let mut chance = Chance(0x9E37_79B9_7F4A_7C15);
    for (visible, keys, below) in [
        // the first of the rows sees one position more than it may attend to
        (SEEN + ROWS, Keys::Many, false),
        (2300, Keys::Many, true),
        (5000, Keys::Many, false),
        (5000, Keys::Few, false),
        (5000, Keys::None, false),
        (40_003, Keys::Many, false),
        (40_003, Keys::Many, true),
        (40_003, Keys::Few, true),
        (200_000, Keys::Many, false),
    ] {
        let blocks = visible.div_ceil(BLOCK_POSITIONS);
        // the seat's blocks lie in the reverse of their order
        let table: Vec<u8> = (0..blocks as u32)
            .rev()
            .flat_map(u32::to_le_bytes)
            .collect();
        let five: Vec<u8> = (0..5 * INDEX).map(|_| chance.next() as u8 & 0xbf).collect();
        let mut plane = vec![0_u8; blocks * LAYER_BLOCK];
        let place = |position: usize| {
            let block = blocks - 1 - position / BLOCK_POSITIONS;
            block * LAYER_BLOCK + TO_INDEX + position % BLOCK_POSITIONS * INDEX
        };
        for position in 0..blocks * BLOCK_POSITIONS {
            let to = &mut plane[place(position)..][..INDEX];
            match keys {
                Keys::Many => to.fill_with(|| chance.next() as u8 & 0xbf),
                Keys::Few => {
                    let which = chance.next() as usize % 5;
                    to.copy_from_slice(&five[which * INDEX..][..INDEX]);
                }
                Keys::None => {}
            }
        }
        let (table, cache) = (bench.put(&table), bench.put(&plane));
        let mut header = vec![0_u8; MOST_ROWS * (RUN + ROW)];
        for row in 0..ROWS {
            let to = &mut header[MOST_ROWS * RUN + row * ROW..][..ROW];
            to[row::BLOCKS..][..8].copy_from_slice(&table.address().to_le_bytes());
            to[row::CACHE..][..8].copy_from_slice(&cache.address().to_le_bytes());
            let position = (visible - ROWS + row) as u32;
            to[row::POSITION..][..4].copy_from_slice(&position.to_le_bytes());
        }
        // the rows' scores of a slice lie behind one another, each in lines of its own length
        let sees = |row: usize| visible - ROWS + row + 1;
        let lines = |row: usize| sees(row).div_ceil(PARTS * LINE / 4);
        let before = |row: usize| (0..row).map(lines).sum::<usize>();
        for row in 0..ROWS {
            let to = MOST_ROWS * RUN + row * ROW + row::SCORES;
            header[to..to + 4].copy_from_slice(&(before(row) as u32).to_le_bytes());
        }
        let header = bench.put(&header);
        let numbers = 4 * QUERIES * INDEX;
        let pieces: Vec<f32> = (0..PIECES * ROWS * QUERIES * INDEX)
            .map(|_| chance.number())
            .collect();
        let queries = bench.numbers(&pieces);
        let choices = bench.zeros(ROWS * CHOICE);
        let mut weights = [[0_f32; QUERIES]; ROWS];
        for (row, own) in weights.iter_mut().enumerate() {
            // where all of them are below zero, so are the scores
            own.fill_with(|| {
                let weight = chance.number();
                if below { -weight.abs() } else { weight }
            });
            let bytes = own.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>();
            choices
                .view(row * CHOICE, bytes.len())
                .unwrap()
                .write(&bytes)
                .unwrap();
        }
        let apart = before(ROWS) * LINE;
        let seen = bench.zeros(PARTS * apart);
        let of = |row: usize| [choices.address() + (row * CHOICE) as u64, seen.address()];
        let layer = Planes {
            at: 0,
            block: LAYER_BLOCK,
            bits: BLOCK_POSITIONS.trailing_zeros(),
        };
        for shares in [4, 64] {
            let scans = (0..ROWS).flat_map(|row| {
                let queries = queries.address() + (row * numbers) as u64;
                (0..PARTS * shares).map(move |own| {
                    let [choice, scores] = of(row);
                    let (slice, share) = (own % PARTS, own / PARTS);
                    let from = [queries, choice, scores + (slice * apart) as u64];
                    Job::scan(from, numbers * ROWS, layer, slice, [row, share, shares])
                })
            });
            let pairs = (0..ROWS).flat_map(|row| (0..SHARES / 2).map(move |pair| (row, pair)));
            bench.run(
                vec![
                    scans.collect(),
                    pairs
                        .clone()
                        .map(|(row, i)| Job::count(of(row), apart, row, i))
                        .collect(),
                    pairs
                        .clone()
                        .map(|(row, i)| Job::mark(of(row), apart, row, i))
                        .collect(),
                    (0..ROWS)
                        .map(|row| Job::settle(of(row), apart, row))
                        .collect(),
                    pairs
                        .map(|(row, i)| Job::list(of(row), apart, row, i))
                        .collect(),
                    (0..ROWS).map(|row| Job::deal(of(row)[0], row)).collect(),
                ],
                &header,
                ROWS,
            );
            let (scores, choice) = (floats(&seen), words(&choices));
            for row in 0..ROWS {
                let sees = sees(row);
                let slice_of = |position: usize| position / BLOCK_POSITIONS % PARTS;
                let scores: Vec<_> = (0..sees)
                    .map(|position| {
                        let own = position / TURN * BLOCK_POSITIONS + position % BLOCK_POSITIONS;
                        scores[slice_of(position) * apart / 4 + before(row) * LINE / 4 + own]
                    })
                    .collect();
                let own = &choice[row * CHOICE / 4..][..CHOICE / 4];
                let case = format!("{visible} {keys:?} {below} {shares} row {row}");
                assert_eq!(own[BAD / 4], 0, "{case}");
                assert!(own[COUNTS / 4..KEYS / 4].iter().all(|&n| n == 0), "{case}");
                assert_eq!(own[COUNT / 4], 0, "{case}");
                for position in (0..sees).step_by(997) {
                    let key = &plane[place(position)..][..INDEX];
                    let want: f64 = (0..QUERIES)
                        .map(|query| {
                            let dot = key.iter().enumerate().map(|(i, &code)| {
                                let parts = (0..PIECES).map(|piece| {
                                    let first = (piece * ROWS + row) * QUERIES * INDEX;
                                    f64::from(pieces[first + query * INDEX + i])
                                });
                                parts.sum::<f64>() * f64::from(e4m3_decode_bits(code).unwrap())
                            });
                            dot.sum::<f64>().max(0.) * f64::from(weights[row][query])
                        })
                        .sum();
                    let away = (f64::from(scores[position]) - want).abs();
                    assert!(away <= 1e-4 * want.abs().max(1.), "{case} at {position}");
                }
                let want = selected_positions(&[&scores], sees).unwrap();
                let list = |at: usize, count: usize| -> Vec<_> {
                    let own = own[at / 4..][..count].iter();
                    own.map(|&at| at as usize).collect()
                };
                assert!(list(LIST, SEEN) == want, "{case}");
                for slice in 0..PARTS {
                    let place = list(OF_SLICE + 8 * slice, 2);
                    let kept = want.iter().filter(|&&at| slice_of(at) == slice);
                    let kept: Vec<_> = kept.copied().collect();
                    let dealt = list(SLICED + 4 * place[0], place[1]);
                    assert!(dealt == kept, "{case} slice {slice}");
                }
            }
        }
    }
}

/// The input of the queries is the row over its root mean square, normed over its channels, and its weights are the four
/// products of the same row.
#[test]
#[ignore = "opens card 0"]
fn a_row_asks_with_its_norm_and_weighs_with_itself() {
    let bench = Bench::open();
    let mut chance = Chance(77);
    let row: Vec<f32> = (0..WIDE).map(|_| 3. * chance.number() + 0.5).collect();
    let constants: Vec<f32> = (0..6 * WIDE).map(|_| chance.number()).collect();
    // the energies belong to the row before its gains, and are any numbers here
    let energies: Vec<f32> = (0..TILED).map(|_| 40. + chance.number()).collect();
    let mut header = vec![0_u8; MOST_ROWS * (RUN + ROW)];
    let at = MOST_ROWS * RUN + row::POSITION;
    header[at..at + 4].copy_from_slice(&(SEEN as u32).to_le_bytes());
    let header = bench.put(&header);
    let [numbers, own, given] = [&row, &energies, &constants].map(|x| bench.numbers(x));
    let [choice, codes, scales] = [
        CHOICE,
        TILED * RowForm::Codes.tile(),
        TILED * RowForm::Codes.scales(),
    ]
    .map(|n| bench.zeros(n));
    let from = [&numbers, &own, &given, &choice].map(DeviceBuffer::address);
    let to = [&codes, &scales].map(DeviceBuffer::address);
    bench.run(vec![vec![Job::ask(from, to, 0)]], &header, 1);
    let turn = 1. / (energies.iter().sum::<f32>() / WIDE as f32 + 1e-5).sqrt();
    let row: Vec<f64> = row.iter().map(|x| f64::from(x * turn)).collect();
    let mean = row.iter().sum::<f64>() / WIDE as f64;
    let spread = row.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / WIDE as f64;
    let spread = (spread + 1e-6).sqrt();
    let constant = |plane: usize, i: usize| f64::from(constants[plane * WIDE + i]);
    let mut bytes = vec![0; codes.len()];
    codes.read(&mut bytes).unwrap();
    let scales = floats(&scales);
    for (i, x) in row.iter().enumerate() {
        let want = (x - mean) / spread * constant(0, i) + constant(1, i);
        let (tile, column) = (i / TILE, i % TILE);
        let at = tile * RowForm::Codes.tile()
            + (column >> 2 & 3) * 16
            + (column >> 4) * 4
            + (column & 3);
        let code = i32::from(bytes[at] as i8) * 256 + i32::from(bytes[at + 8] as i8);
        let found = f64::from(code) * f64::from(scales[tile * GROUP]);
        assert!((found - want).abs() < 4e-4, "{i}: {found} for {want}");
    }
    let weights = floats(&choice);
    for (query, &found) in weights[..QUERIES].iter().enumerate() {
        let want = row
            .iter()
            .enumerate()
            .map(|(i, x)| x * constant(2 + query, i));
        let want = want.sum::<f64>() / 512_f64.sqrt();
        let found = f64::from(found);
        assert!((found - want).abs() < 1e-3, "{query}: {found} for {want}");
    }
}
