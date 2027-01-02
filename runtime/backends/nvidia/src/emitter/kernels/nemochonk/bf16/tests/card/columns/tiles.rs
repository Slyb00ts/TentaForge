// =============================================================================
// File: tiles.rs
// Description: BF16 products of a Nano prompt from the decode rows' own tiles on a card: bits against the order of the file, faults, time.
// Example: cargo test --release -p tenta-backend-nvidia --features nvidia bf16::tests::card::columns::tiles -- --ignored --test-threads 1
// =============================================================================

//! Every bank here is laid by the program that lays the matrices of a tensor group at its load. What a launch must not read beside its tiles
//! has no numbers and infinities: a wrong place shows in the sums, and no launch may store beside its outputs.

use super::super::times::{Form, Recorder, in_turn};
use super::*;
use crate::emitter::kernels::nano_chain::jobs::{Job, Leaves, Product, Steps};
use crate::emitter::kernels::nano_chain::{
    CUTS, GROUP, MOST_ROWS, ROW, RUN, RowForm, TileKind, nano_chain_arrange_bf16,
    nano_chain_arrange_grid, nano_chain_grid, nano_chain_numbers,
};
use crate::emitter::kernels::nemochonk::bf16::tiles::*;
use crate::nano_group::tests::bf16_part;
use std::collections::BTreeMap;
use tenta_tensor_parallel::nemochonk::group::part_columns;

pub(super) const TILE: usize = BYTES as usize;
const COLUMNS: usize = super::super::super::super::tiles::COLUMNS as usize;
/// Passes on both sides of a block's end, and of 2,048 rows.
const PASSES: [usize; 6] = [1, 127, 128, 129, 2048, 2049];

/// The program that lays a bank, and those of the tiles for whole sums, activated ones and quarters.
pub(super) struct Tiler {
    lay: Arc<LoadedKernel>,
    pub(super) makes: [Arc<LoadedKernel>; 3],
}

/// Which of those programs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Make {
    Sums,
    Activated,
    Quarter,
}

impl Make {
    pub(super) const fn stored(self) -> Stored {
        match self {
            Self::Activated => Stored::Activated,
            _ => Stored::Sums,
        }
    }
}

/// A bank on the card and where its first tile lies.
pub(super) type Bank<'a> = (&'a DeviceBuffer, Tiles);

impl Tiler {
    pub(super) fn new(bench: &Bench) -> Self {
        let load = |kernel: PtxKernel| {
            let loaded = bench
                .modules
                .load(&bench.card, &kernel.descriptor, &kernel.image);
            loaded.unwrap()
        };
        let makes = [
            (Stored::Sums, Lift::Exponents),
            (Stored::Activated, Lift::Exponents),
            (Stored::Sums, Lift::Kept),
        ]
        .map(|(stored, lift)| load(nano_bf16_tiles(bench.target, stored, lift).unwrap()));
        let registers = makes.each_ref().map(|own| own.attributes().registers);
        println!("tiles: {registers:?} registers");
        Self {
            lay: load(nano_chain_arrange_bf16(bench.target).unwrap()),
            makes,
        }
    }

    /// Rows of the file as the load lays them, behind a tile of bad values and before another.
    pub(super) fn bank(&self, bench: &Bench, weights: &[u16], columns: usize) -> DeviceBuffer {
        let rows = weights.len() / columns;
        let bytes = 2 * weights.len();
        let bad: Vec<u16> = (0..TILE / 2).map(|i| BAD[i % BAD.len()]).collect();
        let bad = halves(&bad);
        let bank = bench.card.alloc(bytes + 2 * TILE).unwrap();
        for at in [0, TILE + bytes] {
            bank.view(at, TILE).unwrap().write(&bad).unwrap();
        }
        let file = bench.given(&halves(weights));
        let own = bank.view(TILE, bytes).unwrap();
        let args = [
            Arg::Ptr(&file),
            Arg::View(&own),
            Arg::U32(2 * columns as u32),
            Arg::U32((columns / COLUMNS) as u32),
            Arg::U32(rows as u32),
        ];
        let grid = nano_chain_arrange_grid(rows, columns / COLUMNS).unwrap();
        self.lay.launch(&grid, &args, None).unwrap();
        bench.card.synchronize().unwrap();
        bank
    }

    /// The bytes of a launch, or none where it is refused. Nothing is stored before or behind them.
    fn made(
        &self,
        bench: &Bench,
        make: Make,
        whole: MatrixShare,
        bank: Bank<'_>,
        (input, lines): (&DeviceBuffer, Lines),
        tokens: usize,
    ) -> Option<Vec<u8>> {
        const ROOM: usize = 4096;
        let stored = make.stored();
        let size = tokens * whole.rows as usize * stored.bytes();
        let own = TileShare {
            whole,
            quarter: make == Make::Quarter,
        };
        let sizes = [bank.0.len(), input.len(), size];
        let launch = own.launch(tokens, bank.1, lines, sizes, stored)?;
        let out = bench.card.alloc(size + 2 * ROOM).unwrap();
        out.fill(0x5a).unwrap();
        let [on, given] = launch.views;
        let on = bank.0.view(on[0], on[1]).unwrap();
        let given = input.view(given[0], given[1]).unwrap();
        let to = out.view(ROOM, size).unwrap();
        let views = [&on, &given, &to].map(Arg::View);
        let args: Vec<Arg<'_>> = views
            .into_iter()
            .chain(launch.words.map(Arg::U32))
            .collect();
        self.makes[make as usize]
            .launch(&launch.grid, &args, None)
            .unwrap();
        let mut raw = vec![0; out.len()];
        out.read(&mut raw).unwrap();
        let beside = raw[..ROOM].iter().chain(&raw[ROOM + size..]);
        assert!(beside.copied().all(|b| b == 0x5a), "stores beside its sums");
        Some(raw[ROOM..ROOM + size].to_vec())
    }
}

/// The tiles of some rows and columns of a matrix of `columns` columns whose first tile lies at `at`, where the decode rows find them.
pub(super) fn part_of(
    at: usize,
    columns: usize,
    own_rows: Range<usize>,
    own: Range<usize>,
) -> Tiles {
    let (at, unit) = bf16_part(at as u64, columns, own_rows, own);
    Tiles {
        at: at as usize,
        unit,
    }
}

/// A matrix without its columns outside of `own`: no number stands there.
fn alone(weights: &[u16], columns: usize, own: &Range<usize>) -> Vec<u16> {
    let value = |(i, &weight)| {
        if own.contains(&(i % columns)) {
            weight
        } else {
            BAD[i % BAD.len()]
        }
    };
    weights.iter().enumerate().map(value).collect()
}

/// Rows at a stride of 64 values more than they have, bad ones between them.
pub(super) fn rows_given(
    bench: &Bench,
    input: &[u16],
    columns: usize,
    own: Range<usize>,
) -> (DeviceBuffer, Lines) {
    let stride = own.len() + 64;
    let given = bench.given(&halves(&placed(input, columns, own, stride, 3)));
    let at = 2 * BEFORE;
    (given, Lines { at, stride })
}

/// Every shape of the release, narrow ones among them: a product from the tiles has the bytes of the product from the file's order, its sums
/// and its activated rows, in every pass and from the shares of two and four ranks.
#[test]
#[ignore = "opens card 0"]
fn tiles_have_the_bits_of_the_file() {
    let bench = Bench::new();
    let tiler = Tiler::new(&bench);
    for shape in SHAPES {
        let (whole, [rows, columns]) = (matrix(shape), shape.map(|n| n as usize));
        let most = PASSES[PASSES.len() - 1];
        let [weights, input] = made([rows, columns], most);
        let file = bench.given(&halves(&weights));
        let tight = bench.given(&halves(&input));
        let bank = tiler.bank(&bench, &weights, columns);
        let (given, lines) = rows_given(&bench, &input, columns, 0..columns);
        for (make, kind) in [(Make::Sums, 1), (Make::Activated, 3)] {
            let want = bench.product(kind, whole, (&file, 0), &tight, most);
            let wide = rows * make.stored().bytes();
            let of = |whole, tiles, tokens| {
                let bank = (&bank, tiles);
                let found = tiler.made(&bench, make, whole, bank, (&given, lines), tokens);
                found.unwrap()
            };
            for tokens in PASSES {
                let tiles = part_of(TILE, columns, 0..rows, 0..columns);
                let case = format!("{shape:?} {make:?}, {tokens} rows");
                assert!(of(whole, tiles, tokens) == want[..tokens * wide], "{case}");
            }
            for ranks in [2, 4] {
                let own = rows / ranks;
                let share = MatrixShare {
                    rows: own as u32,
                    ..whole
                };
                for rank in 0..ranks {
                    let lines = rank * own..(rank + 1) * own;
                    let tiles = part_of(TILE, columns, lines, 0..columns);
                    let found = of(share, tiles, 130);
                    let part = wide / ranks;
                    for (token, found) in found.chunks(part).enumerate() {
                        let want = &want[token * wide + rank * part..][..part];
                        assert!(found == want, "{shape:?} rank {rank} of {ranks}");
                    }
                }
            }
        }
    }
}

/// How a card may hold a quarter of a matrix: the columns that it stores, and the quarter's own among them.
fn held(columns: usize, quarter: usize) -> [(Range<usize>, Range<usize>); 2] {
    let parts = part_columns(columns).unwrap();
    let part = &parts[quarter];
    let width = columns / QUARTERS;
    assert_eq!(part.own, quarter * width..(quarter + 1) * width);
    [
        (0..columns, part.own.clone()),
        (part.stored.clone(), part.own.clone()),
    ]
}

/// A quarter from tiles has the bits of a quarter from the file's order: among the tiles of a whole matrix, and in whole steps of 256 columns as a
/// group stores it. So a quarter of `wo` lies beside 128 columns of padding, and two of the four begin behind them.
#[test]
#[ignore = "opens card 0"]
fn a_quarter_reads_its_tiles_beside_the_padding() {
    let bench = Bench::new();
    let (tiler, group) = (Tiler::new(&bench), Group::new(&bench));
    let mut padded = [0; 2];
    for shape in DIVIDED {
        let [rows, columns] = shape.map(|n| n as usize);
        let [weights, input] = made([rows, columns], 2049);
        for quarter in 0..QUARTERS {
            let mut want = None;
            for (stored, own) in held(columns, quarter) {
                let bank = taken(&alone(&weights, columns, &own), columns, stored.clone());
                let bank = tiler.bank(&bench, &bank, stored.len());
                let (given, lines) = rows_given(&bench, &input, columns, own.clone());
                let want = want.get_or_insert_with(|| {
                    let file = bench.given(&halves(&taken(&weights, columns, own.clone())));
                    let tight = bench.given(&halves(&taken(&input, columns, own.clone())));
                    let on = Lines {
                        at: 0,
                        stride: own.len(),
                    };
                    let quarter = Quarter {
                        whole: matrix(shape),
                        cards: 4,
                        from: own.start as u32,
                    };
                    let sums = group.lifted(&bench, quarter, 2049, [(&file, on), (&tight, on)]);
                    bytes_of(&sums.unwrap())
                });
                let inside = own.start - stored.start..own.end - stored.start;
                padded[0] += usize::from(inside.start > 0 && stored.len() < columns);
                padded[1] += usize::from(inside.end < stored.len() && stored.len() < columns);
                let tiles = part_of(TILE, stored.len(), 0..rows, inside);
                for tokens in [1, 129, 2048, 2049] {
                    let bank = (&bank, tiles);
                    let make = Make::Quarter;
                    let whole = matrix(shape);
                    let found = tiler.made(&bench, make, whole, bank, (&given, lines), tokens);
                    assert!(
                        found.unwrap() == want[..4 * tokens * rows],
                        "{shape:?} quarter {quarter} of {stored:?}, {tokens} rows"
                    );
                }
            }
        }
    }
    assert_eq!(
        padded,
        [2, 2],
        "the quarters of `wo` behind and before their padding"
    );
}

/// Rows of one value and zeros give every weight back, so each column meets its own, whatever another program makes of it. The weights are
/// all codes of the domain.
#[test]
#[ignore = "opens card 0"]
fn every_weight_meets_its_column() {
    let bench = Bench::new();
    let tiler = Tiler::new(&bench);
    let limit = (WEIGHT_LIMIT.to_bits() >> 16) as u16;
    let codes: Vec<u16> = (0..limit).flat_map(|code| [code, 0x8000 | code]).collect();
    for (shape, quarter) in [
        ([128, 768], None),
        ([64, 3072], None),
        ([192, 1536], Some(1)),
        ([128, 4096], Some(3)),
    ] {
        let [rows, columns] = shape.map(|n| n as usize);
        let weights: Vec<u16> = codes.iter().cycle().take(rows * columns).copied().collect();
        assert!(weights.len() > codes.len());
        let width = quarter.map_or(columns, |_| columns / QUARTERS);
        let from = quarter.unwrap_or(0) * width;
        let bank = tiler.bank(&bench, &weights, columns);
        let mut ones = vec![0_u16; width * width];
        (0..width).for_each(|token| ones[token * width + token] = 0x3f80);
        let ones = bench.given(&halves(&ones));
        let lines = Lines {
            at: 0,
            stride: width,
        };
        let make = quarter.map_or(Make::Sums, |_| Make::Quarter);
        let by = if quarter.is_some() { DOWN } else { 1. };
        let tiles = part_of(TILE, columns, 0..rows, from..from + width);
        let bank = (&bank, tiles);
        let back = tiler.made(&bench, make, matrix(shape), bank, (&ones, lines), width);
        for (token, own) in floats(&back.unwrap()).chunks(rows).enumerate() {
            for (row, found) in own.iter().enumerate() {
                let want = value(weights[row * columns + from + token]);
                // in FP32 a lifted weight is exact, and so is the scale taken off in binary64
                let found = f64::from(*found) * f64::from(by);
                assert!(
                    found == f64::from(want),
                    "{shape:?}: {found:e} for {want:e}, row {row}, column {}",
                    from + token
                );
            }
        }
    }
}

/// Weights that no load lets through are read as they are too: a matrix row with one of them has the bytes that the file's order gives, and every
/// such code is in one. So have rows of a pass without numbers.
#[test]
#[ignore = "opens card 0"]
fn codes_outside_the_domain_have_the_same_bytes() {
    const SHAPE: [u32; 2] = [9216, 768];
    let bench = Bench::new();
    let tiler = Tiler::new(&bench);
    let limit = (WEIGHT_LIMIT.to_bits() >> 16) as u16;
    let codes: Vec<u16> = (limit..0x8000)
        .flat_map(|code| [code, 0x8000 | code])
        .collect();
    let [rows, columns] = SHAPE.map(|n| n as usize);
    let [weights, mut input] = made([rows, columns], 130);
    for (token, bad) in [(3, 0x7fc0), (64, 0x7f80), (129, 0xff80)] {
        input[token * columns + token * 5] = bad;
    }
    let given = bench.given(&halves(&input));
    let lines = Lines {
        at: 0,
        stride: columns,
    };
    let (mut spoilt, mut whole) = (0, 0);
    for codes in codes.chunks(rows) {
        let mut weights = weights.clone();
        for (row, code) in codes.iter().enumerate() {
            weights[row * columns + row * 7 % columns] = *code;
        }
        let file = bench.given(&halves(&weights));
        let bank = tiler.bank(&bench, &weights, columns);
        let want = bench.product(1, matrix(SHAPE), (&file, 0), &given, 130);
        for sum in floats(&want) {
            *if sum.is_finite() {
                &mut whole
            } else {
                &mut spoilt
            } += 1;
        }
        let bank = (&bank, part_of(TILE, columns, 0..rows, 0..columns));
        let make = Make::Sums;
        let found = tiler.made(&bench, make, matrix(SHAPE), bank, (&given, lines), 130);
        assert!(found.unwrap() == want);
    }
    println!(
        "{} codes: {whole} sums of numbers and {spoilt} without",
        codes.len()
    );
    assert!(whole > 0 && spoilt > 0);
}

/// The sum of a decode product by its definition: four chains of columns by turns of four, each in ascending order.
pub(super) fn defined(weights: &[u16], values: &[f32]) -> f32 {
    let mut chains = [0_f32; 4];
    for (column, (weight, x)) in weights.iter().zip(values).enumerate() {
        let own = &mut chains[column / 4 % 4];
        *own = value(*weight).mul_add(*x, *own);
    }
    let [a, b, c, d] = chains;
    (a + b) + (c + d)
}

/// The decode product over the tiles of a matrix part.
pub(super) struct Decoder(Arc<LoadedKernel>);

impl Decoder {
    pub(super) fn new(bench: &Bench) -> Self {
        let kernel = nano_chain_numbers(bench.target).unwrap();
        let loaded = bench
            .modules
            .load(&bench.card, &kernel.descriptor, &kernel.image);
        Self(loaded.unwrap())
    }

    /// The sums of `[rows, columns]` at their tiles for some decode rows of as many columns.
    pub(super) fn sums(
        &self,
        bench: &Bench,
        (bank, tiles): Bank<'_>,
        [rows, columns]: [usize; 2],
        values: &[f32],
    ) -> Vec<f32> {
        const FORM: RowForm = RowForm::Numbers;
        let zeros = |bytes: usize| bench.given(&vec![0; bytes]);
        let pass = values.len() / columns;
        // the rows of the pass in groups of eight, by tiles of the part's own columns
        let across = columns / COLUMNS;
        let step = across * FORM.tile();
        let mut laid = vec![0_u8; pass.div_ceil(GROUP) * step];
        for (row, values) in values.chunks(columns).enumerate() {
            for (column, x) in values.iter().enumerate() {
                let at = row / GROUP * step
                    + column / COLUMNS * FORM.tile()
                    + row % GROUP * FORM.cell()
                    + column % COLUMNS * 4;
                laid[at..at + 4].copy_from_slice(&x.to_le_bytes());
            }
        }
        let laid = bench.given(&laid);
        let out = zeros(4 * pass * rows);
        let jobs: Vec<u8> = (0..rows / 32)
            .flat_map(|job| {
                let product = Product {
                    weights: bank.address() + (tiles.at + job * 2 * tiles.unit) as u64,
                    unit: tiles.unit,
                    tiles: across,
                    codes: laid.address(),
                    scales: 0,
                    steps: Steps {
                        codes: step,
                        scales: 0,
                    },
                    pick: 0,
                    expert: 0,
                    row: None,
                    leaves: Leaves::Rows {
                        to: out.address() + (job * 32 * 4) as u64,
                        step: 4 * rows,
                    },
                };
                *Job::product(TileKind::Bf16, &product).counts(0).bytes()
            })
            .collect();
        let count = rows / 32;
        let list: Vec<u8> = (0..count as u32).flat_map(u32::to_le_bytes).collect();
        let (table, list) = (bench.given(&jobs), bench.given(&list));
        let [counters, lost, peers] = [256, 4, 64].map(zeros);
        let header = zeros(MOST_ROWS * (RUN + ROW));
        let mut args: Vec<Arg<'_>> = [&table, &list, &counters, &lost, &header, &peers, &peers]
            .map(Arg::Ptr)
            .into();
        // a group of one that hears nobody, all rows, the stamp of the pass and no jobs left out
        args.extend([0, 1, pass as u32, 0, 7, 0].map(Arg::U32));
        args.extend([0; CUTS].map(Arg::U32));
        self.0
            .launch(&nano_chain_grid(count).unwrap(), &args, None)
            .unwrap();
        bench.card.synchronize().unwrap();
        let [mut sums, mut word] = [out.len(), 4].map(|bytes| vec![0; bytes]);
        out.read(&mut sums).unwrap();
        lost.read(&mut word).unwrap();
        assert_eq!(word, [0; 4], "a lost pass");
        floats(&sums)
    }
}

/// The decode product and the prompt's quarter read one bank, in which nothing moves between them: the part of a whole matrix by the step
/// between its tiles, and a quarter beside its padding. Each has the sums of its own definition.
#[test]
#[ignore = "opens card 0"]
fn decode_rows_and_a_prompt_read_one_bank() {
    const PASS: usize = 11;
    let bench = Bench::new();
    let (tiler, group) = (Tiler::new(&bench), Group::new(&bench));
    let decoder = Decoder::new(&bench);
    let shape = DIVIDED[0];
    let [rows, columns] = shape.map(|n| n as usize);
    let [weights, input] = made([rows, columns], 129);
    let mut seed = 99;
    let values: Vec<f32> = (0..PASS * columns).map(|_| noise(&mut seed)).collect();
    for (stored, own) in (0..QUARTERS).flat_map(|quarter| held(columns, quarter)) {
        let case = format!("{own:?} of {stored:?}");
        let bank = taken(&alone(&weights, columns, &own), columns, stored.clone());
        let bank = tiler.bank(&bench, &bank, stored.len());
        let read = || {
            let mut raw = vec![0; bank.len()];
            bank.read(&mut raw).unwrap();
            raw
        };
        let before = read();
        let inside = own.start - stored.start..own.end - stored.start;
        let tiles = part_of(TILE, stored.len(), 0..rows, inside);

        let held = taken(&values, columns, own.clone());
        let decode = || decoder.sums(&bench, (&bank, tiles), [rows, own.len()], &held);
        let sums = decode();
        for (row, sums) in sums.chunks(rows).enumerate() {
            let values = &values[row * columns..][own.clone()];
            for (line, sum) in sums.iter().enumerate() {
                let want = defined(&weights[line * columns..][own.clone()], values);
                assert_eq!(
                    sum.to_bits(),
                    want.to_bits(),
                    "{case}: row {row}, line {line}"
                );
            }
        }

        let tight = bench.given(&halves(&taken(&input, columns, own.clone())));
        let on = Lines {
            at: 0,
            stride: own.len(),
        };
        let file = bench.given(&halves(&taken(&weights, columns, own.clone())));
        let quarter = Quarter {
            whole: matrix(shape),
            cards: 4,
            from: own.start as u32,
        };
        let want = group.lifted(&bench, quarter, 129, [(&file, on), (&tight, on)]);
        let want = bytes_of(&want.unwrap());
        let make = Make::Quarter;
        let found = tiler.made(
            &bench,
            make,
            matrix(shape),
            (&bank, tiles),
            (&tight, on),
            129,
        );
        assert!(found.unwrap() == want, "{case}");
        assert!(
            same(&decode(), &sums),
            "{case}: a decode row behind the prompt"
        );
        assert!(read() == before, "{case}: the bank moved");
    }
}

/// Columns of an instruction as a lane would have them that takes its bytes of a tile as they lie: columns 2 and 3 of every four in the second
/// eight.
const AS_THEY_LIE: [usize; 16] = [0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15];

/// Each fault moves sums: a wrong step between units, a neighbour's tile on either side, a start inside a tile, the two rows of a piece changed, and
/// rows that were never laid. Columns that change their eights on one side, the weights or the rows, are multiplied by others, which moves
/// most sums on every unit.
///
/// Columns that change them on both sides leave every product in its instruction. An `sm_86` adds eight at a time, and sums move. On an `sm_121a`
/// none of the sums here does. That is what this input shows, not a promise about others.
#[test]
#[ignore = "opens card 0"]
fn a_wrong_place_of_the_tiles_is_seen() {
    let bench = Bench::new();
    let tiler = Tiler::new(&bench);
    let shape = [3072, 1536];
    let [rows, columns] = shape.map(|n| n as usize);
    let [weights, input] = made([rows, columns], 130);
    // room behind the last tile, for the launches that go too far
    let long = [weights.clone(), weights[..64 * columns].to_vec()].concat();
    let bank = tiler.bank(&bench, &long, columns);
    let right = part_of(TILE, columns, 0..rows, 384..768);
    let turned: Vec<u16> = (0..long.len())
        .map(|i| long[((i / columns) ^ 8) * columns + i % columns])
        .collect();
    let turned = tiler.bank(&bench, &turned, columns);
    let plain = bench.given(&[vec![0; TILE], halves(&long)].concat());
    let (given, lines) = rows_given(&bench, &input, columns, 384..768);
    let of = |bank: &DeviceBuffer, tiles: Tiles, lines: Lines| {
        let make = Make::Quarter;
        let found = tiler.made(
            &bench,
            make,
            matrix(shape),
            (bank, tiles),
            (&given, lines),
            129,
        );
        words(&found.unwrap())
    };
    let want = of(&bank, right, lines);
    let Tiles { at, unit } = right;
    for (fault, bank, tiles, lines) in [
        (
            "a step too long",
            &bank,
            Tiles {
                at,
                unit: unit + TILE,
            },
            lines,
        ),
        (
            "a step too short",
            &bank,
            Tiles {
                at,
                unit: unit - TILE,
            },
            lines,
        ),
        (
            "the next tile",
            &bank,
            Tiles {
                at: at + TILE,
                unit,
            },
            lines,
        ),
        (
            "the tile before",
            &bank,
            Tiles {
                at: at - TILE,
                unit,
            },
            lines,
        ),
        (
            "the next unit",
            &bank,
            Tiles {
                at: at + unit,
                unit,
            },
            lines,
        ),
        (
            "a start inside a tile",
            &bank,
            Tiles { at: at + 16, unit },
            lines,
        ),
        ("rows changed in a piece", &turned, right, lines),
        ("rows that nobody laid", &plain, right, lines),
        (
            "another stride of the rows",
            &bank,
            right,
            Lines {
                stride: lines.stride - 8,
                ..lines
            },
        ),
    ] {
        let found = of(bank, tiles, lines);
        let other = found.iter().zip(&want).filter(|(a, b)| a != b).count();
        println!("{fault}: {other} of {} sums other", want.len());
        assert!(other > want.len() / 2, "{fault} is not seen");
    }
    let right = summed(&bench, &tiler, shape, [&weights, &input], 130);
    let lie = [&weights, &input].map(|values| moved(values));
    for (side, weights, input) in [
        ("weights", &lie[0], &input),
        ("rows", &weights, &lie[1]),
        ("weights and rows", &lie[0], &lie[1]),
    ] {
        let found = summed(&bench, &tiler, shape, [weights, input], 130);
        let other = found.iter().zip(&right).filter(|(a, b)| a != b).count();
        let all = right.len();
        println!("{side} as they lie in a tile: {other} of {all} sums other");
        match (side, bench.target) {
            ("weights and rows", Target::Sm86) => assert!(other > 0),
            ("weights and rows", Target::Sm121a) => assert_eq!(other, 0),
            // no card of another target has been measured
            ("weights and rows", _) => {}
            _ => assert!(other > all / 2, "{side} as they lie are not seen"),
        }
    }
}

/// Values with the columns of every instruction as they lie in a tile.
fn moved(values: &[u16]) -> Vec<u16> {
    let (sixteens, rest) = values.as_chunks::<16>();
    assert!(rest.is_empty());
    let places = |own: &[u16; 16]| AS_THEY_LIE.map(|i| own[i]);
    sixteens.iter().flat_map(places).collect()
}

/// The sums of a matrix from its tiles, which are those from the order of the file.
fn summed(
    bench: &Bench,
    tiler: &Tiler,
    shape: [u32; 2],
    [weights, input]: [&[u16]; 2],
    tokens: usize,
) -> Vec<u32> {
    let [rows, columns] = shape.map(|n| n as usize);
    let whole = matrix(shape);
    let [file, tight] = [weights, input].map(|values| bench.given(&halves(values)));
    let want = bench.product(1, whole, (&file, 0), &tight, tokens);
    let bank = tiler.bank(bench, weights, columns);
    let tiles = part_of(TILE, columns, 0..rows, 0..columns);
    let (given, lines) = rows_given(bench, input, columns, 0..columns);
    let found = tiler.made(
        bench,
        Make::Sums,
        whole,
        (&bank, tiles),
        (&given, lines),
        tokens,
    );
    assert!(found.unwrap() == want);
    words(&want)
}

/// How a unit makes a number shorter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Cut {
    ToZero,
    /// To the nearest, ties to even.
    ToEven,
    Down,
}

impl Cut {
    fn whole(self, number: f64) -> f64 {
        match self {
            Self::ToZero => number.trunc(),
            Self::ToEven => number.round_ties_even(),
            Self::Down => number.floor(),
        }
    }

    fn single(self, number: f64) -> f32 {
        let near = number as f32;
        match self {
            Self::ToZero if f64::from(near).abs() > number.abs() => {
                f32::from_bits(near.to_bits() - 1)
            }
            Self::Down if f64::from(near) > number => near.next_down(),
            _ => near,
        }
    }
}

/// How a unit adds the products of an instruction to its running sum. A step meets some products and the sum so far, cuts each of them at one place,
/// adds what is left and keeps an FP32 value. PTX promises none of it, and no program is read for it.
#[derive(Clone, Copy, Debug)]
struct Adds {
    /// Places of an instruction that a step takes at once.
    at_once: usize,
    /// Binary places that a step keeps below the first one of the largest magnitude that it meets.
    below: i32,
    /// Whether the exponents of the two factors alone say where a product begins. With two long mantissas it begins one place higher.
    by_factors: bool,
    /// How a product and the sum so far are cut.
    term: Cut,
    /// How the sum of a step becomes an FP32 value.
    sum: Cut,
    /// Whether a step adds its products alone, and the sum so far to their FP32 sum.
    apart: bool,
}

/// Found on an `sm_86` with factors of one alone, so what it makes of two long mantissas is open. It loses less than the decision's assumption, which
/// cuts all nine values of a step at the last FP32 place.
const ON_SM86: Adds = Adds {
    at_once: 8,
    below: 24,
    by_factors: false,
    term: Cut::ToZero,
    sum: Cut::ToZero,
    apart: false,
};

/// The one of 540 forms that had every sum of an `sm_121a`. [`an_sm_121a_adds_sixteen_products_in_one_step`] asks it again and keeps those next to it
/// as controls. It loses less than the decision's assumption too.
const ON_SM121A: Adds = Adds {
    at_once: 16,
    below: 25,
    by_factors: true,
    ..ON_SM86
};

/// The form of a card's unit, where one has been measured.
const fn adds(target: Target) -> Option<Adds> {
    match target {
        Target::Sm86 => Some(ON_SM86),
        Target::Sm121a => Some(ON_SM121A),
        Target::Sm89 => None,
    }
}

/// A product at its column.
#[derive(Clone, Copy, Debug)]
struct Term {
    at: usize,
    value: f64,
    /// The exponents of its factors together.
    lead: i32,
}

impl Term {
    fn new(at: usize, [weight, x]: [f32; 2]) -> Self {
        let [weight, x] = [weight, x].map(f64::from);
        Self {
            at,
            value: weight * x,
            lead: lead(weight) + lead(x),
        }
    }
}

/// The exponent of a number that is not zero. A zero lies below every number.
fn lead(number: f64) -> i32 {
    if number == 0. {
        return -1023;
    }
    (number.to_bits() >> 52 & 0x7ff) as i32 - 1023
}

/// Weights at some columns under rows of ones, in the order of the columns.
fn under_ones<const N: usize>(columns: [usize; N], weights: [f64; N]) -> [Term; N] {
    let mut own: [Term; N] =
        std::array::from_fn(|i| Term::new(columns[i], [weights[i] as f32, 1.]));
    own.sort_by_key(|term| term.at);
    own
}

/// The sum of a matrix row by a unit that adds like this. Parts begin at zero and are added in order. `terms` are the products that are not zero, in the
/// order of their columns.
fn modelled(adds: Adds, terms: &[Term], part: usize) -> f32 {
    let mut total = 0f32;
    for own in terms.chunk_by(|a, b| a.at / part == b.at / part) {
        let mut sum = 0f64;
        for step in own.chunk_by(|a, b| a.at / adds.at_once == b.at / adds.at_once) {
            let begins = |term: &Term| {
                if adds.by_factors {
                    term.lead
                } else {
                    lead(term.value)
                }
            };
            let most = step.iter().map(begins).max().unwrap();
            let most = if adds.apart {
                most
            } else {
                most.max(lead(sum))
            };
            let last = 2f64.powi(most - adds.below);
            let cut = |number: f64| adds.term.whole(number / last) * last;
            let left: f64 = step.iter().map(|term| cut(term.value)).sum();
            sum = f64::from(if adds.apart {
                (sum + f64::from(adds.sum.single(left))) as f32
            } else {
                adds.sum.single(left + cut(sum))
            });
        }
        total += sum as f32;
    }
    total
}

/// A one, a minus one and a small value at every three places of an instruction.
fn triples() -> Vec<[usize; 3]> {
    let places = (0..4096).map(|i| [i / 256, i / 16 % 16, i % 16]);
    places
        .filter(|[one, minus, small]| one != minus && one != small && minus != small)
        .collect()
}

/// Where a column of the file comes to lie when its instruction has the order of a tile.
fn lies_at(column: usize) -> usize {
    column / 16 * 16
        + AS_THEY_LIE
            .iter()
            .position(|own| *own == column % 16)
            .unwrap()
}

/// The model says how many of the 3,360 keep a small value, and how many change with the order of a tile. Eight at once keep it where both ones
/// are in the first eight and it is in the second: `8 * 7 * 8`. Sixteen at once never keep it.
#[test]
fn the_steps_of_an_instruction_say_what_a_small_product_leaves() {
    let all = triples();
    assert_eq!(all.len(), 16 * 15 * 14);
    let small = 2f64.powi(-30);
    let counts = [ON_SM86, ON_SM121A].map(|adds| {
        let sum = |places: [usize; 3]| {
            f64::from(modelled(adds, &under_ones(places, [1., -1., small]), 128))
        };
        let (mut kept, mut other) = (0, 0);
        for &places in &all {
            let [file, lie] = [sum(places), sum(places.map(lies_at))];
            assert!([0., small].contains(&file));
            kept += usize::from(file == small);
            other += usize::from(file != lie);
            let first = |place: usize| place < 8;
            let by_hand =
                adds.at_once == 8 && first(places[0]) && first(places[1]) && !first(places[2]);
            assert_eq!(file == small, by_hand, "{places:?}");
        }
        [kept, other]
    });
    assert_eq!(counts, [[8 * 7 * 8, 800], [0, 0]]);
}

/// Small values beside a one and a minus one, and what an `sm_121a` leaves of them, in units of `2^-25`. The third number is what a unit would leave
/// that cuts to the nearest. Both forms leave another value than the small one equally often in the sizes of
/// [`a_small_product_of_any_size_tells_the_order_of_an_instruction`], so a count of those cannot tell them apart.
const LEFT: [(f64, [f64; 2]); 7] = [
    (255. / 16., [15., 16.]),
    (255. / 32., [7., 8.]),
    (1.75, [1., 2.]),
    (1.5, [1., 2.]),
    (1.25, [1., 1.]),
    (0.75, [0., 1.]),
    (0.5, [0., 0.]),
];

/// The two ways to cut differ where [`LEFT`] says, by hand, for both signs.
#[test]
fn a_cut_to_zero_and_one_to_the_nearest_leave_other_values() {
    let unit = 2f64.powi(-25);
    let near = Adds {
        term: Cut::ToEven,
        ..ON_SM121A
    };
    for (small, left) in LEFT {
        for sign in [1., -1.] {
            let own = under_ones([3, 12, 6], [1., -1., sign * small * unit]);
            let found = [ON_SM121A, near].map(|adds| f64::from(modelled(adds, &own, 128)) / unit);
            assert_eq!(found, left.map(|left| sign * left), "{small}");
        }
    }
}

/// A one, a minus one and `2^-30` at every three places of an instruction, 3,360 rows of weights under rows of ones. The small product is lost
/// where a one is added with it, and is the sum where the ones are gone before it comes. So a sum tells an order.
///
/// An `sm_86` tells the places of the file from those of a tile, and every sum is that of a unit that adds eight places at once. On an `sm_121a`
/// all 3,360 sums are zero, so no order of these three inside an instruction is told from another. The order of two instructions is told on
/// both: the ones in the first and the small value in the second, then the other way round.
#[test]
#[ignore = "opens card 0"]
fn a_small_product_tells_the_order_of_an_instruction() {
    const SMALL: f32 = f32::from_bits(0x3080_0000);
    const SHAPE: [u32; 2] = [4096, 3072];
    const TOKENS: usize = 130;
    let bench = Bench::new();
    let tiler = Tiler::new(&bench);
    let [rows, columns] = SHAPE.map(|n| n as usize);
    let triples = triples();
    assert_eq!(triples.len(), 3360);
    // the ones in both eights of an instruction, and the small value in the next one or in the one before
    let after = (0..8).map(|i| [i, i + 8, i + 16]);
    let before = (0..8).map(|i| [i + 16, i + 24, i]);
    let mut weights = vec![0_u16; rows * columns];
    let all = triples.iter().copied().chain(after).chain(before);
    for (row, places) in all.enumerate() {
        for (place, value) in places.into_iter().zip([1., -1., SMALL]) {
            weights[row * columns + place] = f32_to_bf16_bits(value);
        }
    }
    let input = vec![f32_to_bf16_bits(1.); TOKENS * columns];
    // rows of ones are the same in every order, so the weights alone change theirs
    let [file, lie] = [weights.clone(), moved(&weights)].map(|weights| {
        let mut sums = summed(&bench, &tiler, SHAPE, [&weights, &input], TOKENS);
        assert!(sums.chunks(rows).all(|own| *own == sums[..rows]));
        sums.truncate(3376);
        sums
    });
    let small = SMALL.to_bits();
    assert!(file.iter().chain(&lie).all(|sum| [0, small].contains(sum)));
    assert_eq!(file[3360..3368], [small; 8]);
    assert_eq!(file[3368..], [0; 8]);
    let [file, lie] = [&file[..3360], &lie[..3360]];
    let other = file.iter().zip(lie).filter(|(a, b)| a != b).count();
    let kept = file.iter().filter(|sum| **sum == small).count();
    println!("{kept} of 3360 keep the small value, {other} other as they lie in a tile");
    // what cards of both targets have shown, whatever the model says
    match bench.target {
        Target::Sm86 => assert!(other > 0),
        Target::Sm121a => assert_eq!([kept, other], [0, 0]),
        // no card of another target has been measured
        Target::Sm89 => {}
    }
    if let Some(adds) = adds(bench.target) {
        let [part, _] = cut_of(columns);
        let sum = |places: [usize; 3]| {
            let own = under_ones(places, [1., -1., f64::from(SMALL)]);
            modelled(adds, &own, part).to_bits()
        };
        let want: Vec<u32> = triples.iter().map(|own| sum(*own)).collect();
        let want_lie: Vec<u32> = triples.iter().map(|own| sum(own.map(lies_at))).collect();
        assert!(file == want && lie == want_lie, "{adds:?}");
        let of = want.iter().zip(&want_lie).filter(|(a, b)| a != b).count();
        assert_eq!(
            [kept, other],
            [want.iter().filter(|sum| **sum == small).count(), of]
        );
    }
}

/// The same three with small values of other sizes and both signs, in other instructions: the first and the last of a part, the first of the next
/// part and the last of the row. Every sum is that of the model, in the order of the file and in that of a tile. Sizes that the last place
/// of a one still holds are kept in every order, and the model says where that ends. The bits of all sums are printed with their counts.
///
/// An `sm_121a` was first asked for steps of sixteen places that end where those of an `sm_86` do. 645,120 of its sums are others, and stay so.
#[test]
#[ignore = "opens card 0"]
fn a_small_product_of_any_size_tells_the_order_of_an_instruction() {
    const SHAPE: [u32; 2] = [3392, 3072];
    let bench = Bench::new();
    let tiler = Tiler::new(&bench);
    let [rows, columns] = SHAPE.map(|n| n as usize);
    let [part, _] = cut_of(columns);
    let triples = triples();
    // powers of two, then values of more bits around the last place of a one
    let powers = [1, 8, 16, 21, 22, 23, 24, 25, 26, 27, 30, 36, 40, 60].map(|size| (1., size));
    let more = [1.5, 1.75, 1.25, 255. / 128.];
    let more = more.map(|bits| [22, 23, 24, 25].map(|size| (bits, size)));
    let sizes: Vec<(f64, i32)> = powers
        .into_iter()
        .chain(more.into_iter().flatten())
        .collect();
    let input = vec![f32_to_bf16_bits(1.); columns];
    let mut wrong = Vec::new();
    let first = Adds {
        below: ON_SM86.below,
        ..ON_SM121A
    };
    let mut not_first = 0;
    for from in [0, part - 16, part, columns - 16] {
        println!("columns {from} to {}, kept and told apart:", from + 15);
        for (bits, size) in sizes
            .iter()
            .flat_map(|&(bits, size)| [(bits, size), (-bits, size)])
        {
            let values = [1., -1., bits * 2f64.powi(-size)];
            let mut weights = vec![0_u16; rows * columns];
            for (row, places) in triples.iter().enumerate() {
                for (place, value) in places.iter().zip(values) {
                    weights[row * columns + from + place] = f32_to_bf16_bits(value as f32);
                }
            }
            let [file, lie] = [weights.clone(), moved(&weights)].map(|weights| {
                let mut sums = summed(&bench, &tiler, SHAPE, [&weights, &input], 1);
                sums.truncate(triples.len());
                sums
            });
            let small = (values[2] as f32).to_bits();
            let kept = file.iter().filter(|sum| **sum == small).count();
            let other = file.iter().zip(&lie).filter(|(a, b)| a != b).count();
            let [by_file, by_tile] = [&file, &lie].map(|sums| counted(sums));
            println!("{bits} * 2^-{size}: {kept} {other}, file [{by_file}], tile [{by_tile}]");
            let Some(adds) = adds(bench.target) else {
                continue;
            };
            for (row, places) in triples.iter().enumerate() {
                for (found, places) in [(file[row], *places), (lie[row], places.map(lies_at))] {
                    let own = under_ones(places.map(|place| from + place), values);
                    let want = modelled(adds, &own, part);
                    not_first += usize::from(modelled(first, &own, part).to_bits() != found);
                    if f32::from_bits(found) != want {
                        let found = f32::from_bits(found);
                        wrong.push(format!("{own:?}: {found:e} for {want:e}"));
                    }
                }
            }
        }
    }
    println!("{not_first} sums are not of {first:?}");
    if bench.target == Target::Sm121a {
        assert_eq!(not_first, 645_120);
    }
    let some = &wrong[..wrong.len().min(8)];
    assert!(
        wrong.is_empty(),
        "{} sums are not of the model: {some:#?}",
        wrong.len()
    );
}

/// The words among some sums, each with its number.
fn counted(sums: &[u32]) -> String {
    let mut counts = BTreeMap::<u32, usize>::new();
    for sum in sums {
        *counts.entry(*sum).or_default() += 1;
    }
    let said = counts
        .iter()
        .map(|(word, count)| format!("{count} x {word:08x}"));
    said.collect::<Vec<_>>().join(", ")
}

/// A number below `below`, from the high bits of the seed: the low ones repeat after few draws.
fn drawn(seed: &mut u32, below: usize) -> usize {
    *seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
    ((u64::from(*seed) * below as u64) >> 32) as usize
}

/// The sixteen places of an instruction that begins at a column, in some order.
fn mixed(seed: &mut u32, from: usize) -> [usize; 16] {
    let mut places: [usize; 16] = std::array::from_fn(|i| from + i);
    for i in (1..16).rev() {
        places.swap(i, drawn(seed, i + 1));
    }
    places
}

/// A BF16 value of either sign with an exponent from `least` to `most`.
fn of_exponents(seed: &mut u32, [least, most]: [i32; 2]) -> f32 {
    let size = 1. + drawn(seed, 128) as f32 / 128.;
    let by = least + drawn(seed, (most - least + 1) as usize) as i32;
    [size, -size][drawn(seed, 2)] * 2f32.powi(by)
}

/// Weights at their columns, the others zero.
type Sparse = Vec<(usize, f32)>;

/// How many sums of some rows of weights under rows of values are not those of each form, in the order of the file and in that of a tile together.
fn others<const N: usize>(
    (bench, tiler): (&Bench, &Tiler),
    columns: usize,
    (rows, inputs): (&[Sparse], &[Vec<f32>]),
    forms: &[Adds; N],
) -> [usize; N] {
    const ROWS: usize = 3392;
    let [.., part] = nano_bf16_words(matrix([64, columns as u32]), 1).unwrap();
    let input: Vec<u16> = inputs
        .iter()
        .flatten()
        .map(|x| f32_to_bf16_bits(*x))
        .collect();
    assert!(
        inputs
            .iter()
            .flatten()
            .zip(&input)
            .all(|(x, half)| value(*half) == *x)
    );
    let mut wrong = [0; N];
    for rows in rows.chunks(ROWS) {
        let count = rows.len().next_multiple_of(64);
        let mut weights = vec![0_u16; count * columns];
        for (row, own) in rows.iter().enumerate() {
            for &(at, weight) in own {
                let half = f32_to_bf16_bits(weight);
                assert!(value(half) == weight);
                weights[row * columns + at] = half;
            }
        }
        let shape = [count as u32, columns as u32];
        for lie in [false, true] {
            let given = [&weights, &input].map(|own| if lie { moved(own) } else { own.clone() });
            let found = summed(bench, tiler, shape, [&given[0], &given[1]], inputs.len());
            let told = |row: usize| {
                let mut wrong = [0; N];
                for (x, found) in inputs.iter().zip(found.chunks(count)) {
                    let own = rows[row]
                        .iter()
                        .filter(|(at, weight)| weight * x[*at] != 0.);
                    let mut own: Vec<Term> = own
                        .map(|&(at, weight)| {
                            Term::new(if lie { lies_at(at) } else { at }, [weight, x[at]])
                        })
                        .collect();
                    own.sort_by_key(|term| term.at);
                    for (wrong, adds) in wrong.iter_mut().zip(forms) {
                        let want = modelled(*adds, &own, part as usize);
                        *wrong += usize::from(want.to_bits() != found[row]);
                    }
                }
                wrong
            };
            let workers = std::thread::available_parallelism().unwrap().get();
            std::thread::scope(|scope| {
                let told = &told;
                let own = |worker| (worker..rows.len()).step_by(workers);
                let all: Vec<_> = (0..workers)
                    .map(|worker| scope.spawn(move || own(worker).map(told).collect::<Vec<_>>()))
                    .collect();
                for more in all.into_iter().flat_map(|own| own.join().unwrap()) {
                    wrong = std::array::from_fn(|i| wrong[i] + more[i]);
                }
            });
        }
    }
    wrong
}

/// Every sum of an `sm_121a` follows from its products by [`ON_SM121A`]: a step takes the sixteen products and the running sum, cuts each to zero at
/// `2^-25` of the largest and keeps the FP32 value next to their sum towards zero. Where a product begins is read from the exponents of its
/// factors. Each of nine forms that differ in one of these is wrong for some of the same sums.
///
/// The sums: ones of `2^-8` and `2^7` that cancel and a small value beside them; one instruction whose sum does not cancel; two
/// instructions, in one part and around a part's end; and rows without a zero, five widths by narrow and by wide exponents.
///
/// A card of another target prints the same counts about its own form, and nothing is asked of it.
#[test]
#[ignore = "opens card 0"]
fn an_sm_121a_adds_sixteen_products_in_one_step() {
    const SUMS: usize = 3072;
    let bench = Bench::new();
    let tiler = Tiler::new(&bench);
    let on = (&bench, &tiler);
    let it = adds(bench.target).unwrap_or(ON_SM121A);
    let forms = [
        ("the form", it),
        (
            "half the step",
            Adds {
                at_once: it.at_once / 2,
                ..it
            },
        ),
        (
            "twice the step",
            Adds {
                at_once: it.at_once * 2,
                ..it
            },
        ),
        (
            "one place less",
            Adds {
                below: it.below - 1,
                ..it
            },
        ),
        (
            "one place more",
            Adds {
                below: it.below + 1,
                ..it
            },
        ),
        (
            "the other begin of a product",
            Adds {
                by_factors: !it.by_factors,
                ..it
            },
        ),
        (
            "cut to the nearest",
            Adds {
                term: Cut::ToEven,
                ..it
            },
        ),
        (
            "cut down",
            Adds {
                term: Cut::Down,
                ..it
            },
        ),
        (
            "a sum to the nearest",
            Adds {
                sum: Cut::ToEven,
                ..it
            },
        ),
        ("the sum so far apart", Adds { apart: true, ..it }),
    ];
    for (name, adds) in &forms {
        println!("{name}: {adds:?}");
    }
    let names = forms.map(|own| own.0);
    let forms = forms.map(|own| own.1);
    let mut counts = Vec::new();
    let mut count = |case: String, sums: usize, wrong: [usize; 10]| {
        println!("{case}: of {sums} sums others {wrong:?}");
        counts.push((case, wrong));
    };
    let ones = [vec![1.; SUMS]];
    let two = |by: i32| 2f32.powi(by);

    // what the two ways to cut leave of a small value, by its bits
    let cases: Vec<(f64, [f64; 2])> = LEFT
        .into_iter()
        .flat_map(|(small, left)| [(small, left), (-small, left.map(|left| -left))])
        .collect();
    let mut weights = vec![0_u16; 64 * SUMS];
    for (own, (small, _)) in weights.chunks_mut(SUMS).zip(&cases) {
        for (at, weight) in [(19, 1.), (28, -1.), (22, *small as f32 * two(-25))] {
            own[at] = f32_to_bf16_bits(weight);
        }
    }
    let input = vec![f32_to_bf16_bits(1.); SUMS];
    let found = summed(&bench, &tiler, [64, SUMS as u32], [&weights, &input], 1);
    for ((small, [zero, near]), found) in cases.iter().zip(found) {
        let found = f64::from(f32::from_bits(found)) * 2f64.powi(25);
        println!("{small} units beside two ones: {found}, to zero {zero}, to the nearest {near}");
        if bench.target == Target::Sm121a {
            assert_eq!(found, *zero, "{small}");
        }
    }

    // ones that cancel, at every three places
    let triples = triples();
    for (by, x) in [(-8, 1.), (7, 16.)] {
        for one in [1., 255. / 128.] {
            let mut wrong = [0; 10];
            let mut sums = 0;
            for size in [1., 1.25, 1.5, 1.75, 255. / 128.] {
                for small in (22..=27).flat_map(|e| [size * two(-e), -size * two(-e)]) {
                    let values = [one, -one, small].map(|own| own * two(by) / x);
                    let rows: Vec<Sparse> = triples
                        .iter()
                        .map(|own| own.map(|at| 16 + at).into_iter().zip(values).collect())
                        .collect();
                    let more = others(on, SUMS, (&rows, &[vec![x; SUMS]]), &forms);
                    wrong = std::array::from_fn(|i| wrong[i] + more[i]);
                    sums += 2 * rows.len();
                }
            }
            count(format!("ones of {one} * 2^{by} that cancel"), sums, wrong);
        }
    }

    // one instruction whose sum stays
    let mut seed = 77_003;
    let seed = &mut seed;
    let mut rows: Vec<Sparse> = Vec::new();
    for large in [&[1.][..], &[-1.], &[2., -1.], &[-2., 1.], &[255. / 128.]] {
        for number in 1..=14 {
            for _ in 0..600 {
                let from = 16 * drawn(seed, SUMS / 16);
                let equal = drawn(seed, 2) == 0;
                let first = of_exponents(seed, [-27, -8]);
                let small: Vec<f32> = (0..number)
                    .map(|_| {
                        if equal {
                            first
                        } else {
                            of_exponents(seed, [-30, -8])
                        }
                    })
                    .collect();
                let values = large.iter().copied().chain(small);
                rows.push(mixed(seed, from).into_iter().zip(values).collect());
            }
        }
    }
    let wrong = others(on, SUMS, (&rows, &ones), &forms);
    count("a sum that stays".into(), 2 * rows.len(), wrong);

    // what one instruction leaves and the next one cuts of it
    for (case, from) in [("in a part", 32), ("around a part's end", 112)] {
        let mut rows: Vec<Sparse> = Vec::new();
        for _ in 0..40_000 {
            let large = [0., 1., -1., 1.5, 32., -255. / 128.][drawn(seed, 6)];
            let next = match drawn(seed, 6) {
                0 => vec![-large],
                1 => vec![large],
                2 => vec![1., -1.],
                3 => vec![32., -32.],
                4 => vec![-2. * large],
                _ => vec![],
            };
            let mut row = Sparse::new();
            for (from, large) in [(from, vec![large]), (from + 16, next)] {
                let small: Vec<f32> = (0..drawn(seed, 6))
                    .map(|_| of_exponents(seed, [-30, -6]))
                    .collect();
                row.extend(
                    mixed(seed, from)
                        .into_iter()
                        .zip(large.into_iter().chain(small)),
                );
            }
            rows.push(row);
        }
        let wrong = others(on, SUMS, (&rows, &ones), &forms);
        count(format!("two instructions {case}"), 2 * rows.len(), wrong);
    }

    // rows without a zero
    for columns in [768, 1536, 3072, 4096, 12_288] {
        for (case, weights, values) in [
            ("narrow", [-2, 2], [-2, 2]),
            ("middle", [-12, 5], [-6, 6]),
            ("wide", [-30, 5], [-20, 20]),
        ] {
            let rows: Vec<Sparse> = (0..64)
                .map(|_| {
                    let own = (0..columns).map(|at| (at, of_exponents(seed, weights)));
                    own.collect()
                })
                .collect();
            let inputs: Vec<Vec<f32>> = (0..32)
                .map(|_| (0..columns).map(|_| of_exponents(seed, values)).collect())
                .collect();
            // products of both signs in every sum
            for (own, x) in rows
                .iter()
                .flat_map(|own| inputs.iter().map(move |x| (own, x)))
            {
                let below = own.iter().filter(|(at, weight)| weight * x[*at] < 0.);
                let below = below.count();
                assert!(
                    (columns / 3..columns * 2 / 3).contains(&below),
                    "{below} of {columns}"
                );
            }
            let wrong = others(on, columns, (&rows, &inputs), &forms);
            count(format!("{columns} {case}"), 2 * 64 * 32, wrong);
        }
    }

    if bench.target == Target::Sm121a {
        for (case, wrong) in &counts {
            assert_eq!(wrong[0], 0, "{case}");
        }
        for (i, name) in names.iter().enumerate().skip(1) {
            assert!(counts.iter().any(|own| own.1[i] > 0), "{name} is not told");
        }
    }
}

/// Every BF16 matrix of the original release that a prompt multiplies, laid as a load lays it: its sums, its activated rows and its quarters have
/// the bytes of the file's order.
#[test]
#[ignore = "opens card 0 and reads the BF16 matrices of NemoChonk Nano's original release, 9 GB"]
fn the_release_has_the_same_bits_from_its_tiles() {
    const PASS: usize = 129;
    let bench = Bench::new();
    let (tiler, group) = (Tiler::new(&bench), Group::new(&bench));
    let (mut seen, mut quarters) = (0, 0);
    // the projections of the sparse attention keep their own product, so those of the heads have five shapes
    let heads = ["wq", "wk", "wv", "wo_gate", "wo"].map(|name| format!(".attention.{name}.weight"));
    let pairs = [
        ".ffn.ffn.w1.weight",
        ".ffn.ffn.w2.weight",
        ".shared_experts.w1.weight",
        ".shared_experts.w2.weight",
        ".routed_expert_down_proj.weight",
        ".routed_expert_up_proj.weight",
    ];
    let heads = heads
        .iter()
        .flat_map(|end| SHAPES[..5].iter().map(move |&shape| (end.as_str(), shape)));
    let pairs = pairs
        .into_iter()
        .flat_map(|end| SHAPES.iter().map(move |&shape| (end, shape)));
    let ends: Vec<_> = heads.chain(pairs).collect();
    of_the_release(&ends, |which, name, weights| {
        let shape = ends[which].1;
        let (whole, [rows, columns]) = (matrix(shape), shape.map(|n| n as usize));
        let mut seed = which as u32 + 40 * seen;
        let input: Vec<u16> = (0..PASS)
            .flat_map(|token| row_of(token, columns, &mut seed))
            .map(f32_to_bf16_bits)
            .collect();
        let (file, given) = (bench.given(&halves(weights)), bench.given(&halves(&input)));
        let bank = tiler.bank(&bench, weights, columns);
        let lines = Lines {
            at: 0,
            stride: columns,
        };
        let all = part_of(TILE, columns, 0..rows, 0..columns);
        for (make, kind) in [(Make::Sums, 1), (Make::Activated, 3)] {
            let want = bench.product(kind, whole, (&file, 0), &given, PASS);
            let found = tiler.made(&bench, make, whole, (&bank, all), (&given, lines), PASS);
            assert!(found.unwrap() == want, "{name}: {make:?}");
        }
        if DIVIDED.contains(&shape) {
            let width = columns / QUARTERS;
            for from in (0..columns).step_by(width) {
                // one card that holds all columns has the quarter at its place among them
                let quarter = Quarter {
                    whole,
                    cards: 4,
                    from: from as u32,
                };
                let own = taken(weights, columns, from..from + width);
                let own = bench.given(&halves(&own));
                let on = Lines {
                    at: 0,
                    stride: width,
                };
                let rows_on = Lines {
                    at: 2 * from,
                    stride: columns,
                };
                let want = group.lifted(&bench, quarter, PASS, [(&own, on), (&given, rows_on)]);
                let want = bytes_of(&want.unwrap());
                let tiles = part_of(TILE, columns, 0..rows, from..from + width);
                let make = Make::Quarter;
                let found =
                    tiler.made(&bench, make, whole, (&bank, tiles), (&given, rows_on), PASS);
                assert!(found.unwrap() == want, "{name} from {from}");
                quarters += 1;
            }
        }
        seen += 1;
    });
    println!("{seen} matrices and {quarters} quarters of the release, the same bytes");
    assert_eq!(seen, 280);
    assert_eq!(quarters, 4 * (32 + 28 + 4));
}

/// **Diagnostic**: every product from the file's order and from the tiles, in turning order under the power limit. Narrow ones,
/// the quarters of four cards beside their padding and the shares of one card among them.
#[test]
#[ignore = "opens card 0 for two minutes and reads its clock and power"]
fn the_time_of_the_tiles_in_turn() {
    const ROUNDS: usize = 12;
    let bench = Bench::new();
    let (tiler, group) = (Tiler::new(&bench), Group::new(&bench));
    let recorder = Recorder::new();
    let mut seed = 7;
    let whole = [
        [768, 3072],
        [3072, 768],
        [1024, 3072],
        [3072, 1536],
        [3072, 3072],
        [4096, 3072],
        [3072, 4096],
        [12_288, 3072],
        [3072, 12_288],
    ];
    let lines = whole.map(|shape| (shape, false)).into_iter();
    for (shape, quarter) in lines.chain(DIVIDED.map(|shape| (shape, true))) {
        let [rows, columns] = shape.map(|n| n as usize);
        // the second quarter of a card in four, as the group stores it
        let (stored, own) = if quarter {
            held(columns, 1)[1].clone()
        } else {
            (0..columns, 0..columns)
        };
        let mut random = |count: usize, size: f32| -> Vec<u16> {
            let values = (0..count).map(|_| f32_to_bf16_bits(size * noise(&mut seed)));
            values.collect()
        };
        let weights = random(rows * stored.len(), 0.02);
        let inside = own.start - stored.start..own.end - stored.start;
        let file = bench.given(&halves(&taken(&weights, stored.len(), inside.clone())));
        let bank = tiler.bank(&bench, &weights, stored.len());
        let tiles = part_of(TILE, stored.len(), 0..rows, inside);
        for tokens in [512, 2048, 4096] {
            let input = bench.given(&halves(&random(tokens * own.len(), 1.)));
            let bytes = 4 * tokens * rows;
            let out = bench.card.alloc(bytes).unwrap();
            let on = Lines {
                at: 0,
                stride: own.len(),
            };
            let share = TileShare {
                whole: matrix(shape),
                quarter,
            };
            let sizes = [bank.len(), input.len(), bytes];
            let launch = share
                .launch(tokens, tiles, on, sizes, Stored::Sums)
                .unwrap();
            let [view, _] = launch.views;
            let view = bank.view(view[0], view[1]).unwrap();
            let args = [Arg::View(&view), Arg::Ptr(&input), Arg::Ptr(&out)];
            let args: Vec<Arg<'_>> = args.into_iter().chain(launch.words.map(Arg::U32)).collect();
            let (control, words) = if quarter {
                let own = Quarter {
                    whole: matrix(shape),
                    cards: 4,
                    from: own.start as u32,
                };
                let sizes = [file.len(), input.len(), bytes];
                let launch = own.launch(tokens, [on; 2], sizes).unwrap();
                (&group.quarter, launch.words.to_vec())
            } else {
                let words = nano_bf16_words(matrix(shape), tokens as u32).unwrap();
                (&bench.products[1], words.to_vec())
            };
            let of_file = [Arg::Ptr(&file), Arg::Ptr(&input), Arg::Ptr(&out)];
            let of_file: Vec<Arg<'_>> = of_file
                .into_iter()
                .chain(words.into_iter().map(Arg::U32))
                .collect();
            let work = (rows * own.len() * tokens) as f64;
            let grid = launch.grid;
            let mut forms: Vec<Form<'_>> = vec![(
                "file".to_owned(),
                work,
                Box::new(|| control.launch(&grid, &of_file, None).unwrap()),
            )];
            let kernel = &tiler.makes[if quarter { Make::Quarter } else { Make::Sums } as usize];
            let launch = || kernel.launch(&grid, &args, None).unwrap();
            forms.push(("tiles".to_owned(), work, Box::new(launch)));
            let cut = if quarter { "a quarter of " } else { "" };
            let line = format!("{cut}{shape:?} {tokens} tokens");
            in_turn(&bench, &recorder, &line, &forms, ROUNDS);
        }
    }
}
