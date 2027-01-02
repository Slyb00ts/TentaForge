// =============================================================================
// File: whole.rs
// Description: Divided BF16 sums of Nano on cards that hold whole matrices: the row owner makes the four quarters itself. Bits, faults, time, memory.
// Example: cargo test --release -p tenta-backend-nvidia --features nvidia columns::whole -- --ignored --nocapture --test-threads 1
// =============================================================================

//! **A trial, not a plan.** Four cards make the sums of `wo` and `w2` in three ways:
//!
//! - **Divided**: each card holds its columns, makes its quarter for every row, and the owner of a row adds the four that it gets. This is the
//!   decision's way.
//! - **Whole**: each card holds `wo`, `w2` and the two matrices before them whole, and makes one sum over all columns for its own rows. These are
//!   other bits.
//! - **Own quarters**: the same copies, but the owner makes the four quarters one after another, adds them as `((q0 + q1) + q2) + q3` and takes the
//!   scale off once. No sum crosses, and the bits are those of the first way.
//!
//! Every bank is laid by the program of the load, and every quarter is addressed as the decode rows address their part of it.
//!
//! **What the times leave out**, alike in all three: the heads and their projections, the product of the gate with the answers, the experts and the
//! words of rows that left the domain. So they compare these matrices alone and say nothing about a prompt.

use super::super::times::median;
use super::tiles::{Bank, Decoder, Make, TILE, Tiler, defined, part_of, rows_given};
use super::*;
use crate::driver::{Event, Stream, StreamKind};
use crate::emitter::kernels::nemochonk::bf16::tiles::{TileShare, Tiles};
use std::collections::BTreeMap;
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tenta_tensor_parallel::nemochonk::group::part_columns;

/// Columns of a hidden row, which are also the sums of a divided matrix, and the bytes of a row of sums.
const HIDDEN: usize = 3072;
pub(super) const LINE: usize = 4 * HIDDEN;
/// Columns of the answers that the heads of a card give, which are also its columns of `wo`, and all of them.
pub(super) const ANSWERS: usize = 1536;
pub(super) const SHARE: usize = ANSWERS / QUARTERS;
pub(super) const LIMIT: Duration = Duration::from_secs(20);
pub(super) const FILL: u8 = 0x5a;

/// A launch with everything that it binds.
pub(super) struct Launch {
    kernel: Arc<LoadedKernel>,
    grid: LaunchConfig,
    views: Vec<DeviceBuffer>,
    words: Vec<u32>,
}

impl Launch {
    pub(super) fn run(&self, stream: &Stream) {
        let views = self.views.iter().map(Arg::Ptr);
        let args: Vec<Arg<'_>> = views
            .chain(self.words.iter().copied().map(Arg::U32))
            .collect();
        self.kernel.launch(&self.grid, &args, Some(stream)).unwrap();
    }
}

/// Rows in a buffer.
type Rows<'a> = (&'a DeviceBuffer, Lines);

pub(super) fn part(buffer: &DeviceBuffer, at: usize, bytes: usize) -> DeviceBuffer {
    buffer.alias(at, bytes).unwrap()
}

/// A card with its programs, the stream of its launches and the mark that others wait for.
pub(super) struct Seat {
    pub(super) bench: Bench,
    tiler: Tiler,
    group: Group,
    pub(super) work: Stream,
    mark: Event,
}

impl Seat {
    fn new(ordinal: u32) -> Self {
        let bench = Bench::on(ordinal);
        Self {
            tiler: Tiler::new(&bench),
            group: Group::new(&bench),
            work: bench.card.create_stream(StreamKind::blocking()).unwrap(),
            mark: bench.card.create_event().unwrap(),
            bench,
        }
    }

    /// Four cards that read each other's memory.
    pub(super) fn four() -> Vec<Self> {
        let driver = Driver::load().unwrap();
        let cards = QUARTERS as u32;
        assert!(driver.device_count().unwrap() >= cards, "four cards");
        for (to, from) in (0..cards).flat_map(|to| (0..cards).map(move |from| (to, from))) {
            let direct = to == from || driver.can_access_peer(to, from).unwrap();
            assert!(direct, "card {to} cannot read card {from}");
        }
        let all: Vec<Self> = (0..cards).map(Self::new).collect();
        for (to, from) in (0..QUARTERS).flat_map(|to| (0..QUARTERS).map(move |from| (to, from))) {
            if to != from {
                let (to, from) = (&all[to].bench.card, &all[from].bench.card);
                to.enable_peer_access(from).unwrap();
            }
        }
        all
    }

    pub(super) fn alloc(&self, bytes: usize) -> DeviceBuffer {
        self.bench.card.alloc(bytes).unwrap()
    }

    /// Round tight rows of `columns` FP32 values.
    pub(super) fn round(&self, views: [DeviceBuffer; 3], tokens: usize, columns: usize) -> Launch {
        let sizes = views.each_ref().map(DeviceBuffer::len);
        Launch {
            kernel: Arc::clone(&self.bench.round),
            grid: nano_bf16_rows_grid(tokens, columns, sizes).unwrap(),
            views: views.into(),
            words: vec![columns as u32],
        }
    }

    pub(super) fn product(
        &self,
        (make, shape): (Make, [usize; 2]),
        bank: Bank<'_>,
        rows: Rows<'_>,
        tokens: usize,
        out: DeviceBuffer,
    ) -> Launch {
        let share = TileShare {
            whole: matrix(shape.map(|n| n as u32)),
            quarter: make == Make::Quarter,
        };
        let sizes = [bank.0.len(), rows.0.len(), out.len()];
        let launch = share.launch(tokens, bank.1, rows.1, sizes, make.stored());
        let launch = launch.unwrap();
        let [on, given] = launch.views;
        Launch {
            kernel: Arc::clone(&self.tiler.makes[make as usize]),
            grid: launch.grid,
            views: vec![
                part(bank.0, on[0], on[1]),
                part(rows.0, given[0], given[1]),
                out,
            ],
            words: launch.words.into(),
        }
    }

    pub(super) fn sum(&self, quarters: [DeviceBuffer; QUARTERS], out: DeviceBuffer) -> Launch {
        let count = out.len() / 4;
        let places = quarters.each_ref().map(|own| [0, own.len()]);
        Launch {
            kernel: Arc::clone(&self.group.sum),
            grid: nano_bf16_quarters_grid(count, places, out.len()).unwrap(),
            views: quarters.into_iter().chain([out]).collect(),
            words: vec![count as u32],
        }
    }

    /// The four quarters of some rows from one bank that holds all columns, and their sum. `rows` are those of each quarter, and `made` is where
    /// each leaves its sums.
    fn own_quarters(
        &self,
        columns: usize,
        banks: [Bank<'_>; QUARTERS],
        rows: [Rows<'_>; QUARTERS],
        tokens: usize,
        (made, out): ([DeviceBuffer; QUARTERS], DeviceBuffer),
    ) -> Vec<Launch> {
        let shape = [HIDDEN, columns];
        let quarters = banks.into_iter().zip(rows).zip(&made);
        let mut all: Vec<Launch> = quarters
            .map(|((bank, rows), to)| {
                let to = part(to, 0, to.len());
                self.product((Make::Quarter, shape), bank, rows, tokens, to)
            })
            .collect();
        all.push(self.sum(made, out));
        all
    }
}

/// The tiles of the quarters of a matrix whose bank holds all its columns.
fn quarters_of(columns: usize) -> [Tiles; QUARTERS] {
    let width = columns / QUARTERS;
    std::array::from_fn(|own| part_of(TILE, columns, 0..HIDDEN, own * width..(own + 1) * width))
}

/// The rows of each quarter among rows that have all columns.
fn lines_of(whole: Lines, columns: usize) -> [Lines; QUARTERS] {
    std::array::from_fn(|own| Lines {
        at: whole.at + 2 * own * (columns / QUARTERS),
        ..whole
    })
}

/// Rows that are large, small, subnormal and zero by quarters, each quarter another one from row to row, with signs that cancel.
fn mixed(columns: usize, token: usize) -> Vec<u16> {
    let size = [61, 63, -61, -63, -130, 20];
    let value = |column: usize| {
        let quarter = column / (columns / QUARTERS);
        let way = (token / 3 + quarter * (1 + token % 4)) % 7;
        let sign = [1., -1.][(column / [1, 8, 16, 128][token % 4] + quarter) % 2];
        let bits = 1. + (column * 37 % 128) as f32 / 128.;
        let by = size.get(way).map_or(0., |&by| 2f32.powi(by));
        f32_to_bf16_bits(sign * bits * by)
    };
    (0..columns).map(value).collect()
}

/// [`made`] with a third of its rows [`mixed`].
fn given_rows(shape: [usize; 2], tokens: usize) -> [Vec<u16>; 2] {
    let [weights, mut input] = made(shape, tokens);
    for (token, row) in input.chunks_mut(shape[1]).enumerate() {
        if token % 3 == 2 {
            row.copy_from_slice(&mixed(shape[1], token));
        }
    }
    [weights, input]
}

/// The decision's sums by the definition of the other tests: operands that the host lifted, a launch for each quarter over its columns alone, and
/// three additions and a product of the host.
pub(super) fn by_definition(
    bench: &Bench,
    [weights, input]: [&[u16]; 2],
    columns: usize,
) -> Vec<f32> {
    unscaled(&in_order(
        &Lifted::of(weights, input, columns).quarters(bench),
    ))
}

/// The owner's sums of some rows with room between everything that it writes. Returns the quarters and the sums.
fn on_one_card(
    seat: &Seat,
    columns: usize,
    banks: [Bank<'_>; QUARTERS],
    rows: [Rows<'_>; QUARTERS],
    (tokens, order): (usize, [usize; QUARTERS]),
) -> [Vec<Vec<f32>>; 2] {
    let bytes = tokens * LINE;
    let room = seat.alloc((QUARTERS + 1) * (bytes + LINE) + LINE);
    room.fill(FILL).unwrap();
    let at = |index: usize| LINE + index * (bytes + LINE);
    let made: [_; QUARTERS] = std::array::from_fn(|own| part(&room, at(own), bytes));
    let out = part(&room, at(QUARTERS), bytes);
    let shape = [HIDDEN, columns];
    for ((bank, rows), to) in banks.into_iter().zip(rows).zip(&made) {
        let to = part(to, 0, bytes);
        seat.product((Make::Quarter, shape), bank, rows, tokens, to)
            .run(&seat.work);
    }
    let ordered = order.map(|own| part(&made[own], 0, bytes));
    seat.sum(ordered, out).run(&seat.work);
    seat.work.synchronize().unwrap();
    let mut raw = vec![0; room.len()];
    room.read(&mut raw).unwrap();
    for gap in 0..=QUARTERS + 1 {
        let gap = &raw[at(gap) - LINE..at(gap)];
        assert!(gap.iter().all(|byte| *byte == FILL), "stores beside them");
    }
    let of = |index: usize| floats(&raw[at(index)..at(index) + bytes]);
    [(0..QUARTERS).map(of).collect(), vec![of(QUARTERS)]]
}

/// A card with a whole matrix makes the decision's bits of every row that it owns, for passes around the ends of blocks, with rows that it reads
/// as they lie in one piece and from a piece of each card. The rows are of every kind, a third of them mixed by quarters. Around rows, tiles
/// and sums lies what must not be read or written. The sums over all columns at once are other bits.
#[test]
#[ignore = "opens card 0"]
fn a_row_owner_makes_the_bits_of_four_cards() {
    const PASSES: [usize; 12] = [1, 2, 3, 5, 127, 128, 129, 511, 512, 513, 2048, 2049];
    let seat = Seat::new(0);
    let bench = &seat.bench;
    for shape in DIVIDED {
        let columns = shape[1] as usize;
        let width = columns / QUARTERS;
        let [weights, input] = given_rows([HIDDEN, columns], PASSES[11]);
        let want = by_definition(bench, [&weights, &input], columns);
        let bank = seat.tiler.bank(bench, &weights, columns);
        let banks = quarters_of(columns).map(|tiles| (&bank, tiles));
        let (given, lines) = rows_given(bench, &input, columns, 0..columns);
        let one = lines_of(lines, columns).map(|lines| (&given, lines));
        let pieces: [_; QUARTERS] = std::array::from_fn(|own| {
            rows_given(bench, &input, columns, own * width..(own + 1) * width)
        });
        let pieces = pieces.each_ref().map(|(buffer, lines)| (buffer, *lines));
        for tokens in PASSES {
            for (rows, name) in [(one, "one piece"), (pieces, "a piece of each card")] {
                let [_, sums] = on_one_card(&seat, columns, banks, rows, (tokens, [0, 1, 2, 3]));
                let held = same(&sums[0], &want[..tokens * HIDDEN]);
                assert!(held, "{shape:?}, {tokens} rows in {name}");
            }
        }
        let file = bench.given(&halves(&weights));
        let tight = bench.given(&halves(&input));
        let whole = floats(&bench.product(1, matrix(shape), (&file, 0), &tight, PASSES[11]));
        let bits = |own: &[f32]| own.iter().map(|sum| sum.to_bits()).collect::<Vec<_>>();
        let pairs = bits(&whole).into_iter().zip(bits(&want));
        let other = pairs.filter(|(a, b)| a != b).count();
        let finite = want.iter().filter(|sum| sum.is_finite()).count();
        println!(
            "{shape:?}: {} sums of the decision, {finite} finite, {other} are others over all columns at once",
            want.len()
        );
        assert_eq!(finite, want.len());
        assert!(other > 0);
    }
}

/// Each fault moves sums: another order of the quarters, sums of pairs, a scale that each quarter loses by itself, a quarter from the tiles or the
/// rows of another one, a wrong step between its tiles, one that is added twice, and one chain over all columns.
#[test]
#[ignore = "opens card 0"]
fn a_wrong_quarter_of_the_owner_is_seen() {
    const ORDER: [usize; QUARTERS] = [0, 1, 2, 3];
    let seat = Seat::new(0);
    let bench = &seat.bench;
    for shape in DIVIDED {
        let columns = shape[1] as usize;
        let [weights, input] = given_rows([HIDDEN, columns], 129);
        let bank = seat.tiler.bank(bench, &weights, columns);
        let tiles = quarters_of(columns);
        let (given, lines) = rows_given(bench, &input, columns, 0..columns);
        let lines = lines_of(lines, columns);
        let of = |tiles: [Tiles; QUARTERS], lines: [Lines; QUARTERS], order| {
            let banks = tiles.map(|tiles| (&bank, tiles));
            let rows = lines.map(|lines| (&given, lines));
            on_one_card(&seat, columns, banks, rows, (129, order))
        };
        let [quarters, right] = of(tiles, lines, ORDER);
        let want = by_definition(bench, [&weights, &input], columns);
        assert!(same(&right[0], &want));
        // the first two change places without a change of any bit
        assert!(same(&of(tiles, lines, [1, 0, 2, 3])[1][0], &want));
        let moved = |which: usize, to: Tiles| {
            let mut tiles = tiles;
            tiles[which] = to;
            of(tiles, lines, ORDER)[1][0].clone()
        };
        let [_, second, third, _] = tiles;
        let mut turned = lines;
        turned[1] = lines[2];
        let pairs = [0, 2].map(|at| in_order(&quarters[at..at + 2]));
        let each: Vec<_> = quarters.iter().map(|own| unscaled(own)).collect();
        let (file, tight) = (bench.given(&halves(&weights)), bench.given(&halves(&input)));
        let whole = bench.product(1, matrix(shape), (&file, 0), &tight, 129);
        let (next, short) = (
            Tiles {
                at: second.at + TILE,
                ..second
            },
            Tiles {
                unit: second.unit - TILE,
                ..second
            },
        );
        let order = |order| of(tiles, lines, order)[1][0].clone();
        for (fault, found, most) in [
            ("the third before the second", order([0, 2, 1, 3]), false),
            ("the last one first", order([3, 2, 1, 0]), false),
            ("the third twice", order([0, 1, 2, 2]), true),
            ("sums of pairs", unscaled(&in_order(&pairs)), false),
            ("a scale off each", in_order(&each), false),
            ("the tiles of another quarter", moved(1, third), true),
            ("the next tile", moved(1, next), true),
            ("a step too short", moved(1, short), true),
            (
                "the rows of another quarter",
                of(tiles, turned, ORDER)[1][0].clone(),
                true,
            ),
            ("one chain over all columns", floats(&whole), false),
        ] {
            let pairs = found.iter().zip(&want);
            let other = pairs.filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            println!("{shape:?}, {fault}: {other} of {} sums other", want.len());
            assert!(other > if most { want.len() / 4 } else { 0 }, "{fault}");
        }
    }
}

/// A whole bank serves the decode rows of four cards and the prompt. Each card of a group takes its rows of the matrix before a divided one and its
/// columns of the divided one at their places among all tiles. Its decode sums are their definition, before the prompt's products
/// and behind them, and the bank keeps every byte.
#[test]
#[ignore = "opens card 0"]
fn decode_rows_find_their_part_of_a_whole_bank() {
    const PASS: usize = 11;
    let seat = Seat::new(0);
    let bench = &seat.bench;
    let decoder = Decoder::new(bench);
    for up in DIVIDED.map(|shape| shape[1] as usize) {
        for shape in [[up, HIDDEN], [HIDDEN, up]] {
            let [rows, columns] = shape;
            let divided = columns == up;
            let [weights, input] = given_rows(shape, 129);
            let bank = seat.tiler.bank(bench, &weights, columns);
            let read = || {
                let mut raw = vec![0; bank.len()];
                bank.read(&mut raw).unwrap();
                raw
            };
            let before = read();
            let mut seed = up as u32;
            let values: Vec<f32> = (0..PASS * columns).map(|_| noise(&mut seed)).collect();
            let shares: Vec<[Range<usize>; 2]> = (0..QUARTERS)
                .map(|own| {
                    let cut = |all: usize| own * all / QUARTERS..(own + 1) * all / QUARTERS;
                    if divided {
                        [0..rows, cut(columns)]
                    } else {
                        [cut(rows), 0..columns]
                    }
                })
                .collect();
            let decode = || -> Vec<Vec<f32>> {
                let sums = shares.iter().map(|[lines, own]| {
                    let tiles = part_of(TILE, columns, lines.clone(), own.clone());
                    let held = taken(&values, columns, own.clone());
                    decoder.sums(bench, (&bank, tiles), [lines.len(), own.len()], &held)
                });
                sums.collect()
            };
            let sums = decode();
            for ([lines, own], sums) in shares.iter().zip(&sums) {
                for (row, sums) in sums.chunks(lines.len()).enumerate() {
                    let values = &values[row * columns..][own.clone()];
                    for (line, sum) in lines.clone().zip(sums) {
                        let want = defined(&weights[line * columns..][own.clone()], values);
                        assert_eq!(sum.to_bits(), want.to_bits(), "{shape:?} {lines:?} {own:?}");
                    }
                }
            }
            let (given, lines) = rows_given(bench, &input, columns, 0..columns);
            if divided {
                let banks = quarters_of(columns).map(|tiles| (&bank, tiles));
                let rows = lines_of(lines, columns).map(|lines| (&given, lines));
                let [_, sums] = on_one_card(&seat, columns, banks, rows, (129, [0, 1, 2, 3]));
                let want = by_definition(bench, [&weights, &input], columns);
                assert!(same(&sums[0], &want), "{shape:?}");
            } else {
                let (file, tight) = (bench.given(&halves(&weights)), bench.given(&halves(&input)));
                let tiles = part_of(TILE, columns, 0..rows, 0..columns);
                let shape = [rows, columns];
                for (make, kind) in [(Make::Sums, 1), (Make::Activated, 3)] {
                    let out = seat.alloc(129 * rows * make.stored().bytes());
                    let to = part(&out, 0, out.len());
                    seat.product((make, shape), (&bank, tiles), (&given, lines), 129, to)
                        .run(&seat.work);
                    seat.work.synchronize().unwrap();
                    let mut raw = vec![0; out.len()];
                    out.read(&mut raw).unwrap();
                    let whole = matrix(shape.map(|n| n as u32));
                    assert!(raw == bench.product(kind, whole, (&file, 0), &tight, 129));
                }
            }
            let again = decode();
            assert!(again.iter().zip(&sums).all(|(a, b)| same(a, b)));
            assert!(read() == before, "{shape:?}: the bank moved");
        }
    }
}

/// How four cards make divided sums.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Way {
    Divided,
    Whole,
    OwnQuarters,
}

const WAYS: [Way; 3] = [Way::Divided, Way::Whole, Way::OwnQuarters];

/// A divided matrix and the one before it on a card, and where their first tiles lie.
pub(super) struct Pair {
    pub(super) up: (DeviceBuffer, Tiles),
    pub(super) down: (DeviceBuffer, Tiles),
}

impl Pair {
    /// The bytes of the matrices without the tiles that the tests put around them.
    fn bytes(&self) -> usize {
        [&self.up, &self.down]
            .map(|own| own.0.len() - 2 * TILE)
            .iter()
            .sum()
    }
}

/// A divided matrix of the release with the one before it: `wo_gate` and `wo`, or `w1` and `w2`.
pub(super) struct Item {
    name: String,
    /// Rows of the first and columns of the second.
    up: usize,
    /// By the card, and by the place of a card in the group and the card.
    whole: Vec<Pair>,
    pub(super) held: Vec<Vec<Pair>>,
}

impl Item {
    fn is_gate(&self) -> bool {
        self.up == ANSWERS
    }

    /// Lay both matrices on every card, whole, and as the card holds them at each of its places in the first `turns` orders of the cards.
    pub(super) fn new(
        seats: &[Seat],
        turns: usize,
        name: String,
        up: usize,
        [first, second]: [&[u16]; 2],
    ) -> Self {
        let whole = |seat: &Seat| {
            let lay = |weights, columns| seat.tiler.bank(&seat.bench, weights, columns);
            Pair {
                up: (lay(first, HIDDEN), part_of(TILE, HIDDEN, 0..up, 0..HIDDEN)),
                down: (lay(second, up), part_of(TILE, up, 0..HIDDEN, 0..up)),
            }
        };
        let parts = part_columns(up).unwrap();
        let held = |seat: &Seat, place: usize| {
            let lay = |weights: &[u16], columns| seat.tiler.bank(&seat.bench, weights, columns);
            let (rows, own) = (up / QUARTERS, &parts[place]);
            let stored = own.stored.clone();
            let inside = own.own.start - stored.start..own.own.end - stored.start;
            Pair {
                up: (
                    lay(&first[place * rows * HIDDEN..][..rows * HIDDEN], HIDDEN),
                    part_of(TILE, HIDDEN, 0..rows, 0..HIDDEN),
                ),
                down: (
                    lay(&taken(second, up, stored.clone()), stored.len()),
                    part_of(TILE, stored.len(), 0..HIDDEN, inside),
                ),
            }
        };
        Self {
            whole: seats.iter().map(whole).collect(),
            held: (0..turns)
                .map(|turn| {
                    let seats = (0..QUARTERS).map(|place| &seats[(place + turn) % QUARTERS]);
                    seats
                        .enumerate()
                        .map(|(place, seat)| held(seat, place))
                        .collect()
                })
                .collect(),
            name,
            up,
        }
    }
}

/// The 64 divided matrices of the release with those before them, in the order of the layers.
fn items_of_the_release(seats: &[Seat], turns: usize) -> Vec<Item> {
    let ends = [
        (".attention.wo_gate.weight", [1536, 3072]),
        (".attention.wo.weight", [3072, 1536]),
        (".shared_experts.w1.weight", [4096, 3072]),
        (".shared_experts.w2.weight", [3072, 4096]),
        (".ffn.ffn.w1.weight", [12_288, 3072]),
        (".ffn.ffn.w2.weight", [3072, 12_288]),
    ];
    let mut all: BTreeMap<(usize, usize), [Option<Vec<u16>>; 2]> = BTreeMap::new();
    let mut items = BTreeMap::new();
    of_the_release(&ends, |which, name, weights| {
        let layer: usize = name.split('.').nth(1).unwrap().parse().unwrap();
        let key = (layer, which / 2);
        let pair = all.entry(key).or_default();
        assert!(pair[which % 2].replace(weights.to_vec()).is_none());
        if let [Some(first), Some(second)] = pair {
            let up = ends[which / 2 * 2].1[0] as usize;
            let name = format!("layer {layer}, {up}");
            items.insert(key, Item::new(seats, turns, name, up, [first, second]));
            all.remove(&key);
        }
    });
    assert!(all.is_empty(), "a matrix without the other of its pair");
    let items: Vec<Item> = items.into_values().collect();
    let count = |up: usize| items.iter().filter(|item| item.up == up).count();
    assert_eq!([1536, 4096, 12_288].map(count), [32, 28, 4]);
    items
}

/// The buffers of a card for one pass. Every way finds room in them.
struct Desk {
    /// The hidden rows that the card owns and their answers, put together, in FP32.
    state: DeviceBuffer,
    gathered: DeviceBuffer,
    /// What its heads answered for every row, and the answers of each card for its own rows.
    answers: DeviceBuffer,
    pieces: DeviceBuffer,
    /// Rounded rows of all cards and their words, what the first matrix gives, and rounded answers.
    rounded: DeviceBuffer,
    words: DeviceBuffer,
    up: DeviceBuffer,
    narrow: DeviceBuffer,
    /// Lifted quarters that the card makes, those that it gets, and its sums.
    made: DeviceBuffer,
    came: DeviceBuffer,
    sums: DeviceBuffer,
}

/// A copy from one card to another.
struct Hop {
    from: usize,
    to: usize,
    source: DeviceBuffer,
    target: DeviceBuffer,
}

/// Launches of every card, and copies that wait for those of the card that they come from. What follows waits for the copies.
struct Stage {
    launches: Vec<Vec<Launch>>,
    copies: Vec<Hop>,
}

struct Lane {
    stream: Stream,
    ended: Event,
}

/// Four cards in an order of their quarters, and a pass of so many rows.
struct Ring<'a> {
    turn: usize,
    seats: Vec<&'a Seat>,
    owned: Vec<Range<usize>>,
    tokens: usize,
    desks: Vec<Desk>,
    /// By the card that a copy comes from and the one that gets it.
    lanes: Vec<Vec<Lane>>,
}

impl<'a> Ring<'a> {
    fn new(seats: &'a [Seat], turn: usize, tokens: usize) -> Self {
        assert!(tokens >= QUARTERS);
        let seats: Vec<&Seat> = (0..QUARTERS)
            .map(|place| &seats[(place + turn) % QUARTERS])
            .collect();
        let owned: Vec<_> = (0..QUARTERS)
            .map(|place| tokens * place / QUARTERS..tokens * (place + 1) / QUARTERS)
            .collect();
        let most = tokens.div_ceil(QUARTERS);
        let desks = seats.iter().zip(&owned).map(|(seat, own)| {
            let alloc = |bytes| seat.alloc(bytes);
            let desk = Desk {
                state: alloc(own.len() * LINE),
                gathered: alloc(4 * own.len() * ANSWERS),
                answers: alloc(4 * tokens * SHARE),
                pieces: alloc(4 * own.len() * ANSWERS),
                rounded: alloc(2 * tokens * HIDDEN),
                words: alloc(4 * tokens),
                up: alloc(2 * most * 12_288),
                narrow: alloc(2 * most * ANSWERS),
                made: alloc(QUARTERS * most * LINE),
                came: alloc(QUARTERS * own.len() * LINE),
                sums: alloc(own.len() * LINE),
            };
            desk.words.fill(0).unwrap();
            desk
        });
        let desks = desks.collect();
        let lanes = (0..QUARTERS).map(|_| {
            let lane = |seat: &&Seat| Lane {
                stream: seat
                    .bench
                    .card
                    .create_stream(StreamKind::blocking())
                    .unwrap(),
                ended: seat.bench.card.create_event().unwrap(),
            };
            seats.iter().map(lane).collect()
        });
        Self {
            lanes: lanes.collect(),
            turn,
            owned,
            tokens,
            desks,
            seats,
        }
    }

    /// Hidden rows and answers of every kind whose products stay finite.
    fn give(&self, seed: u32) {
        let mut seed = seed;
        let mut rows = |columns: usize, kinds: &[usize]| -> Vec<f32> {
            (0..self.tokens)
                .flat_map(|token| row_of(kinds[token % kinds.len()], columns, &mut seed))
                .collect()
        };
        let state = rows(HIDDEN, &[0, 7, 6, 5, 1, 3]);
        let answers = rows(ANSWERS, &[0, 1, 2, 3, 4, 5, 6, 7]);
        for (place, (desk, own)) in self.desks.iter().zip(&self.owned).enumerate() {
            let some = |rows: &[f32], columns: usize| {
                bytes_of(&rows[own.start * columns..own.end * columns])
            };
            desk.state.write(&some(&state, HIDDEN)).unwrap();
            desk.gathered.write(&some(&answers, ANSWERS)).unwrap();
            let held = taken(&answers, ANSWERS, place * SHARE..(place + 1) * SHARE);
            desk.answers.write(&bytes_of(&held)).unwrap();
        }
    }

    /// The pass of a matrix pair in one of the three ways.
    fn plan(&self, item: &Item, way: Way) -> Vec<Stage> {
        let mut stages = vec![Stage::empty()];
        for place in 0..QUARTERS {
            stages[0].launches[place].push(self.rounds_state(place));
        }
        // the heads need the rounded rows of all cards in every way, and the second matrix of a pair only where it is divided
        if item.is_gate() || way == Way::Divided {
            stages[0].copies = self.every_hop(|from, to| {
                let (at, bytes) = self.rounded_of(from);
                [&self.desks[from], &self.desks[to]].map(|desk| part(&desk.rounded, at, bytes))
            });
            stages.push(Stage::empty());
        }
        let last = stages.len() - 1;
        for place in 0..QUARTERS {
            let launches = match way {
                Way::Divided => self.divided(item, place),
                _ => self.first_of_a_whole(item, place),
            };
            stages[last].launches[place].extend(launches);
        }
        if way == Way::Divided {
            stages[last].copies = self.every_hop(|from, to| {
                let rows = &self.owned[to];
                let bytes = rows.len() * LINE;
                [
                    part(&self.desks[from].made, rows.start * LINE, bytes),
                    part(&self.desks[to].came, from * bytes, bytes),
                ]
            });
        } else if item.is_gate() {
            stages[last].copies = self.every_hop(|from, to| {
                let rows = &self.owned[to];
                let bytes = 4 * rows.len() * SHARE;
                [
                    part(&self.desks[from].answers, 4 * rows.start * SHARE, bytes),
                    part(&self.desks[to].pieces, from * bytes, bytes),
                ]
            });
        }
        if !stages[last].copies.is_empty() {
            stages.push(Stage::empty());
        }
        let last = stages.len() - 1;
        for place in 0..QUARTERS {
            let launches = match way {
                Way::Divided => vec![self.adds_what_came(place)],
                Way::Whole => self.second_at_once(item, place),
                Way::OwnQuarters => self.second_by_quarters(item, place),
            };
            stages[last].launches[place].extend(launches);
        }
        // what keeps one matrix from the buffers of the one before, see `queue`
        let crossed = stages.iter().map(|stage| stage.copies.len());
        let crossed: Vec<_> = crossed.filter(|&hops| hops > 0).collect();
        let every = QUARTERS * (QUARTERS - 1);
        assert!(crossed.is_empty() || crossed == [every, every]);
        stages
    }

    fn every_hop(&self, each: impl Fn(usize, usize) -> [DeviceBuffer; 2]) -> Vec<Hop> {
        let all = (0..QUARTERS).flat_map(|from| (0..QUARTERS).map(move |to| (from, to)));
        all.filter(|(from, to)| from != to)
            .map(|(from, to)| {
                let [source, target] = each(from, to);
                Hop {
                    from,
                    to,
                    source,
                    target,
                }
            })
            .collect()
    }

    fn rounded_of(&self, place: usize) -> (usize, usize) {
        let own = &self.owned[place];
        (2 * own.start * HIDDEN, 2 * own.len() * HIDDEN)
    }

    /// The words of the rows that a card owns.
    fn words_of(&self, place: usize) -> DeviceBuffer {
        let own = &self.owned[place];
        part(&self.desks[place].words, 4 * own.start, 4 * own.len())
    }

    fn rounds_state(&self, place: usize) -> Launch {
        let (desk, count) = (&self.desks[place], self.owned[place].len());
        let (at, bytes) = self.rounded_of(place);
        let views = [
            part(&desk.state, 0, desk.state.len()),
            part(&desk.rounded, at, bytes),
            self.words_of(place),
        ];
        self.seats[place].round(views, count, HIDDEN)
    }

    /// A card's rows of the first matrix and its quarter of the second, for the rows of all cards.
    fn divided(&self, item: &Item, place: usize) -> Vec<Launch> {
        let (seat, desk, tokens) = (self.seats[place], &self.desks[place], self.tokens);
        let pair = &item.held[self.turn][place];
        let share = item.up / QUARTERS;
        let tight = |stride| Lines { at: 0, stride };
        let make = if item.is_gate() {
            Make::Sums
        } else {
            Make::Activated
        };
        let out = part(&desk.up, 0, tokens * share * make.stored().bytes());
        let bank = (&pair.up.0, pair.up.1);
        let rows = (&desk.rounded, tight(HIDDEN));
        let mut all = vec![seat.product((make, [share, HIDDEN]), bank, rows, tokens, out)];
        let rows = if item.is_gate() {
            let bytes = 4 * tokens * SHARE;
            let views = [
                part(&desk.answers, 0, bytes),
                part(&desk.narrow, 0, bytes / 2),
                part(&desk.words, 0, 4 * tokens),
            ];
            all.push(seat.round(views, tokens, SHARE));
            (&desk.narrow, tight(SHARE))
        } else {
            (&desk.up, tight(share))
        };
        let shape = (Make::Quarter, [HIDDEN, item.up]);
        let bank = (&pair.down.0, pair.down.1);
        let out = part(&desk.made, 0, tokens * LINE);
        all.push(seat.product(shape, bank, rows, tokens, out));
        all
    }

    fn adds_what_came(&self, place: usize) -> Launch {
        let (desk, own) = (&self.desks[place], &self.owned[place]);
        let bytes = own.len() * LINE;
        let quarters = std::array::from_fn(|quarter| {
            if quarter == place {
                part(&desk.made, own.start * LINE, bytes)
            } else {
                part(&desk.came, quarter * bytes, bytes)
            }
        });
        self.seats[place].sum(quarters, part(&desk.sums, 0, bytes))
    }

    /// The whole first matrix for the rows that a card owns.
    fn first_of_a_whole(&self, item: &Item, place: usize) -> Vec<Launch> {
        let (desk, count) = (&self.desks[place], self.owned[place].len());
        let pair = &item.whole[(place + self.turn) % QUARTERS];
        let make = if item.is_gate() {
            Make::Sums
        } else {
            Make::Activated
        };
        let lines = Lines {
            at: self.rounded_of(place).0,
            stride: HIDDEN,
        };
        let out = part(&desk.up, 0, count * item.up * make.stored().bytes());
        let (bank, rows) = ((&pair.up.0, pair.up.1), (&desk.rounded, lines));
        vec![self.seats[place].product((make, [item.up, HIDDEN]), bank, rows, count, out)]
    }

    /// One sum over all columns. The answers lie together before the pass, since no copy between cards puts them so. That is left out of this
    /// way's time.
    fn second_at_once(&self, item: &Item, place: usize) -> Vec<Launch> {
        let (seat, desk) = (self.seats[place], &self.desks[place]);
        let count = self.owned[place].len();
        let pair = &item.whole[(place + self.turn) % QUARTERS];
        let mut all = Vec::new();
        let given = if item.is_gate() {
            let bytes = 4 * count * ANSWERS;
            let views = [
                part(&desk.gathered, 0, bytes),
                part(&desk.narrow, 0, bytes / 2),
                self.words_of(place),
            ];
            all.push(seat.round(views, count, ANSWERS));
            &desk.narrow
        } else {
            &desk.up
        };
        let lines = Lines {
            at: 0,
            stride: item.up,
        };
        let shape = (Make::Sums, [HIDDEN, item.up]);
        let bank = (&pair.down.0, pair.down.1);
        let out = part(&desk.sums, 0, count * LINE);
        all.push(seat.product(shape, bank, (given, lines), count, out));
        all
    }

    /// The four quarters for the rows that a card owns and their sum. The answers of each card are rounded and read as they came.
    fn second_by_quarters(&self, item: &Item, place: usize) -> Vec<Launch> {
        let (seat, desk, own) = (self.seats[place], &self.desks[place], &self.owned[place]);
        let count = own.len();
        let pair = &item.whole[(place + self.turn) % QUARTERS];
        let mut all = Vec::new();
        let rows = if item.is_gate() {
            let bytes = 4 * count * SHARE;
            for from in 0..QUARTERS {
                let source = if from == place {
                    part(&desk.answers, 4 * own.start * SHARE, bytes)
                } else {
                    part(&desk.pieces, from * bytes, bytes)
                };
                let to = part(&desk.narrow, from * bytes / 2, bytes / 2);
                all.push(seat.round([source, to, self.words_of(place)], count, SHARE));
            }
            std::array::from_fn(|from| {
                let lines = Lines {
                    at: from * bytes / 2,
                    stride: SHARE,
                };
                (&desk.narrow, lines)
            })
        } else {
            let lines = Lines {
                at: 0,
                stride: item.up,
            };
            lines_of(lines, item.up).map(|lines| (&desk.up, lines))
        };
        let bytes = count * LINE;
        let made = std::array::from_fn(|quarter| part(&desk.made, quarter * bytes, bytes));
        let banks = quarters_of(item.up).map(|tiles| (&pair.down.0, tiles));
        let out = (made, part(&desk.sums, 0, bytes));
        all.extend(seat.own_quarters(item.up, banks, rows, count, out));
        all
    }

    /// Queue a pass on all cards. A card hands to one card and gets from one at a time.
    ///
    /// **The buffers serve one matrix after another, and no wait names the last reader of each.** A pair of matrices has no copies or two
    /// exchanges, in which every card hands to every other one. Let A and B be any two cards. Everything of A behind an exchange waits for the copy
    /// from B, and with it for all that B did before its mark. So these are in order from one pair to the next:
    ///
    /// - A rounds into `rounded` behind the second exchange. B's mark for that one lies behind the copy from A and behind B's products of it.
    /// - For the same reason A's next copy into `rounded` of B comes behind those products.
    /// - A makes `made` again behind the next first exchange. B's mark for that one lies behind the copy of `made` from A and behind B's sums.
    /// - For the same reason A's next copy into `came` or `pieces` of B comes behind those sums.
    ///
    /// Nothing writes `answers`. A pair without copies writes only what no other card reads. [`Self::rest`] stands between two ways. A pair with one
    /// exchange, or with one that leaves out two cards, would need waits of its own, and [`Self::plan`] lets none through.
    fn queue(&self, stages: &[Stage]) {
        for stage in stages {
            for (seat, launches) in self.seats.iter().zip(&stage.launches) {
                launches.iter().for_each(|launch| launch.run(&seat.work));
                if !stage.copies.is_empty() {
                    seat.mark.record(Some(&seat.work)).unwrap();
                }
            }
            for now in 1..QUARTERS {
                let turn = |hop: &&Hop| (hop.to + QUARTERS - hop.from) % QUARTERS == now;
                for hop in stage.copies.iter().filter(turn) {
                    let (from, to) = (hop.from, hop.to);
                    let Lane { stream, ended } = &self.lanes[from][to];
                    stream.wait_peer_event(&self.seats[from].mark).unwrap();
                    if now > 1 {
                        let before = now - 1;
                        for lane in [
                            &self.lanes[from][(from + before) % QUARTERS],
                            &self.lanes[(to + QUARTERS - before) % QUARTERS][to],
                        ] {
                            stream.wait_peer_event(&lane.ended).unwrap();
                        }
                    }
                    let bytes = hop.source.len();
                    hop.target
                        .copy_from_async(&hop.source, bytes, stream)
                        .unwrap();
                    ended.record(Some(stream)).unwrap();
                }
            }
            for hop in &stage.copies {
                let ended = &self.lanes[hop.from][hop.to].ended;
                self.seats[hop.to].work.wait_event(ended).unwrap();
            }
        }
    }

    /// Wait for the sums of every card, but not without an end.
    fn rest(&self) {
        for seat in &self.seats {
            seat.mark.record(Some(&seat.work)).unwrap();
        }
        for seat in &self.seats {
            assert!(seat.mark.wait_within(LIMIT).unwrap(), "no end");
        }
    }

    /// The sums of every row of every item by one way, in one queue or with a rest behind each item.
    fn sums(&self, items: &[Item], way: Way, rests: bool) -> Vec<u8> {
        let plans: Vec<_> = items.iter().map(|item| self.plan(item, way)).collect();
        let kept: Vec<DeviceBuffer> = self
            .desks
            .iter()
            .zip(&self.seats)
            .map(|(desk, seat)| {
                desk.sums.fill(FILL).unwrap();
                desk.made.fill(FILL).unwrap();
                desk.came.fill(FILL).unwrap();
                seat.alloc(desk.sums.len() * items.len())
            })
            .collect();
        for (at, plan) in plans.iter().enumerate() {
            self.queue(plan);
            for ((seat, desk), kept) in self.seats.iter().zip(&self.desks).zip(&kept) {
                let bytes = desk.sums.len();
                part(kept, at * bytes, bytes)
                    .copy_from_async(&desk.sums, bytes, &seat.work)
                    .unwrap();
            }
            if rests {
                self.rest();
            }
        }
        self.rest();
        let mut all = Vec::new();
        for (kept, desk) in kept.iter().zip(&self.desks) {
            let mut raw = vec![0; kept.len()];
            kept.read(&mut raw).unwrap();
            all.extend(raw);
            let mut words_of = vec![0; desk.words.len()];
            desk.words.read(&mut words_of).unwrap();
            assert!(words_of.iter().all(|byte| *byte == 0), "a row left");
        }
        all
    }
}

impl Stage {
    fn empty() -> Self {
        Self {
            launches: (0..QUARTERS).map(|_| Vec::new()).collect(),
            copies: Vec::new(),
        }
    }
}

/// The 64 divided matrices of the release on four cards, each behind the matrix before it: every sum of every row that a card owns by its own
/// quarters is the one that four cards make together. The cards stand in two orders, and some passes have owners of unequally many
/// rows. All 64 in one queue leave the same bits as with a rest behind each.
///
/// The bytes that both ways hold for these matrices are counted here as they were asked for, and the difference is the one of the note.
#[test]
#[ignore = "opens cards 0 to 3 and reads the divided BF16 matrices of NemoChonk Nano's original release, 2.6 GB"]
fn the_release_has_the_bits_of_four_cards_on_every_owner() {
    const TURNS: usize = 2;
    let seats = Seat::four();
    let items = items_of_the_release(&seats, TURNS);
    let whole: usize = items.iter().map(|item| item.whole[0].bytes()).sum();
    for turn in 0..TURNS {
        for place in 0..QUARTERS {
            let held = items.iter().map(|item| item.held[turn][place].bytes());
            let held: usize = held.sum();
            assert_eq!(whole - held, 1_937_768_448);
            println!("place {place}: {held} bytes divided, {whole} whole");
        }
    }
    let mut all = 0;
    for turn in 0..TURNS {
        for tokens in [5, 130, 515, 2049] {
            let ring = Ring::new(&seats, turn, tokens);
            ring.give(tokens as u32 + turn as u32);
            let divided = ring.sums(&items, Way::Divided, false);
            assert!(divided == ring.sums(&items, Way::Divided, true));
            let own = ring.sums(&items, Way::OwnQuarters, false);
            assert!(own == ring.sums(&items, Way::OwnQuarters, true));
            let whole = ring.sums(&items, Way::Whole, false);
            let (divided, own, whole) = (words(&divided), words(&own), words(&whole));
            assert_eq!(divided.len(), 64 * tokens * HIDDEN);
            assert!(
                divided.iter().all(|sum| f32::from_bits(*sum).is_finite()),
                "a sum without a number"
            );
            let count = |other: &[u32]| divided.iter().zip(other).filter(|(a, b)| a != b).count();
            let zeros = divided.iter().filter(|sum| **sum << 1 == 0).count();
            println!(
                "order {turn}, {tokens} rows: {} sums, {zeros} of them zero; other by own quarters {}, over all columns at once {}",
                divided.len(),
                count(&own),
                count(&whole)
            );
            // the sums lie by the card and then by the matrix
            let mut from = 0;
            for rows in &ring.owned {
                for item in &items {
                    let own = &own[from..][..rows.len() * HIDDEN];
                    assert!(*own == divided[from..][..own.len()], "{}", item.name);
                    from += own.len();
                }
            }
            assert_eq!(from, divided.len());
            assert!(count(&whole) > divided.len() / 4);
            all += divided.len();
        }
    }
    println!("{all} sums of {} matrices", items.len());
}

/// A way, and whether the host waits for the sums of a matrix before it queues the next one.
type Form = (Way, bool);

const FORMS: [Form; 6] = [
    (Way::Divided, true),
    (Way::Whole, true),
    (Way::OwnQuarters, true),
    (Way::Divided, false),
    (Way::Whole, false),
    (Way::OwnQuarters, false),
];

/// The forms of a round: in twelve rounds each has every place twice, and every order has its reverse.
fn forms(round: usize) -> [usize; FORMS.len()] {
    let mut all = std::array::from_fn(|i| (round / 2 + i) % FORMS.len());
    if round % 2 == 1 {
        all.reverse();
    }
    all
}

#[test]
fn every_form_has_every_place_as_often() {
    const COUNT: usize = FORMS.len();
    let mut seen = [[0; COUNT]; COUNT];
    let mut before = [[0; COUNT]; COUNT];
    for round in 0..2 * COUNT {
        let all = forms(round);
        for (place, form) in all.into_iter().enumerate() {
            seen[form][place] += 1;
            all[place + 1..]
                .iter()
                .for_each(|&later| before[form][later] += 1);
        }
    }
    assert_eq!(seen, [[2; COUNT]; COUNT]);
    for (a, row) in before.iter().enumerate() {
        for (b, count) in row.iter().enumerate() {
            assert_eq!(*count, if a == b { 0 } else { COUNT });
        }
    }
}

/// **Diagnostic**: the 64 pairs and each of their kinds in the three ways, in turning order on four cards under their power limits. Each way runs with
/// one matrix pair at a time and with all in one queue, since copies between these cards get slower behind a long queue. Every line has 24
/// rounds, six for each order of the cards, and a round has each form once. What is compared is a form with another one of its round.
/// Each run is printed with the time of day at which it began and ended, for the readings of clock and power beside it.
#[test]
#[ignore = "measures cards 0 to 3 for some minutes"]
fn the_time_of_the_three_ways_in_turn() {
    const ROUNDS: usize = 6;
    const WINDOW: Duration = Duration::from_millis(100);
    let seats = Seat::four();
    let items = items_of_the_release(&seats, QUARTERS);
    let now = || SystemTime::now().duration_since(UNIX_EPOCH).unwrap();
    let name = |form: usize| {
        let (way, alone) = FORMS[form];
        format!(
            "{way:?}, {}",
            if alone { "one at a time" } else { "one queue" }
        )
    };
    for tokens in [512, 2048, 8192] {
        for (line, up) in [
            ("all 64", None),
            ("wo_gate and wo, 32", Some(1536)),
            ("shared w1 and w2, 28", Some(4096)),
            ("dense w1 and w2, 4", Some(12_288)),
        ] {
            let some = |item: &&Item| up.is_none_or(|up| item.up == up);
            let mut took = FORMS.map(|_| Vec::new());
            for turn in 0..QUARTERS {
                let ring = Ring::new(&seats, turn, tokens);
                ring.give(7);
                let plans = WAYS.map(|way| {
                    let plans = items.iter().filter(some).map(|item| ring.plan(item, way));
                    plans.collect::<Vec<_>>()
                });
                let run = |form: usize| {
                    let (way, alone) = FORMS[form];
                    let (from, began, mut count) = (now(), Instant::now(), 0.);
                    while began.elapsed() < WINDOW {
                        for plan in &plans[way as usize] {
                            ring.queue(plan);
                            if alone {
                                ring.rest();
                            }
                        }
                        ring.rest();
                        count += 1.;
                    }
                    (began.elapsed().as_secs_f64() * 1e3 / count, [from, now()])
                };
                for form in 0..FORMS.len() {
                    run(form);
                }
                for round in turn * ROUNDS..(turn + 1) * ROUNDS {
                    for form in forms(round) {
                        let (each, span) = run(form);
                        took[form].push(each);
                        let [from, to] = span.map(|at| at.as_secs_f64());
                        let name = name(form);
                        println!(
                            "run;{tokens};{line};{turn};{round};{name};{each:.4};{from:.3};{to:.3}"
                        );
                    }
                }
            }
            println!(
                "{line}, {tokens} rows of four cards, {} of each:",
                tokens / QUARTERS
            );
            for (form, took) in took.iter().enumerate() {
                println!("  {}: {:.3} ms", name(form), median(took.clone()));
            }
            // each way against the divided one and own quarters against whole ones, alike and by their faster forms
            for (a, b) in [(2, 0), (5, 0), (1, 0), (4, 0), (2, 1), (5, 4), (3, 0)] {
                let ratio = |rounds: &dyn Fn(usize) -> bool| {
                    let pairs = took[a].iter().zip(&took[b]).enumerate();
                    let some = pairs.filter(|(round, _)| rounds(*round));
                    some.map(|(_, (a, b))| a / b).collect::<Vec<f64>>()
                };
                let all = ratio(&|_| true);
                let least = all.iter().copied().fold(f64::INFINITY, f64::min);
                let most = all.iter().copied().fold(0., f64::max);
                println!(
                    "  {} / {}, {} pairs: {:.4} ({least:.4} to {most:.4}), forwards {:.4}, backwards {:.4}, shorter in {}",
                    name(a),
                    name(b),
                    all.len(),
                    median(all.clone()),
                    median(ratio(&|round| round % 2 == 0)),
                    median(ratio(&|round| round % 2 == 1)),
                    all.iter().filter(|ratio| **ratio < 1.).count()
                );
            }
        }
    }
}
