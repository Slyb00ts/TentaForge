// =============================================================================
// File: sparse_device_tests.rs
// Description: Each program of NemoChonk's sparse attention against its host definition, bit for bit, and their rates.
// Example: cargo test --release -p tenta-backend-amd --features amd --lib kernels::nemochonk::sparse_device_tests -- --ignored --nocapture --test-threads=1
// =============================================================================

use super::head::MOST_ANSWERED;
use super::matrix_device_tests::{floats, read, runner};
use super::plan::past;
use super::plan_tests::Noise;
use super::rows::{ExpertSums, READ_BEHIND};
use super::seats::{BLOCK_POSITIONS, CacheBlock, ENTRY_BYTES};
use super::sparse::{
    Choice, DOT_BYTES, HEADS, INDEX_WORDS, LIST_BYTES, Listed, ListedAttention,
    NANO_CHOSEN_POSITIONS, NANO_INDEX_COLUMNS, NANO_INDEX_HEADS, PAIR_PARTS, SCORE_TILE,
    SCORED_POSITIONS, SeatsSeen, Sought, WEIGHT_BYTES, WeighedAttention, normed, scored_words,
    turned,
};
use super::sparse_tests::{self, COLUMNS, codes, wide};
use super::{NANO, QUERY_WORDS, STREAM_WORDS};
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

/// The blocks of a pool on the card that has the index, of which each seat names some in an order of its own.
struct Pooled {
    /// What the two lists of a choice name positions of. The second has the index.
    parts: [CacheBlock; 2],
    /// The index rows of a layer, block behind block.
    index: Vec<u8>,
    pool: MemoryBuffer,
    /// Each seat's blocks, and the entries that name their lists.
    lists: Vec<Vec<u32>>,
    entries: MemoryBuffer,
    _named: MemoryBuffer,
}

impl Pooled {
    /// The sparse layer of the pool that the index is of: the head has one alone.
    fn layer(&self) -> usize {
        if self.parts == PAIR_PARTS { 5 } else { 0 }
    }

    fn of(
        runner: &DispatchRunner,
        noise: &mut Noise,
        index: Vec<u8>,
        seats: usize,
        parts: [CacheBlock; 2],
    ) -> Self {
        let codes = BLOCK_POSITIONS * NANO_INDEX_COLUMNS;
        let blocks = index.len() / codes;
        let pool = plane(runner, blocks * parts[1].bytes());
        let lists = (0..seats).map(|_| {
            let mut list = (0..blocks as u32).collect::<Vec<_>>();
            for i in 0..blocks {
                list.swap(i, i + noise.next() as usize % (blocks - i));
            }
            list
        });
        let lists = lists.collect::<Vec<_>>();
        let named = on_card(runner, &words_of(&lists.concat()));
        let entries =
            (0..seats).flat_map(|seat| [0, named.va() + (seat * blocks * 4) as u64, 0, 0]);
        let entries = entries.flat_map(u64::to_le_bytes).collect::<Vec<_>>();
        let mut own = Self {
            parts,
            index,
            pool,
            entries: on_card(runner, &entries),
            lists,
            _named: named,
        };
        let first = parts[1].index(own.layer());
        for (block, rows) in own.index.chunks(codes).enumerate() {
            let at = block * parts[1].bytes() + first;
            own.pool.write(at, rows).unwrap();
        }
        own
    }
    fn index_va(&self) -> u64 {
        self.pool.va() + self.parts[1].index(self.layer()) as u64
    }
    /// The index row of a seat's position.
    fn row(&self, seat: usize, position: usize) -> &[u8] {
        let block = self.lists[seat][position / BLOCK_POSITIONS] as usize;
        let row = block * BLOCK_POSITIONS + position % BLOCK_POSITIONS;
        &self.index[row * NANO_INDEX_COLUMNS..][..NANO_INDEX_COLUMNS]
    }
}

fn numbers(runner: &mut DispatchRunner, from: &MemoryBuffer, bytes: usize) -> Vec<u32> {
    let bytes = read(runner, from, bytes);
    let words = bytes.as_chunks::<4>().0.iter();
    words.map(|word| u32::from_le_bytes(*word)).collect()
}

/// The codes and the factors of queries of many sizes are the host's, and a row that is no number says so in its factors.
#[test]
#[ignore = "runs on a card"]
fn a_sought_row_has_the_codes_of_the_host() {
    let mut runner = runner();
    let mut noise = Noise(0x5ee4);
    for rows in [1, 7, 130] {
        let mut queries = wide(&mut noise, rows * INDEX_WORDS);
        for (head, row) in queries.chunks_mut(NANO_INDEX_COLUMNS).enumerate() {
            let size = [1., 1e-30, 1e30, 0., 1e-41, 3e4, 255.9][head % 7];
            row.iter_mut().for_each(|q| *q *= size);
        }
        let mut weights = wide(&mut noise, rows * NANO_INDEX_HEADS);
        if rows > 6 {
            queries[3 * INDEX_WORDS + 5] = f32::NAN;
            queries[4 * INDEX_WORDS + 300] = f32::NEG_INFINITY;
            weights[5 * NANO_INDEX_HEADS + 1] = f32::INFINITY;
        }
        let on = [&queries, &weights].map(|words| on_card(&runner, &bytes_of(words)));
        let left = [rows * INDEX_WORDS, rows * NANO_INDEX_HEADS * 4].map(|b| plane(&runner, b));
        let sought = Sought::Codes {
            codes: left[0].va(),
            factors: left[1].va(),
        };
        let packet = sought.packet(on[0].va(), on[1].va(), rows).unwrap();
        runner.submit(&[packet]).unwrap();
        let codes = read(&mut runner, &left[0], rows * INDEX_WORDS);
        let factors = numbers(&mut runner, &left[1], rows * NANO_INDEX_HEADS * 4);
        for row in 0..rows {
            let query = &queries[row * INDEX_WORDS..][..INDEX_WORDS];
            let weights = &weights[row * NANO_INDEX_HEADS..][..NANO_INDEX_HEADS];
            let (host, host_factors) = sparse_tests::sought(query, weights);
            for head in 0..NANO_INDEX_HEADS {
                let what = format!("head {head} of row {row} of {rows}");
                let factor = factors[row * NANO_INDEX_HEADS + head];
                assert_eq!(factor, host_factors[head].to_bits(), "{what}");
                if f32::from_bits(factor).is_finite() {
                    let own = head * NANO_INDEX_COLUMNS..(head + 1) * NANO_INDEX_COLUMNS;
                    let card = &codes[row * INDEX_WORDS..][own.clone()];
                    // a zero may keep its sign
                    let plain = |code: &u8| if code & 0x7f == 0 { 0 } else { *code };
                    assert!(
                        card.iter().map(plain).eq(host[own].iter().map(plain)),
                        "{what}"
                    );
                }
            }
        }
    }
}

/// Rows of one seat and of a seat each that see from one position to many, over scores of many values, of a few, and of
/// one, asked with FP32 rows and on the matrix unit. The lists name the places of the positions in blocks that lie in no
/// order. The scores of the FP32 rows are the host's, those of the matrix unit within its bound of them and each row's the
/// bits it has alone. The choice is the host's over either.
#[test]
#[ignore = "runs on a card"]
fn a_choice_has_the_positions_of_the_host() {
    let mut runner = runner();
    let mut noise = Noise(0x5c03);
    for (first, rows, flat, each) in [
        (2049_usize, 3, 0, false),
        (1, 1, 0, false),
        (2045, 9, 1, false),
        (5000, 33, 0, false),
        (40_000, 2, 2, false),
        (40_001, 5, 0, false),
        (100_003, 3, 0, false),
        (70_000, 2, 1, false),
        (9000, 2, 3, false),
        (1, 1, 0, true),
        (2049, 1, 0, true),
        (40, 32, 0, true),
        (2047, 7, 1, true),
        (17_000, 5, 3, true),
        // more tiles than the choice holds at once, and the longest seat there is
        (262_170, 7, 0, false),
        (NANO.context - 1, 2, 0, false),
    ] {
        // A seat each stands wherever it stands.
        let behind = |row: usize| {
            if each {
                first + row * 191 % 6000
            } else {
                first + row
            }
        };
        let last = (0..rows).map(behind).max().unwrap();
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
        // The blocks of the two cards, and those of the prediction head, whose lists are of two runs of one card.
        let kinds = [(PAIR_PARTS, false), (PAIR_PARTS, true)].into_iter();
        let head = (each && rows <= MOST_ANSWERED).then_some(([CacheBlock::HEAD; 2], true));
        for (parts, coded) in kinds.chain(head) {
            let seats = if each { rows } else { 1 };
            let pooled = Pooled::of(&runner, &mut noise, index.clone(), seats, parts);
            let own = parts == PAIR_PARTS;
            let what = format!(
                "{rows} rows behind {first}, kind {flat}, {each}, coded {coded}, of the pair {own}"
            );
            chosen_for(
                (&mut runner, &pooled, &what),
                [&queries, &weights],
                (stride, each, coded),
                &(0..rows).map(behind).collect::<Vec<_>>(),
            );
        }
    }
}

/// The choice alone, over scores the host wrote, on both sides of every length at which it walks one round more: winners in
/// each round, winners that a later round drives out, scores that are equal across the rounds, and one that is no number.
#[test]
#[ignore = "runs on a card"]
fn a_choice_goes_over_a_long_row_in_rounds() {
    // the tiles of the first round, and of each one behind it
    const ROUNDS: [usize; 2] = [1 << 14, (1 << 14) - NANO_CHOSEN_POSITIONS];
    let edges = (0..5).map(|more| (ROUNDS[0] + more * ROUNDS[1]) * SCORE_TILE);
    let edges = edges.take_while(|edge| *edge < NANO.context);
    let lengths = edges.flat_map(|edge| [edge, edge + 15, edge + SCORE_TILE, edge + 33]);
    let visible = lengths.chain([NANO.context - 1, NANO.context]);
    let visible = visible.collect::<Vec<_>>();
    let (rows, stride) = (visible.len(), NANO.context);
    let pitch = scored_words(stride);
    let mut runner = runner();
    let mut noise = Noise(0x4ed5);
    let blocks = (0..(stride / BLOCK_POSITIONS) as u32).rev();
    let blocks = blocks.collect::<Vec<_>>();
    let named = on_card(&runner, &words_of(&blocks));
    let entry = [0, named.va(), 0, 0];
    let entry = on_card(&runner, &entry.map(u64::to_le_bytes).concat());
    let seen = visible.iter().map(|&seen| seen as u32).collect::<Vec<_>>();
    let seen = on_card(&runner, &words_of(&seen));
    let mut plane_of = plane(&runner, rows * pitch * 4);
    for kind in 0..6 {
        let mut host = Vec::with_capacity(rows);
        for (row, &visible) in visible.iter().enumerate() {
            let score = |at: usize, noise: &mut Noise| match kind {
                0 => noise.next() as u32 as f32 * 1e-6,
                // a few values, so that the threshold has equals in every round
                1 => (noise.next() % 700) as f32,
                2 => 3.5,
                3 => at as f32,
                4 => (stride - at) as f32,
                _ if at == visible * 3 / 4 => sparse_tests::NO_SCORE,
                _ => noise.next() as u32 as f32 * 1e-6,
            };
            let own = (0..visible).map(|at| score(at, &mut noise));
            let own = own.collect::<Vec<_>>();
            // `max` passes over what is no number, and the scores' program does not
            let top = |tile: &[f32]| {
                let ill = tile.iter().copied().find(|score| score.is_nan());
                ill.unwrap_or_else(|| tile.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b)))
            };
            let tops = own.as_chunks::<SCORE_TILE>().0.iter().map(|tile| top(tile));
            let tops = tops.collect::<Vec<_>>();
            plane_of.write(row * pitch * 4, &bytes_of(&own)).unwrap();
            let at = row * pitch + stride;
            plane_of.write(at * 4, &bytes_of(&tops)).unwrap();
            host.push(own);
        }
        let fault = on_card(&runner, &vec![0; 4 * rows]);
        let chosen = Chosen::room(&runner, rows);
        let choice = Choice {
            index: 0,
            entries: entry.va(),
            seen: SeatsSeen::OneSeat,
            sought: Sought::Rows {
                queries: 0,
                weights: 0,
            },
            scores: plane_of.va(),
            stride,
            visible: seen.va(),
            lists: chosen.listed(),
            parts: PAIR_PARTS,
            fault: fault.va(),
            rows,
        };
        let (_, select) = choice.packets(stride).unwrap();
        runner.submit(&[select]).unwrap();
        let faults = numbers(&mut runner, &fault, 4 * rows);
        assert_eq!(faults, vec![u32::from(kind == 5); rows], "kind {kind}");
        if kind == 5 {
            continue;
        }
        let read_back = |runner: &mut DispatchRunner, rank: usize| {
            let counts = numbers(runner, &chosen.counts[rank], rows * 4);
            (
                counts,
                numbers(runner, &chosen.lists[rank], rows * LIST_BYTES),
            )
        };
        let landed = [0, 1].map(|rank| read_back(&mut runner, rank));
        for (row, scores) in host.iter().enumerate() {
            let own = sparse_tests::choice(scores);
            for (rank, (own, (counts, lists))) in own.iter().zip(&landed).enumerate() {
                let what = format!("kind {kind}, {} positions, card {rank}", visible[row]);
                let shape = CacheBlock::of(rank, 2);
                let slots = own.iter().map(|&own| shape.slot(&blocks, own as usize));
                let slots = slots.collect::<Option<Vec<_>>>().unwrap();
                assert_eq!(counts[row] as usize, slots.len(), "{what}");
                let card = &lists[row * NANO_CHOSEN_POSITIONS..][..slots.len()];
                assert!(card == slots, "{what}: another list");
            }
        }
    }
}

/// One choice for rows that see so many positions each, and once more with a last row that is no number.
fn chosen_for(
    (runner, pooled, what): (&mut DispatchRunner, &Pooled, &str),
    [queries, weights]: [&[f32]; 2],
    (stride, each, coded): (usize, bool, bool),
    visible: &[usize],
) {
    let rows = visible.len();
    let last = *visible.iter().max().unwrap();
    let pitch = scored_words(stride);
    let on = [queries, weights].map(|words| on_card(runner, &bytes_of(words)));
    let room = rows + Sought::BEHIND;
    let asked = [
        plane(runner, room * INDEX_WORDS * 4),
        plane(runner, room * NANO_INDEX_HEADS * 4),
    ];
    let sought = if coded {
        Sought::Codes {
            codes: asked[0].va(),
            factors: asked[1].va(),
        }
    } else {
        Sought::Rows {
            queries: asked[0].va(),
            weights: on[1].va(),
        }
    };
    let words = visible.iter().map(|&seen| seen as u32).collect::<Vec<_>>();
    let seen = on_card(runner, &words_of(&words));
    let scores = plane(runner, rows * pitch * 4);
    let fault = on_card(runner, &vec![0; 4 * (rows + 1)]);
    let chosen = Chosen::room(runner, rows);
    let choice = Choice {
        index: pooled.index_va(),
        entries: pooled.entries.va(),
        seen: if each {
            SeatsSeen::SeatEach
        } else {
            SeatsSeen::OneSeat
        },
        sought,
        scores: scores.va(),
        stride,
        visible: seen.va(),
        lists: chosen.listed(),
        parts: pooled.parts,
        fault: fault.va(),
        rows,
    };
    let ask = sought.packet(on[0].va(), on[1].va(), rows).unwrap();
    let plan = |choice: &Choice| {
        let (mut plan, select) = choice.packets(last).unwrap();
        plan[1..]
            .iter_mut()
            .for_each(|packet| packet.barrier = false);
        plan.push(select);
        plan
    };
    runner.submit(&[ask]).unwrap();
    runner.submit(&plan(&choice)).unwrap();
    let scored = floats(&read(runner, &scores, rows * pitch * 4));
    let counts = [0, 1].map(|card| numbers(runner, &chosen.counts[card], rows * 4));
    let lists = [0, 1].map(|card| numbers(runner, &chosen.lists[card], rows * LIST_BYTES));
    for row in 0..rows {
        let what = format!("row {row} of {what}");
        let seat = if each { row } else { 0 };
        let query = &queries[row * INDEX_WORDS..][..INDEX_WORDS];
        let weights = &weights[row * NANO_INDEX_HEADS..][..NANO_INDEX_HEADS];
        let own = &scored[row * pitch..][..pitch];
        let card = &own[..visible[row]];
        if coded {
            let (codes, factors) = sparse_tests::sought(query, weights);
            for (at, &card) in card.iter().enumerate() {
                let (host, bound) = sparse_tests::matched(&codes, &factors, pooled.row(seat, at));
                let far = (f64::from(card) - host).abs();
                assert!(far <= bound, "{what}: position {at} is {card}, not {host}");
            }
        } else {
            let host = (0..visible[row])
                .map(|at| sparse_tests::score(query, weights, pooled.row(seat, at)))
                .collect::<Vec<_>>();
            same(&format!("scores of {what}"), card, &host);
        }
        for (tile, card) in card.as_chunks::<SCORE_TILE>().0.iter().enumerate() {
            let top = card.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
            assert_eq!(
                own[stride + tile].to_bits(),
                top.to_bits(),
                "tile {tile} of {what}"
            );
        }
        for (rank, host) in sparse_tests::choice(card).into_iter().enumerate() {
            let shape = pooled.parts[rank];
            let blocks = &pooled.lists[seat];
            let host = host
                .iter()
                .map(|&own| shape.slot(blocks, own as usize).unwrap())
                .collect::<Vec<_>>();
            assert_eq!(
                counts[rank][row] as usize,
                host.len(),
                "card {rank} of {what}"
            );
            let card = &lists[rank][row * NANO_CHOSEN_POSITIONS..][..host.len()];
            assert_eq!(card, &host[..], "card {rank} of {what}");
        }
    }
    let faults = numbers(runner, &fault, 4 * (rows + 1));
    assert_eq!(faults, vec![0; rows + 1], "{what}");
    // each row alone, over the plane of the first one
    for row in (0..rows).filter(|row| coded && (row % 5 == 1 || row + 1 == rows)) {
        let alone = Choice {
            entries: if each {
                pooled.entries.va() + (row * ENTRY_BYTES) as u64
            } else {
                pooled.entries.va()
            },
            sought: sought.behind(row),
            visible: past(seen.va(), row),
            rows: 1,
            ..choice
        };
        runner.submit(&plan(&alone)).unwrap();
        let own = floats(&read(runner, &scores, pitch * 4));
        let crowd = &scored[row * pitch..][..visible[row]];
        same(
            &format!("row {row} alone of {what}"),
            &own[..visible[row]],
            crowd,
        );
    }
    // a query that is no number: only the row's fault word says so, and only where its scores decide what it sees
    let mut poisoned = queries.to_vec();
    poisoned[(rows - 1) * INDEX_WORDS] = f32::NAN;
    let poisoned = on_card(runner, &bytes_of(&poisoned));
    let ask = sought.packet(poisoned.va(), on[1].va(), rows).unwrap();
    runner.submit(&[ask]).unwrap();
    runner.submit(&plan(&choice)).unwrap();
    let faults = numbers(runner, &fault, 4 * (rows + 1));
    let decided = visible[rows - 1] > NANO_CHOSEN_POSITIONS;
    let ill = (0..=rows).map(|row| u32::from(decided && row + 1 == rows));
    assert_eq!(faults, ill.collect::<Vec<_>>(), "{what}");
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
        let queries = queries.iter().enumerate().map(|(i, q)| {
            if (i / 256).is_multiple_of(5) {
                q * 400.
            } else {
                *q
            }
        });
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
            runs: None,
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
        // the runs of each row summed beside one another and joined on the card, for one row and for all of them
        for (first, count) in (0..rows).map(|row| (row, 1)).chain([(0, rows)]) {
            let longest = lengths[first..first + count]
                .iter()
                .copied()
                .max()
                .unwrap()
                .max(1);
            let parts = ListedAttention::parts(longest);
            let runs = plane(&runner, count * parts * ExpertSums::ROW_BYTES);
            let to = plane(&runner, count * ExpertSums::ROW_BYTES);
            let apart = ListedAttention {
                queries: past(attention.queries, first * QUERY_WORDS),
                listed: attention.listed.behind(first),
                to: ExpertSums {
                    values: to.va(),
                    ..attention.to
                },
                rows: count,
                longest,
                runs: Some(runs.va()),
                ..attention
            };
            let plan = apart.stages().unwrap();
            assert_eq!(plan.len(), 4);
            runner.submit(&plan).unwrap();
            let whole = floats(&read(&mut runner, &to, count * ExpertSums::ROW_BYTES));
            let what = format!("the runs of {count} lists from {first}");
            same(
                &what,
                &whole,
                &sums[first * QUERY_WORDS..][..count * QUERY_WORDS],
            );
        }
    }
}

/// Rows of a prompt over lists of no positions, of a few and of the most, by themselves and as one shared list: each within the
/// bound of its definition, and with the same bits alone and in any crowd.
#[test]
#[ignore = "runs on a card"]
fn a_weighed_row_lies_by_its_definition_and_keeps_its_bits() {
    let mut runner = runner();
    let mut noise = Noise(0x3e16);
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
    let own = [
        1, 0, 2048, 15, 16, 17, 31, 33, 127, 128, 129, 1023, 1024, 1025, 1500, 2047,
    ];
    for (lengths, shared) in [(&own[..], false), (&own[3..], true)] {
        let rows = lengths.len();
        // Dots as a model has them, of a few units, and peaks that stand out, whose other weights vanish.
        let queries = wide(&mut noise, rows * QUERY_WORDS);
        let queries = { queries.iter().enumerate() }.map(|(i, q)| {
            q * if (i / COLUMNS).is_multiple_of(5) {
                0.4
            } else {
                0.01
            }
        });
        let queries = queries.collect::<Vec<_>>();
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
        let tables = if shared { 1 } else { rows };
        let mut table = vec![u32::MAX; tables * NANO_CHOSEN_POSITIONS];
        for (row, list) in lists.iter().enumerate() {
            let at = row % tables * NANO_CHOSEN_POSITIONS;
            table[at..at + list.len()].copy_from_slice(list);
        }
        let counts = lengths.iter().map(|&count| count as u32);
        let on = [
            on_card(&runner, &bytes_of(&queries)),
            on_card(&runner, &words_of(&table)),
            on_card(&runner, &words_of(&counts.collect::<Vec<_>>())),
        ];
        let left = [
            rows * WEIGHT_BYTES,
            rows * ExpertSums::ROW_BYTES,
            rows * ExpertSums::MARK_BYTES,
        ]
        .map(|bytes| plane(&runner, bytes));
        let attention = WeighedAttention {
            asked: on[0].va(),
            home: (home[0].va(), home[1].va()),
            listed: Listed {
                lists: on[1].va(),
                stride: if shared { 0 } else { LIST_BYTES },
                counts: on[2].va(),
            },
            weights: left[0].va(),
            to: ExpertSums {
                values: left[1].va(),
                marks: left[2].va(),
            },
            rows,
        };
        let mut run = |attention: &WeighedAttention, rows: usize| {
            runner.submit(&attention.packets().unwrap()).unwrap();
            [
                floats(&read(&mut runner, &left[1], rows * ExpertSums::ROW_BYTES)),
                floats(&read(&mut runner, &left[2], rows * ExpertSums::MARK_BYTES)),
            ]
        };
        let [sums, marks] = run(&attention, rows);
        let mut worst = 0f64;
        for (row, list) in lists.iter().enumerate() {
            let query = &queries[row * QUERY_WORDS..][..QUERY_WORDS];
            let (host, host_marks) = sparse_tests::weighed(query, &keys, &values, list);
            let card = { marks[row * 2 * HEADS..][..2 * HEADS].iter() }
                .chain(&sums[row * QUERY_WORDS..][..QUERY_WORDS]);
            for (at, (&card, host)) in card.zip(host_marks.iter().chain(&host)).enumerate() {
                assert!(
                    host.holds(card),
                    "word {at} of a list of {}: {card} is not {host:?}",
                    list.len()
                );
                if host.bound > 0. && host.exact.is_finite() {
                    worst = worst.max((f64::from(card) - host.exact).abs() / host.bound);
                }
            }
        }
        println!("diagnostic: {rows} rows, shared {shared}: at most {worst:.3} of the bound");
        for row in 0..rows {
            let alone = WeighedAttention {
                asked: past(attention.asked, row * QUERY_WORDS),
                listed: attention.listed.behind(row),
                rows: 1,
                ..attention
            };
            let [own, own_marks] = run(&alone, 1);
            let what = format!("a list of {} alone", lengths[row]);
            same(&what, &own_marks, &marks[row * 2 * HEADS..][..2 * HEADS]);
            same(&what, &own, &sums[row * QUERY_WORDS..][..QUERY_WORDS]);
        }
        // a query that is no number leaves no mass, in its own head and row alone
        let mut poisoned = queries.clone();
        let (row, head) = (rows - 1, 5);
        poisoned[row * QUERY_WORDS + head * COLUMNS + 77] = f32::NAN;
        let poisoned = on_card(&runner, &bytes_of(&poisoned));
        let ill = WeighedAttention {
            asked: poisoned.va(),
            ..attention
        };
        runner.submit(&ill.packets().unwrap()).unwrap();
        let ill = floats(&read(&mut runner, &left[2], rows * ExpertSums::MARK_BYTES));
        for (at, (ill, well)) in ill.chunks(2).zip(marks.chunks(2)).enumerate() {
            if at == row * HEADS + head {
                assert!(ill[1].is_nan(), "a head without a number has a mass");
            } else {
                same("beside a head without a number", ill, well);
            }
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
        let index = some
            .iter()
            .copied()
            .cycle()
            .take(positions * NANO_INDEX_COLUMNS);
        let pooled = Pooled::of(&runner, &mut noise, index.collect(), 1, PAIR_PARTS);
        let queries = on_card(&runner, &bytes_of(&wide(&mut noise, rows * QUERY_WORDS)));
        let weights = on_card(
            &runner,
            &bytes_of(&wide(&mut noise, rows * NANO_INDEX_HEADS)),
        );
        let codes = plane(&runner, (rows + Sought::BEHIND) * INDEX_WORDS);
        let factors = plane(&runner, (rows + Sought::BEHIND) * NANO_INDEX_HEADS * 4);
        let visible = on_card(&runner, &words_of(&vec![positions as u32; rows]));
        let scores = plane(&runner, rows * scored_words(positions) * 4);
        let fault = on_card(&runner, &vec![0; 4 * rows]);
        let chosen = Chosen::room(&runner, rows);
        let exact = Sought::Rows {
            queries: queries.va(),
            weights: weights.va(),
        };
        let coded = Sought::Codes {
            codes: codes.va(),
            factors: factors.va(),
        };
        let ask = coded.packet(queries.va(), weights.va(), rows).unwrap();
        time(&mut runner, &format!("codes of {rows} rows"), &[ask]);
        for (kind, sought) in [("FP32", exact), ("E4M3", coded)] {
            // whole, and in choices of fewer rows, whose scores the card may keep near
            for abreast in [rows, 128, 64, 32] {
                if abreast > rows || (abreast < rows && positions < 32_768) {
                    continue;
                }
                let mut plan = Vec::new();
                let mut parts = [Vec::new(), Vec::new()];
                for first in (0..rows).step_by(abreast) {
                    let choice = Choice {
                        index: pooled.index_va(),
                        entries: pooled.entries.va(),
                        seen: SeatsSeen::OneSeat,
                        sought: sought.behind(first),
                        scores: scores.va(),
                        stride: positions,
                        visible: past(visible.va(), first),
                        lists: chosen.listed().map(|listed| listed.behind(first)),
                        parts: PAIR_PARTS,
                        fault: past(fault.va(), first),
                        rows: abreast,
                    };
                    let (scored, select) = choice.packets(positions).unwrap();
                    parts[0].extend(scored.clone());
                    parts[1].push(select.clone());
                    plan.extend(scored);
                    plan.push(select);
                }
                let what = format!("{rows} rows by {abreast} over {positions}, {kind}");
                time(&mut runner, &format!("scores of {what}"), &parts[0]);
                time(&mut runner, &format!("choice of {what}"), &parts[1][..1]);
                time(&mut runner, &format!("both of {what}"), &plan);
            }
        }
        // the lists name positions by the distance of the pool's blocks
        let (home, part) = (pooled.pool.va(), PAIR_PARTS[1]);
        let home =
            [part.keys(pooled.layer()), part.values(pooled.layer())].map(|at| home + at as u64);
        let left = [
            rows * DOT_BYTES,
            rows.max(16) * ExpertSums::ROW_BYTES,
            rows * ExpertSums::MARK_BYTES,
        ]
        .map(|bytes| plane(&runner, bytes));
        let runs = plane(&runner, 16 * ExpertSums::ROW_BYTES);
        let attention = ListedAttention {
            queries: queries.va(),
            home: (home[0], home[1]),
            listed: chosen.listed()[0],
            dots: left[0].va(),
            to: ExpertSums {
                values: left[1].va(),
                marks: left[2].va(),
            },
            rows,
            longest: NANO_CHOSEN_POSITIONS,
            runs: (rows == 1).then(|| runs.va()),
        };
        let on_unit = WeighedAttention {
            asked: attention.queries,
            home: attention.home,
            listed: attention.listed,
            weights: attention.dots,
            to: attention.to,
            rows,
        };
        let on_unit = on_unit.packets().unwrap();
        for (name, part) in [
            ("weights", &on_unit[..1]),
            ("sums", &on_unit[1..]),
            ("all", &on_unit[..]),
        ] {
            time(
                &mut runner,
                &format!("  the unit's {name} of {rows} rows"),
                part,
            );
        }
        let plan = attention.stages().unwrap();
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
