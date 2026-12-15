// =============================================================================
// File: qwen4_qsa_device_tests.rs
// Description: Card tests of the qwen4exp sparse attention's indexer (ADR-0068 §9): the prep's turned queries, block
//              keys and ring against `tenta_schedule::qsa`'s host reference, the block scores bit for bit, and the
//              selection's masks bit for bit, over unfolded seat runs and a folded batched step, each over one card's
//              key block of seventeen rows of 512 and a tensor group's card's of eighteen rows of 256 (the same
//              programs, the layout from their arguments: ADR-0049 amendment of 2026-12-11).
// Example: cargo test -p tenta-backend-amd --features amd qwen4_qsa -- --ignored
// =============================================================================

use tenta_schedule::qsa;

use super::gemm::{half_bits, half_value};
use super::program::{Dispatch, Program};
use super::qwen::DispatchRunner;
use crate::memory::MemoryBuffer;

const WIDTH: usize = qsa::INDEX_WIDTH;
const QUERY: usize = qsa::INDEX_HEADS * WIDTH;
/// **A pool block's key bytes and where its block keys stand in them**: past its sixteen positions.
#[derive(Clone, Copy, Debug)]
struct KeyBlock {
    bytes: usize,
    keys_at: usize,
}

/// One card's key block: sixteen positions of a row of 512 halves (two key heads), then the row of its four block keys.
const WHOLE: KeyBlock = KeyBlock {
    bytes: 17 * 1_024,
    keys_at: 16 * 1_024,
};
/// **A tensor group's card's key block** (ADR-0049 amendment of 2026-12-11): sixteen positions of one key head's row of
/// 256, then the two rows its four block keys take. The indexer's programs read both from their arguments, so the same
/// programs answer the same bits over it.
const SHARE: KeyBlock = KeyBlock {
    bytes: 18 * 512,
    keys_at: 16 * 512,
};
const POOL_BLOCKS: usize = 96;
const THETA: f32 = 1.0e7;
const EPSILON: f32 = 1.0e-6;

fn value(seed: u64, index: usize) -> f32 {
    let mut x = seed
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(index as u64)
        .wrapping_mul(1_442_695_040_888_963_407);
    x ^= x >> 33;
    ((x % 2_003) as f32 - 1_001.0) / 256.0
}

fn upload(runner: &DispatchRunner, bytes: &[u8]) -> MemoryBuffer {
    let mut buffer = runner
        .allocate_device(bytes.len().max(4) as u64)
        .expect("a buffer");
    buffer.write(0, bytes).expect("written");
    buffer
}

fn floats(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

fn words(values: &[u32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

fn read_bytes(buffer: &MemoryBuffer, count: usize) -> Vec<u8> {
    let mut bytes = vec![0_u8; count];
    buffer.read(0, &mut bytes).expect("read");
    bytes
}

/// A table of the seat's pool blocks, strided so no block is its own index (entries far apart may share a block).
const TABLE_ENTRIES: usize = 8_448;
fn table(seat: usize) -> Vec<u32> {
    (0..TABLE_ENTRIES)
        .map(|entry| ((entry * 37 + seat * 11 + 5) % POOL_BLOCKS) as u32)
        .collect()
}

fn gains(seed: u64) -> Vec<f32> {
    (0..WIDTH)
        .map(|index| 1.0 + value(seed, index) / 64.0)
        .collect()
}

/// The host's turned query row at `position`.
fn host_queries(row: &[f32], gain: &[f32], position: usize) -> Vec<f32> {
    row.chunks(WIDTH)
        .flat_map(|head| {
            let mut head = qsa::norm(head, gain, EPSILON);
            qsa::rotate(&mut head, position, THETA);
            head
        })
        .collect()
}

fn close(got: f32, want: f32, bound: f32) -> bool {
    (got - want).abs() <= bound * (1.0 + want.abs())
}

/// The half-precision block key of block `block` in pool `layer`'s bytes.
fn stored_key(index: &[u8], table: &[u32], block: usize, key: KeyBlock) -> Vec<f32> {
    let at = ((table[block / 4] as usize) * key.bytes) + key.keys_at + (block % 4) * 256;
    index[at..at + 256]
        .chunks(2)
        .map(|pair| half_value(u16::from_le_bytes([pair[0], pair[1]])))
        .collect()
}

struct Prep<'a> {
    iq: &'a MemoryBuffer,
    ik: &'a MemoryBuffer,
    iqr: &'a MemoryBuffer,
    q_gain: &'a MemoryBuffer,
    k_gain: &'a MemoryBuffer,
    index: &'a MemoryBuffer,
    table: &'a MemoryBuffer,
    ring: &'a MemoryBuffer,
    turns: &'a MemoryBuffer,
    key: KeyBlock,
}

fn prep(
    p: &Prep<'_>,
    first: usize,
    seated: usize,
    mode: u64,
    rows: usize,
    fold: Option<(u64, u32)>,
) -> Dispatch {
    let mut arguments = vec![
        (0x00, p.iq.va()),
        (0x08, p.ik.va()),
        (0x10, p.iqr.va()),
        (0x18, p.q_gain.va()),
        (0x20, p.k_gain.va()),
        (0x28, p.index.va()),
        (0x30, p.table.va()),
        (0x38, p.ring.va()),
        (0x40, first as u64 | (seated as u64) << 32),
        (
            0x48,
            u64::from(EPSILON.to_bits()) | (p.key.keys_at as u64) << 32,
        ),
        (0x50, p.turns.va()),
        (0x58, mode | (p.key.bytes as u64) << 32),
    ];
    let mut workgroups = rows as u32;
    if let Some((tables, shift)) = fold {
        arguments.push((0x60, tables));
        arguments.push((0x68, u64::from(shift) | (rows as u64) << 32));
        workgroups = 1 << shift;
    }
    Dispatch {
        program: Program::QsaIndexPrep,
        barrier: true,
        workgroups,
        arguments,
    }
}

fn turn_bytes() -> Vec<u8> {
    qsa::turn_table(THETA)
        .iter()
        .flat_map(|(high, low)| [high.to_le_bytes(), low.to_le_bytes()].concat())
        .collect()
}

/// **The prep turns a seat's queries, closes its blocks and keeps its open block, as the host does.**
///
/// A run of 37 rows from position 2,402 (inside block 600, whose first two keys the ring holds): every row's turned
/// queries within 2e-5 of the host's `f64` rotary, every block the run closes within half precision of the host's
/// pooled key (the straddling block from the ring and the pass), and the ring after the second dispatch the run's
/// open block's raw keys exactly.
///
/// **Mutation caught:** a ring slot read for a position the pass holds, a pooled key not divided by four, a block's
/// slot or pool block from the wrong entry, a rotary at the row's position for a block key.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn qwen4_the_prep_turns_queries_and_closes_blocks() {
    for key in [WHOLE, SHARE] {
        prep_turns_queries_and_closes_blocks(key);
    }
}

fn prep_turns_queries_and_closes_blocks(key: KeyBlock) {
    let mut runner = DispatchRunner::open_unprobed().expect("the card opens");
    let (first, rows) = (2_402, 37);
    let iq: Vec<f32> = (0..rows * QUERY).map(|i| value(11, i)).collect();
    let ik: Vec<f32> = (0..rows * WIDTH).map(|i| value(12, i)).collect();
    let ring: Vec<f32> = (0..4 * WIDTH).map(|i| value(13, i)).collect();
    let (q_gain, k_gain) = (gains(14), gains(15));
    let table = table(0);
    let buffers = (
        upload(&runner, &floats(&iq)),
        upload(&runner, &floats(&ik)),
        upload(&runner, &vec![0xa5; rows * QUERY * 4]),
        upload(&runner, &floats(&q_gain)),
        upload(&runner, &floats(&k_gain)),
        upload(&runner, &vec![0; POOL_BLOCKS * key.bytes]),
        upload(&runner, &words(&table)),
        upload(&runner, &floats(&ring)),
        upload(&runner, &turn_bytes()),
    );
    let p = Prep {
        iq: &buffers.0,
        ik: &buffers.1,
        iqr: &buffers.2,
        q_gain: &buffers.3,
        k_gain: &buffers.4,
        index: &buffers.5,
        table: &buffers.6,
        ring: &buffers.7,
        turns: &buffers.8,
        key,
    };
    runner
        .submit(&[
            prep(&p, first, rows, 1, rows, None),
            prep(&p, first, rows, 2, rows, None),
        ])
        .expect("the prep runs");
    let got = p.iqr.read_f32(0, rows * QUERY).expect("read");
    let mut worst = 0.0_f32;
    for row in 0..rows {
        let want = host_queries(&iq[row * QUERY..(row + 1) * QUERY], &q_gain, first + row);
        for (index, (g, w)) in got[row * QUERY..].iter().zip(&want).enumerate() {
            worst = worst.max((g - w).abs());
            assert!(
                close(*g, *w, 2e-5),
                "row {row} element {index}: {g} against {w}"
            );
        }
    }
    let index = read_bytes(p.index, POOL_BLOCKS * key.bytes);
    let raw = |position: usize| -> &[f32] {
        if position >= first {
            &ik[(position - first) * WIDTH..(position - first + 1) * WIDTH]
        } else {
            &ring[(position % 4) * WIDTH..(position % 4 + 1) * WIDTH]
        }
    };
    let last = first + rows - 1;
    let mut closed = 0;
    for block in first / 4..=last / 4 {
        if 4 * block + 3 > last {
            continue;
        }
        let want = qsa::block_key(
            [
                raw(4 * block),
                raw(4 * block + 1),
                raw(4 * block + 2),
                raw(4 * block + 3),
            ],
            &k_gain,
            EPSILON,
            block,
            THETA,
        );
        let got = stored_key(&index, &table, block, key);
        for (element, (g, w)) in got.iter().zip(&want).enumerate() {
            let w = half_value(half_bits(*w));
            assert!(
                close(*g, w, 2e-3),
                "block {block} element {element}: {g} against {w}"
            );
        }
        closed += 1;
    }
    assert_eq!(closed, 9);
    let rings = p.ring.read_f32(0, 4 * WIDTH).expect("read");
    for position in (last / 4) * 4..=last {
        assert_eq!(
            &rings[(position % 4) * WIDTH..(position % 4 + 1) * WIDTH],
            raw(position),
            "the ring's slot of position {position}"
        );
    }
    eprintln!("qwen4 qsa prep {key:?}: worst query error {worst:e}, {closed} blocks closed");
}

/// **A folded step's rows each prep at their own seat**: three seats, one row each (one closing its block from the
/// ring, two keeping their keys in their rings), the step's index table moving the position, the table row, the
/// ring and the row; every answer the unfolded single row's.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn qwen4_a_folded_step_preps_each_seat() {
    for key in [WHOLE, SHARE] {
        folded_step_preps_each_seat(key);
    }
}

fn folded_step_preps_each_seat(key: KeyBlock) {
    let mut runner = DispatchRunner::open_unprobed().expect("the card opens");
    let positions = [3_003_usize, 5_000, 2_601];
    let rows = positions.len();
    let iq: Vec<f32> = (0..rows * QUERY).map(|i| value(21, i)).collect();
    let ik: Vec<f32> = (0..rows * WIDTH).map(|i| value(22, i)).collect();
    let rings: Vec<f32> = (0..rows * 4 * WIDTH).map(|i| value(23, i)).collect();
    let (q_gain, k_gain) = (gains(24), gains(25));
    let tables: Vec<u32> = (0..rows).flat_map(table).collect();
    let table_row = TABLE_ENTRIES * 4;
    let mut entries = vec![0_u8; rows * 128];
    for row in 0..rows {
        let slots = [
            (positions[row] as u64).wrapping_sub(positions[0] as u64),
            (row * table_row) as u64,
            (row * 4 * WIDTH * 4) as u64,
            row as u64,
        ];
        for (slot, delta) in slots.iter().enumerate() {
            entries[row * 128 + slot * 8..row * 128 + slot * 8 + 8]
                .copy_from_slice(&delta.to_le_bytes());
        }
    }
    let buffers = (
        upload(&runner, &floats(&iq)),
        upload(&runner, &floats(&ik)),
        upload(&runner, &vec![0xa5; rows * QUERY * 4]),
        upload(&runner, &floats(&q_gain)),
        upload(&runner, &floats(&k_gain)),
        upload(&runner, &vec![0; POOL_BLOCKS * key.bytes]),
        upload(&runner, &words(&tables)),
        upload(&runner, &floats(&rings)),
        upload(&runner, &turn_bytes()),
        upload(&runner, &entries),
    );
    let p = Prep {
        iq: &buffers.0,
        ik: &buffers.1,
        iqr: &buffers.2,
        q_gain: &buffers.3,
        k_gain: &buffers.4,
        index: &buffers.5,
        table: &buffers.6,
        ring: &buffers.7,
        turns: &buffers.8,
        key,
    };
    runner
        .submit(&[prep(
            &p,
            positions[0],
            1,
            3,
            rows,
            Some((buffers.9.va(), 2)),
        )])
        .expect("the folded prep runs");
    let got = p.iqr.read_f32(0, rows * QUERY).expect("read");
    for (row, position) in positions.iter().enumerate() {
        let want = host_queries(&iq[row * QUERY..(row + 1) * QUERY], &q_gain, *position);
        for (g, w) in got[row * QUERY..(row + 1) * QUERY].iter().zip(&want) {
            assert!(close(*g, *w, 2e-5), "row {row}: {g} against {w}");
        }
    }
    let index = read_bytes(p.index, POOL_BLOCKS * key.bytes);
    let ring =
        |row: usize, slot: usize| &rings[(row * 4 + slot) * WIDTH..(row * 4 + slot + 1) * WIDTH];
    // row 0 at 3,003 closes block 750 from its ring's three slots and its own key
    let own = &ik[..WIDTH];
    let want = qsa::block_key(
        [ring(0, 0), ring(0, 1), ring(0, 2), own],
        &k_gain,
        EPSILON,
        750,
        THETA,
    );
    let got_key = stored_key(&index, &tables[..TABLE_ENTRIES], 750, key);
    for (g, w) in got_key.iter().zip(&want) {
        assert!(
            close(*g, half_value(half_bits(*w)), 2e-3),
            "{g} against {w}"
        );
    }
    let got_rings = p.ring.read_f32(0, rows * 4 * WIDTH).expect("read");
    for (row, position) in positions.iter().enumerate().skip(1) {
        let slot = position % 4;
        assert_eq!(
            &got_rings[(row * 4 + slot) * WIDTH..(row * 4 + slot + 1) * WIDTH],
            &ik[row * WIDTH..(row + 1) * WIDTH],
            "row {row}'s ring slot"
        );
    }
}

/// A seat's index layer holding the keys of `blocks` blocks (seed `seed`), and its turned queries for `rows` rows.
fn score_inputs(
    rows: usize,
    blocks: usize,
    seed: u64,
    key: KeyBlock,
) -> (Vec<f32>, Vec<u32>, Vec<u8>) {
    let queries: Vec<f32> = (0..rows * QUERY).map(|i| value(seed, i) / 8.0).collect();
    let table = table(1);
    let mut index = vec![0_u8; POOL_BLOCKS * key.bytes];
    for block in 0..blocks {
        let at = ((table[block / 4] as usize) * key.bytes) + key.keys_at + (block % 4) * 256;
        for element in 0..WIDTH {
            let bits = half_bits(value(seed + 1 + block as u64, element) / 4.0);
            index[at + 2 * element..at + 2 * element + 2].copy_from_slice(&bits.to_le_bytes());
        }
    }
    (queries, table, index)
}

/// The score dispatch of `rows` rows of one seat from `first`, their scores `stride` a row.
fn score_dispatch(
    buffers: [&MemoryBuffer; 4],
    first: usize,
    rows: usize,
    stride: usize,
    key: KeyBlock,
) -> Dispatch {
    let [iqr, index, table, scores] = buffers;
    let chunks = ((first + rows) / 4).div_ceil(256);
    Dispatch {
        program: Program::QsaIndexScores,
        barrier: true,
        workgroups: (rows.div_ceil(16) * chunks) as u32,
        arguments: vec![
            (0x00, iqr.va()),
            (0x08, index.va()),
            (0x10, table.va()),
            (0x18, scores.va()),
            (0x20, first as u64 | (rows as u64) << 32),
            (0x28, stride as u64 | (key.keys_at as u64) << 32),
            (0x30, chunks as u64 | (key.bytes as u64) << 32),
        ],
    }
}

/// Every score of `rows` rows from `first` against the host's `qsa::score` bit for bit, and nothing written past the
/// blocks a row sees.
fn scores_answer_the_host(first: usize, rows: usize, stride: usize, seed: u64) {
    for key in [WHOLE, SHARE] {
        scores_answer_the_host_over(first, rows, stride, seed, key);
    }
}

fn scores_answer_the_host_over(first: usize, rows: usize, stride: usize, seed: u64, key: KeyBlock) {
    let mut runner = DispatchRunner::open_unprobed().expect("the card opens");
    let blocks = (first + rows) / 4;
    let (queries, table, index) = score_inputs(rows, blocks, seed, key);
    let iqr = upload(&runner, &floats(&queries));
    let index_buffer = upload(&runner, &index);
    let table_buffer = upload(&runner, &words(&table));
    let scores = upload(&runner, &vec![0xa5; rows * stride * 4]);
    runner
        .submit(&[score_dispatch(
            [&iqr, &index_buffer, &table_buffer, &scores],
            first,
            rows,
            stride,
            key,
        )])
        .expect("the scores run");
    let got = scores.read_f32(0, rows * stride).expect("read");
    let keys: Vec<Vec<f32>> = (0..blocks)
        .map(|block| stored_key(&index, &table, block, key))
        .collect();
    for row in 0..rows {
        let seen = qsa::visible_blocks(first + row);
        for block in 0..stride {
            let g = got[row * stride + block];
            if block < seen {
                let want = qsa::score(&queries[row * QUERY..(row + 1) * QUERY], &keys[block]);
                assert_eq!(
                    g.to_bits(),
                    want.to_bits(),
                    "row {row} block {block}: {g} against {want}"
                );
            } else {
                assert_eq!(
                    g.to_bits(),
                    0xa5a5_a5a5,
                    "row {row} block {block} was written"
                );
            }
        }
    }
}

/// **Every score is the host's bit for bit**: forty rows of one seat from position 2,700 (tiles of sixteen, three
/// chunks of 256 blocks), each over the blocks it sees, and nothing written past them.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn qwen4_the_scores_answer_the_host_bit_for_bit() {
    scores_answer_the_host(2_700, 40, 800, 31);
}

/// **Deep rows score as the host does**: 41 rows from position 32,750 (8,197 blocks, 33 chunks the last of five blocks,
/// two whole tiles of sixteen and one of nine, whose last row is scored without a second), bit for bit.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn qwen4_deep_scores_answer_the_host_bit_for_bit() {
    scores_answer_the_host(32_750, 41, 8_224, 51);
}

/// **Diagnostic, not a gate**: the scores of a 256-row prompt chunk at about 4K, 16K and 32K positions, the mean of
/// twenty back-to-back dispatches.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock; a diagnostic timing"]
fn qwen4_scores_timing_diagnostic() {
    let mut runner = DispatchRunner::open_unprobed().expect("the card opens");
    let rows = 256;
    for depth in [4_096_usize, 16_384, 32_768] {
        let first = depth - rows;
        let blocks = depth / 4;
        let stride = blocks.next_multiple_of(32);
        let (queries, table, index) = score_inputs(rows, blocks, 61, WHOLE);
        let iqr = upload(&runner, &floats(&queries));
        let index_buffer = upload(&runner, &index);
        let table_buffer = upload(&runner, &words(&table));
        let scores = upload(&runner, &vec![0; rows * stride * 4]);
        let one = score_dispatch(
            [&iqr, &index_buffer, &table_buffer, &scores],
            first,
            rows,
            stride,
            WHOLE,
        );
        runner.submit(std::slice::from_ref(&one)).expect("warm");
        let runs = 20;
        let plan: Vec<Dispatch> = (0..runs).map(|_| one.clone()).collect();
        let mut best = f64::MAX;
        for _ in 0..3 {
            let elapsed = runner.submit(&plan).expect("the scores run");
            best = best.min(elapsed.as_secs_f64() * 1e3 / runs as f64);
        }
        eprintln!(
            "qwen4 qsa scores (diagnostic): 256 rows at {depth} positions {best:.4} ms a dispatch"
        );
    }
}

/// **Every mask is the host's bit for bit**: rows at the dense length and past it up to the longest window's last row,
/// with ties at the threshold, NaN and negative scores, over a stride wider than any row's blocks (its tail words zero).
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn qwen4_the_selection_answers_the_host_bit_for_bit() {
    let mut runner = DispatchRunner::open_unprobed().expect("the card opens");
    // (past 32,768 positions a thread of the selection holds more than one strided key; 131,071 is the last row of the
    // longest window, every one of its 32 keys)
    let positions: Vec<usize> = vec![
        10, 2_049, 2_050, 2_051, 2_400, 3_003, 7_777, 20_001, 40_000, 100_003, 131_071,
    ];
    let stride = 32_768_usize;
    let words_per_row = qsa::mask_words(stride);
    let mut scores = vec![0.0_f32; positions.len() * stride];
    for (row, slot) in scores.chunks_mut(stride).enumerate() {
        for (block, score) in slot.iter_mut().enumerate() {
            *score = match (block * 7 + row) % 23 {
                0 => f32::NAN,
                1 => -0.0,
                2..=9 => ((block % 5) as f32) * 0.5,
                _ => value(41 + row as u64, block),
            };
        }
    }
    let scores_buffer = upload(&runner, &floats(&scores));
    let masks = upload(&runner, &vec![0xa5; positions.len() * words_per_row * 4]);
    let mut dispatches = Vec::new();
    for (row, position) in positions.iter().enumerate() {
        dispatches.push(Dispatch {
            program: Program::QsaIndexSelect,
            barrier: false,
            workgroups: 1,
            arguments: vec![
                (0x00, scores_buffer.va() + (row * stride * 4) as u64),
                (0x08, masks.va() + (row * words_per_row * 4) as u64),
                (0x10, *position as u64 | 1 << 32),
                (0x18, stride as u64 | (words_per_row as u64) << 32),
            ],
        });
    }
    runner.submit(&dispatches).expect("the selection runs");
    let got = read_bytes(&masks, positions.len() * words_per_row * 4);
    for (row, position) in positions.iter().enumerate() {
        let seen = qsa::visible_blocks(*position).min(stride);
        let mut want = qsa::select_words(&scores[row * stride..row * stride + seen], *position);
        want.resize(words_per_row, 0);
        let got: Vec<u32> = got[row * words_per_row * 4..(row + 1) * words_per_row * 4]
            .chunks(4)
            .map(|word| u32::from_le_bytes([word[0], word[1], word[2], word[3]]))
            .collect();
        let set: u32 = got.iter().map(|word| word.count_ones()).sum();
        assert_eq!(got, want, "row {row} at {position} ({set} set)");
    }
}

/// **One decode row's index path timed** (a diagnostic, never a gate): the prep's two dispatches (queries and closing
/// block, then the ring) at 2,047, 8,191, 32,767 and 131,071 positions, and past the dense length the scores over the
/// row's blocks and the selection of its 512. Ten of each (the model's full-attention layers) in one submission, best of
/// five; prints a dispatch's microseconds.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock; a diagnostic"]
fn qwen4_decode_index_path_timed() {
    const LAYERS: usize = 10;
    let mut runner = DispatchRunner::open_unprobed().expect("the card opens");
    let timed = |runner: &mut DispatchRunner, plan: &[Dispatch], each: usize| {
        runner.submit(plan).expect("warm");
        let mut best = f64::MAX;
        for _ in 0..5 {
            let took = runner.submit(plan).expect("the dispatches run");
            best = best.min(took.as_secs_f64() / each as f64);
        }
        best * 1e6
    };
    let key = WHOLE;
    for positions in [2_048_usize, 8_192, 32_768, 131_072] {
        let first = positions - 1;
        let iq: Vec<f32> = (0..QUERY).map(|i| value(21, i)).collect();
        let ik: Vec<f32> = (0..WIDTH).map(|i| value(22, i)).collect();
        let ring: Vec<f32> = (0..4 * WIDTH).map(|i| value(23, i)).collect();
        let (q_gain, k_gain) = (gains(24), gains(25));
        let table = table(0);
        let buffers = (
            upload(&runner, &floats(&iq)),
            upload(&runner, &floats(&ik)),
            upload(&runner, &vec![0; QUERY * 4]),
            upload(&runner, &floats(&q_gain)),
            upload(&runner, &floats(&k_gain)),
            upload(&runner, &vec![0; POOL_BLOCKS * key.bytes]),
            upload(&runner, &words(&table)),
            upload(&runner, &floats(&ring)),
            upload(&runner, &turn_bytes()),
        );
        let p = Prep {
            iq: &buffers.0,
            ik: &buffers.1,
            iqr: &buffers.2,
            q_gain: &buffers.3,
            k_gain: &buffers.4,
            index: &buffers.5,
            table: &buffers.6,
            ring: &buffers.7,
            turns: &buffers.8,
            key,
        };
        let plan: Vec<Dispatch> = (0..LAYERS)
            .flat_map(|_| {
                [
                    prep(&p, first, 1, 1, 1, None),
                    prep(&p, first, 1, 2, 1, None),
                ]
            })
            .collect();
        let us = timed(&mut runner, &plan, LAYERS);
        println!("qwen4_decode_index prep_pair positions={positions} us_each={us:.2}");
        if first <= 2_050 {
            continue;
        }
        let blocks = positions / 4;
        let stride = blocks.next_multiple_of(32);
        let (queries, table, index) = score_inputs(1, blocks, 61, key);
        let iqr = upload(&runner, &floats(&queries));
        let index_buffer = upload(&runner, &index);
        let table_buffer = upload(&runner, &words(&table));
        let scores = upload(&runner, &vec![0; stride * 4]);
        let one = score_dispatch(
            [&iqr, &index_buffer, &table_buffer, &scores],
            first,
            1,
            stride,
            key,
        );
        let plan: Vec<Dispatch> = (0..LAYERS).map(|_| one.clone()).collect();
        let us = timed(&mut runner, &plan, LAYERS);
        println!("qwen4_decode_index scores positions={positions} us_each={us:.2}");
        let words_per_row = qsa::mask_words(stride);
        let masks = upload(&runner, &vec![0; words_per_row * 4]);
        let select = Dispatch {
            program: Program::QsaIndexSelect,
            barrier: true,
            workgroups: 1,
            arguments: vec![
                (0x00, scores.va()),
                (0x08, masks.va()),
                (0x10, first as u64 | 1 << 32),
                (0x18, stride as u64 | (words_per_row as u64) << 32),
            ],
        };
        let plan: Vec<Dispatch> = (0..LAYERS).map(|_| select.clone()).collect();
        let us = timed(&mut runner, &plan, LAYERS);
        println!("qwen4_decode_index select positions={positions} us_each={us:.2}");
    }
}
