// =============================================================================
// File: routed_share_device_tests.rs
// Description: The routed engine's share programs on the card (OLMoE's split cache on a tensor group): a card's four or eight key heads, taken out of a whole normalized row by the column copy, attended by the share's prompt, decode and verify readers over a cache of its heads alone, bit for bit the whole program's answer for those heads.
// Example: cargo test -p tenta-backend-amd --release --lib routed_share_device_tests -- --ignored --test-threads=1 --nocapture
// =============================================================================

//! **A card of a split routed attention answers its heads as the whole card does, bit for bit**:
//!
//! - `CopyColumns` moves every row's window of columns, compact, and nothing else.
//! - `AttentionFlashMha128H4` and `..H8` answer each of their heads of a causal chunk as
//!   `AttentionFlashMha128` answers that head, from a query row of the card's heads and a cache row
//!   of its key heads.
//! - The decode and verify plans of `routed::routed_decode_attention` at a card's four or eight key
//!   heads (`AttentionDecodeMha128H4`, `..H8` and their rows forms) answer every head of every row as
//!   the sixteen-head plan answers it, at depths that cut a row into one, two and four slices.
//!
//! The query reaches each share program through the column copy from the whole row, as the pass
//! takes it ([`copy_columns_dispatch`]); the cache is laid out on the host as the share's append
//! writes it, the card's key heads of every position.

use super::routed::{RoutedDecodeAddresses, routed_decode_attention};
use super::*;
use crate::kernels::chunk::{RowVa, attention_split_scratch_bytes};
use crate::kernels::gemm::{half_bits, half_value};
use crate::kernels::qwen::{DispatchRunner, attention_flash_wide_arguments};
use crate::memory::MemoryBuffer;
use std::ops::Range;
use tenta_core_types::seat::BatchStream;

const HEADS: usize = 16;
const HEAD: usize = 128;
const ROW: usize = HEADS * HEAD;
const BLOCK: usize = 16;
const SEATS: usize = 4;
/// Positions a seat holds: past 1,024, so a decode row is cut into four slices.
const PAGES: usize = 100;
const MOST_ROWS: usize = 32;

/// A deterministic value in `[-1.96, 1.96]`, a function of the seed and the index only.
fn pseudo_random(seed: u64, index: usize) -> f32 {
    let mut value = seed
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(index as u64)
        .wrapping_mul(1_442_695_040_888_963_407);
    value ^= value >> 33;
    ((value % 2_003) as f32 - 1_001.0) / 512.0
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

fn differing(a: &[f32], b: &[f32]) -> usize {
    a.iter()
        .zip(b)
        .filter(|(x, y)| x.to_bits() != y.to_bits())
        .count()
}

/// The index of `seat`'s element `element` at `position`.
fn at(seat: usize, position: usize, element: usize) -> usize {
    (seat * PAGES * BLOCK + position) * ROW + element
}

fn key(seat: usize, position: usize, element: usize) -> f32 {
    half_value(half_bits(
        pseudo_random(0x7a1, at(seat, position, element)) * 0.4,
    ))
}

fn value(seat: usize, position: usize, element: usize) -> f32 {
    half_value(half_bits(pseudo_random(0x7a2, at(seat, position, element))))
}

fn query(seat: usize, position: usize, element: usize) -> f32 {
    pseudo_random(0x7a3, at(seat, position, element)) * 0.4
}

/// **Every seat's cache of key heads `heads`** (all sixteen, or a card's share), compact in a row of
/// `heads.len() × 128` elements; seat `s`'s page `i` is block `i * SEATS + s`, so a reader that
/// computes where a block ought to be reads another seat.
struct Pool {
    keys: MemoryBuffer,
    values: MemoryBuffer,
    table: MemoryBuffer,
}

impl Pool {
    fn open(runner: &DispatchRunner, heads: Range<usize>) -> Self {
        let row = heads.len() * HEAD;
        let first = heads.start * HEAD;
        let blocks = SEATS * PAGES;
        let mut keys = vec![0_u8; blocks * BLOCK * row * 2];
        let mut values = vec![0_u8; blocks * BLOCK * row * 2];
        let mut table = Vec::with_capacity(blocks * 4);
        for seat in 0..SEATS {
            for page in 0..PAGES {
                let block = page * SEATS + seat;
                table.extend_from_slice(&(block as u32).to_le_bytes());
                for slot in 0..BLOCK {
                    let position = page * BLOCK + slot;
                    let base = (block * BLOCK + slot) * row * 2;
                    for element in 0..row {
                        let offset = base + 2 * element;
                        keys[offset..offset + 2].copy_from_slice(
                            &half_bits(key(seat, position, first + element)).to_le_bytes(),
                        );
                        values[offset..offset + 2].copy_from_slice(
                            &half_bits(value(seat, position, first + element)).to_le_bytes(),
                        );
                    }
                }
            }
        }
        Self {
            keys: upload(runner, &keys),
            values: upload(runner, &values),
            table: upload(runner, &table),
        }
    }

    /// Seat `seat`'s row of the block table.
    fn row(&self, seat: usize) -> u64 {
        self.table.va() + (seat * PAGES * 4) as u64
    }
}

/// The whole query rows of `rows` (seat, position) on the card, and the card's own heads `heads` of
/// them taken by the column copy into `compact` (poisoned first), as the pass takes them.
fn queries(
    runner: &mut DispatchRunner,
    rows: &[(usize, usize)],
    heads: Range<usize>,
    compact: &mut MemoryBuffer,
) -> MemoryBuffer {
    let whole: Vec<f32> = rows
        .iter()
        .flat_map(|&(seat, position)| (0..ROW).map(move |element| query(seat, position, element)))
        .collect();
    let whole = upload(runner, &floats(&whole));
    let own_row = heads.len() * HEAD * 4;
    compact
        .write(0, &vec![0xff; compact.size()])
        .expect("poisoned");
    if heads.len() < HEADS {
        runner
            .submit(&[copy_columns_dispatch(
                (compact.va(), 0, rows.len()),
                whole.va() + (heads.start * HEAD * 4) as u64,
                rows.len(),
                (own_row, ROW * 4),
            )])
            .expect("the column copy runs");
    } else {
        runner
            .submit(&[copy_dispatch(
                compact.va(),
                whole.va(),
                rows.len() * ROW * 4,
                true,
            )])
            .expect("the copy runs");
    }
    whole
}

/// **The column copy moves every row's window, compact, and nothing past it**, the rows past its
/// split into the second destination from that destination's row zero (the pass's query rows,
/// then its key rows).
///
/// **Mutation caught:** a source or destination row stride swapped, a quad bound off by one (the
/// last quad of a window, or one past it), a row taken from the workgroup's neighbour, or a row
/// past the split written at its own row of the second destination (not that row less the split)
/// or into the first.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn the_column_copy_moves_a_window_of_every_row() {
    let mut runner = DispatchRunner::open_unprobed().expect("the card opens");
    let rows = 37;
    let source: Vec<f32> = (0..rows * ROW)
        .map(|index| pseudo_random(0x7b1, index))
        .collect();
    let input = upload(&runner, &floats(&source));
    for (key_heads, first) in [(4_usize, 0_usize), (4, 12), (8, 0), (8, 8), (8, 4)] {
        let own = key_heads * HEAD;
        let expected: Vec<f32> = (0..rows)
            .flat_map(|row| source[row * ROW + first * HEAD..][..own].to_vec())
            .collect();
        // every row into one destination, then the first 15 into one and the other 22 into another
        for split in [rows, 15] {
            let output = upload(&runner, &vec![0xff; (rows + 1) * own * 4]);
            let rest = upload(&runner, &vec![0xff; (rows + 1) * own * 4]);
            runner
                .submit(&[copy_columns_dispatch(
                    (output.va(), rest.va(), split),
                    input.va() + (first * HEAD * 4) as u64,
                    rows,
                    (own * 4, ROW * 4),
                )])
                .expect("the copy runs");
            let got = output.read_f32(0, (rows + 1) * own).expect("read");
            let other = rest.read_f32(0, (rows + 1) * own).expect("read");
            let tail = rows - split;
            assert_eq!(
                differing(&got[..split * own], &expected[..split * own]),
                0,
                "{key_heads} from {first}, split {split}"
            );
            assert_eq!(
                differing(&other[..tail * own], &expected[split * own..]),
                0,
                "{key_heads} from {first}, split {split}: the rows past it"
            );
            assert!(
                got[split * own..]
                    .iter()
                    .chain(&other[tail * own..])
                    .all(|value| value.to_bits() == u32::MAX),
                "a row past the copy was written"
            );
        }
    }
}

/// `program` over the causal chunk of `count` rows of seat 1 from `first`, its query the card's heads
/// `heads` through the column copy, its answer row-major at the heads' row.
fn prompt_on_card(
    runner: &mut DispatchRunner,
    pool: &Pool,
    program: Program,
    heads: Range<usize>,
    (first, count): (usize, usize),
) -> Vec<f32> {
    let row = heads.len() * HEAD;
    let mut compact = upload(runner, &vec![0; MOST_ROWS.max(count) * ROW * 4]);
    let rows: Vec<(usize, usize)> = (first..first + count)
        .map(|position| (1, position))
        .collect();
    let _whole = queries(runner, &rows, heads.clone(), &mut compact);
    let output = upload(runner, &vec![0xff; count * row * 4]);
    runner
        .submit(&[Dispatch {
            program,
            barrier: true,
            workgroups: (count.div_ceil(16) * heads.len()) as u32,
            arguments: attention_flash_wide_arguments(
                output.va(),
                compact.va(),
                pool.keys.va(),
                pool.values.va(),
                first,
                0,
                count,
                RowVa::flat(pool.row(1)),
            ),
        }])
        .expect("the prompt attention runs");
    output.read_f32(0, count * row).expect("read")
}

/// Heads `heads` of every row of `whole` (row-major, sixteen heads a row), compact.
fn columns_of(whole: &[f32], heads: &Range<usize>) -> Vec<f32> {
    whole
        .chunks(ROW)
        .flat_map(|row| row[heads.start * HEAD..heads.end * HEAD].to_vec())
        .collect()
}

/// **A card's share of the prompt attention answers its heads as the whole program does.**
///
/// Chunks of 37 from 21 (off a tile at both ends), 1 at 0 and 100 from 300 (a history behind a
/// table that is not the identity), for every card of a pair (eight key heads) and of a group of
/// four (four), every element bit for bit the sixteen-head program's.
///
/// **Mutation caught:** the share program's query or cache stride left at 2,048, its head count left
/// at sixteen (a card attending past its heads), or the column copy taking another card's heads.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn a_routed_prompt_share_answers_its_heads_as_the_whole_program() {
    let mut runner = DispatchRunner::open_unprobed().expect("the card opens");
    let whole_pool = Pool::open(&runner, 0..HEADS);
    for chunk in [(21_usize, 37_usize), (0, 1), (300, 100)] {
        let whole = prompt_on_card(
            &mut runner,
            &whole_pool,
            Program::AttentionFlashMha128,
            0..HEADS,
            chunk,
        );
        assert!(whole.iter().all(|value| value.is_finite()));
        for (key_heads, program) in [
            (8_usize, Program::AttentionFlashMha128H8),
            (4, Program::AttentionFlashMha128H4),
        ] {
            for first in (0..HEADS).step_by(key_heads) {
                let heads = first..first + key_heads;
                let pool = Pool::open(&runner, heads.clone());
                let share = prompt_on_card(&mut runner, &pool, program, heads.clone(), chunk);
                let wrong = differing(&share, &columns_of(&whole, &heads));
                println!("routed-share prompt chunk={chunk:?} heads={heads:?} differing={wrong}");
                assert_eq!(wrong, 0, "{chunk:?} {heads:?}");
            }
        }
    }
}

/// **The routed decode or verify plan over `streams`** at the card's heads `heads` (all sixteen, or
/// a share), its query taken by the column copy: every row's answer in stream order.
fn decode_on_card(
    runner: &mut DispatchRunner,
    pool: &Pool,
    heads: Range<usize>,
    streams: &[BatchStream],
    verify: bool,
) -> Vec<Vec<f32>> {
    let row = heads.len() * HEAD;
    let mut compact = upload(runner, &vec![0; MOST_ROWS * ROW * 4]);
    let rows: Vec<(usize, usize)> = streams
        .iter()
        .map(|stream| (stream.region as usize, stream.position as usize))
        .collect();
    let _whole = queries(runner, &rows, heads.clone(), &mut compact);
    let mut records = Vec::with_capacity(streams.len() * 16);
    for stream in streams {
        records.extend_from_slice(&stream.position.to_le_bytes());
        records.extend_from_slice(&stream.region.to_le_bytes());
        records.extend_from_slice(&pool.row(stream.region as usize).to_le_bytes());
    }
    let records = upload(runner, &records);
    let scratch = upload(
        runner,
        &vec![0; MOST_ROWS * attention_split_scratch_bytes(HEADS) as usize],
    );
    let answer = upload(runner, &vec![0xff; streams.len() * row * 4]);
    let plan = routed_decode_attention(
        streams,
        verify,
        RoutedDecodeAddresses {
            attended: answer.va(),
            query: compact.va(),
            keys: pool.keys.va(),
            values: pool.values.va(),
            scratch: scratch.va(),
            records: records.va(),
            key_heads: heads.len(),
        },
    )
    .expect("a plan");
    runner.submit(&plan).expect("the attention runs");
    let all = answer.read_f32(0, streams.len() * row).expect("read");
    all.chunks(row).map(<[f32]>::to_vec).collect()
}

fn stream(seat: usize, position: usize) -> BatchStream {
    BatchStream {
        position: position as u32,
        region: seat as u32,
    }
}

/// **A card's share of the decode and verify readers answers its heads as the whole plan does.**
///
/// A step of 8 rows of every seat at depths of one, two and four slices, and verify passes of 2, 8
/// and 32 rows (runs of 2, 4 and 8 a seat), each through the sixteen-head plan and through every
/// card's share of a pair and of a group of four, every element of every row bit for bit.
///
/// **Mutation caught:** a share remapped to the dense share program (four query heads a key head),
/// its head groups or scratch cut for sixteen heads, its cache row left at 2,048, or a verify run
/// folding another card's heads.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn a_routed_decode_share_answers_its_heads_as_the_whole_plan() {
    let mut runner = DispatchRunner::open_unprobed().expect("the card opens");
    let whole_pool = Pool::open(&runner, 0..HEADS);
    let step: Vec<BatchStream> = [
        (0, 0),
        (1, 15),
        (2, 300),
        (3, 700),
        (0, 1_500),
        (1, 1_020),
        (2, 16),
        (3, 1_100),
    ]
    .into_iter()
    .map(|(seat, position)| stream(seat, position))
    .collect();
    let verify = |count: usize, run: usize, firsts: &[usize]| -> Vec<BatchStream> {
        let mut rows = Vec::with_capacity(count);
        for (seat, first) in firsts.iter().enumerate() {
            for offset in 0..run {
                rows.push(stream(seat, first + offset));
            }
        }
        rows
    };
    let passes = [
        (step, false),
        (verify(2, 2, &[300]), true),
        (verify(8, 4, &[14, 1_020]), true),
        (verify(32, 8, &[0, 505, 1_100, 1_400]), true),
    ];
    for (streams, verifies) in &passes {
        let whole = decode_on_card(&mut runner, &whole_pool, 0..HEADS, streams, *verifies);
        assert!(whole.iter().flatten().all(|value| value.is_finite()));
        for key_heads in [8_usize, 4] {
            for first in (0..HEADS).step_by(key_heads) {
                let heads = first..first + key_heads;
                let pool = Pool::open(&runner, heads.clone());
                let share = decode_on_card(&mut runner, &pool, heads.clone(), streams, *verifies);
                let wrong: usize = share
                    .iter()
                    .zip(&whole)
                    .map(|(share, whole)| differing(share, &columns_of(whole, &heads)))
                    .sum();
                println!(
                    "routed-share decode rows={} verify={verifies} heads={heads:?} differing={wrong}",
                    streams.len()
                );
                assert_eq!(wrong, 0, "{} rows {heads:?}", streams.len());
            }
        }
    }
}
