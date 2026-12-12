// =============================================================================
// File: small_share_device_tests.rs
// Description: Qwen3.5's small hybrids' share programs on the card (their split cache on a tensor group): a card's two or one key heads of 256 and the eight or four query heads that read them, attended by the share's prompt reader over a cache of its key heads alone, bit for bit the whole programs' answer for those heads.
// Example: cargo test -p tenta-backend-amd --release --lib small_share_device_tests -- --ignored --test-threads=1 --nocapture
// =============================================================================

//! **A card of a small hybrid's split attention answers its heads as the whole card does, bit for bit**:
//! `AttentionFlashWideQ8` (two key heads, the 4B on a pair) and `AttentionFlashWideQ4` (one key head) answer each of
//! their query heads of a causal chunk as `AttentionFlashWideQ16` (the 4B's sixteen heads over four) answers that head,
//! from a query row of the card's query heads and a cache row of its key heads, compact; and `AttentionFlashWideQ4`
//! answers a key head of the 0.8B's `AttentionFlashWideQ8` as that program does. The cache is laid out on the host as the share's append writes it, the card's key heads of every
//! position; the query is the card's own heads of the whole row, as its own projection writes them.

use super::*;
use crate::kernels::chunk::RowVa;
use crate::kernels::gemm::{half_bits, half_value};
use crate::kernels::qwen::{DispatchRunner, attention_flash_wide_arguments};
use crate::memory::MemoryBuffer;
use std::ops::Range;

const QUERY_HEADS: usize = 16;
const KEY_HEADS: usize = 4;
const GROUP: usize = QUERY_HEADS / KEY_HEADS;
const HEAD: usize = 256;
const QUERY_ROW: usize = QUERY_HEADS * HEAD;
const KEY_ROW: usize = KEY_HEADS * HEAD;
const BLOCK: usize = 16;
const SEATS: usize = 3;
const PAGES: usize = 30;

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

fn cached(seed: u64, seat: usize, position: usize, element: usize, scale: f32) -> f32 {
    half_value(half_bits(
        pseudo_random(seed, (seat * PAGES * BLOCK + position) * KEY_ROW + element) * scale,
    ))
}

fn query(position: usize, element: usize) -> f32 {
    pseudo_random(0x8a3, position * QUERY_ROW + element) * 0.4
}

/// **Every seat's cache of key heads `heads`** (all four, or a card's share), compact in a row of `heads.len() × 256`
/// elements; seat `s`'s page `i` is block `i * SEATS + s`, so a reader that computes where a block ought to be reads
/// another seat.
struct Pool {
    keys: MemoryBuffer,
    values: MemoryBuffer,
    table: MemoryBuffer,
}

impl Pool {
    fn open(runner: &DispatchRunner, heads: &Range<usize>) -> Self {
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
                        let at = first + element;
                        keys[offset..offset + 2].copy_from_slice(
                            &half_bits(cached(0x8a1, seat, position, at, 0.4)).to_le_bytes(),
                        );
                        values[offset..offset + 2].copy_from_slice(
                            &half_bits(cached(0x8a2, seat, position, at, 1.0)).to_le_bytes(),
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

/// `program` over the causal chunk of `count` rows of seat 1 from `first`, its query the query heads that read key
/// heads `heads`, compact, its answer row-major at those query heads' row.
fn prompt_on_card(
    runner: &mut DispatchRunner,
    pool: &Pool,
    program: Program,
    heads: &Range<usize>,
    (first, count): (usize, usize),
) -> Vec<f32> {
    let queries = heads.start * GROUP..heads.end * GROUP;
    let row = queries.len() * HEAD;
    let compact: Vec<f32> = (first..first + count)
        .flat_map(|position| {
            (queries.start * HEAD..queries.end * HEAD).map(move |element| query(position, element))
        })
        .collect();
    let compact = upload(runner, &floats(&compact));
    let output = upload(runner, &vec![0xff; count * row * 4]);
    runner
        .submit(&[Dispatch {
            program,
            barrier: true,
            workgroups: (count.div_ceil(16) * queries.len() / program.heads_per_workgroup()) as u32,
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

/// The query heads that read key heads `heads` of every row of `whole` (row-major, `whole_heads` query heads a row),
/// compact.
fn columns_of(whole: &[f32], whole_heads: usize, heads: &Range<usize>) -> Vec<f32> {
    whole
        .chunks(whole_heads * HEAD)
        .flat_map(|row| row[heads.start * GROUP * HEAD..heads.end * GROUP * HEAD].to_vec())
        .collect()
}

/// **A card's share of a small hybrid's prompt attention answers its heads as the whole program does.**
///
/// Chunks of 37 from 21 (off a tile at both ends), 1 at 0 and 100 from 300 (a history behind a table that is not the
/// identity), for every card of the 4B on a pair (two key heads) and on four cards (one), every element bit for bit
/// the sixteen-head program's; and for every card of the 0.8B on a pair (one key head of two), bit for bit the
/// eight-head program's.
///
/// **Mutation caught:** the share program's query stride left at the whole program's or its cache stride at the whole
/// row's, its head count left at the whole program's (a card attending past its heads), or its group of query heads a
/// key head changed.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn a_small_prompt_share_answers_its_heads_as_the_whole_program() {
    let mut runner = DispatchRunner::open_unprobed().expect("the card opens");
    // (the whole program, its key heads) and the shares of it
    let wholes = [
        (
            Program::AttentionFlashWideQ16,
            0..KEY_HEADS,
            &[
                (2_usize, Program::AttentionFlashWideQ8),
                (1, Program::AttentionFlashWideQ4),
            ][..],
        ),
        (
            Program::AttentionFlashWideQ8,
            0..2,
            &[(1_usize, Program::AttentionFlashWideQ4)][..],
        ),
    ];
    for (whole_program, every, shares) in wholes {
        let whole_pool = Pool::open(&runner, &every);
        for chunk in [(21_usize, 37_usize), (0, 1), (300, 100)] {
            let whole = prompt_on_card(&mut runner, &whole_pool, whole_program, &every, chunk);
            assert!(whole.iter().all(|value| value.is_finite()));
            for &(key_heads, program) in shares {
                for first in every.clone().step_by(key_heads) {
                    let heads = first..first + key_heads;
                    let pool = Pool::open(&runner, &heads);
                    let share = prompt_on_card(&mut runner, &pool, program, &heads, chunk);
                    let wrong = differing(&share, &columns_of(&whole, every.len() * GROUP, &heads));
                    println!(
                        "small-share prompt whole={whole_program:?} chunk={chunk:?} heads={heads:?} differing={wrong}"
                    );
                    assert_eq!(wrong, 0, "{whole_program:?} {chunk:?} {heads:?}");
                }
            }
        }
    }
}
