// =============================================================================
// File: routed_attention_device_tests.rs
// Description: The routed engine's attention programs on the card (OLMoE geometry, ADR-0066 amendment of 2026-11-05): the prompt attention of sixteen heads of 128 over sixteen key heads at a cache row of 2,048, the batched cache append at that row and the whole-vector query and key norm, each against a host reference over random data and each row's bits alone against the same row inside a pass of 2, 8 and 32 rows.
// Example: cargo test -p tenta-backend-amd --features amd --lib routed_attention -- --ignored --nocapture
// =============================================================================

//! **What the routed engine's attention programs promise, one program at a time** (design note
//! slice S5), before any engine chains them:
//!
//! - `AttentionFlashMha128` answers a causal chunk within `5e-3` of a binary64 softmax over the
//!   same half-precision keys, values and query — the tolerance `examples/qwen3-ops.rs` holds
//!   `AttentionFlashH128` to, whose program this is at one query head a key head — over a paged
//!   cache whose block table is not the identity. It is not bit-exact against the host: the
//!   program's sums are the matrix unit's. **A row's bits are its own**: the row of position `p`
//!   alone, in a chunk of 2, 8 and 32 rows and at several places of a 16-row tile, is the same bits.
//! - `KvAppendBatched2048` writes every element as its round-to-nearest-even half, bit for bit, to
//!   the block and slot the table names, and touches no other byte.
//! - `RmsRow` at a width of 2,048 (the whole projected query and key, ADR-0066 §1: OLMoE's norm is
//!   over the whole vector, not a head) is within `1e-5` relative of a binary64 reference — its
//!   reduction order is the kernel's — and a row's bits are the same alone and among 2, 8 and 32.

use super::chunk::RowVa;
use super::gemm::{half_bits, half_value};
use super::program::{Dispatch, Program};
use super::qwen::{
    DispatchRunner, attention_flash_wide_arguments, kv_append_arguments, norm_arguments,
};
use crate::memory::MemoryBuffer;

const HEADS: usize = 16;
const HEAD: usize = 128;
/// The cache row, every key head of a position: also the query row (one query head a key head).
const ROW: usize = HEADS * HEAD;
const BLOCK: usize = 16;
/// The tolerance `AttentionFlashH128` is held to (`examples/qwen3-ops.rs`).
const ATTENTION_TOLERANCE: f64 = 5e-3;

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

fn halves(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| half_bits(*value).to_le_bytes())
        .collect()
}

/// A block table that is not the identity: entry `i` of `blocks` names block `blocks - 1 - i`.
fn reversed_table(blocks: usize) -> Vec<u32> {
    (0..blocks)
        .map(|entry| (blocks - 1 - entry) as u32)
        .collect()
}

fn table_bytes(table: &[u32]) -> Vec<u8> {
    table.iter().flat_map(|entry| entry.to_le_bytes()).collect()
}

/// The paged cache of `positions` positions, as the block table places them: position `p` at
/// slot `p % 16` of block `table[p / 16]`. Every element is `value(position, element)`.
fn paged(table: &[u32], positions: usize, value: impl Fn(usize, usize) -> f32) -> Vec<f32> {
    let mut cache = vec![0.0_f32; table.len() * BLOCK * ROW];
    for position in 0..positions {
        let at = (table[position / BLOCK] as usize * BLOCK + position % BLOCK) * ROW;
        for element in 0..ROW {
            cache[at + element] = value(position, element);
        }
    }
    cache
}

fn key(position: usize, element: usize) -> f32 {
    half_value(half_bits(
        pseudo_random(0x5e1, position * ROW + element) * 0.4,
    ))
}

fn value(position: usize, element: usize) -> f32 {
    half_value(half_bits(pseudo_random(0x5e2, position * ROW + element)))
}

/// The query of `position`: a function of the position alone, so a row is the same row in any
/// chunk. The program converts it to half precision, and so does the reference.
fn query(position: usize, element: usize) -> f32 {
    pseudo_random(0x5e3, position * ROW + element) * 0.4
}

/// The cache of every test: `positions` positions behind a reversed table.
struct Cache {
    keys: MemoryBuffer,
    values: MemoryBuffer,
    table: MemoryBuffer,
}

fn cache(runner: &DispatchRunner, positions: usize) -> Cache {
    let blocks = positions.div_ceil(BLOCK) + 1;
    let table = reversed_table(blocks);
    Cache {
        keys: upload(runner, &halves(&paged(&table, positions, key))),
        values: upload(runner, &halves(&paged(&table, positions, value))),
        table: upload(runner, &table_bytes(&table)),
    }
}

/// `AttentionFlashMha128` over the chunk of `count` queries from `first`, its answer row-major
/// (`count x 2,048`).
fn attend_on_card(
    runner: &mut DispatchRunner,
    cache: &Cache,
    first: usize,
    count: usize,
) -> Vec<f32> {
    let queries: Vec<f32> = (0..count * ROW)
        .map(|index| query(first + index / ROW, index % ROW))
        .collect();
    let input = upload(runner, &floats(&queries));
    let output = upload(runner, &vec![0xff; count * ROW * 4]);
    runner
        .submit(&[Dispatch {
            program: Program::AttentionFlashMha128,
            barrier: true,
            workgroups: (count.div_ceil(16) * HEADS) as u32,
            arguments: attention_flash_wide_arguments(
                output.va(),
                input.va(),
                cache.keys.va(),
                cache.values.va(),
                first,
                0,
                count,
                RowVa::flat(cache.table.va()),
            ),
        }])
        .expect("the prompt attention runs");
    output.read_f32(0, count * ROW).expect("read")
}

/// A binary64 causal softmax of head `head` of the query at `position`, over the half-precision
/// keys and values of positions `0..=position`, key head `head`.
fn attend_on_host(position: usize, head: usize) -> Vec<f64> {
    let scale = 1.0 / (HEAD as f64).sqrt();
    let q: Vec<f64> = (0..HEAD)
        .map(|d| f64::from(half_value(half_bits(query(position, head * HEAD + d)))))
        .collect();
    let scores: Vec<f64> = (0..=position)
        .map(|step| {
            (0..HEAD)
                .map(|d| q[d] * f64::from(key(step, head * HEAD + d)))
                .sum::<f64>()
                * scale
        })
        .collect();
    let best = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let weights: Vec<f64> = scores.iter().map(|score| (score - best).exp()).collect();
    let total: f64 = weights.iter().sum();
    (0..HEAD)
        .map(|d| {
            weights
                .iter()
                .enumerate()
                .map(|(step, weight)| weight * f64::from(value(step, head * HEAD + d)))
                .sum::<f64>()
                / total
        })
        .collect()
}

/// **The prompt attention answers the reference and a row's bits are its own.**
///
/// Chunks of 37 from position 21 (off a tile at both ends), of one token at 0, of 64 from 0 and of
/// 100 from 300 (a history of 25 blocks behind a reversed table), every head of every row within
/// `5e-3` of [`attend_on_host`]. Then the row of position 205 alone, and inside chunks of 2, 8 and
/// 32 rows at different places of their 16-row tiles (first, last, middle), gives the same 2,048
/// bits each time.
///
/// **Mutation caught:** the dense `qwen3` program (`AttentionFlashH128`, two query heads a key
/// head, a row of 1,024) dispatched in its place, an identity block table assumed, a causal bound
/// off by one, or a row whose answer depends on its tile's neighbours.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn the_routed_prompt_attention_answers_the_reference_and_a_rows_bits_are_its_own() {
    let mut runner = DispatchRunner::open_unprobed().expect("the card opens");
    let cache = cache(&runner, 400);
    let mut worst = 0.0_f64;
    for (first, count) in [(21, 37), (0, 1), (0, 64), (300, 100)] {
        let got = attend_on_card(&mut runner, &cache, first, count);
        for row in 0..count {
            for head in 0..HEADS {
                let want = attend_on_host(first + row, head);
                for (d, expected) in want.iter().enumerate() {
                    let value = got[row * ROW + head * HEAD + d];
                    assert!(value.is_finite(), "row {row} head {head}: {value}");
                    worst = worst.max((f64::from(value) - expected).abs());
                }
            }
        }
        println!("routed-attention prompt first={first} count={count} max_error={worst:.9}");
        assert!(
            worst <= ATTENTION_TOLERANCE,
            "chunk {first}+{count}: {worst} past {ATTENTION_TOLERANCE}"
        );
    }
    let position = 205;
    let alone = attend_on_card(&mut runner, &cache, position, 1);
    for (count, offset) in [
        (2, 0),
        (2, 1),
        (8, 0),
        (8, 7),
        (8, 3),
        (32, 0),
        (32, 31),
        (32, 13),
        (32, 21),
    ] {
        let first = position - offset;
        let chunk = attend_on_card(&mut runner, &cache, first, count);
        let row = &chunk[offset * ROW..(offset + 1) * ROW];
        let differing = row
            .iter()
            .zip(&alone)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        println!(
            "routed-attention prompt row={position} chunk={count} at={offset} differing={differing}"
        );
        assert_eq!(differing, 0, "a chunk of {count} with the row at {offset}");
    }
}

/// **The append at a row of 2,048 writes each element's half, bit for bit, where the table says,
/// and nothing else**: 37 positions from 21 behind a reversed table, into caches filled with a
/// sentinel; then the same positions appended one at a time into a second pair of caches, which
/// must equal the first byte for byte.
///
/// **Mutation caught:** the 1,024-element append (`KvAppendBatched`: half of each row, the wrong
/// block stride), an identity table assumed, or a conversion that truncates.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn the_append_at_a_row_of_2048_writes_each_half_where_the_table_says() {
    let mut runner = DispatchRunner::open_unprobed().expect("the card opens");
    let (first, count): (usize, usize) = (21, 37);
    let blocks = (first + count).div_ceil(BLOCK) + 1;
    let table = reversed_table(blocks);
    let table_buffer = upload(&runner, &table_bytes(&table));
    let source = |seed: u64| -> Vec<f32> {
        (0..count * ROW)
            .map(|index| pseudo_random(seed, index) * 37.0)
            .collect()
    };
    let (key_rows, value_rows) = (source(0xa1), source(0xa2));
    let key_source = upload(&runner, &floats(&key_rows));
    let value_source = upload(&runner, &floats(&value_rows));
    let cache_bytes = blocks * BLOCK * ROW * 2;
    let append = |runner: &mut DispatchRunner,
                  keys: &MemoryBuffer,
                  values: &MemoryBuffer,
                  from: usize,
                  rows: usize| {
        runner
            .submit(&[Dispatch {
                program: Program::KvAppendBatched2048,
                barrier: true,
                workgroups: (rows * ROW).div_ceil(256) as u32,
                arguments: kv_append_arguments(
                    keys.va(),
                    values.va(),
                    key_source.va() + (from * ROW * 4) as u64,
                    value_source.va() + (from * ROW * 4) as u64,
                    first + from,
                    0,
                    RowVa::flat(table_buffer.va()),
                ),
            }])
            .expect("the append runs");
    };
    let read = |buffer: &MemoryBuffer| -> Vec<u8> {
        let mut bytes = vec![0_u8; cache_bytes];
        buffer.read(0, &mut bytes).expect("read");
        bytes
    };
    let batched = (
        upload(&runner, &vec![0xa5; cache_bytes]),
        upload(&runner, &vec![0xa5; cache_bytes]),
    );
    append(&mut runner, &batched.0, &batched.1, 0, count);
    for (buffer, rows) in [(&batched.0, &key_rows), (&batched.1, &value_rows)] {
        let mut expected = vec![0xa5_u8; cache_bytes];
        for row in 0..count {
            let position = first + row;
            let at = (table[position / BLOCK] as usize * BLOCK + position % BLOCK) * ROW * 2;
            for element in 0..ROW {
                expected[at + 2 * element..at + 2 * element + 2]
                    .copy_from_slice(&half_bits(rows[row * ROW + element]).to_le_bytes());
            }
        }
        let got = read(buffer);
        let differing = got.iter().zip(&expected).filter(|(a, b)| a != b).count();
        println!("routed-attention append positions={count} differing_bytes={differing}");
        assert_eq!(differing, 0);
    }
    let single = (
        upload(&runner, &vec![0xa5; cache_bytes]),
        upload(&runner, &vec![0xa5; cache_bytes]),
    );
    for row in 0..count {
        append(&mut runner, &single.0, &single.1, row, 1);
    }
    assert!(read(&single.0) == read(&batched.0) && read(&single.1) == read(&batched.1));
}

/// **The whole-vector query and key norm is `RmsRow` at a width of 2,048**: 64 rows (a pass of 32
/// tokens' query and key vectors) within `1e-5` relative of a binary64 RMS norm against a weight
/// vector at OLMoE's epsilon; then rows 5 and 40 alone, and among 2, 8 and 32 rows, the same bits.
///
/// **Mutation caught:** a norm over a head of 128 (OLMoE's is over the whole projection), a width
/// the program does not walk whole, or a row that reads its neighbour.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn the_whole_vector_norm_is_rms_row_at_a_width_of_2048() {
    let mut runner = DispatchRunner::open_unprobed().expect("the card opens");
    let rows = 64;
    let epsilon = 1e-5_f32;
    let input: Vec<f32> = (0..rows * ROW)
        .map(|index| pseudo_random(0xb1, index) * (1.0 + (index / ROW) as f32 * 0.25))
        .collect();
    let weight: Vec<f32> = (0..ROW)
        .map(|index| 0.5 + pseudo_random(0xb2, index).abs())
        .collect();
    let input_buffer = upload(&runner, &floats(&input));
    let weight_buffer = upload(&runner, &floats(&weight));
    let norm = |runner: &mut DispatchRunner, first: usize, count: usize| -> Vec<f32> {
        let output = upload(runner, &vec![0xff; count * ROW * 4]);
        runner
            .submit(&[Dispatch {
                program: Program::RmsRow,
                barrier: true,
                workgroups: count as u32,
                arguments: norm_arguments(
                    output.va(),
                    input_buffer.va() + (first * ROW * 4) as u64,
                    weight_buffer.va(),
                    ROW,
                    epsilon,
                    1.0 / ROW as f32,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                ),
            }])
            .expect("the norm runs");
        output.read_f32(0, count * ROW).expect("read")
    };
    let all = norm(&mut runner, 0, rows);
    let mut worst = 0.0_f64;
    for row in 0..rows {
        let x = &input[row * ROW..(row + 1) * ROW];
        let mean = x.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>() / ROW as f64;
        let inverse = 1.0 / (mean + f64::from(epsilon)).sqrt();
        for element in 0..ROW {
            let want = f64::from(x[element]) * inverse * f64::from(weight[element]);
            let got = f64::from(all[row * ROW + element]);
            worst = worst.max((got - want).abs() / want.abs().max(1e-3));
        }
    }
    println!("routed-attention norm rows={rows} width={ROW} max_relative_error={worst:.3e}");
    assert!(worst <= 1e-5, "{worst}");
    for row in [5_usize, 40] {
        let alone = norm(&mut runner, row, 1);
        assert!(
            alone
                .iter()
                .zip(&all[row * ROW..(row + 1) * ROW])
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "row {row} alone against all {rows}"
        );
        for count in [2_usize, 8, 32] {
            let first = row + 1 - count.min(row + 1);
            let some = norm(&mut runner, first, count);
            let at = row - first;
            assert!(
                some[at * ROW..(at + 1) * ROW]
                    .iter()
                    .zip(&alone)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "row {row} among {count}"
            );
        }
    }
}
