// =============================================================================
// File: muse_dflash_device_tests.rs
// Description: Muse Glimmer's DFlash 2 drafter's block attention on the card (ADR-0016 amendment of 2026-12-19): every seat's rows against a binary64 attention over the non-causal window of 2,047 either way, its mask exact, and a seat's rows alone the bits they are beside other seats.
// Example: cargo test -p tenta-backend-amd --features amd --lib muse_dflash_device -- --ignored --nocapture
// =============================================================================

//! **What the program promises** (`tools/kernel-forge/src/kernels/attention_flash_wide.rs`, `MUSE_DFLASH`): Gemma 4
//! 12B's drafter program (thirty-two heads of 128 over eight key heads, eight key splits folded in split order, a seat
//! record a workgroup's prologue reads) without its causal bound: every query of a 16-row block at position `p` sees the
//! seat's context and every row of the block, a key at `k` only where `|k - p| <= 2047`, Meta's drafter's mask
//! (`llama.cpp`'s DFlash 2 graph, NVIDIA's mode 2).
//!
//! - Every head of every row within `5e-3` of a binary64 softmax over the keys it may see, over a paged cache whose
//!   block table is not the identity (the tolerance the drafter attentions are held to; its sums are the matrix unit's).
//! - **Its mask is exact**: a key one position past every row's window moves no bit; row 0's oldest key moves row 0 alone;
//!   the block's last row moves every row (no causal bound).
//! - **A seat's rows are its own**: each seat run alone answers the bits it answers beside the others.

use super::chunk::RowVa;
use super::gemm::{half_bits, half_value};
use super::program::{Dispatch, Program};
use super::qwen::{DispatchRunner, attention_flash_wide_arguments};
use crate::memory::MemoryBuffer;

const BLOCK: usize = 16;
const HEADS: usize = 32;
const HEAD: usize = 128;
const KV_HEADS: usize = 8;
const KV_ROW: usize = KV_HEADS * HEAD;
const QUERY_ROW: usize = HEADS * HEAD;
/// The radius either way (`DFlashShape::radius`).
const RADIUS: usize = 2_047;
/// Positions one cache block holds.
const POSITIONS: usize = 16;
const ATTENTION_TOLERANCE: f64 = 5e-3;
/// Where the split attention reads its scratch region in a seat's record.
const SPLIT_ARGUMENT: usize = 40;
/// Bytes of one seat's record (`gemma4::dflash`'s `SEAT_RECORD_BYTES`).
const SEAT_RECORD_BYTES: usize = 64;
/// Workgroups a seat takes, as a shift (kernel-forge's `MUSE_DFLASH_SEAT_SHIFT`).
const SEAT_SHIFT: u32 = 8;
/// A seat's split scratch, more than its thirty-two heads' eight splits take (2,166,784 bytes, `gemma4::dflash`'s
/// `split_region`).
const SPLIT_REGION: usize = 4 << 20;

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

fn key(seat: usize, position: usize, element: usize, salt: u64) -> f32 {
    half_value(half_bits(
        pseudo_random(
            0xe1 ^ salt ^ (seat as u64) << 8,
            position * KV_ROW + element,
        ) * 0.4,
    ))
}

fn value(seat: usize, position: usize, element: usize, salt: u64) -> f32 {
    half_value(half_bits(pseudo_random(
        0xe2 ^ salt ^ (seat as u64) << 8,
        position * KV_ROW + element,
    )))
}

fn query(seat: usize, row: usize, element: usize) -> f32 {
    pseudo_random(0xe3 ^ (seat as u64) << 8, row * QUERY_ROW + element) * 0.4
}

/// The salt of `position`'s keys and values: zero except at `changed`.
fn salt(position: usize, changed: Option<usize>) -> u64 {
    if Some(position) == changed { 0x77 } else { 0 }
}

/// **The seats' caches in one pool**: seat `s` of a block at `firsts[s]` holds `firsts[s] + 16` positions, its blocks
/// handed out in reverse (a table that is not the identity), each seat's row of the table after the one before.
struct Pool {
    keys: MemoryBuffer,
    values: MemoryBuffer,
    table: MemoryBuffer,
    /// Each seat's first table entry.
    rows: Vec<usize>,
}

fn pool(runner: &DispatchRunner, firsts: &[usize], changed: Option<(usize, usize)>) -> Pool {
    let seat_blocks: Vec<usize> = firsts
        .iter()
        .map(|first| (first + BLOCK).div_ceil(POSITIONS) + 1)
        .collect();
    let blocks: usize = seat_blocks.iter().sum();
    let mut table = Vec::with_capacity(blocks);
    let mut rows = Vec::with_capacity(firsts.len());
    for count in &seat_blocks {
        rows.push(table.len());
        for _ in 0..*count {
            table.push((blocks - 1 - table.len()) as u32);
        }
    }
    let mut keys = vec![0_u16; blocks * POSITIONS * KV_ROW];
    let mut values = vec![0_u16; blocks * POSITIONS * KV_ROW];
    for (seat, first) in firsts.iter().enumerate() {
        let changed = changed
            .filter(|(at, _)| *at == seat)
            .map(|(_, position)| position);
        for position in 0..first + BLOCK {
            let block = table[rows[seat] + position / POSITIONS] as usize;
            let at = (block * POSITIONS + position % POSITIONS) * KV_ROW;
            let salt = salt(position, changed);
            for element in 0..KV_ROW {
                keys[at + element] = half_bits(key(seat, position, element, salt));
                values[at + element] = half_bits(value(seat, position, element, salt));
            }
        }
    }
    let halves =
        |words: &[u16]| -> Vec<u8> { words.iter().flat_map(|word| word.to_le_bytes()).collect() };
    let table_bytes: Vec<u8> = table.iter().flat_map(|entry| entry.to_le_bytes()).collect();
    Pool {
        keys: upload(runner, &halves(&keys)),
        values: upload(runner, &halves(&values)),
        table: upload(runner, &table_bytes),
        rows,
    }
}

/// **The program over `seats` of `pool`** (indices into its seats), one dispatch, each seat's 16 rows row-major in its
/// own output.
fn attend_on_card(
    runner: &mut DispatchRunner,
    pool: &Pool,
    firsts: &[usize],
    seats: &[usize],
) -> Vec<Vec<f32>> {
    let queries: Vec<MemoryBuffer> = seats
        .iter()
        .map(|seat| {
            let rows: Vec<f32> = (0..BLOCK * QUERY_ROW)
                .map(|index| query(*seat, index / QUERY_ROW, index % QUERY_ROW))
                .collect();
            upload(runner, &floats(&rows))
        })
        .collect();
    let outputs: Vec<MemoryBuffer> = seats
        .iter()
        .map(|_| upload(runner, &vec![0xff; BLOCK * QUERY_ROW * 4]))
        .collect();
    let split = upload(runner, &vec![0; seats.len() * SPLIT_REGION]);
    let mut records = vec![0_u8; seats.len() * SEAT_RECORD_BYTES];
    for (slot, seat) in seats.iter().enumerate() {
        let mut arguments = attention_flash_wide_arguments(
            outputs[slot].va(),
            queries[slot].va(),
            pool.keys.va(),
            pool.values.va(),
            firsts[*seat],
            0,
            BLOCK,
            RowVa::flat(pool.table.va() + (pool.rows[*seat] * 4) as u64),
        );
        arguments.push((SPLIT_ARGUMENT, split.va() + (slot * SPLIT_REGION) as u64));
        let record = &mut records[slot * SEAT_RECORD_BYTES..][..SEAT_RECORD_BYTES];
        for (offset, word) in arguments {
            record[offset..offset + 8].copy_from_slice(&word.to_le_bytes());
        }
    }
    let records = upload(runner, &records);
    runner
        .submit(&[Dispatch {
            program: Program::AttentionFlashMuseDflashSeats,
            barrier: true,
            workgroups: (seats.len() << SEAT_SHIFT) as u32,
            arguments: vec![(0, records.va())],
        }])
        .expect("the block attention runs");
    outputs
        .iter()
        .map(|output| output.read_f32(0, BLOCK * QUERY_ROW).expect("read"))
        .collect()
}

/// A binary64 softmax of head `head` of seat `seat`'s block row `row` at position `first + row`, over the keys it may
/// see: `max(0, p - 2047) ..= min(p + 2047, first + 15)`.
fn attend_on_host(seat: usize, first: usize, row: usize, head: usize) -> Vec<f64> {
    let position = first + row;
    let kv_head = head / (HEADS / KV_HEADS);
    let scale = 1.0 / (HEAD as f64).sqrt();
    let q: Vec<f64> = (0..HEAD)
        .map(|d| f64::from(half_value(half_bits(query(seat, row, head * HEAD + d)))))
        .collect();
    let oldest = position.saturating_sub(RADIUS);
    let newest = (position + RADIUS).min(first + BLOCK - 1);
    let scores: Vec<f64> = (oldest..=newest)
        .map(|step| {
            (0..HEAD)
                .map(|d| q[d] * f64::from(key(seat, step, kv_head * HEAD + d, 0)))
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
                .map(|(index, weight)| {
                    weight * f64::from(value(seat, oldest + index, kv_head * HEAD + d, 0))
                })
                .sum::<f64>()
                / total
        })
        .collect()
}

fn row_bits(rows: &[f32], row: usize) -> Vec<u32> {
    rows[row * QUERY_ROW..(row + 1) * QUERY_ROW]
        .iter()
        .map(|value| value.to_bits())
        .collect()
}

/// **Every seat's rows answer the reference, and each seat alone answers its bits beside the others.**
///
/// Four seats in one dispatch: a block at position 0 (no context, the block's rows alone, each seeing all sixteen), at 37
/// (off a tile), at 2,040 (row 0's window reaching position 0, the last rows' not) and at 5,000 (every row's window
/// inside the context, its start inside a tile); every head of every row within `5e-3` of [`attend_on_host`]; then each
/// seat dispatched alone, its every row the batch's bits.
///
/// **Mutation caught:** the causal 12B program in its place (a row past 0 misses the block's later rows), a radius off by
/// one, an identity table assumed, a seat's record read from another slot.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn the_muse_drafter_attention_answers_the_reference_and_each_seat_alone() {
    let mut runner = DispatchRunner::open().expect("a card");
    let firsts = [0_usize, 37, 2_040, 5_000];
    let pool = pool(&runner, &firsts, None);
    let all: Vec<usize> = (0..firsts.len()).collect();
    let together = attend_on_card(&mut runner, &pool, &firsts, &all);
    for (seat, first) in firsts.iter().enumerate() {
        let mut worst = 0.0_f64;
        for row in 0..BLOCK {
            for head in 0..HEADS {
                let expected = attend_on_host(seat, *first, row, head);
                for (d, want) in expected.iter().enumerate() {
                    let have = f64::from(together[seat][row * QUERY_ROW + head * HEAD + d]);
                    worst = worst.max((have - want).abs());
                }
            }
        }
        let alone = attend_on_card(&mut runner, &pool, &firsts, &[seat]);
        let differing = (0..BLOCK)
            .filter(|row| row_bits(&alone[0], *row) != row_bits(&together[seat], *row))
            .count();
        println!(
            "muse-dflash-attention first={first} worst={worst:.2e} alone_against_batch={differing}"
        );
        assert!(worst <= ATTENTION_TOLERANCE, "first {first}: {worst}");
        assert_eq!(differing, 0, "seat {seat} alone moved {differing} rows");
    }
}

/// **The mask is exact.** At a block from 5,000: the key and value of position 5,000 - 2,048 (past every row's window)
/// move no bit of any row; those of position 5,000 - 2,047 (row 0's oldest, past every other row's window) move row 0
/// alone; those of the block's last row (5,015) move every row, which a causal program would not.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn the_muse_drafter_attentions_mask_moves_no_bit_it_must_not() {
    let mut runner = DispatchRunner::open().expect("a card");
    let firsts = [5_000_usize];
    let first = firsts[0];
    let base = pool(&runner, &firsts, None);
    let reference = attend_on_card(&mut runner, &base, &firsts, &[0]).remove(0);
    for (changed, moved) in [
        (first - RADIUS - 1, 0..0),
        (first - RADIUS, 0..1),
        (first + BLOCK - 1, 0..BLOCK),
    ] {
        let other = pool(&runner, &firsts, Some((0, changed)));
        let got = attend_on_card(&mut runner, &other, &firsts, &[0]).remove(0);
        for row in 0..BLOCK {
            let same = row_bits(&got, row) == row_bits(&reference, row);
            assert_eq!(
                same,
                !moved.contains(&row),
                "position {changed}: row {row} moved={}",
                !same
            );
        }
        println!("muse-dflash-attention-mask changed={changed} moved={moved:?}");
    }
}
