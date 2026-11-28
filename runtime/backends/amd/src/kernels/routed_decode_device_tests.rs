// =============================================================================
// File: routed_decode_device_tests.rs
// Description: The routed engine's decode and verify-row attention on the card (OLMoE geometry, ADR-0066 amendment of 2026-11-05): sixteen heads of 128 over sixteen key heads at a cache row of 2,048, against a binary64 softmax, every verify row bit for bit its single step, and a row's bits alone against a step of 2, 8 and 32 rows.
// Example: cargo test -p tenta-backend-amd --features amd --lib routed_decode -- --ignored --nocapture
// =============================================================================

//! **What the routed engine's two readers promise** (design note slice S5c):
//!
//! - `AttentionDecodeMha128` answers a row within `5e-3` of a binary64 softmax over the same
//!   half-precision cache and the row's single-precision query — the tolerance part one held the
//!   prompt attention to, `examples/qwen3-ops.rs`'s rule. It is not bit-exact against the host: its
//!   sums are the decode attention's own tree. Its query arrives normed and rotated and its cache
//!   already holds the step's row, so nothing here rotates or appends.
//! - **A row's bits are its own**: a step of 2, 8 and 32 rows of several seats, at depths that cut
//!   a row into one, two and four slices, answers every row as the row alone does, bit for bit.
//! - `AttentionDecodeRowsMha128` answers every verify row as `AttentionDecodeMha128` answers that
//!   row alone, bit for bit, for runs of 2 to 8 rows a seat over 2, 8 and 32 rows a pass.
//!
//! The dispatches are [`decode_attention_plan`]'s — the plan the dense engine's step and verify
//! pass build — at sixteen query heads, whose scratch, groups and argument blocks are a function of
//! the query heads alone; its programs are the routed readers in place of the four-key-head share's.
//! The append-only dispatch a verify plan begins with is dropped: the routed engine appends in a
//! dispatch of its own, and here the cache is written before anything attends.

use super::chunk::{
    ATTENTION_DECODE_SPLIT, AttentionRoad, AttentionSpread, DecodeAttentionAddresses, DenseHeads,
    attention_slices, attention_split_scratch_bytes, decode_attention_plan,
};
use super::gemm::{half_bits, half_value};
use super::program::{Dispatch, Program};
use super::qwen::DispatchRunner;
use crate::memory::MemoryBuffer;
use tenta_core_types::seat::BatchStream;

const HEADS: usize = 16;
const HEAD: usize = 128;
/// The query row and the cache row: sixteen heads of 128 either way (one query head a key head).
const ROW: usize = HEADS * HEAD;
const BLOCK: usize = 16;
const SEATS: usize = 4;
/// Positions a seat holds: past 1,024, so a row is cut into four slices.
const PAGES: usize = 100;
const TOLERANCE: f64 = 5e-3;
/// Rows a pass of this test carries at most.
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

fn at(seat: usize, position: usize, element: usize) -> usize {
    (seat * PAGES * BLOCK + position) * ROW + element
}

fn key(seat: usize, position: usize, element: usize) -> f32 {
    half_value(half_bits(
        pseudo_random(0x6d1, at(seat, position, element)) * 0.4,
    ))
}

fn value(seat: usize, position: usize, element: usize) -> f32 {
    half_value(half_bits(pseudo_random(0x6d2, at(seat, position, element))))
}

/// The query of `seat` at `position`: the same row in any step.
fn query(seat: usize, position: usize, element: usize) -> f32 {
    pseudo_random(0x6d3, at(seat, position, element)) * 0.4
}

fn upload(runner: &DispatchRunner, bytes: &[u8]) -> MemoryBuffer {
    let mut buffer = runner
        .allocate_device(bytes.len().max(4) as u64)
        .expect("a buffer");
    buffer.write(0, bytes).expect("written");
    buffer
}

/// The pool of every seat, its block table not the identity: seat `s`'s page `i` is block
/// `i * SEATS + s`, so a reader that computes where a block ought to be reads another seat.
struct Pool {
    keys: MemoryBuffer,
    values: MemoryBuffer,
    table: MemoryBuffer,
    query: MemoryBuffer,
    answer: MemoryBuffer,
    positions: MemoryBuffer,
    scratch: MemoryBuffer,
}

impl Pool {
    fn open(runner: &DispatchRunner) -> Self {
        let blocks = SEATS * PAGES;
        let mut keys = vec![0_u8; blocks * BLOCK * ROW * 2];
        let mut values = vec![0_u8; blocks * BLOCK * ROW * 2];
        let mut table = Vec::with_capacity(blocks * 4);
        for seat in 0..SEATS {
            for page in 0..PAGES {
                let block = page * SEATS + seat;
                table.extend_from_slice(&(block as u32).to_le_bytes());
                for slot in 0..BLOCK {
                    let position = page * BLOCK + slot;
                    let base = (block * BLOCK + slot) * ROW * 2;
                    for element in 0..ROW {
                        let offset = base + 2 * element;
                        keys[offset..offset + 2].copy_from_slice(
                            &half_bits(key(seat, position, element)).to_le_bytes(),
                        );
                        values[offset..offset + 2].copy_from_slice(
                            &half_bits(value(seat, position, element)).to_le_bytes(),
                        );
                    }
                }
            }
        }
        Self {
            keys: upload(runner, &keys),
            values: upload(runner, &values),
            table: upload(runner, &table),
            query: upload(runner, &vec![0; MOST_ROWS * ROW * 4]),
            answer: upload(runner, &vec![0; MOST_ROWS * ROW * 4]),
            positions: upload(runner, &vec![0; MOST_ROWS * 16]),
            scratch: upload(
                runner,
                &vec![0; MOST_ROWS * attention_split_scratch_bytes(HEADS) as usize],
            ),
        }
    }

    /// **One step's attention over `streams`** (a seat each is its region): the plain step's plan,
    /// or the verify pass's multi-row plan when `verify`, every row's answer in stream order.
    fn attend(
        &mut self,
        runner: &mut DispatchRunner,
        streams: &[BatchStream],
        verify: bool,
    ) -> Vec<Vec<f32>> {
        assert!(streams.len() <= MOST_ROWS);
        let mut queries = Vec::with_capacity(streams.len() * ROW * 4);
        let mut records = Vec::with_capacity(streams.len() * 16);
        for stream in streams {
            let (seat, position) = (stream.region as usize, stream.position as usize);
            for element in 0..ROW {
                queries.extend_from_slice(&query(seat, position, element).to_le_bytes());
            }
            records.extend_from_slice(&stream.position.to_le_bytes());
            records.extend_from_slice(&stream.region.to_le_bytes());
            let row = self.table.va() + (seat * PAGES * 4) as u64;
            records.extend_from_slice(&row.to_le_bytes());
        }
        self.query.write(0, &queries).expect("the queries");
        self.positions.write(0, &records).expect("the records");
        self.answer
            .write(0, &vec![0xff; streams.len() * ROW * 4])
            .expect("a poisoned answer");
        let addresses = DecodeAttentionAddresses {
            attention: self.answer.va(),
            query: self.query.va(),
            keys: self.keys.va(),
            values: self.values.va(),
            // nothing is appended: the routed readers never read these
            key_stage: 0,
            value_stage: 0,
            scratch: self.scratch.va(),
            positions: self.positions.va(),
            cosine: 0,
            sine: 0,
            // sixteen query heads: the routed geometry's scratch, groups and query row
            heads: DenseHeads {
                first_key: 0,
                key_heads: HEADS / 4,
            },
            cache: crate::kernels::catalogue::CacheStreams::HALF,
            // one workgroup a slice: the routed readers' walk is held by no card test
            spread: AttentionSpread::Stated(ATTENTION_DECODE_SPLIT),
        };
        let mut plan = decode_attention_plan(
            streams,
            verify,
            AttentionRoad::Rows,
            |reach| attention_slices(reach, ATTENTION_DECODE_SPLIT),
            &addresses,
        )
        .expect("a plan");
        if verify {
            // the append-only pass the dense verify plan begins with
            let append = plan.remove(0);
            assert!(append.arguments.contains(&(96, 1)));
        }
        let plan: Vec<Dispatch> = plan
            .into_iter()
            .map(|mut dispatch| {
                dispatch.program = match dispatch.program {
                    Program::AttentionDecodeFusedH16 => Program::AttentionDecodeMha128,
                    Program::AttentionDecodeRowsH16 => Program::AttentionDecodeRowsMha128,
                    other => panic!("the plan dispatched {other:?}"),
                };
                dispatch
            })
            .collect();
        if verify {
            assert!(
                plan.iter()
                    .all(|dispatch| dispatch.program == Program::AttentionDecodeRowsMha128),
                "a verify pass of runs answers through the rows reader"
            );
        }
        runner.submit(&plan).expect("the attention runs");
        let all = self.answer.read_f32(0, streams.len() * ROW).expect("read");
        all.chunks(ROW).map(<[f32]>::to_vec).collect()
    }
}

/// A binary64 softmax of head `head` of `seat`'s query at `position`, over its key head's
/// half-precision keys and values of positions `0..=position`.
fn reference(seat: usize, position: usize, head: usize) -> Vec<f64> {
    let scale = 1.0 / (HEAD as f64).sqrt();
    let scores: Vec<f64> = (0..=position)
        .map(|step| {
            (0..HEAD)
                .map(|d| {
                    f64::from(query(seat, position, head * HEAD + d))
                        * f64::from(key(seat, step, head * HEAD + d))
                })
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
                .map(|(step, weight)| weight * f64::from(value(seat, step, head * HEAD + d)))
                .sum::<f64>()
                / total
        })
        .collect()
}

fn stream(seat: usize, position: usize) -> BatchStream {
    BatchStream {
        position: position as u32,
        region: seat as u32,
    }
}

fn differing(a: &[f32], b: &[f32]) -> usize {
    a.iter()
        .zip(b)
        .filter(|(x, y)| x.to_bits() != y.to_bits())
        .count()
}

/// **The decode reader answers the reference, and a row's bits are its own in any step.**
///
/// Rows of every seat at positions 0, 15, 16, 300 (one slice), 700 (two) and 1,500 (four), each
/// alone, every head within `5e-3` of [`reference`]; then steps of 2, 8 and 32 rows mixing the
/// seats and the three slice counts, every row bit for bit the row alone.
///
/// **Mutation caught:** the four-key-head share program (`AttentionDecodeFusedH16`: four query
/// heads a key head, a row of 512, a folded rotary), the key head taken from the group rather than
/// the lane, a block stride of the 1,024-element row, or a row whose slices fold differently in a
/// batch.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn the_routed_decode_reader_answers_the_reference_and_a_rows_bits_are_its_own() {
    let mut runner = DispatchRunner::open_unprobed().expect("the card opens");
    let mut pool = Pool::open(&runner);
    let positions = [0_usize, 15, 16, 300, 700, 1_500];
    let mut alone = std::collections::BTreeMap::new();
    let mut worst = 0.0_f64;
    for seat in 0..SEATS {
        for &position in &positions {
            let row = pool.attend(&mut runner, &[stream(seat, position)], false);
            for head in 0..HEADS {
                for (d, expected) in reference(seat, position, head).iter().enumerate() {
                    let got = row[0][head * HEAD + d];
                    assert!(got.is_finite(), "seat {seat} position {position}: {got}");
                    worst = worst.max((f64::from(got) - expected).abs());
                }
            }
            alone.insert((seat, position), row[0].clone());
        }
    }
    println!(
        "routed-decode alone rows={} max_error={worst:.9}",
        alone.len()
    );
    assert!(worst <= TOLERANCE, "{worst} past {TOLERANCE}");
    let every: Vec<(usize, usize)> = alone.keys().copied().collect();
    for count in [2_usize, 8, 32] {
        // a stride through the keys that mixes seats and slice counts
        let rows: Vec<(usize, usize)> = (0..count)
            .map(|index| every[(index * 7 + count) % every.len()])
            .collect();
        let streams: Vec<BatchStream> = rows.iter().map(|&(s, p)| stream(s, p)).collect();
        let answers = pool.attend(&mut runner, &streams, false);
        let wrong: usize = rows
            .iter()
            .zip(&answers)
            .map(|(row, answer)| differing(answer, &alone[row]))
            .sum();
        println!("routed-decode step rows={count} differing={wrong}");
        assert_eq!(wrong, 0, "a step of {count} rows");
    }
}

/// **Every verify row of the rows reader is its single step's bits**: passes of 2 rows (one seat's
/// run of two), 8 (two seats' runs of four) and 32 (four seats' runs of eight), the runs at depths
/// of one, two and four slices, each row against the decode reader's answer for it alone; and
/// every row of the 32-row pass within `5e-3` of [`reference`].
///
/// **Mutation caught:** a row reader whose key head is the group's (four query heads a key head),
/// a query rotated by the dense pairs, or a run whose rows fold another row's positions.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn every_verify_row_of_the_routed_rows_reader_is_its_single_steps_bits() {
    let mut runner = DispatchRunner::open_unprobed().expect("the card opens");
    let mut pool = Pool::open(&runner);
    let mut worst = 0.0_f64;
    for (count, run, firsts) in [
        (2_usize, 2_usize, &[300_usize][..]),
        (8, 4, &[14, 1_020][..]),
        (32, 8, &[0, 505, 1_100, 1_400][..]),
    ] {
        let mut rows = Vec::with_capacity(count);
        for (seat, first) in firsts.iter().enumerate() {
            for step in 0..run {
                rows.push((seat, first + step));
            }
        }
        assert_eq!(rows.len(), count);
        let streams: Vec<BatchStream> = rows.iter().map(|&(s, p)| stream(s, p)).collect();
        let pass = pool.attend(&mut runner, &streams, true);
        let mut wrong = 0;
        for (&(seat, position), answer) in rows.iter().zip(&pass) {
            let single = pool.attend(&mut runner, &[stream(seat, position)], false);
            wrong += differing(answer, &single[0]);
            if count == 32 {
                for head in 0..HEADS {
                    for (d, expected) in reference(seat, position, head).iter().enumerate() {
                        worst = worst.max((f64::from(answer[head * HEAD + d]) - expected).abs());
                    }
                }
            }
        }
        println!("routed-decode verify rows={count} run={run} differing={wrong}");
        assert_eq!(wrong, 0, "a verify pass of {count} rows");
    }
    println!("routed-decode verify max_error={worst:.9}");
    assert!(worst <= TOLERANCE, "{worst} past {TOLERANCE}");
}
