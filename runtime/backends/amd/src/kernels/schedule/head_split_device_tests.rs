// =============================================================================
// File: head_split_device_tests.rs
// Description: a split vocabulary head on the card: each rank's share of an interleaved Q8_0 head (Qwen4-35B-A3B's), run
// by the product the split runs it with, writes exactly its own rows of the logits, bit for bit the whole head's.
// Example: cargo test -p tenta-backend-amd --release --lib head_split_device_tests -- --ignored --test-threads=1 --nocapture
// =============================================================================

//! **The split head is a partition of the head's rows** (`tensor::head_splits`, the pair's split of 2026-12-13): a
//! logit is one row's dot product with the token's row, and the share's product is the whole head's product over a
//! plane of that rank's rows (the same bytes, the same columns, so the same contraction order), its output strided to
//! the whole vocabulary. Run on one card over Qwen4-35B-A3B's head as the load lays it, with pseudo-random weights, every rank's
//! product writes its rows and no other, and the rows the ranks write together are the whole product's, bit for bit.

use super::tensor::{head_share, head_splits, rows_share, with_output_stride};
use super::*;
use crate::kernels::gemm::half_bits;
use crate::kernels::group::TensorRank;
use crate::kernels::qwen::DispatchRunner;
use crate::kernels::resident::{Q8_STEP_BYTES, kernel_block_bytes};
use crate::memory::MemoryBuffer;

/// Qwen4-35B-A3B's vocabulary and hidden width.
const VOCABULARY: usize = 248_320;
const HIDDEN: usize = 2_048;

/// A deterministic word, a function of the seed and the index only.
fn word(seed: u64, index: usize) -> u64 {
    let mut value = seed
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(index as u64)
        .wrapping_mul(1_442_695_040_888_963_407);
    value ^= value >> 33;
    value
}

fn upload(runner: &DispatchRunner, bytes: &[u8]) -> MemoryBuffer {
    let mut buffer = runner
        .allocate_device(bytes.len().max(4) as u64)
        .expect("a buffer");
    buffer.write(0, bytes).expect("written");
    buffer
}

/// The group shift the load re-lays Qwen4-35B-A3B's head at (its row-major file rows in groups of 32).
const GROUP_SHIFT: u32 = 5;

/// **Qwen4-35B-A3B's head as the load re-lays it**: a `Q8_0` plane of the vocabulary's rows in groups of 32, each
/// 256-column step of a row its eight half scales then the 256 codes they scale ([`Q8_STEP_BYTES`]).
fn head_plane() -> Plane {
    let block_bytes = kernel_block_bytes(Kind::Q8);
    let groups = VOCABULARY / 32;
    Plane {
        offset: 0,
        scales: 0,
        rows: VOCABULARY,
        groups,
        columns: HIDDEN,
        kind: Kind::Q8,
        bytes: groups * 32 * (HIDDEN / 256) * block_bytes,
        block_bytes,
        group_shift: GROUP_SHIFT,
        tensor_scale: 1.0,
    }
}

/// Pseudo-random weights in that layout: every scale a finite half, every code any byte.
fn head_bytes(bytes: usize) -> Vec<u8> {
    let mut head = vec![0_u8; bytes];
    for (step, chunk) in head.chunks_mut(Q8_STEP_BYTES).enumerate() {
        let (scales, codes) = chunk.split_at_mut(16);
        for (at, scale) in scales.chunks_mut(2).enumerate() {
            let value = 0.001 + (word(0x51, step * 8 + at) % 1_000) as f32 * 0.000_02;
            scale.copy_from_slice(&half_bits(value).to_le_bytes());
        }
        for (at, code) in codes.iter_mut().enumerate() {
            *code = word(0x52, step * 256 + at) as u8;
        }
    }
    head
}

/// **Every rank's share of the head writes its own rows, and together they are the whole head's product.**
///
/// Qwen4-35B-A3B's head as the load lays it (248,320 rows of 2,048 `Q8_0` columns in groups of 32), a lone row and passes of 16, 32, 64 and 128 rows, split over 2, 3 and
/// 4 ranks. Each rank's product runs into a buffer of `0xff` words: its rows are the whole product's bits and every row
/// of another rank is untouched; the ranks' products into one buffer leave no word unwritten and equal the whole
/// product's every word.
///
/// **Mutation caught:** a share's plane cut at another row's bytes (`rows_share`'s offset), a share that overlaps or
/// misses a neighbour's rows (`head_share`), a split product run with another kernel or contraction order than the
/// whole head's, or its output not strided to the vocabulary.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn a_split_heads_shares_partition_its_rows() {
    let mut runner = DispatchRunner::open_unprobed().expect("the card opens");
    let head = head_plane();
    let weights = upload(&runner, &head_bytes(head.bytes));
    // (a lone row, and the pass widths a step of several rows takes: the product's tiles of sixteen and wider)
    for tokens in [1_usize, 16, 32, 64, 128] {
        // the token's rows in `f32`, converted by the dispatch the head's selection plan runs before the product (a lone
        // row flat, a tile's rows in the tile's layout), so the product reads them as it reads them serving
        let rows: Vec<u8> = (0..tokens * HIDDEN)
            .flat_map(|at| (((word(0x53, at) % 2_003) as f32 - 1_001.0) / 1_024.0).to_le_bytes())
            .collect();
        let rows = upload(&runner, &rows);
        let activation = upload(&runner, &vec![0_u8; tokens * HIDDEN * 4]);
        runner
            .submit(&[half(activation.va(), rows.va(), HIDDEN, tokens)])
            .expect("the rows converted");
        let logits = tokens * VOCABULARY;
        // the whole head's product, as one card runs it
        let whole = upload(&runner, &vec![0xff; logits * 4]);
        runner
            .submit(&[gemm(
                &head,
                whole.va(),
                activation.va(),
                weights.va(),
                tokens,
            )])
            .expect("the whole head runs");
        let whole = whole.read_f32(0, logits).expect("read");
        assert!(
            whole.iter().all(|value| value.is_finite()),
            "{tokens} tokens: every logit a number"
        );
        for ranks in 2..=4 {
            assert!(head_splits(&head, VOCABULARY, ranks));
            let together = upload(&runner, &vec![0xff; logits * 4]);
            for rank in 0..ranks {
                let group = TensorRank::new(rank, ranks).expect("a rank");
                let rows = head_share(&head, group).expect("a share");
                let plane = rows_share(&head, rows.clone()).expect("a whole run");
                let product = |output: u64| {
                    let product = gemm(
                        &plane,
                        output + (rows.start * 4) as u64,
                        activation.va(),
                        weights.va(),
                        tokens,
                    );
                    // the single row writes its share in place; a tile's rows are strided to the vocabulary
                    if tokens == 1 {
                        product
                    } else {
                        with_output_stride(product, VOCABULARY)
                    }
                };
                let alone = upload(&runner, &vec![0xff; logits * 4]);
                runner
                    .submit(&[product(alone.va()), product(together.va())])
                    .expect("the share runs");
                let alone = alone.read_f32(0, logits).expect("read");
                let mut differing = 0;
                let mut outside = 0;
                for (at, (mine, theirs)) in alone.iter().zip(&whole).enumerate() {
                    if rows.contains(&(at % VOCABULARY)) {
                        differing += usize::from(mine.to_bits() != theirs.to_bits());
                    } else {
                        outside += usize::from(mine.to_bits() != u32::MAX);
                    }
                }
                assert_eq!(
                    (differing, outside),
                    (0, 0),
                    "{tokens} tokens, rank {rank} of {ranks} ({rows:?}): its rows the whole head's, no other row written"
                );
            }
            let together = together.read_f32(0, logits).expect("read");
            let differing = together
                .iter()
                .zip(&whole)
                .filter(|(split, unsplit)| split.to_bits() != unsplit.to_bits())
                .count();
            println!("head split tokens={tokens} ranks={ranks} differing={differing}");
            assert_eq!(
                differing, 0,
                "{tokens} tokens over {ranks} ranks: the shares together are the whole head"
            );
        }
    }
}
