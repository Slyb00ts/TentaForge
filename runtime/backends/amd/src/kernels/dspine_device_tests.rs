// =============================================================================
// File: dspine_device_tests.rs
// Description: The DSpine drafter's programs on the card (TF-P02-104 S3): the code bridge's normalization, message and write against the CPU model of their arithmetic, and the causal windowed block attention against a binary64 attention and against its own mask.
// Example: cargo test -p tenta-backend-amd --features amd --lib dspine_device -- --ignored --nocapture
// =============================================================================

//! **What each program promises** (`evidence/TF-P02-104/amd-dspine-drafter-design-20261108.md`,
//! sections 3.3 and 3.4; `tools/kernel-forge/src/kernels/dspine.rs` states the order of every sum):
//!
//! - `DspineFinish` is `fma(rms, delta, u)` a value and leaves a block's first row: **bit for bit**
//!   its model, which has no transcendental instruction.
//! - `DspineRowScale` and `DspineMessage` are their models' operations in their models' order;
//!   `kernel-forge`'s wave interpreter holds them to the models bit for bit with correctly rounded
//!   `v_sqrt_f32`, `v_rcp_f32` and `v_exp_f32`. The card's are within an ulp or two of those, so here
//!   the norm is held within 2 ulp and every value within 8 ulp of the model, and a block's first
//!   message row is held to exact zeros.
//! - `AttentionFlashDspine` answers every head of every row of a 16-row block within `5e-3` of a
//!   binary64 softmax over the keys a query may see — the context and the block's rows up to its own,
//!   at most 8,191 positions behind it — over a paged cache whose block table is not the identity
//!   (the tolerance the other prompt attentions are held to; its sums are the matrix unit's). **Its
//!   mask is exact**: a key one position past every row's window and a block row past a query move
//!   no bit of the rows that must not see them.

use super::chunk::RowVa;
use super::dflash::{DSPINE_KEY_SPLITS, DSPINE_SPLIT_REGION};
use super::gemm::{half_bits, half_value};
use super::program::{Dispatch, Program};
use super::qwen::{DispatchRunner, attention_flash_wide_arguments};
use crate::memory::MemoryBuffer;

/// The DSpine block: its rows, heads, head width, key heads and window (`config.json`).
const BLOCK: usize = 16;
const HEADS: usize = 32;
const HEAD: usize = 128;
const KV_HEADS: usize = 8;
const KV_ROW: usize = KV_HEADS * HEAD;
const QUERY_ROW: usize = HEADS * HEAD;
const WINDOW: usize = 8192;
/// Positions one cache block holds.
const POSITIONS: usize = 16;
const ATTENTION_TOLERANCE: f64 = 5e-3;
/// Where the split attention reads its scratch region in its argument block.
const SPLIT_ARGUMENT: usize = 40;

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

/// How many representable `f32` steps lie between `a` and `b` (both finite, same sign or zero).
fn ulps(a: f32, b: f32) -> u32 {
    if a == b {
        return 0;
    }
    let key = |x: f32| {
        let bits = x.to_bits() as i64;
        if bits < 0x8000_0000 {
            bits
        } else {
            0x8000_0000 - bits
        }
    };
    (key(a) - key(b)).unsigned_abs() as u32
}

// ---------------------------------------------------------------------------------------------
// The code bridge
// ---------------------------------------------------------------------------------------------

const THREADS: usize = 256;
const ROW_STEP: usize = THREADS * 4;

/// `DspineRowScale`'s order: four consecutive elements of every 1,024 a thread, fused, then the
/// halving fold of the 256 partials.
fn sum_of_squares(row: &[f32]) -> f32 {
    let mut partial = vec![0.0_f32; THREADS];
    for chunk in row.chunks(ROW_STEP) {
        for (thread, slot) in partial.iter_mut().enumerate() {
            for element in 0..4 {
                let x = chunk[thread * 4 + element];
                *slot = x.mul_add(x, *slot);
            }
        }
    }
    let mut stride = THREADS / 2;
    while stride >= 1 {
        for thread in 0..stride {
            partial[thread] += partial[thread + stride];
        }
        stride /= 2;
    }
    partial[0]
}

fn row_scale_arguments(
    out: u64,
    input: u64,
    norms: u64,
    width: usize,
    inverse: f32,
    epsilon: f32,
    scale: f32,
) -> Vec<(usize, u64)> {
    vec![
        (0, out),
        (8, input),
        (16, norms),
        (24, width as u64 | (u64::from(inverse.to_bits()) << 32)),
        (
            32,
            u64::from(epsilon.to_bits()) | (u64::from(scale.to_bits()) << 32),
        ),
    ]
}

/// **The normalization of the bridge's read and of its code, on the card, against the model.**
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn the_bridge_normalization_answers_its_model() {
    let mut runner = DispatchRunner::open().expect("a card");
    for (width, inverse, scale, rows) in [
        (5_120_usize, 1.0 / 5_120.0_f32, 1.0_f32, 32_usize),
        (1_024, 1.0, 32.0, 32),
    ] {
        let input: Vec<f32> = (0..rows * width)
            .map(|at| pseudo_random(0xd5, at) * (1.0 + (at / width) as f32))
            .collect();
        let source = upload(&runner, &floats(&input));
        let out = upload(&runner, &vec![0xff; rows * width * 4]);
        let norms = upload(&runner, &vec![0xff; rows * 4]);
        runner
            .submit(&[Dispatch {
                program: Program::DspineRowScale,
                barrier: true,
                workgroups: rows as u32,
                arguments: row_scale_arguments(
                    out.va(),
                    source.va(),
                    norms.va(),
                    width,
                    inverse,
                    1e-6,
                    scale,
                ),
            }])
            .expect("the normalization runs");
        let got = out.read_f32(0, rows * width).expect("read");
        let got_norms = norms.read_f32(0, rows).expect("read");
        let (mut worst_norm, mut worst) = (0, 0);
        for row in 0..rows {
            let values = &input[row * width..(row + 1) * width];
            let norm = (sum_of_squares(values) * inverse)
                .max(f32::MIN_POSITIVE)
                .sqrt();
            worst_norm = worst_norm.max(ulps(got_norms[row], norm));
            let factor = scale * (1.0 / (norm + 1e-6));
            for (column, x) in values.iter().enumerate() {
                worst = worst.max(ulps(got[row * width + column], factor * x));
            }
        }
        println!("dspine-row-scale width={width} norm_ulps={worst_norm} value_ulps={worst}");
        assert!(worst_norm <= 2, "a norm {worst_norm} ulp from the model");
        assert!(worst <= 8, "a value {worst} ulp from the model");
    }
}

/// **The message, on the card, against the model; a block's first row is zeros.**
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn the_bridge_message_answers_its_model_and_zeroes_a_blocks_first_row() {
    const RANK: usize = 512;
    let mut runner = DispatchRunner::open().expect("a card");
    let rows = 3 * BLOCK;
    let packed: Vec<f32> = (0..rows * 3 * RANK)
        .map(|at| pseudo_random(0xd6, at) * 3.0)
        .collect();
    let bias: Vec<f32> = (0..RANK).map(|at| pseudo_random(0xd7, at)).collect();
    let packed_buffer = upload(&runner, &floats(&packed));
    let bias_buffer = upload(&runner, &floats(&bias));
    let out = upload(&runner, &vec![0xff; rows * RANK * 4]);
    runner
        .submit(&[Dispatch {
            program: Program::DspineMessage,
            barrier: true,
            workgroups: rows as u32,
            arguments: vec![
                (0, out.va()),
                (8, packed_buffer.va()),
                (16, bias_buffer.va()),
                (24, RANK as u64 | (((BLOCK - 1) as u64) << 32)),
            ],
        }])
        .expect("the message runs");
    let got = out.read_f32(0, rows * RANK).expect("read");
    let negated = f32::from_bits(0xbfb8_aa3b);
    let mut worst = 0;
    for row in 0..rows {
        for j in 0..RANK {
            let value = got[row * RANK + j];
            if row % BLOCK == 0 {
                assert_eq!(value.to_bits(), 0, "row {row} element {j} is not zero");
                continue;
            }
            let q = packed[row * 3 * RANK + j];
            let s = packed[(row - 1) * 3 * RANK + RANK + j];
            let v = packed[(row - 1) * 3 * RANK + 2 * RANK + j];
            let e = (f64::from(negated * ((q + s) + bias[j])).exp2()) as f32;
            let expected = (1.0 / (1.0 + e)) * v;
            worst = worst.max(ulps(value, expected));
        }
    }
    println!("dspine-message rows={rows} value_ulps={worst}");
    assert!(worst <= 8, "a message value {worst} ulp from the model");
}

/// **The write, on the card: `fma(rms, delta, u)` bit for bit, a block's first row untouched.**
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn the_bridge_write_is_its_model_bit_for_bit() {
    const WIDTH: usize = 5_120;
    let mut runner = DispatchRunner::open().expect("a card");
    let rows = 2 * BLOCK;
    let residual: Vec<f32> = (0..rows * WIDTH)
        .map(|at| pseudo_random(0xd8, at))
        .collect();
    let delta: Vec<f32> = (0..rows * WIDTH)
        .map(|at| pseudo_random(0xd9, at))
        .collect();
    let norms: Vec<f32> = (0..rows).map(|row| 0.25 + row as f32 / 7.0).collect();
    let residual_buffer = upload(&runner, &floats(&residual));
    let delta_buffer = upload(&runner, &floats(&delta));
    let norms_buffer = upload(&runner, &floats(&norms));
    runner
        .submit(&[Dispatch {
            program: Program::DspineFinish,
            barrier: true,
            workgroups: rows as u32,
            arguments: vec![
                (0, residual_buffer.va()),
                (8, delta_buffer.va()),
                (16, norms_buffer.va()),
                (24, WIDTH as u64 | (((BLOCK - 1) as u64) << 32)),
            ],
        }])
        .expect("the write runs");
    let got = residual_buffer.read_f32(0, rows * WIDTH).expect("read");
    for (row, norm) in norms.iter().enumerate() {
        for column in 0..WIDTH {
            let at = row * WIDTH + column;
            let expected = if row % BLOCK == 0 {
                residual[at]
            } else {
                norm.mul_add(delta[at], residual[at])
            };
            assert_eq!(
                got[at].to_bits(),
                expected.to_bits(),
                "row {row} column {column}"
            );
        }
    }
    println!("dspine-finish rows={rows} every value its model's bits");
}

// ---------------------------------------------------------------------------------------------
// The causal windowed attention
// ---------------------------------------------------------------------------------------------

/// A block table that is not the identity: entry `i` names block `blocks - 1 - i`.
fn reversed_table(blocks: usize) -> Vec<u32> {
    (0..blocks)
        .map(|entry| (blocks - 1 - entry) as u32)
        .collect()
}

/// The keys and values of a context of `positions` positions (the block's own rows included),
/// paged by `table`, with `changed` (a position) holding other values.
struct Cache {
    keys: MemoryBuffer,
    values: MemoryBuffer,
    table: MemoryBuffer,
    region: MemoryBuffer,
}

fn key(position: usize, element: usize, salt: u64) -> f32 {
    half_value(half_bits(
        pseudo_random(0xe1 ^ salt, position * KV_ROW + element) * 0.4,
    ))
}

fn value(position: usize, element: usize, salt: u64) -> f32 {
    half_value(half_bits(pseudo_random(
        0xe2 ^ salt,
        position * KV_ROW + element,
    )))
}

fn query(row: usize, element: usize) -> f32 {
    pseudo_random(0xe3, row * QUERY_ROW + element) * 0.4
}

/// The salt of `position`'s keys and values: zero except at `changed`.
fn salt(position: usize, changed: Option<usize>) -> u64 {
    if Some(position) == changed { 0x77 } else { 0 }
}

fn cache(runner: &DispatchRunner, positions: usize, changed: Option<usize>) -> Cache {
    let blocks = positions.div_ceil(POSITIONS) + 1;
    let table = reversed_table(blocks);
    let mut keys = vec![0_u16; blocks * POSITIONS * KV_ROW];
    let mut values = vec![0_u16; blocks * POSITIONS * KV_ROW];
    for position in 0..positions {
        let at = (table[position / POSITIONS] as usize * POSITIONS + position % POSITIONS) * KV_ROW;
        let salt = salt(position, changed);
        for element in 0..KV_ROW {
            keys[at + element] = half_bits(key(position, element, salt));
            values[at + element] = half_bits(value(position, element, salt));
        }
    }
    let halves =
        |words: &[u16]| -> Vec<u8> { words.iter().flat_map(|word| word.to_le_bytes()).collect() };
    let table_bytes: Vec<u8> = table.iter().flat_map(|entry| entry.to_le_bytes()).collect();
    Cache {
        keys: upload(runner, &halves(&keys)),
        values: upload(runner, &halves(&values)),
        table: upload(runner, &table_bytes),
        region: upload(runner, &vec![0; DSPINE_SPLIT_REGION]),
    }
}

/// `AttentionFlashDspine` over the block of [`BLOCK`] queries at `first`, row-major.
fn attend_on_card(runner: &mut DispatchRunner, cache: &Cache, first: usize) -> Vec<f32> {
    let queries: Vec<f32> = (0..BLOCK * QUERY_ROW)
        .map(|index| query(index / QUERY_ROW, index % QUERY_ROW))
        .collect();
    let input = upload(runner, &floats(&queries));
    let output = upload(runner, &vec![0xff; BLOCK * QUERY_ROW * 4]);
    let mut arguments = attention_flash_wide_arguments(
        output.va(),
        input.va(),
        cache.keys.va(),
        cache.values.va(),
        first,
        0,
        BLOCK,
        RowVa::flat(cache.table.va()),
    );
    arguments.push((SPLIT_ARGUMENT, cache.region.va()));
    runner
        .submit(&[Dispatch {
            program: Program::AttentionFlashDspine,
            barrier: true,
            workgroups: (BLOCK.div_ceil(16) * HEADS * DSPINE_KEY_SPLITS) as u32,
            arguments,
        }])
        .expect("the block attention runs");
    output.read_f32(0, BLOCK * QUERY_ROW).expect("read")
}

/// A binary64 softmax of head `head` of block row `row` at position `first + row`, over the keys
/// it may see: `max(0, p - 8191) ..= p`.
fn attend_on_host(first: usize, row: usize, head: usize, changed: Option<usize>) -> Vec<f64> {
    let position = first + row;
    let kv_head = head / (HEADS / KV_HEADS);
    let scale = 1.0 / (HEAD as f64).sqrt();
    let q: Vec<f64> = (0..HEAD)
        .map(|d| f64::from(half_value(half_bits(query(row, head * HEAD + d)))))
        .collect();
    let oldest = (position + 1).saturating_sub(WINDOW);
    let scores: Vec<f64> = (oldest..=position)
        .map(|step| {
            let salt = salt(step, changed);
            (0..HEAD)
                .map(|d| q[d] * f64::from(key(step, kv_head * HEAD + d, salt)))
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
                    let step = oldest + index;
                    weight * f64::from(value(step, kv_head * HEAD + d, salt(step, changed)))
                })
                .sum::<f64>()
                / total
        })
        .collect()
}

/// **The block attention answers the reference, causally and within its window.**
///
/// A block at position 0 (no context), at 21 (off a tile), at 8,180 (the window not yet full for
/// its first rows, full for its last) and at 9,000 (every row's window full, its start inside a
/// tile), every head of every row within `5e-3` of [`attend_on_host`], over a reversed table.
///
/// **Mutation caught:** the DFlash program (non-causal, radius 2047) in its place, a window off by
/// one either way, or an identity table assumed.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn the_block_attention_is_causal_and_windowed() {
    let mut runner = DispatchRunner::open().expect("a card");
    for first in [0_usize, 21, 8_180, 9_000] {
        let cache = cache(&runner, first + BLOCK, None);
        let got = attend_on_card(&mut runner, &cache, first);
        let mut worst = 0.0_f64;
        for row in 0..BLOCK {
            for head in 0..HEADS {
                let expected = attend_on_host(first, row, head, None);
                for (d, want) in expected.iter().enumerate() {
                    let have = f64::from(got[row * QUERY_ROW + head * HEAD + d]);
                    worst = worst.max((have - want).abs());
                }
            }
        }
        println!("dspine-attention first={first} worst={worst:.2e}");
        assert!(worst <= ATTENTION_TOLERANCE, "first {first}: {worst}");
    }
}

/// **The mask is exact.** At a block from 9,000: the keys and values of position 9,000 - 8,192 (one
/// past row 0's window, so past every row's) move no bit of any row; those of the block's last row
/// (position 9,015) move no bit of rows 0 to 14, which may not see it; and those of position
/// 9,000 - 8,191 (row 0's oldest key, past every other row's window) move row 0 and no bit of rows 1
/// to 15.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn the_block_attentions_mask_moves_no_bit_it_must_not() {
    let mut runner = DispatchRunner::open().expect("a card");
    let first = 9_000;
    let positions = first + BLOCK;
    let base = cache(&runner, positions, None);
    let reference = attend_on_card(&mut runner, &base, first);
    let row_bits = |rows: &[f32], row: usize| -> Vec<u32> {
        rows[row * QUERY_ROW..(row + 1) * QUERY_ROW]
            .iter()
            .map(|value| value.to_bits())
            .collect()
    };
    for (changed, unmoved, moved) in [
        (first - WINDOW, 0..BLOCK, None),
        (first + BLOCK - 1, 0..BLOCK - 1, Some(BLOCK - 1)),
        (first + 1 - WINDOW, 1..BLOCK, Some(0)),
    ] {
        let other = cache(&runner, positions, Some(changed));
        let got = attend_on_card(&mut runner, &other, first);
        for row in unmoved.clone() {
            assert_eq!(
                row_bits(&got, row),
                row_bits(&reference, row),
                "position {changed} moved row {row}"
            );
        }
        if let Some(row) = moved {
            assert_ne!(
                row_bits(&got, row),
                row_bits(&reference, row),
                "position {changed} did not reach row {row}"
            );
        }
        println!(
            "dspine-attention-mask changed={changed} rows={unmoved:?} unmoved moved={moved:?}"
        );
    }
}

// ---------------------------------------------------------------------------------------------
// The base logits over a quantized head
// ---------------------------------------------------------------------------------------------

/// The frozen Qwen 3.8 27B Q4_K_M, whose head is `Q6_K` (GGUF type 14).
fn q4_k_m_target_file() -> &'static str {
    tenta_test_models::path("bench/qwen38-27b-Q4_K_M.gguf")
}

/// **`Q6Rerank` over `head` (a resident `Q6_K` plane of `steps` steps) on the card**: each row of
/// `activations` (padded to whole 16-token tiles) given `ids`' sixteen candidates (the head's rows),
/// their base logits answered `[rows, 16]`.
fn q6_rerank_on_card(
    runner: &mut DispatchRunner,
    head: &MemoryBuffer,
    steps: usize,
    activations: &[Vec<f32>],
    ids: &[u32],
) -> Vec<f32> {
    use super::rerank as r;
    let columns = steps * 256;
    let mut padded = activations.to_vec();
    padded.resize(activations.len().next_multiple_of(16), vec![0.0; columns]);
    let tile = upload(
        runner,
        &super::gemm::reference_half_activation_tile(&padded, columns).expect("a tile"),
    );
    let indices: Vec<u8> = ids.iter().flat_map(|id| id.to_le_bytes()).collect();
    let indices = upload(runner, &indices);
    let values = upload(runner, &vec![0_u8; ids.len() * 4]);
    runner
        .submit(&[Dispatch {
            program: Program::Q6Rerank,
            barrier: true,
            workgroups: (ids.len() / (r::RERANK_THREADS / 32)) as u32,
            arguments: vec![
                (r::RERANK_VALUES_ARGUMENT, values.va()),
                (r::RERANK_INDICES_ARGUMENT, indices.va()),
                (r::RERANK_ACTIVATION_ARGUMENT, tile.va()),
                (r::RERANK_WEIGHTS_ARGUMENT, head.va()),
                (r::RERANK_STEPS_ARGUMENT, steps as u64 | (4 << 32)),
                (r::RERANK_SLICE_ARGUMENT, 0),
                (r::RERANK_SCATTER_ARGUMENT, 0),
                (r::RERANK_SCATTER_STRIDE_ARGUMENT, 0),
            ],
        }])
        .expect("the rerank runs");
    values.read_f32(0, ids.len()).expect("read")
}

/// **`Q6Rerank` answers every candidate the registry's decode of its `Q6_K` row dotted with its
/// half-precision activation row in the rerank's order, bit for bit, and a row's values are the same
/// alone and beside 47 others** (TF-P02-104, DSpine over a quantized head): a synthetic head of 8,192
/// rows of 5,120 columns (`d` a normal half of either sign near 2^-11, every other byte random), and the
/// first 8,192 rows of the frozen Q4_K_M's own `Q6_K` head where that file is on the machine; 48
/// activation rows over three token tiles, sixteen candidates a row, one row again alone.
///
/// **Mutation caught:** any element decoded otherwise than `dequantize_row_q6_K` (a nibble, a high
/// pair, a scale, `d`, the bias of 32, the product order), a candidate's row or a token's tile row
/// addressed wrongly, or a sum taken in another order: a value differs.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn the_q6_rerank_is_the_hosts_dot_of_the_decoded_row() {
    use super::rerank::reference::{Q6_BLOCK_BYTES, lane_sum, q6_resident, q6_row};
    const ROWS: usize = 8_192;
    const STEPS: usize = 20;
    const TOKENS: usize = 48;
    let columns = STEPS * 256;
    let mut runner = DispatchRunner::open().expect("a card");
    let mut seed = 0x9e37_79b9_u32;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        seed
    };
    let mut synthetic: Vec<u8> = (0..ROWS * STEPS * Q6_BLOCK_BYTES)
        .map(|_| next() as u8)
        .collect();
    for block in synthetic.as_chunks_mut::<Q6_BLOCK_BYTES>().0 {
        let d = 0x1000_u16 | (next() as u16 & 0x83ff);
        block[208..210].copy_from_slice(&d.to_le_bytes());
    }
    let mut heads = vec![("synthetic", q6_resident(&synthetic, ROWS, STEPS))];
    drop(synthetic);
    if std::path::Path::new(q4_k_m_target_file()).exists() {
        let model =
            tenta_reference::gguf::ReferenceGguf::open(q4_k_m_target_file()).expect("the target");
        let tensor = model.tensor("output.weight").expect("the head");
        assert_eq!(tensor.columns().expect("columns"), columns);
        let stored = model.read_rows(tensor, 0, ROWS).expect("the head's rows");
        assert_eq!(stored.len(), ROWS * STEPS * Q6_BLOCK_BYTES, "a Q6_K head");
        heads.push(("q4_k_m", q6_resident(&stored, ROWS, STEPS)));
    } else {
        println!(
            "q6-rerank {q4_k_m_target_file} absent: the synthetic head alone",
            q4_k_m_target_file = q4_k_m_target_file()
        );
    }
    let activations: Vec<Vec<f32>> = (0..TOKENS)
        .map(|token| {
            (0..columns)
                .map(|column| {
                    super::gemm::half_value(super::gemm::half_bits(pseudo_random(
                        0x60 + token as u64,
                        column,
                    )))
                })
                .collect()
        })
        .collect();
    let ids: Vec<u32> = (0..TOKENS * 16).map(|_| next() % ROWS as u32).collect();
    for (name, head) in &heads {
        let plane = upload(&runner, head);
        let got = q6_rerank_on_card(&mut runner, &plane, STEPS, &activations, &ids);
        for (at, id) in ids.iter().enumerate() {
            let expected = lane_sum(&q6_row(head, *id as usize, STEPS), &activations[at / 16]);
            assert_eq!(
                got[at].to_bits(),
                expected.to_bits(),
                "{name}: candidate {at} (row {id}): {} against {expected}",
                got[at]
            );
        }
        // one row again, alone
        let row = 37;
        let alone = q6_rerank_on_card(
            &mut runner,
            &plane,
            STEPS,
            &activations[row..=row],
            &ids[row * 16..(row + 1) * 16],
        );
        for (index, value) in alone.iter().enumerate() {
            assert_eq!(
                value.to_bits(),
                got[row * 16 + index].to_bits(),
                "{name}: row {row} candidate {index} alone"
            );
        }
        println!(
            "q6-rerank head={name} candidates={} every value the host's bits, row {row} alone the same",
            ids.len()
        );
    }
}
