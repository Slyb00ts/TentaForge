// =============================================================================
// File: llama-bidirectional-ops.rs
// Description: Checks the Llama bidirectional encoders' four device programs against host arithmetic before the engine chains them: the bidirectional prompt attention at 32 heads of 64, the 512-wide cache append, the table rotary over adjacent pairs, and the row mean.
// Example: cargo run --release -p tenta-backend-amd --features amd,conformance --example llama-bidirectional-ops
// =============================================================================

//! **One program at a time, on the shapes Nemotron uses** (TF-P02-079), as `qwen3-ops` checks
//! dense qwen3's: a defect is attributed before any two programs are chained.
//!
//! - `AttentionFlashH64x32Bidirectional` against `tenta_reference::qwen::attend` over every key of
//!   the chunk, for chunks from position zero (the encoder's case) and one from position 21 (the
//!   bound is the chunk's last position, not the query's). The cache is half precision and so is
//!   the program's arithmetic, so the reference reads the same halves and the tolerance is the
//!   causal programs' `5e-3`.
//! - `KvAppendBatched512` against the halves of its sources, bit for bit, at the positions it owns,
//!   and the positions before them left as they were.
//! - `RotaryPairsTable` against the reference's own rotate-half in `f64` at Nemotron's Llama-3
//!   frequencies, on a head the converter's permutation laid out in adjacent pairs: the device's
//!   answer, permuted back, is the reference's. The table holds each pair's rate in turns a position
//!   as a high and a low `f32` part and the program compensates the turn, so the tolerance is
//!   `5e-5` at positions from 0 to 131,015 (TF-P02-079 review L-3).
//! - `RowMean` against the same sum in the same order on the host, bit for bit.

use std::io;
use tenta_backend_amd::kernels::chunk::RowVa;
use tenta_backend_amd::kernels::gemm::{half_bits, half_value};
use tenta_backend_amd::kernels::program::{Dispatch, Program};
use tenta_backend_amd::kernels::qwen::{
    DispatchRunner, attention_flash_wide_arguments, kv_append_arguments,
    rotary_pairs_table_arguments, row_mean_arguments,
};
use tenta_reference::llama::{Llama3Scaling, LlamaShape};
use tenta_reference::qwen::attend;

const KV_HEADS: usize = 8;
const QUERY_HEADS: usize = 32;
const HEAD_WIDTH: usize = 64;
const CACHE_ROW: usize = KV_HEADS * HEAD_WIDTH;

fn pseudo_random(seed: u64, index: usize) -> f32 {
    let mut value = seed
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(index as u64)
        .wrapping_mul(1_442_695_040_888_963_407);
    value ^= value >> 33;
    ((value % 2_003) as f32 - 1_001.0) / 512.0
}

fn write_floats(
    buffer: &mut tenta_backend_amd::memory::MemoryBuffer,
    values: &[f32],
) -> io::Result<()> {
    let bytes: Vec<u8> = values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    buffer.write(0, &bytes)
}

fn write_halves(
    buffer: &mut tenta_backend_amd::memory::MemoryBuffer,
    values: &[f32],
) -> io::Result<()> {
    let bytes: Vec<u8> = values
        .iter()
        .flat_map(|value| half_bits(*value).to_le_bytes())
        .collect();
    buffer.write(0, &bytes)
}

fn through_half(values: &[f32]) -> Vec<f32> {
    values
        .iter()
        .map(|value| half_value(half_bits(*value)))
        .collect()
}

fn read_floats(
    buffer: &tenta_backend_amd::memory::MemoryBuffer,
    count: usize,
) -> io::Result<Vec<f32>> {
    let mut values = vec![0.0f32; count];
    for (index, slot) in values.iter_mut().enumerate() {
        *slot = f32::from_bits(buffer.read_u32_volatile(index * 4)?);
    }
    Ok(values)
}

fn read_halves(
    buffer: &tenta_backend_amd::memory::MemoryBuffer,
    count: usize,
) -> io::Result<Vec<u16>> {
    let mut halves = Vec::with_capacity(count);
    for word in 0..count.div_ceil(2) {
        let bits = buffer.read_u32_volatile(word * 4)?;
        halves.push(bits as u16);
        halves.push((bits >> 16) as u16);
    }
    halves.truncate(count);
    Ok(halves)
}

fn compare(name: &str, native: &[f32], reference: &[f32], tolerance: f32) -> io::Result<()> {
    if native.len() != reference.len() || native.is_empty() {
        return Err(io::Error::other(format!(
            "{name} produced {} values against a reference of {}",
            native.len(),
            reference.len()
        )));
    }
    let mut worst = 0.0f32;
    for (got, want) in native.iter().zip(reference) {
        if !got.is_finite() {
            return Err(io::Error::other(format!("{name} produced {got}")));
        }
        worst = worst.max((got - want).abs());
    }
    println!(
        "llama_bidirectional_ops {name} values={} max_error={worst:.9}",
        native.len()
    );
    if !worst.le(&tolerance) {
        return Err(io::Error::other(format!(
            "{name} departs from the reference by {worst}, past {tolerance}"
        )));
    }
    Ok(())
}

/// One chunk of `chunk` queries from position `first`, every query over every key up to the
/// chunk's last position.
fn check_attention(runner: &mut DispatchRunner, first: usize, chunk: usize) -> io::Result<()> {
    let depth = first + chunk;
    // The program walks whole sixteen-key tiles; the positions past `depth` hold values the mask
    // must exclude, so they are not zero here.
    let padded = depth.div_ceil(16) * 16 + 16;
    let queries: Vec<f32> = (0..chunk * QUERY_HEADS * HEAD_WIDTH)
        .map(|index| pseudo_random(0x4c1 + first as u64, index) * 0.4)
        .collect();
    let keys: Vec<f32> = (0..padded * CACHE_ROW)
        .map(|index| pseudo_random(0x4c2, index) * 0.4)
        .collect();
    let values: Vec<f32> = (0..padded * CACHE_ROW)
        .map(|index| pseudo_random(0x4c3, index))
        .collect();
    let mut q_dev = runner.allocate((queries.len() * 4) as u64)?;
    let mut k_dev = runner.allocate((keys.len() * 2) as u64)?;
    let mut v_dev = runner.allocate((values.len() * 2) as u64)?;
    let out = runner.allocate((queries.len() * 4) as u64)?;
    write_floats(&mut q_dev, &queries)?;
    write_halves(&mut k_dev, &keys)?;
    write_halves(&mut v_dev, &values)?;
    let keys = through_half(&keys);
    let values = through_half(&values);
    let blocks = padded.div_ceil(16);
    let mut row = runner.allocate((blocks * 4) as u64)?;
    let entries: Vec<u8> = (0..blocks as u32).flat_map(u32::to_le_bytes).collect();
    row.write(0, &entries)?;
    runner.submit(&[Dispatch {
        program: Program::AttentionFlashH64x32Bidirectional,
        barrier: true,
        workgroups: (chunk.div_ceil(16) * QUERY_HEADS) as u32,
        arguments: attention_flash_wide_arguments(
            out.va(),
            q_dev.va(),
            k_dev.va(),
            v_dev.va(),
            first,
            0,
            chunk,
            RowVa::flat(row.va()),
        ),
    }])?;
    let native = read_floats(&out, queries.len())?;
    let group = QUERY_HEADS / KV_HEADS;
    let mut expected = vec![0.0f32; queries.len()];
    for token in 0..chunk {
        for head in 0..QUERY_HEADS {
            let kv = head / group;
            let mut key_run = Vec::with_capacity(depth * HEAD_WIDTH);
            let mut value_run = Vec::with_capacity(depth * HEAD_WIDTH);
            for step in 0..depth {
                let base = step * CACHE_ROW + kv * HEAD_WIDTH;
                key_run.extend_from_slice(&keys[base..base + HEAD_WIDTH]);
                value_run.extend_from_slice(&values[base..base + HEAD_WIDTH]);
            }
            let at = (token * QUERY_HEADS + head) * HEAD_WIDTH;
            attend(
                &queries[at..at + HEAD_WIDTH],
                &key_run,
                &value_run,
                depth,
                &mut expected[at..at + HEAD_WIDTH],
            );
        }
    }
    compare(
        &format!("attention_bidirectional_first{first}_chunk{chunk}"),
        &native,
        &expected,
        5.0e-3,
    )
}

/// `rows` staging rows appended from position `first` (a whole block): the cache's halves at
/// those positions are the sources' halves, and the block before them is untouched.
fn check_append(runner: &mut DispatchRunner, first: usize, rows: usize) -> io::Result<()> {
    let positions = first + rows + 16;
    let keys: Vec<f32> = (0..rows * CACHE_ROW)
        .map(|index| pseudo_random(0x4d1, index))
        .collect();
    let values: Vec<f32> = (0..rows * CACHE_ROW)
        .map(|index| pseudo_random(0x4d2, index))
        .collect();
    let mut key_source = runner.allocate((keys.len() * 4) as u64)?;
    let mut value_source = runner.allocate((values.len() * 4) as u64)?;
    write_floats(&mut key_source, &keys)?;
    write_floats(&mut value_source, &values)?;
    let mut key_cache = runner.allocate((positions * CACHE_ROW * 2) as u64)?;
    let mut value_cache = runner.allocate((positions * CACHE_ROW * 2) as u64)?;
    key_cache.write(0, &vec![0u8; positions * CACHE_ROW * 2])?;
    value_cache.write(0, &vec![0u8; positions * CACHE_ROW * 2])?;
    let blocks = positions.div_ceil(16);
    let mut row = runner.allocate((blocks * 4) as u64)?;
    let entries: Vec<u8> = (0..blocks as u32).flat_map(u32::to_le_bytes).collect();
    row.write(0, &entries)?;
    runner.submit(&[Dispatch {
        program: Program::KvAppendBatched512,
        barrier: true,
        workgroups: (rows * CACHE_ROW / 256) as u32,
        arguments: kv_append_arguments(
            key_cache.va(),
            value_cache.va(),
            key_source.va(),
            value_source.va(),
            first,
            0,
            RowVa::flat(row.va()),
        ),
    }])?;
    let (got_keys, got_values) = (
        read_halves(&key_cache, positions * CACHE_ROW)?,
        read_halves(&value_cache, positions * CACHE_ROW)?,
    );
    let mut differing = 0usize;
    for (got, source) in [(&got_keys, &keys), (&got_values, &values)] {
        for (index, half) in got.iter().enumerate() {
            let position = index / CACHE_ROW;
            let want = if (first..first + rows).contains(&position) {
                half_bits(source[index - first * CACHE_ROW])
            } else {
                0
            };
            differing += usize::from(*half != want);
        }
    }
    println!(
        "llama_bidirectional_ops append_512 first={first} rows={rows} values={} differing_bits={differing}",
        2 * positions * CACHE_ROW
    );
    if differing != 0 {
        return Err(io::Error::other(format!(
            "KvAppendBatched512 differs in {differing} halves"
        )));
    }
    Ok(())
}

/// Nemotron's shape as the reference reads it, for its Llama-3 frequencies.
fn nemotron_shape() -> LlamaShape {
    LlamaShape {
        layers: 16,
        hidden: 2048,
        feed_forward: 8192,
        query_heads: QUERY_HEADS,
        kv_heads: KV_HEADS,
        head_dim: HEAD_WIDTH,
        vocabulary: 128_256,
        epsilon: 1e-5,
        rope_base: 500_000.0,
        scaling: Some(Llama3Scaling {
            factor: 32.0,
            low_frequency_factor: 1.0,
            high_frequency_factor: 4.0,
            original_context: 8192.0,
        }),
        bidirectional: true,
    }
}

/// `rows` rows of `heads` heads, turned from `first`: the device turns adjacent pairs of the
/// permuted head at the table's frequencies; the reference turns the unpermuted head's halves.
fn check_rotary(
    runner: &mut DispatchRunner,
    rows: usize,
    heads: usize,
    first: usize,
) -> io::Result<()> {
    let half = HEAD_WIDTH / 2;
    let frequencies = nemotron_shape().inverse_frequencies();
    // **The table the plan writes**: each pair's rate in turns a position, a high and a low `f32`
    // part (TF-P02-079 review L-3), so the program's turn stays exact at long positions.
    let mut table: Vec<f32> = Vec::with_capacity(2 * frequencies.len());
    for frequency in &frequencies {
        let turns = frequency / std::f64::consts::TAU;
        let high = turns as f32;
        table.push(high);
        table.push((turns - f64::from(high)) as f32);
    }
    // The heads as Hugging Face lays them out, and the same heads as the converter writes them.
    let natural: Vec<f32> = (0..rows * heads * HEAD_WIDTH)
        .map(|index| pseudo_random(0x4e1 + first as u64, index))
        .collect();
    let mut permuted = vec![0.0f32; natural.len()];
    for (head, values) in natural.as_chunks::<HEAD_WIDTH>().0.iter().enumerate() {
        for pair in 0..half {
            for side in 0..2 {
                permuted[head * HEAD_WIDTH + 2 * pair + side] = values[side * half + pair];
            }
        }
    }
    let mut values = runner.allocate((permuted.len() * 4) as u64)?;
    write_floats(&mut values, &permuted)?;
    let mut table_dev = runner.allocate((table.len() * 4) as u64)?;
    write_floats(&mut table_dev, &table)?;
    runner.submit(&[Dispatch {
        program: Program::RotaryPairsTable,
        barrier: true,
        workgroups: (rows * heads) as u32,
        arguments: rotary_pairs_table_arguments(
            values.va(),
            HEAD_WIDTH,
            HEAD_WIDTH,
            heads,
            first,
            table_dev.va(),
        ),
    }])?;
    let turned = read_floats(&values, permuted.len())?;
    // Back to the halves, and against the reference's rotate-half in `f64`.
    let mut native = vec![0.0f32; turned.len()];
    let mut expected = vec![0.0f32; turned.len()];
    for (head, values) in turned.as_chunks::<HEAD_WIDTH>().0.iter().enumerate() {
        let position = first + head / heads;
        let source = &natural[head * HEAD_WIDTH..(head + 1) * HEAD_WIDTH];
        for pair in 0..half {
            for side in 0..2 {
                native[head * HEAD_WIDTH + side * half + pair] = values[2 * pair + side];
            }
            // the angle reduced to a turn in `f64` first, so the reference itself is exact at
            // long positions
            let turns = (position as f64 * frequencies[pair] / std::f64::consts::TAU).fract();
            let (sin, cos) = (turns * std::f64::consts::TAU).sin_cos();
            let (a, b) = (f64::from(source[pair]), f64::from(source[pair + half]));
            expected[head * HEAD_WIDTH + pair] = (a * cos - b * sin) as f32;
            expected[head * HEAD_WIDTH + pair + half] = (a * sin + b * cos) as f32;
        }
    }
    compare(
        &format!("rotary_pairs_table_rows{rows}_heads{heads}_first{first}"),
        &native,
        &expected,
        // the hardware's sine and cosine, on values up to about 2 in magnitude; the same bound at
        // every position since the turn is compensated (review L-3: 3.9e-2 at 131,000 before)
        5.0e-5,
    )
}

/// The mean of `rows` rows of `width`, against the same order of sums on the host.
fn check_mean(runner: &mut DispatchRunner, rows: usize, width: usize) -> io::Result<()> {
    let source: Vec<f32> = (0..rows * width)
        .map(|index| pseudo_random(0x4f1, index))
        .collect();
    let mut source_dev = runner.allocate((source.len() * 4) as u64)?;
    write_floats(&mut source_dev, &source)?;
    let out = runner.allocate((width * 4) as u64)?;
    runner.submit(&[Dispatch {
        program: Program::RowMean,
        barrier: true,
        workgroups: width.div_ceil(256) as u32,
        arguments: row_mean_arguments(out.va(), source_dev.va(), width, rows),
    }])?;
    let native = read_floats(&out, width)?;
    let inverse = 1.0f32 / rows as f32;
    let expected: Vec<f32> = (0..width)
        .map(|column| {
            let mut sum = 0.0f32;
            for row in 0..rows {
                sum += source[row * width + column];
            }
            inverse * sum
        })
        .collect();
    let differing = native
        .iter()
        .zip(&expected)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    println!(
        "llama_bidirectional_ops row_mean rows={rows} width={width} differing_bits={differing}"
    );
    if differing != 0 {
        return Err(io::Error::other(format!(
            "RowMean differs from the host sum in {differing} of {width} values"
        )));
    }
    Ok(())
}

fn main() -> io::Result<()> {
    let mut runner = DispatchRunner::open()?;
    for (first, chunk) in [
        (0, 1),
        (0, 12),
        (0, 37),
        (0, 64),
        (0, 84),
        (0, 256),
        (21, 37),
    ] {
        check_attention(&mut runner, first, chunk)?;
    }
    check_append(&mut runner, 0, 48)?;
    check_append(&mut runner, 32, 16)?;
    check_append(&mut runner, 16, 256)?;
    check_rotary(&mut runner, 37, QUERY_HEADS, 0)?;
    check_rotary(&mut runner, 37, KV_HEADS, 0)?;
    check_rotary(&mut runner, 64, KV_HEADS, 236)?;
    // long positions: the wider pass's 8,192 and Nemotron's context of 131,072
    check_rotary(&mut runner, 16, KV_HEADS, 8_176)?;
    check_rotary(&mut runner, 16, QUERY_HEADS, 131_000)?;
    check_mean(&mut runner, 1, 2048)?;
    check_mean(&mut runner, 37, 2048)?;
    check_mean(&mut runner, 256, 1000)?;
    println!("llama_bidirectional_ops verdict=pass");
    Ok(())
}
