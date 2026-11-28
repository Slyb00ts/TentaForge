// =============================================================================
// File: qwen38-ops.rs
// Description: Checks each device operation of the Qwen 3.8 path against the exact CPU reference on the shapes the model actually uses, one operation at a time, so a defect is attributed before any of them are chained.
// Example: cargo run --release -p tenta-backend-amd --features amd --example qwen38-ops
// =============================================================================

use std::io;
use tenta_backend_amd::kernels::chunk::RowVa;
use tenta_backend_amd::kernels::gemm::{
    HALF_LANE_ORDER, half_bits as half_bits_of, half_value as half_value_of,
    reference_half_activation_tile,
};
use tenta_backend_amd::kernels::program::{Dispatch, Program};
use tenta_backend_amd::kernels::qwen::COMPARED_ELSEWHERE;
use tenta_backend_amd::kernels::qwen::{
    ATTENTION_TILE_TOKENS, DELTA_CHUNKED_SPLIT, DispatchRunner, ElementwiseOp,
    GEMM_MICRO_TOKENS_PER_TILE, GEMM_NARROW_TOKENS_PER_TILE, GEMM_Q4_ROWS_PER_GROUP,
    GEMM_Q4_TOKENS_PER_TILE, GEMM_Q6_ROWS_PER_GROUP, GEMM_Q6_TOKENS_PER_TILE,
    GEMM_Q8_ROWS_PER_GROUP, GEMM_Q8_TOKENS_PER_TILE, GEMM_Q8_WIDE_ROWS_PER_GROUP,
    RESIDENT_ROW_SHIFT, SAMPLING_ANSWER_BYTES, SAMPLING_STATE_BYTES, SAMPLING_STATUS_DRAWN,
    argmax_arguments, attention_arguments, attention_flash_wide_arguments,
    attention_sliced_arguments, attention_tiled_arguments, caller_cache_row, conv_arguments,
    delta_arguments, elementwise_flat, embed_arguments, gemm_arguments, half_arguments,
    kv_append_arguments, norm_arguments, rotary_arguments, sampling_plan, sampling_scaled_elements,
    silu_half_arguments, sliced_workgroups,
};
use tenta_backend_amd::kernels::sampling::{
    Arithmetic, DeviceSamplingAnswer, DeviceSamplingRequest, draw_on_the_device_shape,
};
use tenta_reference::qwen::{
    QwenShape, attend, conv_step, delta_net_step, l2_norm, rms_norm, rotate_head, sigmoid, silu,
    softplus,
};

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
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    buffer.write(0, &bytes)
}

/// The key and value cache is held in half precision, so a test that feeds it has to write it that
/// way and has to hold its reference to the same values — otherwise the comparison measures the
/// representation rather than the kernel.
fn write_halves(
    buffer: &mut tenta_backend_amd::memory::MemoryBuffer,
    values: &[f32],
) -> io::Result<()> {
    let mut bytes = Vec::with_capacity(values.len() * 2);
    for value in values {
        bytes.extend_from_slice(&half_bits_of(*value).to_le_bytes());
    }
    buffer.write(0, &bytes)
}

/// The same values a half-precision buffer would give back.
fn through_half(values: &[f32]) -> Vec<f32> {
    values
        .iter()
        .map(|value| half_value_of(half_bits_of(*value)))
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

/// The half-precision cache read back as the values it holds. `read_floats` would read two cache
/// entries as one float, which is how a cache test can pass while measuring nothing.
fn read_halves(
    buffer: &tenta_backend_amd::memory::MemoryBuffer,
    first: usize,
    count: usize,
) -> io::Result<Vec<f32>> {
    let mut values = vec![0.0f32; count];
    for (index, slot) in values.iter_mut().enumerate() {
        let byte = (first + index) * 2;
        let word = buffer.read_u32_volatile(byte & !3)?;
        let half = if byte.is_multiple_of(4) {
            (word & 0xffff) as u16
        } else {
            (word >> 16) as u16
        };
        *slot = half_value_of(half);
    }
    Ok(values)
}

/// The operations a comparison against the reference has actually been run for in this process.
///
/// **A name in the source is not a check.** The coverage of this example used to be proved by a
/// unit test asking whether the text `Program::<name>` occurred anywhere in this file, which
/// `str::contains` answers for seven of the twenty-six variants out of a longer variant's name —
/// `Program::HalfFlat` satisfies the search for `Program::PrefillHalf` — and which a mention inside a timing
/// block satisfies outright. The tiled `Program::Q8GemmF16` was exactly that: dispatched thirty-two
/// times against a clock inside a `TF_GEMV_RATE` block, compared with nothing, and certified as
/// covered. This set is filled by `compare` itself, so an operation counts as checked when a
/// comparison against the reference has passed for it and at no other time.
static CHECKED: std::sync::Mutex<Vec<Program>> = std::sync::Mutex::new(Vec::new());

/// Comparisons that have run, which the verdict prints so a run that checked fewer of them than the
/// last one is visible rather than absorbed.
static COMPARISONS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

fn finite_maximum_error(native: &[f32], reference: &[f32], tolerance: f32) -> io::Result<f32> {
    if native.len() != reference.len() {
        return Err(io::Error::other(format!(
            "comparison has {} native values against {} reference values",
            native.len(),
            reference.len()
        )));
    }
    if reference.is_empty() {
        return Err(io::Error::other("comparison has no values"));
    }
    if !tolerance.is_finite() || tolerance < 0.0 {
        return Err(io::Error::other(
            "comparison tolerance is not finite and non-negative",
        ));
    }
    let mut maximum = 0.0f32;
    for (index, (native, reference)) in native.iter().zip(reference).enumerate() {
        if !native.is_finite() || !reference.is_finite() {
            return Err(io::Error::other(format!(
                "comparison has a non-finite value at index {index}: native={native}, reference={reference}"
            )));
        }
        let error = (native - reference).abs();
        if !error.is_finite() {
            return Err(io::Error::other(format!(
                "comparison error is non-finite at index {index}"
            )));
        }
        maximum = maximum.max(error);
    }
    Ok(maximum)
}

/// The worst error so far, extended by one more comparison through [`finite_maximum_error`].
/// `f32::max` returns its non-NaN operand, so folding raw differences into a running maximum lets
/// a kernel that writes NaN pass; this refuses non-finite values instead (TF-P02-088 review C1-1).
fn running_maximum_error(
    worst: f32,
    native: &[f32],
    reference: &[f32],
    tolerance: f32,
) -> io::Result<f32> {
    Ok(worst.max(finite_maximum_error(native, reference, tolerance)?))
}

fn compare(
    op: Program,
    name: &str,
    native: &[f32],
    reference: &[f32],
    tolerance: f32,
) -> io::Result<()> {
    let maximum = finite_maximum_error(native, reference, tolerance)?;
    let scale = reference
        .iter()
        .fold(0.0f32, |best, value| best.max(value.abs()));
    println!("qwen38_ops {name} max_error={maximum:.9} reference_scale={scale:.4}");
    // Negated method rather than the opposite operator: a difference that is not a number has to fail this, and every comparison with one answers false.
    if !maximum.le(&tolerance) {
        return Err(io::Error::other(format!(
            "{name} disagrees with the exact CPU reference by {maximum}"
        )));
    }
    COMPARISONS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    if let Ok(mut checked) = CHECKED.lock()
        && !checked.contains(&op)
    {
        checked.push(op);
    }
    Ok(())
}

/// Every program this harness answers for that no comparison has passed for in this run.
///
/// **Not every program in the list.** Since `TF-P02-055` step two there is one list of forty-six
/// and this harness is the recurrence half's; `COMPARED_ELSEWHERE` names the eighteen the dense
/// half's own examples build directly rather than through the list. That list is a debt with a
/// question attached — see its declaration — and not a licence to certify nothing.
fn unchecked_operations() -> Vec<String> {
    let checked = CHECKED.lock().map(|set| set.clone()).unwrap_or_default();
    Program::ALL
        .iter()
        .filter(|op| !COMPARED_ELSEWHERE.contains(&op.name().as_str()))
        .filter(|op| !checked.contains(op))
        .map(|op| op.name())
        .collect()
}

/// The index of the largest element, and the lowest such index where several are equal. This is
/// what a greedy selection means; it is written from that and not from how the device walks the row.
fn greatest(values: &[f32]) -> usize {
    let mut best = 0usize;
    for (index, value) in values.iter().enumerate() {
        if *value > values[best] {
            best = index;
        }
    }
    best
}

/// The values a half-precision tile holds, in the order it holds them, so a tile the host built and
/// a tile the device wrote are compared as numbers rather than as bytes.
fn tile_values(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|pair| half_value_of(u16::from_le_bytes([pair[0], pair[1]])))
        .collect()
}

/// Single precision narrowed to half precision and back, to nearest with ties to even.
///
/// One conversion, the backend's own. It was briefly duplicated here while
/// `kernels::gemm::half_bits` merged a rounded mantissa into the exponent with an `or` and lost the
/// carry — `-0.49990356` came back as `-0.25` where the device answers `-0.5`. That is fixed at the
/// source, so this is a name for it rather than a second copy: two conversions that must agree are
/// the pair this file exists to stop being written.
fn narrowed(value: f32) -> f32 {
    half_value_of(half_bits_of(value))
}

/// The same matrix with every value already on the half-precision grid, so the tile builder below
/// narrows nothing and the layout it defines is all that is being compared.
fn on_the_half_grid(rows: &[Vec<f32>]) -> Vec<Vec<f32>> {
    rows.iter()
        .map(|row| row.iter().copied().map(narrowed).collect())
        .collect()
}

/// The single-token half-precision vector the single-token matrix products read: the token itself,
/// each group of eight values placed at the positions `HALF_LANE_ORDER` names.
fn flat_half_vector(values: &[f32]) -> Vec<f32> {
    let mut placed = vec![0.0f32; values.len()];
    for group in 0..values.len() / 8 {
        for (element, position) in HALF_LANE_ORDER.into_iter().enumerate() {
            placed[group * 8 + position] = narrowed(values[group * 8 + element]);
        }
    }
    placed
}

/// The row grouping the resident layout uses, as the shift the products take. Derived from the one
/// declaration rather than written again, so the grouping and the shift cannot part company.
const INTERLEAVE_SHIFT: u32 = RESIDENT_ROW_SHIFT;

/// A named elementwise operation and the exact function it has to agree with.
type ElementwiseCase = (&'static str, ElementwiseOp, fn(f32, f32, f32) -> f32);

/// Bytes one block of sixteen positions of the FP8 cache prototype takes (TF-P02-095 S14): the
/// codes of the row, then a single-precision scale a position and key head.
fn fp8_block_bytes(row: usize) -> usize {
    16 * row + row / 4
}

/// One head's attention in double precision over keys and values already dequantized.
fn attend_f64(query: &[f32], keys: &[f64], values: &[f64], reach: usize, output: &mut [f32]) {
    let width = query.len();
    let scale = 1.0 / (width as f64).sqrt();
    let scores: Vec<f64> = (0..reach)
        .map(|position| {
            let key = &keys[position * width..(position + 1) * width];
            query
                .iter()
                .zip(key)
                .map(|(a, b)| f64::from(*a) * b)
                .sum::<f64>()
                * scale
        })
        .collect();
    let best = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let weights: Vec<f64> = scores.iter().map(|score| (score - best).exp()).collect();
    let total: f64 = weights.iter().sum();
    for (dimension, slot) in output.iter_mut().enumerate() {
        let mut sum = 0.0f64;
        for (position, weight) in weights.iter().enumerate() {
            sum += weight * values[position * width + dimension];
        }
        *slot = (sum / total) as f32;
    }
}

/// **One head's attention as `AttentionFlashFp8Cache` rounds its weights** (TF-P02-095 S23), in
/// double precision otherwise: the running maximum moved as the program moves it (the first
/// sixteen-key tile sets it, a later tile whose largest score passes it by more than eight binades
/// moves it there), each weight `2^(s - m)` times its value's scale rounded to E4M3 (the program's
/// power of two over the value scales shifts it by whole binades, which rounds the same away from
/// E4M3's subnormals).
fn attend_e4m3_weights(
    query: &[f32],
    keys: &[f64],
    values: &[f64],
    value_scales: &[f32],
    reach: usize,
    output: &mut [f32],
) {
    use tenta_state::encoding::codec::{e4m3_from_f32, e4m3_to_f32};
    let width = query.len();
    let scale = std::f64::consts::LOG2_E / (width as f64).sqrt();
    let scores: Vec<f64> = (0..reach)
        .map(|position| {
            let key = &keys[position * width..(position + 1) * width];
            query
                .iter()
                .zip(key)
                .map(|(a, b)| f64::from(*a) * b)
                .sum::<f64>()
                * scale
        })
        .collect();
    let largest = value_scales[..reach].iter().fold(0.0f32, |a, b| a.max(*b));
    let shift = 2f64.powi(-(largest.log2().floor() as i32 + 1));
    let mut maximum = 0.0f64;
    let (mut total, mut sums) = (0.0f64, vec![0.0f64; width]);
    for tile in 0..reach.div_ceil(16) {
        let span = 16 * tile..(16 * tile + 16).min(reach);
        let tile_max = scores[span.clone()]
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        if tile == 0 || tile_max - maximum > 8.0 {
            let moved = 2f64.powf(maximum - tile_max);
            if tile > 0 {
                total *= moved;
                sums.iter_mut().for_each(|sum| *sum *= moved);
            }
            maximum = tile_max;
        }
        for position in span {
            let weight = 2f64.powf(scores[position] - maximum);
            total += weight;
            let value_scale = f64::from(value_scales[position]);
            if value_scale == 0.0 {
                continue;
            }
            let product = (weight * value_scale * shift) as f32;
            let rounded = f64::from(e4m3_to_f32(e4m3_from_f32(product)).unwrap_or(f32::NAN))
                / (value_scale * shift);
            for (dimension, sum) in sums.iter_mut().enumerate() {
                *sum += rounded * values[position * width + dimension];
            }
        }
    }
    for (slot, sum) in output.iter_mut().zip(sums) {
        *slot = (sum / total) as f32;
    }
}

/// **The lossy FP8 cache prototype** (TF-P02-095 S14, default off), at both cache rows it is
/// emitted for: the append's codes and scales against the host's E4M3 rounding, every row of a
/// verify run against the same row attended alone (bit for bit, the speculation contract), and
/// a verify run, a step and a prompt run against an `f64` attention over the dequantized cache.
/// The block table is reversed, so a block that is read where it was not written is caught.
#[allow(clippy::too_many_lines)]
fn fp8_cache_prototype(runner: &mut DispatchRunner) -> io::Result<()> {
    use tenta_state::encoding::codec::{e4m3_from_f32, e4m3_to_f32};
    for kv_heads in [2usize, 4] {
        let row = kv_heads * 256;
        let heads = kv_heads * 6;
        let depth = 4_120usize;
        let blocks = depth.div_ceil(16) + 2;
        let block_bytes = fp8_block_bytes(row);
        let physical = |block: usize| blocks - 1 - block;
        let mut table = runner.allocate((blocks * 4) as u64)?;
        let entries: Vec<u8> = (0..blocks)
            .flat_map(|block| (physical(block) as u32).to_le_bytes())
            .collect();
        table.write(0, &entries)?;
        // A magnitude that moves with the position and the head, so the scales differ.
        let magnitude = |seed: u64, index: usize| {
            let position = index / row;
            let head = (index % row) / 256;
            pseudo_random(seed, index)
                * 0.4
                * (1.0 + (position % 13) as f32 * 0.3)
                * if head == 1 { 0.01 } else { 1.0 }
        };
        let keys: Vec<f32> = (0..depth * row).map(|i| magnitude(0xe1, i)).collect();
        let values: Vec<f32> = (0..depth * row).map(|i| magnitude(0xe2, i) * 2.5).collect();
        let mut key_source = runner.allocate((keys.len() * 4) as u64)?;
        let mut value_source = runner.allocate((values.len() * 4) as u64)?;
        write_floats(&mut key_source, &keys)?;
        write_floats(&mut value_source, &values)?;
        let mut key_cache = runner.allocate((blocks * block_bytes) as u64)?;
        let mut value_cache = runner.allocate((blocks * block_bytes) as u64)?;
        let append = if row == 512 {
            Program::KvAppendFp8R512
        } else {
            Program::KvAppendFp8R1024
        };
        // two appends, so the first position and the source both move
        for (first, count) in [(0usize, 2_000usize), (2_000, depth - 2_000)] {
            runner.submit(&[Dispatch {
                program: append,
                barrier: true,
                workgroups: (count * kv_heads) as u32,
                arguments: vec![
                    (0, key_cache.va()),
                    (8, value_cache.va()),
                    (16, key_source.va() + (first * row * 4) as u64),
                    (24, value_source.va() + (first * row * 4) as u64),
                    (32, first as u64),
                    (36, 0),
                    (40, table.va()),
                ],
            }])?;
        }
        let mut key_bytes = vec![0u8; blocks * block_bytes];
        let mut value_bytes = vec![0u8; blocks * block_bytes];
        key_cache.read(0, &mut key_bytes)?;
        value_cache.read(0, &mut value_bytes)?;
        let scale_at = |bytes: &[u8], position: usize, head: usize| {
            let at =
                physical(position / 16) * block_bytes + 16 * row + head * 64 + (position % 16) * 4;
            f32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]])
        };
        let key_code = |position: usize, element: usize| {
            key_bytes[physical(position / 16) * block_bytes + (position % 16) * row + element]
        };
        let value_code = |position: usize, element: usize| {
            let (head, dimension) = (element / 256, element % 256);
            value_bytes[physical(position / 16) * block_bytes
                + head * 4096
                + dimension * 16
                + position % 16]
        };
        let mut dequantized_keys = vec![0.0f64; depth * row];
        let mut dequantized_values = vec![0.0f64; depth * row];
        let (mut matching, mut codes) = (0usize, 0usize);
        let (mut native, mut reference) = (Vec::new(), Vec::new());
        for (source, dequantized, which) in [
            (&keys, &mut dequantized_keys, 0usize),
            (&values, &mut dequantized_values, 1usize),
        ] {
            for position in 0..depth {
                for head in 0..kv_heads {
                    let elements =
                        &source[position * row + head * 256..position * row + head * 256 + 256];
                    let amax = elements.iter().fold(0.0f32, |best, x| best.max(x.abs()));
                    let expected =
                        amax.max(f32::from_bits(0x0da2_4260)) * f32::from_bits(0x3b12_4925);
                    let scale = scale_at(
                        if which == 0 { &key_bytes } else { &value_bytes },
                        position,
                        head,
                    );
                    if scale.to_bits() != expected.to_bits() {
                        return Err(io::Error::other(format!(
                            "fp8 cache: the scale of position {position} head {head} ({which}) is {scale}, not {expected}"
                        )));
                    }
                    for (index, x) in elements.iter().enumerate() {
                        let element = head * 256 + index;
                        let code = if which == 0 {
                            key_code(position, element)
                        } else {
                            value_code(position, element)
                        };
                        let decoded = e4m3_to_f32(code).ok_or_else(|| {
                            io::Error::other(
                                "fp8 cache: the append wrote a code that is not a number",
                            )
                        })?;
                        dequantized[position * row + element] =
                            f64::from(decoded) * f64::from(scale);
                        codes += 1;
                        matching += usize::from(code == e4m3_from_f32(x / scale));
                        native.push(
                            (f64::from(decoded) * f64::from(scale) / f64::from(amax.max(1e-30)))
                                as f32,
                        );
                        reference.push(x / amax.max(1e-30));
                    }
                }
            }
        }
        // E4M3 carries three mantissa bits: a code is within a sixteenth of its head's largest value
        if row == 512 {
            compare(
                Program::KvAppendFp8R512,
                "kv_append_fp8_r512",
                &native,
                &reference,
                0.0625,
            )?;
        } else {
            compare(
                Program::KvAppendFp8R1024,
                "kv_append_fp8_r1024",
                &native,
                &reference,
                0.0625,
            )?;
        }
        println!("qwen38_ops kv_append_fp8_r{row} codes_equal_to_host_rounding={matching}/{codes}");
        if matching * 1000 < codes * 999 {
            return Err(io::Error::other(
                "fp8 cache: the append's codes are not the host's rounding",
            ));
        }
        let attend_run = |runner: &mut DispatchRunner,
                          queries: &tenta_backend_amd::memory::MemoryBuffer,
                          out: &tenta_backend_amd::memory::MemoryBuffer,
                          first: usize,
                          rows: usize,
                          shift: u32|
         -> io::Result<()> {
            let slices = (first + rows).div_ceil(1 << shift);
            let per_slice = rows * heads;
            let tiles = (rows * 6).div_ceil(16);
            let accumulators = runner.allocate((slices * per_slice * 1024) as u64)?;
            let maxima = runner.allocate((slices * per_slice * 8) as u64)?;
            runner.submit(&[
                Dispatch {
                    program: Program::AttentionFp8,
                    barrier: true,
                    workgroups: (slices * tiles * kv_heads) as u32,
                    arguments: vec![
                        (0, accumulators.va()),
                        (8, queries.va()),
                        (16, key_cache.va()),
                        (24, value_cache.va()),
                        (32, table.va()),
                        (40, maxima.va()),
                        (48, first as u64),
                        (52, 0),
                        (56, rows as u64),
                        (60, kv_heads as u64),
                        (64, (heads * 256) as u64),
                        (68, row as u64),
                        (72, tiles as u64),
                        (76, per_slice as u64),
                        (80, 0),
                        (84, u64::from(shift)),
                    ],
                },
                Dispatch {
                    program: Program::AttentionFp8Fold,
                    barrier: true,
                    workgroups: (rows * heads) as u32,
                    arguments: vec![
                        (0, accumulators.va()),
                        (8, maxima.va()),
                        (16, out.va()),
                        (24, first as u64),
                        (28, heads as u64),
                        (32, per_slice as u64),
                        (36, 0),
                        (40, u64::from(shift)),
                    ],
                },
            ])?;
            Ok(())
        };
        for (label, first, rows, shift) in [
            ("verify", 4_100usize, 8usize, 9u32),
            ("step", 4_111, 1, 9),
            ("prompt", depth - 256, 256, 12),
            ("prompt_s9", depth - 256, 256, 9),
        ] {
            let width = heads * 256;
            let queries: Vec<f32> = (0..rows * width)
                .map(|index| pseudo_random(0xe3 + first as u64, index) * 0.6)
                .collect();
            let mut query_buffer = runner.allocate((queries.len() * 4) as u64)?;
            write_floats(&mut query_buffer, &queries)?;
            let out = runner.allocate((queries.len() * 4) as u64)?;
            attend_run(runner, &query_buffer, &out, first, rows, shift)?;
            let answered = read_floats(&out, queries.len())?;
            if label == "verify" {
                // every row alone, as a single step: the same bits
                for row_index in 0..rows {
                    let alone_query = runner.allocate((width * 4) as u64)?;
                    let mut alone_query = alone_query;
                    write_floats(
                        &mut alone_query,
                        &queries[row_index * width..(row_index + 1) * width],
                    )?;
                    let alone_out = runner.allocate((width * 4) as u64)?;
                    attend_run(
                        runner,
                        &alone_query,
                        &alone_out,
                        first + row_index,
                        1,
                        shift,
                    )?;
                    let alone = read_floats(&alone_out, width)?;
                    if alone
                        .iter()
                        .map(|value| value.to_bits())
                        .ne(answered[row_index * width..(row_index + 1) * width]
                            .iter()
                            .map(|value| value.to_bits()))
                    {
                        return Err(io::Error::other(format!(
                            "fp8 cache: verify row {row_index} differs from its single step"
                        )));
                    }
                }
                println!("qwen38_ops attention_fp8_r{row} verify_rows_equal_single_steps=true");
            }
            // a prompt run's reference is held at every fifteenth row and its last
            let checked: Vec<usize> = if rows > 16 {
                (0..rows).step_by(15).chain([rows - 1]).collect()
            } else {
                (0..rows).collect()
            };
            let answered: Vec<f32> = checked
                .iter()
                .flat_map(|row_index| {
                    answered[row_index * width..(row_index + 1) * width]
                        .iter()
                        .copied()
                })
                .collect();
            let mut expected = vec![0.0f32; answered.len()];
            let mut unquantized = vec![0.0f32; answered.len()];
            for (slot, row_index) in checked.iter().copied().enumerate() {
                let reach = first + row_index + 1;
                for head in 0..heads {
                    let kv = head / 6;
                    let gather = |source: &[f64]| -> Vec<f64> {
                        (0..reach)
                            .flat_map(|position| {
                                source[position * row + kv * 256..position * row + kv * 256 + 256]
                                    .iter()
                                    .copied()
                            })
                            .collect()
                    };
                    let gather_f32 = |source: &[f32]| -> Vec<f64> {
                        (0..reach)
                            .flat_map(|position| {
                                source[position * row + kv * 256..position * row + kv * 256 + 256]
                                    .iter()
                                    .map(|value| f64::from(*value))
                            })
                            .collect()
                    };
                    let at = (row_index * heads + head) * 256;
                    let to = (slot * heads + head) * 256;
                    attend_f64(
                        &queries[at..at + 256],
                        &gather(&dequantized_keys),
                        &gather(&dequantized_values),
                        reach,
                        &mut expected[to..to + 256],
                    );
                    attend_f64(
                        &queries[at..at + 256],
                        &gather_f32(&keys),
                        &gather_f32(&values),
                        reach,
                        &mut unquantized[to..to + 256],
                    );
                }
            }
            compare(
                Program::AttentionFp8,
                &format!("attention_fp8_r{row}_{label}"),
                &answered,
                &expected,
                5.0e-3,
            )?;
            compare(
                Program::AttentionFp8Fold,
                &format!("attention_fp8_fold_r{row}_{label}"),
                &answered,
                &expected,
                5.0e-3,
            )?;
            let quantization = finite_maximum_error(&answered, &unquantized, f32::MAX)?;
            println!(
                "qwen38_ops attention_fp8_r{row}_{label} error_against_the_unquantized_cache={quantization:.6}"
            );
        }
        // **The default FP8 mode's prompt attention over the same cache** (TF-P02-095 S23): the
        // eight-bit flash program reading the codes and scales as they lie, a chunk that starts
        // off a tile and one whose last tile holds positions past it. Those positions are given
        // huge key and value scales first: the program reads them as zero, so its power of two
        // over the value scales never follows them.
        let flash = if row == 512 {
            Program::AttentionFlashFp8CacheH12
        } else {
            Program::AttentionFlashFp8Cache
        };
        for (label, first, rows) in [("prompt", depth - 256, 256usize), ("short", 4_000usize, 43)] {
            let last = first + rows - 1;
            if last + 1 < depth {
                for position in last + 1..(last + 1).next_multiple_of(16).min(depth) {
                    for head in 0..kv_heads {
                        let at = physical(position / 16) * block_bytes
                            + 16 * row
                            + head * 64
                            + (position % 16) * 4;
                        key_cache.write(at, &1.0e6f32.to_le_bytes())?;
                        value_cache.write(at, &1.0e6f32.to_le_bytes())?;
                    }
                }
            }
            let width = heads * 256;
            let queries: Vec<f32> = (0..rows * width)
                .map(|index| pseudo_random(0xe5 + first as u64, index) * 0.6)
                .collect();
            let mut query_buffer = runner.allocate((queries.len() * 4) as u64)?;
            write_floats(&mut query_buffer, &queries)?;
            let out = runner.allocate((queries.len() * 4) as u64)?;
            runner.submit(&[Dispatch {
                program: flash,
                barrier: true,
                workgroups: (rows.div_ceil(flash.query_tile()) * kv_heads) as u32,
                arguments: attention_flash_wide_arguments(
                    out.va(),
                    query_buffer.va(),
                    key_cache.va(),
                    value_cache.va(),
                    first,
                    0,
                    rows,
                    RowVa::flat(table.va()),
                ),
            }])?;
            let answered = read_floats(&out, queries.len())?;
            let checked: Vec<usize> = (0..rows).step_by(7).chain([rows - 1]).collect();
            let answered: Vec<f32> = checked
                .iter()
                .flat_map(|row_index| {
                    answered[row_index * width..(row_index + 1) * width]
                        .iter()
                        .copied()
                })
                .collect();
            let mut expected = vec![0.0f32; answered.len()];
            let mut narrowed_query = vec![0.0f32; answered.len()];
            let mut emulated = vec![0.0f32; answered.len()];
            let mut unquantized = vec![0.0f32; answered.len()];
            // the query as the program narrows it: times the score scale and log2(e), to E4M3
            let fold = std::f32::consts::LOG2_E / 16.0;
            for (slot, row_index) in checked.iter().copied().enumerate() {
                let reach = first + row_index + 1;
                for head in 0..heads {
                    let kv = head / 6;
                    let gather = |source: &[f64]| -> Vec<f64> {
                        (0..reach)
                            .flat_map(|position| {
                                source[position * row + kv * 256..position * row + kv * 256 + 256]
                                    .iter()
                                    .copied()
                            })
                            .collect()
                    };
                    let gather_f32 = |source: &[f32]| -> Vec<f64> {
                        (0..reach)
                            .flat_map(|position| {
                                source[position * row + kv * 256..position * row + kv * 256 + 256]
                                    .iter()
                                    .map(|value| f64::from(*value))
                            })
                            .collect()
                    };
                    let at = (row_index * heads + head) * 256;
                    let to = (slot * heads + head) * 256;
                    attend_f64(
                        &queries[at..at + 256],
                        &gather(&dequantized_keys),
                        &gather(&dequantized_values),
                        reach,
                        &mut expected[to..to + 256],
                    );
                    let narrowed: Vec<f32> = queries[at..at + 256]
                        .iter()
                        .map(|q| {
                            e4m3_to_f32(e4m3_from_f32((q * fold).clamp(-448.0, 448.0)))
                                .unwrap_or(f32::NAN)
                                / fold
                        })
                        .collect();
                    attend_f64(
                        &narrowed,
                        &gather(&dequantized_keys),
                        &gather(&dequantized_values),
                        reach,
                        &mut narrowed_query[to..to + 256],
                    );
                    let value_scales: Vec<f32> = (0..reach)
                        .map(|position| scale_at(&value_bytes, position, kv))
                        .collect();
                    attend_e4m3_weights(
                        &narrowed,
                        &gather(&dequantized_keys),
                        &gather(&dequantized_values),
                        &value_scales,
                        reach,
                        &mut emulated[to..to + 256],
                    );
                    attend_f64(
                        &queries[at..at + 256],
                        &gather_f32(&keys),
                        &gather_f32(&values),
                        reach,
                        &mut unquantized[to..to + 256],
                    );
                }
            }
            // what is left once the query is narrowed as the program narrows it: the weights'
            // three mantissa bits
            let weights = finite_maximum_error(&answered, &narrowed_query, f32::MAX)?;
            println!(
                "qwen38_ops attention_flash_fp8_cache_r{row}_{label} error_against_the_narrowed_query={weights:.6}"
            );
            // and once the weights are rounded as the program rounds them: what is left is the
            // order of the sums
            let emulation = finite_maximum_error(&answered, &emulated, f32::MAX)?;
            println!(
                "qwen38_ops attention_flash_fp8_cache_r{row}_{label} error_against_the_emulated_rounding={emulation:.6}"
            );
            if !emulation.le(&4.0e-3) {
                return Err(io::Error::other(format!(
                    "fp8 cache flash: {emulation} against the emulated rounding of its query and weights"
                )));
            }
            // E4M3 query and weights over the cache's codes: held to what three mantissa bits
            // carry, as the half-precision cache's eight-bit program is
            let name = format!("attention_flash_fp8_cache_r{row}_{label}");
            if row == 512 {
                compare(
                    Program::AttentionFlashFp8CacheH12,
                    &name,
                    &answered,
                    &expected,
                    8.0e-2,
                )?;
            } else {
                compare(
                    Program::AttentionFlashFp8Cache,
                    &name,
                    &answered,
                    &expected,
                    8.0e-2,
                )?;
            }
            // the small-valued head alone, so a power of two that followed a large head or a
            // stale scale would show
            let small: (Vec<f32>, Vec<f32>) = answered
                .chunks(256)
                .zip(expected.chunks(256))
                .enumerate()
                .filter(|(index, _)| (index % heads) / 6 == 1)
                .flat_map(|(_, (a, e))| a.iter().copied().zip(e.iter().copied()))
                .unzip();
            let small_error = finite_maximum_error(&small.0, &small.1, f32::MAX)?;
            let small_scale = small.1.iter().fold(0.0f32, |best, v| best.max(v.abs()));
            println!(
                "qwen38_ops attention_flash_fp8_cache_r{row}_{label} small_head_error={small_error:.6} small_head_scale={small_scale:.6}"
            );
            if !small_error.le(&(6.0e-2 * small_scale.max(1.0e-30))) {
                return Err(io::Error::other(format!(
                    "fp8 cache flash: the small-valued head disagrees by {small_error} at scale {small_scale}"
                )));
            }
            let quantization = finite_maximum_error(&answered, &unquantized, f32::MAX)?;
            println!(
                "qwen38_ops attention_flash_fp8_cache_r{row}_{label} error_against_the_unquantized_cache={quantization:.6}"
            );
        }
    }
    Ok(())
}

/// **The dense engine's share programs against its whole programs, bit for bit** (ADR-0049 slice
/// S24-7b): `kernels::dense_shares` runs, for every share of Bielik's eight key heads a floor
/// partition over two to eight cards gives (four from key head 0 and 4; two from 0, 2, 4 and 6;
/// three from 2 and 5; one and two from the others), the share's append, prompt attention, heads
/// rotation, fused decode step and verify rows beside the thirty-two-head programs over the same
/// rows, and each answer is held to the whole answer's columns of its heads: every bit the same.
fn dense_share_programs(runner: &mut DispatchRunner, first: usize, chunk: usize) -> io::Result<()> {
    let answers = tenta_backend_amd::kernels::dense_shares::dense_share_answers(
        runner,
        first,
        chunk,
        tenta_backend_amd::kernels::catalogue::CacheStreams::HALF,
    )?;
    // each comparison names its program, so the coverage check reads which ones this answers for
    let exact = |program: Program, name: &str, answered: &[f32], whole: &[f32]| -> io::Result<()> {
        if answered.len() != whole.len()
            || answered
                .iter()
                .map(|value| value.to_bits())
                .ne(whole.iter().map(|value| value.to_bits()))
        {
            return Err(io::Error::other(format!(
                "{name}: a dense share's answer differs from the whole program's bits"
            )));
        }
        match program {
            Program::AttentionFlashH4 => {
                compare(Program::AttentionFlashH4, name, answered, whole, 0.0)
            }
            Program::AttentionFlashH8 => {
                compare(Program::AttentionFlashH8, name, answered, whole, 0.0)
            }
            Program::AttentionFlashH12 => {
                compare(Program::AttentionFlashH12, name, answered, whole, 0.0)
            }
            Program::AttentionFlashH16 => {
                compare(Program::AttentionFlashH16, name, answered, whole, 0.0)
            }
            Program::AttentionDecodeFusedH4 => {
                compare(Program::AttentionDecodeFusedH4, name, answered, whole, 0.0)
            }
            Program::AttentionDecodeFusedH8 => {
                compare(Program::AttentionDecodeFusedH8, name, answered, whole, 0.0)
            }
            Program::AttentionDecodeFusedH12 => {
                compare(Program::AttentionDecodeFusedH12, name, answered, whole, 0.0)
            }
            Program::AttentionDecodeFusedH16 => {
                compare(Program::AttentionDecodeFusedH16, name, answered, whole, 0.0)
            }
            Program::AttentionDecodeRowsH4 => {
                compare(Program::AttentionDecodeRowsH4, name, answered, whole, 0.0)
            }
            Program::AttentionDecodeRowsH8 => {
                compare(Program::AttentionDecodeRowsH8, name, answered, whole, 0.0)
            }
            Program::AttentionDecodeRowsH12 => {
                compare(Program::AttentionDecodeRowsH12, name, answered, whole, 0.0)
            }
            Program::AttentionDecodeRowsH16 => {
                compare(Program::AttentionDecodeRowsH16, name, answered, whole, 0.0)
            }
            Program::KvAppendBatched128 => {
                compare(Program::KvAppendBatched128, name, answered, whole, 0.0)
            }
            Program::KvAppendBatched384 => {
                compare(Program::KvAppendBatched384, name, answered, whole, 0.0)
            }
            Program::KvAppendBatched256 => {
                compare(Program::KvAppendBatched256, name, answered, whole, 0.0)
            }
            Program::KvAppendBatched512 => {
                compare(Program::KvAppendBatched512, name, answered, whole, 0.0)
            }
            Program::RotaryBatchedHeads => {
                compare(Program::RotaryBatchedHeads, name, answered, whole, 0.0)
            }
            other => compare(other, name, answered, whole, 0.0),
        }
    };
    for answer in &answers {
        exact(
            answer.program,
            &answer.name,
            &answer.answered,
            &answer.whole,
        )?;
    }
    println!(
        "qwen38_ops dense_share_programs first={first} chunk={chunk} comparisons={} \
         bits_equal_to_the_whole_programs=true",
        answers.len()
    );
    Ok(())
}

/// **Every share shape of a split attention answers the whole program's bits** (ADR-0049 slice
/// S24-7). A card of a tensor-parallel group of Qwen 3.8 holds one or two of its four key heads
/// (`2, 2` on a pair, `1, 1, 2` over three cards, one each over four) and their six query heads
/// each, compact: its cache row is its key heads alone, and every program reads it at its own
/// geometry. Each share is built here from the same source rows as the whole cache, at every
/// starting key head a partition gives, and held bit for bit to the whole programs' answers for its
/// heads: the half-precision append (`KvAppendBatched256`, `..512`), prompt attention
/// (`AttentionFlashWideH6`, `..H12`), its E4M3 form (`AttentionFlashFp8H6`, `..H12`) and the
/// sliced decode attention (`AttentionWide`); over the FP8 cache, the append (`KvAppendFp8R256`,
/// `..R512`), the stepping attention and its fold (`AttentionFp8`, `AttentionFp8Fold`) and the
/// prompt attention (`AttentionFlashFp8CacheH6`, `..H12`). A paged table whose blocks run backwards
/// places every read and write; the chunk starts at `first` (off a tile) and runs `chunk` rows
/// (part-way through one; once wider than a 256-row pass). The verify pass's `AttentionWideRows`
/// is not built here (it needs the engine's fold tables); its head count is an argument, and check
/// 28 holds its rows to the single steps on a split cache through the production road.
#[allow(clippy::too_many_lines)]
fn share_programs(runner: &mut DispatchRunner, first: usize, chunk: usize) -> io::Result<()> {
    const HEAD: usize = 256;
    const KEY_HEADS: usize = 4;
    const GROUP: usize = 6;
    let heads = KEY_HEADS * GROUP;
    let row = KEY_HEADS * HEAD;
    let depth = first + chunk;
    let blocks = depth.div_ceil(16) + 2;
    let physical = |block: usize| blocks - 1 - block;
    let mut table = runner.allocate((blocks * 4) as u64)?;
    let entries: Vec<u8> = (0..blocks)
        .flat_map(|block| (physical(block) as u32).to_le_bytes())
        .collect();
    table.write(0, &entries)?;
    let table_va = table.va();
    let keys: Vec<f32> = (0..depth * row)
        .map(|index| pseudo_random(0x5a1, index) * 0.4)
        .collect();
    let values: Vec<f32> = (0..depth * row)
        .map(|index| pseudo_random(0x5a2, index))
        .collect();
    let queries: Vec<f32> = (0..chunk * heads * HEAD)
        .map(|index| pseudo_random(0x5a3, index) * 0.4)
        .collect();
    // the columns `[start, start + width)` of every row of `rows` rows of `stride`
    let columns = |source: &[f32], stride: usize, start: usize, width: usize| -> Vec<f32> {
        source
            .chunks(stride)
            .flat_map(|line| line[start..start + width].iter().copied())
            .collect()
    };
    let upload = |runner: &mut DispatchRunner,
                  values: &[f32]|
     -> io::Result<tenta_backend_amd::memory::MemoryBuffer> {
        let mut buffer = runner.allocate((values.len() * 4) as u64)?;
        write_floats(&mut buffer, values)?;
        Ok(buffer)
    };
    let bytes_of =
        |buffer: &tenta_backend_amd::memory::MemoryBuffer, length: usize| -> io::Result<Vec<u8>> {
            let mut bytes = vec![0u8; length];
            buffer.read(0, &mut bytes)?;
            Ok(bytes)
        };
    let bits_equal = |name: &str, answered: &[f32], whole: &[f32]| -> io::Result<()> {
        if answered.len() != whole.len()
            || answered
                .iter()
                .map(|value| value.to_bits())
                .ne(whole.iter().map(|value| value.to_bits()))
        {
            return Err(io::Error::other(format!(
                "{name}: a share's answer differs from the whole program's bits"
            )));
        }
        Ok(())
    };
    // **The half-precision cache**: two appends (the chunk's history, then the chunk), a zeroed
    // pool first so the tiles past the chunk read zeros
    let half_cache = |runner: &mut DispatchRunner,
                      program: Program,
                      width: usize,
                      keys: &[f32],
                      values: &[f32]|
     -> io::Result<(
        tenta_backend_amd::memory::MemoryBuffer,
        tenta_backend_amd::memory::MemoryBuffer,
    )> {
        let cells = blocks * 16 * width;
        let mut key_cache = runner.allocate((cells * 2) as u64)?;
        let mut value_cache = runner.allocate((cells * 2) as u64)?;
        key_cache.write(0, &vec![0u8; cells * 2])?;
        value_cache.write(0, &vec![0u8; cells * 2])?;
        let key_source = upload(runner, keys)?;
        let value_source = upload(runner, values)?;
        for (at, count) in [(0usize, first), (first, chunk)] {
            runner.submit(&[Dispatch {
                program,
                barrier: true,
                workgroups: (count * width / 256) as u32,
                arguments: kv_append_arguments(
                    key_cache.va(),
                    value_cache.va(),
                    key_source.va() + (at * width * 4) as u64,
                    value_source.va() + (at * width * 4) as u64,
                    at,
                    0,
                    RowVa::flat(table_va),
                ),
            }])?;
        }
        Ok((key_cache, value_cache))
    };
    let prompt = |runner: &mut DispatchRunner,
                  program: Program,
                  query_heads: usize,
                  queries: &[f32],
                  caches: &(
        tenta_backend_amd::memory::MemoryBuffer,
        tenta_backend_amd::memory::MemoryBuffer,
    )|
     -> io::Result<Vec<f32>> {
        let query = upload(runner, queries)?;
        let out = runner.allocate((queries.len() * 4) as u64)?;
        runner.submit(&[Dispatch {
            program,
            barrier: true,
            workgroups: (chunk.div_ceil(program.query_tile()) * query_heads
                / program.heads_per_workgroup()) as u32,
            arguments: attention_flash_wide_arguments(
                out.va(),
                query.va(),
                caches.0.va(),
                caches.1.va(),
                first,
                0,
                chunk,
                RowVa::flat(table_va),
            ),
        }])?;
        read_floats(&out, queries.len())
    };
    // the last token of the chunk as a single step, its head cut into two slices
    let decode = |runner: &mut DispatchRunner,
                  query_heads: usize,
                  width: usize,
                  queries: &[f32],
                  caches: &(
        tenta_backend_amd::memory::MemoryBuffer,
        tenta_backend_amd::memory::MemoryBuffer,
    )|
     -> io::Result<Vec<f32>> {
        let last = &queries[(chunk - 1) * query_heads * HEAD..];
        let query = upload(runner, last)?;
        let out = runner.allocate((last.len() * 4) as u64)?;
        let slices = 2usize;
        let mut counters = runner.allocate((query_heads * 4) as u64)?;
        counters.write(0, &vec![0u8; query_heads * 4])?;
        let slice_rows = runner.allocate((slices * query_heads * HEAD * 4) as u64)?;
        let slice_pairs = runner.allocate((slices * query_heads * 2 * 4) as u64)?;
        runner.submit(&[Dispatch {
            program: Program::AttentionWide,
            barrier: true,
            workgroups: (query_heads * slices) as u32,
            arguments: attention_sliced_arguments(
                out.va(),
                query.va(),
                caches.0.va(),
                caches.1.va(),
                depth,
                query_heads,
                GROUP,
                width,
                1.0 / (HEAD as f32).sqrt(),
                0,
                false,
                slice_rows.va(),
                slice_pairs.va(),
                counters.va(),
                slices,
                depth.div_ceil(slices).next_multiple_of(8),
                RowVa::flat(table_va),
            ),
        }])?;
        read_floats(&out, last.len())
    };
    let whole = half_cache(runner, Program::KvAppendBatched, row, &keys, &values)?;
    let whole_cells = bytes_of(&whole.0, blocks * 16 * row * 2)?;
    let whole_values = bytes_of(&whole.1, blocks * 16 * row * 2)?;
    let whole_prompt = prompt(runner, Program::AttentionFlashWide, heads, &queries, &whole)?;
    let whole_fp8 = prompt(runner, Program::AttentionFlashFp8, heads, &queries, &whole)?;
    let whole_decode = decode(runner, heads, row, &queries, &whole)?;
    // **The FP8 cache**: the same rows, one wave a position's key head
    let fp8_cache = |runner: &mut DispatchRunner,
                     program: Program,
                     key_heads: usize,
                     keys: &[f32],
                     values: &[f32]|
     -> io::Result<(
        tenta_backend_amd::memory::MemoryBuffer,
        tenta_backend_amd::memory::MemoryBuffer,
    )> {
        let width = key_heads * HEAD;
        let bytes = blocks * fp8_block_bytes(width);
        let mut key_cache = runner.allocate(bytes as u64)?;
        let mut value_cache = runner.allocate(bytes as u64)?;
        key_cache.write(0, &vec![0u8; bytes])?;
        value_cache.write(0, &vec![0u8; bytes])?;
        let key_source = upload(runner, keys)?;
        let value_source = upload(runner, values)?;
        for (at, count) in [(0usize, first), (first, chunk)] {
            runner.submit(&[Dispatch {
                program,
                barrier: true,
                workgroups: (count * key_heads) as u32,
                arguments: vec![
                    (0, key_cache.va()),
                    (8, value_cache.va()),
                    (16, key_source.va() + (at * width * 4) as u64),
                    (24, value_source.va() + (at * width * 4) as u64),
                    (32, at as u64),
                    (36, 0),
                    (40, table_va),
                ],
            }])?;
        }
        Ok((key_cache, value_cache))
    };
    // the FP8 cache's stepping attention over a verify run of the chunk's last eight rows
    let stepping = |runner: &mut DispatchRunner,
                    key_heads: usize,
                    queries: &[f32],
                    caches: &(
        tenta_backend_amd::memory::MemoryBuffer,
        tenta_backend_amd::memory::MemoryBuffer,
    )|
     -> io::Result<Vec<f32>> {
        let query_heads = key_heads * GROUP;
        let rows = 8usize;
        let start = depth - rows;
        let run = &queries[(chunk - rows) * query_heads * HEAD..];
        let query = upload(runner, run)?;
        let out = runner.allocate((run.len() * 4) as u64)?;
        let shift = 9u32;
        let slices = depth.div_ceil(1 << shift);
        let per_slice = rows * query_heads;
        let tiles = (rows * GROUP).div_ceil(16);
        let accumulators = runner.allocate((slices * per_slice * 1024) as u64)?;
        let maxima = runner.allocate((slices * per_slice * 8) as u64)?;
        runner.submit(&[
            Dispatch {
                program: Program::AttentionFp8,
                barrier: true,
                workgroups: (slices * tiles * key_heads) as u32,
                arguments: vec![
                    (0, accumulators.va()),
                    (8, query.va()),
                    (16, caches.0.va()),
                    (24, caches.1.va()),
                    (32, table_va),
                    (40, maxima.va()),
                    (48, start as u64),
                    (52, 0),
                    (56, rows as u64),
                    (60, key_heads as u64),
                    (64, (query_heads * HEAD) as u64),
                    (68, (key_heads * HEAD) as u64),
                    (72, tiles as u64),
                    (76, per_slice as u64),
                    (80, 0),
                    (84, u64::from(shift)),
                ],
            },
            Dispatch {
                program: Program::AttentionFp8Fold,
                barrier: true,
                workgroups: (rows * query_heads) as u32,
                arguments: vec![
                    (0, accumulators.va()),
                    (8, maxima.va()),
                    (16, out.va()),
                    (24, start as u64),
                    (28, query_heads as u64),
                    (32, per_slice as u64),
                    (36, 0),
                    (40, u64::from(shift)),
                ],
            },
        ])?;
        read_floats(&out, run.len())
    };
    let fp8_prompt = |runner: &mut DispatchRunner,
                      program: Program,
                      key_heads: usize,
                      queries: &[f32],
                      caches: &(
        tenta_backend_amd::memory::MemoryBuffer,
        tenta_backend_amd::memory::MemoryBuffer,
    )|
     -> io::Result<Vec<f32>> {
        let query = upload(runner, queries)?;
        let out = runner.allocate((queries.len() * 4) as u64)?;
        runner.submit(&[Dispatch {
            program,
            barrier: true,
            workgroups: (chunk.div_ceil(program.query_tile()) * key_heads) as u32,
            arguments: attention_flash_wide_arguments(
                out.va(),
                query.va(),
                caches.0.va(),
                caches.1.va(),
                first,
                0,
                chunk,
                RowVa::flat(table_va),
            ),
        }])?;
        read_floats(&out, queries.len())
    };
    let whole_fp8_cache = fp8_cache(runner, Program::KvAppendFp8R1024, KEY_HEADS, &keys, &values)?;
    let whole_fp8_keys = bytes_of(&whole_fp8_cache.0, blocks * fp8_block_bytes(row))?;
    let whole_fp8_values = bytes_of(&whole_fp8_cache.1, blocks * fp8_block_bytes(row))?;
    let whole_stepping = stepping(runner, KEY_HEADS, &queries, &whole_fp8_cache)?;
    let whole_fp8_prompt = fp8_prompt(
        runner,
        Program::AttentionFlashFp8Cache,
        KEY_HEADS,
        &queries,
        &whole_fp8_cache,
    )?;
    // a share's heads of a whole answer of `tokens` tokens
    let heads_of = |answer: &[f32], tokens: usize, start: usize, key_heads: usize| -> Vec<f32> {
        (0..tokens)
            .flat_map(|token| {
                let at = (token * heads + start * GROUP) * HEAD;
                answer[at..at + key_heads * GROUP * HEAD].iter().copied()
            })
            .collect()
    };
    // each comparison names its program, so the coverage check reads which ones this answers for
    let exact = |program: Program, name: &str, answered: &[f32], whole: &[f32]| -> io::Result<()> {
        match program {
            Program::KvAppendBatched256 => {
                compare(Program::KvAppendBatched256, name, answered, whole, 0.0)
            }
            Program::KvAppendBatched512 => {
                compare(Program::KvAppendBatched512, name, answered, whole, 0.0)
            }
            Program::AttentionFlashWideH6 => {
                compare(Program::AttentionFlashWideH6, name, answered, whole, 0.0)
            }
            Program::AttentionFlashWideH12 => {
                compare(Program::AttentionFlashWideH12, name, answered, whole, 0.0)
            }
            Program::AttentionFlashFp8H6 => {
                compare(Program::AttentionFlashFp8H6, name, answered, whole, 0.0)
            }
            Program::AttentionFlashFp8H12 => {
                compare(Program::AttentionFlashFp8H12, name, answered, whole, 0.0)
            }
            Program::KvAppendFp8R256 => {
                compare(Program::KvAppendFp8R256, name, answered, whole, 0.0)
            }
            Program::KvAppendFp8R512 => {
                compare(Program::KvAppendFp8R512, name, answered, whole, 0.0)
            }
            Program::AttentionFlashFp8CacheH6 => compare(
                Program::AttentionFlashFp8CacheH6,
                name,
                answered,
                whole,
                0.0,
            ),
            Program::AttentionFlashFp8CacheH12 => compare(
                Program::AttentionFlashFp8CacheH12,
                name,
                answered,
                whole,
                0.0,
            ),
            Program::AttentionFlashWideQ8 => {
                compare(Program::AttentionFlashWideQ8, name, answered, whole, 0.0)
            }
            Program::AttentionFlashWideQ16 => {
                compare(Program::AttentionFlashWideQ16, name, answered, whole, 0.0)
            }
            other => compare(other, name, answered, whole, 0.0),
        }
    };
    // **Qwen3.5's small hybrids** (TF-P02-104): four query heads to a key head over two key heads
    // (0.8B, a cache row of 512) or four (4B, a row of 1,024). A head's answer depends on its own
    // query and its key head alone, so each is the whole program's answer for the same query over
    // the same key head: the first four of the six heads of every key head.
    for (program, key_heads, append, label) in [
        (
            Program::AttentionFlashWideQ8,
            2usize,
            Program::KvAppendBatched512,
            "q8",
        ),
        (
            Program::AttentionFlashWideQ16,
            4,
            Program::KvAppendBatched,
            "q16",
        ),
    ] {
        let width = key_heads * HEAD;
        let query_heads = key_heads * 4;
        let small_keys = columns(&keys, row, 0, width);
        let small_values = columns(&values, row, 0, width);
        let small_queries: Vec<f32> = queries
            .chunks(heads * HEAD)
            .flat_map(|token| {
                (0..key_heads).flat_map(move |key_head| {
                    token[key_head * GROUP * HEAD..(key_head * GROUP + 4) * HEAD]
                        .iter()
                        .copied()
                })
            })
            .collect();
        let small = half_cache(runner, append, width, &small_keys, &small_values)?;
        let answered = prompt(runner, program, query_heads, &small_queries, &small)?;
        let whole_answer: Vec<f32> = whole_prompt
            .chunks(heads * HEAD)
            .flat_map(|token| {
                (0..key_heads).flat_map(move |key_head| {
                    token[key_head * GROUP * HEAD..(key_head * GROUP + 4) * HEAD]
                        .iter()
                        .copied()
                })
            })
            .collect();
        let name = format!("small_hybrid_prompt_{label}_chunk_{chunk}");
        bits_equal(&name, &answered, &whole_answer)?;
        exact(program, &name, &answered, &whole_answer)?;
    }
    let mut shapes = 0usize;
    // every share a floor partition of the four key heads over two to four cards gives
    for (start, key_heads) in [(0usize, 2usize), (2, 2), (0, 1), (1, 1), (2, 1), (3, 1)] {
        let width = key_heads * HEAD;
        let query_heads = key_heads * GROUP;
        let (append, flash, flash_fp8, append_fp8, flash_cache, label) = if key_heads == 2 {
            (
                Program::KvAppendBatched512,
                Program::AttentionFlashWideH12,
                Program::AttentionFlashFp8H12,
                Program::KvAppendFp8R512,
                Program::AttentionFlashFp8CacheH12,
                "h12",
            )
        } else {
            (
                Program::KvAppendBatched256,
                Program::AttentionFlashWideH6,
                Program::AttentionFlashFp8H6,
                Program::KvAppendFp8R256,
                Program::AttentionFlashFp8CacheH6,
                "h6",
            )
        };
        let name = |what: &str| format!("share_{what}_{label}_from_key_head_{start}_chunk_{chunk}");
        let share_keys = columns(&keys, row, start * HEAD, width);
        let share_values = columns(&values, row, start * HEAD, width);
        let share_queries = columns(
            &queries,
            heads * HEAD,
            start * GROUP * HEAD,
            query_heads * HEAD,
        );
        // the half-precision append: the share's cells are the whole cache's columns of its heads
        let share = half_cache(runner, append, width, &share_keys, &share_values)?;
        for (cache, whole_bytes, what) in [
            (&share.0, &whole_cells, "keys"),
            (&share.1, &whole_values, "values"),
        ] {
            let mine = bytes_of(cache, blocks * 16 * width * 2)?;
            let theirs: Vec<u8> = whole_bytes
                .chunks(row * 2)
                .flat_map(|cell| {
                    cell[start * HEAD * 2..(start * HEAD + width) * 2]
                        .iter()
                        .copied()
                })
                .collect();
            if mine != theirs {
                return Err(io::Error::other(format!(
                    "{}: the share's cache differs from the whole cache's columns",
                    name(&format!("append_{what}"))
                )));
            }
        }
        let as_floats = |bytes: &[u8]| -> Vec<f32> {
            bytes
                .chunks(2)
                .map(|pair| half_value_of(u16::from_le_bytes([pair[0], pair[1]])))
                .collect()
        };
        let mine = as_floats(&bytes_of(&share.0, blocks * 16 * width * 2)?);
        let theirs = as_floats(
            &whole_cells
                .chunks(row * 2)
                .flat_map(|cell| {
                    cell[start * HEAD * 2..(start * HEAD + width) * 2]
                        .iter()
                        .copied()
                })
                .collect::<Vec<u8>>(),
        );
        exact(append, &name("append"), &mine, &theirs)?;
        // the prompt attention, its E4M3 form and the decode step, each bit for bit
        for (program, answered, whole_answer, tokens, what) in [
            (
                flash,
                prompt(runner, flash, query_heads, &share_queries, &share)?,
                &whole_prompt,
                chunk,
                "prompt",
            ),
            (
                flash_fp8,
                prompt(runner, flash_fp8, query_heads, &share_queries, &share)?,
                &whole_fp8,
                chunk,
                "prompt_e4m3",
            ),
            (
                Program::AttentionWide,
                decode(runner, query_heads, width, &share_queries, &share)?,
                &whole_decode,
                1,
                "decode",
            ),
        ] {
            let whole = heads_of(whole_answer, tokens, start, key_heads);
            bits_equal(&name(what), &answered, &whole)?;
            exact(program, &name(what), &answered, &whole)?;
        }
        // the FP8 cache: the share's codes and scales are the whole cache's for its heads
        let fp8 = fp8_cache(runner, append_fp8, key_heads, &share_keys, &share_values)?;
        let block = fp8_block_bytes(width);
        let whole_block = fp8_block_bytes(row);
        let mine_keys = bytes_of(&fp8.0, blocks * block)?;
        let mine_values = bytes_of(&fp8.1, blocks * block)?;
        // every code and scale of the share's blocks beside the whole cache's for the same
        // position and head: codes as their bytes, scales as their values
        let (mut mine, mut theirs) = (Vec::new(), Vec::new());
        for block_index in 0..blocks {
            let (at, whole_at) = (block_index * block, block_index * whole_block);
            for position in 0..16 {
                for head in 0..key_heads {
                    let whole_head = start + head;
                    for dimension in 0..HEAD {
                        // keys position-major, values transposed inside their block
                        mine.push(f32::from(
                            mine_keys[at + position * width + head * HEAD + dimension],
                        ));
                        theirs.push(f32::from(
                            whole_fp8_keys
                                [whole_at + position * row + whole_head * HEAD + dimension],
                        ));
                        mine.push(f32::from(
                            mine_values[at + head * 4096 + dimension * 16 + position],
                        ));
                        theirs.push(f32::from(
                            whole_fp8_values
                                [whole_at + whole_head * 4096 + dimension * 16 + position],
                        ));
                    }
                    let scale = |bytes: &[u8], from: usize| {
                        f32::from_le_bytes([
                            bytes[from],
                            bytes[from + 1],
                            bytes[from + 2],
                            bytes[from + 3],
                        ])
                    };
                    let (mine_scale, whole_scale) = (
                        at + 16 * width + head * 64 + position * 4,
                        whole_at + 16 * row + whole_head * 64 + position * 4,
                    );
                    mine.push(scale(&mine_keys, mine_scale));
                    theirs.push(scale(&whole_fp8_keys, whole_scale));
                    mine.push(scale(&mine_values, mine_scale));
                    theirs.push(scale(&whole_fp8_values, whole_scale));
                }
            }
        }
        bits_equal(&name("append_fp8"), &mine, &theirs)?;
        exact(append_fp8, &name("append_fp8"), &mine, &theirs)?;
        let answered = stepping(runner, key_heads, &share_queries, &fp8)?;
        let whole = heads_of(&whole_stepping, 8, start, key_heads);
        bits_equal(&name("stepping_fp8"), &answered, &whole)?;
        compare(
            Program::AttentionFp8,
            &name("stepping_fp8"),
            &answered,
            &whole,
            0.0,
        )?;
        compare(
            Program::AttentionFp8Fold,
            &name("stepping_fp8_fold"),
            &answered,
            &whole,
            0.0,
        )?;
        let answered = fp8_prompt(runner, flash_cache, key_heads, &share_queries, &fp8)?;
        let whole = heads_of(&whole_fp8_prompt, chunk, start, key_heads);
        bits_equal(&name("prompt_fp8_cache"), &answered, &whole)?;
        compare(
            flash_cache,
            &name("prompt_fp8_cache"),
            &answered,
            &whole,
            0.0,
        )?;
        shapes += 1;
    }
    println!(
        "qwen38_ops share_programs chunk={chunk} first={first} shapes={shapes} bits_equal_to_the_whole_programs=true"
    );
    Ok(())
}

/// **Every grid shape's slice programs, against the whole programs and a double-precision
/// reference** (ADR-0049 slice S24-8). Qwen 3.8's four key heads of 256: for every key-head group a
/// grid gives — every key head, two, one — and slices of one, two, three, five and seven, each
/// slice's cache is appended through the append's table by true block (the slice's own blocks
/// compacted and backwards in its pool, every other block into the trash block past it), its
/// prompt attention (`AttentionFlashWideGrid*`) and its decode step (`AttentionWideGrid`, its reach
/// the slice's own positions, its head cut in two) leave records, and `AttentionGridMerge` folds the
/// slices' records of a share of the group's heads into attended rows.
///
/// **One slice merged is the whole program's answer bit for bit** (the merge's weight is exactly one
/// and its total the slice's), which holds the slice walk, the records and the merge's arithmetic to
/// the whole programs exactly; past one slice the order of the roundings is the grid's own, so the
/// merged rows are held to the double-precision attention over the half-precision cache, no further
/// from it than twice the whole program is (plus a ten-thousandth of the answers' scale).
fn grid_programs(runner: &mut DispatchRunner, first: usize, chunk: usize) -> io::Result<()> {
    const HEAD: usize = 256;
    const KEY_HEADS: usize = 4;
    const GROUP: usize = 6;
    const RECORD: usize = 260;
    let heads = KEY_HEADS * GROUP;
    let row = KEY_HEADS * HEAD;
    let depth = first + chunk;
    let blocks = depth.div_ceil(16) + 2;
    let scale = 1.0 / (HEAD as f32).sqrt();
    let keys: Vec<f32> = (0..depth * row)
        .map(|index| pseudo_random(0x5a1, index) * 0.4)
        .collect();
    let values: Vec<f32> = (0..depth * row)
        .map(|index| pseudo_random(0x5a2, index))
        .collect();
    let queries: Vec<f32> = (0..chunk * heads * HEAD)
        .map(|index| pseudo_random(0x5a3, index) * 0.4)
        .collect();
    let columns = |source: &[f32], stride: usize, start: usize, width: usize| -> Vec<f32> {
        source
            .chunks(stride)
            .flat_map(|line| line[start..start + width].iter().copied())
            .collect()
    };
    let upload = |runner: &mut DispatchRunner,
                  values: &[f32]|
     -> io::Result<tenta_backend_amd::memory::MemoryBuffer> {
        let mut buffer = runner.allocate((values.len() * 4) as u64)?;
        write_floats(&mut buffer, values)?;
        Ok(buffer)
    };
    let floats_of =
        |buffer: &tenta_backend_amd::memory::MemoryBuffer, count: usize| -> io::Result<Vec<f32>> {
            let mut bytes = vec![0u8; count * 4];
            buffer.read(0, &mut bytes)?;
            Ok(bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|word| f32::from_le_bytes(*word))
                .collect())
        };
    let table_of = |runner: &mut DispatchRunner,
                    entries: &[u32]|
     -> io::Result<tenta_backend_amd::memory::MemoryBuffer> {
        let mut table = runner.allocate((entries.len() * 4) as u64)?;
        let raw: Vec<u8> = entries
            .iter()
            .flat_map(|entry| entry.to_le_bytes())
            .collect();
        table.write(0, &raw)?;
        Ok(table)
    };
    let append_of = |width: usize| match width {
        256 => Program::KvAppendBatched256,
        512 => Program::KvAppendBatched512,
        _ => Program::KvAppendBatched,
    };
    // a cache of `pool` blocks of rows of `width`, appended through `append` (true blocks)
    let cache = |runner: &mut DispatchRunner,
                 width: usize,
                 pool: usize,
                 append: &tenta_backend_amd::memory::MemoryBuffer,
                 keys: &[f32],
                 values: &[f32]|
     -> io::Result<(
        tenta_backend_amd::memory::MemoryBuffer,
        tenta_backend_amd::memory::MemoryBuffer,
    )> {
        let cells = pool * 16 * width;
        let mut key_cache = runner.allocate((cells * 2) as u64)?;
        let mut value_cache = runner.allocate((cells * 2) as u64)?;
        key_cache.write(0, &vec![0u8; cells * 2])?;
        value_cache.write(0, &vec![0u8; cells * 2])?;
        let key_source = upload(runner, keys)?;
        let value_source = upload(runner, values)?;
        for (at, count) in [(0usize, first), (first, chunk)] {
            runner.submit(&[Dispatch {
                program: append_of(width),
                barrier: true,
                workgroups: (count * width / 256) as u32,
                arguments: kv_append_arguments(
                    key_cache.va(),
                    value_cache.va(),
                    key_source.va() + (at * width * 4) as u64,
                    value_source.va() + (at * width * 4) as u64,
                    at,
                    0,
                    RowVa::flat(append.va()),
                ),
            }])?;
        }
        Ok((key_cache, value_cache))
    };
    // the whole programs over the whole cache: the reference the one-slice grid is held to
    let backwards: Vec<u32> = (0..=blocks)
        .map(|block| (blocks - 1 - block.min(blocks - 1)) as u32)
        .collect();
    let whole_table = table_of(runner, &backwards)?;
    let whole = cache(runner, row, blocks, &whole_table, &keys, &values)?;
    let whole_prompt = {
        let query = upload(runner, &queries)?;
        let out = runner.allocate((queries.len() * 4) as u64)?;
        runner.submit(&[Dispatch {
            program: Program::AttentionFlashWide,
            barrier: true,
            workgroups: (chunk.div_ceil(16) * heads / 6) as u32,
            arguments: attention_flash_wide_arguments(
                out.va(),
                query.va(),
                whole.0.va(),
                whole.1.va(),
                first,
                0,
                chunk,
                RowVa::flat(whole_table.va()),
            ),
        }])?;
        floats_of(&out, queries.len())?
    };
    let last = &queries[(chunk - 1) * heads * HEAD..];
    let wide = |runner: &mut DispatchRunner,
                program: Program,
                query_heads: usize,
                width: usize,
                reach: usize,
                query: &[f32],
                caches: &(
        tenta_backend_amd::memory::MemoryBuffer,
        tenta_backend_amd::memory::MemoryBuffer,
    ),
                table: &tenta_backend_amd::memory::MemoryBuffer|
     -> io::Result<Vec<f32>> {
        let query = upload(runner, query)?;
        let record = if program == Program::AttentionWideGrid {
            RECORD
        } else {
            HEAD
        };
        let out = runner.allocate((query_heads * record * 4) as u64)?;
        let slices = if reach >= 64 { 2usize } else { 1 };
        let mut counters = runner.allocate((query_heads * 4) as u64)?;
        counters.write(0, &vec![0u8; query_heads * 4])?;
        let slice_rows = runner.allocate((slices * query_heads * HEAD * 4) as u64)?;
        let slice_pairs = runner.allocate((slices * query_heads * 2 * 4) as u64)?;
        let mut arguments = attention_sliced_arguments(
            out.va(),
            query.va(),
            caches.0.va(),
            caches.1.va(),
            reach,
            query_heads,
            GROUP,
            width,
            scale,
            0,
            false,
            slice_rows.va(),
            slice_pairs.va(),
            counters.va(),
            slices,
            reach.div_ceil(slices).next_multiple_of(8),
            RowVa::flat(table.va()),
        );
        if program == Program::AttentionWideGrid {
            // one row: a head's records are one record apart
            arguments.push((0x78, RECORD as u64));
        }
        runner.submit(&[Dispatch {
            program,
            barrier: true,
            workgroups: (query_heads * slices) as u32,
            arguments,
        }])?;
        floats_of(&out, query_heads * record)
    };
    let whole_decode = wide(
        runner,
        Program::AttentionWide,
        heads,
        row,
        depth,
        last,
        &whole,
        &whole_table,
    )?;
    // the double-precision attention over the half-precision cache, every head of every token
    let rounded_keys = through_half(&keys);
    let rounded_values = through_half(&values);
    let head_of = |source: &[f32], key_head: usize| -> Vec<f64> {
        source
            .chunks(row)
            .flat_map(|line| {
                line[key_head * HEAD..(key_head + 1) * HEAD]
                    .iter()
                    .map(|v| f64::from(*v))
            })
            .collect()
    };
    let key_rows: Vec<Vec<f64>> = (0..KEY_HEADS)
        .map(|head| head_of(&rounded_keys, head))
        .collect();
    let value_rows: Vec<Vec<f64>> = (0..KEY_HEADS)
        .map(|head| head_of(&rounded_values, head))
        .collect();
    let mut exact_prompt = vec![0.0f32; queries.len()];
    for token in 0..chunk {
        for head in 0..heads {
            let at = (token * heads + head) * HEAD;
            attend_f64(
                &queries[at..at + HEAD],
                &key_rows[head / GROUP],
                &value_rows[head / GROUP],
                first + token + 1,
                &mut exact_prompt[at..at + HEAD],
            );
        }
    }
    let exact_decode = exact_prompt[(chunk - 1) * heads * HEAD..].to_vec();
    // a head range of an answer of `tokens` tokens of `stride` heads, token-major
    let heads_of =
        |answer: &[f32], tokens: usize, stride: usize, range: std::ops::Range<usize>| -> Vec<f32> {
            (0..tokens)
                .flat_map(|token| {
                    let at = (token * stride + range.start) * HEAD;
                    answer[at..at + range.len() * HEAD].iter().copied()
                })
                .collect()
        };
    let error_of = |answered: &[f32], reference: &[f32]| {
        answered
            .iter()
            .zip(reference)
            .fold(0.0f32, |worst, (a, b)| worst.max((a - b).abs()))
    };
    let answer_scale = exact_prompt
        .iter()
        .fold(0.0f32, |most, value| most.max(value.abs()));
    let mut shapes = 0usize;
    for key_heads in [4usize, 2, 1] {
        let flash = match key_heads {
            4 => Program::AttentionFlashWideGrid,
            2 => Program::AttentionFlashWideGridH12,
            _ => Program::AttentionFlashWideGridH6,
        };
        let width = key_heads * HEAD;
        let query_heads = key_heads * GROUP;
        for key_group in 0..KEY_HEADS / key_heads {
            let group_keys = columns(&keys, row, key_group * width, width);
            let group_values = columns(&values, row, key_group * width, width);
            let group_queries = columns(
                &queries,
                heads * HEAD,
                key_group * query_heads * HEAD,
                query_heads * HEAD,
            );
            let group_last = &group_queries[(chunk - 1) * query_heads * HEAD..];
            let group_heads = key_group * query_heads..(key_group + 1) * query_heads;
            for slices in [1usize, 2, 3, 5, 7] {
                // every slice's records of the prompt and the decode step
                let mut prompt_records = Vec::new();
                let mut decode_records = Vec::new();
                for slice in 0..slices {
                    let held =
                        tenta_tensor_parallel::partition::slice_blocks(blocks, slice, slices);
                    let pool = held.max(1);
                    let local = |index: usize| (pool - 1 - index.min(pool - 1)) as u32;
                    let attend: Vec<u32> = (0..=pool).map(local).collect();
                    let trash = pool as u32;
                    let append: Vec<u32> = (0..=blocks)
                        .map(|block| {
                            if block % slices == slice && block / slices < pool {
                                local(block / slices)
                            } else {
                                trash
                            }
                        })
                        .collect();
                    let attend_table = table_of(runner, &attend)?;
                    let append_table = table_of(runner, &append)?;
                    // the trash block is the pool's slack: one block past it
                    let caches = cache(
                        runner,
                        width,
                        pool + 1,
                        &append_table,
                        &group_keys,
                        &group_values,
                    )?;
                    let query = upload(runner, &group_queries)?;
                    let records = runner.allocate((query_heads * chunk * RECORD * 4) as u64)?;
                    let mut arguments = attention_flash_wide_arguments(
                        records.va(),
                        query.va(),
                        caches.0.va(),
                        caches.1.va(),
                        first,
                        0,
                        chunk,
                        RowVa::flat(attend_table.va()),
                    );
                    arguments.push((0x40, slice as u64));
                    arguments.push((0x44, slices as u64));
                    runner.submit(&[Dispatch {
                        program: flash,
                        barrier: true,
                        workgroups: (chunk.div_ceil(16) * query_heads / flash.heads_per_workgroup())
                            as u32,
                        arguments,
                    }])?;
                    prompt_records.push(records);
                    let reach =
                        tenta_tensor_parallel::partition::slice_positions(depth, slice, slices);
                    let step = wide(
                        runner,
                        Program::AttentionWideGrid,
                        query_heads,
                        width,
                        reach,
                        group_last,
                        &caches,
                        &attend_table,
                    )?;
                    decode_records.push(upload(runner, &step)?);
                }
                // the merge of a share of the group's heads: all of them, and an inner run
                let mut shares: Vec<std::ops::Range<usize>> = Vec::with_capacity(2);
                shares.push(0..query_heads);
                if query_heads > 2 {
                    shares.push(1..query_heads - 1);
                }
                for share in shares {
                    let merge = |runner: &mut DispatchRunner,
                                 sources: &[tenta_backend_amd::memory::MemoryBuffer],
                                 rows: usize,
                                 factor: f32|
                     -> io::Result<Vec<f32>> {
                        let out = runner.allocate((rows * share.len() * HEAD * 4) as u64)?;
                        let mut arguments = vec![(0, out.va())];
                        for (index, source) in sources.iter().enumerate() {
                            arguments.push((
                                8 + 8 * index,
                                source.va() + (share.start * rows * RECORD * 4) as u64,
                            ));
                        }
                        arguments.push((0x48, sources.len() as u64));
                        arguments.push((0x4c, rows as u64));
                        arguments.push((0x50, share.len() as u64));
                        arguments.push((0x54, u64::from(factor.to_bits())));
                        runner.submit(&[Dispatch {
                            program: Program::AttentionGridMerge,
                            barrier: true,
                            workgroups: (rows * share.len()) as u32,
                            arguments,
                        }])?;
                        floats_of(&out, rows * share.len() * HEAD)
                    };
                    let heads_now = group_heads.start + share.start..group_heads.start + share.end;
                    let name = |what: &str| {
                        format!(
                            "grid_{what}_key_heads_{key_heads}_group_{key_group}_slices_{slices}_share_{}_{}_chunk_{chunk}",
                            share.start, share.end
                        )
                    };
                    let prompt = merge(runner, &prompt_records, chunk, std::f32::consts::LOG2_E)?;
                    let decode = merge(runner, &decode_records, 1, 1.0)?;
                    let whole_prompt_heads =
                        heads_of(&whole_prompt, chunk, heads, heads_now.clone());
                    let whole_decode_heads = heads_of(&whole_decode, 1, heads, heads_now.clone());
                    let exact_prompt_heads =
                        heads_of(&exact_prompt, chunk, heads, heads_now.clone());
                    let exact_decode_heads = heads_of(&exact_decode, 1, heads, heads_now.clone());
                    // each comparison names its program, so the coverage check reads it
                    let prompt_compare =
                        |name: &str, answered: &[f32], reference: &[f32], bound: f32| match flash {
                            Program::AttentionFlashWideGrid => compare(
                                Program::AttentionFlashWideGrid,
                                name,
                                answered,
                                reference,
                                bound,
                            ),
                            Program::AttentionFlashWideGridH12 => compare(
                                Program::AttentionFlashWideGridH12,
                                name,
                                answered,
                                reference,
                                bound,
                            ),
                            _ => compare(
                                Program::AttentionFlashWideGridH6,
                                name,
                                answered,
                                reference,
                                bound,
                            ),
                        };
                    if slices == 1 {
                        // one slice: the whole programs' bits
                        prompt_compare(&name("prompt"), &prompt, &whole_prompt_heads, 0.0)?;
                        compare(
                            Program::AttentionWideGrid,
                            &name("decode"),
                            &decode,
                            &whole_decode_heads,
                            0.0,
                        )?;
                        compare(
                            Program::AttentionGridMerge,
                            &name("merge"),
                            &prompt,
                            &whole_prompt_heads,
                            0.0,
                        )?;
                        if prompt
                            .iter()
                            .map(|v| v.to_bits())
                            .ne(whole_prompt_heads.iter().map(|v| v.to_bits()))
                            || decode
                                .iter()
                                .map(|v| v.to_bits())
                                .ne(whole_decode_heads.iter().map(|v| v.to_bits()))
                        {
                            return Err(io::Error::other(format!(
                                "{}: one slice is not the whole program's bits",
                                name("one_slice")
                            )));
                        }
                    } else {
                        let bound = |whole: &[f32], exact: &[f32]| {
                            2.0 * error_of(whole, exact) + 1e-4 * answer_scale
                        };
                        println!(
                            "qwen38_ops {} whole_prompt_error={:.9} whole_decode_error={:.9}",
                            name("against_whole"),
                            error_of(&whole_prompt_heads, &exact_prompt_heads),
                            error_of(&whole_decode_heads, &exact_decode_heads)
                        );
                        prompt_compare(
                            &name("prompt"),
                            &prompt,
                            &exact_prompt_heads,
                            bound(&whole_prompt_heads, &exact_prompt_heads),
                        )?;
                        compare(
                            Program::AttentionWideGrid,
                            &name("decode"),
                            &decode,
                            &exact_decode_heads,
                            bound(&whole_decode_heads, &exact_decode_heads),
                        )?;
                        compare(
                            Program::AttentionGridMerge,
                            &name("merge"),
                            &decode,
                            &exact_decode_heads,
                            bound(&whole_decode_heads, &exact_decode_heads),
                        )?;
                    }
                }
                shapes += 1;
            }
        }
    }
    println!(
        "qwen38_ops grid_programs chunk={chunk} first={first} shapes={shapes} one_slice_bits_equal_to_the_whole_programs=true"
    );
    Ok(())
}

fn main() -> io::Result<()> {
    let registry =
        tenta_quant::NumericRegistry::with_standard_formats().map_err(io::Error::other)?;
    let reference =
        |name| -> Result<tenta_quant::RegisteredSemanticRef, tenta_quant::NumericError> {
            tenta_quant::RegisteredSemanticRef::of(
                registry.resolve(&tenta_quant::standard_alias(&registry, name)?)?,
            )
        };
    let q4_storage = reference("gguf-q4-k").map_err(io::Error::other)?;
    let q6_storage = reference("gguf-q6-k").map_err(io::Error::other)?;
    let q8_storage = reference("gguf-q8-0").map_err(io::Error::other)?;
    registry
        .require_standard_block_storage(&q4_storage, "gguf-q4-k")
        .map_err(io::Error::other)?;
    registry
        .require_standard_block_storage(&q6_storage, "gguf-q6-k")
        .map_err(io::Error::other)?;
    registry
        .require_standard_block_storage(&q8_storage, "gguf-q8-0")
        .map_err(io::Error::other)?;

    let shape = QwenShape::QWEN_38_27B;
    let mut runner = DispatchRunner::open()?;
    fp8_cache_prototype(&mut runner)?;
    // a chunk off a tile and part-way through one, and one wider than a 256-row pass
    share_programs(&mut runner, 37, 43)?;
    share_programs(&mut runner, 100, 300)?;
    // the grid's slice programs (ADR-0049 S24-8), at the same two chunks
    grid_programs(&mut runner, 37, 43)?;
    grid_programs(&mut runner, 100, 300)?;
    // the dense engine's shares: a chunk of three tiles, and a whole 256-row pass (S24-7b)
    dense_share_programs(&mut runner, 37, 48)?;
    dense_share_programs(&mut runner, 300, 256)?;

    // Every width the model normalizes over, checked on the same kernel.
    for (label, width, rows) in [
        ("hidden", shape.hidden, 8usize),
        ("attention_head", shape.head_dim, 24),
        ("recurrence_head", shape.state, 48),
    ] {
        let values: Vec<f32> = (0..rows * width)
            .map(|index| pseudo_random(0x9e37_79b9, index))
            .collect();
        let weight: Vec<f32> = (0..width)
            .map(|index| 0.5 + pseudo_random(0x1234_4321, index) * 0.1)
            .collect();

        let mut input = runner.allocate((rows * width * 4) as u64)?;
        let mut weights = runner.allocate((width * 4) as u64)?;
        let output = runner.allocate((rows * width * 4) as u64)?;
        write_floats(&mut input, &values)?;
        write_floats(&mut weights, &weight)?;

        runner.submit(&[Dispatch {
            program: Program::RmsRow,
            barrier: true,
            workgroups: rows as u32,
            arguments: norm_arguments(
                output.va(),
                input.va(),
                weights.va(),
                width,
                shape.epsilon,
                1.0 / width as f32,
                0,
                0,
                0,
                0,
                0,
                0,
            ),
        }])?;
        let native = read_floats(&output, rows * width)?;
        let mut expected = values.clone();
        for row in 0..rows {
            rms_norm(
                &mut expected[row * width..(row + 1) * width],
                &weight,
                shape.epsilon,
            );
        }
        // The device takes a square root and a reciprocal, each correct to about one unit in
        // the last place, where the reference divides in full precision.
        compare(
            Program::RmsRow,
            &format!("rms_{label}"),
            &native,
            &expected,
            2.0e-5,
        )?;

        runner.submit(&[Dispatch {
            program: Program::L2Row,
            barrier: true,
            workgroups: rows as u32,
            arguments: norm_arguments(
                output.va(),
                input.va(),
                0,
                width,
                shape.epsilon,
                1.0,
                0,
                0,
                0,
                0,
                0,
                0,
            ),
        }])?;
        let native = read_floats(&output, rows * width)?;
        let mut expected = values.clone();
        for row in 0..rows {
            l2_norm(&mut expected[row * width..(row + 1) * width], shape.epsilon);
        }
        compare(
            Program::L2Row,
            &format!("l2_{label}"),
            &native,
            &expected,
            2.0e-5,
        )?;
    }

    // The small operations of both blocks: the two gates, the recurrence decay and the residual.
    let count = 6_144usize;
    let a: Vec<f32> = (0..count)
        .map(|index| pseudo_random(0xa1, index) * 3.0)
        .collect();
    let b: Vec<f32> = (0..count)
        .map(|index| pseudo_random(0xb2, index) * 3.0)
        .collect();
    let c: Vec<f32> = (0..count).map(|index| pseudo_random(0xc3, index)).collect();
    let mut ba = runner.allocate((count * 4) as u64)?;
    let mut bb = runner.allocate((count * 4) as u64)?;
    let mut bc = runner.allocate((count * 4) as u64)?;
    let out = runner.allocate((count * 4) as u64)?;
    write_floats(&mut ba, &a)?;
    write_floats(&mut bb, &b)?;
    write_floats(&mut bc, &c)?;
    let cases: [ElementwiseCase; 5] = [
        ("sigmoid_gate", ElementwiseOp::SigmoidGate, |a, b, _| {
            a * sigmoid(b)
        }),
        ("silu_gate", ElementwiseOp::SiluGate, |a, b, _| a * silu(b)),
        ("decay", ElementwiseOp::Decay, |a, b, c| softplus(a + b) * c),
        ("add", ElementwiseOp::Add, |a, b, _| a + b),
        ("add_add", ElementwiseOp::AddAdd, |a, b, c| c + (a + b)),
    ];
    for (label, op, expect) in cases {
        runner.submit(&[Dispatch {
            program: Program::Elementwise,
            barrier: true,
            workgroups: count.div_ceil(256) as u32,
            arguments: elementwise_flat(out.va(), ba.va(), bb.va(), bc.va(), count, op),
        }])?;
        let native = read_floats(&out, count)?;
        let expected: Vec<f32> = (0..count)
            .map(|index| expect(a[index], b[index], c[index]))
            .collect();
        compare(Program::Elementwise, label, &native, &expected, 3.0e-5)?;
    }

    // The rotary, over the shape the attention block uses.
    let tokens = 4usize;
    let rows = tokens * shape.heads;
    let values: Vec<f32> = (0..rows * shape.head_dim)
        .map(|index| pseudo_random(0xd4, index))
        .collect();
    let mut heads_buffer = runner.allocate((values.len() * 4) as u64)?;
    write_floats(&mut heads_buffer, &values)?;
    runner.submit(&[Dispatch {
        program: Program::RotaryPartial,
        barrier: true,
        workgroups: rows as u32,
        arguments: rotary_arguments(
            heads_buffer.va(),
            shape.head_dim,
            shape.rotary_dim,
            shape.heads,
            0,
            shape.rope_base,
        ),
    }])?;
    let native = read_floats(&heads_buffer, values.len())?;
    let mut expected = values.clone();
    for row in 0..rows {
        rotate_head(
            &mut expected[row * shape.head_dim..(row + 1) * shape.head_dim],
            row / shape.heads,
            shape.rotary_dim,
            shape.rope_base,
        );
    }
    if std::env::var_os("TF_SHOW").is_some() {
        for row in [0usize, 24] {
            for pair in 0..3 {
                let low = row * shape.head_dim + pair;
                let high = low + shape.rotary_dim / 2;
                println!(
                    "  row={row} pair={pair} in=({:.5},{:.5}) native=({:.5},{:.5}) reference=({:.5},{:.5})",
                    values[low],
                    values[high],
                    native[low],
                    native[high],
                    expected[low],
                    expected[high]
                );
            }
            println!(
                "  row={row} untouched native={:.5} reference={:.5}",
                native[row * shape.head_dim + 200],
                expected[row * shape.head_dim + 200]
            );
        }
    }
    compare(
        Program::RotaryPartial,
        "rotary_partial",
        &native,
        &expected,
        3.0e-5,
    )?;

    // The causal convolution, over the recurrence's own channel count.
    let channels = shape.conv_channels();
    let carried: Vec<f32> = (0..(shape.conv_kernel - 1) * channels)
        .map(|index| pseudo_random(0xe5, index))
        .collect();
    let current: Vec<f32> = (0..channels)
        .map(|index| pseudo_random(0xf6, index))
        .collect();
    let weight: Vec<f32> = (0..channels * shape.conv_kernel)
        .map(|index| pseudo_random(0x07, index) * 0.3)
        .collect();
    let mut window = runner.allocate((carried.len() * 4) as u64)?;
    let mut signal = runner.allocate((channels * 4) as u64)?;
    let mut taps = runner.allocate((weight.len() * 4) as u64)?;
    let convolved = runner.allocate((channels * 4) as u64)?;
    write_floats(&mut window, &carried)?;
    write_floats(&mut signal, &current)?;
    write_floats(&mut taps, &weight)?;
    runner.submit(&[Dispatch {
        program: Program::ConvCausal,
        barrier: true,
        workgroups: (channels / shape.state) as u32,
        arguments: conv_arguments(
            convolved.va(),
            signal.va(),
            window.va(),
            taps.va(),
            channels,
            shape.conv_kernel,
            1,
            0.0,
            1.0,
            0,
            0,
        ),
    }])?;
    let native = read_floats(&convolved, channels)?;
    let mut full = carried.clone();
    full.extend_from_slice(&current);
    let mut expected = vec![0.0f32; channels];
    conv_step(&full, &weight, channels, shape.conv_kernel, &mut expected);
    for value in expected.iter_mut() {
        *value = silu(*value);
    }
    if std::env::var_os("TF_SHOW").is_some() {
        for index in 0..4 {
            println!(
                "  conv c={index} native={:.6} reference={:.6} raw_in={:.6} taps=({:.4},{:.4},{:.4},{:.4})",
                native[index],
                expected[index],
                current[index],
                weight[index * 4],
                weight[index * 4 + 1],
                weight[index * 4 + 2],
                weight[index * 4 + 3]
            );
        }
    }
    compare(
        Program::ConvCausal,
        "conv_causal",
        &native,
        &expected,
        3.0e-5,
    )?;

    // The same pass with the length normalization it carries: the query heads take the
    // recurrence's own scale, the key heads take one, and the value heads take neither.
    {
        write_floats(&mut window, &carried)?;
        runner.submit(&[Dispatch {
            program: Program::ConvCausal,
            barrier: true,
            workgroups: (channels / shape.state) as u32,
            arguments: conv_arguments(
                convolved.va(),
                signal.va(),
                window.va(),
                taps.va(),
                channels,
                shape.conv_kernel,
                1,
                shape.epsilon,
                1.0 / (shape.state as f32).sqrt(),
                shape.key_heads,
                2 * shape.key_heads,
            ),
        }])?;
        let native = read_floats(&convolved, channels)?;
        let mut wanted = expected.clone();
        for head in 0..channels / shape.state {
            if head >= 2 * shape.key_heads {
                continue;
            }
            let post = if head < shape.key_heads {
                1.0 / (shape.state as f32).sqrt()
            } else {
                1.0
            };
            let slice = &mut wanted[head * shape.state..(head + 1) * shape.state];
            let mut owned = slice.to_vec();
            l2_norm(&mut owned, shape.epsilon);
            for (target, value) in slice.iter_mut().zip(owned) {
                *target = value * post;
            }
        }
        compare(
            Program::ConvCausal,
            "conv_causal_normalized",
            &native,
            &wanted,
            3.0e-5,
        )?;
    }
    // the window must have advanced by exactly one token
    let advanced = read_floats(&window, carried.len())?;
    compare(
        Program::ConvCausal,
        "conv_window",
        &advanced[..2 * channels],
        &carried[channels..],
        0.0,
    )?;
    compare(
        Program::ConvCausal,
        "conv_window_tail",
        &advanced[2 * channels..],
        &current,
        0.0,
    )?;

    // The gated delta rule, over every recurrence head at once.
    let width = shape.state;
    let heads = shape.value_heads;
    let reference_state: Vec<f32> = (0..heads * width * width)
        .map(|index| pseudo_random(0x18, index) * 0.05)
        .collect();
    let query: Vec<f32> = (0..heads * width)
        .map(|index| pseudo_random(0x29, index))
        .collect();
    let key: Vec<f32> = (0..heads * width)
        .map(|index| pseudo_random(0x3a, index))
        .collect();
    let value: Vec<f32> = (0..heads * width)
        .map(|index| pseudo_random(0x4b, index))
        .collect();
    let gate: Vec<f32> = (0..heads)
        .map(|index| -0.1 - pseudo_random(0x5c, index).abs())
        .collect();
    let beta: Vec<f32> = (0..heads)
        .map(|index| sigmoid(pseudo_random(0x6d, index)))
        .collect();
    // the device holds the state value-major, so the row a thread owns is contiguous
    let mut device_state = vec![0.0f32; reference_state.len()];
    for head in 0..heads {
        for i in 0..width {
            for j in 0..width {
                device_state[head * width * width + j * width + i] =
                    reference_state[head * width * width + i * width + j];
            }
        }
    }
    // the chunked form keeps two state loads in flight, so it reads a little past the last row
    let mut state_buffer = runner.allocate((device_state.len() * 4 + 4_096) as u64)?;
    let mut q_buffer = runner.allocate((query.len() * 4) as u64)?;
    let mut k_buffer = runner.allocate((key.len() * 4) as u64)?;
    let mut v_buffer = runner.allocate((value.len() * 4) as u64)?;
    let mut g_buffer = runner.allocate((gate.len() * 4) as u64)?;
    let mut b_buffer = runner.allocate((beta.len() * 4) as u64)?;
    let delta_out = runner.allocate((heads * width * 4) as u64)?;
    write_floats(&mut state_buffer, &device_state)?;
    write_floats(&mut q_buffer, &query)?;
    write_floats(&mut k_buffer, &key)?;
    write_floats(&mut v_buffer, &value)?;
    write_floats(&mut g_buffer, &gate)?;
    write_floats(&mut b_buffer, &beta)?;
    runner.submit(&[Dispatch {
        program: Program::DeltaRule,
        barrier: true,
        workgroups: heads as u32,
        arguments: delta_arguments(
            delta_out.va(),
            state_buffer.va(),
            q_buffer.va(),
            width,
            k_buffer.va(),
            v_buffer.va(),
            g_buffer.va(),
            b_buffer.va(),
            heads,
            1,
            0,
            0,
            0,
            0.0,
            0.0,
            0,
            0,
            0,
            0,
            0,
        ),
    }])?;
    let native = read_floats(&delta_out, heads * width)?;
    let mut expected = vec![0.0f32; heads * width];
    let mut walking = reference_state.clone();
    for head in 0..heads {
        let span = width * width;
        delta_net_step(
            &mut walking[head * span..(head + 1) * span],
            &query[head * width..(head + 1) * width],
            &key[head * width..(head + 1) * width],
            &value[head * width..(head + 1) * width],
            gate[head],
            beta[head],
            &mut expected[head * width..(head + 1) * width],
        )
        .map_err(io::Error::other)?;
    }
    compare(Program::DeltaRule, "delta_rule", &native, &expected, 5.0e-5)?;

    // The attention, over the head width and grouping the model uses, on a cache of many positions.
    let positions = 37usize;
    let group = shape.heads / shape.kv_heads;
    let cache_row = shape.kv_heads * shape.head_dim;
    let queries: Vec<f32> = (0..shape.heads * shape.head_dim)
        .map(|index| pseudo_random(0x7e, index) * 0.4)
        .collect();
    let keys: Vec<f32> = (0..positions * cache_row)
        .map(|index| pseudo_random(0x8f, index) * 0.4)
        .collect();
    let cached: Vec<f32> = (0..positions * cache_row)
        .map(|index| pseudo_random(0x90, index))
        .collect();
    let mut q_dev = runner.allocate((queries.len() * 4) as u64)?;
    let mut k_dev = runner.allocate((keys.len() * 2) as u64)?;
    let mut v_dev = runner.allocate((cached.len() * 2) as u64)?;
    let attn_out = runner.allocate((queries.len() * 4) as u64)?;
    write_floats(&mut q_dev, &queries)?;
    write_halves(&mut k_dev, &keys)?;
    write_halves(&mut v_dev, &cached)?;
    let keys = through_half(&keys);
    let cached = through_half(&cached);
    // **An identity row of the block table**: entry `i` names block `i`, which is the flat cache
    // this reader compares against. The scan places every read by one entry of it
    // (`TF-P02-068` step two), so `entry * 16 + (position & 15)` is the position itself here.
    let mut scan_row = runner.allocate((positions.div_ceil(16) * 4) as u64)?;
    {
        let entries: Vec<u8> = (0..positions.div_ceil(16) as u32)
            .flat_map(u32::to_le_bytes)
            .collect();
        scan_row.write(0, &entries)?;
    }
    runner.submit(&[Dispatch {
        program: Program::AttentionWide,
        barrier: true,
        workgroups: shape.heads as u32,
        arguments: attention_arguments(
            attn_out.va(),
            q_dev.va(),
            k_dev.va(),
            v_dev.va(),
            positions,
            shape.heads,
            group,
            cache_row,
            1.0 / (shape.head_dim as f32).sqrt(),
            0,
            false,
            RowVa::flat(scan_row.va()),
        ),
    }])?;
    let native = read_floats(&attn_out, queries.len())?;
    let mut expected = vec![0.0f32; queries.len()];
    for head in 0..shape.heads {
        let kv = head / group;
        let mut key_run = Vec::with_capacity(positions * shape.head_dim);
        let mut value_run = Vec::with_capacity(positions * shape.head_dim);
        for step in 0..positions {
            let base = step * cache_row + kv * shape.head_dim;
            key_run.extend_from_slice(&keys[base..base + shape.head_dim]);
            value_run.extend_from_slice(&cached[base..base + shape.head_dim]);
        }
        attend(
            &queries[head * shape.head_dim..(head + 1) * shape.head_dim],
            &key_run,
            &value_run,
            positions,
            &mut expected[head * shape.head_dim..(head + 1) * shape.head_dim],
        );
    }
    compare(
        Program::AttentionWide,
        "attention_wide",
        &native,
        &expected,
        5.0e-5,
    )?;

    // **The same attention with the cache cut into slices across workgroups.** Each slice publishes
    // the row it accumulated with its maximum and its total and the last one folds them, so this
    // checks the cross-workgroup fold against the same exact reference — including the case where
    // a slice reaches past the cache and holds nothing at all.
    let counters = runner.allocate((shape.heads * 4) as u64)?;
    let slice_rows = runner.allocate((8 * shape.heads * shape.head_dim * 4) as u64)?;
    let slice_pairs = runner.allocate((8 * shape.heads * 2 * 4) as u64)?;
    for slices in [2usize, 4, 8] {
        let mut zeroed = runner.allocate((shape.heads * 4) as u64)?;
        zeroed.write(0, &vec![0u8; shape.heads * 4])?;
        let per = positions.div_ceil(slices).next_multiple_of(8);
        runner.submit(&[Dispatch {
            program: Program::AttentionWide,
            barrier: true,
            workgroups: (shape.heads * slices) as u32,
            arguments: attention_sliced_arguments(
                attn_out.va(),
                q_dev.va(),
                k_dev.va(),
                v_dev.va(),
                positions,
                shape.heads,
                group,
                cache_row,
                1.0 / (shape.head_dim as f32).sqrt(),
                0,
                false,
                slice_rows.va(),
                slice_pairs.va(),
                zeroed.va(),
                slices,
                per,
                RowVa::flat(scan_row.va()),
            ),
        }])?;
        let sliced = read_floats(&attn_out, queries.len())?;
        compare(
            Program::AttentionWide,
            &format!("attention_wide_slices{slices}"),
            &sliced,
            &expected,
            5.0e-5,
        )?;
    }
    let _ = (&counters, &slice_rows, &slice_pairs);

    // The same attention over a causal chunk, once a token to a workgroup and once a tile of four
    // tokens to a workgroup. A chunk of forty-three leaves the last tile three quarters full, which
    // is the case that has to read and store nothing past the end, and gives the E4M3 programs'
    // two tiles of queries a workgroup rows to answer in both (TF-P02-095 S18).
    let chunk = 43usize;
    let first = 16usize;
    let depth = first + chunk;
    // The matrix program walks whole sixteen-key tiles, so the cache it reads has to hold them
    // even where the chunk does not fill them. The reference never looks past `depth`.
    let padded = depth.div_ceil(16) * 16 + 16;
    let chunk_queries: Vec<f32> = (0..chunk * shape.heads * shape.head_dim)
        .map(|index| pseudo_random(0xc4, index) * 0.4)
        .collect();
    let chunk_keys: Vec<f32> = (0..padded * cache_row)
        .map(|index| pseudo_random(0xc5, index) * 0.4)
        .collect();
    let chunk_values: Vec<f32> = (0..padded * cache_row)
        .map(|index| pseudo_random(0xc6, index))
        .collect();
    let mut cq_dev = runner.allocate((chunk_queries.len() * 4) as u64)?;
    let mut ck_dev = runner.allocate((chunk_keys.len() * 2) as u64)?;
    let mut cv_dev = runner.allocate((chunk_values.len() * 2) as u64)?;
    let plain_out = runner.allocate((chunk_queries.len() * 4) as u64)?;
    let tiled_out = runner.allocate((chunk_queries.len() * 4) as u64)?;
    write_floats(&mut cq_dev, &chunk_queries)?;
    write_halves(&mut ck_dev, &chunk_keys)?;
    write_halves(&mut cv_dev, &chunk_values)?;
    let chunk_keys = through_half(&chunk_keys);
    let chunk_values = through_half(&chunk_values);
    // **An identity row of the block table**: entry `i` names block `i`, which is the flat cache
    // this reader compares against. The scan places every read by one entry of it
    // (`TF-P02-068` step two), so `entry * 16 + (position & 15)` is the position itself here.
    let mut plain_row = runner.allocate(((first + chunk).div_ceil(16) * 4) as u64)?;
    {
        let entries: Vec<u8> = (0..(first + chunk).div_ceil(16) as u32)
            .flat_map(u32::to_le_bytes)
            .collect();
        plain_row.write(0, &entries)?;
    }
    runner.submit(&[Dispatch {
        program: Program::AttentionWide,
        barrier: true,
        workgroups: (chunk * shape.heads) as u32,
        arguments: attention_arguments(
            plain_out.va(),
            cq_dev.va(),
            ck_dev.va(),
            cv_dev.va(),
            first,
            shape.heads,
            group,
            cache_row,
            1.0 / (shape.head_dim as f32).sqrt(),
            0,
            true,
            RowVa::flat(plain_row.va()),
        ),
    }])?;
    let tiles = chunk.div_ceil(ATTENTION_TILE_TOKENS);
    runner.submit(&[Dispatch {
        program: Program::AttentionWideTiled,
        barrier: true,
        workgroups: (tiles * shape.heads) as u32,
        arguments: attention_tiled_arguments(
            tiled_out.va(),
            cq_dev.va(),
            ck_dev.va(),
            cv_dev.va(),
            first,
            shape.heads,
            group,
            cache_row,
            1.0 / (shape.head_dim as f32).sqrt(),
            0,
            chunk,
            // The same identity row the untiled reader above uses: this dispatch scans the same
            // chunk, so `first + chunk` covers it.
            RowVa::flat(plain_row.va()),
        ),
    }])?;
    let flash_out = runner.allocate((chunk_queries.len() * 4) as u64)?;
    // **An identity row of the block table**, so the addresses this reader compares against are
    // the ones a flat cache has: entry `i` names block `i`. The kernel reads one entry a key tile
    // (`TF-P02-068` step two); a pooled row is what a server hands it.
    let mut flash_row = runner.allocate(((first + chunk).div_ceil(16) * 4) as u64)?;
    {
        let entries: Vec<u8> = (0..(first + chunk).div_ceil(16) as u32)
            .flat_map(u32::to_le_bytes)
            .collect();
        flash_row.write(0, &entries)?;
    }
    runner.submit(&[Dispatch {
        program: Program::AttentionFlashWide,
        barrier: true,
        workgroups: (chunk.div_ceil(16) * shape.heads
            / Program::AttentionFlashWide.heads_per_workgroup()) as u32,
        arguments: attention_flash_wide_arguments(
            flash_out.va(),
            cq_dev.va(),
            ck_dev.va(),
            cv_dev.va(),
            first,
            0,
            chunk,
            RowVa::flat(flash_row.va()),
        ),
    }])?;
    let flash = read_floats(&flash_out, chunk_queries.len())?;
    // **The lossy W4A8 mode's E4M3 program** (TF-P02-095 S18): the same arguments and grid.
    let fp8_out = runner.allocate((chunk_queries.len() * 4) as u64)?;
    runner.submit(&[Dispatch {
        program: Program::AttentionFlashFp8,
        barrier: true,
        workgroups: (chunk.div_ceil(Program::AttentionFlashFp8.query_tile()) * shape.heads
            / Program::AttentionFlashFp8.heads_per_workgroup()) as u32,
        arguments: attention_flash_wide_arguments(
            fp8_out.va(),
            cq_dev.va(),
            ck_dev.va(),
            cv_dev.va(),
            first,
            0,
            chunk,
            RowVa::flat(flash_row.va()),
        ),
    }])?;
    let fp8 = read_floats(&fp8_out, chunk_queries.len())?;
    let plain = read_floats(&plain_out, chunk_queries.len())?;
    let tiled = read_floats(&tiled_out, chunk_queries.len())?;
    let mut expected = vec![0.0f32; chunk_queries.len()];
    for token in 0..chunk {
        let reach = first + token + 1;
        for head in 0..shape.heads {
            let kv = head / group;
            let mut key_run = Vec::with_capacity(reach * shape.head_dim);
            let mut value_run = Vec::with_capacity(reach * shape.head_dim);
            for step in 0..reach {
                let base = step * cache_row + kv * shape.head_dim;
                key_run.extend_from_slice(&chunk_keys[base..base + shape.head_dim]);
                value_run.extend_from_slice(&chunk_values[base..base + shape.head_dim]);
            }
            let row = (token * shape.heads + head) * shape.head_dim;
            attend(
                &chunk_queries[row..row + shape.head_dim],
                &key_run,
                &value_run,
                reach,
                &mut expected[row..row + shape.head_dim],
            );
        }
    }
    compare(
        Program::AttentionWide,
        "attention_wide_causal",
        &plain,
        &expected,
        5.0e-5,
    )?;
    // **The tiled program narrows the query too**, because that is what lets its dot product take
    // two elements to an instruction, so it is held to what half precision can carry rather than to
    // what single precision can. The untiled program above keeps its query and stays at `5e-5`.
    compare(
        Program::AttentionWideTiled,
        "attention_wide_tiled",
        &tiled,
        &expected,
        5.0e-3,
    )?;
    // The matrix program carries everything in half precision — the query, the cache and both
    // products — so it is held to the same half-precision tolerance as the tiled one.
    compare(
        Program::AttentionFlashWide,
        "attention_flash_wide",
        &flash,
        &expected,
        5.0e-3,
    )?;
    // E4M3 query, keys, values and weights: held to what three mantissa bits carry, and printed.
    compare(
        Program::AttentionFlashFp8,
        "attention_flash_fp8",
        &fp8,
        &expected,
        6.0e-2,
    )?;
    // **Each card's half of a tensor-parallel pair** (TF-P02-095 S13): the same program at twelve
    // heads over two key heads, over that card's query heads and its two key heads of the cache,
    // compact. Every head answers what the twenty-four-head program answers for it, bit for bit,
    // and so what the reference does.
    {
        let (heads, kv_heads) = (shape.heads / 2, shape.heads / group / 2);
        let (width, row) = (heads * shape.head_dim, kv_heads * shape.head_dim);
        for (card, program, whole_answer, name) in [
            (
                0,
                Program::AttentionFlashWideH12,
                &flash,
                "attention_flash_wide_h12",
            ),
            (
                1,
                Program::AttentionFlashWideH12,
                &flash,
                "attention_flash_wide_h12",
            ),
            (
                0,
                Program::AttentionFlashFp8H12,
                &fp8,
                "attention_flash_fp8_h12",
            ),
            (
                1,
                Program::AttentionFlashFp8H12,
                &fp8,
                "attention_flash_fp8_h12",
            ),
        ] {
            let queries: Vec<f32> = (0..chunk)
                .flat_map(|token| {
                    let at = (token * shape.heads + card * heads) * shape.head_dim;
                    chunk_queries[at..at + width].iter().copied()
                })
                .collect();
            let half_cache = |cache: &[f32]| -> Vec<f32> {
                (0..padded)
                    .flat_map(|position| {
                        let at = position * cache_row + card * row;
                        cache[at..at + row].iter().copied()
                    })
                    .collect()
            };
            let mut q_dev = runner.allocate((queries.len() * 4) as u64)?;
            let mut k_dev = runner.allocate((padded * row * 2) as u64)?;
            let mut v_dev = runner.allocate((padded * row * 2) as u64)?;
            let out = runner.allocate((queries.len() * 4) as u64)?;
            write_floats(&mut q_dev, &queries)?;
            write_halves(&mut k_dev, &half_cache(&chunk_keys))?;
            write_halves(&mut v_dev, &half_cache(&chunk_values))?;
            runner.submit(&[Dispatch {
                program,
                barrier: true,
                workgroups: (chunk.div_ceil(program.query_tile()) * heads
                    / program.heads_per_workgroup()) as u32,
                arguments: attention_flash_wide_arguments(
                    out.va(),
                    q_dev.va(),
                    k_dev.va(),
                    v_dev.va(),
                    first,
                    0,
                    chunk,
                    RowVa::flat(flash_row.va()),
                ),
            }])?;
            let answered = read_floats(&out, queries.len())?;
            let (mut whole, mut reference) = (Vec::new(), Vec::new());
            for token in 0..chunk {
                let at = (token * shape.heads + card * heads) * shape.head_dim;
                whole.extend_from_slice(&whole_answer[at..at + width]);
                reference.extend_from_slice(&expected[at..at + width]);
            }
            if answered
                .iter()
                .map(|value| value.to_bits())
                .ne(whole.iter().map(|value| value.to_bits()))
            {
                return Err(io::Error::other(format!(
                    "card {card}'s twelve heads differ from the twenty-four-head program's"
                )));
            }
            if program == Program::AttentionFlashFp8H12 {
                compare(
                    Program::AttentionFlashFp8H12,
                    name,
                    &answered,
                    &reference,
                    6.0e-2,
                )?;
            } else {
                compare(
                    Program::AttentionFlashWideH12,
                    name,
                    &answered,
                    &reference,
                    5.0e-3,
                )?;
            }
        }
    }
    // **A position a token cannot reach still folds as the exact identity**, which is what the tile
    // itself does not change; what does change is the deferred rescale, which holds the accumulator
    // against a maximum allowed to lag, so the two answers agree to a rounding rather than to the
    // bit. Reported as a number so a change in it is visible rather than absorbed by a tolerance.
    let drift = plain
        .iter()
        .zip(&tiled)
        .fold(0.0f32, |worst, (a, b)| worst.max((a - b).abs()));
    println!("qwen38_ops attention_wide_tiled drift_from_untiled={drift:.9}");
    if !drift.le(&5.0e-3) {
        return Err(io::Error::other(format!(
            "the tiled attention departs from the untiled one by {drift}"
        )));
    }

    // The query of an attention block is interleaved with its gate, so the norm reads a strided
    // source and writes a compact one. This is the shape the engine uses, not a synthetic one.
    let mixed: Vec<f32> = (0..shape.heads * shape.head_dim * 2)
        .map(|index| pseudo_random(0xb0, index))
        .collect();
    let q_weight: Vec<f32> = (0..shape.head_dim)
        .map(|index| 0.5 + pseudo_random(0xb1, index) * 0.1)
        .collect();
    let mut mixed_dev = runner.allocate((mixed.len() * 4) as u64)?;
    let mut qw_dev = runner.allocate((q_weight.len() * 4) as u64)?;
    let compact = runner.allocate((shape.heads * shape.head_dim * 4) as u64)?;
    write_floats(&mut mixed_dev, &mixed)?;
    write_floats(&mut qw_dev, &q_weight)?;
    runner.submit(&[Dispatch {
        program: Program::RmsRow,
        barrier: true,
        workgroups: shape.heads as u32,
        arguments: norm_arguments(
            compact.va(),
            mixed_dev.va(),
            qw_dev.va(),
            shape.head_dim,
            shape.epsilon,
            1.0 / shape.head_dim as f32,
            shape.head_dim * 2,
            0,
            0,
            0,
            0,
            0,
        ),
    }])?;
    let native = read_floats(&compact, shape.heads * shape.head_dim)?;
    let mut expected = vec![0.0f32; shape.heads * shape.head_dim];
    for head in 0..shape.heads {
        let base = head * shape.head_dim * 2;
        expected[head * shape.head_dim..(head + 1) * shape.head_dim]
            .copy_from_slice(&mixed[base..base + shape.head_dim]);
        rms_norm(
            &mut expected[head * shape.head_dim..(head + 1) * shape.head_dim],
            &q_weight,
            shape.epsilon,
        );
    }
    compare(
        Program::RmsRow,
        "rms_strided_query",
        &native,
        &expected,
        2.0e-5,
    )?;
    // **Several rows a workgroup answer what one row a workgroup does, bit for bit**
    // (TF-P02-095 S18): the strided query norm at 256 and a recurrence head's gated norm at 128.
    {
        let rows_out = runner.allocate((shape.heads * shape.head_dim * 4) as u64)?;
        let arguments = norm_arguments(
            rows_out.va(),
            mixed_dev.va(),
            qw_dev.va(),
            shape.head_dim,
            shape.epsilon,
            1.0 / shape.head_dim as f32,
            shape.head_dim * 2,
            0,
            0,
            0,
            0,
            0,
        );
        runner.submit(&[Dispatch {
            program: Program::RmsRows,
            barrier: true,
            workgroups: (shape.heads / 4) as u32,
            arguments,
        }])?;
        let rows = read_floats(&rows_out, shape.heads * shape.head_dim)?;
        if rows
            .iter()
            .map(|value| value.to_bits())
            .ne(native.iter().map(|value| value.to_bits()))
        {
            return Err(io::Error::other(
                "four query rows a workgroup differ from one a workgroup",
            ));
        }
        let (gated_rows, width) = (64usize, 128usize);
        let source: Vec<f32> = (0..gated_rows * width)
            .map(|index| pseudo_random(0xb7, index) * 3.0)
            .collect();
        let gate: Vec<f32> = (0..gated_rows * width)
            .map(|index| pseudo_random(0xb8, index) * 4.0)
            .collect();
        let weight: Vec<f32> = (0..width)
            .map(|index| 0.5 + pseudo_random(0xb9, index) * 0.1)
            .collect();
        let mut source_dev = runner.allocate((source.len() * 4) as u64)?;
        let mut gate_dev = runner.allocate((gate.len() * 4) as u64)?;
        let mut weight_dev = runner.allocate((weight.len() * 4) as u64)?;
        let one_out = runner.allocate((source.len() * 4) as u64)?;
        let many_out = runner.allocate((source.len() * 4) as u64)?;
        write_floats(&mut source_dev, &source)?;
        write_floats(&mut gate_dev, &gate)?;
        write_floats(&mut weight_dev, &weight)?;
        let gated = |output: u64| {
            norm_arguments(
                output,
                source_dev.va(),
                weight_dev.va(),
                width,
                shape.epsilon,
                1.0 / width as f32,
                0,
                0,
                0,
                0,
                0,
                gate_dev.va(),
            )
        };
        runner.submit(&[
            Dispatch {
                program: Program::RmsRow,
                barrier: true,
                workgroups: gated_rows as u32,
                arguments: gated(one_out.va()),
            },
            Dispatch {
                program: Program::RmsRows,
                barrier: true,
                workgroups: (gated_rows / 8) as u32,
                arguments: gated(many_out.va()),
            },
        ])?;
        let one = read_floats(&one_out, source.len())?;
        let many = read_floats(&many_out, source.len())?;
        if many
            .iter()
            .map(|value| value.to_bits())
            .ne(one.iter().map(|value| value.to_bits()))
        {
            return Err(io::Error::other(
                "eight gated rows a workgroup differ from one a workgroup",
            ));
        }
        let mut expected = source.clone();
        for row in 0..gated_rows {
            let at = row * width;
            rms_norm(&mut expected[at..at + width], &weight, shape.epsilon);
            for column in 0..width {
                let g = gate[at + column];
                expected[at + column] *= g / (1.0 + (-g).exp());
            }
        }
        compare(Program::RmsRows, "rms_rows_gated", &many, &expected, 2.0e-4)?;
    }

    // The recurrence has three times as many value heads as key heads, and the kernel finds its own
    // key row rather than being handed a repeated copy.
    let tiled_query: Vec<f32> = (0..shape.key_heads * width)
        .map(|index| pseudo_random(0x29, index))
        .collect();
    let tiled_key: Vec<f32> = (0..shape.key_heads * width)
        .map(|index| pseudo_random(0x3a, index))
        .collect();
    let mut tq = runner.allocate((tiled_query.len() * 4) as u64)?;
    let mut tk = runner.allocate((tiled_key.len() * 4) as u64)?;
    write_floats(&mut tq, &tiled_query)?;
    write_floats(&mut tk, &tiled_key)?;
    write_floats(&mut state_buffer, &device_state)?;
    runner.submit(&[Dispatch {
        program: Program::DeltaRule,
        barrier: true,
        workgroups: heads as u32,
        arguments: delta_arguments(
            delta_out.va(),
            state_buffer.va(),
            tq.va(),
            width,
            tk.va(),
            v_buffer.va(),
            g_buffer.va(),
            b_buffer.va(),
            shape.key_heads,
            1,
            0,
            0,
            0,
            0.0,
            0.0,
            0,
            0,
            0,
            0,
            0,
        ),
    }])?;
    let native = read_floats(&delta_out, heads * width)?;
    let mut expected = vec![0.0f32; heads * width];
    let mut walking = reference_state.clone();
    for head in 0..heads {
        let span = width * width;
        let key_head = head % shape.key_heads;
        delta_net_step(
            &mut walking[head * span..(head + 1) * span],
            &tiled_query[key_head * width..(key_head + 1) * width],
            &tiled_key[key_head * width..(key_head + 1) * width],
            &value[head * width..(head + 1) * width],
            gate[head],
            beta[head],
            &mut expected[head * width..(head + 1) * width],
        )
        .map_err(io::Error::other)?;
    }
    compare(
        Program::DeltaRule,
        "delta_rule_tiled_keys",
        &native,
        &expected,
        5.0e-5,
    )?;

    // Every cache length a chunk reaches, because a scan whose wave count does not divide the
    // length is where an attention kernel goes wrong.
    let long = 128usize;
    let long_keys: Vec<f32> = (0..long * cache_row)
        .map(|index| pseudo_random(0xc1, index) * 0.4)
        .collect();
    let long_values: Vec<f32> = (0..long * cache_row)
        .map(|index| pseudo_random(0xc2, index))
        .collect();
    let mut lk = runner.allocate((long_keys.len() * 2) as u64)?;
    let mut lv = runner.allocate((long_values.len() * 2) as u64)?;
    write_halves(&mut lk, &long_keys)?;
    write_halves(&mut lv, &long_values)?;
    let long_keys = through_half(&long_keys);
    let long_values = through_half(&long_values);
    // **An identity row of the block table**: entry `i` names block `i`, which is the flat cache
    // this reader compares against. The scan places every read by one entry of it
    // (`TF-P02-068` step two), so `entry * 16 + (position & 15)` is the position itself here.
    let mut long_row = runner.allocate((long.div_ceil(16) * 4) as u64)?;
    {
        let entries: Vec<u8> = (0..long.div_ceil(16) as u32)
            .flat_map(u32::to_le_bytes)
            .collect();
        long_row.write(0, &entries)?;
    }
    let mut worst = 0.0f32;
    for positions in 1..=long {
        runner.submit(&[Dispatch {
            program: Program::AttentionWide,
            barrier: true,
            workgroups: shape.heads as u32,
            arguments: attention_arguments(
                attn_out.va(),
                q_dev.va(),
                lk.va(),
                lv.va(),
                positions,
                shape.heads,
                group,
                cache_row,
                1.0 / (shape.head_dim as f32).sqrt(),
                0,
                false,
                RowVa::flat(long_row.va()),
            ),
        }])?;
        let native = read_floats(&attn_out, shape.head_dim)?;
        let kv = 0;
        let mut key_run = Vec::new();
        let mut value_run = Vec::new();
        for step in 0..positions {
            let base = step * cache_row + kv * shape.head_dim;
            key_run.extend_from_slice(&long_keys[base..base + shape.head_dim]);
            value_run.extend_from_slice(&long_values[base..base + shape.head_dim]);
        }
        let mut expected = vec![0.0f32; shape.head_dim];
        attend(
            &queries[..shape.head_dim],
            &key_run,
            &value_run,
            positions,
            &mut expected,
        );
        worst = running_maximum_error(worst, &native, &expected, 5.0e-5)?;
    }
    for base_token in [125usize, 126, 127] {
        runner.submit(&[Dispatch {
            program: Program::AttentionWide,
            barrier: true,
            workgroups: shape.heads as u32,
            arguments: attention_arguments(
                attn_out.va(),
                q_dev.va(),
                lk.va(),
                lv.va(),
                8,
                shape.heads,
                group,
                cache_row,
                1.0 / (shape.head_dim as f32).sqrt(),
                0,
                false,
                RowVa::flat(long_row.va()),
            ),
        }])?;
        let _ = base_token;
    }
    println!("qwen38_ops attention_every_length max_error={worst:.9}");
    if !worst.le(&5.0e-5) {
        return Err(io::Error::other(
            "the attention disagrees at some cache length",
        ));
    }

    // The chunked shapes: the convolution, the grouped norm and the delta rule each walk a whole
    // chunk inside the program, which is a different path from the single-token one above.
    let steps = 256usize;
    let stream: Vec<f32> = (0..steps * channels)
        .map(|index| pseudo_random(0xd7, index))
        .collect();
    let mut stream_dev = runner.allocate((stream.len() * 4) as u64)?;
    let chunk_out = runner.allocate((stream.len() * 4) as u64)?;
    write_floats(&mut stream_dev, &stream)?;
    write_floats(&mut window, &carried)?;
    runner.submit(&[Dispatch {
        program: Program::ConvCausal,
        barrier: true,
        workgroups: (channels / shape.state) as u32,
        arguments: conv_arguments(
            chunk_out.va(),
            stream_dev.va(),
            window.va(),
            taps.va(),
            channels,
            shape.conv_kernel,
            steps,
            0.0,
            1.0,
            0,
            0,
        ),
    }])?;
    let native = read_floats(&chunk_out, steps * channels)?;
    let mut walking_window = carried.clone();
    let mut expected = vec![0.0f32; steps * channels];
    for step in 0..steps {
        let mut full = walking_window.clone();
        full.extend_from_slice(&stream[step * channels..(step + 1) * channels]);
        conv_step(
            &full,
            &weight,
            channels,
            shape.conv_kernel,
            &mut expected[step * channels..],
        );
        for value in expected[step * channels..(step + 1) * channels].iter_mut() {
            *value = silu(*value);
        }
        walking_window.copy_within(channels.., 0);
        walking_window[2 * channels..]
            .copy_from_slice(&stream[step * channels..(step + 1) * channels]);
    }
    compare(
        Program::ConvCausal,
        "conv_chunk",
        &native,
        &expected,
        3.0e-5,
    )?;

    // The grouped norm: heads contiguous within a token, tokens a channel span apart.
    let mut grouped = stream.clone();
    write_floats(&mut stream_dev, &stream)?;
    runner.submit(&[Dispatch {
        program: Program::L2Row,
        barrier: true,
        workgroups: (steps * shape.key_heads) as u32,
        arguments: norm_arguments(
            stream_dev.va(),
            stream_dev.va(),
            0,
            shape.state,
            shape.epsilon,
            1.0,
            shape.state,
            0,
            shape.key_heads,
            channels,
            0,
            0,
        ),
    }])?;
    let native = read_floats(&stream_dev, steps * channels)?;
    for step in 0..steps {
        for head in 0..shape.key_heads {
            let base = step * channels + head * shape.state;
            l2_norm(&mut grouped[base..base + shape.state], shape.epsilon);
        }
    }
    compare(
        Program::L2Row,
        "l2_grouped_chunk",
        &native,
        &grouped,
        2.0e-5,
    )?;

    // The delta rule over a chunk, with its own state carried across the tokens.
    let source: Vec<f32> = (0..steps * channels)
        .map(|index| pseudo_random(0xe8, index) * 0.2)
        .collect();
    let coefficients: Vec<f32> = (0..steps * heads)
        .map(|index| -0.1 - pseudo_random(0xf9, index).abs())
        .collect();
    let strengths: Vec<f32> = (0..steps * heads)
        .map(|index| sigmoid(pseudo_random(0x1a, index)))
        .collect();
    let mut src_dev = runner.allocate((source.len() * 4) as u64)?;
    let mut coef_dev = runner.allocate((coefficients.len() * 4) as u64)?;
    let mut str_dev = runner.allocate((strengths.len() * 4) as u64)?;
    let chunk_delta = runner.allocate((steps * heads * width * 4) as u64)?;
    write_floats(&mut src_dev, &source)?;
    write_floats(&mut coef_dev, &coefficients)?;
    write_floats(&mut str_dev, &strengths)?;
    write_floats(&mut state_buffer, &device_state)?;
    let key_span = shape.key_heads * shape.state;
    runner.submit(&[Dispatch {
        program: Program::DeltaRule,
        barrier: true,
        workgroups: heads as u32,
        arguments: delta_arguments(
            chunk_delta.va(),
            state_buffer.va(),
            src_dev.va(),
            width,
            src_dev.va() + (key_span * 4) as u64,
            src_dev.va() + (2 * key_span * 4) as u64,
            coef_dev.va(),
            str_dev.va(),
            shape.key_heads,
            steps,
            channels,
            heads * width,
            heads,
            0.0,
            0.0,
            0,
            0,
            0,
            0,
            0,
        ),
    }])?;
    let native = read_floats(&chunk_delta, steps * heads * width)?;
    let mut expected = vec![0.0f32; steps * heads * width];
    let mut walking = reference_state.clone();
    for step in 0..steps {
        for head in 0..heads {
            let span = width * width;
            let key_head = head % shape.key_heads;
            let base = step * channels;
            delta_net_step(
                &mut walking[head * span..(head + 1) * span],
                &source[base + key_head * width..base + (key_head + 1) * width],
                &source
                    [base + key_span + key_head * width..base + key_span + (key_head + 1) * width],
                &source
                    [base + 2 * key_span + head * width..base + 2 * key_span + (head + 1) * width],
                coefficients[step * heads + head],
                strengths[step * heads + head],
                &mut expected[(step * heads + head) * width..(step * heads + head + 1) * width],
            )
            .map_err(io::Error::other)?;
        }
    }
    compare(
        Program::DeltaRule,
        "delta_chunk",
        &native,
        &expected,
        1.0e-4,
    )?;

    // The same shape through the chunked form, which touches the state once for a group of
    // sixteen tokens instead of three times for each of them.
    write_floats(&mut state_buffer, &device_state)?;
    runner.submit(&[Dispatch {
        program: Program::DeltaChunked,
        barrier: true,
        // the chunked form cuts each head into four workgroups
        workgroups: (heads * DELTA_CHUNKED_SPLIT) as u32,
        arguments: delta_arguments(
            chunk_delta.va(),
            state_buffer.va(),
            src_dev.va(),
            width,
            src_dev.va() + (key_span * 4) as u64,
            src_dev.va() + (2 * key_span * 4) as u64,
            coef_dev.va(),
            str_dev.va(),
            shape.key_heads,
            steps,
            channels,
            heads * width,
            heads,
            0.0,
            0.0,
            0,
            0,
            0,
            0,
            0,
        ),
    }])?;
    let native = read_floats(&chunk_delta, steps * heads * width)?;
    compare(
        Program::DeltaChunked,
        "delta_chunked_form",
        &native,
        &expected,
        1.0e-3,
    )?;

    // **One token's bits and the chunk cut** (path-fork audit, 2026-11-03): the same 256 tokens through
    // the chunked form in one pass and in pieces (cuts at 1, 2, 15, 16, 17), and through the per-token
    // rule, compared bit for bit — every output row and the final state.
    {
        let out_len = steps * heads * width;
        let out_full = runner.allocate((out_len * 4) as u64)?;
        let out_cut = runner.allocate((out_len * 4) as u64)?;
        let out_rule = runner.allocate((out_len * 4) as u64)?;
        let run = |runner: &mut DispatchRunner,
                   state: &tenta_backend_amd::memory::MemoryBuffer,
                   program: Program,
                   from: usize,
                   count: usize,
                   out: &tenta_backend_amd::memory::MemoryBuffer|
         -> io::Result<()> {
            runner
                .submit(&[Dispatch {
                    program,
                    barrier: true,
                    workgroups: if program == Program::DeltaChunked {
                        (heads * DELTA_CHUNKED_SPLIT) as u32
                    } else {
                        heads as u32
                    },
                    arguments: delta_arguments(
                        out.va() + (from * heads * width * 4) as u64,
                        state.va(),
                        src_dev.va() + (from * channels * 4) as u64,
                        width,
                        src_dev.va() + (from * channels * 4 + key_span * 4) as u64,
                        src_dev.va() + (from * channels * 4 + 2 * key_span * 4) as u64,
                        coef_dev.va() + (from * heads * 4) as u64,
                        str_dev.va() + (from * heads * 4) as u64,
                        shape.key_heads,
                        count,
                        channels,
                        heads * width,
                        heads,
                        0.0,
                        0.0,
                        0,
                        0,
                        0,
                        0,
                        0,
                    ),
                }])
                .map(|_| ())
        };
        let differing = |a: &[f32], b: &[f32]| {
            a.iter()
                .zip(b)
                .filter(|(x, y)| x.to_bits() != y.to_bits())
                .count()
        };
        write_floats(&mut state_buffer, &device_state)?;
        run(
            &mut runner,
            &state_buffer,
            Program::DeltaChunked,
            0,
            steps,
            &out_full,
        )?;
        let full_rows = read_floats(&out_full, out_len)?;
        let full_state = read_floats(&state_buffer, device_state.len())?;
        write_floats(&mut state_buffer, &device_state)?;
        run(
            &mut runner,
            &state_buffer,
            Program::DeltaRule,
            0,
            steps,
            &out_rule,
        )?;
        let rule_rows = read_floats(&out_rule, out_len)?;
        let rule_state = read_floats(&state_buffer, device_state.len())?;
        println!(
            "qwen38_ops delta_fork rule_vs_chunked rows_differing={} of {} state_differing={} of {}",
            differing(&full_rows, &rule_rows),
            out_len,
            differing(&full_state, &rule_state),
            device_state.len()
        );
        for cuts in [
            vec![1usize, 255],
            vec![2, 254],
            vec![15, 241],
            vec![16, 240],
            vec![17, 239],
            vec![16; 16],
        ] {
            write_floats(&mut state_buffer, &device_state)?;
            let mut at = 0usize;
            for count in &cuts {
                run(
                    &mut runner,
                    &state_buffer,
                    Program::DeltaChunked,
                    at,
                    *count,
                    &out_cut,
                )?;
                at += count;
            }
            let rows = read_floats(&out_cut, out_len)?;
            let state_after = read_floats(&state_buffer, device_state.len())?;
            if cuts.iter().all(|count| count % 16 == 0)
                && (differing(&full_rows, &rows) != 0 || differing(&full_state, &state_after) != 0)
            {
                return Err(io::Error::other(format!(
                    "the chunked delta rule cut at multiples of sixteen ({:?}) is not bit for bit the one pass",
                    &cuts[..cuts.len().min(3)]
                )));
            }
            println!(
                "qwen38_ops delta_fork chunked_cut={:?} rows_differing={} of {} state_differing={} of {}",
                &cuts[..cuts.len().min(3)],
                differing(&full_rows, &rows),
                out_len,
                differing(&full_state, &state_after),
                device_state.len()
            );
        }
        // the partial last group: N tokens alone against the first N rows of the long pass
        for count in [1usize, 2, 15, 16, 17, 31, 33] {
            write_floats(&mut state_buffer, &device_state)?;
            run(
                &mut runner,
                &state_buffer,
                Program::DeltaChunked,
                0,
                count,
                &out_cut,
            )?;
            let rows = read_floats(&out_cut, count * heads * width)?;
            if differing(&full_rows[..count * heads * width], &rows) != 0 {
                return Err(io::Error::other(format!(
                    "{count} tokens through the chunked delta rule alone are not bit for bit the first {count} rows of the long pass"
                )));
            }
            println!(
                "qwen38_ops delta_fork chunked_alone_tokens={} rows_differing_from_long_pass={} of {}",
                count,
                differing(&full_rows[..count * heads * width], &rows),
                count * heads * width
            );
        }
        // the first token alone, per-token rule against the chunked form's first row
        write_floats(&mut state_buffer, &device_state)?;
        run(
            &mut runner,
            &state_buffer,
            Program::DeltaRule,
            0,
            1,
            &out_rule,
        )?;
        let one_rule = read_floats(&out_rule, heads * width)?;
        println!(
            "qwen38_ops delta_fork token0_rule_vs_chunked_row0 differing={} of {}",
            differing(&full_rows[..heads * width], &one_rule),
            heads * width
        );
    }

    // The same through the lossy mode's delta rule on the matrix unit (TF-P02-095 S17): halves
    // for every product's operands, so it is held to the exact walk at half precision's error, and
    // the state it leaves to the state the walk leaves.
    for tokens in [steps, 5] {
        write_floats(&mut state_buffer, &device_state)?;
        runner.submit(&[Dispatch {
            program: Program::DeltaWmma,
            barrier: true,
            workgroups: (heads * tenta_backend_amd::kernels::qwen::DELTA_WMMA_SLICES) as u32,
            arguments: delta_arguments(
                chunk_delta.va(),
                state_buffer.va(),
                src_dev.va(),
                width,
                src_dev.va() + (key_span * 4) as u64,
                src_dev.va() + (2 * key_span * 4) as u64,
                coef_dev.va(),
                str_dev.va(),
                shape.key_heads,
                tokens,
                channels,
                heads * width,
                heads,
                0.0,
                0.0,
                0,
                0,
                0,
                0,
                0,
            ),
        }])?;
        let native = read_floats(&chunk_delta, tokens * heads * width)?;
        let mut walking = reference_state.clone();
        let mut wanted = vec![0.0f32; tokens * heads * width];
        for step in 0..tokens {
            for head in 0..heads {
                let span = width * width;
                let key_head = head % shape.key_heads;
                let base = step * channels;
                delta_net_step(
                    &mut walking[head * span..(head + 1) * span],
                    &source[base + key_head * width..base + (key_head + 1) * width],
                    &source[base + key_span + key_head * width
                        ..base + key_span + (key_head + 1) * width],
                    &source[base + 2 * key_span + head * width
                        ..base + 2 * key_span + (head + 1) * width],
                    coefficients[step * heads + head],
                    strengths[step * heads + head],
                    &mut wanted[(step * heads + head) * width..(step * heads + head + 1) * width],
                )
                .map_err(io::Error::other)?;
            }
        }
        compare(
            Program::DeltaWmma,
            &format!("delta_wmma_{tokens}"),
            &native,
            &wanted,
            2.0e-2,
        )?;
        // the state, [head][value][key] on the card and [head][key][value] in the walk
        let state = read_floats(&state_buffer, heads * width * width)?;
        let mut transposed = vec![0.0f32; state.len()];
        for head in 0..heads {
            for key in 0..width {
                for value in 0..width {
                    transposed[(head * width + value) * width + key] =
                        walking[(head * width + key) * width + value];
                }
            }
        }
        compare(
            Program::DeltaWmma,
            &format!("delta_wmma_{tokens}_state"),
            &state,
            &transposed,
            2.0e-2,
        )?;
    }

    // A prompt shorter than a group, which is what a five-token prompt gives every layer of the
    // model: eleven of the sixteen tokens of the only group are past the end and must neither
    // advance the state nor reach the answer.
    {
        let short = 5usize;
        write_floats(&mut state_buffer, &device_state)?;
        runner.submit(&[Dispatch {
            program: Program::DeltaChunked,
            barrier: true,
            workgroups: (heads * DELTA_CHUNKED_SPLIT) as u32,
            arguments: delta_arguments(
                chunk_delta.va(),
                state_buffer.va(),
                src_dev.va(),
                width,
                src_dev.va() + (key_span * 4) as u64,
                src_dev.va() + (2 * key_span * 4) as u64,
                coef_dev.va(),
                str_dev.va(),
                shape.key_heads,
                short,
                channels,
                heads * width,
                heads,
                0.0,
                0.0,
                0,
                0,
                0,
                0,
                0,
            ),
        }])?;
        let native = read_floats(&chunk_delta, short * heads * width)?;
        let mut walking = reference_state.clone();
        let mut wanted = vec![0.0f32; short * heads * width];
        for step in 0..short {
            for head in 0..heads {
                let span = width * width;
                let key_head = head % shape.key_heads;
                let base = step * channels;
                delta_net_step(
                    &mut walking[head * span..(head + 1) * span],
                    &source[base + key_head * width..base + (key_head + 1) * width],
                    &source[base + key_span + key_head * width
                        ..base + key_span + (key_head + 1) * width],
                    &source[base + 2 * key_span + head * width
                        ..base + 2 * key_span + (head + 1) * width],
                    coefficients[step * heads + head],
                    strengths[step * heads + head],
                    &mut wanted[(step * heads + head) * width..(step * heads + head + 1) * width],
                )
                .map_err(io::Error::other)?;
            }
        }
        compare(
            Program::DeltaChunked,
            "delta_chunked_short",
            &native,
            &wanted,
            1.0e-3,
        )?;
    }

    // What one dispatch costs when it owns a barrier group, and what it costs when it does not.
    // This is the term the three-model fit leaves as the whole remaining gap on a continuation, so
    // it is measured directly here rather than inferred from a model's ablation.
    if std::env::var_os("TF_DISPATCH_COST").is_some() {
        let count = 2_000usize;
        for (name, independent, write_arguments, workgroups) in [
            ("ordered", false, true, 1u32),
            ("unordered", true, true, 1),
            ("ordered_no_argument_writes", false, false, 1),
            ("unordered_no_argument_writes", true, false, 1),
            ("unordered_64_workgroups", true, true, 64),
        ] {
            let plan: Vec<Dispatch> = (0..count)
                .map(|_| Dispatch {
                    program: Program::Elementwise,
                    barrier: !independent,
                    workgroups,
                    arguments: if write_arguments {
                        elementwise_flat(
                            out.va(),
                            ba.va(),
                            bb.va(),
                            bc.va(),
                            256,
                            ElementwiseOp::Add,
                        )
                    } else {
                        Vec::new()
                    },
                })
                .collect();
            runner.submit(&plan)?;
            let mut best = f64::INFINITY;
            for _ in 0..3 {
                let started = std::time::Instant::now();
                runner.submit(&plan)?;
                best = best.min(started.elapsed().as_secs_f64());
            }
            println!(
                "qwen38_ops dispatch_cost {name} dispatches={count} total_ms={:.3} each_us={:.3}",
                best * 1.0e3,
                best * 1.0e6 / count as f64
            );
        }
    }

    // How the chunked rule scales: with the heads the model has, and with more of them, which is
    // what says whether it is short of work or short of parallelism.
    if std::env::var_os("TF_DELTA_SCALING").is_some() {
        {
            let started = std::time::Instant::now();
            for _ in 0..8 {
                runner.submit(&[Dispatch {
                    program: Program::Elementwise,
                    barrier: true,
                    workgroups: 24,
                    arguments: elementwise_flat(
                        out.va(),
                        ba.va(),
                        bb.va(),
                        bc.va(),
                        24 * 256,
                        ElementwiseOp::Add,
                    ),
                }])?;
            }
            println!(
                "qwen38_ops delta_scaling baseline_submission_ms={:.3}",
                started.elapsed().as_secs_f64() * 1.0e3 / 8.0
            );
        }
        for groups in [1usize, 4, 16] {
            for wide in [heads] {
                let tokens = groups * 16;
                let started = std::time::Instant::now();
                let repeats = 8;
                for _ in 0..repeats {
                    runner.submit(&[Dispatch {
                        program: Program::DeltaChunked,
                        barrier: true,
                        workgroups: (wide * DELTA_CHUNKED_SPLIT) as u32,
                        arguments: delta_arguments(
                            chunk_delta.va(),
                            state_buffer.va(),
                            src_dev.va(),
                            width,
                            src_dev.va() + (key_span * 4) as u64,
                            src_dev.va() + (2 * key_span * 4) as u64,
                            coef_dev.va(),
                            str_dev.va(),
                            shape.key_heads,
                            tokens.min(steps),
                            channels,
                            heads * width,
                            heads,
                            0.0,
                            0.0,
                            0,
                            0,
                            0,
                            0,
                            0,
                        ),
                    }])?;
                }
                let each = started.elapsed().as_secs_f64() / repeats as f64;
                println!(
                    "qwen38_ops delta_scaling groups={groups} workgroups={wide} ms={:.3} per_group_us={:.1}",
                    each * 1.0e3,
                    each * 1.0e6 / groups as f64
                );
            }
        }
    }

    // What a single-token step is actually bound by: the weight stream, measured on the shape the
    // recurrence projection has, from device memory.
    if std::env::var_os("TF_GEMV_RATE").is_some() {
        let plane = runner.allocate_device(160 * 1024 * 1024)?;
        let plane_scales = runner.allocate_device(2 * 1024 * 1024)?;
        let activation = runner.allocate_device((256 * 20_480 * 2) as u64)?;
        let result = runner.allocate_device((256 * 20_480 * 4) as u64)?;
        // Row count and contraction are varied together: the same weight stream through a shape
        // that fills the board and one that leaves two fifths of it idle.
        // Each shape is measured against the same shape with a single contraction step, so what
        // is reported is the loop alone and not the launch and the prologue around it.
        for (label, op, rows, columns, tokens, tile, per_group) in [
            (
                "q8_gemv_20480x5120",
                Program::Q8GemvF16,
                20_480usize,
                5_120usize,
                16usize,
                16usize,
                32usize,
            ),
            (
                "q8_gemv_5120x20480",
                Program::Q8GemvF16,
                5_120,
                20_480,
                16,
                16,
                32,
            ),
            (
                "q4_gemv_20480x5120",
                Program::Q4GemvF16,
                20_480,
                5_120,
                16,
                16,
                32,
            ),
            (
                "q4_gemv_5120x20480",
                Program::Q4GemvF16,
                5_120,
                20_480,
                16,
                16,
                32,
            ),
            (
                "q8_tiled_20480x5120",
                Program::Q8GemmF16,
                20_480,
                5_120,
                128,
                128,
                128,
            ),
            (
                "q4_tiled_20480x5120",
                Program::Q4GemmF16,
                20_480,
                5_120,
                256,
                128,
                128,
            ),
        ] {
            let repeats = 32u32;
            let mut measured = [0.0f64; 2];
            for (slot, width) in [columns, 256].into_iter().enumerate() {
                let started = std::time::Instant::now();
                for _ in 0..repeats {
                    runner.submit(&[Dispatch {
                        program: op,
                        barrier: true,
                        workgroups: (rows / per_group * (tokens / tile)) as u32,
                        arguments: gemm_arguments(
                            result.va(),
                            plane.va(),
                            activation.va(),
                            rows,
                            width,
                            tokens / tile,
                            plane_scales.va(),
                            false,
                            5,
                        ),
                    }])?;
                }
                measured[slot] = started.elapsed().as_secs_f64() / f64::from(repeats);
            }
            let each = measured[0] - measured[1];
            let byte_per_weight = if label.contains("q4") { 0.5625 } else { 1.0625 };
            let weight_bytes = rows as f64 * (columns - 256) as f64 * byte_per_weight;
            println!(
                "qwen38_ops gemm_rate shape={label} workgroups={} ms={:.3} fixed_ms={:.3} weight_gbs={:.0}",
                rows / per_group * (tokens / tile),
                each * 1.0e3,
                measured[1] * 1.0e3,
                weight_bytes / each / 1.0e9,
            );
        }
    }

    // The single-token products, which nothing above covers and which a continuation runs on.
    {
        let rows = 512usize;
        let columns = 512usize;
        let weights: Vec<i8> = (0..rows * columns)
            .map(|index| (pseudo_random(0xc0de, index) * 40.0) as i8)
            .collect();
        let scales: Vec<f32> = (0..rows * columns / 32)
            .map(|index| 0.01 + pseudo_random(0xbeef, index).abs() * 0.01)
            .collect();
        // the resident interleave: eight scales, then the bytes they scale
        let steps = columns / 256;
        let mut byte_plane = vec![0u8; rows * steps * 272];
        for row in 0..rows {
            for block in 0..columns / 32 {
                let base = (row / 32) * steps * 32 * 272 + block / 8 * 32 * 272 + (row % 32) * 272;
                let bits = half_bits_of(scales[(row * columns + block * 32) / 32]);
                byte_plane[base + block % 8 * 2..base + block % 8 * 2 + 2]
                    .copy_from_slice(&bits.to_le_bytes());
                for element in 0..32 {
                    byte_plane[base + 16 + block % 8 * 32 + element] =
                        (weights[row * columns + block * 32 + element] as u8) ^ 0x80;
                }
            }
        }
        let token: Vec<f32> = (0..columns)
            .map(|index| pseudo_random(0xfeed, index))
            .collect();
        // The single-token products read the token itself, not a tile of sixteen copies: eight
        // values a thread, in the order a single mask over a packed-nibble word produces.
        let mut encoded = vec![0u8; columns * 2];
        for group in 0..columns / 8 {
            for (slot, element) in [0usize, 2, 1, 3, 4, 6, 5, 7].iter().enumerate() {
                let bits = half_bits_of(token[group * 8 + element]);
                encoded[(group * 8 + slot) * 2..(group * 8 + slot) * 2 + 2]
                    .copy_from_slice(&bits.to_le_bytes());
            }
        }
        let mut plane_dev = runner.allocate((byte_plane.len()) as u64)?;
        let mut act_dev = runner.allocate((encoded.len()) as u64)?;
        let out_dev = runner.allocate((rows * 4) as u64)?;
        plane_dev.write(0, &byte_plane)?;
        act_dev.write(0, &encoded)?;
        runner.submit(&[Dispatch {
            program: Program::Q8GemvF16,
            barrier: true,
            workgroups: (rows / 32) as u32,
            arguments: gemm_arguments(
                out_dev.va(),
                plane_dev.va(),
                act_dev.va(),
                rows,
                columns,
                1,
                0,
                false,
                5,
            ),
        }])?;
        let native = read_floats(&out_dev, rows)?;
        let mut expected = vec![0.0f32; rows];
        for (row, slot) in expected.iter_mut().enumerate() {
            let mut sum = 0.0f32;
            for column in 0..columns {
                let weight = f32::from(weights[row * columns + column])
                    * half_value_of(half_bits_of(scales[(row * columns + column) / 32]));
                sum += weight * half_value_of(half_bits_of(token[column]));
            }
            *slot = sum;
        }
        compare(
            Program::Q8GemvF16,
            "gemm_q8_single",
            &native,
            &expected,
            5.0e-2,
        )?;
    }

    // The Q4_K product a continuation runs on, against the exact block decoder.
    {
        let rows = 256usize;
        let columns = 512usize;
        let steps = columns / 256;
        let mut plane = vec![0u8; rows * steps * 144];
        for row in 0..rows {
            for step in 0..steps {
                let base = (row / 32) * steps * 32 * 144 + step * 32 * 144 + (row % 32) * 144;
                let seed = row * steps + step;
                plane[base..base + 2].copy_from_slice(
                    &half_bits_of(0.01 + pseudo_random(0x4b1d, seed).abs() * 0.02).to_le_bytes(),
                );
                plane[base + 2..base + 4].copy_from_slice(
                    &half_bits_of(0.005 + pseudo_random(0x9e11, seed).abs() * 0.01).to_le_bytes(),
                );
                for index in 0..12 {
                    plane[base + 4 + index] =
                        (pseudo_random(0x51de, seed * 16 + index).abs() * 255.0) as u8;
                }
                for index in 0..128 {
                    plane[base + 16 + index] =
                        (pseudo_random(0xa7c3, seed * 256 + index).abs() * 255.0) as u8;
                }
            }
        }
        let token: Vec<f32> = (0..columns)
            .map(|index| pseudo_random(0x2b1e, index))
            .collect();
        let mut encoded = vec![0u8; columns * 2];
        for group in 0..columns / 8 {
            for (slot, element) in [0usize, 2, 1, 3, 4, 6, 5, 7].iter().enumerate() {
                let bits = half_bits_of(token[group * 8 + element]);
                encoded[(group * 8 + slot) * 2..(group * 8 + slot) * 2 + 2]
                    .copy_from_slice(&bits.to_le_bytes());
            }
        }
        let mut plane_dev = runner.allocate(plane.len() as u64)?;
        let mut act_dev = runner.allocate(encoded.len() as u64)?;
        let out_dev = runner.allocate((rows * 4) as u64)?;
        plane_dev.write(0, &plane)?;
        act_dev.write(0, &encoded)?;
        runner.submit(&[Dispatch {
            program: Program::Q4GemvF16,
            barrier: true,
            workgroups: (rows / 32) as u32,
            arguments: gemm_arguments(
                out_dev.va(),
                plane_dev.va(),
                act_dev.va(),
                rows,
                columns,
                1,
                0,
                false,
                5,
            ),
        }])?;
        let native = read_floats(&out_dev, rows)?;
        let k_blocks = rows
            .checked_mul(steps)
            .and_then(|value| value.checked_mul(3))
            .ok_or_else(|| io::Error::other("K reference operation count overflow"))?;
        let mut k_budget =
            k_reference_budget(u64::try_from(k_blocks).map_err(io::Error::other)?, 144)?;
        let mut expected = vec![0.0f32; rows];
        for (row, slot) in expected.iter_mut().enumerate() {
            let mut sum = 0.0f32;
            for step in 0..steps {
                let base = (row / 32) * steps * 32 * 144 + step * 32 * 144 + (row % 32) * 144;
                let mut decoded_bits = [0_u32; 256];
                tenta_quant::decode_block(
                    &registry,
                    &q4_storage,
                    tenta_quant::BlockInput {
                        bytes: &plane[base..base + 144],
                        offset: 0,
                        order: tenta_quant::ScalarByteOrder::Little,
                    },
                    &mut decoded_bits,
                    &mut k_budget,
                )
                .map_err(|error| io::Error::other(format!("{error:?}")))?;
                let decoded = decoded_bits.map(f32::from_bits);
                for (index, weight) in decoded.iter().enumerate() {
                    sum += weight * half_value_of(half_bits_of(token[step * 256 + index]));
                }
            }
            *slot = sum;
        }
        compare(Program::Q4GemvF16, "gemv_q4", &native, &expected, 5.0e-2)?;

        // **The same product over two activation columns, against the same reference.**
        //
        // One pass over the weights, two tokens answered. It is checked here rather than only where
        // it is measured, because this file is what says an operation this runner can dispatch has
        // ever been compared with anything — and a shape that is timed but not compared is exactly
        // how a sixteen-token tile of the tiled product reached a measurement while answering
        // wrongly from its fourth token.
        let second: Vec<f32> = (0..columns)
            .map(|index| pseudo_random(0x7c4d, index))
            .collect();
        let mut pair = vec![0u8; columns * 2 * 2];
        for (column, values) in [&token, &second].iter().enumerate() {
            for group in 0..columns / 8 {
                for (slot, element) in [0usize, 2, 1, 3, 4, 6, 5, 7].iter().enumerate() {
                    let bits = half_bits_of(values[group * 8 + element]);
                    let at = column * columns * 2 + (group * 8 + slot) * 2;
                    pair[at..at + 2].copy_from_slice(&bits.to_le_bytes());
                }
            }
        }
        let mut pair_dev = runner.allocate(pair.len() as u64)?;
        let pair_out = runner.allocate((rows * 2 * 4) as u64)?;
        pair_dev.write(0, &pair)?;
        let mut arguments = gemm_arguments(
            pair_out.va(),
            plane_dev.va(),
            pair_dev.va(),
            rows,
            columns,
            1,
            0,
            false,
            5,
        );
        // This shape's own two strides: one activation row and one output row, both in bytes.
        arguments.push((32, (columns * 2) as u64));
        arguments.push((36, (rows * 4) as u64));
        runner.submit(&[Dispatch {
            program: Program::Q4GemvF16C2,
            barrier: true,
            workgroups: (rows / 32) as u32,
            arguments,
        }])?;
        let native = read_floats(&pair_out, rows * 2)?;
        let mut expected = vec![0.0f32; rows * 2];
        for (column, values) in [&token, &second].iter().enumerate() {
            for row in 0..rows {
                let mut sum = 0.0f32;
                for step in 0..steps {
                    let base = (row / 32) * steps * 32 * 144 + step * 32 * 144 + (row % 32) * 144;
                    let mut decoded_bits = [0_u32; 256];
                    tenta_quant::decode_block(
                        &registry,
                        &q4_storage,
                        tenta_quant::BlockInput {
                            bytes: &plane[base..base + 144],
                            offset: 0,
                            order: tenta_quant::ScalarByteOrder::Little,
                        },
                        &mut decoded_bits,
                        &mut k_budget,
                    )
                    .map_err(|error| io::Error::other(format!("{error:?}")))?;
                    let decoded = decoded_bits.map(f32::from_bits);
                    for (index, weight) in decoded.iter().enumerate() {
                        sum += weight * half_value_of(half_bits_of(values[step * 256 + index]));
                    }
                }
                expected[column * rows + row] = sum;
            }
        }
        compare(
            Program::Q4GemvF16C2,
            "gemv_q4_c2",
            &native,
            &expected,
            5.0e-2,
        )?;
    }

    // The tiled Q4_K product, in both layouts a caller may declare: row-major, which is what the
    // other model on this backend stores, and grouped, which is what this one stores. A program
    // that reads the grouping from its arguments has to answer the same in both.
    {
        let rows = GEMM_Q4_ROWS_PER_GROUP;
        let columns = 512usize;
        let tokens_count = GEMM_Q4_TOKENS_PER_TILE * 2;
        let steps = columns / 256;
        let mut source = vec![0u8; rows * steps * 144];
        for (index, byte) in source.iter_mut().enumerate() {
            *byte = (pseudo_random(0x33ff, index).abs() * 255.0) as u8;
        }
        for row in 0..rows {
            for step in 0..steps {
                let base = (row * steps + step) * 144;
                source[base..base + 2].copy_from_slice(
                    &half_bits_of(0.01 + pseudo_random(0x4b1d, row * steps + step).abs() * 0.02)
                        .to_le_bytes(),
                );
                source[base + 2..base + 4].copy_from_slice(
                    &half_bits_of(0.005 + pseudo_random(0x9e11, row * steps + step).abs() * 0.01)
                        .to_le_bytes(),
                );
            }
        }
        let tokens: Vec<Vec<f32>> = (0..tokens_count)
            .map(|token| {
                (0..columns)
                    .map(|index| pseudo_random(0x7a1e + token as u64, index))
                    .collect()
            })
            .collect();
        let encoded = reference_half_activation_tile(&tokens, columns)?;
        let mut act_dev = runner.allocate(encoded.len() as u64)?;
        act_dev.write(0, &encoded)?;
        let k_blocks = rows
            .checked_mul(steps)
            .ok_or_else(|| io::Error::other("K reference operation count overflow"))?;
        let mut k_budget =
            k_reference_budget(u64::try_from(k_blocks).map_err(io::Error::other)?, 144)?;
        let mut expected = vec![0.0f32; tokens_count * rows];
        for row in 0..rows {
            for step in 0..steps {
                let base = (row * steps + step) * 144;
                let mut decoded_bits = [0_u32; 256];
                tenta_quant::decode_block(
                    &registry,
                    &q4_storage,
                    tenta_quant::BlockInput {
                        bytes: &source[base..base + 144],
                        offset: 0,
                        order: tenta_quant::ScalarByteOrder::Little,
                    },
                    &mut decoded_bits,
                    &mut k_budget,
                )
                .map_err(|error| io::Error::other(format!("{error:?}")))?;
                let decoded = decoded_bits.map(f32::from_bits);
                for (token, values) in tokens.iter().enumerate() {
                    let mut sum = 0.0f32;
                    for (index, weight) in decoded.iter().enumerate() {
                        sum += weight * half_value_of(half_bits_of(values[step * 256 + index]));
                    }
                    expected[token * rows + row] += sum;
                }
            }
        }
        let mut answers: Vec<Vec<f32>> = Vec::new();
        for shift in [0usize, 5] {
            let group = 1usize << shift;
            let mut plane = vec![0u8; source.len()];
            for row in 0..rows {
                for step in 0..steps {
                    let from = (row * steps + step) * 144;
                    let to = (row / group) * steps * group * 144
                        + step * group * 144
                        + (row % group) * 144;
                    plane[to..to + 144].copy_from_slice(&source[from..from + 144]);
                }
            }
            let mut plane_dev = runner.allocate(plane.len() as u64)?;
            plane_dev.write(0, &plane)?;
            let out_dev = runner.allocate((tokens_count * rows * 4) as u64)?;
            runner.submit(&[Dispatch {
                program: Program::Q4GemmF16,
                barrier: true,
                workgroups: (rows / GEMM_Q4_ROWS_PER_GROUP
                    * (tokens_count / GEMM_Q4_TOKENS_PER_TILE)) as u32,
                arguments: gemm_arguments(
                    out_dev.va(),
                    plane_dev.va(),
                    act_dev.va(),
                    rows,
                    columns,
                    tokens_count / GEMM_Q4_TOKENS_PER_TILE,
                    0,
                    false,
                    shift as u32,
                ),
            }])?;
            let native = read_floats(&out_dev, tokens_count * rows)?;
            // The tolerance is the half-precision operand's, not the layout's: this product folds
            // the scales into the operand, so it stands about four parts in ten thousand from the
            // exact decoder whatever the layout. What must be exact is the two layouts against
            // each other, which is the thing under test.
            compare(
                Program::Q4GemmF16,
                &format!("gemm_q4_group{group}"),
                &native,
                &expected,
                3.0,
            )?;
            answers.push(native);
        }
        let (first, second) = (&answers[0], &answers[1]);
        let drift = first
            .iter()
            .zip(second)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        println!("qwen38_ops gemm_q4_layouts max_difference={drift:.9}");
        if drift != 0.0 {
            return Err(io::Error::other(
                "the row-major and grouped layouts answer differently",
            ));
        }
    }

    // The tiled `Q6_K` product a prompt runs on. It was the last variant with no case of its own,
    // and it is the one whose row group was an unbound pair until this card: dispatching it on a
    // wider group than its program covers answers a subset of the rows in silence, which is how the
    // frozen token once moved from `29` to `317`. Both layouts are compared against the exact
    // decoder and against each other.
    {
        let rows = GEMM_Q6_ROWS_PER_GROUP * 2;
        let columns = 512usize;
        let steps = columns / 256;
        let tokens_count = GEMM_Q6_TOKENS_PER_TILE;
        let mut source = vec![0u8; rows * steps * 210];
        for (index, byte) in source.iter_mut().enumerate() {
            *byte = (pseudo_random(0x60c1, index).abs() * 255.0) as u8;
        }
        // A `Q6_K` block ends in a half-precision super-scale, and random bytes there decode to
        // anything at all — one seed put the reference scale past three billion, where the
        // comparison says nothing about the kernel and everything about the fixture. It is planted
        // rather than drawn, the way the other block fixtures in this file plant theirs.
        for block in 0..rows * steps {
            let scale = half_bits_of(0.01 + pseudo_random(0x4b1d, block).abs() * 0.02);
            source[block * 210 + 208..block * 210 + 210].copy_from_slice(&scale.to_le_bytes());
        }
        let tokens: Vec<Vec<f32>> = (0..tokens_count)
            .map(|token| {
                (0..columns)
                    .map(|index| pseudo_random(0x51e6 + token as u64, index))
                    .collect()
            })
            .collect();
        let encoded = reference_half_activation_tile(&tokens, columns)?;
        let mut act_dev = runner.allocate(encoded.len() as u64)?;
        act_dev.write(0, &encoded)?;
        let k_blocks = rows
            .checked_mul(steps)
            .ok_or_else(|| io::Error::other("K reference operation count overflow"))?;
        let mut k_budget =
            k_reference_budget(u64::try_from(k_blocks).map_err(io::Error::other)?, 210)?;
        let mut expected = vec![0.0f32; tokens_count * rows];
        for row in 0..rows {
            for step in 0..steps {
                let base = (row * steps + step) * 210;
                let mut decoded_bits = [0_u32; 256];
                tenta_quant::decode_block(
                    &registry,
                    &q6_storage,
                    tenta_quant::BlockInput {
                        bytes: &source[base..base + 210],
                        offset: 0,
                        order: tenta_quant::ScalarByteOrder::Little,
                    },
                    &mut decoded_bits,
                    &mut k_budget,
                )
                .map_err(|error| io::Error::other(format!("{error:?}")))?;
                let decoded = decoded_bits.map(f32::from_bits);
                for (token, values) in tokens.iter().enumerate() {
                    let mut sum = 0.0f32;
                    for (index, weight) in decoded.iter().enumerate() {
                        sum += weight * narrowed(values[step * 256 + index]);
                    }
                    expected[token * rows + row] += sum;
                }
            }
        }
        let mut answers: Vec<Vec<f32>> = Vec::new();
        for shift in [0usize, INTERLEAVE_SHIFT as usize] {
            let group = 1usize << shift;
            let mut plane = vec![0u8; source.len()];
            for row in 0..rows {
                for step in 0..steps {
                    let from = (row * steps + step) * 210;
                    let to = (row / group) * steps * group * 210
                        + step * group * 210
                        + (row % group) * 210;
                    plane[to..to + 210].copy_from_slice(&source[from..from + 210]);
                }
            }
            let mut plane_dev = runner.allocate(plane.len() as u64)?;
            plane_dev.write(0, &plane)?;
            let out_dev = runner.allocate((tokens_count * rows * 4) as u64)?;
            runner.submit(&[Dispatch {
                program: Program::Q6GemmF16,
                barrier: true,
                workgroups: (rows / GEMM_Q6_ROWS_PER_GROUP
                    * (tokens_count / GEMM_Q6_TOKENS_PER_TILE)) as u32,
                arguments: gemm_arguments(
                    out_dev.va(),
                    plane_dev.va(),
                    act_dev.va(),
                    rows,
                    columns,
                    tokens_count / GEMM_Q6_TOKENS_PER_TILE,
                    0,
                    false,
                    shift as u32,
                ),
            }])?;
            let native = read_floats(&out_dev, tokens_count * rows)?;
            // The half-precision operand's tolerance, as for every other product here: the exact
            // decoder keeps full precision where the device narrows the activation.
            compare(
                Program::Q6GemmF16,
                &format!("gemm_q6_tiled_group{group}"),
                &native,
                &expected,
                3.0,
            )?;
            answers.push(native);
        }
        let drift = answers[0]
            .iter()
            .zip(&answers[1])
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        println!("qwen38_ops gemm_q6_tiled_layouts max_difference={drift:.9}");
        if drift != 0.0 {
            return Err(io::Error::other(
                "the row-major and grouped Q6_K layouts answer differently",
            ));
        }
    }

    // The Q6_K product a continuation runs on, which nothing above covers and which only a
    // continuation dispatches: a prompt goes through the tiled form of the same weights.
    {
        let rows = 256usize;
        let columns = 512usize;
        let steps = columns / 256;
        let group = 1usize << INTERLEAVE_SHIFT;
        let mut source = vec![0u8; rows * steps * 210];
        for (index, byte) in source.iter_mut().enumerate() {
            *byte = (pseudo_random(0x6c0d, index).abs() * 255.0) as u8;
        }
        for row in 0..rows {
            for step in 0..steps {
                let base = (row * steps + step) * 210;
                source[base + 208..base + 210].copy_from_slice(
                    &half_bits_of(0.01 + pseudo_random(0x51a1, row * steps + step).abs() * 0.02)
                        .to_le_bytes(),
                );
            }
        }
        let token: Vec<f32> = (0..columns)
            .map(|index| pseudo_random(0x9e3a, index))
            .collect();
        let mut encoded = vec![0u8; columns * 2];
        for slot in 0..columns / 8 {
            for (position, element) in [0usize, 2, 1, 3, 4, 6, 5, 7].iter().enumerate() {
                let bits = half_bits_of(token[slot * 8 + element]);
                encoded[(slot * 8 + position) * 2..(slot * 8 + position) * 2 + 2]
                    .copy_from_slice(&bits.to_le_bytes());
            }
        }
        let mut plane = vec![0u8; source.len()];
        for row in 0..rows {
            for step in 0..steps {
                let from = (row * steps + step) * 210;
                let to =
                    (row / group) * steps * group * 210 + step * group * 210 + (row % group) * 210;
                plane[to..to + 210].copy_from_slice(&source[from..from + 210]);
            }
        }
        let mut plane_dev = runner.allocate(plane.len() as u64)?;
        let mut act_dev = runner.allocate(encoded.len() as u64)?;
        let out_dev = runner.allocate((rows * 4) as u64)?;
        plane_dev.write(0, &plane)?;
        act_dev.write(0, &encoded)?;
        runner.submit(&[Dispatch {
            program: Program::Q6GemmF16T1,
            barrier: true,
            workgroups: (rows / 32) as u32,
            arguments: gemm_arguments(
                out_dev.va(),
                plane_dev.va(),
                act_dev.va(),
                rows,
                columns,
                1,
                0,
                false,
                INTERLEAVE_SHIFT,
            ),
        }])?;
        let native = read_floats(&out_dev, rows)?;
        let k_blocks = rows
            .checked_mul(steps)
            .ok_or_else(|| io::Error::other("K reference operation count overflow"))?;
        let mut k_budget =
            k_reference_budget(u64::try_from(k_blocks).map_err(io::Error::other)?, 210)?;
        let mut expected = vec![0.0f32; rows];
        for (row, slot) in expected.iter_mut().enumerate() {
            let mut sum = 0.0f32;
            for step in 0..steps {
                let base = (row * steps + step) * 210;
                let mut decoded_bits = [0_u32; 256];
                tenta_quant::decode_block(
                    &registry,
                    &q6_storage,
                    tenta_quant::BlockInput {
                        bytes: &source[base..base + 210],
                        offset: 0,
                        order: tenta_quant::ScalarByteOrder::Little,
                    },
                    &mut decoded_bits,
                    &mut k_budget,
                )
                .map_err(|error| io::Error::other(format!("{error:?}")))?;
                let decoded = decoded_bits.map(f32::from_bits);
                for (index, weight) in decoded.iter().enumerate() {
                    sum += weight * half_value_of(half_bits_of(token[step * 256 + index]));
                }
            }
            *slot = sum;
        }
        // the tolerance is the half-precision operand's, as for the tiled form above
        compare(
            Program::Q6GemmF16T1,
            "gemm_q6_single",
            &native,
            &expected,
            3.0,
        )?;
    }

    // The only program in this tree that writes the key and value cache, and until now the only
    // hot-path program with no check of its own. It cannot be covered by the chunked-versus-
    // sequential matrix either: both paths write the cache through this one dispatch, so a defect
    // in it is identical on both sides and the comparison stays silent. What it must do is exactly
    // this: narrow one position's worth of single-precision projections into the half-precision
    // cache, at `layer + first * cache_row`, and touch nothing else.
    {
        let cache_row = shape.kv_heads * shape.head_dim;
        // The kernel derives the position stride by a shift of ten, so it is generated for a cache
        // row of exactly this width. A model whose shape disagreed would be written to the wrong
        // offsets without a word, which is why the runtime refuses that case before dispatching.
        caller_cache_row(shape.kv_heads, shape.head_dim).map_err(io::Error::other)?;
        let count = 2usize;
        let first = 3usize;
        let elements = count * cache_row;
        // **The window is two blocks and the table sends the write to the second.** Since
        // `TF-P02-054` the append turns a position into an address through a block table and
        // through nothing else, so the honest differential is one where the table is *not* the
        // identity: a kernel that ignored it would write to the first block, where the sentinel is,
        // and the out-of-window scan below would say so.
        use tenta_backend_amd::kernels::chunk::KV_BLOCK_POSITIONS as BLOCK_POSITIONS;
        let block_elements = BLOCK_POSITIONS * cache_row;
        let capacity = 2 * block_elements;
        let base = block_elements + first * cache_row;

        let keys_source: Vec<f32> = (0..elements)
            .map(|index| pseudo_random(0x5ca1, index))
            .collect();
        let values_source: Vec<f32> = (0..elements)
            .map(|index| pseudo_random(0x0dd5, index))
            .collect();
        // A sentinel no source value can produce, so anything the dispatch touches outside its own
        // window is visible rather than plausible.
        let sentinel = vec![-7.5f32; capacity];

        // Logical block zero is physical block one, and the entry above it is the slack the
        // readers take and never use.
        let mut block_table = runner.allocate(8)?;
        block_table.write(0, &[1u32.to_le_bytes(), 1u32.to_le_bytes()].concat())?;
        let mut keys = runner.allocate((capacity * 2) as u64)?;
        let mut values = runner.allocate((capacity * 2) as u64)?;
        let mut key_stage = runner.allocate((elements * 4) as u64)?;
        let mut value_stage = runner.allocate((elements * 4) as u64)?;
        write_halves(&mut keys, &sentinel)?;
        write_halves(&mut values, &sentinel)?;
        write_floats(&mut key_stage, &keys_source)?;
        write_floats(&mut value_stage, &values_source)?;

        runner.submit(&[Dispatch {
            program: Program::KvAppendBatched,
            barrier: true,
            workgroups: (elements / 256) as u32,
            arguments: kv_append_arguments(
                keys.va(),
                values.va(),
                key_stage.va(),
                value_stage.va(),
                first,
                0,
                // A flat table for a reader with no engine behind it: entry `i` names block `i`.
                RowVa::flat(block_table.va()),
            ),
        }])?;

        // The write itself is a conversion and a copy, so the reference is exact rather than
        // tolerant: any difference at all is the kernel, not the representation.
        let native_keys = read_halves(&keys, base, elements)?;
        let native_values = read_halves(&values, base, elements)?;
        compare(
            Program::KvAppendBatched,
            "kv_append_keys",
            &native_keys,
            &through_half(&keys_source),
            0.0,
        )?;
        compare(
            Program::KvAppendBatched,
            "kv_append_values",
            &native_values,
            &through_half(&values_source),
            0.0,
        )?;

        // Everything outside the window must still be the sentinel. A cache writer that runs past
        // its own region is the defect this project has already paid for once, and it showed up as
        // a page fault rather than as a wrong number.
        let mut strayed = 0usize;
        for index in 0..capacity {
            if index >= base && index < base + elements {
                continue;
            }
            let key = read_halves(&keys, index, 1)?[0];
            let value = read_halves(&values, index, 1)?[0];
            if key != -7.5 || value != -7.5 {
                strayed += 1;
            }
        }
        println!("qwen38_ops kv_append_out_of_window_writes={strayed}");
        if strayed != 0 {
            return Err(io::Error::other(format!(
                "the batched cache append wrote {strayed} elements outside the window it was given"
            )));
        }
    }

    // The wide root-mean-square normalization: the same normalization the narrow program does,
    // with four whole passes over the row in flight at once, which is the shape a continuation
    // runs. Checked at the hidden width, which is one whole four-pass turn and a masked remainder,
    // so both halves of the program are reached.
    {
        let width = shape.hidden;
        let rows = 6usize;
        let values: Vec<f32> = (0..rows * width)
            .map(|index| pseudo_random(0x5a17, index))
            .collect();
        let weight: Vec<f32> = (0..width)
            .map(|index| 0.5 + pseudo_random(0x51d3, index) * 0.1)
            .collect();
        let mut input = runner.allocate((values.len() * 4) as u64)?;
        let mut weights = runner.allocate((weight.len() * 4) as u64)?;
        let output = runner.allocate((values.len() * 4) as u64)?;
        write_floats(&mut input, &values)?;
        write_floats(&mut weights, &weight)?;
        runner.submit(&[Dispatch {
            program: Program::RmsRowWide,
            barrier: true,
            workgroups: rows as u32,
            arguments: norm_arguments(
                output.va(),
                input.va(),
                weights.va(),
                width,
                shape.epsilon,
                1.0 / width as f32,
                0,
                0,
                0,
                0,
                0,
                0,
            ),
        }])?;
        let native = read_floats(&output, rows * width)?;
        let mut expected = values.clone();
        for row in 0..rows {
            rms_norm(
                &mut expected[row * width..(row + 1) * width],
                &weight,
                shape.epsilon,
            );
        }
        // The same reason the narrow form above stands at this figure: the device takes a square
        // root and a reciprocal, each correct to about one unit in the last place, where the
        // reference divides in full precision.
        compare(
            Program::RmsRowWide,
            "rms_row_wide",
            &native,
            &expected,
            2.0e-5,
        )?;
    }

    // The conversion of a prefill activation matrix into the lane-major half-precision tile both
    // matrix products read. The reference is the tile the host builds for those products, which is
    // the definition of the layout and knows nothing of how the program walks it.
    {
        let columns = 512usize;
        // One workgroup of this program covers one group of sixteen tokens, so two groups check
        // that the workgroup stride is the group's own and not the whole matrix.
        let tokens_count = 32usize;
        let rows: Vec<Vec<f32>> = (0..tokens_count)
            .map(|token| {
                (0..columns)
                    .map(|index| pseudo_random(0x8a1f + token as u64, index))
                    .collect()
            })
            .collect();
        let flat: Vec<f32> = rows.iter().flatten().copied().collect();
        let mut source = runner.allocate((flat.len() * 4) as u64)?;
        let tile = runner.allocate((flat.len() * 2) as u64)?;
        write_floats(&mut source, &flat)?;
        runner.submit(&[Dispatch {
            program: Program::PrefillHalf,
            barrier: true,
            workgroups: sliced_workgroups(columns, tokens_count),
            arguments: half_arguments(tile.va(), source.va(), columns),
        }])?;
        let native = read_halves(&tile, 0, flat.len())?;
        let expected = tile_values(&reference_half_activation_tile(
            &on_the_half_grid(&rows),
            columns,
        )?);
        // A narrowing and a permutation and nothing else: no arithmetic stands between the two
        // sides, so anything but exact agreement is the program.
        compare(Program::PrefillHalf, "half_tile", &native, &expected, 0.0)?;
    }

    // The gated activation written straight into that same tile, which is the pass that replaced a
    // single-precision vector and a conversion behind it.
    {
        let width = 512usize;
        let tokens_count = 32usize;
        let gate: Vec<f32> = (0..tokens_count * width)
            .map(|index| pseudo_random(0x9b20, index))
            .collect();
        let up: Vec<f32> = (0..tokens_count * width)
            .map(|index| pseudo_random(0xac31, index))
            .collect();
        let rows: Vec<Vec<f32>> = (0..tokens_count)
            .map(|token| {
                (0..width)
                    .map(|index| silu(gate[token * width + index]) * up[token * width + index])
                    .collect()
            })
            .collect();
        let mut gate_dev = runner.allocate((gate.len() * 4) as u64)?;
        let mut up_dev = runner.allocate((up.len() * 4) as u64)?;
        let tile = runner.allocate((gate.len() * 2) as u64)?;
        write_floats(&mut gate_dev, &gate)?;
        write_floats(&mut up_dev, &up)?;
        runner.submit(&[Dispatch {
            program: Program::SiluHalf,
            barrier: true,
            workgroups: sliced_workgroups(width, tokens_count),
            arguments: silu_half_arguments(tile.va(), gate_dev.va(), up_dev.va(), width),
        }])?;
        let native = read_halves(&tile, 0, gate.len())?;
        let expected = tile_values(&reference_half_activation_tile(
            &on_the_half_grid(&rows),
            width,
        )?);
        // The device forms the logistic from its own exponential and reciprocal, each within about
        // one single-precision unit in the last place, so the two sides agree to far better than a
        // half-precision step before either is narrowed — but a value that sits near a rounding
        // boundary can still land one half-precision step apart. These inputs keep the product
        // under four, where that step is `2^-9`.
        compare(
            Program::SiluHalf,
            "silu_half_tile",
            &native,
            &expected,
            2.0e-3,
        )?;
    }

    // The same two conversions for a single token, which is held once rather than once per column
    // of a tile. The hidden width is not a multiple of the workgroup's reach, so the tail is the
    // masked case rather than a rounded-up one.
    {
        let width = shape.hidden;
        let token: Vec<f32> = (0..width)
            .map(|index| pseudo_random(0xbd42, index))
            .collect();
        let mut source = runner.allocate((width * 4) as u64)?;
        let vector = runner.allocate((width * 2) as u64)?;
        write_floats(&mut source, &token)?;
        runner.submit(&[Dispatch {
            program: Program::HalfFlat,
            barrier: true,
            // eight values a thread over a workgroup of two hundred and fifty-six
            workgroups: width.div_ceil(2_048) as u32,
            arguments: half_arguments(vector.va(), source.va(), width),
        }])?;
        let native = read_halves(&vector, 0, width)?;
        let expected = flat_half_vector(&token);
        // A narrowing and a permutation, as for the tiled form: exact or wrong.
        compare(Program::HalfFlat, "half_flat", &native, &expected, 0.0)?;
    }

    {
        let width = shape.hidden;
        let gate: Vec<f32> = (0..width)
            .map(|index| pseudo_random(0xce53, index))
            .collect();
        let up: Vec<f32> = (0..width)
            .map(|index| pseudo_random(0xdf64, index))
            .collect();
        let activated: Vec<f32> = (0..width)
            .map(|index| silu(gate[index]) * up[index])
            .collect();
        let mut gate_dev = runner.allocate((width * 4) as u64)?;
        let mut up_dev = runner.allocate((width * 4) as u64)?;
        let vector = runner.allocate((width * 2) as u64)?;
        write_floats(&mut gate_dev, &gate)?;
        write_floats(&mut up_dev, &up)?;
        runner.submit(&[Dispatch {
            program: Program::SiluHalfFlat,
            barrier: true,
            workgroups: width.div_ceil(2_048) as u32,
            arguments: silu_half_arguments(vector.va(), gate_dev.va(), up_dev.va(), width),
        }])?;
        let native = read_halves(&vector, 0, width)?;
        let expected = flat_half_vector(&activated);
        // The tiled form's reason, unchanged: the logistic agrees to far better than a
        // half-precision step, and the narrowing that follows it can still differ by one. The
        // product stays under four, where that step is `2^-9`.
        compare(
            Program::SiluHalfFlat,
            "silu_half_flat",
            &native,
            &expected,
            2.0e-3,
        )?;
    }

    // The embedding gather: one workgroup expands one token's `Q4_K` row of the table straight into
    // the hidden state. The reference is the block decoder, which reaches the same numbers through
    // its own field extraction rather than the program's.
    {
        let hidden = shape.hidden;
        let superblocks = hidden / 256;
        let row_bytes = superblocks * 144;
        let vocabulary = 11usize;
        let mut table = vec![0u8; vocabulary * row_bytes];
        for (index, byte) in table.iter_mut().enumerate() {
            *byte = (pseudo_random(0xe3b0, index).abs() * 255.0) as u8;
        }
        for row in 0..vocabulary {
            for block in 0..superblocks {
                let base = row * row_bytes + block * 144;
                let seed = row * superblocks + block;
                table[base..base + 2].copy_from_slice(
                    &half_bits_of(0.01 + pseudo_random(0x4b1d, seed).abs() * 0.02).to_le_bytes(),
                );
                table[base + 2..base + 4].copy_from_slice(
                    &half_bits_of(0.005 + pseudo_random(0x9e11, seed).abs() * 0.01).to_le_bytes(),
                );
            }
        }
        // the first row of the table, the last, that same last one again, and one in the middle
        let ids = [0u32, 10, 10, 6];
        let mut table_dev = runner.allocate(table.len() as u64)?;
        let mut ids_dev = runner.allocate((ids.len() * 4) as u64)?;
        let hidden_dev = runner.allocate((ids.len() * hidden * 4) as u64)?;
        table_dev.write(0, &table)?;
        let mut id_bytes = Vec::with_capacity(ids.len() * 4);
        for id in ids {
            id_bytes.extend_from_slice(&id.to_le_bytes());
        }
        ids_dev.write(0, &id_bytes)?;
        runner.submit(&[Dispatch {
            program: Program::EmbedGather,
            barrier: true,
            workgroups: ids.len() as u32,
            arguments: embed_arguments(
                hidden_dev.va(),
                table_dev.va(),
                ids_dev.va(),
                hidden,
                row_bytes,
            ),
        }])?;
        let native = read_floats(&hidden_dev, ids.len() * hidden)?;
        let k_blocks = ids
            .len()
            .checked_mul(superblocks)
            .ok_or_else(|| io::Error::other("K reference operation count overflow"))?;
        let mut k_budget =
            k_reference_budget(u64::try_from(k_blocks).map_err(io::Error::other)?, 144)?;
        let mut expected = vec![0.0f32; ids.len() * hidden];
        for (token, id) in ids.iter().enumerate() {
            for block in 0..superblocks {
                let base = *id as usize * row_bytes + block * 144;
                let mut decoded_bits = [0_u32; 256];
                tenta_quant::decode_block(
                    &registry,
                    &q4_storage,
                    tenta_quant::BlockInput {
                        bytes: &table[base..base + 144],
                        offset: 0,
                        order: tenta_quant::ScalarByteOrder::Little,
                    },
                    &mut decoded_bits,
                    &mut k_budget,
                )
                .map_err(|error| io::Error::other(format!("{error:?}")))?;
                let decoded = decoded_bits.map(f32::from_bits);
                expected[token * hidden + block * 256..token * hidden + (block + 1) * 256]
                    .copy_from_slice(&decoded);
            }
        }
        // The device folds the scaled quant and the minimum into one fused multiply-add where the
        // decoder rounds the product and the difference separately. Both scales come from the same
        // half-precision fields and convert exactly, so what is left is two single-precision units
        // in the last place at the largest value these blocks can hold — `0.03 * 63 * 15`, just
        // under thirty-two, where that pair of units is `4e-6`.
        compare(
            Program::EmbedGather,
            "embed_gather",
            &native,
            &expected,
            1.0e-5,
        )?;
    }

    // The greedy selection, over a row of whole eight-pass turns and a remainder that only the
    // masked tail reaches.
    {
        let count = 16_521usize;
        let mut logits: Vec<f32> = (0..count)
            .map(|index| pseudo_random(0xf105, index))
            .collect();
        // A value no draw can reach: `pseudo_random` is bounded by two.
        logits[9_001] = 5.0;
        let mut logits_dev = runner.allocate((count * 4) as u64)?;
        let chosen = runner.allocate(4)?;
        write_floats(&mut logits_dev, &logits)?;
        runner.submit(&[Dispatch {
            program: Program::F32Argmax,
            barrier: true,
            workgroups: 1,
            arguments: argmax_arguments(chosen.va(), logits_dev.va(), count),
        }])?;
        // An index is right or it is wrong, so the tolerance is zero and the number compared is the
        // index rather than the value that won.
        compare(
            Program::F32Argmax,
            "argmax",
            &[chosen.read_u32_volatile(0)? as f32],
            &[greatest(&logits) as f32],
            0.0,
        )?;

        // The same row with the largest value standing three times: once inside the first turn,
        // once inside the second, and once in the masked remainder past the last whole turn. The
        // rule is the lowest index among equals, so the first of the three has to win over both the
        // fold across the waves and the fold across the workgroup.
        logits[4_242] = 7.0;
        logits[13_007] = 7.0;
        logits[16_500] = 7.0;
        write_floats(&mut logits_dev, &logits)?;
        runner.submit(&[Dispatch {
            program: Program::F32Argmax,
            barrier: true,
            workgroups: 1,
            arguments: argmax_arguments(chosen.va(), logits_dev.va(), count),
        }])?;
        compare(
            Program::F32Argmax,
            "argmax_ties",
            &[chosen.read_u32_volatile(0)? as f32],
            &[greatest(&logits) as f32],
            0.0,
        )?;
    }

    // The nucleus sampler, against the exact reference the kernel was written from.
    //
    // **What is compared is the token and the size of the nucleus**, both of which are right or
    // wrong, so the tolerance is zero. The reference is evaluated under `Arithmetic::DeviceSingle`
    // — the arithmetic the card has — because holding a hardware `exp2` to a double-precision
    // exponential would be holding it to an answer it cannot compute; how far apart those two are
    // is measured separately, by `examples/sampling-on-the-card`, over the rows built to make them
    // differ.
    {
        let count = 16_521usize;
        let mut logits: Vec<f32> = (0..count)
            .map(|index| pseudo_random(0xd12e, index))
            .collect();
        // A row with a nucleus a bounded walk can close, and a tie inside it, so the count the
        // kernel reports is a count of tokens and not of distinct values.
        logits[9_001] = 12.0;
        logits[12_345] = 11.0;
        logits[4_242] = 11.0;
        let mut logits_dev = runner.allocate_device((count * 4) as u64)?;
        write_floats(&mut logits_dev, &logits)?;
        let scaled = runner.allocate_device((sampling_scaled_elements(count) * 4) as u64)?;
        let state = runner.allocate_device(SAMPLING_STATE_BYTES as u64)?;
        let mut answer = runner.allocate(SAMPLING_ANSWER_BYTES)?;
        let walk = 8_u32;
        for (temperature, mass, seed, position) in
            [(0.7_f32, 0.9_f64, 7_u64, 0_u64), (1.0, 0.5, 0xa11ce, 11)]
        {
            answer.write(0, &[0xff_u8; SAMPLING_ANSWER_BYTES as usize])?;
            let plan = sampling_plan(
                logits_dev.va(),
                scaled.va(),
                state.va(),
                answer.va(),
                count,
                walk,
                temperature,
                mass,
                seed,
                position,
            )
            .map_err(io::Error::other)?;
            runner.submit(&plan)?;
            let mut raw = [0_u8; SAMPLING_ANSWER_BYTES as usize];
            answer.read(0, &mut raw)?;
            let word =
                |at: usize| u32::from_le_bytes([raw[at], raw[at + 1], raw[at + 2], raw[at + 3]]);
            if word(8) != SAMPLING_STATUS_DRAWN {
                return Err(io::Error::other(format!(
                    "the nucleus sampler answered a status of {} on a row whose nucleus a walk of \
                     {walk} closes",
                    word(8)
                )));
            }
            let wanted = draw_on_the_device_shape(
                &logits,
                DeviceSamplingRequest {
                    temperature,
                    mass,
                    point: tenta_rng::unit_from_bits(tenta_rng::counter_draw(seed, 0, position)),
                    groups: walk,
                },
                Arithmetic::DeviceSingle,
            );
            let DeviceSamplingAnswer::Drawn { token, candidates } = wanted else {
                return Err(io::Error::other(format!(
                    "the reference refused a row the card answered: {wanted:?}"
                )));
            };
            compare(
                Program::NucleusSampling,
                "nucleus_sampling",
                &[word(0) as f32, word(4) as f32],
                &[token as f32, candidates as f32],
                0.0,
            )?;
        }
    }

    // The single-token `Q4_K` product on the matrix unit, which is the tiled program at a tile of
    // one token. Its answer is held against the exact block decoder, as the tiled and the
    // matrix-vector forms above are.
    {
        let rows = 256usize;
        let columns = 512usize;
        let steps = columns / 256;
        let group = 1usize << INTERLEAVE_SHIFT;
        let mut source = vec![0u8; rows * steps * 144];
        for (index, byte) in source.iter_mut().enumerate() {
            *byte = (pseudo_random(0x24af, index).abs() * 255.0) as u8;
        }
        for row in 0..rows {
            for step in 0..steps {
                let base = (row * steps + step) * 144;
                let seed = row * steps + step;
                source[base..base + 2].copy_from_slice(
                    &half_bits_of(0.001 + pseudo_random(0x4b1d, seed).abs() * 0.002).to_le_bytes(),
                );
                source[base + 2..base + 4].copy_from_slice(
                    &half_bits_of(0.0005 + pseudo_random(0x9e11, seed).abs() * 0.001).to_le_bytes(),
                );
            }
        }
        let token: Vec<f32> = (0..columns)
            .map(|index| pseudo_random(0x35b0, index))
            .collect();
        let encoded = flat_half_vector(&token);
        let mut activation = vec![0u8; columns * 2];
        for (index, value) in encoded.iter().enumerate() {
            activation[index * 2..index * 2 + 2]
                .copy_from_slice(&half_bits_of(*value).to_le_bytes());
        }
        let mut plane = vec![0u8; source.len()];
        for row in 0..rows {
            for step in 0..steps {
                let from = (row * steps + step) * 144;
                let to =
                    (row / group) * steps * group * 144 + step * group * 144 + (row % group) * 144;
                plane[to..to + 144].copy_from_slice(&source[from..from + 144]);
            }
        }
        let mut plane_dev = runner.allocate(plane.len() as u64)?;
        let mut act_dev = runner.allocate(activation.len() as u64)?;
        let out_dev = runner.allocate((rows * 4) as u64)?;
        plane_dev.write(0, &plane)?;
        act_dev.write(0, &activation)?;
        runner.submit(&[Dispatch {
            program: Program::Q4GemmF16T1,
            barrier: true,
            // thirty-two output rows to a workgroup, which is the program's own row tile
            workgroups: (rows / 32) as u32,
            arguments: gemm_arguments(
                out_dev.va(),
                plane_dev.va(),
                act_dev.va(),
                rows,
                columns,
                1,
                0,
                false,
                INTERLEAVE_SHIFT,
            ),
        }])?;
        let native = read_floats(&out_dev, rows)?;
        let k_blocks = rows
            .checked_mul(steps)
            .ok_or_else(|| io::Error::other("K reference operation count overflow"))?;
        let mut k_budget =
            k_reference_budget(u64::try_from(k_blocks).map_err(io::Error::other)?, 144)?;
        let mut expected = vec![0.0f32; rows];
        for (row, slot) in expected.iter_mut().enumerate() {
            let mut sum = 0.0f32;
            for step in 0..steps {
                let base = (row * steps + step) * 144;
                let mut decoded_bits = [0_u32; 256];
                tenta_quant::decode_block(
                    &registry,
                    &q4_storage,
                    tenta_quant::BlockInput {
                        bytes: &source[base..base + 144],
                        offset: 0,
                        order: tenta_quant::ScalarByteOrder::Little,
                    },
                    &mut decoded_bits,
                    &mut k_budget,
                )
                .map_err(|error| io::Error::other(format!("{error:?}")))?;
                let decoded = decoded_bits.map(f32::from_bits);
                for (index, weight) in decoded.iter().enumerate() {
                    sum += weight * narrowed(token[step * 256 + index]);
                }
            }
            *slot = sum;
        }
        // The tolerance is the half-precision operand's, as for the tiled and the `Q6_K` forms
        // above, and this is the figure they stand at. A half-precision unit in the last place is
        // `4.9e-4` of the operand; these blocks keep that operand under three — `0.003 * 63 * 15`
        // — and the activation under two, so each of the five hundred and twelve terms carries
        // about `3e-3`, and they would have to lean the same way in their hundreds to reach this.
        compare(
            Program::Q4GemmF16T1,
            "gemm_q4_single_matrix",
            &native,
            &expected,
            3.0,
        )?;
    }

    // The single-token `Q8_0` product on the matrix unit, on the resident layout that carries a
    // step as eight scales followed by the bytes they scale.
    {
        let rows = 512usize;
        let columns = 512usize;
        let weights: Vec<i8> = (0..rows * columns)
            .map(|index| (pseudo_random(0x46c1, index) * 40.0) as i8)
            .collect();
        let scales: Vec<f32> = (0..rows * columns / 32)
            .map(|index| 0.01 + pseudo_random(0x57d2, index).abs() * 0.01)
            .collect();
        // the resident interleave: eight scales, then the bytes they scale
        let steps = columns / 256;
        let group = 1usize << INTERLEAVE_SHIFT;
        let mut plane = vec![0u8; rows * steps * 272];
        for row in 0..rows {
            for block in 0..columns / 32 {
                let base = (row / group) * steps * group * 272
                    + block / 8 * group * 272
                    + (row % group) * 272;
                let bits = half_bits_of(scales[(row * columns + block * 32) / 32]);
                plane[base + block % 8 * 2..base + block % 8 * 2 + 2]
                    .copy_from_slice(&bits.to_le_bytes());
                for element in 0..32 {
                    plane[base + 16 + block % 8 * 32 + element] =
                        (weights[row * columns + block * 32 + element] as u8) ^ 0x80;
                }
            }
        }
        let token: Vec<f32> = (0..columns)
            .map(|index| pseudo_random(0x68e3, index))
            .collect();
        let encoded = flat_half_vector(&token);
        let mut activation = vec![0u8; columns * 2];
        for (index, value) in encoded.iter().enumerate() {
            activation[index * 2..index * 2 + 2]
                .copy_from_slice(&half_bits_of(*value).to_le_bytes());
        }
        let mut plane_dev = runner.allocate(plane.len() as u64)?;
        let mut act_dev = runner.allocate(activation.len() as u64)?;
        let out_dev = runner.allocate((rows * 4) as u64)?;
        plane_dev.write(0, &plane)?;
        act_dev.write(0, &activation)?;
        runner.submit(&[Dispatch {
            program: Program::Q8GemmF16T1,
            barrier: true,
            workgroups: (rows / 32) as u32,
            arguments: gemm_arguments(
                out_dev.va(),
                plane_dev.va(),
                act_dev.va(),
                rows,
                columns,
                1,
                0,
                false,
                INTERLEAVE_SHIFT,
            ),
        }])?;
        let native = read_floats(&out_dev, rows)?;
        let mut expected = vec![0.0f32; rows];
        for (row, slot) in expected.iter_mut().enumerate() {
            let mut sum = 0.0f32;
            for column in 0..columns {
                let weight = f32::from(weights[row * columns + column])
                    * half_value_of(half_bits_of(scales[(row * columns + column) / 32]));
                sum += weight * narrowed(token[column]);
            }
            *slot = sum;
        }
        // The half-precision operand again, and here it can be bounded outright: the quant is a
        // whole number under a hundred and twenty-eight and the scale is already half-precision, so
        // the only rounding is the one product, at most `2^-11` of an operand these blocks keep
        // under `2.4`. Five hundred and twelve of those, against an activation under two, is `1.2`
        // even if every one of them leans the same way.
        compare(
            Program::Q8GemmF16T1,
            "gemm_q8_single_matrix",
            &native,
            &expected,
            1.2,
        )?;
    }

    // **The tiled `Q8_0` product, which a default run of this example did not check at all.**
    //
    // `Program::Q8GemmF16` serves every multi-token `Q8_0` projection of the serving path
    // (`tools/tenta/src/qwen.rs`, `(Kind::Q8, false) => Program::Q8GemmF16`), and its only appearance
    // here was inside the `TF_GEMV_RATE` throughput block: thirty-two dispatches against a clock
    // and not one comparison. The run still printed a verdict, and the two lines that looked like
    // its coverage — `gemm_q8_single` and `gemm_q8_single_matrix` — are the matrix-vector product
    // and the single-token program, two different code objects.
    //
    // The reference here is `tenta_reference::q8_0_row_dot` over the stored `Q8_0` layout rather
    // than a loop written in this file against the backend's own conversion, so the two sides do
    // not share the code under test the way every other product comparison here still does.
    // **Three shapes, one fixture.** `TF-P02-059` gave `Q8_0` a sixteen- and a thirty-two-token
    // tile beside the hundred-and-twenty-eight it already had, and a new product whose first proof
    // of correctness is a frozen token is a product nobody has checked. Each shape is compared
    // against the same exact CPU reference, over the same weights and the same activations, to the
    // same tolerance — which is declared here and not chosen after the run.
    {
        let storage = &q8_storage;
        let mut q8_shape = |program: Program,
                            tokens_count: usize|
         -> io::Result<(Vec<f32>, Vec<f32>)> {
            let rows = GEMM_Q8_ROWS_PER_GROUP * 2;
            let columns = 512usize;
            let steps = columns / 256;
            let group = 1usize << INTERLEAVE_SHIFT;
            let weights: Vec<i8> = (0..rows * columns)
                .map(|index| (pseudo_random(0x2f41, index) * 40.0) as i8)
                .collect();
            let scales: Vec<f32> = (0..rows * columns / 32)
                .map(|index| 0.01 + pseudo_random(0x1c73, index).abs() * 0.01)
                .collect();
            // the resident interleave: eight scales, then the bytes they scale
            let mut plane = vec![0u8; rows * steps * 272];
            for row in 0..rows {
                for block in 0..columns / 32 {
                    let base = (row / group) * steps * group * 272
                        + block / 8 * group * 272
                        + (row % group) * 272;
                    let bits = half_bits_of(scales[(row * columns + block * 32) / 32]);
                    plane[base + block % 8 * 2..base + block % 8 * 2 + 2]
                        .copy_from_slice(&bits.to_le_bytes());
                    for element in 0..32 {
                        plane[base + 16 + block % 8 * 32 + element] =
                            (weights[row * columns + block * 32 + element] as u8) ^ 0x80;
                    }
                }
            }
            let tokens: Vec<Vec<f32>> = (0..tokens_count)
                .map(|token| {
                    (0..columns)
                        .map(|index| pseudo_random(0x7a05 + token as u64, index))
                        .collect()
                })
                .collect();
            let encoded = reference_half_activation_tile(&tokens, columns)?;
            let mut plane_dev = runner.allocate(plane.len() as u64)?;
            let mut act_dev = runner.allocate(encoded.len() as u64)?;
            let out_dev = runner.allocate((tokens_count * rows * 4) as u64)?;
            plane_dev.write(0, &plane)?;
            act_dev.write(0, &encoded)?;
            runner.submit(&[Dispatch {
                program,
                barrier: true,
                workgroups: (rows
                    / if program == Program::Q8GemmF16 {
                        GEMM_Q8_WIDE_ROWS_PER_GROUP
                    } else {
                        GEMM_Q8_ROWS_PER_GROUP
                    }) as u32,
                arguments: gemm_arguments(
                    out_dev.va(),
                    plane_dev.va(),
                    act_dev.va(),
                    rows,
                    columns,
                    1,
                    0,
                    false,
                    INTERLEAVE_SHIFT,
                ),
            }])?;
            let native = read_floats(&out_dev, tokens_count * rows)?;
            // The activation the device reads is half precision, so the reference is fed the same
            // values; everything else about the reference is independent of the crate under test.
            let narrowed_tokens: Vec<Vec<f32>> = tokens
                .iter()
                .map(|values| values.iter().copied().map(narrowed).collect())
                .collect();
            let blocks = u64::try_from(tokens_count)
                .map_err(io::Error::other)?
                .checked_mul(rows as u64)
                .and_then(|count| count.checked_mul((columns / 32) as u64))
                .ok_or_else(|| io::Error::other("Q8 shape work overflow"))?;
            let mut budget = tenta_quant::BlockDecodeBudget::new(tenta_quant::BlockDecodeLimits {
                blocks,
                input_bytes: blocks
                    .checked_mul(34)
                    .ok_or_else(|| io::Error::other("Q8 input work overflow"))?,
                output_elements: blocks
                    .checked_mul(32)
                    .ok_or_else(|| io::Error::other("Q8 output work overflow"))?,
            });
            let mut expected = vec![0.0f32; tokens_count * rows];
            for row in 0..rows {
                let mut stored = Vec::with_capacity(columns / 32 * 34);
                for block in 0..columns / 32 {
                    let bits = half_bits_of(scales[(row * columns + block * 32) / 32]);
                    stored.extend_from_slice(&bits.to_le_bytes());
                    for element in 0..32 {
                        stored.push(weights[row * columns + block * 32 + element] as u8);
                    }
                }
                for (token, values) in narrowed_tokens.iter().enumerate() {
                    expected[token * rows + row] = tenta_reference::q8_0_row_dot(
                        &registry,
                        storage,
                        &mut budget,
                        &stored,
                        values,
                    )
                    .map_err(|error| io::Error::other(format!("{error:?}")))?;
                }
            }
            Ok((native, expected))
        };
        // The same bound for all three, and the one the single-token form is held to: a
        // half-precision unit in the last place is `2^-11` of an operand these blocks keep under
        // `2.4`, the activation is under two, and there are five hundred and twelve terms, so `1.2`
        // stands even if every one of them leans the same way. Declared here, before the run.
        let (native, expected) = q8_shape(Program::Q8GemmF16, GEMM_Q8_TOKENS_PER_TILE)?;
        compare(Program::Q8GemmF16, "gemm_q8_tiled", &native, &expected, 1.2)?;
        let (native, expected) = q8_shape(Program::Q8GemmF16T16, GEMM_MICRO_TOKENS_PER_TILE)?;
        compare(
            Program::Q8GemmF16T16,
            "gemm_q8_t16",
            &native,
            &expected,
            1.2,
        )?;
        let (native, expected) = q8_shape(Program::Q8GemmF16T32, GEMM_NARROW_TOKENS_PER_TILE)?;
        compare(
            Program::Q8GemmF16T32,
            "gemm_q8_t32",
            &native,
            &expected,
            1.2,
        )?;
    }

    // **The verdict is earned rather than printed.** It used to be an unconditional line at the end
    // of the run, so an operation the example dispatched without comparing — or did not dispatch at
    // all — was reported as matching. The run now fails here, naming what nothing checked.
    let unchecked = unchecked_operations();
    if !unchecked.is_empty() {
        return Err(io::Error::other(format!(
            "no comparison against the reference ran for {unchecked:?}, so this run does not \
             certify them"
        )));
    }
    println!(
        "qwen38_ops verdict=every_operation_matches operations={} comparisons={}",
        Program::ALL.len() - COMPARED_ELSEWHERE.len(),
        COMPARISONS.load(std::sync::atomic::Ordering::Relaxed)
    );
    Ok(())
}

fn k_reference_budget(blocks: u64, block_bytes: u64) -> io::Result<tenta_quant::BlockDecodeBudget> {
    Ok(tenta_quant::BlockDecodeBudget::new(
        tenta_quant::BlockDecodeLimits {
            blocks,
            input_bytes: blocks
                .checked_mul(block_bytes)
                .ok_or_else(|| io::Error::other("K reference byte count overflow"))?,
            output_elements: blocks
                .checked_mul(256)
                .ok_or_else(|| io::Error::other("K reference output count overflow"))?,
        },
    ))
}

#[cfg(test)]
mod tests {
    use super::{finite_maximum_error, running_maximum_error};

    #[test]
    fn finite_comparison_returns_the_hand_calculated_maximum() {
        assert_eq!(
            finite_maximum_error(&[1.25, -1.5], &[1.0, -2.0], 0.5).unwrap(),
            0.5
        );
    }

    #[test]
    fn finite_comparison_rejects_non_finite_values_on_either_side() {
        for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(finite_maximum_error(&[value], &[0.0], 1.0).is_err());
            assert!(finite_maximum_error(&[0.0], &[value], 1.0).is_err());
        }
    }

    #[test]
    fn finite_comparison_rejects_non_finite_errors_tolerances_and_shapes() {
        assert!(finite_maximum_error(&[f32::MAX], &[-f32::MAX], f32::MAX).is_err());
        assert!(finite_maximum_error(&[0.0], &[0.0], f32::NAN).is_err());
        assert!(finite_maximum_error(&[0.0], &[0.0], f32::INFINITY).is_err());
        assert!(finite_maximum_error(&[0.0], &[0.0], -1.0).is_err());
        assert!(finite_maximum_error(&[0.0], &[], 0.0).is_err());
        assert!(finite_maximum_error(&[], &[], 0.0).is_err());
    }

    #[test]
    fn a_running_maximum_refuses_a_nan_that_f32_max_would_drop() {
        assert!(f32::max(0.25, f32::NAN) == 0.25);
        assert!(running_maximum_error(0.25, &[f32::NAN], &[0.0], 5.0e-5).is_err());
        assert!(running_maximum_error(0.25, &[0.0], &[f32::NAN], 5.0e-5).is_err());
        assert!(running_maximum_error(0.25, &[f32::INFINITY], &[0.0], 5.0e-5).is_err());
        assert_eq!(
            running_maximum_error(0.25, &[1.0], &[0.5], 5.0e-5).unwrap(),
            0.5
        );
        assert_eq!(
            running_maximum_error(0.25, &[1.0], &[0.875], 5.0e-5).unwrap(),
            0.25
        );
    }
}
