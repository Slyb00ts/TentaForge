// =============================================================================
// File: wide-narrow-differential.rs
// Description: The recurrent model's decode attention over a four-bit key cache and an eight-bit float value cache, on the card, held to its whole answer bit for bit where the softmax is exactly one and to a reference of its own arithmetic where it is not, with the half-precision variant beside it over the same inputs.
// Example: cargo run --release -p tenta-backend-amd --features amd --example wide-narrow-differential
// =============================================================================

//! **What is different about this reader and is in no other one on this card.**
//!
//! A head here is two hundred and fifty-six elements and the whole wave answers it — thirty-two
//! lanes of eight — so a lane holds one dword of nibbles and stands under exactly one block scale,
//! and the score's reduction is across the wave rather than across a group of it. The query is
//! quantized to eight bits once for the head, which makes the score an integer dot product; the
//! cache row width is the caller's rather than a constant, so the key row's length and the place
//! its scale plane begins are computed at run time.
//!
//! **The criteria, written before the run.**
//!
//! - `A` — over a cache whose every position carries the same key, every score of a row is the same
//!   number, so every softmax weight is `exp(0)` and the total is the position count. With values
//!   that are small integers — which `e4m3` holds exactly — the answer is the mean of the cache,
//!   and the mean is exact where the count is a power of two. **Bit for bit, zero tolerance.** This
//!   is the addressing in three units, the widening, the integer dot, the wave reduction, the
//!   eight-wave fold and the value conversion, with every lossy step neutralised.
//! - `B` — against a reference of the kernel's own arithmetic: the same query codes, the same
//!   integer product, the same two scales, differing only in that the reference takes its softmax
//!   in double precision in one pass. **`2e-5` relative** on a row, the criterion the dense decode
//!   reader is held to.
//! - `C` — reported, not asserted: the narrow reader and the half-precision one against the ideal
//!   attention over the numbers before any encoding, which is what the encoding costs the answer.
//! - `D` — the same answer at every slice count, to the same `2e-5`. Cutting a head into slices
//!   changes which workgroup folds what and nothing else.

use std::io;

use tenta_backend_amd::kernels::chunk::RowVa;
use tenta_backend_amd::kernels::program::{Dispatch, Program};
use tenta_backend_amd::kernels::qwen::{
    DispatchRunner, attention_arguments, attention_flash_wide_arguments, attention_sliced_arguments,
};
use tenta_state::encoding::codec::{decode_int4_row, e4m3_from_f32, e4m3_to_f32, encode_int4_row};

/// The shape this model runs: a head of two hundred and fifty-six elements, twenty-four query heads
/// over four key heads.
const HEAD: usize = 256;
const QUERY_HEADS: usize = 24;
const KV_HEADS: usize = 4;
const GROUP: usize = QUERY_HEADS / KV_HEADS;
const CACHE_ROW: usize = KV_HEADS * HEAD;
/// Elements one lane of the reader answers, which is a quarter of a block.
const LANE_ELEMENTS: usize = 8;
/// Lanes one wave holds, which is the head divided by what a lane answers.
const LANES: usize = HEAD / LANE_ELEMENTS;
/// Elements one block holds under one scale.
const BLOCK: usize = 32;
/// `B`'s criterion, declared here rather than read off the run.
const RELATIVE_CRITERION: f32 = 2e-5;
/// Tokens the prompt chunk holds, which is also how deep its causal history reaches.
const TOKENS: usize = 64;
/// Elements one token of the query occupies.
const QUERY_STRIDE: usize = QUERY_HEADS * HEAD;
/// The shift the prompt kernel applies to every weight before narrowing it, as a factor.
const WEIGHT_SHIFT: f64 = 256.0;
/// How much further from the truth than its own arithmetic the prompt reader may be.
const ARITHMETIC_FACTOR: f32 = 1.25;

fn stir(state: &mut u32) -> f32 {
    *state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
    let unit = (*state >> 8) as f32 / 16_777_216.0;
    (unit - 0.5) * 2.0
}

fn half_bits(value: f32) -> u16 {
    tenta_backend_amd::kernels::gemm::half_bits(value)
}

fn half_value(bits: u16) -> f32 {
    tenta_backend_amd::kernels::gemm::half_value(bits)
}

fn codes(values: &[f32]) -> Vec<u8> {
    values.iter().copied().map(e4m3_from_f32).collect()
}

fn through_fp8(values: &[f32]) -> Vec<f32> {
    values
        .iter()
        .map(|value| e4m3_to_f32(e4m3_from_f32(*value)).unwrap_or(f32::NAN))
        .collect()
}

fn through_half(values: &[f32]) -> Vec<f32> {
    values.iter().map(|v| half_value(half_bits(*v))).collect()
}

/// **The query as the kernel quantizes it**: one scale for the whole head, a correctly rounded
/// division and reciprocal, and `v_rndne_f32`.
fn quantize_head(values: &[f32]) -> (Vec<i8>, f32) {
    let peak = values
        .iter()
        .fold(0.0f32, |held, value| held.max(value.abs()));
    let scale = peak / 127.0f32;
    let inverse = if scale == 0.0 { 0.0 } else { 1.0f32 / scale };
    let codes = values
        .iter()
        .map(|value| (value * inverse).round_ties_even() as i32 as i8)
        .collect();
    (codes, scale)
}

/// A block's half-precision scale, read out of the row's scale plane.
fn block_scale(row: &[u8], block: usize) -> f32 {
    let at = CACHE_ROW / 2 + block * 2;
    half_value(u16::from_le_bytes([row[at], row[at + 1]]))
}

/// The nibble a packed row holds for one element, biased the way the kernel widens it.
fn biased_nibble(row: &[u8], element: usize) -> i32 {
    let byte = row[element / 2];
    let nibble = if element.is_multiple_of(2) {
        byte & 0x0f
    } else {
        byte >> 4
    };
    i32::from(nibble ^ 8)
}

/// **One position's score for one head, the way the kernel takes it.** Thirty-two lanes of eight
/// elements: an exact integer product with the bias of the unsigned widening removed, the block's
/// scale applied once a lane, and the lanes summed over the same shift-and-read tree the wave walks.
fn score_of(row: &[u8], head: usize, query: &[i8], query_scale: f32) -> f32 {
    let key_head = head / GROUP;
    let mut partials = [0.0f32; LANES];
    for (lane, partial) in partials.iter_mut().enumerate() {
        let mut sum = 0i32;
        let mut query_sum = 0i32;
        for step in 0..LANE_ELEMENTS {
            let element = lane * LANE_ELEMENTS + step;
            let code = i32::from(query[element]);
            query_sum += code;
            sum += code * biased_nibble(row, key_head * HEAD + element);
        }
        sum -= 8 * query_sum;
        let block = (key_head * HEAD + lane * LANE_ELEMENTS) / BLOCK;
        *partial = sum as f32 * block_scale(row, block);
    }
    // The wave's tree: sixteen lanes by shifts, then the two halves.
    let mut held = partials;
    let mut width = 1;
    while width < LANES {
        for lane in 0..LANES {
            if lane % (width * 2) == 0 {
                held[lane] += held[lane + width];
            }
        }
        width *= 2;
    }
    held[0] * (query_scale / (HEAD as f32).sqrt())
}

/// The whole attention for one head over the cache as it stands, in double precision.
fn reference_head(rows: &[Vec<u8>], values: &[Vec<f32>], head: usize, query: &[f32]) -> Vec<f32> {
    let key_head = head / GROUP;
    let (query_codes, query_scale) = quantize_head(query);
    let scores: Vec<f32> = rows
        .iter()
        .map(|row| score_of(row, head, &query_codes, query_scale))
        .collect();
    let highest = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut total = 0.0f64;
    let mut out = vec![0.0f64; HEAD];
    for (score, value) in scores.iter().zip(values) {
        let weight = f64::from(*score - highest).exp();
        total += weight;
        for (slot, held) in out.iter_mut().enumerate() {
            *held += weight * f64::from(value[key_head * HEAD + slot]);
        }
    }
    out.iter().map(|held| (held / total) as f32).collect()
}

/// The attention over numbers no encoding has touched, which is what the encoding is measured
/// against rather than held to.
fn ideal_head(keys: &[Vec<f32>], values: &[Vec<f32>], head: usize, query: &[f32]) -> Vec<f32> {
    let key_head = head / GROUP;
    let mut scores = Vec::with_capacity(keys.len());
    for key in keys {
        let mut sum = 0.0f64;
        for element in 0..HEAD {
            sum += f64::from(query[element]) * f64::from(key[key_head * HEAD + element]);
        }
        scores.push(sum / f64::from((HEAD as f32).sqrt()));
    }
    let highest = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut total = 0.0f64;
    let mut out = vec![0.0f64; HEAD];
    for (score, value) in scores.iter().zip(values) {
        let weight = (score - highest).exp();
        total += weight;
        for (slot, held) in out.iter_mut().enumerate() {
            *held += weight * f64::from(value[key_head * HEAD + slot]);
        }
    }
    out.iter().map(|held| (held / total) as f32).collect()
}

/// The largest relative disagreement between two answers, against the reference row's own scale.
fn worst_relative(device: &[f32], reference: &[f32]) -> io::Result<f32> {
    let expected_len = QUERY_HEADS * HEAD;
    if device.len() != expected_len || reference.len() != expected_len {
        return Err(io::Error::other(format!(
            "attention comparison needs {expected_len} values, got {} and {}",
            device.len(),
            reference.len()
        )));
    }
    if device
        .iter()
        .chain(reference)
        .any(|value| !value.is_finite())
    {
        return Err(io::Error::other(
            "attention comparison contains a non-finite value",
        ));
    }
    let mut worst = 0.0f32;
    for head in 0..QUERY_HEADS {
        let at = head * HEAD;
        let row = &reference[at..at + HEAD];
        let magnitude = row
            .iter()
            .fold(0.0f32, |held, value| held.max(value.abs()))
            .max(f32::MIN_POSITIVE);
        for (answered, wanted) in device[at..at + HEAD].iter().zip(row) {
            let error = (answered - wanted).abs();
            let relative = error / magnitude;
            if !error.is_finite() || !relative.is_finite() {
                return Err(io::Error::other(
                    "attention comparison produced a non-finite error metric",
                ));
            }
            worst = worst.max(relative);
        }
    }
    Ok(worst)
}

fn write_floats(
    buffer: &mut tenta_backend_amd::memory::MemoryBuffer,
    values: &[f32],
) -> io::Result<()> {
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for value in values {
        bytes.extend_from_slice(&value.to_bits().to_le_bytes());
    }
    buffer.write(0, &bytes)
}

fn read_floats(
    buffer: &tenta_backend_amd::memory::MemoryBuffer,
    count: usize,
) -> io::Result<Vec<f32>> {
    let mut bytes = vec![0u8; count * 4];
    buffer.read(0, &mut bytes)?;
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|word| f32::from_bits(u32::from_le_bytes([word[0], word[1], word[2], word[3]])))
        .collect())
}

fn main() -> io::Result<()> {
    let mut runner = DispatchRunner::open()?;
    let mut failures = 0usize;
    failures += run_exact_mean(&mut runner)?;
    failures += run_reference(&mut runner)?;
    failures += run_prompt_exact_mean(&mut runner)?;
    failures += run_prompt_reference(&mut runner)?;
    println!(
        "wide_narrow verdict={}",
        if failures == 0 {
            "the_card_reads_the_narrow_cache_as_the_reference_says"
        } else {
            "the_card_and_the_reference_disagree"
        }
    );
    if failures != 0 {
        return Err(io::Error::other(
            "the narrow wide-head attention missed a criterion",
        ));
    }
    Ok(())
}

/// `A` — the reader, bit for bit, where every weight is exactly one.
fn run_exact_mean(runner: &mut DispatchRunner) -> io::Result<usize> {
    // Thirty-two positions, a power of two, so the reciprocal of the total is exact; small integers
    // in the values, which `e4m3` holds exactly and whose sums are exact in single precision; one
    // key row for every position, so every score is the same number.
    let positions = 32usize;
    let mut state = 0x51ce_b0adu32;
    let query: Vec<f32> = (0..QUERY_HEADS * HEAD).map(|_| stir(&mut state)).collect();
    let key: Vec<f32> = (0..CACHE_ROW).map(|_| stir(&mut state)).collect();
    let row = encode_int4_row(&key).map_err(io::Error::other)?;
    let values: Vec<Vec<f32>> = (0..positions)
        .map(|_| {
            (0..CACHE_ROW)
                .map(|_| (stir(&mut state) * 8.0).round_ties_even())
                .collect()
        })
        .collect();

    let mut packed = Vec::with_capacity(positions * row.len());
    let mut coded = Vec::with_capacity(positions * CACHE_ROW);
    for value in &values {
        packed.extend_from_slice(&row);
        coded.extend_from_slice(&codes(value));
    }

    let mut q_dev = runner.allocate((query.len() * 4) as u64)?;
    let mut k_dev = runner.allocate(packed.len() as u64)?;
    let mut v_dev = runner.allocate(coded.len() as u64)?;
    let out = runner.allocate((query.len() * 4) as u64)?;
    write_floats(&mut q_dev, &query)?;
    k_dev.write(0, &packed)?;
    v_dev.write(0, &coded)?;
    // **An identity row of the block table**: entry `i` names block `i`, the flat cache this
    // reader compares against. The scan places every read by one entry of it, so `entry * 16 +
    // (position & 15)` is the position itself and the addresses are the ones it always reached
    // (`TF-P02-068` step two).
    let mut scan_row = runner.allocate((positions.div_ceil(16) * 4) as u64)?;
    {
        let entries: Vec<u8> = (0..positions.div_ceil(16) as u32)
            .flat_map(u32::to_le_bytes)
            .collect();
        scan_row.write(0, &entries)?;
    }
    runner.submit(&[Dispatch {
        program: Program::AttentionWideInt4KeysFp8Values,
        barrier: true,
        workgroups: QUERY_HEADS as u32,
        arguments: attention_arguments(
            out.va(),
            q_dev.va(),
            k_dev.va(),
            v_dev.va(),
            positions,
            QUERY_HEADS,
            GROUP,
            CACHE_ROW,
            1.0 / (HEAD as f32).sqrt(),
            0,
            false,
            RowVa::flat(scan_row.va()),
        ),
    }])?;
    let device = read_floats(&out, query.len())?;

    let mut wanted = vec![0.0f32; query.len()];
    for head in 0..QUERY_HEADS {
        let key_head = head / GROUP;
        for element in 0..HEAD {
            let mut sum = 0.0f32;
            for value in &values {
                sum += value[key_head * HEAD + element];
            }
            wanted[head * HEAD + element] = sum / positions as f32;
        }
    }
    let disagreements = device
        .iter()
        .zip(&wanted)
        .filter(|(left, right)| left.to_bits() != right.to_bits())
        .count();
    if let Some((slot, (answered, expected))) = device
        .iter()
        .zip(&wanted)
        .enumerate()
        .find(|(_, (left, right))| left.to_bits() != right.to_bits())
    {
        println!(
            "wide_narrow mean first_disagreement slot={slot} reference={expected} \
             device={answered}"
        );
    }
    println!(
        "wide_narrow mean positions={positions} slots={} disagreements={disagreements} \
         criterion=A_zero",
        device.len()
    );
    Ok(usize::from(disagreements != 0))
}

/// `B`, `C` and `D` — against a reference of the kernel's own arithmetic, beside the half-precision
/// variant, at every slice count.
fn run_reference(runner: &mut DispatchRunner) -> io::Result<usize> {
    let positions = 37usize;
    let mut state = 0x00c0_ffeeu32;
    let query: Vec<f32> = (0..QUERY_HEADS * HEAD)
        .map(|_| stir(&mut state) * 0.4)
        .collect();
    // A cache whose blocks land on different scales, so the run walks more than one exponent.
    let keys: Vec<Vec<f32>> = (0..positions)
        .map(|_| {
            (0..CACHE_ROW)
                .map(|index| stir(&mut state) * 0.4 * (1.0 + (index / BLOCK % 7) as f32))
                .collect()
        })
        .collect();
    let values: Vec<Vec<f32>> = (0..positions)
        .map(|_| (0..CACHE_ROW).map(|_| stir(&mut state)).collect())
        .collect();

    let mut packed_rows = Vec::with_capacity(positions);
    let mut packed = Vec::new();
    let mut coded = Vec::new();
    let mut wide_keys = Vec::new();
    let mut wide_values = Vec::new();
    for position in 0..positions {
        let row = encode_int4_row(&keys[position]).map_err(io::Error::other)?;
        packed.extend_from_slice(&row);
        packed_rows.push(row);
        coded.extend_from_slice(&codes(&values[position]));
        for half in keys[position].iter().map(|v| half_bits(*v)) {
            wide_keys.extend_from_slice(&half.to_le_bytes());
        }
        for half in values[position].iter().map(|v| half_bits(*v)) {
            wide_values.extend_from_slice(&half.to_le_bytes());
        }
    }

    let mut q_dev = runner.allocate((query.len() * 4) as u64)?;
    let mut k_dev = runner.allocate(packed.len() as u64)?;
    let mut v_dev = runner.allocate(coded.len() as u64)?;
    let mut kw_dev = runner.allocate(wide_keys.len() as u64)?;
    let mut vw_dev = runner.allocate(wide_values.len() as u64)?;
    let out = runner.allocate((query.len() * 4) as u64)?;
    write_floats(&mut q_dev, &query)?;
    k_dev.write(0, &packed)?;
    v_dev.write(0, &coded)?;
    kw_dev.write(0, &wide_keys)?;
    vw_dev.write(0, &wide_values)?;

    // **An identity row of the block table**: entry `i` names block `i`, the flat cache this
    // reader compares against. The scan places every read by one entry of it, so `entry * 16 +
    // (position & 15)` is the position itself and the addresses are the ones it always reached
    // (`TF-P02-068` step two).
    let mut scan_row = runner.allocate((positions.div_ceil(16) * 4) as u64)?;
    {
        let entries: Vec<u8> = (0..positions.div_ceil(16) as u32)
            .flat_map(u32::to_le_bytes)
            .collect();
        scan_row.write(0, &entries)?;
    }
    let dispatch = |program: Program, keys: u64, values: u64| Dispatch {
        program,
        barrier: true,
        workgroups: QUERY_HEADS as u32,
        arguments: attention_arguments(
            out.va(),
            q_dev.va(),
            keys,
            values,
            positions,
            QUERY_HEADS,
            GROUP,
            CACHE_ROW,
            1.0 / (HEAD as f32).sqrt(),
            0,
            false,
            RowVa::flat(scan_row.va()),
        ),
    };
    runner.submit(&[dispatch(
        Program::AttentionWideInt4KeysFp8Values,
        k_dev.va(),
        v_dev.va(),
    )])?;
    let device = read_floats(&out, query.len())?;
    runner.submit(&[dispatch(Program::AttentionWide, kw_dev.va(), vw_dev.va())])?;
    let device_wide = read_floats(&out, query.len())?;

    let narrow_values: Vec<Vec<f32>> = values.iter().map(|row| through_fp8(row)).collect();
    let held_values: Vec<Vec<f32>> = values.iter().map(|row| through_half(row)).collect();
    let half_keys: Vec<Vec<f32>> = keys.iter().map(|row| through_half(row)).collect();
    let mut decoded_keys = Vec::with_capacity(positions);
    for row in &packed_rows {
        decoded_keys.push(decode_int4_row(row, CACHE_ROW).map_err(io::Error::other)?);
    }

    let mut reference = vec![0.0f32; query.len()];
    let mut ideal = vec![0.0f32; query.len()];
    let mut ideal_narrow = vec![0.0f32; query.len()];
    let mut wide_reference = vec![0.0f32; query.len()];
    for head in 0..QUERY_HEADS {
        let at = head * HEAD;
        let head_query = &query[at..at + HEAD];
        reference[at..at + HEAD].copy_from_slice(&reference_head(
            &packed_rows,
            &narrow_values,
            head,
            head_query,
        ));
        ideal[at..at + HEAD].copy_from_slice(&ideal_head(&keys, &values, head, head_query));
        ideal_narrow[at..at + HEAD].copy_from_slice(&ideal_head(
            &decoded_keys,
            &narrow_values,
            head,
            head_query,
        ));
        wide_reference[at..at + HEAD].copy_from_slice(&ideal_head(
            &half_keys,
            &held_values,
            head,
            head_query,
        ));
    }

    let own = worst_relative(&device, &reference)?;
    println!(
        "wide_narrow reference positions={positions} worst_relative={own:e} \
         criterion=B_{RELATIVE_CRITERION:e} passed={}",
        own <= RELATIVE_CRITERION
    );
    println!(
        "wide_narrow cost narrow_vs_ideal={:e} half_vs_ideal={:e} encoding_alone={:e} \
         half_vs_its_own={:e} criterion=C_reported",
        worst_relative(&device, &ideal)?,
        worst_relative(&device_wide, &ideal)?,
        worst_relative(&ideal_narrow, &ideal)?,
        worst_relative(&device_wide, &wide_reference)?
    );

    // `D` — the same answer at every slice count the engine dispatches.
    let slice_rows = runner.allocate((8 * QUERY_HEADS * HEAD * 4) as u64)?;
    let slice_pairs = runner.allocate((8 * QUERY_HEADS * 2 * 4) as u64)?;
    let mut sliced_failures = 0usize;
    for slices in [2usize, 4, 8] {
        let mut counter = runner.allocate((QUERY_HEADS * 4) as u64)?;
        counter.write(0, &[0u8; QUERY_HEADS * 4])?;
        let per = positions.div_ceil(slices).next_multiple_of(8);
        runner.submit(&[Dispatch {
            program: Program::AttentionWideInt4KeysFp8Values,
            barrier: true,
            workgroups: (QUERY_HEADS * slices) as u32,
            arguments: attention_sliced_arguments(
                out.va(),
                q_dev.va(),
                k_dev.va(),
                v_dev.va(),
                positions,
                QUERY_HEADS,
                GROUP,
                CACHE_ROW,
                1.0 / (HEAD as f32).sqrt(),
                0,
                false,
                slice_rows.va(),
                slice_pairs.va(),
                counter.va(),
                slices,
                per,
                RowVa::flat(scan_row.va()),
            ),
        }])?;
        let answered = read_floats(&out, query.len())?;
        let gap = worst_relative(&answered, &reference)?;
        let passed = gap <= RELATIVE_CRITERION;
        sliced_failures += usize::from(!passed);
        println!(
            "wide_narrow slices={slices} worst_relative={gap:e} \
             criterion=D_{RELATIVE_CRITERION:e} passed={passed}"
        );
    }
    Ok(usize::from(own > RELATIVE_CRITERION) + sliced_failures)
}

/// **A packed row as the prompt reader's widening reads it**: the code times the block's scale,
/// rounded once to a half. A four-bit code carries at most four significant bits and a
/// half-precision scale eleven, so the product is exact in single precision and the only rounding is
/// the one into the operand.
fn widened(packed: &[u8]) -> Vec<f32> {
    (0..CACHE_ROW)
        .map(|element| {
            let code = biased_nibble(packed, element) - 8;
            let scale = block_scale(packed, element / BLOCK);
            half_value(half_bits(code as f32 * scale))
        })
        .collect()
}

/// A weight as the prompt reader's second operand holds it: shifted, narrowed, and read back.
fn weight_as_held(weight: f64, narrow: bool) -> f64 {
    if !narrow {
        return weight;
    }
    let shifted = (weight * WEIGHT_SHIFT) as f32;
    f64::from(e4m3_to_f32(e4m3_from_f32(shifted)).unwrap_or(0.0))
}

/// The whole causal attention for one chunk, in double precision, over the cache as it is held.
fn prompt_reference(
    query: &[f32],
    keys: &[Vec<f32>],
    values: &[Vec<f32>],
    tokens: usize,
    narrow: bool,
) -> Vec<f32> {
    let mut out = vec![0.0f32; tokens * QUERY_STRIDE];
    for token in 0..tokens {
        for head in 0..QUERY_HEADS {
            let key_head = head / GROUP;
            let at = token * QUERY_STRIDE + head * HEAD;
            let mut scores = Vec::with_capacity(token + 1);
            for key in keys.iter().take(token + 1) {
                let mut sum = 0.0f64;
                for element in 0..HEAD {
                    sum +=
                        f64::from(query[at + element]) * f64::from(key[key_head * HEAD + element]);
                }
                scores.push(sum / f64::from((HEAD as f32).sqrt()));
            }
            let highest = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let mut total = 0.0f64;
            let mut row = vec![0.0f64; HEAD];
            for (score, value) in scores.iter().zip(values) {
                let weight = (score - highest).exp();
                total += weight * if narrow { WEIGHT_SHIFT } else { 1.0 };
                let held = weight_as_held(weight, narrow);
                for (element, cell) in row.iter_mut().enumerate() {
                    *cell += held * f64::from(value[key_head * HEAD + element]);
                }
            }
            for (element, cell) in row.iter().enumerate() {
                out[at + element] = (cell / total) as f32;
            }
        }
    }
    out
}

/// The largest relative disagreement over a chunk, against each row's own scale.
fn prompt_worst(device: &[f32], wanted: &[f32], tokens: usize) -> io::Result<f32> {
    let expected_len = tokens
        .checked_mul(QUERY_STRIDE)
        .ok_or_else(|| io::Error::other("prompt comparison shape overflow"))?;
    if tokens == 0 || device.len() != expected_len || wanted.len() != expected_len {
        return Err(io::Error::other(format!(
            "prompt comparison needs {expected_len} values for {tokens} tokens, got {} and {}",
            device.len(),
            wanted.len()
        )));
    }
    if device.iter().chain(wanted).any(|value| !value.is_finite()) {
        return Err(io::Error::other(
            "prompt comparison contains a non-finite value",
        ));
    }
    let mut worst = 0.0f32;
    for token in 0..tokens {
        for head in 0..QUERY_HEADS {
            let at = token * QUERY_STRIDE + head * HEAD;
            let row = &wanted[at..at + HEAD];
            let magnitude = row
                .iter()
                .fold(0.0f32, |held, value| held.max(value.abs()))
                .max(f32::MIN_POSITIVE);
            for (answered, expected) in device[at..at + HEAD].iter().zip(row) {
                let error = (answered - expected).abs();
                let relative = error / magnitude;
                if !error.is_finite() || !relative.is_finite() {
                    return Err(io::Error::other(
                        "prompt comparison produced a non-finite error metric",
                    ));
                }
                worst = worst.max(relative);
            }
        }
    }
    Ok(worst)
}

fn allowed_relative(arithmetic: f32, factor: f32) -> io::Result<f32> {
    if !arithmetic.is_finite() || !factor.is_finite() || factor < 0.0 {
        return Err(io::Error::other(
            "prompt comparison has a non-finite or negative arithmetic allowance",
        ));
    }
    let allowed = arithmetic * factor;
    if !allowed.is_finite() {
        return Err(io::Error::other(
            "prompt comparison allowance is non-finite",
        ));
    }
    Ok(allowed)
}

/// `E` — the prompt reader, bit for bit, where every weight is exactly one.
fn run_prompt_exact_mean(runner: &mut DispatchRunner) -> io::Result<usize> {
    let mut state = 0x51ce_f00du32;
    let query: Vec<f32> = (0..TOKENS * QUERY_STRIDE)
        .map(|_| stir(&mut state))
        .collect();
    let key: Vec<f32> = (0..CACHE_ROW).map(|_| stir(&mut state)).collect();
    let row = encode_int4_row(&key).map_err(io::Error::other)?;
    let values: Vec<Vec<f32>> = (0..TOKENS)
        .map(|_| {
            (0..CACHE_ROW)
                .map(|_| (stir(&mut state) * 8.0).round_ties_even())
                .collect()
        })
        .collect();
    let mut packed = Vec::new();
    let mut coded = Vec::new();
    for value in &values {
        packed.extend_from_slice(&row);
        coded.extend_from_slice(&codes(value));
    }

    let mut q_dev = runner.allocate((query.len() * 4) as u64)?;
    let mut k_dev = runner.allocate(packed.len() as u64)?;
    let mut v_dev = runner.allocate(coded.len() as u64)?;
    let out = runner.allocate((query.len() * 4) as u64)?;
    write_floats(&mut q_dev, &query)?;
    k_dev.write(0, &packed)?;
    v_dev.write(0, &coded)?;
    // **An identity row of the block table**: entry `i` names block `i`, which is the flat cache
    // this reader compares against. The half-precision reader places every key tile by one entry
    // of it (`TF-P02-068` step two); the narrow one still folds the region into its pointer.
    let mut row = runner.allocate((TOKENS.div_ceil(16) * 4) as u64)?;
    {
        let entries: Vec<u8> = (0..TOKENS.div_ceil(16) as u32)
            .flat_map(u32::to_le_bytes)
            .collect();
        row.write(0, &entries)?;
    }
    runner.submit(&[Dispatch {
        program: Program::AttentionFlashWideInt4KeysFp8Values,
        barrier: true,
        workgroups: (TOKENS.div_ceil(16) * QUERY_HEADS) as u32,
        arguments: attention_flash_wide_arguments(
            out.va(),
            q_dev.va(),
            k_dev.va(),
            v_dev.va(),
            0,
            0,
            TOKENS,
            RowVa::flat(row.va()),
        ),
    }])?;
    let device = read_floats(&out, query.len())?;

    let mut disagreements = 0usize;
    let mut checked = 0usize;
    let mut first = None;
    for token in 0..TOKENS {
        let prefix = token + 1;
        if !prefix.is_power_of_two() {
            continue;
        }
        for head in 0..QUERY_HEADS {
            let key_head = head / GROUP;
            let at = token * QUERY_STRIDE + head * HEAD;
            for element in 0..HEAD {
                let mut sum = 0.0f32;
                for value in values.iter().take(prefix) {
                    sum += value[key_head * HEAD + element];
                }
                let wanted = sum / prefix as f32;
                checked += 1;
                if device[at + element].to_bits() != wanted.to_bits() {
                    disagreements += 1;
                    first.get_or_insert((token, head, element, wanted, device[at + element]));
                }
            }
        }
    }
    if let Some((token, head, element, wanted, answered)) = first {
        println!(
            "wide_narrow prompt_mean first_disagreement token={token} head={head} \
             element={element} reference={wanted} device={answered}"
        );
    }
    println!(
        "wide_narrow prompt_mean tokens={TOKENS} slots={checked} \
         disagreements={disagreements} criterion=E_zero"
    );
    Ok(usize::from(disagreements != 0))
}

/// `F` — the prompt reader no further from the truth than its own arithmetic, with the
/// half-precision variant as the yardstick.
fn run_prompt_reference(runner: &mut DispatchRunner) -> io::Result<usize> {
    let mut state = 0x00fa_57edu32;
    let query: Vec<f32> = (0..TOKENS * QUERY_STRIDE)
        .map(|_| stir(&mut state) * 0.4)
        .collect();
    let keys: Vec<Vec<f32>> = (0..TOKENS)
        .map(|_| {
            (0..CACHE_ROW)
                .map(|index| stir(&mut state) * 0.4 * (1.0 + (index / BLOCK % 7) as f32))
                .collect()
        })
        .collect();
    let values: Vec<Vec<f32>> = (0..TOKENS)
        .map(|_| (0..CACHE_ROW).map(|_| stir(&mut state)).collect())
        .collect();

    let mut packed = Vec::new();
    let mut coded = Vec::new();
    let mut wide_keys = Vec::new();
    let mut wide_values = Vec::new();
    let mut cache_keys = Vec::with_capacity(TOKENS);
    for position in 0..TOKENS {
        let row = encode_int4_row(&keys[position]).map_err(io::Error::other)?;
        cache_keys.push(widened(&row));
        packed.extend_from_slice(&row);
        coded.extend_from_slice(&codes(&values[position]));
        for half in keys[position].iter().map(|v| half_bits(*v)) {
            wide_keys.extend_from_slice(&half.to_le_bytes());
        }
        for half in values[position].iter().map(|v| half_bits(*v)) {
            wide_values.extend_from_slice(&half.to_le_bytes());
        }
    }

    let mut q_dev = runner.allocate((query.len() * 4) as u64)?;
    let mut k_dev = runner.allocate(packed.len() as u64)?;
    let mut v_dev = runner.allocate(coded.len() as u64)?;
    let mut kw_dev = runner.allocate(wide_keys.len() as u64)?;
    let mut vw_dev = runner.allocate(wide_values.len() as u64)?;
    let out = runner.allocate((query.len() * 4) as u64)?;
    write_floats(&mut q_dev, &query)?;
    k_dev.write(0, &packed)?;
    v_dev.write(0, &coded)?;
    kw_dev.write(0, &wide_keys)?;
    vw_dev.write(0, &wide_values)?;

    // The identity row again, for the same reason: this reader's cache is flat and entry `i` names
    // block `i`, so the half-precision reader places its key tiles exactly where they lie.
    let mut row = runner.allocate((TOKENS.div_ceil(16) * 4) as u64)?;
    {
        let entries: Vec<u8> = (0..TOKENS.div_ceil(16) as u32)
            .flat_map(u32::to_le_bytes)
            .collect();
        row.write(0, &entries)?;
    }

    let dispatch = |program: Program, keys: u64, values: u64| Dispatch {
        program,
        barrier: true,
        workgroups: (TOKENS.div_ceil(16) * QUERY_HEADS / program.heads_per_workgroup()) as u32,
        arguments: attention_flash_wide_arguments(
            out.va(),
            q_dev.va(),
            keys,
            values,
            0,
            0,
            TOKENS,
            RowVa::flat(row.va()),
        ),
    };
    runner.submit(&[dispatch(
        Program::AttentionFlashWideInt4KeysFp8Values,
        k_dev.va(),
        v_dev.va(),
    )])?;
    let device = read_floats(&out, query.len())?;
    runner.submit(&[dispatch(
        Program::AttentionFlashWide,
        kw_dev.va(),
        vw_dev.va(),
    )])?;
    let device_wide = read_floats(&out, query.len())?;

    let narrow_values: Vec<Vec<f32>> = values.iter().map(|row| through_fp8(row)).collect();
    let held_values: Vec<Vec<f32>> = values.iter().map(|row| through_half(row)).collect();
    let half_keys: Vec<Vec<f32>> = keys.iter().map(|row| through_half(row)).collect();

    let arithmetic_reference = prompt_reference(&query, &cache_keys, &narrow_values, TOKENS, true);
    let ideal = prompt_reference(&query, &keys, &values, TOKENS, false);
    let wide_reference = prompt_reference(&query, &half_keys, &held_values, TOKENS, false);

    let control = prompt_worst(&device_wide, &wide_reference, TOKENS)?;
    let from_truth = prompt_worst(&device, &ideal, TOKENS)?;
    let arithmetic = prompt_worst(&arithmetic_reference, &ideal, TOKENS)?;
    let allowed = allowed_relative(arithmetic, ARITHMETIC_FACTOR)?;
    let passed = from_truth <= allowed;
    println!(
        "wide_narrow prompt_control tokens={TOKENS} worst_relative={control:e} \
         criterion=F_yardstick"
    );
    println!(
        "wide_narrow prompt_from_truth narrow={from_truth:e} its_arithmetic={arithmetic:e} \
         allowed={allowed:e} half_vs_ideal={:e} \
         criterion=F_arithmetic_times_{ARITHMETIC_FACTOR} passed={passed}",
        prompt_worst(&device_wide, &ideal, TOKENS)?
    );
    Ok(usize::from(!passed))
}

#[cfg(test)]
mod tests {
    use super::{
        ARITHMETIC_FACTOR, HEAD, QUERY_HEADS, QUERY_STRIDE, allowed_relative, prompt_worst,
        worst_relative,
    };

    #[test]
    fn relative_metrics_match_a_hand_calculated_finite_case() {
        let attention_len = QUERY_HEADS * HEAD;
        let device = vec![1.25; attention_len];
        let reference = vec![1.0; attention_len];
        assert_eq!(worst_relative(&device, &reference).unwrap(), 0.25);

        let prompt_len = 2 * QUERY_STRIDE;
        let prompt = vec![1.25; prompt_len];
        let target = vec![1.0; prompt_len];
        assert_eq!(prompt_worst(&prompt, &target, 2).unwrap(), 0.25);
    }

    #[test]
    fn relative_metrics_reject_non_finite_values_on_either_side() {
        let attention_len = QUERY_HEADS * HEAD;
        for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut device = vec![0.0; attention_len];
            let reference = vec![0.0; attention_len];
            device[0] = value;
            assert!(worst_relative(&device, &reference).is_err());
            device[0] = 0.0;
            let mut reference = reference;
            reference[0] = value;
            assert!(worst_relative(&device, &reference).is_err());

            let prompt_len = 2 * QUERY_STRIDE;
            let mut device = vec![0.0; prompt_len];
            let reference = vec![0.0; prompt_len];
            device[0] = value;
            assert!(prompt_worst(&device, &reference, 2).is_err());
            device[0] = 0.0;
            let mut reference = reference;
            reference[0] = value;
            assert!(prompt_worst(&device, &reference, 2).is_err());
        }
    }

    #[test]
    fn relative_metrics_reject_shape_and_metric_overflow() {
        let attention_len = QUERY_HEADS * HEAD;
        assert!(worst_relative(&[], &[]).is_err());
        let mut device = vec![0.0; attention_len];
        let mut reference = vec![0.0; attention_len];
        device[0] = f32::MAX;
        reference[0] = -f32::MAX;
        assert!(worst_relative(&device, &reference).is_err());
        device[0] = f32::MAX;
        reference[0] = f32::MIN_POSITIVE;
        assert!(worst_relative(&device, &reference).is_err());

        let prompt_len = 2 * QUERY_STRIDE;
        assert!(prompt_worst(&[], &[], 0).is_err());
        assert!(prompt_worst(&[], &[], usize::MAX).is_err());
        let mut device = vec![0.0; prompt_len];
        let mut reference = vec![0.0; prompt_len];
        device[0] = f32::MAX;
        reference[0] = -f32::MAX;
        assert!(prompt_worst(&device, &reference, 2).is_err());
        device[0] = f32::MAX;
        reference[0] = f32::MIN_POSITIVE;
        assert!(prompt_worst(&device, &reference, 2).is_err());
    }

    #[test]
    fn arithmetic_allowance_rejects_overflow_before_verdict() {
        assert!(allowed_relative(f32::MAX, ARITHMETIC_FACTOR).is_err());
        assert!(allowed_relative(f32::NAN, ARITHMETIC_FACTOR).is_err());
        assert!(allowed_relative(1.0, -1.0).is_err());
        assert_eq!(allowed_relative(0.2, ARITHMETIC_FACTOR).unwrap(), 0.25);
    }
}
