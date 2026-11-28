// =============================================================================
// File: fp8-value-decode-differential.rs
// Description: The decode attention whose value cache is a byte an element, on the card, held to the value row it appends byte for byte against tenta-state's reference, to its whole answer bit for bit where the softmax is exactly one, and to a reference of its own arithmetic where it is not. Beside it the same program over half-precision values, so what the value encoding costs the answer is a difference and not an estimate.
// Example: cargo run --release -p tenta-backend-amd --features amd --example fp8-value-decode-differential
// =============================================================================

//! **What is new here and what is not.**
//!
//! The key stream is the one `int4-decode-differential` already proved and this run does not
//! re-prove it: both sides of every comparison below read the same four-bit keys. What changed is
//! the **value** stream — a byte an element, `e4m3`, no block scale — which the appending half
//! writes with `v_cvt_pk_fp8_f32` and the reading half widens with `v_cvt_pk_f32_fp8`. Both
//! instructions were proved in isolation (`narrow-convert-differential`, `fp8-decode-differential`);
//! what is unproved is the kernel that uses them, and in particular that a value lands where the
//! reader looks for it.
//!
//! **The criteria, written before the run.**
//!
//! - `A` — the value row this kernel appends is **byte for byte** what
//!   `tenta_state::encoding::codec::e4m3_from_f32` produces from the same value row. Zero
//!   tolerance. A kernel that packed its four elements into the wrong bytes of the dword would
//!   still write a plausible row and fail nothing else in this file, because the reader would read
//!   it back the same way round.
//! - `B` — over a cache whose every position carries the same key, every softmax weight is exactly
//!   one and the total is a power of two; the values are small integers, which `e4m3` holds
//!   exactly, so the answer is their mean and the mean is exact. **Bit for bit**, zero tolerance.
//!   This is where the pairing `A` cannot see is caught: the reader widens byte `2d` and `2d+1` of
//!   a dword into elements `2d` and `2d+1`, and a swap there moves an element without changing a
//!   row.
//! - `C` — against a reference of the kernel's own arithmetic — the same key codes, the same value
//!   codes read through `e4m3_to_f32` — differing only in that the reference takes its softmax in
//!   double precision in one pass. **`2e-5` relative** on a row, the same criterion the
//!   half-precision-value variant of this program is held to.
//! - `D` — the same program over half-precision values, over the same inputs, reported rather than
//!   asserted: this is what the value encoding costs the answer, and it is the number the quality
//!   profile will be built on.
//! - `E` — the same answer at every slice count the engine dispatches, to the same `2e-5`.

use std::io;

use tenta_backend_amd::kernels::chunk::KV_ELEMENTS;
use tenta_backend_amd::kernels::gemm::{half_bits, half_value};
use tenta_backend_amd::kernels::int4_attention::{
    CacheFormat, CachePlacement, HEAD_ELEMENTS, NativeDecodeAttentionRunner, QUERY_HEADS,
};
use tenta_state::encoding::codec::{e4m3_from_f32, e4m3_to_f32, encode_int4_row};

/// Key heads the query heads share.
const KEY_HEADS: usize = KV_ELEMENTS / HEAD_ELEMENTS;
/// Elements one lane of the reader answers, which is half a block.
const PER_LANE: usize = 16;
/// Lanes one group of the reader holds.
const LANES: usize = HEAD_ELEMENTS / PER_LANE;
/// The inverse square root of the head, the constant the summed score carries.
const HEAD_SCALE: f32 = f32::from_bits(0x3db5_04f3);
/// `C`'s criterion, declared here rather than read off the run.
const RELATIVE_CRITERION: f32 = 2e-5;

fn stir(state: &mut u32) -> f32 {
    *state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
    let unit = (*state >> 8) as f32 / 16_777_216.0;
    (unit - 0.5) * 2.0
}

/// One rotary pair, in the kernel's own operation order.
fn rotate_pair(low: f32, high: f32, cosine: f32, sine: f32) -> (f32, f32) {
    let a = low * cosine;
    let b = high * sine;
    let rotated_low = a - b;
    let b = low * sine;
    let held = high * cosine;
    (rotated_low, b + held)
}

fn rotate_head(values: &[f32], cosine: &[f32], sine: &[f32]) -> Vec<f32> {
    let mut out = values.to_vec();
    for pair in 0..values.len() / 2 {
        let (low, high) = rotate_pair(
            values[pair * 2],
            values[pair * 2 + 1],
            cosine[pair],
            sine[pair],
        );
        out[pair * 2] = low;
        out[pair * 2 + 1] = high;
    }
    out
}

fn rotate_row(values: &[f32], cosine: &[f32], sine: &[f32]) -> Vec<f32> {
    let mut out = Vec::with_capacity(values.len());
    for head in 0..KEY_HEADS {
        out.extend(rotate_head(
            &values[head * HEAD_ELEMENTS..(head + 1) * HEAD_ELEMENTS],
            cosine,
            sine,
        ));
    }
    out
}

/// **The query as the kernel quantizes it**: one scale for the head, `v_rndne_f32`, every step a
/// single-precision operation this host takes the same way.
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

fn block_scale(row: &[u8], block: usize) -> f32 {
    let at = KV_ELEMENTS / 2 + block * 2;
    half_value(u16::from_le_bytes([row[at], row[at + 1]]))
}

/// The nibble a packed row holds, biased the way the kernel widens it.
fn biased_nibble(row: &[u8], element: usize) -> i32 {
    let byte = row[element / 2];
    let nibble = if element.is_multiple_of(2) {
        byte & 0x0f
    } else {
        byte >> 4
    };
    i32::from(nibble ^ 8)
}

/// One position's score for one head, over the same binary tree the butterfly walks.
fn score_of(row: &[u8], head: usize, codes: &[i8], query_scale: f32) -> f32 {
    let key_head = head / (QUERY_HEADS / KEY_HEADS);
    let mut partials = [0.0f32; LANES];
    for (lane, partial) in partials.iter_mut().enumerate() {
        let mut sum = 0i32;
        let mut query_sum = 0i32;
        for step in 0..PER_LANE {
            let element = lane * PER_LANE + step;
            let code = i32::from(codes[element]);
            query_sum += code;
            sum += code * biased_nibble(row, key_head * HEAD_ELEMENTS + element);
        }
        sum -= 8 * query_sum;
        let block = (key_head * HEAD_ELEMENTS + lane * PER_LANE) / 32;
        *partial = sum as f32 * block_scale(row, block);
    }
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
    held[0] * (query_scale * HEAD_SCALE)
}

/// The whole attention for one head over the cache as it stands, in double precision.
fn reference_head(rows: &[Vec<u8>], values: &[Vec<f32>], head: usize, query: &[f32]) -> Vec<f32> {
    let key_head = head / (QUERY_HEADS / KEY_HEADS);
    let (codes, query_scale) = quantize_head(query);
    let scores: Vec<f32> = rows
        .iter()
        .map(|row| score_of(row, head, &codes, query_scale))
        .collect();
    let highest = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut total = 0.0f64;
    let mut out = vec![0.0f64; HEAD_ELEMENTS];
    for (score, value) in scores.iter().zip(values) {
        let weight = f64::from(*score - highest).exp();
        total += weight;
        for (slot, held) in out.iter_mut().enumerate() {
            *held += weight * f64::from(value[key_head * HEAD_ELEMENTS + slot]);
        }
    }
    out.iter().map(|held| (held / total) as f32).collect()
}

/// The largest relative disagreement between two answers, against the reference row's own scale.
fn worst_relative(device: &[f32], reference: &[f32]) -> f32 {
    let mut worst = 0.0f32;
    for head in 0..QUERY_HEADS {
        let at = head * HEAD_ELEMENTS;
        let row = &reference[at..at + HEAD_ELEMENTS];
        let magnitude = row
            .iter()
            .fold(0.0f32, |held, value| held.max(value.abs()))
            .max(f32::MIN_POSITIVE);
        for (answered, wanted) in device[at..at + HEAD_ELEMENTS].iter().zip(row) {
            worst = worst.max((answered - wanted).abs() / magnitude);
        }
    }
    worst
}

/// A value row narrowed to eight bits and widened back, which is what the narrow cache holds. A code
/// that names no number cannot come out of `e4m3_from_f32` for a finite input, so the fallback is
/// unreachable rather than a choice.
fn through_fp8(values: &[f32]) -> Vec<f32> {
    values
        .iter()
        .map(|value| e4m3_to_f32(e4m3_from_f32(*value)).unwrap_or(f32::NAN))
        .collect()
}

fn through_half(values: &[f32]) -> Vec<f32> {
    values.iter().map(|v| half_value(half_bits(*v))).collect()
}

fn codes(values: &[f32]) -> Vec<u8> {
    values.iter().copied().map(e4m3_from_f32).collect()
}

fn halves(values: &[f32]) -> Vec<u16> {
    values.iter().copied().map(half_bits).collect()
}

fn main() -> io::Result<()> {
    let mut state = 0x0fb8_0dec_u32;
    let positions = 96usize;
    let step = positions - 1;

    let mut cosine = vec![vec![0.0f32; HEAD_ELEMENTS / 2]; positions];
    let mut sine = vec![vec![0.0f32; HEAD_ELEMENTS / 2]; positions];
    for position in 0..positions {
        for pair in 0..HEAD_ELEMENTS / 2 {
            let angle = position as f32 / 10_000f32.powf(pair as f32 * 2.0 / HEAD_ELEMENTS as f32);
            cosine[position][pair] = angle.cos();
            sine[position][pair] = angle.sin();
        }
    }

    let query: Vec<f32> = (0..QUERY_HEADS * HEAD_ELEMENTS)
        .map(|_| stir(&mut state))
        .collect();
    let step_key: Vec<f32> = (0..KV_ELEMENTS).map(|_| stir(&mut state)).collect();
    let step_value: Vec<f32> = (0..KV_ELEMENTS).map(|_| stir(&mut state)).collect();

    // **Both runners are built once and kept**: a second context opened after the first is dropped
    // fails to allocate its ring, and every criterion below is a filling of a cache rather than an
    // opening of the card.
    let mut narrow =
        NativeDecodeAttentionRunner::new(CacheFormat::Int4Fp8, positions, CachePlacement::Host)?;
    let mut wide =
        NativeDecodeAttentionRunner::new(CacheFormat::Int4, positions, CachePlacement::Host)?;
    for position in 0..positions {
        narrow.write_rotary(position, &cosine[position], &sine[position])?;
        wide.write_rotary(position, &cosine[position], &sine[position])?;
    }

    let mut failures = 0usize;
    failures += run_append(&mut narrow, &query, &step_key, &step_value, step)?;
    failures += run_exact_mean(&mut narrow, &cosine, &sine)?;
    failures += run_reference(
        &mut narrow,
        &mut wide,
        &mut state,
        &query,
        &step_key,
        &step_value,
        &cosine,
        &sine,
        step,
        positions,
    )?;
    println!(
        "fp8_value_decode verdict={}",
        if failures == 0 {
            "the_card_reads_and_writes_the_eight_bit_value_cache_as_the_reference_says"
        } else {
            "the_card_and_the_reference_disagree"
        }
    );
    Ok(())
}

/// `A` — the value row the kernel appends, byte for byte.
fn run_append(
    runner: &mut NativeDecodeAttentionRunner,
    query: &[f32],
    step_key: &[f32],
    step_value: &[f32],
    step: usize,
) -> io::Result<usize> {
    let empty = encode_int4_row(&vec![0.0f32; KV_ELEMENTS]).map_err(io::Error::other)?;
    for position in 0..step {
        runner.write_key_row(position, &empty)?;
        runner.write_value_codes(position, &vec![0u8; KV_ELEMENTS])?;
    }
    runner.run(step, query, step_key, step_value)?;

    let wanted = codes(step_value);
    let answered = runner.read_value_codes(step)?;
    let disagreements = wanted
        .iter()
        .zip(&answered)
        .filter(|(left, right)| left != right)
        .count();
    if let Some((byte, (wanted_byte, answered_byte))) = wanted
        .iter()
        .zip(&answered)
        .enumerate()
        .find(|(_, (left, right))| left != right)
    {
        println!(
            "fp8_value_decode append first_disagreement element={byte} value={} \
             reference={wanted_byte:#04x} device={answered_byte:#04x}",
            step_value[byte]
        );
    }
    println!(
        "fp8_value_decode append bytes={} disagreements={disagreements} criterion=A_zero",
        wanted.len()
    );
    Ok(usize::from(disagreements != 0))
}

/// `B` — the reader, bit for bit, where every weight is exactly one.
fn run_exact_mean(
    runner: &mut NativeDecodeAttentionRunner,
    cosine: &[Vec<f32>],
    sine: &[Vec<f32>],
) -> io::Result<usize> {
    // Sixteen positions, a power of two, so the reciprocal of the total is exact; values that are
    // integers no larger than eight, which `e4m3` holds exactly and whose sums are exact in single
    // precision; one key row for every position, so every weight is `exp(0)`.
    let positions = 16usize;
    let step = positions - 1;
    let mut state = 0x51ce_b0f8u32;
    let query: Vec<f32> = (0..QUERY_HEADS * HEAD_ELEMENTS)
        .map(|_| stir(&mut state))
        .collect();
    let step_key: Vec<f32> = (0..KV_ELEMENTS).map(|_| stir(&mut state)).collect();
    let rotated = rotate_row(&step_key, &cosine[step], &sine[step]);
    let row = encode_int4_row(&rotated).map_err(io::Error::other)?;

    let values: Vec<Vec<f32>> = (0..positions)
        .map(|_| {
            (0..KV_ELEMENTS)
                .map(|_| (stir(&mut state) * 8.0).round_ties_even())
                .collect()
        })
        .collect();

    for (position, value) in values.iter().enumerate().take(step) {
        runner.write_key_row(position, &row)?;
        runner.write_value_codes(position, &codes(value))?;
    }
    let (device, _) = runner.run(step, &query, &step_key, &values[step])?;

    let mut wanted = vec![0.0f32; QUERY_HEADS * HEAD_ELEMENTS];
    for head in 0..QUERY_HEADS {
        let key_head = head / (QUERY_HEADS / KEY_HEADS);
        for element in 0..HEAD_ELEMENTS {
            let mut sum = 0.0f32;
            for value in &values {
                sum += value[key_head * HEAD_ELEMENTS + element];
            }
            wanted[head * HEAD_ELEMENTS + element] = sum / positions as f32;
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
            "fp8_value_decode mean first_disagreement slot={slot} reference={expected} \
             device={answered}"
        );
    }
    // The appended value row has to be the row the reference used for the step, or the mean is not
    // the mean of what the cache holds.
    let appended = runner.read_value_codes(step)?;
    let same_row = appended == codes(&values[step]);
    println!(
        "fp8_value_decode mean positions={positions} slots={} disagreements={disagreements} \
         appended_row_matches={same_row} criterion=B_zero",
        device.len()
    );
    Ok(usize::from(disagreements != 0 || !same_row))
}

/// `C`, `D` and `E` — against a reference of the kernel's own arithmetic, beside the same program
/// over half-precision values, at every slice count.
#[allow(clippy::too_many_arguments)]
fn run_reference(
    narrow: &mut NativeDecodeAttentionRunner,
    wide: &mut NativeDecodeAttentionRunner,
    state: &mut u32,
    query: &[f32],
    step_key: &[f32],
    step_value: &[f32],
    cosine: &[Vec<f32>],
    sine: &[Vec<f32>],
    step: usize,
    positions: usize,
) -> io::Result<usize> {
    let keys: Vec<Vec<f32>> = (0..positions)
        .map(|_| {
            (0..KV_ELEMENTS)
                .map(|index| stir(state) * (1.0 + (index / 32 % 7) as f32))
                .collect()
        })
        .collect();
    let values: Vec<Vec<f32>> = (0..positions)
        .map(|_| (0..KV_ELEMENTS).map(|_| stir(state)).collect())
        .collect();

    let mut packed = Vec::with_capacity(positions);
    for position in 0..step {
        let row = encode_int4_row(&keys[position]).map_err(io::Error::other)?;
        narrow.write_key_row(position, &row)?;
        narrow.write_value_codes(position, &codes(&values[position]))?;
        wide.write_key_row(position, &row)?;
        wide.write_value_row(position, &halves(&values[position]))?;
        packed.push(row);
    }
    let mut sliced = Vec::new();
    for slices in [1u32, 2, 4] {
        let (answered, _) = narrow.run_sliced(step, query, step_key, step_value, slices)?;
        sliced.push((slices, answered));
    }
    let (device, narrow_elapsed) = narrow.run(step, query, step_key, step_value)?;
    let (device_wide, wide_elapsed) = wide.run(step, query, step_key, step_value)?;
    packed.push(narrow.read_key_row(step)?);

    let mut rotated_query = Vec::with_capacity(query.len());
    for head in 0..QUERY_HEADS {
        rotated_query.extend(rotate_head(
            &query[head * HEAD_ELEMENTS..(head + 1) * HEAD_ELEMENTS],
            &cosine[step],
            &sine[step],
        ));
    }
    // The value rows as each cache holds them: eight bits on one side, sixteen on the other, over
    // the same keys — so `D` is the value encoding and nothing else.
    let mut narrow_values: Vec<Vec<f32>> =
        values[..step].iter().map(|row| through_fp8(row)).collect();
    narrow_values.push(through_fp8(step_value));
    let mut wide_values: Vec<Vec<f32>> =
        values[..step].iter().map(|row| through_half(row)).collect();
    wide_values.push(through_half(step_value));

    let mut reference = vec![0.0f32; QUERY_HEADS * HEAD_ELEMENTS];
    let mut wide_reference = vec![0.0f32; QUERY_HEADS * HEAD_ELEMENTS];
    for head in 0..QUERY_HEADS {
        let at = head * HEAD_ELEMENTS;
        let head_query = &rotated_query[at..at + HEAD_ELEMENTS];
        reference[at..at + HEAD_ELEMENTS].copy_from_slice(&reference_head(
            &packed,
            &narrow_values,
            head,
            head_query,
        ));
        wide_reference[at..at + HEAD_ELEMENTS].copy_from_slice(&reference_head(
            &packed,
            &wide_values,
            head,
            head_query,
        ));
    }

    let own = worst_relative(&device, &reference);
    let wide_own = worst_relative(&device_wide, &wide_reference);
    let cost = worst_relative(&device, &wide_reference);
    let encoding_only = worst_relative(&reference, &wide_reference);
    println!(
        "fp8_value_decode reference positions={positions} worst_relative={own:e} \
         half_value_variant={wide_own:e} criterion=C_{RELATIVE_CRITERION:e} passed={}",
        own <= RELATIVE_CRITERION
    );
    println!(
        "fp8_value_decode cost narrow_vs_half_reference={cost:e} encoding_alone={encoding_only:e} \
         criterion=D_reported"
    );
    let mut sliced_failures = 0usize;
    for (slices, answered) in &sliced {
        let gap = worst_relative(answered, &reference);
        let passed = gap <= RELATIVE_CRITERION;
        sliced_failures += usize::from(!passed);
        println!(
            "fp8_value_decode slices={slices} worst_relative={gap:e} \
             criterion=E_{RELATIVE_CRITERION:e} passed={passed}"
        );
    }
    println!(
        "fp8_value_decode timing narrow={narrow_elapsed:?} half={wide_elapsed:?} \
         note=diagnostic_single_dispatch"
    );
    Ok(usize::from(own > RELATIVE_CRITERION) + sliced_failures)
}
