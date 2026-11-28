// =============================================================================
// File: int4-decode-differential.rs
// Description: The decode attention over a four-bit integer key cache, on the card, held to three things: the row it appends byte for byte against tenta-state's reference, its whole answer bit for bit where the softmax is exactly one, and its answer against a reference of its own arithmetic where it is not. Beside it the half-precision variant over the same inputs, so what the encoding costs the answer is a difference and not an estimate.
// Example: cargo run --release -p tenta-backend-amd --features amd --example int4-decode-differential
// =============================================================================

//! **The criteria, written before the run.**
//!
//! - `A` — the key row this kernel appends is **byte for byte** what
//!   `tenta_state::encoding::codec::encode_int4_row` produces from the same rotated key. Zero
//!   tolerance: both sides choose a code by comparing against midpoints under the block's own scale,
//!   so there is nothing for a tolerance to cover.
//! - `B` — over a cache whose every position carries the same key, every softmax weight is exactly
//!   one and the total is a power of two, so the answer is the mean of the value rows and the mean
//!   is exact in single precision when the values are small integers. **Bit for bit**, zero
//!   tolerance. This is the address arithmetic, the paging, the value accumulation and the whole
//!   merge, with the one inexact instruction in the kernel neutralised.
//! - `C` — against a reference of the kernel's own arithmetic — the same query codes, the same
//!   integer product, the same two scales — differing only in that the reference takes its softmax
//!   in double precision in one pass. `v_exp_f32` is accurate to about one unit in the last place
//!   and the kernel's running maximum re-weights every earlier position, so the criterion is
//!   **`2e-5` relative** on a row, measured against the row's own largest magnitude.
//! - `D` — the half-precision variant over the same inputs, reported rather than asserted: this is
//!   what a narrower key cache costs the answer, and it is the number the quality profile the card
//!   still owes will be built on.
//! - `E` — the same answer at every slice count the engine dispatches, to the same `2e-5`. Cutting a
//!   head into slices changes the order the positions are folded in and nothing else, so a run that
//!   moved further than `C` moved would be a defect in the cross-workgroup fold rather than a
//!   rounding.
//!
//! **Why the cache is a page table that is not the identity.** A kernel that computes where a page
//! ought to be rather than reading where it is passes an identity table and fails nothing. The
//! runner sends the last page first.

use std::io;

use tenta_backend_amd::kernels::chunk::KV_ELEMENTS;
use tenta_backend_amd::kernels::gemm::{half_bits, half_value};
use tenta_backend_amd::kernels::int4_attention::{
    CacheFormat, CachePlacement, HEAD_ELEMENTS, NativeDecodeAttentionRunner, QUERY_HEADS,
};
use tenta_state::encoding::codec::{decode_int4_row, encode_int4_row};

/// Key heads the query heads share.
const KEY_HEADS: usize = KV_ELEMENTS / HEAD_ELEMENTS;
/// Elements one lane of the reader answers, which is half a block.
const PER_LANE: usize = 16;
/// Lanes one group of the reader holds, which is the head divided by what a lane answers.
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

/// One rotary pair, in the kernel's own operation order, so the reference rounds where it rounds.
fn rotate_pair(low: f32, high: f32, cosine: f32, sine: f32) -> (f32, f32) {
    let a = low * cosine;
    let b = high * sine;
    let rotated_low = a - b;
    let b = low * sine;
    let held = high * cosine;
    (rotated_low, b + held)
}

/// A whole head rotated: element pair `k` takes coefficient `k`.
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

/// Every key head of one row rotated, which is what the kernel appends.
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

/// **The query as the kernel quantizes it**: one scale for the head, a correctly rounded division
/// and reciprocal, and `v_rndne_f32`. Every step is a single-precision operation this host takes the
/// same way, so the codes are the kernel's codes and not an approximation of them.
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
    let at = KV_ELEMENTS / 2 + block * 2;
    half_value(u16::from_le_bytes([row[at], row[at + 1]]))
}

/// The nibble a packed row holds for one element of the row, biased the way the kernel widens it:
/// its own top bit flipped, so `(n ^ 8) - 8` is the signed value for every code and the `- 8` can
/// leave the inner loop.
fn biased_nibble(row: &[u8], element: usize) -> i32 {
    let byte = row[element / 2];
    let nibble = if element.is_multiple_of(2) {
        byte & 0x0f
    } else {
        byte >> 4
    };
    i32::from(nibble ^ 8)
}

/// **One position's score for one head, the way the kernel takes it.**
///
/// Eight lanes, sixteen elements each: an exact integer product with the bias of the unsigned
/// widening removed, the block's scale applied once, and the eight partials summed over the same
/// binary tree the butterfly walks.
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
    // The butterfly's tree: pairs, then quads, then the two halves of the group.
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

/// The whole attention for one head, over the cache as it stands, in double precision.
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

/// The ideal attention over the keys before any encoding touched them, which is what the encoding is
/// measured against rather than held to.
fn ideal_head(keys: &[Vec<f32>], values: &[Vec<f32>], head: usize, query: &[f32]) -> Vec<f32> {
    let key_head = head / (QUERY_HEADS / KEY_HEADS);
    let mut scores = Vec::with_capacity(keys.len());
    for key in keys {
        let mut sum = 0.0f64;
        for element in 0..HEAD_ELEMENTS {
            sum += f64::from(query[element]) * f64::from(key[key_head * HEAD_ELEMENTS + element]);
        }
        scores.push(sum * f64::from(HEAD_SCALE));
    }
    let highest = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut total = 0.0f64;
    let mut out = vec![0.0f64; HEAD_ELEMENTS];
    for (score, value) in scores.iter().zip(values) {
        let weight = (score - highest).exp();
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

/// A value row narrowed to half precision and widened back, which is what the cache holds whichever
/// key format sits beside it.
fn through_half(values: &[f32]) -> Vec<f32> {
    values.iter().map(|v| half_value(half_bits(*v))).collect()
}

fn halves(values: &[f32]) -> Vec<u16> {
    values.iter().copied().map(half_bits).collect()
}

fn main() -> io::Result<()> {
    let mut state = 0x0dec_0de4u32;
    let positions = 96usize;
    let step = positions - 1;

    // The rotary of every position this run touches, and of the step's own position.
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

    // **Both runners are built once and kept.** Each owns a queue and a context, and the three
    // criteria below are three fillings of the same cache rather than three openings of the card.
    let mut narrow =
        NativeDecodeAttentionRunner::new(CacheFormat::Int4, positions, CachePlacement::Host)?;
    let mut wide =
        NativeDecodeAttentionRunner::new(CacheFormat::Half, positions, CachePlacement::Host)?;
    for position in 0..positions {
        narrow.write_rotary(position, &cosine[position], &sine[position])?;
        wide.write_rotary(position, &cosine[position], &sine[position])?;
    }

    let mut failures = 0usize;
    failures += run_append(
        &mut narrow,
        &query,
        &step_key,
        &step_value,
        &cosine,
        &sine,
        step,
    )?;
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
        "int4_decode verdict={}",
        if failures == 0 {
            "the_card_reads_and_writes_the_four_bit_cache_as_the_reference_says"
        } else {
            "the_card_and_the_reference_disagree"
        }
    );
    Ok(())
}

/// `A` — the row the kernel appends, byte for byte.
#[allow(clippy::too_many_arguments)]
fn run_append(
    runner: &mut NativeDecodeAttentionRunner,
    query: &[f32],
    step_key: &[f32],
    step_value: &[f32],
    cosine: &[Vec<f32>],
    sine: &[Vec<f32>],
    step: usize,
) -> io::Result<usize> {
    let empty = encode_int4_row(&vec![0.0f32; KV_ELEMENTS]).map_err(io::Error::other)?;
    for position in 0..step {
        runner.write_key_row(position, &empty)?;
        runner.write_value_row(position, &vec![0u16; KV_ELEMENTS])?;
    }
    runner.run(step, query, step_key, step_value)?;

    let rotated = rotate_row(step_key, &cosine[step], &sine[step]);
    let wanted = encode_int4_row(&rotated).map_err(io::Error::other)?;
    let answered = runner.read_key_row(step)?;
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
            "int4_decode append first_disagreement byte={byte} reference={wanted_byte:#04x} \
             device={answered_byte:#04x}"
        );
    }
    println!(
        "int4_decode append bytes={} disagreements={disagreements} criterion=A_zero",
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
    // Sixteen positions, which is a power of two, so the reciprocal the kernel takes of the total is
    // exact; small integers in the values, so every partial sum is exact whatever order it is
    // summed in; one key row for every position, so every score is the same number and every weight
    // is `exp(0)`.
    let positions = 16usize;
    let step = positions - 1;
    let mut state = 0x51ce_b007u32;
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
        runner.write_value_row(position, &halves(value))?;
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
            "int4_decode mean first_disagreement slot={slot} reference={expected} \
             device={answered}"
        );
    }
    // The appended row has to be the row every other position holds, or the scores are not equal and
    // this criterion tests nothing.
    let appended = runner.read_key_row(step)?;
    let same_row = appended == row;
    println!(
        "int4_decode mean positions={positions} slots={} disagreements={disagreements} \
         appended_row_matches={same_row} criterion=B_zero",
        device.len()
    );
    Ok(usize::from(disagreements != 0 || !same_row))
}

/// `C` and `D` — against a reference of the kernel's own arithmetic, and beside the half-precision
/// variant over the same inputs.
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
    // A cache whose blocks land on different scales, so a run walks more than one exponent.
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
        narrow.write_value_row(position, &halves(&values[position]))?;
        wide.write_key_row(position, &{
            let mut bytes = Vec::with_capacity(KV_ELEMENTS * 2);
            for half in halves(&keys[position]) {
                bytes.extend_from_slice(&half.to_le_bytes());
            }
            bytes
        })?;
        wide.write_value_row(position, &halves(&values[position]))?;
        packed.push(row);
    }
    // **Every slice count the engine can dispatch, because they are different programs after the
    // loop.** One slice publishes the answer directly; more than one has each slice publish its own
    // maximum, total and row and the slice that finds itself last fold them across workgroups. That
    // fold is shared with the half-precision variant and is not new here, but a kernel that reached
    // it with a wrong row would be wrong only at depth, which is where nobody looks.
    let mut sliced = Vec::new();
    for slices in [1u32, 2, 4] {
        let (answered, _) = narrow.run_sliced(step, query, step_key, step_value, slices)?;
        sliced.push((slices, answered));
    }
    let (device, narrow_elapsed) = narrow.run(step, query, step_key, step_value)?;
    let (device_wide, wide_elapsed) = wide.run(step, query, step_key, step_value)?;
    // The step's own row, as the card packed it, so the reference reads the same cache the card did.
    packed.push(narrow.read_key_row(step)?);

    // The rotated query, which is what the kernel scores with.
    let mut rotated_query = Vec::with_capacity(query.len());
    for head in 0..QUERY_HEADS {
        rotated_query.extend(rotate_head(
            &query[head * HEAD_ELEMENTS..(head + 1) * HEAD_ELEMENTS],
            &cosine[step],
            &sine[step],
        ));
    }
    // The value rows as the cache holds them, and the key rows as the ideal reference reads them.
    let mut held_values: Vec<Vec<f32>> =
        values[..step].iter().map(|row| through_half(row)).collect();
    held_values.push(through_half(step_value));
    let mut ideal_keys: Vec<Vec<f32>> = keys[..step].iter().map(|row| through_half(row)).collect();
    ideal_keys.push(rotate_row(step_key, &cosine[step], &sine[step]));
    let mut decoded_keys = Vec::with_capacity(packed.len());
    for row in &packed {
        decoded_keys.push(decode_int4_row(row, KV_ELEMENTS).map_err(io::Error::other)?);
    }

    let mut reference = vec![0.0f32; QUERY_HEADS * HEAD_ELEMENTS];
    let mut ideal = vec![0.0f32; QUERY_HEADS * HEAD_ELEMENTS];
    let mut ideal_narrow = vec![0.0f32; QUERY_HEADS * HEAD_ELEMENTS];
    for head in 0..QUERY_HEADS {
        let at = head * HEAD_ELEMENTS;
        let head_query = &rotated_query[at..at + HEAD_ELEMENTS];
        reference[at..at + HEAD_ELEMENTS].copy_from_slice(&reference_head(
            &packed,
            &held_values,
            head,
            head_query,
        ));
        ideal[at..at + HEAD_ELEMENTS].copy_from_slice(&ideal_head(
            &ideal_keys,
            &held_values,
            head,
            head_query,
        ));
        ideal_narrow[at..at + HEAD_ELEMENTS].copy_from_slice(&ideal_head(
            &decoded_keys,
            &held_values,
            head,
            head_query,
        ));
    }

    let own = worst_relative(&device, &reference);
    let narrow_cost = worst_relative(&device, &ideal);
    let wide_cost = worst_relative(&device_wide, &ideal);
    let encoding_only = worst_relative(&ideal_narrow, &ideal);
    println!(
        "int4_decode reference positions={positions} worst_relative={own:e} \
         criterion=C_{RELATIVE_CRITERION:e} passed={}",
        own <= RELATIVE_CRITERION
    );
    println!(
        "int4_decode cost narrow_vs_ideal={narrow_cost:e} half_vs_ideal={wide_cost:e} \
         encoding_alone={encoding_only:e} criterion=D_reported"
    );
    let mut sliced_failures = 0usize;
    for (slices, answered) in &sliced {
        let gap = worst_relative(answered, &reference);
        let passed = gap <= RELATIVE_CRITERION;
        sliced_failures += usize::from(!passed);
        println!(
            "int4_decode slices={slices} worst_relative={gap:e} criterion=E_{RELATIVE_CRITERION:e} passed={passed}"
        );
    }
    println!(
        "int4_decode timing narrow={narrow_elapsed:?} half={wide_elapsed:?} note=diagnostic_single_dispatch"
    );
    Ok(usize::from(own > RELATIVE_CRITERION) + sliced_failures)
}
