// =============================================================================
// File: fp8-value-prefill-differential.rs
// Description: The prompt attention whose value cache is a byte an element, on the card, against a reference of its own arithmetic — eight-bit values, eight-bit softmax weights, and the shift that keeps those weights inside the format — with the half-precision-value variant beside it as the control that sets the tolerance.
// Example: cargo run --release -p tenta-backend-amd --features amd --example fp8-value-prefill-differential
// =============================================================================

//! **What is second and lossy here, and is not in any other kernel of this card.**
//!
//! `v_wmma_f32_16x16x16_fp8_fp8` takes *both* operands at eight bits. A value tile that enters the
//! matrix unit in the format it is stored in therefore drags the **softmax weights** down with it,
//! and that is a second lossy step: not a second reading of the cache's encoding but a change to
//! the attention's own arithmetic, which is why it gets its own criteria rather than the value
//! stream's.
//!
//! **The shift, and why the kernel needs one.** A weight is `exp(s - max)` and lies in `(0, 1]`;
//! `e4m3` reaches from four hundred and forty-eight down to two to the minus ninth. Left where it
//! is, a weight five and a half binades below the row's maximum would flush to zero while the same
//! weight in half precision survives sixteen. The kernel subtracts eight natural logarithms of two
//! from the row maximum, which multiplies every weight by two hundred and fifty-six — still inside
//! the format, and five binades further down. The denominator is summed from the same shifted
//! weights and the accumulator's rescale is unshifted, so the quotient needs no undoing.
//!
//! **The criteria, written before the run.**
//!
//! - `A` — the half-precision-value variant, over the same four-bit keys and the same values,
//!   against a double-precision reference of the same attention. The **control**: what the harness,
//!   the causal bound, the paging and the reference cost before eight-bit values are involved.
//! - `B` — **bit for bit, zero tolerance.** Over a cache whose every position carries the same key,
//!   every score of a row is the same number, so every weight is `exp(0)` — which the shift makes
//!   exactly two hundred and fifty-six, a power of two `e4m3` holds exactly. The values are small
//!   integers, which it also holds exactly. The answer is then the mean of the causal prefix, and
//!   the mean is exact wherever the prefix is a power of two, because that is where `v_rcp_f32` is.
//!   This is the addressing, the paging, the transposing load, the byte split, the matrix layout,
//!   the store's un-permutation and the whole flash rescale, with every lossy step of the
//!   arithmetic neutralised.
//! - `C` — the narrow-value variant against a reference of **its own** arithmetic, **reported and
//!   not asserted**, with the reason stated rather than assumed: the second operand is quantized to
//!   three bits of mantissa, so a weight that sits on a rounding boundary takes a different code on
//!   the two sides for a difference of one unit in the last place of the single-precision weight
//!   before it — and one code is six percent. A worst-element criterion over a discontinuous
//!   quantization measures where the boundaries fell, not whether the kernel is right. The first
//!   attempt asserted this at four times the control and it failed at `4.7e-2`, which is one
//!   `e4m3` step; the root-mean-square beside it says how rare that is.
//! - `C'` — asserted instead: the kernel must be **no further from the truth than its own
//!   arithmetic is**, within a quarter, by the worst element and by the root mean square alike.
//!   Both distances are to the ideal attention over the values before any encoding, so a defect
//!   that put a value in the wrong dimension would move the kernel's distance by order one rather
//!   than by a quarter. There is deliberately **no absolute ceiling** here, and that is not a
//!   relaxation: this arithmetic's own distance to the truth is about six percent on uncorrelated
//!   values, so any fixed ceiling below that would be a number no correct kernel could meet. The
//!   guard against a collapse is the ratio, which a collapse moves and a rounding does not.
//! - `D` — reported: how many weights the format would flush to zero **without** the shift and how
//!   many with it, counted on the reference. This is the number the shift exists for.

use std::io;

use tenta_backend_amd::kernels::chunk::KV_ELEMENTS;
use tenta_backend_amd::kernels::gemm::{half_bits, half_value};
use tenta_backend_amd::kernels::int4_attention::{
    CacheFormat, CachePlacement, HEAD_ELEMENTS, NativePrefillAttentionRunner, QUERY_HEADS,
    QUERY_STRIDE,
};
use tenta_state::encoding::codec::{e4m3_from_f32, e4m3_to_f32, encode_int4_row};

/// Tokens the chunk holds, which is also how deep the causal history reaches.
const TOKENS: usize = 64;
/// Key heads the query heads share.
const KEY_HEADS: usize = KV_ELEMENTS / HEAD_ELEMENTS;
/// Elements one block holds under one scale.
const BLOCK: usize = 32;
/// The inverse square root of the head, the constant the score carries.
const HEAD_SCALE: f64 = 0.088_388_35;
/// The shift the kernel applies to every weight before narrowing it, as a factor.
const WEIGHT_SHIFT: f64 = 256.0;
/// How much worse than the accepted variant the narrow one may be, and the ceiling that catches a
/// collapse whatever the control does.
const CONTROL_FACTOR: f32 = 4.0;
/// How much further from the truth than its own arithmetic the kernel may be.
const ARITHMETIC_FACTOR: f32 = 1.25;

fn stir(state: &mut u32) -> f32 {
    *state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
    let unit = (*state >> 8) as f32 / 16_777_216.0;
    (unit - 0.5) * 2.0
}

fn halves(values: &[f32]) -> Vec<u16> {
    values.iter().copied().map(half_bits).collect()
}

fn codes(values: &[f32]) -> Vec<u8> {
    values.iter().copied().map(e4m3_from_f32).collect()
}

fn through_half(values: &[f32]) -> Vec<f32> {
    values.iter().map(|v| half_value(half_bits(*v))).collect()
}

fn through_fp8(values: &[f32]) -> Vec<f32> {
    values
        .iter()
        .map(|value| e4m3_to_f32(e4m3_from_f32(*value)).unwrap_or(f32::NAN))
        .collect()
}

/// A weight as the kernel's second operand holds it: shifted, narrowed, and read back — or left
/// alone where the weights stay in single precision.
fn weight_as_held(weight: f64, narrow: bool) -> f64 {
    if !narrow {
        return weight;
    }
    let shifted = (weight * WEIGHT_SHIFT) as f32;
    f64::from(e4m3_to_f32(e4m3_from_f32(shifted)).unwrap_or(0.0))
}

/// **A packed row as the kernel's widening reads it**, which is the key stream and is unchanged
/// here: the code times the block's scale, rounded once to a half.
fn widened(packed: &[u8]) -> Vec<f32> {
    let plane = KV_ELEMENTS / 2;
    (0..KV_ELEMENTS)
        .map(|element| {
            let byte = packed[element / 2];
            let nibble = if element % 2 == 0 {
                byte & 0x0f
            } else {
                byte >> 4
            };
            let code = i32::from(nibble ^ 8) - 8;
            let at = plane + element / BLOCK * 2;
            let scale = half_value(u16::from_le_bytes([packed[at], packed[at + 1]]));
            half_value(half_bits(code as f32 * scale))
        })
        .collect()
}

/// The whole causal attention for one chunk, in double precision, over the cache as it is held —
/// and, where `narrow` says so, with the weights through the same format the kernel's second
/// operand holds them in. The denominator is summed from the shifted weights **before** narrowing,
/// which is what the kernel accumulates.
fn reference(
    query: &[f32],
    keys: &[Vec<f32>],
    values: &[Vec<f32>],
    narrow: bool,
    flushed: &mut [usize; 2],
) -> Vec<f32> {
    let mut out = vec![0.0f32; TOKENS * QUERY_STRIDE];
    for token in 0..TOKENS {
        for head in 0..QUERY_HEADS {
            let key_head = head / (QUERY_HEADS / KEY_HEADS);
            let at = token * QUERY_STRIDE + head * HEAD_ELEMENTS;
            let mut scores = Vec::with_capacity(token + 1);
            for key in keys.iter().take(token + 1) {
                let mut sum = 0.0f64;
                for element in 0..HEAD_ELEMENTS {
                    sum += f64::from(query[at + element])
                        * f64::from(key[key_head * HEAD_ELEMENTS + element]);
                }
                scores.push(sum * HEAD_SCALE);
            }
            let highest = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let mut total = 0.0f64;
            let mut row = vec![0.0f64; HEAD_ELEMENTS];
            for (score, value) in scores.iter().zip(values) {
                let weight = (score - highest).exp();
                // `D`, counted where the weights are: what the format would lose without the shift
                // and what it loses with it.
                if narrow {
                    flushed[0] += usize::from(
                        weight > 0.0 && weight_as_held(weight / WEIGHT_SHIFT, true) == 0.0,
                    );
                    flushed[1] += usize::from(weight > 0.0 && weight_as_held(weight, true) == 0.0);
                }
                let held = weight_as_held(weight, narrow);
                // The kernel's denominator is the shifted weight, unquantized; the shift cancels in
                // the quotient because the numerator carries it too.
                total += weight * if narrow { WEIGHT_SHIFT } else { 1.0 };
                for (element, cell) in row.iter_mut().enumerate() {
                    *cell += held * f64::from(value[key_head * HEAD_ELEMENTS + element]);
                }
            }
            for (element, cell) in row.iter().enumerate() {
                out[at + element] = (cell / total) as f32;
            }
        }
    }
    out
}

/// The root-mean-square relative disagreement, against each row's own scale — the companion of
/// `worst_relative`, and what says whether a large worst element is one element or all of them.
fn rms_relative(device: &[f32], wanted: &[f32]) -> f32 {
    let mut total = 0.0f64;
    let mut counted = 0usize;
    for token in 0..TOKENS {
        for head in 0..QUERY_HEADS {
            let at = token * QUERY_STRIDE + head * HEAD_ELEMENTS;
            let row = &wanted[at..at + HEAD_ELEMENTS];
            let magnitude = row
                .iter()
                .fold(0.0f32, |held, value| held.max(value.abs()))
                .max(f32::MIN_POSITIVE);
            for (answered, expected) in device[at..at + HEAD_ELEMENTS].iter().zip(row) {
                let gap = f64::from((answered - expected).abs() / magnitude);
                total += gap * gap;
                counted += 1;
            }
        }
    }
    (total / counted as f64).sqrt() as f32
}

/// The largest relative disagreement between two answers, against the reference row's own scale.
fn worst_relative(device: &[f32], wanted: &[f32]) -> f32 {
    let mut worst = 0.0f32;
    for token in 0..TOKENS {
        for head in 0..QUERY_HEADS {
            let at = token * QUERY_STRIDE + head * HEAD_ELEMENTS;
            let row = &wanted[at..at + HEAD_ELEMENTS];
            let magnitude = row
                .iter()
                .fold(0.0f32, |held, value| held.max(value.abs()))
                .max(f32::MIN_POSITIVE);
            for (answered, expected) in device[at..at + HEAD_ELEMENTS].iter().zip(row) {
                worst = worst.max((answered - expected).abs() / magnitude);
            }
        }
    }
    worst
}

fn main() -> io::Result<()> {
    let mut state = 0x00f8_9e11u32;
    let query: Vec<f32> = (0..TOKENS * QUERY_STRIDE)
        .map(|_| stir(&mut state))
        .collect();
    let keys: Vec<Vec<f32>> = (0..TOKENS)
        .map(|_| {
            (0..KV_ELEMENTS)
                .map(|index| stir(&mut state) * (1.0 + (index / BLOCK % 7) as f32))
                .collect()
        })
        .collect();
    let values: Vec<Vec<f32>> = (0..TOKENS)
        .map(|_| (0..KV_ELEMENTS).map(|_| stir(&mut state)).collect())
        .collect();

    // Both runners built before either is dispatched, and both over the same four-bit keys, so what
    // separates them is the value stream and the arithmetic that reads it.
    let mut wide =
        NativePrefillAttentionRunner::new(CacheFormat::Int4, TOKENS, TOKENS, CachePlacement::Host)?;
    let mut narrow = NativePrefillAttentionRunner::new(
        CacheFormat::Int4Fp8,
        TOKENS,
        TOKENS,
        CachePlacement::Host,
    )?;
    let mut packed = Vec::with_capacity(TOKENS);
    for position in 0..TOKENS {
        let row = encode_int4_row(&keys[position]).map_err(io::Error::other)?;
        wide.write_key_row(position, &row)?;
        wide.write_value_row(position, &halves(&values[position]))?;
        narrow.write_key_row(position, &row)?;
        narrow.write_value_codes(position, &codes(&values[position]))?;
        packed.push(row);
    }
    let (device_wide, wide_elapsed) = wide.run(&query)?;
    let (device_narrow, narrow_elapsed) = narrow.run(&query)?;

    let cache_keys: Vec<Vec<f32>> = packed.iter().map(|row| widened(row)).collect();
    let wide_values: Vec<Vec<f32>> = values.iter().map(|row| through_half(row)).collect();
    let narrow_values: Vec<Vec<f32>> = values.iter().map(|row| through_fp8(row)).collect();

    let mut flushed = [0usize; 2];
    let wanted_wide = reference(&query, &cache_keys, &wide_values, false, &mut flushed);
    let wanted_narrow = reference(&query, &cache_keys, &narrow_values, true, &mut flushed);
    let ideal = reference(&query, &cache_keys, &values, false, &mut flushed);

    let control = worst_relative(&device_wide, &wanted_wide);
    let own = worst_relative(&device_narrow, &wanted_narrow);
    let from_truth = worst_relative(&device_narrow, &ideal);
    let arithmetic = worst_relative(&wanted_narrow, &ideal);
    let rms_from_truth = rms_relative(&device_narrow, &ideal);
    let rms_arithmetic = rms_relative(&wanted_narrow, &ideal);
    let allowed = arithmetic * ARITHMETIC_FACTOR;
    let rms_allowed = rms_arithmetic * ARITHMETIC_FACTOR;
    let mut failures = usize::from(from_truth > allowed || rms_from_truth > rms_allowed);
    println!(
        "fp8_value_prefill control tokens={TOKENS} worst_relative={control:e} criterion=A_yardstick"
    );
    failures += run_exact_mean(&mut narrow)?;
    println!(
        "fp8_value_prefill own_arithmetic worst_relative={own:e} rms_relative={:e} \
         control_times_{CONTROL_FACTOR}={:e} criterion=C_reported",
        rms_relative(&device_narrow, &wanted_narrow),
        control * CONTROL_FACTOR
    );
    println!(
        "fp8_value_prefill from_truth narrow={from_truth:e} its_arithmetic={arithmetic:e} \
         allowed={allowed:e} rms_narrow={rms_from_truth:e} rms_its_arithmetic={rms_arithmetic:e} \
         rms_allowed={rms_allowed:e} half_values={:e} \
         criterion=C_prime_arithmetic_times_{ARITHMETIC_FACTOR} passed={}",
        worst_relative(&device_wide, &ideal),
        from_truth <= allowed && rms_from_truth <= rms_allowed
    );
    println!(
        "fp8_value_prefill weights_flushed_to_zero without_shift={} with_shift={} \
         criterion=D_reported",
        flushed[0], flushed[1]
    );
    println!(
        "fp8_value_prefill timing half_values={wide_elapsed:?} narrow={narrow_elapsed:?} \
         note=diagnostic_single_dispatch"
    );
    println!(
        "fp8_value_prefill verdict={}",
        if failures == 0 {
            "the_card_reads_the_eight_bit_value_cache_as_the_reference_says"
        } else {
            "the_card_and_the_reference_disagree"
        }
    );
    if failures != 0 {
        return Err(io::Error::other(
            "the narrow-value prompt attention missed a criterion",
        ));
    }
    Ok(())
}

/// `B` — every weight exactly one, every value an integer, and the answer the mean of the causal
/// prefix. Bit for bit where the prefix is a power of two, which is where `v_rcp_f32` is exact.
fn run_exact_mean(runner: &mut NativePrefillAttentionRunner) -> io::Result<usize> {
    let mut state = 0x51ce_f8b0u32;
    let query: Vec<f32> = (0..TOKENS * QUERY_STRIDE)
        .map(|_| stir(&mut state))
        .collect();
    // One key row for every position, so every score of a row is the same number and every weight
    // is `exp(0)`; values that are integers no larger than eight, which `e4m3` holds exactly and
    // whose sums are exact in single precision.
    let key: Vec<f32> = (0..KV_ELEMENTS).map(|_| stir(&mut state)).collect();
    let row = encode_int4_row(&key).map_err(io::Error::other)?;
    let values: Vec<Vec<f32>> = (0..TOKENS)
        .map(|_| {
            (0..KV_ELEMENTS)
                .map(|_| (stir(&mut state) * 8.0).round_ties_even())
                .collect()
        })
        .collect();
    for (position, value) in values.iter().enumerate() {
        runner.write_key_row(position, &row)?;
        runner.write_value_codes(position, &codes(value))?;
    }
    let (device, _) = runner.run(&query)?;

    let mut disagreements = 0usize;
    let mut checked = 0usize;
    let mut first = None;
    for token in 0..TOKENS {
        let prefix = token + 1;
        if !prefix.is_power_of_two() {
            continue;
        }
        for head in 0..QUERY_HEADS {
            let key_head = head / (QUERY_HEADS / KEY_HEADS);
            let at = token * QUERY_STRIDE + head * HEAD_ELEMENTS;
            for element in 0..HEAD_ELEMENTS {
                let mut sum = 0.0f32;
                for value in values.iter().take(prefix) {
                    sum += value[key_head * HEAD_ELEMENTS + element];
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
            "fp8_value_prefill mean first_disagreement token={token} head={head} \
             element={element} reference={wanted} device={answered}"
        );
    }
    println!(
        "fp8_value_prefill mean slots={checked} disagreements={disagreements} criterion=B_zero"
    );
    Ok(usize::from(disagreements != 0))
}
