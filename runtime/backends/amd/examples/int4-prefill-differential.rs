// =============================================================================
// File: int4-prefill-differential.rs
// Description: The prompt attention over a four-bit integer key cache, on the card, against a reference of its own arithmetic — and beside it the half-precision variant over the same inputs, run through the same reference, so the tolerance is calibrated by a kernel that is already accepted.
// Example: cargo run --release -p tenta-backend-amd --features amd --example int4-prefill-differential
// =============================================================================

//! **The criteria, written before the run.**
//!
//! - `A` — the half-precision variant, unchanged and accepted, against a double-precision reference
//!   of the same attention over the same half-precision cache. This is the **control**: it is what
//!   the harness, the causal bound, the paging and the reference cost before anything narrow is
//!   involved, and the criterion below is set by it rather than guessed.
//! - `B` — the four-bit variant against the same reference with the key read as
//!   `half(code x scale)`, which is what the widening in the kernel produces: a four-bit code is at
//!   most four significant bits and a half-precision scale eleven, so the product is exact in single
//!   precision and rounding it once to a half is what both sides do. The criterion is **`A` and not
//!   a number**: the four-bit variant may not disagree with its own reference by more than **twice**
//!   what the accepted variant disagrees with its own, and an absolute ceiling of `1e-2` catches a
//!   collapse. Writing a number here instead was the first attempt and it was wrong — `1e-4`, which
//!   *both* variants missed, because a matrix product accumulates a hundred and twenty-eight
//!   half-precision products in a hardware order against a reference in double precision. A control
//!   exists so that a tolerance is measured rather than guessed; the first run used it that way.
//! - `D` — the sharp one, and exact. The widening produces `half(code x scale)` and nothing else, so
//!   the **accepted** kernel fed a cache holding exactly those halves has the same operand, the same
//!   instructions and the same order as the narrow kernel fed the packed row. What is left between
//!   them is the depth permutation the narrow variant spends to make a lane's elements contiguous —
//!   a reordering of the sixteen terms inside one matrix instruction. Reported as the disagreement
//!   between the two answers, with no reference in the middle.
//! - `C` — reported, not asserted: both variants against the ideal attention over the keys before
//!   any encoding, which is what the encoding costs the prompt.
//! - `E` — **bit for bit, zero tolerance.** Over a cache whose every position carries the same key,
//!   every score of a row is the same number, so every softmax weight is `exp(0)` and the answer is
//!   the mean of the causal prefix — exact wherever that prefix is a power of two, because that is
//!   where `v_rcp_f32` is. The addressing, the paging, the widening, the depth permutation and the
//!   whole flash rescale, with the one lossy step of the arithmetic neutralised. It was added after
//!   the four-bit value reader beside it had one and this reader did not; a criterion that exists on
//!   one variant of a pair and not the other is a gap, not a preference.
//!
//! **What is new in this kernel and nowhere else.** The key tile arrives as nibbles and is widened
//! into the half-precision operand in registers, and the depth is permuted so that a lane's
//! sixty-four elements are contiguous in the cache. A permutation of the depth is free only if the
//! query is permuted the same way — if it were not, the kernel would still compute a product, of
//! the wrong pairs, and it would look like a tolerance problem. `B` is what says it is not.

use std::io;

use tenta_backend_amd::kernels::chunk::KV_ELEMENTS;
use tenta_backend_amd::kernels::gemm::{half_bits, half_value};
use tenta_backend_amd::kernels::int4_attention::{
    CacheFormat, CachePlacement, HEAD_ELEMENTS, NativePrefillAttentionRunner, QUERY_HEADS,
    QUERY_STRIDE,
};
use tenta_state::encoding::codec::encode_int4_row;

/// Tokens the chunk holds, which is also how deep the causal history reaches.
const TOKENS: usize = 64;
/// Key heads the query heads share.
const KEY_HEADS: usize = KV_ELEMENTS / HEAD_ELEMENTS;
/// Elements one block holds under one scale.
const BLOCK: usize = 32;
/// The inverse square root of the head, the constant the score carries.
const HEAD_SCALE: f64 = 0.088_388_35;
/// How much worse than the accepted variant the narrow one may be, against each one's own
/// reference, and the absolute ceiling that catches a collapse whatever the control does.
const CONTROL_FACTOR: f32 = 2.0;
const ABSOLUTE_CEILING: f32 = 1e-2;

fn stir(state: &mut u32) -> f32 {
    *state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
    let unit = (*state >> 8) as f32 / 16_777_216.0;
    (unit - 0.5) * 2.0
}

fn halves(values: &[f32]) -> Vec<u16> {
    values.iter().copied().map(half_bits).collect()
}

fn through_half(values: &[f32]) -> Vec<f32> {
    values.iter().map(|v| half_value(half_bits(*v))).collect()
}

/// **A packed row as the kernel's widening reads it**: the code times the block's scale, rounded
/// once to a half. The scale is stored as a half and the code carries four bits, so the product is
/// exact in single precision and the only rounding is the one into the operand.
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

/// The whole causal attention for one chunk, in double precision, over the cache as it is held.
fn reference(query: &[f32], keys: &[Vec<f32>], values: &[Vec<f32>]) -> Vec<f32> {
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
                total += weight;
                for (element, held) in row.iter_mut().enumerate() {
                    *held += weight * f64::from(value[key_head * HEAD_ELEMENTS + element]);
                }
            }
            for (element, held) in row.iter().enumerate() {
                out[at + element] = (held / total) as f32;
            }
        }
    }
    out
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
    let mut state = 0x009e_f111u32;
    let query: Vec<f32> = (0..TOKENS * QUERY_STRIDE)
        .map(|_| stir(&mut state))
        .collect();
    // A cache whose blocks land on different scales, so the run walks more than one exponent.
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

    let mut wide =
        NativePrefillAttentionRunner::new(CacheFormat::Half, TOKENS, TOKENS, CachePlacement::Host)?;
    let mut narrow =
        NativePrefillAttentionRunner::new(CacheFormat::Int4, TOKENS, TOKENS, CachePlacement::Host)?;
    let mut packed = Vec::with_capacity(TOKENS);
    for position in 0..TOKENS {
        let row = encode_int4_row(&keys[position]).map_err(io::Error::other)?;
        narrow.write_key_row(position, &row)?;
        narrow.write_value_row(position, &halves(&values[position]))?;
        let mut bytes = Vec::with_capacity(KV_ELEMENTS * 2);
        for half in halves(&keys[position]) {
            bytes.extend_from_slice(&half.to_le_bytes());
        }
        wide.write_key_row(position, &bytes)?;
        wide.write_value_row(position, &halves(&values[position]))?;
        packed.push(row);
    }
    let (device_wide, wide_elapsed) = wide.run(&query)?;
    let (device_narrow, narrow_elapsed) = narrow.run(&query)?;

    let held_values: Vec<Vec<f32>> = values.iter().map(|row| through_half(row)).collect();
    let half_keys: Vec<Vec<f32>> = keys.iter().map(|row| through_half(row)).collect();
    let narrow_keys: Vec<Vec<f32>> = packed.iter().map(|row| widened(row)).collect();

    let wanted_wide = reference(&query, &half_keys, &held_values);
    let wanted_narrow = reference(&query, &narrow_keys, &held_values);
    let ideal = reference(&query, &keys, &held_values);

    let control = worst_relative(&device_wide, &wanted_wide);
    let own = worst_relative(&device_narrow, &wanted_narrow);
    let allowed = control * CONTROL_FACTOR;
    let passed = own <= allowed && own <= ABSOLUTE_CEILING;
    println!(
        "int4_prefill control tokens={TOKENS} worst_relative={control:e} criterion=A_yardstick"
    );
    println!(
        "int4_prefill narrow tokens={TOKENS} worst_relative={own:e} allowed={allowed:e} \
         criterion=B_control_times_{CONTROL_FACTOR} passed={passed}"
    );
    // `D` — the accepted kernel over a cache holding exactly the halves the widening produces. The
    // two programs then differ in one thing only: the order the sixteen terms of a depth tile are
    // summed in, which the narrow variant permutes to make a lane's elements contiguous.
    for (position, row) in narrow_keys.iter().enumerate() {
        let mut bytes = Vec::with_capacity(KV_ELEMENTS * 2);
        for half in halves(row) {
            bytes.extend_from_slice(&half.to_le_bytes());
        }
        wide.write_key_row(position, &bytes)?;
    }
    let (device_matched, _) = wide.run(&query)?;
    let identical = device_matched
        .iter()
        .zip(&device_narrow)
        .filter(|(left, right)| left.to_bits() == right.to_bits())
        .count();
    println!(
        "int4_prefill widened_against_accepted worst_relative={:e} bit_identical={identical}/{} \
         criterion=D_reported",
        worst_relative(&device_narrow, &device_matched),
        device_matched.len()
    );
    println!(
        "int4_prefill cost narrow_vs_ideal={:e} half_vs_ideal={:e} encoding_alone={:e} \
         criterion=C_reported",
        worst_relative(&device_narrow, &ideal),
        worst_relative(&device_wide, &ideal),
        worst_relative(&wanted_narrow, &ideal)
    );
    println!(
        "int4_prefill timing half={wide_elapsed:?} narrow={narrow_elapsed:?} \
         note=diagnostic_single_dispatch"
    );
    let failures = usize::from(!passed) + run_exact_mean(&mut narrow)?;
    println!(
        "int4_prefill verdict={}",
        if failures == 0 {
            "the_card_reads_the_four_bit_cache_as_the_reference_says"
        } else {
            "the_card_and_the_reference_disagree"
        }
    );
    Ok(())
}

/// `E` — the reader, bit for bit, where every weight is exactly one.
fn run_exact_mean(runner: &mut NativePrefillAttentionRunner) -> io::Result<usize> {
    let mut state = 0x51ce_4c0du32;
    let query: Vec<f32> = (0..TOKENS * QUERY_STRIDE)
        .map(|_| stir(&mut state))
        .collect();
    // One key row for every position, so every score of a row is the same number and every weight
    // is `exp(0)`; values that are integers no larger than eight, whose sums are exact in single
    // precision and whose mean is exact where the prefix is a power of two.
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
        runner.write_value_row(position, &halves(value))?;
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
            "int4_prefill mean first_disagreement token={token} head={head} element={element} \
             reference={wanted} device={answered}"
        );
    }
    println!(
        "int4_prefill mean tokens={TOKENS} slots={checked} disagreements={disagreements} \
         criterion=E_zero"
    );
    Ok(usize::from(disagreements != 0))
}
