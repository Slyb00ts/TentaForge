// =============================================================================
// File: kernels.rs
// Description: This backend's own arithmetic. Same operators as `tenta-reference`, deliberately not
//              the same evaluation: blocked reductions, reciprocals instead of divisions.
// Example: kernels::rms_norm(&input, &weight, 1.0e-5)?
// =============================================================================

//! `ADR-0002` says the CPU reference stops being a reference the moment it shares code with a
//! backend, because the second layer of the correctness profile is a comparison between two
//! implementations and a comparison of something with itself measures nothing. So these are the
//! backend's kernels and they are written the way a kernel is written rather than the way a
//! definition is written:
//!
//! - the reductions accumulate per block of [`REDUCTION_BLOCK`] and then combine the partials as a
//!   tree, which is what a real kernel does and what gives a different last bit;
//! - a division by a repeated denominator becomes one reciprocal and a multiply;
//! - the products are associated the way the loop reaches them, not the way the formula reads.
//!
//! What is *not* independent, on purpose, is the block format: `Q8_0` has one layout in this tree,
//! `tenta-quant` owns it, and decoding it a second time here would be the pair of tables kept in
//! agreement by hand that this tree has already been bitten by. The independence that matters for
//! `ADR-0002` is the arithmetic on top of the decoded values, and that is independent.

use crate::error::{CpuRefusal, CpuResult, ShapeDefect};
use tenta_quant::{
    BlockDecodeBudget, BlockInput, NumericRegistry, RegisteredSemanticRef, ScalarByteOrder,
    decode_block,
};
use tenta_quant::{Q8_0_BLOCK_BYTES, Q8_0_ELEMENTS};

/// How many values one accumulator covers before its partial is set aside.
///
/// Sixty-four is a register file's worth on the machines this runs on. The number matters only in
/// that it is not one: a blocked reduction and a running sum answer differently in the last bits,
/// and that difference is what the differential test measures.
pub const REDUCTION_BLOCK: usize = 64;

/// The integer fill. Exact by construction, so the differential test compares it with equality.
#[must_use]
pub fn fill_u32(value: u32, elements: usize) -> Vec<u32> {
    vec![value; elements]
}

/// Elementwise sum of two rows.
pub fn residual_add(left: &[f32], right: &[f32]) -> CpuResult<Vec<f32>> {
    admit_pair(left, right)?;
    let mut output = Vec::with_capacity(left.len());
    for (left, right) in left.iter().zip(right) {
        output.push(left + right);
    }
    finite_output(output)
}

/// Root-mean-square normalisation with a per-element weight.
///
/// The sum of squares is blocked and then tree-combined; the reciprocal is taken once and
/// multiplied in; the weight is applied to the value before the scale rather than after it. All
/// three differ from the reference's evaluation, and none of them differs from the definition.
pub fn rms_norm(input: &[f32], weight: &[f32], epsilon: f32) -> CpuResult<Vec<f32>> {
    admit_pair(input, weight)?;
    if !epsilon.is_finite() || epsilon <= 0.0 {
        return Err(CpuRefusal::MalformedStruct("rms_norm.epsilon"));
    }
    let squared = blocked_sum(input.iter().map(|value| value * value));
    if !squared.is_finite() {
        return Err(CpuRefusal::NonFiniteOutput);
    }
    let mean = squared / input.len() as f32;
    let inverse = 1.0 / (mean + epsilon).sqrt();
    if !inverse.is_finite() {
        return Err(CpuRefusal::NonFiniteOutput);
    }
    let mut output = Vec::with_capacity(input.len());
    for (value, scale) in input.iter().zip(weight) {
        output.push((value * scale) * inverse);
    }
    finite_output(output)
}

/// The gated SiLU: a sigmoid gate multiplied into a second row.
///
/// The sigmoid is formed as a reciprocal and the gate is folded into it before the up projection
/// arrives, which is the association a fused kernel reaches and not the one the formula reads.
pub fn gated_silu(gate: &[f32], up: &[f32]) -> CpuResult<Vec<f32>> {
    admit_pair(gate, up)?;
    let mut output = Vec::with_capacity(gate.len());
    for (gate, up) in gate.iter().zip(up) {
        let sigmoid = 1.0 / (1.0 + (-gate).exp());
        output.push(up * (gate * sigmoid));
    }
    finite_output(output)
}

/// Interleaved rotary position encoding over adjacent pairs.
///
/// The frequency is formed through a logarithm and an exponential rather than through a power, and
/// the angle multiplies the position from the other side. Both are the same number in exact
/// arithmetic and a different number in `f32`.
pub fn rotary_interleaved(
    input: &[f32],
    position: u32,
    frequency_base: f32,
) -> CpuResult<Vec<f32>> {
    admit_row(input)?;
    if !input.len().is_multiple_of(2) {
        return Err(CpuRefusal::Shape(ShapeDefect::OddRotaryDimension));
    }
    if !frequency_base.is_finite() || frequency_base <= 0.0 {
        return Err(CpuRefusal::MalformedStruct("rotary.frequency_base"));
    }
    let dimension = input.len() as f32;
    let logarithm = frequency_base.ln();
    let mut output = Vec::with_capacity(input.len());
    for (pair_index, pair) in input.as_chunks::<2>().0.iter().enumerate() {
        let exponent = -((2 * pair_index) as f32) / dimension;
        let frequency = (exponent * logarithm).exp();
        let angle = frequency * position as f32;
        let sine = angle.sin();
        let cosine = angle.cos();
        let (first, second) = match (pair.first(), pair.get(1)) {
            (Some(first), Some(second)) => (*first, *second),
            // `chunks_exact(2)` yields chunks of exactly two; the arm exists because a slice index
            // is not a proof and this crate does not index by a number it did not check.
            _ => return Err(CpuRefusal::Shape(ShapeDefect::OddRotaryDimension)),
        };
        output.push(first * cosine - second * sine);
        output.push(first * sine + second * cosine);
    }
    finite_output(output)
}

/// The dot product of a `Q8_0` weight row with an activation row.
///
/// One accumulator per block, combined as a tree at the end. The reference runs one accumulator
/// across every block of the row, which is the same sum in a different order.
pub fn q8_0_row_dot(
    registry: &NumericRegistry,
    storage: &RegisteredSemanticRef,
    budget: &mut BlockDecodeBudget,
    blocks: &[u8],
    activations: &[f32],
) -> CpuResult<f32> {
    admit_row(activations)?;
    if !activations.len().is_multiple_of(Q8_0_ELEMENTS) {
        return Err(CpuRefusal::Shape(ShapeDefect::PartialQuantBlock));
    }
    let expected = (activations.len() / Q8_0_ELEMENTS).saturating_mul(Q8_0_BLOCK_BYTES);
    if blocks.len() != expected {
        return Err(CpuRefusal::Shape(ShapeDefect::PartialQuantBlock));
    }
    registry.require_standard_block_storage(storage, "gguf-q8-0")?;
    let mut partials = Vec::with_capacity(activations.len() / Q8_0_ELEMENTS);
    for (block, values) in blocks
        .as_chunks::<Q8_0_BLOCK_BYTES>()
        .0
        .iter()
        .zip(activations.as_chunks::<Q8_0_ELEMENTS>().0.iter())
    {
        let mut output = [0_u32; Q8_0_ELEMENTS];
        let weights = decode_block(
            registry,
            storage,
            BlockInput {
                bytes: block,
                offset: 0,
                order: ScalarByteOrder::Little,
            },
            &mut output,
            budget,
        )?;
        let mut accumulator = 0.0_f32;
        for (weight, value) in weights.bits().iter().zip(values) {
            accumulator += f32::from_bits(*weight) * value;
        }
        partials.push(accumulator);
    }
    let total = tree_sum(&partials);
    if !total.is_finite() {
        return Err(CpuRefusal::NonFiniteOutput);
    }
    Ok(total)
}

/// A sum taken in blocks and then combined as a tree.
fn blocked_sum<I: Iterator<Item = f32>>(values: I) -> f32 {
    let mut partials = Vec::new();
    let mut accumulator = 0.0_f32;
    let mut count = 0_usize;
    for value in values {
        accumulator += value;
        count += 1;
        if count == REDUCTION_BLOCK {
            partials.push(accumulator);
            accumulator = 0.0;
            count = 0;
        }
    }
    if count > 0 {
        partials.push(accumulator);
    }
    tree_sum(&partials)
}

/// Combines partials pairwise until one is left.
fn tree_sum(partials: &[f32]) -> f32 {
    let mut level = partials.to_vec();
    while level.len() > 1 {
        let mut next = Vec::with_capacity(level.len().div_ceil(2));
        for pair in level.chunks(2) {
            next.push(pair.iter().sum::<f32>());
        }
        level = next;
    }
    level.first().copied().unwrap_or(0.0)
}

fn admit_row(values: &[f32]) -> CpuResult<()> {
    if values.is_empty() {
        return Err(CpuRefusal::Shape(ShapeDefect::Empty));
    }
    if values.iter().any(|value| !value.is_finite()) {
        return Err(CpuRefusal::NonFiniteInput);
    }
    Ok(())
}

fn admit_pair(left: &[f32], right: &[f32]) -> CpuResult<()> {
    admit_row(left)?;
    admit_row(right)?;
    if left.len() != right.len() {
        return Err(CpuRefusal::Shape(ShapeDefect::Empty));
    }
    Ok(())
}

fn finite_output(values: Vec<f32>) -> CpuResult<Vec<f32>> {
    if values.iter().any(|value| !value.is_finite()) {
        return Err(CpuRefusal::NonFiniteOutput);
    }
    Ok(values)
}
