// =============================================================================
// File: test_support.rs
// Description: What the device tests share: the product of a weight matrix and f32 rows through
//              the matrix-unit kernels the engines run (there is no other product kernel).
// Example: cargo test --release -p tenta-backend-apple-gpu --features apple-gpu -- --include-ignored
// =============================================================================

use crate::device::{KernelInput, KernelOutput, MetalDevice};
use crate::error::MetalError;
use crate::kernels::{KernelSet, MPP_MIN_TOKENS};
use crate::shape::{GemmShape, GemvShape};
use tenta_quant::{f32_to_fp16, fp16_to_f32};

/// The values the matrix units read of `values`: each rounded to half.
pub(crate) fn round_half(values: &[f32]) -> Vec<f32> {
    values
        .iter()
        .map(|value| fp16_to_f32(f32_to_fp16(*value)))
        .collect()
}

/// `output = input · weightsᵀ` on the matrix units, as the engines run it: the decode tile for fewer
/// than [`MPP_MIN_TOKENS`] rows, the prompt product for more. The f32 `input` is rounded to half on
/// the host first (the engines convert on the device with the same rounding), so a reference that
/// reads [`round_half`] of the input is the exact operand the kernel reads.
pub(crate) fn run_product(
    device: &MetalDevice,
    kernels: &KernelSet,
    shape: GemmShape,
    weights: &crate::device::MetalBuffer,
    input: &crate::device::MetalBuffer,
    output: &mut crate::device::MetalBuffer,
) -> Result<(), MetalError> {
    let half = half_copy(device, input.host_bytes())?;
    run_with_half(device, kernels, shape, weights, &half, output)
}

/// [`run_product`] over views of larger buffers.
pub(crate) fn run_product_views(
    device: &MetalDevice,
    kernels: &KernelSet,
    shape: GemmShape,
    weights: crate::device::MetalView<'_>,
    input: crate::device::MetalView<'_>,
    output: crate::device::MetalViewMut<'_>,
) -> Result<(), MetalError> {
    let half = half_copy(device, input.host_bytes())?;
    run_with_half(device, kernels, shape, weights, &half, output)
}

/// The f32 words of `input` rounded to half, in a buffer of their own: it lives for the product
/// that reads it and is given back with it, so a test process keeps no buffer this made (the
/// ledger tests start from an empty ledger).
fn half_copy(device: &MetalDevice, input: &[u8]) -> Result<crate::device::MetalBuffer, MetalError> {
    let bytes: Vec<u8> = input
        .as_chunks::<4>()
        .0
        .iter()
        .flat_map(|word| f32_to_fp16(f32::from_le_bytes(*word)).to_le_bytes())
        .collect();
    let mut half = device.allocate(bytes.len())?;
    half.write(&bytes)?;
    Ok(half)
}

fn run_with_half<'a>(
    device: &MetalDevice,
    kernels: &'a KernelSet,
    shape: GemmShape,
    weights: impl KernelInput<'a>,
    half: &'a crate::device::MetalBuffer,
    output: impl KernelOutput<'a>,
) -> Result<(), MetalError> {
    let matrix = shape.matrix();
    let dispatch = if shape.tokens() < MPP_MIN_TOKENS {
        let vector = GemvShape::new(matrix.format(), matrix.rows(), matrix.columns())?
            .with_group_shift(matrix.group_shift())?;
        kernels.gemv_nax_decode(vector, shape.tokens(), weights, half, output)?
    } else {
        kernels.gemm_mpp_f16(shape, weights, half, output)?
    };
    device.run(&[dispatch]).map(|_| ())
}

pub(crate) use crate::kernels::accumulation_is_ordered;
