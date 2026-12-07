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

/// **The definition of a lone decode row's affine product** (`vec_decode_affine_lone_row_b<bits>`, the exception of
/// 2026-12-05 widened to the MLX affine step on 2026-12-07): `weights` in the affine resident layout (128-wide steps, a
/// step a header of one `(scale, bias)` pair of `f32` a group then its chunks of eight codes, even chunks before odd,
/// rows in groups of 32), `rows × columns`, against one row of `f32` activations. A row's steps are shared out to
/// `LONE_AFFINE_SPLIT` partial sums, step `b` to sum `b % LONE_AFFINE_SPLIT`, in increasing order; in a step, for each
/// scale group in column order, `qx` is one `fma` chain from +0.0 over the group's activations against their codes in
/// column order, `xs` the activations added one after another from +0.0, and the sum becomes
/// `fma(scale, qx, fma(bias, xs, sum))`; the partial sums are added in order.
pub(crate) fn lone_row_affine_oracle(
    weights: &[u8],
    rows: usize,
    columns: usize,
    bits: u32,
    group: usize,
    input: &[f32],
) -> Vec<f32> {
    let split = crate::kernels::LONE_AFFINE_SPLIT as usize;
    let steps = columns / 128;
    let groups_per_step = 128 / group;
    let header = 8 * groups_per_step;
    let step_bytes = header + 16 * bits as usize;
    let mask = (1_u64 << bits) - 1;
    let word = |at: usize| f32::from_le_bytes(weights[at..at + 4].try_into().expect("four bytes"));
    (0..rows)
        .map(|row| {
            let mut partial = vec![0.0_f32; split];
            for (lane, sum) in partial.iter_mut().enumerate() {
                for step in (lane..steps).step_by(split) {
                    let at = (((row >> 5) * steps + step) * 32 + (row & 31)) * step_bytes;
                    let x = &input[step * 128..step * 128 + 128];
                    for g in 0..groups_per_step {
                        let (mut qx, mut xs) = (0.0_f32, 0.0_f32);
                        for chunk in g * group / 8..(g + 1) * group / 8 {
                            let stored = (chunk % 2) * 8 + chunk / 2;
                            let from = at + header + stored * bits as usize;
                            let packed = weights[from..from + bits as usize]
                                .iter()
                                .rev()
                                .fold(0_u64, |value, byte| value << 8 | u64::from(*byte));
                            for j in 0..8 {
                                let value = x[chunk * 8 + j];
                                let code = ((packed >> (j as u32 * bits)) & mask) as f32;
                                qx = value.mul_add(code, qx);
                                xs += value;
                            }
                        }
                        *sum = word(at + 8 * g).mul_add(qx, word(at + 8 * g + 4).mul_add(xs, *sum));
                    }
                }
            }
            partial[1..]
                .iter()
                .fold(partial[0], |total, value| total + value)
        })
        .collect()
}

/// **The definition of a lone decode row's `Q4_0` product** (`vec_decode_q40_lone_row`, the owner's exception of
/// 2026-12-05): `weights` in the resident layout (steps of eight 18-byte blocks, rows interleaved in groups of
/// `1 << group_shift` as `block_offset` places them), `rows × columns`, against one row of `f32` activations. Each of the
/// 32 lanes of a row folds its half blocks (block `lane / 2`, `lane / 2 + 16`, ..., codes `il .. il + 7`,
/// `il = 8 (lane % 2)`) in increasing order: `sumy` the sixteen activations added one after another from the first, `acc` one `fma`
/// chain from +0.0 over the masked codes against the activations scaled by the code's power of two, then
/// `sum = fma(d, fma(sumy, -8, acc), sum)`; the lanes are added by the xor tree 16, 8, 4, 2, 1.
pub(crate) fn lone_row_product_oracle(
    weights: &[u8],
    rows: usize,
    columns: usize,
    group_shift: u32,
    input: &[f32],
) -> Vec<f32> {
    const STEP_BYTES: usize = 144;
    let steps = columns / 256;
    let per_group = 1_usize << group_shift;
    let step_at = |row: usize, step: usize| {
        (((row >> group_shift) * steps + step) * per_group + (row & (per_group - 1))) * STEP_BYTES
    };
    (0..rows)
        .map(|row| {
            let mut lanes = [0.0_f32; 32];
            for (lane, sum) in lanes.iter_mut().enumerate() {
                let il = (lane % 2) * 8;
                for block in (lane / 2..columns / 32).step_by(16) {
                    let y = &input[block * 32 + il..];
                    let (low, high) = (&y[..8], &y[16..24]);
                    // from the first activation, as the kernel adds them (a -0.0 stays one)
                    let sumy = low[1..]
                        .iter()
                        .chain(high)
                        .fold(low[0], |total, v| total + v);
                    let at = step_at(row, block / 8) + 18 * (block % 8);
                    let d = fp16_to_f32(u16::from_le_bytes([weights[at], weights[at + 1]]));
                    let mut acc = 0.0_f32;
                    for i in 0..4 {
                        let code = 2 + at + il + 2 * i;
                        let q = u32::from(u16::from_le_bytes([weights[code], weights[code + 1]]));
                        acc = low[2 * i].mul_add((q & 0x000F) as f32, acc);
                        acc = (low[2 * i + 1] * (1.0 / 256.0)).mul_add((q & 0x0F00) as f32, acc);
                        acc = (high[2 * i] * (1.0 / 16.0)).mul_add((q & 0x00F0) as f32, acc);
                        acc = (high[2 * i + 1] * (1.0 / 4096.0)).mul_add((q & 0xF000) as f32, acc);
                    }
                    *sum = d.mul_add(sumy.mul_add(-8.0, acc), *sum);
                }
            }
            for distance in [16, 8, 4, 2, 1] {
                let before = lanes;
                for (lane, value) in lanes.iter_mut().enumerate() {
                    *value += before[lane ^ distance];
                }
            }
            lanes[0]
        })
        .collect()
}
