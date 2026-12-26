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
use tenta_pool_runtime::selector::SELECTOR_TOP_K;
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
/// 2026-12-05 widened to the MLX affine step on 2026-12-07): `weights` in the affine resident layout of `setting`
/// (128-wide steps, a step a header of one `(scale, bias)` pair a group in the setting's header width, each widened
/// exactly to `f32`, then its chunks of eight codes, even chunks before odd, rows in groups of 32), `rows × columns`,
/// against one row of `f32` activations. A row's steps are shared out to
/// the partial sums `kernels::lone_affine_partials` names for the shape, step `b` to sum `b % partials`, in increasing
/// order; in a step, for each
/// scale group in column order, `qx` is one `fma` chain from +0.0 over the group's activations against their codes in
/// column order, `xs` the activations added one after another from +0.0, and the sum becomes
/// `fma(scale, qx, fma(bias, xs, sum))`; the partial sums are added in order.
pub(crate) fn lone_row_affine_oracle(
    weights: &[u8],
    rows: usize,
    columns: usize,
    setting: tenta_execution_artifact::AffineResident,
    input: &[f32],
) -> Vec<f32> {
    let partials = crate::kernels::lone_affine_partials(rows as u32, columns as u32) as usize;
    lone_row_affine_oracle_over(partials, weights, rows, columns, setting, input)
}

/// [`lone_row_affine_oracle`] over `split` partial sums, whatever the table names for the shape.
pub(crate) fn lone_row_affine_oracle_over(
    split: usize,
    weights: &[u8],
    rows: usize,
    columns: usize,
    setting: tenta_execution_artifact::AffineResident,
    input: &[f32],
) -> Vec<f32> {
    let (bits, group) = (setting.bits(), setting.group());
    let steps = columns / 128;
    let groups_per_step = 128 / group;
    let header = setting.header_bytes();
    let width = setting.header().width();
    let step_bytes = setting.step_bytes();
    let mask = (1_u64 << bits) - 1;
    let word = |at: usize| affine_header_value(setting, &weights[at..at + width]);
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
                        let pair = at + 2 * width * g;
                        *sum = word(pair).mul_add(qx, word(pair + width).mul_add(xs, *sum));
                    }
                }
            }
            partial[1..]
                .iter()
                .fold(partial[0], |total, value| total + value)
        })
        .collect()
}

/// **One chunk's term of the read split by branch** (`branch_chunk_term` in `stream.metal`): the eight columns of `row`
/// from `column` (a multiple of eight, inside one scale group) in the affine resident layout of `setting` (rows in groups
/// of 32), against `x` (their eight activations): `acc` one `fma` chain from +0.0 over the activations against their
/// codes in column order, `xs` the activations added one after another from +0.0, and the term
/// `fma(scale, acc, xs · bias)`.
fn branch_chunk_term(
    weights: &[u8],
    setting: tenta_execution_artifact::AffineResident,
    steps: usize,
    (row, column): (usize, usize),
    x: &[f32],
) -> f32 {
    let bits = setting.bits() as usize;
    let width = setting.header().width();
    let at = (((row >> 5) * steps + column / 128) * 32 + (row & 31)) * setting.step_bytes();
    let chunk = (column % 128) / 8;
    let from = at + setting.header_bytes() + ((chunk % 2) * 8 + chunk / 2) * bits;
    let packed = weights[from..from + bits]
        .iter()
        .rev()
        .fold(0_u64, |value, byte| value << 8 | u64::from(*byte));
    let mask = (1_u64 << bits) - 1;
    let (mut acc, mut xs) = (0.0_f32, 0.0_f32);
    for (j, value) in x[..8].iter().enumerate() {
        acc = value.mul_add(((packed >> (j * bits)) & mask) as f32, acc);
        xs += value;
    }
    let pair = at + 2 * width * ((column % 128) / setting.group());
    let word = |at: usize| affine_header_value(setting, &weights[at..at + width]);
    word(pair).mul_add(acc, xs * word(pair + width))
}

/// **One row's sum over the chunks of eight of its columns from `first`, `chunks` of them, as 32 lanes take them**:
/// lane `l` adds the terms ([`branch_chunk_term`]) of the chunks `l, l + 32, l + 64, ...` in increasing order from +0.0,
/// and the lanes meet by the xor tree 16, 8, 4, 2, 1 (lane 0's value). `x` holds the row's activations from column zero.
fn lanes_met(
    weights: &[u8],
    setting: tenta_execution_artifact::AffineResident,
    steps: usize,
    (row, first, chunks): (usize, usize, usize),
    x: &[f32],
) -> f32 {
    let mut lanes = [0.0_f32; 32];
    for (lane, sum) in lanes.iter_mut().enumerate() {
        for chunk in (lane..chunks).step_by(32) {
            let column = first + 8 * chunk;
            *sum += branch_chunk_term(
                weights,
                setting,
                steps,
                (row, column),
                &x[column..column + 8],
            );
        }
    }
    for distance in [16, 8, 4, 2, 1] {
        let before = lanes;
        for (lane, value) in lanes.iter_mut().enumerate() {
            *value += before[lane ^ distance];
        }
    }
    lanes[0]
}

/// **The definition of a lone decode row's `[down | inject]` product split by branch** (`stream_read_down_by_branch_affine`,
/// the ADR-0050 amendment of 2026-12-12): `weights` `rows × (branches · hidden)` in the affine resident layout of
/// `setting`, against the normed row `normed`. Branch `b`'s sum of a row takes the chunks of eight of its columns
/// `[b · hidden, (b + 1) · hidden)` as [`lanes_met`] takes them. The branch sums meet in branch order from the first: the
/// row's product.
pub(crate) fn branch_read_down_oracle(
    weights: &[u8],
    rows: usize,
    (branches, hidden): (usize, usize),
    setting: tenta_execution_artifact::AffineResident,
    normed: &[f32],
) -> Vec<f32> {
    let steps = branches * hidden / 128;
    (0..rows)
        .map(|row| {
            let sums: Vec<f32> = (0..branches)
                .map(|b| {
                    lanes_met(
                        weights,
                        setting,
                        steps,
                        (row, b * hidden, hidden / 8),
                        normed,
                    )
                })
                .collect();
            sums[1..].iter().fold(sums[0], |total, value| total + value)
        })
        .collect()
}

/// **The definition of a lone decode row's routed and shared expert products in MLX's `qmv` order**
/// (`stream_lone_route_gate_up_affine`, `stream_lone_down_combine_affine`; the ADR-0050 amendment of 2026-12-12,
/// decision 3): `weights` `rows × columns` in the affine resident layout of `setting`, against the row `x`. A row's
/// product is its chunks of eight columns as [`lanes_met`] takes them: lane `l` adds the terms of the chunks
/// `l, l + 32, ...` from +0.0, the lanes met by the xor tree.
pub(crate) fn lone_qmv_oracle(
    weights: &[u8],
    rows: usize,
    columns: usize,
    setting: tenta_execution_artifact::AffineResident,
    x: &[f32],
) -> Vec<f32> {
    (0..rows)
        .map(|row| lanes_met(weights, setting, columns / 128, (row, 0, columns / 8), x))
        .collect()
}

/// **The definition of a lone decode row's router logits in MLX's one-row `gemv` order** (`stream_lone_route_logits_f32`,
/// the ADR-0050 amendment of 2026-12-12, decision 3): `router` `experts × hidden` `f32` rows, then the shared expert's
/// gate row `shared_gate`, each against `x`. Lane `l` (of 32) folds the columns `128 i + 4 l + t` (i ascending, then
/// t = 0 to 3) into one `fma` chain from +0.0, `weight · x` onto the chain, and the lanes meet by the xor tree
/// 16, 8, 4, 2, 1 (lane 0's value). `experts + 1` logits.
pub(crate) fn lone_route_logits_oracle(
    router: &[f32],
    shared_gate: &[f32],
    (experts, hidden): (usize, usize),
    x: &[f32],
) -> Vec<f32> {
    (0..=experts)
        .map(|e| {
            let w = if e < experts {
                &router[e * hidden..(e + 1) * hidden]
            } else {
                &shared_gate[..hidden]
            };
            let mut lanes = [0.0_f32; 32];
            for (lane, acc) in lanes.iter_mut().enumerate() {
                for i in 0..hidden / 128 {
                    for t in 0..4 {
                        let column = 128 * i + 4 * lane + t;
                        *acc = w[column].mul_add(x[column], *acc);
                    }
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

/// **The definition of a lone decode row's `up` product in the read split by branch** (`stream_read_up_by_branch_affine`,
/// the ADR-0050 amendment of 2026-12-12): `weights` `rows × columns` in the affine resident layout of `setting`, against
/// the mix's activations `low`: a row's product is the terms ([`branch_chunk_term`]) of its chunks of eight columns
/// added in increasing order from +0.0.
pub(crate) fn branch_read_up_oracle(
    weights: &[u8],
    rows: usize,
    columns: usize,
    setting: tenta_execution_artifact::AffineResident,
    low: &[f32],
) -> Vec<f32> {
    let steps = columns / 128;
    (0..rows)
        .map(|row| {
            (0..columns / 8).fold(0.0_f32, |total, chunk| {
                total
                    + branch_chunk_term(
                        weights,
                        setting,
                        steps,
                        (row, 8 * chunk),
                        &low[8 * chunk..8 * chunk + 8],
                    )
            })
        })
        .collect()
}

/// **A header value of an affine step as `f32`**: `bytes` one scale or bias in `setting`'s header width, widened
/// exactly (an `f32` as stored, a `BF16` as the top half of an `f32`, an `F16` by its own value).
pub(crate) fn affine_header_value(
    setting: tenta_execution_artifact::AffineResident,
    bytes: &[u8],
) -> f32 {
    let bits = bytes
        .iter()
        .rev()
        .fold(0_u32, |value, byte| value << 8 | u32::from(*byte));
    setting.header().value(bits)
}

/// **Writes group `g`'s `(scale, bias)` into the header of the affine step `step`** in `setting`'s header width and
/// answers the two values as a reader widens them: an `f32` as given, a half rounded toward zero (`BF16` its top
/// sixteen bits; `F16` its sign, rebiased exponent and top ten mantissa bits, or below F16's normals its subnormal).
pub(crate) fn write_affine_pair(
    setting: tenta_execution_artifact::AffineResident,
    step: &mut [u8],
    g: usize,
    (scale, bias): (f32, f32),
) -> (f32, f32) {
    let width = setting.header().width();
    let half = |value: f32| -> u16 {
        let bits = value.to_bits();
        match setting.header() {
            tenta_execution_artifact::AffineScaleEncoding::Bf16 => (bits >> 16) as u16,
            _ => {
                let sign = ((bits >> 16) & 0x8000) as u16;
                let exponent = ((bits >> 23) & 0xff) as i32 - 127 + 15;
                assert!(exponent < 31, "{value} is past F16's range");
                if exponent < 1 {
                    // a subnormal F16: the magnitude in units of 2^-24, rounded toward zero
                    sign | (value.abs() * 16_777_216.0) as u16
                } else {
                    sign | ((exponent as u16) << 10) | ((bits >> 13) & 0x3ff) as u16
                }
            }
        }
    };
    let mut kept = [0.0_f32; 2];
    for (at, value) in [scale, bias].into_iter().enumerate() {
        let to = 2 * width * g + width * at;
        if width == 4 {
            step[to..to + 4].copy_from_slice(&value.to_le_bytes());
        } else {
            step[to..to + 2].copy_from_slice(&half(value).to_le_bytes());
        }
        kept[at] = affine_header_value(setting, &step[to..to + width]);
    }
    (kept[0], kept[1])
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

/// **A token row quantised as the W8A8 product's input is** (`quantize_act_q8_blocks`, Q8_0's rule): for each
/// 32-column block, the codes `round(x / d)` within ±127 (`d` the block's largest magnitude over 127, the codes rounded
/// half away from zero by `x · (1 / d)`), the scale kept as `d`'s half, and the block's sum (that scale times the codes'
/// sum).
pub(crate) fn q8_blocks(row: &[f32]) -> (Vec<i8>, Vec<f32>, Vec<f32>) {
    let mut codes = Vec::with_capacity(row.len());
    let (mut scales, mut sums) = (Vec::new(), Vec::new());
    for block in row.chunks(32) {
        let peak = block
            .iter()
            .fold(0.0_f32, |peak, value| peak.max(value.abs()));
        let d = peak / 127.0;
        let inverse = if d == 0.0 { 0.0 } else { 1.0 / d };
        let mut total = 0_i32;
        for value in block {
            let code = (value * inverse).round().clamp(-127.0, 127.0) as i8;
            total += i32::from(code);
            codes.push(code);
        }
        let stored = fp16_to_f32(f32_to_fp16(d));
        scales.push(stored);
        sums.push(stored * total as f32);
    }
    (codes, scales, sums)
}

/// Where block `b` of `row` starts in a plane of `blocks_per_row` blocks a row (`block_offset` of `kernels.metal`):
/// row-major at `shift` zero, else rows interleaved in groups of `1 << shift`.
fn block_offset(
    row: usize,
    b: usize,
    blocks_per_row: usize,
    block_bytes: usize,
    shift: u32,
) -> usize {
    let per_group = 1_usize << shift;
    ((row >> shift) * blocks_per_row + b) * per_group * block_bytes
        + (row & (per_group - 1)) * block_bytes
}

/// **One weight row's 32-column blocks as the W8A8 block product reads them**: each block's 32 integer codes, its
/// scales (`Q6_K`: one a sixteen; every other format one, written twice) and its bias, the formulas of `i8_stage`.
pub(crate) fn i8_weight_blocks(
    format: crate::shape::BlockFormat,
    weights: &[u8],
    row: usize,
    columns: usize,
    shift: u32,
) -> Vec<([i8; 32], [f32; 2], f32)> {
    use crate::shape::BlockFormat;
    let half = |at: usize| fp16_to_f32(u16::from_le_bytes([weights[at], weights[at + 1]]));
    let word = |at: usize| f32::from_le_bytes(weights[at..at + 4].try_into().expect("four bytes"));
    (0..columns / 32)
        .map(|block| {
            let k = block * 32;
            let mut codes = [0_i8; 32];
            match format {
                BlockFormat::Affine(setting) => {
                    let (bits, group) = (setting.bits() as usize, setting.group());
                    let header = 8 * (128 / group);
                    let at = block_offset(row, k / 128, columns / 128, header + 16 * bits, shift);
                    let within = k % 128;
                    let pair = 2 * (within / group);
                    let offset = if bits == 8 { 128 } else { 0 };
                    for c in 0..4 {
                        let chunk = within / 8 + c;
                        let from = at + header + ((chunk % 2) * 8 + chunk / 2) * bits;
                        let packed = weights[from..from + bits]
                            .iter()
                            .rev()
                            .fold(0_u64, |value, byte| value << 8 | u64::from(*byte));
                        for j in 0..8 {
                            let code = (packed >> (j * bits)) & ((1 << bits) - 1);
                            codes[c * 8 + j] = (code as i32 - offset) as i8;
                        }
                    }
                    let scale = word(at + 4 * pair);
                    (
                        codes,
                        [scale; 2],
                        scale.mul_add(offset as f32, word(at + 4 * pair + 4)),
                    )
                }
                BlockFormat::Q40 => {
                    let at = block_offset(row, k / 256, columns / 256, 144, shift)
                        + 18 * ((k % 256) / 32);
                    for i in 0..16 {
                        let byte = weights[at + 2 + i];
                        codes[i] = (i32::from(byte & 15) - 8) as i8;
                        codes[16 + i] = (i32::from(byte >> 4) - 8) as i8;
                    }
                    let d = half(at);
                    (codes, [d; 2], 0.0)
                }
                BlockFormat::Q4K => {
                    let at = block_offset(row, k / 256, columns / 256, 144, shift);
                    let sub = (k % 256) / 32;
                    let packed = &weights[at + 4..at + 16];
                    let (scale, min) = if sub < 4 {
                        (packed[sub] & 63, packed[sub + 4] & 63)
                    } else {
                        (
                            (packed[sub + 4] & 15) | ((packed[sub - 4] >> 6) << 4),
                            (packed[sub + 4] >> 4) | ((packed[sub] >> 6) << 4),
                        )
                    };
                    let quants = at + 16 + 32 * (sub / 2);
                    for (i, code) in codes.iter_mut().enumerate() {
                        *code = ((weights[quants + i] >> (4 * (sub % 2))) & 15) as i8;
                    }
                    let s = half(at) * f32::from(scale);
                    (codes, [s; 2], -half(at + 2) * f32::from(min))
                }
                BlockFormat::Q6K => {
                    let at = block_offset(row, k / 256, columns / 256, 210, shift);
                    let offset = k % 256;
                    let (h, quarter) = (offset / 128, (offset % 128) / 32);
                    let low = at + 64 * h + (quarter % 2) * 32;
                    let high = at + 128 + 32 * h;
                    for (i, code) in codes.iter_mut().enumerate() {
                        let nibble = if quarter < 2 {
                            weights[low + i] & 15
                        } else {
                            weights[low + i] >> 4
                        };
                        let top = ((weights[high + i] >> (2 * quarter)) & 3) << 4;
                        *code = (i32::from(nibble | top) - 32) as i8;
                    }
                    let d = half(at + 208);
                    let sixteen = |s: usize| d * f32::from(weights[at + 192 + s] as i8);
                    (
                        codes,
                        [
                            sixteen(8 * h + 2 * quarter),
                            sixteen(8 * h + 2 * quarter + 1),
                        ],
                        0.0,
                    )
                }
                other => panic!("{other:?} has no W8A8 block product"),
            }
        })
        .collect()
}

/// **The W8A8 block product's definition** (`i8_block_gemm`), `[token][row]`: for each block in K order, the exact
/// integer sum of the token's codes against the row's (each sixteen of a `Q6_K` block its own sum), scaled into the
/// `f32` sum by `fma(sum, token scale · row scale, acc)`, then a biased format's `fma(bias, token block sum, acc)`.
pub(crate) fn i8_block_product(
    format: crate::shape::BlockFormat,
    weights: &[u8],
    (rows, columns, shift): (usize, usize, u32),
    input: &[f32],
) -> Vec<f32> {
    let biased = matches!(
        format,
        crate::shape::BlockFormat::Q4K | crate::shape::BlockFormat::Affine(_)
    );
    let sixteens = matches!(format, crate::shape::BlockFormat::Q6K);
    let tokens: Vec<_> = input.chunks(columns).map(q8_blocks).collect();
    let mut output = vec![0.0_f32; tokens.len() * rows];
    for row in 0..rows {
        let blocks = i8_weight_blocks(format, weights, row, columns, shift);
        for (token, (codes, scales, sums)) in tokens.iter().enumerate() {
            let mut acc = 0.0_f32;
            for (b, (weight, row_scales, bias)) in blocks.iter().enumerate() {
                let x = &codes[b * 32..b * 32 + 32];
                let dot = |range: std::ops::Range<usize>| -> i32 {
                    range.map(|i| i32::from(x[i]) * i32::from(weight[i])).sum()
                };
                if sixteens {
                    acc = (dot(0..16) as f32).mul_add(scales[b] * row_scales[0], acc);
                    acc = (dot(16..32) as f32).mul_add(scales[b] * row_scales[1], acc);
                } else {
                    acc = (dot(0..32) as f32).mul_add(scales[b] * row_scales[0], acc);
                }
                if biased {
                    acc = bias.mul_add(sums[b], acc);
                }
            }
            output[token * rows + row] = acc;
        }
    }
    output
}

/// **The definition `top_candidates_f32` answers bit for bit**: each row's [`SELECTOR_TOP_K`] largest logits and the
/// vocabulary indices they name, largest first, the lower index first among equals, a NaN and negative infinity never
/// chosen, a slot nothing fills index 0 and negative infinity.
pub(crate) fn top_candidates(
    logits: &[f32],
    vocabulary: usize,
    rows: usize,
) -> (Vec<u32>, Vec<f32>) {
    let mut indices = Vec::with_capacity(rows * SELECTOR_TOP_K);
    let mut values = Vec::with_capacity(rows * SELECTOR_TOP_K);
    for row in logits.chunks_exact(vocabulary).take(rows) {
        let mut best = [(f32::NEG_INFINITY, 0_u32); SELECTOR_TOP_K];
        for (index, value) in row.iter().enumerate() {
            let mut at = SELECTOR_TOP_K;
            while at > 0 && *value > best[at - 1].0 {
                at -= 1;
            }
            if at < SELECTOR_TOP_K {
                best[at..].rotate_right(1);
                best[at] = (*value, index as u32);
            }
        }
        indices.extend(best.map(|(_, index)| index));
        values.extend(best.map(|(value, _)| value));
    }
    (indices, values)
}
