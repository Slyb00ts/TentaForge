// =============================================================================
// File: gemma4_fp8_prompt_device_tests.rs
// Description: The Q4_0 prompt product on the eight-bit matrix instruction on the card (Gemma 4 31B's FP8 prompt mode, ADR-0016 amendment of 2026-12-07): every row of a 256-token tile held to the host's definition of the block-scaled sum over the E4M3 codes the quantization wrote, the row-major and the interleaved layouts held to the same bits, a token's row held to its bits whatever the tile's other tokens hold, and the product held to the exact half-precision product within the eight-bit activations' error. Opens /dev/kfd on card 0 and is ignored by the gate.
// Example: cargo test --release -p tenta-backend-amd --features amd --lib gemma4_fp8_prompt_device -- --ignored --nocapture --test-threads=1
// =============================================================================

use super::gemma4::{dense_entry, q4_0_w4a8_dispatch, q4_0_w4a8_parts, q4_0_w4a8_split_bytes};
use super::product::{Product, matrix_product};
use super::program::{Dispatch, Program};
use super::qwen::{half_arguments, sliced_workgroups};
use super::resident::{Kind, Plane, kernel_block_bytes};
use super::schedule::W4A8_QUANTIZE_PARTS;
use super::whisper_runner::WhisperRunner;
use crate::emitter::gemma4_program::Gemma4Kernel;
use crate::memory::{MemoryBuffer, MemoryKind};
use crate::submit::NativeContext;

const TOKENS: usize = 256;
const BLOCK: usize = 18;
const STEP: usize = 144;

fn card() -> NativeContext {
    NativeContext::open(crate::discovery::Device::First).expect("card 0")
}

fn buffer(context: &NativeContext, bytes: &[u8]) -> MemoryBuffer {
    let size = (bytes.len() as u64).max(4).next_multiple_of(4096);
    let mut buffer =
        MemoryBuffer::allocate(context, size, MemoryKind::DeviceData).expect("a buffer");
    buffer.zero().expect("zeroed");
    buffer.write(0, bytes).expect("written");
    buffer
}

fn floats(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

struct Xorshift(u64);

impl Xorshift {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    /// A value in `[-1, 1)`.
    fn unit(&mut self) -> f32 {
        ((self.next() >> 40) as f32 / (1_u64 << 23) as f32) - 1.0
    }
}

/// **A `Q4_0` plane, row major**: every block's scale a normal half-precision number of either sign between 2^-10 and
/// 2^-4 (one row's scales all subnormal), its codes uniform.
fn plane(rows: usize, columns: usize, seed: u64) -> Vec<u8> {
    let mut random = Xorshift(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1);
    let mut bytes = Vec::with_capacity(rows * columns / 32 * BLOCK);
    for row in 0..rows {
        for _ in 0..columns / 32 {
            let bits = random.next();
            let scale: u16 = if row == 5 {
                (bits & 0x3ff) as u16 | 1
            } else {
                (((5 + bits % 7) as u16) << 10) | ((bits >> 8) & 0x3ff) as u16
            } | if bits >> 20 & 1 == 1 { 0x8000 } else { 0 };
            bytes.extend_from_slice(&scale.to_le_bytes());
            for _ in 0..16 {
                bytes.push((random.next() >> 32) as u8);
            }
        }
    }
    bytes
}

/// The plane laid out in groups of 32 rows that hold each 256-value step together (the resident layout).
fn interleaved(row_major: &[u8], rows: usize, columns: usize) -> Vec<u8> {
    let steps = columns / 256;
    let mut out = vec![0; row_major.len()];
    for row in 0..rows {
        for step in 0..steps {
            let from = (row * steps + step) * STEP;
            let to = (row / 32) * steps * STEP * 32 + step * STEP * 32 + (row % 32) * STEP;
            out[to..to + STEP].copy_from_slice(&row_major[from..from + STEP]);
        }
    }
    out
}

/// Hidden rows: most small, a few large, signs mixed, a block of zeros and one of subnormal magnitudes a row.
fn activations(tokens: usize, k: usize, seed: u64) -> Vec<f32> {
    let mut random = Xorshift(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1);
    let mut values: Vec<f32> = (0..tokens * k)
        .map(|_| {
            let large = random.next() & 0xff == 7;
            random.unit() * if large { 40.0 } else { 0.8 }
        })
        .collect();
    for row in values.chunks_exact_mut(k) {
        row[32..64].fill(0.0);
        for (index, value) in row[160..192].iter_mut().enumerate() {
            *value = f32::from_bits(0x0000_1000 + index as u32);
        }
    }
    values
}

fn f16_value(bits: u16) -> f32 {
    let sign = if bits & 0x8000 == 0 { 1.0 } else { -1.0 };
    let exponent = i32::from((bits >> 10) & 31);
    let mantissa = f32::from(bits & 1023);
    if exponent == 0 {
        sign * mantissa * 2.0_f32.powi(-24)
    } else {
        sign * (1.0 + mantissa / 1024.0) * 2.0_f32.powi(exponent - 15)
    }
}

fn e4m3(code: u8) -> f64 {
    let sign = if code & 0x80 == 0 { 1.0 } else { -1.0 };
    let exponent = i32::from((code >> 3) & 15);
    let mantissa = f64::from(code & 7);
    if exponent == 0 {
        sign * mantissa / 8.0 * 2.0_f64.powi(-6)
    } else {
        sign * (1.0 + mantissa / 8.0) * 2.0_f64.powi(exponent - 7)
    }
}

/// The E4M3 code of token `t`'s contraction value `c` in the eight-bit tile: sixteen-token groups of `steps · 16`
/// tiles of 256 bytes, a lane `16 · (c % 16 / 8) + t % 16` holding its eight values in contraction order.
fn code_of(codes: &[u8], steps: usize, t: usize, c: usize) -> u8 {
    let tile = (t / 16) * steps * 16 + c / 16;
    let lane = (c % 16 / 8) * 16 + t % 16;
    codes[tile * 256 + lane * 8 + c % 8]
}

/// **The definition**: `s_t · Σ_p acc_p`, the parts added in part order, `acc_p = Σ_b fma(W_b, f32(d_b), ·)` over the
/// part's blocks in contraction order from zero (part `p` of `P` starting at step `steps · p / P`, `P` the plane's
/// split, [`q4_0_w4a8_parts`]), `W_b` the block's 32 products summed exactly (in `f64`, then one rounding: each product
/// has at most eight significant bits).
fn reference(codes: &[u8], scales: &[f32], plane: &[u8], rows: usize, k: usize) -> Vec<f32> {
    let steps = k / 256;
    let parts = q4_0_w4a8_parts(rows, steps);
    let part_of = |block: usize| {
        (0..parts)
            .rev()
            .find(|p| steps * p / parts <= block / 8)
            .expect("a part")
    };
    let mut out = vec![0.0_f32; TOKENS * rows];
    for t in 0..TOKENS {
        for r in 0..rows {
            let row = &plane[r * k / 32 * BLOCK..(r + 1) * k / 32 * BLOCK];
            let mut sums = vec![0.0_f32; parts];
            for (b, block) in row.as_chunks::<BLOCK>().0.iter().enumerate() {
                let acc = &mut sums[part_of(b)];
                let d = f16_value(u16::from_le_bytes([block[0], block[1]]));
                let mut sum = 0.0_f64;
                for (i, byte) in block[2..].iter().enumerate() {
                    let low = f64::from(i32::from(byte & 15) - 8);
                    let high = f64::from(i32::from(byte >> 4) - 8);
                    sum += e4m3(code_of(codes, steps, t, 32 * b + i)) * low;
                    sum += e4m3(code_of(codes, steps, t, 32 * b + 16 + i)) * high;
                }
                *acc = (sum as f32).mul_add(d, *acc);
            }
            let total = sums[1..].iter().fold(sums[0], |total, part| total + part);
            out[t * rows + r] = total * scales[t];
        }
    }
    out
}

fn push(runner: &mut WhisperRunner<Gemma4Kernel>, dispatch: &Dispatch) {
    let (kernel, block) = dense_entry(dispatch).expect("an entry of the runner");
    runner
        .push(kernel, dispatch.workgroups, &block)
        .expect("pushed");
}

/// What one pass of the road returns: the product, the exact product, the codes and the token scales.
struct Pass {
    product: Vec<f32>,
    exact: Vec<f32>,
    codes: Vec<u8>,
    scales: Vec<f32>,
}

/// **The FP8 prompt road on the card**: the half tile, the quantization's two halves, the eight-bit product over the
/// plane at `group_shift`, and the exact `Q4_0` product beside it.
#[allow(clippy::too_many_arguments)]
fn run(
    context: &NativeContext,
    runner: &mut WhisperRunner<Gemma4Kernel>,
    weights: &MemoryBuffer,
    group_shift: u32,
    values: &[f32],
    rows: usize,
    k: usize,
) -> Pass {
    let steps = k / 256;
    let input = buffer(context, &floats(values));
    let tile = buffer(context, &vec![0; TOKENS * k * 2]);
    let codes = buffer(context, &vec![0; TOKENS * k]);
    let scales = buffer(context, &vec![0; TOKENS * 4]);
    let maxima = buffer(context, &vec![0; TOKENS * W4A8_QUANTIZE_PARTS * 4]);
    let out = buffer(context, &floats(&vec![f32::NAN; TOKENS * rows]));
    let exact = buffer(context, &floats(&vec![f32::NAN; TOKENS * rows]));
    let parts = W4A8_QUANTIZE_PARTS;
    let workgroups = (TOKENS / 16 * parts) as u32;
    let mut plane = Plane::row_major(0, rows, k, Kind::Q40, kernel_block_bytes(Kind::Q40));
    plane.group_shift = group_shift;
    // the split's region, its counters zero, as the engine cuts it
    let split = q4_0_w4a8_split_bytes(rows, steps);
    let mut region =
        MemoryBuffer::allocate(context, split.max(4096) as u64, MemoryKind::DeviceData)
            .expect("the split region");
    region.zero().expect("zeroed");
    let dispatches = [
        Dispatch {
            program: Program::PrefillHalf,
            workgroups: sliced_workgroups(k, TOKENS),
            barrier: true,
            arguments: half_arguments(tile.va(), input.va(), k),
        },
        Dispatch {
            program: Program::MxActivationFp8Maximum,
            barrier: true,
            workgroups,
            arguments: vec![
                (0, tile.va()),
                (8, maxima.va()),
                (24, steps as u64),
                (28, parts as u64),
            ],
        },
        Dispatch {
            program: Program::MxActivationFp8,
            barrier: true,
            workgroups,
            arguments: vec![
                (0, tile.va()),
                (8, codes.va()),
                (16, scales.va()),
                (24, steps as u64),
                (28, parts as u64),
                (32, maxima.va()),
            ],
        },
        q4_0_w4a8_dispatch(
            plane,
            weights.va(),
            out.va(),
            (codes.va(), scales.va()),
            Some(&region),
        )
        .expect("a whole tile"),
        matrix_product(Product {
            plane,
            weights: weights.va(),
            scales: 0,
            output: exact.va(),
            activation: tile.va(),
            tokens: TOKENS,
            residual: 0,
            accumulate: false,
            narrow_long: false,
        })
        .expect("a whole tile"),
    ];
    for dispatch in &dispatches {
        push(runner, dispatch);
    }
    runner.flush().expect("ran");
    let mut code_bytes = vec![0; TOKENS * k];
    codes.read(0, &mut code_bytes).expect("codes");
    Pass {
        product: out.read_f32(0, TOKENS * rows).expect("read"),
        exact: exact.read_f32(0, TOKENS * rows).expect("read"),
        codes: code_bytes,
        scales: scales.read_f32(0, TOKENS).expect("scales"),
    }
}

/// The largest difference over the largest magnitude of `want`, each token's row on its own scale.
fn worst_relative(got: &[f32], want: &[f32], rows: usize) -> f64 {
    got.chunks_exact(rows)
        .zip(want.chunks_exact(rows))
        .map(|(got, want)| {
            let largest = want.iter().fold(0.0_f64, |m, v| m.max(f64::from(v.abs())));
            got.iter()
                .zip(want)
                .map(|(g, w)| (f64::from(*g) - f64::from(*w)).abs())
                .fold(0.0, f64::max)
                / largest.max(f64::MIN_POSITIVE)
        })
        .fold(0.0, f64::max)
}

/// **Every row of the tile answers the definition within 2^-20 of its token's largest value**, over a plane of two
/// 128-row groups at 1,024 columns (four steps, every slab and the step's back edge), row major and interleaved in
/// groups of 32 with the same bits, and within 6 % of the exact half-precision product (E4M3's 2^-4 a value);
/// every value is finite.
///
/// **Mutations caught.** A table byte of the centred nibbles swapped moves rows by far more than the bound; the odd
/// block's realignment taken for the even's reads a scale from the codes; the token scale left out fails the exact
/// comparison; the interleaved stride read row major fails the layouts' equality.
#[test]
#[ignore = "opens /dev/kfd"]
fn the_q4_0_eight_bit_product_answers_the_definition_in_both_layouts() {
    const ROWS: usize = 256;
    const K: usize = 1024;
    let context = card();
    let mut runner = WhisperRunner::<Gemma4Kernel>::open(&context).expect("the runner");
    let row_major = plane(ROWS, K, 3);
    let values = activations(TOKENS, K, 11);
    let flat = buffer(&context, &row_major);
    let grouped = buffer(&context, &interleaved(&row_major, ROWS, K));
    let first = run(&context, &mut runner, &flat, 0, &values, ROWS, K);
    let second = run(&context, &mut runner, &grouped, 5, &values, ROWS, K);
    assert!(
        first.product.iter().all(|value| value.is_finite()),
        "a value not finite"
    );
    let want = reference(&first.codes, &first.scales, &row_major, ROWS, K);
    let definition = worst_relative(&first.product, &want, ROWS);
    let exact = worst_relative(&first.product, &first.exact, ROWS);
    println!("q4_0 w4a8: definition {definition:.3e}, exact {exact:.3e}");
    assert!(definition <= 1.0 / f64::from(1 << 20), "{definition}");
    assert!(exact <= 0.06, "{exact}");
    assert_eq!(
        first
            .product
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        second
            .product
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        "the interleaved layout answers other bits"
    );
}

/// **A token's row is the same bits whatever the tile's other tokens hold** (the batch rule): the tile's tokens
/// 0, 37, 128 and 255 kept, every other token replaced (once by other values, once by values a thousand times
/// larger), and the kept rows' bits compared.
///
/// **Mutation caught.** A scale read from the wave's first token instead of each lane's own moves the kept rows.
#[test]
#[ignore = "opens /dev/kfd"]
fn a_tokens_row_is_the_same_bits_beside_any_other_tokens() {
    const ROWS: usize = 384;
    const K: usize = 512;
    const KEPT: [usize; 4] = [0, 37, 128, 255];
    let context = card();
    let mut runner = WhisperRunner::<Gemma4Kernel>::open(&context).expect("the runner");
    let weights = buffer(&context, &interleaved(&plane(ROWS, K, 7), ROWS, K));
    let base = activations(TOKENS, K, 21);
    let alone = run(&context, &mut runner, &weights, 5, &base, ROWS, K);
    for (seed, factor) in [(22, 1.0_f32), (23, 1000.0)] {
        let mut mixed: Vec<f32> = activations(TOKENS, K, seed)
            .into_iter()
            .map(|value| value * factor)
            .collect();
        for &t in &KEPT {
            mixed[t * K..(t + 1) * K].copy_from_slice(&base[t * K..(t + 1) * K]);
        }
        let batch = run(&context, &mut runner, &weights, 5, &mixed, ROWS, K);
        for &t in &KEPT {
            let row = |pass: &Pass| -> Vec<u32> {
                pass.product[t * ROWS..(t + 1) * ROWS]
                    .iter()
                    .map(|v| v.to_bits())
                    .collect()
            };
            assert_eq!(row(&alone), row(&batch), "token {t} beside seed {seed}");
        }
    }
}
