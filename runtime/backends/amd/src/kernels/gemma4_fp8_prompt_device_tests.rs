// =============================================================================
// File: gemma4_fp8_prompt_device_tests.rs
// Description: The Q4_0 prompt product on the eight-bit matrix instruction on the card (Gemma 4 31B's FP8 prompt mode, ADR-0016 amendment of 2026-12-07): every row of a 256-token tile held to the host's definition of the block-scaled sum over the E4M3 codes the quantization wrote, the row-major and the interleaved layouts held to the same bits, a token's row held to its bits whatever the tile's other tokens hold, and the product held to the exact half-precision product within the eight-bit activations' error. Opens /dev/kfd on card 0 and is ignored by the gate.
// Example: cargo test --release -p tenta-backend-amd --features amd --lib gemma4_fp8_prompt_device -- --ignored --nocapture --test-threads=1
// =============================================================================

use super::gemma4::{dense_entry, q4_0_w4a8_dispatch, q4_0_w4a8_parts, q4_0_w4a8_split_bytes};
use super::product::{Product, matrix_product};
use super::program::{Dispatch, Program};
use super::qwen::{half_arguments, sliced_workgroups};
use super::resident::{Kind, Plane, kernel_block_bytes, row_major};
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
    let split = q4_0_w4a8_split_bytes(rows, steps, TOKENS);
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
            TOKENS,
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

/// **An MXFP4 plane, row major**: each 256-value step's eight E8M0 block scales between 2^-9 and 2^-3, its 128 bytes of
/// E2M1 codes uniform (both zeros and every magnitude of either sign).
fn mxfp4_plane(rows: usize, columns: usize, seed: u64) -> Vec<u8> {
    let mut random = Xorshift(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1);
    let mut bytes = Vec::with_capacity(rows * columns / 256 * 136);
    for _ in 0..rows * columns / 256 {
        for _ in 0..8 {
            bytes.push(118 + (random.next() % 7) as u8);
        }
        for _ in 0..128 {
            bytes.push((random.next() >> 32) as u8);
        }
    }
    bytes
}

/// **The fused feed-forward answers the two products, the GELU gate's tile and the tile's quantization apart, bit for
/// bit** (Gemma 4's MXFP4 prompt feed-forward on the FP8 prompt products, 2026-12-08): over the 31B's widths (5,376 in,
/// 21,504 features) and a rank's half of them, the W4A8 product's gated mode in its GELU-tanh form and `HalfFp8` write
/// the down product's E4M3 codes and token scales the separate road writes (the gate's and the up's W4A8 products into
/// binary32 rows, `GeluGate` with its tile, `MxActivationFp8Maximum` and `MxActivationFp8`), every token of the wave;
/// one token's input holds a NaN, whose codes and scale are NaN on both roads (its scale's payload may differ: the
/// gated maxima meet by an atomic unsigned maximum).
///
/// **Mutations caught.** A gelu formed by the reciprocal in place of the IEEE division moves codes of most tokens; the
/// gated value's maximum taken before its rounding to half precision moves the scales of tokens whose largest value
/// rounds up; a gate word not read (the SiLU form) moves every code.
#[test]
#[ignore = "opens /dev/kfd"]
fn the_fused_feed_forward_answers_the_products_gate_and_quantization_apart() {
    use super::gemma4::fused_feed_forward;
    use super::product::{w4a8_product, w4a8_references};
    use crate::emitter::gemma4_program::GeluArguments;
    let context = card();
    let mut runner = WhisperRunner::<Gemma4Kernel>::open(&context).expect("the runner");
    for (k, features) in [(5376_usize, 21_504_usize), (5376, 10_752)] {
        let mut input = activations(TOKENS, k, 61);
        input[7 * k + 300] = f32::NAN;
        let (gate_bytes, up_bytes) = (mxfp4_plane(features, k, 62), mxfp4_plane(features, k, 63));
        let (gate_buffer, up_buffer, input_buffer) = (
            buffer(&context, &gate_bytes),
            buffer(&context, &up_bytes),
            buffer(&context, &floats(&input)),
        );
        let gate = row_major(0, features, k, Kind::Mxfp4);
        let up = row_major(0, features, k, Kind::Mxfp4);
        let zeros = |bytes: usize| buffer(&context, &vec![0; bytes]);
        let (references, tile, maxima) = (
            zeros(2 * features),
            zeros(TOKENS * features * 2),
            zeros(TOKENS * W4A8_QUANTIZE_PARTS * 4),
        );
        let half = |plane: Plane, weights: u64, output: u64| {
            matrix_product(Product {
                plane,
                weights,
                scales: 0,
                output,
                activation: tile.va(),
                tokens: TOKENS,
                residual: 0,
                accumulate: false,
                narrow_long: false,
            })
            .expect("a whole tile")
        };
        let (gate_references, up_references) = (references.va(), references.va() + features as u64);
        for (plane, weights, at) in [
            (gate, gate_buffer.va(), gate_references),
            (up, up_buffer.va(), up_references),
        ] {
            push(
                &mut runner,
                &w4a8_references(&half(plane, weights, 0), at).expect("the references"),
            );
        }
        let workgroups = (TOKENS / 16 * W4A8_QUANTIZE_PARTS) as u32;
        let quantize = |source: u64, codes: u64, scales: u64, columns: usize| {
            let (steps, parts) = ((columns / 256) as u64, W4A8_QUANTIZE_PARTS as u64);
            [
                Dispatch {
                    program: Program::MxActivationFp8Maximum,
                    barrier: true,
                    workgroups,
                    arguments: vec![(0, source), (8, maxima.va()), (24, steps), (28, parts)],
                },
                Dispatch {
                    program: Program::MxActivationFp8,
                    barrier: true,
                    workgroups,
                    arguments: vec![
                        (0, source),
                        (8, codes),
                        (16, scales),
                        (24, steps),
                        (28, parts),
                        (32, maxima.va()),
                    ],
                },
            ]
        };
        let input_tile = Dispatch {
            program: Program::PrefillHalf,
            workgroups: sliced_workgroups(k, TOKENS),
            barrier: true,
            arguments: half_arguments(tile.va(), input_buffer.va(), k),
        };
        // apart: the operand, the two products into binary32 rows, the gate with its tile, the tile's quantization
        let (codes_apart, scales_apart) = (zeros(TOKENS * features), zeros(TOKENS * 4));
        let (g, u, gated, gated_tile) = (
            zeros(TOKENS * features * 4),
            zeros(TOKENS * features * 4),
            zeros(TOKENS * features * 4),
            zeros(TOKENS * features * 2),
        );
        push(&mut runner, &input_tile);
        for dispatch in quantize(tile.va(), codes_apart.va(), scales_apart.va(), k) {
            push(&mut runner, &dispatch);
        }
        for (plane, weights, references, out) in [
            (gate, gate_buffer.va(), gate_references, g.va()),
            (up, up_buffer.va(), up_references, u.va()),
        ] {
            let product = w4a8_product(
                &half(plane, weights, out),
                codes_apart.va(),
                scales_apart.va(),
                references,
            )
            .expect("a W4A8 product");
            push(&mut runner, &product);
        }
        let gelu = GeluArguments::new(gated.va(), g.va(), u.va(), (TOKENS * features) as u64)
            .and_then(|args| args.tiling(gated_tile.va(), features as u64))
            .expect("the gate");
        runner
            .push(Gemma4Kernel::GeluGate, gelu.workgroups(), &gelu.kernarg())
            .expect("pushed");
        for dispatch in quantize(
            gated_tile.va(),
            codes_apart.va(),
            scales_apart.va(),
            features,
        ) {
            push(&mut runner, &dispatch);
        }
        // fused: the operand, the gated product and HalfFp8
        let (codes_fused, scales_fused, gated_maxima) = (
            zeros(TOKENS * features),
            zeros(TOKENS * 4),
            zeros(TOKENS * 4),
        );
        push(&mut runner, &input_tile);
        for dispatch in quantize(tile.va(), codes_fused.va(), scales_fused.va(), k) {
            push(&mut runner, &dispatch);
        }
        let fused = fused_feed_forward(
            (gate, gate_buffer.va(), gate_references),
            (up, up_buffer.va(), up_references),
            tile.va(),
            (codes_fused.va(), scales_fused.va()),
            gated_maxima.va(),
            TOKENS,
        )
        .expect("the fused shape");
        for dispatch in &fused {
            push(&mut runner, dispatch);
        }
        runner.flush().expect("ran");
        let read = |buffer: &MemoryBuffer, bytes: usize| {
            let mut out = vec![0_u8; bytes];
            buffer.read(0, &mut out).expect("read");
            out
        };
        let (apart, together) = (
            read(&codes_apart, TOKENS * features),
            read(&codes_fused, TOKENS * features),
        );
        let steps = features / 256;
        let codes_differing: Vec<usize> = (0..TOKENS)
            .map(|t| {
                (0..features)
                    .filter(|c| code_of(&apart, steps, t, *c) != code_of(&together, steps, t, *c))
                    .count()
            })
            .collect();
        let (scales_a, scales_b) = (
            scales_apart.read_f32(0, TOKENS).expect("scales"),
            scales_fused.read_f32(0, TOKENS).expect("scales"),
        );
        let scales_differing: Vec<usize> = (0..TOKENS)
            .filter(|t| {
                let (a, b) = (scales_a[*t], scales_b[*t]);
                !(a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()))
            })
            .collect();
        let codes_total: usize = codes_differing.iter().sum();
        println!(
            "gemma4_fused_feed_forward k={k} features={features} codes_differing={codes_total} \
             scales_differing={scales_differing:?} nan_scale={} {}",
            scales_a[7], scales_b[7]
        );
        assert!(
            scales_a[7].is_nan() && scales_b[7].is_nan(),
            "the NaN token"
        );
        assert_eq!(codes_total, 0, "per token: {codes_differing:?}");
        assert!(scales_differing.is_empty());
    }
}

/// **The norm that writes the FP8 prompt products' operand writes the bits the separate quantization writes**
/// (`NormArguments::quantizing_codes`): for the narrow and the wide norm, over a whole wave of 256 and of 512 tokens,
/// alone, adding into the output with a second norm, and scaled as well, every token's E4M3 codes and scale, the
/// stored rows, the second norm's rows and the half tile are bit for bit those of the same norm with its plain tile
/// followed by `MxActivationFp8Maximum` and `MxActivationFp8`. The rows include a NaN, an infinity, a row of zeros (the
/// scale's floor), a row whose weighted values pass half precision's range, and subnormal halves.
#[test]
#[ignore = "opens /dev/kfd"]
fn the_norm_writes_the_fp8_operand_the_quantization_writes() {
    use super::gemma4::fp8_quantize;
    use crate::emitter::gemma4_program::NormArguments;
    let context = card();
    let mut runner = WhisperRunner::<Gemma4Kernel>::open(&context).expect("the runner");
    for (width, tokens) in [(5376_usize, 256_usize), (5376, 512), (2560, 256)] {
        let mut input = activations(tokens, width, 71 + width as u64);
        input[7 * width + 300] = f32::NAN;
        input[9 * width + 11] = f32::INFINITY;
        input[11 * width..12 * width].fill(0.0);
        input[200 * width + 5] = f32::from_bits(0x7fa0_0001);
        input[200 * width + 4000 % width] = f32::from_bits(0xffc0_0123);
        // (row 13's weighted values pass 65,504 at the weight below: half infinities, an infinite scale)
        input[13 * width + 17] = 40.0;
        let mut residual = activations(tokens, width, 91 + width as u64);
        residual[13 * width + 23] = 50.0;
        let mut weight: Vec<f32> = activations(1, width, 81).iter().map(|w| 1.0 + w).collect();
        weight[17] = 3.0e5;
        let mut second: Vec<f32> = activations(1, width, 82).iter().map(|w| 0.5 + w).collect();
        second[23] = 3.0e5;
        let scale = [0.75_f32];
        let (input_buffer, weight_buffer, second_buffer, scale_buffer) = (
            buffer(&context, &floats(&input)),
            buffer(&context, &floats(&weight)),
            buffer(&context, &floats(&second)),
            buffer(&context, &floats(&scale)),
        );
        let zeros = |bytes: usize| buffer(&context, &vec![0; bytes]);
        let maxima = zeros(tokens * W4A8_QUANTIZE_PARTS * 4);
        let modes: [(bool, bool, bool); 3] = [
            (false, false, false),
            (true, true, false),
            (true, true, true),
        ];
        for (add, then, scaled) in modes {
            // [apart, fused]: the output (the residual where it adds), the second norm's rows, the tile, codes, scales
            let roads: Vec<_> = (0..2)
                .map(|_| {
                    (
                        buffer(&context, &floats(&residual)),
                        zeros(tokens * width * 4),
                        buffer(&context, &vec![0x5a; tokens * width * 2]),
                        buffer(&context, &vec![0xa5; tokens * width]),
                        buffer(&context, &vec![0x77; tokens * 4]),
                    )
                })
                .collect();
            for (fused, (out, normed, tile, codes, scales)) in roads.iter().enumerate() {
                let mut args = NormArguments::new(
                    out.va(),
                    input_buffer.va(),
                    Some(weight_buffer.va()),
                    tokens as u64,
                    width as u64,
                    1e-6,
                )
                .expect("a norm");
                if add {
                    args = args.adding();
                }
                if scaled {
                    args = args.scaled_by(scale_buffer.va());
                }
                if then {
                    args = args
                        .then_norm(Some(second_buffer.va()), normed.va())
                        .expect("a second norm");
                }
                args = args.tiling(tile.va()).expect("a tile");
                if fused == 1 {
                    args = args
                        .quantizing_codes(codes.va(), scales.va())
                        .expect("the codes");
                }
                runner
                    .push(args.kernel(), args.workgroups(), &args.kernarg())
                    .expect("pushed");
                if fused == 0 {
                    for dispatch in fp8_quantize(
                        tile.va(),
                        (maxima.va(), codes.va(), scales.va()),
                        width,
                        tokens,
                    ) {
                        push(&mut runner, &dispatch);
                    }
                }
            }
            runner.flush().expect("ran");
            let read = |buffer: &MemoryBuffer, bytes: usize| {
                let mut out = vec![0_u8; bytes];
                buffer.read(0, &mut out).expect("read");
                out
            };
            let steps = width / 256;
            let (apart, fused) = (&roads[0], &roads[1]);
            let (codes_a, codes_b) = (
                read(&apart.3, tokens * width),
                read(&fused.3, tokens * width),
            );
            let differing: Vec<(usize, usize)> = (0..tokens)
                .map(|t| {
                    let count = (0..width)
                        .filter(|c| {
                            code_of(&codes_a, steps, t, *c) != code_of(&codes_b, steps, t, *c)
                        })
                        .count();
                    (t, count)
                })
                .filter(|(_, count)| *count > 0)
                .collect();
            let (scales_a, scales_b) = (read(&apart.4, tokens * 4), read(&fused.4, tokens * 4));
            let scales_differing: Vec<usize> = (0..tokens)
                .filter(|t| scales_a[4 * t..4 * t + 4] != scales_b[4 * t..4 * t + 4])
                .collect();
            let scale_of = |bytes: &[u8], t: usize| {
                f32::from_le_bytes(bytes[4 * t..4 * t + 4].try_into().expect("a word"))
            };
            println!(
                "gemma4_norm_fp8_codes width={width} tokens={tokens} add={add} then={then} scaled={scaled} \
                 codes_differing={differing:?} scales_differing={scales_differing:?} \
                 nan_row={} inf_row={} zero_row={} wide_row={}",
                scale_of(&scales_b, 7),
                scale_of(&scales_b, 9),
                scale_of(&scales_b, 11),
                scale_of(&scales_b, 13),
            );
            assert!(scale_of(&scales_b, 7).is_nan(), "the NaN row's scale");
            assert!(differing.is_empty(), "codes differ: {differing:?}");
            assert!(
                scales_differing.is_empty(),
                "scales differ: {scales_differing:?}"
            );
            for (name, a, b, bytes) in [
                ("out", &apart.0, &fused.0, tokens * width * 4),
                ("normed", &apart.1, &fused.1, tokens * width * 4),
                ("tile", &apart.2, &fused.2, tokens * width * 2),
            ] {
                assert!(read(a, bytes) == read(b, bytes), "the {name} rows differ");
            }
        }
    }
}

/// **Diagnostic, never a gate figure: the FP8 prompt products of Gemma 4 31B's planes over a 2,048-token prompt, as
/// waves of 256 tokens against waves of 512, 1,024 and 2,048** (the wave-width question of 2026-12-08): wall time of
/// whole submissions on one queue, the best of five, each holding the 2,048 tokens' products of one plane (eight
/// 256-token dispatches, or 2,048 / w dispatches of `w` tokens). The `Q4_0` product's wide waves keep one part (its
/// split slots are a row group's, so a split plane takes one 256-token tile a dispatch today); its 256-token waves run
/// the engine's split.
#[test]
#[ignore = "opens /dev/kfd"]
fn wide_waves_of_the_fp8_prompt_products_diagnostic() {
    use super::gemma4::Q4_0_W4A8_ROWS;
    use super::product::{w4a8_product, w4a8_references};
    use std::time::Instant;
    const PROMPT: usize = 2048;
    let context = card();
    let mut runner = WhisperRunner::<Gemma4Kernel>::open(&context).expect("the runner");
    // the 31B's planes: gate/up, down, the sliding layers' query-key-value, the full layers' output
    let shapes = [
        (21_504_usize, 5376_usize),
        (5376, 21_504),
        (16_384, 5376),
        (5376, 8192),
    ];
    let widest = shapes.iter().map(|(_, k)| *k).max().unwrap_or(0);
    let codes = buffer(&context, &vec![0x38; PROMPT * widest]);
    let scales = buffer(&context, &floats(&vec![1.0 / 64.0; PROMPT]));
    let out = buffer(&context, &vec![0; PROMPT * 21_504 * 4]);
    let mut region = MemoryBuffer::allocate(&context, 64 << 20, MemoryKind::DeviceData)
        .expect("the split region");
    region.zero().expect("zeroed");
    let time = |runner: &mut WhisperRunner<Gemma4Kernel>, plan: &[Dispatch]| -> f64 {
        let mut best = f64::MAX;
        for round in 0..6 {
            let start = Instant::now();
            for dispatch in plan {
                push(runner, dispatch);
            }
            runner.flush().expect("ran");
            if round > 0 {
                best = best.min(start.elapsed().as_secs_f64() * 1e3);
            }
        }
        best
    };
    for (rows, k) in shapes {
        for kind in [Kind::Mxfp4, Kind::Q40] {
            let bytes = match kind {
                Kind::Mxfp4 => mxfp4_plane(rows, k, 71),
                _ => plane(rows, k, 71),
            };
            let weights = buffer(&context, &bytes);
            let dense = row_major(0, rows, k, kind);
            let references = buffer(&context, &vec![0; rows]);
            if kind == Kind::Mxfp4 {
                let half = matrix_product(Product {
                    plane: dense,
                    weights: weights.va(),
                    scales: 0,
                    output: 0,
                    activation: 0,
                    tokens: 256,
                    residual: 0,
                    accumulate: false,
                    narrow_long: false,
                })
                .expect("a tile");
                push(
                    &mut runner,
                    &w4a8_references(&half, references.va()).expect("the references"),
                );
                runner.flush().expect("ran");
            }
            let mut line = format!("wide_waves {kind:?} {rows}x{k}");
            for width in [256_usize, 512, 1024, 2048] {
                let tiles = width / 256;
                let wave = |first: usize, split: bool| -> Dispatch {
                    let output = out.va() + (first * rows * 4) as u64;
                    let codes = codes.va() + (first * k) as u64;
                    let scales = scales.va() + (first * 4) as u64;
                    match kind {
                        Kind::Mxfp4 => {
                            let half = matrix_product(Product {
                                plane: dense,
                                weights: weights.va(),
                                scales: 0,
                                output,
                                activation: 0,
                                tokens: width,
                                residual: 0,
                                accumulate: false,
                                narrow_long: false,
                            })
                            .expect("a tile");
                            w4a8_product(&half, codes, scales, references.va()).expect("W4A8")
                        }
                        _ => {
                            let mut dispatch = q4_0_w4a8_dispatch(
                                dense,
                                weights.va(),
                                output,
                                (codes, scales),
                                Some(&region),
                                256,
                            )
                            .expect("a whole plane");
                            if !split || tiles > 1 {
                                for (at, word) in &mut dispatch.arguments {
                                    match *at {
                                        32 => {
                                            *word = u64::from(tiles.trailing_zeros())
                                                | (((tiles - 1) as u64) << 32);
                                        }
                                        64 => *word = 1 << 24,
                                        _ => {}
                                    }
                                }
                                dispatch.workgroups = (rows / Q4_0_W4A8_ROWS * tiles) as u32;
                            }
                            dispatch
                        }
                    }
                };
                let plan: Vec<Dispatch> = (0..PROMPT / width)
                    .map(|wave_at| wave(wave_at * width, true))
                    .collect();
                let ms = time(&mut runner, &plan);
                line.push_str(&format!(" w{width}={ms:.3}ms"));
                if kind == Kind::Q40 && width == 256 {
                    let plan: Vec<Dispatch> = (0..PROMPT / width)
                        .map(|wave_at| wave(wave_at * width, false))
                        .collect();
                    let ms = time(&mut runner, &plan);
                    line.push_str(&format!(" w256_unsplit={ms:.3}ms"));
                }
            }
            println!("{line}");
        }
    }
}

/// **The narrow planes' 112-row MXFP4 product answers the 128-row product's bits** (2026-12-08): over the 31B's
/// 5,376-row planes (down, a sliding and a full layer's output: 21,504, 8,192 and 16,384 columns), waves of 256 and of
/// 512 tokens, the plane row major and in groups of 32 rows, every output value of [`Gemma4Kernel::Mxfp4W4a8Rows`]
/// over [`mxfp4_w4a8_rows`]'s grid equals [`w4a8_product`]'s bit for bit. The codes are random bytes, one token's all
/// NaN and one token's scale NaN; the rows past the plane's (a guard of NaN) are untouched.
///
/// **Mutation caught.** The workgroup's first row taken at 128 rows a group in place of 112 moves every row past the
/// first workgroup; a wave's tokens taken at 64 a wave in place of 32 moves every token past the first wave.
#[test]
#[ignore = "opens /dev/kfd"]
fn the_narrow_planes_product_answers_the_wide_products_bits() {
    use super::gemma4::{mxfp4_w4a8_rows, mxfp4_w4a8_takes_rows};
    use super::product::{w4a8_product, w4a8_references};
    const ROWS: usize = 5376;
    const MXFP4_STEP: usize = 136;
    const GUARD: usize = 4096;
    let context = card();
    let mut runner = WhisperRunner::<Gemma4Kernel>::open(&context).expect("the runner");
    assert!(mxfp4_w4a8_takes_rows(ROWS));
    let grouped = |row_major: &[u8], columns: usize| -> Vec<u8> {
        let steps = columns / 256;
        let mut out = vec![0; row_major.len()];
        for row in 0..ROWS {
            for step in 0..steps {
                let from = (row * steps + step) * MXFP4_STEP;
                let to = (row / 32) * steps * MXFP4_STEP * 32
                    + step * MXFP4_STEP * 32
                    + (row % 32) * MXFP4_STEP;
                out[to..to + MXFP4_STEP].copy_from_slice(&row_major[from..from + MXFP4_STEP]);
            }
        }
        out
    };
    let mut random = Xorshift(0x5eed_0112);
    for columns in [21_504_usize, 8192, 16_384] {
        let row_major_plane = mxfp4_plane(ROWS, columns, columns as u64);
        for shift in [0_u32, 5] {
            let bytes = if shift == 0 {
                row_major_plane.clone()
            } else {
                grouped(&row_major_plane, columns)
            };
            let weights = buffer(&context, &bytes);
            let mut dense = row_major(0, ROWS, columns, Kind::Mxfp4);
            dense.group_shift = shift;
            let references = buffer(&context, &vec![0; ROWS]);
            for tokens in [256_usize, 512] {
                let mut codes: Vec<u8> = (0..tokens * columns)
                    .map(|_| {
                        let byte = (random.next() >> 24) as u8;
                        if byte & 0x7f == 0x7f { 0x30 } else { byte }
                    })
                    .collect();
                // token 77's codes all NaN (its tile: steps * 16 tiles of 256 bytes a sixteen-token group, a lane's
                // eight bytes a token's), and token 300's scale NaN
                for (at, code) in codes.iter_mut().enumerate() {
                    let tile = at / (columns / 256 * 16 * 256);
                    let lane = at % 256 / 8;
                    if tile * 16 + lane % 16 == 77 {
                        *code = 0x7f;
                    }
                }
                let mut scales: Vec<f32> = (0..tokens)
                    .map(|_| 1.0 / (8.0 + (random.next() % 64) as f32))
                    .collect();
                scales[300 % tokens] = f32::NAN;
                let codes = buffer(&context, &codes);
                let scales = buffer(&context, &floats(&scales));
                let guarded = (tokens * ROWS + GUARD) * 4;
                let wide_out = buffer(&context, &floats(&vec![f32::NAN; guarded / 4]));
                let narrow_out = buffer(&context, &floats(&vec![f32::NAN; guarded / 4]));
                let half = |output: u64| {
                    matrix_product(Product {
                        plane: dense,
                        weights: weights.va(),
                        scales: 0,
                        output,
                        activation: 0,
                        tokens,
                        residual: 0,
                        accumulate: false,
                        narrow_long: false,
                    })
                    .expect("a tile")
                };
                push(
                    &mut runner,
                    &w4a8_references(&half(0), references.va()).expect("the references"),
                );
                let wide = w4a8_product(
                    &half(wide_out.va()),
                    codes.va(),
                    scales.va(),
                    references.va(),
                )
                .expect("W4A8");
                push(&mut runner, &wide);
                let narrow = w4a8_product(
                    &half(narrow_out.va()),
                    codes.va(),
                    scales.va(),
                    references.va(),
                )
                .expect("W4A8");
                let workgroups = mxfp4_w4a8_rows(&narrow).expect("the narrow planes' grid");
                assert_eq!(workgroups as usize, ROWS / 112 * tokens / 256);
                let (_, block) = dense_entry(&narrow).expect("the block");
                runner
                    .push(Gemma4Kernel::Mxfp4W4a8Rows, workgroups, &block)
                    .expect("pushed");
                runner.flush().expect("ran");
                let read = |out: &MemoryBuffer| -> Vec<u32> {
                    out.read_f32(0, guarded / 4)
                        .expect("read")
                        .iter()
                        .map(|value| value.to_bits())
                        .collect()
                };
                let (want, got) = (read(&wide_out), read(&narrow_out));
                let differing = want.iter().zip(&got).filter(|(a, b)| a != b).count();
                let finite = want[..tokens * ROWS]
                    .iter()
                    .filter(|bits| f32::from_bits(**bits).is_finite())
                    .count();
                println!(
                    "narrow_planes columns={columns} shift={shift} tokens={tokens} differing={differing} finite={finite}"
                );
                assert_eq!(differing, 0, "{columns} {shift} {tokens}");
                assert!(finite >= (tokens - 2) * ROWS, "{finite}");
                assert!(
                    got[tokens * ROWS..]
                        .iter()
                        .all(|bits| f32::from_bits(*bits).is_nan()),
                    "a row past the plane written"
                );
            }
        }
    }
}

/// **A GELU gate that names no binary32 output writes the tile it writes with one** (2026-12-08): the engine's prompt
/// and decode products read the tile alone, so its gates store no binary32 row. Over the 31B's feed-forward (21,504
/// features) at 16 and 512 rows, the plain tile and the MXFP4-quantized one, values with a NaN, an infinity and a zero,
/// the tile written with the output at 0 is bit for bit the tile written beside a binary32 output, and that output
/// holds the gate's values (nothing reads them, but the named road is unchanged).
///
/// **Mutation caught.** The store's branch taken on a nonzero output (the wrong condition) leaves the named output
/// unwritten, which the finite count catches.
#[test]
#[ignore = "opens /dev/kfd"]
fn a_gate_with_no_output_writes_the_tile_bit_for_bit() {
    use crate::emitter::gemma4_program::GeluArguments;
    const FEATURES: usize = 21_504;
    let context = card();
    let mut runner = WhisperRunner::<Gemma4Kernel>::open(&context).expect("the runner");
    let mut random = Xorshift(0x9e11);
    for rows in [16_usize, 512] {
        let mut draw = |scale: f32| -> Vec<f32> {
            (0..rows * FEATURES)
                .map(|_| ((random.next() >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * scale)
                .collect()
        };
        let mut gate = draw(8.0);
        let up = draw(4.0);
        gate[3 * FEATURES + 5] = f32::NAN;
        gate[4 * FEATURES + 7] = f32::INFINITY;
        gate[5 * FEATURES + 9] = 0.0;
        let (g, u) = (
            buffer(&context, &floats(&gate)),
            buffer(&context, &floats(&up)),
        );
        for mx in [false, true] {
            let tile_bytes = rows.next_multiple_of(16) * FEATURES * 2;
            let (named_tile, bare_tile) = (
                buffer(&context, &vec![0; tile_bytes]),
                buffer(&context, &vec![0; tile_bytes]),
            );
            let out = buffer(&context, &floats(&vec![f32::NAN; rows * FEATURES]));
            for (output, tile) in [(out.va(), named_tile.va()), (0, bare_tile.va())] {
                let args = GeluArguments::new(output, g.va(), u.va(), (rows * FEATURES) as u64)
                    .and_then(|args| args.tiling(tile, FEATURES as u64))
                    .and_then(|args| if mx { args.quantizing_tile() } else { Ok(args) })
                    .expect("the gate");
                runner
                    .push(Gemma4Kernel::GeluGate, args.workgroups(), &args.kernarg())
                    .expect("pushed");
            }
            runner.flush().expect("ran");
            let read = |buffer: &MemoryBuffer| {
                let mut bytes = vec![0_u8; tile_bytes];
                buffer.read(0, &mut bytes).expect("read");
                bytes
            };
            let (named, bare) = (read(&named_tile), read(&bare_tile));
            let differing = named.iter().zip(&bare).filter(|(a, b)| a != b).count();
            let finite = out
                .read_f32(0, rows * FEATURES)
                .expect("read")
                .iter()
                .filter(|value| value.is_finite())
                .count();
            println!("gate_no_output rows={rows} mx={mx} differing={differing} finite={finite}");
            assert_eq!(differing, 0, "{rows} {mx}");
            assert!(finite >= rows * FEATURES - 2, "{finite}");
        }
    }
}

/// **An MLX release's 4-bit, 64-group affine plane** (`write_affine_resident` over `BF16` pairs, as the producer writes
/// it) and its parts: each row's codes `0..15`, and each group's scale and bias as the layout keeps them (`f32`). The
/// scales are of either sign between 2^-12 and 2^-6, the biases about `-8 s` (MLX's fit centres a group's codes), and
/// one row's groups are a code of zero throughout.
struct AffinePlane {
    bytes: Vec<u8>,
    codes: Vec<u8>,
    scales: Vec<f32>,
    biases: Vec<f32>,
}

fn affine_plane(rows: usize, columns: usize, seed: u64) -> AffinePlane {
    use tenta_execution_artifact::{AffineResident, AffineScaleEncoding, AffineSource};
    let layout = AffineResident::new(4, 64).expect("the setting");
    let mut random = Xorshift(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1);
    let codes: Vec<u8> = (0..rows * columns)
        .map(|index| {
            if index / columns == 9 {
                0
            } else {
                (random.next() >> 40) as u8 & 15
            }
        })
        .collect();
    let words: Vec<u8> = codes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|[low, high]| low | (high << 4))
        .collect();
    let groups = rows * columns / 64;
    let bf16 = |value: f32| ((value.to_bits() >> 16) as u16).to_le_bytes();
    let widen = |bytes: [u8; 2]| f32::from_bits(u32::from(u16::from_le_bytes(bytes)) << 16);
    let (mut scales, mut biases, mut scale_bytes, mut bias_bytes) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for _ in 0..groups {
        let bits = random.next();
        let magnitude =
            2.0_f32.powi(-12 + (bits % 7) as i32) * (1.0 + (bits >> 8 & 0xff) as f32 / 256.0);
        let scale = if bits >> 20 & 1 == 1 {
            -magnitude
        } else {
            magnitude
        };
        let bias = -8.0 * scale + random.unit() * magnitude;
        let (scale, bias) = (bf16(scale), bf16(bias));
        scales.push(widen(scale));
        biases.push(widen(bias));
        scale_bytes.extend(scale);
        bias_bytes.extend(bias);
    }
    let mut bytes = vec![0_u8; layout.tensor_bytes(rows, columns).expect("a whole plane")];
    tenta_execution_artifact::write_affine_resident(
        &AffineSource {
            layout,
            rows,
            columns,
            words: &words,
            scales: &scale_bytes,
            biases: &bias_bytes,
            encoding: AffineScaleEncoding::Bf16,
        },
        &mut bytes,
    )
    .expect("the resident plane");
    AffinePlane {
        bytes,
        codes,
        scales,
        biases,
    }
}

/// **The affine definition**: `s_t · Σ_p acc_p`, the parts added in part order (part `p` of `P` starting at 128-column
/// step `steps · p / P`), `acc_p = fma(A_g, b_g, fma(W_g, s_g, ·))` over the part's groups in contraction order from
/// zero, `W_g = Σ e4m3(a) · q` and `A_g = Σ e4m3(a)` the group's 64 terms summed exactly (in `f64`, then one rounding).
fn affine_reference(
    codes: &[u8],
    scales: &[f32],
    plane: &AffinePlane,
    rows: usize,
    k: usize,
) -> Vec<f32> {
    let steps = k / 128;
    let parts = q4_0_w4a8_parts(rows, steps);
    let part_of = |group: usize| {
        (0..parts)
            .rev()
            .find(|p| steps * p / parts <= group / 2)
            .expect("a part")
    };
    let mut out = vec![0.0_f32; TOKENS * rows];
    for t in 0..TOKENS {
        let activation: Vec<f64> = (0..k)
            .map(|c| e4m3(code_of(codes, k / 256, t, c)))
            .collect();
        for r in 0..rows {
            let mut sums = vec![0.0_f32; parts];
            for g in 0..k / 64 {
                let (mut weighted, mut plain) = (0.0_f64, 0.0_f64);
                let row = &plane.codes[r * k + 64 * g..r * k + 64 * (g + 1)];
                for (x, &q) in activation[64 * g..64 * (g + 1)].iter().zip(row) {
                    weighted += x * f64::from(q);
                    plain += x;
                }
                let group = r * k / 64 + g;
                let acc = &mut sums[part_of(g)];
                *acc = (weighted as f32).mul_add(plane.scales[group], *acc);
                *acc = (plain as f32).mul_add(plane.biases[group], *acc);
            }
            let total = sums[1..].iter().fold(sums[0], |total, part| total + part);
            out[t * rows + r] = total * scales[t];
        }
    }
    out
}

/// **The affine FP8 road on the card**: the half tile, the quantization's two halves, the eight-bit affine product over
/// the plane, and the exact affine product beside it.
fn run_affine(
    context: &NativeContext,
    runner: &mut WhisperRunner<Gemma4Kernel>,
    weights: &MemoryBuffer,
    values: &[f32],
    rows: usize,
    k: usize,
) -> Pass {
    let layout = tenta_execution_artifact::AffineResident::new(4, 64).expect("the setting");
    let kind = Kind::Affine(layout);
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
    let mut plane = Plane::row_major(0, rows, k, kind, kernel_block_bytes(kind));
    plane.group_shift = super::resident::INTERLEAVE.trailing_zeros();
    let split = q4_0_w4a8_split_bytes(rows, k / 128, TOKENS);
    let mut region =
        MemoryBuffer::allocate(context, split.max(4096) as u64, MemoryKind::DeviceData)
            .expect("the split region");
    region.zero().expect("zeroed");
    let product = q4_0_w4a8_dispatch(
        plane,
        weights.va(),
        out.va(),
        (codes.va(), scales.va()),
        Some(&region),
        TOKENS,
    )
    .expect("a whole tile");
    assert_eq!(product.program, Program::MlxAffineQ4W4a8T256);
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
        product,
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

/// **Every row of an affine plane's eight-bit product answers its definition within 2^-20 of its token's largest
/// value**, over 8,192 rows (64 row groups: one part), the 31B's 5,376 rows (42 row groups: three parts, the split's
/// fold) and 256 rows (three parts of few groups), each at 1,024 columns (eight steps, both groups of a step and the step's back edge), and within
/// 6 % of the exact affine product (E4M3's 2^-4 a value); every value is finite. Then a token's row is the same bits
/// whatever the tile's other tokens hold (the batch rule: tokens 0, 37, 128 and 255 kept, the rest replaced once by
/// other values and once by values a thousand times larger).
///
/// **Mutations caught.** A table byte of the codes swapped, a chunk's halves spread in the other order or the odd
/// chunks read for the even ones move rows by far more than the bound; the bias left out (or added by the scale) fails
/// the definition by the groups' `b · A`; a part's steps misread fails the 5,376-row plane; a token's scale read from
/// the wave's first token moves the kept rows.
#[test]
#[ignore = "opens /dev/kfd"]
fn the_affine_eight_bit_product_answers_the_definition_and_the_batch_rule() {
    const K: usize = 1024;
    let context = card();
    let mut runner = WhisperRunner::<Gemma4Kernel>::open(&context).expect("the runner");
    for (rows, seed) in [(8_192, 31_u64), (5_376, 32), (256, 33)] {
        let plane = affine_plane(rows, K, seed);
        let weights = buffer(&context, &plane.bytes);
        let values = activations(TOKENS, K, seed + 100);
        let pass = run_affine(&context, &mut runner, &weights, &values, rows, K);
        assert!(
            pass.product.iter().all(|value| value.is_finite()),
            "a value not finite"
        );
        let want = affine_reference(&pass.codes, &pass.scales, &plane, rows, K);
        let definition = worst_relative(&pass.product, &want, rows);
        let exact = worst_relative(&pass.product, &pass.exact, rows);
        println!(
            "affine w4a8 {rows} rows ({} parts): definition {definition:.3e}, exact {exact:.3e}",
            q4_0_w4a8_parts(rows, K / 128)
        );
        assert!(
            definition <= 1.0 / f64::from(1 << 20),
            "{rows}: {definition}"
        );
        assert!(exact <= 0.06, "{rows}: {exact}");
        const KEPT: [usize; 4] = [0, 37, 128, 255];
        for (other, factor) in [(seed + 200, 1.0_f32), (seed + 300, 1000.0)] {
            let mut mixed: Vec<f32> = activations(TOKENS, K, other)
                .into_iter()
                .map(|value| value * factor)
                .collect();
            for &t in &KEPT {
                mixed[t * K..(t + 1) * K].copy_from_slice(&values[t * K..(t + 1) * K]);
            }
            let batch = run_affine(&context, &mut runner, &weights, &mixed, rows, K);
            for &t in &KEPT {
                let row = |pass: &Pass| -> Vec<u32> {
                    pass.product[t * rows..(t + 1) * rows]
                        .iter()
                        .map(|v| v.to_bits())
                        .collect()
                };
                assert_eq!(
                    row(&pass),
                    row(&batch),
                    "{rows} rows: token {t} beside {other}"
                );
            }
        }
    }
}
