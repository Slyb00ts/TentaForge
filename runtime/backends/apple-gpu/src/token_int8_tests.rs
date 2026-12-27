// =============================================================================
// File: token_int8_tests.rs
// Description: The token-int8 kernels on the Metal device against tenta_quant::token_int8, bit for bit: the quantiser on edge rows, every product kernel on random one-run planes, a token alone and in batches, Muse Glimmer's shapes synthetic and from meta's file, and a diagnostic of their speed.
// Example: <test binary> token_int8_tests::the_product_answers_the_definition_on_every_kernel --exact --ignored --nocapture
// =============================================================================

//! **Bounds.** None: every word is held to the shared definition's bits (`tenta_quant::quantize_token_int8`,
//! `tenta_quant::q4_k_runs_int8_product`), a NaN to a NaN (its payload is the device's, as everywhere on this backend).
//!
//! **Mutations these tests catch** (each run by hand on the M5 Max, 2026-12-19, against the kernels as they stand):
//! - the codes' division as a multiply by the reciprocal (`x * (1 / s)`): [`code_ties`]'s codes differ (before those
//!   rows the mutation passed: ties at `s` = 1 do not tell the two apart);
//! - `round` for `rint`: token 7's code 2 differs at 256 columns;
//! - the scale through the device's `half(raw)` with no floor: the zero row's scale is 0 where it is 2^-24;
//! - the vector product's two `fma`s of a run swapped: 43 of 182 words of the 7 x 512 plane differ (one token, eight
//!   lanes a row);
//! - the matrix tile's high codes staged at the other half's place: 19 of 26 words of the 1 x 256 plane differ (the
//!   16 x 16 tile);
//! - the tile's prefetch reading the run after next: 1280 of 1664 words of the 64 x 1024 plane differ (the 16 x 16
//!   tile).
//!
//! Equivalent forms that pass, so they are no mutations: the scale through the device's `half(raw)` with the floor kept,
//! and a plain `/` for `precise::divide` (the library is compiled with safe math). A run's terms read off any sub-block
//! are the same on an admitted plane (every sub-block is one): [`Q4kRunsShape::admit`] is what makes the first
//! sub-block the run's (`a_plane_that_is_not_one_run_is_refused`).

use tenta_quant::{
    K_QUANT_ELEMENTS, Q4_K_BLOCK_BYTES, q4_k_runs_int8_product, quantize_token_int8,
};

use crate::device::{MetalBuffer, MetalDevice};
use crate::device_tests::open;
use crate::kernels::{GateActivation, GateOutput, KernelSet, TokenInt8Kernel};
use crate::placement::token_int8_code_bytes;
use crate::shape::{ElementwiseShape, GateShape, Q4kRunsShape, RmsNormShape};

macro_rules! open {
    () => {
        match open() {
            Some(opened) => opened,
            None => return,
        }
    };
}

/// xorshift64*: deterministic test data with no dependency.
struct Numbers(u64);

impl Numbers {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    /// Uniform in `[-1, 1)`.
    fn signed_unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1_u64 << 23) as f32 - 1.0
    }

    fn below(&mut self, bound: u64) -> u64 {
        self.next() % bound
    }
}

/// **A one-run `Q4_K` block**: `d` and `dmin` positive normal halves between 2^-11 and 2^-4 (meta's file holds such),
/// every sub-block's scale `sc` (1 to 63) and minimum `m` (1 to 63) one value, the codes drawn.
fn one_run_block(numbers: &mut Numbers) -> [u8; Q4_K_BLOCK_BYTES] {
    let mut half = || ((4 + numbers.below(8)) << 10 | numbers.below(1024)) as u16;
    let (d, dmin) = (half(), half());
    let sc = 1 + numbers.below(63) as u8;
    let m = 1 + numbers.below(63) as u8;
    let mut block = [0_u8; Q4_K_BLOCK_BYTES];
    block[0..2].copy_from_slice(&d.to_le_bytes());
    block[2..4].copy_from_slice(&dmin.to_le_bytes());
    for j in 0..4 {
        block[4 + j] = (sc & 63) | ((sc >> 4) << 6);
        block[8 + j] = (m & 63) | ((m >> 4) << 6);
    }
    for j in 4..8 {
        block[8 + j] = (sc & 0x0f) | ((m & 0x0f) << 4);
    }
    for byte in &mut block[16..] {
        *byte = numbers.next() as u8;
    }
    block
}

fn one_run_plane(numbers: &mut Numbers, rows: usize, columns: usize) -> Vec<u8> {
    (0..rows * columns / K_QUANT_ELEMENTS)
        .flat_map(|_| one_run_block(numbers))
        .collect::<Vec<_>>()
}

/// Rows a hidden state can hold: most small, a few large, signs mixed, a run of zeros and one of `f32` subnormals.
fn activations(numbers: &mut Numbers, tokens: usize, columns: usize) -> Vec<f32> {
    let mut values = Vec::with_capacity(tokens * columns);
    for _ in 0..tokens {
        let scale = [1e-3_f32, 0.5, 4.0, 300.0][numbers.below(4) as usize];
        for column in 0..columns {
            let value = numbers.signed_unit() * scale;
            values.push(match column % 997 {
                0 => value * 64.0,
                5..=20 => 0.0,
                30..=33 => f32::from_bits(1 + numbers.below(0x7f_ffff) as u32),
                _ => value,
            });
        }
    }
    values
}

/// **The edge rows**, each `columns` wide: zeros, a NaN, an infinity, a value past the half range (its scale infinite),
/// one whose scale rounds to the half's largest finite, a single large outlier, a tiny row (its scale a half subnormal),
/// ties of the codes' rounding at `s` = 1, and a row whose `amax / 127` is a half-way case of the scale's rounding.
fn edge_rows(numbers: &mut Numbers, columns: usize) -> Vec<Vec<f32>> {
    let plain = |numbers: &mut Numbers| -> Vec<f32> {
        (0..columns)
            .map(|_| numbers.signed_unit())
            .collect::<Vec<_>>()
    };
    let mut rows = vec![vec![0.0_f32; columns]];
    let mut nan = plain(numbers);
    nan[columns / 3] = f32::NAN;
    rows.push(nan);
    let mut infinite = plain(numbers);
    infinite[columns - 1] = f32::NEG_INFINITY;
    rows.push(infinite);
    let mut past = plain(numbers);
    past[7] = 1.0e7;
    rows.push(past);
    let mut largest = plain(numbers);
    largest[9] = 65_510.0 * 127.0;
    rows.push(largest);
    let mut outlier: Vec<f32> = plain(numbers).iter().map(|v| v * 0.01).collect();
    outlier[columns / 2 + 1] = -2_000.0;
    rows.push(outlier);
    rows.push(plain(numbers).iter().map(|v| v * 1.0e-5).collect());
    rows.push(
        (0..columns)
            .map(|i| match i {
                0 => 127.0,
                _ => (i % 255) as f32 * 0.5 - 63.5,
            })
            .collect(),
    );
    // amax / 127 = 1 + 2^-11 (a half-way case between two halves): ties to even
    let mut tie = vec![0.25_f32; columns];
    tie[1] = 127.0 * (1.0 + 2.0_f32.powi(-11));
    rows.push(tie);
    rows.extend(code_ties(columns));
    rows
}

/// The scales of [`code_ties`]: halves of every size the hidden rows reach, their significands far from round.
const TIE_SCALES: [f32; 6] = [3.0, 0.013_7, 5.7, 0.1, 123.4, 0.000_77];

/// **Rows whose codes are ties of the rounding under scales that are not powers of two**: `127 s` first (so the scale is
/// `s`, a half, exactly), then `±(k + 1/2) s` for every `k` below 127, each exact in `f32`. A device that divides by
/// multiplying with the reciprocal, or rounds half away from zero, codes some of them differently: the test asserts
/// such a case is among them.
fn code_ties(columns: usize) -> Vec<Vec<f32>> {
    let rows: Vec<Vec<f32>> = TIE_SCALES
        .iter()
        .map(|&wanted| {
            let s = tenta_quant::fp16_to_f32(tenta_quant::f32_to_fp16(wanted));
            (0..columns)
                .map(|i| match i {
                    0 => 127.0 * s,
                    _ => {
                        let k = (i % 127) as f32 + 0.5;
                        if i % 2 == 0 { k * s } else { -k * s }
                    }
                })
                .collect()
        })
        .collect();
    let discriminating = rows
        .iter()
        .flat_map(|row| {
            let s = row[0] / 127.0;
            row.iter()
                .map(move |&x| (x / s).round_ties_even() != (x * (1.0 / s)).round_ties_even())
        })
        .filter(|&differs| differs)
        .count();
    assert!(
        discriminating > 0 || columns < 256,
        "no tie that a reciprocal's product codes differently"
    );
    rows
}

fn floats_bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect::<Vec<_>>()
}

fn filled(device: &MetalDevice, bytes: &[u8]) -> MetalBuffer {
    let mut buffer = device.allocate(bytes.len().max(16)).expect("a buffer");
    buffer.as_bytes_mut()[..bytes.len()].copy_from_slice(bytes);
    buffer
}

fn words_of(buffer: &MetalBuffer, count: usize) -> Vec<u32> {
    buffer.as_bytes()[..count * 4]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|w| u32::from_le_bytes(*w))
        .collect::<Vec<_>>()
}

/// A device word and the definition's agree: the same bits, or both NaN.
fn same(got: u32, want: f32) -> bool {
    got == want.to_bits() || (f32::from_bits(got).is_nan() && want.is_nan())
}

/// The token-int8 input of `x` (`tokens` rows of `columns`) on the device: its codes, run sums and scales.
struct Quantized {
    codes: MetalBuffer,
    sums: MetalBuffer,
    scales: MetalBuffer,
}

fn quantize(opened: (&MetalDevice, &KernelSet), x: &[f32], columns: usize) -> Quantized {
    let (device, kernels) = opened;
    let tokens = x.len() / columns;
    let input = filled(device, &floats_bytes(x));
    let mut codes = filled(device, &vec![0x5a; token_int8_code_bytes(tokens, columns)]);
    let mut sums = filled(device, &vec![0x5a; tokens * columns / 256 * 4]);
    let mut scales = filled(device, &vec![0x5a; tokens * 4]);
    device
        .run(&[kernels
            .token_int8_quantize(
                (tokens as u32, columns as u32),
                &input,
                &mut codes,
                &mut sums,
                &mut scales,
            )
            .expect("the quantiser")])
        .expect("ran");
    Quantized {
        codes,
        sums,
        scales,
    }
}

fn product(
    opened: (&MetalDevice, &KernelSet),
    kernel: Option<TokenInt8Kernel>,
    shape: Q4kRunsShape,
    weights: &MetalBuffer,
    input: &Quantized,
    tokens: usize,
) -> Vec<u32> {
    let (device, kernels) = opened;
    let rows = shape.rows() as usize;
    let mut output = filled(device, &vec![0xee; tokens * rows * 4]);
    let operands = (weights, &input.codes, &input.sums, &input.scales);
    let dispatch = match kernel {
        Some(kernel) => {
            kernels.token_int8_product_on(kernel, shape, tokens as u32, operands, &mut output)
        }
        None => kernels.token_int8_product(
            shape,
            tokens as u32,
            weights,
            &input.codes,
            &input.sums,
            &input.scales,
            &mut output,
        ),
    }
    .expect("the product");
    device.run(&[dispatch]).expect("ran");
    words_of(&output, tokens * rows)
}

/// **The plane in each order the products read**: the file's, and where it is whole tiles the laid one, its tiles through
/// [`Q4kRunsShape::lay_tile`].
fn both_orders(
    device: &MetalDevice,
    plane: &[u8],
    shape: Q4kRunsShape,
) -> Vec<(Q4kRunsShape, MetalBuffer)> {
    let mut orders = vec![(shape, filled(device, plane))];
    if let Some(laid) = shape.laid() {
        let (mut plane, mut held) = (plane.to_vec(), Vec::new());
        for tile in plane.chunks_exact_mut(shape.tile_bytes()) {
            Q4kRunsShape::lay_tile(tile, &mut held);
        }
        orders.push((laid, filled(device, &plane)));
    }
    orders
}

/// **The definition's product**, its rows cut over the host's threads (each row's outputs are its own).
fn oracle(plane: &[u8], rows: usize, columns: usize, x: &[f32]) -> Vec<f32> {
    let tokens = x.len() / columns;
    let row_bytes = columns / K_QUANT_ELEMENTS * Q4_K_BLOCK_BYTES;
    let threads = std::thread::available_parallelism().map_or(8, |n| n.get());
    let per = rows.div_ceil(threads);
    let parts: Vec<(usize, usize, Vec<f32>)> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..rows)
            .step_by(per)
            .map(|first| {
                let last = (first + per).min(rows);
                let slice = &plane[first * row_bytes..last * row_bytes];
                scope.spawn(move || {
                    let out = q4_k_runs_int8_product(slice, last - first, columns, x)
                        .expect("one-run planes");
                    (first, last, out)
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("joined"))
            .collect::<Vec<_>>()
    });
    let mut out = vec![0.0_f32; tokens * rows];
    for (first, last, part) in parts {
        let width = last - first;
        for token in 0..tokens {
            out[token * rows + first..token * rows + last]
                .copy_from_slice(&part[token * width..(token + 1) * width]);
        }
    }
    out
}

fn assert_product(got: &[u32], want: &[f32], what: &str) {
    let differ: Vec<usize> = got
        .iter()
        .zip(want)
        .enumerate()
        .filter(|(_, (g, w))| !same(**g, **w))
        .map(|(at, _)| at)
        .collect();
    if let Some(&first) = differ.first() {
        panic!(
            "{what}: {} of {} words differ, the first at {first}: {:e} ({:#010x}) where {:e} ({:#010x})",
            differ.len(),
            got.len(),
            f32::from_bits(got[first]),
            got[first],
            want[first],
            want[first].to_bits(),
        );
    }
}

/// **The quantiser answers `quantize_token_int8` bit for bit**: every code, run sum and scale of random rows at
/// Muse Glimmer's widths and of the edge rows (zeros, a NaN, an infinity, a value past the half range, the half's
/// largest scale, an outlier, a half-subnormal scale, the codes' ties and the scale's tie).
#[test]
#[ignore = "opens the Metal device"]
fn the_quantiser_answers_the_definition() {
    let opened = open!();
    let mut numbers = Numbers(0x51ab_1e5e_ed00_0001);
    for columns in [256_usize, 512, 4096, 6656, 19_968] {
        let mut rows = edge_rows(&mut numbers, columns);
        let random = activations(&mut numbers, 5, columns);
        rows.extend(random.chunks(columns).map(<[f32]>::to_vec));
        let x: Vec<f32> = rows.concat();
        let tokens = rows.len();
        let got = quantize((&opened.device, &opened.kernels), &x, columns);
        let runs = columns / 256;
        let scales = words_of(&got.scales, tokens);
        let sums = words_of(&got.sums, tokens * runs);
        for (token, row) in rows.iter().enumerate() {
            let (codes, run_sums, scale) = quantize_token_int8(row);
            assert!(
                same(scales[token], scale),
                "{columns} columns, token {token}: scale {:e} where {scale:e}",
                f32::from_bits(scales[token])
            );
            let device_codes = &got.codes.as_bytes()[token * columns..(token + 1) * columns];
            let first = codes
                .iter()
                .zip(device_codes)
                .position(|(want, got)| *want as u8 != *got);
            assert_eq!(
                first, None,
                "{columns} columns, token {token}: code {first:?} differs"
            );
            for (b, want) in run_sums.iter().enumerate() {
                assert_eq!(
                    sums[token * runs + b] as i32,
                    *want,
                    "{columns} columns, token {token}: run {b}'s sum"
                );
            }
        }
    }
}

/// Buffers for the quantiser's three answers over `tokens` rows of `columns`, filled with what no answer holds.
fn quantized(device: &MetalDevice, tokens: usize, columns: usize) -> Quantized {
    Quantized {
        codes: filled(device, &vec![0x5a; token_int8_code_bytes(tokens, columns)]),
        sums: filled(device, &vec![0x5a; tokens * columns / 256 * 4]),
        scales: filled(device, &vec![0x5a; tokens * 4]),
    }
}

/// The first answer of `got` that is not `want`'s: a code, a run sum or a scale (a NaN's payload aside).
fn assert_quantized(
    got: &Quantized,
    want: &Quantized,
    (tokens, columns): (usize, usize),
    what: &str,
) {
    let bytes = token_int8_code_bytes(tokens, columns);
    let (a, b) = (
        &got.codes.as_bytes()[..bytes],
        &want.codes.as_bytes()[..bytes],
    );
    assert_eq!(
        a.iter().zip(b).position(|(a, b)| a != b),
        None,
        "{what}: a code"
    );
    let runs = tokens * columns / 256;
    assert_eq!(
        words_of(&got.sums, runs),
        words_of(&want.sums, runs),
        "{what}: a run sum"
    );
    for (a, b) in words_of(&got.scales, tokens)
        .into_iter()
        .zip(words_of(&want.scales, tokens))
    {
        assert!(
            same(a, f32::from_bits(b)),
            "{what}: scale {a:#010x} where {b:#010x}"
        );
    }
}

/// **A sigmoid gate that quantises its rows itself answers the gate and the quantiser in turn**, bit for bit, over random
/// rows and the quantiser's edge rows, on passes that keep split codes and passes that keep none; a row wider than its
/// threads take is refused.
#[test]
#[ignore = "opens the Metal device"]
fn a_sigmoid_gate_that_quantises_answers_the_two_launches() {
    let opened = open!();
    let (device, kernels) = (&opened.device, &opened.kernels);
    let mut numbers = Numbers(0x51ab_1e5e_ed00_0021);
    for columns in [256_usize, 2048, 3072, 4096] {
        assert!(kernels.token_int8_sigmoid_gate_serves(columns as u32));
        let mut rows = edge_rows(&mut numbers, columns);
        let random = activations(&mut numbers, 5, columns);
        rows.extend(random.chunks(columns).map(<[f32]>::to_vec));
        for tokens in [1_usize, 2, 5, 8, 9, rows.len()] {
            let taken = rows[rows.len() - tokens..].concat();
            let size = (tokens as u32, columns as u32);
            // the edge rows once as the gate's input and once as what it gates
            let other = activations(&mut numbers, tokens, columns);
            for (gate, values) in [(&taken, &other), (&other, &taken)] {
                let gate = filled(device, &floats_bytes(gate));
                let mut values = filled(device, &floats_bytes(values));
                let mut got = quantized(device, tokens, columns);
                device
                    .run(&[kernels
                        .token_int8_sigmoid_gate(
                            size,
                            &gate,
                            &values,
                            &mut got.codes,
                            &mut got.sums,
                            &mut got.scales,
                        )
                        .expect("one launch")])
                    .expect("ran");
                let shape = GateShape::new(size.0, size.1, size.1).expect("a shape");
                device
                    .run(&[kernels
                        .sigmoid_gate_f32(shape, &gate, &mut values)
                        .expect("the gate")])
                    .expect("ran");
                let mut want = quantized(device, tokens, columns);
                device
                    .run(&[kernels
                        .token_int8_quantize(
                            size,
                            &values,
                            &mut want.codes,
                            &mut want.sums,
                            &mut want.scales,
                        )
                        .expect("the quantiser")])
                    .expect("ran");
                assert_quantized(
                    &got,
                    &want,
                    (tokens, columns),
                    &format!("{tokens} rows of {columns}"),
                );
            }
        }
    }
    assert!(!kernels.token_int8_sigmoid_gate_serves(4352));
    assert!(!kernels.token_int8_sigmoid_gate_serves(4000));
}

/// **A SiLU gate that leaves its runs' largest magnitudes, and the quantiser that reads them, answer the gate and the
/// quantiser in turn**, bit for bit, the gated values included, on passes with split codes and without.
#[test]
#[ignore = "opens the Metal device"]
fn a_gate_that_leaves_its_peaks_answers_the_two_launches() {
    let opened = open!();
    let (device, kernels) = (&opened.device, &opened.kernels);
    let mut numbers = Numbers(0x51ab_1e5e_ed00_0024);
    for columns in [256_usize, 2048, 6656, 19_968] {
        let mut rows = edge_rows(&mut numbers, columns);
        let random = activations(&mut numbers, 5, columns);
        rows.extend(random.chunks(columns).map(<[f32]>::to_vec));
        for tokens in [1_usize, 2, 5, 8, 9, rows.len()] {
            let taken = rows[rows.len() - tokens..].concat();
            let other = activations(&mut numbers, tokens, columns);
            let size = (tokens as u32, columns as u32);
            for (x, y) in [(&taken, &other), (&other, &taken)] {
                let (x, y) = (
                    filled(device, &floats_bytes(x)),
                    filled(device, &floats_bytes(y)),
                );
                let mut values = filled(device, &vec![0; tokens * columns * 4]);
                let mut peaks = filled(device, &vec![0x5a; tokens * columns / 64]);
                let mut got = quantized(device, tokens, columns);
                device
                    .run(&[kernels
                        .token_int8_silu_peaks(size, &x, &y, &mut values, &mut peaks)
                        .expect("the gate")])
                    .expect("ran");
                device
                    .run(&[kernels
                        .token_int8_quantize_peaked(
                            size,
                            &values,
                            &peaks,
                            &mut got.codes,
                            &mut got.sums,
                            &mut got.scales,
                        )
                        .expect("the quantiser")])
                    .expect("ran");
                let mut gated = filled(device, &vec![0; tokens * columns * 4]);
                let elements = ElementwiseShape::new(size.0 * size.1).expect("a shape");
                device
                    .run(&[kernels
                        .gemma4_gate_f32(
                            GateActivation::Silu,
                            elements,
                            None,
                            &x,
                            &y,
                            GateOutput::Float::<&mut MetalBuffer>(&mut gated),
                        )
                        .expect("the gate")])
                    .expect("ran");
                let mut want = quantized(device, tokens, columns);
                device
                    .run(&[kernels
                        .token_int8_quantize(
                            size,
                            &gated,
                            &mut want.codes,
                            &mut want.sums,
                            &mut want.scales,
                        )
                        .expect("the quantiser")])
                    .expect("ran");
                let what = format!("{tokens} rows of {columns}");
                assert_quantized(&got, &want, (tokens, columns), &what);
                for (a, b) in words_of(&values, tokens * columns)
                    .into_iter()
                    .zip(words_of(&gated, tokens * columns))
                {
                    assert!(same(a, f32::from_bits(b)), "{what}: a gated value");
                }
            }
        }
    }
}

/// **A post norm that quantises the next norm itself answers the two launches in turn**, bit for bit, the residual sum
/// included, at a width of each thread count and on passes with split codes and without; a row wider than it holds is
/// refused.
#[test]
#[ignore = "opens the Metal device"]
fn a_post_norm_that_quantises_answers_the_two_launches() {
    let opened = open!();
    let (device, kernels) = (&opened.device, &opened.kernels);
    let mut numbers = Numbers(0x51ab_1e5e_ed00_0022);
    for columns in [256_usize, 2560, 4096, 6656, 8192] {
        assert!(kernels.token_int8_post_norm_serves(columns as u32));
        let mut rows = edge_rows(&mut numbers, columns);
        let random = activations(&mut numbers, 5, columns);
        rows.extend(random.chunks(columns).map(<[f32]>::to_vec));
        let mut weight = |spread: f32| -> MetalBuffer {
            let own: Vec<f32> = (0..columns)
                .map(|_| 1.0 + numbers.signed_unit() * spread)
                .collect();
            filled(device, &floats_bytes(&own))
        };
        let (post, next) = (weight(0.9), weight(3.0));
        for tokens in [1_usize, 2, 5, 8, 9, rows.len()] {
            let taken = rows[rows.len() - tokens..].concat();
            let other = activations(&mut numbers, tokens, columns);
            for (x, h) in [(&taken, &other), (&other, &taken)] {
                let (x, h) = (
                    filled(device, &floats_bytes(x)),
                    filled(device, &floats_bytes(h)),
                );
                let shape =
                    RmsNormShape::new(tokens as u32, columns as u32, 1e-8).expect("a shape");
                let mut got = quantized(device, tokens, columns);
                let mut got_sum = filled(device, &vec![0; tokens * columns * 4]);
                device
                    .run(&[kernels
                        .token_int8_post_norm(
                            shape,
                            &x,
                            &post,
                            &h,
                            &mut got_sum,
                            (&next, 1e-5),
                            &mut got.codes,
                            &mut got.sums,
                            &mut got.scales,
                        )
                        .expect("one launch")])
                    .expect("ran");
                let mut want_sum = filled(device, &vec![0; tokens * columns * 4]);
                let mut normed = filled(device, &vec![0; tokens * columns * 4]);
                device
                    .run(&[kernels
                        .gemma4_post_norm_f32(
                            shape,
                            &x,
                            &post,
                            &h,
                            &mut want_sum,
                            None,
                            Some((&next, &mut normed, 1e-5)),
                            None::<&mut MetalBuffer>,
                        )
                        .expect("the norms")])
                    .expect("ran");
                let mut want = quantized(device, tokens, columns);
                device
                    .run(&[kernels
                        .token_int8_quantize(
                            (tokens as u32, columns as u32),
                            &normed,
                            &mut want.codes,
                            &mut want.sums,
                            &mut want.scales,
                        )
                        .expect("the quantiser")])
                    .expect("ran");
                let what = format!("{tokens} rows of {columns}");
                assert_quantized(&got, &want, (tokens, columns), &what);
                for (a, b) in words_of(&got_sum, tokens * columns)
                    .into_iter()
                    .zip(words_of(&want_sum, tokens * columns))
                {
                    assert!(same(a, f32::from_bits(b)), "{what}: the sum");
                }
            }
        }
    }
    assert!(!kernels.token_int8_post_norm_serves(8448));
    assert!(!kernels.token_int8_post_norm_serves(6600));
}

/// **Diagnostic, not a gate result: the launches that quantise what they write beside the ones they replace** (M5 Max):
/// us at 1 to 512 rows of Muse Glimmer's widths, sixteen of each in one command buffer, the best of eight. Run alone.
#[test]
#[ignore = "opens the Metal device; diagnostic timing"]
fn token_int8_joined_speed() {
    let opened = open!();
    let (device, kernels) = (&opened.device, &opened.kernels);
    let mut numbers = Numbers(0x51ab_1e5e_ed00_0023);
    for tokens in [1_usize, 2, 4, 8, 16, 512] {
        for (what, columns) in [
            ("norm", 6656_usize),
            ("sigmoid gate", 4096),
            ("silu gate", 19_968),
        ] {
            let size = (tokens as u32, columns as u32);
            let shape = RmsNormShape::new(size.0, size.1, 1e-8).expect("a shape");
            let elements = ElementwiseShape::new(size.0 * size.1).expect("a shape");
            let gate = GateShape::new(size.0, size.1, size.1).expect("a shape");
            let mut make = || {
                filled(
                    device,
                    &floats_bytes(&activations(&mut numbers, tokens, columns)),
                )
            };
            let (x, y, weight) = (make(), make(), make());
            let mut outs: Vec<(Quantized, MetalBuffer, MetalBuffer)> = (0..16)
                .map(|_| (quantized(device, tokens, columns), make(), make()))
                .collect();
            let mut time = |joined: bool| {
                let seconds = best_seconds(8, || {
                    let mut batch = Vec::new();
                    for (q, a, b) in &mut outs {
                        let Quantized {
                            codes,
                            sums,
                            scales,
                        } = q;
                        match (what, joined) {
                            ("norm", true) => batch.push(kernels.token_int8_post_norm(
                                shape,
                                &x,
                                &weight,
                                &y,
                                a,
                                (&weight, 1e-5),
                                codes,
                                sums,
                                scales,
                            )),
                            ("sigmoid gate", true) => batch.push(
                                kernels.token_int8_sigmoid_gate(size, &x, &y, codes, sums, scales),
                            ),
                            ("silu gate", true) => {
                                batch.push(kernels.token_int8_silu_peaks(size, &x, &y, a, b));
                                batch.push(kernels.token_int8_quantize_peaked(
                                    size, &y, &weight, codes, sums, scales,
                                ));
                            }
                            _ => {
                                batch.push(match what {
                                    "norm" => kernels.gemma4_post_norm_f32(
                                        shape,
                                        &x,
                                        &weight,
                                        &y,
                                        a,
                                        None,
                                        Some((&weight, b, 1e-5)),
                                        None::<&mut MetalBuffer>,
                                    ),
                                    "silu gate" => kernels.gemma4_gate_f32(
                                        GateActivation::Silu,
                                        elements,
                                        None,
                                        &x,
                                        &y,
                                        GateOutput::Float(b),
                                    ),
                                    _ => kernels.sigmoid_gate_f32(gate, &x, b),
                                });
                                batch.push(
                                    kernels.token_int8_quantize(size, &y, codes, sums, scales),
                                );
                            }
                        }
                    }
                    let batch: Vec<_> = batch
                        .into_iter()
                        .collect::<Result<_, _>>()
                        .expect("the launches");
                    device.run(&batch).expect("ran").gpu_seconds / 16.0
                });
                seconds * 1e6
            };
            // the first run warms the card
            let _ = time(false);
            let (apart, joined) = (time(false), time(true));
            eprintln!("{tokens} rows, {what} of {columns}: {apart:.1} us -> {joined:.1}");
        }
    }
}

/// **A pass of two to eight tokens keeps its codes a second time, split by their sign, in the order of a block's
/// nibbles**: behind the codes, for each token a row of `max(c, 0)` and one of `max(-c, 0)`, byte `2 j` of a chunk of 64
/// the code `j` and byte `2 j + 1` the code `j + 32`. A pass of one token or nine keeps none and touches nothing there.
#[test]
#[ignore = "opens the Metal device"]
fn a_short_pass_keeps_its_codes_split_in_the_order_of_a_block() {
    let opened = open!();
    let mut numbers = Numbers(0x51ab_1e5e_ed00_0009);
    for columns in [256_usize, 4096, 6656, 19_968] {
        let mut rows = edge_rows(&mut numbers, columns);
        let random = activations(&mut numbers, 5, columns);
        rows.extend(random.chunks(columns).map(<[f32]>::to_vec));
        for (tokens, split) in [
            (1_usize, false),
            (2, true),
            (5, true),
            (8, true),
            (9, false),
        ] {
            let taken = &rows[rows.len() - tokens..];
            let got = quantize((&opened.device, &opened.kernels), &taken.concat(), columns);
            let bytes = got.codes.as_bytes();
            assert_eq!(
                token_int8_code_bytes(tokens, columns),
                tokens * columns * if split { 3 } else { 1 }
            );
            if !split {
                continue;
            }
            for (token, row) in taken.iter().enumerate() {
                let (codes, _, _) = quantize_token_int8(row);
                for below in [0_usize, 1] {
                    let first = (tokens + 2 * token + below) * columns;
                    let differs = (0..columns).find(|&at| {
                        let (chunk, place) = (at / 64 * 64, at % 64);
                        let code = i32::from(codes[chunk + place / 2 + place % 2 * 32]);
                        let want = if below == 1 { -code } else { code }.max(0);
                        i32::from(bytes[first + at]) != want
                    });
                    assert_eq!(
                        differs, None,
                        "{columns} columns, token {token} of {tokens}, row {below}"
                    );
                }
            }
        }
    }
}

/// **Every product kernel answers `q4_k_runs_int8_product` bit for bit**: the vector product at each of its token
/// tiles at both of its row widths and every tile of the matrix units, on random one-run planes of 1, 7, 64 and 100 rows over 256 to
/// 2,048 columns, the edge rows among the tokens.
#[test]
#[ignore = "opens the Metal device"]
fn the_product_answers_the_definition_on_every_kernel() {
    let opened = open!();
    let pair = (&opened.device, &opened.kernels);
    let mut numbers = Numbers(0x51ab_1e5e_ed00_0002);
    let kernels: Vec<TokenInt8Kernel> = [1_u32, 2, 4, 8]
        .iter()
        .flat_map(|&tokens| {
            [8_u32, 32]
                .iter()
                .map(move |&lanes| TokenInt8Kernel::Vector { tokens, lanes })
        })
        .chain(
            [
                (16, 16),
                (32, 16),
                (32, 32),
                (64, 16),
                (64, 32),
                (64, 64),
                (128, 64),
            ]
            .map(|(tokens, rows)| TokenInt8Kernel::Matrix { tokens, rows }),
        )
        .collect();
    for (rows, columns) in [
        (1_usize, 256_usize),
        (7, 512),
        (64, 1024),
        (80, 2048),
        (100, 2048),
    ] {
        let plane = one_run_plane(&mut numbers, rows, columns);
        let shape = Q4kRunsShape::admit(&plane, rows as u32, columns as u32).expect("admitted");
        let mut x: Vec<f32> = edge_rows(&mut numbers, columns).concat();
        x.extend(activations(&mut numbers, 11, columns));
        let tokens = x.len() / columns;
        let want = oracle(&plane, rows, columns, &x);
        let input = quantize(pair, &x, columns);
        for (shape, weights) in both_orders(&opened.device, &plane, shape) {
            for &kernel in &kernels {
                let got = product(pair, Some(kernel), shape, &weights, &input, tokens);
                assert_product(&got, &want, &format!("{rows}x{columns} on {kernel:?}"));
            }
            // the native tiles take a pass of two to eight tokens: every token of `x`, in passes of each such length
            for groups in [2_u32, 4] {
                let kernel = TokenInt8Kernel::Native { groups };
                for pass in 2..=8_usize {
                    for first in (0..tokens - 1).step_by(pass) {
                        let count = pass.min(tokens - first);
                        if count < 2 {
                            continue;
                        }
                        let of = first * columns..(first + count) * columns;
                        let input = quantize(pair, &x[of], columns);
                        let got = product(pair, Some(kernel), shape, &weights, &input, count);
                        assert_product(
                            &got,
                            &want[first * rows..(first + count) * rows],
                            &format!("{rows}x{columns}, {count} tokens from {first} on {kernel:?}"),
                        );
                    }
                }
                for refused in [1_u32, 9] {
                    let mut output = filled(&opened.device, &vec![0; tokens * rows * 4]);
                    assert!(
                        opened
                            .kernels
                            .token_int8_product_on(
                                kernel,
                                shape,
                                refused,
                                (&weights, &input.codes, &input.sums, &input.scales),
                                &mut output,
                            )
                            .is_err(),
                        "{refused} tokens"
                    );
                }
            }
        }
    }
}

/// **A laid tile holds every run where `token_int8.metal` reads it**, its header the terms' own words, and a plane of a
/// broken tile is not laid.
#[test]
fn a_laid_tile_holds_every_run_and_its_header() {
    let mut numbers = Numbers(0x51ab_1e5e_ed00_0032);
    let (rows, runs) = (Q4kRunsShape::LAID_ROWS, 3_usize);
    let plane = one_run_plane(&mut numbers, rows, runs * 256);
    let shape = Q4kRunsShape::admit(&plane, rows as u32, runs as u32 * 256).expect("admitted");
    assert_eq!(shape.tile_bytes(), plane.len());
    let mut tile = plane.clone();
    Q4kRunsShape::lay_tile(&mut tile, &mut vec![7; 9]);
    for row in 0..rows {
        for run in 0..runs {
            let block = &plane[(row * runs + run) * Q4_K_BLOCK_BYTES..][..Q4_K_BLOCK_BYTES];
            let laid = &tile[run * (rows + 1) * 128..];
            assert_eq!(
                laid[(row + 1) * 128..][..128],
                block[16..],
                "row {row}, run {run}"
            );
            let head = &laid[row * 8..][..8];
            assert_eq!(head[..4], block[..4], "row {row}, run {run}");
            assert_eq!(head[4..], [block[4] & 63, block[8] & 63, 0, 0]);
        }
    }
    assert!(shape.laid().is_some_and(Q4kRunsShape::is_laid) && !shape.is_laid());
    let broken = Q4kRunsShape::admit(&plane[runs * Q4_K_BLOCK_BYTES..], 15, runs as u32 * 256);
    assert!(broken.expect("admitted").laid().is_none());
}

/// **A plane that is not one run, or not of its shape, is refused by name before any dispatch.**
#[test]
fn a_plane_that_is_not_one_run_is_refused() {
    let mut numbers = Numbers(0x51ab_1e5e_ed00_0003);
    let mut plane = one_run_plane(&mut numbers, 2, 512);
    assert!(Q4kRunsShape::admit(&plane, 2, 512).is_ok());
    assert!(Q4kRunsShape::admit(&plane, 2, 500).is_err());
    assert!(Q4kRunsShape::admit(&plane[1..], 2, 512).is_err());
    assert!(Q4kRunsShape::admit(&plane, 0, 512).is_err());
    // row 1's block 1: its second sub-block's scale moved
    plane[3 * Q4_K_BLOCK_BYTES + 5] ^= 1;
    let refusal = Q4kRunsShape::admit(&plane, 2, 512).expect_err("refused");
    assert!(
        format!("{refusal:?}").contains("row 1's block 1"),
        "{refusal:?}"
    );
}

/// **A token's bits are the same alone and inside batches of 2, 7, 16, 37 and 512 tokens**, on the kernel each count
/// takes ([`TokenInt8Kernel::of`]), and every batch is the definition's; on Muse Glimmer's k (6,656 -> 256) and
/// o (4,096 -> 6,656) shapes.
#[test]
#[ignore = "opens the Metal device"]
fn a_tokens_bits_are_the_same_alone_and_in_every_batch() {
    let opened = open!();
    let pair = (&opened.device, &opened.kernels);
    let mut numbers = Numbers(0x51ab_1e5e_ed00_0004);
    for (columns, rows) in [(6656_usize, 256_usize), (4096, 6656)] {
        let plane = one_run_plane(&mut numbers, rows, columns);
        let shape = Q4kRunsShape::admit(&plane, rows as u32, columns as u32).expect("admitted");
        let x = activations(&mut numbers, 512, columns);
        let want = oracle(&plane, rows, columns, &x);
        for (shape, weights) in both_orders(&opened.device, &plane, shape) {
            let alone: Vec<Vec<u32>> = [0_usize, 1, 6, 15, 36, 511]
                .iter()
                .map(|&token| {
                    let row = &x[token * columns..(token + 1) * columns];
                    let input = quantize(pair, row, columns);
                    product(pair, None, shape, &weights, &input, 1)
                })
                .collect();
            for (at, &token) in [0_usize, 1, 6, 15, 36, 511].iter().enumerate() {
                assert_product(
                    &alone[at],
                    &want[token * rows..(token + 1) * rows],
                    &format!("{columns}->{rows} token {token} alone"),
                );
            }
            for batch in [2_usize, 7, 16, 37, 512] {
                let input = quantize(pair, &x[..batch * columns], columns);
                let got = product(pair, None, shape, &weights, &input, batch);
                assert_product(
                    &got,
                    &want[..batch * rows],
                    &format!(
                        "{columns}->{rows}, {batch} tokens on {:?}",
                        TokenInt8Kernel::of(shape, batch as u32)
                    ),
                );
                for (at, &token) in [0_usize, 1, 6, 15, 36, 511].iter().enumerate() {
                    if token < batch {
                        assert_eq!(
                            got[token * rows..(token + 1) * rows],
                            alone[at][..],
                            "{columns}->{rows}: token {token} in a batch of {batch}"
                        );
                    }
                }
            }
        }
    }
}

/// Muse Glimmer's products, `(name, columns, rows)`: K -> N.
const MUSE_GLIMMER_SHAPES: [(&str, usize, usize); 7] = [
    ("q, gate", 6656, 4096),
    ("k, v", 6656, 256),
    ("o", 4096, 6656),
    ("ffn gate, up", 6656, 19_968),
    ("down", 19_968, 6656),
    ("head", 6656, 202_048),
    ("head (6,656 -> 202,048) one token", 6656, 202_048),
];

/// **Muse Glimmer's shapes answer the definition** on random one-run planes, each at 1, 2, 16, 40, 64 and (all but the
/// head) 512 tokens: every branch of [`TokenInt8Kernel::of`] on these shapes.
#[test]
#[ignore = "opens the Metal device"]
fn muse_glimmers_shapes_answer_the_definition() {
    let opened = open!();
    let pair = (&opened.device, &opened.kernels);
    let mut numbers = Numbers(0x51ab_1e5e_ed00_0005);
    for (name, columns, rows) in &MUSE_GLIMMER_SHAPES[..6] {
        let (columns, rows) = (*columns, *rows);
        let plane = one_run_plane(&mut numbers, rows, columns);
        let shape = Q4kRunsShape::admit(&plane, rows as u32, columns as u32).expect("admitted");
        let most = if rows > 100_000 { 64 } else { 512 };
        let x = activations(&mut numbers, most, columns);
        let want = oracle(&plane, rows, columns, &x);
        for (shape, weights) in both_orders(&opened.device, &plane, shape) {
            for tokens in [1_usize, 2, 3, 8, 16, 40, 64, 512] {
                if tokens > most {
                    continue;
                }
                let input = quantize(pair, &x[..tokens * columns], columns);
                let got = product(pair, None, shape, &weights, &input, tokens);
                assert_product(
                    &got,
                    &want[..tokens * rows],
                    &format!("{name} {columns}->{rows}, {tokens} tokens"),
                );
            }
        }
    }
}

/// The tensors of meta's file, read by the workspace's GGUF reader: each name's absolute offset and length.
fn muse_glimmer_tensors(path: &str) -> Vec<(String, u64, u64)> {
    use tenta_model_formats::{
        GgufDocument, GgufLimits, GgufReadConstruction, GgufReadInput, GgufReadOutcome,
    };
    let mut read = GgufReadConstruction::<std::io::Empty>::holding(
        GgufReadInput::Path {
            path: path.to_owned().into(),
        },
        GgufLimits::default(),
    );
    GgufDocument::read(&mut read, None).expect("read");
    let GgufReadOutcome::Ready(ready) = read.into_ready() else {
        panic!("not read");
    };
    let document = ready.document();
    document
        .tensors()
        .iter()
        .map(|tensor| {
            (
                tensor.name.clone(),
                document.data_offset() + tensor.relative_offset,
                tensor.byte_len,
            )
        })
        .collect::<Vec<_>>()
}

fn read_tensor(path: &str, tensors: &[(String, u64, u64)], name: &str) -> Vec<u8> {
    use std::io::{Read, Seek, SeekFrom};
    let (_, offset, length) = tensors
        .iter()
        .find(|(held, _, _)| held == name)
        .unwrap_or_else(|| panic!("{name} is not in the file"));
    let mut file = std::fs::File::open(path).expect("the file");
    file.seek(SeekFrom::Start(*offset)).expect("seek");
    let mut bytes = vec![0_u8; *length as usize];
    file.read_exact(&mut bytes).expect("the tensor");
    bytes
}

/// **Meta's own planes answer the definition**: layer 25's eight products and the head of
/// `muse-glimmer/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`, each admitted whole by the shared load rule, at 1, 2, 16,
/// 40 and 64 tokens (the layer's also at 512).
#[test]
#[ignore = "opens the Metal device and reads meta's Muse Glimmer file (16 GB)"]
fn muse_glimmers_real_planes_answer_the_definition() {
    let path = tenta_test_models::path("muse-glimmer/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf");
    if !std::path::Path::new(path).exists() {
        eprintln!(
            "\n!!!!!! SKIPPED, NOT PASSED: meta's Muse Glimmer file is not under the test-models directory\n"
        );
        return;
    }
    let opened = open!();
    let pair = (&opened.device, &opened.kernels);
    let tensors = muse_glimmer_tensors(path);
    let mut numbers = Numbers(0x51ab_1e5e_ed00_0006);
    let planes = [
        ("blk.25.attn_q.weight", 6656_usize, 4096_usize),
        ("blk.25.attn_k.weight", 6656, 256),
        ("blk.25.attn_v.weight", 6656, 256),
        ("blk.25.attn_gate.weight", 6656, 4096),
        ("blk.25.attn_output.weight", 4096, 6656),
        ("blk.25.ffn_gate.weight", 6656, 19_968),
        ("blk.25.ffn_up.weight", 6656, 19_968),
        ("blk.25.ffn_down.weight", 19_968, 6656),
        ("output.weight", 6656, 202_048),
    ];
    for (name, columns, rows) in planes {
        let plane = read_tensor(path, &tensors, name);
        let shape = Q4kRunsShape::admit(&plane, rows as u32, columns as u32)
            .unwrap_or_else(|error| panic!("{name}: {error:?}"));
        let most = if rows > 100_000 { 64 } else { 512 };
        let x = activations(&mut numbers, most, columns);
        let want = oracle(&plane, rows, columns, &x);
        for (shape, weights) in both_orders(&opened.device, &plane, shape) {
            for tokens in [1_usize, 2, 16, 40, 64, 512] {
                if tokens > most {
                    continue;
                }
                let input = quantize(pair, &x[..tokens * columns], columns);
                let got = product(pair, None, shape, &weights, &input, tokens);
                assert_product(
                    &got,
                    &want[..tokens * rows],
                    &format!("{name}, {tokens} tokens"),
                );
            }
        }
        eprintln!(
            "{name} ({columns} -> {rows}): equal at 1, 2, 16, 40, 64{} tokens",
            if most > 64 { " and 512" } else { "" }
        );
    }
}

/// The seconds a dispatch of `batch` took, its dispatches run back to back in one command buffer (one per copy of the
/// weights, so each reads its weights from memory, not the cache).
fn per_dispatch(device: &MetalDevice, batch: &[crate::device::MetalDispatch<'_>]) -> f64 {
    device.run(batch).expect("ran").gpu_seconds / batch.len() as f64
}

/// The best of `rounds` runs of `once`.
fn best_seconds(rounds: usize, mut once: impl FnMut() -> f64) -> f64 {
    (0..rounds).map(|_| once()).fold(f64::MAX, f64::min)
}

/// **Diagnostic, not a gate result: the token-int8 products' speed on Muse Glimmer's shapes** (M5 Max, random one-run
/// planes rotated past the cache, the best of six runs): ms a product and GB/s of weights read for the product
/// ([`TokenInt8Kernel::of`]'s kernel) at 1 and 4 tokens beside the float Q4_K decode tile (`gemv_nax_decode`, half input) and the vector product
/// (`gemv_vec_mv`) at one token, and the matrix units at 512 tokens beside the half Q4_K prompt product (`gemm_mpp_f16`)
/// and the W8A8 block product (`i8_block_gemm`), in TFLOPS. Run alone.
#[test]
#[ignore = "opens the Metal device; diagnostic timing"]
#[allow(clippy::too_many_lines)]
fn token_int8_speed() {
    use crate::shape::{BlockFormat, GemmShape, GemvShape};
    let opened = open!();
    let (device, kernels) = (&opened.device, &opened.kernels);
    let mut numbers = Numbers(0x51ab_1e5e_ed00_0007);
    eprintln!(
        "shape | K -> N | MB | quantise 1 / 512 us | int8 1 token ms (GB/s) | int8 4 tokens ms | nax_decode f16 t1 ms (GB/s) | vec_mv t1 ms (GB/s) | int8 gemm 512 ms (TFLOPS) | mpp f16 512 ms (TFLOPS) | i8_block 512 ms (TFLOPS)"
    );
    for (name, columns, rows) in &MUSE_GLIMMER_SHAPES[..6] {
        let (columns, rows) = (*columns, *rows);
        let block = one_run_plane(&mut numbers, rows, columns);
        let bytes = block.len();
        let copies = (1_usize << 30).div_ceil(bytes).clamp(2, 64);
        let planes: Vec<MetalBuffer> = (0..copies).map(|_| filled(device, &block)).collect();
        let shape = Q4kRunsShape::admit(&block, rows as u32, columns as u32).expect("admitted");
        let gemv = GemvShape::new(BlockFormat::Q4K, rows as u32, columns as u32).expect("gemv");
        let x = activations(&mut numbers, 512, columns);
        let input = quantize((device, kernels), &x, columns);
        let half: Vec<u8> = x
            .iter()
            .flat_map(|v| tenta_quant::f32_to_fp16(*v).to_le_bytes())
            .collect();
        let half = filled(device, &half);
        let source = filled(device, &floats_bytes(&x));
        let mut outputs: Vec<MetalBuffer> = (0..copies)
            .map(|_| filled(device, &vec![0; 512 * rows * 4]))
            .collect();
        let rate = |seconds: f64| bytes as f64 / seconds / 1e9;
        let flops = |seconds: f64| 2.0 * 512.0 * rows as f64 * columns as f64 / seconds / 1e12;
        // sixteen quantisations back to back, each to its own outputs, so the clock is the work's, not a lone dispatch's
        let quantise = |tokens: usize| {
            let mut outputs: Vec<[MetalBuffer; 3]> = (0..16)
                .map(|_| {
                    [
                        filled(device, &vec![0; tokens * columns]),
                        filled(device, &vec![0; tokens * columns / 64]),
                        filled(device, &vec![0; tokens * 4]),
                    ]
                })
                .collect();
            best_seconds(8, || {
                let batch: Vec<_> = outputs
                    .iter_mut()
                    .map(|[codes, sums, scales]| {
                        kernels
                            .token_int8_quantize(
                                (tokens as u32, columns as u32),
                                &source,
                                codes,
                                sums,
                                scales,
                            )
                            .expect("quantise")
                    })
                    .collect();
                per_dispatch(device, &batch)
            })
        };
        let mut int8 = |kernel: TokenInt8Kernel, tokens: u32| {
            best_seconds(6, || {
                let batch: Vec<_> = planes
                    .iter()
                    .zip(outputs.iter_mut())
                    .map(|(plane, output)| {
                        kernels
                            .token_int8_product_on(
                                kernel,
                                shape,
                                tokens,
                                (plane, &input.codes, &input.sums, &input.scales),
                                output,
                            )
                            .expect("int8")
                    })
                    .collect();
                per_dispatch(device, &batch)
            })
        };
        let vec1 = int8(TokenInt8Kernel::of(shape, 1), 1);
        let vec4 = int8(TokenInt8Kernel::of(shape, 4), 4);
        let gemm = int8(TokenInt8Kernel::of(shape, 512), 512);
        // after the products, so the device is at its working clock (a lone short burst after the planes are written
        // reads its idle clock)
        let (q1, q512) = (quantise(1), quantise(512));
        let nax = best_seconds(6, || {
            let batch: Vec<_> = planes
                .iter()
                .zip(outputs.iter_mut())
                .map(|(plane, output)| {
                    kernels
                        .gemv_nax_decode(gemv, 1, plane, &half, output)
                        .expect("nax")
                })
                .collect();
            per_dispatch(device, &batch)
        });
        let vec_mv = best_seconds(6, || {
            let batch: Vec<_> = planes
                .iter()
                .zip(outputs.iter_mut())
                .map(|(plane, output)| {
                    kernels
                        .gemv_vec_mv(1, 1, gemv, plane, &half, output)
                        .expect("vec_mv")
                })
                .collect();
            per_dispatch(device, &batch)
        });
        let (prompt, block_product) = if rows > 100_000 {
            (f64::NAN, f64::NAN)
        } else {
            let gemm_shape =
                GemmShape::new(BlockFormat::Q4K, 512, rows as u32, columns as u32).expect("gemm");
            let prompt = best_seconds(6, || {
                let batch: Vec<_> = planes
                    .iter()
                    .zip(outputs.iter_mut())
                    .map(|(plane, output)| {
                        kernels
                            .gemm_mpp_f16(gemm_shape, plane, &half, output)
                            .expect("mpp")
                    })
                    .collect();
                per_dispatch(device, &batch)
            });
            let count = 512 * columns;
            let mut codes = filled(device, &vec![0; count]);
            let mut scales = filled(device, &vec![0; count / 8]);
            let mut sums = filled(device, &vec![0; count / 8]);
            device
                .run(&[kernels
                    .quantize_act_q8_blocks(
                        (512, columns as u32),
                        &source,
                        &mut codes,
                        &mut scales,
                        &mut sums,
                    )
                    .expect("q8 blocks")])
                .expect("ran");
            let block_product = best_seconds(6, || {
                let batch: Vec<_> = planes
                    .iter()
                    .zip(outputs.iter_mut())
                    .map(|(plane, output)| {
                        kernels
                            .i8_block_gemm(gemv, 512, plane, &codes, &scales, &sums, output)
                            .expect("i8 block")
                    })
                    .collect();
                per_dispatch(device, &batch)
            });
            (prompt, block_product)
        };
        eprintln!(
            "{name} | {columns} -> {rows} | {:.1} | {:.1} / {:.1} | {:.4} ({:.0}) | {:.4} | {:.4} ({:.0}) | {:.4} ({:.0}) | {:.3} ({:.1}) | {:.3} ({:.1}) | {:.3} ({:.1})",
            bytes as f64 / 1e6,
            q1 * 1e6,
            q512 * 1e6,
            vec1 * 1e3,
            rate(vec1),
            vec4 * 1e3,
            nax * 1e3,
            rate(nax),
            vec_mv * 1e3,
            rate(vec_mv),
            gemm * 1e3,
            flops(gemm),
            prompt * 1e3,
            flops(prompt),
            block_product * 1e3,
            flops(block_product),
        );
    }
}

/// **Diagnostic, not a gate result: every token-int8 product kernel's ms on Muse Glimmer's shapes at 1 to 8 tokens on
/// every kernel and at 16 to 512 on the matrix tiles** (M5 Max, random one-run planes rotated past the cache, the best of six runs), the table
/// [`TokenInt8Kernel::of`] is chosen from. Run alone.
#[test]
#[ignore = "opens the Metal device; diagnostic timing"]
fn token_int8_kernel_grid() {
    let opened = open!();
    let (device, kernels) = (&opened.device, &opened.kernels);
    let mut numbers = Numbers(0x51ab_1e5e_ed00_0008);
    for (name, columns, rows) in &MUSE_GLIMMER_SHAPES[..6] {
        let (columns, rows) = (*columns, *rows);
        let block = one_run_plane(&mut numbers, rows, columns);
        let bytes = block.len();
        let copies = (1_usize << 30).div_ceil(bytes).clamp(2, 64);
        let planes: Vec<MetalBuffer> = (0..copies).map(|_| filled(device, &block)).collect();
        let shape = Q4kRunsShape::admit(&block, rows as u32, columns as u32).expect("admitted");
        let x = activations(&mut numbers, 512, columns);
        let input = quantize((device, kernels), &x, columns);
        let mut outputs: Vec<MetalBuffer> = (0..copies)
            .map(|_| filled(device, &vec![0; 512 * rows * 4]))
            .collect();
        eprintln!(
            "{name} {columns} -> {rows} ({:.1} MB): ms",
            bytes as f64 / 1e6
        );
        let time = |outputs: &mut [MetalBuffer], kernel: TokenInt8Kernel, tokens: u32| {
            best_seconds(6, || {
                let batch: Vec<_> = planes
                    .iter()
                    .zip(outputs.iter_mut())
                    .map(|(plane, output)| {
                        kernels
                            .token_int8_product_on(
                                kernel,
                                shape,
                                tokens,
                                (plane, &input.codes, &input.sums, &input.scales),
                                output,
                            )
                            .expect("int8")
                    })
                    .collect();
                per_dispatch(device, &batch)
            }) * 1e3
        };
        for tokens in 2..=8_u32 {
            let input = quantize((device, kernels), &x[..tokens as usize * columns], columns);
            let mut line = format!("  {tokens:>3} tokens:");
            for groups in [2_u32, 4] {
                let ms = best_seconds(6, || {
                    let batch: Vec<_> = planes
                        .iter()
                        .zip(outputs.iter_mut())
                        .map(|(plane, output)| {
                            kernels
                                .token_int8_product_on(
                                    TokenInt8Kernel::Native { groups },
                                    shape,
                                    tokens,
                                    (plane, &input.codes, &input.sums, &input.scales),
                                    output,
                                )
                                .expect("int8")
                        })
                        .collect();
                    per_dispatch(device, &batch)
                }) * 1e3;
                line += &format!(" native{groups} {ms:.4} |");
            }
            eprintln!("{line}");
        }
        for tokens in [1_u32, 2, 3, 4, 8] {
            let tile = [1_u32, 2, 4, 8]
                .into_iter()
                .find(|t| *t >= tokens)
                .unwrap_or(8);
            let mut line = format!("  {tokens:>3} tokens:");
            for lanes in [8_u32, 32] {
                let ms = time(
                    &mut outputs,
                    TokenInt8Kernel::Vector {
                        tokens: tile,
                        lanes,
                    },
                    tokens,
                );
                line += &format!(" vec t{tile} l{lanes} {ms:.4} |");
            }
            for (bm, bn) in [(16_u32, 16_u32), (32, 16), (32, 32)] {
                let ms = time(
                    &mut outputs,
                    TokenInt8Kernel::Matrix {
                        tokens: bm,
                        rows: bn,
                    },
                    tokens,
                );
                line += &format!(" mat{bm}x{bn} {ms:.4} |");
            }
            eprintln!("{line}");
        }
        for tokens in [16_u32, 32, 64, 512] {
            if rows > 100_000 && tokens > 64 {
                continue;
            }
            let mut line = format!("  {tokens:>3} tokens:");
            for (bm, bn) in [(32_u32, 32_u32), (64, 64), (128, 64)] {
                let ms = time(
                    &mut outputs,
                    TokenInt8Kernel::Matrix {
                        tokens: bm,
                        rows: bn,
                    },
                    tokens,
                );
                line += &format!(" mat{bm}x{bn} {ms:.4} |");
            }
            eprintln!("{line}");
        }
    }
}

/// **Diagnostic, not a gate result: a product over a plane in the file's order and over the laid one**, us, the kernel
/// [`TokenInt8Kernel::of`] names for each, the two orders in turns (M5 Max, random one-run planes rotated past the cache,
/// the best of eight runs), every answer of the two compared. Run alone.
#[test]
#[ignore = "opens the Metal device; diagnostic timing"]
fn token_int8_order_speed() {
    let opened = open!();
    let (device, kernels) = (&opened.device, &opened.kernels);
    let mut numbers = Numbers(0x51ab_1e5e_ed00_0033);
    for (name, columns, rows) in &MUSE_GLIMMER_SHAPES[..5] {
        let (columns, rows) = (*columns, *rows);
        let plane = one_run_plane(&mut numbers, rows, columns);
        let shape = Q4kRunsShape::admit(&plane, rows as u32, columns as u32).expect("admitted");
        let copies = (1_usize << 30).div_ceil(plane.len()).clamp(2, 64);
        let planes: Vec<_> = (0..copies)
            .map(|_| both_orders(device, &plane, shape))
            .collect();
        for tokens in [1_usize, 2, 3, 4, 8, 16, 32, 64, 128, 256, 512] {
            let x = activations(&mut numbers, tokens, columns);
            let input = quantize((device, kernels), &x, columns);
            let mut outputs: Vec<MetalBuffer> = (0..copies)
                .map(|_| filled(device, &vec![0; tokens * rows * 4]))
                .collect();
            let mut best = [f64::MAX; 2];
            let mut answers = [Vec::new(), Vec::new()];
            for _ in 0..8 {
                for order in 0..2 {
                    let batch: Vec<_> = planes
                        .iter()
                        .zip(outputs.iter_mut())
                        .map(|(plane, output)| {
                            let (shape, weights) = &plane[order];
                            kernels
                                .token_int8_product(
                                    *shape,
                                    tokens as u32,
                                    weights,
                                    &input.codes,
                                    &input.sums,
                                    &input.scales,
                                    output,
                                )
                                .expect("the product")
                        })
                        .collect();
                    best[order] = best[order].min(per_dispatch(device, &batch));
                    drop(batch);
                    answers[order] = words_of(&outputs[0], tokens * rows);
                }
            }
            assert!(answers[0] == answers[1], "{name}, {tokens} tokens");
            eprintln!(
                "ORDER {name:14} {tokens:>3} tokens: {:8.1} -> {:8.1} us, {:+.1} %, {:?}",
                best[0] * 1e6,
                best[1] * 1e6,
                (best[1] / best[0] - 1.0) * 100.0,
                TokenInt8Kernel::of(planes[0][1].0, tokens as u32)
            );
        }
    }
}
