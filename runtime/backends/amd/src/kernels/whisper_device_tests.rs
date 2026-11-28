// =============================================================================
// File: whisper_device_tests.rs
// Description: The Whisper programs on the card against host definitions in f64 (TF-P02-129 slice S1): the product in every store and epilogue, batched and strided, its row invariance; LayerNorm, the score softmax, the decoder attention over two seats, the token gather and the key/value store; and the vision tower's three (ADR-0065 S1): the tanh GELU epilogue, the flash attention over heads padded to 80 and the rotary by a table. Every test opens /dev/kfd and is ignored by the gate.
// Example: cargo test -p tenta-backend-amd --lib whisper_device -- --ignored --nocapture --test-threads=1
// =============================================================================

//! **The truth is the definition**, evaluated in `f64` from the same half-precision inputs the card
//! reads. A product is held to `|y − y_ref| ≤ 2⁻²⁰ Σₖ|w x| + 2⁻⁴⁰`, the `f32` accumulation of at
//! most a few thousand exact products; a half output to one unit in the last place of the
//! reference's own rounding; the GELU epilogue to the A&S 7.1.28 bound beside it, the tanh GELU to
//! the `f32` evaluation of its exponential and reciprocal beside it.

use super::whisper_runner::{
    AttentionArgs, GeluForm, GemmArgs, GemmStore, WhisperRunner, embed_args, flash_d80_args,
    half_bits, half_value, kv_store_args, layer_norm_args, rotary_table_args,
};
use crate::emitter::whisper_program::WhisperKernel;
use crate::memory::{MemoryBuffer, MemoryKind};
use crate::submit::NativeContext;
use std::io;

struct Card {
    context: NativeContext,
    runner: WhisperRunner,
    buffers: Vec<MemoryBuffer>,
}

#[derive(Clone, Copy)]
struct Buffer {
    index: usize,
    va: u64,
    bytes: usize,
}

impl Card {
    fn open() -> io::Result<Self> {
        let context = NativeContext::open_primary()?;
        let runner = WhisperRunner::open(&context)?;
        Ok(Self {
            context,
            runner,
            buffers: Vec::new(),
        })
    }

    fn upload(&mut self, bytes: &[u8]) -> io::Result<Buffer> {
        let size = (bytes.len().max(4) as u64).div_ceil(4096) * 4096;
        let mut buffer = MemoryBuffer::allocate(&self.context, size, MemoryKind::DeviceData)?;
        let pattern: Vec<u8> = (0..size as usize)
            .map(|at| [0xde, 0xad, 0xbe, 0x7f][at % 4])
            .collect();
        buffer.write(0, &pattern)?;
        buffer.write(0, bytes)?;
        let handle = Buffer {
            index: self.buffers.len(),
            va: buffer.va(),
            bytes: bytes.len(),
        };
        self.buffers.push(buffer);
        Ok(handle)
    }

    fn output(&mut self, bytes: usize) -> io::Result<Buffer> {
        let pattern: Vec<u8> = (0..bytes)
            .map(|at| [0xde, 0xad, 0xbe, 0x7f][at % 4])
            .collect();
        self.upload(&pattern)
    }

    fn read(&self, buffer: Buffer) -> io::Result<Vec<u8>> {
        let mut bytes = vec![0_u8; buffer.bytes];
        self.buffers[buffer.index].read(0, &mut bytes)?;
        Ok(bytes)
    }

    fn floats(&self, buffer: Buffer) -> io::Result<Vec<f32>> {
        Ok(self
            .read(buffer)?
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect())
    }

    fn halves(&self, buffer: Buffer) -> io::Result<Vec<u16>> {
        Ok(self
            .read(buffer)?
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| u16::from_le_bytes(*c))
            .collect())
    }
}

struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }

    fn halves(&mut self, count: usize, scale: f32) -> Vec<u16> {
        (0..count).map(|_| half_bits(self.next() * scale)).collect()
    }

    fn floats(&mut self, count: usize, scale: f32) -> Vec<f32> {
        (0..count).map(|_| self.next() * scale).collect()
    }
}

fn half_bytes(values: &[u16]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn float_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn u32_bytes(values: &[u32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// The A&S 7.1.28 GELU in f64, the programs' definition.
fn gelu_as(x: f64) -> f64 {
    let a = [
        0.070_523_078_4,
        0.042_282_012_3,
        0.009_270_527_2,
        0.000_152_014_3,
        0.000_276_567_2,
        0.000_043_063_8,
    ];
    let z = x.abs() * std::f64::consts::FRAC_1_SQRT_2;
    let mut p = a[5];
    for c in a[..5].iter().rev() {
        p = p * z + c;
    }
    p = p * z + 1.0;
    let q = 1.0 / p.powi(16);
    let r = if x < 0.0 { q } else { 2.0 - q };
    0.5 * x * r
}

/// The tanh GELU in f64, `0.5 x (1 + tanh(√(2/π) (x + 0.044715 x³)))`, as written.
fn gelu_tanh(x: f64) -> f64 {
    let u = (2.0 / std::f64::consts::PI).sqrt() * (x + 0.044_715 * x * x * x);
    0.5 * x * (1.0 + u.tanh())
}

/// The epilogue's GELU of `form` in f64.
fn gelu_of(form: GeluForm, x: f64) -> f64 {
    match form {
        GeluForm::Erf => gelu_as(x),
        GeluForm::Tanh => gelu_tanh(x),
    }
}

/// A half output against the reference: at most one unit in the last place apart.
fn half_close(got: u16, want: f64) -> bool {
    let reference = half_bits(want as f32);
    (i32::from(got) - i32::from(reference)).abs() <= 1
        || (half_value(got) as f64 - want).abs() <= 1e-7
}

/// One product on the card against the f64 definition, every store and epilogue.
#[allow(clippy::too_many_lines, clippy::too_many_arguments)]
fn run_product(
    card: &mut Card,
    kernel: WhisperKernel,
    n: u32,
    m: u32,
    k: u32,
    store: GemmStore,
    gelu: Option<GeluForm>,
    bias: bool,
    residual: bool,
) -> io::Result<Vec<f32>> {
    let mut lcg = Lcg(u64::from(n * 7 + m * 13 + k));
    let (nu, mu, ku) = (n as usize, m as usize, k as usize);
    let w = lcg.halves(nu * ku, 1.0);
    let x = lcg.halves(mu * ku, 2.0);
    let padded = nu.next_multiple_of(8);
    let mut b = lcg.floats(padded, 0.5);
    b[nu..].fill(0.0);
    let ldc = match store {
        GemmStore::HalfTransposed => mu.next_multiple_of(8),
        _ => padded,
    };
    let c_rows = match store {
        GemmStore::HalfTransposed => padded,
        _ => mu,
    };
    let r = lcg.floats(c_rows * ldc, 3.0);
    let wb = card.upload(&half_bytes(&w))?;
    let xb = card.upload(&half_bytes(&x))?;
    let bb = card.upload(&float_bytes(&b))?;
    let rb = card.upload(&float_bytes(&r))?;
    let width = if store == GemmStore::Single { 4 } else { 2 };
    let cb = card.output(c_rows * ldc * width)?;
    let mut args = GemmArgs::plain(wb.va, xb.va, cb.va, n, m, k);
    args.ldc = ldc as u32;
    args.store = store;
    args.gelu = gelu.is_some();
    args.gelu_form = gelu.unwrap_or_default();
    if bias {
        args.bias = bb.va;
    }
    if residual {
        args.residual = rb.va;
    }
    let (bytes, groups) = args.encode(kernel)?;
    card.runner.push(kernel, groups, &bytes)?;
    card.runner.flush()?;
    let got: Vec<f32> = if store == GemmStore::Single {
        card.floats(cb)?
    } else {
        card.halves(cb)?.into_iter().map(half_value).collect()
    };
    let mut worst = 0.0_f64;
    for row in 0..mu {
        for column in 0..nu {
            let (mut sum, mut magnitude) = (0.0_f64, 0.0_f64);
            for depth in 0..ku {
                let product = f64::from(half_value(w[column * ku + depth]))
                    * f64::from(half_value(x[row * ku + depth]));
                sum += product;
                magnitude += product.abs();
            }
            if bias {
                sum += f64::from(b[column]);
            }
            // the tanh form's exponential and reciprocal are each one f32 rounding of an argument
            // near the pre-activation's own size
            let mut evaluation = 0.0;
            if let Some(form) = gelu {
                if form == GeluForm::Tanh {
                    evaluation = 8.0 * f64::from(f32::EPSILON) * sum.abs();
                }
                sum = gelu_of(form, sum);
            }
            let at = match store {
                GemmStore::HalfTransposed => column * ldc + row,
                _ => row * ldc + column,
            };
            if residual && store == GemmStore::Single {
                sum += f64::from(r[at]);
            }
            let value = f64::from(got[at]);
            let bound = magnitude * 2.0_f64.powi(-20) + 2.0_f64.powi(-40) + evaluation;
            let close = if store == GemmStore::Single {
                (value - sum).abs() <= bound + 4.0 * f64::from(f32::EPSILON) * sum.abs()
            } else {
                half_close(half_bits(got[at]), sum)
                    || (value - sum).abs() <= bound + sum.abs() / 1024.0
            };
            assert!(
                close,
                "{kernel:?} {store:?} gelu={gelu:?} n={n} m={m} k={k} at ({row}, {column}): {value} against {sum}"
            );
            worst = worst.max((value - sum).abs());
        }
    }
    println!(
        "whisper-s1 product {kernel:?} {store:?} gelu={gelu:?} bias={bias} residual={residual} n={n} m={m} k={k} worst={worst:.3e}"
    );
    card.buffers.clear();
    Ok(got)
}

#[test]
#[ignore = "opens /dev/kfd"]
fn the_product_matches_its_definition_in_every_store() -> io::Result<()> {
    let mut card = Card::open()?;
    for kernel in [
        WhisperKernel::Gemm4x4,
        WhisperKernel::Gemm4x1,
        WhisperKernel::Gemm1x1s8,
    ] {
        for (n, m, k) in [
            (16, 16, 16),
            (64, 64, 32),
            (200, 37, 48),
            (130, 1, 240),
            (51, 70, 64),
            (16, 16, 128),
            (130, 1, 256),
            (200, 37, 384),
            (51, 3, 640),
        ] {
            // the staged product takes a k of whole stages of 128
            if kernel == WhisperKernel::Gemm1x1s8 && k % 128 != 0 {
                continue;
            }
            run_product(
                &mut card,
                kernel,
                n,
                m,
                k,
                GemmStore::Single,
                None,
                false,
                false,
            )?;
            run_product(
                &mut card,
                kernel,
                n,
                m,
                k,
                GemmStore::Single,
                Some(GeluForm::Erf),
                true,
                true,
            )?;
            run_product(
                &mut card,
                kernel,
                n,
                m,
                k,
                GemmStore::Half,
                Some(GeluForm::Erf),
                true,
                false,
            )?;
            run_product(
                &mut card,
                kernel,
                n,
                m,
                k,
                GemmStore::Single,
                None,
                true,
                true,
            )?;
            run_product(
                &mut card,
                kernel,
                n,
                m,
                k,
                GemmStore::HalfTransposed,
                None,
                true,
                false,
            )?;
        }
    }
    Ok(())
}

/// **A row's product does not depend on the rows beside it**: row `r` of a product of 37 rows is
/// the product of that row alone, bit for bit, in both programs.
#[test]
#[ignore = "opens /dev/kfd"]
fn a_row_of_the_product_is_the_row_alone() -> io::Result<()> {
    let mut card = Card::open()?;
    let (n, m, k) = (200_u32, 37_u32, 1280_u32);
    let mut lcg = Lcg(99);
    let w = lcg.halves((n * k) as usize, 0.1);
    let x = lcg.halves((m * k) as usize, 1.0);
    let wb = card.upload(&half_bytes(&w))?;
    let xb = card.upload(&half_bytes(&x))?;
    let mut answers = Vec::new();
    for kernel in [
        WhisperKernel::Gemm4x4,
        WhisperKernel::Gemm4x1,
        WhisperKernel::Gemm1x1s8,
    ] {
        let all = card.output((m * n.next_multiple_of(8) * 4) as usize)?;
        let mut args = GemmArgs::plain(wb.va, xb.va, all.va, n, m, k);
        args.ldc = n.next_multiple_of(8);
        let (bytes, groups) = args.encode(kernel)?;
        card.runner.push(kernel, groups, &bytes)?;
        card.runner.flush()?;
        let whole = card.floats(all)?;
        for row in [0_u32, 5, 36] {
            let one = card.output((n.next_multiple_of(8) * 4) as usize)?;
            let mut alone = GemmArgs::plain(wb.va, xb.va + u64::from(row * k * 2), one.va, n, 1, k);
            alone.ldc = n.next_multiple_of(8);
            let (bytes, groups) = alone.encode(kernel)?;
            card.runner.push(kernel, groups, &bytes)?;
            card.runner.flush()?;
            let single = card.floats(one)?;
            let stride = n.next_multiple_of(8) as usize;
            for column in 0..n as usize {
                assert_eq!(
                    single[column].to_bits(),
                    whole[row as usize * stride + column].to_bits(),
                    "{kernel:?} row {row} column {column}"
                );
            }
        }
        answers.push(whole);
    }
    let stride = n.next_multiple_of(8) as usize;
    for row in 0..m as usize {
        for column in 0..n as usize {
            for other in &answers[1..] {
                assert_eq!(
                    answers[0][row * stride + column].to_bits(),
                    other[row * stride + column].to_bits(),
                    "the programs at ({row}, {column})"
                );
            }
        }
    }
    println!("whisper-s1 row-invariance n={n} m={m} k={k} identical=both-programs");
    Ok(())
}

/// **A batched, strided product**: the encoder's scores `S[h] = K_h Q_hᵀ` over heads of a packed
/// `[positions][d]` pair, and `O[h] = V_hᵀ P_h` into columns of one output.
#[test]
#[ignore = "opens /dev/kfd"]
fn a_batched_strided_product_is_each_batch_alone() -> io::Result<()> {
    let mut card = Card::open()?;
    let (positions, heads, d) = (70_u32, 3_u32, 192_u32);
    let mut lcg = Lcg(5);
    let q = lcg.halves((positions * d) as usize, 1.0);
    let kk = lcg.halves((positions * d) as usize, 1.0);
    let qb = card.upload(&half_bytes(&q))?;
    let kb = card.upload(&half_bytes(&kk))?;
    let ld = positions.next_multiple_of(8);
    let sb = card.output((heads * positions * ld * 4) as usize)?;
    let args = GemmArgs {
        w: kb.va,
        x: qb.va,
        c: sb.va,
        bias: 0,
        residual: 0,
        n: positions,
        m: positions,
        k: 64,
        ldw: d,
        ldx: d,
        ldc: ld,
        gelu: false,
        gelu_form: GeluForm::Erf,
        store: GemmStore::Single,
        batches: heads,
        batch_w: 64,
        batch_x: 64,
        batch_c: positions * ld,
    };
    let (bytes, groups) = args.encode(WhisperKernel::Gemm4x4)?;
    card.runner.push(WhisperKernel::Gemm4x4, groups, &bytes)?;
    card.runner.flush()?;
    let s = card.floats(sb)?;
    for h in 0..heads as usize {
        for query in 0..positions as usize {
            for key in 0..positions as usize {
                let mut sum = 0.0_f64;
                for i in 0..64 {
                    sum += f64::from(half_value(kk[key * d as usize + 64 * h + i]))
                        * f64::from(half_value(q[query * d as usize + 64 * h + i]));
                }
                let got = s[h * (positions * ld) as usize + query * ld as usize + key];
                assert!(
                    (f64::from(got) - sum).abs() < 1e-4,
                    "head {h} ({query}, {key})"
                );
            }
        }
    }
    println!("whisper-s1 batched heads={heads} positions={positions} ok");
    Ok(())
}

#[test]
#[ignore = "opens /dev/kfd"]
fn layer_norm_matches_its_definition() -> io::Result<()> {
    let mut card = Card::open()?;
    for width in [128_u32, 384, 512, 768, 1024, 1280] {
        let rows = 7_usize;
        let w = width as usize;
        let mut lcg = Lcg(u64::from(width));
        let x: Vec<f32> = (0..rows * w)
            .map(|i| lcg.next() * 3.0 + (i % 5) as f32)
            .collect();
        let gain = lcg.floats(w, 2.0);
        let bias = lcg.floats(w, 0.5);
        let xb = card.upload(&float_bytes(&x))?;
        let gb = card.upload(&float_bytes(&gain))?;
        let bb = card.upload(&float_bytes(&bias))?;
        let yb = card.output(rows * w * 2)?;
        let args = layer_norm_args(xb.va, gb.va, bb.va, yb.va, width, 1e-5)?;
        card.runner
            .push(WhisperKernel::LayerNorm, rows as u32, &args)?;
        card.runner.flush()?;
        let y = card.halves(yb)?;
        for row in 0..rows {
            let values = &x[row * w..(row + 1) * w];
            let mean = values.iter().map(|v| f64::from(*v)).sum::<f64>() / f64::from(width);
            let var = values
                .iter()
                .map(|v| (f64::from(*v) - mean).powi(2))
                .sum::<f64>()
                / f64::from(width);
            let inverse = 1.0 / (var + 1e-5).sqrt();
            for c in 0..w {
                let want = (f64::from(values[c]) - mean) * inverse * f64::from(gain[c])
                    + f64::from(bias[c]);
                assert!(
                    half_close(y[row * w + c], want),
                    "width {width} ({row}, {c}): {} against {want}",
                    half_value(y[row * w + c])
                );
            }
        }
        println!("whisper-s1 layer-norm width={width} rows={rows} ok");
        card.buffers.clear();
    }
    Ok(())
}

#[test]
#[ignore = "opens /dev/kfd"]
fn attention_over_two_seats_matches_its_definition() -> io::Result<()> {
    let mut card = Card::open()?;
    let (heads, d) = (6_u32, 384_u32);
    let context = 1500_usize;
    let seats = 2_usize;
    let du = d as usize;
    let mut lcg = Lcg(17);
    let keys = lcg.halves(seats * context * du, 1.0);
    let values = lcg.halves(seats * context * du, 1.0);
    let lengths: Vec<u32> = vec![1, 2, 31, 32, 33, 448, 1500, 1499, 0, 255, 256, 257];
    let row_seats: Vec<u32> = vec![0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 1, 1];
    let rows = lengths.len();
    let q = lcg.floats(rows * du, 2.0);
    let kb = card.upload(&half_bytes(&keys))?;
    let vb = card.upload(&half_bytes(&values))?;
    let qb = card.upload(&float_bytes(&q))?;
    let seat_b = card.upload(&u32_bytes(&row_seats))?;
    let len_b = card.upload(&u32_bytes(&lengths))?;
    let ob = card.output(rows * du * 2)?;
    let args = AttentionArgs {
        q: qb.va,
        keys: kb.va,
        values: vb.va,
        seats: seat_b.va,
        lengths: len_b.va,
        out: ob.va,
        heads,
        d,
        seat_stride: (context * du) as u32,
        scale: 0.125,
    }
    .encode()?;
    card.runner
        .push(WhisperKernel::Attention, rows as u32 * heads, &args)?;
    card.runner.flush()?;
    let out = card.halves(ob)?;
    for row in 0..rows {
        let seat = row_seats[row] as usize;
        let length = lengths[row] as usize;
        for h in 0..heads as usize {
            let score = |j: usize| -> f64 {
                (0..64)
                    .map(|i| {
                        f64::from(q[row * du + 64 * h + i])
                            * f64::from(half_value(keys[seat * context * du + j * du + 64 * h + i]))
                    })
                    .sum::<f64>()
                    * 0.125
            };
            let scores: Vec<f64> = (0..length).map(score).collect();
            let max = scores.iter().fold(f64::NEG_INFINITY, |a, s| a.max(*s));
            let weights: Vec<f64> = scores.iter().map(|s| (s - max).exp()).collect();
            let total: f64 = weights.iter().sum();
            for i in 0..64 {
                let want: f64 = (0..length)
                    .map(|j| {
                        weights[j]
                            * f64::from(half_value(
                                values[seat * context * du + j * du + 64 * h + i],
                            ))
                    })
                    .sum::<f64>()
                    / total;
                // a row of no keys answers zeros
                let want = if length == 0 { 0.0 } else { want };
                let got = out[row * du + 64 * h + i];
                assert!(
                    (f64::from(half_value(got)) - want).abs() <= want.abs() * 2e-3 + 2e-4,
                    "row {row} head {h} element {i}: {} against {want}",
                    half_value(got)
                );
            }
        }
    }
    println!("whisper-s1 attention rows={rows} heads={heads} lengths={lengths:?} ok");
    Ok(())
}

/// **The encoder's flash attention against the definition** (S4): every head of a bidirectional
/// attention over all positions, the padded rows finite and never answered.
#[test]
#[ignore = "opens /dev/kfd"]
fn flash_attention_matches_its_definition() -> io::Result<()> {
    let mut card = Card::open()?;
    for (positions, heads) in [(1500_usize, 6_usize), (70, 2), (16, 1), (33, 3)] {
        let d = 64 * heads;
        let rows = positions.next_multiple_of(32);
        let padded = positions.next_multiple_of(16);
        let mut lcg = Lcg((positions * 31 + heads) as u64);
        let mut q = lcg.halves(rows * d, 2.0);
        let k = lcg.halves(rows * d, 2.0);
        let v = lcg.halves(positions * d, 1.0);
        // the padded query rows are finite garbage the program must never answer
        for value in q.iter_mut().skip(positions * d) {
            *value = half_bits(7.0);
        }
        let mut vt = vec![0_u16; d * padded];
        for key in 0..positions {
            for c in 0..d {
                vt[c * padded + key] = v[key * d + c];
            }
        }
        let qb = card.upload(&half_bytes(&q))?;
        let kb = card.upload(&half_bytes(&k))?;
        let vb = card.upload(&half_bytes(&vt))?;
        let ob = card.output(rows * d * 2)?;
        let (args, groups) = super::whisper_runner::flash_args(
            qb.va,
            kb.va,
            vb.va,
            ob.va,
            positions as u32,
            d as u32,
            padded as u32,
            heads as u32,
            0.125,
        )?;
        card.runner.push(WhisperKernel::Flash, groups, &args)?;
        card.runner.flush()?;
        let out = card.halves(ob)?;
        let mut worst = 0.0_f64;
        for h in 0..heads {
            for query in 0..positions {
                let scores: Vec<f64> = (0..positions)
                    .map(|key| {
                        (0..64)
                            .map(|i| {
                                f64::from(half_value(q[query * d + 64 * h + i]))
                                    * f64::from(half_value(k[key * d + 64 * h + i]))
                            })
                            .sum::<f64>()
                            * 0.125
                    })
                    .collect();
                let max = scores.iter().fold(f64::NEG_INFINITY, |a, s| a.max(*s));
                let weights: Vec<f64> = scores.iter().map(|s| (s - max).exp()).collect();
                let total: f64 = weights.iter().sum();
                for i in 0..64 {
                    let want: f64 = (0..positions)
                        .map(|key| weights[key] * f64::from(half_value(v[key * d + 64 * h + i])))
                        .sum::<f64>()
                        / total;
                    let got = f64::from(half_value(out[query * d + 64 * h + i]));
                    worst = worst.max((got - want).abs());
                    assert!(
                        (got - want).abs() <= want.abs() * 4e-3 + 2e-3,
                        "positions {positions} head {h} query {query} element {i}: {got} against {want}"
                    );
                }
            }
        }
        // rows past the positions are never written
        let pattern = half_bytes(&[0xadde, 0x7fbe]);
        let pattern = [
            u16::from_le_bytes([pattern[0], pattern[1]]),
            u16::from_le_bytes([pattern[2], pattern[3]]),
        ];
        for (at, value) in out.iter().enumerate().skip(positions * d) {
            assert_eq!(*value, pattern[at % 2], "a padded query row was answered");
        }
        println!("whisper-s4 flash positions={positions} heads={heads} worst={worst:.3e} ok");
        card.buffers.clear();
    }
    Ok(())
}

/// **The tanh GELU epilogue against its definition** (ADR-0065 S1), in every program, store and
/// with and without the bias and the residual, at the shapes the erf epilogue is held to.
#[test]
#[ignore = "opens /dev/kfd"]
fn the_tanh_gelu_epilogue_matches_its_definition() -> io::Result<()> {
    let mut card = Card::open()?;
    for kernel in [
        WhisperKernel::Gemm4x4,
        WhisperKernel::Gemm4x1,
        WhisperKernel::Gemm1x1s8,
    ] {
        for (n, m, k) in [(16, 16, 128), (200, 37, 384), (51, 3, 640), (130, 1, 256)] {
            for (store, bias, residual) in [
                (GemmStore::Single, true, true),
                (GemmStore::Single, false, false),
                (GemmStore::Half, true, false),
                (GemmStore::HalfTransposed, true, false),
            ] {
                run_product(
                    &mut card,
                    kernel,
                    n,
                    m,
                    k,
                    store,
                    Some(GeluForm::Tanh),
                    bias,
                    residual,
                )?;
            }
        }
    }
    Ok(())
}

/// **The vision tower's MLP up-projection with the tanh GELU** (ADR-0065 S1): `m = 100` patches,
/// `k = 1152`, `n = 4304`, half inputs, a bias, stored as `f32` and as half, in both encoder-side
/// programs, against one f64 reference. The `f32` store is held to the accumulation bound of the
/// product plus eight `f32` units of the pre-activation (the exponential's and the reciprocal's
/// roundings); the half store to one unit of the reference's own rounding or that bound plus half a
/// half unit.
#[test]
#[ignore = "opens /dev/kfd"]
fn the_tanh_gelu_product_at_the_vision_shape_matches_its_definition() -> io::Result<()> {
    let mut card = Card::open()?;
    let (n, m, k) = (4304_usize, 100_usize, 1152_usize);
    let mut lcg = Lcg(65);
    // a weight row's scale keeps the pre-activations about one, where GELU bends
    let w = lcg.halves(n * k, 0.06);
    let x = lcg.halves(m * k, 1.0);
    let b = lcg.floats(n, 0.5);
    let wf: Vec<f64> = w.iter().map(|h| f64::from(half_value(*h))).collect();
    let xf: Vec<f64> = x.iter().map(|h| f64::from(half_value(*h))).collect();
    let mut pre = vec![0.0_f64; m * n];
    let mut magnitude = vec![0.0_f64; m * n];
    for row in 0..m {
        let xr = &xf[row * k..(row + 1) * k];
        for column in 0..n {
            let wr = &wf[column * k..(column + 1) * k];
            let (mut sum, mut size) = (0.0_f64, 0.0_f64);
            for (a, c) in wr.iter().zip(xr) {
                sum += a * c;
                size += (a * c).abs();
            }
            pre[row * n + column] = sum + f64::from(b[column]);
            magnitude[row * n + column] = size;
        }
    }
    let wb = card.upload(&half_bytes(&w))?;
    let xb = card.upload(&half_bytes(&x))?;
    let bb = card.upload(&float_bytes(&b))?;
    for kernel in [WhisperKernel::Gemm4x4, WhisperKernel::Gemm4x1] {
        for store in [GemmStore::Single, GemmStore::Half] {
            let width = if store == GemmStore::Single { 4 } else { 2 };
            let cb = card.output(m * n * width)?;
            let mut args = GemmArgs::plain(wb.va, xb.va, cb.va, n as u32, m as u32, k as u32);
            args.bias = bb.va;
            args.gelu = true;
            args.gelu_form = GeluForm::Tanh;
            args.store = store;
            let (bytes, groups) = args.encode(kernel)?;
            card.runner.push(kernel, groups, &bytes)?;
            card.runner.flush()?;
            let got: Vec<f32> = if store == GemmStore::Single {
                card.floats(cb)?
            } else {
                card.halves(cb)?.into_iter().map(half_value).collect()
            };
            let (mut worst, mut worst_relative) = (0.0_f64, 0.0_f64);
            for at in 0..m * n {
                let want = gelu_tanh(pre[at]);
                let value = f64::from(got[at]);
                let bound = magnitude[at] * 2.0_f64.powi(-20)
                    + 8.0 * f64::from(f32::EPSILON) * pre[at].abs();
                let close = if store == GemmStore::Single {
                    (value - want).abs() <= bound + 2.0_f64.powi(-40)
                } else {
                    half_close(half_bits(got[at]), want)
                        || (value - want).abs() <= bound + want.abs() / 2048.0
                };
                assert!(
                    close,
                    "{kernel:?} {store:?} at ({}, {}): {value} against {want}",
                    at / n,
                    at % n
                );
                worst = worst.max((value - want).abs());
                worst_relative = worst_relative.max((value - want).abs() / want.abs().max(1e-3));
            }
            println!(
                "vision-s1 tanh-gelu {kernel:?} {store:?} n={n} m={m} k={k} worst={worst:.3e} worst-relative={worst_relative:.3e}"
            );
        }
    }
    Ok(())
}

/// **The vision tower's flash attention against the definition** (ADR-0065 S1): sixteen heads of
/// 72 padded to 80 (channels `72..80` of `q`, `k` and `v` zero, as the loader writes them), scale
/// `1 / √72`, over 1 to 16,384 positions. The output is held to the Whisper flash attention's bound,
/// `4·10⁻³ |o| + 2·10⁻³`: the probabilities and the output are each rounded to half once (`2⁻¹¹`
/// relative, the first of them weighted by values of at most one), the rest is `f32`. The padded
/// channels answer exact zeros and the padded rows are never written. Past a hundred positions the
/// f64 reference is taken for a spread of queries (both ends and the edges of a group of 32).
#[test]
#[ignore = "opens /dev/kfd"]
#[allow(clippy::too_many_lines)]
fn flash_d80_attention_matches_its_definition() -> io::Result<()> {
    let mut card = Card::open()?;
    let (heads, width, head) = (16_usize, 80_usize, 72_usize);
    let d = heads * width;
    let scale = 1.0 / (head as f64).sqrt();
    for positions in [1_usize, 17, 100, 1024, 4096, 16384] {
        let rows = positions.next_multiple_of(32);
        let padded = positions.next_multiple_of(16);
        let mut lcg = Lcg((positions * 131 + 7) as u64);
        let mut q = lcg.halves(rows * d, 2.0);
        let mut k = lcg.halves(rows * d, 2.0);
        let mut v = lcg.halves(positions * d, 1.0);
        for row in 0..rows {
            for h in 0..heads {
                let at = row * d + h * width;
                q[at + head..at + width].fill(0);
                k[at + head..at + width].fill(0);
                if row < positions {
                    v[at + head..at + width].fill(0);
                }
            }
        }
        // the padded query rows are finite garbage the program must never answer
        for value in q.iter_mut().skip(positions * d) {
            *value = half_bits(7.0);
        }
        let mut vt = vec![0_u16; d * padded];
        for key in 0..positions {
            for c in 0..d {
                vt[c * padded + key] = v[key * d + c];
            }
        }
        let qb = card.upload(&half_bytes(&q))?;
        let kb = card.upload(&half_bytes(&k))?;
        let vb = card.upload(&half_bytes(&vt))?;
        let ob = card.output(rows * d * 2)?;
        let (args, groups) = flash_d80_args(
            qb.va,
            kb.va,
            vb.va,
            ob.va,
            positions as u32,
            d as u32,
            padded as u32,
            heads as u32,
            scale as f32,
        )?;
        let began = std::time::Instant::now();
        card.runner.push(WhisperKernel::FlashD80, groups, &args)?;
        card.runner.flush()?;
        let elapsed = began.elapsed();
        let out = card.halves(ob)?;
        let qf: Vec<f64> = q.iter().map(|h| f64::from(half_value(*h))).collect();
        let kf: Vec<f64> = k.iter().map(|h| f64::from(half_value(*h))).collect();
        let vf: Vec<f64> = v.iter().map(|h| f64::from(half_value(*h))).collect();
        let queries: Vec<usize> = if positions <= 100 {
            (0..positions).collect()
        } else {
            let mut spread: Vec<usize> = (0..24).map(|i| i * positions / 24).collect();
            spread.extend([31, 32, 33, positions - 33, positions - 1]);
            spread.sort_unstable();
            spread.dedup();
            spread
        };
        let mut worst = 0.0_f64;
        for h in 0..heads {
            for &query in &queries {
                let qr = &qf[query * d + h * width..query * d + h * width + head];
                let scores: Vec<f64> = (0..positions)
                    .map(|key| {
                        let kr = &kf[key * d + h * width..key * d + h * width + head];
                        qr.iter().zip(kr).map(|(a, b)| a * b).sum::<f64>() * scale
                    })
                    .collect();
                let max = scores.iter().fold(f64::NEG_INFINITY, |a, s| a.max(*s));
                let weights: Vec<f64> = scores.iter().map(|s| (s - max).exp()).collect();
                let total: f64 = weights.iter().sum();
                for i in 0..width {
                    let got = out[query * d + h * width + i];
                    if i >= head {
                        assert_eq!(
                            got, 0,
                            "positions {positions} head {h} query {query} padded channel {i}"
                        );
                        continue;
                    }
                    let want: f64 = weights
                        .iter()
                        .enumerate()
                        .map(|(key, weight)| weight * vf[key * d + h * width + i])
                        .sum::<f64>()
                        / total;
                    let got = f64::from(half_value(got));
                    worst = worst.max((got - want).abs());
                    assert!(
                        (got - want).abs() <= want.abs() * 4e-3 + 2e-3,
                        "positions {positions} head {h} query {query} element {i}: {got} against {want}"
                    );
                }
            }
        }
        // rows past the positions are never written
        for (at, value) in out.iter().enumerate().skip(positions * d) {
            let expected = if at % 2 == 0 { 0xadde } else { 0x7fbe };
            assert_eq!(*value, expected, "a padded query row was answered");
        }
        println!(
            "vision-s1 flash-d80 positions={positions} heads={heads} queries-checked={} worst={worst:.3e} wall={:.3} ms ok",
            queries.len(),
            elapsed.as_secs_f64() * 1e3
        );
        card.buffers.clear();
    }
    Ok(())
}

/// **The vision tower's rotary by a table against the definition** (ADR-0065 S1): rows of 16 heads
/// padded to 80 (and a narrower case whose row is wider than its heads), every pair `(i, i + 36)` of
/// channels `0..72` rotated by its row's `cos` and `sin`, in place. A rotated value is held to one
/// half unit of the f64 rotation of the same inputs (the program is one product, one fused
/// multiply-add and one rounding to half); channels `72..80` and the row past its heads are left bit
/// for bit. The same order evaluated in `f32` on the host (`mul_add` is the fused multiply-add)
/// answers the program's bits exactly.
#[test]
#[ignore = "opens /dev/kfd"]
fn the_rotary_by_table_matches_its_definition() -> io::Result<()> {
    let mut card = Card::open()?;
    let (width, pairs) = (80_usize, 36_usize);
    for (rows, heads, stride) in [(100_usize, 16_usize, 1280_usize), (7, 3, 250), (1, 1, 80)] {
        let mut lcg = Lcg((rows * 977 + heads) as u64);
        let x = lcg.halves(rows * stride, 4.0);
        let mut table = vec![0.0_f32; rows * 2 * pairs];
        for row in 0..rows {
            for i in 0..pairs {
                // a position's angle at a pair's frequency, as the host will build it
                let angle =
                    row as f32 * 10_000_f32.powf(-(i as f32) / pairs as f32) + lcg.next() * 0.1;
                table[row * 2 * pairs + i] = angle.cos();
                table[row * 2 * pairs + pairs + i] = angle.sin();
            }
        }
        let xb = card.upload(&half_bytes(&x))?;
        let tb = card.upload(&float_bytes(&table))?;
        let (args, groups) =
            rotary_table_args(xb.va, tb.va, rows as u32, heads as u32, stride as u32)?;
        card.runner
            .push(WhisperKernel::RotaryTable, groups, &args)?;
        card.runner.flush()?;
        let y = card.halves(xb)?;
        let mut worst = 0.0_f64;
        for row in 0..rows {
            for c in 0..stride {
                let at = row * stride + c;
                let (h, i) = (c / width, c % width);
                if h >= heads || i >= 2 * pairs {
                    assert_eq!(y[at], x[at], "row {row} column {c} was touched");
                    continue;
                }
                let base = row * stride + h * width;
                let (cos, sin) = (
                    f64::from(table[row * 2 * pairs + i % pairs]),
                    f64::from(table[row * 2 * pairs + pairs + i % pairs]),
                );
                let first = f64::from(half_value(x[base + i % pairs]));
                let second = f64::from(half_value(x[base + pairs + i % pairs]));
                let want = if i < pairs {
                    first * cos - second * sin
                } else {
                    second * cos + first * sin
                };
                // the program's own order in f32: one product, one fused multiply-add
                let (c32, s32) = (cos as f32, sin as f32);
                let (a32, b32) = (first as f32, second as f32);
                let exact = if i < pairs {
                    a32.mul_add(c32, -(b32 * s32))
                } else {
                    b32.mul_add(c32, a32 * s32)
                };
                assert_eq!(
                    y[at],
                    half_bits(exact),
                    "rows {rows} row {row} head {h} channel {i}: not the f32 order's bits"
                );
                worst = worst.max((f64::from(half_value(y[at])) - want).abs());
                assert!(
                    half_close(y[at], want),
                    "rows {rows} row {row} head {h} channel {i}: {} against {want}",
                    half_value(y[at])
                );
            }
        }
        println!(
            "vision-s1 rotary-table rows={rows} heads={heads} stride={stride} worst={worst:.3e} ok"
        );
        card.buffers.clear();
    }
    Ok(())
}

#[test]
#[ignore = "opens /dev/kfd"]
fn the_gather_and_the_store_are_exact() -> io::Result<()> {
    let mut card = Card::open()?;
    let (vocabulary, context, d) = (300_usize, 40_usize, 384_u32);
    let du = d as usize;
    let mut lcg = Lcg(23);
    let embedding = lcg.halves(vocabulary * du, 1.0);
    let table = lcg.floats(context * du, 1.0);
    let tokens: Vec<u32> = vec![0, 299, 17, 5];
    let positions: Vec<u32> = vec![0, 39, 3, 4];
    let eb = card.upload(&half_bytes(&embedding))?;
    let tb = card.upload(&float_bytes(&table))?;
    let tok_b = card.upload(&u32_bytes(&tokens))?;
    let pos_b = card.upload(&u32_bytes(&positions))?;
    let xb = card.output(tokens.len() * du * 4)?;
    let args = embed_args(eb.va, tb.va, tok_b.va, pos_b.va, xb.va, d)?;
    card.runner
        .push(WhisperKernel::Embed, tokens.len() as u32, &args)?;
    card.runner.flush()?;
    let x = card.floats(xb)?;
    for (row, (token, position)) in tokens.iter().zip(&positions).enumerate() {
        for c in 0..du {
            let want = half_value(embedding[*token as usize * du + c])
                + table[*position as usize * du + c];
            assert_eq!(
                x[row * du + c].to_bits(),
                want.to_bits(),
                "row {row} column {c}"
            );
        }
    }
    // the store: the rows' keys and values into two seats of a cache of `context` positions
    let keys = lcg.floats(tokens.len() * du, 4.0);
    let values = lcg.floats(tokens.len() * du, 4.0);
    let seats: Vec<u32> = vec![1, 0, 1, 0];
    let kb = card.upload(&float_bytes(&keys))?;
    let vb = card.upload(&float_bytes(&values))?;
    let seat_b = card.upload(&u32_bytes(&seats))?;
    let ck = card.upload(&vec![0_u8; 2 * context * du * 2])?;
    let cv = card.upload(&vec![0_u8; 2 * context * du * 2])?;
    let args = kv_store_args(
        kb.va,
        vb.va,
        ck.va,
        cv.va,
        seat_b.va,
        pos_b.va,
        d,
        (context * du) as u32,
    )?;
    card.runner
        .push(WhisperKernel::KvStore, tokens.len() as u32, &args)?;
    card.runner.flush()?;
    let (cache_k, cache_v) = (card.halves(ck)?, card.halves(cv)?);
    for (row, (seat, position)) in seats.iter().zip(&positions).enumerate() {
        let at = *seat as usize * context * du + *position as usize * du;
        for c in 0..du {
            assert_eq!(
                cache_k[at + c],
                half_bits(keys[row * du + c]),
                "key ({row}, {c})"
            );
            assert_eq!(
                cache_v[at + c],
                half_bits(values[row * du + c]),
                "value ({row}, {c})"
            );
        }
    }
    println!("whisper-s1 gather-and-store rows={} exact", tokens.len());
    Ok(())
}

// ---- the engine over the real base file (slice S2) ---------------------------------------------

mod engine {
    use super::super::whisper::{AmdWhisperEngine, AmdWhisperRefusal, WhisperCut, WhisperSegment};
    use crate::submit::NativeContext;
    use std::path::PathBuf;
    use std::time::Instant;
    use tenta_execution_artifact::{COMPONENT_CONSTANTS, COMPONENT_WEIGHTS};

    /// The English transcription prompt without timestamps, and whisper.cpp's 26 tokens for JFK.
    const PROMPT: [u32; 4] = [50258, 50259, 50359, 50363];
    const JFK_TOKENS: [u32; 26] = [
        400, 370, 452, 7177, 6280, 11, 1029, 406, 437, 428, 1941, 393, 360, 337, 291, 11, 1029,
        437, 291, 393, 360, 337, 428, 1941, 13, 50257,
    ];
    const END_OF_TEXT: u32 = 50257;

    fn path(variable: &str, default: &str) -> PathBuf {
        std::env::var_os(variable).map_or_else(|| PathBuf::from(default), PathBuf::from)
    }

    /// The model of `file` cut and sealed on the primary card for `seats` seats, as the load words
    /// write it: the constants span assembled, every weights chunk placed at its offset.
    pub(super) fn engine_of(file: &std::path::Path, seats: usize) -> AmdWhisperEngine {
        let (artifact, bytes) =
            tenta_serving::whisper_artifact::artifact_from_path(file).expect("the artifact");
        let context = NativeContext::open_primary().expect("the card");
        let mut cut = WhisperCut::new(&context, &artifact.metadata, seats).expect("the cut");
        let mut constants = Vec::new();
        let began = Instant::now();
        artifact
            .for_each_chunk(&bytes, |component, offset, piece, _| {
                if component == COMPONENT_CONSTANTS {
                    let end = offset as usize + piece.len();
                    if constants.len() < end {
                        constants.resize(end, 0);
                    }
                    constants[offset as usize..end].copy_from_slice(piece);
                } else if component == COMPONENT_WEIGHTS {
                    cut.place(offset, piece).expect("placed");
                }
                Ok(())
            })
            .expect("the chunks");
        let engine = cut.finish(&constants).expect("the engine");
        println!(
            "whisper-s2 load file={} seats={seats} ms={}",
            file.display(),
            began.elapsed().as_millis()
        );
        engine
    }

    pub(super) fn jfk_window(bins: usize) -> Vec<f32> {
        let bytes = std::fs::read(path(
            "TF_WHISPER_JFK",
            tenta_test_models::path("whisper-reference-20261008/samples/jfk.wav"),
        ))
        .expect("the JFK clip");
        let mut samples = tenta_audio::to_16k_mono(&bytes, &tenta_audio::wav::Limits::default())
            .expect("the samples");
        samples.extend(std::iter::repeat_n(0.0, tenta_audio::mel::WINDOW_SAMPLES));
        let bank = tenta_audio::mel::MelBank::new(bins).expect("the mel bank");
        tenta_audio::mel::Spectrogram::compute(&bank, &samples).window(0)
    }

    fn argmax(row: &[f32]) -> u32 {
        let mut best = 0;
        for (index, value) in row.iter().enumerate() {
            if *value > row[best] {
                best = index;
            }
        }
        best as u32
    }

    fn row(engine: &AmdWhisperEngine, index: usize) -> Vec<f32> {
        let mut row = vec![0.0_f32; engine.shape().vocabulary];
        engine.logits_into(index, &mut row).expect("the row");
        row
    }

    /// Greedy tokens after the prompt, the prompt fed as one segment.
    pub(super) fn greedy(engine: &mut AmdWhisperEngine, slot: usize, limit: usize) -> Vec<u32> {
        engine
            .step(&[WhisperSegment {
                slot,
                first: 0,
                tokens: PROMPT.to_vec(),
            }])
            .expect("the prompt");
        let mut token = argmax(&row(engine, 0));
        let mut tokens = vec![token];
        while token != END_OF_TEXT && tokens.len() < limit {
            let at = PROMPT.len() + tokens.len() - 1;
            engine
                .step(&[WhisperSegment {
                    slot,
                    first: at,
                    tokens: vec![token],
                }])
                .expect("a step");
            token = argmax(&row(engine, 0));
            tokens.push(token);
        }
        tokens
    }

    /// **Whisper base transcribes JFK on the card**: whisper.cpp's 26 tokens; the prompt as one
    /// chunk answers the bits of its tokens fed one by one; a second seat with another window
    /// answers otherwise and leaves seat 0 untouched; the words' refusals have no effect.
    #[test]
    #[ignore = "opens /dev/kfd and reads the 148 MB Whisper base file"]
    #[allow(clippy::too_many_lines)]
    fn whisper_base_transcribes_jfk_on_the_card() {
        let file = path(
            "TF_WHISPER_GGML",
            tenta_test_models::path(
                "whisper-readiness-20261008/ggerganov__whisper.cpp/ggml-base.bin",
            ),
        );
        let mut engine = engine_of(&file, 2);
        let shape = *engine.shape();
        let mel = jfk_window(shape.mel_bins);
        // a step before a window is refused
        assert!(matches!(
            engine.step(&[WhisperSegment {
                slot: 0,
                first: 0,
                tokens: PROMPT.to_vec()
            }]),
            Err(AmdWhisperRefusal::Invalid(_))
        ));
        assert!(matches!(
            engine.encode_features(0, shape.mel_bins + 1, shape.frames(), &mel),
            Err(AmdWhisperRefusal::Invalid(_))
        ));
        let began = Instant::now();
        assert_eq!(
            engine
                .encode_features(0, shape.mel_bins, shape.frames(), &mel)
                .expect("encoded"),
            shape.audio_context
        );
        let first_encode = began.elapsed();
        assert!(matches!(
            engine.encode_features(0, shape.mel_bins, shape.frames(), &mel),
            Err(AmdWhisperRefusal::Busy(_))
        ));
        let began = Instant::now();
        let tokens = greedy(&mut engine, 0, 64);
        let decode = began.elapsed();
        println!("whisper-s2 jfk tokens={tokens:?}");
        assert_eq!(tokens, JFK_TOKENS, "whisper.cpp's tokens");
        // the prompt as one chunk against its tokens one by one
        engine
            .step(&[WhisperSegment {
                slot: 0,
                first: 0,
                tokens: PROMPT.to_vec(),
            }])
            .expect("the chunk");
        let chunked = row(&engine, 0);
        for (at, token) in PROMPT.iter().enumerate() {
            engine
                .step(&[WhisperSegment {
                    slot: 0,
                    first: at,
                    tokens: vec![*token],
                }])
                .expect("a row");
        }
        let single = row(&engine, 0);
        assert!(
            chunked
                .iter()
                .zip(&single)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "a chunk's last row is the row fed alone"
        );
        // a second seat with the window shifted by a second answers otherwise; seat 0 is untouched
        let mut shifted = vec![0.0_f32; mel.len()];
        let frames = shape.frames();
        for bin in 0..shape.mel_bins {
            for frame in 0..frames {
                shifted[bin * frames + frame] = mel[bin * frames + (frame + 100).min(frames - 1)];
            }
        }
        engine
            .encode_features(1, shape.mel_bins, frames, &shifted)
            .expect("the second seat");
        let other = greedy(&mut engine, 1, 64);
        assert_ne!(other, tokens, "another window answers otherwise");
        // two seats in one step answer each seat's own rows
        engine
            .step(&[
                WhisperSegment {
                    slot: 1,
                    first: 0,
                    tokens: PROMPT.to_vec(),
                },
                WhisperSegment {
                    slot: 0,
                    first: 0,
                    tokens: PROMPT.to_vec(),
                },
            ])
            .expect("two seats");
        let both = row(&engine, 1);
        assert!(
            both.iter()
                .zip(&chunked)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "seat 0's row beside seat 1's is its row alone"
        );
        assert_eq!(greedy(&mut engine, 0, 64), JFK_TOKENS, "seat 0 untouched");
        // drop and re-encode answers the same
        engine.drop_cross(0).expect("dropped");
        assert!(matches!(
            engine.step(&[WhisperSegment {
                slot: 0,
                first: 0,
                tokens: PROMPT.to_vec()
            }]),
            Err(AmdWhisperRefusal::Invalid(_))
        ));
        let began = Instant::now();
        engine
            .encode_features(0, shape.mel_bins, frames, &mel)
            .expect("re-encoded");
        let warm_encode = began.elapsed();
        assert_eq!(greedy(&mut engine, 0, 64), JFK_TOKENS);
        println!(
            "whisper-s2 base encode_first_ms={:.2} encode_warm_ms={:.2} decode_ms={:.2} tokens={} per_token_ms={:.3}",
            first_encode.as_secs_f64() * 1e3,
            warm_encode.as_secs_f64() * 1e3,
            decode.as_secs_f64() * 1e3,
            tokens.len(),
            decode.as_secs_f64() * 1e3 / tokens.len() as f64
        );
    }

    /// **Seats decode in lockstep, each its own tokens** (batched decode, TF-P02-081): the prompt
    /// of two seats in one step, then one token a seat per step, every row the seat's own, so each
    /// seat's greedy tokens are those it decodes alone; the step's time per seat is printed.
    #[test]
    #[ignore = "opens /dev/kfd and reads the 148 MB Whisper base file"]
    fn whisper_seats_decode_in_lockstep() {
        let file = path(
            "TF_WHISPER_GGML",
            tenta_test_models::path(
                "whisper-readiness-20261008/ggerganov__whisper.cpp/ggml-base.bin",
            ),
        );
        let mut engine = engine_of(&file, 2);
        let shape = *engine.shape();
        let frames = shape.frames();
        let mel = jfk_window(shape.mel_bins);
        let mut shifted = vec![0.0_f32; mel.len()];
        for bin in 0..shape.mel_bins {
            for frame in 0..frames {
                shifted[bin * frames + frame] = mel[bin * frames + (frame + 100).min(frames - 1)];
            }
        }
        engine
            .encode_features(0, shape.mel_bins, frames, &mel)
            .expect("seat 0");
        engine
            .encode_features(1, shape.mel_bins, frames, &shifted)
            .expect("seat 1");
        let alone = [greedy(&mut engine, 0, 64), greedy(&mut engine, 1, 64)];
        assert_eq!(alone[0], JFK_TOKENS);
        let prompt = |slot| WhisperSegment {
            slot,
            first: 0,
            tokens: PROMPT.to_vec(),
        };
        engine.step(&[prompt(0), prompt(1)]).expect("both prompts");
        let mut tokens = [
            vec![argmax(&row(&engine, 0))],
            vec![argmax(&row(&engine, 1))],
        ];
        let (mut steps, mut spent) = (0_u32, std::time::Duration::ZERO);
        while tokens
            .iter()
            .any(|t| t.last() != Some(&END_OF_TEXT) && t.len() < 64)
        {
            let live: Vec<usize> = (0..2)
                .filter(|s| tokens[*s].last() != Some(&END_OF_TEXT) && tokens[*s].len() < 64)
                .collect();
            let segments: Vec<WhisperSegment> = live
                .iter()
                .map(|s| WhisperSegment {
                    slot: *s,
                    first: PROMPT.len() + tokens[*s].len() - 1,
                    tokens: vec![*tokens[*s].last().expect("a token")],
                })
                .collect();
            let began = Instant::now();
            engine.step(&segments).expect("a lockstep step");
            spent += began.elapsed();
            steps += 1;
            for (index, s) in live.iter().enumerate() {
                let next = argmax(&row(&engine, index));
                tokens[*s].push(next);
            }
        }
        assert_eq!(tokens[0], alone[0], "seat 0 in lockstep is seat 0 alone");
        assert_eq!(tokens[1], alone[1], "seat 1 in lockstep is seat 1 alone");
        println!(
            "whisper-batched base lockstep steps={steps} step_ms={:.3}",
            spent.as_secs_f64() * 1e3 / f64::from(steps)
        );
    }

    /// **Where a window and a decoder step spend their time** (a diagnostic, not a gate): every
    /// dispatch flushed alone and timed, so each line carries one flush's host cost beside the
    /// program's own; the sums are read beside the unprofiled totals printed after them.
    #[test]
    #[ignore = "opens /dev/kfd and reads a Whisper file (TF_WHISPER_GGML)"]
    fn whisper_profile_of_a_window_and_a_step() {
        let file = path(
            "TF_WHISPER_GGML",
            tenta_test_models::path(
                "whisper-readiness-20261008/ggerganov__whisper.cpp/ggml-base.bin",
            ),
        );
        let mut engine = engine_of(&file, 1);
        let shape = *engine.shape();
        let mel = jfk_window(shape.mel_bins);
        for profiled in [false, true] {
            engine.runner_mut().profile = profiled.then(std::collections::BTreeMap::new);
            let _ = engine.drop_cross(0);
            let began = Instant::now();
            engine
                .encode_features(0, shape.mel_bins, shape.frames(), &mel)
                .expect("encoded");
            let encode = began.elapsed();
            engine.runner_mut().split = (0.0, 0.0);
            let began = Instant::now();
            let tokens = greedy(&mut engine, 0, 30);
            let decode = began.elapsed();
            let split = engine.runner_mut().split;
            println!(
                "whisper-s4 decode publish_ms={:.2} wait_ms={:.2}",
                split.0 * 1e3,
                split.1 * 1e3
            );
            let read = Instant::now();
            for _ in 0..10 {
                let _ = row(&engine, 0);
            }
            println!(
                "whisper-s4 logits_row_read_us={:.1}",
                read.elapsed().as_secs_f64() * 1e5
            );
            println!(
                "whisper-s4 profiled={profiled} encode_ms={:.2} decode_ms={:.2} tokens={} per_token_ms={:.3}",
                encode.as_secs_f64() * 1e3,
                decode.as_secs_f64() * 1e3,
                tokens.len(),
                decode.as_secs_f64() * 1e3 / tokens.len() as f64
            );
            if let Some(profile) = engine.runner_mut().profile.take() {
                let mut lines: Vec<_> = profile.into_iter().collect();
                lines.sort_by(|a, b| b.1.1.total_cmp(&a.1.1));
                for ((kernel, groups), (count, seconds)) in lines.iter().take(24) {
                    println!(
                        "whisper-s4 {kernel:?} groups={groups} count={count} total_ms={:.2} each_us={:.1}",
                        seconds * 1e3,
                        seconds * 1e6 / f64::from(*count)
                    );
                }
            }
        }
    }
}

/// **What one dispatch of each decoder-shaped program costs on the card** (a diagnostic, not a
/// gate): a hundred identical dispatches in one chain, so the host's flush is spread over them and
/// each figure is the program plus the packet processor's barrier between two dispatches.
#[test]
#[ignore = "opens /dev/kfd"]
fn whisper_decoder_programs_cost() -> io::Result<()> {
    let mut card = Card::open()?;
    let repeat = 100_u32;
    for (d, heads, vocabulary) in [(768_u32, 12_u32, 51865_u32), (1280, 20, 51866)] {
        let du = d as usize;
        let mut lcg = Lcg(u64::from(d));
        let w = card.upload(&half_bytes(&lcg.halves(4 * du * du, 0.05)))?;
        let x = card.upload(&half_bytes(&lcg.halves(4 * du * 16, 1.0)))?;
        let head = card.upload(&half_bytes(&lcg.halves(vocabulary as usize * du, 0.05)))?;
        let c = card.output(vocabulary.next_multiple_of(16) as usize * 4 * 16)?;
        let q = card.upload(&float_bytes(&lcg.floats(du * 16, 1.0)))?;
        let keys = card.upload(&half_bytes(&lcg.halves(1500 * du, 1.0)))?;
        let values = card.upload(&half_bytes(&lcg.halves(1500 * du, 1.0)))?;
        let seats = card.upload(&u32_bytes(&[0; 16]))?;
        let out = card.output(du * 16 * 2)?;
        let time = |card: &mut Card,
                    label: &str,
                    kernel: WhisperKernel,
                    groups: u32,
                    args: &[u8]|
         -> io::Result<()> {
            card.runner.push(kernel, groups, args)?;
            card.runner.flush()?;
            let began = std::time::Instant::now();
            for _ in 0..repeat {
                card.runner.push(kernel, groups, args)?;
            }
            card.runner.flush()?;
            println!(
                "whisper-s4 cost d={d} {label} groups={groups} each_us={:.2}",
                began.elapsed().as_secs_f64() * 1e6 / f64::from(repeat)
            );
            Ok(())
        };
        for kernel in [WhisperKernel::Gemm4x1, WhisperKernel::Gemm1x1s8] {
            for (label, n, k) in [("linear", d, d), ("up", 4 * d, d), ("down", d, 4 * d)] {
                let args = GemmArgs::plain(w.va, x.va, c.va, n, 1, k);
                let (bytes, groups) = args.encode(kernel)?;
                time(
                    &mut card,
                    &format!("{kernel:?}-{label}"),
                    kernel,
                    groups,
                    &bytes,
                )?;
            }
            let mut args = GemmArgs::plain(head.va, x.va, c.va, vocabulary, 1, d);
            args.ldc = vocabulary.next_multiple_of(16);
            let (bytes, groups) = args.encode(kernel)?;
            time(
                &mut card,
                &format!("{kernel:?}-head"),
                kernel,
                groups,
                &bytes,
            )?;
        }
        for length in [8_u32, 1500] {
            let lengths = card.upload(&u32_bytes(&[length; 16]))?;
            let args = AttentionArgs {
                q: q.va,
                keys: keys.va,
                values: values.va,
                seats: seats.va,
                lengths: lengths.va,
                out: out.va,
                heads,
                d,
                seat_stride: 0,
                scale: 0.125,
            }
            .encode()?;
            time(
                &mut card,
                &format!("attention-{length}"),
                WhisperKernel::Attention,
                heads,
                &args,
            )?;
        }
        let gain = card.upload(&float_bytes(&lcg.floats(du, 1.0)))?;
        let args = layer_norm_args(q.va, gain.va, gain.va, out.va, d, 1e-5)?;
        time(&mut card, "layer-norm", WhisperKernel::LayerNorm, 1, &args)?;
        card.buffers.clear();
    }
    Ok(())
}
