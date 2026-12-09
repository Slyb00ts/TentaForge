// =============================================================================
// File: tests.rs
// Description: The Flash-Next stream engine's programs run on the wave interpreter against their host definitions, bit for bit: the BF16 product at several shapes and token counts, the grouped norm, every elementwise operation, the n-gram gate and convolution across two seats, and the attention across chunk edges; each with a row alone and in a batch.
// Example: cargo test -p tenta-kernel-forge stream
// =============================================================================

//! **What the interpreter proves.** It runs the programs' instructions with IEEE binary32 arithmetic
//! and the transcendentals rounded once from binary64, so a program that answers the host
//! definitions here (written below with the same operations in the same order) computes them with
//! the right registers, lanes, strides and orders. The card's transcendental approximations are the
//! card tests' to bound (`tenta-backend-amd`, `kernels::stream_device_tests`).

use super::super::wave::Grid;
use super::*;

struct Memory {
    bytes: Vec<u8>,
}

impl Memory {
    fn new() -> Memory {
        Memory {
            bytes: vec![0; 1024],
        }
    }

    fn put(&mut self, data: &[u8]) -> u64 {
        let at = self.bytes.len().next_multiple_of(256);
        self.bytes.resize(at + data.len() + 4096, 0);
        self.bytes[at..at + data.len()].copy_from_slice(data);
        at as u64
    }

    fn floats(&mut self, values: &[f32]) -> u64 {
        self.put(
            &values
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        )
    }

    fn words(&mut self, values: &[u32]) -> u64 {
        self.put(
            &values
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        )
    }

    fn zeros(&mut self, len: usize) -> u64 {
        self.put(&vec![0; len])
    }
}

fn read_f32(memory: &[u8], at: u64, count: usize) -> Vec<f32> {
    let at = at as usize;
    memory[at..at + 4 * count]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect()
}

fn kernarg(memory: &mut [u8], words: &[(usize, Vec<u8>)]) {
    memory[..128].fill(0);
    for (at, data) in words {
        memory[*at..*at + data.len()].copy_from_slice(data);
    }
}

fn magic(divisor: u32) -> u32 {
    u32::MAX / divisor
}

/// A deterministic stream of values in `(-scale, scale)`.
struct Values(u64);

impl Values {
    fn next(&mut self, scale: f32) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let unit = ((self.0 >> 40) as f32) / ((1u64 << 24) as f32);
        (unit * 2.0 - 1.0) * scale
    }

    fn many(&mut self, count: usize, scale: f32) -> Vec<f32> {
        (0..count).map(|_| self.next(scale)).collect()
    }
}

fn bf16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) as u16
}

fn exp2(value: f32) -> f32 {
    f64::from(value).exp2() as f32
}

fn rcp(value: f32) -> f32 {
    (1.0 / f64::from(value)) as f32
}

/// The programs' sigmoid: `1 / (1 + 2^(x · -log2 e))`, each step rounded as the interpreter does.
fn sigmoid(value: f32) -> f32 {
    let t = value * f32::from_bits(0xbfb8_aa3b);
    rcp(1.0 + exp2(t))
}

fn silu(value: f32) -> f32 {
    value * sigmoid(value)
}

fn round_bf16(value: f32) -> f32 {
    if value.is_nan() {
        return f32::from_bits(0x7fc0_0000);
    }
    let bits = value.to_bits();
    f32::from_bits((bits.wrapping_add(0x7fff + ((bits >> 16) & 1))) & 0xffff_0000)
}

/// The product's host definition: per lane, eight-element steps in ascending `k`, fused; the 32
/// lane partials added in lane order from zero.
fn product_reference(
    weights: &[u16],
    x: &[f32],
    o: usize,
    k: usize,
    t: usize,
    x_stride: usize,
) -> Vec<f32> {
    let mut y = vec![0.0; t * o];
    for token in 0..t {
        for row in 0..o {
            let mut lanes = [0.0_f32; 32];
            for step in 0..k / 256 {
                for (lane, partial) in lanes.iter_mut().enumerate() {
                    for element in 0..8 {
                        let at = step * 256 + lane * 8 + element;
                        let w = f32::from_bits(u32::from(weights[row * k + at]) << 16);
                        *partial = w.mul_add(x[token * x_stride + at], *partial);
                    }
                }
            }
            y[token * o + row] = lanes.iter().fold(0.0, |sum, value| sum + value);
        }
    }
    y
}

fn run_product(
    weights: &[u16],
    x: &[f32],
    o: usize,
    k: usize,
    t: usize,
    x_stride: usize,
) -> Vec<f32> {
    let mut memory = Memory::new();
    let w = memory.put(
        &weights
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>(),
    );
    let input = memory.floats(x);
    let output = memory.zeros(t * o * 4);
    let groups = t.div_ceil(PRODUCT_TOKENS) as u32;
    kernarg(
        &mut memory.bytes,
        &[
            (0, output.to_le_bytes().to_vec()),
            (8, w.to_le_bytes().to_vec()),
            (16, input.to_le_bytes().to_vec()),
            (24, (o as u32).to_le_bytes().to_vec()),
            (28, (k as u32).to_le_bytes().to_vec()),
            (32, (t as u32).to_le_bytes().to_vec()),
            (36, (x_stride as u32).to_le_bytes().to_vec()),
            (40, (o as u32).to_le_bytes().to_vec()),
            (44, groups.to_le_bytes().to_vec()),
            (48, magic(groups).to_le_bytes().to_vec()),
        ],
    );
    let mut grid = Grid::new(memory.bytes);
    grid.dispatch(
        &product(),
        THREADS,
        o.div_ceil(PRODUCT_ROWS) as u32 * groups,
        0,
    );
    read_f32(&grid.memory, output, t * o)
}

#[test]
fn the_product_answers_its_definition_and_a_row_alone_answers_its_batch_bits() {
    let mut values = Values(0x51);
    let (o, k) = (19, 512);
    let weights: Vec<u16> = values.many(o * k, 0.2).into_iter().map(bf16_bits).collect();
    for (t, stride) in [(1, 512), (6, 520), (17, 512)] {
        let x = values.many(t * stride, 1.5);
        let card = run_product(&weights, &x, o, k, t, stride);
        let host = product_reference(&weights, &x, o, k, t, stride);
        assert_eq!(
            card.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            host.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "{t} tokens"
        );
        // the last row alone gives its batch bits
        let alone = run_product(&weights, &x[(t - 1) * stride..t * stride], o, k, 1, stride);
        assert_eq!(
            alone.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            card[(t - 1) * o..]
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>()
        );
    }
}

/// The norm's host definition: each thread's squares in ascending order (fused), the wave's lanes in
/// lane order, the eight wave sums in wave order.
fn norm_reference(x: &[f32], weight: &[f32], group: usize, eps: f32, inverse: f32) -> Vec<f32> {
    let mut threads = [0.0_f32; 256];
    for (index, value) in x.iter().enumerate() {
        threads[index % 256] = value.mul_add(*value, threads[index % 256]);
    }
    let mut total = 0.0_f32;
    for wave in 0..8 {
        let mut sum = 0.0_f32;
        for lane in 0..32 {
            sum += threads[wave * 32 + lane];
        }
        total += sum;
    }
    let scale = rcp((f64::from(total * inverse + eps)).sqrt() as f32);
    let _ = group;
    x.iter().zip(weight).map(|(v, w)| v * scale * w).collect()
}

#[test]
fn the_norm_answers_its_definition_for_grouped_rows_with_strides() {
    let mut values = Values(0x77);
    let (group, groups, rows) = (300, 4, 3);
    let in_stride = groups * group + 7;
    let x = values.many(rows * in_stride, 3.0);
    let weight = values.many(groups * group, 1.0);
    let mut memory = Memory::new();
    let input = memory.floats(&x);
    let w = memory.floats(&weight);
    let output = memory.zeros(rows * groups * group * 4);
    let eps = 1e-6_f32;
    let inverse = 1.0 / group as f32;
    kernarg(
        &mut memory.bytes,
        &[
            (0, output.to_le_bytes().to_vec()),
            (8, input.to_le_bytes().to_vec()),
            (16, w.to_le_bytes().to_vec()),
            (24, (group as u32).to_le_bytes().to_vec()),
            (28, (groups as u32).to_le_bytes().to_vec()),
            (32, (in_stride as u32).to_le_bytes().to_vec()),
            (36, (group as u32).to_le_bytes().to_vec()),
            (40, ((groups * group) as u32).to_le_bytes().to_vec()),
            (44, (group as u32).to_le_bytes().to_vec()),
            (48, (groups as u32).to_le_bytes().to_vec()),
            (52, eps.to_le_bytes().to_vec()),
            (56, inverse.to_le_bytes().to_vec()),
            (60, magic(groups as u32).to_le_bytes().to_vec()),
        ],
    );
    let mut grid = Grid::new(memory.bytes);
    grid.dispatch(&norm(), THREADS, (rows * groups) as u32, 0);
    let card = read_f32(&grid.memory, output, rows * groups * group);
    for row in 0..rows {
        for g in 0..groups {
            let at = row * in_stride + g * group;
            let host = norm_reference(
                &x[at..at + group],
                &weight[g * group..(g + 1) * group],
                group,
                eps,
                inverse,
            );
            let got = &card[(row * groups + g) * group..(row * groups + g + 1) * group];
            assert_eq!(
                got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                host.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "row {row} group {g}"
            );
        }
    }
}

struct Ops<'a> {
    op: u32,
    width: usize,
    rows: usize,
    a: (&'a [f32], usize),
    b: (&'a [u32], usize),
    c: (&'a [f32], usize),
    out: (Vec<f32>, usize),
    parameters: [u32; 3],
}

fn run_ops(ops: Ops<'_>) -> (Vec<f32>, Vec<f32>) {
    let mut memory = Memory::new();
    let out = memory.floats(&ops.out.0);
    let a = memory.floats(ops.a.0);
    let b = memory.words(ops.b.0);
    let c = memory.floats(ops.c.0);
    let chunks = ops.width.div_ceil(256) as u32;
    kernarg(
        &mut memory.bytes,
        &[
            (0, out.to_le_bytes().to_vec()),
            (8, a.to_le_bytes().to_vec()),
            (16, b.to_le_bytes().to_vec()),
            (24, c.to_le_bytes().to_vec()),
            (32, ops.op.to_le_bytes().to_vec()),
            (36, (ops.width as u32).to_le_bytes().to_vec()),
            (40, (ops.rows as u32).to_le_bytes().to_vec()),
            (44, chunks.to_le_bytes().to_vec()),
            (48, magic(chunks).to_le_bytes().to_vec()),
            (52, (ops.a.1 as u32).to_le_bytes().to_vec()),
            (56, (ops.b.1 as u32).to_le_bytes().to_vec()),
            (60, (ops.out.1 as u32).to_le_bytes().to_vec()),
            (64, (ops.c.1 as u32).to_le_bytes().to_vec()),
            (68, ops.parameters[0].to_le_bytes().to_vec()),
            (72, ops.parameters[1].to_le_bytes().to_vec()),
            (76, ops.parameters[2].to_le_bytes().to_vec()),
        ],
    );
    let mut grid = Grid::new(memory.bytes);
    grid.dispatch(&super::ops(), THREADS, ops.rows as u32 * chunks, 0);
    (
        read_f32(&grid.memory, out, ops.out.0.len()),
        read_f32(&grid.memory, a, ops.a.0.len()),
    )
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

#[test]
fn every_elementwise_operation_answers_its_definition() {
    let mut values = Values(0x99);
    let (h, rows) = (300, 2);
    // SiLU over a strided row
    let a = values.many(rows * 320, 6.0);
    let (got, _) = run_ops(Ops {
        op: OP_SILU,
        width: h,
        rows,
        a: (&a, 320),
        b: (&[0], 0),
        c: (&[0.0], 0),
        out: (vec![0.0; rows * h], h),
        parameters: [0; 3],
    });
    let want: Vec<f32> = (0..rows)
        .flat_map(|r| (0..h).map(move |j| (r, j)))
        .map(|(r, j)| silu(a[r * 320 + j]))
        .collect();
    assert_eq!(bits(&got), bits(&want), "silu");
    // the read's branch mean
    let u = values.many(rows * 4 * h, 4.0);
    let normed = values.many(rows * 4 * h, 2.0);
    let (got, _) = run_ops(Ops {
        op: OP_MIX,
        width: h,
        rows,
        a: (&u, 4 * h),
        b: (&[0], 0),
        c: (&normed, 4 * h),
        out: (vec![0.0; rows * h], h),
        parameters: [0; 3],
    });
    let want: Vec<f32> = (0..rows)
        .flat_map(|r| (0..h).map(move |j| (r, j)))
        .map(|(r, j)| {
            let mut sum = sigmoid(u[r * 4 * h + j]) * normed[r * 4 * h + j];
            for branch in 1..4 {
                let at = r * 4 * h + branch * h + j;
                sum += sigmoid(u[at]) * normed[at];
            }
            sum * 0.25
        })
        .collect();
    assert_eq!(bits(&got), bits(&want), "mix");
    // the write, plain and with the exchange's two partials
    let stream = values.many(rows * 4 * h, 5.0);
    let y = values.many(rows * h, 3.0);
    let other = values.many(rows * h, 3.0);
    let zv: Vec<f32> = values.many(rows * 7, 3.0);
    let zv_words: Vec<u32> = zv.iter().map(|v| v.to_bits()).collect();
    for (exchange, op) in [
        (0, OP_WRITE),
        (1, OP_WRITE_EXCHANGE),
        (2, OP_WRITE_EXCHANGE_F32),
    ] {
        let (got, _) = run_ops(Ops {
            op,
            width: h,
            rows,
            a: (&y, h),
            b: (&zv_words, 7),
            c: (&other, h),
            out: (stream.clone(), 4 * h),
            parameters: [3, 0, 0],
        });
        let mut want = stream.clone();
        for r in 0..rows {
            for j in 0..h {
                let value = match exchange {
                    1 => round_bf16(y[r * h + j]) + round_bf16(other[r * h + j]),
                    2 => y[r * h + j] + other[r * h + j],
                    _ => y[r * h + j],
                };
                for branch in 0..4 {
                    let s = sigmoid(zv[r * 7 + 3 + branch]);
                    let s = s + s;
                    let at = r * 4 * h + branch * h + j;
                    want[at] += s * value;
                }
            }
        }
        assert_eq!(bits(&got), bits(&want), "write, exchange {exchange}");
    }
    // the sigmoid gate over interleaved heads: a head of 8 gated by the second half of a 16-wide slot
    let heads = 5;
    let o = values.many(rows * heads * 8, 2.0);
    let q: Vec<f32> = values.many(rows * heads * 16, 3.0);
    let q_words: Vec<u32> = q.iter().map(|v| v.to_bits()).collect();
    let (got, _) = run_ops(Ops {
        op: OP_SIGMOID_GATE,
        width: heads * 8,
        rows,
        a: (&o, heads * 8),
        b: (&q_words, heads * 16),
        c: (&[0.0], 0),
        out: (vec![0.0; rows * heads * 8], heads * 8),
        parameters: [8, 16, 8],
    });
    let want: Vec<f32> = (0..rows)
        .flat_map(|r| (0..heads * 8).map(move |j| (r, j)))
        .map(|(r, j)| o[r * heads * 8 + j] * sigmoid(q[r * heads * 16 + (j / 8) * 16 + 8 + j % 8]))
        .collect();
    assert_eq!(bits(&got), bits(&want), "sigmoid gate");
    // the broadcast
    let e = values.many(rows * h, 1.0);
    let (got, _) = run_ops(Ops {
        op: OP_BROADCAST,
        width: h,
        rows,
        a: (&e, h),
        b: (&[0], 0),
        c: (&[0.0], 0),
        out: (vec![0.0; rows * 4 * h], 4 * h),
        parameters: [0; 3],
    });
    let want: Vec<f32> = (0..rows)
        .flat_map(|r| (0..4 * h).map(move |j| (r, j)))
        .map(|(r, j)| e[r * h + j % h])
        .collect();
    assert_eq!(bits(&got), bits(&want), "broadcast");
    // the rotary of three heads of 100 (64 rotate), each row at its own position
    let positions = [5_u32, 2];
    let table: Vec<f32> = (0..8)
        .flat_map(|p| {
            let cos = (0..32).map(move |i| (p as f32 * 0.1 + i as f32 * 0.01).cos());
            let sin = (0..32).map(move |i| (p as f32 * 0.1 + i as f32 * 0.01).sin());
            cos.chain(sin).collect::<Vec<_>>()
        })
        .collect();
    let x = values.many(rows * 3 * 100, 2.0);
    let (_, got) = run_ops(Ops {
        op: OP_ROTARY,
        width: 3 * 32,
        rows,
        a: (&x, 300),
        b: (&positions, 1),
        c: (&table, 0),
        out: (vec![0.0], 0),
        parameters: [100, 0, 0],
    });
    let mut want = x.clone();
    for (r, position) in positions.iter().enumerate() {
        let p = *position as usize;
        for head in 0..3 {
            for i in 0..32 {
                let at = r * 300 + head * 100 + i;
                let (x0, x1) = (x[at], x[at + 32]);
                let (cos, sin) = (table[p * 64 + i], table[p * 64 + 32 + i]);
                want[at] = x0 * cos - x1 * sin;
                want[at + 32] = x1 * cos + x0 * sin;
            }
        }
    }
    assert_eq!(bits(&got), bits(&want), "rotary");
    // the addition
    let a = values.many(rows * h, 1.0);
    let c = values.many(rows * h, 1.0);
    let (got, _) = run_ops(Ops {
        op: OP_ADD,
        width: h,
        rows,
        a: (&a, h),
        b: (&[0], 0),
        c: (&c, h),
        out: (vec![0.0; rows * h], h),
        parameters: [0; 3],
    });
    let want: Vec<f32> = a.iter().zip(&c).map(|(a, c)| a + c).collect();
    assert_eq!(bits(&got), bits(&want), "add");
    // the copy: every bit, a negative zero and a NaN's payload included, between unequal strides
    let mut a = values.many(rows * (h + 7), 1.0);
    a[3] = -0.0;
    a[5] = f32::from_bits(0x7fa0_0001);
    let (got, _) = run_ops(Ops {
        op: OP_COPY,
        width: h,
        rows,
        a: (&a, h + 7),
        b: (&[0], 0),
        c: (&[0.0], 0),
        out: (vec![0.0; rows * h], h),
        parameters: [0; 3],
    });
    let want: Vec<f32> = (0..rows)
        .flat_map(|r| a[r * (h + 7)..r * (h + 7) + h].to_vec())
        .collect();
    assert_eq!(bits(&got), bits(&want), "copy");
}

#[test]
fn the_append_writes_each_row_into_its_slot_as_half_precision() {
    let mut values = Values(0x123);
    let rows = 3;
    let width = 1024;
    let x = values.many(rows * width, 4.0);
    let slots = [7_u32, 2, 9];
    let mut memory = Memory::new();
    let cache = memory.zeros(12 * width * 2);
    let a = memory.floats(&x);
    let b = memory.words(&slots);
    let chunks = 4_u32;
    kernarg(
        &mut memory.bytes,
        &[
            (0, cache.to_le_bytes().to_vec()),
            (8, a.to_le_bytes().to_vec()),
            (16, b.to_le_bytes().to_vec()),
            (32, OP_KV_APPEND.to_le_bytes().to_vec()),
            (36, (width as u32).to_le_bytes().to_vec()),
            (40, (rows as u32).to_le_bytes().to_vec()),
            (44, chunks.to_le_bytes().to_vec()),
            (48, magic(chunks).to_le_bytes().to_vec()),
            (52, (width as u32).to_le_bytes().to_vec()),
            (68, (width as u32).to_le_bytes().to_vec()),
        ],
    );
    let mut grid = Grid::new(memory.bytes);
    grid.dispatch(&ops(), THREADS, rows as u32 * chunks, 0);
    for (row, slot) in slots.iter().enumerate() {
        for j in 0..width {
            let at = cache as usize + (*slot as usize * width + j) * 2;
            let half = u16::from_le_bytes([grid.memory[at], grid.memory[at + 1]]);
            assert_eq!(
                super::super::lane::f16_to_f32(half),
                super::super::lane::f16_to_f32(super::super::lane::f64_to_f16(f64::from(
                    x[row * width + j]
                ))),
                "row {row} element {j}"
            );
        }
    }
}

#[test]
fn the_ngram_gate_answers_its_definition() {
    let mut values = Values(0x4242);
    let (h, rows) = (300, 2);
    let k = values.many(rows * 4 * h, 1.0);
    let q = values.many(rows * 4 * h, 1.0);
    let v = values.many(rows * h, 2.0);
    let mut memory = Memory::new();
    let u = memory.zeros(rows * 4 * h * 4);
    let kk = memory.floats(&k);
    let qq = memory.floats(&q);
    let vv = memory.floats(&v);
    let scale = 1.0 / (h as f32).sqrt();
    let floor = 1e-6_f32;
    kernarg(
        &mut memory.bytes,
        &[
            (0, u.to_le_bytes().to_vec()),
            (8, kk.to_le_bytes().to_vec()),
            (16, qq.to_le_bytes().to_vec()),
            (24, vv.to_le_bytes().to_vec()),
            (32, (h as u32).to_le_bytes().to_vec()),
            (36, 4_u32.to_le_bytes().to_vec()),
            (40, scale.to_le_bytes().to_vec()),
            (44, floor.to_le_bytes().to_vec()),
        ],
    );
    let mut grid = Grid::new(memory.bytes);
    grid.dispatch(&ple_gate(), THREADS, rows as u32, 0);
    let got = read_f32(&grid.memory, u, rows * 4 * h);
    let mut want = vec![0.0; rows * 4 * h];
    for r in 0..rows {
        for branch in 0..4 {
            let at = r * 4 * h + branch * h;
            let mut threads = [0.0_f32; 256];
            for i in 0..h {
                threads[i % 256] = k[at + i].mul_add(q[at + i], threads[i % 256]);
            }
            let mut dot = 0.0_f32;
            for wave in 0..8 {
                let mut sum = 0.0_f32;
                for lane in 0..32 {
                    sum += threads[wave * 32 + lane];
                }
                dot += sum;
            }
            let g = dot * scale;
            let root = (f64::from(g.abs().max(floor))).sqrt() as f32;
            let signed = if g == 0.0 { 0.0 } else { root.copysign(g) };
            let s = sigmoid(signed);
            for i in 0..h {
                want[at + i] = s * v[r * h + i];
            }
        }
    }
    assert_eq!(bits(&got), bits(&want));
}

#[test]
fn the_ngram_convolution_walks_each_seat_with_its_own_history() {
    let mut values = Values(0x5151);
    let (c, rows) = (300, 5);
    let seats = [1_u32, 1, 1, 0, 0];
    let stream = values.many(rows * c, 2.0);
    let u = values.many(rows * c, 1.0);
    let n = values.many(rows * c, 1.0);
    let w = values.many(c * 4, 0.5);
    let history = values.many(2 * PLE_HISTORY * c, 1.0);
    let mut memory = Memory::new();
    let rr = memory.floats(&stream);
    let uu = memory.floats(&u);
    let nn = memory.floats(&n);
    let ww = memory.floats(&w);
    let hh = memory.floats(&history);
    let ss = memory.words(&seats);
    kernarg(
        &mut memory.bytes,
        &[
            (0, rr.to_le_bytes().to_vec()),
            (8, uu.to_le_bytes().to_vec()),
            (16, nn.to_le_bytes().to_vec()),
            (24, ww.to_le_bytes().to_vec()),
            (32, hh.to_le_bytes().to_vec()),
            (40, ss.to_le_bytes().to_vec()),
            (48, (rows as u32).to_le_bytes().to_vec()),
            (52, (c as u32).to_le_bytes().to_vec()),
        ],
    );
    let mut grid = Grid::new(memory.bytes);
    grid.dispatch(&ple_conv(), THREADS, c.div_ceil(256) as u32, 0);
    let got = read_f32(&grid.memory, rr, rows * c);
    let got_history = read_f32(&grid.memory, hh, 2 * PLE_HISTORY * c);
    let mut want = stream.clone();
    let mut want_history = history.clone();
    for channel in 0..c {
        let mut window: Vec<Vec<f32>> = (0..2)
            .map(|seat| {
                (0..PLE_HISTORY)
                    .map(|k| history[(seat * PLE_HISTORY + k) * c + channel])
                    .collect()
            })
            .collect();
        for r in 0..rows {
            let seat = seats[r] as usize;
            let h = &mut window[seat];
            let now = n[r * c + channel];
            let wc = &w[channel * 4..channel * 4 + 4];
            let mut acc = wc[0] * h[0];
            acc = wc[1].mul_add(h[3], acc);
            acc = wc[2].mul_add(h[6], acc);
            acc = wc[3].mul_add(now, acc);
            let conv = silu(acc);
            want[r * c + channel] = stream[r * c + channel] + (u[r * c + channel] + conv);
            h.remove(0);
            h.push(now);
        }
        for seat in 0..2 {
            for k in 0..PLE_HISTORY {
                want_history[(seat * PLE_HISTORY + k) * c + channel] = window[seat][k];
            }
        }
    }
    assert_eq!(bits(&got), bits(&want));
    assert_eq!(bits(&got_history), bits(&want_history));
}

/// The attention's host definition: absolute chunks of 256 positions, fixed trees over each chunk's
/// slots for the maximum and the sum, the accumulator rescaled and the chunk's terms added in order.
fn attention_reference(q: &[f32], keys: &[Vec<f32>], values: &[Vec<f32>], scale: f32) -> Vec<f32> {
    let width = q.len();
    let positions = keys.len();
    let tree = |mut slots: Vec<f32>, max: bool| -> f32 {
        let mut stride = 128;
        while stride >= 1 {
            for i in 0..stride {
                slots[i] = if max {
                    slots[i].max(slots[i + stride])
                } else {
                    slots[i] + slots[i + stride]
                };
            }
            stride /= 2;
        }
        slots[0]
    };
    let (mut m, mut l) = (f32::NEG_INFINITY, 0.0_f32);
    let mut acc = vec![0.0_f32; width];
    let mut start = 0;
    while start < positions {
        let mut scores = vec![f32::NEG_INFINITY; 256];
        for (i, score) in scores.iter_mut().enumerate() {
            let j = start + i;
            if j < positions {
                let mut dot = 0.0_f32;
                for d in 0..width {
                    dot = q[d].mul_add(keys[j][d], dot);
                }
                *score = dot * scale;
            }
        }
        let new_m = m.max(tree(scores.clone(), true));
        let alpha = exp2(m - new_m);
        let p: Vec<f32> = scores.iter().map(|s| exp2(s - new_m)).collect();
        l = l * alpha + tree(p.clone(), false);
        for (d, a) in acc.iter_mut().enumerate() {
            *a *= alpha;
            for i in 0..(positions - start).min(256) {
                *a = p[i].mul_add(values[start + i][d], *a);
            }
        }
        m = new_m;
        start += 256;
    }
    let inverse = rcp(l);
    acc.iter().map(|a| a * inverse).collect()
}

#[test]
fn the_attention_answers_its_definition_across_chunk_edges() {
    attention_case(4, 2, &[(0, 0), (300, 259), (0, 37)]);
}

#[test]
fn the_attention_groups_twelve_query_heads_on_one_key_head() {
    attention_case(12, 12, &[(300, 270)]);
}

fn attention_case(heads: usize, group: usize, rows: &[(u32, u32)]) {
    use super::super::lane::{f16_to_f32, f64_to_f16};
    let f32_to_f16 = |value: f32| f64_to_f16(f64::from(value));
    let mut values = Values(0xa77e + heads as u64);
    let kv_heads = heads / group;
    let width = ATTENTION_HEAD;
    let window = 300;
    let position = 2 * kv_heads * width;
    let cache_values = values.many(2 * window * position, 1.0);
    let cache: Vec<u16> = cache_values.iter().map(|v| f32_to_f16(*v)).collect();
    let q_stride = heads * 2 * width;
    let q = values.many(rows.len() * q_stride, 0.3);
    let mut memory = Memory::new();
    let out = memory.zeros(rows.len() * heads * width * 4);
    let qq = memory.floats(&q);
    let cc = memory.put(
        &cache
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>(),
    );
    let records: Vec<u32> = rows.iter().flat_map(|(base, pos)| [*base, *pos]).collect();
    let rr = memory.words(&records);
    let scale = f32::from_bits(0x3fb8_aa3b) / 16.0;
    kernarg(
        &mut memory.bytes,
        &[
            (0, out.to_le_bytes().to_vec()),
            (8, qq.to_le_bytes().to_vec()),
            (16, cc.to_le_bytes().to_vec()),
            (24, rr.to_le_bytes().to_vec()),
            (32, (kv_heads as u32).to_le_bytes().to_vec()),
            (36, (group as u32).to_le_bytes().to_vec()),
            (40, (q_stride as u32).to_le_bytes().to_vec()),
            (44, ((2 * width) as u32).to_le_bytes().to_vec()),
            (48, scale.to_le_bytes().to_vec()),
            (52, magic(kv_heads as u32).to_le_bytes().to_vec()),
            (56, (position as u32).to_le_bytes().to_vec()),
            (60, ((kv_heads * width) as u32).to_le_bytes().to_vec()),
        ],
    );
    let mut grid = Grid::new(memory.bytes);
    grid.dispatch(&attention(), THREADS, (rows.len() * kv_heads) as u32, 0);
    let got = read_f32(&grid.memory, out, rows.len() * heads * width);
    for (r, (base, pos)) in rows.iter().enumerate() {
        for head in 0..heads {
            let kv = head / group;
            let slot = |j: usize| (*base as usize + j) * position;
            let keys: Vec<Vec<f32>> = (0..=*pos as usize)
                .map(|j| {
                    (0..width)
                        .map(|d| f16_to_f32(cache[slot(j) + kv * width + d]))
                        .collect()
                })
                .collect();
            let vals: Vec<Vec<f32>> = (0..=*pos as usize)
                .map(|j| {
                    (0..width)
                        .map(|d| f16_to_f32(cache[slot(j) + kv_heads * width + kv * width + d]))
                        .collect()
                })
                .collect();
            let want = attention_reference(
                &q[r * q_stride + head * 2 * width..r * q_stride + head * 2 * width + width],
                &keys,
                &vals,
                scale,
            );
            let at = (r * heads + head) * width;
            assert_eq!(
                bits(&got[at..at + width]),
                bits(&want),
                "row {r} head {head}"
            );
        }
    }
}

/// **Where the products' sixteen-token tile holds row `row`'s column `column`** of `width`-wide rows, in halves:
/// `PrefillHalf`'s layout as its program reads and stores (a group of sixteen rows, a step of 128 columns, a run of
/// sixteen, a lane `row % 16 + 16 · (which eight)`, its eight in `0, 2, 1, 3, 4, 6, 5, 7` order).
fn tile_at(row: usize, column: usize, width: usize) -> usize {
    let eight = column & 7;
    let within = (eight & !3) | ((eight & 1) << 1) | ((eight >> 1) & 1);
    (row / 16) * 16 * width
        + (column / 128) * 2048
        + ((column >> 4) & 7) * 256
        + ((row & 15) + 16 * ((column >> 3) & 1)) * 8
        + within
}

/// **Several rows' half form in the products' tile** (`TILE_HALF_ARGUMENT`): SiLU, the mix and the gated activation
/// each write row `r`'s column `j` at the tile's place, its value the `f32` row's rounded to half, every place written.
#[test]
fn several_rows_write_their_half_form_into_the_products_tile() {
    let mut values = Values(0x7117);
    let (width, rows) = (256_usize, 18_usize);
    for op in [OP_SILU, OP_SILU_MUL] {
        let a = values.many(rows * width, 3.0);
        let c = values.many(rows * width, 3.0);
        let mut memory = Memory::new();
        let out = memory.zeros(rows * width * 4);
        let aa = memory.floats(&a);
        let cc = memory.floats(&c);
        let groups = rows.div_ceil(16);
        let tile = memory.zeros(groups * 16 * width * 2);
        let chunks = width.div_ceil(256) as u32;
        let mut words = vec![
            (0, out.to_le_bytes().to_vec()),
            (8, aa.to_le_bytes().to_vec()),
            (24, cc.to_le_bytes().to_vec()),
            (32, op.to_le_bytes().to_vec()),
            (36, (width as u32).to_le_bytes().to_vec()),
            (40, (rows as u32).to_le_bytes().to_vec()),
            (44, chunks.to_le_bytes().to_vec()),
            (48, magic(chunks).to_le_bytes().to_vec()),
            (52, (width as u32).to_le_bytes().to_vec()),
            (60, (width as u32).to_le_bytes().to_vec()),
            (64, (width as u32).to_le_bytes().to_vec()),
            (0x50, tile.to_le_bytes().to_vec()),
        ];
        words.push((TILE_HALF_ARGUMENT, 1_u32.to_le_bytes().to_vec()));
        kernarg(&mut memory.bytes, &words);
        let mut grid = Grid::new(memory.bytes);
        grid.dispatch(&ops(), THREADS, rows as u32 * chunks, 0);
        for row in 0..rows {
            for column in 0..width {
                let x = a[row * width + column];
                let want = if op == OP_SILU {
                    silu(x)
                } else {
                    silu(x) * c[row * width + column]
                };
                let at = tile as usize + tile_at(row, column, width) * 2;
                let half = u16::from_le_bytes([grid.memory[at], grid.memory[at + 1]]);
                assert_eq!(
                    half,
                    super::super::lane::f64_to_f16(f64::from(want)),
                    "op {op} row {row} column {column}"
                );
            }
        }
    }
}
