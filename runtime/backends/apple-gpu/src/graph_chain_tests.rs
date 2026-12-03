// =============================================================================
// File: graph_chain_tests.rs
// Description: The elementwise chains of the Metal graph engine bit for bit: a chain in the epilogue of every register tile, of the matrix-unit pointwise convolution and of the row product g_matmul_row (against the plain product then the chain kernel) against the plain kernel's output run through the chain's operations on the host, with per-channel (the shortcut), periodic, scalar, same-element and row sides (CHANNEL indexing off the shortcut), and the elementwise chain kernel (held-back values, HardSigmoid, Clip, per-channel, periodic and scalar sides) against the same host operations; each alone and as one element of a batch of three.
// Example: cargo test --release -p tenta-backend-apple-gpu --features apple-gpu graph_chain -- --include-ignored --nocapture --test-threads=1
// =============================================================================

//! The chain words are the kernels' contract (`graph.metal`, `chain_values`): a head word (the
//! operation count, bit 8 hold the first value back) and four words an operation (code | stream is a
//! << 8 | side indexing << 9 | side space << 12 | hold the result back << 15; side offset; p1; p2).
//! Every operation of these chains is an IEEE operation the host computes the same way (add, subtract,
//! multiply, divide, the comparisons of Relu and HardSigmoid), so the host's result is the device's
//! bit for bit; a NaN is compared by NaN-ness only (its payload is not part of the contract). The
//! one-path rule: a batch's element `b` must have the bits of the same element run alone.

use crate::device::{MetalDevice, MetalPipeline};
use crate::device_tests::DEVICE;
use crate::graph_engine::{
    CONV_TILES, GROUP_THREADS, GraphEngine, WORDS, step_block, step_dispatch,
};
use std::sync::PoisonError;

const EPILOGUE_BASE: usize = 31;
const CHAIN_BASE: usize = 6;
/// The elements a thread of `g_chain` runs (`graph_engine::chain::CHAIN_RUN`): the threads a dispatch needs.
const CHAIN_RUN: usize = 4;
const SAME: u32 = 0;
const SCALAR: u32 = 1;
const INNER: u32 = 2;
const CHANNEL: u32 = 3;
const SAVED: u32 = 4;

/// One chain operation: its code (1 Relu, 3 HardSigmoid, 13 Clip, 21 Add, 22 Sub, 23 Mul, 24 Div), whether
/// the stream is the left operand, the side's indexing, space, offset and parameters, and whether its
/// result is held back.
#[derive(Clone, Copy)]
struct ChainOp {
    code: u32,
    stream_is_a: bool,
    mode: u32,
    space: u32,
    offset: u32,
    p1: u32,
    p2: u32,
    save: bool,
}

const fn unary(code: u32, p1: u32, p2: u32) -> ChainOp {
    ChainOp {
        code,
        stream_is_a: true,
        mode: 0,
        space: 0,
        offset: 0,
        p1,
        p2,
        save: false,
    }
}

const fn binary(code: u32, stream_is_a: bool, mode: u32, space: u32, offset: u32) -> ChainOp {
    ChainOp {
        code,
        stream_is_a,
        mode,
        space,
        offset,
        p1: 0,
        p2: 0,
        save: false,
    }
}

fn write_chain(words: &mut [u32; WORDS], base: usize, save_head: bool, ops: &[ChainOp]) {
    words[base] = ops.len() as u32 | (u32::from(save_head) << 8);
    for (k, op) in ops.iter().enumerate() {
        let at = base + 1 + 4 * k;
        words[at] = op.code
            | (u32::from(op.stream_is_a) << 8)
            | (op.mode << 9)
            | (op.space << 12)
            | (u32::from(op.save) << 15);
        words[at + 1] = op.offset;
        words[at + 2] = op.p1;
        words[at + 3] = op.p2;
    }
}

/// The four spaces as the host sees them: element `i` of a side read from `weights` or `inputs` at a
/// byte offset.
struct Spaces<'a> {
    weights: &'a [f32],
    inputs: &'a [f32],
}

impl Spaces<'_> {
    fn read(&self, space: u32, offset: u32, at: usize) -> f32 {
        let base = offset as usize / 4;
        match space {
            2 => self.weights[base + at],
            3 => self.inputs[base + at],
            _ => panic!("a side in space {space}"),
        }
    }
}

/// The chain on element `i` (of channel `channel`) on the host, each operation the kernel's.
fn host_chain(spaces: &Spaces<'_>, save_head: bool, ops: &[ChainOp], mut x: f32, i: usize) -> f32 {
    let mut held = if save_head { x } else { 0.0 };
    for op in ops {
        match op.code {
            1 => x = if x > 0.0 || x.is_nan() { x } else { 0.0 },
            13 => {
                // Clip, its bounds in the parameters (a missing one an infinity)
                if !x.is_nan() {
                    if x < f32::from_bits(op.p1) {
                        x = f32::from_bits(op.p1);
                    }
                    if x > f32::from_bits(op.p2) {
                        x = f32::from_bits(op.p2);
                    }
                }
            }
            3 => {
                let v = f32::from_bits(op.p1) * x + f32::from_bits(op.p2);
                let t = if v > 1.0 || v.is_nan() { 1.0 } else { v };
                x = if t > 0.0 { t } else { 0.0 };
            }
            code => {
                let y = match op.mode {
                    SAVED => held,
                    SAME => spaces.read(op.space, op.offset, i),
                    SCALAR => spaces.read(op.space, op.offset, 0),
                    INNER => spaces.read(op.space, op.offset, i % op.p1 as usize),
                    _ => spaces.read(op.space, op.offset, (i / op.p1 as usize) % op.p2 as usize),
                };
                let (a, b) = if op.stream_is_a { (x, y) } else { (y, x) };
                x = match code {
                    21 => a + b,
                    22 => a - b,
                    23 => a * b,
                    _ => a / b,
                };
            }
        }
        if op.save {
            held = x;
        }
    }
    x
}

/// Deterministic floats of magnitudes 0.05 to 4, both signs (no product of two is subnormal).
fn fill(seed: u32, count: usize) -> Vec<f32> {
    let mut state = seed.wrapping_mul(2_654_435_761).wrapping_add(0x9e37_79b9);
    (0..count)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            let unit = (state >> 8) as f32 / 16_777_216.0 * 2.0 - 1.0;
            let scale = [0.05_f32, 0.3, 1.0, 4.0][(state & 3) as usize];
            let value = unit * scale;
            if value.abs() < 1e-3 { 0.5 } else { value }
        })
        .collect()
}

fn bytes_of(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn same_value(a: u32, b: u32) -> bool {
    a == b || (f32::from_bits(a).is_nan() && f32::from_bits(b).is_nan())
}

fn first_difference(a: &[u32], b: &[u32]) -> Option<(usize, u32, u32)> {
    if a.len() != b.len() {
        return Some((usize::MAX, a.len() as u32, b.len() as u32));
    }
    a.iter()
        .zip(b)
        .position(|(x, y)| !same_value(*x, *y))
        .map(|at| (at, a[at], b[at]))
}

/// Runs one dispatch over weights and inputs and answers the first `out_len` floats of the outputs
/// as bits; the bytes past them must stay as written.
pub(crate) fn run(
    device: &MetalDevice,
    pipeline: &MetalPipeline,
    words: [u32; WORDS],
    threads: usize,
    weights: &[u8],
    inputs: &[u8],
    out_len: usize,
) -> Vec<u32> {
    run_with_geometry(
        device,
        pipeline,
        words,
        threads,
        [weights, inputs],
        &[],
        out_len,
    )
}

/// [`run`] with the geometry words a kernel reads.
pub(crate) fn run_with_geometry(
    device: &MetalDevice,
    pipeline: &MetalPipeline,
    words: [u32; WORDS],
    threads: usize,
    [weights, inputs]: [&[u8]; 2],
    geometry: &[u32],
    out_len: usize,
) -> Vec<u32> {
    let guard = 64_usize;
    let mut set = vec![
        device.allocate(16).expect("arena"),
        device.allocate(out_len * 4 + guard).expect("outputs"),
        device.allocate(weights.len().max(16)).expect("weights"),
        device.allocate(inputs.len().max(16)).expect("inputs"),
        device
            .allocate((geometry.len() * 4).max(16))
            .expect("geometry"),
    ];
    for (word, chunk) in geometry
        .iter()
        .zip(set[4].as_bytes_mut().as_chunks_mut::<4>().0)
    {
        *chunk = word.to_le_bytes();
    }
    // `g_conv_mu` reads a 2-D filter with the taps outermost, as a load keeps it.
    let [filter_at, m, cg, taps] =
        [words[5], words[13], words[14], words[15] * words[16]].map(|word| word as usize);
    let tap_copy = if pipeline.function().starts_with("g_conv_mu") && taps > 1 {
        crate::graph_engine::tap_weights(
            &weights[filter_at..filter_at + m * cg * taps * 4],
            m,
            cg,
            taps,
        )
    } else {
        vec![0_u8; 16]
    };
    set.push(device.allocate(tap_copy.len()).expect("tap weights"));
    set[5].as_bytes_mut().copy_from_slice(&tap_copy);
    set[1].as_bytes_mut().fill(0xa5);
    set[2].as_bytes_mut()[..weights.len()].copy_from_slice(weights);
    set[3].as_bytes_mut()[..inputs.len()].copy_from_slice(inputs);
    let block = step_block(&words);
    let groups = threads.div_ceil(GROUP_THREADS).max(1);
    let mut batch = device.batch(&mut set).expect("batch");
    batch
        .encode(move |set| step_dispatch(set, pipeline, block, groups))
        .expect("encode");
    batch.finish().expect("finish");
    assert!(
        set[1].as_bytes()[out_len * 4..out_len * 4 + guard]
            .iter()
            .all(|byte| *byte == 0xa5),
        "{}: a kernel wrote past its output",
        pipeline.function()
    );
    set[1].as_bytes()[..out_len * 4]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| u32::from_le_bytes(*b))
        .collect()
}

pub(crate) fn engine_or_skip(device: &MetalDevice) -> Option<GraphEngine> {
    match GraphEngine::new(device, 0) {
        Ok(engine) => Some(engine),
        Err(error) => {
            eprintln!("SKIPPED: the graph kernels did not compile on this device: {error:?}");
            None
        }
    }
}

/// (n, c, h, w, m, cg, kh, kw, stride, pad): a depthwise 3x3 with partial column tiles, a strided
/// dense 3x3 (`g_conv_mu_s2`'s epilogue), two pointwise convolutions the matrix units take (one with a partial position tile), and
/// a dense 3x3 and a pointwise convolution of odd extents `g_conv_mu` takes.
const CONVOLUTIONS: [[u32; 10]; 6] = [
    [1, 16, 13, 13, 24, 16, 3, 3, 1, 1],
    [1, 24, 13, 13, 40, 24, 1, 1, 1, 0],
    [1, 16, 37, 37, 16, 1, 3, 3, 1, 1],
    [1, 8, 20, 20, 16, 8, 3, 3, 2, 1],
    [1, 32, 16, 16, 64, 32, 1, 1, 1, 0],
    [1, 32, 12, 12, 64, 32, 1, 1, 1, 0],
];

#[test]
#[ignore = "opens the Metal device"]
fn a_convolution_epilogue_chain_gives_the_plain_kernel_and_the_chain_bits_alone_and_in_a_batch() {
    let _turn = DEVICE.lock().unwrap_or_else(PoisonError::into_inner);
    let Ok(device) = MetalDevice::open_default() else {
        eprintln!("SKIPPED: no Metal device");
        return;
    };
    let Some(engine) = engine_or_skip(&device) else {
        return;
    };
    let (mut launches, mut elements) = (0_usize, 0_usize);
    for (index, shape) in CONVOLUTIONS.iter().enumerate() {
        let [_, c, h, wd, m, cg, kh, kw, stride, pad] = shape.map(|v| v as usize);
        let ho = (h + 2 * pad - kh) / stride + 1;
        let wo = (wd + 2 * pad - kw) / stride + 1;
        let plane = ho * wo;
        // One input and one same-shape side a batch element; three elements.
        let per_x = c * h * wd;
        let per_out = m * plane;
        let mut xs: Vec<Vec<f32>> = (0..3)
            .map(|b| fill(100 + index as u32 * 10 + b, per_x))
            .collect();
        xs[1][per_x / 3] = f32::NAN;
        let sides: Vec<Vec<f32>> = (0..3)
            .map(|b| fill(200 + index as u32 * 10 + b, per_out))
            .collect();
        // Weights: the filter, the bias, a per-channel side, two scalars.
        let filter = fill(300 + index as u32, m * cg * kh * kw);
        let mut weights_f = filter.clone();
        let bias_at = weights_f.len();
        weights_f.extend(fill(400 + index as u32, m));
        let channel_at = weights_f.len();
        weights_f.extend(fill(500 + index as u32, m));
        let scalar_at = weights_f.len();
        weights_f.extend([1.25_f32, -0.375]);
        // A periodic side (`i % plane`, one value a position of the plane) and a side of one value an
        // output row (`(i / wo) % ho`, CHANNEL indexing that is not the per-channel shortcut).
        let inner_at = weights_f.len();
        weights_f.extend(fill(600 + index as u32, plane));
        let rows_at = weights_f.len();
        weights_f.extend(fill(700 + index as u32, ho));
        let weights = bytes_of(&weights_f);
        for n in [1_usize, 3] {
            let mut inputs_f: Vec<f32> = xs[..n].concat();
            let side_at = inputs_f.len();
            inputs_f.extend(sides[..n].concat());
            let inputs = bytes_of(&inputs_f);
            let out_len = n * per_out;
            let mut words = [0_u32; WORDS];
            for (slot, value) in [
                (9, n),
                (10, c),
                (11, h),
                (12, wd),
                (13, m),
                (14, cg),
                (15, kh),
                (16, kw),
                (17, ho),
                (18, wo),
                (19, stride),
                (20, stride),
                (21, pad),
                (22, pad),
                (23, 1),
                (24, 1),
                (25, m / (c / cg)),
                (26, out_len),
            ] {
                words[slot] = value as u32;
            }
            words[0] = 1;
            words[2] = 3;
            words[4] = 2;
            words[6] = 2;
            words[7] = (bias_at * 4) as u32;
            words[8] = 1;
            // Eight operations, the epilogue's limit: a per-channel side (the shortcut), a periodic
            // side, a scalar, HardSigmoid, the held-back value, a same-element side, a row side
            // (CHANNEL indexing whose p1 and p2 are not the plane and the channels, so the kernel
            // divides) and a Clip of both bounds (a Relu6's form).
            let mut ops = [
                binary(21, true, CHANNEL, 2, (channel_at * 4) as u32),
                binary(23, false, INNER, 2, (inner_at * 4) as u32),
                binary(21, true, SCALAR, 2, (scalar_at * 4 + 4) as u32),
                unary(3, (1.0_f32 / 6.0).to_bits(), 0.5_f32.to_bits()),
                binary(23, false, SAVED, 0, 0),
                binary(22, false, SAME, 3, (side_at * 4) as u32),
                binary(24, true, CHANNEL, 2, (rows_at * 4) as u32),
                unary(13, (-0.75_f32).to_bits(), 1.5_f32.to_bits()),
            ];
            ops[0].p1 = plane as u32;
            ops[0].p2 = m as u32;
            ops[1].p1 = plane as u32;
            ops[2].save = true;
            ops[6].p1 = wo as u32;
            ops[6].p2 = ho as u32;
            assert!(
                (ops[6].p1, ops[6].p2) != (plane as u32, m as u32),
                "convolution #{index}: the row side would take the per-channel shortcut"
            );
            let spaces = Spaces {
                weights: &weights_f,
                inputs: &inputs_f,
            };
            // Every register tile the shape admits and the engine's own step.
            let mut steps = Vec::new();
            for (co, px) in CONV_TILES {
                if (m as u32).is_multiple_of(co) && words[25].is_multiple_of(co) {
                    steps.push(engine.conv_tile_step(words, co, px).expect("tile step"));
                }
            }
            steps.push(engine.conv_step(words).expect("engine step"));
            for step in steps {
                // Every convolution kernel but the 1-D tap product has its epilogue form.
                let epilogue = engine
                    .chained(step.pipeline)
                    .expect("a convolution kernel with an epilogue");
                let plain = run(
                    &device,
                    step.pipeline,
                    step.words,
                    step.threads,
                    &weights,
                    &inputs,
                    out_len,
                );
                let want: Vec<u32> = plain
                    .iter()
                    .enumerate()
                    .map(|(i, bits)| {
                        host_chain(&spaces, false, &ops, f32::from_bits(*bits), i).to_bits()
                    })
                    .collect();
                let mut chained = step.words;
                write_chain(&mut chained, EPILOGUE_BASE, false, &ops);
                let got = run(
                    &device,
                    epilogue,
                    chained,
                    step.threads,
                    &weights,
                    &inputs,
                    out_len,
                );
                assert!(
                    first_difference(&want, &got).is_none(),
                    "convolution #{index} n {n} {}: the epilogue differs from the plain kernel then the chain at {:?}",
                    epilogue.function(),
                    first_difference(&want, &got)
                );
                if n == 3 {
                    // Each element of the batch has the bits of the same element alone.
                    for b in 0..3 {
                        let mut alone_inputs = xs[b].clone();
                        let alone_side = alone_inputs.len();
                        alone_inputs.extend(&sides[b]);
                        let mut alone = chained;
                        alone[9] = 1;
                        alone[26] = per_out as u32;
                        let at = EPILOGUE_BASE + 1 + 4 * 5 + 1;
                        alone[at] = (alone_side * 4) as u32;
                        let solo_step = if step.pipeline.function().starts_with("g_conv_c") {
                            let (co, px) = CONV_TILES
                                .iter()
                                .copied()
                                .find(|(co, px)| {
                                    step.pipeline.function() == format!("g_conv_c{co}p{px}")
                                })
                                .expect("a tile");
                            engine.conv_tile_step(alone, co, px).expect("solo tile")
                        } else {
                            let mut solo = engine.conv_step(alone).expect("solo step");
                            solo.words[EPILOGUE_BASE..].copy_from_slice(&alone[EPILOGUE_BASE..]);
                            solo
                        };
                        assert!(
                            std::ptr::eq(solo_step.pipeline, step.pipeline),
                            "convolution #{index}: the solo run picked {} for {}",
                            solo_step.pipeline.function(),
                            step.pipeline.function()
                        );
                        let solo = run(
                            &device,
                            engine
                                .chained(solo_step.pipeline)
                                .expect("a convolution with an epilogue kernel"),
                            solo_step.words,
                            solo_step.threads,
                            &weights,
                            &bytes_of(&alone_inputs),
                            per_out,
                        );
                        let slice = &got[b * per_out..(b + 1) * per_out];
                        assert!(
                            first_difference(slice, &solo).is_none(),
                            "convolution #{index} {}: batch element {b} differs from the element alone at {:?}",
                            step.pipeline.function(),
                            first_difference(slice, &solo)
                        );
                        launches += 1;
                    }
                }
                launches += 2;
                elements += out_len;
            }
        }
    }
    eprintln!(
        "graph chain epilogue: {} convolutions, {launches} launches, {elements} outputs a kernel, eight operations (per-channel, periodic, scalar, same-element and row sides); every epilogue equals the plain kernel then the chain, and every batch element its run alone, to_bits (NaN by NaN-ness)",
        CONVOLUTIONS.len()
    );
}

/// (n, k): a classifier head's two Gemms (the hand landmarks' 63 and its flag's 1, k = 672), a width of one column block
/// and one of a partial block over a k past one staged chunk.
const ROW_PRODUCTS: [[usize; 2]; 4] = [[63, 672], [1, 672], [8, 300], [13, 300]];

#[test]
#[ignore = "opens the Metal device"]
fn a_row_product_epilogue_gives_the_plain_kernel_then_the_chain_kernel_bits_alone_and_in_a_batch() {
    let _turn = DEVICE.lock().unwrap_or_else(PoisonError::into_inner);
    let Ok(device) = MetalDevice::open_default() else {
        eprintln!("SKIPPED: no Metal device");
        return;
    };
    let Some(engine) = engine_or_skip(&device) else {
        return;
    };
    let mut launches = 0_usize;
    for (index, [n, k]) in ROW_PRODUCTS.iter().copied().enumerate() {
        let blocks = n.div_ceil(8);
        // three rows, one a batch element, one of them with a NaN
        let mut rows: Vec<Vec<f32>> = (0..3)
            .map(|b| fill(800 + index as u32 * 10 + b, k))
            .collect();
        rows[2][k / 2] = f32::NAN;
        let sides: Vec<Vec<f32>> = (0..3)
            .map(|b| fill(900 + index as u32 * 10 + b, n))
            .collect();
        // weights: the matrix (k rows of n), the bias (n), and the clip's bounds ride in the words
        let mut weights_f = fill(1000 + index as u32, k * n);
        let bias_at = weights_f.len();
        weights_f.extend(fill(1100 + index as u32, n));
        let weights = bytes_of(&weights_f);
        // a Gemm's bias (periodic over the columns, or the one value of a one-column head), its Sigmoid, a product by a
        // same-element side and a Clip of both bounds: the chain's own expressions after the row product's sum
        let ops_at = |side_at: usize| {
            let mut ops = [
                binary(
                    21,
                    true,
                    if n == 1 { SCALAR } else { INNER },
                    2,
                    (bias_at * 4) as u32,
                ),
                unary(2, 0, 0),
                binary(23, false, SAME, 3, (side_at * 4) as u32),
                unary(13, 0.125_f32.to_bits(), 0.75_f32.to_bits()),
            ];
            ops[0].p1 = n as u32;
            ops
        };
        let mut batch_out = Vec::new();
        // the batch, then each element alone
        for chosen in [vec![0_usize, 1, 2], vec![0], vec![1], vec![2]] {
            let count = chosen.len();
            let total = count * n;
            let mut inputs_f: Vec<f32> = chosen.iter().flat_map(|b| rows[*b].clone()).collect();
            let side_at = inputs_f.len();
            inputs_f.extend(chosen.iter().flat_map(|b| sides[*b].clone()));
            let mut words = [0_u32; WORDS];
            words[0] = 1;
            words[2] = 3;
            words[4] = 2;
            words[6] = 1;
            words[7] = n as u32;
            words[8] = k as u32;
            words[9] = 0;
            words[10] = count as u32;
            words[11] = total as u32;
            words[12] = blocks as u32;
            let geometry: Vec<u32> = (0..count)
                .map(|b| (b * k) as u32)
                .chain(std::iter::repeat_n(0, count))
                .collect();
            let threads = count * blocks * GROUP_THREADS;
            let plain_pipeline = &engine.matmul_row;
            let plain = run_with_geometry(
                &device,
                plain_pipeline,
                words,
                threads,
                [&weights, &bytes_of(&inputs_f)],
                &geometry,
                total,
            );
            let ops = ops_at(side_at);
            let mut chained = words;
            write_chain(&mut chained, EPILOGUE_BASE, false, &ops);
            let got = run_with_geometry(
                &device,
                engine
                    .chained(plain_pipeline)
                    .expect("the row product's epilogue kernel"),
                chained,
                threads,
                [&weights, &bytes_of(&inputs_f)],
                &geometry,
                total,
            );
            // the two dispatches the epilogue replaces: the plain product, then the chain kernel over its output
            let mut stream_f: Vec<f32> = plain.iter().map(|bits| f32::from_bits(*bits)).collect();
            let stream_side_at = stream_f.len();
            stream_f.extend(chosen.iter().flat_map(|b| sides[*b].clone()));
            let mut chain_words = [0_u32; WORDS];
            chain_words[0] = 1;
            chain_words[2] = 3;
            chain_words[4] = total as u32;
            write_chain(&mut chain_words, CHAIN_BASE, false, &ops_at(stream_side_at));
            let want = run(
                &device,
                engine.chain_pipeline(),
                chain_words,
                total.div_ceil(CHAIN_RUN),
                &weights,
                &bytes_of(&stream_f),
                total,
            );
            assert!(
                first_difference(&want, &got).is_none(),
                "row product #{index} ({n}x{k}) of {count}: the epilogue differs from the product then the chain kernel at {:?}",
                first_difference(&want, &got)
            );
            assert!(
                got.iter().any(|bits| f32::from_bits(*bits).is_nan()) == chosen.contains(&2),
                "row product #{index}: a row's NaN reaches its outputs and no other"
            );
            if let [alone] = chosen.as_slice() {
                let slice = &batch_out[alone * n..(alone + 1) * n];
                assert!(
                    first_difference(slice, &got).is_none(),
                    "row product #{index}: batch element {alone} differs from the element alone at {:?}",
                    first_difference(slice, &got)
                );
            } else {
                batch_out = got;
            }
            launches += 3;
        }
    }
    eprintln!(
        "graph chain row product: {} products, {launches} launches; every epilogue (bias, Sigmoid, a same-element product, a Clip) equals the plain product then the chain kernel, and every batch element its run alone, to_bits (NaN by NaN-ness)",
        ROW_PRODUCTS.len()
    );
}

#[test]
#[ignore = "opens the Metal device"]
fn the_elementwise_chain_holds_values_back_and_gives_the_host_operations_bits_alone_and_in_a_batch()
{
    let _turn = DEVICE.lock().unwrap_or_else(PoisonError::into_inner);
    let Ok(device) = MetalDevice::open_default() else {
        eprintln!("SKIPPED: no Metal device");
        return;
    };
    let Some(engine) = engine_or_skip(&device) else {
        return;
    };
    // neither the plane nor the whole is a multiple of the elements a thread runs: a thread crosses a
    // channel, a batch element and the result's end
    let (channels, plane) = (23_usize, 391_usize);
    let per = channels * plane;
    let mut xs: Vec<Vec<f32>> = (0..3).map(|b| fill(700 + b, per)).collect();
    xs[2][5] = f32::NAN;
    xs[0][7] = f32::INFINITY;
    let mut weights_f = fill(800, channels);
    let inner_at = weights_f.len();
    weights_f.extend(fill(801, plane));
    let scalar_at = weights_f.len();
    weights_f.push(0.625);
    let weights = bytes_of(&weights_f);
    let mut ops = [
        binary(23, true, CHANNEL, 2, 0),
        binary(21, false, SAVED, 0, 0),
        unary(3, 0.2_f32.to_bits(), 0.5_f32.to_bits()),
        binary(23, true, SAVED, 0, 0),
        binary(22, true, INNER, 2, (inner_at * 4) as u32),
        binary(24, false, SCALAR, 2, (scalar_at * 4) as u32),
        unary(13, (-1.25_f32).to_bits(), f32::INFINITY.to_bits()),
        unary(13, f32::NEG_INFINITY.to_bits(), 2.5_f32.to_bits()),
        unary(13, 0.0_f32.to_bits(), 1.75_f32.to_bits()),
        unary(13, f32::NAN.to_bits(), 1.5_f32.to_bits()),
        unary(13, 1.25_f32.to_bits(), 0.5_f32.to_bits()),
        unary(1, 0, 0),
    ];
    ops[0].p1 = plane as u32;
    ops[0].p2 = channels as u32;
    ops[4].p1 = plane as u32;
    ops[1].save = true;
    let mut got_batch = Vec::new();
    for n in [3_usize, 1] {
        let inputs_f: Vec<f32> = xs[..n].concat();
        let total = n * per;
        let mut words = [0_u32; WORDS];
        words[0] = 1;
        words[2] = 3;
        words[4] = total as u32;
        write_chain(&mut words, CHAIN_BASE, true, &ops);
        let got = run(
            &device,
            engine.chain_pipeline(),
            words,
            total.div_ceil(CHAIN_RUN),
            &weights,
            &bytes_of(&inputs_f),
            total,
        );
        let spaces = Spaces {
            weights: &weights_f,
            inputs: &inputs_f,
        };
        let want: Vec<u32> = inputs_f
            .iter()
            .enumerate()
            .map(|(i, x)| host_chain(&spaces, true, &ops, *x, i).to_bits())
            .collect();
        assert!(
            first_difference(&want, &got).is_none(),
            "n {n}: the chain kernel differs from the host operations at {:?}",
            first_difference(&want, &got)
        );
        if n == 3 {
            got_batch = got;
        } else {
            for b in 0..3 {
                let alone_f = xs[b].clone();
                let mut words = [0_u32; WORDS];
                words[0] = 1;
                words[2] = 3;
                words[4] = per as u32;
                write_chain(&mut words, CHAIN_BASE, true, &ops);
                let alone = run(
                    &device,
                    engine.chain_pipeline(),
                    words,
                    per.div_ceil(CHAIN_RUN),
                    &weights,
                    &bytes_of(&alone_f),
                    per,
                );
                let slice = &got_batch[b * per..(b + 1) * per];
                assert!(
                    first_difference(slice, &alone).is_none(),
                    "batch element {b} differs from the element alone at {:?}",
                    first_difference(slice, &alone)
                );
            }
        }
    }
    eprintln!(
        "graph chain: {} operations (a held head, a held result, HardSigmoid, Clip, per-channel, periodic and scalar sides) over {channels} x {plane}, alone and in a batch of three, equal the host operations to_bits",
        ops.len()
    );
}
