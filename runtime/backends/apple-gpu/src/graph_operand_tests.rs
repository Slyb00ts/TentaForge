// =============================================================================
// File: graph_operand_tests.rs
// Description: A Conv's, a ConvTranspose's and a MatMul's operand terms on the Metal graph engine (ADR-0050 amendment of 2026-12-01): every kernel of the one-term library answers, bit for bit, the f32 library's answer on operands the host rounded to binary16 first.
// Example: cargo test --release -p tenta-backend-apple-gpu --features apple-gpu graph_operand -- --ignored --nocapture
// =============================================================================

//! Each kernel form of a Conv (the reference, every register tile a shape admits, the engine's own pick, and the
//! matrix-unit forms whole and split), the three MatMul kernels and the ConvTranspose run twice: the one-term library's
//! kernel (`GraphEngine::new(device, 1)`) on the raw operands, and the f32 library's on operands rounded on the host
//! (`one_term`: clamped to binary16's range, rounded to nearest even, subnormals kept). The bias is no operand and is
//! never rounded. The two runs must give the same bits (a NaN by NaN-ness). The data holds values the rounding moves:
//! magnitudes past binary16's range, under its normal range and in its subnormals, infinities and a NaN.

use crate::device::MetalDevice;
use crate::device_tests::DEVICE;
use crate::graph_engine::{
    CONV_TILES, GROUP_THREADS, GraphEngine, Step, WORDS, step_block, step_dispatch, tap_weights,
};
use std::sync::PoisonError;

/// (bias, n, c, h, w, m, cg, kh, kw, ho, wo, sh, sw, pt, pl, dh, dw, outputs per group)
type Shape = [u32; 18];

include!("graph_conv_shapes.in");

/// The forms Supertonic-3's graphs dispatch beside the detectors' shapes: a pointwise Conv (`g_conv_pw`), a 1-D Conv
/// with taps (`g_conv_tap`) and a depthwise 1-D Conv of five taps (the register tiles).
const SPEECH: [Shape; 3] = [
    [0, 1, 16, 1, 48, 32, 16, 1, 1, 1, 48, 1, 1, 0, 0, 1, 1, 32],
    [0, 1, 16, 1, 64, 32, 16, 1, 5, 1, 64, 1, 1, 0, 2, 1, 1, 32],
    [0, 1, 64, 1, 96, 64, 1, 1, 5, 1, 96, 1, 1, 0, 2, 1, 1, 1],
];

/// **One binary16 term of `v`**, the host's: clamped to binary16's range (a NaN stays a NaN), rounded to nearest even
/// with binary16's subnormals kept.
pub(crate) fn one_term(v: f32) -> f32 {
    if v.is_nan() {
        return v;
    }
    let clamped = v.clamp(-65504.0, 65504.0);
    let magnitude = clamped.abs();
    if magnitude == 0.0 {
        return clamped;
    }
    let exponent = (((magnitude.to_bits() >> 23) & 0xff) as i32 - 127).max(-14);
    let step = (exponent as f32 - 10.0).exp2();
    ((magnitude / step).round_ties_even() * step).copysign(clamped)
}

/// Values the rounding moves: past binary16's range, under its normal range, in its subnormals, and plain ones with
/// more bits than eleven.
fn data(seed: u32, count: usize) -> Vec<f32> {
    let mut state = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
    (0..count)
        .map(|i| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            let unit = (state >> 8) as f32 / (1 << 24) as f32 * 2.0 - 1.0;
            match i % 23 {
                5 => unit * 1.0e5,
                11 => unit * 3.0e-5,
                17 => unit * 2.0e-7,
                _ => unit * 3.0,
            }
        })
        .collect()
}

fn bytes_of(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// One step on the device: the filter (`w_len` floats, then the bias) in the weights' space, `x` in the inputs'.
#[allow(clippy::too_many_arguments)]
fn run(
    device: &MetalDevice,
    engine: &GraphEngine,
    step: &Step<'_>,
    weights: &[u8],
    w_len: usize,
    taps_of: [usize; 3],
    x: &[f32],
    out_len: usize,
) -> Vec<u32> {
    let [m, cg, taps_count] = taps_of;
    let taps = if engine.reads_tap_weights(step.pipeline) && taps_count > 1 {
        tap_weights(&weights[..w_len * 4], m, cg, taps_count)
    } else {
        vec![0_u8; 16]
    };
    run_with(device, step, weights, x, &[0, 0], &taps, out_len)
}

/// One step on the device: `weights` in the weights' space, `x` in the inputs', `geometry` and `taps` as given.
fn run_with(
    device: &MetalDevice,
    step: &Step<'_>,
    weights: &[u8],
    x: &[f32],
    geometry: &[u32],
    taps: &[u8],
    out_len: usize,
) -> Vec<u32> {
    let geometry: Vec<u8> = geometry.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut set = vec![
        device.allocate(16).expect("arena"),
        device.allocate((out_len * 4).max(16)).expect("outputs"),
        device.allocate(weights.len().max(16)).expect("weights"),
        device.allocate((x.len() * 4).max(16)).expect("inputs"),
        device.allocate(geometry.len().max(16)).expect("geometry"),
        device.allocate(taps.len().max(16)).expect("tap weights"),
    ];
    set[2].as_bytes_mut()[..weights.len()].copy_from_slice(weights);
    set[3].as_bytes_mut()[..x.len() * 4].copy_from_slice(&bytes_of(x));
    set[4].as_bytes_mut()[..geometry.len()].copy_from_slice(&geometry);
    set[5].as_bytes_mut()[..taps.len()].copy_from_slice(taps);
    let block = step_block(&step.words);
    let groups = step.threads.div_ceil(GROUP_THREADS).max(1);
    let pipeline = step.pipeline;
    let mut batch = device.batch(&mut set).expect("batch");
    batch
        .encode(move |set| step_dispatch(set, pipeline, block, groups))
        .expect("encode");
    batch.finish().expect("finish");
    set[1].as_bytes()[..out_len * 4]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| u32::from_le_bytes(*b))
        .collect()
}

/// Every form of the Conv of `words` (`m` output channels, `out_len` outputs) built on `engine`: the reference, every register
/// tile the shape admits, the engine's own pick, and the matrix units whole and split where they take it.
fn conv_forms(
    engine: &GraphEngine,
    words: [u32; WORDS],
    m: usize,
    out_len: usize,
) -> Vec<(&crate::device::MetalPipeline, [u32; WORDS], usize)> {
    let mut forms = vec![(&engine.conv_reference, words, out_len)];
    for (co, px) in CONV_TILES {
        if (m as u32).is_multiple_of(co) && words[25].is_multiple_of(co) {
            let step = engine.conv_tile_step(words, co, px).expect("a tile");
            forms.push((step.pipeline, step.words, step.threads));
        }
    }
    let chosen = engine.conv_step(words).expect("the engine's step");
    forms.push((chosen.pipeline, chosen.words, chosen.threads));
    for split in [false, true] {
        if let Some(step) = engine
            .conv_matrix_step(words, Some(split))
            .expect("a matrix step")
        {
            forms.push((step.pipeline, step.words, step.threads));
        }
    }
    forms
}

/// The MatMul kernel `kernel` of `engine`: 0 the row product, 1 one thread an output, 2 the tiles.
fn matmul_kernel(engine: &GraphEngine, kernel: usize) -> &crate::device::MetalPipeline {
    match kernel {
        0 => &engine.matmul_row,
        1 => &engine.matmul,
        _ => &engine.matmul_tile,
    }
}

/// Equal bits, a NaN by NaN-ness.
fn same(a: u32, b: u32) -> bool {
    a == b || (f32::from_bits(a).is_nan() && f32::from_bits(b).is_nan())
}

#[test]
#[ignore = "runs every Conv kernel form on the Metal device"]
fn one_operand_term_is_each_convs_f32_answer_on_rounded_operands() {
    let _turn = DEVICE.lock().unwrap_or_else(PoisonError::into_inner);
    let device = MetalDevice::open_default().expect("a Metal device");
    let engine = GraphEngine::new(&device, 0).expect("the f32 kernels compile");
    let one = GraphEngine::new(&device, 1).expect("the one-term kernels compile");
    let shapes: Vec<&Shape> = RECORDED
        .iter()
        .chain(EDGES.iter())
        .chain(MATRIX_UNIT.iter())
        .chain(STRIDED_MATRIX_UNIT.iter())
        .chain(KEPT_ON_TILES.iter())
        .chain(ROW_PRODUCT.iter())
        .chain(SPEECH.iter())
        .collect();
    let mut functions = std::collections::BTreeSet::new();
    // The kernels whose answer one term moved on some shape: every kernel that ran must be among them.
    let mut moved_by = std::collections::BTreeSet::new();
    let (mut runs, mut moved) = (0_usize, 0_usize);
    for (index, shape) in shapes.iter().enumerate() {
        for bias in [false, true] {
            let mut words = [0_u32; WORDS];
            words[9..26].copy_from_slice(&shape[1..18]);
            let [n, c, h, wd, m, cg, kh, kw, ho, wo] =
                [9, 10, 11, 12, 13, 14, 15, 16, 17, 18].map(|slot| words[slot] as usize);
            let (x_len, w_len, out_len) = (n * c * h * wd, m * cg * kh * kw, n * m * ho * wo);
            let seed = index as u32 * 11 + u32::from(bias);
            let mut x = data(seed + 1, x_len);
            let mut filter = data(seed + 2, w_len);
            if x_len > 4 && w_len > 4 {
                x[1] = f32::INFINITY;
                filter[2] = f32::NEG_INFINITY;
                x[x_len - 2] = f32::NAN;
            }
            let rounded_x: Vec<f32> = x.iter().copied().map(one_term).collect();
            let rounded_filter: Vec<f32> = filter.iter().copied().map(one_term).collect();
            moved += x
                .iter()
                .zip(&rounded_x)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            let weights_of = |filter: &[f32]| {
                let mut weights = bytes_of(filter);
                weights.resize(weights.len().next_multiple_of(16), 0);
                weights
            };
            let (mut raw, mut rounded) = (weights_of(&filter), weights_of(&rounded_filter));
            let bias_at = raw.len();
            let bias_values = bytes_of(&data(seed + 3, m));
            raw.extend(&bias_values);
            rounded.extend(&bias_values);
            words[0] = 1;
            words[2] = 3;
            words[4] = 2;
            if bias {
                words[6] = 2;
                words[7] = bias_at as u32;
                words[8] = 1;
            }
            words[26] = out_len as u32;
            // Every form a shape admits, built the same way on the two engines.
            let (plain_forms, one_forms) = (
                conv_forms(&engine, words, m, out_len),
                conv_forms(&one, words, m, out_len),
            );
            assert_eq!(plain_forms.len(), one_forms.len());
            for ((pipeline, words, threads), (one_pipeline, one_words, one_threads)) in
                plain_forms.into_iter().zip(one_forms)
            {
                assert_eq!(
                    (pipeline.function(), words, threads),
                    (one_pipeline.function(), one_words, one_threads),
                    "the two engines pick one form"
                );
                let form = Step {
                    pipeline,
                    words,
                    threads,
                };
                functions.insert(form.pipeline.function().to_owned());
                let half = Step {
                    pipeline: one_pipeline,
                    words,
                    threads,
                };
                let exact = Step {
                    pipeline,
                    words,
                    threads,
                };
                let taps = [m, cg, kh * kw];
                let got = run(&device, &one, &half, &raw, w_len, taps, &x, out_len);
                let want = run(
                    &device, &engine, &exact, &rounded, w_len, taps, &rounded_x, out_len,
                );
                let first = got.iter().zip(&want).position(|(a, b)| !same(*a, *b));
                assert!(
                    first.is_none(),
                    "shape #{index} {shape:?} bias {bias}: {} under one term differs from its f32 run on rounded operands at {first:?}: {:?} against {:?}",
                    form.pipeline.function(),
                    first.map(|at| f32::from_bits(got[at])),
                    first.map(|at| f32::from_bits(want[at]))
                );
                let plain = run(&device, &engine, &exact, &raw, w_len, taps, &x, out_len);
                if got.iter().zip(&plain).any(|(a, b)| !same(*a, *b)) {
                    moved_by.insert(form.pipeline.function().to_owned());
                }
                runs += 1;
            }
        }
    }
    assert_eq!(
        moved_by, functions,
        "a kernel whose answer one term never moved does not round its operands"
    );
    eprintln!(
        "graph operand terms: {} shapes, {runs} runs, {moved} inputs the rounding moved, kernels {functions:?}",
        shapes.len()
    );
    for kernel in [
        "g_conv_ref",
        "g_conv_pw",
        "g_conv_tap",
        "g_conv_mu",
        "g_conv_mu_s2",
        "g_conv_row",
    ] {
        assert!(
            functions
                .iter()
                .any(|function| function.starts_with(kernel)),
            "no shape ran {kernel}"
        );
    }
    assert!(
        functions
            .iter()
            .any(|function| function.starts_with("g_conv_c")),
        "no shape ran a register tile"
    );
    assert!(
        functions
            .iter()
            .any(|function| function.ends_with("_split")),
        "no shape ran a split form"
    );
}

#[test]
fn the_hosts_one_term_rounds_to_nearest_even_and_clamps() {
    assert_eq!(one_term(1.0), 1.0);
    assert_eq!(one_term(1.0 + 2.0_f32.powi(-11)), 1.0, "a tie to even");
    assert_eq!(
        one_term(1.0 + 3.0 * 2.0_f32.powi(-11)),
        1.0 + 2.0_f32.powi(-9),
        "a tie up to even"
    );
    assert_eq!(one_term(1.0e6), 65504.0);
    assert_eq!(one_term(f32::NEG_INFINITY), -65504.0);
    assert_eq!(
        one_term(2.0_f32.powi(-24)),
        2.0_f32.powi(-24),
        "the least subnormal"
    );
    assert_eq!(
        one_term(2.0_f32.powi(-26)),
        0.0,
        "under half the least subnormal"
    );
    assert!(one_term(f32::NAN).is_nan());
}

/// The operands of a product: values the rounding moves, an infinity and a NaN in `b`'s columns, and in `a` too where
/// it has more than one row (one row that is not finite would leave no output finite).
fn operands(seed: u32, rows: usize, a_len: usize, b_len: usize) -> (Vec<f32>, Vec<f32>) {
    let (mut a, mut b) = (data(seed, a_len), data(seed + 1, b_len));
    if rows > 1 {
        a[1] = f32::INFINITY;
        a[a_len - 2] = f32::NAN;
    }
    b[2] = f32::NEG_INFINITY;
    b[b_len - 2] = f32::NAN;
    (a, b)
}

/// The kernel run under one term on raw operands and under none on rounded ones: `a` in the inputs' space, `b` (and a
/// bias after it) in the weights'.
#[allow(clippy::too_many_arguments)]
fn compare(
    device: &MetalDevice,
    step: Step<'_>,
    one: &crate::device::MetalPipeline,
    a: &[f32],
    b: &[f32],
    bias: Option<&[f32]>,
    geometry: &[u32],
    out_len: usize,
    label: &str,
) {
    let weights_of = |b: &[f32]| {
        let mut weights = bytes_of(b);
        weights.resize(weights.len().next_multiple_of(16), 0);
        if let Some(bias) = bias {
            weights.extend(bytes_of(bias));
        }
        weights
    };
    let rounded_a: Vec<f32> = a.iter().copied().map(one_term).collect();
    let rounded_b: Vec<f32> = b.iter().copied().map(one_term).collect();
    let half = Step {
        pipeline: one,
        words: step.words,
        threads: step.threads,
    };
    let exact = step;
    let got = run_with(device, &half, &weights_of(b), a, geometry, &[], out_len);
    let want = run_with(
        device,
        &exact,
        &weights_of(&rounded_b),
        &rounded_a,
        geometry,
        &[],
        out_len,
    );
    let plain = run_with(device, &exact, &weights_of(b), a, geometry, &[], out_len);
    let first = got.iter().zip(&want).position(|(x, y)| !same(*x, *y));
    assert!(
        first.is_none(),
        "{label}: {} under one term differs from its f32 run on rounded operands at {first:?}",
        one.function()
    );
    assert!(
        got.iter().zip(&plain).any(|(x, y)| !same(*x, *y)),
        "{label}: one term changed nothing, so the kernel does not round its operands"
    );
}

#[test]
#[ignore = "runs the MatMul and ConvTranspose kernels on the Metal device"]
fn one_operand_term_is_each_products_f32_answer_on_rounded_operands() {
    let _turn = DEVICE.lock().unwrap_or_else(PoisonError::into_inner);
    let device = MetalDevice::open_default().expect("a Metal device");
    let engine = GraphEngine::new(&device, 0).expect("the f32 kernels compile");
    let one = GraphEngine::new(&device, 1).expect("the one-term kernels compile");
    // (m, n, k): the row product, one thread an output, and the tiles (4096 outputs and more), with edges past a tile.
    for (index, (kernel, m, n, k)) in [
        (0, 1_usize, 13_usize, 1001_usize),
        (0, 1, 512, 64),
        (1, 3, 7, 129),
        (1, 2, 512, 64),
        (2, 70, 130, 77),
        (2, 64, 128, 192),
    ]
    .into_iter()
    .enumerate()
    {
        let (a, b) = operands(index as u32 * 5 + 1, m, m * k, k * n);
        let total = m * n;
        let mut words = [0_u32; WORDS];
        words[0] = 1;
        words[2] = 3;
        words[4] = 2;
        words[6] = m as u32;
        words[7] = n as u32;
        words[8] = k as u32;
        words[9] = 0;
        words[10] = 1;
        words[11] = total as u32;
        let pipeline = matmul_kernel(&engine, kernel);
        let threads = if kernel == 0 {
            words[12] = n.div_ceil(8) as u32;
            n.div_ceil(8) * GROUP_THREADS
        } else if kernel == 2 {
            words[12] = n.div_ceil(64) as u32;
            words[13] = m.div_ceil(32) as u32;
            n.div_ceil(64) * m.div_ceil(32) * GROUP_THREADS
        } else {
            total
        };
        let step = Step {
            pipeline,
            words,
            threads,
        };
        compare(
            &device,
            step,
            matmul_kernel(&one, kernel),
            &a,
            &b,
            None,
            &[0, 0],
            total,
            &format!("matmul {m}x{n}x{k}"),
        );
    }
    // A ConvTranspose `[1, c, h, w]` by `[c, m, kh, kw]` with its stride the kernel (`g_convt`'s one form), with a bias.
    let (c, h, wd, m, kh, kw) = (37_usize, 6_usize, 7_usize, 3_usize, 3_usize, 2_usize);
    let (ho, wo) = (h * kh, wd * kw);
    let (x, w) = operands(41, 2, c * h * wd, c * m * kh * kw);
    let bias = data(43, m);
    let mut words = [0_u32; WORDS];
    words[0] = 1;
    words[2] = 3;
    words[4] = 2;
    words[6] = 2;
    words[7] = ((c * m * kh * kw * 4).next_multiple_of(16)) as u32;
    words[8] = 1;
    for (slot, value) in [
        (9, c),
        (10, h),
        (11, wd),
        (12, m),
        (13, kh),
        (14, kw),
        (15, ho),
        (16, wo),
    ] {
        words[slot] = value as u32;
    }
    let total = m * ho * wo;
    words[17] = total as u32;
    let step = Step {
        pipeline: &engine.convt,
        words,
        threads: total,
    };
    compare(
        &device,
        step,
        &one.convt,
        &x,
        &w,
        Some(&bias),
        &[0, 0],
        total,
        "convtranspose",
    );
}
