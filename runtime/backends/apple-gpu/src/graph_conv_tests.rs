// =============================================================================
// File: graph_conv_tests.rs
// Description: The register-tiled convolution kernels of the Metal graph engine against the one-thread-per-output reference kernel (`g_conv_ref`), bit for bit, on every convolution geometry the YOLOX-tiny, YuNet and PP-OCRv5 detection and recognition graphs dispatch, and on odd sizes that do not divide the tile.
// Example: cargo test --release -p tenta-backend-apple-gpu --features apple-gpu graph_conv -- --include-ignored --nocapture
// =============================================================================

//! A shape is the 18 parameter words of a Conv dispatch (`graph.metal`, words 8 to 25): bias flag,
//! n, c, h, w, m, c per group, kh, kw, ho, wo, stride h and w, pad top and left, dilation h and w,
//! outputs per group. The first block was recorded from the engine's own dispatch of the four
//! pinned models on the 14-image set; the second block is odd extents, groups and dilations the
//! tile edges must survive. Each shape runs with and without a bias, on deterministic inputs whose
//! sums are order-sensitive, and the tiled output must equal the reference's `to_bits`. The step
//! the engine really picks is run too; where it picked a matrix-unit kernel (a sum in another
//! order by design) that run is held to a dot-product error bound instead; every register tile the
//! shape admits is run as well. Each run's output is followed by guard bytes that must stay as
//! written, and a second pass puts an infinity and a NaN in the input and the filter.
//!
//! The bit-identity claim is for the register-tiled kernels (`g_conv_tiled`) only: the matrix-unit
//! kernels `g_conv_pw`, `g_conv_tap` and `g_conv_mu` sum in another order by design and are held to the bound
//! `8 * 2^-23 * (sqrt(K) * max|x| * max|w| + max|bias|)` over the finite inputs, K being the terms of
//! one dot product, and to the reference's NaNs and infinities exactly.

use crate::device::MetalDevice;
use crate::device_tests::DEVICE;
use crate::graph_engine::{
    CONV_TILES, GROUP_THREADS, GraphEngine, WORDS, step_block, step_dispatch, tap_weights,
};
use std::sync::PoisonError;

/// (bias, n, c, h, w, m, cg, kh, kw, ho, wo, sh, sw, pt, pl, dh, dw, outputs per group)
type Shape = [u32; 18];

include!("graph_conv_shapes.in");

/// Deterministic order-sensitive floats: magnitudes over two decades, both signs.
fn fill(seed: u32, count: usize) -> Vec<f32> {
    let mut state = seed.wrapping_mul(2_654_435_761).wrapping_add(0x9e37_79b9);
    (0..count)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            let unit = (state >> 8) as f32 / 16_777_216.0 * 2.0 - 1.0;
            let scale = [0.05_f32, 0.3, 1.0, 4.0][(state & 3) as usize];
            unit * scale
        })
        .collect()
}

fn bytes_of(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// Equal bits, or both NaN (a NaN's payload is not part of the contract).
fn same_value(a: u32, b: u32) -> bool {
    a == b || (f32::from_bits(a).is_nan() && f32::from_bits(b).is_nan())
}

/// The first position two outputs differ at, with both bit patterns.
fn first_difference(a: &[u32], b: &[u32]) -> Option<(usize, u32, u32)> {
    a.iter()
        .zip(b)
        .position(|(x, y)| !same_value(*x, *y))
        .map(|at| (at, a[at], b[at]))
}

#[test]
#[ignore = "opens the Metal device"]
fn the_tiled_convolutions_equal_the_reference_bit_for_bit() {
    let _turn = DEVICE.lock().unwrap_or_else(PoisonError::into_inner);
    let Ok(device) = MetalDevice::open_default() else {
        eprintln!("SKIPPED: no Metal device");
        return;
    };
    let engine = match GraphEngine::new(&device, 0) {
        Ok(engine) => engine,
        Err(error) => {
            eprintln!("SKIPPED: the graph kernels did not compile on this device: {error:?}");
            return;
        }
    };
    let shapes: Vec<&Shape> = RECORDED
        .iter()
        .chain(EDGES.iter())
        .chain(MATRIX_UNIT.iter())
        .chain(STRIDED_MATRIX_UNIT.iter())
        .chain(KEPT_ON_TILES.iter())
        .chain(ROW_PRODUCT.iter())
        .collect();
    let (mut runs, mut tile_runs, mut picked_tiled, mut picked_matrix, mut elements) =
        (0, 0, 0, 0, 0_usize);
    let mut picked_rows = 0;
    let mut worst_ratio = 0.0_f32;
    for (index, shape) in shapes.iter().enumerate() {
        for (bias, special) in [(false, false), (true, false), (false, true), (true, true)] {
            let mut words = [0_u32; WORDS];
            words[9..26].copy_from_slice(&shape[1..18]);
            let [n, c, h, wd, m, cg, kh, kw, ho, wo] =
                [9, 10, 11, 12, 13, 14, 15, 16, 17, 18].map(|slot| words[slot] as usize);
            let x_len = n * c * h * wd;
            let w_len = m * cg * kh * kw;
            let out_len = n * m * ho * wo;
            let seed = index as u32 * 7 + u32::from(bias);
            let guard = 64_usize;
            let mut x = fill(seed + 1, x_len);
            let mut filter = fill(seed + 2, w_len);
            if special {
                // An infinity and a NaN early in the input, an infinity in the filter. On a plane
                // of one position every output of a group reads every input of its batch element,
                // so there only a batch has them (its last element is clean) and a lone element's
                // outputs are decided by the weights' values below.
                let one_position = crate::graph_engine::conv_plane_is_one_position(&words);
                if x_len > 1 && (!one_position || n > 1) {
                    x[0] = f32::INFINITY;
                    x[x_len / 2] = f32::NAN;
                }
                // And in the channels past the last whole block of eight, which a matrix-unit
                // kernel gathers: an infinity in the last channel, a NaN in the first of them.
                if c % 8 != 0 && c > 8 {
                    x[(c - 1) * h * wd + h * wd / 2] = f32::INFINITY;
                    x[(c - c % 8) * h * wd + 1] = f32::NAN;
                }
                filter[w_len / 2] = f32::NEG_INFINITY;
                // And where the kernel has taps: an infinity at the last tap of the last output
                // channel and a NaN at the third tap of the second, so the padding at a row's
                // right end and below the last row meets a filter value that is not finite.
                if kh * kw > 2 && m > 1 {
                    filter[w_len - 1] = f32::INFINITY;
                    filter[cg * kh * kw + 2] = f32::NAN;
                }
                // And on a plane of one position (the row product): a NaN weight in the middle of
                // the second output's row, an infinite one at the last channel of the last.
                if one_position && m > 1 {
                    filter[cg + cg / 2] = f32::NAN;
                    filter[w_len - 1] = f32::INFINITY;
                }
            }
            let mut weights = bytes_of(&filter);
            weights.resize(weights.len().next_multiple_of(16), 0);
            let bias_at = weights.len();
            weights.extend(bytes_of(&fill(seed + 3, m)));
            // Homes: the destination in the outputs (space 1), x in the inputs (3), the filter and
            // the bias in the weights (2).
            words[0] = 1;
            words[2] = 3;
            words[4] = 2;
            if bias {
                words[6] = 2;
                words[7] = bias_at as u32;
                words[8] = 1;
            }
            words[26] = out_len as u32;
            let run = |pipeline, words: [u32; WORDS], threads: usize| -> Vec<u32> {
                let mut set = vec![
                    device.allocate(16).expect("arena"),
                    device.allocate(out_len * 4 + guard).expect("outputs"),
                    device.allocate(weights.len().max(16)).expect("weights"),
                    device.allocate((x_len * 4).max(16)).expect("inputs"),
                    device.allocate(16).expect("geometry"),
                ];
                // `g_conv_mu` reads a 2-D filter with the taps outermost, as a load keeps it.
                let taps = if engine.reads_tap_weights(pipeline) && kh * kw > 1 {
                    tap_weights(&weights[..w_len * 4], m, cg, kh * kw)
                } else {
                    vec![0_u8; 16]
                };
                set.push(device.allocate(taps.len()).expect("tap weights"));
                set[5].as_bytes_mut().copy_from_slice(&taps);
                set[1].as_bytes_mut().fill(0xa5);
                set[2].as_bytes_mut()[..weights.len()].copy_from_slice(&weights);
                set[3].as_bytes_mut()[..x_len * 4].copy_from_slice(&bytes_of(&x));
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
                    "shape #{index} {shape:?}: a kernel wrote past its output"
                );
                set[1].as_bytes()[..out_len * 4]
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|b| u32::from_le_bytes(*b))
                    .collect()
            };
            let reference = run(&engine.conv_reference, words, out_len);
            // Every tile the shape admits, not only the one the engine would pick.
            for (co, px) in CONV_TILES {
                if !(m as u32).is_multiple_of(co) || !words[25].is_multiple_of(co) {
                    continue;
                }
                let tiled = engine.conv_tile_step(words, co, px).expect("tiled step");
                let forced = run(tiled.pipeline, tiled.words, tiled.threads);
                assert!(
                    reference == forced,
                    "shape #{index} {shape:?} bias {bias}: the tile {} differs from the reference at {:?}",
                    tiled.pipeline.function(),
                    first_difference(&reference, &forced)
                );
                tile_runs += 1;
            }
            let chosen = engine.conv_step(words).expect("engine step");
            // The shapes named for the matrix units run on them, the ones named beside them do not.
            let on_matrix_units = chosen.pipeline.function().starts_with("g_conv_mu");
            assert!(
                !MATRIX_UNIT.contains(shape) || on_matrix_units,
                "shape #{index} {shape:?} left the matrix units for {}",
                chosen.pipeline.function()
            );
            assert!(
                !STRIDED_MATRIX_UNIT.contains(shape)
                    || chosen.pipeline.function().starts_with("g_conv_mu_s2"),
                "shape #{index} {shape:?} left the strided matrix units for {}",
                chosen.pipeline.function()
            );
            assert!(
                !KEPT_ON_TILES.contains(shape)
                    || chosen.pipeline.function().starts_with("g_conv_c"),
                "shape #{index} {shape:?} left the register tiles for {}",
                chosen.pipeline.function()
            );
            // A plane of one position runs the row product, whose bytes are the register tiles'
            // (a NaN's payload too: the two add the same products in the same order).
            let on_row_product = chosen.pipeline.function() == "g_conv_row";
            assert_eq!(
                on_row_product,
                crate::graph_engine::conv_plane_is_one_position(&words),
                "shape #{index} {shape:?} runs {}",
                chosen.pipeline.function()
            );
            assert!(
                !ROW_PRODUCT.contains(shape) || on_row_product,
                "shape #{index} {shape:?} left the row product for {}",
                chosen.pipeline.function()
            );
            if on_row_product {
                let tiled = engine.conv_tiled_step(words).expect("tiled step");
                let tiles = run(tiled.pipeline, tiled.words, tiled.threads);
                let rows = run(chosen.pipeline, chosen.words, chosen.threads);
                assert!(
                    tiles == rows,
                    "shape #{index} {shape:?} bias {bias}: the row product differs from the register tiles at {:?}",
                    tiles.iter().zip(&rows).position(|(a, b)| a != b)
                );
                picked_rows += 1;
            }
            if chosen.pipeline.function().starts_with("g_conv_c") || on_row_product {
                let engine_run = run(chosen.pipeline, chosen.words, chosen.threads);
                assert!(
                    reference == engine_run,
                    "shape #{index} {shape:?}: the engine's step differs at {:?}",
                    first_difference(&reference, &engine_run)
                );
                picked_tiled += 1;
            } else {
                // A matrix-unit step (another summation order by design): non-finite outputs must
                // match the reference exactly (NaN for NaN, the same infinity), finite ones are held
                // to a random-walk dot-product bound, 8 * 2^-23 * (sqrt(K) * max|x| * max|w| + max|bias|)
                // over the finite inputs (K = the terms of one dot product), well under the linear
                // K bound a half-operand regression would still slip below.
                // The form the engine picked, then a cell's sum whole and split, whichever it picked.
                let mut forms = vec![chosen];
                for split in [false, true] {
                    forms.extend(
                        engine
                            .conv_matrix_step(words, Some(split))
                            .expect("a matrix step"),
                    );
                }
                for form in &forms {
                    let engine_run = run(form.pipeline, form.words, form.threads);
                    let terms = (cg * kh * kw) as f32;
                    let finite_max = |values: &[f32]| {
                        values
                            .iter()
                            .filter(|v| v.is_finite())
                            .fold(0.0_f32, |a, v| a.max(v.abs()))
                    };
                    let max_b = if bias { 4.0 } else { 0.0 };
                    let bound = 8.0
                        * (-23.0_f32).exp2()
                        * (terms.sqrt() * finite_max(&x) * finite_max(&filter) + max_b);
                    for (at, (r, e)) in reference.iter().zip(&engine_run).enumerate() {
                        let (rf, ef) = (f32::from_bits(*r), f32::from_bits(*e));
                        if !rf.is_finite() || !ef.is_finite() {
                            assert!(
                                same_value(*r, *e),
                                "shape #{index} {shape:?} bias {bias}: matrix step {} at {at}: {ef} vs reference {rf} (non-finite must match)",
                                form.pipeline.function()
                            );
                            continue;
                        }
                        let error = (rf - ef).abs();
                        assert!(
                            error <= bound,
                            "shape #{index} {shape:?} bias {bias}: matrix step {} at {at}: {ef} vs reference {rf}, bound {bound}",
                            form.pipeline.function()
                        );
                        if bound > 0.0 {
                            worst_ratio = worst_ratio.max(error / bound);
                        }
                    }
                }
                picked_matrix += 1;
            }
            runs += 1;
            elements += out_len;
        }
    }
    eprintln!(
        "graph conv: {} shapes ({} recorded, {} edge, {} named for the matrix units, {} for them at stride 2, {} beside them kept on tiles, {} named for the row product), {runs} runs with and without bias and with infinities and a NaN, {tile_runs} tile launches (every tile each shape admits) compared with the reference, {elements} outputs per kernel, engine picked tiled or the row product {picked_tiled} (the row product {picked_rows}, each equal to the register tiles byte for byte), matrix-unit {picked_matrix} (worst finite error {worst_ratio:.3} of its bound); the tiled kernels equal the reference to_bits (NaN by NaN-ness)",
        shapes.len(),
        RECORDED.len(),
        EDGES.len(),
        MATRIX_UNIT.len(),
        STRIDED_MATRIX_UNIT.len(),
        KEPT_ON_TILES.len(),
        ROW_PRODUCT.len()
    );
}

/// One convolution step on the device: `weights` in the weights' space (the filter first, `w_len`
/// floats), `x` in the inputs', the result's bits.
fn conv_bits(
    device: &MetalDevice,
    engine: &GraphEngine,
    step: &crate::graph_engine::Step<'_>,
    weights: &[u8],
    x: &[f32],
    out_len: usize,
) -> Vec<u32> {
    let [m, cg, kh, kw] = [13, 14, 15, 16].map(|slot| step.words[slot] as usize);
    let taps = if engine.reads_tap_weights(step.pipeline) && kh * kw > 1 {
        tap_weights(&weights[..m * cg * kh * kw * 4], m, cg, kh * kw)
    } else {
        vec![0_u8; 16]
    };
    let mut set = vec![
        device.allocate(16).expect("arena"),
        device.allocate(out_len * 4).expect("outputs"),
        device.allocate(weights.len()).expect("weights"),
        device.allocate(x.len() * 4).expect("inputs"),
        device.allocate(16).expect("geometry"),
        device.allocate(taps.len()).expect("tap weights"),
    ];
    set[2].as_bytes_mut().copy_from_slice(weights);
    set[3].as_bytes_mut().copy_from_slice(&bytes_of(x));
    set[5].as_bytes_mut().copy_from_slice(&taps);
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

/// **A row of a matrix-unit convolution is the same bits alone and inside a batch**: the kernel a
/// convolution takes and the order of an element's sum are functions of the convolution's shape,
/// and a batch is more cells of the same sums. Every shape named for `g_conv_mu` and for
/// `g_conv_mu_s2`, with a bias, run as a batch of three rows and each row alone, a cell's sum whole
/// and split over its threadgroup (`conv_cells_are_split` picks one of the two by the shape).
#[test]
#[ignore = "opens the Metal device"]
fn a_matrix_unit_convolution_answers_a_row_the_same_bits_alone_and_in_a_batch() {
    let _turn = DEVICE.lock().unwrap_or_else(PoisonError::into_inner);
    let Ok(device) = MetalDevice::open_default() else {
        eprintln!("SKIPPED: no Metal device");
        return;
    };
    let engine = GraphEngine::new(&device, 0).expect("the graph kernels");
    const ROWS: usize = 3;
    let named = MATRIX_UNIT.iter().map(|shape| (shape, "g_conv_mu")).chain(
        STRIDED_MATRIX_UNIT
            .iter()
            .map(|shape| (shape, "g_conv_mu_s2")),
    );
    for (index, (shape, kernel)) in named.enumerate() {
        let mut words = [0_u32; WORDS];
        words[9..26].copy_from_slice(&shape[1..18]);
        let [c, h, wd, m, cg, kh, kw, ho, wo] =
            [10, 11, 12, 13, 14, 15, 16, 17, 18].map(|slot| words[slot] as usize);
        let (row_in, row_out, w_len) = (c * h * wd, m * ho * wo, m * cg * kh * kw);
        let x = fill(index as u32 + 11, ROWS * row_in);
        let mut weights = bytes_of(&fill(index as u32 + 12, w_len));
        let bias_at = weights.len();
        weights.extend(bytes_of(&fill(index as u32 + 13, m)));
        words[0] = 1;
        words[2] = 3;
        words[4] = 2;
        words[6] = 2;
        words[7] = bias_at as u32;
        words[8] = 1;
        let words_of = |rows: usize| {
            let mut words = words;
            words[9] = rows as u32;
            words[26] = (rows * row_out) as u32;
            words
        };
        let (together, alone) = (
            engine.conv_step(words_of(ROWS)).expect("a step"),
            engine.conv_step(words_of(1)).expect("a step"),
        );
        assert!(
            together.pipeline.function() == alone.pipeline.function()
                && alone.pipeline.function().starts_with(kernel),
            "shape #{index} {shape:?}: the kernel follows the batch ({} alone, {} together)",
            alone.pipeline.function(),
            together.pipeline.function()
        );
        // The form the engine picks and the other one: a cell's sum whole and split.
        for split in [false, true] {
            let form = |rows: usize| {
                engine
                    .conv_matrix_step(words_of(rows), Some(split))
                    .expect("a step")
                    .expect("a matrix-unit shape")
            };
            let (together, alone) = (form(ROWS), form(1));
            let batch = conv_bits(&device, &engine, &together, &weights, &x, ROWS * row_out);
            for row in 0..ROWS {
                let solo = conv_bits(
                    &device,
                    &engine,
                    &alone,
                    &weights,
                    &x[row * row_in..(row + 1) * row_in],
                    row_out,
                );
                assert!(
                    solo == batch[row * row_out..(row + 1) * row_out],
                    "shape #{index} {shape:?} on {}: row {row} differs alone and in a batch of {ROWS} at {:?}",
                    alone.pipeline.function(),
                    first_difference(&solo, &batch[row * row_out..(row + 1) * row_out])
                );
            }
        }
    }
}

/// The filter with the taps outermost holds the filter's own values, a tap's channels padded with
/// zeros to a block of eight, and names for each output channel the taps where a value is not finite.
#[test]
fn tap_weights_are_the_filters_values_with_the_taps_outermost() {
    for (m, c, taps) in [(3_usize, 8_usize, 9_usize), (3, 20, 9), (3, 9, 9)] {
        let held = c.next_multiple_of(8);
        let mut filter: Vec<f32> = (0..m * c * taps).map(|i| i as f32).collect();
        filter[(c + 2) * taps + 4] = f32::INFINITY;
        filter[((2 * c) + 5) * taps + 8] = f32::NAN;
        let out = tap_weights(&bytes_of(&filter), m, c, taps);
        let word = |at: usize| {
            u32::from_le_bytes([
                out[at * 4],
                out[at * 4 + 1],
                out[at * 4 + 2],
                out[at * 4 + 3],
            ])
        };
        for co in 0..m {
            for tap in 0..taps {
                for channel in 0..held {
                    // a tap's channels in whole blocks of eight, zeros after the last one
                    let want = if channel < c {
                        filter[(co * c + channel) * taps + tap].to_bits()
                    } else {
                        0
                    };
                    assert_eq!(
                        word((co * taps + tap) * held + channel),
                        want,
                        "c={c}: {co} {channel} {tap}"
                    );
                }
            }
        }
        let flags = m * held * taps;
        assert_eq!(
            [word(flags), word(flags + 1), word(flags + 2)],
            // the infinity at tap 4 of channel 1 in the low half; the NaN at tap 8 of channel 2 in both halves
            [0, 1 << 4, (1 << 8) | (1 << (16 + 8))],
            "c={c}"
        );
        assert_eq!(out.len(), (flags + m) * 4);
        assert_eq!(out.len(), crate::graph_host::tap_weight_bytes(m, c, taps));
    }
}

/// A timed convolution: its name, `c`, `h`, `w`, `m`, the kernel's side, the padding, the stride.
type RateCase = (&'static str, u32, u32, u32, u32, u32, u32, u32);

/// **A timing, not a check**: the device's rate on the convolutions the detectors spend their time
/// in, on the register tiles (the reference's order of the sum) and, for the same count of
/// products written as a pointwise product, on the matrix units (another order); a convolution at
/// stride 2 on the strided matrix-unit kernel and on the tiles it left. Each kernel runs
/// repeated in one command buffer long enough for the device to hold its clock; the best of five.
#[test]
#[ignore = "a timing, not a check: run alone with --nocapture"]
fn convolution_rates_of_the_register_tiles_and_the_matrix_units() {
    let _turn = DEVICE.lock().unwrap_or_else(PoisonError::into_inner);
    let Ok(device) = MetalDevice::open_default() else {
        eprintln!("SKIPPED: no Metal device");
        return;
    };
    let engine = GraphEngine::new(&device, 0).expect("the graph kernels");
    // (name, c, h, w, m, k, pad, stride): one group. A stride-2 case is timed on the kernel the
    // engine picks and on the register tiles it left.
    let cases: [RateCase; 30] = [
        ("3x3 96>96 at 13x13 (78)", 96, 13, 13, 96, 3, 1, 1),
        ("3x3 192>192 at 13x13 (156)", 192, 13, 13, 192, 3, 1, 1),
        ("3x3 96>96 at 26x26 (312)", 96, 26, 26, 96, 3, 1, 1),
        ("3x3 128>128 at 20x20 (320)", 128, 20, 20, 128, 3, 1, 1),
        ("3x3 64>64 at 40x40 (480)", 64, 40, 40, 64, 3, 1, 1),
        ("3x3 48>48 at 52x52 (624)", 48, 52, 52, 48, 3, 1, 1),
        ("3x3 96>96 at 52x52 (1248)", 96, 52, 52, 96, 3, 1, 1),
        ("3x3 256>256 at 20x20 (640)", 256, 20, 20, 256, 3, 1, 1),
        ("3x3 16>16 at 80x80 (400)", 16, 80, 80, 16, 3, 1, 1),
        ("1x1 384>192 at 13x13 (132)", 384, 13, 13, 192, 1, 0, 1),
        ("1x1 192>96 at 26x26 (258)", 192, 26, 26, 96, 1, 0, 1),
        ("1x1 96>96 at 26x26 (258)", 96, 26, 26, 96, 1, 0, 1),
        ("1x1 384>384 at 13x13 (264)", 384, 13, 13, 384, 1, 0, 1),
        ("1x1 96>48 at 52x52 (507)", 96, 52, 52, 48, 1, 0, 1),
        ("3x3 96>96 at 26x26", 96, 26, 26, 96, 3, 1, 1),
        ("the same products pointwise", 864, 26, 32, 96, 1, 0, 1),
        ("3x3 64>64 at 80x80", 64, 80, 80, 64, 3, 1, 1),
        ("the same products pointwise", 576, 80, 80, 64, 1, 0, 1),
        ("3x3 64>64 at 20x20", 64, 20, 20, 64, 3, 1, 1),
        ("the same products pointwise", 576, 20, 20, 64, 1, 0, 1),
        ("3x3 192>192 at 13x13", 192, 13, 13, 192, 3, 1, 1),
        ("the same products pointwise", 1728, 13, 16, 192, 1, 0, 1),
        ("1x1 384>192 at 13x13", 384, 13, 13, 192, 1, 0, 1),
        ("the same products pointwise", 384, 13, 16, 192, 1, 0, 1),
        ("3x3 s2 24>48 at 208x208", 24, 208, 208, 48, 3, 1, 2),
        ("3x3 s2 48>96 at 104x104", 48, 104, 104, 96, 3, 1, 2),
        ("3x3 s2 96>96 at 52x52", 96, 52, 52, 96, 3, 1, 2),
        ("3x3 s2 96>192 at 52x52", 96, 52, 52, 192, 3, 1, 2),
        ("3x3 s2 192>192 at 26x26", 192, 26, 26, 192, 3, 1, 2),
        ("3x3 s2 192>384 at 26x26", 192, 26, 26, 384, 3, 1, 2),
    ];
    for (name, c, h, w, m, k, pad, stride) in cases {
        let mut words = [0_u32; WORDS];
        let (ho, wo) = (
            (h + 2 * pad - k) / stride + 1,
            (w + 2 * pad - k) / stride + 1,
        );
        words[9..26].copy_from_slice(&[
            1, c, h, w, m, c, k, k, ho, wo, stride, stride, pad, pad, 1, 1, m,
        ]);
        let (x_len, w_len, out_len) = (
            (c * h * w) as usize,
            (m * c * k * k) as usize,
            (m * ho * wo) as usize,
        );
        words[0] = 1;
        words[2] = 3;
        words[4] = 2;
        words[26] = out_len as u32;
        let picked = engine.conv_step(words).expect("a step");
        let mut steps = vec![picked];
        if stride > 1 {
            steps.push(engine.conv_tiled_step(words).expect("a tiled step"));
        }
        for split in [false, true] {
            if let Some(step) = engine.conv_matrix_step(words, Some(split)).expect("a step") {
                steps.push(step);
            }
        }
        let mut set = vec![
            device.allocate(16).expect("arena"),
            device.allocate(out_len * 4 + 64).expect("outputs"),
            device.allocate(w_len * 4).expect("weights"),
            device.allocate(x_len * 4).expect("inputs"),
            device.allocate(16).expect("geometry"),
        ];
        set[2]
            .as_bytes_mut()
            .copy_from_slice(&bytes_of(&fill(2, w_len)));
        // the tap weights' place: a timing reads any values there
        set.push(device.allocate(w_len * 4).expect("tap weights"));
        set[5]
            .as_bytes_mut()
            .copy_from_slice(&bytes_of(&fill(2, w_len)));
        set[3]
            .as_bytes_mut()
            .copy_from_slice(&bytes_of(&fill(1, x_len)));
        for step in &steps {
            let (mut repeats, mut best) = (1_usize, f64::INFINITY);
            for round in 0..6 {
                let mut batch = device.batch(&mut set).expect("batch");
                for _ in 0..repeats {
                    let block = step_block(&step.words);
                    let groups = step.threads.div_ceil(GROUP_THREADS).max(1);
                    let pipeline = step.pipeline;
                    batch
                        .encode(move |set| step_dispatch(set, pipeline, block, groups))
                        .expect("encode");
                }
                let seconds = batch.finish().expect("ran").gpu_seconds / repeats as f64;
                if round == 0 {
                    repeats = ((0.03 / seconds.max(1e-7)) as usize).clamp(1, 512);
                } else {
                    best = best.min(seconds);
                }
            }
            let flops = 2.0 * f64::from(m) * f64::from(c) * f64::from(k * k) * f64::from(ho * wo);
            eprintln!(
                "{name:<30} {:<20} {:>8.1} us {:>7.2} TFLOP/s",
                step.pipeline.function(),
                best * 1e6,
                flops / best / 1e12
            );
        }
    }
}
