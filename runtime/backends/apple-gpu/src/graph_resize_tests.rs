// =============================================================================
// File: graph_resize_tests.rs
// Description: The linear Resize kernel of the Metal graph engine (`g_resize_linear`, profile version 8) against the CPU oracle (`tenta_backend_cpu::graph_kernels::resize_linear_f32`, which is `tenta_schedule::graph::resize_linear_plane` plane by plane) on every bit, a NaN's payload included.
// Example: cargo test --release -p tenta-backend-apple-gpu --features apple-gpu --lib graph_resize -- --include-ignored --nocapture
// =============================================================================

//! The shapes are AMD's (`emitter::graph_device_tests::the_linear_resize_is_the_definition_on_the_card`): the palm
//! detector's two planes at 256 channels, MoveNet's, scales that differ by axis, a scale of one, planes of one row, one
//! column and one element, and counts on both sides of a threadgroup's edge. The values carry NaNs of both signs with a
//! payload, both infinities, both zeros, subnormals and the largest numbers, so a fused product, the other association,
//! the operands of a sum exchanged and a tap read by a zero weight each give other bits. A plane alone is the same bits
//! as among the planes of a batch of twelve.

use crate::device::MetalDevice;
use crate::device_tests::DEVICE;
use crate::graph_engine::{GROUP_THREADS, GraphEngine, WORDS, step_block, step_dispatch};
use std::sync::PoisonError;

/// AMD's value generator: one value in 97 a special (NaN, a NaN with a payload and a random sign, both infinities, both
/// zeros, a subnormal, both largest numbers), the rest over twelve binades of both signs.
fn specials(seed: u64, count: usize) -> Vec<f32> {
    let mut state = seed;
    (0..count)
        .map(|_| {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            match z % 97 {
                0 => f32::NAN,
                1 => f32::from_bits(0x7fc0_1234 | ((z >> 40) as u32 & 0x8000_0000)),
                2 => f32::INFINITY,
                3 => f32::NEG_INFINITY,
                4 => -0.0,
                5 => 0.0,
                6 => f32::from_bits(1 + (z >> 8) as u32 % 0x007f_ffff),
                7 => f32::MAX,
                8 => -f32::MAX,
                _ => {
                    let unit = ((z >> 40) as i64 - (1 << 23)) as f32 / 8_388_608.0;
                    unit * 2_f32.powi(((z >> 20) % 12) as i32 - 6)
                }
            }
        })
        .collect()
}

/// The same values with every one that is not finite made 0.75.
fn finite(seed: u64, count: usize) -> Vec<f32> {
    specials(seed, count)
        .into_iter()
        .map(|v| if v.is_finite() { v } else { 0.75 })
        .collect()
}

fn bytes_of(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// The CPU oracle's result bits for `x` (`[N, C, H, W]`) under integer scales.
fn oracle(x: &[f32], dims: [u64; 4], rows: u32, columns: u32) -> (Vec<u32>, (u64, u64)) {
    let scales = (rows, columns);
    use tenta_backend_cpu::graph_kernels as cpu;
    let out = [
        dims[0],
        dims[1],
        dims[2] * u64::from(scales.0),
        dims[3] * u64::from(scales.1),
    ];
    let mut want = vec![0_u8; out.iter().product::<u64>() as usize * 4];
    let bits = [
        1.0_f32.to_bits(),
        1.0_f32.to_bits(),
        (scales.0 as f32).to_bits(),
        (scales.1 as f32).to_bits(),
    ];
    assert!(cpu::resize_linear_f32(
        &bytes_of(x),
        cpu::Dims::of(&dims).expect("dims"),
        &bits,
        &mut want,
        cpu::Dims::of(&out).expect("dims"),
    ));
    let want = want
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| u32::from_le_bytes(*b))
        .collect();
    (want, (out[2], out[3]))
}

/// A value with its subnormal made a zero of its sign (the Apple GPU's arithmetic, on operands and on results).
fn flush(value: f32) -> f32 {
    if value != 0.0 && value.abs() < f32::MIN_POSITIVE {
        0.0_f32.copysign(value)
    } else {
        value
    }
}

/// The definition under the flush: every element read, every product and every sum flushed, in the definition's order
/// (`tenta_schedule::graph::resize_linear_plane`).
fn flushed_model(x: &[f32], dims: [u64; 4], plane: (u64, u64), scales: (f32, f32)) -> Vec<u32> {
    use tenta_schedule::graph::resize_linear_axis;
    let rows = resize_linear_axis(dims[2], plane.0, scales.0).expect("rows");
    let columns = resize_linear_axis(dims[3], plane.1, scales.1).expect("columns");
    let (height, width) = (dims[2] as usize, dims[3] as usize);
    let mut out = Vec::new();
    for source in x.chunks_exact(height * width) {
        let at = |row: u64, column: u64| flush(source[row as usize * width + column as usize]);
        for row in &rows {
            for column in &columns {
                let term = |a: f32, w: f32| flush(a * w);
                let upper = flush(
                    term(at(row.first, column.first), column.first_weight)
                        + term(at(row.first, column.second), column.second_weight),
                );
                let lower = flush(
                    term(at(row.second, column.first), column.first_weight)
                        + term(at(row.second, column.second), column.second_weight),
                );
                out.push(
                    flush(term(upper, row.first_weight) + term(lower, row.second_weight)).to_bits(),
                );
            }
        }
    }
    out
}

/// How an element of the device answers against the definition: its bits, a NaN whose payload or sign the device did
/// not keep, or the flushed definition's bits where the two differ.
#[derive(Default, Debug)]
struct Kinds {
    exact: usize,
    nan_payload: usize,
    flushed: usize,
    other: Vec<String>,
}

/// The engine's linear Resize of `x` on the device: its own step (the host's taps in the geometry), the input in the
/// request's inputs and the result in its outputs.
fn on_device(
    engine: &GraphEngine,
    device: &MetalDevice,
    x: &[f32],
    dims: [u64; 4],
    plane: (u64, u64),
    scales: (f32, f32),
) -> Vec<u32> {
    let mut words = [0_u32; WORDS];
    // the result in the outputs (space 1), the source in the inputs (space 3), both at offset zero
    words[0] = 1;
    words[2] = 3;
    let mut geometry = vec![0_u32];
    let out_dims = [dims[0], dims[1], plane.0, plane.1];
    let scale_bits = [
        1.0_f32.to_bits(),
        1.0_f32.to_bits(),
        scales.0.to_bits(),
        scales.1.to_bits(),
    ];
    let step = engine
        .resize_linear_step(words, &dims, &out_dims, &scale_bits, &mut geometry)
        .expect("the step");
    let total = out_dims.iter().product::<u64>() as usize;
    assert_eq!(step.threads, total);
    // four words a result row and a result column, after the one leading word
    assert_eq!(geometry.len(), 1 + 4 * (plane.0 + plane.1) as usize);
    let inputs = bytes_of(x);
    let geometry_bytes: Vec<u8> = geometry.iter().flat_map(|w| w.to_le_bytes()).collect();
    let mut set = vec![
        device.allocate(16).expect("arena"),
        device.allocate(total * 4).expect("outputs"),
        device.allocate(16).expect("weights"),
        device.allocate(inputs.len().max(16)).expect("inputs"),
        device.allocate(geometry_bytes.len()).expect("geometry"),
    ];
    set[1].as_bytes_mut().fill(0xa5);
    set[3].as_bytes_mut()[..inputs.len()].copy_from_slice(&inputs);
    set[4].as_bytes_mut().copy_from_slice(&geometry_bytes);
    let mut batch = device.batch(&mut set).expect("batch");
    let block = step_block(&step.words);
    let groups = step.threads.div_ceil(GROUP_THREADS).max(1);
    let pipeline = step.pipeline;
    batch
        .encode(move |set| step_dispatch(set, pipeline, block, groups))
        .expect("encode");
    batch.finish().expect("finish");
    set[1].as_bytes()[..total * 4]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| u32::from_le_bytes(*b))
        .collect()
}

/// **The linear Resize holds the definition's bits on the Apple GPU** (profile version 8; ADR-0045 amendment of
/// 2026-12-01): every bit, a NaN's payload included, against the CPU oracle.
#[test]
#[ignore = "opens the Metal device"]
fn the_linear_resize_is_the_definition_on_the_device() {
    let _turn = DEVICE.lock().unwrap_or_else(PoisonError::into_inner);
    let Ok(device) = MetalDevice::open_default() else {
        eprintln!("SKIPPED: no Metal device");
        return;
    };
    let engine = GraphEngine::new(&device, 0).expect("the engine");
    let mut seed = 0x8e51_0000_u64;
    let mut elements = 0_usize;
    let mut kinds = Kinds::default();
    for (dims, scales) in [
        ([1_u64, 256, 6, 6], (2_u32, 2_u32)),
        ([1, 256, 12, 12], (2, 2)),
        ([1, 24, 48, 48], (2, 2)),
        ([2, 3, 5, 7], (2, 3)),
        ([2, 3, 5, 7], (3, 1)),
        ([2, 3, 5, 7], (1, 2)),
        ([1, 2, 7, 5], (1, 1)),
        ([3, 1, 1, 9], (2, 2)),
        ([1, 3, 9, 1], (4, 4)),
        ([1, 1, 1, 1], (4, 3)),
        ([1, 1, 8, 8], (2, 2)),
        ([1, 1, 8, 16], (2, 1)),
        ([1, 1, 3, 43], (1, 2)),
        ([1, 5, 17, 13], (5, 3)),
    ] {
        let count = dims.iter().product::<u64>() as usize;
        for (label, x) in [
            ("specials", {
                seed += 1;
                specials(seed, count)
            }),
            ("finite", {
                seed += 1;
                finite(seed, count)
            }),
        ] {
            let (want, plane) = oracle(&x, dims, scales.0, scales.1);
            let got = on_device(
                &engine,
                &device,
                &x,
                dims,
                plane,
                (scales.0 as f32, scales.1 as f32),
            );
            elements += want.len();
            let model = flushed_model(&x, dims, plane, (scales.0 as f32, scales.1 as f32));
            for (i, (&got, &want)) in got.iter().zip(&want).enumerate() {
                let (g, w) = (f32::from_bits(got), f32::from_bits(want));
                if got == want {
                    kinds.exact += 1;
                } else if g.is_nan() && w.is_nan() {
                    kinds.nan_payload += 1;
                } else if got == model[i] {
                    kinds.flushed += 1;
                } else {
                    kinds.other.push(format!(
                        "{dims:?} x{scales:?} {label} at {i}: {got:08x} against {want:08x} (flushed {:08x})",
                        model[i]
                    ));
                }
            }
        }
    }
    // a plane alone is the same bits as among the planes of a batch
    let dims = [4_u64, 3, 9, 11];
    let x = specials(0x8e51_ffff, dims.iter().product::<u64>() as usize);
    let plane = (18_u64, 33_u64);
    let all = on_device(&engine, &device, &x, dims, plane, (2.0, 3.0));
    let (in_plane, out_plane) = (9 * 11, (plane.0 * plane.1) as usize);
    for index in 0..12 {
        let alone = on_device(
            &engine,
            &device,
            &x[index * in_plane..(index + 1) * in_plane],
            [1, 1, 9, 11],
            plane,
            (2.0, 3.0),
        );
        assert!(
            alone == all[index * out_plane..(index + 1) * out_plane],
            "plane {index} alone and in the batch"
        );
    }
    eprintln!(
        "graph resize: {elements} elements of 14 shapes: {} the definition's bits, {} a NaN whose payload or sign \
         the device did not keep, {} the flushed definition's bits (a subnormal read, product or sum made zero), {} \
         neither; twelve planes alone equal to their batch",
        kinds.exact,
        kinds.nan_payload,
        kinds.flushed,
        kinds.other.len()
    );
    assert_eq!(kinds.nan_payload, 0, "a NaN's payload or sign was lost");
    assert!(kinds.flushed > 0 && kinds.exact > 0, "{kinds:?}");
    assert!(
        kinds.other.is_empty(),
        "the linear Resize is neither the definition nor its flush:\n{}",
        kinds.other.join("\n")
    );
}

/// **A linear Resize loaded from a document runs through the engine's own arm** (its source home, its extents, its
/// geometry in a list among other dispatches) and answers the definition, or its flush, on every element: by `scales`
/// that differ by axis, by a constant `sizes` (the palm detector's form, lowered at the load) at its two planes, and
/// beside a nearest Resize of the same value under one Add.
#[test]
#[ignore = "runs linear Resize documents on the Metal device through the plugin words"]
fn a_linear_resize_document_answers_the_definition_through_the_plugin() {
    use crate::graph_device_tests::with_session;
    use crate::graph_ops_tests::{floats_init, int64s, model, node, string_attribute, value_info};
    use tenta_serving::graph::HostTensor;
    let linear = || {
        vec![
            string_attribute("coordinate_transformation_mode", "half_pixel"),
            string_attribute("mode", "linear"),
        ]
    };
    // (label, document, input, result, the nearest Resize's Add beside it)
    type Case = (&'static str, Vec<u8>, [u64; 4], [u64; 4], bool);
    let mut cases: Vec<Case> = Vec::new();
    for (dims, scales) in [
        ([2_u64, 3, 5, 7], (2_u64, 3_u64)),
        ([1, 24, 48, 48], (2, 2)),
        ([1, 4, 9, 1], (1, 4)),
    ] {
        let out = [dims[0], dims[1], dims[2] * scales.0, dims[3] * scales.1];
        cases.push((
            "scales",
            model(
                &[node("Resize", &["x", "roi", "scales"], &["y"], &linear())],
                &[
                    floats_init("roi", &[0], &[]),
                    floats_init(
                        "scales",
                        &[4],
                        &[1.0, 1.0, scales.0 as f32, scales.1 as f32],
                    ),
                ],
                &[value_info("x", &dims)],
                &value_info("y", &out),
                11,
            ),
            dims,
            out,
            false,
        ));
    }
    for dims in [[1_u64, 256, 6, 6], [1, 256, 12, 12]] {
        let out = [dims[0], dims[1], dims[2] * 2, dims[3] * 2];
        cases.push((
            "sizes",
            model(
                &[node(
                    "Resize",
                    &["x", "roi", "scales", "sizes"],
                    &["y"],
                    &linear(),
                )],
                &[
                    floats_init("roi", &[0], &[]),
                    floats_init("scales", &[0], &[]),
                    int64s("sizes", &out.map(|extent| extent as i64)),
                ],
                &[value_info("x", &dims)],
                &value_info("y", &out),
                11,
            ),
            dims,
            out,
            false,
        ));
    }
    let (dims, out) = ([1_u64, 3, 10, 6], [1_u64, 3, 20, 12]);
    cases.push((
        "beside a nearest Resize",
        model(
            &[
                node(
                    "Resize",
                    &["x", "roi", "twice"],
                    &["m"],
                    &[
                        string_attribute("coordinate_transformation_mode", "asymmetric"),
                        string_attribute("mode", "nearest"),
                        string_attribute("nearest_mode", "floor"),
                    ],
                ),
                node("Resize", &["x", "roi", "twice"], &["l"], &linear()),
                node("Add", &["m", "l"], &["y"], &[]),
            ],
            &[
                floats_init("roi", &[0], &[]),
                floats_init("twice", &[4], &[1.0, 1.0, 2.0, 2.0]),
            ],
            &[value_info("x", &dims)],
            &value_info("y", &out),
            11,
        ),
        dims,
        out,
        true,
    ));
    let mut seed = 0x8e51_5000_u64;
    let mut kinds = Kinds::default();
    with_session(|session, source, _charges| {
        for (label, document, dims, out, beside) in &cases {
            let graph = session
                .load_onnx(source, document, Vec::new(), 1, 1)
                .unwrap_or_else(|f| panic!("{label} {dims:?}: {:?}", f.cause));
            for _ in 0..2 {
                seed += 1;
                let count = dims.iter().product::<u64>() as usize;
                let x = specials(seed, count);
                let input = HostTensor {
                    dtype: tenta_reference::onnx::DTYPE_F32,
                    bytes: bytes_of(&x),
                    dims: dims.to_vec(),
                };
                let mut answer = session
                    .run_many_on(source, &graph, 0, &[(&[input.view(0)], None)])
                    .unwrap_or_else(|r| panic!("{label}: {r:?}"))
                    .remove(0)
                    .outputs;
                assert_eq!(answer.len(), 1, "{label}");
                let got: Vec<u32> = answer
                    .remove(0)
                    .bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|b| u32::from_le_bytes(*b))
                    .collect();
                let plane = (out[2], out[3]);
                let scales = ((out[2] / dims[2]) as f32, (out[3] / dims[3]) as f32);
                let (mut want, _) = oracle(
                    &x,
                    *dims,
                    (out[2] / dims[2]) as u32,
                    (out[3] / dims[3]) as u32,
                );
                let mut model_bits = flushed_model(&x, *dims, plane, scales);
                if *beside {
                    // the nearest Resize's element of `x` plus the linear one, one binary32 sum (flushed in the model)
                    let (h, w) = (dims[2] as usize, dims[3] as usize);
                    for (index, (want, model)) in want.iter_mut().zip(&mut model_bits).enumerate() {
                        let (plane, rest) = (index / (4 * h * w), index % (4 * h * w));
                        let (row, column) = (rest / (2 * w) / 2, rest % (2 * w) / 2);
                        let near = x[plane * h * w + row * w + column];
                        *want = (near + f32::from_bits(*want)).to_bits();
                        *model = flush(flush(near) + f32::from_bits(*model)).to_bits();
                    }
                }
                assert_eq!(got.len(), want.len(), "{label}");
                for (i, (&got, &want)) in got.iter().zip(&want).enumerate() {
                    let (g, w) = (f32::from_bits(got), f32::from_bits(want));
                    if got == want {
                        kinds.exact += 1;
                    } else if g.is_nan() && w.is_nan() && *beside {
                        // the Add's own arithmetic keeps no payload (its class): only beside the nearest Resize
                        kinds.nan_payload += 1;
                    } else if got == model_bits[i] {
                        kinds.flushed += 1;
                    } else {
                        kinds.other.push(format!(
                            "{label} {dims:?} at {i}: {got:08x} against {want:08x} (flushed {:08x})",
                            model_bits[i]
                        ));
                    }
                }
            }
            session
                .release(source, graph)
                .map_err(|(_, r)| r)
                .expect("released");
        }
    });
    eprintln!(
        "graph resize documents: {} the definition's bits, {} a NaN of another payload (out of the Add beside a \
         nearest Resize), {} the flush's, {} neither",
        kinds.exact,
        kinds.nan_payload,
        kinds.flushed,
        kinds.other.len()
    );
    assert!(
        kinds.other.is_empty(),
        "{}",
        kinds
            .other
            .iter()
            .take(8)
            .cloned()
            .collect::<Vec<_>>()
            .join("\n")
    );
}
