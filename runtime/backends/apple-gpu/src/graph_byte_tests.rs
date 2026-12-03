// =============================================================================
// File: graph_byte_tests.rs
// Description: The byte input of the Metal graph engine bit for bit (ADR-0045 amendment of 2026-11-30): `g_byte_table` (an image's bytes through the host's table of 256 values a channel) against the host's lookup, Cast from a byte against the byte's value, and through the plugin words a graph fed bytes against the same graph fed the host's normalised tensor.
// Example: cargo test --release -p tenta-backend-apple-gpu --features apple-gpu graph_byte -- --include-ignored --nocapture --test-threads=1
// =============================================================================

use crate::device::MetalDevice;
use crate::device_tests::DEVICE;
use crate::graph_chain_tests::{engine_or_skip, run, run_with_geometry};
use crate::graph_device_tests::with_session;
use crate::graph_engine::{BYTE_RUN, SOURCE, WORDS};
use crate::graph_ops_tests::{
    floats_init, int_attribute, ints_attribute, model, node, typed_info, value_info, weights,
};
use std::sync::PoisonError;
use tenta_serving::graph::HostTensor;

/// **Mutation.** `BYTE_RUN` 4 here and 8 in the kernel: a thread's elements overlap its neighbour's,
/// which this does not see, and 8 here with 4 there leaves half unwritten, which the device case sees;
/// this holds the two to one figure either way.
#[test]
fn the_byte_kernel_runs_the_elements_a_thread_the_host_counts() {
    let define = format!("#define BYTE_RUN {BYTE_RUN}u\n");
    assert!(
        SOURCE.contains(&define),
        "graph.metal does not hold `{}`",
        define.trim_end()
    );
}

/// Every byte value in every channel, a plane that is no multiple of the elements a thread runs (a
/// thread crosses a channel, a batch element and the result's end), a table of arbitrary bits (a NaN's
/// payload, an infinity and a negative zero among them: the kernel moves a value, it computes none).
///
/// **Mutations.** The channel left at the thread's first element's; the channel not wrapped at a batch
/// element; the table indexed by the byte alone: each differs from the host's lookup.
#[test]
#[ignore = "opens the Metal device"]
fn a_byte_input_is_the_hosts_table_value_for_every_byte_of_every_channel() {
    let _turn = DEVICE.lock().unwrap_or_else(PoisonError::into_inner);
    let Ok(device) = MetalDevice::open_default() else {
        eprintln!("SKIPPED: no Metal device");
        return;
    };
    let Some(engine) = engine_or_skip(&device) else {
        return;
    };
    for (batch, channels, plane) in [
        (2_usize, 3_usize, 391_usize),
        (1, 3, 1),
        (3, 3, 1),
        (2, 3, 3),
        (3, 1, 5),
        (1, 4, 64),
    ] {
        let total = batch * channels * plane;
        // something else before the bytes, the table (geometry words) and the result, a different
        // length before each: every offset is honoured and none stands in for another
        let (lead, table_lead, out_lead) = (16_usize, 7_usize, 4_usize);
        let mut state = 0x9e37_79b9_u32;
        let mut next = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            state
        };
        let mut table: Vec<u32> = (0..channels * 256).map(|_| next()).collect();
        table[0] = 0x7fc0_0123;
        table[255] = 0x7f80_0000;
        let third = 256 % table.len();
        table[third] = 0x8000_0000;
        // the first 256 bytes of each channel of the first element walk every value where the plane holds them
        let bytes: Vec<u8> = (0..total)
            .map(|at| {
                let inner = at % plane;
                if inner < 256 && at < channels * plane {
                    inner as u8
                } else {
                    (next() >> 24) as u8
                }
            })
            .collect();
        let mut geometry = vec![0x5a5a_5a5a_u32; table_lead];
        geometry.extend_from_slice(&table);
        let mut inputs = vec![0xc3_u8; lead];
        inputs.extend_from_slice(&bytes);
        let step = engine.byte_table_step(
            [1, (out_lead * 4) as u32],
            [3, lead as u32],
            table_lead as u32,
            [channels as u32, plane as u32, total as u32],
        );
        let got = run_with_geometry(
            &device,
            step.pipeline,
            step.words,
            step.threads,
            [&[], &inputs],
            &geometry,
            out_lead + total,
        );
        assert!(
            got[..out_lead].iter().all(|bits| *bits == 0xa5a5_a5a5),
            "[{batch}, {channels}, {plane}]: the kernel wrote before its destination"
        );
        let got = &got[out_lead..];
        let want: Vec<u32> = bytes
            .iter()
            .enumerate()
            .map(|(at, byte)| table[(at / plane) % channels * 256 + usize::from(*byte)])
            .collect();
        let first = want.iter().zip(got).position(|(w, g)| w != g);
        assert!(
            first.is_none(),
            "[{batch}, {channels}, {plane}]: element {first:?} is not the table's value"
        );
    }
    eprintln!(
        "graph byte table: six shapes (2 x 3 x 391 with every byte value in every channel), each element the host's table value to_bits"
    );
}

/// **Mutation.** The cast answering 1.0 for any byte that is not zero (what it did while a device's
/// bytes were bools alone): 2 and 255 differ.
#[test]
#[ignore = "opens the Metal device"]
fn a_cast_from_a_byte_is_the_bytes_value() {
    let _turn = DEVICE.lock().unwrap_or_else(PoisonError::into_inner);
    let Ok(device) = MetalDevice::open_default() else {
        eprintln!("SKIPPED: no Metal device");
        return;
    };
    let Some(engine) = engine_or_skip(&device) else {
        return;
    };
    let bytes: Vec<u8> = (0..=255_u8).chain([0, 1, 2, 255, 128]).collect();
    let mut words = [0_u32; WORDS];
    words[0] = 1;
    words[2] = 3;
    words[4] = bytes.len() as u32;
    words[5] = 1;
    let got = run(
        &device,
        engine.cast_pipeline(),
        words,
        bytes.len(),
        &[],
        &bytes,
        bytes.len(),
    );
    let want: Vec<u32> = bytes
        .iter()
        .map(|byte| f32::from(*byte).to_bits())
        .collect();
    assert_eq!(want, got, "a cast from a byte is the byte's value as f32");
}

/// **A graph fed an image's bytes answers the bits it answers fed the host's normalised tensor**, through
/// the plugin words: one model twice, with a float port and with a port of bytes behind which `Cast`,
/// `Div`, `Sub` and `Div` stand (a divisor, a mean and a standard deviation a channel), then a 3x3
/// convolution, a Relu and the sum with a second, float port (it lies past the bytes in the request,
/// the image being 5,883 bytes). The float graph is fed `((b / 255) - mean[c]) / std[c]` computed by the
/// host in `f32`; the byte graph is fed `b`. The planner folds the four nodes into a table the load
/// computes at its seal and the device looks every byte up: four images (every byte value in every
/// channel of the first), a plane that is no multiple of a thread's elements or of a threadgroup, each
/// request alone and calls of two to four at once on the seats, and a request alone after them.
///
/// **Mutations.** The table of channel 0 for every channel; the lookup's values placed at the outputs'
/// offset (over the answer); the nodes reading the staged bytes as floats (the port's home left in the
/// inputs); the table built with the mean and the standard deviation swapped: an output differs.
#[test]
#[ignore = "runs a graph with a port of bytes on the Metal device through the plugin words"]
fn a_port_of_bytes_answers_the_float_ports_bits_on_the_device() {
    const SEATS: u32 = 4;
    const DTYPE_BYTE: u32 = 100;
    let (height, width, out_channels) = (37_u64, 53_u64, 8_u64);
    let plane = (height * width) as usize;
    let (mean, std) = ([0.485_f32, 0.456, 0.406], [0.229_f32, 0.224, 0.225]);
    let body = [
        node(
            "Conv",
            &["x", "w", "b"],
            &["h"],
            &[
                ints_attribute("kernel_shape", &[3, 3]),
                ints_attribute("pads", &[1, 1, 1, 1]),
            ],
        ),
        node("Relu", &["h"], &["r"], &[]),
        node("Add", &["r", "shift"], &["y"], &[]),
    ];
    let filters = [
        floats_init(
            "w",
            &[out_channels, 3, 3, 3],
            &weights(1, (out_channels * 27) as usize),
        ),
        floats_init("b", &[out_channels], &weights(2, out_channels as usize)),
    ];
    let shift_info = value_info("shift", &[1, out_channels, height, width]);
    let output = value_info("y", &[1, out_channels, height, width]);
    let float_model = model(
        &body,
        &filters,
        &[value_info("x", &[1, 3, height, width]), shift_info.clone()],
        &output,
        19,
    );
    let mut nodes = vec![
        node("Cast", &["image"], &["c"], &[int_attribute("to", 1)]),
        node("Div", &["c", "divisor"], &["q"], &[]),
        node("Sub", &["q", "mean"], &["s"], &[]),
        node("Div", &["s", "std"], &["x"], &[]),
    ];
    nodes.extend(body.iter().cloned());
    let mut constants = vec![
        floats_init("divisor", &[1], &[255.0]),
        floats_init("mean", &[1, 3, 1, 1], &mean),
        floats_init("std", &[1, 3, 1, 1], &std),
    ];
    constants.extend(filters.iter().cloned());
    let byte_model = model(
        &nodes,
        &constants,
        &[typed_info("image", 2, &[1, 3, height, width]), shift_info],
        &output,
        19,
    );
    let images: Vec<Vec<u8>> = (0..SEATS)
        .map(|k| {
            let mut state = 0x0bad_5eed_u32.wrapping_add(k * 7919);
            (0..3 * plane)
                .map(|at| {
                    state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    if k == 0 && at % plane < 256 {
                        (at % plane) as u8
                    } else {
                        (state >> 24) as u8
                    }
                })
                .collect()
        })
        .collect();
    let normalised: Vec<Vec<u8>> = images
        .iter()
        .map(|image| {
            image
                .iter()
                .enumerate()
                .flat_map(|(at, byte)| {
                    let channel = at / plane;
                    (((f32::from(*byte) / 255.0) - mean[channel]) / std[channel]).to_le_bytes()
                })
                .collect()
        })
        .collect();
    let shifts: Vec<Vec<u8>> = (0..SEATS)
        .map(|k| {
            weights(40 + k, out_channels as usize * plane)
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect()
        })
        .collect();
    let tensor = |dtype: u32, bytes: &[u8], channels: u64| HostTensor {
        dtype,
        bytes: bytes.to_vec(),
        dims: vec![1, channels, height, width],
    };
    with_session(|session, source, _charges| {
        let mut answers: Vec<Vec<Vec<Vec<u8>>>> = Vec::new();
        for (name, document, dtype, firsts) in [
            ("float", &float_model, 66_u32, &normalised),
            ("bytes", &byte_model, DTYPE_BYTE, &images),
        ] {
            let graph = session
                .load_onnx(source, document, Vec::new(), SEATS, SEATS)
                .unwrap_or_else(|refused| panic!("{name}: refused {:?}", refused.cause));
            // the seal planned a request at the load's extents, a port of bytes a byte an element
            assert_ne!(
                crate::executor::graph_words::PREPARED_CHAINS
                    .load(std::sync::atomic::Ordering::Relaxed),
                usize::MAX,
                "{name}: the seal's plan was refused"
            );
            let inputs: Vec<[HostTensor; 2]> = firsts
                .iter()
                .zip(&shifts)
                .map(|(first, shift)| [tensor(dtype, first, 3), tensor(66, shift, out_channels)])
                .collect();
            let views: Vec<_> = inputs
                .iter()
                .map(|pair| [pair[0].view(0), pair[1].view(1)])
                .collect();
            let mut call_of = |from: std::ops::Range<usize>| -> Vec<Vec<Vec<u8>>> {
                let call: Vec<_> = views[from]
                    .iter()
                    .map(|view| (view.as_slice(), None))
                    .collect();
                session
                    .run_many_on(source, &graph, 0, &call)
                    .unwrap_or_else(|refused| panic!("{name}: {refused:?}"))
                    .into_iter()
                    .map(|run| run.outputs.into_iter().map(|o| o.bytes).collect())
                    .collect()
            };
            let alone: Vec<Vec<Vec<u8>>> = (0..SEATS as usize)
                .map(|k| call_of(k..k + 1).remove(0))
                .collect();
            for width in 2..=SEATS as usize {
                let together = call_of(0..width);
                for (k, answer) in together.iter().enumerate() {
                    assert!(
                        *answer == alone[k],
                        "{name}: request {k} of a call of {width} differs from the request alone"
                    );
                }
            }
            assert!(
                call_of(0..1).remove(0) == alone[0],
                "{name}: a request alone after the wide calls differs from itself before them"
            );
            for a in 0..alone.len() {
                for b in a + 1..alone.len() {
                    assert!(
                        alone[a] != alone[b],
                        "{name}: images {a} and {b} answer differently"
                    );
                }
            }
            session
                .release(source, graph)
                .unwrap_or_else(|(_, refusal)| panic!("{name}: release {refusal:?}"));
            answers.push(alone);
        }
        for (k, (float, bytes)) in answers[0].iter().zip(&answers[1]).enumerate() {
            assert_eq!(float.len(), bytes.len(), "image {k}: the ports");
            for (port, (a, b)) in float.iter().zip(bytes).enumerate() {
                let first = a
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .zip(b.as_chunks::<4>().0)
                    .position(|(x, y)| x != y);
                assert!(
                    a.len() == b.len() && first.is_none(),
                    "image {k} port {port}: the byte graph differs from the float graph at element {first:?}"
                );
            }
        }
        eprintln!(
            "graph byte input: {SEATS} images of 3 x {height} x {width} bytes answer the float graph's bits, alone and in calls of two to {SEATS}"
        );
    });
}
