// =============================================================================
// File: graph_byte_tests.rs
// Description: The byte kernels of the Metal graph engine bit for bit: `g_byte_table` (an image's bytes through the host's table of 256 values a channel, ADR-0045 amendment of 2026-11-30) against the host's lookup, and Cast from a byte against the byte's value.
// Example: cargo test --release -p tenta-backend-apple-gpu --features apple-gpu graph_byte -- --nocapture --test-threads=1
// =============================================================================

use crate::device::MetalDevice;
use crate::device_tests::DEVICE;
use crate::graph_chain_tests::{engine_or_skip, run};
use crate::graph_engine::{BYTE_RUN, SOURCE, WORDS};
use std::sync::PoisonError;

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
        // something else before the bytes, the table and the result, a different length before each:
        // every offset is honoured and none stands in for another
        let (lead, table_lead, out_lead) = (16_usize, 32_usize, 4_usize);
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
        let mut weights = vec![0x5a_u8; table_lead];
        weights.extend(table.iter().flat_map(|bits| bits.to_le_bytes()));
        let mut inputs = vec![0xc3_u8; lead];
        inputs.extend_from_slice(&bytes);
        let step = engine.byte_table_step(
            [1, (out_lead * 4) as u32],
            [3, lead as u32],
            [2, table_lead as u32],
            [channels as u32, plane as u32, total as u32],
        );
        let got = run(
            &device,
            step.pipeline,
            step.words,
            step.threads,
            &weights,
            &inputs,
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
