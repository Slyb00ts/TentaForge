// =============================================================================
// File: graph_softmax_tests.rs
// Description: The SIMD-group-a-row `g_softmax` against the thread-a-row `g_softmax_serial` on the Metal device: every output float equal by its bits.
// Example: cargo test --release -p tenta-backend-apple-gpu --features apple-gpu graph_softmax -- --include-ignored --nocapture
// =============================================================================

//! The serial kernel is the reference arithmetic (the maximum with `>`, `precise::exp(x - max)`
//! stored, the sum of the stored values ascending from +0.0, each divided by it). The row kernel must
//! reproduce every output bit, NaN and infinities included. The engine runs either by the row count
//! (`graph_engine::softmax_rows_take_a_thread`): these are the permanent tests that choice rests on,
//! and their shapes lie on both sides of its limit.

use crate::device::{MetalBinding, MetalDevice, MetalDispatch};
use crate::device_tests::DEVICE;
use crate::graph_engine::SOURCE;
use std::sync::PoisonError;

const GROUP_THREADS: usize = 256;

/// xorshift64*: deterministic data with no dependency.
pub(crate) struct Numbers(pub(crate) u64);

impl Numbers {
    pub(crate) fn unit(&mut self) -> f32 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        let word = self.0.wrapping_mul(0x2545_f491_4f6c_dd1d);
        ((word >> 40) as f32 / (1_u32 << 24) as f32) * 2.0 - 1.0
    }
}

pub(crate) fn run(
    device: &MetalDevice,
    function: &str,
    threads_per_row: usize,
    rows: usize,
    extent: usize,
    input: &[f32],
) -> Vec<f32> {
    let library = device.compile(SOURCE).expect("the graph source compiles");
    let pipeline = device
        .pipeline(&library, function)
        .expect("the pipeline builds");
    let bytes: Vec<u8> = input.iter().flat_map(|x| x.to_le_bytes()).collect();
    let mut inputs = device.allocate(bytes.len().max(16)).expect("inputs");
    inputs.as_bytes_mut()[..bytes.len()].copy_from_slice(&bytes);
    // Guard bytes follow the outputs: a kernel that writes past its rows is caught below.
    let guard = 64;
    let mut outputs = device.allocate(bytes.len() + guard).expect("outputs");
    outputs.as_bytes_mut().fill(0xa5);
    let mut arena = device.allocate(16).expect("arena");
    let weights = device.allocate(16).expect("weights");
    let geometry = device.allocate(16).expect("geometry");
    let mut words = [0_u32; 64];
    words[0] = 1; // the destination is the outputs
    words[2] = 3; // the source is the inputs
    words[4] = rows as u32;
    words[5] = extent as u32;
    let block: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let groups = (rows * threads_per_row).div_ceil(GROUP_THREADS).max(1);
    device
        .run(&[MetalDispatch::checked(
            &pipeline,
            vec![
                MetalBinding::Write(&mut arena),
                MetalBinding::Write(&mut outputs),
                MetalBinding::Read(&weights),
                MetalBinding::Read(&inputs),
                MetalBinding::Read(&geometry),
                MetalBinding::Inline(block),
            ],
            [groups, 1, 1],
            [GROUP_THREADS, 1, 1],
        )])
        .expect("the dispatch runs");
    assert!(
        outputs.as_bytes()[bytes.len()..bytes.len() + guard]
            .iter()
            .all(|byte| *byte == 0xa5),
        "{function}: wrote past its {rows} rows of {extent}"
    );
    outputs.as_bytes()[..bytes.len()]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect()
}

fn rows_of(rows: usize, extent: usize, seed: u64, scale: f32, shift: f32) -> Vec<f32> {
    let mut numbers = Numbers(seed);
    (0..rows * extent)
        .map(|_| numbers.unit() * scale + shift)
        .collect()
}

/// Both kernels over `input`; every output bit must agree. Answers the count of non-finite outputs.
fn same(device: &MetalDevice, label: &str, rows: usize, extent: usize, input: &[f32]) -> usize {
    let serial = run(device, "g_softmax_serial", 1, rows, extent, input);
    let lanes = run(device, "g_softmax", 32, rows, extent, input);
    assert_eq!(serial.len(), lanes.len());
    for (at, (a, b)) in serial.iter().zip(&lanes).enumerate() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "{label} ({rows} x {extent}): element {at} is {b} ({:#010x}), the serial kernel gives {a} ({:#010x})",
            b.to_bits(),
            a.to_bits()
        );
    }
    serial.iter().filter(|x| !x.is_finite()).count()
}

#[test]
#[ignore = "opens the Metal device"]
fn the_row_softmax_equals_the_serial_kernel_bit_for_bit() {
    let _turn = DEVICE.lock().unwrap_or_else(PoisonError::into_inner);
    let Ok(device) = MetalDevice::open_default() else {
        eprintln!("SKIPPED: no supported Metal device");
        return;
    };
    const LIMIT: usize = crate::graph_engine::SOFTMAX_THREAD_ROWS as usize;
    let shapes: [(usize, usize); 18] = [
        (LIMIT - 1, 8),
        (LIMIT, 8),
        (LIMIT + 257, 33),
        (33_600, 16),
        (1, 1),
        (1, 2),
        (3, 31),
        (3, 32),
        (4, 33),
        (5, 63),
        (7, 64),
        (9, 100),
        (2, 1000),
        (11, 4097),
        (3, 6625),
        (160, 18385),
        (33, 257),
        (6, 70001),
    ];
    let mut checked = 0;
    for (index, &(rows, extent)) in shapes.iter().enumerate() {
        let seed = 0x9E37_79B9_7F4A_7C15 ^ (index as u64 + 1);
        for (label, scale, shift) in [
            ("small", 4.0, 0.0),
            ("negative", 30.0, -50.0),
            ("large", 20_000.0, 1_000.0),
            ("high", 5.0, 80.0),
        ] {
            let input = rows_of(rows, extent, seed, scale, shift);
            same(&device, label, rows, extent, &input);
            checked += input.len();
        }
    }
    eprintln!("the row softmax equals the serial kernel on {checked} elements");
}

#[test]
#[ignore = "opens the Metal device"]
fn the_row_softmax_keeps_the_serial_kernels_infinities_and_nans() {
    let _turn = DEVICE.lock().unwrap_or_else(PoisonError::into_inner);
    let Ok(device) = MetalDevice::open_default() else {
        eprintln!("SKIPPED: no supported Metal device");
        return;
    };
    for extent in [1_usize, 5, 32, 45, 300] {
        let rows = 8;
        let mut input = rows_of(rows, extent, 77 + extent as u64, 6.0, 0.0);
        let at = |row: usize, i: usize| row * extent + i.min(extent - 1);
        input[at(0, 0)] = f32::NEG_INFINITY;
        input[at(1, 0)] = f32::NAN;
        input[at(2, extent / 2)] = f32::NAN;
        input[at(3, extent - 1)] = f32::INFINITY;
        for i in 0..extent {
            input[at(4, i)] = f32::NEG_INFINITY;
        }
        for i in (0..extent).step_by(2) {
            input[at(5, i)] = f32::NEG_INFINITY;
        }
        input[at(6, 0)] = -0.0;
        for i in 1..extent {
            input[at(6, i)] = if i % 2 == 0 { 0.0 } else { -0.0 };
        }
        for i in 0..extent {
            input[at(7, i)] = f32::INFINITY;
        }
        let bad = same(&device, "non-finite", rows, extent, &input);
        assert!(bad > 0, "the cases do produce non-finite outputs");
    }
}
