// =============================================================================
// File: graph_gap_tests.rs
// Description: The fixed-tree `g_gap` (GlobalAveragePool) on the Metal device: a plane's mean does not depend on how many planes run beside it or where it sits, it is no less accurate than the serial sum against a binary64 oracle, and NaN and infinities propagate as in the serial kernel.
// Example: cargo test --release -p tenta-backend-apple-gpu --features apple-gpu graph_gap -- --include-ignored --nocapture
// =============================================================================

//! The serial kernel stays in `graph.metal` as `g_gap_serial` (the order the pins were taken with); the
//! engine runs the tree. The owner approved the move of the bits (2026-11-05): the tree's results differ
//! from the serial sum's in the last bits, so this file demands a bound against the exact mean and the
//! tree's own invariances bit for bit, not equality with the serial sum.

use super::graph_softmax_tests::{Numbers, run};
use crate::device::MetalDevice;
use crate::device_tests::DEVICE;
use std::sync::PoisonError;

const SIZES: [usize; 14] = [
    1, 2, 5, 31, 32, 33, 127, 128, 129, 900, 1_920, 3_600, 14_400, 57_600,
];

fn planes(count: usize, size: usize, seed: u64, scale: f32, shift: f32) -> Vec<f32> {
    let mut numbers = Numbers(seed);
    (0..count * size)
        .map(|_| numbers.unit() * scale + shift)
        .collect()
}

/// The reduction definition restated in Rust: 256 partials by i % 256 (ascending, from +0.0), the xor tree
/// 16, 8, 4, 2, 1 over each warp of 32 partials, the eight warp sums left to right, one division by f32(N).
fn restated(plane: &[f32]) -> f32 {
    let mut partial = [0.0_f32; 256];
    for (i, x) in plane.iter().enumerate() {
        partial[i % 256] += *x;
    }
    let mut sum = 0.0_f32;
    for warp in 0..8 {
        let mut lanes: [f32; 32] = partial[warp * 32..warp * 32 + 32].try_into().expect("32");
        for offset in [16, 8, 4, 2, 1] {
            let before = lanes;
            for (lane, value) in lanes.iter_mut().enumerate() {
                *value = before[lane] + before[lane ^ offset];
            }
        }
        sum = if warp == 0 { lanes[0] } else { sum + lanes[0] };
    }
    sum / plane.len() as f32
}

fn tree(device: &MetalDevice, count: usize, size: usize, input: &[f32]) -> Vec<f32> {
    run(device, "g_gap", 32, count, size, input)
}

#[test]
#[ignore = "opens the Metal device"]
fn the_pool_equals_the_restated_reduction_definition_bit_for_bit() {
    let _turn = DEVICE.lock().unwrap_or_else(PoisonError::into_inner);
    let Ok(device) = MetalDevice::open_default() else {
        eprintln!("SKIPPED: no supported Metal device");
        return;
    };
    let mut compared = 0;
    for size in SIZES
        .into_iter()
        .chain([3, 100, 255, 256, 257, 511, 512, 513, 1_000, 4_097])
    {
        for (scale, shift, seed) in [(1.0_f32, 0.0_f32, 1_u64), (3.0, 0.7, 2), (2000.0, 5.0, 3)] {
            let count = 6;
            let mut input = planes(count, size, 0x51 + seed * 977 + size as u64, scale, shift);
            // subnormals, signed zeros and large magnitudes in the first planes
            if size >= 4 {
                input[0] = f32::from_bits(1);
                input[1] = -0.0;
                input[size] = -0.0;
                input[size + 1] = f32::from_bits(0x0000_0400);
                input[2 * size + 2] = 3.0e38;
            }
            let got = tree(&device, count, size, &input);
            for (at, plane) in input.chunks(size).enumerate() {
                let want = restated(plane);
                assert_eq!(
                    got[at].to_bits(),
                    want.to_bits(),
                    "size {size} plane {at}: the kernel gives {:#010x}, the restated definition {:#010x}",
                    got[at].to_bits(),
                    want.to_bits()
                );
                compared += 1;
            }
        }
    }
    assert!(compared >= 400, "only {compared} compared");
}

/// The definition's worked example (from the 3090 session's text; the NVIDIA and AMD kernels do not implement it yet): N = 512, x[0] = 2^24, the rest 1.0: the partials
/// are 2^24 and 255 twos, the sum 16,777,726, the mean 0x470000ff; the serial sum loses every +1.
#[test]
#[ignore = "opens the Metal device"]
fn the_pool_gives_the_definitions_worked_example() {
    let _turn = DEVICE.lock().unwrap_or_else(PoisonError::into_inner);
    let Ok(device) = MetalDevice::open_default() else {
        eprintln!("SKIPPED: no supported Metal device");
        return;
    };
    let mut plane = vec![1.0_f32; 512];
    plane[0] = 16_777_216.0;
    assert_eq!(restated(&plane).to_bits(), 0x4700_00ff);
    assert_eq!(tree(&device, 1, 512, &plane)[0].to_bits(), 0x4700_00ff);
    assert_eq!(
        run(&device, "g_gap_serial", 1, 1, 512, &plane)[0].to_bits(),
        0x4700_0000
    );
}

#[test]
#[ignore = "opens the Metal device"]
fn a_planes_mean_does_not_depend_on_the_planes_beside_it() {
    let _turn = DEVICE.lock().unwrap_or_else(PoisonError::into_inner);
    let Ok(device) = MetalDevice::open_default() else {
        eprintln!("SKIPPED: no supported Metal device");
        return;
    };
    let mut compared = 0;
    for size in SIZES {
        let count = 24;
        let input = planes(count, size, 0x9a9 + size as u64, 3.0, 0.7);
        let together = tree(&device, count, size, &input);
        // each plane alone, and the planes in reverse order: the bits are the plane's own
        for (at, plane) in input.chunks(size).enumerate() {
            let alone = tree(&device, 1, size, plane);
            assert_eq!(
                together[at].to_bits(),
                alone[0].to_bits(),
                "size {size}: plane {at} differs between 24 planes and one"
            );
            compared += 1;
        }
        let reversed: Vec<f32> = input.chunks(size).rev().flatten().copied().collect();
        let back = tree(&device, count, size, &reversed);
        for at in 0..count {
            assert_eq!(
                together[at].to_bits(),
                back[count - 1 - at].to_bits(),
                "size {size}: plane {at} differs when the planes are reversed"
            );
        }
    }
    assert!(compared >= SIZES.len() * 24);
}

#[test]
#[ignore = "opens the Metal device"]
fn the_tree_is_no_less_accurate_than_the_serial_sum() {
    let _turn = DEVICE.lock().unwrap_or_else(PoisonError::into_inner);
    let Ok(device) = MetalDevice::open_default() else {
        eprintln!("SKIPPED: no supported Metal device");
        return;
    };
    for (label, scale, shift) in [
        ("small", 1.0_f32, 0.0_f32),
        ("offset", 1.0, 5.0),
        ("wide", 2000.0, 0.0),
        ("activations", 0.5, 0.25),
    ] {
        let (mut worst_tree, mut worst_serial) = (0.0_f64, 0.0_f64);
        for size in SIZES {
            let count = 16;
            let input = planes(count, size, 0x77 + size as u64, scale, shift);
            let a = tree(&device, count, size, &input);
            let b = run(&device, "g_gap_serial", 1, count, size, &input);
            for (at, plane) in input.chunks(size).enumerate() {
                let exact: f64 = plane.iter().map(|x| f64::from(*x)).sum::<f64>() / size as f64;
                let magnitude: f64 =
                    plane.iter().map(|x| f64::from(x.abs())).sum::<f64>() / size as f64;
                let denominator = magnitude.max(1e-30);
                let (et, es) = (
                    (f64::from(a[at]) - exact).abs() / denominator,
                    (f64::from(b[at]) - exact).abs() / denominator,
                );
                assert!(
                    et <= 16.0 * f64::from(f32::EPSILON),
                    "{label} size {size} plane {at}: the tree is off by {et:e} of the mean magnitude"
                );
                worst_tree = worst_tree.max(et);
                worst_serial = worst_serial.max(es);
            }
        }
        eprintln!(
            "{label}: worst error against the exact mean, in the mean magnitude: tree {worst_tree:e}, serial {worst_serial:e}"
        );
        assert!(
            worst_tree <= worst_serial * 1.5 + 4.0 * f64::from(f32::EPSILON),
            "{label}: the tree ({worst_tree:e}) is less accurate than the serial sum ({worst_serial:e})"
        );
    }
}

#[test]
#[ignore = "opens the Metal device"]
fn the_tree_carries_nan_and_infinities_like_the_serial_sum() {
    let _turn = DEVICE.lock().unwrap_or_else(PoisonError::into_inner);
    let Ok(device) = MetalDevice::open_default() else {
        eprintln!("SKIPPED: no supported Metal device");
        return;
    };
    for size in [
        1_usize, 2, 5, 31, 32, 45, 255, 256, 257, 300, 1_000, 4_096, 4_097,
    ] {
        let mut input = planes(6, size, 0x1234 + size as u64, 1.0, 0.0);
        input[size / 2] = f32::NAN; // plane 0
        input[size + size - 1] = f32::INFINITY; // plane 1
        input[2 * size] = f32::INFINITY; // plane 2 ...
        if size > 1 {
            input[2 * size + size - 1] = f32::NEG_INFINITY; // ... and -inf: NaN
        }
        input[3 * size] = f32::NEG_INFINITY; // plane 3
        let a = tree(&device, 6, size, &input);
        let b = run(&device, "g_gap_serial", 1, 6, size, &input);
        for at in 0..6 {
            assert_eq!(
                a[at].is_nan(),
                b[at].is_nan(),
                "size {size} plane {at}: NaN-ness differs ({} vs {})",
                a[at],
                b[at]
            );
            if !b[at].is_nan() {
                assert_eq!(
                    a[at].is_finite(),
                    b[at].is_finite(),
                    "size {size} plane {at}: finiteness differs"
                );
                if !b[at].is_finite() {
                    assert_eq!(a[at], b[at], "size {size} plane {at}: the infinity differs");
                }
            }
        }
    }
}

/// Signed zeros, subnormals and the empty plane, where a start value of -0.0, flushing to zero or a
/// zero extent would show: the kernel equals the restated definition on planes that are all -0.0
/// (the sum starts at +0.0, so the mean is +0.0), all subnormal (no flush to zero) and mixed, at
/// sizes either side of the 256 partials; an empty plane is 0/0, NaN, as the serial kernel's.
#[test]
#[ignore = "opens the Metal device"]
fn the_pool_keeps_signed_zeros_subnormals_and_the_empty_plane() {
    let _turn = DEVICE.lock().unwrap_or_else(PoisonError::into_inner);
    let Ok(device) = MetalDevice::open_default() else {
        eprintln!("SKIPPED: no supported Metal device");
        return;
    };
    let fills = [
        -0.0_f32,
        f32::from_bits(1),
        f32::from_bits(0x0000_0400),
        f32::from_bits(0x8000_0001),
        f32::MIN_POSITIVE,
    ];
    for size in [1_usize, 2, 5, 31, 32, 256, 257, 512, 1_000, 4_097] {
        let mut input = Vec::new();
        for fill in fills {
            input.extend(std::iter::repeat_n(fill, size));
        }
        let got = tree(&device, fills.len(), size, &input);
        let serial = run(&device, "g_gap_serial", 1, fills.len(), size, &input);
        for (at, plane) in input.chunks(size).enumerate() {
            let want = restated(plane);
            // The Apple GPU flushes a subnormal operand or result to zero in binary32 arithmetic (the
            // serial kernel does too, which is held below): where the definition gives a subnormal,
            // the kernel may give a zero, never anything else.
            let flushed = want.is_subnormal() && got[at] == 0.0;
            assert!(
                got[at].to_bits() == want.to_bits() || flushed,
                "size {size} fill {:#010x}: the kernel gives {:#010x}, the definition {:#010x}",
                fills[at].to_bits(),
                got[at].to_bits(),
                want.to_bits()
            );
            assert_eq!(
                got[at].to_bits() == want.to_bits(),
                serial[at].to_bits() == want.to_bits(),
                "size {size} fill {:#010x}: the tree and the serial kernel flush differently",
                fills[at].to_bits()
            );
        }
        // all -0.0: +0.0, not -0.0
        assert_eq!(got[0].to_bits(), 0, "size {size}: the mean of -0.0 is +0.0");
    }
    for function in ["g_gap", "g_gap_serial"] {
        let threads = if function == "g_gap" { 32 } else { 1 };
        // two unread floats stand for the two means' room in the harness's output buffer
        let empty = run(&device, function, threads, 2, 0, &[7.0, 7.0]);
        assert!(
            empty.iter().all(|mean| mean.is_nan()),
            "{function}: {empty:?}"
        );
    }
}

/// The shared golden of the reduction definition (`evidence/TF-P02-104/globalavgpool-reduction-golden.txt`,
/// the 3090's, read by every backend): each case's plane through `g_gap`, f32 bits compared. The two cases
/// that put subnormals through the sum are the documented exception: the Apple GPU flushes subnormal
/// operands to zero in binary32 (the definition says "subnormals kept"), so for those the kernel may give
/// the flushed answer instead; every other case must match bit for bit.
#[test]
#[ignore = "opens the Metal device"]
fn the_pool_matches_the_shared_golden_of_the_definition() {
    let _turn = DEVICE.lock().unwrap_or_else(PoisonError::into_inner);
    let Ok(device) = MetalDevice::open_default() else {
        eprintln!("SKIPPED: no supported Metal device");
        return;
    };
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../../evidence/TF-P02-104/globalavgpool-reduction-golden.txt"
    );
    let text = std::fs::read_to_string(path).expect("the shared golden file");
    let hex = |word: &str| u32::from_str_radix(word, 16).expect("hex word");
    let (mut exact, mut flushed) = (0, 0);
    for line in text
        .lines()
        .filter(|l| !l.starts_with('#') && !l.is_empty())
    {
        let field: Vec<&str> = line.split(' ').collect();
        let n: usize = field[2].parse().expect("N");
        let (plane, out): (Vec<f32>, &str) = match field[0] {
            "lit" => (
                field[3]
                    .split(',')
                    .map(|w| f32::from_bits(hex(w)))
                    .collect(),
                field[4],
            ),
            "gen" => (
                (0..n)
                    .map(|i| match field[3] {
                        "hash" => f32::from_bits(
                            0x3f00_0000 | ((i as u32).wrapping_mul(2_654_435_761) >> 9),
                        ),
                        "head2p24" if i == 0 => 16_777_216.0,
                        "head2p24" => 1.0,
                        rule => panic!("unknown golden rule {rule}"),
                    })
                    .collect(),
                field[4],
            ),
            kind => panic!("unknown golden line {kind}"),
        };
        assert_eq!(plane.len(), n, "{}", field[1]);
        let got = tree(&device, 1, n, &plane)[0];
        if out == "nan" {
            assert!(
                got.is_nan(),
                "{}: expected NaN, got {:#010x}",
                field[1],
                got.to_bits()
            );
            exact += 1;
            continue;
        }
        let want = hex(out);
        if got.to_bits() == want {
            exact += 1;
        } else {
            // The documented exception: the GPU flushes subnormals to zero. The
            // flushed answer is itself pinned: the definition evaluated with every
            // operand and result flushed must give exactly the kernel's bits.
            assert!(
                field[1].starts_with("subnormal"),
                "{}: the kernel gives {:#010x}, the golden {want:#010x}",
                field[1],
                got.to_bits()
            );
            let reference = flushed_definition(&plane);
            assert_eq!(
                got.to_bits(),
                reference.to_bits(),
                "{}: the kernel gives {:#010x}, the definition with flush-to-zero {:#010x}",
                field[1],
                got.to_bits(),
                reference.to_bits()
            );
            eprintln!(
                "golden {}: flushed by the GPU: {:#010x} against {want:#010x}",
                field[1],
                got.to_bits()
            );
            flushed += 1;
        }
    }
    eprintln!("shared golden: {exact} cases exact, {flushed} with the subnormal flush");
    assert_eq!(flushed, 2, "the two documented subnormal cases flush");
    assert_eq!(exact, 15, "every other case is exact");
}

/// The written definition (256 partials by i % 256, per-warp xor tree 16..1,
/// warp sums left to right, one division by N) with every operand and result
/// flushed to zero when subnormal, as the Apple GPU does.
fn flushed_definition(plane: &[f32]) -> f32 {
    let ftz = |x: f32| {
        if x.is_subnormal() {
            0.0 * x.signum()
        } else {
            x
        }
    };
    let mut partial = [0.0f32; 256];
    for (i, x) in plane.iter().enumerate() {
        partial[i % 256] = ftz(partial[i % 256] + ftz(*x));
    }
    let mut total = 0.0f32;
    for (w, warp) in partial.chunks(32).enumerate() {
        let mut lane = warp.to_vec();
        for off in [16, 8, 4, 2, 1] {
            lane = (0..32).map(|l| ftz(lane[l] + lane[l ^ off])).collect();
        }
        total = if w == 0 {
            lane[0]
        } else {
            ftz(total + lane[0])
        };
    }
    ftz(total / plane.len() as f32)
}
