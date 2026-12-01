// =============================================================================
// File: graph_simd_tests.rs
// Description: Differential tests of the CG1 vector kernels (TF-P02-092): every kernel at every
//              SIMD level this machine has, against the S3 scalar kernels and the reference, bit
//              for bit (NaN canonical), on random shapes with tails, padding, strides, groups and
//              the special values; plus controls showing the data separates the readiness mutants.
// Example: cargo test -p tenta-backend-cpu graph_simd
// =============================================================================

use super::*;
use crate::graph_kernels::{self as kernels, ConvParams, Dims};
use tenta_cpu_simd::{Isa, SimdLevel};
use tenta_reference::onnx::{Conv2d, Pool2d, conv2d_f32, maxpool2d_f32};

/// SplitMix64, so every case is reproducible without a dependency.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: u64) -> usize {
        (self.next() % n) as usize
    }

    fn range(&mut self, low: usize, high: usize) -> usize {
        low + self.below((high - low + 1) as u64)
    }
}

/// Mostly ordinary values with the cases the contract must keep: subnormals, signed zeros,
/// infinities, quiet and signalling NaN; `specials` = 0 gives ordinary values only.
fn values(rng: &mut Rng, n: usize, specials: u64) -> Vec<f32> {
    (0..n)
        .map(|_| {
            if specials > 0 && rng.next().is_multiple_of(specials) {
                match rng.below(9) {
                    0 => f32::from_bits(0x0000_0003),
                    1 => -f32::from_bits(0x0040_0000),
                    2 => -0.0,
                    3 => 0.0,
                    4 => f32::INFINITY,
                    5 => f32::NEG_INFINITY,
                    6 => f32::NAN,
                    7 => f32::from_bits(0x7f80_0001),
                    _ => f32::MIN_POSITIVE * 0.75,
                }
            } else {
                let mantissa = (rng.next() % 2_000_001) as f32 / 1_000_000.0 - 1.0;
                let scale = [1.0e-3_f32, 0.1, 1.0, 3.0, 100.0][rng.below(5)];
                mantissa * scale
            }
        })
        .collect()
}

fn bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// The contract's comparison: every bit, except that all NaNs are one value (decision S3-1).
fn canonical(values: &[u8]) -> Vec<u32> {
    values
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| {
            let v = f32::from_le_bytes(*b);
            if v.is_nan() { 0x7fc0_0000 } else { v.to_bits() }
        })
        .collect()
}

fn canonical_f32(values: &[f32]) -> Vec<u32> {
    canonical(&bytes(values))
}

fn dims(d: &[u64]) -> Dims {
    Dims::of(d).expect("a rank of at most 8")
}

/// Every level this machine has, scalar first.
fn levels() -> Vec<Isa> {
    let isa = Isa::detect();
    isa.available_levels()
        .map(|level| isa.restricted_to(level).expect("an available level"))
        .collect()
}

#[test]
fn this_machine_tests_more_than_the_scalar_level() {
    let levels: Vec<SimdLevel> = levels().iter().map(Isa::level).collect();
    assert_eq!(levels.first(), Some(&SimdLevel::Scalar));
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        assert!(levels.contains(&SimdLevel::Avx2), "{levels:?}");
    }
}

// ---- convolution --------------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
struct ConvCase {
    batch: usize,
    c: usize,
    h: usize,
    w: usize,
    m: usize,
    groups: usize,
    kernel: [usize; 2],
    strides: [usize; 2],
    pads: [usize; 4],
    bias: bool,
}

impl ConvCase {
    fn out(&self) -> Option<[usize; 2]> {
        let [kh, kw] = self.kernel;
        let [pt, pl, pb, pr] = self.pads;
        let span_h = (self.h + pt + pb).checked_sub(kh)?;
        let span_w = (self.w + pl + pr).checked_sub(kw)?;
        Some([span_h / self.strides[0] + 1, span_w / self.strides[1] + 1])
    }

    fn pointwise(&self) -> bool {
        self.groups == 1 && self.kernel == [1, 1] && self.strides == [1, 1] && self.pads == [0; 4]
    }
}

struct ConvData {
    x: Vec<f32>,
    w: Vec<f32>,
    b: Option<Vec<f32>>,
}

/// The reference's answer, after checking the S3 kernel gives the same bits.
fn conv_expected(case: &ConvCase, data: &ConvData) -> Vec<u32> {
    let [ho, wo] = case.out().expect("an admitted case");
    let x_dims = [case.batch, case.c, case.h, case.w].map(|v| v as u64);
    let w_dims = [case.m, case.c / case.groups, case.kernel[0], case.kernel[1]].map(|v| v as u64);
    let params = Conv2d {
        group: case.groups as i64,
        kernel: case.kernel.map(|v| v as i64),
        pads: case.pads.map(|v| v as i64),
        strides: case.strides.map(|v| v as i64),
    };
    let (reference, out_dims) = conv2d_f32(
        &data.x,
        &x_dims,
        &data.w,
        &w_dims,
        data.b.as_deref(),
        &params,
    )
    .expect("the reference runs the case");
    assert_eq!(out_dims, [case.batch, case.m, ho, wo].map(|v| v as u64));
    let mut old = vec![0_u8; reference.len() * 4];
    kernels::conv_f32(
        &bytes(&data.x),
        dims(&x_dims),
        &bytes(&data.w),
        dims(&w_dims),
        data.b.as_deref().map(bytes).as_deref(),
        ConvParams {
            dilations: [1, 1],
            group: case.groups as u64,
            kernel: case.kernel.map(|v| v as u64),
            pads: case.pads.map(|v| v as u64),
            strides: case.strides.map(|v| v as u64),
        },
        &mut old,
        dims(&out_dims),
    );
    let expected = canonical_f32(&reference);
    assert_eq!(
        canonical(&old),
        expected,
        "the S3 kernel and the reference: {case:?}"
    );
    expected
}

/// The CG1 kernel the graph would choose for the case, at `isa`'s level; `None` when it takes the
/// general kernel (a column stride above 2).
fn conv_simd(isa: Isa, case: &ConvCase, data: &ConvData) -> Option<Vec<u8>> {
    let [ho, wo] = case.out()?;
    let cg = case.c / case.groups;
    let taps = cg * case.kernel[0] * case.kernel[1];
    let w = bytes(&data.w);
    let b = data.b.as_deref().map(bytes);
    let x = bytes(&data.x);
    let mut out = vec![0xa5_u8; case.batch * case.m * ho * wo * 4];
    if case.pointwise() {
        let mut packed = vec![0_u8; pointwise_packed_bytes(case.m, case.c, case.bias)?];
        pack_pointwise(&w, b.as_deref(), case.m, case.c, &mut packed).expect("packed");
        pointwise(
            isa,
            Pointwise {
                x: &x,
                out: &mut out,
                packed: &packed,
                batch: case.batch,
                channels: case.c,
                outputs: case.m,
                plane: ho * wo,
                has_bias: case.bias,
            },
        )
        .expect("the pointwise kernel runs");
        return Some(out);
    }
    if case.strides[1] > 2 {
        return None;
    }
    let mut packed = vec![0_u8; direct_packed_bytes(case.m, case.groups, taps, case.bias)?];
    pack_direct(&w, b.as_deref(), case.m, case.groups, taps, &mut packed).expect("packed");
    let need = direct_scratch_bytes(cg, case.kernel, case.strides, wo)?;
    // Stale bytes in the scratch must not matter.
    let mut scratch = vec![0xc3_u8; need + 64];
    direct(
        isa,
        Direct {
            x: &x,
            out: &mut out,
            packed: &packed,
            scratch: &mut scratch,
            shape: DirectShape {
                batch: case.batch,
                channels: case.c,
                height: case.h,
                width: case.w,
                outputs: case.m,
                groups: case.groups,
                kernel: case.kernel,
                strides: case.strides,
                pads: [case.pads[0], case.pads[1]],
                out_height: ho,
                out_width: wo,
                has_bias: case.bias,
            },
        },
    )
    .expect("the direct kernel runs");
    Some(out)
}

fn conv_data(rng: &mut Rng, case: &ConvCase, specials: u64) -> ConvData {
    let cg = case.c / case.groups;
    ConvData {
        x: values(rng, case.batch * case.c * case.h * case.w, specials),
        w: values(rng, case.m * cg * case.kernel[0] * case.kernel[1], specials),
        b: case.bias.then(|| values(rng, case.m, specials)),
    }
}

/// Checks one case at every level; answers how many levels ran a vector kernel.
fn check_conv(case: &ConvCase, data: &ConvData) -> usize {
    let expected = conv_expected(case, data);
    let mut ran = 0;
    for isa in levels() {
        if let Some(out) = conv_simd(isa, case, data) {
            assert_eq!(
                canonical(&out),
                expected,
                "level {:?}: {case:?}",
                isa.level()
            );
            ran += 1;
        }
    }
    ran
}

fn random_conv(rng: &mut Rng) -> ConvCase {
    let pointwise = rng.below(3) == 0;
    if pointwise {
        let (h, w) = (rng.range(1, 9), rng.range(1, 40));
        return ConvCase {
            batch: rng.range(1, 2),
            c: rng.range(1, 20),
            h,
            w,
            m: rng.range(1, 13),
            groups: 1,
            kernel: [1, 1],
            strides: [1, 1],
            pads: [0; 4],
            bias: rng.below(2) == 0,
        };
    }
    let depthwise = rng.below(3) == 0;
    let (groups, cg, per_group) = if depthwise {
        let c = rng.range(1, 6);
        (c, 1, 1)
    } else {
        (rng.range(1, 3), rng.range(1, 4), rng.range(1, 11))
    };
    let kernel = [rng.range(1, 4), rng.range(1, 4)];
    ConvCase {
        batch: rng.range(1, 2),
        c: groups * cg,
        h: rng.range(1, 10),
        w: rng.range(1, 45),
        m: groups * per_group,
        groups,
        kernel,
        strides: [rng.range(1, 3), rng.range(1, 2)],
        pads: [
            rng.range(0, 2),
            rng.range(0, 2),
            rng.range(0, 2),
            rng.range(0, 2),
        ],
        bias: rng.below(3) != 0,
    }
}

#[test]
fn random_convolutions_match_the_reference_at_every_level() {
    let mut rng = Rng(0x0c61_c0de);
    let (mut cases, mut vector) = (0, 0);
    while cases < 400 {
        let case = random_conv(&mut rng);
        if case.out().is_none() {
            continue;
        }
        let specials = [0, 7, 31][rng.below(3)];
        let data = conv_data(&mut rng, &case, specials);
        vector += check_conv(&case, &data);
        cases += 1;
    }
    assert!(vector >= cases * levels().len(), "{vector} vector runs");
}

/// YuNet's convolution classes on reduced planes, with widths that leave tails at every level.
#[test]
fn yunet_shapes_match_the_reference_at_every_level() {
    let mut rng = Rng(7);
    let base = ConvCase {
        batch: 1,
        c: 3,
        h: 11,
        w: 37,
        m: 16,
        groups: 1,
        kernel: [3, 3],
        strides: [2, 2],
        pads: [1; 4],
        bias: true,
    };
    let cases = [
        // The stem: 3 → 16, 3×3, stride 2, pad 1.
        base,
        // Pointwise 16 → 64 and 64 → 10, plane 20×20 (400) and 13×7.
        ConvCase {
            c: 16,
            m: 64,
            h: 20,
            w: 20,
            kernel: [1, 1],
            strides: [1, 1],
            pads: [0; 4],
            ..base
        },
        ConvCase {
            c: 64,
            m: 10,
            h: 13,
            w: 7,
            kernel: [1, 1],
            strides: [1, 1],
            pads: [0; 4],
            ..base
        },
        // Depthwise 3×3, stride 1, pad 1 over 64 and 4 channels.
        ConvCase {
            c: 64,
            m: 64,
            groups: 64,
            h: 9,
            w: 40,
            strides: [1, 1],
            ..base
        },
        ConvCase {
            c: 4,
            m: 4,
            groups: 4,
            h: 20,
            w: 20,
            strides: [1, 1],
            ..base
        },
        // The score heads: 1 → 1, 3×3, stride 1, pad 1.
        ConvCase {
            c: 1,
            m: 1,
            h: 5,
            w: 80,
            strides: [1, 1],
            ..base
        },
    ];
    for case in &cases {
        for specials in [0, 13] {
            let data = conv_data(&mut rng, case, specials);
            assert_eq!(check_conv(case, &data), levels().len(), "{case:?}");
        }
    }
}

/// A column stride above 2 is not a vector shape: the kernel refuses it and the graph keeps the S3
/// kernel for it ([`super`]'s callers never send it).
#[test]
fn a_column_stride_above_two_is_refused() {
    let mut out = vec![0_u8; 4];
    let shape = DirectShape {
        batch: 1,
        channels: 1,
        height: 1,
        width: 4,
        outputs: 1,
        groups: 1,
        kernel: [1, 1],
        strides: [1, 3],
        pads: [0, 0],
        out_height: 1,
        out_width: 2,
        has_bias: false,
    };
    let result = direct(
        Isa::detect(),
        Direct {
            x: &[0; 16],
            out: &mut out,
            packed: &[0; 4],
            scratch: &mut [0; 4096],
            shape,
        },
    );
    assert_eq!(result, Err(GraphKernelRefusal::Shortfall));
}

#[test]
fn a_short_operand_is_refused_not_overrun() {
    for isa in levels() {
        let mut out = vec![0_u8; 4 * 4 * 20];
        let result = pointwise(
            isa,
            Pointwise {
                x: &[0; 4 * 3 * 20 - 4],
                out: &mut out,
                packed: &[0; 4 * 4 * 3],
                batch: 1,
                channels: 3,
                outputs: 4,
                plane: 20,
                has_bias: false,
            },
        );
        assert_eq!(
            result,
            Err(GraphKernelRefusal::Shortfall),
            "{:?}",
            isa.level()
        );
    }
}

#[test]
fn packing_lays_out_blocks_as_documented() {
    // Pointwise M = 5, C = 2: w[m][c] = 10m + c; two blocks of four channels, the second padded.
    let w: Vec<f32> = (0..5)
        .flat_map(|m| (0..2).map(move |c| (10 * m + c) as f32))
        .collect();
    let b = [100.0_f32, 101.0, 102.0, 103.0, 104.0];
    let mut packed = vec![0_u8; pointwise_packed_bytes(5, 2, true).unwrap()];
    pack_pointwise(&bytes(&w), Some(&bytes(&b)), 5, 2, &mut packed).unwrap();
    let got: Vec<f32> = packed
        .as_chunks::<4>()
        .0
        .iter()
        .map(|v| f32::from_le_bytes(*v))
        .collect();
    let want = [
        0.0, 10.0, 20.0, 30.0, 1.0, 11.0, 21.0, 31.0, // block 0: c = 0, then c = 1
        40.0, 0.0, 0.0, 0.0, 41.0, 0.0, 0.0, 0.0, // block 1: only m = 4
        100.0, 101.0, 102.0, 103.0, 104.0,
    ];
    assert_eq!(got, want);
    // Direct: two groups of nine channels (blocks of eight, then one), two taps, no bias.
    let w: Vec<f32> = (0..36).map(|v| v as f32).collect();
    let mut packed = vec![0_u8; direct_packed_bytes(18, 2, 2, false).unwrap()];
    assert_eq!(packed.len(), 2 * 2 * 2 * 8 * 4);
    pack_direct(&bytes(&w), None, 18, 2, 2, &mut packed).unwrap();
    let got: Vec<f32> = packed
        .as_chunks::<4>()
        .0
        .iter()
        .map(|v| f32::from_le_bytes(*v))
        .collect();
    // Group 0, block 0, tap 0: channels 0..8 → w[m][0] = 2m.
    assert_eq!(&got[..8], &[0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0]);
    // Group 0, block 1, tap 1: channel 8 only → w[8][1] = 17.
    assert_eq!(&got[24..32], &[17.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
    // Group 1, block 0, tap 0: channel 9 → w[9][0] = 18.
    assert_eq!(got[32], 18.0);
    // A depthwise convolution packs one channel per block: its weights unchanged.
    let mut packed = vec![0_u8; direct_packed_bytes(3, 3, 9, false).unwrap()];
    let w: Vec<f32> = (0..27).map(|v| v as f32).collect();
    pack_direct(&bytes(&w), None, 3, 3, 9, &mut packed).unwrap();
    assert_eq!(packed, bytes(&w));
}

// ---- the data separates the readiness mutants ----------------------------------------------------

/// A variant of the reference loop, for the controls below.
fn conv_variant(case: &ConvCase, data: &ConvData, variant: &str) -> Vec<u32> {
    let [ho, wo] = case.out().unwrap();
    let cg = case.c / case.groups;
    let per_group = case.m / case.groups;
    let [kh, kw] = case.kernel;
    let mut out = Vec::new();
    for n in 0..case.batch {
        for m in 0..case.m {
            let g = m / per_group;
            for oh in 0..ho {
                for ow in 0..wo {
                    let mut acc = 0.0_f32;
                    for c in 0..cg {
                        let taps: Vec<(usize, usize)> = if variant == "swapped" {
                            (0..kw).flat_map(|j| (0..kh).map(move |i| (i, j))).collect()
                        } else {
                            (0..kh).flat_map(|i| (0..kw).map(move |j| (i, j))).collect()
                        };
                        for (i, j) in taps {
                            let r = (oh * case.strides[0] + i) as isize - case.pads[0] as isize;
                            let col = (ow * case.strides[1] + j) as isize - case.pads[1] as isize;
                            let w = data.w[((m * cg + c) * kh + i) * kw + j];
                            let inside = r >= 0
                                && (r as usize) < case.h
                                && col >= 0
                                && (col as usize) < case.w;
                            if !inside && variant == "skip-padding" {
                                continue;
                            }
                            let x = if inside {
                                data.x[((n * case.c + g * cg + c) * case.h + r as usize) * case.w
                                    + col as usize]
                            } else {
                                0.0
                            };
                            acc = if variant == "fma" {
                                x.mul_add(w, acc)
                            } else {
                                acc + x * w
                            };
                        }
                    }
                    if let Some(b) = &data.b {
                        if variant == "relu-before-bias" {
                            acc = if acc > 0.0 || acc.is_nan() { acc } else { 0.0 };
                        }
                        acc += b[m];
                    }
                    out.push(acc);
                }
            }
        }
    }
    canonical_f32(&out)
}

/// Each readiness mutant — FMA for mul + add, the kernel taps j before i, padding skipped instead
/// of `+0·w`, a Relu before the bias — gives other bits than the reference on the test data, so a
/// kernel carrying one fails the comparisons above (the mutants themselves are run against the
/// kernels and recorded in the CG1 evidence).
#[test]
fn the_test_data_separates_the_readiness_mutants() {
    let case = ConvCase {
        batch: 1,
        c: 3,
        h: 9,
        w: 23,
        m: 5,
        groups: 1,
        kernel: [3, 2],
        strides: [1, 2],
        pads: [1, 1, 1, 0],
        bias: true,
    };
    let mut rng = Rng(99);
    let ordinary = conv_data(&mut rng, &case, 0);
    let expected = conv_expected(&case, &ordinary);
    assert_eq!(conv_variant(&case, &ordinary, "reference"), expected);
    for variant in ["fma", "swapped", "relu-before-bias"] {
        assert_ne!(
            conv_variant(&case, &ordinary, variant),
            expected,
            "{variant}"
        );
    }
    // Skipped padding differs only where `0·w` is not `+0`: an infinite or NaN weight.
    let mut special = conv_data(&mut rng, &case, 0);
    special.w[0] = f32::INFINITY;
    let expected = conv_expected(&case, &special);
    assert_ne!(conv_variant(&case, &special, "skip-padding"), expected);
    assert_eq!(check_conv(&case, &special), levels().len());
}

// ---- MaxPool, Relu, Add, Resize ----------------------------------------------------------------

#[test]
fn random_maxpools_match_the_reference_at_every_level() {
    let mut rng = Rng(0x0d0d);
    let mut cases = 0;
    while cases < 300 {
        let kernel = [rng.range(1, 3), rng.range(1, 3)];
        let pads = [
            rng.range(0, kernel[0] - 1),
            rng.range(0, kernel[1] - 1),
            rng.range(0, kernel[0] - 1),
            rng.range(0, kernel[1] - 1),
        ];
        let strides = [rng.range(1, 3), rng.range(1, 2)];
        let (n, c, h, w) = (
            rng.range(1, 2),
            rng.range(1, 3),
            rng.range(1, 9),
            rng.range(1, 45),
        );
        let (Some(sh), Some(sw)) = (
            (h + pads[0] + pads[2]).checked_sub(kernel[0]),
            (w + pads[1] + pads[3]).checked_sub(kernel[1]),
        ) else {
            continue;
        };
        let (ho, wo) = (sh / strides[0] + 1, sw / strides[1] + 1);
        // Ties of every sign of zero, and NaNs, are common at this rate.
        let specials = [0, 3, 11][rng.below(3)];
        let mut x = values(&mut rng, n * c * h * w, specials);
        for v in x.iter_mut().step_by(5) {
            *v = [0.0, -0.0, 1.0][rng.below(3)];
        }
        let x_dims = [n, c, h, w].map(|v| v as u64);
        let (reference, out_dims) = maxpool2d_f32(
            &x,
            &x_dims,
            &Pool2d {
                kernel: kernel.map(|v| v as i64),
                pads: pads.map(|v| v as i64),
                strides: strides.map(|v| v as i64),
            },
        )
        .expect("the reference runs the case");
        assert_eq!(out_dims, [n, c, ho, wo].map(|v| v as u64));
        let expected = canonical_f32(&reference);
        let xb = bytes(&x);
        let mut old = vec![0_u8; reference.len() * 4];
        kernels::maxpool_f32(
            &xb,
            dims(&x_dims),
            kernel.map(|v| v as u64),
            pads.map(|v| v as u64),
            strides.map(|v| v as u64),
            &mut old,
            dims(&out_dims),
        );
        assert_eq!(canonical(&old), expected);
        for isa in levels() {
            let mut out = vec![0x5a_u8; reference.len() * 4];
            maxpool(
                isa,
                MaxPool {
                    x: &xb,
                    out: &mut out,
                    shape: PoolShape {
                        planes: n * c,
                        height: h,
                        width: w,
                        out_height: ho,
                        out_width: wo,
                        kernel,
                        strides,
                        pads: [pads[0], pads[1]],
                    },
                },
            )
            .expect("the kernel runs");
            assert_eq!(canonical(&out), expected, "{:?}", isa.level());
            // Not only NaN-canonical: a maximum is one of the inputs or −∞, bit for bit.
            for (got, want) in out.as_chunks::<4>().0.iter().zip(&reference) {
                let got = f32::from_le_bytes(*got);
                if !want.is_nan() {
                    assert_eq!(got.to_bits(), want.to_bits(), "{:?}", isa.level());
                }
            }
        }
        cases += 1;
    }
}

#[test]
fn relu_and_add_match_the_s3_kernels_bit_for_bit_at_every_level() {
    let mut rng = Rng(42);
    for count in (0..70).chain([255, 256, 257, 1000]) {
        let a = values(&mut rng, count, 4);
        let b = values(&mut rng, count, 4);
        let (ab, bb) = (bytes(&a), bytes(&b));
        let mut relu_old = vec![0_u8; count * 4];
        kernels::relu_f32(&ab, &mut relu_old, count);
        let d = dims(&[count as u64]);
        let mut add_old = vec![0_u8; count * 4];
        kernels::add(kernels::AddKind::F32, &ab, d, &bb, d, &mut add_old, d);
        for isa in levels() {
            let mut out = vec![0x77_u8; count * 4 + 8];
            relu(
                isa,
                Relu {
                    x: &ab,
                    out: &mut out,
                    count,
                },
            )
            .unwrap();
            // Relu keeps a NaN's own bits (contract: `x` if NaN), so this is every bit.
            assert_eq!(&out[..count * 4], relu_old.as_slice(), "{:?}", isa.level());
            assert_eq!(&out[count * 4..], &[0x77; 8], "nothing past the count");
            let mut out = vec![0_u8; count * 4];
            add_same(
                isa,
                AddSame {
                    a: &ab,
                    b: &bb,
                    out: &mut out,
                    count,
                },
            )
            .unwrap();
            assert_eq!(canonical(&out), canonical(&add_old), "{:?}", isa.level());
        }
    }
}

#[test]
fn relu_maps_negative_zero_to_positive_zero() {
    let x = bytes(&[-0.0, 0.0, -1.0, f32::NAN, f32::from_bits(1)]);
    for isa in levels() {
        let mut out = vec![0_u8; x.len()];
        relu(
            isa,
            Relu {
                x: &x,
                out: &mut out,
                count: 5,
            },
        )
        .unwrap();
        let got: Vec<u32> = out
            .as_chunks::<4>()
            .0
            .iter()
            .map(|v| u32::from_le_bytes(*v))
            .collect();
        assert_eq!(got, [0, 0, 0, f32::NAN.to_bits(), 1], "{:?}", isa.level());
    }
}

#[test]
fn resize_matches_the_s3_kernel_for_every_width_and_rank() {
    let mut rng = Rng(5);
    for _ in 0..200 {
        let rank = rng.range(1, 4);
        let in_dims: Vec<u64> = (0..rank).map(|_| rng.range(1, 6) as u64).collect();
        let scales: Vec<f32> = (0..rank)
            .map(|_| [1.0_f32, 2.0, 3.0, 0.5, 1.5, 2.5][rng.below(6)])
            .collect();
        let out_dims: Vec<u64> = in_dims
            .iter()
            .zip(&scales)
            .map(|(d, s)| ((*d as f64 * f64::from(*s)).floor() as u64).max(1))
            .collect();
        let width = [1_usize, 2, 4, 8][rng.below(4)];
        let count: u64 = in_dims.iter().product();
        let x: Vec<u8> = (0..count as usize * width)
            .map(|_| rng.next() as u8)
            .collect();
        let total: u64 = out_dims.iter().product();
        let bits: Vec<u32> = scales.iter().map(|s| s.to_bits()).collect();
        let mut old = vec![0_u8; total as usize * width];
        kernels::resize_nearest(&x, dims(&in_dims), &bits, width, &mut old, dims(&out_dims));
        let mut out = vec![0_u8; total as usize * width];
        resize_nearest(&x, dims(&in_dims), &bits, width, &mut out, dims(&out_dims)).unwrap();
        assert_eq!(out, old, "{in_dims:?} × {scales:?} width {width}");
    }
    // A row wider than one index map piece.
    let in_dims = [2_u64, 700];
    let out_dims = [4_u64, 1400];
    let bits = [2.0_f32.to_bits(), 2.0_f32.to_bits()];
    let x: Vec<u8> = (0..1400 * 4).map(|v| v as u8).collect();
    let mut old = vec![0_u8; 4 * 1400 * 4];
    kernels::resize_nearest(&x, dims(&in_dims), &bits, 4, &mut old, dims(&out_dims));
    let mut out = vec![0_u8; 4 * 1400 * 4];
    resize_nearest(&x, dims(&in_dims), &bits, 4, &mut out, dims(&out_dims)).unwrap();
    assert_eq!(out, old);
}

// ---- diagnostic timing (ignored) ------------------------------------------------------------------

/// Diagnostic, not a gate: the median time of each YuNet layer class at every level, on one core.
/// `cargo test --release -p tenta-backend-cpu --lib graph_simd::tests::time_yunet_classes --
/// --ignored --nocapture`.
#[test]
#[ignore = "diagnostic timing; run by hand with --release"]
fn time_yunet_classes() {
    use std::time::Instant;
    let mut rng = Rng(1);
    let median = |mut runs: Vec<f64>| {
        runs.sort_by(f64::total_cmp);
        runs[runs.len() / 2]
    };
    let classes = [
        (
            "stem 3->16 s2 640",
            ConvCase {
                batch: 1,
                c: 3,
                h: 640,
                w: 640,
                m: 16,
                groups: 1,
                kernel: [3, 3],
                strides: [2, 2],
                pads: [1; 4],
                bias: true,
            },
        ),
        (
            "dw 64 160",
            ConvCase {
                batch: 1,
                c: 64,
                h: 160,
                w: 160,
                m: 64,
                groups: 64,
                kernel: [3, 3],
                strides: [1, 1],
                pads: [1; 4],
                bias: true,
            },
        ),
        (
            "dw 64 20",
            ConvCase {
                batch: 1,
                c: 64,
                h: 20,
                w: 20,
                m: 64,
                groups: 64,
                kernel: [3, 3],
                strides: [1, 1],
                pads: [1; 4],
                bias: true,
            },
        ),
        (
            "pw 32->64 160",
            ConvCase {
                batch: 1,
                c: 32,
                h: 160,
                w: 160,
                m: 64,
                groups: 1,
                kernel: [1, 1],
                strides: [1, 1],
                pads: [0; 4],
                bias: true,
            },
        ),
        (
            "pw 64->64 20",
            ConvCase {
                batch: 1,
                c: 64,
                h: 20,
                w: 20,
                m: 64,
                groups: 1,
                kernel: [1, 1],
                strides: [1, 1],
                pads: [0; 4],
                bias: true,
            },
        ),
    ];
    for (name, case) in classes {
        let data = conv_data(&mut rng, &case, 0);
        let prepared = Prepared::of(&case, &data);
        for isa in levels() {
            let mut out = vec![0_u8; prepared.out_len];
            let runs: Vec<f64> = (0..15)
                .map(|_| {
                    let t = Instant::now();
                    prepared.run(isa, &case, &mut out);
                    t.elapsed().as_secs_f64() * 1e6
                })
                .collect();
            println!("{name:20} {:7} {:9.1} us", isa.level().name(), median(runs));
        }
    }
    let (c, h, w) = (16, 320, 320);
    let x = bytes(&values(&mut rng, c * h * w, 0));
    for isa in levels() {
        let mut out = vec![0_u8; c * 160 * 160 * 4];
        let runs: Vec<f64> = (0..15)
            .map(|_| {
                let t = Instant::now();
                maxpool(
                    isa,
                    MaxPool {
                        x: &x,
                        out: &mut out,
                        shape: PoolShape {
                            planes: c,
                            height: h,
                            width: w,
                            out_height: 160,
                            out_width: 160,
                            kernel: [2, 2],
                            strides: [2, 2],
                            pads: [0, 0],
                        },
                    },
                )
                .unwrap();
                t.elapsed().as_secs_f64() * 1e6
            })
            .collect();
        println!(
            "{:20} {:7} {:9.1} us",
            "maxpool 16 320",
            isa.level().name(),
            median(runs)
        );
    }
}

/// A case's operands as bytes and its packed weights, made once outside the timed loop.
struct Prepared {
    x: Vec<u8>,
    packed: Vec<u8>,
    scratch: std::cell::RefCell<Vec<u8>>,
    out_len: usize,
}

impl Prepared {
    fn of(case: &ConvCase, data: &ConvData) -> Prepared {
        let [ho, wo] = case.out().unwrap();
        let cg = case.c / case.groups;
        let taps = cg * case.kernel[0] * case.kernel[1];
        let w = bytes(&data.w);
        let b = data.b.as_deref().map(bytes);
        let packed = if case.pointwise() {
            let mut packed = vec![0_u8; pointwise_packed_bytes(case.m, case.c, case.bias).unwrap()];
            pack_pointwise(&w, b.as_deref(), case.m, case.c, &mut packed).unwrap();
            packed
        } else {
            let mut packed =
                vec![0_u8; direct_packed_bytes(case.m, case.groups, taps, case.bias).unwrap()];
            pack_direct(&w, b.as_deref(), case.m, case.groups, taps, &mut packed).unwrap();
            packed
        };
        let scratch = direct_scratch_bytes(cg, case.kernel, case.strides, wo).unwrap_or(0);
        Prepared {
            x: bytes(&data.x),
            packed,
            scratch: std::cell::RefCell::new(vec![0; scratch]),
            out_len: case.batch * case.m * ho * wo * 4,
        }
    }

    fn run(&self, isa: Isa, case: &ConvCase, out: &mut [u8]) {
        let [ho, wo] = case.out().unwrap();
        if case.pointwise() {
            pointwise(
                isa,
                Pointwise {
                    x: &self.x,
                    out,
                    packed: &self.packed,
                    batch: case.batch,
                    channels: case.c,
                    outputs: case.m,
                    plane: ho * wo,
                    has_bias: case.bias,
                },
            )
            .unwrap();
        } else {
            direct(
                isa,
                Direct {
                    x: &self.x,
                    out,
                    packed: &self.packed,
                    scratch: &mut self.scratch.borrow_mut(),
                    shape: DirectShape {
                        batch: case.batch,
                        channels: case.c,
                        height: case.h,
                        width: case.w,
                        outputs: case.m,
                        groups: case.groups,
                        kernel: case.kernel,
                        strides: case.strides,
                        pads: [case.pads[0], case.pads[1]],
                        out_height: ho,
                        out_width: wo,
                        has_bias: case.bias,
                    },
                },
            )
            .unwrap();
        }
    }
}
#[test]
fn the_channels_last_transpose_matches_the_s3_kernel() {
    let mut rng = Rng(11);
    for _ in 0..50 {
        let d = [
            rng.range(1, 2),
            rng.range(1, 7),
            rng.range(1, 9),
            rng.range(1, 9),
        ]
        .map(|v| v as u64);
        let count: u64 = d.iter().product();
        let x: Vec<u8> = (0..count * 4).map(|_| rng.next() as u8).collect();
        let od = [d[0], d[2], d[3], d[1]];
        let mut old = vec![0_u8; x.len()];
        kernels::transpose(&x, dims(&d), &[0, 2, 3, 1], 4, &mut old, dims(&od));
        let mut out = vec![0_u8; x.len()];
        transpose_to_channels_last(&x, dims(&d), &mut out).unwrap();
        assert_eq!(out, old, "{d:?}");
    }
}

// ---- randomized differential tests over wider admitted shapes (critic round 1) -----------------------------------------------------------

// Default runs are bounded; the `_long` variants run the critic's full counts (`--ignored`).
#[test]
fn wide_random_convolutions_default() {
    wide_random_convolutions(150);
}

#[test]
#[ignore = "long randomized run; execute with --ignored"]
fn wide_random_convolutions_long() {
    wide_random_convolutions(1500);
}

#[test]
fn wide_pointwise_default() {
    wide_pointwise(40);
}

#[test]
#[ignore = "long randomized run; execute with --ignored"]
fn wide_pointwise_long() {
    wide_pointwise(300);
}

#[test]
fn wide_random_maxpools_default() {
    wide_random_maxpools(200);
}

#[test]
#[ignore = "long randomized run; execute with --ignored"]
fn wide_random_maxpools_long() {
    wide_random_maxpools(1500);
}

#[test]
fn relu_add_specials_all_lengths() {
    relu_add_specials_body();
}

fn wide_random_convolutions(total: usize) {
    let mut rng = Rng(0xc817_1c00);
    let mut cases = 0;
    while cases < total {
        let depthwise = rng.below(4) == 0;
        let (groups, cg, per_group) = if depthwise {
            let c = rng.range(1, 9);
            (c, 1, 1)
        } else {
            (rng.range(1, 4), rng.range(1, 5), rng.range(1, 20))
        };
        let kernel = [rng.range(1, 7), rng.range(1, 7)];
        let pads = [
            rng.range(0, 8),
            rng.range(0, 8),
            rng.range(0, 8),
            rng.range(0, 8),
        ];
        let case = ConvCase {
            batch: rng.range(1, 2),
            c: groups * cg,
            h: rng.range(1, 12),
            w: rng.range(1, 70),
            m: groups * per_group,
            groups,
            kernel,
            strides: [rng.range(1, 5), rng.range(1, 2)],
            pads,
            bias: rng.below(2) == 0,
        };
        if case.out().is_none() {
            continue;
        }
        let specials = [0, 5, 29][rng.below(3)];
        let data = conv_data(&mut rng, &case, specials);
        check_conv(&case, &data);
        cases += 1;
    }
}

fn wide_pointwise(total: usize) {
    let mut rng = Rng(0x9017);
    for _ in 0..total {
        let case = ConvCase {
            batch: rng.range(1, 3),
            c: rng.range(1, 37),
            h: rng.range(1, 5),
            w: rng.range(1, 70),
            m: rng.range(1, 19),
            groups: 1,
            kernel: [1, 1],
            strides: [1, 1],
            pads: [0; 4],
            bias: rng.below(2) == 0,
        };
        let sp = [0, 3, 17][rng.below(3)];
        let data = conv_data(&mut rng, &case, sp);
        assert_eq!(check_conv(&case, &data), levels().len());
    }
}

fn wide_random_maxpools(total: usize) {
    let mut rng = Rng(0xbeef);
    let mut cases = 0;
    while cases < total {
        let kernel = [rng.range(1, 6), rng.range(1, 6)];
        let pads = [
            rng.range(0, kernel[0] - 1),
            rng.range(0, kernel[1] - 1),
            rng.range(0, kernel[0] - 1),
            rng.range(0, kernel[1] - 1),
        ];
        let strides = [rng.range(1, 4), rng.range(1, 2)];
        let (n, c, h, w) = (
            rng.range(1, 2),
            rng.range(1, 3),
            rng.range(1, 12),
            rng.range(1, 70),
        );
        let (Some(sh), Some(sw)) = (
            (h + pads[0] + pads[2]).checked_sub(kernel[0]),
            (w + pads[1] + pads[3]).checked_sub(kernel[1]),
        ) else {
            continue;
        };
        let (ho, wo) = (sh / strides[0] + 1, sw / strides[1] + 1);
        let specials = [0, 2, 11][rng.below(3)];
        let mut x = values(&mut rng, n * c * h * w, specials);
        for v in x.iter_mut().step_by(3) {
            *v = [0.0, -0.0, 1.0, f32::NEG_INFINITY][rng.below(4)];
        }
        let x_dims = [n, c, h, w].map(|v| v as u64);
        let (reference, out_dims) = maxpool2d_f32(
            &x,
            &x_dims,
            &Pool2d {
                kernel: kernel.map(|v| v as i64),
                pads: pads.map(|v| v as i64),
                strides: strides.map(|v| v as i64),
            },
        )
        .expect("reference");
        assert_eq!(out_dims, [n, c, ho, wo].map(|v| v as u64));
        let xb = bytes(&x);
        for isa in levels() {
            let mut out = vec![0x5a_u8; reference.len() * 4];
            maxpool(
                isa,
                MaxPool {
                    x: &xb,
                    out: &mut out,
                    shape: PoolShape {
                        planes: n * c,
                        height: h,
                        width: w,
                        out_height: ho,
                        out_width: wo,
                        kernel,
                        strides,
                        pads: [pads[0], pads[1]],
                    },
                },
            )
            .expect("runs");
            for (got, want) in out.as_chunks::<4>().0.iter().zip(&reference) {
                let got = f32::from_le_bytes(*got);
                if want.is_nan() {
                    assert!(got.is_nan());
                } else {
                    assert_eq!(
                        got.to_bits(),
                        want.to_bits(),
                        "{:?} k{kernel:?} p{pads:?} s{strides:?} {h}x{w}",
                        isa.level()
                    );
                }
            }
        }
        cases += 1;
    }
}

fn relu_add_specials_body() {
    let specials = [
        f32::NAN,
        -f32::NAN,
        f32::from_bits(0x7f80_0001),
        f32::from_bits(0xffc0_1234),
        0.0,
        -0.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::from_bits(1),
        -f32::from_bits(1),
        1.0,
        -1.0,
    ];
    for count in 0..140 {
        let x: Vec<f32> = (0..count)
            .map(|i| specials[(i * 7 + 3) % specials.len()])
            .collect();
        let y: Vec<f32> = (0..count)
            .map(|i| specials[(i * 5 + 1) % specials.len()])
            .collect();
        let (xb, yb) = (bytes(&x), bytes(&y));
        let mut want = vec![0_u8; count * 4];
        kernels::relu_f32(&xb, &mut want, count);
        let mut want_add = vec![0_u8; count * 4];
        let d = dims(&[count as u64]);
        kernels::add(kernels::AddKind::F32, &xb, d, &yb, d, &mut want_add, d);
        for isa in levels() {
            let mut out = vec![0x11_u8; count * 4];
            relu(
                isa,
                Relu {
                    x: &xb,
                    out: &mut out,
                    count,
                },
            )
            .unwrap();
            assert_eq!(out, want, "relu raw bits {count} {:?}", isa.level());
            let mut out = vec![0x11_u8; count * 4];
            add_same(
                isa,
                AddSame {
                    a: &xb,
                    b: &yb,
                    out: &mut out,
                    count,
                },
            )
            .unwrap();
            assert_eq!(
                canonical(&out),
                canonical(&want_add),
                "add {count} {:?}",
                isa.level()
            );
        }
    }
}

// ---- CG2: the kernels cut into cells over the pool (TF-P02-092) -----------------------------------

use tenta_cpu_simd::pool::{LoadSignal, PoolConfig};
use tenta_cpu_simd::{Cell, Grid, PlaneSplit, WorkerPool};

/// A pool of seven workers that ignores outside load, so a lease grants what it asks for.
fn cell_pool() -> &'static WorkerPool {
    static POOL: std::sync::OnceLock<WorkerPool> = std::sync::OnceLock::new();
    POOL.get_or_init(|| {
        WorkerPool::new(PoolConfig {
            workers: Some(7),
            // One domain: on a two-CCD machine a lease takes helpers from one domain only.
            topology: Some(tenta_cpu_simd::topology::CpuTopology::unknown()),
            pin_to_domains: false,
            load: LoadSignal::Ignore,
            ..PoolConfig::default()
        })
    })
}

/// Runs `body` on every cell of `grid` over a fresh output of `len` bytes (stale `0x5a` bytes
/// everywhere), as one step of a lease of `participants`, each participant with its own scratch
/// slot of `scratch` stale bytes; the first refusal when any cell refused.
fn run_cells(
    len: usize,
    grid: Grid,
    participants: usize,
    scratch: usize,
    body: &(dyn Fn(&mut Cell<'_>, &mut [u8]) -> GraphKernelResult + Sync),
) -> Result<Vec<u8>, GraphKernelRefusal> {
    // One lease at a time, so the fair share never shrinks a grant between concurrent tests.
    static LEASES: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let _one = LEASES
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut out = vec![0x5a_u8; len];
    let split = PlaneSplit::new(&mut out, grid).map_err(|_| GraphKernelRefusal::Shortfall)?;
    let mut lease = cell_pool().lease(participants);
    assert_eq!(lease.participants(), participants, "the grant");
    let mut slots: Vec<Vec<u8>> = (0..participants).map(|_| vec![0xc3; scratch]).collect();
    let mut views: Vec<&mut [u8]> = slots.iter_mut().map(Vec::as_mut_slice).collect();
    let failed = std::sync::Mutex::new(None);
    lease
        .run_with_scratch(grid.cells(), &mut views, &|task, scratch| {
            let outcome = split
                .claim(task)
                .ok_or(GraphKernelRefusal::Shortfall)
                .and_then(|mut cell| body(&mut cell, scratch));
            if let Err(refusal) = outcome {
                failed
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .get_or_insert(refusal);
            }
        })
        .map_err(|_| GraphKernelRefusal::Shortfall)?;
    match failed
        .into_inner()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
    {
        Some(refusal) => Err(refusal),
        None => Ok(out),
    }
}

/// The cut counts and participant counts each case runs at (bounded per case so the suite stays
/// quick, every pair reached over the corpus).
fn cuts(rng: &mut Rng) -> Vec<(usize, usize)> {
    let wanted = [2_usize, 3, 5, 8, 13, 32, 64];
    [1_usize, 2, 3, 8]
        .into_iter()
        .map(|participants| (wanted[rng.below(wanted.len() as u64)], participants))
        .collect()
}

/// One convolution cut by the graph's own grid for `wanted` cells, on `participants`.
fn conv_banded(
    isa: Isa,
    case: &ConvCase,
    data: &ConvData,
    wanted: usize,
    participants: usize,
) -> Result<Vec<u8>, GraphKernelRefusal> {
    let prepared = Prepared::of(case, data);
    let [ho, wo] = case.out().ok_or(GraphKernelRefusal::Shortfall)?;
    if case.pointwise() {
        let grid = pointwise_grid(case.batch, case.m, ho * wo, wanted)
            .ok_or(GraphKernelRefusal::Shortfall)?;
        return run_cells(prepared.out_len, grid, participants, 0, &|cell, _| {
            pointwise_band(
                isa,
                PointwiseBand {
                    x: &prepared.x,
                    out: cell,
                    packed: &prepared.packed,
                    batch: case.batch,
                    channels: case.c,
                    outputs: case.m,
                    plane: ho * wo,
                    has_bias: case.bias,
                },
            )
        });
    }
    let shape = DirectShape {
        batch: case.batch,
        channels: case.c,
        height: case.h,
        width: case.w,
        outputs: case.m,
        groups: case.groups,
        kernel: case.kernel,
        strides: case.strides,
        pads: [case.pads[0], case.pads[1]],
        out_height: ho,
        out_width: wo,
        has_bias: case.bias,
    };
    let scratch = direct_scratch_bytes(case.c / case.groups, case.kernel, case.strides, wo)
        .ok_or(GraphKernelRefusal::Shortfall)?;
    let grid = direct_grid(isa, &shape, wanted).ok_or(GraphKernelRefusal::Shortfall)?;
    run_cells(
        prepared.out_len,
        grid,
        participants,
        scratch,
        &|cell, scratch| {
            direct_band(
                isa,
                DirectBand {
                    x: &prepared.x,
                    out: cell,
                    packed: &prepared.packed,
                    scratch,
                    shape,
                },
            )
        },
    )
}

/// **Every cut, every participant count, every level: the bits of the whole kernel** (which the
/// tests above hold to the reference). Random convolutions — groups, depthwise, kernels up to
/// 4 × 4, row strides up to 3 (a band's halo above its first row), padding, tails — and YuNet's
/// classes, cut by the graph's own grids into 2 to 64 cells, on 1, 2, 3 and 8 participants.
#[test]
fn cut_convolutions_equal_the_whole_kernel_at_every_level_and_participant_count() {
    let mut rng = Rng(0xc2_c0de);
    let mut cases = Vec::new();
    while cases.len() < 160 {
        let case = random_conv(&mut rng);
        if case.out().is_some() && case.strides[1] <= 2 {
            cases.push(case);
        }
    }
    let base = ConvCase {
        batch: 1,
        c: 3,
        h: 23,
        w: 37,
        m: 16,
        groups: 1,
        kernel: [3, 3],
        strides: [2, 2],
        pads: [1; 4],
        bias: true,
    };
    cases.extend([
        base,
        ConvCase {
            c: 16,
            m: 64,
            h: 20,
            w: 20,
            kernel: [1, 1],
            strides: [1, 1],
            pads: [0; 4],
            ..base
        },
        ConvCase {
            c: 64,
            m: 64,
            groups: 64,
            h: 9,
            w: 40,
            strides: [1, 1],
            ..base
        },
        ConvCase {
            c: 1,
            m: 1,
            h: 17,
            w: 80,
            strides: [1, 1],
            ..base
        },
        ConvCase {
            batch: 2,
            c: 2,
            m: 18,
            groups: 2,
            h: 13,
            w: 5,
            strides: [3, 1],
            ..base
        },
    ]);
    let mut runs = 0;
    for case in &cases {
        let specials = [0, 7][rng.below(2)];
        let data = conv_data(&mut rng, case, specials);
        let expected = conv_expected(case, &data);
        for isa in levels() {
            let whole = conv_simd(isa, case, &data).expect("a vector shape");
            assert_eq!(canonical(&whole), expected, "{case:?}");
            for (wanted, participants) in cuts(&mut rng) {
                let cut = conv_banded(isa, case, &data, wanted, participants)
                    .unwrap_or_else(|_| panic!("{case:?} {wanted} {participants}: refused"));
                assert_eq!(
                    cut,
                    whole,
                    "{:?} {case:?}: {wanted} cells on {participants}",
                    isa.level()
                );
                runs += 1;
            }
        }
    }
    assert!(runs >= cases.len() * levels().len() * 4, "{runs}");
}

/// **MaxPool cut into planes × row bands** equals the whole kernel at every level and count.
#[test]
fn cut_maxpools_equal_the_whole_kernel_at_every_level_and_participant_count() {
    let mut rng = Rng(0xc2_0d0d);
    let mut cases = 0;
    while cases < 120 {
        let kernel = [rng.range(1, 3), rng.range(1, 3)];
        let pads = [rng.range(0, kernel[0] - 1), rng.range(0, kernel[1] - 1)];
        let strides = [rng.range(1, 3), rng.range(1, 2)];
        let (n, c, h, w) = (
            rng.range(1, 2),
            rng.range(1, 5),
            rng.range(1, 19),
            rng.range(1, 45),
        );
        let (Some(sh), Some(sw)) = (
            (h + 2 * pads[0]).checked_sub(kernel[0]),
            (w + 2 * pads[1]).checked_sub(kernel[1]),
        ) else {
            continue;
        };
        let shape = PoolShape {
            planes: n * c,
            height: h,
            width: w,
            out_height: sh / strides[0] + 1,
            out_width: sw / strides[1] + 1,
            kernel,
            strides,
            pads,
        };
        let x = bytes(&values(&mut rng, n * c * h * w, 5));
        let len = shape.planes * shape.out_height * shape.out_width * 4;
        for isa in levels() {
            let mut whole = vec![0_u8; len];
            maxpool(
                isa,
                MaxPool {
                    x: &x,
                    out: &mut whole,
                    shape,
                },
            )
            .expect("whole");
            for (wanted, participants) in cuts(&mut rng) {
                let grid = maxpool_grid(isa, &shape, wanted).expect("a grid");
                let cut = run_cells(len, grid, participants, 0, &|cell, _| {
                    maxpool_band(
                        isa,
                        MaxPoolBand {
                            x: &x,
                            out: cell,
                            shape,
                        },
                    )
                })
                .expect("every cell runs");
                assert_eq!(
                    cut,
                    whole,
                    "{:?} {shape:?} {wanted} {participants}",
                    isa.level()
                );
            }
        }
        cases += 1;
    }
}

/// **Resize cut into row bands, the channels-last Transpose into pixel bands** equal the whole
/// kernels (which equal the S3 kernels above), for every element width and rank.
#[test]
fn cut_resizes_and_transposes_equal_the_whole_kernels() {
    let mut rng = Rng(0xc2_5e5e);
    for _ in 0..150 {
        let rank = rng.range(1, 4);
        let in_dims: Vec<u64> = (0..rank).map(|_| rng.range(1, 7) as u64).collect();
        let scales: Vec<f32> = (0..rank)
            .map(|_| [1.0_f32, 2.0, 3.0, 0.5, 1.5][rng.below(5)])
            .collect();
        let out_dims: Vec<u64> = in_dims
            .iter()
            .zip(&scales)
            .map(|(d, s)| ((*d as f64 * f64::from(*s)).floor() as u64).max(1))
            .collect();
        let width = [1_usize, 2, 4, 8][rng.below(4)];
        let count: u64 = in_dims.iter().product();
        let x: Vec<u8> = (0..count as usize * width)
            .map(|_| rng.next() as u8)
            .collect();
        let total = out_dims.iter().product::<u64>() as usize * width;
        let bits: Vec<u32> = scales.iter().map(|s| s.to_bits()).collect();
        let (xd, od) = (dims(&in_dims), dims(&out_dims));
        let mut whole = vec![0_u8; total];
        resize_nearest(&x, xd, &bits, width, &mut whole, od).unwrap();
        let (_, row_bytes) = resize_rows(od, width).expect("rows");
        for (wanted, participants) in cuts(&mut rng) {
            let grid = resize_grid(od, width, wanted).expect("a grid");
            let cut = run_cells(total, grid, participants, 0, &|cell, _| {
                let span = cell.span();
                let rows = span.start / row_bytes..span.end / row_bytes;
                let target = cell.plane_mut(0).ok_or(GraphKernelRefusal::Shortfall)?;
                resize_nearest_rows(&x, xd, &bits, width, target, od, rows)
            })
            .expect("every cell runs");
            assert_eq!(
                cut, whole,
                "{in_dims:?} × {scales:?} width {width} {wanted}"
            );
        }
    }
    for _ in 0..60 {
        let d = [
            rng.range(1, 2),
            rng.range(1, 7),
            rng.range(1, 19),
            rng.range(1, 19),
        ]
        .map(|v| v as u64);
        let count: u64 = d.iter().product();
        let x: Vec<u8> = (0..count * 4).map(|_| rng.next() as u8).collect();
        let mut whole = vec![0_u8; x.len()];
        transpose_to_channels_last(&x, dims(&d), &mut whole).unwrap();
        for (wanted, participants) in cuts(&mut rng) {
            let grid = transpose_grid(dims(&d), wanted).expect("a grid");
            let cut = run_cells(x.len(), grid, participants, 0, &|cell, _| {
                transpose_to_channels_last_band(&x, dims(&d), cell)
            })
            .expect("every cell runs");
            assert_eq!(cut, whole, "{d:?} {wanted} {participants}");
        }
    }
}

/// **A cell the kernel cannot write whole is refused, never written past.** A pointwise cell that
/// splits a block of four output channels, a direct cell that splits a block of eight or starts
/// inside a row, and a MaxPool cell that starts inside a row: each is
/// [`GraphKernelRefusal::Misaligned`].
#[test]
fn a_cell_that_splits_a_packed_block_or_a_row_is_refused() {
    let mut rng = Rng(3);
    let isa = Isa::detect();
    let pointwise = ConvCase {
        batch: 1,
        c: 3,
        h: 4,
        w: 4,
        m: 8,
        groups: 1,
        kernel: [1, 1],
        strides: [1, 1],
        pads: [0; 4],
        bias: true,
    };
    let data = conv_data(&mut rng, &pointwise, 0);
    let prepared = Prepared::of(&pointwise, &data);
    for plane_block in [1, 2, 3] {
        let grid = Grid::new(8, 64, plane_block, 64, 1).unwrap();
        let refused = run_cells(prepared.out_len, grid, 2, 0, &|cell, _| {
            pointwise_band(
                isa,
                PointwiseBand {
                    x: &prepared.x,
                    out: cell,
                    packed: &prepared.packed,
                    batch: 1,
                    channels: 3,
                    outputs: 8,
                    plane: 16,
                    has_bias: true,
                },
            )
        });
        assert_eq!(
            refused.err(),
            Some(GraphKernelRefusal::Misaligned),
            "a block of {plane_block} channels"
        );
    }
    let stem = ConvCase {
        c: 3,
        m: 16,
        h: 9,
        w: 9,
        kernel: [3, 3],
        strides: [1, 1],
        pads: [1; 4],
        ..pointwise
    };
    let data = conv_data(&mut rng, &stem, 0);
    let prepared = Prepared::of(&stem, &data);
    let shape = DirectShape {
        batch: 1,
        channels: 3,
        height: 9,
        width: 9,
        outputs: 16,
        groups: 1,
        kernel: [3, 3],
        strides: [1, 1],
        pads: [1, 1],
        out_height: 9,
        out_width: 9,
        has_bias: true,
    };
    let scratch = direct_scratch_bytes(3, [3, 3], [1, 1], 9).unwrap();
    for (plane_block, unit) in [(4, 9 * 4), (8, 4 * 4), (8, 10 * 4)] {
        let grid = Grid::new(16, 9 * 9 * 4, plane_block, unit, 3).unwrap();
        let refused = run_cells(prepared.out_len, grid, 2, scratch, &|cell, scratch| {
            direct_band(
                isa,
                DirectBand {
                    x: &prepared.x,
                    out: cell,
                    packed: &prepared.packed,
                    scratch,
                    shape,
                },
            )
        });
        assert_eq!(
            refused.err(),
            Some(GraphKernelRefusal::Misaligned),
            "block {plane_block}, unit {unit}"
        );
    }
    let pool = PoolShape {
        planes: 2,
        height: 6,
        width: 6,
        out_height: 3,
        out_width: 3,
        kernel: [2, 2],
        strides: [2, 2],
        pads: [0, 0],
    };
    let x = bytes(&values(&mut rng, 72, 0));
    let grid = Grid::new(2, 36, 1, 8, 2).unwrap();
    let refused = run_cells(72, grid, 2, 0, &|cell, _| {
        maxpool_band(
            isa,
            MaxPoolBand {
                x: &x,
                out: cell,
                shape: pool,
            },
        )
    });
    assert_eq!(
        refused.err(),
        Some(GraphKernelRefusal::Misaligned),
        "a MaxPool band inside a row"
    );
}

// ---- arbitrary grids: tile-aligned cuts are bit-identical, others are refused -------------------

/// Whether a grid cuts some cell's in-plane span off `unit`-byte tiles (a start off a unit, or an
/// end off a unit before the plane's end): the rule [`check_cut`] enforces, restated here.
fn cuts_off_tiles(grid: Grid, unit: usize) -> bool {
    let plane = grid.plane_bytes();
    (0..grid.cells()).any(|cell| {
        let span = grid.span_of(cell);
        !span.start.is_multiple_of(unit) || (!span.end.is_multiple_of(unit) && span.end != plane)
    })
}

/// An in-plane unit for a grid over a kernel whose tile is `tile` bytes: half the time whole tiles
/// (one to three), otherwise any whole number of `f32` up to three tiles (which may or may not
/// land on tiles).
fn random_unit(rng: &mut Rng, tile: usize) -> usize {
    if rng.below(2) == 0 {
        tile * rng.range(1, 3)
    } else {
        4 * rng.range(1, (3 * tile / 4).max(1))
    }
}

/// What [`arbitrary_grids_are_bit_identical_on_tiles_and_refused_off_them`] counted.
#[derive(Debug, Default)]
struct GridRuns {
    identical: usize,
    refused: usize,
}

impl GridRuns {
    /// One cut of a grid whose spans are (`off`) or are not off the kernel's tiles: off tiles it
    /// must be refused as misaligned and on tiles equal the whole kernel's bytes, NaN payloads and
    /// signs included.
    fn check(
        &mut self,
        off: bool,
        cut: Result<Vec<u8>, GraphKernelRefusal>,
        whole: &[u8],
        what: &str,
    ) {
        if off {
            assert_eq!(cut.err(), Some(GraphKernelRefusal::Misaligned), "{what}");
            self.refused += 1;
        } else {
            let cut = cut.unwrap_or_else(|r| panic!("{what}: refused {r:?}"));
            assert!(cut == whole, "{what}: bytes differ");
            self.identical += 1;
        }
    }
}

/// Random convolutions and MaxPools, each cut by `cuts` random grids — not the graph's own: any
/// plane block keeping the packed blocks whole, any band count, any in-plane unit — on 1 to 8
/// participants at every level.
fn arbitrary_grids(seed: u64, conv_cases: usize, pool_cases: usize, cuts: usize) -> GridRuns {
    let mut rng = Rng(seed);
    let mut runs = GridRuns::default();
    let mut cases = 0;
    while cases < conv_cases {
        let case = random_conv(&mut rng);
        let Some([ho, wo]) = case.out() else {
            continue;
        };
        if case.strides[1] > 2 {
            continue;
        }
        cases += 1;
        // Specials every seventh value: NaN payloads, signed zeros, infinities and subnormals.
        let specials = [0, 7][rng.below(2)];
        let data = conv_data(&mut rng, &case, specials);
        let prepared = Prepared::of(&case, &data);
        let planes = case.batch * case.m;
        let plane_bytes = ho * wo * 4;
        let shape = DirectShape {
            batch: case.batch,
            channels: case.c,
            height: case.h,
            width: case.w,
            outputs: case.m,
            groups: case.groups,
            kernel: case.kernel,
            strides: case.strides,
            pads: [case.pads[0], case.pads[1]],
            out_height: ho,
            out_width: wo,
            has_bias: case.bias,
        };
        for isa in levels() {
            let whole = conv_simd(isa, &case, &data).expect("a vector shape");
            for _ in 0..cuts {
                let participants = rng.range(1, 8);
                let bands = rng.range(1, 9);
                let (granule, tile) = if case.pointwise() {
                    let granule = if case.m.is_multiple_of(POINTWISE_BLOCK) {
                        POINTWISE_BLOCK
                    } else {
                        case.m
                    };
                    (granule, POINTWISE_UNIT_PIXELS * 4)
                } else {
                    let per_group = shape.per_group();
                    let granule = if per_group.is_multiple_of(shape.block()) {
                        shape.block()
                    } else {
                        per_group
                    };
                    (granule, direct_unit(isa, &shape).expect("a unit"))
                };
                let unit = random_unit(&mut rng, tile);
                let Ok(grid) =
                    Grid::new(planes, plane_bytes, granule * rng.range(1, 3), unit, bands)
                else {
                    continue;
                };
                let cut = if case.pointwise() {
                    run_cells(prepared.out_len, grid, participants, 0, &|cell, _| {
                        pointwise_band(
                            isa,
                            PointwiseBand {
                                x: &prepared.x,
                                out: cell,
                                packed: &prepared.packed,
                                batch: case.batch,
                                channels: case.c,
                                outputs: case.m,
                                plane: ho * wo,
                                has_bias: case.bias,
                            },
                        )
                    })
                } else {
                    let scratch =
                        direct_scratch_bytes(case.c / case.groups, case.kernel, case.strides, wo)
                            .expect("scratch");
                    run_cells(prepared.out_len, grid, participants, scratch, &|cell, s| {
                        direct_band(
                            isa,
                            DirectBand {
                                x: &prepared.x,
                                out: cell,
                                packed: &prepared.packed,
                                scratch: s,
                                shape,
                            },
                        )
                    })
                };
                runs.check(
                    cuts_off_tiles(grid, tile),
                    cut,
                    &whole,
                    &format!("{:?} {case:?} {grid:?} p{participants}", isa.level()),
                );
            }
        }
    }
    let mut pools = 0;
    while pools < pool_cases {
        let kernel = [rng.range(1, 3), rng.range(1, 3)];
        let pads = [rng.range(0, kernel[0] - 1), rng.range(0, kernel[1] - 1)];
        let strides = [rng.range(1, 3), rng.range(1, 2)];
        let (n, c, h, w) = (
            rng.range(1, 2),
            rng.range(1, 5),
            rng.range(1, 19),
            rng.range(1, 45),
        );
        let (Some(sh), Some(sw)) = (
            (h + 2 * pads[0]).checked_sub(kernel[0]),
            (w + 2 * pads[1]).checked_sub(kernel[1]),
        ) else {
            continue;
        };
        pools += 1;
        let shape = PoolShape {
            planes: n * c,
            height: h,
            width: w,
            out_height: sh / strides[0] + 1,
            out_width: sw / strides[1] + 1,
            kernel,
            strides,
            pads,
        };
        let x = bytes(&values(&mut rng, n * c * h * w, 5));
        let len = shape.planes * shape.out_height * shape.out_width * 4;
        for isa in levels() {
            let mut whole = vec![0_u8; len];
            maxpool(
                isa,
                MaxPool {
                    x: &x,
                    out: &mut whole,
                    shape,
                },
            )
            .expect("whole");
            for _ in 0..cuts {
                let participants = rng.range(1, 8);
                let tile = maxpool_unit(isa, &shape).expect("a unit");
                let unit = random_unit(&mut rng, tile);
                let Ok(grid) = Grid::new(
                    shape.planes,
                    shape.out_height * shape.out_width * 4,
                    rng.range(1, 4),
                    unit,
                    rng.range(1, 9),
                ) else {
                    continue;
                };
                let cut = run_cells(len, grid, participants, 0, &|cell, _| {
                    maxpool_band(
                        isa,
                        MaxPoolBand {
                            x: &x,
                            out: cell,
                            shape,
                        },
                    )
                });
                runs.check(
                    cuts_off_tiles(grid, tile),
                    cut,
                    &whole,
                    &format!("{:?} {shape:?} {grid:?} p{participants}", isa.level()),
                );
            }
        }
    }
    runs
}

/// **Any grid on the kernel's tiles gives the whole kernel's bytes; any other is refused** (critic
/// round 1). Grids chosen at random rather than by the graph's `*_grid` functions: a cut on whole
/// register tiles keeps every element on the code path it takes in one call over the whole output,
/// so even NaN payloads and signs match byte for byte; a cut inside a tile is refused as
/// [`GraphKernelRefusal::Misaligned`] instead of computing some elements on another path. Bounded
/// here; [`arbitrary_grids_long`] runs twenty times as many cases.
#[test]
fn arbitrary_grids_are_bit_identical_on_tiles_and_refused_off_them() {
    let runs = arbitrary_grids(0x00de_adbe_efc2, 400, 200, 4);
    eprintln!("arbitrary grids: {runs:?}");
    assert!(runs.identical > 3_000, "{runs:?}");
    assert!(runs.refused > 1_000, "{runs:?}");
}

/// The long run of [`arbitrary_grids_are_bit_identical_on_tiles_and_refused_off_them`].
#[test]
#[ignore = "long: about twenty times the bounded run"]
fn arbitrary_grids_long() {
    let runs = arbitrary_grids(0x00c2_10e9, 8000, 4000, 4);
    eprintln!("arbitrary grids (long): {runs:?}");
    assert!(runs.identical > 60_000, "{runs:?}");
    assert!(runs.refused > 20_000, "{runs:?}");
}

/// The production grid builders over a sweep of shapes (ported from CG2 critic round 2): every
/// elementwise byte length up to `floats` floats at 1 to 64 cells, convolutions (pointwise, direct
/// 3 × 3 at strides 1 and 2, 2 × 2 at strides 2 × 1) through the actual band kernels, and MaxPool,
/// at every level; no cell is ever `Misaligned` or otherwise refused. Returns the cuts checked.
fn production_grids_sweep(floats: usize, heights: &[usize], widths: &[usize]) -> usize {
    let mut rng = Rng(0x5eed);
    let mut checked = 0_usize;
    for count in 0..floats {
        let bytes = count * 4;
        for wanted in 1..=64 {
            let Some(grid) = elementwise_grid(bytes, wanted) else {
                continue;
            };
            for cell in 0..grid.cells() {
                check_cut(&grid.span_of(cell), ELEMENTWISE_UNIT, bytes)
                    .unwrap_or_else(|e| panic!("elementwise {bytes} {wanted} {cell}: {e:?}"));
                checked += 1;
            }
        }
    }
    let wanted_all: Vec<usize> = (1..=24).chain([31, 32, 33, 64, 100]).collect();
    for isa in levels() {
        for &(kernel, strides, pads) in &[
            ([1, 1], [1, 1], [0; 4]),
            ([3, 3], [1, 1], [1; 4]),
            ([3, 3], [2, 2], [1; 4]),
            ([2, 2], [2, 1], [0; 4]),
        ] {
            for (c, m, groups) in [
                (3, 16, 1),
                (4, 6, 1),
                (8, 8, 8),
                (16, 24, 2),
                (2, 5, 1),
                (16, 9, 1),
            ] {
                for &h in heights {
                    for &w in widths {
                        for batch in [1, 2] {
                            let case = ConvCase {
                                batch,
                                c,
                                h,
                                w,
                                m,
                                groups,
                                kernel,
                                strides,
                                pads,
                                bias: true,
                            };
                            if case.out().is_none() {
                                continue;
                            }
                            let data = conv_data(&mut rng, &case, 0);
                            for wanted in wanted_all.iter().copied().filter(|_| rng.below(3) == 0) {
                                if let Err(e) = conv_banded(isa, &case, &data, wanted, 1) {
                                    panic!("{:?} {case:?} wanted {wanted}: {e:?}", isa.level());
                                }
                                checked += 1;
                            }
                        }
                    }
                }
            }
        }
        for (kernel, strides, pads) in [
            ([2_usize, 2], [2_usize, 2], [0_usize, 0]),
            ([3, 3], [1, 1], [1, 1]),
            ([3, 3], [2, 2], [1, 1]),
            ([3, 2], [3, 1], [0, 0]),
        ] {
            for planes in [1_usize, 3, 8] {
                for &h in heights {
                    for &w in widths {
                        let (Some(sh), Some(sw)) = (
                            (h + 2 * pads[0]).checked_sub(kernel[0]),
                            (w + 2 * pads[1]).checked_sub(kernel[1]),
                        ) else {
                            continue;
                        };
                        let shape = PoolShape {
                            planes,
                            height: h,
                            width: w,
                            out_height: sh / strides[0] + 1,
                            out_width: sw / strides[1] + 1,
                            kernel,
                            strides,
                            pads,
                        };
                        let x = bytes(&values(&mut rng, planes * h * w, 0));
                        let len = shape.planes * shape.out_height * shape.out_width * 4;
                        for &wanted in &wanted_all {
                            let grid = maxpool_grid(isa, &shape, wanted).expect("a grid");
                            run_cells(len, grid, 1, 0, &|cell, _| {
                                maxpool_band(
                                    isa,
                                    MaxPoolBand {
                                        x: &x,
                                        out: cell,
                                        shape,
                                    },
                                )
                            })
                            .unwrap_or_else(|e| {
                                panic!("{:?} {shape:?} {wanted}: {e:?}", isa.level())
                            });
                            checked += 1;
                        }
                    }
                }
            }
        }
    }
    checked
}

/// **The production grids never cut a kernel tile** (CG2 critic round 2's sweep, bounded): every
/// elementwise length up to 600 floats, and convolutions and MaxPool at a set of small and
/// tile-boundary sizes. `production_grids_never_misaligned_long` is the review's whole sweep.
///
/// **Mutation.** Let the elementwise grid cut at any float, or the band builders at any row of a
/// tile: a cell is refused as `Misaligned`.
#[test]
fn production_grids_never_misaligned() {
    let checked = production_grids_sweep(600, &[1, 3, 9, 17], &[1, 8, 9, 17, 64, 65]);
    eprintln!("production grids: {checked} cuts checked");
    assert!(checked > 10_000, "{checked}");
}

/// The review's whole sweep (4,100 floats; heights to 33, widths to 129).
#[test]
#[ignore = "the long sweep; run with --ignored"]
fn production_grids_never_misaligned_long() {
    let checked = production_grids_sweep(
        4_100,
        &[1, 2, 3, 5, 7, 9, 17, 33],
        &[1, 2, 3, 7, 8, 9, 15, 16, 17, 31, 33, 63, 64, 65, 80, 129],
    );
    eprintln!("production grids, long: {checked} cuts checked");
}

/// Diagnostic (ignored): single-thread pointwise throughput of the shapes the Supertonic estimator runs.
/// `cargo test -p tenta-backend-cpu --release bench_pointwise -- --ignored --nocapture`
#[test]
#[ignore = "diagnostic timing"]
fn bench_pointwise() {
    for (c, m, w) in [
        (512_usize, 2048_usize, 320_usize),
        (2048, 512, 320),
        (256, 256, 640),
    ] {
        let case = ConvCase {
            batch: 1,
            c,
            h: 1,
            w,
            m,
            groups: 1,
            kernel: [1, 1],
            strides: [1, 1],
            pads: [0; 4],
            bias: true,
        };
        let data = ConvData {
            x: (0..c * w)
                .map(|i| ((i * 7919) % 1000) as f32 * 0.001 - 0.5)
                .collect(),
            w: (0..m * c)
                .map(|i| ((i * 104_729) % 1000) as f32 * 0.001 - 0.5)
                .collect(),
            b: Some((0..m).map(|i| i as f32 * 0.01).collect()),
        };
        let prepared = Prepared::of(&case, &data);
        let mut out = vec![0_u8; prepared.out_len];
        prepared.run(Isa::configured(), &case, &mut out);
        let started = std::time::Instant::now();
        let rounds = 20;
        for _ in 0..rounds {
            prepared.run(Isa::configured(), &case, &mut out);
        }
        let seconds = started.elapsed().as_secs_f64() / f64::from(rounds);
        let macs = (c * m * w) as f64;
        eprintln!(
            "pointwise c={c} m={m} px={w}: {:.2} ms, {:.2} GMAC/s ({:.2} MAC/ns)",
            seconds * 1e3,
            macs / seconds / 1e9,
            macs / seconds / 1e9
        );
    }
}

/// **The linear Resize of `[N, C, H, W]` is the scalar definition, plane by plane** (ADR-0045 amendment of 2026-12-01):
/// every element against a restatement that computes its half-pixel coordinate, its two rows and their sum itself, bit
/// for bit, the special values among the inputs; a shape that is not four axes is not computed.
/// **Mutations caught:** a plane read from another plane's bytes; the rows and the columns exchanged; the scale of the
/// wrong axis; a fused multiply-add.
#[test]
fn the_linear_resize_is_the_definition_plane_by_plane() {
    let mut rng = Rng(0x11EA_4E51);
    let tap = |i: u64, extent: u64, scale: f32| -> (usize, usize, f32, f32) {
        let c = ((i as f64 + 0.5) / f64::from(scale) - 0.5).clamp(0.0, (extent - 1) as f64);
        let first = c.floor();
        let t = c - first;
        if t == 0.0 {
            (first as usize, first as usize, 0.5, 0.5)
        } else {
            (
                first as usize,
                first as usize + 1,
                (1.0 - t) as f32,
                t as f32,
            )
        }
    };
    for (in_dims, scales) in [
        ([2_u64, 3, 3, 5], [1.0_f32, 1.0, 2.0, 2.0]),
        ([1, 2, 4, 3], [1.0, 1.0, 1.5, 2.5]),
        ([3, 1, 6, 6], [1.0, 1.0, 0.5, 3.0]),
        ([1, 4, 1, 7], [1.0, 1.0, 4.0, 1.0]),
    ] {
        let out_dims: Vec<u64> = in_dims
            .iter()
            .zip(&scales)
            .map(|(d, s)| (*d as f64 * f64::from(*s)).floor() as u64)
            .collect();
        let count: u64 = in_dims.iter().product();
        let x = values(&mut rng, count as usize, 8);
        let bytes: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
        let bits: Vec<u32> = scales.iter().map(|s| s.to_bits()).collect();
        let total: u64 = out_dims.iter().product();
        let mut out = vec![0xA5_u8; total as usize * 4];
        assert!(kernels::resize_linear_f32(
            &bytes,
            dims(&in_dims),
            &bits,
            &mut out,
            dims(&out_dims)
        ));
        let (h, w) = (in_dims[2] as usize, in_dims[3] as usize);
        let mut expected = Vec::with_capacity(total as usize);
        for plane in 0..(in_dims[0] * in_dims[1]) as usize {
            let at = |row: usize, column: usize| x[plane * h * w + row * w + column];
            for i in 0..out_dims[2] {
                let (r0, r1, wy0, wy1) = tap(i, in_dims[2], scales[2]);
                for j in 0..out_dims[3] {
                    let (c0, c1, wx0, wx1) = tap(j, in_dims[3], scales[3]);
                    let upper: f32 = at(r0, c0) * wx0 + at(r0, c1) * wx1;
                    let lower: f32 = at(r1, c0) * wx0 + at(r1, c1) * wx1;
                    expected.push(upper * wy0 + lower * wy1);
                }
            }
        }
        let actual: Vec<f32> = out
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect();
        assert_eq!(actual.len(), expected.len());
        for (index, (a, e)) in actual.iter().zip(&expected).enumerate() {
            assert!(
                a.to_bits() == e.to_bits() || (a.is_nan() && e.is_nan()),
                "{in_dims:?} x {scales:?} element {index}: {a:?} against {e:?}"
            );
        }
    }
    // three axes are no plane of a batch
    let mut out = vec![0_u8; 2 * 4 * 4 * 4];
    assert!(!kernels::resize_linear_f32(
        &[0_u8; 2 * 2 * 2 * 4],
        dims(&[2, 2, 2]),
        &[1.0_f32.to_bits(), 2.0_f32.to_bits(), 2.0_f32.to_bits()],
        &mut out,
        dims(&[2, 4, 4])
    ));
}
