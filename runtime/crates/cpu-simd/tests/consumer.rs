// =============================================================================
// File: consumer.rs
// Description: A consumer crate's view of the API, under `forbid(unsafe_code)`: a small bit-exact pointwise kernel (out[m][p] = ((+0 + w[m][0]·x[0][p]) + w[m][1]·x[1][p]) + … + b[m]) written once per level, run at every level this machine has and on 1, 2, 3 and 8 participants, and compared bit for bit with its scalar body.
// Example: cargo test -p tenta-cpu-simd --test consumer
// =============================================================================
#![forbid(unsafe_code)]
// The contract is written `acc = acc + x·w` (S3-1); `+=` is the same operation, kept in the
// contract's spelling.
#![allow(clippy::assign_op_pattern)]

use tenta_cpu_simd::pool::{LoadSignal, PoolConfig};
#[cfg(target_arch = "x86_64")]
use tenta_cpu_simd::{Avx2, Avx512};
use tenta_cpu_simd::{Isa, SimdKernel, SimdLevel, WorkerPool};

/// One row band of the pointwise product: output channels `m`, all pixels.
struct Pointwise<'a> {
    weights: &'a [f32], // [m][c]
    bias: &'a [f32],    // [m]
    input: &'a [f32],   // [c][p]
    channels: usize,
    pixels: usize,
    out: &'a mut [f32], // [m][p] for the band's channels
    first_m: usize,
}

impl Pointwise<'_> {
    /// The contract order for one element. The scalar body and the reference of this test.
    fn element(&self, m: usize, p: usize) -> f32 {
        let mut acc = 0.0_f32;
        for c in 0..self.channels {
            acc = acc + self.weights[m * self.channels + c] * self.input[c * self.pixels + p];
        }
        acc + self.bias[m]
    }
}

impl SimdKernel for Pointwise<'_> {
    type Output = ();

    fn scalar(self) {
        let rows = self.out.len() / self.pixels;
        for row in 0..rows {
            for p in 0..self.pixels {
                let value = self.element(self.first_m + row, p);
                self.out[row * self.pixels + p] = value;
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn avx2(self, t: Avx2) {
        let rows = self.out.len() / self.pixels;
        for row in 0..rows {
            let m = self.first_m + row;
            let mut p = 0;
            while p < self.pixels {
                let width = (self.pixels - p).min(8);
                let mut acc = t.f32x8_splat(0.0);
                for c in 0..self.channels {
                    let w = t.f32x8_splat(self.weights[m * self.channels + c]);
                    let start = c * self.pixels + p;
                    let x = t.f32x8_load_partial(&self.input[start..start + width]);
                    acc = acc + w * x;
                }
                acc = acc + t.f32x8_splat(self.bias[m]);
                let start = row * self.pixels + p;
                acc.store_partial(&mut self.out[start..start + width]);
                p += width;
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn avx512(self, t: Avx512) {
        let rows = self.out.len() / self.pixels;
        for row in 0..rows {
            let m = self.first_m + row;
            let mut p = 0;
            while p < self.pixels {
                let width = (self.pixels - p).min(16);
                let mut acc = t.f32x16_splat(0.0);
                for c in 0..self.channels {
                    let w = t.f32x16_splat(self.weights[m * self.channels + c]);
                    let start = c * self.pixels + p;
                    let x = t.f32x16_load_partial(&self.input[start..start + width]);
                    acc = acc + w * x;
                }
                acc = acc + t.f32x16_splat(self.bias[m]);
                let start = row * self.pixels + p;
                acc.store_partial(&mut self.out[start..start + width]);
                p += width;
            }
        }
    }
}

/// SplitMix64, so the inputs are reproducible without a dependency.
fn splitmix(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Mostly ordinary values, with the edge cases a bit-exact contract must keep: subnormals, signed
/// zeros, infinities and NaN.
fn values(n: usize, seed: u64, specials: bool) -> Vec<f32> {
    let mut state = seed;
    (0..n)
        .map(|i| match if specials { i % 41 } else { 40 } {
            0 => f32::from_bits(0x0000_0003), // subnormal
            1 => -0.0,
            7 => f32::MIN_POSITIVE * 0.5, // subnormal
            19 if seed.is_multiple_of(3) => f32::INFINITY,
            29 if seed.is_multiple_of(5) => f32::NAN,
            _ => {
                let bits = splitmix(&mut state);
                ((bits >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 8.0
            }
        })
        .collect()
}

struct Case {
    out_channels: usize,
    channels: usize,
    pixels: usize,
    weights: Vec<f32>,
    bias: Vec<f32>,
    input: Vec<f32>,
}

impl Case {
    fn new(out_channels: usize, channels: usize, pixels: usize, seed: u64, specials: bool) -> Case {
        Case {
            out_channels,
            channels,
            pixels,
            weights: values(out_channels * channels, seed, specials),
            bias: values(out_channels, seed ^ 0xb1a5, specials),
            input: values(channels * pixels, seed ^ 0x1234, specials),
        }
    }

    /// Runs the kernel at `isa`, split into one task per output channel over `participants`.
    fn run(&self, isa: Isa, pool: &WorkerPool, participants: usize) -> Vec<u32> {
        let mut out = vec![0.0_f32; self.out_channels * self.pixels];
        let mut lease = pool.lease(participants);
        let rows: Vec<std::sync::Mutex<&mut [f32]>> = out
            .chunks_mut(self.pixels)
            .map(std::sync::Mutex::new)
            .collect();
        lease.run(self.out_channels, &|m| {
            let mut row = rows[m].lock().unwrap();
            isa.dispatch(Pointwise {
                weights: &self.weights,
                bias: &self.bias,
                input: &self.input,
                channels: self.channels,
                pixels: self.pixels,
                out: &mut row[..],
                first_m: m,
            });
        });
        drop(rows);
        out.iter().map(|v| v.to_bits()).collect()
    }

    fn reference(&self) -> Vec<u32> {
        let mut out = vec![0_u32; self.out_channels * self.pixels];
        let probe = Pointwise {
            weights: &self.weights,
            bias: &self.bias,
            input: &self.input,
            channels: self.channels,
            pixels: self.pixels,
            out: &mut [],
            first_m: 0,
        };
        for m in 0..self.out_channels {
            for p in 0..self.pixels {
                out[m * self.pixels + p] = probe.element(m, p).to_bits();
            }
        }
        out
    }
}

fn test_pool() -> WorkerPool {
    WorkerPool::new(PoolConfig {
        workers: Some(8),
        load: LoadSignal::Ignore,
        ..PoolConfig::default()
    })
}

#[test]
fn every_level_and_every_participant_count_is_bit_identical_to_scalar() {
    let pool = test_pool();
    let detected = Isa::detect();
    let levels: Vec<SimdLevel> = detected.available_levels().collect();
    assert_eq!(levels[0], SimdLevel::Scalar);
    for (index, (m, c, p)) in [
        (1, 1, 1),
        (4, 3, 17),
        (16, 27, 33),
        (24, 64, 160),
        (3, 5, 15),
    ]
    .into_iter()
    .enumerate()
    {
        let case = Case::new(m, c, p, index as u64 * 7 + 1, true);
        let expected = case.reference();
        for level in &levels {
            let isa = detected.restricted_to(*level).unwrap();
            for participants in [1, 2, 3, 8] {
                let got = case.run(isa, &pool, participants);
                assert_eq!(got, expected, "{m}x{c}x{p} at {level:?} on {participants}");
            }
        }
    }
}

#[test]
fn a_fused_multiply_add_would_be_caught() {
    // The mutant the readiness packet names: FMA for mul + add. On inputs like these the fused
    // result differs in its last bits, so a kernel that fused would fail the test above.
    let case = Case::new(4, 64, 64, 2, false);
    let expected = case.reference();
    let mut fused = Vec::with_capacity(expected.len());
    for m in 0..case.out_channels {
        for p in 0..case.pixels {
            let mut acc = 0.0_f32;
            for c in 0..case.channels {
                acc = case.weights[m * case.channels + c]
                    .mul_add(case.input[c * case.pixels + p], acc);
            }
            fused.push((acc + case.bias[m]).to_bits());
        }
    }
    assert_ne!(fused, expected);
}

#[test]
fn a_swapped_reduction_order_would_be_caught() {
    // The second mutant: the channel sum taken in reverse order.
    // No NaN or infinity here: they would make every order agree.
    let case = Case::new(4, 64, 64, 2, false);
    let expected = case.reference();
    let mut reversed = Vec::with_capacity(expected.len());
    for m in 0..case.out_channels {
        for p in 0..case.pixels {
            let mut acc = 0.0_f32;
            for c in (0..case.channels).rev() {
                acc = acc + case.weights[m * case.channels + c] * case.input[c * case.pixels + p];
            }
            reversed.push((acc + case.bias[m]).to_bits());
        }
    }
    assert_ne!(reversed, expected);
}
