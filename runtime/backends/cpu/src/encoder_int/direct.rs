// =============================================================================
// File: direct.rs
// Description: The integer product of a few activation rows (a decode step, a short chunk) against row-major K-quant planes read straight from their packed blocks: each weight block is unpacked into a register-sized array once and dotted with every row, with no tile re-laid in memory.
// Example: isa.dispatch(DirectRows { format, plane, first_row, count, steps, step_bytes, x, answers: &mut answers })?;
// =============================================================================

//! **Same bits as the tiled path.** The integers of a block are the tiled path's (the codes, the sub-block scales and minima, the byte dots summed exactly in `i32`), and the
//! float steps are its own: `scale * (d * isum - dmin * msum)` for `Q4_K`, `scale * (d * (isum - 32 * offset))` for `Q6_K`, blocks added in ascending order from `0.0`, never
//! fused. Which path serves a call is a function of the number of activation rows alone; the tests hold the two to the same bits.
//!
//! **Why it is faster for few rows.** The tiled path unpacks a tile of weight rows into a heap array of codes and re-lays it for the output-lane microkernel, which pays off when
//! many activation rows share the tile. A decode step has one to a few; the unpack and the re-lay then cost more than the dots. Here a block is unpacked into a 256-byte stack
//! array (the compiler turns the nibble and bit operations into vector instructions) and used for every row at once.

// the token index reads the activations' codes, sums and scales and the running totals alike
#![allow(clippy::needless_range_loop)]
// no vector arm runs on another architecture (`TileBody::direct` refuses it there)
#![cfg_attr(
    not(any(target_arch = "x86_64", target_arch = "aarch64")),
    allow(dead_code)
)]

#[cfg(target_arch = "x86_64")]
use super::ByteDot;
use super::{Activations, IntFormat, half, invalid, scale_and_minimum};
use std::io;
use tenta_cpu_simd::SimdKernel;

/// The most activation rows the direct path serves.
pub(super) const DIRECT_MAX_ROWS: usize = 32;

/// **The most activation rows `TileBody::Auto` gives the direct body, a table keyed by target architecture** (a row's bits are
/// the same through either body: `dense_engine`'s `the_direct_and_the_tiled_integer_bodies_give_a_row_the_same_bits` holds every
/// body to one answer at 1 to 32 rows on every kernel set, so the choice moves no bit).
///
/// - `x86_64`: 6, measured on the Ryzen 9 7950X (Zen 4, AVX-512 with VNNI) only (the same diagnostic, direct over tiled for
///   `Q4_K` / `Q6_K` in five runs, 7 rows in three of them: 0.83-0.87 / 0.87-0.97 at 6 rows, 0.94-1.04 / 0.94-0.98 at 7,
///   0.97-1.04 / 1.02-1.09 at 8, 1.30-1.35 / 1.41-1.47 at 12, 2.02-2.15 / 2.01-2.10 at 32;
///   `evidence/TF-P02-104/cpu-direct-rows-x86-20261126.md`). An AVX2-only core is unmeasured.
/// - `aarch64`: 8, measured on the GB10's Cortex-X925 only (`dense_engine`'s `direct_and_tiled_timing`, a 4,096 x 4,096 plane,
///   direct over tiled for `Q4_K` / `Q6_K` in two runs: 0.80-0.86 / 0.86-0.94 at 8 rows, 1.03-1.09 / 1.17-1.23 at 12, 1.87 /
///   1.88-2.04 at 32; `evidence/TF-P02-104/cpu-neon-direct-rows-gb10-20261126.md`). The Apple M-series CPU is unmeasured.
const DIRECT_AUTO_ROWS_BY_ARCH: &[(&str, usize)] = &[("x86_64", 6), ("aarch64", 8)];

/// This target's row of [`DIRECT_AUTO_ROWS_BY_ARCH`]; zero (the direct body never chosen) on an architecture it does not list.
pub(super) const DIRECT_AUTO_ROWS: usize = {
    let mut index = 0;
    let mut rows = 0;
    while index < DIRECT_AUTO_ROWS_BY_ARCH.len() {
        let (arch, at) = DIRECT_AUTO_ROWS_BY_ARCH[index];
        if const_eq(arch, std::env::consts::ARCH) {
            rows = at;
        }
        index += 1;
    }
    rows
};

const fn const_eq(a: &str, b: &str) -> bool {
    let (a, b) = (a.as_bytes(), b.as_bytes());
    if a.len() != b.len() {
        return false;
    }
    let mut index = 0;
    while index < a.len() {
        if a[index] != b[index] {
            return false;
        }
        index += 1;
    }
    true
}

/// One tile of weight rows against every activation row, for a K-quant format (`Q4` or `Q6`) in row-major blocks.
pub(super) struct DirectRows<'a> {
    pub(super) format: IntFormat,
    /// The whole plane: row `r`, step `s` is at `(r * steps + s) * step_bytes`.
    pub(super) plane: &'a [u8],
    pub(super) first_row: usize,
    pub(super) count: usize,
    pub(super) steps: usize,
    pub(super) step_bytes: usize,
    pub(super) x: &'a Activations,
    /// `answers[row * count + output]`.
    pub(super) answers: &'a mut [f32],
}

/// The codes of a `Q4_K` block: the low nibbles of each 32 bytes, then the high ones (sub-blocks `2g` and `2g + 1` of group `g`).
#[inline(always)]
fn codes_q4(qs: &[u8; 128], codes: &mut [i8; 256]) {
    for group in 0..4 {
        let source: &[u8; 32] = qs[group * 32..group * 32 + 32]
            .first_chunk()
            .unwrap_or(&[0; 32]);
        let (low, high) = codes[group * 64..group * 64 + 64].split_at_mut(32);
        for lane in 0..32 {
            low[lane] = (source[lane] & 0x0f) as i8;
            high[lane] = (source[lane] >> 4) as i8;
        }
    }
}

/// The codes of a `Q6_K` block, unsigned 0..63 (the value plus 32).
#[inline(always)]
fn codes_q6(block: &[u8], codes: &mut [i8; 256]) {
    let (low, high) = (&block[0..128], &block[128..192]);
    for half_index in 0..2 {
        for lane in 0..32 {
            let (ql, ql2, qh) = (
                low[half_index * 64 + lane],
                low[half_index * 64 + lane + 32],
                high[half_index * 32 + lane],
            );
            let base = half_index * 128;
            codes[base + lane] = ((ql & 0x0f) | ((qh & 3) << 4)) as i8;
            codes[base + lane + 32] = ((ql2 & 0x0f) | (((qh >> 2) & 3) << 4)) as i8;
            codes[base + lane + 64] = ((ql >> 4) | (((qh >> 4) & 3) << 4)) as i8;
            codes[base + lane + 96] = ((ql2 >> 4) | (((qh >> 6) & 3) << 4)) as i8;
        }
    }
}

/// The 32 codes at `at`.
#[inline(always)]
fn chunk(codes: &[i8; 256], at: usize) -> &[i8; 32] {
    codes[at..at + 32].first_chunk::<32>().unwrap_or(&[0; 32])
}

/// **A level's exact integer block sum**: `Σ low · (codes[0..16] · q[0..16]) + high · (codes[16..32] · q[16..32])` over a block's
/// 32-byte chunks, accumulated in `i32` lanes and summed once a block. Integer sums do not depend on their grouping, so every level's
/// value is the same integer and the float steps after it are one code path.
trait DirectDot: Copy {
    type Acc: Copy;
    fn zero(self) -> Self::Acc;
    fn add_scaled(
        self,
        acc: Self::Acc,
        codes: &[i8; 32],
        q: &[i8; 32],
        low: i32,
        high: i32,
    ) -> Self::Acc;
    fn sum(self, acc: Self::Acc) -> i32;
}

/// x86: `VPMADDUBSW` (AVX2) or `VPDPBUSD` (`AVX512_VNNI`) over the codes as unsigned bytes (0..63, so no pair saturates `i16`).
#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy)]
struct X86<B>(B);

#[cfg(target_arch = "x86_64")]
impl<B: ByteDot> DirectDot for X86<B> {
    type Acc = tenta_cpu_simd::x86::I32x8;
    #[inline(always)]
    fn zero(self) -> Self::Acc {
        self.0.lanes().i32x8_splat(0)
    }
    #[inline(always)]
    fn add_scaled(
        self,
        acc: Self::Acc,
        codes: &[i8; 32],
        q: &[i8; 32],
        low: i32,
        high: i32,
    ) -> Self::Acc {
        let lanes = self.0.lanes();
        acc + self
            .0
            .dot_scaled(lanes.u8x32_load_bits(codes), lanes.i8x32_load(q), low, high)
    }
    #[inline(always)]
    fn sum(self, acc: Self::Acc) -> i32 {
        acc.horizontal_sum()
    }
}

/// aarch64: the byte dot by four-byte groups (`SDOT` where the CPU has it, the widening multiply otherwise), each half's
/// four lanes scaled by one `MUL`.
#[cfg(target_arch = "aarch64")]
#[derive(Clone, Copy)]
struct Arm<B>(B);

#[cfg(target_arch = "aarch64")]
impl<B: tenta_cpu_simd::neon::ByteDot> DirectDot for Arm<B> {
    type Acc = tenta_cpu_simd::neon::I32x4;
    #[inline(always)]
    fn zero(self) -> Self::Acc {
        self.0.i32x4_splat(0)
    }
    #[inline(always)]
    fn add_scaled(
        self,
        acc: Self::Acc,
        codes: &[i8; 32],
        q: &[i8; 32],
        low: i32,
        high: i32,
    ) -> Self::Acc {
        let zero = self.0.i32x4_splat(0);
        let (c, x) = (codes.as_chunks::<16>().0, q.as_chunks::<16>().0);
        let first = self
            .0
            .dot_acc(zero, self.0.i8x16_load(&c[0]), self.0.i8x16_load(&x[0]));
        let second = self
            .0
            .dot_acc(zero, self.0.i8x16_load(&c[1]), self.0.i8x16_load(&x[1]));
        acc + first.mul_lo(self.0.i32x4_splat(low)) + second.mul_lo(self.0.i32x4_splat(high))
    }
    #[inline(always)]
    fn sum(self, acc: Self::Acc) -> i32 {
        acc.horizontal_sum()
    }
}

impl DirectRows<'_> {
    #[inline(always)]
    fn run(self, lanes: impl DirectDot) -> io::Result<()> {
        let tokens = self.x.rows;
        let columns = self.x.columns;
        let blocks_per_row = columns / 256;
        for output in 0..self.count {
            let start = (self.first_row + output) * self.steps * self.step_bytes;
            let row_bytes = self
                .plane
                .get(start..start + self.steps * self.step_bytes)
                .ok_or_else(|| invalid("CPU resident block extent"))?;
            let mut totals = [0.0_f32; DIRECT_MAX_ROWS];
            for (step, block) in row_bytes.chunks_exact(self.step_bytes).enumerate() {
                let mut codes = [0_i8; 256];
                if self.format == IntFormat::Q6 {
                    let d = half(block, 208);
                    if !d.is_finite() {
                        return Err(invalid("CPU K-quant scale is nonfinite"));
                    }
                    codes_q6(block, &mut codes);
                    let mut sc = [0_i32; 16];
                    for (slot, &scale) in sc.iter_mut().zip(&block[192..208]) {
                        *slot = i32::from(scale as i8);
                    }
                    for token in 0..tokens {
                        let base = token * columns + step * 256;
                        let q: &[i8; 256] = self.x.q[base..base + 256]
                            .first_chunk()
                            .unwrap_or(&[0; 256]);
                        let sums: &[i32; 16] = self.x.sums[base / 16..base / 16 + 16]
                            .first_chunk()
                            .unwrap_or(&[0; 16]);
                        let mut acc = lanes.zero();
                        let mut offset = 0_i32;
                        for pair in 0..8 {
                            let (a, b) = (sc[2 * pair], sc[2 * pair + 1]);
                            acc = lanes.add_scaled(
                                acc,
                                chunk(&codes, pair * 32),
                                q[pair * 32..pair * 32 + 32]
                                    .first_chunk::<32>()
                                    .unwrap_or(&[0; 32]),
                                a,
                                b,
                            );
                            offset += a * sums[2 * pair] + b * sums[2 * pair + 1];
                        }
                        let scale = self.x.scale[token * blocks_per_row + step];
                        totals[token] += scale * (d * (lanes.sum(acc) - 32 * offset) as f32);
                    }
                } else {
                    let (d, dmin) = (half(block, 0), half(block, 2));
                    if !d.is_finite() || !dmin.is_finite() {
                        return Err(invalid("CPU K-quant scale is nonfinite"));
                    }
                    let packed: &[u8; 12] = block[4..16].first_chunk().unwrap_or(&[0; 12]);
                    let qs: &[u8; 128] = block[16..144].first_chunk().unwrap_or(&[0; 128]);
                    codes_q4(qs, &mut codes);
                    let (mut sc, mut mn) = ([0_i32; 8], [0_i32; 8]);
                    for sub in 0..8 {
                        let (s, m) = scale_and_minimum(packed, sub);
                        sc[sub] = i32::from(s);
                        mn[sub] = i32::from(m);
                    }
                    for token in 0..tokens {
                        let base = token * columns + step * 256;
                        let q: &[i8; 256] = self.x.q[base..base + 256]
                            .first_chunk()
                            .unwrap_or(&[0; 256]);
                        let sums: &[i32; 16] = self.x.sums[base / 16..base / 16 + 16]
                            .first_chunk()
                            .unwrap_or(&[0; 16]);
                        let mut acc = lanes.zero();
                        let mut msum = 0_i32;
                        for sub in 0..8 {
                            acc = lanes.add_scaled(
                                acc,
                                chunk(&codes, sub * 32),
                                q[sub * 32..sub * 32 + 32]
                                    .first_chunk::<32>()
                                    .unwrap_or(&[0; 32]),
                                sc[sub],
                                sc[sub],
                            );
                            msum += mn[sub] * (sums[2 * sub] + sums[2 * sub + 1]);
                        }
                        let scale = self.x.scale[token * blocks_per_row + step];
                        totals[token] += scale * (d * lanes.sum(acc) as f32 - dmin * msum as f32);
                    }
                }
            }
            for token in 0..tokens {
                self.answers[token * self.count + output] = totals[token];
            }
        }
        Ok(())
    }
}

impl SimdKernel for DirectRows<'_> {
    type Output = io::Result<()>;

    fn scalar(self) -> Self::Output {
        Err(invalid("the direct integer product needs a vector level"))
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn avx2(self, token: tenta_cpu_simd::Avx2) -> Self::Output {
        self.run(X86(token))
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn avx512_vnni(self, token: tenta_cpu_simd::Avx512Vnni) -> Self::Output {
        self.run(X86(token))
    }

    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    fn neon(self, token: tenta_cpu_simd::Neon) -> Self::Output {
        self.run(Arm(token))
    }

    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    fn neon_dot(self, token: tenta_cpu_simd::NeonDot) -> Self::Output {
        self.run(Arm(token))
    }
}
