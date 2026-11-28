// =============================================================================
// File: encoder_gemm.rs
// Description: The x86 microkernel of the CPU encoder's integer products (ADR-0050 amendment of 2026-11-03): eight weight rows (outputs) interleaved four bytes at a time, four activation rows at a time, the accumulators holding one OUTPUT a lane, so no sum across lanes exists and the per-block `f32` epilogue is one vector expression across eight outputs. Every output's value is the scalar reference's, bit for bit (`block_dot` summed in ascending block order).
// Example: let packed = Packed::new(format, &codes, &metas, count, steps); gemm_tile(token, &packed, x, row0, row1, count, answers);
// =============================================================================

//! **Layout.** A group is eight consecutive outputs. For every block (`step`), 32-value sub-block (`sub`) and four-byte group
//! (`kg`), one 32-byte vector holds the four bytes of each of the eight outputs, so one `VPMADDUBSW` against an activation
//! group broadcast to all lanes answers eight outputs' four-product sums, each in its own lane.
//!
//! **Integers.** The 16-bit pair sums of the byte products are added across the four-byte groups that cannot overflow 16 bits
//! (the codes are at most 15, 31 and 63 for `Q4_K`, `Q5_K` and `Q6_K`, the activations at most 127 in magnitude: eight, four and
//! two groups) and one `VPMADDWD` against the sub-block's scale applies it and widens: `isum` is the exact `i32` the reference
//! sums. The minimum term of `Q4_K`/`Q5_K` (the offset of `Q6_K`) are products of exact `i32` and the activation sums.
//!
//! **Floats.** Per block, per row, per group: the reference expression of [`crate::encoder_int`]'s `block_dot` made lane-wise
//! (separate multiplies, never fused), added to the output's total in ascending block order. A lane is an output, so the
//! reference's scalar order is the vector order.

#![cfg(target_arch = "x86_64")]

use crate::encoder_int::{Activations, IntFormat, Meta};
use tenta_cpu_simd::x86::F32x8;
use tenta_cpu_simd::{Avx2, Avx512Vnni};

/// Outputs a group holds.
const GROUP_OUTPUTS: usize = 8;

/// A weight tile re-laid for the microkernel.
pub(crate) struct Packed {
    format: IntFormat,
    groups: usize,
    steps: usize,
    /// `[group][step][sub][kg][lane][4]`: 2,048 bytes a group and block.
    w: Vec<i8>,
    /// K-quants: `[group][step][sub][half]` a vector of sixteen `i16`, the scale of output `lane` in lanes `2 lane` and `2 lane + 1`.
    sv: Vec<i16>,
    /// `Q4_K`/`Q5_K`: the minima `[group][step][sub]` as eight `i32` (a lane an output); `Q6_K`: the scales `[group][step][16 halves]` as eight `i32`.
    wide: Vec<i32>,
    /// `[group][step]` eight `d`.
    d: Vec<f32>,
    /// `[group][step]` eight `dmin` (`Q4_K`/`Q5_K`).
    dmin: Vec<f32>,
    /// `Q8_0`: `[group][step][sub]` eight scales.
    ws: Vec<f32>,
    /// `Q4_K`/`Q5_K`: the sub-block scales `[group][step][sub]` as eight `i32` (a lane an output), for the VNNI body, which scales a sum of 32 values with a 32-bit multiply.
    scale32: Vec<i32>,
}

impl Packed {
    /// The bytes this tile holds.
    pub(crate) fn bytes(&self) -> u64 {
        (self.w.len()
            + self.sv.len() * 2
            + self.wide.len() * 4
            + self.d.len() * 4
            + self.dmin.len() * 4
            + self.ws.len() * 4
            + self.scale32.len() * 4) as u64
    }

    /// **What [`Packed::new`] allocates** for `count` outputs of `steps` blocks at `format`, each vector page charged.
    pub(crate) fn allocated(
        format: IntFormat,
        count: usize,
        steps: usize,
        page: u64,
    ) -> std::io::Result<u64> {
        use crate::encoder_int::page_charge;
        let cells = count.div_ceil(GROUP_OUTPUTS) * steps;
        let k_quant = format != IntFormat::Q8;
        Ok(page_charge(cells * 2048, 1, page)?
            + if k_quant {
                page_charge(cells * 8 * 2 * 16, 2, page)?
                    + page_charge(cells * 16 * GROUP_OUTPUTS, 4, page)?
            } else {
                page_charge(cells * 8 * GROUP_OUTPUTS, 4, page)?
            }
            + 2 * page_charge(cells * GROUP_OUTPUTS, 4, page)?
            + if matches!(format, IntFormat::Q4 | IntFormat::Q5) {
                page_charge(cells * 8 * GROUP_OUTPUTS, 4, page)?
            } else {
                0
            })
    }

    /// Re-lays `count` outputs of `steps` blocks (`codes` 256 bytes a block and `metas` a block, output-major) into groups of eight; a short last group is zero-padded.
    pub(crate) fn new(
        format: IntFormat,
        codes: &[i8],
        metas: &[Meta],
        count: usize,
        steps: usize,
    ) -> Self {
        let groups = count.div_ceil(GROUP_OUTPUTS);
        let mut packed = Self {
            format,
            groups,
            steps,
            w: vec![0; groups * steps * 2048],
            sv: if format == IntFormat::Q8 {
                Vec::new()
            } else {
                vec![0; groups * steps * 8 * 2 * 16]
            },
            wide: if format == IntFormat::Q8 {
                Vec::new()
            } else {
                vec![0; groups * steps * 16 * GROUP_OUTPUTS]
            },
            d: vec![0.0; groups * steps * GROUP_OUTPUTS],
            dmin: vec![0.0; groups * steps * GROUP_OUTPUTS],
            ws: if format == IntFormat::Q8 {
                vec![0.0; groups * steps * 8 * GROUP_OUTPUTS]
            } else {
                Vec::new()
            },
            scale32: if matches!(format, IntFormat::Q4 | IntFormat::Q5) {
                vec![0; groups * steps * 8 * GROUP_OUTPUTS]
            } else {
                Vec::new()
            },
        };
        // the codes: pure data movement, eight outputs' four-byte groups interleaved (an 8 x 8 word transpose where the CPU has AVX2)
        tenta_cpu_simd::Isa::configured().dispatch(PackCodes {
            w: &mut packed.w,
            codes,
            count,
            steps,
        });
        for output in 0..count {
            let (group, lane) = (output / GROUP_OUTPUTS, output % GROUP_OUTPUTS);
            for step in 0..steps {
                let slot = output * steps + step;
                let meta = &metas[slot];
                let cell = group * steps + step;
                packed.d[cell * GROUP_OUTPUTS + lane] = meta.d;
                packed.dmin[cell * GROUP_OUTPUTS + lane] = meta.dmin;
                match format {
                    IntFormat::Q4 | IntFormat::Q5 => {
                        for sub in 0..8 {
                            for half in 0..2 {
                                let at = ((cell * 8 + sub) * 2 + half) * 16 + lane * 2;
                                packed.sv[at] = meta.sc[sub] as i16;
                                packed.sv[at + 1] = meta.sc[sub] as i16;
                            }
                            packed.wide[(cell * 16 + sub) * GROUP_OUTPUTS + lane] = meta.mn[sub];
                            packed.scale32[(cell * 8 + sub) * GROUP_OUTPUTS + lane] = meta.sc[sub];
                        }
                    }
                    IntFormat::Q6 => {
                        for sub in 0..8 {
                            for half in 0..2 {
                                let scale = meta.sc[2 * sub + half];
                                let at = ((cell * 8 + sub) * 2 + half) * 16 + lane * 2;
                                packed.sv[at] = scale as i16;
                                packed.sv[at + 1] = scale as i16;
                                packed.wide[(cell * 16 + 2 * sub + half) * GROUP_OUTPUTS + lane] =
                                    scale;
                            }
                        }
                    }
                    IntFormat::Q8 => {
                        for sub in 0..8 {
                            packed.ws[(cell * 8 + sub) * GROUP_OUTPUTS + lane] = meta.q8[sub];
                        }
                    }
                }
            }
        }
        packed
    }
}

/// **The weight codes of `count` outputs re-laid** `[group][step][sub][kg][lane][4]` from `codes` (256 bytes a block, output-major): a copy of four-byte words, so any body is bit for bit the scalar one.
struct PackCodes<'a> {
    w: &'a mut [i8],
    codes: &'a [i8],
    count: usize,
    steps: usize,
}

impl tenta_cpu_simd::SimdKernel for PackCodes<'_> {
    type Output = ();

    fn scalar(self) {
        for output in 0..self.count {
            let (group, lane) = (output / GROUP_OUTPUTS, output % GROUP_OUTPUTS);
            for step in 0..self.steps {
                let slot = output * self.steps + step;
                let block = &self.codes[slot * 256..slot * 256 + 256];
                let cell = group * self.steps + step;
                for sub in 0..8 {
                    for kg in 0..8 {
                        let at = (((cell * 8 + sub) * 8 + kg) * GROUP_OUTPUTS + lane) * 4;
                        self.w[at..at + 4]
                            .copy_from_slice(&block[sub * 32 + kg * 4..sub * 32 + kg * 4 + 4]);
                    }
                }
            }
        }
    }

    #[inline(always)]
    fn avx2(self, token: Avx2) {
        let groups = self.count.div_ceil(GROUP_OUTPUTS);
        for group in 0..groups {
            for step in 0..self.steps {
                let cell = group * self.steps + step;
                // the eight outputs' blocks of this step as words; a lane past `count` is zero
                let blocks: [Option<&[i8]>; GROUP_OUTPUTS] = std::array::from_fn(|lane| {
                    let output = group * GROUP_OUTPUTS + lane;
                    (output < self.count).then(|| {
                        let slot = output * self.steps + step;
                        &self.codes[slot * 256..slot * 256 + 256]
                    })
                });
                let (vectors, _) = self.w[cell * 2048..cell * 2048 + 2048].as_chunks_mut::<256>();
                let zero = [0_i8; 32];
                for (chunk, out) in vectors.iter_mut().enumerate() {
                    // words `chunk * 8 .. chunk * 8 + 8` of every output's block: eight vectors of the layout
                    let rows: [&[i8; 32]; 8] = std::array::from_fn(|lane| {
                        blocks[lane]
                            .and_then(|block| {
                                block[chunk * 32..chunk * 32 + 32].first_chunk::<32>()
                            })
                            .unwrap_or(&zero)
                    });
                    let (columns, _) = out.as_chunks_mut::<32>();
                    if let Ok(columns) = <&mut [[i8; 32]; 8]>::try_from(columns) {
                        token.transpose_8x8_words(rows, columns);
                    }
                }
            }
        }
    }
}

fn f32_vec(lanes: Avx2, source: &[f32], at: usize) -> F32x8 {
    lanes.f32x8_load(source[at..at + 8].first_chunk::<8>().unwrap_or(&[0.0; 8]))
}

const ZERO_BLOCK: [i8; 256] = [0; 256];
const ZERO_SUMS: [i32; 16] = [0; 16];

/// **One K-quant group against `R` activation rows**: the totals of the group's eight outputs for each row, over all blocks. `SPAN` is the number of four-byte groups whose 16-bit pair sums
/// cannot overflow (8, 4, 2 for `Q4_K`, `Q5_K`, `Q6_K`); `Q6` selects the `Q6_K` offset and epilogue. Every loop below has constant bounds, so the products unroll into a straight line.
#[inline(always)]
fn kquant_rows<const R: usize, const SPAN: usize, const Q6: bool>(
    lanes: Avx2,
    packed: &Packed,
    group: usize,
    x: &Activations,
    rows: [usize; R],
) -> [F32x8; R] {
    let steps = packed.steps;
    let columns = x.columns;
    let mut total = [lanes.f32x8_splat(0.0); R];
    for step in 0..steps {
        let cell = group * steps + step;
        let wblock: &[i8; 2048] = packed.w[cell * 2048..cell * 2048 + 2048]
            .first_chunk::<2048>()
            .unwrap_or(&[0; 2048]);
        let svblock: &[i16; 256] = packed.sv[cell * 256..cell * 256 + 256]
            .first_chunk::<256>()
            .unwrap_or(&[0; 256]);
        let wide: &[i32; 128] = packed.wide[cell * 128..cell * 128 + 128]
            .first_chunk::<128>()
            .unwrap_or(&[0; 128]);
        let xq: [&[i8; 256]; R] = std::array::from_fn(|r| {
            let at = rows[r] * columns + step * 256;
            x.q[at..at + 256]
                .first_chunk::<256>()
                .unwrap_or(&ZERO_BLOCK)
        });
        let xsums: [&[i32; 16]; R] = std::array::from_fn(|r| {
            let at = (rows[r] * columns + step * 256) / 16;
            x.sums[at..at + 16]
                .first_chunk::<16>()
                .unwrap_or(&ZERO_SUMS)
        });
        let mut acc = [lanes.i32x8_splat(0); R];
        let mut extra = [lanes.i32x8_splat(0); R];
        for sub in 0..8 {
            let zero =
                lanes.maddubs_i16(lanes.u8x32_load_bits(&[0; 32]), lanes.i8x32_load(&[0; 32]));
            let mut s16 = [zero; R];
            for kg in 0..8 {
                let at = (sub * 8 + kg) * 32;
                let wv = lanes
                    .u8x32_load_bits(wblock[at..at + 32].first_chunk::<32>().unwrap_or(&[0; 32]));
                for r in 0..R {
                    let from = sub * 32 + kg * 4;
                    let xb = lanes.i8x32_broadcast4(
                        xq[r][from..from + 4].first_chunk::<4>().unwrap_or(&[0; 4]),
                    );
                    let product = lanes.maddubs_i16(wv, xb);
                    s16[r] = if kg % SPAN == 0 {
                        product
                    } else {
                        s16[r] + product
                    };
                }
                if (kg + 1) % SPAN == 0 {
                    let from = (sub * 2 + kg / 4) * 16;
                    let scale = lanes.i16x16_load(
                        svblock[from..from + 16]
                            .first_chunk::<16>()
                            .unwrap_or(&[0; 16]),
                    );
                    for r in 0..R {
                        acc[r] = acc[r] + lanes.madd_i16(s16[r], scale);
                    }
                }
            }
            for r in 0..R {
                if Q6 {
                    let a = lanes.i32x8_load(
                        wide[(2 * sub) * 8..(2 * sub) * 8 + 8]
                            .first_chunk::<8>()
                            .unwrap_or(&[0; 8]),
                    );
                    let b = lanes.i32x8_load(
                        wide[(2 * sub + 1) * 8..(2 * sub + 1) * 8 + 8]
                            .first_chunk::<8>()
                            .unwrap_or(&[0; 8]),
                    );
                    extra[r] = extra[r]
                        + a.mul_lo(lanes.i32x8_splat(xsums[r][2 * sub]))
                        + b.mul_lo(lanes.i32x8_splat(xsums[r][2 * sub + 1]));
                } else {
                    let mn = lanes.i32x8_load(
                        wide[sub * 8..sub * 8 + 8]
                            .first_chunk::<8>()
                            .unwrap_or(&[0; 8]),
                    );
                    extra[r] = extra[r]
                        + mn.mul_lo(lanes.i32x8_splat(xsums[r][2 * sub] + xsums[r][2 * sub + 1]));
                }
            }
        }
        let d = f32_vec(lanes, &packed.d, cell * GROUP_OUTPUTS);
        let dmin = f32_vec(lanes, &packed.dmin, cell * GROUP_OUTPUTS);
        for r in 0..R {
            let scale = lanes.f32x8_splat(x.scale[rows[r] * steps + step]);
            let value = if Q6 {
                // `scale * (d * (isum - 32 * offset))`
                let isum = acc[r] - extra[r].shift_left(5);
                scale * (d * isum.to_f32())
            } else {
                // `scale * (d * isum - dmin * msum)`
                scale * (d * acc[r].to_f32() - dmin * extra[r].to_f32())
            };
            total[r] = total[r] + value;
        }
    }
    total
}

/// **One `Q8_0` group against `R` activation rows.**
#[inline(always)]
fn q8_rows<const R: usize>(
    lanes: Avx2,
    packed: &Packed,
    group: usize,
    x: &Activations,
    rows: [usize; R],
) -> [F32x8; R] {
    let steps = packed.steps;
    let columns = x.columns;
    let mut total = [lanes.f32x8_splat(0.0); R];
    let ones = lanes.i16x16_load(&[1; 16]);
    for step in 0..steps {
        let cell = group * steps + step;
        let wblock: &[i8; 2048] = packed.w[cell * 2048..cell * 2048 + 2048]
            .first_chunk::<2048>()
            .unwrap_or(&[0; 2048]);
        let xq: [&[i8; 256]; R] = std::array::from_fn(|r| {
            let at = rows[r] * columns + step * 256;
            x.q[at..at + 256]
                .first_chunk::<256>()
                .unwrap_or(&ZERO_BLOCK)
        });
        let mut block = [lanes.f32x8_splat(0.0); R];
        for sub in 0..8 {
            let mut isum = [lanes.i32x8_splat(0); R];
            for kg in 0..8 {
                let at = (sub * 8 + kg) * 32;
                let wv =
                    lanes.i8x32_load(wblock[at..at + 32].first_chunk::<32>().unwrap_or(&[0; 32]));
                let magnitude = wv.magnitude();
                for r in 0..R {
                    let from = sub * 32 + kg * 4;
                    let xb = lanes.i8x32_broadcast4(
                        xq[r][from..from + 4].first_chunk::<4>().unwrap_or(&[0; 4]),
                    );
                    let product = lanes.maddubs_i16(magnitude, xb.sign_by(wv));
                    isum[r] = isum[r] + lanes.madd_i16(product, ones);
                }
            }
            let ws = f32_vec(lanes, &packed.ws, (cell * 8 + sub) * GROUP_OUTPUTS);
            for r in 0..R {
                let xs = x.scale[rows[r] * (columns / 32) + step * 8 + sub];
                block[r] = block[r] + (ws * lanes.f32x8_splat(xs)) * isum[r].to_f32();
            }
        }
        for r in 0..R {
            total[r] = total[r] + block[r];
        }
    }
    total
}

/// **One group against `R` rows** (the format selects the kernel).
#[inline(always)]
fn group_rows<const R: usize>(
    lanes: Avx2,
    packed: &Packed,
    group: usize,
    x: &Activations,
    rows: [usize; R],
) -> [F32x8; R] {
    match packed.format {
        IntFormat::Q4 => kquant_rows::<R, 8, false>(lanes, packed, group, x, rows),
        IntFormat::Q5 => kquant_rows::<R, 4, false>(lanes, packed, group, x, rows),
        IntFormat::Q6 => kquant_rows::<R, 2, true>(lanes, packed, group, x, rows),
        IntFormat::Q8 => q8_rows::<R>(lanes, packed, group, x, rows),
    }
}

/// **The tile**: every row `row0..row1` against every output of the packed groups, the answers `rows x count` as the reference's tile writes them.
#[inline(always)]
pub(crate) fn gemm_tile(
    lanes: Avx2,
    packed: &Packed,
    x: &Activations,
    row0: usize,
    row1: usize,
    count: usize,
    answers: &mut [f32],
) {
    let mut row = row0;
    while row < row1 {
        let take = if row + 4 <= row1 { 4 } else { 1 };
        for group in 0..packed.groups {
            let width = (count - group * GROUP_OUTPUTS).min(GROUP_OUTPUTS);
            if take == 4 {
                let totals =
                    group_rows::<4>(lanes, packed, group, x, [row, row + 1, row + 2, row + 3]);
                for (r, total) in totals.iter().enumerate() {
                    let at = (row + r - row0) * count + group * GROUP_OUTPUTS;
                    answers[at..at + width].copy_from_slice(&total.to_array()[..width]);
                }
            } else {
                let totals = group_rows::<1>(lanes, packed, group, x, [row]);
                let at = (row - row0) * count + group * GROUP_OUTPUTS;
                answers[at..at + width].copy_from_slice(&totals[0].to_array()[..width]);
            }
        }
        row += take;
    }
}

/// **[`kquant_rows`] by `VPDPBUSD`** (the CPU has `AVX512_VNNI`): each sub-block's 32 values, or each half of a `Q6_K` sub-block's, are summed into one exact `i32` per output by
/// accumulating the byte dot products (no 16-bit intermediate, no scale in the instruction), and the sub-block's scale is one 32-bit multiply of that sum. The integers are the reference's
/// (`isum += scale * sum`), so the answers are the same bits; the float epilogue is [`kquant_rows`]'s.
#[inline(always)]
fn kquant_rows_vnni<const R: usize, const Q6: bool>(
    vnni: Avx512Vnni,
    packed: &Packed,
    group: usize,
    x: &Activations,
    rows: [usize; R],
) -> [F32x8; R] {
    let lanes = vnni.avx2();
    let steps = packed.steps;
    let columns = x.columns;
    let mut total = [lanes.f32x8_splat(0.0); R];
    let halves = if Q6 { 2 } else { 1 };
    let per_half = 8 / halves;
    for step in 0..steps {
        let cell = group * steps + step;
        let wblock: &[i8; 2048] = packed.w[cell * 2048..cell * 2048 + 2048]
            .first_chunk::<2048>()
            .unwrap_or(&[0; 2048]);
        let wide: &[i32; 128] = packed.wide[cell * 128..cell * 128 + 128]
            .first_chunk::<128>()
            .unwrap_or(&[0; 128]);
        let scale32: &[i32; 64] = if Q6 {
            &[0; 64]
        } else {
            packed.scale32[cell * 64..cell * 64 + 64]
                .first_chunk::<64>()
                .unwrap_or(&[0; 64])
        };
        let xq: [&[i8; 256]; R] = std::array::from_fn(|r| {
            let at = rows[r] * columns + step * 256;
            x.q[at..at + 256]
                .first_chunk::<256>()
                .unwrap_or(&ZERO_BLOCK)
        });
        let xsums: [&[i32; 16]; R] = std::array::from_fn(|r| {
            let at = (rows[r] * columns + step * 256) / 16;
            x.sums[at..at + 16]
                .first_chunk::<16>()
                .unwrap_or(&ZERO_SUMS)
        });
        let mut acc = [lanes.i32x8_splat(0); R];
        let mut extra = [lanes.i32x8_splat(0); R];
        for sub in 0..8 {
            for half in 0..halves {
                let mut sum = [lanes.i32x8_splat(0); R];
                for kg in half * per_half..(half + 1) * per_half {
                    let at = (sub * 8 + kg) * 32;
                    let wv = lanes.u8x32_load_bits(
                        wblock[at..at + 32].first_chunk::<32>().unwrap_or(&[0; 32]),
                    );
                    for r in 0..R {
                        let from = sub * 32 + kg * 4;
                        let xb = lanes.i8x32_broadcast4(
                            xq[r][from..from + 4].first_chunk::<4>().unwrap_or(&[0; 4]),
                        );
                        sum[r] = vnni.dot_accumulate_u8_i8(sum[r], wv, xb);
                    }
                }
                let scale = if Q6 {
                    let at = (2 * sub + half) * 8;
                    lanes.i32x8_load(wide[at..at + 8].first_chunk::<8>().unwrap_or(&[0; 8]))
                } else {
                    lanes.i32x8_load(
                        scale32[sub * 8..sub * 8 + 8]
                            .first_chunk::<8>()
                            .unwrap_or(&[0; 8]),
                    )
                };
                for r in 0..R {
                    acc[r] = acc[r] + sum[r].mul_lo(scale);
                }
            }
            for r in 0..R {
                if Q6 {
                    let a = lanes.i32x8_load(
                        wide[(2 * sub) * 8..(2 * sub) * 8 + 8]
                            .first_chunk::<8>()
                            .unwrap_or(&[0; 8]),
                    );
                    let b = lanes.i32x8_load(
                        wide[(2 * sub + 1) * 8..(2 * sub + 1) * 8 + 8]
                            .first_chunk::<8>()
                            .unwrap_or(&[0; 8]),
                    );
                    extra[r] = extra[r]
                        + a.mul_lo(lanes.i32x8_splat(xsums[r][2 * sub]))
                        + b.mul_lo(lanes.i32x8_splat(xsums[r][2 * sub + 1]));
                } else {
                    let mn = lanes.i32x8_load(
                        wide[sub * 8..sub * 8 + 8]
                            .first_chunk::<8>()
                            .unwrap_or(&[0; 8]),
                    );
                    extra[r] = extra[r]
                        + mn.mul_lo(lanes.i32x8_splat(xsums[r][2 * sub] + xsums[r][2 * sub + 1]));
                }
            }
        }
        let d = f32_vec(lanes, &packed.d, cell * GROUP_OUTPUTS);
        let dmin = f32_vec(lanes, &packed.dmin, cell * GROUP_OUTPUTS);
        for r in 0..R {
            let scale = lanes.f32x8_splat(x.scale[rows[r] * steps + step]);
            let value = if Q6 {
                let isum = acc[r] - extra[r].shift_left(5);
                scale * (d * isum.to_f32())
            } else {
                scale * (d * acc[r].to_f32() - dmin * extra[r].to_f32())
            };
            total[r] = total[r] + value;
        }
    }
    total
}

/// **[`q8_rows`] by `VPDPBUSD`**: the weight code plus 128 as the unsigned operand and the activation codes as the signed one, accumulated into the sub-block's `i32` directly; the offset
/// is taken off with 128 times the activations' sum over the sub-block (`Activations::sums`). Every step is an exact integer sum, so the sub-block's `i32` is the signed dot product's
/// whatever the operand order, and a dot product costs one `VPDPBUSD` against an embedded broadcast (the sign and the magnitude of the activation-by-weight form are gone).
#[inline(always)]
fn q8_rows_vnni<const R: usize>(
    vnni: Avx512Vnni,
    packed: &Packed,
    group: usize,
    x: &Activations,
    rows: [usize; R],
) -> [F32x8; R] {
    let lanes = vnni.avx2();
    let steps = packed.steps;
    let columns = x.columns;
    let mut total = [lanes.f32x8_splat(0.0); R];
    for step in 0..steps {
        let cell = group * steps + step;
        let wblock: &[i8; 2048] = packed.w[cell * 2048..cell * 2048 + 2048]
            .first_chunk::<2048>()
            .unwrap_or(&[0; 2048]);
        let xq: [&[i8; 256]; R] = std::array::from_fn(|r| {
            let at = rows[r] * columns + step * 256;
            x.q[at..at + 256]
                .first_chunk::<256>()
                .unwrap_or(&ZERO_BLOCK)
        });
        let mut block = [lanes.f32x8_splat(0.0); R];
        for sub in 0..8 {
            // two independent chains a row (even and odd four-byte groups): the dot product's latency would otherwise keep the units idle between a row's dependent steps; an integer
            // sum is the same in any grouping
            let mut isum = [[lanes.i32x8_splat(0); 1]; R];
            for r in 0..R {
                // the chain starts at minus 128 times the sub-block's activation sum: the unsigned weight offset taken off before any product is added
                isum[r][0] =
                    lanes.i32x8_splat(x.offsets[(rows[r] * columns + step * 256 + sub * 32) / 32]);
            }
            for kg in 0..8 {
                let at = (sub * 8 + kg) * 32;
                let biased = lanes
                    .i8x32_load(wblock[at..at + 32].first_chunk::<32>().unwrap_or(&[0; 32]))
                    .biased();
                for r in 0..R {
                    let from = sub * 32 + kg * 4;
                    let xb = lanes.i8x32_broadcast4(
                        xq[r][from..from + 4].first_chunk::<4>().unwrap_or(&[0; 4]),
                    );
                    isum[r][0] = vnni.dot_accumulate_u8_i8(isum[r][0], biased, xb);
                }
            }
            let ws = f32_vec(lanes, &packed.ws, (cell * 8 + sub) * GROUP_OUTPUTS);
            for r in 0..R {
                let dot = isum[r][0];
                let xs = x.scale[rows[r] * (columns / 32) + step * 8 + sub];
                block[r] = block[r] + (ws * lanes.f32x8_splat(xs)) * dot.to_f32();
            }
        }
        for r in 0..R {
            total[r] = total[r] + block[r];
        }
    }
    total
}

/// [`group_rows`] by `VPDPBUSD`.
#[inline(always)]
fn group_rows_vnni<const R: usize>(
    vnni: Avx512Vnni,
    packed: &Packed,
    group: usize,
    x: &Activations,
    rows: [usize; R],
) -> [F32x8; R] {
    match packed.format {
        IntFormat::Q4 | IntFormat::Q5 => kquant_rows_vnni::<R, false>(vnni, packed, group, x, rows),
        IntFormat::Q6 => kquant_rows_vnni::<R, true>(vnni, packed, group, x, rows),
        IntFormat::Q8 => q8_rows_vnni::<R>(vnni, packed, group, x, rows),
    }
}

/// One row block of the tile: `R` rows against every output group, the answers stored.
#[inline(always)]
fn store_rows_vnni<const R: usize>(
    vnni: Avx512Vnni,
    packed: &Packed,
    x: &Activations,
    row0: usize,
    row: usize,
    count: usize,
    answers: &mut [f32],
) {
    for group in 0..packed.groups {
        let width = (count - group * GROUP_OUTPUTS).min(GROUP_OUTPUTS);
        let totals = group_rows_vnni::<R>(vnni, packed, group, x, std::array::from_fn(|r| row + r));
        for (r, total) in totals.iter().enumerate() {
            let at = (row + r - row0) * count + group * GROUP_OUTPUTS;
            answers[at..at + width].copy_from_slice(&total.to_array()[..width]);
        }
    }
}

/// [`gemm_tile`] by `VPDPBUSD`: the same tile, rows and answers, bit for bit. A `Q8` tile takes eight rows a pass (its accumulators fit the registers: one `i32` chain a row);
/// the K-quant kernels keep six.
#[inline(always)]
pub(crate) fn gemm_tile_vnni(
    vnni: Avx512Vnni,
    packed: &Packed,
    x: &Activations,
    row0: usize,
    row1: usize,
    count: usize,
    answers: &mut [f32],
) {
    let wide = if packed.format == IntFormat::Q8 { 8 } else { 6 };
    let mut row = row0;
    while row < row1 {
        let left = row1 - row;
        let take = if left >= wide {
            wide
        } else if left >= 4 {
            4
        } else {
            1
        };
        match take {
            8 => store_rows_vnni::<8>(vnni, packed, x, row0, row, count, answers),
            6 => store_rows_vnni::<6>(vnni, packed, x, row0, row, count, answers),
            4 => store_rows_vnni::<4>(vnni, packed, x, row0, row, count, answers),
            _ => store_rows_vnni::<1>(vnni, packed, x, row0, row, count, answers),
        }
        row += take;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tenta_cpu_simd::{Isa, SimdKernel};

    /// **The re-laid codes are the same bytes at every level**: the AVX2 transpose against the scalar loops, for output counts that leave a short last group and for one to several blocks.
    #[test]
    fn the_codes_are_re_laid_to_the_same_bytes_at_every_level() {
        let mut seed = 0x2f6e_2b1d_u32;
        for (count, steps) in [(1_usize, 1_usize), (7, 2), (8, 1), (9, 3), (37, 2), (64, 4)] {
            let codes: Vec<i8> = (0..count * steps * 256)
                .map(|_| {
                    seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    (seed >> 11) as i8
                })
                .collect();
            let size = count.div_ceil(GROUP_OUTPUTS) * steps * 2048;
            let mut want = vec![0_i8; size];
            PackCodes {
                w: &mut want,
                codes: &codes,
                count,
                steps,
            }
            .scalar();
            for level in Isa::detect().available_levels() {
                let isa = Isa::detect().restricted_to(level).expect("a level it has");
                let mut got = vec![0_i8; size];
                isa.dispatch(PackCodes {
                    w: &mut got,
                    codes: &codes,
                    count,
                    steps,
                });
                assert!(got == want, "{level:?}, {count} outputs, {steps} steps");
            }
        }
    }
}
