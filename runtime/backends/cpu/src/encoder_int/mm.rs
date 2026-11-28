// =============================================================================
// File: mm.rs
// Description: The aarch64 integer-matrix-multiply microkernel of the CPU encoder's integer products (ADR-0050 amendment of 2026-11-03): eight weight rows (outputs) re-laid as four output pairs, two input rows per pair, one SMMLA a 2 x 2 tile of products, the minimum and offset terms as SMMLAs too, and the per-block float epilogue as vector expressions over four lanes. Every output's value is the scalar reference's, bit for bit.
// Example: mm::tile(token, tile)
// =============================================================================

//! **Layout.** `SMMLA` multiplies a 2 x 8 byte block by another 2 x 8 byte block into a 2 x 2 tile of `i32`: lane `2 i + j` is the dot of row `i` of the first operand with row `j` of the second. The activations
//! are copied once per quantisation into row pairs (`[pair][256-column step][32 chunks of eight columns][row 0's eight bytes, row 1's eight bytes]`) and each weight tile into **octets** of eight
//! outputs (`[octet][step][chunk][output pair 0..3][output 0's eight bytes, output 1's eight bytes]`), so one 16-byte load is one operand and the four pairs of a chunk are contiguous. A micro tile is
//! therefore `2 x RP` input rows against eight outputs: `4 RP` accumulators live per sub-block, `2 + 4` operand loads for eight `SMMLA`s at `RP = 2`.
//!
//! **Integers.** A sub-block's products accumulate in the `SMMLA` lanes and are applied with the sub-block scale by one multiply-add. The minimum term of `Q4_K`/`Q5_K` (the offset of `Q6_K`) is a sum of products of
//! a metadata byte (a 6-bit minimum, a signed scale) and an activation sum that needs more than a byte, so the sum is split as `64 high + low` with `low` in `0..64` and `high` a signed byte, and the term
//! is `64 SMMLA(high) + SMMLA(low)` over all sub-blocks at once: exact `i32`, because integer sums do not depend on their grouping.
//!
//! **Floats.** The block value is the scalar body's formula on the four lanes `[row0.out0, row0.out1, row1.out0, row1.out1]`, written as separate vector multiplies and adds (never fused), and added to the
//! running total of the (row pair, output pair) in ascending block order, so every lane has the scalar body's bits.

use tenta_cpu_simd::NeonMm;
use tenta_cpu_simd::neon::{ByteDot, F32x4, I32x4};

use super::{Activations, EMPTY, IntFormat, Meta, Tile};

/// Chunks of eight columns in a 256-column step.
const CHUNKS: usize = 32;
/// Outputs an octet holds.
const OCTET: usize = 8;
/// Output pairs an octet holds.
const OCTET_PAIRS: usize = OCTET / 2;
/// Bytes a (pair, step) of codes keeps.
const CODE_BYTES: usize = CHUNKS * 16;

/// Per (row pair, step): the bytes of the split activation sums and the floats (`Q4_K`/`Q5_K`: 16 high and 16 low bytes, one scale quad; `Q6_K`: two high and two low vectors, one scale quad; `Q8_0`: nothing, eight quads).
fn activation_strides(format: IntFormat) -> (usize, usize) {
    match format {
        IntFormat::Q4 | IntFormat::Q5 => (32, 4),
        IntFormat::Q6 => (64, 4),
        IntFormat::Q8 => (0, 32),
    }
}

/// Per (octet, step): the `i32` scale quads, the bytes of the minima (offsets) and the floats (`Q4_K`/`Q5_K`: eight sub-blocks x four pairs of scales, four pairs of `d` and of `dmin`; `Q6_K`: sixteen x four, four `d`; `Q8_0`: eight x four quads of scales).
fn weight_strides(format: IntFormat) -> (usize, usize, usize) {
    match format {
        IntFormat::Q4 | IntFormat::Q5 => {
            (8 * OCTET_PAIRS * 4, OCTET_PAIRS * 16, 2 * OCTET_PAIRS * 4)
        }
        IntFormat::Q6 => (16 * OCTET_PAIRS * 4, OCTET_PAIRS * 32, OCTET_PAIRS * 4),
        IntFormat::Q8 => (0, 0, 8 * OCTET_PAIRS * 4),
    }
}

/// The activations of every row pair: codes, split sums and the per-step floats.
pub(crate) struct ActivationPairs {
    q: Vec<i8>,
    b: Vec<i8>,
    f: Vec<f32>,
}

/// The weights of every octet of a tile.
pub(crate) struct WeightOctets {
    q: Vec<i8>,
    i: Vec<i32>,
    b: Vec<i8>,
    f: Vec<f32>,
}

fn quad<T: Copy>(v: &mut [T], at: usize, a: T, b: T, c: T, d: T) {
    if let Some(slot) = v.get_mut(at * 4..at * 4 + 4) {
        slot.copy_from_slice(&[a, b, c, d]);
    }
}

/// `value = 64 high + low` with `low` in `0..64`.
fn split(value: i32) -> (i8, i8) {
    ((value >> 6) as i8, (value & 63) as i8)
}

/// **What [`ActivationPairs::new`] allocates** for `rows` rows of `columns` at `format`: its codes, split sums and floats.
pub(super) fn pairs_bytes(
    rows: usize,
    columns: usize,
    format: IntFormat,
    page: u64,
) -> std::io::Result<u64> {
    let cells = rows.div_ceil(2) * (columns / 256);
    let (bytes, floats) = activation_strides(format);
    Ok(super::page_charge(cells, CODE_BYTES, page)?
        + super::page_charge(cells, bytes, page)?
        + super::page_charge(cells * floats, 4, page)?)
}

/// **What [`WeightOctets::new`] allocates** for `count` outputs of `steps` blocks at `format`.
pub(super) fn octets_bytes(
    format: IntFormat,
    count: usize,
    steps: usize,
    page: u64,
) -> std::io::Result<u64> {
    let cells = count.div_ceil(OCTET) * steps;
    let (ints, bytes, floats) = weight_strides(format);
    Ok(super::page_charge(cells, CHUNKS * OCTET * 8, page)?
        + super::page_charge(cells * ints, 4, page)?
        + super::page_charge(cells, bytes, page)?
        + super::page_charge(cells * floats, 4, page)?)
}

impl ActivationPairs {
    pub(crate) fn new(x: &Activations, format: IntFormat) -> Self {
        let steps = x.columns / 256;
        let pairs = x.rows.div_ceil(2);
        let (bytes, floats) = activation_strides(format);
        let mut q = vec![0_i8; pairs * steps * CODE_BYTES];
        let mut b = vec![0_i8; pairs * steps * bytes];
        let mut f = vec![0.0_f32; pairs * steps * floats];
        for pair in 0..pairs {
            let rows = [2 * pair, 2 * pair + 1];
            for step in 0..steps {
                let at = pair * steps + step;
                for (r, &row) in rows.iter().enumerate() {
                    if row >= x.rows {
                        continue;
                    }
                    let codes = &x.q[row * x.columns + step * 256..][..256];
                    for chunk in 0..CHUNKS {
                        let into = at * CODE_BYTES + chunk * 16 + r * 8;
                        q[into..into + 8].copy_from_slice(&codes[chunk * 8..chunk * 8 + 8]);
                    }
                    let sums = |sub: usize| x.sums[(row * x.columns + step * 256) / 16 + sub];
                    let scale =
                        |sub: usize| x.scale[(row * x.columns + step * 256 + sub * 32) / 32];
                    match format {
                        IntFormat::Q4 | IntFormat::Q5 => {
                            for sub in 0..8 {
                                let (high, low) = split(sums(2 * sub) + sums(2 * sub + 1));
                                b[at * 32 + r * 8 + sub] = high;
                                b[at * 32 + 16 + r * 8 + sub] = low;
                            }
                        }
                        IntFormat::Q6 => {
                            for sub in 0..16 {
                                let (high, low) = split(sums(sub));
                                let (half, lane) = (sub / 8, r * 8 + sub % 8);
                                b[at * 64 + half * 16 + lane] = high;
                                b[at * 64 + 32 + half * 16 + lane] = low;
                            }
                        }
                        IntFormat::Q8 => {}
                    }
                    match format {
                        IntFormat::Q4 | IntFormat::Q5 | IntFormat::Q6 => {
                            let value = x.scale[row * steps + step];
                            f[at * 4 + 2 * r] = value;
                            f[at * 4 + 2 * r + 1] = value;
                        }
                        IntFormat::Q8 => {
                            for sub in 0..8 {
                                let value = scale(sub);
                                f[at * 32 + sub * 4 + 2 * r] = value;
                                f[at * 32 + sub * 4 + 2 * r + 1] = value;
                            }
                        }
                    }
                }
            }
        }
        Self { q, b, f }
    }
}

impl WeightOctets {
    #[cfg(test)]
    pub(crate) fn q_len(&self) -> usize {
        self.q.len()
    }

    /// Re-lays `count` outputs of `steps` blocks (`codes` 256 bytes a block and `metas` a block, output-major) into octets; a short last octet is zero-padded.
    pub(crate) fn new(
        format: IntFormat,
        codes: &[i8],
        metas: &[Meta],
        count: usize,
        steps: usize,
    ) -> Self {
        let octets = count.div_ceil(OCTET);
        let columns = steps * 256;
        let (ints, bytes, floats) = weight_strides(format);
        let mut q = vec![0_i8; octets * steps * CHUNKS * OCTET * 8];
        let mut i = vec![0_i32; octets * steps * ints];
        let mut b = vec![0_i8; octets * steps * bytes];
        let mut f = vec![0.0_f32; octets * steps * floats];
        let neon = crate::encoder_kernels::kernel_isa().neon();
        for octet in 0..octets {
            for step in 0..steps {
                let cell = octet * steps + step;
                for pair in 0..OCTET_PAIRS {
                    let outputs = [octet * OCTET + 2 * pair, octet * OCTET + 2 * pair + 1];
                    let metas_of: [&Meta; 2] = std::array::from_fn(|r| {
                        if outputs[r] < count {
                            &metas[outputs[r] * steps + step]
                        } else {
                            &EMPTY
                        }
                    });
                    // the pair's codes, chunk by chunk `[output 0's eight bytes, output 1's eight bytes]`: two chunks at a time by
                    // the eight-byte interleave where the CPU has Advanced SIMD (data movement: the same bytes either way); an
                    // output past `count` stays zero
                    let blocks: [Option<&[i8]>; 2] = std::array::from_fn(|r| {
                        (outputs[r] < count)
                            .then(|| &codes[outputs[r] * columns + step * 256..][..256])
                    });
                    if let Some(neon) = neon {
                        let zero = [0_i8; 16];
                        for chunk in (0..CHUNKS).step_by(2) {
                            let run = |r: usize| {
                                blocks[r]
                                    .and_then(|block| block[chunk * 8..].first_chunk::<16>())
                                    .unwrap_or(&zero)
                            };
                            let (first, second) = neon.zip_words8(run(0), run(1));
                            let into = ((cell * CHUNKS + chunk) * OCTET_PAIRS + pair) * 16;
                            q[into..into + 16].copy_from_slice(&first);
                            let into = into + OCTET_PAIRS * 16;
                            q[into..into + 16].copy_from_slice(&second);
                        }
                    } else {
                        for (r, block) in blocks.iter().enumerate() {
                            let Some(block) = block else { continue };
                            for chunk in 0..CHUNKS {
                                let into =
                                    ((cell * CHUNKS + chunk) * OCTET_PAIRS + pair) * 16 + r * 8;
                                q[into..into + 8].copy_from_slice(&block[chunk * 8..chunk * 8 + 8]);
                            }
                        }
                    }
                    let [m0, m1] = metas_of;
                    match format {
                        IntFormat::Q4 | IntFormat::Q5 => {
                            for sub in 0..8 {
                                quad(
                                    &mut i[cell * ints..(cell + 1) * ints],
                                    sub * OCTET_PAIRS + pair,
                                    m0.sc[sub],
                                    m1.sc[sub],
                                    m0.sc[sub],
                                    m1.sc[sub],
                                );
                                b[cell * bytes + pair * 16 + sub] = m0.mn[sub] as i8;
                                b[cell * bytes + pair * 16 + 8 + sub] = m1.mn[sub] as i8;
                            }
                            let own = &mut f[cell * floats..(cell + 1) * floats];
                            quad(own, pair, m0.d, m1.d, m0.d, m1.d);
                            quad(own, OCTET_PAIRS + pair, m0.dmin, m1.dmin, m0.dmin, m1.dmin);
                        }
                        IntFormat::Q6 => {
                            for sub in 0..16 {
                                quad(
                                    &mut i[cell * ints..(cell + 1) * ints],
                                    sub * OCTET_PAIRS + pair,
                                    m0.sc[sub],
                                    m1.sc[sub],
                                    m0.sc[sub],
                                    m1.sc[sub],
                                );
                                let (half, lane) = (sub / 8, sub % 8);
                                b[cell * bytes + pair * 32 + half * 16 + lane] = m0.sc[sub] as i8;
                                b[cell * bytes + pair * 32 + half * 16 + 8 + lane] =
                                    m1.sc[sub] as i8;
                            }
                            quad(
                                &mut f[cell * floats..(cell + 1) * floats],
                                pair,
                                m0.d,
                                m1.d,
                                m0.d,
                                m1.d,
                            );
                        }
                        IntFormat::Q8 => {
                            for sub in 0..8 {
                                quad(
                                    &mut f[cell * floats..(cell + 1) * floats],
                                    sub * OCTET_PAIRS + pair,
                                    m0.q8[sub],
                                    m1.q8[sub],
                                    m0.q8[sub],
                                    m1.q8[sub],
                                );
                            }
                        }
                    }
                }
            }
        }
        Self { q, i, b, f }
    }
}

const ZERO_BYTES: [i8; 16] = [0; 16];
const ZERO_INTS: [i32; 4] = [0; 4];
const ZERO_FLOATS: [f32; 4] = [0.0; 4];

fn bytes16(v: &[i8], at: usize) -> &[i8; 16] {
    v.get(at..at + 16)
        .and_then(<[i8]>::first_chunk::<16>)
        .unwrap_or(&ZERO_BYTES)
}

fn ints4(v: &[i32], at: usize) -> &[i32; 4] {
    v.get(at..at + 4)
        .and_then(<[i32]>::first_chunk::<4>)
        .unwrap_or(&ZERO_INTS)
}

fn floats4(v: &[f32], at: usize) -> &[f32; 4] {
    v.get(at..at + 4)
        .and_then(<[f32]>::first_chunk::<4>)
        .unwrap_or(&ZERO_FLOATS)
}

/// The products of one sub-block of `CH` chunks for `RP` row pairs against the four output pairs of an octet: `[row pair][output pair]` quads `[r0.o0, r0.o1, r1.o0, r1.o1]`.
#[allow(clippy::needless_range_loop)]
// constant bounds: the loops unroll into a straight line of SMMLAs, and a loop variable indexes two arrays
#[inline(always)]
fn sub_block<const RP: usize, const OP: usize, const CH: usize>(
    t: NeonMm,
    xp: &ActivationPairs,
    wp: &WeightOctets,
    xcell: [usize; RP],
    wcell: usize,
    p0: usize,
    first_chunk: usize,
) -> [[I32x4; OP]; RP] {
    let mut d = [[t.i32x4_load(&ZERO_INTS); OP]; RP];
    for c in first_chunk..first_chunk + CH {
        let av: [_; RP] =
            std::array::from_fn(|i| t.i8x16_load(bytes16(&xp.q, xcell[i] * CODE_BYTES + c * 16)));
        for j in 0..OP {
            let bv = t.i8x16_load(bytes16(
                &wp.q,
                wcell * CHUNKS * OCTET * 8 + (c * OCTET_PAIRS + p0 + j) * 16,
            ));
            for i in 0..RP {
                d[i][j] = t.mmla(d[i][j], av[i], bv);
            }
        }
    }
    d
}

/// `Q4_K`/`Q5_K`: the totals of `RP` row pairs against one octet over all steps, `scale * (d * isum - dmin * msum)` added block by block.
#[inline(always)]
fn micro_k45<const RP: usize, const OP: usize>(
    t: NeonMm,
    xp: &ActivationPairs,
    wp: &WeightOctets,
    rp0: usize,
    octet: usize,
    p0: usize,
    steps: usize,
) -> [[F32x4; OP]; RP] {
    let (ints, bytes, floats) = weight_strides(IntFormat::Q5);
    let (xbytes, xfloats) = activation_strides(IntFormat::Q5);
    let zero_i = t.i32x4_load(&ZERO_INTS);
    let mut total = [[t.f32x4_load(&ZERO_FLOATS); OP]; RP];
    for step in 0..steps {
        let wcell = octet * steps + step;
        let xcell: [usize; RP] = std::array::from_fn(|i| (rp0 + i) * steps + step);
        let mut acc = [[zero_i; OP]; RP];
        for sub in 0..8 {
            let d = sub_block::<RP, OP, 4>(t, xp, wp, xcell, wcell, p0, sub * 4);
            for j in 0..OP {
                let sc = t.i32x4_load(ints4(
                    &wp.i,
                    wcell * ints + (sub * OCTET_PAIRS + p0 + j) * 4,
                ));
                for i in 0..RP {
                    acc[i][j] = acc[i][j] + d[i][j].mul_lo(sc);
                }
            }
        }
        for i in 0..RP {
            let high = t.i8x16_load(bytes16(&xp.b, xcell[i] * xbytes));
            let low = t.i8x16_load(bytes16(&xp.b, xcell[i] * xbytes + 16));
            let scale = t.f32x4_load(floats4(&xp.f, xcell[i] * xfloats));
            for j in 0..OP {
                let mn = t.i8x16_load(bytes16(&wp.b, wcell * bytes + (p0 + j) * 16));
                let msum = t.mmla(zero_i, high, mn).shift_left::<6>() + t.mmla(zero_i, low, mn);
                let d = t.f32x4_load(floats4(&wp.f, wcell * floats + (p0 + j) * 4));
                let dmin =
                    t.f32x4_load(floats4(&wp.f, wcell * floats + (OCTET_PAIRS + p0 + j) * 4));
                let value = scale * (d * acc[i][j].to_f32() - dmin * msum.to_f32());
                total[i][j] = total[i][j] + value;
            }
        }
    }
    total
}

/// `Q6_K`: as [`micro_k45`] with the offset term `32 * sum(scale * activation sum)` and sub-blocks of sixteen columns.
#[inline(always)]
fn micro_k6<const RP: usize, const OP: usize>(
    t: NeonMm,
    xp: &ActivationPairs,
    wp: &WeightOctets,
    rp0: usize,
    octet: usize,
    p0: usize,
    steps: usize,
) -> [[F32x4; OP]; RP] {
    let (ints, bytes, floats) = weight_strides(IntFormat::Q6);
    let (xbytes, xfloats) = activation_strides(IntFormat::Q6);
    let zero_i = t.i32x4_load(&ZERO_INTS);
    let mut total = [[t.f32x4_load(&ZERO_FLOATS); OP]; RP];
    for step in 0..steps {
        let wcell = octet * steps + step;
        let xcell: [usize; RP] = std::array::from_fn(|i| (rp0 + i) * steps + step);
        let mut acc = [[zero_i; OP]; RP];
        for sub in 0..16 {
            let d = sub_block::<RP, OP, 2>(t, xp, wp, xcell, wcell, p0, sub * 2);
            for j in 0..OP {
                let sc = t.i32x4_load(ints4(
                    &wp.i,
                    wcell * ints + (sub * OCTET_PAIRS + p0 + j) * 4,
                ));
                for i in 0..RP {
                    acc[i][j] = acc[i][j] + d[i][j].mul_lo(sc);
                }
            }
        }
        for i in 0..RP {
            let base = xcell[i] * xbytes;
            let high = [
                t.i8x16_load(bytes16(&xp.b, base)),
                t.i8x16_load(bytes16(&xp.b, base + 16)),
            ];
            let low = [
                t.i8x16_load(bytes16(&xp.b, base + 32)),
                t.i8x16_load(bytes16(&xp.b, base + 48)),
            ];
            let scale = t.f32x4_load(floats4(&xp.f, xcell[i] * xfloats));
            for j in 0..OP {
                let own = |half: usize| {
                    t.i8x16_load(bytes16(&wp.b, wcell * bytes + (p0 + j) * 32 + half * 16))
                };
                let (s0, s1) = (own(0), own(1));
                let offset = t
                    .mmla(t.mmla(zero_i, high[0], s0), high[1], s1)
                    .shift_left::<6>()
                    + t.mmla(t.mmla(zero_i, low[0], s0), low[1], s1);
                let isum = acc[i][j] - offset.shift_left::<5>();
                let d = t.f32x4_load(floats4(&wp.f, wcell * floats + (p0 + j) * 4));
                let value = scale * (d * isum.to_f32());
                total[i][j] = total[i][j] + value;
            }
        }
    }
    total
}

/// `Q8_0`: the block value is the sum over eight 32-column sub-blocks of `(weight scale * activation scale) * isum`, started from zero and added to the total.
#[inline(always)]
fn micro_q8<const RP: usize, const OP: usize>(
    t: NeonMm,
    xp: &ActivationPairs,
    wp: &WeightOctets,
    rp0: usize,
    octet: usize,
    p0: usize,
    steps: usize,
) -> [[F32x4; OP]; RP] {
    let (_, _, floats) = weight_strides(IntFormat::Q8);
    let (_, xfloats) = activation_strides(IntFormat::Q8);
    let zero_f = t.f32x4_load(&ZERO_FLOATS);
    let mut total = [[zero_f; OP]; RP];
    for step in 0..steps {
        let wcell = octet * steps + step;
        let xcell: [usize; RP] = std::array::from_fn(|i| (rp0 + i) * steps + step);
        let mut block = [[zero_f; OP]; RP];
        for sub in 0..8 {
            let d = sub_block::<RP, OP, 4>(t, xp, wp, xcell, wcell, p0, sub * 4);
            let xs: [_; RP] =
                std::array::from_fn(|i| t.f32x4_load(floats4(&xp.f, xcell[i] * xfloats + sub * 4)));
            for j in 0..OP {
                let q8 = t.f32x4_load(floats4(
                    &wp.f,
                    wcell * floats + (sub * OCTET_PAIRS + p0 + j) * 4,
                ));
                for i in 0..RP {
                    block[i][j] = block[i][j] + (q8 * xs[i]) * d[i][j].to_f32();
                }
            }
        }
        for i in 0..RP {
            for j in 0..OP {
                total[i][j] = total[i][j] + block[i][j];
            }
        }
    }
    total
}

/// `RP` row pairs against one octet, the format selecting the body.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn micro<const RP: usize, const OP: usize>(
    t: NeonMm,
    format: IntFormat,
    xp: &ActivationPairs,
    wp: &WeightOctets,
    rp0: usize,
    octet: usize,
    p0: usize,
    steps: usize,
) -> [[F32x4; OP]; RP] {
    match format {
        IntFormat::Q4 | IntFormat::Q5 => micro_k45::<RP, OP>(t, xp, wp, rp0, octet, p0, steps),
        IntFormat::Q6 => micro_k6::<RP, OP>(t, xp, wp, rp0, octet, p0, steps),
        IntFormat::Q8 => micro_q8::<RP, OP>(t, xp, wp, rp0, octet, p0, steps),
    }
}

/// **The rows against the octets** with `RP` row pairs and `OP` output pairs a micro tile: the rows are taken as pairs (a pair with one row outside the tile computes and discards it), `RP` pairs at a time and
/// the rest one pair, and each group of output pairs keeps its blocks in the cache across all the rows.
#[inline(always)]
fn rows_by_octets<const RP: usize, const OP: usize>(t: NeonMm, tile: Tile<'_>) {
    let (Some(xp), Some(wp)) = (tile.x.pairs.as_ref(), tile.octets) else {
        return;
    };
    let (format, steps, count, row0, row1) =
        (tile.format, tile.steps, tile.count, tile.row0, tile.row1);
    let answers = tile.answers;
    let (pairs0, pairs1) = (row0 / 2, row1.div_ceil(2));
    let mut emit = |rp: usize, octet: usize, p0: usize, quads: &[F32x4]| {
        for (j, quad) in quads.iter().enumerate() {
            for (lane, &value) in quad.to_array().iter().enumerate() {
                let (row, output) = (2 * rp + lane / 2, octet * OCTET + 2 * (p0 + j) + lane % 2);
                if (row0..row1).contains(&row) && output < count {
                    answers[(row - row0) * count + output] = value;
                }
            }
        }
    };
    for octet in 0..count.div_ceil(OCTET) {
        for p0 in (0..OCTET_PAIRS).step_by(OP) {
            let mut rp = pairs0;
            while rp < pairs1 {
                if rp + RP <= pairs1 {
                    let r = micro::<RP, OP>(t, format, xp, wp, rp, octet, p0, steps);
                    for (i, row) in r.iter().enumerate() {
                        emit(rp + i, octet, p0, row);
                    }
                    rp += RP;
                } else {
                    let r = micro::<1, OP>(t, format, xp, wp, rp, octet, p0, steps);
                    emit(rp, octet, p0, &r[0]);
                    rp += 1;
                }
            }
        }
    }
}

/// **The tile**: every row `row0..row1` against every output of the octets, the answers `rows x count` as the reference's tile writes them.
#[inline(always)]
pub(crate) fn tile(t: NeonMm, tile: Tile<'_>) {
    rows_by_octets::<2, 4>(t, tile)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **The octet re-lay is the same bytes at every kernel set** (permanent): `Q4`, `Q6` and `Q8` codes and metas of 1, 5, 8,
    /// 13 and 16 outputs (odd and short last octets, a pair with one output past `count`) over 1 and 3 blocks, re-laid at every
    /// kernel set of the machine (the scalar set copies eight bytes a chunk, the Advanced SIMD sets interleave two chunks a
    /// store): every set's codes, integers, bytes and floats are the scalar set's.
    ///
    /// **Mutation caught:** the interleave's two outputs swapped, the second chunk written at the first chunk's place.
    #[test]
    fn the_octet_relay_is_the_same_bytes_at_every_kernel_set() {
        let mut state = 0x5eed_u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let scalar = tenta_cpu_simd::Isa::configured()
            .kernel_sets()
            .find(|set| set.neon().is_none())
            .expect("a scalar set");
        for format in [IntFormat::Q4, IntFormat::Q6, IntFormat::Q8] {
            for count in [1_usize, 5, 8, 13, 16] {
                for steps in [1_usize, 3] {
                    let codes: Vec<i8> = (0..count * steps * 256).map(|_| next() as i8).collect();
                    let metas: Vec<Meta> = (0..count * steps)
                        .map(|_| {
                            let mut meta = EMPTY;
                            meta.d = (next() % 1000) as f32 / 999.0;
                            meta.dmin = (next() % 1000) as f32 / 777.0;
                            for v in &mut meta.sc {
                                *v = (next() % 64) as i32;
                            }
                            for v in &mut meta.mn {
                                *v = (next() % 64) as i32;
                            }
                            for v in &mut meta.q8 {
                                *v = (next() % 1000) as f32 / 8000.0;
                            }
                            meta
                        })
                        .collect();
                    let relay = |set| {
                        let octets = crate::encoder_kernels::at_kernel_set(set, || {
                            WeightOctets::new(format, &codes, &metas, count, steps)
                        });
                        let bits: Vec<u32> = octets.f.iter().map(|v| v.to_bits()).collect();
                        (octets.q, octets.i, octets.b, bits)
                    };
                    let reference = relay(scalar);
                    assert!(reference.0.iter().any(|v| *v != 0));
                    for set in tenta_cpu_simd::Isa::configured().kernel_sets() {
                        assert!(
                            relay(set) == reference,
                            "{format:?} {count} outputs {steps} blocks at {set:?}"
                        );
                    }
                }
            }
        }
    }

    /// **Octet re-lay timing** (run by hand): one 16-output tile over 4,096 columns, the re-lay at the scalar set and at the
    /// configured set and the tile's kernel at 12, 52 and 420 rows, single thread, best of 50: the re-lay's share of a product.
    #[test]
    #[ignore = "timing, run by hand"]
    fn octet_relay_timing() {
        let mut state = 0x1234_u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let scalar = tenta_cpu_simd::Isa::configured()
            .kernel_sets()
            .find(|set| set.neon().is_none())
            .expect("a scalar set");
        let (count, steps) = (16_usize, 16_usize);
        let columns = steps * 256;
        for format in [IntFormat::Q4, IntFormat::Q6, IntFormat::Q8] {
            let codes: Vec<i8> = (0..count * columns)
                .map(|_| match format {
                    IntFormat::Q4 => (next() % 16) as i8,
                    IntFormat::Q6 => (next() % 64) as i8,
                    _ => next() as i8,
                })
                .collect();
            let metas: Vec<Meta> = (0..count * steps)
                .map(|_| {
                    let mut meta = EMPTY;
                    meta.d = 0.01;
                    meta.dmin = 0.005;
                    for v in &mut meta.sc {
                        *v = (next() % 64) as i32;
                    }
                    for v in &mut meta.mn {
                        *v = (next() % 64) as i32;
                    }
                    meta.q8.fill(0.001);
                    meta
                })
                .collect();
            let best = |f: &mut dyn FnMut()| {
                (0..50)
                    .map(|_| {
                        let began = std::time::Instant::now();
                        f();
                        began.elapsed().as_secs_f64() * 1e6
                    })
                    .fold(f64::INFINITY, f64::min)
            };
            let relay_at = |set| {
                best(&mut || {
                    crate::encoder_kernels::at_kernel_set(set, || {
                        std::hint::black_box(WeightOctets::new(
                            format, &codes, &metas, count, steps,
                        ));
                    });
                })
            };
            let (plain, vector) = (
                relay_at(scalar),
                relay_at(tenta_cpu_simd::Isa::configured()),
            );
            let octets = WeightOctets::new(format, &codes, &metas, count, steps);
            for rows in [12_usize, 52, 420] {
                let inputs: Vec<f32> = (0..rows * columns)
                    .map(|_| (next() % 2001) as f32 / 1000.0 - 1.0)
                    .collect();
                let x = Activations::quantise(&inputs, rows, columns, format).expect("q8");
                let mut answers = vec![0.0_f32; rows * count];
                let kernel = best(&mut || {
                    tenta_cpu_simd::Isa::configured().dispatch(Tile {
                        format,
                        codes: &codes,
                        metas: &metas,
                        x: &x,
                        steps,
                        count,
                        answers: &mut answers,
                        row0: 0,
                        row1: rows,
                        octets: Some(&octets),
                        lanes: None,
                    });
                });
                eprintln!(
                    "RELAY {format:?} rows {rows:3}: scalar {plain:6.1} us, vector {vector:6.1} us, kernel {kernel:7.1} us, saved {:.1} % of re-lay and kernel",
                    100.0 * (plain - vector) / (plain + kernel)
                );
            }
        }
    }
}
