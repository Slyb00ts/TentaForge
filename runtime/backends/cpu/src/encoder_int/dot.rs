// =============================================================================
// File: dot.rs
// Description: The aarch64 byte-dot-product microkernel of the CPU encoder's integer products for a CPU without the integer matrix multiply: eight weight rows (outputs) interleaved four bytes at a time, an activation group applied to four outputs by one SDOT by element, one output a lane, so no sum across lanes exists and the per-block float epilogue is vector expressions over four outputs. Every output's value is the scalar reference's, bit for bit.
// Example: dot::tile(token, tile)
// =============================================================================

//! **Layout.** An octet is eight consecutive outputs. For every step, four-byte group (`kg`, 64 a step) and output quad (`oq`, 2 an octet) one 16-byte vector holds the four bytes of each of the quad's four
//! outputs, so one `SDOT` by element against the four-byte group of an activation row adds the four-product sums of four outputs into their own lanes. The activations are read in place: a 16-byte load holds four groups.
//!
//! **Integers.** A sub-block's sums accumulate in the lanes and are applied with the sub-block scale by one multiply-add; the minimum term of `Q4_K`/`Q5_K` (the offset of `Q6_K`) is the output lanes' metadata
//! times the splat activation sum. Exact `i32`, because integer sums do not depend on their grouping.
//!
//! **Floats.** The block value is the scalar body's formula on the four output lanes, written as separate vector multiplies and adds (never fused), and added to the running total in ascending block order.

use tenta_cpu_simd::NeonDot;
use tenta_cpu_simd::neon::{ByteDot, F32x4, I32x4};

use super::{Activations, EMPTY, IntFormat, Meta, Tile};

/// Outputs an octet holds.
const OCTET: usize = 8;
/// Output quads an octet holds.
const QUADS: usize = OCTET / 4;
/// Bytes of codes a (octet, step) keeps.
const CELL_BYTES: usize = 64 * QUADS * 16;

/// Per (octet, step): the `i32` lanes (`Q4_K`/`Q5_K`: eight sub-blocks x two quads of scales, then of minima; `Q6_K`: sixteen x two quads of scales) and the floats (`Q4_K`/`Q5_K`: `d` and `dmin` of two quads; `Q6_K`: `d`; `Q8_0`: eight x two quads of scales).
fn strides(format: IntFormat) -> (usize, usize) {
    match format {
        IntFormat::Q4 | IntFormat::Q5 => (2 * 8 * QUADS * 4, 2 * QUADS * 4),
        IntFormat::Q6 => (16 * QUADS * 4, QUADS * 4),
        IntFormat::Q8 => (0, 8 * QUADS * 4),
    }
}

/// The weights of every octet of a tile.
pub(crate) struct WeightLanes {
    q: Vec<i8>,
    i: Vec<i32>,
    f: Vec<f32>,
}

/// **What [`WeightLanes::new`] allocates** for `count` outputs of `steps` blocks at `format`.
pub(super) fn lanes_bytes(
    format: IntFormat,
    count: usize,
    steps: usize,
    page: u64,
) -> std::io::Result<u64> {
    let cells = count.div_ceil(OCTET) * steps;
    let (ints, floats) = strides(format);
    Ok(super::page_charge(cells, CELL_BYTES, page)?
        + super::page_charge(cells * ints, 4, page)?
        + super::page_charge(cells * floats, 4, page)?)
}

impl WeightLanes {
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
        let (ints, floats) = strides(format);
        let mut q = vec![0_i8; octets * steps * CELL_BYTES];
        let mut i = vec![0_i32; octets * steps * ints];
        let mut f = vec![0.0_f32; octets * steps * floats];
        for output in 0..count {
            let (octet, within) = (output / OCTET, output % OCTET);
            let (quad, lane) = (within / 4, within % 4);
            for step in 0..steps {
                let cell = octet * steps + step;
                let block = &codes[output * columns + step * 256..][..256];
                for kg in 0..64 {
                    let at = ((cell * 64 + kg) * QUADS + quad) * 16 + lane * 4;
                    q[at..at + 4].copy_from_slice(&block[kg * 4..kg * 4 + 4]);
                }
                let meta: &Meta = metas.get(output * steps + step).unwrap_or(&EMPTY);
                let (iv, fv) = (
                    &mut i[cell * ints..(cell + 1) * ints],
                    &mut f[cell * floats..(cell + 1) * floats],
                );
                match format {
                    IntFormat::Q4 | IntFormat::Q5 => {
                        for sub in 0..8 {
                            iv[(sub * QUADS + quad) * 4 + lane] = meta.sc[sub];
                            iv[64 + (sub * QUADS + quad) * 4 + lane] = meta.mn[sub];
                        }
                        fv[quad * 4 + lane] = meta.d;
                        fv[8 + quad * 4 + lane] = meta.dmin;
                    }
                    IntFormat::Q6 => {
                        for sub in 0..16 {
                            iv[(sub * QUADS + quad) * 4 + lane] = meta.sc[sub];
                        }
                        fv[quad * 4 + lane] = meta.d;
                    }
                    IntFormat::Q8 => {
                        for sub in 0..8 {
                            fv[(sub * QUADS + quad) * 4 + lane] = meta.q8[sub];
                        }
                    }
                }
            }
        }
        Self { q, i, f }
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

/// The sums of `VECTORS` consecutive 16-byte activation loads (four four-byte groups each) of `R` rows against both output quads of the octet cell `wcell`: `d[r][quad]` holds the four outputs' sums.
#[allow(clippy::needless_range_loop)]
// constant bounds: the loops unroll into a straight line of SDOTs, and a loop variable indexes two arrays
#[inline(always)]
fn groups<const R: usize, const VECTORS: usize>(
    t: NeonDot,
    x: &Activations,
    wp: &WeightLanes,
    rows: [usize; R],
    step: usize,
    wcell: usize,
    first_vector: usize,
) -> [[I32x4; QUADS]; R] {
    let mut d = [[t.i32x4_load(&ZERO_INTS); QUADS]; R];
    for v in first_vector..first_vector + VECTORS {
        let xv: [_; R] = std::array::from_fn(|r| {
            t.i8x16_load(bytes16(&x.q, rows[r] * x.columns + step * 256 + v * 16))
        });
        for quad in 0..QUADS {
            let w = |idx: usize| {
                t.i8x16_load(bytes16(
                    &wp.q,
                    wcell * CELL_BYTES + ((v * 4 + idx) * QUADS + quad) * 16,
                ))
            };
            let (w0, w1, w2, w3) = (w(0), w(1), w(2), w(3));
            for r in 0..R {
                d[r][quad] = t.dot_lane::<0>(d[r][quad], w0, xv[r]);
                d[r][quad] = t.dot_lane::<1>(d[r][quad], w1, xv[r]);
                d[r][quad] = t.dot_lane::<2>(d[r][quad], w2, xv[r]);
                d[r][quad] = t.dot_lane::<3>(d[r][quad], w3, xv[r]);
            }
        }
    }
    d
}

/// `Q4_K`/`Q5_K`: the totals of `R` rows against one octet over all steps.
#[inline(always)]
fn micro_k45<const R: usize>(
    t: NeonDot,
    x: &Activations,
    wp: &WeightLanes,
    rows: [usize; R],
    octet: usize,
    steps: usize,
) -> [[F32x4; QUADS]; R] {
    let (ints, floats) = strides(IntFormat::Q5);
    let zero_i = t.i32x4_load(&ZERO_INTS);
    let mut total = [[t.f32x4_load(&ZERO_FLOATS); QUADS]; R];
    for step in 0..steps {
        let wcell = octet * steps + step;
        let mut acc = [[zero_i; QUADS]; R];
        let mut msum = [[zero_i; QUADS]; R];
        for sub in 0..8 {
            let d = groups::<R, 2>(t, x, wp, rows, step, wcell, sub * 2);
            let sums: [_; R] = std::array::from_fn(|r| {
                let at = (rows[r] * x.columns + step * 256) / 16 + 2 * sub;
                t.i32x4_splat(x.sums[at] + x.sums[at + 1])
            });
            for quad in 0..QUADS {
                let sc = t.i32x4_load(ints4(&wp.i, wcell * ints + (sub * QUADS + quad) * 4));
                let mn = t.i32x4_load(ints4(&wp.i, wcell * ints + 64 + (sub * QUADS + quad) * 4));
                for r in 0..R {
                    acc[r][quad] = acc[r][quad] + d[r][quad].mul_lo(sc);
                    msum[r][quad] = msum[r][quad] + mn.mul_lo(sums[r]);
                }
            }
        }
        for r in 0..R {
            let scale = t.f32x4_splat(x.scale[rows[r] * steps + step]);
            for quad in 0..QUADS {
                let d = t.f32x4_load(floats4(&wp.f, wcell * floats + quad * 4));
                let dmin = t.f32x4_load(floats4(&wp.f, wcell * floats + 8 + quad * 4));
                let value = scale * (d * acc[r][quad].to_f32() - dmin * msum[r][quad].to_f32());
                total[r][quad] = total[r][quad] + value;
            }
        }
    }
    total
}

/// `Q6_K`: as [`micro_k45`] with the offset term `32 * sum(scale * activation sum)` and sub-blocks of sixteen columns.
#[inline(always)]
fn micro_k6<const R: usize>(
    t: NeonDot,
    x: &Activations,
    wp: &WeightLanes,
    rows: [usize; R],
    octet: usize,
    steps: usize,
) -> [[F32x4; QUADS]; R] {
    let (ints, floats) = strides(IntFormat::Q6);
    let zero_i = t.i32x4_load(&ZERO_INTS);
    let thirty_two = t.i32x4_splat(32);
    let mut total = [[t.f32x4_load(&ZERO_FLOATS); QUADS]; R];
    for step in 0..steps {
        let wcell = octet * steps + step;
        let mut acc = [[zero_i; QUADS]; R];
        let mut offset = [[zero_i; QUADS]; R];
        for sub in 0..16 {
            // sixteen columns are the four groups of one activation load
            let d = groups::<R, 1>(t, x, wp, rows, step, wcell, sub);
            let sums: [_; R] = std::array::from_fn(|r| {
                t.i32x4_splat(x.sums[(rows[r] * x.columns + step * 256) / 16 + sub])
            });
            for quad in 0..QUADS {
                let sc = t.i32x4_load(ints4(&wp.i, wcell * ints + (sub * QUADS + quad) * 4));
                for r in 0..R {
                    acc[r][quad] = acc[r][quad] + d[r][quad].mul_lo(sc);
                    offset[r][quad] = offset[r][quad] + sc.mul_lo(sums[r]);
                }
            }
        }
        for r in 0..R {
            let scale = t.f32x4_splat(x.scale[rows[r] * steps + step]);
            for quad in 0..QUADS {
                let d = t.f32x4_load(floats4(&wp.f, wcell * floats + quad * 4));
                let isum = acc[r][quad] - thirty_two.mul_lo(offset[r][quad]);
                let value = scale * (d * isum.to_f32());
                total[r][quad] = total[r][quad] + value;
            }
        }
    }
    total
}

/// `Q8_0`: the block value is the sum over eight 32-column sub-blocks of `(weight scale * activation scale) * isum`, started from zero and added to the total.
#[inline(always)]
fn micro_q8<const R: usize>(
    t: NeonDot,
    x: &Activations,
    wp: &WeightLanes,
    rows: [usize; R],
    octet: usize,
    steps: usize,
) -> [[F32x4; QUADS]; R] {
    let (_, floats) = strides(IntFormat::Q8);
    let zero_f = t.f32x4_load(&ZERO_FLOATS);
    let mut total = [[zero_f; QUADS]; R];
    for step in 0..steps {
        let wcell = octet * steps + step;
        let mut block = [[zero_f; QUADS]; R];
        for sub in 0..8 {
            let d = groups::<R, 2>(t, x, wp, rows, step, wcell, sub * 2);
            let xs: [_; R] = std::array::from_fn(|r| {
                t.f32x4_splat(x.scale[(rows[r] * x.columns + step * 256 + sub * 32) / 32])
            });
            for quad in 0..QUADS {
                let q8 = t.f32x4_load(floats4(&wp.f, wcell * floats + (sub * QUADS + quad) * 4));
                for r in 0..R {
                    block[r][quad] = block[r][quad] + (q8 * xs[r]) * d[r][quad].to_f32();
                }
            }
        }
        for r in 0..R {
            for quad in 0..QUADS {
                total[r][quad] = total[r][quad] + block[r][quad];
            }
        }
    }
    total
}

/// `R` rows against one octet, the format selecting the body.
#[inline(always)]
fn micro<const R: usize>(
    t: NeonDot,
    format: IntFormat,
    x: &Activations,
    wp: &WeightLanes,
    rows: [usize; R],
    octet: usize,
    steps: usize,
) -> [[F32x4; QUADS]; R] {
    match format {
        IntFormat::Q4 | IntFormat::Q5 => micro_k45::<R>(t, x, wp, rows, octet, steps),
        IntFormat::Q6 => micro_k6::<R>(t, x, wp, rows, octet, steps),
        IntFormat::Q8 => micro_q8::<R>(t, x, wp, rows, octet, steps),
    }
}

/// **The tile**: every row `row0..row1` against every output of the octets, the answers `rows x count` as the reference's tile writes them; two rows at a time, the last one alone.
#[inline(always)]
pub(crate) fn tile(t: NeonDot, tile: Tile<'_>) {
    let Some(wp) = tile.lanes else {
        return;
    };
    let (format, steps, count, row0, row1) =
        (tile.format, tile.steps, tile.count, tile.row0, tile.row1);
    let (x, answers) = (tile.x, tile.answers);
    let mut emit = |row: usize, octet: usize, quads: &[F32x4; QUADS]| {
        for (quad, values) in quads.iter().enumerate() {
            for (lane, &value) in values.to_array().iter().enumerate() {
                let output = octet * OCTET + quad * 4 + lane;
                if output < count {
                    answers[(row - row0) * count + output] = value;
                }
            }
        }
    };
    for octet in 0..count.div_ceil(OCTET) {
        let mut row = row0;
        while row < row1 {
            if row + 2 <= row1 {
                let r = micro::<2>(t, format, x, wp, [row, row + 1], octet, steps);
                emit(row, octet, &r[0]);
                emit(row + 1, octet, &r[1]);
                row += 2;
            } else {
                let r = micro::<1>(t, format, x, wp, [row], octet, steps);
                emit(row, octet, &r[0]);
                row += 1;
            }
        }
    }
}
