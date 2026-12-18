// =============================================================================
// File: voxcpm2_device_tests.rs
// Description: VoxCPM2's programs on the card (ADR-0071): every operation of `VoxOps` held to the host's `f32`
//              definition in the program's own order (exact where the order is the host's, within the reciprocal's and
//              square root's ulp where those approximate), and both attentions held to a binary64 softmax over the
//              half-precision cache through each seat's block table, a record's rows the same bits alone and beside
//              other seats' records.
// Example: cargo test --release -p tenta-backend-amd --features amd voxcpm2_device_tests -- --ignored --test-threads=1
// =============================================================================

use crate::discovery::Device;
use crate::kernels::program::{Dispatch, Program};
use crate::kernels::qwen::DispatchRunner;
use crate::memory::{MemoryBuffer, MemoryKind};
use crate::plugin::image_rows::half_to_f32;
use crate::submit::NativeContext;

const OP_ADD_NORM: u32 = 0;
const OP_ROPE_KV: u32 = 1;
const OP_TOKENS: u32 = 2;
const OP_SCATTER: u32 = 3;
const OP_BIAS_ACT: u32 = 4;
const OP_SILU_MUL: u32 = 5;
const OP_CFG_EULER: u32 = 6;
const OP_SMALL: u32 = 7;
const OP_DEPTHWISE: u32 = 8;
const OP_KEEP: u32 = 9;
const OP_UP_GATHER: u32 = 10;
const OP_LAST: u32 = 11;
const OP_IM2COL: u32 = 12;
const OP_DENSE: u32 = 13;

fn card() -> NativeContext {
    NativeContext::open(Device::First).expect("card 0")
}

/// A zeroed buffer of `bytes` holding `values` from its start.
fn buffer(context: &NativeContext, bytes: usize, values: &[f32]) -> MemoryBuffer {
    let size = (bytes.max(values.len() * 4) as u64)
        .max(4)
        .next_multiple_of(4096);
    let mut buffer =
        MemoryBuffer::allocate(context, size, MemoryKind::DeviceData).expect("a buffer");
    buffer.zero().expect("zeroed");
    buffer.write_f32(0, values).expect("written");
    buffer
}

fn words_buffer(context: &NativeContext, words: &[u32]) -> MemoryBuffer {
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let size = (bytes.len() as u64).max(4).next_multiple_of(4096);
    let mut buffer =
        MemoryBuffer::allocate(context, size, MemoryKind::DeviceData).expect("a buffer");
    buffer.zero().expect("zeroed");
    buffer.write(0, &bytes).expect("written");
    buffer
}

fn read(buffer: &MemoryBuffer, count: usize) -> Vec<f32> {
    buffer.read_f32(0, count).expect("read")
}

/// The dispatch of one operation over `rows` rows of `width`, `shift` the tiles of 256 a row as a shift.
fn vox(op: u32, rows: usize, width: usize, shift: u32, a: [u64; 8], w: &[u32]) -> Dispatch {
    let mut arguments = vec![
        (0, u64::from(op) | ((rows as u64) << 32)),
        (8, width as u64 | (u64::from(shift) << 32)),
    ];
    for (index, address) in a.iter().enumerate() {
        arguments.push((0x10 + 8 * index, *address));
    }
    let mut words = [0_u32; 16];
    words[..w.len()].copy_from_slice(w);
    for pair in 0..8 {
        arguments.push((
            0x50 + 8 * pair,
            u64::from(words[2 * pair]) | (u64::from(words[2 * pair + 1]) << 32),
        ));
    }
    Dispatch {
        program: Program::VoxOps,
        workgroups: (rows << shift) as u32,
        barrier: true,
        arguments,
    }
}

fn run(context: &NativeContext, plan: &[Dispatch]) {
    DispatchRunner::open_on(context.clone())
        .expect("a runner")
        .submit(plan)
        .expect("submitted");
}

/// The tiles of 256 a row of `width`, as a shift.
fn shift_of(width: usize) -> u32 {
    width.div_ceil(256).next_power_of_two().trailing_zeros()
}

/// A deterministic spread of values in `[-scale, scale)`.
fn values(count: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    (0..count)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            ((state >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * scale
        })
        .collect()
}

/// The products' lane-major tile's byte offset of value `(t, c)` of rows `width` wide.
fn tile_at(t: usize, c: usize, width: usize) -> usize {
    let slot = [0, 2, 1, 3, 4, 6, 5, 7][c % 8];
    (t / 16) * width * 32
        + (t % 16) * 16
        + (c / 128) * 4096
        + ((c % 128) / 16) * 512
        + ((c % 16) / 8) * 256
        + slot * 2
}

fn tile_value(buffer: &MemoryBuffer, t: usize, c: usize, width: usize) -> f32 {
    let mut bytes = [0_u8; 2];
    buffer.read(tile_at(t, c, width), &mut bytes).expect("read");
    half_to_f32(u16::from_le_bytes(bytes))
}

/// `f32` to half, nearest even (the device's `v_cvt_f16_f32`), for values in the normal half range.
fn to_half(value: f32) -> f32 {
    half_to_f32(half_bits(value))
}

fn half_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exponent = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let mantissa = bits & 0x7f_ffff;
    if exponent <= 0 {
        // subnormal halves: shift the full significand
        let shift = 14 - exponent;
        if shift > 24 {
            return sign;
        }
        let full = mantissa | 0x80_0000;
        let kept = full >> shift;
        let rest = full & ((1 << shift) - 1);
        let half = 1 << (shift - 1);
        let rounded = kept + u32::from(rest > half || (rest == half && kept & 1 == 1));
        return sign | rounded as u16;
    }
    let kept = mantissa >> 13;
    let rest = mantissa & 0x1fff;
    let mut out = ((exponent as u32) << 10) | kept;
    if rest > 0x1000 || (rest == 0x1000 && kept & 1 == 1) {
        out += 1;
    }
    sign | out as u16
}

/// The program's quarter-turn sine (`kernel-forge`'s `vox::sine`), its operations in order; its constants are written
/// as the program's source writes them, so the two read the same `f32`s.
#[allow(clippy::excessive_precision)]
fn sine(y: f32) -> f32 {
    let k = (y * std::f32::consts::FRAC_2_PI).round_ties_even();
    let mut r = (-k).mul_add(1.570_312_5, y);
    r = (-k).mul_add(4.837_512_969_970_703e-4, r);
    r = (-k).mul_add(7.549_789_954_891_882e-8, r);
    let q = k as i32;
    let z = r * r;
    let mut t = z.mul_add(-1.951_529_589_1e-4, 8.332_160_873_6e-3);
    t = z.mul_add(t, -1.666_665_461_1e-1);
    t *= z;
    let s = r.mul_add(t, r);
    let mut u = z.mul_add(2.443_315_711_809_948e-5, -1.388_731_625_493_765e-3);
    u = z.mul_add(u, 4.166_664_568_298_827e-2);
    u = u * z * z;
    let c = (-0.5_f32).mul_add(z, 1.0) + u;
    let v = if q & 1 != 0 { c } else { s };
    if q & 2 != 0 { -v } else { v }
}

fn snake(x: f32, alpha: f32) -> f32 {
    let s = sine(alpha * x);
    x + (1.0 / (alpha + 1e-9)) * (s * s)
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// `|got - want| <= tolerance · max(1, |want|)` for every value, the worst printed.
fn close(name: &str, got: &[f32], want: &[f32], tolerance: f32) {
    assert_eq!(got.len(), want.len(), "{name}: lengths");
    let mut worst = (0.0_f32, 0);
    for (index, (g, w)) in got.iter().zip(want).enumerate() {
        let error = (g - w).abs() / w.abs().max(1.0);
        assert!(
            error.is_finite() || g == w,
            "{name}[{index}]: {g} against {w}"
        );
        if error > worst.0 {
            worst = (error, index);
        }
    }
    println!("{name}: worst {:.3e} at {}", worst.0, worst.1);
    assert!(
        worst.0 <= tolerance,
        "{name}[{}]: {} against {} ({:.3e})",
        worst.1,
        got[worst.1],
        want[worst.1],
        worst.0
    );
}

/// **The add and norm**: three rows of 2,048, the delta added into the hidden rows (exactly) and the norm's `f32` rows
/// and tile within the reciprocal square root's ulp of the host's sum in the program's order.
#[test]
#[ignore = "needs the first card"]
fn the_add_and_norm_answer_the_hosts_rows() {
    const ROWS: usize = 3;
    const WIDTH: usize = 2048;
    let context = card();
    let hidden = values(ROWS * WIDTH, 1, 2.0);
    let delta = values(ROWS * WIDTH, 2, 1.0);
    let weight = values(WIDTH, 3, 1.5);
    let eps = 1e-6_f32;
    let h = buffer(&context, 0, &hidden);
    let d = buffer(&context, 0, &delta);
    let wt = buffer(&context, 0, &weight);
    let out = buffer(&context, ROWS * WIDTH * 4, &[]);
    let tile = buffer(&context, 16 * WIDTH * 2, &[]);
    run(
        &context,
        &[vox(
            OP_ADD_NORM,
            ROWS,
            WIDTH,
            0,
            [h.va(), d.va(), wt.va(), out.va(), tile.va(), 0, 0, 0],
            &[
                eps.to_bits(),
                0b111,
                WIDTH as u32,
                (1.0 / WIDTH as f32).to_bits(),
            ],
        )],
    );
    let mut sum_rows = Vec::new();
    let mut want = Vec::new();
    for row in 0..ROWS {
        let x: Vec<f32> = (0..WIDTH)
            .map(|c| hidden[row * WIDTH + c] + delta[row * WIDTH + c])
            .collect();
        sum_rows.extend_from_slice(&x);
        // each thread's squares, its eight values ascending; then lane l of a wave sums threads 8l..8l+7 and the
        // wave its 32 lanes
        let lanes: Vec<f32> = (0..256)
            .map(|thread| {
                (0..8).fold(0.0_f32, |acc, k| {
                    let v = x[256 * k + thread];
                    v.mul_add(v, acc)
                })
            })
            .collect();
        let total = (0..32).fold(0.0_f32, |acc, lane| {
            acc + (1..8).fold(lanes[8 * lane], |s, i| s + lanes[8 * lane + i])
        });
        let scale = 1.0 / ((1.0 / WIDTH as f32) * total + eps).sqrt();
        want.extend(x.iter().zip(&weight).map(|(v, w)| v * scale * w));
    }
    close("added", &read(&h, ROWS * WIDTH), &sum_rows, 0.0);
    let got = read(&out, ROWS * WIDTH);
    close("normed", &got, &want, 1e-6);
    let tiled: Vec<f32> = (0..ROWS * WIDTH)
        .map(|i| tile_value(&tile, i / WIDTH, i % WIDTH, WIDTH))
        .collect();
    let halved: Vec<f32> = got.iter().map(|v| to_half(*v)).collect();
    close("normed tile", &tiled, &halved, 0.0);
}

/// **The rotation and the cache append**: two rows at their own positions through their own block lists; the rotated
/// queries exact (fused as the host's), the keys and values the halves of the host's rotation and rows.
#[test]
#[ignore = "needs the first card"]
fn the_rotation_and_append_write_the_hosts_rows() {
    const ROW: usize = 2560;
    let context = card();
    let rows = values(2 * ROW, 4, 3.0);
    let positions = [37_u32, 5];
    let table: Vec<f32> = (0..64)
        .flat_map(|p| {
            let angles: Vec<f32> = (0..64).map(|i| p as f32 * 0.01 * (i + 1) as f32).collect();
            angles
                .iter()
                .map(|a| a.cos())
                .chain(angles.iter().map(|a| a.sin()))
                .collect::<Vec<_>>()
        })
        .collect();
    // seat 0's blocks 3, 6, 1; seat 1's 4
    let lists = words_buffer(&context, &[3, 6, 1, 4]);
    let records = words_buffer(
        &context,
        &[
            positions[0],
            0,
            0,
            positions[0],
            positions[1],
            3,
            0,
            positions[1],
        ],
    );
    let input = buffer(&context, 0, &rows);
    let cos_sin = buffer(&context, 0, &table);
    let keys = buffer(&context, 8 * 16 * 256 * 2, &[]);
    let vals = buffer(&context, 8 * 16 * 256 * 2, &[]);
    let queries = buffer(&context, 2 * 2048 * 4, &[]);
    run(
        &context,
        &[vox(
            OP_ROPE_KV,
            2,
            ROW,
            0,
            [
                input.va(),
                records.va(),
                cos_sin.va(),
                keys.va(),
                vals.va(),
                lists.va(),
                queries.va(),
                0,
            ],
            &[1],
        )],
    );
    let got_q = read(&queries, 2 * 2048);
    let mut want_q = vec![0.0; 2 * 2048];
    let blocks = [[3_usize, 6, 1], [4, 0, 0]];
    for (row, &position) in positions.iter().enumerate() {
        let p = position as usize;
        let block = blocks[row][p / 16];
        let at = (block * 16 + p % 16) * 256;
        for head in 0..18 {
            for i in 0..64 {
                let a = rows[row * ROW + head * 128 + i];
                let b = rows[row * ROW + head * 128 + i + 64];
                let (c, s) = (table[p * 128 + i], table[p * 128 + 64 + i]);
                let ra = (-b).mul_add(s, a * c);
                let rb = a.mul_add(s, b * c);
                if head < 16 {
                    want_q[row * 2048 + head * 128 + i] = ra;
                    want_q[row * 2048 + head * 128 + i + 64] = rb;
                } else {
                    let k = (head - 16) * 128 + i;
                    let mut bytes = [0_u8; 4];
                    keys.read((at + k) * 2, &mut bytes[..2]).expect("read");
                    keys.read((at + k + 64) * 2, &mut bytes[2..]).expect("read");
                    assert_eq!(
                        half_to_f32(u16::from_le_bytes([bytes[0], bytes[1]])),
                        to_half(ra),
                        "key {row} {k}"
                    );
                    assert_eq!(
                        half_to_f32(u16::from_le_bytes([bytes[2], bytes[3]])),
                        to_half(rb),
                        "key {row} {k}+64"
                    );
                }
            }
        }
        for e in 0..256 {
            let mut bytes = [0_u8; 2];
            vals.read((at + e) * 2, &mut bytes).expect("read");
            assert_eq!(
                half_to_f32(u16::from_le_bytes(bytes)),
                to_half(rows[row * ROW + 2304 + e]),
                "value {row} {e}"
            );
        }
    }
    close("rotated queries", &got_q, &want_q, 0.0);
}

/// **The gathers, scatters, biases and activations, the gated SiLU and the in-projection**, each against the host's
/// rows; the copies and the in-projection exact, SiLU within its exponential's and reciprocal's error.
#[test]
#[ignore = "needs the first card"]
fn the_row_operations_answer_the_hosts_rows() {
    let context = card();
    // tokens: rows from three sources and a zero row, to f32 rows at a column offset and to the tile
    let width = 320;
    let sources: Vec<Vec<f32>> = (0..3).map(|s| values(4 * width, 10 + s, 2.0)).collect();
    let bufs: Vec<MemoryBuffer> = sources.iter().map(|s| buffer(&context, 0, s)).collect();
    let picks = [(2_u32, 1_u32), (0, 3), (7, 0), (1, 2), (0, 0)];
    let records = words_buffer(
        &context,
        &picks.iter().flat_map(|(s, r)| [*s, *r]).collect::<Vec<_>>(),
    );
    let out = buffer(&context, 5 * 400 * 4, &[]);
    let tile = buffer(&context, 16 * 384 * 2, &[]);
    let shift = shift_of(width);
    let a = [
        bufs[0].va(),
        bufs[1].va(),
        bufs[2].va(),
        0,
        records.va(),
        out.va(),
        0,
        0,
    ];
    let mut tile_args = a;
    tile_args[5] = tile.va();
    run(
        &context,
        &[
            vox(OP_TOKENS, 5, width, shift, a, &[400, 40, 0]),
            vox(OP_TOKENS, 5, width, shift, tile_args, &[384, 64, 1]),
        ],
    );
    let gathered = read(&out, 5 * 400);
    for (row, (source, at)) in picks.iter().enumerate() {
        for c in 0..width {
            let want = if *source < 3 {
                sources[*source as usize][*at as usize * width + c]
            } else {
                0.0
            };
            assert_eq!(gathered[row * 400 + 40 + c], want, "tokens {row} {c}");
            assert_eq!(
                tile_value(&tile, row, 64 + c, 384),
                to_half(want),
                "tokens tile {row} {c}"
            );
        }
    }

    // scatter: three rows to rows 4, 0, 2 of a wider output
    let rows = values(3 * width, 20, 1.0);
    let input = buffer(&context, 0, &rows);
    let index = words_buffer(&context, &[4, 0, 2]);
    let out = buffer(&context, 5 * 400 * 4, &[]);
    run(
        &context,
        &[vox(
            OP_SCATTER,
            3,
            width,
            shift,
            [input.va(), index.va(), out.va(), 0, 0, 0, 0, 0],
            &[400, 16],
        )],
    );
    let scattered = read(&out, 5 * 400);
    for (row, to) in [4_usize, 0, 2].into_iter().enumerate() {
        for c in 0..width {
            assert_eq!(
                scattered[to * 400 + 16 + c],
                rows[row * width + c],
                "scatter {row} {c}"
            );
        }
    }

    // bias and activation: SiLU into f32 rows (added) and the tile; the quantizer with a bias of period 64
    let width = 512;
    let shift = shift_of(width);
    let input = values(2 * 600, 21, 4.0);
    let bias = values(width, 22, 0.5);
    let start = values(2 * width, 23, 1.0);
    let i = buffer(&context, 0, &input);
    let b = buffer(&context, 0, &bias);
    let out = buffer(&context, 0, &start);
    let tile = buffer(&context, 16 * width * 2, &[]);
    let quantized = buffer(&context, 2 * width * 4, &[]);
    run(
        &context,
        &[
            vox(
                OP_BIAS_ACT,
                2,
                width,
                shift,
                [i.va(), b.va(), out.va(), tile.va(), 0, 0, 0, 0],
                &[600, width as u32, 0, 1, 0, 0b111, width as u32, 0, 0],
            ),
            vox(
                OP_BIAS_ACT,
                2,
                width,
                shift,
                [i.va(), b.va(), quantized.va(), 0, 0, 0, 0, 0],
                &[600, width as u32, 0, 2, 9.0_f32.to_bits(), 0b001, 0, 0, 64],
            ),
        ],
    );
    let mut want_silu = Vec::new();
    let mut want_added = Vec::new();
    let mut want_fsq = Vec::new();
    for row in 0..2 {
        for c in 0..width {
            let x = input[row * 600 + c] + bias[c];
            let s = silu(x);
            want_silu.push(s);
            want_added.push(start[row * width + c] + s);
            let q = input[row * 600 + c] + bias[c % 64];
            let t = tenta_numerics::tenta_tanh(f64::from(q)) as f32;
            want_fsq.push((t * 9.0).round_ties_even() / 9.0);
        }
    }
    close("silu added", &read(&out, 2 * width), &want_added, 2e-6);
    let tiled: Vec<f32> = (0..2 * width)
        .map(|k| tile_value(&tile, k / width, k % width, width))
        .collect();
    let halved: Vec<f32> = want_silu.iter().map(|v| to_half(*v)).collect();
    close("silu tile", &tiled, &halved, 1e-3);
    close("quantizer", &read(&quantized, 2 * width), &want_fsq, 0.0);

    // the gated SiLU
    let gate_up = values(3 * 2 * width, 24, 3.0);
    let g = buffer(&context, 0, &gate_up);
    let tile = buffer(&context, 16 * width * 2, &[]);
    run(
        &context,
        &[vox(
            OP_SILU_MUL,
            3,
            width,
            shift,
            [g.va(), tile.va(), 0, 0, 0, 0, 0, 0],
            &[],
        )],
    );
    let got: Vec<f32> = (0..3 * width)
        .map(|k| tile_value(&tile, k / width, k % width, width))
        .collect();
    let want: Vec<f32> = (0..3 * width)
        .map(|k| {
            let (row, c) = (k / width, k % width);
            to_half(silu(gate_up[row * 2 * width + c]) * gate_up[row * 2 * width + width + c])
        })
        .collect();
    close("gated silu", &got, &want, 1e-3);

    // the in-projection: 64 columns, 1,024 outputs, three rows, at a column offset of a wider output
    let width = 1024;
    let input = values(3 * 64, 25, 1.0);
    let weights = values(width * 64, 26, 0.2);
    let bias = values(width, 27, 0.1);
    let (i, w, b) = (
        buffer(&context, 0, &input),
        buffer(&context, 0, &weights),
        buffer(&context, 0, &bias),
    );
    let out = buffer(&context, 3 * 1100 * 4, &[]);
    run(
        &context,
        &[vox(
            OP_SMALL,
            3,
            width,
            shift_of(width),
            [i.va(), w.va(), b.va(), out.va(), 0, 0, 0, 0],
            &[1100, 50],
        )],
    );
    let got = read(&out, 3 * 1100);
    for row in 0..3 {
        for r in 0..width {
            let sum = (0..64).fold(0.0_f32, |acc, k| {
                input[row * 64 + k].mul_add(weights[r * 64 + k], acc)
            }) + bias[r];
            assert_eq!(got[row * 1100 + 50 + r], sum, "small {row} {r}");
        }
    }
}

/// **CFG-Zero* and the Euler step**: three guided seats in their own latent slots, against the host's sums in the
/// program's order (the quotient correctly rounded, so exact).
#[test]
#[ignore = "needs the first card"]
fn the_guided_euler_step_answers_the_hosts_latents() {
    let context = card();
    let velocities = values(3 * 2 * 256, 30, 2.0);
    let bias = values(64, 31, 0.3);
    let latents = values(5 * 256, 32, 1.0);
    let slots = [4_u32, 0, 2];
    let (dt, cfg) = (0.1_f32, 2.0_f32);
    let records = words_buffer(
        &context,
        &slots
            .iter()
            .flat_map(|s| [*s, dt.to_bits(), cfg.to_bits(), 0])
            .collect::<Vec<_>>(),
    );
    let v = buffer(&context, 0, &velocities);
    let b = buffer(&context, 0, &bias);
    let x = buffer(&context, 0, &latents);
    run(
        &context,
        &[vox(
            OP_CFG_EULER,
            3,
            256,
            0,
            [v.va(), b.va(), records.va(), x.va(), 0, 0, 0, 0],
            &[63],
        )],
    );
    let mut want = latents.clone();
    for (g, slot) in slots.iter().enumerate() {
        let c: Vec<f32> = (0..256)
            .map(|i| velocities[2 * g * 256 + i] + bias[i & 63])
            .collect();
        let u: Vec<f32> = (0..256)
            .map(|i| velocities[(2 * g + 1) * 256 + i] + bias[i & 63])
            .collect();
        let order = |terms: Vec<f32>| {
            (0..32).fold(0.0_f32, |acc, lane| {
                acc + (1..8).fold(terms[8 * lane], |s, i| s + terms[8 * lane + i])
            })
        };
        let dot = order((0..256).map(|i| c[i] * u[i]).collect());
        let norm = order((0..256).map(|i| u[i] * u[i]).collect()) + 1e-8;
        let st = dot / norm;
        for i in 0..256 {
            let su = u[i] * st;
            let mixed = su + cfg * (c[i] - su);
            want[*slot as usize * 256 + i] -= dt * mixed;
        }
    }
    close("euler", &read(&x, 5 * 256), &want, 0.0);
}

/// **The VAE's convolutions around its products**: the depthwise convolution (Snake before and after, a dilation of
/// three, two seats on their own contexts), the context keeping (the affine entry and Snake), the transposed
/// convolution's gather, the last convolution and its tanh, and the encoder's gather, each against the host's.
#[test]
#[ignore = "needs the first card"]
fn the_vae_operations_answer_the_hosts_rows() {
    let context = card();
    let channels = 96;
    let frames = 5;
    let seats = 2;
    let dilation = 3;
    let reach = 6 * dilation;
    let x = values(seats * frames * channels, 40, 1.5);
    let state = values(1000 + 2 * 3000, 41, 1.0);
    let bases = [3000_u32, 100];
    let offset = 7_u32;
    let weights = values(channels * 7, 42, 0.4);
    let bias = values(channels, 43, 0.1);
    let alpha_in: Vec<f32> = values(channels, 44, 0.5)
        .iter()
        .map(|a| a.abs() + 0.3)
        .collect();
    let alpha_out: Vec<f32> = values(channels, 45, 0.5)
        .iter()
        .map(|a| a.abs() + 0.3)
        .collect();
    let (xb, sb, wb, bb, ai, ao) = (
        buffer(&context, 0, &x),
        buffer(&context, 0, &state),
        buffer(&context, 0, &weights),
        buffer(&context, 0, &bias),
        buffer(&context, 0, &alpha_in),
        buffer(&context, 0, &alpha_out),
    );
    let base_buffer = words_buffer(&context, &bases);
    let out = buffer(&context, seats * frames * channels * 4, &[]);
    let rows = seats * frames;
    run(
        &context,
        &[vox(
            OP_DEPTHWISE,
            rows,
            channels,
            0,
            [
                xb.va(),
                base_buffer.va(),
                sb.va(),
                wb.va(),
                bb.va(),
                ai.va(),
                ao.va(),
                out.va(),
            ],
            &[frames as u32, dilation as u32, offset, 0b011],
        )],
    );
    let ext = |seat: usize, e: usize, c: usize, reach: usize, pre: Option<f32>| -> f32 {
        if e < reach {
            state[bases[seat] as usize + offset as usize + e * channels + c]
        } else {
            let v = x[(e - reach + seat * frames) * channels + c];
            pre.map_or(v, |alpha| snake(v, alpha))
        }
    };
    let mut want = Vec::new();
    for row in 0..rows {
        let (seat, t) = (row / frames, row % frames);
        for c in 0..channels {
            let acc = (0..7).fold(0.0_f32, |acc, j| {
                weights[c * 7 + j].mul_add(
                    ext(seat, t + j * dilation, c, reach, Some(alpha_in[c])),
                    acc,
                )
            }) + bias[c];
            want.push(snake(acc, alpha_out[c]));
        }
    }
    close("depthwise", &read(&out, rows * channels), &want, 2e-6);

    // keep: each seat's last `reach` frames of `kept ++ snake(x scale + shift)`
    let scale = values(channels, 46, 1.0);
    let shift = values(channels, 47, 0.2);
    let kept = buffer(&context, 0, &state);
    run(
        &context,
        &[vox(
            OP_KEEP,
            seats,
            channels,
            0,
            [
                xb.va(),
                base_buffer.va(),
                kept.va(),
                buffer(&context, 0, &scale).va(),
                buffer(&context, 0, &shift).va(),
                ai.va(),
                0,
                0,
            ],
            &[frames as u32, reach as u32, offset, 0b11],
        )],
    );
    let mut want_state = state.clone();
    for seat in 0..seats {
        let base = bases[seat] as usize + offset as usize;
        let joined: Vec<f32> = (0..reach + frames)
            .flat_map(|e| (0..channels).map(move |c| (e, c)))
            .map(|(e, c)| {
                if e < reach {
                    state[base + e * channels + c]
                } else {
                    let v = x[(e - reach + seat * frames) * channels + c] * scale[c] + shift[c];
                    snake(v, alpha_in[c])
                }
            })
            .collect();
        want_state[base..base + reach * channels]
            .copy_from_slice(&joined[frames * channels..(frames + reach) * channels]);
    }
    close("keep", &read(&kept, state.len()), &want_state, 2e-6);

    // the transposed convolution's gather: [y[t], y[t - 1]], y[-1] the seat's kept frame
    let kept_at = 11_u32;
    let out = buffer(&context, rows * 2 * channels * 4, &[]);
    run(
        &context,
        &[vox(
            OP_UP_GATHER,
            rows,
            2 * channels,
            shift_of(2 * channels),
            [
                xb.va(),
                base_buffer.va(),
                sb.va(),
                buffer(&context, 0, &scale).va(),
                buffer(&context, 0, &shift).va(),
                ai.va(),
                out.va(),
                0,
            ],
            &[frames as u32, kept_at, channels as u32, 0],
        )],
    );
    let y = |row: usize, c: usize| snake(x[row * channels + c] * scale[c] + shift[c], alpha_in[c]);
    let mut want = Vec::new();
    for row in 0..rows {
        let (seat, t) = (row / frames, row % frames);
        for c in 0..channels {
            want.push(y(row, c));
        }
        for c in 0..channels {
            want.push(if t == 0 {
                state[bases[seat] as usize + kept_at as usize + c]
            } else {
                y(row - 1, c)
            });
        }
    }
    close("up gather", &read(&out, rows * 2 * channels), &want, 2e-6);

    // the last convolution: a sample a frame, every channel's seven taps, tanh in binary64
    let last_w = values(channels * 7, 48, 0.1);
    let b_last = 0.05_f32;
    let out = buffer(&context, rows * 4, &[]);
    run(
        &context,
        &[vox(
            OP_LAST,
            1,
            rows,
            shift_of(rows),
            [
                xb.va(),
                base_buffer.va(),
                sb.va(),
                buffer(&context, 0, &last_w).va(),
                ai.va(),
                out.va(),
                0,
                0,
            ],
            &[channels as u32, frames as u32, offset, b_last.to_bits()],
        )],
    );
    let mut want = Vec::new();
    for n in 0..rows {
        let (seat, t) = (n / frames, n % frames);
        let mut acc = 0.0_f32;
        for c in 0..channels {
            for j in 0..7 {
                acc = last_w[c * 7 + j].mul_add(ext(seat, t + j, c, 6, Some(alpha_in[c])), acc);
            }
        }
        want.push(tenta_numerics::tenta_tanh(f64::from(b_last + acc)) as f32);
    }
    close("last", &read(&out, rows), &want, 4e-6);

    // the encoder's gather: kernel 4, stride 2, padding 2, Snake, a width past the inputs' taps
    let inputs = 48;
    let input_frames = 9;
    let source = values(input_frames * inputs, 49, 1.0);
    let alpha = &alpha_in[..inputs];
    // (output frame t reads input frames 2t - 2 to 2t + 1: four output frames reach the ninth input frame)
    let out_frames = 4;
    let width = 256;
    let out = buffer(&context, out_frames * width * 4, &[]);
    run(
        &context,
        &[vox(
            OP_IM2COL,
            out_frames,
            width,
            0,
            [
                buffer(&context, 0, &source).va(),
                ai.va(),
                out.va(),
                0,
                0,
                0,
                0,
                0,
            ],
            &[inputs as u32, 4, 2, 2, 1],
        )],
    );
    let mut want = vec![0.0; out_frames * width];
    for t in 0..out_frames {
        for i in 0..inputs {
            for tap in 0..4 {
                let f = t * 2 + tap;
                if f >= 2 {
                    want[t * width + i * 4 + tap] = snake(source[(f - 2) * inputs + i], alpha[i]);
                }
            }
        }
    }
    close("im2col", &read(&out, out_frames * width), &want, 2e-6);
}

/// **A row's product is the same bits at every pass width**: VoxCPM2 runs every product over the lane-major tile at its
/// pass's width rounded to a power of two of at least 16 (`voxcpm2::token_pad`), so a row's answer must not depend on
/// which tile program that width chooses. A Q8 step plane (the LMs', the DiT's and the encoder's) and an F16 plane (the
/// VAE's half copies), each over 16 to 256 tokens: the first sixteen rows bit for bit those of the 16-token product.
#[test]
#[ignore = "needs the first card"]
fn a_rows_product_is_the_same_bits_at_every_pass_width() {
    use crate::kernels::product::{Product, matrix_product};
    use crate::kernels::resident::{Kind, Plane};
    let context = card();
    let (rows, columns) = (256_usize, 1024_usize);
    let steps = columns / 256;
    // the Q8 step: groups of 32 rows, a step of eight half scales then 256 codes a row of the group
    let mut q8 = vec![0_u8; rows * steps * 272];
    let codes = values(q8.len(), 70, 1.0);
    let scales = values(rows * steps * 8, 71, 1.0);
    for (index, step) in q8.chunks_mut(272).enumerate() {
        for scale in 0..8 {
            let value = 0.002 + 0.001 * scales[index * 8 + scale].abs();
            step[2 * scale..2 * scale + 2].copy_from_slice(&half_bits(value).to_le_bytes());
        }
        for (at, byte) in step[16..].iter_mut().enumerate() {
            *byte = (codes[index * 272 + at] * 127.0) as i8 as u8;
        }
    }
    let f16: Vec<u8> = values(rows * columns, 72, 0.05)
        .iter()
        .flat_map(|v| half_bits(*v).to_le_bytes())
        .collect();
    let activation: Vec<f32> = values(256 * columns, 73, 1.0);
    let mut tile_bytes = vec![0_u8; 256 * columns * 2];
    for t in 0..256 {
        for c in 0..columns {
            let at = tile_at(t, c, columns);
            tile_bytes[at..at + 2]
                .copy_from_slice(&half_bits(activation[t * columns + c]).to_le_bytes());
        }
    }
    let upload = |bytes: &[u8]| {
        let mut buffer = MemoryBuffer::allocate(
            &context,
            (bytes.len() as u64).next_multiple_of(4096),
            MemoryKind::DeviceData,
        )
        .expect("a buffer");
        buffer.write(0, bytes).expect("written");
        buffer
    };
    let tile = upload(&tile_bytes);
    for (kind, bytes, block_bytes, group_shift) in
        [(Kind::Q8, &q8, 272, 5), (Kind::F16, &f16, 512, 0)]
    {
        let weights = upload(bytes);
        let plane = Plane {
            offset: 0,
            scales: 0,
            rows,
            groups: rows / 32,
            columns,
            kind,
            bytes: bytes.len(),
            block_bytes,
            group_shift,
            tensor_scale: 1.0,
        };
        let widths = [16_usize, 32, 64, 128, 256];
        let outputs: Vec<MemoryBuffer> = widths
            .iter()
            .map(|&tokens| buffer(&context, tokens * rows * 4, &[]))
            .collect();
        let plan: Vec<Dispatch> = widths
            .iter()
            .zip(&outputs)
            .map(|(&tokens, output)| {
                matrix_product(Product {
                    plane,
                    weights: weights.va(),
                    scales: 0,
                    output: output.va(),
                    activation: tile.va(),
                    tokens,
                    residual: 0,
                    accumulate: false,
                    narrow_long: false,
                })
                .expect("a product")
            })
            .collect();
        run(&context, &plan);
        let first = read(&outputs[0], 16 * rows);
        assert!(first.iter().all(|v| v.is_finite()), "{kind:?} finite");
        assert!(first.iter().any(|v| *v != 0.0), "{kind:?} not all zero");
        for (tokens, output) in widths.iter().zip(&outputs).skip(1) {
            let got = read(output, 16 * rows);
            let differing = got
                .iter()
                .zip(&first)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            assert_eq!(
                differing, 0,
                "{kind:?} at {tokens} tokens: {differing} values differ"
            );
        }
        println!("{kind:?}: the first 16 rows the same bits at 16 to 256 tokens");
    }
}

/// One attention record: its first position, its rows and its seat.
struct Record {
    first: usize,
    count: usize,
    seat: usize,
}

const HEADS: usize = 16;
const KV_HEADS: usize = 2;
const HEAD: usize = 128;
const BLOCK_BYTES: usize = 16 * KV_HEADS * HEAD * 2;

/// **The dense product of the narrow convolutions**: each output the host's fused sum over its contraction ascending,
/// then the bias at its period, then added into what the output held; bit for bit.
#[test]
#[ignore = "needs the first card"]
fn the_dense_product_answers_the_hosts_rows() {
    let context = card();
    let (rows, width, columns, period) = (3_usize, 96_usize, 40_usize, 32_usize);
    let (in_stride, out_stride) = (50_usize, 100_usize);
    let input = values(rows * in_stride, 60, 1.5);
    let weights = values(width * columns, 61, 0.3);
    let bias = values(period, 62, 0.2);
    let start = values(rows * out_stride, 63, 1.0);
    let (i, w, b) = (
        buffer(&context, 0, &input),
        buffer(&context, 0, &weights),
        buffer(&context, 0, &bias),
    );
    let out = buffer(&context, 0, &start);
    let fresh = buffer(&context, rows * out_stride * 4, &[]);
    let words = |flags: u32| {
        [
            columns as u32,
            in_stride as u32,
            out_stride as u32,
            period as u32,
            flags,
        ]
    };
    run(
        &context,
        &[
            vox(
                OP_DENSE,
                rows,
                width,
                shift_of(width),
                [i.va(), w.va(), b.va(), out.va(), 0, 0, 0, 0],
                &words(1),
            ),
            vox(
                OP_DENSE,
                rows,
                width,
                shift_of(width),
                [i.va(), w.va(), b.va(), fresh.va(), 0, 0, 0, 0],
                &words(0),
            ),
        ],
    );
    let (added, alone) = (
        read(&out, rows * out_stride),
        read(&fresh, rows * out_stride),
    );
    for row in 0..rows {
        for n in 0..width {
            let sum = (0..columns).fold(0.0_f32, |acc, k| {
                input[row * in_stride + k].mul_add(weights[n * columns + k], acc)
            }) + bias[n % period];
            let at = row * out_stride + n;
            assert_eq!(alone[at], sum, "dense {row} {n}");
            assert_eq!(added[at], start[at] + sum, "dense added {row} {n}");
        }
        for n in width..out_stride {
            let at = row * out_stride + n;
            assert_eq!(added[at], start[at], "dense past the width {row} {n}");
        }
    }
}

/// **Both attentions over three records of two seats in one dispatch**, against a binary64 softmax over the cache's
/// halves; then the last record dispatched alone answers the same bits as inside the batch.
fn attention_holds(program: Program, causal: bool) {
    let context = card();
    let tables: [&[u32]; 2] = [&[5, 2, 7], &[1, 6]];
    let records = if causal {
        vec![
            Record {
                first: 16,
                count: 16,
                seat: 0,
            },
            Record {
                first: 20,
                count: 1,
                seat: 1,
            },
            Record {
                first: 32,
                count: 9,
                seat: 0,
            },
        ]
    } else {
        vec![
            Record {
                first: 0,
                count: 11,
                seat: 0,
            },
            Record {
                first: 0,
                count: 5,
                seat: 1,
            },
            Record {
                first: 0,
                count: 16,
                seat: 1,
            },
        ]
    };
    let blocks = 8;
    let keys = values(blocks * BLOCK_BYTES / 2, 50, 1.0)
        .into_iter()
        .map(to_half)
        .collect::<Vec<_>>();
    let vals = values(blocks * BLOCK_BYTES / 2, 51, 1.0)
        .into_iter()
        .map(to_half)
        .collect::<Vec<_>>();
    let halves =
        |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| half_bits(*x).to_le_bytes()).collect() };
    let mut key_buffer = MemoryBuffer::allocate(
        &context,
        (blocks * BLOCK_BYTES) as u64,
        MemoryKind::DeviceData,
    )
    .expect("keys");
    key_buffer.write(0, &halves(&keys)).expect("written");
    let mut value_buffer = MemoryBuffer::allocate(
        &context,
        (blocks * BLOCK_BYTES) as u64,
        MemoryKind::DeviceData,
    )
    .expect("values");
    value_buffer.write(0, &halves(&vals)).expect("written");
    let table = words_buffer(&context, &[5, 2, 7, 1, 6]);
    let row_at = [0_u64, 12];
    let queries = values(records.len() * 16 * HEADS * HEAD, 52, 1.0);
    let query = buffer(&context, 0, &queries);
    let output = buffer(&context, records.len() * 16 * HEADS * HEAD * 4, &[]);
    let alone = buffer(&context, 16 * HEADS * HEAD * 4, &[]);
    let record_bytes = |index: usize, out: u64| -> Vec<u8> {
        let r = &records[index];
        let mut bytes = vec![0_u8; 64];
        for (offset, value) in [
            (0, out),
            (8, query.va() + (index * 16 * HEADS * HEAD * 4) as u64),
            (16, key_buffer.va()),
            (24, value_buffer.va()),
            (32, table.va() + row_at[r.seat]),
            (48, r.first as u64),
            (56, r.count as u64),
        ] {
            bytes[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
        }
        bytes
    };
    let mut all = Vec::new();
    for index in 0..records.len() {
        all.extend(record_bytes(
            index,
            output.va() + (index * 16 * HEADS * HEAD * 4) as u64,
        ));
    }
    let mut table_of_records =
        MemoryBuffer::allocate(&context, 4096, MemoryKind::DeviceData).expect("records");
    table_of_records.write(0, &all).expect("written");
    let last = records.len() - 1;
    let mut lone = MemoryBuffer::allocate(&context, 4096, MemoryKind::DeviceData).expect("records");
    lone.write(0, &record_bytes(last, alone.va()))
        .expect("written");
    run(
        &context,
        &[
            Dispatch {
                program,
                workgroups: (records.len() << 4) as u32,
                barrier: true,
                arguments: vec![(0, table_of_records.va())],
            },
            Dispatch {
                program,
                workgroups: 1 << 4,
                barrier: true,
                arguments: vec![(0, lone.va())],
            },
        ],
    );
    let got = read(&output, records.len() * 16 * HEADS * HEAD);
    let scale = 1.0 / (HEAD as f64).sqrt();
    for (index, record) in records.iter().enumerate() {
        let table = tables[record.seat];
        let element = |position: usize, kv: usize, d: usize, from: &[f32]| -> f64 {
            let block = table[position / 16] as usize;
            f64::from(from[(block * 16 + position % 16) * KV_HEADS * HEAD + kv * HEAD + d])
        };
        let mut want = Vec::new();
        let mut have = Vec::new();
        for row in 0..record.count {
            let position = record.first + row;
            let seen = if causal {
                0..=position
            } else {
                record.first..=record.first + record.count - 1
            };
            for head in 0..HEADS {
                let kv = head / (HEADS / KV_HEADS);
                let q = &queries[(index * 16 + row) * HEADS * HEAD + head * HEAD..][..HEAD];
                let scores: Vec<f64> = seen
                    .clone()
                    .map(|k| {
                        (0..HEAD)
                            .map(|d| f64::from(q[d]) * element(k, kv, d, &keys))
                            .sum::<f64>()
                            * scale
                    })
                    .collect();
                let most = scores.iter().copied().fold(f64::MIN, f64::max);
                let weights: Vec<f64> = scores.iter().map(|s| (s - most).exp()).collect();
                let total: f64 = weights.iter().sum();
                for d in 0..HEAD {
                    let sum: f64 = seen
                        .clone()
                        .zip(&weights)
                        .map(|(k, w)| w * element(k, kv, d, &vals))
                        .sum();
                    want.push((sum / total) as f32);
                    have.push(got[(index * 16 + row) * HEADS * HEAD + head * HEAD + d]);
                }
            }
        }
        close(&format!("attention record {index}"), &have, &want, 4e-3);
    }
    let rows = records[last].count * HEADS * HEAD;
    let batched = &got[last * 16 * HEADS * HEAD..][..rows];
    let solo = read(&alone, rows);
    assert!(
        batched
            .iter()
            .zip(&solo)
            .all(|(a, b)| a.to_bits() == b.to_bits()),
        "a record's rows are its bits alone"
    );
}

#[test]
#[ignore = "needs the first card"]
fn the_causal_attention_answers_the_softmax_and_its_bits_alone() {
    attention_holds(Program::AttentionFlashVoxSeats, true);
}

#[test]
#[ignore = "needs the first card"]
fn the_bidirectional_attention_answers_the_softmax_and_its_bits_alone() {
    attention_holds(Program::AttentionFlashVoxBidirectionalSeats, false);
}
