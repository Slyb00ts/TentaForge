// =============================================================================
// File: muse_glimmer_kernels_device_tests.rs
// Description: Muse Glimmer 1.5 30B's own programs on the card (ADR-0016 amendment of 2026-12-19, kind 18): the row
//              norm with its second epsilon, the head norm of 128 with its rotary over adjacent pairs and its pool
//              write, the plain value head, the output gate and the SwiGLU, and the Q4_K word table's gather, each
//              held to a host reference within a few units of the last place. Opens /dev/kfd on card 0; ignored by
//              the gate.
// Example: cargo test --release -p tenta-backend-amd --features amd --lib muse_glimmer_kernels -- --ignored --nocapture --test-threads=1
// =============================================================================

use super::program::{Dispatch, Program};
use super::whisper_runner::WhisperRunner;
use crate::emitter::gemma4_program::{
    Gemma4Kernel, MuseGateArguments, NormArguments, PoolPlace, gemma4_row_entry,
};
use crate::memory::{MemoryBuffer, MemoryKind};
use crate::submit::NativeContext;

fn buffer(context: &NativeContext, bytes: &[u8]) -> MemoryBuffer {
    let size = (bytes.len() as u64).max(4).next_multiple_of(4096);
    let mut buffer =
        MemoryBuffer::allocate(context, size, MemoryKind::DeviceData).expect("a buffer");
    buffer.zero().expect("zeroed");
    buffer.write(0, bytes).expect("written");
    buffer
}

fn floats(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

fn read_f32(buffer: &MemoryBuffer, count: usize) -> Vec<f32> {
    let mut out = vec![0_u8; count * 4];
    buffer.read(0, &mut out).expect("read");
    out.as_chunks::<4>()
        .0
        .iter()
        .map(|word| f32::from_le_bytes(*word))
        .collect()
}

fn values(count: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    (0..count)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (((state >> 40) as f32 / (1_u64 << 23) as f32) - 1.0) * scale
        })
        .collect()
}

/// The largest difference relative to the reference's largest magnitude, and the first index that is not a number
/// on one side only.
fn drift(got: &[f32], want: &[f32]) -> (f64, Option<usize>) {
    let most = want
        .iter()
        .fold(0.0_f64, |most, value| most.max(f64::from(value.abs())));
    let mut worst = 0.0_f64;
    for (index, (a, b)) in got.iter().zip(want).enumerate() {
        if a.is_nan() != b.is_nan() {
            return (f64::INFINITY, Some(index));
        }
        if !a.is_nan() {
            worst = worst.max(f64::from((a - b).abs()) / most.max(f64::MIN_POSITIVE));
        }
    }
    (worst, None)
}

fn rms(row: &[f32], epsilon: f32) -> f32 {
    let sum: f64 = row
        .iter()
        .map(|value| f64::from(*value) * f64::from(*value))
        .sum();
    (1.0 / ((sum / row.len() as f64) + f64::from(epsilon)).sqrt()) as f32
}

const HIDDEN: usize = 6656;
const HEAD: usize = 128;

/// **The row norm**: `out = rms(x) · w`; `h += rms(x, 1e-8) · w1` then `normed = rms(h, 1e-5) · w2` by one dispatch;
/// and the unweighted embedding norm in place followed by the next norm.
#[test]
#[ignore = "opens /dev/kfd"]
fn muse_glimmer_norms_answer_the_host() {
    const ROWS: usize = 5;
    let context = NativeContext::open(crate::discovery::Device::First).expect("card 0");
    let mut runner = WhisperRunner::<Gemma4Kernel>::open(&context).expect("the runner");
    let x = values(ROWS * HIDDEN, 3, 4.0);
    let h = values(ROWS * HIDDEN, 5, 2.0);
    let (w1, w2) = (values(HIDDEN, 7, 1.5), values(HIDDEN, 11, 0.8));
    let (xb, hb, w1b, w2b) = (
        buffer(&context, &floats(&x)),
        buffer(&context, &floats(&h)),
        buffer(&context, &floats(&w1)),
        buffer(&context, &floats(&w2)),
    );
    let out = buffer(&context, &vec![0; ROWS * HIDDEN * 4]);
    let normed = buffer(&context, &vec![0; ROWS * HIDDEN * 4]);
    // (a) plain
    let args = NormArguments::muse_row(
        out.va(),
        xb.va(),
        Some(w1b.va()),
        ROWS as u64,
        HIDDEN as u64,
        1e-5,
    )
    .expect("plain");
    runner
        .push(args.kernel(), args.workgroups(), &args.kernarg())
        .expect("pushed");
    runner.flush().expect("ran");
    let want: Vec<f32> = x
        .chunks(HIDDEN)
        .flat_map(|row| {
            let r = rms(row, 1e-5);
            row.iter()
                .zip(&w1)
                .map(move |(v, w)| v * r * w)
                .collect::<Vec<_>>()
        })
        .collect();
    let (plain, bad) = drift(&read_f32(&out, ROWS * HIDDEN), &want);
    println!("muse norm plain drift={plain:.3e} bad={bad:?}");
    // (b) the sandwich: h += rms(x, 1e-8) w1; normed = rms(h, 1e-5) w2
    let args = NormArguments::muse_row(
        hb.va(),
        xb.va(),
        Some(w1b.va()),
        ROWS as u64,
        HIDDEN as u64,
        1e-8,
    )
    .map(NormArguments::adding)
    .and_then(|args| args.then_norm(Some(w2b.va()), normed.va()))
    .and_then(|args| args.second_epsilon(1e-5))
    .expect("sandwich");
    runner
        .push(args.kernel(), args.workgroups(), &args.kernarg())
        .expect("pushed");
    runner.flush().expect("ran");
    let mut want_h = h.clone();
    let mut want_n = vec![0.0_f32; ROWS * HIDDEN];
    for row in 0..ROWS {
        let xs = &x[row * HIDDEN..(row + 1) * HIDDEN];
        let r = rms(xs, 1e-8);
        for i in 0..HIDDEN {
            want_h[row * HIDDEN + i] += xs[i] * r * w1[i];
        }
        let hs = want_h[row * HIDDEN..(row + 1) * HIDDEN].to_vec();
        let r2 = rms(&hs, 1e-5);
        for i in 0..HIDDEN {
            want_n[row * HIDDEN + i] = hs[i] * r2 * w2[i];
        }
    }
    let (sum, bad_sum) = drift(&read_f32(&hb, ROWS * HIDDEN), &want_h);
    let (next, bad_next) = drift(&read_f32(&normed, ROWS * HIDDEN), &want_n);
    println!(
        "muse norm sandwich h drift={sum:.3e} bad={bad_sum:?} normed drift={next:.3e} bad={bad_next:?}"
    );
    // (c) the embedding's: in place, no weight, then the first layer's norm
    let e = buffer(&context, &floats(&x));
    let args = NormArguments::muse_row(e.va(), e.va(), None, ROWS as u64, HIDDEN as u64, 1e-5)
        .and_then(|args| args.then_norm(Some(w2b.va()), normed.va()))
        .expect("embedding");
    runner
        .push(args.kernel(), args.workgroups(), &args.kernarg())
        .expect("pushed");
    runner.flush().expect("ran");
    let mut want_e = vec![0.0_f32; ROWS * HIDDEN];
    let mut want_en = vec![0.0_f32; ROWS * HIDDEN];
    for row in 0..ROWS {
        let xs = &x[row * HIDDEN..(row + 1) * HIDDEN];
        let r = rms(xs, 1e-5);
        for i in 0..HIDDEN {
            want_e[row * HIDDEN + i] = xs[i] * r;
        }
        let es = want_e[row * HIDDEN..(row + 1) * HIDDEN].to_vec();
        let r2 = rms(&es, 1e-5);
        for i in 0..HIDDEN {
            want_en[row * HIDDEN + i] = es[i] * r2 * w2[i];
        }
    }
    let (emb, bad_emb) = drift(&read_f32(&e, ROWS * HIDDEN), &want_e);
    let (emb_n, bad_emb_n) = drift(&read_f32(&normed, ROWS * HIDDEN), &want_en);
    println!(
        "muse norm embedding drift={emb:.3e} bad={bad_emb:?} next drift={emb_n:.3e} bad={bad_emb_n:?}"
    );
    // (d) the head's: a plain norm writing the products' half tile of its rows, `PrefillHalf`'s bits of what it stores
    // (rows past the norm's zero on both sides)
    let x16 = buffer(&context, &floats(&values(16 * HIDDEN, 31, 4.0)));
    let mut tiles_differ = 0;
    for rows in [1_usize, 5, 16] {
        let stored = buffer(&context, &vec![0; 16 * HIDDEN * 4]);
        let tile = buffer(&context, &vec![0; 16 * HIDDEN * 2]);
        let half = buffer(&context, &vec![0; 16 * HIDDEN * 2]);
        let args = NormArguments::muse_row(
            stored.va(),
            x16.va(),
            Some(w1b.va()),
            rows as u64,
            HIDDEN as u64,
            1e-5,
        )
        .and_then(|args| args.tiling(tile.va()))
        .expect("tiled");
        runner
            .push(args.kernel(), args.workgroups(), &args.kernarg())
            .expect("pushed");
        runner.flush().expect("ran");
        let dispatch = Dispatch {
            program: Program::PrefillHalf,
            barrier: true,
            workgroups: super::qwen::sliced_workgroups(HIDDEN, 16),
            arguments: super::qwen::half_arguments(half.va(), stored.va(), HIDDEN),
        };
        let (kernel, block) = super::gemma4::dense_entry(&dispatch).expect("an entry");
        runner
            .push(kernel, dispatch.workgroups, &block)
            .expect("pushed");
        runner.flush().expect("ran");
        let (mut a, mut b) = (vec![0_u8; 16 * HIDDEN * 2], vec![0_u8; 16 * HIDDEN * 2]);
        tile.read(0, &mut a).expect("read");
        half.read(0, &mut b).expect("read");
        let differing = a
            .as_chunks::<2>()
            .0
            .iter()
            .zip(b.as_chunks::<2>().0)
            .filter(|(a, b)| a != b)
            .count();
        println!(
            "muse norm tile rows={rows} differing_halves={differing} of {}",
            16 * HIDDEN
        );
        tiles_differ += differing;
    }
    assert_eq!(
        tiles_differ, 0,
        "the muse norm's tile against PrefillHalf's"
    );
    for (what, value) in [
        ("plain", plain),
        ("sum", sum),
        ("next", next),
        ("embedding", emb),
        ("embedding next", emb_n),
    ] {
        assert!(value < 1e-5, "the muse norm's {what} drifts {value:e}");
    }
}

/// **The head norm**: a wave of rows of 68 heads (32 query, 2 key, 2 value, 32 gate), the keys normed, rotated over
/// adjacent pairs and pooled as halves, the values pooled as they are, the queries normed and rotated (or, a full
/// layer, not rotated).
#[test]
#[ignore = "opens /dev/kfd"]
fn muse_glimmer_head_norm_answers_the_host() {
    const ROWS: usize = 6;
    const BLOCKS: usize = 2;
    const POSITIONS: usize = BLOCKS * 16;
    let (heads, kv) = (32_usize, 2_usize);
    let heads_a_row = 68_usize;
    let context = NativeContext::open(crate::discovery::Device::First).expect("card 0");
    let mut runner = WhisperRunner::<Gemma4Kernel>::open(&context).expect("the runner");
    let input = values(ROWS * heads_a_row * HEAD, 19, 3.0);
    // cosines then sines of 64 pairs a position
    let angles: Vec<f32> = (0..POSITIONS)
        .flat_map(|p| {
            let f: Vec<f64> = (0..64)
                .map(|i| 5e5_f64.powf(-2.0 * i as f64 / 128.0))
                .collect();
            let mut row: Vec<f32> = f.iter().map(|f| (p as f64 * f).cos() as f32).collect();
            row.extend(f.iter().map(|f| (p as f64 * f).sin() as f32));
            row
        })
        .collect();
    let (qw, kw) = (values(HEAD, 23, 1.5), values(HEAD, 29, 1.2));
    let tables: Vec<u8> = (0..BLOCKS as u32).flat_map(u32::to_le_bytes).collect();
    let tables = buffer(&context, &tables);
    // row r at position r + 3
    let row_table: Vec<u8> = (0..ROWS)
        .flat_map(|r| gemma4_row_entry(tables.va(), (r + 3) as u32))
        .collect();
    let (row_table, ib, ab, qwb, kwb) = (
        buffer(&context, &row_table),
        buffer(&context, &floats(&input)),
        buffer(&context, &floats(&angles)),
        buffer(&context, &floats(&qw)),
        buffer(&context, &floats(&kw)),
    );
    for rotates in [true, false] {
        let pool_bytes = BLOCKS * 16 * kv * HEAD * 2;
        let (kp, vp) = (
            buffer(&context, &vec![0; pool_bytes]),
            buffer(&context, &vec![0; pool_bytes]),
        );
        let (qn, kn, vn) = (
            buffer(&context, &vec![0; ROWS * heads * HEAD * 4]),
            buffer(&context, &vec![0; ROWS * kv * HEAD * 4]),
            buffer(&context, &vec![0; ROWS * kv * HEAD * 4]),
        );
        let place = PoolPlace {
            keys: kp.va(),
            values: vp.va(),
            row_bytes: (kv * HEAD * 2) as u64,
            offset: 0,
            codes: false,
        };
        let k = ib.va() + (heads * HEAD * 4) as u64;
        let v = k + (kv * HEAD * 4) as u64;
        let rotate = |args: NormArguments, count: u64| {
            if rotates {
                args.rotating(ab.va(), POSITIONS as u64, row_table.va(), count)
            } else {
                Ok(args)
            }
        };
        let keys = NormArguments::muse_head(kn.va(), k, Some(kwb.va()), (ROWS * kv) as u64, 1e-5)
            .and_then(|args| rotate(args, kv as u64))
            .and_then(|args| args.pooling(place, false, row_table.va(), kv as u64))
            .and_then(|args| args.reading_rows(heads_a_row as u64))
            .expect("keys");
        let vals = NormArguments::muse_head(vn.va(), v, None, (ROWS * kv) as u64, 1e-5)
            .and_then(NormArguments::plain)
            .and_then(|args| args.pooling(place, true, row_table.va(), kv as u64))
            .and_then(|args| args.reading_rows(heads_a_row as u64))
            .expect("values");
        let queries = NormArguments::muse_head(
            qn.va(),
            ib.va(),
            Some(qwb.va()),
            (ROWS * heads) as u64,
            1e-5,
        )
        .and_then(|args| {
            if rotates {
                rotate(args, heads as u64)
            } else {
                args.heads_a_row(heads as u64)
            }
        })
        .and_then(|args| args.reading_rows(heads_a_row as u64))
        .expect("queries");
        let (chain, workgroups) = NormArguments::head_chained(&[keys, vals, queries])
            .expect("a chain")
            .expect("muse heads");
        assert_eq!(keys.kernel(), Gemma4Kernel::MuseHeadNorm);
        runner
            .push(Gemma4Kernel::MuseHeadNorm, workgroups, &chain)
            .expect("pushed");
        runner.flush().expect("ran");
        // the host's heads
        let head_of = |row: usize, at: usize| {
            &input[(row * heads_a_row + at) * HEAD..(row * heads_a_row + at + 1) * HEAD]
        };
        let normed = |x: &[f32], w: &[f32], position: usize| -> Vec<f32> {
            let r = rms(x, 1e-5);
            let mut y: Vec<f32> = x.iter().zip(w).map(|(v, w)| v * r * w).collect();
            if rotates {
                let base = position * HEAD;
                for i in 0..64 {
                    let (c, s) = (angles[base + i], angles[base + 64 + i]);
                    let (a, b) = (y[2 * i], y[2 * i + 1]);
                    y[2 * i] = a * c - b * s;
                    y[2 * i + 1] = a * s + b * c;
                }
            }
            y
        };
        let mut want_q = Vec::new();
        let mut want_k = Vec::new();
        let mut want_v = Vec::new();
        for row in 0..ROWS {
            for h in 0..heads {
                want_q.extend(normed(head_of(row, h), &qw, row + 3));
            }
            for h in 0..kv {
                want_k.extend(normed(head_of(row, heads + h), &kw, row + 3));
                want_v.extend_from_slice(head_of(row, heads + kv + h));
            }
        }
        let (dq, bq) = drift(&read_f32(&qn, ROWS * heads * HEAD), &want_q);
        let (dk, bk) = drift(&read_f32(&kn, ROWS * kv * HEAD), &want_k);
        let (dv, bv) = drift(&read_f32(&vn, ROWS * kv * HEAD), &want_v);
        // the pool: row r at position r + 3, its halves
        let mut pooled = vec![0_u8; pool_bytes];
        kp.read(0, &mut pooled).expect("read");
        let halves: Vec<f32> = pooled
            .as_chunks::<2>()
            .0
            .iter()
            .map(|h| half_to_f32(u16::from_le_bytes(*h)))
            .collect();
        let mut pool_drift = 0.0_f64;
        for row in 0..ROWS {
            let at = (row + 3) * kv * HEAD;
            let got = &halves[at..at + kv * HEAD];
            let (d, _) = drift(got, &want_k[row * kv * HEAD..(row + 1) * kv * HEAD]);
            pool_drift = pool_drift.max(d);
        }
        println!(
            "muse head norm rotates={rotates} queries={dq:.3e} {bq:?} keys={dk:.3e} {bk:?} values={dv:.3e} {bv:?} key_pool={pool_drift:.3e}"
        );
        assert!(
            dq < 1e-5 && dk < 1e-5 && dv == 0.0 && pool_drift < 1e-3,
            "the muse head norm drifts"
        );
    }
}

fn half_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits >> 15) << 31;
    let exponent = u32::from((bits >> 10) & 0x1f);
    let mantissa = u32::from(bits & 0x3ff);
    let value = match exponent {
        0 => (mantissa as f32) * 2.0_f32.powi(-24),
        0x1f => f32::from_bits(0x7f80_0000 | (mantissa << 13)),
        _ => f32::from_bits(((exponent + 112) << 23) | (mantissa << 13)),
    };
    f32::from_bits(value.to_bits() | sign)
}

/// **The gates**: `a · σ(g)` over strided rows and `(g · σ(g)) · u` in place.
#[test]
#[ignore = "opens /dev/kfd"]
fn muse_glimmer_gates_answer_the_host() {
    const ROWS: usize = 3;
    let context = NativeContext::open(crate::discovery::Device::First).expect("card 0");
    let mut runner = WhisperRunner::<Gemma4Kernel>::open(&context).expect("the runner");
    let sigmoid = |g: f32| 1.0 / (1.0 + (-f64::from(g)).exp());
    for (width, stride, swiglu) in [(4096_usize, 8704_usize, false), (19968, 19968, true)] {
        let g = values(ROWS * stride, 31, 6.0);
        let y = values(ROWS * width, 37, 2.0);
        let (gb, yb) = (buffer(&context, &floats(&g)), buffer(&context, &floats(&y)));
        let out = if swiglu { gb.va() } else { yb.va() };
        let args = MuseGateArguments::new(
            out,
            (gb.va(), yb.va()),
            (ROWS as u64, width as u64),
            [
                stride as u64,
                width as u64,
                if swiglu { stride } else { width } as u64,
            ],
            swiglu,
        )
        .expect("a gate");
        runner
            .push(Gemma4Kernel::MuseGate, args.workgroups(), &args.kernarg())
            .expect("pushed");
        runner.flush().expect("ran");
        let mut want = Vec::new();
        for row in 0..ROWS {
            for i in 0..width {
                let (gv, yv) = (g[row * stride + i], y[row * width + i]);
                let s = sigmoid(gv) as f32;
                want.push(if swiglu { (gv * s) * yv } else { yv * s });
            }
        }
        let got = if swiglu {
            let all = read_f32(&gb, ROWS * stride);
            (0..ROWS)
                .flat_map(|row| all[row * stride..row * stride + width].to_vec())
                .collect::<Vec<_>>()
        } else {
            read_f32(&yb, ROWS * width)
        };
        let (d, bad) = drift(&got, &want);
        println!("muse gate swiglu={swiglu} drift={d:.3e} bad={bad:?}");
        assert!(d < 1e-5, "the muse gate drifts {d:e}");
    }
}

/// **The `Q4_K` word table's gather**: the dense engine's `EmbedGatherQ4` over the table laid out in groups of 32 rows
/// answers the shared decode of each row.
#[test]
#[ignore = "opens /dev/kfd"]
fn muse_glimmer_gather_answers_the_host() {
    use tenta_quant::ggml_blocks::decode_q4_k_block;
    let context = NativeContext::open(crate::discovery::Device::First).expect("card 0");
    let mut runner = WhisperRunner::<Gemma4Kernel>::open(&context).expect("the runner");
    let (rows, steps) = (64_usize, HIDDEN / 256);
    let mut table = vec![0_u8; rows * steps * 144];
    let mut state = 0x1234_5678_u64;
    for byte in &mut table {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        *byte = (state >> 24) as u8;
    }
    // finite half scales: d and dmin small normals
    for block in table.chunks_mut(144) {
        block[0..2].copy_from_slice(&0x2c00_u16.to_le_bytes());
        block[2..4].copy_from_slice(&0x2800_u16.to_le_bytes());
    }
    let tokens: Vec<u32> = vec![0, 7, 39, 7, 63, 32];
    let tb = buffer(
        &context,
        &super::dense_interleave_device_tests::interleave(
            super::resident::Kind::Q4,
            rows,
            HIDDEN,
            &table,
        ),
    );
    let ids = buffer(
        &context,
        &tokens
            .iter()
            .flat_map(|t| t.to_le_bytes())
            .collect::<Vec<_>>(),
    );
    let out = buffer(&context, &vec![0; tokens.len() * HIDDEN * 4]);
    let dispatch = Dispatch {
        program: Program::EmbedGatherQ4,
        barrier: true,
        workgroups: tokens.len() as u32,
        arguments: super::qwen::embed_arguments(out.va(), tb.va(), ids.va(), HIDDEN, steps * 144),
    };
    let (kernel, block) = super::gemma4::dense_entry(&dispatch).expect("an entry");
    runner
        .push(kernel, dispatch.workgroups, &block)
        .expect("pushed");
    runner.flush().expect("ran");
    let mut want = Vec::new();
    for token in &tokens {
        for step in 0..steps {
            let at = (*token as usize * steps + step) * 144;
            let mut values = [0.0_f32; 256];
            decode_q4_k_block(
                table[at..at + 144].try_into().expect("a block"),
                &mut values,
            );
            want.extend_from_slice(&values);
        }
    }
    let (d, bad) = drift(&read_f32(&out, tokens.len() * HIDDEN), &want);
    println!("muse gather drift={d:.3e} bad={bad:?}");
    assert!(d < 1e-6, "the gather drifts {d:e}");
}

/// **The exact road's head**: `q4k_step_product` over an interleaved `Q4_K` plane of the vocabulary's 202,048 rows (whole
/// groups of 64, not of 128) and of 192, one token in the sixteen-token tile, answers the host's decode of each row
/// sampled, the first and last of each group of 32 and 64 among them.
#[test]
#[ignore = "opens /dev/kfd"]
fn muse_glimmer_head_product_answers_the_host() {
    use tenta_quant::ggml_blocks::decode_q4_k_block;
    let context = NativeContext::open(crate::discovery::Device::First).expect("card 0");
    let mut runner = WhisperRunner::<Gemma4Kernel>::open(&context).expect("the runner");
    let steps = HIDDEN / 256;
    let x = values(HIDDEN, 37, 2.0);
    // (the tile's sixteen rows: the token's, then zeros)
    let mut rows16 = x.clone();
    rows16.resize(16 * HIDDEN, 0.0);
    let xs = buffer(&context, &floats(&rows16));
    let tile = buffer(&context, &vec![0; 16 * HIDDEN * 2]);
    let dispatch = Dispatch {
        program: Program::PrefillHalf,
        barrier: true,
        workgroups: super::qwen::sliced_workgroups(HIDDEN, 16),
        arguments: super::qwen::half_arguments(tile.va(), xs.va(), HIDDEN),
    };
    let (kernel, block) = super::gemma4::dense_entry(&dispatch).expect("an entry");
    runner
        .push(kernel, dispatch.workgroups, &block)
        .expect("pushed");
    let halves: Vec<f32> = x
        .iter()
        .map(|v| tenta_quant::fp16_to_f32(tenta_quant::encode::f32_to_fp16(*v)))
        .collect();
    for rows in [192_usize, 202_048] {
        let mut table = vec![0_u8; rows * steps * 144];
        let mut state = 0x9e37_79b9_u64 ^ rows as u64;
        for byte in &mut table {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            *byte = (state >> 24) as u8;
        }
        for block in table.chunks_mut(144) {
            block[0..2].copy_from_slice(&0x2c00_u16.to_le_bytes());
            block[2..4].copy_from_slice(&0x2800_u16.to_le_bytes());
        }
        let weights = buffer(
            &context,
            &super::dense_interleave_device_tests::interleave(
                super::resident::Kind::Q4,
                rows,
                HIDDEN,
                &table,
            ),
        );
        let out = buffer(&context, &vec![0; 16 * rows * 4]);
        let mut plane = super::resident::row_major(0, rows, HIDDEN, super::resident::Kind::Q4);
        plane.group_shift = 5;
        let dispatch =
            super::product::q4k_step_product(plane, weights.va(), out.va(), tile.va(), 16)
                .expect("a product");
        let (kernel, block) = super::gemma4::dense_entry(&dispatch).expect("an entry");
        runner
            .push(kernel, dispatch.workgroups, &block)
            .expect("pushed");
        runner.flush().expect("ran");
        let got = read_f32(&out, rows);
        let sampled: Vec<usize> = [
            0, 1, 26, 31, 32, 63, 64, 127, 128, 191, 589, 4095, 131_072, 201_983, 202_047,
        ]
        .into_iter()
        .filter(|row| *row < rows)
        .collect();
        let mut worst = 0.0_f64;
        for &row in &sampled {
            let mut want = 0.0_f64;
            for step in 0..steps {
                let at = (row * steps + step) * 144;
                let mut w = [0.0_f32; 256];
                decode_q4_k_block(table[at..at + 144].try_into().expect("a block"), &mut w);
                for (i, wv) in w.iter().enumerate() {
                    want += f64::from(*wv) * f64::from(halves[step * 256 + i]);
                }
            }
            let rel = (f64::from(got[row]) - want).abs() / want.abs().max(1.0);
            worst = worst.max(rel);
            println!(
                "muse head rows={rows} row={row} got={} want={want:.4}",
                got[row]
            );
        }
        assert!(
            worst < 1e-3,
            "the head product drifts {worst:e} at {rows} rows"
        );
    }
}

/// **The greedy pick over the vocabulary's 202,048 words** (whole groups of 64, not of 1,024): the lowest index of the
/// row's largest value, wherever it lies.
#[test]
#[ignore = "opens /dev/kfd"]
fn muse_glimmer_pick_answers_the_largest() {
    const VOCABULARY: usize = 202_048;
    let context = NativeContext::open(crate::discovery::Device::First).expect("card 0");
    let mut runner = WhisperRunner::<Gemma4Kernel>::open(&context).expect("the runner");
    for best in [26_usize, 589, 4_095, 151_935, 201_983, 202_047] {
        let mut row = values(VOCABULARY, best as u64 + 3, 18.0);
        row[best] = 21.0;
        let logits = buffer(&context, &floats(&row));
        let word = buffer(&context, &[0; 64]);
        let record = buffer(&context, &[0; 64]);
        let dispatch = Dispatch {
            program: Gemma4Kernel::ArgmaxPick.dense().expect("a dense pick"),
            workgroups: 1,
            barrier: true,
            arguments: super::qwen::argmax_pick_arguments(
                word.va(),
                logits.va(),
                VOCABULARY,
                record.va(),
            ),
        };
        let (kernel, block) = super::gemma4::dense_entry(&dispatch).expect("an entry");
        runner.push(kernel, 1, &block).expect("pushed");
        runner.flush().expect("ran");
        let mut got = [0_u8; 4];
        word.read(0, &mut got).expect("read");
        let got = u32::from_le_bytes(got);
        println!("muse pick best={best} got={got}");
        assert_eq!(got as usize, best);
    }
}
