// =============================================================================
// File: stream_residual.rs
// Description: The `qwen4exp` family's gated residual and n-gram kernels on a card (TF-P02-140 slice F1b): each answers
//              its CPU definition bit for bit (`stream_residual`'s and `stream_ngram`'s `*_reference`, the kernels' own
//              operations, held to the `tenta_reference::qwen4_exp` oracle by the host tests), its `Q8_0` codes are the
//              quantiser's, and a row computed alone is the same bits as inside a batch (a seat's run of rows cut into
//              launches of one row each, too).
// Example: cargo test --release -p tenta-backend-nvidia --features nvidia --test stream_residual -- --ignored --test-threads=1
// =============================================================================

#![cfg(any(target_os = "linux", windows))]

use std::sync::Arc;

use tenta_backend_nvidia::driver::{Arg, Card, DeviceBuffer, Driver, Function};
use tenta_backend_nvidia::emitter::PtxKernel;
use tenta_backend_nvidia::emitter::kernels::k_slices::{sum_launch_config, sum_slices};
use tenta_backend_nvidia::emitter::kernels::recurrence::{NO_SEAT, PageStride};
use tenta_backend_nvidia::emitter::kernels::stream_ngram::{
    conv_launch_config, decode_launch_config, gate_launch_config, iq4nl_decode_reference,
    ngram_conv_f32, ngram_conv_reference, ngram_gate_f32, ngram_gate_reference,
    ngram_iq4nl_decode_f32,
};
use tenta_backend_nvidia::emitter::kernels::stream_residual::{
    element_launch_config, mix_read_reference, mix_scalars_reference, norm_launch_config,
    q8_block_reference, row_launch_config, stream_mix_read_f32, stream_mix_scalars_f32,
    stream_norm_f32, stream_norm_reference, stream_write_f32, stream_write_norm_f32,
    stream_write_reference,
};
use tenta_backend_nvidia::kernel::{LaunchConfig, Target};

/// Qwen4-35B-A3B's shape: hidden 2,048, four branches, the low rank 256, the conv's four taps three rows apart.
const HIDDEN: usize = 2048;
const BRANCHES: usize = 4;
const WIDTH: usize = HIDDEN * BRANCHES;
const RANK: usize = 256;
/// `[down | inject]`'s rows padded to a 16-row tile, as a product writes them.
const DI_STRIDE: usize = 272;
const KERNEL: usize = 4;
const DILATION: usize = 3;
const HELD: usize = (KERNEL - 1) * DILATION;
const EPS: f32 = 1e-6;
/// Rows of a batch.
const ROWS: usize = 5;

fn open() -> (Arc<Card>, Target) {
    let card = Driver::load().expect("driver").open(0).expect("card");
    let target = Target::of_capability(card.info().compute_capability).expect("a known card");
    (card, target)
}

fn function(card: &Arc<Card>, kernel: &PtxKernel) -> Function {
    card.load_ptx(kernel.image.text())
        .expect("module")
        .function(&kernel.descriptor.name)
        .expect("function")
}

fn values(count: usize, seed: u32, scale: f32) -> Vec<f32> {
    let mut state = seed;
    (0..count)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            // scales from 1/8 to 16 times `scale`, so sums round differently in any other order
            let unit = f64::from(state >> 8) / f64::from(1_u32 << 24) - 0.5;
            (unit * f64::from(scale) * f64::from(1_u32 << (state & 7)) / 8.0) as f32
        })
        .collect()
}

fn bytes_of(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn upload(card: &Arc<Card>, bytes: &[u8]) -> DeviceBuffer {
    let buffer = card.alloc(bytes.len().max(4)).expect("alloc");
    buffer.write(bytes).expect("write");
    buffer
}

fn up_f32(card: &Arc<Card>, values: &[f32]) -> DeviceBuffer {
    upload(card, &bytes_of(values))
}

fn up_u32(card: &Arc<Card>, values: &[u32]) -> DeviceBuffer {
    upload(
        card,
        &values
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<u8>>(),
    )
}

fn down_bytes(card: &Arc<Card>, buffer: &DeviceBuffer, count: usize) -> Vec<u8> {
    card.synchronize().expect("sync");
    let mut out = vec![0_u8; count];
    buffer.read(&mut out).expect("read");
    out
}

fn down_f32(card: &Arc<Card>, buffer: &DeviceBuffer, count: usize) -> Vec<f32> {
    down_bytes(card, buffer, 4 * count)
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect()
}

fn launch(f: &Function, config: LaunchConfig, args: &[Arg<'_>]) {
    f.launch(
        config.grid,
        config.block,
        config.dynamic_shared_bytes,
        args,
        None,
    )
    .expect("launch");
}

fn same_bits(got: &[f32], want: &[f32], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: lengths");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert_eq!(g.to_bits(), w.to_bits(), "{what}[{i}]: {g} against {w}");
    }
}

/// The `Q8_0` codes and scales of `values` (whole blocks of 32), the quantiser's.
fn q8_of(values: &[f32]) -> (Vec<u8>, Vec<f32>) {
    let mut codes = Vec::new();
    let mut scales = Vec::new();
    for block in values.chunks(32) {
        let (c, d) = q8_block_reference(block);
        codes.extend(c.iter().map(|c| c.cast_unsigned()));
        scales.push(d);
    }
    (codes, scales)
}

fn same_scales(got: &[f32], want: &[f32], what: &str) {
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(
            g.to_bits() == w.to_bits() || (g.is_nan() && w.is_nan()),
            "{what} scale {i}: {g} against {w}"
        );
    }
}

/// The residual's four kernels on `rows` rows (a row's inputs at its own offset): `(n, n codes, n scales, low, low
/// codes, scalars, x, x codes, stream after the write)`.
struct Residual {
    n: Vec<f32>,
    n_codes: Vec<u8>,
    n_scales: Vec<f32>,
    low: Vec<f32>,
    low_codes: Vec<u8>,
    scalars: Vec<f32>,
    x: Vec<f32>,
    x_codes: Vec<u8>,
    written: Vec<f32>,
}

#[allow(clippy::too_many_arguments)]
fn run_residual(
    card: &Arc<Card>,
    target: Target,
    stream: &[f32],
    gain: &[f32],
    di: &[f32],
    up: &[f32],
    y: &[f32],
    rows: usize,
) -> Residual {
    let (norm, mix, read, write) = (
        function(card, &stream_norm_f32(target, true).unwrap()),
        function(card, &stream_mix_scalars_f32(target, true).unwrap()),
        function(card, &stream_mix_read_f32(target, true).unwrap()),
        function(card, &stream_write_f32(target).unwrap()),
    );
    let m = rows as u32;
    let (sb, gb) = (up_f32(card, stream), up_f32(card, gain));
    let nb = card.alloc(4 * rows * WIDTH).expect("n");
    let ncb = card.alloc(rows * WIDTH).expect("n codes");
    let nsb = card.alloc(4 * rows * WIDTH / 32).expect("n scales");
    launch(
        &norm,
        norm_launch_config(m, BRANCHES as u32, HIDDEN as u32).unwrap(),
        &[
            Arg::Ptr(&sb),
            Arg::Ptr(&gb),
            Arg::Ptr(&nb),
            Arg::Ptr(&ncb),
            Arg::Ptr(&nsb),
            Arg::U32(HIDDEN as u32),
            Arg::U32(EPS.to_bits()),
        ],
    );
    let dib = up_f32(card, di);
    let lowb = card.alloc(4 * rows * RANK).expect("low");
    let lcb = card.alloc(rows * RANK).expect("low codes");
    let lsb = card.alloc(4 * rows * RANK / 32).expect("low scales");
    let scb = card.alloc(4 * rows * BRANCHES).expect("scalars");
    launch(
        &mix,
        row_launch_config(m, RANK as u32, BRANCHES as u32).unwrap(),
        &[
            Arg::Ptr(&dib),
            Arg::Ptr(&lowb),
            Arg::Ptr(&lcb),
            Arg::Ptr(&lsb),
            Arg::Ptr(&scb),
            Arg::U32(RANK as u32),
            Arg::U32(BRANCHES as u32),
            Arg::U32(BRANCHES as u32),
            Arg::U32(DI_STRIDE as u32),
            Arg::U32(1),
            Arg::U32((rows * DI_STRIDE) as u32),
        ],
    );
    let upb = up_f32(card, up);
    let xb = card.alloc(4 * rows * HIDDEN).expect("x");
    let xcb = card.alloc(rows * HIDDEN).expect("x codes");
    let xsb = card.alloc(4 * rows * HIDDEN / 32).expect("x scales");
    launch(
        &read,
        element_launch_config(m, HIDDEN as u32, BRANCHES as u32).unwrap(),
        &[
            Arg::Ptr(&upb),
            Arg::Ptr(&nb),
            Arg::Ptr(&xb),
            Arg::Ptr(&xcb),
            Arg::Ptr(&xsb),
            Arg::U32(HIDDEN as u32),
            Arg::U32(BRANCHES as u32),
        ],
    );
    let yb = up_f32(card, y);
    launch(
        &write,
        element_launch_config(m, HIDDEN as u32, BRANCHES as u32).unwrap(),
        &[
            Arg::Ptr(&sb),
            Arg::Ptr(&yb),
            Arg::Ptr(&scb),
            Arg::U32(HIDDEN as u32),
            Arg::U32(BRANCHES as u32),
        ],
    );
    Residual {
        n: down_f32(card, &nb, rows * WIDTH),
        n_codes: down_bytes(card, &ncb, rows * WIDTH),
        n_scales: down_f32(card, &nsb, rows * WIDTH / 32),
        low: down_f32(card, &lowb, rows * RANK),
        low_codes: down_bytes(card, &lcb, rows * RANK),
        scalars: down_f32(card, &scb, rows * BRANCHES),
        x: down_f32(card, &xb, rows * HIDDEN),
        x_codes: down_bytes(card, &xcb, rows * HIDDEN),
        written: down_f32(card, &sb, rows * WIDTH),
    }
}

/// **The gated residual's kernels answer their definitions, and a row alone is its bits in a batch** (ignored: a card).
///
/// Five rows of Qwen4-35B-A3B's shape through the norm, the mix's activations and scalars (`[down | inject]` padded to
/// 272), the block input and the write, each with its `Q8_0` codes: every output is its CPU definition's bits, every
/// code and scale the quantiser's; then each row run alone answers the batch's bits.
///
/// **Mutation caught.** A norm that sums in another order or takes another branch's weights, a mix read past `rank` or
/// with the wrong stride, a block input that adds the branches in another order or multiplies before it divides, a
/// write that fuses its multiply-add, or a quantiser's block of the wrong warp moves a bit.
#[test]
#[ignore = "a card"]
fn the_residual_kernels_answer_their_definitions_and_a_row_alone() {
    let (card, target) = open();
    let stream = values(ROWS * WIDTH, 3, 8.0);
    let gain: Vec<f32> = values(WIDTH, 5, 0.3).iter().map(|w| 1.0 + w).collect();
    let di = values(ROWS * DI_STRIDE, 7, 12.0);
    let up = values(ROWS * WIDTH, 11, 10.0);
    let y = values(ROWS * HIDDEN, 13, 4.0);
    let batch = run_residual(&card, target, &stream, &gain, &di, &up, &y, ROWS);
    for row in 0..ROWS {
        let r = |v: &[f32], w: usize| v[row * w..(row + 1) * w].to_vec();
        let n = stream_norm_reference(&r(&stream, WIDTH), &gain, HIDDEN, EPS);
        same_bits(&r(&batch.n, WIDTH), &n, "n");
        let (codes, scales) = q8_of(&n);
        assert_eq!(
            batch.n_codes[row * WIDTH..(row + 1) * WIDTH],
            codes[..],
            "n codes"
        );
        same_scales(&r(&batch.n_scales, WIDTH / 32), &scales, "n");
        let (low, scalars) =
            mix_scalars_reference(&r(&di, DI_STRIDE)[..RANK + BRANCHES], RANK, BRANCHES);
        same_bits(&r(&batch.low, RANK), &low, "low");
        assert_eq!(
            batch.low_codes[row * RANK..(row + 1) * RANK],
            q8_of(&low).0[..],
            "low codes"
        );
        same_bits(&r(&batch.scalars, BRANCHES), &scalars, "scalars");
        let x = mix_read_reference(&r(&up, WIDTH), &n, HIDDEN);
        same_bits(&r(&batch.x, HIDDEN), &x, "x");
        assert_eq!(
            batch.x_codes[row * HIDDEN..(row + 1) * HIDDEN],
            q8_of(&x).0[..],
            "x codes"
        );
        let mut written = r(&stream, WIDTH);
        stream_write_reference(&mut written, &r(&y, HIDDEN), &scalars);
        same_bits(&r(&batch.written, WIDTH), &written, "the written stream");
    }
    for row in [0, 2, ROWS - 1] {
        let r = |v: &[f32], w: usize| v[row * w..(row + 1) * w].to_vec();
        let alone = run_residual(
            &card,
            target,
            &r(&stream, WIDTH),
            &gain,
            &r(&di, DI_STRIDE),
            &r(&up, WIDTH),
            &r(&y, HIDDEN),
            1,
        );
        same_bits(&alone.n, &r(&batch.n, WIDTH), "n alone");
        same_bits(&alone.low, &r(&batch.low, RANK), "low alone");
        same_bits(
            &alone.scalars,
            &r(&batch.scalars, BRANCHES),
            "scalars alone",
        );
        same_bits(&alone.x, &r(&batch.x, HIDDEN), "x alone");
        same_bits(&alone.written, &r(&batch.written, WIDTH), "written alone");
    }
    println!(
        "{target:?}: the gated residual's kernels answer their definitions; rows 0, 2 and 4 alone are the batch's bits"
    );
}

/// Sixteen table rows of 128 a row in `IQ4_NL`, finite scales.
fn table_rows(rows: usize, seed: u32) -> Vec<u8> {
    let mut state = seed;
    let mut bytes = vec![0_u8; rows * 16 * 72];
    for (i, byte) in bytes.iter_mut().enumerate() {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        *byte = (state >> 24) as u8;
        if i % 18 == 1 {
            // a scale's exponent field below all ones, and a small magnitude (the published table's)
            *byte &= 0x2b;
        }
    }
    bytes
}

/// **The n-gram kernels answer their definitions, and a row alone (a run cut into rows) is its bits in a batch**
/// (ignored: a card).
///
/// - The decode of three rows' sixteen `IQ4_NL` table rows is `tenta_ngram`'s decode bit for bit, its codes the
///   quantiser's.
/// - The gate of five rows is its definition's bits (gated and normed), and each row alone the batch's.
/// - The convolution of two seats' runs (five rows and one row) and a padded run is its definition's bits (the stream
///   and both histories), the padded run's slot untouched; the same rows as six one-row launches answer the same bits.
///
/// **Mutation caught.** A nibble read from the wrong half, a code table word out of place, a gate sign of zero taken as
/// positive, a norm over the wrong branch, a tap read one row off, a history shifted the wrong way or not written back,
/// or a padded run that writes moves a bit.
#[test]
#[ignore = "a card"]
#[allow(clippy::too_many_lines)]
fn the_ngram_kernels_answer_their_definitions_and_a_row_alone() {
    let (card, target) = open();
    // ---- the decode ----
    let decode = function(&card, &ngram_iq4nl_decode_f32(target, true).unwrap());
    let table = table_rows(3, 0x5eed);
    let blocks = (table.len() / 18) as u32;
    let rb = upload(&card, &table);
    let eb = card.alloc(4 * 32 * blocks as usize).expect("e");
    let ecb = card.alloc(32 * blocks as usize).expect("e codes");
    let esb = card.alloc(4 * blocks as usize).expect("e scales");
    launch(
        &decode,
        decode_launch_config(blocks).unwrap(),
        &[
            Arg::Ptr(&rb),
            Arg::Ptr(&eb),
            Arg::Ptr(&ecb),
            Arg::Ptr(&esb),
            Arg::U32(blocks),
        ],
    );
    let e = down_f32(&card, &eb, 32 * blocks as usize);
    let want = iq4nl_decode_reference(&table);
    same_bits(&e, &want, "e");
    for (head, row) in table.chunks(72).enumerate() {
        let mut host = vec![0.0_f32; 128];
        tenta_ngram::RowEncoding::Iq4Nl
            .decode(row, &mut host)
            .expect("decode");
        same_bits(
            &e[head * 128..(head + 1) * 128],
            &host,
            "e against tenta_ngram",
        );
    }
    let (codes, scales) = q8_of(&want);
    assert_eq!(down_bytes(&card, &ecb, codes.len()), codes, "e codes");
    same_scales(&down_f32(&card, &esb, scales.len()), &scales, "e");

    // ---- the gate ----
    let gate = function(&card, &ngram_gate_f32(target).unwrap());
    let stored = |seed| -> Vec<f32> { values(WIDTH, seed, 0.3).iter().map(|w| 1.0 + w).collect() };
    let (wk, wq, wc) = (stored(17), stored(19), stored(23));
    let keys = values(ROWS * WIDTH, 29, 6.0);
    let value = values(ROWS * HIDDEN, 31, 3.0);
    let stream = values(ROWS * WIDTH, 37, 9.0);
    let run_gate = |keys: &[f32], value: &[f32], stream: &[f32], rows: usize| {
        let (kb, vb, sb) = (
            up_f32(&card, keys),
            up_f32(&card, value),
            up_f32(&card, stream),
        );
        let (wkb, wqb, wcb) = (up_f32(&card, &wk), up_f32(&card, &wq), up_f32(&card, &wc));
        let gb = card.alloc(4 * rows * WIDTH).expect("gated");
        let nb = card.alloc(4 * rows * WIDTH).expect("normed");
        launch(
            &gate,
            gate_launch_config(rows as u32, BRANCHES as u32, HIDDEN as u32).unwrap(),
            &[
                Arg::Ptr(&kb),
                Arg::Ptr(&vb),
                Arg::Ptr(&sb),
                Arg::Ptr(&wkb),
                Arg::Ptr(&wqb),
                Arg::Ptr(&wcb),
                Arg::Ptr(&gb),
                Arg::Ptr(&nb),
                Arg::U32(HIDDEN as u32),
                Arg::U32(EPS.to_bits()),
            ],
        );
        (
            down_f32(&card, &gb, rows * WIDTH),
            down_f32(&card, &nb, rows * WIDTH),
        )
    };
    let (gated, normed) = run_gate(&keys, &value, &stream, ROWS);
    for row in 0..ROWS {
        let r = |v: &[f32], w: usize| v[row * w..(row + 1) * w].to_vec();
        let (g, n) = ngram_gate_reference(
            &r(&keys, WIDTH),
            &r(&value, HIDDEN),
            &r(&stream, WIDTH),
            [&wk, &wq, &wc],
            HIDDEN,
            EPS,
        );
        same_bits(&r(&gated, WIDTH), &g, "gated");
        same_bits(&r(&normed, WIDTH), &n, "normed");
        let (ga, na) = run_gate(&r(&keys, WIDTH), &r(&value, HIDDEN), &r(&stream, WIDTH), 1);
        same_bits(&ga, &g, "gated alone");
        same_bits(&na, &n, "normed alone");
    }
    // a NaN in row 0's branch 1 key: that branch's gated and normed values are NaN (the floor's `max` and the
    // clamped exp of the sigmoid had made a plausible half of it), every other value a clean run's bits
    let mut poisoned = keys.clone();
    poisoned[HIDDEN + 5] = f32::NAN;
    let (pg, pn) = run_gate(&poisoned, &value, &stream, ROWS);
    for i in 0..ROWS * WIDTH {
        if i / HIDDEN == 1 {
            assert!(pg[i].is_nan() && pn[i].is_nan(), "row 0 branch 1 [{i}]");
        } else {
            assert_eq!(
                pg[i].to_bits(),
                gated[i].to_bits(),
                "gated[{i}] beside a NaN"
            );
            assert_eq!(
                pn[i].to_bits(),
                normed[i].to_bits(),
                "normed[{i}] beside a NaN"
            );
        }
    }

    // ---- the convolution: seat 2 runs rows 0..5, seat 0 row 5, a padded run ----
    let conv = function(
        &card,
        &ngram_conv_f32(target, KERNEL as u32, DILATION as u32, PageStride::Packed).unwrap(),
    );
    let rows = 6;
    let weights: Vec<u16> = values(WIDTH * KERNEL, 41, 1.5)
        .iter()
        .map(|w| (w.to_bits() >> 16) as u16)
        .collect();
    let weight_bytes: Vec<u8> = weights.iter().flat_map(|w| w.to_le_bytes()).collect();
    let gated6 = values(rows * WIDTH, 43, 2.0);
    let normed6 = values(rows * WIDTH, 47, 3.0);
    let stream6 = values(rows * WIDTH, 53, 5.0);
    let seats = 3;
    let history = values(seats * HELD * WIDTH, 59, 2.0);
    let run_conv = |runs: &[(u32, u32, u32)]| {
        let (gb, nb, sb) = (
            up_f32(&card, &gated6),
            up_f32(&card, &normed6),
            up_f32(&card, &stream6),
        );
        let hb = up_f32(&card, &history);
        let wb = upload(&card, &weight_bytes);
        let slots: Vec<u32> = runs.iter().map(|r| r.0).collect();
        let starts: Vec<u32> = runs.iter().map(|r| r.1).collect();
        let counts: Vec<u32> = runs.iter().map(|r| r.2).collect();
        let (slb, stb, cb) = (
            up_u32(&card, &slots),
            up_u32(&card, &starts),
            up_u32(&card, &counts),
        );
        launch(
            &conv,
            conv_launch_config(runs.len() as u32, WIDTH as u32).unwrap(),
            &[
                Arg::Ptr(&gb),
                Arg::Ptr(&nb),
                Arg::Ptr(&sb),
                Arg::Ptr(&hb),
                Arg::Ptr(&hb),
                Arg::Ptr(&slb),
                Arg::Ptr(&slb),
                Arg::Ptr(&stb),
                Arg::Ptr(&cb),
                Arg::Ptr(&wb),
                Arg::U32(WIDTH as u32),
            ],
        );
        (
            down_f32(&card, &sb, rows * WIDTH),
            down_f32(&card, &hb, seats * HELD * WIDTH),
        )
    };
    let (got_stream, got_history) = run_conv(&[(2, 0, 5), (0, 5, 1), (NO_SEAT, 0, 6)]);
    let mut want_stream = stream6.clone();
    let mut want_history = history.clone();
    for (slot, start, count) in [(2_usize, 0_usize, 5_usize), (0, 5, 1)] {
        let span = start * WIDTH..(start + count) * WIDTH;
        ngram_conv_reference(
            &mut want_history[slot * HELD * WIDTH..(slot + 1) * HELD * WIDTH],
            &gated6[span.clone()],
            &normed6[span.clone()],
            &mut want_stream[span],
            &weights,
            WIDTH,
            KERNEL,
            DILATION,
        );
    }
    same_bits(
        &got_stream,
        &want_stream,
        "the stream after the convolution",
    );
    same_bits(&got_history, &want_history, "the histories");
    // seat 1's history (no run) is untouched by the padded run
    same_bits(
        &got_history[HELD * WIDTH..2 * HELD * WIDTH],
        &history[HELD * WIDTH..2 * HELD * WIDTH],
        "an untouched seat",
    );
    // the same rows one at a time, each a run of one row in a launch of its own, in order
    let mut stream_rows = stream6.clone();
    let mut history_rows = history.clone();
    for (slot, row) in [(2_u32, 0_u32), (2, 1), (2, 2), (0, 5), (2, 3), (2, 4)] {
        let (gb, nb) = (up_f32(&card, &gated6), up_f32(&card, &normed6));
        let (sb, hb) = (up_f32(&card, &stream_rows), up_f32(&card, &history_rows));
        let wb = upload(&card, &weight_bytes);
        let (slb, stb, cb) = (
            up_u32(&card, &[slot]),
            up_u32(&card, &[row]),
            up_u32(&card, &[1]),
        );
        launch(
            &conv,
            conv_launch_config(1, WIDTH as u32).unwrap(),
            &[
                Arg::Ptr(&gb),
                Arg::Ptr(&nb),
                Arg::Ptr(&sb),
                Arg::Ptr(&hb),
                Arg::Ptr(&hb),
                Arg::Ptr(&slb),
                Arg::Ptr(&slb),
                Arg::Ptr(&stb),
                Arg::Ptr(&cb),
                Arg::Ptr(&wb),
                Arg::U32(WIDTH as u32),
            ],
        );
        stream_rows = down_f32(&card, &sb, rows * WIDTH);
        history_rows = down_f32(&card, &hb, seats * HELD * WIDTH);
    }
    same_bits(&stream_rows, &got_stream, "the stream, row by row");
    same_bits(&history_rows, &got_history, "the histories, row by row");
    println!(
        "{target:?}: the IQ4_NL decode is tenta_ngram's, the gate and the convolution their definitions'; rows alone and runs cut into rows are the batch's bits"
    );
}

/// The fused road's inputs and outputs of one case: the stream after the write, `n`, its codes and scales, `low`, its
/// codes and the scalars.
struct Fused {
    written: Vec<f32>,
    n: Vec<f32>,
    n_codes: Vec<u8>,
    n_scales: Vec<f32>,
    low: Vec<f32>,
    low_codes: Vec<u8>,
    scalars: Vec<f32>,
}

/// The rows `rows` of `planes` (`slices` planes of `rows_all` rows of `width`) as planes of those rows alone.
fn planes_of_rows(
    planes: &[f32],
    slices: usize,
    rows_all: usize,
    width: usize,
    rows: std::ops::Range<usize>,
) -> Vec<f32> {
    let mut out = Vec::new();
    for s in 0..slices {
        let plane = &planes[s * rows_all * width..(s + 1) * rows_all * width];
        out.extend_from_slice(&plane[rows.start * width..rows.end * width]);
    }
    out
}

/// **The write and the norm, or the mix over a product's slices**, on `rows` rows: `fused` the decode road's launches
/// (`stream_write_norm` over `y`'s planes, the mix reading `[down | inject]`'s planes), else the launches they replace
/// (`sum_slices` of each product's planes, `stream_write_f32`, `stream_norm_f32`, the mix over the summed output).
#[allow(clippy::too_many_arguments)]
fn run_fused(
    card: &Arc<Card>,
    target: Target,
    q8: bool,
    fused: bool,
    (stream, gain, scalars): (&[f32], &[f32], &[f32]),
    (y_planes, di_planes): (&[f32], &[f32]),
    slices: usize,
    rows: usize,
) -> Fused {
    let m = rows as u32;
    let sum = function(card, &sum_slices(target).unwrap());
    let summed = |planes: &DeviceBuffer, count: usize| -> DeviceBuffer {
        let out = card.alloc(4 * count).expect("sum");
        let c = sum_launch_config(count as u32).unwrap();
        launch(
            &sum,
            c,
            &[
                Arg::Ptr(planes),
                Arg::Ptr(&out),
                Arg::U32(count as u32),
                Arg::U32(slices as u32),
            ],
        );
        out
    };
    let (sb, gb, scb) = (
        up_f32(card, stream),
        up_f32(card, gain),
        up_f32(card, scalars),
    );
    let nb = card.alloc(4 * rows * WIDTH).expect("n");
    let ncb = card.alloc(rows * WIDTH).expect("n codes");
    let nsb = card.alloc(4 * rows * WIDTH / 32).expect("n scales");
    let yp = up_f32(card, y_planes);
    let norm_config = norm_launch_config(m, BRANCHES as u32, HIDDEN as u32).unwrap();
    let code_args: Vec<Arg<'_>> = if q8 {
        vec![Arg::Ptr(&ncb), Arg::Ptr(&nsb)]
    } else {
        Vec::new()
    };
    if fused {
        let f = function(
            card,
            &stream_write_norm_f32(target, q8, HIDDEN as u32).unwrap(),
        );
        let mut args = vec![
            Arg::Ptr(&sb),
            Arg::Ptr(&yp),
            Arg::Ptr(&scb),
            Arg::Ptr(&gb),
            Arg::Ptr(&nb),
        ];
        args.extend(code_args.iter().copied());
        args.extend([
            Arg::U32(EPS.to_bits()),
            Arg::U32(slices as u32),
            Arg::U32((rows * HIDDEN) as u32),
        ]);
        launch(&f, norm_config, &args);
    } else {
        let y = if slices > 1 {
            summed(&yp, rows * HIDDEN)
        } else {
            up_f32(card, y_planes)
        };
        let write = function(card, &stream_write_f32(target).unwrap());
        launch(
            &write,
            element_launch_config(m, HIDDEN as u32, BRANCHES as u32).unwrap(),
            &[
                Arg::Ptr(&sb),
                Arg::Ptr(&y),
                Arg::Ptr(&scb),
                Arg::U32(HIDDEN as u32),
                Arg::U32(BRANCHES as u32),
            ],
        );
        let norm = function(card, &stream_norm_f32(target, q8).unwrap());
        let mut args = vec![Arg::Ptr(&sb), Arg::Ptr(&gb), Arg::Ptr(&nb)];
        args.extend(code_args.iter().copied());
        args.extend([Arg::U32(HIDDEN as u32), Arg::U32(EPS.to_bits())]);
        launch(&norm, norm_config, &args);
    }
    let dp = up_f32(card, di_planes);
    let di = if !fused && slices > 1 {
        summed(&dp, rows * DI_STRIDE)
    } else {
        up_f32(card, di_planes)
    };
    let (di_slices, di_plane) = if fused {
        (slices as u32, (rows * DI_STRIDE) as u32)
    } else {
        (1, (rows * DI_STRIDE) as u32)
    };
    let lowb = card.alloc(4 * rows * RANK).expect("low");
    let lcb = card.alloc(rows * RANK).expect("low codes");
    let lsb = card.alloc(4 * rows * RANK / 32).expect("low scales");
    let outs = card.alloc(4 * rows * BRANCHES).expect("scalars");
    let mix = function(card, &stream_mix_scalars_f32(target, true).unwrap());
    launch(
        &mix,
        row_launch_config(m, RANK as u32, BRANCHES as u32).unwrap(),
        &[
            Arg::Ptr(if fused { &dp } else { &di }),
            Arg::Ptr(&lowb),
            Arg::Ptr(&lcb),
            Arg::Ptr(&lsb),
            Arg::Ptr(&outs),
            Arg::U32(RANK as u32),
            Arg::U32(BRANCHES as u32),
            Arg::U32(BRANCHES as u32),
            Arg::U32(DI_STRIDE as u32),
            Arg::U32(di_slices),
            Arg::U32(di_plane),
        ],
    );
    Fused {
        written: down_f32(card, &sb, rows * WIDTH),
        n: down_f32(card, &nb, rows * WIDTH),
        n_codes: if q8 {
            down_bytes(card, &ncb, rows * WIDTH)
        } else {
            Vec::new()
        },
        n_scales: if q8 {
            down_f32(card, &nsb, rows * WIDTH / 32)
        } else {
            Vec::new()
        },
        low: down_f32(card, &lowb, rows * RANK),
        low_codes: down_bytes(card, &lcb, rows * RANK),
        scalars: down_f32(card, &outs, rows * BRANCHES),
    }
}

fn same_fused(got: &Fused, want: &Fused, what: &str) {
    same_bits(
        &got.written,
        &want.written,
        &format!("{what}: the written stream"),
    );
    same_bits(&got.n, &want.n, &format!("{what}: n"));
    assert_eq!(got.n_codes, want.n_codes, "{what}: n codes");
    same_scales(&got.n_scales, &want.n_scales, &format!("{what}: n"));
    same_bits(&got.low, &want.low, &format!("{what}: low"));
    assert_eq!(got.low_codes, want.low_codes, "{what}: low codes");
    same_bits(&got.scalars, &want.scalars, &format!("{what}: scalars"));
}

/// **The decode road's fused residual launches are the unfused chain's bits, alone and in a batch** (ignored: a card;
/// TF-P02-140, the Stream engine's decode fusion).
///
/// `stream_write_norm` (plain and with `Q8_0` codes) over a block output given as 1, 2 and 16 slice planes against
/// `sum_slices`, `stream_write_f32` and `stream_norm_f32` launched in turn; the mix reading `[down | inject]`'s 1, 2 and
/// 16 planes (272 values a row) against `sum_slices` and the mix over the sum: every written stream value, `n`, code,
/// scale, `low` and scalar the same bits, over five rows, and each of rows 0, 2 and 4 alone the batch's bits.
///
/// **Mutation caught.** The fused write's multiply and add fused into one `fma`, the planes summed from the last or
/// with another plane stride, the write's scalar read from another branch or row, the norm reading the stream before the
/// write lands, the mix's inject read from plane 0 only.
#[test]
#[ignore = "a card"]
fn the_fused_residual_launches_are_the_unfused_chains_bits() {
    let (card, target) = open();
    let stream = values(ROWS * WIDTH, 31, 8.0);
    let gain: Vec<f32> = values(WIDTH, 37, 0.3).iter().map(|w| 1.0 + w).collect();
    let scalars = values(ROWS * BRANCHES, 41, 3.0);
    for slices in [1_usize, 2, 16] {
        let y_planes = values(slices * ROWS * HIDDEN, 43 + slices as u32, 4.0);
        let di_planes = values(slices * ROWS * DI_STRIDE, 47 + slices as u32, 12.0);
        for q8 in [false, true] {
            let inputs = (&stream[..], &gain[..], &scalars[..]);
            let planes = (&y_planes[..], &di_planes[..]);
            let fused = run_fused(&card, target, q8, true, inputs, planes, slices, ROWS);
            let chain = run_fused(&card, target, q8, false, inputs, planes, slices, ROWS);
            same_fused(&fused, &chain, &format!("{slices} slices, q8 {q8}"));
            for row in [0, 2, ROWS - 1] {
                let r = |v: &[f32], w: usize| v[row * w..(row + 1) * w].to_vec();
                let y_row = planes_of_rows(&y_planes, slices, ROWS, HIDDEN, row..row + 1);
                let di_row = planes_of_rows(&di_planes, slices, ROWS, DI_STRIDE, row..row + 1);
                let alone = run_fused(
                    &card,
                    target,
                    q8,
                    true,
                    (&r(&stream, WIDTH), &gain, &r(&scalars, BRANCHES)),
                    (&y_row, &di_row),
                    slices,
                    1,
                );
                let rows_of = |v: &[f32], w: usize| v[row * w..(row + 1) * w].to_vec();
                let codes_of = |v: &[u8], w: usize| {
                    if v.is_empty() {
                        Vec::new()
                    } else {
                        v[row * w..(row + 1) * w].to_vec()
                    }
                };
                let batch_row = Fused {
                    written: rows_of(&fused.written, WIDTH),
                    n: rows_of(&fused.n, WIDTH),
                    n_codes: codes_of(&fused.n_codes, WIDTH),
                    n_scales: if q8 {
                        rows_of(&fused.n_scales, WIDTH / 32)
                    } else {
                        Vec::new()
                    },
                    low: rows_of(&fused.low, RANK),
                    low_codes: codes_of(&fused.low_codes, RANK),
                    scalars: rows_of(&fused.scalars, BRANCHES),
                };
                same_fused(
                    &alone,
                    &batch_row,
                    &format!("{slices} slices, q8 {q8}, row {row} alone"),
                );
            }
        }
    }
    println!(
        "{target:?}: the fused write and norm and the mix over planes are the unfused launches' bits; rows alone the batch's"
    );
}
