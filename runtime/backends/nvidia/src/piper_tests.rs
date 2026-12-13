// =============================================================================
// File: piper_tests.rs
// Description: The Piper voice's kernels against their CPU definitions on the card, and a real voice through the engine
//              against the independent CPU voice (`tenta-reference::vits`): samples, determinism and speed. Hardware, run
//              by hand.
// Example: cargo test --release -p tenta-backend-nvidia --lib piper -- --ignored --nocapture --test-threads 1
// =============================================================================

// `as_chunks` is newer than the workspace's rustc.
#![allow(clippy::chunks_exact_to_as_chunks)]

use super::*;
use crate::driver::Driver;
use crate::emitter::kernels::vits_kernels::reference;
use crate::kernel::Target;
use std::path::PathBuf;

/// A deterministic stream of values in `[-scale, scale)`.
struct Values(u64);

impl Values {
    fn next(&mut self, scale: f32) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 40) as f32 / (1_u64 << 24) as f32 * 2.0 - 1.0) * scale
    }

    fn many(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| self.next(scale)).collect()
    }
}

struct Bench {
    card: Arc<Card>,
    keep: Vec<Arc<LoadedModule>>,
    target: Target,
}

impl Bench {
    fn open() -> Self {
        let card = Driver::load().expect("the driver").open(0).expect("card 0");
        let target = crate::engine::target_of(&card).expect("a target");
        Self {
            card,
            keep: Vec::new(),
            target,
        }
    }

    fn kernel(
        &mut self,
        build: fn(Target) -> Result<crate::emitter::PtxKernel, crate::emitter::EmitError>,
    ) -> Function {
        load_kernel(
            &self.card,
            build(self.target).expect("built"),
            &mut self.keep,
        )
        .expect("loaded")
    }

    fn floats(&self, values: &[f32]) -> DeviceBuffer {
        crate::engine::upload(&self.card, &bytes_of_f32(values)).expect("uploaded")
    }

    fn words(&self, values: &[u32]) -> DeviceBuffer {
        crate::engine::upload(&self.card, &bytes_of_u32(values)).expect("uploaded")
    }

    fn zeros(&self, n: usize) -> DeviceBuffer {
        crate::engine::zeros(&self.card, n * 4).expect("allocated")
    }

    fn read(buffer: &DeviceBuffer, n: usize) -> Vec<f32> {
        let mut bytes = vec![0_u8; n * 4];
        buffer
            .view(0, n * 4)
            .expect("a view")
            .read(&mut bytes)
            .expect("read");
        bytes
            .chunks_exact(4)
            .map(|w| f32::from_le_bytes([w[0], w[1], w[2], w[3]]))
            .collect()
    }
}

fn launch(function: &Function, config: Option<LaunchConfig>, args: &[Arg<'_>]) {
    let config = config.expect("a launch");
    function
        .launch(config.grid, config.block, 0, args, None)
        .expect("launched");
    function.card().synchronize().expect("ran");
}

fn assert_bits(got: &[f32], want: &[f32], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}");
    if let Some(i) = (0..got.len()).find(|i| got[*i].to_bits() != want[*i].to_bits()) {
        panic!(
            "{what}: element {i} is {} and the reference {}",
            got[i], want[i]
        );
    }
}

/// The worst relative difference, a NaN classified first: a NaN on one side alone fails, a NaN on both passes, and
/// equal values (an infinity among them) differ by nothing; `f32::max` would drop a NaN difference.
fn assert_near(got: &[f32], want: &[f32], bound: f32, what: &str) -> f32 {
    assert_eq!(got.len(), want.len(), "{what}");
    if let Some(i) = (0..got.len()).find(|i| got[*i].is_nan() != want[*i].is_nan()) {
        panic!(
            "{what}: element {i} is {} and the reference {}",
            got[i], want[i]
        );
    }
    let worst = got
        .iter()
        .zip(want)
        .filter(|(a, _)| !a.is_nan())
        .map(|(a, b)| {
            if a == b {
                return 0.0;
            }
            let d = (a - b).abs() / (1.0 + b.abs());
            if d.is_nan() { f32::INFINITY } else { d }
        })
        .fold(0.0_f32, f32::max);
    assert!(worst <= bound, "{what}: {worst} past {bound}");
    worst
}

/// **The convolutions answer their CPU definitions bit for bit**: the tiled kernel over channel and step counts that
/// are not multiples of its tile, with and without a bias, a residual, a dilation and a leaky input; the grouped kernel
/// over one group (the same bits as the tiled one) and a depthwise layer; the transposed convolution at the vocoder's
/// strides.
///
/// **Mutation.** A tap added in another order, the leaky slope or the residual applied after the store, a padding off by
/// one: a bit differs.
#[test]
#[ignore = "opens a NVIDIA card"]
fn the_convolutions_answer_their_references_bit_for_bit() {
    let mut bench = Bench::open();
    let tiled = bench.kernel(vk::vits_conv1d_tiled_f32);
    let grouped = bench.kernel(vk::vits_conv1d_grouped_f32);
    let transposed = bench.kernel(vk::vits_conv_t1d_tiled_f32);
    let mut values = Values(0x9E37_79B9_7F4A_7C15);
    // (cin, cout, tin, kernel, dilation, pad, bias, residual, slope)
    let cases = [
        (192, 192, 37, 1, 1, 0, true, false, 1.0_f32),
        (192, 384, 200, 5, 1, 2, true, false, 1.0),
        (96, 29, 131, 3, 1, 1, true, true, 1.0),
        (64, 64, 300, 7, 3, 9, true, true, 0.1),
        (32, 1, 257, 7, 1, 3, false, false, 0.01),
        (5, 3, 3, 11, 5, 25, true, true, 0.1),
    ];
    for (cin, cout, tin, kernel, dilation, pad, has_bias, has_res, slope) in cases {
        let tout = tin + 2 * pad - dilation * (kernel - 1);
        let x = values.many(cin * tin, 2.0);
        let w = values.many(cout * cin * kernel, 0.3);
        let b = values.many(cout, 0.5);
        let r = values.many(cout * tout, 1.0);
        let want = reference::conv1d(
            &x,
            &w,
            has_bias.then_some(&b[..]),
            has_res.then_some(&r[..]),
            (cin, cout, tin),
            (kernel, dilation, pad, 1),
            slope,
        );
        let (dx, dw, db, dr) = (
            bench.floats(&x),
            bench.floats(&w),
            bench.floats(&b),
            bench.floats(&r),
        );
        let flags =
            u32::from(has_bias) * vk::VITS_CONV_BIAS + u32::from(has_res) * vk::VITS_CONV_RESIDUAL;
        let words = [cin, cout, tin, tout, kernel, dilation, pad].map(|v| Arg::U32(v as u32));
        for (function, config, groups) in [
            (
                &tiled,
                vk::conv_tiled_launch_config(cout as u32, tout as u32),
                None,
            ),
            (
                &grouped,
                vk::per_channel_launch_config(cout as u32, tout as u32),
                Some(1_u32),
            ),
        ] {
            let y = bench.zeros(cout * tout);
            let mut args = vec![
                Arg::Ptr(&dx),
                Arg::Ptr(&dw),
                Arg::Ptr(&db),
                Arg::Ptr(&dr),
                Arg::Ptr(&y),
            ];
            args.extend(words);
            args.push(Arg::U32(flags));
            if let Some(groups) = groups {
                args.push(Arg::U32(groups));
            }
            args.push(Arg::U32(slope.to_bits()));
            launch(function, config, &args);
            assert_bits(
                &Bench::read(&y, cout * tout),
                &want,
                &format!("conv {cin}->{cout} k{kernel} d{dilation} groups {groups:?}"),
            );
        }
    }
    // depthwise: 192 groups of one channel, as the duration predictor's separable layers
    for dilation in [1, 3, 9] {
        let (c, tin, kernel) = (192, 45, 3);
        let pad = dilation;
        let x = values.many(c * tin, 2.0);
        let w = values.many(c * kernel, 0.5);
        let b = values.many(c, 0.5);
        let want = reference::conv1d(
            &x,
            &w,
            Some(&b),
            None,
            (c, c, tin),
            (kernel, dilation, pad, c),
            1.0,
        );
        let (dx, dw, db) = (bench.floats(&x), bench.floats(&w), bench.floats(&b));
        let y = bench.zeros(c * tin);
        let mut args = vec![
            Arg::Ptr(&dx),
            Arg::Ptr(&dw),
            Arg::Ptr(&db),
            Arg::Ptr(&db),
            Arg::Ptr(&y),
        ];
        args.extend([c, c, tin, tin, kernel, dilation, pad].map(|v| Arg::U32(v as u32)));
        args.extend([
            Arg::U32(vk::VITS_CONV_BIAS),
            Arg::U32(c as u32),
            Arg::U32(1.0_f32.to_bits()),
        ]);
        launch(
            &grouped,
            vk::per_channel_launch_config(c as u32, tin as u32),
            &args,
        );
        assert_bits(&Bench::read(&y, c * tin), &want, "depthwise");
    }
    // (cin, cout, tin, kernel, stride, pad)
    for (cin, cout, tin, kernel, stride, pad) in [
        (512, 256, 23, 16, 8, 4),
        (128, 64, 50, 8, 4, 2),
        (7, 5, 4, 4, 2, 1),
    ] {
        let tout = (tin - 1) * stride + kernel - 2 * pad;
        let x = values.many(cin * tin, 2.0);
        let w = values.many(cin * cout * kernel, 0.2);
        let b = values.many(cout, 0.5);
        let want = reference::conv_t1d(
            &x,
            &w,
            Some(&b),
            (cin, cout, tin),
            (kernel, stride, pad),
            0.1,
        );
        let (dx, dw, db) = (bench.floats(&x), bench.floats(&w), bench.floats(&b));
        let y = bench.zeros(cout * tout);
        let mut args = vec![Arg::Ptr(&dx), Arg::Ptr(&dw), Arg::Ptr(&db), Arg::Ptr(&y)];
        args.extend([cin, cout, tin, tout, kernel, stride, pad].map(|v| Arg::U32(v as u32)));
        args.extend([Arg::U32(vk::VITS_CONV_BIAS), Arg::U32(0.1_f32.to_bits())]);
        launch(
            &transposed,
            vk::conv_t_launch_config(cout as u32, tout as u32, stride as u32, pad as u32),
            &args,
        );
        assert_bits(
            &Bench::read(&y, cout * tout),
            &want,
            &format!("transposed {cin}->{cout} stride {stride}"),
        );
    }
}

/// **The other steps answer their CPU definitions**: bit for bit where the kernel uses no transcendental (LayerNorm,
/// ReLU, GELU, leaky, scale, copy, affine, divide, add, subtract, the embedding, the flip), within a few ulp-scaled bounds
/// where it does (`tanh`, the gate, the attention, the spline, the expansion).
#[test]
#[ignore = "opens a NVIDIA card"]
#[allow(clippy::too_many_lines)]
fn the_steps_answer_their_references() {
    let mut bench = Bench::open();
    let mut values = Values(0x2545_F491_4F6C_DD1D);
    // LayerNorm
    let ln = bench.kernel(vk::vits_layer_norm_f32);
    let (c, t) = (192, 301);
    let x = values.many(c * t, 3.0);
    let (g, b) = (values.many(c, 1.0), values.many(c, 1.0));
    let (dx, dg, db) = (bench.floats(&x), bench.floats(&g), bench.floats(&b));
    let y = bench.zeros(c * t);
    launch(
        &ln,
        vk::elementwise_launch_config(t as u32),
        &[
            Arg::Ptr(&dx),
            Arg::Ptr(&dg),
            Arg::Ptr(&db),
            Arg::Ptr(&y),
            Arg::U32(c as u32),
            Arg::U32(t as u32),
        ],
    );
    assert_bits(
        &Bench::read(&y, c * t),
        &reference::layer_norm(&x, &g, &b, c, t),
        "layer norm",
    );
    // unary
    let unary = bench.kernel(vk::vits_unary_f32);
    let n = 5000;
    let x = values.many(n, 6.0);
    let dx = bench.floats(&x);
    for (op, a, b) in [
        (vk::VITS_RELU, 0.0, 0.0),
        (vk::VITS_GELU, 0.0, 0.0),
        (vk::VITS_LEAKY, 0.1, 0.0),
        (vk::VITS_SCALE, 0.3, 0.0),
        (vk::VITS_COPY, 0.0, 0.0),
        (vk::VITS_AFFINE, 0.7, -1.3),
        (vk::VITS_DIVIDE, 3.0, 0.0),
        (vk::VITS_TANH, 0.0, 0.0),
    ] {
        let y = bench.zeros(n);
        launch(
            &unary,
            vk::elementwise_launch_config(n as u32),
            &[
                Arg::Ptr(&dx),
                Arg::Ptr(&y),
                Arg::U32(n as u32),
                Arg::U32(op),
                Arg::U32(f32::to_bits(a)),
                Arg::U32(f32::to_bits(b)),
            ],
        );
        let want: Vec<f32> = x.iter().map(|v| reference::unary(*v, op, a, b)).collect();
        let got = Bench::read(&y, n);
        if op == vk::VITS_TANH {
            assert_near(&got, &want, 4e-7, "tanh");
        } else {
            assert_bits(&got, &want, &format!("unary {op}"));
        }
    }
    // binary
    let binary = bench.kernel(vk::vits_binary_f32);
    let z = values.many(n, 6.0);
    let dz = bench.floats(&z);
    for op in [0_u32, 1] {
        let y = bench.zeros(n);
        launch(
            &binary,
            vk::elementwise_launch_config(n as u32),
            &[
                Arg::Ptr(&dx),
                Arg::Ptr(&dz),
                Arg::Ptr(&y),
                Arg::U32(n as u32),
                Arg::U32(op),
            ],
        );
        let want: Vec<f32> = x
            .iter()
            .zip(&z)
            .map(|(a, b)| if op == 0 { a + b } else { a - b })
            .collect();
        assert_bits(&Bench::read(&y, n), &want, "binary");
    }
    // gate: tanh(a) sigmoid(b) over the first half
    let gate = bench.kernel(vk::vits_gate_f32);
    let half = n / 2;
    let y = bench.zeros(half);
    launch(
        &gate,
        vk::elementwise_launch_config(half as u32),
        &[Arg::Ptr(&dx), Arg::Ptr(&y), Arg::U32(half as u32)],
    );
    let want: Vec<f32> = (0..half)
        .map(|i| x[i].tanh() * (1.0 / (1.0 + (-x[half + i]).exp())))
        .collect();
    assert_near(&Bench::read(&y, half), &want, 6e-7, "gate");
    // a NaN in the sigmoid half (beside `a = 1`, and beside a random `a`) and in the tanh half answers NaN, every other
    // element its clean bits
    let mut poisoned = x.clone();
    poisoned[7] = 1.0;
    poisoned[half + 7] = f32::NAN;
    poisoned[half + 3] = f32::NAN;
    poisoned[5] = f32::NAN;
    let (dp, yp) = (bench.floats(&poisoned), bench.zeros(half));
    launch(
        &gate,
        vk::elementwise_launch_config(half as u32),
        &[Arg::Ptr(&dp), Arg::Ptr(&yp), Arg::U32(half as u32)],
    );
    let (clean, got) = (Bench::read(&y, half), Bench::read(&yp, half));
    for i in 0..half {
        if [3, 5, 7].contains(&i) {
            assert!(got[i].is_nan(), "gate[{i}] of a NaN is {}", got[i]);
        } else {
            assert_eq!(
                got[i].to_bits(),
                clean[i].to_bits(),
                "gate[{i}] beside a NaN"
            );
        }
    }
    // embedding and flip
    let embed = bench.kernel(vk::vits_embed_f32);
    let (channels, vocab, time) = (192, 40, 33);
    let table = values.many(vocab * channels, 1.0);
    let ids: Vec<u32> = (0..time).map(|i| ((i * 7 + 3) % vocab) as u32).collect();
    let (dt, di) = (bench.floats(&table), bench.words(&ids));
    let y = bench.zeros(channels * time);
    let scale = (channels as f32).sqrt();
    launch(
        &embed,
        vk::elementwise_launch_config((channels * time) as u32),
        &[
            Arg::Ptr(&dt),
            Arg::Ptr(&di),
            Arg::Ptr(&y),
            Arg::U32(channels as u32),
            Arg::U32(time as u32),
            Arg::U32(scale.to_bits()),
        ],
    );
    let mut want = vec![0.0; channels * time];
    for (ti, id) in ids.iter().enumerate() {
        for ch in 0..channels {
            want[ch * time + ti] = table[*id as usize * channels + ch] * scale;
        }
    }
    assert_bits(&Bench::read(&y, channels * time), &want, "embedding");
    let flip = bench.kernel(vk::vits_flip_f32);
    let (rows, time) = (192, 77);
    let x2 = values.many(rows * time, 1.0);
    let dx2 = bench.floats(&x2);
    let y = bench.zeros(rows * time);
    launch(
        &flip,
        vk::elementwise_launch_config((rows * time) as u32),
        &[
            Arg::Ptr(&dx2),
            Arg::Ptr(&y),
            Arg::U32(rows as u32),
            Arg::U32(time as u32),
        ],
    );
    let want: Vec<f32> = (0..rows * time)
        .map(|i| x2[(rows - 1 - i / time) * time + i % time])
        .collect();
    assert_bits(&Bench::read(&y, rows * time), &want, "flip");
    // attention at short and long sequences (the window reaches past both ends of a short one)
    let attention = bench.kernel(vk::vits_attention_f32);
    for time in [1_usize, 3, 9, 130, 512] {
        let (heads, kc, window) = (2, 96, 4);
        let (q, k, v) = (
            values.many(heads * kc * time, 2.0),
            values.many(heads * kc * time, 2.0),
            values.many(heads * kc * time, 2.0),
        );
        let (rk, rv) = (
            values.many((2 * window + 1) * kc, 1.0),
            values.many((2 * window + 1) * kc, 1.0),
        );
        let scale = (kc as f32).sqrt().recip();
        let want = reference::attention(&q, &k, &v, &rk, &rv, (time, heads, kc, window), scale);
        let (dq, dk, dv, drk, drv) = (
            bench.floats(&q),
            bench.floats(&k),
            bench.floats(&v),
            bench.floats(&rk),
            bench.floats(&rv),
        );
        let y = bench.zeros(heads * kc * time);
        launch(
            &attention,
            Some(LaunchConfig {
                grid: [time as u32, heads as u32, 1],
                block: [128, 1, 1],
                dynamic_shared_bytes: 0,
            }),
            &[
                Arg::Ptr(&dq),
                Arg::Ptr(&dk),
                Arg::Ptr(&dv),
                Arg::Ptr(&drk),
                Arg::Ptr(&drv),
                Arg::Ptr(&y),
                Arg::U32(time as u32),
                Arg::U32(kc as u32),
                Arg::U32(window as u32),
                Arg::U32(scale.to_bits()),
            ],
        );
        assert_near(
            &Bench::read(&y, heads * kc * time),
            &want,
            2e-6,
            &format!("attention over {time}"),
        );
    }
    // spline: inside and outside the bound
    let spline = bench.kernel(vk::vits_spline_f32);
    let inv = 192.0_f32.sqrt().recip();
    let time = 700;
    let z1 = values.many(time, 6.0);
    let hh = values.many(29 * time, 3.0);
    let (dz1, dhh) = (bench.floats(&z1), bench.floats(&hh));
    let y = bench.zeros(time);
    launch(
        &spline,
        vk::elementwise_launch_config(time as u32),
        &[
            Arg::Ptr(&dz1),
            Arg::Ptr(&dhh),
            Arg::Ptr(&y),
            Arg::U32(time as u32),
            Arg::U32(inv.to_bits()),
        ],
    );
    let want: Vec<f32> = (0..time)
        .map(|ti| {
            let column: Vec<f32> = (0..29).map(|r| hh[r * time + ti]).collect();
            reference::spline(z1[ti], &column, inv)
        })
        .collect();
    assert_near(&Bench::read(&y, time), &want, 2e-5, "spline");
    // the prior's expansion
    let expand = bench.kernel(vk::vits_expand_f32);
    let (channels, time, frames) = (192, 11, 97);
    let stats = values.many(2 * channels * time, 1.5);
    let index: Vec<u32> = (0..frames).map(|f| (f * time / frames) as u32).collect();
    let draws = values.many(channels * frames, 2.0);
    let (ds, dix, dd) = (
        bench.floats(&stats),
        bench.words(&index),
        bench.floats(&draws),
    );
    let y = bench.zeros(channels * frames);
    let noise = 0.667_f32;
    launch(
        &expand,
        vk::elementwise_launch_config((channels * frames) as u32),
        &[
            Arg::Ptr(&ds),
            Arg::Ptr(&dix),
            Arg::Ptr(&dd),
            Arg::Ptr(&y),
            Arg::U32(channels as u32),
            Arg::U32(time as u32),
            Arg::U32(frames as u32),
            Arg::U32(noise.to_bits()),
        ],
    );
    let mut want = vec![0.0; channels * frames];
    for ch in 0..channels {
        for (f, token) in index.iter().enumerate() {
            let token = *token as usize;
            let mean = stats[ch * time + token];
            let logs = stats[(channels + ch) * time + token];
            want[ch * frames + f] = mean + draws[ch * frames + f] * logs.exp() * noise;
        }
    }
    assert_near(&Bench::read(&y, channels * frames), &want, 1e-6, "expand");
}

/// **The lifetime placement never overlaps two live tensors** and keeps a kept tensor to the end.
#[test]
fn the_scratch_placement_keeps_live_tensors_apart() {
    let mut rec = Recorder::new();
    let a = rec.alloc(100);
    let b = rec.alloc(70);
    let c = rec.alloc(300);
    let d = rec.alloc(64);
    let config = vk::elementwise_launch_config(1);
    rec.push(
        Kernel::Unary,
        config,
        vec![Param::Scratch(a), Param::Scratch(b)],
    )
    .expect("pushed");
    rec.push(
        Kernel::Unary,
        config,
        vec![Param::Scratch(b), Param::Scratch(c)],
    )
    .expect("pushed");
    rec.push(
        Kernel::Unary,
        config,
        vec![Param::Scratch(c), Param::Scratch(d)],
    )
    .expect("pushed");
    rec.keep(b);
    let (offsets, peak) = rec.place();
    let range = |buf: Buf| offsets[buf.tensor]..offsets[buf.tensor] + rec.floats[buf.tensor];
    let overlaps = |x: Buf, y: Buf| range(x).start < range(y).end && range(y).start < range(x).end;
    // a and b, b and c, c and d are live together; b is kept, so it is apart from d too
    assert!(!overlaps(a, b) && !overlaps(b, c) && !overlaps(c, d) && !overlaps(b, d));
    // a is dead once c is written: c may take its range
    assert!(peak < 128 + 128 + 320 + 64);
}

fn voice_path() -> PathBuf {
    std::env::var_os("TENTA_PIPER_ONNX").map_or_else(
        || {
            PathBuf::from(tenta_test_models::path(
                "piper-voices/pl_PL-darkman-medium.onnx",
            ))
        },
        PathBuf::from,
    )
}

/// **A real voice speaks what the independent CPU voice speaks.** The voice file is made the resident artifact the host
/// loads (`tenta_serving::piper_artifact`), the engine is cut over its sealed constants, and at zero noise its samples are
/// compared with `tenta-reference`'s VITS reading the ONNX file itself; at the voice's own noise the same seed answers
/// the same bits twice and another seed other samples. The warm speed is printed as audio seconds per wall second.
#[test]
#[ignore = "opens a NVIDIA card and reads a Piper voice (TENTA_PIPER_ONNX)"]
fn a_real_voice_speaks_what_the_reference_voice_speaks() {
    let path = voice_path();
    let artifact =
        tenta_serving::piper_artifact::voice_artifact_from_path(&path).expect("the artifact");
    let onnx = std::fs::read(&path).expect("the voice");
    let config = tenta_tts::config::PiperConfig::parse(
        &std::fs::read_to_string(format!("{}.json", path.display())).expect("the config"),
    )
    .expect("the config parses");
    let card = Driver::load().expect("the driver").open(0).expect("card 0");
    // what the build takes of the card, by the audit's reading, and what the card's ledger backs before it
    let (taken_before, backed_before) = (card.audit_before(), card.ledger().backed());
    let mut voice =
        NvidiaVoice::from_resident(&card, &artifact.metadata, &artifact.stream).expect("the voice");
    // **the voice's weights are an account of the card's ledger** (ADR-0069 step 2a), and it holds no scratch before
    // its first request
    let (weights_held, scratch_held) = voice.held_on_card_bytes();
    let backed = card.ledger().backed() - backed_before;
    eprintln!("voice held weights={weights_held} scratch={scratch_held} ledger_backed={backed}");
    assert!(weights_held > 0 && scratch_held == 0);
    assert!(
        backed >= weights_held && backed - weights_held < crate::driver::CLASS_GRANULE,
        "the ledger backs {backed} bytes for {weights_held} counted"
    );
    crate::engine::held::check_count_against_the_card(&card, taken_before, weights_held);
    let facts = *voice.facts();
    println!(
        "voice {} rate {} hop {} frames/id {} working set {} MiB",
        path.display(),
        facts.sample_rate,
        facts.hop,
        facts.max_frames_per_id,
        facts.working_set_bytes >> 20
    );
    let reference = tenta_reference::vits::VitsModel::from_onnx(&onnx).expect("the reference");
    // the host's own phonemizer (`tenta_tts::polish`, the one the speech route runs) makes the phonemes
    let texts = [
        "Dzień dobry.",
        "Szedł szedł po szosie i zastanawiał się, co zrobić z tak pięknie zaczętego dnia, \
         kiedy słońce świeciło nad polami, a wiatr niósł zapach skoszonej trawy.",
    ];
    let sentences: Vec<String> = texts
        .iter()
        .map(|text| tenta_tts::polish::PolishPhonemizer.phonemize(text))
        .collect();
    for phonemes in &sentences {
        let ids: Vec<u32> = config
            .ids(phonemes)
            .expect("ids")
            .into_iter()
            .map(|id| id as u32)
            .collect();
        let mut out =
            vec![0.0_f32; ids.len() * facts.max_frames_per_id as usize * facts.hop as usize];
        let written = voice
            .synthesize(&ids, [0.0, config.length_scale, 0.0], 7, &mut out)
            .expect("spoken");
        let wide: Vec<usize> = ids.iter().map(|id| *id as usize).collect();
        let (want, _) = reference
            .infer(
                &wide,
                [0.0, config.length_scale, 0.0],
                &mut tenta_reference::vits::ZeroNoise,
            )
            .expect("the reference speaks");
        assert_eq!(written, want.len(), "{phonemes}: the frame counts differ");
        let worst = out[..written]
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        println!(
            "{} ids, {written} samples ({:.2} s): max abs difference to the CPU voice {worst:.3e}",
            ids.len(),
            written as f64 / f64::from(facts.sample_rate)
        );
        assert!(worst < 2e-3, "{phonemes}: {worst}");
        // with noise: the same seed twice is the same bits, another seed is other samples
        let scales = [config.noise_scale, config.length_scale, config.noise_w];
        let mut again = out.clone();
        let first = voice
            .synthesize(&ids, scales, 11, &mut out)
            .expect("spoken");
        let second = voice
            .synthesize(&ids, scales, 11, &mut again)
            .expect("spoken");
        assert_eq!(first, second);
        assert!(
            out[..first]
                .iter()
                .zip(&again[..second])
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
        let mut other = out.clone();
        let third = voice
            .synthesize(&ids, scales, 12, &mut other)
            .expect("spoken");
        assert!(third != first || out[..first] != other[..third]);
    }
    // warm speed: the long sentence at the voice's own scales, several runs
    let ids: Vec<u32> = config
        .ids(&sentences[1])
        .expect("ids")
        .into_iter()
        .map(|id| id as u32)
        .collect();
    let mut out = vec![0.0_f32; ids.len() * facts.max_frames_per_id as usize * facts.hop as usize];
    let scales = [config.noise_scale, config.length_scale, config.noise_w];
    for run in 0..6 {
        let started = std::time::Instant::now();
        let written = voice
            .synthesize(&ids, scales, 5 + run, &mut out)
            .expect("spoken");
        let wall = started.elapsed().as_secs_f64();
        let audio = written as f64 / f64::from(facts.sample_rate);
        println!(
            "run {run}: {audio:.2} s of audio in {:.1} ms: {:.1} audio-s/s",
            wall * 1e3,
            audio / wall
        );
    }
    // **no request the voice admits plans a scratch past the bound its working set declares** (the never-fits guard
    // refuses past it, and the plan's placement is first-fit, which is not monotone by construction): every count of
    // ids from one to the most, **sampled** at five frame counts an id (the fewest, the most and three between), not
    // every one
    let (encode_cap, decode_cap) = voice
        .planned_bytes(
            NVIDIA_VOICE_MAX_IDS as usize,
            NVIDIA_VOICE_MAX_IDS as usize * facts.max_frames_per_id as usize,
        )
        .expect("the bound's plan");
    assert_eq!(
        (encode_cap as u64) + (decode_cap as u64),
        facts.working_set_bytes
    );
    let mut swept = 0;
    for ids in 1..=NVIDIA_VOICE_MAX_IDS as usize {
        for frames_per_id in [1, 2, 7, 33, facts.max_frames_per_id as usize] {
            let (encode, decode) = voice
                .planned_bytes(ids, ids * frames_per_id)
                .expect("a plan");
            assert!(
                encode <= encode_cap && decode <= decode_cap,
                "{ids} ids at {frames_per_id} frames an id plan {encode} and {decode} bytes past {encode_cap} and \
                 {decode_cap}"
            );
            swept += 1;
        }
    }
    println!(
        "sampled {swept} plans (every id count at five frame counts), none past the declared bound"
    );
    // the two scratch buffers are grants of the card's ledger: it backs the weights and what they hold now, within the
    // voice's declared working set
    let (_, scratch_held) = voice.held_on_card_bytes();
    let backed = card.ledger().backed() - backed_before;
    eprintln!(
        "voice scratch={scratch_held} working_set={} ledger_backed={backed}",
        facts.working_set_bytes
    );
    assert!(
        scratch_held > 0
            && scratch_held <= facts.working_set_bytes + 2 * crate::driver::CLASS_GRANULE
    );
    assert!(backed >= weights_held + scratch_held);
    drop(voice);
    assert_eq!(
        card.ledger().backed(),
        backed_before,
        "given back with the voice"
    );
}

/// **A real voice speaks its architecture's golden samples**: the two sentences of
/// [`a_real_voice_speaks_what_the_reference_voice_speaks`] at zero noise and at the voice's own noise with seed 11, each
/// sample's bits digested (SHA-256 of the little-endian words, its first eight bytes), against the golden file of the
/// card's architecture (`evidence/TF-P02-104/piper-darkman-samples-<arch>.txt`, written from the tree before the NaN
/// guards of 2026-12-13 with `TENTA_WRITE_DIGESTS=1`). A change that keeps every finite input's bits keeps the file.
///
/// **Mutation.** A clamp moved, a tap or an operation reordered: a digest differs.
#[test]
#[ignore = "opens a NVIDIA card and reads a Piper voice (TENTA_PIPER_ONNX)"]
fn a_real_voice_speaks_its_architectures_golden_samples() {
    use sha2::Digest as _;
    let path = voice_path();
    let artifact =
        tenta_serving::piper_artifact::voice_artifact_from_path(&path).expect("the artifact");
    let config = tenta_tts::config::PiperConfig::parse(
        &std::fs::read_to_string(format!("{}.json", path.display())).expect("the config"),
    )
    .expect("the config parses");
    let card = Driver::load().expect("the driver").open(0).expect("card 0");
    let (major, minor) = card.info().compute_capability;
    let architecture = if (major, minor) == (12, 1) {
        "sm121a".to_owned()
    } else {
        format!("sm{major}{minor}")
    };
    let mut voice =
        NvidiaVoice::from_resident(&card, &artifact.metadata, &artifact.stream).expect("the voice");
    let facts = *voice.facts();
    let texts = [
        "Dzień dobry.",
        "Szedł szedł po szosie i zastanawiał się, co zrobić z tak pięknie zaczętego dnia, \
         kiedy słońce świeciło nad polami, a wiatr niósł zapach skoszonej trawy.",
    ];
    let mut lines = String::new();
    for (index, text) in texts.iter().enumerate() {
        let phonemes = tenta_tts::polish::PolishPhonemizer.phonemize(text);
        let ids: Vec<u32> = config
            .ids(&phonemes)
            .expect("ids")
            .into_iter()
            .map(|id| id as u32)
            .collect();
        let mut out =
            vec![0.0_f32; ids.len() * facts.max_frames_per_id as usize * facts.hop as usize];
        let cases = [
            ("zero", [0.0, config.length_scale, 0.0], 7),
            (
                "noise",
                [config.noise_scale, config.length_scale, config.noise_w],
                11,
            ),
        ];
        for (label, scales, seed) in cases {
            let written = voice
                .synthesize(&ids, scales, seed, &mut out)
                .expect("spoken");
            let mut hash = sha2::Sha256::new();
            for sample in &out[..written] {
                hash.update(sample.to_bits().to_le_bytes());
            }
            let digest: String = hash
                .finalize()
                .iter()
                .take(8)
                .map(|byte| format!("{byte:02x}"))
                .collect();
            lines.push_str(&format!(
                "sentence {index} {label} samples={written} {digest}\n"
            ));
        }
    }
    let file = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(format!(
        "../../../evidence/TF-P02-104/piper-darkman-samples-{architecture}.txt"
    ));
    if std::env::var_os("TENTA_WRITE_DIGESTS").is_some() {
        std::fs::write(&file, &lines).expect("the golden file is written");
        println!("wrote {}:\n{lines}", file.display());
        return;
    }
    let Ok(golden) = std::fs::read_to_string(&file) else {
        println!(
            "no golden samples for {architecture} ({}): skipped; TENTA_WRITE_DIGESTS writes them",
            file.display()
        );
        return;
    };
    assert_eq!(
        lines,
        golden,
        "the voice's samples against {}",
        file.display()
    );
}

/// **Only the refusal of a figure past a kernel word is the caller's input** (`input_refusal`): it crosses as
/// `SpeechInputRefused`, recorded OTHER, with its sentence unchanged; every other voice error is `None`, its road's own.
///
/// **Mutation.** Answer `input_refusal` for every voice error, or for none: this fails.
#[test]
fn only_a_figure_past_a_kernel_word_is_the_callers_input() {
    let past = narrow(u32::MAX as usize + 1).expect_err("past a kernel word");
    assert_eq!(
        input_refusal(&past),
        Some(crate::plugin::error::NvidiaRefusal::SpeechInputRefused(
            "piper voice: 4294967296 does not fit a kernel word".to_owned()
        ))
    );
    assert_eq!(narrow(7).expect("a word"), 7);
    assert_eq!(input_refusal(&invalid("a launch over nothing")), None);
}

/// **A scratch the card has no room for is the card's room, not its loss** (ADR-0069 step 2a, a behaviour change: it
/// crossed as a driver failure, `DEVICE_LOST`, which fences the card): the driver's out-of-memory answer to the
/// scratch's allocation crosses `BUSY` with a memory record, and any other driver failure crosses as it did.
#[test]
fn a_scratch_the_card_cannot_give_is_busy_for_memory_and_never_a_lost_device() {
    use crate::plugin::error::NvidiaRefusal;
    use tenta_device::plugin::status::Status;
    let driver_error = |code: i32| crate::driver::DriverError {
        call: "cuMemAlloc",
        code,
        name: String::new(),
        log: String::new(),
    };
    let short = super::scratch_refused(
        1 << 30,
        5 << 28,
        &driver_error(crate::driver::ffi::CUDA_ERROR_OUT_OF_MEMORY),
    );
    let refusal = super::room_refusal(&short).expect("a room refusal");
    assert!(matches!(
        refusal,
        NvidiaRefusal::ScratchShort { bytes, asked } if bytes == 1 << 30 && asked == 5 << 28
    ));
    assert_eq!(
        refusal.to_string(),
        "scratch_short: a run's scratch could not be allocated on the card bytes=1073741824 asked=1342177280"
    );
    assert_eq!(refusal.status(), Status::BUSY);
    assert!(super::input_refusal(&short).is_none());
    // any other driver failure is not the card's room
    let lost = super::scratch_refused(1 << 30, 5 << 28, &driver_error(999));
    assert!(super::room_refusal(&lost).is_none());
    // and the caller's input is not either
    assert!(super::room_refusal(&super::narrow(usize::MAX).expect_err("past a word")).is_none());
}

/// **On the card: a scratch past the card's memory is refused for room, takes nothing, and the card goes on**, from an
/// empty scratch and from a live one. The scratch asks more than the card has (five times its memory in bytes: four
/// a float, and a quarter more the growth adds), the driver answers out of memory, the error is the room refusal, the
/// ledger holds nothing for it, and the same scratch then gives a buffer the card can hold, charged to the ledger. **A
/// growth that fails leaves the scratch with no buffer**: the live one was given back before the larger was asked.
#[test]
#[ignore = "opens a NVIDIA card (hardware)"]
fn a_refused_scratch_takes_nothing_and_the_card_goes_on() {
    let card = Driver::load().expect("the driver").open(0).expect("a card");
    let backed_before = card.ledger().backed();
    let mut scratch = super::Scratch {
        account: card
            .ledger()
            .open(
                tenta_cache::device_ledger::OwnerKey::UNNAMED,
                tenta_cache::device_ledger::AccountClass::Fixed,
                crate::driver::CLASS_GRANULE,
            )
            .ok(),
        ..super::Scratch::default()
    };
    assert!(scratch.account.is_some());
    let past = usize::try_from(card.info().total_memory).expect("a size");
    let floats = 1 << 20;
    // from an empty scratch, then from a live one
    for live in [false, true] {
        if live {
            assert!(scratch.ensure(&card, floats).expect("a buffer").len() >= floats * 4);
            assert!(card.ledger().backed() - backed_before >= (floats * 4) as u64);
        }
        let error = scratch
            .ensure(&card, past)
            .map(|_| ())
            .expect_err("no card holds it");
        assert!(
            matches!(
                super::room_refusal(&error),
                Some(crate::plugin::error::NvidiaRefusal::ScratchShort { bytes, asked })
                    if bytes > card.info().total_memory && asked >= bytes
            ),
            "the refusal is the card's room, with the bytes asked: {error:?}"
        );
        assert!(
            scratch.buffer.is_none() && scratch.charged == 0,
            "live={live}: no buffer is left"
        );
        assert_eq!(
            card.ledger().backed(),
            backed_before,
            "live={live}: nothing is charged"
        );
    }
    // **a run past the bound the working set declares is the request's, not the card's room**: refused by name before
    // anything is asked, with a sentence that is not memory's, and nothing charged
    scratch.cap = floats * 4;
    let error = scratch
        .ensure(&card, 2 * floats)
        .map(|_| ())
        .expect_err("past the declared bound");
    assert!(super::room_refusal(&error).is_none(), "{error:?}");
    assert!(
        matches!(
            super::input_refusal(&error),
            Some(crate::plugin::error::NvidiaRefusal::SpeechInputRefused(sentence))
                if sentence.ends_with(super::PAST_THE_WORKING_SET)
        ),
        "{error:?}"
    );
    assert_eq!(card.ledger().backed(), backed_before, "nothing is charged");
    scratch.cap = usize::MAX;
    // the card is as it was: the same scratch gives a buffer, and the ledger holds it
    assert!(scratch.ensure(&card, floats).expect("a buffer").len() >= floats * 4);
    assert!(card.ledger().backed() - backed_before >= (floats * 4) as u64);
    drop(scratch);
    assert_eq!(
        card.ledger().backed(),
        backed_before,
        "given back with the scratch"
    );
}
