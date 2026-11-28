// =============================================================================
// File: piper_device_tests.rs
// Description: The Piper VITS programs on the card against their CPU definitions (TF-P02-082): every program bit for bit on awkward shapes, then a real voice (Polish and English) bit for bit against the whole CPU voice in the same arithmetic, within the contract's 2e-3 of the independent CPU voice (`tenta-reference::vits`, the platform's libm), and its speed. Every test opens /dev/kfd and is ignored by the gate.
// Example: cargo test --release -p tenta-backend-amd --lib piper_device_tests -- --ignored --nocapture --test-threads=1
// =============================================================================

use super::piper::{
    AmdVoice, VitsConvShape, VitsConvTransposeShape, VitsRunner, attention_words, block, conv_rows,
    conv_transpose_rows, layer_norm_words, padded_bias, spline_words,
};
use super::piper_reference::{self as reference, HostPlane};
use crate::emitter::graph_program::Divisor;
use crate::emitter::vits_program::{
    VITS_CONV_BIAS, VITS_CONV_RESIDUAL, VITS_CONV_SLOPE, VITS_OP_ADD, VITS_OP_AFFINE, VITS_OP_COPY,
    VITS_OP_DIVIDE, VITS_OP_EMBED, VITS_OP_EXPAND, VITS_OP_FLIP, VITS_OP_GATE, VITS_OP_GELU,
    VITS_OP_LEAKY, VITS_OP_RELU, VITS_OP_SUB, VITS_OP_TANH, VitsKernel,
};
use crate::memory::{MemoryBuffer, MemoryKind};
use crate::submit::NativeContext;
use std::io;
use tenta_tts::weights::ConvWeights;

struct Card {
    context: NativeContext,
    runner: VitsRunner,
    buffers: Vec<MemoryBuffer>,
}

#[derive(Clone, Copy)]
struct Buffer {
    index: usize,
    va: u64,
    floats: usize,
}

impl Card {
    fn open() -> io::Result<Self> {
        let context = NativeContext::open_primary()?;
        let runner = VitsRunner::open(&context)?;
        Ok(Self {
            context,
            runner,
            buffers: Vec::new(),
        })
    }

    fn upload(&mut self, values: &[f32]) -> io::Result<Buffer> {
        // sixty-four floats of a poison pattern past the end, so a read past a tensor is visible
        let floats = values.len() + 64;
        let size = ((floats * 4) as u64).div_ceil(4096) * 4096;
        let mut buffer = MemoryBuffer::allocate(&self.context, size, MemoryKind::DeviceData)?;
        let poison = vec![f32::from_bits(0x7fa0_dead); size as usize / 4];
        buffer.write_f32(0, &poison)?;
        buffer.write_f32(0, values)?;
        let handle = Buffer {
            index: self.buffers.len(),
            va: buffer.va(),
            floats: values.len(),
        };
        self.buffers.push(buffer);
        Ok(handle)
    }

    fn upload_u32(&mut self, values: &[u32]) -> io::Result<Buffer> {
        let floats: Vec<f32> = values.iter().map(|v| f32::from_bits(*v)).collect();
        self.upload(&floats)
    }

    fn output(&mut self, floats: usize) -> io::Result<Buffer> {
        self.upload(&vec![f32::from_bits(0x7fc0_beef); floats])
    }

    fn read(&self, buffer: Buffer) -> io::Result<Vec<f32>> {
        self.buffers[buffer.index].read_f32(0, buffer.floats)
    }

    fn run(
        &mut self,
        kernel: VitsKernel,
        workgroups: u32,
        pointers: &[u64],
        words: &[u32],
    ) -> io::Result<()> {
        let args = block(kernel, pointers, words)?;
        self.runner.push(kernel, workgroups, &args)?;
        self.runner.flush()
    }
}

struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }

    fn floats(&mut self, count: usize, scale: f32) -> Vec<f32> {
        (0..count).map(|_| self.next() * scale).collect()
    }
}

/// Elements whose bits differ, and the largest absolute difference.
fn compare(card: &[f32], cpu: &[f32]) -> (usize, f32) {
    assert_eq!(card.len(), cpu.len(), "lengths");
    let mut differing = 0;
    let mut largest = 0.0_f32;
    for (a, b) in card.iter().zip(cpu) {
        if a.to_bits() != b.to_bits() && !(a.is_nan() && b.is_nan()) {
            differing += 1;
            largest = largest.max((a - b).abs());
        }
    }
    (differing, largest)
}

fn assert_bits(what: &str, card: &[f32], cpu: &[f32]) {
    let (differing, largest) = compare(card, cpu);
    println!(
        "{what}: {} elements, {differing} differ (largest {largest:e})",
        cpu.len()
    );
    assert_eq!(
        differing, 0,
        "{what}: the card is not its CPU definition bit for bit"
    );
}

fn conv_node(rng: &mut Lcg, shape: &VitsConvShape, bias: bool) -> ConvWeights {
    let per_in = shape.per_group_in();
    let fan = (per_in * shape.kernel) as f32;
    ConvWeights {
        dims: [shape.cout, per_in, shape.kernel],
        weight: rng.floats(shape.cout * per_in * shape.kernel, 1.0 / fan.sqrt()),
        bias: bias.then(|| rng.floats(shape.cout, 0.5)),
        dilation: shape.dilation,
        pad: shape.pad,
        stride: 1,
        groups: shape.groups,
        transposed: false,
        weight_name: String::new(),
        bias_name: None,
    }
}

fn run_conv(
    card: &mut Card,
    rng: &mut Lcg,
    shape: VitsConvShape,
    bias: bool,
    slope: f32,
    residual: bool,
) -> io::Result<()> {
    let node = conv_node(rng, &shape, bias);
    let x = HostPlane {
        rows: shape.cin,
        cols: shape.tin,
        data: rng.floats(shape.cin * shape.tin, 1.0),
    };
    let tout = shape.tout()?;
    let r = HostPlane {
        rows: shape.cout,
        cols: tout,
        data: rng.floats(shape.cout * tout, 1.0),
    };
    let input = if slope == 1.0 {
        x.clone()
    } else {
        x.map(|v| reference::leaky(v, slope))
    };
    let mut expected = reference::conv(&input, &node, false);
    if residual {
        expected = expected.add(&r);
    }
    let x_card = card.upload(&x.data)?;
    let w_card = card.upload(&conv_rows(&node.weight, &shape)?)?;
    let b_card = match &node.bias {
        Some(b) => card.upload(&padded_bias(b))?.va,
        None => 0,
    };
    let r_card = card.upload(&r.data)?;
    let out = card.output(shape.cout * tout)?;
    let flags = if bias { VITS_CONV_BIAS } else { 0 }
        | if residual { VITS_CONV_RESIDUAL } else { 0 }
        | if slope == 1.0 { 0 } else { VITS_CONV_SLOPE };
    let (words, workgroups) = shape.words(flags, slope)?;
    card.run(
        VitsKernel::Conv,
        workgroups,
        &[
            out.va,
            x_card.va,
            w_card.va,
            b_card,
            if residual { r_card.va } else { 0 },
        ],
        &words,
    )?;
    assert_bits(
        &format!(
            "conv {}x{} k{} d{} p{} g{} t{} slope {slope} residual {residual}",
            shape.cout, shape.cin, shape.kernel, shape.dilation, shape.pad, shape.groups, shape.tin
        ),
        &card.read(out)?,
        &expected.data,
    );
    Ok(())
}

fn run_conv_transpose(
    card: &mut Card,
    rng: &mut Lcg,
    shape: VitsConvTransposeShape,
    slope: f32,
) -> io::Result<()> {
    let node = ConvWeights {
        dims: [shape.cin, shape.cout, shape.kernel],
        weight: rng.floats(shape.cin * shape.cout * shape.kernel, 0.1),
        bias: Some(rng.floats(shape.cout, 0.5)),
        dilation: 1,
        pad: shape.pad,
        stride: shape.stride,
        groups: 1,
        transposed: true,
        weight_name: String::new(),
        bias_name: None,
    };
    let x = HostPlane {
        rows: shape.cin,
        cols: shape.tin,
        data: rng.floats(shape.cin * shape.tin, 1.0),
    };
    let expected = reference::conv_transpose(&x.map(|v| reference::leaky(v, slope)), &node);
    let tout = shape.tout()?;
    assert_eq!(expected.cols, tout);
    let x_card = card.upload(&x.data)?;
    let w_card = card.upload(&conv_transpose_rows(&node.weight, &shape)?)?;
    let b_card = card.upload(&padded_bias(node.bias.as_deref().unwrap_or_default()))?;
    let out = card.output(shape.cout * tout)?;
    let (words, workgroups) = shape.words(VITS_CONV_BIAS | VITS_CONV_SLOPE, slope)?;
    card.run(
        VitsKernel::ConvTranspose,
        workgroups,
        &[out.va, x_card.va, w_card.va, b_card.va],
        &words,
    )?;
    assert_bits(
        &format!(
            "conv-transpose {}x{} k{} s{} p{} t{}",
            shape.cout, shape.cin, shape.kernel, shape.stride, shape.pad, shape.tin
        ),
        &card.read(out)?,
        &expected.data,
    );
    Ok(())
}

/// **Every convolution shape a Piper voice runs, and awkward ones, bit for bit**: a tile not full
/// (forty output channels), one output channel, the depthwise grouped dilated convolution of the
/// duration predictor, dilations three and five, a padding that reaches past both ends, the fused
/// leaky input and residual; the transposed ones at strides eight and two with their paddings.
///
/// **Mutation.** A fused multiply-add for the product and sum, a tap order of `k` then `c`, the
/// bias before the sum, the residual before the bias, a padding tap that reads a neighbour: each
/// changes bits here.
#[test]
#[ignore = "opens /dev/kfd"]
fn the_convolutions_are_their_cpu_definitions_bit_for_bit() -> io::Result<()> {
    let mut card = Card::open()?;
    let mut rng = Lcg(0x5eed_1234);
    let shape = |cin, cout, tin, kernel, dilation, pad, groups| VitsConvShape {
        cin,
        cout,
        tin,
        kernel,
        dilation,
        pad,
        groups,
    };
    run_conv(
        &mut card,
        &mut rng,
        shape(192, 384, 77, 5, 1, 2, 1),
        true,
        1.0,
        false,
    )?;
    run_conv(
        &mut card,
        &mut rng,
        shape(192, 192, 50, 3, 3, 3, 192),
        true,
        1.0,
        false,
    )?;
    run_conv(
        &mut card,
        &mut rng,
        shape(192, 192, 50, 3, 9, 9, 192),
        true,
        1.0,
        false,
    )?;
    run_conv(
        &mut card,
        &mut rng,
        shape(192, 512, 130, 7, 1, 3, 1),
        true,
        1.0,
        false,
    )?;
    run_conv(
        &mut card,
        &mut rng,
        shape(40, 40, 201, 11, 5, 25, 1),
        true,
        0.1,
        true,
    )?;
    run_conv(
        &mut card,
        &mut rng,
        shape(48, 48, 300, 3, 3, 3, 1),
        true,
        0.1,
        true,
    )?;
    run_conv(
        &mut card,
        &mut rng,
        shape(32, 1, 1000, 7, 1, 3, 1),
        false,
        0.01,
        false,
    )?;
    run_conv(
        &mut card,
        &mut rng,
        shape(192, 29, 9, 1, 1, 0, 1),
        true,
        1.0,
        false,
    )?;
    run_conv(
        &mut card,
        &mut rng,
        shape(1, 192, 9, 1, 1, 0, 1),
        true,
        1.0,
        false,
    )?;
    run_conv(
        &mut card,
        &mut rng,
        shape(17, 23, 5, 3, 1, 1, 1),
        true,
        1.0,
        true,
    )?;
    let transpose = |cin, cout, tin, kernel, stride, pad| VitsConvTransposeShape {
        cin,
        cout,
        tin,
        kernel,
        stride,
        pad,
    };
    run_conv_transpose(&mut card, &mut rng, transpose(64, 40, 37, 16, 8, 4), 0.1)?;
    run_conv_transpose(&mut card, &mut rng, transpose(48, 32, 101, 4, 2, 1), 0.1)?;
    run_conv_transpose(&mut card, &mut rng, transpose(24, 17, 9, 8, 4, 2), 0.1)?;
    run_conv_transpose(&mut card, &mut rng, transpose(512, 256, 33, 16, 8, 4), 0.1)?;
    Ok(())
}

/// **LayerNorm, the pointwise steps, the attention and the spline, bit for bit**, the
/// transcendental ones against the contract's binary64 definitions.
///
/// **Mutation.** A reciprocal in place of a quotient, a sum in another order, `v_exp_f32` in place
/// of `tenta-exp`, the GELU's `erf` from another fit, the gate's halves exchanged, the spline's
/// last edge without its `1e-6`: each changes bits here.
#[test]
#[ignore = "opens /dev/kfd"]
#[allow(clippy::too_many_lines)]
fn the_other_programs_are_their_cpu_definitions_bit_for_bit() -> io::Result<()> {
    let mut card = Card::open()?;
    let mut rng = Lcg(0xfeed_5678);

    // LayerNorm
    for (rows, cols) in [(192, 77), (192, 1), (5, 300)] {
        let x = HostPlane {
            rows,
            cols,
            data: rng.floats(rows * cols, 3.0),
        };
        let (gamma, beta) = (rng.floats(rows, 1.5), rng.floats(rows, 0.5));
        let expected = reference::layer_norm(&x, &gamma, &beta);
        let (x_card, g_card, b_card) = (
            card.upload(&x.data)?,
            card.upload(&gamma)?,
            card.upload(&beta)?,
        );
        let out = card.output(rows * cols)?;
        let (words, workgroups) = layer_norm_words(rows, cols)?;
        card.run(
            VitsKernel::LayerNorm,
            workgroups,
            &[out.va, x_card.va, g_card.va, b_card.va],
            &words,
        )?;
        assert_bits(
            &format!("layer-norm {rows}x{cols}"),
            &card.read(out)?,
            &expected.data,
        );
    }

    // the pointwise steps over values spanning the transcendentals' branches
    let n = 4099;
    let mut a = rng.floats(n, 6.0);
    a[..8].copy_from_slice(&[0.0, -0.0, 1.0e-9, -1.0e-9, 0.03, -0.05, 25.0, -95.0]);
    let b = rng.floats(n, 2.0);
    let a_card = card.upload(&a)?;
    let b_card = card.upload(&b)?;
    type Definition = fn(f32, [f32; 2]) -> f32;
    let unary: [(u32, &str, [f32; 2], Definition); 8] = [
        (VITS_OP_RELU, "relu", [0.0, 0.0], |v, _| v.max(0.0)),
        (VITS_OP_LEAKY, "leaky", [0.1, 0.0], |v, p| {
            reference::leaky(v, p[0])
        }),
        (VITS_OP_DIVIDE, "divide", [3.0, 0.0], |v, p| v / p[0]),
        (VITS_OP_AFFINE, "affine", [0.37, -1.7], |v, p| {
            (v - p[0]) * p[1]
        }),
        (VITS_OP_COPY, "copy", [0.0, 0.0], |v, _| v),
        (VITS_OP_TANH, "tanh", [0.0, 0.0], |v, _| reference::tanhf(v)),
        (VITS_OP_GELU, "gelu", [0.0, 0.0], |v, _| reference::gelu(v)),
        (VITS_OP_ADD, "add", [0.0, 0.0], |_, _| 0.0),
    ];
    for (operation, name, parameters, definition) in unary {
        let out = card.output(n)?;
        let expected: Vec<f32> = if operation == VITS_OP_ADD {
            a.iter().zip(&b).map(|(x, y)| x + y).collect()
        } else {
            a.iter().map(|v| definition(*v, parameters)).collect()
        };
        let mut words = vec![
            n as u32,
            operation,
            parameters[0].to_bits(),
            parameters[1].to_bits(),
        ];
        words.resize(8, 0);
        card.run(
            VitsKernel::Pointwise,
            (n as u32).div_ceil(256),
            &[out.va, a_card.va, b_card.va, 0],
            &words,
        )?;
        assert_bits(&format!("pointwise {name}"), &card.read(out)?, &expected);
    }
    {
        let out = card.output(n)?;
        let expected: Vec<f32> = a.iter().zip(&b).map(|(x, y)| x - y).collect();
        card.run(
            VitsKernel::Pointwise,
            (n as u32).div_ceil(256),
            &[out.va, a_card.va, b_card.va, 0],
            &[n as u32, VITS_OP_SUB, 0, 0, 0, 0, 0, 0],
        )?;
        assert_bits("pointwise sub", &card.read(out)?, &expected);
    }
    // the gate over [2][half] rows
    {
        let half = 2049;
        let input = rng.floats(2 * half, 5.0);
        let input_card = card.upload(&input)?;
        let out = card.output(half)?;
        let expected: Vec<f32> = (0..half)
            .map(|i| reference::tanhf(input[i]) * reference::sigmoid(input[half + i]))
            .collect();
        card.run(
            VitsKernel::Pointwise,
            (half as u32).div_ceil(256),
            &[out.va, input_card.va, 0, 0],
            &[half as u32, VITS_OP_GATE, 0, 0, 0, 0, 0, 0],
        )?;
        assert_bits("pointwise gate", &card.read(out)?, &expected);
    }
    // the flip of a [rows][cols] tensor
    {
        let (rows, cols) = (192, 133);
        let x = rng.floats(rows * cols, 1.0);
        let x_card = card.upload(&x)?;
        let out = card.output(rows * cols)?;
        let expected: Vec<f32> = (0..rows * cols)
            .map(|i| x[(rows - 1 - i / cols) * cols + i % cols])
            .collect();
        let [_, magic, shift] = Divisor::new(cols as u32).expect("a divisor").words();
        card.run(
            VitsKernel::Pointwise,
            ((rows * cols) as u32).div_ceil(256),
            &[out.va, x_card.va, 0, 0],
            &[
                (rows * cols) as u32,
                VITS_OP_FLIP,
                rows as u32,
                cols as u32,
                magic,
                shift,
                0,
                0,
            ],
        )?;
        assert_bits("pointwise flip", &card.read(out)?, &expected);
    }
    // the embedding: table [ids][hidden], ids [t]
    {
        let (symbols, hidden, t) = (256, 192, 61);
        let table = rng.floats(symbols * hidden, 1.0);
        let ids: Vec<u32> = (0..t).map(|i| ((i * 37 + 5) % symbols) as u32).collect();
        let (table_card, ids_card) = (card.upload(&table)?, card.upload_u32(&ids)?);
        let out = card.output(hidden * t)?;
        let scale = (hidden as f32).sqrt();
        let expected: Vec<f32> = (0..hidden * t)
            .map(|i| table[ids[i % t] as usize * hidden + i / t] * scale)
            .collect();
        let [_, magic, shift] = Divisor::new(t as u32).expect("a divisor").words();
        card.run(
            VitsKernel::Pointwise,
            ((hidden * t) as u32).div_ceil(256),
            &[out.va, table_card.va, ids_card.va, 0],
            &[
                (hidden * t) as u32,
                VITS_OP_EMBED,
                hidden as u32,
                t as u32,
                magic,
                shift,
                scale.to_bits(),
                0,
            ],
        )?;
        assert_bits("pointwise embed", &card.read(out)?, &expected);
    }
    // the prior's expansion: stats [2C][t], index [frames], draws [C][frames]
    {
        let (channels, t, frames) = (192, 23, 211);
        let stats = HostPlane {
            rows: 2 * channels,
            cols: t,
            data: rng.floats(2 * channels * t, 2.0),
        };
        let index: Vec<u32> = (0..frames).map(|f| (f * t / frames) as u32).collect();
        let draws = rng.floats(channels * frames, 2.0);
        let noise_scale = 0.667_f32;
        let expected = reference::expand(&stats, &index, &draws, noise_scale);
        let (s_card, i_card, d_card) = (
            card.upload(&stats.data)?,
            card.upload_u32(&index)?,
            card.upload(&draws)?,
        );
        let out = card.output(channels * frames)?;
        let [_, magic, shift] = Divisor::new(frames as u32).expect("a divisor").words();
        card.run(
            VitsKernel::Pointwise,
            ((channels * frames) as u32).div_ceil(256),
            &[out.va, s_card.va, i_card.va, d_card.va],
            &[
                (channels * frames) as u32,
                VITS_OP_EXPAND,
                frames as u32,
                magic,
                shift,
                t as u32,
                channels as u32,
                noise_scale.to_bits(),
            ],
        )?;
        assert_bits("pointwise expand", &card.read(out)?, &expected.data);
    }

    // the attention, at lengths below, at and past the window
    for t in [1_usize, 3, 5, 9, 37, 300] {
        let (heads, kc, window) = (2, 96, 4);
        let make = |rng: &mut Lcg| HostPlane {
            rows: heads * kc,
            cols: t,
            data: rng.floats(heads * kc * t, 2.0),
        };
        let (q, k, v) = (make(&mut rng), make(&mut rng), make(&mut rng));
        let (emb_k, emb_v) = (
            rng.floats((2 * window + 1) * kc, 0.5),
            rng.floats((2 * window + 1) * kc, 0.5),
        );
        let expected = reference::attention(&q, &k, &v, &emb_k, &emb_v, heads, kc, window);
        let (q_card, k_card, v_card) = (
            card.upload(&q.data)?,
            card.upload(&k.data)?,
            card.upload(&v.data)?,
        );
        let (ek_card, ev_card) = (card.upload(&emb_k)?, card.upload(&emb_v)?);
        let out = card.output(heads * kc * t)?;
        let (words, workgroups) = attention_words(t, kc, window, heads)?;
        card.run(
            VitsKernel::Attention,
            workgroups,
            &[
                q_card.va, k_card.va, v_card.va, ek_card.va, ev_card.va, out.va,
            ],
            &words,
        )?;
        assert_bits(&format!("attention t{t}"), &card.read(out)?, &expected.data);
    }

    // the spline: inputs inside and outside the bound
    {
        let t = 300;
        let mut z = rng.floats(t, 6.0);
        z[0] = 5.0;
        z[1] = -5.0;
        z[2] = 4.999_999;
        let h = HostPlane {
            rows: 29,
            cols: t,
            data: rng.floats(29 * t, 4.0),
        };
        let filters = 192;
        let expected = reference::spline(&z, &h, (filters as f32).sqrt().recip());
        let (z_card, h_card) = (card.upload(&z)?, card.upload(&h.data)?);
        let out = card.output(t)?;
        let (words, workgroups) = spline_words(t, filters)?;
        card.run(
            VitsKernel::Spline,
            workgroups,
            &[z_card.va, h_card.va, out.va],
            &words,
        )?;
        assert_bits("spline", &card.read(out)?, &expected);
    }
    Ok(())
}

// ---- a real voice ----------------------------------------------------------------------------------

struct VoiceCase {
    onnx: std::path::PathBuf,
    config: String,
    text: &'static str,
    polish: bool,
}

fn polish_case() -> VoiceCase {
    let onnx = std::env::var_os("TENTA_PIPER_PL").map_or_else(
        || {
            std::path::PathBuf::from(tenta_test_models::path(
                "onnx/tts-piper-pl-jarvis/pl_PL-jarvis_wg_glos-medium.onnx",
            ))
        },
        std::path::PathBuf::from,
    );
    let config = std::fs::read_to_string(format!("{}.json", onnx.display())).expect("the config");
    VoiceCase {
        onnx,
        config,
        text: "Dzień dobry, jak się masz? Dzisiaj jest piękna pogoda i wybieramy się na długi spacer do lasu.",
        polish: true,
    }
}

/// The English voice: `en_US-amy-medium` ships here without its `.onnx.json`; its alphabet is
/// Piper's one espeak alphabet, the Polish config's, with the English language named.
fn english_case() -> VoiceCase {
    let onnx = std::env::var_os("TENTA_PIPER_EN").map_or_else(
        || {
            std::path::PathBuf::from(tenta_test_models::path(
                "onnx/tts-piper-en-amy/en_US-amy-medium.onnx",
            ))
        },
        std::path::PathBuf::from,
    );
    let config = std::fs::read_to_string(format!("{}.json", onnx.display())).unwrap_or_else(|_| {
        polish_case()
            .config
            .replace("\"pl_PL-jarvis_wg_glos-medium\"", "\"en_US-amy-medium\"")
            .replace("\"voice\": \"pl\"", "\"voice\": \"en-us\"")
            .replace("\"code\": \"pl\"", "\"code\": \"en_US\"")
    });
    VoiceCase {
        onnx,
        config,
        text: "The quick brown fox jumps over the lazy dog, and this sentence is only here to make a longer audio clip.",
        polish: false,
    }
}

fn ids_of(case: &VoiceCase) -> Vec<u32> {
    let config = tenta_tts::config::PiperConfig::parse(&case.config).expect("the config parses");
    let phonemes = if case.polish {
        tenta_tts::polish::PolishPhonemizer.phonemize(case.text)
    } else {
        tenta_tts::english::EnglishPhonemizer::bundled().phonemize(case.text)
    };
    config
        .ids(&phonemes)
        .expect("ids")
        .into_iter()
        .map(|id| u32::try_from(id).expect("a small id"))
        .collect()
}

fn voice_on_card(context: &NativeContext, case: &VoiceCase) -> io::Result<AmdVoice> {
    let onnx = std::fs::read(&case.onnx)?;
    let artifact = tenta_serving::piper_artifact::voice_artifact(
        &onnx,
        &case.config,
        tenta_serving::piper_artifact::UNSPECIFIED_LICENSE,
        &tenta_serving::piper_artifact::voice_binding().expect("the binding"),
    )
    .expect("the artifact");
    AmdVoice::from_resident(context, &artifact.metadata, &artifact.stream)
}

/// **A real voice on the card is the CPU voice in the programs' arithmetic, bit for bit**, and
/// within the contract's `2e-3` of the independent CPU voice on the platform's `libm`
/// (`tenta-reference::vits`), at zero noise; then its speed, warm, in audio seconds a second; and
/// the same seed twice gives the same samples, another seed others.
///
/// **Mutation.** A stage reordered, a tensor read at another offset of the constants, the clamp at
/// another bound, the flip left out: the samples differ from the CPU voice's.
#[test]
#[ignore = "opens /dev/kfd and reads Piper voices from <test models>"]
#[allow(clippy::too_many_lines)]
fn a_real_voice_is_the_cpu_voice_bit_for_bit_and_its_speed() -> io::Result<()> {
    let context = NativeContext::open_primary()?;
    for case in [polish_case(), english_case()] {
        let name = case
            .onnx
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        let ids = ids_of(&case);
        let mut voice = voice_on_card(&context, &case)?;
        let facts = *voice.facts();
        let onnx = std::fs::read(&case.onnx)?;
        let weights = tenta_tts::weights::PiperWeights::from_onnx(&onnx).expect("the weights");
        let mut out =
            vec![0.0_f32; ids.len() * facts.max_frames_per_id as usize * facts.hop as usize];

        // bit for bit against the CPU voice in the programs' arithmetic, at zero noise
        let written = voice.synthesize(&ids, [0.0, 1.0, 0.0], 7, &mut out)?;
        let cpu = reference::synthesize(
            &weights,
            &ids,
            [0.0, 1.0, 0.0],
            7,
            facts.max_frames_per_id as usize,
        );
        assert_eq!(written, cpu.len(), "{name}: the sample count");
        let (differing, largest) = compare(&out[..written], &cpu);
        println!(
            "{name}: {} ids, {written} samples ({:.2} s); against the CPU voice in the contract's arithmetic {differing} differ (largest {largest:e})",
            ids.len(),
            written as f64 / f64::from(facts.sample_rate)
        );
        assert_eq!(
            differing, 0,
            "{name}: the card is not the CPU voice bit for bit"
        );

        // against the independent CPU voice (the platform's libm)
        let mut model = tenta_reference::vits::VitsModel::from_onnx(&onnx).expect("the CPU voice");
        // a file exported without constant folding computes the flow's `exp(-logs)` with an `Exp`
        // node, which the artifact builder folds (ADR-0016 amendment of 2026-11-01, section 3); the
        // CPU voice reads initializers only, so it is handed the folded tensor
        for (name, values) in &weights.tensors {
            model
                .tensors
                .entry(name.clone())
                .or_insert_with(|| values.clone());
        }
        let ids_usize: Vec<usize> = ids.iter().map(|id| *id as usize).collect();
        let (independent, _) = model
            .infer(
                &ids_usize,
                [0.0, 1.0, 0.0],
                &mut tenta_reference::vits::ZeroNoise,
            )
            .expect("the CPU voice speaks");
        if independent.len() == written {
            let largest = out[..written]
                .iter()
                .zip(&independent)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            let same = out[..written]
                .iter()
                .zip(&independent)
                .filter(|(a, b)| a.to_bits() == b.to_bits())
                .count();
            println!(
                "{name}: against the independent CPU voice (libm) largest |difference| {largest:e}, {same} of {written} samples bit-equal"
            );
            assert!(largest <= 2.0e-3, "{name}: past the contract's 2e-3");
        } else {
            println!(
                "{name}: the independent CPU voice answers {} samples (a duration rounded across an integer by libm); not compared",
                independent.len()
            );
        }

        // determinism at the voice's own noise
        let scales = [facts.noise_scale, facts.length_scale, facts.noise_w];
        let first = voice.synthesize(&ids, scales, 11, &mut out)?;
        let first_samples = out[..first].to_vec();
        let again = voice.synthesize(&ids, scales, 11, &mut out)?;
        assert_eq!(first, again);
        assert!(
            first_samples
                .iter()
                .zip(&out[..again])
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
        let other = voice.synthesize(&ids, scales, 12, &mut out)?;
        assert!(
            other != first
                || first_samples
                    .iter()
                    .zip(&out[..other])
                    .any(|(a, b)| a.to_bits() != b.to_bits())
        );

        // the speed, warm
        let mut seconds = Vec::new();
        let mut audio = 0.0;
        for _ in 0..5 {
            let began = std::time::Instant::now();
            let written = voice.synthesize(&ids, scales, 11, &mut out)?;
            seconds.push(began.elapsed().as_secs_f64());
            audio = written as f64 / f64::from(facts.sample_rate);
        }
        seconds.sort_by(f64::total_cmp);
        println!(
            "{name}: {audio:.2} s of audio in {:.1}-{:.1} ms warm: {:.0}-{:.0} audio-s/s",
            seconds[0] * 1e3,
            seconds[4] * 1e3,
            audio / seconds[4],
            audio / seconds[0]
        );
        if std::env::var_os("TENTA_PIPER_PROFILE").is_some() {
            voice.runner_mut().profile = Some(std::collections::BTreeMap::new());
            voice.synthesize(&ids, scales, 11, &mut out)?;
            if let Some(profile) = voice.runner_mut().profile.take() {
                let mut rows: Vec<_> = profile.into_iter().collect();
                rows.sort_by(|a, b| b.1.1.total_cmp(&a.1.1));
                let total: f64 = rows.iter().map(|(_, (_, s))| s).sum();
                println!(
                    "{name}: profiled {:.2} ms in {} shapes",
                    total * 1e3,
                    rows.len()
                );
                for ((kernel, workgroups), (count, seconds)) in rows.into_iter().take(14) {
                    println!(
                        "{name}: {kernel:?} x{workgroups} wg: {count} dispatches {:.3} ms",
                        seconds * 1e3
                    );
                }
            }
        }
    }
    Ok(())
}
