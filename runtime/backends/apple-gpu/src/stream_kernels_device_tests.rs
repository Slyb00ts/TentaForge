// =============================================================================
// File: stream_kernels_device_tests.rs
// Description: The Metal Stream program's kernels on the device (TF-P02-140 phase 3, slice 3): the gated residual, the
//              routed block, the Gated DeltaNet's sigmoid gate and its value-head order, each against the CPU oracle
//              (`tenta_reference::qwen4_exp`) at a small fixture shape, and each row's bits alone equal to its bits in a
//              batch.
// Example: cargo test --release -p tenta-backend-apple-gpu --features apple-gpu stream_kernels -- --ignored --test-threads=1
// =============================================================================
//! Every card test is `#[ignore]`d (one GPU process a card at a time). The oracle sums in its own order and uses the
//! correctly rounded `exp`, so a kernel is held to it within a bound taken against the operands' magnitudes; where a
//! kernel writes the shared host definition's operations (the slot order, the combine, the write), it is held bit for
//! bit.

use tenta_reference::qwen4_exp::{
    Qwen4ExpConfig, delta_gated_output, gated_residual_read, gated_residual_write, routed_block,
};
use tenta_reference::safetensors::Json;
use tenta_schedule::routed::{combine, routed_order};

use super::{ExpertRoad, StreamKernels};
use crate::device::{MetalBuffer, MetalDevice};
use crate::device_tests::{Opened, open};
use crate::kernels::ExpertOperands;
use crate::shape::{BlockFormat, DeltaShape, GateShape, RmsNormShape, ValueHeadOrder};
use crate::stream_shape::{EXPERT_TOKENS, ExpertStack, RoutedShape, StreamReadShape};
use tenta_execution_artifact::{AffineResident, AffineScaleEncoding, INTERLEAVE_ROWS};
use tenta_schedule::plane::{Kind, Plane};

/// The fixture: a stream of four branches of 256, a low rank of 32, eight experts of 256 (two a row) and a shared
/// expert of 256, a Gated DeltaNet of two key and four value heads of 32 under the sigmoid gate.
const FIXTURE: &str = r#"{
  "model_type": "qwen4_exp_text", "vocab_size": 64, "hidden_size": 256, "num_hidden_layers": 4,
  "full_attention_interval": 4, "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 256,
  "hidden_act": "silu", "output_gate_type": "sigmoid",
  "rope_parameters": {"mrope_interleaved": true, "mrope_section": [11, 11, 10],
                      "partial_rotary_factor": 0.25, "rope_theta": 10000000, "rope_type": "default"},
  "linear_num_key_heads": 2, "linear_num_value_heads": 4, "linear_key_head_dim": 32,
  "linear_value_head_dim": 32, "linear_conv_kernel_dim": 4,
  "num_experts": 8, "num_experts_per_tok": 2, "moe_intermediate_size": 256,
  "shared_expert_intermediate_size": 256, "hc_count": 4, "hc_lowrank": 32,
  "indexer_n_heads": 2, "indexer_kv_heads": 1, "indexer_head_dim": 64, "indexer_budget": 16,
  "indexer_compress_ratio": 4, "ple_layer_ids": [2], "ple_embed_dim": 256,
  "ple_conv_kernel_size": 4, "ngram_size": 3, "heads_per_ngram": 2,
  "ngram_vocab_size_base": 1000, "make_ngram_vocab_size_divisible_by": 8,
  "split_ngram_parts": 1, "eos_token_id": 1, "rms_norm_eps": 1e-06, "mtp_num_hidden_layers": 0
}"#;

/// Rows of a batch.
const FIXTURE_ROWS: usize = 5;

pub(super) fn fixture() -> Qwen4ExpConfig {
    Qwen4ExpConfig::from_json(&Json::parse(FIXTURE).expect("the fixture parses"))
        .expect("the oracle admits the fixture")
}

/// xorshift64*: deterministic values with no dependency.
pub(super) struct Numbers(pub(super) u64);

impl Numbers {
    pub(super) fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    /// A value in `(-scale, scale)`.
    pub(super) fn value(&mut self, scale: f32) -> f32 {
        ((self.next() >> 40) as f32 / (1_u64 << 24) as f32 * 2.0 - 1.0) * scale
    }

    pub(super) fn values(&mut self, count: usize, scale: f32) -> Vec<f32> {
        (0..count).map(|_| self.value(scale)).collect()
    }
}

pub(super) fn bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

/// Each finite value rounded to bf16, to nearest even (the device's `bfloat` of it).
pub(super) fn bf16_copy(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| {
            assert!(value.is_finite(), "a host copy rounds finite values only");
            let bits = value.to_bits();
            (((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) as u16).to_le_bytes()
        })
        .collect()
}

pub(super) fn floats(buffer: &MetalBuffer, count: usize) -> Vec<f32> {
    buffer.as_bytes()[..count * 4]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|word| f32::from_le_bytes(*word))
        .collect()
}

/// `count` half values of `buffer`, widened.
/// `count` bf16 values of `buffer` as `f32` (exact: a bf16 is the top half of an `f32`).
pub(super) fn bf16s(buffer: &MetalBuffer, count: usize) -> Vec<f32> {
    buffer.as_bytes()[..count * 2]
        .as_chunks::<2>()
        .0
        .iter()
        .map(|pair| f32::from_bits(u32::from(u16::from_le_bytes(*pair)) << 16))
        .collect()
}

pub(super) fn words(buffer: &MetalBuffer, count: usize) -> Vec<u32> {
    buffer.as_bytes()[..count * 4]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|word| u32::from_le_bytes(*word))
        .collect()
}

pub(super) fn upload(device: &MetalDevice, data: &[u8]) -> MetalBuffer {
    let mut buffer = device.allocate(data.len().max(4)).expect("a buffer");
    buffer.write(data).expect("written");
    buffer
}

pub(super) fn zeroed(device: &MetalDevice, bytes: usize) -> MetalBuffer {
    upload(device, &vec![0_u8; bytes.max(4)])
}

pub(super) fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|value| value.to_bits()).collect()
}

/// `|got - want| <= bound · (1 + max |want|)` element by element.
pub(super) fn near(what: &str, got: &[f32], want: &[f32], bound: f32) {
    assert_eq!(got.len(), want.len(), "{what}: lengths");
    let scale = 1.0
        + want
            .iter()
            .fold(0.0_f32, |held, value| held.max(value.abs()));
    for (index, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(
            (g - w).abs() <= bound * scale,
            "{what}[{index}]: {g} against the oracle's {w} (bound {} of a scale {scale})",
            bound * scale
        );
    }
}

/// `rows × columns` row-major times `input` (`columns` a row), each sum ascending from +0: the host's products between
/// the kernels (the engine runs the kernel set's there).
pub(super) fn product(matrix: &[f32], columns: usize, input: &[f32]) -> Vec<f32> {
    input
        .chunks(columns)
        .flat_map(|x| {
            matrix
                .chunks(columns)
                .map(|row| row.iter().zip(x).fold(0.0_f32, |sum, (w, v)| sum + w * v))
                .collect::<Vec<_>>()
        })
        .collect()
}

pub(super) fn compile(opened: &Opened) -> StreamKernels {
    StreamKernels::compile(&opened.device, opened.kernels.hand_layout())
        .expect("the Stream program's source compiles")
}

#[test]
fn the_fixture_is_the_oracles() {
    let config = fixture();
    assert_eq!(config.stream_width(), 1024);
    assert!(config.sigmoid_output_gate);
    assert_eq!((config.experts, config.top_k), (8, 2));
}

// ---- the gated residual ----

/// What the device answers for a read of `rows` rows: the normed stream, the low-rank activations, the write scalars and
/// the block input.
struct ReadAnswer {
    normed: Vec<f32>,
    low: Vec<f32>,
    scalars: Vec<f32>,
    mixed: Vec<f32>,
}

/// One read through the kernels, the products between them on the host; the `[down | inject]` rows padded to `pad`.
#[allow(clippy::too_many_arguments)]
fn read_on_device(
    opened: &Opened,
    stream_kernels: &StreamKernels,
    config: &Qwen4ExpConfig,
    gain: &[f32],
    down_inject: &[f32],
    up: &[f32],
    injects: usize,
    stream: &[f32],
    pad: usize,
) -> ReadAnswer {
    let device = &opened.device;
    let (hidden, branches, rank) = (config.hidden, config.branches, config.branch_rank);
    let width = branches * hidden;
    let rows = stream.len() / width;
    let shape = StreamReadShape::new(rows, hidden, branches, rank, injects, config.epsilon)
        .expect("a read")
        .with_strides(rank + injects + pad, width)
        .expect("strides");
    let stream_buffer = upload(device, &bytes(stream));
    let gain_buffer = upload(device, &bytes(gain));
    let mut normed = zeroed(device, shape.stream_bytes());
    device
        .run(&[stream_kernels
            .stream_norm(
                shape,
                &stream_buffer,
                &gain_buffer,
                &mut normed,
                None::<&mut MetalBuffer>,
            )
            .expect("a norm")])
        .expect("ran");
    let normed_values = floats(&normed, rows * width);
    let di: Vec<f32> = product(down_inject, width, &normed_values)
        .chunks(rank + injects)
        .flat_map(|row| {
            let mut padded = row.to_vec();
            padded.resize(rank + injects + pad, f32::NAN);
            padded
        })
        .collect();
    let di_buffer = upload(device, &bytes(&di));
    let mut low = zeroed(device, shape.low_bytes());
    let mut scalars = zeroed(device, shape.scalar_bytes());
    device
        .run(&[stream_kernels
            .stream_mix_scalars(shape, &di_buffer, (&mut low, false), &mut scalars)
            .expect("the mix scalars")])
        .expect("ran");
    let low_values = floats(&low, rows * rank);
    let u = product(up, rank, &low_values);
    let up_buffer = upload(device, &bytes(&u));
    let mut mixed = zeroed(device, shape.hidden_bytes());
    device
        .run(&[stream_kernels
            .stream_mix_read(
                shape,
                &up_buffer,
                &normed,
                &mut mixed,
                None::<&mut MetalBuffer>,
            )
            .expect("the mixed read")])
        .expect("ran");
    ReadAnswer {
        normed: normed_values,
        low: low_values,
        scalars: floats(&scalars, rows * injects),
        mixed: floats(&mixed, rows * hidden),
    }
}

/// **The gated residual's read** against `gated_residual_read`, a layer's (with its write scalars) and the final
/// mixer's (without), and each row alone the bits it has in the batch.
#[test]
#[ignore = "runs on the Metal device"]
fn the_gated_residual_read_answers_the_oracle_and_a_row_its_own_bits() {
    let opened = match open() {
        Some(opened) => opened,
        None => return,
    };
    let stream_kernels = compile(&opened);
    let config = fixture();
    let (hidden, branches, rank) = (config.hidden, config.branches, config.branch_rank);
    let width = branches * hidden;
    let mut numbers = Numbers(0x5eed_0003);
    let stored: Vec<f32> = numbers.values(width, 0.3);
    // the landing's gain: `1 + w` in f32, the value the oracle multiplies by
    let gain: Vec<f32> = stored.iter().map(|w| 1.0 + w).collect();
    let down = numbers.values(rank * width, 0.05);
    let inject = numbers.values(branches * width, 0.05);
    let up = numbers.values(width * rank, 0.3);
    let stream = numbers.values(FIXTURE_ROWS * width, 2.0);
    for injects in [branches, 0] {
        let down_inject: Vec<f32> = if injects == 0 {
            down.clone()
        } else {
            [down.as_slice(), inject.as_slice()].concat()
        };
        let batch = read_on_device(
            &opened,
            &stream_kernels,
            &config,
            &gain,
            &down_inject,
            &up,
            injects,
            &stream,
            7,
        );
        for (row, values) in stream.chunks(width).enumerate() {
            let (mixed, scalars) = gated_residual_read(
                &config,
                &stored,
                &down,
                &up,
                (injects != 0).then_some(inject.as_slice()),
                values,
            );
            near(
                "the block input",
                &batch.mixed[row * hidden..(row + 1) * hidden],
                &mixed,
                2e-5,
            );
            near(
                "the write scalars",
                &batch.scalars[row * injects..(row + 1) * injects],
                &scalars,
                2e-6,
            );
            let alone = read_on_device(
                &opened,
                &stream_kernels,
                &config,
                &gain,
                &down_inject,
                &up,
                injects,
                values,
                7,
            );
            assert_eq!(
                bits(&alone.normed),
                bits(&batch.normed[row * width..(row + 1) * width]),
                "row {row}'s norm alone"
            );
            assert_eq!(
                bits(&alone.low),
                bits(&batch.low[row * rank..(row + 1) * rank]),
                "row {row}'s mix alone"
            );
            assert_eq!(
                bits(&alone.scalars),
                bits(&batch.scalars[row * injects..(row + 1) * injects]),
                "row {row}'s scalars alone"
            );
            assert_eq!(
                bits(&alone.mixed),
                bits(&batch.mixed[row * hidden..(row + 1) * hidden]),
                "row {row}'s block input alone"
            );
        }
    }
}

/// **The write inside the next read's norm**: the written stream is `gated_residual_write`'s bit for bit, its norm the
/// plain norm's of that stream bit for bit, and a row alone its bits in the batch; the norms that write a half copy too
/// write the same floats and each copy their rounding to half.
#[test]
#[ignore = "runs on the Metal device"]
fn the_write_is_the_oracles_and_its_norm_the_plain_norms() {
    let opened = match open() {
        Some(opened) => opened,
        None => return,
    };
    let device = &opened.device;
    let stream_kernels = compile(&opened);
    let config = fixture();
    let (hidden, branches, rank) = (config.hidden, config.branches, config.branch_rank);
    let width = branches * hidden;
    let mut numbers = Numbers(0x5eed_0004);
    let gain: Vec<f32> = numbers.values(width, 0.3).iter().map(|w| 1.0 + w).collect();
    let stream = numbers.values(FIXTURE_ROWS * width, 2.0);
    let output = numbers.values(FIXTURE_ROWS * hidden, 1.0);
    let scalars: Vec<f32> = numbers
        .values(FIXTURE_ROWS * branches, 1.0)
        .iter()
        .map(|s| 1.0 + s)
        .collect();
    let written = |rows: std::ops::Range<usize>| -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let count = rows.len();
        let shape = StreamReadShape::new(count, hidden, branches, rank, branches, config.epsilon)
            .expect("a read");
        let mut stream_buffer = upload(
            device,
            &bytes(&stream[rows.start * width..rows.end * width]),
        );
        let output_buffer = upload(
            device,
            &bytes(&output[rows.start * hidden..rows.end * hidden]),
        );
        let scalar_buffer = upload(
            device,
            &bytes(&scalars[rows.start * branches..rows.end * branches]),
        );
        let gain_buffer = upload(device, &bytes(&gain));
        let mut normed = zeroed(device, shape.stream_bytes());
        device
            .run(&[stream_kernels
                .stream_write_norm(
                    shape,
                    &mut stream_buffer,
                    &output_buffer,
                    &scalar_buffer,
                    &gain_buffer,
                    &mut normed,
                    None::<&mut MetalBuffer>,
                )
                .expect("a write")])
            .expect("ran");
        let mut plain = zeroed(device, shape.stream_bytes());
        device
            .run(&[stream_kernels
                .stream_norm(
                    shape,
                    &stream_buffer,
                    &gain_buffer,
                    &mut plain,
                    None::<&mut MetalBuffer>,
                )
                .expect("a norm")])
            .expect("ran");
        (
            floats(&stream_buffer, count * width),
            floats(&normed, count * width),
            floats(&plain, count * width),
        )
    };
    let (batch_stream, batch_normed, plain) = written(0..FIXTURE_ROWS);
    assert_eq!(
        bits(&batch_normed),
        bits(&plain),
        "the fused norm is the plain norm"
    );
    for row in 0..FIXTURE_ROWS {
        let mut want = stream[row * width..(row + 1) * width].to_vec();
        gated_residual_write(
            &mut want,
            &scalars[row * branches..(row + 1) * branches],
            &output[row * hidden..(row + 1) * hidden],
        );
        assert_eq!(
            bits(&batch_stream[row * width..(row + 1) * width]),
            bits(&want),
            "row {row}'s write is the oracle's"
        );
        let (alone_stream, alone_normed, _) = written(row..row + 1);
        assert_eq!(bits(&alone_stream), bits(&want), "row {row}'s write alone");
        assert_eq!(
            bits(&alone_normed),
            bits(&batch_normed[row * width..(row + 1) * width]),
            "row {row}'s norm alone"
        );
    }
    // **The half copies**: the norms that write the next product's half copy write the same floats, and each copy is
    // their rounding to half (`f32_to_f16`'s bits)
    let shape = StreamReadShape::new(
        FIXTURE_ROWS,
        hidden,
        branches,
        rank,
        branches,
        config.epsilon,
    )
    .expect("a read");
    let mut stream_buffer = upload(device, &bytes(&stream));
    let output_buffer = upload(device, &bytes(&output));
    let scalar_buffer = upload(device, &bytes(&scalars));
    let gain_buffer = upload(device, &bytes(&gain));
    let (mut normed, mut half) = (
        zeroed(device, shape.stream_bytes()),
        zeroed(device, shape.stream_bytes() / 2),
    );
    device
        .run(&[stream_kernels
            .stream_write_norm(
                shape,
                &mut stream_buffer,
                &output_buffer,
                &scalar_buffer,
                &gain_buffer,
                &mut normed,
                Some(&mut half),
            )
            .expect("a write")])
        .expect("ran");
    let halves = |buffer: &MetalBuffer| -> Vec<u16> {
        buffer.as_bytes()[..FIXTURE_ROWS * width * 2]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|pair| u16::from_le_bytes(*pair))
            .collect()
    };
    let rounded = |values: &[f32]| -> Vec<u16> {
        values
            .iter()
            .map(|value| tenta_reference::q8::f32_to_f16(*value))
            .collect()
    };
    let half_normed = floats(&normed, FIXTURE_ROWS * width);
    assert_eq!(
        bits(&half_normed),
        bits(&batch_normed),
        "the write's norm beside its half copy"
    );
    assert_eq!(
        halves(&half),
        rounded(&half_normed),
        "the write's half copy"
    );
    let (mut normed, mut half) = (
        zeroed(device, shape.stream_bytes()),
        zeroed(device, shape.stream_bytes() / 2),
    );
    device
        .run(&[stream_kernels
            .stream_norm(
                shape,
                &stream_buffer,
                &gain_buffer,
                &mut normed,
                Some(&mut half),
            )
            .expect("a norm")])
        .expect("ran");
    let half_normed = floats(&normed, FIXTURE_ROWS * width);
    assert_eq!(
        bits(&half_normed),
        bits(&plain),
        "the norm beside its half copy"
    );
    assert_eq!(halves(&half), rounded(&half_normed), "the norm's half copy");
}

// ---- the routed block ----

/// The interleave of ADR-0016's layout: groups of `INTERLEAVE_ROWS` (32) rows, a shift of five.
const INTERLEAVE_SHIFT: u32 = INTERLEAVE_ROWS.trailing_zeros();

/// The byte where block `step` of `row` starts in an interleaved plane (`block_offset` of kernels.metal).
fn block_at(row: usize, step: usize, steps: usize, block_bytes: usize) -> usize {
    (((row >> INTERLEAVE_SHIFT) * steps + step) * INTERLEAVE_ROWS + (row % INTERLEAVE_ROWS))
        * block_bytes
}

/// **One expert stack in `format`** of `experts` planes of `rows × columns`: its resident bytes and its values as the
/// oracle reads them (each expert's rows one after another). `Q4_K` blocks are random within finite scales and decoded
/// by the reference crate's own decoder; an affine plane's values are `fma(scale, code, bias)`, its layout's definition.
fn expert_stack(
    numbers: &mut Numbers,
    format: BlockFormat,
    experts: usize,
    rows: usize,
    columns: usize,
) -> (Vec<u8>, Vec<f32>) {
    let mut values = vec![0.0_f32; experts * rows * columns];
    match format {
        BlockFormat::Q4K => {
            let steps = columns / 256;
            let plane = rows * steps * 144;
            let mut resident = vec![0_u8; experts * plane];
            for expert in 0..experts {
                for row in 0..rows {
                    let mut source = Vec::with_capacity(steps * 144);
                    for _ in 0..steps {
                        let d = tenta_quant::f32_to_fp16(0.002 + numbers.value(0.001).abs());
                        let dmin = tenta_quant::f32_to_fp16(0.004 + numbers.value(0.002).abs());
                        source.extend(d.to_le_bytes());
                        source.extend(dmin.to_le_bytes());
                        source.extend((0..140).map(|_| (numbers.next() >> 56) as u8));
                    }
                    let at = (expert * rows + row) * columns;
                    for (step, block) in source.chunks(144).enumerate() {
                        let decoded = crate::device_tests::decoded(BlockFormat::Q4K, block);
                        values[at + step * 256..at + (step + 1) * 256].copy_from_slice(&decoded);
                    }
                    for (step, block) in source.chunks(144).enumerate() {
                        let to = expert * plane + block_at(row, step, steps, 144);
                        resident[to..to + 144].copy_from_slice(block);
                    }
                }
            }
            (resident, values)
        }
        BlockFormat::Affine(setting) => {
            let (bits, group) = (setting.bits() as usize, setting.group());
            let steps = columns / 128;
            let groups = 128 / group;
            let step_bytes = setting.step_bytes();
            let plane = rows * steps * step_bytes;
            let mut resident = vec![0_u8; experts * plane];
            for expert in 0..experts {
                for row in 0..rows {
                    for step in 0..steps {
                        let at = expert * plane + block_at(row, step, steps, step_bytes);
                        let header: Vec<(f32, f32)> = (0..groups)
                            .map(|g| {
                                let pair =
                                    (0.004 + numbers.value(0.002).abs(), numbers.value(0.03));
                                crate::test_support::write_affine_pair(
                                    setting,
                                    &mut resident[at..at + step_bytes],
                                    g,
                                    pair,
                                )
                            })
                            .collect();
                        for chunk in 0..16 {
                            let codes: Vec<u64> =
                                (0..8).map(|_| numbers.next() >> (64 - bits)).collect();
                            let packed = codes
                                .iter()
                                .enumerate()
                                .fold(0_u64, |word, (j, code)| word | code << (j * bits));
                            let stored = (chunk % 2) * 8 + chunk / 2;
                            let from = at + setting.header_bytes() + stored * bits;
                            resident[from..from + bits]
                                .copy_from_slice(&packed.to_le_bytes()[..bits]);
                            for (j, code) in codes.iter().enumerate() {
                                let column = step * 128 + chunk * 8 + j;
                                let (scale, bias) = header[(chunk * 8 + j) / group];
                                values[(expert * rows + row) * columns + column] =
                                    scale.mul_add(*code as f32, bias);
                            }
                        }
                    }
                }
            }
            (resident, values)
        }
        other => panic!("no fixture stack of {other:?}"),
    }
}

/// The plan's plane of one expert of a stack in `format`.
fn expert_plane(format: BlockFormat, rows: usize, columns: usize) -> Plane {
    let (kind, block) = match format {
        BlockFormat::Q4K => (Kind::Q4, 144),
        BlockFormat::Affine(setting) => (Kind::Affine(setting), setting.step_bytes()),
        other => panic!("no fixture plane of {other:?}"),
    };
    let mut plane = Plane::row_major(0, rows, columns, kind, block);
    plane.group_shift = INTERLEAVE_SHIFT;
    plane
}

/// What the device answers for a routed block of some rows.
struct RoutedAnswer {
    ids: Vec<u32>,
    weights: Vec<f32>,
    gates: Vec<f32>,
    order: Vec<u32>,
    slot_of: Vec<u32>,
    offsets: Vec<u32>,
    work: Vec<u32>,
    activated: Vec<f32>,
    outputs: Vec<f32>,
    combined: Vec<f32>,
}

/// The routed block's weights: the router, the three stacks (resident and as values), the shared expert and its gate.
struct RoutedWeights {
    format: BlockFormat,
    router: Vec<f32>,
    gate: (Vec<u8>, Vec<f32>),
    up: (Vec<u8>, Vec<f32>),
    down: (Vec<u8>, Vec<f32>),
    shared: [Vec<f32>; 3],
    shared_scale: Vec<f32>,
}

impl RoutedWeights {
    fn new(numbers: &mut Numbers, config: &Qwen4ExpConfig, format: BlockFormat) -> Self {
        let (hidden, experts, width) = (config.hidden, config.experts, config.expert_width);
        let shared = config.shared_width;
        Self {
            format,
            router: numbers.values(experts * hidden, 0.25),
            gate: expert_stack(numbers, format, experts, width, hidden),
            up: expert_stack(numbers, format, experts, width, hidden),
            down: expert_stack(numbers, format, experts, hidden, width),
            shared: [
                numbers.values(shared * hidden, 0.06),
                numbers.values(shared * hidden, 0.06),
                numbers.values(hidden * shared, 0.06),
            ],
            shared_scale: numbers.values(hidden, 0.1),
        }
    }

    /// `[expert][2 · width][hidden]`: each expert's gate rows, then its up rows.
    fn gate_up(&self, config: &Qwen4ExpConfig) -> Vec<f32> {
        let plane = config.expert_width * config.hidden;
        (0..config.experts)
            .flat_map(|e| {
                [
                    &self.gate.1[e * plane..(e + 1) * plane],
                    &self.up.1[e * plane..(e + 1) * plane],
                ]
                .concat()
            })
            .collect()
    }

    /// The shared expert's output of each row, as the host's products give it (the engine runs the kernel set's).
    fn shared_output(&self, config: &Qwen4ExpConfig, input: &[f32]) -> Vec<f32> {
        let silu = |x: f32| x / (1.0 + (-x).exp());
        let gate = product(&self.shared[0], config.hidden, input);
        let up = product(&self.shared[1], config.hidden, input);
        let activated: Vec<f32> = gate.iter().zip(&up).map(|(g, u)| silu(*g) * u).collect();
        product(&self.shared[2], config.shared_width, &activated)
    }
}

fn routed_on_device(
    opened: &Opened,
    stream_kernels: &StreamKernels,
    config: &Qwen4ExpConfig,
    weights: &RoutedWeights,
    input: &[f32],
    prompt: Option<ExpertOperands>,
) -> RoutedAnswer {
    let device = &opened.device;
    let (hidden, experts, top_k, width) = (
        config.hidden,
        config.experts,
        config.top_k,
        config.expert_width,
    );
    let rows = input.len() / hidden;
    let shape = RoutedShape::new(rows, hidden, experts, top_k, width).expect("a routed block");
    let stacks = [
        ExpertStack::of(&expert_plane(weights.format, width, hidden), weights.format)
            .expect("gate"),
        ExpertStack::of(&expert_plane(weights.format, width, hidden), weights.format).expect("up"),
        ExpertStack::of(&expert_plane(weights.format, hidden, width), weights.format)
            .expect("down"),
    ];
    let x = upload(device, &bytes(input));
    let router = upload(device, &bytes(&weights.router));
    let shared_gate = upload(device, &bytes(&weights.shared_scale));
    let mut ids = zeroed(device, shape.slot_bytes());
    let mut chosen = zeroed(device, shape.slot_bytes());
    let mut gates = zeroed(device, shape.gate_bytes());
    let mut logits = zeroed(device, shape.logits_bytes());
    device
        .run(&[stream_kernels
            .route_logits(
                shape,
                prompt.is_some(),
                &x,
                &router,
                &shared_gate,
                &mut logits,
            )
            .expect("the router's logits")])
        .expect("ran");
    device
        .run(&[stream_kernels
            .route(shape, &logits, &mut ids, &mut chosen, &mut gates)
            .expect("a route")])
        .expect("ran");
    let mut order = zeroed(device, shape.slot_bytes());
    let mut slot_of = zeroed(device, shape.slot_bytes());
    let mut offsets = zeroed(device, shape.offset_bytes());
    let mut work = zeroed(device, shape.work_bytes());
    let mut items = zeroed(device, 4);
    run_order(
        device,
        stream_kernels,
        shape,
        &ids,
        [
            &mut order,
            &mut slot_of,
            &mut offsets,
            &mut work,
            &mut items,
        ],
    );
    let gate_planes = upload(device, &weights.gate.0);
    let up_planes = upload(device, &weights.up.0);
    let down_planes = upload(device, &weights.down.0);
    let mut activated = zeroed(device, shape.activated_bytes());
    let mut outputs = zeroed(device, shape.output_bytes());
    // a prompt chunk's MLX affine products run the prompt tiles, their activated rows in the road's operands
    if let Some(operands) = prompt {
        // the bf16 road's tiles read the block input's bf16 copy (`stream_mix_read_bf16`'s rounding to nearest even of
        // finite values), the exact road's the `f32` rows
        let copy = match operands {
            ExpertOperands::Bf16 => upload(device, &bf16_copy(input)),
            ExpertOperands::Exact => upload(device, &bytes(input)),
        };
        device
            .run(&[opened
                .kernels
                .expert_gate_up_prompt(
                    shape,
                    (stacks[0], stacks[1]),
                    (&gate_planes, &up_planes),
                    &copy,
                    (&order, &offsets),
                    &mut activated,
                    operands,
                )
                .expect("the gate and up products")])
            .expect("ran");
        device
            .run(&[opened
                .kernels
                .expert_down_prompt(
                    shape,
                    stacks[2],
                    &down_planes,
                    &activated,
                    &offsets,
                    &mut outputs,
                    (operands, false),
                )
                .expect("the down product")])
            .expect("ran");
    } else {
        device
            .run(&[stream_kernels
                .gate_up(
                    shape,
                    ExpertRoad::Lanes,
                    stacks[0],
                    stacks[1],
                    &gate_planes,
                    &up_planes,
                    &x,
                    &order,
                    &work,
                    &items,
                    &mut activated,
                )
                .expect("the gate and up products")])
            .expect("ran");
        device
            .run(&[stream_kernels
                .down(
                    shape,
                    ExpertRoad::Lanes,
                    stacks[2],
                    &down_planes,
                    &activated,
                    &work,
                    &items,
                    &mut outputs,
                )
                .expect("the down product")])
            .expect("ran");
    }
    let shared = upload(device, &bytes(&weights.shared_output(config, input)));
    let mut combined = zeroed(device, shape.hidden_bytes());
    device
        .run(&[stream_kernels
            .combine(
                shape,
                &outputs,
                &slot_of,
                &chosen,
                &shared,
                &gates,
                &mut combined,
            )
            .expect("the combine")])
        .expect("ran");
    let item_count = words(&items, 1)[0] as usize;
    RoutedAnswer {
        ids: words(&ids, shape.slots()),
        weights: floats(&chosen, shape.slots()),
        gates: floats(&gates, rows),
        order: words(&order, shape.slots()),
        slot_of: words(&slot_of, shape.slots()),
        offsets: words(&offsets, experts + 1),
        work: words(&work, 3 * item_count),
        activated: match prompt {
            Some(ExpertOperands::Bf16) => bf16s(&activated, shape.slots() * width),
            _ => floats(&activated, shape.slots() * width),
        },
        outputs: floats(&outputs, shape.slots() * hidden),
        combined: floats(&combined, rows * hidden),
    }
}

/// **The routed block** in `Q4_K` and in MLX affine 4/64 against `routed_block`: the chosen experts are the oracle's,
/// the output within its bound; the slot order and work list are `routed_order`'s and the combine `combine`'s bit for
/// bit (over the device's own weights, outputs and gates); and a row alone answers its bits in the batch.
#[test]
#[ignore = "runs on the Metal device"]
fn the_routed_block_answers_the_oracle_and_a_row_its_own_bits() {
    let opened = match open() {
        Some(opened) => opened,
        None => return,
    };
    let stream_kernels = compile(&opened);
    let config = fixture();
    let (hidden, top_k) = (config.hidden, config.top_k);
    let setting = AffineResident::new(4, 64).expect("affine 4/64");
    assert_eq!(
        crate::stream_shape::EXPERT_AFFINE_SPLIT,
        crate::kernels::LONE_AFFINE_SPLIT as usize,
        "an affine expert product's sums meet as a lone decode row's do"
    );
    // a decode pass's products, and a prompt chunk's on either road (its router logits' tile and an MLX affine stack's
    // prompt tiles: bf16 operands on the matrix units, held to bf16's bound (4.7e-3 of the scale measured), or `f32` ones,
    // held to the decode road's), over forty rows (ten positions an expert, one tile each) and over 300 (about 75 an expert: a whole tile
    // of 64 and a short one)
    let (bf16, exact) = (Some(ExpertOperands::Bf16), Some(ExpertOperands::Exact));
    // the stacks' pairs in a release's own `BF16` (the native-format rule), on the decode road and the prompt's
    let own = setting.with_header(AffineScaleEncoding::Bf16);
    for (seed, format, prompt, rows) in [
        (11_u64, BlockFormat::Q4K, None, FIXTURE_ROWS),
        (12, BlockFormat::Affine(setting), None, FIXTURE_ROWS),
        (15, BlockFormat::Affine(own), None, FIXTURE_ROWS),
        (15, BlockFormat::Affine(own), exact, 40),
        (15, BlockFormat::Affine(own), bf16, 40),
        (12, BlockFormat::Affine(setting), bf16, FIXTURE_ROWS),
        (12, BlockFormat::Affine(setting), exact, FIXTURE_ROWS),
        (13, BlockFormat::Affine(setting), bf16, 40),
        (13, BlockFormat::Affine(setting), exact, 40),
        (14, BlockFormat::Affine(setting), bf16, 300),
        (14, BlockFormat::Affine(setting), exact, 300),
    ] {
        let bound = match prompt {
            Some(ExpertOperands::Bf16) => 1e-2,
            _ => 2e-4,
        };
        let mut numbers = Numbers(0x5eed_0100 + seed);
        let weights = RoutedWeights::new(&mut numbers, &config, format);
        let gate_up = weights.gate_up(&config);
        let input = numbers.values(rows * hidden, 1.0);
        let batch = routed_on_device(&opened, &stream_kernels, &config, &weights, &input, prompt);
        // the order and the work list are the shared host definition's
        let order = routed_order(&batch.ids, top_k, config.experts, EXPERT_TOKENS)
            .expect("the device's ids are a route");
        assert_eq!(batch.order, order.order, "{format:?}: the slot order");
        assert_eq!(
            batch.slot_of, order.slot_of,
            "{format:?}: each slot's position"
        );
        assert_eq!(batch.offsets, order.offsets, "{format:?}: the offsets");
        let work: Vec<u32> = order
            .work
            .iter()
            .flat_map(|item| [item.expert, item.first, item.count])
            .collect();
        assert_eq!(batch.work, work, "{format:?}: the work list");
        // the combine is the shared host definition's over the device's own operands
        let shared = weights.shared_output(&config, &input);
        let combined = combine(
            &order,
            &batch.weights,
            &batch.outputs,
            hidden,
            &shared,
            &batch.gates,
        )
        .expect("a combine");
        assert_eq!(
            bits(&batch.combined),
            bits(&combined),
            "{format:?}: the combine"
        );
        // an MLX affine slot's down product is a lone decode row's affine product of its expert's plane over its own
        // activated row, bit for bit, whatever item carries it
        if let (BlockFormat::Affine(setting), None) = (format, prompt) {
            let width = config.expert_width;
            let plane = weights.down.0.len() / config.experts;
            for item in &order.work {
                let expert = item.expert as usize;
                for position in item.first as usize..(item.first + item.count) as usize {
                    let want = crate::test_support::lone_row_affine_oracle(
                        &weights.down.0[expert * plane..(expert + 1) * plane],
                        hidden,
                        width,
                        setting,
                        &batch.activated[position * width..(position + 1) * width],
                    );
                    assert_eq!(
                        bits(&batch.outputs[position * hidden..(position + 1) * hidden]),
                        bits(&want),
                        "the down product of sorted position {position} (expert {expert})"
                    );
                }
            }
        }
        for (row, x) in input.chunks(hidden).enumerate() {
            let (want, experts) = routed_block(
                &config,
                &weights.router,
                &gate_up,
                &weights.down.1,
                [&weights.shared[0], &weights.shared[1], &weights.shared[2]],
                &weights.shared_scale,
                x,
            )
            .expect("the oracle's block");
            assert_eq!(
                &batch.ids[row * top_k..(row + 1) * top_k],
                experts.as_slice(),
                "{format:?}: row {row}'s experts"
            );
            near(
                &format!("{format:?}: row {row}'s block output"),
                &batch.combined[row * hidden..(row + 1) * hidden],
                &want,
                bound,
            );
            let alone = routed_on_device(&opened, &stream_kernels, &config, &weights, x, prompt);
            assert_eq!(
                alone.ids,
                batch.ids[row * top_k..(row + 1) * top_k],
                "row {row}"
            );
            assert_eq!(
                bits(&alone.weights),
                bits(&batch.weights[row * top_k..(row + 1) * top_k]),
                "{format:?}: row {row}'s weights alone"
            );
            assert_eq!(
                alone.gates[0].to_bits(),
                batch.gates[row].to_bits(),
                "{format:?}: row {row}'s shared gate alone"
            );
            assert_eq!(
                bits(&alone.combined),
                bits(&batch.combined[row * hidden..(row + 1) * hidden]),
                "{format:?}: row {row}'s block output alone"
            );
        }
    }
}

/// **The prompt expert tiles at large activations** (the input 300 times the routed test's, so a slot's SwiGLU passes
/// f16's 65,504, which a removed f16 road overflowed to infinity on): the exact road and the bf16 road answer the oracle
/// within their bounds with every value finite, as MLX's bf16 keeps its range. What each road answers is printed
/// (`EXPERTRANGE`).
#[test]
#[ignore = "runs on the Metal device"]
fn the_prompt_expert_roads_at_large_activations() {
    let opened = match open() {
        Some(opened) => opened,
        None => return,
    };
    let stream_kernels = compile(&opened);
    let config = fixture();
    let hidden = config.hidden;
    let setting = AffineResident::new(4, 64).expect("affine 4/64");
    let mut numbers = Numbers(0x5eed_0100 + 15);
    let weights = RoutedWeights::new(&mut numbers, &config, BlockFormat::Affine(setting));
    let gate_up = weights.gate_up(&config);
    let rows = 64;
    let input: Vec<f32> = numbers
        .values(rows * hidden, 1.0)
        .iter()
        .map(|value| value * 300.0)
        .collect();
    let want: Vec<f32> = input
        .chunks(hidden)
        .flat_map(|x| {
            routed_block(
                &config,
                &weights.router,
                &gate_up,
                &weights.down.1,
                [&weights.shared[0], &weights.shared[1], &weights.shared[2]],
                &weights.shared_scale,
                x,
            )
            .expect("the oracle's block")
            .0
        })
        .collect();
    for operands in [ExpertOperands::Exact, ExpertOperands::Bf16] {
        let batch = routed_on_device(
            &opened,
            &stream_kernels,
            &config,
            &weights,
            &input,
            Some(operands),
        );
        let largest = batch
            .activated
            .iter()
            .fold(0.0_f32, |held, value| held.max(value.abs()));
        let infinite = batch
            .activated
            .iter()
            .filter(|value| !value.is_finite())
            .count();
        let unfinished = batch
            .combined
            .iter()
            .filter(|value| !value.is_finite())
            .count();
        eprintln!(
            "EXPERTRANGE {operands:?}: largest activated |value| {largest:e}, {infinite} activated values and \
             {unfinished} of {} block outputs not finite",
            batch.combined.len()
        );
        // the exact road and the bf16 one keep the range: finite, within their bounds
        let bound = match operands {
            ExpertOperands::Exact => 2e-4,
            // bf16's eight bits of mantissa at activations past 1e5: 1.9e-2 of the scale measured
            ExpertOperands::Bf16 => 3e-2,
        };
        assert_eq!(
            unfinished, 0,
            "the {operands:?} road's block outputs are finite"
        );
        assert_eq!(
            infinite, 0,
            "the {operands:?} road's activated values are finite"
        );
        for (row, want) in want.chunks(hidden).enumerate() {
            near(
                &format!("the {operands:?} road at large activations: row {row}'s block output"),
                &batch.combined[row * hidden..(row + 1) * hidden],
                want,
                bound,
            );
        }
    }
}

/// **A prompt chunk's router logits on the matrix units** at Qwen4-35B-A3B's router (256 experts and the shared gate over
/// 2,048): each logit within `f32` rounding of the `f64` oracle, every row's route (its experts) the oracle's, and one
/// order of sums for a row whatever the pass: a row alone, and the rows cut into passes off the 32-row tile at 37 and 263,
/// answer the 300-row pass's bits.
#[test]
#[ignore = "runs on the Metal device"]
fn the_prompt_router_logits_answer_the_oracle_and_a_row_its_own_bits() {
    let opened = match open() {
        Some(opened) => opened,
        None => return,
    };
    let stream_kernels = compile(&opened);
    let device = &opened.device;
    let (hidden, experts, top_k, rows) = (2048_usize, 256_usize, 8_usize, 300_usize);
    let mut numbers = Numbers(0x5eed_0300);
    let router = numbers.values(experts * hidden, 0.05);
    let shared_gate = numbers.values(hidden, 0.05);
    let input = numbers.values(rows * hidden, 1.0);
    let logits_of = |x: &[f32], prompt: bool| -> (Vec<f32>, Vec<u32>) {
        let count = x.len() / hidden;
        let shape = RoutedShape::new(count, hidden, experts, top_k, 512).expect("a router");
        let x = upload(device, &bytes(x));
        let router = upload(device, &bytes(&router));
        let gate = upload(device, &bytes(&shared_gate));
        let mut logits = zeroed(device, shape.logits_bytes());
        device
            .run(&[stream_kernels
                .route_logits(shape, prompt, &x, &router, &gate, &mut logits)
                .expect("the logits")])
            .expect("ran");
        let (mut ids, mut weights, mut gates) = (
            zeroed(device, shape.slot_bytes()),
            zeroed(device, shape.slot_bytes()),
            zeroed(device, shape.gate_bytes()),
        );
        device
            .run(&[stream_kernels
                .route(shape, &logits, &mut ids, &mut weights, &mut gates)
                .expect("the route")])
            .expect("ran");
        (
            floats(&logits, count * (experts + 1)),
            words(&ids, shape.slots()),
        )
    };
    let (batch, ids) = logits_of(&input, true);
    let mut worst = 0.0_f64;
    for (row, x) in input.chunks(hidden).enumerate() {
        let exact: Vec<f64> = (0..=experts)
            .map(|e| {
                let w = if e < experts {
                    &router[e * hidden..(e + 1) * hidden]
                } else {
                    &shared_gate[..]
                };
                w.iter()
                    .zip(x)
                    .map(|(a, b)| f64::from(*a) * f64::from(*b))
                    .sum()
            })
            .collect();
        let magnitude: f64 = x.iter().map(|v| f64::from(v.abs())).sum::<f64>() * 0.05;
        for (e, want) in exact.iter().enumerate() {
            let got = f64::from(batch[row * (experts + 1) + e]);
            let distance = (got - want).abs() / magnitude;
            worst = worst.max(distance);
            assert!(distance < 1e-5, "row {row} logit {e}: {got} against {want}");
        }
        // the route's experts are the oracle's top k (ascending)
        let mut ranked: Vec<usize> = (0..experts).collect();
        ranked.sort_by(|a, b| exact[*b].total_cmp(&exact[*a]).then(a.cmp(b)));
        let mut chosen: Vec<u32> = ranked[..top_k].iter().map(|e| *e as u32).collect();
        chosen.sort_unstable();
        assert_eq!(
            &ids[row * top_k..(row + 1) * top_k],
            chosen.as_slice(),
            "row {row}'s experts"
        );
    }
    eprintln!(
        "the prompt router logits' worst distance to the oracle: {worst:.3e} of the row's magnitude"
    );
    let row_bits =
        |logits: &[f32], row: usize| bits(&logits[row * (experts + 1)..(row + 1) * (experts + 1)]);
    for row in [0_usize, 1, 31, 32, 150, 299] {
        let (alone, _) = logits_of(&input[row * hidden..(row + 1) * hidden], true);
        assert_eq!(bits(&alone), row_bits(&batch, row), "row {row} alone");
    }
    let mut cut = Vec::with_capacity(batch.len());
    for (from, to) in [(0_usize, 37_usize), (37, 263), (263, rows)] {
        cut.extend(logits_of(&input[from * hidden..to * hidden], true).0);
    }
    assert_eq!(bits(&cut), bits(&batch), "the rows cut at 37 and 263");
}

/// **A router the release stores as bf16 is read widened exactly**: every road's router logits over the release's bf16
/// router as stored (two values a word, [`RoutedShape::with_router_bf16`]) are the bits of the same road over that router
/// widened to `f32`, the router the program held before; so the oracles and goldens that hold the `f32` router hold this
/// one. The roads: a lone decode row's (`stream_lone_route_logits`), a decode pass's of five rows, a prompt chunk's tile
/// of 70 rows and the bf16 activation road's matrix units of 70 rows.
/// - Both routers lie in one shared arena (as the program's vector arena holds them) at a byte 4 mod 16 (the `f32` one
///   at a word 1 mod 4): a view keeps four bytes alone (`VIEW_ALIGNMENT`), so no road's load may ask more, and each
///   reads its router as `route_quad`'s or `naxr_quad`'s packed vectors. Each road's logits there are its logits over a
///   fresh, aligned buffer. The M5 Max reads even a `float4` at such an address right (the aligned type in
///   `route_quad<float>` passes here), so this holds the arena road's values; the packed types are what keep the
///   alignment the language asks on any device.
/// - The router holds raw bf16 NaN, +Inf and -Inf among its values (four experts' rows): each logit is the widened
///   road's (a NaN where it has a NaN, an infinity of its sign where it has one, else its bits), and so is each row's
///   route (its experts, weights and gate) read from them.
///
/// Mutation: scale the terms `stream_lone_logit` reads from a bf16 row (`* (sizeof(T) == 8 ? 1.0001f : 1.0f)`): the lone
/// road answers other bits and this fails.
#[test]
#[ignore = "runs on the Metal device"]
fn a_bf16_router_as_stored_answers_the_widened_routers_bits_on_every_road() {
    use crate::device::MetalView;
    let opened = match open() {
        Some(opened) => opened,
        None => return,
    };
    let stream_kernels = compile(&opened);
    let (device, kernels) = (&opened.device, &opened.kernels);
    let (hidden, experts, top_k) = (2048_usize, 256_usize, 8_usize);
    let mut numbers = Numbers(0x5eed_0b17);
    // the release's raw bf16 words: finite values, then a NaN, infinities of either sign and a row with both
    let mut stored_words: Vec<u16> = numbers
        .values(experts * hidden, 0.05)
        .iter()
        .map(|v| (v.to_bits() >> 16) as u16)
        .collect();
    for (expert, column, word) in [
        (3_usize, 5_usize, 0x7fc1_u16),
        (7, 100, 0x7f80),
        (11, 200, 0xff80),
        (13, 17, 0x7f80),
        (13, 1_900, 0xff80),
        (200, 2_047, 0xffc0),
    ] {
        stored_words[expert * hidden + column] = word;
    }
    let router: Vec<f32> = stored_words
        .iter()
        .map(|w| f32::from_bits(u32::from(*w) << 16))
        .collect();
    let stored_bytes: Vec<u8> = stored_words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let shared_gate = numbers.values(hidden, 0.05);
    let input = numbers.values(70 * hidden, 1.0);
    let (widened, stored, gate) = (
        upload(device, &bytes(&router)),
        upload(device, &stored_bytes),
        upload(device, &bytes(&shared_gate)),
    );
    // one arena: four bytes, the widened router, four bytes past a whole 16, then the stored router
    let (widened_at, widened_len) = (4_usize, router.len() * 4);
    let stored_at = (widened_at + widened_len).next_multiple_of(16) + 4;
    let mut arena_bytes = vec![0x5a_u8; stored_at + stored_bytes.len() + 16];
    arena_bytes[widened_at..widened_at + widened_len].copy_from_slice(&bytes(&router));
    arena_bytes[stored_at..stored_at + stored_bytes.len()].copy_from_slice(&stored_bytes);
    let arena = upload(device, &arena_bytes);
    let same = |a: &[f32], b: &[f32], what: &str| {
        for (at, (x, y)) in a.iter().zip(b).enumerate() {
            assert!(
                (x.is_nan() && y.is_nan()) || x.to_bits() == y.to_bits(),
                "{what}: value {at}: {x} against {y}"
            );
        }
    };
    for (road, rows, bf16_input) in [
        ("lone", 1_usize, false),
        ("decode", 5, false),
        ("prompt", 70, false),
        ("matrix", 70, true),
    ] {
        let x = &input[..rows * hidden];
        let x = upload(device, &if bf16_input { bf16_copy(x) } else { bytes(x) });
        // (logits, ids, weights, gates) of the road over one router
        let route_of = |as_stored: bool,
                        in_arena: bool|
         -> (Vec<f32>, Vec<u32>, Vec<f32>, Vec<f32>) {
            let shape = RoutedShape::new(rows, hidden, experts, top_k, 512)
                .expect("a router")
                .with_router_bf16(as_stored);
            let router = match (as_stored, in_arena) {
                (false, false) => MetalView::new(&widened, 0, widened_len),
                (true, false) => MetalView::new(&stored, 0, stored_bytes.len()),
                (false, true) => MetalView::new(&arena, widened_at, widened_len),
                (true, true) => MetalView::new(&arena, stored_at, stored_bytes.len()),
            }
            .expect("a view");
            let mut logits = zeroed(device, shape.logits_bytes());
            let dispatch = match road {
                "lone" => stream_kernels.lone_route_logits(shape, &x, router, &gate, &mut logits),
                "decode" => {
                    stream_kernels.route_logits(shape, false, &x, router, &gate, &mut logits)
                }
                "prompt" => {
                    stream_kernels.route_logits(shape, true, &x, router, &gate, &mut logits)
                }
                _ => kernels.route_logits_prompt_bf16(shape, &x, router, &gate, &mut logits),
            };
            device.run(&[dispatch.expect("the logits")]).expect("ran");
            let (mut ids, mut weights, mut gates) = (
                zeroed(device, shape.slot_bytes()),
                zeroed(device, shape.slot_bytes()),
                zeroed(device, shape.gate_bytes()),
            );
            device
                .run(&[stream_kernels
                    .route(shape, &logits, &mut ids, &mut weights, &mut gates)
                    .expect("the route")])
                .expect("ran");
            (
                floats(&logits, rows * (experts + 1)),
                words(&ids, shape.slots()),
                floats(&weights, shape.slots()),
                floats(&gates, shape.gate_bytes() / 4),
            )
        };
        let want = route_of(false, false);
        assert!(
            want.0.iter().any(|v| v.is_nan()) && want.0.iter().any(|v| v.is_infinite()),
            "the {road} road's fixture reaches a NaN and an infinity"
        );
        for (as_stored, in_arena) in [(true, false), (false, true), (true, true)] {
            let what = format!("the {road} road, stored {as_stored}, in the arena {in_arena}");
            let got = route_of(as_stored, in_arena);
            same(&got.0, &want.0, &format!("{what}: logits"));
            assert_eq!(got.1, want.1, "{what}: experts");
            same(&got.2, &want.2, &format!("{what}: weights"));
            same(&got.3, &want.3, &format!("{what}: gates"));
        }
    }
}

/// **The bf16 road's prompt router on the matrix units** (`nax_route_logits_bf16`, series item (d)): the block input's
/// bf16 rows against the release's bf16 router rows (exact as `f32`), each logit one `f32` accumulator over the 16-wide
/// products in increasing k, the shared expert's gate logit its row's `f32` sum. Against the `f64` oracle of the same bf16
/// words it is no less accurate than the road it replaces (the `simdgroup_float8x8` tile over the widened rows,
/// `stream_route_logits_prompt_f32`; its figures measured on 2026-12-13 are the constants), its route picks the oracle's
/// experts wherever the oracle's eighth and ninth logits stand apart, and a row's logits are its own bits alone and in
/// passes cut at 37 and 263.
#[test]
#[ignore = "runs on the Metal device"]
fn the_bf16_roads_router_on_the_matrix_units_is_no_less_accurate_and_a_rows_own() {
    // the replaced tile's distance to the oracle over this fixture, in units of the row's magnitude
    const REPLACED_WORST: f64 = 6.307e-8;
    const REPLACED_RMS: f64 = 4.806e-9;
    let opened = match open() {
        Some(opened) => opened,
        None => return,
    };
    let stream_kernels = compile(&opened);
    let (device, kernels) = (&opened.device, &opened.kernels);
    let (hidden, experts, top_k, rows) = (2048_usize, 256_usize, 8_usize, 300_usize);
    let mut numbers = Numbers(0x5eed_0b16);
    let to_bf16 = |values: Vec<f32>| -> Vec<f32> {
        values
            .iter()
            .map(|v| f32::from_bits(v.to_bits() & 0xffff_0000))
            .collect()
    };
    let router = to_bf16(numbers.values(experts * hidden, 0.05));
    let shared_gate = numbers.values(hidden, 0.05);
    let input: Vec<f32> = bf16s(
        &upload(device, &bf16_copy(&numbers.values(rows * hidden, 1.0))),
        rows * hidden,
    );
    let (router_buffer, gate_buffer) = (
        upload(device, &bytes(&router)),
        upload(device, &bytes(&shared_gate)),
    );
    let logits_of = |x: &[f32], matrix: bool| -> Vec<f32> {
        let count = x.len() / hidden;
        let shape = RoutedShape::new(count, hidden, experts, top_k, 512).expect("a router");
        let mut logits = zeroed(device, shape.logits_bytes());
        let x = upload(device, &if matrix { bf16_copy(x) } else { bytes(x) });
        let dispatch = if matrix {
            kernels.route_logits_prompt_bf16(shape, &x, &router_buffer, &gate_buffer, &mut logits)
        } else {
            stream_kernels.route_logits(shape, true, &x, &router_buffer, &gate_buffer, &mut logits)
        };
        device.run(&[dispatch.expect("the logits")]).expect("ran");
        floats(&logits, count * (experts + 1))
    };
    let (replaced, matrix) = (logits_of(&input, false), logits_of(&input, true));
    let (mut worst, mut squares) = ([0.0_f64; 2], [0.0_f64; 2]);
    let mut separated = 0_usize;
    for (row, x) in input.chunks(hidden).enumerate() {
        let exact: Vec<f64> = (0..=experts)
            .map(|e| {
                let w = if e < experts {
                    &router[e * hidden..(e + 1) * hidden]
                } else {
                    &shared_gate[..]
                };
                w.iter()
                    .zip(x)
                    .map(|(a, b)| f64::from(*a) * f64::from(*b))
                    .sum()
            })
            .collect();
        let magnitude: f64 = x.iter().map(|v| f64::from(v.abs())).sum::<f64>() * 0.05;
        for (which, got) in [&replaced, &matrix].into_iter().enumerate() {
            for (e, want) in exact.iter().enumerate() {
                let d = (f64::from(got[row * (experts + 1) + e]) - want).abs() / magnitude;
                worst[which] = worst[which].max(d);
                squares[which] += d * d;
            }
        }
        // the top k of the matrix road's logits are the oracle's where its eighth and ninth stand apart
        let mut ranked: Vec<usize> = (0..experts).collect();
        ranked.sort_by(|a, b| exact[*b].total_cmp(&exact[*a]).then(a.cmp(b)));
        if (exact[ranked[top_k - 1]] - exact[ranked[top_k]]) / magnitude > 1e-6 {
            separated += 1;
            let mut got: Vec<usize> = (0..experts).collect();
            let row_logits = &matrix[row * (experts + 1)..(row + 1) * (experts + 1)];
            got.sort_by(|a, b| row_logits[*b].total_cmp(&row_logits[*a]).then(a.cmp(b)));
            let (mut want, mut got) = (ranked[..top_k].to_vec(), got[..top_k].to_vec());
            want.sort_unstable();
            got.sort_unstable();
            assert_eq!(got, want, "row {row}'s experts");
        }
    }
    let count = (rows * (experts + 1)) as f64;
    let rms = [(squares[0] / count).sqrt(), (squares[1] / count).sqrt()];
    eprintln!(
        "ROUTERACCURACY replaced worst {:.4e} RMS {:.4e}; matrix worst {:.4e} RMS {:.4e} (of the row's magnitude); \
         {separated} of {rows} rows' routes compared",
        worst[0], rms[0], worst[1], rms[1]
    );
    assert!(
        worst[0] <= REPLACED_WORST && rms[0] <= REPLACED_RMS,
        "the replaced tile's figures moved"
    );
    assert!(
        worst[1] <= REPLACED_WORST && rms[1] <= REPLACED_RMS,
        "the matrix road is less accurate than the tile it replaces"
    );
    let row_bits =
        |logits: &[f32], row: usize| bits(&logits[row * (experts + 1)..(row + 1) * (experts + 1)]);
    for row in [0_usize, 1, 31, 63, 64, 150, 299] {
        let alone = logits_of(&input[row * hidden..(row + 1) * hidden], true);
        assert_eq!(bits(&alone), row_bits(&matrix, row), "row {row} alone");
    }
    let mut cut = Vec::with_capacity(matrix.len());
    for (from, to) in [(0_usize, 37_usize), (37, 263), (263, rows)] {
        cut.extend(logits_of(&input[from * hidden..to * hidden], true));
    }
    assert_eq!(bits(&cut), bits(&matrix), "the rows cut at 37 and 263");
}

// ---- the Gated DeltaNet ----

/// **The sigmoid output gate** (`rms_norm_f32` over each value head, then `sigmoid_gate_f32` of `z`) against
/// `delta_gated_output`, and a row alone its bits in the batch.
#[test]
#[ignore = "runs on the Metal device"]
fn the_sigmoid_gate_answers_the_oracle_and_a_row_its_own_bits() {
    let opened = match open() {
        Some(opened) => opened,
        None => return,
    };
    let (device, kernels) = (&opened.device, &opened.kernels);
    let config = fixture();
    let (heads, width) = (config.value_heads, config.value_dim);
    let inner = heads * width;
    let mut numbers = Numbers(0x5eed_0200);
    let norm = numbers.values(width, 1.0);
    let attended = numbers.values(FIXTURE_ROWS * inner, 1.5);
    let z = numbers.values(FIXTURE_ROWS * inner, 4.0);
    let gated = |rows: std::ops::Range<usize>| -> Vec<f32> {
        let count = rows.len();
        let input = upload(
            device,
            &bytes(&attended[rows.start * inner..rows.end * inner]),
        );
        let gate = upload(device, &bytes(&z[rows.start * inner..rows.end * inner]));
        let weight = upload(device, &bytes(&norm));
        let mut output = zeroed(device, count * inner * 4);
        let norm_shape = RmsNormShape::new((count * heads) as u32, width as u32, config.epsilon)
            .expect("a head norm");
        device
            .run(&[kernels
                .rms_norm_f32(norm_shape, &input, &weight, &mut output)
                .expect("a norm")])
            .expect("ran");
        let gate_shape = GateShape::new(count as u32, inner as u32, inner as u32).expect("a gate");
        device
            .run(&[kernels
                .sigmoid_gate_f32(gate_shape, &gate, &mut output)
                .expect("a gate")])
            .expect("ran");
        floats(&output, count * inner)
    };
    let batch = gated(0..FIXTURE_ROWS);
    for row in 0..FIXTURE_ROWS {
        let mut want = attended[row * inner..(row + 1) * inner].to_vec();
        delta_gated_output(
            &config,
            &norm,
            &z[row * inner..(row + 1) * inner],
            &mut want,
        );
        near(
            &format!("row {row}'s gated output"),
            &batch[row * inner..(row + 1) * inner],
            &want,
            2e-6,
        );
        assert_eq!(
            bits(&gated(row..row + 1)),
            bits(&batch[row * inner..(row + 1) * inner]),
            "row {row} alone"
        );
    }
}

/// **The output norm and its gate in one launch are the two kernels' words**: `stream_norm_gate_f32` against
/// `rms_norm_f32` then `sigmoid_gate_f32` over the fixture's heads and Qwen4-35B-A3B's 32 heads of 128, one row and
/// five, under values and gates of every size.
#[test]
#[ignore = "runs on the Metal device"]
fn the_output_norm_and_gate_in_one_launch_are_the_two_kernels_words() {
    let opened = match open() {
        Some(opened) => opened,
        None => return,
    };
    let stream = compile(&opened);
    let (device, kernels) = (&opened.device, &opened.kernels);
    let mut numbers = Numbers(0x5eed_0201);
    for (heads, width) in [(4_usize, 32_usize), (32, 128)] {
        let inner = heads * width;
        let norm = numbers.values(width, 1.0);
        for rows in [1_usize, FIXTURE_ROWS] {
            for size in [1e-3_f32, 1.0, 30.0] {
                let attended = upload(device, &bytes(&numbers.values(rows * inner, size)));
                let z = upload(device, &bytes(&numbers.values(rows * inner, 4.0 * size)));
                let weight = upload(device, &bytes(&norm));
                let norm_shape =
                    RmsNormShape::new((rows * heads) as u32, width as u32, 1e-6).expect("a norm");
                let gate_shape =
                    GateShape::new(rows as u32, inner as u32, inner as u32).expect("a gate");
                let mut two = zeroed(device, rows * inner * 4);
                device
                    .run(&[kernels
                        .rms_norm_f32(norm_shape, &attended, &weight, &mut two)
                        .expect("a norm")])
                    .expect("ran");
                device
                    .run(&[kernels
                        .sigmoid_gate_f32(gate_shape, &z, &mut two)
                        .expect("a gate")])
                    .expect("ran");
                let mut one = zeroed(device, rows * inner * 4);
                device
                    .run(&[stream
                        .norm_gate(
                            norm_shape,
                            gate_shape,
                            (&attended, &weight, &z),
                            &mut one,
                            None::<&mut MetalBuffer>,
                        )
                        .expect("the norm and gate")])
                    .expect("ran");
                assert_eq!(
                    bits(&floats(&one, rows * inner)),
                    bits(&floats(&two, rows * inner)),
                    "{rows} rows of {heads} heads of {width}, size {size}"
                );
            }
        }
    }
}

/// **The value-head order**: the recurrence of the checkpoint's grouping is, head for head, the bits of llama.cpp's
/// tiling over the same heads moved to their tiled places, at width 32 and at 128 with the state in `f32` and in half.
#[test]
#[ignore = "runs on the Metal device"]
fn the_grouped_value_heads_are_the_tiled_heads_moved() {
    let mut opened = match open() {
        Some(opened) => opened,
        None => return,
    };
    let (key_heads, value_heads, tokens) = (2_usize, 4_usize, 3_usize);
    let ratio = value_heads / key_heads;
    // grouped head h (key head h / ratio) sits at tiled place (h % ratio) · key_heads + h / ratio
    let place = |h: usize| (h % ratio) * key_heads + h / ratio;
    for (width, half) in [(32_usize, false), (128, false), (128, true)] {
        opened.kernels.set_recurrent_state_half(half);
        let (device, kernels) = (&opened.device, &opened.kernels);
        let mut numbers = Numbers(0x5eed_0300 + width as u64);
        let key_span = key_heads * width;
        let channels = 2 * key_span + value_heads * width;
        let mixed = numbers.values(tokens * channels, 0.2);
        let alpha = numbers.values(tokens * value_heads, 2.0);
        let beta = numbers.values(tokens * value_heads, 2.0);
        let dt_bias = numbers.values(value_heads, 0.5);
        let decay: Vec<f32> = numbers
            .values(value_heads, 0.5)
            .iter()
            .map(|v| -0.5 - v.abs())
            .collect();
        let state: Vec<f32> = numbers
            .values(value_heads * width * width, 0.3)
            .iter()
            .map(|v| {
                if half {
                    tenta_quant::fp16_to_f32(tenta_quant::f32_to_fp16(*v))
                } else {
                    *v
                }
            })
            .collect();
        // the tiled operands: every per-head block moved to its tiled place
        let mut tiled_mixed = mixed.clone();
        let (mut tiled_alpha, mut tiled_beta) = (alpha.clone(), beta.clone());
        let (mut tiled_bias, mut tiled_decay) = (dt_bias.clone(), decay.clone());
        let mut tiled_state = state.clone();
        for h in 0..value_heads {
            let p = place(h);
            for token in 0..tokens {
                let from = token * channels + 2 * key_span + h * width;
                let to = token * channels + 2 * key_span + p * width;
                tiled_mixed[to..to + width].copy_from_slice(&mixed[from..from + width]);
                tiled_alpha[token * value_heads + p] = alpha[token * value_heads + h];
                tiled_beta[token * value_heads + p] = beta[token * value_heads + h];
            }
            tiled_bias[p] = dt_bias[h];
            tiled_decay[p] = decay[h];
            let square = width * width;
            tiled_state[p * square..(p + 1) * square]
                .copy_from_slice(&state[h * square..(h + 1) * square]);
        }
        let state_bytes = |values: &[f32]| -> Vec<u8> {
            if half {
                values
                    .iter()
                    .flat_map(|v| tenta_quant::f32_to_fp16(*v).to_le_bytes())
                    .collect()
            } else {
                bytes(values)
            }
        };
        let run = |order: ValueHeadOrder,
                   mixed: &[f32],
                   alpha: &[f32],
                   beta: &[f32],
                   bias: &[f32],
                   decay: &[f32],
                   state: &[f32]|
         -> Vec<f32> {
            let shape = DeltaShape::new(
                tokens as u32,
                key_heads as u32,
                value_heads as u32,
                width as u32,
                1.0 / (width as f32).sqrt(),
            )
            .and_then(|shape| shape.with_order(order))
            .expect("a recurrence");
            let mixed = upload(device, &bytes(mixed));
            let alpha = upload(device, &bytes(alpha));
            let beta = upload(device, &bytes(beta));
            let bias = upload(device, &bytes(bias));
            let decay = upload(device, &bytes(decay));
            let mut state = upload(device, &state_bytes(state));
            let mut output = zeroed(device, shape.output_bytes());
            device
                .run(&[kernels
                    .gated_delta_f32(
                        shape,
                        &mixed,
                        &alpha,
                        &beta,
                        &bias,
                        &decay,
                        &mut state,
                        &mut output,
                    )
                    .expect("a recurrence")])
                .expect("ran");
            floats(&output, tokens * value_heads * width)
        };
        // the queries and keys stay where they are: only the value heads move
        let grouped = run(
            ValueHeadOrder::Grouped,
            &mixed,
            &alpha,
            &beta,
            &dt_bias,
            &decay,
            &state,
        );
        let tiled = run(
            ValueHeadOrder::Tiled,
            &tiled_mixed,
            &tiled_alpha,
            &tiled_beta,
            &tiled_bias,
            &tiled_decay,
            &tiled_state,
        );
        for token in 0..tokens {
            for h in 0..value_heads {
                let at = |head: usize| (token * value_heads + head) * width;
                assert_eq!(
                    bits(&grouped[at(h)..at(h) + width]),
                    bits(&tiled[at(place(h))..at(place(h)) + width]),
                    "width {width}, half {half}: token {token}, grouped head {h}"
                );
            }
        }
    }
}

// ---- a lone decode row's products in fewer launches ----

/// An affine plane of the resident layout (32-row groups): codes of every value, each step's header a finite scale and
/// bias a group.
fn lone_plane(numbers: &mut Numbers, plane: super::LonePlane) -> Vec<u8> {
    let mut matrix: Vec<u8> = (0..plane.weight_bytes())
        .map(|_| (numbers.next() >> 56) as u8)
        .collect();
    let pairs = 128 / plane.setting.group();
    let step = plane.setting.step_bytes();
    for at in (0..matrix.len()).step_by(step) {
        for pair in 0..pairs {
            let values = (numbers.value(0.05), numbers.value(0.5));
            crate::test_support::write_affine_pair(
                plane.setting,
                &mut matrix[at..at + step],
                pair,
                values,
            );
        }
    }
    matrix
}

/// `gemv_lone_row`'s answer for one plane: the definition the fewer launches must hold bit for bit.
fn lone_alone(
    opened: &Opened,
    plane: super::LonePlane,
    weights: &MetalBuffer,
    input: &MetalBuffer,
) -> Vec<f32> {
    let shape = crate::shape::GemvShape::new(
        BlockFormat::Affine(plane.setting),
        plane.rows,
        plane.columns,
    )
    .and_then(|shape| shape.with_group_shift(5))
    .expect("a shape");
    let mut output = zeroed(&opened.device, plane.rows as usize * 4);
    opened
        .device
        .run(&[opened
            .kernels
            .gemv_lone_row(shape, weights, input, &mut output)
            .expect("a lone row")])
        .expect("ran");
    floats(&output, plane.rows as usize)
}

/// **A lone decode row's products in fewer launches are their definitions bit for bit**: four planes over one input in
/// one launch (Qwen4-35B-A3B's recurrent mixer's shapes and a row count no whole number of groups) and one plane alone
/// (its out-projection's shape, and 384 columns over a partial group, whose lanes' last pass is half active; a NaN
/// among the activations makes every row a NaN), each row MLX's `qmv` order (`test_support::lone_qmv_oracle`, the ADR-0050 amendment of
/// 2026-12-14) and within the order's bound of the exact product, nothing written past a plane's rows; and the shared
/// expert's gate and up with `gated_silu_f32`'s activation against `gemv_lone_row` alone; under activations from 1e-3
/// to 30 of both signs, the steps' pairs `f32` and `BF16`.
///
/// **Mutation.** Let a SIMD group's lanes meet in another order, or a lane take its chunks in another order: a word
/// moves and this fails.
#[test]
#[ignore = "runs on the Metal device"]
fn a_lone_rows_products_in_fewer_launches_are_their_definitions_bit_for_bit() {
    let opened = match open() {
        Some(opened) => opened,
        None => return,
    };
    let stream = compile(&opened);
    let device = &opened.device;
    let mut numbers = Numbers(0x5eed_1a0e);
    let plane = |setting, rows, columns| super::LonePlane {
        setting,
        rows,
        columns,
    };
    // the steps' pairs `f32`, then a release's own `BF16` at the groups that keep it (the native-format rule)
    for header in [AffineScaleEncoding::F32, AffineScaleEncoding::Bf16] {
        let setting = |bits, group: usize| {
            let setting = AffineResident::new(bits, group).expect("a setting");
            if group <= 64 {
                setting.with_header(header)
            } else {
                setting
            }
        };
        for size in [1e-3_f32, 1.0, 30.0] {
            // four planes, one launch
            for (width, group, columns, rows) in [
                (8, 64, 2_048, [8_192, 4_096, 32, 101]),
                (4, 32, 1_024, [96, 33, 64, 7]),
            ] {
                let planes = rows.map(|rows| plane(setting(width, group), rows, columns));
                let matrices: Vec<Vec<u8>> = planes
                    .iter()
                    .map(|p| lone_plane(&mut numbers, *p))
                    .collect();
                let weights: Vec<MetalBuffer> =
                    matrices.iter().map(|m| upload(device, m)).collect();
                let mut values = numbers.values(columns as usize, size);
                values[0] = -0.0;
                let input = upload(device, &bytes(&values));
                let mut outputs: Vec<MetalBuffer> = planes
                    .iter()
                    .map(|p| upload(device, &vec![0xee_u8; p.rows as usize * 4]))
                    .collect();
                {
                    let [o0, o1, o2, o3] = &mut outputs[..] else {
                        unreachable!("four outputs")
                    };
                    device
                        .run(&[stream
                            .lone_rows(
                                planes,
                                [&weights[0], &weights[1], &weights[2], &weights[3]],
                                &input,
                                [o0, o1, o2, o3],
                            )
                            .expect("four planes")])
                        .expect("ran");
                }
                for (at, p) in planes.iter().enumerate() {
                    let got = floats(&outputs[at], p.rows as usize);
                    assert_eq!(
                        bits(&got),
                        bits(&crate::test_support::lone_qmv_oracle(
                            &matrices[at],
                            p.rows as usize,
                            columns as usize,
                            p.setting,
                            &values
                        )),
                        "plane {at} of {p:?} at size {size}"
                    );
                    within_the_orders_bound("four planes", &got, &matrices[at], p.setting, &values);
                }
            }
            // one plane (an out-projection of the Stream program): Qwen4-35B-A3B's, a row count no whole number of
            // groups, and 384 columns (48 chunks: the lanes' last pass over a row half active) over a partial 32-row group
            for (width, group, rows, columns) in [
                (8, 64, 2_048, 4_096),
                (4, 32, 101, 1_024),
                (8, 64, 45, 384),
                (5, 32, 45, 384),
            ] {
                let p = plane(setting(width, group), rows, columns);
                let matrix = lone_plane(&mut numbers, p);
                let weights = upload(device, &matrix);
                let values = numbers.values(columns as usize, size);
                let input = upload(device, &bytes(&values));
                let mut output = upload(device, &vec![0xee_u8; rows as usize * 4 + 64]);
                device
                    .run(&[stream
                        .lone_row(p, &weights, &input, &mut output)
                        .expect("one plane")])
                    .expect("ran");
                let all = floats(&output, rows as usize + 16);
                assert_eq!(
                    bits(&all[..rows as usize]),
                    bits(&crate::test_support::lone_qmv_oracle(
                        &matrix,
                        rows as usize,
                        columns as usize,
                        p.setting,
                        &values
                    )),
                    "one plane {p:?} at size {size}"
                );
                assert!(
                    all[rows as usize..]
                        .iter()
                        .all(|v| v.to_bits() == 0xeeee_eeee),
                    "one plane {p:?} wrote past its rows"
                );
                within_the_orders_bound(
                    "one plane",
                    &all[..rows as usize],
                    &matrix,
                    p.setting,
                    &values,
                );
                // a NaN among the activations: every row reads every column, so every row is a NaN, and the rows past
                // the plane's are untouched
                let mut poisoned = values.clone();
                poisoned[columns as usize - 7] = f32::NAN;
                let input = upload(device, &bytes(&poisoned));
                let mut output = upload(device, &vec![0xee_u8; rows as usize * 4 + 64]);
                device
                    .run(&[stream
                        .lone_row(p, &weights, &input, &mut output)
                        .expect("one plane")])
                    .expect("ran");
                let all = floats(&output, rows as usize + 16);
                assert!(
                    all[..rows as usize].iter().all(|v| v.is_nan()),
                    "one plane {p:?}: a NaN input reaches every row"
                );
                assert!(
                    all[rows as usize..]
                        .iter()
                        .all(|v| v.to_bits() == 0xeeee_eeee),
                    "one plane {p:?} wrote past its rows under a NaN"
                );
            }
            // the shared expert's gate and up with its activation
            for (width, group, rows, columns) in [(8, 128, 512, 2_048), (4, 64, 101, 1_024)] {
                let p = plane(setting(width, group), rows, columns);
                let (gate, up) = (lone_plane(&mut numbers, p), lone_plane(&mut numbers, p));
                let (gate, up) = (upload(device, &gate), upload(device, &up));
                let values = numbers.values(columns as usize, size);
                let input = upload(device, &bytes(&values));
                let mut activated = upload(device, &vec![0xee_u8; rows as usize * 4]);
                device
                    .run(&[stream
                        .lone_gated(p, (&gate, &up), &input, &mut activated)
                        .expect("the gated pair")])
                    .expect("ran");
                let (g, u) = (
                    upload(device, &bytes(&lone_alone(&opened, p, &gate, &input))),
                    upload(device, &bytes(&lone_alone(&opened, p, &up, &input))),
                );
                let mut want = zeroed(device, rows as usize * 4);
                let shape = crate::shape::ElementwiseShape::new(rows).expect("a shape");
                device
                    .run(&[opened
                        .kernels
                        .gated_silu_f32(shape, &g, &u, &mut want)
                        .expect("the activation")])
                    .expect("ran");
                assert_eq!(
                    bits(&floats(&activated, rows as usize)),
                    bits(&floats(&want, rows as usize)),
                    "the gated pair {p:?} at size {size}"
                );
            }
        }
    }
}

/// The exact product of `row` of an affine plane (the resident layout of `setting`, 32-row groups) and `x`, and the sum of
/// its terms' sizes, in `f64`.
fn exact_affine_row(weights: &[u8], setting: AffineResident, row: usize, x: &[f32]) -> (f64, f64) {
    let steps = x.len() / 128;
    let (bits, width) = (setting.bits() as usize, setting.header().width());
    let (mut value, mut size) = (0.0_f64, 0.0_f64);
    for (column, x) in x.iter().enumerate() {
        let at = (((row >> 5) * steps + column / 128) * 32 + (row & 31)) * setting.step_bytes();
        let chunk = (column % 128) / 8;
        let from = at + setting.header_bytes() + ((chunk % 2) * 8 + chunk / 2) * bits;
        let packed = weights[from..from + bits]
            .iter()
            .rev()
            .fold(0_u64, |value, byte| value << 8 | u64::from(*byte));
        let code = ((packed >> ((column % 8) * bits)) & ((1 << bits) - 1)) as f64;
        let pair = at + 2 * width * ((column % 128) / setting.group());
        let word = |at: usize| {
            f64::from(crate::test_support::affine_header_value(
                setting,
                &weights[at..at + width],
            ))
        };
        let (scale, bias) = (word(pair), word(pair + width));
        let x = f64::from(*x);
        value += (scale * code + bias) * x;
        size += (scale * code * x).abs() + (bias * x).abs();
    }
    (value, size)
}

/// **A lone order's bound**: every output row of an affine product lies within 2^-16 of the sum of its terms' sizes of
/// the exact product.
fn within_the_orders_bound(
    what: &str,
    got: &[f32],
    weights: &[u8],
    setting: AffineResident,
    x: &[f32],
) {
    for (row, got) in got.iter().enumerate() {
        let (want, size) = exact_affine_row(weights, setting, row, x);
        assert!(
            (f64::from(*got) - want).abs() <= size / 65_536.0,
            "{what}: row {row} at {got} against {want} (terms {size})"
        );
    }
}

/// **A lone row's routed gate and up at Qwen4-35B-A3B's block, timed** (diagnostic, never a gate): 256 experts of 512
/// rows over 2,048 (the release's 4-bit at group 64 with `BF16` pairs, the shared expert's 8-bit at group 128), eight a
/// row, forty launches a command buffer each over its own logits (so the launches pick different experts); prints the
/// median of 24 runs a launch and a digest of the last launch's activated rows.
#[test]
#[ignore = "a timing, not a check: run alone with --nocapture"]
#[allow(clippy::too_many_lines)]
fn lone_routed_gate_up_speed() {
    let opened = match open() {
        Some(opened) => opened,
        None => return,
    };
    let stream = compile(&opened);
    let device = &opened.device;
    let mut numbers = Numbers(0x5eed_0e8a);
    let (hidden, experts, top_k, width, shared_width, launches) = (
        2_048_usize,
        256_usize,
        8_usize,
        512_usize,
        512_usize,
        40_usize,
    );
    let shape = RoutedShape::new(1, hidden, experts, top_k, width).expect("a routed block");
    let (width_bits, group) = super::LONE_ROUTED_PAIRS[0].0;
    let (shared_bits, shared_group) = super::LONE_ROUTED_PAIRS[0].1;
    let setting = AffineResident::new(width_bits, group)
        .expect("a setting")
        .with_header(AffineScaleEncoding::Bf16);
    let shared_setting = AffineResident::new(shared_bits, shared_group).expect("a setting");
    let format = BlockFormat::Affine(setting);
    let stack = |rows, columns| {
        ExpertStack::of(&expert_plane(format, rows, columns), format).expect("a stack")
    };
    let (gate, up, down) = (
        stack(width, hidden),
        stack(width, hidden),
        stack(hidden, width),
    );
    let lone = |rows: usize, columns: usize| super::LonePlane {
        setting: shared_setting,
        rows: rows as u32,
        columns: columns as u32,
    };
    let shared = [
        lone(shared_width, hidden),
        lone(shared_width, hidden),
        lone(hidden, shared_width),
    ];
    assert!(
        stream.lone_routed_serves(shape, (gate, up, down), shared),
        "serves"
    );
    let gate_planes = upload(
        device,
        &expert_stack(&mut numbers, format, experts, width, hidden).0,
    );
    let up_planes = upload(
        device,
        &expert_stack(&mut numbers, format, experts, width, hidden).0,
    );
    let shared_bytes = shared.map(|plane| lone_plane(&mut numbers, plane));
    let shared_planes = [
        upload(device, &shared_bytes[0]),
        upload(device, &shared_bytes[1]),
    ];
    let x = upload(device, &bytes(&numbers.values(hidden, 1.0)));
    let logits: Vec<MetalBuffer> = (0..launches)
        .map(|_| upload(device, &bytes(&numbers.values(experts + 1, 4.0))))
        .collect();
    let mut outs: Vec<[MetalBuffer; 10]> = (0..launches)
        .map(|_| {
            [
                shape.slot_bytes(),
                shape.slot_bytes(),
                shape.gate_bytes(),
                shape.slot_bytes(),
                shape.slot_bytes(),
                shape.offset_bytes(),
                shape.work_bytes(),
                4,
                shape.activated_bytes(),
                shared_width * 4,
            ]
            .map(|bytes| zeroed(device, bytes))
        })
        .collect();
    let mut times = Vec::new();
    for round in 0..32 {
        let dispatches: Vec<_> = outs
            .iter_mut()
            .zip(&logits)
            .map(|(out, logits)| {
                let [
                    ids,
                    weights,
                    gates,
                    order,
                    slot_of,
                    offsets,
                    work,
                    items,
                    activated,
                    shared_activated,
                ] = out;
                stream
                    .lone_route_gate_up(
                        shape,
                        (gate, up, down),
                        shared,
                        (
                            &gate_planes,
                            &up_planes,
                            &shared_planes[0],
                            &shared_planes[1],
                        ),
                        (logits, &x),
                        (ids, weights, gates),
                        (order, slot_of, offsets, work, items),
                        (activated, shared_activated),
                    )
                    .expect("the route with the gate and up")
            })
            .collect();
        let seconds = device.run(&dispatches).expect("ran").gpu_seconds;
        if round >= 8 {
            times.push(seconds * 1e6 / launches as f64);
        }
    }
    times.sort_by(f64::total_cmp);
    let digest = bits(&floats(&outs[launches - 1][8], top_k * width))
        .into_iter()
        .fold(0xcbf2_9ce4_8422_2325_u64, |h, b| {
            (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3)
        });
    eprintln!(
        "ROUTEDGATEUP {:.2} us a launch, median of {} (diagnostic); digest {digest:016x}",
        times[times.len() / 2],
        times.len()
    );
}
/// **A lone row's `qmv` products at Qwen4-35B-A3B's shapes, timed** (diagnostic, never a gate): forty planes of each
/// shape (the recurrent in-projection 2,048 -> 12,352 and the out-projection 4,096 -> 2,048 at 8 bits, an expert's
/// 2,048 -> 512 at 4 bits; group 64, `BF16` pairs), each its own weights, one command buffer a shape; prints the median
/// of 24 runs a launch and a digest of the last plane's rows.
#[test]
#[ignore = "a timing, not a check: run alone with --nocapture"]
fn lone_row_speed() {
    let opened = match open() {
        Some(opened) => opened,
        None => return,
    };
    let stream = compile(&opened);
    let device = &opened.device;
    let mut numbers = Numbers(0x5eed_10e5);
    let layers = 40;
    for (bits_, rows, columns) in [
        (8_u32, 12_352_usize, 2_048_usize),
        (8, 2_048, 4_096),
        (4, 512, 2_048),
    ] {
        let p = super::LonePlane {
            setting: AffineResident::new(bits_, 64)
                .expect("a setting")
                .with_header(AffineScaleEncoding::Bf16),
            rows: rows as u32,
            columns: columns as u32,
        };
        let planes: Vec<MetalBuffer> = (0..layers)
            .map(|_| upload(device, &lone_plane(&mut numbers, p)))
            .collect();
        let input = upload(device, &bytes(&numbers.values(columns, 1.0)));
        let mut outputs: Vec<MetalBuffer> = (0..layers).map(|_| zeroed(device, rows * 4)).collect();
        let mut times = Vec::new();
        for round in 0..32 {
            let dispatches: Vec<_> = planes
                .iter()
                .zip(outputs.iter_mut())
                .map(|(plane, output)| {
                    stream
                        .lone_row(p, plane, &input, output)
                        .expect("a product")
                })
                .collect();
            let seconds = device.run(&dispatches).expect("ran").gpu_seconds;
            if round >= 8 {
                times.push(seconds * 1e6 / layers as f64);
            }
        }
        times.sort_by(f64::total_cmp);
        let digest = bits(&floats(&outputs[layers - 1], rows))
            .into_iter()
            .fold(0xcbf2_9ce4_8422_2325_u64, |h, b| {
                (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3)
            });
        eprintln!(
            "LONEROW {columns} -> {rows} at {bits_} bits: {:.2} us a launch, median of {} (diagnostic); digest {digest:016x}",
            times[times.len() / 2],
            times.len()
        );
    }
}
/// **The read split by branch at Qwen4-35B-A3B's shape, timed** (diagnostic, never a gate): forty layers' reads (four
/// branches of 2,048, a rank of 256 and four injects, the release's 8-bit group-64 planes with `BF16` pairs, each layer
/// its own weights and stream), the down launches alone, the up launches alone and both in layer order, each in one
/// command buffer; prints the median of 24 runs a layer and a digest of the last layer's stream and block input.
#[test]
#[ignore = "a timing, not a check: run alone with --nocapture"]
fn branch_read_speed() {
    let opened = match open() {
        Some(opened) => opened,
        None => return,
    };
    let stream = compile(&opened);
    let device = &opened.device;
    let mut numbers = Numbers(0x5eed_b4a8);
    let (hidden, branches, rank, injects, layers) =
        (2_048_usize, 4_usize, 256_usize, 4_usize, 40_usize);
    let width = hidden * branches;
    let setting = AffineResident::new(8, 64)
        .expect("a setting")
        .with_header(AffineScaleEncoding::Bf16);
    let plane = |rows: usize, columns: usize| super::LonePlane {
        setting,
        rows: rows as u32,
        columns: columns as u32,
    };
    let shape = StreamReadShape::new(1, hidden, branches, rank, injects, 1e-6).expect("a read");
    let (down, up) = (plane(rank + injects, width), plane(width, rank));
    let stride = super::StreamKernels::read_partial_stride(down);
    let downs: Vec<MetalBuffer> = (0..layers)
        .map(|_| upload(device, &lone_plane(&mut numbers, down)))
        .collect();
    let ups: Vec<MetalBuffer> = (0..layers)
        .map(|_| upload(device, &lone_plane(&mut numbers, up)))
        .collect();
    let values = numbers.values(width, 1.0);
    let read_streams: Vec<MetalBuffer> = (0..layers)
        .map(|_| upload(device, &bytes(&values)))
        .collect();
    let mut streams: Vec<MetalBuffer> = (0..layers)
        .map(|_| upload(device, &bytes(&values)))
        .collect();
    let output = upload(device, &bytes(&numbers.values(hidden, 1.0)));
    let scalars: Vec<f32> = numbers
        .values(branches, 1.0)
        .iter()
        .map(|s| 1.0 + s)
        .collect();
    let scalars = upload(device, &bytes(&scalars));
    let gain: Vec<f32> = numbers.values(width, 0.3).iter().map(|w| 1.0 + w).collect();
    let gain = upload(device, &bytes(&gain));
    let mut partials: Vec<MetalBuffer> = (0..layers)
        .map(|_| zeroed(device, branches * stride * 4))
        .collect();
    let mut inverses: Vec<MetalBuffer> =
        (0..layers).map(|_| zeroed(device, branches * 4)).collect();
    let mut mixed: Vec<MetalBuffer> = (0..layers)
        .map(|_| zeroed(device, shape.hidden_bytes()))
        .collect();
    let mut next: Vec<MetalBuffer> = (0..layers)
        .map(|_| zeroed(device, shape.scalar_bytes()))
        .collect();
    let median = |mut times: Vec<f64>| {
        times.sort_by(f64::total_cmp);
        times[times.len() / 2]
    };
    let (mut down_times, mut up_times, mut both_times) = (Vec::new(), Vec::new(), Vec::new());
    for round in 0..32 {
        let dispatches: Vec<_> = (0..layers)
            .zip(partials.iter_mut().zip(inverses.iter_mut()))
            .map(|(l, (part, inverse))| {
                stream
                    .read_down(
                        shape,
                        down,
                        true,
                        (&read_streams[l], &output, &scalars, &gain),
                        &downs[l],
                        (part, inverse),
                    )
                    .expect("a down")
            })
            .collect();
        let down_seconds = device.run(&dispatches).expect("ran").gpu_seconds;
        let dispatches: Vec<_> = (0..layers)
            .zip(
                streams
                    .iter_mut()
                    .zip(mixed.iter_mut().zip(next.iter_mut())),
            )
            .map(|(l, (stream_l, (mixed_l, next_l)))| {
                stream
                    .read_up(
                        shape,
                        (down, up),
                        true,
                        (&output, &scalars, &gain, &partials[l], &inverses[l]),
                        &ups[l],
                        (stream_l, mixed_l, next_l),
                    )
                    .expect("an up")
            })
            .collect();
        let up_seconds = device.run(&dispatches).expect("ran").gpu_seconds;
        if round >= 8 {
            down_times.push(down_seconds * 1e6 / layers as f64);
            up_times.push(up_seconds * 1e6 / layers as f64);
            both_times.push((down_seconds + up_seconds) * 1e6 / layers as f64);
        }
        // the streams back to the layer's input, so every round reads the same values
        for stream_l in &mut streams {
            stream_l.as_bytes_mut().copy_from_slice(&bytes(&values));
        }
    }
    let digest = bits(&floats(&streams[layers - 1], width))
        .into_iter()
        .chain(bits(&floats(&mixed[layers - 1], hidden)))
        .fold(0xcbf2_9ce4_8422_2325_u64, |h, b| {
            (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3)
        });
    eprintln!(
        "BRANCHREAD down {:.2} us, up {:.2} us, both {:.2} us a layer, median of {} (diagnostic); digest {digest:016x}",
        median(down_times),
        median(up_times),
        median(both_times),
        24
    );
}

/// **A lone decode row's gated residual read split by branch is its definition bit for bit** (the ADR-0050 amendment of
/// 2026-12-12): `stream_read_down_by_branch_affine` then `stream_read_up_by_branch_affine` against the write and its norm
/// (or the plain norm) on the device, the `[down | inject]` product as `test_support::branch_read_down_oracle` defines
/// it, the mix's scalars on the device, the `up` product as `test_support::branch_read_up_oracle` defines it and the
/// mixed read on the device: the stream, the block input and the next write's scalars bit for bit, at Qwen4-35B-A3B's
/// read (four branches of 2,048, a rank of 256: a layer's read with and without the write before it and the final
/// mixer's) and at three branches of 512 over a rank of 128, under streams from 1e-2 to 30, the steps' pairs `f32` and
/// `BF16`. Each `[down | inject]` and `up` output lies within 2^-16 of the sum of its terms' sizes of the exact product
/// (the order's bound), and a place short of the branch sums reads in five launches. A plane of group 128 with `BF16`
/// pairs (a header no pipeline reads: the plan keeps a half header only at groups of at most 64) and a shape past what
/// the launches hold (a branch past 4,096 columns, a rank past 256, five branches) read in five launches, and either
/// launch refuses them by name.
///
/// **Mutation.** Meet the branch sums in another order, or let a lane take its chunks in blocks of 16: a word moves and
/// this fails.
#[test]
#[ignore = "runs on the Metal device"]
#[allow(clippy::too_many_lines)]
fn a_lone_rows_read_split_by_branch_is_its_definition_bit_for_bit() {
    let opened = match open() {
        Some(opened) => opened,
        None => return,
    };
    let stream = compile(&opened);
    let device = &opened.device;
    let mut numbers = Numbers(0x5eed_b4a7);
    let plane = |setting, rows: usize, columns: usize| super::LonePlane {
        setting,
        rows: rows as u32,
        columns: columns as u32,
    };
    let near = within_the_orders_bound;
    for (hidden, branches, rank) in [(2_048_usize, 4_usize, 256_usize), (512, 3, 128)] {
        let width = hidden * branches;
        for (header, (down_bits, down_group), (up_bits, up_group)) in [
            (AffineScaleEncoding::Bf16, (8, 64), (8, 64)),
            (AffineScaleEncoding::F32, (8, 64), (8, 128)),
            (AffineScaleEncoding::Bf16, (4, 32), (6, 64)),
            (AffineScaleEncoding::F32, (5, 32), (3, 64)),
        ] {
            let setting = |bits, group: usize| {
                let setting = AffineResident::new(bits, group).expect("a setting");
                if group <= 64 {
                    setting.with_header(header)
                } else {
                    setting
                }
            };
            for size in [1e-2_f32, 1.0, 30.0] {
                for (injects, write) in [(branches, true), (branches, false), (0, true)] {
                    let shape = StreamReadShape::new(1, hidden, branches, rank, injects, 1e-6)
                        .expect("a read");
                    let (down_setting, up_setting) =
                        (setting(down_bits, down_group), setting(up_bits, up_group));
                    let down = plane(down_setting, rank + injects, width);
                    let up = plane(up_setting, width, rank);
                    let stride = super::StreamKernels::read_partial_stride(down);
                    let room = super::ReadRoom {
                        partials: branches * stride * 4,
                        inverses: branches * 4,
                        scalars: branches.max(injects) * 4,
                    };
                    assert!(
                        stream.read_serves(shape, (down, up), room),
                        "{down:?} and {up:?} serve"
                    );
                    assert!(
                        !stream.read_serves(
                            shape,
                            (down, up),
                            super::ReadRoom {
                                partials: room.partials - 4,
                                ..room
                            }
                        ),
                        "a place short of the branch sums"
                    );
                    let down_weights = lone_plane(&mut numbers, down);
                    let up_weights = lone_plane(&mut numbers, up);
                    let (down_buffer, up_buffer) =
                        (upload(device, &down_weights), upload(device, &up_weights));
                    let mut values = numbers.values(width, size);
                    values[3] = -0.0;
                    let output = upload(device, &bytes(&numbers.values(hidden, size)));
                    let scalars: Vec<f32> = numbers
                        .values(branches, 1.0)
                        .iter()
                        .map(|s| 1.0 + s)
                        .collect();
                    let scalars = upload(device, &bytes(&scalars));
                    let gain: Vec<f32> =
                        numbers.values(width, 0.3).iter().map(|w| 1.0 + w).collect();
                    let gain = upload(device, &bytes(&gain));
                    // the definition: the device's norm, the host's products, the device's mix
                    let mut want_stream = upload(device, &bytes(&values));
                    let mut normed = zeroed(device, shape.stream_bytes());
                    device
                        .run(&[if write {
                            stream
                                .stream_write_norm(
                                    shape,
                                    &mut want_stream,
                                    &output,
                                    &scalars,
                                    &gain,
                                    &mut normed,
                                    None::<&mut MetalBuffer>,
                                )
                                .expect("a write")
                        } else {
                            stream
                                .stream_norm(
                                    shape,
                                    &want_stream,
                                    &gain,
                                    &mut normed,
                                    None::<&mut MetalBuffer>,
                                )
                                .expect("a norm")
                        }])
                        .expect("ran");
                    let normed_row = floats(&normed, width);
                    let di = crate::test_support::branch_read_down_oracle(
                        &down_weights,
                        rank + injects,
                        (branches, hidden),
                        down_setting,
                        &normed_row,
                    );
                    near(
                        "the [down | inject] product",
                        &di,
                        &down_weights,
                        down_setting,
                        &normed_row,
                    );
                    let di_buffer = upload(device, &bytes(&di));
                    let mut low = zeroed(device, shape.low_bytes());
                    let mut want_scalars = upload(device, &vec![0xee_u8; shape.scalar_bytes()]);
                    device
                        .run(&[stream
                            .stream_mix_scalars(
                                shape,
                                &di_buffer,
                                (&mut low, false),
                                &mut want_scalars,
                            )
                            .expect("the mix scalars")])
                        .expect("ran");
                    let low_row = floats(&low, rank);
                    let u = crate::test_support::branch_read_up_oracle(
                        &up_weights,
                        width,
                        rank,
                        up_setting,
                        &low_row,
                    );
                    near("the up product", &u, &up_weights, up_setting, &low_row);
                    let u = upload(device, &bytes(&u));
                    let mut want_mixed = zeroed(device, shape.hidden_bytes());
                    device
                        .run(&[stream
                            .stream_mix_read(
                                shape,
                                &u,
                                &normed,
                                &mut want_mixed,
                                None::<&mut MetalBuffer>,
                            )
                            .expect("the mixed read")])
                        .expect("ran");
                    // the two launches
                    let mut two_stream = upload(device, &bytes(&values));
                    let mut partials = upload(device, &vec![0xee_u8; branches * stride * 4]);
                    let mut inverses = upload(device, &vec![0xee_u8; branches * 4]);
                    let mut two_mixed = upload(device, &vec![0xee_u8; shape.hidden_bytes()]);
                    let mut two_scalars = upload(device, &vec![0xee_u8; shape.scalar_bytes()]);
                    device
                        .run(&[stream
                            .read_down(
                                shape,
                                down,
                                write,
                                (&two_stream, &output, &scalars, &gain),
                                &down_buffer,
                                (&mut partials, &mut inverses),
                            )
                            .expect("the read's first launch")])
                        .expect("ran");
                    device
                        .run(&[stream
                            .read_up(
                                shape,
                                (down, up),
                                write,
                                (&output, &scalars, &gain, &partials, &inverses),
                                &up_buffer,
                                (&mut two_stream, &mut two_mixed, &mut two_scalars),
                            )
                            .expect("the read's second launch")])
                        .expect("ran");
                    let what = format!(
                        "{hidden} x {branches} over {rank}, {down:?} and {up:?}, size {size}, injects {injects}, \
                         write {write}"
                    );
                    assert_eq!(
                        bits(&floats(&two_stream, width)),
                        bits(&floats(&want_stream, width)),
                        "{what}: the stream"
                    );
                    assert_eq!(
                        bits(&floats(&two_mixed, hidden)),
                        bits(&floats(&want_mixed, hidden)),
                        "{what}: the block input"
                    );
                    assert_eq!(
                        bits(&floats(&two_scalars, injects)),
                        bits(&floats(&want_scalars, injects)),
                        "{what}: the next write's scalars"
                    );
                    assert!(
                        floats(&want_mixed, hidden)
                            .iter()
                            .all(|value| value.is_finite()),
                        "{what}: a row of numbers"
                    );
                }
            }
        }
    }
    // what the launches do not hold reads in five launches, and either launch refuses it by name
    let room = super::ReadRoom {
        partials: 1 << 24,
        inverses: 1 << 10,
        scalars: 1 << 10,
    };
    let release = AffineResident::new(8, 64)
        .expect("a setting")
        .with_header(AffineScaleEncoding::Bf16);
    let half_at_128 = AffineResident::new(8, 128)
        .expect("a setting")
        .with_header(AffineScaleEncoding::Bf16);
    for (hidden, branches, rank, setting) in [
        (2_048_usize, 4_usize, 256_usize, half_at_128),
        (8_192, 1, 256, release),
        (512, 2, 384, release),
        (1_024, 5, 256, release),
    ] {
        let shape =
            StreamReadShape::new(1, hidden, branches, rank, branches, 1e-6).expect("a read");
        let width = hidden * branches;
        let (down, up) = (
            plane(setting, rank + branches, width),
            plane(setting, width, rank),
        );
        let what = format!("{branches} branches of {hidden} over {rank}, {setting:?}");
        assert!(
            !stream.read_serves(shape, (down, up), room),
            "{what}: read in five launches"
        );
        let stride = super::StreamKernels::read_partial_stride(down);
        let buffer = |bytes: usize| zeroed(device, bytes);
        let (stream_buffer, output, scalars, gain) = (
            buffer(shape.stream_bytes()),
            buffer(shape.hidden_bytes()),
            buffer(shape.write_scalar_bytes()),
            buffer(shape.gain_bytes()),
        );
        let (down_weights, up_weights) = (buffer(down.weight_bytes()), buffer(up.weight_bytes()));
        let (mut partials, mut inverses) = (buffer(branches * stride * 4), buffer(branches * 4));
        assert!(
            stream
                .read_down(
                    shape,
                    down,
                    true,
                    (&stream_buffer, &output, &scalars, &gain),
                    &down_weights,
                    (&mut partials, &mut inverses),
                )
                .is_err(),
            "{what}: the first launch refuses it"
        );
        let (mut stream_out, mut mixed, mut next) = (
            buffer(shape.stream_bytes()),
            buffer(shape.hidden_bytes()),
            buffer(shape.scalar_bytes()),
        );
        assert!(
            stream
                .read_up(
                    shape,
                    (down, up),
                    true,
                    (&output, &scalars, &gain, &partials, &inverses),
                    &up_weights,
                    (&mut stream_out, &mut mixed, &mut next),
                )
                .is_err(),
            "{what}: the second launch refuses it"
        );
    }
}

/// **A lone decode row's recurrent mixer in two launches is its launches' words**: `stream_lone_rows_conv_affine` against
/// `stream_lone_rows_affine` then `causal_conv_silu_f32` (the convolution's window and the other three products), and
/// `stream_gdn_step_h16` and `stream_gdn_step_f32` against `l2_norm_f32`, the parts kernel (`gated_delta_w128_h16_parts`,
/// `gated_delta_w128_f32_parts`) and `stream_norm_gate_f32` (the state, half and `f32`, and the gated norm), at
/// Qwen4-35B-A3B's shape (16 key heads, 32 value heads, grouped, 8-bit at group 64 with `f32`
/// pairs) and at a small tiled one (2 and 4 heads, 4-bit at group 32 with `BF16` pairs), inputs of every size.
#[test]
#[ignore = "runs on the Metal device"]
#[allow(clippy::too_many_lines)]
fn a_lone_rows_recurrent_mixer_in_two_launches_is_its_launches_words() {
    let mut opened = match open() {
        Some(opened) => opened,
        None => return,
    };
    let stream = compile(&opened);
    let mut numbers = Numbers(0x5eed_6d17);
    let (hidden, width, taps, epsilon) = (2_048_usize, 128_usize, 4_u32, 1e-6_f32);
    for half in [true, false] {
        opened.kernels.set_recurrent_state_half(half);
        let (device, kernels) = (&opened.device, &opened.kernels);
        for (key_heads, value_heads, order, (plane_bits, group, header)) in [
            (
                16_usize,
                32_usize,
                ValueHeadOrder::Grouped,
                (8_u32, 64_usize, AffineScaleEncoding::F32),
            ),
            (
                2,
                4,
                ValueHeadOrder::Tiled,
                (4, 32, AffineScaleEncoding::Bf16),
            ),
        ] {
            let setting = AffineResident::new(plane_bits, group)
                .expect("a setting")
                .with_header(header);
            let key_span = key_heads * width;
            let channels = 2 * key_span + value_heads * width;
            let inner = value_heads * width;
            let rows = [channels, inner, value_heads, value_heads];
            let planes = rows.map(|rows| super::LonePlane {
                setting,
                rows: rows as u32,
                columns: hidden as u32,
            });
            assert!(
                stream.recurrent_two_launches_serve(kernels, &planes, taps),
                "{setting:?} serves"
            );
            let weights: Vec<MetalBuffer> = planes
                .iter()
                .map(|p| upload(device, &lone_plane(&mut numbers, *p)))
                .collect();
            let delta = DeltaShape::new(
                1,
                key_heads as u32,
                value_heads as u32,
                width as u32,
                (width as f32).sqrt().recip(),
            )
            .and_then(|shape| shape.with_order(order))
            .expect("a delta rule");
            for size in [0.05_f32, 1.0, 8.0] {
                let mut values = numbers.values(hidden, size);
                values[0] = -0.0;
                let input = upload(device, &bytes(&values));
                let conv_weight = upload(
                    device,
                    &bytes(&numbers.values(channels * taps as usize, 0.5)),
                );
                let history = bytes(&numbers.values(channels * (taps as usize - 1), size));
                let state_values = numbers.values(value_heads * width * width, 0.3);
                let state: Vec<u8> = if half {
                    state_values
                        .iter()
                        .flat_map(|value| tenta_quant::f32_to_fp16(*value).to_le_bytes())
                        .collect()
                } else {
                    bytes(&state_values)
                };
                let dt_bias = upload(device, &bytes(&numbers.values(value_heads, 0.5)));
                let decay_scale: Vec<f32> = numbers
                    .values(value_heads, 1.0)
                    .iter()
                    .map(|a| -a.abs().exp())
                    .collect();
                let decay_scale = upload(device, &bytes(&decay_scale));
                let norm_weight: Vec<f32> =
                    numbers.values(width, 0.3).iter().map(|w| 1.0 + w).collect();
                let norm_weight = upload(device, &bytes(&norm_weight));
                let fresh = |count: usize| upload(device, &vec![0xee_u8; count * 4]);
                // the launches one by one
                let mut apart: Vec<MetalBuffer> = rows.iter().map(|rows| fresh(*rows)).collect();
                {
                    let [o0, o1, o2, o3] = &mut apart[..] else {
                        unreachable!("four outputs")
                    };
                    device
                        .run(&[stream
                            .lone_rows(
                                planes,
                                [&weights[0], &weights[1], &weights[2], &weights[3]],
                                &input,
                                [o0, o1, o2, o3],
                            )
                            .expect("four planes")])
                        .expect("ran");
                }
                let mut apart_history = upload(device, &history);
                let mut convolved = fresh(channels);
                device
                    .run(&[kernels
                        .causal_conv_silu_f32(
                            crate::shape::ConvShape::new(1, channels as u32, taps)
                                .expect("a convolution"),
                            &apart[0],
                            &conv_weight,
                            &mut apart_history,
                            &mut convolved,
                        )
                        .expect("the convolution")])
                    .expect("ran");
                let l2 =
                    crate::shape::L2NormShape::new(2 * key_heads as u32, width as u32, epsilon)
                        .and_then(|shape| shape.grouped(2 * key_heads as u32, channels as u32))
                        .expect("the norms");
                device
                    .run(&[kernels.l2_norm_f32(l2, &mut convolved).expect("the norms")])
                    .expect("ran");
                let mut apart_state = upload(device, &state);
                let mut delta_out = fresh(inner);
                device
                    .run(&[kernels
                        .gated_delta_parts(
                            delta,
                            &convolved,
                            &apart[2],
                            &apart[3],
                            &dt_bias,
                            &decay_scale,
                            &mut apart_state,
                            &mut delta_out,
                        )
                        .expect("the delta rule")])
                    .expect("ran");
                let mut apart_attended = fresh(inner);
                device
                    .run(&[stream
                        .norm_gate(
                            RmsNormShape::new(value_heads as u32, width as u32, epsilon)
                                .expect("a norm"),
                            GateShape::new(1, inner as u32, inner as u32).expect("a gate"),
                            (&delta_out, &norm_weight, &apart[1]),
                            &mut apart_attended,
                            None::<&mut MetalBuffer>,
                        )
                        .expect("the norm and gate")])
                    .expect("ran");
                // the two
                let mut together: Vec<MetalBuffer> = rows.iter().map(|rows| fresh(*rows)).collect();
                let mut together_history = upload(device, &history);
                {
                    let [o0, o1, o2, o3] = &mut together[..] else {
                        unreachable!("four outputs")
                    };
                    device
                        .run(&[stream
                            .lone_rows_conv(
                                planes,
                                [&weights[0], &weights[1], &weights[2], &weights[3]],
                                &input,
                                [o0, o1, o2, o3],
                                (&conv_weight, taps),
                                &mut together_history,
                            )
                            .expect("four planes with the convolution")])
                        .expect("ran");
                }
                let mut together_state = upload(device, &state);
                let mut together_attended = fresh(inner);
                device
                    .run(&[stream
                        .gdn_step(
                            kernels,
                            delta,
                            (epsilon, epsilon),
                            (
                                &together[0],
                                &together[2],
                                &together[3],
                                &dt_bias,
                                &decay_scale,
                            ),
                            &mut together_state,
                            (&norm_weight, &together[1]),
                            &mut together_attended,
                        )
                        .expect("the step")])
                    .expect("ran");
                let case =
                    format!("half state {half}, {key_heads} key heads, {setting:?}, size {size}");
                for at in 1..4 {
                    assert_eq!(
                        bits(&floats(&together[at], rows[at])),
                        bits(&floats(&apart[at], rows[at])),
                        "{case}: product {at}"
                    );
                }
                assert_eq!(
                    bits(&floats(&together_history, channels * (taps as usize - 1))),
                    bits(&floats(&apart_history, channels * (taps as usize - 1))),
                    "{case}: the convolution's window"
                );
                assert_eq!(
                    together_state.as_bytes()[..state.len()],
                    apart_state.as_bytes()[..state.len()],
                    "{case}: the state"
                );
                let attended = floats(&apart_attended, inner);
                assert!(
                    attended.iter().all(|value| value.is_finite()),
                    "{case}: a row of numbers"
                );
                assert_eq!(
                    bits(&floats(&together_attended, inner)),
                    bits(&attended),
                    "{case}: the gated norm"
                );
            }
        }
    }
}

/// **Diagnostic: a lone decode row's recurrent mixer from the convolved row, its device time** (ignored, prints
/// `GDN-STEP`): at Qwen4-35B-A3B's shape (16 key and 32 value heads of 128, grouped), the state in half and in `f32`,
/// the three launches (`l2_norm_f32`, the delta rule's one-row kernel, `stream_norm_gate_f32`) against the one
/// (`stream_gdn_step_*`) where it serves the state. Each figure the best of 300 runs.
#[test]
#[ignore = "a timing, not a check: run alone with --nocapture"]
fn lone_recurrent_mixer_speed() {
    let mut opened = match open() {
        Some(opened) => opened,
        None => return,
    };
    let mut numbers = Numbers(0x5eed_6d18);
    let (key_heads, value_heads, width, epsilon) = (16_usize, 32_usize, 128_usize, 1e-6_f32);
    let key_span = key_heads * width;
    let channels = 2 * key_span + value_heads * width;
    let inner = value_heads * width;
    for half in [true, false] {
        opened.kernels.set_recurrent_state_half(half);
        let stream = compile(&opened);
        let (device, kernels) = (&opened.device, &opened.kernels);
        let delta = DeltaShape::new(
            1,
            key_heads as u32,
            value_heads as u32,
            width as u32,
            (width as f32).sqrt().recip(),
        )
        .and_then(|shape| shape.with_order(ValueHeadOrder::Grouped))
        .expect("a delta rule");
        let convolved = upload(device, &bytes(&numbers.values(channels, 1.0)));
        let alpha = upload(device, &bytes(&numbers.values(value_heads, 1.0)));
        let beta = upload(device, &bytes(&numbers.values(value_heads, 1.0)));
        let gate = upload(device, &bytes(&numbers.values(inner, 1.0)));
        let dt_bias = upload(device, &bytes(&numbers.values(value_heads, 0.5)));
        let decay_scale: Vec<f32> = numbers
            .values(value_heads, 1.0)
            .iter()
            .map(|a| -a.abs().exp())
            .collect();
        let decay_scale = upload(device, &bytes(&decay_scale));
        let norm_weight = upload(device, &bytes(&numbers.values(width, 0.3)));
        let state_values = numbers.values(value_heads * width * width, 0.3);
        let state: Vec<u8> = if half {
            state_values
                .iter()
                .flat_map(|value| tenta_quant::f32_to_fp16(*value).to_le_bytes())
                .collect()
        } else {
            bytes(&state_values)
        };
        let mut state = upload(device, &state);
        let mut normed = upload(device, &bytes(&numbers.values(channels, 1.0)));
        let mut delta_out = upload(device, &vec![0_u8; inner * 4]);
        let mut attended = upload(device, &vec![0_u8; inner * 4]);
        let l2 = crate::shape::L2NormShape::new(2 * key_heads as u32, width as u32, epsilon)
            .and_then(|shape| shape.grouped(2 * key_heads as u32, channels as u32))
            .expect("the norms");
        let name = if half { "half" } else { "f32" };
        let mut best = f64::MAX;
        for _ in 0..300 {
            // three runs, their device times summed (a dispatch reads what the one before wrote)
            let mut seconds = device
                .run(&[kernels.l2_norm_f32(l2, &mut normed).expect("the norms")])
                .expect("ran")
                .gpu_seconds;
            seconds += device
                .run(&[kernels
                    .gated_delta_f32(
                        delta,
                        &normed,
                        &alpha,
                        &beta,
                        &dt_bias,
                        &decay_scale,
                        &mut state,
                        &mut delta_out,
                    )
                    .expect("the delta rule")])
                .expect("ran")
                .gpu_seconds;
            seconds += device
                .run(&[stream
                    .norm_gate(
                        RmsNormShape::new(value_heads as u32, width as u32, epsilon)
                            .expect("a norm"),
                        GateShape::new(1, inner as u32, inner as u32).expect("a gate"),
                        (&delta_out, &norm_weight, &gate),
                        &mut attended,
                        None::<&mut MetalBuffer>,
                    )
                    .expect("the norm and gate")])
                .expect("ran")
                .gpu_seconds;
            best = best.min(seconds);
        }
        eprintln!("GDN-STEP state={name} three launches: {:.1} us", best * 1e6);
        if !stream.gdn_step_serves(kernels) {
            eprintln!("GDN-STEP state={name} one launch: not served");
            continue;
        }
        let mut best = f64::MAX;
        for _ in 0..300 {
            let report = device
                .run(&[stream
                    .gdn_step(
                        kernels,
                        delta,
                        (epsilon, epsilon),
                        (&convolved, &alpha, &beta, &dt_bias, &decay_scale),
                        &mut state,
                        (&norm_weight, &gate),
                        &mut attended,
                    )
                    .expect("the step")])
                .expect("ran");
            best = best.min(report.gpu_seconds);
        }
        eprintln!("GDN-STEP state={name} one launch: {:.1} us", best * 1e6);
    }
}

/// Every setting of an MLX affine plane: a width and a group, and a header its group keeps.
fn every_affine_setting() -> impl Iterator<Item = (u32, usize, AffineScaleEncoding)> {
    [2_u32, 3, 4, 5, 6, 8].into_iter().flat_map(|bits| {
        [32_usize, 64, 128].into_iter().flat_map(move |group| {
            [AffineScaleEncoding::F32, AffineScaleEncoding::Bf16]
                .into_iter()
                .filter(move |header| group <= 64 || *header == AffineScaleEncoding::F32)
                .map(move |header| (bits, group, header))
        })
    })
}

/// **A pass of one row's routed block in three launches is its launches' words**: `stream_route_gate_up_one_row_affine`
/// against `stream_route_order_one_row` then `stream_expert_gate_up_affine` (the route's every word and the
/// activated rows), and `stream_down_combine_one_row_affine` against `stream_expert_down_affine` then
/// `stream_combine_f32` (the block's output), at Qwen4-35B-A3B's expert shape (2,048 by 512, eight ranks) over sixteen
/// experts, 4-bit at group 64 with `f32` pairs and 8-bit at group 32 with `BF16` ones, and their twins over the codes
/// (`stream_codes_*`) at every width, group and header, under logits of every size, ties,
/// infinities and a NaN, activations of both signs.
#[test]
#[ignore = "runs on the Metal device"]
#[allow(clippy::too_many_lines)]
fn a_one_rows_routed_block_in_three_launches_is_its_launches_words() {
    let opened = match open() {
        Some(opened) => opened,
        None => return,
    };
    let stream = compile(&opened);
    let device = &opened.device;
    let mut numbers = Numbers(0x5eed_0a0e);
    let (hidden, experts, top_k, width) = (2_048_usize, 16_usize, 8_usize, 512_usize);
    let shape = RoutedShape::new(1, hidden, experts, top_k, width).expect("a routed block");
    let lanes = [
        (4_u32, 64_usize, AffineScaleEncoding::F32),
        (8, 32, AffineScaleEncoding::Bf16),
    ]
    .map(|(width_bits, group, header)| (width_bits, group, header, ExpertRoad::Lanes));
    let codes = every_affine_setting()
        .filter(|_| opened.kernels.hand_layout())
        .map(|(width_bits, group, header)| (width_bits, group, header, ExpertRoad::Codes));
    for (width_bits, group, header, road) in lanes.into_iter().chain(codes) {
        let setting = AffineResident::new(width_bits, group)
            .expect("a setting")
            .with_header(header);
        let format = BlockFormat::Affine(setting);
        let stack = |rows, columns| {
            ExpertStack::of(&expert_plane(format, rows, columns), format).expect("a stack")
        };
        let (gate, up, down) = (
            stack(width, hidden),
            stack(width, hidden),
            stack(hidden, width),
        );
        assert!(
            stream.routed_one_row_serves(shape, road, (gate, up, down)),
            "{format:?} on {road:?} serves"
        );
        let gate_planes = upload(
            device,
            &expert_stack(&mut numbers, format, experts, width, hidden).0,
        );
        let up_planes = upload(
            device,
            &expert_stack(&mut numbers, format, experts, width, hidden).0,
        );
        let down_planes = upload(
            device,
            &expert_stack(&mut numbers, format, experts, hidden, width).0,
        );
        for case in 0..5 {
            let mut logits = numbers.values(experts + 1, [0.01, 1.0, 30.0, 3.0, 3.0][case]);
            match case {
                3 => logits.iter_mut().step_by(3).for_each(|value| *value = 0.25),
                4 => {
                    logits[1] = f32::INFINITY;
                    logits[experts / 3] = f32::NAN;
                }
                _ => {}
            }
            let logits = upload(device, &bytes(&logits));
            let mut values = numbers.values(hidden, [0.5, 2.0, 8.0, 1.0, 1.0][case]);
            values[0] = -0.0;
            let x = upload(device, &bytes(&values));
            let shared = upload(device, &bytes(&numbers.values(hidden, 1.0)));
            let outputs = || {
                [
                    shape.slot_bytes(),
                    shape.slot_bytes(),
                    shape.gate_bytes(),
                    shape.slot_bytes(),
                    shape.slot_bytes(),
                    shape.offset_bytes(),
                    shape.work_bytes(),
                    4,
                    shape.activated_bytes(),
                ]
                .map(|bytes| upload(device, &vec![0xee_u8; bytes]))
            };
            // the launches one by one
            let [
                mut ids,
                mut weights,
                mut gates,
                mut order,
                mut slot_of,
                mut offsets,
                mut work,
                mut items,
                mut activated,
            ] = outputs();
            device
                .run(&[stream
                    .route_order_one_row(
                        shape,
                        &logits,
                        (&mut ids, &mut weights, &mut gates),
                        &mut order,
                        &mut slot_of,
                        &mut offsets,
                        &mut work,
                        &mut items,
                    )
                    .expect("the route and order")])
                .expect("ran");
            device
                .run(&[stream
                    .gate_up(
                        shape,
                        road,
                        gate,
                        up,
                        &gate_planes,
                        &up_planes,
                        &x,
                        &order,
                        &work,
                        &items,
                        &mut activated,
                    )
                    .expect("the gate and up")])
                .expect("ran");
            let mut expert_outputs = zeroed(device, shape.output_bytes());
            device
                .run(&[stream
                    .down(
                        shape,
                        road,
                        down,
                        &down_planes,
                        &activated,
                        &work,
                        &items,
                        &mut expert_outputs,
                    )
                    .expect("the down")])
                .expect("ran");
            let mut combined = upload(device, &vec![0xee_u8; shape.hidden_bytes()]);
            device
                .run(&[stream
                    .combine(
                        shape,
                        &expert_outputs,
                        &slot_of,
                        &weights,
                        &shared,
                        &gates,
                        &mut combined,
                    )
                    .expect("the combine")])
                .expect("ran");
            let apart = [
                ids, weights, gates, order, slot_of, offsets, work, items, activated,
            ];
            // the three
            let [
                mut ids,
                mut weights,
                mut gates,
                mut order,
                mut slot_of,
                mut offsets,
                mut work,
                mut items,
                mut activated,
            ] = outputs();
            device
                .run(&[stream
                    .route_gate_up_one_row(
                        shape,
                        road,
                        (gate, up),
                        (&gate_planes, &up_planes),
                        (&logits, &x),
                        (&mut ids, &mut weights, &mut gates),
                        (
                            &mut order,
                            &mut slot_of,
                            &mut offsets,
                            &mut work,
                            &mut items,
                        ),
                        &mut activated,
                    )
                    .expect("the route with the gate and up")])
                .expect("ran");
            let mut fused = upload(device, &vec![0xee_u8; shape.hidden_bytes()]);
            device
                .run(&[stream
                    .down_combine_one_row(
                        shape,
                        road,
                        down,
                        &down_planes,
                        (&activated, &ids, &weights, &shared, &gates),
                        &mut fused,
                    )
                    .expect("the down with the combine")])
                .expect("ran");
            let together = [
                ids, weights, gates, order, slot_of, offsets, work, items, activated,
            ];
            let used = [
                top_k,
                top_k,
                1,
                top_k,
                top_k,
                experts + 1,
                3 * top_k,
                1,
                match road {
                    ExpertRoad::Lanes => top_k * width,
                    ExpertRoad::Codes => top_k * width / 2,
                },
            ];
            for (at, (one, other)) in apart.iter().zip(&together).enumerate() {
                assert_eq!(
                    words(one, used[at]),
                    words(other, used[at]),
                    "{format:?} on {road:?} case {case}: word set {at} of the route and the activated rows"
                );
            }
            assert_eq!(
                bits(&floats(&fused, hidden)),
                bits(&floats(&combined, hidden)),
                "{format:?} on {road:?} case {case}: the block's output"
            );
            assert!(
                floats(&combined, hidden)
                    .iter()
                    .all(|value| !value.is_nan())
                    || case == 4,
                "{format:?} on {road:?} case {case}: a row of numbers"
            );
        }
    }
}

/// **A lone decode row's routed block in MLX's `qmv` order is its definition bit for bit** (the ADR-0050 amendment of
/// 2026-12-12, decision 3): `stream_lone_route_logits_f32`, `stream_lone_route_gate_up_affine` and
/// `stream_lone_down_combine_affine` against the definition:
/// - the logits `test_support::lone_route_logits_oracle`'s;
/// - the route's words `stream_route_order_one_row`'s over those logits;
/// - each rank's and the shared expert's gate and up products `test_support::lone_qmv_oracle`'s, activated on the device
///   (a rank's `g · sigmoid(g)` as `stream_mix_scalars_f32` writes it over one branch, times `u`; the shared expert's
///   `gated_silu_f32`);
/// - each down product `lone_qmv_oracle`'s over the launch's activated rows, and the combine `stream_combine_f32`'s sums
///   (products and additions alone, so the host's).
///
/// At Qwen4-35B-A3B's block (hidden 2,048, experts of 512 rows, a shared expert of 512, eight ranks of 16 experts) and a
/// small one (hidden 512, experts of 128, a shared expert of 256, two ranks of eight), every pair of `LONE_ROUTED_PAIRS`
/// (the release's 4-bit at group 64 with `BF16` pairs beside the 8-bit shared expert at group 128 with `f32` pairs first,
/// then each width and group with the headers its group keeps), activations from 1e-2 to 8 with a negative zero. Each
/// product output lies within 2^-16 of the sum of its terms' sizes of the exact product. The route's words are also the
/// one-row route's over logits of ties, of NaN and infinities (the shared gate's logit among them) and of infinities alone,
/// eight distinct experts each, and every rank's activated rows there are its chosen expert's.
///
/// **Mutation.** Let a lane take its chunks in another order, meet the lanes by another tree, or fold the router's columns
/// eight a lane: a word moves and this fails.
#[test]
#[ignore = "runs on the Metal device"]
#[allow(clippy::too_many_lines)]
fn a_lone_rows_routed_block_in_mlx_qmv_order_is_its_definition_bit_for_bit() {
    let opened = match open() {
        Some(opened) => opened,
        None => return,
    };
    let stream = compile(&opened);
    let device = &opened.device;
    let mut numbers = Numbers(0x5eed_9a17);
    let headers = [
        AffineScaleEncoding::Bf16,
        AffineScaleEncoding::F32,
        AffineScaleEncoding::F16,
    ];
    let with = |bits: u32, group: usize, header| {
        let setting = AffineResident::new(bits, group).expect("a setting");
        if group <= 64 {
            setting.with_header(header)
        } else {
            setting
        }
    };
    for (hidden, experts, top_k, width, shared_width) in [
        (2_048_usize, 16_usize, 8_usize, 512_usize, 512_usize),
        (512, 8, 2, 128, 256),
    ] {
        let shape = RoutedShape::new(1, hidden, experts, top_k, width).expect("a routed block");
        for (at, ((width_bits, group), (shared_bits, shared_group))) in
            super::LONE_ROUTED_PAIRS.iter().enumerate()
        {
            let (setting, shared_setting) = if at == 0 {
                (
                    with(*width_bits, *group, AffineScaleEncoding::Bf16),
                    with(*shared_bits, *shared_group, AffineScaleEncoding::F32),
                )
            } else {
                (
                    with(*width_bits, *group, headers[at % 3]),
                    with(*shared_bits, *shared_group, headers[(at + 1) % 3]),
                )
            };
            let format = BlockFormat::Affine(setting);
            let stack = |rows, columns| {
                ExpertStack::of(&expert_plane(format, rows, columns), format).expect("a stack")
            };
            let (gate, up, down) = (
                stack(width, hidden),
                stack(width, hidden),
                stack(hidden, width),
            );
            let lone = |rows: usize, columns: usize| super::LonePlane {
                setting: shared_setting,
                rows: rows as u32,
                columns: columns as u32,
            };
            let shared = [
                lone(shared_width, hidden),
                lone(shared_width, hidden),
                lone(hidden, shared_width),
            ];
            let what = format!("{hidden} x {width}, {setting:?} beside {shared_setting:?}");
            assert!(
                stream.lone_routed_serves(shape, (gate, up, down), shared),
                "{what}: serves"
            );
            let gate_bytes = expert_stack(&mut numbers, format, experts, width, hidden).0;
            let up_bytes = expert_stack(&mut numbers, format, experts, width, hidden).0;
            let down_bytes = expert_stack(&mut numbers, format, experts, hidden, width).0;
            let shared_bytes = shared.map(|plane| lone_plane(&mut numbers, plane));
            let router = numbers.values(experts * hidden, 0.05);
            let shared_gate_row = numbers.values(hidden, 0.05);
            let (gate_planes, up_planes, down_planes) = (
                upload(device, &gate_bytes),
                upload(device, &up_bytes),
                upload(device, &down_bytes),
            );
            let shared_planes = [
                upload(device, &shared_bytes[0]),
                upload(device, &shared_bytes[1]),
                upload(device, &shared_bytes[2]),
            ];
            let (router_buffer, shared_gate_buffer) = (
                upload(device, &bytes(&router)),
                upload(device, &bytes(&shared_gate_row)),
            );
            let expert_plane_of = |stack: &[u8], plane: usize, expert: u32| -> Vec<u8> {
                stack[expert as usize * plane..(expert as usize + 1) * plane].to_vec()
            };
            // the ranks' gate and up products over `values`, activated on the device: the rows of the chosen experts
            let activated_of = |chosen: &[u32], values: &[f32], what: &str| {
                let (mut gate_rows, mut up_rows) = (Vec::new(), Vec::new());
                for expert in chosen {
                    let gate_plane = expert_plane_of(&gate_bytes, gate.plane_bytes, *expert);
                    let up_plane = expert_plane_of(&up_bytes, up.plane_bytes, *expert);
                    let g = crate::test_support::lone_qmv_oracle(
                        &gate_plane,
                        width,
                        hidden,
                        setting,
                        values,
                    );
                    let u = crate::test_support::lone_qmv_oracle(
                        &up_plane, width, hidden, setting, values,
                    );
                    within_the_orders_bound(
                        &format!("{what}: a gate"),
                        &g,
                        &gate_plane,
                        setting,
                        values,
                    );
                    within_the_orders_bound(
                        &format!("{what}: an up"),
                        &u,
                        &up_plane,
                        setting,
                        values,
                    );
                    gate_rows.extend(g);
                    up_rows.extend(u);
                }
                let silu_shape =
                    StreamReadShape::new(1, 32, 1, top_k * width, 0, 1e-6).expect("a mix");
                let g_buffer = upload(device, &bytes(&gate_rows));
                let mut silu = zeroed(device, silu_shape.low_bytes());
                let mut unused = zeroed(device, silu_shape.scalar_bytes());
                device
                    .run(&[stream
                        .stream_mix_scalars(silu_shape, &g_buffer, (&mut silu, false), &mut unused)
                        .expect("g · sigmoid(g)")])
                    .expect("ran");
                floats(&silu, top_k * width)
                    .iter()
                    .zip(&up_rows)
                    .map(|(silu, u)| silu * u)
                    .collect::<Vec<f32>>()
            };
            for size in [1e-2_f32, 1.0, 8.0] {
                let what = format!("{what}, size {size}");
                let mut values = numbers.values(hidden, size);
                values[0] = -0.0;
                let x = upload(device, &bytes(&values));
                // the three launches
                let mut logits = upload(device, &vec![0xee_u8; shape.logits_bytes()]);
                device
                    .run(&[stream
                        .lone_route_logits(
                            shape,
                            &x,
                            &router_buffer,
                            &shared_gate_buffer,
                            &mut logits,
                        )
                        .expect("the logits")])
                    .expect("ran");
                let outputs = || {
                    [
                        shape.slot_bytes(),
                        shape.slot_bytes(),
                        shape.gate_bytes(),
                        shape.slot_bytes(),
                        shape.slot_bytes(),
                        shape.offset_bytes(),
                        shape.work_bytes(),
                        4,
                    ]
                    .map(|bytes| upload(device, &vec![0xee_u8; bytes]))
                };
                let [
                    mut ids,
                    mut weights,
                    mut gates,
                    mut order,
                    mut slot_of,
                    mut offsets,
                    mut work,
                    mut items,
                ] = outputs();
                let mut activated = upload(device, &vec![0xee_u8; shape.activated_bytes()]);
                let mut shared_activated = upload(device, &vec![0xee_u8; shared_width * 4]);
                device
                    .run(&[stream
                        .lone_route_gate_up(
                            shape,
                            (gate, up, down),
                            shared,
                            (
                                &gate_planes,
                                &up_planes,
                                &shared_planes[0],
                                &shared_planes[1],
                            ),
                            (&logits, &x),
                            (&mut ids, &mut weights, &mut gates),
                            (
                                &mut order,
                                &mut slot_of,
                                &mut offsets,
                                &mut work,
                                &mut items,
                            ),
                            (&mut activated, &mut shared_activated),
                        )
                        .expect("the route with the gate and up")])
                    .expect("ran");
                let mut combined = upload(device, &vec![0xee_u8; shape.hidden_bytes()]);
                device
                    .run(&[stream
                        .lone_down_combine(
                            shape,
                            (gate, up, down),
                            shared,
                            (&down_planes, &shared_planes[2]),
                            (&activated, &shared_activated, &ids, &weights, &gates),
                            &mut combined,
                        )
                        .expect("the down with the combine")])
                    .expect("ran");
                // the logits
                let want_logits = crate::test_support::lone_route_logits_oracle(
                    &router,
                    &shared_gate_row,
                    (experts, hidden),
                    &values,
                );
                assert_eq!(
                    bits(&floats(&logits, experts + 1)),
                    bits(&want_logits),
                    "{what}: the logits"
                );
                // the route: the one-row route's words over the same logits
                let [
                    mut route_ids,
                    mut route_weights,
                    mut route_gates,
                    mut route_order,
                    mut route_slot_of,
                    mut route_offsets,
                    mut route_work,
                    mut route_items,
                ] = outputs();
                device
                    .run(&[stream
                        .route_order_one_row(
                            shape,
                            &logits,
                            (&mut route_ids, &mut route_weights, &mut route_gates),
                            &mut route_order,
                            &mut route_slot_of,
                            &mut route_offsets,
                            &mut route_work,
                            &mut route_items,
                        )
                        .expect("the route and order")])
                    .expect("ran");
                let used = [top_k, top_k, 1, top_k, top_k, experts + 1, 3 * top_k, 1];
                for (index, (one, other)) in [
                    (&route_ids, &ids),
                    (&route_weights, &weights),
                    (&route_gates, &gates),
                    (&route_order, &order),
                    (&route_slot_of, &slot_of),
                    (&route_offsets, &offsets),
                    (&route_work, &work),
                    (&route_items, &items),
                ]
                .into_iter()
                .enumerate()
                {
                    assert_eq!(
                        words(one, used[index]),
                        words(other, used[index]),
                        "{what}: word set {index} of the route"
                    );
                }
                // the gate and up products, activated on the device
                let chosen = words(&ids, top_k);
                let want_activated = activated_of(&chosen, &values, &what);
                let got_activated = floats(&activated, top_k * width);
                assert_eq!(
                    bits(&got_activated),
                    bits(&want_activated),
                    "{what}: the ranks' activated rows"
                );
                let shared_g = crate::test_support::lone_qmv_oracle(
                    &shared_bytes[0],
                    shared_width,
                    hidden,
                    shared_setting,
                    &values,
                );
                let shared_u = crate::test_support::lone_qmv_oracle(
                    &shared_bytes[1],
                    shared_width,
                    hidden,
                    shared_setting,
                    &values,
                );
                within_the_orders_bound(
                    &format!("{what}: the shared gate"),
                    &shared_g,
                    &shared_bytes[0],
                    shared_setting,
                    &values,
                );
                let mut want_shared = zeroed(device, shared_width * 4);
                device
                    .run(&[opened
                        .kernels
                        .gated_silu_f32(
                            crate::shape::ElementwiseShape::new(shared_width as u32)
                                .expect("a shape"),
                            &upload(device, &bytes(&shared_g)),
                            &upload(device, &bytes(&shared_u)),
                            &mut want_shared,
                        )
                        .expect("the shared activation")])
                    .expect("ran");
                let got_shared = floats(&shared_activated, shared_width);
                assert_eq!(
                    bits(&got_shared),
                    bits(&floats(&want_shared, shared_width)),
                    "{what}: the shared expert's activated row"
                );
                // the down products and the combine
                let route_weights = floats(&weights, top_k);
                let gate_value = floats(&gates, 1)[0];
                let downs: Vec<Vec<f32>> = chosen
                    .iter()
                    .enumerate()
                    .map(|(rank, expert)| {
                        let plane = expert_plane_of(&down_bytes, down.plane_bytes, *expert);
                        let row = &got_activated[rank * width..(rank + 1) * width];
                        let d = crate::test_support::lone_qmv_oracle(
                            &plane, hidden, width, setting, row,
                        );
                        within_the_orders_bound(
                            &format!("{what}: a down"),
                            &d,
                            &plane,
                            setting,
                            row,
                        );
                        d
                    })
                    .collect();
                let shared_down = crate::test_support::lone_qmv_oracle(
                    &shared_bytes[2],
                    hidden,
                    shared_width,
                    shared_setting,
                    &got_shared,
                );
                within_the_orders_bound(
                    &format!("{what}: the shared down"),
                    &shared_down,
                    &shared_bytes[2],
                    shared_setting,
                    &got_shared,
                );
                let want_combined: Vec<f32> = (0..hidden)
                    .map(|row| {
                        let mut sum = 0.0_f32;
                        for (rank, down) in downs.iter().enumerate() {
                            let term = route_weights[rank] * down[row];
                            sum += term;
                        }
                        let shared_term = gate_value * shared_down[row];
                        sum + shared_term
                    })
                    .collect();
                let got_combined = floats(&combined, hidden);
                assert_eq!(
                    bits(&got_combined),
                    bits(&want_combined),
                    "{what}: the block's output"
                );
                assert!(
                    got_combined.iter().all(|value| value.is_finite()),
                    "{what}: a row of numbers"
                );
            }
            // **the route over logits of ties, NaN and infinities** (the shared gate's logit among them): the launch's
            // route words are the one-row route's over the same logits, word for word
            if at == 0 {
                let x_values = numbers.values(hidden, 1.0);
                let x = upload(device, &bytes(&x_values));
                let tied = vec![0.5_f32; experts + 1];
                let mut specials: Vec<f32> = (0..=experts)
                    .map(|expert| [0.25, -1.0, 0.25, 3.0][expert % 4])
                    .collect();
                specials[1] = f32::NAN;
                specials[2] = f32::INFINITY;
                specials[3] = f32::NEG_INFINITY;
                specials[experts - 1] = f32::INFINITY;
                specials[experts] = f32::NAN;
                let mut infinite: Vec<f32> = vec![f32::NEG_INFINITY; experts + 1];
                infinite[experts / 2] = f32::INFINITY;
                infinite[experts] = f32::INFINITY;
                for (case, case_logits) in [
                    ("ties", tied),
                    ("NaN and infinities", specials),
                    ("infinities", infinite),
                ] {
                    let what = format!("{what}, logits of {case}");
                    let logits = upload(device, &bytes(&case_logits));
                    let outputs = || {
                        [
                            shape.slot_bytes(),
                            shape.slot_bytes(),
                            shape.gate_bytes(),
                            shape.slot_bytes(),
                            shape.slot_bytes(),
                            shape.offset_bytes(),
                            shape.work_bytes(),
                            4,
                        ]
                        .map(|bytes| upload(device, &vec![0xee_u8; bytes]))
                    };
                    let [
                        mut ids,
                        mut weights,
                        mut gates,
                        mut order,
                        mut slot_of,
                        mut offsets,
                        mut work,
                        mut items,
                    ] = outputs();
                    let mut activated = upload(device, &vec![0xee_u8; shape.activated_bytes()]);
                    let mut shared_activated = upload(device, &vec![0xee_u8; shared_width * 4]);
                    device
                        .run(&[stream
                            .lone_route_gate_up(
                                shape,
                                (gate, up, down),
                                shared,
                                (
                                    &gate_planes,
                                    &up_planes,
                                    &shared_planes[0],
                                    &shared_planes[1],
                                ),
                                (&logits, &x),
                                (&mut ids, &mut weights, &mut gates),
                                (
                                    &mut order,
                                    &mut slot_of,
                                    &mut offsets,
                                    &mut work,
                                    &mut items,
                                ),
                                (&mut activated, &mut shared_activated),
                            )
                            .expect("the route with the gate and up")])
                        .expect("ran");
                    let [
                        mut route_ids,
                        mut route_weights,
                        mut route_gates,
                        mut route_order,
                        mut route_slot_of,
                        mut route_offsets,
                        mut route_work,
                        mut route_items,
                    ] = outputs();
                    device
                        .run(&[stream
                            .route_order_one_row(
                                shape,
                                &logits,
                                (&mut route_ids, &mut route_weights, &mut route_gates),
                                &mut route_order,
                                &mut route_slot_of,
                                &mut route_offsets,
                                &mut route_work,
                                &mut route_items,
                            )
                            .expect("the route and order")])
                        .expect("ran");
                    let used = [top_k, top_k, 1, top_k, top_k, experts + 1, 3 * top_k, 1];
                    for (index, (one, other)) in [
                        (&route_ids, &ids),
                        (&route_weights, &weights),
                        (&route_gates, &gates),
                        (&route_order, &order),
                        (&route_slot_of, &slot_of),
                        (&route_offsets, &offsets),
                        (&route_work, &work),
                        (&route_items, &items),
                    ]
                    .into_iter()
                    .enumerate()
                    {
                        assert_eq!(
                            words(one, used[index]),
                            words(other, used[index]),
                            "{what}: word set {index} of the route"
                        );
                    }
                    let chosen = words(&ids, top_k);
                    let mut distinct = chosen.clone();
                    distinct.sort_unstable();
                    distinct.dedup();
                    assert!(
                        distinct.len() == top_k && chosen.iter().all(|id| (*id as usize) < experts),
                        "{what}: {top_k} distinct experts ({chosen:?})"
                    );
                    // every rank's rows are its chosen expert's
                    assert_eq!(
                        bits(&floats(&activated, top_k * width)),
                        bits(&activated_of(&chosen, &x_values, &what)),
                        "{what}: the ranks' activated rows"
                    );
                }
            }
        }
    }
}

/// **A pass of one row's route and slot order in one launch writes the two kernels' words**: `stream_route_order_one_row`
/// against `stream_route_f32` then `stream_route_order`, every output word for word (the ids, the weights and the gate's
/// bits, the order, the slots' places, the offsets, the work list and its length), over Qwen4-35B-A3B's 256 experts
/// and eight a row and the fixture's eight and two, with logits of every size, ties, infinities and a NaN; and a pass of
/// many rows of NaN, infinities and all-NaN logits picks each row's top k exactly (the host definition's experts, never
/// more), its words the one-row kernel's.
#[test]
#[ignore = "runs on the Metal device"]
fn a_one_row_route_and_order_in_one_launch_is_the_two_kernels_words() {
    let opened = match open() {
        Some(opened) => opened,
        None => return,
    };
    let stream = compile(&opened);
    let device = &opened.device;
    let mut numbers = Numbers(0x5eed_0e0e);
    for (experts, top_k) in [(256_usize, 8_usize), (8, 2)] {
        let shape = RoutedShape::new(1, 64, experts, top_k, 512).expect("a router");
        for case in 0..6 {
            let mut logits = numbers.values(experts + 1, [0.01, 1.0, 30.0, 3.0, 3.0, 3.0][case]);
            match case {
                3 => logits.iter_mut().step_by(3).for_each(|value| *value = 0.25),
                4 => {
                    logits[1] = f32::INFINITY;
                    logits[experts / 2] = f32::NEG_INFINITY;
                }
                5 => logits[experts / 3] = f32::NAN,
                _ => {}
            }
            let logits = upload(device, &bytes(&logits));
            let outputs = |shape: RoutedShape| {
                [
                    shape.slot_bytes(),
                    shape.slot_bytes(),
                    shape.gate_bytes(),
                    shape.slot_bytes(),
                    shape.slot_bytes(),
                    shape.offset_bytes(),
                    shape.work_bytes(),
                    4,
                ]
                .map(|bytes| upload(device, &vec![0xee_u8; bytes]))
            };
            let [
                mut ids,
                mut weights,
                mut gates,
                mut order,
                mut slot_of,
                mut offsets,
                mut work,
                mut items,
            ] = outputs(shape);
            device
                .run(&[stream
                    .route(shape, &logits, &mut ids, &mut weights, &mut gates)
                    .expect("the route")])
                .expect("ran");
            run_order(
                device,
                &stream,
                shape,
                &ids,
                [
                    &mut order,
                    &mut slot_of,
                    &mut offsets,
                    &mut work,
                    &mut items,
                ],
            );
            let two = [ids, weights, gates, order, slot_of, offsets, work, items];
            let [
                mut ids,
                mut weights,
                mut gates,
                mut order,
                mut slot_of,
                mut offsets,
                mut work,
                mut items,
            ] = outputs(shape);
            device
                .run(&[stream
                    .route_order_one_row(
                        shape,
                        &logits,
                        (&mut ids, &mut weights, &mut gates),
                        &mut order,
                        &mut slot_of,
                        &mut offsets,
                        &mut work,
                        &mut items,
                    )
                    .expect("the route and order")])
                .expect("ran");
            let one = [ids, weights, gates, order, slot_of, offsets, work, items];
            let used = [
                top_k,
                top_k,
                1,
                top_k,
                top_k,
                experts + 1,
                3 * words(&two[7], 1)[0] as usize,
                1,
            ];
            for (at, (count, name)) in used
                .into_iter()
                .zip([
                    "ids", "weights", "gates", "order", "slot_of", "offsets", "work", "items",
                ])
                .enumerate()
            {
                assert_eq!(
                    words(&one[at], count),
                    words(&two[at], count),
                    "{name} of {experts} experts, {top_k} a row, case {case}"
                );
            }
        }
        // a pass of many rows whose logits are not all numbers: each row picks exactly top k distinct experts, the
        // host definition's (`route_row`: a number above every NaN, the lower index on ties), and its words are the
        // one-row kernel's over its own logits
        type Special<'a> = &'a dyn Fn(usize, &mut [f32]);
        let special: [Special; 9] = [
            &|_, _| {},
            &|e, row| row[e / 3] = f32::NAN,
            &|e, row| {
                row[1] = f32::INFINITY;
                row[e / 2] = f32::NEG_INFINITY;
            },
            &|e, row| row[..e].iter_mut().for_each(|value| *value = f32::NAN),
            &|e, row| row[..e].iter_mut().for_each(|value| *value = f32::INFINITY),
            &|e, row| {
                row[..e]
                    .iter_mut()
                    .for_each(|value| *value = f32::NEG_INFINITY)
            },
            &|e, row| {
                row[..e]
                    .iter_mut()
                    .step_by(2)
                    .for_each(|value| *value = f32::NAN);
                row[e - 1] = f32::INFINITY;
            },
            &|e, row| {
                row[..e]
                    .iter_mut()
                    .step_by(3)
                    .for_each(|value| *value = f32::NEG_INFINITY);
                row[e / 4] = f32::NAN;
                row[e] = f32::NAN;
            },
            &|e, row| {
                row[..e].iter_mut().for_each(|value| *value = f32::NAN);
                row[e - 2] = 0.5;
            },
        ];
        let rows = special.len();
        let mut all = Vec::with_capacity(rows * (experts + 1));
        for change in &special {
            let mut row = numbers.values(experts + 1, 3.0);
            change(experts, &mut row);
            all.extend_from_slice(&row);
        }
        let shape = RoutedShape::new(rows, 64, experts, top_k, 512).expect("a router");
        let logits = upload(device, &bytes(&all));
        let [mut ids, mut weights, mut gates] =
            [shape.slot_bytes(), shape.slot_bytes(), shape.gate_bytes()]
                .map(|bytes| upload(device, &vec![0xee_u8; bytes]));
        device
            .run(&[stream
                .route(shape, &logits, &mut ids, &mut weights, &mut gates)
                .expect("the route")])
            .expect("ran");
        let (ids, weights, gates) = (
            words(&ids, rows * top_k),
            words(&weights, rows * top_k),
            words(&gates, rows),
        );
        let one_row = RoutedShape::new(1, 64, experts, top_k, 512).expect("a router");
        for (row, row_logits) in all.chunks(experts + 1).enumerate() {
            let mine = &ids[row * top_k..(row + 1) * top_k];
            let want = tenta_schedule::routed::route_row(&row_logits[..experts], top_k);
            assert_eq!(
                mine,
                want.experts.as_slice(),
                "row {row} of {experts} experts, {top_k} a row: the host definition's experts"
            );
            let logits = upload(device, &bytes(row_logits));
            let [
                mut one_ids,
                mut one_weights,
                mut one_gates,
                mut order,
                mut slot_of,
                mut offsets,
                mut work,
                mut items,
            ] = [
                one_row.slot_bytes(),
                one_row.slot_bytes(),
                one_row.gate_bytes(),
                one_row.slot_bytes(),
                one_row.slot_bytes(),
                one_row.offset_bytes(),
                one_row.work_bytes(),
                4,
            ]
            .map(|bytes| upload(device, &vec![0xee_u8; bytes]));
            device
                .run(&[stream
                    .route_order_one_row(
                        one_row,
                        &logits,
                        (&mut one_ids, &mut one_weights, &mut one_gates),
                        &mut order,
                        &mut slot_of,
                        &mut offsets,
                        &mut work,
                        &mut items,
                    )
                    .expect("the route and order")])
                .expect("ran");
            assert_eq!(words(&one_ids, top_k), mine, "row {row}'s ids alone");
            assert_eq!(
                words(&one_weights, top_k),
                &weights[row * top_k..(row + 1) * top_k],
                "row {row}'s weights alone"
            );
            assert_eq!(
                words(&one_gates, 1)[0],
                gates[row],
                "row {row}'s gate alone"
            );
        }
    }
}

/// **The grouped expert products of any pass are each row's own, word for word**: `stream_expert_gate_up_affine` over one,
/// two, three, six and thirteen rows whose routes share experts (items of one slot up to eight) against
/// `stream_route_gate_up_one_row_affine` over each row alone, which folds a slot by itself (where the device runs it), and
/// `stream_expert_down_affine` behind it against the host's lone row. At Qwen4-35B-A3B's expert shape (512 by 2,048) over
/// sixteen experts, eight a row, for every width of code and group, the planes' pairs `f32` and `BF16`.
#[test]
#[ignore = "runs on the Metal device"]
fn a_passes_expert_products_are_each_rows_own_words() {
    let opened = match open() {
        Some(opened) => opened,
        None => return,
    };
    let stream = compile(&opened);
    let device = &opened.device;
    let mut numbers = Numbers(0x5eed_9a7e);
    let (hidden, experts, top_k, width) = (2_048_usize, 16_usize, 8_usize, 512_usize);
    let one = RoutedShape::new(1, hidden, experts, top_k, width).expect("a row's routed block");
    let mut held = [0_usize; EXPERT_TOKENS + 1];
    for (bits_, group) in [2_u32, 3, 4, 5, 6, 8]
        .into_iter()
        .flat_map(|bits_| [32_usize, 64, 128].map(|group| (bits_, group)))
    {
        // (a half-width header is kept only at groups of at most 64)
        let headers: &[AffineScaleEncoding] = if group <= 64 {
            &[AffineScaleEncoding::F32, AffineScaleEncoding::Bf16]
        } else {
            &[AffineScaleEncoding::F32]
        };
        for &header in headers {
            let setting = AffineResident::new(bits_, group)
                .expect("a setting")
                .with_header(header);
            let format = BlockFormat::Affine(setting);
            let stack =
                ExpertStack::of(&expert_plane(format, width, hidden), format).expect("a stack");
            let plane = super::LonePlane {
                setting,
                rows: (width * experts) as u32,
                columns: hidden as u32,
            };
            // every expert's plane in turn: the stack is the experts' planes back to back
            let (gate, up) = (
                upload(device, &lone_plane(&mut numbers, plane)),
                upload(device, &lone_plane(&mut numbers, plane)),
            );
            let down_stack =
                ExpertStack::of(&expert_plane(format, hidden, width), format).expect("a stack");
            let down_planes = lone_plane(
                &mut numbers,
                super::LonePlane {
                    setting,
                    rows: (hidden * experts) as u32,
                    columns: width as u32,
                },
            );
            let down_plane = down_planes.len() / experts;
            let down = upload(device, &down_planes);
            for rows in [1_usize, 2, 3, 6, 13] {
                let shape =
                    RoutedShape::new(rows, hidden, experts, top_k, width).expect("a routed block");
                let logits = numbers.values(rows * (experts + 1), 3.0);
                let mut input = numbers.values(rows * hidden, 4.0);
                input[0] = -0.0;
                // each row alone
                let mut want = Vec::new();
                let mut chosen = Vec::new();
                for row in 0..rows {
                    let own_logits = upload(
                        device,
                        &bytes(&logits[row * (experts + 1)..][..experts + 1]),
                    );
                    let x = upload(device, &bytes(&input[row * hidden..][..hidden]));
                    let mut routed = [
                        one.slot_bytes(),
                        one.slot_bytes(),
                        one.gate_bytes(),
                        one.slot_bytes(),
                        one.slot_bytes(),
                        one.offset_bytes(),
                        one.work_bytes(),
                        4,
                    ]
                    .map(|bytes| zeroed(device, bytes));
                    let mut activated = zeroed(device, one.activated_bytes());
                    {
                        let [ids, weights, gates, order, slot_of, offsets, work, items] =
                            &mut routed;
                        if stream.routed_one_row_serves(
                            one,
                            ExpertRoad::Lanes,
                            (stack, stack, down_stack),
                        ) {
                            device
                                .run(&[stream
                                    .route_gate_up_one_row(
                                        one,
                                        ExpertRoad::Lanes,
                                        (stack, stack),
                                        (&gate, &up),
                                        (&own_logits, &x),
                                        (ids, weights, gates),
                                        (order, slot_of, offsets, work, items),
                                        &mut activated,
                                    )
                                    .expect("a row's route, gate and up")])
                                .expect("ran");
                        } else {
                            // (a width this device's joined launch does not run: the row alone through the same kernel,
                            // whose walk the down product below holds to the host's)
                            device
                                .run(&[stream
                                    .route_order_one_row(
                                        one,
                                        &own_logits,
                                        (ids, weights, gates),
                                        order,
                                        slot_of,
                                        offsets,
                                        work,
                                        items,
                                    )
                                    .expect("a row's route")])
                                .expect("ran");
                            let [_, _, _, order, _, _, work, items] = &routed;
                            device
                                .run(&[stream
                                    .gate_up(
                                        one,
                                        ExpertRoad::Lanes,
                                        stack,
                                        stack,
                                        &gate,
                                        &up,
                                        &x,
                                        order,
                                        work,
                                        items,
                                        &mut activated,
                                    )
                                    .expect("a row's gate and up")])
                                .expect("ran");
                        }
                    }
                    let ids = words(&routed[0], top_k);
                    let order = words(&routed[3], top_k);
                    let activated = floats(&activated, top_k * width);
                    let mut own = vec![Vec::new(); top_k];
                    for (position, rank) in order.iter().enumerate() {
                        own[*rank as usize] = activated[position * width..][..width].to_vec();
                    }
                    chosen.extend(ids);
                    want.extend(own);
                }
                // the pass
                let ids = upload(
                    device,
                    &chosen
                        .iter()
                        .flat_map(|id| id.to_le_bytes())
                        .collect::<Vec<_>>(),
                );
                let x = upload(device, &bytes(&input));
                let mut listed = [
                    shape.slot_bytes(),
                    shape.slot_bytes(),
                    shape.offset_bytes(),
                    shape.work_bytes(),
                    4,
                ]
                .map(|bytes| zeroed(device, bytes));
                run_order(device, &stream, shape, &ids, listed.each_mut());
                let [order, _, _, work, items] = &listed;
                for item in 0..words(items, 1)[0] as usize {
                    held[words(work, 3 * (item + 1))[3 * item + 2] as usize] += 1;
                }
                let mut activated = upload(device, &vec![0xee_u8; shape.activated_bytes()]);
                device
                    .run(&[stream
                        .gate_up(
                            shape,
                            ExpertRoad::Lanes,
                            stack,
                            stack,
                            &gate,
                            &up,
                            &x,
                            order,
                            work,
                            items,
                            &mut activated,
                        )
                        .expect("the pass's gate and up")])
                    .expect("ran");
                let got = floats(&activated, shape.slots() * width);
                for (position, slot) in words(order, shape.slots()).iter().enumerate() {
                    assert_eq!(
                        bits(&got[position * width..][..width]),
                        bits(&want[*slot as usize]),
                        "{setting:?}, {rows} rows, slot {slot}"
                    );
                }
                // the down product: each slot's is a lone row's affine product of its expert's plane
                let mut outputs = upload(device, &vec![0xee_u8; shape.output_bytes()]);
                device
                    .run(&[stream
                        .down(
                            shape,
                            ExpertRoad::Lanes,
                            down_stack,
                            &down,
                            &activated,
                            work,
                            items,
                            &mut outputs,
                        )
                        .expect("the pass's down")])
                    .expect("ran");
                let outputs = floats(&outputs, shape.slots() * hidden);
                for (position, slot) in words(order, shape.slots()).iter().enumerate() {
                    let expert = chosen[*slot as usize] as usize;
                    assert_eq!(
                        bits(&outputs[position * hidden..][..hidden]),
                        bits(&crate::test_support::lone_row_affine_oracle(
                            &down_planes[expert * down_plane..][..down_plane],
                            hidden,
                            width,
                            setting,
                            &got[position * width..][..width],
                        )),
                        "{setting:?}, {rows} rows, slot {slot}'s down product"
                    );
                }
            }
        }
    }
    assert!(
        held[1..].iter().all(|items| *items > 0),
        "every number of slots an item holds was run: {held:?}"
    );
}

/// **The expert tiles over the codes answer each row as it is alone** ([`ExpertRoad::Codes`], the ADR-0050 amendment of
/// 2026-12-27): `stream_codes_gate_up_affine` and `stream_codes_down_affine` over passes of 2 to 40 rows whose routes share
/// experts (items of one slot up to eight) write, word for word, the activated and the output rows they write for each row
/// in a pass of its own, for every width of code, group and header, at Qwen4-35B-A3B's expert shape over sixteen experts,
/// eight a row. The output rows lie within a thousandth of the `f32` products' in the mean and none past a hundredth (their
/// activations are rounded to half once at each product), values past half's own range among them. The one-row launches are held to these by
/// [`a_one_rows_routed_block_in_three_launches_is_its_launches_words`].
#[test]
#[ignore = "runs on the Metal device"]
fn the_expert_tiles_over_the_codes_answer_each_row_as_it_is_alone() {
    let opened = match open() {
        Some(opened) => opened,
        None => return,
    };
    if !opened.kernels.hand_layout() {
        eprintln!("skipped: this device's matrix units take no operands laid out by hand");
        return;
    }
    let stream = compile(&opened);
    let device = &opened.device;
    let mut numbers = Numbers(0x5eed_9a7f);
    let (hidden, experts, top_k, width) = (2_048_usize, 16_usize, 8_usize, 512_usize);
    let mut held = [0_usize; EXPERT_TOKENS + 1];
    let (mut farthest, mut largest) = (0.0_f64, 0.0_f64);
    let (mut missed, mut whole) = (0.0_f64, 0.0_f64);
    for (bits_, group, header) in every_affine_setting() {
        let setting = AffineResident::new(bits_, group)
            .expect("a setting")
            .with_header(header);
        let format = BlockFormat::Affine(setting);
        let stack = ExpertStack::of(&expert_plane(format, width, hidden), format).expect("a stack");
        let down_stack =
            ExpertStack::of(&expert_plane(format, hidden, width), format).expect("a stack");
        assert!(
            stream.codes_serve((stack, stack, down_stack)),
            "{setting:?} serves"
        );
        let mut planes = |rows: usize, columns: usize| {
            let plane = super::LonePlane {
                setting,
                rows: (rows * experts) as u32,
                columns: columns as u32,
            };
            upload(device, &lone_plane(&mut numbers, plane))
        };
        let (gate, up, down) = (
            planes(width, hidden),
            planes(width, hidden),
            planes(hidden, width),
        );
        // a pass's activated bytes and output rows by slot on a road
        let pass = |ids: &[u32], input: &[f32], road: ExpertRoad, held: &mut [usize]| {
            let rows = ids.len() / top_k;
            let shape =
                RoutedShape::new(rows, hidden, experts, top_k, width).expect("a routed block");
            let ids = upload(
                device,
                &ids.iter()
                    .flat_map(|id| id.to_le_bytes())
                    .collect::<Vec<_>>(),
            );
            let x = upload(device, &bytes(input));
            let mut listed = [
                shape.slot_bytes(),
                shape.slot_bytes(),
                shape.offset_bytes(),
                shape.work_bytes(),
                4,
            ]
            .map(|bytes| zeroed(device, bytes));
            run_order(device, &stream, shape, &ids, listed.each_mut());
            let [order, _, _, work, items] = &listed;
            let mut activated = upload(device, &vec![0xee_u8; shape.activated_bytes()]);
            let mut outputs = upload(device, &vec![0xee_u8; shape.output_bytes()]);
            let count = words(items, 1)[0] as usize;
            for item in words(work, 3 * count).as_chunks::<3>().0 {
                held[item[2] as usize] += 1;
            }
            device
                .run(&[stream
                    .gate_up(
                        shape,
                        road,
                        stack,
                        stack,
                        &gate,
                        &up,
                        &x,
                        order,
                        work,
                        items,
                        &mut activated,
                    )
                    .expect("the gate and up")])
                .expect("ran");
            device
                .run(&[stream
                    .down(
                        shape,
                        road,
                        down_stack,
                        &down,
                        &activated,
                        work,
                        items,
                        &mut outputs,
                    )
                    .expect("the down")])
                .expect("ran");
            let made = floats(&outputs, shape.slots() * hidden);
            let row_bytes = width
                * match road {
                    ExpertRoad::Lanes => 4,
                    ExpertRoad::Codes => 2,
                };
            let mut by_slot = vec![(Vec::new(), Vec::new()); shape.slots()];
            for (position, slot) in words(order, shape.slots()).iter().enumerate() {
                by_slot[*slot as usize] = (
                    activated.as_bytes()[position * row_bytes..][..row_bytes].to_vec(),
                    made[position * hidden..][..hidden].to_vec(),
                );
            }
            by_slot
        };
        let size = |values: &mut dyn Iterator<Item = f64>| {
            values.map(|value| value * value).sum::<f64>().sqrt()
        };
        for rows in [2_usize, 3, 6, 13, 40] {
            // half the ranks from the first eight experts, so a wide pass fills items of every size
            let ids: Vec<u32> = (0..rows)
                .flat_map(|_| {
                    let mut own: Vec<u32> = Vec::new();
                    while own.len() < top_k {
                        let draw = numbers.next() >> 8;
                        let most = if draw & 1 == 0 { experts } else { experts / 2 };
                        let expert = ((draw >> 1) % most as u64) as u32;
                        if !own.contains(&expert) {
                            own.push(expert);
                        }
                    }
                    own
                })
                .collect();
            // (three rows of activations past half's own range)
            let mut input = numbers.values(
                rows * hidden,
                if rows == 3 && bits_ < 8 { 16.0 } else { 4.0 },
            );
            input[0] = -0.0;
            let together = pass(&ids, &input, ExpertRoad::Codes, &mut held);
            let exact = pass(&ids, &input, ExpertRoad::Lanes, &mut [0; EXPERT_TOKENS + 1]);
            for row in 0..rows {
                let alone = pass(
                    &ids[row * top_k..][..top_k],
                    &input[row * hidden..][..hidden],
                    ExpertRoad::Codes,
                    &mut held,
                );
                for (rank, (activated, output)) in alone.iter().enumerate() {
                    let slot = row * top_k + rank;
                    let what = format!("{setting:?}, {rows} rows, slot {slot}");
                    assert_eq!(activated, &together[slot].0, "{what}'s activated row");
                    assert_eq!(bits(output), bits(&together[slot].1), "{what}'s output row");
                    for value in exact[slot].0.as_chunks::<4>().0 {
                        let value = f32::from_le_bytes(*value);
                        largest = largest.max(f64::from(value.abs()));
                    }
                    assert!(
                        output.iter().all(|value| value.is_finite()),
                        "{what}: a row of numbers"
                    );
                    let exact = &exact[slot].1;
                    let miss = size(
                        &mut output
                            .iter()
                            .zip(exact)
                            .map(|(own, want)| f64::from(*own) - f64::from(*want)),
                    );
                    let length = size(&mut exact.iter().map(|want| f64::from(*want)));
                    assert!(
                        miss < 1e-2 * length,
                        "{what}: {:.2e} from the `f32` products",
                        miss / length
                    );
                    farthest = farthest.max(miss / length);
                    missed += (miss / length).powi(2);
                    whole += 1.0;
                }
            }
        }
    }
    eprintln!(
        "an output row lies {:.2e} from the `f32` products' (root of the mean square), the farthest {farthest:.2e};          the largest activated value {largest:.2e}; items by slots {held:?}",
        (missed / whole).sqrt()
    );
    assert!(
        (missed / whole).sqrt() < 1e-3,
        "the rows' mean distance from the `f32` products"
    );
    assert!(
        largest > 65_504.0,
        "an activated value past half's own range was run: {largest:.2e}"
    );
    assert!(
        held[1..].iter().all(|items| *items > 0),
        "every number of slots an item holds was run: {held:?}"
    );
}

/// **What the activated rows hold between the products over the codes** ([`ExpertRoad::Codes`]: half, a value's 64th):
/// values from the largest that fits, 4.16 million, down to ones that vanish, each within half's rounding of
/// `(g * sigmoid(g)) * u` (an 11th bit of a value from 0.0039 on, 1.9e-6 below), the down product's sums over them within
/// that rounding of the `f64` sum; and past the range an infinity and an output that is no number, which the picks name,
/// never a finite wrong one.
///
/// The gate and up planes give row `r` of a slot `s (1 + r / 128)`: a scale of zero, a bias of `1 + r / 128`, and an input of
/// `s` in its first column alone. The down plane's codes are `(row + column) mod 16` at a scale of one.
#[test]
#[ignore = "runs on the Metal device"]
fn the_activated_rows_over_the_codes_hold_their_range_at_both_ends() {
    let opened = match open() {
        Some(opened) => opened,
        None => return,
    };
    if !opened.kernels.hand_layout() {
        eprintln!("skipped: this device's matrix units take no operands laid out by hand");
        return;
    }
    let stream = compile(&opened);
    let device = &opened.device;
    let (hidden, width) = (256_usize, 128_usize);
    let setting = AffineResident::new(4, 64).expect("a setting");
    let format = BlockFormat::Affine(setting);
    let filled = |rows: usize,
                  columns: usize,
                  code: &dyn Fn(usize, usize) -> usize,
                  pair: &dyn Fn(usize) -> (f32, f32)| {
        let (steps, step_bytes) = (columns / 128, setting.step_bytes());
        let mut plane = vec![0_u8; rows * steps * step_bytes];
        for row in 0..rows {
            for step in 0..steps {
                let at = block_at(row, step, steps, step_bytes);
                for group in 0..2 {
                    crate::test_support::write_affine_pair(
                        setting,
                        &mut plane[at..at + step_bytes],
                        group,
                        pair(row),
                    );
                }
                for column in 0..128 {
                    let (chunk, place) = (column / 8, column % 8);
                    let stored = (chunk % 2) * 8 + chunk / 2;
                    let byte = at + setting.header_bytes() + stored * 4 + place / 2;
                    plane[byte] |= (code(row, step * 128 + column) << (4 * (place % 2))) as u8;
                }
            }
        }
        // (the second expert's plane, which no slot takes)
        plane.extend(vec![0_u8; plane.len()]);
        upload(device, &plane)
    };
    let bias = |row: usize| 1.0 + row as f32 / 128.0;
    let gate_up = filled(width, hidden, &|_, _| 0, &|row| (0.0, bias(row)));
    let code = |row: usize, column: usize| (row + column) % 16;
    let down = filled(hidden, width, &code, &|_| (1.0, 0.0));
    let stack = ExpertStack::of(&expert_plane(format, width, hidden), format).expect("a stack");
    let down_stack =
        ExpertStack::of(&expert_plane(format, hidden, width), format).expect("a stack");
    // past the range, the largest that fits, past half's own range, plain values, the smallest normal ones, vanishing ones
    let sizes = [
        2_048.0_f32,
        1_024.0,
        256.0,
        16.0,
        1.0,
        0.125,
        0.03125,
        0.0078125,
        0.001953125,
        0.00048828125,
    ];
    let rows = sizes.len();
    let shape = RoutedShape::new(rows, hidden, 2, 1, width).expect("a routed block");
    let mut input = vec![0.0_f32; rows * hidden];
    for (row, size) in sizes.iter().enumerate() {
        input[row * hidden] = *size;
    }
    let ids = zeroed(device, shape.slot_bytes());
    let mut listed = [
        shape.slot_bytes(),
        shape.slot_bytes(),
        shape.offset_bytes(),
        shape.work_bytes(),
        4,
    ]
    .map(|bytes| zeroed(device, bytes));
    run_order(device, &stream, shape, &ids, listed.each_mut());
    let [order, _, _, work, items] = &listed;
    assert_eq!(
        words(order, rows),
        (0..rows as u32).collect::<Vec<_>>(),
        "one expert's slots in the order of the rows"
    );
    let mut activated = zeroed(device, shape.activated_bytes());
    let mut outputs = zeroed(device, shape.output_bytes());
    device
        .run(&[stream
            .gate_up(
                shape,
                ExpertRoad::Codes,
                stack,
                stack,
                &gate_up,
                &gate_up,
                &upload(device, &bytes(&input)),
                order,
                work,
                items,
                &mut activated,
            )
            .expect("the gate and up")])
        .expect("ran");
    device
        .run(&[stream
            .down(
                shape,
                ExpertRoad::Codes,
                down_stack,
                &down,
                &activated,
                work,
                items,
                &mut outputs,
            )
            .expect("the down")])
        .expect("ran");
    let held: Vec<f64> = activated.as_bytes()[..rows * width * 2]
        .as_chunks::<2>()
        .0
        .iter()
        .map(|half| 64.0 * f64::from(tenta_quant::fp16_to_f32(u16::from_le_bytes(*half))))
        .collect();
    let outputs = floats(&outputs, rows * hidden);
    let mut vanished = 0;
    for (row, size) in sizes.iter().enumerate() {
        let (held, outputs) = (
            &held[row * width..][..width],
            &outputs[row * hidden..][..hidden],
        );
        if row == 0 {
            assert!(
                held.iter().all(|value| value.is_infinite()),
                "values past 4.19 million are infinite: {held:?}"
            );
            assert!(
                outputs.iter().all(|value| !value.is_finite()),
                "an output over them is no number"
            );
            continue;
        }
        let mut most = 0.0_f64;
        for (column, held) in held.iter().enumerate() {
            let g = f64::from(*size) * f64::from(bias(column));
            let want = g / (1.0 + (-g).exp()) * g;
            // (half's rounding, and a part in a million for the `f32` exponential)
            let room = (want * 2.0_f64.powi(-11)).max(2.0_f64.powi(-19)) + want * 1e-6;
            assert!(
                (held - want).abs() <= room,
                "size {size}, column {column}: {held:e} for {want:e}"
            );
            vanished += usize::from(*held == 0.0);
            most = most.max(want);
        }
        for (output_row, output) in outputs.iter().enumerate() {
            let want: f64 = held
                .iter()
                .enumerate()
                .map(|(column, value)| code(output_row, column) as f64 * value)
                .sum();
            // (the sums are `f32`'s, over `1024 + code` times each value)
            assert!(
                (f64::from(*output) - want).abs() <= want * 1e-4 + most * 2e-2,
                "size {size}, output {output_row}: {output:e} for {want:e}"
            );
        }
    }
    assert!(vanished > 0, "a value too small for half was run");
}

/// **A prompt pass's expert tiles over the block input's bf16 copy are the tiles over the `f32` rows, word for word**, at
/// Qwen4-35B-A3B's routed block (hidden 2,048, 256 experts, eight a row, a width of 512, MLX affine 4/64), over a pass of
/// 523 rows (tiles cut short at every expert's end) routed with a skew (one expert holds several tiles): the read with
/// its copy (`stream_mix_read_bf16`) writes the block input's `f32` words as the plain read does, and the gate and up
/// tiles over its copy write every activated word the tiles over the `f32` rows wrote (the definition kept for this test
/// alone, `NAXE_F32_INPUT_DEFINITION`), the down tiles then every output word. The block input holds values whose bf16
/// rounding ties (to even, both ways) in every row, and in one row in seven values near `f32`'s largest, infinities and
/// NaN (the read flushes the subnormals it is given to zero).
#[test]
#[ignore = "runs on the Metal device"]
fn the_prompt_expert_tiles_over_the_block_inputs_bf16_copy_are_the_f32_rows_words() {
    let opened = match open() {
        Some(opened) => opened,
        None => return,
    };
    let device = &opened.device;
    let sk = compile(&opened);
    let (hidden, experts, top_k, width, branches, rows) = (2048, 256, 8, 512, 4, 523);
    let setting = AffineResident::new(4, 64).expect("affine 4/64");
    let format = BlockFormat::Affine(setting);
    let mut numbers = Numbers(0x5eed_b16c);
    // random codes, each step's scales and biases finite
    let mut stack = |out: usize, columns: usize| -> Vec<u8> {
        let step_bytes = setting.step_bytes();
        let mut resident: Vec<u8> = (0..experts * out * (columns / 128) * step_bytes / 8)
            .flat_map(|_| numbers.next().to_le_bytes())
            .collect();
        for block in resident.chunks_mut(step_bytes) {
            for g in 0..2 {
                let pair = (0.004 + numbers.value(0.002).abs(), numbers.value(0.03));
                crate::test_support::write_affine_pair(setting, block, g, pair);
            }
        }
        resident
    };
    let (gate, up, down) = (
        upload(device, &stack(width, hidden)),
        upload(device, &stack(width, hidden)),
        upload(device, &stack(hidden, width)),
    );
    let gate_stack = ExpertStack::of(&expert_plane(format, width, hidden), format).expect("gate");
    let down_stack = ExpertStack::of(&expert_plane(format, hidden, width), format).expect("down");
    // the read: every branch's sigmoid 1 (`u` large), every branch's normed value `v`, so the block input is
    // `(4 v) / 4`, `v` itself where `4 v` is finite
    let read = StreamReadShape::new(rows, hidden, branches, 32, branches, 1e-6).expect("a read");
    let tie = f32::from_bits(0x3F80_8000); // 1 + 2^-8: halfway between two bf16 values, to the even below
    let tie_up = f32::from_bits(0x3F81_8000); // 1 + 3 · 2^-8: halfway, to the even above
    let special = [
        tie,
        -tie,
        tie_up,
        -tie_up,
        1.0e-40,
        -3.0e-39,
        8.0e37,
        -8.0e37,
        3.0e38,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        0.0,
        -0.0,
    ];
    // every row holds ties; one row in seven the rest of the values (its products not numbers)
    let values: Vec<f32> = (0..rows * hidden)
        .map(|at| {
            if at % 97 == 0 && (at / hidden) % 7 == 3 {
                special[(at / 97) % special.len()]
            } else if at % 89 == 0 {
                special[(at / 89) % 4]
            } else {
                numbers.value(3.0)
            }
        })
        .collect();
    let normed: Vec<f32> = values
        .chunks(hidden)
        .flat_map(|row| (0..branches).flat_map(move |_| row.iter().copied()))
        .collect();
    let normed = upload(device, &bytes(&normed));
    let u = upload(device, &bytes(&vec![40.0_f32; rows * branches * hidden]));
    let mut plain = zeroed(device, read.hidden_bytes());
    let mut mixed = zeroed(device, read.hidden_bytes());
    let mut copy = zeroed(device, read.hidden_bytes() / 2);
    device
        .run(&[sk
            .stream_mix_read(read, &u, &normed, &mut plain, None::<&mut MetalBuffer>)
            .expect("the plain read")])
        .expect("ran");
    device
        .run(&[sk
            .stream_mix_read(read, &u, &normed, &mut mixed, Some(&mut copy))
            .expect("the read with its copy")])
        .expect("ran");
    let block_input = words(&mixed, rows * hidden);
    assert_eq!(
        block_input,
        words(&plain, rows * hidden),
        "the read with its copy writes the plain read's block input"
    );
    let held = |kind: f32| {
        block_input
            .iter()
            .filter(|word| f32::from_bits(**word).to_bits() == kind.to_bits())
            .count()
    };
    // (the read's arithmetic flushes a subnormal to zero: the block input holds none)
    assert!(
        [tie, tie_up, 8.0e37, f32::INFINITY]
            .iter()
            .all(|v| held(*v) > 0)
            && block_input
                .iter()
                .any(|word| f32::from_bits(*word).is_nan()),
        "the block input holds the ties, a large value, an infinity and NaN"
    );
    // a skewed route: expert e drawn about 1 / (1 + e / 2), eight distinct a row
    let shape = RoutedShape::new(rows, hidden, experts, top_k, width).expect("a routed block");
    let mut ids = Vec::with_capacity(rows * top_k);
    for _ in 0..rows {
        let mut chosen: Vec<u32> = Vec::new();
        while chosen.len() < top_k {
            let draw = (numbers.next() >> 11) as f64 / (1_u64 << 53) as f64;
            let span = (1.0 + experts as f64 / 2.0).ln();
            let expert = (((draw * span).exp() - 1.0) * 2.0) as u32 % experts as u32;
            if !chosen.contains(&expert) {
                chosen.push(expert);
            }
        }
        ids.extend(chosen);
    }
    let ids = upload(
        device,
        &ids.iter()
            .flat_map(|id| id.to_le_bytes())
            .collect::<Vec<u8>>(),
    );
    let mut order = zeroed(device, shape.slot_bytes());
    let mut slot_of = zeroed(device, shape.slot_bytes());
    let mut offsets = zeroed(device, shape.offset_bytes());
    let mut work = zeroed(device, shape.work_bytes());
    let mut items = zeroed(device, 4);
    run_order(
        device,
        &sk,
        shape,
        &ids,
        [
            &mut order,
            &mut slot_of,
            &mut offsets,
            &mut work,
            &mut items,
        ],
    );
    let most = words(&offsets, experts + 1)
        .windows(2)
        .map(|run| run[1] - run[0])
        .max()
        .unwrap_or(0);
    assert!(
        most as usize > 2 * crate::stream_shape::PROMPT_EXPERT_TILE,
        "an expert holds several tiles ({most} positions)"
    );
    let definition =
        crate::kernels::KernelSet::expert_gate_up_prompt_f32_definition(device, setting)
            .expect("the definition compiles");
    let mut answers = Vec::new();
    for over_copy in [false, true] {
        let mut activated = zeroed(device, shape.slots() * width * 2);
        let mut outputs = zeroed(device, shape.output_bytes());
        let launch = if over_copy {
            opened.kernels.expert_gate_up_prompt(
                shape,
                (gate_stack, gate_stack),
                (&gate, &up),
                &copy,
                (&order, &offsets),
                &mut activated,
                ExpertOperands::Bf16,
            )
        } else {
            crate::kernels::expert_gate_up_prompt_on(
                &definition,
                shape,
                (gate_stack, gate_stack),
                (&gate, &up),
                (&mixed, 4),
                (&order, &offsets),
                &mut activated,
                (
                    ExpertOperands::Bf16,
                    crate::stream_shape::ExpertTile::MATRIX,
                ),
            )
        };
        device
            .run(&[launch.expect("the gate and up tiles")])
            .expect("ran");
        device
            .run(&[opened
                .kernels
                .expert_down_prompt(
                    shape,
                    down_stack,
                    &down,
                    &activated,
                    &offsets,
                    &mut outputs,
                    (ExpertOperands::Bf16, false),
                )
                .expect("the down tiles")])
            .expect("ran");
        let activated: Vec<u16> = activated.as_bytes()[..shape.slots() * width * 2]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|pair| u16::from_le_bytes(*pair))
            .collect();
        answers.push((activated, words(&outputs, shape.slots() * hidden)));
    }
    let not_numbers = answers[0]
        .0
        .iter()
        .filter(|word| (**word & 0x7fff) > 0x7f80)
        .count();
    eprintln!(
        "BF16COPY: {} activated words ({not_numbers} not numbers), {} output words, an expert's most positions {most}",
        answers[0].0.len(),
        answers[0].1.len()
    );
    assert!(
        not_numbers > 0 && not_numbers < answers[0].0.len() / 2,
        "a NaN of the block input reaches some activated rows, the others are numbers"
    );
    assert_eq!(
        answers[0].0, answers[1].0,
        "the gate and up tiles over the copy write the f32 rows' activated words"
    );
    assert_eq!(
        answers[0].1, answers[1].1,
        "the down tiles write the same output words"
    );
}

/// **The read folded into its `up` product writes today's launches' words** (`gemm_affine_mix_read`, the Stream
/// program's prompt read): at Qwen4-35B-A3B's read (hidden 2,048, four branches, a rank of 256) over 523 rows (the last
/// token tile cut short), for an 8-bit and a 4-bit affine `up` of groups 64 and 32, the mix scalars writing the
/// activations' half copy write `f32_to_f16`'s words of the `f32` activations and the same write scalars, and the folded
/// product writes the block input, its half copy and its bf16 copy word for word as the `f32` mix scalars,
/// `f32_to_f16`, the affine prompt product (`nax_affine_gemm_*`) and `stream_mix_read_bf16` then `f32_to_f16` of the block
/// input write them (and, with no copy asked, leaves the copy's place untouched). The `[down | inject]` rows hold values
/// that saturate the sigmoid, ±∞ and NaN in some rows; the normed stream holds bf16 ties, values near `f32`'s largest,
/// ±∞ and NaN in one row in seven.
#[test]
#[ignore = "runs on the Metal device"]
#[allow(clippy::too_many_lines)]
fn the_read_folded_into_its_up_product_writes_todays_launches_words() {
    let opened = match open() {
        Some(opened) => opened,
        None => return,
    };
    let device = &opened.device;
    let kernels = &opened.kernels;
    let sk = compile(&opened);
    let (hidden, branches, rank, rows) = (2048, 4, 256, 523);
    let width = branches * hidden;
    let read = StreamReadShape::new(rows, hidden, branches, rank, branches, 1e-6).expect("a read");
    let mut numbers = Numbers(0xf01d_2ead);
    let special = [
        f32::from_bits(0x3F80_8000),
        f32::from_bits(0x3F81_8000),
        -f32::from_bits(0x3F80_8000),
        3.0e38,
        -3.0e38,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        0.0,
        -0.0,
        1.0e-40,
    ];
    let di: Vec<f32> = (0..rows * (rank + branches))
        .map(|at| {
            let row = at / (rank + branches);
            if row % 11 == 5 && at % 13 == 0 {
                [90.0, -90.0, f32::INFINITY, f32::NEG_INFINITY, f32::NAN][(at / 13) % 5]
            } else {
                numbers.value(6.0)
            }
        })
        .collect();
    let normed: Vec<f32> = (0..rows * width)
        .map(|at| {
            if (at / width) % 7 == 3 && at % 101 == 0 {
                special[(at / 101) % special.len()]
            } else {
                numbers.value(3.0)
            }
        })
        .collect();
    let di = upload(device, &bytes(&di));
    let normed = upload(device, &bytes(&normed));
    for (bits_, group) in [(8, 64), (4, 32)] {
        let setting = AffineResident::new(bits_, group).expect("an affine setting");
        let format = BlockFormat::Affine(setting);
        let step_bytes = setting.step_bytes();
        let mut resident: Vec<u8> = (0..width * (rank / 128) * step_bytes / 8)
            .flat_map(|_| numbers.next().to_le_bytes())
            .collect();
        for block in resident.chunks_mut(step_bytes) {
            for g in 0..128 / group {
                let pair = (0.004 + numbers.value(0.002).abs(), numbers.value(0.03));
                crate::test_support::write_affine_pair(setting, block, g, pair);
            }
        }
        let weights = upload(device, &resident);
        let shape = crate::shape::GemmShape::new(format, rows as u32, width as u32, rank as u32)
            .expect("the up product")
            .with_group_shift(INTERLEAVE_SHIFT)
            .expect("interleaved");
        assert!(
            kernels.mix_read_product_serves(shape, read),
            "{bits_}/{group}"
        );
        // today's launches
        let mut low = zeroed(device, read.low_bytes());
        let mut low_half = zeroed(device, read.low_bytes() / 2);
        let mut scalars = zeroed(device, read.scalar_bytes());
        let mut up = zeroed(device, rows * width * 4);
        let mut plain = zeroed(device, read.hidden_bytes());
        let mut plain_copy = zeroed(device, read.hidden_bytes() / 2);
        let mut plain_half = zeroed(device, read.hidden_bytes() / 2);
        device
            .run(&[sk
                .stream_mix_scalars(read, &di, (&mut low, false), &mut scalars)
                .expect("the scalars")])
            .expect("ran");
        device
            .run(&[kernels
                .convert_f16((rows * rank) as u32, &low, &mut low_half)
                .expect("the activations' half copy")])
            .expect("ran");
        device
            .run(&[kernels
                .gemm_mpp_f16(shape, &weights, &low_half, &mut up)
                .expect("the up product")])
            .expect("ran");
        device
            .run(&[sk
                .stream_mix_read(read, &up, &normed, &mut plain, Some(&mut plain_copy))
                .expect("the read")])
            .expect("ran");
        device
            .run(&[kernels
                .convert_f16((rows * hidden) as u32, &plain, &mut plain_half)
                .expect("the block input's half copy")])
            .expect("ran");
        // several decode rows' read: the block input and its half copy in one launch, the plain read's words and
        // `f32_to_f16`'s
        let mut beside = zeroed(device, read.hidden_bytes());
        let mut beside_half = zeroed(device, read.hidden_bytes() / 2);
        device
            .run(&[sk
                .stream_mix_read_half(read, &up, &normed, &mut beside, &mut beside_half)
                .expect("the read with its half copy")])
            .expect("ran");
        assert_eq!(
            words(&beside, rows * hidden),
            words(&plain, rows * hidden),
            "{bits_}/{group}: the read with its half copy writes the plain read's block input"
        );
        assert_eq!(
            beside_half.as_bytes()[..rows * hidden * 2],
            plain_half.as_bytes()[..rows * hidden * 2],
            "{bits_}/{group}: the read's half copy is f32_to_f16's"
        );
        // the fold
        let mut folded_low = zeroed(device, read.low_bytes() / 2);
        let mut folded_scalars = zeroed(device, read.scalar_bytes());
        device
            .run(&[sk
                .stream_mix_scalars(read, &di, (&mut folded_low, true), &mut folded_scalars)
                .expect("the scalars over a half copy")])
            .expect("ran");
        let halves = |buffer: &MetalBuffer, count: usize| buffer.as_bytes()[..count * 2].to_vec();
        assert_eq!(
            halves(&folded_low, rows * rank),
            halves(&low_half, rows * rank),
            "{bits_}/{group}: the activations' half copy"
        );
        assert_eq!(
            words(&folded_scalars, rows * branches),
            words(&scalars, rows * branches),
            "{bits_}/{group}: the write scalars"
        );
        for write_copy in [true, false] {
            let mut mixed = zeroed(device, read.hidden_bytes());
            let mut half = zeroed(device, read.hidden_bytes() / 2);
            let mut copy = upload(device, &vec![0xA5_u8; read.hidden_bytes() / 2]);
            device
                .run(&[kernels
                    .gemm_affine_mix_read(
                        shape,
                        read,
                        &weights,
                        &folded_low,
                        &normed,
                        (&mut mixed, &mut half, &mut copy),
                        write_copy,
                    )
                    .expect("the folded read")])
                .expect("ran");
            let block_input = words(&mixed, rows * hidden);
            assert_eq!(
                block_input,
                words(&plain, rows * hidden),
                "{bits_}/{group}, copy {write_copy}: the block input"
            );
            assert_eq!(
                halves(&half, rows * hidden),
                halves(&plain_half, rows * hidden),
                "{bits_}/{group}, copy {write_copy}: its half copy"
            );
            if write_copy {
                assert_eq!(
                    halves(&copy, rows * hidden),
                    halves(&plain_copy, rows * hidden),
                    "{bits_}/{group}: its bf16 copy"
                );
            } else {
                assert!(
                    copy.as_bytes()[..rows * hidden * 2]
                        .iter()
                        .all(|byte| *byte == 0xA5),
                    "{bits_}/{group}: no copy asked, none written"
                );
            }
            let nan = block_input
                .iter()
                .filter(|word| f32::from_bits(**word).is_nan())
                .count();
            let infinite = block_input
                .iter()
                .filter(|word| f32::from_bits(**word).is_infinite())
                .count();
            eprintln!(
                "{bits_}/{group}, copy {write_copy}: {} words equal ({nan} NaN, {infinite} infinite)",
                block_input.len()
            );
            assert!(
                nan > 0 && infinite > 0,
                "the fixture reaches NaN and infinities"
            );
        }
    }
}

/// **A few decode rows' read in two launches writes its four launches' words** (`short_read_down`, `short_read_up`): at
/// Qwen4-35B-A3B's reads (a layer's with four write scalars a row, the final mixer's with none), for every width the
/// 16-row tile is built for, at row counts of one tile, several and a tail, the activations' half copy, the write scalars,
/// the block input and its half copy are those of `gemv_nax_decode`, `stream_mix_scalars_f16`, `gemv_nax_decode` and
/// `stream_mix_read_f16`, word for word; and a row's words are the same alone. The normed rows hold ±∞, NaN and values
/// past half's range in one row in seven.
#[test]
#[ignore = "runs on the Metal device"]
#[allow(clippy::too_many_lines)]
fn a_few_rows_read_in_two_launches_writes_its_four_launches_words() {
    use crate::shape::GemvShape;
    let Some(opened) = open() else {
        return;
    };
    let (device, kernels) = (&opened.device, &opened.kernels);
    let sk = compile(&opened);
    if !crate::kernels::short_tile_of(device).expect("the probe runs") {
        eprintln!("the device takes no 16-row affine tile: SKIPPED");
        return;
    }
    let (hidden, branches, rank, most) = (2048_usize, 4_usize, 256_usize, 37_usize);
    let width = branches * hidden;
    let mut numbers = Numbers(0x51ab_0e11);
    let special = [f32::INFINITY, f32::NEG_INFINITY, f32::NAN, 7.0e4, -0.0];
    let normed: Vec<f32> = (0..most * width)
        .map(|at| {
            if (at / width) % 7 == 3 && at % 1_301 == 0 {
                special[(at / 1_301) % special.len()]
            } else {
                numbers.value(3.0)
            }
        })
        .collect();
    let halves = |buffer: &MetalBuffer, count: usize| buffer.as_bytes()[..count * 2].to_vec();
    for (bits_, group, injects) in [
        (8, 64, branches),
        (8, 64, 0),
        (6, 32, branches),
        (4, 128, 0),
    ] {
        let setting = AffineResident::new(bits_, group).expect("an affine setting");
        let format = BlockFormat::Affine(setting);
        let step_bytes = setting.step_bytes();
        let mut plane = |rows: usize, columns: usize, size: f32| {
            let steps = rows.div_ceil(INTERLEAVE_ROWS) * INTERLEAVE_ROWS * columns / 128;
            let mut resident: Vec<u8> = (0..(steps * step_bytes).div_ceil(8))
                .flat_map(|_| numbers.next().to_le_bytes())
                .collect();
            resident.truncate(steps * step_bytes);
            for block in resident.chunks_mut(step_bytes) {
                for g in 0..128 / group {
                    let scale = size * (1.0 + numbers.value(0.5).abs());
                    let pair = (scale, -scale * (1 << (bits_ - 1)) as f32);
                    crate::test_support::write_affine_pair(setting, block, g, pair);
                }
            }
            let shape = GemvShape::new(format, rows as u32, columns as u32)
                .expect("a plane")
                .with_group_shift(INTERLEAVE_SHIFT)
                .expect("interleaved");
            (shape, upload(device, &resident))
        };
        let (down, down_weights) = plane(rank + injects, width, 0.5 / (1 << bits_) as f32);
        let (up, up_weights) = plane(width, rank, 0.5 / (1 << bits_) as f32);
        let run = |first: usize, rows: usize, folded: bool| {
            let read =
                StreamReadShape::new(rows, hidden, branches, rank, injects, 1e-6).expect("a read");
            assert!(
                kernels.short_read_serves(read, [down, up]),
                "{bits_}/{group}"
            );
            let normed = upload(
                device,
                &bytes(&normed[first * width..(first + rows) * width]),
            );
            let mut half = zeroed(device, read.stream_bytes() / 2);
            let mut low = zeroed(device, read.low_bytes() / 2);
            let mut scalars = zeroed(device, read.scalar_bytes());
            let mut mixed = zeroed(device, read.hidden_bytes());
            let mut copy = zeroed(device, read.hidden_bytes() / 2);
            let go =
                |launch: Result<crate::device::MetalDispatch<'_>, crate::error::MetalError>| {
                    device.run(&[launch.expect("a launch")]).expect("ran");
                };
            go(kernels.convert_f16((rows * width) as u32, &normed, &mut half));
            if folded {
                go(kernels.short_read_down(
                    read,
                    down,
                    &down_weights,
                    &half,
                    &mut low,
                    &mut scalars,
                ));
                go(kernels.short_read_up(
                    read,
                    up,
                    &up_weights,
                    (&low, &normed),
                    (&mut mixed, &mut copy),
                ));
            } else {
                let mut di = zeroed(device, read.di_bytes());
                let mut up_rows = zeroed(device, read.up_bytes());
                go(kernels.gemv_nax_decode(down, rows as u32, &down_weights, &half, &mut di));
                go(sk.stream_mix_scalars(read, &di, (&mut low, true), &mut scalars));
                go(kernels.gemv_nax_decode(up, rows as u32, &up_weights, &low, &mut up_rows));
                go(sk.stream_mix_read_half(read, &up_rows, &normed, &mut mixed, &mut copy));
            }
            (
                halves(&low, rows * rank),
                words(&scalars, rows * injects),
                words(&mixed, rows * hidden),
                halves(&copy, rows * hidden),
            )
        };
        let whole = run(0, most, false);
        for rows in [1_usize, 2, 6, 16, 17, most] {
            assert_eq!(
                run(0, rows, true),
                run(0, rows, false),
                "{bits_}/{group}, {injects} scalars: {rows} rows"
            );
        }
        for row in [0_usize, 3, 15, 16, most - 1] {
            let alone = run(row, 1, true);
            assert!(
                alone.0 == whole.0[row * rank * 2..(row + 1) * rank * 2]
                    && alone.1 == whole.1[row * injects..(row + 1) * injects]
                    && alone.2 == whole.2[row * hidden..(row + 1) * hidden]
                    && alone.3 == whole.3[row * hidden * 2..(row + 1) * hidden * 2],
                "{bits_}/{group}, {injects} scalars: row {row} alone"
            );
        }
        let numbers = whole.2.iter().map(|word| f32::from_bits(*word));
        let finite = numbers.clone().filter(|value| value.is_finite()).count();
        assert!(finite > whole.2.len() / 2 && finite < whole.2.len());
        eprintln!(
            "{bits_}/{group}, {injects} scalars: {finite} finite of {} block inputs, two launches equal four",
            whole.2.len()
        );
    }
}

/// **The read folded over the stream writes today's launches' words** (`stream_write_norm_inverse_f16`,
/// `stream_norm_inverse_f16`, `gemm_affine_mix_read_stream`): at Qwen4-35B-A3B's read over 523 rows, for an 8-bit and a
/// 4-bit affine `up`, the write and the next read's norm that keep each branch's inverse in place of the `f32` normed rows
/// write the stream and the half copy word for word as `stream_write_norm_f16` does (the norm alone as
/// `stream_norm_f16` does), and the read folded over that stream, its gain and inverses writes the block input, its half
/// copy and its bf16 copy as the `f32` road (`stream_mix_read_bf16` over `stream_write_norm_f16`'s normed rows, then
/// `f32_to_f16`) writes them. The stream holds bf16 ties, values near `f32`'s largest, ±∞ and NaN in one row in seven, and
/// a branch of zeros (its inverse `1 / sqrt(eps)`).
#[test]
#[ignore = "runs on the Metal device"]
#[allow(clippy::too_many_lines)]
fn the_read_folded_over_the_stream_writes_todays_launches_words() {
    let opened = match open() {
        Some(opened) => opened,
        None => return,
    };
    let device = &opened.device;
    let kernels = &opened.kernels;
    let sk = compile(&opened);
    let (hidden, branches, rank, rows) = (2048, 4, 256, 523);
    let width = branches * hidden;
    let read = StreamReadShape::new(rows, hidden, branches, rank, branches, 1e-6).expect("a read");
    let mut numbers = Numbers(0x5eed_1ee5);
    let special = [
        f32::from_bits(0x3F80_8000),
        -f32::from_bits(0x3F81_8000),
        1.0e19,
        -3.0e38,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        -0.0,
    ];
    let stream: Vec<f32> = (0..rows * width)
        .map(|at| {
            let (row, branch) = (at / width, (at % width) / hidden);
            if row % 9 == 4 && branch == 2 {
                0.0
            } else if row % 7 == 3 && at % 251 == 0 {
                special[(at / 251) % special.len()]
            } else {
                numbers.value(5.0)
            }
        })
        .collect();
    let y = upload(device, &bytes(&numbers.values(rows * hidden, 4.0)));
    let write_scalars = upload(device, &bytes(&numbers.values(rows * branches, 2.0)));
    let gain = upload(device, &bytes(&numbers.values(width, 1.5)));
    let di = upload(
        device,
        &bytes(&numbers.values(rows * (rank + branches), 6.0)),
    );
    let halves = |buffer: &MetalBuffer, count: usize| buffer.as_bytes()[..count * 2].to_vec();
    // the norm alone, and the write with the norm: today's and the inverses'
    for write in [false, true] {
        let mut plain_stream = upload(device, &bytes(&stream));
        let mut normed = zeroed(device, rows * width * 4);
        let mut plain_half = zeroed(device, rows * width * 2);
        let mut kept_stream = upload(device, &bytes(&stream));
        let mut inverses = zeroed(device, rows * branches * 4);
        let mut kept_half = zeroed(device, rows * width * 2);
        if write {
            device
                .run(&[sk
                    .stream_write_norm(
                        read,
                        &mut plain_stream,
                        &y,
                        &write_scalars,
                        &gain,
                        &mut normed,
                        Some(&mut plain_half),
                    )
                    .expect("the write and norm")])
                .expect("ran");
            device
                .run(&[sk
                    .stream_write_norm_inverse(
                        read,
                        &mut kept_stream,
                        &y,
                        &write_scalars,
                        &gain,
                        (&mut inverses, &mut kept_half),
                    )
                    .expect("the write and norm by inverses")])
                .expect("ran");
        } else {
            device
                .run(&[sk
                    .stream_norm(
                        read,
                        &plain_stream,
                        &gain,
                        &mut normed,
                        Some(&mut plain_half),
                    )
                    .expect("the norm")])
                .expect("ran");
            device
                .run(&[sk
                    .stream_norm_inverse(read, &kept_stream, &gain, (&mut inverses, &mut kept_half))
                    .expect("the norm by inverses")])
                .expect("ran");
        }
        assert_eq!(
            words(&kept_stream, rows * width),
            words(&plain_stream, rows * width),
            "write {write}: the stream"
        );
        assert_eq!(
            halves(&kept_half, rows * width),
            halves(&plain_half, rows * width),
            "write {write}: the normed values' half copy"
        );
        for (bits_, group) in [(8, 64), (4, 32)] {
            let setting = AffineResident::new(bits_, group).expect("an affine setting");
            let format = BlockFormat::Affine(setting);
            let step_bytes = setting.step_bytes();
            let mut resident: Vec<u8> = (0..width * (rank / 128) * step_bytes / 8)
                .flat_map(|_| numbers.next().to_le_bytes())
                .collect();
            for block in resident.chunks_mut(step_bytes) {
                for g in 0..128 / group {
                    let pair = (0.004 + numbers.value(0.002).abs(), numbers.value(0.03));
                    crate::test_support::write_affine_pair(setting, block, g, pair);
                }
            }
            let weights = upload(device, &resident);
            let shape =
                crate::shape::GemmShape::new(format, rows as u32, width as u32, rank as u32)
                    .expect("the up product")
                    .with_group_shift(INTERLEAVE_SHIFT)
                    .expect("interleaved");
            let mut low = zeroed(device, read.low_bytes() / 2);
            let mut scalars = zeroed(device, read.scalar_bytes());
            device
                .run(&[sk
                    .stream_mix_scalars(read, &di, (&mut low, true), &mut scalars)
                    .expect("the scalars")])
                .expect("ran");
            // today's: the `up` rows, the read over the normed rows, the block input's half copy
            let mut up = zeroed(device, rows * width * 4);
            let mut plain = zeroed(device, read.hidden_bytes());
            let mut plain_copy = zeroed(device, read.hidden_bytes() / 2);
            let mut plain_block_half = zeroed(device, read.hidden_bytes() / 2);
            device
                .run(&[kernels
                    .gemm_mpp_f16(shape, &weights, &low, &mut up)
                    .expect("the up product")])
                .expect("ran");
            device
                .run(&[sk
                    .stream_mix_read(read, &up, &normed, &mut plain, Some(&mut plain_copy))
                    .expect("the read")])
                .expect("ran");
            device
                .run(&[kernels
                    .convert_f16((rows * hidden) as u32, &plain, &mut plain_block_half)
                    .expect("the half copy")])
                .expect("ran");
            let mut mixed = zeroed(device, read.hidden_bytes());
            let mut half = zeroed(device, read.hidden_bytes() / 2);
            let mut copy = zeroed(device, read.hidden_bytes() / 2);
            device
                .run(&[kernels
                    .gemm_affine_mix_read_stream(
                        shape,
                        read,
                        &weights,
                        &low,
                        (&kept_stream, &gain, &inverses),
                        (&mut mixed, &mut half, &mut copy),
                        true,
                    )
                    .expect("the read folded over the stream")])
                .expect("ran");
            let block_input = words(&mixed, rows * hidden);
            assert_eq!(
                block_input,
                words(&plain, rows * hidden),
                "write {write}, {bits_}/{group}: the block input"
            );
            assert_eq!(
                halves(&half, rows * hidden),
                halves(&plain_block_half, rows * hidden),
                "write {write}, {bits_}/{group}: its half copy"
            );
            assert_eq!(
                halves(&copy, rows * hidden),
                halves(&plain_copy, rows * hidden),
                "write {write}, {bits_}/{group}: its bf16 copy"
            );
            let nan = block_input
                .iter()
                .filter(|word| f32::from_bits(**word).is_nan())
                .count();
            eprintln!(
                "write {write}, {bits_}/{group}: {} words equal ({nan} NaN)",
                block_input.len()
            );
            assert!(
                nan > 0 && nan < block_input.len() / 2,
                "the fixture reaches NaN in some rows"
            );
        }
    }
}

/// **The gates that write their product's half copy write today's launches' words**: at Qwen4-35B-A3B's 2,048-row
/// prompt pass, the Gated DeltaNet's output norm and gate with its half copy (`stream_norm_gate_f16`, 32 heads of 128) and
/// the attention's sigmoid gate with its half copy (`sigmoid_gate_f16`, 16 heads of 256, the gate beside the query in
/// the projection's rows) and the shared expert's activation with its half copy (`gated_silu_f16`, a width of 512) write
/// the `f32` words `stream_norm_gate_f32`, `sigmoid_gate_f32` and `gated_silu_f32` write, and the half words
/// `f32_to_f16` then writes of them, under values that overflow half (±65,520 and past), ties to even, ±∞ and NaN.
#[test]
#[ignore = "runs on the Metal device"]
fn the_gates_with_their_half_copies_write_todays_launches_words() {
    let opened = match open() {
        Some(opened) => opened,
        None => return,
    };
    let stream = compile(&opened);
    let (device, kernels) = (&opened.device, &opened.kernels);
    let mut numbers = Numbers(0x5eed_0f16);
    let rows = 2_048_usize;
    let special = [
        65_520.0_f32,
        -65_504.0,
        1.0e6,
        f32::from_bits(0x3F80_1000),
        f32::from_bits(0x3F80_3000),
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        -0.0,
        3.0e-8,
    ];
    let mut values = |count: usize, size: f32| -> Vec<f32> {
        (0..count)
            .map(|at| {
                if at % 211 == 0 {
                    special[(at / 211) % special.len()]
                } else {
                    numbers.value(size)
                }
            })
            .collect()
    };
    let halves = |buffer: &MetalBuffer, count: usize| buffer.as_bytes()[..count * 2].to_vec();
    // the Gated DeltaNet's output norm and gate
    let (heads, width) = (32_usize, 128_usize);
    let inner = heads * width;
    let attended = upload(device, &bytes(&values(rows * inner, 30.0)));
    let z = upload(device, &bytes(&values(rows * inner, 8.0)));
    let weight = upload(device, &bytes(&values(width, 40.0)));
    let norm_shape = RmsNormShape::new((rows * heads) as u32, width as u32, 1e-6).expect("a norm");
    let gate_shape = GateShape::new(rows as u32, inner as u32, inner as u32).expect("a gate");
    let mut plain = zeroed(device, rows * inner * 4);
    let mut plain_half = zeroed(device, rows * inner * 2);
    device
        .run(&[stream
            .norm_gate(
                norm_shape,
                gate_shape,
                (&attended, &weight, &z),
                &mut plain,
                None::<&mut MetalBuffer>,
            )
            .expect("the norm and gate")])
        .expect("ran");
    device
        .run(&[kernels
            .convert_f16((rows * inner) as u32, &plain, &mut plain_half)
            .expect("the half copy")])
        .expect("ran");
    let mut with = zeroed(device, rows * inner * 4);
    let mut with_half = zeroed(device, rows * inner * 2);
    device
        .run(&[stream
            .norm_gate(
                norm_shape,
                gate_shape,
                (&attended, &weight, &z),
                &mut with,
                Some(&mut with_half),
            )
            .expect("the norm and gate with its copy")])
        .expect("ran");
    assert_eq!(
        words(&with, rows * inner),
        words(&plain, rows * inner),
        "the gated norm"
    );
    assert_eq!(
        halves(&with_half, rows * inner),
        halves(&plain_half, rows * inner),
        "the gated norm's half copy"
    );
    let overflow = floats(&plain, rows * inner)
        .iter()
        .filter(|value| value.is_finite() && value.abs() > 65_520.0)
        .count();
    // the attention's output gate: the values in place, the gate the second half of each query head's projection
    let (heads, width) = (16_usize, 256_usize);
    let attended_width = heads * width;
    let gate_shape = GateShape::new(
        rows as u32,
        attended_width as u32,
        (2 * attended_width) as u32,
    )
    .expect("a gate");
    let start = values(rows * attended_width, 40_000.0);
    let projection = upload(device, &bytes(&values(rows * 2 * attended_width, 8.0)));
    let mut plain = upload(device, &bytes(&start));
    let mut plain_half = zeroed(device, rows * attended_width * 2);
    device
        .run(&[kernels
            .sigmoid_gate_f32(gate_shape, &projection, &mut plain)
            .expect("the gate")])
        .expect("ran");
    device
        .run(&[kernels
            .convert_f16((rows * attended_width) as u32, &plain, &mut plain_half)
            .expect("the half copy")])
        .expect("ran");
    let mut with = upload(device, &bytes(&start));
    let mut with_half = zeroed(device, rows * attended_width * 2);
    device
        .run(&[kernels
            .sigmoid_gate_f16(gate_shape, &projection, &mut with, &mut with_half)
            .expect("the gate with its copy")])
        .expect("ran");
    assert_eq!(
        words(&with, rows * attended_width),
        words(&plain, rows * attended_width),
        "the sigmoid gate"
    );
    assert_eq!(
        halves(&with_half, rows * attended_width),
        halves(&plain_half, rows * attended_width),
        "the sigmoid gate's half copy"
    );
    let gate_overflow = floats(&plain, rows * attended_width)
        .iter()
        .filter(|value| value.is_finite() && value.abs() > 65_520.0)
        .count();
    // the shared expert's activation (a width of 512): `gated_silu_f16` against `gated_silu_f32` then `f32_to_f16`
    let shared = 512_usize;
    let activation = crate::shape::ElementwiseShape::new((rows * shared) as u32).expect("a shape");
    let gate = upload(device, &bytes(&values(rows * shared, 12.0)));
    let up = upload(device, &bytes(&values(rows * shared, 3_000.0)));
    let mut plain = zeroed(device, rows * shared * 4);
    let mut plain_half = zeroed(device, rows * shared * 2);
    device
        .run(&[kernels
            .gated_silu_f32(activation, &gate, &up, &mut plain)
            .expect("the activation")])
        .expect("ran");
    device
        .run(&[kernels
            .convert_f16((rows * shared) as u32, &plain, &mut plain_half)
            .expect("the half copy")])
        .expect("ran");
    let mut with = zeroed(device, rows * shared * 4);
    let mut with_half = zeroed(device, rows * shared * 2);
    device
        .run(&[kernels
            .gated_silu_convert_f16(activation, &gate, &up, &mut with, &mut with_half)
            .expect("the activation with its copy")])
        .expect("ran");
    assert_eq!(
        words(&with, rows * shared),
        words(&plain, rows * shared),
        "the activation"
    );
    assert_eq!(
        halves(&with_half, rows * shared),
        halves(&plain_half, rows * shared),
        "the activation's half copy"
    );
    eprintln!(
        "words equal: {} gated norm values ({overflow} finite past half's range), {} gated attention values \
         ({gate_overflow} past it), {} shared activations",
        rows * inner,
        rows * attended_width,
        rows * shared
    );
    assert!(
        overflow > 0 && gate_overflow > 0,
        "the fixture reaches half's overflow"
    );
}

// ---- the routed block's prompt pieces, timed (a diagnostic) ----

/// **A pass's slot order** as the engine encodes it: each block's expert counts first where the pass is several blocks
/// (`stream_route_order_count`), then the order; the device seconds of the two.
fn run_order(
    device: &MetalDevice,
    stream: &StreamKernels,
    shape: RoutedShape,
    ids: &MetalBuffer,
    [order, slot_of, offsets, work, items]: [&mut MetalBuffer; 5],
) -> f64 {
    let mut counts = zeroed(device, shape.order_count_bytes());
    let mut seconds = 0.0;
    if shape.order_blocks() > 1 {
        seconds += device
            .run(&[stream
                .order_count(shape, ids, &mut counts)
                .expect("the counts")])
            .expect("ran")
            .gpu_seconds;
    }
    seconds
        + device
            .run(&[stream
                .order(shape, (ids, &counts), order, slot_of, offsets, work, items)
                .expect("the order")])
            .expect("ran")
            .gpu_seconds
}

/// A random MLX affine stack of `experts` planes of `rows × columns` in the interleaved layout, its bf16 pairs a scale
/// of 0.004 to 0.006 and a bias within ±0.03, its codes random: only its resident bytes (a timing reads no values).
fn random_affine_stack(
    numbers: &mut Numbers,
    setting: AffineResident,
    experts: usize,
    rows: usize,
    columns: usize,
) -> Vec<u8> {
    let steps = columns / 128;
    let step_bytes = setting.step_bytes();
    let mut resident = vec![0_u8; experts * rows * steps * step_bytes];
    for chunk in resident.chunks_mut(8) {
        let word = numbers.next().to_le_bytes();
        chunk.copy_from_slice(&word[..chunk.len()]);
    }
    for step in resident.chunks_mut(step_bytes) {
        for g in 0..128 / setting.group() {
            crate::test_support::write_affine_pair(
                setting,
                step,
                g,
                (0.004 + numbers.value(0.002).abs(), numbers.value(0.03)),
            );
        }
    }
    resident
}

/// The median of `samples` device times in microseconds.
fn median_us(mut samples: Vec<f64>) -> f64 {
    samples.sort_by(f64::total_cmp);
    samples[samples.len() / 2] * 1e6
}

/// FNV-1a over `bytes`: a digest that tells two runs' words apart.
fn digest(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325_u64, |hash, byte| {
        (hash ^ u64::from(*byte)).wrapping_mul(0x0100_0000_01b3)
    })
}

/// **The routed block's prompt pieces timed one by one** (a diagnostic, never a gate): Qwen4-35B-A3B's shape (2,048
/// hidden, 256 experts, eight a row, 512 wide, 4-bit group-64 stacks with bf16 pairs) at 2,048 and 8,192 rows, each
/// piece's median device time over 40 runs after 5 warm-ups (`ROUTEDPIECE`), and a digest of each piece's words
/// (`ROUTEDDIGEST`) so two builds' words can be compared. Run alone with `--nocapture`.
#[test]
#[ignore = "a timing, not a check: run alone with --nocapture"]
fn routed_prompt_pieces_speed() {
    let opened = match open() {
        Some(opened) => opened,
        None => return,
    };
    let stream_kernels = compile(&opened);
    let (device, kernels) = (&opened.device, &opened.kernels);
    let (hidden, experts, top_k, width) = (2048_usize, 256_usize, 8_usize, 512_usize);
    let setting = AffineResident::new(4, 64)
        .expect("affine 4/64")
        .with_header(AffineScaleEncoding::Bf16);
    let format = BlockFormat::Affine(setting);
    let mut numbers = Numbers(0x5eed_d0d0);
    let gate_planes = upload(
        device,
        &random_affine_stack(&mut numbers, setting, experts, width, hidden),
    );
    let up_planes = upload(
        device,
        &random_affine_stack(&mut numbers, setting, experts, width, hidden),
    );
    let down_planes = upload(
        device,
        &random_affine_stack(&mut numbers, setting, experts, hidden, width),
    );
    let stacks = [
        ExpertStack::of(&expert_plane(format, width, hidden), format).expect("gate"),
        ExpertStack::of(&expert_plane(format, width, hidden), format).expect("up"),
        ExpertStack::of(&expert_plane(format, hidden, width), format).expect("down"),
    ];
    // the router's weights are a release's bf16 words (exact as `f32`)
    let router: Vec<f32> = numbers
        .values(experts * hidden, 0.05)
        .iter()
        .map(|value| f32::from_bits(value.to_bits() & 0xffff_0000))
        .collect();
    let router = upload(device, &bytes(&router));
    let shared_gate = upload(device, &bytes(&numbers.values(hidden, 0.05)));
    const RUNS: usize = 40;
    const WARM: usize = 15;
    let time = |what: &str, rows: usize, dispatch: &mut dyn FnMut() -> f64| {
        for _ in 0..WARM {
            dispatch();
        }
        let samples: Vec<f64> = (0..RUNS).map(|_| dispatch()).collect();
        eprintln!(
            "ROUTEDPIECE {what} rows={rows}: {:.1} us",
            median_us(samples)
        );
    };
    for rows in [2048_usize, 8192] {
        let shape = RoutedShape::new(rows, hidden, experts, top_k, width).expect("a routed block");
        let input = numbers.values(rows * hidden, 1.0);
        let x = upload(device, &bytes(&input));
        let x_bf16 = upload(device, &bf16_copy(&input));
        let mut logits = zeroed(device, shape.logits_bytes());
        let mut logits_bf16 = zeroed(device, shape.logits_bytes());
        time("router_logits_f32", rows, &mut || {
            device
                .run(&[stream_kernels
                    .route_logits(shape, true, &x, &router, &shared_gate, &mut logits)
                    .expect("the logits")])
                .expect("ran")
                .gpu_seconds
        });
        time("router_logits_bf16_road", rows, &mut || {
            device
                .run(&[kernels
                    .route_logits_prompt_bf16(
                        shape,
                        &x_bf16,
                        &router,
                        &shared_gate,
                        &mut logits_bf16,
                    )
                    .expect("the logits")])
                .expect("ran")
                .gpu_seconds
        });
        eprintln!(
            "ROUTEDDIGEST router_logits_f32 rows={rows}: {:016x}",
            digest(&logits.as_bytes()[..shape.logits_bytes()])
        );
        eprintln!(
            "ROUTEDDIGEST router_logits_bf16_road rows={rows}: {:016x}",
            digest(&logits_bf16.as_bytes()[..shape.logits_bytes()])
        );
        let (mut ids, mut weights, mut gates) = (
            zeroed(device, shape.slot_bytes()),
            zeroed(device, shape.slot_bytes()),
            zeroed(device, shape.gate_bytes()),
        );
        time("route", rows, &mut || {
            device
                .run(&[stream_kernels
                    .route(shape, &logits, &mut ids, &mut weights, &mut gates)
                    .expect("the route")])
                .expect("ran")
                .gpu_seconds
        });
        let (mut order, mut slot_of, mut offsets, mut work, mut items) = (
            zeroed(device, shape.slot_bytes()),
            zeroed(device, shape.slot_bytes()),
            zeroed(device, shape.offset_bytes()),
            zeroed(device, shape.work_bytes()),
            zeroed(device, 4),
        );
        time("order", rows, &mut || {
            run_order(
                device,
                &stream_kernels,
                shape,
                &ids,
                [
                    &mut order,
                    &mut slot_of,
                    &mut offsets,
                    &mut work,
                    &mut items,
                ],
            )
        });
        let item_count = words(&items, 1)[0] as usize;
        for (what, buffer, length) in [
            ("order", &order, shape.slot_bytes()),
            ("slot_of", &slot_of, shape.slot_bytes()),
            ("offsets", &offsets, shape.offset_bytes()),
            ("work", &work, item_count * 12),
        ] {
            eprintln!(
                "ROUTEDDIGEST {what} rows={rows}: {:016x}",
                digest(&buffer.as_bytes()[..length])
            );
        }
        let mut activated = zeroed(device, shape.slots() * width * 2);
        time("expert_gate_up", rows, &mut || {
            device
                .run(&[kernels
                    .expert_gate_up_prompt(
                        shape,
                        (stacks[0], stacks[1]),
                        (&gate_planes, &up_planes),
                        &x_bf16,
                        (&order, &offsets),
                        &mut activated,
                        ExpertOperands::Bf16,
                    )
                    .expect("the gate and up products")])
                .expect("ran")
                .gpu_seconds
        });
        eprintln!(
            "ROUTEDDIGEST expert_gate_up rows={rows}: {:016x}",
            digest(&activated.as_bytes()[..shape.slots() * width * 2])
        );
        let mut outputs = zeroed(device, shape.output_bytes());
        time("expert_down_f32", rows, &mut || {
            device
                .run(&[kernels
                    .expert_down_prompt(
                        shape,
                        stacks[2],
                        &down_planes,
                        &activated,
                        &offsets,
                        &mut outputs,
                        (ExpertOperands::Bf16, false),
                    )
                    .expect("the down product")])
                .expect("ran")
                .gpu_seconds
        });
        eprintln!(
            "ROUTEDDIGEST expert_down_f32 rows={rows}: {:016x}",
            digest(&outputs.as_bytes()[..shape.output_bytes()])
        );
        let mut outputs_bf16 = zeroed(device, shape.output_bytes() / 2);
        time("expert_down_bf16_road", rows, &mut || {
            device
                .run(&[kernels
                    .expert_down_prompt(
                        shape,
                        stacks[2],
                        &down_planes,
                        &activated,
                        &offsets,
                        &mut outputs_bf16,
                        (ExpertOperands::Bf16, true),
                    )
                    .expect("the down product")])
                .expect("ran")
                .gpu_seconds
        });
        let shared = upload(device, &bytes(&numbers.values(rows * hidden, 1.0)));
        let shared_bf16 = upload(device, &bf16_copy(&floats(&shared, rows * hidden)));
        let mut combined = zeroed(device, shape.hidden_bytes());
        time("combine_f32", rows, &mut || {
            device
                .run(&[stream_kernels
                    .combine(
                        shape,
                        &outputs,
                        &slot_of,
                        &weights,
                        &shared,
                        &gates,
                        &mut combined,
                    )
                    .expect("the combine")])
                .expect("ran")
                .gpu_seconds
        });
        time("combine_bf16_road", rows, &mut || {
            device
                .run(&[stream_kernels
                    .combine_bf16(
                        shape,
                        &outputs_bf16,
                        &slot_of,
                        &weights,
                        &shared_bf16,
                        &gates,
                        &mut combined,
                    )
                    .expect("the combine")])
                .expect("ran")
                .gpu_seconds
        });
    }
}

/// **The prompt expert tiles are no less accurate than the tiles they replaced** (series item (d), 2026-12-13; the
/// default road's tiles, bf16 operands since the ADR-0050 amendment of 2026-12-10): at Qwen4-35B-A3B's expert shape
/// (2,048 by 512, eight of sixteen experts a row, 4-bit group 64 with bf16 pairs) over 300 rows, the activated rows
/// against the `f64` SwiGLU of the `f64` gate and up products of the `f32` rows, and the down product's rows against the
/// `f64` product of the device's own activated rows: the worst distance and the RMS of each, which may not pass the
/// figures the replaced 64-row tiles measured (each rounded up in its last digit). The figures are printed
/// (`EXPERTACCURACY`).
#[test]
#[ignore = "runs on the Metal device"]
fn the_prompt_expert_tiles_are_no_less_accurate() {
    // the replaced 64-row tiles' figures over this fixture (2026-12-13, each rounded up in its last digit)
    const REPLACED_ACTIVATED_WORST: f64 = 8.151e-2;
    const REPLACED_ACTIVATED_RMS: f64 = 3.544e-3;
    const REPLACED_DOWN_WORST: f64 = 1.898e-1;
    const REPLACED_DOWN_RMS: f64 = 3.700e-3;
    let opened = match open() {
        Some(opened) => opened,
        None => return,
    };
    let (device, kernels) = (&opened.device, &opened.kernels);
    let (hidden, experts, top_k, width, rows) =
        (2048_usize, 16_usize, 8_usize, 512_usize, 300_usize);
    let setting = AffineResident::new(4, 64)
        .expect("affine 4/64")
        .with_header(AffineScaleEncoding::Bf16);
    let format = BlockFormat::Affine(setting);
    let mut numbers = Numbers(0x5eed_acc7);
    let gate = expert_stack(&mut numbers, format, experts, width, hidden);
    let up = expert_stack(&mut numbers, format, experts, width, hidden);
    let down = expert_stack(&mut numbers, format, experts, hidden, width);
    let input = numbers.values(rows * hidden, 1.0);
    // each row's eight experts, ascending
    let ids: Vec<u32> = (0..rows)
        .flat_map(|_| {
            let mut chosen: Vec<u32> = Vec::with_capacity(top_k);
            while chosen.len() < top_k {
                let expert = (numbers.next() % experts as u64) as u32;
                if !chosen.contains(&expert) {
                    chosen.push(expert);
                }
            }
            chosen.sort_unstable();
            chosen
        })
        .collect();
    let routed = routed_order(&ids, top_k, experts, EXPERT_TOKENS).expect("an order");
    let shape = RoutedShape::new(rows, hidden, experts, top_k, width).expect("a routed block");
    let stacks = [
        ExpertStack::of(&expert_plane(format, width, hidden), format).expect("gate"),
        ExpertStack::of(&expert_plane(format, width, hidden), format).expect("up"),
        ExpertStack::of(&expert_plane(format, hidden, width), format).expect("down"),
    ];
    let to_bytes =
        |values: &[u32]| -> Vec<u8> { values.iter().flat_map(|v| v.to_le_bytes()).collect() };
    let order = upload(device, &to_bytes(&routed.order));
    let offsets = upload(device, &to_bytes(&routed.offsets));
    let x = upload(device, &bf16_copy(&input));
    let (gate_planes, up_planes, down_planes) = (
        upload(device, &gate.0),
        upload(device, &up.0),
        upload(device, &down.0),
    );
    let mut activated = zeroed(device, shape.slots() * width * 2);
    let mut outputs = zeroed(device, shape.output_bytes());
    device
        .run(&[kernels
            .expert_gate_up_prompt(
                shape,
                (stacks[0], stacks[1]),
                (&gate_planes, &up_planes),
                &x,
                (&order, &offsets),
                &mut activated,
                ExpertOperands::Bf16,
            )
            .expect("the gate and up products")])
        .expect("ran");
    device
        .run(&[kernels
            .expert_down_prompt(
                shape,
                stacks[2],
                &down_planes,
                &activated,
                &offsets,
                &mut outputs,
                (ExpertOperands::Bf16, false),
            )
            .expect("the down product")])
        .expect("ran");
    let activated = bf16s(&activated, shape.slots() * width);
    let outputs = floats(&outputs, shape.slots() * hidden);
    let dot = |w: &[f32], v: &[f32]| -> f64 {
        w.iter()
            .zip(v)
            .map(|(a, b)| f64::from(*a) * f64::from(*b))
            .sum()
    };
    let (mut activated_worst, mut activated_squares) = (0.0_f64, 0.0_f64);
    let (mut down_worst, mut down_squares) = (0.0_f64, 0.0_f64);
    for (position, slot) in routed.order.iter().enumerate() {
        let (row, expert) = (*slot as usize / top_k, ids[*slot as usize] as usize);
        let x = &input[row * hidden..(row + 1) * hidden];
        for c in 0..width {
            let at = (expert * width + c) * hidden;
            let g = dot(&gate.1[at..at + hidden], x);
            let u = dot(&up.1[at..at + hidden], x);
            let want = g / (1.0 + (-g).exp()) * u;
            let d = (f64::from(activated[position * width + c]) - want).abs();
            activated_worst = activated_worst.max(d);
            activated_squares += d * d;
        }
        let a = &activated[position * width..(position + 1) * width];
        for c in 0..hidden {
            let at = (expert * hidden + c) * width;
            let want = dot(&down.1[at..at + width], a);
            let d = (f64::from(outputs[position * hidden + c]) - want).abs();
            down_worst = down_worst.max(d);
            down_squares += d * d;
        }
    }
    let activated_rms = (activated_squares / (shape.slots() * width) as f64).sqrt();
    let down_rms = (down_squares / (shape.slots() * hidden) as f64).sqrt();
    eprintln!(
        "EXPERTACCURACY activated worst {activated_worst:.4e} RMS {activated_rms:.4e}; down worst {down_worst:.4e} \
         RMS {down_rms:.4e}"
    );
    assert!(
        activated_worst <= REPLACED_ACTIVATED_WORST && activated_rms <= REPLACED_ACTIVATED_RMS,
        "the gate and up tiles are less accurate than the tiles they replaced"
    );
    assert!(
        down_worst <= REPLACED_DOWN_WORST && down_rms <= REPLACED_DOWN_RMS,
        "the down tiles are less accurate than the tiles they replaced"
    );
}

/// A pass's slot order for `rows` rows of `top_k` distinct experts of `experts` each, ascending, drawn from `numbers`
/// (skewed: a third of the slots land on the first eighth of the experts, as a model's router favours some), uploaded:
/// `(order, offsets)` and the host's order.
fn drawn_order(
    numbers: &mut Numbers,
    device: &MetalDevice,
    rows: usize,
    experts: usize,
    top_k: usize,
) -> (
    MetalBuffer,
    MetalBuffer,
    tenta_schedule::routed::RoutedOrder,
) {
    let ids: Vec<u32> = (0..rows)
        .flat_map(|_| {
            let mut chosen: Vec<u32> = Vec::with_capacity(top_k);
            while chosen.len() < top_k {
                let draw = numbers.next();
                let expert = if draw.is_multiple_of(3) {
                    ((draw >> 8) % (experts as u64 / 8).max(1)) as u32
                } else {
                    ((draw >> 8) % experts as u64) as u32
                };
                if !chosen.contains(&expert) {
                    chosen.push(expert);
                }
            }
            chosen.sort_unstable();
            chosen
        })
        .collect();
    let routed = routed_order(&ids, top_k, experts, EXPERT_TOKENS).expect("an order");
    let to_bytes =
        |values: &[u32]| -> Vec<u8> { values.iter().flat_map(|v| v.to_le_bytes()).collect() };
    (
        upload(device, &to_bytes(&routed.order)),
        upload(device, &to_bytes(&routed.offsets)),
        routed,
    )
}

/// **The slot order spread over a threadgroup a block is the host's definition at every pass width** (series item (d),
/// 2026-12-13): `stream_route_order_count` then `stream_route_order` over passes of 1 to 8,192 rows of eight experts of
/// 256 (one block, its edge, a block and a slot past it, and up to 64 blocks), routed with a skew, write
/// `tenta_schedule::routed::routed_order`'s order, each slot's position, the offsets and the work list word for word.
#[test]
#[ignore = "runs on the Metal device"]
fn the_slot_order_over_blocks_is_the_definitions_at_every_width() {
    let opened = match open() {
        Some(opened) => opened,
        None => return,
    };
    let stream_kernels = compile(&opened);
    let device = &opened.device;
    let (hidden, experts, top_k, width) = (2048_usize, 256_usize, 8_usize, 512_usize);
    let mut numbers = Numbers(0x5eed_0bde);
    let to_bytes =
        |values: &[u32]| -> Vec<u8> { values.iter().flat_map(|v| v.to_le_bytes()).collect() };
    for rows in [1_usize, 2, 127, 128, 129, 300, 2048, 8191, 8192] {
        let ids: Vec<u32> = (0..rows)
            .flat_map(|_| {
                let mut chosen: Vec<u32> = Vec::with_capacity(top_k);
                while chosen.len() < top_k {
                    let draw = numbers.next();
                    let expert = if draw.is_multiple_of(3) {
                        ((draw >> 8) % (experts as u64 / 8)) as u32
                    } else {
                        ((draw >> 8) % experts as u64) as u32
                    };
                    if !chosen.contains(&expert) {
                        chosen.push(expert);
                    }
                }
                chosen.sort_unstable();
                chosen
            })
            .collect();
        let want = routed_order(&ids, top_k, experts, EXPERT_TOKENS).expect("an order");
        let shape = RoutedShape::new(rows, hidden, experts, top_k, width).expect("a routed block");
        let ids = upload(device, &to_bytes(&ids));
        let (mut order, mut slot_of, mut offsets, mut work, mut items) = (
            zeroed(device, shape.slot_bytes()),
            zeroed(device, shape.slot_bytes()),
            zeroed(device, shape.offset_bytes()),
            zeroed(device, shape.work_bytes()),
            zeroed(device, 4),
        );
        run_order(
            device,
            &stream_kernels,
            shape,
            &ids,
            [
                &mut order,
                &mut slot_of,
                &mut offsets,
                &mut work,
                &mut items,
            ],
        );
        let slots = shape.slots();
        assert_eq!(words(&order, slots), want.order, "{rows} rows: the order");
        assert_eq!(
            words(&slot_of, slots),
            want.slot_of,
            "{rows} rows: each slot's position"
        );
        assert_eq!(
            words(&offsets, experts + 1),
            want.offsets,
            "{rows} rows: the offsets"
        );
        assert_eq!(
            words(&items, 1)[0] as usize,
            want.work.len(),
            "{rows} rows: the items"
        );
        let want_work: Vec<u32> = want
            .work
            .iter()
            .flat_map(|item| [item.expert, item.first, item.count])
            .collect();
        assert_eq!(
            words(&work, want_work.len()),
            want_work,
            "{rows} rows: the work list"
        );
    }
}

/// **Every matrix-unit expert tile height and layout answers one word** (series item (d), 2026-12-13): at Qwen4-35B-A3B's
/// expert shape (2,048 by 512, 64 experts, eight a row, 4-bit group 64 with bf16 pairs) over passes of 1, 37, 300 and
/// 2,048 rows routed with a skew, MLX's tile of 64, 96 and 128 sorted positions in MLX's layout and oMLX's tile-on-x
/// layout (`NAXE_TILE_TUNING`), and the engine's own tile, write the same activated rows and the same down outputs,
/// `f32` and bf16, bit for bit, and each bf16 output is its `f32` output rounded once to nearest even: a slot's words
/// are a function of its row and its expert, never of the tile that carried it.
#[test]
#[ignore = "runs on the Metal device"]
fn the_prompt_expert_tiles_answer_one_word_at_every_height() {
    let opened = match open() {
        Some(opened) => opened,
        None => return,
    };
    let (device, kernels) = (&opened.device, &opened.kernels);
    let (hidden, experts, top_k, width) = (2048_usize, 64_usize, 8_usize, 512_usize);
    let setting = AffineResident::new(4, 64)
        .expect("affine 4/64")
        .with_header(AffineScaleEncoding::Bf16);
    let format = BlockFormat::Affine(setting);
    let tiles = crate::kernels::KernelSet::expert_tile_tuning(device, setting).expect("the tiles");
    let mut numbers = Numbers(0x5eed_7113);
    let gate = upload(
        device,
        &random_affine_stack(&mut numbers, setting, experts, width, hidden),
    );
    let up = upload(
        device,
        &random_affine_stack(&mut numbers, setting, experts, width, hidden),
    );
    let down = upload(
        device,
        &random_affine_stack(&mut numbers, setting, experts, hidden, width),
    );
    let stacks = [
        ExpertStack::of(&expert_plane(format, width, hidden), format).expect("gate"),
        ExpertStack::of(&expert_plane(format, hidden, width), format).expect("down"),
    ];
    for rows in [1_usize, 37, 300, 2048] {
        let shape = RoutedShape::new(rows, hidden, experts, top_k, width).expect("a routed block");
        let x = upload(device, &bf16_copy(&numbers.values(rows * hidden, 1.0)));
        let (order, offsets, _) = drawn_order(&mut numbers, device, rows, experts, top_k);
        let run = |pipelines: Option<&[crate::device::MetalPipeline; 3]>,
                   tile: crate::stream_shape::ExpertTile|
         -> (Vec<u8>, Vec<u8>, Vec<u8>) {
            let mut activated = zeroed(device, shape.slots() * width * 2);
            let mut outputs = zeroed(device, shape.output_bytes());
            let mut halves = zeroed(device, shape.output_bytes() / 2);
            let gate_up = match pipelines {
                Some(pipelines) => crate::kernels::expert_gate_up_prompt_on(
                    &pipelines[0],
                    shape,
                    (stacks[0], stacks[0]),
                    (&gate, &up),
                    (&x, 2),
                    (&order, &offsets),
                    &mut activated,
                    (ExpertOperands::Bf16, tile),
                ),
                None => kernels.expert_gate_up_prompt(
                    shape,
                    (stacks[0], stacks[0]),
                    (&gate, &up),
                    &x,
                    (&order, &offsets),
                    &mut activated,
                    ExpertOperands::Bf16,
                ),
            };
            device
                .run(&[gate_up.expect("the gate and up tiles")])
                .expect("ran");
            for (bf16_out, out) in [(false, &mut outputs), (true, &mut halves)] {
                let launch = match pipelines {
                    Some(pipelines) => crate::kernels::expert_down_prompt_on(
                        &pipelines[if bf16_out { 2 } else { 1 }],
                        shape,
                        stacks[1],
                        (&down, &activated, &offsets),
                        out,
                        (ExpertOperands::Bf16, tile, bf16_out),
                    ),
                    None => kernels.expert_down_prompt(
                        shape,
                        stacks[1],
                        &down,
                        &activated,
                        &offsets,
                        out,
                        (ExpertOperands::Bf16, bf16_out),
                    ),
                };
                device.run(&[launch.expect("the down tiles")]).expect("ran");
            }
            (
                activated.as_bytes()[..shape.slots() * width * 2].to_vec(),
                outputs.as_bytes()[..shape.output_bytes()].to_vec(),
                halves.as_bytes()[..shape.output_bytes() / 2].to_vec(),
            )
        };
        let engine = run(None, crate::stream_shape::ExpertTile::MATRIX);
        // each bf16 output is its `f32` output rounded once
        let floats_out: Vec<f32> = engine
            .1
            .as_chunks::<4>()
            .0
            .iter()
            .map(|word| f32::from_le_bytes(*word))
            .collect();
        assert_eq!(
            engine.2,
            bf16_copy(&floats_out),
            "rows {rows}: the bf16 outputs are the f32 outputs rounded"
        );
        for (tile, pipelines) in &tiles {
            let answer = run(Some(pipelines), *tile);
            assert!(
                answer.0 == engine.0,
                "rows {rows}, {tile:?}: the activated rows"
            );
            assert!(
                answer.1 == engine.1,
                "rows {rows}, {tile:?}: the down outputs"
            );
            assert!(
                answer.2 == engine.2,
                "rows {rows}, {tile:?}: the bf16 down outputs"
            );
        }
        eprintln!(
            "rows {rows}: {} tiles answer the engine's words",
            tiles.len()
        );
    }
}

/// **The matrix-unit expert tiles' heights and layouts timed** (a diagnostic, never a gate): Qwen4-35B-A3B's shape (256
/// experts) at 2,048 and 8,192 rows routed with a skew, each tile's gate and up and down medians over 30 runs after 10
/// warm-ups, the variants alternated run by run (`EXPERTTILE`).
#[test]
#[ignore = "a timing, not a check: run alone with --nocapture"]
fn prompt_expert_tile_heights_speed() {
    let opened = match open() {
        Some(opened) => opened,
        None => return,
    };
    let device = &opened.device;
    let (hidden, experts, top_k, width) = (2048_usize, 256_usize, 8_usize, 512_usize);
    let setting = AffineResident::new(4, 64)
        .expect("affine 4/64")
        .with_header(AffineScaleEncoding::Bf16);
    let format = BlockFormat::Affine(setting);
    let tiles = crate::kernels::KernelSet::expert_tile_tuning(device, setting).expect("the tiles");
    let mut numbers = Numbers(0x5eed_7114);
    let gate = upload(
        device,
        &random_affine_stack(&mut numbers, setting, experts, width, hidden),
    );
    let up = upload(
        device,
        &random_affine_stack(&mut numbers, setting, experts, width, hidden),
    );
    let down = upload(
        device,
        &random_affine_stack(&mut numbers, setting, experts, hidden, width),
    );
    let stacks = [
        ExpertStack::of(&expert_plane(format, width, hidden), format).expect("gate"),
        ExpertStack::of(&expert_plane(format, hidden, width), format).expect("down"),
    ];
    for rows in [2048_usize, 8192] {
        let shape = RoutedShape::new(rows, hidden, experts, top_k, width).expect("a routed block");
        let x = upload(device, &bf16_copy(&numbers.values(rows * hidden, 1.0)));
        let (order, offsets, _) = drawn_order(&mut numbers, device, rows, experts, top_k);
        let mut activated = zeroed(device, shape.slots() * width * 2);
        let mut outputs = zeroed(device, shape.output_bytes());
        let mut samples = vec![[Vec::new(), Vec::new(), Vec::new()]; tiles.len()];
        for run in 0..40 {
            for (index, (tile, pipelines)) in tiles.iter().enumerate() {
                let seconds = [
                    device
                        .run(&[crate::kernels::expert_gate_up_prompt_on(
                            &pipelines[0],
                            shape,
                            (stacks[0], stacks[0]),
                            (&gate, &up),
                            (&x, 2),
                            (&order, &offsets),
                            &mut activated,
                            (ExpertOperands::Bf16, *tile),
                        )
                        .expect("the gate and up tiles")])
                        .expect("ran")
                        .gpu_seconds,
                    device
                        .run(&[crate::kernels::expert_down_prompt_on(
                            &pipelines[1],
                            shape,
                            stacks[1],
                            (&down, &activated, &offsets),
                            &mut outputs,
                            (ExpertOperands::Bf16, *tile, false),
                        )
                        .expect("the down tiles")])
                        .expect("ran")
                        .gpu_seconds,
                    device
                        .run(&[crate::kernels::expert_down_prompt_on(
                            &pipelines[2],
                            shape,
                            stacks[1],
                            (&down, &activated, &offsets),
                            &mut outputs,
                            (ExpertOperands::Bf16, *tile, true),
                        )
                        .expect("the down tiles")])
                        .expect("ran")
                        .gpu_seconds,
                ];
                if run >= 10 {
                    for (piece, second) in seconds.into_iter().enumerate() {
                        samples[index][piece].push(second);
                    }
                }
            }
        }
        for ((tile, _), [gate_up, down, down_bf16]) in tiles.iter().zip(samples) {
            eprintln!(
                "EXPERTTILE rows={rows} height={} fragments={} columns={} across={}: gate_up {:.1} us, down f32 {:.1} us, \
                 down bf16 {:.1} us",
                tile.height,
                tile.fragments,
                tile.column_groups,
                tile.across,
                median_us(gate_up),
                median_us(down),
                median_us(down_bf16)
            );
        }
    }
}

/// **The seats forms of a step of several seats are each run's own launch, bit for bit** (series 2 of the decode step):
/// for passes of 2, 3, 8 and 128 runs (one row a run, and two a run at three), the key/value append of every run in one
/// launch (`stream_kv_append_rows_f16`) writes the cache `kv_append_paged_f16` of each run writes; the indexer's prep and
/// ring over every run (`stream_qsa_prep_seats_f32`, `stream_qsa_ring_seats_f32`, each run's ring its own buffer by its
/// address) write the queries, the index lane and the rings `stream_qsa_prep_f32` and `stream_qsa_ring_f32` of each run
/// write; and the Gated DeltaNet's prework and delta rule over every run (`gdn_prework_seats_f32`,
/// `gated_delta_w128_*_parts_seats`, each window and state its own buffer) write the rows, windows and states
/// `gdn_prework_f32` and `gated_delta_w128_*_parts` of each run write, on a half state and a `f32` one. Where every
/// run is one row the preps write the rings themselves and no ring launch runs (`StreamRows::rings_in_prep`, as the
/// engine runs them); the rings they leave are the ring launch's alone over the rings the pass found. A mixed pass, a
/// one-row seat beside a run over positions 2 to 4, keeps the ring launch (its key/value append and indexer only).
/// Mutations: the seats prep reading its ring at record zero of every place fails it; so does a prep that writes no
/// ring where `ring_inside` asks it, and `rings_in_prep` asking any run where it asks every run.
#[test]
#[ignore = "runs on the Metal device"]
#[allow(clippy::too_many_lines, clippy::needless_range_loop)]
fn the_seats_forms_are_each_runs_own_launch_bit_for_bit() {
    use crate::device::{MetalView, MetalViewMut};
    use crate::shape::{ConvShape, KvPaging, KvPlane, PagedAppendShape, PreworkShape};
    use crate::stream_pass_shape::{
        QSA_LANE_BLOCK_BYTES, QSA_PROJECTED, QSA_RING_VALUES, QsaShape, StreamRows, StreamSeatRun,
        qsa_turns,
    };
    let mut opened = match open() {
        Some(opened) => opened,
        None => return,
    };
    let stream = compile(&opened);
    // the batched path must run here: every device the backend opens has Metal 3's device addresses (the M-class
    // floor), so a probe that answers none is a fault, never a skip (a failed probe allocation already failed the compile)
    assert!(
        stream.seats_bind(),
        "the seats forms' probe answered no device address on a device with Metal 3"
    );
    let mut numbers = Numbers(0x5eed_5ea7);
    let (pool, kv, entries) = (16_usize, 512_usize, 16_usize);
    let theta = 1.0e7_f32;
    let epsilon = 1e-6_f32;
    for sizes in [
        vec![1_usize; 2],
        vec![1; 3],
        vec![2; 3],
        vec![1; 8],
        vec![1; 128],
        vec![1, 3],
    ] {
        let runs = sizes.len();
        let count: usize = sizes.iter().sum();
        let starts: Vec<usize> = sizes
            .iter()
            .scan(0, |at, &rows| {
                let first = *at;
                *at += rows;
                Some(first)
            })
            .collect();
        let per_run = sizes[0];
        let uniform = sizes.iter().all(|&rows| rows == per_run);
        let label = if uniform {
            format!("{runs} runs of {per_run}")
        } else {
            format!("runs of {sizes:?}")
        };
        // run `r` at its own position (some rows closing their block of four, some not), its table row `r * entries`;
        // the mixed pass a one-row seat beside a run over positions 2 to 4, which closes its block at 3 and opens the
        // next at 4 (the slot of position 0, which the closing row reads)
        let firsts: Vec<usize> = if uniform {
            (0..runs).map(|r| 61 + 5 * r % 150).collect()
        } else {
            vec![61, 2]
        };
        let pool_blocks = runs * entries;
        let mut table = vec![0_u32; pool_blocks];
        for r in 0..runs {
            for e in 0..entries {
                table[r * entries + e] = ((e * runs + r) % pool_blocks) as u32;
            }
        }
        let table = upload(&opened.device, &crate::stream_shape::words(&table));
        let row_of = |r: usize| (r * entries * 4, entries * 4);
        let seat_runs: Vec<StreamSeatRun> = (0..runs)
            .map(|r| StreamSeatRun {
                first_position: firsts[r] as u32,
                rows: sizes[r] as u32,
                record: r as u32,
                table: (r * entries) as u32,
            })
            .collect();
        let seat_rows = StreamRows::new(&seat_runs).expect("the pass's rows");
        let seat_rows_buffer = upload(&opened.device, &seat_rows.bytes());
        let own_rows: Vec<StreamRows> = (0..runs)
            .map(|r| {
                StreamRows::new(&[StreamSeatRun {
                    record: 0,
                    table: 0,
                    ..seat_runs[r]
                }])
                .expect("a run's rows")
            })
            .collect();
        let (device, kernels) = (&opened.device, &opened.kernels);
        // ---- the key/value append ----
        let paging = KvPaging::new(kv as u32, pool as u32, pool_blocks as u32).expect("a paging");
        let keys = upload(device, &bytes(&numbers.values(count * kv, 2.0)));
        let values = upload(device, &bytes(&numbers.values(count * kv, 2.0)));
        let cache_bytes = paging.key_cache_bytes();
        let (mut apart_keys, mut apart_values) =
            (zeroed(device, cache_bytes), zeroed(device, cache_bytes));
        for r in 0..runs {
            let append = PagedAppendShape::new(paging, firsts[r] as u32, sizes[r] as u32)
                .expect("an append");
            let (at, length) = (starts[r] * kv * 4, sizes[r] * kv * 4);
            for (source, cache, plane) in [
                (&keys, &mut apart_keys, KvPlane::Key),
                (&values, &mut apart_values, KvPlane::Value),
            ] {
                device
                    .run(&[kernels
                        .kv_append_paged(
                            append,
                            plane,
                            MetalView::new(source, at, length).expect("a view"),
                            MetalView::new(&table, row_of(r).0, row_of(r).1).expect("a row"),
                            cache,
                        )
                        .expect("an append")])
                    .expect("ran");
            }
        }
        let (mut together_keys, mut together_values) =
            (zeroed(device, cache_bytes), zeroed(device, cache_bytes));
        device
            .run(&[stream
                .kv_append_rows(
                    paging,
                    &seat_rows,
                    &seat_rows_buffer,
                    (&keys, &values),
                    &table,
                    (&mut together_keys, &mut together_values),
                )
                .expect("the append in one launch")])
            .expect("ran");
        assert!(
            apart_keys.as_bytes() == together_keys.as_bytes()
                && apart_values.as_bytes() == together_values.as_bytes(),
            "{label}: the cache in one launch"
        );
        // ---- the indexer's prep and ring ----
        let projected = numbers.values(count * QSA_PROJECTED, 1.0);
        let gains = [
            upload(
                device,
                &bytes(
                    &numbers
                        .values(128, 0.1)
                        .iter()
                        .map(|w| 1.0 + w)
                        .collect::<Vec<_>>(),
                ),
            ),
            upload(
                device,
                &bytes(
                    &numbers
                        .values(128, 0.1)
                        .iter()
                        .map(|w| 1.0 + w)
                        .collect::<Vec<_>>(),
                ),
            ),
        ];
        let rings: Vec<Vec<u8>> = (0..runs)
            .map(|_| bytes(&numbers.values(QSA_RING_VALUES, 1.0)))
            .collect();
        let lane_bytes = pool_blocks * QSA_LANE_BLOCK_BYTES;
        let query_values = tenta_schedule::qsa::INDEX_HEADS * tenta_schedule::qsa::INDEX_WIDTH;
        let mut apart_lane = zeroed(device, lane_bytes);
        let mut apart_queries = zeroed(device, count * query_values * 4);
        let mut apart_rings: Vec<MetalBuffer> =
            rings.iter().map(|ring| upload(device, ring)).collect();
        for r in 0..runs {
            let rows = &own_rows[r];
            let qsa = QsaShape::for_rows(rows, QSA_PROJECTED, epsilon).expect("a shape");
            let rows_buffer = upload(device, &rows.bytes());
            let input = upload(
                device,
                &bytes(
                    &projected[starts[r] * QSA_PROJECTED..(starts[r] + sizes[r]) * QSA_PROJECTED],
                ),
            );
            let turns = upload(device, &bytes(&qsa_turns(rows, theta)));
            let mut queries = zeroed(device, sizes[r] * query_values * 4);
            device
                .run(&[stream
                    .qsa_prep(
                        qsa,
                        rows,
                        &rows_buffer,
                        &input,
                        &turns,
                        [&gains[0], &gains[1]],
                        &mut apart_rings[r],
                        MetalView::new(&table, row_of(r).0, row_of(r).1).expect("a row"),
                        &mut queries,
                        &mut apart_lane,
                    )
                    .expect("a prep")])
                .expect("ran");
            if !rows.rings_in_prep() {
                device
                    .run(&[stream
                        .qsa_ring(qsa, rows, &rows_buffer, &input, &mut apart_rings[r])
                        .expect("a ring")])
                    .expect("ran");
            }
            apart_queries.as_bytes_mut()
                [starts[r] * query_values * 4..(starts[r] + sizes[r]) * query_values * 4]
                .copy_from_slice(&queries.as_bytes()[..sizes[r] * query_values * 4]);
        }
        let qsa = QsaShape::for_rows(&seat_rows, QSA_PROJECTED, epsilon).expect("a shape");
        let input = upload(device, &bytes(&projected));
        let turns = upload(device, &bytes(&qsa_turns(&seat_rows, theta)));
        let mut together_lane = zeroed(device, lane_bytes);
        let mut together_queries = zeroed(device, count * query_values * 4);
        let mut together_rings: Vec<MetalBuffer> =
            rings.iter().map(|ring| upload(device, ring)).collect();
        device
            .run(&[stream
                .qsa_prep_seats(
                    qsa,
                    &seat_rows,
                    &seat_rows_buffer,
                    &input,
                    &turns,
                    [&gains[0], &gains[1]],
                    together_rings.iter_mut().collect(),
                    &table,
                    &mut together_queries,
                    &mut together_lane,
                )
                .expect("the prep in one launch")])
            .expect("ran");
        // as the engine runs it: a pass of one-row runs has its rings written by the prep, a pass with a longer run
        // keeps the ring launch
        assert_eq!(
            seat_rows.rings_in_prep(),
            sizes.iter().all(|&rows| rows == 1),
            "{label}: the rings' road"
        );
        if !seat_rows.rings_in_prep() {
            device
                .run(&[stream
                    .qsa_ring_seats(
                        qsa,
                        &seat_rows,
                        &seat_rows_buffer,
                        &input,
                        together_rings.iter_mut().collect(),
                    )
                    .expect("the rings in one launch")])
                .expect("ran");
        }
        // the rings the ring launch alone writes over the rings the pass found: what the prep writes where it writes them
        let mut ring_launch: Vec<MetalBuffer> =
            rings.iter().map(|ring| upload(device, ring)).collect();
        device
            .run(&[stream
                .qsa_ring_seats(
                    qsa,
                    &seat_rows,
                    &seat_rows_buffer,
                    &input,
                    ring_launch.iter_mut().collect(),
                )
                .expect("the rings alone")])
            .expect("ran");
        for r in 0..runs {
            assert!(
                ring_launch[r].as_bytes() == together_rings[r].as_bytes(),
                "{label}: run {r}'s ring against the ring launch's"
            );
        }
        assert!(
            apart_queries.as_bytes() == together_queries.as_bytes(),
            "{label}: the queries in one launch"
        );
        assert!(
            apart_lane.as_bytes() == together_lane.as_bytes(),
            "{label}: the index lane in one launch"
        );
        for r in 0..runs {
            assert!(
                apart_rings[r].as_bytes() == together_rings[r].as_bytes(),
                "{label}: run {r}'s ring in one launch"
            );
        }
        // ---- the Gated DeltaNet's prework and delta rule (its seats forms take runs of one length) ----
        if !uniform {
            continue;
        }
        let (key_heads, value_heads, width, taps) = (2_usize, 4_usize, 128_usize, 4_u32);
        let channels = (2 * key_heads + value_heads) * width;
        let prework = PreworkShape::new(
            ConvShape::new(per_run as u32, channels as u32, taps).expect("a convolution"),
            width as u32,
            (2 * key_heads) as u32,
            epsilon,
        )
        .expect("a prework");
        let delta = DeltaShape::new(
            per_run as u32,
            key_heads as u32,
            value_heads as u32,
            width as u32,
            (width as f32).sqrt().recip(),
        )
        .and_then(|shape| shape.with_order(ValueHeadOrder::Grouped))
        .expect("a delta rule");
        let mixed = upload(device, &bytes(&numbers.values(count * channels, 1.0)));
        let weight = upload(
            device,
            &bytes(&numbers.values(channels * taps as usize, 0.5)),
        );
        let alpha = upload(device, &bytes(&numbers.values(count * value_heads, 1.0)));
        let beta = upload(device, &bytes(&numbers.values(count * value_heads, 1.0)));
        let dt_bias = upload(device, &bytes(&numbers.values(value_heads, 0.5)));
        let decay_scale: Vec<f32> = numbers
            .values(value_heads, 1.0)
            .iter()
            .map(|a| -a.abs().exp())
            .collect();
        let decay_scale = upload(device, &bytes(&decay_scale));
        let windows: Vec<Vec<u8>> = (0..runs)
            .map(|_| bytes(&numbers.values(channels * (taps as usize - 1), 1.0)))
            .collect();
        for half in [true, false] {
            opened.kernels.set_recurrent_state_half(half);
            let (device, kernels) = (&opened.device, &opened.kernels);
            let states: Vec<Vec<u8>> = (0..runs)
                .map(|_| {
                    let values = numbers.values(value_heads * width * width, 0.3);
                    if half {
                        values
                            .iter()
                            .flat_map(|value| tenta_quant::f32_to_fp16(*value).to_le_bytes())
                            .collect()
                    } else {
                        bytes(&values)
                    }
                })
                .collect();
            let rows_bytes = per_run * channels * 4;
            let mut apart_windows: Vec<MetalBuffer> =
                windows.iter().map(|w| upload(device, w)).collect();
            let mut apart_states: Vec<MetalBuffer> =
                states.iter().map(|s| upload(device, s)).collect();
            let mut apart_convolved = zeroed(device, count * channels * 4);
            let mut apart_out = zeroed(device, count * value_heads * width * 4);
            for r in 0..runs {
                device
                    .run(&[kernels
                        .gdn_prework_f32(
                            prework,
                            MetalView::new(&mixed, r * rows_bytes, rows_bytes).expect("a view"),
                            &weight,
                            &mut apart_windows[r],
                            MetalViewMut::new(&mut apart_convolved, r * rows_bytes, rows_bytes)
                                .expect("a view"),
                        )
                        .expect("a prework")])
                    .expect("ran");
                let (gate_at, gate_len) =
                    (r * per_run * value_heads * 4, per_run * value_heads * 4);
                let (out_at, out_len) = (
                    r * per_run * value_heads * width * 4,
                    per_run * value_heads * width * 4,
                );
                device
                    .run(&[kernels
                        .gated_delta_parts(
                            delta,
                            MetalView::new(&apart_convolved, r * rows_bytes, rows_bytes)
                                .expect("a view"),
                            MetalView::new(&alpha, gate_at, gate_len).expect("a view"),
                            MetalView::new(&beta, gate_at, gate_len).expect("a view"),
                            &dt_bias,
                            &decay_scale,
                            &mut apart_states[r],
                            MetalViewMut::new(&mut apart_out, out_at, out_len).expect("a view"),
                        )
                        .expect("a delta rule")])
                    .expect("ran");
            }
            let mut together_windows: Vec<MetalBuffer> =
                windows.iter().map(|w| upload(device, w)).collect();
            let mut together_states: Vec<MetalBuffer> =
                states.iter().map(|s| upload(device, s)).collect();
            let mut together_convolved = zeroed(device, count * channels * 4);
            let mut together_out = zeroed(device, count * value_heads * width * 4);
            device
                .run(&[stream
                    .prework_seats(
                        prework,
                        &mixed,
                        &weight,
                        together_windows.iter_mut().collect(),
                        &mut together_convolved,
                    )
                    .expect("the prework in one launch")])
                .expect("ran");
            device
                .run(&[stream
                    .delta_seats(
                        delta,
                        kernels.state_is_half(128),
                        (&together_convolved, &alpha, &beta),
                        (&dt_bias, &decay_scale),
                        together_states.iter_mut().collect(),
                        &mut together_out,
                    )
                    .expect("the delta rule in one launch")])
                .expect("ran");
            assert!(
                apart_convolved.as_bytes() == together_convolved.as_bytes(),
                "{runs} runs of {per_run}, half {half}: the convolved rows in one launch"
            );
            assert!(
                apart_out.as_bytes() == together_out.as_bytes(),
                "{runs} runs of {per_run}, half {half}: the delta rule's rows in one launch"
            );
            for r in 0..runs {
                assert!(
                    apart_windows[r].as_bytes() == together_windows[r].as_bytes()
                        && apart_states[r].as_bytes() == together_states[r].as_bytes(),
                    "{runs} runs of {per_run}, half {half}: run {r}'s window and state in one launch"
                );
            }
        }
    }
}

/// **A lone decode row's attention prep in one launch is its launches' words** (`stream_attn_prep_one_row_f32`): the
/// query heads' norm (their input every two head widths) and rotation, the key heads' norm and rotation, and the keys'
/// and values' append to the half cache, against `rms_norm_f32`, `rotary_f32` (split pairs) and `kv_append_paged_f16`
/// one after another, bit for bit: the query, the normed keys and both caches, at Qwen4-35B-A3B's heads (16 query and 2
/// key heads of 256, 64 turned values) and at other widths, a position inside a block and one at a block's first slot.
///
/// **Mutation.** Turn the pairs before the norm's weight, or append the keys before their turn: a word moves and this
/// fails.
#[test]
#[ignore = "runs on the Metal device"]
fn a_lone_rows_attention_prep_in_one_launch_is_its_launches_words() {
    use crate::device::MetalView;
    use crate::shape::{KvPaging, KvPlane, PagedAppendShape, RotaryPairing, RotaryShape};
    let Some(opened) = open() else {
        return;
    };
    let stream = compile(&opened);
    let (device, kernels) = (&opened.device, &opened.kernels);
    let mut numbers = Numbers(0x0a77_e9e9);
    let epsilon = 1e-6_f32;
    for (heads, kv_heads, width, turned, position) in [
        (16_u32, 2_u32, 256_u32, 64_u32, 1_033_u32),
        (16, 2, 256, 64, 1_024),
        (4, 1, 128, 128, 77),
        (8, 4, 512, 32, 5),
    ] {
        let (h, kv, d) = (heads as usize, kv_heads as usize, width as usize);
        let pairs = turned / 2;
        let (pool, blocks) = (16_u32, 128_u32);
        let paging = KvPaging::new(kv_heads * width, pool, blocks).expect("a paging");
        assert!(
            stream.attn_prep_serves((heads, kv_heads, width, pairs), paging),
            "{heads}/{kv_heads}/{width}: the prep in one launch serves"
        );
        let entries = (position / pool + 1) as usize;
        let table: Vec<u32> = (0..entries)
            .map(|e| ((e * 37 + 11) % blocks as usize) as u32)
            .collect();
        let table = upload(device, &crate::stream_shape::words(&table));
        let projection = upload(device, &bytes(&numbers.values(2 * h * d, 3.0)));
        let key = upload(device, &bytes(&numbers.values(kv * d, 3.0)));
        let value = upload(device, &bytes(&numbers.values(kv * d, 3.0)));
        let weight = |numbers: &mut Numbers| {
            let w: Vec<f32> = numbers.values(d, 0.3).iter().map(|w| 1.0 + w).collect();
            upload(device, &bytes(&w))
        };
        let (query_weight, key_weight) = (weight(&mut numbers), weight(&mut numbers));
        let angles: Vec<f32> = (0..pairs as usize)
            .flat_map(|p| {
                let a = 0.37 * p as f32 + position as f32 * 0.011;
                [a.cos(), a.sin()]
            })
            .collect();
        let rotary = upload(device, &bytes(&angles));
        // the launches one after another
        let query_norm = RmsNormShape::new(heads, width, epsilon)
            .expect("a norm")
            .with_input_stride(2 * width)
            .expect("a stride");
        let key_norm = RmsNormShape::new(kv_heads, width, epsilon).expect("a norm");
        let turn = |heads| {
            RotaryShape::new(1, heads, width, turned, RotaryPairing::Split).expect("a turn")
        };
        let (mut query_apart, mut key_apart) =
            (zeroed(device, h * d * 4), zeroed(device, kv * d * 4));
        let (mut keys_apart, mut values_apart) = (
            zeroed(device, paging.key_cache_bytes()),
            zeroed(device, paging.value_cache_bytes()),
        );
        device
            .run(&[kernels
                .rms_norm_f32(query_norm, &projection, &query_weight, &mut query_apart)
                .expect("the query's norm")])
            .expect("ran");
        device
            .run(&[kernels
                .rms_norm_f32(key_norm, &key, &key_weight, &mut key_apart)
                .expect("the key's norm")])
            .expect("ran");
        device
            .run(&[kernels
                .rotary_f32(turn(heads), &mut query_apart, &rotary)
                .expect("the query's turn")])
            .expect("ran");
        device
            .run(&[kernels
                .rotary_f32(turn(kv_heads), &mut key_apart, &rotary)
                .expect("the key's turn")])
            .expect("ran");
        let append = PagedAppendShape::new(paging, position, 1).expect("an append");
        device
            .run(&[kernels
                .kv_append_paged(append, KvPlane::Key, &key_apart, &table, &mut keys_apart)
                .expect("the keys' append")])
            .expect("ran");
        device
            .run(&[kernels
                .kv_append_paged(append, KvPlane::Value, &value, &table, &mut values_apart)
                .expect("the values' append")])
            .expect("ran");
        // the one launch
        let (mut query_one, mut key_one) = (zeroed(device, h * d * 4), zeroed(device, kv * d * 4));
        let (mut keys_one, mut values_one) = (
            zeroed(device, paging.key_cache_bytes()),
            zeroed(device, paging.value_cache_bytes()),
        );
        device
            .run(&[stream
                .attn_prep_one_row(
                    (heads, kv_heads, width, pairs, epsilon),
                    paging,
                    position,
                    (&projection, &key, &value),
                    (&query_weight, &key_weight, &rotary),
                    (&mut query_one, &mut key_one),
                    MetalView::new(&table, 0, entries * 4).expect("the table"),
                    (&mut keys_one, &mut values_one),
                )
                .expect("the prep in one launch")])
            .expect("ran");
        let what =
            format!("{heads}/{kv_heads} heads of {width}, {turned} turned, position {position}");
        assert_eq!(
            words(&query_one, h * d),
            words(&query_apart, h * d),
            "{what}: the query"
        );
        assert_eq!(
            words(&key_one, kv * d),
            words(&key_apart, kv * d),
            "{what}: the normed keys"
        );
        assert!(
            keys_one.as_bytes() == keys_apart.as_bytes(),
            "{what}: the key cache"
        );
        assert!(
            values_one.as_bytes() == values_apart.as_bytes(),
            "{what}: the value cache"
        );
    }
}

/// **The write and norm over rows of 2,048, and the combine folded into them, are the launches they replace**: the written
/// stream is the oracle's `R_b += s_b y`, the normed rows `stream_norm_f16`'s of it (which walks its elements from memory), and the
/// combine, the write and the norm in one launch the words of the two, at one row, six and seventeen, a NaN and an infinity among the experts' outputs. Mutations: let
/// the joined launch take the experts in another order, or drop the shared expert's gate, and this fails.
#[test]
#[ignore = "runs on the Metal device"]
fn the_combine_the_write_and_the_norm_in_one_launch_are_their_launches_words() {
    let opened = match open() {
        Some(opened) => opened,
        None => return,
    };
    let device = &opened.device;
    let stream_kernels = compile(&opened);
    let (hidden, branches, top_k, experts) = (2_048_usize, 4_usize, 8_usize, 256_usize);
    let width = branches * hidden;
    let mut numbers = Numbers(0x5eed_1226);
    for rows in [1_usize, 6, 17] {
        let read =
            StreamReadShape::new(rows, hidden, branches, 256, branches, 1e-6).expect("a read");
        let routed = RoutedShape::new(rows, hidden, experts, top_k, 512).expect("a routed block");
        let gain = upload(device, &bytes(&numbers.values(width, 1.0)));
        let first = numbers.values(rows * width, 2.0);
        let scalars = numbers.values(rows * branches, 1.0);
        let mut outputs = numbers.values(rows * top_k * hidden, 1.0);
        outputs[5] = f32::NAN;
        outputs[hidden + 77] = f32::INFINITY;
        let slots: Vec<u8> = (0..rows * top_k)
            .flat_map(|slot| (((slot * 5) % (rows * top_k)) as u32).to_le_bytes())
            .collect();
        let (outputs, slots) = (upload(device, &bytes(&outputs)), upload(device, &slots));
        let weights = upload(device, &bytes(&numbers.values(rows * top_k, 1.0)));
        let shared = upload(device, &bytes(&numbers.values(rows * hidden, 1.0)));
        let gates = upload(device, &bytes(&numbers.values(rows, 1.0)));
        let scalar_buffer = upload(device, &bytes(&scalars));

        let mut combined = zeroed(device, rows * hidden * 4);
        device
            .run(&[stream_kernels
                .combine(
                    routed,
                    &outputs,
                    &slots,
                    &weights,
                    &shared,
                    &gates,
                    &mut combined,
                )
                .expect("a combine")])
            .expect("ran");
        let mut stream = upload(device, &bytes(&first));
        let (mut normed, mut half) = (
            zeroed(device, read.stream_bytes()),
            zeroed(device, read.stream_bytes() / 2),
        );
        device
            .run(&[stream_kernels
                .stream_write_norm(
                    read,
                    &mut stream,
                    &combined,
                    &scalar_buffer,
                    &gain,
                    &mut normed,
                    Some(&mut half),
                )
                .expect("a write")])
            .expect("ran");
        let combined = floats(&combined, rows * hidden);
        let mut want = first.clone();
        for row in 0..rows {
            gated_residual_write(
                &mut want[row * width..(row + 1) * width],
                &scalars[row * branches..(row + 1) * branches],
                &combined[row * hidden..(row + 1) * hidden],
            );
        }
        let written = floats(&stream, rows * width);
        let same = |a: &[f32], b: &[f32]| {
            a.iter()
                .zip(b)
                .all(|(a, b)| a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()))
        };
        assert!(
            same(&written, &want),
            "{rows} rows: the write is the oracle's"
        );
        let (mut plain, mut plain_half) = (
            zeroed(device, read.stream_bytes()),
            zeroed(device, read.stream_bytes() / 2),
        );
        device
            .run(&[stream_kernels
                .stream_norm(read, &stream, &gain, &mut plain, Some(&mut plain_half))
                .expect("a norm")])
            .expect("ran");
        assert!(
            same(
                &floats(&normed, rows * width),
                &floats(&plain, rows * width)
            ),
            "{rows} rows: the norm over held elements is the walk's"
        );
        assert_eq!(
            bits(&floats(&half, rows * width / 2)),
            bits(&floats(&plain_half, rows * width / 2)),
            "{rows} rows: its half copy"
        );

        let mut joined_stream = upload(device, &bytes(&first));
        let (mut joined, mut joined_half) = (
            zeroed(device, read.stream_bytes()),
            zeroed(device, read.stream_bytes() / 2),
        );
        device
            .run(&[stream_kernels
                .combine_write_norm(
                    (routed, read),
                    (&outputs, &slots, &weights),
                    (&shared, &gates),
                    (&scalar_buffer, &gain),
                    &mut joined_stream,
                    (&mut joined, &mut joined_half),
                )
                .expect("one launch")])
            .expect("ran");
        for (name, one, two, count) in [
            ("stream", &joined_stream, &stream, rows * width),
            ("normed rows", &joined, &normed, rows * width),
            ("half copy", &joined_half, &half, rows * width / 2),
        ] {
            assert_eq!(
                bits(&floats(one, count)),
                bits(&floats(two, count)),
                "{rows} rows: the {name}"
            );
        }
        eprintln!(
            "{rows} rows: {} of {} normed values finite, one launch equals two",
            floats(&normed, rows * width)
                .iter()
                .filter(|value| value.is_finite())
                .count(),
            rows * width
        );
    }
}
