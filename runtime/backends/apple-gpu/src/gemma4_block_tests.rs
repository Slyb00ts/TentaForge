// =============================================================================
// File: gemma4_block_tests.rs
// Description: Gemma 4's block operations on the Apple GPU (ADR-0016 amendment of 2026-12-02, slice 7): the norm, the
//              GELU-tanh gate, the rotary from the host's angle tables, the gathers of the Q6_K tables, the scaled sum
//              and the per-layer inputs composed of them, each through the dense engine's own kernels where it has one,
//              held to the CPU oracle (`tenta_backend_cpu::gemma4_oracle`) and alone equal to batch.
// Example: cargo test --release -p tenta-backend-apple-gpu --features apple-gpu gemma4_block -- --include-ignored
// =============================================================================

//! **What is held, as AMD's slice 5 holds its programs.** The norm and the GELU-tanh gate are the device's own
//! reductions and transcendentals, held to the oracle within a stated tolerance; the rotary (from
//! `tenta_schedule::rotary`'s angles), the gathers and the scaled sum are the oracle's bits; the per-layer inputs,
//! composed of the dense engine's F16 product and those operations, are held to the oracle within a stated tolerance.
//! Every operation is a row's own, so a row's bits are the same alone and among others.
//!
//! The norm, the gather and the sum are the dense engine's kernels (`rms_norm_f32`, `gather_rows_f32`,
//! `residual_add_f32`, `scale_in_place`, `encoder_elementwise_f32`'s scale). Two are Gemma's own: the gate, whose GELU
//! must hold the oracle's `f64` definition closer than the encoder's form does and reads one layer's rows of the
//! per-layer input (`gemma4_gelu_gate_f32`), and the rotary, whose products must not be contracted into a fused
//! multiply-add to answer the oracle's bits (`gemma4_rotary_f32`; `rotary_f32` keeps the dense models' own bits). The
//! device may flush a subnormal, so the bit-exact operations are held exact-or-flush, the Apple GPU's class. Tests
//! that read the file's weights skip by name where the E2B file is absent.

use super::*;
use crate::kernels::{GateActivation, GateOutput};
use tenta_backend_cpu::gemma4_oracle;
use tenta_schedule::rotary::PerLayerScales;

/// A norm checked: its name, weight (the ones where none), width, segments a token and whether it adds into the stream.
type NormCase<'a> = (&'a str, Option<Vec<f32>>, usize, usize, bool);

const HIDDEN: usize = 1536;
const PER_LAYER: usize = 256;
const LAYERS: usize = 35;
const VOCABULARY: usize = 262_144;
const EPSILON: f32 = 1e-6;
/// Tokens the gathers read: the first and last rows, BOS, the chat markers, a repeat and one past the middle.
const TOKENS: [u32; 7] = [0, 2, 105, 106, 2, 151_000, 262_143];

/// **The tensors of the E2B file**, read by the workspace's GGUF reader; `None` where the file is absent.
struct File {
    bytes: Vec<u8>,
    tensors: Vec<(String, u64, u64)>,
}

impl File {
    fn open() -> Option<Self> {
        use tenta_model_formats::{
            GgufDocument, GgufLimits, GgufReadConstruction, GgufReadInput, GgufReadOutcome,
        };
        let path = tenta_test_models::path("bench/gemma-4-E2B_q4_0-it.gguf");
        if !std::path::Path::new(path).exists() {
            eprintln!(
                "\n!!!!!! SKIPPED, NOT PASSED: the E2B file is not under the test-models directory\n"
            );
            return None;
        }
        let mut read = GgufReadConstruction::<std::io::Empty>::holding(
            GgufReadInput::Path {
                path: path.to_owned().into(),
            },
            GgufLimits::default(),
        );
        GgufDocument::read(&mut read, None).expect("read");
        let GgufReadOutcome::Ready(ready) = read.into_ready() else {
            panic!("not read");
        };
        let document = ready.document();
        let tensors = document
            .tensors()
            .iter()
            .map(|tensor| {
                (
                    tensor.name.clone(),
                    document.data_offset() + tensor.relative_offset,
                    tensor.byte_len,
                )
            })
            .collect();
        Some(Self {
            bytes: std::fs::read(path).expect("the file"),
            tensors,
        })
    }

    fn tensor(&self, name: &str) -> &[u8] {
        let (_, offset, length) = self
            .tensors
            .iter()
            .find(|(held, _, _)| held == name)
            .unwrap_or_else(|| panic!("{name}"));
        &self.bytes[*offset as usize..(*offset + *length) as usize]
    }

    fn floats(&self, name: &str) -> Vec<f32> {
        self.tensor(name)
            .as_chunks::<4>()
            .0
            .iter()
            .map(|word| f32::from_le_bytes(*word))
            .collect()
    }
}

/// Values a hidden row of the model can hold: most small, a few large, signs mixed, one block of zeros and one of
/// subnormal magnitudes a row (AMD's slice 5 tests' rows).
fn activations(tokens: usize, k: usize, seed: u64) -> Vec<f32> {
    let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    let mut values = Vec::with_capacity(tokens * k);
    for _ in 0..tokens * k {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        let unit = ((state >> 40) as f32 / (1_u64 << 23) as f32) - 1.0;
        let large = (state & 0xff) == 7;
        values.push(if large { unit * 40.0 } else { unit * 0.8 });
    }
    for row in values.chunks_exact_mut(k) {
        row[32..64].fill(0.0);
        for (index, value) in row[160..192].iter_mut().enumerate() {
            *value = f32::from_bits(0x0000_1000 + index as u32)
                * if index % 2 == 0 { 1.0 } else { -1.0 };
        }
        row[170] = 0.0;
    }
    values
}

/// The largest difference of `got` from `want` over the largest magnitude of `want`.
fn relative(got: &[f32], want: &[f32]) -> f64 {
    let largest = want.iter().fold(0.0_f64, |m, v| m.max(f64::from(v.abs())));
    got.iter()
        .zip(want)
        .map(|(got, want)| (f64::from(*got) - f64::from(*want)).abs())
        .fold(0.0, f64::max)
        / largest.max(f64::MIN_POSITIVE)
}

fn differing(left: &[f32], right: &[f32]) -> usize {
    assert_eq!(left.len(), right.len());
    left.iter()
        .zip(right)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count()
}

/// A subnormal flushed to a zero of its sign, as the device may flush it.
fn ftz(value: f32) -> f32 {
    if value.is_subnormal() {
        0.0_f32.copysign(value)
    } else {
        value
    }
}

/// **The device's class, exact-or-flush** (the Apple GPU's row of `ONNX_SCHEMA_TABLE_V2`): each value is the oracle's
/// bits, or the bits of the same operations with every subnormal operand and result flushed (a zero of either sign
/// where that is zero). Answers the values that are neither and the values that took the flushed form.
fn exact_or_flush(got: &[f32], exact: &[f32], flushed: &[f32]) -> (usize, usize) {
    assert_eq!((got.len(), got.len()), (exact.len(), flushed.len()));
    let (mut neither, mut took_flush) = (0, 0);
    for ((got, exact), flushed) in got.iter().zip(exact).zip(flushed) {
        if got.to_bits() == exact.to_bits() {
            continue;
        }
        if got.to_bits() == flushed.to_bits() || (*flushed == 0.0 && *got == 0.0) {
            took_flush += 1;
        } else {
            neither += 1;
        }
    }
    (neither, took_flush)
}

fn nan_buffer(device: &MetalDevice, count: usize) -> MetalBuffer {
    filled(device, &f32_bytes(&vec![f32::NAN; count]))
}

/// `segments` segments of `width` of `x` normed by `rms_norm_f32` (`weight` the ones where none), then, for the
/// residual form, `(h + normed) · scale`.
#[allow(clippy::too_many_arguments)]
fn norm_on_device(
    device: &MetalDevice,
    kernels: &KernelSet,
    x: &[f32],
    weight: &[f32],
    width: usize,
    residual: Option<(&[f32], f32)>,
) -> Vec<f32> {
    let segments = x.len() / width;
    let input = filled(device, &f32_bytes(x));
    let weight = filled(device, &f32_bytes(weight));
    let mut normed = nan_buffer(device, x.len());
    let shape = RmsNormShape::new(segments as u32, width as u32, EPSILON).expect("a shape");
    device
        .run(&[kernels
            .rms_norm_f32(shape, &input, &weight, &mut normed)
            .expect("a dispatch")])
        .expect("it runs");
    let Some((h, scale)) = residual else {
        return read_f32s(&normed);
    };
    let h = filled(device, &f32_bytes(h));
    let mut out = nan_buffer(device, x.len());
    sum_and_scale(device, kernels, &h, Some(&normed), scale, &mut out, x.len());
    read_f32s(&out)
}

/// `out = (x + y) · scale` (the dense engine's sum, then its scale, each rounded once as the oracle's `(x + y) · s`
/// rounds), or `x · scale` (its elementwise scale).
fn sum_and_scale(
    device: &MetalDevice,
    kernels: &KernelSet,
    x: &MetalBuffer,
    y: Option<&MetalBuffer>,
    scale: f32,
    out: &mut MetalBuffer,
    count: usize,
) {
    let shape = ElementwiseShape::new(count as u32).expect("a shape");
    let Some(y) = y else {
        device
            .run(&[kernels
                .encoder_elementwise_f32(shape, 0, scale, x, x, &mut *out)
                .expect("a dispatch")])
            .expect("it runs");
        return;
    };
    device
        .run(&[kernels
            .residual_add_f32(shape, x, y, &mut *out)
            .expect("a dispatch")])
        .expect("it runs");
    device
        .run(&[kernels
            .scale_in_place(count as u32, scale, &mut *out)
            .expect("a dispatch")])
        .expect("it runs");
}

/// **The norm answers the oracle's norm within 2^-19 of a segment's largest value**, over the file's own weights at
/// every width the model norms (a head of 256 and of 512 weighted, a value head of 256 unweighted, the hidden row of
/// 1,536) and through the residual form (`(h + norm(x) · w) · layer_output_scale`); a segment answers the same bits
/// alone and among the others.
#[test]
#[ignore = "opens the Metal device"]
fn the_gemma4_norm_answers_the_oracle_within_its_tolerance() {
    const TOLERANCE: f64 = 1.0 / (1 << 19) as f64;
    let Opened {
        device, kernels, ..
    } = &open!();
    let Some(file) = File::open() else { return };
    let scale = file.floats("blk.7.layer_output_scale.weight")[0];
    let cases: [NormCase<'_>; 4] = [
        (
            "blk.0.attn_q_norm (8 heads of 256)",
            Some(file.floats("blk.0.attn_q_norm.weight")),
            256,
            8,
            false,
        ),
        (
            "blk.4.attn_k_norm (a head of 512)",
            Some(file.floats("blk.4.attn_k_norm.weight")),
            512,
            1,
            false,
        ),
        ("the value norm (unweighted 256)", None, 256, 1, false),
        (
            "blk.7.post_norm, added and scaled (1536)",
            Some(file.floats("blk.7.post_norm.weight")),
            1536,
            1,
            true,
        ),
    ];
    let tokens = 7;
    for (name, weight, width, heads, residual) in cases {
        let segments = tokens * heads;
        let x = activations(segments, width, (width * heads) as u64);
        let h = activations(segments, width, 99);
        let weight = weight.unwrap_or_else(|| vec![1.0; width]);
        let run = |from: usize, count: usize| {
            let span = from * width..(from + count) * width;
            norm_on_device(
                device,
                kernels,
                &x[span.clone()],
                &weight,
                width,
                residual.then(|| (&h[span], scale)),
            )
        };
        let batch = run(0, segments);
        let mut want = Vec::with_capacity(segments * width);
        for (segment, row) in x.chunks_exact(width).enumerate() {
            let normed = gemma4_oracle::rms_norm(row, &weight, EPSILON).expect("the oracle");
            if residual {
                want.extend(
                    normed
                        .iter()
                        .zip(&h[segment * width..(segment + 1) * width])
                        .map(|(n, h)| (h + n) * scale),
                );
            } else {
                want.extend(normed);
            }
        }
        let mut alone_against_batch = 0;
        let mut worst = 0.0_f64;
        for segment in 0..segments {
            let at = segment * width..(segment + 1) * width;
            alone_against_batch += differing(&run(segment, 1), &batch[at.clone()]);
            worst = worst.max(relative(&batch[at.clone()], &want[at]));
        }
        println!(
            "gemma4_norm {name} segments={segments} width={width} worst_relative={worst:.3e} \
             alone_against_batch={alone_against_batch}"
        );
        assert!(worst <= TOLERANCE, "{name}: {worst:e}");
        assert_eq!(alone_against_batch, 0, "{name}");
    }
}

/// **The GELU-tanh gate and Muse Glimmer's SiLU answer the oracle's within 2^-20 of each value's own magnitude** (or `2^-20` absolute below
/// one), over gates from −12 to 12 and the activations' own spread; a value's bits are the same in any count, and an
/// other operand read one layer's rows at a time inside wider rows answers the bits of the same values read whole.
///
/// **Mutations** (run): `√(2/π)` rounded to 0.8 moves values by about 10^-2; the other operand's row index multiplied
/// by the width instead of the stride reads the wrong rows.
#[test]
#[ignore = "opens the Metal device"]
fn the_gemma4_gates_answer_the_oracle_within_their_tolerance() {
    for activation in [GateActivation::GeluTanh, GateActivation::Silu] {
        gate_answers_the_oracle_within_its_tolerance(activation);
    }
}

fn gate_answers_the_oracle_within_its_tolerance(activation: GateActivation) {
    const TOLERANCE: f64 = 1.0 / (1 << 20) as f64;
    let Opened {
        device, kernels, ..
    } = &open!();
    let count = 1 << 16;
    let gate: Vec<f32> = (0..count)
        .map(|i| (i as f32 - (count / 2) as f32) * (24.0 / count as f32))
        .chain(activations(1, 4096, 5))
        .collect();
    let other = activations(1, gate.len().next_multiple_of(256), 6)[..gate.len()].to_vec();
    let (gate_buffer, other_buffer) = (
        filled(device, &f32_bytes(&gate)),
        filled(device, &f32_bytes(&other)),
    );
    let gated = |n: usize, other: &MetalBuffer, rows: Option<(u32, u32)>| -> Vec<f32> {
        let mut out = nan_buffer(device, n);
        device
            .run(&[kernels
                .gemma4_gate_f32(
                    activation,
                    ElementwiseShape::new(n as u32).expect("a shape"),
                    rows,
                    &gate_buffer,
                    other,
                    GateOutput::Float(&mut out),
                )
                .expect("a dispatch")])
            .expect("it runs");
        // the variant that writes only the half copy: `f32_to_f16` of the floats, and nothing past it
        let mut copy = filled(device, &vec![0xff_u8; n.next_multiple_of(4) * 2]);
        device
            .run(&[kernels
                .gemma4_gate_f32(
                    activation,
                    ElementwiseShape::new(n as u32).expect("a shape"),
                    rows,
                    &gate_buffer,
                    other,
                    GateOutput::Half(&mut copy),
                )
                .expect("a dispatch")])
            .expect("it runs");
        assert!(
            copy.as_bytes()[n * 2..].iter().all(|byte| *byte == 0xff),
            "{n} values: nothing written past the copy"
        );
        if n.is_multiple_of(4) {
            let mut converted = filled(device, &vec![0_u8; n * 2]);
            device
                .run(&[kernels
                    .convert_f16(n as u32, &out, &mut converted)
                    .expect("a conversion")])
                .expect("it runs");
            assert_eq!(
                &copy.as_bytes()[..n * 2],
                converted.as_bytes(),
                "{n} values: the half copy"
            );
        }
        read_f32s(&out)
    };
    let got = gated(gate.len(), &other_buffer, None);
    let few = gated(37, &other_buffer, None);
    let mut worst = 0.0_f64;
    for ((g, o), got) in gate.iter().zip(&other).zip(&got) {
        let want = match activation {
            GateActivation::GeluTanh => f64::from(gemma4_oracle::gelu_tanh(*g) * *o),
            // SiLU in `f64`
            GateActivation::Silu => {
                let x = f64::from(*g);
                x / (1.0 + (-x).exp()) * f64::from(*o)
            }
        };
        worst = worst.max((f64::from(*got) - want).abs() / want.abs().max(1.0));
    }
    // one layer's rows of a wider operand (the per-layer input): five rows of 256 at layer 3 of rows of 8,960 answer
    // the bits of the same values read whole
    let (rows, width, stride, layer) = (5_usize, 256_usize, 8960_usize, 3_usize);
    let wide = activations(rows, stride, 7);
    let picked: Vec<f32> = (0..rows)
        .flat_map(|row| wide[row * stride + layer * width..][..width].to_vec())
        .collect();
    let wide_from_layer = filled(device, &f32_bytes(&wide[layer * width..]));
    let picked = filled(device, &f32_bytes(&picked));
    let whole = gated(rows * width, &picked, None);
    let strided = gated(
        rows * width,
        &wide_from_layer,
        Some((width as u32, stride as u32)),
    );
    let few_against_all = differing(&few, &got[..37]);
    let strided_against_whole = differing(&strided, &whole);
    println!(
        "gemma4_gate {activation:?} values={} worst={worst:.3e} few_against_all={few_against_all} \
         strided_against_whole={strided_against_whole}",
        gate.len()
    );
    assert!(worst <= TOLERANCE, "{worst:e}");
    assert_eq!((few_against_all, strided_against_whole), (0, 0));
}

/// **The rotary answers the CPU oracle's bits from the host's angle table, exact-or-flush**, alone and in a batch: a sliding layer's
/// eight query heads of 256 (every pair turning at base 10^4) and its one key head, and a full layer's eight query
/// heads of 512 at base 10^6 with the file's `rope_freqs` factors, at positions from 0 to past 100,000.
///
/// **Mutation** (run): the low half written `a·c + b·s` moves most values of every head.
#[test]
#[ignore = "opens the Metal device"]
fn the_gemma4_rotary_answers_the_cpu_bits_alone_and_in_a_batch() {
    use tenta_schedule::rotary::{divided_frequencies, half_frequencies, rotary_angles};
    let Opened {
        device, kernels, ..
    } = &open!();
    let Some(file) = File::open() else { return };
    let factors = file.floats("rope_freqs.weight");
    let positions = [0_u32, 1, 2, 7, 511, 512, 4_095, 32_768, 100_003];
    let rows = positions.len();
    for (name, frequencies, heads) in [
        ("sliding queries", half_frequencies(256, 10_000.0), 8),
        ("sliding key", half_frequencies(256, 10_000.0), 1),
        (
            "full queries",
            divided_frequencies(512, 1_000_000.0, &factors),
            8,
        ),
    ] {
        let half = frequencies.len();
        let width = heads * 2 * half;
        let values = activations(rows, width, width as u64);
        let rotate = |from: usize, count: usize| -> Vec<f32> {
            let shape = RotaryShape::new(
                count as u32,
                heads as u32,
                (2 * half) as u32,
                (2 * half) as u32,
                RotaryPairing::Split,
            )
            .expect("a shape");
            let table = shape
                .table_of(&frequencies, &positions[from..from + count])
                .expect("a table");
            let table = filled(device, &f32_bytes(&table));
            let mut data = filled(
                device,
                &f32_bytes(&values[from * width..(from + count) * width]),
            );
            device
                .run(&[kernels
                    .gemma4_rotary_f32(shape, &mut data, &table)
                    .expect("a dispatch")])
                .expect("it runs");
            read_f32s(&data)
        };
        let batch = rotate(0, rows);
        let mut want = values.clone();
        let mut flushed = values.clone();
        let mut angles = vec![0.0_f32; 2 * half];
        for ((row, flushed_row), position) in want
            .chunks_exact_mut(width)
            .zip(flushed.chunks_exact_mut(width))
            .zip(positions)
        {
            rotary_angles(&frequencies, position as usize, &mut angles);
            gemma4_oracle::rotate_halves(row, &angles);
            let (cosines, sines) = angles.split_at(half);
            for head in flushed_row.chunks_exact_mut(2 * half) {
                let (low, high) = head.split_at_mut(half);
                for (((a, b), c), s) in low.iter_mut().zip(high.iter_mut()).zip(cosines).zip(sines)
                {
                    let (x, y, c, s) = (ftz(*a), ftz(*b), ftz(*c), ftz(*s));
                    *a = ftz(ftz(x * c) - ftz(y * s));
                    *b = ftz(ftz(y * c) + ftz(x * s));
                }
            }
        }
        let mut alone_against_batch = 0;
        for row in 0..rows {
            alone_against_batch +=
                differing(&rotate(row, 1), &batch[row * width..(row + 1) * width]);
        }
        let (neither, took_flush) = exact_or_flush(&batch, &want, &flushed);
        println!(
            "gemma4_rotary {name} heads={heads} half={half} rows={rows} neither={neither} \
             flushed={took_flush} alone_against_batch={alone_against_batch}"
        );
        assert_eq!((neither, alone_against_batch), (0, 0), "{name}");
    }
}

/// The rows of a row-major `Q6_K` table gathered by `tokens` (the dense engine's `q6_k_rows_f32`), each value then
/// times `scale` (its `scale_in_place`).
fn gather_on_device(
    device: &MetalDevice,
    kernels: &KernelSet,
    table: &MetalBuffer,
    rows: usize,
    columns: usize,
    tokens: &[u32],
    scale: f32,
) -> Vec<f32> {
    let shape = GatherShape::new(
        BlockFormat::Q6K,
        rows as u32,
        columns as u32,
        tokens.len() as u32,
    )
    .expect("a shape");
    let ids = filled(
        device,
        &tokens
            .iter()
            .flat_map(|token| token.to_le_bytes())
            .collect::<Vec<u8>>(),
    );
    let mut out = nan_buffer(device, tokens.len() * columns);
    device
        .run(&[kernels
            .gather_rows_f32(shape, table, &ids, &mut out)
            .expect("a dispatch")])
        .expect("it runs");
    device
        .run(&[kernels
            .scale_in_place((tokens.len() * columns) as u32, scale, &mut out)
            .expect("a dispatch")])
        .expect("it runs");
    read_f32s(&out)
}

/// **The gathers answer the CPU oracle's bits, alone and in a batch**: the tied word table's rows times the embedding
/// scale (`√1536` rounded to BF16, 39.25) and the per-layer token table's rows of 8,960 times `√256`, at the first and
/// last rows, BOS and the chat markers.
#[test]
#[ignore = "opens the Metal device"]
fn the_gemma4_gathers_answer_the_cpu_bits_alone_and_in_a_batch() {
    let Opened {
        device, kernels, ..
    } = &open!();
    let Some(file) = File::open() else { return };
    let scales = PerLayerScales::of(HIDDEN, PER_LAYER);
    for (name, columns, scale) in [
        ("token_embd", HIDDEN, 39.25_f32),
        ("per_layer_token_embd", LAYERS * PER_LAYER, scales.table),
    ] {
        let bytes = file.tensor(&format!("{name}.weight"));
        let table = filled(device, bytes);
        let want = gemma4_oracle::gathered_rows(bytes, VOCABULARY, columns, &TOKENS, scale)
            .expect("the oracle");
        let batch = gather_on_device(device, kernels, &table, VOCABULARY, columns, &TOKENS, scale);
        let mut alone_against_batch = 0;
        for (row, token) in TOKENS.iter().enumerate() {
            let alone = gather_on_device(
                device,
                kernels,
                &table,
                VOCABULARY,
                columns,
                &[*token],
                scale,
            );
            alone_against_batch += differing(&alone, &batch[row * columns..(row + 1) * columns]);
        }
        let against_oracle = differing(&batch, &want);
        println!(
            "gemma4_gather {name} columns={columns} tokens={} differing={against_oracle} \
             alone_against_batch={alone_against_batch}",
            TOKENS.len()
        );
        assert_eq!((against_oracle, alone_against_batch), (0, 0), "{name}");
    }
}

/// **The scaled sum answers the CPU oracle's bits, exact-or-flush, alone and in a batch**: `x · hidden^−½` and `(x + y) · 2^−½` over
/// rows of 8,960, signed zeros among them.
#[test]
#[ignore = "opens the Metal device"]
fn the_gemma4_scaled_sum_answers_the_cpu_bits_alone_and_in_a_batch() {
    let Opened {
        device, kernels, ..
    } = &open!();
    let (rows, width) = (5_usize, 8960_usize);
    let mut x = activations(rows, width, 17);
    let y = activations(rows, width, 29);
    x[3] = -0.0;
    x[4] = 0.0;
    let scales = PerLayerScales::of(HIDDEN, PER_LAYER);
    let on_device = |x: &[f32], y: Option<&[f32]>, scale: f32| -> Vec<f32> {
        let xb = filled(device, &f32_bytes(x));
        let yb = y.map(|y| filled(device, &f32_bytes(y)));
        let mut out = nan_buffer(device, x.len());
        sum_and_scale(device, kernels, &xb, yb.as_ref(), scale, &mut out, x.len());
        read_f32s(&out)
    };
    for (name, addend, scale) in [
        ("x * hidden^-1/2", None, scales.projection),
        ("(x + y) * 2^-1/2", Some(&y[..]), scales.sum),
    ] {
        let want = gemma4_oracle::scaled_sum(&x, addend, scale).expect("the oracle");
        let flushed: Vec<f32> = match addend {
            Some(y) => x
                .iter()
                .zip(y)
                .map(|(x, y)| ftz(ftz(ftz(*x) + ftz(*y)) * scale))
                .collect(),
            None => x.iter().map(|x| ftz(ftz(*x) * scale)).collect(),
        };
        let batch = on_device(&x, addend, scale);
        let mut alone_against_batch = 0;
        for row in 0..rows {
            let span = row * width..(row + 1) * width;
            let alone = on_device(&x[span.clone()], addend.map(|y| &y[span.clone()]), scale);
            alone_against_batch += differing(&alone, &batch[span]);
        }
        let (neither, took_flush) = exact_or_flush(&batch, &want, &flushed);
        println!(
            "gemma4_scale_add {name} values={} neither={neither} flushed={took_flush} \
             alone_against_batch={alone_against_batch}",
            x.len()
        );
        assert_eq!((neither, alone_against_batch), (0, 0), "{name}");
    }
}

/// **The per-layer inputs answer the oracle's within 2^-10 of a row's largest value**, alone equal to batch:
/// `P = (rms(W·h · hidden^−½) · w + T[tok] · √256) · 2^−½` composed of the dense engine's F16 product (the file's
/// `per_layer_model_proj`), the scaled sum, the norm of each layer's 256 and the per-layer table's gather. The oracle
/// takes its activations into integer blocks for the product (the CPU's dense numerics) where the device's product reads
/// them in half, so the bound is the products' difference carried through the norm.
#[test]
#[ignore = "opens the Metal device"]
fn the_gemma4_per_layer_inputs_answer_the_oracle_within_their_tolerance() {
    const TOLERANCE: f64 = 1.0 / (1 << 10) as f64;
    let Opened {
        device, kernels, ..
    } = &open!();
    let Some(file) = File::open() else { return };
    let width = LAYERS * PER_LAYER;
    let projection_bytes = file.tensor("per_layer_model_proj.weight");
    let table_bytes = file.tensor("per_layer_token_embd.weight");
    let norm = file.floats("per_layer_proj_norm.weight");
    let projection = filled(device, projection_bytes);
    let table = filled(device, table_bytes);
    let scales = PerLayerScales::of(HIDDEN, PER_LAYER);
    let state = activations(TOKENS.len(), HIDDEN, 1536);
    let want = gemma4_oracle::per_layer_inputs(
        projection_bytes,
        table_bytes,
        VOCABULARY,
        &norm,
        EPSILON,
        HIDDEN,
        PER_LAYER,
        LAYERS,
        &state,
        &TOKENS,
    )
    .expect("the oracle");
    let on_device = |rows: &[f32], tokens: &[u32]| -> Vec<f32> {
        let count = tokens.len();
        let shape = GemmShape::new(BlockFormat::F16, count as u32, width as u32, HIDDEN as u32)
            .expect("a shape");
        let input = filled(device, &f32_bytes(rows));
        let mut projected = nan_buffer(device, count * width);
        run_product(device, kernels, shape, &projection, &input, &mut projected).expect("it runs");
        let mut scaled = nan_buffer(device, count * width);
        sum_and_scale(
            device,
            kernels,
            &projected,
            None,
            scales.projection,
            &mut scaled,
            count * width,
        );
        let normed = norm_on_device(device, kernels, &read_f32s(&scaled), &norm, PER_LAYER, None);
        let gathered = gather_on_device(
            device,
            kernels,
            &table,
            VOCABULARY,
            width,
            tokens,
            scales.table,
        );
        let normed = filled(device, &f32_bytes(&normed));
        let gathered = filled(device, &f32_bytes(&gathered));
        let mut out = nan_buffer(device, count * width);
        sum_and_scale(
            device,
            kernels,
            &normed,
            Some(&gathered),
            scales.sum,
            &mut out,
            count * width,
        );
        read_f32s(&out)
    };
    let batch = on_device(&state, &TOKENS);
    let mut worst = 0.0_f64;
    for (got, want) in batch.chunks_exact(width).zip(want.chunks_exact(width)) {
        worst = worst.max(relative(got, want));
    }
    let mut alone_against_batch = 0;
    for (row, token) in TOKENS.iter().enumerate() {
        let alone = on_device(&state[row * HIDDEN..(row + 1) * HIDDEN], &[*token]);
        alone_against_batch += differing(&alone, &batch[row * width..(row + 1) * width]);
    }
    println!(
        "gemma4_per_layer_inputs tokens={} width={width} worst_relative={worst:.3e} \
         alone_against_batch={alone_against_batch}",
        TOKENS.len()
    );
    assert!(want.iter().all(|value| value.is_finite()));
    assert!(worst <= TOLERANCE, "worst {worst:e}");
    assert_eq!(alone_against_batch, 0);
}

/// **Gemma 4's post norm answers the kernels it replaces, bit for bit** (`gemma4_post_norm_f32`): for each of its four
/// variants (the next norm or not, the layer's scale or not), rows of the hidden width and of a head's, which a
/// thread's registers hold, of 1,000 (threads holding four columns beside threads holding three), of 2,600 and 3,840
/// (E4B's and the 12B's widths, ten and fifteen columns a thread, held since 2026-12-05), of 5,376 (the 31B's, 10.5 a
/// thread at the 512 threads `GEMMA4_POST_NORM_THREADS_BY_WIDTH` names past 4,096 columns, since 2026-12-16) and of
/// 7,000, of 10,000 (the wide form at 512 threads) and of 13,000 columns, past what the wide form holds (the loop's
/// road), 1, 3 and 37 rows, the stream's values
/// large beside the norm's so a fused multiply-add would show, the sum and the next norm are the bits of
/// `rms_norm_f32`, `residual_add_f32`, `scale_in_place` and `rms_norm_f32` run in turn, each norm at the width the
/// post norm runs (`rms_norm_f32_over` at `gemma4_post_norm_threads`); the post norm at the model's epsilon and at Muse
/// Glimmer's 1e-8, the next norm at the model's.
///
/// **Mutation.** Take the next norm at the post norm's epsilon: a next norm differs and this fails. Fuse the norm's product into the residual's sum (`fma(x * inverse, weight, h)`): a sum differs and
/// this fails. (`gemma4_added`'s contract pragma is a guard: without it this compiler leaves the sum unfused here.)
/// The held road's next norm read from the row's `x` instead of its sum fails here and in the golden digests
/// (`evidence/TF-P02-104/apple-gemma4-post-norm-held-20261204.md`).
#[test]
#[ignore = "opens the Metal device"]
fn gemma4_post_norm_answers_the_kernels_it_replaces() {
    let Opened {
        device, kernels, ..
    } = &open!();
    let mut numbers = Numbers(0x6e4a_9057);
    let mut checked = 0;
    for columns in [
        HIDDEN, PER_LAYER, 1_000, 2_600, 3_840, 5_376, 7_000, 10_000, 13_000,
    ] {
        let threads = crate::kernels::gemma4_post_norm_threads(columns as u32);
        for rows in [1_usize, 3, 37] {
            let count = rows * columns;
            let mut values = |scale: f32| -> Vec<f32> {
                (0..count).map(|_| numbers.signed_unit() * scale).collect()
            };
            let (x, h) = (values(9.0), values(40.0));
            let weight: Vec<f32> = (0..columns).map(|_| 1.0 + numbers.signed_unit()).collect();
            let next_weight: Vec<f32> = (0..columns).map(|_| numbers.signed_unit() * 3.0).collect();
            let shape = RmsNormShape::new(rows as u32, columns as u32, EPSILON).expect("a shape");
            let elements = ElementwiseShape::new(count as u32).expect("a shape");
            let (x_buffer, h_buffer) = (
                filled(device, &f32_bytes(&x)),
                filled(device, &f32_bytes(&h)),
            );
            let weight_buffer = filled(device, &f32_bytes(&weight));
            let next_buffer = filled(device, &f32_bytes(&next_weight));
            // Muse Glimmer's post norm takes 1e-8 where the next norm takes the model's epsilon
            for post_epsilon in [EPSILON, 1e-8] {
                let post_shape =
                    RmsNormShape::new(rows as u32, columns as u32, post_epsilon).expect("a shape");
                for scale in [None, Some(0.734_f32)] {
                    for next in [false, true] {
                        // the kernels in turn
                        let mut normed = filled(device, &vec![0_u8; count * 4]);
                        let mut sum = filled(device, &vec![0_u8; count * 4]);
                        let mut next_normed = filled(device, &vec![0_u8; count * 4]);
                        device
                            .run(&[kernels
                                .rms_norm_f32_over(
                                    threads,
                                    post_shape,
                                    &x_buffer,
                                    &weight_buffer,
                                    &mut normed,
                                )
                                .expect("a norm")])
                            .expect("it runs");
                        device
                            .run(&[kernels
                                .residual_add_f32(elements, &h_buffer, &normed, &mut sum)
                                .expect("a sum")])
                            .expect("it runs");
                        if let Some(scale) = scale {
                            device
                                .run(&[kernels
                                    .scale_in_place(count as u32, scale, &mut sum)
                                    .expect("a scale")])
                                .expect("it runs");
                        }
                        device
                            .run(&[kernels
                                .rms_norm_f32_over(
                                    threads,
                                    shape,
                                    &sum,
                                    &next_buffer,
                                    &mut next_normed,
                                )
                                .expect("a norm")])
                            .expect("it runs");
                        // the half copy the product after it reads: `f32_to_f16` of the value it reads
                        let read = if next { &next_normed } else { &sum };
                        let mut converted = filled(device, &vec![0_u8; count * 2]);
                        device
                            .run(&[kernels
                                .convert_f16(count as u32, read, &mut converted)
                                .expect("a conversion")])
                            .expect("it runs");
                        for copy in [false, true] {
                            // the one dispatch
                            let mut fused_sum = filled(device, &vec![0xff_u8; count * 4]);
                            let mut fused_normed = filled(device, &vec![0xff_u8; count * 4]);
                            let mut fused_copy = filled(device, &vec![0xff_u8; count * 2]);
                            let copy_out = copy.then_some(&mut fused_copy);
                            let dispatch = if next {
                                kernels.gemma4_post_norm_f32(
                                    post_shape,
                                    &x_buffer,
                                    &weight_buffer,
                                    &h_buffer,
                                    &mut fused_sum,
                                    scale,
                                    Some((&next_buffer, &mut fused_normed, shape.epsilon())),
                                    copy_out,
                                )
                            } else {
                                kernels.gemma4_post_norm_f32(
                                    post_shape,
                                    &x_buffer,
                                    &weight_buffer,
                                    &h_buffer,
                                    &mut fused_sum,
                                    scale,
                                    None::<(&MetalBuffer, &mut MetalBuffer, f32)>,
                                    copy_out,
                                )
                            };
                            device
                                .run(&[dispatch.expect("a post norm")])
                                .expect("it runs");
                            let label = format!(
                                "{rows}x{columns} post epsilon {post_epsilon:e} scale {scale:?} next {next} copy {copy}"
                            );
                            if copy {
                                assert_eq!(
                                    fused_copy.as_bytes(),
                                    converted.as_bytes(),
                                    "{label}: the half copy"
                                );
                            }
                            let (want, got) = (read_f32s(&sum), read_f32s(&fused_sum));
                            assert!(
                                want.iter().all(|value| value.is_finite()),
                                "{label}: finite"
                            );
                            for (index, (a, b)) in want.iter().zip(&got).enumerate() {
                                assert_eq!(a.to_bits(), b.to_bits(), "{label}: sum {index}");
                            }
                            if next {
                                let (want, got) =
                                    (read_f32s(&next_normed), read_f32s(&fused_normed));
                                for (index, (a, b)) in want.iter().zip(&got).enumerate() {
                                    assert_eq!(
                                        a.to_bits(),
                                        b.to_bits(),
                                        "{label}: next norm {index}"
                                    );
                                }
                            }
                            checked += 1;
                        }
                    }
                }
            }
        }
    }
    assert_eq!(checked, 432);
}

/// **Gemma 4's head norm and rotary answer the two kernels they replace, bit for bit**
/// (`gemma4_head_norm_rotary_f32`, the pool's variants by the engine's tests): the query's eight heads and a key's one, of the sliding width (256) and the full
/// (512), and Muse Glimmer's 128, at 1, 3 and 17 rows of positions far apart, against `rms_norm_f32` and then
/// `gemma4_rotary_f32` (a GGUF's adjacent pairs, Muse Glimmer's, against the same rounded products on the host); the
/// variant that also writes the queries' half copy past the floats
/// (`gemma4_head_norm_rotary_half_f32`) writes the same floats and `f32_to_f16` of them. The norm with no rotary (a NoPE
/// layer's, `gemma4_head_norm_nope_f32` and its half copy's variant) answers `rms_norm_f32` alone the same way.
///
/// **Mutation.** Fuse the rotary's products into its sums (`fma(low, cosine, -high * sine)`), or read the pairs of
/// another row of the table: a bit differs and this fails; a NoPE variant instantiated with the rotary on turns its
/// pairs by angles past its placeholder table, and fails.
#[test]
#[ignore = "opens the Metal device"]
fn gemma4_head_norm_answers_the_kernels_it_replaces() {
    let Opened {
        device, kernels, ..
    } = &open!();
    let mut numbers = Numbers(0x6e4a_4041);
    let mut checked = 0;
    for width in [128_usize, 256, 512] {
        for heads in [8_usize, 1] {
            for rows in [1_usize, 3, 17] {
                for pairing in [RotaryPairing::Split, RotaryPairing::Adjacent] {
                    let count = rows * heads * width;
                    let input: Vec<f32> = (0..count).map(|_| numbers.signed_unit() * 6.0).collect();
                    let weight: Vec<f32> =
                        (0..width).map(|_| 1.0 + numbers.signed_unit()).collect();
                    let frequencies: Vec<f64> = (0..width / 2)
                        .map(|pair| 10_000_f64.powf(-2.0 * pair as f64 / width as f64))
                        .collect();
                    let positions: Vec<u32> =
                        (0..rows as u32).map(|row| 37 + row * 4_099).collect();
                    let rotary = RotaryShape::new(
                        rows as u32,
                        heads as u32,
                        width as u32,
                        width as u32,
                        pairing,
                    )
                    .expect("a shape");
                    let table = rotary.table_of(&frequencies, &positions).expect("a table");
                    let angles = table.clone();
                    let norm = RmsNormShape::new((rows * heads) as u32, width as u32, EPSILON)
                        .expect("a shape");
                    let (input, weight, table) = (
                        filled(device, &f32_bytes(&input)),
                        filled(device, &f32_bytes(&weight)),
                        filled(device, &f32_bytes(&table)),
                    );
                    let mut turned = filled(device, &vec![0_u8; count * 4]);
                    device
                        .run(&[kernels
                            .rms_norm_f32(norm, &input, &weight, &mut turned)
                            .expect("a norm")])
                        .expect("it runs");
                    let plain = turned.as_bytes().to_vec();
                    // the norm with no rotary: `rms_norm_f32`'s bits, and with its half copy the same floats and
                    // `f32_to_f16` of them
                    let mut still = filled(device, &vec![0xff_u8; count * 6]);
                    device
                        .run(&[kernels
                            .gemma4_head_norm_nope_f32(norm, &input, &weight, &mut still, None)
                            .expect("the norm alone")])
                        .expect("it runs");
                    assert_eq!(
                        &still.as_bytes()[..count * 4],
                        plain.as_slice(),
                        "{rows} rows of {heads} heads of {width}: the norm with no rotary"
                    );
                    device
                        .run(&[kernels
                            .gemma4_head_norm_nope_f32(
                                norm,
                                &input,
                                &weight,
                                &mut still,
                                Some(count * 4),
                            )
                            .expect("the norm alone with its copy")])
                        .expect("it runs");
                    let mut plain_copy = filled(device, &vec![0_u8; count * 2]);
                    device
                        .run(&[kernels
                            .convert_f16(count as u32, &turned, &mut plain_copy)
                            .expect("a conversion")])
                        .expect("it runs");
                    assert_eq!(
                        (
                            &still.as_bytes()[..count * 4],
                            &still.as_bytes()[count * 4..]
                        ),
                        (plain.as_slice(), plain_copy.as_bytes()),
                        "{rows} rows of {heads} heads of {width}: the norm with no rotary, with its copy"
                    );
                    if pairing == RotaryPairing::Split {
                        device
                            .run(&[kernels
                                .gemma4_rotary_f32(rotary, &mut turned, &table)
                                .expect("a rotary")])
                            .expect("it runs");
                    } else {
                        // a GGUF's adjacent pairs (Muse Glimmer's file): `gemma4_rotary_f32`'s rounded products and sums on
                        // the host, pair `p` the elements `2p` and `2p + 1`
                        let mut values = read_f32s(&turned);
                        let pairs = width / 2;
                        for row in 0..rows {
                            for head in 0..heads {
                                let base = (row * heads + head) * width;
                                for pair in 0..pairs {
                                    let entry = (row * pairs + pair) * 2;
                                    let (cosine, sine) = (angles[entry], angles[entry + 1]);
                                    let (low, high) =
                                        (values[base + 2 * pair], values[base + 2 * pair + 1]);
                                    values[base + 2 * pair] = low * cosine - high * sine;
                                    values[base + 2 * pair + 1] = high * cosine + low * sine;
                                }
                            }
                        }
                        turned = filled(device, &f32_bytes(&values));
                    }
                    let mut fused = filled(device, &vec![0xff_u8; count * 4]);
                    device
                        .run(&[kernels
                            .gemma4_head_norm_rotary_f32(
                                norm, rotary, &input, &weight, &table, &mut fused, None,
                            )
                            .expect("the one dispatch")])
                        .expect("it runs");
                    let (want, got) = (read_f32s(&turned), read_f32s(&fused));
                    assert!(want.iter().all(|value| value.is_finite()), "finite");
                    for (index, (a, b)) in want.iter().zip(&got).enumerate() {
                        assert_eq!(
                            a.to_bits(),
                            b.to_bits(),
                            "{rows} rows of {heads} heads of {width}: element {index}"
                        );
                    }
                    // with the half copy past the floats: the same floats, and the copy `f32_to_f16` of them
                    let mut both = filled(device, &vec![0xff_u8; count * 6]);
                    device
                        .run(&[kernels
                            .gemma4_head_norm_rotary_f32(
                                norm,
                                rotary,
                                &input,
                                &weight,
                                &table,
                                &mut both,
                                Some(count * 4),
                            )
                            .expect("the one dispatch with its copy")])
                        .expect("it runs");
                    assert_eq!(
                        &both.as_bytes()[..count * 4],
                        fused.as_bytes(),
                        "{rows} rows of {heads} heads of {width}: the floats with the copy"
                    );
                    let mut converted = filled(device, &vec![0_u8; count * 2]);
                    device
                        .run(&[kernels
                            .convert_f16(count as u32, &fused, &mut converted)
                            .expect("a conversion")])
                        .expect("it runs");
                    assert_eq!(
                        &both.as_bytes()[count * 4..],
                        converted.as_bytes(),
                        "{rows} rows of {heads} heads of {width}: the half copy"
                    );
                    checked += 1;
                }
            }
        }
    }
    assert_eq!(checked, 36);
}
