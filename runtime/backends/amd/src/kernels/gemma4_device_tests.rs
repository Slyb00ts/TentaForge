// =============================================================================
// File: gemma4_device_tests.rs
// Description: Gemma 4's programs on the card (ADR-0016 amendment of 2026-12-02, slice 5): the Q8 activation quantizer and the Q4_0, Q6_K and exact F16 products over the E2B file's own matrices, each held to the CPU oracle's bits (tenta_backend_cpu::gemma4_oracle), a token alone and among others; the norm and the GELU-tanh gate held to the oracle's within a stated tolerance, alone equal to batch. Opens /dev/kfd on card 1 and is ignored by the gate.
// Example: cargo test --release -p tenta-backend-amd --features amd --lib gemma4_device -- --ignored --nocapture --test-threads=1
// =============================================================================

use super::whisper_runner::WhisperRunner;
use crate::emitter::gemma4_program::{
    ActivationBlock, GeluArguments, Gemma4Kernel, NormArguments, PlaneEncoding, ProductArguments,
    QuantizeArguments,
};
use crate::memory::{MemoryBuffer, MemoryKind};
use crate::submit::NativeContext;
use tenta_backend_cpu::gemma4_oracle;

/// A product checked: its name, encoding, plane, outputs, columns and result stride.
type ProductCase<'a> = (&'a str, PlaneEncoding, &'a [u8], usize, usize, usize);
/// A norm checked: its name, weight, width, segments a token and whether it adds into the stream.
type NormCase<'a> = (&'a str, Option<Vec<f32>>, usize, usize, bool);

/// The E2B file under the test-models directory.
const MODEL: &str = "bench/gemma-4-E2B_q4_0-it.gguf";

/// **The tensors of the E2B file**: each name's bytes, read by the workspace's GGUF reader.
struct File {
    bytes: Vec<u8>,
    tensors: Vec<(String, u64, u64)>,
}

impl File {
    fn open() -> Self {
        use tenta_model_formats::{
            GgufDocument, GgufLimits, GgufReadConstruction, GgufReadInput, GgufReadOutcome,
        };
        let path = tenta_test_models::path(MODEL);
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
        Self {
            bytes: std::fs::read(path).expect("the file"),
            tensors,
        }
    }

    fn tensor(&self, name: &str) -> &[u8] {
        let (_, offset, length) = self
            .tensors
            .iter()
            .find(|(held, _, _)| held == name)
            .unwrap_or_else(|| panic!("{name}"));
        &self.bytes[*offset as usize..(*offset + *length) as usize]
    }
}

/// Values a hidden row of the model can hold: most small, a few large, signs mixed, one block of zeros and one of
/// subnormal magnitudes a row.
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
        // an exact zero in the subnormal block: 127 / m is infinite there, and 0 · ∞ is a NaN whose code is 0
        row[170] = 0.0;
    }
    values
}

/// `values` with a NaN in token 1's columns and an infinity in token 3's: their blocks take a NaN scale and no code.
fn poisoned(mut values: Vec<f32>, k: usize) -> Vec<f32> {
    values[k + 200] = f32::NAN;
    values[3 * k + 5] = f32::INFINITY;
    values
}

/// Equal bits, or a NaN on both sides.
fn same(got: f32, want: f32) -> bool {
    got.to_bits() == want.to_bits() || (got.is_nan() && want.is_nan())
}

fn card() -> NativeContext {
    NativeContext::open(crate::discovery::Device::Second).expect("card 1")
}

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

/// **The quantized rows on the card**: codes, scales and sums of `tokens` rows of `k` values.
struct Quantized {
    codes: MemoryBuffer,
    scales: MemoryBuffer,
    sums: MemoryBuffer,
}

fn quantize(
    context: &NativeContext,
    runner: &mut WhisperRunner<Gemma4Kernel>,
    values: &MemoryBuffer,
    tokens: usize,
    k: usize,
    block: ActivationBlock,
) -> Quantized {
    let zeros = |bytes: usize| buffer(context, &vec![0xa5_u8; bytes]);
    let quantized = Quantized {
        codes: zeros(tokens * k),
        scales: zeros(tokens * k / 32 * 4),
        sums: zeros(tokens * k / 16 * 4),
    };
    let args = QuantizeArguments::new(
        values.va(),
        quantized.codes.va(),
        quantized.scales.va(),
        quantized.sums.va(),
        tokens as u64,
        k as u64,
        block,
    )
    .expect("the arguments");
    runner
        .push(Gemma4Kernel::Quantize, args.workgroups(), &args.kernarg())
        .expect("pushed");
    runner.flush().expect("ran");
    quantized
}

/// **The quantizer answers the CPU's codes, scales and sums**, in blocks of 32 and of 256, over rows with a zero
/// block, subnormal values with an exact zero among them (code 0), large outliers, and a NaN and an infinity (their
/// blocks a NaN scale and codes 0).
///
/// **Mutation caught.** An upper clamp at 126 moves codes and sums.
#[test]
#[ignore = "opens /dev/kfd"]
fn the_quantizer_answers_the_cpu_bits() {
    let context = card();
    let mut runner = WhisperRunner::<Gemma4Kernel>::open(&context).expect("the runner");
    for (tokens, k) in [(1_usize, 1536_usize), (5, 12288), (4, 256)] {
        let mut values = activations(tokens, k, (tokens * k) as u64);
        if tokens > 3 {
            values = poisoned(values, k);
        }
        let on_card = buffer(&context, &floats(&values));
        for (block, size) in [(ActivationBlock::Of32, 32), (ActivationBlock::Of256, 256)] {
            let quantized = quantize(&context, &mut runner, &on_card, tokens, k, block);
            let (codes, scales, sums) =
                gemma4_oracle::q8_blocks(&values, tokens, k, size).expect("the oracle");
            let mut got_codes = vec![0_u8; tokens * k];
            quantized.codes.read(0, &mut got_codes).expect("read");
            let got_scales = quantized
                .scales
                .read_f32(0, tokens * k / size)
                .expect("read");
            let mut got_sums = vec![0_u8; tokens * k / 16 * 4];
            quantized.sums.read(0, &mut got_sums).expect("read");
            let code_differences = got_codes
                .iter()
                .zip(&codes)
                .filter(|(got, want)| **got as i8 != **want)
                .count();
            let scale_differences = got_scales
                .iter()
                .zip(&scales)
                .filter(|(got, want)| got.to_bits() != want.to_bits())
                .count();
            let sum_differences = got_sums
                .as_chunks::<4>()
                .0
                .iter()
                .zip(&sums)
                .filter(|(got, want)| i32::from_le_bytes(**got) != **want)
                .count();
            println!(
                "gemma4_quantize tokens={tokens} k={k} block={size} codes_differing={code_differences} \
                 scales_differing={scale_differences} sums_differing={sum_differences}"
            );
            assert_eq!(
                (code_differences, scale_differences, sum_differences),
                (0, 0, 0)
            );
            assert_eq!(codes[170], 0, "the subnormal block's zero");
            if tokens > 3 {
                assert!(scales[(k + 200) / size].is_nan() && scales[3 * k / size].is_nan());
            }
        }
    }
}

/// One product on the card: the activations quantized (an integer plane) or read as they are (`F16`), then the
/// product, `tokens` rows of `o` values at `ldo` apart.
#[allow(clippy::too_many_arguments)]
fn product(
    context: &NativeContext,
    runner: &mut WhisperRunner<Gemma4Kernel>,
    encoding: PlaneEncoding,
    plane: &MemoryBuffer,
    values: &[f32],
    tokens: usize,
    o: usize,
    k: usize,
    ldo: usize,
) -> Vec<f32> {
    let on_card = buffer(context, &floats(values));
    let quantized = encoding
        .activations()
        .map(|block| quantize(context, runner, &on_card, tokens, k, block));
    let out = buffer(context, &floats(&vec![f32::NAN; tokens * ldo]));
    let (codes, scales, sums) = match &quantized {
        Some(held) => (held.codes.va(), held.scales.va(), held.sums.va()),
        None => (on_card.va(), 0, 0),
    };
    let args = ProductArguments::new(
        encoding,
        out.va(),
        plane.va(),
        codes,
        scales,
        sums,
        o as u64,
        k as u64,
        tokens as u64,
    )
    .and_then(|args| args.with_stride(ldo as u64))
    .expect("the arguments");
    runner
        .push(args.kernel(), args.workgroups(), &args.kernarg())
        .expect("pushed");
    runner.flush().expect("ran");
    let got = out.read_f32(0, tokens * ldo).expect("read");
    for row in got.chunks_exact(ldo) {
        assert!(
            row[o..].iter().all(|value| value.is_nan()),
            "a stored value past the row"
        );
    }
    got.chunks_exact(ldo)
        .flat_map(|row| row[..o].iter().copied())
        .collect()
}

/// **Every product answers the CPU oracle's bits over the file's own matrices**, a batch of nine tokens and each of
/// them alone: the `Q4_0` products of a sliding layer's query (2,048 × 1,536), a shared layer's down (1,536 × 12,288,
/// 48 steps a row) and a per-layer projection (1,536 × 256, one step), the `Q6_K` tied head's first 8,192 rows and
/// its last 4,096 (the plane's end), and the `F16` per-layer input projection (8,960 × 1,536), its result rows at a
/// stride past their values.
///
/// **Mutations caught.** A `Q4_0` block that subtracts its code sum once instead of eight times, a `Q6_K` step that
/// multiplies `d_a · d` first, and an `F16` tree that adds lane 0 to lane 1 (and 2 to 3) last each move most outputs.
#[test]
#[ignore = "opens /dev/kfd"]
fn the_products_answer_the_cpu_bits_alone_and_in_a_batch() {
    let file = File::open();
    let context = card();
    let mut runner = WhisperRunner::<Gemma4Kernel>::open(&context).expect("the runner");
    let head = file.tensor("token_embd.weight");
    let head_row = 1536 / 256 * 210;
    let cases: Vec<ProductCase<'_>> = vec![
        (
            "blk.0.attn_q.weight",
            PlaneEncoding::Q4_0,
            file.tensor("blk.0.attn_q.weight"),
            2048,
            1536,
            2048,
        ),
        (
            "blk.20.ffn_down.weight",
            PlaneEncoding::Q4_0,
            file.tensor("blk.20.ffn_down.weight"),
            1536,
            12288,
            1536,
        ),
        (
            "blk.3.proj.weight",
            PlaneEncoding::Q4_0,
            file.tensor("blk.3.proj.weight"),
            1536,
            256,
            1536,
        ),
        (
            "token_embd.weight[..8192]",
            PlaneEncoding::Q6K,
            &head[..8192 * head_row],
            8192,
            1536,
            8192,
        ),
        (
            "token_embd.weight[-4096..]",
            PlaneEncoding::Q6K,
            &head[head.len() - 4096 * head_row..],
            4096,
            1536,
            4096,
        ),
        (
            "per_layer_model_proj.weight",
            PlaneEncoding::F16,
            file.tensor("per_layer_model_proj.weight"),
            8960,
            1536,
            8960 + 64,
        ),
    ];
    let tokens = 9;
    for (name, encoding, bytes, o, k, ldo) in cases {
        let plane = buffer(&context, bytes);
        let values = activations(tokens, k, (o * k) as u64);
        let want = match encoding {
            PlaneEncoding::Q4_0 => gemma4_oracle::q4_0_product(bytes, o, k, &values, tokens),
            PlaneEncoding::Q6K => gemma4_oracle::q6_k_product(bytes, o, k, &values, tokens),
            PlaneEncoding::F16 => gemma4_oracle::f16_product(bytes, o, k, &values, tokens),
        }
        .expect("the oracle");
        let batch = product(
            &context,
            &mut runner,
            encoding,
            &plane,
            &values,
            tokens,
            o,
            k,
            ldo,
        );
        let differing = |got: &[f32], want: &[f32]| {
            got.iter()
                .zip(want)
                .filter(|(got, want)| got.to_bits() != want.to_bits())
                .count()
        };
        let batch_differing = differing(&batch, &want);
        let mut alone_differing = 0;
        let mut alone_against_batch = 0;
        for token in 0..tokens {
            let alone = product(
                &context,
                &mut runner,
                encoding,
                &plane,
                &values[token * k..(token + 1) * k],
                1,
                o,
                k,
                ldo,
            );
            alone_differing += differing(&alone, &want[token * o..(token + 1) * o]);
            alone_against_batch += differing(&alone, &batch[token * o..(token + 1) * o]);
        }
        println!(
            "gemma4_product {name} o={o} k={k} tokens={tokens} batch_differing={batch_differing} \
             alone_differing={alone_differing} alone_against_batch={alone_against_batch}"
        );
        assert!(
            want.iter().all(|value| value.is_finite()),
            "{name}: the oracle's rows are finite"
        );
        assert_eq!(
            (batch_differing, alone_differing, alone_against_batch),
            (0, 0, 0),
            "{name}"
        );
        // a NaN and an infinity: the integer products answer NaN rows, the exact one carries them as IEEE does, and
        // the other tokens keep their bits
        let values = poisoned(values, k);
        let want = match encoding {
            PlaneEncoding::Q4_0 => gemma4_oracle::q4_0_product(bytes, o, k, &values, tokens),
            PlaneEncoding::Q6K => gemma4_oracle::q6_k_product(bytes, o, k, &values, tokens),
            PlaneEncoding::F16 => gemma4_oracle::f16_product(bytes, o, k, &values, tokens),
        }
        .expect("the oracle");
        let batch = product(
            &context,
            &mut runner,
            encoding,
            &plane,
            &values,
            tokens,
            o,
            k,
            ldo,
        );
        let poisoned_differing = batch
            .iter()
            .zip(&want)
            .filter(|(got, want)| !same(**got, **want))
            .count();
        println!("gemma4_product {name} poisoned_differing={poisoned_differing}");
        assert_eq!(poisoned_differing, 0, "{name}: a NaN and an infinity");
        assert!(
            want[o..2 * o].iter().all(|v| v.is_nan()),
            "{name}: the NaN token"
        );
        assert!(
            want[3 * o..4 * o].iter().all(|v| !v.is_finite()),
            "{name}: the infinite token"
        );
        if encoding != PlaneEncoding::F16 {
            assert!(want[3 * o..4 * o].iter().all(|v| v.is_nan()), "{name}");
        }
        assert!(
            want[..o]
                .iter()
                .chain(&want[4 * o..])
                .chain(&want[2 * o..3 * o])
                .all(|v| v.is_finite()),
            "{name}: the other tokens"
        );
    }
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

/// **The norm answers the oracle's norm within 2^-19 of a segment's largest value**, over the file's own weights at
/// every width the model norms (a head of 256 and of 512 weighted, a value head of 256 unweighted, the hidden row of
/// 1,536) and through the residual form (`h += norm(x) · w`, then `h *= layer_output_scale`); a segment answers the
/// same bits alone and among the others.
///
/// **Mutation caught.** ε read as 2^-6 moves every value by a few percent.
#[test]
#[ignore = "opens /dev/kfd"]
fn the_norm_answers_the_oracle_within_its_tolerance() {
    const TOLERANCE: f64 = 1.0 / (1 << 19) as f64;
    let file = File::open();
    let context = card();
    let mut runner = WhisperRunner::<Gemma4Kernel>::open(&context).expect("the runner");
    let weight = |name: &str| -> Vec<f32> {
        file.tensor(name)
            .as_chunks::<4>()
            .0
            .iter()
            .map(|word| f32::from_le_bytes(*word))
            .collect()
    };
    let epsilon = 1e-6_f32;
    let scale = weight("blk.7.layer_output_scale.weight");
    let cases: Vec<NormCase<'_>> = vec![
        (
            "blk.0.attn_q_norm (8 heads of 256)",
            Some(weight("blk.0.attn_q_norm.weight")),
            256,
            8,
            false,
        ),
        (
            "blk.4.attn_k_norm (a head of 512)",
            Some(weight("blk.4.attn_k_norm.weight")),
            512,
            1,
            false,
        ),
        ("the value norm (unweighted 256)", None, 256, 1, false),
        (
            "blk.7.post_norm, added and scaled (1536)",
            Some(weight("blk.7.post_norm.weight")),
            1536,
            1,
            true,
        ),
    ];
    let tokens = 7;
    for (name, w, width, heads, residual) in cases {
        let segments = tokens * heads;
        let x = activations(segments, width, (width * heads) as u64);
        let h = activations(segments, width, 99);
        let ones = vec![1.0_f32; width];
        let wb = w.as_ref().map(|w| buffer(&context, &floats(w)));
        let sb = buffer(&context, &floats(&scale));
        let xb = buffer(&context, &floats(&x));
        let run =
            |runner: &mut WhisperRunner<Gemma4Kernel>, from: usize, count: usize| -> Vec<f32> {
                let first = if residual {
                    h[from * width..(from + count) * width].to_vec()
                } else {
                    vec![f32::NAN; count * width]
                };
                let out = buffer(&context, &floats(&first));
                let mut args = NormArguments::new(
                    out.va(),
                    xb.va() + (from * width * 4) as u64,
                    wb.as_ref().map(MemoryBuffer::va),
                    count as u64,
                    width as u64,
                    epsilon,
                )
                .expect("the arguments");
                if residual {
                    args = args.adding().scaled_by(sb.va());
                }
                runner
                    .push(Gemma4Kernel::Norm, args.workgroups(), &args.kernarg())
                    .expect("pushed");
                runner.flush().expect("ran");
                out.read_f32(0, count * width).expect("read")
            };
        let batch = run(&mut runner, 0, segments);
        let mut want = Vec::with_capacity(segments * width);
        for (segment, row) in x.chunks_exact(width).enumerate() {
            let normed = gemma4_oracle::rms_norm(row, w.as_deref().unwrap_or(&ones), epsilon)
                .expect("the oracle");
            if residual {
                want.extend(
                    normed
                        .iter()
                        .zip(&h[segment * width..(segment + 1) * width])
                        .map(|(n, h)| (h + n) * scale[0]),
                );
            } else {
                want.extend(normed);
            }
        }
        let mut alone_against_batch = 0;
        let mut worst = 0.0_f64;
        for segment in 0..segments {
            let at = segment * width..(segment + 1) * width;
            let alone = run(&mut runner, segment, 1);
            alone_against_batch += alone
                .iter()
                .zip(&batch[at.clone()])
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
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

/// **The GELU-tanh gate answers the oracle's within 2^-20 of each value's own magnitude** (or `2^-20` absolute below
/// one), over gates from −12 to 12 and the activations' own spread; a value's bits are the same in any count.
///
/// **Mutation caught.** `√(2/π)` rounded to 0.8 moves values by about 10^-2.
#[test]
#[ignore = "opens /dev/kfd"]
fn the_gelu_gate_answers_the_oracle_within_its_tolerance() {
    const TOLERANCE: f64 = 1.0 / (1 << 20) as f64;
    let context = card();
    let mut runner = WhisperRunner::<Gemma4Kernel>::open(&context).expect("the runner");
    let count = 1 << 16;
    let gate: Vec<f32> = (0..count)
        .map(|i| (i as f32 - (count / 2) as f32) * (24.0 / count as f32))
        .chain(activations(1, 4096, 5))
        .collect();
    let other = activations(1, gate.len().next_multiple_of(256), 6)[..gate.len()].to_vec();
    let (gb, ob) = (
        buffer(&context, &floats(&gate)),
        buffer(&context, &floats(&other)),
    );
    let run = |runner: &mut WhisperRunner<Gemma4Kernel>, n: usize| -> Vec<f32> {
        let out = buffer(&context, &floats(&vec![f32::NAN; n]));
        let args = GeluArguments::new(out.va(), gb.va(), ob.va(), n as u64).expect("the arguments");
        runner
            .push(Gemma4Kernel::GeluGate, args.workgroups(), &args.kernarg())
            .expect("pushed");
        runner.flush().expect("ran");
        out.read_f32(0, n).expect("read")
    };
    let got = run(&mut runner, gate.len());
    let few = run(&mut runner, 37);
    let mut worst = 0.0_f64;
    for ((g, o), got) in gate.iter().zip(&other).zip(&got) {
        let want = f64::from(gemma4_oracle::gelu_tanh(*g) * *o);
        let error = (f64::from(*got) - want).abs() / want.abs().max(1.0);
        worst = worst.max(error);
    }
    let differing = few
        .iter()
        .zip(&got)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    println!(
        "gemma4_gelu_gate values={} worst={worst:.3e} few_against_all={differing}",
        gate.len()
    );
    assert!(worst <= TOLERANCE, "{worst:e}");
    assert_eq!(differing, 0);
}
