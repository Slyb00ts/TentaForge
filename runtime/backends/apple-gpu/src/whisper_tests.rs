// =============================================================================
// File: whisper_tests.rs
// Description: The Metal Whisper engine against the retained references: the encoder output of the Hugging Face model on the JFK window, and the greedy tokens of the pinned whisper.cpp oracle.
// Example: cargo test --release -p tenta-backend-apple-gpu --features apple-gpu whisper -- --ignored --nocapture
// =============================================================================

//! **Ignored, and loud when an input is missing.** `whisper/ggml-base.bin` of the test models' directory is the pinned base file,
//! `whisper/jfk-mel.f32` of the test models' directory the Hugging Face log-mel of the JFK clip (`80 x 3000` f32 little endian,
//! decompressed from `evidence/TF-P02-081/hf-reference-readiness-20261008`) and
//! `whisper/jfk-encoder.f32` of the test models' directory that model's encoder output (`1500 x 512` f32).

use crate::device::MetalDevice;
use crate::device_tests::DEVICE;
use crate::whisper::{EncoderKernels, NamedTensor, PlaneKind, WhisperDims, WhisperEngine};

/// An input of these tests, a fixed file under `whisper` of the test models' directory (the tests are ignored and loud when it is missing).
fn path(name: &str) -> std::path::PathBuf {
    std::path::PathBuf::from(tenta_test_models::path(""))
        .join("whisper")
        .join(name)
}

fn floats(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect()
}

struct Tensor {
    name: String,
    kind: PlaneKind,
    start: usize,
    end: usize,
}

/// A small independent parse of the original GGML framing: the eleven hyperparameters, the mel
/// table, the vocabulary, then every tensor.
fn parse(file: &[u8]) -> (Vec<i32>, Vec<Tensor>) {
    let mut at = 0_usize;
    let i32_at = |at: &mut usize| {
        let v = i32::from_le_bytes(file[*at..*at + 4].try_into().expect("four bytes"));
        *at += 4;
        v
    };
    assert_eq!(i32_at(&mut at), 0x6767_6d6c, "the GGML magic");
    let hyper: Vec<i32> = (0..11).map(|_| i32_at(&mut at)).collect();
    let (mels, fft) = (i32_at(&mut at), i32_at(&mut at));
    at += (mels * fft * 4) as usize;
    let vocabulary = i32_at(&mut at);
    for _ in 0..vocabulary {
        let length = i32_at(&mut at) as usize;
        at += length;
    }
    let mut tensors = Vec::new();
    while at < file.len() {
        let dims = i32_at(&mut at) as usize;
        let name_length = i32_at(&mut at) as usize;
        let kind = i32_at(&mut at);
        let mut elements = 1_usize;
        for _ in 0..dims {
            elements *= i32_at(&mut at) as usize;
        }
        let name = String::from_utf8(file[at..at + name_length].to_vec()).expect("a name");
        at += name_length;
        let (kind, size) = match kind {
            0 => (PlaneKind::F32, 4),
            1 => (PlaneKind::F16, 2),
            other => panic!("tensor type {other}"),
        };
        tensors.push(Tensor {
            name,
            kind,
            start: at,
            end: at + elements * size,
        });
        at += elements * size;
    }
    assert_eq!(at, file.len(), "the file ends on a tensor");
    (hyper, tensors)
}

fn engine_of(device: &MetalDevice, file: &[u8]) -> WhisperEngine {
    engine_with_seats(device, file, 1)
}

fn engine_with_seats(device: &MetalDevice, file: &[u8], seats: usize) -> WhisperEngine {
    let (hyper, tensors) = parse(file);
    let dims = WhisperDims {
        vocabulary: hyper[0] as usize,
        audio_context: hyper[1] as usize,
        state: hyper[2] as usize,
        heads: hyper[3] as usize,
        audio_layers: hyper[4] as usize,
        text_context: hyper[5] as usize,
        text_layers: hyper[8] as usize,
        mel_bands: hyper[9] as usize,
    };
    let named: Vec<NamedTensor<'_>> = tensors
        .iter()
        .map(|t| NamedTensor {
            name: &t.name,
            kind: t.kind,
            bytes: &file[t.start..t.end],
        })
        .collect();
    WhisperEngine::new(
        device,
        dims,
        crate::whisper::speech_seat_plan(seats, dims.text_context),
        &named,
    )
    .expect("the engine")
}

/// **The encoder's product equals the reference's and the greedy tokens equal the oracle's.**
#[test]
#[ignore = "reads the Whisper base file and the retained reference dumps"]
fn whisper_base_on_the_jfk_clip() {
    let file = std::fs::read(path("ggml-base.bin")).expect("the GGML file");
    let mel = floats(&std::fs::read(path("jfk-mel.f32")).expect("the mel"));
    let reference = floats(&std::fs::read(path("jfk-encoder.f32")).expect("the encoder"));
    let _turn = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let device = MetalDevice::open_default().expect("a Metal device");
    let mut engine = engine_of(&device, &file);
    let started = std::time::Instant::now();
    engine
        .encode(&device, None, 0, &mel)
        .expect("the encoder ran");
    eprintln!("encoder window: {:?}", started.elapsed());
    let encoded = engine
        .encoded_for_test(&device)
        .expect("the encoder output");
    assert_eq!(encoded.len(), reference.len());
    let (mut worst, mut norm, mut diff) = (0.0_f32, 0.0_f64, 0.0_f64);
    for (a, b) in encoded.iter().zip(&reference) {
        worst = worst.max((a - b).abs());
        norm += f64::from(*b) * f64::from(*b);
        diff += f64::from(a - b) * f64::from(a - b);
    }
    eprintln!(
        "encoder vs reference: max abs {worst}, relative l2 {}",
        (diff / norm).sqrt()
    );
    assert!((diff / norm).sqrt() < 2.0e-3, "the encoder output differs");

    let expected = [
        400_u32, 370, 452, 7177, 6280, 11, 1029, 406, 437, 428, 1941, 393, 360, 337, 291, 11, 1029,
        437, 291, 393, 360, 337, 428, 1941, 13, 50257,
    ];
    let prompt = [50258_u32, 50259, 50359, 50363];
    let mut tokens = Vec::new();
    let mut fed: Vec<u32> = prompt.to_vec();
    let started = std::time::Instant::now();
    for _ in 0..40 {
        let rows = engine
            .decode(&device, None, 0, &fed, &[fed.len() - 1])
            .expect("a decoder step");
        let best = rows[0]
            .iter()
            .enumerate()
            .fold((0_usize, f32::NEG_INFINITY), |best, (i, v)| {
                if *v > best.1 { (i, *v) } else { best }
            })
            .0 as u32;
        tokens.push(best);
        if best == 50257 {
            break;
        }
        fed = vec![best];
    }
    eprintln!("{} decoded tokens in {:?}", tokens.len(), started.elapsed());
    assert_eq!(tokens, expected);

    // The same text fed whole: the prompt and the first twelve answers in one decode, the logits of
    // the last thirteen positions asked at once (a teacher-forced pass), each argmax the next token.
    engine.truncate(0, 0);
    let mut whole: Vec<u32> = prompt.to_vec();
    whole.extend_from_slice(&expected[..12]);
    let asked: Vec<usize> = (prompt.len() - 1..whole.len()).collect();
    let rows = engine
        .decode(&device, None, 0, &whole, &asked)
        .expect("a long decode");
    let argmax = |row: &Vec<f32>| {
        row.iter()
            .enumerate()
            .fold((0_usize, f32::NEG_INFINITY), |best, (i, v)| {
                if *v > best.1 { (i, *v) } else { best }
            })
            .0 as u32
    };
    let batched: Vec<u32> = rows.iter().map(argmax).collect();
    assert_eq!(
        batched,
        expected[..13],
        "a batch of rows answers what one step at a time did"
    );
    // And the cache holds them: one more token continues the sentence.
    let next = engine
        .decode(&device, None, 0, &[expected[12]], &[0])
        .expect("a continuation");
    assert_eq!(argmax(&next[0]), expected[13]);
}

/// **A decode step for several seats in one pass answers, bit for bit, the row each seat's step
/// answers alone, whatever positions the seats are at and however the round's members change.**
/// Four seats hold the same window and differ in the tokens they are fed: three start at positions
/// 4, 40 and 117, the fourth joins at round 3 (its window encoded and its prompt fed between two
/// rounds, as a request arriving late is) and the second leaves after round 5 (its cross region
/// dropped). The logits of every step of every seat from the batched passes are compared with the
/// solo steps of a second engine. No seat holds caches before a pass needs them, and a retired
/// seat's caches go back and are made again for its next window (the memory plan's S1a).
///
/// **Mutation.** Give a row of the batched pass another seat's position or cache (a swapped
/// `first`, a cache slot of the wrong seat), or sum the rows of the batched products in another
/// order: a row differs and this fails.
#[test]
#[ignore = "reads the Whisper base file (whisper/ggml-base.bin of the test models)"]
fn a_batched_decode_step_answers_each_seats_solo_row_bit_for_bit() {
    let file = std::fs::read(path("ggml-base.bin")).expect("the GGML file");
    // A window of deterministic pseudo-random log-mel values: the test compares two ways of running
    // the same decoder, so it needs no recording.
    let mut state = 0x2545_f491_u32;
    let mel: Vec<f32> = (0..80 * 3000)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 8) as f32 / (1_u32 << 24) as f32 * 2.0 - 1.0
        })
        .collect();
    let _turn = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let device = MetalDevice::open_default().expect("a Metal device");
    let arena = device.allocate(16).expect("a buffer");
    let seats = 4;
    let prompt = [50258_u32, 50259, 50359, 50363];
    // The tokens each seat has been fed before it joins the rounds: positions 4, 40, 117 and 9.
    let history: [Vec<u32>; 4] = [
        Vec::new(),
        (0..36).map(|i| 400 + 37 * i).collect(),
        (0..113).map(|i| 300 + 29 * i).collect(),
        (0..5).map(|i| 1000 + 13 * i).collect(),
    ];
    let joins_at = [0_usize, 0, 0, 3];
    let leaves_after = [usize::MAX, 5, usize::MAX, usize::MAX];
    let mut solo = engine_with_seats(&device, &file, seats);
    let mut together = engine_with_seats(&device, &file, seats);
    // **No seat holds caches before a pass needs them** (the memory plan's S1a): the cut makes the
    // session's buffers alone.
    assert_eq!(
        (solo.seats_with_buffers(), together.seats_with_buffers()),
        (0, 0)
    );
    let mut positions = [0_usize; 4];
    let mut tokens = [400_u32, 370, 452, 7177];
    for round in 0..10 {
        for seat in 0..seats {
            if joins_at[seat] == round {
                let mut fed = prompt.to_vec();
                fed.extend_from_slice(&history[seat]);
                for engine in [&mut solo, &mut together] {
                    engine
                        .encode_features(&device, &arena, seat, 80, 3000, &mel)
                        .expect("a window");
                    engine
                        .step_from(&device, &arena, seat, 0, &fed)
                        .expect("the history");
                }
                positions[seat] = fed.len();
            }
        }
        let members: Vec<usize> = (0..seats)
            .filter(|seat| joins_at[*seat] <= round && round <= leaves_after[*seat])
            .collect();
        let steps: Vec<(usize, usize, u32)> = members
            .iter()
            .map(|&seat| (seat, positions[seat], tokens[seat]))
            .collect();
        let batched = together
            .step_batch(&device, &arena, &steps)
            .expect("a batched pass");
        let width = batched.len() / steps.len();
        for (member, &(seat, position, token)) in steps.iter().enumerate() {
            let alone = solo
                .step_from(&device, &arena, seat, position, &[token])
                .expect("a solo step");
            let row = &batched[member * width..(member + 1) * width];
            assert!(
                row.iter()
                    .zip(&alone)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "round {round} seat {seat} at {position}: the batched row is not the solo row"
            );
            positions[seat] += 1;
            tokens[seat] = row
                .iter()
                .enumerate()
                .fold((0_usize, f32::NEG_INFINITY), |best, (i, v)| {
                    if *v > best.1 { (i, *v) } else { best }
                })
                .0 as u32;
        }
        for (seat, _) in leaves_after
            .iter()
            .enumerate()
            .filter(|(_, last)| **last == round)
        {
            for engine in [&mut solo, &mut together] {
                engine.truncate(seat, 0);
                engine.drop_cross(seat);
            }
        }
    }
    assert_eq!(together.seats_with_buffers(), seats);
    // A retired seat's caches go back; a new window on it makes them again and answers as before.
    together.release_seat_buffers(1).expect("given back");
    assert_eq!(together.seats_with_buffers(), seats - 1);
    for engine in [&mut solo, &mut together] {
        engine
            .pool_mut()
            .release(1)
            .expect("the seat's positions go back");
    }
    let fed = prompt.to_vec();
    let mut rows = Vec::new();
    for engine in [&mut solo, &mut together] {
        engine
            .encode_features(&device, &arena, 1, 80, 3000, &mel)
            .expect("a window");
        rows.push(
            engine
                .step_from(&device, &arena, 1, 0, &fed)
                .expect("the prompt"),
        );
    }
    assert!(
        rows[0]
            .iter()
            .zip(&rows[1])
            .all(|(a, b)| a.to_bits() == b.to_bits()),
        "a seat whose caches were made again answers its row"
    );
    assert_eq!(together.seats_with_buffers(), seats);
}

/// **The plain encoder kernels answer right on this device** (the path a device without the hand layout
/// runs, forced here): the open-time known-answer test of `Pipelines::compile_with` passes, with the
/// device really opened and no model file read.
#[test]
#[ignore = "opens the Metal device"]
fn the_plain_whisper_kernels_pass_their_known_answers_on_this_device() {
    let _turn = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let device = MetalDevice::open_default().expect("a Metal device");
    let pipelines = crate::whisper::Pipelines::compile_with(&device, EncoderKernels::Scalar)
        .expect("the scalar kernels answer right");
    assert!(
        pipelines.has_no_matrix_units(),
        "the scalar reference: no half-activation pipelines"
    );
    let pipelines = crate::whisper::Pipelines::compile_with(&device, EncoderKernels::Simdgroup)
        .expect("the simdgroup-matrix kernels answer right");
    assert!(!pipelines.has_no_matrix_units());
}

/// Deterministic values in [-1, 1) (xorshift64*), rounded to half.
pub(crate) fn half_noise(count: usize, seed: u64) -> Vec<f32> {
    let mut state = 0x9e37_79b9_7f4a_7c15_u64 ^ seed.wrapping_mul(0x2545_f491_4f6c_dd1d);
    (0..count)
        .map(|_| {
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            let word = state.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 40;
            let value = (word as f32 / (1_u64 << 23) as f32) - 1.0;
            tenta_quant::fp16_to_f32(tenta_quant::f32_to_fp16(value))
        })
        .collect()
}

pub(crate) fn buffer_of(device: &MetalDevice, bytes: &[u8]) -> crate::device::MetalBuffer {
    let mut buffer = device.allocate(bytes.len()).expect("a buffer");
    buffer.write(bytes).expect("written");
    buffer
}

pub(crate) fn halves(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|v| tenta_quant::f32_to_fp16(*v).to_le_bytes())
        .collect()
}

fn float_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// One dispatch of a kernel with the encoder's binding order: three inputs (and the bias and residual
/// slots of a product), one output, the parameter words.
pub(crate) fn dispatch(
    device: &MetalDevice,
    pipeline: &crate::device::MetalPipeline,
    inputs: &[&crate::device::MetalBuffer],
    output: &mut crate::device::MetalBuffer,
    words: &[u32],
    (groups, threads): ([usize; 3], [usize; 3]),
) {
    use crate::device::{MetalBinding, MetalDispatch};
    let mut bindings: Vec<MetalBinding<'_>> = inputs
        .iter()
        .map(|buffer| MetalBinding::Read(buffer))
        .collect();
    bindings.push(MetalBinding::Write(output));
    bindings.push(MetalBinding::Inline(crate::whisper::params(words)));
    device
        .run(&[MetalDispatch::checked(pipeline, bindings, groups, threads)])
        .expect("the dispatch runs");
}

/// The token counts every order test serves a row at, and the full call they are compared with.
pub(crate) const ORDER_COUNTS: [usize; 4] = [1, 7, 33, 1500];
pub(crate) const ORDER_FULL: usize = 2048;

/// **The simdgroup-matrix product gives a row the same bits at every token count** (the order
/// contract: each output element's K sum is one accumulator over 8-wide chunks in ascending order):
/// rows 0..M of an M = 1, 7, 33 and 1500 call equal those rows of the 2048-token call bit for bit,
/// for both outputs and the bias, exact GELU, tanh GELU and residual epilogues. **Against the scalar
/// reference** (`ws_plain_gemm_f32`, the same exact half products summed in index order) every
/// element differs by at most 2 * depth * 2^-24 * (sum |a_k w_k| + |bias|), the bound of two f32
/// summation orders: rounding, not meaning.
#[test]
#[ignore = "opens the Metal device"]
fn the_simdgroup_product_sums_a_row_in_one_order_at_every_token_count() {
    let _turn = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let device = MetalDevice::open_default().expect("a Metal device");
    let library = device
        .compile(crate::whisper::WHISPER_SOURCE)
        .expect("the Whisper source compiles");
    let pipeline = |name: &str| device.pipeline(&library, name).expect("a pipeline");
    let (sg_f32, sg_h, plain_f32) = (
        pipeline("ws_sg_gemm_f32"),
        pipeline("ws_sg_gemm_h"),
        pipeline("ws_plain_gemm_f32"),
    );
    let (rows, depth) = (200_usize, 520_usize);
    let a = half_noise(ORDER_FULL * depth, 1);
    let w: Vec<f32> = half_noise(rows * depth, 2)
        .iter()
        .map(|v| tenta_quant::fp16_to_f32(tenta_quant::f32_to_fp16(v * 0.125)))
        .collect();
    let bias = half_noise(rows, 3);
    let residual = half_noise(ORDER_FULL * rows, 4);
    let (a_buffer, w_buffer) = (
        buffer_of(&device, &halves(&a)),
        buffer_of(&device, &halves(&w)),
    );
    let bias_buffer = buffer_of(&device, &float_bytes(&bias));
    let residual_buffer = buffer_of(&device, &float_bytes(&residual));
    let grid = |tokens: usize| crate::whisper::EncoderKernels::Simdgroup.product_grid(tokens, rows);
    let run = |pipeline: &crate::device::MetalPipeline, size: usize, tokens: usize, flags: u32| {
        let mut out = device.allocate(tokens * rows * size).expect("a buffer");
        dispatch(
            &device,
            pipeline,
            &[&a_buffer, &w_buffer, &bias_buffer, &residual_buffer],
            &mut out,
            &[tokens as u32, rows as u32, depth as u32, flags],
            grid(tokens),
        );
        out.as_bytes().to_vec()
    };
    for (pipeline, size) in [(&sg_f32, 4_usize), (&sg_h, 2)] {
        for flags in [1_u32, 1 | 2, 1 | 8 | 4] {
            let full = run(pipeline, size, ORDER_FULL, flags);
            for tokens in ORDER_COUNTS {
                let part = run(pipeline, size, tokens, flags);
                assert!(
                    part == full[..tokens * rows * size],
                    "a {tokens}-token call (output {size} bytes, flags {flags}) moves a row's bits"
                );
            }
        }
    }
    let fast = run(&sg_f32, 4, ORDER_FULL, 1);
    let reference = {
        let mut out = device.allocate(ORDER_FULL * rows * 4).expect("a buffer");
        dispatch(
            &device,
            &plain_f32,
            &[&a_buffer, &w_buffer, &bias_buffer, &residual_buffer],
            &mut out,
            &[ORDER_FULL as u32, rows as u32, depth as u32, 1],
            crate::whisper::EncoderKernels::Scalar.product_grid(ORDER_FULL, rows),
        );
        floats(out.as_bytes())
    };
    let fast = floats(&fast);
    let mut worst = 0.0_f64;
    for token in 0..ORDER_FULL {
        for row in 0..rows {
            let magnitude = (0..depth)
                .map(|k| f64::from((a[token * depth + k] * w[row * depth + k]).abs()))
                .sum::<f64>()
                + f64::from(bias[row].abs());
            let bound = 2.0 * depth as f64 * f64::powi(2.0, -24) * magnitude;
            let at = token * rows + row;
            let difference = f64::from((fast[at] - reference[at]).abs());
            worst = worst.max(difference / bound);
            assert!(
                difference <= bound,
                "token {token} row {row}: {} against the scalar {}",
                fast[at],
                reference[at]
            );
        }
    }
    eprintln!("simdgroup product vs scalar: worst difference {worst:.3e} of the bound");
}

/// **The simdgroup-matrix speech attention gives a query row the same bits at every query count**:
/// rows 0..M of an M = 1, 7, 33 and 1500 query call over 1500 keys equal those rows of the 2048-query
/// call bit for bit. **Against the scalar reference** (`ws_attention_f32` over the same half-rounded
/// inputs, exact f32 probabilities and an f32 output) every element differs by at most 2^-10 (the
/// half output and the half probabilities of P.V): rounding, not meaning.
#[test]
#[ignore = "opens the Metal device"]
fn the_simdgroup_speech_attention_gives_a_row_one_order_at_every_query_count() {
    let _turn = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let device = MetalDevice::open_default().expect("a Metal device");
    let library = device
        .compile(crate::whisper::WHISPER_SOURCE)
        .expect("the Whisper source compiles");
    let fast = device
        .pipeline(&library, "ws_sg_attention")
        .expect("a pipeline");
    let scalar = device
        .pipeline(&library, "ws_attention_f32")
        .expect("a pipeline");
    let (heads, keys) = (2_usize, 1500_usize);
    let stride = heads * 64;
    let q = half_noise(ORDER_FULL * stride, 5);
    let k = half_noise(keys * stride, 6);
    let v = half_noise(keys * stride, 7);
    let (q_buffer, k_buffer, v_buffer) = (
        buffer_of(&device, &float_bytes(&q)),
        buffer_of(&device, &float_bytes(&k)),
        buffer_of(&device, &float_bytes(&v)),
    );
    let scale = 0.5_f32;
    let run = |queries: usize| {
        let mut out = device.allocate(queries * stride * 2).expect("a buffer");
        dispatch(
            &device,
            &fast,
            &[&q_buffer, &k_buffer, &v_buffer],
            &mut out,
            &[
                queries as u32,
                keys as u32,
                heads as u32,
                u32::MAX,
                scale.to_bits(),
            ],
            crate::whisper::EncoderKernels::Simdgroup.attention_grid(heads, queries),
        );
        out.as_bytes().to_vec()
    };
    let full = run(ORDER_FULL);
    for queries in ORDER_COUNTS {
        assert!(
            run(queries) == full[..queries * stride * 2],
            "a {queries}-query call moves a row's bits"
        );
    }
    let mut out = device.allocate(ORDER_FULL * stride * 4).expect("a buffer");
    dispatch(
        &device,
        &scalar,
        &[&q_buffer, &k_buffer, &v_buffer],
        &mut out,
        &[
            ORDER_FULL as u32,
            keys as u32,
            heads as u32,
            u32::MAX,
            scale.to_bits(),
        ],
        ([ORDER_FULL, heads, 1], [128, 1, 1]),
    );
    let reference = floats(out.as_bytes());
    let got: Vec<f32> = full
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| tenta_quant::fp16_to_f32(u16::from_le_bytes(*b)))
        .collect();
    let worst = got
        .iter()
        .zip(&reference)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    eprintln!("simdgroup speech attention vs scalar: worst difference {worst:e}");
    assert!(worst <= f32::powi(2.0, -10), "worst difference {worst}");
}
