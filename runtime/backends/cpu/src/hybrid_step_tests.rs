// =============================================================================
// File: hybrid_step_tests.rs
// Description: The CPU hybrid Qwen3.5 step (TF-P02-104 slice 2) held to its contracts: a synthetic model whose logits are the same bits however a prompt is cut, on any thread count and ISA level, with the seat's position rules; and, run by hand, the real Qwen3.5-0.8B and 4B files against the independent f64 reference (layer by layer, and the greedy tokens and logits of a pinned prompt set), the same invariance on the real 0.8B, and the diagnostic prefill and decode speed.
// Example: cargo test --release -p tenta-backend-cpu --lib hybrid_step_tests -- --ignored --nocapture --test-threads=1
// =============================================================================

//! **Inputs of the ignored tests.** `TENTA_QWEN35_08B` (default
//! `<test models>/bench/Qwen3.5-0.8B-Q4_K_M.gguf`) and `TENTA_QWEN35_4B` (default
//! `<test models>/bench/Qwen3.5-4B-Q4_K_M.gguf`). The engine reads the file the way the plugin does
//! (admitted, produced into the `qwen35-hybrid` manifest, uploaded and sealed through the words); the
//! reference reads the GGUF itself (`tenta_reference::qwen35`, f64).

use crate::dense_kernels::{Layout, Quant, f16_bits};
use crate::encoder_int::Compute;
use crate::hybrid_engine::{
    HybridLayer, HybridPlane, HybridProgram, HybridSeat, HybridWidths, Mixer, PARTICIPANTS,
};
use crate::hybrid_step::{LayerPoint, StepOptions, rotate_halves};
use std::sync::Arc;
use tenta_cpu_simd::{Isa, SimdLevel};

/// A small deterministic generator.
pub(super) struct Rng(pub(super) u64);

impl Rng {
    pub(super) fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0 >> 33
    }

    /// Uniform in `[-1, 1)`.
    fn unit(&mut self) -> f32 {
        (self.next() % 2048) as f32 / 1024.0 - 1.0
    }
}

/// The widths of the synthetic hybrid: every product's columns a whole number of blocks.
pub(super) const TINY: HybridWidths = HybridWidths {
    hidden: 256,
    feed_forward: 512,
    query_heads: 2,
    kv_heads: 1,
    head_dim: 128,
    rotary_dim: 32,
    key_heads: 2,
    value_heads: 4,
    state: 64,
    conv_kernel: 4,
    vocabulary: 96,
};

/// **A four-layer synthetic hybrid** (recurrent, attention, recurrent, attention: an interval of
/// two) over random resident `Q8_0` planes, row-major, with norms near one, small convolution taps,
/// negative `ssm_a` and small step biases.
pub(super) fn tiny_program() -> (HybridProgram, Vec<u8>) {
    let w = TINY;
    let mut rng = Rng(0x5eed);
    let mut arena = Vec::new();
    let mut plane = |rng: &mut Rng, rows: usize, columns: usize| -> HybridPlane {
        let offset = arena.len();
        let scale = f16_bits(1.0 / (74.0 * (columns as f32).sqrt()));
        for _ in 0..rows * columns / 256 {
            for _ in 0..8 {
                arena.extend_from_slice(&scale.to_le_bytes());
            }
            for _ in 0..256 {
                arena.push(rng.next() as u8);
            }
        }
        HybridPlane {
            quant: Quant::Q8,
            layout: Layout::RowMajor,
            offset,
            rows,
            stored_rows: rows,
            columns,
        }
    };
    let mut vectors = Vec::new();
    let mut vector = |rng: &mut Rng, length: usize, base: f32, spread: f32| -> usize {
        let at = vectors.len();
        vectors.extend((0..length).map(|_| base + spread * rng.unit()));
        at
    };
    let mut layers = Vec::new();
    for ordinal in 0..4 {
        let attn_norm = vector(&mut rng, w.hidden, 1.0, 0.2);
        let post_norm = vector(&mut rng, w.hidden, 1.0, 0.2);
        let mixer = if ordinal % 2 == 1 {
            Mixer::Attention {
                query: plane(&mut rng, w.query_rows(), w.hidden),
                key: plane(&mut rng, w.kv(), w.hidden),
                value: plane(&mut rng, w.kv(), w.hidden),
                output: plane(&mut rng, w.hidden, w.attended()),
                query_norm: vector(&mut rng, w.head_dim, 1.0, 0.2),
                key_norm: vector(&mut rng, w.head_dim, 1.0, 0.2),
            }
        } else {
            Mixer::Recurrence {
                qkv: plane(&mut rng, w.channels(), w.hidden),
                gate: plane(&mut rng, w.inner(), w.hidden),
                alpha: plane(&mut rng, w.value_heads, w.hidden),
                beta: plane(&mut rng, w.value_heads, w.hidden),
                output: plane(&mut rng, w.hidden, w.inner()),
                ssm_norm: vector(&mut rng, w.state, 1.0, 0.2),
                conv: vector(&mut rng, w.channels() * w.conv_kernel, 0.0, 0.5),
                ssm_a: vector(&mut rng, w.value_heads, -0.5, 0.4),
                dt_bias: vector(&mut rng, w.value_heads, 0.0, 0.5),
            }
        };
        layers.push(HybridLayer {
            mixer,
            ffn_gate: plane(&mut rng, w.feed_forward, w.hidden),
            ffn_up: plane(&mut rng, w.feed_forward, w.hidden),
            ffn_down: plane(&mut rng, w.hidden, w.feed_forward),
            attn_norm,
            post_norm,
        });
    }
    let embedding = plane(&mut rng, w.vocabulary, w.hidden);
    let output_norm = vector(&mut rng, w.hidden, 1.0, 0.2);
    let program = HybridProgram {
        parts: std::sync::Mutex::new(Vec::new()),
        suppressed: Vec::new(),
        widths: w,
        layers,
        embedding,
        head: embedding,
        output_norm,
        vectors,
        epsilon: 1e-6,
        rope_base: 10_000_000.0,
        full_attention_interval: 2,
        // the synthetic vocabulary's last token stands for the image placeholder (slice 4 tests)
        image_token: Some(w.vocabulary as u32 - 1),
        prompt_compute: crate::encoder_int::Compute::Exact,
        decode_compute: crate::encoder_int::Compute::Exact,
    };
    (program, arena)
}

/// The logits a run answers, by the position of the token they follow.
type Answers = Vec<(usize, Vec<f32>)>;

/// Runs `tokens` from position zero in calls of `cut` tokens, asking for the logits at the end of
/// every call.
fn run_cut(
    program: &HybridProgram,
    weights: &[u8],
    seat: &mut HybridSeat,
    tokens: &[u32],
    cut: usize,
    options: StepOptions,
) -> Answers {
    let mut answers = Vec::new();
    let mut at = 0;
    for part in tokens.chunks(cut) {
        let mut row = vec![0.0_f32; program.widths.vocabulary];
        program
            .step_with(
                options,
                weights,
                seat,
                part,
                at,
                Some(&mut row),
                &mut |_, _, _| {},
            )
            .expect("a step");
        at += part.len();
        answers.push((at - 1, row));
    }
    answers
}

/// Holds every answer of `run` to the bits `singles` (one token a call) answered at its position.
fn assert_same_bits(what: &str, singles: &Answers, run: &Answers) {
    for (position, row) in run {
        let single = &singles[*position].1;
        let same = row
            .iter()
            .zip(single)
            .all(|(a, b)| a.to_bits() == b.to_bits());
        assert!(
            same,
            "{what}: the logits after position {position} differ from one token a call"
        );
    }
}

/// **A token's logits are the same bits however its prompt is cut, on 1, 2, 8 or 16 participants
/// and at the scalar and AVX2 levels as at the detected one** — over two seat chunks (a prompt of
/// 300 tokens on a seat whose chunk is 256), with the continuation decoded one token a step after
/// each.
///
/// **Mutations caught:** a reduction whose order follows the tokens of a call (a sum over the chunk,
/// a tile that changes with the count), a convolution window that is not carried across calls or
/// is shifted by the wrong count, a delta rule started at the wrong state, a rotary or a cache
/// written at a position counted from the call instead of the seat, an attention that reads past
/// its own position.
#[test]
fn a_tokens_logits_do_not_depend_on_the_cut_the_threads_or_the_isa() {
    tokens_do_not_depend_on_the_cut(Compute::Exact, Compute::Exact);
}

/// **The same for the integer prompt product** (the owner's decision of 2026-11-06: `Q8` activations against the planes' own codes): a prompt token's row is the same bits however the prompt
/// is cut, on any participants and at any level.
///
/// **Mutations caught:** an activation block quantised across two tokens, a tile of the integer product that follows the call's rows, a block scale taken from the pass's largest value.
#[test]
fn an_integer_prompt_tokens_logits_do_not_depend_on_the_cut_the_threads_or_the_isa() {
    tokens_do_not_depend_on_the_cut(Compute::Int, Compute::Exact);
}

/// **The same with the integer decode** (the owner's decision of 2026-11-25: `decode-activation` names `Q8` blocks, so a decode token's planes and every token's
/// vocabulary head read the integer product): with both modes integer a token is one product on every road, so one token a call (a decode step's shape) and every cut
/// (a prompt chunk's) answer the same bits, on any participants and at any level.
///
/// **Mutations caught:** the head left exact in a prompt's deciding row while a decode step reads it integer, an activation block of the head quantised across two rows.
#[test]
fn an_integer_decode_tokens_logits_do_not_depend_on_the_cut_the_threads_or_the_isa() {
    tokens_do_not_depend_on_the_cut(Compute::Int, Compute::Int);
}

/// `compute` is every pass's product (as `prefill_rows` and the step words pass the prompt's and the decode's), `decode` the program's `decode_compute` (the head's).
fn tokens_do_not_depend_on_the_cut(compute: Compute, decode: Compute) {
    let (mut program, weights) = tiny_program();
    program.decode_compute = decode;
    let mut rng = Rng(7);
    let tokens: Vec<u32> = (0..300)
        .map(|_| (rng.next() % TINY.vocabulary as u64) as u32)
        .collect();
    let detected = StepOptions {
        compute,
        ..StepOptions::configured()
    };
    let mut seat = program.seat(320).expect("a seat");
    assert_eq!(seat.chunk, 256);
    let singles = run_cut(&program, &weights, &mut seat, &tokens, 1, detected);
    assert_eq!(singles.len(), tokens.len());
    assert!(singles[299].1.iter().any(|value| *value != 0.0));
    for (what, cut, options) in variations(detected) {
        // the same seat, started over at position zero
        let run = run_cut(&program, &weights, &mut seat, &tokens, cut, options);
        assert_same_bits(&what, &singles, &run);
    }
}

/// **The integer prompt product is a different, finite product from the exact one**: the same prompt answers rows that differ in bits (so the tests above hold the integer path, not the
/// exact one twice) and stay close (the quality of the real models is `qwen35_4b_int_prompt_quality`).
///
/// **Mutation caught:** a `compute` that never reaches the planes' products.
#[test]
fn the_integer_prompt_is_not_the_exact_product() {
    let (program, weights) = tiny_program();
    let mut rng = Rng(5);
    let tokens: Vec<u32> = (0..40)
        .map(|_| (rng.next() % TINY.vocabulary as u64) as u32)
        .collect();
    let answer = |compute| {
        let mut seat = program.seat(64).expect("a seat");
        let mut row = vec![0.0_f32; TINY.vocabulary];
        program
            .step_with(
                StepOptions {
                    compute,
                    ..StepOptions::configured()
                },
                &weights,
                &mut seat,
                &tokens,
                0,
                Some(&mut row),
                &mut |_, _, _| {},
            )
            .expect("a prompt");
        row
    };
    let exact = answer(Compute::Exact);
    let int = answer(Compute::Int);
    assert!(int.iter().all(|value| value.is_finite()));
    assert!(
        exact
            .iter()
            .zip(&int)
            .any(|(a, b)| a.to_bits() != b.to_bits())
    );
}

/// **A logits row of another width than the vocabulary's is refused by name before the step moves anything**, on the integer decode
/// whose head copies band by band into the rows: two seats primed with prompts, then a decode step with a row one short and one long,
/// alone and as the second of two seats in one call. Each refusal names the width; the seats stand where they stood, the other run's
/// row is not written, and the next step's rows are the bits of twin seats that never saw a refusal (no position, state or window
/// moved).
///
/// **Mutation caught:** the width check dropped from `admit_run` (the band copy panics on the serving path, or a long row is written
/// and the step goes on).
#[test]
fn a_logits_row_of_another_width_is_refused_before_the_step_moves() {
    use crate::hybrid_step::SeatRun;
    let (mut program, weights) = tiny_program();
    program.decode_compute = Compute::Int;
    let options = StepOptions {
        compute: Compute::Int,
        ..StepOptions::configured()
    };
    let vocabulary = TINY.vocabulary;
    let prompts: [Vec<u32>; 2] = [
        (0..9).map(|i| (i * 5 % vocabulary) as u32).collect(),
        (0..13).map(|i| (i * 7 % vocabulary) as u32).collect(),
    ];
    let prime = |seat: &mut crate::hybrid_engine::HybridSeat, prompt: &[u32]| {
        let mut row = vec![0.0_f32; vocabulary];
        program
            .step_with(
                options,
                &weights,
                seat,
                prompt,
                0,
                Some(&mut row),
                &mut |_, _, _| {},
            )
            .expect("a prompt");
    };
    let [mut first, mut second, mut first_twin, mut second_twin] =
        std::array::from_fn(|_| program.seat(64).expect("a seat"));
    for (seat, prompt) in [
        (&mut first, &prompts[0]),
        (&mut second, &prompts[1]),
        (&mut first_twin, &prompts[0]),
        (&mut second_twin, &prompts[1]),
    ] {
        prime(seat, prompt);
    }
    let held = (first.held, second.held);
    let token = [3_u32];
    for wrong in [vocabulary - 1, vocabulary + 1] {
        let mut row = vec![0.0_f32; wrong];
        let refused = program
            .step_with(
                options,
                &weights,
                &mut first,
                &token,
                held.0,
                Some(&mut row),
                &mut |_, _, _| {},
            )
            .expect_err("a row of another width");
        assert!(
            refused.to_string().contains("one vocabulary wide"),
            "{refused}"
        );
        let mut good = vec![f32::from_bits(0x7fc0_dead); vocabulary];
        let mut runs = [
            SeatRun {
                seat: &mut first,
                tokens: &token,
                first: held.0,
                logits: Some(&mut good),
                images: None,
            },
            SeatRun {
                seat: &mut second,
                tokens: &token,
                first: held.1,
                logits: Some(&mut row),
                images: None,
            },
        ];
        let refused = program
            .step_runs(options, &weights, &mut runs)
            .expect_err("a row of another width beside a good one");
        assert!(
            refused.to_string().contains("one vocabulary wide"),
            "{refused}"
        );
        assert!(
            good.iter().all(|value| value.to_bits() == 0x7fc0_dead),
            "the other run's row was written"
        );
        assert_eq!((first.held, second.held), held, "a seat moved");
    }
    // the seats step on with the twins' bits: nothing of them moved
    for (seat, twin, at) in [
        (&mut first, &mut first_twin, held.0),
        (&mut second, &mut second_twin, held.1),
    ] {
        let (mut row, mut twin_row) = (vec![0.0_f32; vocabulary], vec![0.0_f32; vocabulary]);
        for (seat, row) in [(&mut *seat, &mut row), (&mut *twin, &mut twin_row)] {
            program
                .step_with(
                    options,
                    &weights,
                    seat,
                    &token,
                    at,
                    Some(row),
                    &mut |_, _, _| {},
                )
                .expect("the seat steps on");
        }
        assert!(
            row.iter()
                .zip(&twin_row)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "after the refusals: not the twin's bits"
        );
    }
}

/// **The integer head is a different, finite product from the exact one** and is read on a prompt's deciding row too: the same exact pass answers other bits once the
/// program's `decode_compute` is the integer one (so the tests above hold the integer head, not the exact one twice), and they stay close.
///
/// **Mutation caught:** a head that reads the pass's product instead of the program's `decode_compute`, or never the integer one.
#[test]
fn the_integer_head_is_not_the_exact_product() {
    let (mut program, weights) = tiny_program();
    let mut rng = Rng(5);
    let tokens: Vec<u32> = (0..40)
        .map(|_| (rng.next() % TINY.vocabulary as u64) as u32)
        .collect();
    let mut answer = |decode| {
        program.decode_compute = decode;
        let mut seat = program.seat(64).expect("a seat");
        let mut row = vec![0.0_f32; TINY.vocabulary];
        program
            .step_with(
                StepOptions::configured(),
                &weights,
                &mut seat,
                &tokens,
                0,
                Some(&mut row),
                &mut |_, _, _| {},
            )
            .expect("a prompt");
        row
    };
    let exact = answer(Compute::Exact);
    let int = answer(Compute::Int);
    assert!(int.iter().all(|value| value.is_finite()));
    assert!(
        exact
            .iter()
            .zip(&int)
            .any(|(a, b)| a.to_bits() != b.to_bits())
    );
    let largest = exact.iter().fold(0.0_f32, |m, v| m.max(v.abs()));
    assert!(
        exact
            .iter()
            .zip(&int)
            .all(|(a, b)| (a - b).abs() <= 0.05 * largest.max(1.0)),
        "the integer head strays from the exact one"
    );
}

/// **The runs every invariance test compares with one token a call**: the whole prompt, cuts of 7,
/// 64 and 256, then 1, 2, 8, 16 and every participant, and each ISA level below the detected one
/// the machine has (scalar, AVX2), with the cut each runs at.
fn variations(detected: StepOptions) -> Vec<(String, usize, StepOptions)> {
    let mut runs = vec![
        ("whole".to_owned(), 300, detected),
        ("cut 7".to_owned(), 7, detected),
        ("cut 64".to_owned(), 64, detected),
        ("cut 256".to_owned(), 256, detected),
    ];
    for (participants, cut) in [(1, 300), (2, 64), (8, 7), (16, 300), (PARTICIPANTS, 64)] {
        runs.push((
            format!("{participants} participants"),
            cut,
            StepOptions {
                participants,
                ..detected
            },
        ));
    }
    for level in [SimdLevel::Scalar, SimdLevel::Avx2] {
        if let Some(isa) = Isa::detect().restricted_to(level)
            && isa.level() != detected.isa.level()
        {
            runs.push((format!("{level:?}"), 300, StepOptions { isa, ..detected }));
            runs.push((
                format!("{level:?} cut 7, 1 participant"),
                7,
                StepOptions {
                    isa,
                    participants: 1,
                    ..detected
                },
            ));
        }
    }
    // the integer head cut into bands of a few rows (no bit moves; the exact head ignores it)
    for floats in [1, 7 * 300] {
        runs.push((
            format!("head bands of {floats} floats"),
            7,
            StepOptions {
                head_band_floats: floats,
                ..detected
            },
        ));
    }
    runs
}

/// **The attention's half-precision reads are the shared conversion, bit for bit**: every one of
/// the 65,536 half values, NaNs, infinities, zeros and subnormals of both signs included.
///
/// **Mutation caught:** a subnormal scaled by the wrong power, a sign dropped from a subnormal or a
/// zero, a NaN's payload not carried.
#[test]
fn half_lanes_are_the_shared_conversion() {
    for bits in 0..=u16::MAX {
        assert_eq!(
            crate::hybrid_step::half(bits).to_bits(),
            tenta_quant::fp16_to_f32(bits).to_bits(),
            "{bits:#06x}"
        );
    }
}

/// **A recurrent seat cannot rewind**: a step that starts anywhere but zero or where the seat
/// stands is refused, as is a token outside the vocabulary or a step past the seat's room, each
/// without moving the seat; a step at zero starts over and answers what a fresh seat answers.
///
/// **Mutation caught:** a seat restarted at zero that keeps its recurrent state or its window.
#[test]
fn a_step_starts_at_zero_or_where_the_seat_stands() {
    let (program, weights) = tiny_program();
    let mut row = vec![0.0_f32; TINY.vocabulary];
    let mut seat = program.seat(16).expect("a seat");
    program
        .step(&weights, &mut seat, &[1, 2, 3], 0, Some(&mut row))
        .expect("a prompt");
    let first = row.clone();
    assert_eq!(seat.held, 3);
    for (position, tokens) in [(2, vec![4]), (4, vec![4]), (3, vec![96]), (3, vec![1; 14])] {
        assert!(
            program
                .step(&weights, &mut seat, &tokens, position, Some(&mut row))
                .is_err(),
            "{tokens:?} at {position}"
        );
        assert_eq!(seat.held, 3);
    }
    let mut short = vec![0.0_f32; 3];
    assert!(
        program
            .step(&weights, &mut seat, &[4], 3, Some(&mut short))
            .is_err()
    );
    program
        .step(&weights, &mut seat, &[4, 5], 3, Some(&mut row))
        .expect("continued");
    assert_eq!(seat.held, 5);
    // started over at zero: the first answer again, bit for bit
    program
        .step(&weights, &mut seat, &[1, 2, 3], 0, Some(&mut row))
        .expect("started over");
    assert_eq!(row, first);
    assert_eq!(seat.held, 3);
}

/// **Seats stepped side by side answer each seat's solo bits** (TF-P02-104 slice 3): three prompts
/// of 300, 37 and 5 tokens in one call (packed into two passes, the long prompt cut where the first
/// is full), then interleaved prompt chunks of different seats in one call, then batched decodes of
/// all three seats, each row held to the same seat stepped alone (its prompt whole, then one token a
/// step), at the detected level and on one participant at the scalar level.
///
/// **Mutations caught:** a mixer that reads another seat's cache, window or state, a cache written
/// at a position counted from the pass instead of the seat, a deciding row taken from the wrong
/// token of the pass, a convolution window carried from the previous piece of the pass.
#[test]
fn seats_stepped_side_by_side_answer_their_solo_bits() {
    side_by_side_answer_their_solo_bits(Compute::Exact, Compute::Exact);
}

/// **The same with the integer prompt product**: a prompt chunk is computed in `Q8` activations, whatever seats ride beside it in the call, and a decode step is the exact product; each seat's
/// rows are held to the same seat stepped alone in the same two products.
///
/// **Mutations caught:** an activation block that spans two seats' rows, a decode row computed in the prompt's product because a prompt shared its call, a deciding row taken from the wrong
/// token of an integer pass.
#[test]
fn seats_stepped_side_by_side_answer_their_solo_bits_in_the_integer_prompt() {
    side_by_side_answer_their_solo_bits(Compute::Int, Compute::Exact);
}

/// **The same with the integer decode**: prompt chunks and decode steps both in `Q8` activations, every head integer; each seat's rows are its own solo rows (its prompt
/// whole, then a token a step) whatever seats ride beside it.
///
/// **Mutations caught:** an activation block of the head that spans two seats' deciding rows, a decode step computed in the exact product beside an integer one.
#[test]
fn seats_stepped_side_by_side_answer_their_solo_bits_in_the_integer_decode() {
    side_by_side_answer_their_solo_bits(Compute::Int, Compute::Int);
}

/// A prompt chunk reads `prompt_compute`, a decode step `decode_compute`, every head the program's `decode_compute`: no CPU word carries a prompt chunk and a decode
/// token together, so a pass here is one or the other.
fn side_by_side_answer_their_solo_bits(prompt_compute: Compute, decode_compute: Compute) {
    use crate::hybrid_step::SeatRun;
    let (mut program, weights) = tiny_program();
    program.decode_compute = decode_compute;
    let program = program;
    let mut rng = Rng(11);
    let mut prompt = |length: usize| -> Vec<u32> {
        (0..length)
            .map(|_| (rng.next() % TINY.vocabulary as u64) as u32)
            .collect()
    };
    let prompts = [prompt(300), prompt(37), prompt(5)];
    let continuations = [prompt(4), prompt(4), prompt(4)];
    let vocabulary = TINY.vocabulary;
    // each seat alone: its prompt in one step, then its continuation a token a step
    let solo: Vec<Vec<Vec<f32>>> = prompts
        .iter()
        .zip(&continuations)
        .map(|(prompt, continuation)| {
            let mut seat = program.seat(320).expect("a seat");
            let mut rows = Vec::new();
            let mut row = vec![0.0_f32; vocabulary];
            program
                .step_with(
                    StepOptions {
                        compute: prompt_compute,
                        ..StepOptions::configured()
                    },
                    &weights,
                    &mut seat,
                    prompt,
                    0,
                    Some(&mut row),
                    &mut |_, _, _| {},
                )
                .expect("a prompt");
            rows.push(row.clone());
            for (index, token) in continuation.iter().enumerate() {
                program
                    .step_with(
                        StepOptions {
                            compute: decode_compute,
                            ..StepOptions::configured()
                        },
                        &weights,
                        &mut seat,
                        &[*token],
                        prompt.len() + index,
                        Some(&mut row),
                        &mut |_, _, _| {},
                    )
                    .expect("a token");
                rows.push(row.clone());
            }
            rows
        })
        .collect();
    let detected = StepOptions {
        compute: prompt_compute,
        ..StepOptions::configured()
    };
    let mut options = vec![detected];
    if let Some(isa) = Isa::detect().restricted_to(SimdLevel::Scalar) {
        options.push(StepOptions {
            isa,
            participants: 1,
            ..detected
        });
    }
    for options in options {
        for interleaved in [false, true] {
            let mut seats: Vec<HybridSeat> =
                (0..3).map(|_| program.seat(320).expect("a seat")).collect();
            let mut answers: Vec<Vec<Vec<f32>>> = vec![Vec::new(); 3];
            let mut rows: Vec<Vec<f32>> = vec![vec![0.0_f32; vocabulary]; 3];
            if interleaved {
                // the long prompt's first 120 tokens beside the whole short ones, then its rest
                let [a, b, c] = &mut seats[..] else {
                    unreachable!()
                };
                let [ra, rb, rc] = &mut rows[..] else {
                    unreachable!()
                };
                let mut first = [
                    SeatRun {
                        seat: a,
                        tokens: &prompts[0][..120],
                        first: 0,
                        logits: None,
                        images: None,
                    },
                    SeatRun {
                        seat: b,
                        tokens: &prompts[1],
                        first: 0,
                        logits: Some(rb),
                        images: None,
                    },
                    SeatRun {
                        seat: c,
                        tokens: &prompts[2],
                        first: 0,
                        logits: Some(rc),
                        images: None,
                    },
                ];
                program
                    .step_runs(options, &weights, &mut first)
                    .expect("the first chunks");
                let mut rest = [SeatRun {
                    seat: a,
                    tokens: &prompts[0][120..],
                    first: 120,
                    logits: Some(ra),
                    images: None,
                }];
                program
                    .step_runs(options, &weights, &mut rest)
                    .expect("the rest");
            } else {
                let mut runs: Vec<SeatRun<'_>> = seats
                    .iter_mut()
                    .zip(rows.iter_mut())
                    .zip(&prompts)
                    .map(|((seat, row), prompt)| SeatRun {
                        seat,
                        tokens: prompt,
                        first: 0,
                        logits: Some(row),
                        images: None,
                    })
                    .collect();
                program
                    .step_runs(options, &weights, &mut runs)
                    .expect("three prompts");
            }
            for (answer, row) in answers.iter_mut().zip(&rows) {
                answer.push(row.clone());
            }
            for step in 0..4 {
                let mut runs: Vec<SeatRun<'_>> = seats
                    .iter_mut()
                    .zip(rows.iter_mut())
                    .zip(prompts.iter().zip(&continuations))
                    .map(|((seat, row), (prompt, continuation))| SeatRun {
                        seat,
                        tokens: std::slice::from_ref(&continuation[step]),
                        first: prompt.len() + step,
                        logits: Some(row),
                        images: None,
                    })
                    .collect();
                program
                    .step_runs(
                        StepOptions {
                            compute: decode_compute,
                            ..options
                        },
                        &weights,
                        &mut runs,
                    )
                    .expect("a batched decode");
                for (answer, row) in answers.iter_mut().zip(&rows) {
                    answer.push(row.clone());
                }
            }
            for (seat, (answer, alone)) in answers.iter().zip(&solo).enumerate() {
                for (step, (row, single)) in answer.iter().zip(alone).enumerate() {
                    assert!(
                        row.iter()
                            .zip(single)
                            .all(|(a, b)| a.to_bits() == b.to_bits()),
                        "seat {seat}, row {step}, interleaved {interleaved}, {options:?}: not the \
                         solo bits"
                    );
                }
            }
            assert_eq!(
                seats.iter().map(|seat| seat.held).collect::<Vec<_>>(),
                [304, 41, 9]
            );
        }
    }
    // a refused run moves no seat: one good run beside one past its window
    let mut a = program.seat(320).expect("a seat");
    let mut b = program.seat(320).expect("a seat");
    let mut runs = [
        SeatRun {
            seat: &mut a,
            tokens: &prompts[1],
            first: 0,
            logits: None,
            images: None,
        },
        SeatRun {
            seat: &mut b,
            tokens: &prompts[1],
            first: 5,
            logits: None,
            images: None,
        },
    ];
    assert!(program.step_runs(detected, &weights, &mut runs).is_err());
    assert_eq!((a.held, b.held), (0, 0));
}

/// **The rotary turns element `i` with element `i + rotary/2`** and leaves the rest of the head as
/// it is.
///
/// **Mutation caught:** the dense engine's adjacent pairs.
#[test]
fn the_rotary_pairs_each_element_with_its_half() {
    let mut head: Vec<f32> = (0..8).map(|i| i as f32 + 1.0).collect();
    let (cos, sin) = (0.6_f32, 0.8_f32);
    rotate_halves(&mut head[..], &[cos, cos, sin, sin]);
    assert_eq!(head[0], 1.0 * cos - 3.0 * sin);
    assert_eq!(head[2], 1.0 * sin + 3.0 * cos);
    assert_eq!(head[1], 2.0 * cos - 4.0 * sin);
    assert_eq!(head[3], 2.0 * sin + 4.0 * cos);
    assert_eq!(&head[4..], &[5.0, 6.0, 7.0, 8.0]);
}

/// The real-file tests: loading through the words, the reference, the prompt set.
pub(crate) mod real {
    use super::*;
    use crate::hybrid_load_tests::{model_path, no_source_authority, snapshot_repr};
    use crate::matrix::CpuWorld;
    use crate::{executor, host, hosting};
    use std::time::Instant;
    use tenta_device::plugin::hosting::{
        BackendAdapter, SourceParentInstallReply, TrustedModelTransport,
    };
    use tenta_device::plugin::repr::{
        ContentHashRepr, ModelLoadContextRepr, SourceOperationContext, SourceParentEndpoint,
        WorkspacePolicyRepr,
    };
    use tenta_device::plugin::status::Status;
    use tenta_reference::gguf::ReferenceGguf;
    use tenta_reference::qwen35::{Qwen35Model, Qwen35Numeric, Qwen35Shape};
    use tenta_serving::model::{AdmittedModel, ModelAdmissionBody};
    use tenta_serving::ports::PromptEncoder;
    use tenta_serving::producer::ManifestProducer;

    pub(crate) const SMALL: (&str, &str) = ("TENTA_QWEN35_08B", "Qwen3.5-0.8B-Q4_K_M.gguf");
    pub(crate) const LARGE: (&str, &str) = ("TENTA_QWEN35_4B", "Qwen3.5-4B-Q4_K_M.gguf");

    /// The engine's program and weights, read the way the plugin reads them, and the admitted
    /// model (for its tokenizer).
    pub(super) struct Loaded {
        pub program: Arc<HybridProgram>,
        pub weights: Arc<Vec<u8>>,
        pub model: std::rc::Rc<AdmittedModel>,
        pub path: std::path::PathBuf,
        _lock: std::sync::MutexGuard<'static, ()>,
    }

    /// **Admits, produces, uploads and seals one file through the words**, then keeps the sealed
    /// program and its weights arena and gives the plugin back.
    pub(super) fn load(
        (variable, file): (&str, &str),
        plan: &[tenta_device::plugin::repr::PrecisionRoleRepr],
    ) -> Loaded {
        let lock = host::plugin_lock();
        host::reset();
        let path = model_path(variable, file);
        let mut original = ModelAdmissionBody::prepare();
        assert!(AdmittedModel::admit(&mut original, &path), "admitted");
        let model = std::rc::Rc::clone(original.model().expect("the admitted model"));
        let snapshot = snapshot_repr(&model.snapshot().expect("a snapshot"));
        let schema = tenta_plan::BindingSchema::seal(
            tenta_plan::BindingSchemaId::new("decode-v1").expect("an id"),
            tenta_plan::BindingSchemaVersion::new(1),
            Vec::new(),
            Vec::new(),
        )
        .expect("a schema");
        let produced = ManifestProducer::produce(&model, &schema).expect("a manifest");
        let manifest = produced.manifest();
        let world = CpuWorld::fixed();
        let mut adapter = hosting::in_process_adapter(1).expect("an adapter");
        let backend_handle = adapter.create(world.create_info(1)).expect("the backend");
        let device = adapter
            .open_device(backend_handle, world.physical_device, world.security)
            .expect("the device");
        let installation = SourceOperationContext {
            struct_size: std::mem::size_of::<SourceOperationContext>() as u64,
            revision: 1,
            reserved: 0,
            endpoint_id: 93,
            parent_incarnation: 1,
            row_id: 0,
            row_incarnation: 0,
            transport_incarnation: adapter.generation(),
            operation_nonce: 0,
        };
        static PARENT: u8 = 1;
        let endpoint = SourceParentEndpoint {
            struct_size: std::mem::size_of::<SourceParentEndpoint>(),
            revision: 1,
            reserved: 0,
            context: std::ptr::from_ref(&PARENT).cast_mut().cast(),
            callback: Some(no_source_authority),
        };
        let mut installed = None;
        adapter
            .install_source_parent(device, &endpoint, &installation, &mut installed)
            .expect("installed");
        assert!(matches!(
            installed,
            Some(SourceParentInstallReply::Returned(Status::OK))
        ));
        let context = ModelLoadContextRepr {
            struct_size: std::mem::size_of::<ModelLoadContextRepr>() as u64,
            security: world.security,
            device_incarnation: device.generation(),
            source_operation: SourceOperationContext {
                row_id: 1,
                row_incarnation: 1,
                operation_nonce: 1,
                ..installation
            },
        };
        let policy = WorkspacePolicyRepr {
            struct_size: std::mem::size_of::<WorkspacePolicyRepr>(),
            pool_kind: WorkspacePolicyRepr::POOL_WHOLE,
            pool_reserved: 0,
            pool_value: 0,
            weights_on_card_kind: WorkspacePolicyRepr::WEIGHTS_FIT,
            weights_on_card_value: 0,
            kv_in_host: 0,
            seats: 1,
            seats_reserved: 0,
            selected_context: 1024,
            prefill_chunk_tokens: 256,
        };
        let address = ContentHashRepr::of(produced.content_address()).expect("an address");
        let mut reply = None;
        let pair = adapter
            .begin_model_load(
                device,
                &context,
                &manifest.encode().expect("encoded"),
                address,
                &snapshot,
                &policy,
                &mut reply,
            )
            .expect("begun");
        if !plan.is_empty() {
            let mut answer =
                vec![tenta_device::plugin::repr::PrecisionRoleRepr::UNWRITTEN; plan.len()];
            adapter
                .set_precision_plan(pair.load, &context, plan, &mut answer)
                .expect("the plan");
        }
        produced
            .upload(&model, |chunk| -> Result<(), Box<dyn std::error::Error>> {
                adapter
                    .write_model_chunk(
                        pair.load,
                        &context,
                        chunk.component,
                        chunk.offset,
                        chunk.bytes,
                        ContentHashRepr::of(&chunk.hash)?,
                    )
                    .map_err(|refusal| format!("{refusal:?}"))?;
                Ok(())
            })
            .expect("every chunk written");
        let model_handle = adapter
            .seal_model(pair.load, pair.workspace, &context)
            .expect("sealed");
        let (program, weights) = {
            let backend = executor::backend();
            let load = backend.residents().models[&model_handle.0.raw];
            let row = &backend.residents().loads[&load];
            (
                Arc::clone(row.hybrid.as_ref().expect("a hybrid program")),
                Arc::clone(&row.weights),
            )
        };
        drop(adapter);
        host::reset();
        Loaded {
            program,
            weights,
            model,
            path,
            _lock: lock,
        }
    }

    /// The f64 reference over the same GGUF.
    pub(super) fn reference(path: &std::path::Path) -> Qwen35Model {
        let registry = tenta_quant::NumericRegistry::with_standard_formats().expect("registry");
        let reference_of = |name: &str| {
            tenta_quant::RegisteredSemanticRef::of(
                registry
                    .resolve(&tenta_quant::standard_alias(&registry, name).expect("alias"))
                    .expect("resolved"),
            )
            .expect("a reference")
        };
        let (q4_k, q5_k, q6_k, q8_0) = (
            reference_of("gguf-q4-k"),
            reference_of("gguf-q5-k"),
            reference_of("gguf-q6-k"),
            reference_of("gguf-q8-0"),
        );
        let numeric = Qwen35Numeric {
            registry: &registry,
            q4_k: &q4_k,
            q5_k: &q5_k,
            q6_k: &q6_k,
            q8_0: &q8_0,
        };
        let file = ReferenceGguf::open(path).expect("the file");
        let shape = Qwen35Shape::read(&file).expect("the shape");
        let mut budget = tenta_quant::BlockDecodeBudget::new(shape.load_budget(file.file_len()));
        Qwen35Model::load(&file, &numeric, &mut budget).expect("the reference loaded")
    }

    /// **The pinned prompt set**: eight texts of different kinds (prose, a question, code, a list,
    /// Polish, a dialogue, numbers, a long instruction), encoded by the model's own tokenizer
    /// without framing.
    pub(crate) const PROMPTS: [&str; 8] = [
        "The history of the printing press begins in the fifteenth century, when Johannes \
         Gutenberg combined movable metal type with an oil-based ink and a wooden screw press. \
         Within fifty years",
        "Question: why does the sky look blue during the day but red and orange at sunset? \
         Answer briefly and precisely:",
        "fn fibonacci(n: u64) -> u64 {\n    let (mut a, mut b) = (0, 1);\n    for _ in 0..n {\n        \
         let next = a + b;\n        a = b;\n        b = next;\n    }\n",
        "A shopping list for a week of simple dinners:\n1. rice\n2. onions\n3. tomatoes\n4.",
        "Kraków jest jednym z najstarszych miast w Polsce. Przez wieki był stolicą kraju, a jego \
         stare miasto zostało wpisane na listę światowego dziedzictwa UNESCO. Najbardziej znanym \
         zabytkiem jest",
        "User: I have three apples and I give one to my sister. Then my friend gives me five more \
         apples. How many apples do I have now?\nAssistant: Let me count step by step.",
        "The first twenty prime numbers are 2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, \
         47, 53, 59, 61, 67, 71. The next prime after 71 is",
        "You are a careful technical writer. Write a short explanation, for a reader who knows \
         basic programming but has never used a database, of what an index is, why it makes \
         some queries faster, what it costs when rows are inserted or updated, and how one \
         decides which columns deserve an index. Use one concrete example with a table of \
         customers and their orders, and keep the explanation under two hundred words. Begin \
         with a one-sentence summary, then give the example, then list the trade-offs as three \
         short bullet points, and end with a single sentence of advice. The explanation:",
    ];

    pub(crate) fn encode(model: &AdmittedModel, text: &str) -> Vec<u32> {
        model
            .encoder_without_framing()
            .expect("an encoder")
            .encode(&tenta_serving::PromptText::markup(text))
            .expect("encoded")
    }

    pub(crate) fn argmax(row: &[f32]) -> usize {
        row.iter()
            .enumerate()
            .fold((0, f32::NEG_INFINITY), |best, (index, value)| {
                if *value > best.1 {
                    (index, *value)
                } else {
                    best
                }
            })
            .0
    }

    /// **(1) Qwen3.5-0.8B layer by layer against the f64 reference**: the hidden rows of a short
    /// prompt after every layer's mixer and after its feed-forward, the relative error
    /// `max |engine − reference| / max |reference|` over the prompt's rows, by layer type. An
    /// operation done wrongly shows as a jump at the first layer of its type; the f32 drift of a
    /// correct engine grows slowly.
    #[test]
    #[ignore = "reads Qwen3.5-0.8B (TENTA_QWEN35_08B) and runs the f64 reference"]
    fn qwen35_0_8b_layers_agree_with_the_reference() {
        let loaded = load(SMALL, &[]);
        let tokens = encode(&loaded.model, PROMPTS[0]);
        let reference = reference(&loaded.path);
        let mut expected: Vec<(usize, bool, Vec<f64>)> = Vec::new();
        let mut session = reference.session();
        let reference_row = session
            .feed_observed(&reference, &tokens, &mut |layer, after_ffn, rows| {
                expected.push((layer, after_ffn, rows.to_vec()));
            })
            .expect("the reference");
        let program = &loaded.program;
        let mut seat = program.seat(256).expect("a seat");
        let mut row = vec![0.0_f32; program.widths.vocabulary];
        let mut actual: Vec<(usize, LayerPoint, Vec<f32>)> = Vec::new();
        program
            .step_with(
                StepOptions::configured(),
                &loaded.weights,
                &mut seat,
                &tokens,
                0,
                Some(&mut row),
                &mut |layer, stage, rows| actual.push((layer, stage, rows.to_vec())),
            )
            .expect("the engine");
        assert_eq!(actual.len(), expected.len());
        let mut worst = 0.0_f64;
        for ((layer, stage, rows), (reference_layer, after_ffn, reference_rows)) in
            actual.iter().zip(&expected)
        {
            assert_eq!(*layer, *reference_layer);
            assert_eq!(*stage == LayerPoint::Layer, *after_ffn);
            let scale = reference_rows
                .iter()
                .fold(0.0_f64, |m, value| m.max(value.abs()));
            let error = rows
                .iter()
                .zip(reference_rows)
                .fold(0.0_f64, |m, (a, b)| m.max((f64::from(*a) - b).abs()));
            let kind = if matches!(program.layers[*layer].mixer, Mixer::Attention { .. }) {
                "attention"
            } else {
                "recurrence"
            };
            let relative = error / scale;
            worst = worst.max(relative);
            println!(
                "layer {layer:2} {kind:10} after {:7}: max |error| {error:.3e}, max |reference| \
                 {scale:.3e}, relative {relative:.3e}",
                if *after_ffn { "ffn" } else { "mixer" }
            );
        }
        let logit_error = row
            .iter()
            .zip(&reference_row)
            .fold(0.0_f32, |m, (a, b)| m.max((a - b).abs()));
        println!(
            "{} tokens; worst relative hidden error {worst:.3e}; last row max |logit error| \
             {logit_error:.3e}; engine top {} reference top {}",
            tokens.len(),
            argmax(&row),
            argmax(&reference_row)
        );
        assert!(
            worst < 1e-2,
            "a layer's hidden rows part from the reference"
        );
        assert_eq!(argmax(&row), argmax(&reference_row));
    }

    /// The reference's ranking of a row: its top token and the gap from the top to `other`.
    fn gap(row: &[f32], top: usize, other: usize) -> f32 {
        row[top] - row[other]
    }

    /// **(2) The pinned prompt set's greedy tokens and logits against the f64 reference**: eight
    /// prompts, sixteen greedy tokens each. The reference decides the tokens; the engine is fed the
    /// same tokens (so every row compares like with like) and its own top token at each step is
    /// compared with the reference's. A step where they differ is reported with the reference's
    /// margin between the two tokens and judged against the row's own measured error: a near tie
    /// (margin within twice the step's max logit error) is reported as one, anything wider fails.
    fn prompt_set_agrees((variable, file): (&str, &str)) {
        let loaded = load((variable, file), &[]);
        let started = Instant::now();
        let reference = reference(&loaded.path);
        println!(
            "{file}: reference loaded in {:.1}s",
            started.elapsed().as_secs_f64()
        );
        let program = &loaded.program;
        let vocabulary = program.widths.vocabulary;
        let (mut steps, mut agreeing, mut near_ties) = (0, 0, 0);
        let (mut worst_abs, mut worst_relative) = (0.0_f32, 0.0_f32);
        for (index, text) in PROMPTS.iter().enumerate() {
            let tokens = encode(&loaded.model, text);
            assert!(
                (20..=200).contains(&tokens.len()),
                "prompt {index} is {} tokens",
                tokens.len()
            );
            let mut session = reference.session();
            let mut seat = program.seat(256).expect("a seat");
            let mut expected = session.feed(&reference, &tokens).expect("reference prompt");
            let mut row = vec![0.0_f32; vocabulary];
            program
                .step(&loaded.weights, &mut seat, &tokens, 0, Some(&mut row))
                .expect("engine prompt");
            let mut greedy = Vec::new();
            let mut divergences = Vec::new();
            for step in 0..16 {
                let (top, ours) = (argmax(&expected), argmax(&row));
                let error = row
                    .iter()
                    .zip(&expected)
                    .fold(0.0_f32, |m, (a, b)| m.max((a - b).abs()));
                let scale = expected.iter().fold(0.0_f32, |m, value| m.max(value.abs()));
                worst_abs = worst_abs.max(error);
                worst_relative = worst_relative.max(error / scale);
                steps += 1;
                if top == ours {
                    agreeing += 1;
                } else {
                    let margin = gap(&expected, top, ours);
                    assert!(
                        margin <= 2.0 * error,
                        "{file} prompt {index} step {step}: the engine's {ours} against the \
                         reference's {top} by a margin {margin} wider than twice the row's error \
                         {error}"
                    );
                    near_ties += 1;
                    divergences.push((step, top, ours, margin, error));
                }
                greedy.push(top as u32);
                expected = session
                    .feed(&reference, &[top as u32])
                    .expect("reference step");
                let at = seat.held;
                program
                    .step(
                        &loaded.weights,
                        &mut seat,
                        &[top as u32],
                        at,
                        Some(&mut row),
                    )
                    .expect("engine step");
            }
            println!(
                "{file} prompt {index} ({} tokens): reference greedy {greedy:?}; near ties \
                 (step, reference, engine, margin, row error) {divergences:?}",
                tokens.len()
            );
        }
        println!(
            "{file}: {agreeing}/{steps} steps the same top token, {near_ties} near ties; worst max \
             |logit error| {worst_abs:.3e}, worst relative to the row's max |logit| \
             {worst_relative:.3e}"
        );
        assert!(worst_relative < 2e-2, "the logits part from the reference");
    }

    #[test]
    #[ignore = "reads Qwen3.5-0.8B (TENTA_QWEN35_08B) and runs the f64 reference"]
    fn qwen35_0_8b_prompt_set_agrees_with_the_reference() {
        prompt_set_agrees(SMALL);
    }

    #[test]
    #[ignore = "reads Qwen3.5-4B (TENTA_QWEN35_4B) and runs the f64 reference (16 GB of f32)"]
    fn qwen35_4b_prompt_set_agrees_with_the_reference() {
        prompt_set_agrees(LARGE);
    }

    /// **(3) The real 0.8B's logits are the same bits however a prompt is cut, on 1, 2, 8 and 16
    /// participants and at the scalar and AVX2 levels**: a prompt of more than one seat chunk, one
    /// token a call against one call, calls of 7, 64 and 256, and the participant and ISA
    /// variations, every logits row compared where both runs have one.
    #[test]
    #[ignore = "reads Qwen3.5-0.8B (TENTA_QWEN35_08B)"]
    fn qwen35_0_8b_logits_do_not_depend_on_the_cut_the_threads_or_the_isa() {
        let loaded = load(SMALL, &[]);
        let program = &loaded.program;
        let mut tokens = Vec::new();
        for text in PROMPTS.iter().cycle() {
            tokens.extend(encode(&loaded.model, text));
            if tokens.len() >= 300 {
                break;
            }
        }
        tokens.truncate(300);
        assert_eq!(tokens.len(), 300);
        let detected = StepOptions::configured();
        let mut seat = program.seat(320).expect("a seat");
        let started = Instant::now();
        let singles = run_cut(program, &loaded.weights, &mut seat, &tokens, 1, detected);
        println!("one token a call: {:.1}s", started.elapsed().as_secs_f64());
        for (what, cut, options) in super::variations(detected) {
            let started = Instant::now();
            let run = run_cut(program, &loaded.weights, &mut seat, &tokens, cut, options);
            assert_same_bits(&what, &singles, &run);
            println!(
                "{what}: {} rows bit-identical ({:.1}s)",
                run.len(),
                started.elapsed().as_secs_f64()
            );
        }
    }

    /// **(5) The logits' bits across builds** (run by hand): a 300-token prompt of the pinned set and
    /// eight greedy tokens on the real 0.8B, every logits row's bits hashed (FNV-1a) and printed,
    /// so two builds of the engine — before and after a speed change — can be held to the same
    /// bits. `TENTA_QWEN35_BITS` names an expected digest to assert.
    #[test]
    #[ignore = "reads Qwen3.5-0.8B (TENTA_QWEN35_08B)"]
    fn qwen35_0_8b_logits_digest() {
        let loaded = load(SMALL, &[]);
        let program = &loaded.program;
        let mut tokens = Vec::new();
        for text in PROMPTS.iter().cycle() {
            tokens.extend(encode(&loaded.model, text));
            if tokens.len() >= 300 {
                break;
            }
        }
        tokens.truncate(300);
        let mut seat = program.seat(320).expect("a seat");
        let mut row = vec![0.0_f32; program.widths.vocabulary];
        let mut digest = 0xcbf2_9ce4_8422_2325_u64;
        let mut fold = |row: &[f32]| {
            for value in row {
                for byte in value.to_bits().to_le_bytes() {
                    digest = (digest ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3);
                }
            }
        };
        program
            .step(&loaded.weights, &mut seat, &tokens, 0, Some(&mut row))
            .expect("prefill");
        fold(&row);
        for _ in 0..8 {
            let next = argmax(&row) as u32;
            let at = seat.held;
            program
                .step(&loaded.weights, &mut seat, &[next], at, Some(&mut row))
                .expect("decode");
            fold(&row);
        }
        println!("DIGEST {digest:016x}");
        if let Ok(expected) = std::env::var("TENTA_QWEN35_BITS") {
            assert_eq!(format!("{digest:016x}"), expected.trim());
        }
    }

    /// The plan that turns a hybrid's decode tokens and its head to the integer product (`decode-activation`, `Q8` blocks), as the host's default plan names it.
    fn integer_decode_plan() -> [tenta_device::plugin::repr::PrecisionRoleRepr; 1] {
        use tenta_device::plugin::repr::{PrecisionRoleRepr as Role, precision_role as role};
        [Role::request(
            role::DECODE_ACTIVATION,
            Role::REQUIRED,
            tenta_core_types::encoding_code::PLAN_Q8_BLOCKS,
            [0; 4],
        )]
    }

    /// **(3b) The same with the integer decode, loaded through the plan word** (owner decision of 2026-11-25): the real 0.8B sealed under a plan naming
    /// `decode-activation` `Q8` blocks, every pass in the integer product, so one token a call (a decode step's shape) and every cut, participant count and level
    /// answer the same bits.
    #[test]
    #[ignore = "reads Qwen3.5-0.8B (TENTA_QWEN35_08B)"]
    fn qwen35_0_8b_integer_decode_logits_do_not_depend_on_the_cut_the_threads_or_the_isa() {
        let loaded = load(SMALL, &integer_decode_plan());
        let program = &loaded.program;
        assert_eq!(
            program.decode_compute,
            Compute::Int,
            "the plan reached the seal"
        );
        let mut tokens = Vec::new();
        for text in PROMPTS.iter().cycle() {
            tokens.extend(encode(&loaded.model, text));
            if tokens.len() >= 300 {
                break;
            }
        }
        tokens.truncate(300);
        let detected = StepOptions {
            compute: Compute::Int,
            ..StepOptions::configured()
        };
        let mut seat = program.seat(320).expect("a seat");
        let singles = run_cut(program, &loaded.weights, &mut seat, &tokens, 1, detected);
        for (what, cut, options) in super::variations(detected) {
            let started = Instant::now();
            let run = run_cut(program, &loaded.weights, &mut seat, &tokens, cut, options);
            assert_same_bits(&what, &singles, &run);
            println!(
                "{what}: {} rows bit-identical ({:.1}s)",
                run.len(),
                started.elapsed().as_secs_f64()
            );
        }
    }

    /// **The integer decode's golden digests, per architecture** ([`qwen35_0_8b_integer_decode_logits_digest`]): bits are equal within an architecture, not across;
    /// every level of an architecture answers the scalar definition's bits, so one digest an architecture. An architecture without its entry prints its digest and
    /// asserts nothing until it is measured there. The two entries agree as measured, each on its own host (the 7950X at AVX-512, 2026-11-25); neither is copied
    /// from the other, and the rule stays one digest an architecture.
    const INTEGER_DECODE_DIGESTS: &[(&str, &str)] = &[
        ("aarch64", "3722e6e19a35b99a"),
        ("x86_64", "3722e6e19a35b99a"),
    ];

    /// **(5b) The integer decode's logits across builds**: the served default's products (the plan naming `decode-activation` `Q8` blocks and the prompt the
    /// integer product, its default), a 300-token prompt of the pinned set and eight greedy tokens on the real 0.8B, every row folded (FNV-1a) and held to this
    /// architecture's golden.
    #[test]
    #[ignore = "reads Qwen3.5-0.8B (TENTA_QWEN35_08B)"]
    fn qwen35_0_8b_integer_decode_logits_digest() {
        let loaded = load(SMALL, &integer_decode_plan());
        let program = &loaded.program;
        assert_eq!(
            program.decode_compute,
            Compute::Int,
            "the plan reached the seal"
        );
        let integer = StepOptions {
            compute: Compute::Int,
            ..StepOptions::configured()
        };
        let mut tokens = Vec::new();
        for text in PROMPTS.iter().cycle() {
            tokens.extend(encode(&loaded.model, text));
            if tokens.len() >= 300 {
                break;
            }
        }
        tokens.truncate(300);
        let mut seat = program.seat(320).expect("a seat");
        let mut row = vec![0.0_f32; program.widths.vocabulary];
        let mut digest = 0xcbf2_9ce4_8422_2325_u64;
        let mut fold = |row: &[f32]| {
            for value in row {
                for byte in value.to_bits().to_le_bytes() {
                    digest = (digest ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3);
                }
            }
        };
        let step = |seat: &mut HybridSeat, tokens: &[u32], at: usize, row: &mut [f32]| {
            program
                .step_with(
                    integer,
                    &loaded.weights,
                    seat,
                    tokens,
                    at,
                    Some(row),
                    &mut |_, _, _| {},
                )
                .expect("a step");
        };
        step(&mut seat, &tokens, 0, &mut row);
        fold(&row);
        for _ in 0..8 {
            let next = argmax(&row) as u32;
            let at = seat.held;
            step(&mut seat, &[next], at, &mut row);
            fold(&row);
        }
        let digest = format!("{digest:016x}");
        println!("INTEGER DIGEST {digest}");
        if let Some((_, expected)) = INTEGER_DECODE_DIGESTS
            .iter()
            .find(|(arch, _)| *arch == std::env::consts::ARCH)
        {
            assert_eq!(&digest, expected);
        }
    }

    /// **(4) Diagnostic speed**: prefill of a 512-token prompt (two chunks) and 32 decoded tokens,
    /// release build, the configured ISA (`--cpu-simd-level`), every participant the pool
    /// grants (`TENTA_HYBRID_PARTICIPANTS` asks for fewer), with the time of each phase. Diagnostic:
    /// not a gate result.
    fn speed((variable, file): (&str, &str)) {
        let loaded = load((variable, file), &[]);
        let program = &loaded.program;
        let mut tokens = Vec::new();
        for text in PROMPTS.iter().cycle() {
            tokens.extend(encode(&loaded.model, text));
            if tokens.len() >= 512 {
                break;
            }
        }
        tokens.truncate(512);
        let mut seat = program.seat(640).expect("a seat");
        let mut row = vec![0.0_f32; program.widths.vocabulary];
        let options = StepOptions {
            participants: std::env::var("TENTA_HYBRID_PARTICIPANTS")
                .ok()
                .and_then(|value| value.parse().ok())
                .unwrap_or(PARTICIPANTS),
            ..StepOptions::configured()
        };
        let granted = tenta_cpu_simd::WorkerPool::global()
            .lease_spanning(options.participants)
            .participants();
        let prompt_options = StepOptions {
            compute: if std::env::var("TENTA_HYBRID_PROMPT").as_deref() == Ok("int") {
                crate::encoder_int::Compute::Int
            } else {
                crate::encoder_int::Compute::Exact
            },
            ..options
        };
        let step = |seat: &mut HybridSeat, tokens: &[u32], at: usize, row: &mut [f32]| {
            let options = if tokens.len() > 1 {
                prompt_options
            } else {
                options
            };
            program
                .step_with(
                    options,
                    &loaded.weights,
                    seat,
                    tokens,
                    at,
                    Some(row),
                    &mut |_, _, _| {},
                )
                .expect("a step");
        };
        // one warm-up pass of the pool and the pages
        step(&mut seat, &tokens[..16], 0, &mut row);
        let _ = crate::hybrid_step::profile::take();
        let started = Instant::now();
        step(&mut seat, &tokens, 0, &mut row);
        let prefill = started.elapsed().as_secs_f64();
        print_profile(&format!("{file} prefill 512"), prefill);
        let started = Instant::now();
        for _ in 0..32 {
            let next = argmax(&row) as u32;
            let at = seat.held;
            step(&mut seat, &[next], at, &mut row);
        }
        let decode = started.elapsed().as_secs_f64();
        print_profile(&format!("{file} decode 32"), decode);
        println!(
            "DIAGNOSTIC {file} CPU hybrid f32 ({:?}, {granted} participants): prefill 512 tokens \
             {prefill:.2}s = {:.1} tok/s; decode 32 tokens {decode:.2}s = {:.2} tok/s",
            options.isa.level(),
            512.0 / prefill,
            32.0 / decode
        );
    }

    /// **(7) Decode scaling over seats** (run by hand, release): `n` seats of a 64-token prompt each decode 24 steps, every step one call carrying one token of each seat; the aggregate tokens a
    /// second and the phases of the decode steps. Diagnostic: not a gate.
    fn decode_scaling((variable, file): (&str, &str)) {
        let loaded = load((variable, file), &[]);
        let program = &loaded.program;
        let mut tokens = Vec::new();
        for text in PROMPTS.iter().cycle() {
            tokens.extend(encode(&loaded.model, text));
            if tokens.len() >= 64 {
                break;
            }
        }
        tokens.truncate(64);
        for n in [1_usize, 2, 4, 8, 16] {
            let mut seats: Vec<HybridSeat> =
                (0..n).map(|_| program.seat(128).expect("a seat")).collect();
            let mut rows: Vec<Vec<f32>> = vec![vec![0.0_f32; program.widths.vocabulary]; n];
            for (seat, row) in seats.iter_mut().zip(rows.iter_mut()) {
                program
                    .step(&loaded.weights, seat, &tokens, 0, Some(row))
                    .expect("prefill");
            }
            let mut next: Vec<u32> = rows.iter().map(|row| argmax(row) as u32).collect();
            let _ = crate::hybrid_step::profile::take();
            let started = Instant::now();
            let steps = 24;
            for _ in 0..steps {
                let mut runs: Vec<crate::hybrid_step::SeatRun<'_>> = seats
                    .iter_mut()
                    .zip(rows.iter_mut())
                    .zip(&next)
                    .map(|((seat, row), token)| {
                        let first = seat.held;
                        crate::hybrid_step::SeatRun {
                            seat,
                            tokens: std::slice::from_ref(token),
                            first,
                            logits: Some(row),
                            images: None,
                        }
                    })
                    .collect();
                program
                    .step_runs(StepOptions::configured(), &loaded.weights, &mut runs)
                    .expect("a batched decode");
                next = rows.iter().map(|row| argmax(row) as u32).collect();
            }
            let wall = started.elapsed().as_secs_f64();
            println!(
                "DIAGNOSTIC {file} decode {n} seats: {:.3}s for {steps} steps = {:.2} tok/s aggregate, {:.2} tok/s a seat",
                wall,
                (n * steps) as f64 / wall,
                steps as f64 / wall
            );
            if n == 2 || n == 4 {
                print_profile(&format!("decode {n} seats"), wall);
            }
        }
    }

    #[test]
    #[ignore = "reads Qwen3.5-4B (TENTA_QWEN35_4B); diagnostic timing, release build"]
    fn qwen35_4b_decode_scaling() {
        decode_scaling(LARGE);
    }

    /// **(6) Quality of the integer prompt against the exact one** (run by hand, release): every prompt of the pinned set, and a 300-token one, prefilled both ways; the first token's
    /// agreement, the top-1 gap of the exact row, the largest logit difference and the relative error of the row, then 24 greedy tokens decoded in the exact product from each seat and
    /// the length of the common prefix of the two continuations. Diagnostic: not a gate.
    fn int_prompt_quality((variable, file): (&str, &str)) {
        let loaded = load((variable, file), &[]);
        let program = &loaded.program;
        let mut prompts: Vec<Vec<u32>> = PROMPTS
            .iter()
            .map(|text| encode(&loaded.model, text))
            .collect();
        let mut long = Vec::new();
        for text in PROMPTS.iter().cycle() {
            long.extend(encode(&loaded.model, text));
            if long.len() >= 300 {
                break;
            }
        }
        long.truncate(300);
        prompts.push(long);
        let mut agree = 0;
        let mut common_total = 0;
        for tokens in &prompts {
            let mut rows = Vec::new();
            let mut continuations = Vec::new();
            for compute in [
                crate::encoder_int::Compute::Exact,
                crate::encoder_int::Compute::Int,
            ] {
                let mut seat = program.seat(tokens.len() + 40).expect("a seat");
                let mut row = vec![0.0_f32; program.widths.vocabulary];
                let prompt = StepOptions {
                    compute,
                    ..StepOptions::configured()
                };
                program
                    .step_with(
                        prompt,
                        &loaded.weights,
                        &mut seat,
                        tokens,
                        0,
                        Some(&mut row),
                        &mut |_, _, _| {},
                    )
                    .expect("prefill");
                rows.push(row.clone());
                let mut generated = Vec::new();
                for _ in 0..24 {
                    let next = argmax(&row) as u32;
                    generated.push(next);
                    let at = seat.held;
                    program
                        .step_with(
                            StepOptions::configured(),
                            &loaded.weights,
                            &mut seat,
                            &[next],
                            at,
                            Some(&mut row),
                            &mut |_, _, _| {},
                        )
                        .expect("decode");
                }
                continuations.push(generated);
            }
            let (exact, int) = (&rows[0], &rows[1]);
            let top = argmax(exact);
            let second = exact
                .iter()
                .enumerate()
                .filter(|(i, _)| *i != top)
                .map(|(_, v)| *v)
                .fold(f32::MIN, f32::max);
            let largest = exact
                .iter()
                .zip(int)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            let norm: f64 = exact.iter().map(|v| f64::from(*v).powi(2)).sum();
            let diff: f64 = exact
                .iter()
                .zip(int)
                .map(|(a, b)| f64::from(a - b).powi(2))
                .sum();
            let same = argmax(exact) == argmax(int);
            let common = continuations[0]
                .iter()
                .zip(&continuations[1])
                .take_while(|(a, b)| a == b)
                .count();
            agree += usize::from(same);
            common_total += common;
            println!(
                "QUALITY {} tokens: first token {} (top1 gap {:.2}), max logit diff {:.3}, relative error {:.4}, common continuation {common}/24",
                tokens.len(),
                if same { "agrees" } else { "DIFFERS" },
                exact[top] - second,
                largest,
                (diff / norm).sqrt()
            );
        }
        println!(
            "QUALITY {file}: first token agrees on {agree} of {} prompts, common continuation {common_total} of {} tokens",
            prompts.len(),
            24 * prompts.len()
        );
    }

    /// The natural log of the softmax of `row` at `token`, in `f64`.
    fn log_probability(row: &[f32], token: usize) -> f64 {
        let peak = row.iter().fold(f32::MIN, |m, v| m.max(*v));
        let total: f64 = row
            .iter()
            .map(|v| (f64::from(*v) - f64::from(peak)).exp())
            .sum();
        f64::from(row[token]) - f64::from(peak) - total.ln()
    }

    /// One mode's answers to every prompt: its greedy continuation of `GREEDY` tokens with each chosen token's log-probability, and the log-probability it gives
    /// each token of `forced` (another mode's continuation) fed in that order.
    fn decode_answers(
        loaded: &Loaded,
        prompts: &[Vec<u32>],
        forced: Option<&[Vec<u32>]>,
    ) -> Vec<(Vec<u32>, Vec<f64>, Vec<f64>)> {
        const GREEDY: usize = 64;
        let program = &loaded.program;
        let prompt = StepOptions {
            compute: Compute::Int,
            ..StepOptions::configured()
        };
        let decode = StepOptions {
            compute: program.decode_compute,
            ..StepOptions::configured()
        };
        let run = |tokens: &[u32], next: &mut dyn FnMut(usize, &[f32]) -> Option<u32>| {
            let mut seat = program.seat(tokens.len() + GREEDY + 8).expect("a seat");
            let mut row = vec![0.0_f32; program.widths.vocabulary];
            program
                .step_with(
                    prompt,
                    &loaded.weights,
                    &mut seat,
                    tokens,
                    0,
                    Some(&mut row),
                    &mut |_, _, _| {},
                )
                .expect("prefill");
            for index in 0..GREEDY {
                let Some(token) = next(index, &row) else {
                    break;
                };
                let at = seat.held;
                program
                    .step_with(
                        decode,
                        &loaded.weights,
                        &mut seat,
                        &[token],
                        at,
                        Some(&mut row),
                        &mut |_, _, _| {},
                    )
                    .expect("decode");
            }
        };
        prompts
            .iter()
            .enumerate()
            .map(|(index, tokens)| {
                let (mut chosen, mut chosen_lp) = (Vec::new(), Vec::new());
                run(tokens, &mut |_, row| {
                    let token = argmax(row);
                    chosen.push(token as u32);
                    chosen_lp.push(log_probability(row, token));
                    Some(token as u32)
                });
                let mut forced_lp = Vec::new();
                if let Some(forced) = forced {
                    let path = &forced[index];
                    run(tokens, &mut |step, row| {
                        let token = *path.get(step)?;
                        forced_lp.push(log_probability(row, token as usize));
                        Some(token)
                    });
                }
                (chosen, chosen_lp, forced_lp)
            })
            .collect()
    }

    /// **(7) Quality of the integer decode against the exact one** (run by hand, release; owner decision of 2026-11-25, a check, not a gate): the pinned prompts and
    /// prompts of 300, 2,048 and 8,192 tokens cycled from them, each prefilled in the integer product (the prompt's default) and continued greedily for 64 tokens with
    /// the decode and head exact (the model loaded with no plan: the opt-out) and integer (loaded under `decode-activation` `Q8` blocks: the default); per prompt the
    /// tokens agreeing up to the first divergence, and along the exact continuation (teacher-forced) the drift of each chosen token's log-probability, mean and max.
    fn int_decode_quality((variable, file): (&str, &str)) {
        let (prompts, exact) = {
            let loaded = load((variable, file), &[]);
            assert_eq!(loaded.program.decode_compute, Compute::Exact);
            let mut prompts: Vec<Vec<u32>> = PROMPTS
                .iter()
                .map(|text| encode(&loaded.model, text))
                .collect();
            for length in [300_usize, 2048, 8192] {
                let mut long = Vec::new();
                for text in PROMPTS.iter().cycle() {
                    long.extend(encode(&loaded.model, text));
                    if long.len() >= length {
                        break;
                    }
                }
                long.truncate(length);
                prompts.push(long);
            }
            let exact = decode_answers(&loaded, &prompts, None);
            (prompts, exact)
        };
        let paths: Vec<Vec<u32>> = exact.iter().map(|(chosen, _, _)| chosen.clone()).collect();
        let loaded = load((variable, file), &integer_decode_plan());
        assert_eq!(loaded.program.decode_compute, Compute::Int);
        let int = decode_answers(&loaded, &prompts, Some(&paths));
        let (mut equal, mut agreed, mut drift_sum, mut drift_count, mut drift_max) =
            (0, 0, 0.0_f64, 0, 0.0_f64);
        for ((tokens, (exact_chosen, exact_lp, _)), (int_chosen, _, forced_lp)) in
            prompts.iter().zip(&exact).zip(&int)
        {
            let common = exact_chosen
                .iter()
                .zip(int_chosen)
                .take_while(|(a, b)| a == b)
                .count();
            let drifts: Vec<f64> = exact_lp
                .iter()
                .zip(forced_lp)
                .map(|(a, b)| (a - b).abs())
                .collect();
            let mean = drifts.iter().sum::<f64>() / drifts.len().max(1) as f64;
            let max = drifts.iter().fold(0.0_f64, |m, v| m.max(*v));
            equal += usize::from(common == exact_chosen.len());
            agreed += common;
            drift_sum += drifts.iter().sum::<f64>();
            drift_count += drifts.len();
            drift_max = drift_max.max(max);
            println!(
                "DECODE QUALITY {} tokens: agree to the first divergence {common}/{}, chosen-token logprob drift mean {mean:.4} max {max:.4}",
                tokens.len(),
                exact_chosen.len()
            );
        }
        println!(
            "DECODE QUALITY {file}: texts equal on {equal} of {} prompts, {agreed} of {} tokens agree to the first divergence, logprob drift mean {:.4} max {drift_max:.4}",
            prompts.len(),
            exact
                .iter()
                .map(|(chosen, _, _)| chosen.len())
                .sum::<usize>(),
            drift_sum / drift_count.max(1) as f64
        );
    }

    #[test]
    #[ignore = "reads Qwen3.5-0.8B (TENTA_QWEN35_08B); diagnostic quality, release build"]
    fn qwen35_0_8b_int_decode_quality() {
        int_decode_quality(SMALL);
    }

    #[test]
    #[ignore = "reads Qwen3.5-4B (TENTA_QWEN35_4B); diagnostic quality, release build"]
    fn qwen35_4b_int_decode_quality() {
        int_decode_quality(LARGE);
    }

    #[test]
    #[ignore = "reads Qwen3.5-0.8B (TENTA_QWEN35_08B); diagnostic quality, release build"]
    fn qwen35_0_8b_int_prompt_quality() {
        int_prompt_quality(SMALL);
    }

    #[test]
    #[ignore = "reads Qwen3.5-4B (TENTA_QWEN35_4B); diagnostic quality, release build"]
    fn qwen35_4b_int_prompt_quality() {
        int_prompt_quality(LARGE);
    }

    /// Prints the phases of the steps since the last take: each one's seconds and share of `wall`,
    /// and for a product its weight read rate (GB/s) and multiply-add rate (G/s).
    fn print_profile(what: &str, wall: f64) {
        let totals = crate::hybrid_step::profile::take();
        let measured: f64 = totals.iter().map(|t| t.0).sum();
        println!(
            "PROFILE {what}: wall {wall:.3}s, phases {measured:.3}s ({:.1}% of wall)",
            100.0 * measured / wall
        );
        for (name, (seconds, bytes, products)) in
            crate::hybrid_step::profile::NAMES.iter().zip(totals)
        {
            let rates = if products > 0 {
                format!(
                    " | {:6.1} GB/s of weights, {:7.1} G mul-adds/s",
                    bytes as f64 / seconds / 1e9,
                    products as f64 / seconds / 1e9
                )
            } else {
                String::new()
            };
            println!(
                "PROFILE   {name:38} {seconds:8.4}s {:5.1}%{rates}",
                100.0 * seconds / wall
            );
        }
    }

    #[test]
    #[ignore = "reads Qwen3.5-0.8B (TENTA_QWEN35_08B); diagnostic timing, release build"]
    fn qwen35_0_8b_speed() {
        speed(SMALL);
    }

    #[test]
    #[ignore = "reads Qwen3.5-4B (TENTA_QWEN35_4B); diagnostic timing, release build"]
    fn qwen35_4b_speed() {
        speed(LARGE);
    }
}

/// **A seat's bits do not depend on how many seats the call carries** (ADR-0067): one seat, thirty-two and two hundred seats (the cap of 32 is gone; the
/// count comes from the memory the placement ledger charges) are prefilled and decoded in single calls, and every row equals the same prompt run alone.
#[test]
fn a_seat_answers_its_solo_bits_at_one_thirty_two_and_two_hundred_seats() {
    solo_bits_at_many_seats(Compute::Exact, Compute::Exact);
}

/// **The same with the integer prompt product** (the CPU's default for a hybrid's prompt tokens): the prompts of 1, 32 and 200 seats are computed in `Q8` activations, the batched decodes
/// are exact, and each seat's rows are its own solo rows in the same two products.
///
/// **Mutations caught:** an activation block that spans two seats' rows in a wide integer pass, a decode row computed in the prompt's product.
#[test]
fn a_seat_answers_its_solo_bits_at_many_seats_in_the_integer_prompt() {
    solo_bits_at_many_seats(Compute::Int, Compute::Exact);
}

/// **The same with the integer decode**: the prompts and the batched decodes of 1, 32 and 200 seats all in `Q8` activations, every head integer, each seat's rows its
/// own solo rows.
///
/// **Mutations caught:** an activation block that spans two seats' decode rows or deciding rows in a wide integer pass.
#[test]
fn a_seat_answers_its_solo_bits_at_many_seats_in_the_integer_decode() {
    solo_bits_at_many_seats(Compute::Int, Compute::Int);
}

/// As [`side_by_side_answer_their_solo_bits`]: a prompt reads `prompt_compute`, a decode step `decode_compute`, every head the program's `decode_compute`.
fn solo_bits_at_many_seats(prompt_compute: Compute, decode_compute: Compute) {
    use crate::hybrid_step::SeatRun;
    let (mut program, weights) = tiny_program();
    program.decode_compute = decode_compute;
    let program = program;
    let vocabulary = TINY.vocabulary;
    let mut rng = Rng(23);
    let mut tokens = |length: usize| -> Vec<u32> {
        (0..length)
            .map(|_| (rng.next() % TINY.vocabulary as u64) as u32)
            .collect()
    };
    let count = 200;
    let prompts: Vec<Vec<u32>> = (0..count).map(|i| tokens(1 + (i * 7) % 29)).collect();
    let continuations: Vec<Vec<u32>> = (0..count).map(|_| tokens(3)).collect();
    // each seat alone
    let solo: Vec<Vec<Vec<f32>>> = (0..count)
        .map(|i| {
            let mut seat = program.seat(64).expect("a seat");
            let mut row = vec![0.0_f32; vocabulary];
            let mut rows = Vec::new();
            program
                .step_with(
                    StepOptions {
                        compute: prompt_compute,
                        ..StepOptions::configured()
                    },
                    &weights,
                    &mut seat,
                    &prompts[i],
                    0,
                    Some(&mut row),
                    &mut |_, _, _| {},
                )
                .expect("a prompt");
            rows.push(row.clone());
            for (step, token) in continuations[i].iter().enumerate() {
                program
                    .step_with(
                        StepOptions {
                            compute: decode_compute,
                            ..StepOptions::configured()
                        },
                        &weights,
                        &mut seat,
                        &[*token],
                        prompts[i].len() + step,
                        Some(&mut row),
                        &mut |_, _, _| {},
                    )
                    .expect("a token");
                rows.push(row.clone());
            }
            rows
        })
        .collect();
    let options = StepOptions {
        compute: prompt_compute,
        ..StepOptions::configured()
    };
    for seats_in_call in [1_usize, 32, 200] {
        let mut seats: Vec<HybridSeat> = (0..seats_in_call)
            .map(|_| program.seat(64).expect("a seat"))
            .collect();
        let mut rows: Vec<Vec<f32>> = vec![vec![0.0_f32; vocabulary]; seats_in_call];
        let mut answers: Vec<Vec<Vec<f32>>> = vec![Vec::new(); seats_in_call];
        let mut runs: Vec<SeatRun<'_>> = seats
            .iter_mut()
            .zip(rows.iter_mut())
            .zip(&prompts)
            .map(|((seat, row), prompt)| SeatRun {
                seat,
                tokens: prompt,
                first: 0,
                logits: Some(row),
                images: None,
            })
            .collect();
        program
            .step_runs(options, &weights, &mut runs)
            .expect("the prompts");
        drop(runs);
        for (answer, row) in answers.iter_mut().zip(&rows) {
            answer.push(row.clone());
        }
        #[allow(clippy::needless_range_loop)]
        for step in 0..3 {
            let mut runs: Vec<SeatRun<'_>> = seats
                .iter_mut()
                .zip(rows.iter_mut())
                .enumerate()
                .map(|(i, (seat, row))| SeatRun {
                    seat,
                    tokens: std::slice::from_ref(&continuations[i][step]),
                    first: prompts[i].len() + step,
                    logits: Some(row),
                    images: None,
                })
                .collect();
            program
                .step_runs(
                    StepOptions {
                        compute: decode_compute,
                        ..options
                    },
                    &weights,
                    &mut runs,
                )
                .expect("a batched decode");
            drop(runs);
            for (answer, row) in answers.iter_mut().zip(&rows) {
                answer.push(row.clone());
            }
        }
        for (i, (answer, alone)) in answers.iter().zip(&solo).enumerate() {
            for (step, (row, single)) in answer.iter().zip(alone).enumerate() {
                assert!(
                    row.iter()
                        .zip(single)
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "seat {i} of {seats_in_call}, row {step}: not the solo bits"
                );
            }
        }
    }
}

/// **A seat whose blocks interleave with another seat's in the arenas answers the bits of a seat whose blocks are
/// consecutive** (ADR-0069 B3): two seats of one pool mapped a block at a time in turn (`[0, 2, 4, ..]` and
/// `[1, 3, 5, ..]`, both through both extents) each prefill a prompt of 70 positions (the prompt's attention over four
/// block edges), stepped one after the other, then decode eight tokens together in one call (the decode's blocked
/// scores and values over the same edges, both seats' blocks in one pass), and every row is the bits of the same seat
/// alone on a pool of its own, whose blocks are `0 ..` in order.
///
/// **Mutation caught:** a kernel reading the arena by position instead of through the seat's row, an append written at
/// the position's place in the arena, a block of one seat handed to the other in a pass.
#[test]
fn a_seat_on_interleaved_blocks_answers_the_bits_of_one_on_consecutive_blocks() {
    use crate::hybrid_step::SeatRun;
    let (program, weights) = tiny_program();
    let window = 96;
    let prompts: Vec<Vec<u32>> = (0..2_u64)
        .map(|salt| {
            let mut rng = Rng(41 + salt);
            (0..70)
                .map(|_| (rng.next() % TINY.vocabulary as u64) as u32)
                .collect()
        })
        .collect();
    let decode = |seat: usize, step: usize| ((seat * 13 + step * 29) % TINY.vocabulary) as u32;
    let bits = |row: &[f32]| {
        row.iter()
            .map(|value| value.to_bits())
            .collect::<Vec<u32>>()
    };
    let options = StepOptions::configured();
    // each seat alone on consecutive blocks
    let solo: Vec<Vec<Vec<u32>>> = (0..2)
        .map(|index| {
            let mut seat = program.seat(window).expect("a seat");
            assert_eq!(seat.kv.blocks(), &[0, 1, 2, 3, 4, 5]);
            let mut row = vec![0.0_f32; TINY.vocabulary];
            program
                .step(&weights, &mut seat, &prompts[index], 0, Some(&mut row))
                .expect("a prompt");
            let mut answers = vec![bits(&row)];
            for step in 0..8 {
                let at = seat.held;
                program
                    .step(
                        &weights,
                        &mut seat,
                        &[decode(index, step)],
                        at,
                        Some(&mut row),
                    )
                    .expect("a decode");
                answers.push(bits(&row));
            }
            answers
        })
        .collect();
    // two seats of one pool, their blocks interleaved through both extents
    let pool = program.kv_pool(window, 2).expect("a pool");
    let mut first = pool.record_through(16).expect("a record");
    let mut second = pool.record_through(16).expect("a record");
    for reach in (32..=window).step_by(16) {
        pool.grow(&mut first, reach).expect("grown");
        pool.grow(&mut second, reach).expect("grown");
    }
    // the table's run grain keeps each row in short runs, and the two still interleave: neither is one run, and
    // together they hold every block of the pool
    let one_run = |blocks: &[u32]| blocks.windows(2).all(|pair| pair[1] == pair[0] + 1);
    assert!(!one_run(first.blocks()) && !one_run(second.blocks()));
    let mut every: Vec<u32> = first
        .blocks()
        .iter()
        .chain(second.blocks())
        .copied()
        .collect();
    every.sort_unstable();
    assert_eq!(every, (0..12).collect::<Vec<u32>>());
    let mut seats = [
        program.seat_of(first).expect("a seat"),
        program.seat_of(second).expect("a seat"),
    ];
    let mut together: [Vec<Vec<u32>>; 2] = [Vec::new(), Vec::new()];
    for (index, seat) in seats.iter_mut().enumerate() {
        let mut row = vec![0.0_f32; TINY.vocabulary];
        program
            .step(&weights, seat, &prompts[index], 0, Some(&mut row))
            .expect("a prompt");
        together[index].push(bits(&row));
    }
    for step in 0..8 {
        let (mut first_row, mut second_row) = (
            vec![0.0_f32; TINY.vocabulary],
            vec![0.0_f32; TINY.vocabulary],
        );
        let tokens = [[decode(0, step)], [decode(1, step)]];
        let [first_seat, second_seat] = &mut seats;
        let firsts = [first_seat.held, second_seat.held];
        let mut runs = [
            SeatRun {
                seat: first_seat,
                tokens: &tokens[0],
                first: firsts[0],
                logits: Some(&mut first_row),
                images: None,
            },
            SeatRun {
                seat: second_seat,
                tokens: &tokens[1],
                first: firsts[1],
                logits: Some(&mut second_row),
                images: None,
            },
        ];
        program
            .step_runs(options, &weights, &mut runs)
            .expect("a decode of both");
        together[0].push(bits(&first_row));
        together[1].push(bits(&second_row));
    }
    assert_eq!(seats[0].held, 78, "the context crosses four block edges");
    assert_eq!(
        together[0], solo[0],
        "the seat on even blocks against alone"
    );
    assert_eq!(together[1], solo[1], "the seat on odd blocks against alone");
}

/// **A hybrid row grown block by block before each step answers the bits of the row made whole, alone and beside seven
/// other growing seats, at every SIMD level** (ADR-0069 step 4, condition (2) of the growth ruling of 2026-11-23: growth
/// changes no kernel choice and no bit). Each seat's record starts at its first block and grows (`CpuKvArenas::grow`,
/// the step's own road) to exactly what each step reaches: a prompt of 70 positions in chunks of 9, then eight decode
/// steps. Alone, the grown seat answers every row of the same seat made whole on a pool of its own; eight seats of one
/// pool, grown in turn a step at a time (every row runs of one block, which the test checks), stepped as one call a
/// round, answer every row of the seat alone. A step past what its record maps is refused by name as the pool manager's
/// fault, nothing stepped.
///
/// **Mutation caught:** a stretch that merges blocks of one extent that are not consecutive (the interleaved rows' bits
/// move); no reach gate (the step past the mapped blocks is not refused by name).
#[test]
#[allow(clippy::too_many_lines, clippy::needless_range_loop)]
fn a_hybrid_row_grown_block_by_block_answers_the_bits_of_the_row_made_whole() {
    use crate::hybrid_step::SeatRun;
    const SEATS: usize = 8;
    let (program, weights) = tiny_program();
    let window = 96;
    let prompts: Vec<Vec<u32>> = (0..SEATS as u64)
        .map(|salt| {
            let mut rng = Rng(53 + salt);
            (0..70)
                .map(|_| (rng.next() % TINY.vocabulary as u64) as u32)
                .collect()
        })
        .collect();
    let decode = |seat: usize, step: usize| ((seat * 13 + step * 29) % TINY.vocabulary) as u32;
    let steps = |seat: usize| -> Vec<Vec<u32>> {
        let mut steps: Vec<Vec<u32>> = prompts[seat].chunks(9).map(<[u32]>::to_vec).collect();
        steps.extend((0..8).map(|step| vec![decode(seat, step)]));
        steps
    };
    let bits = |row: &[f32]| {
        row.iter()
            .map(|value| value.to_bits())
            .collect::<Vec<u32>>()
    };
    let step =
        |options: StepOptions, seat: &mut crate::hybrid_engine::HybridSeat, tokens: &[u32]| {
            let mut row = vec![0.0_f32; TINY.vocabulary];
            let first = seat.held;
            program
                .step_runs(
                    options,
                    &weights,
                    &mut [SeatRun {
                        seat,
                        tokens,
                        first,
                        logits: Some(&mut row),
                        images: None,
                    }],
                )
                .map(|()| bits(&row))
        };
    for level in SimdLevel::ALL {
        let Some(isa) = Isa::detect().restricted_to(level) else {
            continue;
        };
        let options = StepOptions {
            isa,
            ..StepOptions::configured()
        };
        let whole: Vec<Vec<Vec<u32>>> = (0..SEATS)
            .map(|index| {
                let mut seat = program.seat(window).expect("a seat");
                steps(index)
                    .iter()
                    .map(|tokens| step(options, &mut seat, tokens).expect("a step"))
                    .collect()
            })
            .collect();
        // grown alone
        let pool = program.kv_pool(window, 1).expect("a pool");
        let mut seat = program
            .seat_of(pool.record_through(16).expect("a record"))
            .expect("a seat");
        let mut alone = Vec::new();
        for tokens in &steps(0) {
            let reach = seat.held + tokens.len();
            pool.grow(&mut seat.kv, reach).expect("grown");
            alone.push(step(options, &mut seat, tokens).expect("a step"));
        }
        assert_eq!(alone, whole[0], "{level:?}: grown alone");
        // past the mapped blocks: the manager's fault, nothing stepped
        let pool = program.kv_pool(window, 1).expect("a pool");
        let mut short = program
            .seat_of(pool.record_through(16).expect("a record"))
            .expect("a seat");
        let refused =
            step(options, &mut short, &prompts[0][..20]).expect_err("past the mapped blocks");
        assert!(
            refused
                .to_string()
                .starts_with("the pool manager's fault: "),
            "{refused}"
        );
        assert_eq!(short.held, 0, "nothing stepped");
        // eight seats of one pool, grown in turn, one call a round
        let pool = program.kv_pool(window, SEATS).expect("a pool");
        let mut seats: Vec<crate::hybrid_engine::HybridSeat> = (0..SEATS)
            .map(|_| {
                program
                    .seat_of(pool.record_through(16).expect("a record"))
                    .expect("a seat")
            })
            .collect();
        let plans: Vec<Vec<Vec<u32>>> = (0..SEATS).map(steps).collect();
        let mut together: Vec<Vec<Vec<u32>>> = vec![Vec::new(); SEATS];
        for round in 0..plans[0].len() {
            for (index, seat) in seats.iter_mut().enumerate() {
                let reach = seat.held + plans[index][round].len();
                pool.grow(&mut seat.kv, reach).expect("grown");
            }
            let mut rows = vec![vec![0.0_f32; TINY.vocabulary]; SEATS];
            let mut runs: Vec<SeatRun<'_>> = seats
                .iter_mut()
                .zip(rows.iter_mut())
                .enumerate()
                .map(|(index, (seat, row))| SeatRun {
                    first: seat.held,
                    seat,
                    tokens: &plans[index][round],
                    logits: Some(row.as_mut_slice()),
                    images: None,
                })
                .collect();
            program
                .step_runs(options, &weights, &mut runs)
                .expect("a round");
            for (index, row) in rows.iter().enumerate() {
                together[index].push(bits(row));
            }
        }
        assert!(
            seats.iter().all(|seat| {
                let blocks = seat.kv.blocks();
                blocks.len() > 4 && blocks.windows(2).all(|pair| pair[1] != pair[0] + 1)
            }),
            "runs of one block"
        );
        for (index, rows) in together.iter().enumerate() {
            assert_eq!(
                rows, &whole[index],
                "{level:?}: seat {index} grown beside seven against made whole alone"
            );
        }
    }
}

/// **A hybrid seat whose oldest blocks were spilled to the key/value disk tier and filled back answers the bits of a
/// seat that never left the card** (ADR-0069 B3 step 2): a seat of a two-seat pool prefills 70 positions, spills its first
/// four blocks of every attention layer to disk slots as one job of the tier's queue, is refused a park in place by name
/// while they are there, has the card blocks they left zeroed, is filled back by one job and decodes eight tokens; every row
/// is the bits of the same seat that stayed on the card, and every attention layer's cells came back from the disk.
///
/// **Mutation caught:** a spill or a fill whose copies do not move the bytes (the zeroed card blocks would be read), a
/// record that does not read its row again after a commit, a park that reads in place the card blocks a spill left.
#[test]
fn a_hybrid_seat_spilled_to_the_disk_tier_and_filled_back_answers_its_bits() {
    use crate::kv_arena::Side;
    let (program, weights) = tiny_program();
    let window = 96;
    let mut rng = Rng(43);
    let prompt: Vec<u32> = (0..70)
        .map(|_| (rng.next() % TINY.vocabulary as u64) as u32)
        .collect();
    let decode = |step: usize| ((step * 29) % TINY.vocabulary) as u32;
    let bits = |row: &[f32]| {
        row.iter()
            .map(|value| value.to_bits())
            .collect::<Vec<u32>>()
    };
    let answers =
        |seat: &mut crate::hybrid_engine::HybridSeat,
         between: &mut dyn FnMut(&mut crate::hybrid_engine::HybridSeat)| {
            let mut row = vec![0.0_f32; TINY.vocabulary];
            program
                .step(&weights, seat, &prompt, 0, Some(&mut row))
                .expect("a prompt");
            let mut answers = vec![bits(&row)];
            between(seat);
            for step in 0..8 {
                let at = seat.held;
                program
                    .step(&weights, seat, &[decode(step)], at, Some(&mut row))
                    .expect("a decode");
                answers.push(bits(&row));
            }
            answers
        };
    let mut alone = program.seat(window).expect("a seat");
    let stayed = answers(&mut alone, &mut |_| {});
    let pool = program.kv_pool(window, 2).expect("a pool");
    let backend = crate::executor::CpuBackend::new();
    let slots = 8;
    let bytes = slots * pool.block_bytes() * 2 * pool.layers() as u64;
    let mut tier =
        crate::kv_tier::CpuKvTier::create(&pool, &std::env::temp_dir(), bytes).expect("the tier");
    let mut seat = program.seat_in(&pool).expect("a seat");
    // the second seat holds the other extent whole, so the card's only free blocks are the spill's
    let _other = program.seat_in(&pool).expect("a seat");
    let region = seat.kv.region();
    let layers = pool.layers();
    assert!(layers > 0, "the tiny hybrid has attention layers");
    let row_elements = pool.row();
    let moved = answers(&mut seat, &mut |seat| {
        let held: Vec<_> = (0..layers)
            .flat_map(|layer| [(layer, Side::Keys), (layer, Side::Values)])
            .map(|(layer, side)| {
                let cells = seat.kv.copy_out(layer, side, 70).expect("a copy");
                assert!(cells[..64 * row_elements].iter().any(|cell| *cell != 0));
                (layer, side, cells)
            })
            .collect();
        assert_eq!(tier.spill(&backend, region, 4, 4).expect("spilled"), 4);
        assert_eq!(tier.figures(), (slots, slots - 4, 0));
        // a park reads the seat in place, so it is refused by name while blocks are on the tier
        seat.kv.refresh().expect("the row read again");
        assert!(seat.kv.on_tier());
        let refused = seat
            .kv
            .copy_out(0, Side::Keys, 70)
            .expect_err("a park of a seat on the tier");
        assert!(
            refused.to_string().contains("on the key/value disk tier"),
            "{refused}"
        );
        pool.zero_free_blocks();
        assert_eq!(tier.fill_back(&backend, region).expect("filled"), 4);
        assert_eq!(tier.figures(), (slots, slots, 0));
        seat.kv.refresh().expect("the row read again");
        for (layer, side, before) in &held {
            assert_eq!(
                &seat.kv.copy_out(*layer, *side, 70).expect("a copy"),
                before
            );
        }
    });
    assert_eq!(moved, stayed, "spilled and filled back against stayed");
}

/// **A hybrid seat streamed from the key/value disk tier answers the bits of the same seat on the card, whole and in
/// parts, at every ISA level** (ADR-0069 B3 step 3): a seat of a two-seat pool prefills 70 positions, spills its first
/// four blocks of every attention layer to disk slots, has the card blocks they left zeroed, and then, without a
/// fill-back, steps a nine-token prompt chunk beside the other seat's chunk (one call) and six decode tokens; every row
/// of both seats is the bits of the same seats stepped alone on the card. A window of eight slots holds the seat's span
/// whole; a window of two attends it in parts of two blocks, two rows a group. Every level the machine has, the scalar
/// definition included, at one participant and at every participant (the decode-wide road and the row road).
///
/// **Mutation caught:** a streamed block read from the card blocks the spill left (zeroed), a part's sums started again
/// instead of carried, a level whose part kernel leaves the one loop's order.
#[test]
fn a_hybrid_seat_streamed_from_the_disk_tier_answers_its_card_bits_whole_and_in_parts() {
    use crate::hybrid_step::SeatRun;
    let (program, weights) = tiny_program();
    let window = 96;
    let mut rng = Rng(47);
    let mut tokens = |count: usize| -> Vec<u32> {
        (0..count)
            .map(|_| (rng.next() % TINY.vocabulary as u64) as u32)
            .collect()
    };
    let (prompt, chunk, other, other_chunk) = (tokens(70), tokens(9), tokens(20), tokens(5));
    let decode = |step: usize| ((step * 29) % TINY.vocabulary) as u32;
    let bits = |row: &[f32]| {
        row.iter()
            .map(|value| value.to_bits())
            .collect::<Vec<u32>>()
    };
    for level in SimdLevel::ALL {
        let Some(isa) = Isa::detect().restricted_to(level) else {
            continue;
        };
        for participants in [1, PARTICIPANTS] {
            let options = StepOptions {
                isa,
                participants,
                ..StepOptions::configured()
            };
            let together = |seat: &mut HybridSeat, second: &mut HybridSeat| {
                let (mut first_row, mut second_row) = (
                    vec![0.0_f32; TINY.vocabulary],
                    vec![0.0_f32; TINY.vocabulary],
                );
                let (at, other_at) = (seat.held, second.held);
                let mut runs = [
                    SeatRun {
                        seat,
                        tokens: &chunk,
                        first: at,
                        logits: Some(&mut first_row),
                        images: None,
                    },
                    SeatRun {
                        seat: second,
                        tokens: &other_chunk,
                        first: other_at,
                        logits: Some(&mut second_row),
                        images: None,
                    },
                ];
                program.admit_runs(&mut runs).expect("admitted");
                program
                    .step_runs(options, &weights, &mut runs)
                    .expect("both chunks");
                let mut answers = vec![bits(&first_row), bits(&second_row)];
                let mut row = vec![0.0_f32; TINY.vocabulary];
                for step in 0..6 {
                    let at = seat.held;
                    program
                        .step_with(
                            options,
                            &weights,
                            seat,
                            &[decode(step)],
                            at,
                            Some(&mut row),
                            &mut |_, _, _| {},
                        )
                        .expect("a decode");
                    answers.push(bits(&row));
                }
                answers
            };
            let prefill = |seat: &mut HybridSeat, tokens: &[u32]| {
                program
                    .step_with(options, &weights, seat, tokens, 0, None, &mut |_, _, _| {})
                    .expect("a prompt");
            };
            let (mut alone, mut beside) = (
                program.seat(window).expect("a seat"),
                program.seat(window).expect("a seat"),
            );
            prefill(&mut alone, &prompt);
            prefill(&mut beside, &other);
            let stayed = together(&mut alone, &mut beside);
            // (whole and in parts, each over an unsealed file and over a sealed one: `--nvme-seal on`)
            for (slots, part_rows, sealed) in [
                (8_u32, 4_u32, false),
                (2, 2, false),
                (8, 4, true),
                (2, 2, true),
            ] {
                let pool = program.kv_pool(window, 2).expect("a pool");
                let backend = crate::executor::CpuBackend::new();
                let bytes = 8 * pool.block_bytes() * 2 * pool.layers() as u64;
                let mut tier = crate::kv_tier::CpuKvTier::create_with_window(
                    &pool,
                    &std::env::temp_dir(),
                    bytes,
                    (slots, part_rows),
                    sealed,
                )
                .expect("the tier");
                let mut seat = program.seat_in(&pool).expect("a seat");
                let mut second = program.seat_in(&pool).expect("a seat");
                prefill(&mut seat, &prompt);
                prefill(&mut second, &other);
                assert_eq!(
                    tier.spill(&backend, seat.kv.region(), 4, 4)
                        .expect("spilled"),
                    4
                );
                pool.zero_free_blocks();
                let streamed = together(&mut seat, &mut second);
                assert!(
                    seat.kv.on_tier(),
                    "the seat stepped with its blocks on the tier"
                );
                assert_eq!(
                    streamed, stayed,
                    "{level:?}, {participants} participants, {slots} slots: streamed against stayed"
                );
            }
        }
    }
}

/// **A seat's rows read in parts in memory answer the bits of the row-head road, at every ISA level** (the CPU's long
/// context in memory, 2026-11-24): a seat prefills 600 positions (past one part of
/// [`crate::hybrid_engine::IN_PLACE_PART_POSITIONS`], so a row's context crosses parts), then steps a 40-token chunk
/// (two row groups) beside a short seat's nine tokens in one call, and six decode tokens (a run of one row, below
/// [`crate::hybrid_engine::IN_PLACE_PARTS_MIN_ROWS`]: always a task a row head). With the threshold at zero (every
/// run of eight rows or more in parts, the prompts' chunks included), between the two seats' contexts (the long seat
/// in parts and the short one a task a row head, one pass on both roads) and past every context (no run in parts),
/// every logits row is the same bits. Every level the machine has, the scalar definition included, at one participant
/// and at every participant.
///
/// **Mutation caught:** a part's view cut at another position (`InPlaceParts::with`), a later part's sums started
/// again, a group's task written to another row's cells, a row-head task of a mixed pass reading another row.
#[test]
fn a_seats_rows_read_in_parts_in_memory_answer_the_row_head_roads_bits() {
    use crate::hybrid_step::SeatRun;
    let (program, weights) = tiny_program();
    let window = 720;
    const { assert!(600 > crate::hybrid_engine::IN_PLACE_PART_POSITIONS) };
    let mut rng = Rng(53);
    let mut tokens = |count: usize| -> Vec<u32> {
        (0..count)
            .map(|_| (rng.next() % TINY.vocabulary as u64) as u32)
            .collect()
    };
    let (prompt, chunk, other, other_chunk) = (tokens(600), tokens(40), tokens(20), tokens(9));
    const { assert!(9 >= crate::hybrid_engine::IN_PLACE_PARTS_MIN_ROWS) };
    let decode = |step: usize| ((step * 31) % TINY.vocabulary) as u32;
    let bits = |row: &[f32]| {
        row.iter()
            .map(|value| value.to_bits())
            .collect::<Vec<u32>>()
    };
    let row_bytes = program.widths.kv() * 2;
    // the load's scratch as the seal makes it for this window: no pass of the test grows it
    program.hold_parts(window, true).expect("the scratch");
    let held = program.parts.lock().expect("the scratch").len();
    assert_eq!(
        Some(held),
        crate::hybrid_engine::parts_elements(program.widths.parts(), window)
    );
    assert_eq!(
        crate::hybrid_engine::parts_bytes(program.widths.parts(), window, true),
        Some(held as u64 * 4)
    );
    for level in SimdLevel::ALL {
        let Some(isa) = Isa::detect().restricted_to(level) else {
            continue;
        };
        for participants in [1, PARTICIPANTS] {
            let answers = |parts_from: usize| {
                let options = StepOptions {
                    isa,
                    participants,
                    parts_from,
                    ..StepOptions::configured()
                };
                let (mut seat, mut second) = (
                    program.seat(window).expect("a seat"),
                    program.seat(window).expect("a seat"),
                );
                for (seat, tokens) in [(&mut seat, &prompt), (&mut second, &other)] {
                    program
                        .step_with(options, &weights, seat, tokens, 0, None, &mut |_, _, _| {})
                        .expect("a prompt");
                }
                let (mut first_row, mut second_row) = (
                    vec![0.0_f32; TINY.vocabulary],
                    vec![0.0_f32; TINY.vocabulary],
                );
                let (at, other_at) = (seat.held, second.held);
                let mut runs = [
                    SeatRun {
                        seat: &mut seat,
                        tokens: &chunk,
                        first: at,
                        logits: Some(&mut first_row),
                        images: None,
                    },
                    SeatRun {
                        seat: &mut second,
                        tokens: &other_chunk,
                        first: other_at,
                        logits: Some(&mut second_row),
                        images: None,
                    },
                ];
                program.admit_runs(&mut runs).expect("admitted");
                program
                    .step_runs(options, &weights, &mut runs)
                    .expect("both chunks");
                let mut answers = vec![bits(&first_row), bits(&second_row)];
                let mut row = vec![0.0_f32; TINY.vocabulary];
                for step in 0..6 {
                    let at = seat.held;
                    program
                        .step_with(
                            options,
                            &weights,
                            &mut seat,
                            &[decode(step)],
                            at,
                            Some(&mut row),
                            &mut |_, _, _| {},
                        )
                        .expect("a decode");
                    answers.push(bits(&row));
                }
                answers
            };
            let row_heads = answers(usize::MAX);
            assert!(
                row_heads
                    .iter()
                    .all(|row| row.iter().any(|bits| *bits != 0)),
                "{level:?}: every row answers"
            );
            for (name, parts_from) in [
                ("every run of eight rows or more", 0),
                ("the long seat", 100 * row_bytes),
            ] {
                assert_eq!(
                    answers(parts_from),
                    row_heads,
                    "{level:?}, {participants} participants: {name} in parts against a task a row head"
                );
            }
        }
    }
    assert_eq!(
        program.parts.lock().expect("the scratch").len(),
        held,
        "a pass over the window fits the scratch the seal made"
    );
}

/// **A context in memory is cut into parts at every multiple of the part's positions, over whatever runs hold it**: a
/// view of two runs (positions 0..7 and 7..19) read in parts of five positions hands each part exactly its positions'
/// cells, in order, the last part short, each run of a part starting at its own first position; a context shorter than
/// the view leaves the rest out.
///
/// **Mutation caught:** a part that starts at its run's first position instead of its own, a part that runs past the
/// context, a part count rounded down.
#[test]
fn a_context_in_memory_is_cut_into_parts_at_the_parts_positions() {
    use crate::kv_arena::{KvRun, KvView, Side};
    use crate::kv_stream::{InPlaceParts, PartViews};
    let row = 3;
    let cells = |first: usize, count: usize| -> Vec<u16> {
        (first * row..(first + count) * row)
            .map(|cell| cell as u16)
            .collect()
    };
    let (head, tail) = (cells(0, 7), cells(7, 12));
    let values: Vec<u16> = tail.iter().map(|cell| cell + 1000).collect();
    let key_runs = [
        KvRun {
            first: 0,
            cells: &head,
        },
        KvRun {
            first: 7,
            cells: &tail,
        },
    ];
    let value_runs = [KvRun {
        first: 7,
        cells: &values,
    }];
    for context in [19, 17, 5, 1] {
        let parts = InPlaceParts {
            keys: KvView {
                runs: &key_runs,
                row,
            },
            values: KvView {
                runs: &value_runs,
                row,
            },
            positions: 5,
            context,
        };
        assert_eq!(parts.count(), context.div_ceil(5), "context {context}");
        let mut seen = Vec::new();
        for index in 0..parts.count() {
            parts
                .with(index, Side::Keys, &mut |view| {
                    assert_eq!(view.row, row);
                    for run in view.runs {
                        assert!(
                            run.first >= index * 5 && run.first < (index + 1) * 5,
                            "a run of part {index} starts inside it"
                        );
                        for (at, position) in run.cells.chunks(row).enumerate() {
                            let position_of = run.first + at;
                            assert_eq!(position[0] as usize, position_of * row);
                            seen.push(position_of);
                        }
                    }
                })
                .expect("a part");
        }
        assert_eq!(seen, (0..context).collect::<Vec<_>>(), "context {context}");
        // the value side reads its own runs: positions 7.. of the second part on
        let mut values_seen = Vec::new();
        for index in 0..parts.count() {
            parts
                .with(index, Side::Values, &mut |view| {
                    for run in view.runs {
                        for (at, position) in run.cells.chunks(row).enumerate() {
                            assert_eq!(position[0] as usize, (run.first + at) * row + 1000);
                            values_seen.push(run.first + at);
                        }
                    }
                })
                .expect("a part");
        }
        assert_eq!(values_seen, (7..context.max(7)).collect::<Vec<_>>());
    }
}

/// **The stage times are off unless asked, and a clocked decode pass times every stage of the step**
/// (`--diagnostics stage-times`): a synthetic model of attention and recurrent layers steps a prompt and
/// one decoded token; the decode pass's clock has every stage (the products by kind, the attention, the
/// convolution, the delta rule, the norms, the residuals and the head), its stages sum to no more than the
/// pass's wall (they are disjoint intervals inside it), and its line has the Apple GPU row's shape with
/// every stage's key. No figure is held to a time.
///
/// **Mutations caught:** a stage left unclocked (its key missing), two stages clocked over one interval
/// (the sum past the wall), the instrument on by default.
#[test]
fn the_stage_times_are_off_by_default_and_a_decode_pass_clocks_every_stage() {
    use crate::hybrid_step::{LAST_PASS, profile, stage_line};
    assert!(
        !crate::diagnostics::stage_times_on(),
        "no test asks the stage times: they are off unless the host switches them on"
    );
    let (program, weights) = tiny_program();
    let mut row = vec![0.0_f32; TINY.vocabulary];
    let mut seat = program.seat(16).expect("a seat");
    program
        .step(&weights, &mut seat, &[1, 2, 3], 0, Some(&mut row))
        .expect("a prompt");
    LAST_PASS.with(|last| last.set(None));
    program
        .step(&weights, &mut seat, &[4], 3, Some(&mut row))
        .expect("a decode");
    let (totals, timed, wall) = LAST_PASS
        .with(std::cell::Cell::take)
        .expect("the decode pass was clocked on this thread");
    for (key, ran) in profile::KEYS.iter().zip(timed) {
        assert!(ran, "the decode pass clocks the stage {key}");
    }
    let sum: f64 = totals.iter().map(|(seconds, _, _)| seconds).sum();
    assert!(
        sum <= wall + 1e-6,
        "stages {sum} s inside the pass's {wall} s"
    );
    let line = stage_line(1, &[3], &totals, &timed, wall);
    assert!(
        line.starts_with("stage times, 1 rows from [3], ms: embedding "),
        "{line}"
    );
    assert!(
        line.contains(" | stages ") && line.ends_with(" on the host"),
        "{line}"
    );
    for key in profile::KEYS {
        assert!(line.contains(&format!(" {key} ")), "{key}: {line}");
    }
}

/// **A pass answers the same bits clocked and unclocked**: the same prompt and three decoded tokens on two
/// seats of a synthetic model of attention and recurrent layers, one with the test build's clock on and
/// one with it off (the pass production runs without `--diagnostics stage-times`), give bit-equal logits
/// rows after every step and bit-equal recurrent states and convolution windows; the decodes read the
/// caches the prompt wrote, so the caches agree too.
///
/// **Mutation caught:** a stage whose body depends on the clock (the rotary angles left unwritten where
/// the pass is unclocked).
#[test]
fn a_pass_answers_the_same_bits_clocked_and_unclocked() {
    use crate::hybrid_step::TEST_CLOCK;
    let (program, weights) = tiny_program();
    let run = |clocked: bool| {
        TEST_CLOCK.with(|clock| clock.set(clocked));
        let mut seat = program.seat(16).expect("a seat");
        let mut row = vec![0.0_f32; TINY.vocabulary];
        let mut rows = Vec::new();
        program
            .step(&weights, &mut seat, &[1, 2, 3, 5, 8], 0, Some(&mut row))
            .expect("a prompt");
        rows.push(row.iter().map(|value| value.to_bits()).collect::<Vec<_>>());
        for token in [13_u32, 21, 34] {
            let at = seat.held;
            program
                .step(&weights, &mut seat, &[token], at, Some(&mut row))
                .expect("a decode");
            rows.push(row.iter().map(|value| value.to_bits()).collect());
        }
        TEST_CLOCK.with(|clock| clock.set(true));
        let bits = |planes: &Vec<Vec<f32>>| -> Vec<Vec<u32>> {
            planes
                .iter()
                .map(|plane| plane.iter().map(|value| value.to_bits()).collect())
                .collect()
        };
        (rows, bits(&seat.states), bits(&seat.windows))
    };
    let clocked = run(true);
    let unclocked = run(false);
    assert!(
        clocked.0 == unclocked.0,
        "the logits rows differ between the clocked and the unclocked pass"
    );
    assert!(clocked.1 == unclocked.1, "the recurrent states differ");
    assert!(clocked.2 == unclocked.2, "the convolution windows differ");
}
