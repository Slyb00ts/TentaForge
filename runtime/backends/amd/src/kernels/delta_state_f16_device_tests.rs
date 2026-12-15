// =============================================================================
// File: delta_state_f16_device_tests.rs
// Description: The gated delta rule over a half-precision state on the card, against the f32 state's program on the same inputs.
// Example: cargo test -p tenta-backend-amd --features amd --lib delta_state_f16 -- --ignored --nocapture
// =============================================================================

//! **What the half-precision state promises**: the walk is the f32 program's instruction for
//! instruction, so from a state both can hold exactly, every token's output is the f32 program's
//! bit for bit, and the state it leaves is the f32 state rounded to nearest even, once, at the end
//! of the chunk. Nothing here is a model.

use super::gemm::half_bits;
use super::program::{Dispatch, Program};
use super::qwen::{DispatchRunner, delta_arguments};

const WIDTH: usize = 128;
const VALUE_HEADS: usize = 6;
const KEY_HEADS: usize = 2;

/// A small deterministic generator.
struct Stir(u32);

impl Stir {
    fn unit(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        ((self.0 >> 8) as f32 / 16_777_216.0 - 0.5) * 2.0
    }
}

fn half_value(bits: u16) -> f32 {
    let sign = if bits & 0x8000 != 0 { -1.0 } else { 1.0 };
    let exponent = i32::from((bits >> 10) & 0x1f);
    let mantissa = f32::from(bits & 0x3ff);
    sign * match exponent {
        0 => mantissa * 2f32.powi(-24),
        31 => f32::INFINITY,
        _ => (1.0 + mantissa / 1024.0) * 2f32.powi(exponent - 15),
    }
}

fn bytes_of(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

/// One chunk of `tokens` tokens through `program` over a state of `state` (f32 or half), returning
/// the output rows and the state it left (raw bytes).
fn run(
    runner: &mut DispatchRunner,
    program: Program,
    element: usize,
    state: &[u8],
    tokens: usize,
    seed: u32,
) -> (Vec<f32>, Vec<u8>) {
    let key_span = KEY_HEADS * WIDTH;
    let value_row = VALUE_HEADS * WIDTH;
    let channels = 2 * key_span + value_row;
    let mut stir = Stir(seed);
    let mut source = Vec::with_capacity(tokens * channels);
    for _ in 0..tokens {
        for index in 0..channels {
            // queries and keys small, values of order one
            let scale = if index < 2 * key_span { 0.15 } else { 1.0 };
            source.push(stir.unit() * scale);
        }
    }
    let coefficients = 128;
    let mut decay = vec![0.0_f32; tokens * coefficients];
    let mut strength = vec![0.0_f32; tokens * coefficients];
    for token in 0..tokens {
        for head in 0..VALUE_HEADS {
            decay[token * coefficients + head] = 0.90 + 0.09 * stir.unit().abs();
            strength[token * coefficients + head] = 0.2 + 0.7 * stir.unit().abs();
        }
    }
    let mut states = runner
        .allocate_device(state.len() as u64)
        .expect("state buffer");
    states.write(0, state).expect("state written");
    let mut input = runner
        .allocate_device((source.len() * 4) as u64)
        .expect("input buffer");
    input.write(0, &bytes_of(&source)).expect("input written");
    let mut gate = runner
        .allocate_device((decay.len() * 4) as u64)
        .expect("gate buffer");
    gate.write(0, &bytes_of(&decay)).expect("gate written");
    let mut beta = runner
        .allocate_device((strength.len() * 4) as u64)
        .expect("strength buffer");
    beta.write(0, &bytes_of(&strength))
        .expect("strength written");
    let output = runner
        .allocate_device((tokens * value_row * 4) as u64)
        .expect("output buffer");
    let dispatch = Dispatch {
        program,
        barrier: true,
        workgroups: VALUE_HEADS as u32,
        arguments: delta_arguments(
            output.va(),
            states.va(),
            input.va(),
            WIDTH,
            input.va() + (key_span * 4) as u64,
            input.va() + (2 * key_span * 4) as u64,
            gate.va(),
            beta.va(),
            KEY_HEADS,
            tokens,
            channels,
            value_row,
            coefficients,
            1e-6,
            1.0 / WIDTH as f32,
            0,
            0,
            0,
            0,
            0,
        ),
    };
    runner.submit(&[dispatch]).expect("the program runs");
    let rows = output.read_f32(0, tokens * value_row).expect("output read");
    let mut left = vec![0_u8; VALUE_HEADS * WIDTH * WIDTH * element];
    states.read(0, &mut left).expect("state read");
    (rows, left)
}

/// **A half-precision state walks the f32 program's arithmetic**: from a state both hold exactly,
/// the outputs are bit-equal for chunks of one, four and sixteen tokens, and the state left is the
/// f32 state rounded to nearest even.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn a_half_state_walks_the_f32_programs_arithmetic() {
    let mut runner = DispatchRunner::open_unprobed().expect("the card opens");
    let mut stir = Stir(11);
    let count = VALUE_HEADS * WIDTH * WIDTH;
    let halves: Vec<u16> = (0..count).map(|_| half_bits(stir.unit() * 0.5)).collect();
    let exact: Vec<f32> = halves.iter().map(|bits| half_value(*bits)).collect();
    let half_bytes: Vec<u8> = halves.iter().flat_map(|bits| bits.to_le_bytes()).collect();
    for tokens in [1_usize, 4, 16] {
        let (rows32, state32) = run(
            &mut runner,
            Program::DeltaRule,
            4,
            &bytes_of(&exact),
            tokens,
            100 + tokens as u32,
        );
        let (rows16, state16) = run(
            &mut runner,
            Program::DeltaRuleF16,
            2,
            &half_bytes,
            tokens,
            100 + tokens as u32,
        );
        let differing = rows32
            .iter()
            .zip(&rows16)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        let want: Vec<u8> = state32
            .as_chunks::<4>()
            .0
            .iter()
            .flat_map(|word| half_bits(f32::from_le_bytes(*word)).to_le_bytes())
            .collect();
        let wrong = want
            .as_chunks::<2>()
            .0
            .iter()
            .zip(state16.as_chunks::<2>().0)
            .filter(|(a, b)| a != b)
            .count();
        println!(
            "delta-state-f16 tokens={tokens} output_differing={differing}/{} state_differing={wrong}/{count}",
            rows32.len()
        );
        assert_eq!(differing, 0, "the outputs differ at {tokens} tokens");
        assert_eq!(wrong, 0, "the state differs at {tokens} tokens");
    }
}

/// **Diagnostic: one decode row's delta rule, timed alone** (2026-12-15, the decode-step profile): `REPEATS`
/// dispatches of one token each in one submission, each behind a barrier, at the 27B's shape (48 value heads, 16 key
/// heads) and Qwen4-35B-A3B's (32 and 16), f32 and half state. Prints the mean a dispatch; asserts nothing.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn a_decode_rows_delta_rule_timed_alone() {
    const REPEATS: usize = 400;
    let mut runner = DispatchRunner::open_unprobed().expect("the card opens");
    for (value_heads, key_heads) in [(48_usize, 16_usize), (32, 16)] {
        for (program, element) in [(Program::DeltaRule, 4_usize), (Program::DeltaRuleF16, 2)] {
            let key_span = key_heads * WIDTH;
            let value_row = value_heads * WIDTH;
            let channels = 2 * key_span + value_row;
            let mut stir = Stir(7);
            let source: Vec<f32> = (0..channels).map(|_| stir.unit() * 0.1).collect();
            let coefficients = 128;
            let decay = vec![0.95_f32; coefficients];
            let strength = vec![0.5_f32; coefficients];
            let mut states = runner
                .allocate_device((value_heads * WIDTH * WIDTH * element) as u64)
                .expect("state buffer");
            states
                .write(0, &vec![0_u8; value_heads * WIDTH * WIDTH * element])
                .expect("state zeroed");
            let mut input = runner
                .allocate_device((channels * 4) as u64)
                .expect("input");
            input.write(0, &bytes_of(&source)).expect("input written");
            let mut gate = runner
                .allocate_device((coefficients * 4) as u64)
                .expect("gate");
            gate.write(0, &bytes_of(&decay)).expect("gate written");
            let mut beta = runner
                .allocate_device((coefficients * 4) as u64)
                .expect("beta");
            beta.write(0, &bytes_of(&strength)).expect("beta written");
            let output = runner
                .allocate_device((value_row * 4) as u64)
                .expect("output");
            let dispatch = Dispatch {
                program,
                barrier: true,
                workgroups: value_heads as u32,
                arguments: delta_arguments(
                    output.va(),
                    states.va(),
                    input.va(),
                    WIDTH,
                    input.va() + (key_span * 4) as u64,
                    input.va() + (2 * key_span * 4) as u64,
                    gate.va(),
                    beta.va(),
                    key_heads,
                    1,
                    channels,
                    value_row,
                    coefficients,
                    1e-6,
                    1.0 / WIDTH as f32,
                    0,
                    0,
                    0,
                    0,
                    0,
                ),
            };
            let plan = vec![dispatch; REPEATS];
            runner.submit(&plan).expect("warm");
            let start = std::time::Instant::now();
            runner.submit(&plan).expect("timed");
            let each = start.elapsed().as_secs_f64() * 1e6 / REPEATS as f64;
            println!(
                "delta_rule_alone program={program:?} value_heads={value_heads} key_heads={key_heads} us_each={each:.2}"
            );
        }
    }
}
