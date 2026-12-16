// =============================================================================
// File: delta_split_device_tests.rs
// Description: Card tests of the prompt's delta rule over split bfloat16 halves (ADR-0050 amendment of 2026-12-10, plan
//              role delta-rule-product): its outputs and the state it leaves against a binary64 walk of the recurrence,
//              beside the exact chunked form's, and its bits the same on every run.
// Example: cargo test -p tenta-backend-amd --features amd delta_split -- --ignored
// =============================================================================

//! The oracle is the gated delta rule one token at a time in `f64`: `S ← e^{a} S`, `S ← S + β (v - S k) kᵀ`, `o = S q`,
//! the key head of value head `h` being `h % key_heads` as both programs tile them. The inputs are a prompt's: unit
//! keys, unit queries scaled by `1/√128`, log-decays in `[-0.5, 0)` and strengths in `(0, 1)`. `DeltaSplit`'s products
//! are three bfloat16 products of each operand's two halves, about sixteen significant bits, so its bound is a
//! normwise one: the worst element's distance from the oracle over the root mean square of what the oracle answers.

use super::program::{Dispatch, Program};
use super::qwen::{DELTA_CHUNKED_SPLIT, DispatchRunner, delta_arguments};
use crate::memory::MemoryBuffer;

const WIDTH: usize = 128;
const VALUE_HEADS: usize = 32;
const KEY_HEADS: usize = 16;
const COEFFICIENTS: usize = 64;
/// The normwise bound of `DeltaSplit` against the oracle, outputs and state alike.
const BOUND: f64 = 2e-4;

fn unit(seed: u64, index: usize) -> f64 {
    let mut value = seed
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(index as u64)
        .wrapping_mul(1_442_695_040_888_963_407);
    value ^= value >> 33;
    ((value % 40_001) as f64 - 20_000.0) / 20_000.0
}

fn buffer(runner: &mut DispatchRunner, values: &[f32]) -> MemoryBuffer {
    let mut buffer = runner
        .allocate_device((values.len().max(1) * 4) as u64)
        .expect("a buffer");
    let bytes: Vec<u8> = values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    buffer.write(0, &bytes).expect("written");
    buffer
}

/// A prompt's inputs: the convolved rows `[token][query | key | value]`, the log-decays, the strengths and a state.
struct Prompt {
    tokens: usize,
    source: Vec<f32>,
    decay: Vec<f32>,
    strength: Vec<f32>,
    state: Vec<f32>,
}

const KEY_SPAN: usize = KEY_HEADS * WIDTH;
const VALUE_ROW: usize = VALUE_HEADS * WIDTH;
const CHANNELS: usize = 2 * KEY_SPAN + VALUE_ROW;

impl Prompt {
    fn new(seed: u64, tokens: usize) -> Self {
        let mut source = vec![0.0_f32; tokens * CHANNELS];
        for token in 0..tokens {
            let row = &mut source[token * CHANNELS..(token + 1) * CHANNELS];
            for head in 0..2 * KEY_HEADS {
                let at = head * WIDTH;
                let raw: Vec<f64> = (0..WIDTH)
                    .map(|i| unit(seed, (token * CHANNELS + at + i) * 3))
                    .collect();
                let norm = raw.iter().map(|x| x * x).sum::<f64>().sqrt();
                // queries first (scaled as the model scales them), then keys
                let scale = if head < KEY_HEADS {
                    1.0 / (WIDTH as f64).sqrt()
                } else {
                    1.0
                };
                for (i, x) in raw.iter().enumerate() {
                    row[at + i] = (x / norm * scale) as f32;
                }
            }
            for i in 0..VALUE_ROW {
                row[2 * KEY_SPAN + i] = (2.0 * unit(seed + 1, token * CHANNELS + i)) as f32;
            }
        }
        let mut decay = vec![0.0_f32; tokens * COEFFICIENTS];
        let mut strength = vec![0.0_f32; tokens * COEFFICIENTS];
        for token in 0..tokens {
            for head in 0..VALUE_HEADS {
                let at = token * COEFFICIENTS + head;
                decay[at] = (-0.5 * unit(seed + 2, at).abs() - 1e-3) as f32;
                strength[at] = (0.05 + 0.9 * unit(seed + 3, at).abs()) as f32;
            }
        }
        let state = (0..VALUE_HEADS * WIDTH * WIDTH)
            .map(|i| (0.3 * unit(seed + 4, i)) as f32)
            .collect();
        Self {
            tokens,
            source,
            decay,
            strength,
            state,
        }
    }

    /// The binary64 walk: the outputs `[token][value head][value]` and the state `[value head][value][key]`.
    fn oracle(&self) -> (Vec<f64>, Vec<f64>) {
        let mut output = vec![0.0_f64; self.tokens * VALUE_ROW];
        let mut states: Vec<f64> = self.state.iter().map(|x| f64::from(*x)).collect();
        for head in 0..VALUE_HEADS {
            let key_head = head % KEY_HEADS;
            let state = &mut states[head * WIDTH * WIDTH..(head + 1) * WIDTH * WIDTH];
            for token in 0..self.tokens {
                let row = &self.source[token * CHANNELS..(token + 1) * CHANNELS];
                let query = &row[key_head * WIDTH..(key_head + 1) * WIDTH];
                let key = &row[KEY_SPAN + key_head * WIDTH..KEY_SPAN + (key_head + 1) * WIDTH];
                let value = &row[2 * KEY_SPAN + head * WIDTH..2 * KEY_SPAN + (head + 1) * WIDTH];
                let coefficient = token * COEFFICIENTS + head;
                let decay = f64::from(self.decay[coefficient]).exp();
                let beta = f64::from(self.strength[coefficient]);
                for v in 0..WIDTH {
                    let line = &mut state[v * WIDTH..(v + 1) * WIDTH];
                    let mut projected = 0.0;
                    for (s, k) in line.iter_mut().zip(key) {
                        *s *= decay;
                        projected += *s * f64::from(*k);
                    }
                    let delta = beta * (f64::from(value[v]) - projected);
                    let mut out = 0.0;
                    for ((s, k), q) in line.iter_mut().zip(key).zip(query) {
                        *s += delta * f64::from(*k);
                        out += *s * f64::from(*q);
                    }
                    output[token * VALUE_ROW + head * WIDTH + v] = out;
                }
            }
        }
        (output, states)
    }

    /// The prompt through `program` in one dispatch: the outputs of its real tokens and the state it leaves.
    fn run(&self, runner: &mut DispatchRunner, program: Program) -> (Vec<f32>, Vec<f32>) {
        let (output, state, _) = self.run_priced(runner, program, 0);
        (output, state)
    }

    /// [`Self::run`], then the same dispatch `again` times more over what it left (a price, not an answer): the outputs
    /// and state of the first run, and the fastest of the others.
    fn run_priced(
        &self,
        runner: &mut DispatchRunner,
        program: Program,
        again: usize,
    ) -> (Vec<f32>, Vec<f32>, std::time::Duration) {
        // the chunked form's next run of the state is in flight as it finishes one, so the record has room behind it
        let mut padded = self.state.clone();
        padded.resize(self.state.len() + 16_384, 0.0);
        let states = buffer(runner, &padded);
        let input = buffer(runner, &self.source);
        let decay = buffer(runner, &self.decay);
        let strength = buffer(runner, &self.strength);
        // every row of the last chunk goes out, a padding token's too
        let rows = self.tokens.next_multiple_of(16);
        let output = runner
            .allocate_device((rows * VALUE_ROW * 4) as u64)
            .expect("output");
        let dispatch = Dispatch {
            program,
            barrier: true,
            workgroups: (VALUE_HEADS * DELTA_CHUNKED_SPLIT) as u32,
            arguments: delta_arguments(
                output.va(),
                states.va(),
                input.va(),
                WIDTH,
                input.va() + (KEY_SPAN * 4) as u64,
                input.va() + (2 * KEY_SPAN * 4) as u64,
                decay.va(),
                strength.va(),
                KEY_HEADS,
                self.tokens,
                CHANNELS,
                VALUE_ROW,
                COEFFICIENTS,
                1e-6,
                1.0 / WIDTH as f32,
                0,
                0,
                0,
                0,
                0,
            ),
        };
        runner
            .submit(std::slice::from_ref(&dispatch))
            .expect("the program runs");
        let answer = (
            output
                .read_f32(0, self.tokens * VALUE_ROW)
                .expect("output read"),
            states
                .read_f32(0, VALUE_HEADS * WIDTH * WIDTH)
                .expect("state read"),
        );
        let fastest = (0..again)
            .map(|_| {
                runner
                    .submit(std::slice::from_ref(&dispatch))
                    .expect("the program runs")
            })
            .min()
            .unwrap_or_default();
        (answer.0, answer.1, fastest)
    }
}

/// The worst element's distance from `want` over the root mean square of `want`.
fn normwise(got: &[f32], want: &[f64]) -> f64 {
    assert_eq!(got.len(), want.len());
    assert!(got.iter().all(|x| x.is_finite()), "a non-finite element");
    let rms = (want.iter().map(|x| x * x).sum::<f64>() / want.len() as f64).sqrt();
    got.iter()
        .zip(want)
        .map(|(got, want)| (f64::from(*got) - want).abs())
        .fold(0.0, f64::max)
        / rms
}

/// **The delta rule over split halves answers the recurrence near single precision**: at every prompt length — one
/// token, a chunk and one, a pass of 256, and a long one whose padding ends mid-chunk — its outputs and the state it
/// leaves within [`BOUND`] of the binary64 walk (the exact chunked form's distance printed beside it), and its bits
/// the same on a second run.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn the_split_delta_rule_holds_the_oracle_bound() {
    let mut runner = DispatchRunner::open_unprobed().expect("the card opens");
    for (seed, tokens) in [(31, 1_usize), (37, 17), (41, 256), (43, 1003)] {
        let prompt = Prompt::new(seed, tokens);
        let (want_output, want_state) = prompt.oracle();
        let (exact_output, exact_state) = prompt.run(&mut runner, Program::DeltaChunked);
        let (split_output, split_state) = prompt.run(&mut runner, Program::DeltaSplit);
        let (again_output, again_state) = prompt.run(&mut runner, Program::DeltaSplit);
        let errors = [
            normwise(&exact_output, &want_output),
            normwise(&exact_state, &want_state),
            normwise(&split_output, &want_output),
            normwise(&split_state, &want_state),
        ];
        println!(
            "delta-split tokens={tokens} exact output={:.3e} state={:.3e} split output={:.3e} state={:.3e}",
            errors[0], errors[1], errors[2], errors[3]
        );
        let bits = |a: &[f32], b: &[f32]| a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits());
        assert!(
            bits(&split_output, &again_output) && bits(&split_state, &again_state),
            "a second run differs at {tokens} tokens"
        );
        assert!(
            errors[2] < BOUND && errors[3] < BOUND,
            "the split rule is off the oracle at {tokens} tokens: {errors:?}"
        );
    }
}

/// The bits of a run's outputs and state, folded (FNV-1a over every word).
fn digest(output: &[f32], state: &[f32]) -> u64 {
    output
        .iter()
        .chain(state)
        .fold(0xcbf2_9ce4_8422_2325, |hash, value| {
            (hash ^ u64::from(value.to_bits())).wrapping_mul(0x0100_0000_01b3)
        })
}

/// **The exact chunked delta rule priced, and its bits held** (priced as a diagnostic, never a gate): `DeltaChunked`
/// over a prompt of 17 tokens, a pass of 256 and a prompt of 1,003 (thirty-two value heads, sixteen key heads), the time
/// of one dispatch and the digest of the outputs and the state it leaves, held to the digests the program answered
/// before its staged slices were padded (2026-12-16: 384.8 -> 291.7 us at 256 tokens, 1,609.8 -> 1,033.6 us at 1,003;
/// the lanes' slices had begun a whole turn of the banks apart). A change to the program keeps these bits.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn the_exact_delta_rule_priced_and_folded() {
    let mut runner = DispatchRunner::open_unprobed().expect("the card opens");
    for (seed, tokens, held) in [
        (37, 17_usize, 0xcc32_aa50_769e_3ded_u64),
        (41, 256, 0xf737_7a99_f4a5_1ed0),
        (43, 1003, 0xa31e_f63d_a774_9dbc),
    ] {
        let prompt = Prompt::new(seed, tokens);
        let (output, state, fastest) = prompt.run_priced(&mut runner, Program::DeltaChunked, 8);
        let answered = digest(&output, &state);
        println!(
            "delta-exact tokens={tokens} digest={answered:016x} fastest_us={:.1}",
            fastest.as_secs_f64() * 1e6
        );
        assert_eq!(
            answered, held,
            "tokens={tokens}: the exact rule's bits moved"
        );
    }
}
