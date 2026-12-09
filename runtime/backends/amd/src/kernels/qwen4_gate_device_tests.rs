// =============================================================================
// File: qwen4_gate_device_tests.rs
// Description: Card tests of the qwen4exp recurrence's output gate through the logistic alone (ADR-0068, schedule class 5
//              in the mixed engine): the one-row and rows normalizations and the delta rule's carried normalization
//              against the oracle's gated norm, and every other output of the delta rule against the hybrid's program.
// Example: cargo test -p tenta-backend-amd --features amd qwen4_gate -- --ignored
// =============================================================================

//! The oracle is `tenta_reference::qwen4_exp`'s gated norm under `sigmoid_output_gate`: `w · (x / rms(x)) · σ(g)`, here in
//! `f64`. The card's logistic is `v_exp_f32` and `v_rcp_f32`, approximations of a few ulps, so the bound is relative;
//! what must be exact is everything the gate does not touch: the rows program answers the one-row program's bits, the
//! state the sigmoid rule leaves is the hybrid rule's bit for bit, and so is its output where it carries no norm.

use super::program::{Dispatch, Program};
use super::qwen::{DispatchRunner, delta_arguments, norm_arguments};
use crate::memory::MemoryBuffer;

const WIDTH: usize = 128;
const VALUE_HEADS: usize = 32;
const KEY_HEADS: usize = 16;
const EPSILON: f32 = 1e-6;
/// The relative bound of a gated element against the `f64` oracle: the logistic's exponent and reciprocal and the
/// norm's square root and reciprocal, each a few ulps.
const BOUND: f64 = 2e-6;

fn unit(seed: u64, index: usize) -> f32 {
    let mut value = seed
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(index as u64)
        .wrapping_mul(1_442_695_040_888_963_407);
    value ^= value >> 33;
    ((value % 4_001) as f32 - 2_000.0) / 2_000.0
}

fn values(seed: u64, count: usize, scale: f32) -> Vec<f32> {
    (0..count).map(|index| unit(seed, index) * scale).collect()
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

/// The oracle's gated norm of every `WIDTH` row of `rows` against `weight`, gated by `gate` through the logistic.
fn oracle(rows: &[f32], weight: &[f32], gate: &[f32]) -> Vec<f64> {
    rows.chunks(WIDTH)
        .zip(gate.chunks(WIDTH))
        .flat_map(|(row, gates)| {
            let mean = row.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>() / WIDTH as f64;
            let inverse = 1.0 / (mean + f64::from(EPSILON)).sqrt();
            row.iter()
                .zip(weight)
                .zip(gates)
                .map(move |((x, w), g)| {
                    f64::from(*w) * f64::from(*x) * inverse / (1.0 + (-f64::from(*g)).exp())
                })
                .collect::<Vec<_>>()
        })
        .collect()
}

/// The worst relative error of `got` against `want`, over elements whose magnitude is above a floor.
fn worst(got: &[f32], want: &[f64]) -> f64 {
    assert_eq!(got.len(), want.len());
    got.iter()
        .zip(want)
        .map(|(got, want)| {
            assert!(got.is_finite(), "a non-finite element");
            (f64::from(*got) - want).abs() / want.abs().max(1e-3)
        })
        .fold(0.0, f64::max)
}

/// **The one-row and rows normalizations gate through the logistic alone**: every element within the bound of the
/// oracle, the rows program the one-row program's bits, and either one with no gate the hybrid's program's bits.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn the_norms_gate_through_the_logistic_alone() {
    let mut runner = DispatchRunner::open_unprobed().expect("the card opens");
    // a prompt's gated norm: every head of 64 tokens, a multiple of the rows program's eight
    let rows = 64 * VALUE_HEADS;
    let input = values(3, rows * WIDTH, 1.5);
    let gate = values(5, rows * WIDTH, 6.0);
    let weight: Vec<f32> = values(7, WIDTH, 0.5).iter().map(|w| 1.0 + w).collect();
    let (input_buffer, gate_buffer, weight_buffer) = (
        buffer(&mut runner, &input),
        buffer(&mut runner, &gate),
        buffer(&mut runner, &weight),
    );
    let run = |runner: &mut DispatchRunner, program: Program, gated: bool| {
        let output = runner
            .allocate_device((rows * WIDTH * 4) as u64)
            .expect("output");
        let rows_a_workgroup = if matches!(program, Program::RmsRows | Program::RmsRowsSigmoid) {
            8
        } else {
            1
        };
        let dispatch = Dispatch {
            program,
            barrier: true,
            workgroups: (rows / rows_a_workgroup) as u32,
            arguments: norm_arguments(
                output.va(),
                input_buffer.va(),
                weight_buffer.va(),
                WIDTH,
                EPSILON,
                1.0 / WIDTH as f32,
                0,
                0,
                0,
                0,
                0,
                if gated { gate_buffer.va() } else { 0 },
            ),
        };
        runner.submit(&[dispatch]).expect("the program runs");
        output.read_f32(0, rows * WIDTH).expect("read")
    };
    let want = oracle(&input, &weight, &gate);
    let one = run(&mut runner, Program::RmsRowSigmoid, true);
    let many = run(&mut runner, Program::RmsRowsSigmoid, true);
    let error = worst(&one, &want);
    let same = one
        .iter()
        .zip(&many)
        .filter(|(a, b)| a.to_bits() == b.to_bits())
        .count();
    println!(
        "qwen4-gate norm rows={rows} worst_relative={error:.3e} rows_program_equal={same}/{}",
        one.len()
    );
    assert!(error < BOUND, "the gated norm is {error:e} off the oracle");
    assert_eq!(
        same,
        one.len(),
        "the rows program differs from the one-row program"
    );
    for (sigmoid, silu) in [
        (Program::RmsRowSigmoid, Program::RmsRow),
        (Program::RmsRowsSigmoid, Program::RmsRows),
    ] {
        let (a, b) = (
            run(&mut runner, sigmoid, false),
            run(&mut runner, silu, false),
        );
        assert!(
            a.iter().zip(&b).all(|(a, b)| a.to_bits() == b.to_bits()),
            "{sigmoid:?} with no gate differs from {silu:?}"
        );
    }
}

/// One chunk of `tokens` through `program`, the carried norm on when `normed`: the output rows and the state left.
fn walk(
    runner: &mut DispatchRunner,
    program: Program,
    tokens: usize,
    normed: bool,
) -> (Vec<f32>, Vec<f32>) {
    let key_span = KEY_HEADS * WIDTH;
    let value_row = VALUE_HEADS * WIDTH;
    let channels = 2 * key_span + value_row;
    let source: Vec<f32> = (0..tokens * channels)
        .map(|index| {
            unit(11, index)
                * if index % channels < 2 * key_span {
                    0.1
                } else {
                    1.0
                }
        })
        .collect();
    let coefficients = 64;
    let mut decay = vec![0.0_f32; tokens * coefficients];
    let mut strength = vec![0.0_f32; tokens * coefficients];
    for token in 0..tokens {
        for head in 0..VALUE_HEADS {
            let at = token * coefficients + head;
            decay[at] = 0.9 + 0.09 * unit(13, at).abs();
            strength[at] = 0.2 + 0.7 * unit(17, at).abs();
        }
    }
    let state = values(19, VALUE_HEADS * WIDTH * WIDTH, 0.3);
    let gate = values(23, tokens * value_row, 6.0);
    let weight: Vec<f32> = values(29, WIDTH, 0.5).iter().map(|w| 1.0 + w).collect();
    let states = buffer(runner, &state);
    let input = buffer(runner, &source);
    let decay = buffer(runner, &decay);
    let strength = buffer(runner, &strength);
    let gate = buffer(runner, &gate);
    let weight = buffer(runner, &weight);
    let output = runner
        .allocate_device((tokens * value_row * 4) as u64)
        .expect("output");
    let half = runner
        .allocate_device((tokens * value_row * 2) as u64)
        .expect("half output");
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
            decay.va(),
            strength.va(),
            KEY_HEADS,
            tokens,
            channels,
            value_row,
            coefficients,
            EPSILON,
            1.0 / WIDTH as f32,
            if normed { weight.va() } else { 0 },
            if normed { gate.va() } else { 0 },
            if normed { half.va() } else { 0 },
            0,
            0,
        ),
    };
    runner.submit(&[dispatch]).expect("the program runs");
    (
        output.read_f32(0, tokens * value_row).expect("output read"),
        states
            .read_f32(0, VALUE_HEADS * WIDTH * WIDTH)
            .expect("state read"),
    )
}

/// **The delta rule's carried norm gates through the logistic alone**: with the norm on, every token's output within
/// the bound of the oracle's gated norm of the hybrid rule's raw output; the state left, and the output with no norm,
/// the hybrid rule's bits.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn the_delta_rule_gates_through_the_logistic_alone() {
    let mut runner = DispatchRunner::open_unprobed().expect("the card opens");
    let value_row = VALUE_HEADS * WIDTH;
    for tokens in [1_usize, 3, 8] {
        let (raw, state) = walk(&mut runner, Program::DeltaRule, tokens, false);
        let (plain, plain_state) = walk(&mut runner, Program::DeltaRuleSigmoid, tokens, false);
        let (gated, gated_state) = walk(&mut runner, Program::DeltaRuleSigmoid, tokens, true);
        let bits = |a: &[f32], b: &[f32]| a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits());
        assert!(
            bits(&raw, &plain),
            "the output with no norm differs at {tokens} tokens"
        );
        assert!(
            bits(&state, &plain_state),
            "the state differs at {tokens} tokens"
        );
        assert!(
            bits(&state, &gated_state),
            "the normed walk's state differs at {tokens} tokens"
        );
        let gate = values(23, tokens * value_row, 6.0);
        let weight: Vec<f32> = values(29, WIDTH, 0.5).iter().map(|w| 1.0 + w).collect();
        let want = oracle(&raw, &weight, &gate);
        let error = worst(&gated, &want);
        println!("qwen4-gate delta tokens={tokens} worst_relative={error:.3e}");
        assert!(
            error < BOUND,
            "the gated rule is {error:e} off the oracle at {tokens} tokens"
        );
    }
}
