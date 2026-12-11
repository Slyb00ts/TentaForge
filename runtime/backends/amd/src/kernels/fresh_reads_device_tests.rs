// =============================================================================
// File: fresh_reads_device_tests.rs
// Description: The hazard the acquire walk guards against, made on card 0: a pass reads a buffer on every compute unit, one workgroup rewrites it, and a second pass reads it again. With the acquire dropped the second pass reads a stale line in some repetition; under the walk it never does, and where the walk proves a read fresh and skips the acquire the pass answers the fresh values.
// Example: cargo test --release -p tenta-backend-amd --lib fresh_reads_device -- --ignored --nocapture --test-threads=1
// =============================================================================

use super::fences::Fences;
use super::fresh_reads::derive_accesses;
use super::program::{Dispatch, Program};
use super::qwen::{DispatchRunner, ElementwiseOp, elementwise_arguments, elementwise_flat};
use crate::aql::FenceScope;
use crate::submit::NativeContext;

/// Elements a pass writes: 256 a workgroup, four workgroups to each of the card's 64 compute units, every one of them
/// reading the same 256 values of the buffer, so every unit holds them.
const COUNT: usize = 65_536;
/// The values the buffer holds and the writer rewrites, one workgroup's.
const WIDTH: usize = 256;
/// Repetitions of each plan. A line's survival depends on where the workgroups landed.
const REPETITIONS: usize = 64;

/// Which packets of `plan` the runner's walk lets skip their acquire.
fn skipped_acquires(plan: &[Dispatch]) -> Vec<bool> {
    let mut fences = Fences::default();
    let mut stated = Vec::new();
    derive_accesses(plan, &mut stated);
    stated
        .iter()
        .zip(plan)
        .enumerate()
        .map(|(index, (access, dispatch))| {
            fences.decide(index == 0, index == 0 || dispatch.barrier, access.as_ref())
                == FenceScope::None
        })
        .collect()
}

fn card() -> DispatchRunner {
    let context = NativeContext::open(crate::discovery::Device::First).expect("card 0");
    DispatchRunner::open_unprobed_on(context).expect("the card opens")
}

fn values(seed: u32) -> Vec<u8> {
    (0..COUNT)
        .flat_map(|at| ((at as u32).wrapping_mul(2_654_435_761) ^ seed).to_le_bytes())
        .map(|byte| byte & 0x3f)
        .collect()
}

/// `output[g · 256 + t] = x[t]` over [`COUNT`] values: every workgroup reads the same [`WIDTH`] values of `x`.
fn broadcast(output: u64, x: u64, zero: u64) -> Dispatch {
    Dispatch {
        program: Program::Elementwise,
        workgroups: (COUNT / WIDTH) as u32,
        barrier: true,
        arguments: elementwise_arguments(
            output,
            x,
            zero,
            zero,
            COUNT,
            ElementwiseOp::Add,
            WIDTH,
            [WIDTH, 0, 0, 0],
        ),
    }
}

/// `output = a + b` over `count` values.
fn add(output: u64, a: u64, b: u64, count: usize) -> Dispatch {
    Dispatch {
        program: Program::Elementwise,
        workgroups: count.div_ceil(256) as u32,
        barrier: true,
        arguments: elementwise_flat(output, a, b, b, count, ElementwiseOp::Add),
    }
}

/// **The trap springs where the acquire is dropped, and the walk never falls into it.**
///
/// The plan: a pass reads the buffer `x` (the old values) on every compute unit, one workgroup rewrites it with the new
/// values, and the pass reads `x` again; its answer is compared with the same pass run alone behind the write. With
/// every acquire past the plan's first dropped (`relaxed_acquire`), the second pass must answer some stale value in at
/// least one of [`REPETITIONS`] runs: if it never does, the trap no longer springs on this card and the test fails
/// saying so, since it could no longer catch a wrong walk. Under the walk the second pass keeps its acquire (`x` was
/// read, then written, since the last acquire) and answers the fresh values every time; and the plan without the
/// first read, where the walk proves the read fresh and skips the acquire, answers the fresh values every time too.
///
/// **Mutation caught:** a walk forgetting the reads since the last acquire, or counting the writer's skipped acquire as
/// one, skips the second pass's acquire, and it reads the stale values the forced run read.
#[test]
#[ignore = "opens /dev/kfd on card 0"]
fn a_stale_line_is_read_where_the_acquire_is_dropped_and_never_under_the_walk() {
    let mut runner = card();
    let upload = |runner: &DispatchRunner, bytes: &[u8]| {
        let mut buffer = runner
            .allocate_device(bytes.len() as u64)
            .expect("a buffer");
        buffer.write(0, bytes).expect("written");
        buffer
    };
    let (old, new, zero) = (
        upload(&runner, &values(1)),
        upload(&runner, &values(2)),
        upload(&runner, &vec![0; COUNT * 4]),
    );
    let x = runner.allocate_device((COUNT * 4) as u64).expect("x");
    let (first, second) = (
        runner
            .allocate_device((COUNT * 4) as u64)
            .expect("a buffer"),
        runner
            .allocate_device((COUNT * 4) as u64)
            .expect("a buffer"),
    );
    let setup = add(x.va(), old.va(), zero.va(), WIDTH);
    let write = add(x.va(), new.va(), zero.va(), WIDTH);
    let read = |into: u64| broadcast(into, x.va(), zero.va());
    // the fresh answer: the pass alone behind the write
    runner
        .submit(std::slice::from_ref(&setup))
        .expect("the old values");
    runner
        .submit(std::slice::from_ref(&write))
        .expect("the write");
    runner.submit(&[read(second.va())]).expect("the pass alone");
    let fresh = second.read_f32(0, COUNT).expect("read");
    let differing = |got: &[f32], want: &[f32]| {
        got.iter()
            .zip(want)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count()
    };

    let trap = [read(first.va()), write.clone(), read(second.va())];
    assert_eq!(
        skipped_acquires(&trap),
        [false, true, false],
        "the walk keeps the second pass's acquire"
    );
    // the plan's first packet acquires at system scope: an unrelated pass leads, then the write and the read
    let proved = [
        add(first.va(), old.va(), zero.va(), COUNT),
        write.clone(),
        read(second.va()),
    ];
    assert_eq!(
        skipped_acquires(&proved),
        [false, true, true],
        "the walk proves the read fresh"
    );

    let mut run = |plan: &[Dispatch], relaxed: bool| -> (usize, usize) {
        let (mut runs, mut values) = (0, 0);
        for _ in 0..REPETITIONS {
            runner
                .submit(std::slice::from_ref(&setup))
                .expect("the old values");
            runner.set_relaxed_acquire(relaxed);
            let submitted = runner.submit(plan);
            runner.set_relaxed_acquire(false);
            submitted.expect("the plan");
            let wrong = differing(&second.read_f32(0, COUNT).expect("read"), &fresh);
            if wrong > 0 {
                runs += 1;
                values += wrong;
            }
        }
        (runs, values)
    };
    let (forced_runs, forced_values) = run(&trap, true);
    let (walked_runs, walked_values) = run(&trap, false);
    let (proved_runs, proved_values) = run(&proved, false);
    println!(
        "fresh_reads trap: forced off {forced_runs}/{REPETITIONS} runs {forced_values} values stale; walked \
         {walked_runs} runs {walked_values} values; proved fresh {proved_runs} runs {proved_values} values"
    );
    assert!(
        forced_runs > 0,
        "the trap no longer springs on this card: with the acquire dropped, {REPETITIONS} runs read no stale line, \
         so this test cannot catch a wrong walk"
    );
    assert_eq!(
        (walked_runs, proved_runs),
        (0, 0),
        "a run under the walk read a stale line"
    );
}
