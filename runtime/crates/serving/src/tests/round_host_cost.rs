// =============================================================================
// File: tests/round_host_cost.rs
// Description: The serving driver's own host time a decode round, measured over the scripted
//              executor with many seats, a vocabulary of a real model's size and the event-stream
//              transport (TF-P02-116). Diagnostic, ignored: it measures, it gates nothing.
// Example: cargo test --release -p tenta-serving --features fixture --lib \
//              round_host_cost -- --ignored --nocapture
// =============================================================================

//! What this measures is everything the driver does between two batched steps that is not the
//! device: the turn's bookkeeping, the scheduler's grant, the promise check, every seat's commit,
//! its text and its event-stream frame. The scripted executor's own row fill is a vocabulary-sized
//! loop that stands for the device's row read; it is timed separately (`fixture_row_ns`) so the
//! report can subtract it.

use super::{ConcurrentWorld, ScriptedSteps, credential};
use crate::concurrent::Turn;
use crate::fixture::MODEL;
use crate::ports::PromptTurn;
use crate::request::ServingRequest;
use std::time::{Duration, Instant};

/// A vocabulary of `size` short pieces, leaked: the scripted executor takes `'static` pieces.
fn vocabulary(size: usize) -> &'static [&'static [u8]] {
    let pieces: Vec<&'static [u8]> = (0..size)
        .map(|token| {
            let piece: &'static mut [u8] = if token + 1 == size {
                Box::leak(b"<eos>".to_vec().into_boxed_slice())
            } else {
                Box::leak(format!(" w{token}").into_bytes().into_boxed_slice())
            };
            &*piece
        })
        .collect();
    Box::leak(pieces.into_boxed_slice())
}

/// `seats` seats decoding `tokens` tokens each over a vocabulary of `size`, through event-stream
/// transports into a sink: answers the mean wall time of one turn, the turns, and the rounds.
fn decode_rounds(seats: usize, tokens: usize, size: usize) -> (Duration, usize) {
    let vocabulary = vocabulary(size);
    let end = u32::try_from(size - 1).expect("a vocabulary under u32");
    let scripts: Vec<Vec<u32>> = (0..seats.max(2))
        .map(|seat| {
            let mut script: Vec<u32> = (0..tokens)
                .map(|step| u32::try_from((seat * 31 + step * 7) % (size - 1)).expect("a token"))
                .collect();
            script.push(end);
            script
        })
        .collect();
    let steps = ScriptedSteps::over(vocabulary, end, Vec::new())
        .holding(scripts)
        .forming_rounds();
    // A batch declares room for at least two slots, so one seat is measured in a world of two.
    let room = seats.max(2);
    let mut world = ConcurrentWorld::wide(steps, true, u32::try_from(room).expect("seats"))
        .expect("a wide world");
    for _ in 0..seats {
        let request = ServingRequest::generation(
            credential(),
            MODEL,
            vec![PromptTurn::of("user", "Witaj ubrze")],
        );
        let started = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let transport = crate::stream::EventStreamTransport::owning(
            std::io::sink(),
            started,
            crate::wire::WireDialect::ChatCompletions,
            "bench",
            0,
        );
        world
            .seat_over(&request, Box::new(transport))
            .expect("a seat");
    }
    // Every prompt is written and every seat has its first token before the clock starts.
    while world
        .serving
        .seat_progress()
        .iter()
        .any(|seat| seat.prefilling || seat.generated_tokens == 0)
    {
        world.advance().expect("a warm-up turn");
    }
    crate::hot_trace::reset();
    let mut turns = 0usize;
    let started = Instant::now();
    loop {
        let turn = world.advance().expect("a turn");
        turns += 1;
        if turn == Turn::Idle || world.serving.in_flight() == 0 {
            break;
        }
    }
    (
        started.elapsed() / u32::try_from(turns).expect("turns"),
        turns,
    )
}

/// What the scripted executor's own row fill costs, for a vocabulary of `size`.
fn fixture_row_ns(size: usize) -> u128 {
    let mut values: Vec<f32> = Vec::with_capacity(size);
    let started = Instant::now();
    for _ in 0..1000 {
        values.clear();
        values.extend((0..size).map(|token| 2.0 - 0.25 * token as f32));
        std::hint::black_box(&values);
    }
    started.elapsed().as_nanos() / 1000
}

/// What one [`crate::scan_row`] of a `size`-logit row costs: the pass `tenta`'s row report and the
/// greedy selection each made of every row before TF-P02-116, and now make once between them.
fn scan_row_ns(size: usize) -> u128 {
    let values: Vec<f32> = (0..size).map(|token| (token % 977) as f32 * 0.01).collect();
    let started = Instant::now();
    for _ in 0..1000 {
        std::hint::black_box(crate::scan_row(std::hint::black_box(&values)));
    }
    started.elapsed().as_nanos() / 1000
}

#[test]
#[ignore = "a diagnostic measurement (TF-P02-116), run by hand"]
fn round_host_cost() {
    for size in [32_000usize, 151_936, 248_320] {
        eprintln!(
            "SCANROW vocabulary={size} scan_us={:.2}",
            scan_row_ns(size) as f64 / 1e3
        );
    }
    for (seats, size) in [(8usize, 32_768usize), (32, 32_768), (32, 151_936)] {
        let (turn, turns) = decode_rounds(seats, 40, size);
        eprintln!(
            "ROUNDHOST seats={seats} vocabulary={size} turns={turns} turn_us={:.2} \
             fixture_row_us={:.2}",
            turn.as_secs_f64() * 1e6,
            fixture_row_ns(size) as f64 / 1e3
        );
        for line in crate::hot_trace::report_lines() {
            eprintln!("  {line}");
        }
    }
}

/// **The first-token times of `seats` equal two-chunk prompts seated at once**, at a tenth of the
/// 3090 cell's scale (TF-P02-104: 256-token chunks of 63 ms, 500 ms slices, 512-token prompts):
/// chunks of 6.3 ms and 50 ms slices. Answers every seat's first-token time in milliseconds, in
/// seat order. The decode rounds cost no device time here, so this isolates the prefill order.
fn equal_prompt_first_tokens(seats: usize) -> Vec<f64> {
    let scripts: Vec<Vec<u32>> = (0..seats)
        .map(|_| vec![0, 1, 0, 1, 0, 1, super::SCRIPT_END_OF_SEQUENCE])
        .collect();
    let steps = ScriptedSteps::new(Vec::new())
        .holding(scripts)
        .forming_rounds()
        .packing_prefill()
        .pausing_prefill(Duration::from_micros(6_300));
    let mut world = ConcurrentWorld::wide(steps, true, u32::try_from(seats).expect("seats"))
        .expect("a wide world");
    world.serving.set_prefill_slice(Duration::from_millis(50));
    for _ in 0..seats {
        let content = "Witaj ".repeat(40);
        world
            .seat(&ServingRequest::generation(
                credential(),
                MODEL,
                vec![PromptTurn::of("user", &content)],
            ))
            .expect("a seat");
    }
    let started = Instant::now();
    let mut first = vec![None; seats];
    for _ in 0..100_000 {
        let turn = world.advance().expect("a turn");
        if let Turn::Stepped { slot, .. } | Turn::Finished { slot, .. } = turn
            && let Some(held) = first.get_mut(slot.get() as usize)
            && held.is_none()
        {
            *held = Some(started.elapsed().as_secs_f64() * 1e3);
        }
        if turn == Turn::Idle || world.serving.in_flight() == 0 {
            break;
        }
    }
    first
        .into_iter()
        .map(|at| at.expect("a first token"))
        .collect()
}

#[test]
#[ignore = "a diagnostic measurement (TF-P02-116), run by hand"]
fn equal_prompts_first_tokens() {
    for seats in [16usize, 32] {
        let times = equal_prompt_first_tokens(seats);
        let mut sorted = times.clone();
        sorted.sort_by(f64::total_cmp);
        let at = |share: f64| sorted[((sorted.len() - 1) as f64 * share).round() as usize];
        eprintln!(
            "FIRSTTOKENS seats={seats} p50_ms={:.1} p95_ms={:.1} max_ms={:.1} by_seat={:?}",
            at(0.5),
            at(0.95),
            at(1.0),
            times.iter().map(|t| t.round()).collect::<Vec<_>>()
        );
    }
}

/// **The per-token transaction alone** (TF-P02-123): a 256-token vocabulary, so the scripted
/// row fill and the row scan are a few hundred nanoseconds and `driver.step.commit` is the
/// request flow's own step — the submission journal, the canonical hashes, the authority's
/// checks and the `StepCommit` — at one seat and at 32. Each cell is repeated and its hot-trace
/// points summed over the repetitions' measured turns (every warm-up is outside the sums).
#[test]
#[ignore = "a diagnostic measurement (TF-P02-123), run by hand"]
fn transaction_host_cost() {
    for (seats, repetitions) in [(1usize, 400usize), (32, 40)] {
        let mut sums: Vec<(&'static str, u64, u64)> = Vec::new();
        let mut wall = Duration::ZERO;
        let mut all_turns = 0usize;
        for _ in 0..repetitions {
            let (turn, turns) = decode_rounds(seats, 40, 256);
            wall += turn * u32::try_from(turns).expect("turns");
            all_turns += turns;
            for (name, count, nanos) in crate::hot_trace::observed() {
                match sums.iter_mut().find(|row| row.0 == name) {
                    Some(row) => {
                        row.1 += count;
                        row.2 += nanos;
                    }
                    None => sums.push((name, count, nanos)),
                }
            }
        }
        eprintln!(
            "TXHOST seats={seats} vocabulary=256 turns={all_turns} turn_us={:.2}",
            wall.as_secs_f64() * 1e6 / all_turns as f64
        );
        for (name, count, nanos) in sums {
            eprintln!(
                "  HOTTRACE {name} count={count} mean_ns={}",
                nanos / count.max(1)
            );
        }
    }
}
