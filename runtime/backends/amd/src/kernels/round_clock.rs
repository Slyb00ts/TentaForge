// =============================================================================
// File: round_clock.rs
// Description: Diagnostic host-side clock of a decode round (TF-P02-095 S28, `--diagnostics round-clock`):
//              named instants of the host's own work and of each runner's doorbells and waits,
//              kept in memory and printed in blocks, so the time a card sits idle between the
//              passes of a round can be read off the host's clock.
// Example: tenta serve --diagnostics round-clock ...
// =============================================================================

//! **What the clock says.** Each mark is the host's monotonic time when the host reached a named
//! point: a word entering and leaving the plugin, a runner ringing its doorbell for a plan of its
//! own after it last saw its completion signal (`go`), the runner seeing that signal (`done`), and
//! a plan left behind the queue's work — a commit's replay, a verify pass's row copies — being
//! published (`behind.go`) and waited for (`behind.wait`, `behind.done`). From a card's `done` to
//! its next `go` the card ran only what was left behind, if anything. The marks are held in
//! memory and printed every [`BLOCK`] marks and when a runner is dropped ([`flush`]), so a round
//! is perturbed only by its own pushes and by a block printed between its words; the answers are
//! the ordinary ones.

use std::sync::Mutex;
use std::sync::OnceLock;
use std::time::Instant;

/// Marks held before a block of them is printed.
const BLOCK: usize = 1024;

/// Set by the host's `--diagnostics round-clock` ([`crate::diagnostics::round_clock`]).
pub(crate) static ASKED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether the clock runs: asked by the host's `--diagnostics round-clock`.
pub(crate) fn on() -> bool {
    ASKED.load(std::sync::atomic::Ordering::Relaxed)
}

struct Clock {
    epoch: Instant,
    marks: Vec<(u64, &'static str, usize, usize)>,
}

/// **The host thread a mark was made on**, numbered from one in the order threads first mark
/// (TF-P02-117): the replicas of one name step their words on threads of their own, so a word's
/// `enter` and `exit` pair up by thread.
fn thread_number() -> usize {
    static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(1);
    thread_local! {
        static NUMBER: usize = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    NUMBER.with(|number| *number)
}

fn clock() -> &'static Mutex<Clock> {
    static CLOCK: OnceLock<Mutex<Clock>> = OnceLock::new();
    CLOCK.get_or_init(|| {
        Mutex::new(Clock {
            epoch: Instant::now(),
            marks: Vec::with_capacity(BLOCK),
        })
    })
}

/// **Marks `label`** for `runner` (0 for the host's own words), when the clock is on.
pub(crate) fn mark(label: &'static str, runner: usize) {
    if !on() {
        return;
    }
    let Ok(mut clock) = clock().lock() else {
        return;
    };
    let at = clock.epoch.elapsed().as_nanos() as u64;
    clock.marks.push((at, label, runner, thread_number()));
    if clock.marks.len() >= BLOCK {
        print_marks(&mut clock);
    }
}

/// **Prints every mark not yet printed**, when the clock is on: a runner dropped at the end of a
/// run prints the last partial block.
pub(crate) fn flush() {
    if !on() {
        return;
    }
    let Ok(mut clock) = clock().lock() else {
        return;
    };
    print_marks(&mut clock);
}

fn print_marks(clock: &mut Clock) {
    if clock.marks.is_empty() {
        return;
    }
    let mut text = String::with_capacity(clock.marks.len() * 48);
    for (at, label, runner, thread) in clock.marks.drain(..) {
        text.push_str(&format!(
            "tenta round_clock ns={at} runner={runner} label={label} thread={thread}\n"
        ));
    }
    eprint!("{text}");
}

/// A process-wide number for a runner's marks, counted from one.
pub(crate) fn runner_id() -> usize {
    static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(1);
    NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
}
