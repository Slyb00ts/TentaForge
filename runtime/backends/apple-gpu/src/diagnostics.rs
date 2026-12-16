// =============================================================================
// File: diagnostics.rs
// Description: The Apple GPU instruments of this process, fixed once by a plain call from the host
//              before any device opens (no environment variable, no ABI word).
// Example: diagnostics::set(AppleDiagnostics { stage_times: true, ..Default::default() })?;
// =============================================================================

//! **The Apple GPU instruments, switched by a plain call** (owner order of 2026-11-07: no environment
//! variable anywhere). `tenta --diagnostics apple-profile[=GB/s],apple-segments,apple-graph-profile,stage-times,dump-features=<dir>`
//! parses the operator's list once and hands this backend its part through [`set`], before any device
//! opens; no ABI word carries it. Every instrument is off unless that call switched it on.
//!
//! **The rule of the one cell.** The switches are fixed for the process the first time anything reads
//! or sets them: [`set`] before any read stores its value, the same value again is accepted, and a
//! different value afterwards (a second, different `set`, or a `set` after an instrument already read
//! the default) is refused by name, so no instrument ever runs half a process on and half off.

use std::path::PathBuf;
use std::sync::OnceLock;

/// What the Apple instruments do in this process. `Default` is every instrument off.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct AppleDiagnostics {
    /// **`apple-profile[=GB/s]`**: every dispatch of a batch is its own command buffer and its device
    /// span is summed by kernel (`device::profile_report`). `None` is off, `Some(None)` on, and
    /// `Some(Some(peak))` on with the device's read peak in GB/s, which ranks the table by the
    /// milliseconds a kernel spends above what its largest read would take at that rate.
    pub profile: Option<Option<f64>>,
    /// **`apple-segments`**: every batch is cut into a command buffer at each buffer barrier, so each command buffer is
    /// one segment of the pass as it serves (the dispatches that run beside one another, then the drain), and its device
    /// span is summed by the segment's kernels (`device::segments_report`, printed every 128 batches). The segments keep
    /// their concurrency; the gaps between the command buffers are not in the sums. Not beside `apple-profile`.
    pub segments: bool,
    /// **`apple-graph-profile`**: a tensor graph's device time by kernel (each kernel's dispatches run
    /// together in command buffers of their own, repeated until the device holds its clock) and the
    /// host's side of the run (prepare, encode, wait).
    pub graph_profile: bool,
    /// **`stage-times`**: the hybrid engine cuts each pass's command buffer at every stage and prints
    /// the device time of each; a streamed pass prints each round's cut and stage-in instead (blocks, bytes, wall
    /// time: `crate::kv_stream::encode_layer`).
    pub stage_times: bool,
    /// **`dump-features=<dir>`**: the hybrid engine captures, in `f32`, the residual after each of the
    /// DSpine drafter's target layers (`crate::feature_dump::DSPINE_TARGET_LAYERS`) in every pass of
    /// its serving seats, and writes each request, pass by pass, into the first free `<dir>/<n>` in
    /// the dump format of the CPU DSpine oracle (`tenta-reference --example dspine-acceptance`).
    pub dump_features: Option<PathBuf>,
    /// **`step-clock`**: every completed command buffer is clocked (its device span, the device's idle time since the
    /// one before, the sum of its command buffers' own spans, the host time from opening it to its commit and from the
    /// previous one's return to opening it), and
    /// the means of every 128 are printed (`tenta apple step-clock ...`): the split of a decode step between the device,
    /// the gaps and the host.
    pub step_clock: bool,
    /// **`apple-keep-warm`**: the keep-warm (`crate::keep_warm`) and the residency set say when they start, and the
    /// keep-warm when it starts ticking and when it rests. Reports only; both run without it.
    pub keep_warm: bool,
}

#[cfg(all(
    feature = "apple-gpu",
    any(target_os = "macos", target_os = "ios"),
    target_arch = "aarch64"
))]
/// One completed command buffer, as `step-clock` clocks it (seconds; device times on the device clock).
pub(crate) struct CommandClock {
    pub(crate) first_start: f64,
    pub(crate) end: f64,
    pub(crate) buffers: usize,
    /// The sum of its command buffers' own device spans (the span less the gaps between them).
    pub(crate) busy: f64,
    pub(crate) encode: f64,
    pub(crate) wait: f64,
    pub(crate) opened: std::time::Instant,
    pub(crate) returned: std::time::Instant,
}

#[cfg(all(
    feature = "apple-gpu",
    any(target_os = "macos", target_os = "ios"),
    target_arch = "aarch64"
))]
#[derive(Default)]
struct ClockSums {
    previous_end: Option<f64>,
    previous_return: Option<std::time::Instant>,
    count: usize,
    span: f64,
    device_idle: f64,
    encode: f64,
    wait: f64,
    host_between: f64,
    buffers: usize,
    busy: f64,
}

#[cfg(all(
    feature = "apple-gpu",
    any(target_os = "macos", target_os = "ios"),
    target_arch = "aarch64"
))]
static CLOCK: std::sync::Mutex<Option<ClockSums>> = std::sync::Mutex::new(None);

#[cfg(all(
    feature = "apple-gpu",
    any(target_os = "macos", target_os = "ios"),
    target_arch = "aarch64"
))]
/// `step-clock`'s account of one command buffer: summed, and the means of every 128 printed on stderr.
pub(crate) fn clock_command(clock: &CommandClock) {
    let Ok(mut held) = CLOCK.lock() else {
        return;
    };
    let sums = held.get_or_insert_with(ClockSums::default);
    let idle = sums.previous_end.map_or(0.0, |previous| {
        (clock.first_start - previous).clamp(0.0, 0.5)
    });
    let between = sums.previous_return.map_or(0.0, |previous| {
        clock
            .opened
            .saturating_duration_since(previous)
            .as_secs_f64()
            .min(0.5)
    });
    sums.previous_end = Some(clock.end);
    sums.previous_return = Some(clock.returned);
    sums.count += 1;
    sums.span += clock.end - clock.first_start;
    sums.device_idle += idle;
    sums.encode += clock.encode;
    sums.wait += clock.wait;
    sums.host_between += between;
    sums.buffers += clock.buffers;
    sums.busy += clock.busy;
    if sums.count == 128 {
        let n = sums.count as f64;
        eprintln!(
            "tenta apple step-clock commands={} device_span_ms={:.3} buffers_busy_ms={:.3} device_idle_before_ms={:.3} host_open_to_commit_ms={:.3} commit_to_return_ms={:.3} host_return_to_next_open_ms={:.3} buffers_a_command={:.2}",
            sums.count,
            sums.span / n * 1e3,
            sums.busy / n * 1e3,
            sums.device_idle / n * 1e3,
            sums.encode / n * 1e3,
            sums.wait / n * 1e3,
            sums.host_between / n * 1e3,
            sums.buffers as f64 / n
        );
        let (previous_end, previous_return) = (sums.previous_end, sums.previous_return);
        *sums = ClockSums {
            previous_end,
            previous_return,
            ..ClockSums::default()
        };
    }
}

static CELL: OnceLock<AppleDiagnostics> = OnceLock::new();

/// Switches the Apple instruments for this process; see the module's rule of the one cell.
///
/// # Errors
///
/// A value different from the one already fixed (by an earlier `set` or by an instrument's read of
/// the default), named.
pub fn set(diagnostics: AppleDiagnostics) -> Result<(), String> {
    let held = CELL.get_or_init(|| diagnostics.clone());
    if *held == diagnostics {
        Ok(())
    } else {
        Err(format!(
            "the Apple GPU diagnostics are already fixed for this process as {held:?}; {diagnostics:?} is refused"
        ))
    }
}

/// The instruments of this process (every one off when nothing called [`set`] first).
pub fn get() -> &'static AppleDiagnostics {
    CELL.get_or_init(AppleDiagnostics::default)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **One value a process**: the first `set` fixes it, the same again is accepted, a different one
    /// is refused and changes nothing.
    ///
    /// **Mutation.** Let a second, different `set` overwrite the cell: the last assertion fails.
    #[test]
    fn the_instruments_are_fixed_once_a_process() {
        // The cell is process-wide; other unit tests in this crate read it, so the value fixed here is
        // whatever was fixed first, and the rule is checked against that.
        let fixed = get().clone();
        assert_eq!(set(fixed.clone()), Ok(()));
        let other = AppleDiagnostics {
            stage_times: !fixed.stage_times,
            ..fixed.clone()
        };
        assert!(set(other).is_err());
        assert_eq!(*get(), fixed);
    }
}
