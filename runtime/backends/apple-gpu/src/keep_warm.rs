// =============================================================================
// File: keep_warm.rs
// Description: The Apple GPU kept out of its idle state between requests: one trivial command buffer every half
//              second while the device rests, for five minutes after its last real work.
// Example: let warm = keep_warm::of(&identity); let _busy = warm.begin(); /* encode, commit, wait */
// =============================================================================
//! **Why.** Apple silicon parks the GPU after about a second without work, and the first command buffer afterwards
//! starts 176 to 190 ms after its commit (`evidence/TF-P02-140/apple-qwen4-prompt-pass-kernels-20261212.md`, the rest
//! table): every rested request paid it in its time to first token. oMLX runs one trivial kernel every 0.5 s for 300 s
//! after a request (`omlx/engine_pool.py` `_touch_gpu`, `_gpu_keep_warm_loop`); this is the same rule. A tick alone did
//! not hold the rested first token here; with every buffer in the device's residency set
//! (`crate::ffi::MtlResidencySet`) it does (`evidence/TF-P02-140/apple-gpu-keep-warm-20261212.md`).
//!
//! **How.** One [`KeepWarm`] a device (`registryID`) for the process, whatever number of times the host opens it. Every
//! batch of real work holds a [`Busy`] from once its command buffer opened until its last one completed, and every
//! opening of the device a [`DeviceOpening`]; the keep-warm thread ticks only while an opening is alive and no batch is held,
//! [`TICK_INTERVAL`] after the last work or tick ended, and rests (no timer, no tick) once [`IDLE_WINDOW`] passed since the
//! last real work ended or the last opening closed, until real work ends again. A tick is decided under the clock and
//! run after it is released, so a batch that begins in between runs beside one empty command buffer on another queue:
//! harmless, the tick's dispatch does nothing. The schedule is the pure
//! [`next`], host-tested; a tick requests the residency set's residency again and runs one empty dispatch on a queue of
//! the thread's own, the set attached to it, so the set stands while the device rests (a tick on a queue without the
//! set, or the set alone, left the rested first token where it was). It changes no bit of any answer.
//! `tenta --diagnostics apple-keep-warm` prints when the thread starts ticking and when it rests (diagnostic).
// The schedule is compiled and host-tested everywhere; only a Metal build runs it.
#![cfg_attr(
    not(all(
        feature = "apple-gpu",
        any(target_os = "macos", target_os = "ios"),
        target_arch = "aarch64"
    )),
    allow(dead_code)
)]

use std::time::{Duration, Instant};

/// How long the device may rest before a tick: oMLX's `gpu_keep_warm_interval` default, under the second the GPU
/// parks after.
pub(crate) const TICK_INTERVAL: Duration = Duration::from_millis(500);

/// How long after the last real work the device is kept warm: oMLX's `_GPU_KEEP_WARM_IDLE_WINDOW_S`, so an idle machine
/// still reaches its idle power state.
pub(crate) const IDLE_WINDOW: Duration = Duration::from_secs(300);

/// The schedule's two durations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Timing {
    pub(crate) interval: Duration,
    pub(crate) window: Duration,
}

/// The serving schedule.
pub(crate) const TIMING: Timing = Timing {
    interval: TICK_INTERVAL,
    window: IDLE_WINDOW,
};

/// What the keep-warm thread does next.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Next {
    /// Run one tick now.
    Touch,
    /// Sleep this long (or until woken) and ask again.
    Wait(Duration),
    /// Sleep until real work ends: work is in flight, none ran yet, or the window passed.
    Rest,
}

/// **The keep-warm schedule**: `devices` openings of the device alive, `open` batches of real work in flight, the last
/// work or tick ended at `last_end`, the last real work at `last_real_end` (`None`: none yet). A tick is due
/// [`Timing::interval`] after the later of the two ends, only while an opening is alive and inside [`Timing::window`] of
/// the last real work.
pub(crate) fn next(
    timing: Timing,
    now: Instant,
    devices: usize,
    open: usize,
    last_end: Option<Instant>,
    last_real_end: Option<Instant>,
) -> Next {
    let Some(real) = last_real_end else {
        return Next::Rest;
    };
    if devices == 0 || open > 0 || now.saturating_duration_since(real) >= timing.window {
        return Next::Rest;
    }
    let since = now.saturating_duration_since(last_end.map_or(real, |end| end.max(real)));
    match timing.interval.checked_sub(since) {
        Some(left) if !left.is_zero() => Next::Wait(left),
        _ => Next::Touch,
    }
}

#[cfg(all(
    feature = "apple-gpu",
    any(target_os = "macos", target_os = "ios"),
    target_arch = "aarch64"
))]
pub(crate) use device_side::{Busy, DeviceOpening, KeepWarm, of};

#[cfg(all(
    feature = "apple-gpu",
    any(target_os = "macos", target_os = "ios"),
    target_arch = "aarch64"
))]
mod device_side {
    use super::{Next, TIMING, next};
    use crate::ffi;
    use std::sync::{Arc, Condvar, Mutex, PoisonError};
    use std::time::Instant;

    /// The tick's kernel: one thread that does nothing; the command buffer it rides is what keeps the device awake.
    const TICK_SOURCE: &str =
        "kernel void tenta_keep_warm(uint i [[thread_position_in_grid]]) {}\n";

    /// What the thread and the batches share.
    #[derive(Default)]
    struct Clock {
        devices: usize,
        open: usize,
        last_end: Option<Instant>,
        last_real_end: Option<Instant>,
    }

    /// **One device's keep-warm** (see the module): its clock and the thread that reads it.
    pub(crate) struct KeepWarm {
        clock: Mutex<Clock>,
        woken: Condvar,
    }

    /// **Real work in flight on the device**: held from before a batch's command buffer opens until its last command
    /// buffer completed; its drop is the end of real work the schedule counts from.
    pub(crate) struct Busy(Arc<KeepWarm>);

    /// **An opening of the device alive** (a `MetalDevice`): the keep-warm ticks only while one is.
    pub(crate) struct DeviceOpening(Arc<KeepWarm>);

    impl KeepWarm {
        fn clock(&self) -> std::sync::MutexGuard<'_, Clock> {
            self.clock.lock().unwrap_or_else(PoisonError::into_inner)
        }

        /// Real work begins on the device.
        pub(crate) fn begin(self: &Arc<Self>) -> Busy {
            self.clock().open += 1;
            Busy(Arc::clone(self))
        }

        /// An opening of the device begins.
        pub(crate) fn open(self: &Arc<Self>) -> DeviceOpening {
            self.clock().devices += 1;
            DeviceOpening(Arc::clone(self))
        }
    }

    impl Drop for DeviceOpening {
        fn drop(&mut self) {
            let mut clock = self.0.clock();
            clock.devices = clock.devices.saturating_sub(1);
            drop(clock);
            self.0.woken.notify_one();
        }
    }

    impl Drop for Busy {
        fn drop(&mut self) {
            let mut clock = self.0.clock();
            clock.open = clock.open.saturating_sub(1);
            clock.last_real_end = Some(Instant::now());
            drop(clock);
            self.0.woken.notify_one();
        }
    }

    /// Every device's keep-warm in the process, by `registryID`.
    static DEVICES: Mutex<Vec<(u64, Arc<KeepWarm>)>> = Mutex::new(Vec::new());

    /// **The keep-warm of the device `registry_id`**, its thread started at the first call; `None` where the thread or
    /// its tick could not be made (the device then rests as it did).
    pub(crate) fn of(
        registry_id: u64,
        residency: Option<&Arc<ffi::MtlResidencySet>>,
    ) -> Option<Arc<KeepWarm>> {
        let mut devices = DEVICES.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some((_, warm)) = devices.iter().find(|(id, _)| *id == registry_id) {
            return Some(Arc::clone(warm));
        }
        let device = ffi::MtlDevice::system_default()?;
        if device.registry_id() != registry_id {
            return None;
        }
        let queue = device.new_queue()?;
        let residency = residency
            .filter(|set| queue.add_residency_set(set))
            .cloned();
        let library = device.new_library(TICK_SOURCE, None).ok()?;
        let function = library.function("tenta_keep_warm")?;
        let (pipeline, _) = device.new_pipeline(&function).ok()?;
        drop(function);
        let warm = Arc::new(KeepWarm {
            clock: Mutex::new(Clock::default()),
            woken: Condvar::new(),
        });
        let thread_warm = Arc::clone(&warm);
        std::thread::Builder::new()
            .name("tenta-apple-keep-warm".to_owned())
            .spawn(move || run(&thread_warm, &queue, &pipeline, residency.as_deref()))
            .ok()?;
        if crate::diagnostics::get().keep_warm {
            eprintln!(
                "tenta apple keep-warm on interval_ms={} window_s={} (--diagnostics apple-keep-warm)",
                TIMING.interval.as_millis(),
                TIMING.window.as_secs()
            );
        }
        devices.push((registry_id, Arc::clone(&warm)));
        Some(warm)
    }

    /// The thread: ticks as [`next`] says, for the process's life.
    fn run(
        warm: &KeepWarm,
        queue: &ffi::MtlQueue,
        pipeline: &ffi::MtlPipeline,
        residency: Option<&ffi::MtlResidencySet>,
    ) {
        let report = crate::diagnostics::get().keep_warm;
        let one = ffi::MtlSize {
            width: 1,
            height: 1,
            depth: 1,
        };
        let mut ticks: u64 = 0;
        let mut ticking = false;
        let mut clock = warm.clock();
        loop {
            match next(
                TIMING,
                Instant::now(),
                clock.devices,
                clock.open,
                clock.last_end,
                clock.last_real_end,
            ) {
                Next::Rest => {
                    if ticking && report {
                        eprintln!("tenta apple keep-warm rests ticks={ticks}");
                    }
                    ticking = false;
                    clock = warm
                        .woken
                        .wait(clock)
                        .unwrap_or_else(PoisonError::into_inner);
                }
                Next::Wait(left) => {
                    clock = warm
                        .woken
                        .wait_timeout(clock, left)
                        .unwrap_or_else(PoisonError::into_inner)
                        .0;
                }
                Next::Touch => {
                    drop(clock);
                    if let Some(set) = residency {
                        set.request_residency();
                    }
                    let ran = queue.run(&[ffi::Encoded {
                        pipeline,
                        arguments: Vec::new(),
                        used: Vec::new(),
                        threadgroups: one,
                        grid: None,
                        threads_per_threadgroup: one,
                    }]);
                    ticks += 1;
                    if !ticking && report {
                        eprintln!("tenta apple keep-warm ticks ticks={ticks}");
                    }
                    ticking = true;
                    clock = warm.clock();
                    clock.last_end = Some(Instant::now());
                    if let Err(error) = ran {
                        // a device that refuses an empty command buffer is lost; the serving path reports it
                        if report {
                            eprintln!("tenta apple keep-warm stopped: {error}");
                        }
                        return;
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const T: Timing = Timing {
        interval: Duration::from_millis(500),
        window: Duration::from_secs(300),
    };

    fn at(base: Instant, ms: u64) -> Instant {
        base + Duration::from_millis(ms)
    }

    /// **Nothing ticks before the first real work, with no opening of the device alive, while work is in flight, or past
    /// the window.**
    ///
    /// **Mutation.** Drop the `open > 0` arm: the in-flight assertion answers `Touch`.
    #[test]
    fn it_rests_before_work_while_busy_and_past_the_window() {
        let base = Instant::now();
        assert_eq!(next(T, at(base, 10_000), 1, 0, None, None), Next::Rest);
        assert_eq!(
            next(T, at(base, 1_000), 0, 0, Some(base), Some(base)),
            Next::Rest,
            "no opening of the device alive"
        );
        assert_eq!(
            next(T, at(base, 10_000), 1, 1, Some(base), Some(base)),
            Next::Rest
        );
        assert_eq!(
            next(
                T,
                at(base, 300_000),
                1,
                0,
                Some(at(base, 299_900)),
                Some(base)
            ),
            Next::Rest
        );
        assert_eq!(
            next(
                T,
                at(base, 299_999),
                1,
                0,
                Some(at(base, 299_000)),
                Some(base)
            ),
            Next::Touch
        );
    }

    /// **A tick is due an interval after the later of the last tick and the last real work.**
    ///
    /// **Mutation.** Count from `last_end` alone: the second assertion (a tick older than the real work) answers `Touch`.
    #[test]
    fn a_tick_is_due_an_interval_after_the_last_end() {
        let base = Instant::now();
        assert_eq!(
            next(T, at(base, 200), 1, 0, None, Some(base)),
            Next::Wait(Duration::from_millis(300))
        );
        assert_eq!(
            next(
                T,
                at(base, 1_200),
                1,
                0,
                Some(at(base, 100)),
                Some(at(base, 1_000))
            ),
            Next::Wait(Duration::from_millis(300))
        );
        assert_eq!(
            next(T, at(base, 1_600), 1, 0, Some(at(base, 1_100)), Some(base)),
            Next::Touch
        );
        assert_eq!(next(T, at(base, 500), 1, 0, None, Some(base)), Next::Touch);
    }
}
