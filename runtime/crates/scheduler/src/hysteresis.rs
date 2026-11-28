// =============================================================================
// File: hysteresis.rs
// Description: Chapter 24's hysteresis, at the level chapter 23.1 puts it: epochs, not submits.
// Example: match hysteresis.observe(tick, reading)? { HysteresisVerdict::ChangeEpoch => .. }
// =============================================================================

//! Chapter 24 ends with one sentence: *a plan change requires hysteresis, to avoid oscillating
//! between CPU, GPU and NPU under load.* Chapter 23.1 says where it applies: at the level of
//! epochs.
//!
//! There are two mechanisms here and they stop two different oscillations.
//!
//! **A band, not a threshold.** A single threshold with telemetry sitting on it produces a change
//! per reading. The entry and exit thresholds are separate and the exit is strictly below the
//! entry, so a reading has to travel the width of the band before the answer changes.
//!
//! **A minimum interval, counted in ticks the caller supplies.** Nothing here reads a clock: a tick
//! is a number the caller hands in, monotonic, and one that goes backwards is a refusal. A
//! scheduler that read a clock inside its own decision would decide differently on a replay of the
//! same telemetry.

use crate::cost::LoadShare;
use crate::error::{SchedulerRefusal, SchedulerResult};
use std::fmt;

/// A monotonic logical tick.
///
/// Not a duration and not an instant: the window is counted in whatever unit the caller advances,
/// and the only property this type needs is that it does not go backwards.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Tick(u64);

impl Tick {
    #[must_use]
    pub const fn new(value: u64) -> Self {
        Self(value)
    }

    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }
}

impl fmt::Display for Tick {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "tick {}", self.0)
    }
}

/// What the hysteresis says about one reading.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HysteresisVerdict {
    /// Nothing changes.
    Hold,
    /// The reading has left the band and the interval has elapsed: the epoch protocol may run.
    ChangeEpoch,
}

/// The band and the interval a plan change has to clear.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EpochHysteresis {
    enter: LoadShare,
    exit: LoadShare,
    window: u64,
    engaged: bool,
    last_change: Option<u64>,
    last_tick: Option<u64>,
    changes: u64,
}

impl EpochHysteresis {
    /// Declares the band, refusing an exit that is not below the entry and a window of no ticks.
    ///
    /// Equal thresholds are one threshold, and one threshold is the oscillation the band exists to
    /// stop — so it is a refusal rather than a degenerate configuration.
    pub fn band(enter: LoadShare, exit: LoadShare, window: u64) -> SchedulerResult<Self> {
        if exit >= enter {
            return Err(SchedulerRefusal::HysteresisBandIsNotABand {
                enter: enter.get(),
                exit: exit.get(),
            });
        }
        if window == 0 {
            return Err(SchedulerRefusal::EpochChangeSuppressed {
                since_ticks: 0,
                window_ticks: 0,
            });
        }
        Ok(Self {
            enter,
            exit,
            window,
            engaged: false,
            last_change: None,
            last_tick: None,
            changes: 0,
        })
    }

    /// How many epoch changes this hysteresis has admitted. The oscillation test counts these.
    #[must_use]
    pub const fn changes(&self) -> u64 {
        self.changes
    }

    /// Whether the band is currently engaged — the reading has been above the entry threshold and
    /// has not come back below the exit one.
    #[must_use]
    pub const fn engaged(&self) -> bool {
        self.engaged
    }

    /// Takes one reading, refusing a tick that goes backwards.
    ///
    /// The answer is `ChangeEpoch` only when the reading crosses the far side of the band *and* the
    /// window since the last admitted change has elapsed. Everything else is `Hold`, including a
    /// reading that sits inside the band forever.
    pub fn observe(
        &mut self,
        tick: Tick,
        reading: LoadShare,
    ) -> SchedulerResult<HysteresisVerdict> {
        if let Some(last) = self.last_tick
            && tick.get() < last
        {
            return Err(SchedulerRefusal::TickWentBackwards {
                observed: tick.get(),
                current: last,
            });
        }
        self.last_tick = Some(tick.get());

        let crosses = if self.engaged {
            reading <= self.exit
        } else {
            reading >= self.enter
        };
        if !crosses {
            return Ok(HysteresisVerdict::Hold);
        }
        if let Some(last_change) = self.last_change {
            let since = tick.get().saturating_sub(last_change);
            if since < self.window {
                return Ok(HysteresisVerdict::Hold);
            }
        }
        self.engaged = !self.engaged;
        self.last_change = Some(tick.get());
        self.changes = self.changes.saturating_add(1);
        Ok(HysteresisVerdict::ChangeEpoch)
    }

    /// Why a change was suppressed, for a report that has to say what constrained the decision.
    ///
    /// It answers only for a tick that would otherwise have been admitted; a reading inside the
    /// band was not suppressed by the interval, it simply did not cross.
    pub fn suppression_at(&self, tick: Tick) -> SchedulerResult<()> {
        let Some(last_change) = self.last_change else {
            return Ok(());
        };
        let since = tick.get().saturating_sub(last_change);
        if since < self.window {
            return Err(SchedulerRefusal::EpochChangeSuppressed {
                since_ticks: since,
                window_ticks: self.window,
            });
        }
        Ok(())
    }
}
