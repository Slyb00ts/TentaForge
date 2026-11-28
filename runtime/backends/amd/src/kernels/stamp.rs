// =============================================================================
// File: stamp.rs
// Description: Diagnostic device-side timing of a pass (TF-P02-095 S16, `--diagnostics gpu-stamps`): a stamp
//              program before every dispatch that waits for the ones before it, so each group of
//              dispatches is priced on the device's own clock without a submission of its own.
// Example: tenta serve --diagnostics gpu-stamps ..., or tp-hybrid-pass-cost MODEL.gguf stamps
// =============================================================================

//! **What a stamp measures.** A dispatch that keeps its barrier waits for every packet before it to
//! retire. A stamp published in front of it waits for the same, reads the 100 MHz real-time counter
//! and stores it, so the difference between two stamps is the time from the end of one group of
//! dispatches to the end of the next: the group's own run, its launch, and its drain. Dispatches
//! that do not keep their barrier run beside the one before them and are priced with it. A gate
//! that holds a tensor-parallel segment behind the other card is priced as `gate`.
//!
//! The answers are the ordinary ones; each stamp adds one small dispatch to the pass, which is the
//! diagnostic's own cost and is reported with the totals.

use crate::memory::{MemoryBuffer, MemoryKind};
use crate::submit::NativeContext;
use std::collections::BTreeMap;
use std::io;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Stamps a runner holds between two harvests: more than a pass of 256 tokens publishes.
pub(crate) const CAPACITY: usize = 1 << 15;
/// Bytes of one stamp's argument block: the stamps' address and its slot.
const ARGUMENT_BYTES: usize = 16;
/// Ticks of the real-time counter in a second.
const TICKS_PER_SECOND: f64 = 100e6;

static RUNNERS: AtomicUsize = AtomicUsize::new(0);
/// Bumped by [`restart`]: a runner whose totals were taken before the bump drops them at its next
/// harvest (TF-P02-127), so a diagnostic prices only what it ran after its set-up.
static EPOCH: AtomicUsize = AtomicUsize::new(0);

/// **Drops every runner's totals at its next harvest** (TF-P02-127, diagnostic): a pricing example
/// calls it once after its prompts are written, so the report is the priced passes' alone. Stamps
/// already taken but not yet harvested are dropped with them, and so is a runner's first harvest
/// after the call; a runner's harvest count starts again.
pub fn restart() {
    EPOCH.fetch_add(1, Ordering::Relaxed);
}

/// Whether every runner stamps its passes (`--diagnostics gpu-stamps`, `diagnostics::gpu_stamps`).
pub(crate) fn requested() -> bool {
    crate::diagnostics::gpu_stamps_on()
}

/// Whether a label carries the grid as well as the program (`--diagnostics timing-grid`).
fn by_grid() -> bool {
    crate::diagnostics::timing_grid_on()
}

/// Harvests a timeline prints (`--diagnostics gpu-timeline=<harvest>`, TF-P02-095 S22).
const TIMELINE_HARVESTS: u64 = 6;

/// **The first harvest whose every stamp is printed in order** (`--diagnostics gpu-timeline=<harvest>`,
/// with `gpu-stamps`, TF-P02-095 S22): the device's own sequence of intervals.
fn timeline_from() -> Option<u64> {
    crate::diagnostics::gpu_timeline_from()
}

/// One runner's stamps: the clock values the device writes, the argument blocks it reads, and what
/// each interval between two stamps carried.
pub(crate) struct Stamps {
    id: usize,
    times: MemoryBuffer,
    arguments: MemoryBuffer,
    next: usize,
    labels: Vec<String>,
    pending: Vec<String>,
    totals: BTreeMap<String, (u64, u64)>,
    harvests: u64,
    epoch: usize,
}

impl Stamps {
    pub(crate) fn open(context: &NativeContext) -> io::Result<Self> {
        let mut times =
            MemoryBuffer::allocate(context, (CAPACITY * 8) as u64, MemoryKind::HostData)?;
        times.zero()?;
        let mut arguments = MemoryBuffer::allocate(
            context,
            (CAPACITY * ARGUMENT_BYTES) as u64,
            MemoryKind::HostData,
        )?;
        let mut blocks = vec![0u8; CAPACITY * ARGUMENT_BYTES];
        for (slot, block) in blocks
            .as_chunks_mut::<ARGUMENT_BYTES>()
            .0
            .iter_mut()
            .enumerate()
        {
            block[0..8].copy_from_slice(&times.va().to_le_bytes());
            block[8..12].copy_from_slice(&(slot as u32).to_le_bytes());
        }
        arguments.write(0, &blocks)?;
        Ok(Self {
            id: RUNNERS.fetch_add(1, Ordering::Relaxed),
            times,
            arguments,
            next: 0,
            labels: Vec::new(),
            pending: Vec::new(),
            totals: BTreeMap::new(),
            harvests: 0,
            epoch: EPOCH.load(Ordering::Relaxed),
        })
    }

    /// Stamps this runner can still publish before a harvest.
    pub(crate) const fn room(&self) -> usize {
        CAPACITY - self.next
    }

    /// Notes a dispatch published since the last stamp.
    pub(crate) fn note(&mut self, name: String, workgroups: u32) {
        self.pending.push(if by_grid() {
            format!("{name}/wg{workgroups}")
        } else {
            name
        });
    }

    /// Notes a gate published since the last stamp.
    pub(crate) fn note_gate(&mut self) {
        self.pending.push("gate".to_owned());
    }

    /// **The argument block of the next stamp**, naming what was published since the last one, or
    /// `None` when the runner holds as many as it can before a harvest.
    pub(crate) fn take(&mut self) -> Option<u64> {
        if self.next >= CAPACITY {
            self.pending.clear();
            return None;
        }
        let mut names = std::mem::take(&mut self.pending);
        names.dedup();
        self.labels.push(names.join("+"));
        let at = self.arguments.va() + (self.next * ARGUMENT_BYTES) as u64;
        self.next += 1;
        Some(at)
    }

    /// **Reads the stamps of everything that has completed** and adds each interval to its label's
    /// total; the first interval of a harvest has nothing before it and is dropped.
    pub(crate) fn harvest(&mut self) -> io::Result<()> {
        if self.next == 0 {
            return Ok(());
        }
        let epoch = EPOCH.load(Ordering::Relaxed);
        if epoch != self.epoch {
            // restarted: what this runner holds is the set-up's, not the priced passes'
            self.epoch = epoch;
            self.totals.clear();
            self.harvests = 0;
            self.next = 0;
            self.labels.clear();
            self.pending.clear();
            return Ok(());
        }
        let mut bytes = vec![0u8; self.next * 8];
        self.times.read(0, &mut bytes)?;
        let values: Vec<u64> = bytes
            .as_chunks::<8>()
            .0
            .iter()
            .map(|word| u64::from_le_bytes(*word))
            .collect();
        if let Some(first) = timeline_from()
            && self.harvests >= first
            && self.harvests < first + TIMELINE_HARVESTS
        {
            // the device's own sequence of intervals for a few harvests (S22 diagnostic)
            for (index, value) in values.iter().enumerate() {
                eprintln!(
                    "tenta gpu_timeline runner={} harvest={} tick={value} label={}",
                    self.id, self.harvests, self.labels[index]
                );
            }
        }
        for index in 1..values.len() {
            let delta = values[index].saturating_sub(values[index - 1]);
            let entry = self
                .totals
                .entry(self.labels[index].clone())
                .or_insert((0, 0));
            entry.0 += 1;
            entry.1 += delta;
        }
        self.harvests += 1;
        self.next = 0;
        self.labels.clear();
        self.pending.clear();
        // a process that never drops its runners (a server) still reports, every 200 harvests
        if self.harvests.is_multiple_of(200) {
            self.report();
        }
        Ok(())
    }

    /// **Prints every label's total so far and starts the totals again** (a profile a phase).
    pub(crate) fn report_and_clear(&mut self) {
        self.report();
        self.totals.clear();
        self.harvests = 0;
    }

    /// Prints every label's total so far, the largest first.
    fn report(&self) {
        let total: u64 = self.totals.values().map(|(_, ticks)| ticks).sum();
        if total == 0 {
            return;
        }
        let mut rows: Vec<_> = self.totals.iter().collect();
        rows.sort_by_key(|row| std::cmp::Reverse(row.1.1));
        eprintln!(
            "tenta gpu_stamps runner={} harvests={} total_ms={:.1}",
            self.id,
            self.harvests,
            total as f64 / TICKS_PER_SECOND * 1e3
        );
        for (label, (count, ticks)) in rows {
            eprintln!(
                "tenta gpu_stamp runner={} label={label} intervals={count} ms={:.2} share={:.1}%",
                self.id,
                *ticks as f64 / TICKS_PER_SECOND * 1e3,
                100.0 * *ticks as f64 / total as f64
            );
        }
    }
}

impl Drop for Stamps {
    fn drop(&mut self) {
        self.report();
    }
}
