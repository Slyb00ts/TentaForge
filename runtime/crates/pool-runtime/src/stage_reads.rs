// =============================================================================
// File: stage_reads.rs
// Description: What a staged pass reads the key/value disk tier with, on every device: the reader of one load's slice of a staged seat's blocks into a set of the device's staging memory, and the count of where staged passes spent their time with its one stderr line.
// Example: let reads = StageReads::over(&deep, places, sets)?.ok_or("no tier")?; reads.load(layer, [keys, values], &runs)?;
// =============================================================================

//! **A staged request's reads of the tier, every device's** (decision 8 of ADR-0069's amendment
//! of 2026-11-23, `decisions/ADR-0069-amendment-2026-11-23-disk-below-the-host-store.md`).
//!
//! One request whose own window passes the device and its host store keeps its oldest blocks on
//! the disk tier while it steps. A pass reads them a *load* at a time (AMD: an attention layer;
//! NVIDIA: a layer's round of its rings) into staging memory the device then reads or copies
//! from, and there are [`STAGE_SETS`] sets of that memory, so the next load's slice is read
//! while the device still works on the one before.
//!
//! **What is shared**: the read itself ([`StageReads`], over the tier queue's own hands,
//! `crate::host_copy::WindowReader`), the thread that reads a pass's loads ahead of the device
//! ([`read_ahead`]) and the instrument ([`StageTook`], one line format on every backend).
//! **What a backend supplies**: the sets' memory and where each lies, which two arenas a load
//! reads (its own arena order), the runs (its plan), and the order of a set's read against
//! whatever reads that set ([`StageOrder`], its signals).
//!
//! **The order** ([`read_ahead`], AMD's `kv_stage::stage_layers` until 2026-11-24, moved here for
//! NVIDIA's ring): one host thread a pass reads load `L`'s slice into set `L % 2` and says it
//! ready; it reads load `L + 2` only after the device said it no longer reads load `L`'s set, so
//! a set the device still reads is never written, and the first two loads are read at once. The
//! device gates its work on a load by that load's ready word and never waits on the host for
//! anything else; the thread that encodes the pass waits on nothing of the tier's.

use crate::deep_queue::DeepQueue;
use crate::host_copy::{HostCopyDevice, HostPlaces, WindowReader};
use crate::stream_plan::StagedRun;
use crate::{ArenaId, DeviceAddr, PoolRefusal};
use std::io;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

/// **Sets of staging memory**: two, so the next load's slice is read while one is in use.
pub const STAGE_SETS: usize = 2;

/// **What reads one load's slice of a staged seat's blocks into a staging set**: the tier's
/// reader over the queue's hands, the sets' memory and where each set holds each side. A value
/// of its own, so the thread that reads holds nothing of the engine.
#[derive(Clone)]
pub struct StageReads {
    reader: WindowReader,
    places: Arc<dyn HostPlaces>,
    /// Set by set, the first byte of a load's first arena (the keys) and of its second.
    sets: [[DeviceAddr; 2]; STAGE_SETS],
}

impl std::fmt::Debug for StageReads {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("StageReads")
            .field("sets", &self.sets)
            .finish_non_exhaustive()
    }
}

impl StageReads {
    /// **The reads of `deep`'s tier into `sets`**, which `places` holds (and owns: the read
    /// runs on the queue's hands, see [`crate::deep_queue::DeepSide::places`]). `None` for a
    /// queue over no tier.
    ///
    /// # Errors
    /// A queue that was given up (the pool manager's fault by name, [`PoolRefusal::Fault`]: the
    /// request that needs it ends, nothing is fenced).
    pub fn over<R: HostCopyDevice>(
        deep: &DeepQueue<R>,
        places: Arc<dyn HostPlaces>,
        sets: [[DeviceAddr; 2]; STAGE_SETS],
    ) -> Result<Option<Self>, R::Error> {
        if deep.is_lost() {
            return Err(R::pool_refusal(PoolRefusal::Fault {
                detail: "the key/value disk tier's copy queue was given up: a staged seat reads \
                         nothing from it any more"
                    .to_owned(),
            }));
        }
        Ok(deep.window_reader().map(|reader| Self {
            reader,
            places,
            sets,
        }))
    }

    /// **Reads load `load`'s slice of `runs`** (blocks of the tier and the staging slots they
    /// take) into set `load % STAGE_SETS`: `arenas[0]`'s blocks to the set's first place, then
    /// `arenas[1]`'s to its second.
    ///
    /// # Errors
    /// The reader's refusal (an arena the tier does not hold, a block never written or that
    /// does not open, a run past the set's memory, the file's refusal). What was read by then
    /// stays read: the set is the caller's to give up.
    pub fn load(&self, load: usize, arenas: [ArenaId; 2], runs: &[StagedRun]) -> io::Result<()> {
        let [keys, values] = arenas;
        let [first, second] = self
            .sets
            .get(load % STAGE_SETS)
            .copied()
            .ok_or_else(|| io::Error::other("stage_reads: a load of no staging set"))?;
        self.reader.read(keys, runs, first, &self.places)?;
        self.reader.read(values, runs, second, &self.places)
    }
}

/// **The order of a staging set's read against the device's work on that set**: a device's
/// signals, which the reading thread ([`read_ahead`]) calls and nothing else of the device.
pub trait StageOrder {
    /// **Waits until the device no longer reads the set load `load`'s slice lies in** (the work
    /// that read it handed the set over), so the set may be written again; it returns at once
    /// when `abandon` is set (a device that polls a word takes [`wait_polled`]). **It never
    /// blocks past an abandoned pass**: the work that would hand the set over may have failed, and
    /// the pass's thread joins this one, so a device whose wait blocks bounds it and reads
    /// `abandon` between the bounds.
    fn wait_consumed(&self, load: usize, abandon: &AtomicBool);

    /// **Load `load`'s gate is open**: its slice is in its set, or (a read that failed, a pass
    /// abandoned: [`read_ahead`] then opens every load's) never will be, and the work the device
    /// queued behind it runs and retires. Opening a gate twice is harmless.
    fn ready(&self, load: usize);
}

/// **Waits for `done` by polling it, until `abandon` is set**: a short spin, then short sleeps
/// (a segment of a pass computes for milliseconds).
pub fn wait_polled(done: impl Fn() -> bool, abandon: &AtomicBool) {
    let mut spins = 0_u32;
    while !done() && !abandon.load(Ordering::Acquire) {
        if spins < 2_000 {
            spins += 1;
            std::hint::spin_loop();
        } else {
            std::thread::sleep(Duration::from_micros(50));
        }
    }
}

/// **The tier's reads of one staged pass, on a thread of their own** (the module's order): load
/// by load of `loads`, its slice of the runs `runs` names for it (AMD: the staged seat's whole
/// span at every layer; NVIDIA: a ring round's part of it, so a load may read none) read into set
/// `load % 2` from the two arenas `arenas` names for it and its gate opened; a load past the
/// first two waits for the device to hand over the set of the load two before. `abandon` ends it
/// at its next wait (the pass's submission failed).
///
/// Answers the time in the tier's reads and the time waited for the device ([`StageTook`]'s
/// `read` and `gate`).
///
/// # Errors
/// A read the tier refuses, an arena a load does not name, or a pass abandoned: every load's
/// gate is opened first, so what the device queued runs and retires (its rows as unknown as a
/// failed pass's).
pub fn read_ahead<'runs, O: StageOrder + ?Sized>(
    reads: &StageReads,
    runs: impl Fn(usize) -> &'runs [StagedRun],
    loads: usize,
    arenas: impl Fn(usize) -> io::Result<[ArenaId; 2]>,
    order: &O,
    abandon: &AtomicBool,
) -> io::Result<(Duration, Duration)> {
    let (mut read, mut gated) = (Duration::ZERO, Duration::ZERO);
    let open_gates = |error: io::Error| {
        for load in 0..loads {
            order.ready(load);
        }
        Err(error)
    };
    for load in 0..loads {
        if let Some(read_before) = load.checked_sub(STAGE_SETS) {
            let waited = Instant::now();
            order.wait_consumed(read_before, abandon);
            gated += waited.elapsed();
        }
        if abandon.load(Ordering::Acquire) {
            return open_gates(io::Error::other(
                "a staged pass abandoned at its submission",
            ));
        }
        let reading = Instant::now();
        let slice = arenas(load).and_then(|arenas| reads.load(load, arenas, runs(load)));
        read += reading.elapsed();
        if let Err(error) = slice {
            return open_gates(io::Error::new(
                error.kind(),
                format!("load {load}'s slice of the key/value disk tier: {error}"),
            ));
        }
        order.ready(load);
    }
    Ok((read, gated))
}

/// **The loads of a staged pass whose work names the pool row each step of it reads**
/// (`reads[index]`, `None` for a step that reads no row): a step continues a load where its row is
/// the latest load's or the one's before it (its set is still that load's: only the next load takes
/// it), and begins a new load of its row elsewhere. So a row a pass reads again apart (Gemma 4's
/// full layers, four to a row of the 12B, read six layers apart) is read from the tier again, a
/// load each time, and every load's readers lie before the first reader of the load two after it.
/// Answers each step's load and each load's row.
#[must_use]
pub fn loads_of_rows(reads: &[Option<usize>]) -> (Vec<Option<usize>>, Vec<usize>) {
    let mut rows: Vec<usize> = Vec::new();
    let loads = reads
        .iter()
        .map(|read| {
            let row = (*read)?;
            let held = rows.len().saturating_sub(STAGE_SETS)..rows.len();
            Some(
                match held.rev().find(|&load| rows.get(load) == Some(&row)) {
                    Some(load) => load,
                    None => {
                        rows.push(row);
                        rows.len() - 1
                    }
                },
            )
        })
        .collect();
    (loads, rows)
}

/// **The staging set each of `rows` pool rows takes, for a pass that reads them in the order
/// `reads`** ([`loads_of_rows`]): load `L` is read into set `L % STAGE_SETS`, so a row's every load
/// must fall in one set, the set the device names the row's staged blocks in. A row the order
/// never reads takes set `row % STAGE_SETS`. `None` where a row's loads fall in two sets (the
/// order cannot be staged) or a read names a row past `rows`.
#[must_use]
pub fn stage_sets_of_rows(reads: &[usize], rows: usize) -> Option<Vec<usize>> {
    let mut sets: Vec<Option<usize>> = vec![None; rows];
    let (loads, rows_of) = loads_of_rows(&reads.iter().copied().map(Some).collect::<Vec<_>>());
    debug_assert_eq!(loads.len(), reads.len());
    for (load, row) in rows_of.iter().enumerate() {
        let set = load % STAGE_SETS;
        match sets.get_mut(*row)? {
            Some(taken) if *taken != set => return None,
            slot => *slot = Some(set),
        }
    }
    Some(
        sets.into_iter()
            .enumerate()
            .map(|(row, set)| set.unwrap_or(row % STAGE_SETS))
            .collect(),
    )
}

/// How many staged passes one `kv_stage` line sums.
pub const STAGE_LINE_EVERY: u64 = 16;

/// **Where staged passes spent their time** (the `kv_stage` line): the passes, the tier's
/// blocks they read (a block once a pass), the reading thread's time in the tier's reads and
/// its time waiting for a set to be free (the device still working on the set), and the passes'
/// whole time from the first work queued to the last retired.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StageTook {
    pub passes: u64,
    pub blocks: u64,
    pub read: Duration,
    pub gate: Duration,
    pub wall: Duration,
}

impl StageTook {
    /// **Counts one staged pass** over `runs`, and answers the line to write to stderr every
    /// [`STAGE_LINE_EVERY`] passes: the sums so far, under `backend`'s name. One format on every
    /// backend, so one script reads them all.
    pub fn pass(
        &mut self,
        backend: &str,
        runs: &[StagedRun],
        read: Duration,
        gate: Duration,
        wall: Duration,
    ) -> Option<String> {
        self.passes += 1;
        self.blocks += runs.iter().map(|run| u64::from(run.count)).sum::<u64>();
        self.read += read;
        self.gate += gate;
        self.wall += wall;
        self.passes.is_multiple_of(STAGE_LINE_EVERY).then(|| {
            format!(
                "{backend} kv_stage passes={} tier_blocks_read={} read_ms={:.1} \
                 consumed_wait_ms={:.1} pass_ms={:.1}",
                self.passes,
                self.blocks,
                self.read.as_secs_f64() * 1e3,
                self.gate.as_secs_f64() * 1e3,
                self.wall.as_secs_f64() * 1e3,
            )
        })
    }
}

#[cfg(test)]
#[path = "stage_reads_tests.rs"]
mod stage_reads_tests;
