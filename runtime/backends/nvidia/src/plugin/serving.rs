// One draft pass serves up to eight seats (the others' anchors are predicted from the target's last choices and
// their proposals kept for when they ask), so it reads the drafter and the head once a round; past
// DRAFT_SEAT_LIMIT live seats a round needs several passes and drafting loses to plain batching (16 clients:
// 94 against 105 tok/s), so the drafter proposes nothing.
// =============================================================================
// File: serving.rs
// Description: The step side of ABI groups 4, 15 and 16 on the NVIDIA engine: an executable bound to
//              its (model, workspace) pair, a batched decode over named seats, a `TFS2` prefill
//              chunk, the seat words over `seats::NvidiaSeatPool`, the serving-support words and the
//              prefix words that answer a miss. Logic only: the C tables call it through the
//              executor.
// Example: let mut served = ServedModel::new(engine, &shape, &limits)?;
//          let logits = served.decode_batched(&steps, &mut presence, output_bytes)?;
// =============================================================================

//! **The AMD and Apple backends' rules, on this engine.** Everything a step can be refused for is
//! decided before the first seat moves: the executable is bound to the pair the seat names; each
//! step names a seat of the workspace once; it starts at position zero or where its seat stands
//! (the engine folds every position into a recurrent state, so a seat never rewinds and never
//! skips); its positions lie inside the window and the pool can hold their blocks beside every
//! other seat's promise; its tokens lie inside the vocabulary; and a decode carries at most the
//! engine's rows. A step from zero zeroes the seat's state first (`Engine::reset_slot`).
//!
//! **Every prefix word answers a miss**: no prefix store is kept, so a park lands nothing, an
//! unpark finds nothing and the serving core prefills. A miss is an answer, not a refusal.
//!
//! **A failed engine call leaves the seats it named where nothing can say**: they are recorded as
//! holding nothing, so their next step must start at zero, and the refusal crosses as a lost
//! device (`NvidiaRefusal::Driver`).

// Wired into the C tables by the executor in a later slice; the tests exercise every item.
#![cfg_attr(not(test), allow(dead_code))]

pub(crate) mod chunk_run;
mod prefill;
pub(crate) mod speech_patches;
pub(crate) use encode::NvidiaEncodeRequest;
pub(crate) use prefill::PrefillChunkIn;
pub(crate) use speech::NvidiaSpeechRegion;
pub(crate) mod chained;
mod encode;
pub(crate) mod flight;
mod images;
mod park;
mod pass_scratch;
mod pool_views;
mod seat_image;
mod speech;
mod transfer;
mod transfer_async;
mod verify;
pub(crate) use pool_views::ServedPoolDevice;
pub(crate) use verify::RunIn;

use std::collections::BTreeMap;
use std::time::Instant;

use crate::engine::pool_device::pool_refusal;
use crate::engine::{
    Engine, EngineError, EngineLimits, EngineShape, PassImages, SpeculativeRun, StepRow,
};
use crate::plugin::error::{AfterEffect, NvidiaHandleKind, NvidiaRefusal, NvidiaResult};
use crate::plugin::seats::NvidiaSeatPool;
use pool_views::room_constants;
use tenta_device::plugin::repr::{
    BatchedStepRepr, GreedyPickRepr, PlacementReportRepr, PrefixHoldingRepr, PrefixShareRepr,
    STEP_PAYLOAD_HEADER_BYTES, STEP_PAYLOAD_MAGIC, STEP_PAYLOAD_SEAT_HEADER_BYTES,
    STEP_PAYLOAD_SEAT_MAGIC, STEP_PAYLOAD_SEAT_OFFSET, STEP_PAYLOAD_SEAT_RESERVED_OFFSET,
    SampledPickRepr, SamplingParamsRepr, SeatAcquireRepr, SeatCapacityRepr, SeatReservationRepr,
    SeatSupplyRepr, SnapshotStoreRepr, WorkspacePolicyRepr,
};
use tenta_execution_artifact::DFlashShape;

/// **An asynchronous snapshot copy in flight** ([`StepEngine::snapshot_slot_async`]): the event one card recorded
/// after its copies, or a tensor group's, one event a rank.
pub(crate) enum SnapshotCopy {
    Card(crate::driver::Event),
    Group(crate::tp::GroupSnapshotCopy),
}

impl SnapshotCopy {
    /// Waits until the whole page is written.
    ///
    /// # Errors
    /// A copy that failed; a group's copy that failed or ran out of its budget on a rank fences the group, named.
    pub(crate) fn wait(&self) -> Result<(), EngineError> {
        match self {
            Self::Card(event) => event
                .synchronize()
                .map_err(|error| EngineError(format!("snapshot copy: {error}"))),
            Self::Group(copy) => copy.wait(),
        }
    }

    /// Whether the copy has completed, without waiting (a failed copy is not: [`Self::wait`] answers it).
    pub(crate) fn is_complete(&self) -> bool {
        match self {
            Self::Card(event) => event
                .wait_within(std::time::Duration::ZERO)
                .is_ok_and(|done| done),
            Self::Group(copy) => copy.is_complete(),
        }
    }
}

/// **An origin an engine of one lane takes**: zero, since it reads every table row from its first entry.
///
/// # Errors
/// Any other origin.
pub(crate) fn one_lane_origin(origin: u32) -> Result<(), EngineError> {
    if origin == 0 {
        Ok(())
    } else {
        Err(EngineError(
            "an engine of one lane reads every table row from its first entry".into(),
        ))
    }
}

/// **Writes lane rows to `engine`**, each row and, on a pool of ring lanes (`ringed`), the entry it begins at: a pool of
/// one lane writes its seat's row alone (origin zero, which the engine takes as it always read). A refusal names the call
/// that refused.
///
/// # Errors
/// The engine's refusal of a row or an origin, with its call's name.
pub(crate) fn write_lane_rows<E: StepEngine>(
    engine: &mut E,
    rows: &[crate::plugin::seats::LaneRow],
    ringed: bool,
) -> Result<(), (&'static str, EngineError)> {
    for lane in rows {
        engine
            .set_table_row(lane.region, &lane.row)
            .map_err(|error| ("engine-set-table-row", error))?;
        if ringed {
            engine
                .write_lane_origin(lane.region, lane.origin)
                .map_err(|error| ("engine-write-lane-origin", error))?;
        }
    }
    Ok(())
}

/// A decode batch admitted: the engine's rows and, per step, `(seat, positions it reaches)`.
type AdmittedDecode = (Vec<StepRow>, Vec<(usize, usize)>);

/// What the step logic asks of the engine: [`Engine`]'s own four calls, so the tests run the same
/// logic over a host fake.
/// **One wide prompt pass of a chunk run** ([`StepEngine::step_wide_run`]): its rows, its pieces and whether no row of it is
/// read.
#[derive(Clone, Copy, Debug)]
pub(crate) struct WidePass<'a> {
    pub(crate) rows: &'a [StepRow],
    pub(crate) pieces: &'a [usize],
    pub(crate) headless: bool,
}

pub(crate) trait StepEngine {
    /// Writes seat `slot`'s block-table row.
    ///
    /// # Errors
    /// A slot or a row outside the engine's limits, or a driver refusal.
    fn set_table_row(&mut self, slot: usize, row: &[u32]) -> Result<(), EngineError>;
    /// **Writes the entry table region `region`'s row begins at** (a ring lane's dropped blocks, ADR-0069 amendment of
    /// 2026-12-05): an engine whose pool is one lane reads every row from its first entry, so it takes zero alone.
    ///
    /// # Errors
    /// A region outside the engine's lanes, or an origin an engine of one lane does not read.
    fn write_lane_origin(&mut self, _region: usize, origin: u32) -> Result<(), EngineError> {
        one_lane_origin(origin)
    }
    /// **The lanes the engine's pool is laid out by** (Gemma 4's program's), `None` for a pool of one lane: the seat
    /// pool cuts a seat's regions by them ([`ServedModel::new`], `NvidiaSeatPool::in_lanes`).
    fn kv_lanes(&self) -> Option<&tenta_pool_runtime::KvLanes> {
        None
    }
    /// **The positions a block of the engine's table holds** (its seat pool's block): the card's sixteen, or a group cut
    /// in sequence slices' `16 · s` (ADR-0049 amendment of 2026-12-12), each rank caching its own sixteen rows of a table
    /// block, as `slots::table_block_positions` counts the group's pool on the host.
    fn table_block_positions(&self) -> usize {
        crate::engine::CUDA_POOL_BLOCK_POSITIONS as usize
    }
    /// **The most rows one verify call takes on this engine** (ABI 84, `verify_call_rows`), before the served model's
    /// pass bounds it: the ABI's default, [`crate::engine::VERIFY_PASS_ROWS`], unless an engine runs a wider verify pass
    /// whose rows are each its plain step's bits.
    fn verify_call_rows(&self) -> usize {
        crate::engine::VERIFY_PASS_ROWS
    }
    /// **The card bytes one stored block keeps on the card and the store slots one map of them covers** (ADR-0069
    /// amendment of 2026-12-13, `tenta_pool_runtime::StoredHold`): `None` for an engine whose stored blocks keep nothing.
    fn stored_lane_hold(&self) -> Option<(u64, usize, usize)> {
        None
    }
    /// **Maps the stored blocks' card parts of the store's first `slots` slots and lands those of the `extent` slots the
    /// store holds** (`tenta_pool_runtime::stored_lanes`, a card job numbered by `next_id`; `quiet`: the store holds
    /// nothing and no copy is in flight, so what lies past them is given back) and answers the bytes mapped for stored
    /// blocks.
    ///
    /// # Errors
    /// A driver refusal other than the room's, or the landing's enqueue.
    fn hold_store_lanes(
        &mut self,
        _slots: usize,
        _quiet: bool,
        _extent: usize,
        _next_id: &mut dyn FnMut() -> u64,
    ) -> Result<u64, EngineError> {
        Ok(0)
    }
    /// **Gives the stored blocks' card parts up** (a disk tier opened below the store): every stored block is read where
    /// it lies.
    ///
    /// # Errors
    /// A driver refusal.
    fn drop_store_lanes(&mut self) -> Result<(), EngineError> {
        Ok(())
    }
    /// **The pass scratch's bytes past the floor for each of `words`** (the coordinator's design of 2026-12-08): `None` for
    /// an engine whose step buffers are whole (no floor named at its build).
    fn pass_scratch_words(&self, _words: &[usize]) -> Option<tenta_pool_runtime::PassScratchWords> {
        None
    }
    /// **The rows one pass may carry now** (the pass scratch's mapped rows), `None` for an engine whose step buffers are
    /// whole: [`ServedModel`] cuts its passes to it.
    fn pass_scratch_rows(&self) -> Option<usize> {
        None
    }
    /// The pass scratch's bytes mapped past the floor now, a record of `P` beside the blocks (zero with none).
    fn pass_scratch_mapped(&self) -> u64 {
        0
    }
    /// **The widest prompt pass a chunk run's passes join into now** (ABI 72 group 48, the Stream engine's wide pass: the
    /// pass scratch's mapped rows), `None` for an engine that runs a run's chunks a pass each.
    fn wide_pass_rows(&self) -> Option<usize> {
        None
    }
    /// **A wide prompt pass** (ABI 72 group 48): one seat's consecutive prompt rows cut in `pieces` (each at most a pass
    /// of the floor), every piece's rows the bits of its own `step_prompt` pass; `headless` when no row is read, else the
    /// pass's last row is answered as `logits(rows.len() - 1)`.
    ///
    /// # Errors
    /// An engine without wide passes, or as [`Self::step`].
    fn step_wide(
        &mut self,
        _rows: &[StepRow],
        _pieces: &[usize],
        _headless: bool,
    ) -> Result<(), EngineError> {
        Err(EngineError("this engine runs no wide prompt pass".into()))
    }
    /// **Whether the engine runs a chunk run's wide passes in one call** ([`Self::step_wide_run`]) over its wide rows held
    /// for good (no pass scratch record taken for them): a span by layers, whose stages overlap the run's passes.
    fn runs_wide_runs(&self) -> bool {
        false
    }
    /// **A chunk run's wide passes in order**, each `(rows, pieces, headless)` as [`Self::step_wide`] takes it and every
    /// pass's rows the bits of its own [`Self::step_wide`]: by default those calls one after another.
    ///
    /// # Errors
    /// As [`Self::step_wide`]; the passes before the refused one ran.
    fn step_wide_run(&mut self, passes: &[WidePass<'_>]) -> Result<(), EngineError> {
        for pass in passes {
            self.step_wide(pass.rows, pass.pieces, pass.headless)?;
        }
        Ok(())
    }
    /// **Maps the pass scratch for passes of `rows` rows**, all or nothing; `false` where `P` or the card cannot back it.
    ///
    /// # Errors
    /// A driver refusal that is not for room.
    fn map_pass_scratch(&mut self, _rows: usize) -> Result<bool, EngineError> {
        Ok(true)
    }
    /// **Zeroes the pass scratch's rows past the floor** (a spare taken again).
    ///
    /// # Errors
    /// A driver refusal.
    fn zero_pass_scratch(&self) -> Result<(), EngineError> {
        Ok(())
    }
    /// **Unmaps the pass scratch back to the floor** after the card's work, answering the bytes given back to `P`.
    ///
    /// # Errors
    /// A driver refusal of the unmap's wait.
    fn unmap_pass_scratch(&mut self) -> Result<u64, EngineError> {
        Ok(0)
    }
    /// **The staging windows' bytes for a prompt reaching `reach` positions** of a store read in place, cut by `cut`
    /// (ADR-0069 amendment of 2026-12-09): zero for an engine that stages nothing.
    fn staging_windows_bytes(
        &self,
        _reach: usize,
        _cut: crate::engine::staged_reads::StagingCut,
    ) -> u64 {
        0
    }
    /// **The reach the staging windows of a prompt promised `promised` positions are mapped at for a word whose passes
    /// read through `through`** (`StagedWindows::reach_for`): the promise, but for a whole history's window.
    fn staging_windows_reach(&self, promised: usize, _through: usize) -> usize {
        promised
    }
    /// Whether the staging windows mapped now stage a prompt reaching `reach` positions, at most as finely cut as
    /// `cut`.
    fn staging_windows_hold(
        &self,
        _reach: usize,
        _cut: crate::engine::staged_reads::StagingCut,
    ) -> bool {
        true
    }
    /// The staging windows' bytes mapped now, a record of `P` beside the blocks (zero with none).
    fn staging_windows_mapped(&self) -> u64 {
        0
    }
    /// **Maps the staging windows for a prompt reaching `reach` positions**, cut by `cut`, all or nothing
    /// (windows mapped smaller given back first); `false` where `P` or the card cannot back them (the passes then
    /// read the store in place).
    ///
    /// # Errors
    /// A driver refusal that is not for room.
    fn map_staging_windows(
        &mut self,
        _reach: usize,
        _cut: crate::engine::staged_reads::StagingCut,
    ) -> Result<bool, EngineError> {
        Ok(false)
    }
    /// **Unmaps the staging windows** after the card's work, answering the bytes given back to `P`.
    ///
    /// # Errors
    /// A driver refusal of the unmap's wait.
    fn unmap_staging_windows(&mut self) -> Result<u64, EngineError> {
        Ok(0)
    }
    /// Zeroes seat `slot`'s recurrent state and convolution window.
    ///
    /// # Errors
    /// A slot outside the limits or a driver refusal.
    fn reset_slot(&self, slot: usize) -> Result<(), EngineError>;
    /// One step over `rows`, `per_seat` consecutive rows each.
    ///
    /// # Errors
    /// Rows outside the limits or a driver refusal.
    fn step(&mut self, rows: &[StepRow], per_seat: usize) -> Result<(), EngineError>;
    /// A prompt chunk of `per_seat` rows a seat (one included), `headless` when none of its rows is read: by default
    /// [`Self::step`] or [`Self::step_headless`]. An engine with a prompt-only precision (the half-probability
    /// attention) takes every prompt row through it, a chunk of one too, so a row's bits do not depend on the chunk's
    /// width.
    ///
    /// # Errors
    /// As [`Self::step`].
    fn step_prompt(
        &mut self,
        rows: &[StepRow],
        per_seat: usize,
        headless: bool,
    ) -> Result<(), EngineError> {
        if headless {
            self.step_headless(rows, per_seat)
        } else {
            self.step(rows, per_seat)
        }
    }
    /// [`Self::step`] for a prompt chunk none of whose rows is read: the pass may leave out the vocabulary head.
    ///
    /// # Errors
    /// As [`Self::step`].
    fn step_headless(&mut self, rows: &[StepRow], per_seat: usize) -> Result<(), EngineError> {
        self.step(rows, per_seat)
    }
    /// **Whether a prompt cut this engine holds walks `seat`** (ABI 80): its call goes on, the seat not prepared again.
    fn walks_a_cut(&self, _seat: usize) -> bool {
        false
    }
    /// **Whether the engine may stop a lone prompt pass at a layer's end** (ABI 80, [`Self::step_prompt_cut`]) over a
    /// pool of `ring_lanes` (a pool laid out by ring lanes, Gemma 4's): the `Stream` engine with no drafter on a pool of
    /// one lane, and the dense engine's Gemma 4 program on a pool that streams no host store; none by default.
    fn cuts_prompt_passes(&self, _ring_lanes: bool) -> bool {
        false
    }
    /// **One seat's prompt chunk under a cut budget** (ABI 80), in passes of `pass_rows` as the uncut road runs it:
    /// `true` where it stopped at a layer's end with nothing committed (the same call goes on from there), `false` where
    /// it ran to its end, its last pass's head read where not `headless`. By default the passes run whole.
    ///
    /// # Errors
    /// As [`Self::step`].
    fn step_prompt_cut(
        &mut self,
        rows: &[StepRow],
        pass_rows: usize,
        headless: bool,
        _budget: std::time::Duration,
    ) -> Result<bool, EngineError> {
        let passes = rows.len().div_ceil(pass_rows.max(1));
        for (at, pass) in rows.chunks(pass_rows.max(1)).enumerate() {
            self.step_prompt(pass, pass.len(), headless || at + 1 < passes)?;
        }
        Ok(false)
    }
    /// **A word that moves seat `slot` gives up the pass a cut left on it** (ABI 80): its next call runs from its first
    /// layer. Nothing on an engine whose cut is given up by its own seat words alone.
    fn drop_prompt_cut(&mut self, _slot: usize) {}
    /// Whether the engine can run runs of different lengths in one pass ([`Self::step_runs`]): a hybrid engine with
    /// no drafter attached (a drafter follows `step`'s rows only).
    fn mixed_pass(&self) -> bool {
        false
    }
    /// **The group origin of a recurrent model's prompt runs** (`Engine::admit_group_origin`): `firsts` are the first
    /// positions of a call's prompt chunks, each a multiple of `tenta_schedule::DELTA_GROUP_TOKENS` on an engine with
    /// a recurrence, refused by name otherwise. An engine without one admits every start.
    ///
    /// # Errors
    /// The first start off a group origin, named.
    fn admit_group_origin(&self, _firsts: &[u32]) -> Result<(), EngineError> {
        Ok(())
    }
    /// Passes over the drafter for the next prompt pass (ABI 48): see `Engine::set_pass_over`. An engine without a
    /// single-card drafter ignores it.
    fn pass_over_drafter(&mut self, _on: bool) {}
    /// **One pass over runs of any length**, every run folded in place (decode rows are runs of one token, a prompt
    /// chunk one of its length), the vocabulary head read for `head_rows` only; [`Self::logits`]`(j)` answers the
    /// `j`-th of them.
    ///
    /// # Errors
    /// An engine without mixed passes, or as [`Engine::step_runs`].
    fn step_runs(
        &mut self,
        _runs: &[crate::engine::MixedRun<'_>],
        _head_rows: &[u32],
    ) -> Result<(), EngineError> {
        Err("this engine runs no mixed pass".into())
    }
    /// The logits of row `row` of the last step.
    ///
    /// # Errors
    /// A row outside the limits or a driver refusal.
    fn logits(&self, row: usize) -> Result<Vec<f32>, EngineError>;
    /// The greedy pick of each of the first `rows` rows of the last decode step as the four words of
    /// `GreedyPickRepr`, chosen without the rows crossing; `None` for an engine that makes no pick on its card
    /// (the caller then scans the rows it read).
    ///
    /// # Errors
    /// A row outside the limits or a driver refusal.
    fn greedy_picks(&mut self, _rows: usize) -> Result<Option<Vec<[u32; 4]>>, EngineError> {
        Ok(None)
    }
    /// **A decode step (one row a seat) and the greedy picks of its rows**, one wait for both where the engine can;
    /// `None` for an engine that makes no pick on its card (the step has run, the caller reads its rows).
    ///
    /// # Errors
    /// As [`Self::step`] and [`Self::greedy_picks`].
    fn step_picks(&mut self, rows: &[StepRow]) -> Result<Option<Vec<[u32; 4]>>, EngineError> {
        self.step(rows, 1)?;
        self.greedy_picks(rows.len())
    }
    /// **The sampled pick of each listed row of the last step** (ABI 45 group 42), `(row, parameters)` each, as the four
    /// words of `SampledPickRepr`, drawn on the card without the rows crossing; `None` for an engine that draws none
    /// there (the caller then draws from the rows it read).
    ///
    /// # Errors
    /// A row outside the limits or a driver refusal.
    fn sampled_picks(
        &mut self,
        _picks: &[(u32, tenta_device::plugin::repr::SamplingParamsRepr)],
    ) -> Result<Option<Vec<[u32; 4]>>, EngineError> {
        Ok(None)
    }
    /// The logits of the listed rows (ascending) of the last decode step, row `wanted[j]` into `into[j]`; by default a
    /// row at a time through [`Self::logits`].
    ///
    /// # Errors
    /// A destination of another width, or what [`Self::logits`] refuses.
    fn logits_rows_into(
        &mut self,
        wanted: &[usize],
        into: &mut [&mut [f32]],
    ) -> Result<(), EngineError> {
        for (row, destination) in wanted.iter().zip(into.iter_mut()) {
            let logits = self.logits(*row)?;
            if logits.len() != destination.len() {
                return Err(EngineError(format!(
                    "a logits destination of {} for a row of {}",
                    destination.len(),
                    logits.len()
                )));
            }
            destination.copy_from_slice(&logits);
        }
        Ok(())
    }
    /// The logits of the first `into.len()` rows of the last decode step, row `j` into `into[j]` (one vocabulary
    /// wide each), bit for bit [`Self::logits`]`(j)`; by default a row at a time through it.
    ///
    /// # Errors
    /// A destination of another width, or what [`Self::logits`] refuses.
    fn logits_into(&mut self, into: &mut [&mut [f32]]) -> Result<(), EngineError> {
        for (row, destination) in into.iter_mut().enumerate() {
            let logits = self.logits(row)?;
            if logits.len() != destination.len() {
                return Err(EngineError(format!(
                    "a logits destination of {} for a row of {}",
                    destination.len(),
                    logits.len()
                )));
            }
            destination.copy_from_slice(&logits);
        }
        Ok(())
    }
    /// Whether the engine can leave a decode step on the card and answer it later ([`Self::step_submit`]): one card,
    /// no exchange and no drafter to follow the rows.
    fn defers_steps(&self) -> bool {
        false
    }
    /// **Starts a decode step (one row a seat) and returns without waiting** (ABI 36 group 35, ADR-0064): the
    /// launches and the copy of the rows queued on the engine's stream behind an event.
    /// [`Self::step_collect`] answers the rows, bit for bit what [`Self::step`] and [`Self::logits_into`] answer; no
    /// other call may use the engine in between.
    ///
    /// # Errors
    /// An engine that cannot defer a step, what [`Self::step`] refuses, or a driver refusal.
    fn step_submit(
        &mut self,
        _rows: &[StepRow],
    ) -> Result<crate::engine::CardStepFlight, EngineError> {
        Err(EngineError("this engine steps synchronously".into()))
    }
    /// Whether the step in `flight` has completed, without waiting.
    ///
    /// # Errors
    /// A driver refusal.
    fn step_done(&self, _flight: &crate::engine::CardStepFlight) -> Result<bool, EngineError> {
        Err(EngineError("this engine steps synchronously".into()))
    }
    /// Waits for the step in `flight` and writes its rows, row `j` into `into[j]`.
    ///
    /// # Errors
    /// A step that failed on the card, destinations that are not the step's rows, or a driver refusal.
    fn step_collect(
        &mut self,
        _flight: &crate::engine::CardStepFlight,
        _into: &mut [&mut [f32]],
    ) -> Result<(), EngineError> {
        Err(EngineError("this engine steps synchronously".into()))
    }
    /// Whether the engine can chain greedy decode steps (ABI 44 group 41): it leaves a step on the card and makes the
    /// greedy pick there.
    fn chain_supported(&self) -> bool {
        false
    }
    /// Whether queueing a decode step of these rows behind a step in flight would make the host wait for the card.
    fn chain_would_drain(&self, _rows: &[StepRow]) -> bool {
        true
    }
    /// **Starts a greedy decode step (one row a seat) and returns without waiting** (ABI 44 group 41): the rows
    /// written, `chain` (when there is one) copying the tokens of the rows that read the previous ticket's picks, the
    /// pick kernel into pick slot `slot`.
    ///
    /// # Errors
    /// An engine that cannot chain, what [`Self::step`] refuses, or a driver refusal.
    fn submit_greedy(
        &mut self,
        _rows: &[StepRow],
        _chain: Option<crate::engine::ChainPlan>,
        _slot: usize,
    ) -> Result<crate::engine::CardStepFlight, EngineError> {
        Err(EngineError("this engine cannot chain steps".into()))
    }
    /// Waits for the step of [`Self::submit_greedy`] and answers its pick records from pick slot `slot`.
    ///
    /// # Errors
    /// A step that failed on the card or a driver refusal.
    fn collect_greedy(
        &self,
        _flight: &crate::engine::CardStepFlight,
        _slot: usize,
    ) -> Result<Vec<[u32; 4]>, EngineError> {
        Err(EngineError("this engine cannot chain steps".into()))
    }
    /// Records ahead the decode-step graphs of every row count up to `rows` that a decode step would record on its
    /// first use, and answers the counts recorded; nothing (zero) for an engine that records none ahead.
    ///
    /// # Errors
    /// A driver refusal while recording.
    fn record_decode_graphs(&mut self, _rows: usize) -> Result<usize, EngineError> {
        Ok(0)
    }
    /// Whether the key/value pool holds E4M3 rows (the dense engine's E4M3 cache), else half precision.
    fn kv_e4m3(&self) -> bool {
        false
    }
    /// The bytes of one recurrent snapshot page of a seat.
    fn snapshot_page_bytes(&self) -> u64;
    /// Reads seat `slot`'s recurrent state and convolution window.
    ///
    /// # Errors
    /// A slot outside the limits or a driver refusal.
    fn snapshot_slot(&self, slot: usize) -> Result<Vec<u8>, EngineError>;
    /// Reads the bytes `offset..offset + window.len()` of the page [`Self::snapshot_slot`] answers straight from seat
    /// `slot`'s state into `window`, nothing staged (ABI 49 group 43): concatenated windows are that page byte for byte.
    ///
    /// # Errors
    /// A slot outside the limits, a window past the page or a driver refusal.
    fn snapshot_slot_window(
        &self,
        slot: usize,
        offset: usize,
        window: &mut [u8],
    ) -> Result<(), EngineError>;
    /// What allocates page-locked host pages the size of one snapshot page, for [`Self::snapshot_slot_async`];
    /// `None` where the engine has none to offer (it then copies synchronously), and always `None` for a page that
    /// carries a drafter's context.
    ///
    /// # Errors
    /// A page too large to address.
    fn snapshot_page_maker(&self) -> Result<Option<crate::driver::PinnedPageMaker>, EngineError> {
        Ok(None)
    }
    /// Starts [`Self::snapshot_slot`] into `into` without waiting and answers the copy in flight, or `None` when the
    /// engine copies only synchronously. The page is the state at this call whatever is queued after it.
    ///
    /// # Errors
    /// A slot outside the limits or a driver refusal; no copy is then left running.
    fn snapshot_slot_async(
        &self,
        _slot: usize,
        _into: &crate::driver::PinnedBuffer,
    ) -> Result<Option<SnapshotCopy>, EngineError> {
        Ok(None)
    }
    /// A device buffer the size of one snapshot page, for a **record** on the card ([`Self::snapshot_slot_record`]);
    /// `None` where the engine keeps no records (a tensor group, a page that carries a drafter's context).
    ///
    /// # Errors
    /// A driver refusal (out of memory included).
    fn snapshot_record_page(&self) -> Result<Option<crate::driver::DeviceBuffer>, EngineError> {
        Ok(None)
    }
    /// The bytes the card reports free now: what a refused record shrinks the budget to.
    ///
    /// # Errors
    /// A driver refusal.
    fn device_free_bytes(&self) -> Result<u64, EngineError> {
        Ok(0)
    }
    /// [`Self::snapshot_slot_async`] into a device record: device to device on the engine's stream, no host byte
    /// touched; `None` where the engine keeps no records.
    ///
    /// # Errors
    /// A slot outside the limits or a driver refusal; no copy is then left running.
    fn snapshot_slot_record(
        &self,
        _slot: usize,
        _into: &crate::driver::DeviceBuffer,
    ) -> Result<Option<SnapshotCopy>, EngineError> {
        Ok(None)
    }
    /// [`Self::restore_slot_async`] from a device record; `None` where the engine keeps no records.
    ///
    /// # Errors
    /// A slot outside the limits, a record of another size or a driver refusal; no copy is then left running.
    fn restore_slot_record(
        &self,
        _slot: usize,
        _from: &crate::driver::DeviceBuffer,
    ) -> Result<Option<SnapshotCopy>, EngineError> {
        Ok(None)
    }
    /// Whether the engine keeps the snapshot at each 256-row boundary inside the last prompt pass of a lone seat
    /// ([`Engine::interior_snapshots`]), so a host may ask a page at one of them.
    fn interior_snapshots(&self) -> bool {
        false
    }
    /// The rows from the start of the last prompt pass to absolute `position` when the engine still holds that
    /// boundary's page for seat `slot`; `None` is a miss.
    fn interior_rows(&self, _slot: usize, _position: u64) -> Option<u32> {
        None
    }
    /// Reads the page of the boundary `rows` into the last prompt pass of seat `slot` ([`Self::interior_rows`]).
    ///
    /// # Errors
    /// No such boundary, or a driver refusal.
    fn snapshot_interior(&self, _slot: usize, _rows: u32) -> Result<Vec<u8>, EngineError> {
        Err(EngineError("no snapshot inside a pass".into()))
    }
    /// [`Self::snapshot_interior`] into `into` without waiting, as [`Self::snapshot_slot_async`].
    ///
    /// # Errors
    /// No such boundary, or a driver refusal; no copy is then left running.
    fn snapshot_interior_async(
        &self,
        _slot: usize,
        _rows: u32,
        _into: &crate::driver::PinnedBuffer,
    ) -> Result<Option<SnapshotCopy>, EngineError> {
        Ok(None)
    }
    /// Writes a page `snapshot_slot` read into seat `slot`.
    ///
    /// # Errors
    /// A slot outside the limits, a page of another size or a driver refusal.
    fn restore_slot(&self, slot: usize, page: &[u8]) -> Result<(), EngineError>;
    /// Starts [`Self::restore_slot`] from the page-locked page `from` without waiting and answers the copy in flight,
    /// or `None` when the engine restores only synchronously. Every step queued after this call reads the restored
    /// state; `from` stays allocated and unwritten until the copy completes.
    ///
    /// # Errors
    /// A slot outside the limits, a page of another size or a driver refusal; no copy is then left running.
    fn restore_slot_async(
        &self,
        _slot: usize,
        _from: &crate::driver::PinnedBuffer,
    ) -> Result<Option<SnapshotCopy>, EngineError> {
        Ok(None)
    }
    /// Bytes of the drafter-context section appended to a snapshot page (zero without a drafter).
    fn context_bytes(&self) -> u64 {
        0
    }
    /// The most drafter positions the section of [`Self::context_bytes`] carries (zero without one): what bounds the
    /// drafter positions an image's header says its state part carries.
    fn context_positions(&self) -> u64 {
        0
    }
    /// Reads a seat's drafter context for a snapshot page.
    ///
    /// # Errors
    /// A driver refusal.
    fn context_export(&self, _slot: usize) -> Result<Vec<u8>, EngineError> {
        Ok(Vec::new())
    }
    /// The bytes `offset..offset + window.len()` of the section [`Self::context_export`] answers. There is no ranged
    /// reader of a drafter's context: the section is read whole (at most [`Self::context_bytes`]) and the window
    /// copied out of it.
    ///
    /// # Errors
    /// A window past the section, or what [`Self::context_export`] refuses.
    fn context_export_window(
        &self,
        slot: usize,
        offset: usize,
        window: &mut [u8],
    ) -> Result<(), EngineError> {
        let section = self.context_export(slot)?;
        let part = offset
            .checked_add(window.len())
            .and_then(|end| section.get(offset..end))
            .ok_or_else(|| EngineError("a window past the drafter's context".into()))?;
        window.copy_from_slice(part);
        Ok(())
    }
    /// The drafter context section as it stood at absolute `position` inside the seat's last prompt pass (a boundary
    /// [`Self::interior_rows`] answered); by default the live section, which is right where there is no drafter.
    ///
    /// # Errors
    /// A driver refusal.
    fn context_export_at(&self, slot: usize, _position: u64) -> Result<Vec<u8>, EngineError> {
        self.context_export(slot)
    }
    /// Writes a drafter context section into a seat; an empty section leaves the seat's context unknown.
    ///
    /// # Errors
    /// A section of another size or a driver refusal.
    fn context_import(&mut self, _slot: usize, _section: &[u8]) -> Result<(), EngineError> {
        Ok(())
    }
    /// **Group 51's facts** (`get_speech_patches`, ABI 87): `None` for a model that speaks no patches.
    fn speech_patches(&self) -> Option<tenta_device::plugin::repr::SpeechPatchesInfoRepr> {
        None
    }
    /// **A reference recording to its latent patches** (`encode_reference`), frame-major.
    fn encode_reference(&self, _samples: &[f32]) -> Result<Vec<f32>, EngineError> {
        Err(EngineError(
            "a reference encoder is not built for this engine".into(),
        ))
    }
    /// **Seat `slot`'s speech request** (group 51): its prompt's positions, the patches it spoke, its most patches and
    /// the patch it speaks next; `None` for a seat that holds none or stopped.
    fn speech_seat(&self, _slot: usize) -> Option<speech_patches::SpeechSeat> {
        None
    }
    /// **The prompts of one or more seats in one pass** (`prefill_speech`, `(seat, prompt)` in row order), each over the
    /// positions its row maps, each seat's state bit for bit its prompt's alone.
    fn prefill_speech(
        &mut self,
        _rows: &[(usize, &tenta_device::plugin::repr::SpeechPrefill)],
    ) -> Result<(), EngineError> {
        Err(EngineError(
            "a speech prompt is not built for this engine".into(),
        ))
    }
    /// **One call's rows** (`step_speech_rows`, `(seat, patch, noise)`), each answered alone: its samples and stop word
    /// (0 goes on, 1 stops, `SPEECH_STOP_NO_NUMBER` held no number and has no samples), or its own refusal.
    #[allow(clippy::type_complexity)]
    fn step_speech(
        &mut self,
        _rows: &[(usize, u32, &[f32])],
    ) -> Result<Vec<Result<(Vec<f32>, u32), EngineError>>, EngineError> {
        Err(EngineError(
            "a speech step is not built for this engine".into(),
        ))
    }
    /// What a seat of this model holds for a speech encoder's product (ABI 31 group 32); `None` for a model with no
    /// cross-attention.
    fn speech_region(&self) -> Option<NvidiaSpeechRegion> {
        None
    }
    /// Runs the speech encoder on one window (`bins` by `frames` values, bin-major) into the seat's cross region and
    /// answers the cross positions written.
    ///
    /// # Errors
    /// An engine with no speech encoder, a window of another shape, or a driver refusal (which leaves the seat with no
    /// cross region).
    fn encode_features(
        &mut self,
        _slot: usize,
        _bins: usize,
        _frames: usize,
        _values: &[f32],
    ) -> Result<usize, EngineError> {
        Err(EngineError(
            "a speech encoder is not built for this engine".into(),
        ))
    }
    /// Runs the image encoder on one window (`grid_w x grid_h` patches of the model's patch vector, patch-major, in
    /// merge-group order) and appends its rows to the seat's region; answers the rows appended.
    ///
    /// # Errors
    /// An engine with no image encoder, a window of another shape, or a driver refusal (which leaves the seat as it was).
    fn encode_image(
        &mut self,
        _slot: usize,
        _grid_w: usize,
        _grid_h: usize,
        _values: &[f32],
    ) -> Result<usize, EngineError> {
        Err(EngineError(
            "an image encoder is not built for this engine".into(),
        ))
    }
    /// The windows a seat's region of image rows holds, merged grid `(columns, rows)` each, in call order.
    fn region_windows(&self, _slot: usize) -> Vec<(u32, u32)> {
        Vec::new()
    }
    /// `count` rows of a seat's region from row `first`, half-precision bits.
    ///
    /// # Errors
    /// An engine with no region, a range past the rows held, or a driver refusal.
    fn region_read(
        &self,
        _slot: usize,
        _first: usize,
        _count: usize,
    ) -> Result<Vec<u16>, EngineError> {
        Err(EngineError("this engine holds no image rows".into()))
    }
    /// Whether the engine takes image rows and shifted rotary positions ([`Self::set_pass_images`]).
    fn supports_images(&self) -> bool {
        false
    }
    /// Loads what image passes need and allocates its buffers, at the attachment.
    ///
    /// # Errors
    /// An engine that takes none, or a driver refusal.
    fn prepare_images(&mut self) -> Result<(), EngineError> {
        Err(EngineError(
            "image rows are not built for this engine".into(),
        ))
    }
    /// Hands the next pass its rotary positions and image rows (`None` takes back what was handed over).
    ///
    /// # Errors
    /// An engine that takes none, rows that do not fit its pass, or a driver refusal.
    fn set_pass_images(&mut self, pass: Option<PassImages>) -> Result<(), EngineError> {
        match pass {
            None => Ok(()),
            Some(_) => Err(EngineError(
                "image rows are not built for this engine".into(),
            )),
        }
    }
    /// Whether the seat's region of image rows is drawn from the workspace's pool (a vision tower): its rows are mapped by the
    /// seat pool as windows arrive and taken back at `drop_cross`, and one block costs [`Self::pool_block_bytes`].
    fn region_pooled(&self) -> bool {
        false
    }
    /// The bytes one block of the seat pool costs where it is not a key/value pool (a tower's region rows) or where it is
    /// held more than once (a tensor group whose every rank caches a replicated key head: the ranks' blocks together);
    /// `None` for the engines whose pool is the shape's key/value pool.
    fn pool_block_bytes(&self) -> Option<u64> {
        None
    }
    /// The rows the seat's region of image rows holds; zero for an engine with none.
    fn region_rows(&self, _slot: usize) -> usize {
        0
    }
    /// Whether the seat holds a cross region.
    fn has_cross(&self, _slot: usize) -> bool {
        false
    }
    /// Releases the seat's cross region.
    ///
    /// # Errors
    /// A seat outside the engine's.
    fn drop_cross(&mut self, _slot: usize) -> Result<(), EngineError> {
        Ok(())
    }
    /// Gives the seat back whole (a release): by default what a cut to zero does.
    ///
    /// # Errors
    /// What [`Self::reset_slot`] refuses.
    fn release_slot(&mut self, slot: usize) -> Result<(), EngineError> {
        self.reset_slot(slot)
    }
    /// Takes seat `slot`'s recurrent state page now; an engine with no such state takes none.
    ///
    /// # Errors
    /// [`crate::engine::NO_STATE_PAGE`] when the pool holds no free page, [`crate::engine::NO_STATE_PAGE_ROOM`] when a free
    /// page cannot be mapped, or a driver refusal.
    fn acquire_state(&self, _slot: usize) -> Result<(), EngineError> {
        Ok(())
    }
    /// **Keeps the host's side rows for the next step word** (ABI 78, group 50): an engine whose step reads none refuses
    /// them (the stream engine alone reads them, its n-gram table's rows).
    ///
    /// # Errors
    /// An engine that reads no side rows, or rows of another shape than its table's.
    fn stage_side_rows(
        &mut self,
        _rows: tenta_device::plugin::repr::StepSideRows,
    ) -> Result<(), EngineError> {
        Err(EngineError("this model's step reads no side rows".into()))
    }
    /// **Whether this engine's steps read the host's side rows** (ABI 78: a routed-stream model's n-gram rows).
    fn reads_side_rows(&self) -> bool {
        false
    }
    /// **Whether a chained round of this engine may read its tokens from the round before** (ABI 79, `side-rows-behind`):
    /// its side rows land behind it by [`Self::stage_side_rows_behind`]. A side-reading engine that answers `false` is
    /// given every token.
    fn chains_behind(&self) -> bool {
        false
    }
    /// **Lets a round that waits for its side rows run on whatever its page holds** (its ticket is being abandoned: its
    /// answers are forgotten and its seats start again at zero), so nothing on the card waits for a stage that will never
    /// come. Nothing where no round waits. A model's chained tickets are its one executable's, so the round waiting is the
    /// abandoned ticket's.
    fn release_rows_behind(&mut self) {}

    /// **The side rows of the chained round waiting behind** (ABI 79): `keys` one a step of the round in its order (the
    /// shared book's, `None` for a step whose source pick was no token), `rows` the rows the host read for them (`None`
    /// for a round none of whose steps takes a row, `ChainedRounds::behind_takes_no_row`).
    ///
    /// # Errors
    /// No round waiting, keys or rows that are not its, or a driver refusal.
    fn stage_side_rows_behind(
        &mut self,
        _keys: &[Option<tenta_device::plugin::repr::SideRowKey>],
        _rows: Option<&tenta_device::plugin::repr::StepSideRows>,
    ) -> Result<(), EngineError> {
        Err(EngineError(
            "this engine stages no side rows behind a round".into(),
        ))
    }
    /// How many of `seats` would take a state page they do not hold yet.
    fn state_pages_missing(&self, _seats: &[usize]) -> usize {
        0
    }
    /// The state pages the pool holds free; unbounded for an engine with no such state.
    fn state_pages_free(&self) -> usize {
        usize::MAX
    }
    /// The free state pages with memory behind them (the one-budget mode: what seats without a page take with nothing more
    /// mapped); zero for an engine with no such state.
    fn state_pages_spare(&self) -> usize {
        0
    }
    /// The bytes one state page costs on this engine's card; zero for an engine with no such state.
    fn state_page_bytes(&self) -> u64 {
        0
    }
    /// **The bytes the seats `promised` names still want of `P` for their state pages** (see
    /// [`Engine::state_records_still_wanted`], the shared demand over the page table): by default the promised seats
    /// holding no page past the spare pages, times a page's bytes.
    fn state_records_still_wanted(&self, promised: &[usize]) -> u64 {
        (self
            .state_pages_missing(promised)
            .saturating_sub(self.state_pages_spare()) as u64)
            .saturating_mul(self.state_page_bytes())
    }
    /// The bytes the recurrent arenas hold mapped now, the records the seal allocated whole (a streamed pool's rings, tables
    /// and records) and the drafter's ring records mapped: the one-budget mode's records of `P` beside the blocks; zero in
    /// every other mode.
    fn one_budget_state_mapped(&self) -> u64 {
        0
    }
    /// **The bytes one drafter ring record takes** (the one-budget mode with a drafter attached; zero otherwise): what a
    /// drafting seat maps at its first follow and keeps.
    fn one_budget_ring_record(&self) -> u64 {
        0
    }
    /// **The grid a prompt may be cut on with the same bits**, zero where the engine states none: the seat capacity's
    /// `minimum_prefill_chunk` (the host pads an opening by it and rounds a live seat's reuse to it) and the effective
    /// plan's reuse grid (`prompt-pass`'s `parameters[1]`, ADR-0052 amendment), so a wider pass the host cuts promises and
    /// reuses on this grid.
    fn prompt_cut_grid(&self) -> u64 {
        0
    }
    /// The bytes one seat's shadow takes as a record of `P`: a verify lane's, or the page a cut prompt chunk walks its
    /// record in (zero where neither is a record, and in every mode but the one budget).
    fn one_budget_shadow_record(&self) -> u64 {
        0
    }
    /// The bytes one seat's ring of a drafter of `shape` would take as a record of `P` (zero outside the one budget).
    fn drafter_ring_record_bytes(&self, _shape: &DFlashShape) -> u64 {
        0
    }
    /// The pool blocks mapped now (the one-budget mode's frontier; zero in every other).
    fn pool_mapped_blocks(&self) -> usize {
        0
    }
    /// **This engine as the shared pool manager's device** (ADR-0069), `in_flight` what holds blocks now: the hybrid
    /// engine's pools on its card; none for an engine with no pool device (every word of it refused by name).
    fn pool_device(&mut self, _in_flight: tenta_pool_runtime::InFlight) -> ServedPoolDevice<'_> {
        ServedPoolDevice::None
    }
    /// **The card's transfer jobs lent for one group 44 word** (ADR-0069 step 3: the engine's one job table, its card,
    /// compute stream and resolve); `None` for an engine that moves no image asynchronously (a tensor group, an encoder,
    /// a tower, a speech model).
    fn card_transfer(&mut self) -> Option<crate::engine::transfer::CardLender<'_>> {
        None
    }
    /// **Which served models on the engine's card hold a step in flight** (the card's [`crate::driver::CardSteps`]),
    /// `None` for an engine whose word-end feed reaches no card's copy queue. Required, with no default: an engine that
    /// wraps others (`NvidiaResidentEngine`) left at a default would answer `None` for a card's engine, and the word-end
    /// feed would never see another model's step on its card.
    fn card_steps(&self) -> Option<&crate::driver::CardSteps>;
    /// **The pieces of the key/value part of `blocks`** a synchronous image word streams through the card's banks (every
    /// cached layer's keys, then its values: [`crate::engine::transfer::kv_pieces`] over the card's resolve).
    ///
    /// # Errors
    /// An engine whose card moves no image, or a block the card does not place.
    fn kv_pieces(
        &mut self,
        blocks: &[u32],
    ) -> std::io::Result<Vec<tenta_pool_runtime::transfer::ImagePiece>> {
        let (layers, kv) = (self.cached_layers(), self.kv_block_bytes());
        let lender = self
            .card_transfer()
            .ok_or_else(|| std::io::Error::other("this model's card moves no image"))?;
        crate::engine::transfer::kv_pieces(&lender.resolve, layers, kv, blocks)
    }
    /// **The card's stream through its staging banks lent for one word** (groups 30 and 43, the card's lender); `None`
    /// for an engine whose card moves no image.
    fn image_stream(&mut self) -> Option<Box<dyn crate::engine::transfer::LentBankStream + '_>> {
        self.card_transfer()
            .map(|lender| Box::new(lender) as Box<dyn crate::engine::transfer::LentBankStream + '_>)
    }
    /// **The card ranges of seat `slot`'s state page** in the snapshot page's order, `None` for a seat that holds no
    /// page or an engine with no recurrence.
    fn state_page_spots(&self, _slot: usize) -> Option<Vec<(u64, u64)>> {
        None
    }
    /// **The ranges of the page seat `slot` takes for an image written into it** (taken where it holds none).
    ///
    /// # Errors
    /// An engine with no recurrence, a slot outside the limits, or no page to take.
    fn take_state_page_spots(&self, _slot: usize) -> Result<Vec<(u64, u64)>, EngineError> {
        Err(EngineError("this engine keeps no state pages".into()))
    }
    /// **How the engine's pool is backed in extents of the one byte budget** (its extents over its card blocks, those its
    /// mapped frontier holds backed: [`Engine::pool_extents`]), `None` for an engine whose pool the shared manager does
    /// not back.
    fn pool_extents(&self) -> Option<tenta_cache::kv_extents::KvExtents> {
        None
    }
    /// **The bytes the pool holds mapped now** (the one-budget mode), blocks of `block_bytes`: the blocks below the
    /// frontier unless the engine reads its maps' granules, the scratch block a padded row writes included.
    fn pool_mapped_bytes(&self, block_bytes: u64) -> u64 {
        u64::try_from(self.pool_mapped_blocks())
            .unwrap_or(u64::MAX)
            .saturating_mul(block_bytes)
    }
    /// **Whether the engine maps its own pool on demand outside the shared pool manager's budget** (VoxCPM2: its seats'
    /// blocks mapped at their promise under the speech rule, ADR-0071 §4): the placement report then names what it has
    /// mapped and the records it holds, never the table's whole reach.
    fn maps_its_own_pool(&self) -> bool {
        false
    }
    /// The free memory the card's reports state now (`Card::reported_free`: on a card that shares the host's memory
    /// the first figure less what the backend holds, never the live host figure), `None` for an engine that does not
    /// read a card of its own.
    fn card_free_now(&self) -> Option<u64> {
        None
    }
    /// **Gives the recurrent pages above the highest one a seat holds back to the card** (the one-budget mode's
    /// [`Engine::trim_state_pages`]), answering the bytes; nothing in any other mode.
    ///
    /// # Errors
    /// A driver refusal.
    fn trim_state_pages(&self) -> NvidiaResult<usize> {
        Ok(0)
    }
    /// The granule slack the one-budget mode's arenas may hold past their blocks and pages; zero outside it.
    fn one_budget_fixed_slack(&self) -> u64 {
        0
    }
    /// **Why the engine's devices are lost** (a tensor group fenced by a rank that stopped), `None` while they run: every
    /// later word fails on the device, so a read of the seat's figures answers the loss too.
    fn lost(&self) -> Option<String> {
        None
    }
    /// The bytes of seat `slot`'s records of the one byte budget (its state page, its verify shadow, its drafter ring);
    /// zero in any other mode.
    fn seat_record_bytes(&self, slot: usize) -> u64 {
        let _ = slot;
        0
    }
    /// The bytes the next recurrent page's map takes, granules rounded (the one-budget mode; zero in any other).
    fn next_state_page_map_bytes(&self) -> u64 {
        0
    }
    /// How many of `seats` would take a verify shadow they do not hold yet (a verify run of more than one row holds one
    /// at its pass's end); zero for an engine whose verify takes no record of the one budget.
    fn verify_shadows_missing(&self, _seats: &[usize]) -> usize {
        0
    }
    /// **The bytes `seat`'s verify records add to what the seats `promised` names still want of `P`** (the shared
    /// `RecordDemand::verify_records_of`); zero for an engine whose verify takes no record of the one budget.
    fn state_verify_records_of(&self, _promised: &[usize], _seat: usize) -> u64 {
        0
    }
    /// **Notes whether `seat`'s request drafts** (the shared `SeatPool::store_promise_drafts`): an undrafted seat's verify
    /// records are not wanted. Nothing for an engine whose verify takes no record of the one budget.
    fn state_draft(&self, _seat: usize, _drafts: bool) {}
    /// **Whether `seat`'s request drafts** ([`Self::state_draft`]'s mark): an undrafted seat holds no verify shadow
    /// in the records `P` holds, so it verifies no run of more than one token. `true` for an engine that marks none.
    fn state_drafts(&self, _seat: usize) -> bool {
        true
    }
    /// **The bytes `takes` more records of the state arenas map before they are taken** (pages and verify shadows alike,
    /// each the lowest free one, granules rounded; the one-budget mode): by default `takes` times the next page's map.
    fn state_takes_map_bytes(&self, takes: usize) -> u64 {
        self.next_state_page_map_bytes()
            .saturating_mul(takes as u64)
    }
    /// **Charges the engine's maps to its card's ledger** under the device's one byte budget `p` (the memory plan's A12), and
    /// answers the account; `None` for an engine with no map of its own.
    ///
    /// # Errors
    /// The ledger holds another `P`, or has no room for what the engine holds mapped already.
    fn join_device_ledger(
        &mut self,
        _p: u64,
    ) -> NvidiaResult<Option<std::sync::Arc<tenta_cache::device_ledger::Account>>> {
        Ok(None)
    }
    /// The longest input [`Self::encode`] takes, in tokens; zero for an engine that does not encode.
    fn encode_window(&self) -> usize {
        0
    }
    /// **Cuts the longest input to what `bytes` of the model's pool hold** (the one budget's `p`, under the model's cap):
    /// an encoder that runs long inputs in passes over a region of its pool; nothing for any other engine.
    fn bound_encode_by_pool(&mut self, _bytes: u64) {}
    /// Whether [`Self::encode`] answers the first position's hidden row (`ENCODE_OUTPUT_FIRST_HIDDEN`, ABI 68): the
    /// post-norm encoder alone lays one out.
    fn encodes_first_position(&self) -> bool {
        false
    }
    /// Refuses an encode word's inputs the engine would refuse, before any work: the word answers the request's own fault
    /// `INVALID` instead of a failed engine.
    ///
    /// # Errors
    /// The reason, by name.
    fn admit_encode(&self, _inputs: &[(&[u32], u32, &[u32])]) -> Result<(), EngineError> {
        Ok(())
    }
    /// Encodes one whole input (ADR-0043): `output` 1 answers the last position's hidden state after the output norm,
    /// 2 its logits at `select`, 3 the mean over every position.
    ///
    /// # Errors
    /// An engine that does not encode, an empty or too long input, a token or id past the vocabulary, or a driver
    /// refusal.
    fn encode(
        &mut self,
        _tokens: &[u32],
        _output: u32,
        _select: &[u32],
    ) -> Result<Vec<f32>, EngineError> {
        Err(EngineError("encode is not built for this engine".into()))
    }
    /// Encodes several whole inputs `(tokens, output, select)` in order: the answers [`Self::encode`] gives each alone, an
    /// engine free to run inputs of one kind in a single pass.
    ///
    /// # Errors
    /// As [`Self::encode`].
    fn encode_many(
        &mut self,
        inputs: &[(&[u32], u32, &[u32])],
    ) -> Result<Vec<Vec<f32>>, EngineError> {
        inputs
            .iter()
            .map(|&(tokens, output, select)| self.encode(tokens, output, select))
            .collect()
    }
    /// Bytes of the key and value blocks of `blocks` pool blocks.
    fn kv_image_bytes(&self, blocks: usize) -> u64;
    /// **One pool block's key bytes and value bytes in one cached layer**, in the cache's encoding (E4M3 rows with
    /// their scales, or half precision): the figures a transfer image's header names, so an image of one encoding never
    /// meets a seat of the other. Zero for an engine that exports no blocks.
    fn kv_block_bytes(&self) -> (u64, u64) {
        (0, 0)
    }
    /// The cached (attention) layers whose blocks [`Self::export_blocks`] reads; zero for an engine that exports none.
    fn cached_layers(&self) -> usize {
        0
    }
    /// Reads the bytes `start..start + window.len()` of the image of the keys and values of pool blocks `blocks`
    /// into `window`, straight from the pools (nothing is staged).
    ///
    /// # Errors
    /// A window past the image, a block outside the pool or a driver refusal.
    fn export_blocks(
        &self,
        blocks: &[u32],
        start: usize,
        window: &mut [u8],
    ) -> Result<(), EngineError>;
    /// **Copies spilled card blocks into their host store slots**, `(card block, store id)` each, before any step writes a
    /// freed card block: a tensor group's ranks (see [`Engine::spill_blocks`]), which spill on their own road until the
    /// group map. An engine whose device copies its blocks ([`Self::spills_on_its_device`]) spills through the shared room
    /// road and refuses this by name.
    ///
    /// # Errors
    /// An engine that does not stream or spills through the shared road, or a driver refusal.
    fn spill_blocks(&mut self, moves: &[(u32, u32)]) -> Result<(), EngineError>;
    /// **Whether this engine's spills are its pool device's copies** (one card's engine that streams a store, hybrid or
    /// dense: the shared room road's spill); `false` for every engine that hands no device.
    fn spills_on_its_device(&self) -> bool {
        false
    }
    /// **Opens the key/value disk tier below this engine's host store** (ABI 66 role 21, `engine::deep_store`), `table`
    /// the pool's: `false` for an engine that opens none (every engine but one card's hybrid one streaming a store; a
    /// tensor group stays the counted exception and cuts no tier).
    ///
    /// # Errors
    /// The engine's refusal of the tier.
    fn open_disk_tier(
        &mut self,
        _table: &mut tenta_cache::BlockTable,
        _ask: &tenta_pool_runtime::deep_queue::DiskStoreAsk,
    ) -> Result<bool, EngineError> {
        Ok(false)
    }
    /// **What a seal opens this engine's store as the disk tier with** (one depth, `engine::tier_store`: a one-memory
    /// card with no host store), `None` for an engine whose store is not the tier (every engine but one card's hybrid
    /// one on the GB10).
    ///
    /// # Errors
    /// The card's split rule refused.
    fn one_depth(&self) -> Result<Option<crate::engine::tier_store::OneDepth>, EngineError> {
        Ok(None)
    }
    /// **Opens `table`'s store as the key/value disk tier** (one depth, see [`Engine::open_store_as_the_tier`]).
    ///
    /// # Errors
    /// An engine whose store is not the tier, or the engine's refusal of the tier.
    fn open_store_as_the_tier(
        &mut self,
        _table: &tenta_cache::BlockTable,
        _ask: &tenta_pool_runtime::deep_queue::DiskStoreAsk,
        _ring_most: u32,
    ) -> Result<(), EngineError> {
        Err(EngineError(
            "this engine's store is not the key/value disk tier".into(),
        ))
    }
    /// **The seat the pool stages from the disk tier now** (`BlockTable::staged_region`, see [`Engine::stage_seat`]);
    /// nothing for an engine without a tier.
    fn stage_seat(&mut self, seat: Option<usize>) {
        let _ = seat;
    }
    /// **Why this engine steps no seat staged from the key/value disk tier**, `None` where its passes read the stage
    /// window: a program with no staged pass names itself (Gemma 4's, `dense::GEMMA4_STAGED_PASS_REFUSED`).
    fn staged_pass_refusal(&self) -> Option<&'static str> {
        None
    }
    /// The host bytes the store has registered now (zero for an engine without a store).
    fn store_registered_bytes(&self) -> u64 {
        0
    }
    /// **The card bytes of the streaming rings for `streamed_blocks` blocks of the store** carrying rows of at most
    /// `longest` positions (see [`Engine::streaming_ring_bytes_for`]); zero for an engine that makes none on demand.
    fn streaming_ring_bytes_for(
        &self,
        streamed_blocks: usize,
        part_rows: u32,
        longest: usize,
    ) -> u64 {
        let _ = (streamed_blocks, part_rows, longest);
        0
    }
    /// **Whether the rings made carry rows of `longest` positions** (see [`Engine::rings_carry`]); an engine that makes
    /// none on demand carries every row.
    fn rings_carry(&self, longest: usize) -> bool {
        let _ = longest;
        true
    }
    /// **Whether the engine's attention reads its host store's blocks where they lie** (Gemma 4's program on the dense
    /// engine, [`crate::dense::DenseEngine::enable_streaming`]): it makes no streaming ring, so the rings' room road
    /// asks nothing of it.
    fn reads_its_store_in_place(&self) -> bool {
        false
    }
    /// The rows of a seat past the ring a row group holds at most (see [`Engine::streaming_part_rows_most`]); zero for an
    /// engine that makes no rings on demand.
    fn streaming_part_rows_most(&self) -> u32 {
        0
    }
    /// **Makes the streaming rings for `streamed_blocks` blocks of the store** (see [`Engine::make_streaming_rings`]);
    /// nothing for an engine that makes none on demand.
    ///
    /// # Errors
    /// A driver refusal.
    fn make_streaming_rings(
        &mut self,
        streamed_blocks: usize,
        part_rows: u32,
        longest: usize,
    ) -> Result<(), EngineError> {
        let _ = (streamed_blocks, part_rows, longest);
        Ok(())
    }
    /// **Gives the streaming rings back** (see [`Engine::drop_streaming_rings`]); nothing for an engine that makes none
    /// on demand.
    ///
    /// # Errors
    /// A driver refusal.
    fn drop_streaming_rings(&mut self) -> Result<(), EngineError> {
        Ok(())
    }
    /// The card bytes the streaming holds beside the pools now (zero for an engine that does not stream).
    fn streamed_device_bytes(&self) -> u64 {
        0
    }
    /// Allocates `lanes` shadow lanes, shared by the seats, and the saved sets of verification (at the seal).
    ///
    /// # Errors
    /// A driver refusal.
    fn enable_verify(&mut self, lanes: usize) -> Result<(), EngineError>;
    /// **Seat `slot`'s promise stands (`drafting`) or ends, for its verify lane** (see [`Engine::verify_note_promise`]:
    /// ruling 3's lanes riding their seats' promises, switched off by `engine::VERIFY_LANES_ARE_RECORDS`); `true` and
    /// nothing done for an engine whose passes take their lanes.
    fn verify_note_promise(&mut self, _slot: usize, _drafting: bool) -> bool {
        true
    }
    /// One pass over runs of proposed tokens (see [`Engine::verify_step`]).
    ///
    /// # Errors
    /// As [`Engine::verify_step`].
    fn verify_step(&mut self, runs: &[SpeculativeRun]) -> Result<(), EngineError>;
    /// Keeps a prefix of each pending run (see [`Engine::commit_verified`]).
    ///
    /// # Errors
    /// As [`Engine::commit_verified`].
    fn commit_verified(&mut self, commits: &[(u32, usize)]) -> Result<(), EngineError>;
    /// Drops seat `slot`'s pending run.
    fn cancel_verify(&mut self, slot: u32);
    /// Attaches the DFlash drafter of `shape` from its image.
    ///
    /// # Errors
    /// A drafter this engine does not compute, or a driver refusal.
    fn attach_dflash(&mut self, shape: &DFlashShape, image: &[u8]) -> Result<(), EngineError>;
    /// Takes the drafter away.
    fn detach_dflash(&mut self);
    /// Whether the drafter's context reaches `positions` on seat `slot`.
    fn dflash_can_draft(&self, slot: usize, positions: usize) -> bool;
    /// The most proposals one draft carries.
    fn dflash_block(&self) -> usize;
    /// Starts seat `slot`'s drafter context at `position` (a seat attached to a prefix).
    fn dflash_start_at(&mut self, slot: usize, position: usize);
    /// Ends seat `slot`'s drafting sequence: its ring goes back to the drafter's pool.
    fn dflash_release(&mut self, _slot: usize) {}
    /// **The host's gate let seat `slot`'s request go for good** (ABI 86's `let_go_drafting`): from now on the drafter
    /// feeds the seat nothing and lets its context (or ring) go now, where it waited out the shared idle passes
    /// (`tenta_pool_runtime::draft_contexts::DRAFTER_IDLE_PASSES`); a run from position zero (the seat's next request)
    /// starts it again. Nothing for an engine without a drafter.
    fn dflash_let_go(&mut self, _slot: usize) {}
    /// **Seat `slot`'s next request starts** (its first promise, where a left-out seat is taken in): a seat the host's gate
    /// let go ([`StepEngine::dflash_let_go`]) may be drafted again. Nothing for an engine without a drafter.
    fn dflash_take_in(&mut self, _slot: usize) {}
    /// Notes the seats between requests (no promise) for the drafter (see [`Engine::dflash_note_idle`]).
    fn dflash_note_idle(&mut self, _idle: &[usize]) {}
    /// Whether seat `slot` holds a drafter ring now (see [`Engine::dflash_ring_held`]); none for an engine without one.
    fn dflash_ring_held(&self, _slot: usize) -> bool {
        false
    }
    /// Takes seat `slot` a drafter ring ahead of its first pass, or nothing (see [`Engine::dflash_take_ring`]).
    fn dflash_take_ring(&mut self, _slot: usize) -> bool {
        false
    }
    /// **The bytes the pool's tail must give for the ring records `slots` would take** (the one byte budget; see
    /// [`Engine::dflash_ring_room_wanted`]): what [`ServedModel::make_ring_room`] gives back from the backed extents
    /// before a word whose pass can take a ring; zero for an engine whose rings are no records of `P`.
    fn dflash_ring_room_wanted(&self, _slots: &[usize]) -> u64 {
        0
    }
    /// **Seat `slot`'s drafter context as it stands** (see [`Engine::dflash_context_mark`]): its ring, where its context
    /// ends and its base; `None` where it holds none or the engine has no drafter. A seat image's later windows are held to
    /// it.
    fn dflash_context_mark(&self, _slot: usize) -> Option<[usize; 3]> {
        None
    }
    /// **The bytes of the drafter's spare rings** (the one byte budget; see [`Engine::dflash_spare_ring_bytes`]): rings no
    /// seat holds whose records stay mapped (ruling 2's hysteresis), room on its way to any road that gives them back; zero
    /// for an engine whose rings are no records of `P`.
    fn dflash_spare_ring_bytes(&self) -> u64 {
        0
    }
    /// **Gives the drafter's spare rings back to `P`** (see [`Engine::dflash_give_back_spare_rings`]), answering the bytes.
    ///
    /// # Errors
    /// None today: an unmap the driver refuses leaves the ring a spare.
    fn dflash_give_back_spare_rings(&self) -> Result<u64, EngineError> {
        Ok(0)
    }
    /// **Gives the drafter's spare rings past the kept one back to `P`** (see [`Engine::dflash_trim_spare_rings`]),
    /// answering the bytes.
    fn dflash_trim_spare_rings(&self) -> u64 {
        0
    }
    /// **The bytes of `P` the drafter's contexts of the promised seats still want mapped** (`promised`, each seat's promised
    /// positions; Gemma 4's drafter on one card under the one byte budget, its context pool records of `P` by the one-pool
    /// rule of 2026-12-08): zero for an engine whose drafter holds no such pool.
    fn drafter_contexts_wanted(&self, _promised: &[usize]) -> u64 {
        0
    }
    /// **Backs the drafter's contexts of the promised seats now** (at a promise, so no pass maps them): `false` where the
    /// budget refused an extent.
    fn back_drafter_contexts(&mut self, _promised: &[usize]) -> bool {
        true
    }
    /// The bytes of `P` the drafter's backed context extents no block holds take.
    fn drafter_spare_context_bytes(&self) -> u64 {
        0
    }
    /// **`seat`'s request drafts nothing (`out`), or its next may again** (`DraftContexts::leave_out`, `take_in`): a
    /// drafter's context never costs a request its promise, nor a staged prompt its windows. Answers whether the seat's
    /// state changed; nothing for an engine whose drafter holds no context pool.
    fn drafter_leave_out(&mut self, _seat: usize, _out: bool) -> bool {
        false
    }
    /// **The drafter's context extents no block holds, given back to `P`** (a room road's give): the bytes.
    ///
    /// # Errors
    /// A driver refusal.
    fn give_back_drafter_contexts(&mut self) -> Result<u64, EngineError> {
        Ok(0)
    }
    /// Tells the engine how many requests the host has admitted (seats holding a promise).
    fn dflash_admitted(&mut self, _admitted: usize) {}
    /// **Why a chained step of seat `slot` at `position` is refused** by the drafter (an ordinary `BUSY`): the shared chain
    /// rule of a seat that drafts (`tenta_pool_runtime::draft_contexts::DraftContexts::chain_refusal`); `None` where it may
    /// chain, and for an engine whose drafter keeps no such rule.
    fn dflash_chain_refusal(&self, _slot: usize, _position: usize) -> Option<&'static str> {
        None
    }
    /// **A verify run of seat `slot` read back** (`tokens` at `first`, `greedy` its rows' greedy picks where every row was
    /// picked so): the drafter's next draft of the seat, run ahead by the round's first ask
    /// (`tenta_pool_runtime::draft_contexts::DraftContexts::expect_run`). Nothing for an engine whose drafter runs none.
    fn dflash_expect(
        &mut self,
        _slot: usize,
        _first: usize,
        _tokens: &[u32],
        _greedy: Option<&[u32]>,
    ) {
    }
    /// **A decode row of seat `slot` at `position` picked greedily as `pick` on the card**: the drafter's next draft of the
    /// seat (`DraftContexts::expect_after_row`). Nothing for an engine whose drafter runs none.
    fn dflash_expect_after(&mut self, _slot: usize, _position: usize, _pick: u32) {}
    /// **Whether a draft is refused past [`DRAFT_SEAT_LIMIT`] live seats**: an engine whose draft is a pass of its own a
    /// seat (the hybrid engine's DFlash 2 drafter). An engine whose first ask of a round drafts every seat its last verify
    /// named in one pass (Gemma 4's drafter, as AMD's) leaves the round to the host's gate.
    fn dflash_drafts_one_seat_a_pass(&self) -> bool {
        true
    }
    /// One draft for `seat` after `anchor`: up to `want` proposals.
    ///
    /// # Errors
    /// A seat the drafter does not know, or a driver refusal.
    fn dflash_draft(
        &mut self,
        seat: u32,
        anchor: u32,
        want: usize,
        held: &[usize],
    ) -> Result<Vec<u32>, EngineError>;
}

impl StepEngine for Engine {
    fn pass_over_drafter(&mut self, on: bool) {
        self.set_pass_over(on);
    }
    fn kv_e4m3(&self) -> bool {
        Self::kv_e4m3(self)
    }
    /// An engine whose pool holds E4M3 rows refuses image runs by name (its append kernel rotates the keys itself).
    fn supports_images(&self) -> bool {
        !Self::kv_e4m3(self) && Self::imrope_rotary(self)
    }
    fn prepare_images(&mut self) -> Result<(), EngineError> {
        Self::prepare_images(self)
    }
    fn set_pass_images(&mut self, pass: Option<PassImages>) -> Result<(), EngineError> {
        Self::set_pass_images(self, pass)
    }
    fn set_table_row(&mut self, slot: usize, row: &[u32]) -> Result<(), EngineError> {
        Self::set_table_row(self, slot, row)
    }

    fn reset_slot(&self, slot: usize) -> Result<(), EngineError> {
        Self::reset_slot(self, slot)
    }

    fn release_slot(&mut self, slot: usize) -> Result<(), EngineError> {
        if slot >= self.seat_limit() {
            return Err(EngineError(format!("seat {slot} is outside the limits")));
        }
        self.release_state_page(slot);
        Ok(())
    }

    fn acquire_state(&self, slot: usize) -> Result<(), EngineError> {
        self.acquire_state_page(slot)
    }

    fn state_pages_missing(&self, seats: &[usize]) -> usize {
        Self::state_pages_missing(self, seats)
    }

    fn state_pages_free(&self) -> usize {
        Self::state_pages_free(self).1
    }

    fn state_pages_spare(&self) -> usize {
        Self::state_pages_spare(self)
    }

    fn state_page_bytes(&self) -> u64 {
        self.snapshot_page_bytes()
    }

    fn state_records_still_wanted(&self, promised: &[usize]) -> u64 {
        Self::state_records_still_wanted(self, promised)
    }

    fn one_budget_state_mapped(&self) -> u64 {
        // a streamed pool's rings, tables and records (allocated whole at the seal) and the drafter's ring records the seats
        // hold mapped are records of `P` beside the blocks
        self.state_mapped_bytes() as u64
            + self.streamed_device_bytes()
            + self.dflash_ring_mapped_bytes()
    }

    fn one_budget_ring_record(&self) -> u64 {
        self.dflash_one_ring_record_bytes()
    }

    fn one_budget_shadow_record(&self) -> u64 {
        self.verify_lane_record()
    }

    fn drafter_ring_record_bytes(&self, shape: &DFlashShape) -> u64 {
        if self.is_one_budget() {
            crate::engine::dflash_ring_record_bytes(shape, self.growable_granule_bytes())
        } else {
            0
        }
    }

    fn pool_mapped_blocks(&self) -> usize {
        Self::pool_mapped_blocks(self)
    }

    fn pool_device(&mut self, in_flight: tenta_pool_runtime::InFlight) -> ServedPoolDevice<'_> {
        ServedPoolDevice::Card(Engine::pool_device(self, in_flight))
    }

    fn card_transfer(&mut self) -> Option<crate::engine::transfer::CardLender<'_>> {
        Some(Engine::card_transfer(self))
    }

    fn card_steps(&self) -> Option<&crate::driver::CardSteps> {
        Some(self.card().steps())
    }

    fn state_page_spots(&self, slot: usize) -> Option<Vec<(u64, u64)>> {
        Engine::state_page_spots(self, slot)
    }

    fn take_state_page_spots(&self, slot: usize) -> Result<Vec<(u64, u64)>, EngineError> {
        Engine::take_state_page_spots(self, slot)
    }

    fn pool_extents(&self) -> Option<tenta_cache::kv_extents::KvExtents> {
        Engine::pool_extents(self)
    }

    fn pool_mapped_bytes(&self, _block_bytes: u64) -> u64 {
        Self::pool_mapped_bytes(self) as u64
    }

    fn card_free_now(&self) -> Option<u64> {
        self.card().reported_free().ok()
    }

    fn trim_state_pages(&self) -> NvidiaResult<usize> {
        Self::trim_state_pages(self).map_err(engine_failed("engine-trim-state-pages"))
    }

    fn one_budget_fixed_slack(&self) -> u64 {
        Self::one_budget_fixed_slack(self)
    }

    fn seat_record_bytes(&self, slot: usize) -> u64 {
        Self::seat_record_bytes(self, slot)
    }

    fn next_state_page_map_bytes(&self) -> u64 {
        Self::next_state_page_map_bytes(self)
    }

    fn join_device_ledger(
        &mut self,
        p: u64,
    ) -> NvidiaResult<Option<std::sync::Arc<tenta_cache::device_ledger::Account>>> {
        let granule = self.growable_granule_bytes();
        if granule == 0 {
            return Ok(None);
        }
        let account = std::sync::Arc::new(
            self.card()
                .ledger()
                .account(p, granule)
                .map_err(|mismatch| NvidiaRefusal::NotComputed(mismatch.to_string()))?,
        );
        self.attach_ledger(&account)
            .map_err(engine_failed("engine-attach-ledger"))?;
        Ok(Some(account))
    }

    fn step(&mut self, rows: &[StepRow], per_seat: usize) -> Result<(), EngineError> {
        Self::step(self, rows, per_seat)
    }

    fn step_headless(&mut self, rows: &[StepRow], per_seat: usize) -> Result<(), EngineError> {
        Self::step_headless(self, rows, per_seat)
    }

    fn step_prompt(
        &mut self,
        rows: &[StepRow],
        per_seat: usize,
        headless: bool,
    ) -> Result<(), EngineError> {
        Self::step_prompt(self, rows, per_seat, headless)
    }

    fn mixed_pass(&self) -> bool {
        // a mixed pass runs its prompt rows through the exact attention: with the half-probability prompt attention on,
        // every prompt chunk is a pass of its own width instead
        !Self::half_prompt_attention(self)
    }

    fn admit_group_origin(&self, firsts: &[u32]) -> Result<(), EngineError> {
        Engine::admit_group_origin(self, firsts.iter().copied())
    }

    fn step_runs(
        &mut self,
        runs: &[crate::engine::MixedRun<'_>],
        head_rows: &[u32],
    ) -> Result<(), EngineError> {
        Self::step_runs(self, runs, head_rows)
    }

    fn logits(&self, row: usize) -> Result<Vec<f32>, EngineError> {
        Self::logits(self, row)
    }

    fn logits_into(&mut self, into: &mut [&mut [f32]]) -> Result<(), EngineError> {
        Self::logits_into(self, into, crate::engine::LOGITS_COPY_THREADS)
    }

    fn defers_steps(&self) -> bool {
        Self::defers_steps(self)
    }

    fn step_submit(
        &mut self,
        rows: &[StepRow],
    ) -> Result<crate::engine::CardStepFlight, EngineError> {
        Self::step_submit(self, rows)
    }

    fn step_done(&self, flight: &crate::engine::CardStepFlight) -> Result<bool, EngineError> {
        Self::step_done(self, flight)
    }

    fn step_collect(
        &mut self,
        flight: &crate::engine::CardStepFlight,
        into: &mut [&mut [f32]],
    ) -> Result<(), EngineError> {
        Self::step_collect(self, flight, into, crate::engine::LOGITS_COPY_THREADS)
    }

    fn chain_supported(&self) -> bool {
        Self::chain_supported(self)
    }

    fn chain_would_drain(&self, rows: &[StepRow]) -> bool {
        Self::chain_would_drain(self, rows)
    }

    fn submit_greedy(
        &mut self,
        rows: &[StepRow],
        chain: Option<crate::engine::ChainPlan>,
        slot: usize,
    ) -> Result<crate::engine::CardStepFlight, EngineError> {
        Self::submit_greedy(
            self,
            rows,
            chain.map(|plan| (plan.previous_slot, plan.sources)),
            slot,
        )
    }

    fn collect_greedy(
        &self,
        flight: &crate::engine::CardStepFlight,
        slot: usize,
    ) -> Result<Vec<[u32; 4]>, EngineError> {
        Self::collect_greedy(self, flight, slot)
    }

    fn greedy_picks(&mut self, rows: usize) -> Result<Option<Vec<[u32; 4]>>, EngineError> {
        Self::greedy_picks(self, rows).map(Some)
    }

    fn step_picks(&mut self, rows: &[StepRow]) -> Result<Option<Vec<[u32; 4]>>, EngineError> {
        Self::step_picks(self, rows).map(Some)
    }

    fn sampled_picks(
        &mut self,
        picks: &[(u32, tenta_device::plugin::repr::SamplingParamsRepr)],
    ) -> Result<Option<Vec<[u32; 4]>>, EngineError> {
        Self::sampled_picks(self, picks).map(Some)
    }

    fn logits_rows_into(
        &mut self,
        wanted: &[usize],
        into: &mut [&mut [f32]],
    ) -> Result<(), EngineError> {
        Self::logits_rows_into(self, wanted, into, crate::engine::LOGITS_COPY_THREADS)
    }

    fn record_decode_graphs(&mut self, rows: usize) -> Result<usize, EngineError> {
        Self::record_decode_graphs(self, rows)
    }

    fn context_bytes(&self) -> u64 {
        self.dflash_context_bytes()
    }

    fn context_positions(&self) -> u64 {
        if self.dflash_context_bytes() == 0 {
            0
        } else {
            crate::engine::DFLASH_CONTEXT_POSITIONS as u64
        }
    }

    fn context_export(&self, slot: usize) -> Result<Vec<u8>, EngineError> {
        self.dflash_context_export(slot)
    }

    fn context_export_at(&self, slot: usize, position: u64) -> Result<Vec<u8>, EngineError> {
        self.dflash_context_export_at(slot, usize::try_from(position).map_err(|_| "position")?)
    }

    fn context_import(&mut self, slot: usize, section: &[u8]) -> Result<(), EngineError> {
        self.dflash_context_import(slot, section)
    }

    fn kv_image_bytes(&self, blocks: usize) -> u64 {
        Self::kv_image_bytes(self, blocks)
    }

    fn kv_block_bytes(&self) -> (u64, u64) {
        let one = self.pool_block_bytes_per_layer() / 2;
        (one, one)
    }

    fn cached_layers(&self) -> usize {
        Self::cached_layers(self)
    }

    fn export_blocks(
        &self,
        blocks: &[u32],
        start: usize,
        window: &mut [u8],
    ) -> Result<(), EngineError> {
        Self::export_blocks(self, blocks, start, window)
    }

    /// One card's engine spills through the shared room road ([`Self::spills_on_its_device`]).
    fn spill_blocks(&mut self, _moves: &[(u32, u32)]) -> Result<(), EngineError> {
        Err(EngineError(
            "one card's engine spills through the shared room road".into(),
        ))
    }

    /// A streamed host store's spills, or the store that is the disk tier's ([`Engine::store_is_the_tier`]).
    fn spills_on_its_device(&self) -> bool {
        self.streams() || Engine::store_is_the_tier(self)
    }

    fn open_disk_tier(
        &mut self,
        table: &mut tenta_cache::BlockTable,
        ask: &tenta_pool_runtime::deep_queue::DiskStoreAsk,
    ) -> Result<bool, EngineError> {
        Engine::open_disk_tier(self, table, ask)
    }

    fn one_depth(&self) -> Result<Option<crate::engine::tier_store::OneDepth>, EngineError> {
        Engine::one_depth(self)
    }

    fn open_store_as_the_tier(
        &mut self,
        table: &tenta_cache::BlockTable,
        ask: &tenta_pool_runtime::deep_queue::DiskStoreAsk,
        ring_most: u32,
    ) -> Result<(), EngineError> {
        Engine::open_store_as_the_tier(self, table, ask, ring_most)
    }

    fn stage_seat(&mut self, seat: Option<usize>) {
        Self::stage_seat(self, seat);
    }

    fn store_registered_bytes(&self) -> u64 {
        Self::store_registered_bytes(self)
    }

    fn streaming_ring_bytes_for(
        &self,
        streamed_blocks: usize,
        part_rows: u32,
        longest: usize,
    ) -> u64 {
        Self::streaming_ring_bytes_for(self, streamed_blocks, part_rows, longest)
    }

    fn rings_carry(&self, longest: usize) -> bool {
        Self::rings_carry(self, longest)
    }

    fn streaming_part_rows_most(&self) -> u32 {
        Self::streaming_part_rows_most(self)
    }

    fn make_streaming_rings(
        &mut self,
        streamed_blocks: usize,
        part_rows: u32,
        longest: usize,
    ) -> Result<(), EngineError> {
        Self::make_streaming_rings(self, streamed_blocks, part_rows, longest)
    }

    fn drop_streaming_rings(&mut self) -> Result<(), EngineError> {
        Self::drop_streaming_rings(self)
    }

    fn streamed_device_bytes(&self) -> u64 {
        Self::streamed_device_bytes(self)
    }

    fn snapshot_page_bytes(&self) -> u64 {
        Self::snapshot_page_bytes(self)
    }

    fn snapshot_slot(&self, slot: usize) -> Result<Vec<u8>, EngineError> {
        Self::snapshot_slot(self, slot)
    }

    fn snapshot_slot_window(
        &self,
        slot: usize,
        offset: usize,
        window: &mut [u8],
    ) -> Result<(), EngineError> {
        Self::snapshot_slot_window(self, slot, offset, window)
    }

    fn snapshot_page_maker(&self) -> Result<Option<crate::driver::PinnedPageMaker>, EngineError> {
        if self.dflash_context_bytes() != 0 || Self::snapshot_page_bytes(self) == 0 {
            return Ok(None);
        }
        let bytes = usize::try_from(Self::snapshot_page_bytes(self))
            .map_err(|_| EngineError("page".into()))?;
        Ok(Some(self.pinned_page_maker(bytes)))
    }

    fn snapshot_slot_async(
        &self,
        slot: usize,
        into: &crate::driver::PinnedBuffer,
    ) -> Result<Option<SnapshotCopy>, EngineError> {
        if into.len() as u64 != Self::snapshot_page_bytes(self) {
            return Err(EngineError(
                "a pinned page of another size than the snapshot page".into(),
            ));
        }
        Self::snapshot_slot_async(self, slot, into, 0).map(|event| Some(SnapshotCopy::Card(event)))
    }

    fn snapshot_record_page(&self) -> Result<Option<crate::driver::DeviceBuffer>, EngineError> {
        if self.dflash_context_bytes() != 0 || Self::snapshot_page_bytes(self) == 0 {
            return Ok(None);
        }
        let bytes = usize::try_from(Self::snapshot_page_bytes(self))
            .map_err(|_| EngineError("page".into()))?;
        Self::record_page(self, bytes).map(Some)
    }

    fn device_free_bytes(&self) -> Result<u64, EngineError> {
        Self::device_free_bytes(self)
    }

    fn snapshot_slot_record(
        &self,
        slot: usize,
        into: &crate::driver::DeviceBuffer,
    ) -> Result<Option<SnapshotCopy>, EngineError> {
        if into.len() as u64 != Self::snapshot_page_bytes(self) {
            return Err(EngineError(
                "a record of another size than the snapshot page".into(),
            ));
        }
        Self::snapshot_slot_record(self, slot, into, 0).map(|event| Some(SnapshotCopy::Card(event)))
    }

    fn restore_slot_record(
        &self,
        slot: usize,
        from: &crate::driver::DeviceBuffer,
    ) -> Result<Option<SnapshotCopy>, EngineError> {
        if from.len() as u64 != Self::snapshot_page_bytes(self) {
            return Err(EngineError(
                "a record of another size than the snapshot page".into(),
            ));
        }
        Self::restore_slot_record(self, slot, from, 0).map(|event| Some(SnapshotCopy::Card(event)))
    }

    fn interior_snapshots(&self) -> bool {
        Self::interior_snapshots(self)
    }

    fn interior_rows(&self, slot: usize, position: u64) -> Option<u32> {
        Self::interior_rows(self, slot, position)
    }

    fn snapshot_interior(&self, slot: usize, rows: u32) -> Result<Vec<u8>, EngineError> {
        Self::snapshot_interior(self, slot, rows)
    }

    fn snapshot_interior_async(
        &self,
        slot: usize,
        rows: u32,
        into: &crate::driver::PinnedBuffer,
    ) -> Result<Option<SnapshotCopy>, EngineError> {
        if into.len() as u64 != Self::snapshot_page_bytes(self) {
            return Err(EngineError(
                "a pinned page of another size than the snapshot page".into(),
            ));
        }
        Self::snapshot_interior_async(self, slot, rows, into, 0)
            .map(|event| Some(SnapshotCopy::Card(event)))
    }

    fn restore_slot(&self, slot: usize, page: &[u8]) -> Result<(), EngineError> {
        Self::restore_slot(self, slot, page)
    }

    fn restore_slot_async(
        &self,
        slot: usize,
        from: &crate::driver::PinnedBuffer,
    ) -> Result<Option<SnapshotCopy>, EngineError> {
        if from.len() as u64 != Self::snapshot_page_bytes(self) {
            return Err(EngineError(
                "a pinned page of another size than the snapshot page".into(),
            ));
        }
        Self::restore_slot_async(self, slot, from, 0).map(|event| Some(SnapshotCopy::Card(event)))
    }

    fn enable_verify(&mut self, lanes: usize) -> Result<(), EngineError> {
        Self::enable_verify(self, lanes)
    }

    fn verify_note_promise(&mut self, slot: usize, drafting: bool) -> bool {
        Self::verify_note_promise(self, slot, drafting)
    }

    fn verify_step(&mut self, runs: &[SpeculativeRun]) -> Result<(), EngineError> {
        Self::verify_step(self, runs)
    }

    fn commit_verified(&mut self, commits: &[(u32, usize)]) -> Result<(), EngineError> {
        Self::commit_verified(self, commits)
    }

    fn cancel_verify(&mut self, slot: u32) {
        Self::cancel_verify(self, slot);
    }

    fn attach_dflash(&mut self, shape: &DFlashShape, image: &[u8]) -> Result<(), EngineError> {
        Self::attach_dflash(self, shape, image)
    }

    fn detach_dflash(&mut self) {
        Self::detach_dflash(self);
    }

    fn dflash_can_draft(&self, slot: usize, positions: usize) -> bool {
        Self::dflash_can_draft(self, slot, positions)
    }

    fn dflash_block(&self) -> usize {
        Self::dflash_block(self)
    }

    fn dflash_start_at(&mut self, slot: usize, position: usize) {
        Self::dflash_start_at(self, slot, position);
    }

    fn dflash_release(&mut self, slot: usize) {
        Self::dflash_release(self, slot);
    }

    fn dflash_let_go(&mut self, slot: usize) {
        Self::dflash_let_go(self, slot);
    }

    fn dflash_take_in(&mut self, slot: usize) {
        Self::dflash_take_in(self, slot);
    }

    fn dflash_note_idle(&mut self, idle: &[usize]) {
        Self::dflash_note_idle(self, idle);
    }

    fn dflash_ring_held(&self, slot: usize) -> bool {
        Self::dflash_ring_held(self, slot)
    }

    fn dflash_take_ring(&mut self, slot: usize) -> bool {
        Self::dflash_take_ring(self, slot)
    }

    fn dflash_ring_room_wanted(&self, slots: &[usize]) -> u64 {
        Self::dflash_ring_room_wanted(self, slots)
    }

    fn dflash_context_mark(&self, slot: usize) -> Option<[usize; 3]> {
        Self::dflash_context_mark(self, slot)
    }

    fn dflash_spare_ring_bytes(&self) -> u64 {
        Self::dflash_spare_ring_bytes(self)
    }

    fn dflash_give_back_spare_rings(&self) -> Result<u64, EngineError> {
        Self::dflash_give_back_spare_rings(self)
    }

    fn dflash_trim_spare_rings(&self) -> u64 {
        Self::dflash_trim_spare_rings(self)
    }

    fn dflash_draft(
        &mut self,
        seat: u32,
        anchor: u32,
        want: usize,
        held: &[usize],
    ) -> Result<Vec<u32>, EngineError> {
        Self::dflash_draft_one(self, seat, anchor, want, held)
    }
}

/// An engine call that failed, as the refusal it crosses as: the card's state behind the call is
/// unknown, and the call is named, the engine's own words on standard error. **A road the program refuses by name**
/// (`dense::refused_road`, raised before any effect) crosses as `NotComputed` with the engine's whole sentence, the
/// group 39 record the host reads, never as a lost card.
pub(crate) fn engine_failed(call: &'static str) -> impl Fn(EngineError) -> NvidiaRefusal {
    move |error| {
        if error.0.starts_with(crate::engine::NO_STATE_PAGE_ROOM) {
            // a page free by count that the card cannot map: memory, which room cures
            NvidiaRefusal::OutOfDeviceMemory
        } else if error.0.starts_with(crate::engine::NO_STATE_PAGE) {
            NvidiaRefusal::StatePagesDry
        } else if crate::dense::refused_road(&error.0) {
            NvidiaRefusal::NotComputed(error.0)
        } else {
            // the refusal that crosses names only the call: the engine's own words go to standard error
            eprintln!("tenta-backend-nvidia {call} refused: {}", error.0);
            NvidiaRefusal::Driver { call, code: -1 }
        }
    }
}

/// A well-formed call this backend refuses for what it carries: `INVALID`.
const fn malformed(why: &'static str) -> NvidiaRefusal {
    NvidiaRefusal::InvalidCall(why)
}

/// A struct of a size or version this build does not define: `VERSION_MISMATCH`.
const fn malformed_struct(why: &'static str) -> NvidiaRefusal {
    NvidiaRefusal::MalformedStruct(why)
}

/// [`StepEngine::snapshot_slot_window`] of an engine whose page is empty (no recurrent state): only the empty window
/// at its start.
///
/// # Errors
/// Any other window, which is past the page.
pub(crate) fn empty_page_window(offset: usize, window: &[u8]) -> Result<(), EngineError> {
    if offset == 0 && window.is_empty() {
        Ok(())
    } else {
        Err(EngineError("a window past an empty snapshot page".into()))
    }
}

/// **The bytes of a snapshot page** of this engine: the recurrent state and window, then the drafter's context.
pub(super) fn page_bytes<E: StepEngine>(engine: &E) -> u64 {
    engine.snapshot_page_bytes() + engine.context_bytes()
}

/// The whole snapshot page of the boundary `rows` into seat `slot`'s last prompt pass, the drafter's context as it stood at
/// absolute `position`.
pub(super) fn take_interior_page<E: StepEngine>(
    engine: &E,
    slot: usize,
    rows: u32,
    position: u64,
) -> Result<Vec<u8>, EngineError> {
    let mut page = engine.snapshot_interior(slot, rows)?;
    page.extend(engine.context_export_at(slot, position)?);
    Ok(page)
}

/// A seat's whole snapshot page.
pub(super) fn take_page<E: StepEngine>(engine: &E, slot: usize) -> Result<Vec<u8>, EngineError> {
    let mut page = engine.snapshot_slot(slot)?;
    page.extend(engine.context_export(slot)?);
    Ok(page)
}

/// Writes a whole snapshot page into a seat, and starts the drafter's context at `positions` where the page
/// carried none that reaches them.
pub(super) fn put_page<E: StepEngine>(
    engine: &mut E,
    slot: usize,
    page: &[u8],
    positions: usize,
) -> Result<(), EngineError> {
    let delta =
        usize::try_from(engine.snapshot_page_bytes()).map_err(|_| EngineError("page".into()))?;
    if page.len() as u64 != page_bytes(engine) {
        return Err(EngineError("a snapshot page of another size".into()));
    }
    let (state, context) = page.split_at(delta);
    engine.restore_slot(slot, state)?;
    engine.context_import(slot, context)?;
    // The drafter's context holds nothing of the positions a prefix stands for where the page carried none:
    // it starts where the seat stands.
    if !engine.dflash_can_draft(slot, positions) {
        engine.dflash_start_at(slot, positions);
    }
    Ok(())
}

/// [`put_page_async`] from a device record: the state is queued into the seat on the engine's stream, device to
/// device; `None` where the engine keeps no records. Only a page that carries no drafter context is a record.
pub(super) fn put_page_record<E: StepEngine>(
    engine: &mut E,
    slot: usize,
    record: &crate::driver::DeviceBuffer,
    positions: usize,
) -> Result<Option<SnapshotCopy>, EngineError> {
    if record.len() as u64 != page_bytes(engine) || engine.context_bytes() != 0 {
        return Err(EngineError(
            "a snapshot record of another size, or beside a drafter's context".into(),
        ));
    }
    let Some(copy) = engine.restore_slot_record(slot, record)? else {
        return Ok(None);
    };
    engine.context_import(slot, &[])?;
    if !engine.dflash_can_draft(slot, positions) {
        engine.dflash_start_at(slot, positions);
    }
    Ok(Some(copy))
}

/// [`put_page`] from a page-locked page without waiting: the state is queued into the seat on the engine's stream (a
/// group's: every rank's), so the seat's next step reads it, and the copy in flight is answered for the caller to
/// hold the page until it completes; `None` when the engine restores only synchronously (nothing was written). Only a
/// page that carries no drafter context is page-locked.
pub(super) fn put_page_async<E: StepEngine>(
    engine: &mut E,
    slot: usize,
    page: &crate::driver::PinnedBuffer,
    positions: usize,
) -> Result<Option<SnapshotCopy>, EngineError> {
    if page.len() as u64 != page_bytes(engine) || engine.context_bytes() != 0 {
        return Err(EngineError(
            "a page-locked snapshot page of another size, or beside a drafter's context".into(),
        ));
    }
    let Some(copy) = engine.restore_slot_async(slot, page)? else {
        return Ok(None);
    };
    engine.context_import(slot, &[])?;
    if !engine.dflash_can_draft(slot, positions) {
        engine.dflash_start_at(slot, positions);
    }
    Ok(Some(copy))
}

fn index(slot: u32) -> NvidiaResult<usize> {
    usize::try_from(slot).map_err(|_| NvidiaRefusal::TooLarge)
}

/// A chained step at `position` that the seat's window cannot hold: `BUSY`, the host runs the unchained road.
fn admit_chained_window(seats: &NvidiaSeatPool, position: u64) -> NvidiaResult<()> {
    if position
        .checked_add(1)
        .is_none_or(|end| end > seats.window() as u64)
    {
        return Err(NvidiaRefusal::StepInFlight(
            "a chained step past the workspace's window",
        ));
    }
    Ok(())
}

fn position(value: u64) -> NvidiaResult<usize> {
    usize::try_from(value).map_err(|_| NvidiaRefusal::TooLarge)
}

/// **Which `(model, workspace)` pair each executable steps** (group 15's `bind_model`). A binding,
/// not an authorization; rebinding replaces the pair.
#[derive(Default)]
pub(crate) struct ExecutableBindings {
    pairs: BTreeMap<u64, (u64, u64)>,
}

impl ExecutableBindings {
    /// Binds `executable` to `(model, workspace)`, answering the pair it was bound to before.
    pub(crate) fn bind(
        &mut self,
        executable: u64,
        model: u64,
        workspace: u64,
    ) -> Option<(u64, u64)> {
        self.pairs.insert(executable, (model, workspace))
    }

    /// The pair `executable` is bound to.
    pub(crate) fn bound(&self, executable: u64) -> Option<(u64, u64)> {
        self.pairs.get(&executable).copied()
    }

    /// Refuses a step of `executable` on a pair it is not bound to.
    pub(crate) fn admit(&self, executable: u64, model: u64, workspace: u64) -> NvidiaResult<()> {
        if self.bound(executable) == Some((model, workspace)) {
            Ok(())
        } else {
            Err(malformed(
                "this executable is not bound to the model the seat names",
            ))
        }
    }

    /// Forgets every binding of `model` (its release), answering how many there were.
    pub(crate) fn forget_model(&mut self, model: u64) -> usize {
        let before = self.pairs.len();
        self.pairs.retain(|_, (bound, _)| *bound != model);
        before - self.pairs.len()
    }

    /// Forgets `executable`'s binding (its destruction).
    pub(crate) fn forget_executable(&mut self, executable: u64) {
        self.pairs.remove(&executable);
    }
}

/// **A step payload as `execute` carries it**: the seat a `TFS2` payload names (`None` for a
/// `TFS1` one), the first position and the tokens. The payload is exactly its header and tokens;
/// a `TFS2` reserved word is zero.
pub(crate) fn decode_step_payload(bytes: &[u8]) -> NvidiaResult<(Option<u32>, u64, Vec<u32>)> {
    let word = |at: usize| {
        bytes
            .get(at..at + 4)
            .and_then(|word| <[u8; 4]>::try_from(word).ok())
            .map(u32::from_le_bytes)
            .ok_or(malformed("step payload: header"))
    };
    let (seat, header) = match word(0)? {
        STEP_PAYLOAD_MAGIC => (None, STEP_PAYLOAD_HEADER_BYTES),
        STEP_PAYLOAD_SEAT_MAGIC => {
            if word(STEP_PAYLOAD_SEAT_RESERVED_OFFSET)? != 0 {
                return Err(malformed("step payload: a nonzero reserved word"));
            }
            (
                Some(word(STEP_PAYLOAD_SEAT_OFFSET)?),
                STEP_PAYLOAD_SEAT_HEADER_BYTES,
            )
        }
        _ => return Err(malformed("step payload: header")),
    };
    let count = usize::try_from(word(4)?).map_err(|_| malformed("step payload: token count"))?;
    let first = bytes
        .get(8..16)
        .and_then(|word| <[u8; 8]>::try_from(word).ok())
        .map(u64::from_le_bytes)
        .ok_or(malformed("step payload: header"))?;
    let expected = count
        .checked_mul(4)
        .and_then(|words| words.checked_add(header))
        .ok_or(malformed("step payload: token count"))?;
    if count == 0 || expected != bytes.len() {
        return Err(malformed("step payload: token count"));
    }
    let tokens = bytes[header..]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|word| u32::from_le_bytes(*word))
        .collect();
    Ok((seat, first, tokens))
}

/// **The binding decides the framing**: a bound executable names its seat in a `TFS2` payload; an
/// unbound one sends `TFS1` and steps seat zero of the one resident model. The other framing is
/// refused either way, so a step never runs on a seat nobody named.
pub(crate) fn step_seat(bound: bool, named: Option<u32>) -> NvidiaResult<u32> {
    match (bound, named) {
        (true, Some(seat)) => Ok(seat),
        (false, None) => Ok(0),
        (false, Some(_)) => Err(malformed(
            "step payload: a seat named by an executable bound to no model",
        )),
        (true, None) => Err(malformed(
            "step payload: a bound executable's step names no seat",
        )),
    }
}

/// The most live seats a draft is made for (see [`ServedModel::draft`]).
pub(crate) const DRAFT_SEAT_LIMIT: usize = 8;

/// How a seat id was taken (ABI 41 group 38).
#[derive(Clone, Copy, PartialEq, Eq)]
enum SeatTaken {
    Free,
    Implicit,
    Acquired,
}

/// **The pool's one byte budget** (ABI 50, the memory plan of 2026-11-14): `p` bytes for everything a sequence holds, of which
/// the recurrent state pages the engine has mapped and the arenas' granule slack are charged first and the key/value blocks
/// get the rest, as the seat pool's block limit. The limit is derived again whenever a page is mapped or given back.
pub(crate) struct NvidiaPoolBudget {
    /// The bytes the pool may hold mapped together (`P_effective`).
    p: u64,
    /// The bytes one key/value block costs over every cached layer.
    block_bytes: u64,
    /// **This workspace's account of the card's ledger** (the memory plan's A12): what it may hold mapped is its own bytes
    /// plus what the device's one budget leaves free, so an idle model's unmapped room is the busy one's to take.
    account: Option<std::sync::Arc<tenta_cache::device_ledger::Account>>,
}

impl NvidiaPoolBudget {
    /// The bytes this workspace may hold mapped now: the budget's own `p`, or the ledger's reach of the account.
    fn reach(&self) -> u64 {
        self.account
            .as_ref()
            .map_or(self.p, |account| account.reach())
    }

    /// The block limit the reach leaves beside `state_mapped` bytes of recurrent pages and `slack` of granule slack.
    fn block_limit(&self, state_mapped: u64, slack: u64) -> usize {
        usize::try_from(
            self.reach()
                .saturating_sub(state_mapped)
                .saturating_sub(slack)
                / self.block_bytes.max(1),
        )
        .unwrap_or(usize::MAX)
    }
}

/// **An engine's refusal of the disk tier as the seal's**: named on stderr first (the refusal's text does not reach the
/// host's line).
fn not_computed_tier(error: EngineError) -> NvidiaRefusal {
    eprintln!("tenta-backend-nvidia open_disk_tier refused: {}", error.0);
    NvidiaRefusal::NotComputed(error.0)
}

/// **The reasons a compaction is held back** ([`ServedModel::blocks_held_still`]): a step on the card, a chained round on the
/// card, a verify waiting for its commit. `NvidiaRefusal::StepInFlight` of each is one of the acquire contract's whole sentences
/// the host reads as a wait (`a step is in flight: <reason>`), so no road answers a held-back compaction with another word.
pub(crate) const HELD_BACK_REASONS: [&str; 3] = [
    "a-step-in-flight",
    "a-chained-round-in-flight",
    "a-verify-waits-for-its-commit",
];

/// **A promise's shortfall**: the blocks it asks and the blocks the pool has beside the live ones, `None` for a grant.
type BlocksShort = Option<(usize, usize)>;

/// **The least unwritten prompt a seat promised past the card stages for** (the staging windows' rule, ADR-0069
/// amendment of 2026-12-09): one widest prompt word (`placement::PACKED_PROMPT_ROWS`). A shorter one reads its history
/// in place.
const STAGED_PROMPT_ROWS: usize = crate::plugin::placement::PACKED_PROMPT_ROWS as usize;

/// **Why the streaming rings were not made**: the bytes they lack, or the work on the card that holds the blocks their room
/// needs moved (a wait: asked again at the next boundary).
#[derive(Debug, PartialEq, Eq)]
enum RingsShort {
    Bytes(u64),
    HeldBack(&'static str),
}

/// **[`ServedModel::make_ring_room`]'s body over the model's fields**, for a road that holds another of them borrowed (a
/// parked seat's copy), `in_flight` what holds the pool's blocks now: the one place the room the rings of `slots` want is
/// given back. A pool backed in extents gives back the top extents whose bytes cover it beside the budget's free bytes
/// (the shared `give_back_kv_for`: never an extent a block is held in or promised from, the table's limit and the backed
/// extents moved by the one cut that unmaps them); a pool not backed in extents holds no ring record of `P`.
///
/// # Errors
/// The device's refusal of the give-back (an unmap's wait refused), or the table's of its limit.
pub(crate) fn make_ring_room_in<E: StepEngine>(
    engine: &mut E,
    seats: &mut NvidiaSeatPool,
    in_flight: tenta_pool_runtime::InFlight,
    slots: impl IntoIterator<Item = usize>,
) -> NvidiaResult<()> {
    if !seats.in_extents() {
        return Ok(());
    }
    // a pass's rows name a seat once a row: each seat asks for its one ring once
    let mut slots: Vec<usize> = slots.into_iter().collect();
    slots.sort_unstable();
    slots.dedup();
    let wanted = engine.dflash_ring_room_wanted(&slots);
    if wanted == 0 {
        return Ok(());
    }
    let mut device = engine.pool_device(in_flight);
    seats
        .shared_mut()
        .give_back_kv_for(&mut device, wanted, 0, true)?;
    Ok(())
}

/// **The next model's key in its card's record of steps in flight** (`ServedModel::card_key`).
fn next_card_key() -> u64 {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
}

/// **One resident model's engine, its workspace's seats and its serving figures.**
pub(crate) struct ServedModel<E: StepEngine> {
    engine: E,
    seats: NvidiaSeatPool,
    vocabulary: usize,
    max_rows: usize,
    /// The rows of one decode call: the engine's logit rows.
    pass_rows: usize,
    /// The host bytes the parked-seat store may hold (group 16).
    prefix_budget: u64,
    /// **The last streaming-ring refusal named on stderr**: a refusal the host retries is named again only when its
    /// figures change (its group 39 record is written at every refusal).
    ring_refusal_named: Option<String>,
    /// **The streaming rings' bytes the standing promises were priced at and that are not made yet**: a promise prices its
    /// rings and makes none (they are made at the first batch that leaves a block in the store, `admit_rings`); the bytes
    /// past the rings made are held in the device's ledger beside the promised records (`records_still_wanted`), so no
    /// block backed in between takes them, until the rings are made or no promise streams.
    rings_priced: u64,
    /// The prefix handles (groups 28 and 29).
    shares: crate::plugin::sharing::PrefixShares,
    /// The publications whose write-through the next settled word starts ([`Self::start_write_throughs_due`]).
    write_throughs_due: Vec<PrefixShareRepr>,
    /// Seats with a verified run waiting for its commit: the position the run started at, its length and the verify
    /// pass it was verified in (group 22).
    pending: BTreeMap<usize, (usize, usize, u64)>,
    /// The verify passes run so far, which number the pending runs' passes.
    verify_passes: u64,
    /// The verify lanes the engine allocated at the seal and its seats share (`limits.verify_lanes`), or `None` for an
    /// engine with no recurrent state, whose runs need no lane (group 22).
    verify_lanes: Option<usize>,
    /// The transfer image in flight (group 30).
    transfer: transfer::NvidiaTransferState,
    /// The seat image in flight (ABI 49 group 43): the last export query and the import being received.
    seat_image: seat_image::NvidiaSeatImageState,
    /// Group 44's book and the imports it took seats for ([`transfer_async::NvidiaTransfers`]).
    transfers: transfer_async::NvidiaTransfers,
    /// **Why the last compaction a record asked for was held back**, named on stderr once a reason.
    compaction_held_back: Option<&'static str>,
    /// **The last state-page shortage named on stderr** ([`Self::name_state_short`]).
    state_short_named: Option<String>,
    /// The decode step left in flight (ABI 36 group 35), at most one: [`flight`].
    flight: flight::NvidiaFlightSlot,
    /// **The ring marks of the step left in flight** (ADR-0069 amendment of 2026-12-05, decision 3), taken at its submit and
    /// committed at its collect; none on a pool of one lane.
    flight_marks: Vec<tenta_pool_runtime::LaneMark>,
    /// The chained greedy rounds left in flight (ABI 44 group 41), at most two: [`chained`].
    chained: chained::ChainedBook,
    /// The seats swapped out to host memory (group 16).
    parked: park::NvidiaParkedStore,
    /// Which seat ids are taken (ABI 41 group 38): by `acquire_seat`, or implicitly by a word that uses a seat nobody
    /// acquired (a host that does not call the group). An implicit seat gives its page back at `release_seat`; an
    /// acquired one keeps it until `retire_seat`.
    taken: Vec<SeatTaken>,
    /// The bytes of one seat's block-table row.
    table_row_bytes: u64,
    /// **The pool's one byte budget `P`** (the one-budget mode, ABI 50): what the key/value blocks, the recurrent state pages
    /// and the arenas' granule slack may hold mapped together; `None` under every other pool kind.
    budget: Option<NvidiaPoolBudget>,
    /// The tower attached to this model and what each seat took of it (ABI 38).
    images: Option<images::ImageSeats>,
    /// On a tower: the rows each paired text seat has consumed, which no window is appended after (ABI 38).
    tower_consumed: Option<std::sync::Arc<Vec<std::sync::atomic::AtomicUsize>>>,
    /// The key/value disk tier the pool opened below its store, `(bytes, sealed)` (ABI 66 role 21), `None` for none.
    disk_tier: Option<(u64, bool)>,
    /// The card the one-region rule holds now, in blocks (`None` where the store is not the tier): set at the hold and
    /// lowered by a drafter's ring ([`Self::attach_drafter`]).
    tier_card: Option<usize>,
    /// The disk tier the store was given for (one depth), its engine side opened once the budget's cut is read
    /// ([`Self::hold_the_store_for_one_region`]).
    pending_tier: Option<tenta_pool_runtime::deep_queue::DiskStoreAsk>,
    /// **The model's key in its card's record of steps in flight** ([`crate::driver::CardSteps`]): unique in the
    /// process.
    card_key: u64,
    /// **The wide prompt word's pass scratch record** ([`pass_scratch::ServedScratch`]), `None` where the engine's step
    /// buffers are whole.
    scratch: Option<pass_scratch::ServedScratch>,
    /// **The seats promised past the card whose prompt may still stage** (ADR-0069 amendment of 2026-12-09): each set by its
    /// new promise past the card and cleared by its first step of one row; the staging windows go back once none is left
    /// ([`Self::settle_staging_windows`]).
    staging_prompts: std::collections::BTreeSet<usize>,
    /// **The cut budget of the `prefill_rows` word being run** (ABI 80, ADR-0013 amendment of 2026-12-10): set around
    /// the word's call, `None` for a word that carries none.
    prompt_cut: Option<std::time::Duration>,
    /// **The seat the pool's warm-up promises** (the host's `warm_the_pool`: the whole served window first, halved while
    /// short, one chunk, then given back): set by a seat's first promise of the whole window, cleared by a promise of
    /// nothing, its release or its retirement (the host's warm-up releases and retires its seat, and a lone request takes
    /// the same id next). Its
    /// promise keeps the drafter's short, so it halves to one its draft and verify passes run beside a context; a request's
    /// promise is its prompt's, never the window first.
    warm_up_seat: Option<usize>,
    /// **The seat whose fresh promise `promise_room` is making**: every `reserve_backed` of it weighs it as a new live
    /// seat (`SeatPool::store_promise_drafts`), the one after its rings are priced too, where the seat already counts as
    /// admitted.
    fresh_promise: Option<usize>,
}

impl<E: StepEngine> ServedModel<E> {
    /// The engine of `shape` opened with `limits`, and a pool of its seats with nothing mapped.
    pub(crate) fn new(
        mut engine: E,
        shape: &EngineShape,
        limits: &EngineLimits,
    ) -> NvidiaResult<Self> {
        if limits.max_rows == 0 || shape.vocabulary == 0 {
            return Err(NvidiaRefusal::Empty);
        }
        // an engine laid out by lanes (Gemma 4's ring lanes, the dense engine's) holds a table region a lane of each seat;
        // its rings are bound for its widest pass, [`EngineLimits::max_rows`], until the seal binds the host's word
        // ([`Self::bind_word`])
        let lanes = (engine.kv_lanes(), limits.max_rows);
        let mut seats = match engine.pool_block_bytes() {
            Some(block_bytes) => NvidiaSeatPool::in_lanes(
                limits.seats,
                limits
                    .max_blocks
                    .checked_mul(crate::engine::CUDA_POOL_BLOCK_POSITIONS as usize)
                    .ok_or(NvidiaRefusal::TooLarge)?,
                limits.pool_blocks,
                block_bytes,
                lanes,
                engine.table_block_positions(),
            )?,
            None => NvidiaSeatPool::for_engine_in(shape, limits, engine.kv_e4m3(), lanes)?,
        };
        // A seat with no snapshot page has no state that folds positions: a cut inside it is exact.
        let recurrent = engine.snapshot_page_bytes() > 0;
        seats.set_rewinds(!recurrent);
        let verify_lanes = recurrent.then_some(limits.verify_lanes);
        if verify_lanes.is_some_and(|lanes| lanes > 0) {
            // allocated here, at the seal, so a card that cannot hold the lanes refuses the load and a verify never
            // allocates
            engine
                .enable_verify(limits.verify_lanes)
                .map_err(|_| NvidiaRefusal::OutOfDeviceMemory)?;
        }
        // the decode row counts of the padded list (`engine::warm_counts`), recorded at the seal and
        // not on a served step's first use of each; a card short of room records fewer, the rest on first use or eager
        let warm = crate::engine::warm_graph_rows(limits);
        if warm > 0 {
            engine
                .record_decode_graphs(warm)
                .map_err(|error| NvidiaRefusal::NotComputed(error.0))?;
        }
        // a row a lane of the seat
        let table_row_bytes = 4 * limits.max_blocks as u64 * seats.lanes() as u64;
        Ok(Self {
            engine,
            seats,
            vocabulary: shape.vocabulary as usize,
            max_rows: limits.max_rows,
            pass_rows: limits.logit_rows(),
            prefix_budget: 0,
            ring_refusal_named: None,
            rings_priced: 0,
            shares: crate::plugin::sharing::PrefixShares::default(),
            write_throughs_due: Vec::new(),
            flight: flight::NvidiaFlightSlot::default(),
            flight_marks: Vec::new(),
            chained: chained::ChainedBook::default(),
            pending: BTreeMap::new(),
            verify_passes: 0,
            verify_lanes,
            transfer: transfer::NvidiaTransferState::default(),
            seat_image: seat_image::NvidiaSeatImageState::default(),
            transfers: transfer_async::NvidiaTransfers::default(),
            compaction_held_back: None,
            state_short_named: None,
            parked: park::NvidiaParkedStore::default(),
            taken: vec![SeatTaken::Free; limits.seats],
            table_row_bytes,
            budget: None,
            images: None,
            tower_consumed: None,
            disk_tier: None,
            tier_card: None,
            pending_tier: None,
            card_key: next_card_key(),
            scratch: None,
            staging_prompts: std::collections::BTreeSet::new(),
            prompt_cut: None,
            warm_up_seat: None,
            fresh_promise: None,
        })
    }

    /// **Binds a seat pool of ring lanes to the host's prompt word of `word_rows` rows of one seat** (Gemma 4's ring lanes,
    /// ADR-0069 amendment of 2026-12-05, decision 4): each ring's promise is cut for it, at most the engine's widest pass,
    /// [`EngineLimits::max_rows`] (the rows one pass carries: a seat's piece is mapped whole before its passes run and its
    /// mark taken for the piece, so a word past a pass is a ring the shared rule does not bound). Nothing for an engine of
    /// one lane. Asked at the seal, before a store or the one byte budget's extents.
    ///
    /// # Errors
    /// As [`NvidiaSeatPool::bind_word`]: a word the rings cannot be cut for refuses the load by name.
    pub(crate) fn bind_word(&mut self, word_rows: usize) -> NvidiaResult<()> {
        let Some(lanes) = self.engine.kv_lanes() else {
            return Ok(());
        };
        self.seats.bind_word(lanes, word_rows, self.max_rows)
    }

    /// **Offers a seat pool of ring lanes every prompt word from `floor` to the bound word** (the coordinator's ruling of
    /// 2026-12-08, [`NvidiaSeatPool::offer_floor`]): a request is seated at the widest its promise fits when it is seated
    /// (`reserve_seat`). Nothing for an engine of one lane. Asked at the seal right after [`Self::bind_word`].
    ///
    /// # Errors
    /// As [`NvidiaSeatPool::offer_floor`].
    pub(crate) fn offer_floor(&mut self, floor: usize) -> NvidiaResult<()> {
        let Some(lanes) = self.engine.kv_lanes() else {
            return Ok(());
        };
        self.seats.offer_floor(lanes, floor)
    }

    /// **The keep tail once more than one seat is promised** (`NvidiaSeatPool::narrow_keep_tail`): one step of
    /// `rows` rows' blocks and one more.
    pub(crate) fn narrow_keep_tail(&mut self, rows: usize) {
        self.seats
            .narrow_keep_tail(rows.div_ceil(self.seats.block()) + 1);
    }

    /// **Gives the seat pool the engine's host store** of `slots` slots (plan role `kv-host-store`): a seat that needs a block
    /// while the card's are spent spills blocks into it by `rule` in the one spill order. **An engine whose device copies
    /// its blocks** ([`StepEngine::spills_on_its_device`]: one card's engine that streams a store) spills through the shared room road
    /// (`SeatPool::card_room_for`); a tensor group's ranks spill on their own road ([`NvidiaSeatPool::map_spilling`]).
    ///
    /// # Errors
    /// As [`NvidiaSeatPool::add_store`].
    pub(crate) fn add_store(
        &mut self,
        slots: usize,
        rule: crate::plugin::seats::SpillRule,
    ) -> NvidiaResult<()> {
        self.seats.add_store(slots, rule)?;
        if self.engine.spills_on_its_device() {
            self.seats.spill_on_the_card();
            // **a pool of lanes on one whole card spills and fills a published prefix's blocks with its seat's** (AMD's
            // rule for the engine that serves Gemma 4), the handles renamed after the moves (`Self::rename_spilled_blocks`):
            // its seats' handles already name store slots, and a long prompt's decode fills them back. A pool of one lane
            // keeps them on the card, as AMD's dense engine does: its handles name card blocks alone (`share`), and a
            // spilled prefix there is demoted from the store under the next request's decode (Bielik 7B's 9.4K decode
            // 5 % slower)
            if self.seats.lanes() > 1 {
                self.seats.table_mut().spill_frozen_blocks();
            }
        }
        Ok(())
    }

    /// **Opens the key/value disk tier below the pool's host store** (ABI 66 role 21, the ADR-0069 amendment of
    /// 2026-11-23): on one card's engine whose spills are the shared room road's, the table's deep slots behind its
    /// store's and the engine's queue over them (`engine::deep_store`). **Where the store is the tier** (one depth,
    /// decision 9: an engine whose [`StepEngine::one_depth`] answers, the GB10 with no host store) the tier is the pool's
    /// store itself ([`Self::open_store_as_the_tier`]), opened before the pool is cut in extents. `false`, named on stderr,
    /// where the pool holds no store on such an engine (a tensor group stays the counted exception and cuts no tier).
    ///
    /// # Errors
    /// The engine's refusal of the tier (a directory that takes no unnamed file, a seal with no key).
    pub(crate) fn open_disk_tier(
        &mut self,
        ask: &tenta_pool_runtime::deep_queue::DiskStoreAsk,
    ) -> NvidiaResult<bool> {
        if let Some(one) = self.engine.one_depth().map_err(not_computed_tier)? {
            return self.open_store_as_the_tier(ask, one);
        }
        if !self.engine.spills_on_its_device() || self.seats.spill_rule().is_none() {
            eprintln!(
                "tenta-backend-nvidia kv_disk_store asked={} slots=0 cut=\"the pool's spills are not one card's shared \
                 room road over a host store\"",
                ask.bytes
            );
            return Ok(false);
        }
        let opened = self
            .engine
            .open_disk_tier(self.seats.table_mut(), ask)
            .map_err(|error| {
                // the refusal's text does not reach the host's line: the seal names its cause here
                eprintln!("tenta-backend-nvidia open_disk_tier refused: {}", error.0);
                NvidiaRefusal::NotComputed(error.0)
            })?;
        self.disk_tier = opened.then_some((ask.bytes, ask.sealed));
        if opened {
            // a deep id lies past every lane's reservation: the stored lanes are read where they lie
            self.engine
                .drop_store_lanes()
                .map_err(engine_failed("engine-store-lanes"))?;
            self.seats
                .shared_mut()
                .hold_for_stored_blocks(tenta_pool_runtime::StoredHold::default());
        }
        Ok(opened)
    }

    /// **Maps the stored blocks' card parts the pool holds room for and lands those already stored** (ADR-0069 amendment
    /// of 2026-12-13) before the room road reads the budget: what is mapped leaves the hold's wanted bytes and enters the
    /// account's, so the road's free card is the same either way; nothing is mapped or landed while a seat writes its
    /// prompt (its room is held among its spills); with
    /// the store quiet (no slot held, no mirror, no spill job) what lies past the hold goes back.
    ///
    /// # Errors
    /// The engine's refusal.
    fn hold_store_lanes(&mut self) -> NvidiaResult<()> {
        // the engine states the hold (a stored block's indexer lanes kept on the card) wherever the pool holds none: a
        // pool cut again keeps the word, and a disk tier's open drops the engine's lanes, so it states nothing after
        if self.seats.shared().stored_hold().bytes == 0 {
            let (Some((bytes, granule_slots, covered_slots)), Some(block_bytes)) = (
                self.engine.stored_lane_hold(),
                self.engine.pool_block_bytes(),
            ) else {
                return Ok(());
            };
            self.seats
                .shared_mut()
                .hold_for_stored_blocks(tenta_pool_runtime::StoredHold::of(
                    bytes,
                    granule_slots,
                    covered_slots,
                    block_bytes,
                ));
        }
        // the room is held all along (the prompt's spills keep it free), the lanes mapped and landed once no seat writes
        // its prompt: a prompt's pass makes no map and lands nothing
        // and no granule is mapped past what the budget leaves beside every record the promised seats still want
        let writing = !self.staging_prompts.is_empty();
        let records = tenta_pool_runtime::RecordDemand::records_still_wanted(self, None, false);
        let account = self
            .budget
            .as_ref()
            .and_then(|budget| budget.account.clone());
        let pool = self.seats.shared_mut();
        let slots = if writing {
            0
        } else {
            pool.stored_hold_map_slots(account.as_deref(), records)
        };
        let extent = pool.table.store_extent();
        let quiet = pool.table.store_held() == 0
            && pool.table.mirrored_slots() == 0
            && pool.spill_jobs.is_empty();
        let spill_jobs = &mut pool.spill_jobs;
        let backed = self
            .engine
            .hold_store_lanes(slots, quiet, extent, &mut || spill_jobs.next_id())
            .map_err(engine_failed("engine-store-lanes"))?;
        self.seats.shared_mut().note_stored_hold_backed(backed);
        Ok(())
    }

    /// **Opens the pool's store as the key/value disk tier** (one depth, `engine::tier_store`): the store's slots are the
    /// whole slots of every arena `ask`'s bytes hold ([`crate::engine::tier_store::tier_store_slots`]), the table's store
    /// spilled by `one`'s rule through the shared room road; the engine's tier over the store's whole range is opened after
    /// the budget's cut, with the one-region rule ([`Self::hold_the_store_for_one_region`]). Asked of a pool with a store,
    /// or one cut in extents already, it is refused with nothing changed; `false`, named on stderr, for bytes that hold
    /// no slot.
    ///
    /// # Errors
    /// The pool's refusal of the store, or the engine's of the tier.
    fn open_store_as_the_tier(
        &mut self,
        ask: &tenta_pool_runtime::deep_queue::DiskStoreAsk,
        one: crate::engine::tier_store::OneDepth,
    ) -> NvidiaResult<bool> {
        if self.seats.spill_rule().is_some() || self.seats.in_extents() {
            return Err(NvidiaRefusal::NotComputed(
                "the store that is the key/value disk tier is given to a pool with no store, before its extents"
                    .to_owned(),
            ));
        }
        let first = u32::try_from(self.seats.pool_blocks()).map_err(|_| NvidiaRefusal::TooLarge)?;
        let slots = crate::engine::tier_store::tier_store_slots(ask.bytes, one.slot_bytes, first);
        if slots == 0 {
            eprintln!(
                "tenta-backend-nvidia kv_disk_store asked={} slots=0 slot_bytes={} cut=\"the bytes hold no slot of every \
                 arena\"",
                ask.bytes, one.slot_bytes
            );
            return Ok(false);
        }
        // a ring of bounce-set slots holds one split at least: refused by name before the store is given, nothing opened
        let ring_most = crate::plugin::placement::STREAM_RING_SLOTS;
        if crate::engine::tier_store::bounce_set_slots(
            slots,
            one.window_blocks,
            ring_most,
            one.quantum,
        )
        .is_none()
        {
            return Err(NvidiaRefusal::NotComputed(
                crate::engine::tier_store::one_depth_sets_refusal(
                    one.window_blocks,
                    ring_most,
                    one.quantum,
                ),
            ));
        }
        self.seats.add_store(
            slots as usize,
            crate::plugin::seats::SpillRule {
                keep: one.keep,
                quantum: one.quantum,
            },
        )?;
        // the engine's tier (its file, its bounce sets, its streaming) opens after the budget's cut, once the floor is read
        // against the card that cut backs (`Self::hold_the_store_for_one_region`): a refusal there opens nothing
        self.pending_tier = Some(ask.clone());
        Ok(true)
    }

    /// **The one-region rule's `(card_blocks, floor_blocks)`** ([`Self::hold_the_store_for_one_region`]): the card the
    /// budget can ever back for one live request beside one seat's own records, and the tiered request's floor.
    ///
    /// `ring` is one seat's drafter ring as a record of `P` (zero without a drafter).
    ///
    /// # Errors
    /// A pool not under the one byte budget.
    fn one_region_rule(&self, ring: u64) -> NvidiaResult<(usize, usize)> {
        let Some(budget) = self.budget.as_ref() else {
            return Err(NvidiaRefusal::NotComputed(
                "the store that is the key/value disk tier is held under the one byte budget"
                    .to_owned(),
            ));
        };
        let card_blocks = self.tier_card_under(budget.p, budget.block_bytes, ring);
        let floor_blocks = self.seats.spill_rule().map_or(1, |rule| {
            crate::engine::tier_store::tier_floor_blocks(rule.keep)
        });
        Ok((card_blocks, floor_blocks))
    }

    /// **The card `p` backs one request of blocks of `block_bytes`** beside the seal's records, one seat's own (its page,
    /// its drafter `ring`, its shadow: a verify lane or a prompt cut's page) and the slack, at most the table's card
    /// ([`crate::engine::tier_store::tier_card_blocks`]).
    fn tier_card_under(&self, p: u64, block_bytes: u64, ring: u64) -> usize {
        crate::engine::tier_store::tier_card_blocks(
            p,
            (
                self.engine.one_budget_state_mapped(),
                crate::engine::tier_store::one_seat_records(
                    self.engine.state_page_bytes(),
                    ring,
                    self.engine.one_budget_shadow_record(),
                ),
                self.engine.one_budget_fixed_slack(),
            ),
            block_bytes,
            self.seats.pool_blocks(),
        )
    }

    /// **Holds the store that is the tier to one region at a time** (decision 9, `BlockTable::hold_the_store_for_one_region`)
    /// over the card the pool's budget can ever back ([`crate::engine::tier_store::tier_card_blocks`]: `P` beside the
    /// records the seal holds whole, one seat's own records (its state page, its drafter ring, its shadow where
    /// that is a record) and the arenas' slack, at most the table's card). **The tiered request's floor is the spill
    /// rule's keep tail** ([`crate::engine::tier_store::tier_floor_blocks`]): what it holds on the
    /// card above it gives way to the requests the card holds. **A drafter attaches after the seal**, so its ring reads
    /// zero here and [`Self::attach_drafter`] lowers the card by it (`BlockTable::narrow_tier_card`). Called once the pool
    /// is cut in extents of the budget, where the store was given for the tier: a floor the card cannot hold refuses the
    /// start by name ([`crate::engine::tier_store::tier_floor_refusal`]) before the engine's tier opens; past it the
    /// engine opens the tier and the table holds the rule. Nothing where the store was not given for the tier.
    ///
    /// # Errors
    /// A pool not under the one byte budget, a floor the card cannot hold, the engine's refusal of the tier, or the
    /// table's refusal of the rule.
    pub(crate) fn hold_the_store_for_one_region(&mut self) -> NvidiaResult<()> {
        let Some(ask) = self.pending_tier.as_ref() else {
            return Ok(());
        };
        let (card_blocks, floor_blocks) =
            self.one_region_rule(self.engine.one_budget_ring_record())?;
        // **a floor the card cannot hold refuses the start by name** (the coordinator's ruling on 3d), read against the
        // card the budget's cut backs, before the engine opens anything of the tier (no file, no bounce set)
        if card_blocks < floor_blocks {
            return Err(NvidiaRefusal::NotComputed(
                crate::engine::tier_store::tier_floor_refusal(floor_blocks, card_blocks),
            ));
        }
        let ask = ask.clone();
        self.engine
            .open_store_as_the_tier(
                self.seats.table_mut(),
                &ask,
                crate::plugin::placement::STREAM_RING_SLOTS,
            )
            .map_err(not_computed_tier)?;
        self.pending_tier = None;
        self.seats.spill_on_the_card();
        self.disk_tier = Some((ask.bytes, ask.sealed));
        self.seats
            .table_mut()
            .hold_the_store_for_one_region(card_blocks, floor_blocks)
            .map_err(|refusal| {
                NvidiaRefusal::NotComputed(format!(
                    "the store that is the key/value disk tier, held to one region over {card_blocks} card blocks \
                     with a floor of {floor_blocks}: {refusal:?}"
                ))
            })?;
        eprintln!(
            "tenta-backend-nvidia kv_disk_store depth=one one_region_card_blocks={card_blocks} \
             floor_blocks={floor_blocks} store_slots={}",
            self.seats.store_slots()
        );
        self.tier_card = Some(card_blocks);
        Ok(())
    }

    /// The key/value disk tier the pool opened, `(bytes, sealed)`, `None` for none (the effective plan's role 21).
    pub(crate) const fn disk_tier(&self) -> Option<(u64, bool)> {
        self.disk_tier
    }

    /// Whether the engine holds verify lanes its runs share (an engine with recurrent state; the effective plan's
    /// `verify-lanes`).
    pub(crate) const fn holds_verify_lanes(&self) -> bool {
        self.verify_lanes.is_some()
    }

    /// **Puts the model's pool under one byte budget `p`** (the one-budget pool kind, ABI 50): the engine hands the shared
    /// pool manager a device whose pool is backed in extents (the hybrid or the dense engine on one card, with a host store
    /// or without: a seal gives the store before this call), and the seat pool is cut in those extents (ADR-0069 N1:
    /// [`NvidiaSeatPool::back_in_extents`], the extents the mapped frontier holds counted backed, the account's cap the
    /// pool's): its table hands out what the backed extents hold, promises and steps back more from the budget (`back_kv`,
    /// `back_kv_past_records`, and a step's room the shared `card_room_for`, which spills into the store only where `P`
    /// backs no more) and the room roads give extents back, every record a grant of the account. A pool not backed in
    /// extents is refused before anything is taken; one with no pool device (an encoder) has its block limit cut from `p`
    /// once ([`Self::hold_fixed_under_budget`]).
    ///
    /// # Errors
    /// [`NvidiaRefusal::OutOfDeviceMemory`] when the budget leaves no block or a held block lies past the backed extents,
    /// [`NvidiaRefusal::TooLarge`] for an engine with no key/value pool block cost, [`NvidiaRefusal::NotComputed`] for a
    /// pool not backed in extents.
    pub(crate) fn hold_under_budget(&mut self, p: u64, cap: Option<u64>) -> NvidiaResult<()> {
        let block_bytes = self.seats.block_bytes();
        if block_bytes == 0 {
            return Err(NvidiaRefusal::TooLarge);
        }
        let in_flight = self.pool_in_flight();
        if matches!(self.engine.pool_device(in_flight), ServedPoolDevice::None) {
            return self.hold_fixed_under_budget(p, cap, block_bytes);
        }
        let Some(extents) = self.engine.pool_extents().filter(|_| {
            tenta_pool_runtime::PoolArena::caps(&self.engine.pool_device(in_flight)).extents
        }) else {
            return Err(NvidiaRefusal::NotComputed(
                "a one-budget pool is backed in extents".to_owned(),
            ));
        };
        let account = self.engine.join_device_ledger(p)?;
        // **a model's `@budget` caps its own account** (ABI 52, AMD's decision of 2026-11-16): the device's ledger keeps one
        // `P`, and this model's maps never pass the cap, its pool's block limit cut from the smaller of the two
        if let (Some(cap), Some(account)) = (cap, account.as_ref()) {
            account.cap(cap);
        }
        self.budget = Some(NvidiaPoolBudget {
            p: cap.map_or(p, |cap| p.min(cap)),
            block_bytes,
            account,
        });
        let geometry = tenta_pool_runtime::PoolArena::geometry(&self.engine.pool_device(in_flight));
        self.seats.back_in_extents(extents, &geometry, cap)
    }

    /// **Puts a pool with no pool device under `p` once** (an encoder: no state page and no ring of `P`): its blocks past
    /// what `p` (or the cap) holds are kept out of every seat's reach. An encoder that runs long inputs in passes joins the
    /// card's ledger for its key/value region, so the region's maps are grants of `p` (the cap capping the account); any
    /// other holds no account, and nothing is backed or given back after.
    ///
    /// # Errors
    /// [`NvidiaRefusal::OutOfDeviceMemory`] for a limit a held block or a promise forbids.
    fn hold_fixed_under_budget(
        &mut self,
        p: u64,
        cap: Option<u64>,
        block_bytes: u64,
    ) -> NvidiaResult<()> {
        let account = self.engine.join_device_ledger(p)?;
        if let (Some(cap), Some(account)) = (cap, account.as_ref()) {
            account.cap(cap);
        }
        let budget = NvidiaPoolBudget {
            p: cap.map_or(p, |cap| p.min(cap)),
            block_bytes,
            account,
        };
        self.engine.bound_encode_by_pool(budget.p);
        let limit = budget
            .block_limit(
                self.engine.one_budget_state_mapped(),
                self.engine.one_budget_fixed_slack(),
            )
            .max(1);
        self.seats
            .limit_blocks(limit.min(self.seats.pool_blocks()))?;
        self.budget = Some(budget);
        Ok(())
    }

    /// **Makes the room the drafter's ring records `slots` would take, before the word's pass takes them** (the one byte
    /// budget; the ring room's host road): the engine answers what the rings the seats without one would back ask of the
    /// pool ([`StepEngine::dflash_ring_room_wanted`]) and [`make_ring_room_in`] gives that room back, so the pool's backing,
    /// the ledger and the seat pool's limit move together; the engine never trims its pool for a ring itself. Called
    /// before every engine call whose pass or take can take a ring, after the word's table rows are written (so the rows'
    /// blocks are the floor): every pass ([`Self::stepped`]: the decode and prompt steps, `prefill_rows`, the verify road),
    /// the mixed road's `step_runs`, `draft`, the ring a promise's grant takes ahead (`reserve_seat`) and every road that
    /// starts a seat's drafter context (a prefix attached, an image or a parked seat brought back). The asynchronous and
    /// chained steps take no ring: an engine with a drafter never defers or chains a step. A tensor group's and a span's ranks
    /// hold no ring records of `P` (their rings are counted at attach) and answer no room. Where nothing is wanted nothing
    /// moves.
    ///
    /// # Errors
    /// As [`make_ring_room_in`]: the give-back's refusal is the word's.
    pub(crate) fn make_ring_room(
        &mut self,
        slots: impl IntoIterator<Item = usize>,
    ) -> NvidiaResult<()> {
        let in_flight = self.pool_in_flight();
        make_ring_room_in(&mut self.engine, &mut self.seats, in_flight, slots)
    }

    pub(crate) const fn engine(&self) -> &E {
        &self.engine
    }

    #[cfg(test)]
    pub(crate) const fn engine_mut(&mut self) -> &mut E {
        &mut self.engine
    }

    pub(crate) const fn seats(&self) -> &NvidiaSeatPool {
        &self.seats
    }

    /// Bytes one logits row occupies (`vocabulary` little-endian `f32`s).
    pub(crate) const fn row_bytes(&self) -> usize {
        self.vocabulary * 4
    }

    /// **Holds ahead in the device's ledger what the standing promises will still map** ([`Account::hold_ahead`]), where the
    /// pool is under one byte budget with an account; nothing elsewhere. The pool is backed in extents and backs a
    /// promise's blocks at its grant, so what is held is the records the promised seats will still map (the shared
    /// `SeatPool::hold_promised_records`).
    ///
    /// [`Account::hold_ahead`]: tenta_cache::device_ledger::Account::hold_ahead
    fn hold_promises(&self) -> Result<(), tenta_cache::one_budget::Shortfall> {
        let Some(account) = self
            .budget
            .as_ref()
            .and_then(|budget| budget.account.as_ref())
        else {
            return Ok(());
        };
        self.seats
            .shared()
            .hold_promised_records(Some(account), self)
    }

    /// **A fresh promise the hold refuses for its verify records alone runs undrafted** (the series review's H1, the
    /// coordinator's rule of 2026-12-12): its shadow is struck from the records the hold states and the hold is asked
    /// again; where that holds, the seat's drafter is left out (its texts at `T = 0` are the drafted ones), else its
    /// drafting mark is restored and `short` answered. Only a seat promised afresh in this call, never the pool
    /// warm-up's (it measures its draft and verify passes), and only a seat that still drafts.
    fn hold_undrafted(
        &mut self,
        seat: usize,
        short: tenta_cache::one_budget::Shortfall,
    ) -> Result<(), tenta_cache::one_budget::Shortfall> {
        if self.fresh_promise != Some(seat)
            || self.warm_up_seat == Some(seat)
            || tenta_pool_runtime::RecordDemand::verify_records_of(&*self, seat) == 0
        {
            return Err(short);
        }
        self.engine.state_draft(seat, false);
        if self.hold_promises().is_err() {
            self.engine.state_draft(seat, true);
            return Err(short);
        }
        self.engine.drafter_leave_out(seat, true);
        eprintln!(
            "tenta-backend-nvidia drafter_left_out seat={seat} reason=its-verify-records-lack-the-hold"
        );
        Ok(())
    }

    /// **Whether another workspace shares this one's card budget** (under one byte budget with an account).
    fn shares_its_card(&self) -> bool {
        self.budget
            .as_ref()
            .and_then(|budget| budget.account.as_ref())
            .is_some_and(|account| account.shared())
    }

    /// **Gives the pool's tail back to the device's ledger** (the memory plan's A12, point 2: a block a release or a cut gives
    /// back below the backed extents returns nothing to another model of the card until its extent is given back), after
    /// holding the promises again. Under one byte budget with an account shared with another workspace of the card only.
    ///
    /// # Errors
    /// A driver refusal while unmapping.
    fn trim_released(&mut self) -> NvidiaResult<()> {
        // the stored lanes past what the store still holds go back with the store quiet (a landing in flight waited for)
        self.hold_store_lanes()?;
        // the promises that stand are held as they are (a cut or a dropped prefix moves their reach), also where the early
        // return below trims nothing
        let _ = self.hold_promises();
        // a workspace alone on its card keeps its tail mapped: nobody can take it, and a trim would only be mapped again by
        // the next growth (the Mac's review: a trim beside a growth step ping-pongs every request)
        if !self.shares_its_card() {
            return Ok(());
        }
        // **the drafter's spare rings past the one kept go back to the card's budget** (ruling 2's trim,
        // `SPARE_RECORDS_KEPT`): another workspace of the card may want them
        let _ = self.engine.dflash_trim_spare_rings();
        // and so does the pass scratch a chunk run left as the spare (`give_run_scratch`)
        self.give_back_pass_scratch(false)?;
        self.trim_shared_tail()
    }

    /// **A promise of `positions` for `seat`, backed where it lacks room** ([`NvidiaSeatPool::reserve`], AMD's
    /// `reserve_sequence`): on a pool backed in extents a shortfall backs the blocks it lacks from the budget (`back_kv`)
    /// and is asked once more; a promise still refused answers the room `P` really backs for the seat
    /// (`SeatPool::one_budget_room`, less the records the seat will still take, never the whole ask). On the block limit's
    /// road the plain promise.
    ///
    /// # Errors
    /// The seat pool's refusal of the seat, or the device's of a map.
    fn reserve_backed(&mut self, seat: usize, positions: usize) -> NvidiaResult<BlocksShort> {
        let live = self.seats.admitted();
        let before = self
            .seats
            .promised_positions()
            .get(seat)
            .copied()
            .unwrap_or(0);
        // (a request's first promise may draft again, whatever the seat's last request did: left out, or let go by the
        // host's gate, ABI 86)
        if before == 0 && positions > 0 {
            self.engine.drafter_leave_out(seat, false);
            self.engine.dflash_take_in(seat);
            self.engine.state_draft(seat, true);
        }
        let short = self.reserve_in_extents(seat, positions)?;
        // **the drafter's context is promised with the blocks** (AMD's `reserve_sequence`, the one-pool rule of
        // 2026-12-08): where the budget cannot hold the promised seats' contexts the promise is taken back and the room it
        // lacks answered, which the host's room road makes as for any block (a cached prefix dropped, an idle seat spilled,
        // or a wait). **Where nothing could give that room, the request drafts nothing instead** (the 3090's lone 32K
        // prompt of 2026-12-11 beside a written `--drafter on`, refused 400 for the eight blocks its context lacked while
        // its key/value blocks went to the host store): no other seat is promised, no prefix is cached and no idle seat
        // holds a record, so the context, never the request, gives way, as a ring does. The warm-up's seat keeps the short
        // (`warm_up_seat`): it halves its promise and measures its draft and verify passes beside a context (left out, it
        // measured no transient memory where those passes take 172 MB)
        let mut lacking = if short.is_none() {
            self.drafter_room_short()?
        } else {
            None
        };
        if lacking.is_some()
            && positions > 0
            && self.warm_up_seat != Some(seat)
            && self
                .seats
                .promised_positions()
                .iter()
                .enumerate()
                .all(|(other, &promised)| other == seat || promised == 0)
            && self.seats.cached_only() == 0
            && self.idle_record_bytes(seat) == 0
        {
            self.engine.drafter_leave_out(seat, true);
            eprintln!(
                "tenta-backend-nvidia drafter_left_out seat={seat} positions={positions} reason=its-context-lacks-room"
            );
            lacking = self.drafter_room_short()?;
        }
        if let Some(lacking) = lacking {
            self.seats.reserve(seat, before)?;
            return Ok(Some(lacking));
        }
        // **a seat promised past the card backs the card first** (AMD's `reserve_sequence`, ADR-0069 amendment of
        // 2026-12-08, decision 6): its full lanes' promise counts the store, so the promise backed nothing; as much of
        // what its lanes still map as the budget backs is backed now, so its blocks land on the card before any spills
        if short.is_none() && self.seats.in_extents() {
            self.back_for_step(self.seats.past_card_unbacked(seat))?;
        }
        // **a promise against the host store holds every live seat's keep tail on the card** (AMD's `reserve_sequence`, the
        // shared `SeatPool::store_promise_shortfall`): a new live seat is promised only while every promised seat's keep
        // tail fits what the card can give (its free blocks, what the budget still backs past the promised seats'
        // records and what the seats can spill below their tails); else the promise is taken back and the shortfall
        // answered
        // **and its request drafts only where the budget holds its verify records too** (the shared
        // `SeatPool::store_promise_drafts`, the coordinator's rule of 2026-12-12): where they alone are short the seat is
        // promised undrafted, its shadow and ring never taken (its texts at T = 0 are the drafted ones; the drafter's own
        // memory stays placed)
        if short.is_none()
            && positions > 0
            && self.seats.in_extents()
            && (self.seats.admitted() > live || self.fresh_promise == Some(seat))
        {
            match self.seats.shared().store_promise_drafts(
                seat,
                self.account(),
                (self.seats.spill_keep(), self.seats.seats()),
                &*self,
                &*self,
            ) {
                Ok(true) => {}
                // the pool warm-up's seat measures its draft and verify passes (left undrafted, it would measure no
                // transient memory of theirs): it keeps the short and halves its promise, as for its drafter's context
                Ok(false) if self.warm_up_seat == Some(seat) => {
                    let shortfall = self.seats.shared().store_promise_shortfall(
                        seat,
                        self.account(),
                        (self.seats.spill_keep(), self.seats.seats()),
                        &*self,
                        &*self,
                    );
                    if let Some(shortfall) = shortfall {
                        self.seats.reserve(seat, 0)?;
                        return Ok(Some(shortfall));
                    }
                }
                Ok(false) => {
                    self.engine.state_draft(seat, false);
                    self.engine.drafter_leave_out(seat, true);
                    eprintln!(
                        "tenta-backend-nvidia drafter_left_out seat={seat} positions={positions} \
                         reason=its-verify-records-lack-room"
                    );
                }
                Err(shortfall) => {
                    self.seats.reserve(seat, 0)?;
                    return Ok(Some(shortfall));
                }
            }
        }
        Ok(short)
    }

    /// **Whether the budget holds Gemma 4's drafter's contexts of the promised seats** (AMD's `drafter_room_short`): their
    /// bytes still wanted are mapped now where the budget has them (no pass maps them); where it does not, the free top
    /// key/value extents are given back for them (the records' own road, `give_back_kv_for`), and what is still short is
    /// answered as `(wanted, room)` blocks of the pool, for the host's room road. `None` where they fit, outside the one
    /// budget, and without such a drafter.
    ///
    /// # Errors
    /// The device's refusal of an unmap of the give.
    fn drafter_room_short(&mut self) -> NvidiaResult<BlocksShort> {
        let Some(account) = self
            .budget
            .as_ref()
            .and_then(|budget| budget.account.clone())
        else {
            return Ok(None);
        };
        let promised = self.seats.promised_positions();
        let wanted = self.engine.drafter_contexts_wanted(&promised);
        if wanted == 0 || !self.seats.in_extents() {
            return Ok(None);
        }
        let mut free = tenta_pool_runtime::budget_free(Some(&account));
        if wanted > free {
            let in_flight = self.pool_in_flight();
            let mut device = self.engine.pool_device(in_flight);
            self.seats
                .shared_mut()
                .give_back_kv_for(&mut device, wanted - free, 0, true)?;
            free = tenta_pool_runtime::budget_free(Some(&account));
        }
        if wanted <= free && self.engine.back_drafter_contexts(&promised) {
            return Ok(None);
        }
        let wanted = self.engine.drafter_contexts_wanted(&promised);
        let free = tenta_pool_runtime::budget_free(Some(&account));
        if wanted <= free {
            return Ok(None);
        }
        let room = self.seats.free_blocks();
        let block = self.seats.block_bytes().max(1);
        Ok(Some((
            room + usize::try_from((wanted - free).div_ceil(block)).unwrap_or(usize::MAX),
            room,
        )))
    }

    /// [`Self::reserve_backed`]'s promise and its backing.
    fn reserve_in_extents(&mut self, seat: usize, positions: usize) -> NvidiaResult<BlocksShort> {
        let mut short = self.seats.reserve(seat, positions)?;
        if short.is_none() || !self.seats.in_extents() {
            return Ok(short);
        }
        // backed only past the records the promised seats still want (their pages, the rings priced and not made), which
        // the account's own hold does not keep from its own backing; a seat of several lanes is answered its whole lack a
        // room, so it is backed and asked again once a lane at most (`promise_backed`'s rule)
        for _ in 0..self.seats.lanes() {
            let Some((wanted, room)) = short else {
                break;
            };
            let _ =
                tenta_pool_runtime::back_kv_past_records(self, wanted.saturating_sub(room), false)?;
            short = self.seats.reserve(seat, positions)?;
        }
        let records =
            tenta_pool_runtime::RecordDemand::records_still_wanted(&*self, Some(seat), false);
        let account = self
            .budget
            .as_ref()
            .and_then(|budget| budget.account.as_deref());
        Ok(short.map(|(wanted, room)| {
            (
                wanted,
                self.seats
                    .shared()
                    .one_budget_room(room, account, records, 0)
                    .min(wanted.saturating_sub(1)),
            )
        }))
    }

    /// **Backs `lacking` more blocks for a step on a pool backed in extents** (ADR-0069 N1: `P` is backed first), from the
    /// budget past the records the promised seats still map (`back_kv_past_records`); nothing where nothing lacks or on
    /// the block limit's road. A backing that ends short leaves the step's mapping to answer the pool being dry.
    ///
    /// # Errors
    /// The device's refusal of a map, or the table's of its limit.
    fn back_for_step(&mut self, lacking: usize) -> NvidiaResult<()> {
        if lacking > 0 && self.seats.in_extents() {
            let _ = tenta_pool_runtime::back_kv_past_records(self, lacking, false)?;
        }
        Ok(())
    }

    /// **The account of the pool's one byte budget**, `None` outside it.
    fn account(&self) -> Option<&tenta_cache::device_ledger::Account> {
        self.budget
            .as_ref()
            .and_then(|budget| budget.account.as_deref())
    }

    /// **Gives the backed tail back where another workspace shares the card, on the shared relocation road** (a pool backed
    /// in extents, ADR-0069 N1; AMD's `trim_shared_tail`): every block held past the extents the blocks in use and promised
    /// need is moved below them, and every top extent no block is held in or promised from is given back, in one cut
    /// ([`Self::cut_moving`]). Where work still holds the pool's blocks ([`Self::blocks_held_still`]) nothing moves and only
    /// the top extents already empty go. The promises are held again over what stands.
    ///
    /// # Errors
    /// The cut's refusal: a wait or an unmap refused, or, once the table moved, the device's fencing class.
    fn trim_shared_tail(&mut self) -> NvidiaResult<()> {
        let Some(extents) = self.seats.shared().extents else {
            return Ok(());
        };
        let in_use = self
            .seats
            .held_anywhere()
            .saturating_add(self.seats.promised_unheld());
        let keep = extents.extents_for(in_use);
        let boundary = (extents.extents_for(self.seats.held_extent()) > keep
            && self.blocks_held_still().is_none())
        .then(|| extents.limit(keep));
        self.cut_moving(boundary, tenta_pool_runtime::Give::RoomPast(0))?;
        let _ = self.hold_promises();
        Ok(())
    }

    /// **One cut of the pool backed in extents over the engine's device** (`SeatPool::relocate_and_cut_moving`): every
    /// block held at or past `boundary` moved onto the lowest free block below it by NVIDIA's rule
    /// (`RelocationRule::RenumberBelow`: shared and frozen blocks too), the extents `give` names given back, the moved
    /// rows sent to the engine's table; the cut's moves then rename the prefix handles and the seat image being received,
    /// as the compaction's renames did. Answers the extents given back.
    ///
    /// # Errors
    /// As `SeatPool::relocate_and_cut_moving`: a refusal once the table moved is the device's fencing class.
    fn cut_moving(
        &mut self,
        boundary: Option<usize>,
        give: tenta_pool_runtime::Give,
    ) -> NvidiaResult<usize> {
        let started = std::time::Instant::now();
        // the blocks an import took (group 44's, and a synchronous one being received) stay where they stand: its later
        // windows write them there
        let chain_blocks = tenta_pool_runtime::MoveHolds::chain_blocks(self);
        // every committed spill's rename first: the cut's moves are renames of the blocks the handles name now
        self.rename_spilled_blocks();
        let cut = self.relocate_over_jobs(boundary, give, &chain_blocks)?;
        if !cut.moves.is_empty() {
            let moves: Vec<(u32, u32)> = cut.moves.iter().map(|one| (one.from, one.to)).collect();
            self.shares.renumber(&moves);
            self.seat_image.renumber(&moves);
            eprintln!(
                "tenta-backend-nvidia one_budget compaction moved_blocks={} below={} given_extents={} ms={:.2}",
                moves.len(),
                boundary.unwrap_or(0),
                cut.given,
                started.elapsed().as_secs_f64() * 1e3
            );
        }
        Ok(cut.given)
    }

    /// **Makes the room a record of `map` bytes asks of the pool backed in extents** (a state page; ADR-0069 N1's
    /// compaction for a record, on the shared relocation road): nothing where the budget's free bytes hold it; else the
    /// top extents whose bytes cover it beside them are given back (`Give::For`), the blocks held in them moved below first
    /// ([`Self::cut_moving`]), never below the extents the blocks the pool must keep on the card need
    /// ([`Self::blocks_kept_on_card`]): no more blocks move than the extents the record empties hold. Where a compaction would move blocks and work still holds them
    /// ([`Self::blocks_held_still`]), nothing moves and the reason is answered (named on stderr once a reason), as the
    /// block limit's road answers it.
    ///
    /// # Errors
    /// As [`Self::cut_moving`].
    fn record_room(&mut self, map: u64) -> NvidiaResult<Option<&'static str>> {
        let in_use = self.blocks_kept_on_card();
        self.record_room_beside(map, in_use)
    }

    /// **The card blocks a give-back must leave the pool**: those held and every promised block not yet held; beside a host
    /// store, which takes a promise's blocks past the card, those held and the keep tails the promised seats do not hold on
    /// the card yet (`SeatPool::keep_tails_against_the_card`).
    fn blocks_kept_on_card(&self) -> usize {
        let held = self.seats.held_anywhere();
        if self.seats.store_base().is_none() {
            return held.saturating_add(self.seats.promised_unheld());
        }
        let (tails, _) = self.seats.shared().keep_tails_against_the_card(
            None,
            self.seats.spill_keep(),
            self.seats.seats(),
            self,
        );
        held.saturating_add(tails)
    }

    /// **Spills the blocks that keep `map` bytes of records off the top extents** (AMD's `make_kv_room_for`, for a record of
    /// `P` as for a block): where the blocks kept on the card ([`Self::blocks_kept_on_card`]) reach past the extents the
    /// budget keeps once `map` is given back, the seats' oldest unshared card blocks spill to the store in the one spill
    /// order with no asker (idle, the tiered request's gives, live, pinned), each below its own keep tail and a member of
    /// the step (`writes`, `(seat, the position its step writes from)`) below the block it writes from too, so the
    /// compaction that follows gives the extents back. Nothing where the spills could not make the room (the blocks they
    /// can move, no more than the store takes, short of it: the shortfall is answered as it stands, nothing moved), for a
    /// pool without extents or a store, or where the budget already holds `map`. The reason where work on the card holds
    /// the blocks, and `a-transfer-in-flight` where spills still landing hold the room. `beside` card blocks the cut keeps
    /// past those (the windows' road: the card part the promises still take) are counted kept too.
    ///
    /// # Errors
    /// A spill the device or the table refuses (torn where the table had moved).
    fn spill_for_records(
        &mut self,
        map: u64,
        writes: &[(usize, usize)],
        beside: usize,
    ) -> NvidiaResult<Option<&'static str>> {
        let Some(extents) = self.seats.shared().extents else {
            return Ok(None);
        };
        if self.seats.store_base().is_none()
            || tenta_pool_runtime::budget_free(self.account()) >= map
        {
            return Ok(None);
        }
        // the spills that landed are the room's first
        tenta_pool_runtime::SeatPool::advance_spill_jobs(self)?;
        let floor = {
            let (pool, mut device) = tenta_pool_runtime::SpillHost::spill_parts(self);
            let (arena, _, _) = tenta_pool_runtime::SpillDevice::split_mut(&mut device);
            pool.give_floor(&*arena, map)
        };
        let Some(floor) = floor else {
            return Ok(None);
        };
        // the spill's count is the shared road's (`card_room_for`: the blocks past what the card keeps, the road's own
        // job netting the spills still landing); only what they leave is checked against the blocks that can move
        let count = (self.blocks_kept_on_card() + beside).saturating_sub(extents.limit(floor));
        if count == 0 {
            return Ok(None);
        }
        let landing = self.seats.shared().landing_blocks();
        if landing >= count {
            return Ok(Some("a-transfer-in-flight"));
        }
        let mut holds = tenta_pool_runtime::SeatPool::holds_of(self, self.seats.spill_keep(), &[])?;
        let block_positions = self.seats.block();
        for hold in &mut holds {
            if let Some(&(_, from)) = writes.iter().find(|&&(member, _)| member == hold.seat) {
                hold.before = hold.before.min(from / block_positions);
            }
        }
        let order = tenta_pool_runtime::spill_order(&[], &holds);
        let seats: Vec<(usize, usize)> = [&order.idle, &order.gives, &order.live, &order.pinned]
            .into_iter()
            .flatten()
            .copied()
            .collect();
        if self.seats.spillable_now(&seats)? < count - landing {
            return Ok(None);
        }
        // a spill moves nothing while work on the card holds the blocks: a wait, asked only where a spill makes the room
        if let Some(why) = self.blocks_held_still() {
            return Ok(Some(why));
        }
        tenta_pool_runtime::SeatPool::spill_seats(self, &seats, count)?;
        self.rename_spilled_blocks();
        Ok((self.seats.shared().landing_blocks() > 0).then_some("a-transfer-in-flight"))
    }

    /// **Pushes the idle seats out for the blocks that keep `map` bytes of records off the top extents** (the shared
    /// `SeatPool::push_out_idle_seats`, its job waited for): where the `kept` card blocks reach past the extents the budget
    /// keeps once `map` is given back, every seat that holds no promise gives every block of a lane but its last, least
    /// recently mapped first, for the seats of `writes` and those still staging their prompts, so the compaction that
    /// follows gives the extents back. Nothing for a pool without extents or a store, or where the budget already holds
    /// `map`; the reason where work on the card holds the blocks ([`Self::blocks_held_still`], nothing moved), and
    /// `a-transfer-in-flight` where the job still lands.
    ///
    /// # Errors
    /// A spill the device or the table refuses, or its landing's commit.
    fn push_out_for_records(
        &mut self,
        map: u64,
        kept: usize,
        writes: &[(usize, usize)],
    ) -> NvidiaResult<Option<&'static str>> {
        let Some(extents) = self.seats.shared().extents else {
            return Ok(None);
        };
        if self.seats.store_base().is_none()
            || tenta_pool_runtime::budget_free(self.account()) >= map
        {
            return Ok(None);
        }
        tenta_pool_runtime::SeatPool::advance_spill_jobs(self)?;
        let floor = {
            let (pool, mut device) = tenta_pool_runtime::SpillHost::spill_parts(self);
            let (arena, _, _) = tenta_pool_runtime::SpillDevice::split_mut(&mut device);
            pool.give_floor(&*arena, map)
        };
        let Some(floor) = floor else {
            return Ok(None);
        };
        let count = kept.saturating_sub(extents.limit(floor));
        if count == 0 {
            return Ok(None);
        }
        // a push-out moves nothing while work on the card holds the blocks: the reason is the answer, as the spill's
        if let Some(why) = self.blocks_held_still() {
            return Ok(Some(why));
        }
        let askers: Vec<usize> = writes
            .iter()
            .map(|&(seat, _)| seat)
            .chain(self.staging_prompts.iter().copied())
            .collect();
        tenta_pool_runtime::SeatPool::push_out_idle_seats(self, &askers, count, true)?;
        self.rename_spilled_blocks();
        Ok((self.seats.shared().landing_blocks() > 0).then_some("a-transfer-in-flight"))
    }

    /// [`Self::record_room`] keeping at least the extents `in_use` blocks need (the blocks that must stay on the card).
    fn record_room_beside(
        &mut self,
        map: u64,
        in_use: usize,
    ) -> NvidiaResult<Option<&'static str>> {
        let Some(extents) = self.seats.shared().extents else {
            return Ok(None);
        };
        if tenta_pool_runtime::budget_free(self.account()) >= map {
            return Ok(None);
        }
        // the floor the cut's own give reads (`Give::For`): the scratch block's extent is never one it unmaps
        let floor = {
            let (pool, mut device) = tenta_pool_runtime::SpillHost::spill_parts(self);
            let (arena, _, _) = tenta_pool_runtime::SpillDevice::split_mut(&mut device);
            pool.give_floor(&*arena, map)
        };
        let Some(floor) = floor else {
            return Ok(None);
        };
        let target = extents.extents_for(in_use).max(floor);
        if target >= extents.backed {
            return Ok(None);
        }
        let moves = extents.extents_for(self.seats.held_extent()) > target;
        if moves && let Some(why) = self.blocks_held_still() {
            if self.compaction_held_back != Some(why) {
                eprintln!(
                    "tenta-backend-nvidia one_budget compaction=held-back reason={why} below={} extent={}",
                    extents.limit(target),
                    self.seats.held_extent()
                );
                self.compaction_held_back = Some(why);
            }
            return Ok(Some(why));
        }
        self.compaction_held_back = None;
        // a floor below the kept blocks' extents gives back no further than them: the free blocks a word's admission
        // backed for its growth are kept (a give for the bytes alone took them from a 98K prompt's first pass)
        let give = if target > floor {
            tenta_pool_runtime::Give::RoomPast(target)
        } else {
            tenta_pool_runtime::Give::For(map)
        };
        self.cut_moving(moves.then(|| extents.limit(target)), give)?;
        Ok(None)
    }

    /// **What still holds the pool's blocks where they stand**: a step or a chained round on the card, or a verify waiting
    /// for its commit. A step completed into the model's staging holds nothing (every word but `poll_step` and
    /// `collect_step` completes the model's steps first, [`crate::plugin::models::ServedCell::with`]). The one source of a
    /// held-back compaction's reason: every answer is one of [`HELD_BACK_REASONS`], so its `StepInFlight` record is one of
    /// the acquire contract's whole sentences (`a step is in flight: <reason>`).
    fn blocks_held_still(&self) -> Option<&'static str> {
        let [step, chained, verify] = HELD_BACK_REASONS;
        if self.plain_step_on_card() {
            Some(step)
        } else if self.chained.on_card() {
            Some(chained)
        } else if !self.pending.is_empty() {
            Some(verify)
        } else {
            None
        }
    }

    // ---- group 15: the seat words ----------------------------------------------------------------

    /// **`reserve_seat`**: promises the seat room for `positions`, or answers the shortfall in
    /// blocks (`granted == 0`); a shortfall is an answer, never an error.
    pub(crate) fn reserve_seat(
        &mut self,
        slot: u32,
        positions: u64,
    ) -> NvidiaResult<SeatReservationRepr> {
        let seat = index(slot)?;
        let before = self.seats.promised_blocks(seat);
        let opening = before == 0 && self.seats.held(seat) == 0;
        if opening
            && (positions as usize).div_ceil(self.seats.block()) >= self.seats.window_blocks()
        {
            self.warm_up_seat = Some(seat);
        } else if positions == 0 && self.warm_up_seat == Some(seat) {
            self.warm_up_seat = None;
        }
        // an open the host gives back before its first pass leaves no ring behind: the next opener takes it ahead
        if self.budget.is_some()
            && positions == 0
            && self.seats.held(seat) == 0
            && self.engine.dflash_ring_held(seat)
        {
            self.engine.dflash_release(seat);
        }
        // **a request is seated at the widest prompt word its promise fits now** (the coordinator's ruling of 2026-12-08,
        // the shared `seat_at_the_widest_word`): a seat with no promise tries the words its pool offers widest first, each
        // asked with no give (`promise_fits`), and takes the floor where none fits, whose promise asks every road below
        let seating = if before == 0 && positions > 0 {
            self.seats.seating_words(seat)?
        } else {
            Vec::new()
        };
        self.settle_pass_scratch();
        self.settle_staging_windows()?;
        // (a wide word's promise is taken with the pass scratch its passes need: where the scratch finds no room the
        // promise is taken back and the next word tried)
        // **the cached prefixes' blocks are a wide word's room** (the coordinator's ruling of 2026-12-08: the 31B's 2K
        // after an 8K was seated at 512 beside the 8K's cached prefix, 1.65 s against 1.42): a word whose promise the
        // blocks only the cache holds would close is answered short with that word's gap, so the host's road gives those
        // prefixes and asks again, and no narrower word is tried
        let mut cache_closes: BlocksShort = None;
        let wide = tenta_pool_runtime::seat_at_the_widest_word(
            self,
            &seating,
            |served, word| served.seats.seat_word(seat, word),
            |served| {
                if cache_closes.is_some() {
                    return Ok(false);
                }
                if let Some(short) = served.promise_fits(seat, positions)? {
                    cache_closes = short.filter(|&(wanted, room)| {
                        wanted > room && wanted - room <= served.seats.cached_only()
                    });
                    return Ok(false);
                }
                // **a seat promised past the card takes the floor word** (its rings and its pass scratch the least, so the
                // card's blocks go to its full lanes, and its staged passes stage its history once a layer: one head group
                // at the floor; ADR-0069 amendment of 2026-12-09): a wider word's promise is taken back
                if served.seats.promised_past_the_card(seat) {
                    served.seats.reserve(seat, 0)?;
                    let _ = served.hold_promises();
                    return Ok(false);
                }
                if served.scratch_fits()? {
                    return Ok(true);
                }
                served.seats.reserve(seat, 0)?;
                let _ = served.hold_promises();
                Ok(false)
            },
        )?;
        let (mut shortfall, mut rings_short) = match (wide, cache_closes) {
            (Some(_), _) => (None, None),
            (None, Some(short)) => (Some(short), None),
            (None, None) => self.promise_room(seat, positions, before)?,
        };
        // **a ring never costs a request its promise**: a seat's own ring held from before (a warm context) gives way last,
        // after every idle seat's, and the promise is asked again without it
        if shortfall.is_some()
            && self.budget.is_some()
            && positions > 0
            && self.engine.dflash_ring_held(seat)
        {
            self.engine.dflash_release(seat);
            // released for its bytes: the spare it leaves (ruling 2's hysteresis) goes back before the refit
            self.give_back_spares();
            eprintln!(
                "tenta-backend-nvidia drafter_ring_given_back seat={seat} for_promise_of={seat}"
            );
            (shortfall, rings_short) = self.promise_room(seat, positions, before)?;
        }
        // **a seat opening a request holds its drafter ring ahead from its promise's grant** (the ring rule of 2026-11-19):
        // the ring is mapped now, in the room the granted promise leaves (`ring_room`: beside the promises' hold and the
        // blocks mapped), so no block growth of this seat or another takes its room before its first pass and the ring
        // never costs the promise; where the pool is dry by count or that room cannot back the record nothing is taken and
        // the first pass at position zero looks for one (`take_idle_ring`). Only a seat standing at zero with nothing
        // promised before takes one: a seat holding positions without a ring cannot start a drafting context on it. Where
        // the promises stream through the host store the room past them is the streaming rings' (made at the first batch
        // that spills, `admit_rings`), so no drafter ring is taken ahead there
        if shortfall.is_none()
            && self.budget.is_some()
            && positions > 0
            && opening
            && !self.promises_stream()
            && !self.engine.dflash_ring_held(seat)
        {
            self.make_ring_room([seat])?;
            let _ = self.engine.dflash_take_ring(seat);
        }
        // **a seat promised past the card maps the staging windows** (ADR-0069 amendment of 2026-12-09): its lone prompt's
        // passes stage their stored history on the card once a layer; where `P` cannot back them they read it in place.
        // **Only a prompt of one widest word or more** stages: a turn that writes a few hundred tokens past an attached
        // prefix (the 64K second turn's 359) reads its history in place, and its windows' room would cost the cached
        // prefixes more than the staging gains
        if shortfall.is_none()
            && positions > 0
            && before == 0
            && self.stages_its_prompt(seat)
            && (positions as usize).saturating_sub(self.seats.held(seat)) >= STAGED_PROMPT_ROWS
        {
            self.staging_prompts.insert(seat);
            let writes = [(seat, self.seats.held(seat))];
            self.take_staging_windows(true, &writes, (0, self.seats.held(seat)))?;
            // **a staged prompt's windows come before its drafting** (prefill first): where `P` lacks them beside the
            // seat's drafter context, the request drafts nothing (`DraftContexts::leave_out`), the context's room goes
            // back and the windows are asked again (the 3090's 8K beside the 31B's drafter: 14.3 s in place where the
            // same `P` without the drafter staged it in 7.0 s); where they still lack it the seat drafts again. Only on an
            // engine that stages, and only for a seat whose prompt starts at zero (no attached prefix), whose context its
            // first pass opens afresh, so taking it back in loses nothing; not the pool warm-up's seat, which measures its
            // draft and verify passes
            if self.engine.staging_windows_mapped() == 0
                && self.engine.staging_windows_bytes(
                    positions as usize,
                    crate::engine::staged_reads::StagingCut::WHOLE,
                ) > 0
                && self.seats.held(seat) == 0
                && self.warm_up_seat != Some(seat)
                && self.engine.drafter_leave_out(seat, true)
            {
                let _ = self.give_back_spare_drafter_records();
                let _ = self.hold_promises();
                self.take_staging_windows(false, &writes, (0, self.seats.held(seat)))?;
                if self.engine.staging_windows_mapped() > 0 {
                    eprintln!(
                        "tenta-backend-nvidia drafter_left_out seat={seat} positions={positions} reason=its-windows-lack-room"
                    );
                } else {
                    self.engine.drafter_leave_out(seat, false);
                    let _ = self.hold_promises();
                }
            }
        }
        // streaming key/value rings a promise taken back (refused, or the warm-up's whole window given back) no longer needs go back to `P`
        let _ = self.drop_unused_rings();
        // **the hold follows the promises that stand at the word's end** (a promise taken back after the rings' road held it,
        // a hold refused that left the hold as it stood, a limit a page trim or a ring given back raised, a drafter ring
        // taken): the card bytes of every standing promise's reach past the mapped frontier are held, and no more
        let _ = self.hold_promises();
        self.engine.dflash_admitted(self.seats.admitted());
        // the seats between requests (no promise): a sequence that begins at zero where no free drafter ring can be taken
        // takes the ring of one of them
        let idle: Vec<usize> = (0..self.taken.len())
            .filter(|&other| self.seats.promised_blocks(other) == 0)
            .collect();
        self.engine.dflash_note_idle(&idle);
        // **a verify lane rides its seat's promise** (ruling 3, `engine::VERIFY_LANES_ARE_RECORDS`, off: nothing moves):
        // taken with a promise that stands, given back as a spare with one that ends
        let _ = self
            .engine
            .verify_note_promise(seat, self.seats.promised_blocks(seat) > 0);
        // **every answer of the word leaves its own record** (the host reads the device's record before and after the
        // word): a promise refused for its rings' room the bytes they still lack (`records-short bytes=<N> need=ring`, `N`
        // the bytes still short, as an acquire's `need=state`), so the host's reserve road gives its cached prefixes for
        // that many bytes at once; any other shortfall the blocks' sentence, the bytes of the blocks it lacks
        // past what the pool has beside the live ones (`the card has no room for it: bytes_short=<N>`); a grant none, so no
        // earlier word's refusal stands for it
        // **the rings' sentence only where giving the cached prefixes closes the gap** (AMD's ruling of 2026-11-21): the
        // blocks the live seats hold, the promises' unheld blocks and this ask's fit the block limit without rings once the
        // cache-only blocks are given, and `N` is capped at what those blocks free; where the live seats' blocks alone
        // pass it no give helps, and the blocks' sentence lets the host wait on the drain. **Beside the host store an ask
        // past the card is short of its rings alone** (the 3090's served dense cell of 2026-11-26: a 9.4K request over a
        // 543-block card beside 335 blocks of cached prefixes was answered 606 blocks against 208, a gap the cache could
        // never close, and refused as one that never fits): the blocks past the card spill into the store, so where the
        // card and the store's free slots hold them the rings' sentence stands and the card lacks no block of the ask's
        // own (`blocks_wanted` is `blocks_available`): the host's gap is then the record's alone, given once a record
        let block = self.seats.block_bytes();
        let rings_short = rings_short.zip(shortfall).and_then(|(positional, _)| {
            // counted only for a shortfall to explain: a walk of every block's holders and every row
            let cached_only = self.seats.cached_only();
            // both against the room without rings (the standing streaming rings counted as given back, as the rings'
            // road prices them), the card's cap applied where the promises fit on the card
            let card = self.card_limit_with_rings(0)?;
            let room = self.budget_blocks_with_rings(0)?;
            let held = self.seats.held_anywhere();
            let live = held.saturating_sub(cached_only);
            // the ask's growth past what the seat holds, beside the other promises' unheld blocks (the seat's earlier
            // promise, back in the unheld promises since its ask was taken back, is the ask's to replace); none of them
            // counts a block already in the store, so past the card they are held against the store's free slots
            let held_here = self.seats.held_blocks(seat);
            let growth = self
                .asked_blocks(positions)
                .unwrap_or(0)
                .saturating_sub(held_here);
            let others = self
                .seats
                .promised_unheld()
                .saturating_sub(before.saturating_sub(held_here));
            let needed = live.saturating_add(others).saturating_add(growth);
            let past_card = needed > card;
            if cached_only == 0
                || (past_card && needed > card.saturating_add(self.seats.store_free()))
            {
                return None;
            }
            // the bytes the held blocks must give so the smallest ring fits beside them and the streaming seat's write
            // tail: no block the ask itself wants (that is the blocks' gap, which the host counts apart), and a give of k
            // blocks lowers it by exactly k blocks' bytes; where the smallest ring fits by count and only the extent the
            // held blocks reach into keeps it out, the bytes they hold past the rings' limit
            let floor = self.floor_ring_bytes(
                self.seats
                    .longest_reach()
                    .max(position(positions).unwrap_or(0)),
            );
            let beside = (room.saturating_sub(held.saturating_add(self.seats.spill_keep())) as u64)
                .saturating_mul(block);
            let short = match floor.saturating_sub(beside) {
                0 => positional,
                by_count => by_count,
            };
            let frees = (cached_only as u64).saturating_mul(block);
            (short <= frees || floor <= beside).then(|| (short.min(frees).max(1), past_card))
        });
        let shortfall = match (shortfall, rings_short) {
            (Some((_, available)), Some((_, true))) => Some((available, available)),
            (shortfall, _) => shortfall,
        };
        let rings_short = rings_short.map(|(bytes, _)| bytes);
        let (granted, wanted, available) = match shortfall {
            None => (1, 0, 0),
            Some((wanted, available)) => (0, wanted as u64, available as u64),
        };
        match (shortfall, rings_short) {
            (None, _) => crate::plugin::reason::note_none(),
            (Some(_), Some(bytes)) => crate::plugin::reason::note(&NvidiaRefusal::RecordsShort {
                bytes,
                need: "ring",
            }),
            (Some((wanted, available)), None) => {
                crate::plugin::reason::note(&NvidiaRefusal::PoolBlocksShort {
                    bytes_short: (wanted.saturating_sub(available) as u64)
                        .saturating_mul(self.seats.block_bytes())
                        .max(1),
                });
            }
        }
        // a promise stages or unstages its seat (the table's staged region lives as long as its promise): the engine's
        // deep-row guard exempts the seat staged now, and no other
        self.engine.stage_seat(self.seats.staged_seat());
        // the seat's prompt word where its pool offers several (ABI 77): the host cuts its prompt to it
        let prompt_word = if granted == 1 && self.seats.offers_words() {
            u32::try_from(self.seats.prompt_word(seat)).map_err(|_| NvidiaRefusal::TooLarge)?
        } else {
            0
        };
        Ok(SeatReservationRepr {
            struct_size: std::mem::size_of::<SeatReservationRepr>(),
            granted,
            prompt_word,
            blocks_wanted: wanted,
            blocks_available: available,
        })
    }

    /// Whether the promises stream through the host store: a store stands and holds blocks, or the promises reach past
    /// the card's blocks.
    fn promises_stream(&self) -> bool {
        self.seats.store_base().is_some()
            && (self.seats.batch_streams(&[]).unwrap_or(true)
                || self
                    .seats
                    .held_anywhere()
                    .saturating_add(self.seats.promised_unheld())
                    > self.seats.block_limit())
    }

    /// **Whether `seat`'s promise of `positions` at the word it is seated at fits the pool now, with no give**
    /// ([`Self::reserve_seat`]'s wider words): the promise backed where the budget backs it, on a pool whose promises do not
    /// stream past the card (a streaming promise asks rings every road of [`Self::promise_room`] may give for), and held in
    /// the device's ledger. `None` where it fits; otherwise it is taken back, nothing stays promised, and the answer is the
    /// blocks it wanted against the room it found, where the pool lacked blocks (a promise refused, or one that would
    /// stream past the card's blocks: those held and promised against the card's limit), else `None` within.
    fn promise_fits(&mut self, seat: usize, positions: u64) -> NvidiaResult<Option<BlocksShort>> {
        let short = match self.reserve_backed(seat, position(positions)?)? {
            None if self.promises_stream() => Some((
                self.seats
                    .held_anywhere()
                    .saturating_add(self.seats.promised_unheld()),
                self.seats.block_limit(),
            )),
            short => short,
        };
        if short.is_none() && self.hold_promises().is_ok() {
            return Ok(None);
        }
        self.seats.reserve(seat, 0)?;
        Ok(Some(short))
    }

    /// The promise of `positions` for `seat` (which had `before` blocks promised) under every road that makes it room: the
    /// rings the promises need, the rings of idle seats, unheld recurrent pages and the device ledger's hold. Answers the
    /// shortfall, `None` for a grant, and the bytes the promises' rings still lack where they were refused for want of room.
    fn promise_room(
        &mut self,
        seat: usize,
        positions: u64,
        before: usize,
    ) -> NvidiaResult<(BlocksShort, Option<u64>)> {
        // **a fresh promise is weighed after its rings are priced too** (the 3090's drafter-on own-8K of 2026-12-12: the
        // check read the records before the streaming rings were priced, the retry after the price skipped it as a seat
        // already admitted, and a lone 8K request was seated with 75 MB of `P` past its records, short of one 80 MiB extent,
        // and refused 429 at its first chunk; now it waits at the head of the queue)
        self.fresh_promise = (before == 0 && positions > 0).then_some(seat);
        let answer = self.promise_room_roads(seat, positions, before);
        self.fresh_promise = None;
        answer
    }

    /// [`Self::promise_room`]'s roads, the fresh promise marked.
    fn promise_room_roads(
        &mut self,
        seat: usize,
        positions: u64,
        before: usize,
    ) -> NvidiaResult<(BlocksShort, Option<u64>)> {
        let mut shortfall = self.reserve_backed(seat, position(positions)?)?;
        let mut rings_short = None;
        // **the drafter's spare records give their room back before a promise is short** (ruling 2's hysteresis: a ring
        // released stays mapped for the next take, never at a promise's cost; so do Gemma 4's drafter's context extents
        // and prompt slots a finished request left mapped)
        if shortfall.is_some() && self.give_back_spare_drafter_records() {
            shortfall = self.reserve_backed(seat, position(positions)?)?;
        }
        // **and so does the pass scratch** (the coordinator's design of 2026-12-08): its spare first, then, between
        // passes, the region seats seated wider lean on, whose remaining chunks run at the floor's passes. Only past what
        // the cached prefixes free: the host's road gives those first and asks again, so a 2K request after an 8K one is
        // seated at the widest word with the spare (given back for its 21 blocks, it was seated at the floor, 1.71 s
        // against 1.42)
        for revoke in [false, true] {
            let past_the_cache = shortfall.is_some_and(|(wanted, room)| {
                wanted.saturating_sub(room) > self.seats.cached_only()
            });
            if past_the_cache && self.give_back_pass_scratch(revoke)? {
                shortfall = self.reserve_backed(seat, position(positions)?)?;
            }
        }
        // the promises' rings are priced and held, never made here: a promise that never streams takes no byte of `P`
        let mut rings = self.rings_for_the_promises(self.seats.longest_reach(), false, &[])?;
        if rings.is_err() && self.give_back_spares() {
            rings = self.rings_for_the_promises(self.seats.longest_reach(), false, &[])?;
        }
        match rings {
            Ok(false) => {}
            Ok(true) => shortfall = self.reserve_backed(seat, position(positions)?)?,
            // **a promise that would stream with no ring stands while idle seats hold the room** (the 33K prompt after an
            // 8-client burst answered 429 while idle seats held it): its ring is a record of `P` made on demand, and the
            // batch that first spills into the store makes it or answers `records-short need=ring` with nothing written
            // (`admit_rings`), which the host's room road answers by giving back idle seats' blocks and records
            Err(_) if self.idle_room_beside(seat) => {}
            // **a promise whose rings wait for work on the card stands too**: nothing is short, and its first streaming
            // step asks the rings again (`admit_rings`, answered as the same wait while the work stands)
            Err(RingsShort::HeldBack(_)) => {}
            // **with nothing idle to give back it is a shortfall** (as a map the card refuses): it is taken back and the
            // host told the blocks it asked for against the card's, and the bytes the rings still lack
            Err(RingsShort::Bytes(short)) => {
                rings_short = Some((short.max(1), self.seats.block_limit()));
                let block = self.seats.block();
                self.seats.reserve(seat, before * block)?;
                // as every other road answers: the ask's growth past what the seat holds, against the room
                let card = self.seats.block_limit();
                shortfall = Some((
                    self.asked_blocks(positions)?
                        .saturating_sub(self.seats.held_blocks(seat)),
                    card.saturating_sub(self.seats.held_anywhere()),
                ));
            }
        }
        // **Recurrent pages no seat holds give their room to the blocks first** (the 3090's 32,867-token request answered
        // 429 with nothing in flight: the pages its warm-ups had mapped stayed mapped after their seats went, and the block
        // limit is `P` less the pages mapped): the pages above the highest one held are unmapped, the limit derived again and
        // the promise asked once more
        if shortfall.is_some()
            && self.budget.is_some()
            && self.engine.trim_state_pages().unwrap_or(0) > 0
        {
            shortfall = self.reserve_backed(seat, position(positions)?)?;
        }
        // **The rings of seats between requests give their records back before a promise is refused** (the 27B beside the
        // 0.8B: once a ring took 80 MiB of the one budget, a 2K request of 1,024 tokens was refused 429, 170 blocks wanted and
        // 14 left): each such seat's drafting sequence ends (its context unknown, so it drafts nothing of what it holds) and
        // the request keeps its blocks; the asking seat's own ring gives way after them (`reserve_seat`)
        if shortfall.is_some() && self.budget.is_some() {
            let holders: Vec<usize> = (0..self.taken.len())
                .filter(|&other| {
                    other != seat
                        && self.seats.promised_blocks(other) == 0
                        && self.engine.dflash_ring_held(other)
                })
                .collect();
            for holder in holders {
                self.engine.dflash_release(holder);
                // the ring is released for its bytes: its record goes back to `P` now, not left a spare (ruling 2's
                // hysteresis would otherwise keep the refit below from seeing them, and the holder's context would end for
                // nothing)
                self.give_back_spares();
                eprintln!(
                    "tenta-backend-nvidia drafter_ring_given_back seat={holder} for_promise_of={seat}"
                );
                shortfall = self.reserve_backed(seat, position(positions)?)?;
                if shortfall.is_none() {
                    break;
                }
            }
        }
        // **The promise is held in the device's ledger** (the memory plan's A12, the Mac's point 1): the bytes of the blocks
        // promised and not yet held are no other workspace's to map, so a promised growth never comes back short because
        // another model on the card mapped first; a hold the ledger refuses takes the promise back and answers the shortfall
        // (spare drafter rings give their records back first: a hold they alone refuse is no shortfall)
        if shortfall.is_none()
            && let Err(short) = self
                .hold_promises()
                .or_else(|short| {
                    if self.give_back_spares() {
                        self.hold_promises()
                    } else {
                        Err(short)
                    }
                })
                .or_else(|short| self.hold_undrafted(seat, short))
        {
            let block = self.seats.block();
            self.seats.reserve(seat, before * block)?;
            let block = self.seats.block_bytes().max(1);
            rings_short = None;
            shortfall = Some((
                usize::try_from(short.asked.div_ceil(block)).unwrap_or(usize::MAX),
                usize::try_from(short.free / block).unwrap_or(usize::MAX),
            ));
        }
        // the rings' shortfall stands only for a shortfall the rings decided, less the blocks the limit gained since (the
        // recurrent pages and the idle seats' drafter rings given back above raise it, the streaming rings unchanged)
        let block = self.seats.block_bytes();
        let rings_short = rings_short
            .filter(|_| shortfall.is_some())
            .map(|(short, limit)| {
                short
                    .saturating_sub(
                        (self.seats.block_limit().saturating_sub(limit) as u64)
                            .saturating_mul(block),
                    )
                    .max(1)
            });
        Ok((shortfall, rings_short))
    }

    /// **`truncate_seat`**: cuts the seat to zero or at or past where it stands (nothing between),
    /// answering the blocks given back; a cut to zero zeroes the seat's state.
    pub(crate) fn truncate_seat(&mut self, slot: u32, positions: u64) -> NvidiaResult<u64> {
        self.drop_prompt_cut(slot);
        self.ending_export_chain(
            slot,
            |served| served.not_verifying(index(slot)?),
            |served| served.truncate_held_seat(slot, positions),
        )
    }

    /// [`Self::truncate_seat`]'s cut, once no group 44 chain holds the seat.
    fn truncate_held_seat(&mut self, slot: u32, positions: u64) -> NvidiaResult<u64> {
        let seat = index(slot)?;
        self.not_pending(seat)?;
        // a tower seat's rows are laid in blocks as windows: it is cut to nothing or not at all
        if self.engine.region_pooled()
            && positions != 0
            && (positions as usize) < self.seats.held(seat)
        {
            return Err(malformed(
                "tower-region: a tower seat is cut to nothing or not at all",
            ));
        }
        let returned = self.seats.truncate(seat, position(positions)?)?;
        // a seat of ring lanes cut behind a dropped window was released whole: it stands at zero, its next step from there
        self.send_lane_rows(seat)?;
        self.drop_unused_rings()?;
        if positions == 0 {
            self.engine.dflash_release(seat);
            // a seat that holds no state page has nothing to zero, and a cut takes none
            if self.engine.state_pages_missing(&[seat]) == 0 {
                self.engine
                    .reset_slot(seat)
                    .map_err(engine_failed("engine-reset-slot"))?;
            }
            self.reset_images(seat);
            // a tower seat cut to nothing holds no windows: its blocks went back to the pool with the cut
            if self.engine.region_pooled() {
                self.forget_tower_consumed(seat);
                self.engine
                    .drop_cross(seat)
                    .map_err(engine_failed("engine-drop-cross"))?;
            }
        }
        self.trim_released()?;
        Ok(returned as u64)
    }

    /// The card blocks the budget leaves beside the recurrent pages and the records with `rings` bytes of streaming rings
    /// in place of the ones made now, at most the pool's.
    fn card_limit_with_rings(&self, rings: u64) -> Option<usize> {
        Some(
            self.budget_blocks_with_rings(rings)?
                .max(1)
                .min(self.seats.pool_blocks()),
        )
    }

    /// **Whether a seat other than `asking` holds blocks or records with no promise** (idle between requests): room the
    /// host's room road can give back.
    /// The drafter's spare rings count as such room (ruling 2's hysteresis: records no seat holds, given back on demand).
    fn idle_room_beside(&self, asking: usize) -> bool {
        self.engine.dflash_spare_ring_bytes() > 0
            || self.pass_scratch_spare_bytes() > 0
            || (0..self.taken.len()).any(|seat| {
                seat != asking
                    && self.seats.promised_blocks(seat) == 0
                    && (self.seats.held(seat) > 0 || self.engine.seat_record_bytes(seat) > 0)
            })
    }

    /// **Gives the drafter's spare records back to `P`** (ruling 2's hysteresis, ADR-0069 step 4b's serving part): its
    /// spare rings, and Gemma 4's drafter's context extents no block holds and prompt slots no cut pass holds (its waiting
    /// appends queued first). A ring a road releases for its bytes, or a promise about to be refused while spares hold
    /// the room, must see those bytes at its refit. Answers whether any came back; nothing outside the one budget.
    fn give_back_spare_drafter_records(&mut self) -> bool {
        if self.budget.is_none() {
            return false;
        }
        let rings = self.engine.dflash_give_back_spare_rings().unwrap_or(0);
        let contexts = self
            .engine
            .give_back_drafter_contexts()
            .unwrap_or_else(|refused| {
                eprintln!(
                    "tenta-backend-nvidia drafter_contexts_give_back=refused refusal={refused:?}"
                );
                0
            });
        rings + contexts > 0
    }

    /// **Every spare record goes back**: the drafter's spare records and the pass scratch a chunk run left mapped as the
    /// spare (`give_run_scratch`). A refused unmap of the scratch is said on stderr and counts nothing.
    fn give_back_spares(&mut self) -> bool {
        let rings = self.give_back_spare_drafter_records();
        let scratch = self
            .give_back_pass_scratch(false)
            .unwrap_or_else(|refused| {
                eprintln!(
                    "tenta-backend-nvidia pass_scratch_give_back=refused refusal={refused:?}"
                );
                false
            });
        rings || scratch
    }

    /// **The blocks a promise of `positions` asks**, at most one window's (as the seat pool caps a promise).
    fn asked_blocks(&self, positions: u64) -> NvidiaResult<usize> {
        Ok(position(positions)?
            .div_ceil(self.seats.block())
            .min(self.seats.window_blocks()))
    }

    /// **The smallest streaming ring a row of `longest` positions streams through**: one split's slots for one prompt tile
    /// of part rows (a span past it is attended in parts).
    fn floor_ring_bytes(&self, longest: usize) -> u64 {
        let most = self.engine.streaming_part_rows_most().max(1);
        let tile = crate::emitter::kernels::paged_flash::PAGED_FLASH_ROWS.min(most);
        self.engine.streaming_ring_bytes_for(1, tile, longest)
    }

    /// **The records of `P` the seats other than `asking` hold while they hold no promise** (idle between requests): what
    /// the host's room road gives back by retiring them before a request is refused.
    /// The drafter's spare rings are counted with them (ruling 2's hysteresis: mapped, held by no seat, given back on
    /// demand).
    fn idle_record_bytes(&self, asking: usize) -> u64 {
        (0..self.taken.len())
            .filter(|&seat| seat != asking && self.seats.promised_blocks(seat) == 0)
            .map(|seat| self.engine.seat_record_bytes(seat))
            .sum::<u64>()
            .saturating_add(self.engine.dflash_spare_ring_bytes())
            .saturating_add(self.pass_scratch_spare_bytes())
    }

    /// The blocks `P` itself holds beside the recurrent pages and the records with `rings` bytes of streaming rings in
    /// place of the ones made now (not held to the pool's blocks).
    fn budget_blocks_with_rings(&self, rings: u64) -> Option<usize> {
        let budget = self.budget.as_ref()?;
        let state = self
            .engine
            .one_budget_state_mapped()
            .saturating_sub(self.engine.streamed_device_bytes())
            .saturating_add(rings);
        Some(budget.block_limit(state, self.engine.one_budget_fixed_slack()))
    }

    /// Names a streaming-ring refusal on stderr unless it is the one named last (the host retries a refused request, and
    /// the same refusal named at every retry flooded the log: 25,675 lines in 100 s beside a second model).
    fn name_ring_refusal(&mut self, line: String) {
        if self.ring_refusal_named.as_deref() != Some(line.as_str()) {
            eprintln!("{line}");
            self.ring_refusal_named = Some(line);
        }
    }

    /// **Makes the streaming rings the promises need, as records of `P`** (one byte budget with a host store): where the
    /// blocks held and promised reach past the card's, the rings for the store blocks they put past it are made, the card's
    /// limit lowered by their bytes first (the pool's tail above the live blocks unmapped where it stands past the new
    /// limit). Nothing streams before, so a prompt the card holds keeps every byte of `P` for its blocks. Answers
    /// `Ok(Ok(true))` where the limit moved, `Ok(Ok(false))` where nothing was needed, and `Ok(Err(short))` where the
    /// promises need rings `P` or the card cannot hold beside the blocks held, `short` the bytes still lacking (or the work
    /// that holds the blocks back): nothing is made, and the promise is answered as a shortfall.
    ///
    /// # Errors
    /// The refusal of the compaction that moves the held blocks below the rings' limit, answered as on every other road a
    /// compaction runs on: a copy or a row the card refused (the device-lost class: the device fences), or a move the
    /// engine cannot make or plan (by name).
    fn rings_for_the_promises(
        &mut self,
        longest: usize,
        make: bool,
        writes: &[(usize, usize)],
    ) -> NvidiaResult<Result<bool, RingsShort>> {
        if self.budget.is_none()
            || self.seats.store_base().is_none()
            || self.engine.reads_its_store_in_place()
        {
            return Ok(Ok(false));
        }
        let wanted = self
            .seats
            .held_anywhere()
            .saturating_add(self.seats.promised_unheld());
        let card = self.card_limit_with_rings(0).unwrap_or(0);
        // **rings made for a shorter row are made again for the longest one** where something streams (the 3090's five 8K
        // streams: rings made at the second request carried rows to ~9,000 positions, and every request stopped there
        // because the promises' blocks fit the card's budget without rings and nothing was asked)
        let grows = self.engine.streamed_device_bytes() > 0
            && !self.engine.rings_carry(longest)
            && (make || self.seats.rows_in_the_store());
        // a batch the admission found streaming is made its rings even where the promises' blocks fit the card's budget:
        // the bytes held for the price are what keep its blocks from the card
        if wanted <= card && !(make && self.rings_priced > 0) && !grows {
            return Ok(Ok(false));
        }
        let past = wanted.saturating_sub(card).max(1);
        let block = self.seats.block_bytes().max(1);
        // **the rings take only what `P` holds beside the card blocks a streaming step needs** (the 4090's 1.6 GB `P` gave
        // 3.6 GB of whole-window rings and left the card one block; its 1.07 GB `P` then refused every ring beside the blocks
        // held): the write tail of the streaming seat (its older blocks spill into the store), and the ring is the largest
        // that fits beside the blocks held now, from one split's slots to the store blocks the promises put past the card (a
        // span past a smaller ring is attended in parts, the same bits); where even the floor does not fit beside them, the
        // floor beside the write tail alone, the blocks held elsewhere a shortfall the host's give-back answers
        let room = self.budget_blocks_with_rings(0).unwrap_or(0);
        let keep = self.seats.spill_keep();
        let bytes_beside =
            |blocks: usize| (room.saturating_sub(blocks) as u64).saturating_mul(block);
        // the largest ring beside every block held now and the write tail; where not even the floor ring fits there, the
        // floor beside the write tail alone (the blocks held elsewhere are a shortfall the host's give-back answers)
        // a seat past the ring is attended in row groups of `part_rows` rows, whose records a ring keeps from part to part
        // (the 4090, sm_89: the window's longest row is 512 splits, so a floor ring of 256 part rows took 3.3 GB of records);
        // the most part rows whose floor ring fits, halved down to one prompt tile (a row group is whole tiles of the prompt
        // attention, `PAGED_FLASH_ROWS`)
        let beside_held = bytes_beside(self.seats.held_anywhere().saturating_add(keep));
        let most = self.engine.streaming_part_rows_most().max(1);
        let tile = crate::emitter::kernels::paged_flash::PAGED_FLASH_ROWS.min(most);
        let part_rows_within = |budget: u64| {
            let mut part_rows = most;
            while part_rows > tile
                && self.engine.streaming_ring_bytes_for(1, part_rows, longest) > budget
            {
                part_rows = (part_rows / 2 / tile).max(1) * tile;
            }
            (self.engine.streaming_ring_bytes_for(1, part_rows, longest) <= budget)
                .then_some(part_rows)
        };
        let Some((affordable, part_rows)) = part_rows_within(beside_held)
            .map(|rows| (beside_held, rows))
            .or_else(|| {
                part_rows_within(bytes_beside(keep)).map(|rows| (bytes_beside(keep), rows))
            })
        else {
            let line = format!(
                "tenta-backend-nvidia one_budget streaming_rings=refused affordable={} floor_ring={} \
                 blocks_a_step_needs={keep} blocks_held={} block_limit={card} \
                 reason=p-holds-no-ring-beside-the-blocks-a-step-needs",
                bytes_beside(keep),
                self.floor_ring_bytes(longest),
                self.seats.held_anywhere()
            );
            self.name_ring_refusal(line);
            return Ok(Err(RingsShort::Bytes(
                self.floor_ring_bytes(longest)
                    .saturating_sub(bytes_beside(keep)),
            )));
        };
        let fits = |streamed: usize| {
            self.engine
                .streaming_ring_bytes_for(streamed, part_rows, longest)
                <= affordable
        };
        let first = self
            .engine
            .streaming_ring_bytes_for(past, part_rows, longest);
        let (mut lowest, mut highest) = (
            1,
            past + usize::try_from(first.div_ceil(block)).unwrap_or(usize::MAX),
        );
        while lowest < highest {
            let middle = lowest + (highest - lowest).div_ceil(2);
            if fits(middle) {
                lowest = middle;
            } else {
                highest = middle - 1;
            }
        }
        let streamed = lowest;
        let rings = self
            .engine
            .streaming_ring_bytes_for(streamed, part_rows, longest);
        if rings <= self.engine.streamed_device_bytes() && self.engine.rings_carry(longest) {
            return Ok(Ok(false));
        }
        self.rings_in_extents(rings, (streamed, part_rows, longest), make, writes)
    }

    /// **Makes the streaming rings of `rings` bytes on a pool backed in extents** (ADR-0069 N1; the rings' own road until the
    /// R step, sized by [`Self::rings_for_the_promises`]): the rings are a grant of the account
    /// (the engine charges what it makes, `KvStreamSide::make_rings`), so the budget's free bytes must hold what they
    /// add to the rings made now; where they do not, the top extents whose bytes cover it are given back first, the held
    /// blocks moved below them on the shared relocation road ([`Self::record_room`]: never below the extents the blocks the
    /// pool keeps on the card need, and held back while work holds the blocks). Answers as the block limit's road does:
    /// `Ok(Ok(true))` where the rings were made, `Ok(Err(short))` where the budget still lacks `short` bytes or the work on
    /// the card holds the room's blocks back.
    ///
    /// # Errors
    /// The cut's refusal (a wait or an unmap refused, or once the table moved the device's fencing class).
    fn rings_in_extents(
        &mut self,
        rings: u64,
        (streamed, part_rows, longest): (usize, u32, usize),
        make: bool,
        writes: &[(usize, usize)],
    ) -> NvidiaResult<Result<bool, RingsShort>> {
        let made = self.engine.streamed_device_bytes();
        let needed = rings.saturating_sub(made);
        // the blocks that stay on the card beside the rings (the promises' blocks past them go to the store); what the
        // compaction leaves short spills below the keep tails, and the compaction runs again over the blocks left
        let mut held_back = None;
        if tenta_pool_runtime::budget_free(self.account()) < needed {
            held_back = self.record_room_beside(needed, self.blocks_kept_on_card())?;
        }
        if held_back.is_none() && tenta_pool_runtime::budget_free(self.account()) < needed {
            held_back = self.spill_for_records(needed, writes, 0)?;
            if held_back.is_none() {
                held_back = self.record_room_beside(needed, self.blocks_kept_on_card())?;
            }
        }
        if let Some(why) = held_back {
            let _ = self.hold_promises();
            self.name_ring_refusal(format!(
                "tenta-backend-nvidia one_budget streaming_rings=held-back reason={why} bytes={rings} held_extent={}",
                self.seats.held_extent()
            ));
            return Ok(Err(RingsShort::HeldBack(why)));
        }
        let free = tenta_pool_runtime::budget_free(self.account());
        if free < needed {
            let short = needed - free;
            let _ = self.hold_promises();
            self.name_ring_refusal(format!(
                "tenta-backend-nvidia one_budget streaming_rings=refused bytes={rings} short={short} held={} \
                 held_extent={} reason=the-blocks-held-take-the-room",
                self.seats.held_anywhere(),
                self.seats.held_extent()
            ));
            return Ok(Err(RingsShort::Bytes(short)));
        }
        // a promise's price: the room stands, the bytes are held from the blocks and nothing is made
        if !make {
            self.rings_priced = rings;
            let _ = self.hold_promises();
            return Ok(Ok(true));
        }
        if let Err(error) = self
            .engine
            .make_streaming_rings(streamed, part_rows, longest)
        {
            let _ = self.hold_promises();
            self.name_ring_refusal(format!(
                "tenta-backend-nvidia one_budget streaming_rings=refused bytes={rings} reason={}",
                error.0
            ));
            return Ok(Err(RingsShort::Bytes(rings)));
        }
        // the price stands until the rings are made: a refusal above keeps its bytes held (the room reads its own hold as
        // free, and the make's grant draws on it first)
        self.rings_priced = 0;
        // rings made smaller give their bytes back as blocks in the same admission, up to the budget's limit beside them
        // and past the records the promised seats still want
        if self.engine.streamed_device_bytes() < made
            && let Some(limit) = self.card_limit_with_rings(self.engine.streamed_device_bytes())
        {
            let _ = tenta_pool_runtime::back_kv_past_records(
                self,
                limit.saturating_sub(self.seats.block_limit()),
                false,
            )?;
        }
        let _ = self.hold_promises();
        self.ring_refusal_named = None;
        eprintln!(
            "tenta-backend-nvidia one_budget streaming_rings={} part_rows={part_rows} block_limit={}",
            self.engine.streamed_device_bytes(),
            self.seats.block_limit()
        );
        Ok(Ok(true))
    }

    /// **Gives the streaming rings back where nothing streams** (no seat holds a store slot, the promises fit the card
    /// without them), so `P` holds blocks again.
    ///
    /// # Errors
    /// A driver refusal while waiting for the copies.
    fn drop_unused_rings(&mut self) -> NvidiaResult<()> {
        // a price no streaming promise stands for holds nothing (the warm-up's whole-window promise ends with it)
        if self.rings_priced > 0 && !self.promises_stream() {
            self.rings_priced = 0;
            let _ = self.hold_promises();
        }
        if self.budget.is_none()
            || self.engine.streamed_device_bytes() == 0
            || self.seats.rows_in_the_store()
        {
            return Ok(());
        }
        let wanted = self
            .seats
            .held_anywhere()
            .saturating_add(self.seats.promised_unheld());
        if self
            .card_limit_with_rings(0)
            .is_some_and(|card| wanted > card)
        {
            return Ok(());
        }
        self.engine
            .drop_streaming_rings()
            .map_err(engine_failed("engine-drop-rings"))?;
        Ok(())
    }

    /// **`release_seat`**: gives the seat back whole — its blocks, its promise, its occupancy — and
    /// zeroes its state.
    /// **`pin_seat`** (ABI 53 group 38): pins `slot` or lifts its pin; a pinned seat's blocks spill into the host store
    /// only when no unpinned seat's can ([`NvidiaSeatPool::pin`]).
    pub(crate) fn pin_seat(&mut self, slot: u32, pinned: bool) -> NvidiaResult<()> {
        self.seats.pin(index(slot)?, pinned)
    }

    /// **`spill_seat`** (ABI 56 group 38): at most `blocks` of `slot`'s oldest blocks spilled into the host store on the
    /// host's word, by the shared room road (`SeatPool::spill_seat_on_word`, synchronous on the compute stream); zero for
    /// a pool that does not spill on its card (no store, or a tensor group's ranks).
    ///
    /// # Errors
    /// The room road's refusal; a spill refused after the table moved is the device's fencing class (the crate's word
    /// answers it through `DeviceErrors::torn`).
    pub(crate) fn spill_seat(&mut self, slot: u32, blocks: u64) -> NvidiaResult<u64> {
        self.drop_prompt_cut(slot);
        let seat = index(slot)?;
        if !self.seats.card_spills() {
            return Ok(0);
        }
        let blocks = usize::try_from(blocks).unwrap_or(usize::MAX);
        let moved = tenta_pool_runtime::SeatPool::spill_seat_on_word(self, seat, blocks);
        self.rename_spilled_blocks();
        moved.map(|moved| moved as u64)
    }

    /// **ABI 59 group 28 `spill_prefix`**: up to `blocks` of the handle's card blocks that only prefix handles hold,
    /// oldest first, into the host store (`SeatPool::start_prefix_spill`): the blocks whose write-through copy landed
    /// ([`Self::publish_prefix`]) committed in the word, the handle's list renamed before it answers; a write-through in
    /// flight and the rest as a job on the card's copy queue, committed by a later word's settle and renamed then
    /// ([`Self::rename_spilled_blocks`]). Answers the blocks committed and planned: zero for an absent handle and for one
    /// the asking scope may not reach (answered as an absent one), one a group 44 export reads, a model whose spills are
    /// not jobs, and where every block is mapped by a seat, in the store already or planned.
    ///
    /// # Errors
    /// A seat outside the workspace; the shared road's refusal (a drain refused, a queue refused).
    pub(crate) fn spill_prefix(
        &mut self,
        share: &PrefixShareRepr,
        blocks: u64,
    ) -> NvidiaResult<u64> {
        self.seat_admitted(share.slot)?;
        if blocks == 0 || self.transfers.exports_handle(share.handle) {
            return Ok(0);
        }
        let Some(list) = self.shares.spillable(share) else {
            return Ok(0);
        };
        let count = usize::try_from(blocks).unwrap_or(usize::MAX);
        let planned = {
            let (pool, mut device) = tenta_pool_runtime::SpillHost::spill_parts(self);
            pool.start_prefix_spill(&mut device, &list, count)?
        };
        self.rename_spilled_blocks();
        if planned > 0 {
            eprintln!(
                "tenta-backend-nvidia spill_prefix handle={} asked={blocks} planned={planned} of={}",
                share.handle,
                list.len()
            );
        }
        Ok(planned.min(count) as u64)
    }

    /// **The prefix handles and the seat image being received renamed after the spills' commits** (the table's
    /// `take_renamed`: the frozen blocks that moved to the store since the last call), at every word's settle.
    pub(crate) fn rename_spilled_blocks(&mut self) {
        let moves = self.seats.shared_mut().table.take_renamed();
        if !moves.is_empty() {
            self.shares.renumber(&moves);
            self.seat_image.renumber(&moves);
        }
    }

    /// **ABI 86's `let_go_drafting`**: the host's gate let seat `slot`'s request go for good, so the model's drafters (every
    /// rank's of a group) let it go now ([`StepEngine::dflash_let_go`]). Nothing where no drafter is attached.
    pub(crate) fn let_go_drafting(&mut self, slot: u32) -> NvidiaResult<()> {
        self.engine.dflash_let_go(index(slot)?);
        Ok(())
    }

    pub(crate) fn release_seat(&mut self, slot: u32) -> NvidiaResult<()> {
        self.drop_prompt_cut(slot);
        self.ending_export_chain(slot, |_| Ok(()), |served| served.release_held_seat(slot))
    }

    /// [`Self::release_seat`]'s give-back, once no group 44 chain holds the seat.
    fn release_held_seat(&mut self, slot: u32) -> NvidiaResult<()> {
        let seat = index(slot)?;
        // an image being written into the seat ends first: no drain writes its blocks once they are given back
        self.drop_prefix_import(seat);
        self.drop_seat_import(seat);
        self.forget_pending(seat);
        self.seats.release(seat)?;
        if self.warm_up_seat == Some(seat) {
            self.warm_up_seat = None;
        }
        self.settle_pass_scratch();
        self.drop_unused_rings()?;
        if crate::diagnostics::memory_audit_on()
            && let Some(free) = self.engine.card_free_now()
        {
            crate::driver::audit::report(free);
        }
        // a smaller hold always fits
        let _ = self.hold_promises();
        self.reset_images(seat);
        self.engine.dflash_release(seat);
        let _ = self.engine.verify_note_promise(seat, false);
        // after the seat's ring is released, so the trim sees it among the spares: a released ring stays a mapped spare
        // (ADR-0069 step 4b's hysteresis), and on a shared card another model's room is read right after this word
        self.trim_released()?;
        self.engine.dflash_admitted(self.seats.admitted());
        self.engine
            .release_slot(seat)
            .map_err(engine_failed("engine-reset-slot"))?;
        if self.taken[seat] == SeatTaken::Acquired {
            // an acquired seat keeps its state page until it is retired
            self.engine
                .acquire_state(seat)
                .map_err(engine_failed("engine-acquire-state"))?;
        } else {
            self.taken[seat] = SeatTaken::Free;
        }
        Ok(())
    }

    /// **`get_seat_capacity`**: the seat's figures and the workspace's placement report.
    pub(crate) fn seat_capacity(
        &self,
        slot: u32,
        policy: &WorkspacePolicyRepr,
    ) -> NvidiaResult<(SeatCapacityRepr, PlacementReportRepr)> {
        // **a fenced group's figures are the loss** (the 3090's F4 check: the host asks the seat's capacity after a call
        // answered PARTIAL to tell a lost device from a request's error, and the figures read from the host's books said
        // the group ran)
        if self.engine.lost().is_some() {
            return Err(NvidiaRefusal::Driver {
                call: "tensor-group-fenced",
                code: -1,
            });
        }
        // the pool's blocks counted once for the seat's figures, the limit and the report (a walk of every block's holders)
        let pool_blocks = self.seats.pool_blocks();
        let mut capacity = self.seats.capacity(index(slot)?, pool_blocks)?;
        capacity.minimum_prefill_chunk = self.engine.prompt_cut_grid();
        // **A workspace alone on its card answers the blocks its budget can ever hold** (the 3090's 32,867-token request on
        // a 2,383-block range was answered 429 "fits when a request in flight finishes" with nothing in flight: `P` less the
        // recurrent pages and the arenas' slack held 1,902 blocks at most): its block limit, refit from the ledger's reach,
        // which alone is all of `P`, so a request past it is told it never fits. Beside another workspace the reach is the
        // moment's, so the range stands and a request waits for the room the other gives back (the Mac's rule).
        // A host KV store adds its slots to either figure: a request past the card's blocks is served by spilling into it, and
        // only one past the card and the store together never fits.
        if let Some(budget) = &self.budget
            && !self.shares_its_card()
        {
            // a drafting request maps its own ring at its first follow and keeps it, so the blocks it can ever hold are
            // one ring record short of the rest; the records of the seats with no promise (idle, the host's to retire)
            // are not counted against it
            let idle = self.idle_record_bytes(index(slot)?);
            let limit = budget
                .block_limit(
                    self.engine
                        .one_budget_state_mapped()
                        .saturating_sub(idle)
                        .saturating_add(self.engine.one_budget_ring_record()),
                    self.engine.one_budget_fixed_slack(),
                )
                .max(self.seats.block_limit())
                .min(pool_blocks);
            // a card whose `P` holds no streaming ring beside a step's write tail cannot stream: a request past its blocks
            // never fits (a 400 named by the host, not a 429 that waits for room that never comes)
            let tile = crate::emitter::kernels::paged_flash::PAGED_FLASH_ROWS;
            // the shortest row that streams: one block past the card's
            let floor_ring = self.engine.streaming_ring_bytes_for(
                1,
                tile,
                (self.seats.block_limit() + 1) * self.seats.block(),
            );
            let streams = floor_ring == 0
                || self
                    .budget_blocks_with_rings(floor_ring.saturating_sub(idle))
                    .is_some_and(|blocks| blocks >= self.seats.spill_keep().max(1));
            // and the deep slots the one staged seat reaches below the store (decision 8, AMD's `stage_reach_blocks`)
            let store = if streams {
                self.seats.store_slots() + self.seats.stage_window()
            } else {
                0
            };
            capacity.pool_blocks = (limit + store) as u64;
        }
        // A seat that rewinds (the dense engine) is parked on the pool's block grid: one block's bytes and
        // positions, and how many more whole-window copies the store could take. A seat that cannot rewind is
        // parked whole at the positions it stands at, which needs no figure of a block.
        if self.engine.snapshot_page_bytes() == 0 && self.prefix_budget > 0 {
            let widest = self.widest_parked_bytes();
            capacity.prefix_bytes_per_block = self.seats.block_bytes();
            capacity.prefix_block_positions = self.seats.block() as u64;
            capacity.widest_parked_prefix_bytes = widest;
            capacity.parked_prefix_capacity = self
                .prefix_budget
                .saturating_sub(self.parked.bytes())
                .checked_div(widest)
                .unwrap_or(0);
        }
        let mut report = self.seats.placement_report(policy, pool_blocks);
        // **Under one byte budget the report reads the card now and names what the pool has mapped** (the memory plan's S3,
        // its backend half): `card_free` a fresh read of the card's free memory, `cache_bytes` the pool's mapped bytes (its
        // granules, the scratch blocks included) and the recurrent pages and drafter ring records mapped, which the host's
        // warm-up reads before and after
        if self.budget.is_some()
            && let Some(free) = self.engine.card_free_now()
        {
            report.card_free_present = 1;
            report.card_free = free;
            // the card's free blocks as the shared room road counts them: the backed free blocks and what the budget can
            // still back past the promised seats' records
            let wanted = tenta_pool_runtime::RecordDemand::records_still_wanted(self, None, false);
            report.free = self.seats.shared().card_free_blocks_beside(
                self.budget
                    .as_ref()
                    .and_then(|budget| budget.account.as_deref()),
                wanted,
            ) as u64;
            // the stored blocks' lanes mapped on the card past the card's own granules, counted here once (the state's
            // records leave them out, `lanes_mapped_bytes`)
            report.cache_bytes = self
                .engine
                .pool_mapped_bytes(self.seats.block_bytes())
                .saturating_add(self.engine.one_budget_state_mapped())
                .saturating_add(self.seats.shared().stored_hold().backed);
        } else if self.engine.maps_its_own_pool() {
            // **a pool its engine maps on demand is what it has mapped** (the review of the GB10 VoxCPM2 series, finding
            // 4): the table's reach is no holding, and the host's `vram_parts` line takes this figure off the card's
            report.cache_bytes = self
                .engine
                .pool_mapped_bytes(self.seats.block_bytes())
                .saturating_add(self.engine.one_budget_state_mapped());
        }
        Ok((capacity, report))
    }

    /// **The seven prefix words** — `park_prefix`, `unpark_prefix`, `drop_parked_prefix`,
    /// `read_parked_prefix`, `admit_parked_prefix`, `restore_prefix_bytes`, `graft_prefix_bytes` —
    /// **answer a miss**: zero, after the seat they name is admitted.
    pub(crate) fn prefix_miss(&self, slot: u32) -> NvidiaResult<u64> {
        self.seats.admit(index(slot)?)?;
        self.not_pending(index(slot)?)?;
        Ok(0)
    }

    // ---- group 15: decode_batched ----------------------------------------------------------------

    /// **One decode step per named seat in one engine step**, the logits rows answered in the order
    /// of `steps` (one vocabulary wide each) and every presence byte set. `output_bytes` is the
    /// room of the destination the caller will copy the rows into; it must hold every row.
    /// Everything is admitted before the first seat moves.
    pub(crate) fn decode_batched(
        &mut self,
        steps: &[BatchedStepRepr],
        presence: &mut [u8],
        output_bytes: usize,
    ) -> NvidiaResult<Vec<f32>> {
        self.admit_batch_shape(steps, presence)?;
        let needed = self
            .row_bytes()
            .checked_mul(steps.len())
            .ok_or(NvidiaRefusal::TooLarge)?;
        if needed > output_bytes {
            return Err(malformed("a batch of rows wider than the output window"));
        }
        let mut logits = vec![0f32; needed / 4];
        let mut rows: Vec<&mut [f32]> = logits.chunks_exact_mut(self.vocabulary).collect();
        self.decode_rows(steps, presence, &mut rows)?;
        Ok(logits)
    }

    /// [`Self::decode_batched`] into the caller's rows: step `j`'s logits written into `rows[j]`, which must be one
    /// vocabulary wide, with no intermediate buffer.
    pub(crate) fn decode_rows(
        &mut self,
        steps: &[BatchedStepRepr],
        presence: &mut [u8],
        destinations: &mut [&mut [f32]],
    ) -> NvidiaResult<()> {
        self.admit_batch_shape(steps, presence)?;
        if destinations.len() != steps.len() {
            return Err(malformed("one destination a step"));
        }
        if destinations.iter().any(|row| row.len() != self.vocabulary) {
            return Err(malformed("a destination that is not one vocabulary wide"));
        }
        self.decode_then(steps, presence, false, |engine, _, range| {
            engine.logits_into(&mut destinations[range])
        })
    }

    /// **`step_greedy`** (ABI 32 group 33, ADR-0063): [`Self::decode_rows`] with a flag a step. A step flagged `1`
    /// answers the greedy pick of its row into the next record of `answers` and its row never crosses; every other
    /// step's row goes to the next destination of `destinations`, both in step order. The picks are the rule of
    /// `GreedyPickRepr::of_row` over the row the engine computed, made on the card by an engine that makes them
    /// there and over the rows read otherwise.
    pub(crate) fn decode_greedy_rows(
        &mut self,
        steps: &[BatchedStepRepr],
        flags: &[u8],
        destinations: &mut [&mut [f32]],
        answers: &mut [GreedyPickRepr],
        presence: &mut [u8],
    ) -> NvidiaResult<()> {
        self.admit_batch_shape(steps, presence)?;
        let flagged = flags.iter().filter(|flag| **flag == 1).count();
        if flags.len() != steps.len()
            || flags.iter().any(|flag| *flag > 1)
            || answers.len() != flagged
            || destinations.len() != steps.len() - flagged
        {
            return Err(malformed(
                "a flag a step, a row an unflagged step, a record a flagged one",
            ));
        }
        if destinations.iter().any(|row| row.len() != self.vocabulary) {
            return Err(malformed("a destination that is not one vocabulary wide"));
        }
        let vocabulary = self.vocabulary;
        let wanted_all = flags.iter().filter(|flag| **flag == 0).count();
        self.decode_then(
            steps,
            presence,
            wanted_all == 0,
            |engine, stepped, range| {
                let pass = &flags[range.clone()];
                let before = flags[..range.start]
                    .iter()
                    .filter(|flag| **flag == 0)
                    .count();
                let answered_before = range.start - before;
                let wanted: Vec<usize> = (0..pass.len()).filter(|at| pass[*at] == 0).collect();
                let picked: Vec<usize> = (0..pass.len()).filter(|at| pass[*at] == 1).collect();
                let mine = &mut destinations[before..before + wanted.len()];
                if picked.is_empty() {
                    return engine.logits_into(mine);
                }
                let picks = match stepped {
                    Some(picks) => Some(picks),
                    None => engine.greedy_picks(pass.len())?,
                };
                match picks {
                    Some(records) => {
                        for (answer, at) in answers[answered_before..].iter_mut().zip(&picked) {
                            let [token, candidates, value, reserved] = records[*at];
                            *answer = GreedyPickRepr {
                                token,
                                candidates,
                                value,
                                reserved,
                            };
                        }
                        if wanted.is_empty() {
                            Ok(())
                        } else {
                            engine.logits_rows_into(&wanted, mine)
                        }
                    }
                    None => {
                        // an engine with no pick on its card: the rows are read and scanned here
                        let mut scratch: Vec<Vec<f32>> =
                            picked.iter().map(|_| vec![0.0; vocabulary]).collect();
                        {
                            let mut slots: Vec<&mut [f32]> = Vec::with_capacity(pass.len());
                            let mut rows = mine.iter_mut();
                            let mut spare = scratch.iter_mut();
                            for flag in pass {
                                if *flag == 1 {
                                    slots.extend(spare.next().map(Vec::as_mut_slice));
                                } else {
                                    slots.extend(rows.next().map(|row| &mut **row));
                                }
                            }
                            engine.logits_into(&mut slots)?;
                        }
                        for (answer, row) in answers[answered_before..].iter_mut().zip(&scratch) {
                            *answer = GreedyPickRepr::of_row(row);
                        }
                        Ok(())
                    }
                }
            },
        )?;
        // **a greedy decode row names its seat's next draft** (the position past it after its pick): a round that drafts
        // after a plain one then drafts every such seat in the first ask's one pass, where each asked a pass of its own; a
        // pick that is no token (a row with no number, or none above negative infinity) names none
        let mut picked = answers.iter();
        for (step, flag) in steps.iter().zip(flags) {
            if *flag == 1
                && let Some(pick) = picked.next()
                && let Some(token) = pick.chosen()
                && (token as usize) < vocabulary
            {
                // (the row stands one below where its seat stands now)
                let seat = step.slot as usize;
                self.engine.dflash_expect_after(
                    seat,
                    self.seats.held(seat).saturating_sub(1),
                    token,
                );
            }
        }
        Ok(())
    }

    /// **`step_sampled`** (ABI 45 group 42): [`Self::decode_greedy_rows`] with a kind a step. A step of kind `2` answers
    /// its sampled pick into the next record of `drawn` (`SampledPickRepr::of_row` under the step's parameters, drawn on
    /// the card by an engine that draws there and from the row read otherwise) and its row never crosses; kinds `0` and
    /// `1` answer a row and a greedy pick as `step_greedy` does. Records and rows follow in step order.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn decode_sampled_rows(
        &mut self,
        steps: &[BatchedStepRepr],
        kinds: &[u8],
        params: &[SamplingParamsRepr],
        destinations: &mut [&mut [f32]],
        answers: &mut [GreedyPickRepr],
        drawn: &mut [SampledPickRepr],
        presence: &mut [u8],
    ) -> NvidiaResult<()> {
        self.admit_batch_shape(steps, presence)?;
        let count = |kind: u8| kinds.iter().filter(|candidate| **candidate == kind).count();
        if kinds.len() != steps.len()
            || params.len() != steps.len()
            || kinds.iter().any(|kind| *kind > 2)
            || answers.len() != count(1)
            || drawn.len() != count(2)
            || destinations.len() != count(0)
        {
            return Err(malformed(
                "a kind and a parameter record a step, a row a step of kind 0, a record a step of kind 1 or 2",
            ));
        }
        if destinations.iter().any(|row| row.len() != self.vocabulary) {
            return Err(malformed("a destination that is not one vocabulary wide"));
        }
        let vocabulary = self.vocabulary;
        // every row is greedy: the pick rides the step's own wait
        let all_greedy = kinds.iter().all(|kind| *kind == 1);
        self.decode_then(steps, presence, all_greedy, |engine, stepped, range| {
            let pass_kinds = &kinds[range.clone()];
            let before = |kind: u8| kinds[..range.start].iter().filter(|k| **k == kind).count();
            let (rows_before, greedy_before, drawn_before) = (before(0), before(1), before(2));
            let at_of = |kind: u8| -> Vec<usize> {
                (0..pass_kinds.len())
                    .filter(|at| pass_kinds[*at] == kind)
                    .collect()
            };
            let (wanted, greedy_at, drawn_at) = (at_of(0), at_of(1), at_of(2));
            let mine = &mut destinations[rows_before..rows_before + wanted.len()];
            let greedy_picks = if greedy_at.is_empty() {
                None
            } else {
                match stepped {
                    Some(picks) => Some(picks),
                    None => engine.greedy_picks(pass_kinds.len())?,
                }
            };
            let requests: Vec<(u32, SamplingParamsRepr)> = drawn_at
                .iter()
                .map(|at| (*at as u32, params[range.start + *at]))
                .collect();
            let drawn_picks = if requests.is_empty() {
                None
            } else {
                engine.sampled_picks(&requests)?
            };
            let read_greedy = !greedy_at.is_empty() && greedy_picks.is_none();
            let read_drawn = !drawn_at.is_empty() && drawn_picks.is_none();
            // the rows read here: those of the picks the engine did not make
            let reads: Vec<usize> = (0..pass_kinds.len())
                .filter(|at| {
                    (read_greedy && pass_kinds[*at] == 1) || (read_drawn && pass_kinds[*at] == 2)
                })
                .collect();
            let mut scratch: Vec<Vec<f32>> = reads.iter().map(|_| vec![0.0; vocabulary]).collect();
            if !reads.is_empty() {
                let mut slots: Vec<&mut [f32]> =
                    scratch.iter_mut().map(Vec::as_mut_slice).collect();
                engine.logits_rows_into(&reads, &mut slots)?;
            }
            if !wanted.is_empty() {
                engine.logits_rows_into(&wanted, mine)?;
            }
            let row_of = |at: usize| {
                reads
                    .iter()
                    .position(|read| *read == at)
                    .map(|i| &scratch[i])
            };
            for (answer, at) in answers[greedy_before..].iter_mut().zip(&greedy_at) {
                *answer = match &greedy_picks {
                    Some(records) => {
                        let [token, candidates, value, reserved] = records[*at];
                        GreedyPickRepr {
                            token,
                            candidates,
                            value,
                            reserved,
                        }
                    }
                    None => GreedyPickRepr::of_row(row_of(*at).ok_or("a greedy row not read")?),
                };
            }
            for (slot, (answer, at)) in drawn[drawn_before..].iter_mut().zip(&drawn_at).enumerate()
            {
                *answer = match &drawn_picks {
                    Some(records) => {
                        let [token, candidates, rounds, reserved] = records[slot];
                        SampledPickRepr {
                            token,
                            candidates,
                            draws: rounds,
                            reserved,
                        }
                    }
                    None => SampledPickRepr::of_row(
                        row_of(*at).ok_or("a sampled row not read")?,
                        &params[range.start + *at],
                    ),
                };
            }
            Ok(())
        })
    }

    /// The steps admitted, run as one engine step, `readback` taking what the batch answers; the seats moved as
    /// [`Self::decode_rows`] moves them. With `picks` the engine step also makes the greedy picks of the rows (one wait
    /// for both) and `readback` is handed them, `None` where the engine makes none.
    fn decode_then(
        &mut self,
        steps: &[BatchedStepRepr],
        presence: &mut [u8],
        picks: bool,
        mut readback: impl FnMut(
            &mut E,
            Option<Vec<[u32; 4]>>,
            std::ops::Range<usize>,
        ) -> Result<(), EngineError>,
    ) -> NvidiaResult<()> {
        let (rows, reaches) = self.admit_decode(steps)?;
        // Admitted: from here a failure leaves the named seats unknown.
        let seats: Vec<usize> = reaches.iter().map(|&(seat, _)| seat).collect();
        let started = Instant::now();
        let marks = self.run(&seats, |served| {
            for &(seat, reach) in &reaches {
                served.prepare(seat, reach, reach == 1)?;
            }
            // each decode row's mark stands at its own row (a chained round given up steps that position again)
            let marks = served
                .seats
                .take_marks(reaches.iter().map(|&(seat, reach)| {
                    (
                        seat,
                        tenta_pool_runtime::next_pass_first(reach - 1, 1, false),
                    )
                }));
            // A step wider than the engine's pass is cut in step order into calls of at most `pass_rows`
            // rows; each row is the same single-token step whichever call carries it, and the logits of a
            // call are read before the next call overwrites them.
            for start in (0..rows.len()).step_by(served.pass_rows) {
                let range = start..(start + served.pass_rows).min(rows.len());
                let pass = &rows[range.clone()];
                let stepped = if picks {
                    served.stepped(pass, true, |engine| engine.step_picks(pass))?
                } else {
                    served.stepped(pass, true, |engine| engine.step(pass, 1))?;
                    None
                };
                readback(&mut served.engine, stepped, range)
                    .map_err(engine_failed("engine-logits"))?;
            }
            Ok(marks)
        })?;
        let share = started.elapsed().as_nanos() / steps.len() as u128;
        for &(seat, reach) in &reaches {
            self.seats.set_held(seat, reach);
            self.seats.set_occupancy(seat, share);
        }
        self.commit_ring_marks(marks);
        presence.fill(1);
        Ok(())
    }

    /// **Every refusal of a decode batch**, before any seat moves: each step admitted against its seat (named once,
    /// starting at zero or where the seat stands), the images the rows imply, and the pool's blocks for every seat
    /// together. The engine's rows and each seat's reach, in step order.
    fn admit_decode(&mut self, steps: &[BatchedStepRepr]) -> NvidiaResult<AdmittedDecode> {
        let mut rows = Vec::with_capacity(steps.len());
        let mut reaches: Vec<(usize, usize)> = Vec::with_capacity(steps.len());
        for step in steps {
            step.admit()
                .map_err(|_| malformed_struct("BatchedStepRepr"))?;
            let seat = index(step.slot)?;
            if reaches.iter().any(|&(other, _)| other == seat) {
                return Err(malformed("a batch that names one seat twice"));
            }
            let at = self.admit_run(seat, step.position, &[step.token])?;
            reaches.push((seat, at + 1));
            rows.push(StepRow {
                slot: step.slot,
                token: step.token,
                position: u32::try_from(at).map_err(|_| NvidiaRefusal::TooLarge)?,
            });
        }
        let passes: Vec<&[StepRow]> = rows.chunks(self.pass_rows).collect();
        self.precheck_images(&passes, &[], true)?;
        self.admit_blocks(&reaches)?;
        self.admit_state_pages(&reaches)?;
        let runs: Vec<(usize, usize, usize)> = reaches
            .iter()
            .map(|&(seat, reach)| (seat, reach - 1, reach))
            .collect();
        self.admit_rings(&runs)?;
        Ok((rows, reaches))
    }

    /// **Admits every seat's block demand together, the recurrent pages no seat holds given back first where they stand in
    /// its way** ([`NvidiaSeatPool::admit_batch`], nothing changed on a refusal): under one byte budget the block limit is
    /// `P` less the pages mapped, and a page a released or retired seat left stays mapped until room is wanted (a retire's
    /// unmap is a context-wide drain, and the next request's acquire maps it again), so a batch that grows past the card's
    /// free blocks first unmaps the pages past the highest one held (`trim_state_pages`) and derives the limit again, before
    /// its growth is asked: with a host store a batch past the limit spills rather than being refused, so the page must go
    /// before the trial, and again after a refusal of a growth the free blocks hold but other seats' promises do not. (The
    /// 27B beside the 0.8B on one 3090: the page of the seat the host had retired kept 80 MB of the limit from the one seat
    /// left, whose prefill chunk found no free block with nothing else in flight; the host answered 500.)
    pub(crate) fn admit_blocks(&mut self, reaches: &[(usize, usize)]) -> NvidiaResult<()> {
        // a decode step writes from where its seat stands (a step at zero from zero), a verify run too
        let runs = self.seats.decode_runs(reaches);
        self.admit_blocks_from(&runs)
    }

    /// **[`Self::admit_blocks`] for runs whose first positions are named** (`(seat, first, reach)`: a prompt chunk may start
    /// a seat again at zero), so the shared room road spills no block of a seat its own step rewrites, and a pool of ring
    /// lanes counts a seat its step starts again from its heads at zero ([`NvidiaSeatPool::admit_runs`]).
    ///
    /// # Errors
    /// As [`Self::admit_blocks`].
    pub(crate) fn admit_blocks_from(&mut self, runs: &[(usize, usize, usize)]) -> NvidiaResult<()> {
        // a seat's step of one row is past its prompt: it stages nothing more
        for &(seat, first, reach) in runs {
            if reach <= first + 1 {
                self.staging_prompts.remove(&seat);
            }
        }
        // **a word of decode rows alone gives the pass scratch's spare back where a seat's row maps a store slot**: no
        // prompt run of this word takes it again, and the fill ahead backs the extents the decoding seats' stored blocks
        // come back to (Qwen4-35B-A3B's 32K on one 3090 decoded 100 t/s reading 1,536 stored blocks in place beside the
        // 726 MB spare, where 126.7 without the store). A prompt's words between its runs keep it, so no run maps it again
        if !runs.is_empty()
            && runs.iter().all(|&(_, first, reach)| reach <= first + 1)
            && self.pass_scratch_spare_bytes() > 0
            && self.seats.rows_in_the_store()
        {
            self.give_back_pass_scratch(false)?;
        }
        if self.seats.card_spills() {
            return self.admit_room(runs);
        }
        let reaches: Vec<(usize, usize)> =
            runs.iter().map(|&(seat, _, reach)| (seat, reach)).collect();
        if self.budget.is_some() && self.seats.batch_outgrows_free(&reaches)? {
            let _ = self.engine.trim_state_pages();
        }
        // a seat of ring lanes is promised its rings for its run's word first (`word_runs`: a decoding seat's rings at the
        // decode bound), so the batch is counted against the promises its runs keep; asked again with the batch, unchanged
        // where it was answered
        let ask = |seats: &mut crate::plugin::seats::NvidiaSeatPool| {
            seats.word_runs(runs).and_then(|()| seats.admit_runs(runs))
        };
        let answer = match ask(&mut self.seats) {
            // a growth the free blocks hold that other seats' promises refuse
            Err(NvidiaRefusal::PoolBlocksShort { .. })
                if self.budget.is_some() && self.engine.trim_state_pages().unwrap_or(0) > 0 =>
            {
                ask(&mut self.seats)
            }
            answer => answer,
        };
        // a decode run ended its seat's lean on the pass scratch
        self.settle_pass_scratch();
        // **a pool backed in extents backs what the batch lacks first** (ADR-0069 N1, AMD's ruling: `P` is backed before
        // anything else makes room), past the records the promised seats still map, and the batch is asked again
        match answer {
            Err(NvidiaRefusal::PoolBlocksShort { bytes_short }) if self.seats.in_extents() => {
                let block = self.seats.block_bytes().max(1);
                self.back_for_step(
                    usize::try_from(bytes_short.div_ceil(block)).unwrap_or(usize::MAX),
                )?;
                ask(&mut self.seats)
            }
            answer => answer,
        }
    }

    /// **A step of a seat staged from the key/value disk tier refused by name before anything moves** (a peek at the
    /// table's staged region, and on a one-depth tier its tiered region, before the room road, any rise and any mapping),
    /// where the engine runs no staged pass ([`StepEngine::staged_pass_refusal`]: Gemma 4's program, as AMD's).
    ///
    /// # Errors
    /// One of `seats` is the staged seat and the engine steps none.
    fn refuse_a_staged_seat(&self, seats: impl IntoIterator<Item = usize>) -> NvidiaResult<()> {
        if let Some(why) = self.engine.staged_pass_refusal()
            && let Some(staged) = self.seats.staged_seat().or(self.seats.tiered_seat())
            && seats.into_iter().any(|seat| seat == staged)
        {
            return Err(NvidiaRefusal::NotComputed(why.to_owned()));
        }
        Ok(())
    }

    /// **Makes a batch's room on the shared room road before anything runs** (ADR-0069 N1, a pool spilling into a host
    /// store over one card's device; AMD's `room_for_reach`): every seat of the window, the recurrent pages no seat holds
    /// given back first where the batch outgrows the free blocks, then one `SeatPool::card_room_for` for the whole
    /// batch's growth before any seat is mapped (`P` backed first, then the one spill order and AMD's amounts, the copies
    /// on the compute stream and the moved rows sent; [`Self::card_room`]), then each seat's whole reach held to what its
    /// mapping may take now (`SeatPool::reach_short`) and, in a batch of several, mapped (its row written by its step).
    /// A shortfall answers the shared `pool_room_short: ... bytes_short=<N>` (`BUSY`, memory), with nothing written to any
    /// seat's positions.
    ///
    /// # Errors
    /// A seat or a reach outside the window, the store's pages refused, the room short, or the device's refusal of a
    /// backing, a drain, a copy or a row.
    fn admit_room(&mut self, runs: &[(usize, usize, usize)]) -> NvidiaResult<()> {
        self.refuse_a_staged_seat(runs.iter().map(|&(seat, ..)| seat))?;
        let reaches: Vec<(usize, usize)> =
            runs.iter().map(|&(seat, _, reach)| (seat, reach)).collect();
        for &(seat, reach) in &reaches {
            self.seats.admit(seat)?;
            if reach > self.seats.window() {
                return Err(NvidiaRefusal::TooLarge);
            }
        }
        if self.budget.is_some() && self.seats.batch_outgrows_free(&reaches)? {
            let _ = self.engine.trim_state_pages();
        }
        // a seat of ring lanes is promised its rings for its run's word first (`word_runs`), as on the road without a store
        self.seats.word_runs(runs)?;
        // **each seat's room is made in its turn, as AMD's batched pass makes it** (`card_room_for` a row, the asker's
        // quantum on its own growth, ADR-0069 §3's one rule), every member of the batch named with the position its step
        // writes from, so no seat's room spills a block another member is about to write (the shared keep tail of every
        // member's write range: a chunk wider than a keep tail, mapped in an earlier turn, keeps its whole write range)
        let members: Vec<usize> = runs.iter().map(|&(seat, _, _)| seat).collect();
        self.rise_for_pass(&members)?;
        let extents = room_constants(self.seats.spill_rule()).extents;
        let writes: Vec<(usize, usize)> =
            runs.iter().map(|&(seat, first, _)| (seat, first)).collect();
        for &(seat, first, reach) in runs {
            self.card_room(seat, first, reach, &writes)?;
            // each of the seat's regions through its own reach (a seat of ring lanes: every lane from its own first
            // position, `SeatLanes::lane_regions`; one lane: the seat itself)
            for (region, first_of_region) in self.seats.shared().lanes.lane_regions(seat) {
                let region_reach = reach.saturating_sub(first_of_region);
                let short = self
                    .seats
                    .shared()
                    .reach_short(region, region_reach, &extents)
                    .map_err(|refusal| {
                        pool_refusal(tenta_pool_runtime::PoolRefusal::Table(refusal))
                    })?;
                if let Some(refusal) = short {
                    let refused = self
                        .seats
                        .shared()
                        .mapping_refusal(region, region_reach, refusal, 0, self.account(), None)
                        .unwrap_or_else(tenta_pool_runtime::PoolRefusal::Table);
                    return Err(pool_refusal(refused));
                }
            }
            // every seat of a batch of several is mapped in its turn, so no later road of the admission takes its room and
            // no seat's step spills for it; a seat alone is left to its step (an image's room maps nothing)
            if runs.len() > 1 {
                self.seats.map_and_rows(seat, reach)?;
            }
        }
        Ok(())
    }

    /// **Raises the blocks of a pass's `seats` from the disk tier into the host store before any of them maps its row**
    /// (ADR-0069 amendment of 2026-11-23, decision 3; AMD's `rise_for_pass`): every seat's rise is asked with the whole
    /// pass as its step, so their copies run together and no road sinks a member before its pass; while any is in flight
    /// the step waits seated with the ordinary `BUSY` (`a step is in flight: a-transfer-in-flight`), which writes no group
    /// 39 memory record, before any dispatch. Nothing on a table without deep slots (every rise answers `Whole`).
    ///
    /// The staged seat steps as it stands (it never rises).
    ///
    /// # Errors
    /// The step's wait; the pool's room refusal where no slot can be made for a rise; a job the tier's queue refuses.
    fn rise_for_pass(&mut self, seats: &[usize]) -> NvidiaResult<()> {
        let mut waits = false;
        for &seat in seats {
            let risen = tenta_pool_runtime::SeatPool::rise_before_step(self, seat, seats);
            // the jobs the rise committed rename the handles now, as the room road's do
            self.rename_spilled_blocks();
            match risen? {
                tenta_pool_runtime::StepRise::Whole => {}
                tenta_pool_runtime::StepRise::InFlight { .. } => waits = true,
                // the staged seat never rises: its pass reads its tier blocks through the staging sets (decision 8)
                tenta_pool_runtime::StepRise::Staged { .. } => {}
            }
        }
        if waits {
            return Err(NvidiaRefusal::StepInFlight("a-transfer-in-flight"));
        }
        Ok(())
    }

    /// **Makes the blocks a pass writes the card's, for every seat of it that rewinds** (`SeatPool::write_ready_before_step`,
    /// ADR-0069's amendment of 2026-11-25, decision 2; AMD's `write_ready_for_pass`): each member of `writes` at the
    /// position its step writes from, asked after its rise ([`Self::rise_for_pass`]: no block of it is deep). A seat whose
    /// blocks from its base are below the card, or leaving in a spill in flight, is **cut to its base once**
    /// ([`Self::cut_for_write`]) and asked again; while the block its base lies inside fills back, the pass waits seated
    /// with the ordinary `BUSY` (`a step is in flight: a-transfer-in-flight`), before any dispatch, and its seats step again
    /// once the copy landed. Every member is asked, so their fills run together. Nothing for a pool whose seats cannot
    /// rewind (a step begins where its seat stands, so the keep tail holds what it writes) or that spills into no store
    /// through the shared room road (a tensor group's ranks spill on their own road, and the group, the counted
    /// exception, holds no seat that rewinds).
    ///
    /// # Errors
    /// The pass's wait; the pool's room refusal where no card block can be made for a fill; a cut or a row refused; the
    /// manager's fault where a seat cut to its base still holds blocks below the card from there.
    fn write_ready_for_pass(&mut self, writes: &[(usize, usize)]) -> NvidiaResult<()> {
        if !self.seats.rewinds() || !self.seats.card_spills() {
            return Ok(());
        }
        let mut waits = false;
        let mut asked: Vec<usize> = Vec::with_capacity(writes.len());
        for &(seat, base) in writes {
            if asked.contains(&seat) {
                continue;
            }
            asked.push(seat);
            let mut answer = self.write_ready(seat, base)?;
            // (cut on this answer only: a cut repeated while the fill is in flight would void it)
            if let tenta_pool_runtime::StepWrite::Cut { to, .. } = answer {
                self.cut_for_write(seat, to)?;
                answer = self.write_ready(seat, base)?;
            }
            match answer {
                tenta_pool_runtime::StepWrite::Ready => {}
                tenta_pool_runtime::StepWrite::InFlight => waits = true,
                tenta_pool_runtime::StepWrite::Cut { to, past } => {
                    return Err(pool_refusal(tenta_pool_runtime::PoolRefusal::Fault {
                        detail: format!(
                            "seat {seat} cut to {to} for its step still holds {past} blocks below the card from there"
                        ),
                    }));
                }
            }
        }
        if waits {
            return Err(NvidiaRefusal::StepInFlight("a-transfer-in-flight"));
        }
        Ok(())
    }

    /// The shared write word for `seat`'s step at `base`; the jobs it committed rename the handles now, as the room road's
    /// do.
    fn write_ready(
        &mut self,
        seat: usize,
        base: usize,
    ) -> NvidiaResult<tenta_pool_runtime::StepWrite> {
        let answer = tenta_pool_runtime::SeatPool::write_ready_before_step(self, seat, base);
        self.rename_spilled_blocks();
        answer
    }

    /// **Cuts `seat` to `positions` for the step about to write from there** ([`Self::write_ready_for_pass`]): the table's
    /// cut alone (every block past it unmapped, a store slot going back with its last holder, the planned moves of those
    /// blocks and of the block the cut ends inside voided), and the seat's row sent to the engine. The engine keeps nothing
    /// else of a seat that rewinds, and a restart at zero is reset where its step is prepared. As AMD's cut, it leaves the
    /// streaming rings and the promises' hold as they stand: the next release or host cut refreshes them, and until then
    /// the room road may spill for rings a freed store no longer needs.
    ///
    /// # Errors
    /// A cut the table refuses, or a row the engine refuses.
    fn cut_for_write(&mut self, seat: usize, positions: usize) -> NvidiaResult<()> {
        self.seats.truncate(seat, positions)?;
        if self.seats.lanes() > 1 {
            return self.send_lane_rows(seat);
        }
        // the blocks the seat holds after the cut, none at zero: the row past them names no block, and the engine keeps its
        // entries past a row it is sent until the step's mapping writes the row through its reach
        let mut row = self.seats.table_row(seat)?;
        row.truncate(self.seats.held_blocks(seat));
        self.engine
            .set_table_row(seat, &row)
            .map_err(engine_failed("engine-set-table-row"))
    }

    /// **`SeatPool::card_room_for` for `seat` through `reach`, writing from `first`**: a spill's failure after it moved the
    /// table answers the device's fencing class (the shared spill tears it, `DeviceErrors::torn`); an ordinary `BUSY` is
    /// never fenced.
    ///
    /// # Errors
    /// The room road's refusal.
    fn card_room(
        &mut self,
        seat: usize,
        first: usize,
        reach: usize,
        writes: &[(usize, usize)],
    ) -> NvidiaResult<()> {
        // the seat and every member of its pass rise first (a pass whose rises `admit_room` asked answers `Whole` here),
        // then the blocks each one's step writes are made the card's
        let mut members: Vec<usize> = writes.iter().map(|&(member, _)| member).collect();
        if !members.contains(&seat) {
            members.push(seat);
        }
        self.rise_for_pass(&members)?;
        self.hold_store_lanes()?;
        let bases: Vec<(usize, usize)> = std::iter::once((seat, first))
            .chain(writes.iter().copied().filter(|&(member, _)| member != seat))
            .collect();
        self.write_ready_for_pass(&bases)?;
        let made = tenta_pool_runtime::SeatPool::card_room_for(self, seat, first, reach, writes);
        // the spill jobs the road committed rename the handles now: a relocation later in the word may hand a freed block on
        self.rename_spilled_blocks();
        // the room road stages a seat whose own need passes the card and the store: its step may name the tier's blocks
        self.engine.stage_seat(self.seats.staged_seat());
        made
    }

    /// The batch's shape before anything else: some steps, a presence byte each, no more than a step's rows.
    fn admit_batch_shape(&self, steps: &[BatchedStepRepr], presence: &[u8]) -> NvidiaResult<()> {
        self.admit_batch_count(steps, presence.len())
    }

    /// [`Self::admit_batch_shape`] over the length of the presence buffer.
    fn admit_batch_count(&self, steps: &[BatchedStepRepr], marks: usize) -> NvidiaResult<()> {
        if steps.is_empty() {
            return Err(NvidiaRefusal::Empty);
        }
        if marks != steps.len() {
            return Err(malformed("a presence buffer that is not one byte per step"));
        }
        Ok(())
    }

    // ---- group 4: execute carrying a prefill chunk -----------------------------------------------

    /// **`execute` of a bound or unbound executable**: the payload's seat (by [`step_seat`]), then
    /// [`Self::prefill`]. `output_bytes` is the output row's room, exactly one row.
    pub(crate) fn execute_payload(
        &mut self,
        bound: bool,
        payload: &[u8],
        output_bytes: usize,
    ) -> NvidiaResult<Vec<f32>> {
        let (named, first, tokens) = decode_step_payload(payload)?;
        let slot = step_seat(bound, named)?;
        self.prefill(slot, first, &tokens, output_bytes)
    }

    /// **A prompt chunk on one seat**: `tokens` at consecutive positions from `first` (zero, or
    /// where the seat stands), run in engine steps of at most its rows, answering the logits of the
    /// last token only (the row written at output offset zero). `output_bytes` must be exactly one
    /// row.
    pub(crate) fn prefill(
        &mut self,
        slot: u32,
        first: u64,
        tokens: &[u32],
        output_bytes: usize,
    ) -> NvidiaResult<Vec<f32>> {
        if output_bytes != self.row_bytes() {
            return Err(malformed("an output window that is not one logits row"));
        }
        let seat = index(slot)?;
        let first = self.admit_run(seat, first, tokens)?;
        self.admit_group_origin([u32::try_from(first).map_err(|_| NvidiaRefusal::TooLarge)?])?;
        let reach = first + tokens.len();
        if self.images.is_some() {
            let every: Vec<StepRow> = tokens
                .iter()
                .zip(first..)
                .map(|(&token, position)| StepRow {
                    slot,
                    token,
                    position: position as u32,
                })
                .collect();
            let passes: Vec<&[StepRow]> = every.chunks(self.prompt_pass_rows()).collect();
            let restarted: &[usize] = if first == 0 { &[seat] } else { &[] };
            self.precheck_images(&passes, restarted, false)?;
        }
        self.admit_blocks_from(&[(seat, first, reach)])?;
        self.admit_state_pages(&[(seat, reach)])?;
        // a prompt that spills into the store streams: its rings are made, or it is answered `records-short need=ring`
        // with nothing written (the lone prefill word had stepped a streamed seat with no ring made, a device loss)
        self.admit_rings(&[(seat, first, reach)])?;
        let started = Instant::now();
        let (logits, marks) = self.run(&[seat], |served| {
            served.prepare(seat, reach, first == 0)?;
            // a prompt piece's mark stands at its end: no road gives a written piece back
            let marks = served.seats.take_marks(std::iter::once((
                seat,
                tenta_pool_runtime::next_pass_first(first, tokens.len(), false),
            )));
            let mut at = first;
            let mut last = Vec::new();
            for pass in tokens.chunks(served.prompt_pass_rows()) {
                let rows = pass
                    .iter()
                    .zip(at..)
                    .map(|(&token, position)| {
                        Ok(StepRow {
                            slot,
                            token,
                            position: u32::try_from(position)
                                .map_err(|_| NvidiaRefusal::TooLarge)?,
                        })
                    })
                    .collect::<NvidiaResult<Vec<_>>>()?;
                served.stepped(&rows, false, |engine| {
                    engine.step_prompt(&rows, rows.len(), false)
                })?;
                at += pass.len();
                served.seats.set_held(seat, at);
                last = served.read_row(rows.len() - 1)?;
            }
            Ok((last, marks))
        })?;
        self.commit_ring_marks(marks);
        self.seats.set_occupancy(seat, started.elapsed().as_nanos());
        Ok(logits)
    }

    // ---- group 16: serving support ---------------------------------------------------------------

    /// **`set_prefix_store_budget`**: the host bytes the parked-seat store may hold, the store reserved for them now
    /// (`hold_park_store`: page-locked host memory, at the start and never while serving; pages the system refuses cut the
    /// store, or leave it out, and never fail the word). `BUSY` while a seat is parked (nothing changed) or the card's copy
    /// queue went without a certain retirement; a workspace word, the seat is admitted only.
    /// **`stage_side_rows`** (ABI 78, group 50): a workspace word, its rows kept by the engine for the next step word; a
    /// model whose step reads none, or rows of another shape, is refused `INVALID` with nothing kept.
    pub(crate) fn stage_side_rows(
        &mut self,
        slot: u32,
        rows: tenta_device::plugin::repr::StepSideRows,
    ) -> NvidiaResult<()> {
        if slot != 0 {
            return Err(malformed("stage_side_rows names the workspace, slot zero"));
        }
        self.engine.stage_side_rows(rows).map_err(|error| {
            eprintln!("tenta-backend-nvidia stage_side_rows refused: {}", error.0);
            malformed("side rows this model's step does not read")
        })
    }

    pub(crate) fn set_prefix_store_budget(&mut self, slot: u32, bytes: u64) -> NvidiaResult<()> {
        self.seats.admit(index(slot)?)?;
        self.hold_park_store(bytes)?;
        self.prefix_budget = bytes;
        Ok(())
    }

    // ---- group 22: the drafter -------------------------------------------------------------------------

    /// **`attach_drafter`**: the drafter of `shape` from `image`, every seat holding nothing. Refused `BUSY` otherwise.
    pub(crate) fn attach_drafter(&mut self, shape: &DFlashShape, image: &[u8]) -> NvidiaResult<()> {
        if (0..self.seats.seats()).any(|seat| self.seats.held(seat) != 0) {
            return Err(NvidiaRefusal::StillHeld(NvidiaHandleKind::Model));
        }
        // **the store that is the tier loses one seat's ring of its card** (one depth): read before anything is attached,
        // so a ring that leaves the tiered request less than its floor refuses the attach by name with no effect (the
        // host leaves an unwritten drafter out and refuses a written `--drafter on`)
        let narrowed = self.tier_card_less_a_ring(shape)?;
        // the engine gives up the drafter it has only after every check of the new one (a refusal has no effect)
        self.engine
            .attach_dflash(shape, image)
            .map_err(|error| NvidiaRefusal::NotComputed(error.0))?;
        if let Some(card) = narrowed {
            self.seats
                .table_mut()
                .narrow_tier_card(card)
                .map_err(|refusal| {
                    NvidiaRefusal::NotComputed(format!(
                        "the key/value disk tier's card of one request could not be lowered to {card} blocks for the \
                         drafter's ring: {refusal:?}"
                    ))
                })?;
            eprintln!(
                "tenta-backend-nvidia kv_disk_store depth=one one_region_card_blocks={card} cause=drafter-ring"
            );
            self.tier_card = Some(card);
        }
        Ok(())
    }

    /// **The one-region card less one seat's drafter ring** (rounded down), `Some` where it lowers the card the rule holds
    /// now, `None` where the store is not the tier or the ring lowers nothing.
    ///
    /// # Errors
    /// A card below the tiered request's floor, refused by name: the floor in blocks and positions, the card the account
    /// backs beside the ring, and the ways out; a ring that would lower the card while a request is promised.
    fn tier_card_less_a_ring(&mut self, shape: &DFlashShape) -> NvidiaResult<Option<usize>> {
        let Some(held) = self.tier_card else {
            return Ok(None);
        };
        let ring = self.engine.drafter_ring_record_bytes(shape);
        let (card, floor) = self.one_region_rule(ring)?;
        // the table lowers its card only while no region holds a promise (it was read against the larger one): a seat
        // promised before it holds anything is refused here, before the attach, as a held one is
        let promised = self.seats.table_mut().promised_regions();
        if card < held && promised != 0 {
            return Err(NvidiaRefusal::NotComputed(format!(
                "the drafter attaches to a model whose key/value disk tier's card of one request it lowers only while \
                 no request is promised, and {promised} are"
            )));
        }
        if card < floor {
            return Err(NvidiaRefusal::NotComputed(format!(
                "the drafter's ring of {ring} bytes leaves the key/value disk tier's one request {card} card blocks the \
                 account backs, below the tier's floor of {floor} blocks ({} positions): serve a smaller window, give \
                 more --vram, or serve with --drafter off",
                floor * self.seats.block()
            )));
        }
        Ok((card < held).then_some(card))
    }

    /// **`attach_drafter` with a null drafter**: the drafter is taken away.
    pub(crate) fn detach_drafter(&mut self) {
        self.engine.detach_dflash();
    }

    /// **`draft`**: up to `out.len()` proposals after `last_token`, the committed token at the position the seat
    /// holds. A seat the drafter does not know (its context was cut off from the target's: a prefix attached from the
    /// cache) answers none, never a refusal, so one seat's history never takes the drafter from the others.
    pub(crate) fn draft(
        &mut self,
        slot: u32,
        last_token: u32,
        out: &mut [u32],
    ) -> NvidiaResult<u64> {
        let seat = index(slot)?;
        self.seats.admit(seat)?;
        self.not_pending(seat)?;
        if last_token as usize >= self.vocabulary {
            return Err(malformed("a token outside the vocabulary"));
        }
        let held = self.seats.held(seat);
        if !self.engine.dflash_can_draft(seat, held) {
            return Ok(0);
        }
        // a chained pass on the card: a draft would wait for it, so no seat drafts beside it
        if self.chained.is_live() {
            return Ok(0);
        }
        // One draft is a pass of its own over the drafter's weights and the target's head (about 35 ms against a step
        // of 77), so with several seats live the steps already share the weights and a draft per seat costs more than
        // it saves: past DRAFT_SEAT_LIMIT live seats the drafter proposes nothing. A live seat is one in a request (it
        // holds positions and a promise): a seat the host keeps warm between requests holds positions and no promise,
        // and counting it left a lone request after a 12-client burst with no draft (44 tok/s against 90)
        // (an engine whose first ask drafts every seat in one pass is not limited: the host's round gate decides)
        if self.engine.dflash_drafts_one_seat_a_pass()
            && (0..self.seats.seats())
                .filter(|other| {
                    self.seats.held(*other) > 0 && self.seats.promised_blocks(*other) > 0
                })
                .count()
                > DRAFT_SEAT_LIMIT
        {
            return Ok(0);
        }
        let want = out.len().min(self.engine.dflash_block());
        if want == 0 {
            return Ok(0);
        }
        let positions: Vec<usize> = (0..self.seats.seats())
            .map(|other| self.seats.held(other))
            .collect();
        self.make_ring_room([seat])?;
        let drafted = self
            .engine
            .dflash_draft(slot, last_token, want, &positions)
            .map_err(engine_failed("engine-dflash-draft"))?;
        for (destination, token) in out.iter_mut().zip(&drafted) {
            *destination = *token;
        }
        Ok(drafted.len().min(out.len()) as u64)
    }

    // ---- groups 28 and 29: prefix handles and their snapshots -----------------------------------------

    /// **`publish_prefix`** (group 28). **A published prefix is written through into the host store** where a pool of
    /// lanes on one card spills its frozen blocks (`Self::add_store`): the next settled word copies its blocks
    /// ([`Self::start_write_throughs_due`]), beside the steps, and they stay on the card, so the room road's later ask of
    /// it commits the landed copies with no copy and no wait (`Self::spill_prefix`). A store of one window copies nothing.
    pub(crate) fn publish_prefix(&mut self, share: &PrefixShareRepr) -> NvidiaResult<u32> {
        let seat = index(share.slot)?;
        self.not_pending(seat)?;
        // a seat holding image rows publishes nothing: the same pad ids stand for different images (ADR-0065 section 5)
        if self.seat_has_images(seat) || self.engine.region_pooled() {
            return Ok(0);
        }
        let published = self.shares.publish(&mut self.seats, &self.engine, share)?;
        if published > 0
            && self.seats.lanes() > 1
            && self.seats.store_slots() > 0
            && self.engine.spills_on_its_device()
        {
            self.write_throughs_due.push(*share);
        }
        Ok(published)
    }

    /// **The write-throughs of the publications before this word** (`SeatPool::start_write_through`), at a settled
    /// word's start: a handle given back since copies nothing. A prompt's publication runs before its first token is
    /// answered, so the host's planning and enqueue of its copies fall in the word after it, never in the prompt's. **One
    /// chunk a word** (`tenta_pool_runtime::WRITE_THROUGH_BLOCKS_A_WORD`, the review of 2f32b6b5a, its Medium 2): none
    /// while a write-through is still on the copy queue, and a handle whose chunk was whole stays due for the next word,
    /// so a step's spill behind them waits for one chunk at most.
    pub(crate) fn start_write_throughs_due(&mut self) {
        let copying = self
            .seats
            .shared()
            .spill_jobs
            .iter()
            .any(|job| job.cause() == tenta_pool_runtime::SpillCause::WriteThrough);
        if copying || self.write_throughs_due.is_empty() {
            return;
        }
        let padding = usize::try_from(self.engine.prompt_cut_grid()).unwrap_or(usize::MAX);
        let mut due = std::mem::take(&mut self.write_throughs_due).into_iter();
        while let Some(share) = due.next() {
            let Some(list) = self.shares.spillable(&share) else {
                continue;
            };
            let started = Instant::now();
            let planned = {
                let (pool, mut device) = tenta_pool_runtime::SpillHost::spill_parts(self);
                pool.start_write_through(&mut device, &list, padding)
            };
            // (the copy is the room road's head start, never the publication's: a refused one is named and the
            // handle stands, the queue's loss reached again by the next move that rides it)
            match planned {
                Ok(0) => continue,
                Ok(planned) => {
                    eprintln!(
                        "tenta-backend-nvidia write_through handle={} planned={planned} of={} host_ms={:.1}",
                        share.handle,
                        list.len(),
                        started.elapsed().as_secs_f64() * 1e3
                    );
                    // the chunk is on the queue: this handle's rest and the later handles wait for the next word
                    if planned == tenta_pool_runtime::WRITE_THROUGH_BLOCKS_A_WORD {
                        self.write_throughs_due.push(share);
                    }
                }
                Err(refusal) => eprintln!(
                    "tenta-backend-nvidia write_through handle={} refused={refusal}",
                    share.handle
                ),
            }
            self.write_throughs_due.extend(due);
            return;
        }
    }

    /// **`attach_prefix`** (group 28).
    pub(crate) fn attach_prefix(&mut self, share: &PrefixShareRepr) -> NvidiaResult<u64> {
        self.drop_prompt_cut(share.slot);
        let seat = index(share.slot)?;
        self.not_pending(seat)?;
        // and attaches nothing: a prefix carries no image rows
        if self.seat_has_images(seat) || self.engine.region_pooled() {
            return Ok(0);
        }
        // a prefix's snapshot starts the seat's drafter context, which takes a ring: its room is made once the row naming the
        // prefix's blocks is written (so they are the floor), before the page is put
        let in_flight = self.pool_in_flight();
        self.shares
            .attach(&mut self.seats, &mut self.engine, share, |engine, seats| {
                make_ring_room_in(engine, seats, in_flight, [seat])
                    .map_err(|refusal| EngineError(refusal.to_string()))
            })
    }

    /// A seat of the workspace, as an index.
    fn seat_admitted(&self, slot: u32) -> NvidiaResult<usize> {
        let seat = index(slot)?;
        self.seats.admit(seat)?;
        Ok(seat)
    }

    /// **`drop_prefix`** (group 28).
    pub(crate) fn drop_prefix(&mut self, share: &PrefixShareRepr) -> NvidiaResult<u32> {
        self.advance_transfers();
        // a handle a group 44 export reads is held until that move is collected
        if self.transfers.exports_handle(share.handle) {
            return Err(NvidiaRefusal::pool_short(format!(
                "prefix handle {} is being exported; collect its move first",
                share.handle
            )));
        }
        self.transfer.forget(share.handle);
        let freed = self.shares.drop_handle(&mut self.seats, share)?;
        self.trim_released()?;
        Ok(freed)
    }

    /// **`get_prefix_holding`** (group 28).
    pub(crate) fn prefix_holding(
        &self,
        share: &PrefixShareRepr,
    ) -> NvidiaResult<PrefixHoldingRepr> {
        self.shares.holding(&self.seats, share)
    }

    /// **`set_snapshot_budget`** (group 29): a workspace word, the seat is admitted only.
    pub(crate) fn set_snapshot_budget(&mut self, slot: u32, bytes: u64) -> NvidiaResult<()> {
        self.seats.admit(index(slot)?)?;
        self.shares.set_budget(bytes)?;
        // every page-locked page of the budget the asynchronous publications copy into, allocated here and never in a
        // publication
        self.shares.prepare_pool(&self.engine);
        Ok(())
    }

    /// **`get_snapshot_store`** (group 29).
    pub(crate) fn snapshot_store(&self, slot: u32) -> NvidiaResult<SnapshotStoreRepr> {
        self.seats.admit(index(slot)?)?;
        Ok(self.shares.store(&self.engine))
    }

    /// The budget the host last set.
    pub(crate) const fn prefix_store_budget(&self) -> u64 {
        self.prefix_budget
    }

    // ---- group 38: the seat lifecycle ------------------------------------------------------------

    /// **`acquire_seat`**: the lowest id nobody holds, with its recurrent state page, or the pool that is empty and
    /// nothing taken. A drafter ring is not a pool a seat waits for: a seat without one runs undrafted.
    pub(crate) fn acquire_seat(&mut self) -> NvidiaResult<SeatAcquireRepr> {
        let answer = |seat: u32, exhausted: u32| SeatAcquireRepr {
            struct_size: std::mem::size_of::<SeatAcquireRepr>(),
            seat,
            exhausted,
        };
        let Some(seat) = (0..self.taken.len()).find(|seat| self.id_is_free(*seat)) else {
            crate::plugin::reason::note(&NvidiaRefusal::SeatIdsExhausted);
            return Ok(answer(
                SeatAcquireRepr::NO_SEAT,
                SeatAcquireRepr::EXHAUSTED_SEAT_IDS,
            ));
        };
        // a pool dry by count has no page whatever room is made: nothing moves for it, and its record is the contract's
        // wait on a slot (a seat's retire frees one), never a shortage of bytes
        if self.engine.state_pages_missing(&[seat]) > 0 && self.engine.state_pages_free() == 0 {
            crate::plugin::reason::note(&NvidiaRefusal::StatePagesDry);
            return Ok(answer(
                SeatAcquireRepr::NO_SEAT,
                SeatAcquireRepr::EXHAUSTED_STATE_PAGES,
            ));
        }
        // the work in flight that held a compaction back, where one was asked for
        let mut held_back = None;
        // Under the one budget the page is a grant of the account: the room its map lacks beside the budget's free bytes is
        // given back from the backed tail first, its blocks moved down where they stand in it (`record_room`)
        if self.budget.is_some()
            && self.seats.in_extents()
            && self.engine.state_pages_missing(&[seat]) > 0
        {
            let map = self.engine.next_state_page_map_bytes();
            if map > 0 {
                held_back = self.record_room(map)?;
            }
        }
        let acquired = self.engine.acquire_state(seat);
        match acquired {
            Ok(()) => {}
            // every page held by a seat (a tensor group's later rank may answer it where the first had one free): the wait
            // on a slot, no room made for it
            Err(error) if error.0 == crate::engine::NO_STATE_PAGE => {
                crate::plugin::reason::note(&NvidiaRefusal::StatePagesDry);
                return Ok(answer(
                    SeatAcquireRepr::NO_SEAT,
                    SeatAcquireRepr::EXHAUSTED_STATE_PAGES,
                ));
            }
            Err(error) if error.0.starts_with(crate::engine::NO_STATE_PAGE_ROOM) => {
                // the room the page lacks is the staged request's, which gives nothing, and nothing idle could give it: the
                // contract's wait on the staged request, never a shortage the give rule runs for
                if held_back.is_none() && self.staged_request_holds_the_room(&[seat]) {
                    self.name_state_short(self.engine.next_state_page_map_bytes());
                    crate::plugin::reason::note(&NvidiaRefusal::StagedRequestHolds);
                } else {
                    self.note_state_short(held_back);
                }
                return Ok(answer(
                    SeatAcquireRepr::NO_SEAT,
                    SeatAcquireRepr::EXHAUSTED_STATE_PAGES,
                ));
            }
            Err(error) => {
                return Err(engine_failed("engine-acquire-state")(error));
            }
        }
        self.taken[seat] = SeatTaken::Acquired;
        let seat = u32::try_from(seat).map_err(|_| NvidiaRefusal::TooLarge)?;
        Ok(answer(seat, SeatAcquireRepr::EXHAUSTED_NONE))
    }

    /// **Whether the room a state page of `asking` lacks is the staged request's** (decision 9; the acquire contract's
    /// `staged-request: the staged request holds the room`): the table promises the tier's slots to a live seat none of
    /// `asking` is ([`crate::plugin::seats::NvidiaSeatPool::tiered_seat`], the table's own promise, the authority the one-region
    /// rule's figures and `tier_card` only bound), and nothing an idle give could free stands: no other seat holds blocks,
    /// a state page or a drafter ring without a promise, and no block is held by prefix handles alone. Where an idle seat
    /// or a handle could give, the shortage is MEMORY's `records-short ... need=state`, which the give rule cures.
    fn staged_request_holds_the_room(&self, asking: &[usize]) -> bool {
        let Some(tiered) = self.seats.tiered_seat() else {
            return false;
        };
        !asking.contains(&tiered)
            && self.seats.cached_only() == 0
            && (0..self.taken.len())
                .filter(|other| *other != tiered && !asking.contains(other))
                .all(|other| {
                    self.seats.promised_blocks(other) > 0
                        || (self.seats.held_blocks(other) == 0
                            && self.engine.state_pages_missing(&[other]) > 0
                            && !self.engine.dflash_ring_held(other))
                })
    }

    /// **Writes what an exhausted acquire lacks as the device's group 39 record**, beside the word's `OK`
    /// (`records-short bytes=<N> need=state`, `N` the bytes of the page's map the account still lacks), so the host's room
    /// road reads the want from one source on every backend; a pool dry by count writes its own record.
    fn note_state_short(&mut self, held_back: Option<&'static str>) {
        let map = self.engine.next_state_page_map_bytes();
        self.name_state_short(map);
        if let Some(why) = held_back {
            // the room is there and its blocks sit high: what stands is the work in flight, not memory, so the host
            // asks again at the next boundary rather than giving anything back
            crate::plugin::reason::note(&NvidiaRefusal::StepInFlight(why));
        } else if map > 0 {
            crate::plugin::reason::note(&NvidiaRefusal::RecordsShort {
                bytes: self.bytes_still_short(map),
                need: "state",
            });
        } else {
            crate::plugin::reason::note(&self.one_page_short());
        }
    }

    /// **The record of a state page no room this word could make backs** (a map refused of a page free by count with no
    /// granule left to map): one page's bytes, the one sentence the host reads for a record it lacks. A pool dry by count is no shortage of bytes: it writes
    /// [`NvidiaRefusal::StatePagesDry`].
    fn one_page_short(&self) -> NvidiaRefusal {
        NvidiaRefusal::RecordsShort {
            bytes: self.engine.state_page_bytes().max(1),
            need: "state",
        }
    }

    /// **Names the parts of the block limit an exhausted acquire met** on stderr, once a distinct figure (the host asks
    /// again at every give): the limit and what fills it (the blocks held, promised and the highest held, the state pages
    /// mapped with the drafter's rings, the slack, the streaming rings), the page and its map, and the account's reach and free bytes.
    fn name_state_short(&mut self, map: u64) {
        let Some(budget) = &self.budget else {
            return;
        };
        let (reach, free) = budget
            .account
            .as_ref()
            .map_or((budget.p, 0), |account| (account.reach(), account.free()));
        let line = format!(
            "tenta-backend-nvidia one_budget state_page_short block_limit={} held={} promised_unheld={} extent={} \
             mapped_blocks={} state_mapped={} page={} map={map} slack={} streamed={} reach={reach} free={free}",
            self.seats.block_limit(),
            self.seats.held_anywhere(),
            self.seats.promised_unheld(),
            self.seats.held_extent(),
            self.engine.pool_mapped_blocks(),
            self.engine.one_budget_state_mapped(),
            self.engine.state_page_bytes(),
            self.engine.one_budget_fixed_slack(),
            self.engine.streamed_device_bytes(),
        );
        // the account's free bytes move with every other account of the card: a figure is distinct by the rest
        let figure = line
            .rsplit_once(" free=")
            .map_or(line.as_str(), |(figure, _)| figure);
        if self.state_short_named.as_deref() != Some(figure) {
            eprintln!("{line}");
            self.state_short_named = Some(figure.to_owned());
        }
    }

    /// **The bytes a record of `map` (the pages' maps) still lacks**: what the device's one budget leaves this account short
    /// of the map beside the backed extents past those the blocks in use and promised need, which the record's give hands
    /// back; at least one byte (what a record names as short is never zero).
    fn bytes_still_short(&self, map: u64) -> u64 {
        let Some(extents) = self
            .seats
            .shared()
            .extents
            .filter(|_| self.budget.is_some())
        else {
            return map.max(1);
        };
        let account = self.account();
        let in_use = self
            .seats
            .held_anywhere()
            .saturating_add(self.seats.promised_unheld());
        let givable = (extents.backed.saturating_sub(extents.extents_for(in_use)) as u64)
            .saturating_mul(self.seats.shared().extent_charge(account));
        map.saturating_sub(tenta_pool_runtime::budget_free(account).saturating_add(givable))
            .max(1)
    }

    /// **`retire_seat`**: gives an acquired seat back with its state page. `INVALID` for a seat nobody acquired,
    /// `BUSY` with no effect while it holds positions or blocks or waits for a verify's commit.
    pub(crate) fn retire_seat(&mut self, slot: u32) -> NvidiaResult<()> {
        self.drop_prompt_cut(slot);
        self.ending_export_chain(
            slot,
            |served| served.seats.admit(index(slot)?),
            |served| served.retire_held_seat(slot),
        )
    }

    /// [`Self::retire_seat`]'s give-back, once no group 44 chain holds the seat.
    fn retire_held_seat(&mut self, slot: u32) -> NvidiaResult<()> {
        let seat = index(slot)?;
        self.seats.admit(seat)?;
        if self.taken[seat] == SeatTaken::Free {
            return Err(malformed("a seat nobody acquired, or already retired"));
        }
        if self.pending.contains_key(&seat) {
            return Err(NvidiaRefusal::SeatInUse("a verify waits for its commit"));
        }
        if self.seats.held(seat) != 0 || self.seats.held_blocks(seat) != 0 {
            return Err(NvidiaRefusal::SeatInUse(
                "it still holds positions or blocks; the host releases them first",
            ));
        }
        // a ring held ahead by an open the host left unseated goes back with the id, its record with it: the host's room
        // road retires an id for its records' bytes (`seat_record_bytes`), so no spare is left behind (ruling 2's
        // hysteresis keeps a spare for the next take only on the roads that do not ask for the bytes)
        self.engine.dflash_release(seat);
        self.give_back_spares();
        let released = self.engine.release_slot(seat);
        released.map_err(engine_failed("engine-release-slot"))?;
        if self.warm_up_seat == Some(seat) {
            self.warm_up_seat = None;
        }
        self.taken[seat] = SeatTaken::Free;
        Ok(())
    }

    /// Whether seat id `seat` is nobody's and holds nothing.
    fn id_is_free(&self, seat: usize) -> bool {
        self.taken[seat] == SeatTaken::Free
            && self.seats.held(seat) == 0
            && self.seats.held_blocks(seat) == 0
    }

    /// **`get_seat_supply`** (advisory): the seats `acquire_seat` could take now, the id range's bound and the bytes
    /// one seat costs at acquire (its state page and its block-table row).
    pub(crate) fn seat_supply(&self) -> SeatSupplyRepr {
        let free_ids = (0..self.taken.len())
            .filter(|seat| self.id_is_free(*seat))
            .count();
        SeatSupplyRepr {
            struct_size: std::mem::size_of::<SeatSupplyRepr>(),
            free_seats: free_ids.min(self.engine.state_pages_free()) as u64,
            id_bound: (self.taken.len() as u64).max(1),
            seat_acquire_bytes: self.engine.state_page_bytes() + self.table_row_bytes,
            reserved: 0,
        }
    }

    /// **Refuses `BUSY` before anything moves when the seats of `runs` (`(seat, first, reach)`) would stream with no ring** (the 4090's 33K prompt
    /// after an 8-client burst: a prefill whose growth spilled into the host store met no streaming ring and answered
    /// PARTIAL): a batch that leaves a block in the store needs the rings, made here where `P` holds them; where it does
    /// not, [`NvidiaRefusal::RecordsShort`] names the bytes still short (`need=ring`), so the host's room road gives back
    /// idle seats' records and asks again.
    ///
    /// # Errors
    /// [`Self::rings_for_the_promises`]' own: a compaction its road ran that the card refused.
    fn admit_rings(&mut self, runs: &[(usize, usize, usize)]) -> NvidiaResult<()> {
        let reaches: Vec<(usize, usize)> =
            runs.iter().map(|&(seat, _, reach)| (seat, reach)).collect();
        let writes: Vec<(usize, usize)> =
            runs.iter().map(|&(seat, first, _)| (seat, first)).collect();
        // the rings carry the longest row of the batch and of the promises: a ring holds one split of a row's own length
        let longest = reaches
            .iter()
            .map(|&(_, positions)| positions)
            .max()
            .unwrap_or(0)
            .max(self.seats.longest_reach());
        // (a store the attention reads in place needs no ring)
        if self.budget.is_none()
            || self.engine.reads_its_store_in_place()
            || (self.engine.streamed_device_bytes() > 0 && self.engine.rings_carry(longest))
            || !self.seats.batch_streams(&reaches)?
        {
            return Ok(());
        }
        // the drafter's spare rings give their records back before the streaming rings are refused (ruling 2)
        let mut rings = self.rings_for_the_promises(longest, true, &writes)?;
        if rings.is_err() && self.give_back_spares() {
            rings = self.rings_for_the_promises(longest, true, &writes)?;
        }
        match rings {
            Ok(_)
                if self.engine.streamed_device_bytes() > 0 && self.engine.rings_carry(longest) =>
            {
                Ok(())
            }
            Ok(_) => Err(NvidiaRefusal::RecordsShort {
                bytes: self.engine.streaming_ring_bytes_for(
                    1,
                    crate::emitter::kernels::paged_flash::PAGED_FLASH_ROWS,
                    longest,
                ),
                need: "ring",
            }),
            Err(RingsShort::Bytes(bytes)) => Err(NvidiaRefusal::RecordsShort {
                bytes: bytes.max(1),
                need: "ring",
            }),
            // work on the card holds the blocks the rings' room needs moved: a wait, never a shortage
            Err(RingsShort::HeldBack(why)) => Err(NvidiaRefusal::StepInFlight(why)),
        }
    }

    /// Refuses `BUSY` before anything moves when the seats of `reaches` that hold no state page need more pages than
    /// the pool has free, or (under the one byte budget) more than the budget backs once the backed tail is given back for
    /// them ([`Self::record_room`]): each refusal is recorded as the explicit acquire's is, every page held as
    /// [`NvidiaRefusal::StatePagesDry`] (the wait on a slot) and the bytes short as `records-short bytes=<the pages' maps>
    /// need=state`, so a word that acquires a seat implicitly tells the host the same. **Where the staged request holds
    /// that room and nothing idle could give it** ([`Self::staged_request_holds_the_room`]) the refusal is the acquire's
    /// wait on it, [`NvidiaRefusal::StagedRequestHolds`] (`BUSY` before anything moved, recorded OTHER `staged-request:
    /// the staged request holds the room`), never a shortage the give rule runs for.
    fn admit_state_pages(&mut self, reaches: &[(usize, usize)]) -> NvidiaResult<()> {
        self.admit_state_records(reaches, &[])
    }

    /// **[`Self::admit_state_pages`] with the verify shadows the word's runs of more than one row take** (`shadows`, their
    /// seats): a shadow is a record of the same arenas, mapped inside the step as a page is, so the maps of the pages and
    /// the shadows together are held to the budget before anything moves. Without this a verify word whose shadow the
    /// card could not map met the shortage inside its pass and was answered `PARTIAL`, its request given up (eight own 8K
    /// clients of Qwen4-35B-A3B with the drafter on one 3090: three to six of eight answered 429).
    pub(crate) fn admit_state_records(
        &mut self,
        reaches: &[(usize, usize)],
        shadows: &[usize],
    ) -> NvidiaResult<()> {
        let seats: Vec<usize> = reaches.iter().map(|&(seat, _)| seat).collect();
        let missing = self.engine.state_pages_missing(&seats);
        if missing > self.engine.state_pages_free() {
            return Err(NvidiaRefusal::StatePagesDry);
        }
        let takes = missing + self.engine.verify_shadows_missing(shadows);
        let maps = self.engine.state_takes_map_bytes(takes);
        // a pool backed in extents: the pages are grants of the account, mapped inside the step; the room their maps lack
        // beside the budget's free bytes is given back from the backed tail now, before anything moves, never while a step
        // or a chained round is on the card (its cut drains the card) nor where work holds the blocks a compaction moves
        if self.budget.is_some() && self.seats.in_extents() && takes > 0 && maps > 0 {
            // the drafter's spare rings give their records back first (ruling 2), before the backed tail is asked
            if tenta_pool_runtime::budget_free(self.account()) < maps {
                self.give_back_spares();
            }
            if tenta_pool_runtime::budget_free(self.account()) < maps
                && !self.plain_step_on_card()
                && !self.chained.on_card()
                && let Some(why) = self.record_room(maps)?
            {
                return Err(NvidiaRefusal::StepInFlight(why));
            }
            if tenta_pool_runtime::budget_free(self.account()) < maps {
                self.name_state_short(maps);
                if self.staged_request_holds_the_room(&seats) {
                    return Err(NvidiaRefusal::StagedRequestHolds);
                }
                return Err(NvidiaRefusal::RecordsShort {
                    bytes: self.bytes_still_short(maps),
                    need: "state",
                });
            }
        }
        Ok(())
    }

    /// **`last_step_occupancy`**: the time of the seat's last step in nanoseconds, `u64::MAX`
    /// before its first and after a release.
    pub(crate) fn last_step_occupancy(&self, slot: u32) -> NvidiaResult<u64> {
        let seat = index(slot)?;
        self.seats.admit(seat)?;
        Ok(self.seats.occupancy(seat))
    }

    // ---- the shared steps ------------------------------------------------------------------------

    /// **Admits a run of `tokens` on `seat` from `first`**: a seat of the workspace, a start at zero
    /// or where the seat stands, positions inside the window and tokens inside the vocabulary.
    /// Answers the first position.
    fn admit_run(&self, seat: usize, first: u64, tokens: &[u32]) -> NvidiaResult<usize> {
        self.seats.admit(seat)?;
        self.not_pending(seat)?;
        if tokens.is_empty() {
            return Err(NvidiaRefusal::Empty);
        }
        let first = position(first)?;
        let held = self.seats.held(seat);
        if first != 0 && first != held {
            return Err(malformed(
                "a step that neither starts again at zero nor continues where its seat stands",
            ));
        }
        // a seat of ring lanes steps only where its rings hold the window, a piece at most the word they were cut for
        self.seats.admit_ring_step(seat, first, tokens.len())?;
        if first
            .checked_add(tokens.len())
            .is_none_or(|end| end > self.seats.window())
        {
            return Err(malformed("positions past the workspace's window"));
        }
        if tokens
            .iter()
            .any(|token| *token as usize >= self.vocabulary)
        {
            return Err(malformed("a token outside the vocabulary"));
        }
        Ok(first)
    }

    /// Maps `seat` through `reach` and hands its row to the engine; a run from zero zeroes the
    /// seat's state first.
    fn prepare(&mut self, seat: usize, reach: usize, from_zero: bool) -> NvidiaResult<()> {
        self.refuse_a_staged_seat([seat])?;
        // a seat of ring lanes that starts at zero starts its rings again (released whole where a ring dropped position
        // zero's window), and the marks its request took go stale
        if from_zero {
            self.seats.restart_rings(seat)?;
        }
        // the step writes from where the seat stands (or from zero): only blocks below it may spill
        let before = if from_zero {
            0
        } else {
            self.seats.held(seat) / self.seats.block()
        };
        // **a pool spilling over one card's device makes its room on the shared room road** (`P` backed first, then the
        // one spill order; nothing to do where the admission made it), maps the seat and writes its row: no spill here
        if self.seats.card_spills() {
            // the step's exact base: the write word keeps the positions before it inside its block
            let base = if from_zero { 0 } else { self.seats.held(seat) };
            self.card_room(seat, base, reach, &[])?;
            // a seat of ring lanes maps every lane and writes every lane's row and origin, its full lanes' blocks past the
            // card named by their store ids (read in place)
            if self.seats.lanes() > 1 {
                let rows = self.seats.map_and_rows(seat, reach)?;
                self.seats.stamp(seat);
                self.send_rows(&rows)?;
                return self.prepared(seat, from_zero);
            }
            let row = self.seats.map_and_row(seat, reach)?;
            self.seats.stamp(seat);
            self.engine
                .set_table_row(seat, &row)
                .map_err(engine_failed("engine-set-table-row"))?;
            return self.prepared(seat, from_zero);
        }
        // a pool backed in extents backs what the mapping lacks (a room road between the batch's admission and its
        // mapping may have given unpromised room back)
        if self.seats.in_extents() {
            let lacking = self.seats.step_blocks_short(seat, reach)?;
            self.back_for_step(lacking)?;
        }
        if self.seats.lanes() > 1 {
            // **a pool of ring lanes has no store and spills nothing**: every lane mapped, every lane's row and origin
            // written (a ring's drop at a commit and a rewind move rows the mapping does not)
            let rows = self.seats.map_and_rows(seat, reach)?;
            self.seats.stamp(seat);
            self.send_rows(&rows)?;
            return self.prepared(seat, from_zero);
        }
        let crate::plugin::seats::MapSpilled {
            row,
            moves: spilled,
            rows,
        } = self.seats.map_spilling(seat, reach, before)?;
        if !spilled.is_empty() {
            let moves: Vec<(u32, u32)> = spilled.iter().map(|m| (m.card, m.store)).collect();
            self.engine
                .spill_blocks(&moves)
                .map_err(engine_failed("engine-spill-blocks"))?;
        }
        // the other seats whose blocks the spill moved (least recently mapped first, ABI 53's pins last) read them from the
        // store from their next step
        for (other, other_row) in &rows {
            self.engine
                .set_table_row(*other, other_row)
                .map_err(engine_failed("engine-set-table-row"))?;
        }
        self.engine
            .set_table_row(seat, &row)
            .map_err(engine_failed("engine-set-table-row"))?;
        self.prepared(seat, from_zero)
    }

    /// **A word that moves seat `slot` gives up the prompt pass a cut left on it** (ABI 80): the pass's next call runs from
    /// its first layer. Nothing for a slot past the seats.
    pub(crate) fn drop_prompt_cut(&mut self, slot: u32) {
        if let Ok(seat) = index(slot) {
            self.engine.drop_prompt_cut(seat);
        }
    }

    /// **Writes lane rows to the engine** ([`write_lane_rows`]).
    fn send_rows(&mut self, rows: &[crate::plugin::seats::LaneRow]) -> NvidiaResult<()> {
        write_lane_rows(&mut self.engine, rows, self.seats.lanes() > 1)
            .map_err(|(call, error)| engine_failed(call)(error))
    }

    /// **Writes every lane's row of `seat` as the table holds it now** (a cut of a seat of ring lanes moves rows no step's
    /// mapping moves back); nothing on a pool of one lane, whose cut seat's row its next step writes.
    pub(crate) fn send_lane_rows(&mut self, seat: usize) -> NvidiaResult<()> {
        let rows = self.seats.lane_rows(seat)?;
        self.send_rows(&rows)
    }

    /// **Drops the rings of passes whose effects stand to their `marks`** and writes every row a drop moved, with its new
    /// origin, before any later pass reads the lane (ADR-0069 amendment of 2026-12-05, decision 3). A drop or a row's
    /// write that fails leaves the passes' answers standing and is kept as the pool's ring fault, which refuses every
    /// later step of a ring pool by name; its detail is written to stderr once here. Nothing on a pool of one lane, whose
    /// marks are none.
    pub(crate) fn commit_ring_marks(&mut self, marks: Vec<tenta_pool_runtime::LaneMark>) {
        if marks.is_empty() {
            return;
        }
        let sent = self.seats.commit_marks(marks).and_then(|rows| {
            self.send_rows(&rows)
                .map_err(|refusal| std::io::Error::other(refusal.to_string()))
        });
        if let Err(error) = sent {
            eprintln!("tenta-backend-nvidia gemma4_ring_fault {error}");
            self.seats.ring_fault_with(&error);
        }
    }

    /// The rest of [`Self::prepare`] once the seat's row is written: an id nobody acquired is taken implicitly, and a run
    /// from zero zeroes the seat's state.
    fn prepared(&mut self, seat: usize, from_zero: bool) -> NvidiaResult<()> {
        if self.taken[seat] == SeatTaken::Free {
            self.taken[seat] = SeatTaken::Implicit;
        }
        if from_zero {
            self.engine
                .reset_slot(seat)
                .map_err(engine_failed("engine-reset-slot"))?;
            self.reset_images(seat);
        }
        Ok(())
    }

    /// The logits of `row` of the last step, one vocabulary wide.
    fn read_row(&self, row: usize) -> NvidiaResult<Vec<f32>> {
        let logits = self
            .engine
            .logits(row)
            .map_err(engine_failed("engine-logits"))?;
        if logits.len() != self.vocabulary {
            return Err(NvidiaRefusal::Driver {
                call: "engine-logits",
                code: -1,
            });
        }
        Ok(logits)
    }

    /// Runs an admitted step; on failure every seat it named holds nothing, so its next step starts
    /// again at zero.
    fn run<T>(
        &mut self,
        seats: &[usize],
        body: impl FnOnce(&mut Self) -> NvidiaResult<T>,
    ) -> NvidiaResult<T> {
        let answered = body(self);
        // a seat's first page the card could not map, its room held by the staged request: the acquire's wait by its name
        let staged = answered.as_ref().is_err_and(|refusal| {
            matches!(
                refusal,
                NvidiaRefusal::OutOfDeviceMemory
                    | NvidiaRefusal::RecordsShort { need: "state", .. }
            )
        }) && self.engine.state_pages_missing(seats) > 0
            && self.staged_request_holds_the_room(seats);
        if answered.is_err() {
            for &seat in seats {
                self.seats.set_held(seat, 0);
                self.reset_images(seat);
            }
        } else {
            // the step's passes ran: a rise of its seats is owed no more step (a body refused after a pass ran is
            // missed, which only keeps such a seat out of the sink ahead until its next pass or its release)
            tenta_pool_runtime::PoolHost::pool_mut(self).note_stepped(seats);
        }
        // an ordinary BUSY promises no effect: one met here, after admission, follows the seats' positions forgotten above
        let block = self.seats.block_bytes().max(1);
        answered.map_err(|refusal| {
            if staged {
                NvidiaRefusal::BusyAfterEffect(AfterEffect::StagedRequest)
            } else {
                after_effect(refusal, block)
            }
        })
    }
}

/// **A refusal met inside a step's body, after its admission passed, as the word answers it**
/// ([`ServedModel::run`]): the seats it named were already moved, so a retryable one is never the ordinary `BUSY` but
/// [`NvidiaRefusal::BusyAfterEffect`] (`PARTIAL`), recorded as the same refusal is on its own road ([`AfterEffect`]):
/// - a pool short of room, `pool_room_short: pool bytes_short=<N>` (`MEMORY`): the bytes a `PoolBlocksShort` or the
///   shared manager's `PoolShort` sentence names, or, for a card that answered no room and named no count
///   (`OutOfDeviceMemory`), a floor of one block (`block`);
/// - a record short, `records-short bytes=<N> need=<state|ring>` (`MEMORY`, `N` at least 1);
/// - every state page held, the acquire contract's wait on a slot, `state-pages: every slot of the pool is held by an
///   acquired seat` (`OTHER`, nothing given);
/// - (read by `run` itself, before this) a seat's first page the card could not map while the staged request holds the
///   room and nothing idle could give it, `staged-request: the staged request holds the room` (`OTHER`, nothing given);
/// - any other `BUSY`, `busy-after-effect=busy` (`OTHER`).
///
/// Every other refusal keeps its own status.
pub(crate) fn after_effect(refusal: NvidiaRefusal, block: u64) -> NvidiaRefusal {
    let room = |bytes: u64| {
        NvidiaRefusal::BusyAfterEffect(AfterEffect::Room {
            what: "pool",
            bytes_short: bytes.max(1),
        })
    };
    match refusal {
        NvidiaRefusal::PoolBlocksShort { bytes_short } => room(bytes_short),
        NvidiaRefusal::OutOfDeviceMemory => room(block),
        NvidiaRefusal::PoolShort {
            bytes_short: Some(bytes_short),
            ..
        } => room(bytes_short),
        NvidiaRefusal::RecordsShort { bytes, need } => {
            NvidiaRefusal::BusyAfterEffect(AfterEffect::Records {
                bytes: bytes.max(1),
                need,
            })
        }
        NvidiaRefusal::StatePagesDry => NvidiaRefusal::BusyAfterEffect(AfterEffect::StatePages),
        refusal if refusal.status() == tenta_device::plugin::status::Status::BUSY => {
            NvidiaRefusal::BusyAfterEffect(AfterEffect::Busy)
        }
        refusal => refusal,
    }
}

#[cfg(test)]
mod tests {
    //! The step logic over a host engine that keeps each seat's history as its "recurrent state",
    //! refuses a row whose block-table entry was never written, and answers logits that name the
    //! row's seat, position, token and the seat's history length.

    use super::*;
    use crate::engine::{CUDA_POOL_BLOCK_POSITIONS, VERIFY_PASS_ROWS};
    use crate::plugin::seats::tests::small_shape;
    use std::cell::RefCell;
    use tenta_device::plugin::status::Status;

    const VOCABULARY: usize = 8;

    /// A verify run the fake drafter was told of: `(seat, first, tokens, greedy picks)`.
    type ToldRun = (usize, usize, Vec<u32>, Option<Vec<u32>>);

    #[derive(Default)]
    struct FakeEngine {
        /// The card's record of the models with a step in flight, shared by the fake engines of one "card".
        card_steps: Option<std::sync::Arc<crate::driver::CardSteps>>,
        tables: Vec<Vec<u32>>,
        /// Each seat's tokens since its last reset: the "state" a step folds into.
        history: RefCell<Vec<Vec<u32>>>,
        resets: RefCell<Vec<usize>>,
        last: Vec<Vec<f32>>,
        calls: Vec<(usize, usize)>,
        fail_next: bool,
        /// The next step (a plain, mixed or verify pass) is refused from inside the card's step for want of room, as
        /// the engine answers a page it cannot map (`NO_STATE_PAGE_ROOM`).
        short_next: bool,
        /// The next step is refused from inside the card's step with every state page held (`NO_STATE_PAGE`), as the
        /// engine answers a seat's first page in a dry pool.
        dry_next: bool,
        /// The multi-token runs verified and not yet committed, by seat.
        runs: std::collections::BTreeMap<u32, Vec<u32>>,
        drafter: bool,
        /// The fake drafter drafts every asking seat in one pass (Gemma 4's), so no seat limit refuses it.
        drafts_many: bool,
        /// The verify runs the drafter was told of: `(seat, first, tokens, greedy picks)`.
        expected: Vec<ToldRun>,
        /// The greedy decode rows the drafter was told of: `(seat, position, pick)`.
        expected_after: Vec<(usize, usize, u32)>,
        /// Seats the fake drafter lost the context of.
        forgotten: Vec<usize>,
        /// Seats promised undrafted (`state_draft`).
        undrafted: RefCell<std::collections::BTreeSet<usize>>,
        /// A speech model: the seats that hold a cross region, which a step needs (ABI 31 group 32).
        speech: bool,
        cross: Vec<bool>,
        /// A vision tower: a region of image rows several windows append to (ABI 37), refused to a mel window.
        images: bool,
        /// A tower whose region rows are drawn from the seat pool (the vision engine).
        pooled: bool,
        /// **Gemma 4's ring lanes the pool is laid out by** (`None`: one lane): a row reads every lane's table region at
        /// entry `block - origin`, from the tile of its window's first position (a full lane from zero), and a block its
        /// ring dropped or never mapped is the pass's error.
        ring_lanes: Option<tenta_pool_runtime::KvLanes>,
        /// Each region's origin, as [`StepEngine::write_lane_origin`] wrote it.
        origins: Vec<u32>,
        /// The next table-row write is refused (a map the card could not make).
        fail_table_row: bool,
        /// Table-row writes left before one is refused (`None`: none is).
        rows_before_failing: Option<usize>,
        /// A state page's map is refused (`NO_STATE_PAGE_ROOM`, a page free by count: the card or the ledger short).
        state_map_refused: bool,
        /// The next image window is refused by the engine.
        fail_image: bool,
        image_rows: Vec<usize>,
        /// An engine that folds runs of any length in one pass (the hybrid engine without a drafter).
        mixed: bool,
        /// The engine runs no staged pass, by this sentence (Gemma 4's program).
        staged_refused: Option<&'static str>,
        /// A snapshot record the card refuses (`Some(true)`), one the engine keeps none of (`Some(false)`); `None` the default.
        record_refused: std::cell::Cell<Option<bool>>,
        /// What the card reports free.
        device_free: std::cell::Cell<u64>,
        /// The verify lanes `enable_verify` was asked for.
        lanes: Option<usize>,
        /// A pool of recurrent state pages of this many (`None`: a page for every seat), and the seats holding one.
        pages: Option<usize>,
        holders: RefCell<std::collections::BTreeSet<usize>>,
        /// Draws sampled picks the way a card engine does (`SampledPickRepr::of_row` of the last rows), else answers none.
        draws: bool,
        /// The sampled rows asked of the engine, counted.
        drawn: RefCell<usize>,
        /// An engine that folds no recurrence (the dense engine): an empty snapshot page.
        rewinds: bool,
        /// The positions of a table block (zero: the card's sixteen), a sequence-sliced pair's `16 · s`.
        table_block: usize,
        /// The key/value bytes imported into each pool block; a block never imported reads its own id.
        kv: RefCell<BTreeMap<u32, Vec<u8>>>,
        /// The page each seat was restored from and the positions it stood at then, read back until it steps.
        restored: RefCell<BTreeMap<usize, (usize, Vec<u8>)>>,
        /// Bytes of a drafter's context section (zero: none), and the sections imported.
        context: usize,
        contexts: Vec<(usize, Vec<u8>)>,
        /// The blocks the card has mapped of a one-budget pool (`None`: none).
        card_maps: Option<usize>,
        /// The card's ledger the pool's account joins (`None`: no account, as a card with no one-budget maps).
        ledger: Option<tenta_cache::device_ledger::DeviceLedger>,
        /// The streaming rings are refused when made.
        rings_refused: bool,
        /// The bytes a streaming ring is made with (zero: an engine that makes none on demand), or (`ring_slot_bytes`, where
        /// not zero) the bytes of one store block's slot, and the bytes made now.
        ring_bytes: u64,
        ring_slot_bytes: u64,
        rings_made: u64,
        /// The bytes of each seat's records of `P` (its page, shadow and ring), counted in the state the budget holds.
        seat_records: Vec<u64>,
        /// The seats between requests the drafter was last told of.
        drafter_idle: Vec<usize>,
        /// A drafter's ring records of `P`: their bytes each, and the seats holding one.
        drafter_ring_bytes: u64,
        drafter_ring_holders: Vec<usize>,
        /// **Ruling 2's hysteresis on the scripted drafter**: a released ring stays mapped (charged to the account) as a
        /// spare, which the next take reuses with no grant, until room is asked of the records (`trim_state_pages`,
        /// `dflash_give_back_spare_rings`) or a shared card's trim keeps one; the spares standing now.
        drafter_keeps_spares: bool,
        drafter_spare_rings: usize,
        spares_given: std::cell::Cell<usize>,
        /// Every seat's drafter context mark (`dflash_context_mark`; `None`: none known).
        context_mark: std::cell::Cell<Option<[usize; 3]>>,
        /// The drafter's rings by count a reserve may take ahead (zero: the take refused).
        drafter_pool_rings: usize,
        /// The bytes each mapped state page charges under one budget (zero: pages charge nothing), each holder's page (the
        /// lowest free one, as the engine's page pool gives) and the pages mapped: a page is mapped when a seat takes it
        /// past the ones mapped and stays mapped until `trim_state_pages` unmaps those past the highest one held.
        page_record_bytes: u64,
        page_of: RefCell<BTreeMap<usize, usize>>,
        mapped_pages: std::cell::Cell<usize>,
        /// The pool's arenas on a scripted card, which the shared pool manager backs (`None`: no pool device).
        pool_arenas: Option<pool_views::scripted::ScriptedArenas>,
        /// **The drafter's rings are records of `P` the host makes room for** (the one byte budget's ring road): a seat
        /// without a ring wants `drafter_ring_bytes` of room beside `ring_room_slack`, and a pass takes its seats' rings
        /// where the pool has one by count.
        ring_room: bool,
        ring_room_slack: u64,
        /// The pool's mapped frontier as each pass found it when it started.
        frontier_at_pass: Vec<usize>,
        /// **A pass scratch past a floor** (`None`: whole step buffers): its tails' bytes a row past the floor, the room
        /// `P` or the card leaves them, and the rows mapped; a pass wider than the rows mapped is the engine's error.
        scratch: Option<FakeScratch>,
        /// **The words its pass scratch states whatever the pool offers, and its chunk runs joined into wide passes**
        /// (the Stream engine's road; empty: neither), and the pieces of each wide pass it ran.
        wide_words: Vec<usize>,
        wide_passes: Vec<Vec<usize>>,
        /// Its attention reads the store's blocks where they lie, so it makes no streaming ring (the Stream engine's).
        reads_in_place: bool,
        /// **The staging windows' bytes** (zero: none), whether they are mapped, and how many times they were mapped.
        staging_bytes: u64,
        staging_mapped: bool,
        staging_maps: usize,
        /// The account the pool joined (`join_device_ledger`): the scripted arenas' maps and the drafter's ring records
        /// are its grants, so a ring is taken only where the account has its room.
        account: Option<std::sync::Arc<tenta_cache::device_ledger::Account>>,
        /// What the fake opens its store as the disk tier with (one depth), `None` for a store that is not the tier.
        one_depth: Option<crate::engine::tier_store::OneDepth>,
        /// The store range the fake opened as the tier, `(first, slots)`.
        tier_opened: Option<(u32, usize)>,
        /// The times `one_depth` was asked, and whether it refuses (a split rule the card refused).
        one_depth_asked: std::cell::Cell<usize>,
        one_depth_refused: bool,
        /// One seat's drafter ring and verify lane as records of `P` (the one-region card's terms; zero unless set).
        one_ring_record: u64,
        /// The rings made no longer carry the longest row (as a ring of fewer row groups than a longer row needs), until
        /// the next make.
        rings_outgrown: bool,
        one_verify_record: u64,
        /// The fake card's staging banks and its stream through them (groups 30 and 43).
        image_banks: FakeBanks,
        /// The grid its prompt may be cut on (`StepEngine::prompt_cut_grid`; zero: none).
        cut_grid: u64,
        /// Picks greedily on its card the way a card engine does (`GreedyPickRepr::of_row` of the last rows), else
        /// answers none; the row counts it was asked to pick.
        card_picks: bool,
        picks_asked: Vec<usize>,
        /// The logits rows read back, counted.
        rows_read: std::cell::Cell<usize>,
    }

    /// The bytes of one of the fake's staging banks: a few blocks', so a short image crosses several slots.
    const FAKE_BANK_BYTES: usize = 8;

    /// **The fake card's two staging banks and the stream through them**: a bank's copy runs at once against the fake's
    /// blocks (four bytes a block, `FakeEngine::export_blocks`'s image), under the shared `BankStream`.
    #[derive(Default)]
    struct FakeBanks {
        banks: [Vec<u8>; 2],
        stream: Option<tenta_pool_runtime::transfer::BankStream>,
        /// Every begin refused (the pages or the queue the system refused).
        refuse_begin: bool,
        /// Every landing straight into a region: its span and the bytes the card copied there.
        landed: Vec<(tenta_pool_runtime::transfer::HostSpan, Vec<u8>)>,
        /// A landing that fails, and whether the queue then went without a certain retirement.
        land_fails: Option<bool>,
        /// The queue went without a certain retirement.
        uncertain: bool,
        /// The parked-seat store's bytes (the region `PARK_REGION`), as the last `hold_park_store` reserved them.
        park: Vec<u8>,
        /// The most bytes of a parked-seat store the system pins: a larger reservation is refused, none held.
        pins_most: Option<usize>,
    }

    /// The fake's blocks and banks as the shared stream asks them, the landings straight into a region, and the
    /// parked-seat store.
    struct FakeCopies<'a> {
        kv: &'a RefCell<BTreeMap<u32, Vec<u8>>>,
        banks: &'a mut [Vec<u8>; 2],
        landed: &'a mut Vec<(tenta_pool_runtime::transfer::HostSpan, Vec<u8>)>,
        park: &'a mut Vec<u8>,
    }

    impl tenta_pool_runtime::transfer::StreamBanks for FakeCopies<'_> {
        fn bank_bytes(&self) -> usize {
            FAKE_BANK_BYTES
        }

        fn settle(&mut self) -> std::io::Result<()> {
            Ok(())
        }

        fn enqueue(
            &mut self,
            bank: usize,
            direction: tenta_pool_runtime::transfer::CopyDirection,
            pieces: &[tenta_pool_runtime::transfer::ImagePiece],
            _bytes: usize,
        ) -> std::io::Result<()> {
            let mut kv = self.kv.borrow_mut();
            for piece in pieces {
                let tenta_pool_runtime::Loc::Block { block, offset, .. } = piece.place else {
                    return Err(std::io::Error::other("a piece of no block"));
                };
                let held = kv
                    .entry(block)
                    .or_insert_with(|| block.to_le_bytes().to_vec());
                let at = offset as usize;
                let (card, staged) = (
                    &mut held[at..at + piece.bytes],
                    &mut self.banks[bank][piece.image..piece.image + piece.bytes],
                );
                match direction {
                    tenta_pool_runtime::transfer::CopyDirection::Out => {
                        staged.copy_from_slice(card)
                    }
                    tenta_pool_runtime::transfer::CopyDirection::In => card.copy_from_slice(staged),
                }
            }
            Ok(())
        }

        fn wait(&mut self, _bank: usize) -> std::io::Result<()> {
            Ok(())
        }

        fn read(&mut self, bank: usize, at: usize, into: &mut [u8]) -> std::io::Result<()> {
            into.copy_from_slice(&self.banks[bank][at..at + into.len()]);
            Ok(())
        }

        fn write(&mut self, bank: usize, at: usize, from: &[u8]) -> std::io::Result<()> {
            self.banks[bank][at..at + from.len()].copy_from_slice(from);
            Ok(())
        }

        /// A landing in the parked-seat store moves its bytes there or back; any other region's export is recorded.
        fn land(
            &mut self,
            direction: tenta_pool_runtime::transfer::CopyDirection,
            pieces: &[tenta_pool_runtime::transfer::ImagePiece],
            span: tenta_pool_runtime::transfer::HostSpan,
        ) -> std::io::Result<()> {
            use tenta_pool_runtime::transfer::CopyDirection;
            let parked = span.region == crate::engine::copy_queue::PARK_REGION;
            if parked && span.offset as usize + span.bytes > self.park.len() {
                return Err(std::io::Error::other("a range past the parked-seat store"));
            }
            if !parked && direction == CopyDirection::In {
                return Err(std::io::Error::other(
                    "an import from a region the fake does not map",
                ));
            }
            let mut region = vec![0; span.bytes];
            if parked {
                region.copy_from_slice(
                    &self.park[span.offset as usize..span.offset as usize + span.bytes],
                );
            }
            let mut kv = self.kv.borrow_mut();
            for piece in pieces {
                let tenta_pool_runtime::Loc::Block { block, offset, .. } = piece.place else {
                    return Err(std::io::Error::other("a piece of no block"));
                };
                let held = kv
                    .entry(block)
                    .or_insert_with(|| block.to_le_bytes().to_vec());
                let (at, image) = (
                    offset as usize..offset as usize + piece.bytes,
                    piece.image..piece.image + piece.bytes,
                );
                match direction {
                    CopyDirection::Out => region[image].copy_from_slice(&held[at]),
                    CopyDirection::In => held[at].copy_from_slice(&region[image]),
                }
            }
            if !parked {
                self.landed.push((span, region));
            } else if direction == CopyDirection::Out {
                self.park[span.offset as usize..span.offset as usize + span.bytes]
                    .copy_from_slice(&region);
            }
            Ok(())
        }
    }

    /// The fake card's stream lent for one word.
    struct FakeLender<'a> {
        kv: &'a RefCell<BTreeMap<u32, Vec<u8>>>,
        image_banks: &'a mut FakeBanks,
    }

    impl FakeLender<'_> {
        fn streamed(
            &mut self,
            step: impl FnOnce(
                &mut tenta_pool_runtime::transfer::BankStream,
                &mut FakeCopies<'_>,
            ) -> std::io::Result<()>,
        ) -> std::io::Result<()> {
            let Some(mut stream) = self.image_banks.stream.take() else {
                return Err(std::io::Error::other("no transfer is in progress"));
            };
            let answer = step(
                &mut stream,
                &mut FakeCopies {
                    kv: self.kv,
                    banks: &mut self.image_banks.banks,
                    landed: &mut self.image_banks.landed,
                    park: &mut self.image_banks.park,
                },
            );
            if answer.is_ok() {
                self.image_banks.stream = Some(stream);
            }
            answer
        }
    }

    impl crate::engine::transfer::LentBankStream for FakeLender<'_> {
        fn begin(
            &mut self,
            (of, direction): (
                tenta_pool_runtime::transfer::StreamOf,
                tenta_pool_runtime::transfer::CopyDirection,
            ),
            pieces: Vec<tenta_pool_runtime::transfer::ImagePiece>,
            bytes: usize,
        ) -> std::io::Result<()> {
            self.image_banks.stream = None;
            if self.image_banks.refuse_begin {
                return Err(std::io::Error::other("the banks were refused"));
            }
            for bank in &mut self.image_banks.banks {
                bank.resize(FAKE_BANK_BYTES, 0);
            }
            let stream = tenta_pool_runtime::transfer::BankStream::begin(
                &mut FakeCopies {
                    kv: self.kv,
                    banks: &mut self.image_banks.banks,
                    landed: &mut self.image_banks.landed,
                    park: &mut self.image_banks.park,
                },
                (direction, of),
                pieces,
                bytes,
            )?;
            self.image_banks.stream = Some(stream);
            Ok(())
        }

        fn carries(
            &self,
            of: tenta_pool_runtime::transfer::StreamOf,
            direction: tenta_pool_runtime::transfer::CopyDirection,
            pieces: &[tenta_pool_runtime::transfer::ImagePiece],
        ) -> bool {
            self.image_banks
                .stream
                .as_ref()
                .is_some_and(|stream| stream.of() == of && stream.carries(direction, pieces))
        }

        fn read(&mut self, at: usize, into: &mut [u8]) -> std::io::Result<()> {
            self.streamed(|stream, banks| stream.read(banks, at, into))
        }

        fn write(&mut self, at: usize, from: &[u8]) -> std::io::Result<()> {
            self.streamed(|stream, banks| stream.write(banks, at, from))
        }

        fn finish(&mut self) -> std::io::Result<()> {
            let stream = self
                .image_banks
                .stream
                .take()
                .ok_or_else(|| std::io::Error::other("no transfer is in progress"))?;
            stream.finish(&mut FakeCopies {
                kv: self.kv,
                banks: &mut self.image_banks.banks,
                landed: &mut self.image_banks.landed,
                park: &mut self.image_banks.park,
            })
        }

        fn end(&mut self, of: tenta_pool_runtime::transfer::StreamOf) {
            if self
                .image_banks
                .stream
                .as_ref()
                .is_some_and(|stream| stream.of() == of)
            {
                self.image_banks.stream = None;
            }
        }

        fn lands(&self) -> bool {
            !self.image_banks.refuse_begin && !self.image_banks.uncertain
        }

        fn land(
            &mut self,
            (of, direction): (
                tenta_pool_runtime::transfer::StreamOf,
                tenta_pool_runtime::transfer::CopyDirection,
            ),
            pieces: &[tenta_pool_runtime::transfer::ImagePiece],
            (bytes, at): (usize, usize),
            span: tenta_pool_runtime::transfer::HostSpan,
        ) -> std::io::Result<()> {
            if self.carries(of, direction, pieces) {
                self.end(of);
            }
            if let Some(uncertain) = self.image_banks.land_fails {
                self.image_banks.uncertain = uncertain;
                return Err(std::io::Error::other("the landing's copy failed"));
            }
            let copies = &mut FakeCopies {
                kv: self.kv,
                banks: &mut self.image_banks.banks,
                landed: &mut self.image_banks.landed,
                park: &mut self.image_banks.park,
            };
            match direction {
                tenta_pool_runtime::transfer::CopyDirection::Out => {
                    tenta_pool_runtime::transfer::land_export(copies, pieces, bytes, at, span)
                }
                tenta_pool_runtime::transfer::CopyDirection::In => {
                    tenta_pool_runtime::transfer::land_import(copies, pieces, bytes, at, span)
                }
            }
        }

        fn hold_park_store(&mut self, bytes: usize) -> std::io::Result<()> {
            if self.image_banks.uncertain {
                return Err(std::io::Error::other("the queue went uncertain"));
            }
            self.image_banks.park = Vec::new();
            if self.image_banks.pins_most.is_some_and(|most| bytes > most) {
                return Err(std::io::Error::other(
                    "cuMemHostRegister: the pages were refused",
                ));
            }
            self.image_banks.park = vec![0; bytes];
            Ok(())
        }

        fn uncertain(&self) -> bool {
            self.image_banks.uncertain
        }
    }

    impl FakeEngine {
        /// The spare rings standing now: the ones the releases left less the ones a take reused or a give-back unmapped
        /// (the give-back road takes `&self`, as the engine's, so its count is a cell).
        fn drafter_spare_rings_now(&self) -> usize {
            self.drafter_spare_rings
                .saturating_sub(self.spares_given.get())
        }

        /// **Gives the spare rings past `kept` back**, each a credit of the account where the rings are its grants;
        /// answers the bytes.
        fn give_back_spares(&self, kept: usize) -> u64 {
            let past = self.drafter_spare_rings_now().saturating_sub(kept);
            if past == 0 {
                return 0;
            }
            self.spares_given.set(self.spares_given.get() + past);
            let bytes = past as u64 * self.drafter_ring_bytes;
            if self.ring_room
                && let Some(account) = self.account.as_deref()
            {
                account.unmapped(bytes);
            }
            bytes
        }

        fn drafter_forgets(&mut self, slot: usize) {
            self.forgotten.push(slot);
        }

        fn drafter_knows_all(&mut self) {
            self.forgotten.clear();
        }

        /// **Makes the streaming rings `rings` bytes** (zero: none): over scripted arenas they are a grant of the pool's
        /// account, as the engine charges the rings it makes, the ones made before given back first; a grant the account
        /// cannot make leaves no ring.
        fn charge_rings(&mut self, rings: u64) -> Result<(), EngineError> {
            self.rings_outgrown = false;
            if self.pool_arenas.is_some()
                && let Some(account) = self.account.as_deref()
            {
                if self.rings_made > 0 {
                    account.unmapped(self.rings_made);
                }
                self.rings_made = 0;
                if rings > 0 {
                    let grant = account.request(rings).map_err(|short| {
                        EngineError(format!(
                            "the one budget has no room for the rings: {short:?}"
                        ))
                    })?;
                    account.mapped(grant);
                }
            }
            self.rings_made = rings;
            Ok(())
        }

        /// **The reads of a row of seat `seat` at `position` over `lanes`**: every block of each lane's window through the
        /// position's own, at entry `block - origin` of the lane's region.
        fn read_lanes(
            &self,
            lanes: &tenta_pool_runtime::KvLanes,
            seat: usize,
            position: usize,
        ) -> Result<(), EngineError> {
            let block = self.table_block_positions();
            let count = lanes.lanes().len();
            for (lane, of_lane) in lanes.lanes().iter().enumerate() {
                let region = seat * count + lane;
                let origin = self.origins.get(region).copied().unwrap_or(0) as usize;
                let from = of_lane
                    .window
                    .map_or(0, |window| position.saturating_sub(window - 1))
                    / block;
                for read in from..=position / block {
                    let entry = read
                        .checked_sub(origin)
                        .ok_or("a row reads a block its ring dropped")?;
                    if self.tables[region]
                        .get(entry)
                        .is_none_or(|entry| *entry == u32::MAX)
                    {
                        return Err("a row whose block was never mapped".into());
                    }
                }
            }
            Ok(())
        }

        /// A fake of `seats` seats over `lanes` (Gemma 4's ring lanes): a table and an origin a lane of each seat.
        fn in_lanes(seats: usize, lanes: tenta_pool_runtime::KvLanes) -> Self {
            let regions = seats * lanes.lanes().len();
            Self {
                tables: vec![Vec::new(); regions],
                origins: vec![0; regions],
                ring_lanes: Some(lanes),
                rewinds: true,
                ..Self::new(seats)
            }
        }

        fn new(seats: usize) -> Self {
            Self {
                tables: vec![Vec::new(); seats],
                history: RefCell::new(vec![Vec::new(); seats]),
                cross: vec![false; seats],
                image_rows: vec![0; seats],
                ..Self::default()
            }
        }
    }

    impl ServedModel<FakeEngine> {
        /// **[`ServedModel::hold_under_budget`] over scripted arenas in extents of 4 blocks** (one attention layer over the
        /// pool's blocks, the scratch block after them), given where the fake has none: a one-budget pool is backed in
        /// extents.
        fn hold_in_scripted_extents(&mut self, p: u64, cap: Option<u64>) -> NvidiaResult<()> {
            if self.engine.pool_arenas.is_none() {
                self.engine.pool_arenas = Some(pool_views::scripted::ScriptedArenas::new(
                    1,
                    4,
                    self.seats.pool_blocks(),
                    self.seats.block_bytes() / 2,
                    None,
                ));
            }
            self.hold_under_budget(p, cap)
        }
    }

    /// The fake's pass scratch ([`FakeEngine::scratch`]).
    #[derive(Clone, Copy, Debug)]
    struct FakeScratch {
        floor: usize,
        per_row: u64,
        room: u64,
        mapped_rows: usize,
    }

    impl StepEngine for FakeEngine {
        fn state_draft(&self, seat: usize, drafts: bool) {
            let mut undrafted = self.undrafted.borrow_mut();
            if drafts {
                undrafted.remove(&seat);
            } else {
                undrafted.insert(seat);
            }
        }

        fn state_drafts(&self, seat: usize) -> bool {
            !self.undrafted.borrow().contains(&seat)
        }

        fn card_steps(&self) -> Option<&crate::driver::CardSteps> {
            self.card_steps.as_deref()
        }

        fn pass_scratch_words(
            &self,
            words: &[usize],
        ) -> Option<tenta_pool_runtime::PassScratchWords> {
            let scratch = self.scratch?;
            let words = if self.wide_words.is_empty() {
                words
            } else {
                &self.wide_words
            };
            Some(tenta_pool_runtime::PassScratchWords::new(
                scratch.floor,
                words.iter().map(|&word| {
                    (
                        word,
                        scratch.per_row * word.saturating_sub(scratch.floor) as u64,
                    )
                }),
            ))
        }

        fn pass_scratch_rows(&self) -> Option<usize> {
            self.scratch.map(|scratch| scratch.mapped_rows)
        }

        fn pass_scratch_mapped(&self) -> u64 {
            self.scratch.map_or(0, |scratch| {
                scratch.per_row * (scratch.mapped_rows - scratch.floor) as u64
            })
        }

        fn reads_its_store_in_place(&self) -> bool {
            self.reads_in_place
        }

        fn wide_pass_rows(&self) -> Option<usize> {
            if self.wide_words.is_empty() {
                return None;
            }
            self.scratch.map(|scratch| scratch.mapped_rows)
        }

        fn step_wide(
            &mut self,
            rows: &[StepRow],
            pieces: &[usize],
            _headless: bool,
        ) -> Result<(), EngineError> {
            self.wide_passes.push(pieces.to_vec());
            self.step(rows, rows.len())
        }

        // over scripted arenas the scratch's tails are grants of the pool's account, as the engine's are
        fn map_pass_scratch(&mut self, rows: usize) -> Result<bool, EngineError> {
            let mapped = StepEngine::pass_scratch_mapped(self);
            let account = self.pool_arenas.as_ref().and(self.account.as_deref());
            let Some(scratch) = self.scratch.as_mut() else {
                return Ok(true);
            };
            let bytes = scratch.per_row * rows.saturating_sub(scratch.floor) as u64;
            if bytes > scratch.room {
                return Ok(false);
            }
            if let Some(account) = account
                && bytes > mapped
            {
                let Ok(grant) = account.request(bytes - mapped) else {
                    return Ok(false);
                };
                account.mapped(grant);
            }
            scratch.mapped_rows = scratch.mapped_rows.max(rows);
            Ok(true)
        }

        fn unmap_pass_scratch(&mut self) -> Result<u64, EngineError> {
            let freed = StepEngine::pass_scratch_mapped(self);
            if let Some(scratch) = self.scratch.as_mut() {
                scratch.mapped_rows = scratch.floor;
            }
            if freed > 0
                && self.pool_arenas.is_some()
                && let Some(account) = self.account.as_deref()
            {
                account.unmapped(freed);
            }
            Ok(freed)
        }

        fn staging_windows_bytes(
            &self,
            _reach: usize,
            _cut: crate::engine::staged_reads::StagingCut,
        ) -> u64 {
            self.staging_bytes
        }

        fn staging_windows_hold(
            &self,
            _reach: usize,
            _cut: crate::engine::staged_reads::StagingCut,
        ) -> bool {
            self.staging_mapped
        }

        fn staging_windows_mapped(&self) -> u64 {
            if self.staging_mapped {
                self.staging_bytes
            } else {
                0
            }
        }

        fn map_staging_windows(
            &mut self,
            _reach: usize,
            _cut: crate::engine::staged_reads::StagingCut,
        ) -> Result<bool, EngineError> {
            self.staging_mapped = true;
            self.staging_maps += 1;
            Ok(true)
        }

        fn unmap_staging_windows(&mut self) -> Result<u64, EngineError> {
            let freed = StepEngine::staging_windows_mapped(self);
            self.staging_mapped = false;
            Ok(freed)
        }
        fn prompt_cut_grid(&self) -> u64 {
            self.cut_grid
        }
        fn staged_pass_refusal(&self) -> Option<&'static str> {
            self.staged_refused
        }

        fn encode_window(&self) -> usize {
            8
        }

        fn snapshot_record_page(&self) -> Result<Option<crate::driver::DeviceBuffer>, EngineError> {
            match self.record_refused.get() {
                Some(true) => Err(EngineError("out of memory".into())),
                _ => Ok(None),
            }
        }

        fn device_free_bytes(&self) -> Result<u64, EngineError> {
            Ok(self.device_free.get())
        }

        fn pool_mapped_blocks(&self) -> usize {
            self.card_maps.unwrap_or(0)
        }

        fn pool_device(&mut self, in_flight: tenta_pool_runtime::InFlight) -> ServedPoolDevice<'_> {
            match self.pool_arenas.as_mut() {
                Some(arenas) => {
                    arenas.in_flight = in_flight;
                    ServedPoolDevice::Scripted(arenas)
                }
                None => ServedPoolDevice::None,
            }
        }

        fn join_device_ledger(
            &mut self,
            p: u64,
        ) -> NvidiaResult<Option<std::sync::Arc<tenta_cache::device_ledger::Account>>> {
            let Some(ledger) = self.ledger.as_ref() else {
                return Ok(None);
            };
            let account = std::sync::Arc::new(
                ledger
                    .account(p, 1)
                    .map_err(|mismatch| NvidiaRefusal::NotComputed(mismatch.to_string()))?,
            );
            if let Some(arenas) = self.pool_arenas.as_mut() {
                arenas.account = Some(std::sync::Arc::clone(&account));
            }
            self.account = Some(std::sync::Arc::clone(&account));
            Ok(Some(account))
        }

        /// The scripted arenas' extents (`pool_extents_of` over their extent and card blocks), nothing backed but what
        /// they map past the scratch block's extent; `None` without arenas.
        fn pool_extents(&self) -> Option<tenta_cache::kv_extents::KvExtents> {
            let arenas = self.pool_arenas.as_ref()?;
            let geometry = arenas.geometry.first()?;
            let extent_blocks = crate::engine::pool_device::extent_blocks_of(
                usize::try_from(geometry.extent_bytes).ok()?,
                usize::try_from(geometry.block_bytes).ok()?,
            );
            let card = usize::try_from(geometry.scratch_block?).ok()?;
            crate::engine::pool_device::pool_extents_of(extent_blocks, card, 0)
        }

        fn one_budget_ring_record(&self) -> u64 {
            // a ring record exists only once a drafter is attached
            if self.drafter {
                self.one_ring_record
            } else {
                0
            }
        }

        fn one_budget_shadow_record(&self) -> u64 {
            self.one_verify_record
        }

        fn drafter_ring_record_bytes(&self, _shape: &DFlashShape) -> u64 {
            self.one_ring_record
        }

        fn one_budget_state_mapped(&self) -> u64 {
            self.rings_made
                + StepEngine::pass_scratch_mapped(self)
                + self.seat_records.iter().sum::<u64>()
                + self.drafter_ring_bytes
                    * (self.drafter_ring_holders.len() + self.drafter_spare_rings_now()) as u64
                + self.page_record_bytes * self.mapped_pages.get() as u64
        }

        fn next_state_page_map_bytes(&self) -> u64 {
            let page_of = self.page_of.borrow();
            let lowest = (0..)
                .find(|page| !page_of.values().any(|held| held == page))
                .unwrap_or(0);
            if lowest < self.mapped_pages.get() {
                0
            } else {
                self.state_page_bytes()
            }
        }

        fn trim_state_pages(&self) -> NvidiaResult<usize> {
            let top = self
                .page_of
                .borrow()
                .values()
                .max()
                .map_or(0, |page| page + 1);
            let freed = self.mapped_pages.get().saturating_sub(top);
            self.mapped_pages.set(top.min(self.mapped_pages.get()));
            // the engine's trim gives the drafter's spare rings back too
            let rings = self.give_back_spares(0);
            Ok(freed * self.page_record_bytes as usize + rings as usize)
        }

        fn dflash_context_mark(&self, _slot: usize) -> Option<[usize; 3]> {
            self.context_mark.get()
        }

        fn dflash_spare_ring_bytes(&self) -> u64 {
            self.drafter_spare_rings_now() as u64 * self.drafter_ring_bytes
        }

        fn dflash_give_back_spare_rings(&self) -> Result<u64, EngineError> {
            Ok(self.give_back_spares(0))
        }

        fn dflash_trim_spare_rings(&self) -> u64 {
            self.give_back_spares(tenta_pool_runtime::SPARE_RECORDS_KEPT)
        }

        fn dflash_ring_held(&self, slot: usize) -> bool {
            self.drafter_ring_holders.contains(&slot)
        }

        fn dflash_take_ring(&mut self, slot: usize) -> bool {
            if self.drafter_ring_holders.contains(&slot) {
                return true;
            }
            if self.drafter_ring_holders.len() >= self.drafter_pool_rings {
                return false;
            }
            // a spare is reused with no grant (it is still mapped and charged)
            if self.drafter_spare_rings_now() > 0 {
                self.spares_given.set(self.spares_given.get() + 1);
                self.drafter_ring_holders.push(slot);
                return true;
            }
            // a ring record of the one budget is a grant of the account: no room, no ring (the engine's take maps it so)
            if self.ring_room
                && let Some(account) = self.account.as_deref()
            {
                match account.request(self.drafter_ring_bytes) {
                    Ok(grant) => account.mapped(grant),
                    Err(_) => return false,
                }
            }
            self.drafter_ring_holders.push(slot);
            true
        }

        fn dflash_release(&mut self, slot: usize) {
            let held = self.drafter_ring_holders.contains(&slot);
            self.drafter_ring_holders.retain(|holder| *holder != slot);
            if held && self.drafter_keeps_spares {
                self.drafter_spare_rings += 1;
                return;
            }
            if held
                && self.ring_room
                && let Some(account) = self.account.as_deref()
            {
                account.unmapped(self.drafter_ring_bytes);
            }
        }

        fn dflash_ring_room_wanted(&self, slots: &[usize]) -> u64 {
            if !self.ring_room {
                return 0;
            }
            let free = self
                .drafter_pool_rings
                .saturating_sub(self.drafter_ring_holders.len());
            let wanting = slots
                .iter()
                .filter(|slot| !self.drafter_ring_holders.contains(slot))
                .count()
                .min(free)
                .saturating_sub(self.drafter_spare_rings_now());
            crate::engine::ring_room_asked(
                wanting as u64 * self.drafter_ring_bytes,
                0,
                self.ring_room_slack,
            )
        }

        fn seat_record_bytes(&self, slot: usize) -> u64 {
            self.seat_records.get(slot).copied().unwrap_or(0)
        }

        fn streaming_ring_bytes_for(
            &self,
            streamed_blocks: usize,
            _part_rows: u32,
            _longest: usize,
        ) -> u64 {
            if self.ring_slot_bytes > 0 {
                self.ring_slot_bytes * streamed_blocks as u64
            } else {
                self.ring_bytes
            }
        }

        fn make_streaming_rings(
            &mut self,
            streamed_blocks: usize,
            part_rows: u32,
            longest: usize,
        ) -> Result<(), EngineError> {
            if self.rings_refused {
                return Err(EngineError("the card has no room for the rings".into()));
            }
            let rings = self.streaming_ring_bytes_for(streamed_blocks, part_rows, longest);
            self.charge_rings(rings)
        }

        fn drop_streaming_rings(&mut self) -> Result<(), EngineError> {
            self.charge_rings(0)
        }

        fn streamed_device_bytes(&self) -> u64 {
            self.rings_made
        }

        fn rings_carry(&self, _longest: usize) -> bool {
            !self.rings_outgrown
        }

        fn sampled_picks(
            &mut self,
            picks: &[(u32, tenta_device::plugin::repr::SamplingParamsRepr)],
        ) -> Result<Option<Vec<[u32; 4]>>, EngineError> {
            if !self.draws {
                return Ok(None);
            }
            *self.drawn.borrow_mut() += picks.len();
            Ok(Some(
                picks
                    .iter()
                    .map(|(row, params)| {
                        let pick = SampledPickRepr::of_row(&self.last[*row as usize], params);
                        [pick.token, pick.candidates, pick.draws, pick.reserved]
                    })
                    .collect(),
            ))
        }

        /// Output 7 stands for an input the engine refuses at the word's admission.
        fn admit_encode(&self, inputs: &[(&[u32], u32, &[u32])]) -> Result<(), EngineError> {
            if inputs.iter().any(|input| input.1 == 7) {
                return Err("output 7 is refused at admission".into());
            }
            Ok(())
        }

        fn encode(
            &mut self,
            tokens: &[u32],
            output: u32,
            select: &[u32],
        ) -> Result<Vec<f32>, EngineError> {
            if tokens.iter().any(|t| *t >= 100) {
                return Err("a token past the vocabulary".into());
            }
            let sum: u32 = tokens.iter().sum();
            match output {
                1 => Ok(vec![sum as f32; 4]),
                2 => Ok(select.iter().map(|id| (sum + id) as f32).collect()),
                _ => Err("an output nobody asked for".into()),
            }
        }

        fn attach_dflash(
            &mut self,
            _shape: &DFlashShape,
            _image: &[u8],
        ) -> Result<(), EngineError> {
            self.drafter = true;
            Ok(())
        }

        fn detach_dflash(&mut self) {
            self.drafter = false;
        }

        fn dflash_can_draft(&self, slot: usize, positions: usize) -> bool {
            self.drafter
                && !self.forgotten.contains(&slot)
                && self
                    .history
                    .borrow()
                    .get(slot)
                    .is_some_and(|h| h.len() == positions)
        }

        fn dflash_block(&self) -> usize {
            7
        }

        fn dflash_start_at(&mut self, _slot: usize, _position: usize) {}

        fn dflash_expect(
            &mut self,
            slot: usize,
            first: usize,
            tokens: &[u32],
            greedy: Option<&[u32]>,
        ) {
            self.expected
                .push((slot, first, tokens.to_vec(), greedy.map(<[u32]>::to_vec)));
        }

        fn dflash_drafts_one_seat_a_pass(&self) -> bool {
            !self.drafts_many
        }

        fn dflash_expect_after(&mut self, slot: usize, position: usize, pick: u32) {
            self.expected_after.push((slot, position, pick));
        }

        fn dflash_note_idle(&mut self, idle: &[usize]) {
            self.drafter_idle = idle.to_vec();
        }

        fn dflash_draft(
            &mut self,
            _seat: u32,
            anchor: u32,
            want: usize,
            _held: &[usize],
        ) -> Result<Vec<u32>, EngineError> {
            Ok((1..=want as u32).map(|i| anchor + i).collect())
        }

        fn enable_verify(&mut self, lanes: usize) -> Result<(), EngineError> {
            self.lanes = Some(lanes);
            Ok(())
        }

        fn verify_step(&mut self, runs: &[SpeculativeRun]) -> Result<(), EngineError> {
            if std::mem::take(&mut self.short_next) {
                return Err(crate::engine::NO_STATE_PAGE_ROOM.into());
            }
            if std::mem::take(&mut self.dry_next) {
                return Err(crate::engine::NO_STATE_PAGE.into());
            }
            let mut answers = Vec::new();
            let mut history = self.history.borrow_mut();
            for run in runs {
                let seen = history.get_mut(run.slot as usize).ok_or("slot")?;
                if run.first as usize != seen.len() {
                    return Err("a run that does not start where its seat stands".into());
                }
                let mut shadow = seen.clone();
                for (i, token) in run.tokens.iter().enumerate() {
                    shadow.push(*token);
                    let mut logits = vec![0.0; VOCABULARY];
                    logits[0] = run.slot as f32;
                    logits[1] = (run.first as usize + i) as f32;
                    logits[2] = *token as f32;
                    logits[3] = shadow.len() as f32;
                    answers.push(logits);
                }
                if run.tokens.len() == 1 {
                    *seen = shadow;
                } else {
                    self.runs.insert(run.slot, run.tokens.clone());
                }
            }
            self.last = answers;
            Ok(())
        }

        fn commit_verified(&mut self, commits: &[(u32, usize)]) -> Result<(), EngineError> {
            let mut history = self.history.borrow_mut();
            for (slot, kept) in commits {
                let run = self.runs.remove(slot).ok_or("a seat with no pending run")?;
                history
                    .get_mut(*slot as usize)
                    .ok_or("slot")?
                    .extend(run.iter().take(*kept));
            }
            Ok(())
        }

        fn cancel_verify(&mut self, slot: u32) {
            self.runs.remove(&slot);
        }

        fn kv_image_bytes(&self, blocks: usize) -> u64 {
            blocks as u64 * 4
        }

        /// One cached layer, a block's two keys' bytes then two values' bytes: `kv_image_bytes`'s four a block.
        fn kv_block_bytes(&self) -> (u64, u64) {
            (2, 2)
        }

        fn cached_layers(&self) -> usize {
            1
        }

        fn export_blocks(
            &self,
            blocks: &[u32],
            start: usize,
            window: &mut [u8],
        ) -> Result<(), EngineError> {
            let kv = self.kv.borrow();
            let image: Vec<u8> = blocks
                .iter()
                .flat_map(|b| {
                    kv.get(b)
                        .cloned()
                        .unwrap_or_else(|| b.to_le_bytes().to_vec())
                })
                .collect();
            let part = image
                .get(start..start + window.len())
                .ok_or_else(|| EngineError("a window past the image".into()))?;
            window.copy_from_slice(part);
            Ok(())
        }

        /// Four bytes a block, the image `export_blocks` reads: one piece a block.
        fn kv_pieces(
            &mut self,
            blocks: &[u32],
        ) -> std::io::Result<Vec<tenta_pool_runtime::transfer::ImagePiece>> {
            Ok(blocks
                .iter()
                .enumerate()
                .map(|(at, block)| tenta_pool_runtime::transfer::ImagePiece {
                    image: 4 * at,
                    place: tenta_pool_runtime::Loc::Block {
                        arena: tenta_pool_runtime::ArenaId(0),
                        block: *block,
                        offset: 0,
                    },
                    bytes: 4,
                })
                .collect())
        }

        fn image_stream(
            &mut self,
        ) -> Option<Box<dyn crate::engine::transfer::LentBankStream + '_>> {
            Some(Box::new(FakeLender {
                kv: &self.kv,
                image_banks: &mut self.image_banks,
            }))
        }

        /// A fake with scripted arenas spills through them (the shared room road), as one card's engine does.
        fn spills_on_its_device(&self) -> bool {
            self.pool_arenas.is_some()
        }

        fn one_depth(&self) -> Result<Option<crate::engine::tier_store::OneDepth>, EngineError> {
            self.one_depth_asked.set(self.one_depth_asked.get() + 1);
            if self.one_depth_refused {
                return Err(EngineError("the card's split rule refused".into()));
            }
            Ok(self.one_depth)
        }

        /// Opens the table's store range as the tier, a second time refused (as the engine does).
        fn open_store_as_the_tier(
            &mut self,
            table: &tenta_cache::BlockTable,
            _ask: &tenta_pool_runtime::deep_queue::DiskStoreAsk,
            _ring_most: u32,
        ) -> Result<(), EngineError> {
            if self.tier_opened.is_some() {
                return Err(EngineError(
                    "a second key/value disk tier on one pool".into(),
                ));
            }
            self.tier_opened = Some((table.store_base(), table.store_slots()));
            Ok(())
        }

        fn spill_blocks(&mut self, _moves: &[(u32, u32)]) -> Result<(), EngineError> {
            // the fake's rows are its seats' tokens, so a spill moves nothing it reads; it streams once its rings are made
            if self.rings_made > 0 {
                Ok(())
            } else {
                Err(EngineError(
                    "a streamed step before the streaming rings were made".into(),
                ))
            }
        }

        fn snapshot_page_bytes(&self) -> u64 {
            if self.rewinds { 0 } else { 64 }
        }

        fn snapshot_slot_window(
            &self,
            slot: usize,
            offset: usize,
            window: &mut [u8],
        ) -> Result<(), EngineError> {
            let page = self.snapshot_slot(slot)?;
            crate::engine::read_page_window(&[page.len()], offset, window, |_, from, into| {
                into.copy_from_slice(&page[from..from + into.len()]);
                Ok(())
            })
        }

        fn context_bytes(&self) -> u64 {
            self.context as u64
        }

        fn context_export(&self, slot: usize) -> Result<Vec<u8>, EngineError> {
            Ok((0..self.context).map(|at| (slot * 31 + at) as u8).collect())
        }

        fn context_import(&mut self, slot: usize, section: &[u8]) -> Result<(), EngineError> {
            if !section.is_empty() {
                self.contexts.push((slot, section.to_vec()));
            }
            Ok(())
        }

        fn snapshot_slot(&self, slot: usize) -> Result<Vec<u8>, EngineError> {
            if self.rewinds {
                return Ok(Vec::new());
            }
            let history = self.history.borrow();
            let seen = history.get(slot).ok_or("slot")?;
            if let Some((stood, page)) = self.restored.borrow().get(&slot)
                && *stood == seen.len()
            {
                return Ok(page.clone());
            }
            let mut page = vec![0u8; 64];
            for (at, token) in seen.iter().enumerate() {
                page[(at % 16) * 4..(at % 16) * 4 + 4].copy_from_slice(&token.to_le_bytes());
            }
            page[60..64].copy_from_slice(&(seen.len() as u32).to_le_bytes());
            Ok(page)
        }

        fn interior_snapshots(&self) -> bool {
            true
        }

        /// The fake's last pass started at position zero and left a page at every 256 positions inside it.
        fn interior_rows(&self, slot: usize, position: u64) -> Option<u32> {
            let seen = self.history.borrow().get(slot)?.len() as u64;
            (position > 0 && position < seen && position.is_multiple_of(256))
                .then_some(position as u32)
        }

        fn snapshot_interior(&self, slot: usize, rows: u32) -> Result<Vec<u8>, EngineError> {
            let history = self.history.borrow();
            let seen = history.get(slot).ok_or("slot")?;
            let mut page = vec![0u8; 64];
            for (at, token) in seen[..rows as usize].iter().enumerate() {
                page[(at % 16) * 4..(at % 16) * 4 + 4].copy_from_slice(&token.to_le_bytes());
            }
            page[60..64].copy_from_slice(&rows.to_le_bytes());
            Ok(page)
        }

        fn restore_slot(&self, slot: usize, page: &[u8]) -> Result<(), EngineError> {
            if self.rewinds {
                return if page.is_empty() {
                    Ok(())
                } else {
                    Err("a snapshot page of another size".into())
                };
            }
            let count = u32::from_le_bytes([page[60], page[61], page[62], page[63]]) as usize;
            let mut history = self.history.borrow_mut();
            let seen = history.get_mut(slot).ok_or("slot")?;
            seen.clear();
            seen.extend(std::iter::repeat_n(0, count));
            self.restored
                .borrow_mut()
                .insert(slot, (count, page.to_vec()));
            Ok(())
        }

        fn set_table_row(&mut self, slot: usize, row: &[u32]) -> Result<(), EngineError> {
            if std::mem::take(&mut self.fail_table_row) {
                return Err(EngineError("a table row the card could not map".into()));
            }
            match self.rows_before_failing {
                Some(0) => {
                    self.rows_before_failing = None;
                    return Err(EngineError("a table row the card could not map".into()));
                }
                Some(left) => self.rows_before_failing = Some(left - 1),
                None => {}
            }
            // the table's unmapped mark names a block past every pool, which the engine refuses as it refuses any id past
            // its own
            if let Some(block) = row
                .iter()
                .find(|&&block| block == tenta_cache::capacity::UNMAPPED)
            {
                return Err(EngineError(format!(
                    "pool block {block} is outside the blocks of the pool"
                )));
            }
            let table = self.tables.get_mut(slot).ok_or("slot")?;
            *table = row.to_vec();
            Ok(())
        }

        fn speech_region(&self) -> Option<crate::plugin::NvidiaSpeechRegion> {
            if self.images {
                return Some(crate::plugin::NvidiaSpeechRegion {
                    bins: 768,
                    frames: 16_384,
                    positions: 4096,
                    bytes: 4096 * 5120 * 2,
                    flags: 7,
                    row_width: 5120,
                });
            }
            self.speech.then_some(crate::plugin::NvidiaSpeechRegion {
                bins: 80,
                frames: 3000,
                positions: 1500,
                bytes: 24_000_000,
                flags: 0,
                row_width: 0,
            })
        }

        fn encode_features(
            &mut self,
            slot: usize,
            _bins: usize,
            _frames: usize,
            _values: &[f32],
        ) -> Result<usize, EngineError> {
            *self.cross.get_mut(slot).ok_or("slot")? = true;
            Ok(1500)
        }

        fn encode_image(
            &mut self,
            slot: usize,
            grid_w: usize,
            grid_h: usize,
            _values: &[f32],
        ) -> Result<usize, EngineError> {
            if std::mem::take(&mut self.fail_image) {
                return Err(EngineError("an image window the engine refused".into()));
            }
            *self.cross.get_mut(slot).ok_or("slot")? = true;
            let rows = grid_w * grid_h / 4;
            self.image_rows[slot] += rows;
            Ok(rows)
        }

        fn region_rows(&self, slot: usize) -> usize {
            self.image_rows.get(slot).copied().unwrap_or(0)
        }

        fn region_pooled(&self) -> bool {
            self.pooled
        }

        fn pool_block_bytes(&self) -> Option<u64> {
            // a fake of ring lanes states no block of its own, as the dense engine it stands for: its seat pool is laid out
            // by its lanes over the shape's block (a fake of a sliced pair's table block too, as the dense group it stands for)
            (self.pooled || self.table_block != 0).then_some(16 * 5120 * 2)
        }

        fn table_block_positions(&self) -> usize {
            if self.table_block == 0 {
                CUDA_POOL_BLOCK_POSITIONS as usize
            } else {
                self.table_block
            }
        }

        fn kv_lanes(&self) -> Option<&tenta_pool_runtime::KvLanes> {
            self.ring_lanes.as_ref()
        }

        fn write_lane_origin(&mut self, region: usize, origin: u32) -> Result<(), EngineError> {
            if self.ring_lanes.is_none() {
                return crate::plugin::serving::one_lane_origin(origin);
            }
            *self.origins.get_mut(region).ok_or("region")? = origin;
            Ok(())
        }

        fn has_cross(&self, slot: usize) -> bool {
            self.cross.get(slot).copied().unwrap_or(false)
        }

        fn drop_cross(&mut self, slot: usize) -> Result<(), EngineError> {
            // a model with no cross region has none to drop
            if let Some(held) = self.cross.get_mut(slot) {
                *held = false;
            }
            if let Some(rows) = self.image_rows.get_mut(slot) {
                *rows = 0;
            }
            Ok(())
        }

        fn release_slot(&mut self, slot: usize) -> Result<(), EngineError> {
            self.drop_cross(slot)?;
            self.holders.borrow_mut().remove(&slot);
            self.page_of.borrow_mut().remove(&slot);
            self.reset_slot(slot)
        }

        fn acquire_state(&self, slot: usize) -> Result<(), EngineError> {
            let mut holders = self.holders.borrow_mut();
            if !holders.contains(&slot) && self.pages.is_some_and(|pages| holders.len() >= pages) {
                return Err(crate::engine::NO_STATE_PAGE.into());
            }
            if !holders.contains(&slot) && self.state_map_refused {
                return Err(crate::engine::NO_STATE_PAGE_ROOM.into());
            }
            let mut page_of = self.page_of.borrow_mut();
            if !page_of.contains_key(&slot) {
                let page = (0..)
                    .find(|page| !page_of.values().any(|held| held == page))
                    .unwrap_or(0);
                // a pool backed in extents maps a page past the mapped ones as a grant of the account, as the engine does
                if page >= self.mapped_pages.get()
                    && self.pool_arenas.is_some()
                    && self.page_record_bytes > 0
                    && let Some(account) = self.account.as_deref()
                {
                    match account.request(self.page_record_bytes) {
                        Ok(grant) => account.mapped(grant),
                        Err(_) => return Err(crate::engine::NO_STATE_PAGE_ROOM.into()),
                    }
                }
                page_of.insert(slot, page);
                self.mapped_pages.set(self.mapped_pages.get().max(page + 1));
            }
            holders.insert(slot);
            Ok(())
        }

        fn state_pages_missing(&self, seats: &[usize]) -> usize {
            let holders = self.holders.borrow();
            seats.iter().filter(|seat| !holders.contains(seat)).count()
        }

        fn state_pages_free(&self) -> usize {
            self.pages.map_or(usize::MAX, |pages| {
                pages.saturating_sub(self.holders.borrow().len())
            })
        }

        fn state_pages_spare(&self) -> usize {
            let page_of = self.page_of.borrow();
            (0..self.mapped_pages.get())
                .filter(|page| !page_of.values().any(|held| held == page))
                .count()
        }

        fn state_page_bytes(&self) -> u64 {
            1000
        }

        fn reset_slot(&self, slot: usize) -> Result<(), EngineError> {
            self.history
                .borrow_mut()
                .get_mut(slot)
                .ok_or("slot")?
                .clear();
            self.restored.borrow_mut().remove(&slot);
            self.resets.borrow_mut().push(slot);
            Ok(())
        }

        fn step(&mut self, rows: &[StepRow], per_seat: usize) -> Result<(), EngineError> {
            // the word's ids up (a host copy of its own)
            pool_views::SEEN.with(|seen| seen.borrow_mut().push(pool_views::Seen::WordCopy));
            if std::mem::take(&mut self.fail_next) {
                return Err("an injected fault".into());
            }
            if std::mem::take(&mut self.short_next) {
                return Err(crate::engine::NO_STATE_PAGE_ROOM.into());
            }
            if std::mem::take(&mut self.dry_next) {
                return Err(crate::engine::NO_STATE_PAGE.into());
            }
            if self.speech
                && rows
                    .iter()
                    .any(|r| !self.cross.get(r.slot as usize).copied().unwrap_or(false))
            {
                return Err("a seat with no cross region".into());
            }
            for row in rows {
                self.acquire_state(row.slot as usize)?;
            }
            // the drafter's follow takes each seat a ring where the pool has one by count, in the room made before the pass
            if self.ring_room {
                self.frontier_at_pass.push(self.pool_mapped_blocks());
                for row in rows {
                    let slot = row.slot as usize;
                    if !self.drafter_ring_holders.contains(&slot)
                        && self.drafter_ring_holders.len() < self.drafter_pool_rings
                    {
                        self.drafter_ring_holders.push(slot);
                    }
                }
            }
            if let Some(scratch) = self.scratch
                && rows.len() > scratch.mapped_rows
            {
                return Err(format!(
                    "a pass of {} rows past the {} the pass scratch maps",
                    rows.len(),
                    scratch.mapped_rows
                )
                .into());
            }
            self.calls.push((rows.len(), per_seat));
            let mut history = self.history.borrow_mut();
            let mut answers = Vec::with_capacity(rows.len());
            for row in rows {
                let slot = row.slot as usize;
                let seen = history.get_mut(slot).ok_or("slot")?;
                // A recurrent state is only right when every position arrives in order.
                if row.position as usize != seen.len() {
                    return Err(format!(
                        "seat {slot} at position {} holds {}",
                        row.position,
                        seen.len()
                    )
                    .into());
                }
                let block = (row.position / CUDA_POOL_BLOCK_POSITIONS) as usize;
                if let Some(lanes) = &self.ring_lanes {
                    self.read_lanes(lanes, slot, row.position as usize)?;
                } else if self.tables[slot]
                    .get(block)
                    .is_none_or(|entry| *entry == u32::MAX)
                {
                    return Err("a row whose block was never mapped".into());
                }
                seen.push(row.token);
                let mut logits = vec![0.0; VOCABULARY];
                logits[0] = row.slot as f32;
                logits[1] = row.position as f32;
                logits[2] = row.token as f32;
                logits[3] = seen.len() as f32;
                answers.push(logits);
            }
            self.last = answers;
            Ok(())
        }

        fn mixed_pass(&self) -> bool {
            self.mixed
        }

        fn step_runs(
            &mut self,
            runs: &[crate::engine::MixedRun<'_>],
            head_rows: &[u32],
        ) -> Result<(), EngineError> {
            if std::mem::take(&mut self.fail_next) {
                return Err("an injected fault".into());
            }
            if std::mem::take(&mut self.short_next) {
                return Err(crate::engine::NO_STATE_PAGE_ROOM.into());
            }
            if std::mem::take(&mut self.dry_next) {
                return Err(crate::engine::NO_STATE_PAGE.into());
            }
            // a pass of runs of any length: per_seat 0 marks it in the call log
            let total: usize = runs.iter().map(|run| run.tokens.len()).sum();
            self.calls.push((total, 0));
            let mut history = self.history.borrow_mut();
            let mut every = Vec::with_capacity(total);
            for run in runs {
                let slot = run.slot as usize;
                let seen = history.get_mut(slot).ok_or("slot")?;
                for (i, token) in run.tokens.iter().enumerate() {
                    let position = run.first + i as u32;
                    if position as usize != seen.len() {
                        return Err("a position out of order".into());
                    }
                    seen.push(*token);
                    let mut logits = vec![0.0; VOCABULARY];
                    logits[0] = run.slot as f32;
                    logits[1] = position as f32;
                    logits[2] = *token as f32;
                    logits[3] = seen.len() as f32;
                    every.push(logits);
                }
            }
            self.last = head_rows
                .iter()
                .map(|&row| every[row as usize].clone())
                .collect();
            Ok(())
        }

        fn logits(&self, row: usize) -> Result<Vec<f32>, EngineError> {
            // the word's rows down (a host copy of its own)
            pool_views::SEEN.with(|seen| seen.borrow_mut().push(pool_views::Seen::WordCopy));
            self.rows_read.set(self.rows_read.get() + 1);
            self.last.get(row).cloned().ok_or_else(|| "row".into())
        }

        fn greedy_picks(&mut self, rows: usize) -> Result<Option<Vec<[u32; 4]>>, EngineError> {
            if !self.card_picks {
                return Ok(None);
            }
            self.picks_asked.push(rows);
            let last = self.last.get(..rows).ok_or("rows")?;
            Ok(Some(
                last.iter()
                    .map(|row| {
                        let pick = tenta_device::plugin::repr::GreedyPickRepr::of_row(row);
                        [pick.token, pick.candidates, pick.value, pick.reserved]
                    })
                    .collect(),
            ))
        }
    }

    /// **The drafter is told which seats are between requests after every promise** (the seats a sequence that begins at
    /// zero where no free ring can be taken takes a ring from: the 27B after twelve clients drafted nothing on a new sequence while the
    /// warm idle seats held every ring): ten seats, seats 0 to 2 promised, then 1 and 2 given back; the note after each
    /// promise names exactly the seats holding none. **Mutation.** Note every seat, or leave the note out: this fails.
    #[test]
    fn the_drafter_is_told_the_seats_between_requests_after_every_promise() {
        let mut served = served_with_blocks(10, 400, 256, 40);
        for seat in 0..3 {
            assert_eq!(served.reserve_seat(seat, 64).expect("asked").granted, 1);
        }
        assert_eq!(served.engine.drafter_idle, (3..10).collect::<Vec<_>>());
        for seat in [1, 2] {
            assert_eq!(served.reserve_seat(seat, 0).expect("given back").granted, 1);
        }
        assert_eq!(
            served.engine.drafter_idle,
            [1, 2].into_iter().chain(3..10).collect::<Vec<_>>(),
            "a seat in its request (0) is never among them"
        );
    }

    /// **A lone request drafts beside seats the host keeps warm between requests, not past the live seats' limit** (the
    /// 27B after a 12-client burst: the eleven idle seats still held their positions, so the lone request's draft was
    /// refused as past [`DRAFT_SEAT_LIMIT`] live seats, 44 tok/s against 90): twelve seats hold a prompt, eleven give their
    /// promise back, and the one in its request drafts; with nine in their requests it drafts nothing. **Mutation.** Count
    /// a seat by its positions alone: the lone request drafts nothing and this fails.
    #[test]
    fn a_lone_request_drafts_beside_warm_idle_seats() {
        let mut served = served_with_blocks(12, 400, 256, 40);
        served.engine.drafter = true;
        let row = served.row_bytes();
        for seat in 0..12 {
            assert_eq!(served.reserve_seat(seat, 64).expect("asked").granted, 1);
            served.prefill(seat, 0, &[5, 6, 7], row).expect("a prompt");
        }
        for seat in 1..12 {
            served.reserve_seat(seat, 0).expect("given back");
        }
        let mut out = [0_u32; 7];
        assert_eq!(
            served.draft(0, 1, &mut out).expect("a draft"),
            7,
            "the lone request drafts"
        );
        for seat in 1..9 {
            assert_eq!(served.reserve_seat(seat, 64).expect("asked").granted, 1);
        }
        assert_eq!(
            served.draft(0, 1, &mut out).expect("a draft"),
            0,
            "nine requests in flight: past the limit"
        );
        // **a drafter whose first ask drafts every seat in one pass is not limited** (Gemma 4's, as AMD's): the round
        // gate decides. Mutation: apply the limit to every engine, and this fails
        served.engine.drafts_many = true;
        assert_eq!(
            served.draft(0, 1, &mut out).expect("a draft"),
            7,
            "nine requests in flight: Gemma 4's drafter drafts"
        );
    }

    /// **A retryable refusal met inside a step's body is not an ordinary `BUSY`** (the body runs after admission, and on any
    /// refusal the seats it named are forgotten, so an ordinary `BUSY`, which promises no effect, would be wrong): each
    /// answers `PARTIAL` with the record the same refusal writes on its own road. A pool short of room writes the room
    /// road's `pool_room_short: pool bytes_short=<N>` (`MEMORY`; a block's bytes, a floor, where the card named no count,
    /// else the bytes a `PoolBlocksShort` or the shared manager's sentence names); a record short writes the records
    /// road's `records-short bytes=<N> need=<state|ring>` (`MEMORY`, `N` at least 1); every state page held writes the
    /// acquire contract's wait on a slot, `state-pages: every slot of the pool is held by an acquired seat` (`OTHER`);
    /// another `BUSY` writes `busy-after-effect=busy` (`OTHER`); a refusal of another class keeps its own status; the
    /// seat's positions are forgotten each time.
    ///
    /// **Mutation.** Let `run` pass a body's refusal through, name another figure, word a record otherwise, record a
    /// shortage `OTHER` or the wait on a slot `MEMORY`: a row fails.
    #[test]
    fn a_busy_met_inside_a_steps_body_answers_partial() {
        use tenta_device::plugin::repr::RefusalReasonRepr as Reason;
        use tenta_device::plugin::status::Status;
        let mut served = served_with_blocks(2, 40, 256, 40);
        let row = served.row_bytes();
        let block = served.seats().block_bytes().max(1);
        served.prefill(0, 0, &[5, 6, 7], row).expect("a prompt");
        let shared = format!(
            "pool_room_short: seat 1's step needs 2 blocks bytes_short={}",
            2 * block
        );
        for (refusal, sentence, code) in [
            (
                NvidiaRefusal::OutOfDeviceMemory,
                format!("pool_room_short: pool bytes_short={block}"),
                Reason::MEMORY,
            ),
            (
                NvidiaRefusal::PoolBlocksShort {
                    bytes_short: 3 * block,
                },
                format!("pool_room_short: pool bytes_short={}", 3 * block),
                Reason::MEMORY,
            ),
            (
                NvidiaRefusal::PoolShort {
                    sentence: shared,
                    bytes_short: Some(2 * block),
                },
                format!("pool_room_short: pool bytes_short={}", 2 * block),
                Reason::MEMORY,
            ),
            (
                NvidiaRefusal::StatePagesDry,
                "state-pages: every slot of the pool is held by an acquired seat".to_owned(),
                Reason::OTHER,
            ),
            (
                NvidiaRefusal::RecordsShort {
                    bytes: 4096,
                    need: "state",
                },
                "records-short bytes=4096 need=state".to_owned(),
                Reason::MEMORY,
            ),
            (
                NvidiaRefusal::RecordsShort {
                    bytes: 8192,
                    need: "ring",
                },
                "records-short bytes=8192 need=ring".to_owned(),
                Reason::MEMORY,
            ),
            (
                NvidiaRefusal::RecordsShort {
                    bytes: 0,
                    need: "ring",
                },
                "records-short bytes=1 need=ring".to_owned(),
                Reason::MEMORY,
            ),
            (
                NvidiaRefusal::StepInFlight("one plain step"),
                "busy-after-effect=busy: a step's seats moved before the refusal".to_owned(),
                Reason::OTHER,
            ),
        ] {
            let answered = served.run(&[0], |_| -> NvidiaResult<()> { Err(refusal.clone()) });
            let Err(answered) = answered else {
                panic!("a body's refusal is answered");
            };
            assert_eq!(answered.status(), Status::PARTIAL, "{refusal:?}");
            assert_eq!(answered.to_string(), sentence, "{refusal:?}");
            let record = tenta_device::plugin::refusal::record_of(&answered).expect("a record");
            assert_eq!(
                (record.code, record.text()),
                (code, Some(sentence.as_str())),
                "{refusal:?}"
            );
            assert_eq!(served.seats().held(0), 0, "the seat was forgotten");
            served
                .prefill(0, 0, &[5, 6, 7], row)
                .expect("the seat again");
        }
        let lost = served.run(&[0], |_| -> NvidiaResult<()> {
            Err(NvidiaRefusal::Driver {
                call: "x",
                code: -1,
            })
        });
        assert_eq!(
            lost.map_err(|refusal| refusal.status()),
            Err(Status::DEVICE_LOST)
        );
    }

    /// **Every road into a step's body answers a refusal met inside its pass with that refusal's own record**: the card's
    /// step refused for want of room (`short_next`: a page it cannot map, `OutOfDeviceMemory` as the step crosses it)
    /// answers `PARTIAL` recorded `MEMORY` `pool_room_short: pool bytes_short=<a block's bytes>`, and refused with every
    /// state page held (`dry_next`) answers `PARTIAL` recorded `OTHER` with the acquire contract's wait on a slot, on the
    /// decode word's road (`decode_then`: `step_rows`, as `step_greedy` and `step_sampled`), the prompt word's
    /// (`prefill`: `execute`), the async enqueue's (`enqueue_rows`: `enqueue_step_rows`), verify's (`verify_kinds`:
    /// `verify_rows`, as `verify_greedy` and `verify_sampled`), and group 31's batched and mixed passes (`prefill_rows`,
    /// `prefill_mixed`), which cross either as it is rather than inside `PrefillRowsPartial`. The chained road
    /// (`enqueue_chained`: `enqueue_step_greedy`) runs its body through the same `run`; the fake engine cannot chain, so
    /// it is held by `run`'s own test. The refused pass ran nothing: every seat it named reads no position after it.
    ///
    /// **Mutation.** Let `run` pass a body's refusal through, or let group 31 wrap either in `PrefillRowsPartial`: a
    /// road fails.
    #[test]
    fn every_road_answers_a_shortage_inside_its_pass_with_the_room_record() {
        use tenta_device::plugin::repr::RefusalReasonRepr as Reason;
        use tenta_device::plugin::status::Status;
        let wait = "state-pages: every slot of the pool is held by an acquired seat";
        for dry in [false, true] {
            let check = |what: &str,
                         model: &ServedModel<FakeEngine>,
                         seats: &[usize],
                         answered: NvidiaResult<()>| {
                let (sentence, code) = if dry {
                    (wait.to_owned(), Reason::OTHER)
                } else {
                    (
                        format!(
                            "pool_room_short: pool bytes_short={}",
                            model.seats().block_bytes().max(1)
                        ),
                        Reason::MEMORY,
                    )
                };
                let Err(answered) = answered else {
                    panic!("{what}: the refusal is answered");
                };
                assert_eq!(answered.status(), Status::PARTIAL, "{what}: {answered:?}");
                assert_eq!(answered.to_string(), sentence, "{what}");
                let record = tenta_device::plugin::refusal::record_of(&answered).expect("a record");
                assert_eq!(
                    (record.code, record.text()),
                    (code, Some(sentence.as_str())),
                    "{what}"
                );
                for &seat in seats {
                    assert_eq!(
                        model.seats().held(seat),
                        0,
                        "{what}: seat {seat} reads no position"
                    );
                }
            };
            let inject = |model: &mut ServedModel<FakeEngine>| {
                if dry {
                    model.engine.dry_next = true;
                } else {
                    model.engine.short_next = true;
                }
            };
            // the decode word
            let mut model = served(3, 12, 16);
            let row = model.row_bytes();
            model
                .execute_payload(true, &payload(0, 0, &[1, 2]), row)
                .expect("a prompt");
            inject(&mut model);
            let mut out = vec![0.0_f32; VOCABULARY];
            let answered =
                model.decode_rows(&[step(0, 5, 2)], &mut [0; 1], &mut [out.as_mut_slice()]);
            check("decode_rows", &model, &[0], answered);
            // the prompt word
            let mut model = served(3, 12, 16);
            inject(&mut model);
            let answered = model
                .execute_payload(true, &payload(1, 0, &[1, 2, 3]), row)
                .map(|_| ());
            check("execute", &model, &[1], answered);
            // the async enqueue
            let mut model = served(3, 12, 16);
            inject(&mut model);
            let answered = model.enqueue_rows((1, 7), &[step(0, 5, 0)]);
            check("enqueue_rows", &model, &[0], answered);
            // verify
            let mut model = served(3, 12, 16);
            model
                .execute_payload(true, &payload(2, 0, &[1, 2]), row)
                .expect("a prompt");
            inject(&mut model);
            let answered = model
                .verify_rows(&[run_in(2, 2, &[1, 2, 3])], 3 * row)
                .map(|_| ());
            check("verify_rows", &model, &[2], answered);
            // group 31: a batched pass and a mixed one
            for mixed in [false, true] {
                let mut model = served(5, 20, 16);
                model.engine.mixed = mixed;
                inject(&mut model);
                let mut rows = vec![vec![0.0f32; VOCABULARY]; 2];
                let mut views: Vec<&mut [f32]> = rows.iter_mut().map(Vec::as_mut_slice).collect();
                let chunks = [
                    chunk_of(0, true, 0, 4, 1),
                    chunk_of(1, true, 0, if mixed { 3 } else { 4 }, 2),
                ];
                let answered = model.prefill_rows(&chunks, &mut views).map(|_| ());
                check(
                    if mixed {
                        "prefill_mixed"
                    } else {
                        "prefill_rows"
                    },
                    &model,
                    &[0, 1],
                    answered,
                );
            }
        }
    }

    fn served_with_blocks(
        seats: usize,
        pool_blocks: usize,
        max_rows: usize,
        max_blocks: usize,
    ) -> ServedModel<FakeEngine> {
        let limits = EngineLimits {
            seats,
            pool_blocks,
            max_blocks,
            max_rows,
            verify_lanes: 0,
            state_pages: 0,
            attention_accumulate: None,
        };
        ServedModel::new(FakeEngine::new(seats), &small_shape(), &limits).expect("served")
    }

    /// A served model of two seats of 8 blocks' window over a card of 10 blocks, its pool cut in extents of 4 blocks over
    /// one attention layer's scripted arenas (the scratch block, block 10, in the third extent, mapped at the cut) on
    /// `account`, nothing else backed: the shared pool manager's host as the one byte budget will hand it out.
    fn served_in_extents(
        account: Option<std::sync::Arc<tenta_cache::device_ledger::Account>>,
    ) -> ServedModel<FakeEngine> {
        let mut served = served_with_blocks(2, 10, 16, 8);
        let block = served.seats().block_bytes() / 2;
        let arenas = pool_views::scripted::ScriptedArenas::new(1, 4, 10, block, account);
        let geometry = arenas.geometry.clone();
        served.engine.pool_arenas = Some(arenas);
        let extents = crate::engine::pool_device::pool_extents_of(4, 10, 0).expect("extents");
        served
            .seats
            .back_in_extents(extents, &geometry, None)
            .expect("the pool cut in extents");
        served
    }

    /// The scripted arenas of a model [`served_in_extents`] made.
    fn arenas_of(served: &ServedModel<FakeEngine>) -> &pool_views::scripted::ScriptedArenas {
        served.engine.pool_arenas.as_ref().expect("scripted arenas")
    }

    /// **The shared backing maps whole extents through the served engine's device, and the table hands out only what they
    /// hold** (ADR-0069: the table's limit is the backed extents'): with nothing backed a promise of 6 blocks is short;
    /// `back_kv` for 6 maps extents 0 and 1 in both arenas as grants of the card's account (the scratch block's extent was
    /// mapped at the cut), the table hands out 8 and the promise is granted; backing all 10 maps nothing more (the scratch
    /// block's extent holds blocks 8 and 9) and an 11th is past the pool's bound. **Mutation caught:** the limit left
    /// where it was (the promise still short), a map charged to no account, or the scratch block's extent mapped again (its
    /// bytes charged twice).
    #[test]
    fn the_shared_backing_maps_whole_extents_and_the_table_hands_out_only_what_they_hold() {
        use tenta_pool_runtime::{Backing, back_kv};
        let ledger = tenta_cache::device_ledger::DeviceLedger::new();
        let account = std::sync::Arc::new(ledger.account(1 << 40, 1).expect("an account"));
        let mut served = served_in_extents(Some(std::sync::Arc::clone(&account)));
        let extent_bytes = arenas_of(&served).geometry[0].extent_bytes;
        assert_eq!(served.seats().block_limit(), 0, "nothing backed");
        assert!(
            served.seats.reserve(0, 6 * 16).expect("asked").is_some(),
            "a promise past the backed extents is short"
        );
        assert_eq!(back_kv(&mut served, 6), Ok(Backing::Backed));
        assert_eq!(arenas_of(&served).mapped_in_every_arena(), vec![0, 1, 2]);
        assert_eq!(served.seats().block_limit(), 8, "two extents of four");
        assert_eq!(account.own_mapped(), 2 * 2 * extent_bytes);
        assert_eq!(served.seats.reserve(0, 6 * 16).expect("asked"), None);
        assert_eq!(back_kv(&mut served, 10), Ok(Backing::Backed));
        assert_eq!(served.seats().block_limit(), 10, "every card block");
        assert_eq!(
            account.own_mapped(),
            2 * 2 * extent_bytes,
            "the scratch block's extent was mapped at the cut"
        );
        assert_eq!(back_kv(&mut served, 11), Ok(Backing::AtExtentBound));
    }

    /// **A backing the budget or the card refuses gives the spare records back once, then the extent it began, and names
    /// what it was short of**: a budget of three arenas' slots maps extent 0 in both arenas and extent 1 in the first; the
    /// second arena's refusal gives the engine's spare state pages back (`trim_state_pages`), its second refusal gives
    /// extent 1 back whole (its bytes back to the account) and the backing answers the ledger's shortfall, the table
    /// handing out the 4 blocks of extent 0; with no account and a card of three slots' room, the card's refusal
    /// (`Short::Device`) the same way. **Mutation caught:** the begun extent kept (its slot charged and the limit at 8), no
    /// give-back before the second try, or the card's refusal named as the ledger's.
    #[test]
    fn a_short_backing_gives_the_spare_records_back_then_the_extent_it_began() {
        use tenta_pool_runtime::{Backing, Short, back_kv};
        let ledger = tenta_cache::device_ledger::DeviceLedger::new();
        let slot = {
            let probe = served_in_extents(None);
            arenas_of(&probe).geometry[0].extent_bytes
        };
        let account = std::sync::Arc::new(ledger.account(3 * slot, 1).expect("an account"));
        let mut served = served_in_extents(Some(std::sync::Arc::clone(&account)));
        served.engine.mapped_pages.set(2);
        let backed = back_kv(&mut served, 8);
        assert!(
            matches!(backed, Ok(Backing::Short(Short::Ledger(_)))),
            "{backed:?}"
        );
        assert_eq!(
            served.engine.mapped_pages.get(),
            0,
            "the spare pages went first"
        );
        let arenas = arenas_of(&served);
        assert_eq!(arenas.mapped[0], std::collections::BTreeSet::from([0, 2]));
        assert_eq!(arenas.mapped[1], std::collections::BTreeSet::from([0, 2]));
        assert_eq!(account.own_mapped(), 2 * slot, "extent 1's slot given back");
        assert_eq!(served.seats().block_limit(), 4);
        // the card's own refusal, with no budget
        let mut served = served_in_extents(None);
        if let Some(arenas) = served.engine.pool_arenas.as_mut() {
            arenas.card_room = Some(3 * slot);
        }
        let backed = back_kv(&mut served, 8);
        assert_eq!(backed, Ok(Backing::Short(Short::Device)));
        assert_eq!(
            arenas_of(&served).mapped_in_every_arena(),
            vec![0, 2],
            "extent 1 given back"
        );
        assert_eq!(arenas_of(&served).card_room, Some(slot));
        assert_eq!(served.seats().block_limit(), 4);
    }

    /// **The shared relocation renumbers every held block past its boundary, a prefix's frozen block too, answers the moves
    /// and sends the row through the engine's table stride** (NVIDIA's rule, `RelocationRule::RenumberBelow`): every card
    /// block backed, seat 0 holding blocks 0-5 and seat 1 blocks 6-7, seat 1's first block published as a prefix and seat 0
    /// released; relocating past block 2 moves 6 to 0 and 7 to 1 in one cut (the compute order quiesced before the table
    /// moves, before the copies and after them), the moves answered for the prefix handles' renames, one copy a move in
    /// each arena, and seat 1's last row sent is the row its seat pool hands the engine. **Mutation caught:** AMD's
    /// single-holder rule (the frozen block 6 stays), a row sent at the engine's stride (no seat's row), a copy missed in an
    /// arena, or the table moved before the wait.
    #[test]
    fn the_shared_relocation_moves_a_seats_blocks_and_sends_its_row() {
        use tenta_pool_runtime::{Backing, BlockMove, Give, back_kv};
        let mut served = served_in_extents(None);
        assert_eq!(back_kv(&mut served, 10), Ok(Backing::Backed));
        served
            .seats
            .map_and_row(0, 6 * 16)
            .expect("seat 0's blocks");
        served
            .seats
            .map_and_row(1, 2 * 16)
            .expect("seat 1's blocks");
        assert_eq!(served.seats().blocks_of(1, 2).expect("seat 1"), vec![6, 7]);
        assert_eq!(served.seats.share(1, 1).expect("a prefix"), vec![6]);
        served.seats.release(0).expect("seat 0 released");
        let moved = served
            .relocate_over_jobs(Some(2), Give::None, &std::collections::BTreeSet::new())
            .expect("a relocation");
        assert_eq!((moved.relocated, moved.given), (2, 0));
        assert_eq!(
            moved.moves,
            vec![BlockMove { from: 6, to: 0 }, BlockMove { from: 7, to: 1 }]
        );
        assert_eq!(served.seats().blocks_of(1, 2).expect("seat 1"), vec![0, 1]);
        let arenas = arenas_of(&served);
        assert_eq!(arenas.quiesces, 3);
        assert_eq!(arenas.copies.len(), 2 * 2, "one copy a move in each arena");
        let (at, bytes) = arenas.rows.last().expect("seat 1's row sent");
        let (seat, row) =
            crate::engine::pool_device::engine_row_of(*at, bytes, 8).expect("a seat's row");
        assert_eq!(seat, 1);
        assert_eq!(row, served.seats().table_row(1).expect("seat 1's row"));
    }

    /// A served model of two seats of `window` blocks over a card of `card` blocks whose engine hands the shared pool
    /// manager scripted arenas in extents of 4 blocks (one attention layer, the scratch block's extent mapped at the cut,
    /// charged before the account), put under a budget of `p` bytes on `ledger`: `hold_under_budget` cuts the seat pool in
    /// those extents, nothing else backed. Its state pages are grants of the account of `page` bytes each (zero: none).
    fn served_on_one_budget(
        ledger: &tenta_cache::device_ledger::DeviceLedger,
        (card, window): (usize, usize),
        p: u64,
        page: u64,
    ) -> ServedModel<FakeEngine> {
        let mut served = served_with_blocks(2, card, 16, window);
        let block = served.seats().block_bytes();
        served.engine.pool_arenas = Some(pool_views::scripted::ScriptedArenas::new(
            1,
            4,
            card,
            block / 2,
            None,
        ));
        served.engine.ledger = Some(ledger.clone());
        served.engine.page_record_bytes = page;
        served.hold_under_budget(p, None).expect("a budget");
        served
    }

    /// **A pool with no pool device (an encoder's, allocated whole) is put under one budget by a block limit cut once from
    /// `P`** (the review High of A3: the encoders serve on the one budget with no extents): `P` of 5 blocks over a card of
    /// 12 seals, a promise of 5 blocks is granted and one of 6 refused, and nothing joins an account. **Mutation caught:**
    /// the refusal of a pool not in extents applied to it (the seal fails), or the limit skipped (6 granted).
    #[test]
    fn a_pool_with_no_pool_device_is_held_under_one_budget_by_its_block_limit() {
        let mut served = served_with_blocks(2, 12, 16, 12);
        let block = served.seats().block_bytes();
        served
            .hold_under_budget(5 * block, None)
            .expect("an encoder's budget");
        assert_eq!(served.seats().block_limit(), 5);
        assert!(!served.seats().in_extents());
        assert!(served.budget.as_ref().is_some_and(|b| b.account.is_none()));
        assert_eq!(served.reserve_seat(0, 6 * 16).expect("asked").granted, 0);
        assert_eq!(served.reserve_seat(0, 5 * 16).expect("asked").granted, 1);
    }

    /// **A pool under one byte budget whose engine hands a device in extents is cut in them, and a promise backs its blocks
    /// from `P`** (ADR-0069 N1, slice 2a; the block limit's twin is `a_one_budget_pool_refits_its_limit_at_every_page`'s
    /// road): at the cut nothing is backed (the table hands out no block) and the pool takes no host store; a promise of 6
    /// blocks maps extents 0 and 1 as grants of the account (8 blocks' bytes over both arenas) and is granted, the table
    /// handing out 8; what the ledger holds ahead is the promised seat's state page, not its blocks (backed already); a
    /// promise past the card's blocks backs to the pool's bound, is refused and answers less room than it asks.
    /// **Mutation caught:** the cut skipped (the limit is the budget's, 64), the promise not backed (granted 0 with nothing
    /// mapped), or the old block hold kept (the hold counts the unheld blocks past the frontier).
    #[test]
    fn a_pool_on_one_budget_is_cut_in_extents_and_a_promise_backs_its_blocks() {
        let ledger = tenta_cache::device_ledger::DeviceLedger::new();
        let block = served_with_blocks(2, 10, 16, 8).seats().block_bytes();
        let mut served = served_on_one_budget(&ledger, (10, 8), 64 * block, 0);
        let account = served.engine.account.clone().expect("the pool's account");
        assert!(served.seats().in_extents());
        assert_eq!(served.seats().block_limit(), 0, "nothing backed at the cut");
        assert_eq!(
            served.add_store(
                4,
                crate::plugin::seats::SpillRule {
                    keep: 2,
                    quantum: 2
                }
            ),
            Err(NvidiaRefusal::TooLarge),
            "a pool in extents takes no store"
        );
        assert_eq!(served.reserve_seat(0, 6 * 16).expect("asked").granted, 1);
        assert_eq!(arenas_of(&served).mapped_in_every_arena(), vec![0, 1, 2]);
        assert_eq!(served.seats().block_limit(), 8, "two extents of four");
        assert_eq!(
            account.own_mapped(),
            8 * block,
            "two extents in both arenas"
        );
        assert_eq!(
            account.held_ahead(),
            served.engine.state_page_bytes(),
            "the promised seat's page is held ahead, its blocks backed"
        );
        let answer = served.reserve_seat(1, 8 * 16).expect("asked");
        assert_eq!((answer.granted, answer.blocks_wanted), (0, 8));
        assert!(answer.blocks_available <= 4, "{answer:?}");
        assert_eq!(
            served.seats().block_limit(),
            10,
            "backed to the pool's bound"
        );
    }

    /// **A step on a pool in extents backs its blocks first, and one the budget cannot back is refused before anything
    /// moves** (ADR-0069 N1: `P` backed before any other room road): a budget of 4 blocks and two pages' bytes; seat 0's four
    /// prompt passes of a block each back extent 0 (the room past the records no promised seat wants); seat 1's block finds
    /// the budget's spare past no extent and is refused `BUSY` with the blocks' sentence, nothing mapped for it.
    /// **Mutation caught:** the step's backing skipped (seat 0's first pass is refused).
    #[test]
    fn a_step_on_one_budget_backs_its_blocks_first_and_a_budget_short_of_them_refuses_it() {
        let ledger = tenta_cache::device_ledger::DeviceLedger::new();
        let block = served_with_blocks(2, 10, 16, 8).seats().block_bytes();
        let pages = 2 * FakeEngine::default().state_page_bytes();
        let mut served = served_on_one_budget(&ledger, (10, 8), 4 * block + pages, 0);
        let row = served.row_bytes();
        let pass: Vec<u32> = (0..16).map(|token| token % 8).collect();
        for first in [0, 16, 32, 48] {
            served
                .execute_payload(true, &payload(0, first, &pass), row)
                .expect("a pass of seat 0");
        }
        assert_eq!(served.seats().held_blocks(0), 4);
        assert_eq!(served.seats().block_limit(), 4);
        assert_eq!(arenas_of(&served).mapped_in_every_arena(), vec![0, 2]);
        let refused = served.execute_payload(true, &payload(1, 0, &pass), row);
        assert!(
            matches!(refused, Err(NvidiaRefusal::PoolBlocksShort { .. })),
            "{refused:?}"
        );
        assert_eq!(served.seats().held_blocks(1), 0, "nothing mapped for it");
    }

    /// **A release beside another workspace of the card moves the held blocks down on the shared relocation road and gives
    /// the tail back** (ADR-0069 N1: the trim through `relocate_and_cut_moving` with NVIDIA's rule, the prefix handles
    /// renamed from its moves): seat 0 holds blocks 0-15 and seat 1 blocks 16-31, seat 1's 16 blocks published as a prefix
    /// (frozen, held by the handle too); seat 0's release moves 16-31 to 0-15, sends seat 1's row and gives extents 4 to 7
    /// back to the account; the handle names the moved blocks. **Mutation caught:** the moves not fed to the handles (the
    /// handle still names 16-31), the trim skipped beside another workspace (the extents stay charged), or AMD's
    /// single-holder rule (the shared blocks stay).
    #[test]
    fn a_release_beside_another_workspace_moves_the_held_blocks_down_and_gives_the_tail_back() {
        let ledger = tenta_cache::device_ledger::DeviceLedger::new();
        let block = served_with_blocks(2, 32, 16, 16).seats().block_bytes();
        let p = 64 * block;
        let mut served = served_on_one_budget(&ledger, (32, 16), p, 0);
        served
            .set_snapshot_budget(0, 128)
            .expect("a snapshot budget");
        let _other = ledger.account(p, 1).expect("another workspace of the card");
        let account = served.engine.account.clone().expect("the pool's account");
        let row = served.row_bytes();
        let prompt: Vec<u32> = (0..256).map(|token| token % 8).collect();
        for seat in 0..2 {
            served
                .execute_payload(true, &payload(seat, 0, &prompt), row)
                .expect("a prompt");
        }
        let high: Vec<u32> = (16..32).collect();
        assert_eq!(served.seats().blocks_of(1, 16).expect("seat 1"), high);
        let share = share_of(1, 7, 256, 5);
        assert_eq!(served.publish_prefix(&share), Ok(1));
        assert_eq!(account.own_mapped(), 32 * block);
        served.release_seat(0).expect("released");
        let low: Vec<u32> = (0..16).collect();
        assert_eq!(served.seats().blocks_of(1, 16).expect("seat 1"), low);
        assert_eq!(
            served
                .shares
                .image_parts(&share)
                .map(|(blocks, _)| blocks.to_vec()),
            Some(low),
            "the handle names the moved blocks"
        );
        let arenas = arenas_of(&served);
        assert_eq!(
            arenas.mapped_in_every_arena(),
            vec![0, 1, 2, 3, 8],
            "extents 4 to 7 given back"
        );
        let (at, bytes) = arenas.rows.last().expect("seat 1's row sent");
        let (seat, sent) =
            crate::engine::pool_device::engine_row_of(*at, bytes, 16).expect("a seat's row");
        assert_eq!((seat, sent), (1, served.seats().table_row(1).expect("row")));
        assert_eq!(account.own_mapped(), 16 * block);
    }

    /// **A state page short of room on a pool in extents takes it from the backed tail on the shared relocation road, held
    /// back while a verify waits for its commit** (ADR-0069 N1's compaction for a record): two extents backed under a budget
    /// of 8 blocks and half a page, seat 1's two blocks high (4 and 5) once seat 0's blocks went back; an acquire whose page
    /// lacks the account's room while seat 1's verify waits moves nothing, answers the state pages exhausted and records
    /// the wait's sentence; once the verify commits the acquire moves 4 and 5 to 0 and 1, gives extent 1 back and maps the
    /// page. **Mutation caught:** no hold-back (the blocks move under the verify), or the give-back for the page's bytes
    /// skipped (the page is refused with the extent backed).
    #[test]
    fn a_state_page_takes_its_room_from_the_backed_tail_and_waits_for_a_verify() {
        use crate::plugin::reason;
        struct Recording(u64);
        impl Drop for Recording {
            fn drop(&mut self) {
                reason::clear(self.0);
                reason::forget_current();
            }
        }
        let ledger = tenta_cache::device_ledger::DeviceLedger::new();
        let block = served_with_blocks(2, 10, 16, 8).seats().block_bytes();
        let page = FakeEngine::default().state_page_bytes();
        let mut served = served_on_one_budget(&ledger, (10, 8), 8 * block + page / 2, page);
        assert_eq!(
            tenta_pool_runtime::back_kv(&mut served, 8),
            Ok(tenta_pool_runtime::Backing::Backed)
        );
        served
            .seats
            .map_and_row(0, 4 * 16)
            .expect("seat 0's blocks");
        served
            .seats
            .map_and_row(1, 2 * 16)
            .expect("seat 1's blocks");
        served.seats.release(0).expect("seat 0's blocks back");
        assert_eq!(served.seats().blocks_of(1, 2).expect("seat 1"), vec![4, 5]);
        let device = Recording(0x7208);
        reason::set_current(device.0);
        reason::clear(device.0);
        served.pending.insert(1, (2 * 16, 1, 0));
        let answer = served.acquire_seat().expect("asked");
        assert_eq!(answer.exhausted, SeatAcquireRepr::EXHAUSTED_STATE_PAGES);
        assert_eq!(
            reason::last(device.0).text(),
            Some("a step is in flight: a-verify-waits-for-its-commit")
        );
        assert_eq!(served.seats().blocks_of(1, 2).expect("seat 1"), vec![4, 5]);
        served.pending.clear();
        let answer = served.acquire_seat().expect("asked");
        assert_eq!(
            (answer.seat, answer.exhausted),
            (0, SeatAcquireRepr::EXHAUSTED_NONE)
        );
        assert_eq!(served.seats().blocks_of(1, 2).expect("seat 1"), vec![0, 1]);
        assert_eq!(arenas_of(&served).mapped_in_every_arena(), vec![0, 2]);
    }

    /// **A drafter ring's room on a pool in extents is given back by the shared `give_back_kv_for`, and a take with no room
    /// takes no ring** (ADR-0069 N1's ring room; the block limit's twin is
    /// `a_rings_room_is_made_on_the_hosts_road_before_the_take_and_the_pass`): a card of 8 blocks (the scratch block's extent
    /// its own), two extents backed under a budget of 12 blocks, a ring of 5 blocks' bytes; seat 0 opening with 2 blocks
    /// takes its ring ahead: the 4 blocks the budget leaves short of it, extent 1 (no block held in or promised from it) is
    /// given back and the ring is a grant of the account; seat 1 opening finds no extent it may give (the promises reach
    /// extent 0) and takes no ring, its promise granted. **Mutation caught:** the give-back skipped (seat 0 takes no ring),
    /// or a take that checks no room (seat 1 takes one past the budget).
    #[test]
    fn a_rings_room_on_extents_is_given_back_by_the_shared_road_and_a_take_checks_it() {
        let ledger = tenta_cache::device_ledger::DeviceLedger::new();
        let block = served_with_blocks(2, 8, 16, 8).seats().block_bytes();
        let mut served = served_on_one_budget(&ledger, (8, 8), 12 * block, 0);
        served.engine.ring_room = true;
        served.engine.drafter_ring_bytes = 5 * block;
        served.engine.drafter_pool_rings = 2;
        let account = served.engine.account.clone().expect("the pool's account");
        assert_eq!(
            tenta_pool_runtime::back_kv(&mut served, 8),
            Ok(tenta_pool_runtime::Backing::Backed)
        );
        assert_eq!(account.own_mapped(), 8 * block);
        assert_eq!(served.reserve_seat(0, 2 * 16).expect("asked").granted, 1);
        assert_eq!(served.engine.drafter_ring_holders, vec![0], "held ahead");
        assert_eq!(arenas_of(&served).mapped_in_every_arena(), vec![0, 2]);
        assert_eq!(served.seats().block_limit(), 4);
        assert_eq!(account.own_mapped(), 4 * block + 5 * block);
        assert_eq!(served.reserve_seat(1, 2 * 16).expect("asked").granted, 1);
        assert_eq!(
            served.engine.drafter_ring_holders,
            vec![0],
            "no room, no ring"
        );
        assert_eq!(account.own_mapped(), 4 * block + 5 * block);
    }

    /// A served model of `seats` seats of `window` blocks over a card of `card` blocks whose engine hands scripted arenas in
    /// extents of 4 blocks with a host store of `slots` slots past the card (the store's rule `rule`), the store given
    /// before the pool is put under a budget of `p` bytes on `ledger`: the pool is cut in extents and spills through the
    /// shared room road. A streaming ring is one block's bytes, a grant of the account.
    fn served_with_store_on_one_budget(
        ledger: &tenta_cache::device_ledger::DeviceLedger,
        (seats, card, window): (usize, usize, usize),
        p: u64,
        (slots, rule): (usize, crate::plugin::seats::SpillRule),
    ) -> ServedModel<FakeEngine> {
        let mut served = served_with_blocks(seats, card, 16, window);
        let block = served.seats().block_bytes();
        served.engine.pool_arenas = Some(
            pool_views::scripted::ScriptedArenas::new(1, 4, card, block / 2, None).with_store(
                u32::try_from(card).expect("a card"),
                u32::try_from(slots).expect("a store"),
            ),
        );
        served.engine.ledger = Some(ledger.clone());
        served.engine.ring_bytes = block;
        served.add_store(slots, rule).expect("a store");
        served.hold_under_budget(p, None).expect("a budget");
        served
    }

    /// `positions` tokens of a prompt.
    fn tokens(positions: usize) -> Vec<u32> {
        (0..positions).map(|token| (token % 8) as u32).collect()
    }

    /// **A step past the card backs `P` first, then spills in the one spill order with the shared road's amounts** (ADR-0069
    /// N1: `SeatPool::card_room_for` over one card's device, AMD's rulings: `P` backed first; ADR-0069 §3's order; the asker
    /// at least a quantum, another seat exactly the shortfall). Three seats of 8 blocks over a card of 12, `P` of 8 blocks
    /// beside a ring and the seats' state pages (short of a third extent), a store of 12 slots (keep 2, quantum 2): seats 0 and 1's prompts of 4 blocks back an extent each (nothing
    /// spilled, the ring priced at seat 1's promise and made at the first step that spills); seat 0's next 2 blocks find
    /// `P` spent and spill its own two oldest into the store (its row names store ids, seat 1's blocks stay, the copies run on the device); with seats 0 and 1 idle,
    /// seat 2's block spills exactly one block of seat 1 (the least recently mapped idle seat), seat 0's untouched; with
    /// seat 0 live again and seat 1 pinned, seat 2's next block spills its own, never the pinned seat's. **Mutation
    /// caught:** the spill before the backing (seat 0's first prompt spills), the old quantum over the walk (seat 1 gives
    /// two), the asker before the idle seats (seat 2 has nothing of its own and seat 0, live, gives), or the pin ignored.
    #[test]
    fn a_step_past_the_card_backs_p_first_then_spills_in_the_one_order() {
        let ledger = tenta_cache::device_ledger::DeviceLedger::new();
        let block = served_with_blocks(3, 12, 16, 8).seats().block_bytes();
        let rule = crate::plugin::seats::SpillRule {
            keep: 2,
            quantum: 2,
        };
        let mut served =
            served_with_store_on_one_budget(&ledger, (3, 12, 8), 10 * block, (12, rule));
        assert!(served.seats().in_extents() && served.seats().card_spills());
        let row = served.row_bytes();
        for seat in 0..2_u32 {
            assert_eq!(served.reserve_seat(seat, 8 * 16).expect("asked").granted, 1);
            served
                .execute_payload(true, &payload(seat, 0, &tokens(64)), row)
                .expect("a prompt");
        }
        assert!(
            served.engine.rings_made == 0 && served.rings_priced > 0,
            "the ring priced at the promise, not made"
        );
        assert_eq!(
            served.seats().store_extent(),
            0,
            "P backed, nothing spilled"
        );
        assert_eq!(served.seats().block_limit(), 8);
        let seat1 = served.seats().blocks_of(1, 4).expect("seat 1");
        let copies = arenas_of(&served).copies.len();
        served
            .execute_payload(true, &payload(0, 64, &tokens(32)), row)
            .expect("seat 0 grows past the card");
        assert!(
            served.engine.rings_made > 0,
            "the ring made at the first step that spills"
        );
        let seat0 = served.seats().blocks_of(0, 6).expect("seat 0");
        assert!(
            seat0[..2].iter().all(|id| *id >= 12) && seat0[2..].iter().all(|id| *id < 12),
            "its own two oldest in the store: {seat0:?}"
        );
        assert_eq!(served.seats().blocks_of(1, 4).expect("seat 1"), seat1);
        assert!(
            arenas_of(&served).copies.len() > copies,
            "copied on the device"
        );
        for seat in 0..2 {
            assert_eq!(served.reserve_seat(seat, 0).expect("given back").granted, 1);
        }
        assert_eq!(served.reserve_seat(2, 8 * 16).expect("asked").granted, 1);
        served
            .execute_payload(true, &payload(2, 0, &tokens(16)), row)
            .expect("seat 2's block");
        let moved = served.seats().blocks_of(1, 4).expect("seat 1");
        assert!(
            moved[0] >= 12 && moved[1..] == seat1[1..],
            "exactly one block of the least recent idle seat: {moved:?}"
        );
        assert_eq!(served.seats().blocks_of(0, 6).expect("seat 0"), seat0);
        assert_eq!(served.reserve_seat(0, 8 * 16).expect("asked").granted, 1);
        served.pin_seat(1, true).expect("pinned");
        served
            .execute_payload(true, &payload(2, 16, &tokens(16)), row)
            .expect("seat 2 grows");
        assert_eq!(
            served.seats().blocks_of(1, 4).expect("seat 1"),
            moved,
            "the pinned seat kept its blocks"
        );
        assert_eq!(served.seats().blocks_of(0, 6).expect("seat 0"), seat0);
        assert!(
            served.seats().blocks_of(2, 2).expect("seat 2")[0] >= 12,
            "the asking seat's own"
        );
    }

    /// **A seat that rewinds into a block below the card has it filled back before its step, and a restart at zero cuts its
    /// blocks below the card** (ADR-0069's amendment of 2026-11-25, decision 2: the room road asks the shared write word
    /// after the rise). Seats of a pool that rewinds over a card of 12 blocks and a store of 12 slots: seat 0's prompt of 4
    /// blocks and its growth past `P` spill its two oldest into the store; cut to 24 positions (inside its second block,
    /// in the store), its step at 24 finds that block back on the card, the positions before 24 copied up with it, and its
    /// first block still in the store (the step only reads it); a restart at zero then cuts every block below the card
    /// and writes card blocks alone.
    ///
    /// **Mutation caught:** the write word left unasked (the step at 24 writes through a row naming a store slot).
    #[test]
    fn a_rewinding_seat_cut_inside_a_spilled_block_has_it_filled_back_before_its_step() {
        let ledger = tenta_cache::device_ledger::DeviceLedger::new();
        let block = served_with_blocks(3, 12, 16, 8).seats().block_bytes();
        let rule = crate::plugin::seats::SpillRule {
            keep: 2,
            quantum: 2,
        };
        let mut served =
            served_with_store_on_one_budget(&ledger, (3, 12, 8), 10 * block, (12, rule));
        served.engine.rewinds = true;
        served.seats.set_rewinds(true);
        // a seat that rewinds keeps no state of its own past its blocks: the fake's history follows each cut
        let cut_history = |served: &ServedModel<FakeEngine>, positions: usize| {
            served.engine.history.borrow_mut()[0].truncate(positions);
        };
        let row = served.row_bytes();
        for seat in 0..2_u32 {
            assert_eq!(served.reserve_seat(seat, 8 * 16).expect("asked").granted, 1);
            served
                .execute_payload(true, &payload(seat, 0, &tokens(64)), row)
                .expect("a prompt");
        }
        served
            .execute_payload(true, &payload(0, 64, &tokens(32)), row)
            .expect("seat 0 grows past the card");
        let spilled = served.seats().blocks_of(0, 6).expect("seat 0");
        assert!(
            spilled[..2].iter().all(|id| *id >= 12),
            "its two oldest in the store: {spilled:?}"
        );
        served
            .truncate_seat(0, 24)
            .expect("cut inside its second block");
        cut_history(&served, 24);
        let copies = arenas_of(&served).copies.len();
        served
            .execute_payload(true, &payload(0, 24, &tokens(8)), row)
            .expect("the step at 24");
        let filled = served.seats().blocks_of(0, 2).expect("seat 0");
        assert_eq!(
            filled[0], spilled[0],
            "the block before the base stays in the store"
        );
        assert!(
            filled[1] < 12,
            "the block the base lies inside is the card's: {filled:?}"
        );
        // the fill: the store slot the block left for copied onto its card block, every arena's bytes of it
        let fill = arenas_of(&served).copies[copies..]
            .iter()
            .filter(|copy| {
                matches!(copy.src, tenta_pool_runtime::Loc::Block { block, .. } if block == spilled[1])
                    && matches!(copy.dst, tenta_pool_runtime::Loc::Block { block, .. } if block == filled[1])
            })
            .count();
        assert!(
            fill > 0,
            "the positions before the base copied up with their block"
        );
        cut_history(&served, 0);
        served
            .execute_payload(true, &payload(0, 0, &tokens(32)), row)
            .expect("a restart at zero");
        let restarted = served.seats().blocks_of(0, 2).expect("seat 0");
        assert!(
            restarted.iter().all(|id| *id < 12),
            "a restart writes card blocks alone: {restarted:?}"
        );
    }

    /// **A step the card and its store cannot hold is refused before the pass with the shared sentence** (ADR-0069 N1, AMD's
    /// ruling: one step-road shortfall sentence, `pool_room_short ... bytes_short=`, `BUSY` with the memory code): seat 0
    /// holds the card's 8 blocks, published as a prefix (frozen, no spill moves them), and `P` backs no more; seat 1's first
    /// block is refused `PoolShort` naming the extent's bytes that would back it, with nothing mapped or run for it, never a
    /// `busy-after-effect`. **Mutation caught:** the room left to the pass (the refusal comes out of the step as
    /// `busy-after-effect=busy`), or the old blocks' sentence.
    #[test]
    fn a_step_the_card_and_its_store_cannot_hold_is_refused_before_the_pass() {
        let ledger = tenta_cache::device_ledger::DeviceLedger::new();
        let block = served_with_blocks(2, 8, 16, 8).seats().block_bytes();
        let rule = crate::plugin::seats::SpillRule {
            keep: 2,
            quantum: 1,
        };
        let mut served =
            served_with_store_on_one_budget(&ledger, (2, 8, 8), 8 * block + block, (4, rule));
        let row = served.row_bytes();
        assert_eq!(served.reserve_seat(0, 8 * 16).expect("asked").granted, 1);
        served
            .execute_payload(true, &payload(0, 0, &tokens(128)), row)
            .expect("seat 0's prompt");
        served.seats.share(0, 8).expect("a prefix");
        let refused = served.execute_payload(true, &payload(1, 0, &tokens(16)), row);
        // a shortfall is named in the budget's whole extents (4 blocks)
        let expected = format!(
            "pool_room_short: seat 1's step needs 1 blocks and the card and its store give 0 now landing=0 \
             bytes_short={}",
            4 * block
        );
        assert_eq!(
            refused,
            Err(NvidiaRefusal::PoolShort {
                sentence: expected,
                bytes_short: Some(4 * block)
            })
        );
        assert_eq!(
            refused.map_err(|refusal| refusal.status()),
            Err(Status::BUSY)
        );
        assert_eq!(
            (served.seats().held(1), served.seats().held_blocks(1)),
            (0, 0)
        );
        assert_eq!(served.seats().store_extent(), 0, "nothing spilled");
    }

    /// **A new live seat is promised only while every live seat's keep tail fits what the card can give** (the shared
    /// `SeatPool::store_promise_shortfall`, AMD's `reserve_sequence`): a card of 4 blocks all backed by `P` (beside a
    /// streaming ring and the seats' state pages, short of a second extent), seats 0 and 1
    /// each holding its keep tail of 2 blocks; seat 2's promise finds no free block, nothing below a tail to spill and no
    /// budget to back, and is answered its tail's 2 blocks against no room, nothing promised; once seat 1 is released the
    /// same promise is granted. **Mutation caught:** the keep rule skipped (seat 2 granted at once).
    #[test]
    fn a_new_live_seat_is_promised_only_while_every_keep_tail_fits_the_card() {
        let ledger = tenta_cache::device_ledger::DeviceLedger::new();
        let block = served_with_blocks(3, 4, 16, 8).seats().block_bytes();
        let rule = crate::plugin::seats::SpillRule {
            keep: 2,
            quantum: 1,
        };
        let mut served = served_with_store_on_one_budget(&ledger, (3, 4, 8), 6 * block, (16, rule));
        let row = served.row_bytes();
        for seat in 0..2_u32 {
            assert_eq!(served.reserve_seat(seat, 4 * 16).expect("asked").granted, 1);
            served
                .execute_payload(true, &payload(seat, 0, &tokens(32)), row)
                .expect("a prompt");
        }
        let answer = served.reserve_seat(2, 4 * 16).expect("asked");
        assert_eq!(
            (
                answer.granted,
                answer.blocks_wanted,
                answer.blocks_available
            ),
            (0, 2, 0)
        );
        assert_eq!(served.seats().promised_blocks(2), 0, "nothing promised");
        served.release_seat(1).expect("released");
        assert_eq!(served.reserve_seat(2, 4 * 16).expect("asked").granted, 1);
    }

    /// **The streaming rings on a pool in extents are a grant of the account, their room given back from the backed tail**
    /// (ADR-0069 N1, the rings' own road until the R step): a card of 12 blocks all backed by `P` (a block's bytes left
    /// beside them for the seats' state pages; seat 1's 4 blocks held in
    /// the top extent, seat 0's 8 released); seat 2's promise puts the promises past the card, so rings of 2 blocks are
    /// priced: the budget's free bytes do not hold them, so seat 1's blocks move below the extent and the top extent is
    /// given back, and the rings' bytes are held beside the two extents left; seat 2's streamed prompt makes them, a
    /// grant of the account. **Mutation caught:** the rings uncharged (the account holds the extents alone), or their room
    /// not given back (the promise answers the rings' shortfall).
    #[test]
    fn the_streaming_rings_on_extents_are_a_grant_and_take_their_room_from_the_backed_tail() {
        let ledger = tenta_cache::device_ledger::DeviceLedger::new();
        let block = served_with_blocks(3, 12, 16, 8).seats().block_bytes();
        let rule = crate::plugin::seats::SpillRule {
            keep: 2,
            quantum: 1,
        };
        let mut served =
            served_with_store_on_one_budget(&ledger, (3, 12, 8), 13 * block, (12, rule));
        served.engine.ring_bytes = 2 * block;
        let account = served.engine.account.clone().expect("the pool's account");
        let row = served.row_bytes();
        assert_eq!(served.reserve_seat(0, 8 * 16).expect("asked").granted, 1);
        served
            .execute_payload(true, &payload(0, 0, &tokens(128)), row)
            .expect("seat 0's prompt");
        assert_eq!(served.reserve_seat(1, 4 * 16).expect("asked").granted, 1);
        served
            .execute_payload(true, &payload(1, 0, &tokens(64)), row)
            .expect("seat 1's prompt");
        assert_eq!(
            served.seats().blocks_of(1, 4).expect("seat 1"),
            vec![8, 9, 10, 11]
        );
        assert_eq!(account.own_mapped(), 12 * block);
        assert_eq!(
            served.engine.rings_made, 0,
            "no ring before the promises pass the card"
        );
        served.release_seat(0).expect("released");
        assert_eq!(served.reserve_seat(1, 8 * 16).expect("asked").granted, 1);
        assert_eq!(served.reserve_seat(2, 8 * 16).expect("asked").granted, 1);
        assert_eq!(
            (served.engine.rings_made, served.rings_priced),
            (0, 2 * block),
            "the rings priced, not made"
        );
        assert_eq!(
            served.seats().blocks_of(1, 4).expect("seat 1"),
            vec![0, 1, 2, 3],
            "moved below the extent given back"
        );
        assert_eq!(arenas_of(&served).mapped_in_every_arena(), vec![0, 1, 3]);
        assert_eq!(
            account.own_mapped(),
            8 * block,
            "two extents, the rings' bytes held for their price"
        );
        for first in [0, 64] {
            served
                .execute_payload(true, &payload(2, first, &tokens(64)), row)
                .expect("seat 2's prompt");
        }
        assert!(served.seats().store_extent() > 0, "seat 2 streams");
        assert_eq!(
            (served.engine.rings_made, account.own_mapped()),
            (2 * block, 8 * block + 2 * block),
            "the rings made at the streamed step, charged to the account beside the two extents"
        );
    }

    /// **A promise's priced rings are held from the blocks another seat backs, and its first streamed step makes them and
    /// is admitted** (ADR-0055: a promised request is never refused at a step for room it was promised): two seats of 8
    /// blocks over a card of 12, `P` of 13 blocks, rings of 2 blocks, a store of 12 slots (keep 2, quantum 1); seat 0 is
    /// promised 8 blocks and writes 4, seat 1's promise of 8 puts the promises past the card, so its rings are priced and
    /// none made; seat 0 then grows to its 8 blocks and stays live, the budget still holding the price free; seat 1's
    /// prompt of 4 blocks spills, makes the rings and is admitted. **Mutation caught:** the price left out of the records
    /// the promises still want (the blocks take the price's bytes and seat 1 never streams).
    #[test]
    fn a_priced_ring_is_held_from_another_seats_blocks_and_made_at_the_first_streamed_step() {
        let ledger = tenta_cache::device_ledger::DeviceLedger::new();
        let block = served_with_blocks(2, 12, 16, 8).seats().block_bytes();
        let rule = crate::plugin::seats::SpillRule {
            keep: 2,
            quantum: 1,
        };
        let mut served =
            served_with_store_on_one_budget(&ledger, (2, 12, 8), 13 * block, (12, rule));
        served.engine.ring_bytes = 2 * block;
        let account = served.engine.account.clone().expect("the pool's account");
        let row = served.row_bytes();
        assert_eq!(served.reserve_seat(0, 8 * 16).expect("asked").granted, 1);
        served
            .execute_payload(true, &payload(0, 0, &tokens(64)), row)
            .expect("seat 0's first blocks");
        assert_eq!(served.reserve_seat(1, 8 * 16).expect("asked").granted, 1);
        assert_eq!(
            (served.engine.rings_made, served.rings_priced),
            (0, 2 * block),
            "the rings priced at the promise, none made"
        );
        served
            .execute_payload(true, &payload(0, 64, &tokens(64)), row)
            .expect("seat 0 grows to its promise");
        assert!(
            tenta_pool_runtime::budget_free(Some(&account)) >= 2 * block,
            "the price's bytes stay free beside seat 0's blocks: {} free",
            tenta_pool_runtime::budget_free(Some(&account))
        );
        served
            .execute_payload(true, &payload(1, 0, &tokens(64)), row)
            .expect("seat 1's first streamed step is admitted");
        assert!(served.seats().store_extent() > 0, "seat 1 streams");
        assert_eq!(
            (served.engine.rings_made, served.rings_priced),
            (2 * block, 0),
            "the rings made at the first streamed step"
        );
    }

    /// **A promise short of the card and its store backs only past the records the promised seats still want** (the
    /// price of rings not yet made among them): four seats of 8 blocks over a card of 12, `P` of 13 blocks, rings of 2
    /// blocks, a store of 12 slots (keep 2, quantum 1); seats 0, 1 and 2 are promised 4, 8 and 8 blocks (the promises past
    /// the card, the rings priced), then seat 3's promise of 4 finds the card short and backs: the budget still holds the
    /// price and the pages beside the blocks backed, and seat 2's prompt of 8 blocks, streamed, makes its rings and is
    /// admitted. **Mutation caught:** the plain `back_kv` in `reserve_in_extents` (seat 3's backing takes the price and seat
    /// 2's streamed step answers `records-short need=ring`).
    #[test]
    fn a_promise_short_of_the_card_backs_only_past_a_priced_ring() {
        let ledger = tenta_cache::device_ledger::DeviceLedger::new();
        let block = served_with_blocks(4, 12, 16, 8).seats().block_bytes();
        let rule = crate::plugin::seats::SpillRule {
            keep: 2,
            quantum: 1,
        };
        let mut served =
            served_with_store_on_one_budget(&ledger, (4, 12, 8), 13 * block, (12, rule));
        served.engine.ring_bytes = 2 * block;
        let account = served.engine.account.clone().expect("the pool's account");
        let row = served.row_bytes();
        for (seat, blocks) in [(0, 4), (1, 8), (2, 8)] {
            assert_eq!(
                served
                    .reserve_seat(seat, blocks * 16)
                    .expect("asked")
                    .granted,
                1
            );
        }
        assert_eq!(served.rings_priced, 2 * block, "the rings priced");
        let _ = served.reserve_seat(3, 4 * 16).expect("asked");
        let wanted = tenta_pool_runtime::RecordDemand::records_still_wanted(&served, None, false);
        assert!(
            tenta_pool_runtime::budget_free(Some(&account)) >= wanted,
            "the backing left the records wanted free: {} free, {wanted} wanted",
            tenta_pool_runtime::budget_free(Some(&account))
        );
        served
            .execute_payload(true, &payload(0, 0, &tokens(64)), row)
            .expect("seat 0's prompt");
        for first in [0, 64] {
            served
                .execute_payload(true, &payload(2, first, &tokens(64)), row)
                .expect("seat 2's streamed prompt is admitted");
        }
        assert_eq!(served.engine.rings_made, 2 * block, "the rings made");
    }

    /// **Beside the host store a promise past the card is short of its rings alone, so giving the cached prefixes makes it
    /// good** (the 3090's served dense cell of 2026-11-26), on the dense engine's arm and the hybrid's alike: a card of 32
    /// blocks, `P` of 33 blocks, a store of 64 slots (keep 2, quantum 1), rings of 20 blocks; seat 0's prompt of 16 blocks
    /// is published and its seat released, so 16 blocks are the cache's alone. Seat 1's promise of 48 blocks streams, finds
    /// its rings short beside them and is answered `records-short bytes=<N> need=ring` with no block of its own short
    /// (`blocks_wanted == blocks_available`: the host's gap is the record's, given once a record) and `N` within the cache's
    /// 16 blocks; the prefix given back, the same promise is granted. Where the cache cannot cover the rings beside a live
    /// seat (rings of 30 blocks, seat 2 holding its 12 blocks, 16 blocks cached), the blocks' sentence stands, a gap past the
    /// cache, so the host gives nothing and waits on the live seat's drain, and the capacity is still the card's and the
    /// store's: nothing is told it never fits. An ask past the card and the store's free slots (seat 2 having spilled into a
    /// store of 24) is answered the blocks' sentence, the table refusing it before the rings are asked. **Mutation caught:** the old answer (the rings' sentence only for an
    /// ask the card holds), or the ask's growth against the card's room beside the rings' record.
    #[test]
    fn a_promise_past_the_card_beside_the_store_is_short_of_its_rings_alone() {
        use crate::plugin::reason;
        struct Recording(u64);
        impl Drop for Recording {
            fn drop(&mut self) {
                reason::clear(self.0);
                reason::forget_current();
            }
        }
        let rule = crate::plugin::seats::SpillRule {
            keep: 2,
            quantum: 1,
        };
        for rewinds in [true, false] {
            let ledger = tenta_cache::device_ledger::DeviceLedger::new();
            let block = served_with_blocks(3, 32, 16, 64).seats().block_bytes();
            let mut served =
                served_with_store_on_one_budget(&ledger, (3, 32, 64), 33 * block, (64, rule));
            served.engine.rewinds = rewinds;
            served.engine.ring_bytes = 20 * block;
            served
                .set_snapshot_budget(0, 128)
                .expect("a snapshot budget");
            let row = served.row_bytes();
            assert_eq!(served.reserve_seat(0, 16 * 16).expect("asked").granted, 1);
            served
                .execute_payload(true, &payload(0, 0, &tokens(256)), row)
                .expect("seat 0's prompt");
            let share = share_of(0, 7, 256, 5);
            assert_eq!(served.publish_prefix(&share), Ok(1), "rewinds={rewinds}");
            served.release_seat(0).expect("released");
            assert_eq!(served.seats().cached_only(), 16, "rewinds={rewinds}");
            let device = Recording(0x7650 + u64::from(rewinds));
            reason::set_current(device.0);
            reason::clear(device.0);
            let answer = served.reserve_seat(1, 48 * 16).expect("asked");
            let record = reason::last(device.0);
            let text = record.text().unwrap_or_default().to_owned();
            let bytes: u64 = text
                .strip_prefix("records-short bytes=")
                .and_then(|rest| rest.strip_suffix(" need=ring"))
                .and_then(|bytes| bytes.parse().ok())
                .unwrap_or_else(|| {
                    panic!("rewinds={rewinds}: the rings' sentence, not {text:?} ({answer:?})")
                });
            assert_eq!(answer.granted, 0, "rewinds={rewinds}");
            assert_eq!(
                answer.blocks_wanted, answer.blocks_available,
                "rewinds={rewinds}: no block of the ask's own short ({answer:?})"
            );
            assert!(
                bytes > 0 && bytes.div_ceil(block) <= 16,
                "rewinds={rewinds}: the cache's give closes the rings' {bytes} bytes"
            );
            served.drop_prefix(&share).expect("the prefix given back");
            assert_eq!(
                served.reserve_seat(1, 48 * 16).expect("asked").granted,
                1,
                "rewinds={rewinds}: granted once the cache gave"
            );
            served.release_seat(1).expect("released");

            let ledger = tenta_cache::device_ledger::DeviceLedger::new();
            let mut served =
                served_with_store_on_one_budget(&ledger, (3, 32, 64), 33 * block, (64, rule));
            served.engine.rewinds = rewinds;
            served.engine.ring_bytes = 30 * block;
            served
                .set_snapshot_budget(0, 128)
                .expect("a snapshot budget");
            assert_eq!(served.reserve_seat(0, 16 * 16).expect("asked").granted, 1);
            served
                .execute_payload(true, &payload(0, 0, &tokens(256)), row)
                .expect("seat 0's prompt");
            let share = share_of(0, 7, 256, 5);
            assert_eq!(served.publish_prefix(&share), Ok(1), "rewinds={rewinds}");
            served.release_seat(0).expect("released");
            assert_eq!(served.reserve_seat(2, 12 * 16).expect("asked").granted, 1);
            served
                .execute_payload(true, &payload(2, 0, &tokens(192)), row)
                .expect("seat 2's prompt");
            reason::clear(device.0);
            let answer = served.reserve_seat(1, 48 * 16).expect("asked");
            let text = reason::last(device.0).text().unwrap_or_default().to_owned();
            assert_eq!(answer.granted, 0, "rewinds={rewinds}");
            assert!(
                text.starts_with("the card has no room for it: bytes_short="),
                "rewinds={rewinds}: the blocks' sentence, not {text:?}"
            );
            assert!(
                answer.blocks_wanted - answer.blocks_available
                    > served.seats().cached_only() as u64,
                "rewinds={rewinds}: no give of the cache closes it ({answer:?})"
            );
            let policy = WorkspacePolicyRepr {
                struct_size: std::mem::size_of::<WorkspacePolicyRepr>(),
                pool_kind: WorkspacePolicyRepr::POOL_POSITIONS,
                pool_reserved: 0,
                pool_value: 1024,
                weights_on_card_kind: 0,
                weights_on_card_value: 0,
                kv_in_host: 0,
                seats: 3,
                seats_reserved: 0,
                selected_context: 1024,
                prefill_chunk_tokens: 16,
            };
            let (capacity, _) = served.seat_capacity(1, &policy).expect("the capacity");
            assert_eq!(
                capacity.pool_blocks,
                32 + 64,
                "rewinds={rewinds}: the card and the store"
            );

            let ledger = tenta_cache::device_ledger::DeviceLedger::new();
            let mut served =
                served_with_store_on_one_budget(&ledger, (3, 32, 64), 33 * block, (24, rule));
            served.engine.rewinds = rewinds;
            served.engine.ring_bytes = block;
            served
                .set_snapshot_budget(0, 128)
                .expect("a snapshot budget");
            assert_eq!(served.reserve_seat(0, 16 * 16).expect("asked").granted, 1);
            served
                .execute_payload(true, &payload(0, 0, &tokens(256)), row)
                .expect("seat 0's prompt");
            let share = share_of(0, 7, 256, 5);
            assert_eq!(served.publish_prefix(&share), Ok(1), "rewinds={rewinds}");
            served.release_seat(0).expect("released");
            assert_eq!(served.reserve_seat(2, 24 * 16).expect("asked").granted, 1);
            for first in (0..384).step_by(64) {
                served
                    .execute_payload(true, &payload(2, first, &tokens(64)), row)
                    .expect("seat 2's prompt");
            }
            let in_store = 24 - served.seats().store_free();
            assert!(in_store > 0, "rewinds={rewinds}: seat 2 spilled");
            served.engine.ring_bytes = 20 * block;
            reason::clear(device.0);
            let ask = 32 + served.seats().store_free() + 1
                - (served.seats().held_anywhere() - served.seats().cached_only());
            let answer = served.reserve_seat(1, (ask * 16) as u64).expect("asked");
            let text = reason::last(device.0).text().unwrap_or_default().to_owned();
            assert_eq!(answer.granted, 0, "rewinds={rewinds}");
            assert!(
                text.starts_with("the card has no room for it: bytes_short="),
                "rewinds={rewinds}: past the card and the store's {} free slots, the blocks' sentence, not {text:?} \
                 ({answer:?})",
                served.seats().store_free()
            );
        }
    }

    /// **Rings made smaller back their bytes only past the records the promised seats still want**: three seats of 8
    /// blocks over a card of 12, `P` of 15 blocks, a store of 12 slots (keep 2, quantum 1), rings of half a block a
    /// streamed block and state pages of a block; seats 0 and 1 are promised 8 blocks each and stream (their rings made,
    /// their pages mapped), seat 2 is promised 2 blocks and holds no page yet; the rings then no longer carry the longest
    /// row and are made again at a quarter of the bytes: the bytes given back leave seat 2's page free, and seat 2's
    /// first step maps it and is admitted. **Mutation caught:** the plain `back_kv` after the shrink (an extent backed over
    /// seat 2's page; its first step answers `records-short need=state`).
    #[test]
    fn rings_made_smaller_back_only_past_the_records_promised_seats_still_want() {
        let ledger = tenta_cache::device_ledger::DeviceLedger::new();
        let block = served_with_blocks(3, 12, 16, 8).seats().block_bytes();
        let rule = crate::plugin::seats::SpillRule {
            keep: 2,
            quantum: 1,
        };
        let mut served =
            served_with_store_on_one_budget(&ledger, (3, 12, 8), 15 * block, (12, rule));
        served.engine.ring_bytes = 0;
        served.engine.ring_slot_bytes = block / 2;
        served.engine.page_record_bytes = block;
        let account = served.engine.account.clone().expect("the pool's account");
        let row = served.row_bytes();
        for seat in 0..2 {
            assert_eq!(served.reserve_seat(seat, 8 * 16).expect("asked").granted, 1);
        }
        for (seat, first) in [(0, 0), (1, 0), (0, 64)] {
            served
                .execute_payload(true, &payload(seat, first, &tokens(64)), row)
                .expect("a prompt chunk");
        }
        let made = served.engine.rings_made;
        assert!(made > 0, "the rings made");
        assert_eq!(served.reserve_seat(2, 2 * 16).expect("asked").granted, 1);
        served.engine.ring_slot_bytes = block / 8;
        served.engine.rings_outgrown = true;
        served
            .execute_payload(true, &payload(1, 64, &tokens(64)), row)
            .expect("seat 1's step makes the rings again");
        assert!(served.engine.rings_made < made, "the rings made smaller");
        let wanted = tenta_pool_runtime::RecordDemand::records_still_wanted(&served, None, false);
        assert!(
            tenta_pool_runtime::budget_free(Some(&account)) >= wanted,
            "the bytes given back left seat 2's page free: {} free, {wanted} wanted",
            tenta_pool_runtime::budget_free(Some(&account))
        );
        served
            .execute_payload(true, &payload(2, 0, &tokens(32)), row)
            .expect("seat 2's first step maps its page");
    }

    /// Two live seats of 16 blocks over a card of 12, `P` of `p_blocks` blocks, rings of half a block a streamed block, a
    /// store of 32 slots (keep 2, quantum 1): both promised 8 blocks, seat 0 writes 8 and seat 1 4, seat 0's second chunk
    /// spills and makes the rings. Answers the served model and the bytes of the rings made.
    fn two_streaming_seats(
        ledger: &tenta_cache::device_ledger::DeviceLedger,
        p_blocks: u64,
    ) -> (ServedModel<FakeEngine>, u64) {
        let block = served_with_blocks(2, 12, 16, 16).seats().block_bytes();
        let rule = crate::plugin::seats::SpillRule {
            keep: 2,
            quantum: 1,
        };
        let mut served =
            served_with_store_on_one_budget(ledger, (2, 12, 16), p_blocks * block, (32, rule));
        served.engine.ring_bytes = 0;
        served.engine.ring_slot_bytes = block / 2;
        let row = served.row_bytes();
        for seat in 0..2 {
            assert_eq!(served.reserve_seat(seat, 8 * 16).expect("asked").granted, 1);
        }
        for (seat, first) in [(0, 0), (1, 0), (0, 64)] {
            served
                .execute_payload(true, &payload(seat, first, &tokens(64)), row)
                .expect("a prompt chunk");
        }
        assert!(served.seats().store_extent() > 0, "the seats stream");
        let made = served.engine.rings_made;
        assert!(made > 0, "the rings made");
        (served, made)
    }

    /// **Rings made for a shorter row are made again for a longer one where the promises fit the card without rings**
    /// (the 3090's five 8K streams of 2026-11-25: rings made at the second request carried rows to ~9,000 positions, and
    /// every request stopped there with `records-short need=ring`, nothing asked, 107 free blocks against 60 wanted): two
    /// live seats stream ([`two_streaming_seats`]), seat 1 ends and is released, so the blocks held and promised fit the
    /// card's budget with no rings; the rings then no longer carry the longest row, and seat 0's next chunk makes them
    /// again and is admitted. **Mutation caught:** the early "nothing needed" kept for made rings that do not carry
    /// (seat 0's chunk answers `records-short need=ring`).
    #[test]
    fn rings_outgrown_are_made_again_where_the_promises_fit_the_card() {
        let ledger = tenta_cache::device_ledger::DeviceLedger::new();
        let (mut served, made) = two_streaming_seats(&ledger, 12);
        let row = served.row_bytes();
        served.release_seat(1).expect("released");
        assert_eq!(served.reserve_seat(0, 10 * 16).expect("asked").granted, 1);
        served.engine.rings_outgrown = true;
        served
            .execute_payload(true, &payload(0, 128, &tokens(32)), row)
            .expect("seat 0's chunk makes the rings again");
        assert!(
            !served.engine.rings_outgrown && served.engine.rings_made > 0,
            "the rings made again: {made} before, {} now",
            served.engine.rings_made
        );
    }

    /// **A ring the budget cannot hold beside the blocks held spills live seats' blocks below their keep tails before it is
    /// refused** (AMD's `make_kv_room_for` for a ring's record, nothing idle to give back): two live seats stream
    /// ([`two_streaming_seats`] under a `P` that backs every block of the card), then the rings no longer carry the longest
    /// row and are made again at eight times the bytes: the budget's free bytes and the compaction cannot hold them, so the seats'
    /// oldest card blocks spill to the store, each seat keeping its keep tail, the top extent is given back and seat 0's
    /// next chunk makes the rings and is admitted. **Mutation caught:** no spill for the ring (seat 0's chunk answers
    /// `records-short need=ring` while the seats hold blocks below their tails and the store has free slots), or the keep
    /// tails left out of the order.
    #[test]
    fn a_ring_short_of_the_budget_spills_live_seats_below_their_keep_tails() {
        let ledger = tenta_cache::device_ledger::DeviceLedger::new();
        let (mut served, made) = two_streaming_seats(&ledger, 12);
        let block = served.seats().block_bytes();
        let row = served.row_bytes();
        let stored = served.seats().store_extent();
        for seat in 0..2 {
            assert_eq!(
                served.reserve_seat(seat, 10 * 16).expect("asked").granted,
                1
            );
        }
        served.engine.ring_slot_bytes = 4 * block;
        served.engine.rings_outgrown = true;
        served
            .execute_payload(true, &payload(0, 128, &tokens(16)), row)
            .expect("seat 0's chunk makes the rings");
        assert!(served.engine.rings_made > made, "the rings made larger");
        assert!(
            served.seats().store_extent() > stored,
            "the seats' blocks below their tails spilled"
        );
        for seat in 0..2 {
            assert_eq!(
                served.seats().shared().table.card_blocks_in_tail(seat, 2),
                Ok(2),
                "seat {seat} keeps its tail on the card"
            );
        }
    }

    /// **A step's own seat never spills the blocks its step writes for a ring's room** (the room road's rule for a member
    /// of the step, `card_room_for`: a run started again beside blocks it holds keeps them): two live seats stream
    /// ([`two_streaming_seats`]), the rings then no longer carry the longest row and must be made again at eight times the
    /// bytes, and seat 1 starts a prompt again at zero beside the 4 blocks it holds; the blocks the other seat can spill
    /// below its tail do not make the room, so nothing moves and the step is refused `records-short need=ring`, seat 1's
    /// blocks where they stood. **Mutation caught:** the member's write position ignored (seat 1's blocks spill to the
    /// store, then its pass writes into them), or a spill run without the check that it makes the room (seat 0's two blocks
    /// below its tail spill for a refusal all the same).
    #[test]
    fn a_rings_room_never_spills_the_blocks_a_step_writes() {
        let ledger = tenta_cache::device_ledger::DeviceLedger::new();
        let (mut served, _) = two_streaming_seats(&ledger, 12);
        let block = served.seats().block_bytes();
        let row = served.row_bytes();
        let seat1 = served.seats().blocks_of(1, 4).expect("seat 1");
        let stored = served.seats().store_extent();
        served.engine.ring_slot_bytes = 4 * block;
        served.engine.rings_outgrown = true;
        let answer = served.execute_payload(true, &payload(1, 0, &tokens(16)), row);
        assert!(
            matches!(
                answer,
                Err(NvidiaRefusal::RecordsShort { need: "ring", .. })
            ),
            "refused for the ring: {answer:?}"
        );
        assert_eq!(served.seats().blocks_of(1, 4).expect("seat 1"), seat1);
        assert_eq!(served.seats().store_extent(), stored, "nothing moved");
    }

    /// **A priced ring whose make is refused keeps its price held, and its retry is admitted** (ADR-0055: a promised
    /// request is never refused at a later step for room another account took): two seats of 8 blocks over a card of 12,
    /// `P` of 13 blocks, rings of 2 blocks, a store of 12 slots (keep 2, quantum 1); seat 0 is promised 8 blocks and holds
    /// them, seat 1's promise of 8 prices its rings; seat 1's first streamed step finds the card refusing the make
    /// (`records-short need=ring`), another model on the card then takes every byte its account reaches, and seat 1's
    /// retry makes the rings and is admitted. **Mutation caught:** the price let go before the room check and the make
    /// (the other model takes the rings' bytes and the retry answers `records-short need=ring`).
    #[test]
    fn a_priced_ring_whose_make_is_refused_keeps_its_price_held() {
        let ledger = tenta_cache::device_ledger::DeviceLedger::new();
        let block = served_with_blocks(2, 12, 16, 8).seats().block_bytes();
        let rule = crate::plugin::seats::SpillRule {
            keep: 2,
            quantum: 1,
        };
        let mut served =
            served_with_store_on_one_budget(&ledger, (2, 12, 8), 13 * block, (12, rule));
        served.engine.ring_bytes = 2 * block;
        let row = served.row_bytes();
        assert_eq!(served.reserve_seat(0, 8 * 16).expect("asked").granted, 1);
        served
            .execute_payload(true, &payload(0, 0, &tokens(64)), row)
            .expect("seat 0's first blocks");
        assert_eq!(served.reserve_seat(1, 8 * 16).expect("asked").granted, 1);
        served
            .execute_payload(true, &payload(0, 64, &tokens(64)), row)
            .expect("seat 0 grows to its promise");
        assert_eq!(served.rings_priced, 2 * block, "the rings priced");
        served.engine.rings_refused = true;
        assert_eq!(
            served.execute_payload(true, &payload(1, 0, &tokens(64)), row),
            Err(NvidiaRefusal::RecordsShort {
                bytes: 2 * block,
                need: "ring"
            }),
            "the card refuses the make"
        );
        assert_eq!(served.rings_priced, 2 * block, "the price stands");
        served.engine.rings_refused = false;
        // another model on the card takes what its account reaches
        let other = ledger.account(13 * block, 1).expect("another account");
        let grant = other
            .request(other.reach())
            .expect("the other model's grant");
        other.mapped(grant);
        served
            .execute_payload(true, &payload(1, 0, &tokens(64)), row)
            .expect("seat 1's retry is admitted");
        assert_eq!(
            (served.engine.rings_made, served.rings_priced),
            (2 * block, 0),
            "the rings made at the retry"
        );
    }

    /// Two seats of 8 blocks over a card of 12 on a store of 12 slots (keep 2, quantum 1) under a budget of 15 blocks: seat
    /// 0 holds 8 blocks (two extents) and is idle, seat 1 is promised the window (the promises past the card, so the ring
    /// is priced), the budget still backs a third extent past the ring and the seats' state pages, and the card then refuses
    /// every map: seat 1's prompt must spill.
    fn served_whose_card_refuses_what_the_budget_allows(
        ledger: &tenta_cache::device_ledger::DeviceLedger,
    ) -> ServedModel<FakeEngine> {
        let block = served_with_blocks(2, 12, 16, 8).seats().block_bytes();
        let rule = crate::plugin::seats::SpillRule {
            keep: 2,
            quantum: 1,
        };
        let mut served =
            served_with_store_on_one_budget(ledger, (2, 12, 8), 15 * block, (12, rule));
        let row = served.row_bytes();
        assert_eq!(served.reserve_seat(0, 8 * 16).expect("asked").granted, 1);
        served
            .execute_payload(true, &payload(0, 0, &tokens(128)), row)
            .expect("seat 0's prompt");
        assert_eq!(served.reserve_seat(0, 0).expect("given back").granted, 1);
        assert_eq!(served.reserve_seat(1, 8 * 16).expect("asked").granted, 1);
        assert!(served.rings_priced > 0, "the ring priced");
        served
            .engine
            .pool_arenas
            .as_mut()
            .expect("scripted arenas")
            .card_room = Some(0);
        served
    }

    /// **`spill_seat` moves an idle seat's oldest blocks into the store on the host's word** (ABI 56, the shared room
    /// road): seat 0 holds 8 blocks on a card of 12 with a store of 12 slots (keep 2); asked for 4, its 4 oldest are store
    /// ids, it still holds its 8, and a pinned seat moves nothing.
    #[test]
    fn spill_seat_moves_an_idle_seats_oldest_blocks_into_the_store() {
        let ledger = tenta_cache::device_ledger::DeviceLedger::new();
        let block = served_with_blocks(2, 12, 16, 8).seats().block_bytes();
        let rule = crate::plugin::seats::SpillRule {
            keep: 2,
            quantum: 1,
        };
        let mut served =
            served_with_store_on_one_budget(&ledger, (2, 12, 8), 15 * block, (12, rule));
        let row = served.row_bytes();
        assert_eq!(served.reserve_seat(0, 8 * 16).expect("asked").granted, 1);
        served
            .execute_payload(true, &payload(0, 0, &tokens(128)), row)
            .expect("seat 0's prompt");
        assert_eq!(served.reserve_seat(0, 0).expect("given back").granted, 1);
        served.pin_seat(0, true).expect("pinned");
        assert_eq!(
            served.spill_seat(0, 4),
            Ok(0),
            "a pinned seat moves nothing"
        );
        served.pin_seat(0, false).expect("unpinned");
        assert_eq!(served.spill_seat(0, 4), Ok(4));
        let seat0 = served.seats().blocks_of(0, 8).expect("seat 0");
        assert!(
            seat0[..4].iter().all(|id| *id >= 12) && seat0[4..].iter().all(|id| *id < 12),
            "seat 0's 4 oldest spilled: {seat0:?}"
        );
        assert_eq!(served.seats().held(0), 128);
        // a copy the card refuses once the table renamed the blocks fences the model
        served
            .engine
            .pool_arenas
            .as_mut()
            .expect("scripted arenas")
            .refuse_copies = true;
        assert_eq!(
            served.spill_seat(0, 2),
            Err(NvidiaRefusal::Driver {
                call: "pool-cut",
                code: -1
            })
        );
    }

    /// **A spill of a seat's oldest blocks moves their indexer lanes too** (the `Stream` engine's host store, role 19): over
    /// a pool whose arenas are a layer's keys and values and, past them, a lane of no extent (mapped whole, a thirty-second
    /// of a side's block), `spill_seat` copies each of seat 0's 4 oldest blocks in every arena, the lane's bytes into the
    /// lane's store slots beside its keys' and values', each copy at its own arena's block bytes. **Mutation.** Leave the
    /// lane arenas out of a move's copies, or copy a lane at a side's bytes: this fails.
    #[test]
    fn a_spill_of_a_seats_oldest_blocks_moves_their_lanes_too() {
        let ledger = tenta_cache::device_ledger::DeviceLedger::new();
        let mut served = served_with_blocks(2, 12, 16, 8);
        let block = served.seats().block_bytes();
        let (side, lane) = (block / 2, block / 64);
        served.engine.pool_arenas = Some(
            pool_views::scripted::ScriptedArenas::new(1, 4, 12, side, None)
                .with_lanes(1, lane)
                .with_store(12, 12),
        );
        served.engine.ledger = Some(ledger.clone());
        served.engine.ring_bytes = block;
        let rule = crate::plugin::seats::SpillRule {
            keep: 2,
            quantum: 1,
        };
        served.add_store(12, rule).expect("a store");
        served
            .hold_under_budget(15 * block, None)
            .expect("a budget");
        let row = served.row_bytes();
        assert_eq!(served.reserve_seat(0, 8 * 16).expect("asked").granted, 1);
        served
            .execute_payload(true, &payload(0, 0, &tokens(128)), row)
            .expect("seat 0's prompt");
        assert_eq!(served.reserve_seat(0, 0).expect("given back").granted, 1);
        assert_eq!(served.spill_seat(0, 4), Ok(4));
        let seat0 = served.seats().blocks_of(0, 8).expect("seat 0");
        assert!(seat0[..4].iter().all(|id| *id >= 12), "{seat0:?}");
        let arenas = arenas_of(&served);
        assert_eq!(arenas.geometry.len(), 3, "keys, values and a lane");
        for (arena, bytes) in [(0_u32, side), (1, side), (2, lane)] {
            let stored: Vec<(u32, u64)> = arenas
                .copies
                .iter()
                .filter_map(|copy| match (copy.src, copy.dst) {
                    (
                        tenta_pool_runtime::Loc::Block {
                            arena: from,
                            block: card,
                            ..
                        },
                        tenta_pool_runtime::Loc::Block {
                            arena: to, block, ..
                        },
                    ) if from == tenta_pool_runtime::ArenaId(arena)
                        && to == tenta_pool_runtime::ArenaId(arena)
                        && block >= 12 =>
                    {
                        assert!(card < 12, "a spill copies a card block");
                        Some((block, copy.bytes))
                    }
                    _ => None,
                })
                .collect();
            let moved: u64 = stored.iter().map(|(_, copied)| copied).sum();
            assert_eq!(
                moved,
                4 * bytes,
                "arena {arena}: four blocks at its own bytes"
            );
            assert!(
                stored
                    .iter()
                    .all(|(id, copied)| seat0[..4].contains(id) && copied % bytes == 0),
                "arena {arena}: {stored:?}"
            );
        }
    }

    /// **A spill the card forces past what the budget allows stands**: the budget backs seat 1's 2 blocks, the card refuses
    /// the map, and the room road spills seat 0's 2 oldest into the store reserved at start, so the copies have their places
    /// and the step stands.
    #[test]
    fn a_spill_the_card_forces_past_the_budget_stands() {
        let ledger = tenta_cache::device_ledger::DeviceLedger::new();
        let mut served = served_whose_card_refuses_what_the_budget_allows(&ledger);
        let row = served.row_bytes();
        served
            .execute_payload(true, &payload(1, 0, &tokens(32)), row)
            .expect("seat 1's prompt spills into the store");
        let seat0 = served.seats().blocks_of(0, 8).expect("seat 0");
        assert!(
            seat0[..2].iter().all(|id| *id >= 12),
            "seat 0's oldest spilled: {seat0:?}"
        );
        assert_eq!(served.seats().held(1), 32);
    }

    /// **A spill refused after the table moved fences the model** (the review of f7e4ef839, H1): the same spill with the
    /// card refusing the copy once the table renamed the blocks answers the device's fencing class (`pool-cut`), never an
    /// ordinary refusal that would leave rows naming freed blocks. **Fails before the fix:** the copy's `InvalidCall` is
    /// answered as it is.
    #[test]
    fn a_spill_refused_after_the_table_moved_fences_the_model() {
        let ledger = tenta_cache::device_ledger::DeviceLedger::new();
        let mut served = served_whose_card_refuses_what_the_budget_allows(&ledger);
        served
            .engine
            .pool_arenas
            .as_mut()
            .expect("scripted arenas")
            .refuse_copies = true;
        let row = served.row_bytes();
        assert_eq!(
            served.execute_payload(true, &payload(1, 0, &tokens(32)), row),
            Err(NvidiaRefusal::Driver {
                call: "pool-cut",
                code: -1
            })
        );
    }

    #[test]
    fn a_spill_that_leaves_the_step_short_answers_the_ordinary_busy() {
        let ledger = tenta_cache::device_ledger::DeviceLedger::new();
        let block = served_with_blocks(2, 8, 16, 8).seats().block_bytes();
        let rule = crate::plugin::seats::SpillRule {
            keep: 2,
            quantum: 1,
        };
        let mut served = served_with_store_on_one_budget(&ledger, (2, 8, 8), 9 * block, (1, rule));
        let row = served.row_bytes();
        assert_eq!(served.reserve_seat(0, 8 * 16).expect("asked").granted, 1);
        served
            .execute_payload(true, &payload(0, 0, &tokens(128)), row)
            .expect("seat 0's prompt");
        assert_eq!(served.reserve_seat(0, 0).expect("given back").granted, 1);
        let refused = served.execute_payload(true, &payload(1, 0, &tokens(32)), row);
        let Err(NvidiaRefusal::PoolShort {
            sentence,
            bytes_short: Some(_),
        }) = &refused
        else {
            panic!("the ordinary shortfall: {refused:?}");
        };
        assert!(
            sentence.starts_with("pool_room_short") && sentence.contains("bytes_short="),
            "{sentence}"
        );
        assert_eq!(
            refused.map_err(|refusal| refusal.status()),
            Err(Status::BUSY)
        );
        assert_eq!(served.seats().store_free(), 0, "the spill landed");
        let seat0 = served.seats().table_row(0).expect("seat 0's row");
        assert!(seat0[0] >= 8, "seat 0's oldest in the store: {seat0:?}");
        let (at, bytes) = arenas_of(&served).rows.last().expect("seat 0's row sent");
        let (seat, sent) =
            crate::engine::pool_device::engine_row_of(*at, bytes, 8).expect("a seat's row");
        assert_eq!((seat, sent), (0, seat0), "the device's row is the table's");
        assert_eq!(served.seats().held(1), 0);
        served.release_seat(0).expect("released");
        served
            .execute_payload(true, &payload(1, 0, &tokens(32)), row)
            .expect("a later word runs");
    }

    /// **An image's room the shared room road cannot make is a room short, never a miss** (the 3090's windowed cell of
    /// 2026-11-25: group 30's import read `pool_room_short` as a miss 8,367 times and its request waited 900 s for a 429):
    /// on a pool that spills, the room for an image past what the card and its store give answers
    /// [`NvidiaRefusal::PoolBlocksShort`] with the bytes the room road's shortage carries typed, as a step's own short
    /// carries them.
    ///
    /// **Mutation.** Drop `image_room`'s `PoolShort` arm: the room road's shortage comes back as it is and the test fails.
    #[test]
    fn an_image_the_room_road_cannot_place_is_a_room_short() {
        let ledger = tenta_cache::device_ledger::DeviceLedger::new();
        let block = served_with_blocks(2, 8, 16, 8).seats().block_bytes();
        let rule = crate::plugin::seats::SpillRule {
            keep: 2,
            quantum: 1,
        };
        let mut served = served_with_store_on_one_budget(&ledger, (2, 8, 8), 9 * block, (1, rule));
        let row = served.row_bytes();
        assert_eq!(served.reserve_seat(0, 8 * 16).expect("asked").granted, 1);
        served
            .execute_payload(true, &payload(0, 0, &tokens(128)), row)
            .expect("seat 0's prompt");
        assert_eq!(served.reserve_seat(0, 0).expect("given back").granted, 1);
        let Err(NvidiaRefusal::PoolShort {
            bytes_short: Some(named),
            ..
        }) = served.execute_payload(true, &payload(1, 0, &tokens(32)), row)
        else {
            panic!("the step's own short");
        };
        assert_eq!(
            served.image_room(1, 32, true),
            Err(NvidiaRefusal::PoolBlocksShort {
                bytes_short: named.max(block)
            })
        );
        assert_eq!(served.seats().held(1), 0, "nothing mapped");
    }

    /// **The store that is the tier is the pool's own store, spilled on the card, and held to one region once the budget
    /// cuts the pool** (one depth, decision 9 of ADR-0069's amendment of 2026-11-23): 8,500 bytes of 1,000-byte slots are
    /// eight store slots from the card's twelve blocks, the tier opened over exactly that range, the pool's spills put on
    /// the shared room road and the capacity the card's and the store's together; a second opening is refused; the
    /// engine's tier and the rule are set after the budget's cut, once. Bytes of no slot open nothing and change nothing, and a pool whose store is not
    /// the tier is held to nothing.
    ///
    /// **Mutation.** Open the tier before the table's store (no range), leave the spills off the card, or set the rule
    /// where the store is not the tier: this fails.
    #[test]
    fn the_store_that_is_the_tier_is_the_pools_store_held_to_one_region() {
        let ask = |bytes| tenta_pool_runtime::deep_queue::DiskStoreAsk {
            bytes,
            sealed: false,
            directory: std::env::temp_dir(),
        };
        let one = crate::engine::tier_store::OneDepth {
            keep: 2,
            quantum: 1,
            slot_bytes: 1000,
            window_blocks: 12,
        };
        // bytes of no slot: nothing opened, no store
        let mut short = served(3, 12, 16);
        short.engine.one_depth = Some(one);
        assert!(!short.open_disk_tier(&ask(999)).expect("cut"));
        assert_eq!(
            (short.seats().store_slots(), short.engine.tier_opened),
            (0, None)
        );
        assert_eq!(short.disk_tier(), None);
        // a store that is not the tier: the rule is held to nothing
        short
            .hold_the_store_for_one_region()
            .expect("nothing to hold");
        assert!(!short.seats.table_mut().store_is_the_tier());
        assert!(
            !short.settles_ahead(),
            "a pool with no tier settles as it is asked"
        );
        let mut served = served(3, 12, 16);
        served.engine.one_depth = Some(one);
        assert!(served.open_disk_tier(&ask(8_500)).expect("opened"));
        assert_eq!(served.seats().store_slots(), 8);
        assert_eq!(served.seats().spill_keep(), 2);
        assert_eq!(
            served.seats().capacity_blocks(served.seats().pool_blocks()),
            12 + 8
        );
        assert_eq!(
            served.engine.tier_opened, None,
            "the engine's tier opens after the cut"
        );
        assert!(
            served.open_disk_tier(&ask(8_500)).is_err(),
            "a second store"
        );
        served.engine.ledger = Some(tenta_cache::device_ledger::DeviceLedger::new());
        served
            .hold_in_scripted_extents(1 << 30, None)
            .expect("a budget");
        served.hold_the_store_for_one_region().expect("held");
        assert_eq!(
            served.engine.tier_opened,
            Some((12, 8)),
            "the store's whole range"
        );
        assert!(served.seats().card_spills(), "the room road spills into it");
        assert_eq!(served.disk_tier(), Some((8_500, false)));
        assert!(served.seats.table_mut().store_is_the_tier());
        assert!(
            served.settles_ahead(),
            "the word's settle spills and fills ahead on one depth"
        );
        served
            .hold_the_store_for_one_region()
            .expect("held once: a second hold has nothing to hold");
        assert_eq!(served.engine.tier_opened, Some((12, 8)));
    }

    /// **On a pool with a store every word that reaches the engine settles ahead of need, a pure read and a retire never
    /// do** (the review of the settle ahead: `SeatPool::settle`'s own rule, and no job enqueued before an engine is
    /// dropped): over the one-depth pool of the test above, a word through `ServedCell::with`, a read through
    /// `ServedCell::with_word` and the retire record `true`, `false`, `false`; over a host store (two depths) a word and a
    /// read record `true`, `false`; a pool with no store settles every word without it.
    ///
    /// **Mutation.** Settle ahead in a read or in `retire`, drop the store predicate from `settle_flight`, or keep it to
    /// the tier alone: a row fails.
    #[test]
    fn every_word_but_a_read_settles_ahead_over_a_store() {
        use crate::plugin::serving::flight::SETTLED_AHEAD;
        let taken = || SETTLED_AHEAD.with(|settled| std::mem::take(&mut *settled.borrow_mut()));
        let ask = tenta_pool_runtime::deep_queue::DiskStoreAsk {
            bytes: 8_500,
            sealed: false,
            directory: std::env::temp_dir(),
        };
        let mut one_depth = served(3, 12, 16);
        one_depth.engine.one_depth = Some(crate::engine::tier_store::OneDepth {
            keep: 2,
            quantum: 1,
            slot_bytes: 1000,
            window_blocks: 12,
        });
        assert!(one_depth.open_disk_tier(&ask).expect("opened"));
        one_depth.engine.ledger = Some(tenta_cache::device_ledger::DeviceLedger::new());
        one_depth
            .hold_in_scripted_extents(1 << 30, None)
            .expect("a budget");
        one_depth.hold_the_store_for_one_region().expect("held");
        assert!(one_depth.settles_ahead());
        let cell = crate::plugin::models::ServedCell::new(one_depth);
        taken();
        cell.with(|_| Ok(())).expect("a word that steps");
        cell.with_word(crate::plugin::models::WordSettle::Reads, |_| Ok(()))
            .expect("a word that reads");
        let before_retire = taken();
        cell.retire();
        assert_eq!(
            (before_retire, taken()),
            (vec![true, false], vec![false]),
            "a step, a read, then the retire"
        );

        let no_store = crate::plugin::models::ServedCell::new(served(3, 12, 16));
        no_store.with(|_| Ok(())).expect("a word that steps");
        assert_eq!(taken(), vec![false], "no store, nothing ahead");

        let ledger = tenta_cache::device_ledger::DeviceLedger::new();
        let block = served(3, 12, 16).seats().block_bytes();
        let rule = crate::plugin::seats::SpillRule {
            keep: 2,
            quantum: 1,
        };
        let host_store = crate::plugin::models::ServedCell::new(served_with_store_on_one_budget(
            &ledger,
            (3, 12, 8),
            10 * block,
            (12, rule),
        ));
        host_store.with(|_| Ok(())).expect("a word that steps");
        host_store
            .with_word(crate::plugin::models::WordSettle::Reads, |_| Ok(()))
            .expect("a word that reads");
        assert_eq!(
            taken(),
            vec![true, false],
            "a host store settles ahead, a read never"
        );
    }

    /// **The pool's jobs are fed at the card's feed point only after a word's own last host copy, and only on the GB10**
    /// (`ServedModel::feed_the_pool_jobs_at_the_words_end`, TF-P02-104, 2026-11-24): over the one-depth pool of the tests
    /// above, each word records its own host copies (the fake engine's step and rows down) and every point the pool's queue
    /// was fed at, in order. On sm_121a:
    /// - a synchronous decode word feeds at the feed point after its last copy;
    /// - an enqueue word (its step left in flight) feeds nothing at the feed point, and its collect does, after;
    /// - a chained round held live feeds nothing there, and its collect does.
    ///
    /// The settle at a word's start, before its copies, feeds elsewhere. On sm_86, sm_89 and a device with no card no word
    /// feeds at the feed point.
    ///
    /// **Mutation.** Advance at the start of the word (before `body`), drop the no-step-in-flight rule, or answer the
    /// feed point on sm_86: a row fails.
    #[test]
    fn the_pool_jobs_are_fed_at_the_feed_point_only_after_a_words_last_host_copy() {
        use crate::kernel::Target;
        use crate::plugin::serving::pool_views::{SEEN, Seen};
        use tenta_pool_runtime::BatchAt;
        let seen = || SEEN.with(|seen| std::mem::take(&mut *seen.borrow_mut()));
        let one_depth_on = |target: Option<Target>| {
            let ask = tenta_pool_runtime::deep_queue::DiskStoreAsk {
                bytes: 8_500,
                sealed: false,
                directory: std::env::temp_dir(),
            };
            let mut served = served(3, 12, 16);
            served.engine.one_depth = Some(crate::engine::tier_store::OneDepth {
                keep: 2,
                quantum: 1,
                slot_bytes: 1000,
                window_blocks: 12,
            });
            assert!(served.open_disk_tier(&ask).expect("opened"));
            served.engine.ledger = Some(tenta_cache::device_ledger::DeviceLedger::new());
            served
                .hold_in_scripted_extents(1 << 30, None)
                .expect("a budget");
            served.hold_the_store_for_one_region().expect("held");
            served.engine.pool_arenas.as_mut().expect("scripted").target = target;
            crate::plugin::models::ServedCell::new(served)
        };
        // the feed point, where one is fed, comes after the word's last host copy; `copies` the word's own
        let fed_after_the_last_copy = |word: &[Seen]| {
            let last = word.iter().rposition(|&event| event == Seen::WordCopy);
            let feed = word
                .iter()
                .position(|&event| event == Seen::Fed(BatchAt::FeedPoint));
            match (last, feed) {
                (_, None) => None,
                (Some(last), Some(feed)) => Some(feed > last),
                (None, Some(_)) => Some(true),
            }
        };
        for (target, feeds) in [
            (Some(Target::Sm121a), true),
            (Some(Target::Sm86), false),
            (Some(Target::Sm89), false),
            (None, false),
        ] {
            let wanted = feeds.then_some(true);
            // a synchronous decode word
            let cell = one_depth_on(target);
            seen();
            cell.with(|served| {
                let mut out = vec![0.0_f32; VOCABULARY];
                served.decode_rows(&[step(0, 5, 0)], &mut [0; 1], &mut [out.as_mut_slice()])
            })
            .expect("a decode word");
            let word = seen();
            assert!(
                word.contains(&Seen::WordCopy),
                "{target:?}: the decode word copied"
            );
            assert_eq!(
                fed_after_the_last_copy(&word),
                wanted,
                "{target:?}: decode {word:?}"
            );
            // an enqueue word, then its collect
            cell.with_unsettled(|served| served.enqueue_rows((1, 7), &[step(1, 6, 0)]))
                .expect("an enqueue word");
            let enqueue = seen();
            assert!(
                enqueue.contains(&Seen::WordCopy),
                "{target:?}: the step ran at its enqueue"
            );
            assert_eq!(
                fed_after_the_last_copy(&enqueue),
                None,
                "{target:?}: enqueue {enqueue:?}"
            );
            let mut rows = vec![0.0_f32; VOCABULARY];
            let mut marks = [0_u8; 1];
            cell.with_unsettled(|served| {
                served.collect_flight((1, 7), &mut [rows.as_mut_slice()], &mut marks)
            })
            .expect("the collect");
            let collect = seen();
            assert_eq!(
                fed_after_the_last_copy(&collect),
                wanted,
                "{target:?}: collect {collect:?}"
            );
            // a chained round held live, then its collect
            cell.with_unsettled(|served| {
                served.chained.hold_a_failed_round((1, 9));
                Ok(())
            })
            .expect("a chained round held");
            let chained = seen();
            assert_eq!(
                fed_after_the_last_copy(&chained),
                None,
                "{target:?}: chained {chained:?}"
            );
            cell.with_unsettled(|served| {
                let _ = served.collect_chained((1, 9), &mut []);
                Ok(())
            })
            .expect("the chained collect");
            let collected = seen();
            assert_eq!(
                fed_after_the_last_copy(&collected),
                wanted,
                "{target:?}: chained collect {collected:?}"
            );
        }
    }

    /// **No word's end feeds at the feed point while another model on the same card holds a step in flight** (the
    /// card's `CardSteps`, TF-P02-104, 2026-11-24): two models share one card's record. Model A enqueues a step and leaves
    /// it in flight; model B, a one-depth pool on sm_121a, runs a decode word, whose end feeds nothing at the feed point.
    /// After A's collect, B's next decode word's end feeds there, after its last copy. A model's retire takes its key out.
    ///
    /// **Mutation.** Drop the card's record from the gate, never write A's step into it, or never take a retired model's
    /// key out: a row fails.
    #[test]
    fn no_words_end_feeds_at_the_feed_point_beside_another_models_step_on_the_card() {
        use crate::kernel::Target;
        use crate::plugin::serving::pool_views::{SEEN, Seen};
        use tenta_pool_runtime::BatchAt;
        let seen = || SEEN.with(|seen| std::mem::take(&mut *seen.borrow_mut()));
        let fed_at_the_feed_point = |word: &[Seen]| word.contains(&Seen::Fed(BatchAt::FeedPoint));
        let card = std::sync::Arc::new(crate::driver::CardSteps::default());
        let mut a = served(3, 12, 16);
        a.engine.card_steps = Some(std::sync::Arc::clone(&card));
        let a = crate::plugin::models::ServedCell::new(a);
        let ask = tenta_pool_runtime::deep_queue::DiskStoreAsk {
            bytes: 8_500,
            sealed: false,
            directory: std::env::temp_dir(),
        };
        let mut b = served(3, 12, 16);
        b.engine.card_steps = Some(std::sync::Arc::clone(&card));
        b.engine.one_depth = Some(crate::engine::tier_store::OneDepth {
            keep: 2,
            quantum: 1,
            slot_bytes: 1000,
            window_blocks: 12,
        });
        assert!(b.open_disk_tier(&ask).expect("opened"));
        b.engine.ledger = Some(tenta_cache::device_ledger::DeviceLedger::new());
        b.hold_in_scripted_extents(1 << 30, None).expect("a budget");
        b.hold_the_store_for_one_region().expect("held");
        b.engine.pool_arenas.as_mut().expect("scripted").target = Some(Target::Sm121a);
        let b = crate::plugin::models::ServedCell::new(b);
        let decode =
            |cell: &crate::plugin::models::ServedCell<FakeEngine>, seat: u32, position: u64| {
                cell.with(|served| {
                    let mut out = vec![0.0_f32; VOCABULARY];
                    served.decode_rows(
                        &[step(seat, 5, position)],
                        &mut [0; 1],
                        &mut [out.as_mut_slice()],
                    )
                })
                .expect("a decode word");
            };
        // A's step left in flight on the card
        a.with_unsettled(|served| served.enqueue_rows((1, 7), &[step(0, 6, 0)]))
            .expect("A's enqueue");
        assert!(card.any(), "A's step is written into the card's record");
        seen();
        decode(&b, 0, 0);
        let beside = seen();
        assert!(beside.contains(&Seen::WordCopy), "B's word copied");
        assert!(
            !fed_at_the_feed_point(&beside),
            "B's word end beside A's step: {beside:?}"
        );
        // A collects: nothing of A on the card any more
        let mut rows = vec![0.0_f32; VOCABULARY];
        let mut marks = [0_u8; 1];
        a.with_unsettled(|served| {
            served.collect_flight((1, 7), &mut [rows.as_mut_slice()], &mut marks)
        })
        .expect("A's collect");
        assert!(!card.any(), "A's collect took its step out");
        seen();
        decode(&b, 0, 1);
        let alone = seen();
        let last = alone.iter().rposition(|&event| event == Seen::WordCopy);
        let feed = alone
            .iter()
            .position(|&event| event == Seen::Fed(BatchAt::FeedPoint));
        assert!(
            matches!((last, feed), (Some(last), Some(feed)) if feed > last),
            "B's word end alone on the card feeds after its last copy: {alone:?}"
        );
        // a retired model with a step in flight leaves the card's record
        a.with_unsettled(|served| served.enqueue_rows((1, 8), &[step(1, 6, 0)]))
            .expect("A's second enqueue");
        assert!(card.any());
        a.retire();
        assert!(!card.any(), "a retired model's key is taken out");
    }

    /// **A word nested in another model's word feeds nothing at the feed point; the outermost word's end does** (a tower's
    /// rows read inside its text model's word, `TowerRows::windows` and `TowerRows::rows`, TF-P02-104, 2026-11-25): two
    /// one-depth models on sm_121a, each on a card of its own. Model T's decode word runs inside model X's word and feeds
    /// nothing there; X's word end feeds after X's last copy; T's next word, alone, feeds again. (`TowerRows` reads a
    /// served engine's cell; the fake engine's cells nest the same `ServedCell::with_unsettled`.)
    ///
    /// **Mutation.** Feed from every word's end (drop the outermost rule), or never leave the depth: a row fails.
    #[test]
    fn a_word_nested_in_another_models_word_feeds_nothing_at_the_feed_point() {
        use crate::kernel::Target;
        use crate::plugin::serving::pool_views::{SEEN, Seen};
        use tenta_pool_runtime::BatchAt;
        let seen = || SEEN.with(|seen| std::mem::take(&mut *seen.borrow_mut()));
        let one_depth = || {
            let ask = tenta_pool_runtime::deep_queue::DiskStoreAsk {
                bytes: 8_500,
                sealed: false,
                directory: std::env::temp_dir(),
            };
            let mut served = served(3, 12, 16);
            served.engine.one_depth = Some(crate::engine::tier_store::OneDepth {
                keep: 2,
                quantum: 1,
                slot_bytes: 1000,
                window_blocks: 12,
            });
            assert!(served.open_disk_tier(&ask).expect("opened"));
            served.engine.ledger = Some(tenta_cache::device_ledger::DeviceLedger::new());
            served
                .hold_in_scripted_extents(1 << 30, None)
                .expect("a budget");
            served.hold_the_store_for_one_region().expect("held");
            served.engine.pool_arenas.as_mut().expect("scripted").target = Some(Target::Sm121a);
            crate::plugin::models::ServedCell::new(served)
        };
        let decode = |served: &mut ServedModel<FakeEngine>, position: u64| {
            let mut out = vec![0.0_f32; VOCABULARY];
            served.decode_rows(
                &[step(0, 5, position)],
                &mut [0; 1],
                &mut [out.as_mut_slice()],
            )
        };
        let fed_after_the_last_copy = |word: &[Seen]| {
            let last = word.iter().rposition(|&event| event == Seen::WordCopy);
            let feed = word
                .iter()
                .position(|&event| event == Seen::Fed(BatchAt::FeedPoint));
            matches!((last, feed), (Some(last), Some(feed)) if feed > last)
        };
        let (text, tower) = (one_depth(), one_depth());
        seen();
        text.with(|outer| {
            tower
                .with(|inner| decode(inner, 0))
                .expect("the tower's word");
            let nested = seen();
            assert!(nested.contains(&Seen::WordCopy), "the tower's word copied");
            assert!(
                !nested.contains(&Seen::Fed(BatchAt::FeedPoint)),
                "a nested word's end feeds nothing at the feed point: {nested:?}"
            );
            decode(outer, 0)
        })
        .expect("the text model's word");
        let outer = seen();
        assert!(
            fed_after_the_last_copy(&outer),
            "the outermost word's end feeds: {outer:?}"
        );
        tower
            .with(|alone| decode(alone, 1))
            .expect("the tower's word alone");
        let alone = seen();
        assert!(
            fed_after_the_last_copy(&alone),
            "a word alone is the outermost again: {alone:?}"
        );
    }

    /// **The one table of how each word settles**: the words that step, seat, move a seat, a prefix or a transfer settle
    /// ahead (the review's list: import, attach, unpark, release, truncate, pin, spill and the transfer words among
    /// them); the placement report and the other pure reads settle as reads. The extern words that reach their model through
    /// `on_served(function, ..)` read only this table; the enqueue words (`settle_before_enqueue`), `poll_step`,
    /// `collect_step` and the observing words (`on_served_observing`, the placement report among them) do not go through
    /// it.
    ///
    /// **Mutation.** Move any word of either list to the other side: a row fails.
    #[test]
    fn the_word_table_settles_every_word_ahead_but_the_reads() {
        use crate::plugin::models::{WordSettle, word_settle};
        use tenta_device::plugin::groups::GroupFunction as F;
        for function in [
            F::Execute,
            F::StepRows,
            F::DecodeBatched,
            F::StepGreedy,
            F::StepSampled,
            F::PrefillRows,
            F::PrefillGreedy,
            F::VerifyRows,
            F::VerifyGreedy,
            F::VerifySampled,
            F::CommitVerified,
            F::Draft,
            F::EnqueueStepRows,
            F::EnqueueStepGreedy,
            F::ReserveSeat,
            F::AcquireSeat,
            F::ReleaseSeat,
            F::RetireSeat,
            F::TruncateSeat,
            F::PinSeat,
            F::SpillSeat,
            F::ImportSeat,
            F::ExportSeat,
            F::AttachPrefix,
            F::PublishPrefix,
            F::ParkPrefix,
            F::UnparkPrefix,
            F::SpillPrefix,
            F::DropPrefix,
            F::ImportPrefix,
            F::ExportPrefix,
            F::EnqueueImportSeat,
            F::EnqueueExportSeat,
            F::EnqueueImportPrefix,
            F::EnqueueExportPrefix,
            F::PollTransfer,
            F::CollectTransfer,
            F::CancelTransfer,
            F::RegisterRegion,
            F::UnregisterRegion,
            F::Encode,
            F::DropCross,
        ] {
            assert_eq!(word_settle(function), WordSettle::Ahead, "{function:?}");
        }
        for function in [
            F::GetSeatCapacity,
            F::GetSeatSupply,
            F::GetSeatImageLimits,
            F::GetWorkspaceCapacity,
            F::GetPlacementLedger,
            F::GetStageLedger,
            F::GetTensorComposition,
            F::GetTensorLinks,
            F::GetTensorPlacement,
            F::GetPrefixHolding,
            F::GetSnapshotStore,
            F::GetCrossRegion,
            F::GetTransferAsyncLimits,
            F::GetPrecisionCapabilities,
            F::GetPrecisionPlan,
            F::GetRefusalReason,
            F::GetModelLoadCapability,
            F::LastStepOccupancy,
            F::PlanWorkingSetBytes,
        ] {
            assert_eq!(word_settle(function), WordSettle::Reads, "{function:?}");
        }
    }

    /// **An enqueue settles before it enqueues only where nothing is live on the model, and only once admitted** (groups
    /// 35 and 41): with no ticket the enqueue word's settle runs (one record); with a plain ticket live, or a verify
    /// waiting for its commit, it settles nothing, and the collect (the commit) leaves the next enqueue settling again;
    /// an enqueue its admission refuses settles nothing. Nothing is waited for or completed to make it so. A chained
    /// round live is not reached here: the fake engine cannot chain (`can_defer` is false), so that condition is held
    /// by the card road only.
    ///
    /// **Mutation.** Settle with a ticket or a verify live, settle before the admission, or never settle at an
    /// enqueue: a row fails.
    #[test]
    fn an_enqueue_settles_only_with_nothing_live() {
        use crate::plugin::serving::flight::SETTLED_AHEAD;
        let taken = || SETTLED_AHEAD.with(|settled| std::mem::take(&mut *settled.borrow_mut()));
        let mut served = served(3, 12, 16);
        let batch = [step(0, 5, 0)];
        taken();
        served.enqueue_rows((1, 7), &batch).expect("accepted");
        assert_eq!(taken().len(), 1, "nothing live: the enqueue settled");
        served.settle_before_enqueue();
        assert_eq!(
            taken(),
            Vec::<bool>::new(),
            "a ticket live: nothing settled"
        );
        assert_eq!(
            served.enqueue_rows((1, 8), &[step(1, 1, 0)]),
            Err(NvidiaRefusal::StepInFlight(
                tenta_pool_runtime::tickets::STEP_IN_FLIGHT
            ))
        );
        assert_eq!(
            taken(),
            Vec::<bool>::new(),
            "a refused enqueue settled nothing"
        );
        let mut rows = vec![0.0_f32; VOCABULARY];
        let mut marks = [0_u8; 1];
        served
            .collect_flight((1, 7), &mut [rows.as_mut_slice()], &mut marks)
            .expect("collected");
        taken();
        served.settle_before_enqueue();
        assert_eq!(taken().len(), 1, "collected: the next enqueue settles");
        // nothing live, an enqueue refused at its admission: no settle (admitted before any effect)
        assert_eq!(served.enqueue_rows((1, 9), &[]), Err(NvidiaRefusal::Empty));
        assert_eq!(
            taken(),
            Vec::<bool>::new(),
            "a refused admission settled nothing"
        );
        // a verify waiting for its commit: nothing settles until it commits
        let row = served.row_bytes();
        served
            .execute_payload(true, &payload(2, 0, &[1, 2]), row)
            .expect("a prompt");
        served
            .verify_rows(&[run_in(2, 2, &[1, 2, 3])], 3 * row)
            .expect("verify");
        taken();
        served.settle_before_enqueue();
        assert_eq!(
            taken(),
            Vec::<bool>::new(),
            "a verify pending: nothing settled"
        );
        assert_eq!(served.commit_verified(&[(2, 2)]), Ok(1));
        taken();
        served.settle_before_enqueue();
        assert_eq!(taken().len(), 1, "committed: the next enqueue settles");
    }

    /// **The one-region card is the account's cap less one seat's own records, rounded down, and the floor the keep**:
    /// blocks of 1,024 bytes, a state page of 1,000, an account cap of 12,764 bytes under a larger
    /// `P`. With no drafter the card is 11 blocks (11,764 / 1,024); a drafter ring of 600 bytes leaves 10 (11,164 / 1,024,
    /// rounded down), as does a verify lane of 600 that is a record of `P`; a keep of 2 and a quantum of 3 make a floor of 2.
    ///
    /// **Mutation.** Leave the ring or the lane out of the seat's records, round up, read `P` in place of the cap, or add
    /// the quantum but one to the floor: a row fails.
    #[test]
    fn the_one_region_card_is_one_seats_records_short_and_its_floor_the_keep() {
        let ask = tenta_pool_runtime::deep_queue::DiskStoreAsk {
            bytes: 8_500,
            sealed: false,
            directory: std::env::temp_dir(),
        };
        let rule = |ring: u64, verify: u64| {
            let mut served = served(3, 12, 16);
            served.engine.one_depth = Some(crate::engine::tier_store::OneDepth {
                keep: 2,
                quantum: 3,
                slot_bytes: 1000,
                window_blocks: 12,
            });
            served.engine.one_ring_record = ring;
            served.engine.one_verify_record = verify;
            assert!(served.open_disk_tier(&ask).expect("opened"));
            served.engine.ledger = Some(tenta_cache::device_ledger::DeviceLedger::new());
            served
                .hold_in_scripted_extents(1 << 30, Some(12_764))
                .expect("a budget");
            assert_eq!(
                served.budget.as_ref().map(|budget| budget.block_bytes),
                Some(1024)
            );
            served.one_region_rule(ring).expect("a rule")
        };
        assert_eq!(rule(0, 0), (11, 2), "no drafter");
        assert_eq!(rule(600, 0), (10, 2), "a drafter ring, rounded down");
        assert_eq!(rule(0, 600), (10, 2), "a verify lane that is a record");
    }

    /// **Bounce sets that cannot hold one split refuse the tier by name before the store is given**: a split of 13 blocks
    /// in a window of 12 is refused with the attach's sentence, and the pool holds no store, the engine opened nothing
    /// and no tier is echoed.
    ///
    /// **Mutation.** Check the split after the table's store (or not at all): the store is given, or the tier opens.
    #[test]
    fn bounce_sets_that_cannot_hold_a_split_refuse_the_tier_before_its_store() {
        let ask = tenta_pool_runtime::deep_queue::DiskStoreAsk {
            bytes: 8_500,
            sealed: false,
            directory: std::env::temp_dir(),
        };
        let mut served = served(3, 12, 16);
        served.engine.one_depth = Some(crate::engine::tier_store::OneDepth {
            keep: 2,
            quantum: 13,
            slot_bytes: 1000,
            window_blocks: 12,
        });
        let Err(NvidiaRefusal::NotComputed(sentence)) = served.open_disk_tier(&ask) else {
            panic!("refused by name");
        };
        assert_eq!(
            sentence,
            crate::engine::tier_store::one_depth_sets_refusal(
                12,
                crate::plugin::placement::STREAM_RING_SLOTS,
                13
            )
        );
        assert_eq!(
            (
                served.seats().store_slots(),
                served.engine.tier_opened,
                served.disk_tier()
            ),
            (0, None, None)
        );
    }

    /// **A drafter's ring lowers the one-region card, and one that leaves less than the floor refuses the attach by name
    /// with no effect** (one depth; the card of the rule above: 11 blocks of 1,024 bytes under a cap of 12,764, a page of
    /// 1,000, a keep and so a floor of 3). A ring of 600 bytes lowers it to 10 and attaches; a ring of 9,000 leaves 2 and is refused
    /// with the sentence, the drafter not attached and the card as it was; a pool whose store is not the tier attaches
    /// the same ring and holds no card.
    ///
    /// A seat promised before it holds anything refuses the attach by name, before it, with nothing attached.
    ///
    /// **Mutation.** Read the ring after the attach, leave the floor's or the promise's check out, or narrow a pool
    /// whose store is not the tier: a row fails.
    #[test]
    fn a_drafters_ring_lowers_the_tier_card_or_refuses_below_its_floor() {
        use tenta_execution_artifact::DFlashShape;
        let drafter = DFlashShape {
            never_proposed: Vec::new(),
            model_dim: 0,
            hidden_dim: 0,
            block_size: 8,
            mask_token: 0,
            target_layers: Vec::new(),
            layers: 0,
            heads: 0,
            kv_heads: 0,
            head_dim: 0,
            rope_base: 0.0,
            epsilon: 0.0,
            conv_group: 1,
            radius: 0,
            vocabulary: 8,
            selector: None,
            windows: Vec::new(),
        };
        let ask = tenta_pool_runtime::deep_queue::DiskStoreAsk {
            bytes: 8_500,
            sealed: false,
            directory: std::env::temp_dir(),
        };
        let tiered = || {
            let mut served = served(3, 12, 16);
            served.engine.one_depth = Some(crate::engine::tier_store::OneDepth {
                keep: 3,
                quantum: 3,
                slot_bytes: 1000,
                window_blocks: 12,
            });
            assert!(served.open_disk_tier(&ask).expect("opened"));
            served.engine.ledger = Some(tenta_cache::device_ledger::DeviceLedger::new());
            served
                .hold_in_scripted_extents(1 << 30, Some(12_764))
                .expect("a budget");
            served.hold_the_store_for_one_region().expect("held");
            assert_eq!(served.tier_card, Some(11));
            served
        };
        let mut served = tiered();
        served.engine.one_ring_record = 600;
        served
            .attach_drafter(&drafter, &[])
            .expect("a ring the card holds");
        assert!(served.engine.drafter);
        assert_eq!(served.tier_card, Some(10), "one ring less, rounded down");
        assert!(
            served.seats.table_mut().narrow_tier_card(11).is_err(),
            "the table holds 10"
        );

        let mut served = tiered();
        served.engine.one_ring_record = 9_000;
        let Err(NvidiaRefusal::NotComputed(sentence)) = served.attach_drafter(&drafter, &[]) else {
            panic!("refused by name");
        };
        assert_eq!(
            sentence,
            "the drafter's ring of 9000 bytes leaves the key/value disk tier's one request 2 card blocks the account \
             backs, below the tier's floor of 3 blocks (48 positions): serve a smaller window, give more --vram, or \
             serve with --drafter off"
        );
        assert!(!served.engine.drafter, "nothing attached");
        assert_eq!(served.tier_card, Some(11));
        served
            .seats
            .table_mut()
            .narrow_tier_card(11)
            .expect("the table's card unchanged");

        // a seat promised before it holds anything: the attach is refused before anything is attached
        let mut served = tiered();
        served.engine.one_ring_record = 600;
        assert_eq!(served.reserve_seat(0, 16).expect("asked").granted, 1);
        assert_eq!(served.seats.table_mut().promised_regions(), 1);
        assert_eq!(served.seats().held(0), 0, "promised, nothing held");
        let Err(NvidiaRefusal::NotComputed(sentence)) = served.attach_drafter(&drafter, &[]) else {
            panic!("refused by name");
        };
        assert_eq!(
            sentence,
            "the drafter attaches to a model whose key/value disk tier's card of one request it lowers only while no \
             request is promised, and 1 are"
        );
        assert!(!served.engine.drafter, "nothing attached");
        assert_eq!(served.tier_card, Some(11));

        let mut discrete = self::served(3, 12, 16);
        discrete.engine.one_ring_record = 9_000;
        discrete.attach_drafter(&drafter, &[]).expect("no tier");
        assert!(discrete.engine.drafter);
        assert_eq!(discrete.tier_card, None);
        assert!(!discrete.seats.table_mut().store_is_the_tier());
    }

    /// **A tier floor the card cannot hold refuses the start by name, against the card the budget's cut backs, before the
    /// engine opens anything of the tier** (the coordinator's ruling on 3d, the review's Medium 2): a keep of 4 is a
    /// floor of 4 blocks of 1,024 bytes (the quantum of 3 adds nothing). Under an account of 6,200 bytes a page of 1,000 leaves 5
    /// blocks and the tier opens at the hold; where the seal holds 1,200 bytes of records once the pool is cut (what a
    /// figure read before the cut missed) 3 are left, and the hold refuses with the sentence: the engine opened nothing
    /// (no tier file, no bounce set), no tier is echoed and the table holds no rule.
    ///
    /// **Mutation.** Add the quantum but one to the floor (6: five blocks refuse), open the engine's tier at the store's
    /// opening (before the cut), or skip the check (the table's own refusal): a row fails.
    #[test]
    fn a_floor_the_cut_card_cannot_hold_refuses_the_tier_before_it_opens() {
        let ask = tenta_pool_runtime::deep_queue::DiskStoreAsk {
            bytes: 8_500,
            sealed: false,
            directory: std::env::temp_dir(),
        };
        let cut = |records: u64| {
            let mut served = served(3, 12, 16);
            served.engine.one_depth = Some(crate::engine::tier_store::OneDepth {
                keep: 4,
                quantum: 3,
                slot_bytes: 1000,
                window_blocks: 12,
            });
            assert!(served.open_disk_tier(&ask).expect("the store given"));
            assert_eq!(
                served.engine.tier_opened, None,
                "nothing of the engine's before the cut"
            );
            served.engine.ledger = Some(tenta_cache::device_ledger::DeviceLedger::new());
            served
                .hold_in_scripted_extents(1 << 30, Some(6_200))
                .expect("a budget");
            served.engine.seat_records = vec![records];
            let held = served.hold_the_store_for_one_region();
            (served, held)
        };
        let (served, held) = cut(0);
        held.expect("five blocks hold a floor of four");
        assert_eq!(served.engine.tier_opened, Some((12, 8)));
        assert_eq!(served.disk_tier(), Some((8_500, false)));
        assert_eq!(served.tier_card, Some(5));
        let (mut served, held) = cut(1_200);
        let Err(NvidiaRefusal::NotComputed(sentence)) = held else {
            panic!("refused by name");
        };
        assert_eq!(
            sentence,
            "the key/value disk tier's floor of 4 blocks (64 positions) is more than the 3 card blocks the account backs \
             for one request: serve a smaller window, or give more --vram"
        );
        assert_eq!(
            (
                served.engine.tier_opened,
                served.disk_tier(),
                served.tier_card
            ),
            (None, None, None),
            "nothing opened"
        );
        assert!(!served.seats.table_mut().store_is_the_tier());
    }

    /// **The real lender answers the pool's staging**: the pool reads `SpillQueue::tier_staging` through the served
    /// model's spill parts (`JobsPerCall` over `CardJobsLender`), which is the device's own: a one-depth tier's staging
    /// where the device holds one, `None` on a device with none (a discrete card, a card with no tier) and on an engine
    /// with no pool device.
    ///
    /// **Mutation.** Answer `None` from the lender (the shared default), or another device's staging: this fails.
    #[test]
    fn the_lender_answers_the_pools_tier_staging() {
        use tenta_pool_runtime::{SpillDevice, SpillHost, SpillQueue};
        let staging = crate::engine::tier_store::tier_staging_of(1, 16 << 10);
        let mut served = served_in_extents(None);
        let read = |served: &mut ServedModel<FakeEngine>| {
            let (_, device) = served.spill_parts();
            device.queue().tier_staging()
        };
        assert_eq!(read(&mut served), None, "no tier");
        served
            .engine
            .pool_arenas
            .as_mut()
            .expect("arenas")
            .tier_staging = Some(staging.clone());
        assert_eq!(read(&mut served), Some(staging), "one depth");
        served.engine.pool_arenas = None;
        assert_eq!(read(&mut served), None, "no pool device");
    }

    /// **A load that asks no disk tier never asks the engine for one depth**: even an engine whose split rule refuses
    /// (the GB10's `one_depth` failing) seals a one-budget pool with no tier and no host store, and is asked nothing; a
    /// host store or no budget asks nothing either; a tier asked reads it once and its refusal is the seal's.
    ///
    /// **Mutation.** Drop the gate on the asked tier: the first row asks the engine and fails the ordinary load.
    #[test]
    fn a_load_with_no_disk_tier_never_asks_for_one_depth() {
        use crate::plugin::span::opens_store_as_the_tier;
        let engine = FakeEngine {
            one_depth_refused: true,
            ..FakeEngine::default()
        };
        let ask = tenta_pool_runtime::deep_queue::DiskStoreAsk {
            bytes: 1 << 20,
            sealed: false,
            directory: std::env::temp_dir(),
        };
        assert!(!opens_store_as_the_tier(&engine, None, false, true).expect("an ordinary load"));
        assert!(!opens_store_as_the_tier(&engine, Some(&ask), true, true).expect("a host store"));
        assert!(!opens_store_as_the_tier(&engine, Some(&ask), false, false).expect("no budget"));
        assert_eq!(engine.one_depth_asked.get(), 0, "never asked");
        assert!(opens_store_as_the_tier(&engine, Some(&ask), false, true).is_err());
        assert_eq!(engine.one_depth_asked.get(), 1);
        let opens = FakeEngine {
            one_depth: Some(crate::engine::tier_store::OneDepth {
                keep: 2,
                quantum: 1,
                slot_bytes: 1000,
                window_blocks: 12,
            }),
            ..FakeEngine::default()
        };
        assert!(opens_store_as_the_tier(&opens, Some(&ask), false, true).expect("asked"));
    }

    /// **A served model over a pool of E2B's ring lanes steps past a ring's window, refuses a piece past its word and a
    /// failed pass drops no head** (ADR-0069 amendment of 2026-12-05): a seat bound for words of 32 rows is prefilled in
    /// pieces of 32 through two windows and decoded a block on; the fake engine reads every lane's window of every row at
    /// entry `block - origin` of the rows and origins the model wrote, so no ring dropped a block a row read and every read
    /// block was mapped; the ring's origin written is the tile of the window behind the seat's end. A piece of 33 rows is
    /// refused `INVALID` with nothing written; a pass that fails leaves every origin where it stood and the seat at zero,
    /// and its next step from zero starts the rings again at origin zero. **Mutation.** Drop no head, drop one at a mark
    /// past the window, write no origin, commit a failed pass's marks or skip the word's refusal: this fails.
    #[test]
    fn a_ring_pool_serves_past_its_window_and_a_failed_pass_drops_no_head() {
        let (lanes, ring, window) = crate::plugin::seats::tests::e2b_lanes();
        let count = lanes.lanes().len();
        let max_blocks = 3 * window / CUDA_POOL_BLOCK_POSITIONS as usize;
        let limits = EngineLimits {
            seats: 1,
            pool_blocks: count * max_blocks,
            max_blocks,
            max_rows: 64,
            verify_lanes: 1,
            state_pages: 0,
            attention_accumulate: None,
        };
        let mut served = ServedModel::new(
            FakeEngine::in_lanes(1, lanes.clone()),
            &small_shape(),
            &limits,
        )
        .expect("served");
        assert_eq!(served.seats().lanes(), count);
        served.bind_word(32).expect("bound");
        let row = served.row_bytes();
        let mut end = 0;
        while end < 2 * window {
            served
                .prefill(0, end as u64, &[1; 32], row)
                .expect("a piece");
            end += 32;
        }
        for _ in 0..CUDA_POOL_BLOCK_POSITIONS {
            let mut presence = [0];
            served
                .decode_batched(&[step(0, 2, end as u64)], &mut presence, row)
                .expect("a decode row");
            end += 1;
        }
        let origin_at = |end: usize| {
            ((end - 1).saturating_sub(window - 1) / CUDA_POOL_BLOCK_POSITIONS as usize) as u32
        };
        assert_eq!(
            served.engine.origins[ring],
            origin_at(end),
            "the ring's origin, at the last row's tile"
        );
        assert!(served.engine.origins[ring] > 0);
        for (lane, of_lane) in lanes.lanes().iter().enumerate() {
            if of_lane.window.is_none() {
                assert_eq!(served.engine.origins[lane], 0, "a full lane never drops");
            }
        }
        let origins = served.engine.origins.clone();
        assert!(matches!(
            served.prefill(0, end as u64, &[1; 33], row),
            Err(NvidiaRefusal::InvalidCall(_))
        ));
        assert_eq!(
            (served.seats().held(0), &served.engine.origins),
            (end, &origins),
            "refused before any effect"
        );
        served.engine.fail_next = true;
        assert!(served.prefill(0, end as u64, &[1; 32], row).is_err());
        assert_eq!(
            served.engine.origins, origins,
            "a failed pass drops no head"
        );
        assert_eq!(served.seats().held(0), 0);
        served.prefill(0, 0, &[1; 32], row).expect("from zero");
        assert!(
            served.engine.origins.iter().all(|origin| *origin == 0),
            "the rings start again"
        );
    }

    /// **A ring pool seats each request at the widest offered word its own promise fits, and answers it** (ABI 77, the
    /// coordinator's ruling of 2026-12-08): over E2B's lanes bound for 64 rows and offered a floor of 32, a pool that holds
    /// one request's promise at 64 beside one at 32 seats the first at 64 and the second at 32, each answered its word,
    /// the second's refused try leaving the first's promise as it was; each prefills in pieces of its own word. A request
    /// given back and asked again on an empty pool is seated wide again. **Mutation.** Seat every request at the bound
    /// word, at the floor, or by the seat count; answer no word: this fails.
    #[test]
    fn a_ring_pool_seats_a_request_at_the_widest_word_its_promise_fits() {
        let (lanes, _, window) = crate::plugin::seats::tests::e2b_lanes();
        let max_blocks = 3 * window / CUDA_POOL_BLOCK_POSITIONS as usize;
        let block = CUDA_POOL_BLOCK_POSITIONS as usize;
        let reach = 2 * window;
        let promise = |word: usize| lanes.request_blocks(reach, word, block).total();
        assert!(promise(64) > promise(32), "a wider word promises more");
        let limits = EngineLimits {
            seats: 2,
            pool_blocks: promise(64) + promise(32),
            max_blocks,
            max_rows: 64,
            verify_lanes: 1,
            state_pages: 0,
            attention_accumulate: None,
        };
        let mut served = ServedModel::new(
            FakeEngine::in_lanes(2, lanes.clone()),
            &small_shape(),
            &limits,
        )
        .expect("served");
        served.bind_word(64).expect("bound");
        served.offer_floor(32).expect("offered");
        let first = served.reserve_seat(0, reach as u64).expect("asked");
        assert_eq!((first.granted, first.prompt_word), (1, 64));
        let promised = served.seats().promised_blocks(0);
        let second = served.reserve_seat(1, reach as u64).expect("asked");
        assert_eq!((second.granted, second.prompt_word), (1, 32));
        assert_eq!(served.seats().promised_blocks(0), promised);
        let row = served.row_bytes();
        for (seat, word) in [(0, 64), (1, 32)] {
            let mut end = 0;
            while end < window {
                served
                    .prefill(seat, end as u64, &vec![1; word], row)
                    .expect("a piece of its own word");
                end += word;
            }
        }
        // a top-up keeps the seat's word
        let again = served.reserve_seat(1, reach as u64).expect("asked");
        assert_eq!((again.granted, again.prompt_word), (1, 32));
        for seat in 0..2 {
            served.reserve_seat(seat, 0).expect("given back");
            served.truncate_seat(seat, 0).expect("emptied");
        }
        let wide = served.reserve_seat(1, reach as u64).expect("asked");
        assert_eq!((wide.granted, wide.prompt_word), (1, 64));
    }

    /// **A wide word is seated only with its pass scratch, and the scratch goes back between passes** (the coordinator's
    /// design of 2026-12-08): over E2B's lanes offering 64 down to a floor of 32 under one budget, a fake whose step buffers
    /// grow 100 bytes a row past the floor:
    ///
    /// - with no room for the scratch a request whose wide promise fits is seated at the floor;
    /// - with room it is seated at 64, the scratch mapped to 64 rows and its 64-row piece one pass; a second request at 64
    ///   maps nothing more;
    /// - a seat's first decode run ends its lean, and a release the last one: the region is the spare, counted as idle
    ///   room, and a room road gives it back;
    /// - a room road revokes a region a seat leans on only when asked to: the seat's next 64-row piece runs as two passes
    ///   of 32, the rows a pass carries being the rows mapped.
    ///
    /// **Mutation caught:** the wide word seated without the scratch (the first request answers 64 with no room), a
    /// second map for a region that holds the word, a lean a decode run or a release keeps (no spare), a held region
    /// given back unasked, or a pass wider than the rows mapped (the fake's step refuses it).
    #[test]
    fn a_wide_word_is_seated_with_its_pass_scratch_and_given_back_between_passes() {
        let (lanes, _, window) = crate::plugin::seats::tests::e2b_lanes();
        let max_blocks = 3 * window / CUDA_POOL_BLOCK_POSITIONS as usize;
        let block = CUDA_POOL_BLOCK_POSITIONS as usize;
        let reach = 2 * window;
        let promise = |word: usize| lanes.request_blocks(reach, word, block).total();
        let limits = EngineLimits {
            seats: 2,
            pool_blocks: 2 * promise(64),
            max_blocks,
            max_rows: 64,
            verify_lanes: 1,
            state_pages: 0,
            attention_accumulate: None,
        };
        let served_with = |room: u64| {
            let mut served = ServedModel::new(
                FakeEngine {
                    scratch: Some(FakeScratch {
                        floor: 32,
                        per_row: 100,
                        room,
                        mapped_rows: 32,
                    }),
                    ..FakeEngine::in_lanes(2, lanes.clone())
                },
                &small_shape(),
                &limits,
            )
            .expect("served");
            served.bind_word(64).expect("bound");
            served.offer_floor(32).expect("offered");
            let p = served.seats().block_bytes() * limits.pool_blocks as u64;
            served.hold_under_budget(p, None).expect("a budget");
            served.open_pass_scratch();
            served
        };
        let row = |served: &ServedModel<FakeEngine>| served.row_bytes();
        // no room for the scratch: the floor
        let mut served = served_with(0);
        let seated = served.reserve_seat(0, reach as u64).expect("asked");
        assert_eq!((seated.granted, seated.prompt_word), (1, 32));
        assert_eq!(served.prompt_pass_rows(), 32);
        // room for it: seated wide, one pass a 64-row piece
        let mut served = served_with(3_200);
        let seated = served.reserve_seat(0, reach as u64).expect("asked");
        assert_eq!((seated.granted, seated.prompt_word), (1, 64));
        assert_eq!(served.prompt_pass_rows(), 64);
        let bytes = row(&served);
        served
            .prefill(0, 0, &[1; 64], bytes)
            .expect("one wide pass");
        assert_eq!(served.engine.calls.last(), Some(&(64, 64)));
        let second = served.reserve_seat(1, reach as u64).expect("asked");
        assert_eq!((second.granted, second.prompt_word), (1, 64));
        assert_eq!(served.engine.pass_scratch_mapped(), 3_200, "one region");
        // the first decode run ends seat 0's lean, seat 1's release the last
        let mut presence = [0];
        served
            .decode_batched(&[step(0, 2, 64)], &mut presence, bytes)
            .expect("a decode row");
        assert_eq!(served.pass_scratch_spare_bytes(), 0, "seat 1 still leans");
        served.release_seat(1).expect("released");
        assert_eq!(served.pass_scratch_spare_bytes(), 3_200);
        assert!(served.idle_room_beside(0));
        assert!(served.give_back_pass_scratch(false).expect("a room road"));
        assert_eq!(
            (served.pass_scratch_spare_bytes(), served.prompt_pass_rows()),
            (0, 32)
        );
        // a region a seat leans on goes only when revoked, and its next piece runs at the floor's passes
        served.release_seat(0).expect("released");
        let seated = served.reserve_seat(0, reach as u64).expect("asked");
        assert_eq!(seated.prompt_word, 64);
        assert!(!served.give_back_pass_scratch(false).expect("unasked"));
        assert!(served.give_back_pass_scratch(true).expect("revoked"));
        served.engine.calls.clear();
        served
            .prefill(0, 0, &[1; 64], bytes)
            .expect("two floor passes");
        assert_eq!(served.engine.calls, [(32, 32), (32, 32)]);
    }

    /// **The pass scratch's spare is given back only past what the cached prefixes free** (the 31B's 2K request after an
    /// 8K one, 2026-12-08: the spare given back for 21 blocks seated it at the floor, 1.71 s against 1.42, where the host's
    /// road would have given the 8K's cached prefix and seated it wide). E2B's lanes, a word of 64 over a floor of 32, a
    /// scratch of 8 blocks past the floor, a limit of 160 blocks: seat 0 seated wide, four passes of 64 rows published and
    /// released, so its 48 blocks are the cache's alone and the scratch the spare. Seat 1's promise of two windows is
    /// short at the floor by fewer blocks than the cache frees: answered short with the spare standing. A promise of three
    /// windows, short past what the cache frees, gives the spare back. The prefix dropped (the host's road), two windows
    /// are seated wide. (The fake's limit does not follow the scratch's bytes: the test reads whether the spare stands.)
    /// **Mutation caught:** the spare given back for any shortfall (the first ask leaves no spare), or never (the second
    /// keeps it).
    #[test]
    fn the_spare_scratch_waits_for_the_cached_prefixes() {
        let (lanes, _, window) = crate::plugin::seats::tests::e2b_lanes();
        let block = CUDA_POOL_BLOCK_POSITIONS as usize;
        let promise = |reach: usize| lanes.request_blocks(reach, 32, block).total();
        let limits = EngineLimits {
            seats: 2,
            pool_blocks: 300,
            max_blocks: 3 * window / block,
            max_rows: 64,
            verify_lanes: 1,
            state_pages: 0,
            attention_accumulate: None,
        };
        let mut served = ServedModel::new(
            FakeEngine {
                scratch: Some(FakeScratch {
                    floor: 32,
                    per_row: 256,
                    room: 1 << 20,
                    mapped_rows: 32,
                }),
                ..FakeEngine::in_lanes(2, lanes.clone())
            },
            &small_shape(),
            &limits,
        )
        .expect("served");
        served.bind_word(64).expect("bound");
        served.offer_floor(32).expect("offered");
        let block_bytes = served.seats().block_bytes();
        let spare = 8 * block_bytes;
        assert_eq!(32 * 256, spare, "the scratch is 8 blocks");
        served
            .hold_under_budget(160 * block_bytes, None)
            .expect("a budget");
        served.open_pass_scratch();
        let seated = served.reserve_seat(0, 2 * window as u64).expect("asked");
        assert_eq!((seated.granted, seated.prompt_word), (1, 64));
        let row = served.row_bytes();
        for first in (0..256).step_by(64) {
            served
                .prefill(0, first, &[1; 64], row)
                .expect("a wide pass");
        }
        let share = share_of(0, 7, 256, 5);
        assert_eq!(served.publish_prefix(&share), Ok(1));
        served.release_seat(0).expect("released");
        let cached = served.seats().cached_only();
        assert_eq!((cached, served.pass_scratch_spare_bytes()), (48, spare));
        let room = 160 - cached;
        assert!(promise(2 * window) > room && promise(2 * window) - room <= cached);
        let short = served.reserve_seat(1, 2 * window as u64).expect("asked");
        assert_eq!(
            (short.granted, served.pass_scratch_spare_bytes()),
            (0, spare),
            "short by fewer blocks than the cache frees: the spare stands"
        );
        assert!(promise(3 * window) - room > cached);
        let short = served.reserve_seat(1, 3 * window as u64).expect("asked");
        assert_eq!(
            (short.granted, served.pass_scratch_spare_bytes()),
            (0, 0),
            "short past what the cache frees: the spare goes"
        );
        served.drop_prefix(&share).expect("the host's road");
        let seated = served
            .reserve_seat(1, 2 * window as u64)
            .expect("asked again");
        assert_eq!((seated.granted, seated.prompt_word), (1, 64));
        assert_eq!(served.prompt_pass_rows(), 64);
    }

    /// **A fresh seat's wide word counts the blocks only the cached prefixes hold as room** (the coordinator's ruling of
    /// 2026-12-08: the 31B's 2K after an 8K was seated at 512 beside the 8K's cached prefix, 1.65 s against 1.42 where the
    /// prefix was given and the 2K seated at 1,024). E2B's lanes, a word of 64 over a floor of 32: seat 0 seated wide, four
    /// passes of 64 rows published and released, so 48 blocks are the cache's alone. The pool holds those and seat 1's
    /// floor promise, not its wide one: seat 1 is answered short by fewer blocks than the cache frees, and seated at 64 once
    /// the host's road drops the prefix. **Mutation caught:** the wide word's promise asked against the free blocks alone
    /// (seat 1 seated at once at 32).
    #[test]
    fn a_wide_word_waits_for_the_cached_prefixes() {
        let (lanes, _, window) = crate::plugin::seats::tests::e2b_lanes();
        let block = CUDA_POOL_BLOCK_POSITIONS as usize;
        let reach = 2 * window;
        let promise = |word: usize| lanes.request_blocks(reach, word, block).total();
        let cached = 48;
        let wider = promise(64) - promise(32);
        assert!(
            wider > 0 && wider <= cached,
            "the cache closes the wide word's gap"
        );
        let limits = EngineLimits {
            seats: 2,
            pool_blocks: cached + promise(32),
            max_blocks: 3 * window / block,
            max_rows: 64,
            verify_lanes: 1,
            state_pages: 0,
            attention_accumulate: None,
        };
        let mut served = ServedModel::new(
            FakeEngine::in_lanes(2, lanes.clone()),
            &small_shape(),
            &limits,
        )
        .expect("served");
        served.bind_word(64).expect("bound");
        served.offer_floor(32).expect("offered");
        let seated = served.reserve_seat(0, reach as u64).expect("asked");
        assert_eq!((seated.granted, seated.prompt_word), (1, 64));
        let row = served.row_bytes();
        for first in (0..256).step_by(64) {
            served
                .prefill(0, first, &[1; 64], row)
                .expect("a wide pass");
        }
        let share = share_of(0, 7, 256, 5);
        assert_eq!(served.publish_prefix(&share), Ok(1));
        served.release_seat(0).expect("released");
        assert_eq!(served.seats().cached_only(), cached);
        let short = served.reserve_seat(1, reach as u64).expect("asked");
        assert_eq!(short.granted, 0, "the wide word waits for the cache");
        assert!(short.blocks_wanted > short.blocks_available);
        assert!(short.blocks_wanted - short.blocks_available <= cached as u64);
        served.drop_prefix(&share).expect("the host's road");
        let seated = served.reserve_seat(1, reach as u64).expect("asked again");
        assert_eq!((seated.granted, seated.prompt_word), (1, 64));
    }

    /// **A served pool of E2B's ring lanes**, `seats` seats of four windows each over every lane, bound for a word of 32
    /// rows; answers the model, the lanes and the ring's window.
    fn ring_served(seats: usize) -> (ServedModel<FakeEngine>, tenta_pool_runtime::KvLanes, usize) {
        let (lanes, _, window) = crate::plugin::seats::tests::e2b_lanes();
        let count = lanes.lanes().len();
        let max_blocks = 4 * window / CUDA_POOL_BLOCK_POSITIONS as usize;
        let limits = EngineLimits {
            seats,
            pool_blocks: seats * count * max_blocks,
            max_blocks,
            max_rows: 64,
            verify_lanes: seats,
            state_pages: 0,
            attention_accumulate: None,
        };
        let mut served = ServedModel::new(
            FakeEngine::in_lanes(seats, lanes.clone()),
            &small_shape(),
            &limits,
        )
        .expect("served");
        served.bind_word(32).expect("bound");
        (served, lanes, window)
    }

    /// **A served pool of E2B's ring lanes over a card of `card` blocks with a host store of `slots` slots**, one budget of
    /// `p` blocks' bytes over scripted arenas in extents of 4 blocks, the engine's staging windows `staging` bytes (zero:
    /// none): the dense Gemma 4 engine's road past the card.
    fn ring_served_with_store(
        seats: usize,
        card: usize,
        slots: usize,
        p: usize,
        staging: u64,
    ) -> (
        ServedModel<FakeEngine>,
        tenta_cache::device_ledger::DeviceLedger,
    ) {
        let (lanes, _, window) = crate::plugin::seats::tests::e2b_lanes();
        let max_blocks = 4 * window / CUDA_POOL_BLOCK_POSITIONS as usize;
        let limits = EngineLimits {
            seats,
            pool_blocks: card,
            max_blocks,
            max_rows: 64,
            verify_lanes: seats,
            state_pages: 0,
            attention_accumulate: None,
        };
        let mut engine = FakeEngine::in_lanes(seats, lanes);
        engine.staging_bytes = staging;
        let mut served = ServedModel::new(engine, &small_shape(), &limits).expect("served");
        served.bind_word(32).expect("bound");
        let block = served.seats().block_bytes();
        served.engine.pool_arenas = Some(
            pool_views::scripted::ScriptedArenas::new(1, 4, card, block / 2, None).with_store(
                u32::try_from(card).expect("a card"),
                u32::try_from(slots).expect("a store"),
            ),
        );
        let ledger = tenta_cache::device_ledger::DeviceLedger::new();
        served.engine.ledger = Some(ledger.clone());
        served.engine.ring_bytes = block;
        let rule = crate::plugin::seats::SpillRule {
            keep: 2,
            quantum: 1,
        };
        served.add_store(slots, rule).expect("a store");
        served
            .hold_under_budget(p as u64 * block, None)
            .expect("a budget");
        (served, ledger)
    }

    /// **The staging windows are mapped for a new promise past the card, kept while its prompt is written and given back at
    /// the settle after its first decode row; a top-up maps none** (ADR-0069 amendment of 2026-12-09, the fill-back's
    /// room): over E2B's ring lanes on a card of 128 blocks with a host store, seat 0 is promised 2,000 positions (past
    /// the card) and maps the windows once; its prompt's 62 chunks, each after a word's settle, keep them; its first decode
    /// row clears its prompt and the next settle unmaps them; the promise stated again (as a top-up is) maps nothing; the promise given
    /// back, the seat released and asked again (a new request from position zero) maps them again.
    ///
    /// **Mutation caught:** the old rule (the windows kept while any seat is promised past the card: they stay mapped
    /// through the decode), the windows mapped at a top-up, or the prompt cleared by a chunk.
    #[test]
    fn the_staging_windows_go_back_after_the_prompt_and_a_top_up_maps_none() {
        let (mut served, _ledger) = ring_served_with_store(2, 128, 256, 128, 1);
        let row = served.row_bytes();
        assert_eq!(served.reserve_seat(0, 2000).expect("asked").granted, 1);
        assert!(served.seats.promised_past_the_card(0));
        let windows = |served: &ServedModel<FakeEngine>| {
            (served.engine.staging_mapped, served.engine.staging_maps)
        };
        assert_eq!(windows(&served), (true, 1), "mapped for the new promise");
        let mut at = 0;
        while at < 1984 {
            served.settle_flight();
            served
                .prefill(0, at as u64, &[1; 32], row)
                .expect("seat 0's chunk");
            at += 32;
        }
        assert!(
            served.seats().shared().table.store_held() > 0,
            "the prompt passed the card"
        );
        served.settle_flight();
        assert_eq!(windows(&served), (true, 1), "kept through the prompt");
        let mut presence = [0];
        served
            .decode_batched(&[step(0, 2, at as u64)], &mut presence, row)
            .expect("the first decode row");
        assert_eq!(
            windows(&served),
            (true, 1),
            "the decode row's own word ran with them"
        );
        served.settle_flight();
        assert_eq!(
            windows(&served),
            (false, 1),
            "given back at the next settle"
        );
        assert_eq!(served.reserve_seat(0, 2000).expect("asked").granted, 1);
        assert_eq!(windows(&served), (false, 1), "a top-up maps none");
        served.reserve_seat(0, 0).expect("the promise given back");
        served.release_seat(0).expect("released");
        assert_eq!(served.reserve_seat(0, 2000).expect("asked").granted, 1);
        assert_eq!(windows(&served), (true, 2), "a new promise maps them again");
    }

    /// **A refused prompt word takes no staging windows; an admitted one takes those its reservation could not** (the
    /// review of 164b75071, its Medium 1): seat 0 is promised past the card and its windows are given back as a reservation
    /// that found no room leaves them. A batched prefill naming the seat twice, and a chunk run whose first chunk begins
    /// away from where the seat stands, are refused with the windows still unmapped; the seat's next chunk maps them.
    ///
    /// **Mutation caught:** the windows taken before the word's admissions (a refused word mapped them).
    #[test]
    fn a_refused_prompt_word_takes_no_staging_windows() {
        let (mut served, _ledger) = ring_served_with_store(2, 128, 256, 128, 1);
        assert_eq!(served.reserve_seat(0, 2000).expect("asked").granted, 1);
        assert_eq!(served.engine.staging_maps, 1);
        served.engine.staging_mapped = false;
        let twice = [chunk_of(0, true, 0, 32, 1), chunk_of(0, true, 32, 32, 2)];
        let mut first = vec![0.0_f32; served.vocabulary];
        let mut second = vec![0.0_f32; served.vocabulary];
        assert!(
            served
                .prefill_rows(&twice, &mut [first.as_mut_slice(), second.as_mut_slice()])
                .is_err(),
            "a word naming the seat twice"
        );
        assert_eq!(
            (served.engine.staging_mapped, served.engine.staging_maps),
            (false, 1),
            "a refused batched prefill took the windows"
        );
        let away = [chunk_of(0, false, 64, 32, 1), chunk_of(0, true, 96, 32, 2)];
        let (completed, stopped) = served.prefill_chunk_run(&away, &mut [first.as_mut_slice()]);
        assert_eq!(completed, 0);
        assert!(stopped.is_some(), "a run away from the seat's position");
        assert_eq!(
            (served.engine.staging_mapped, served.engine.staging_maps),
            (false, 1),
            "a refused word took the windows"
        );
        served
            .prefill_rows(&[chunk_of(0, true, 0, 32, 1)], &mut [first.as_mut_slice()])
            .expect("seat 0's first chunk");
        assert_eq!(
            (served.engine.staging_mapped, served.engine.staging_maps),
            (true, 2),
            "the admitted chunk takes them"
        );
    }

    /// **The staging windows' spill keeps the blocks a word writes from on the card** (the review of 164b75071, its Medium
    /// 2): seat 0 holds eight blocks of a card of 16 beside a `P` of 12, and the windows' room is eight blocks the budget
    /// does not hold: the road spills four of the seat's blocks below its keep tail and maps them. Asked for a word that
    /// writes from block 2, the spill takes nothing from there on: blocks 0 and 1 cannot make the room, so nothing moves
    /// and the windows wait.
    ///
    /// **Mutation caught:** the word's write position not passed to the spill (blocks 2 and 3 spilled from under it).
    #[test]
    fn the_staging_windows_spill_keeps_the_blocks_a_word_writes_from() {
        let ledger = tenta_cache::device_ledger::DeviceLedger::new();
        let block = served_with_blocks(2, 16, 16, 32).seats().block_bytes();
        let rule = crate::plugin::seats::SpillRule {
            keep: 2,
            quantum: 1,
        };
        for (from, spilled) in [(128, vec![0, 1, 2, 3]), (32, Vec::new())] {
            let mut served =
                served_with_store_on_one_budget(&ledger, (2, 16, 32), 12 * block, (32, rule));
            served.engine.ring_bytes = 0;
            let row = served.row_bytes();
            assert_eq!(served.reserve_seat(0, 8 * 16).expect("asked").granted, 1);
            served
                .execute_payload(true, &payload(0, 0, &tokens(128)), row)
                .expect("seat 0's prompt");
            served.engine.staging_bytes = 8 * block;
            let base = served.seats().store_base().expect("a store");
            served
                .take_staging_windows(false, &[(0, from)], (0, usize::MAX))
                .expect("the windows' road");
            let stored: Vec<usize> = served
                .seats()
                .blocks_of(0, 8)
                .expect("blocks")
                .iter()
                .enumerate()
                .filter(|(_, block)| **block >= base)
                .map(|(at, _)| at)
                .collect();
            assert_eq!(stored, spilled, "a word writing from {from}");
            assert_eq!(served.engine.staging_mapped, from == 128);
        }
    }

    /// **A model with the Stream engine's road over a host store** (the room-policy cells' fake): `seats` seats of a
    /// `window`-block window over a card of `card` blocks, `P` of `p` blocks, a store of `slots` slots under the widest
    /// word's keep tail (64 rows over a floor of 16: five blocks), and a pass scratch of words 32 and 64 whose 64-row
    /// word takes three blocks' bytes of `P`; its attention reads the store in place (no ring).
    fn wide_served_with_store(
        ledger: &tenta_cache::device_ledger::DeviceLedger,
        (seats, card, window): (usize, usize, usize),
        p: usize,
        slots: usize,
    ) -> ServedModel<FakeEngine> {
        let block = served_with_blocks(seats, card, 16, window)
            .seats()
            .block_bytes();
        let rule = crate::plugin::seats::SpillRule {
            keep: 5,
            quantum: 1,
        };
        let mut served = served_with_store_on_one_budget(
            ledger,
            (seats, card, window),
            p as u64 * block,
            (slots, rule),
        );
        served.engine.ring_bytes = 0;
        assert_eq!(block % 16, 0, "three blocks are 48 rows' bytes");
        served.engine.scratch = Some(FakeScratch {
            floor: 16,
            per_row: block / 16,
            room: u64::MAX,
            mapped_rows: 16,
        });
        served.engine.wide_words = vec![32, 64];
        served.engine.reads_in_place = true;
        served.open_pass_scratch();
        served
    }

    /// The chunks of 16 rows of seat `slot`'s prompt from `first` through `end`, the last deciding.
    fn run_chunks(slot: u32, first: usize, end: usize) -> Vec<PrefillChunkIn> {
        (first..end)
            .step_by(16)
            .map(|at| PrefillChunkIn {
                slot,
                decides: at + 16 >= end,
                decode_row: false,
                first: at as u64,
                tokens: vec![(at % 8) as u32; 16.min(end - at)],
                prompt_end: end as u64,
            })
            .collect()
    }

    /// **A lone prompt past the card takes the widest word by spilling its own oldest blocks** (cell (a) of the Stream
    /// engine's room policy: Qwen4-35B-A3B's 32K prompt at the default start on one 3090, `P` about 1.0 GB, the 2,048-row
    /// word's scratch 726 MB, a promise of 2,100 blocks of 327,680 bytes). Scaled: a card of 16 blocks, `P` of 12, a store
    /// of 32 slots, the 64-row word's scratch three blocks' bytes, the keep tail five blocks. Seat 0, promised 512
    /// positions, writes its first 160 one floor pass a block, so its ten blocks leave the budget short of the scratch;
    /// then one chunk run of the other 352 in chunks of 16.
    ///
    /// **Held:** the run answers every chunk; its passes are five of 64 rows and one of 32 (four pieces each, then two),
    /// every one wide (the fake's step refuses a pass wider than the rows mapped, so the scratch was held through the run,
    /// never revoked); the run ends the prompt with the seat's oldest blocks stored, so the scratch goes back to the floor's
    /// word after it (the fill ahead's room); the seat's history is every position in
    /// order; every block of its window its own; its oldest blocks are in the store and its newest, the keep tail at least,
    /// on the card.
    ///
    /// **Mutation caught:** the records' road not asked for a run's scratch (`scratch_room_for` without `run`: the run
    /// falls to its chunks' own floor passes, no wide pass), or a pass that makes no room of its own (`joined_run`'s
    /// `prepare_pass` per pass: the passes after the first write past the blocks mapped).
    #[test]
    fn a_lone_prompt_past_the_card_takes_the_widest_word_by_spilling_its_own_oldest() {
        let ledger = tenta_cache::device_ledger::DeviceLedger::new();
        let mut served = wide_served_with_store(&ledger, (1, 16, 32), 12, 32);
        assert!(served.seats().in_extents() && served.seats().card_spills());
        assert_eq!(served.reserve_seat(0, 512).expect("asked").granted, 1);
        let row = served.row_bytes();
        for at in (0..160).step_by(16) {
            served.settle_flight();
            served
                .prefill(0, at as u64, &[1; 16], row)
                .expect("a floor pass");
        }
        assert_eq!(served.engine.pass_scratch_mapped(), 0, "no scratch yet");
        let block = served.seats().block_bytes();
        assert!(
            tenta_pool_runtime::budget_free(served.account()) < 3 * block,
            "the budget lacks the widest word's scratch"
        );
        let chunks = run_chunks(0, 160, 512);
        let mut deciding = vec![0.0_f32; served.vocabulary];
        served.settle_flight();
        let (completed, stopped) =
            served.prefill_chunk_run(&chunks, &mut [deciding.as_mut_slice()]);
        assert!(stopped.is_none(), "the run answers OK: {stopped:?}");
        assert_eq!(completed as usize, chunks.len());
        let mut passes = vec![vec![16; 4]; 5];
        passes.push(vec![16; 2]);
        assert_eq!(
            served.engine.wide_passes, passes,
            "every pass at the widest word"
        );
        assert_eq!(
            served.engine.scratch.map(|scratch| scratch.mapped_rows),
            Some(16),
            "a run that ends its prompt beside its stored blocks gives the spare back to the floor's word"
        );
        assert_eq!(served.engine.history.borrow()[0].len(), 512);
        let base = served.seats().store_base().expect("a store");
        let blocks = served.seats().blocks_of(0, 32).expect("the seat's blocks");
        let stored = blocks.iter().take_while(|id| **id >= base).count();
        let distinct: std::collections::BTreeSet<u32> = blocks.iter().copied().collect();
        assert_eq!(
            distinct.len(),
            32,
            "a block of its own a block of the window: {blocks:?}"
        );
        assert!(
            stored > 0 && stored <= 27 && blocks[stored..].iter().all(|id| *id < base),
            "the oldest in the store, the newest (the keep tail at least) on the card: {blocks:?}"
        );
    }

    /// **Eight seats are promised over card and store, the scratch's spare given back for them, and their prompts written
    /// in packed words** (cell (b) of the Stream engine's room policy: eight own 8K clients of Qwen4-35B-A3B on one 3090,
    /// each promise counting the store and holding only its keep tail on the card). Scaled: a card of 48 blocks, `P` of 48
    /// blocks' bytes (ten extents backed at the fake's charge), a store of 256 slots, a keep tail of five blocks; the 64-row
    /// scratch mapped and released (the spare, three blocks). Eight seats each promised 32 blocks (256 against `P`'s 40):
    /// every one granted, their eight keep tails (40 blocks) taking the spare's room (with the spare kept, `P` would have
    /// to be 51 blocks' bytes). Then eight packed prompt words of one 16-row chunk a seat.
    ///
    /// **Held:** every promise granted; the spare given back; every word answered with every seat's rows in order; the
    /// store holding blocks once the card is passed.
    ///
    /// **Mutation caught:** a promise counted against the card alone (the fifth seat short), or the spare kept beside
    /// the promises (the eighth seat short).
    #[test]
    fn eight_seats_are_promised_over_card_and_store_and_written_packed() {
        let ledger = tenta_cache::device_ledger::DeviceLedger::new();
        let mut served = wide_served_with_store(&ledger, (8, 48, 32), 48, 256);
        assert!(served.take_run_scratch(64, &[], 0).expect("the road"));
        served.give_run_scratch().expect("released");
        let block = served.seats().block_bytes();
        assert_eq!(served.pass_scratch_spare_bytes(), 3 * block, "the spare");
        for seat in 0..8_u32 {
            let seated = served.reserve_seat(seat, 512).expect("asked");
            assert_eq!(
                seated.granted, 1,
                "seat {seat} promised over card and store"
            );
        }
        assert_eq!(served.pass_scratch_spare_bytes(), 0, "the spare given back");
        let mut rows: Vec<Vec<f32>> = vec![vec![0.0_f32; served.vocabulary]; 8];
        for at in (0..128).step_by(16) {
            served.settle_flight();
            let chunks: Vec<PrefillChunkIn> = (0..8)
                .map(|slot| chunk_of(slot, true, at, 16, slot))
                .collect();
            let mut into: Vec<&mut [f32]> = rows.iter_mut().map(Vec::as_mut_slice).collect();
            served
                .prefill_rows(&chunks, &mut into)
                .expect("a packed word");
        }
        for seat in 0..8 {
            assert_eq!(served.engine.history.borrow()[seat].len(), 128);
        }
        assert!(
            served.seats().shared().table.store_held() > 0,
            "the prompts passed the card"
        );
    }

    /// **A seat promised past the card after an attached prefix maps the staging windows, and a short turn maps none**
    /// (the 3090's 120K first turn after two cached 64K turns, 2026-12-09: 1,952 s in place against 161 s with the cache
    /// off): over E2B's ring lanes on a card of 128 blocks with a host store, seat 0's 768-position prompt is published and
    /// the seat released; seat 1 attaches it, so the card's blocks are the prefix's, and is promised 2,000 positions past
    /// the card with windows of 40 blocks' bytes the budget does not hold. The record's road spills the seat's own
    /// attached blocks and gives the extents back, and the windows map. A turn whose unwritten prompt is shorter than one
    /// widest word maps none.
    ///
    /// **Mutation caught:** the windows' room asked of the free top extents alone (they read in place), or a short turn's
    /// windows mapped.
    #[test]
    fn a_seat_past_the_card_after_an_attached_prefix_maps_the_windows() {
        let (mut served, _ledger) = ring_served_with_store(2, 128, 512, 128, 0);
        let block = served.seats().block_bytes();
        assert_eq!(served.reserve_seat(0, 1024).expect("asked").granted, 1);
        ring_prompted(&mut served, 0, 768, 0);
        served.settle_flight();
        assert_eq!(served.publish_prefix(&share_of(0, 7, 768, 5)), Ok(1));
        served.reserve_seat(0, 0).expect("the promise given back");
        served.release_seat(0).expect("released");
        served.settle_flight();
        assert_eq!(served.attach_prefix(&share_of(1, 7, 768, 5)), Ok(768));
        served.engine.staging_bytes = 40 * block;
        assert!(
            tenta_pool_runtime::budget_free(served.account()) < 40 * block,
            "the budget lacks the windows"
        );
        assert_eq!(served.reserve_seat(1, 2000).expect("asked").granted, 1);
        assert!(served.seats.promised_past_the_card(1));
        assert_eq!(
            (served.engine.staging_mapped, served.engine.staging_maps),
            (true, 1),
            "the windows mapped"
        );
        // a turn of a few hundred tokens past its attached prefix reads in place
        served.reserve_seat(1, 0).expect("the promise given back");
        served.settle_flight();
        assert!(!served.engine.staging_mapped);
        assert_eq!(served.reserve_seat(1, 1500).expect("asked").granted, 1);
        assert!(served.seats.promised_past_the_card(1));
        assert_eq!(served.engine.staging_maps, 1, "a short turn maps none");
    }

    /// **A cached prefix spilled whole into the host store streams nothing** (Gemma 4 31B on a 3090, 2026-12-09: the
    /// store slots a spilled prefix held read as a seat streaming, so every later request was seated at the floor word,
    /// its 2K prompt 1.74 s against 1.40): over E2B's ring lanes with a host store, seat 0's prompt is published, the
    /// seat released and the prefix spilled whole; the promises do not stream and the next request is promised at once.
    ///
    /// **Mutation caught:** a batch read as streaming where any store slot is held (`store_extent`).
    #[test]
    fn a_prefix_spilled_whole_streams_nothing() {
        let (mut served, _ledger) = ring_served_with_store(2, 128, 256, 128, 0);
        assert_eq!(served.reserve_seat(0, 256).expect("asked").granted, 1);
        ring_prompted(&mut served, 0, 256, 0);
        served.settle_flight();
        let handle = served
            .seats
            .share(0, 256 / CUDA_POOL_BLOCK_POSITIONS as usize)
            .expect("a prefix");
        served.reserve_seat(0, 0).expect("the promise given back");
        served.seats.release(0).expect("the seat released");
        let table = &mut served.seats.shared_mut().table;
        let plan = table
            .plan_handle_spill(&handle, handle.len())
            .expect("a plan");
        let (_, committed) = table.commit_spill(plan).expect("landed");
        assert!(!committed.is_empty(), "the prefix spilled");
        served.rename_spilled_blocks();
        assert!(served.seats().store_extent() > 0, "the prefix holds slots");
        assert!(!served.promises_stream(), "a cached prefix streams nothing");
        assert_eq!(served.reserve_seat(1, 256).expect("asked").granted, 1);
        assert!(!served.promises_stream());
    }

    /// Seat `seat` of `served` prompted from zero through `end` in chunks of 32, then decoded one row at a time through
    /// `past` more positions.
    fn ring_prompted(served: &mut ServedModel<FakeEngine>, seat: u32, end: usize, past: usize) {
        let row = served.row_bytes();
        let mut at = 0;
        while at < end {
            served
                .prefill(seat, at as u64, &[1; 32], row)
                .expect("a chunk");
            at += 32;
        }
        for _ in 0..past {
            let mut presence = [0];
            served
                .decode_batched(&[step(seat, 2, at as u64)], &mut presence, row)
                .expect("a decode row");
            at += 1;
        }
    }

    /// The block each lane of a seat standing at `end` begins at: a windowed lane the tile of its window's first
    /// position, a full lane zero.
    fn ring_heads(lanes: &tenta_pool_runtime::KvLanes, end: usize) -> Vec<u32> {
        lanes
            .lanes()
            .iter()
            .map(|lane| {
                lane.window.map_or(0, |window| {
                    (end.saturating_sub(window - 1) / CUDA_POOL_BLOCK_POSITIONS as usize) as u32
                })
            })
            .collect()
    }

    /// The key/value bytes the fake holds for `blocks`, in order.
    fn kv_bytes_of(served: &ServedModel<FakeEngine>, blocks: &[u32]) -> Vec<u8> {
        let mut bytes = vec![0; 4 * blocks.len()];
        served
            .engine
            .export_blocks(blocks, 0, &mut bytes)
            .expect("the blocks' bytes");
        bytes
    }

    /// **A prefix of a seat of ring lanes is published and attached only at its own end** (ABI 73's
    /// `prefix-at-own-end`, ADR-0069 amendment of 2026-12-05, decision 7): seat 0 prompted through three windows publishes
    /// nothing behind where it stands and a handle at its end; an attach behind that end is a miss with no effect; the
    /// attach at the end maps seat 1's every lane over the handle's blocks, writes each lane's row with its head as its
    /// origin. The pool's seats move as no seat image (group 43), its limits answering none.
    /// **Mutation.** Attach a ring handle behind its end, slice it by `positions / 16`, or write no origin: this fails.
    #[test]
    fn a_ring_prefix_is_published_and_attached_only_at_its_own_end() {
        let (mut served, lanes, window) = ring_served(2);
        let count = lanes.lanes().len();
        let end = 3 * window;
        let pass = crate::plugin::placement::NVIDIA_PROMPT_PASS;
        assert!(end.is_multiple_of(pass as usize));
        ring_prompted(&mut served, 0, end, 0);
        let behind = end as u64 - pass;
        assert_eq!(served.publish_prefix(&share_of(0, 6, behind, 5)), Ok(0));
        assert_eq!(served.publish_prefix(&share_of(0, 7, end as u64, 5)), Ok(1));
        let free = served.seats().free_blocks();

        assert_eq!(served.attach_prefix(&share_of(1, 7, behind, 5)), Ok(0));
        assert_eq!(
            (served.seats().held(1), served.seats().held_blocks(1)),
            (0, 0)
        );
        assert_eq!(
            served.attach_prefix(&share_of(1, 7, end as u64, 5)),
            Ok(end as u64)
        );
        assert_eq!(served.seats().held(1), end);
        assert_eq!(
            served.seats().free_blocks(),
            free,
            "the handle's blocks, none taken"
        );
        assert_eq!(
            &served.engine.origins[count..],
            ring_heads(&lanes, end).as_slice()
        );
        let rows = served.seats.lane_rows(1).expect("rows");
        for lane in &rows {
            assert_eq!(
                served.engine.tables[lane.region], lane.row,
                "lane {}",
                lane.region
            );
        }
        assert_eq!(
            served.seats.image_blocks(1, end).expect("seat 1's blocks"),
            served.seats.image_blocks(0, end).expect("seat 0's blocks")
        );

        let limits = served.seat_image_limits(0).expect("limits");
        assert_eq!((limits.max_image_bytes, limits.ranged), (0, 0));
    }

    /// **A sequence-sliced pair's prefix is published and attached in its table blocks** (ADR-0049 amendment of
    /// 2026-12-15): the pool of E2B's ring lanes over table blocks of 32 positions (two slices) publishes a handle at the
    /// seat's end of `end / 32` blocks, and seat 1 attaches it at that end, standing where seat 0 stands, every lane's row
    /// the handle's and no block taken. **Mutation.** Count the prefix in sixteens (`positions / 16`): the share asks
    /// twice the positions the seat holds, publication answers 0 and the attach misses, and this fails.
    #[test]
    fn a_sliced_pairs_prefix_is_published_and_attached_in_its_table_blocks() {
        let (lanes, _, window) = crate::plugin::seats::tests::e2b_lanes();
        let count = lanes.lanes().len();
        let table_block = 2 * CUDA_POOL_BLOCK_POSITIONS as usize;
        // (a seat's window is counted in sixteens, as the group's limits name it; its pool in table blocks)
        let max_blocks = 4 * window / CUDA_POOL_BLOCK_POSITIONS as usize;
        let limits = EngineLimits {
            seats: 2,
            pool_blocks: 2 * count * 4 * window / table_block,
            max_blocks,
            max_rows: 64,
            verify_lanes: 2,
            state_pages: 0,
            attention_accumulate: None,
        };
        let engine = FakeEngine {
            table_block,
            ..FakeEngine::in_lanes(2, lanes.clone())
        };
        let mut served = ServedModel::new(engine, &small_shape(), &limits).expect("served");
        served.bind_word(32).expect("bound");
        assert_eq!(served.seats().block(), table_block);
        let end = 2 * window;
        let pass = crate::plugin::placement::NVIDIA_PROMPT_PASS as usize;
        assert!(end.is_multiple_of(pass) && end.is_multiple_of(table_block));
        ring_prompted(&mut served, 0, end, 0);
        assert_eq!(served.publish_prefix(&share_of(0, 7, end as u64, 5)), Ok(1));
        let free = served.seats().free_blocks();
        assert_eq!(
            served.attach_prefix(&share_of(1, 7, end as u64, 5)),
            Ok(end as u64)
        );
        assert_eq!(served.seats().held(1), end);
        assert_eq!(
            served.seats().free_blocks(),
            free,
            "the handle's blocks, none taken"
        );
        assert_eq!(
            served.seats.image_blocks(1, end).expect("seat 1's blocks"),
            served.seats.image_blocks(0, end).expect("seat 0's blocks")
        );
        for lane in &served.seats.lane_rows(1).expect("rows") {
            assert_eq!(
                served.engine.tables[lane.region], lane.row,
                "lane {}",
                lane.region
            );
        }
    }

    /// **A seat of ring lanes parks and unparks off the block grid** (group 16 over lanes): seat 0 prompted through two
    /// windows and five decode rows parks only exactly where it stands; the copy is every lane's blocks from the head that
    /// end begins it at, and its unpark into seat 1 claims as many blocks, writes every lane's row with its head as its
    /// origin and the same bytes. **Mutation.** Park a ring from zero, require the grid, or restore a ring from heads at
    /// zero: this fails.
    #[test]
    fn a_ring_seat_parks_and_unparks_off_the_block_grid() {
        let (mut served, lanes, window) = ring_served(2);
        let count = lanes.lanes().len();
        let end = 2 * window + 5;
        ring_prompted(&mut served, 0, 2 * window, 5);
        assert_eq!(served.seats().held(0), end);
        served.set_prefix_store_budget(0, 1 << 24).expect("budget");
        assert_eq!(served.park_prefix(0, end as u64 + 11, 10), Ok(false));
        assert_eq!(served.park_prefix(0, end as u64, 11), Ok(true));
        let parked = served.seats.image_blocks(0, end).expect("seat 0's image");
        let free = served.seats().free_blocks();
        assert_eq!(served.unpark_prefix(1, 11), Ok(end as u64));
        assert_eq!(served.seats().held(1), end);
        let restored = served.seats.image_blocks(1, end).expect("seat 1's image");
        assert_eq!(restored.len(), parked.len());
        assert_eq!(free - served.seats().free_blocks(), parked.len());
        assert_eq!(
            kv_bytes_of(&served, &restored),
            kv_bytes_of(&served, &parked)
        );
        assert_eq!(
            &served.engine.origins[count..],
            ring_heads(&lanes, end).as_slice()
        );
        let rows = served.seats.lane_rows(1).expect("rows");
        for lane in &rows {
            assert_eq!(
                served.engine.tables[lane.region], lane.row,
                "lane {}",
                lane.region
            );
        }
    }

    /// **A seat of ring lanes cut and released through the words writes each lane's blocks and nothing past them**
    /// (`truncate_seat`, `release_seat`): a seat prompted through two windows and five decode rows cut where it stands keeps
    /// every lane, the engine holding each lane's blocks from its origin; a cut behind a ring's dropped window releases it
    /// whole and every lane's row is written with no block, at origin zero; the seat steps again from zero, is cut to zero
    /// and released, and steps from zero once more. The fake refuses the table's unmapped mark as the engine refuses a block
    /// past its pool. **Mutation.** Send a region that holds nothing its whole row (every entry the unmapped mark): the cut
    /// is refused and this fails.
    #[test]
    fn a_ring_seat_cut_and_released_writes_only_the_blocks_its_lanes_hold() {
        let (mut served, lanes, window) = ring_served(1);
        let count = lanes.lanes().len();
        let block = CUDA_POOL_BLOCK_POSITIONS as usize;
        let end = 2 * window + 5;
        ring_prompted(&mut served, 0, 2 * window, 5);
        served
            .truncate_seat(0, end as u64)
            .expect("a cut where it stands");
        assert_eq!(served.seats().held(0), end, "kept");
        let rows = served.seats.lane_rows(0).expect("rows");
        assert_eq!(rows.len(), count);
        for lane in &rows {
            assert!(!lane.row.is_empty(), "lane {} holds blocks", lane.region);
            assert_eq!(
                (
                    &served.engine.tables[lane.region],
                    served.engine.origins[lane.region]
                ),
                (&lane.row, lane.origin),
                "lane {}",
                lane.region
            );
        }
        assert!(
            served.engine.origins[..count]
                .iter()
                .any(|origin| *origin > 0),
            "a ring dropped its head"
        );
        assert!(
            served
                .truncate_seat(0, block as u64)
                .expect("released whole")
                > 0,
            "the blocks given back"
        );
        assert_eq!(served.seats().held(0), 0);
        for region in 0..count {
            assert_eq!(
                (
                    served.engine.tables[region].len(),
                    served.engine.origins[region]
                ),
                (0, 0),
                "region {region} names no block"
            );
        }
        ring_prompted(&mut served, 0, window, 0);
        assert!(served.truncate_seat(0, 0).expect("cut to zero") > 0);
        assert!(served.engine.tables[..count].iter().all(Vec::is_empty));
        served.release_seat(0).expect("released");
        ring_prompted(&mut served, 0, 64, 1);
        assert_eq!(served.seats().held(0), 65);
    }

    /// **A seat of one lane parks off the block grid as it did**: a hybrid seat standing at 250 positions parks exactly
    /// there and a dense one parks through the grid's 256, each copied through the block it stands in and restored into an
    /// empty seat standing at 250. **Mutation.** Count a seat of one lane's copy by an image's grid rule: this fails.
    #[test]
    fn a_seat_of_one_lane_parks_off_the_block_grid_as_it_did() {
        let mut hybrid = served_with_prompt(250);
        hybrid.set_prefix_store_budget(0, 1 << 20).expect("budget");
        assert_eq!(hybrid.park_prefix(0, 250, 11), Ok(true));
        assert_eq!(hybrid.unpark_prefix(1, 11), Ok(250));
        assert_eq!(hybrid.seats().held_blocks(1), 16);

        let limits = EngineLimits {
            seats: 2,
            pool_blocks: 64,
            max_blocks: 32,
            max_rows: 16,
            verify_lanes: 2,
            state_pages: 0,
            attention_accumulate: None,
        };
        let mut dense = ServedModel::new(
            FakeEngine {
                rewinds: true,
                ..FakeEngine::new(2)
            },
            &small_shape(),
            &limits,
        )
        .expect("served");
        let row = dense.row_bytes();
        let tokens: Vec<u32> = (0..250).map(|n| (n % 8) as u32).collect();
        dense
            .execute_payload(true, &payload(0, 0, &tokens), row)
            .expect("a prompt");
        dense.set_prefix_store_budget(0, 1 << 20).expect("budget");
        assert_eq!(dense.park_prefix(0, 256, 11), Ok(true));
        assert_eq!(dense.unpark_prefix(1, 11), Ok(250));
        assert_eq!(dense.seats().held_blocks(1), 16);
    }

    /// **A prefix image of a seat of ring lanes crosses with every lane's head, and an image of one lane and one of ring
    /// lanes refuse each other by name** (group 30, ADR-0013 amendment of 2026-12-05, ring images): the image of seat 0's
    /// handle at its end names every lane with the block its part begins at and holds that many blocks; imported into seat
    /// 1 in windows it stands there with each lane's head as its origin and the same bytes. An image of a pool of one lane
    /// imported into the ring pool, and the ring image into a pool of one lane, are misses whose records name the two
    /// layouts. **Mutation.** Write no lane, read a ring from zero, or answer either cross as a plain layout miss: this
    /// fails.
    #[test]
    fn a_ring_prefix_image_crosses_with_its_lane_heads_and_one_lane_images_refuse_it_by_name() {
        use crate::plugin::reason;
        use tenta_device::plugin::repr::RefusalReasonRepr as Reason;
        /// The device's record and this thread's device, given back however the test ends.
        struct Recording(u64);
        impl Drop for Recording {
            fn drop(&mut self) {
                reason::clear(self.0);
                reason::forget_current();
            }
        }
        let device = Recording(0x7105);
        reason::set_current(device.0);
        reason::clear(device.0);
        let recorded = |text: &str| {
            let record = reason::last(device.0);
            assert_eq!(
                (record.code, record.text()),
                (Reason::OTHER, Some(text)),
                "{text}"
            );
        };
        let (mut served, lanes, window) = ring_served(3);
        let count = lanes.lanes().len();
        let end = 3 * window;
        ring_prompted(&mut served, 0, end, 0);
        assert_eq!(served.publish_prefix(&share_of(0, 7, end as u64, 5)), Ok(1));
        let length = served
            .export_prefix(&transfer_of(share_of(0, 7, end as u64, 5), 0, 0), &mut [])
            .expect("a query");
        let mut image = vec![0u8; length as usize];
        for (index, window) in image.chunks_mut(1000).enumerate() {
            let read = transfer_of(share_of(0, 7, end as u64, 5), index as u64 * 1000, length);
            assert_eq!(served.export_prefix(&read, window), Ok(length));
        }
        let layout =
            tenta_pool_runtime::transfer::ImageLayout::parse_header(&image).expect("a header");
        assert_eq!(layout.lanes.len(), count);
        assert_eq!(
            layout
                .lanes
                .iter()
                .map(|lane| lane.head)
                .collect::<Vec<_>>(),
            ring_heads(&lanes, end)
        );
        let source = served.seats.image_blocks(0, end).expect("seat 0's image");
        assert_eq!(layout.cards[0].kv_bytes, 4 * source.len() as u64);

        let mut at = 0;
        for window in image.chunks(1000) {
            let write = transfer_of(share_of(1, 8, end as u64, 5), at, length);
            let answered = served.import_prefix(&write, window).expect("a window");
            at += window.len() as u64;
            assert_eq!(answered, if at == length { end as u64 } else { 0 });
        }
        assert_eq!(served.seats().held(1), end);
        assert_eq!(
            &served.engine.origins[count..2 * count],
            ring_heads(&lanes, end).as_slice()
        );
        let landed = served.seats.image_blocks(1, end).expect("seat 1's image");
        assert_eq!(kv_bytes_of(&served, &landed), kv_bytes_of(&served, &source));

        let limits = EngineLimits {
            seats: 3,
            pool_blocks: 256,
            max_blocks: 128,
            max_rows: 16,
            verify_lanes: 3,
            state_pages: 0,
            attention_accumulate: None,
        };
        let mut one = ServedModel::new(
            FakeEngine {
                rewinds: true,
                ..FakeEngine::new(3)
            },
            &small_shape(),
            &limits,
        )
        .expect("served");
        let row = one.row_bytes();
        let tokens: Vec<u32> = (0..256).map(|n| (n % 8) as u32).collect();
        one.execute_payload(true, &payload(0, 0, &tokens), row)
            .expect("a prompt");
        assert_eq!(one.publish_prefix(&share_of(0, 7, 256, 5)), Ok(1));
        let one_length = one
            .export_prefix(&transfer_of(share_of(0, 7, 256, 5), 0, 0), &mut [])
            .expect("a query");
        let mut one_image = vec![0u8; one_length as usize];
        assert_eq!(
            one.export_prefix(
                &transfer_of(share_of(0, 7, 256, 5), 0, one_length),
                &mut one_image
            ),
            Ok(one_length)
        );
        assert_eq!(
            served.import_prefix(
                &transfer_of(share_of(2, 9, 256, 5), 0, one_length),
                &one_image
            ),
            Ok(0)
        );
        recorded("import-missed: an image of one lane is no image of this pool's ring lanes");
        assert_eq!(served.seats().held_blocks(2), 0);
        assert_eq!(
            one.import_prefix(
                &transfer_of(share_of(1, 9, end as u64, 5), 0, length),
                &image
            ),
            Ok(0)
        );
        recorded("import-missed: an image of ring lanes is no image of this pool of one lane");
        assert_eq!(one.seats().held_blocks(1), 0);
    }

    fn served(seats: usize, pool_blocks: usize, max_rows: usize) -> ServedModel<FakeEngine> {
        let limits = EngineLimits {
            seats,
            pool_blocks,
            max_blocks: 4,
            max_rows,
            verify_lanes: seats,
            state_pages: 0,
            attention_accumulate: None,
        };
        ServedModel::new(FakeEngine::new(seats), &small_shape(), &limits).expect("served")
    }

    fn step(slot: u32, token: u32, position: u64) -> BatchedStepRepr {
        BatchedStepRepr {
            struct_size: std::mem::size_of::<BatchedStepRepr>(),
            slot,
            token,
            position,
        }
    }

    fn payload(seat: u32, first: u64, tokens: &[u32]) -> Vec<u8> {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&STEP_PAYLOAD_SEAT_MAGIC.to_le_bytes());
        bytes.extend_from_slice(&(tokens.len() as u32).to_le_bytes());
        bytes.extend_from_slice(&first.to_le_bytes());
        bytes.extend_from_slice(&seat.to_le_bytes());
        bytes.extend_from_slice(&0_u32.to_le_bytes());
        for token in tokens {
            bytes.extend_from_slice(&token.to_le_bytes());
        }
        bytes
    }

    /// **A reservation is granted or answered with its shortfall**, never refused for want of
    /// room.
    ///
    /// **Mutation.** Answer a shortfall as granted, or as an error: this fails.
    #[test]
    fn a_reservation_is_granted_or_answers_its_shortfall() {
        let mut served = served(2, 5, 16);
        let granted = served.reserve_seat(0, 64).expect("promised");
        assert_eq!(
            (
                granted.granted,
                granted.blocks_wanted,
                granted.blocks_available
            ),
            (1, 0, 0)
        );
        let short = served.reserve_seat(1, 64).expect("an answer");
        assert_eq!(
            (short.granted, short.blocks_wanted, short.blocks_available),
            (0, 4, 1)
        );
        assert!(
            served.reserve_seat(2, 16).is_err(),
            "a seat it does not have"
        );
    }

    /// **A batch of several seats answers its rows in the order submitted**, each seat's own
    /// position and token, and sets every presence byte.
    ///
    /// **Mutation.** Answer rows in seat order, skip a presence byte, or move a seat before the
    /// output window is checked: this fails.
    #[test]
    fn a_decode_batch_answers_rows_in_submitted_order() {
        let mut served = served(3, 12, 16);
        let row = served.row_bytes();
        // Seats 2, 0 and 1 start, in that order.
        let mut presence = [0_u8; 3];
        let batch = [step(2, 5, 0), step(0, 6, 0), step(1, 7, 0)];
        assert!(
            served
                .decode_batched(&batch, &mut presence, 3 * row - 1)
                .is_err(),
            "an output window too narrow"
        );
        assert_eq!(served.seats().held(2), 0, "a refusal moves nothing");
        let logits = served
            .decode_batched(&batch, &mut presence, 3 * row)
            .expect("a batch");
        assert_eq!(presence, [1, 1, 1]);
        let rows: Vec<&[f32]> = logits.chunks(VOCABULARY).collect();
        assert_eq!(rows.len(), 3);
        for (answer, (slot, token)) in rows.iter().zip([(2, 5), (0, 6), (1, 7)]) {
            assert_eq!(answer[..4], [slot as f32, 0.0, token as f32, 1.0]);
        }
        // The next batch continues each seat at position one, in another order.
        let mut presence = [0_u8; 2];
        let logits = served
            .decode_batched(&[step(1, 3, 1), step(2, 4, 1)], &mut presence, 2 * row)
            .expect("a second batch");
        assert_eq!(logits[..4], [1.0, 1.0, 3.0, 2.0]);
        assert_eq!(logits[VOCABULARY..VOCABULARY + 4], [2.0, 1.0, 4.0, 2.0]);
        assert_eq!(served.engine().calls, [(3, 1), (2, 1)]);
        assert_eq!(
            (
                served.seats().held(0),
                served.seats().held(1),
                served.seats().held(2)
            ),
            (1, 2, 2)
        );
        assert_ne!(served.last_step_occupancy(1).expect("seat"), u64::MAX);
    }

    /// **A batch is refused whole for any one bad step**, before any seat moves: a seat named twice,
    /// a presence buffer of another length, a token outside the vocabulary, or a seat the workspace does not have.
    #[test]
    fn a_bad_batch_is_refused_before_any_seat_moves() {
        let mut served = served(3, 12, 2);
        let wide = 8 * served.row_bytes();
        let refused = |served: &mut ServedModel<FakeEngine>, steps: &[BatchedStepRepr], n| {
            let mut presence = vec![0_u8; n];
            let answer = served.decode_batched(steps, &mut presence, wide);
            assert!(answer.is_err(), "{steps:?}");
            assert!(presence.iter().all(|byte| *byte == 0));
        };
        refused(&mut served, &[step(0, 1, 0), step(0, 2, 0)], 2);
        refused(&mut served, &[step(0, 1, 0)], 2);
        refused(&mut served, &[step(0, VOCABULARY as u32, 0)], 1);
        refused(&mut served, &[step(3, 1, 0)], 1);
        refused(&mut served, &[], 0);
        assert!(served.engine().calls.is_empty());
    }

    /// **A word that acquires its seat implicitly on a pool whose every page a seat holds records the acquire contract's wait
    /// on a slot** (AMD's ruling of 2026-11-21): two state pages for three ids, seats 0 and 1 acquired; seat 2's prefill (an
    /// implicit acquire, `admit_state_pages`) is refused `BUSY` with nothing taken, and its group 39 record is OTHER
    /// `state-pages: every slot of the pool is held by an acquired seat`, the sentence a host reads as a wait no give cures.
    /// **Mutation run:** the old sentence (`state pages: every page of the pool is held by a seat`) fails it; MEMORY as its
    /// code fails it.
    #[test]
    fn an_implicit_acquire_on_a_pool_of_held_pages_records_the_wait_on_a_slot() {
        use crate::plugin::reason;
        struct Recording(u64);
        impl Drop for Recording {
            fn drop(&mut self) {
                reason::clear(self.0);
                reason::forget_current();
            }
        }
        let mut served = served(3, 12, 4);
        served.engine.pages = Some(2);
        for seat in 0..2 {
            assert_eq!(
                served.acquire_seat().expect("a seat").exhausted,
                SeatAcquireRepr::EXHAUSTED_NONE,
                "seat {seat}"
            );
        }
        assert_eq!(served.reserve_seat(2, 16).expect("asked").granted, 1);
        let device = Recording(0x7111);
        reason::set_current(device.0);
        reason::clear(device.0);
        let mut rows = vec![vec![0.0f32; VOCABULARY]; 1];
        let mut views: Vec<&mut [f32]> = rows.iter_mut().map(Vec::as_mut_slice).collect();
        let refused = served
            .prefill_rows(&[chunk_of(2, true, 0, 16, 1)], &mut views)
            .expect_err("no page for seat 2");
        assert_eq!(refused, NvidiaRefusal::StatePagesDry);
        assert_eq!(refused.cross(), Status::BUSY);
        assert_eq!(served.engine.holders.borrow().len(), 2, "nothing taken");
        let record = reason::last(device.0);
        assert_eq!(
            record.code,
            tenta_device::plugin::repr::RefusalReasonRepr::OTHER,
            "a wait, never memory"
        );
        assert_eq!(
            record.text(),
            Some("state-pages: every slot of the pool is held by an acquired seat")
        );
        // a page free by count that the card cannot map is memory, which room cures, never the wait on a slot
        assert_eq!(
            engine_failed("engine-acquire-state")(EngineError(
                crate::engine::NO_STATE_PAGE_ROOM.into()
            )),
            NvidiaRefusal::OutOfDeviceMemory
        );
        assert_eq!(
            engine_failed("engine-acquire-state")(EngineError(crate::engine::NO_STATE_PAGE.into())),
            NvidiaRefusal::StatePagesDry
        );
    }

    /// **Seats are acquired lowest id first, retired whole, and a dry pool is named with nothing taken** (ABI 41
    /// group 38): three seats over two state pages hand out ids 0 and 1, answer the third with the state pool and no id,
    /// and the supply follows each take and give; the id range is its own pool.
    ///
    /// **Mutation.** Take the page after marking the id acquired, or answer the dry pool as the id range: this fails.
    #[test]
    fn seats_are_acquired_lowest_first_and_a_dry_pool_is_named_with_nothing_taken() {
        let mut served = served(3, 12, 4);
        served.engine.pages = Some(2);
        let supply = served.seat_supply();
        assert_eq!(
            (supply.free_seats, supply.id_bound),
            (2, 3),
            "two pages for three ids"
        );
        assert_eq!(supply.seat_acquire_bytes, 1000 + 4 * 4);
        supply.admit().expect("a well-formed supply");
        let first = served.acquire_seat().expect("a seat");
        let second = served.acquire_seat().expect("a seat");
        assert_eq!((first.seat, second.seat), (0, 1));
        assert_eq!(first.exhausted, SeatAcquireRepr::EXHAUSTED_NONE);
        first.admit().expect("well formed");
        assert_eq!(served.seat_supply().free_seats, 0);
        let dry = served.acquire_seat().expect("an answer");
        assert_eq!(
            (dry.seat, dry.exhausted),
            (
                SeatAcquireRepr::NO_SEAT,
                SeatAcquireRepr::EXHAUSTED_STATE_PAGES
            )
        );
        dry.admit().expect("well formed");
        assert_eq!(
            served.engine.holders.borrow().len(),
            2,
            "a refused acquire took a page"
        );
        served.retire_seat(0).expect("retired");
        assert_eq!(served.seat_supply().free_seats, 1);
        assert_eq!(
            served.acquire_seat().expect("again").seat,
            0,
            "the lowest id is reused"
        );
        served.engine.pages = None;
        assert_eq!(served.acquire_seat().expect("the last id").seat, 2);
        let none = served.acquire_seat().expect("an answer");
        assert_eq!(
            (none.seat, none.exhausted),
            (
                SeatAcquireRepr::NO_SEAT,
                SeatAcquireRepr::EXHAUSTED_SEAT_IDS
            )
        );
    }

    /// **Every exhausted acquire writes its own group 39 record** (the host reads the device's last record as the
    /// acquire's): before each, an older word's record stands; the pool dry by count, the map the card refuses and the id
    /// range spent each replace it with their own sentence: `state-pages: every slot of the pool is held by an acquired
    /// seat` (OTHER, the wait on a slot) for a pool whose every page a seat holds, `records-short bytes=<one page>
    /// need=state` (MEMORY, a shortage of bytes) for a page the card cannot map, `seat-ids: every id of the range is
    /// acquired` (OTHER) for the ids. **Mutation run:** the two page records swapped (the count's MEMORY, the map's OTHER):
    /// this fails. A refit the budget refuses and a compaction held
    /// back write theirs through the same `note_state_short` (the card test of the acquire and the held-back test).
    /// **Mutation run:** no record at the spent id range (the older word's record stands and this fails).
    #[test]
    fn every_exhausted_acquire_writes_its_own_record() {
        use crate::plugin::reason;
        use tenta_device::plugin::repr::RefusalReasonRepr as Reason;
        /// The device's record and this thread's device, given back however the test ends.
        struct Recording(u64);
        impl Drop for Recording {
            fn drop(&mut self) {
                reason::clear(self.0);
                reason::forget_current();
            }
        }
        let device = Recording(0x7117);
        reason::set_current(device.0);
        reason::clear(device.0);
        let older = NvidiaRefusal::SeatInUse("an older word's refusal");
        let exhausted_with =
            |served: &mut ServedModel<FakeEngine>, code: u32, text: &str, pool: u32| {
                reason::note(&older);
                let answer = served.acquire_seat().expect("an answer");
                assert_eq!(
                    (answer.seat, answer.exhausted),
                    (SeatAcquireRepr::NO_SEAT, pool),
                    "{text}"
                );
                let record = reason::last(device.0);
                assert_eq!((record.code, record.text()), (code, Some(text)), "{text}");
            };
        let page = "records-short bytes=1000 need=state";
        let mut served = served(3, 12, 4);
        served.engine.pages = Some(1);
        assert_eq!(served.acquire_seat().expect("a seat").seat, 0);
        exhausted_with(
            &mut served,
            Reason::OTHER,
            "state-pages: every slot of the pool is held by an acquired seat",
            SeatAcquireRepr::EXHAUSTED_STATE_PAGES,
        );
        served.engine.pages = None;
        served.engine.state_map_refused = true;
        exhausted_with(
            &mut served,
            Reason::MEMORY,
            page,
            SeatAcquireRepr::EXHAUSTED_STATE_PAGES,
        );
        served.engine.state_map_refused = false;
        assert_eq!(served.acquire_seat().expect("a seat").seat, 1);
        assert_eq!(served.acquire_seat().expect("a seat").seat, 2);
        exhausted_with(
            &mut served,
            Reason::OTHER,
            "seat-ids: every id of the range is acquired",
            SeatAcquireRepr::EXHAUSTED_SEAT_IDS,
        );
    }

    /// **The one-depth pool of the staged-request tests** (decision 9): 3 seats of a 16-block window over 12 card blocks
    /// and a tier of 8 slots, a keep and a quantum of 3, under a budget whose tier card is 11 blocks; seat 0 acquired and
    /// promised 15 blocks, which pass the card, so the table makes it the tiered seat.
    fn staged_one_depth() -> ServedModel<FakeEngine> {
        let ask = tenta_pool_runtime::deep_queue::DiskStoreAsk {
            bytes: 8_500,
            sealed: false,
            directory: std::env::temp_dir(),
        };
        // a window of 16 blocks a seat, so one promise can pass the card
        let limits = EngineLimits {
            seats: 3,
            pool_blocks: 12,
            max_blocks: 16,
            max_rows: 16,
            verify_lanes: 3,
            state_pages: 0,
            attention_accumulate: None,
        };
        let mut served =
            ServedModel::new(FakeEngine::new(3), &small_shape(), &limits).expect("served");
        served.engine.one_depth = Some(crate::engine::tier_store::OneDepth {
            keep: 3,
            quantum: 3,
            slot_bytes: 1000,
            window_blocks: 16,
        });
        assert!(served.open_disk_tier(&ask).expect("opened"));
        served.engine.ledger = Some(tenta_cache::device_ledger::DeviceLedger::new());
        served
            .hold_in_scripted_extents(1 << 30, Some(12_764))
            .expect("a budget");
        served.hold_the_store_for_one_region().expect("held");
        assert_eq!(served.acquire_seat().expect("a seat").seat, 0);
        let positions = 15 * CUDA_POOL_BLOCK_POSITIONS as u64;
        assert_eq!(served.reserve_seat(0, positions).expect("asked").granted, 1);
        assert_eq!(
            served.seats().tiered_seat(),
            Some(0),
            "seat 0 is the staged request"
        );
        served
    }

    /// **An exhausted acquire beside the live staged request writes the contract's wait on it, and MEMORY only where an
    /// idle give can cure it** (decision 9; the coordinator's sentence of 2026-11-24, after the GB10 served cell's
    /// neighbour waited 145 s on `records-short ... need=state` that nothing could give): over [`staged_one_depth`], a
    /// second seat's state page the card cannot map answers OTHER `staged-request: the staged request holds the room`; with
    /// an idle seat holding its page and no promise (what the host's give rule drops), the same shortage answers MEMORY
    /// `records-short bytes=<page> need=state`.
    ///
    /// **Mutation.** Note the shortage's record whatever stands (drop the staged branch), or count the idle seat's page as
    /// held room: a row fails.
    #[test]
    fn an_acquire_beside_the_staged_request_waits_on_it_by_name() {
        use crate::plugin::reason;
        use tenta_device::plugin::repr::RefusalReasonRepr as Reason;
        struct Recording(u64);
        impl Drop for Recording {
            fn drop(&mut self) {
                reason::clear(self.0);
                reason::forget_current();
            }
        }
        let device = Recording(0x7116);
        reason::set_current(device.0);
        reason::clear(device.0);
        let exhausted = |served: &mut ServedModel<FakeEngine>| {
            reason::note(&NvidiaRefusal::SeatInUse("an older word's refusal"));
            let answer = served.acquire_seat().expect("an answer");
            assert_eq!(
                (answer.seat, answer.exhausted),
                (
                    SeatAcquireRepr::NO_SEAT,
                    SeatAcquireRepr::EXHAUSTED_STATE_PAGES
                )
            );
            let record = reason::last(device.0);
            (record.code, record.text().map(str::to_owned))
        };
        // (a) the staged request live, holding its blocks; nothing idle: the wait on it, by name
        let mut served = staged_one_depth();
        served.engine.state_map_refused = true;
        assert_eq!(
            exhausted(&mut served),
            (
                Reason::OTHER,
                Some("staged-request: the staged request holds the room".to_owned())
            )
        );
        assert_eq!(served.seats().tiered_seat(), Some(0), "nothing given");
        // (b) the same shortage beside an idle seat holding its page: a give cures it
        let mut served = staged_one_depth();
        assert_eq!(served.acquire_seat().expect("an idle seat").seat, 1);
        served.engine.state_map_refused = true;
        assert_eq!(
            exhausted(&mut served),
            (Reason::MEMORY, Some(STAGED_PAGE_SHORT.to_owned()))
        );
    }

    /// The MEMORY record of [`an_acquire_beside_the_staged_request_waits_on_it_by_name`]'s second row (the fake's page has no
    /// bytes: one, the floor).
    const STAGED_PAGE_SHORT: &str = "records-short bytes=1 need=state";

    /// **A step that meets the same shortage at a seat's first page answers the wait on the staged request inside its
    /// body** (`AfterEffect::StagedRequest`, `PARTIAL`, OTHER): over [`staged_one_depth`], a prompt on seat 1 whose page
    /// the card cannot map (`short_next`, `OutOfDeviceMemory` as the step crosses it) answers `staged-request: the staged
    /// request holds the room`; a prompt on seat 2, whose first page the card cannot map either, beside seat 1 idle and
    /// holding its page (a giver) answers the room road's MEMORY record, as before.
    ///
    /// Group 31 answers it from the refused group as it is (`rows_partial`): a batched prompt chunk on seat 1 answers the
    /// whole sentence, never a `PrefillRowsPartial` naming it.
    ///
    /// **Mutation.** Drop the staged read in `run`: the first row answers `pool_room_short` and fails; answer the staged
    /// state whatever the idle seats hold: the second row answers the sentence and fails; leave `StagedRequest` out of
    /// `rows_partial`'s pass-through: the group 31 row answers `a batched prefill failed after it began: ...` and fails.
    #[test]
    fn a_step_beside_the_staged_request_answers_the_wait_on_it() {
        use tenta_device::plugin::repr::RefusalReasonRepr as Reason;
        use tenta_device::plugin::status::Status;
        let prompt = |served: &mut ServedModel<FakeEngine>, seat: u32| {
            let row = served.row_bytes();
            assert_eq!(
                served.engine.state_pages_missing(&[seat as usize]),
                1,
                "the seat asks its first page"
            );
            served.engine.short_next = true;
            let Err(answered) = served.execute_payload(true, &payload(seat, 0, &[1, 2, 3]), row)
            else {
                panic!("the shortage is answered");
            };
            assert_eq!(answered.status(), Status::PARTIAL, "{answered:?}");
            assert_eq!(
                served.seats().held(seat as usize),
                0,
                "the seat reads no position"
            );
            let record = tenta_device::plugin::refusal::record_of(&answered).expect("a record");
            (record.code, record.text().map(str::to_owned))
        };
        let mut served = staged_one_depth();
        assert_eq!(
            prompt(&mut served, 1),
            (
                Reason::OTHER,
                Some("staged-request: the staged request holds the room".to_owned())
            )
        );
        let mut served = staged_one_depth();
        assert_eq!(served.acquire_seat().expect("an idle giver").seat, 1);
        let block = served.seats().block_bytes().max(1);
        assert_eq!(
            prompt(&mut served, 2),
            (
                Reason::MEMORY,
                Some(format!("pool_room_short: pool bytes_short={block}"))
            )
        );
        // group 31: the refused group's own record, whole
        let mut served = staged_one_depth();
        served.engine.short_next = true;
        let mut rows = vec![vec![0.0f32; VOCABULARY]; 1];
        let mut views: Vec<&mut [f32]> = rows.iter_mut().map(Vec::as_mut_slice).collect();
        let Err(answered) = served.prefill_rows(&[chunk_of(1, true, 0, 3, 1)], &mut views) else {
            panic!("the shortage is answered");
        };
        assert_eq!(answered.status(), Status::PARTIAL, "{answered:?}");
        assert_eq!(served.seats().held(1), 0, "seat 1 reads no position");
        let record = tenta_device::plugin::refusal::record_of(&answered).expect("a record");
        assert_eq!(
            (record.code, record.text()),
            (
                Reason::OTHER,
                Some("staged-request: the staged request holds the room")
            )
        );
    }

    /// **A road a program refuses by name crosses whole** (`engine_failed` over `dense::refused_road`): Gemma 4's and Muse
    /// Glimmer's road refusals and Muse Glimmer's staged pass answer `NotComputed` with the engine's sentence, class
    /// `Invalid`, where they crossed as a lost card (`Driver`, code -1); any other engine sentence still does.
    ///
    /// **Mutation.** Drop the `refused_road` branch: the three answer `Driver`.
    #[test]
    fn a_road_refused_by_name_crosses_as_its_sentence() {
        let failed = engine_failed("engine-step");
        for sentence in [
            format!("{} E4M3 key/value cache", crate::dense::GEMMA4_ROAD_REFUSED),
            format!(
                "{} key/value disk tier on this engine",
                crate::dense::muse_glimmer::MUSE_GLIMMER_ROAD_REFUSED
            ),
            crate::dense::muse_glimmer::MUSE_GLIMMER_STAGED_PASS_REFUSED.to_owned(),
        ] {
            let refused = failed(EngineError(sentence.clone()));
            assert!(
                matches!(&refused, NvidiaRefusal::NotComputed(why) if *why == sentence),
                "{refused:?}"
            );
            assert_eq!(
                refused.refusal_class(),
                tenta_device::plugin::refusal::RefusalClass::Invalid
            );
        }
        assert!(matches!(
            failed(EngineError("cuLaunchKernel failed".to_owned())),
            NvidiaRefusal::Driver { code: -1, .. }
        ));
    }

    /// **A step of the seat staged from the disk tier is refused by name before anything moves where the engine runs no
    /// staged pass** (Gemma 4's program, `dense::GEMMA4_STAGED_PASS_REFUSED`; the coordinator's ruling of 2026-12-03): over
    /// [`staged_one_depth`], a prompt on the staged seat 0 answers `NOT_COMPUTED` with the program's sentence and its seat
    /// holds what it held; the same prompt on an engine that runs the staged pass is admitted past that peek, and a prompt
    /// on another seat is never refused by it.
    ///
    /// **Mutation.** Drop the peek in `admit_room`: the first row is admitted and fails; peek at the staged region alone
    /// (not the one-depth tier's): the same.
    #[test]
    fn a_staged_seat_is_refused_by_name_where_the_engine_runs_no_staged_pass() {
        let mut served = staged_one_depth();
        served.engine.staged_refused = Some(crate::dense::GEMMA4_STAGED_PASS_REFUSED);
        let held = served.seats().held(0);
        let row = served.row_bytes();
        let Err(refused) = served.execute_payload(true, &payload(0, 0, &[1, 2, 3]), row) else {
            panic!("the staged seat stepped");
        };
        assert!(
            matches!(&refused, NvidiaRefusal::NotComputed(why) if why == crate::dense::GEMMA4_STAGED_PASS_REFUSED),
            "{refused:?}"
        );
        assert_eq!(served.seats().held(0), held, "nothing moved");
        assert_eq!(
            served.seats().tiered_seat(),
            Some(0),
            "still the staged seat"
        );
        // another seat is not refused by the peek
        assert!(served.refuse_a_staged_seat([1, 2]).is_ok());
        // an engine that runs the staged pass passes the peek
        let mut served = staged_one_depth();
        assert!(served.refuse_a_staged_seat([0]).is_ok());
        served.engine.staged_refused = Some(crate::dense::GEMMA4_STAGED_PASS_REFUSED);
        assert!(served.refuse_a_staged_seat([0]).is_err());
    }

    /// **The admission of a step whose seat asks its first page beside the staged request answers the wait on it before
    /// anything moves** (`admit_state_pages`, the review of bc198628f's Medium 1): over [`staged_one_depth`] with the
    /// account's free bytes held below one page's map (the fake's 1,000, so the budget check runs), a prompt on seat 1 is
    /// refused `BUSY`, recorded OTHER `staged-request: the staged request holds the room`, nothing moved; a prompt on seat 2
    /// beside seat 1 idle and holding its page (a giver) is refused `BUSY`, recorded MEMORY `records-short bytes=<N>
    /// need=state`.
    ///
    /// **Mutation.** Drop the staged read in `admit_state_pages`: the first row answers MEMORY and fails; answer the
    /// staged state whatever the idle seats hold: the second row answers the sentence and fails.
    #[test]
    fn a_steps_admission_beside_the_staged_request_waits_on_it_by_name() {
        use tenta_device::plugin::repr::RefusalReasonRepr as Reason;
        use tenta_device::plugin::status::Status;
        let admitted = |served: &mut ServedModel<FakeEngine>, seat: u32| {
            let map = served.engine.next_state_page_map_bytes();
            assert!(map > 0, "the budget check runs");
            let account = served.engine.account.clone().expect("the pool's account");
            // what the admission reads: the account's free bytes under its cap
            let free = tenta_pool_runtime::budget_free(Some(&*account));
            if free >= map {
                let grant = account.request(free - map + 1).expect("held");
                account.mapped(grant);
            }
            let row = served.row_bytes();
            let Err(answered) = served.execute_payload(true, &payload(seat, 0, &[1, 2, 3]), row)
            else {
                panic!("refused at admission");
            };
            assert_eq!(answered.status(), Status::BUSY, "{answered:?}");
            assert_eq!(served.seats().held(seat as usize), 0, "nothing moved");
            let record = tenta_device::plugin::refusal::record_of(&answered).expect("a record");
            (record.code, record.text().map(str::to_owned))
        };
        let mut served = staged_one_depth();
        assert_eq!(
            admitted(&mut served, 1),
            (
                Reason::OTHER,
                Some("staged-request: the staged request holds the room".to_owned())
            )
        );
        let mut served = staged_one_depth();
        assert_eq!(served.acquire_seat().expect("an idle giver").seat, 1);
        let (code, text) = admitted(&mut served, 2);
        assert_eq!(code, Reason::MEMORY, "{text:?}");
        let text = text.expect("a sentence");
        assert!(
            text.starts_with("records-short bytes=") && text.ends_with(" need=state"),
            "{text}"
        );
    }

    /// **A seat is retired only when it holds nothing, and a retire of a seat nobody acquired is refused**: `BUSY` with no
    /// effect while it holds positions, `INVALID` for an unacquired or already retired one; after `release_seat` the
    /// retire succeeds and the page is back.
    ///
    /// **Mutation.** Drop the held-positions check in `retire_seat`: the first refusal is not seen.
    #[test]
    fn a_seat_in_use_is_not_retired_and_one_nobody_acquired_is_invalid() {
        let mut served = served(2, 8, 4);
        assert!(
            served
                .retire_seat(0)
                .is_err_and(|e| e.status() == Status::INVALID)
        );
        let seat = served.acquire_seat().expect("a seat").seat;
        let mut presence = vec![0_u8; 1];
        let room = served.row_bytes();
        served
            .decode_batched(&[step(seat, 1, 0)], &mut presence, room)
            .expect("a step");
        let busy = served.retire_seat(seat).expect_err("in use");
        assert_eq!(busy.status(), Status::BUSY);
        assert_eq!(
            served.engine.holders.borrow().len(),
            1,
            "a refused retire gave the page"
        );
        served.release_seat(seat).expect("released");
        assert_eq!(
            served.engine.holders.borrow().len(),
            1,
            "an acquired seat keeps its page across a release"
        );
        served
            .retire_seat(seat)
            .expect("retired once it holds nothing");
        assert!(served.engine.holders.borrow().is_empty());
        assert!(
            served
                .retire_seat(seat)
                .is_err_and(|e| e.status() == Status::INVALID)
        );
    }

    /// **A word that uses a seat nobody acquired acquires it (hosts that do not call the group serve as before), and a
    /// step that needs a page the pool has not is `BUSY` before anything moves**: the running seats keep their positions.
    ///
    /// **Mutation.** Drop `admit_state_pages` from the decode admission: the dry step fails after it began and the
    /// running seat's positions are forgotten.
    #[test]
    fn a_step_acquires_its_seat_and_a_dry_pool_refuses_it_before_anything_moves() {
        let mut served = served(3, 12, 4);
        served.engine.pages = Some(2);
        let mut presence = vec![0_u8; 1];
        let room = served.row_bytes();
        served
            .decode_batched(&[step(0, 1, 0)], &mut presence, room)
            .expect("an implicit acquire");
        assert_eq!(
            served.acquire_seat().expect("an answer").seat,
            1,
            "seat 0 was acquired by its step"
        );
        let mut presence = vec![0_u8; 2];
        let refused = served
            .decode_batched(&[step(0, 2, 1), step(2, 1, 0)], &mut presence, 2 * room)
            .expect_err("no page for seat 2");
        assert_eq!(refused.status(), Status::BUSY);
        assert!(presence.iter().all(|byte| *byte == 0));
        assert_eq!(
            served.seats().held(0),
            1,
            "the running seat lost its positions"
        );
        let mut presence = vec![0_u8; 1];
        served
            .decode_batched(&[step(0, 2, 1)], &mut presence, room)
            .expect("the running seat continues");
        served.release_seat(0).expect("released");
        assert!(
            !served.engine.holders.borrow().contains(&0),
            "a seat a step took gives its page back at the release"
        );
    }

    /// **A decode batch of more seats than the engine's pass is cut into calls, and every row is the row it is alone**:
    /// seven seats over a pass of two rows answer, in step order, the logits each seat answers stepped by itself.
    ///
    /// **Mutation.** Read every call's rows into the first rows of the destination, or step the cut batch's calls
    /// with the rows of the whole batch: this fails.
    #[test]
    fn a_batch_wider_than_the_pass_is_cut_into_calls_with_the_rows_it_has_alone() {
        let steps: Vec<BatchedStepRepr> = (0..7).map(|seat| step(seat, seat % 8, 0)).collect();
        let mut wide = served(7, 28, 2);
        let mut presence = vec![0_u8; 7];
        let room = 7 * wide.row_bytes();
        let together = wide
            .decode_batched(&steps, &mut presence, room)
            .expect("a batch");
        assert!(presence.iter().all(|byte| *byte == 1));
        assert!(wide.engine().calls.len() >= 4, "{:?}", wide.engine().calls);
        assert!(wide.engine().calls.iter().all(|(rows, _)| *rows <= 2));
        for (at, one) in steps.iter().enumerate() {
            let mut alone = served(7, 28, 2);
            let mut mark = vec![0_u8; 1];
            let row = alone
                .decode_batched(std::slice::from_ref(one), &mut mark, alone.row_bytes())
                .expect("one step");
            assert_eq!(
                together[at * VOCABULARY..(at + 1) * VOCABULARY],
                row[..],
                "seat {at}"
            );
        }
    }

    /// **A prefill chunk answers its last token's logits and the seat continues where it ends**:
    /// a decode after it steps the next position over the whole history; a chunk wider than the
    /// engine's rows runs in passes.
    ///
    /// **Mutation.** Answer the first row's logits, leave the seat where the chunk began, or step a
    /// chunk wider than the engine's rows in one call: this fails.
    #[test]
    fn a_prefill_chunk_then_decode_continues_at_the_right_position() {
        let mut served = served(2, 8, 16);
        let row = served.row_bytes();
        let tokens: Vec<u32> = (0..20).map(|n| n % 8).collect();
        let logits = served
            .execute_payload(true, &payload(1, 0, &tokens), row)
            .expect("a chunk");
        assert_eq!(logits[..4], [1.0, 19.0, 3.0, 20.0], "the last token's row");
        assert_eq!(
            served.engine().calls,
            [(16, 16), (4, 4)],
            "passes of the engine's rows"
        );
        assert_eq!(served.seats().held(1), 20);
        assert_eq!(served.seats().held_blocks(1), 2);
        let mut presence = [0_u8; 1];
        let next = served
            .decode_batched(&[step(1, 6, 20)], &mut presence, row)
            .expect("the next token");
        assert_eq!(next[..4], [1.0, 20.0, 6.0, 21.0]);
        // A second chunk from where the seat stands.
        let more = served.prefill(1, 21, &[1, 2, 3], row).expect("a chunk");
        assert_eq!(more[..4], [1.0, 23.0, 3.0, 24.0]);
        assert!(served.prefill(1, 0, &[1], row - 4).is_err(), "not one row");
    }

    /// **A step that skips or rewinds positions is refused**; a start again at zero zeroes the
    /// seat's state and runs.
    ///
    /// **Mutation.** Let a step past where its seat stands through, or start again without
    /// zeroing the state: this fails.
    #[test]
    fn a_step_that_skips_positions_is_refused() {
        let mut served = served(1, 4, 16);
        let row = served.row_bytes();
        served.prefill(0, 0, &[1, 2, 3, 4], row).expect("a chunk");
        let mut presence = [0_u8; 1];
        assert!(
            served
                .decode_batched(&[step(0, 1, 5)], &mut presence, row)
                .is_err()
        );
        assert!(
            served
                .decode_batched(&[step(0, 1, 2)], &mut presence, row)
                .is_err()
        );
        assert!(served.prefill(0, 6, &[1], row).is_err());
        assert!(
            served.prefill(0, 4, &[1; 61], row).is_err(),
            "past the window"
        );
        assert_eq!(served.seats().held(0), 4);
        let resets = served.engine().resets.borrow().len();
        let again = served
            .decode_batched(&[step(0, 7, 0)], &mut presence, row)
            .expect("from zero");
        assert_eq!(again[..4], [0.0, 0.0, 7.0, 1.0], "a fresh history");
        assert_eq!(served.engine().resets.borrow().len(), resets + 1);
        assert_eq!(served.seats().held(0), 1);
    }

    /// **A failed engine step leaves its seats holding nothing**, so only a start at zero runs next,
    /// and it crosses as a lost device.
    #[test]
    fn a_failed_step_forgets_where_its_seats_stood() {
        let mut served = served(1, 4, 16);
        let row = served.row_bytes();
        served.prefill(0, 0, &[1, 2], row).expect("a chunk");
        served.engine.fail_next = true;
        assert!(matches!(
            served.prefill(0, 2, &[3], row),
            Err(NvidiaRefusal::Driver {
                call: "engine-step",
                ..
            })
        ));
        assert_eq!(served.seats().held(0), 0);
        assert!(served.prefill(0, 2, &[3], row).is_err());
        served.prefill(0, 0, &[3], row).expect("from zero");
    }

    /// **The speech words' seat semantics** (ABI 31 group 32, ADR-0060): a seat with no region refuses a decode;
    /// the encoder is refused for a window of another shape and `BUSY` on a seat that already holds a region; a cut to
    /// zero keeps the region, so a window's decode can be retried; `drop_cross` and `release_seat` give it back, the
    /// other seat's region untouched.
    ///
    /// **Mutation.** Let a decode run without a region, drop the region on a cut to zero, or leave it after a
    /// release: this fails.
    #[test]
    fn the_speech_words_keep_a_seats_region_until_it_is_dropped() {
        let mut served = served(2, 8, 16);
        served.engine.speech = true;
        served.engine.cross = vec![false; 2];
        let row = served.row_bytes();
        let window = vec![0.0_f32; 80 * 3000];
        let region = served.cross_region();
        assert_eq!(
            (
                region.needs_cross,
                region.bins,
                region.frames,
                region.cross_positions,
                region.bytes
            ),
            (1, 80, 3000, 1500, 24_000_000)
        );
        // no region, no decode; a window of another shape or a seat outside the workspace is refused
        assert!(served.prefill(0, 0, &[1, 2], row).is_err());
        assert!(
            served
                .encode_features(0, 81, 3000, &vec![0.0; 81 * 3000])
                .is_err()
        );
        assert!(
            served
                .encode_features(0, 80, 2999, &vec![0.0; 80 * 2999])
                .is_err()
        );
        assert!(served.encode_features(0, 80, 3000, &window[1..]).is_err());
        assert!(served.encode_features(9, 80, 3000, &window).is_err());
        assert!(!served.engine().has_cross(0));
        // one window encoded, a second refused while the region stands
        assert_eq!(
            served
                .encode_features(0, 80, 3000, &window)
                .expect("encoded"),
            1500
        );
        assert!(matches!(
            served.encode_features(0, 80, 3000, &window),
            Err(NvidiaRefusal::StillHeld(_))
        ));
        served
            .prefill(0, 0, &[1, 2, 3], row)
            .expect("a decode on the region");
        assert!(matches!(
            served.encode_features(0, 80, 3000, &window),
            Err(NvidiaRefusal::StillHeld(_))
        ));
        // a cut to zero keeps the region: the same window's decode starts again
        served.truncate_seat(0, 0).expect("cut");
        assert!(served.engine().has_cross(0));
        served.prefill(0, 0, &[1, 2, 3], row).expect("the retry");
        // the other seat is its own: it has no region
        assert!(served.prefill(1, 0, &[1], row).is_err());
        served
            .encode_features(1, 80, 3000, &window)
            .expect("seat 1 encoded");
        // drop_cross releases the region and the positions
        served.drop_cross(0).expect("dropped");
        assert!(!served.engine().has_cross(0));
        assert_eq!(served.seats().held(0), 0);
        assert!(served.engine().has_cross(1));
        assert!(served.prefill(0, 0, &[1], row).is_err());
        served
            .encode_features(0, 80, 3000, &window)
            .expect("re-encoded after the drop");
        // release_seat gives the seat back whole, region included
        served.prefill(1, 0, &[1, 2], row).expect("seat 1 decodes");
        served.release_seat(1).expect("released");
        assert!(!served.engine().has_cross(1));
        assert!(served.engine().has_cross(0));
        assert!(served.prefill(1, 0, &[1], row).is_err());
    }

    /// **The image words' admission** (ABI 37, ADR-0065): the region of a tower describes image windows that append, an
    /// image window is refused by a speech encoder and a mel window by a tower, a grid that does not multiply, a patch
    /// vector of another width and a buffer of another length are refused before the encoder runs, and a second window
    /// appends to a region that stands (a speech region does not).
    ///
    /// **Mutation.** Let the mel path run on an image model, skip the grid product or treat a standing region as busy for
    /// an appending model: this fails.
    #[test]
    fn the_image_words_append_windows_and_refuse_what_the_region_does_not_describe() {
        let mut speech = served(2, 8, 16);
        speech.engine.speech = true;
        let mut tower = served(2, 8, 16);
        tower.engine.images = true;
        let served = &mut tower;
        let region = served.cross_region();
        region.admit().expect("a region the host admits");
        assert_eq!(
            (region.bins, region.frames, region.row_width),
            (768, 16_384, 5120)
        );
        assert_eq!(region.flags, 7);
        let window = vec![0.0_f32; 768 * 48];
        assert!(
            served.encode_features(0, 768, 48, &window).is_err(),
            "a mel window"
        );
        assert!(
            served
                .encode_image(0, (767, 48), (8, 6), &window[..767 * 48])
                .is_err()
        );
        assert!(served.encode_image(0, (768, 48), (7, 6), &window).is_err());
        assert!(
            served
                .encode_image(0, (768, 48), (8, 6), &window[1..])
                .is_err()
        );
        assert!(
            served
                .encode_image(0, (768, 16_385), (16_385, 1), &window)
                .is_err()
        );
        assert!(served.encode_image(9, (768, 48), (8, 6), &window).is_err());
        // refused before the engine runs: an odd grid, a value half precision cannot hold, a region past its rows
        assert!(
            served
                .encode_image(0, (768, 49), (7, 7), &vec![0.0; 768 * 49])
                .is_err()
        );
        let mut huge = window.clone();
        huge[5] = 70_000.0;
        assert!(served.encode_image(0, (768, 48), (8, 6), &huge).is_err());
        huge[5] = f32::NAN;
        assert!(served.encode_image(0, (768, 48), (8, 6), &huge).is_err());
        assert!(!served.engine().has_cross(0));
        assert_eq!(
            served
                .encode_image(0, (768, 48), (8, 6), &window)
                .expect("first"),
            12
        );
        assert_eq!(
            served
                .encode_image(0, (768, 48), (6, 8), &window)
                .expect("second"),
            12
        );
        // 4,096 rows is the whole region: a 128 x 128 grid fills it, after which no window fits
        let big = vec![0.0_f32; 768 * 16_384];
        assert!(
            served
                .encode_image(0, (768, 16_384), (128, 128), &big)
                .is_err(),
            "24 rows are held, the region has room for 4,072"
        );
        served.drop_cross(0).expect("dropped");
        assert!(!served.engine().has_cross(0));
        assert_eq!(
            served
                .encode_image(0, (768, 16_384), (128, 128), &big)
                .expect("the whole region"),
            4096
        );
        assert!(
            served
                .encode_image(0, (768, 4), (2, 2), &window[..768 * 4])
                .is_err()
        );
        served.drop_cross(0).expect("dropped");
        // a speech model refuses an image window
        assert!(speech.encode_image(0, (768, 48), (8, 6), &window).is_err());
    }

    /// **Dropping a tower seat's region frees it for the next request even while the text seat it was paired with still
    /// stands on its old prompt**: the host drops the region and encodes the next windows before it resets that text seat.
    ///
    /// **Mutation.** Leave the count alone in `drop_cross`: the encode after the drop is refused `BUSY` (the first HTTP image
    /// request worked and every later one failed).
    #[test]
    fn a_dropped_region_forgets_what_the_paired_text_seat_consumed() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let mut tower = served(2, 8, 16);
        tower.engine.images = true;
        let counts = std::sync::Arc::new(vec![AtomicUsize::new(0), AtomicUsize::new(0)]);
        tower
            .set_consumed_view(Some(counts.clone()))
            .expect("paired");
        let window = vec![0.0_f32; 768 * 48];
        assert_eq!(
            tower
                .encode_image(0, (768, 48), (8, 6), &window)
                .expect("first"),
            12
        );
        counts[0].store(12, Ordering::Release);
        assert!(matches!(
            tower.encode_image(0, (768, 48), (8, 6), &window),
            Err(NvidiaRefusal::StillHeld(_))
        ));
        tower.drop_cross(0).expect("dropped");
        assert_eq!(counts[0].load(Ordering::Acquire), 0);
        assert_eq!(
            tower
                .encode_image(0, (768, 48), (8, 6), &window)
                .expect("again"),
            12
        );
    }

    /// A tower of `seats` seats over a region pool of `pool_blocks` blocks (16 rows each), `max_blocks` blocks a seat at the most.
    fn served_tower(
        seats: usize,
        pool_blocks: usize,
        max_blocks: usize,
    ) -> ServedModel<FakeEngine> {
        let limits = EngineLimits {
            seats,
            pool_blocks,
            max_blocks,
            max_rows: 16,
            verify_lanes: seats,
            state_pages: 0,
            attention_accumulate: None,
        };
        let mut engine = FakeEngine::new(seats);
        engine.images = true;
        engine.pooled = true;
        ServedModel::new(engine, &small_shape(), &limits).expect("a served tower")
    }

    /// **A refused image window leaves nothing held** (the "nothing taken" rule): a window whose table row the card
    /// cannot map, or that the engine refuses, gives back every block it mapped, whether the seat held no rows (it is
    /// released whole) or was appending (it is cut back to the rows it had). **Mutation.** Keep the blocks on either
    /// refusal, or give back only a seat that held nothing: this fails.
    #[test]
    fn a_refused_image_window_gives_back_the_blocks_it_mapped() {
        let mut tower = served_tower(2, 6, 4);
        let window = |rows_w: u32, rows_h: u32| vec![0.0_f32; 768 * (rows_w * rows_h) as usize];
        // seat 0 holds 16 rows (one block), then an appended window of 32 rows (two blocks more) is refused by the engine
        tower
            .encode_image(0, (768, 64), (8, 8), &window(8, 8))
            .expect("seat 0");
        assert_eq!(tower.seats.free_blocks(), 5);
        tower.engine.fail_image = true;
        tower
            .encode_image(0, (768, 128), (16, 8), &window(16, 8))
            .expect_err("the engine refused");
        assert_eq!(
            tower.seats.free_blocks(),
            5,
            "the appended window's blocks went back"
        );
        assert_eq!(tower.seats.held(0), 16);
        // seat 1 holds nothing and its table row is refused: released whole, nothing held
        tower.engine.fail_table_row = true;
        tower
            .encode_image(1, (768, 64), (8, 8), &window(8, 8))
            .expect_err("the table row was refused");
        assert_eq!(
            tower.seats.free_blocks(),
            5,
            "the new seat's block went back"
        );
        assert_eq!(tower.seats.held_blocks(1), 0);
        // and both are served afterwards
        assert_eq!(
            tower
                .encode_image(1, (768, 64), (8, 8), &window(8, 8))
                .expect("seat 1"),
            16
        );
    }

    /// **The region is one pool the seats share** (ABI 37 region, ADR-0065): a seat holds the blocks its images need and no
    /// more, a seat that finds the pool dry is refused `BUSY` by name (`tower-region-exhausted`) and is served once another
    /// seat gives its blocks back with `drop_cross` (which a second time, or at a release, is a no-op), an image that no pool
    /// of this size could ever hold is `INVALID`, and the number of seats costs nothing.
    ///
    /// **Mutation.** Take blocks per seat instead of from the pool, leave the blocks mapped after `drop_cross`, or answer the
    /// dry pool as invalid: this fails.
    #[test]
    fn the_region_rows_come_from_one_pool_the_seats_share() {
        // 6 blocks of 16 rows over 5 seats; a seat holds 4 blocks (64 rows) at the most
        let mut tower = served_tower(5, 6, 4);
        let window = |rows_w: u32, rows_h: u32| vec![0.0_f32; 768 * (rows_w * rows_h) as usize];
        // 16 x 12 patches = 48 rows = 3 blocks
        assert_eq!(
            tower
                .encode_image(0, (768, 192), (16, 12), &window(16, 12))
                .expect("seat 0"),
            48
        );
        assert_eq!(tower.seats.free_blocks(), 3);
        assert_eq!(
            tower
                .encode_image(1, (768, 192), (16, 12), &window(16, 12))
                .expect("seat 1"),
            48
        );
        assert_eq!(tower.seats.free_blocks(), 0);
        // a third seat finds no room: BUSY, named, with nothing mapped
        let dry = tower
            .encode_image(2, (768, 48), (8, 6), &window(8, 6))
            .expect_err("dry pool");
        assert!(
            matches!(
                dry,
                NvidiaRefusal::TowerRegionExhausted { wanted: 1, free: 0 }
            ),
            "{dry}"
        );
        assert_eq!(dry.status(), Status::BUSY);
        assert!(dry.to_string().contains("tower-region-exhausted"));
        assert_eq!(tower.engine().region_rows(2), 0);
        // seat 0 gives its blocks back; seat 2 is served, and the drop again is a no-op
        tower.drop_cross(0).expect("dropped");
        tower.drop_cross(0).expect("dropped again");
        assert_eq!(tower.seats.free_blocks(), 3);
        assert_eq!(
            tower
                .encode_image(2, (768, 48), (8, 6), &window(8, 6))
                .expect("seat 2"),
            12
        );
        // a second window appends to the blocks the seat holds, and takes a new block only when it must
        assert_eq!(tower.seats.held_blocks(2), 1);
        assert_eq!(
            tower
                .encode_image(2, (768, 48), (8, 6), &window(8, 6))
                .expect("appended"),
            12
        );
        assert_eq!(tower.seats.held_blocks(2), 2);
        // an image past the rows a seat may hold, or past the whole pool, is invalid and takes nothing
        let wide = tower
            .encode_image(3, (768, 320), (20, 16), &window(20, 16))
            .expect_err("80 rows against 64");
        assert_eq!(wide.status(), Status::INVALID, "{wide}");
        assert_eq!(tower.seats.held_blocks(3), 0);
        let mut small = served_tower(2, 2, 4);
        let beyond = small
            .encode_image(0, (768, 192), (16, 12), &window(16, 12))
            .expect_err("3 blocks against a pool of 2");
        assert_eq!(beyond.status(), Status::INVALID, "{beyond}");
        assert!(
            beyond.to_string().contains("tower-region-too-large"),
            "{beyond}"
        );
        // a tower seat is cut to nothing or not at all
        assert!(tower.truncate_seat(2, 5).is_err());
        assert_eq!(tower.engine().region_rows(2), 24);
        let before = tower.seats.free_blocks();
        tower.truncate_seat(2, 0).expect("cut to nothing");
        assert_eq!(tower.engine().region_rows(2), 0);
        assert_eq!(tower.seats.free_blocks(), before + 2);
        // the release of every seat returns everything
        for seat in 0..5 {
            tower.release_seat(seat).expect("released");
        }
        assert_eq!(tower.seats.free_blocks(), 6);
    }

    /// **A pairing, its repeat and a detach are answered only on empty seats** (`tower_attachment_check`): while a seat holds
    /// positions the model refuses `attach-busy`, `INVALID` by name, and answers again once the seat is cut to nothing.
    ///
    /// **Mutation.** Let `ensure_no_positions` ignore the held seat, or answer `BUSY`: this fails.
    #[test]
    fn a_pairing_is_refused_by_name_while_a_seat_holds_positions() {
        let mut served = served(2, 8, 16);
        let row = served.row_bytes();
        served.ensure_no_positions().expect("empty seats");
        served
            .prefill(1, 0, &[1, 2, 3], row)
            .expect("a seat holds positions");
        let refusal = served.ensure_no_positions().expect_err("attach-busy");
        assert!(refusal.to_string().contains("attach-busy"), "{refusal}");
        assert_eq!(refusal.status(), Status::INVALID);
        served.truncate_seat(1, 0).expect("cut to nothing");
        served.ensure_no_positions().expect("empty seats again");
    }

    /// **A model with no cross-attention answers its region as none, refuses the speech encoder and releases like any
    /// seat** (ABI 31 group 32).
    ///
    /// **Mutation.** Answer `needs_cross` for an engine with no region, or let the encoder run on a model that has none:
    /// this fails.
    #[test]
    fn a_model_with_no_cross_attention_answers_no_region_and_refuses_the_encoder() {
        let mut served = served(2, 8, 16);
        let region = served.cross_region();
        assert_eq!(
            (
                region.needs_cross,
                region.bins,
                region.frames,
                region.cross_positions,
                region.bytes
            ),
            (0, 0, 0, 0, 0)
        );
        assert!(
            served
                .encode_features(0, 80, 3000, &vec![0.0; 80 * 3000])
                .is_err()
        );
        let row = served.row_bytes();
        served.prefill(0, 0, &[1; 20], row).expect("a chunk");
        served
            .drop_cross(0)
            .expect("a drop releases the seat's positions");
        assert_eq!(served.seats().held(0), 0);
        assert_eq!(served.seats().free_blocks(), 8);
    }

    /// **A dense engine's seat (no snapshot page) is cut to any position**; the continuation from the cut is the
    /// card's check (the fake folds a history, not rows).
    ///
    /// **Mutation.** Build the pool with `rewinds` false for every model: this fails (the host's partial
    /// cut answered `INVALID`, HTTP 500 on a repeated prompt).
    #[test]
    fn a_rewinding_engines_seat_takes_a_partial_cut() {
        let mut served = served(2, 8, 16);
        served.seats.set_rewinds(true);
        let row = served.row_bytes();
        served.prefill(0, 0, &[1; 20], row).expect("a chunk");
        assert_eq!(served.truncate_seat(0, 10).expect("a partial cut"), 1);
        assert_eq!(served.seats().held(0), 10);
    }

    /// **Release gives every block back, zeroes the seat's state and its occupancy**; truncation
    /// cuts to zero or where the seat stands only, zeroing the state on a cut to zero.
    ///
    /// **Mutation.** Keep a released seat's blocks or state, or let a cut between zero and the
    /// held positions through: this fails.
    #[test]
    fn release_zeroes_and_truncation_never_rewinds() {
        let mut served = served(2, 8, 16);
        let row = served.row_bytes();
        served.prefill(0, 0, &[1; 20], row).expect("a chunk");
        assert!(served.truncate_seat(0, 10).is_err());
        assert_eq!(served.truncate_seat(0, 20).expect("where it stands"), 0);
        assert_eq!(served.seats().held(0), 20);
        let resets = served.engine().resets.borrow().len();
        assert_eq!(served.truncate_seat(0, 0).expect("to zero"), 2);
        assert_eq!(served.engine().resets.borrow().len(), resets + 1);
        assert_eq!(served.seats().free_blocks(), 8);

        served.prefill(1, 0, &[2; 33], row).expect("three blocks");
        assert_eq!(served.seats().free_blocks(), 5);
        assert_ne!(served.last_step_occupancy(1).expect("seat"), u64::MAX);
        served.release_seat(1).expect("released");
        assert_eq!(served.seats().free_blocks(), 8);
        assert_eq!(served.seats().held(1), 0);
        assert_eq!(served.last_step_occupancy(1).expect("seat"), u64::MAX);
        assert_eq!(served.engine().resets.borrow().last(), Some(&1));
        assert!(
            served.engine().history.borrow()[1].is_empty(),
            "state zeroed"
        );
    }

    /// **The capacity words read the pool, and every prefix word is a miss.**
    #[test]
    fn capacity_figures_and_prefix_misses() {
        let mut served = served(2, 8, 16);
        let row = served.row_bytes();
        served.prefill(0, 0, &[1; 17], row).expect("two blocks");
        let policy = WorkspacePolicyRepr {
            struct_size: std::mem::size_of::<WorkspacePolicyRepr>(),
            pool_kind: WorkspacePolicyRepr::POOL_POSITIONS,
            pool_reserved: 0,
            pool_value: 128,
            weights_on_card_kind: 0,
            weights_on_card_value: 0,
            kv_in_host: 0,
            seats: 2,
            seats_reserved: 0,
            selected_context: 64,
            prefill_chunk_tokens: 16,
        };
        let (capacity, report) = served.seat_capacity(0, &policy).expect("figures");
        assert_eq!((capacity.held_blocks, capacity.pool_blocks), (2, 8));
        assert_eq!(capacity.prefix_bytes_per_block, 0);
        assert_eq!(
            (report.blocks, report.free, report.asked_value),
            (8, 6, 128)
        );
        assert_eq!(report.cache_bytes, served.seats().cache_bytes());
        assert_eq!(served.prefix_miss(1).expect("a miss"), 0);
        assert!(served.prefix_miss(2).is_err());
        served.set_prefix_store_budget(0, 4096).expect("set");
        assert_eq!(served.prefix_store_budget(), 4096);
        assert_eq!(served.last_step_occupancy(1).expect("seat"), u64::MAX);
    }

    /// **A seat's capacity names the least prefill chunk its program states** (the host pads an opening by it): Gemma 4's
    /// program 256 rows ([`crate::plugin::placement::prompt_cut_grid`]), every other program none (zero, so the host keeps
    /// its configured chunk).
    ///
    /// **Mutation.** Leave `minimum_prefill_chunk` as the seats' figures answer it in `seat_capacity`: Gemma 4's capacity
    /// states no least chunk and this fails.
    #[test]
    fn the_capacity_names_the_least_prefill_chunk_of_its_program() {
        for (gemma4, chunk) in [(true, 256), (false, 0)] {
            let mut served = served(2, 8, 16);
            served.engine.cut_grid = crate::plugin::placement::prompt_cut_grid(gemma4);
            let policy = WorkspacePolicyRepr {
                struct_size: std::mem::size_of::<WorkspacePolicyRepr>(),
                pool_kind: WorkspacePolicyRepr::POOL_POSITIONS,
                pool_reserved: 0,
                pool_value: 128,
                weights_on_card_kind: 0,
                weights_on_card_value: 0,
                kv_in_host: 0,
                seats: 2,
                seats_reserved: 0,
                selected_context: 64,
                prefill_chunk_tokens: 1024,
            };
            let (capacity, _) = served.seat_capacity(0, &policy).expect("figures");
            assert_eq!(capacity.minimum_prefill_chunk, chunk, "gemma4={gemma4}");
        }
    }

    /// **The binding decides the framing and the pair**; a payload is exactly its header and
    /// tokens.
    #[test]
    fn bindings_and_payload_framing() {
        let mut bindings = ExecutableBindings::default();
        assert_eq!(bindings.bind(7, 1, 2), None);
        bindings.admit(7, 1, 2).expect("bound");
        assert!(bindings.admit(7, 1, 3).is_err());
        assert!(bindings.admit(8, 1, 2).is_err());
        assert_eq!(bindings.bind(7, 4, 5), Some((1, 2)));
        assert_eq!(bindings.forget_model(4), 1);
        assert_eq!(bindings.bound(7), None);
        bindings.bind(9, 1, 2);
        bindings.forget_executable(9);
        assert!(bindings.admit(9, 1, 2).is_err());

        assert_eq!(
            decode_step_payload(&payload(3, 40, &[7, 8])).expect("TFS2"),
            (Some(3), 40, vec![7, 8])
        );
        let mut extra = payload(3, 40, &[7]);
        extra.push(0);
        assert!(decode_step_payload(&extra).is_err());
        let mut reserved = payload(3, 40, &[7]);
        reserved[STEP_PAYLOAD_SEAT_RESERVED_OFFSET] = 1;
        assert!(decode_step_payload(&reserved).is_err());
        assert!(decode_step_payload(&payload(3, 0, &[])).is_err());
        assert_eq!(step_seat(true, Some(3)), Ok(3));
        assert_eq!(step_seat(false, None), Ok(0));
        assert!(step_seat(true, None).is_err());
        assert!(step_seat(false, Some(1)).is_err());
    }

    // ---- groups 28 and 29 ------------------------------------------------------------------------

    fn share_of(slot: u32, handle: u64, positions: u64, tenant: u64) -> PrefixShareRepr {
        use tenta_device::plugin::repr::{ModelHandle, SecurityEnvelope, WorkspaceHandle};
        PrefixShareRepr {
            struct_size: std::mem::size_of::<PrefixShareRepr>(),
            security: SecurityEnvelope {
                security_context: 1,
                tenant: 1,
            },
            device_incarnation: 1,
            model: ModelHandle::new(1, 1),
            workspace: WorkspaceHandle::new(1, 1),
            slot,
            scope: PrefixShareRepr::SCOPE_TENANT,
            handle,
            positions,
            owner_tenant: tenant,
            owner_context: 9,
        }
    }

    /// A model over a pool of 64 blocks with windows of 32, three seats, the budget for two pages, and a seat 0 that
    /// has taken `positions` prompt tokens.
    fn served_with_prompt(positions: usize) -> ServedModel<FakeEngine> {
        let limits = EngineLimits {
            seats: 3,
            pool_blocks: 64,
            max_blocks: 32,
            max_rows: 16,
            verify_lanes: 3,
            state_pages: 0,
            attention_accumulate: None,
        };
        let mut served =
            ServedModel::new(FakeEngine::new(3), &small_shape(), &limits).expect("served");
        served.set_snapshot_budget(0, 128).expect("a budget");
        let row = served.row_bytes();
        let tokens: Vec<u32> = (0..positions).map(|n| (n % 8) as u32).collect();
        served
            .execute_payload(true, &payload(0, 0, &tokens), row)
            .expect("a prompt");
        served
    }

    fn transfer_of(
        share: PrefixShareRepr,
        offset: u64,
        image_bytes: u64,
    ) -> tenta_device::plugin::repr::PrefixTransferRepr {
        tenta_device::plugin::repr::PrefixTransferRepr {
            struct_size: std::mem::size_of::<tenta_device::plugin::repr::PrefixTransferRepr>(),
            share,
            offset,
            image_bytes,
        }
    }

    fn chunk_of(slot: u32, decides: bool, first: u64, len: usize, seed: u32) -> PrefillChunkIn {
        PrefillChunkIn {
            slot,
            decides,
            decode_row: false,
            first,
            tokens: (0..len as u32).map(|n| (seed + n * 3) % 8).collect(),
            prompt_end: first + len as u64,
        }
    }

    /// **Chunks of one length share a pass, others have their own; every row is the lone prefill's; a refusal before
    /// the dispatch moves nothing and a fault after it is `PrefillRowsPartial`.**
    #[test]
    fn a_batched_prefill_is_each_chunks_own_prefill() {
        let mut together = served(5, 20, 16);
        let mut alone = served(5, 20, 16);
        let chunks = vec![
            chunk_of(0, true, 0, 4, 1),
            chunk_of(1, true, 0, 4, 2),
            chunk_of(2, false, 0, 3, 3),
            chunk_of(3, true, 0, 4, 4),
        ];
        let mut rows = vec![vec![0.0f32; VOCABULARY]; 3];
        let mut views: Vec<&mut [f32]> = rows.iter_mut().map(Vec::as_mut_slice).collect();
        assert_eq!(together.prefill_rows(&chunks, &mut views), Ok(3));
        let row = alone.row_bytes();
        let mut next = 0;
        for chunk in &chunks {
            let lone = alone
                .prefill(chunk.slot, chunk.first, &chunk.tokens, row)
                .expect("a lone chunk");
            if chunk.decides {
                assert_eq!(rows[next], lone, "seat {}", chunk.slot);
                next += 1;
            }
            assert_eq!(
                together.seats().held(chunk.slot as usize),
                chunk.tokens.len()
            );
        }
        // the three chunks of four rows went in one pass, the chunk of three in another
        assert_eq!(together.engine.calls, vec![(12, 4), (3, 3)]);

        // a second chunk continues each seat where it stands
        let more = vec![chunk_of(0, true, 4, 2, 5), chunk_of(1, true, 4, 2, 6)];
        let mut rows = vec![vec![0.0f32; VOCABULARY]; 2];
        let mut views: Vec<&mut [f32]> = rows.iter_mut().map(Vec::as_mut_slice).collect();
        assert_eq!(together.prefill_rows(&more, &mut views), Ok(2));
        for (place, chunk) in more.iter().enumerate() {
            let lone = alone
                .prefill(chunk.slot, chunk.first, &chunk.tokens, row)
                .expect("a lone chunk");
            assert_eq!(rows[place], lone);
        }

        // a refusal before any dispatch: a seat named twice, a position the seat does not stand at
        let calls = together.engine.calls.len();
        let mut one = [vec![0.0f32; VOCABULARY]];
        let mut views: Vec<&mut [f32]> = one.iter_mut().map(Vec::as_mut_slice).collect();
        let twice = vec![chunk_of(3, true, 4, 2, 1), chunk_of(3, false, 6, 2, 1)];
        assert!(together.prefill_rows(&twice, &mut views).is_err());
        let wrong = vec![chunk_of(4, false, 0, 2, 1), chunk_of(3, true, 9, 2, 1)];
        assert!(together.prefill_rows(&wrong, &mut views).is_err());
        assert_eq!(together.engine.calls.len(), calls, "nothing ran");
        assert_eq!(together.seats().held(4), 0);

        // a fault inside a pass is partial
        together.engine.fail_next = true;
        let fault = vec![chunk_of(4, true, 0, 2, 1)];
        assert!(matches!(
            together.prefill_rows(&fault, &mut views),
            Err(NvidiaRefusal::PrefillRowsPartial(_))
        ));
    }

    /// **Chunks of different lengths on an engine that folds runs in place run as one pass; each deciding chunk's row
    /// (a decode row is a deciding chunk of one token) is its lone word's; a drafter attached changes nothing (`step_runs` feeds its context).**
    #[test]
    fn chunks_of_different_lengths_run_as_one_mixed_pass() {
        let mut together = served(5, 20, 16);
        together.engine.mixed = true;
        let mut alone = served(5, 20, 16);
        // two seats already hold four tokens; the call carries a decode row, a prompt chunk and a short chunk
        for slot in [0u32, 1] {
            let chunk = chunk_of(slot, true, 0, 4, slot + 1);
            for served in [&mut together, &mut alone] {
                served
                    .prefill(chunk.slot, chunk.first, &chunk.tokens, served.row_bytes())
                    .expect("a prefix");
            }
        }
        let chunks = vec![
            chunk_of(0, true, 4, 1, 7),
            chunk_of(2, true, 0, 6, 8),
            chunk_of(1, false, 4, 3, 9),
            chunk_of(3, true, 0, 1, 10),
        ];
        let calls = together.engine.calls.len();
        let mut rows = vec![vec![0.0f32; VOCABULARY]; 3];
        let mut views: Vec<&mut [f32]> = rows.iter_mut().map(Vec::as_mut_slice).collect();
        assert_eq!(together.prefill_rows(&chunks, &mut views), Ok(3));
        assert_eq!(together.engine.calls.len(), calls + 1, "one pass");
        assert_eq!(together.engine.calls.last(), Some(&(11, 0)));
        let row = alone.row_bytes();
        let mut next = 0;
        for chunk in &chunks {
            let lone = alone
                .prefill(chunk.slot, chunk.first, &chunk.tokens, row)
                .expect("a lone chunk");
            if chunk.decides {
                assert_eq!(rows[next], lone, "seat {}", chunk.slot);
                next += 1;
            }
            assert_eq!(
                together.seats().held(chunk.slot as usize),
                chunk.first as usize + chunk.tokens.len()
            );
        }
        // a drafter attached folds the same way: the engine's runs feed its context
        together.engine.drafter = true;
        let calls = together.engine.calls.len();
        let again = vec![chunk_of(0, true, 5, 1, 1), chunk_of(2, true, 6, 2, 2)];
        let mut rows = vec![vec![0.0f32; VOCABULARY]; 2];
        let mut views: Vec<&mut [f32]> = rows.iter_mut().map(Vec::as_mut_slice).collect();
        assert_eq!(together.prefill_rows(&again, &mut views), Ok(2));
        assert_eq!(
            together.engine.calls.len(),
            calls + 1,
            "one pass with a drafter attached"
        );
        // a seat with a verify run pending is refused before anything moves
        together.engine.drafter = false;
        together.engine.mixed = true;
        let calls = together.engine.calls.len();
        together.pending.insert(1, (4, 2, 0));
        let refused = vec![chunk_of(1, true, 7, 1, 1), chunk_of(2, false, 8, 2, 1)];
        let mut one = [vec![0.0f32; VOCABULARY]];
        let mut views: Vec<&mut [f32]> = one.iter_mut().map(Vec::as_mut_slice).collect();
        assert!(together.prefill_rows(&refused, &mut views).is_err());
        assert_eq!(together.engine.calls.len(), calls, "nothing ran");
    }

    /// **Flagged chunks are picked on the card and their rows never cross** (ABI 32 group 33, ADR-0062 amendment of
    /// 2026-12-05): two flagged decode rows (heads 0 and 2, a prompt chunk's head between them) answer
    /// `GreedyPickRepr::of_row` of the rows their lone words answer, in order, and the prompt chunk its row. A mixed pass
    /// picks every head row in one call and reads one row; a pass by length picks its decode group's two rows in the
    /// step's own wait (`step_picks`) and reads the prompt chunk's row alone. An engine with no pick on its card answers
    /// the same records from the rows it reads.
    ///
    /// **Mutation.** Read every row whatever its flag, scan the flagged rows on the host where the card picks (either
    /// road), take a mixed pass's record by the answer's index rather than the head's, give a flagged chunk a row
    /// destination, or leave a scanned row's record unwritten: a count or a record fails.
    #[test]
    fn flagged_chunks_are_picked_on_the_card_and_never_read() {
        use tenta_device::plugin::repr::GreedyPickRepr;
        let call = || {
            let mut decode = chunk_of(0, true, 4, 1, 7);
            decode.decode_row = true;
            let mut other = chunk_of(1, true, 4, 1, 5);
            other.decode_row = true;
            vec![decode, chunk_of(2, true, 0, 6, 8), other]
        };
        let prefixed = |mixed: bool, card_picks: bool| {
            let mut served = served(5, 20, 16);
            served.engine.mixed = mixed;
            served.engine.card_picks = card_picks;
            for slot in [0u32, 1] {
                let chunk = chunk_of(slot, true, 0, 4, slot + 1);
                let row = served.row_bytes();
                served
                    .prefill(chunk.slot, chunk.first, &chunk.tokens, row)
                    .expect("a prefix");
            }
            served
        };
        // what each chunk's lone word answers
        let mut alone = prefixed(false, false);
        let row = alone.row_bytes();
        let lone: Vec<Vec<f32>> = call()
            .iter()
            .map(|chunk| {
                alone
                    .prefill(chunk.slot, chunk.first, &chunk.tokens, row)
                    .expect("a lone chunk")
            })
            .collect();
        let want = [
            GreedyPickRepr::of_row(&lone[0]),
            GreedyPickRepr::of_row(&lone[2]),
        ];
        assert_ne!(
            want[0], want[1],
            "the two picks must differ for the order to be seen"
        );
        let flags = [1u8, 0, 1];
        for (mixed, card_picks, read, asked) in [
            (true, true, 1, vec![3]),
            (true, false, 3, Vec::new()),
            (false, true, 1, vec![2]),
            (false, false, 3, Vec::new()),
        ] {
            let mut together = prefixed(mixed, card_picks);
            let read_before = together.engine.rows_read.get();
            let calls = together.engine.calls.len();
            let mut rows = vec![vec![0.0f32; VOCABULARY]; 1];
            let mut views: Vec<&mut [f32]> = rows.iter_mut().map(Vec::as_mut_slice).collect();
            let mut answers = [GreedyPickRepr::default(); 2];
            assert_eq!(
                together.prefill_greedy_rows(&call(), &flags, &mut views, &mut answers),
                Ok(3),
                "mixed {mixed}, card picks {card_picks}"
            );
            assert_eq!(
                answers, want,
                "the flagged decode rows' picks (mixed {mixed}, card picks {card_picks})"
            );
            assert_eq!(rows[0], lone[1], "the prompt chunk's row");
            assert_eq!(
                together.engine.rows_read.get() - read_before,
                read,
                "the rows read back (mixed {mixed}, card picks {card_picks})"
            );
            assert_eq!(
                together.engine.picks_asked, asked,
                "the rows picked on the card (mixed {mixed}, card picks {card_picks})"
            );
            if mixed {
                assert_eq!(together.engine.calls.len(), calls + 1, "one pass");
            }
        }
        // a flag a chunk, a record a flagged deciding chunk: anything else is refused before anything moves
        let mut together = prefixed(true, true);
        let calls = together.engine.calls.len();
        let mut rows = vec![vec![0.0f32; VOCABULARY]; 3];
        let mut views: Vec<&mut [f32]> = rows.iter_mut().map(Vec::as_mut_slice).collect();
        assert!(
            together
                .prefill_greedy_rows(&call(), &flags, &mut views, &mut [])
                .is_err()
        );
        assert_eq!(together.engine.calls.len(), calls, "nothing ran");
    }

    /// **A published prefix leaves in windows as an image and re-enters an empty seat, which then stands there with
    /// the state folded there; a window out of order is refused, a foreign scope and a wrong layout are misses.**
    #[test]
    fn a_prefix_image_leaves_in_windows_and_re_enters_an_empty_seat() {
        let mut served = served_with_prompt(256);
        assert_eq!(served.publish_prefix(&share_of(0, 7, 256, 5)), Ok(1));
        let query = transfer_of(share_of(0, 7, 256, 5), 0, 0);
        let length = served.export_prefix(&query, &mut []).expect("a query");
        assert!(length > 64);
        let mut image = vec![0u8; length as usize];
        for (index, window) in image.chunks_mut(100).enumerate() {
            let read = transfer_of(share_of(0, 7, 256, 5), index as u64 * 100, length);
            assert_eq!(served.export_prefix(&read, window), Ok(length));
        }
        // the staging went with the last window
        let again = transfer_of(share_of(0, 7, 256, 5), 0, length);
        assert_eq!(served.export_prefix(&again, &mut [0u8; 8]), Ok(0));
        // a foreign tenant and another position count are misses
        assert_eq!(
            served.export_prefix(&transfer_of(share_of(0, 7, 256, 6), 0, 0), &mut []),
            Ok(0)
        );
        assert_eq!(
            served.export_prefix(&transfer_of(share_of(0, 7, 128, 5), 0, 0), &mut []),
            Ok(0)
        );

        let free = served.seats().free_blocks();
        let mut at = 0;
        for window in image.chunks(100) {
            let write = transfer_of(share_of(1, 8, 256, 5), at, length);
            let answered = served.import_prefix(&write, window).expect("a window");
            at += window.len() as u64;
            assert_eq!(answered, if at == length { 256 } else { 0 });
        }
        assert_eq!(served.seats().held(1), 256);
        assert_eq!(
            free - served.seats().free_blocks(),
            16,
            "an import takes its own blocks"
        );
        // a seat that holds positions refuses another image at the header's window, before anything is mapped, and
        // keeps no import past it
        let again = transfer_of(share_of(1, 8, 256, 5), 0, length);
        assert!(served.import_prefix(&again, &image[..100]).is_err());
        assert!(
            served
                .import_prefix(
                    &transfer_of(share_of(1, 8, 256, 5), 100, length),
                    &image[100..]
                )
                .is_err()
        );
        assert_eq!(served.seats().held(1), 256, "the seat is as it stood");
        // a header of another layout is a miss, taken to its end
        let mut foreign = image.clone();
        foreign[20] ^= 1;
        let mut at = 0;
        for window in foreign.chunks(100) {
            let write = transfer_of(share_of(2, 9, 256, 5), at, length);
            let answered = served.import_prefix(&write, window).expect("a window");
            at += window.len() as u64;
            assert_eq!(answered, 0);
        }
        assert_eq!(served.seats().held(2), 0);
    }

    /// **Every import that misses records why at its own word, every time** (group 39), each row after a record of another
    /// sentence: an image of another layout records `import-missed` (OTHER); a pool whose every state page a seat holds
    /// records `state-pages: every slot of the pool is held by an acquired seat` (OTHER, the wait on a slot); a group 30 import, a group 16 unpark and a group 43 seat image the pool
    /// has no blocks for record the room sentence with the bytes they lack (MEMORY, the seat image answering
    /// `EXHAUSTED_BLOCKS`); an unpark of a handle nobody parked records its own miss (OTHER). **Mutation caught:** any of these
    /// misses answered without its record (the device keeps the row before's), or a room miss recorded without its bytes.
    #[test]
    fn every_import_that_misses_records_why() {
        use crate::plugin::reason;
        use tenta_device::plugin::repr::RefusalReasonRepr as Reason;
        /// The device's record and this thread's device, given back however the test ends.
        struct Recording(u64);
        impl Drop for Recording {
            fn drop(&mut self) {
                reason::clear(self.0);
                reason::forget_current();
            }
        }
        let device = Recording(0x7104);
        reason::set_current(device.0);
        reason::clear(device.0);
        let recorded = |code: u32, text: &str| {
            let record = reason::last(device.0);
            assert_eq!((record.code, record.text()), (code, Some(text)), "{text}");
        };
        let mut served = served_with_prompt(256);
        assert_eq!(served.publish_prefix(&share_of(0, 7, 256, 5)), Ok(1));
        let length = served
            .export_prefix(&transfer_of(share_of(0, 7, 256, 5), 0, 0), &mut [])
            .expect("a query");
        let mut image = vec![0u8; length as usize];
        assert_eq!(
            served.export_prefix(&transfer_of(share_of(0, 7, 256, 5), 0, length), &mut image),
            Ok(length)
        );
        let import = |served: &mut ServedModel<FakeEngine>, image: &[u8]| {
            served.import_prefix(&transfer_of(share_of(2, 9, 256, 5), 0, length), image)
        };
        let mut foreign = image.clone();
        foreign[20] ^= 1;
        assert_eq!(import(&mut served, &foreign), Ok(0));
        recorded(
            Reason::OTHER,
            "import-missed: the image is not this model's layout for its positions",
        );

        // every state page is held: the wait on a slot, never a shortage of bytes
        served.engine.pages = Some(served.engine.holders.borrow().len());
        assert_eq!(import(&mut served, &image), Ok(0));
        recorded(
            Reason::OTHER,
            "state-pages: every slot of the pool is held by an acquired seat",
        );
        served.engine.pages = None;

        // seats 0 and 1 hold every block of the pool: the image's 16 blocks are short
        served.set_prefix_store_budget(0, 1 << 20).expect("budget");
        assert_eq!(served.park_prefix(0, 256, 11), Ok(true));
        let row = served.row_bytes();
        let tokens: Vec<u32> = (0..512).map(|n| (n % 8) as u32).collect();
        served
            .execute_payload(true, &payload(1, 0, &tokens), row)
            .expect("seat 1's prompt");
        served
            .execute_payload(true, &payload(0, 256, &tokens[256..]), row)
            .expect("seat 0 grows");
        assert_eq!(served.seats().free_blocks(), 0);
        let block = served.seats().block_bytes();
        assert_eq!(import(&mut served, &image), Ok(0));
        recorded(
            Reason::MEMORY,
            &format!("the card has no room for it: bytes_short={}", 16 * block),
        );

        assert_eq!(served.unpark_prefix(2, 99), Ok(0));
        recorded(
            Reason::OTHER,
            "import-missed: the handle is no parked copy of this model's",
        );
        assert_eq!(served.unpark_prefix(2, 11), Ok(0));
        recorded(
            Reason::MEMORY,
            &format!("the card has no room for it: bytes_short={}", 16 * block),
        );

        // a whole seat of 512 positions into an acquired empty seat: 32 blocks short
        let whole = export_seat_in(&mut served, 0, (0, 512), 0, 1 << 20);
        let seat = served.acquire_seat().expect("a seat");
        assert_eq!(seat.exhausted, SeatAcquireRepr::EXHAUSTED_NONE);
        let answer =
            import_seat_in(&mut served, seat.seat, (0, 512), &whole, 1 << 20).expect("asked");
        assert_eq!(answer.exhausted, SeatAcquireRepr::EXHAUSTED_BLOCKS);
        recorded(
            Reason::MEMORY,
            &format!("the card has no room for it: bytes_short={}", 32 * block),
        );
    }

    /// The device's group 39 record and this thread's device, given back however a test ends.
    struct Recording(u64);
    impl Drop for Recording {
        fn drop(&mut self) {
            crate::plugin::reason::clear(self.0);
            crate::plugin::reason::forget_current();
        }
    }

    impl Recording {
        fn on(device: u64) -> Self {
            crate::plugin::reason::set_current(device);
            crate::plugin::reason::clear(device);
            Self(device)
        }

        /// The record's code and text.
        fn last(&self) -> (u32, Option<String>) {
            let record = crate::plugin::reason::last(self.0);
            (record.code, record.text().map(str::to_owned))
        }
    }

    /// A whole prefix image of seat 0's 256 positions, published under handle 7.
    fn prefix_image(served: &mut ServedModel<FakeEngine>) -> Vec<u8> {
        assert_eq!(served.publish_prefix(&share_of(0, 7, 256, 5)), Ok(1));
        let length = served
            .export_prefix(&transfer_of(share_of(0, 7, 256, 5), 0, 0), &mut [])
            .expect("a query");
        let mut image = vec![0u8; length as usize];
        assert_eq!(
            served.export_prefix(&transfer_of(share_of(0, 7, 256, 5), 0, length), &mut image),
            Ok(length)
        );
        image
    }

    /// **A prefix image is the shared codec's `TFPXFER1`, NVIDIA's parts at their offsets** (ADR-0069 step 3, the 3090's
    /// slice 3c): the 64-byte header parses as the hybrid engine (2) of 256 positions on one card, its key/value bytes
    /// (16 blocks of one cached layer, two key and two value bytes a block), its state bytes (the snapshot page), no
    /// drafter positions, and is that layout's header byte for byte; the key/value part starts at 64, the blocks' own
    /// bytes, the page at 128. The dense engine's image is engine 1 with no state part. No header word names the block:
    /// a block is 16 positions, pinned here. **Mutation caught:** the engine word from anything but whether the seats
    /// rewind, the state part without the page, a block figure of the whole layer.
    #[test]
    fn a_prefix_image_is_the_shared_form_with_nvidias_parts_at_their_offsets() {
        use tenta_pool_runtime::transfer::{CardLayout, ENGINE_DENSE, ENGINE_MIXED, ImageLayout};
        assert_eq!(CUDA_POOL_BLOCK_POSITIONS, 16, "the form names no block");
        let mut served = served_with_prompt(256);
        let image = prefix_image(&mut served);
        let parsed = ImageLayout::parse(&image).expect("the shared form");
        let expected = ImageLayout {
            engine: ENGINE_MIXED,
            positions: 256,
            lanes: Vec::new(),
            cards: vec![CardLayout {
                kv_bytes: 16 * 4,
                state_bytes: 64,
                key_block: 2,
                value_block: 2,
                layers: 1,
                ring: 0,
            }],
        };
        assert_eq!(parsed, expected);
        assert_eq!(parsed.header_bytes(), 64, "NVIDIA's old header length");
        assert_eq!(&image[..64], &expected.header()[..], "byte for byte");
        let blocks = served.seats().blocks_of(0, 16).expect("seat 0's blocks");
        let mut kv = vec![0u8; 64];
        served
            .engine
            .export_blocks(&blocks, 0, &mut kv)
            .expect("the blocks");
        assert_eq!(&image[64..128], &kv[..], "the key/value part at 64");
        assert_eq!(
            &image[128..],
            &served.engine.snapshot_slot(0).expect("the page")[..],
            "the state part at 128"
        );

        let limits = EngineLimits {
            seats: 3,
            pool_blocks: 64,
            max_blocks: 32,
            max_rows: 16,
            verify_lanes: 3,
            state_pages: 0,
            attention_accumulate: None,
        };
        let engine = FakeEngine {
            rewinds: true,
            ..FakeEngine::new(3)
        };
        let mut dense = ServedModel::new(engine, &small_shape(), &limits).expect("served");
        let row = dense.row_bytes();
        let tokens: Vec<u32> = (0..256).map(|n| (n % 8) as u32).collect();
        dense
            .execute_payload(true, &payload(0, 0, &tokens), row)
            .expect("a prompt");
        let image = prefix_image(&mut dense);
        let parsed = ImageLayout::parse(&image).expect("the shared form");
        assert_eq!(
            (
                parsed.engine,
                parsed.cards[0].kv_bytes,
                parsed.cards[0].state_bytes
            ),
            (ENGINE_DENSE, 64, 0)
        );
    }

    /// **An import admits a header by its shape and refuses another encoding, a drafter count past the card's section and
    /// a superseded header by name**: the image itself lands; one whose block figures say another encoding (the same
    /// key/value bytes, keys of three bytes and values of one) and one whose header says a drafter position the card has
    /// no section for are the layout miss; one under NVIDIA's old `TFPXNV01` header and one under `TFPXFER1` version 1 are
    /// misses that name the header, each counted. **Mutation caught:** the import comparing nothing but the length, the
    /// ring left unbounded, a superseded header recorded as the layout miss or not counted.
    #[test]
    fn a_prefix_import_admits_by_shape_and_names_a_superseded_header() {
        use tenta_device::plugin::repr::RefusalReasonRepr as Reason;
        let recording = Recording::on(0x7114);
        let mut served = served_with_prompt(256);
        let image = prefix_image(&mut served);
        let length = image.len() as u64;
        let import = |served: &mut ServedModel<FakeEngine>, slot: u32, image: &[u8]| {
            served.import_prefix(&transfer_of(share_of(slot, 9, 256, 5), 0, length), image)
        };
        let layout_miss = (
            Reason::OTHER,
            Some(
                "import-missed: the image is not this model's layout for its positions".to_owned(),
            ),
        );
        let mut encoding = image.clone();
        encoding[48..52].copy_from_slice(&3_u32.to_le_bytes());
        encoding[52..56].copy_from_slice(&1_u32.to_le_bytes());
        assert_eq!(import(&mut served, 2, &encoding), Ok(0));
        assert_eq!(recording.last(), layout_miss, "another encoding");
        let mut ring = image.clone();
        ring[60..64].copy_from_slice(&1_u32.to_le_bytes());
        assert_eq!(import(&mut served, 2, &ring), Ok(0));
        assert_eq!(recording.last(), layout_miss, "a ring past the section");
        assert_eq!(served.seats().held(2), 0);

        let mut old = image.clone();
        old[..8].copy_from_slice(b"TFPXNV01");
        assert_eq!(import(&mut served, 2, &old), Ok(0));
        assert_eq!(
            recording.last(),
            (
                Reason::OTHER,
                Some("import-missed: an image under the superseded header TFPXNV01".to_owned())
            )
        );
        let mut first = image.clone();
        first[8..12].copy_from_slice(&1_u32.to_le_bytes());
        assert_eq!(import(&mut served, 2, &first), Ok(0));
        assert_eq!(
            recording.last(),
            (
                Reason::OTHER,
                Some("import-missed: an image under the superseded header TFPXFER1-v1".to_owned())
            )
        );
        assert_eq!(served.transfer.superseded, 2, "each counted");
        assert_eq!(served.seats().held(2), 0);

        assert_eq!(
            import(&mut served, 2, &image),
            Ok(256),
            "its own image lands"
        );
    }

    /// **A seat image is the shared codec's `TFSIAM01`**: a 192-byte header naming the range's end and one card, its
    /// key/value bytes (three blocks) and its state bytes (the page, and the drafter's section inside them where it is
    /// carried), the zeros past them the codec's; the key/value part at 192 and the state at 204. An image under NVIDIA's
    /// old `TFSINV01` header is a miss naming it, counted; a window naming another range part-way is refused and nothing
    /// half-received is kept. **Mutation caught:** the drafter's section left out of the card's state bytes, the
    /// superseded header recorded as the layout miss or not counted, a window of another key taken.
    #[test]
    fn a_seat_image_is_the_shared_form_and_names_a_superseded_header() {
        use tenta_device::plugin::repr::{RefusalReasonRepr as Reason, SeatImageRepr};
        use tenta_pool_runtime::transfer::{seat_image_end, seat_image_header};
        let recording = Recording::on(0x7113);
        let mut served = served_with_prompt(40);
        let whole = export_seat_in(&mut served, 0, (0, 40), 0, 1 << 20);
        assert_eq!(SEAT_IMAGE_HEADER_BYTES, 192);
        assert_eq!(seat_image_end(&whole), Some(40));
        assert_eq!(&whole[..192], &seat_image_header(40, &[(12, 64)])[..]);
        let blocks = served.seats().blocks_of(0, 3).expect("seat 0's blocks");
        let mut kv = vec![0u8; 12];
        served
            .engine
            .export_blocks(&blocks, 0, &mut kv)
            .expect("the blocks");
        assert_eq!(&whole[192..204], &kv[..], "the key/value part at 192");
        assert_eq!(
            &whole[204..],
            &served.engine.snapshot_slot(0).expect("the page")[..],
            "the state at 204"
        );
        served.engine.context = 10;
        let carried = export_seat_in(&mut served, 0, (0, 40), SeatImageRepr::FLAG_WITH_DRAFTER, 7);
        assert_eq!(
            &carried[..192],
            &seat_image_header(40, &[(12, 64 + 10)])[..],
            "the drafter's section inside the state part"
        );
        served.engine.context = 0;

        let seat = served.acquire_seat().expect("a seat").seat;
        let mut old = whole.clone();
        old[..8].copy_from_slice(b"TFSINV01");
        let missed = import_seat_in(&mut served, seat, (0, 40), &old, 1 << 20);
        assert_eq!(
            missed,
            Ok(tenta_device::plugin::repr::SeatImageAnswerRepr::nothing())
        );
        assert_eq!(
            recording.last(),
            (
                Reason::OTHER,
                Some("import-missed: an image under the superseded header TFSINV01".to_owned())
            )
        );
        assert_eq!(served.transfer.superseded, 1);
        assert_eq!(served.seats().held(seat as usize), 0);

        // a window naming another range part-way is refused, and the chain is gone with it
        let length = whole.len() as u64;
        assert!(
            served
                .import_seat(&seat_image_of(seat, (0, 40), 0, length, 0), &whole[..50])
                .is_ok()
        );
        assert!(
            served
                .import_seat(&seat_image_of(seat, (0, 39), 50, length, 0), &whole[50..])
                .is_err()
        );
        assert!(
            served
                .import_seat(&seat_image_of(seat, (0, 40), 50, length, 0), &whole[50..])
                .is_err(),
            "nothing half-received is kept"
        );
        let answer = import_seat_in(&mut served, seat, (0, 40), &whole, 33);
        assert_eq!(answer.map(|answer| answer.positions), Ok(40));
    }

    /// **The pool manager's engine views read today's state and move nothing** (ADR-0069 step 2b-1): in flight is a pending
    /// verify; the record charges are zero outside the one budget and the granule then absent; `note_promise` tells the
    /// drafter the seats between requests as `reserve_seat` does; no transfer holds a seat; under the one budget the
    /// records still wanted are the pages the promised seats (the region among them) hold none of, past the spare pages
    /// still mapped. **Mutation caught:** a pending verify not counted, a promised seat told idle, charges answered outside
    /// the one budget, or a page counted for a seat that holds one or past a spare page.
    #[test]
    fn the_pool_managers_engine_views_read_todays_state() {
        use tenta_pool_runtime::{EngineHooks, MoveHolds, RecordCharges, RecordDemand};
        let mut served = served(3, 12, 16);
        assert!(served.pool_in_flight().at_rest());
        served.pending.insert(1, (4, 2, 0));
        let held = served.pool_in_flight();
        assert!(held.pending_verify && held.chained == 0 && !held.ahead);
        served.pending.clear();
        assert_eq!(served.record_granule(), None);
        assert_eq!(served.seat_record_charges(), RecordCharges::default());
        assert_eq!(served.records_still_wanted(None, true), 0);
        assert!(!served.holds_seat(0) && served.chain_blocks().is_empty());
        // the one budget from here on, over scripted arenas in extents
        served.engine.ledger = Some(tenta_cache::device_ledger::DeviceLedger::new());
        served
            .hold_in_scripted_extents(1 << 30, None)
            .expect("a budget");
        assert_eq!(served.reserve_seat(0, 64).expect("asked").granted, 1);
        served.note_promise(2, true);
        assert_eq!(
            served.engine.drafter_idle,
            vec![1],
            "seats 0 and 2 hold promises"
        );
        served.note_promise(0, false);
        assert_eq!(served.engine.drafter_idle, vec![0, 1, 2]);
        assert_eq!(served.record_granule(), Some(2 << 20));
        assert!(served.give_back_spare_records().is_ok());
        // the promised seats' pages still to map: seat 0's, and seat 1's where it is the region asked about
        let page = served.engine.state_page_bytes();
        assert_eq!(served.records_still_wanted(None, false), page);
        assert_eq!(served.records_still_wanted(Some(1), true), 2 * page);
        served.engine.acquire_state(0).expect("seat 0's page");
        assert_eq!(served.records_still_wanted(None, false), 0, "held");
        // a page a seat gave back stays mapped: the next seat without one takes it with nothing more mapped
        served.engine.acquire_state(2).expect("seat 2's page");
        served.engine.release_slot(2).expect("seat 2 released");
        assert_eq!(
            served.records_still_wanted(Some(1), false),
            0,
            "a spare page"
        );
        assert_eq!(served.records_still_wanted(Some(2), false), 0);
    }

    use tenta_pool_runtime::transfer::SEAT_IMAGE_HEADER_BYTES;

    fn seat_image_of(
        slot: u32,
        (start, len): (u64, u64),
        offset: u64,
        image_bytes: u64,
        flags: u32,
    ) -> tenta_device::plugin::repr::SeatImageRepr {
        use tenta_device::plugin::repr::{ModelHandle, SecurityEnvelope, WorkspaceHandle};
        tenta_device::plugin::repr::SeatImageRepr {
            struct_size: std::mem::size_of::<tenta_device::plugin::repr::SeatImageRepr>(),
            seat: tenta_device::plugin::repr::SeatContextRepr {
                struct_size: std::mem::size_of::<tenta_device::plugin::repr::SeatContextRepr>(),
                security: SecurityEnvelope {
                    security_context: 1,
                    tenant: 1,
                },
                device_incarnation: 1,
                model: ModelHandle::new(1, 1),
                workspace: WorkspaceHandle::new(1, 1),
                slot,
                reserved: 0,
            },
            start,
            len,
            offset,
            image_bytes,
            flags,
            reserved: 0,
        }
    }

    /// Reads seat `slot`'s image of `range` in windows of `window` bytes after a query, asserting every read answers
    /// the image's length.
    fn export_seat_in<E: StepEngine>(
        served: &mut ServedModel<E>,
        slot: u32,
        range: (u64, u64),
        flags: u32,
        window: usize,
    ) -> Vec<u8> {
        let length = served
            .export_seat(&seat_image_of(slot, range, 0, 0, flags), &mut [])
            .expect("a query");
        assert!(length > 0, "the query is a hit");
        let mut image = vec![0u8; length as usize];
        for (index, part) in image.chunks_mut(window).enumerate() {
            let read = seat_image_of(slot, range, (index * window) as u64, length, flags);
            assert_eq!(
                served.export_seat(&read, part),
                Ok(length),
                "window {index}"
            );
        }
        image
    }

    /// Writes `image` of `range` into seat `slot` in windows of `window` bytes, answering the completing window's answer
    /// and asserting every other answers nothing.
    fn import_seat_in<E: StepEngine>(
        served: &mut ServedModel<E>,
        slot: u32,
        range: (u64, u64),
        image: &[u8],
        window: usize,
    ) -> NvidiaResult<tenta_device::plugin::repr::SeatImageAnswerRepr> {
        use tenta_device::plugin::repr::SeatImageAnswerRepr;
        let mut at = 0;
        let mut last = SeatImageAnswerRepr::nothing();
        for part in image.chunks(window) {
            let write = seat_image_of(slot, range, at, image.len() as u64, 0);
            last = served.import_seat(&write, part)?;
            at += part.len() as u64;
            if at < image.len() as u64 {
                assert_eq!(
                    last,
                    SeatImageAnswerRepr::nothing(),
                    "a window that completes nothing"
                );
            }
        }
        Ok(last)
    }

    /// **A seat image imported into a seat that lacks its state page records why the page is missing** (AMD's ruling of
    /// 2026-11-21): a seat's image exported, then imported into an acquired seat whose page went back to the pool. Every
    /// other page held by a seat (the pool dry by count): the import answers `EXHAUSTED_STATE_PAGES` with nothing taken and
    /// the OTHER `state-pages: every slot of the pool is held by an acquired seat`, the wait on a slot.
    #[test]
    fn a_seat_image_short_of_its_page_records_the_wait_on_a_slot() {
        use crate::plugin::reason;
        use tenta_device::plugin::repr::RefusalReasonRepr as Reason;
        struct Recording(u64);
        impl Drop for Recording {
            fn drop(&mut self) {
                reason::clear(self.0);
                reason::forget_current();
            }
        }
        // a seat acquired and then without its page: the image's import must take one
        let pageless = |served: &mut ServedModel<FakeEngine>| -> (u32, Vec<u8>) {
            let whole = export_seat_in(served, 0, (0, 40), 0, 1 << 20);
            let seat = served.acquire_seat().expect("a seat");
            assert_eq!(seat.exhausted, SeatAcquireRepr::EXHAUSTED_NONE);
            let slot = seat.seat as usize;
            served.engine.holders.borrow_mut().remove(&slot);
            served.engine.page_of.borrow_mut().remove(&slot);
            (seat.seat, whole)
        };
        let device = Recording(0x7112);
        reason::set_current(device.0);

        let mut served = served_with_prompt(40);
        let (seat, whole) = pageless(&mut served);
        served.engine.pages = Some(served.engine.holders.borrow().len());
        reason::clear(device.0);
        let answer =
            import_seat_in(&mut served, seat, (0, 40), &whole, 1 << 20).expect("an answer");
        assert_eq!(answer.exhausted, SeatAcquireRepr::EXHAUSTED_STATE_PAGES);
        assert_eq!(served.seats().held(seat as usize), 0, "nothing taken");
        let record = reason::last(device.0);
        assert_eq!(
            (record.code, record.text()),
            (
                Reason::OTHER,
                Some("state-pages: every slot of the pool is held by an acquired seat")
            ),
            "every page held: the wait on a slot"
        );
    }

    /// **A seat image's later window is a miss where the seat's drafter context moved since the query** (the review
    /// Medium of 4b's engine side: under ruling 2's hysteresis and the ring reclaim, a ring an idle seat held can go to
    /// another seat between two windows, its context forgotten, and the drafter section read from the seat's ring as it
    /// stands then would tear the image): the query notes the context's mark, a window read with the same mark answers the
    /// image, a window read after it moved answers 0 (the host's miss), and a new query reads the context as it stands.
    ///
    /// **Mutation.** Compare the blocks alone: this fails.
    #[test]
    fn a_seat_image_window_after_its_drafter_context_moved_is_a_miss() {
        let mut served = served_with_prompt(40);
        let with_drafter = tenta_device::plugin::repr::SeatImageRepr::FLAG_WITH_DRAFTER;
        served.engine.context_mark.set(Some([0, 40, 0]));
        let length = served
            .export_seat(&seat_image_of(0, (0, 40), 0, 0, with_drafter), &mut [])
            .expect("a query");
        assert!(length > 0);
        let mut first = vec![0u8; 16];
        assert_eq!(
            served.export_seat(
                &seat_image_of(0, (0, 40), 0, length, with_drafter),
                &mut first
            ),
            Ok(length),
            "the context as it stood at the query"
        );
        // the seat's ring is reclaimed between windows: its context is forgotten
        served.engine.context_mark.set(None);
        let mut second = vec![0u8; 16];
        assert_eq!(
            served.export_seat(
                &seat_image_of(0, (0, 40), 16, length, with_drafter),
                &mut second
            ),
            Ok(0),
            "a torn drafter section is a miss"
        );
        // asked again, the image is the seat's as it stands
        let again = served
            .export_seat(&seat_image_of(0, (0, 40), 0, 0, with_drafter), &mut [])
            .expect("a query");
        assert_eq!(
            served.export_seat(
                &seat_image_of(0, (0, 40), 0, again, with_drafter),
                &mut first
            ),
            Ok(again)
        );
        // an image without the drafter's section carries no context to tear: its window answers across the move
        let plain = served
            .export_seat(&seat_image_of(0, (0, 40), 0, 0, 0), &mut [])
            .expect("a query");
        served.engine.context_mark.set(Some([0, 40, 0]));
        let mut window = vec![0u8; 16];
        assert_eq!(
            served.export_seat(&seat_image_of(0, (0, 40), 16, plain, 0), &mut window),
            Ok(plain),
            "no drafter section, no miss"
        );
    }

    /// **An export whose stream through the banks cannot begin is a miss, never a lost device**: a seat image's and a
    /// prefix image's window answers 0 with the seat and the handle as they stood, and the same words read the whole
    /// image once the banks begin again.
    #[test]
    fn an_image_export_whose_stream_cannot_begin_is_a_miss() {
        let mut served = served_with_prompt(256);
        let whole = export_seat_in(&mut served, 0, (0, 256), 0, 100);
        let length = whole.len() as u64;
        let held = (served.seats().held(0), served.seats().held_blocks(0));
        served.engine.image_banks.refuse_begin = true;
        assert_eq!(
            served.export_seat(&seat_image_of(0, (0, 256), 0, 0, 0), &mut []),
            Ok(length),
            "the query reads nothing"
        );
        let mut window = vec![0_u8; 300];
        assert_eq!(
            served.export_seat(&seat_image_of(0, (0, 256), 0, length, 0), &mut window),
            Ok(0),
            "a seat image's window that reaches the blocks is a miss"
        );
        assert_eq!(
            (served.seats().held(0), served.seats().held_blocks(0)),
            held,
            "the seat as it stood"
        );
        assert_eq!(served.publish_prefix(&share_of(0, 7, 256, 5)), Ok(1));
        let query = transfer_of(share_of(0, 7, 256, 5), 0, 0);
        let prefix = served.export_prefix(&query, &mut []).expect("a query");
        assert!(prefix > 64);
        let read = transfer_of(share_of(0, 7, 256, 5), 0, prefix);
        assert_eq!(
            served.export_prefix(&read, &mut window[..100]),
            Ok(0),
            "a prefix image's window that reaches the blocks is a miss"
        );
        served.engine.image_banks.refuse_begin = false;
        assert_eq!(export_seat_in(&mut served, 0, (0, 256), 0, 100), whole);
    }

    /// **A synchronous import being received holds its seat and its blocks** (AMD's `importing`): between two windows of a
    /// seat image's import its drains may still be in flight, so the room, spill and relocation roads pass the seat by and
    /// leave its blocks where they stand; the hold ends with the image, and a seat no import names is never held.
    ///
    /// **Mutation.** Count group 44's moves alone: the half-received seat is not held.
    #[test]
    fn a_half_received_seat_image_holds_its_seat_and_its_blocks() {
        use tenta_pool_runtime::MoveHolds;
        let mut served = served_with_prompt(40);
        let whole = export_seat_in(&mut served, 0, (0, 40), 0, 100);
        let length = whole.len() as u64;
        let seat = served.acquire_seat().expect("a seat").seat;
        assert!(!served.holds_seat(seat as usize) && served.chain_blocks().is_empty());
        assert_eq!(
            served.import_seat(&seat_image_of(seat, (0, 40), 0, length, 0), &whole[..200]),
            Ok(tenta_device::plugin::repr::SeatImageAnswerRepr::nothing())
        );
        let blocks = served
            .seats()
            .blocks_of(seat as usize, served.seats().held_blocks(seat as usize))
            .expect("the seat's blocks");
        assert!(!blocks.is_empty(), "the header's window mapped the seat");
        assert!(served.holds_seat(seat as usize), "the importing seat held");
        assert!(!served.holds_seat(0), "a seat no import names");
        assert_eq!(
            served.chain_blocks(),
            blocks.iter().copied().collect(),
            "its blocks stay where they stand"
        );
        assert_eq!(
            served
                .import_seat(&seat_image_of(seat, (0, 40), 200, length, 0), &whole[200..])
                .map(|answer| answer.positions),
            Ok(40)
        );
        assert!(!served.holds_seat(seat as usize) && served.chain_blocks().is_empty());
    }

    /// **A seat image's window that lies in a registered region is copied by the card straight into it** (the host's sink
    /// lends the image's own span, `Book::span_of`), its key/value stretch crossing no bank: the image is the banks' byte
    /// for byte and no stream begins. A landing that fails is the word's failure; where the card's queue went without a
    /// certain retirement the region is held for good (no later window names it) and the next export crosses the banks
    /// again; a failure the queue retired holds nothing; a queue already given up is the window's miss.
    ///
    /// **Mutations.** Land no window, hold no region, hold one on any failure, or land on a queue given up: each fails.
    #[test]
    fn a_seat_image_window_in_a_registered_region_lands_there_without_a_bank() {
        use tenta_pool_runtime::transfer::TransferModel;
        let mut served = served_with_prompt(256);
        let whole = export_seat_in(&mut served, 0, (0, 256), 0, 100);
        let length = whole.len() as u64;
        let mut region = vec![0_u8; whole.len()];
        let address = region.as_ptr() as u64;
        let id = served.book().add_region(address, length);
        let export_in = |served: &mut ServedModel<FakeEngine>, region: &mut [u8]| {
            assert_eq!(
                served.export_seat(&seat_image_of(0, (0, 256), 0, 0, 0), &mut []),
                Ok(length)
            );
            region
                .chunks_mut(100)
                .enumerate()
                .map(|(index, window)| {
                    served.export_seat(
                        &seat_image_of(0, (0, 256), (index * 100) as u64, length, 0),
                        window,
                    )
                })
                .collect::<Vec<_>>()
        };
        let answers = export_in(&mut served, &mut region);
        assert!(answers.iter().all(|answer| *answer == Ok(length)));
        let landed = std::mem::take(&mut served.engine.image_banks.landed);
        assert!(!landed.is_empty(), "the key/value part landed");
        for (span, bytes) in &landed {
            assert_eq!(span.region.0, id);
            let at = span.offset as usize;
            region[at..at + span.bytes].copy_from_slice(bytes);
        }
        let differing = region.iter().zip(&whole).position(|(a, b)| a != b);
        assert!(
            differing.is_none(),
            "the banks' image from byte {differing:?}"
        );
        assert!(
            served.engine.image_banks.stream.is_none(),
            "no stream began"
        );

        // a failure the queue retired holds nothing
        served.engine.image_banks.land_fails = Some(false);
        let answers = export_in(&mut served, &mut region);
        assert!(answers.iter().any(Result::is_err), "the landing's failure");
        assert!(
            served.book_ref().span_of(address, 1).is_some(),
            "nothing held"
        );

        // a queue given up is the window's miss, nothing landed
        served.engine.image_banks.land_fails = None;
        served.engine.image_banks.uncertain = true;
        let answers = export_in(&mut served, &mut region);
        assert!(
            answers.contains(&Ok(0)) && !answers.iter().any(Result::is_err),
            "a miss: {answers:?}"
        );
        assert!(served.engine.image_banks.landed.is_empty());
        served.engine.image_banks.uncertain = false;

        // a failure under an uncertain queue holds the region; the next export crosses the banks
        served.engine.image_banks.land_fails = Some(true);
        let answers = export_in(&mut served, &mut region);
        assert!(answers.iter().any(Result::is_err), "the landing's failure");
        assert!(
            served.book_ref().span_of(address, 1).is_none(),
            "held for good"
        );
        served.engine.image_banks.uncertain = false;
        served.engine.image_banks.land_fails = None;
        region.fill(0);
        let answers = export_in(&mut served, &mut region);
        assert!(answers.iter().all(|answer| *answer == Ok(length)));
        assert!(
            served.engine.image_banks.landed.is_empty(),
            "nothing landed"
        );
        assert_eq!(region, whole, "the banks' road");
    }

    /// **A prefix image's window never reads or writes a seat image's stream, nor the reverse**: a seat export whose
    /// banks a prefix export took between two windows begins its stream again and reads the same image; a seat import
    /// whose banks a prefix export took is refused at its next window, and the seat it took is given back.
    #[test]
    fn a_prefix_window_and_a_seat_window_never_share_a_stream() {
        use tenta_pool_runtime::transfer::CopyDirection;
        use tenta_pool_runtime::transfer::StreamOf;
        let mut served = served_with_prompt(256);
        let whole = export_seat_in(&mut served, 0, (0, 256), 0, 100);
        let length = whole.len() as u64;
        assert_eq!(served.publish_prefix(&share_of(0, 7, 256, 5),), Ok(1));
        let prefix_query = transfer_of(share_of(0, 7, 256, 5), 0, 0);
        let prefix = served
            .export_prefix(&prefix_query, &mut [])
            .expect("a query");

        // an export: a seat window, the prefix's, the seat's next
        assert_eq!(
            served.export_seat(&seat_image_of(0, (0, 256), 0, 0, 0), &mut []),
            Ok(length)
        );
        let mut read = vec![0_u8; whole.len()];
        let (first, rest) = read.split_at_mut(200);
        assert_eq!(
            served.export_seat(&seat_image_of(0, (0, 256), 0, length, 0), first),
            Ok(length)
        );
        let pieces = served
            .engine
            .kv_pieces(&served.seats().blocks_of(0, 16).expect("blocks"))
            .expect("pieces");
        assert!(
            served
                .engine
                .image_stream()
                .is_some_and(
                    |stream| stream.carries(StreamOf::Seat, CopyDirection::Out, &pieces)
                        && !stream.carries(StreamOf::Prefix, CopyDirection::Out, &pieces)
                ),
            "the stream is the seat image's"
        );
        let mut prefix_window = vec![0_u8; 100];
        assert_eq!(
            served.export_prefix(
                &transfer_of(share_of(0, 7, 256, 5), 0, prefix),
                &mut prefix_window
            ),
            Ok(prefix)
        );
        assert!(
            served
                .engine
                .image_stream()
                .is_some_and(|stream| !stream.carries(StreamOf::Seat, CopyDirection::Out, &pieces)),
            "the banks are the prefix image's now"
        );
        assert_eq!(
            served.export_seat(&seat_image_of(0, (0, 256), 200, length, 0), rest),
            Ok(length)
        );
        assert_eq!(
            read, whole,
            "the seat's export began again and read the same image"
        );

        // an import: the header and some blocks' bytes, the prefix's window, the seat's next window
        let seat = served.acquire_seat().expect("a seat").seat;
        let free = served.seats().free_blocks();
        let part = SEAT_IMAGE_HEADER_BYTES + 20;
        let answer = served
            .import_seat(&seat_image_of(seat, (0, 256), 0, length, 0), &whole[..part])
            .expect("the header's window");
        assert_eq!(answer.positions, 0);
        assert_eq!(
            free - served.seats().free_blocks(),
            16,
            "the header's window took the seat's blocks"
        );
        assert_eq!(
            served.export_prefix(&transfer_of(share_of(0, 7, 256, 5), 0, 0), &mut []),
            Ok(prefix)
        );
        assert_eq!(
            served.export_prefix(
                &transfer_of(share_of(0, 7, 256, 5), 0, prefix),
                &mut prefix_window
            ),
            Ok(prefix)
        );
        assert!(
            served
                .import_seat(
                    &seat_image_of(seat, (0, 256), part as u64, length, 0),
                    &whole[part..]
                )
                .is_err(),
            "a seat window over a prefix image's stream is refused"
        );
        assert_eq!(
            (
                served.seats().held(seat as usize),
                served.seats().held_blocks(seat as usize),
                served.seats().free_blocks()
            ),
            (0, 0, free),
            "the seat the import took is given back"
        );
    }

    /// **A seat an import cannot stand is given back**: a prefix import's header window maps the seat's blocks, and a
    /// window out of order then releases them; a seat image's the same; a release of the seat mid-import ends the stream
    /// and keeps no import.
    #[test]
    fn a_seat_an_import_cannot_stand_is_given_back() {
        let mut served = served_with_prompt(256);
        assert_eq!(served.publish_prefix(&share_of(0, 7, 256, 5)), Ok(1));
        let query = transfer_of(share_of(0, 7, 256, 5), 0, 0);
        let length = served.export_prefix(&query, &mut []).expect("a query");
        let mut image = vec![0_u8; length as usize];
        for (index, window) in image.chunks_mut(100).enumerate() {
            let read = transfer_of(share_of(0, 7, 256, 5), index as u64 * 100, length);
            assert_eq!(served.export_prefix(&read, window), Ok(length));
        }
        let free = served.seats().free_blocks();
        assert_eq!(
            served.import_prefix(
                &transfer_of(share_of(1, 8, 256, 5), 0, length),
                &image[..100]
            ),
            Ok(0)
        );
        assert_eq!(
            free - served.seats().free_blocks(),
            16,
            "the header's window mapped the seat"
        );
        assert!(
            served
                .import_prefix(
                    &transfer_of(share_of(1, 8, 256, 5), 150, length),
                    &image[150..170]
                )
                .is_err(),
            "a window out of order"
        );
        assert_eq!(
            (served.seats().held_blocks(1), served.seats().free_blocks()),
            (0, free),
            "the seat is given back"
        );

        let whole = export_seat_in(&mut served, 0, (0, 256), 0, 100);
        let seat = served.acquire_seat().expect("a seat").seat;
        let free = served.seats().free_blocks();
        let image_bytes = whole.len() as u64;
        assert!(
            served
                .import_seat(
                    &seat_image_of(seat, (0, 256), 0, image_bytes, 0),
                    &whole[..300]
                )
                .is_ok()
        );
        assert_eq!(free - served.seats().free_blocks(), 16);
        served.release_seat(seat).expect("released mid-import");
        assert_eq!(
            served.seats().free_blocks(),
            free,
            "the release gave the blocks back"
        );
        assert!(
            served
                .import_seat(
                    &seat_image_of(seat, (0, 256), 300, image_bytes, 0),
                    &whole[300..]
                )
                .is_err(),
            "no import is kept past the release"
        );
    }

    /// **A hybrid seat's image (blocks, the state at its end, the drafter's context) leaves in windows of any size as the
    /// same bytes, without changing the seat, and re-enters an acquired empty seat, which then stands at its end and
    /// exports the same bytes; a range that does not start at zero or end where the seat stands is the named miss.**
    ///
    /// **Mutation.** Stage the image at the query, read the state from the start of the page for every window, or let a
    /// hybrid seat export a tail: this fails.
    #[test]
    fn a_hybrid_seat_image_leaves_in_windows_and_re_enters_an_acquired_seat() {
        use tenta_device::plugin::repr::{SeatImageAnswerRepr, SeatImageRepr};
        let mut served = served_with_prompt(40);
        let (held, blocks) = (served.seats().held(0), served.seats().held_blocks(0));
        let whole = export_seat_in(&mut served, 0, (0, 40), 0, 1 << 20);
        assert_eq!(
            whole.len(),
            SEAT_IMAGE_HEADER_BYTES + 3 * 4 + 64,
            "the header, three blocks and the state page"
        );
        for window in [1, 7, 13, 64, 100] {
            assert_eq!(
                export_seat_in(&mut served, 0, (0, 40), 0, window),
                whole,
                "{window}"
            );
        }
        assert_eq!(
            (served.seats().held(0), served.seats().held_blocks(0)),
            (held, blocks),
            "an export leaves the seat as it stood"
        );
        // a tail, a range short of where the seat stands, and an empty seat are misses
        for range in [(16, 24), (0, 39), (0, 41)] {
            let query = seat_image_of(0, range, 0, 0, 0);
            assert_eq!(served.export_seat(&query, &mut []), Ok(0), "{range:?}");
        }
        // a read with no query answering its length, and a read after the seat stepped, are misses
        let stale = seat_image_of(0, (0, 40), 0, whole.len() as u64 + 1, 0);
        assert_eq!(served.export_seat(&stale, &mut [0u8; 8]), Ok(0));

        // into an acquired empty seat, in windows
        let seat = served.acquire_seat().expect("a seat");
        assert_eq!(seat.exhausted, SeatAcquireRepr::EXHAUSTED_NONE);
        let free = served.seats().free_blocks();
        let answer = import_seat_in(&mut served, seat.seat, (0, 40), &whole, 17).expect("imported");
        assert_eq!(answer.positions, 40);
        assert_eq!(answer.exhausted, SeatAcquireRepr::EXHAUSTED_NONE);
        let slot = seat.seat as usize;
        assert_eq!(served.seats().held(slot), 40);
        assert_eq!(
            free - served.seats().free_blocks(),
            3,
            "the import's own blocks"
        );
        assert_eq!(
            export_seat_in(&mut served, seat.seat, (0, 40), 0, 29),
            whole,
            "the imported seat exports the same image"
        );
        // a seat that stands anywhere refuses another image, as INVALID
        let refused = import_seat_in(&mut served, seat.seat, (0, 40), &whole, 1 << 20);
        assert_eq!(
            refused.map_err(|refusal| refusal.cross()),
            Err(Status::INVALID)
        );
        // a seat that cannot rewind takes no tail: the named miss, nothing taken
        let other = served.acquire_seat().expect("a seat");
        let tail = import_seat_in(&mut served, other.seat, (16, 24), &whole, 1 << 20);
        assert_eq!(tail, Ok(SeatImageAnswerRepr::nothing()));
        // a header of another layout is a miss, taken to its end
        let mut foreign = whole.clone();
        foreign[20] ^= 1;
        let missed = import_seat_in(&mut served, other.seat, (0, 40), &foreign, 33);
        assert_eq!(missed, Ok(SeatImageAnswerRepr::nothing()));
        assert_eq!(served.seats().held(other.seat as usize), 0);
        // a window out of order is refused
        let skipped = seat_image_of(other.seat, (0, 40), 8, whole.len() as u64, 0);
        assert!(served.import_seat(&skipped, &whole[8..16]).is_err());

        // the drafter's context rides behind the state under the flag, and is imported
        served.engine.context = 10;
        let carried = export_seat_in(&mut served, 0, (0, 40), SeatImageRepr::FLAG_WITH_DRAFTER, 9);
        assert_eq!(carried.len(), whole.len() + 10);
        assert_eq!(
            &carried[whole.len()..],
            &served.engine.context_export(0).expect("a section")[..]
        );
        assert_eq!(
            export_seat_in(&mut served, 0, (0, 40), 0, 9).len(),
            whole.len(),
            "no section without the flag"
        );
        let answer = import_seat_in(&mut served, other.seat, (0, 40), &carried, 1 << 20);
        assert_eq!(answer.map(|a| a.positions), Ok(40));
        assert_eq!(
            served.engine.contexts.last(),
            Some(&(other.seat as usize, carried[whole.len()..].to_vec()))
        );
    }

    /// **The words refuse what the contract refuses**: a seat nobody acquired `INVALID`, a seat with a verify waiting
    /// or a step ticket outstanding `BUSY` with no effect; a seat that stepped since the query reads a miss.
    #[test]
    fn a_seat_image_word_refuses_an_unacquired_or_busy_seat() {
        let mut served = served_with_prompt(40);
        let query = seat_image_of(2, (0, 40), 0, 0, 0);
        assert_eq!(
            served
                .export_seat(&query, &mut [])
                .map_err(|refusal| refusal.cross()),
            Err(Status::INVALID),
            "seat 2 was never taken"
        );
        let image = export_seat_in(&mut served, 0, (0, 40), 0, 1 << 20);
        let unacquired = import_seat_in(&mut served, 2, (0, 40), &image, 1 << 20);
        assert_eq!(
            unacquired.map_err(|refusal| refusal.cross()),
            Err(Status::INVALID)
        );

        // a query, then the seat steps: the read is a miss
        let length = served
            .export_seat(&seat_image_of(0, (0, 40), 0, 0, 0), &mut [])
            .expect("a query");
        assert!(length > 0);
        let row = served.row_bytes();
        served
            .execute_payload(true, &payload(0, 40, &[3]), row)
            .expect("a step");
        let read = seat_image_of(0, (0, 40), 0, length, 0);
        assert_eq!(served.export_seat(&read, &mut [0u8; 8]), Ok(0));

        served.pending.insert(0, (41, 2, 0));
        let busy = served.export_seat(&seat_image_of(0, (0, 41), 0, 0, 0), &mut []);
        assert_eq!(busy.map_err(|refusal| refusal.cross()), Err(Status::BUSY));
        let busy = served.import_seat(&seat_image_of(0, (0, 41), 0, 100, 0), &[0u8; 8]);
        assert_eq!(busy.map_err(|refusal| refusal.cross()), Err(Status::BUSY));
        served.pending.remove(&0);

        served
            .enqueue_rows((1, 7), &[step(0, 1, 41)])
            .expect("a ticket");
        let busy = served.export_seat(&seat_image_of(0, (0, 41), 0, 0, 0), &mut []);
        assert_eq!(busy.map_err(|refusal| refusal.cross()), Err(Status::BUSY));
    }

    /// **An import whose pool cannot give answers the pool's code with nothing taken**: no block mapped, the seat still
    /// empty, the free blocks unmoved.
    ///
    /// **Mutation.** Map the blocks before the admission, or answer a miss: this fails.
    #[test]
    fn a_seat_image_into_a_dry_pool_answers_its_code_and_takes_nothing() {
        let limits = EngineLimits {
            seats: 3,
            pool_blocks: 7,
            max_blocks: 4,
            max_rows: 64,
            verify_lanes: 3,
            state_pages: 0,
            attention_accumulate: None,
        };
        let mut served =
            ServedModel::new(FakeEngine::new(3), &small_shape(), &limits).expect("served");
        let row = served.row_bytes();
        let tokens: Vec<u32> = (0..64).map(|n| (n % 8) as u32).collect();
        served
            .execute_payload(true, &payload(0, 0, &tokens[..40]), row)
            .expect("a prompt");
        let image = export_seat_in(&mut served, 0, (0, 40), 0, 1 << 20);
        served
            .execute_payload(true, &payload(1, 0, &tokens), row)
            .expect("the last four blocks");
        assert_eq!(served.seats().free_blocks(), 0);
        let seat = served.acquire_seat().expect("a seat");
        let answer =
            import_seat_in(&mut served, seat.seat, (0, 40), &image, 1 << 20).expect("an answer");
        assert_eq!(
            (answer.positions, answer.exhausted),
            (0, SeatAcquireRepr::EXHAUSTED_BLOCKS)
        );
        let slot = seat.seat as usize;
        assert_eq!(
            (served.seats().held(slot), served.seats().held_blocks(slot)),
            (0, 0)
        );
        assert_eq!(served.seats().free_blocks(), 0);
        // once the room is back the same image lands
        served.release_seat(1).expect("released");
        let answer = import_seat_in(&mut served, seat.seat, (0, 40), &image, 1 << 20);
        assert_eq!(answer.map(|a| a.positions), Ok(40));
    }

    /// **A dense seat moves by block-aligned ranges**: a tail ending where the seat stands leaves and lands on a seat
    /// standing at its start, which then exports the same bytes; a start off the block grid or an end off it short of
    /// where the seat stands is a miss; the limits say ranged.
    ///
    /// **Mutation.** Export the blocks from the seat's first, or import onto a seat standing elsewhere: this fails.
    #[test]
    fn a_dense_seat_moves_by_block_aligned_ranges() {
        let limits = EngineLimits {
            seats: 3,
            pool_blocks: 12,
            max_blocks: 4,
            max_rows: 64,
            verify_lanes: 3,
            state_pages: 0,
            attention_accumulate: None,
        };
        let engine = FakeEngine {
            rewinds: true,
            ..FakeEngine::new(3)
        };
        let mut served = ServedModel::new(engine, &small_shape(), &limits).expect("served");
        let row = served.row_bytes();
        let tokens: Vec<u32> = (0..40).map(|n| (n % 8) as u32).collect();
        served
            .execute_payload(true, &payload(0, 0, &tokens), row)
            .expect("a prompt");
        let limits = served.seat_image_limits(0).expect("limits");
        assert_eq!(
            (
                limits.ranged,
                limits.carries_drafter,
                limits.seat_reads_unfenced,
                limits.host_tier_reachable
            ),
            (1, 0, 0, 1)
        );
        assert_eq!(
            limits.max_image_bytes,
            SEAT_IMAGE_HEADER_BYTES as u64 + 4 * 4
        );
        let tail = export_seat_in(&mut served, 0, (16, 24), 0, 5);
        assert_eq!(
            tail.len(),
            SEAT_IMAGE_HEADER_BYTES + 2 * 4,
            "blocks 1 and 2, no state"
        );
        let ids = served.seats().blocks_of(0, 3).expect("the blocks");
        let expected: Vec<u8> = ids[1..].iter().flat_map(|id| id.to_le_bytes()).collect();
        assert_eq!(
            &tail[SEAT_IMAGE_HEADER_BYTES..],
            &expected[..],
            "the tail's own blocks"
        );
        assert!(export_seat_in(&mut served, 0, (0, 32), 0, 64).len() > SEAT_IMAGE_HEADER_BYTES);
        for range in [(8, 24), (16, 20), (16, 25)] {
            let query = seat_image_of(0, range, 0, 0, 0);
            assert_eq!(served.export_seat(&query, &mut []), Ok(0), "{range:?}");
        }
        // a seat standing at 16 takes the tail and stands at 40
        served
            .execute_payload(true, &payload(1, 0, &tokens[..16]), row)
            .expect("a prefix");
        let answer = import_seat_in(&mut served, 1, (16, 24), &tail, 3).expect("imported");
        assert_eq!(answer.positions, 40);
        assert_eq!(served.seats().held(1), 40);
        assert_eq!(export_seat_in(&mut served, 1, (16, 24), 0, 1 << 20), tail);
        // a seat standing elsewhere refuses it
        served
            .execute_payload(true, &payload(2, 0, &tokens[..8]), row)
            .expect("a shorter prefix");
        let refused = import_seat_in(&mut served, 2, (16, 24), &tail, 1 << 20);
        assert_eq!(
            refused.map_err(|refusal| refusal.cross()),
            Err(Status::INVALID)
        );
    }

    /// **The limits of a hybrid model**: not ranged, no drafter section without a drafter's context, the window group
    /// 30 moves in, and the widest image a window of blocks and the state page.
    #[test]
    fn a_hybrid_models_seat_image_limits() {
        let served = served_with_prompt(4);
        let limits = served.seat_image_limits(0).expect("limits");
        assert_eq!(limits.ranged, 0);
        assert_eq!(limits.carries_drafter, 0);
        assert_eq!(
            limits.window_bytes,
            tenta_device::plugin::repr::PREFIX_TRANSFER_WINDOW_BYTES as u64
        );
        assert_eq!(
            limits.max_image_bytes,
            SEAT_IMAGE_HEADER_BYTES as u64 + 32 * 4 + 64
        );
        assert!(limits.admit().is_ok());
    }

    /// **An encode word answers each input into its own destination, in order, on an empty seat; a seat that holds
    /// positions is refused retryably, a destination of the wrong width, an input past the window and a refusal
    /// part-way write nothing.**
    #[test]
    fn an_encode_answers_each_input_into_its_destination_and_writes_nothing_on_a_refusal() {
        use crate::plugin::serving::NvidiaEncodeRequest;
        let mut served = served(3, 8, 4);
        let request = |tokens: &[u32], output: u32, select: &[u32]| NvidiaEncodeRequest {
            tokens: tokens.to_vec(),
            select: select.to_vec(),
            output,
        };
        let inputs = [request(&[1, 2, 3], 1, &[]), request(&[4, 5], 2, &[10, 20])];
        let (mut a, mut b) = ([0f32; 4], [0f32; 2]);
        {
            let mut outputs: Vec<&mut [f32]> = vec![&mut a, &mut b];
            assert_eq!(served.encode(0, &inputs, &mut outputs), Ok(2));
        }
        assert_eq!(a, [6.0; 4]);
        assert_eq!(b, [19.0, 29.0]);
        assert_eq!(served.encode_window(), (8, false));
        // a destination of the wrong width: nothing is written
        let (mut wrong, mut again) = ([0f32; 3], [0f32; 2]);
        {
            let mut outputs: Vec<&mut [f32]> = vec![&mut wrong, &mut again];
            assert!(served.encode(0, &inputs, &mut outputs).is_err());
        }
        assert_eq!((wrong, again), ([0.0; 3], [0.0; 2]));
        // a refusal part-way (the second input's token) leaves the first destination as it was
        let bad = [request(&[1], 1, &[]), request(&[500], 1, &[])];
        let (mut first, mut second) = ([7f32; 4], [7f32; 4]);
        {
            let mut outputs: Vec<&mut [f32]> = vec![&mut first, &mut second];
            assert!(served.encode(0, &bad, &mut outputs).is_err());
        }
        assert_eq!((first, second), ([7.0; 4], [7.0; 4]));
        // an input past the window, an empty input, a count that does not match
        let long = [request(&[1; 9], 1, &[])];
        let mut one = [0f32; 4];
        assert!(served.encode(0, &long, &mut [&mut one[..]]).is_err());
        assert!(
            served
                .encode(0, &[request(&[], 1, &[])], &mut [&mut one[..]])
                .is_err()
        );
        assert!(served.encode(0, &inputs, &mut [&mut one[..]]).is_err());
        // an input the engine refuses at the word's admission is the caller's fault before any work, never a failed engine
        let mut kept = [7f32; 4];
        assert_eq!(
            served.encode(
                0,
                &[request(&[1], 1, &[]), request(&[1], 7, &[])],
                &mut [&mut kept[..], &mut one[..]]
            ),
            Err(NvidiaRefusal::InvalidCall(
                "an encode input the model does not answer"
            ))
        );
        assert_eq!(kept, [7.0; 4]);
        // a seat that holds positions is refused with the retryable class
        let mut held = served_with_prompt(4);
        let outcome = held.encode(0, &inputs[..1], &mut [&mut one[..]]);
        assert!(
            matches!(outcome, Err(NvidiaRefusal::StillHeld(_))),
            "{outcome:?}"
        );
    }

    /// **A seat holding a block of the host store is not parked** (a miss, nothing read): the 3090's two-model cell without
    /// the page fix parked a streamed seat, read a store id out of the card's pool and poisoned the backend. A seat of 26
    /// blocks over a card of 20 and a store of 16 spills its oldest blocks into the store and is then refused the park.
    ///
    /// **Mutation.** Drop the store check from `park_prefix`: the park reads the store ids out of the pool and answers a
    /// parked seat.
    #[test]
    fn a_seat_holding_store_blocks_is_not_parked() {
        let ledger = tenta_cache::device_ledger::DeviceLedger::new();
        let rule = crate::plugin::seats::SpillRule {
            keep: 2,
            quantum: 2,
        };
        let block = served_with_blocks(2, 20, 256, 32).seats().block_bytes();
        let mut served =
            served_with_store_on_one_budget(&ledger, (2, 20, 32), 21 * block, (16, rule));
        served.engine.rewinds = true;
        served.seats.set_rewinds(true);
        assert_eq!(served.reserve_seat(0, 26 * 16).expect("asked").granted, 1);
        let mut rows = vec![vec![0.0f32; VOCABULARY]; 1];
        for (first, len, seed) in [(0, 256, 3), (256, 160, 4)] {
            let mut views: Vec<&mut [f32]> = rows.iter_mut().map(Vec::as_mut_slice).collect();
            assert_eq!(
                served.prefill_rows(&[chunk_of(0, true, first, len, seed)], &mut views),
                Ok(1)
            );
        }
        assert!(served.seats().store_extent() > 0, "the seat streams");
        served.set_prefix_store_budget(0, 1 << 30).expect("budget");
        assert_eq!(served.park_prefix(0, 416, 11), Ok(false));
    }

    /// **A seat image into a seat holding blocks of the host key/value store answers `EXHAUSTED_BLOCKS` with nothing taken**
    /// (the seat's positions, blocks and the store's extent as they were; the host keeps the image for the request's next
    /// seat) and the record names the seat, OTHER, not the room. **Mutation caught:** the store check dropped (the import
    /// maps before it refuses) or its record dropped.
    #[test]
    fn a_seat_image_into_a_seat_holding_store_blocks_answers_the_blocks_dry_and_takes_nothing() {
        use crate::plugin::reason;
        use tenta_device::plugin::repr::RefusalReasonRepr as Reason;
        /// The device's record and this thread's device, given back however the test ends.
        struct Recording(u64);
        impl Drop for Recording {
            fn drop(&mut self) {
                reason::clear(self.0);
                reason::forget_current();
            }
        }
        let device = Recording(0x7115);
        reason::set_current(device.0);
        reason::clear(device.0);
        let ledger = tenta_cache::device_ledger::DeviceLedger::new();
        let rule = crate::plugin::seats::SpillRule {
            keep: 2,
            quantum: 2,
        };
        let block = served_with_blocks(2, 20, 256, 32).seats().block_bytes();
        let mut served =
            served_with_store_on_one_budget(&ledger, (2, 20, 32), 21 * block, (16, rule));
        served.engine.rewinds = true;
        served.seats.set_rewinds(true);
        assert_eq!(served.acquire_seat().expect("a seat").seat, 0);
        assert_eq!(served.reserve_seat(0, 26 * 16).expect("asked").granted, 1);
        let mut rows = vec![vec![0.0f32; VOCABULARY]; 1];
        for (first, len, seed) in [(0, 256, 3), (256, 160, 4)] {
            let mut views: Vec<&mut [f32]> = rows.iter_mut().map(Vec::as_mut_slice).collect();
            assert_eq!(
                served.prefill_rows(&[chunk_of(0, true, first, len, seed)], &mut views),
                Ok(1)
            );
        }
        let extent = served.seats().store_extent();
        assert!(extent > 0, "the seat streams");
        let stood = (
            served.seats().held(0),
            served.seats().held_blocks(0),
            served.seats().free_blocks(),
        );
        let image = vec![0u8; 64];
        let answer = served.import_seat(&seat_image_of(0, (416, 432), 0, 64, 0), &image);
        assert_eq!(
            answer.map(|answer| answer.exhausted),
            Ok(SeatAcquireRepr::EXHAUSTED_BLOCKS)
        );
        let record = reason::last(device.0);
        assert_eq!(
            (record.code, record.text()),
            (
                Reason::OTHER,
                Some("import-missed: the seat holds blocks of the host key/value store")
            )
        );
        assert_eq!(
            (
                served.seats().held(0),
                served.seats().held_blocks(0),
                served.seats().free_blocks(),
            ),
            stood,
            "nothing taken"
        );
        assert_eq!(served.seats().store_extent(), extent);
    }

    /// **A seat swapped out is copied to host memory and comes back into an empty seat standing where it stood,
    /// with the state folded there; a store without the budget, a seat not at the asked positions and a restore
    /// into a busy seat are a miss or a refusal, and a drop gives the copy back.** The store is reserved whole when its
    /// budget is set, and that budget is refused while a seat is parked in it.
    #[test]
    fn a_parked_seat_comes_back_standing_where_it_stood() {
        let mut served = served_with_prompt(256);
        let row = served.row_bytes();
        // no budget: a miss with nothing moved
        assert_eq!(served.park_prefix(0, 256, 11), Ok(false));
        served.set_prefix_store_budget(0, 1 << 20).expect("budget");
        // not where the seat stands: a miss
        assert_eq!(served.park_prefix(0, 255, 11), Ok(false));
        assert_eq!(served.park_prefix(1, 256, 11), Ok(false), "an empty seat");
        assert_eq!(served.park_prefix(0, 256, 11), Ok(true));
        assert_eq!(
            served.park_prefix(0, 256, 11),
            Ok(false),
            "a handle held already"
        );
        let kept = served.parked.bytes();
        assert!(kept > 0);
        // the store was reserved whole at its budget, and its budget is set again only once nothing is parked
        assert_eq!(served.engine.image_banks.park.len(), 1 << 20);
        assert!(matches!(
            served.set_prefix_store_budget(0, 1 << 21),
            Err(NvidiaRefusal::PoolShort { .. })
        ));
        assert_eq!(served.prefix_store_budget(), 1 << 20);
        // the host releases the swapped seat; its blocks go back to the pool
        let free = served.seats().free_blocks();
        served.release_seat(0).expect("release");
        assert!(served.seats().free_blocks() > free);
        // it comes back into another empty seat, standing at 256 with the state folded there
        assert_eq!(served.unpark_prefix(2, 99), Ok(0), "a handle nobody holds");
        assert_eq!(served.unpark_prefix(2, 11), Ok(256));
        assert_eq!(served.seats().held(2), 256);
        let mut presence = [0_u8; 1];
        let next = served
            .decode_batched(&[step(2, 3, 256)], &mut presence, row)
            .expect("the restored seat steps");
        assert_eq!(
            next[3], 257.0,
            "the state it was given folds the next token"
        );
        // a seat that holds positions is refused
        assert!(served.unpark_prefix(2, 11).is_err());
        // the copy stays until the host drops it
        assert_eq!(served.parked.bytes(), kept);
        assert_eq!(served.drop_parked_prefix(2, 11), Ok(true));
        assert_eq!(served.drop_parked_prefix(2, 11), Ok(false));
        assert_eq!(served.parked.bytes(), 0);
        assert_eq!(served.parked.len(), 0);
        // a store without the room for a seat is a miss
        served.set_prefix_store_budget(0, kept - 1).expect("budget");
        assert_eq!(served.park_prefix(2, 257, 12), Ok(false));
    }

    /// **A parked-seat store whose pages are refused never fails the start** (`hold_park_store`): a budget of 256 MiB on a
    /// card that pins at most 100 MiB holds 64 MiB (halved twice) and parks a seat into it; one that pins 10 MiB holds none
    /// (half of 64 MiB is under the least store) and every park is a miss with nothing moved; a budget set while the queue
    /// went uncertain is refused by name.
    ///
    /// **Mutation.** Refuse the budget at the first refusal, keep halving under the least store, or keep the ranges of the
    /// size asked: this fails.
    #[test]
    fn a_park_store_the_system_refuses_is_cut_and_the_start_stands() {
        const MIB: u64 = 1 << 20;
        let mut served = served_with_prompt(256);
        served.engine.image_banks.pins_most = Some(100 << 20);
        served
            .set_prefix_store_budget(0, 256 * MIB)
            .expect("a refused pin is no refusal of the start");
        assert_eq!(served.engine.image_banks.park.len(), 64 << 20);
        assert_eq!(served.parked.free_store_bytes(), 64 * MIB);
        assert_eq!(served.park_prefix(0, 256, 11), Ok(true));
        assert_eq!(served.drop_parked_prefix(0, 11), Ok(true));

        served.engine.image_banks.pins_most = Some(10 << 20);
        served
            .set_prefix_store_budget(0, 256 * MIB)
            .expect("no store is no refusal of the start");
        assert!(served.engine.image_banks.park.is_empty());
        assert_eq!(served.parked.free_store_bytes(), 0);
        assert_eq!(served.park_prefix(0, 256, 12), Ok(false), "a miss");
        assert_eq!(served.parked.bytes(), 0);

        served.engine.image_banks.uncertain = true;
        assert!(matches!(
            served.set_prefix_store_budget(0, MIB),
            Err(NvidiaRefusal::PoolShort { .. })
        ));
    }

    /// **A seat swapped in on a card that spills holds on the card no more than the share the card makes, its oldest blocks
    /// placed straight in store slots** (AMD's `map_import_pieces` over the shared `prepare_import_room` and
    /// `place_import_lead`): seat 0's eight blocks parked and released, seat 1 holds eight blocks of a budget of twelve, and
    /// the parked copy comes back into seat 2 (promised first, as the host promises a swap-in) with its two newest blocks on
    /// the card (the keep tail, the two seat 1 gave for it beside the state pages) and its six oldest in store slots, the
    /// copy's bytes in every block where it lies, and the seat steps.
    ///
    /// **Mutation.** Map the image whole on the card: seat 2 holds no store slot and seat 1 spills six.
    #[test]
    fn a_swap_in_on_a_spilling_card_places_its_oldest_blocks_in_store_slots() {
        let ledger = tenta_cache::device_ledger::DeviceLedger::new();
        let block = served_with_blocks(3, 12, 16, 16).seats().block_bytes();
        let rule = crate::plugin::seats::SpillRule {
            keep: 2,
            quantum: 1,
        };
        let mut served =
            served_with_store_on_one_budget(&ledger, (3, 12, 16), 12 * block, (32, rule));
        served.engine.ring_bytes = 0;
        served.engine.ring_slot_bytes = block / 2;
        let row = served.row_bytes();
        served
            .set_prefix_store_budget(0, 1 << 20)
            .expect("the park's budget");
        assert_eq!(served.reserve_seat(0, 8 * 16).expect("asked").granted, 1);
        served
            .execute_payload(true, &payload(0, 0, &tokens(128)), row)
            .expect("seat 0's prompt");
        let held_bytes = |served: &ServedModel<FakeEngine>, seat: usize| {
            let blocks = served.seats().blocks_of(seat, 8).expect("blocks");
            let mut image = vec![0_u8; 4 * blocks.len()];
            StepEngine::export_blocks(&served.engine, &blocks, 0, &mut image).expect("the bytes");
            image
        };
        let image = held_bytes(&served, 0);
        assert_eq!(served.park_prefix(0, 128, 11), Ok(true));
        served.release_seat(0).expect("released");
        assert_eq!(served.reserve_seat(1, 8 * 16).expect("asked").granted, 1);
        served
            .execute_payload(true, &payload(1, 0, &tokens(128)), row)
            .expect("seat 1's prompt");
        let base = served.seats().store_base().expect("a store");
        let on_card = |served: &ServedModel<FakeEngine>, seat: usize| {
            let held = served.seats().held_blocks(seat);
            let blocks = served.seats().blocks_of(seat, held).expect("blocks");
            (
                blocks.iter().filter(|block| **block < base).count(),
                blocks.iter().filter(|block| **block >= base).count(),
            )
        };
        assert_eq!(on_card(&served, 1), (8, 0), "seat 1 whole on the card");

        // the host promises the swap-in first
        assert_eq!(served.reserve_seat(2, 8 * 16).expect("asked").granted, 1);
        assert_eq!(served.unpark_prefix(2, 11), Ok(128));
        assert_eq!(served.seats().held(2), 128);
        let (card, stored) = on_card(&served, 2);
        assert_eq!(
            (card, stored),
            (2, 6),
            "the keep tail on the card, the lead in store slots"
        );
        assert_eq!(
            on_card(&served, 1),
            (6, 2),
            "seat 1 spilled exactly the blocks the keep tail lacked"
        );
        assert_eq!(
            held_bytes(&served, 2),
            image,
            "the copy's bytes where they lie"
        );
        let mut presence = [0_u8; 1];
        let next = served
            .decode_batched(&[step(2, 3, 128)], &mut presence, row)
            .expect("the swapped-in seat steps");
        assert_eq!(next[3], 129.0, "the state folds the next token");
    }

    /// **A boundary inside the last pass publishes from the engine's staging**: the seat stands at 512, the handle at 256
    /// attaches a seat that then stands at 256 with the state folded there; a position the engine no longer holds is a
    /// miss, and the store says in-pass snapshots are available.
    #[test]
    fn a_boundary_inside_the_last_pass_publishes_from_the_staging() {
        let mut served = served_with_prompt(512);
        let row = served.row_bytes();
        assert_eq!(
            served.snapshot_store(0).expect("store").flags,
            tenta_device::plugin::repr::SnapshotStoreRepr::FLAG_IN_PASS_SNAPSHOTS
        );
        // 128 is not on the grid, 768 is past the seat
        assert_eq!(served.publish_prefix(&share_of(0, 7, 128, 5)), Ok(0));
        assert_eq!(served.publish_prefix(&share_of(0, 7, 768, 5)), Ok(0));
        assert_eq!(served.publish_prefix(&share_of(0, 7, 256, 5)), Ok(1));
        assert_eq!(served.attach_prefix(&share_of(1, 7, 256, 5)), Ok(256));
        assert_eq!(served.seats().held(1), 256);
        let mut presence = [0_u8; 1];
        let next = served
            .decode_batched(&[step(1, 3, 256)], &mut presence, row)
            .expect("the attached seat steps");
        assert_eq!(next[3], 257.0, "the state at 256 folds the next token");
        // the seat's end is the live state, as before
        assert_eq!(served.publish_prefix(&share_of(0, 8, 512, 5)), Ok(1));
    }

    /// **A published prefix attaches into an empty seat, which then stands there with the state folded there and
    /// decodes on; the original keeps running; a drop frees the blocks only with the last holder.**
    #[test]
    fn a_published_prefix_attaches_and_the_seat_continues_from_its_state() {
        let mut served = served_with_prompt(256);
        let row = served.row_bytes();
        let free = served.seats().free_blocks();
        assert_eq!(served.publish_prefix(&share_of(0, 7, 256, 5)), Ok(1));
        assert_eq!(served.snapshot_store(0).expect("store").held, 1);
        assert_eq!(served.attach_prefix(&share_of(1, 7, 256, 5)), Ok(256));
        assert_eq!(served.seats().held(1), 256);
        assert_eq!(
            served.seats().free_blocks(),
            free,
            "an attach spends no block"
        );
        let mut presence = [0_u8; 1];
        let next = served
            .decode_batched(&[step(1, 3, 256)], &mut presence, row)
            .expect("the attached seat steps");
        assert_eq!(
            next[3], 257.0,
            "the state it was given folds the next token"
        );
        // The publisher is untouched.
        let own = served
            .decode_batched(&[step(0, 3, 256)], &mut presence, row)
            .expect("the publisher steps");
        assert_eq!(own[3], 257.0);
        let holding = served
            .prefix_holding(&share_of(0, 7, 0, 5))
            .expect("holding");
        assert_eq!(holding.handle_freeable, 0, "two seats still map the blocks");
        served.release_seat(0).expect("release");
        served.release_seat(1).expect("release");
        let holding = served
            .prefix_holding(&share_of(2, 7, 0, 5))
            .expect("holding");
        assert_eq!(
            holding.handle_freeable, 16,
            "only the handle holds them now"
        );
        assert_eq!(served.drop_prefix(&share_of(2, 7, 0, 5)), Ok(1));
        assert_eq!(served.drop_prefix(&share_of(2, 7, 0, 5)), Ok(0));
        assert_eq!(
            served.seats().free_blocks(),
            64,
            "the last holder freed them"
        );
    }

    /// **Misses, not errors**: off the grid, not where the seat stands, a foreign request, the wrong count, and a
    /// store without a free page; a handle published twice and an attach to a seat holding blocks are refused.
    #[test]
    fn publish_and_attach_miss_where_they_must() {
        let mut served = served_with_prompt(256);
        assert_eq!(
            served.publish_prefix(&share_of(0, 7, 128, 5)),
            Ok(0),
            "off the 256 grid"
        );
        assert_eq!(
            served.publish_prefix(&share_of(0, 7, 512, 5)),
            Ok(0),
            "the seat is not there"
        );
        assert_eq!(
            served.publish_prefix(&share_of(0, 7, 0, 5)),
            Ok(0),
            "no positions (the word's admission refuses them before this)"
        );
        assert_eq!(served.publish_prefix(&share_of(0, 7, 256, 5)), Ok(1));
        assert!(
            served.publish_prefix(&share_of(0, 7, 256, 5)).is_err(),
            "a live handle"
        );
        assert_eq!(
            served.attach_prefix(&share_of(1, 8, 256, 5)),
            Ok(0),
            "an unknown handle"
        );
        assert_eq!(
            served.attach_prefix(&share_of(1, 7, 256, 6)),
            Ok(0),
            "another tenant"
        );
        assert_eq!(
            served.attach_prefix(&share_of(1, 7, 128, 5)),
            Ok(0),
            "not the handle's own count"
        );
        assert!(
            served.attach_prefix(&share_of(0, 7, 256, 5)).is_err(),
            "a seat holding blocks"
        );
        assert!(
            served.set_snapshot_budget(0, 0).is_err(),
            "busy while a snapshot is held"
        );
        served.drop_prefix(&share_of(0, 7, 0, 5)).expect("drop");
        // A budget of one page: a second publication misses.
        served.set_snapshot_budget(0, 64).expect("one page");
        assert_eq!(served.publish_prefix(&share_of(0, 9, 256, 5)), Ok(1));
        assert_eq!(
            served.publish_prefix(&share_of(0, 10, 256, 5)),
            Ok(0),
            "no free page"
        );
        served.drop_prefix(&share_of(0, 9, 0, 5)).expect("drop");
        served.set_snapshot_budget(0, 0).expect("off");
        assert_eq!(
            served.publish_prefix(&share_of(0, 11, 256, 5)),
            Ok(0),
            "the store is off"
        );
    }

    // ---- group 22 --------------------------------------------------------------------------------

    fn run_in(slot: u32, first: u64, tokens: &[u32]) -> RunIn {
        RunIn {
            slot,
            first,
            tokens: tokens.to_vec(),
        }
    }

    /// **A greedy decode row tells the drafter its seat's next draft**: on `step_greedy`, a picked row names its seat, the
    /// position it wrote and its pick (the drafter drafts past it); a row read back names nothing. Mutation: drop the
    /// notice, or tell the read row too, or the seat's reach instead of the row's position: this fails.
    #[test]
    fn a_greedy_decode_row_tells_the_drafter_its_next_draft() {
        use tenta_device::plugin::repr::GreedyPickRepr;
        let mut served = served(3, 12, 16);
        let row = served.row_bytes();
        for slot in [0, 1] {
            served
                .execute_payload(true, &payload(slot, 0, &[1, 2, 3]), row)
                .expect("a prompt");
        }
        let steps = [step(0, 2, 3), step(1, 3, 3)];
        let mut read = vec![0.0_f32; VOCABULARY];
        let mut answers = [GreedyPickRepr::default()];
        served
            .decode_greedy_rows(
                &steps,
                &[1, 0],
                &mut [read.as_mut_slice()],
                &mut answers,
                &mut [0; 2],
            )
            .expect("a greedy decode");
        assert_eq!(
            served.engine.expected_after,
            vec![(0, 3, answers[0].token)],
            "the picked row alone, at the position it wrote"
        );
    }

    /// **`verify_greedy` answers, for a flagged run, `GreedyPickRepr::of_row` of the row `verify_rows` answers, and
    /// the other runs' rows as `verify_rows` does; the seats are pending either way.**
    #[test]
    fn a_greedy_verify_picks_the_rows_a_plain_verify_answers() {
        use tenta_device::plugin::repr::GreedyPickRepr;
        let runs = || {
            [
                run_in(0, 5, &[1, 2, 3, 4]),
                run_in(1, 5, &[6]),
                run_in(2, 5, &[3, 2]),
            ]
        };
        let prepare = || {
            let mut served = served(3, 12, 16);
            let row = served.row_bytes();
            for slot in [0, 1, 2] {
                served
                    .execute_payload(true, &payload(slot, 0, &[1, 2, 3, 4, 5]), row)
                    .expect("a prompt");
            }
            served
        };
        let mut plain = prepare();
        let row = plain.row_bytes();
        let all = plain.verify_rows(&runs(), 7 * row).expect("a plain verify");
        let rows: Vec<&[f32]> = all.chunks(VOCABULARY).collect();
        for flags in [[1u8, 0, 1], [0, 0, 0], [1, 1, 1], [0, 1, 0]] {
            let mut served = prepare();
            let carried: usize = runs()
                .iter()
                .zip(flags)
                .filter(|(_, flag)| *flag == 0)
                .map(|(run, _)| run.tokens.len())
                .sum();
            let (kept, picks) = served
                .verify_greedy(&runs(), &flags, carried * row)
                .expect("a greedy verify");
            let mut expected_rows = Vec::new();
            let mut expected_picks = Vec::new();
            let mut at = 0;
            for (run, flag) in runs().iter().zip(flags) {
                for _ in 0..run.tokens.len() {
                    if flag == 1 {
                        expected_picks.push(GreedyPickRepr::of_row(rows[at]));
                    } else {
                        expected_rows.extend_from_slice(rows[at]);
                    }
                    at += 1;
                }
            }
            assert_eq!(kept, expected_rows, "flags {flags:?}: the carried rows");
            assert_eq!(picks, expected_picks, "flags {flags:?}: the picks");
            // **the drafter is told each run and, for a greedy one, its picks** (its next draft, run ahead by the
            // round's first ask). Mutation: pass every run's picks, or none, or another run's: this fails
            let mut told = Vec::new();
            let mut at = 0;
            for (run, flag) in runs().iter().zip(flags) {
                let picks: Vec<u32> = (at..at + run.tokens.len())
                    .map(|row| GreedyPickRepr::of_row(rows[row]).token)
                    .collect();
                at += run.tokens.len();
                told.push((
                    run.slot as usize,
                    run.first as usize,
                    run.tokens.clone(),
                    (flag == 1).then_some(picks),
                ));
            }
            assert_eq!(
                served.engine.expected, told,
                "flags {flags:?}: the drafter told"
            );
            assert_eq!(served.seats().held(0), 9, "the seats are pending");
            assert!(
                served.verify_greedy(&runs(), &[0, 1], row).is_err(),
                "a flag a run"
            );
            assert!(
                served.verify_greedy(&runs(), &[0, 2, 0], row).is_err(),
                "a flag of zero or one"
            );
        }
    }

    fn sampling(seed: u64, top_k: u32) -> SamplingParamsRepr {
        SamplingParamsRepr {
            temperature: 1.0,
            top_p: 0.9,
            top_k,
            soft_cap: 0.0,
            seed,
            position: 3,
        }
    }

    /// **`verify_sampled` answers, for a run of kind `2`, `SampledPickRepr::of_row` of each row `verify_rows` answers
    /// under the run's parameters moved on by the row's index, whether the engine draws on its card or the rows are read
    /// and drawn here; kinds `0` and `1` answer as `verify_greedy` does; the seats are pending either way.**
    #[test]
    fn a_sampled_verify_draws_the_rows_a_plain_verify_answers() {
        use tenta_device::plugin::repr::GreedyPickRepr;
        let runs = || {
            [
                run_in(0, 5, &[1, 2, 3, 4]),
                run_in(1, 5, &[6]),
                run_in(2, 5, &[3, 2]),
            ]
        };
        let prepare = |draws: bool| {
            let mut served = served(3, 12, 16);
            served.engine.draws = draws;
            let row = served.row_bytes();
            for slot in [0, 1, 2] {
                served
                    .execute_payload(true, &payload(slot, 0, &[1, 2, 3, 4, 5]), row)
                    .expect("a prompt");
            }
            served
        };
        let mut plain = prepare(false);
        let row = plain.row_bytes();
        let all = plain.verify_rows(&runs(), 7 * row).expect("a plain verify");
        let rows: Vec<&[f32]> = all.chunks(VOCABULARY).collect();
        let params = [sampling(11, 0), sampling(12, 3), sampling(13, 1)];
        for kinds in [[2u8, 0, 1], [0, 0, 0], [2, 2, 2], [1, 2, 0], [0, 2, 2]] {
            for draws in [false, true] {
                let mut served = prepare(draws);
                let carried: usize = runs()
                    .iter()
                    .zip(kinds)
                    .filter(|(_, kind)| *kind == 0)
                    .map(|(run, _)| run.tokens.len())
                    .sum();
                let (kept, picks, drawn) = served
                    .verify_sampled(&runs(), &kinds, &params, carried * row)
                    .expect("a sampled verify");
                let (mut expected_rows, mut expected_picks, mut expected_drawn) =
                    (Vec::new(), Vec::new(), Vec::new());
                let mut at = 0;
                for ((run, kind), entry) in runs().iter().zip(kinds).zip(&params) {
                    for index in 0..run.tokens.len() {
                        match kind {
                            0 => expected_rows.extend_from_slice(rows[at]),
                            1 => expected_picks.push(GreedyPickRepr::of_row(rows[at])),
                            _ => expected_drawn.push(SampledPickRepr::of_row(
                                rows[at],
                                &entry.at_row(index as u64),
                            )),
                        }
                        at += 1;
                    }
                }
                assert_eq!(
                    kept, expected_rows,
                    "kinds {kinds:?} draws {draws}: the carried rows"
                );
                assert_eq!(
                    picks, expected_picks,
                    "kinds {kinds:?} draws {draws}: the greedy picks"
                );
                assert_eq!(
                    drawn, expected_drawn,
                    "kinds {kinds:?} draws {draws}: the sampled picks"
                );
                if draws {
                    assert_eq!(
                        *served.engine.drawn.borrow(),
                        expected_drawn.len(),
                        "the engine drew exactly the rows of kind 2"
                    );
                }
                assert_eq!(served.seats().held(0), 9, "the seats are pending");
                assert!(
                    served
                        .verify_sampled(&runs(), &[0, 1], &params, row)
                        .is_err(),
                    "a kind a run"
                );
                assert!(
                    served
                        .verify_sampled(&runs(), &[0, 3, 0], &params, row)
                        .is_err(),
                    "a kind past two"
                );
            }
        }
    }

    /// **`step_sampled` answers a step of kind `2` with `SampledPickRepr::of_row` of the row `step_rows` answers under
    /// the step's own parameters, a step of kind `1` with its greedy pick and a step of kind `0` with its row, in step
    /// order, whether the engine draws on its card or the rows are read here.**
    #[test]
    fn a_sampled_step_draws_the_rows_a_plain_step_answers() {
        use tenta_device::plugin::repr::GreedyPickRepr;
        let prepare = |draws: bool| {
            let mut served = served(4, 16, 16);
            served.engine.draws = draws;
            let row = served.row_bytes();
            for slot in 0..4 {
                served
                    .execute_payload(true, &payload(slot, 0, &[1, 2, 3, 4, 5]), row)
                    .expect("a prompt");
            }
            served
        };
        let batch = [step(3, 5, 5), step(0, 6, 5), step(2, 7, 5), step(1, 2, 5)];
        let mut plain = prepare(false);
        let mut all = [0f32; 4 * VOCABULARY];
        {
            let mut rows: Vec<&mut [f32]> = all
                .as_chunks_mut::<VOCABULARY>()
                .0
                .iter_mut()
                .map(|row| &mut row[..])
                .collect();
            plain
                .decode_rows(&batch, &mut [0; 4], &mut rows)
                .expect("a plain step");
        }
        let rows: Vec<&[f32]> = all.chunks(VOCABULARY).collect();
        let params = [
            sampling(1, 0),
            sampling(2, 2),
            sampling(3, 0),
            sampling(4, 1),
        ];
        for kinds in [
            [2u8, 2, 2, 2],
            [0, 0, 0, 0],
            [1, 1, 1, 1],
            [2, 0, 1, 2],
            [1, 2, 2, 0],
        ] {
            for draws in [false, true] {
                let mut served = prepare(draws);
                let count = |kind: u8| kinds.iter().filter(|candidate| **candidate == kind).count();
                let mut kept = vec![0f32; count(0) * VOCABULARY];
                let mut greedy = vec![GreedyPickRepr::default(); count(1)];
                let mut drawn = vec![SampledPickRepr::default(); count(2)];
                {
                    let mut destinations: Vec<&mut [f32]> = kept
                        .as_chunks_mut::<VOCABULARY>()
                        .0
                        .iter_mut()
                        .map(|row| &mut row[..])
                        .collect();
                    served
                        .decode_sampled_rows(
                            &batch,
                            &kinds,
                            &params,
                            &mut destinations,
                            &mut greedy,
                            &mut drawn,
                            &mut [0; 4],
                        )
                        .expect("a sampled step");
                }
                let (mut expected_rows, mut expected_greedy, mut expected_drawn) =
                    (Vec::new(), Vec::new(), Vec::new());
                for (at, kind) in kinds.iter().enumerate() {
                    match kind {
                        0 => expected_rows.extend_from_slice(rows[at]),
                        1 => expected_greedy.push(GreedyPickRepr::of_row(rows[at])),
                        _ => expected_drawn.push(SampledPickRepr::of_row(rows[at], &params[at])),
                    }
                }
                assert_eq!(
                    kept, expected_rows,
                    "kinds {kinds:?} draws {draws}: the rows"
                );
                assert_eq!(
                    greedy, expected_greedy,
                    "kinds {kinds:?} draws {draws}: the greedy picks"
                );
                assert_eq!(
                    drawn, expected_drawn,
                    "kinds {kinds:?} draws {draws}: the sampled picks"
                );
            }
        }
    }

    /// **Runs of different lengths verify in one pass, each row is the ordinary step's, the seats are pending and
    /// refuse every word but the commit; the commit keeps a prefix and the seat continues from the kept state.**
    #[test]
    fn a_verified_run_is_pending_until_its_commit_keeps_a_prefix() {
        let mut served = served(3, 12, 16);
        let row = served.row_bytes();
        for slot in [0, 1] {
            served
                .execute_payload(true, &payload(slot, 0, &[1, 2, 3, 4, 5]), row)
                .expect("a prompt");
        }
        let rows = served
            .verify_rows(&[run_in(0, 5, &[1, 2, 3, 4]), run_in(1, 5, &[6])], 5 * row)
            .expect("a verify pass");
        let at = |n: usize| &rows[n * VOCABULARY..(n + 1) * VOCABULARY];
        assert_eq!(
            at(0)[..4],
            [0.0, 5.0, 1.0, 6.0],
            "the first token of the first run"
        );
        assert_eq!(
            at(3)[..4],
            [0.0, 8.0, 4.0, 9.0],
            "the last token of the first run"
        );
        assert_eq!(at(4)[..4], [1.0, 5.0, 6.0, 6.0], "the run of one token");
        assert_eq!(served.seats().held(0), 9);
        assert_eq!(served.seats().held(1), 6);
        let mut presence = [0_u8; 1];
        assert_eq!(
            served.decode_batched(&[step(0, 1, 9)], &mut presence, row),
            Err(NvidiaRefusal::StillHeld(NvidiaHandleKind::Model)),
            "a pending seat is busy"
        );
        assert!(served.truncate_seat(0, 0).is_err(), "and cannot be cut");
        assert!(
            served.verify_rows(&[run_in(0, 9, &[1])], row).is_err(),
            "nor verified again"
        );
        assert!(
            served.commit_verified(&[(0, 5)]).is_err(),
            "more than its run"
        );
        assert!(
            served.commit_verified(&[(1, 0)]).is_err(),
            "less than a run of one"
        );
        assert!(
            served.commit_verified(&[(2, 1)]).is_err(),
            "a seat that is not pending"
        );
        assert_eq!(served.commit_verified(&[(0, 2), (1, 1)]), Ok(2));
        assert_eq!(served.seats().held(0), 7, "5 + the 2 kept");
        assert_eq!(served.seats().held(1), 6);
        let next = served
            .decode_batched(&[step(0, 3, 7)], &mut presence, row)
            .expect("the seat continues");
        assert_eq!(
            next[..4],
            [0.0, 7.0, 3.0, 8.0],
            "from the state after the kept tokens"
        );
    }

    /// A model of `seats` seats over windows of four blocks whose limits name `lanes` verify lanes.
    fn served_lanes(seats: usize, lanes: usize) -> ServedModel<FakeEngine> {
        let limits = EngineLimits {
            seats,
            pool_blocks: 4 * seats,
            max_blocks: 4,
            max_rows: 16,
            verify_lanes: lanes,
            state_pages: 0,
            attention_accumulate: None,
        };
        ServedModel::new(FakeEngine::new(seats), &small_shape(), &limits).expect("served")
    }

    /// **A seat promised undrafted verifies no run** (the series review's H2): a prompt lookup's run of more than one
    /// token over a repeating prompt (the host's lookup drafts beside a drafter that proposes nothing) answers the
    /// ordinary `BUSY` by name before any block or record is admitted, so nothing is backed, given back or taken inside
    /// the pass (the run at an extent boundary that backed an extent, gave it up for its shadow and failed the shadow
    /// inside the pass, `PARTIAL`, the request ended); the host steps its tokens plain. A run of one token is a step and
    /// runs; a drafting seat's run is verified as before.
    /// **Mutation caught:** the undrafted check dropped (the run verified, a lane and a shadow taken), or applied to runs of
    /// one token.
    #[test]
    fn an_undrafted_seat_verifies_no_lookup_run() {
        let mut served = served_lanes(2, 2);
        let row = served.row_bytes();
        // a repeating prompt whose lookup proposes its own continuation
        for slot in 0..2 {
            served
                .execute_payload(true, &payload(slot, 0, &[5, 6]), row)
                .expect("a prompt");
        }
        served.engine.state_draft(0, false);
        let refused = served.verify_rows(&[run_in(0, 2, &[5, 6, 5])], 3 * row);
        assert_eq!(refused, Err(NvidiaRefusal::VerifyUndrafted { seat: 0 }));
        assert_eq!(refused.unwrap_err().status(), Status::BUSY, "ordinary");
        assert_eq!(served.seats().held(0), 2, "nothing moved");
        assert!(!served.pending.contains_key(&0), "no lane taken");
        assert!(!served.engine.runs.contains_key(&0), "no pass ran");
        served
            .verify_rows(&[run_in(0, 2, &[5])], row)
            .expect("a run of one token is a step");
        served
            .verify_rows(&[run_in(1, 2, &[5, 6])], 2 * row)
            .expect("a drafting seat verifies");
    }

    /// **K lanes shared by the seats**: the seal allocates the lanes the limits name; a run of more than one token
    /// holds one from its verify to its commit or release and a run of one token none; runs that would hold more lanes
    /// than there are are refused `BUSY` by name before any seat moves, and served once a lane is free.
    /// **Mutation caught:** a check that counts runs of one token, forgets the runs already pending, or frees no lane at
    /// a commit or a release.
    #[test]
    fn verify_lanes_are_shared_and_more_runs_than_lanes_are_busy() {
        let mut served = served_lanes(4, 2);
        assert_eq!(served.engine.lanes, Some(2), "allocated at the seal");
        let row = served.row_bytes();
        for slot in 0..4 {
            served
                .execute_payload(true, &payload(slot, 0, &[1, 2]), row)
                .expect("a prompt");
        }
        // two runs of two tokens take both lanes; a run of one beside them takes none
        served
            .verify_rows(
                &[
                    run_in(0, 2, &[1, 2]),
                    run_in(1, 2, &[3, 4]),
                    run_in(2, 2, &[5]),
                ],
                5 * row,
            )
            .expect("two lanes");
        let third = served.verify_rows(&[run_in(3, 2, &[6, 7])], 2 * row);
        assert_eq!(third, Err(NvidiaRefusal::VerifyLanesFull { lanes: 2 }));
        assert_eq!(third.unwrap_err().status(), Status::BUSY, "retryable");
        assert_eq!(served.seats().held(3), 2, "nothing moved");
        assert!(!served.pending.contains_key(&3));
        served
            .verify_rows(&[run_in(3, 2, &[6])], row)
            .expect("a run of one token needs no lane");
        assert_eq!(served.commit_verified(&[(3, 1), (2, 1)]), Ok(2));
        assert_eq!(
            served.verify_rows(&[run_in(3, 3, &[6, 7])], 2 * row),
            Err(NvidiaRefusal::VerifyLanesFull { lanes: 2 }),
            "committing runs of one token frees no lane"
        );
        // a commit frees its lane for the next run
        assert_eq!(served.commit_verified(&[(0, 1)]), Ok(1));
        served
            .verify_rows(&[run_in(3, 3, &[6, 7])], 2 * row)
            .expect("the freed lane");
        // a release frees its lane too
        served.release_seat(1).expect("release");
        served
            .execute_payload(true, &payload(1, 0, &[1, 2]), row)
            .expect("a new prompt");
        served
            .verify_rows(&[run_in(1, 2, &[6, 7])], 2 * row)
            .expect("the released lane");
        assert_eq!(served.commit_verified(&[(1, 2), (3, 0)]), Ok(2));
        // one call of more runs than all the lanes is refused whole
        assert_eq!(
            served.verify_rows(
                &[
                    run_in(0, 3, &[1, 2]),
                    run_in(1, 4, &[1, 2]),
                    run_in(3, 3, &[1, 2])
                ],
                6 * row
            ),
            Err(NvidiaRefusal::VerifyLanesFull { lanes: 2 })
        );
        assert_eq!(
            (
                served.seats().held(0),
                served.seats().held(1),
                served.seats().held(3)
            ),
            (3, 4, 3)
        );
    }

    /// **A verify call carries at most [`VERIFY_PASS_ROWS`] rows, whatever the engine's pass**: 64 rows verify on a model
    /// whose steps carry 128, 65 are refused `INVALID` by the bound's name before any seat moves.
    #[test]
    fn a_verify_call_past_the_pass_rows_is_refused_by_name() {
        let mut served = served(3, 12, 128);
        let row = served.row_bytes();
        for slot in 0..3 {
            served
                .execute_payload(true, &payload(slot, 0, &[1, 2]), row)
                .expect("a prompt");
        }
        let long = [3_u32; 32];
        let wide = served
            .verify_rows(
                &[run_in(0, 2, &long), run_in(1, 2, &long), run_in(2, 2, &[4])],
                65 * row,
            )
            .unwrap_err();
        assert_eq!(
            wide,
            NvidiaRefusal::InvalidCall(
                "a verify call of more rows than the model's verify_call_rows"
            )
        );
        assert_eq!(wide.status(), Status::INVALID);
        assert_eq!(
            (0..3)
                .map(|seat| served.seats().held(seat))
                .collect::<Vec<_>>(),
            [2, 2, 2],
            "nothing moved"
        );
        let rows = served
            .verify_rows(
                &[
                    run_in(0, 2, &long),
                    run_in(1, 2, &long[..31]),
                    run_in(2, 2, &[4]),
                ],
                64 * row,
            )
            .expect("64 rows");
        assert_eq!(rows.len(), VERIFY_PASS_ROWS * VOCABULARY);
    }

    /// **Two verify passes may wait for their commits, as a round of two calls does; a third is refused `BUSY` by
    /// name** before any seat moves (each waiting pass holds a saved set, `VERIFY_SAVED_SETS`), and served once a
    /// commit frees a set. A pass of runs of one token holds no set. **Mutation caught:** a count of the runs rather
    /// than of their passes, or of runs of one token.
    #[test]
    fn a_third_waiting_verify_pass_is_busy_by_name() {
        let mut served = served_lanes(4, 4);
        let row = served.row_bytes();
        for slot in 0..4 {
            served
                .execute_payload(true, &payload(slot, 0, &[1, 2]), row)
                .expect("a prompt");
        }
        // the round's two calls: each a run of two tokens, beside a run of one in the first
        served
            .verify_rows(&[run_in(0, 2, &[1, 2]), run_in(1, 2, &[3])], 3 * row)
            .expect("the first call");
        served
            .verify_rows(&[run_in(2, 2, &[4, 5])], 2 * row)
            .expect("the second call");
        let third = served.verify_rows(&[run_in(3, 2, &[6])], row).unwrap_err();
        assert_eq!(
            third,
            NvidiaRefusal::VerifyPassesPending {
                sets: crate::engine::VERIFY_SAVED_SETS
            }
        );
        assert_eq!(third.status(), Status::BUSY);
        assert!(third.to_string().contains("VERIFY_SAVED_SETS"), "{third}");
        assert_eq!(served.seats().held(3), 2, "nothing moved");
        // committing the first call's runs frees its set, whatever the second's wait
        assert_eq!(served.commit_verified(&[(0, 1), (1, 1)]), Ok(2));
        served
            .verify_rows(&[run_in(3, 2, &[6, 7])], 2 * row)
            .expect("a freed set");
        assert_eq!(served.commit_verified(&[(2, 2), (3, 0)]), Ok(2));
    }

    /// **No lane is a model planned never to verify**: the seal allocates nothing and `verify_rows` is refused
    /// `UNSUPPORTED` by name, with nothing moved; the seat keeps decoding.
    #[test]
    fn no_verify_lanes_refuse_verify_unsupported_by_name() {
        let mut served = served_lanes(2, 0);
        assert_eq!(served.engine.lanes, None, "nothing allocated");
        let row = served.row_bytes();
        served
            .execute_payload(true, &payload(0, 0, &[1, 2]), row)
            .expect("a prompt");
        for runs in [vec![run_in(0, 2, &[1, 2])], vec![run_in(0, 2, &[1])]] {
            let refused = served.verify_rows(&runs, 2 * row).unwrap_err();
            assert_eq!(refused, NvidiaRefusal::VerifyNotPlanned);
            assert_eq!(refused.status(), Status::UNSUPPORTED);
            assert!(refused.to_string().contains("verify-lanes 0"), "{refused}");
        }
        assert_eq!(served.seats().held(0), 2);
        let mut presence = [0_u8; 1];
        served
            .decode_batched(&[step(0, 3, 2)], &mut presence, row)
            .expect("the seat decodes");
    }

    /// The cards a served-model card test opens (`TENTA_NVIDIA_TP_CARDS`, else 2, 4, 5 and 6).
    /// The cards the served tests open by default (`TENTA_NVIDIA_TP_CARDS` lists others), or `None` with the test named as
    /// SKIPPED where fewer than `least` are this machine's ([`crate::plugin::test_cards_or_skip`]).
    fn served_cards_or_skip(least: usize) -> Option<Vec<u32>> {
        crate::plugin::test_cards_or_skip(&[2, 4, 5, 6], least)
    }

    /// The group sizes of `wanted` that `cards` hold; each one past them is named as SKIPPED.
    fn ranks_held(wanted: &[usize], cards: &[u32]) -> Vec<usize> {
        wanted
            .iter()
            .copied()
            .filter(|&ranks| {
                let held = ranks <= cards.len();
                if !held {
                    skipped!(
                        "ranks={ranks} needs {ranks} test cards, {} listed here",
                        cards.len()
                    );
                }
                held
            })
            .collect()
    }

    /// The first eight layers of the bench's 27B on `cards` (one card's pool under the one-budget maps, a group's fixed),
    /// sealed as the seal makes a served model ([`crate::plugin::span::served_for_seal`]) over `pool` card blocks, under
    /// `budget` where one card holds the pool, with the host KV store `store` grants; two seats' prompts of 1,100 tokens in
    /// chunks of 256 and decode steps of both together to 1,200 positions, through the serving words (`reserve_seat`,
    /// `prefill_rows`, `decode_batched`). Every answered row's bits, and the served model.
    fn served_rounds(
        cards: &[std::sync::Arc<crate::driver::Card>],
        (pool, window_blocks): (usize, usize),
        budget: Option<u64>,
        store: Option<u64>,
    ) -> (
        Vec<Vec<u32>>,
        ServedModel<crate::plugin::span::NvidiaResidentEngine>,
    ) {
        let mut served = served_model(cards, (pool, window_blocks), budget, store, 2);
        let answers = served_rounds_on(&mut served, None, 1_100);
        (answers, served)
    }

    /// The first eight layers of the 27B sealed as a served model of `seats` seat ids over `pool` blocks on `cards`, under one byte
    /// budget where `budget` names it, with a host KV store of `store` bytes where named.
    fn served_model(
        cards: &[std::sync::Arc<crate::driver::Card>],
        geometry: (usize, usize),
        budget: Option<u64>,
        store: Option<u64>,
        seats: usize,
    ) -> ServedModel<crate::plugin::span::NvidiaResidentEngine> {
        served_model_capped(cards, geometry, budget, store, seats, None, None)
    }

    /// [`served_model`] with its account of the card's one byte budget capped at `cap` (a model's `@budget`, ABI 52):
    /// several models on one card share one `P`, each under its own cap.
    fn served_model_capped(
        cards: &[std::sync::Arc<crate::driver::Card>],
        (pool, window_blocks): (usize, usize),
        budget: Option<u64>,
        store: Option<u64>,
        seats: usize,
        cap: Option<u64>,
        disk: Option<&tenta_pool_runtime::deep_queue::DiskStoreAsk>,
    ) -> ServedModel<crate::plugin::span::NvidiaResidentEngine> {
        use crate::plugin::span::{NvidiaResidentEngine, NvidiaTensorGroup, served_for_seal};
        let path = std::env::var_os("TENTA_NVIDIA_TP_MODEL").map_or_else(
            || tenta_test_models::path("bench/qwen38-27b-mxfp4-w4a4.gguf").into(),
            std::path::PathBuf::from,
        );
        let limits = EngineLimits {
            seats,
            pool_blocks: pool,
            max_blocks: window_blocks,
            max_rows: 256,
            verify_lanes: 0,
            state_pages: 0,
            attention_accumulate: None,
        };
        let shape = Engine::shape_of(&crate::loader::GgufFile::open(&path).expect("model"))
            .expect("a hybrid shape");
        let engine = if let [card] = cards {
            let mut file = crate::loader::GgufFile::open(&path).expect("model");
            NvidiaResidentEngine::Card(Box::new(
                Engine::from_source_in_kv_budget(
                    card,
                    &shape,
                    &mut crate::engine::GgufSource(&mut file),
                    limits,
                    Some(8),
                    crate::emitter::kernels::recurrence::StateFormat::F32,
                    false,
                    true,
                )
                .expect("engine"),
            ))
        } else {
            NvidiaResidentEngine::Group(Box::new(NvidiaTensorGroup::of_engine(
                crate::tp::TensorGroup::<Engine>::load(cards, &path, limits, Some(8))
                    .expect("group"),
                cards.to_vec(),
                limits,
            )))
        };
        let (served, taken) = served_for_seal(
            engine,
            &shape,
            (
                &limits,
                (crate::plugin::placement::NVIDIA_PROMPT_PASS, None),
            ),
            budget,
            store.map(|bytes| (bytes, false)),
            cap,
            disk,
        )
        .expect("a sealed model");
        assert_take_is_registered(&served, store, taken);
        served
    }

    /// **The take a seal answers is what its engine registered** (ADR-0069 amendment of 2026-11-25, decision 6): the store
    /// on every rank with its spare slot, and a disk tier's staging sets where one opened; nothing where the grant was
    /// left untaken; never past the grant `store`.
    fn assert_take_is_registered(
        served: &ServedModel<crate::plugin::span::NvidiaResidentEngine>,
        store: Option<u64>,
        taken: Option<u64>,
    ) {
        let Some(granted) = store else {
            return;
        };
        let registered = match &served.engine {
            crate::plugin::span::NvidiaResidentEngine::Card(engine) => {
                engine.streamed_host_capacity()
            }
            crate::plugin::span::NvidiaResidentEngine::Group(group) => {
                group.sharded().streamed_host_capacity()
            }
            crate::plugin::span::NvidiaResidentEngine::Dense(dense) => {
                dense.kv_stream().host_capacity()
            }
            _ => unreachable!("a sealed engine of the tests"),
        };
        assert_eq!(
            taken.unwrap_or(0),
            registered,
            "the take is the registered bytes"
        );
        assert!(registered <= granted, "the take is within the grant");
    }

    /// Two seats' prompts of 1,100 tokens through the batched prefill word and their decode to 1,200 positions on `served`
    /// (`seats` the seats run, both by default): seat 0 alone for 16 steps (a step that streams nothing, so a streamed
    /// engine replays its decode graph), then every seat; answering every deciding row and decode step's bits.
    fn served_rounds_on(
        served: &mut ServedModel<crate::plugin::span::NvidiaResidentEngine>,
        seats: Option<u32>,
        prompt: u64,
    ) -> Vec<Vec<u32>> {
        let seats = seats.unwrap_or(2);
        let row = served.row_bytes();
        let token = |seat: u32, position: u64| {
            1_000 + ((u64::from(seat) * 7_919 + position * 104_729) % 30_000) as u32
        };
        let bits = |rows: &[f32]| rows.iter().map(|v| v.to_bits()).collect::<Vec<u32>>();
        let mut answers = Vec::new();
        // each seat's prompt of `prompt` tokens through the batched prefill word (group 31) in chunks of 256, its last chunk
        // deciding, so the second seat's prompt crosses past the card into the store; then both seats decode together,
        // a hundred positions on
        let (prompt, end) = (prompt, prompt + 100);
        for seat in 0..seats {
            let reserved = served.reserve_seat(seat, end).expect("asked");
            assert_eq!(
                reserved.granted, 1,
                "seat {seat}: a promise of its whole run ({} blocks wanted, {} available)",
                reserved.blocks_wanted, reserved.blocks_available
            );
            let mut first = 0;
            while first < prompt {
                let len = 256.min(prompt - first);
                let decides = first + len == prompt;
                let chunk = crate::plugin::serving::PrefillChunkIn {
                    slot: seat,
                    decides,
                    decode_row: false,
                    first,
                    tokens: (first..first + len)
                        .map(|position| token(seat, position))
                        .collect(),
                    prompt_end: prompt,
                };
                let mut row = vec![0.0_f32; served.vocabulary];
                let mut views: Vec<&mut [f32]> = if decides {
                    vec![row.as_mut_slice()]
                } else {
                    Vec::new()
                };
                served
                    .prefill_rows(&[chunk], &mut views)
                    .expect("a prompt chunk");
                if decides {
                    answers.push(bits(&row));
                }
                first += len;
            }
        }
        // seat 0 decodes alone first (its blocks on the card: a step that streams nothing, the decode graph's road, its one
        // row padded to the recorded count), then every seat together, seat 0 `AHEAD` positions on (the second seat's rows
        // read the store: a streamed step)
        const AHEAD: u64 = 16;
        let mut presence = vec![0_u8; seats as usize];
        for position in prompt..prompt + AHEAD {
            answers.push(bits(
                &served
                    .decode_batched(
                        &[step(0, token(0, position), position)],
                        &mut presence[..1],
                        row,
                    )
                    .expect("a decode step"),
            ));
        }
        for position in prompt..end - AHEAD {
            let steps: Vec<BatchedStepRepr> = (0..seats)
                .map(|seat| {
                    let at = if seat == 0 {
                        position + AHEAD
                    } else {
                        position
                    };
                    step(seat, token(seat, at), at)
                })
                .collect();
            answers.push(bits(
                &served
                    .decode_batched(&steps, &mut presence, seats as usize * row)
                    .expect("a decode step"),
            ));
        }
        answers
    }

    /// The words the tiered run asked again, by the sentence that refused them.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    struct TierWaits {
        rises: usize,
        room: usize,
    }

    /// The table's figures for a failure's message: (card blocks, free, store slots, held, deep slots, free, promised
    /// unmapped) and each seat's (held, deep, promised).
    fn tier_figures(served: &ServedModel<crate::plugin::span::NvidiaResidentEngine>) -> String {
        let table = &served.seats().shared().table;
        format!(
            "the table's (card blocks, free, store slots, held, deep slots, free, promised unmapped): {:?}; seats' \
             (held, deep, promised): {:?}",
            (
                table.pool_blocks(),
                table.free_blocks(),
                table.store_slots(),
                table.store_held(),
                table.deep_slots(),
                table.deep_free(),
                table.promised_unmapped()
            ),
            (0..4)
                .map(|seat| {
                    (
                        served.seats().held(seat),
                        table.deep_held(seat).ok(),
                        served.seats().promised_blocks(seat),
                    )
                })
                .collect::<Vec<_>>()
        )
    }

    /// **`word` asked until it answers, as a server's round asks it**: each ask settles the model first (a word's start,
    /// `ServedCell::with`), and a refusal that is the ordinary wait (`a step is in flight: a-transfer-in-flight`, the rise
    /// before the step, or the room road's `pool_room_short` while a sink frees the slot a rise or a spill needs) is
    /// counted and asked again; anything else, or a wait past two minutes, fails the test by name.
    fn asked_until_answered<T>(
        served: &mut ServedModel<crate::plugin::span::NvidiaResidentEngine>,
        what: &str,
        waits: &mut TierWaits,
        mut word: impl FnMut(
            &mut ServedModel<crate::plugin::span::NvidiaResidentEngine>,
        ) -> NvidiaResult<T>,
    ) -> T {
        let started = std::time::Instant::now();
        loop {
            served.settle_flight();
            match word(served) {
                Ok(answer) => return answer,
                Err(refusal) => {
                    let text = refusal.to_string();
                    if text.contains("a-transfer-in-flight") {
                        waits.rises += 1;
                    } else if text.contains("pool_room_short") {
                        waits.room += 1;
                    } else {
                        panic!("{what} refused: {text}; {}", tier_figures(served));
                    }
                    assert!(
                        started.elapsed() < std::time::Duration::from_secs(120),
                        "{what} waited past two minutes: {text}"
                    );
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
            }
        }
    }

    /// **The disk tier's script** (four seats, as a server runs turns, the one of AMD's
    /// `seats_sunk_to_the_disk_tier_and_risen_step_with_the_resident_rows_alone_and_in_a_batch`): seat 3 writes a short
    /// prompt and stays live; seats 1, 2 and 0 in turn are promised, write a long prompt each, decode alone and beside
    /// seat 3, and end their turn (the promise released, the blocks kept); then each has a second turn. Every row read, and
    /// the served model. `tiered` cuts the card's pool to 128 blocks, a host grant of 64 slots' bytes (a store of 32 slots
    /// beside the stage window's staging sets, less than one long context of 71) and the disk tier below it, so the four contexts' 236 blocks pass the card and the store; else every block
    /// is on the card.
    fn disk_tier_script(
        cards: &[std::sync::Arc<crate::driver::Card>],
        tiered: bool,
    ) -> (
        Vec<Vec<u32>>,
        TierWaits,
        ServedModel<crate::plugin::span::NvidiaResidentEngine>,
    ) {
        const BLOCK: u64 = 2 * 2 * 4 * 16 * 256 * 2; // two attention layers of eight, keys and values of 4 heads of 256, f16
        const LONG: u64 = 1_100;
        const SHORT: u64 = 300;
        const TURN: u64 = 16;
        let disk = tenta_pool_runtime::deep_queue::DiskStoreAsk {
            bytes: 64 << 20,
            sealed: false,
            // the build directory: a real disk under the checkout, and the tier's file has no name
            directory: std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target"),
        };
        let mut served = if tiered {
            served_model_capped(
                cards,
                (128, 80),
                Some(4 << 30),
                Some(64 * BLOCK + 4_321),
                4,
                None,
                Some(&disk),
            )
        } else {
            served_model(cards, (320, 80), Some(4 << 30), None, 4)
        };
        let deep_slots = served.seats().shared().table.deep_slots();
        assert_eq!(
            deep_slots > 0,
            tiered,
            "the disk tier is cut exactly when asked: {deep_slots} slots"
        );
        let row = served.row_bytes();
        let token = |seat: u32, position: u64| {
            1_000 + ((u64::from(seat) * 7_919 + position * 104_729) % 30_000) as u32
        };
        let bits = |rows: &[f32]| rows.iter().map(|v| v.to_bits()).collect::<Vec<u32>>();
        let argmax = |rows: &[f32]| {
            rows.iter()
                .enumerate()
                .fold((0, f32::NEG_INFINITY), |best, (at, &v)| {
                    if v > best.1 { (at, v) } else { best }
                })
                .0 as u32
        };
        let deep = |served: &ServedModel<crate::plugin::span::NvidiaResidentEngine>,
                    seats: &[usize]|
         -> usize {
            seats
                .iter()
                .map(|&seat| {
                    served
                        .seats()
                        .shared()
                        .table
                        .deep_held(seat)
                        .expect("a seat")
                })
                .sum()
        };
        let mut waits = TierWaits::default();
        let mut answers = Vec::new();
        let mut next = [0_u32; 4];
        let mut at = [0_u64; 4];
        // a turn's promise, as a server asks it: the positions the seat will hold at the turn's end
        let promise =
            |served: &mut ServedModel<_>, waits: &mut TierWaits, slot: u32, positions: u64| {
                let answered = asked_until_answered(served, "a promise", waits, |served| {
                    served.reserve_seat(slot, positions)
                });
                assert_eq!(
                    answered.granted, 1,
                    "seat {slot} is promised {positions} positions: {} blocks wanted, {} available",
                    answered.blocks_wanted, answered.blocks_available
                );
            };
        // a prompt through the batched prefill word in chunks of 256, its last chunk deciding
        let prompt = |served: &mut ServedModel<crate::plugin::span::NvidiaResidentEngine>,
                      waits: &mut TierWaits,
                      slot: u32,
                      len: u64| {
            let mut first = 0;
            let mut decided = Vec::new();
            while first < len {
                let chunk_len = 256.min(len - first);
                let decides = first + chunk_len == len;
                let mut out = vec![0.0_f32; served.vocabulary];
                asked_until_answered(served, "a prompt chunk", waits, |served| {
                    let chunk = crate::plugin::serving::PrefillChunkIn {
                        slot,
                        decides,
                        decode_row: false,
                        first,
                        tokens: (first..first + chunk_len)
                            .map(|position| token(slot, position))
                            .collect(),
                        prompt_end: len,
                    };
                    let mut views: Vec<&mut [f32]> = if decides {
                        vec![out.as_mut_slice()]
                    } else {
                        Vec::new()
                    };
                    served.prefill_rows(&[chunk], &mut views)
                });
                if decides {
                    decided = out;
                }
                first += chunk_len;
            }
            decided
        };
        // seat 3 stays live through the script
        promise(&mut served, &mut waits, 3, SHORT + 4 * TURN);
        let row3 = prompt(&mut served, &mut waits, 3, SHORT);
        next[3] = argmax(&row3);
        at[3] = SHORT;
        answers.push(bits(&row3));
        let turns: [(u32, bool); 6] = [
            (1, true),
            (2, true),
            (0, true),
            (1, false),
            (2, false),
            (0, false),
        ];
        for (turn, (slot, opens)) in turns.into_iter().enumerate() {
            let seat = slot as usize;
            let idle: Vec<usize> = (0..3).filter(|other| *other != seat).collect();
            if opens {
                promise(&mut served, &mut waits, slot, LONG + 2 * TURN);
                let decided = prompt(&mut served, &mut waits, slot, LONG);
                next[seat] = argmax(&decided);
                at[seat] = LONG;
                answers.push(bits(&decided));
            } else {
                promise(&mut served, &mut waits, slot, at[seat] + TURN);
            }
            for seats in [&[slot][..], &[slot, 3][..]] {
                for _ in 0..TURN / 4 {
                    let steps: Vec<BatchedStepRepr> = seats
                        .iter()
                        .map(|&slot| step(slot, next[slot as usize], at[slot as usize]))
                        .collect();
                    let mut presence = vec![0_u8; seats.len()];
                    let rows =
                        asked_until_answered(&mut served, "a decode step", &mut waits, |served| {
                            served.decode_batched(&steps, &mut presence, seats.len() * row)
                        });
                    for (&slot, one) in seats.iter().zip(rows.chunks_exact(served.vocabulary)) {
                        next[slot as usize] = argmax(one);
                        at[slot as usize] += 1;
                        answers.push(bits(one));
                    }
                    if tiered {
                        let stepped: Vec<usize> = seats.iter().map(|&slot| slot as usize).collect();
                        assert_eq!(
                            deep(&served, &stepped),
                            0,
                            "turn {turn}: a seat that stepped holds no block in the tier: {seats:?}"
                        );
                    }
                }
            }
            if tiered && turn > 1 {
                // three long contexts pass the card and the store: from the third turn on the idle ones lie partly in
                // the tier while the live one holds its blocks
                assert!(
                    deep(&served, &idle) > 0,
                    "turn {turn}: while seat {slot} steps, the idle seats {idle:?} lie partly in the tier; {}",
                    tier_figures(&served)
                );
                eprintln!(
                    "disk tier: turn {turn}, seat {slot}: the idle seats {idle:?} hold {} blocks in the tier",
                    deep(&served, &idle)
                );
            }
            // the turn ends: the promise goes back, the blocks stay for the seat's next turn
            asked_until_answered(&mut served, "the promise released", &mut waits, |served| {
                served.reserve_seat(slot, 0)
            });
        }
        (answers, waits, served)
    }

    /// **Seats sunk to the disk tier and risen step with the resident rows, alone and in a batch** (the key/value disk
    /// tier below the host store on one card, ADR-0069 amendment of 2026-11-23, step 4, decisions 2 and 3): the script of
    /// [`disk_tier_script`] on a pool of 128 card blocks over a store of 32 slots, less than one long context, and a disk
    /// tier below it; the idle contexts sink while the live one prompts or steps, and each rises before its own next step,
    /// which waits with the ordinary `BUSY` (`a-transfer-in-flight`, no record) and is asked again. Every row is the one
    /// the run with every block on the card read, bit for bit, alone and beside another seat; a seat that stepped holds no
    /// deep block.
    ///
    /// **The drain covers the ring's write-backs before a slot sinks** (decision 2's quiesce): NVIDIA's
    /// `ComputeOrder::quiesce` is `Card::synchronize`, which waits for every blocking stream, and the streaming ring's
    /// copy stream, the one that writes a streamed row's keys and values back into their store slots, is one
    /// (`StreamKind::blocking()` in `engine::kv_stream`); so no sink reads a store slot a write-back still owes.
    ///
    /// **Mutation.** Leave the rise out of `ServedModel::card_room`: the engine refuses the step whose row names a deep
    /// slot (`refuse_deep_rows`) and the script fails by name; read a deep id as a store slot and the rows differ.
    #[test]
    #[ignore = "a GPU process: opens TENTA_NVIDIA_TP_CARDS (2, 4, 5, 6; CUDA_DEVICE_ORDER=PCI_BUS_ID) and reads the 27B"]
    fn seats_sunk_to_the_disk_tier_and_risen_step_with_the_resident_rows_alone_and_in_a_batch() {
        let Some(ordinals) = served_cards_or_skip(1) else {
            return;
        };
        let driver = crate::driver::Driver::load().expect("the driver");
        let cards = vec![driver.open(ordinals[0]).expect("a card")];
        let (resident, _, resident_model) = disk_tier_script(&cards, false);
        drop(resident_model);
        let (tiered, waits, served) = disk_tier_script(&cards, true);
        let shifted = served.seats().shared().spill_jobs.shifted;
        let (slots, free) = (
            served.seats().shared().table.deep_slots(),
            served.seats().shared().table.deep_free(),
        );
        eprintln!(
            "disk tier: {slots} slots, {free} free at the end, {shifted} blocks sunk and risen; words asked again: \
             {waits:?}"
        );
        assert!(
            shifted > 0 && waits.rises > 0,
            "the script sank blocks and a step waited for its rise: {shifted} shifted, {waits:?}"
        );
        assert_eq!(resident.len(), tiered.len(), "the same rows read");
        for (index, (a, b)) in resident.iter().zip(&tiered).enumerate() {
            assert_eq!(
                a, b,
                "row {index}: the tiered run's row is the resident run's"
            );
        }
    }

    /// One run of the staged script: every row read, the decode steps' time, the words asked again, and the served model.
    type StagedScriptRun = (
        Vec<Vec<u32>>,
        std::time::Duration,
        TierWaits,
        ServedModel<crate::plugin::span::NvidiaResidentEngine>,
    );

    /// **The staged script** (decision 8 of ADR-0069's amendment of 2026-11-23; AMD's `staged_script`): seat 1 writes a
    /// short prompt of 200 tokens and stays live; seat 0 is promised and writes one prompt of 2,600 tokens, then decodes alone, beside
    /// seat 1, and alone again. `staged` cuts the card's pool to 128 blocks and the host store to about 20 slots over the
    /// disk tier, so the long context alone passes the card and the store: its promise is granted over the tier, its
    /// oldest blocks sink while it prompts and stay on the tier while it steps, read through the staging sets a ring load
    /// at a time. The other run holds every block on the card.
    fn staged_script(
        cards: &[std::sync::Arc<crate::driver::Card>],
        staged: bool,
    ) -> StagedScriptRun {
        const BLOCK: u64 = 2 * 2 * 4 * 16 * 256 * 2; // two attention layers of eight, keys and values of 4 heads of 256, f16
        const LONG: u64 = 2_600;
        // 23 blocks with its promise's margin: past the store's slots, within the card and the store, so never staged
        const SHORT: u64 = 304;
        let disk = tenta_pool_runtime::deep_queue::DiskStoreAsk {
            bytes: 64 << 20,
            sealed: false,
            directory: std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target"),
        };
        let mut served = if staged {
            served_model_capped(
                cards,
                (128, 256),
                Some(4 << 30),
                Some(40 * BLOCK + 4_321),
                2,
                None,
                Some(&disk),
            )
        } else {
            served_model(cards, (512, 256), Some(4 << 30), None, 2)
        };
        assert_eq!(
            served.seats().stage_window() > 0,
            staged,
            "a stage window is set exactly over a disk tier"
        );
        let row = served.row_bytes();
        let token = |seat: u32, position: u64| {
            1_000 + ((u64::from(seat) * 7_919 + position * 104_729) % 30_000) as u32
        };
        let bits = |rows: &[f32]| rows.iter().map(|v| v.to_bits()).collect::<Vec<u32>>();
        let argmax = |rows: &[f32]| {
            rows.iter()
                .enumerate()
                .fold((0, f32::NEG_INFINITY), |best, (at, &v)| {
                    if v > best.1 { (at, v) } else { best }
                })
                .0 as u32
        };
        let mut waits = TierWaits::default();
        let mut answers = Vec::new();
        let mut next = [0_u32; 2];
        let mut at = [0_u64; 2];
        for (slot, len) in [(1_u32, SHORT), (0, LONG)] {
            let answered = asked_until_answered(&mut served, "a promise", &mut waits, |served| {
                served.reserve_seat(slot, len + 64)
            });
            assert_eq!(
                answered.granted,
                1,
                "seat {slot} is promised {} positions: {} blocks wanted, {} available; {}",
                len + 64,
                answered.blocks_wanted,
                answered.blocks_available,
                tier_figures(&served)
            );
            if slot == 1 {
                assert_ne!(
                    served.seats().staged_seat(),
                    Some(1),
                    "a request the card and the store hold is not staged, however few extents the pool backed yet"
                );
            }
            let mut first = 0;
            while first < len {
                let chunk_len = 256.min(len - first);
                let decides = first + chunk_len == len;
                let mut out = vec![0.0_f32; served.vocabulary];
                asked_until_answered(&mut served, "a prompt chunk", &mut waits, |served| {
                    let chunk = crate::plugin::serving::PrefillChunkIn {
                        slot,
                        decides,
                        decode_row: false,
                        first,
                        tokens: (first..first + chunk_len)
                            .map(|position| token(slot, position))
                            .collect(),
                        prompt_end: len,
                    };
                    let mut views: Vec<&mut [f32]> = if decides {
                        vec![out.as_mut_slice()]
                    } else {
                        Vec::new()
                    };
                    served.prefill_rows(&[chunk], &mut views)
                });
                if decides {
                    next[slot as usize] = argmax(&out);
                    answers.push(bits(&out));
                }
                first += chunk_len;
            }
            at[slot as usize] = len;
        }
        let below = |served: &ServedModel<crate::plugin::span::NvidiaResidentEngine>,
                     seat: usize| {
            served
                .seats()
                .shared()
                .table
                .deep_held(seat)
                .expect("a seat")
        };
        if staged {
            assert!(
                served.seats().staged_seat() == Some(0)
                    && below(&served, 0) > 0
                    && below(&served, 1) == 0,
                "the long context is staged and lies partly on the tier after its prompt, the short one does not; {}",
                tier_figures(&served)
            );
            eprintln!(
                "staged seat: {} of its blocks on the tier after a prompt of {LONG} tokens",
                below(&served, 0)
            );
        }
        let started = std::time::Instant::now();
        for seats in [&[0_u32][..], &[0, 1][..], &[0][..]] {
            for _ in 0..8 {
                let steps: Vec<BatchedStepRepr> = seats
                    .iter()
                    .map(|&slot| step(slot, next[slot as usize], at[slot as usize]))
                    .collect();
                let mut presence = vec![0_u8; seats.len()];
                let rows =
                    asked_until_answered(&mut served, "a decode step", &mut waits, |served| {
                        served.decode_batched(&steps, &mut presence, seats.len() * row)
                    });
                for (&slot, one) in seats.iter().zip(rows.chunks_exact(served.vocabulary)) {
                    next[slot as usize] = argmax(one);
                    at[slot as usize] += 1;
                    answers.push(bits(one));
                }
                if staged {
                    assert!(
                        below(&served, 0) > 0,
                        "the staged seat stepped with blocks on the tier"
                    );
                }
            }
        }
        (answers, started.elapsed(), waits, served)
    }

    /// **A staged pass whose tier read fails ends the step as a lost device, and nothing waits forever**: the staged
    /// script's long seat steps once with its third load's read failing (an injected failure on the encoding thread,
    /// after loads were queued): the step answers the driver's refusal (the class the host fences on) and a word after
    /// it is answered too, so nothing was left waiting.
    ///
    /// **Mutation.** Answer the failed read without its error (skip the read and go on): the step answers rows and this
    /// fails.
    #[test]
    #[ignore = "opens a GPU and writes a disk tier in target/"]
    fn a_staged_pass_whose_tier_read_fails_is_a_lost_device_and_nothing_hangs() {
        use tenta_device::plugin::refusal::{BackendRefusal, RefusalClass};
        let Some(ordinals) = served_cards_or_skip(1) else {
            return;
        };
        let driver = crate::driver::Driver::load().expect("the driver");
        let cards = vec![driver.open(ordinals[0]).expect("a card")];
        let (_, _, _, mut served) = staged_script(&cards, true);
        let set_fault = |served: &ServedModel<crate::plugin::span::NvidiaResidentEngine>, load| {
            if let crate::plugin::span::NvidiaResidentEngine::Card(engine) = &served.engine {
                engine.fail_tier_read_at(load);
            }
        };
        let row = served.row_bytes();
        let steps = [step(0, 1_001, 2_600 + 24)];
        let mut presence = [0_u8; 1];
        set_fault(&served, Some(2));
        let started = std::time::Instant::now();
        let failed = served.decode_batched(&steps, &mut presence, row);
        let read_failed_in = started.elapsed();
        set_fault(&served, None);
        let refusal = failed.expect_err("a pass whose tier read failed answers no row");
        assert_eq!(
            refusal.class(),
            RefusalClass::DeviceLost,
            "the failed read ends the step as the host's fence: {refusal:?}"
        );
        let after = served.decode_batched(&steps, &mut presence, row);
        eprintln!(
            "failed staged pass: the read {refusal:?} after {read_failed_in:?}; the word after it answered {}",
            if after.is_ok() { "rows" } else { "a refusal" }
        );
    }

    /// **One request whose own window passes the card and the host store is staged from the disk tier, every row the
    /// resident run's** (decision 8 of ADR-0069's amendment of 2026-11-23; AMD's test of the same name): the
    /// half-precision cache, a context of 2,600 positions over 128 card blocks and a store of about 20 slots. Each
    /// prompt's deciding row, the steps alone and the steps in a batch with a resident seat, bit for bit; the staged seat
    /// never rises, its tier blocks reach the ring through the staging sets, the seat's capacity counts the stage window
    /// past the card and the store (what the host reads as staging), and the `kv_stage` line is written.
    ///
    /// **Mutation.** Read a tier block as a store slot (`Home::Host`), or copy it from the staging set's slot of the ring
    /// rather than the load's own: the rows differ. Leave `rise_for_pass`'s staged arm refused: the prompt fails by name.
    #[test]
    #[ignore = "a GPU process: opens TENTA_NVIDIA_TP_CARDS (2, 4, 5, 6; CUDA_DEVICE_ORDER=PCI_BUS_ID) and reads the 27B"]
    fn a_seat_past_the_card_and_the_store_steps_staged_with_the_resident_rows() {
        let Some(ordinals) = served_cards_or_skip(1) else {
            return;
        };
        let driver = crate::driver::Driver::load().expect("the driver");
        let cards = vec![driver.open(ordinals[0]).expect("a card")];
        let (resident, resident_took, _, resident_model) = staged_script(&cards, false);
        drop(resident_model);
        let (staged, staged_took, waits, served) = staged_script(&cards, true);
        let policy = WorkspacePolicyRepr {
            struct_size: std::mem::size_of::<WorkspacePolicyRepr>(),
            pool_kind: WorkspacePolicyRepr::POOL_ONE_BUDGET,
            pool_reserved: 0,
            pool_value: 4 << 30,
            weights_on_card_kind: 0,
            weights_on_card_value: 0,
            kv_in_host: 0,
            seats: 2,
            seats_reserved: 0,
            selected_context: 256 * 16,
            prefill_chunk_tokens: 256,
        };
        let (capacity, report) = served.seat_capacity(0, &policy).expect("figures");
        let window = served.seats().stage_window() as u64;
        eprintln!(
            "staged seat: capacity {} blocks; the report's card blocks {}, store slots {}; the stage window {window}",
            capacity.pool_blocks, report.blocks, report.store_blocks
        );
        assert_eq!(
            report.store_blocks,
            served.seats().store_slots() as u64,
            "the report's store slots are the store's alone"
        );
        assert!(
            capacity.pool_blocks > report.blocks + report.store_blocks,
            "the capacity reaches past the card and the store by the stage window"
        );
        let took = match &served.engine {
            crate::plugin::span::NvidiaResidentEngine::Card(engine) => {
                engine.staged_took().expect("a stage window")
            }
            _ => unreachable!("one card's engine"),
        };
        eprintln!(
            "staged seat: {} staged passes read {} tier blocks (read {:?}, set waits {:?}, passes {:?}); decode steps \
             [diagnostic]: resident {resident_took:?}, staged {staged_took:?} for 24 steps; words asked again: {waits:?}",
            took.passes, took.blocks, took.read, took.gate, took.wall
        );
        assert!(
            took.passes >= tenta_pool_runtime::stage_reads::STAGE_LINE_EVERY && took.blocks > 0,
            "the staged seat's passes read the tier, and the kv_stage line was written: {took:?}"
        );
        // the working-set word's host bytes under the same plan are the store and the staging sets the engine registered,
        // beside the ids' tables and page-locked buffers (the word with no store)
        let registered = match &served.engine {
            crate::plugin::span::NvidiaResidentEngine::Card(engine) => {
                engine.streamed_host_capacity()
            }
            _ => unreachable!("one card's engine"),
        };
        let info = cards[0].info();
        let shape = Engine::shape_of(
            &crate::loader::GgufFile::open(std::env::var_os("TENTA_NVIDIA_TP_MODEL").map_or_else(
                || tenta_test_models::path("bench/qwen38-27b-mxfp4-w4a4.gguf").into(),
                std::path::PathBuf::from,
            ))
            .expect("model"),
        )
        .expect("shape");
        let cut_shape =
            crate::plugin::shape_repr_of(&crate::engine::EngineShape { layers: 8, ..shape });
        let asked = (2, 256 * 16, 256);
        let granted = 40 * (2 * 2 * 4 * 16 * 256 * 2) + 4_321;
        let word = |cut| {
            crate::plugin::working_set_in_mode(
                tenta_cache::one_budget::PoolMode::OneBudget,
                &cut_shape,
                asked,
                4,
                None,
                Some(info.total_memory),
                Some(info.compute_capability),
                cut,
                info.integrated,
            )
            .expect("a working set")
            .host_held_bytes
        };
        let cut = crate::plugin::planned_streamed_cut(
            &cut_shape,
            granted,
            asked,
            None,
            (info.total_memory, info.compute_capability),
            false,
            Some(64 << 20),
        )
        .expect("a cut");
        eprintln!(
            "staged seat: host bytes registered {registered} (staging sets of {} slots), the word's {} beside {}",
            cut.stage_slots,
            word(Some(cut)),
            word(None)
        );
        assert!(cut.stage_slots > 0, "the word cuts staging sets");
        assert_eq!(
            registered + word(None),
            word(Some(cut)),
            "host_held_bytes is the store and the staging sets the engine registers and the host part beside them"
        );
        assert!(
            registered <= granted,
            "the store and the sets within the grant"
        );
        assert_eq!(resident.len(), staged.len(), "the same rows read");
        for (index, (a, b)) in resident.iter().zip(&staged).enumerate() {
            assert!(
                a.iter().all(|bits| f32::from_bits(*bits).is_finite()),
                "row {index} is finite"
            );
            assert_eq!(
                a, b,
                "row {index}: the staged run's row is the resident run's"
            );
        }
    }

    /// **The card a one-depth test runs on**: the first served test card, `None`, named SKIPPED, where it does not share
    /// the host's memory (the driver's `CU_DEVICE_ATTRIBUTE_INTEGRATED`, `CardInfo::integrated`): only on one memory is
    /// the store the tier.
    fn one_memory_card_or_skip() -> Option<Vec<std::sync::Arc<crate::driver::Card>>> {
        let ordinals = served_cards_or_skip(1)?;
        let card = crate::driver::Driver::load()
            .expect("the driver")
            .open(ordinals[0])
            .expect("a card");
        if !card.info().integrated {
            skipped!(
                "the store is the tier only on a one-memory card; card {} ({}) has its own memory",
                ordinals[0],
                card.info().name
            );
            return None;
        }
        Some(vec![card])
    }

    /// **The one-depth tier's card-test model** (the GB10, ADR-0069's amendment of 2026-11-23, decision 9): the 27B's first
    /// eight layers sealed with no host store over a disk tier of 64 MiB (512 slots of two attention layers' keys and
    /// values, 128 KiB), so the store is the tier itself, its card pool cut to 128 blocks under the one byte budget; or,
    /// for the reference, every block on a card pool of 512. The tier's file lies under the run's raw evidence directory.
    fn one_depth_model(
        cards: &[std::sync::Arc<crate::driver::Card>],
        tiered: bool,
        seats: usize,
    ) -> ServedModel<crate::plugin::span::NvidiaResidentEngine> {
        if !tiered {
            return served_model(cards, (512, 256), Some(4 << 30), None, seats);
        }
        let directory = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../evidence/TF-P02-104/raw/gb10-one-depth-tier-20261124/tier");
        std::fs::create_dir_all(&directory).expect("the tier's directory");
        let disk = tenta_pool_runtime::deep_queue::DiskStoreAsk {
            bytes: 64 << 20,
            sealed: false,
            directory,
        };
        let served = served_model_capped(
            cards,
            (128, 256),
            Some(4 << 30),
            None,
            seats,
            None,
            Some(&disk),
        );
        assert!(
            one_depth_table(&served).store_is_the_tier(),
            "the store is the tier on a one-memory card with no host store"
        );
        served
    }

    /// **One run of a one-depth script**: its served model, the words it asked again, every row read (bits) and each
    /// seat's next token and position.
    struct OneDepthRun {
        served: ServedModel<crate::plugin::span::NvidiaResidentEngine>,
        waits: TierWaits,
        answers: Vec<Vec<u32>>,
        next: [u32; 4],
        at: [u64; 4],
        /// The steps taken, and each step's tiered seat whose card blocks fell below the tier's floor: (step, seat, held,
        /// card blocks, floor).
        stepped: usize,
        below_the_floor: Vec<(usize, u32, usize, usize, usize)>,
        /// The fewest card blocks a seat holding tier blocks stepped with.
        least_card: Option<usize>,
        /// Whether a decode step goes over the async words (`enqueue_rows`, then `collect_flight`) in place of
        /// `decode_batched`, and the decode steps whose own word started a spill ahead of need (`cause=ahead`): on the
        /// async road, where the harness settles nothing before the word, only the enqueue's settle can start one.
        async_words: bool,
        ahead_seen: usize,
    }

    impl OneDepthRun {
        fn new(served: ServedModel<crate::plugin::span::NvidiaResidentEngine>) -> Self {
            Self {
                served,
                waits: TierWaits::default(),
                answers: Vec::new(),
                next: [0; 4],
                at: [0; 4],
                stepped: 0,
                below_the_floor: Vec::new(),
                least_card: None,
                async_words: false,
                ahead_seen: 0,
            }
        }

        /// After a step of `seats`: each seat that holds tier blocks and its card blocks against the tier's floor.
        fn read_the_floor(&mut self, seats: &[u32]) {
            let Some(rule) = self.served.seats().spill_rule() else {
                return;
            };
            if !one_depth_table(&self.served).store_is_the_tier() {
                return;
            }
            let floor = crate::engine::tier_store::tier_floor_blocks(rule.keep);
            for &slot in seats {
                let tier = self.on_the_tier(slot as usize);
                if tier == 0 {
                    continue;
                }
                let held = one_depth_table(&self.served)
                    .held(slot as usize)
                    .expect("a seat");
                let card = held - tier;
                self.least_card = Some(self.least_card.map_or(card, |least| least.min(card)));
                if card < floor {
                    eprintln!(
                        "one depth floor: step {} seat {slot} holds {held} blocks, {card} on the card, below the \
                         floor of {floor}",
                        self.stepped
                    );
                    self.below_the_floor
                        .push((self.stepped, slot, held, card, floor));
                }
            }
        }

        fn token(seat: u32, position: u64) -> u32 {
            1_000 + ((u64::from(seat) * 7_919 + position * 104_729) % 30_000) as u32
        }

        fn argmax(rows: &[f32]) -> u32 {
            rows.iter()
                .enumerate()
                .fold((0, f32::NEG_INFINITY), |best, (at, &v)| {
                    if v > best.1 { (at, v) } else { best }
                })
                .0 as u32
        }

        /// The tier blocks `seat` holds (store slots, the store being the tier).
        fn on_the_tier(&self, seat: usize) -> usize {
            one_depth_tier_blocks(&self.served, seat)
        }

        /// Seat `slot` promised `positions`, asked until answered.
        fn promise(&mut self, slot: u32, positions: u64) {
            let answered = one_depth_asked(
                &mut self.served,
                ("a promise", HarnessSettle::Ahead),
                &mut self.waits,
                |served| served.reserve_seat(slot, positions),
            );
            assert_eq!(
                answered.granted,
                1,
                "seat {slot} is promised {positions} positions: {} blocks wanted, {} available; {}",
                answered.blocks_wanted,
                answered.blocks_available,
                tier_figures(&self.served)
            );
        }

        /// Seat `slot`'s prompt of `len` tokens in chunks of 256, its deciding row read.
        fn prompt(&mut self, slot: u32, len: u64) {
            let mut first = 0;
            while first < len {
                let chunk_len = 256.min(len - first);
                let decides = first + chunk_len == len;
                let mut out = vec![0.0_f32; self.served.vocabulary];
                one_depth_asked(
                    &mut self.served,
                    ("a prompt chunk", HarnessSettle::Ahead),
                    &mut self.waits,
                    |served| {
                        let chunk = crate::plugin::serving::PrefillChunkIn {
                            slot,
                            decides,
                            decode_row: false,
                            first,
                            tokens: (first..first + chunk_len)
                                .map(|position| Self::token(slot, position))
                                .collect(),
                            prompt_end: len,
                        };
                        let mut views: Vec<&mut [f32]> = if decides {
                            vec![out.as_mut_slice()]
                        } else {
                            Vec::new()
                        };
                        served.prefill_rows(&[chunk], &mut views)
                    },
                );
                if decides {
                    self.next[slot as usize] = Self::argmax(&out);
                    self.answers.push(out.iter().map(|v| v.to_bits()).collect());
                }
                first += chunk_len;
            }
            self.at[slot as usize] = len;
        }

        /// `count` decode steps of `seats` together; `each` runs after every step.
        fn steps(&mut self, seats: &[u32], count: usize, mut each: impl FnMut(&Self)) {
            let row = self.served.row_bytes();
            for _ in 0..count {
                let steps: Vec<BatchedStepRepr> = seats
                    .iter()
                    .map(|&slot| step(slot, self.next[slot as usize], self.at[slot as usize]))
                    .collect();
                let mut presence = vec![0_u8; seats.len()];
                let vocabulary = self.served.vocabulary;
                let (async_words, ticket) = (self.async_words, self.stepped as u64);
                // the async road settles only in its own enqueue (`settle_before_enqueue`)
                let settle = if async_words {
                    HarnessSettle::None
                } else {
                    HarnessSettle::Ahead
                };
                let ahead_ids =
                    |served: &ServedModel<crate::plugin::span::NvidiaResidentEngine>| {
                        served
                            .seats()
                            .shared()
                            .spill_jobs
                            .iter()
                            .filter(|job| job.cause() == tenta_pool_runtime::SpillCause::Ahead)
                            .map(tenta_pool_runtime::SpillJob::id)
                            .collect::<std::collections::BTreeSet<u64>>()
                    };
                let before = ahead_ids(&self.served);
                let rows = one_depth_asked(
                    &mut self.served,
                    ("a decode step", settle),
                    &mut self.waits,
                    |served| {
                        if !async_words {
                            return served.decode_batched(&steps, &mut presence, seats.len() * row);
                        }
                        // the async road: the enqueue settles ahead where nothing is live, the collect answers
                        served.enqueue_rows((9, ticket), &steps)?;
                        let mut flat = vec![0.0_f32; seats.len() * vocabulary];
                        {
                            let mut views: Vec<&mut [f32]> =
                                flat.chunks_exact_mut(vocabulary).collect();
                            served.collect_flight((9, ticket), &mut views, &mut presence)?;
                        }
                        Ok(flat)
                    },
                );
                // a job a step's word started is still listed: it commits only at a later word's settle
                if !ahead_ids(&self.served).is_subset(&before) {
                    self.ahead_seen += 1;
                }
                assert!(
                    presence.iter().all(|present| *present == 1),
                    "every seat's row of the step {seats:?} is present: {presence:?}"
                );
                self.stepped += 1;
                self.read_the_floor(seats);
                for (&slot, one) in seats.iter().zip(rows.chunks_exact(self.served.vocabulary)) {
                    self.next[slot as usize] = Self::argmax(one);
                    self.at[slot as usize] += 1;
                    self.answers.push(one.iter().map(|v| v.to_bits()).collect());
                }
                each(self);
            }
        }
    }

    /// The served model's one card's whole block table.
    fn one_depth_table(
        served: &ServedModel<crate::plugin::span::NvidiaResidentEngine>,
    ) -> &tenta_cache::BlockTable {
        match &served.seats().shared().table {
            tenta_cache::kv_table::KvTable::Whole(table) => table,
            tenta_cache::kv_table::KvTable::Sliced { .. } => unreachable!("one card's whole table"),
        }
    }

    /// The blocks `seat` holds past the card (store ids, the store being the tier): its row's held entries at or past
    /// the store's base.
    fn one_depth_tier_blocks(
        served: &ServedModel<crate::plugin::span::NvidiaResidentEngine>,
        seat: usize,
    ) -> usize {
        let table = one_depth_table(served);
        let held = table.held(seat).expect("a seat");
        let base = table.store_base();
        table
            .row_le_bytes(seat)
            .expect("a seat's row")
            .as_chunks::<4>()
            .0
            .iter()
            .take(held)
            .filter(|entry| u32::from_le_bytes(**entry) >= base)
            .count()
    }

    /// How [`one_depth_asked`] settles the model before each ask.
    #[derive(Clone, Copy)]
    enum HarnessSettle {
        /// As a word that reaches the engine (`settle_flight`).
        Ahead,
        /// As a pure read (`settle_flight_for_a_read`).
        Read,
        /// Not at all: the word settles itself (the async road's `enqueue_rows`).
        None,
    }

    /// [`asked_until_answered`] for the one-depth scripts: a pool that cannot map a growing row's block while a spill
    /// for its room is in flight answers `PoolExhausted` (`free: 0`), the ordinary wait for the row's new turn, counted
    /// with the room road's. Each ask settles first as `settle` names (the plugin's words, a pure read, or nothing: the
    /// async road's enqueue settles itself).
    fn one_depth_asked<T>(
        served: &mut ServedModel<crate::plugin::span::NvidiaResidentEngine>,
        (what, settle): (&str, HarnessSettle),
        waits: &mut TierWaits,
        mut word: impl FnMut(
            &mut ServedModel<crate::plugin::span::NvidiaResidentEngine>,
        ) -> NvidiaResult<T>,
    ) -> T {
        let started = std::time::Instant::now();
        loop {
            match settle {
                HarnessSettle::Ahead => served.settle_flight(),
                HarnessSettle::Read => served.settle_flight_for_a_read(),
                HarnessSettle::None => {}
            }
            match word(served) {
                Ok(answer) => return answer,
                Err(refusal) => {
                    let text = format!("{refusal} {refusal:?}");
                    if text.contains("a-transfer-in-flight") {
                        waits.rises += 1;
                    } else if text.contains("pool_room_short") || text.contains("PoolExhausted") {
                        waits.room += 1;
                    } else {
                        panic!("{what} refused: {text}; {}", tier_figures(served));
                    }
                    assert!(
                        started.elapsed() < std::time::Duration::from_secs(120),
                        "{what} waited past two minutes: {text}"
                    );
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
            }
        }
    }

    /// **The one-depth script, alone then batched** (cases 1 and 2): seat 0 is promised and writes a prompt of 2,600
    /// tokens (163 blocks, past the 128 card blocks: its oldest blocks above the floor spill to the tier through the
    /// spill sets) and decodes 8 steps alone (its tier blocks read back through the bounce sets); seat 1 writes a short
    /// prompt of 304 tokens; then steps of both together and of seat 0 alone again.
    fn one_depth_alone_then_batched(
        cards: &[std::sync::Arc<crate::driver::Card>],
        tiered: bool,
    ) -> OneDepthRun {
        const LONG: u64 = 2_600;
        const SHORT: u64 = 304;
        let mut run = OneDepthRun::new(one_depth_model(cards, tiered, 2));
        run.promise(0, LONG + 64);
        run.prompt(0, LONG);
        if tiered {
            assert!(
                run.on_the_tier(0) > 0,
                "the long prompt's oldest blocks lie on the tier; {}",
                tier_figures(&run.served)
            );
            eprintln!(
                "one depth: seat 0 holds {} tier blocks after its prompt",
                run.on_the_tier(0)
            );
        }
        run.steps(&[0], 8, |run| {
            if tiered {
                assert!(
                    run.on_the_tier(0) > 0,
                    "seat 0 steps with blocks on the tier"
                );
            }
        });
        run.promise(1, SHORT + 64);
        run.prompt(1, SHORT);
        run.steps(&[0, 1], 8, |_| {});
        run.steps(&[0], 8, |_| {});
        run
    }

    /// The rows of `tiered` are `resident`'s, bit for bit as f32, each reference row finite.
    fn rows_are_the_resident_rows(resident: &[Vec<u32>], tiered: &[Vec<u32>], what: &str) {
        assert_eq!(resident.len(), tiered.len(), "{what}: the same rows read");
        for (index, (a, b)) in resident.iter().zip(tiered).enumerate() {
            assert!(
                a.iter().all(|bits| f32::from_bits(*bits).is_finite()),
                "{what}: reference row {index} is finite"
            );
            assert_eq!(a, b, "{what}: row {index} is the resident run's");
        }
    }

    /// **A one-depth tier's rows are the resident rows, alone and batched** (the GB10's store is the disk tier, ADR-0069
    /// amendment of 2026-11-23, decision 9; cases 1 and 2 of the card plan): [`one_depth_alone_then_batched`] over 128
    /// card blocks against the same script with every block on the card. The long prompt spills its oldest blocks to the
    /// tier in two legs through the spill sets (spill jobs committed, blocks on the tier), its steps read them through
    /// the bounce sets, and every row (each prompt's deciding row, the steps alone and beside the short seat) is the
    /// resident run's bit for bit as f32. The card lender answers the staging (`SpillQueue::tier_staging`), the tier
    /// queue is not lost, and the host bytes registered are the working-set word's host delta. The decode rows read their
    /// whole tier splits in place (the unsealed tier's file mapped), alone and batched, with the same bits.
    ///
    /// **Mutation.** Read a tier block from the wrong bounce set or side, or cut a leg at the wrong offset: the rows
    /// differ.
    #[test]
    #[ignore = "a GPU process: opens the GB10 and reads the 27B; writes a disk tier under evidence/TF-P02-104/raw/"]
    fn a_one_depth_tiers_rows_alone_and_batched_are_the_resident_rows() {
        use tenta_pool_runtime::{SpillDevice, SpillHost, SpillQueue};
        let Some(cards) = one_memory_card_or_skip() else {
            return;
        };
        let resident = one_depth_alone_then_batched(&cards, false);
        let resident_rows = resident.answers;
        drop(resident.served);
        let before = crate::engine::kv_stream::READ_IN_PLACE_BLOCKS
            .load(std::sync::atomic::Ordering::Relaxed);
        let mut tiered = one_depth_alone_then_batched(&cards, true);
        let read = crate::engine::kv_stream::READ_IN_PLACE_BLOCKS
            .load(std::sync::atomic::Ordering::Relaxed)
            - before;
        let jobs = &tiered.served.seats().shared().spill_jobs;
        eprintln!(
            "one depth: spill jobs started {}, committed {}, cancelled {}, filled {}; words asked again {:?}; \
             layer-blocks read in place {read}",
            jobs.started, jobs.committed, jobs.cancelled, jobs.filled, tiered.waits
        );
        // the unsealed tier's decode rows, alone and beside the short seat, read their whole tier splits in place
        assert!(read > 0, "no tier block was read in place");
        eprintln!(
            "one depth floor: {} steps; the fewest card blocks a tiered seat stepped with {:?}; {} steps below the floor: \
             {:?}",
            tiered.stepped,
            tiered.least_card,
            tiered.below_the_floor.len(),
            tiered.below_the_floor.iter().take(8).collect::<Vec<_>>()
        );
        assert!(jobs.committed > 0, "the prompt's spills committed");
        rows_are_the_resident_rows(&resident_rows, &tiered.answers, "alone and batched");
        // the card lender answers the staging; the tier's queue was not given up
        let (staging, lost) = {
            let (_, device) = tiered.served.spill_parts();
            (device.queue().tier_staging(), device.queue().deep_lost())
        };
        let staging = staging.expect("the card lender answers the one-depth staging");
        eprintln!(
            "one depth: staging side_bytes {}, {} loads, sets {:?}",
            staging.side_bytes,
            staging.loads.len(),
            staging.sets
        );
        assert_eq!(staging.loads.len(), 2, "two attention layers of eight");
        assert!(!lost, "the tier's queue is not lost");
        one_depth_accounting(&cards, &tiered.served);
        one_depth_leg_latency(&mut tiered.served, staging.side_bytes);
    }

    /// **Case 7 at a served window's set side** (diagnostic): the legs of a one-depth pool whose window is the served
    /// cell's (16,384 blocks, 262,144 positions), a load's side the split the card rule answers for this pool's card
    /// blocks times a pool side's block (67,108,864 B a side here, split 2,048), timed as case 7 times them; the card legs'
    /// blocks are mapped first by a promise of their positions. The served start's staging answered twice that side
    /// (134,217,728 B, split 4,096, over its 1,839 card blocks), which this test does not time.
    #[test]
    #[ignore = "a GPU process: opens the GB10 and reads the 27B; writes a disk tier under evidence/TF-P02-104/raw/"]
    fn the_one_depth_legs_at_a_served_windows_set_side() {
        use tenta_pool_runtime::{SpillDevice, SpillHost, SpillQueue};
        let Some(cards) = one_memory_card_or_skip() else {
            return;
        };
        let directory = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../evidence/TF-P02-104/raw/gb10-one-depth-tier-served-20261124/tier");
        std::fs::create_dir_all(&directory).expect("the tier's directory");
        let disk = tenta_pool_runtime::deep_queue::DiskStoreAsk {
            bytes: 2 << 30,
            sealed: false,
            directory,
        };
        let mut served = served_model_capped(
            &cards,
            (2048, 16_384),
            Some(8 << 30),
            None,
            1,
            None,
            Some(&disk),
        );
        assert!(one_depth_table(&served).store_is_the_tier());
        let staging = {
            let (_, device) = served.spill_parts();
            device.queue().tier_staging()
        }
        .expect("the card lender answers the one-depth staging");
        eprintln!(
            "one depth served window: staging side_bytes {}, {} loads",
            staging.side_bytes,
            staging.loads.len()
        );
        one_depth_leg_latency(&mut served, staging.side_bytes);
    }

    /// **Case 7, each leg's latency** (diagnostic, after the script and once every spill job landed: it overwrites a card
    /// run and the tier's last slots):
    /// one load's side (`side_bytes`, what a pair of legs moves a side) copied 20 times each way on each queue, through
    /// the card's own copy queue as the pool's legs submit: a card leg card -> spill set (out) and spill set -> card (in),
    /// a disk leg spill set -> tier (out) and tier -> spill set (in); each the median wall time from submission to its
    /// fence's landing.
    fn one_depth_leg_latency(
        served: &mut ServedModel<crate::plugin::span::NvidiaResidentEngine>,
        side_bytes: u64,
    ) {
        use crate::engine::pool_device::PoolEngine;
        use tenta_pool_runtime::{ArenaId, CopyOp, CopyQueue, Loc, Submitted};
        // nothing of the pool's moves runs beside the diagnostic: every spill job landed and committed first
        let started = std::time::Instant::now();
        loop {
            served.settle_flight_for_a_read();
            if served.seats().shared().spill_jobs.is_empty() {
                break;
            }
            assert!(
                started.elapsed() < std::time::Duration::from_secs(60),
                "the pool's spill jobs landed"
            );
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        // one block of one arena (a pool side's), as the pool's resolve reads it
        let block_bytes = match &served.engine {
            crate::plugin::span::NvidiaResidentEngine::Card(engine) => {
                engine.pool_block_size() as u64
            }
            _ => unreachable!("one card's engine"),
        };
        // the card legs read a whole side from block 0: those blocks are mapped first, by a promise of their positions
        let side_blocks = side_bytes.div_ceil(block_bytes);
        let promised = served
            .reserve_seat(
                0,
                side_blocks * crate::engine::CUDA_POOL_BLOCK_POSITIONS as u64,
            )
            .expect("the side's promise");
        assert_eq!(promised.granted, 1, "the card maps a side's blocks");
        let tier_last = {
            let table = one_depth_table(served);
            table.store_base() + table.store_slots() as u32
                - u32::try_from(side_bytes / block_bytes).expect("blocks")
        };
        let set = |slot| Loc::Record {
            arena: crate::engine::pool_device::SNAPSHOT_PAGES,
            slot,
            offset: 0,
        };
        let block = |block| Loc::Block {
            arena: ArenaId(0),
            block,
            offset: 0,
        };
        let legs = [
            ("card leg out (card -> set)", block(0), set(4)),
            ("disk leg out (set -> tier)", set(4), block(tier_last)),
            ("disk leg in (tier -> set)", block(tier_last), set(6)),
            ("card leg in (set -> card)", set(6), block(0)),
        ];
        let mut device = served
            .engine
            .pool_device(tenta_pool_runtime::InFlight::default());
        let ServedPoolDevice::Card(card) = &mut device else {
            unreachable!("one card's pool device")
        };
        card.with_jobs(|_, mut queue| {
            for (name, src, dst) in legs {
                let most = if name.starts_with("disk") {
                    queue.tier_copy_bytes_most()
                } else {
                    queue.copy_bytes_most()
                };
                let copies: Vec<CopyOp> = (0..side_bytes.div_ceil(most))
                    .map(|piece| {
                        let at = piece * most;
                        let shift = |place: Loc| match place {
                            Loc::Block { arena, block, offset } => Loc::Block {
                                arena,
                                block,
                                offset: offset + at,
                            },
                            Loc::Record { arena, slot, offset } => Loc::Record {
                                arena,
                                slot,
                                offset: offset + at,
                            },
                            other => other,
                        };
                        CopyOp {
                            src: shift(src),
                            dst: shift(dst),
                            bytes: most.min(side_bytes - at),
                        }
                    })
                    .collect();
                let mut took = Vec::new();
                for _ in 0..20 {
                    let started = std::time::Instant::now();
                    let fence = loop {
                        match queue.try_submit(&copies).expect("a leg submitted") {
                            Submitted::At(fence) => break fence,
                            Submitted::Done => unreachable!("a copy of bytes"),
                            Submitted::Full => std::thread::yield_now(),
                        }
                    };
                    queue
                        .wait(fence, std::time::Duration::from_secs(20))
                        .expect("a leg landed");
                    took.push(started.elapsed());
                }
                took.sort();
                let median = took[took.len() / 2];
                eprintln!(
                    "one depth leg latency [diagnostic]: {name}: {side_bytes} B in {} copies, median {:.3} ms ({:.2} GB/s), \
                     least {:.3} ms, most {:.3} ms",
                    copies.len(),
                    median.as_secs_f64() * 1e3,
                    side_bytes as f64 / median.as_secs_f64() / 1e9,
                    took[0].as_secs_f64() * 1e3,
                    took[took.len() - 1].as_secs_f64() * 1e3
                );
            }
        });
    }

    /// **The one-depth script of turns** (case 4; the turns of
    /// [`disk_tier_script`]): seat 3 writes a short prompt and stays live; seats 1, 2 and 0 in turn are promised, write a
    /// long prompt each (69 blocks), decode alone and beside seat 3, and end their turn (the promise released, the
    /// blocks kept); then each has a second turn. Over 128 card blocks the four contexts' 236 blocks pass the card, so
    /// idle seats spill to the tier and, as room frees (seats 0 and 2 released), seat 1's blocks fill back through the
    /// spill sets by the word's own settle (`settle_spill_jobs` settles ahead on one depth). The store is held
    /// to one region (`hold_the_store_for_one_region`): a turn's seat is the one promised seat that may hold tier
    /// blocks, which it steps with, read through the bounce sets.
    fn one_depth_turns(cards: &[std::sync::Arc<crate::driver::Card>], tiered: bool) -> OneDepthRun {
        const LONG: u64 = 1_100;
        const SHORT: u64 = 300;
        const TURN: u64 = 16;
        let mut run = OneDepthRun::new(one_depth_model(cards, tiered, 4));
        run.promise(3, SHORT + 4 * TURN + 2 * TURN);
        run.prompt(3, SHORT);
        let turns: [(u32, bool); 6] = [
            (1, true),
            (2, true),
            (0, true),
            (1, false),
            (2, false),
            (0, false),
        ];
        let mut idle_on_the_tier = 0;
        for (turn, (slot, opens)) in turns.into_iter().enumerate() {
            if opens {
                run.promise(slot, LONG + 2 * TURN);
                run.prompt(slot, LONG);
            } else {
                run.promise(slot, run.at[slot as usize] + TURN);
            }
            for seats in [&[slot][..], &[slot, 3][..]] {
                run.steps(seats, (TURN / 4) as usize, |_| {});
            }
            if tiered {
                let idle: usize = (0..3)
                    .filter(|other| *other != slot as usize)
                    .map(|other| run.on_the_tier(other))
                    .sum();
                eprintln!(
                    "one depth turns: turn {turn}, seat {slot}: idle seats hold {idle} tier blocks, seat {slot} holds {}",
                    run.on_the_tier(slot as usize)
                );
                idle_on_the_tier = idle_on_the_tier.max(idle);
            }
            one_depth_asked(
                &mut run.served,
                ("the promise released", HarnessSettle::Ahead),
                &mut run.waits,
                |served| served.reserve_seat(slot, 0),
            );
        }
        if tiered {
            assert!(
                idle_on_the_tier > 0,
                "idle seats spilled to the tier; {}",
                tier_figures(&run.served)
            );
        }
        // room frees: seats 0 and 2 end, and seat 1's next turn fills its tier blocks back through the spill sets
        for slot in [0_u32, 2] {
            one_depth_asked(
                &mut run.served,
                ("a seat released", HarnessSettle::Read),
                &mut run.waits,
                |served| served.release_seat(slot),
            );
        }
        let before = run.on_the_tier(1);
        run.promise(1, run.at[1] + 2 * TURN);
        run.steps(&[1], TURN as usize, |_| {});
        run.steps(&[1, 3], (TURN / 4) as usize, |_| {});
        if tiered {
            eprintln!(
                "one depth turns: room freed, seat 1 held {before} tier blocks before its turn and {} after",
                run.on_the_tier(1)
            );
            assert!(
                before > 0 && run.on_the_tier(1) < before,
                "seat 1 held tier blocks before the room freed and fewer once they filled back (the room past the \
                 floor marks bounds a fill); {}",
                tier_figures(&run.served)
            );
        }
        run
    }

    /// **The one-depth script of a growing short request** (case 3, the coordinator's condition): seat 0 writes the long
    /// prompt of 2,600 tokens (its oldest blocks on the tier) and ends its turn; seat 1, a short request the card holds,
    /// is promised its prompt and a quantum, writes 304 tokens and decodes 1,024 positions on, its promise topped up a
    /// quantum at a time as it grows (ADR-0055): its maps find no free card block, so the idle seat 0's card blocks above
    /// the floor spill for room. Then seat 0 decodes again, reading its blocks from the tier.
    fn one_depth_growth(
        cards: &[std::sync::Arc<crate::driver::Card>],
        tiered: bool,
        async_words: bool,
    ) -> OneDepthRun {
        const LONG: u64 = 2_600;
        const SHORT: u64 = 304;
        const GROWTH: u64 = 1_024;
        const QUANTUM: u64 = 256;
        let mut run = OneDepthRun::new(one_depth_model(cards, tiered, 2));
        run.async_words = async_words;
        run.promise(0, LONG + 64);
        run.prompt(0, LONG);
        run.steps(&[0], 4, |_| {});
        one_depth_asked(
            &mut run.served,
            ("the promise released", HarnessSettle::Ahead),
            &mut run.waits,
            |served| served.reserve_seat(0, 0),
        );
        let before = if tiered { run.on_the_tier(0) } else { 0 };
        run.promise(1, SHORT + QUANTUM);
        run.prompt(1, SHORT);
        let mut promised = SHORT + QUANTUM;
        while run.at[1] < SHORT + GROWTH {
            if run.at[1] + 1 >= promised {
                promised += QUANTUM;
                run.promise(1, promised);
            }
            run.steps(&[1], 1, |_| {});
        }
        if tiered {
            let after = run.on_the_tier(0);
            eprintln!(
                "one depth growth: seat 0 holds {before} tier blocks before seat 1 grows, {after} after; seat 1 holds {} \
                 (card only)",
                run.on_the_tier(1)
            );
            assert!(
                after > before,
                "the growth spilled the idle seat's card blocks; {}",
                tier_figures(&run.served)
            );
            assert_eq!(run.on_the_tier(1), 0, "the short request stays on the card");
        }
        one_depth_asked(
            &mut run.served,
            ("the promise released", HarnessSettle::Ahead),
            &mut run.waits,
            |served| served.reserve_seat(1, 0),
        );
        run.promise(0, run.at[0] + 16);
        run.steps(&[0], 8, |_| {});
        run
    }

    /// **Idle seats spill to a one-depth tier and fill back, every row the resident run's** (case 4 of the card plan):
    /// [`one_depth_turns`] over 128 card blocks against every block on the card, bit for bit as f32, each reference row
    /// finite; idle seats held tier blocks and blocks filled back (`filled > 0`).
    #[test]
    #[ignore = "a GPU process: opens the GB10 and reads the 27B; writes a disk tier under evidence/TF-P02-104/raw/"]
    fn idle_seats_spill_to_a_one_depth_tier_and_fill_back_with_the_resident_rows() {
        let Some(cards) = one_memory_card_or_skip() else {
            return;
        };
        let resident = one_depth_turns(&cards, false);
        let resident_rows = resident.answers;
        drop(resident.served);
        let tiered = one_depth_turns(&cards, true);
        let jobs = &tiered.served.seats().shared().spill_jobs;
        eprintln!(
            "one depth turns: spill jobs started {}, committed {}, cancelled {}, filled {}; words asked again {:?}",
            jobs.started, jobs.committed, jobs.cancelled, jobs.filled, tiered.waits
        );
        eprintln!(
            "one depth floor: {} steps; the fewest card blocks a tiered seat stepped with {:?}; {} steps below the floor: \
             {:?}",
            tiered.stepped,
            tiered.least_card,
            tiered.below_the_floor.len(),
            tiered.below_the_floor.iter().take(8).collect::<Vec<_>>()
        );
        rows_are_the_resident_rows(&resident_rows, &tiered.answers, "turns");
        assert!(
            jobs.committed > 0 && jobs.filled > 0,
            "blocks spilled and filled back"
        );
    }

    /// **A short request grows beside a one-depth tiered one, both texts the resident run's** (case 3, the coordinator's
    /// condition): [`one_depth_growth`] over 128 card blocks against every block on the card: the short seat's maps find
    /// no free block and the idle tiered seat's card blocks above the floor spill for its room (`PoolExhausted` with no
    /// free block counted as the ordinary wait), and every row of both seats is the resident run's bit for bit.
    #[test]
    #[ignore = "a GPU process: opens the GB10 and reads the 27B; writes a disk tier under evidence/TF-P02-104/raw/"]
    fn a_short_request_grows_beside_a_one_depth_tiered_one_with_the_resident_rows() {
        let Some(cards) = one_memory_card_or_skip() else {
            return;
        };
        let resident = one_depth_growth(&cards, false, false);
        let resident_rows = resident.answers;
        drop(resident.served);
        let tiered = one_depth_growth(&cards, true, false);
        let jobs = &tiered.served.seats().shared().spill_jobs;
        eprintln!(
            "one depth growth: spill jobs started {}, committed {}, cancelled {}, filled {}; words asked again {:?}",
            jobs.started, jobs.committed, jobs.cancelled, jobs.filled, tiered.waits
        );
        eprintln!(
            "one depth floor: {} steps; the fewest card blocks a tiered seat stepped with {:?}; {} steps below the floor: \
             {:?}",
            tiered.stepped,
            tiered.least_card,
            tiered.below_the_floor.len(),
            tiered.below_the_floor.iter().take(8).collect::<Vec<_>>()
        );
        rows_are_the_resident_rows(&resident_rows, &tiered.answers, "growth");
    }

    /// **Case 2 over the async words** (ABI 36 group 35, the served road's decode): the growth script's decode steps are
    /// enqueued and collected (`enqueue_rows`, `collect_flight`), so the settle ahead of need runs at the enqueue, where
    /// nothing is live on the model, and the harness settles nothing before the decode word. The short request's growth
    /// crosses the card's low mark: a decode word itself starts a spill ahead of need (`cause=ahead`) at least once,
    /// which only the enqueue's `settle_before_enqueue` can do, and every row is the resident run's (the synchronous
    /// road's) as f32.
    ///
    /// **Mutation.** Take `settle_before_enqueue` out of `enqueue_rows`: no decode word starts a spill ahead, and this
    /// fails.
    #[test]
    #[ignore = "a GPU process: opens the GB10 and reads the 27B; writes a disk tier under evidence/TF-P02-104/raw/"]
    fn a_one_depth_decode_over_the_async_words_spills_ahead_with_the_resident_rows() {
        let Some(cards) = one_memory_card_or_skip() else {
            return;
        };
        let resident = one_depth_growth(&cards, false, false);
        let resident_rows = resident.answers;
        drop(resident.served);
        let tiered = one_depth_growth(&cards, true, true);
        let jobs = &tiered.served.seats().shared().spill_jobs;
        eprintln!(
            "one depth async: spill jobs started {}, committed {}, cancelled {}, filled {}; a decode word started a \
             spill ahead at {} of {} steps; words asked again {:?}",
            jobs.started,
            jobs.committed,
            jobs.cancelled,
            jobs.filled,
            tiered.ahead_seen,
            tiered.stepped,
            tiered.waits
        );
        assert!(
            tiered.ahead_seen > 0,
            "the async road's enqueue spilled ahead of need at least once"
        );
        rows_are_the_resident_rows(&resident_rows, &tiered.answers, "async growth");
    }

    /// **Case 5, the host accounting**: the host bytes the engine registered (the bounce sets, the spill sets and the
    /// store's spare slot) are the working-set word's host delta of the one-depth cut (`planned_one_depth_cut`).
    fn one_depth_accounting(
        cards: &[std::sync::Arc<crate::driver::Card>],
        served: &ServedModel<crate::plugin::span::NvidiaResidentEngine>,
    ) {
        let registered = match &served.engine {
            crate::plugin::span::NvidiaResidentEngine::Card(engine) => {
                engine.store_registered_bytes()
            }
            _ => unreachable!("one card's engine"),
        };
        let info = cards[0].info();
        let shape = Engine::shape_of(
            &crate::loader::GgufFile::open(std::env::var_os("TENTA_NVIDIA_TP_MODEL").map_or_else(
                || tenta_test_models::path("bench/qwen38-27b-mxfp4-w4a4.gguf").into(),
                std::path::PathBuf::from,
            ))
            .expect("model"),
        )
        .expect("shape");
        let cut_shape =
            crate::plugin::shape_repr_of(&crate::engine::EngineShape { layers: 8, ..shape });
        // the fixture's window of 256 blocks is the seal's row of a window one block shorter (`working_limits` adds one)
        let asked = (2, 255 * 16, 256);
        let word = |cut| {
            crate::plugin::working_set_in_mode(
                tenta_cache::one_budget::PoolMode::OneBudget,
                &cut_shape,
                asked,
                4,
                None,
                Some(info.total_memory),
                Some(info.compute_capability),
                cut,
                info.integrated,
            )
            .expect("a working set")
            .host_held_bytes
        };
        let cut = crate::plugin::placement::planned_one_depth_cut(
            &cut_shape,
            64 << 20,
            asked,
            None,
            (info.total_memory, info.compute_capability),
            false,
        )
        .expect("a one-depth cut");
        eprintln!(
            "one depth: host bytes registered {registered}; the word's {} beside {} (sets of {} slots, spill sets of {} \
             blocks a side)",
            word(Some(cut)),
            word(None),
            cut.stage_slots,
            cut.spill_set_blocks
        );
        assert_eq!(
            registered + word(None),
            word(Some(cut)),
            "host_held_bytes is the bounce sets, the spill sets and the spare slot the engine registers"
        );
    }

    /// **A seat streams through a ring of any size from one split up and row groups of one prompt tile, bit for bit the
    /// resident run** (the 4090's 1.07 GB `P`: the ring may be as small as its floor, the span attended in more parts; its
    /// sm_89 records of 512 splits a row: the prompt's 256-row chunks past the ring attended in row groups; the ring is sized
    /// by the rows that stream through it, so a row rides in rings of every size): the store test's two seats, the second
    /// spilling, with every card's ring held to one, two and three splits of the window's longest row and its records to 64
    /// rows, and once sized by the rows alone (its table rows the rows' 96 blocks, not a window of 1,024: the kernels read
    /// a ring table row by its own width; its records a prompt run's at the run's width and a decode row's at the
    /// window's, at most 32 decode rows), in a window of 80 and of 1,024 blocks, and with prompts of 13,000 tokens (rows
    /// past a doubling of the split, the whole row group at the window's width, on one card), on one card (the ring made
    /// where the seat streams) and on a pair (the group's rings remade at that size); every row equals the run with every
    /// block on the card.
    #[test]
    #[ignore = "a GPU process: opens TENTA_NVIDIA_TP_CARDS (2, 4; CUDA_DEVICE_ORDER=PCI_BUS_ID) and reads the 27B"]
    fn a_seat_streams_through_a_ring_of_any_size_in_row_groups_and_answers_the_resident_rows() {
        let block = 2 * 2 * 4 * 16 * 256 * 2; // two attention layers of eight, keys and values of 4 heads of 256, f16
        let Some(ordinals) = served_cards_or_skip(1) else {
            return;
        };
        let driver = crate::driver::Driver::load().expect("the driver");
        for ranks in ranks_held(&[1, 2], &ordinals) {
            let cards: Vec<_> = ordinals[..ranks]
                .iter()
                .map(|&o| driver.open(o).expect("a card"))
                .collect();
            let budget = (ranks == 1).then_some(4_u64 << 30);
            // (window, resident pool, store blocks, prompt): a window of 80 blocks, one of 1,024 (table rows of the rows' 96
            // blocks), and prompt rows past 12,288 positions (13,000: rows past a doubling of the split, whose records are
            // kept at the window's width)
            for (window_blocks, pool, slots, prompt) in [
                (80, 160, 81, 1_100),
                (1_024, 160, 81, 1_100),
                (1_024, 1_700, 1_650, 13_000),
            ]
            // on the pair the streamed engine of a 1,650-block store refuses the long prompt's chunk (OutOfDeviceMemory),
            // so the long prompt is one card's
            .into_iter()
            .filter(|case| ranks == 1 || case.3 < 12_288)
            {
                let granted: u64 = slots * block + 4_321;
                let mut resident = served_model(&cards, (pool, window_blocks), budget, None, 2);
                let resident = served_rounds_on(&mut resident, None, prompt);
                for splits in [None, Some(1), Some(2), Some(3)] {
                    let mut served =
                        served_model(&cards, (96, window_blocks), budget, Some(granted), 2);
                    if let Some(splits) = splits {
                        match &mut served.engine {
                            crate::plugin::span::NvidiaResidentEngine::Card(engine) => {
                                engine
                                    .hold_ring_to_splits(splits, 64)
                                    .expect("a ring of whole splits");
                            }
                            crate::plugin::span::NvidiaResidentEngine::Group(group) => {
                                group
                                    .sharded_mut()
                                    .hold_rings_to_splits(splits, 64)
                                    .expect("rings of whole splits");
                            }
                            _ => unreachable!("built above"),
                        }
                    }
                    let streamed = served_rounds_on(&mut served, None, prompt);
                    assert!(
                        served.seats().store_free() < slots as usize - 1,
                        "{ranks} card(s), {window_blocks} blocks, {prompt} tokens, {splits:?} splits: a seat streamed"
                    );
                    assert_eq!(resident.len(), streamed.len());
                    for (index, (a, b)) in resident.iter().zip(&streamed).enumerate() {
                        assert_eq!(
                            a, b,
                            "{ranks} card(s), {window_blocks} blocks, {prompt} tokens, {splits:?} splits: the rows of answer {index}"
                        );
                    }
                    eprintln!(
                        "{ranks} card(s), a window of {window_blocks} blocks, prompts of {prompt}: {} answers equal through a \
                     ring of {splits:?} splits and row groups of 64 rows",
                        streamed.len()
                    );
                }
            }
        }
    }

    /// **A ring made with half the widest step's row groups carries the rows it was made for, and a seat streams through it
    /// to the resident rows** (the 27B's 8K seat beside four 512-block prefix handles: the rings' road halved the row groups
    /// to 128 rows to fit beside the held blocks and the admission, asking the records of 256, answered `records-short
    /// need=ring` at every retry until the request's 429): on one card under one budget, the store test's two seats in a
    /// window of 80 blocks: a ring made with half the cut's row groups for the window's longest row carries that row, and
    /// through a ring of one split held to the cut's row groups and to half as many every row equals the run with every
    /// block on the card and the other ring's. **Mutation.** Ask the records of the cut's row groups in
    /// `Engine::rings_carry`: the half ring does not carry.
    #[test]
    #[ignore = "a GPU process: opens TENTA_NVIDIA_TP_CARDS' first card (CUDA_DEVICE_ORDER=PCI_BUS_ID) and reads the 27B"]
    fn a_ring_of_fewer_row_groups_than_the_widest_step_carries_its_rows() {
        let block = 2 * 2 * 4 * 16 * 256 * 2; // two attention layers of eight, keys and values of 4 heads of 256, f16
        let Some(ordinals) = served_cards_or_skip(1) else {
            return;
        };
        let driver = crate::driver::Driver::load().expect("the driver");
        let cards = vec![driver.open(ordinals[0]).expect("a card")];
        let budget = Some(4_u64 << 30);
        let (window_blocks, slots, prompt) = (80, 81_u64, 1_100);
        let longest = window_blocks * crate::engine::CUDA_POOL_BLOCK_POSITIONS as usize;
        let mut resident = served_model(&cards, (160, window_blocks), budget, None, 2);
        let resident = served_rounds_on(&mut resident, None, prompt);
        let streamed_model = || {
            served_model(
                &cards,
                (96, window_blocks),
                budget,
                Some(slots * block + 4_321),
                2,
            )
        };
        fn card(
            served: &mut ServedModel<crate::plugin::span::NvidiaResidentEngine>,
        ) -> &mut crate::engine::Engine {
            match &mut served.engine {
                crate::plugin::span::NvidiaResidentEngine::Card(engine) => engine,
                _ => unreachable!("built above"),
            }
        }
        // a ring the rings' road makes with half the cut's row groups carries the row it was made for
        let mut served = streamed_model();
        let engine = card(&mut served);
        let most = engine.streaming_part_rows_most();
        assert!(
            most / 2 >= crate::emitter::kernels::paged_flash::PAGED_FLASH_ROWS,
            "the cut's row groups are at least two prompt tiles: {most}"
        );
        engine
            .make_streaming_rings(slots as usize, most / 2, longest)
            .expect("a ring of half the row groups");
        assert!(
            engine.rings_carry(longest),
            "a ring of {}-row groups carries rows of {longest} positions",
            most / 2
        );
        drop(served);
        // a ring of one split in the cut's row groups and in half as many: a row's bits never follow the row groups
        let mut through = Vec::new();
        for part_rows in [most, most / 2] {
            let mut served = streamed_model();
            card(&mut served)
                .hold_ring_to_splits(1, part_rows)
                .expect("a ring of one split");
            let streamed = served_rounds_on(&mut served, None, prompt);
            assert!(
                served.seats().store_free() < slots as usize - 1,
                "{part_rows}-row groups: a seat streamed"
            );
            assert_eq!(resident.len(), streamed.len());
            for (index, (a, b)) in resident.iter().zip(&streamed).enumerate() {
                assert_eq!(a, b, "{part_rows}-row groups: the rows of answer {index}");
            }
            eprintln!(
                "{} answers equal the resident run's through a ring of one split in {part_rows}-row groups",
                streamed.len()
            );
            through.push(streamed);
        }
        assert_eq!(
            through[0], through[1],
            "the half ring's rows are the full ring's"
        );
    }

    /// **A ring kept from a shorter row is made again for a longer one, and a seat streams through it to the resident
    /// rows** (`kv_stream::ring_kept`): on one card under one budget, the store test's two seats in a window of 80 blocks,
    /// a ring made with the cut's row groups for a row one split shorter than the window's longest (the same slots and
    /// table rows), then asked with half the row groups for the longest row, whose records it already holds at those; the ring is made again (its bytes move), carries that row, and every row equals the run with every
    /// block on the card. **Mutation.** Keep the ring whose records the longer row outgrows at its own row groups: it does
    /// not carry the row.
    #[test]
    #[ignore = "a GPU process: opens TENTA_NVIDIA_TP_CARDS' first card (CUDA_DEVICE_ORDER=PCI_BUS_ID) and reads the 27B"]
    fn a_ring_kept_from_a_shorter_row_is_made_again_for_a_longer_one() {
        let block = 2 * 2 * 4 * 16 * 256 * 2; // two attention layers of eight, keys and values of 4 heads of 256, f16
        let Some(ordinals) = served_cards_or_skip(1) else {
            return;
        };
        let driver = crate::driver::Driver::load().expect("the driver");
        let cards = vec![driver.open(ordinals[0]).expect("a card")];
        let budget = Some(4_u64 << 30);
        let (window_blocks, slots, prompt) = (80, 81_u64, 1_100);
        let longest = window_blocks * crate::engine::CUDA_POOL_BLOCK_POSITIONS as usize;
        let mut resident = served_model(&cards, (160, window_blocks), budget, None, 2);
        let resident = served_rounds_on(&mut resident, None, prompt);
        let mut served = served_model(
            &cards,
            (96, window_blocks),
            budget,
            Some(slots * block + 4_321),
            2,
        );
        match &mut served.engine {
            crate::plugin::span::NvidiaResidentEngine::Card(engine) => {
                let most = engine.streaming_part_rows_most();
                // one split shorter: the same slots and table rows, records of one split fewer a row
                let split = engine.split_blocks_at(longest).expect("a split")
                    * crate::engine::CUDA_POOL_BLOCK_POSITIONS as usize;
                engine
                    .make_streaming_rings(slots as usize, most, longest - split)
                    .expect("a ring for a row one split shorter");
                let short = engine.streamed_device_bytes();
                engine
                    .make_streaming_rings(slots as usize, most / 2, longest)
                    .expect("a ring for the window's longest row");
                assert_ne!(
                    engine.streamed_device_bytes(),
                    short,
                    "the ring is made again for the longer row"
                );
                assert!(
                    engine.rings_carry(longest),
                    "the ring made again carries rows of {longest} positions"
                );
            }
            _ => unreachable!("built above"),
        }
        let streamed = served_rounds_on(&mut served, None, prompt);
        assert!(
            served.seats().store_free() < slots as usize - 1,
            "a seat streamed"
        );
        assert_eq!(resident.len(), streamed.len());
        for (index, (a, b)) in resident.iter().zip(&streamed).enumerate() {
            assert_eq!(a, b, "the rows of answer {index}");
        }
        eprintln!(
            "{} answers equal the resident run's through the ring made again",
            streamed.len()
        );
    }

    /// **A whole-window promise that ends leaves the next request the budget's block limit** (the 3090's row 8: the pool
    /// warm-up's promise of the whole window made rings for it, the first request's reserve backed one extent beside them
    /// and the rings made smaller for the request gave nothing back, `block_limit=256` against 1,792 from the second
    /// request): on one card under a budget of 800 MiB with a store and a card part of two extents, seat 1 is promised the whole window, writes one
    /// prompt chunk and is given back (the server's `warm_the_pool`); seat 0's run past the card then backs the whole
    /// extents the budget leaves beside the rings made for its own row, and every row equals the run with every block on
    /// the card. A second case: seat 0 promised a row past the card, its rings priced and none made, seat 1 then takes
    /// blocks up to the limit the price leaves and stays live, and seat 0's first streamed step is admitted.
    /// **Mutation.** Make the rings at the promise (`promise_room`'s make): the warm-up's promise makes the window's rings
    /// and backs no block, and the first request's limit is not the whole extents its own rings leave.
    #[test]
    #[ignore = "a GPU process: opens TENTA_NVIDIA_TP_CARDS' first card (CUDA_DEVICE_ORDER=PCI_BUS_ID) and reads the 27B"]
    fn a_whole_window_promise_that_ends_leaves_the_next_request_the_budgets_block_limit() {
        let Some(ordinals) = served_cards_or_skip(1) else {
            return;
        };
        let driver = crate::driver::Driver::load().expect("the driver");
        let cards = vec![driver.open(ordinals[0]).expect("a card")];
        let positions = crate::engine::CUDA_POOL_BLOCK_POSITIONS as u64;
        // one `P` a card in a process, every model below an account of it
        let budget = Some(800_u64 << 20);
        // the streamed pool's card part is two extents, the resident one's holds the whole run
        let (pool, resident_pool, window_blocks) = (512, 1_700, 1_024);
        let longest = window_blocks as u64 * positions;
        let prompt = 10_000_u64;
        let rings_of = |served: &ServedModel<crate::plugin::span::NvidiaResidentEngine>| {
            served.engine.streamed_device_bytes()
        };
        // a store of 1,100 blocks of 1 MiB (the 27B's eight attention layers, keys and values of 4 heads of 256, f16)
        let streamed_model = || {
            let served = served_model(
                &cards,
                (pool, window_blocks),
                budget,
                Some(1_100 * (1 << 20) + 4_321),
                2,
            );
            assert_eq!(served.seats().block_bytes(), 1 << 20);
            assert!(served.seats().in_extents(), "a pool cut in extents");
            served
        };
        let write = |served: &mut ServedModel<crate::plugin::span::NvidiaResidentEngine>,
                     seat: u32,
                     tokens: u64| {
            let mut first = 0;
            while first < tokens {
                let len = 256.min(tokens - first);
                let chunk = crate::plugin::serving::PrefillChunkIn {
                    slot: seat,
                    decides: first + len == tokens,
                    decode_row: false,
                    first,
                    tokens: (first..first + len)
                        .map(|position| 2_000 + (position * 7_919 % 20_000) as u32)
                        .collect(),
                    prompt_end: tokens,
                };
                let mut row = vec![0.0_f32; served.vocabulary];
                let mut views: Vec<&mut [f32]> = if chunk.decides {
                    vec![row.as_mut_slice()]
                } else {
                    Vec::new()
                };
                served
                    .prefill_rows(&[chunk], &mut views)
                    .expect("a prompt chunk is admitted");
                first += len;
            }
        };
        // the resident run's model is dropped before the streamed one is cut: both are accounts of the card's one `P`
        let resident = {
            let mut resident =
                served_model(&cards, (resident_pool, window_blocks), budget, None, 2);
            served_rounds_on(&mut resident, Some(1), prompt)
        };
        // the pool warm-up's road (`warm_the_pool`): the whole window promised, one prompt chunk, the seat given back
        let mut served = streamed_model();
        let extent = 256;
        assert_eq!(served.reserve_seat(1, longest).expect("asked").granted, 1);
        write(&mut served, 1, 256);
        served
            .release_seat(1)
            .expect("the warm-up's seat given back");
        let streamed = served_rounds_on(&mut served, Some(1), prompt);
        let rings = rings_of(&served);
        let limit = served
            .card_limit_with_rings(rings)
            .expect("a budget's limit");
        let backed = served.seats().block_limit();
        eprintln!(
            "the request's rings {rings} B, block_limit {backed}, the budget's limit beside them {limit} blocks of {} B",
            served.seats().block_bytes()
        );
        assert!(rings > 0, "the request streams through its rings");
        assert!(
            served.seats().store_free() < served.seats().store_slots(),
            "the request's blocks reach the store"
        );
        assert_eq!(
            backed,
            limit / extent * extent,
            "the first request backs the whole extents the budget leaves beside its rings"
        );
        assert_eq!(resident.len(), streamed.len());
        for (index, (a, b)) in resident.iter().zip(&streamed).enumerate() {
            assert_eq!(a, b, "the rows of answer {index}");
        }
        drop(served);
        // a price held: seat 0's rings priced and none made, seat 1's blocks to the limit, seat 0's streamed step admitted
        let mut served = streamed_model();
        assert_eq!(
            served.reserve_seat(0, prompt + 100).expect("asked").granted,
            1
        );
        assert!(
            rings_of(&served) == 0 && served.rings_priced > 0,
            "the rings priced, none made"
        );
        let room = served
            .card_limit_with_rings(served.rings_priced)
            .expect("a limit");
        let other = (room as u64).saturating_sub(4) * positions;
        assert_eq!(served.reserve_seat(1, other).expect("asked").granted, 1);
        write(&mut served, 1, other);
        eprintln!(
            "seat 1 holds {} blocks, the price's limit {room}, priced {} B",
            served.seats().held_anywhere(),
            served.rings_priced
        );
        write(&mut served, 0, prompt);
        assert!(rings_of(&served) > 0, "the rings made at the streamed step");
        assert!(
            served.seats().store_free() < served.seats().store_slots(),
            "seat 0 streams"
        );
    }

    /// **A fresh seat's prompt spills the idle seat least recently stepped, and both answer the resident rows** (ABI 53's LRU
    /// rule across seats, the ring design note's section 17): on one card under one budget with a store of 81 blocks' bytes
    /// and a card part of 96 blocks, seat 0 runs a prompt of 1,100 tokens and 20 decode steps and gives its promise back
    /// (idle, its context kept), seat 1 runs the same and spills seat 0's oldest blocks (the least recently mapped seat), not
    /// its own, then seat 0 comes back for 20 more steps reading them from the store; every row equals the run on a pool of
    /// 160 blocks with no store. **Mutation.** Visit the asking seat first: seat 1 spills its own blocks and the check that
    /// seat 0 holds store ids fails.
    #[test]
    #[ignore = "a GPU process: opens TENTA_NVIDIA_TP_CARDS' first card (CUDA_DEVICE_ORDER=PCI_BUS_ID) and reads the 27B"]
    fn a_fresh_seats_prompt_spills_the_idle_seat_least_recently_stepped() {
        let block = 2 * 2 * 4 * 16 * 256 * 2; // two attention layers of eight, keys and values of 4 heads of 256, f16
        let granted: u64 = 81 * block + 4_321;
        let Some(ordinals) = served_cards_or_skip(1) else {
            return;
        };
        let driver = crate::driver::Driver::load().expect("the driver");
        let cards = vec![driver.open(ordinals[0]).expect("a card")];
        let budget = Some(4_u64 << 30);
        let token = |seat: u32, position: u64| {
            1_000 + ((u64::from(seat) * 7_919 + position * 104_729) % 30_000) as u32
        };
        let bits = |rows: &[f32]| rows.iter().map(|v| v.to_bits()).collect::<Vec<u32>>();
        const PROMPT: u64 = 1_100;
        let run = |served: &mut ServedModel<crate::plugin::span::NvidiaResidentEngine>,
                   check: bool|
         -> Vec<Vec<u32>> {
            let row = served.row_bytes();
            let mut answers = Vec::new();
            let mut presence = vec![0_u8; 1];
            let mut decode = |served: &mut ServedModel<_>, seat: u32, from: u64, count: u64| {
                for position in from..from + count {
                    answers.push(bits(
                        &served
                            .decode_batched(
                                &[step(seat, token(seat, position), position)],
                                &mut presence,
                                row,
                            )
                            .expect("a decode step"),
                    ));
                }
            };
            for seat in 0..2_u32 {
                assert_eq!(
                    served
                        .reserve_seat(seat, PROMPT + 40)
                        .expect("asked")
                        .granted,
                    1
                );
                let mut first = 0;
                while first < PROMPT {
                    let len = 256.min(PROMPT - first);
                    let chunk = PrefillChunkIn {
                        slot: seat,
                        decides: first + len == PROMPT,
                        decode_row: false,
                        first,
                        tokens: (first..first + len).map(|p| token(seat, p)).collect(),
                        prompt_end: PROMPT,
                    };
                    let mut out = vec![0.0_f32; served.vocabulary];
                    let mut views: Vec<&mut [f32]> = if chunk.decides {
                        vec![out.as_mut_slice()]
                    } else {
                        Vec::new()
                    };
                    served.prefill_rows(&[chunk], &mut views).expect("a chunk");
                    first += len;
                }
                decode(served, seat, PROMPT, 20);
                served.reserve_seat(seat, 0).expect("given back");
            }
            if check {
                let base = served.seats().store_base().expect("a store");
                let held = served.seats().held(0).div_ceil(16);
                assert!(
                    served
                        .seats()
                        .blocks_of(0, held)
                        .expect("seat 0")
                        .iter()
                        .any(|id| *id >= base),
                    "the idle seat 0 was spilled, not the asking seat 1"
                );
            }
            assert_eq!(
                served.reserve_seat(0, PROMPT + 40).expect("asked").granted,
                1
            );
            decode(served, 0, PROMPT + 20, 20);
            answers
        };
        let mut resident = served_model(&cards, (160, 80), budget, None, 2);
        let resident = run(&mut resident, false);
        let mut served = served_model(&cards, (96, 80), budget, Some(granted), 2);
        let streamed = run(&mut served, true);
        assert_eq!(resident.len(), streamed.len());
        for (index, (a, b)) in resident.iter().zip(&streamed).enumerate() {
            assert_eq!(a, b, "the rows of answer {index}");
        }
        eprintln!(
            "{} answers equal: a fresh seat spilled the idle seat least recently stepped",
            streamed.len()
        );
    }

    /// **Bielik 7B sealed on one card under one byte budget** (`TENTA_NVIDIA_DENSE_MODEL`, the bench's file): `seats`
    /// seats of `window_blocks` blocks, rows of 256 a step, over a card pool of `pool` blocks under `P` of 4 GiB, a host
    /// store of `store` bytes below it where given, or the key/value disk tier `disk` as its one-depth store (the GB10),
    /// f16 rows. `None`, named SKIPPED, where the file is absent.
    fn dense_served_model(
        card: &std::sync::Arc<crate::driver::Card>,
        (pool, window_blocks, seats): (usize, usize, usize),
        store: Option<u64>,
        disk: Option<&tenta_pool_runtime::deep_queue::DiskStoreAsk>,
    ) -> Option<ServedModel<crate::plugin::span::NvidiaResidentEngine>> {
        let path: std::path::PathBuf = std::env::var_os("TENTA_NVIDIA_DENSE_MODEL").map_or_else(
            || tenta_test_models::path("bench/bielik-7b-Q4_K_M.gguf").into(),
            std::path::PathBuf::from,
        );
        if !path.exists() {
            skipped!("{} is not here", path.display());
            return None;
        }
        let mut file = crate::loader::GgufFile::open(&path).expect("the model file");
        let dense = crate::dense::DenseShape::of(&file).expect("a llama shape");
        let shape = EngineShape {
            layers: dense.layers,
            hidden: dense.hidden,
            q_heads: dense.q_heads,
            kv_heads: dense.kv_heads,
            head_dim: dense.head_dim,
            rotary_dim: dense.head_dim as usize,
            rope_base: dense.rope_base,
            eps: dense.eps,
            width: 0,
            key_heads: 0,
            value_heads: 0,
            taps: 0,
            interval: 1,
            vocabulary: dense.vocabulary,
            feed_forward: dense.feed_forward,
        };
        let limits = EngineLimits {
            seats,
            pool_blocks: pool,
            max_blocks: window_blocks,
            max_rows: 256,
            verify_lanes: 0,
            state_pages: 0,
            attention_accumulate: None,
        };
        let engine = crate::dense::DenseEngine::from_source_kv_budget(
            card,
            &dense,
            &mut crate::engine::GgufSource(&mut file),
            limits,
            None,
            false,
            true,
        )
        .expect("the dense engine");
        let (served, taken) = crate::plugin::span::served_for_seal(
            crate::plugin::span::NvidiaResidentEngine::Dense(Box::new(engine)),
            &shape,
            (
                &limits,
                (crate::plugin::placement::NVIDIA_PROMPT_PASS, None),
            ),
            Some(4 << 30),
            store.map(|bytes| (bytes, false)),
            None,
            disk,
        )
        .expect("a sealed model");
        assert_take_is_registered(&served, store, taken);
        Some(served)
    }

    /// **The dense seats' script over a pool with a store below or every block on the card** (AMD's
    /// `a_dense_seat_reused_inside_a_spilled_block_answers_the_resident_rows`, the host cutting the seat where AMD's
    /// device cuts it, since a step here starts at zero or where its seat stands): seat 1 writes a prompt of 5,000
    /// tokens, decodes and goes idle with its blocks; seats 2 and 3 write theirs and go idle. Seat 1 is then reused three
    /// times below what it holds, each with tokens of its own: cut by the host inside block 62 and decoded from there;
    /// idle again, spilled again by seat 0's prompt, cut at the start of block 31 and given a prompt of 400 tokens from
    /// there; and, pushed out below the card again by seat 2's prompt written afresh beside seat 0's, cut inside block
    /// 15 and decoded. Every deciding and decode row's bits; each reuse's waits; and whether
    /// each reuse's base lay inside a block in the store when the reuse began (never a base at a block's start).
    fn dense_reuse_script(
        served: &mut ServedModel<crate::plugin::span::NvidiaResidentEngine>,
    ) -> (Vec<Vec<u32>>, [TierWaits; 3], [bool; 3]) {
        const PROMPT: u64 = 5_000;
        const STEPS: u64 = 24;
        const BLOCK: usize = crate::engine::CUDA_POOL_BLOCK_POSITIONS as usize;
        const CUTS: [u64; 3] = [1_000, 31 * 16, 250];
        const TAIL: u64 = 400;
        let token = |seed: u32, position: u64| {
            1_000 + ((u64::from(seed) * 7_919 + position * 104_729) % 30_000) as u32
        };
        let bits = |rows: &[f32]| rows.iter().map(|v| v.to_bits()).collect::<Vec<u32>>();
        let row = served.row_bytes();
        let mut rows = Vec::new();
        let mut waits = [TierWaits::default(); 3];
        let mut in_store = [false; 3];
        let mut presence = vec![0_u8; 1];
        let mut idle = TierWaits::default();
        let reserve =
            |served: &mut ServedModel<_>, waits: &mut TierWaits, seat: u32, positions: u64| {
                let granted = asked_until_answered(served, "a reservation", waits, |served| {
                    served.reserve_seat(seat, positions)
                })
                .granted;
                assert!(
                    positions == 0 || granted == 1,
                    "seat {seat} promised {positions}"
                );
            };
        let prompt = |served: &mut ServedModel<_>,
                      waits: &mut TierWaits,
                      rows: &mut Vec<Vec<u32>>,
                      (seat, seed): (u32, u32),
                      from: u64,
                      to: u64| {
            let mut first = from;
            while first < to {
                let len = 256.min(to - first);
                let chunk = PrefillChunkIn {
                    slot: seat,
                    decides: first + len == to,
                    decode_row: false,
                    first,
                    tokens: (first..first + len).map(|p| token(seed, p)).collect(),
                    prompt_end: to,
                };
                let mut out = vec![0.0_f32; served.vocabulary];
                asked_until_answered(served, "a prompt chunk", waits, |served| {
                    let mut views: Vec<&mut [f32]> = if chunk.decides {
                        vec![out.as_mut_slice()]
                    } else {
                        Vec::new()
                    };
                    served.prefill_rows(std::slice::from_ref(&chunk), &mut views)
                });
                if chunk.decides {
                    rows.push(bits(&out));
                }
                first += len;
            }
        };
        let mut decode = |served: &mut ServedModel<_>,
                          waits: &mut TierWaits,
                          rows: &mut Vec<Vec<u32>>,
                          (seat, seed): (u32, u32),
                          from: u64| {
            for position in from..from + STEPS {
                let out = asked_until_answered(served, "a decode step", waits, |served| {
                    served.decode_batched(
                        &[step(seat, token(seed, position), position)],
                        &mut presence,
                        row,
                    )
                });
                rows.push(bits(&out));
            }
        };
        for seat in 1..4_u32 {
            reserve(served, &mut idle, seat, PROMPT + STEPS);
            prompt(served, &mut idle, &mut rows, (seat, seat), 0, PROMPT);
            decode(served, &mut idle, &mut rows, (seat, seat), PROMPT);
            reserve(served, &mut idle, seat, 0);
        }
        let lies_in_store = |served: &ServedModel<crate::plugin::span::NvidiaResidentEngine>,
                             cut: u64| {
            let block = cut as usize / BLOCK;
            // a base at a block's first position keeps nothing of that block: no fill is owed
            !(cut as usize).is_multiple_of(BLOCK)
                && served.seats().store_base().is_some_and(|base| {
                    served.seats().blocks_of(1, block + 1).expect("seat 1")[block] >= base
                })
        };
        for (reuse, &cut) in CUTS.iter().enumerate() {
            // seat 0's prompt gives seat 1 below the card before the second reuse; before the third, seat 0 stays
            // promised while seat 2 writes a prompt afresh, so the idle seat 1 is pushed out below the card again: since
            // the push-out (44aab14f8) a decoding seat's stored blocks are filled back, so seat 1's earlier reuses
            // brought its low blocks back to the card, and seat 0's prompt alone found room beside them
            if reuse >= 1 {
                reserve(served, &mut idle, 0, PROMPT + STEPS);
                prompt(served, &mut idle, &mut rows, (0, 0), 0, PROMPT);
                if reuse == 2 {
                    reserve(served, &mut idle, 2, PROMPT + STEPS);
                    prompt(served, &mut idle, &mut rows, (2, 20), 0, PROMPT);
                    reserve(served, &mut idle, 2, 0);
                }
                reserve(served, &mut idle, 0, 0);
            }
            let seed = 10 + reuse as u32;
            served.truncate_seat(1, cut).expect("the host's cut");
            in_store[reuse] = lies_in_store(served, cut);
            let end = if reuse == 1 { cut + TAIL } else { cut };
            reserve(served, &mut waits[reuse], 1, end + STEPS);
            if reuse == 1 {
                prompt(served, &mut waits[reuse], &mut rows, (1, seed), cut, end);
            }
            decode(served, &mut waits[reuse], &mut rows, (1, seed), end);
            reserve(served, &mut waits[reuse], 1, 0);
        }
        (rows, waits, in_store)
    }

    /// **A dense seat reused at a base inside a spilled block and stepped below what it held answers the rows of a pool
    /// that spilled nothing** (ADR-0069 amendment of 2026-11-25, decision 10: a cut and a fill move bytes and map blocks;
    /// no kernel, order or split changes), over f16 rows. The reference holds every block on the card (1,400
    /// blocks); the streamed run cuts the card to 700 blocks, fewer than the three prompts' 939, over a host store of
    /// 2 GiB, so seats 2 and 3 write only by what the idle seat 1 gives the store, and seat 0 by what every other seat
    /// gives ([`dense_reuse_script`]). Every row of the two runs is equal bit for bit; the first and third reuses' bases
    /// lie inside blocks in the store (the second's starts its block, so no fill is owed), and each waited for its fill
    /// (the job road's `InFlight`, the ordinary `a-transfer-in-flight`), where a pool with nothing below waits for nothing.
    ///
    /// **Mutations caught (run on the card):** the write word left unasked in `card_room` (the engine refuses a row
    /// naming the block the cut voided); the dense arm of `one_budget_state_mapped` left out (the budget counts no ring).
    #[test]
    #[ignore = "a GPU process: opens TENTA_NVIDIA_TP_CARDS' first card (CUDA_DEVICE_ORDER=PCI_BUS_ID) and reads Bielik 7B"]
    fn a_dense_seat_reused_inside_a_spilled_block_answers_the_resident_rows() {
        let Some(ordinals) = served_cards_or_skip(1) else {
            return;
        };
        let driver = crate::driver::Driver::load().expect("the driver");
        let card = driver.open(ordinals[0]).expect("a card");
        let Some(mut resident) = dense_served_model(&card, (1_400, 512, 4), None, None) else {
            return;
        };
        let (reference, waited, _) = dense_reuse_script(&mut resident);
        assert_eq!(
            waited,
            [TierWaits::default(); 3],
            "a pool with nothing below waits for nothing"
        );
        drop(resident);
        let mut served = dense_served_model(&card, (700, 512, 4), Some(2 << 30), None)
            .expect("the file read once");
        assert!(served.seats().store_base().is_some(), "the store taken");
        let (rows, waits, in_store) = dense_reuse_script(&mut served);
        // the rings the streamed seats made are records of `P` beside the blocks
        let rings = StepEngine::streamed_device_bytes(&served.engine);
        assert!(rings > 0, "the streamed seats made their rings");
        assert_eq!(
            StepEngine::one_budget_state_mapped(&served.engine),
            rings,
            "the budget counts the rings"
        );
        assert_eq!(rows.len(), reference.len(), "the rows read");
        for (index, (a, b)) in reference.iter().zip(&rows).enumerate() {
            assert_eq!(a, b, "the rows of answer {index}");
        }
        // the script's placement: the second reuse's base starts its block, the other two lie inside spilled blocks
        assert_eq!(in_store, [true, false, true], "where the reuses' bases lay");
        for reuse in 0..3 {
            assert!(
                !in_store[reuse] || waits[reuse].rises > 0,
                "reuse {reuse} began inside a block in the store and waited for no fill: {:?}",
                waits[reuse]
            );
        }
        eprintln!(
            "{} rows equal; reuses' blocks in the store {in_store:?}, waits {waits:?}",
            rows.len()
        );
    }

    /// **The dense fill-back's script** (a host store, two depths): seat 1 writes a prompt of 3,000 tokens and stays
    /// promised; seat 0 is promised 9,000 and writes its prompt past what the card has left, so its oldest blocks go to the
    /// store; seat 1 is released (its card blocks free); seat 0 decodes 64 rows, every word settling ahead first, as the
    /// served words do. Every deciding and decode row's bits, seat 0's blocks in the store before its decode and after it,
    /// and the blocks the fills committed.
    fn dense_fill_script(
        served: &mut ServedModel<crate::plugin::span::NvidiaResidentEngine>,
    ) -> (Vec<Vec<u32>>, usize, usize, u64) {
        const STEPS: u64 = 64;
        let token = |seed: u32, position: u64| {
            1_000 + ((u64::from(seed) * 7_919 + position * 104_729) % 30_000) as u32
        };
        let bits = |rows: &[f32]| rows.iter().map(|v| v.to_bits()).collect::<Vec<u32>>();
        let row = served.row_bytes();
        let mut rows = Vec::new();
        let mut waits = TierWaits::default();
        let stored = |served: &ServedModel<crate::plugin::span::NvidiaResidentEngine>| {
            let held = served.seats().held(0);
            served.seats().store_base().map_or(0, |base| {
                served
                    .seats()
                    .blocks_of(
                        0,
                        held.div_ceil(crate::engine::CUDA_POOL_BLOCK_POSITIONS as usize),
                    )
                    .expect("seat 0")
                    .iter()
                    .filter(|&&block| block >= base)
                    .count()
            })
        };
        for (seat, length) in [(1_u32, 3_000_u64), (0, 9_000)] {
            let granted = asked_until_answered(served, "a reservation", &mut waits, |served| {
                served.reserve_seat(seat, length + STEPS)
            })
            .granted;
            assert_eq!(granted, 1, "seat {seat} promised");
            let mut first = 0;
            while first < length {
                let len = 256.min(length - first);
                let chunk = PrefillChunkIn {
                    slot: seat,
                    decides: first + len == length,
                    decode_row: false,
                    first,
                    tokens: (first..first + len).map(|p| token(seat, p)).collect(),
                    prompt_end: length,
                };
                let mut out = vec![0.0_f32; served.vocabulary];
                asked_until_answered(served, "a prompt chunk", &mut waits, |served| {
                    let mut views: Vec<&mut [f32]> = if chunk.decides {
                        vec![out.as_mut_slice()]
                    } else {
                        Vec::new()
                    };
                    served.prefill_rows(std::slice::from_ref(&chunk), &mut views)
                });
                if chunk.decides {
                    rows.push(bits(&out));
                }
                first += len;
            }
        }
        let before = stored(served);
        served.release_seat(1).expect("seat 1 released");
        let mut presence = vec![0_u8; 1];
        for position in 9_000..9_000 + STEPS {
            let out = asked_until_answered(served, "a decode step", &mut waits, |served| {
                served.decode_batched(&[step(0, token(0, position), position)], &mut presence, row)
            });
            rows.push(bits(&out));
        }
        let filled = served.seats().shared().spill_jobs.filled;
        (rows, before, stored(served), filled)
    }

    /// **A dense seat filled back from the host store once its neighbour leaves decodes the rows of a pool that stored
    /// nothing** (the fill-back over a host store, 2026-12-09: a fill moves bytes and renames rows; no kernel, order or
    /// split changes): the reference holds every block on the card (1,400 blocks); the streamed run cuts the card to 700,
    /// fewer than the two prompts' 751, over a host store of 2 GiB ([`dense_fill_script`]). Every row of the two runs is
    /// equal bit for bit; seat 0 held blocks in the store after its prompt and fewer after its decode, the fills having
    /// committed blocks.
    ///
    /// **Mutation (by reading, not run):** `settles_ahead` kept to the tier: nothing fills and seat 0 keeps every stored
    /// block, so `after < before` fails.
    #[test]
    #[ignore = "a GPU process: opens TENTA_NVIDIA_TP_CARDS' first card (CUDA_DEVICE_ORDER=PCI_BUS_ID) and reads Bielik 7B"]
    fn a_dense_seat_filled_back_from_the_host_store_answers_the_resident_rows() {
        let Some(ordinals) = served_cards_or_skip(1) else {
            return;
        };
        let driver = crate::driver::Driver::load().expect("the driver");
        let card = driver.open(ordinals[0]).expect("a card");
        let Some(mut resident) = dense_served_model(&card, (1_400, 1_024, 2), None, None) else {
            return;
        };
        let (reference, stored, _, _) = dense_fill_script(&mut resident);
        assert_eq!(stored, 0, "nothing below the resident pool");
        drop(resident);
        let mut served = dense_served_model(&card, (700, 1_024, 2), Some(2 << 30), None)
            .expect("the file read once");
        let (rows, before, after, filled) = dense_fill_script(&mut served);
        assert_eq!(rows.len(), reference.len(), "the rows read");
        for (index, (a, b)) in reference.iter().zip(&rows).enumerate() {
            assert_eq!(a, b, "the rows of answer {index}");
        }
        assert!(before > 0, "seat 0's prompt passed the card");
        assert!(
            after < before && filled > 0,
            "seat 0's stored blocks came back: {before} before, {after} after, {filled} filled"
        );
        eprintln!(
            "{} rows equal; seat 0's blocks in the store {before} before its decode, {after} after; {filled} filled",
            rows.len()
        );
    }

    /// **A dense seat reused inside a block on the key/value disk tier answers the resident rows** (one depth, the GB10:
    /// the dense engine opens the tier as its store by the hybrid's body, `engine::tier_store::open_store_as_the_tier_of`).
    /// The script of [`a_dense_seat_reused_inside_a_spilled_block_answers_the_resident_rows`], the reference every block
    /// on the card (1,400 blocks); the tiered run cuts the card to 700 blocks over a tier of 1 GiB (512 slots of 2 MiB,
    /// no host store), so the idle seats' blocks go to the disk and a reuse below what its seat held asks the shared write
    /// word (`SeatPool::write_ready_before_step`) over the tier's ids. Every row of the two runs is equal bit for bit, the
    /// store is the tier, the tier's sets are in the registered bytes, and a reuse whose base lay inside a tier block
    /// waited for its fill. **The unsealed tier is read in place** (its file mapped, `engine::tier_store::MappedTier`):
    /// the decode rows' whole tier splits are attended over the mapping and skipped by the stage-in, with the resident
    /// rows' bits.
    ///
    /// **Mutations.** Route the dense engine's `one_depth` to `None` in `NvidiaResidentEngine`: the seal opens no tier and
    /// the store is not the tier. Name the slot past a block's tier slot in `kv_stream::in_place_reads`: the rows differ
    /// (answer 51).
    #[test]
    #[ignore = "a GPU process: opens TENTA_NVIDIA_TP_CARDS' first card (CUDA_DEVICE_ORDER=PCI_BUS_ID) and reads Bielik 7B"]
    fn a_dense_seat_reused_inside_a_tier_block_answers_the_resident_rows() {
        if let Some(read) = dense_tier_reuse(false) {
            assert!(
                read > 0,
                "the unsealed tier's decode rows read no block in place"
            );
        }
    }

    /// **A dense seat reused inside a block on a sealed key/value disk tier answers the resident rows**: the script of
    /// [`a_dense_seat_reused_inside_a_tier_block_answers_the_resident_rows`] over `--nvme-seal on`'s tier, whose file
    /// holds ciphertext and lends nothing to map (`KvDisk::file_to_map`): no block is read in place, every tier block
    /// takes the copy road, and every row is the resident run's. The prompt beside three idle seats is the scenario the
    /// room road's wait for the blocks landing holds (`SeatPool::card_room_for`, 69531fbad).
    #[test]
    #[ignore = "a GPU process: opens TENTA_NVIDIA_TP_CARDS' first card (CUDA_DEVICE_ORDER=PCI_BUS_ID) and reads Bielik 7B"]
    fn a_dense_seat_reused_inside_a_sealed_tier_block_answers_the_resident_rows() {
        if let Some(read) = dense_tier_reuse(true) {
            assert_eq!(read, 0, "a sealed tier is never read in place");
        }
    }

    /// The body of the two dense tier tests: the resident reference, then the tiered run over a tier `sealed` or not; the
    /// layer-blocks the tiered run read in place, `None` where the test is skipped.
    fn dense_tier_reuse(sealed: bool) -> Option<u64> {
        let ordinals = served_cards_or_skip(1)?;
        let driver = crate::driver::Driver::load().expect("the driver");
        let card = driver.open(ordinals[0]).expect("a card");
        if !card.info().integrated {
            skipped!("the store is the tier only on a one-memory card");
            return None;
        }
        let mut resident = dense_served_model(&card, (1_400, 512, 4), None, None)?;
        let (reference, _, _) = dense_reuse_script(&mut resident);
        drop(resident);
        let directory = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../evidence/TF-P02-104/raw/gb10-dense-one-depth-tier-20261126/tier");
        std::fs::create_dir_all(&directory).expect("the tier's directory");
        let disk = tenta_pool_runtime::deep_queue::DiskStoreAsk {
            bytes: 1 << 30,
            sealed,
            directory,
        };
        let mut served = dense_served_model(&card, (700, 512, 4), None, Some(&disk))
            .expect("the file read once");
        assert!(
            served.seats.table_mut().store_is_the_tier(),
            "the store is the tier on a one-memory card with no host store"
        );
        assert!(StepEngine::spills_on_its_device(&served.engine));
        let registered = StepEngine::store_registered_bytes(&served.engine);
        assert!(registered > 0, "the tier's sets are registered");
        let before = crate::engine::kv_stream::READ_IN_PLACE_BLOCKS
            .load(std::sync::atomic::Ordering::Relaxed);
        let (rows, waits, in_store) = dense_reuse_script(&mut served);
        let read = crate::engine::kv_stream::READ_IN_PLACE_BLOCKS
            .load(std::sync::atomic::Ordering::Relaxed)
            - before;
        assert_eq!(rows.len(), reference.len(), "the rows read");
        for (index, (a, b)) in reference.iter().zip(&rows).enumerate() {
            assert_eq!(a, b, "the rows of answer {index}");
        }
        for reuse in 0..3 {
            assert!(
                !in_store[reuse] || waits[reuse].rises > 0,
                "reuse {reuse} began inside a tier block and waited for no fill: {:?}",
                waits[reuse]
            );
        }
        // the script reaches the tier: a reuse begins inside a block it holds
        assert!(
            in_store.iter().any(|on_tier| *on_tier),
            "no reuse began inside a tier block"
        );
        eprintln!(
            "{} rows equal over the {} tier; reuses' blocks on the tier {in_store:?}, waits {waits:?}, registered \
             {registered}, layer-blocks read in place {read}",
            rows.len(),
            if sealed { "sealed" } else { "unsealed" }
        );
        Some(read)
    }

    /// **A seat swapped in on a card that spills places its oldest blocks in store slots and answers the resident rows**
    /// (AMD's `map_import_pieces`, the shared `prepare_import_room` and `place_import_lead`): on one card under one budget
    /// with a store of 81 blocks' bytes and a card part of 96 blocks, seat 0 runs a prompt of 1,100 tokens and 20 decode
    /// steps, is parked (group 16) and released; seat 1 runs a prompt of 1,200 tokens and 20 steps and stays live (an idle
    /// seat would give its blocks first, the one spill order); the parked copy comes back into the empty seat 0, promised first, holding on the card no more than the card's
    /// free blocks before it or the keep tail, whichever is more, and the rest in store slots, nothing more of seat 1 spilled
    /// than that share lacked; seat 0 then decodes 20 steps reading its oldest blocks from the store. Every row equals the run on a
    /// pool of 160 blocks with no store, where the copy lands whole on the card.
    #[test]
    #[ignore = "a GPU process: opens TENTA_NVIDIA_TP_CARDS' first card (CUDA_DEVICE_ORDER=PCI_BUS_ID) and reads the 27B"]
    fn a_swap_in_on_a_spilling_card_places_its_lead_in_store_slots_with_the_resident_rows() {
        let block = 2 * 2 * 4 * 16 * 256 * 2; // two attention layers of eight, keys and values of 4 heads of 256, f16
        let granted: u64 = 81 * block + 4_321;
        let Some(ordinals) = served_cards_or_skip(1) else {
            return;
        };
        let driver = crate::driver::Driver::load().expect("the driver");
        let cards = vec![driver.open(ordinals[0]).expect("a card")];
        let budget = Some(4_u64 << 30);
        let token = |seat: u32, position: u64| {
            1_000 + ((u64::from(seat) * 7_919 + position * 104_729) % 30_000) as u32
        };
        let bits = |rows: &[f32]| rows.iter().map(|v| v.to_bits()).collect::<Vec<u32>>();
        let run = |served: &mut ServedModel<crate::plugin::span::NvidiaResidentEngine>,
                   check: bool|
         -> Vec<Vec<u32>> {
            let row = served.row_bytes();
            served
                .set_prefix_store_budget(0, 1 << 30)
                .expect("the park's budget");
            let mut answers = Vec::new();
            let mut presence = vec![0_u8; 1];
            let mut decode = |served: &mut ServedModel<_>, seat: u32, from: u64, count: u64| {
                for position in from..from + count {
                    answers.push(bits(
                        &served
                            .decode_batched(
                                &[step(seat, token(0, position), position)],
                                &mut presence,
                                row,
                            )
                            .expect("a decode step"),
                    ));
                }
            };
            let prompt = |served: &mut ServedModel<_>, seat: u32, length: u64| {
                assert_eq!(
                    served
                        .reserve_seat(seat, length + 40)
                        .expect("asked")
                        .granted,
                    1
                );
                let mut first = 0;
                while first < length {
                    let len = 256.min(length - first);
                    let chunk = PrefillChunkIn {
                        slot: seat,
                        decides: first + len == length,
                        decode_row: false,
                        first,
                        tokens: (first..first + len).map(|p| token(seat, p)).collect(),
                        prompt_end: length,
                    };
                    let mut out = vec![0.0_f32; served.vocabulary];
                    let mut views: Vec<&mut [f32]> = if chunk.decides {
                        vec![out.as_mut_slice()]
                    } else {
                        Vec::new()
                    };
                    served.prefill_rows(&[chunk], &mut views).expect("a chunk");
                    first += len;
                }
            };
            prompt(served, 0, 1_100);
            decode(served, 0, 1_100, 20);
            assert_eq!(served.park_prefix(0, 1_120, 11), Ok(true), "seat 0 parked");
            served.release_seat(0).expect("released");
            prompt(served, 1, 1_200);
            decode(served, 1, 1_200, 20);
            let (free, keep) = (served.seats().free_blocks(), served.seats().spill_keep());
            let split = |served: &ServedModel<crate::plugin::span::NvidiaResidentEngine>,
                         seat: usize| {
                let held = served.seats().held_blocks(seat);
                let blocks = served.seats().blocks_of(seat, held).expect("blocks");
                let base = served.seats().store_base().unwrap_or(u32::MAX);
                let stored = blocks.iter().filter(|id| **id >= base).count();
                (held - stored, stored)
            };
            let before = split(served, 1);
            assert_eq!(
                served.reserve_seat(0, 1_160).expect("asked").granted,
                1,
                "the swap-in promised first"
            );
            assert_eq!(served.unpark_prefix(0, 11), Ok(1_120), "the copy back");
            let (card, stored) = split(served, 0);
            let after = split(served, 1);
            eprintln!(
                "swap-in seat 0: card={card} stored={stored} (free before {free}, keep {keep}); seat 1 card {} -> {}",
                before.0, after.0
            );
            if check {
                assert!(stored > 0, "the lead in store slots");
                assert!(
                    card <= free.max(keep),
                    "the card holds the share alone: {card} past {free} free and keep {keep}"
                );
                assert!(
                    before.0 - after.0 <= keep.saturating_sub(free),
                    "seat 1 spilled no more than the keep tail lacked"
                );
            } else {
                assert_eq!(stored, 0, "the copy whole on the card");
            }
            decode(served, 0, 1_120, 20);
            answers
        };
        let mut resident = served_model(&cards, (160, 80), budget, None, 2);
        let resident = run(&mut resident, false);
        let mut served = served_model(&cards, (96, 80), budget, Some(granted), 2);
        let streamed = run(&mut served, true);
        assert_eq!(resident.len(), streamed.len());
        for (index, (a, b)) in resident.iter().zip(&streamed).enumerate() {
            assert_eq!(a, b, "the rows of answer {index}");
        }
        eprintln!(
            "{} answers equal: a swap-in placed its lead in store slots",
            streamed.len()
        );
    }

    /// **NVIDIA's pool device view maps, answers and gives back an extent on the card as the road's calls do** (ADR-0069
    /// step 2b-1, unrun until the card is back): on one card under one budget with a store, extent 1 of every pool maps
    /// (`Mapped`), again maps nothing (`WasMapped`), the context waits (`quiesce`), the extent goes back (`true`) and the
    /// extent holding the scratch block is never given back (refused by name); the geometry names one arena a pool side and the
    /// caps the one card's; the store's first chunk registers through `map_host_extent`.
    #[test]
    #[ignore = "a GPU process: opens TENTA_NVIDIA_TP_CARDS' first card (CUDA_DEVICE_ORDER=PCI_BUS_ID) and reads the 27B"]
    fn the_pool_device_view_maps_and_gives_back_an_extent_on_the_card() {
        use tenta_pool_runtime::{ComputeOrder, InFlight, MapOutcome, PoolArena};
        let block = 2 * 2 * 4 * 16 * 256 * 2; // two attention layers of eight, keys and values of 4 heads of 256, f16
        let Some(ordinals) = served_cards_or_skip(1) else {
            return;
        };
        let driver = crate::driver::Driver::load().expect("the driver");
        let cards = vec![driver.open(ordinals[0]).expect("a card")];
        let mut served = served_model(
            &cards,
            (1_700, 1_024),
            Some(4_u64 << 30),
            Some(1_650 * block + 4_321),
            2,
        );
        let crate::plugin::span::NvidiaResidentEngine::Card(engine) = &mut served.engine else {
            unreachable!("one card");
        };
        let mut device = engine.pool_device(InFlight::default());
        let caps = device.caps();
        assert!(caps.extents && caps.host_extents && caps.zeroed_at_map && caps.copy_queue);
        assert_eq!(
            caps.spill_road,
            Some(tenta_pool_runtime::SpillRoad::CopyQueueJobs),
            "a store's spills are jobs on the card's copy queue"
        );
        let geometry = device.geometry();
        assert_eq!(geometry.len(), 4, "two attention layers, keys and values");
        let scratch = geometry[0].scratch_block.expect("a scratch block");
        let extent_blocks = (geometry[0].extent_bytes / geometry[0].block_bytes) as u32;
        // the extent below the scratch block's, past every block a seat holds after the seal
        let top = scratch / extent_blocks - 1;
        assert_eq!(device.map_extent(top).expect("a map"), MapOutcome::Mapped);
        assert_eq!(
            device.map_extent(top).expect("a map"),
            MapOutcome::WasMapped
        );
        device.quiesce().expect("the context waited");
        assert!(device.unmap_extent(top).expect("an unmap"));
        assert!(
            matches!(
                device.unmap_extent(scratch / extent_blocks),
                Err(NvidiaRefusal::InvalidCall(_))
            ),
            "the scratch extent is refused by name"
        );
        // store extents count from the store's first id: extent zero is its first chunk, registered with the store at start
        assert!(!device.map_host_extent(0).expect("the store's first chunk"));
        assert!(device.free_now() > 0);
    }

    /// **A hybrid E4M3 pool whose scratch block lies across an extent's edge, or wholly in the extent below the one its
    /// index names, gives back only what its device unmaps** (the crate's extents of the scratch block's bytes over the
    /// device's extents of whole granules): the 27B's first eight layers in E4M3 (blocks of 16,640 bytes, extents of 6 MiB
    /// and 378 blocks) under one byte budget, on a card of 3,024 blocks (the scratch block across the edge of extent 8) and
    /// of 4,158 (wholly in extent 10, its index naming 11). Every extent the card's blocks need is backed, then the tail is
    /// given back with no seat held (`trim_shared_tail`): no unmap the device refuses is asked (the trim answers),
    /// every extent below the scratch block's is given (7 and 10 of four arenas), the account gives back exactly the bytes
    /// the pools unmapped, the scratch block's bytes stay mapped in every pool, and backed again, every block the table
    /// may hand out lies in mapped bytes. **Mutation.** The
    /// device's geometry names no scratch block: the cut asks for its extents, the device refuses by name, and this fails.
    #[test]
    #[ignore = "a GPU process: opens TENTA_NVIDIA_TP_CARDS' first card (CUDA_DEVICE_ORDER=PCI_BUS_ID) and reads the 27B"]
    fn a_hybrid_e4m3_pool_gives_back_only_what_its_device_unmaps_around_the_scratch_block() {
        use crate::engine::pool_device::PoolEngine;
        use crate::plugin::span::NvidiaResidentEngine;
        let Some(ordinals) = served_cards_or_skip(1) else {
            return;
        };
        let driver = crate::driver::Driver::load().expect("the driver");
        let card = driver.open(ordinals[0]).expect("a card");
        let path: std::path::PathBuf = std::env::var_os("TENTA_NVIDIA_TP_MODEL").map_or_else(
            || tenta_test_models::path("bench/qwen38-27b-mxfp4-w4a4.gguf").into(),
            std::path::PathBuf::from,
        );
        let shape = Engine::shape_of(&crate::loader::GgufFile::open(&path).expect("model"))
            .expect("a hybrid shape");
        let block = crate::emitter::kernels::kv_e4m3::block_bytes(4, 16, 256) as usize;
        // the extents given back with no seat held: every one below the scratch block's
        for (blocks, edge, given) in [
            (3_024_usize, "across the edge of extent 8", 7_u64),
            (4_158, "wholly in extent 10", 10),
        ] {
            let limits = EngineLimits {
                seats: 2,
                pool_blocks: blocks,
                // two seats' windows hold the card's blocks
                max_blocks: 2_080,
                max_rows: 256,
                verify_lanes: 0,
                state_pages: 0,
                attention_accumulate: None,
            };
            let mut file = crate::loader::GgufFile::open(&path).expect("model");
            let engine = Engine::from_source_in_kv_budget(
                &card,
                &shape,
                &mut crate::engine::GgufSource(&mut file),
                limits,
                Some(8),
                crate::emitter::kernels::recurrence::StateFormat::F32,
                true,
                true,
            )
            .expect("engine");
            let (mut served, _) = crate::plugin::span::served_for_seal(
                NvidiaResidentEngine::Card(Box::new(engine)),
                &shape,
                (
                    &limits,
                    (crate::plugin::placement::NVIDIA_PROMPT_PASS, None),
                ),
                Some(4_u64 << 30),
                None,
                None,
                None,
            )
            .expect("a sealed model");
            let mapped = |served: &ServedModel<NvidiaResidentEngine>| {
                let NvidiaResidentEngine::Card(engine) = &served.engine else {
                    unreachable!("one card");
                };
                assert_eq!(engine.pool_block_size(), block, "an E4M3 block");
                (
                    engine.pool_mapped_bytes() as u64,
                    served.account().expect("an account").own_mapped(),
                )
            };
            served.back_for_step(blocks).expect("backed");
            let extents = served.seats.shared().extents.expect("extents");
            assert_eq!(
                (extents.extent_blocks, extents.backed),
                (378, extents.extents_for(blocks)),
                "{edge}: every extent of 378 blocks the card's blocks need backed"
            );
            let before = mapped(&served);
            served
                .trim_shared_tail()
                .expect("no unmap the device refuses is asked");
            let after = mapped(&served);
            assert_eq!(
                before.0 - after.0,
                given * 4 * (6 << 20),
                "{edge}: {given} extents of four arenas given back"
            );
            assert_eq!(
                before.0 - after.0,
                before.1 - after.1,
                "{edge}: the account gives back what the pools unmapped"
            );
            // backed again, every block the table may hand out lies in mapped bytes
            served.back_for_step(blocks).expect("backed again");
            let extents = served.seats.shared().extents.expect("extents");
            let limit = extents.limit(extents.backed);
            assert_eq!(limit, blocks, "{edge}: the card's blocks backed again");
            let NvidiaResidentEngine::Card(engine) = &served.engine else {
                unreachable!("one card");
            };
            for pool in engine.pool_maps() {
                assert!(
                    pool.is_mapped(blocks * block, block),
                    "{edge}: the scratch block stays mapped"
                );
                assert!(
                    pool.is_mapped(0, limit * block),
                    "{edge}: the table's {limit} blocks lie in mapped bytes"
                );
            }
            eprintln!(
                "{blocks} blocks ({edge}): {} of {} bytes given back, {} extents backed again, limit {limit}",
                before.0 - after.0,
                before.0,
                extents.backed
            );
        }
    }

    /// **An acquire whose page the budget's free bytes lack takes it from blocks a release freed under live seats'**: on one
    /// card, four seat ids under one byte budget of what the account holds just before the fourth id's acquire (three seats'
    /// 4,112 positions over the pool map's four 256-block extents, their three pages, the granules' slack; read on a budget
    /// with room) and half the fourth page's map, so the page fits only where an extent goes back. Seat 1 pinned (a pin
    /// holds spills and parks back, not a compaction) and its 4,096 positions published, seats 0 and 2 are released: seat
    /// 1's 257 blocks need two extents, the scratch block's top extent stays mapped wherever it sits (the cut's contract),
    /// so a fourth id's acquire moves seat 1's blocks above the second extent down onto the freed ones, gives the third
    /// extent back and maps its page from it, at that word. Seat
    /// 1's decode after its blocks moved answers the rows of the same words on a budget with room (nothing moved there), and
    /// the handle published over its blocks before they moved attaches into the new seat and answers seat 1's rows step for
    /// step. With no seat released the blocks in use alone pass the limit the page leaves: nothing moves and the acquire
    /// answers the state pool exhausted with the device's record `records-short bytes=<N> need=state`.
    /// **Mutations run:** no compaction (the acquire answers exhausted), the pin made a guard again (the same).
    #[test]
    #[ignore = "a GPU process: opens TENTA_NVIDIA_TP_CARDS' first card (CUDA_DEVICE_ORDER=PCI_BUS_ID) and reads the 27B"]
    fn an_acquire_takes_its_page_from_blocks_a_release_freed_under_live_seats() {
        let Some(ordinals) = served_cards_or_skip(1) else {
            return;
        };
        let driver = crate::driver::Driver::load().expect("the driver");
        let cards = [driver.open(ordinals[0]).expect("a card")];
        let roomy = 4_u64 << 30;
        let geometry = (840, 260);
        let run = |budget: u64, release: bool| {
            let mut served = served_model(&cards, geometry, Some(budget), None, 4);
            for id in 0..3 {
                assert_eq!(served.acquire_seat().expect("a seat").seat, id);
            }
            let mut rows = served_rounds_on(&mut served, Some(3), 4_012);
            served
                .set_snapshot_budget(0, 1 << 30)
                .expect("a snapshot budget");
            assert_eq!(served.publish_prefix(&share_of(1, 7, 4_096, 5)), Ok(1));
            if release {
                served.release_seat(0).expect("seat 0 released");
                served.release_seat(2).expect("seat 2 released");
            }
            served.pin_seat(1, true).expect("pinned");
            let extent = served.seats().held_extent();
            let in_use = served.seats().held_anywhere() + served.seats().promised_unheld();
            // the fourth id maps a page of its own: an acquired seat keeps its page across a release
            let page = served.engine().next_state_page_map_bytes();
            assert!(page > 0, "the fourth id's acquire maps a state page");
            let short_of_page = served.account().expect("an account").own_mapped() + page / 2;
            crate::plugin::reason::set_current(0x5eed);
            let acquired = served.acquire_seat().expect("an answer");
            let record = crate::plugin::reason::last(0x5eed);
            crate::plugin::reason::forget_current();
            let moved_to = served.seats().held_extent();
            println!(
                "budget={budget} extent={extent} in_use={in_use} moved_to={moved_to} page={page} short_of_page={short_of_page} acquired={} record={:?}",
                acquired.seat,
                record.text()
            );
            if acquired.exhausted != SeatAcquireRepr::EXHAUSTED_NONE {
                return (
                    acquired,
                    extent,
                    in_use,
                    moved_to,
                    record,
                    rows,
                    short_of_page,
                );
            }
            // the handle's blocks moved: it attaches into the new seat, which then answers seat 1's rows step for step
            assert_eq!(served.attach_prefix(&share_of(3, 7, 4_096, 5)), Ok(4_096));
            assert_eq!(served.reserve_seat(3, 4_112).expect("asked").granted, 1);
            let row = served.row_bytes();
            let mut presence = vec![0_u8; 1];
            for position in 4_096..4_112 {
                let token = 1_000 + ((7_919 + position * 104_729) % 30_000) as u32;
                let mut bits = |seat: u32, served: &mut ServedModel<_>| -> Vec<u32> {
                    served
                        .decode_batched(&[step(seat, token, position)], &mut presence, row)
                        .expect("a decode step")
                        .iter()
                        .map(|value| value.to_bits())
                        .collect()
                };
                let live = bits(1, &mut served);
                let attached = bits(3, &mut served);
                assert_eq!(
                    live, attached,
                    "position {position}: the attached handle answers seat 1's row"
                );
                rows.push(live);
            }
            (
                acquired,
                extent,
                in_use,
                moved_to,
                record,
                rows,
                short_of_page,
            )
        };
        let (with_room, _, _, unmoved, _, resident, tight) = run(roomy, true);
        assert_eq!(
            with_room.seat, 3,
            "a budget with room takes the page at once"
        );
        let (acquired, extent, in_use, moved_to, _, moved, _) = run(tight, true);
        assert_eq!(
            (acquired.seat, acquired.exhausted),
            (3, SeatAcquireRepr::EXHAUSTED_NONE),
            "the freed blocks are the page's room at this word, the pinned seat's blocks moving"
        );
        assert!(
            moved_to < extent && moved_to >= in_use && unmoved == extent,
            "the blocks moved down, never below those in use: {extent} -> {moved_to} (in use {in_use})"
        );
        assert_eq!(resident.len(), moved.len());
        for (index, (a, b)) in resident.iter().zip(&moved).enumerate() {
            assert_eq!(a, b, "row {index}: seat 1's rows after its blocks moved");
        }
        let (short, extent, _, unmoved, record, _, _) = run(tight, false);
        assert_eq!(
            (short.seat, short.exhausted),
            (
                SeatAcquireRepr::NO_SEAT,
                SeatAcquireRepr::EXHAUSTED_STATE_PAGES
            ),
            "with no seat released the blocks in use pass the limit the page leaves"
        );
        assert_eq!(unmoved, extent, "nothing moved for room no move can give");
        assert!(
            record
                .text()
                .is_some_and(|text| text.starts_with("records-short bytes=")
                    && text.ends_with(" need=state")),
            "the device's record names the state page's want: {:?}",
            record.text()
        );
    }

    /// **A compaction the card refuses beside a second model fences the device, never a `BUSY`** (ADR-0069 4b-1N: a
    /// compaction's copies go through the shared cut, `Engine::move_pool_blocks`, whose failure with moves is torn,
    /// `DeviceErrors::torn`): two models on one card, each the 27B's first eight layers, one `P` on the card and model A's
    /// account capped (ABI 52); model A's seat 0 released under seats 1 and 2, and on a card another workspace shares the
    /// release gives the backed tail back on the shared cut (`trim_shared_tail`), moving their blocks down. With every copy
    /// the card makes refused (`pool_device::REFUSE_COPIES`, the test seam of the card's copy, no variable), the release
    /// answers the device-lost class, never `BUSY`. The cut renames the table before its copies by contract
    /// (`SeatPool::relocate_and_cut`: a failure inside a cut with moves is torn, `DeviceErrors::torn`), so the fence is what
    /// protects the table, and the fence is the host's: the served model keeps none, and the adapter fences itself on the
    /// device-lost class of any word (`tenta-device`'s `fenced_if_uncertain`; held for a step word by
    /// `plugin::tests::device_loss::the_only_device_lost_fences_everything_as_before`), so no later word runs over blocks
    /// whose bytes never moved. With the seam lifted, the same release on a fresh pair moves the blocks down and a fourth
    /// id's acquire takes its page.
    /// **Mutation run:** the cut's refusal answered as an ordinary `BUSY` (`PoolShort`): this fails.
    #[test]
    #[ignore = "a GPU process: opens TENTA_NVIDIA_TP_CARDS' first card (CUDA_DEVICE_ORDER=PCI_BUS_ID) and reads the 27B"]
    fn a_compaction_the_card_refuses_beside_a_second_model_fences_the_device() {
        use tenta_device::plugin::refusal::RefusalClass;
        let Some(ordinals) = served_cards_or_skip(1) else {
            return;
        };
        let driver = crate::driver::Driver::load().expect("the driver");
        let cards = [driver.open(ordinals[0]).expect("a card")];
        let roomy = 4_u64 << 30;
        let geometry = (840, 260);
        let (block, three_pages, slack) = {
            let mut probe = served_model(&cards, geometry, Some(roomy), None, 4);
            for _ in 0..3 {
                probe.acquire_seat().expect("a seat");
            }
            (
                probe.seats().block_bytes(),
                probe.engine().one_budget_state_mapped(),
                probe.engine().one_budget_fixed_slack(),
            )
        };
        let tight = three_pages + 772 * block + slack;
        let run = |refused: bool| {
            // model B first, beside which model A is cut and compacted: one P on the card, model A's account capped
            let mut beside = served_model(&cards, geometry, Some(roomy), None, 4);
            assert_eq!(beside.acquire_seat().expect("a seat").seat, 0);
            let mut served =
                served_model_capped(&cards, geometry, Some(roomy), None, 4, Some(tight), None);
            for id in 0..3 {
                assert_eq!(served.acquire_seat().expect("a seat").seat, id);
            }
            let _ = served_rounds_on(&mut served, Some(3), 4_012);
            let extent = served.seats().held_extent();
            crate::engine::pool_device::REFUSE_COPIES.with(|refuse| refuse.set(refused));
            let released = served.release_seat(0);
            crate::engine::pool_device::REFUSE_COPIES.with(|refuse| refuse.set(false));
            let stood = served.seats().held_extent();
            let acquired = served
                .acquire_seat()
                .map(|answer| (answer.seat, answer.exhausted));
            let answer = (released, acquired, extent, stood);
            drop(served);
            drop(beside);
            answer
        };
        let (released, acquired, extent, moved_to) = run(false);
        released.expect("seat 0 released, the tail given back");
        assert!(
            moved_to < extent,
            "the release's cut moved the blocks down: {extent} -> {moved_to}"
        );
        assert_eq!(
            acquired,
            Ok((3, SeatAcquireRepr::EXHAUSTED_NONE)),
            "the fourth id takes its page"
        );
        let (refused, _, _, _) = run(true);
        let refusal = refused.expect_err("a refused copy is the word's refusal");
        assert_eq!(
            refusal.refusal_class(),
            RefusalClass::DeviceLost,
            "a torn cut answers the class the host fences on: {refusal}"
        );
    }

    /// **A seat of a served model under one byte budget spills its oldest blocks into the granted host store and answers
    /// the resident rows, through the plugin words** (plan roles `pool-accounting` and `kv-host-store`, ABI 50; the ring
    /// design note's section 17): the plan of both roles is honoured, the one budget echoed and the store echoed with the
    /// seal's take; on one card (the pool the one-budget maps
    /// under `P`), on a pair and on four cards (a fixed pool), two seats' prompts of 1,100 tokens in batched prefill chunks
    /// and their decode to 1,200 positions over 96 card blocks and a store of 80 blocks' bytes, so the second prompt spills
    /// at its chunks' top-ups and both seats at their decode's; every row the words answer equals the run with every
    /// block on the card; `get_seat_capacity`'s `pool_blocks` is the card's blocks and the store's slots; the working-set
    /// word's `host_held_bytes` is the store the engine registers. **Mutation.** Leave the store off the seat pool, keep the
    /// one-budget refusal, or price the store by the card: this fails.
    #[test]
    #[ignore = "a GPU process: opens TENTA_NVIDIA_TP_CARDS (2, 4, 5, 6; CUDA_DEVICE_ORDER=PCI_BUS_ID) and reads the 27B"]
    fn a_one_budget_seat_spills_into_the_host_store_through_the_serving_words() {
        use crate::plugin::precision::{effective, kv_host_store, one_budget, resolve};
        use tenta_device::plugin::repr::{PrecisionRoleRepr as Role, precision_role as role};
        let block = 2 * 2 * 4 * 16 * 256 * 2; // two attention layers of eight, keys and values of 4 heads of 256, f16
        let granted: u64 = 81 * block + 4_321;
        let plan = [
            Role::request(
                role::POOL_ACCOUNTING,
                Role::REQUIRED,
                Role::NATIVE,
                [1, 0, 0, 0],
            ),
            Role::request(
                role::KV_HOST_STORE,
                Role::REQUIRED,
                Role::NATIVE,
                [granted, 0, 0, 0],
            ),
        ];
        let (_, answers) = resolve(
            &plan,
            true,
            crate::plugin::precision::ActivationChoice::Fixed,
        )
        .expect("both roles honoured");
        assert!(answers.iter().all(Role::honoured));
        assert!(one_budget(&plan) && kv_host_store(&plan) == Some(granted));
        let echo = |taken| {
            effective(
                crate::emitter::kernels::recurrence::StateFormat::F32,
                false,
                0,
                false,
                (true, Some(taken), None),
                None,
                None,
                None,
                None,
                crate::plugin::precision::PromptPassAnswer {
                    pass: crate::plugin::placement::NVIDIA_PROMPT_PASS,
                    reuse_grid: 0,
                    offered: 0,
                },
            )
        };
        let named = |taken, which| {
            echo(taken)
                .into_iter()
                .find(|entry: &Role| entry.role == which)
                .expect("a row")
        };
        assert_eq!(
            (
                named(granted, role::POOL_ACCOUNTING).requirement,
                named(granted, role::POOL_ACCOUNTING).parameters[0]
            ),
            (Role::REQUIRED, 1)
        );
        let Some(ordinals) = served_cards_or_skip(1) else {
            return;
        };
        let driver = crate::driver::Driver::load().expect("the driver");
        for ranks in ranks_held(&[1, 2, 4], &ordinals) {
            let cards: Vec<_> = ordinals[..ranks]
                .iter()
                .map(|&o| driver.open(o).expect("a card"))
                .collect();
            let budget = (ranks == 1).then_some(4_u64 << 30);
            let (resident, _) = served_rounds(&cards, (160, 80), budget, None);
            let (streamed, served) = served_rounds(&cards, (96, 80), budget, Some(granted));
            let slots = 80;
            let policy = WorkspacePolicyRepr {
                struct_size: std::mem::size_of::<WorkspacePolicyRepr>(),
                pool_kind: if budget.is_some() {
                    WorkspacePolicyRepr::POOL_ONE_BUDGET
                } else {
                    WorkspacePolicyRepr::POOL_POSITIONS
                },
                pool_reserved: 0,
                pool_value: budget.unwrap_or(96 * 16),
                weights_on_card_kind: 0,
                weights_on_card_value: 0,
                kv_in_host: 0,
                seats: 2,
                seats_reserved: 0,
                selected_context: 80 * 16,
                prefill_chunk_tokens: 256,
            };
            let (capacity, _) = served.seat_capacity(0, &policy).expect("figures");
            assert_eq!(
                capacity.pool_blocks,
                96 + slots as u64,
                "{ranks} card(s): card and store in one figure"
            );
            assert!(
                served.seats().store_free() < slots,
                "{ranks} card(s): seats spilled into the store"
            );
            for (index, (a, b)) in resident.iter().zip(&streamed).enumerate() {
                assert_eq!(a, b, "{ranks} card(s): the rows of answer {index}");
            }
            let registered = match served.engine() {
                crate::plugin::span::NvidiaResidentEngine::Card(engine) => {
                    engine.streamed_host_capacity()
                }
                crate::plugin::span::NvidiaResidentEngine::Group(group) => {
                    group.sharded().streamed_host_capacity()
                }
                _ => unreachable!("built above"),
            };
            // the seal's take is the registered bytes (`assert_take_is_registered`), a grant that is no whole block under
            // them, and the effective plan echoes it
            assert!(
                registered < granted,
                "{ranks} card(s): the take is under the grant"
            );
            assert_eq!(
                (
                    named(registered, role::KV_HOST_STORE).requirement,
                    named(registered, role::KV_HOST_STORE).parameters[0]
                ),
                (Role::REQUIRED, registered),
                "{ranks} card(s): the effective plan echoes the take"
            );
            let info = cards[0].info();
            let shape = Engine::shape_of(
                &crate::loader::GgufFile::open(
                    std::env::var_os("TENTA_NVIDIA_TP_MODEL").map_or_else(
                        || tenta_test_models::path("bench/qwen38-27b-mxfp4-w4a4.gguf").into(),
                        std::path::PathBuf::from,
                    ),
                )
                .expect("model"),
            )
            .expect("shape");
            let cut_shape =
                crate::plugin::shape_repr_of(&crate::engine::EngineShape { layers: 8, ..shape });
            let cut = crate::plugin::planned_streamed_cut(
                &cut_shape,
                granted,
                (2, 80 * 16, 256),
                None,
                (info.total_memory, info.compute_capability),
                false,
                None,
            )
            .expect("a cut");
            let held = crate::plugin::working_set_in_mode(
                tenta_cache::one_budget::PoolMode::OneBudget,
                &cut_shape,
                (2, 80 * 16, 256),
                4,
                None,
                Some(info.total_memory),
                Some(info.compute_capability),
                Some(cut),
                info.integrated,
            )
            .expect("a working set")
            .host_held_bytes;
            // beside the store the host holds the ids' block tables and the engine's page-locked buffers: the host part
            // of the same word with no store
            let beside = crate::plugin::working_set_in_mode(
                tenta_cache::one_budget::PoolMode::OneBudget,
                &cut_shape,
                (2, 80 * 16, 256),
                4,
                None,
                Some(info.total_memory),
                Some(info.compute_capability),
                None,
                info.integrated,
            )
            .expect("a working set")
            .host_held_bytes;
            assert_eq!(
                registered + beside,
                held,
                "{ranks} card(s): host_held_bytes is the store the engine registers and the host part beside it"
            );
            assert!(registered <= granted);
            let spilled = slots - served.seats().store_free();
            // the store's chunks go back once no seat holds a slot in them: what is left registered is the spare block
            let mut served = served;
            for seat in 0..2 {
                served.release_seat(seat).expect("released");
            }
            let left = match served.engine() {
                crate::plugin::span::NvidiaResidentEngine::Card(engine) => {
                    engine.streamed_host_bytes()
                }
                crate::plugin::span::NvidiaResidentEngine::Group(group) => {
                    group.sharded().streamed_host_bytes()
                }
                _ => unreachable!("built above"),
            };
            assert!(
                left < held / 8,
                "{ranks} card(s): {left} host bytes left registered after the seats went"
            );
            eprintln!(
                "{ranks} card(s): {} answers equal, {spilled} of {slots} store slots spilled into, {held} host bytes for \
                 {granted} granted, {left} left registered after the seats went",
                streamed.len()
            );
        }
    }

    /// **Two lanes on the 27B hybrid engine, on the card**: two seats' runs verified in one pass answer, bit for bit,
    /// the ordinary single steps of the same tokens on reference seats with the same prompts; a third seat's run is
    /// refused `BUSY` while both lanes are held and verifies once a commit frees one; after the commit a seat continues
    /// bit for bit as one that stepped only the kept tokens. An engine of no lane allocates none and refuses the word
    /// `UNSUPPORTED` by name. The first `TENTA_NVIDIA_VERIFY_LAYERS` (8) layers of `TENTA_NVIDIA_TP_MODEL` (the bench's
    /// Qwen 3.8 27B MXFP4) on card 0 of the process (pin it with `CUDA_VISIBLE_DEVICES`).
    /// **A prefill chunk's class is the word's mark (ABI 65), not its width**: on the first eight layers of the 27B, after
    /// the same 256-token prompt, a one-token deciding chunk marked `decode_row` answers the decode word's row
    /// (`decode_batched`) and the same chunk unmarked the prompt word's (a pass of 257 rows' last row), the two different
    /// (the prompt and decode delta rules); a call of a marked row beside a 48-token prompt chunk answers each as its own
    /// word does; and an unmarked chunk starting off a group origin is refused by name, before anything moves.
    #[test]
    #[ignore = "a GPU process: opens card 0 of CUDA_VISIBLE_DEVICES and reads the Qwen 3.8 27B file"]
    fn a_prefill_chunks_mark_decides_its_class_on_the_27b() {
        let path = std::env::var_os("TENTA_NVIDIA_TP_MODEL").map_or_else(
            || tenta_test_models::path("bench/qwen38-27b-mxfp4-w4a4.gguf").into(),
            std::path::PathBuf::from,
        );
        let card = crate::driver::Driver::load()
            .expect("the driver")
            .open(0)
            .expect("a card");
        let mut file = crate::loader::GgufFile::open(&path).expect("the model file");
        let shape = Engine::shape_of(&file).expect("a hybrid shape");
        let limits = EngineLimits {
            seats: 7,
            pool_blocks: 7 * 24,
            max_blocks: 24,
            max_rows: 320,
            verify_lanes: 0,
            state_pages: 0,
            attention_accumulate: None,
        };
        let engine = Engine::from_gguf(&card, &mut file, limits, Some(8)).expect("the engine");
        let mut served = ServedModel::new(engine, &shape, &limits).expect("served");
        let token = |position: u64| 1_000 + ((position * 104_729) % 30_000) as u32;
        let bits = |rows: &[f32]| rows.iter().map(|v| v.to_bits()).collect::<Vec<u32>>();
        let chunk = |slot: u32, first: u64, len: u64, decode_row: bool| PrefillChunkIn {
            slot,
            decides: true,
            decode_row,
            first,
            tokens: (first..first + len).map(token).collect(),
            prompt_end: first + len,
        };
        let vocabulary = served.vocabulary;
        let row = served.row_bytes();
        let prefill = |served: &mut ServedModel<Engine>, chunks: &[PrefillChunkIn]| {
            let mut rows = vec![vec![0.0_f32; vocabulary]; chunks.len()];
            let mut views: Vec<&mut [f32]> = rows.iter_mut().map(Vec::as_mut_slice).collect();
            served.prefill_rows(chunks, &mut views).map(|_| ())?;
            Ok::<_, NvidiaRefusal>(rows.iter().map(|r| bits(r)).collect::<Vec<_>>())
        };
        for slot in [0, 1, 2, 3, 4, 6] {
            prefill(&mut served, &[chunk(slot, 0, 256, false)]).expect("a prompt");
        }
        // the decode word's row and the prompt word's row of the same token
        let decoded = bits(
            &served
                .decode_batched(&[step(0, token(256), 256)], &mut [0], row)
                .expect("a decode step"),
        );
        let prompted =
            prefill(&mut served, &[chunk(5, 0, 257, false)]).expect("a prompt")[0].clone();
        assert_ne!(
            decoded, prompted,
            "the decode and prompt rules answered alike"
        );
        // a marked chunk alone, and an unmarked one alone
        let marked = prefill(&mut served, &[chunk(1, 256, 1, true)]).expect("a marked row");
        assert_eq!(
            marked[0], decoded,
            "a marked one-token chunk is not the decode word's row"
        );
        let unmarked = prefill(&mut served, &[chunk(2, 256, 1, false)]).expect("an unmarked row");
        assert_eq!(
            unmarked[0], prompted,
            "an unmarked one-token chunk is not the prompt word's row"
        );
        // a marked row beside a 48-token prompt chunk, in one call
        let both = prefill(
            &mut served,
            &[chunk(3, 256, 1, true), chunk(4, 256, 48, false)],
        )
        .expect("a mixed call");
        assert_eq!(both[0], decoded, "a marked row beside a prompt chunk");
        let alone = prefill(&mut served, &[chunk(6, 256, 48, false)]).expect("a prompt chunk");
        assert_eq!(both[1], alone[0], "a prompt chunk beside a marked row");
        // an unmarked chunk off a group origin is refused by name (seat 1 stands at 257)
        let refused = prefill(&mut served, &[chunk(1, 257, 1, false)]).expect_err("off the grid");
        assert!(
            matches!(refused, NvidiaRefusal::InvalidCall(why) if why.starts_with("group-origin")),
            "{refused:?}"
        );
        // and the marked one there is a decode row
        prefill(&mut served, &[chunk(1, 257, 1, true)]).expect("a decode row off the grid");
    }

    #[test]
    #[ignore = "a GPU process: opens card 0 of CUDA_VISIBLE_DEVICES and reads the Qwen 3.8 27B file"]
    fn two_verify_lanes_on_the_27b_answer_the_ordinary_steps_and_a_third_run_is_busy() {
        let path = std::env::var_os("TENTA_NVIDIA_TP_MODEL").map_or_else(
            || tenta_test_models::path("bench/qwen38-27b-mxfp4-w4a4.gguf").into(),
            std::path::PathBuf::from,
        );
        let layers = std::env::var("TENTA_NVIDIA_VERIFY_LAYERS")
            .ok()
            .and_then(|text| text.parse().ok())
            .unwrap_or(8);
        let card = crate::driver::Driver::load()
            .expect("the driver")
            .open(0)
            .expect("a card");
        let open = |verify_lanes: usize| {
            let mut file = crate::loader::GgufFile::open(&path).expect("the model file");
            let shape = Engine::shape_of(&file).expect("a hybrid shape");
            let limits = EngineLimits {
                seats: 7,
                pool_blocks: 7 * 8,
                max_blocks: 8,
                max_rows: 64,
                verify_lanes,
                state_pages: 0,
                attention_accumulate: None,
            };
            let engine =
                Engine::from_gguf(&card, &mut file, limits, Some(layers)).expect("the engine");
            ServedModel::new(engine, &shape, &limits).expect("served")
        };
        let bits = |rows: &[f32]| rows.iter().map(|v| v.to_bits()).collect::<Vec<u32>>();
        let prompt = |i: usize, n: usize| -> Vec<u32> {
            (0..n)
                .map(|t| 1000 + (i as u32 * 131 + t as u32 * 17) % 4000)
                .collect()
        };
        let proposals: [Vec<u32>; 3] = [vec![7, 11, 13, 17], vec![23, 29, 31], vec![37, 41]];
        let lens = [9_usize, 14, 5];

        let mut served = open(2);
        assert_eq!(
            served.engine.free_verify_lanes(),
            Some(2),
            "allocated at the seal"
        );
        let row = served.row_bytes();
        let width = row / 4;
        let mut presence = [0_u8; 1];
        // seats 0..3 are verified, seats 3..6 step the same tokens one by one
        for (i, len) in lens.iter().enumerate() {
            for slot in [i, i + 3] {
                served
                    .execute_payload(true, &payload(slot as u32, 0, &prompt(i, *len)), row)
                    .expect("a prompt");
            }
        }
        let mut want: Vec<Vec<u32>> = vec![Vec::new(); 3];
        for (i, (proposed, wanted)) in proposals.iter().zip(&mut want).enumerate() {
            for (t, token) in proposed.iter().enumerate() {
                let logits = served
                    .decode_batched(
                        &[step((i + 3) as u32, *token, (lens[i] + t) as u64)],
                        &mut presence,
                        row,
                    )
                    .expect("an ordinary step");
                wanted.extend(bits(&logits));
            }
        }
        let run = |i: usize| run_in(i as u32, lens[i] as u64, &proposals[i]);
        let rows = served
            .verify_rows(&[run(0), run(1)], 7 * row)
            .expect("two runs on two lanes");
        assert_eq!(bits(&rows[..4 * width]), want[0], "seat 0's rows");
        assert_eq!(bits(&rows[4 * width..]), want[1], "seat 1's rows");
        assert_eq!(served.engine.free_verify_lanes(), Some(0));
        assert_eq!(
            served.verify_rows(&[run(2)], 2 * row),
            Err(NvidiaRefusal::VerifyLanesFull { lanes: 2 }),
            "a third run while both lanes are held"
        );
        assert_eq!(served.seats().held(2), lens[2], "nothing moved");
        assert_eq!(served.commit_verified(&[(0, 2), (1, 3)]), Ok(2));
        assert_eq!(served.engine.free_verify_lanes(), Some(2));
        let rows = served
            .verify_rows(&[run(2)], 2 * row)
            .expect("a freed lane");
        assert_eq!(bits(&rows), want[2], "seat 2's rows");
        assert_eq!(served.commit_verified(&[(2, 0)]), Ok(1));
        // seat 0 kept 2 of its 4: it continues as seat 6, which stepped only those two
        served
            .execute_payload(true, &payload(6, 0, &prompt(0, lens[0])), row)
            .expect("a prompt");
        for (t, token) in proposals[0].iter().take(2).enumerate() {
            served
                .decode_batched(&[step(6, *token, (lens[0] + t) as u64)], &mut presence, row)
                .expect("a kept token");
        }
        for (t, token) in [43_u32, 47].iter().enumerate() {
            let position = (lens[0] + 2 + t) as u64;
            let got = served
                .decode_batched(&[step(0, *token, position)], &mut presence, row)
                .expect("the committed seat");
            let reference = served
                .decode_batched(&[step(6, *token, position)], &mut presence, row)
                .expect("the reference seat");
            assert_eq!(bits(&got), bits(&reference), "token {t} after the commit");
        }
        drop(served);

        let mut served = open(0);
        assert_eq!(served.engine.free_verify_lanes(), None, "no lane allocated");
        served
            .execute_payload(true, &payload(0, 0, &prompt(0, lens[0])), row)
            .expect("a prompt");
        assert_eq!(
            served.verify_rows(&[run(0)], 4 * row),
            Err(NvidiaRefusal::VerifyNotPlanned)
        );
    }

    /// **A verify pass of exactly [`VERIFY_PASS_ROWS`] rows on the 27B hybrid engine, on the card**, on an engine whose
    /// steps carry 256 rows (the saved sets hold 64): runs of 32, 31 and 1 tokens answer, bit for bit, the ordinary
    /// single steps of the same tokens on reference seats; after a commit that keeps all of them the seats continue
    /// bit for bit as the references. A pass of 65 rows is refused by the bound's name, by the plugin word and by the
    /// engine. The layers and the model as [`two_verify_lanes_on_the_27b_answer_the_ordinary_steps_and_a_third_run_is_busy`].
    #[test]
    #[ignore = "a GPU process: opens card 0 of CUDA_VISIBLE_DEVICES and reads the Qwen 3.8 27B file"]
    fn a_verify_pass_of_64_rows_on_the_27b_answers_the_ordinary_steps() {
        let path = std::env::var_os("TENTA_NVIDIA_TP_MODEL").map_or_else(
            || tenta_test_models::path("bench/qwen38-27b-mxfp4-w4a4.gguf").into(),
            std::path::PathBuf::from,
        );
        let layers = std::env::var("TENTA_NVIDIA_VERIFY_LAYERS")
            .ok()
            .and_then(|text| text.parse().ok())
            .unwrap_or(8);
        let card = crate::driver::Driver::load()
            .expect("the driver")
            .open(0)
            .expect("a card");
        let mut file = crate::loader::GgufFile::open(&path).expect("the model file");
        let shape = Engine::shape_of(&file).expect("a hybrid shape");
        let limits = EngineLimits {
            seats: 6,
            pool_blocks: 6 * 8,
            max_blocks: 8,
            max_rows: 256,
            verify_lanes: 2,
            state_pages: 0,
            attention_accumulate: None,
        };
        let engine = Engine::from_gguf(&card, &mut file, limits, Some(layers)).expect("the engine");
        let mut served = ServedModel::new(engine, &shape, &limits).expect("served");
        let bits = |rows: &[f32]| rows.iter().map(|v| v.to_bits()).collect::<Vec<u32>>();
        let row = served.row_bytes();
        let width = row / 4;
        let mut presence = [0_u8; 1];
        let lens = [9_usize, 14, 5];
        let proposals: Vec<Vec<u32>> = [32_u32, 31, 1]
            .iter()
            .enumerate()
            .map(|(i, &n)| (0..n).map(|t| 100 + i as u32 * 400 + t * 7).collect())
            .collect();
        assert_eq!(
            proposals.iter().map(Vec::len).sum::<usize>(),
            VERIFY_PASS_ROWS
        );
        for (i, len) in lens.iter().enumerate() {
            let prompt: Vec<u32> = (0..*len as u32)
                .map(|t| 1000 + i as u32 * 131 + t * 17)
                .collect();
            for slot in [i, i + 3] {
                served
                    .execute_payload(true, &payload(slot as u32, 0, &prompt), row)
                    .expect("a prompt");
            }
        }
        let mut want: Vec<u32> = Vec::new();
        for (i, proposed) in proposals.iter().enumerate() {
            for (t, token) in proposed.iter().enumerate() {
                let logits = served
                    .decode_batched(
                        &[step((i + 3) as u32, *token, (lens[i] + t) as u64)],
                        &mut presence,
                        row,
                    )
                    .expect("an ordinary step");
                want.extend(bits(&logits));
            }
        }
        let runs: Vec<RunIn> = (0..3)
            .map(|i| run_in(i as u32, lens[i] as u64, &proposals[i]))
            .collect();
        // one token more is a pass past the bound, refused by its name before any seat moves
        let mut wider = proposals[2].clone();
        wider.push(7);
        let refused = served
            .verify_rows(
                &[
                    run_in(0, lens[0] as u64, &proposals[0]),
                    run_in(1, lens[1] as u64, &proposals[1]),
                    run_in(2, lens[2] as u64, &wider),
                ],
                65 * row,
            )
            .unwrap_err();
        assert!(
            refused.to_string().contains("verify_call_rows"),
            "{refused}"
        );
        let engine_runs: Vec<SpeculativeRun> = (0..3)
            .map(|i| SpeculativeRun {
                slot: i as u32,
                first: lens[i] as u32,
                tokens: if i == 2 {
                    wider.clone()
                } else {
                    proposals[i].clone()
                },
            })
            .collect();
        let engine_refused = served.engine.verify_step(&engine_runs).unwrap_err();
        assert!(
            engine_refused.0.contains("VERIFY_PASS_ROWS"),
            "{}",
            engine_refused.0
        );
        assert_eq!(served.seats().held(0), lens[0], "nothing moved");
        let rows = served
            .verify_rows(&runs, VERIFY_PASS_ROWS * row)
            .expect("a pass of 64 rows");
        assert_eq!(rows.len(), VERIFY_PASS_ROWS * width);
        assert_eq!(bits(&rows), want, "every row is the ordinary step's");
        assert_eq!(served.commit_verified(&[(0, 32), (1, 31), (2, 1)]), Ok(3));
        for i in 0..3 {
            let position = (lens[i] + proposals[i].len()) as u64;
            let got = served
                .decode_batched(&[step(i as u32, 41, position)], &mut presence, row)
                .expect("the committed seat");
            let reference = served
                .decode_batched(&[step((i + 3) as u32, 41, position)], &mut presence, row)
                .expect("the reference seat");
            assert_eq!(bits(&got), bits(&reference), "seat {i} after the commit");
        }
    }

    /// A release ends a pending verify; the freed lane serves the next one.
    #[test]
    fn a_release_ends_a_pending_verify() {
        let mut served = served(2, 8, 16);
        let row = served.row_bytes();
        served
            .execute_payload(true, &payload(0, 0, &[1, 2]), row)
            .expect("a prompt");
        served
            .verify_rows(&[run_in(0, 2, &[1, 2, 3])], 3 * row)
            .expect("verify");
        served.release_seat(0).expect("release");
        assert_eq!(served.seats().held(0), 0);
        served
            .execute_payload(true, &payload(0, 0, &[1, 2]), row)
            .expect("a new prompt");
        served
            .verify_rows(&[run_in(0, 2, &[4, 5])], 2 * row)
            .expect("verify again");
        assert_eq!(served.commit_verified(&[(0, 2)]), Ok(1));
        assert_eq!(served.seats().held(0), 4);
    }

    /// **A drafter attaches to a model whose seats hold nothing, drafts for a seat whose context reaches where it stands,
    /// answers none for a seat it does not know and refuses a pending seat; a held seat refuses the attach.**
    #[test]
    fn a_drafter_drafts_for_known_seats_only() {
        use tenta_execution_artifact::DFlashShape;
        let shape = DFlashShape {
            never_proposed: Vec::new(),
            model_dim: 0,
            hidden_dim: 0,
            block_size: 8,
            mask_token: 0,
            target_layers: Vec::new(),
            layers: 0,
            heads: 0,
            kv_heads: 0,
            head_dim: 0,
            rope_base: 0.0,
            epsilon: 0.0,
            conv_group: 1,
            radius: 0,
            vocabulary: 8,
            selector: None,
            windows: Vec::new(),
        };
        let mut served = served(2, 8, 16);
        let row = served.row_bytes();
        served
            .execute_payload(true, &payload(0, 0, &[1, 2, 3]), row)
            .expect("a prompt");
        assert!(
            served.attach_drafter(&shape, &[]).is_err(),
            "a seat holds positions"
        );
        served.release_seat(0).expect("release");
        served.attach_drafter(&shape, &[]).expect("empty seats");
        served
            .execute_payload(true, &payload(0, 0, &[1, 2, 3]), row)
            .expect("a prompt");
        let mut out = [0_u32; 4];
        assert_eq!(served.draft(0, 3, &mut out), Ok(4));
        assert_eq!(out, [4, 5, 6, 7]);
        assert_eq!(
            served.draft(1, 3, &mut out),
            Ok(4),
            "an empty seat is known at zero"
        );
        served.engine.drafter_forgets(0);
        assert_eq!(
            served.draft(0, 3, &mut out),
            Ok(0),
            "a seat the drafter lost"
        );
        served.engine.drafter_knows_all();
        assert!(
            served.draft(0, 99, &mut out).is_err(),
            "a token outside the vocabulary"
        );
        served
            .verify_rows(&[run_in(0, 3, &[1, 2])], 2 * row)
            .expect("verify");
        assert!(served.draft(0, 3, &mut out).is_err(), "a pending seat");
    }

    // ---- ABI 36 group 35: a step in flight --------------------------------------------------------

    /// **A step enqueued on an engine that cannot leave it on the card is collected as `decode_rows` answers it**:
    /// the rows and marks equal the synchronous word's on a second model, a second ticket is `BUSY`, destinations of
    /// the wrong shape leave the ticket live, and a ticket that is not the model's is refused.
    ///
    /// **Mutation.** Answer a second ticket, retire the ticket on a refused collect, or skip the marks: this fails.
    #[test]
    fn a_step_enqueued_beside_an_engine_that_cannot_defer_is_collected_as_the_synchronous_word_answers()
     {
        let mut deferred = served(3, 12, 16);
        let mut plain = served(3, 12, 16);
        let batch = [step(2, 5, 0), step(0, 6, 0), step(1, 7, 0)];
        let mut want = vec![0.0_f32; 3 * VOCABULARY];
        let mut marks = [0_u8; 3];
        {
            let mut rows: Vec<&mut [f32]> = want.chunks_mut(VOCABULARY).collect();
            plain
                .decode_rows(&batch, &mut marks, &mut rows)
                .expect("the synchronous word");
        }
        deferred.enqueue_rows((1, 7), &batch).expect("accepted");
        assert_eq!(
            deferred.enqueue_rows((1, 8), &[step(0, 1, 1)]),
            Err(NvidiaRefusal::StepInFlight(
                tenta_pool_runtime::tickets::STEP_IN_FLIGHT
            ))
        );
        assert_eq!(
            NvidiaRefusal::StepInFlight("x").status(),
            Status::BUSY,
            "a second ticket is retryable"
        );
        assert_eq!(
            deferred.poll_flight((1, 7)),
            Some(tenta_pool_runtime::StepPoll::Done)
        );
        assert_eq!(
            deferred.poll_flight((1, 9)),
            None,
            "not this model's ticket"
        );
        let mut got = vec![0.0_f32; 3 * VOCABULARY];
        let mut marks = [0_u8; 3];
        {
            let mut rows: Vec<&mut [f32]> = got.chunks_mut(VOCABULARY).collect();
            assert!(
                deferred
                    .collect_flight((1, 7), &mut rows[..2], &mut marks)
                    .is_err(),
                "two destinations for three steps"
            );
            assert!(
                deferred.is_flight((1, 7)),
                "a refused collect leaves the ticket live"
            );
            assert!(
                deferred
                    .collect_flight((1, 9), &mut rows, &mut marks)
                    .is_err()
            );
            assert_eq!(
                deferred.collect_flight((1, 7), &mut rows, &mut marks),
                Ok(3)
            );
        }
        assert_eq!(marks, [1, 1, 1]);
        assert_eq!(got, want);
        assert!(!deferred.is_flight((1, 7)), "collected");
        assert_eq!(
            (
                deferred.seats().held(0),
                deferred.seats().held(1),
                deferred.seats().held(2)
            ),
            (1, 1, 1)
        );
        deferred
            .enqueue_rows((1, 9), &[step(0, 1, 1)])
            .expect("the next ticket");
        deferred.abandon_flight((1, 9));
        assert!(!deferred.is_flight((1, 9)), "dropped with its executable");
    }

    /// **A refused enqueue has no effect**: a step that starts where its seat does not stand is refused before a
    /// ticket exists, and the model takes the next one.
    #[test]
    fn a_refused_enqueue_leaves_no_ticket() {
        let mut deferred = served(2, 8, 16);
        assert!(deferred.enqueue_rows((1, 1), &[step(0, 1, 5)]).is_err());
        assert!(!deferred.is_flight((1, 1)));
        assert!(deferred.enqueue_rows((1, 1), &[]).is_err());
        deferred
            .enqueue_rows((1, 1), &[step(0, 1, 0)])
            .expect("a legal step");
    }

    /// **Rounds of one to three seats, enqueued and collected, are the rows of `decode_rows`, bit for bit**, with the
    /// seats where it leaves them. `sync` and `deferred` are two loads of one model with the same prompts; a round
    /// polls to completion, settles early (a word that needed the engine) or collects at once; a second ticket
    /// during a round is `BUSY`. Answers how many polls saw the pass still pending.
    fn rounds_equal<E: StepEngine>(
        sync: &mut ServedModel<E>,
        deferred: &mut ServedModel<E>,
        rounds: usize,
    ) -> usize {
        let row = sync.row_bytes();
        let vocabulary = row / 4;
        let prompt = |i: usize, n: usize| -> Vec<u32> {
            (0..n)
                .map(|t| 1000 + (i as u32 * 131 + t as u32 * 17) % 4000)
                .collect()
        };
        let mut next = [0_u64; 3];
        for (i, held) in next.iter_mut().enumerate() {
            let tokens = prompt(i, 7 + 2 * i);
            for model in [&mut *sync, &mut *deferred] {
                model
                    .execute_payload(true, &payload(i as u32, 0, &tokens), row)
                    .expect("a prompt");
            }
            *held = tokens.len() as u64;
        }
        let mut seed = 0x2545_f491_4f6c_dd1d_u64;
        let mut random = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let (mut pending, mut busy) = (0_usize, 0_usize);
        for round in 0..rounds {
            // one to three distinct seats, in a random order
            let mut order = [0_usize, 1, 2];
            for at in (1..3).rev() {
                order.swap(at, (random() % (at as u64 + 1)) as usize);
            }
            let count = 1 + (random() % 3) as usize;
            let steps: Vec<BatchedStepRepr> = order[..count]
                .iter()
                .map(|&seat| step(seat as u32, 1000 + (random() % 3000) as u32, next[seat]))
                .collect();
            let mut want = vec![0.0_f32; count * vocabulary];
            let mut marks = vec![0_u8; count];
            {
                let mut rows: Vec<&mut [f32]> = want.chunks_exact_mut(vocabulary).collect();
                sync.decode_rows(&steps, &mut marks, &mut rows)
                    .expect("the synchronous word");
            }
            let key = (3, round as u64);
            deferred.enqueue_rows(key, &steps).expect("accepted");
            if round % 4 == 0 {
                let second = deferred.enqueue_rows((3, u64::MAX), &steps[..1]);
                assert_eq!(
                    second.map_err(|refusal| refusal.status()),
                    Err(Status::BUSY)
                );
                busy += 1;
            }
            match round % 3 {
                // the host works, then asks; collect once it says done
                1 => loop {
                    match deferred.poll_flight(key).expect("the ticket") {
                        tenta_pool_runtime::StepPoll::Pending => {
                            pending += 1;
                            std::thread::yield_now();
                        }
                        tenta_pool_runtime::StepPoll::Done => break,
                        tenta_pool_runtime::StepPoll::Failed(status) => {
                            panic!("the pass failed: {status:?}")
                        }
                    }
                },
                // another word needs the engine: the pass is completed into staging first
                2 => deferred.settle_flight(),
                _ => {}
            }
            let mut got = vec![0.0_f32; count * vocabulary];
            let mut got_marks = vec![0_u8; count];
            {
                let mut rows: Vec<&mut [f32]> = got.chunks_exact_mut(vocabulary).collect();
                assert_eq!(
                    deferred.collect_flight(key, &mut rows, &mut got_marks),
                    Ok(count as u64)
                );
            }
            assert_eq!(got_marks, marks);
            let bits = |rows: &[f32]| rows.iter().map(|v| v.to_bits()).collect::<Vec<u32>>();
            assert_eq!(bits(&got), bits(&want), "round {round}: {count} seats");
            for step in &steps {
                next[step.slot as usize] += 1;
            }
            for seat in 0..3 {
                assert_eq!(
                    deferred.seats().held(seat),
                    sync.seats().held(seat),
                    "round {round}: seat {seat} stands where the synchronous word left it"
                );
                assert_ne!(deferred.last_step_occupancy(seat as u32), Ok(u64::MAX));
            }
        }
        assert!(busy > 0);
        pending
    }

    /// **The 27B hybrid engine on the card: 64 random rounds of one to three seats enqueued and collected are
    /// `step_rows`' rows, bit for bit** (the first `TENTA_NVIDIA_VERIFY_LAYERS`, 8, layers of `TENTA_NVIDIA_TP_MODEL`).
    #[test]
    #[ignore = "a GPU process: opens card 0 of CUDA_VISIBLE_DEVICES and reads the Qwen 3.8 27B file"]
    fn async_rounds_on_the_27b_hybrid_engine_equal_the_synchronous_rows() {
        let path = std::env::var_os("TENTA_NVIDIA_TP_MODEL").map_or_else(
            || tenta_test_models::path("bench/qwen38-27b-mxfp4-w4a4.gguf").into(),
            std::path::PathBuf::from,
        );
        let layers = std::env::var("TENTA_NVIDIA_VERIFY_LAYERS")
            .ok()
            .and_then(|text| text.parse().ok())
            .unwrap_or(8);
        let card = crate::driver::Driver::load()
            .expect("the driver")
            .open(0)
            .expect("a card");
        let open = || {
            let mut file = crate::loader::GgufFile::open(&path).expect("the model file");
            let shape = Engine::shape_of(&file).expect("a hybrid shape");
            let limits = EngineLimits {
                seats: 3,
                pool_blocks: 3 * 8,
                max_blocks: 8,
                max_rows: 64,
                verify_lanes: 0,
                state_pages: 0,
                attention_accumulate: None,
            };
            let engine =
                Engine::from_gguf(&card, &mut file, limits, Some(layers)).expect("the engine");
            ServedModel::new(engine, &shape, &limits).expect("served")
        };
        let (mut sync, mut deferred) = (open(), open());
        assert!(
            deferred.can_defer(),
            "one card, no drafter: the pass is left on the card"
        );
        let pending = rounds_equal(&mut sync, &mut deferred, 64);
        eprintln!("hybrid: polls that saw a pass pending: {pending}");
    }

    /// **The 27B hybrid engine over fewer state pages than seats: seats acquired through group 38 answer the bits of the
    /// same sequence alone** (the first eight layers of `TENTA_NVIDIA_TP_MODEL`). Six ids over two pages: two seats
    /// decode together, a third acquire is refused with the state pool named, both are released and retired, and two
    /// other seats take the same pages (the lowest ids again) and answer their own solo rows.
    ///
    /// **Mutation.** Skip `release_state_page` in the hybrid engine's `release_slot`: the second pair finds the pool dry
    /// and this fails.
    #[test]
    #[ignore = "a GPU process: opens card 0 of CUDA_VISIBLE_DEVICES and reads the Qwen 3.8 27B file"]
    #[allow(clippy::needless_range_loop)]
    fn seats_acquired_over_fewer_state_pages_answer_their_solo_bits_on_the_27b() {
        let path = std::env::var_os("TENTA_NVIDIA_TP_MODEL").map_or_else(
            || tenta_test_models::path("bench/qwen38-27b-mxfp4-w4a4.gguf").into(),
            std::path::PathBuf::from,
        );
        let card = crate::driver::Driver::load()
            .expect("the driver")
            .open(0)
            .expect("a card");
        let open = |state_pages| {
            let mut file = crate::loader::GgufFile::open(&path).expect("the model file");
            let shape = Engine::shape_of(&file).expect("a hybrid shape");
            let limits = EngineLimits {
                seats: 6,
                pool_blocks: 6 * 8,
                max_blocks: 8,
                max_rows: 64,
                verify_lanes: 0,
                state_pages,
                attention_accumulate: None,
            };
            let engine = Engine::from_gguf(&card, &mut file, limits, Some(8)).expect("the engine");
            ServedModel::new(engine, &shape, &limits).expect("served")
        };
        let tokens = |seed: u32, at: usize| (seed * 7919 + at as u32 * 104_729) % 1000 + 1;
        let steps = 10_usize;
        let row_of =
            |served: &mut ServedModel<Engine>, batch: &[(u32, u32, usize)]| -> Vec<Vec<f32>> {
                let repr: Vec<BatchedStepRepr> = batch
                    .iter()
                    .map(|&(slot, token, position)| step(slot, token, position as u64))
                    .collect();
                let mut presence = vec![0_u8; repr.len()];
                let room = repr.len() * served.row_bytes();
                let flat = served
                    .decode_batched(&repr, &mut presence, room)
                    .expect("a step");
                flat.chunks(served.vocabulary)
                    .map(<[f32]>::to_vec)
                    .collect()
            };
        let mut solo = open(0);
        let alone = |solo: &mut ServedModel<Engine>, seed: u32| -> Vec<Vec<f32>> {
            let rows: Vec<Vec<f32>> = (0..steps)
                .map(|at| row_of(solo, &[(0, tokens(seed, at), at)]).remove(0))
                .collect();
            solo.release_seat(0).expect("released");
            rows
        };
        let mut paged = open(2);
        let together =
            |paged: &mut ServedModel<Engine>, seeds: [u32; 2], want: &[Vec<Vec<f32>>]| {
                let ids = [
                    paged.acquire_seat().expect("a seat"),
                    paged.acquire_seat().expect("a seat"),
                ];
                assert!(
                    ids.iter()
                        .all(|id| id.exhausted == SeatAcquireRepr::EXHAUSTED_NONE)
                );
                assert_eq!([ids[0].seat, ids[1].seat], [0, 1], "the lowest ids again");
                let dry = paged.acquire_seat().expect("an answer");
                assert_eq!(dry.exhausted, SeatAcquireRepr::EXHAUSTED_STATE_PAGES);
                for at in 0..steps {
                    let rows = row_of(
                        paged,
                        &[(0, tokens(seeds[0], at), at), (1, tokens(seeds[1], at), at)],
                    );
                    for (seat, row) in rows.iter().enumerate() {
                        assert!(
                            row == &want[seat][at],
                            "seeds {seeds:?}: seat {seat} step {at}"
                        );
                    }
                }
                for seat in 0..2 {
                    paged.release_seat(seat).expect("released");
                    paged.retire_seat(seat).expect("retired");
                }
                assert_eq!(
                    paged.seat_supply().free_seats,
                    2,
                    "the two pages are free again"
                );
            };
        let first = [alone(&mut solo, 1), alone(&mut solo, 2)];
        together(&mut paged, [1, 2], &first);
        let second = [alone(&mut solo, 3), alone(&mut solo, 4)];
        together(&mut paged, [3, 4], &second);
    }

    /// **A pool with no seat to give answers `seat-ids` and takes nothing, and a retire gives the seat back (ABI 41
    /// group 38, on the real hybrid and dense engines)**: on Qwen3.5 0.8B (a seat costs a state page) and on Bielik 7B
    /// (a seat costs none beyond its table row) three ids come lowest first, the acquire that finds none answers
    /// `NO_SEAT` with `EXHAUSTED_SEAT_IDS` twice with the free pages and free blocks unmoved and a supply of zero
    /// free seats of the same bound; a retire gives the seat back and the next acquire is that id.
    ///
    /// A missing file is reported as skipped. **Mutation.** Let the exhausted acquire take a page, answer another
    /// code, leave the supply above zero or keep a retired seat's page: this fails.
    #[test]
    #[ignore = "a GPU process: opens card 0 of CUDA_VISIBLE_DEVICES and reads the Qwen3.5 0.8B and Bielik 7B files"]
    fn zero_seat_supply_is_answered_exhausted_and_takes_nothing_on_hybrid_and_dense() {
        let card = crate::driver::Driver::load()
            .expect("the driver")
            .open(0)
            .expect("a card");
        let limits = EngineLimits {
            seats: 3,
            pool_blocks: 3 * 8,
            max_blocks: 8,
            max_rows: 64,
            verify_lanes: 0,
            state_pages: 0,
            attention_accumulate: None,
        };
        fn lifecycle<E: StepEngine>(served: &mut ServedModel<E>, name: &str, costs: bool) {
            let supply = served.seat_supply();
            assert_eq!((supply.free_seats, supply.id_bound), (3, 3), "{name}");
            assert!(
                (supply.seat_acquire_bytes > served.table_row_bytes) == costs,
                "{name}: a hybrid seat costs its state page, a dense one only its table row"
            );
            let pages = served.engine().state_pages_free();
            let blocks = served.seats().free_blocks();
            for expected in 0..3_u32 {
                let taken = served.acquire_seat().expect("a seat");
                assert_eq!(
                    (taken.seat, taken.exhausted),
                    (expected, SeatAcquireRepr::EXHAUSTED_NONE),
                    "{name}"
                );
            }
            let full_pages = served.engine().state_pages_free();
            assert_eq!(
                pages - full_pages,
                if costs { 3 } else { 0 },
                "{name}: each seat takes its page, or none"
            );
            for attempt in 0..2 {
                let none = served.acquire_seat().expect("an answer");
                assert_eq!(
                    (none.seat, none.exhausted),
                    (
                        SeatAcquireRepr::NO_SEAT,
                        SeatAcquireRepr::EXHAUSTED_SEAT_IDS
                    ),
                    "{name}: attempt {attempt}"
                );
                none.admit().expect("well formed");
                assert_eq!(
                    served.engine().state_pages_free(),
                    full_pages,
                    "{name}: an exhausted acquire took a page"
                );
                assert_eq!(served.seats().free_blocks(), blocks, "{name}");
                let supply = served.seat_supply();
                assert_eq!(
                    (supply.free_seats, supply.id_bound),
                    (0, 3),
                    "{name}: no seat is free"
                );
                supply.admit().expect("a well-formed supply");
            }
            served.retire_seat(1).expect("retired");
            assert_eq!(
                served.engine().state_pages_free(),
                full_pages + usize::from(costs),
                "{name}: a retire gives its page back"
            );
            assert_eq!(served.seat_supply().free_seats, 1, "{name}");
            let again = served.acquire_seat().expect("a seat");
            assert_eq!(
                (again.seat, again.exhausted),
                (1, SeatAcquireRepr::EXHAUSTED_NONE),
                "{name}"
            );
            assert_eq!(served.engine().state_pages_free(), full_pages, "{name}");
            assert_eq!(
                served.acquire_seat().expect("an answer").exhausted,
                SeatAcquireRepr::EXHAUSTED_SEAT_IDS,
                "{name}"
            );
        }
        let mut ran = 0;
        let hybrid = std::env::var_os("TENTA_QWEN35_08B").map_or_else(
            || {
                std::path::PathBuf::from(tenta_test_models::cached(
                    "qwen3.5-0.8b-q4km/Qwen3.5-0.8B-Q4_K_M.gguf",
                ))
            },
            std::path::PathBuf::from,
        );
        if hybrid.is_file() {
            let mut file = crate::loader::GgufFile::open(&hybrid).expect("the model file");
            let shape = Engine::shape_of(&file).expect("a hybrid shape");
            let engine = Engine::from_gguf(&card, &mut file, limits, None).expect("the engine");
            let mut served = ServedModel::new(engine, &shape, &limits).expect("served");
            lifecycle(&mut served, "Qwen3.5 0.8B", true);
            ran += 1;
        } else {
            skipped!("{} is not here", hybrid.display());
        }
        let dense = std::env::var_os("TENTA_NVIDIA_DENSE_MODEL").map_or_else(
            || {
                std::path::PathBuf::from(tenta_test_models::cached(
                    "bielik-7b-q4km/minitron-Bielik-7B-v3.0-Instruct-GGUF.Q4_K_M.gguf",
                ))
            },
            std::path::PathBuf::from,
        );
        if dense.is_file() {
            let mut file = crate::loader::GgufFile::open(&dense).expect("the model file");
            let shape_of = crate::dense::DenseShape::of(&file).expect("a llama shape");
            let shape = EngineShape {
                layers: shape_of.layers,
                hidden: shape_of.hidden,
                q_heads: shape_of.q_heads,
                kv_heads: shape_of.kv_heads,
                head_dim: shape_of.head_dim,
                rotary_dim: shape_of.head_dim as usize,
                rope_base: shape_of.rope_base,
                eps: shape_of.eps,
                width: 0,
                key_heads: 0,
                value_heads: 0,
                taps: 0,
                interval: 1,
                vocabulary: shape_of.vocabulary,
                feed_forward: shape_of.feed_forward,
            };
            let engine = crate::dense::DenseEngine::from_gguf(&card, &mut file, limits, None)
                .expect("the dense engine");
            let mut served = ServedModel::new(engine, &shape, &limits).expect("served");
            lifecycle(&mut served, "Bielik 7B", false);
            ran += 1;
        } else {
            skipped!("{} is not here", dense.display());
        }
        assert!(ran > 0, "neither model file is here");
        eprintln!("zero seat supply checked on {ran} model(s)");
    }

    /// **The dense engine on the card**, as the hybrid test (`TENTA_NVIDIA_DENSE_MODEL`, the Bielik 7B of the bench).
    #[test]
    #[ignore = "a GPU process: opens card 0 of CUDA_VISIBLE_DEVICES and reads the Bielik 7B file"]
    fn async_rounds_on_the_dense_engine_equal_the_synchronous_rows() {
        let path = std::env::var_os("TENTA_NVIDIA_DENSE_MODEL").map_or_else(
            || tenta_test_models::path("bench/bielik-7b-Q4_K_M.gguf").into(),
            std::path::PathBuf::from,
        );
        let card = crate::driver::Driver::load()
            .expect("the driver")
            .open(0)
            .expect("a card");
        let open = || {
            let mut file = crate::loader::GgufFile::open(&path).expect("the model file");
            let dense = crate::dense::DenseShape::of(&file).expect("a llama shape");
            let shape = EngineShape {
                layers: dense.layers,
                hidden: dense.hidden,
                q_heads: dense.q_heads,
                kv_heads: dense.kv_heads,
                head_dim: dense.head_dim,
                rotary_dim: dense.head_dim as usize,
                rope_base: dense.rope_base,
                eps: dense.eps,
                width: 0,
                key_heads: 0,
                value_heads: 0,
                taps: 0,
                interval: 1,
                vocabulary: dense.vocabulary,
                feed_forward: dense.feed_forward,
            };
            let limits = EngineLimits {
                seats: 3,
                pool_blocks: 3 * 8,
                max_blocks: 8,
                max_rows: 64,
                verify_lanes: 0,
                state_pages: 0,
                attention_accumulate: None,
            };
            let engine = crate::dense::DenseEngine::from_gguf(&card, &mut file, limits, None)
                .expect("the dense engine");
            ServedModel::new(engine, &shape, &limits).expect("served")
        };
        let (mut sync, mut deferred) = (open(), open());
        assert!(deferred.can_defer());
        let pending = rounds_equal(&mut sync, &mut deferred, 64);
        eprintln!("dense: polls that saw a pass pending: {pending}");
    }

    /// **What the split buys**: `seats` decoding seats, rounds of one step each. A synchronous round is `decode_rows`
    /// then the host's work; an asynchronous one is `enqueue_rows`, the same work, then `collect_flight`. The host's
    /// work is a spin of the median synchronous step (a host as busy as the card) and of a tenth of it (a serving
    /// loop's real emit and bookkeeping); prints the medians, in milliseconds. Diagnostic, not a gate.
    fn overlap_measurement<E: StepEngine>(served: &mut ServedModel<E>, seats: usize, label: &str) {
        use std::time::{Duration, Instant};
        let row = served.row_bytes();
        let vocabulary = row / 4;
        for seat in 0..seats {
            let tokens: Vec<u32> = (0..8)
                .map(|t| 1000 + (seat as u32 * 131 + t * 17) % 4000)
                .collect();
            served
                .execute_payload(true, &payload(seat as u32, 0, &tokens), row)
                .expect("a prompt");
        }
        let mut at = 8_u64;
        let mut flat = vec![0.0_f32; seats * vocabulary];
        let mut marks = vec![0_u8; seats];
        let median = |mut v: Vec<f64>| {
            v.sort_by(f64::total_cmp);
            v[v.len() / 2]
        };
        let spin = |d: Duration| {
            let end = Instant::now() + d;
            while Instant::now() < end {
                std::hint::spin_loop();
            }
        };
        let batch = |at: u64| -> Vec<BatchedStepRepr> {
            (0..seats)
                .map(|s| step(s as u32, 1000 + ((at as u32) * 7 + s as u32) % 3000, at))
                .collect()
        };
        let rounds = 24;
        // warm: records the decode graph of this row count
        for _ in 0..3 {
            let mut rows: Vec<&mut [f32]> = flat.chunks_exact_mut(vocabulary).collect();
            served
                .decode_rows(&batch(at), &mut marks, &mut rows)
                .expect("warm");
            at += 1;
        }
        let mut device = Vec::new();
        for _ in 0..rounds {
            let started = Instant::now();
            let mut rows: Vec<&mut [f32]> = flat.chunks_exact_mut(vocabulary).collect();
            served
                .decode_rows(&batch(at), &mut marks, &mut rows)
                .expect("a step");
            device.push(started.elapsed().as_secs_f64() * 1e3);
            at += 1;
        }
        let step_ms = median(device);
        println!(
            "{label} {seats} seats: step_rows (device step, complete on return) {step_ms:.2} ms"
        );
        for (name, work) in [
            (
                "host work = 1.0 x step",
                Duration::from_secs_f64(step_ms / 1e3),
            ),
            (
                "host work = 0.1 x step",
                Duration::from_secs_f64(step_ms / 1e4),
            ),
        ] {
            let (mut serial, mut overlapped, mut enqueue, mut collect) =
                (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            for round in 0..rounds {
                let started = Instant::now();
                {
                    let mut rows: Vec<&mut [f32]> = flat.chunks_exact_mut(vocabulary).collect();
                    served
                        .decode_rows(&batch(at), &mut marks, &mut rows)
                        .expect("a step");
                }
                spin(work);
                serial.push(started.elapsed().as_secs_f64() * 1e3);
                at += 1;
                let key = (9, round as u64);
                let started = Instant::now();
                served.enqueue_rows(key, &batch(at)).expect("accepted");
                let enqueued = started.elapsed();
                spin(work);
                let waiting = Instant::now();
                {
                    let mut rows: Vec<&mut [f32]> = flat.chunks_exact_mut(vocabulary).collect();
                    served
                        .collect_flight(key, &mut rows, &mut marks)
                        .expect("collected");
                }
                overlapped.push(started.elapsed().as_secs_f64() * 1e3);
                enqueue.push(enqueued.as_secs_f64() * 1e3);
                collect.push(waiting.elapsed().as_secs_f64() * 1e3);
                at += 1;
            }
            println!(
                "{label} {seats} seats, {name}: synchronous step then work {:.2} ms; enqueue, work, collect {:.2} ms (enqueue call {:.2} ms, collect call {:.2} ms)",
                median(serial),
                median(overlapped),
                median(enqueue),
                median(collect)
            );
        }
    }

    /// The 27B hybrid engine's overlap (`TENTA_NVIDIA_VERIFY_LAYERS` layers, `all` for the whole model; `TENTA_ASYNC_SEATS`
    /// seats, default 3).
    #[test]
    #[ignore = "a GPU process: opens card 0 of CUDA_VISIBLE_DEVICES and reads the Qwen 3.8 27B file (diagnostic)"]
    fn async_overlap_on_the_27b_hybrid_engine() {
        let path = std::env::var_os("TENTA_NVIDIA_TP_MODEL").map_or_else(
            || tenta_test_models::path("bench/qwen38-27b-mxfp4-w4a4.gguf").into(),
            std::path::PathBuf::from,
        );
        let layers = match std::env::var("TENTA_NVIDIA_VERIFY_LAYERS").ok().as_deref() {
            Some("all") => None,
            Some(text) => text.parse().ok(),
            None => Some(8),
        };
        let seats: usize = std::env::var("TENTA_ASYNC_SEATS")
            .ok()
            .and_then(|text| text.parse().ok())
            .unwrap_or(3);
        let card = crate::driver::Driver::load()
            .expect("the driver")
            .open(0)
            .expect("a card");
        let mut file = crate::loader::GgufFile::open(&path).expect("the model file");
        let shape = Engine::shape_of(&file).expect("a hybrid shape");
        let limits = EngineLimits {
            seats,
            pool_blocks: seats * 32,
            max_blocks: 32,
            max_rows: seats.max(64),
            verify_lanes: 0,
            state_pages: 0,
            attention_accumulate: None,
        };
        let engine = Engine::from_gguf(&card, &mut file, limits, layers).expect("the engine");
        let mut served = ServedModel::new(engine, &shape, &limits).expect("served");
        overlap_measurement(&mut served, seats, &format!("hybrid ({layers:?} layers)"));
    }

    /// The dense engine's overlap (`TENTA_NVIDIA_DENSE_MODEL`, `TENTA_ASYNC_SEATS` seats, default 3).
    #[test]
    #[ignore = "a GPU process: opens card 0 of CUDA_VISIBLE_DEVICES and reads the Bielik 7B file (diagnostic)"]
    fn async_overlap_on_the_dense_engine() {
        let path = std::env::var_os("TENTA_NVIDIA_DENSE_MODEL").map_or_else(
            || tenta_test_models::path("bench/bielik-7b-Q4_K_M.gguf").into(),
            std::path::PathBuf::from,
        );
        let seats: usize = std::env::var("TENTA_ASYNC_SEATS")
            .ok()
            .and_then(|text| text.parse().ok())
            .unwrap_or(3);
        let card = crate::driver::Driver::load()
            .expect("the driver")
            .open(0)
            .expect("a card");
        let mut file = crate::loader::GgufFile::open(&path).expect("the model file");
        let dense = crate::dense::DenseShape::of(&file).expect("a llama shape");
        let shape = EngineShape {
            layers: dense.layers,
            hidden: dense.hidden,
            q_heads: dense.q_heads,
            kv_heads: dense.kv_heads,
            head_dim: dense.head_dim,
            rotary_dim: dense.head_dim as usize,
            rope_base: dense.rope_base,
            eps: dense.eps,
            width: 0,
            key_heads: 0,
            value_heads: 0,
            taps: 0,
            interval: 1,
            vocabulary: dense.vocabulary,
            feed_forward: dense.feed_forward,
        };
        let limits = EngineLimits {
            seats,
            pool_blocks: seats * 32,
            max_blocks: 32,
            max_rows: seats.max(64),
            verify_lanes: 0,
            state_pages: 0,
            attention_accumulate: None,
        };
        let engine = crate::dense::DenseEngine::from_gguf(&card, &mut file, limits, None)
            .expect("the dense engine");
        let mut served = ServedModel::new(engine, &shape, &limits).expect("served");
        overlap_measurement(&mut served, seats, "dense Bielik 7B");
    }
    /// **A snapshot page kept as a record on the card, or as an ordinary page the system would not page-lock, answers
    /// the bits of a page-locked page** (plan S5; host_held slice B): the same prompt published and attached through
    /// the store with page-locked pages, with every page's registration refused (the knob) and with records gives the
    /// attached seat the same logits for four steps, equal to the cold seat's; the store answers its residence; the
    /// page-locked fill made every page of the budget at the budget, the refused one kept every page as ordinary (never
    /// a refused budget) and named the refusal; the budget is charged by the record and the handle's drop gives the
    /// record back. Real engine, first eight layers of the 27B. **Mutation.** Answer a refused fill's budget with an
    /// error: the ordinary run's `set_snapshot_budget` fails.
    #[test]
    #[ignore = "a GPU process: opens card 0 of CUDA_VISIBLE_DEVICES and reads the Qwen 3.8 27B file"]
    fn a_prefix_published_as_a_record_answers_the_bits_of_a_host_page_on_the_27b() {
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        enum Kept {
            PageLocked,
            Ordinary,
            Record,
        }
        let path = std::env::var_os("TENTA_NVIDIA_TP_MODEL").map_or_else(
            || tenta_test_models::path("bench/Qwen3.8-27B-Q4_K_M.gguf").into(),
            std::path::PathBuf::from,
        );
        if !path.exists() {
            skipped!("{} is not here", path.display());
            return;
        }
        let card = crate::driver::Driver::load()
            .expect("the driver")
            .open(0)
            .expect("a card");
        let run = |kept: Kept| -> Vec<Vec<f32>> {
            let records = kept == Kept::Record;
            let mut file = crate::loader::GgufFile::open(&path).expect("the model file");
            let shape = Engine::shape_of(&file).expect("a hybrid shape");
            let limits = EngineLimits {
                seats: 3,
                pool_blocks: 3 * 20,
                max_blocks: 20,
                max_rows: 256,
                verify_lanes: 0,
                state_pages: 0,
                attention_accumulate: None,
            };
            let engine = Engine::from_gguf(&card, &mut file, limits, Some(8)).expect("the engine");
            let mut served = ServedModel::new(engine, &shape, &limits).expect("served");
            if records {
                served.shares.keep_records_on_device().expect("records");
            }
            if kept == Kept::Ordinary {
                served.shares.refuse_page_registration();
            }
            served.set_snapshot_budget(0, 1 << 30).expect("a budget");
            let page = crate::plugin::serving::page_bytes(&served.engine);
            match (kept, served.shares.filled()) {
                (Kept::Record, filled) => assert!(filled.is_none(), "records fill no page"),
                (_, Some(filled)) => {
                    assert_eq!(
                        filled.pages,
                        (1 << 30) / page,
                        "{kept:?}: the budget's pages"
                    );
                    let registered = if kept == Kept::PageLocked {
                        filled.pages
                    } else {
                        0
                    };
                    assert_eq!(filled.registered, registered, "{kept:?}: pages page-locked");
                    assert_eq!(
                        filled.reason.is_some(),
                        kept == Kept::Ordinary,
                        "{kept:?}: the refusal named"
                    );
                }
                (_, None) => panic!("{kept:?}: no fill"),
            }
            let row = served.row_bytes();
            let tokens: Vec<u32> = (0..256).map(|n| 1000 + (n * 7 + 3) % 5000).collect();
            served
                .execute_payload(true, &payload(0, 0, &tokens), row)
                .expect("a prompt");
            assert_eq!(served.publish_prefix(&share_of(0, 7, 256, 5)), Ok(1));
            let store = served.snapshot_store(0).expect("store");
            assert_eq!(
                store.residence,
                if records {
                    SnapshotStoreRepr::RESIDENCE_DEVICE
                } else {
                    SnapshotStoreRepr::RESIDENCE_HOST
                }
            );
            assert_eq!(store.held, 1);
            assert_eq!(served.attach_prefix(&share_of(1, 7, 256, 5)), Ok(256));
            let mut presence = [0_u8; 1];
            let mut rows = Vec::new();
            for at in 0..4_u32 {
                let token = 2000 + at;
                let position = 256 + u64::from(at);
                let hit = served
                    .decode_batched(&[step(1, token, position)], &mut presence, row)
                    .expect("the attached seat steps")
                    .to_vec();
                let cold = served
                    .decode_batched(&[step(0, token, position)], &mut presence, row)
                    .expect("the cold seat steps")
                    .to_vec();
                assert!(
                    hit.iter()
                        .zip(&cold)
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "{kept:?}: the attached seat answers other logits than the cold seat at step {at}"
                );
                rows.push(hit);
            }
            served.release_seat(0).expect("release");
            served.release_seat(1).expect("release");
            assert_eq!(served.drop_prefix(&share_of(2, 7, 0, 5)), Ok(1));
            assert_eq!(served.snapshot_store(0).expect("store").held, 0);
            rows
        };
        let host = run(Kept::PageLocked);
        for kept in [Kept::Ordinary, Kept::Record] {
            let other = run(kept);
            for (at, (a, b)) in host.iter().zip(&other).enumerate() {
                assert!(
                    a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits()),
                    "step {at}: the {kept:?} seat answers other logits than the page-locked page's"
                );
            }
        }
    }

    /// **A record budget a refused record shrank takes back what the card can give again before its next record** (the
    /// device ledger's recovery, as the Apple GPU's and the CPU's pools recover): a refusal while the card had nothing free
    /// shrinks `P_effective`; once the card reports room the next take recovers it before it asks, so a budget is never
    /// held below what the card can back. **Mutation.** Drop the recovery in `RecordStore::take`: the budget stays shrunk
    /// after the card frees, and this fails.
    #[test]
    fn a_record_budget_a_refusal_shrank_recovers_once_the_card_has_room() {
        let page = 4 << 20;
        let mut store = crate::plugin::sharing::RecordStore::new(64 << 20);
        let engine = FakeEngine::default();
        engine.record_refused.set(Some(true));
        engine.device_free.set(0);
        assert!(
            matches!(store.took(&engine, page), Ok(false)),
            "a refused record is a miss"
        );
        assert!(store.pool_shrunk() > 0, "the refusal shrank the budget");
        engine.record_refused.set(Some(false));
        engine.device_free.set(1 << 30);
        assert!(
            store.took(&engine, page).is_err(),
            "an engine without records answers an error"
        );
        assert_eq!(
            store.pool_shrunk(),
            0,
            "the card's room came back before the next record"
        );
    }
}
