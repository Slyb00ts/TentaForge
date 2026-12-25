// =============================================================================
// File: verify.rs
// Description: Speculative verification on the engine (ABI group 22): one pass over runs of proposed tokens, one run
//              a seat, whose every row is bit for bit the row an ordinary single step of that token would answer,
//              and the commit that keeps a prefix of each run.
// Example: engine.enable_verify(8)?; engine.verify_step(&runs)?; engine.commit_verified(&[(slot, kept)])?;
// =============================================================================

//! **How a recurrent seat takes a run back.** The attention layers only append keys and values, so cutting a seat to
//! its kept positions is the pool's business. The recurrent layers fold every token into a state that cannot be
//! unfolded, so a run of more than one token walks the *shadow* of the seat's convolution window and state (a lane of
//! the shadow buffers) and leaves the real ones exactly as they were; the layer inputs it consumed (the
//! convolution input and the two coefficients, per delta layer and pass row) stay in one of two saved sets.
//! `commit_verified` replays the kept rows over the real window and state from those saved inputs with the same
//! kernels, so the real state is only ever the state after the kept tokens, bit for bit what ordinary steps leave. A
//! run of one token is an ordinary step: it folds in place and is kept whole.

use std::collections::HashMap;

use super::{
    Arg, DeviceBuffer, Engine, EngineError, EngineShape, Kernels, Mixer, R, StepRow, Stream,
    channels, coefficient_rows, fail,
};
use tenta_pool_runtime::{
    PoolRecords, RecordCaps, RecordDevice, RecordKind, RecordPart, RecordPlace, RecordRule,
    TakeOutcome,
};

/// The most tokens one run carries (the group's bound).
pub const VERIFY_MAX_TOKENS: usize = 32;
/// The most seats with a multi-token run pending at once: the most shadow lanes an engine allocates.
pub const VERIFY_LANES: usize = 32;
/// **The most rows one verify pass carries**: the verify word's bound (ABI 20 group 22, 64 rows a call), which the host
/// cuts every round to. The saved sets hold this many rows, never the engine's widest prompt pass.
pub const VERIFY_PASS_ROWS: usize =
    tenta_device::plugin::repr::SPECULATIVE_VERIFY_DEFAULT_ROWS as usize;

/// **The verify passes that may wait for their commits at once**: each keeps its layer inputs in a saved set of its
/// own until every run of more than one token in it is committed or cancelled. Two, because the host cuts a speculative
/// round wider than one verify call into two calls and commits the round only after its last
/// (`tenta_serving::execute::VERIFY_ROUND_CALLS`).
pub const VERIFY_SAVED_SETS: usize = 2;

/// The rows a verify pass of an engine whose steps carry at most `max_rows` rows may carry: at most
/// [`VERIFY_PASS_ROWS`].
#[must_use]
pub const fn verify_pass_rows(max_rows: usize) -> usize {
    if max_rows < VERIFY_PASS_ROWS {
        max_rows
    } else {
        VERIFY_PASS_ROWS
    }
}

/// **The verify lanes an engine of `seats` seats holds** when the host asked for `requested` (the `verify-lanes` plan
/// role's seats): every seat, at most [`VERIFY_LANES`], when it asked nothing; else what it asked, at most that.
/// Zero lanes is an engine that never verifies.
#[must_use]
pub const fn honoured_verify_lanes(seats: usize, requested: Option<usize>) -> usize {
    let most = if seats < VERIFY_LANES {
        seats
    } else {
        VERIFY_LANES
    };
    match requested {
        Some(lanes) if lanes < most => lanes,
        _ => most,
    }
}

/// One seat's proposed run: the token at `first` is the seat's last committed token, and the rest are proposals.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpeculativeRun {
    pub slot: u32,
    pub first: u32,
    pub tokens: Vec<u32>,
}

/// The inputs of the recurrent layers one pass consumed, per delta layer, indexed by pass row.
struct SavedSet {
    mixed: Vec<DeviceBuffer>,
    alpha: Vec<DeviceBuffer>,
    beta: Vec<DeviceBuffer>,
}

/// The four per-run arrays a recurrent kernel launch reads.
pub(super) struct RunArrays {
    slots_in: DeviceBuffer,
    slots_out: DeviceBuffer,
    starts: DeviceBuffer,
    counts: DeviceBuffer,
}

impl RunArrays {
    pub(super) fn new(card: &std::sync::Arc<crate::driver::Card>, runs: usize) -> R<Self> {
        Self::of(runs, |bytes| card.alloc(bytes.max(16)).map_err(fail))
    }

    /// The arrays for `runs` runs, each buffer of `buffer`.
    pub(super) fn of(runs: usize, buffer: impl Fn(usize) -> R<DeviceBuffer>) -> R<Self> {
        Ok(Self {
            slots_in: buffer(4 * runs)?,
            slots_out: buffer(4 * runs)?,
            starts: buffer(4 * runs)?,
            counts: buffer(4 * runs)?,
        })
    }

    pub(super) fn write(&self, runs: &[(u32, u32, u32, u32)]) -> R<()> {
        let column = |f: fn(&(u32, u32, u32, u32)) -> u32| -> Vec<u8> {
            runs.iter().flat_map(|r| f(r).to_le_bytes()).collect()
        };
        if runs.is_empty() {
            return Ok(());
        }
        self.slots_in.write(&column(|r| r.0)).map_err(fail)?;
        self.slots_out.write(&column(|r| r.1)).map_err(fail)?;
        self.starts.write(&column(|r| r.2)).map_err(fail)?;
        self.counts.write(&column(|r| r.3)).map_err(fail)?;
        Ok(())
    }
}

/// A seat whose run is verified and not yet committed.
#[derive(Clone, Copy)]
struct Pending {
    first: u32,
    set: usize,
    start: u32,
    len: u32,
}

/// The shadow lanes, the saved sets and the pending seats of one engine.
pub(super) struct VerifyState {
    /// **The one allocation every shadow and saved buffer below is a range of** (the 3090's audit: 384 allocations of
    /// 920,911,872 B asked held 1,107,296,256 B, each rounded to the driver's granule on its own).
    _arena: DeviceBuffer,
    shadow_window: Vec<DeviceBuffer>,
    shadow_state: Vec<DeviceBuffer>,
    sets: [SavedSet; VERIFY_SAVED_SETS],
    /// The arrays of a pass: runs that fold in place, runs that walk a shadow lane.
    pass: [RunArrays; 2],
    /// The arrays of a replay, by saved set.
    replay: [RunArrays; 2],
    /// **The lanes, as the shared record table's `Lane` kind** (ADR-0069 step 4b): which seat holds which lane, the free
    /// ones lowest first, taken all or none for a verify pass. Bookkeeping alone: every lane is a range of [`Self::_arena`],
    /// allocated at the seal ([`lane_table`]); [`VerifyLanes::PerPass`] while [`VERIFY_LANES_ARE_RECORDS`] is off.
    lanes: VerifyLanes,
    pending: HashMap<u32, Pending>,
}

/// **The verify lanes of an engine of `seats` seat ids holding `lanes` lanes, as the shared record table** (ADR-0069 step
/// 4b, `tenta_pool_runtime::PoolRecords`'s `Lane` kind): a counted table of `lanes` slots, no lane a record of `P` (the
/// rule names no granule and no lane charge: the lanes are one allocation made at the seal, which the `verify-lanes` plan
/// role prices beside the pool). **Lanes as records of `P`** (ruling 3: a lane riding a drafting seat's promise) wait for
/// the serving part: the rule's `lane` charge and the one-budget caps are where they switch on.
#[must_use]
pub(super) fn lane_table(seats: usize, lanes: usize) -> PoolRecords {
    PoolRecords::new(
        seats,
        RecordCaps::counted(0, 0, lanes, 0),
        RecordRule::default(),
    )
}

/// **Takes a lane for each of `seats` at once** (the seats of a verify pass's runs of more than one token, in run
/// order): every lane or none, answered in order; a seat outside the ids is refused as the pass's page take refuses it,
/// and too few free lanes are `no free verification lane`.
fn take_pass_lanes(lanes: &mut PoolRecords, seats: &[usize]) -> R<Vec<usize>> {
    if let Some(&outside) = seats.iter().find(|&&seat| seat >= lanes.seats()) {
        return Err(EngineError(format!("seat {outside} is outside the limits")));
    }
    lanes
        .take_lanes(seats)
        .map(|taken| taken.into_iter().map(|lane| lane as usize).collect())
        .map_err(|_| EngineError("no free verification lane".into()))
}

/// **Whether the verify lanes are records of `P` riding their seats' promises** (ADR-0069 step 4b's serving part, the
/// coordinator's ruling 3 of 2026-11-22), **switched off**: the policy is built here ([`VerifyLanes::WithPromise`], a lane
/// taken once at a drafting seat's promise, held across every verify pass and commit of its request, given back as a
/// spare when the promise ends, never taken per pass), and the figures with it ([`verify_lane_record_bytes`],
/// [`verify_fixed_bytes`], the working set's and the seat records' pricing in `plugin::placement`), but **the device half
/// is not**: today every lane is a range of one allocation laid out layer-major (each delta layer's shadow window and
/// state are `lanes` consecutive lane ranges, which the recurrent kernels index by lane), so one lane is 2 x delta-layers
/// ranges, none a whole granule, and mapping a lane alone needs either a lane-major layout (a kernel argument's stride, a
/// PTX change) or granules shared between neighbouring lanes. Either needs a card to hold the bits and the 4090's tight-P
/// cell to measure (commit 200fcf9f8 reverted shadows as records once: 51.5 against 251.4 tok/s), so the engine builds
/// [`VerifyLanes::PerPass`] until both are done. `false` is the behaviour before step 4b, word for word.
pub const VERIFY_LANES_ARE_RECORDS: bool = false;

/// **The bytes one verify lane takes as a record of `P`**: a copy of one seat's recurrent state, every delta layer's shadow
/// window (`f32`) and state (`state_value_bytes` a value), in whole [`ALLOCATION_GRANULE`]s (one lane-major run); zero for a
/// model with no recurrence. What `Pricing::seat_records`'s `verify` answers once the lanes are records.
#[must_use]
pub const fn verify_lane_record_bytes(shape: &EngineShape, state_value_bytes: u32) -> u64 {
    let deltas = delta_layers(shape) as u64;
    if deltas == 0 {
        return 0;
    }
    let window = shape.taps as u64 * channels(shape) as u64 * 4;
    let state = shape.value_heads as u64
        * shape.width as u64
        * shape.width as u64
        * state_value_bytes as u64;
    (deltas * (window + state)).div_ceil(ALLOCATION_GRANULE) * ALLOCATION_GRANULE
}

/// **The verify allocation's part that never grows with the lanes**: the [`VERIFY_SAVED_SETS`] saved sets and the run
/// arrays, in whole [`ALLOCATION_GRANULE`]s; what the working set prices of the verify once the lanes are records of `P`
/// ([`VERIFY_LANES_ARE_RECORDS`]). Zero where the engine never verifies (`verifies` false).
#[must_use]
pub const fn verify_fixed_bytes(
    shape: &EngineShape,
    verifies: bool,
    max_rows: usize,
    state_value_bytes: u32,
) -> u64 {
    if !verifies {
        return 0;
    }
    // the whole allocation of one lane less that lane's own ranges
    let one = verify_bytes(shape, 1, max_rows, state_value_bytes);
    let deltas = delta_layers(shape) as u64;
    let deltas = if deltas == 0 { 1 } else { deltas };
    let window = shape.taps as u64 * channels(shape) as u64 * 4;
    let state = shape.value_heads as u64
        * shape.width as u64
        * shape.width as u64
        * state_value_bytes as u64;
    let lane = deltas * (lane_range(window) + lane_range(state));
    (one.saturating_sub(lane)).div_ceil(ALLOCATION_GRANULE) * ALLOCATION_GRANULE
}

/// **The lanes' device while every lane is a range of the seal's one allocation** (the device half of ruling 3 is not
/// built, [`VERIFY_LANES_ARE_RECORDS`]): a lane is always backed, so a map is answered mapped and an unmap frees nothing
/// (the lane stays a spare, as the ordinary `BUSY` leaves one).
struct ArenaLanes;

impl tenta_pool_runtime::DeviceErrors for ArenaLanes {
    type Error = EngineError;

    fn pool_refusal(refusal: tenta_pool_runtime::PoolRefusal) -> EngineError {
        EngineError(refusal.to_string())
    }

    fn is_ordinary_busy(_error: &EngineError) -> bool {
        false
    }

    fn torn(error: EngineError) -> EngineError {
        error
    }
}

impl RecordDevice for ArenaLanes {
    fn map_record(
        &mut self,
        _ask: tenta_pool_runtime::RecordAsk<'_>,
    ) -> R<tenta_pool_runtime::RecordMapped> {
        Ok(tenta_pool_runtime::RecordMapped::Mapped)
    }

    fn resize_record(
        &mut self,
        _ask: tenta_pool_runtime::RecordResize<'_>,
    ) -> R<tenta_pool_runtime::RecordMapped> {
        Err(EngineError("a verify lane is never resized".into()))
    }

    fn unmap_record(&mut self, _slot: tenta_pool_runtime::RecordSlot) -> R<u64> {
        Ok(0)
    }

    fn zero_record(&mut self, _slot: tenta_pool_runtime::RecordSlot) -> R<()> {
        Ok(())
    }
}

/// **What the working set prices of the verify**: the whole allocation of `lanes` lanes ([`verify_bytes`]), or, where
/// the lanes are records of `P` (`lanes_in_p`: [`VERIFY_LANES_ARE_RECORDS`] under one byte budget), its fixed part alone
/// ([`verify_fixed_bytes`]), every lane priced by the seat whose promise holds it.
#[must_use]
pub const fn verify_working_bytes(
    shape: &EngineShape,
    lanes: usize,
    max_rows: usize,
    state_value_bytes: u32,
    lanes_in_p: bool,
) -> u64 {
    if lanes_in_p {
        verify_fixed_bytes(shape, lanes > 0, max_rows, state_value_bytes)
    } else {
        verify_bytes(shape, lanes, max_rows, state_value_bytes)
    }
}

/// **An engine's verify lanes** (ADR-0069 step 4b, the shared `Lane` kind): the road a verify pass finds its lanes by.
#[derive(Clone)]
pub(super) enum VerifyLanes {
    /// **Today's road**: a counted table of the lanes made at the seal; a pass takes a free lane for each run of more than
    /// one token, all or none, and its commit or cancel gives it back.
    PerPass(PoolRecords),
    /// **Ruling 3's road** (built, switched off: [`VERIFY_LANES_ARE_RECORDS`]): every lane a record of `P` (the table's
    /// rule its granule and lane charge, no cap but `P`), taken once at a drafting seat's promise
    /// ([`Self::note_promise`]) and held with it, so a pass never takes one and a commit gives none back; the promise's end
    /// gives it back, kept mapped as a spare (ruling 2). The promise holds its lane ahead in the shared demand
    /// (`PoolRecords::records_still_wanted`, a lane mandatory beside a drafting promise).
    WithPromise(PoolRecords),
}

impl VerifyLanes {
    /// **Ruling 3's lanes** for `seats` seat ids, each lane `lane_bytes` charged in whole `granule`s.
    pub(super) fn with_promise(seats: usize, lane_bytes: u64, granule: u64) -> Self {
        Self::WithPromise(PoolRecords::new(
            seats,
            RecordCaps::ONE_BUDGET,
            RecordRule {
                granule: Some(granule),
                lane: Some(lane_bytes.div_ceil(granule.max(1)) * granule.max(1)),
                ..RecordRule::default()
            },
        ))
    }

    /// The shared table.
    pub(super) const fn table(&self) -> &PoolRecords {
        match self {
            Self::PerPass(table) | Self::WithPromise(table) => table,
        }
    }

    /// **The lanes a pass of `seats` (its runs of more than one token) finds, in order**: on [`Self::PerPass`] a free lane
    /// taken for each, all or none (`no free verification lane`); on [`Self::WithPromise`] each seat's own lane, held with
    /// its promise (a seat that holds none is `no free verification lane` too: its promise took none), nothing taken. A seat
    /// outside the ids is `seat N is outside the limits`.
    ///
    /// # Errors
    /// As named.
    pub(super) fn pass_lanes(&mut self, seats: &[usize]) -> R<Vec<usize>> {
        match self {
            Self::PerPass(table) => take_pass_lanes(table, seats),
            Self::WithPromise(table) => {
                if let Some(&outside) = seats.iter().find(|&&seat| seat >= table.seats()) {
                    return Err(EngineError(format!("seat {outside} is outside the limits")));
                }
                seats
                    .iter()
                    .map(|&seat| {
                        table
                            .slot(RecordKind::Lane, seat)
                            .filter(|_| table.backed(RecordKind::Lane, seat))
                            .map(|lane| lane as usize)
                            .ok_or_else(|| EngineError("no free verification lane".into()))
                    })
                    .collect()
            }
        }
    }

    /// Whether a pass of `seats` finds its lanes ([`Self::pass_lanes`] on a copy), nothing taken.
    pub(super) fn serves(&self, seats: &[usize]) -> bool {
        self.clone().pass_lanes(seats).is_ok()
    }

    /// **A pending run of `seat` is committed or cancelled**: on [`Self::PerPass`] its lane goes back; on
    /// [`Self::WithPromise`] the seat keeps it for its next pass.
    pub(super) fn settle(&mut self, seat: usize) {
        if let Self::PerPass(table) = self {
            let _ = table.give(RecordKind::Lane, seat);
        }
    }

    /// **`seat`'s promise stands (`drafting`: it may verify) or ends**, on [`Self::WithPromise`]: a drafting promise marks
    /// the seat promised and its lane riding (so the shared demand holds the lane ahead) and takes its lane now through
    /// `device` (a spare first, no map), answering whether the seat holds one; a promise ended (or one that does not
    /// draft) gives the lane back, kept mapped as a spare. Nothing on [`Self::PerPass`] (`true`).
    ///
    /// # Errors
    /// The device's refusal that is not a want of room.
    pub(super) fn note_promise<D: RecordDevice>(
        &mut self,
        device: &mut D,
        seat: usize,
        drafting: bool,
    ) -> Result<bool, D::Error> {
        let Self::WithPromise(table) = self else {
            return Ok(true);
        };
        if seat >= table.seats() {
            return Ok(false);
        }
        if !drafting {
            table.promise(seat, false);
            let _ = table.give(RecordKind::Lane, seat);
            return Ok(true);
        }
        table.promise(seat, true);
        table.hold_ahead(seat, true);
        let bytes = table.rule().lane.unwrap_or(0);
        let parts = [RecordPart {
            place: RecordPlace::Card(0),
            bytes,
        }];
        Ok(matches!(
            table.take_mapped(device, RecordKind::Lane, seat, &parts, (bytes, bytes))?,
            TakeOutcome::Taken { .. }
        ))
    }

    /// The lanes free by count (a pass could take them on [`Self::PerPass`]; the lanes held with no pending run on
    /// [`Self::WithPromise`] are their seats', not free).
    pub(super) fn free(&self) -> usize {
        self.table().takeable(RecordKind::Lane)
    }
}

/// What the layer loop needs to know about the pass it is running.
pub(super) struct PassPlan {
    set: usize,
    in_place: usize,
    shadow: usize,
}

/// **The driver's granule of one large allocation** (2 MiB on every card measured: the verify lanes' one allocation of
/// 920,911,872 B asked held 922,746,880 on the 3090).
pub const ALLOCATION_GRANULE: u64 = 2 << 20;

/// The bytes one buffer of `bytes` takes in the verify lanes' allocation: its range, aligned to 256 bytes.
const fn lane_range(bytes: u64) -> u64 {
    let bytes = if bytes < 16 { 16 } else { bytes };
    bytes.div_ceil(256) * 256
}

/// Bytes of shadow window and state and of saved inputs an engine of `shape` whose steps carry at most `max_rows`
/// rows holds for `lanes` lanes, the recurrent state stored in `state_value_bytes` bytes a value (the window stays
/// `f32`): the one allocation [`Engine::enable_verify`] makes (every buffer a range of it, aligned to 256 bytes),
/// rounded to the driver's [`ALLOCATION_GRANULE`] as the card holds it, for the placement ledger to charge. The saved
/// sets hold [`verify_pass_rows`] rows. No lane is no verification and no bytes.
#[must_use]
pub const fn verify_bytes(
    shape: &EngineShape,
    lanes: usize,
    max_rows: usize,
    state_value_bytes: u32,
) -> u64 {
    if lanes == 0 {
        return 0;
    }
    let rows = verify_pass_rows(max_rows);
    let deltas = delta_layers(shape) as u64;
    let window = shape.taps as u64 * channels(shape) as u64 * 4;
    let state = shape.value_heads as u64
        * shape.width as u64
        * shape.width as u64
        * state_value_bytes as u64;
    let saved = lane_range(rows as u64 * channels(shape) as u64 * 4)
        + 2 * lane_range(rows as u64 * coefficient_rows(shape) as u64 * 4);
    let lane = lane_range(lanes as u64 * window) + lane_range(lanes as u64 * state);
    let deltas = if deltas == 0 { 1 } else { deltas };
    // the pass's and the replay's two sets of run arrays, four arrays each
    let runs = 16 * lane_range(4 * rows as u64);
    (deltas * (lane + VERIFY_SAVED_SETS as u64 * saved) + runs).div_ceil(ALLOCATION_GRANULE)
        * ALLOCATION_GRANULE
}

/// The delta layers of `shape`: every layer but each `interval`-th (the full-attention ones).
const fn delta_layers(shape: &EngineShape) -> usize {
    let mut count = 0;
    let mut layer = 0;
    while layer < shape.layers {
        if (layer + 1) % shape.interval != 0 {
            count += 1;
        }
        layer += 1;
    }
    count
}

impl Engine {
    /// The bytes the verify lanes' one allocation holds (`None` before [`Self::enable_verify`]).
    #[must_use]
    pub fn verify_allocation_bytes(&self) -> Option<usize> {
        self.verify.as_ref().map(|state| state._arena.len())
    }

    /// Allocates `lanes` shadow lanes and the [`VERIFY_SAVED_SETS`] saved sets, so runs of more than one token can be verified (at
    /// most `lanes` seats pending at once). The lanes are shared by the seats: a run of more than one token takes a
    /// free one at its verify and gives it back at its commit or cancel. A second call keeps the first's lanes.
    ///
    /// # Errors
    /// No lanes, or a driver refusal.
    pub fn enable_verify(&mut self, lanes: usize) -> R<()> {
        if lanes == 0 {
            return Err(EngineError("verification needs at least one lane".into()));
        }
        if self.verify.is_some() {
            return Ok(());
        }
        let shape = self.shape;
        let rows = verify_pass_rows(self.limits.max_rows);
        let (window, state) = (
            (shape.taps * channels(&shape)) as usize * 4,
            self.state_bytes_per_seat(),
        );
        let deltas = self
            .layers
            .iter()
            .filter(|layer| matches!(layer.mixer, Mixer::Delta { .. }))
            .count();
        // every buffer is a range of one allocation, each range aligned to 256 bytes
        let align = |bytes: usize| bytes.max(16).next_multiple_of(256);
        // the allocation is the working set's price of it, so the card holds what the plan charged
        let priced = verify_bytes(
            &shape,
            lanes,
            self.limits.max_rows,
            self.state_format.bytes(),
        );
        let arena = self
            .card
            .alloc(usize::try_from(priced).map_err(fail)?)
            .map_err(fail)?;
        let next = std::cell::Cell::new(0usize);
        let buffer = |bytes: usize| -> R<DeviceBuffer> {
            let at = next.get();
            next.set(at + align(bytes));
            arena.alias(at, bytes.max(16)).map_err(fail)
        };
        let set = || -> R<SavedSet> {
            let mut set = SavedSet {
                mixed: Vec::new(),
                alpha: Vec::new(),
                beta: Vec::new(),
            };
            for _ in 0..deltas {
                set.mixed
                    .push(buffer(rows * channels(&shape) as usize * 4)?);
                set.alpha
                    .push(buffer(rows * coefficient_rows(&shape) as usize * 4)?);
                set.beta
                    .push(buffer(rows * coefficient_rows(&shape) as usize * 4)?);
            }
            Ok(set)
        };
        let mut shadow_window = Vec::new();
        let mut shadow_state = Vec::new();
        for _ in 0..deltas {
            shadow_window.push(buffer(lanes * window)?);
            shadow_state.push(buffer(lanes * state)?);
        }
        let sets = [set()?, set()?];
        let (pass, replay) = (
            [RunArrays::of(rows, buffer)?, RunArrays::of(rows, buffer)?],
            [RunArrays::of(rows, buffer)?, RunArrays::of(rows, buffer)?],
        );
        self.verify = Some(VerifyState {
            _arena: arena,
            shadow_window,
            shadow_state,
            sets,
            pass,
            replay,
            lanes: if VERIFY_LANES_ARE_RECORDS && self.is_one_budget() {
                VerifyLanes::with_promise(
                    self.limits.seats,
                    verify_lane_record_bytes(&shape, self.state_format.bytes()),
                    ALLOCATION_GRANULE,
                )
            } else {
                VerifyLanes::PerPass(lane_table(self.limits.seats, lanes))
            },
            pending: HashMap::new(),
        });
        Ok(())
    }

    /// **The bytes one seat's verify lane takes from `P`**: a lane is a record of `P` only on ruling 3's road
    /// ([`VERIFY_LANES_ARE_RECORDS`] under the one byte budget); zero on today's road and before [`Self::enable_verify`].
    #[must_use]
    pub fn verify_lane_record(&self) -> u64 {
        match self.verify.as_ref().map(|state| &state.lanes) {
            Some(VerifyLanes::WithPromise(_)) => {
                verify_lane_record_bytes(&self.shape, self.state_format.bytes())
            }
            _ => 0,
        }
    }

    /// **Seat `slot`'s promise stands, a drafting one (`drafting`: the seat may verify), or ends** (ruling 3's road,
    /// [`VERIFY_LANES_ARE_RECORDS`]): a drafting promise takes the seat's lane now and holds it until the promise ends,
    /// which gives it back as a spare. Answers whether the seat holds a lane after the word; `true` and nothing done on
    /// today's road (a pass takes its lanes) and before [`Self::enable_verify`].
    pub fn verify_note_promise(&mut self, slot: usize, drafting: bool) -> bool {
        let Some(state) = self.verify.as_mut() else {
            return true;
        };
        state
            .lanes
            .note_promise(&mut ArenaLanes, slot, drafting)
            .unwrap_or(false)
    }

    /// The verify lanes no pending run holds, or `None` before [`Self::enable_verify`].
    #[must_use]
    pub fn free_verify_lanes(&self) -> Option<usize> {
        self.verify.as_ref().map(|v| v.lanes.free())
    }

    /// Whether seat `slot` has a verified run waiting for its commit.
    #[must_use]
    pub fn verify_pending(&self, slot: u32) -> bool {
        self.verify
            .as_ref()
            .is_some_and(|v| v.pending.contains_key(&slot))
    }

    /// **One pass over the runs**, rows in run order then token order, every row's logits left for
    /// [`Engine::logits`]. A run of one token folds its seat in place; a longer run leaves the seat's real state as it
    /// was and is pending until [`Self::commit_verified`] (or [`Self::cancel_verify`]).
    ///
    /// # Errors
    /// Verification not enabled, a seat named twice or already pending, no free lane, a run outside
    /// 1..=[`VERIFY_MAX_TOKENS`] tokens, more rows than [`VERIFY_PASS_ROWS`] or the limits, a position past the block
    /// table, or a driver refusal.
    pub fn verify_step(&mut self, runs: &[SpeculativeRun]) -> R<()> {
        let rows_total: usize = runs.iter().map(|r| r.tokens.len()).sum();
        let Some(state) = self.verify.as_ref() else {
            return Err(EngineError("verification is not enabled".into()));
        };
        if rows_total > VERIFY_PASS_ROWS {
            return Err(EngineError(format!(
                "{rows_total} rows: a verify pass carries at most {VERIFY_PASS_ROWS} (VERIFY_PASS_ROWS)"
            )));
        }
        if runs.is_empty()
            || rows_total == 0
            || rows_total > self.limits.max_rows
            || rows_total > self.limits.logit_rows()
        {
            return Err(EngineError(format!(
                "{rows_total} rows do not fit a verify pass of at most {}",
                self.limits.logit_rows()
            )));
        }
        let mut named = std::collections::HashSet::new();
        let mut lanes_needed = 0;
        for run in runs {
            if run.tokens.is_empty() || run.tokens.len() > VERIFY_MAX_TOKENS {
                return Err(EngineError("a run of 1 to 32 tokens".into()));
            }
            if !named.insert(run.slot) || state.pending.contains_key(&run.slot) {
                return Err(EngineError(format!(
                    "seat {} is named twice or already pending",
                    run.slot
                )));
            }
            if run.tokens.len() > 1 {
                lanes_needed += 1;
            }
        }
        let multi: Vec<usize> = runs
            .iter()
            .filter(|run| run.tokens.len() > 1)
            .map(|run| run.slot as usize)
            .collect();
        debug_assert_eq!(multi.len(), lanes_needed);
        if !state.lanes.serves(&multi) {
            return Err(EngineError("no free verification lane".into()));
        }
        let used = [0, 1].map(|set| state.pending.values().any(|p| p.set == set));
        let set = if !used[0] {
            0
        } else if !used[1] {
            1
        } else {
            return Err(EngineError("two verify passes are still pending".into()));
        };

        let mut rows = Vec::with_capacity(rows_total);
        let mut in_place = Vec::new();
        let mut shadow = Vec::new();
        let mut assigned = Vec::new();
        // the pass's lanes are taken on a copy of the table, all or none, kept only once the pass ran (held with the
        // promise, ruling 3's road, nothing is taken)
        let mut lanes = state.lanes.clone();
        let mut taken = lanes.pass_lanes(&multi)?.into_iter();
        for run in runs {
            let start = rows.len() as u32;
            for (i, token) in run.tokens.iter().enumerate() {
                rows.push(StepRow {
                    slot: run.slot,
                    token: *token,
                    position: run.first + i as u32,
                });
            }
            let len = run.tokens.len() as u32;
            if len == 1 {
                let page = self.page_for(run.slot as usize)? as u32;
                in_place.push((page, page, start, 1));
            } else {
                let lane = taken
                    .next()
                    .ok_or_else(|| EngineError("no free lane".into()))?;
                shadow.push((
                    self.page_for(run.slot as usize)? as u32,
                    lane as u32,
                    start,
                    len,
                ));
                assigned.push((
                    run.slot,
                    Pending {
                        first: run.first,
                        set,
                        start,
                        len,
                    },
                ));
            }
        }
        self.drop_cut_before(false, &rows);
        self.choose_table_stride(false);
        // a verify pass takes no prompt tiles
        self.begin_streamed_step(&rows, true)?;
        self.write_rows(&rows, 1)?;
        let state = self.verify.as_ref().ok_or("verification state")?;
        state.pass[0].write(&in_place)?;
        state.pass[1].write(&shadow)?;
        self.verify_plan = Some(PassPlan {
            set,
            in_place: in_place.len(),
            shadow: shadow.len(),
        });
        self.last_per_seat = 1;
        let launched = self.launches(rows.len() as u32, 1);
        self.verify_plan = None;
        launched?;
        self.settle()?;
        let state = self.verify.as_mut().ok_or("verification state")?;
        state.lanes = lanes;
        state.pending.extend(assigned);
        // the drafter's context follows every row of the pass, tentatively, as the target's keys do
        let mut follow = Vec::with_capacity(runs.len());
        let mut row = 0;
        for run in runs {
            follow.push(super::dflash::ContextRun {
                slot: run.slot as usize,
                first: run.first as usize,
                count: run.tokens.len(),
                row,
            });
            row += run.tokens.len();
        }
        self.dflash_follow(&follow);
        let chosen: Vec<(usize, usize, usize)> = runs
            .iter()
            .map(|run| (run.slot as usize, run.first as usize, run.tokens.len()))
            .collect();
        self.dflash_note_selected(&chosen);
        Ok(())
    }

    /// **Keeps `kept` tokens of each named pending run** (`kept <= len`): the real window and state become the state
    /// after those tokens, replayed from the saved inputs. A seat that is not pending (a run of one token) is refused.
    ///
    /// # Errors
    /// A seat not pending, `kept` past its run, or a driver refusal.
    pub fn commit_verified(&mut self, commits: &[(u32, usize)]) -> R<()> {
        self.forget_interior();
        let state = self
            .verify
            .as_ref()
            .ok_or_else(|| EngineError("verification is not enabled".into()))?;
        let mut by_set: [Vec<(u32, u32, u32, u32)>; 2] = [Vec::new(), Vec::new()];
        let mut seen = std::collections::HashSet::new();
        for (slot, kept) in commits {
            let pending = state
                .pending
                .get(slot)
                .ok_or_else(|| EngineError(format!("seat {slot} has no pending run")))?;
            if *kept > pending.len as usize || !seen.insert(*slot) {
                return Err(EngineError(format!(
                    "seat {slot} keeps {kept} of {} or is named twice",
                    pending.len
                )));
            }
            if *kept > 0 {
                let page = self.page_for(*slot as usize)? as u32;
                by_set[pending.set].push((page, page, pending.start, *kept as u32));
            }
        }
        for (set, runs) in by_set.iter().enumerate() {
            if runs.is_empty() {
                continue;
            }
            let state = self.verify.as_ref().ok_or("verification state")?;
            state.replay[set].write(runs)?;
            self.replay(set, runs.len() as u32)?;
        }
        self.card.synchronize().map_err(fail)?;
        let state = self.verify.as_mut().ok_or("verification state")?;
        let mut cut = Vec::with_capacity(commits.len());
        for (slot, kept) in commits {
            if let Some(pending) = state.pending.remove(slot) {
                state.lanes.settle(*slot as usize);
                cut.push((*slot as usize, pending.first as usize, *kept));
            }
        }
        for (slot, first, kept) in cut {
            self.dflash_commit(slot, first, kept);
        }
        Ok(())
    }

    /// Drops seat `slot`'s pending run without keeping any of it: the real state is as it was before the run.
    pub fn cancel_verify(&mut self, slot: u32) {
        if let Some(state) = self.verify.as_mut()
            && state.pending.remove(&slot).is_some()
        {
            state.lanes.settle(slot as usize);
        }
    }

    /// The recurrent layers over the first `counts` rows of the runs in replay set `set`'s arrays, from the inputs
    /// that set saved, onto the real window and state.
    fn replay(&self, set: usize, runs: u32) -> R<()> {
        let state = self.verify.as_ref().ok_or("verification state")?;
        let arrays = &state.replay[set];
        let shape = self.shape;
        let mut delta_index = 0;
        for layer in &self.layers {
            let Mixer::Delta {
                conv,
                a,
                dt_bias,
                norm,
                window,
                state: recurrent,
                ..
            } = &layer.mixer
            else {
                continue;
            };
            let saved = &state.sets[set];
            launch_runs(
                &self.kernels,
                &shape,
                arrays,
                runs,
                &LayerInputs {
                    mixed: &saved.mixed[delta_index],
                    alpha: &saved.alpha[delta_index],
                    beta: &saved.beta[delta_index],
                    z: &self.buffers.z,
                    conv_out: &self.buffers.conv_out,
                    attended: &self.buffers.attended,
                    conv,
                    a,
                    dt_bias,
                    norm,
                },
                (window, window),
                (recurrent, recurrent),
                &self.stream,
            )?;
            delta_index += 1;
        }
        Ok(())
    }
}

/// One convolution and one recurrence launch over `runs` runs of `arrays`, reading the window and state of the first
/// buffer of each pair and writing the second.
#[allow(clippy::too_many_arguments)]
pub(super) fn launch_runs(
    kernels: &Kernels,
    shape: &EngineShape,
    arrays: &RunArrays,
    runs: u32,
    inputs: &LayerInputs<'_>,
    windows: (&DeviceBuffer, &DeviceBuffer),
    states: (&DeviceBuffer, &DeviceBuffer),
    stream: &Stream,
) -> R<()> {
    let ch = channels(shape);
    let c = super::recurrence::conv_launch_config(runs, ch).ok_or("conv launch")?;
    kernels.conv_runs.launch(
        c.grid,
        c.block,
        0,
        &[
            Arg::Ptr(inputs.mixed),
            Arg::Ptr(windows.0),
            Arg::Ptr(windows.1),
            Arg::Ptr(&arrays.slots_in),
            Arg::Ptr(&arrays.slots_out),
            Arg::Ptr(&arrays.starts),
            Arg::Ptr(&arrays.counts),
            Arg::Ptr(inputs.conv),
            Arg::Ptr(inputs.conv_out),
            Arg::U32(shape.taps),
            Arg::U32(ch),
            Arg::U32(runs),
        ],
        Some(stream),
    )?;
    let d = super::recurrence::delta_launch_config(runs, shape.value_heads, shape.width)
        .ok_or("delta launch")?;
    kernels.delta_runs.launch(
        d.grid,
        d.block,
        0,
        &[
            Arg::Ptr(inputs.conv_out),
            Arg::Ptr(inputs.z),
            Arg::Ptr(inputs.alpha),
            Arg::Ptr(inputs.beta),
            Arg::Ptr(inputs.dt_bias),
            Arg::Ptr(inputs.a),
            Arg::Ptr(inputs.norm),
            Arg::Ptr(states.0),
            Arg::Ptr(states.1),
            Arg::Ptr(&arrays.slots_in),
            Arg::Ptr(&arrays.slots_out),
            Arg::Ptr(&arrays.starts),
            Arg::Ptr(&arrays.counts),
            Arg::Ptr(inputs.attended),
            Arg::U32(shape.value_heads),
            Arg::U32(shape.key_heads),
            Arg::U32(runs),
            Arg::U32(coefficient_rows(shape)),
            super::f(shape.eps),
            super::f(1.0 / (shape.width as f32).sqrt()),
        ],
        Some(stream),
    )?;
    Ok(())
}

/// The buffers delta layer `delta_index`'s three products write in the pass `plan` describes: the saved set's, so the
/// commit can replay from them.
pub(super) fn pass_buffers<'a>(
    state: &'a VerifyState,
    plan: &PassPlan,
    delta_index: usize,
) -> LayerSaved<'a> {
    let saved = &state.sets[plan.set];
    LayerSaved {
        mixed: &saved.mixed[delta_index],
        alpha: &saved.alpha[delta_index],
        beta: &saved.beta[delta_index],
    }
}

/// Runs the recurrent layer of a verify pass over both classes of runs: those that fold in place, then those that walk
/// a shadow lane.
#[allow(clippy::too_many_arguments)]
pub(super) fn launch_pass_runs(
    kernels: &Kernels,
    shape: &EngineShape,
    state: &VerifyState,
    plan: &PassPlan,
    delta_index: usize,
    inputs: &LayerInputs<'_>,
    window: &DeviceBuffer,
    recurrent: &DeviceBuffer,
    stream: &Stream,
) -> R<()> {
    if plan.in_place > 0 {
        launch_runs(
            kernels,
            shape,
            &state.pass[0],
            plan.in_place as u32,
            inputs,
            (window, window),
            (recurrent, recurrent),
            stream,
        )?;
    }
    if plan.shadow > 0 {
        launch_runs(
            kernels,
            shape,
            &state.pass[1],
            plan.shadow as u32,
            inputs,
            (window, &state.shadow_window[delta_index]),
            (recurrent, &state.shadow_state[delta_index]),
            stream,
        )?;
    }
    Ok(())
}

/// The buffers a delta layer's three products write in a verify pass (they are the saved set's, so the commit can
/// replay from them).
pub(super) struct LayerSaved<'a> {
    pub mixed: &'a DeviceBuffer,
    pub alpha: &'a DeviceBuffer,
    pub beta: &'a DeviceBuffer,
}

/// What one delta layer's recurrent launches read.
pub(super) struct LayerInputs<'a> {
    pub mixed: &'a DeviceBuffer,
    pub alpha: &'a DeviceBuffer,
    pub beta: &'a DeviceBuffer,
    pub z: &'a DeviceBuffer,
    pub conv_out: &'a DeviceBuffer,
    pub attended: &'a DeviceBuffer,
    pub conv: &'a DeviceBuffer,
    pub a: &'a DeviceBuffer,
    pub dt_bias: &'a DeviceBuffer,
    pub norm: &'a DeviceBuffer,
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A verify pass takes its lanes all or none, lowest first, and a commit or a cancel gives a seat's back** (the
    /// shared `Lane` table, ADR-0069 step 4b): two lanes for four seats; a pass of three runs of more than one token is
    /// `no free verification lane` with nothing taken; a pass of two takes lanes 0 and 1 in run order; a seat outside the
    /// ids is refused by name with nothing taken; a lane given back is the next pass's, the lowest free first.
    ///
    /// **Mutation.** Keep the lanes a refused pass took, hand out the highest free lane, or skip the id check: this fails.
    #[test]
    fn a_verify_pass_takes_its_lanes_all_or_none_lowest_first() {
        let mut lanes = lane_table(4, 2);
        assert_eq!(lanes.takeable(RecordKind::Lane), 2);
        let refused = take_pass_lanes(&mut lanes, &[0, 1, 2]).expect_err("three runs, two lanes");
        assert_eq!(refused.0, "no free verification lane");
        assert_eq!(lanes.takeable(RecordKind::Lane), 2, "nothing taken");
        let outside = take_pass_lanes(&mut lanes, &[4]).expect_err("a seat outside the ids");
        assert_eq!(outside.0, "seat 4 is outside the limits");
        assert_eq!(lanes.held(RecordKind::Lane), 0);
        assert_eq!(
            take_pass_lanes(&mut lanes, &[3, 1]).expect("two lanes"),
            vec![0, 1]
        );
        assert_eq!(lanes.takeable(RecordKind::Lane), 0);
        assert_eq!(lanes.give(RecordKind::Lane, 1), Some(1), "seat 1 commits");
        assert_eq!(lanes.give(RecordKind::Lane, 3), Some(0), "seat 3 cancels");
        assert_eq!(
            take_pass_lanes(&mut lanes, &[2]).expect("a lane"),
            vec![0],
            "the lowest free lane"
        );
        assert_eq!(lanes.slot(RecordKind::Lane, 2), Some(0));
    }

    /// **No lane is a record of `P` yet**: the table's rule names no granule, so it wants nothing of the budget and holds
    /// no spare bytes, whatever the seats hold (the lanes are one allocation made at the seal).
    #[test]
    fn the_lanes_want_nothing_of_the_budget_until_they_are_records() {
        let mut lanes = lane_table(4, 2);
        lanes.promise(0, true);
        lanes.promise(1, true);
        assert_eq!(lanes.wanted(None, true, true), 0);
        take_pass_lanes(&mut lanes, &[0]).expect("a lane");
        let _ = lanes.give(RecordKind::Lane, 0);
        assert_eq!(lanes.spare_record_bytes(), 0);
        assert_eq!(lanes.wanted(None, true, true), 0);
    }

    /// **A scripted lane device**: a room in lanes past which a map is refused, and the maps and unmaps counted.
    #[derive(Default)]
    struct Lanes {
        room: usize,
        mapped: usize,
        maps: usize,
        unmaps: usize,
    }

    impl tenta_pool_runtime::DeviceErrors for Lanes {
        type Error = EngineError;

        fn pool_refusal(refusal: tenta_pool_runtime::PoolRefusal) -> EngineError {
            EngineError(refusal.to_string())
        }

        fn is_ordinary_busy(_error: &EngineError) -> bool {
            false
        }

        fn torn(error: EngineError) -> EngineError {
            error
        }
    }

    impl RecordDevice for Lanes {
        fn map_record(
            &mut self,
            _ask: tenta_pool_runtime::RecordAsk<'_>,
        ) -> R<tenta_pool_runtime::RecordMapped> {
            if self.mapped >= self.room {
                return Ok(tenta_pool_runtime::RecordMapped::NeedsRoom {
                    short: tenta_pool_runtime::Short::Device,
                });
            }
            self.mapped += 1;
            self.maps += 1;
            Ok(tenta_pool_runtime::RecordMapped::Mapped)
        }

        fn resize_record(
            &mut self,
            _ask: tenta_pool_runtime::RecordResize<'_>,
        ) -> R<tenta_pool_runtime::RecordMapped> {
            Err(EngineError("never".into()))
        }

        fn unmap_record(&mut self, _slot: tenta_pool_runtime::RecordSlot) -> R<u64> {
            self.mapped -= 1;
            self.unmaps += 1;
            Ok(LANE)
        }

        fn zero_record(&mut self, _slot: tenta_pool_runtime::RecordSlot) -> R<()> {
            Ok(())
        }
    }

    /// One lane's bytes in the tests: four granules.
    const LANE: u64 = 4 * ALLOCATION_GRANULE;

    /// **Ruling 3's road: a lane rides its drafting seat's promise and is never taken per pass** (the failure commit
    /// 200fcf9f8 reverted: a seat took a record every pass and lost it to the rings under a tight `P`, 51.5 against 251.4
    /// tok/s). A drafting promise maps its lane once; a hundred passes and commits of its runs map nothing and give
    /// nothing back; the promise holds its lane in the shared demand until it is mapped (a seat promised with no lane wants
    /// one lane, mandatory: the host's hold reserves it ahead); a seat whose promise took no lane is `no free verification
    /// lane` with nothing taken; the promise's end gives the lane back as a spare (ruling 2), which the next drafting
    /// promise takes with no map; room asked of the records unmaps the spare.
    ///
    /// **Mutation.** Take the lane per pass, give it back at the commit, or drop the lane from the promise's demand: this
    /// fails.
    #[test]
    fn a_lane_rides_its_drafting_promise_and_is_never_taken_per_pass() {
        let mut device = Lanes {
            room: 1,
            ..Lanes::default()
        };
        let mut lanes = VerifyLanes::with_promise(4, LANE, ALLOCATION_GRANULE);
        let wanted = |lanes: &VerifyLanes| lanes.table().records_still_wanted(None, false);
        assert_eq!(wanted(&lanes), 0, "no promise, no lane wanted");
        assert!(lanes.note_promise(&mut device, 0, true).expect("noted"));
        assert_eq!(
            (device.maps, wanted(&lanes)),
            (1, 0),
            "mapped once, wanting nothing more"
        );
        for _ in 0..100 {
            assert_eq!(lanes.pass_lanes(&[0]).expect("its lane"), vec![0]);
            lanes.settle(0);
        }
        assert_eq!(
            (device.maps, device.unmaps),
            (1, 0),
            "no pass and no commit moved the lane"
        );
        assert_eq!(
            lanes.table().slot(RecordKind::Lane, 0),
            Some(0),
            "held across the request"
        );
        // a second drafting promise the room cannot back: no lane, its demand holds one ahead
        assert!(!lanes.note_promise(&mut device, 1, true).expect("noted"));
        assert_eq!(
            wanted(&lanes),
            LANE,
            "the promise wants its lane, mandatory"
        );
        let refused = lanes.pass_lanes(&[0, 1]).expect_err("seat 1 holds no lane");
        assert_eq!(refused.0, "no free verification lane");
        assert!(!lanes.serves(&[1]));
        assert_eq!(
            lanes.pass_lanes(&[0]).expect("seat 0's"),
            vec![0],
            "nothing taken"
        );
        // seat 0's promise ends: its lane stays a spare, which seat 2's promise takes with no map
        assert!(lanes.note_promise(&mut device, 0, false).expect("noted"));
        assert_eq!(lanes.table().slot(RecordKind::Lane, 0), None);
        assert_eq!(lanes.table().spare_record_bytes(), LANE, "a spare");
        let _ = lanes.note_promise(&mut device, 1, false);
        assert!(lanes.note_promise(&mut device, 2, true).expect("noted"));
        assert_eq!(device.maps, 1, "the spare, with no map");
        assert!(lanes.note_promise(&mut device, 2, false).expect("noted"));
        let VerifyLanes::WithPromise(table) = &mut lanes else {
            unreachable!("ruling 3's road")
        };
        assert_eq!(
            table.give_back_all_spares(&mut device).expect("given"),
            LANE
        );
        assert_eq!(device.mapped, 0);
    }

    /// **Today's road is the one before step 4b's serving part** ([`VERIFY_LANES_ARE_RECORDS`] off): a pass takes its lanes,
    /// a settle gives them back, a promise moves nothing.
    #[test]
    fn todays_lanes_are_taken_by_the_pass_and_a_promise_moves_nothing() {
        let mut device = Lanes::default();
        let mut lanes = VerifyLanes::PerPass(lane_table(4, 2));
        assert!(lanes.note_promise(&mut device, 0, true).expect("nothing"));
        assert_eq!(device.maps, 0);
        assert_eq!(lanes.free(), 2);
        assert_eq!(lanes.pass_lanes(&[0, 1]).expect("two"), vec![0, 1]);
        assert_eq!(lanes.free(), 0);
        lanes.settle(0);
        lanes.settle(1);
        assert_eq!(lanes.free(), 2, "a settle gives the lanes back");
    }
}
