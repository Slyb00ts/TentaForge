// =============================================================================
// File: nano.rs
// Description: The Metal NemoChonk Nano engine: its seats' records in P, the reset of a seat, and the prompt and decode
//              rows of a step cut into passes over the sealed arena.
// Example: let engine = NanoEngine::of_resident(device, &metadata, bases, arena, seats)?;
// =============================================================================

//! A seat holds two kinds of record: the state of its 32 recurrent blocks, taken with its id, and extents of 2048
//! positions for its eight sparse blocks, taken as it is promised or grows. The state folds every row it saw, so a seat
//! starts at position zero or goes on where it stands.
//!
//! **The exact rows have one definition**, a prompt's and a decode step's alike ([`pass`]): their products are the serial
//! chain's bits in every form, the recurrence advances a row at a time, and the sparse attention runs on the host in
//! binary64. Where the plan asks for FP16 prompts and the matrix units read the file, **no pass has a turn of the host**
//! ([`on_device`]): a prompt row's matrices are the units' answers, a decode row's stay the chain's, and both route and
//! attend in `f32` on the device, so the decode rows of up to [`STEP_ROWS`] seats are one pass there. Either way a row's
//! bits follow from its seat's tokens and which of them are a prompt's, wherever a run is cut and whatever stands beside
//! it; the plan's `lone-decode-row` orders nothing here.

mod embed;
mod on_device;
mod pass;
mod plan;
mod products;
mod rows;
mod sparse;
mod tower;
mod turns;
#[cfg(test)]
mod turns_device_tests;
mod units;

use std::ops::Range;

use tenta_device::plugin::refusal::RefusalClass;
use tenta_device::plugin::repr::{RefusalReasonRepr, SeatAcquireRepr};
use tenta_execution_artifact::ResidentMetadata;
use tenta_schedule::image_rows::ImageCursor;
use tenta_schedule::nemochonk::{Crew, hand_out, prompt_cuts};

use crate::device::{MetalBuffer, MetalDevice};
use crate::error::MetalError;
use crate::kernels::NanoDelta;
use crate::nano_price::{
    EXTENT_BYTES, HISTORY_BYTES, LIMIT, MATRIX_BYTES, MODEL_WIDTH, RECURRENT_BLOCKS, ROWS,
    STEP_ROWS, STREAMS, VOCABULARY, extent_record_bytes, extents, slot, slot_words,
    state_record_bytes,
};
use crate::placement::{BatchRoom, CacheKind, METAL_BLOCK_POSITIONS, SeatFigures, SeatPlan};
use crate::platform::{PassAnswers, Pick};
use crate::refusal::{AppleRefusal, AppleResult};
use crate::seats::{RecordRoom, SeatPool};

use embed::Embedding;
pub(crate) use embed::Starts;
use on_device::NanoOnDevice;
use pass::{Asked, NanoHeld, Parts, Stop};
use plan::NanoPlan;
use products::NanoTiles;
use rows::NanoRows;
use sparse::Codes;
pub(crate) use tower::NanoTower;
use turns::{PassSpan, RowKind};

/// The blocks of sixteen positions the host counts, in an extent.
const EXTENT_BLOCKS: usize = LIMIT / METAL_BLOCK_POSITIONS as usize;

fn floats(bytes: &[u8]) -> Vec<f32> {
    let values = bytes.as_chunks::<4>().0.iter();
    values.map(|&word| f32::from_le_bytes(word)).collect()
}

fn words(values: impl IntoIterator<Item = u32>) -> Vec<u8> {
    values.into_iter().flat_map(u32::to_le_bytes).collect()
}

/// The process's shared host workers, leased for one hand-out at a time.
struct Workers;

impl Crew for Workers {
    fn each(&self, tasks: usize, work: &(dyn Fn(usize) + Sync)) {
        if tasks == 1 {
            return work(0);
        }
        tenta_cpu_simd::pool::WorkerPool::global()
            .lease_spanning(tenta_cpu_simd::MAX_SPANNING_PARTICIPANTS)
            .run(tasks, work);
    }
}

/// What a seat's records are worth.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum Standing {
    /// They hold the rows the seat holds.
    #[default]
    Whole,
    /// A value of one of its rows was not finite. Its rows have no number from there on, and every pick of them is the
    /// one that names no token.
    NoNumber,
    /// The device refused a pass that had begun, so they hold part of its rows.
    Broken,
}

#[derive(Default)]
struct Seat {
    /// A matrix and a convolution history for every recurrent block, or none while the seat's id is free.
    state: Vec<[MetalBuffer; 2]>,
    /// Whether a pass has written the state since it was last zero.
    written: bool,
    extents: Vec<MetalBuffer>,
    /// Positions whose extents stay through a cut.
    promised: usize,
    standing: Standing,
    /// What its prompt took of its tower seat's rows.
    images: ImageCursor,
}

impl Seat {
    /// What a pass takes of it.
    const fn held(&mut self) -> NanoHeld<'_> {
        NanoHeld {
            state: &mut self.state,
            extents: &mut self.extents,
        }
    }

    /// Its rows left the finite numbers at `place`.
    fn lose(&mut self, run: &SeatRun<'_>, place: &str) {
        eprintln!(
            "tenta-backend-apple-gpu: NemoChonk Nano: seat {} has no finite number at {place} in its positions {}..{}: \
             its rows answer no token until it starts again",
            run.seat,
            run.base,
            run.base + run.span.len()
        );
        self.standing = Standing::NoNumber;
    }
}

/// The rows of one seat in a pass, behind `base` positions: those of a step that start from `span` of it.
struct SeatRun<'a> {
    seat: usize,
    base: usize,
    starts: Starts<'a>,
    span: Range<usize>,
}

/// Row `row` of `logits` as every pick reads it, or the row of a seat with no number.
fn answered(logits: &[u8], suppressed: &[u32], row: Option<usize>) -> Vec<f32> {
    let Some(row) = row else {
        return vec![f32::NAN; VOCABULARY];
    };
    let mut row = floats(&logits[row * VOCABULARY * 4..][..VOCABULARY * 4]);
    for &token in suppressed {
        if let Some(logit) = row.get_mut(token as usize) {
            *logit = f32::NEG_INFINITY;
        }
    }
    row
}

/// The passes `first..end` runs in, each up to the next multiple of `rows`.
fn cuts(first: usize, end: usize, rows: usize) -> Vec<Range<usize>> {
    prompt_cuts(first..end, rows)
        .into_iter()
        .flatten()
        .collect()
}

/// Undo the packing in `fitted_blocks`. Each complete window needs its own final extent.
fn most_extents(seats: &SeatPlan) -> usize {
    let positions = METAL_BLOCK_POSITIONS as usize;
    let blocks = seats.window.div_ceil(positions);
    let complete = seats.pool_blocks / blocks;
    complete.min(seats.seats) * extents(seats.window)
        + extents((seats.pool_blocks % blocks) * positions)
}

/// Whether a refusal is a want of room the host resolves.
const fn is_short(refusal: &AppleRefusal) -> bool {
    matches!(
        refusal,
        AppleRefusal::BudgetShort { .. } | AppleRefusal::PoolShrunk { .. }
    )
}

/// Whether a device refused the units themselves, and not their memory.
const fn no_units(why: &MetalError) -> bool {
    matches!(
        why,
        MetalError::Compile(_)
            | MetalError::MissingFunction(_)
            | MetalError::Pipeline { .. }
            | MetalError::InvalidThreadgroup { .. }
            | MetalError::KernelSelfTest { .. }
    )
}

/// **Takes one record of `bytes` from the pool's budget**, its buffers of `sizes`: asked of the budget and of the device
/// before a buffer is made, charged once they all are. A refusal takes nothing.
fn take_record(
    pool: &mut SeatPool,
    device: &MetalDevice,
    bytes: u64,
    sizes: &[usize],
) -> AppleResult<Vec<MetalBuffer>> {
    let free = || crate::seats::device_can_give(device);
    pool.recover(free);
    if pool.record_room(bytes) != RecordRoom::Now {
        return Err(AppleRefusal::BudgetShort {
            asked: bytes,
            free: pool.budget().map_or(0, crate::seats::PoolBudget::free),
        });
    }
    pool.guard(bytes, free)?;
    let holding = pool.holding();
    let made = sizes
        .iter()
        .map(|&size| Ok(device.allocate_as(holding, size)?))
        .collect::<AppleResult<Vec<_>>>();
    let made = pool.backed(bytes, free, made)?;
    pool.hold_record(bytes)?;
    Ok(made)
}

/// How a load's passes run, and their slots. Passes run one at a time.
enum Passes {
    /// The exact rows', by [`slot`].
    Exact(Vec<MetalBuffer>),
    OnDevice(Box<NanoOnDevice>),
}

impl Passes {
    /// The logits the last pass left.
    fn logits(&self) -> &[u8] {
        match self {
            Self::Exact(room) => room[slot::LOGITS].as_bytes(),
            Self::OnDevice(own) => own.logits(),
        }
    }
}

/// One resident NemoChonk Nano model and its seats.
pub(crate) struct NanoEngine {
    parts: Parts,
    embedding: Embedding,
    passes: Passes,
    /// Whether the rows that follow are a prompt's.
    prompt_rows: bool,
    seats: Vec<Seat>,
    /// The seats' ids, held positions and step times, and the budget their records are charged to.
    pool: SeatPool,
    window: usize,
    pool_blocks: usize,
    /// The extents the pool's positions make, over every seat.
    most_extents: usize,
    page: u64,
    /// The tokens no pick answers.
    suppressed: Vec<u32>,
}

impl NanoEngine {
    /// **Cuts the engine** over a sealed arena whose weights and constants spans begin at `bases`. The arena is handed
    /// to every step again. `units` asks the prompt on the matrix units and says whether it must run there.
    ///
    /// # Errors
    ///
    /// A tensor the engine does not read, by name; a device whose matrix unit adds in another order; or its want of
    /// memory.
    pub(crate) fn of_resident(
        device: &MetalDevice,
        geometry: &[tenta_execution_artifact::NanoRowGeometry],
        metadata: &ResidentMetadata,
        bases: (usize, usize),
        arena: &MetalBuffer,
        seats: SeatPlan,
        units: Option<bool>,
    ) -> AppleResult<Self> {
        if seats.cache != CacheKind::Fp8 {
            return Err(AppleRefusal::PrecisionRefused(
                "NemoChonk Nano on the Apple GPU holds its keys, values and index in fp8-e4m3 and no other cache"
                    .to_owned(),
            ));
        }
        let page = crate::platform::page_bytes().ok_or(AppleRefusal::OutOfRange)?;
        let plan = NanoPlan::read(metadata, geometry, arena, bases)?;
        let embedding = Embedding::new(plan.embedding)?;
        let parts = Parts {
            tiles: NanoTiles::compile(device, &plan.matrices())?,
            rows: NanoRows::compile(device)?,
            delta: NanoDelta::compile(device)?,
            codes: Codes::new(),
            plan,
        };
        let on_device = match units {
            None => None,
            Some(required) => match NanoOnDevice::compile(device, &parts.plan, &parts.tiles) {
                Ok(own) => Some(Passes::OnDevice(Box::new(own))),
                Err(why) if !required && no_units(&why) => {
                    eprintln!(
                        "tenta-backend-apple-gpu: NemoChonk Nano's prompt does not run on this device's matrix units \
                         ({why}); the exact products run"
                    );
                    None
                }
                Err(why) => return Err(why.into()),
            },
        };
        let passes = match on_device {
            Some(passes) => passes,
            None => Passes::Exact(
                (0..slot::COUNT)
                    .map(|slot| device.allocate(slot_words(slot) * 4))
                    .collect::<Result<_, MetalError>>()?,
            ),
        };
        // the pool keeps ids and the budget alone: a seat's positions lie in its records
        let mut pool = SeatPool::new(
            device,
            1,
            1,
            SeatPlan {
                window: 1,
                pool_blocks: seats.seats,
                cache: CacheKind::Half,
                ..seats
            },
        )?;
        if let Some(bytes) = seats.budget {
            pool.hold_records_under(device.budget_ledger(), bytes, page)?;
        }
        Ok(Self {
            parts,
            embedding,
            passes,
            prompt_rows: false,
            seats: (0..seats.seats).map(|_| Seat::default()).collect(),
            pool,
            window: seats.window,
            pool_blocks: seats.pool_blocks,
            most_extents: most_extents(&seats),
            page,
            suppressed: Vec::new(),
        })
    }

    pub(crate) const fn vocabulary(&self) -> usize {
        VOCABULARY
    }

    pub(crate) const fn pool(&self) -> &SeatPool {
        &self.pool
    }

    /// Marks the rows that follow as a prompt's, or as decode rows.
    pub(crate) fn set_prompt_rows(&mut self, prompt: bool) {
        self.prompt_rows = prompt;
    }

    /// Whether the load's prompts run on the matrix units.
    pub(crate) const fn prompts_on_units(&self) -> bool {
        matches!(self.passes, Passes::OnDevice(_))
    }

    pub(crate) fn set_suppressed(&mut self, tokens: &[u32]) {
        self.suppressed = tokens.to_vec();
    }

    // ---- a seat's records ------------------------------------------------------------------------

    /// What a seat's state is charged.
    pub(crate) const fn state_bytes(&self) -> u64 {
        state_record_bytes(self.page)
    }

    /// The bytes the seats hold: what the budget has mapped for them, or their buffers.
    fn held_bytes(&self) -> u64 {
        self.pool.budget_mapped().unwrap_or_else(|| {
            let states = self.seats.iter().filter(|own| !own.state.is_empty());
            states.count() as u64 * self.state_bytes()
                + self.held_extents() as u64 * extent_record_bytes(self.page)
        })
    }

    fn held_extents(&self) -> usize {
        self.seats.iter().map(|own| own.extents.len()).sum()
    }

    /// The extents the seats may still take.
    fn free_extents(&self) -> usize {
        let left = self.most_extents.saturating_sub(self.held_extents());
        let Some(account) = self.pool.account() else {
            return left;
        };
        let own = account.reach().saturating_sub(account.own_mapped());
        let free = account.free().min(own) / extent_record_bytes(self.page);
        usize::try_from(free).map_or(left, |free| free.min(left))
    }

    /// The same in the blocks the host counts, no more than the pool it cut.
    fn free_blocks(&self) -> usize {
        (self.free_extents() * EXTENT_BLOCKS).min(self.pool_blocks)
    }

    /// Gives `seat` its state, zero in every number, where it holds none.
    fn own_state(&mut self, device: &MetalDevice, seat: usize) -> AppleResult<()> {
        if !self.seats[seat].state.is_empty() {
            return Ok(());
        }
        let bytes = self.state_bytes();
        let sizes = [MATRIX_BYTES, HISTORY_BYTES].repeat(RECURRENT_BLOCKS);
        let made = take_record(&mut self.pool, device, bytes, &sizes).map_err(|refusal| {
            if is_short(&refusal) {
                return AppleRefusal::RecordsShort {
                    bytes,
                    need: "state",
                };
            }
            refusal
        })?;
        let own = &mut self.seats[seat];
        let mut made = made.into_iter();
        while let (Some(matrix), Some(history)) = (made.next(), made.next()) {
            own.state.push([matrix, history]);
        }
        // Metal clears a buffer it makes
        own.written = false;
        own.standing = Standing::Whole;
        Ok(())
    }

    /// **Holds extents for `positions` positions of `seat`**, all of them or no more than before.
    fn grow(&mut self, device: &MetalDevice, seat: usize, positions: usize) -> AppleResult<()> {
        let before = self.seats[seat].extents.len();
        let bytes = extent_record_bytes(self.page);
        while self.seats[seat].extents.len() < extents(positions) {
            let made = if self.held_extents() < self.most_extents {
                take_record(&mut self.pool, device, bytes, &[EXTENT_BYTES])
            } else {
                Err(AppleRefusal::BudgetShort {
                    asked: bytes,
                    free: 0,
                })
            };
            match made {
                Ok(made) => self.seats[seat].extents.extend(made),
                Err(refusal) => {
                    self.keep(seat, before)?;
                    return Err(refusal);
                }
            }
        }
        Ok(())
    }

    /// Gives back the extents of `seat` behind its first `kept`, and answers how many.
    fn keep(&mut self, seat: usize, kept: usize) -> AppleResult<usize> {
        let bytes = extent_record_bytes(self.page);
        let mut given = 0;
        while self.seats[seat].extents.len() > kept {
            drop(self.seats[seat].extents.pop());
            self.pool.release_record(bytes)?;
            given += 1;
        }
        Ok(given)
    }

    /// **Starts `seat` again**: it holds no position, and its state is zero. No pass is running, for each ends inside its
    /// call.
    fn restart(&mut self, seat: usize) {
        let own = &mut self.seats[seat];
        if own.written {
            for buffer in own.state.as_flattened_mut() {
                buffer.as_bytes_mut().fill(0);
            }
        }
        own.written = false;
        own.standing = Standing::Whole;
        own.images = ImageCursor::default();
        self.pool.set_held(seat, 0);
    }

    // ---- the seat words --------------------------------------------------------------------------

    /// **`acquire_seat`**: the lowest free id with its state, or the code of what could not give one, with nothing
    /// taken.
    pub(crate) fn acquire(&mut self, device: &MetalDevice) -> AppleResult<Result<usize, u32>> {
        let Some(seat) = self.pool.first_free() else {
            return Ok(Err(SeatAcquireRepr::EXHAUSTED_SEAT_IDS));
        };
        match self.own_state(device, seat) {
            Ok(()) => {}
            // the budget or the device cannot back the state now
            Err(refusal) if refusal.refusal_class() == RefusalClass::Busy => {
                return Ok(Err(SeatAcquireRepr::EXHAUSTED_STATE_PAGES));
            }
            Err(refusal) => return Err(refusal),
        }
        self.pool.mark_live(seat);
        Ok(Ok(seat))
    }

    /// **Promises `seat` its extents for `positions`**, mapped now, or answers the shortfall in blocks of sixteen
    /// positions as `(wanted, room)` with nothing taken; zero drops the promise.
    pub(crate) fn reserve(
        &mut self,
        device: &MetalDevice,
        seat: usize,
        positions: usize,
    ) -> AppleResult<Option<(usize, usize)>> {
        self.pool.admit(seat)?;
        let positions = positions.min(self.window);
        if positions > 0 {
            self.pool.mark_live(seat);
            self.own_state(device, seat)?;
            match self.grow(device, seat, positions) {
                Ok(()) => {}
                Err(refusal) if is_short(&refusal) => {
                    return Ok(Some(self.shortfall(seat, positions)));
                }
                Err(refusal) => return Err(refusal),
            }
        }
        self.seats[seat].promised = positions;
        self.keep(seat, extents(positions.max(self.pool.held(seat))))?;
        Ok(None)
    }

    /// What `seat` lacks for `positions`, and what there is: always less, for the extents were just refused.
    fn shortfall(&self, seat: usize, positions: usize) -> (usize, usize) {
        let missing = extents(positions).saturating_sub(self.seats[seat].extents.len());
        let wanted = missing.max(1) * EXTENT_BLOCKS;
        let room = self.free_blocks().min(wanted - 1);
        // a shortage of the device's room and not of the budget's own arithmetic is one the host waits for
        if let Some(account) = self.pool.account() {
            let extent = extent_record_bytes(self.page);
            let short = (missing as u64 * extent).saturating_sub(account.free());
            if short > 0 && short <= account.pool_shrunk() {
                crate::reason::note(
                    RefusalReasonRepr::MEMORY,
                    &format!("records-short bytes={short} need=room"),
                );
            }
        }
        (wanted, room)
    }

    /// **Cuts `seat` to zero or to what it holds**, and answers the blocks given back. What it was promised stays.
    pub(crate) fn truncate(&mut self, seat: usize, positions: usize) -> AppleResult<usize> {
        self.pool.admit(seat)?;
        let held = self.pool.held(seat);
        tenta_schedule::seat::admit_truncation(false, seat, positions, held)
            .map_err(|error| AppleRefusal::NotComputed(error.to_string()))?;
        if positions >= held {
            return Ok(0);
        }
        self.restart(seat);
        let given = self.keep(seat, extents(self.seats[seat].promised))?;
        Ok(given * EXTENT_BLOCKS)
    }

    /// **Gives `seat` back whole**: its positions, its extents and its promise. Its id keeps a state, now zero.
    pub(crate) fn release(&mut self, seat: usize) -> AppleResult<()> {
        self.pool.admit(seat)?;
        self.restart(seat);
        self.seats[seat].promised = 0;
        self.keep(seat, 0)?;
        self.pool.release(seat)
    }

    /// **`retire_seat`**: the id goes back with everything it holds. Refused with nothing given for an id nobody took,
    /// or one that still holds positions.
    pub(crate) fn retire(&mut self, seat: usize) -> AppleResult<()> {
        self.pool.retire(seat)?;
        self.keep(seat, 0)?;
        let own = std::mem::take(&mut self.seats[seat]);
        if own.state.is_empty() {
            return Ok(());
        }
        drop(own);
        self.pool.release_record(self.state_bytes())
    }

    pub(crate) fn seat_figures(&self, seat: usize) -> AppleResult<SeatFigures> {
        self.pool.admit(seat)?;
        let held = self.pool.held(seat) as u64;
        Ok(SeatFigures {
            held_positions: held,
            held_blocks: held.div_ceil(METAL_BLOCK_POSITIONS),
            pool_blocks: self.pool_blocks as u64,
            free_blocks: self.free_blocks() as u64,
            cache_bytes: self.held_bytes(),
            occupancy: self.pool.occupancy(seat),
            rewinds: false,
        })
    }

    /// Whether every seat of `reaches` may stand at its position. What it needs there is held as the step is admitted.
    pub(crate) fn admit_batch(&self, reaches: &[(usize, usize)]) -> AppleResult<()> {
        reaches.iter().try_for_each(|&(seat, end)| {
            self.pool.admit(seat)?;
            if end > self.window {
                return Err(AppleRefusal::MalformedStepPayload(
                    "positions past the seat's window",
                ));
            }
            Ok(())
        })
    }

    /// Whether the extents `reaches` lack fit now, wait for room, or never fit.
    pub(crate) fn batch_room(&self, reaches: &[(usize, usize)]) -> BatchRoom {
        if self.admit_batch(reaches).is_err() {
            return BatchRoom::Never;
        }
        let lacking = |&(seat, end): &(usize, usize)| {
            extents(end).saturating_sub(self.seats[seat].extents.len())
        };
        if reaches.iter().map(lacking).sum::<usize>() <= self.free_extents() {
            BatchRoom::Fits
        } else {
            BatchRoom::Waits
        }
    }

    // ---- steps -----------------------------------------------------------------------------------

    /// What `seat`'s prompt has taken of its tower seat's rows.
    pub(crate) fn image_cursor(&self, seat: usize) -> ImageCursor {
        self.seats
            .get(seat)
            .map_or_else(ImageCursor::default, |own| own.images)
    }

    /// **Admits `tokens` on `seat` from `first` on** and holds the records they are written to. A refusal leaves the
    /// seat's rows as they were.
    fn admit_run(
        &mut self,
        device: &MetalDevice,
        seat: usize,
        first: usize,
        tokens: &[u32],
    ) -> AppleResult<()> {
        self.pool.admit(seat)?;
        let end = first
            .checked_add(tokens.len())
            .filter(|&end| end > first && end <= self.window)
            .ok_or(AppleRefusal::MalformedStepPayload(
                "no token, or positions past the seat's window",
            ))?;
        if tokens.iter().any(|&token| token as usize >= VOCABULARY) {
            return Err(AppleRefusal::MalformedStepPayload(
                "a token outside the vocabulary",
            ));
        }
        if first != 0 {
            if first != self.pool.held(seat) {
                return Err(AppleRefusal::MalformedStepPayload(
                    "a step that rewinds a recurrent seat",
                ));
            }
            if self.seats[seat].standing == Standing::Broken {
                return Err(AppleRefusal::InputRefused(format!(
                    "seat {seat} holds part of a pass the device refused: it starts again at position zero"
                )));
            }
        }
        self.own_state(device, seat)?;
        self.grow(device, seat, end)
    }

    /// **Runs an admitted run** and answers its last row's logits where `head` asks for them. The seat's positions
    /// advance once every pass ended; a refusal in between leaves it [`Standing::Broken`] where it stood.
    fn run(
        &mut self,
        device: &MetalDevice,
        arena: &MetalBuffer,
        seat: usize,
        first: usize,
        starts: Starts<'_>,
        head: bool,
    ) -> AppleResult<Option<Vec<f32>>> {
        if first == 0 {
            self.restart(seat);
        }
        let end = first + starts.tokens.len();
        let most = match &self.passes {
            Passes::Exact(_) => ROWS,
            Passes::OnDevice(_) => on_device::most_rows(self.kind()),
        };
        let (mut seconds, mut row) = (0., None);
        for cut in cuts(first, end, most) {
            let asked = SeatRun {
                seat,
                base: cut.start,
                starts,
                span: cut.start - first..cut.end - first,
            };
            let (spent, rows) = self.pass(device, arena, &[asked], head && cut.end == end)?;
            seconds += spent;
            row = rows.first().copied().flatten();
        }
        if let Some(images) = starts.images {
            self.seats[seat].images = images.plan.after;
        }
        self.pool.set_held(seat, end);
        self.pool.set_occupancy(seat, seconds);
        Ok(head.then(|| answered(self.passes.logits(), &self.suppressed, row)))
    }

    const fn kind(&self) -> RowKind {
        if self.prompt_rows {
            RowKind::Prompt
        } else {
            RowKind::Decode
        }
    }

    /// **Runs one pass over `asked`**: rows of one seat, or a decode row each of several. Answers the device's seconds and,
    /// for each seat, which row of the pass's logits its last one has where `head` asks for them: none for a seat with no
    /// number, which stands still while the others go on. What the seats hold is the caller's to advance; a refusal leaves
    /// every one of them [`Standing::Broken`].
    fn pass(
        &mut self,
        device: &MetalDevice,
        arena: &MetalBuffer,
        asked: &[SeatRun<'_>],
        head: bool,
    ) -> AppleResult<(f64, Vec<Option<usize>>)> {
        const ROW: usize = STREAMS * MODEL_WIDTH * 4;
        let kind = self.kind();
        let Self {
            parts,
            embedding,
            passes,
            seats,
            ..
        } = self;
        let mut seats = seats.iter_mut().map(Some).collect::<Vec<_>>();
        let mut running = Vec::with_capacity(asked.len());
        let mut first = 0;
        for (at, run) in asked.iter().enumerate() {
            let own = seats.get_mut(run.seat).and_then(Option::take);
            let own = own.ok_or(AppleRefusal::OutOfRange)?;
            if own.standing == Standing::NoNumber {
                continue;
            }
            own.written = true;
            own.standing = Standing::Broken;
            let streams = match passes {
                Passes::Exact(room) => room[slot::STREAMS].as_bytes_mut(),
                Passes::OnDevice(own) => own.streams(),
            };
            let streams = streams
                .get_mut(first * ROW..)
                .ok_or(AppleRefusal::OutOfRange)?;
            let rows = run.span.clone();
            match embedding.start_streams(arena.as_bytes(), run.starts, rows, streams, &Workers) {
                Ok(()) => {
                    let span = PassSpan {
                        first,
                        base: run.base,
                        rows: run.span.len(),
                    };
                    first += span.rows;
                    running.push((at, own, span));
                }
                Err(Stop::NoNumber(place)) => own.lose(run, &place),
                Err(Stop::Refused(refusal)) => return Err(refusal),
            }
        }
        let (seconds, lost) = match passes {
            _ if running.is_empty() => (0., Vec::new()),
            Passes::Exact(room) => {
                let [(_, own, span)] = &mut running[..] else {
                    return Err(AppleRefusal::OutOfRange);
                };
                let asked = Asked {
                    base: span.base,
                    rows: span.rows,
                    head,
                };
                match pass::run(device, parts, arena, room, own.held(), asked, &Workers) {
                    Ok(seconds) => (seconds, vec![None]),
                    Err(Stop::NoNumber(place)) => (0., vec![Some(place)]),
                    Err(Stop::Refused(refusal)) => return Err(refusal),
                }
            }
            Passes::OnDevice(passes) => {
                let held = running.iter_mut().map(|(_, own, span)| (own.held(), *span));
                let mut held = held.collect::<Vec<_>>();
                passes.run(device, parts, arena, &mut held, head, kind)?
            }
        };
        let mut rows = vec![None; asked.len()];
        for (row, ((at, own, _), lost)) in running.into_iter().zip(lost).enumerate() {
            if let Some(place) = lost {
                own.lose(&asked[at], &place);
            } else {
                own.standing = Standing::Whole;
                rows[at] = Some(row);
            }
        }
        Ok((seconds, rows))
    }

    /// **What the last pass answers its seats**, a pick for each of `rows`, on the host's workers: `rows` says which row of
    /// the logits is a seat's.
    fn answers(&self, rows: &[Option<usize>], picks: &[Pick]) -> AppleResult<PassAnswers> {
        let (logits, suppressed) = (self.passes.logits(), &self.suppressed[..]);
        let mut own = Vec::new();
        own.resize_with(rows.len(), PassAnswers::default);
        let seats = own.iter_mut().zip(rows).zip(picks);
        hand_out(&Workers, seats, |_, ((own, &row), &pick)| {
            let row = answered(logits, suppressed, row);
            *own = PassAnswers::picked_on_the_host(&row, VOCABULARY, &[pick]);
            Some(())
        })
        .ok_or(AppleRefusal::OutOfRange)?;
        let mut all = PassAnswers::default();
        own.into_iter().for_each(|own| all.extend(own));
        Ok(all)
    }

    /// **One step of `seat` from `first`**: a prompt chunk's rows, image rows among them, or decode rows, and the answer
    /// of the last one. An image's rows are cut into passes as any others.
    pub(crate) fn step_from(
        &mut self,
        device: &MetalDevice,
        arena: &MetalBuffer,
        seat: usize,
        first: usize,
        starts: Starts<'_>,
        pick: Pick,
    ) -> AppleResult<PassAnswers> {
        if !starts.whole() {
            return Err(AppleRefusal::OutOfRange);
        }
        self.admit_run(device, seat, first, starts.tokens)?;
        let head = !Pick::none_answered(&[pick]);
        crate::platform::count_headless(!head);
        let row = self.run(device, arena, seat, first, starts, head)?;
        Ok(PassAnswers::picked_on_the_host(
            &row.unwrap_or_default(),
            VOCABULARY,
            &[pick],
        ))
    }

    /// **A decode row for each of several seats**, `(seat, position, token)` a step, up to [`STEP_ROWS`] of them a pass
    /// that reads the weights once; the exact plan, whose sparse attention is the host's, runs a pass a row. Every row's
    /// bits are its own either way. Every step is admitted before the first one runs.
    pub(crate) fn step_batch(
        &mut self,
        device: &MetalDevice,
        arena: &MetalBuffer,
        steps: &[(usize, usize, u32)],
        picked: &[Pick],
    ) -> AppleResult<PassAnswers> {
        for (at, &(seat, first, token)) in steps.iter().enumerate() {
            if steps[..at].iter().any(|own| own.0 == seat) {
                return Err(AppleRefusal::MalformedStepPayload(
                    "two steps of one seat in a call",
                ));
            }
            self.admit_run(device, seat, first, &[token])?;
        }
        for &(seat, ..) in steps.iter().filter(|step| step.1 == 0) {
            self.restart(seat);
        }
        let most = match (&self.passes, self.kind()) {
            (Passes::OnDevice(_), RowKind::Decode) => STEP_ROWS,
            _ => 1,
        };
        let picks = picked
            .iter()
            .copied()
            .chain(std::iter::repeat(Pick::default()));
        let picks = picks.take(steps.len()).collect::<Vec<_>>();
        let mut answers = PassAnswers::default();
        for (at, (together, picks)) in steps.chunks(most).zip(picks.chunks(most)).enumerate() {
            let asked = together.iter().map(|(seat, first, token)| SeatRun {
                seat: *seat,
                base: *first,
                starts: Starts {
                    tokens: std::slice::from_ref(token),
                    images: None,
                },
                span: 0..1,
            });
            let ran = self.pass(device, arena, &asked.collect::<Vec<_>>(), true);
            let ran = ran.and_then(|(seconds, rows)| Ok((seconds, self.answers(&rows, picks)?)));
            let (seconds, own) = match ran {
                Ok(ran) => ran,
                Err(refusal) => {
                    // the call commits nothing, and the seats of its passes have moved
                    for &(seat, ..) in steps.iter().take((at + 1) * most) {
                        self.seats[seat].standing = Standing::Broken;
                    }
                    return Err(refusal);
                }
            };
            answers.extend(own);
            for &(seat, ..) in together {
                self.pool.set_occupancy(seat, seconds);
            }
        }
        for &(seat, first, _) in steps {
            self.pool.set_held(seat, first + 1);
        }
        Ok(answers)
    }

    /// What `seat` holds of its rows: every matrix and history, and the codes of its positions.
    #[cfg(test)]
    pub(crate) fn records(&self, seat: usize) -> Vec<u8> {
        use crate::nano_price::{INDEX, RECORD, SPARSE_BLOCKS, index_at, plane_at};
        let (own, held) = (&self.seats[seat], self.pool.held(seat));
        let state = own.state.as_flattened().iter();
        let mut bytes = state
            .flat_map(MetalBuffer::as_bytes)
            .copied()
            .collect::<Vec<_>>();
        for (at, extent) in own.extents.iter().enumerate() {
            let positions = held.saturating_sub(at * LIMIT).min(LIMIT);
            for block in 0..SPARSE_BLOCKS {
                let stored = extent.as_bytes();
                bytes.extend(&stored[plane_at(block)..][..positions * RECORD]);
                bytes.extend(&stored[index_at(block)..][..positions * INDEX]);
            }
        }
        bytes
    }

    /// Makes the first matrix of `seat` one with no number.
    #[cfg(test)]
    pub(crate) fn spoil(&mut self, seat: usize) {
        self.seats[seat].state[0][0].as_bytes_mut()[..4].copy_from_slice(&f32::NAN.to_le_bytes());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_run_is_cut_at_positions() {
        // where a chunk begins moves no cut behind it
        assert_eq!(cuts(0, 600, 256), [0..256, 256..512, 512..600]);
        assert_eq!(cuts(100, 600, 256), [100..256, 256..512, 512..600]);
        assert_eq!(cuts(255, 258, 256), [255..256, 256..258]);
        assert_eq!(cuts(256, 257, 256).len(), 1);
        assert_eq!(cuts(100, 1030, 1024), [100..1024, 1024..1030]);
    }

    #[test]
    fn a_whole_pool_holds_every_seats_window_in_extents() {
        let plan = |window, pool_blocks| SeatPlan {
            seats: 4,
            window,
            pool_blocks,
            cache: CacheKind::Fp8,
            recurrent_state_f32: false,
            budget: None,
            account_cap: 0,
            owner: 0,
        };
        assert_eq!(most_extents(&plan(1024, 4 * 64)), 4);
        assert_eq!(most_extents(&plan(2049, 4 * 129)), 8);
        assert_eq!(most_extents(&plan(1024, 64)), 1);
        assert_eq!(most_extents(&plan(2049, 257)), 3);
        // a pool cut to fit counts its positions
        assert_eq!(most_extents(&plan(8192, 3 * 128)), 3);
        assert_eq!(most_extents(&plan(8192, 1)), 1);
    }

    #[test]
    fn words_and_floats_are_each_others_bytes() {
        let values = [1.5f32, -0., f32::INFINITY];
        let bytes = words(values.map(f32::to_bits));
        assert_eq!(bytes[..4], 1.5f32.to_le_bytes());
        let back = floats(&bytes).into_iter().map(f32::to_bits);
        assert!(back.eq(values.map(f32::to_bits)));
    }
}
