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
//! attend in `f32` on the device, so the decode rows of up to [`STEP_ROWS`] seats are one pass there, and so are their
//! prompts' chunks. Either way a row's bits follow from its seat's tokens and which of them are a prompt's, wherever a run
//! is cut and whatever stands beside it; the plan's `lone-decode-row` orders nothing here.
//!
//! **A prompt pass on the units may stop at a block's end** (ABI 80, ABI 82), so that seats which wait for a decode row
//! need not wait for all of it. Its rows wait in the streams, and the state it has written so far is a copy ([`CutPass`]):
//! until its last block has run, its seats stand where they stood.

mod clock;
mod coded;
#[cfg(test)]
mod coded_device_tests;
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

use std::collections::VecDeque;
use std::ops::Range;
use std::time::{Duration, Instant};

use tenta_device::plugin::refusal::RefusalClass;
use tenta_device::plugin::repr::{RefusalReasonRepr, SeatAcquireRepr};
use tenta_execution_artifact::ResidentMetadata;
use tenta_schedule::image_rows::ImageCursor;
use tenta_schedule::nemochonk::{Crew, hand_out, prompt_cuts};

use crate::device::{MetalBuffer, MetalDevice};
use crate::error::MetalError;
use crate::kernels::NanoDelta;
use crate::nano_price::{
    BLOCKS, CUT_SEATS, EXTENT_BYTES, HISTORY_BYTES, LIMIT, MATRIX_BYTES, MODEL_WIDTH, NanoAsked,
    PROMPT_ROWS, RECURRENT_BLOCKS, ROWS, STEP_ROWS, STREAMS, VOCABULARY, extent_record_bytes,
    extents, slot, slot_words, state_record_bytes,
};
use crate::placement::{BatchRoom, CacheKind, METAL_BLOCK_POSITIONS, SeatFigures, SeatPlan};
use crate::platform::{PassAnswers, Pick};
use crate::refusal::{AppleRefusal, AppleResult};
use crate::seats::{RecordRoom, SeatPool};
use crate::stream_program::PromptPacking;

use embed::Embedding;
pub(crate) use embed::Starts;
use on_device::{NanoOnDevice, SeatPass, Stretch};
use pass::{Asked, NanoHeld, Parts, Stop, named};
use plan::NanoPlan;
use products::NanoTiles;
use rows::NanoRows;
use sparse::Codes;
pub(crate) use tower::{NanoTower, price as tower_price};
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
    /// It holds no position, whatever its records hold.
    fn forget(&mut self) {
        self.standing = Standing::Whole;
        self.images = ImageCursor::default();
    }
}

/// **One seat's part of a step**: its rows from position `first` on, and what the last one answers.
#[derive(Clone, Copy)]
struct Call<'a> {
    seat: usize,
    first: usize,
    starts: Starts<'a>,
    pick: Pick,
}

impl Call<'_> {
    const fn end(&self) -> usize {
        self.first + self.starts.tokens.len()
    }

    /// Whether its last row's logits are asked for.
    fn heads(&self) -> bool {
        !Pick::none_answered(&[self.pick])
    }
}

/// The rows of a call in one pass: the `call`th of the step, and its positions.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Part {
    call: usize,
    positions: Range<usize>,
}

/// **How the rows of a [`Part`] stand in their pass.**
struct Laid {
    /// Where they lie, or none where their seat has no number.
    span: Option<PassSpan>,
    /// The first place where they left the finite numbers.
    lost: Option<String>,
}

/// A call as a cut pass knows it again.
struct Awaited {
    seat: usize,
    first: usize,
    tokens: Vec<u32>,
    pick: Pick,
}

/// **A prompt pass that stopped at a block's end.** Its streams lie in the prompt's slot, the state of its calls' seats as
/// far as it has come in the engine's copies, in order. The same calls go on with it; any other word that names one of its
/// seats, and any other prompt pass, gives it up. Then nothing is given back, for no seat has moved: the codes it wrote
/// lie behind what a seat holds.
struct CutPass {
    calls: Vec<Awaited>,
    laid: Vec<Laid>,
    next: usize,
    seconds: f64,
}

/// How a pass is walked.
#[derive(Clone, Copy)]
enum Way {
    /// From its first block to its last, on the seats' own state.
    Whole,
    /// A stretch of it, on the copies.
    Copied(Stretch),
}

impl CutPass {
    fn is_of(&self, calls: &[Call<'_>]) -> bool {
        self.calls.len() == calls.len()
            && self.calls.iter().zip(calls).all(|(own, call)| {
                (own.seat, own.first, own.pick) == (call.seat, call.first, call.pick)
                    && own.tokens == call.starts.tokens
            })
    }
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

/// What a step's calls answer, one behind another.
fn in_order(answers: Vec<PassAnswers>) -> PassAnswers {
    let mut all = PassAnswers::default();
    answers.into_iter().for_each(|own| all.extend(own));
    all
}

/// The passes `first..end` runs in, each up to the next multiple of `rows`.
fn cuts(first: usize, end: usize, rows: usize) -> Vec<Range<usize>> {
    prompt_cuts(first..end, rows)
        .into_iter()
        .flatten()
        .collect()
}

/// **The passes of a step whose calls have `(first position, rows)`.** A call's rows are cut at every multiple of `most`
/// positions, and a pass holds the next cut of every call in order, up to `most` rows and `seats` calls.
fn passes(calls: &[(usize, usize)], most: usize, seats: usize) -> Vec<Vec<Part>> {
    let left = calls.iter();
    let left = left.map(|&(first, rows)| VecDeque::from(cuts(first, first + rows, most)));
    let mut left = left.collect::<Vec<_>>();
    let mut passes = Vec::new();
    while left.iter().any(|own| !own.is_empty()) {
        let (mut pass, mut rows) = (Vec::new(), 0);
        for (call, own) in left.iter_mut().enumerate() {
            let fits = own.front().is_some_and(|cut| rows + cut.len() <= most);
            if fits
                && pass.len() < seats
                && let Some(positions) = own.pop_front()
            {
                rows += positions.len();
                pass.push(Part { call, positions });
            }
        }
        passes.push(pass);
    }
    passes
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
    /// The rows a seat's prompt is cut at where the plan offers it a word, or zero.
    prompt_word: usize,
    /// How long a prompt pass may run before it stops at a block's end, where it may.
    cut_after: Option<Duration>,
    cut: Option<CutPass>,
    /// The state a cut pass writes, a record for each of up to [`CUT_SEATS`] seats; none under the exact plan.
    walked: Vec<Vec<[MetalBuffer; 2]>>,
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
    /// to every step again. `asked` is what the plan asks beside the exact passes.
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
        asked: NanoAsked,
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
        let on_device = match asked.units {
            None => None,
            Some(required) => match NanoOnDevice::compile(device, &parts.plan, &parts.tiles) {
                Ok(own) => Some(Box::new(own)),
                Err(why) if !required && asked.codes != Some(true) && no_units(&why) => {
                    eprintln!(
                        "tenta-backend-apple-gpu: NemoChonk Nano's prompt does not run on this device's matrix units \
                         ({why}); the exact products run"
                    );
                    None
                }
                Err(why) => return Err(why.into()),
            },
        };
        let on_device = match (on_device, asked.codes) {
            (Some(mut own), Some(required)) => {
                match own.take_codes(device, &parts) {
                    Err(why) if !required && no_units(&why) => eprintln!(
                        "tenta-backend-apple-gpu: NemoChonk Nano's decode rows do not run over 16-bit codes on this \
                         device ({why}); the exact products run"
                    ),
                    taken => taken?,
                }
                Some(own)
            }
            (own, _) => own,
        };
        let passes = match on_device {
            Some(own) => Passes::OnDevice(own),
            None => Passes::Exact(
                (0..slot::COUNT)
                    .map(|slot| device.allocate(slot_words(slot) * 4))
                    .collect::<Result<_, MetalError>>()?,
            ),
        };
        let walked = if matches!(passes, Passes::OnDevice(_)) {
            CUT_SEATS
        } else {
            0
        };
        let copy = |_| {
            let block = |_| {
                Ok([
                    device.allocate(MATRIX_BYTES)?,
                    device.allocate(HISTORY_BYTES)?,
                ])
            };
            (0..RECURRENT_BLOCKS).map(block).collect()
        };
        let walked = (0..walked)
            .map(copy)
            .collect::<Result<Vec<_>, MetalError>>()?;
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
            prompt_word: 0,
            cut_after: None,
            cut: None,
            walked,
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

    /// Whether decode rows run over 16-bit codes.
    pub(crate) const fn decodes_over_codes(&self) -> bool {
        match &self.passes {
            Passes::OnDevice(own) => own.reads_codes(),
            Passes::Exact(_) => false,
        }
    }

    /// Marks the rows that follow as a prompt's, or as decode rows.
    pub(crate) fn set_prompt_rows(&mut self, prompt: bool) {
        self.prompt_rows = prompt;
    }

    /// Offers every seat a prompt word of `rows`, the longest pass of a prompt on the matrix units, or none.
    pub(crate) fn set_prompt_word(&mut self, rows: Option<u64>) -> AppleResult<()> {
        self.prompt_word = match rows {
            None => 0,
            Some(rows) if self.prompts_on_units() && rows == PROMPT_ROWS as u64 => PROMPT_ROWS,
            Some(rows) => {
                return Err(AppleRefusal::PrecisionRefused(format!(
                    "a prompt word of {rows} rows: NemoChonk Nano offers a seat {PROMPT_ROWS}, on the matrix units alone"
                )));
            }
        };
        Ok(())
    }

    pub(crate) const fn prompt_word(&self) -> usize {
        self.prompt_word
    }

    /// Lets the prompt passes that follow stop at a block's end once `budget` is spent, or runs them whole.
    pub(crate) const fn set_prompt_cut(&mut self, budget: Option<Duration>) {
        self.cut_after = budget;
    }

    /// What a prompt pass of several seats holds.
    pub(crate) fn prompt_packing(&self) -> Option<PromptPacking> {
        self.prompts_on_units().then_some(PromptPacking {
            rows: PROMPT_ROWS,
            runs: STEP_ROWS,
            least: 1,
            most: PROMPT_ROWS,
        })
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
        self.give_up(seat);
        let own = &mut self.seats[seat];
        if own.written {
            for buffer in own.state.as_flattened_mut() {
                buffer.as_bytes_mut().fill(0);
            }
        }
        own.written = false;
        own.forget();
        self.pool.set_held(seat, 0);
    }

    /// Gives up the cut pass that holds rows of `seat`, if one does.
    fn give_up(&mut self, seat: usize) {
        let own = |cut: &CutPass| cut.calls.iter().any(|call| call.seat == seat);
        self.cut = self.cut.take().filter(|cut| !own(cut));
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
        self.give_up(seat);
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

    const fn kind(&self) -> RowKind {
        if self.prompt_rows {
            RowKind::Prompt
        } else {
            RowKind::Decode
        }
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
        let call = Call {
            seat,
            first,
            starts,
            pick,
        };
        self.step(device, arena, &[call])
    }

    /// **A prompt chunk of each of several seats**, `(seat, first, tokens, pick)` a run.
    pub(crate) fn step_prompts(
        &mut self,
        device: &MetalDevice,
        arena: &MetalBuffer,
        runs: &[(usize, usize, &[u32], Pick)],
    ) -> AppleResult<PassAnswers> {
        let runs = runs.iter().map(|&(seat, first, tokens, pick)| Call {
            seat,
            first,
            starts: Starts {
                tokens,
                images: None,
            },
            pick,
        });
        self.step(device, arena, &runs.collect::<Vec<_>>())
    }

    /// **A decode row for each of several seats**, `(seat, position, token)` a step.
    pub(crate) fn step_batch(
        &mut self,
        device: &MetalDevice,
        arena: &MetalBuffer,
        steps: &[(usize, usize, u32)],
        picked: &[Pick],
    ) -> AppleResult<PassAnswers> {
        let picked = picked.iter().copied();
        let picked = picked.chain(std::iter::repeat(Pick::default()));
        let calls = steps
            .iter()
            .zip(picked)
            .map(|((seat, first, token), pick)| Call {
                seat: *seat,
                first: *first,
                starts: Starts {
                    tokens: std::slice::from_ref(token),
                    images: None,
                },
                pick,
            });
        self.step(device, arena, &calls.collect::<Vec<_>>())
    }

    /// **Runs `calls`, each of a seat of its own**, and answers their last rows in order. Every one is admitted before the
    /// first pass runs, and their seats advance together behind the last one. On the units a pass holds rows of up to
    /// [`STEP_ROWS`] seats and reads the weights once for all of them; the exact plan, whose sparse attention is the
    /// host's, runs a pass a seat. Every row's bits are its own either way.
    ///
    /// # Errors
    ///
    /// [`AppleRefusal::PromptPassCut`] where the one pass of a prompt stopped at a block's end: the same calls go on with
    /// it. A refusal of the device commits nothing, and leaves the seats whose records a pass was writing
    /// [`Standing::Broken`].
    fn step(
        &mut self,
        device: &MetalDevice,
        arena: &MetalBuffer,
        calls: &[Call<'_>],
    ) -> AppleResult<PassAnswers> {
        let on_units = self.prompts_on_units() && self.kind() == RowKind::Prompt;
        let until = self.cut_after.map(|budget| Instant::now() + budget);
        if on_units && let Some(cut) = self.cut.take_if(|cut| cut.is_of(calls)) {
            return self.go_on(device, arena, calls, cut, until);
        }
        for (at, call) in calls.iter().enumerate() {
            if calls[..at].iter().any(|own| own.seat == call.seat) {
                return Err(AppleRefusal::MalformedStepPayload(
                    "two steps of one seat in a call",
                ));
            }
            if !call.starts.whole() {
                return Err(AppleRefusal::OutOfRange);
            }
            self.give_up(call.seat);
            self.admit_run(device, call.seat, call.first, call.starts.tokens)?;
        }
        let (most, seats) = match &self.passes {
            Passes::Exact(_) => (ROWS, 1),
            Passes::OnDevice(_) => (on_device::most_rows(self.kind()), STEP_ROWS),
        };
        let spans = calls.iter().map(|own| (own.first, own.starts.tokens.len()));
        let passes = passes(&spans.collect::<Vec<_>>(), most, seats);
        if on_units {
            // a cut pass's streams lie where these rows go
            self.cut = None;
            // a seat that starts again over what it holds would lose it to a pass given up
            let stand = |own: &Call<'_>| self.pool.held(own.seat) == own.first;
            if until.is_some()
                && passes.len() == 1
                && calls.len() <= CUT_SEATS
                && calls.iter().all(stand)
            {
                let cut = self.begin_cut(arena, calls, &passes[0])?;
                return self.go_on(device, arena, calls, cut, until);
            }
        }
        for call in calls.iter().filter(|call| call.first == 0) {
            self.restart(call.seat);
        }
        let mut answers = Vec::new();
        answers.resize_with(calls.len(), PassAnswers::default);
        let mut seconds = vec![0.; calls.len()];
        for (at, parts) in passes.iter().enumerate() {
            let ran = self.whole_pass(device, arena, calls, parts, &mut answers);
            match ran {
                Ok(spent) => parts.iter().for_each(|part| seconds[part.call] += spent),
                Err(refusal) => {
                    for part in passes[..=at].iter().flatten() {
                        self.seats[calls[part.call].seat].standing = Standing::Broken;
                    }
                    return Err(refusal);
                }
            }
        }
        for (call, seconds) in calls.iter().zip(seconds) {
            self.commit(call, seconds);
        }
        Ok(in_order(answers))
    }

    /// `call` has run: its seat holds its rows.
    fn commit(&mut self, call: &Call<'_>, seconds: f64) {
        crate::platform::count_headless(!call.heads());
        if let Some(images) = call.starts.images {
            self.seats[call.seat].images = images.plan.after;
        }
        self.pool.set_held(call.seat, call.end());
        self.pool.set_occupancy(call.seat, seconds);
    }

    /// Runs one pass from its first block to its last, on the records of its seats, and answers the calls that end in it.
    fn whole_pass(
        &mut self,
        device: &MetalDevice,
        arena: &MetalBuffer,
        calls: &[Call<'_>],
        parts: &[Part],
        answers: &mut [PassAnswers],
    ) -> AppleResult<f64> {
        let mut laid = self.lay(arena, calls, parts)?;
        for (part, _) in parts.iter().zip(&laid).filter(|own| own.1.span.is_some()) {
            self.seats[calls[part.call].seat].written = true;
        }
        let (seconds, _) = self.walk(device, arena, calls, parts, &mut laid, Way::Whole)?;
        self.answer(calls, parts, &laid, answers)?;
        Ok(seconds)
    }

    /// Lays the rows of `parts` into the pass's streams, one behind another, but for those of a seat with no number.
    fn lay(
        &mut self,
        arena: &MetalBuffer,
        calls: &[Call<'_>],
        parts: &[Part],
    ) -> AppleResult<Vec<Laid>> {
        const ROW: usize = STREAMS * MODEL_WIDTH * 4;
        let kind = self.kind();
        let streams = match &mut self.passes {
            Passes::Exact(room) => room[slot::STREAMS].as_bytes_mut(),
            Passes::OnDevice(own) => own.streams(kind),
        };
        let mut laid = Vec::with_capacity(parts.len());
        let mut first = 0;
        for Part { call, positions } in parts {
            let call = &calls[*call];
            // a seat that starts again has numbers, whatever became of the rows it held
            let silent = self.seats[call.seat].standing == Standing::NoNumber;
            let mut own = Laid {
                span: None,
                lost: None,
            };
            if !silent || positions.start == 0 {
                let streams = streams.get_mut(first * ROW..);
                let streams = streams.ok_or(AppleRefusal::OutOfRange)?;
                let rows = positions.start - call.first..positions.end - call.first;
                let (starts, count) = (call.starts, rows.len());
                let embedding = &self.embedding;
                match embedding.start_streams(arena.as_bytes(), starts, rows, streams, &Workers) {
                    Ok(()) => {
                        own.span = Some(PassSpan {
                            kind,
                            first,
                            base: positions.start,
                            rows: count,
                        });
                        first += count;
                    }
                    Err(Stop::NoNumber(place)) => own.lost = Some(place),
                    Err(Stop::Refused(refusal)) => return Err(refusal),
                }
            }
            laid.push(own);
        }
        Ok(laid)
    }

    /// **Runs a pass over the rows `laid`, in its `way`.** Answers the device's seconds and the block the pass goes on from.
    fn walk(
        &mut self,
        device: &MetalDevice,
        arena: &MetalBuffer,
        calls: &[Call<'_>],
        parts: &[Part],
        laid: &mut [Laid],
        way: Way,
    ) -> AppleResult<(f64, usize)> {
        let (stretch, copied) = match way {
            Way::Whole => (Stretch::default(), false),
            Way::Copied(stretch) => (stretch, true),
        };
        let kind = self.kind();
        let mut seats = self.seats.iter_mut().map(Some).collect::<Vec<_>>();
        let mut walked = self.walked.iter_mut();
        let mut running = Vec::with_capacity(parts.len());
        for (part, laid) in parts.iter().zip(laid) {
            let call = &calls[part.call];
            let own = seats.get_mut(call.seat).and_then(Option::take);
            let own = own.ok_or(AppleRefusal::OutOfRange)?;
            let copy = if copied { walked.next() } else { None };
            let Some(span) = laid.span else { continue };
            let held = NanoHeld {
                state: copy.unwrap_or(&mut own.state),
                extents: &mut own.extents,
            };
            let head = call.heads() && call.end() == part.positions.end;
            running.push((SeatPass { span, head, held }, &mut laid.lost));
        }
        if running.is_empty() {
            return Ok((0., BLOCKS));
        }
        let (mut held, lost): (Vec<_>, Vec<_>) = running.into_iter().unzip();
        let (seconds, next, places) = match &mut self.passes {
            Passes::Exact(room) => {
                let [SeatPass { span, head, held }] = &mut held[..] else {
                    return Err(AppleRefusal::OutOfRange);
                };
                let asked = Asked {
                    base: span.base,
                    rows: span.rows,
                    head: *head,
                };
                let held = NanoHeld {
                    state: held.state,
                    extents: held.extents,
                };
                match pass::run(device, &self.parts, arena, room, held, asked, &Workers) {
                    Ok(seconds) => (seconds, BLOCKS, vec![None]),
                    Err(Stop::NoNumber(place)) => (0., BLOCKS, vec![Some(place)]),
                    Err(Stop::Refused(refusal)) => return Err(refusal),
                }
            }
            Passes::OnDevice(passes) => {
                let ran = passes.run(device, &self.parts, arena, &mut held, kind, stretch)?;
                let places = ran.lost.into_iter().map(|site| site.map(named));
                (ran.seconds, ran.next, places.collect())
            }
        };
        for (lost, place) in lost.into_iter().zip(places) {
            // a block that ran before was the first
            *lost = lost.take().or(place);
        }
        Ok((seconds, next))
    }

    /// **What the pass that ended answers the calls that end in it**, picked on the host's workers. A seat whose rows left
    /// the finite numbers stands with none from here on, and every pick of it is the one that names no token.
    fn answer(
        &mut self,
        calls: &[Call<'_>],
        parts: &[Part],
        laid: &[Laid],
        answers: &mut [PassAnswers],
    ) -> AppleResult<()> {
        let mut logits_row = 0;
        let mut rows = vec![None; calls.len()];
        for (
            Part {
                call: at,
                positions,
            },
            own,
        ) in parts.iter().zip(laid)
        {
            let call = &calls[*at];
            let head = call.heads() && call.end() == positions.end;
            if let Some(place) = &own.lost {
                eprintln!(
                    "tenta-backend-apple-gpu: NemoChonk Nano: seat {} has no finite number at {place} in its positions \
                     {positions:?}: its rows answer no token until it starts again",
                    call.seat
                );
                self.seats[call.seat].standing = Standing::NoNumber;
            }
            if head {
                rows[*at] = Some((own.span.is_some() && own.lost.is_none()).then_some(logits_row));
                logits_row += usize::from(own.span.is_some());
            }
        }
        let (logits, suppressed) = (self.passes.logits(), &self.suppressed[..]);
        let asked = calls.iter().zip(rows).zip(answers);
        let asked = asked.filter_map(|((call, row), own)| Some((call.pick, row?, own)));
        hand_out(&Workers, asked, |_, (pick, row, own)| {
            let row = answered(logits, suppressed, row);
            *own = PassAnswers::picked_on_the_host(&row, VOCABULARY, &[pick]);
            Some(())
        })
        .ok_or(AppleRefusal::OutOfRange)
    }

    // ---- a prompt pass in several parts ----------------------------------------------------------

    /// Begins the one pass of `calls`, its rows in the streams and its seats' state in the copies.
    fn begin_cut(
        &mut self,
        arena: &MetalBuffer,
        calls: &[Call<'_>],
        parts: &[Part],
    ) -> AppleResult<CutPass> {
        let laid = self.lay(arena, calls, parts)?;
        for (call, copy) in calls.iter().zip(&mut self.walked) {
            let state = self.seats[call.seat].state.as_flattened();
            for (to, from) in copy.as_flattened_mut().iter_mut().zip(state) {
                if call.first == 0 {
                    to.as_bytes_mut().fill(0);
                } else {
                    to.as_bytes_mut().copy_from_slice(from.as_bytes());
                }
            }
        }
        let awaited = calls.iter().map(|call| Awaited {
            seat: call.seat,
            first: call.first,
            tokens: call.starts.tokens.to_vec(),
            pick: call.pick,
        });
        Ok(CutPass {
            calls: awaited.collect(),
            laid,
            next: 0,
            seconds: 0.,
        })
    }

    /// **Runs `cut` on, for the blocks that end by `until`**, or to its end without one. Behind the last block its
    /// seats take the state it has written.
    fn go_on(
        &mut self,
        device: &MetalDevice,
        arena: &MetalBuffer,
        calls: &[Call<'_>],
        mut cut: CutPass,
        until: Option<Instant>,
    ) -> AppleResult<PassAnswers> {
        let parts = calls.iter().enumerate().map(|(call, own)| Part {
            call,
            positions: own.first..own.end(),
        });
        let parts = parts.collect::<Vec<_>>();
        let from = cut.next;
        let way = Way::Copied(Stretch { from, until });
        let (seconds, next) = self.walk(device, arena, calls, &parts, &mut cut.laid, way)?;
        cut.seconds += seconds;
        cut.next = next;
        if cut.next < BLOCKS {
            self.cut = Some(cut);
            return Err(AppleRefusal::PromptPassCut);
        }
        for ((call, copy), laid) in calls.iter().zip(&self.walked).zip(&cut.laid) {
            let own = &mut self.seats[call.seat];
            if call.first == 0 {
                own.forget();
            }
            if laid.span.is_some() {
                own.written = true;
                let state = own.state.as_flattened_mut().iter_mut();
                for (to, from) in state.zip(copy.as_flattened()) {
                    to.as_bytes_mut().copy_from_slice(from.as_bytes());
                }
            }
        }
        let mut answers = Vec::new();
        answers.resize_with(calls.len(), PassAnswers::default);
        self.answer(calls, &parts, &cut.laid, &mut answers)?;
        for call in calls {
            self.commit(call, cut.seconds);
        }
        Ok(in_order(answers))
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
    fn several_calls_share_passes_and_keep_their_own_cuts() {
        let laid = |calls: &[(usize, usize)], most, seats| {
            let passes = passes(calls, most, seats).into_iter();
            let pass = |parts: Vec<Part>| {
                let parts = parts.into_iter();
                parts.map(|own| (own.call, own.positions)).collect()
            };
            passes.map(pass).collect::<Vec<Vec<_>>>()
        };
        // a call alone is cut where a run is
        assert_eq!(
            laid(&[(100, 500)], 256, 32),
            [
                vec![(0, 100..256)],
                vec![(0, 256..512)],
                vec![(0, 512..600)]
            ]
        );
        // what others bring moves no cut of a call, and a call has at most one part a pass
        assert_eq!(
            laid(&[(0, 200), (240, 60), (512, 40)], 256, 32),
            [
                vec![(0, 0..200), (1, 240..256), (2, 512..552)],
                vec![(1, 256..300)]
            ]
        );
        // a part that does not fit waits, and a smaller one behind it goes on
        assert_eq!(
            laid(&[(0, 200), (0, 100), (0, 56)], 256, 32),
            [vec![(0, 0..200), (2, 0..56)], vec![(1, 0..100)]]
        );
        assert_eq!(
            laid(&[(5, 1), (6, 1), (7, 1)], 32, 2),
            [vec![(0, 5..6), (1, 6..7)], vec![(2, 7..8)]]
        );
        assert_eq!(
            laid(&[(5, 1), (6, 1)], 256, 1),
            [vec![(0, 5..6)], vec![(1, 6..7)]]
        );
    }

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
