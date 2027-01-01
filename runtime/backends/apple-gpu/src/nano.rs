// =============================================================================
// File: nano.rs
// Description: The Metal NemoChonk Nano engine: its seats' records in P, the reset of a seat, and the prompt and decode
//              rows of a step cut into passes over the sealed arena.
// Example: let engine = NanoEngine::of_resident(device, &metadata, bases, arena, seats)?;
// =============================================================================

//! A seat holds two kinds of record: the state of its 32 recurrent blocks, taken with its id, and extents of 2048
//! positions for its eight sparse blocks, taken as it is promised or grows. The state folds every row it saw, so a seat
//! starts at position zero, goes on where it stands, or behind a prefix handle where another stood ([`snapshots`]).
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

mod coded;
#[cfg(test)]
mod coded_device_tests;
mod drafting;
mod embed;
mod extents;
mod joined;
mod mixer;
pub(crate) use mixer::mixer_fixed_bytes;
mod on_device;
mod pass;
mod plan;
mod products;
mod rows;
mod snapshots;
mod sparse;
mod tower;
mod turns;
#[cfg(test)]
mod turns_device_tests;
mod units;
#[cfg(test)]
mod waiting_device_tests;

use std::collections::VecDeque;
use std::ops::Range;
use std::time::{Duration, Instant};

use tenta_device::plugin::refusal::RefusalClass;
use tenta_device::plugin::repr::{RefusalReasonRepr, SeatAcquireRepr};
use tenta_execution_artifact::ResidentMetadata;
use tenta_pool_runtime::head_drafts::CatchingUp;
use tenta_schedule::image_rows::{CallPlan, ImageCursor};
use tenta_schedule::nemochonk::{Crew, hand_out, prompt_cuts};

use crate::device::{MetalBuffer, MetalDevice};
use crate::engine::picks::SuppressedList;
use crate::error::MetalError;
use crate::kernels::NanoDelta;
use crate::nano_price::{
    BLOCKS, CUT_SEATS, HISTORY_BYTES, LIMIT, MATRIX_BYTES, MODEL_WIDTH, NanoAsked, PROMPT_ROWS,
    RECURRENT_BLOCKS, ROWS, STEP_ROWS, STREAMS, VOCABULARY, WAITING_ROWS, extents, slot,
    slot_words, state_record_bytes,
};
use crate::placement::{BatchRoom, CacheKind, METAL_BLOCK_POSITIONS, SeatFigures, SeatPlan};
use crate::platform::{PackedPrompt, PassAnswers, Pick};
use crate::refusal::{AppleRefusal, AppleResult};
use crate::seats::{RecordRoom, SeatPool};
use crate::stream_program::PromptPacking;

use drafting::Drafting;
use embed::Embedding;
pub(crate) use embed::Starts;
use extents::{LentExtents, SeatExtents};
use joined::{CLOSING, RunLoan};
use on_device::{
    Behind, HeadFollows, HeadStores, NanoHead, NanoOnDevice, SeatPass, StoredRows, Stretch,
};
use pass::{Asked, NanoHeld, Parts, Stop, named};
use plan::NanoPlan;
use products::NanoTiles;
use rows::{NanoRows, Waits};
use snapshots::Kept;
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
    /// Positions whose extents stay through a cut.
    promised: usize,
    standing: Standing,
    /// What its prompt took of its tower seat's rows.
    images: ImageCursor,
    waiting: Waiting,
    drafting: Drafting,
    /// Where the prompt of its next prompt rows ends, as the host notes it before each call.
    prompt_end: Option<usize>,
    kept: Option<Kept>,
    /// Where the prompt ends that gave the loan of a run back ([`joined`]): it borrows no more.
    gave_back: Option<usize>,
}

impl Seat {
    /// It holds no position, whatever its records hold.
    fn forget(&mut self) {
        self.standing = Standing::Whole;
        self.images = ImageCursor::default();
        self.waiting.forget();
        self.drafting.begin();
    }
}

/// **The rows of a drafting seat that its state does not hold yet.** A verify leaves the state where it was and its own rows
/// here, so a draft the target refuses is never taken back out of a state: the next pass runs the kept ones first and
/// stores them ([`Waits`]).
#[derive(Default)]
struct Waiting {
    /// One buffer of [`crate::nano_price::WAITING_BYTES`], a part of the record of a drafting seat, or none.
    room: Vec<MetalBuffer>,
    /// The rows that wait and are the seat's.
    rows: usize,
    /// The plane their rates lie in.
    side: usize,
    pending: Option<Pending>,
}

/// A verify nobody has committed: its rows, how many of them have run, and the first with no number. **A verify of one row is
/// an ordinary step, kept as it ran** (ABI group 22), so it waits nowhere and takes no record.
#[derive(Clone, Copy)]
struct Pending {
    rows: usize,
    ran: usize,
    lost: Option<usize>,
}

impl Waiting {
    /// No row waits.
    fn forget(&mut self) {
        self.rows = 0;
        self.pending = None;
    }

    /// How a pass of `rows` of its seat's rows meets them, where any wait or stay waiting.
    fn waits(&self, rows: usize) -> Option<Waits> {
        let side = self.side;
        match self.pending.filter(|own| own.rows > 1) {
            Some(own) => Some(Waits {
                waiting: self.rows + own.ran,
                stored: self.rows,
                side,
            }),
            None if self.rows > 0 => Some(Waits {
                waiting: self.rows,
                stored: self.rows + rows,
                side,
            }),
            None => None,
        }
    }

    /// That pass has run: the state holds the rows that waited, and a verify's own wait in their place.
    fn ran(&mut self, rows: usize) {
        self.side = 1 - self.side;
        self.rows = 0;
        if let Some(own) = &mut self.pending {
            own.ran += rows;
        }
    }
}

/// **One seat's part of a step**: its rows from position `first` on, and what the last ones answer, a pick each.
#[derive(Clone, Copy)]
struct Call<'a> {
    seat: usize,
    first: usize,
    starts: Starts<'a>,
    picks: &'a [Pick],
    /// Whether its rows are a prompt's: a decode row may run beside them.
    prompt: bool,
    /// Where the prompt its rows are part of ends, or none for rows that are no prompt's.
    prompt_end: Option<usize>,
}

impl Call<'_> {
    const fn end(&self) -> usize {
        self.first + self.starts.tokens.len()
    }

    /// The positions whose logits are asked for.
    fn heads(&self) -> Range<usize> {
        if Pick::none_answered(self.picks) {
            return self.end()..self.end();
        }
        self.end() - self.picks.len()..self.end()
    }

    /// The same of one of its parts.
    fn heads_in(&self, positions: &Range<usize>) -> Range<usize> {
        let own = self.heads();
        own.start.max(positions.start)
            ..own
                .end
                .min(positions.end)
                .max(own.start.max(positions.start))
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
    /// The first of them that left the finite numbers, and the first place where any did.
    lost: Option<(usize, String)>,
    /// Where their readouts lie, as the stretch that ended the pass says ([`on_device::StretchRan`]).
    readouts: [Range<usize>; 2],
}

/// A call as a cut pass knows it again. Its image rows are part of it: two pictures of one size have the same tokens, and a
/// seat cut to nothing keeps its pass.
struct Awaited {
    prompt_end: Option<usize>,
    seat: usize,
    first: usize,
    tokens: Vec<u32>,
    images: Option<(CallPlan, Vec<u8>)>,
    picks: Vec<Pick>,
}

impl Awaited {
    fn of(call: &Call<'_>) -> Self {
        let images = call.starts.images;
        Self {
            seat: call.seat,
            prompt_end: call.prompt_end,
            first: call.first,
            tokens: call.starts.tokens.to_vec(),
            images: images.map(|own| (own.plan.clone(), own.rows.to_vec())),
            picks: call.picks.to_vec(),
        }
    }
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
                let images = own.images.as_ref().map(|(plan, rows)| (plan, &rows[..]));
                (own.seat, own.first) == (call.seat, call.first)
                    && own.prompt_end == call.prompt_end
                    && own.picks == call.picks
                    && own.tokens == call.starts.tokens
                    && images == call.starts.images.map(|own| (own.plan, own.rows))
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

/// **What the rows of a step answer**: every call's asked ones behind one another, whatever pass they run in.
struct Answers {
    /// For each call its first position asked for, and its row here.
    calls: Vec<(usize, usize)>,
    rows: Vec<(Pick, PassAnswers)>,
}

impl Answers {
    fn of(calls: &[Call<'_>]) -> Self {
        let mut own = Self {
            calls: Vec::with_capacity(calls.len()),
            rows: Vec::new(),
        };
        for call in calls {
            own.calls.push((call.heads().start, own.rows.len()));
            let picks = call.picks.iter().filter(|_| !call.heads().is_empty());
            own.rows
                .extend(picks.map(|&pick| (pick, PassAnswers::default())));
        }
        own
    }

    /// Where the answer of the `call`th call's `position` stands.
    fn row(&self, call: usize, position: usize) -> usize {
        let (first, at) = self.calls[call];
        at + position - first
    }

    fn in_order(self) -> PassAnswers {
        let mut all = PassAnswers::default();
        self.rows.into_iter().for_each(|own| all.extend(own.1));
        all
    }
}

/// The passes `first..end` runs in, each up to the next multiple of `rows`.
fn cuts(first: usize, end: usize, rows: usize) -> Vec<Range<usize>> {
    prompt_cuts(first..end, rows)
        .into_iter()
        .flatten()
        .collect()
}

/// **The passes of a step whose calls have `(first position, rows)`.** A call's rows are cut at every multiple of `cut`
/// positions, and a pass holds the next cut of every call in order, up to `most` rows and `seats` calls.
fn passes(calls: &[(usize, usize)], cut: usize, most: usize, seats: usize) -> Vec<Vec<Part>> {
    let left = calls.iter();
    let left = left.map(|&(first, rows)| VecDeque::from(cuts(first, first + rows, cut)));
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

/// **Where `rows` from position `first` on end**, or none where there is no row, or one past `window`: a seat has no extent
/// for it, and an attention no address.
fn end_within(window: usize, first: usize, rows: usize) -> Option<usize> {
    let end = first.checked_add(rows)?;
    (end > first && end <= window).then_some(end)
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

    /// What the last pass's device picked of row `row` of those logits, or none where the host does.
    fn picked(&self, row: usize) -> Option<PassAnswers> {
        match self {
            Self::Exact(_) => None,
            Self::OnDevice(own) => own.picked(row),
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
    /// Whether the rows that follow are a run the engine took ([`Self::takes_joined`]).
    run_asked: bool,
    cut: Option<CutPass>,
    /// What a long prompt borrowed of the pool ([`joined`]).
    loan: Option<RunLoan>,
    /// How often a promise called it in.
    loans_called_in: u64,
    /// The bytes of the pages that prefix handles hold.
    handle_pages: u64,
    /// What the last layer of a run took last.
    closing: Duration,
    /// Whether prompt passes keep the state the host's snapshot store may ask for ([`snapshots`]).
    keeps: bool,
    /// The pages set aside for them.
    aside: Vec<MetalBuffer>,
    /// The seat for which the host was last asked for a prefix, and the extents handles alone held then.
    asked_beside: Option<(usize, usize)>,
    /// Whether a seat has been asked to verify a draft: from then on a promise takes the seat's drafting record too.
    verifies: bool,
    /// The state a cut pass writes, a record for each of up to [`CUT_SEATS`] seats; none under the exact plan.
    walked: Vec<Vec<[MetalBuffer; 2]>>,
    seats: Vec<Seat>,
    /// The seats' ids, held positions and step times, and the budget their records are charged to.
    pool: SeatPool,
    window: usize,
    /// The blocks the plan cut, and those one request can have.
    cut_blocks: usize,
    pool_blocks: usize,
    /// The extents of every seat and handle, at most as many as the pool's positions make.
    extents: SeatExtents,
    page: u64,
    /// The tokens no pick answers.
    suppressed: Vec<u32>,
    /// The model's prediction head, where one is attached.
    head: Option<NanoHead>,
    mixer: Option<Box<mixer::Attachment>>,
    /// What the head has read of new prompts since the last pass of the rows themselves.
    catching_up: CatchingUp,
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
        let embedding = Embedding::new(plan.embedding, "token_embd.weight")?;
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
                own.take_short(device, &parts, arena)?;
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
            run_asked: false,
            cut: None,
            loan: None,
            loans_called_in: 0,
            handle_pages: 0,
            closing: CLOSING,
            keeps: false,
            aside: Vec::new(),
            asked_beside: None,
            verifies: false,
            walked,
            seats: (0..seats.seats).map(|_| Seat::default()).collect(),
            pool,
            window: seats.window,
            cut_blocks: seats.pool_blocks,
            pool_blocks: seats.pool_blocks,
            extents: SeatExtents::new(seats.seats, seats.window, most_extents(&seats), page)?,
            page,
            suppressed: Vec::new(),
            head: None,
            mixer: None,
            catching_up: CatchingUp::default(),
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

    /// The rows that follow are a run that [`Self::takes_joined`] took, or any others.
    pub(crate) const fn set_prompt_run(&mut self, run: bool) {
        self.run_asked = run;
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

    pub(crate) fn set_suppressed(&mut self, tokens: &[u32], list: Option<SuppressedList>) {
        if let Passes::OnDevice(own) = &mut self.passes {
            own.suppress(tokens, list);
        }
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
            let drafting = self.seats.iter().filter(|own| !own.waiting.room.is_empty());
            states.count() as u64 * self.state_bytes()
                + self.page_bytes_held()
                + self.loan_bytes()
                + self.extents.in_use() as u64 * self.extents.charged()
                + drafting.count() as u64 * self.drafting_bytes()
        })
    }

    /// What the device has free, no more than the account's cap leaves it (ABI 52), or none without an account.
    fn account_room(&self) -> Option<u64> {
        let account = self.pool.account()?;
        let own = account.reach().saturating_sub(account.own_mapped());
        Some(account.free().min(own))
    }

    /// The extents the seats may still take.
    fn free_extents(&self) -> usize {
        let left = self.extents.free();
        let Some(free) = self.account_room() else {
            return left;
        };
        let free = free + self.pages_to_give() + self.loan_bytes();
        let free = free / self.extents.charged();
        usize::try_from(free).map_or(left, |free| free.min(left))
    }

    /// The same in the blocks the host counts, no more than the pool it cut.
    fn free_blocks(&self) -> usize {
        (self.free_extents() * EXTENT_BLOCKS).min(self.pool_blocks)
    }

    /// **[`take_record`], for which a loan that is out is called in** where the pool lacks the room, and asked once more.
    fn take_from_the_loan(
        &mut self,
        device: &MetalDevice,
        bytes: u64,
        sizes: &[usize],
    ) -> AppleResult<Vec<MetalBuffer>> {
        let made = take_record(&mut self.pool, device, bytes, sizes);
        if made.as_ref().is_err_and(is_short) && self.call_the_loan_in()? {
            return take_record(&mut self.pool, device, bytes, sizes);
        }
        made
    }

    /// Gives `seat` its state, zero in every number, where it holds none.
    fn own_state(&mut self, device: &MetalDevice, seat: usize) -> AppleResult<()> {
        if !self.seats[seat].state.is_empty() {
            return Ok(());
        }
        let bytes = self.state_bytes();
        let sizes = [MATRIX_BYTES, HISTORY_BYTES].repeat(RECURRENT_BLOCKS);
        let mut made = self.take_from_the_loan(device, bytes, &sizes);
        if made.as_ref().is_err_and(is_short) && !self.asks_for_a_prefix(seat) {
            while made.as_ref().is_err_and(is_short) && self.drop_a_page()? {
                made = take_record(&mut self.pool, device, bytes, &sizes);
            }
        }
        let made = made.map_err(|refusal| {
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
        let held = self.pool.held(seat);
        loop {
            let pool = (&mut self.pool, device);
            match self.extents.grow(pool, seat, held, positions) {
                Err(refusal)
                    if is_short(&refusal)
                        && (self.call_the_loan_in()? || self.drop_a_page()?) => {}
                grown => return grown,
            }
        }
    }

    /// **The same for a promise**, where the host can still give a prefix back before the pages set aside go; those of a request
    /// that `opens` are part of what it asks for, and so is its seat's drafting record: at its first verify a pool that prefixes
    /// fill has no room for one. A long prompt asks for the room of its loan too ([`Self::lacks_a_loan`]). A host with nothing to
    /// give seats it without.
    fn grow_beside_pages(
        &mut self,
        device: &MetalDevice,
        seat: usize,
        positions: usize,
        opens: bool,
    ) -> AppleResult<()> {
        let short = AppleRefusal::BudgetShort {
            asked: self.snapshot_record_bytes().unwrap_or(0),
            free: 0,
        };
        // a long prompt's loan goes before anything a client may miss
        if self.lacks_beside_the_loan(seat, positions, opens) {
            self.call_the_loan_in()?;
        }
        let drafts = !opens || self.takes_drafting(device, seat)?;
        let aside = self.set_aside(device)? && drafts;
        let all = (aside && !self.lacks_a_loan(seat, positions)) || !opens;
        if !all && self.asks_for_a_prefix(seat) {
            return Err(short);
        }
        let held = self.pool.held(seat);
        let pool = (&mut self.pool, device);
        match self.extents.grow(pool, seat, held, positions) {
            Err(refusal) if is_short(&refusal) && all && self.asks_for_a_prefix(seat) => {
                Err(refusal)
            }
            Err(refusal) if is_short(&refusal) => {
                let mut grown = self.grow(device, seat, positions);
                while grown.as_ref().is_err_and(is_short) && self.drop_an_unread_drafting()? {
                    grown = self.grow(device, seat, positions);
                }
                grown
            }
            grown => grown,
        }
    }

    /// The extents `seat` lacks to hold `positions`.
    fn lacking(&self, seat: usize, positions: usize) -> usize {
        self.extents.lacking(seat, self.pool.held(seat), positions)
    }

    /// Gives back the extents of `seat` behind its first `kept`, and answers how many nobody holds any more.
    fn keep(&mut self, seat: usize, kept: usize) -> AppleResult<usize> {
        let viewed = &mut self.seats[seat].drafting.viewed;
        *viewed = kept.saturating_mul(LIMIT).min(*viewed);
        let given = self.extents.keep(&mut self.pool, seat, kept)?;
        self.settle_extents();
        Ok(given)
    }

    /// **Starts `seat` again**: it holds no position, and its state is zero. No pass is running, for each ends inside its
    /// call.
    fn restart(&mut self, seat: usize) -> AppleResult<()> {
        self.give_up(seat)?;
        if let Some(own) = &mut self.mixer {
            own.mixer.clear(seat);
        }
        let own = &mut self.seats[seat];
        if own.written {
            for buffer in own.state.as_flattened_mut() {
                buffer.as_bytes_mut().fill(0);
            }
        }
        own.written = false;
        own.forget();
        self.pool.set_held(seat, 0);
        Ok(())
    }

    /// Gives up the cut pass that holds rows of `seat`, if one does, and the loan its prompt took.
    fn give_up(&mut self, seat: usize) -> AppleResult<()> {
        let own = |cut: &CutPass| cut.calls.iter().any(|call| call.seat == seat);
        self.cut = self.cut.take().filter(|cut| !own(cut));
        if self.loan.as_ref().is_some_and(|loan| loan.seat == seat) {
            self.end_loan()?;
        }
        Ok(())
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
            let opens = self.seats[seat].promised == 0;
            match self.grow_beside_pages(device, seat, positions, opens) {
                Ok(()) => self.asked_beside = None,
                Err(refusal) if is_short(&refusal) => {
                    return Ok(Some(self.shortfall(seat, positions, opens)));
                }
                Err(refusal) => return Err(refusal),
            }
        }
        if self.seats[seat].promised == 0 {
            // another request's prompt may borrow
            self.seats[seat].gave_back = None;
        }
        self.seats[seat].promised = positions;
        let kept = extents(positions.max(self.pool.held(seat)));
        if kept < self.extents.held(seat) {
            // a pass that stopped wrote its first layers there
            self.give_up(seat)?;
        }
        self.keep(seat, kept)?;
        Ok(None)
    }

    /// The extents a promise of `positions` to `seat` takes, with those that its records are worth where a request `opens`.
    fn missing(&self, seat: usize, positions: usize, opens: bool) -> usize {
        let mut missing = self.lacking(seat, positions);
        if opens && !self.all_aside() {
            missing += self.page_extents();
        }
        if opens && self.lacks_drafting(seat) {
            missing += self.drafting_extents();
        }
        if opens && self.asked_beside.is_some() && self.lacks_a_loan(seat, positions) {
            missing += self.loan_extents();
        }
        missing
    }

    /// Whether that is more than the pool has free while a loan is out.
    fn lacks_beside_the_loan(&self, seat: usize, positions: usize, opens: bool) -> bool {
        let extent = self.extents.charged();
        let wanted = self.missing(seat, positions, opens) as u64 * extent;
        self.loan.is_some() && self.account_room().is_some_and(|room| room < wanted)
    }

    /// What `seat` lacks for `positions`, and what there is: always less, for the extents were just refused.
    fn shortfall(&self, seat: usize, positions: usize, opens: bool) -> (usize, usize) {
        let missing = self.missing(seat, positions, opens);
        let wanted = missing.max(1) * EXTENT_BLOCKS;
        let room = self.free_blocks().min(wanted - 1);
        // a shortage of the device's room and not of the budget's own arithmetic is one the host waits for
        if let Some(account) = self.pool.account() {
            let extent = self.extents.charged();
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
        self.restart(seat)?;
        self.drop_kept(seat)?;
        // what it shares is not written again, so those promised in its place are others
        let kept = match self.extents.shared_positions(seat) {
            0 => extents(self.seats[seat].promised),
            _ => 0,
        };
        let given = self.keep(seat, kept)?;
        Ok(given * EXTENT_BLOCKS)
    }

    /// **Gives `seat` back whole**: its positions, its extents and its promise. Its id keeps a state, now zero.
    pub(crate) fn release(&mut self, seat: usize) -> AppleResult<()> {
        self.pool.admit(seat)?;
        self.restart(seat)?;
        self.drop_kept(seat)?;
        self.seats[seat].promised = 0;
        self.keep(seat, 0)?;
        self.drop_drafting(seat)?;
        self.pool.release(seat)
    }

    /// **`retire_seat`**: the id goes back with everything it holds. Refused with nothing given for an id nobody took,
    /// or one that still holds positions.
    pub(crate) fn retire(&mut self, seat: usize) -> AppleResult<()> {
        self.pool.retire(seat)?;
        self.give_up(seat)?;
        self.drop_kept(seat)?;
        self.keep(seat, 0)?;
        self.seats[seat].waiting.forget();
        self.drop_drafting(seat)?;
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
        let lacking = |&(seat, end): &(usize, usize)| self.lacking(seat, end);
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
        let end = end_within(self.window, first, tokens.len()).ok_or(
            AppleRefusal::MalformedStepPayload("no token, or positions past the seat's window"),
        )?;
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
        } else if self.extents.shared_positions(seat) > 0 {
            return Err(AppleRefusal::NotComputed(format!(
                "a step from position zero over the prefix seat {seat} shares: it is cut to nothing first"
            )));
        }
        self.own_state(device, seat)?;
        self.grow(device, seat, end)?;
        if self.mixer.is_some() && self.seats[seat].promised == 0 && !self.drafting_let_go(seat) {
            self.takes_drafting(device, seat)?;
        }
        Ok(())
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
            picks: &[pick],
            prompt: self.prompt_rows,
            prompt_end: self.noted_end(seat, self.prompt_rows),
        };
        self.step(device, arena, &[call])
    }

    /// Where the prompt of `seat` ends, for rows of a `prompt`.
    fn noted_end(&self, seat: usize, prompt: bool) -> Option<usize> {
        let own = self.seats.get(seat).filter(|_| prompt)?;
        own.prompt_end
    }

    /// **A prompt chunk of each of several seats**, image rows among a chunk's own as in [`Self::step_from`].
    pub(crate) fn step_prompts(
        &mut self,
        device: &MetalDevice,
        arena: &MetalBuffer,
        runs: &[PackedPrompt<'_>],
    ) -> AppleResult<PassAnswers> {
        let runs = runs.iter().map(|run| Call {
            seat: run.seat,
            first: run.first,
            starts: Starts {
                tokens: run.tokens,
                images: run.images,
            },
            picks: std::slice::from_ref(&run.pick),
            prompt: run.kind == tenta_pool_runtime::RunKind::Prompt,
            prompt_end: self.noted_end(run.seat, run.kind == tenta_pool_runtime::RunKind::Prompt),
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
        let picked = picked.chunks(1);
        let picked = picked.chain(std::iter::repeat(&[Pick::Logits][..]));
        let calls = steps
            .iter()
            .zip(picked)
            .map(|((seat, first, token), picks)| Call {
                seat: *seat,
                first: *first,
                starts: Starts {
                    tokens: std::slice::from_ref(token),
                    images: None,
                },
                picks,
                prompt: false,
                prompt_end: None,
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
        if let ([call], true, Some(until)) = (calls, on_units, until)
            && self.is_joined(call)
        {
            return self.step_joined(device, arena, call, until);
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
            self.give_up(call.seat)?;
            self.admit_run(device, call.seat, call.first, call.starts.tokens)?;
        }
        for call in calls {
            self.ready_kept(device, call)?;
        }
        let (most, seats) = match &self.passes {
            Passes::Exact(_) => (ROWS, 1),
            Passes::OnDevice(_) => (on_device::most_rows(self.kind()), STEP_ROWS),
        };
        let spans = calls.iter().map(|own| (own.first, own.starts.tokens.len()));
        let passes = passes(&spans.collect::<Vec<_>>(), most, most, seats);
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
            self.restart(call.seat)?;
        }
        let (answers, seconds) = self.run(device, arena, calls, &passes)?;
        for (call, seconds) in calls.iter().zip(seconds) {
            self.commit(call, seconds)?;
        }
        Ok(answers)
    }

    /// Runs the `passes` of `calls` whole, and answers their rows in order and each one's seconds. A refusal leaves the
    /// seats of the passes begun [`Standing::Broken`].
    fn run(
        &mut self,
        device: &MetalDevice,
        arena: &MetalBuffer,
        calls: &[Call<'_>],
        passes: &[Vec<Part>],
    ) -> AppleResult<(PassAnswers, Vec<f64>)> {
        let mut answers = Answers::of(calls);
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
        Ok((answers.in_order(), seconds))
    }

    // ---- a verify --------------------------------------------------------------------------------

    /// Whether `seat` has a verify nobody has committed.
    pub(crate) fn verify_pending(&self, seat: usize) -> bool {
        self.pending_rows(seat).is_some()
    }

    /// The rows of that verify.
    pub(crate) fn pending_rows(&self, seat: usize) -> Option<usize> {
        let own = self.seats.get(seat)?.waiting.pending?;
        Some(own.rows)
    }

    /// **Runs a decode row for every token of `runs`**, `(seat, position, tokens)` each, and answers all of them in order. A
    /// row's bits are those of a step that carries it alone. No state moves until [`Self::commit_verified`] says how many of
    /// a seat's rows are its own.
    ///
    /// # Errors
    ///
    /// The exact plan, whose recurrence has no such rows; a run a seat cannot take; or a refusal of the device, which
    /// leaves the seats of the passes begun [`Standing::Broken`].
    pub(crate) fn verify_batch(
        &mut self,
        device: &MetalDevice,
        arena: &MetalBuffer,
        runs: &[(usize, usize, &[u32])],
        picked: &[Pick],
    ) -> AppleResult<PassAnswers> {
        if !self.prompts_on_units() {
            return Err(AppleRefusal::NotComputed(
                "a verify of NemoChonk Nano under the exact plan".to_owned(),
            ));
        }
        let rows = runs.iter().map(|run| run.2.len()).sum::<usize>();
        let mut picks = picked.to_vec();
        picks.resize(rows, Pick::Logits);
        let mut left = &picks[..];
        let mut calls = Vec::with_capacity(runs.len());
        for &(seat, first, tokens) in runs {
            if calls.iter().any(|own: &Call<'_>| own.seat == seat) {
                return Err(AppleRefusal::MalformedStepPayload(
                    "two verifies of one seat in a call",
                ));
            }
            if tokens.len() > WAITING_ROWS {
                return Err(AppleRefusal::NotComputed(format!(
                    "a verify of {} rows: a seat keeps {WAITING_ROWS} apart from its state",
                    tokens.len()
                )));
            }
            self.pool.admit(seat)?;
            if self.verify_pending(seat) || first != self.pool.held(seat) {
                return Err(AppleRefusal::NotComputed(
                    "a verify of a seat that stands elsewhere, or waits for a commit".to_owned(),
                ));
            }
            self.give_up(seat)?;
            self.admit_run(device, seat, first, tokens)?;
            if tokens.len() > 1 {
                self.verifies = true;
                self.own_drafting(device, seat)?;
            }
            let (own, rest) = left.split_at(tokens.len());
            left = rest;
            calls.push(Call {
                seat,
                first,
                starts: Starts {
                    tokens,
                    images: None,
                },
                picks: own,
                prompt: false,
                prompt_end: None,
            });
        }
        self.prompt_rows = false;
        for call in &calls {
            if call.first == 0 {
                self.restart(call.seat)?;
            }
            self.seats[call.seat].waiting.pending = Some(Pending {
                rows: call.starts.tokens.len(),
                ran: 0,
                lost: None,
            });
        }
        let spans = calls.iter().map(|own| (own.first, own.starts.tokens.len()));
        // a run is cut where a seat's positions pass into its next extent, and nowhere else
        let passes = passes(
            &spans.collect::<Vec<_>>(),
            PROMPT_ROWS,
            STEP_ROWS,
            STEP_ROWS,
        );
        let ran = self.run(device, arena, &calls, &passes);
        if ran.is_err() {
            for call in &calls {
                self.seats[call.seat].forget_rows();
            }
        }
        let (answers, seconds) = ran?;
        for (call, seconds) in calls.iter().zip(seconds) {
            self.pool.set_occupancy(call.seat, seconds);
        }
        Ok(answers)
    }

    /// **Ends the verify of `seat` with its first `kept` rows**: it stands behind them, and the next pass that carries it
    /// stores them.
    pub(crate) fn commit_verified(&mut self, seat: usize, kept: usize) -> AppleResult<()> {
        self.pool.admit(seat)?;
        let held = self.pool.held(seat);
        let own = &mut self.seats[seat];
        let ends = |own: &Pending| kept <= own.rows && (own.rows > 1 || kept == 1);
        let Some(pending) = own.waiting.pending.filter(ends) else {
            return Err(AppleRefusal::NotComputed(format!(
                "a commit of {kept} rows of a seat whose verify has fewer, one it keeps, or none"
            )));
        };
        own.waiting.pending = None;
        own.waiting.rows = if pending.rows > 1 { kept } else { 0 };
        if pending.lost.is_some_and(|lost| lost < kept) {
            own.standing = Standing::NoNumber;
        }
        if own.standing == Standing::NoNumber {
            own.waiting.rows = 0;
        }
        own.drafting.head.commit(held, kept);
        if let Some(own) = &mut self.mixer {
            own.mixer.commit(seat, held + kept);
        }
        self.pool.set_held(seat, held + kept);
        self.settle_let_go(seat)
    }

    // ---- a pass ----------------------------------------------------------------------------------

    /// `call` has run: its seat holds its rows.
    fn commit(&mut self, call: &Call<'_>, seconds: f64) -> AppleResult<()> {
        self.kept_by(call);
        crate::platform::count_headless(call.heads().is_empty());
        if let Some(images) = call.starts.images {
            self.seats[call.seat].images = images.plan.after;
        }
        if let Some(own) = &mut self.mixer {
            own.mixer.commit(call.seat, call.end());
        }
        self.pool.set_held(call.seat, call.end());
        self.pool.set_occupancy(call.seat, seconds);
        self.settle_let_go(call.seat)
    }

    /// Runs one pass from its first block to its last, on the records of its seats, and answers the calls that end in it.
    fn whole_pass(
        &mut self,
        device: &MetalDevice,
        arena: &MetalBuffer,
        calls: &[Call<'_>],
        parts: &[Part],
        answers: &mut Answers,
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
                readouts: [0..0, 0..0],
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
                    Err(Stop::NoNumber(place)) => own.lost = Some((0, place)),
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
        let drafts = self.head.is_some();
        // the head reads a prompt's rows behind the last block, and what it has not read before them says nothing
        let stores = parts.iter().map(|part| self.stores(&calls[part.call]));
        let stores = stores.collect::<Vec<_>>();
        for (part, _) in parts.iter().zip(&stores).filter(|own| *own.1) {
            self.show(calls[part.call].seat, part.positions.start);
        }
        // A skipped prefix needs no follow. Capture all spans in a mixed pass
        // so their physical row offsets still agree with the target's.
        let follow = self.mixer.as_ref().is_some_and(|own| {
            parts.iter().any(|part| {
                let call = &calls[part.call];
                // Keep a suspended prompt's taps independent of any seat's
                // loan or drafting decision between two cuts.
                (copied || (own.mixer.holds(call.seat) && !self.drafting_let_go(call.seat)))
                    && !call
                        .prompt_end
                        .is_some_and(|end| mixer::outside(&part.positions, end))
            })
        });
        // a seat alone in its pass has its next draft in the call of its verify, whatever records idle seats hold; several share
        // the passes of one
        let mut head = self.head.as_mut();
        let mut ahead = None;
        let mut seats = self.seats.iter_mut().map(Some).collect::<Vec<_>>();
        let mut walked = self.walked.iter_mut();
        let mut stored = Vec::new();
        let mut running = Vec::with_capacity(parts.len());
        let mut picks = Vec::new();
        for ((part, laid), stores) in parts.iter().zip(laid).zip(stores) {
            let call = &calls[part.call];
            let own = seats.get_mut(call.seat).and_then(Option::take);
            let own = own.ok_or(AppleRefusal::OutOfRange)?;
            let copy = if copied { walked.next() } else { None };
            let Some(span) = laid.span else { continue };
            let waits = own.waiting.waits(span.rows);
            let heads = call.heads_in(&part.positions);
            let own_picks = heads.clone().map(|at| call.picks[at - call.heads().start]);
            picks.extend(own_picks);
            let heads = heads.len();
            // the host keeps the readout before a prompt's next row, and every one of a text's
            let read = match () {
                () if stores => 1,
                () if drafts => own.drafting.head.reads(false, &part.positions, span.rows),
                () => 0,
            };
            own.drafting.head.forget_behind();
            let verify = own.waiting.pending.is_some_and(|own| own.ran == 0);
            let plain = own.waiting.pending.is_none() && kind == RowKind::Decode;
            let whole = (verify || plain && call.starts.tokens.len() == 1) && !copied;
            if whole && parts.len() == 1 && part.positions == (call.first..call.end()) {
                let reach = self.extents.reach(call.seat, call.first);
                ahead = head
                    .take()
                    .and_then(|head| own.drafting.ahead(head, call, reach));
            }
            if stores {
                let first = part.positions.start;
                let before = own.drafting.head.readout_before(first);
                stored.push(StoredRows {
                    at: running.len(),
                    tokens: &call.starts.tokens[first - call.first..][..span.rows],
                    before: before.map(Vec::as_slice),
                });
            }
            let positions = &part.positions;
            let inside = |own: &&mut Kept| positions.start < own.at && own.at <= positions.end;
            let kept = own.kept.as_mut().filter(|own| !own.written);
            let kept = kept.filter(inside).filter(|_| call.prompt_end.is_some());
            let pass = SeatPass {
                span,
                keeps: kept.map(|own| (own.at - positions.start, &mut own.page)),
                heads,
                readouts: read.max(heads),
                state: copy.unwrap_or(&mut own.state),
                extents: Vec::new(),
                waits: waits.map(|waits| (waits, &mut own.waiting.room)),
            };
            running.push((pass, (call.seat, &mut laid.lost, &mut laid.readouts)));
        }
        if running.is_empty() {
            return Ok((0., BLOCKS));
        }
        let behind = match (ahead, head.filter(|_| !stored.is_empty())) {
            (Some(own), _) => HeadFollows::Drafts(own),
            (None, Some(head)) => HeadFollows::Stores(HeadStores {
                head,
                seats: stored,
            }),
            (None, None) => HeadFollows::Rests,
        };
        let (mut held, notes): (Vec<_>, Vec<_>) = running.into_iter().unzip();
        let segments = if follow {
            held.iter()
                .zip(&notes)
                .map(|(own, (seat, ..))| mixer::MixerRows {
                    seat: *seat,
                    position: own.span.base,
                    count: own.span.rows,
                })
                .collect::<Vec<_>>()
        } else {
            Vec::new()
        };
        let mut lent = LentExtents::default();
        for (own, (seat, ..)) in held.iter_mut().zip(&notes) {
            own.extents = self.extents.lend(*seat, &mut lent);
        }
        let ran = match &mut self.passes {
            Passes::Exact(room) => match &mut held[..] {
                [
                    SeatPass {
                        span,
                        heads,
                        state,
                        waits: None,
                        ..
                    },
                ] => {
                    let asked = Asked {
                        base: span.base,
                        rows: span.rows,
                        head: *heads > 0,
                    };
                    let held = NanoHeld {
                        state,
                        extents: &mut lent.buffers,
                    };
                    match pass::run(device, &self.parts, arena, room, held, asked, &Workers) {
                        Ok(seconds) => Ok((seconds, BLOCKS, vec![None], Vec::new(), None)),
                        Err(Stop::NoNumber(place)) => {
                            Ok((0., BLOCKS, vec![Some((0, place))], Vec::new(), None))
                        }
                        Err(Stop::Refused(refusal)) => Err(refusal),
                    }
                }
                _ => Err(AppleRefusal::OutOfRange),
            },
            Passes::OnDevice(passes) => {
                let (target, picks) = ((&self.parts, arena), &picks[..]);
                let behind = Behind {
                    picks,
                    head: behind,
                    taps: self
                        .mixer
                        .as_mut()
                        .filter(|_| follow)
                        .map(|own| own.lend(kind)),
                };
                let held = (&mut held[..], &mut lent.buffers);
                let ran = passes.run(device, target, held, behind, kind, stretch);
                ran.map(|ran| {
                    let places = ran.lost.into_iter();
                    let places = places.map(|own| own.map(|own| (own.row, named(own.site))));
                    let places = places.collect();
                    (ran.seconds, ran.next, places, ran.readouts, ran.drafted)
                })
            }
        };
        self.extents.take_back(lent);
        let (mut seconds, next, places, readouts, drafted) = ran?;
        if next == BLOCKS
            && follow
            && let Some(own) = &mut self.mixer
        {
            seconds += own.record(device, kind, &segments)?;
        }
        let mut readouts = readouts.into_iter();
        for ((_, lost, kept), place) in notes.into_iter().zip(places) {
            // a block that ran before was the first
            *lost = lost.take().or(place);
            *kept = readouts.next().unwrap_or([0..0, 0..0]);
        }
        if let (Some(drafted), [part]) = (drafted, parts) {
            let own = &mut self.seats[calls[part.call].seat];
            own.drafting.head.drafted_behind(drafted);
        }
        Ok((seconds, next))
    }

    /// **What the pass that ended answers of its calls' rows**, picked on the host's workers. A seat whose rows left the
    /// finite numbers stands with none from here on, and every pick of it is the one that names no token; of a verify that
    /// is so from its first such row on, and the seat's standing the commit's to say.
    fn answer(
        &mut self,
        calls: &[Call<'_>],
        parts: &[Part],
        laid: &[Laid],
        answers: &mut Answers,
    ) -> AppleResult<()> {
        let mut logits_row = 0;
        let mut rows = Vec::new();
        for (
            Part {
                call: at,
                positions,
            },
            own,
        ) in parts.iter().zip(laid)
        {
            let call = &calls[*at];
            let seat = &mut self.seats[call.seat];
            let mut lost = own.lost.as_ref().map(|own| positions.start + own.0);
            if let Some((_, place)) = &own.lost {
                eprintln!(
                    "tenta-backend-apple-gpu: NemoChonk Nano: seat {} has no finite number at {place} in its positions \
                     {positions:?}: its rows answer no token until it starts again",
                    call.seat
                );
                match &mut seat.waiting.pending {
                    Some(pending) => {
                        let first = positions.start + own.lost.as_ref().map_or(0, |own| own.0);
                        pending.lost = pending.lost.or(Some(first - call.first));
                    }
                    None => seat.standing = Standing::NoNumber,
                }
            }
            if let Some(first) = seat.waiting.pending.and_then(|own| own.lost) {
                lost = Some(call.first + first);
            }
            let ran = own.span.is_some();
            for position in call.heads_in(positions) {
                let number = ran && lost.is_none_or(|lost| position < lost);
                rows.push((answers.row(*at, position), number.then_some(logits_row)));
                logits_row += usize::from(ran);
            }
        }
        let (passes, suppressed) = (&self.passes, &self.suppressed[..]);
        let logits = passes.logits();
        let mut slots = answers.rows.iter_mut().map(Some).collect::<Vec<_>>();
        let asked = rows.into_iter().filter_map(|(at, row)| {
            let own = slots.get_mut(at)?.take()?;
            Some((own, row))
        });
        let mut on_the_host = Vec::new();
        for (own, row) in asked {
            match row.and_then(|row| passes.picked(row)) {
                Some(answer) => own.1 = answer,
                None => on_the_host.push((own, row)),
            }
        }
        hand_out(&Workers, on_the_host.into_iter(), |_, (own, row)| {
            let row = answered(logits, suppressed, row);
            own.1 = PassAnswers::picked_on_the_host(&row, VOCABULARY, &[own.0]);
            Some(())
        })
        .ok_or(AppleRefusal::OutOfRange)?;
        self.note_readouts(calls, parts, laid, answers);
        // a pass cut by its blocks meets the same rows in every stretch, so they are stored where it ends
        for (part, span) in parts.iter().zip(laid.iter().map(|own| &own.span)) {
            if let Some(span) = span {
                self.seats[calls[part.call].seat].waiting.ran(span.rows);
            }
        }
        Ok(())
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
        Ok(CutPass {
            calls: calls.iter().map(Awaited::of).collect(),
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
        let mut answers = Answers::of(calls);
        self.answer(calls, &parts, &cut.laid, &mut answers)?;
        for call in calls {
            self.commit(call, cut.seconds)?;
        }
        Ok(answers.in_order())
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
        for (at, extent) in self.extents.of_seat(seat).enumerate() {
            let positions = held.saturating_sub(at * LIMIT).min(LIMIT);
            for block in 0..SPARSE_BLOCKS {
                let stored = extent.as_bytes();
                bytes.extend(&stored[plane_at(block)..][..positions * RECORD]);
                bytes.extend(&stored[index_at(block)..][..positions * INDEX]);
            }
        }
        bytes
    }

    /// Tests: what the prediction head holds of each position of `seat`.
    #[cfg(test)]
    pub(crate) fn head_rows(&self, seat: usize) -> Vec<Vec<u8>> {
        use crate::nano_price::{HEAD_BLOCK, INDEX, RECORD, index_at, plane_at};
        let extents = self.extents.of_seat(seat).collect::<Vec<_>>();
        let row = |position: usize| {
            let (own, at) = (extents[position / LIMIT].as_bytes(), position % LIMIT);
            let mut row = own[plane_at(HEAD_BLOCK) + at * RECORD..][..RECORD].to_vec();
            row.extend(&own[index_at(HEAD_BLOCK) + at * INDEX..][..INDEX]);
            row
        };
        (0..self.pool.held(seat)).map(row).collect()
    }

    /// The types the matrices lie in, the embedding's among them.
    #[cfg(test)]
    pub(crate) fn stored_types(&self) -> std::collections::BTreeSet<u32> {
        let plan = &self.parts.plan;
        let parts = plan.matrices().into_iter().map(|(part, _)| part.code);
        parts.chain([plan.embedding.code]).collect()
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
            let passes = passes(calls, most, most, seats).into_iter();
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
    fn a_run_ends_inside_the_window_and_its_table_of_extents() {
        let window = tenta_core_types::ModelShape::nemochonk_nano().context;
        assert_eq!(extents(window), turns::PLACES);
        // a step's row and the longest verify, from each of the last 512 positions
        for first in window - 512..window {
            for rows in [1, WAITING_ROWS] {
                let end = end_within(window, first, rows);
                assert_eq!(end, Some(first + rows).filter(|&end| end <= window));
                assert!(end.is_none_or(|end| extents(end) <= turns::PLACES));
            }
        }
        assert_eq!(end_within(window, window, 1), None);
        assert_eq!(end_within(window, 7, 0), None);
        assert_eq!(end_within(window, usize::MAX, 1), None);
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
