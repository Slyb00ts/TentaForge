// =============================================================================
// File: nano/on_device.rs
// Description: A NemoChonk Nano pass with no turn of the host: the routes, the picks and the attention are taken on the
//              device, a prompt's rows multiplied on the matrix units and a decode row's by the exact products.
// Example: let seconds = passes.run(device, &parts, arena, held, asked, RowKind::Prompt)?;
// =============================================================================

//! A block has two lanes, its attention with the shared branch behind it and its routed experts, which share no slot but
//! the status word. Their steps run side by side: a barrier stands between two steps, none inside one. Every write of the
//! streams reads the rows of the operations behind it, the next block's among them.
//!
//! A prompt's matrices read FP16 rows on the units ([`super::units`]), a decode row's `f32` rows as the exact pass's do;
//! the head keeps the exact product for both, and the recurrence the exact pass's kernels. The streams, the routes and
//! the sparse attention are `f32` ([`super::turns`]), where the exact pass adds a row's energy channel by channel and
//! takes routes and attention on the host, the attention in binary64.
//!
//! Nobody reads what a seat's rows but the last leave behind the last block, so its attention answers for those rows
//! alone, and for none where no logits are asked.
//!
//! **A pass holds rows of one seat or of several.** What a row reads of the weights is the same work beside other rows,
//! one dispatch for all of them. What reads or writes a seat is a dispatch a seat, over that seat's rows and records
//! alone: its recurrence, and its attention over its own positions, where the index picks for one seat and another
//! attends to all it holds. These run beside one another. So no sum of a row knows which rows are beside it.
//!
//! **A prompt pass may stop at a block's end and go on later.** Between two blocks it is its streams and nothing else:
//! the next block's rows are read from them again, with the same bits. Decode passes that run in between have streams of
//! their own; every other slot holds nothing a later block reads.

mod ahead;
mod drafts;
#[cfg(test)]
mod index_device_tests;
mod joined;
mod picks;
mod short;

use std::collections::VecDeque;
use std::ops::Range;
use std::time::Instant;

use tenta_pool_runtime::head_drafts::DraftedBehind;
use tenta_schedule::nemochonk::{BlockTimes, Clock, WalkRows};

use crate::device::{
    BatchSet, MetalBatch, MetalBuffer, MetalDevice, MetalDispatch, MetalView, MetalViewMut,
};
use crate::engine::picks::{
    PickBuffers, StagedPicks, SuppressedList, encode_picks, greedy_steps, record_places,
    stage_picks, take_record,
};
use crate::error::MetalError;
use crate::kernels::{NanoDeltaWaits, PickKernels};
use crate::nano_price::{
    BLOCKS, CHANNELS, HISTORY_BYTES, LIMIT, MATRIX_BYTES, MODEL_WIDTH, NORM_BYTES, PROMPT_ROWS,
    RECURRENT_BLOCKS, RECURRENT_HEADS, ROUTE_PICKS, SHARED_JOBS, SHORT_CODE, SPARSE_BLOCKS,
    STEP_ROWS, TILE_JOBS, VOCABULARY, bytes_at, coded_type, extents, wide, wide_bytes,
};
use crate::platform::{PassAnswers, Pick};
use crate::refusal::{AppleRefusal, AppleResult};
use crate::shape::PICK_RECORD_BYTES;

use ahead::Riding;
use short::{NanoShort, ShortSlots};

use super::coded::{CodedAnswer, CodedForm, CodedInputs, CodedRows, NanoCoded};
use super::pass::{
    ATTENTION_READ, ATTENTION_WRITE, EXPERT_READ, FEED_READ, FEED_WRITE, Parts, site, watched,
};
use super::plan::{
    NanoAttention, NanoBranch, NanoFeed, NanoPlace, NanoPlan, NormPair, PlannedBlock, Recurrent,
    RoutedFeed, Sparse, StreamsRead, StreamsWrite,
};
use super::products::{Inputs, NanoTiles, Run};
use super::rows::{Recurring, WALKED, Waits, rows_at, rows_at_mut};
use super::turns::{
    Advanced, NanoTurns, PassSpan, ResidualReading, RowKind, Stated, coder_grid, listed,
    shared_grid, tallest,
};
use super::units::{BytesAt, NanoUnits, UnitAnswer, UnitMatrix, tiles_of};

/// Blocks of a command buffer, but for the first: the device starts on that one while the host encodes the rest. A pass
/// that may stop gives every block its own.
const COMMITTED: usize = 8;

/// One dispatch, built as it is encoded.
type Build<'s> =
    Box<dyn for<'c> FnOnce(BatchSet<'c, 's>) -> Result<MetalDispatch<'c>, MetalError> + 's>;

fn build<'s, F>(dispatch: F) -> Build<'s>
where
    F: for<'c> FnOnce(BatchSet<'c, 's>) -> Result<MetalDispatch<'c>, MetalError> + 's,
{
    Box::new(dispatch)
}

pub(super) use ahead::AheadDraft;
pub(super) use drafts::{HeadRows, HeadStores, NanoHead, StoredRows, placed};
pub(super) use joined::{JoinedRows, LAST, streams_of};
pub(super) use picks::HeadTarget;

/// **What one seat has in a pass**: its rows, how many of the last ones' logits are asked for, and the records they are
/// written to.
pub(super) struct SeatPass<'a> {
    pub(super) span: PassSpan,
    pub(super) heads: usize,
    /// How many of the last rows leave their readouts, what the output matrix multiplies: those whose logits are asked for, and
    /// the decode rows of a drafting seat before them.
    pub(super) readouts: usize,
    /// The matrix and the history of every recurrent block.
    pub(super) state: &'a mut Vec<[MetalBuffer; 2]>,
    /// Where its extents lie among those the pass borrows, which seats that share one have there once.
    pub(super) extents: Vec<usize>,
    /// The rows of a drafting seat that its state does not hold, and the buffer they wait in.
    pub(super) waits: Option<(Waits, &'a mut Vec<MetalBuffer>)>,
    /// How many of its first rows its state is kept behind, and the page it is copied to.
    pub(super) keeps: Option<(usize, &'a mut Vec<MetalBuffer>)>,
}

/// **A seat of a pass**: its rows, and where its buffers stand in the pass's set, a matrix and a history for every
/// recurrent block and then the one its rows wait in where some may; and its extents, wherever they stand.
#[derive(Clone, Copy)]
struct SeatRows<'s> {
    span: PassSpan,
    set: usize,
    extents: &'s [usize],
    waits: Option<Waits>,
    /// How many of its first rows its state is kept behind, and where the page stands.
    keeps: Option<(usize, usize)>,
    /// Where its rows begin among those the convolution leaves, the waiting ones first.
    mixed: usize,
}

impl SeatRows<'_> {
    /// The matrix and the history of recurrent block `at`.
    const fn state(self, at: usize) -> [usize; 2] {
        [self.set + 2 * at, self.set + 2 * at + 1]
    }

    /// Its waiting rows, and the buffer that holds them.
    fn waiting(self) -> Option<(Waits, usize)> {
        self.waits
            .map(|waits| (waits, self.set + 2 * RECURRENT_BLOCKS))
    }

    /// Its rows up to where its state is kept, which is all of them where it is not.
    fn until_kept(self) -> Self {
        let Some((rows, _)) = self.keeps else {
            return self;
        };
        let waits = self.waits.map(|own| Waits {
            stored: own.waiting + rows,
            ..own
        });
        let span = PassSpan { rows, ..self.span };
        Self {
            span,
            waits,
            ..self
        }
    }

    /// Those behind that. The state holds the rows that waited.
    fn behind_kept(self) -> Option<Self> {
        let (rows, _) = self.keeps?;
        let own = self.span;
        let span = PassSpan {
            first: own.first + rows,
            base: own.base + rows,
            rows: own.rows - rows,
            ..own
        };
        (span.rows > 0).then_some(Self {
            span,
            waits: None,
            keeps: None,
            mixed: self.until_kept().walked().end,
            ..self
        })
    }

    /// Its rows among those the convolution leaves.
    fn walked(self) -> Range<usize> {
        let waiting = self.waits.map_or(0, |waits| waits.waiting);
        self.mixed..self.mixed + waiting + self.span.rows
    }

    const fn extent(self, at: usize) -> usize {
        self.extents[at]
    }

    /// The extents its rows attend over.
    fn places(self) -> Vec<usize> {
        self.extents[..extents(self.span.end())].to_vec()
    }

    /// Whether the index picks what its rows attend to.
    const fn listed(self) -> bool {
        self.span.base >= LIMIT
    }
}

/// Consecutive rows of a pass.
#[derive(Clone, Copy)]
struct Rows {
    first: usize,
    count: usize,
}

/// Consecutive rows whose readouts are kept, and where theirs begin among all of them, which is where their logits do.
#[derive(Clone, Copy)]
struct Heads {
    rows: Rows,
    at: usize,
}

/// The rows of every seat of `asked` that lie from `own.1` to `own.2` rows before its end, in order, kept from `at` on.
fn heads(at: usize, asked: impl Iterator<Item = (PassSpan, usize, usize)>) -> Vec<Heads> {
    let (mut all, mut at) = (Vec::<Heads>::new(), at);
    for (span, from, to) in asked.filter(|own| own.1 > own.2) {
        let (first, count) = (span.first + span.rows - from, from - to);
        match all.last_mut() {
            Some(last) if last.rows.first + last.rows.count == first => last.rows.count += count,
            _ => all.push(Heads {
                rows: Rows { first, count },
                at,
            }),
        }
        at += count;
    }
    all
}

/// An update of the streams, or two whose sum is one: their slots, and where their rows begin there.
#[derive(Clone)]
struct Wrote {
    residual: StreamsWrite,
    slots: Vec<usize>,
    first: usize,
    site: u32,
}

/// Steps in order. What a step holds may run beside one another.
type Lane<'s> = VecDeque<Vec<Build<'s>>>;

/// A step that makes something ready for the next one, where there is anything to make.
fn ready<'s>(lane: &mut Lane<'s>, step: Vec<Build<'s>>) {
    if !step.is_empty() {
        lane.push_back(step);
    }
}

/// Where the INT8 codes of a slot's rows lie, and their scales.
fn laid_bytes(slot: usize) -> Result<BytesAt, MetalError> {
    let own = bytes_at(slot).map(|own| own.0);
    own.ok_or_else(|| MetalError::InvalidShape {
        kernel: "nano_byte_codes",
        reason: format!("slot {slot} keeps no codes"),
    })
}

/// The most rows whose readouts a pass leaves, in the slot of its input's FP16 rows.
const KEPT_ROWS: usize = PROMPT_ROWS / 2;

/// The most rows of a pass, a divisor of [`PROMPT_ROWS`].
pub(super) const fn most_rows(kind: RowKind) -> usize {
    match kind {
        RowKind::Prompt => PROMPT_ROWS,
        RowKind::Decode => STEP_ROWS,
    }
}

/// **Where a decode pass keeps the codes of a slot's rows**: behind the `f32` ones of the most rows it has, `jobs` to a row,
/// for a slot holds a prompt's. A row's whole codes come first and then the bands of the listed tiles the units answer.
const fn codes_at(width: usize, jobs: usize) -> usize {
    STEP_ROWS * jobs * width * 4
}

/// The most listed tiles of [`SHARED_JOBS`]`[height]` jobs that `jobs` jobs make: each holds more than the height before does.
const fn most_tiles(jobs: usize, height: usize) -> usize {
    match height {
        0 => jobs,
        _ => jobs / (SHARED_JOBS[height - 1] + 1),
    }
}

/// The bytes behind [`codes_at`] where the bands of a height begin.
fn bands_at(part: NanoPlace, jobs: usize, height: usize) -> usize {
    let whole = codes_at(part.width, jobs)
        + CodedRows::whole(part.width, STEP_ROWS * jobs)
            .bytes()
            .next_multiple_of(16);
    let before =
        (0..height).filter(|&own| CodedForm::of_jobs(part, SHARED_JOBS[own]).reads_bands());
    let before = before.map(|own| {
        let tiles = most_tiles(STEP_ROWS * ROUTE_PICKS, own);
        CodedRows::halves(part, 8 * tiles).bytes()
    });
    whole + before.sum::<usize>()
}

/// The slot of a pass's streams.
const fn streams(kind: RowKind) -> usize {
    match kind {
        RowKind::Prompt => wide::STREAMS,
        RowKind::Decode => wide::STEP_STREAMS,
    }
}

struct Kernels {
    units: NanoUnits,
    turns: NanoTurns,
    /// The products of a decode pass's rows over 16-bit codes, where the plan asks them.
    coded: Option<NanoCoded>,
    /// The greedy picks of a few decode rows out of a copy of the output matrix, where its type has one.
    short: Option<NanoShort>,
    /// The gain, then the bias, of every sparse block's index query norm.
    norms: MetalBuffer,
}

/// **The picks of the rows a pass answers**, on the device by the shared rule ([`crate::engine::picks`]).
struct RowPicks {
    kernels: PickKernels,
    /// The list of a pass's picks and their records, which lie in the pass's set while it runs.
    held: Option<PickBuffers>,
    suppressed: Option<SuppressedList>,
    /// How the last pass's rows were picked, and the record of each: the greedy ones come first.
    rows: Vec<(Pick, usize)>,
}

impl RowPicks {
    fn compile(device: &MetalDevice) -> Result<Self, MetalError> {
        Ok(Self {
            kernels: PickKernels::compile(device)?,
            held: None,
            suppressed: None,
            rows: Vec::new(),
        })
    }

    /// Notes the `picks` of a pass's rows and lists them, where the device makes any.
    fn stage(&mut self, device: &MetalDevice, picks: &[Pick]) -> AppleResult<Option<StagedPicks>> {
        let staged = stage_picks(picks)?;
        let places = record_places(picks.iter().copied());
        let rows = picks.iter().zip(places);
        self.rows = rows
            .map(|(pick, at)| (*pick, at.unwrap_or(usize::MAX)))
            .collect();
        if staged.len() == 0 {
            return Ok(None);
        }
        self.held = Some(PickBuffers::staged(
            self.held.take(),
            device,
            STEP_ROWS,
            &staged,
        )?);
        Ok(Some(staged))
    }

    /// What the device picked of row `row`, or none for one whose logits the host reads.
    fn answer(&self, row: usize) -> Option<PassAnswers> {
        let &(pick, at) = self.rows.get(row)?;
        let records = self.held.as_ref()?.records().as_bytes();
        let record = records.as_chunks::<PICK_RECORD_BYTES>().0.get(at)?;
        let mut own = PassAnswers {
            picked: vec![pick],
            vocabulary: VOCABULARY,
            read_bytes: PICK_RECORD_BYTES,
            ..PassAnswers::default()
        };
        take_record(&mut own, pick, record);
        Some(own)
    }
}

/// **Whether the device picks every one of these rows, and in one way**: then a row's record lies in its own place, its token
/// first, whether it is the greedy pick or a draw.
pub(super) fn in_rows(picks: &[Pick]) -> bool {
    let drawn = |own: &Pick| matches!(own, Pick::Sampled(_));
    picks.iter().all(|own| own.is_greedy()) || picks.iter().all(drawn)
}

/// The picks of a pass, encoded behind its logits: what they are, the first of the two slots they lie in, and where the
/// list's parameters start.
struct Picking<'s> {
    own: &'s RowPicks,
    staged: StagedPicks,
    slots: [usize; 2],
    params: usize,
}

/// **What the device does behind the logits of a pass**: the pick of every row that has them, or of none, and what the model's
/// prediction head reads there.
pub(super) struct Behind<'a> {
    pub(super) picks: &'a [Pick],
    pub(super) head: HeadFollows<'a>,
    pub(super) taps: Option<&'a mut Vec<MetalBuffer>>,
}

/// **What the prediction head does behind a pass**: nothing, the draft that goes on from it, where it is the verify of a seat that
/// drafts alone, or the rows of the prompts it ran.
pub(super) enum HeadFollows<'a> {
    Rests,
    Drafts(AheadDraft<'a>),
    Stores(HeadStores<'a>),
}

/// The passes of one load, their kernels and their slots ([`wide`]).
pub(super) struct NanoOnDevice {
    kernels: Kernels,
    picks: RowPicks,
    room: Vec<MetalBuffer>,
    times: BlockTimes,
    /// The same of blocks walked side by side.
    joined: BlockTimes,
}

/// **The blocks of a pass that run in one call**: from `from` to the last one that ends by `until`, one at least, or to the
/// pass's end where no time is named.
#[derive(Clone, Copy, Default)]
pub(super) struct Stretch {
    pub(super) from: usize,
    pub(super) until: Option<Instant>,
}

/// **What a pass that ran answers.**
pub(super) struct StretchRan {
    /// The device's seconds.
    pub(super) seconds: f64,
    /// The block it goes on from, past the last one where it is through.
    pub(super) next: usize,
    /// For each seat whose rows left the finite numbers.
    pub(super) lost: Vec<Option<Lost>>,
    /// For each seat its rows of [`NanoOnDevice::readouts`]: those before the ones whose logits are asked for, and theirs.
    pub(super) readouts: Vec<[Range<usize>; 2]>,
    /// The draft made behind it, where one was asked for.
    pub(super) drafted: Option<DraftedBehind>,
}

/// **Where a seat's rows left the finite numbers**: the first of them that did, whose earlier ones have theirs, and the
/// first site any of them did at.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Lost {
    pub(super) row: usize,
    pub(super) site: u32,
}

impl Lost {
    /// Reads the words of a seat's rows.
    fn of(words: &[Option<u32>]) -> Option<Self> {
        Some(Self {
            row: words.iter().position(Option::is_some)?,
            site: words.iter().flatten().min().copied()?,
        })
    }
}

/// Where the device lays the words of a seat's rows, a slot and a byte of it, or none where the host states them.
type LaidAt = Option<(usize, usize)>;

/// The slot of such words, or `other`, which their dispatch reads in any case.
fn slot_of(laid: LaidAt, other: usize) -> usize {
    laid.map_or(other, |own| own.0)
}

fn stated(laid: LaidAt, words: &MetalBuffer) -> Stated<'_> {
    laid.map_or(Stated::Host, |own| Stated::Laid(words, own.1))
}

/// One pass as its dispatches see it.
#[derive(Clone, Copy)]
struct Pass<'s> {
    own: &'s Kernels,
    parts: &'s Parts,
    /// The products of the matrices in `arena`: exact ones, and those over 16-bit codes where the plan asks them.
    tiles: &'s NanoTiles,
    coded: Option<&'s NanoCoded>,
    arena: &'s MetalBuffer,
    seats: &'s [SeatRows<'s>],
    count: usize,
    /// The rows whose codes its first step leaves: more than its own where only some of them go on.
    laid: usize,
    kind: RowKind,
    heads: &'s [Heads],
    /// Whether the last block leaves the readouts of all its rows in [`drafts::READOUTS`], for the prediction head to store.
    stores: bool,
    mixer: Option<usize>,
}

/// Rows an operation reads from the streams, into `slot` from its row `at` on.
struct Asking {
    reading: StreamsRead,
    slot: usize,
    at: usize,
    site: u32,
    /// The codes the products of these rows read, where they read any.
    codes: Option<CodedRows>,
}

impl<'s> Pass<'s> {
    // Capture the normalized input from float residual streams. A prompt
    // may narrow its own input. Neither update the streams nor pack codes.
    fn mixer_read(self, plan: &NanoPlan, block: usize) -> Option<Build<'s>> {
        let slot = self.mixer?;
        let tap = [3, 12, 22, 32].iter().position(|&at| at == block)?;
        let read = Asking {
            reading: plan.blocks[block].read,
            slot,
            at: tap * self.count,
            site: site(block, ATTENTION_READ),
            codes: None,
        };
        Some(self.advance(self.rows(), None, vec![read], RowKind::Decode))
    }

    const fn rows(self) -> Rows {
        Rows {
            first: 0,
            count: self.count,
        }
    }

    /// The rows the last block answers for: from the first whose readout is kept to the last, or all of a prompt the head stores.
    fn deciding(self) -> Option<Rows> {
        if self.stores || self.mixer.is_some() {
            return Some(self.rows());
        }
        let rows = self.heads.iter().map(|own| own.rows);
        let first = rows.clone().map(|own| own.first).min()?;
        let end = rows.map(|own| own.first + own.count).max()?;
        Some(Rows {
            first,
            count: end - first,
        })
    }

    /// One dispatch a seat, beside one another.
    fn a_seat(self, dispatch: impl Fn(SeatRows<'s>) -> Build<'s>) -> Vec<Build<'s>> {
        self.seats.iter().copied().map(dispatch).collect()
    }

    /// A matrix as the units read it.
    fn matrix_in(self, part: NanoPlace) -> UnitMatrix<'s> {
        UnitMatrix {
            part,
            arena: self.arena,
            book: self.tiles.book(part.code),
        }
    }

    /// A block's matrix times every row of `x`.
    fn matrix(self, part: NanoPlace, slots: [usize; 2], answer: UnitAnswer) -> Vec<Build<'s>> {
        self.matrix_of(part, slots, answer, self.rows())
    }

    /// A block's matrix times some rows of `x`, answered where they lie: FP16 ones on the units, or a decode pass's `f32`
    /// ones, which it keeps in the slots of a prompt's.
    fn matrix_of(
        self,
        part: NanoPlace,
        [x, y]: [usize; 2],
        answer: UnitAnswer,
        rows: Rows,
    ) -> Vec<Build<'s>> {
        if self.kind == RowKind::Decode {
            return vec![self.product(part, [x, y], answer, rows)];
        }
        self.tiled(&self.own.units, part, [x, y], answer, rows)
    }

    /// The product of FP16 rows on the matrix units, whose kernels `units` compiled.
    fn tiled(
        self,
        units: &'s NanoUnits,
        part: NanoPlace,
        [x, y]: [usize; 2],
        answer: UnitAnswer,
        rows: Rows,
    ) -> Vec<Build<'s>> {
        tiles_of(rows.count)
            .map(|(first, count, wide)| {
                let run = (rows.first + first, count, wide);
                build(move |set| {
                    let ([x], [y]) = set.slots([x], [y])?;
                    let own = self.matrix_in(part);
                    let x = MetalView::new(x, 0, x.byte_len())?;
                    units.rows(own, (x, y), run, answer)
                })
            })
            .collect()
    }

    /// The products of a decode pass's rows over 16-bit codes, where it takes them.
    fn coded(self) -> Option<&'s NanoCoded> {
        self.coded.filter(|_| self.kind == RowKind::Decode)
    }

    /// The same for the product by `part`, whose type may be one that decode rows take exact.
    fn coded_by(self, part: NanoPlace) -> Option<&'s NanoCoded> {
        self.coded().filter(|_| coded_type(part.code, false))
    }

    /// The same for a pair of expert banks.
    fn coded_banks(self, banks: [NanoPlace; 2]) -> Option<&'s NanoCoded> {
        let own = self.coded();
        own.filter(|_| banks.iter().all(|bank| coded_type(bank.code, true)))
    }

    /// [`Self::matrix_of`] of a product that a decode row takes over its codes, where the pass has them: those the step that wrote
    /// the rows left ([`Self::left`]), or [`Self::codes`] laid for them.
    fn through(
        self,
        part: NanoPlace,
        slots: [usize; 2],
        answer: UnitAnswer,
        rows: Rows,
    ) -> Vec<Build<'s>> {
        self.among(part, slots, answer, (rows, rows.count))
    }

    /// The same of rows whose codes were laid among those of `laid`.
    fn among(
        self,
        part: NanoPlace,
        [x, y]: [usize; 2],
        answer: UnitAnswer,
        (rows, laid): (Rows, usize),
    ) -> Vec<Build<'s>> {
        if self.over_bytes(part) {
            return self.over(part, [x, y], answer, rows);
        }
        let Some(own) = self.coded_by(part) else {
            return self.matrix_of(part, [x, y], answer, rows);
        };
        let Rows { first, count } = rows;
        let form = CodedForm::behind(part, count, laid);
        vec![build(move |set| {
            let ([x], [y]) = set.slots([x], [y])?;
            let written = part.rows * 4;
            // the codes begin with those of the first row
            let at = if matches!(form, CodedForm::Few { .. }) {
                first * part.width * 4
            } else {
                codes_at(part.width, 1)
            };
            own.answer(
                form,
                self.matrix_in(part),
                MetalView::new(x, at, x.byte_len() - at)?,
                MetalViewMut::new(y, first * written, count * written)?,
                CodedInputs::Rows { count, laid },
                if answer == UnitAnswer::Sums {
                    CodedAnswer::Sums
                } else {
                    CodedAnswer::Activations
                },
            )
        })]
    }

    /// Whether the pass takes `part` over the INT8 codes of a prompt's rows: the matrices that a decode pass takes over codes of
    /// its own.
    fn over_bytes(self, part: NanoPlace) -> bool {
        self.kind == RowKind::Prompt && self.own.units.over_bytes(part)
    }

    /// The products of a prompt's rows over the codes that [`Self::codes`] laid behind them.
    fn over(
        self,
        part: NanoPlace,
        [x, y]: [usize; 2],
        answer: UnitAnswer,
        rows: Rows,
    ) -> Vec<Build<'s>> {
        tiles_of(rows.count)
            .map(|(first, count, wide)| {
                let run = (rows.first + first, count, wide);
                build(move |set| {
                    let ([room], [y]) = set.slots([x], [y])?;
                    let own = self.matrix_in(part);
                    let units = &self.own.units;
                    units.over(own, (room, y), laid_bytes(x)?, run, answer)
                })
            })
            .collect()
    }

    /// The INT8 codes of a prompt's rows for the first of `parts` that reads them, where one does. A decode pass's are left by the
    /// step that wrote its rows.
    fn bytes_for<const N: usize>(
        self,
        slot: usize,
        parts: [NanoPlace; N],
        rows: Rows,
    ) -> Vec<Build<'s>> {
        let mut own = parts.into_iter().filter(|&part| self.over_bytes(part));
        let own = own.next().map(|part| {
            build(move |set| {
                let ([], [room]) = set.slots([], [slot])?;
                let units = &self.own.units;
                units.codes(
                    room,
                    part.width,
                    (rows.first, rows.count),
                    laid_bytes(slot)?,
                )
            })
        });
        own.into_iter().collect()
    }

    /// The codes a step that writes `count` rows leaves beside them for the products by `parts`: none where they code the
    /// rows themselves.
    fn left<const N: usize>(self, parts: [NanoPlace; N], count: usize) -> Option<CodedRows> {
        let mut own = parts
            .into_iter()
            .filter(|&part| self.coded_by(part).is_some());
        own.find_map(|part| CodedForm::leaves(part, count))
    }

    /// The codes of some rows of a slot, for the product of [`Self::through`] by `part`, where the step that wrote the rows did
    /// not leave them ([`Self::left`]).
    fn codes(self, slot: usize, part: NanoPlace, rows: Rows) -> Vec<Build<'s>> {
        if self.kind == RowKind::Prompt {
            return self.bytes_for(slot, [part], rows);
        }
        let code = self.coded_by(part).zip(self.left([part], rows.count));
        let code = code.map(|(own, lay)| {
            build(move |set| {
                let ([], [room]) = set.slots([], [slot])?;
                let lie = (rows.first * part.width * 4, codes_at(part.width, 1));
                own.codes(room, lie, (rows.count, lay))
            })
        });
        code.into_iter().collect()
    }

    /// The exact product of some `f32` rows of `x`, answered in `f32` where they lie.
    fn product(
        self,
        part: NanoPlace,
        [x, y]: [usize; 2],
        answer: UnitAnswer,
        Rows { first, count }: Rows,
    ) -> Build<'s> {
        build(move |set| {
            let ([x], [y]) = set.slots([x], [y])?;
            let [read, written] = [part.width * 4, part.rows * 4];
            let walked = NanoTiles::walked(part, count);
            let sides = (
                MetalView::new(x, first * read, walked * read)?,
                MetalViewMut::new(y, first * written, count * written)?,
            );
            let square = answer != UnitAnswer::Sums;
            self.tiles
                .product(part, self.arena, sides, Inputs::Rows(count), square)
        })
    }

    /// Some rows of the streams advanced, where an update is given, and what is `asked` read from them.
    fn advance(
        self,
        rows: Rows,
        wrote: Option<Wrote>,
        asked: Vec<Asking>,
        kind: RowKind,
    ) -> Build<'s> {
        build(move |set| {
            let updates = wrote.iter().flat_map(|own| own.slots.iter().copied());
            let updates = updates.collect::<Vec<_>>();
            let written = [streams(self.kind), wide::STATUS].into_iter();
            let written = written.chain(asked.iter().map(|own| own.slot));
            let (updates, written) = set.slots_listed(&updates, &written.collect::<Vec<_>>())?;
            let mut written = written.into_iter();
            let (Some(streams), Some(status)) = (written.next(), written.next()) else {
                unreachable!("a slot a name");
            };
            let readings = asked.into_iter().zip(written).map(|(own, out)| {
                Ok::<_, MetalError>(ResidualReading {
                    mix: own.reading.mix,
                    gain: own.reading.gain.view(self.arena)?,
                    out,
                    at: own.at,
                    site: own.site,
                    codes: own.codes.map(|own| (own, codes_at(MODEL_WIDTH, 1))),
                })
            });
            let advanced = wrote.map(|own| Advanced {
                residual: own.residual,
                updates,
                first: own.first,
                site: own.site,
            });
            self.own.turns.advance(
                (rows.first, rows.count),
                streams,
                status,
                advanced,
                readings.collect::<Result<_, _>>()?,
                kind,
            )
        })
    }

    /// What a block reads before its two lanes, every row of the pass.
    fn asks(self, own: &PlannedBlock, block: usize) -> Vec<Asking> {
        let reads = |reading, slot, operation, codes| Asking {
            reading,
            slot,
            at: 0,
            site: site(block, operation),
            codes,
        };
        let codes = match &own.attention {
            NanoAttention::Recurrent(own) => {
                let [q, k, v, _, _, gate] = own.project;
                self.left([q, k, v, gate], self.count)
            }
            NanoAttention::Sparse(own) => {
                let [q, k, v, _] = own.project;
                self.left([q, k, v], self.count)
            }
        };
        let mut asked = vec![reads(own.read, wide::INPUT_HALF, ATTENTION_READ, codes)];
        if let Some(routed) = own.routed() {
            // the experts read the streams before the attention's update reaches them
            let codes = self.left([routed.reduce], self.count);
            asked.push(reads(routed.read, wide::SHORTCUT_HALF, EXPERT_READ, codes));
        }
        asked
    }

    /// The last write of `block`, of the rows `asked` for: it reads the next block's rows, or behind the last block those the
    /// head multiplies, as `f32`.
    fn leaves(self, plan: &NanoPlan, block: usize, asked: Rows, wrote: Wrote) -> Vec<Build<'s>> {
        if let Some(next) = plan.blocks.get(block + 1) {
            let behind = self.asks(next, block + 1);
            return vec![self.advance(asked, Some(wrote), behind, self.kind)];
        }
        if let Some(slot) = self.mixer {
            let own = self.readout(plan, slot, 4 * self.count);
            return vec![self.advance(asked, Some(wrote), vec![own], RowKind::Decode)];
        }
        if self.stores {
            let own = self.readout(plan, drafts::READOUTS, 0);
            return vec![self.advance(asked, Some(wrote), vec![own], self.kind)];
        }
        self.readouts(plan, |rows| {
            let mut wrote = wrote.clone();
            wrote.first += rows.first - asked.first;
            Some(wrote)
        })
    }

    /// What the output matrix multiplies, read from the streams into `slot` from its row `at` on.
    fn readout(self, plan: &NanoPlan, slot: usize, at: usize) -> Asking {
        Asking {
            reading: plan.head,
            slot,
            at,
            site: site(BLOCKS, 0),
            codes: None,
        }
    }

    /// The readouts the pass keeps, as `f32`, behind the update that `wrote` gives their rows.
    fn readouts(self, plan: &NanoPlan, wrote: impl Fn(Rows) -> Option<Wrote>) -> Vec<Build<'s>> {
        let own = |&Heads { rows, at }: &Heads| {
            let head = self.readout(plan, wide::INPUT_HALF, at);
            self.advance(rows, wrote(rows), vec![head], RowKind::Decode)
        };
        self.heads.iter().map(own).collect()
    }

    /// From INPUT_HALF to UPDATE through the recurrence, whose matrix and history are a seat's `at`th; `asked` are the
    /// rows anybody reads the update of.
    fn recurrent(
        self,
        lane: &mut Lane<'s>,
        own: &'s Recurrent,
        at: usize,
        asked: Option<Rows>,
        site: u32,
    ) {
        let rows = self.count;
        let [q, k, v, beta, alpha, gate] = own.project;
        ready(
            lane,
            self.bytes_for(wide::INPUT_HALF, [q, k, v, gate], self.rows()),
        );
        let mut project = Vec::new();
        // the few rows of the rates' matrices go first: behind the others the device would wait for them alone
        for (part, out) in [(beta, wide::BETA), (alpha, wide::ALPHA)] {
            project.extend(self.matrix(part, [wide::INPUT_HALF, out], UnitAnswer::Sums));
        }
        for (part, out) in [
            (k, wide::KEY),
            (v, wide::VALUE),
            (q, wide::QUERY_ROWS),
            (gate, wide::GATE),
        ] {
            let slots = [wide::INPUT_HALF, out];
            let laid = (self.rows(), self.laid);
            project.extend(self.among(part, slots, UnitAnswer::Sums, laid));
        }
        lane.push_back(project);
        let slots = [wide::ATTENDED_HALF, wide::UPDATE];
        // a decode round waits for each of its steps, so the few rows of its seats take theirs in one
        let few = |seat: &SeatRows| seat.walked().len() <= WALKED;
        if self.kind == RowKind::Decode && self.seats.iter().all(few) {
            // the codes of a slot's rows begin with the first one a product reads
            let asked_first = asked.is_some_and(|own| own.first == 0);
            let codes = asked.filter(|_| asked_first);
            let codes = codes.and_then(|asked| self.left([own.output], asked.count));
            lane.push_back(self.a_seat(|seat| self.recurrence(seat, own, at, codes)));
            let Some(asked) = asked else { return };
            if codes.is_none() {
                ready(lane, self.codes(slots[0], own.output, asked));
            }
            lane.push_back(self.through(own.output, slots, UnitAnswer::Sums, asked));
            return;
        }
        let mut mix = self.a_seat(|seat| self.convolution(seat.until_kept(), own, at));
        mix.push(build(move |set| {
            let (inputs, [rates]) = set.slots([wide::ALPHA, wide::BETA], [wide::RATES])?;
            let sides = [own.bias.view(self.arena)?, own.decay.view(self.arena)?];
            self.parts.rows.rates(rows, inputs, sides, rates)
        }));
        lane.push_back(mix);
        let mut told = self.a_seat(|seat| self.delta(seat.until_kept(), at));
        // the recurrence of a seat whose state is kept goes on behind the copies of what it has written
        let keeps = self.seats.iter().copied().filter(|own| own.keeps.is_some());
        let behind = keeps.clone().filter_map(SeatRows::behind_kept);
        told.extend(keeps.clone().map(|seat| self.keep(seat, at, true)));
        lane.push_back(told);
        let mut mix = keeps
            .map(|seat| self.keep(seat, at, false))
            .collect::<Vec<_>>();
        mix.extend(behind.clone().map(|seat| self.convolution(seat, own, at)));
        for step in [mix, behind.map(|seat| self.delta(seat, at)).collect()] {
            if !step.is_empty() {
                lane.push_back(step);
            }
        }
        let Some(asked) = asked else { return };
        lane.push_back(vec![build(move |set| {
            let (inputs, [out, status]) = set.slots(
                [wide::CORRECTED, wide::GATE],
                [wide::ATTENDED_HALF, wide::STATUS],
            )?;
            let norm = own.norm.view(self.arena)?;
            let watch = (self.kind == RowKind::Prompt).then_some((status, site));
            self.parts.rows.gate(rows, inputs, norm, out, watch)
        })]);
        ready(lane, self.codes(slots[0], own.output, asked));
        lane.push_back(self.through(own.output, slots, UnitAnswer::Sums, asked));
    }

    /// The history of a seat's `at`th recurrent block into the page its state is kept in, or the matrix.
    fn keep(self, seat: SeatRows<'s>, at: usize, history: bool) -> Build<'s> {
        let from = seat.state(at)[usize::from(history)];
        let (first, bytes) = if history {
            (MATRIX_BYTES, HISTORY_BYTES)
        } else {
            (0, MATRIX_BYTES)
        };
        let page = seat.keeps.map_or(from, |own| own.1);
        build(move |set| {
            let ([state], [page]) = set.slots([from], [page])?;
            let place = at * (MATRIX_BYTES + HISTORY_BYTES) + first;
            let page = MetalViewMut::new(page, place, bytes)?;
            self.parts.rows.keep(state, page)
        })
    }

    /// A seat's rows through the convolution of its `at`th recurrent block, behind those that wait.
    fn convolution(self, seat: SeatRows<'s>, own: &'s Recurrent, at: usize) -> Build<'s> {
        let [_, history] = seat.state(at);
        build(move |set| {
            const INPUTS: [usize; 3] = [wide::QUERY_ROWS, wide::KEY, wide::VALUE];
            let weights = own.convolution.view(self.arena)?;
            let (rows, placed) = (&self.parts.rows, seat.span.placed());
            let Some((waits, kept)) = seat.waiting() else {
                let (inputs, [history, mixed]) = set.slots(INPUTS, [history, wide::MIXED])?;
                return rows.convolution(
                    placed,
                    inputs,
                    weights,
                    history,
                    (mixed, seat.mixed),
                    None,
                );
            };
            let (inputs, [history, mixed, kept]) =
                set.slots(INPUTS, [history, wide::MIXED, kept])?;
            let waits = Some((waits, Waits::channels(kept, at)?));
            rows.convolution(placed, inputs, weights, history, (mixed, seat.mixed), waits)
        })
    }

    /// A seat's few rows through the whole recurrence of its `at`th recurrent block, from their projections to the gated row,
    /// which it leaves in `codes` too.
    fn recurrence(
        self,
        seat: SeatRows<'s>,
        own: &'s Recurrent,
        at: usize,
        codes: Option<CodedRows>,
    ) -> Build<'s> {
        let [matrix, history] = seat.state(at);
        let codes = codes.map(|own| (own, codes_at(RECURRENT_HEADS * 64, 1)));
        build(move |set| {
            const INPUTS: [usize; 6] = [
                wide::QUERY_ROWS,
                wide::KEY,
                wide::VALUE,
                wide::ALPHA,
                wide::BETA,
                wide::GATE,
            ];
            let reads = Recurring {
                convolution: own.convolution.view(self.arena)?,
                bias: own.bias.view(self.arena)?,
                decay: own.decay.view(self.arena)?,
                norm: own.norm.view(self.arena)?,
            };
            let (rows, placed) = (&self.parts.rows, seat.span.placed());
            let Some((waits, kept)) = seat.waiting() else {
                let (inputs, [matrix, history, out]) =
                    set.slots(INPUTS, [matrix, history, wide::ATTENDED_HALF])?;
                let state = [matrix, history];
                return rows.recurrence(placed, inputs, reads, state, (out, codes), None);
            };
            let (inputs, [matrix, history, out, kept]) =
                set.slots(INPUTS, [matrix, history, wide::ATTENDED_HALF, kept])?;
            let waits = Some((waits, Waits::block(kept, at)?));
            rows.recurrence(
                placed,
                inputs,
                reads,
                [matrix, history],
                (out, codes),
                waits,
            )
        })
    }

    /// The same rows through its delta rule: the state takes them, or those its waiting ones name.
    fn delta(self, seat: SeatRows<'s>, at: usize) -> Build<'s> {
        const HEADS: usize = RECURRENT_HEADS;
        let [matrix, _] = seat.state(at);
        build(move |set| {
            const INPUTS: [usize; 2] = [wide::MIXED, wide::RATES];
            let own = seat.span.placed();
            // a pass of no row of its own names one it does not touch
            let named = own.start..own.end.max(own.start + 1);
            let rows = |mixed, rates| {
                let mixed = rows_at(mixed, seat.walked(), CHANNELS * 4)?;
                Ok::<_, MetalError>((mixed, rows_at(rates, named.clone(), 4 * HEADS * 4)?))
            };
            let (delta, count) = (&self.parts.delta, own.len() as u32);
            let Some((waits, kept)) = seat.waiting() else {
                let ([mixed, rates], [matrix, out]) =
                    set.slots(INPUTS, [matrix, wide::CORRECTED])?;
                let (mixed, rates) = rows(mixed, rates)?;
                let out = rows_at_mut(out, named.clone(), HEADS * 64 * 4)?;
                return delta.nano_delta_f32(count, HEADS as u32, mixed, rates, matrix, out);
            };
            let ([mixed, rates], [matrix, out, kept]) =
                set.slots(INPUTS, [matrix, wide::CORRECTED, kept])?;
            let (mixed, rates) = rows(mixed, rates)?;
            let out = rows_at_mut(out, named.clone(), HEADS * 64 * 4)?;
            let waits = NanoDeltaWaits {
                waiting: waits.waiting as u32,
                stored: waits.stored as u32,
                side: waits.side as u32,
                kept: Waits::rates(kept, at)?,
            };
            delta.nano_delta_waiting((count, HEADS as u32), mixed, rates, matrix, out, waits)
        })
    }

    /// From INPUT_HALF to UPDATE through sparse block `at`: each seat's rows attend ([`Self::attention`]), and what one of
    /// them asks its index with is made for all of them.
    fn sparse(self, lane: &mut Lane<'s>, own: &'s Sparse, at: usize, site: u32) {
        let listed = self.seats.iter().any(|seat| seat.listed());
        let [q, k, v, index] = own.project;
        ready(
            lane,
            self.bytes_for(wide::INPUT_HALF, [q, k, v], self.rows()),
        );
        let mut project = Vec::new();
        // a prompt's queries go to the matrix units, of the attention and of the index
        let asks = match self.kind {
            RowKind::Prompt => UnitAnswer::Queries,
            RowKind::Decode => UnitAnswer::Sums,
        };
        let sides = [
            (q, wide::QUERY_ROWS, asks),
            (k, wide::KEY, UnitAnswer::Sums),
            (v, wide::VALUE, UnitAnswer::Sums),
        ];
        for (part, out, answer) in sides {
            let laid = (self.rows(), self.laid);
            project.extend(self.among(part, [wide::INPUT_HALF, out], answer, laid));
        }
        // the index keeps its exact products
        let asked = listed.then_some((own.gate, wide::INDEX_GATE));
        for (part, out) in [(index, wide::INDEX)].into_iter().chain(asked) {
            project.extend(self.matrix(part, [wide::INPUT_HALF, out], UnitAnswer::Sums));
        }
        if listed {
            project.push(build(move |set| {
                let ([input], [normed]) = set.slots([wide::INPUT_HALF], [wide::NORMED])?;
                let norms = (&self.own.norms, at);
                self.own
                    .turns
                    .norm(self.count, input, norms, normed, self.kind)
            }));
        }
        lane.push_back(project);
        let seats = self.seats.iter();
        let mut seats = seats
            .map(|&seat| self.attention(seat, own, at, site))
            .collect::<Vec<_>>();
        if let (true, Some(step)) = (listed, seats.first_mut().and_then(VecDeque::front_mut)) {
            let slots = [wide::NORMED, wide::INDEX_QUERY];
            step.extend(self.matrix(own.ask, slots, asks));
        }
        Self::beside_one_another(lane, seats);
        let slots = [wide::ATTENDED_HALF, wide::UPDATE];
        ready(lane, self.codes(slots[0], own.output, self.rows()));
        lane.push_back(self.through(own.output, slots, UnitAnswer::Sums, self.rows()));
    }

    /// The steps of one seat's attention: its rows' codes join its extents, and each row attends to the positions up to
    /// itself, past [`LIMIT`] to those its index picks.
    fn attention(self, seat: SeatRows<'s>, own: &'s Sparse, at: usize, site: u32) -> Lane<'s> {
        let mut lane = Lane::new();
        let (span, listed) = (seat.span, seat.listed());
        let extent = seat.extent(span.base / LIMIT);
        let norm = &own.key_norm;
        lane.push_back(vec![self.joins(span, (extent, at), norm, (None, site))]);
        if self.kind == RowKind::Decode {
            lane.extend(self.looks(span, seat.places(), at, (None, site)));
            return lane;
        }
        if listed {
            lane.extend(self.picked(span, &seat.places(), at, (None, site)));
        }
        lane.push_back(vec![build(move |set| {
            let (sides, out, stored) = set.slots_and_places(
                [wide::QUERY_ROWS, wide::PICKED],
                [wide::ATTENDED_HALF, wide::STATUS],
                &seat.places(),
            )?;
            let turns = &self.own.turns;
            turns.attend(span, sides, (stored, at), listed, out, site)
        })]);
        lane
    }

    /// The codes of the rows of `span` join the extent in a slot as block `at`'s.
    fn joins(
        self,
        span: PassSpan,
        (extent, at): (usize, usize),
        norm: &'s NormPair,
        (laid, site): (LaidAt, u32),
    ) -> Build<'s> {
        build(move |set| {
            let reads = [
                wide::KEY,
                wide::VALUE,
                wide::INDEX,
                slot_of(laid, wide::KEY),
            ];
            let ([keys, values, index, words], [extent, status]) =
                set.slots(reads, [extent, wide::STATUS])?;
            let (sides, words) = ([keys, values, index], (stated(laid, words), site));
            let turns = &self.own.turns;
            turns.cache(span, sides, (extent, at), norm, status, words)
        })
    }

    /// The steps by which decode rows of `span` attend over block `at` of the extents at `places`, past [`LIMIT`] to the positions
    /// their index picks. Where the device lays the words of the one row, those of its attention and of its picks.
    fn looks(
        self,
        span: PassSpan,
        places: Vec<usize>,
        at: usize,
        (laid, site): (Option<[LaidAt; 2]>, u32),
    ) -> Lane<'s> {
        let [own, picks] = laid.unwrap_or_default();
        let listed = span.base >= LIMIT;
        let mut lane = Lane::new();
        if listed {
            lane.extend(self.picked(span, &places, at, (picks, site)));
        }
        let steps = self.in_turns(span, places, (at, listed), (own, site));
        lane.extend(steps.map(|step| vec![step]));
        lane
    }

    /// The steps by which the index picks the positions that the rows of `span` attend to. Laid words are those of the last one,
    /// before which a row sees all that a step reads.
    fn picked(
        self,
        span: PassSpan,
        places: &[usize],
        at: usize,
        (laid, site): (LaidAt, u32),
    ) -> Lane<'s> {
        let mut lane = Lane::new();
        let steps = span.picking();
        let last = steps.len() - 1;
        for (step, (scored, picks)) in steps.into_iter().enumerate() {
            let scored = scored.into_iter().map(|(extent, column)| {
                let place = places[extent];
                build(move |set| {
                    let ([stored, query, gate], [scores]) =
                        set.slots([place, wide::INDEX_QUERY, wide::INDEX_GATE], [wide::SCORED])?;
                    let turns = &self.own.turns;
                    turns.score(span, (stored, at), [query, gate], scores, extent, column)
                })
            });
            ready(&mut lane, scored.collect());
            let laid = laid.filter(|_| step == last);
            lane.push_back(vec![build(move |set| {
                let out = [wide::SCORED, wide::PICKED, wide::STATUS];
                let ([words], out) = set.slots([slot_of(laid, wide::INDEX_QUERY)], out)?;
                let words = (stated(laid, words), site);
                self.own.turns.pick(span, &picks, out, words)
            })]);
        }
        lane
    }

    /// The steps of several seats beside one another: a seat's touch its own rows and records alone, so one need not wait for the
    /// step of another.
    fn beside_one_another(lane: &mut Lane<'s>, mut seats: Vec<Lane<'s>>) {
        while seats.iter().any(|steps| !steps.is_empty()) {
            let steps = seats.iter_mut().filter_map(VecDeque::pop_front);
            lane.push_back(steps.flatten().collect());
        }
    }

    /// The three steps by which decode rows of `span` attend over block `at` of the extents at `places`.
    fn in_turns(
        self,
        span: PassSpan,
        places: Vec<usize>,
        (at, listed): (usize, bool),
        (laid, site): (LaidAt, u32),
    ) -> [Build<'s>; 3] {
        let seen = places.clone();
        [
            build(move |set| {
                let reads = [
                    wide::QUERY_ROWS,
                    wide::PICKED,
                    slot_of(laid, wide::QUERY_ROWS),
                ];
                let ([query, picked, words], [scores], stored) =
                    set.slots_and_places(reads, [wide::WEIGHED], &seen)?;
                let (turns, words) = (&self.own.turns, stated(laid, words));
                turns.weigh(span, [query, picked], (stored, at), listed, scores, words)
            }),
            build(move |set| {
                let reads = [wide::WEIGHED, wide::PICKED, slot_of(laid, wide::WEIGHED)];
                let ([scores, picked, words], [sums], stored) =
                    set.slots_and_places(reads, [wide::GATHERED], &places)?;
                let (turns, words) = (&self.own.turns, stated(laid, words));
                turns.gather(span, [scores, picked], (stored, at), listed, sums, words)
            }),
            build(move |set| {
                let reads = [wide::GATHERED, slot_of(laid, wide::GATHERED)];
                let ([sums, words], out) = set.slots(reads, [wide::ATTENDED_HALF, wide::STATUS])?;
                let words = (stated(laid, words), site);
                self.own.turns.join(span, sums, out, words)
            }),
        ]
    }

    /// The heights of [`SHARED_JOBS`] that a decode pass's tiles have: a row names an expert once, so none has more jobs than the
    /// pass has rows.
    fn heights(self) -> std::ops::Range<usize> {
        let lower = SHARED_JOBS.iter().filter(|&&jobs| jobs < self.count);
        0..(lower.count() + 1).min(SHARED_JOBS.len())
    }

    /// The jobs of one expert bank, `down` the second: listed by the device in tiles of [`TILE_JOBS`], or a decode row's, a
    /// tile each, or [`super::turns::NanoTurns::share`]'s where several rows may name one expert.
    fn jobs(self, banks: [NanoPlace; 2], down: bool) -> Vec<Build<'s>> {
        let part = banks[usize::from(down)];
        let jobs = self.count * ROUTE_PICKS;
        if self.kind == RowKind::Decode {
            // a slot's input is its row's, then its own
            let ([x, y], picks) = if down {
                ([wide::EXPERT_UP_HALF, wide::EXPERT_DOWN], 1)
            } else {
                ([wide::LATENT, wide::EXPERT_UP_HALF], ROUTE_PICKS)
            };
            if let Some(own) = self.coded_banks(banks) {
                return self.coded_jobs(own, banks, down);
            }
            let answer = move |list: usize, run: Run, grid: Option<usize>| {
                build(move |set| {
                    let ([x, list, grids], [y]) = set.slots([x, list, wide::GRIDS], [y])?;
                    let bytes = y.byte_len();
                    let sides = (
                        MetalView::new(x, 0, x.byte_len())?,
                        MetalViewMut::new(y, 0, bytes)?,
                    );
                    let from = Inputs::Jobs {
                        list,
                        run,
                        picks,
                        slots: jobs,
                        grid: grid.map(|at| (grids, at)),
                    };
                    self.tiles.product(part, self.arena, sides, from, !down)
                })
            };
            if self.count == 1 {
                return vec![answer(wide::TILES, Run::single(jobs), None)];
            }
            return self
                .heights()
                .map(|height| {
                    let grid = shared_grid(down, height);
                    answer(wide::ORDER, Run::shared(jobs, height), Some(grid))
                })
                .collect();
        }
        let ([x, y], answer) = if down {
            ([wide::EXPERT_UP_HALF, wide::EXPERT_DOWN], UnitAnswer::Sums)
        } else {
            let answer = UnitAnswer::read_by(banks[1]);
            ([wide::JOBS_HALF, wide::EXPERT_UP_HALF], answer)
        };
        (tallest(banks)..TILE_JOBS.len())
            .map(|height| {
                build(move |set| {
                    let ([x, tiles, grids], [y]) = set.slots([x, wide::TILES, wide::GRIDS], [y])?;
                    let (first, grid) = listed(down, height);
                    let tiles = (tiles, first, height);
                    let own = self.matrix_in(part);
                    self.own
                        .units
                        .jobs(own, (x, y), tiles, (grids, grid), jobs, answer)
                })
            })
            .collect()
    }

    /// [`Self::jobs`] over the codes: a row's tiles of one job, or the tiles [`super::turns::NanoTurns::share`] lists. The up
    /// bank leaves the codes of its answers where the down bank reads them, and no `f32` ones.
    fn coded_jobs(self, own: &'s NanoCoded, banks: [NanoPlace; 2], down: bool) -> Vec<Build<'s>> {
        let slots = self.count * ROUTE_PICKS;
        let (list, heights) = if self.count == 1 {
            (wide::TILES, 1)
        } else {
            (wide::ORDER, self.heights().len())
        };
        let answer = move |(height, (skips, form)): (usize, (usize, CodedForm))| {
            build(move |set| {
                let tiles = if form.reads_bands() {
                    most_tiles(STEP_ROWS * ROUTE_PICKS, height)
                } else {
                    slots
                };
                // where a bank's inputs lie, and how
                let lie = |part: NanoPlace, inputs: usize| {
                    if form.reads_bands() {
                        bands_at(part, inputs, height)
                    } else {
                        codes_at(part.width, inputs)
                    }
                };
                let ([x, y], picks, answer, [from, to]) = if down {
                    let slots = [wide::EXPERT_UP_HALF, wide::EXPERT_DOWN];
                    let at = [lie(banks[1], ROUTE_PICKS), 0];
                    (slots, 1, CodedAnswer::Sums, at)
                } else {
                    let slots = [wide::LATENT, wide::EXPERT_UP_HALF];
                    let at = [lie(banks[0], 1), lie(banks[1], ROUTE_PICKS)];
                    let codes = CodedAnswer::Codes(form.read(banks[1], tiles));
                    (slots, ROUTE_PICKS, codes, at)
                };
                let ([x, list, grids], [y]) = set.slots([x, list, wide::GRIDS], [y])?;
                let bytes = y.byte_len();
                let jobs = CodedInputs::Jobs {
                    list,
                    first: height * slots,
                    tiles,
                    picks,
                    slots,
                    skips,
                    grid: (self.count > 1).then_some((grids, shared_grid(down, height))),
                };
                own.answer(
                    form,
                    self.matrix_in(banks[usize::from(down)]),
                    MetalView::new(x, from, x.byte_len() - from)?,
                    MetalViewMut::new(y, to, bytes - to)?,
                    jobs,
                    answer,
                )
            })
        };
        let launches = (0..heights).flat_map(|height| {
            let own = CodedForm::launches(banks[usize::from(down)], SHARED_JOBS[height]);
            own.map(move |own| (height, own))
        });
        launches.map(answer).collect()
    }

    /// The whole codes of the up bank's inputs, a row's of every pass.
    fn job_codes(self, banks: [NanoPlace; 2]) -> Vec<Build<'s>> {
        let up = banks[0];
        let code = self.coded_banks(banks).map(|own| {
            build(move |set| {
                let ([], [room]) = set.slots([], [wide::LATENT])?;
                let lay = CodedRows::whole(up.width, self.count);
                own.codes(room, (0, codes_at(up.width, 1)), (self.count, lay))
            })
        });
        code.into_iter().collect()
    }

    /// The same inputs' codes by the tiles of several jobs that the units answer.
    fn job_bands(self, banks: [NanoPlace; 2]) -> Vec<Build<'s>> {
        let up = banks[0];
        let Some(own) = self.coded_banks(banks).filter(|_| self.count > 1) else {
            return Vec::new();
        };
        let heights = self
            .heights()
            .filter(|&height| CodedForm::of_jobs(up, SHARED_JOBS[height]).reads_bands());
        let bands = heights.map(|height| {
            build(move |set| {
                let ([list, grids], [room]) =
                    set.slots([wide::ORDER, wide::GRIDS], [wide::LATENT])?;
                let tiles = most_tiles(STEP_ROWS * ROUTE_PICKS, height);
                let first = height * self.count * ROUTE_PICKS;
                own.banded(
                    up,
                    room,
                    (0, bands_at(up, 1, height)),
                    (list, first, tiles, ROUTE_PICKS),
                    (grids, coder_grid(height)),
                )
            })
        });
        bands.collect()
    }

    /// **The routed experts, from SHORTCUT_HALF to EXPANDED.**
    fn experts(self, lane: &mut Lane<'s>, own: &'s RoutedFeed, site: u32) {
        self.routes(lane, own, site);
        if self.kind == RowKind::Prompt {
            lane.push_back(vec![self.starts(own)]);
            lane.push_back(vec![self.lays(own, site)]);
        }
        ready(lane, self.job_bands(own.experts));
        lane.push_back(self.jobs(own.experts, false));
        lane.push_back(self.jobs(own.experts, true));
        self.merges(lane, own, site);
    }

    /// The experts of every row and their weights, and the codes of the rows they read.
    fn routes(self, lane: &mut Lane<'s>, own: &'s RoutedFeed, site: u32) {
        let rows = self.count;
        let slots = [wide::SHORTCUT_HALF, wide::LATENT];
        ready(lane, self.bytes_for(slots[0], [own.reduce], self.rows()));
        let laid = (self.rows(), self.laid);
        let mut asked = self.among(own.reduce, slots, UnitAnswer::Sums, laid);
        let slots = [wide::SHORTCUT_HALF, wide::ROUTER];
        asked.extend(self.matrix(own.router, slots, UnitAnswer::Sums));
        lane.push_back(asked);
        let shares = self.kind == RowKind::Decode && rows > 1;
        let mut route = vec![build(move |set| {
            let turns = &self.own.turns;
            let told = (own.bias.as_slice(), site);
            if shares {
                let out = [wide::ORDER, wide::WEIGHTS, wide::GRIDS, wide::STATUS];
                let ([scores], out) = set.slots([wide::ROUTER], out)?;
                let coded = self.coded_banks(own.experts).is_some();
                return turns.share(rows, scores, out, told, own.experts, coded);
            }
            let named = match self.kind {
                RowKind::Prompt => wide::ORDER,
                RowKind::Decode => wide::TILES,
            };
            let out = [named, wide::WEIGHTS, wide::COUNTS, wide::STATUS];
            let ([scores], out) = set.slots([wide::ROUTER], out)?;
            turns.route(rows, scores, out, told, self.kind)
        })];
        route.extend(self.job_codes(own.experts));
        lane.push_back(route);
    }

    /// Where the jobs of every expert begin, and the tiles they fill.
    fn starts(self, own: &'s RoutedFeed) -> Build<'s> {
        build(move |set| {
            let out = [wide::STARTS, wide::TILES, wide::GRIDS];
            let ([counts], out) = set.slots([wide::COUNTS], out)?;
            self.own.turns.start(counts, out, own.experts)
        })
    }

    /// The rows' jobs laid behind one another by expert.
    fn lays(self, own: &'s RoutedFeed, site: u32) -> Build<'s> {
        let rows = self.count;
        build(move |set| {
            let (from, out) = set.slots(
                [wide::ORDER, wide::STARTS, wide::LATENT],
                [wide::COUNTS, wide::JOBS_HALF, wide::PLACES, wide::STATUS],
            )?;
            self.own.turns.lay(rows, from, out, own.experts[0], site)
        })
    }

    /// Every row's ten answers summed, and taken back to the model's width.
    fn merges(self, lane: &mut Lane<'s>, own: &'s RoutedFeed, site: u32) {
        let rows = self.count;
        lane.push_back(vec![build(move |set| {
            let gain = own.gain.view(self.arena)?;
            let ([reduced, weights, places], out) = set.slots(
                [wide::EXPERT_DOWN, wide::WEIGHTS, wide::PLACES],
                [wide::MERGED_HALF, wide::STATUS],
            )?;
            let answers = [reduced, weights];
            self.own
                .turns
                .merge(rows, answers, places, gain, out, site, self.kind)
        })]);
        let slots = [wide::MERGED_HALF, wide::EXPANDED];
        ready(lane, self.codes(slots[0], own.expand, self.rows()));
        lane.push_back(self.through(own.expand, slots, UnitAnswer::Sums, self.rows()));
    }

    /// The two lanes of a block, and the write behind both, which reads the next block's rows.
    fn block(
        self,
        plan: &'s NanoPlan,
        block: usize,
        attention: (usize, usize),
    ) -> ([Lane<'s>; 2], Vec<Build<'s>>) {
        let mut beside = Lane::new();
        if let Some(routed) = plan.blocks[block].routed() {
            self.experts(&mut beside, routed, site(block, EXPERT_READ));
        }
        let (lane, last) = self.trunk(plan, block, attention);
        ([lane, beside], last)
    }

    /// The lane of a block that is not its experts', and the write behind both.
    fn trunk(
        self,
        plan: &'s NanoPlan,
        block: usize,
        (recurrent, sparse): (usize, usize),
    ) -> (Lane<'s>, Vec<Build<'s>>) {
        let own = &plan.blocks[block];
        let mut lane = Lane::new();
        let asked = if block + 1 == BLOCKS {
            self.deciding()
        } else {
            Some(self.rows())
        };
        let reading = site(block, ATTENTION_READ);
        match &own.attention {
            NanoAttention::Recurrent(own) => {
                self.recurrent(&mut lane, own, recurrent, asked, reading);
            }
            NanoAttention::Sparse(own) => self.sparse(&mut lane, own, sparse, reading),
        }
        let Some(asked) = asked else {
            return (lane, Vec::new());
        };
        let wrote = Wrote {
            residual: own.write,
            slots: vec![wide::UPDATE],
            first: asked.first,
            site: site(block, ATTENTION_WRITE),
        };
        let Some(feed) = &own.feed else {
            lane.push_back(self.leaves(plan, block, asked, wrote));
            return (lane, Vec::new());
        };
        let reading = Asking {
            reading: feed.read,
            slot: wide::FEED_HALF,
            at: 0,
            site: site(block, FEED_READ),
            codes: self.left([feed.up()], asked.count),
        };
        lane.push_back(vec![self.advance(
            asked,
            Some(wrote),
            vec![reading],
            self.kind,
        )]);
        let slots = self.feed(&mut lane, feed, asked.count);
        let wrote = Wrote {
            residual: feed.write,
            slots,
            first: 0,
            site: site(block, FEED_WRITE),
        };
        (lane, self.leaves(plan, block, asked, wrote))
    }

    /// The first `count` rows of FEED_HALF through a block's branch, and the slots whose sum is its update.
    fn feed(self, lane: &mut Lane<'s>, feed: &'s NanoFeed, count: usize) -> Vec<usize> {
        // a dense branch has no experts, and borrows their slot
        let ([up, down], between, slots) = match &feed.branch {
            NanoBranch::Dense(own) => (*own, wide::EXPERT_UP_HALF, vec![wide::SHARED]),
            NanoBranch::Routed(own) => (
                own.shared,
                wide::SHARED_UP_HALF,
                vec![wide::SHARED, wide::EXPANDED],
            ),
        };
        let rows = Rows { first: 0, count };
        let sides = [wide::FEED_HALF, between];
        ready(lane, self.bytes_for(sides[0], [up], rows));
        lane.push_back(self.through(up, sides, UnitAnswer::Activations, rows));
        let sides = [between, wide::SHARED];
        ready(lane, self.codes(sides[0], down, rows));
        lane.push_back(self.through(down, sides, UnitAnswer::Sums, rows));
        slots
    }

    /// The logits of `count` rows, which INPUT_HALF begins with, in steps.
    fn logits(self, plan: &'s NanoPlan, count: usize) -> [Vec<Build<'s>>; 2] {
        let slots = [wide::INPUT_HALF, wide::LOGITS];
        let rows = Rows { first: 0, count };
        if self.coded_by(plan.output).is_none() {
            // the head's product is the exact one for a prompt's rows too
            let head = self.product(plan.output, slots, UnitAnswer::Sums, rows);
            return [Vec::new(), vec![head]];
        }
        [
            self.codes(slots[0], plan.output, rows),
            self.through(plan.output, slots, UnitAnswer::Sums, rows),
        ]
    }
}

impl NanoOnDevice {
    /// **Compiles the passes and holds the units to their definition**, with the slots of [`PROMPT_ROWS`] rows.
    ///
    /// # Errors
    ///
    /// A device without the matrix units, or one that adds in another order.
    pub(super) fn compile(
        device: &MetalDevice,
        plan: &NanoPlan,
        tiles: &NanoTiles,
    ) -> Result<Self, MetalError> {
        // the head's product is the exact one
        let parts = plan.matrices().into_iter();
        let parts = parts.filter(|(part, _)| *part != plan.output);
        let parts = parts.collect::<Vec<_>>();
        let dense = parts.iter().filter(|own| !own.1).map(|own| own.0);
        let dense = dense.collect::<Vec<_>>();
        let units = NanoUnits::compile(device, parts, &UnitAnswer::TEXT, tiles, &dense)?;
        let mut norms = device.allocate(NORM_BYTES)?;
        let sparse = plan
            .blocks
            .iter()
            .filter_map(|block| match &block.attention {
                NanoAttention::Sparse(own) => Some(&own.query_norm),
                NanoAttention::Recurrent(_) => None,
            });
        let values = sparse
            .flatten()
            .flatten()
            .map(|&value| (value as f32).to_bits());
        norms.write(&super::words(values))?;
        Ok(Self {
            kernels: Kernels {
                units,
                turns: NanoTurns::compile(device)?,
                coded: None,
                short: None,
                norms,
            },
            picks: RowPicks::compile(device)?,
            room: (0..wide::COUNT)
                .map(|slot| device.allocate(wide_bytes(slot)))
                .collect::<Result<_, _>>()?,
            times: BlockTimes::over(0),
            joined: BlockTimes::over(0),
        })
    }

    /// **Takes a decode pass's products over 16-bit codes** (`tenta_quant::block_int16`).
    ///
    /// # Errors
    ///
    /// A matrix no form reads, or a device whose units answer in another order.
    pub(super) fn take_codes(
        &mut self,
        device: &MetalDevice,
        own: &Parts,
    ) -> Result<(), MetalError> {
        let (parts, banks) = own.plan.coded();
        self.kernels.coded = Some(NanoCoded::compile(device, parts, banks, &own.tiles)?);
        Ok(())
    }

    /// **Takes the greedy picks of a few decode rows out of a copy of the output matrix**, where those rows are multiplied over 16-bit
    /// codes and the matrix is of the type the copy is made of.
    ///
    /// # Errors
    ///
    /// A device without the room for it.
    pub(super) fn take_short(
        &mut self,
        device: &MetalDevice,
        own: &Parts,
        arena: &MetalBuffer,
    ) -> Result<(), MetalError> {
        let output = own.plan.output;
        if self.reads_codes() && output.code == SHORT_CODE {
            self.kernels.short = Some(NanoShort::compile(device, output, arena)?);
        }
        Ok(())
    }

    pub(super) const fn reads_codes(&self) -> bool {
        self.kernels.coded.is_some()
    }

    /// Where the rows of a pass of `kind` begin: their three streams.
    pub(super) fn streams(&mut self, kind: RowKind) -> &mut [u8] {
        self.room[streams(kind)].as_bytes_mut()
    }

    /// The logits the last pass left, a row of them for each it was asked for.
    pub(super) fn logits(&self) -> &[u8] {
        self.room[wide::LOGITS].as_bytes()
    }

    /// The tokens no pick of its rows answers.
    pub(super) fn suppress(&mut self, tokens: &[u32], list: Option<SuppressedList>) {
        if let Some(short) = &mut self.kernels.short {
            short.hush(tokens);
        }
        self.picks.suppressed = list;
    }

    /// What the last pass picked of row `row` of [`Self::logits`], or none where the host reads that row.
    pub(super) fn picked(&self, row: usize) -> Option<PassAnswers> {
        self.picks.answer(row)
    }

    /// The readouts the last pass left, in `f32`: first those of the rows with logits, in their order.
    pub(super) fn readouts(&self) -> &[u8] {
        self.room[wide::INPUT_HALF].as_bytes()
    }

    /// **Runs a `stretch` of one pass** whose rows' streams lie in [`Self::streams`] as the block before left them, or as the
    /// rows began. The records of `held` advance by their rows. Behind the last block the logits lie in [`Self::logits`],
    /// those of every seat that asks for its last rows', in order, and what is asked of each in [`Self::picked`]; a pass whose
    /// rows are picked by nobody answers logits alone.
    ///
    /// # Errors
    ///
    /// Rows a pass does not hold, with nothing run; or a refusal of the device, which leaves every seat's records holding
    /// part of its rows. No command buffer is running when this returns.
    pub(super) fn run(
        &mut self,
        device: &MetalDevice,
        (parts, arena): (&Parts, &MetalBuffer),
        (held, extents_of): (&mut [SeatPass<'_>], &mut Vec<MetalBuffer>),
        Behind {
            picks,
            head,
            mut taps,
        }: Behind<'_>,
        kind: RowKind,
        stretch: Stretch,
    ) -> Result<StretchRan, AppleRefusal> {
        let (mut ahead, mut stored) = match head {
            HeadFollows::Rests => (None, None),
            HeadFollows::Drafts(own) => (Some(own), None),
            HeadFollows::Stores(own) => (None, Some(own)),
        };
        let (mut count, mut walked) = (0, 0);
        for own in held.iter() {
            let span = own.span;
            // a seat's rows lie in one window of a prompt pass, so in one extent, on one side of the index's limit
            if span.rows == 0
                || (span.kind, span.first) != (kind, count)
                || span.base / PROMPT_ROWS != (span.end() - 1) / PROMPT_ROWS
                || own.state.len() != RECURRENT_BLOCKS
                || own.extents.len() < extents(span.end())
                || own.heads > own.readouts
                || own.readouts > span.rows
                || own.waits.as_ref().is_some_and(|own| own.1.len() != 1)
                || { own.keeps.as_ref() }
                    .is_some_and(|own| own.1.len() != 1 || !(1..=span.rows).contains(&own.0))
            {
                return Err(AppleRefusal::OutOfRange);
            }
            count += span.rows;
            walked += span.rows + own.waits.as_ref().map_or(0, |own| own.0.waiting);
        }
        let asked = held.iter().map(|own| own.heads).sum::<usize>();
        let kept = held.iter().map(|own| own.readouts).sum::<usize>();
        let rows = held.iter().map(|own| (own.span, own.heads, 0));
        let mut heads_of = heads(0, rows);
        let before = held.iter().map(|own| (own.span, own.readouts, own.heads));
        heads_of.extend(heads(asked, before));
        let is_its_verify = |own: &AheadDraft<'_>| {
            let picked = picks.len() == asked && in_rows(picks);
            let whole = stretch.from == 0 && stretch.until.is_none();
            picked
                && whole
                && held.len() == 1
                && kind == RowKind::Decode
                && own.stands_behind(count, asked)
        };
        if count == 0
            || count > most_rows(kind)
            || walked > PROMPT_ROWS
            || asked > STEP_ROWS
            || kept > KEPT_ROWS
            || !(picks.is_empty() || picks.len() == asked)
            || held.len() > STEP_ROWS
            || stretch.from >= BLOCKS
            || taps
                .as_ref()
                .is_some_and(|own| own.len() != 1 || ahead.is_some() || stored.is_some())
            || !ahead.as_ref().is_none_or(is_its_verify)
            || { stored.as_ref() }.is_some_and(|own| kind != RowKind::Prompt || !own.fit(held))
        {
            return Err(AppleRefusal::OutOfRange);
        }
        let Self {
            kernels,
            picks: row_picks,
            room,
            times,
            ..
        } = self;
        let staged = row_picks.stage(device, picks)?;
        let rows = WalkRows::of(held.iter().map(|own| (own.span.base, own.span.rows)));
        let clock = stretch
            .until
            .map(|until| Clock::begins(Some(until), rows, times, Instant::now()));
        // the seats' buffers stand in the pass's set while it runs, the extents of all of them first
        let mixer = taps.as_mut().map(|buffers| {
            let at = room.len();
            room.append(buffers);
            at
        });
        let shared = room.len();
        room.append(extents_of);
        let places = held.iter().map(|own| {
            let places = own.extents.iter();
            places.map(|at| shared + at).collect::<Vec<_>>()
        });
        let places = places.collect::<Vec<_>>();
        let mut seats = Vec::<SeatRows>::with_capacity(held.len());
        for (own, extents) in held.iter_mut().zip(&places) {
            seats.push(SeatRows {
                span: own.span,
                set: room.len(),
                extents,
                waits: own.waits.as_ref().map(|own| own.0),
                keeps: None,
                mixed: seats.last().map_or(0, |own| own.walked().end),
            });
            room.extend(own.state.drain(..).flatten());
            if let Some((_, kept)) = &mut own.waits {
                room.append(kept);
            }
            if let (Some((rows, page)), Some(seat)) = (&mut own.keeps, seats.last_mut()) {
                seat.keeps = Some((*rows, room.len()));
                room.append(page);
            }
        }
        let behind = room.len();
        let staged = staged.zip(row_picks.held.take());
        let picking = staged.map(|(staged, lists)| {
            let params = lists.params_offset();
            let capacity = lists.lend(room);
            let picking = Picking {
                own: row_picks,
                staged,
                slots: [behind, behind + 1],
                params,
            };
            (picking, capacity)
        });
        let (picking, capacity) = picking.unzip();
        // the picks a draft goes on from are the last buffer of theirs
        let riding = ahead
            .as_mut()
            .map(|own| own.lend(room, behind + 1, &places[0]));
        let head = ahead.as_ref().map(|own| &*own.head);
        let riding_with = riding.as_ref().zip(head);
        let spans = seats.iter().map(|own| own.span).collect::<Vec<_>>();
        let told = stored.as_mut().map(|own| own.lend(room, &spans));
        let stores = stored.as_ref().zip(told);
        // the greedy picks of a few decode rows need no score of the other tokens
        let greedy = picks.len() == asked && picks.iter().all(|own| own.is_greedy());
        let short = kernels.short.as_mut();
        let short = short.filter(|own| greedy && kind == RowKind::Decode && own.answers(asked));
        let short = short.map(|own| own.lend(room));
        let kernels = &*kernels;
        let (ended, mut sites) = watched(room, wide::STATUS, |room| {
            room[wide::COUNTS].as_bytes_mut().fill(0);
            let pass = Pass {
                own: kernels,
                parts,
                tiles: &parts.tiles,
                coded: kernels.coded.as_ref(),
                arena,
                seats: &seats,
                count,
                laid: count,
                kind,
                heads: &heads_of,
                stores: stores.is_some(),
                mixer,
            };
            let picks = picking.as_ref().zip(Some(short));
            let behind = (picks, riding_with, stores);
            walk(device, pass, (room, asked), behind, stretch.from, clock)
        });
        if kind == RowKind::Prompt {
            crate::device::profile_report(&format!("NemoChonk Nano's prompt pass of {count} rows"));
        }
        if let Some((own, at)) = self.kernels.short.as_mut().zip(short) {
            own.take_back(room, at);
        }
        if let Some(own) = &mut stored {
            own.take_back(room, &mut sites);
        }
        let drafted = ahead
            .zip(riding)
            .map(|(own, riding)| own.take_back(room, &riding, ended.is_ok(), &mut sites));
        if let Some(capacity) = capacity {
            row_picks.held = PickBuffers::take_back(room, capacity);
        }
        for (own, seat) in held.iter_mut().zip(&seats).rev() {
            if let Some((_, page)) = &mut own.keeps {
                page.extend(room.pop());
            }
            if let Some((_, kept)) = &mut own.waits {
                kept.extend(room.pop());
            }
            let mut state = room.drain(seat.set..);
            while let (Some(matrix), Some(history)) = (state.next(), state.next()) {
                own.state.push([matrix, history]);
            }
        }
        extents_of.extend(room.drain(shared..));
        if let Some((buffers, at)) = taps.zip(mixer) {
            buffers.extend(room.drain(at..));
        }
        let sites = held
            .iter()
            .map(|own| Lost::of(sites.get(own.span.placed())?));
        let (seconds, next) = ended?;
        let (mut before, mut own) = (asked, 0);
        let readouts = held.iter().map(|seat| {
            let begins = [before, own];
            before += seat.readouts - seat.heads;
            own += seat.heads;
            [begins[0]..before, begins[1]..own]
        });
        Ok(StretchRan {
            seconds,
            next,
            readouts: readouts.collect(),
            lost: sites.collect(),
            drafted: drafted.transpose()?.flatten(),
        })
    }
}

/// Encodes one step: a barrier, then what it holds. Under `apple-profile` nothing runs beside another dispatch, for a
/// kernel's time is its own there.
fn encode<'s>(
    batch: &mut MetalBatch<'s>,
    step: impl IntoIterator<Item = Build<'s>>,
) -> Result<(), MetalError> {
    let apart = crate::device::profiling();
    step.into_iter()
        .enumerate()
        .try_for_each(|(at, dispatch)| batch.encode_beside(at > 0 && !apart, dispatch))
}

/// The greedy picks of a pass, and where its short codes keep what they left open: none for a pass that reads the whole matrix.
type Greedy<'s> = (&'s Picking<'s>, Option<ShortSlots>);

/// What a pass does behind its logits: its picks, the draft that goes on from it, and the prompts' rows the head stores, with the slot
/// of what the host tells of them.
type BehindPass<'a, 's> = (
    Option<Greedy<'s>>,
    Option<(&'a Riding, &'s NanoHead)>,
    Option<(&'s HeadStores<'s>, usize)>,
);

/// The blocks of a pass from `from` on, and its logits behind the last one. Answers the device's seconds and the block the
/// pass goes on from. An early return drops the batch, which commits and waits.
fn walk<'s>(
    device: &'s MetalDevice,
    pass: Pass<'s>,
    (room, asked): (&'s mut [MetalBuffer], usize),
    (picking, riding, stores): BehindPass<'_, 's>,
    from: usize,
    mut clock: Option<Clock<'_>>,
) -> AppleResult<(f64, usize)> {
    let plan = &pass.parts.plan;
    let mut batch = device.batch_with(room, true)?;
    let reads = pass.asks(&plan.blocks[from], from).into_iter();
    encode(
        &mut batch,
        reads.map(|own| pass.advance(pass.rows(), None, vec![own], pass.kind)),
    )?;
    let is_recurrent = |own: &PlannedBlock| matches!(own.attention, NanoAttention::Recurrent(_));
    let before = &plan.blocks[..from];
    let mut recurrent = before.iter().filter(|own| is_recurrent(own)).count();
    let mut sparse = from - recurrent;
    let mut next = BLOCKS;
    for block in from..BLOCKS {
        if let Some(clock) = &mut clock {
            while let Some(buffer) = clock.awaited(block) {
                batch.wait_committed(buffer)?;
                clock.ends(Instant::now(), None);
            }
            if !clock.holds(block, block == from) {
                next = block;
                break;
            }
        }
        if let Some(read) = pass.mixer_read(plan, block) {
            encode(&mut batch, [read])?;
        }
        let ([mut lane, mut beside], last) = pass.block(plan, block, (recurrent, sparse));
        if is_recurrent(&plan.blocks[block]) {
            recurrent += 1;
        } else {
            sparse += 1;
        }
        while !lane.is_empty() || !beside.is_empty() {
            let mut step = lane.pop_front().unwrap_or_default();
            step.extend(beside.pop_front().unwrap_or_default());
            encode(&mut batch, step)?;
        }
        encode(&mut batch, last)?;
        if let Some(clock) = &mut clock {
            clock.runs(block, batch.committed());
        }
        if clock.is_some() || (block - from).is_multiple_of(COMMITTED) {
            batch.flush()?;
        }
    }
    if let Some(clock) = &mut clock {
        while let Some(buffer) = clock.oldest() {
            batch.wait_committed(buffer)?;
            clock.ends(Instant::now(), None);
        }
    }
    if next == BLOCKS && (pass.stores || pass.mixer.is_some()) {
        encode(&mut batch, pass.readouts(plan, |_| None))?;
    }
    if next == BLOCKS && asked > 0 {
        let logits = pass.logits(plan, asked).into_iter();
        let slots = |own: &Picking<'_>| (wide::LOGITS, own.slots[0], own.slots[1]);
        let short = picking.and_then(|(own, at)| Some((own, at?, pass.own.short.as_ref()?)));
        if let Some((own, at, short)) = short {
            let lies = (wide::INPUT_HALF, own.slots[1]);
            let mut steps = short.steps(pass.arena, at, lies, asked).into_iter();
            steps.try_for_each(|step| encode(&mut batch, step))?;
            // the road over the whole matrix, which the steps above take back where they answered
            let rows = (asked, own.own.suppressed.as_ref());
            let picks = greedy_steps(&own.own.kernels, asked, VOCABULARY, slots(own), rows)?;
            let whole = logits.chain(picks.into_iter().map(|own| vec![own]));
            for (launch, dispatch) in whole.flatten().enumerate() {
                batch.encode_gated(false, at.gate(launch)?, dispatch)?;
            }
        } else {
            let mut logits = logits;
            logits.try_for_each(|step| encode(&mut batch, step))?;
            if let Some((own, _)) = picking {
                encode_picks(
                    &mut batch,
                    &own.own.kernels,
                    &own.staged,
                    VOCABULARY,
                    own.params,
                    slots(own),
                    (asked, own.own.suppressed.as_ref()),
                )?;
            }
        }
        if let Some((own, head)) = riding {
            batch.flush()?;
            own.encode(&mut batch, (pass.own, pass.parts, pass.arena), head)?;
        }
    }
    if let Some((own, told)) = stores.filter(|_| next == BLOCKS) {
        let mut steps = pass.stored(own.head, own, told).into_iter();
        steps.try_for_each(|step| encode(&mut batch, step))?;
    }
    let (_, spans) = batch.finish_spans()?;
    Ok((spans.iter().sum(), next))
}

const _: () =
    assert!(LIMIT.is_multiple_of(PROMPT_ROWS) && SPARSE_BLOCKS + RECURRENT_BLOCKS == BLOCKS);
