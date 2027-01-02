// =============================================================================
// File: nano_span.rs
// Description: The Nano seats over the stages of a span by layers, a card each. A decode round runs as groups on different
//              stages, the next round queued behind it, and a prompt's passes overlap across the stages between them.
// Example: span.submit(&rows, &[], 0)?; span.submit(&behind, &draws, 1)?; let records = span.collect(0)?;
// =============================================================================

//! **One queue a stage** ([`crate::span_queue`]). The driver's thread cuts a decode round into groups and gives each to
//! every stage. A stage's thread queues them on its card in that order and hands the rows on. A target on one card is a
//! lone stage and has no such thread: the driver's own queues the rows, so the card does not wait for another to wake.
//! The passes of a prompt stand in a list of their own on every stage. Without a budget the stages walk it to its end,
//! overlapped. Under one, each stage walks it for that long between two rounds and may stop between two operators of a
//! pass.
//!
//! **The gaps of a round.** The driver gives a prompt its walk once it has read the round before, so the round crosses the
//! stages alone and each of them stands still while the others run. A stage uses that time for the walk that it is owed,
//! layer by layer, and only the rest of the walk keeps the next round waiting.
//!
//! **Bits.** Every seat meets its own passes in their order on every stage, and no sum crosses the rows of two seats. So
//! neither the groups nor the walks change a row.

use super::super::STREAMS;
use super::super::products::{PromptShape, handoff_bytes};
use super::passes::{Piece, packed};
use super::session::{Leaves, PassEnd, PromptRead, REGION, StateKept, slices};
use super::{Answers, MODEL, NanoSession, NanoTurn, RowToken, SeatRows, UNSURE_ROWS};
use crate::driver::{Card, DeviceBuffer, Event, HOST_PAGE, PinnedBuffer, Stream, StreamKind};
use crate::emitter::kernels::nemochonk::int8::INT8_RING_FAULT;
use crate::emitter::kernels::sampled_pick::{PARAMS_BYTES, SAMPLED_RECORD_BYTES};
use crate::engine::pages::PageTake;
use crate::engine::{EngineError, target_of};
use crate::nano_attention::{AnswerRoom, POSITIONS};
use crate::nano_seats::{HELD_COPIES, SeatMemory, record_bytes};
#[cfg(test)]
use crate::nano_seats::{NanoSeatPlaces, SeatMaps};
use crate::sampled_picker::SampledPicker;
use crate::span_queue::{Idle, PassRoad, PassTimes, Passes, Queued, RoundTimes, StageQueues, deal};
use crate::span_wave::{SPAN_HANDOFF_SLOTS, SpanLane};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::ops::Range;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};
use tenta_device::plugin::repr::{GreedyPickRepr, SampledPickRepr, SamplingParamsRepr};

#[path = "nano_drafts.rs"]
mod drafts;
pub(crate) use drafts::{Drafts, READOUT};
pub use drafts::{HeadInput, Readout};
#[path = "nano_pages.rs"]
mod pages;
#[path = "nano_parked.rs"]
mod parked;
pub(crate) use pages::PageCopy;
#[path = "nano_verify.rs"]
mod verify;
pub use verify::SpanRun;

/// What a stage's pass costs beside its rows, in rows that take as long: on three 3090s a stage of thirteen layers takes
/// 134 ms for 1,024 rows of an 8K prompt and 240 ms for 2,048 (`evidence/TF-P02-142/nvidia-span-20261223.md`).
const PASS_ROWS: usize = 256;
/// The rows of a pass over several stages are a multiple of this.
const WIDTH_STEP: usize = 64;
/// The most rows of a decode round, a row a seat: as many seats as the host lets step together.
pub const ROUND_ROWS: usize = 128;
/// The most rows of a round that cross the stages together: a decode pass, and a pass of a verify.
pub const GROUP_ROWS: usize = PromptShape::ROWS.rows;
/// The most chunks of a prompt call whose scores are kept.
const PROMPT_ROWS: usize = 32;
/// The rounds that may be behind the stages at once: the one whose picks the driver reads and the one that reads them.
const ROUNDS: usize = 2;
/// The slot of the records behind a call's prompts, beside those of the rounds.
const PROMPTS: usize = ROUNDS;
/// The hand-off slots of the decode groups between two stages. A stage may stand in a prompt pass while the stage before
/// hands it a whole round.
pub(in crate::nano_arena) const GROUP_SLOTS: usize = ROUND_ROWS / GROUP_ROWS;
/// The passes of a stage whose fault words the host has not read yet.
const FAULT_SLOTS: usize = 16;
/// A budget as long as this says that no decode row waits.
const NOBODY_WAITS: Duration = Duration::from_secs(1);
/// The bytes of a greedy record: `GreedyPickRepr`.
const RECORD: usize = 16;
const SCORES: usize = 4 * MODEL.vocabulary;

/// What a span holds on its first card beside the session: the records that the next round reads.
const FED_BYTES: usize = ROUNDS * ROUND_ROWS * RECORD;
/// And on its last: the kept scores, and what the draws from them need, as much again for the draws inside the rounds.
const KEPT_BYTES: usize = (ROUND_ROWS + PROMPT_ROWS) * SCORES;
const DRAW_BYTES: usize = ROUND_ROWS * (PARAMS_BYTES + SAMPLED_RECORD_BYTES);
/// The page-locked bytes of the records: the rounds' and the prompts'.
const RECORD_BYTES: usize = ((ROUNDS + 1) * ROUND_ROWS + PROMPT_ROWS) * RECORD;
/// And of the parameters that the rounds' rows are drawn under.
const DRAWN_BYTES: usize = ROUNDS * ROUND_ROWS * PARAMS_BYTES;

/// The allocations of a span on the card of its first part, of its last, or of both.
pub(in crate::nano_arena) fn beside(first: bool, last: bool) -> impl Iterator<Item = u64> {
    let bytes = [
        (first, FED_BYTES),
        (last, KEPT_BYTES),
        (last, DRAW_BYTES),
        (last, DRAW_BYTES),
    ];
    let held = bytes.into_iter().filter(|(held, _)| *held);
    held.map(|(_, bytes)| bytes as u64)
}

/// **The page-locked host buffers that a stage registers for passes of `prompt`**, one entry a registration, each in the
/// whole host pages that its allocation takes: the router's hand-off, the two regions of the uploads and the fault words,
/// and with the `last` stage the records and what the rounds draw under. The host budget of a session and the card's page
/// tables both read it.
pub(in crate::nano_arena) fn pinned(prompt: PromptShape, last: bool) -> impl Iterator<Item = u64> {
    let region = REGION * prompt.slices;
    let bytes = [
        (true, handoff_bytes(prompt.rows)),
        (true, region),
        (true, region),
        (true, FAULT_SLOTS * 4 * prompt.most().max(GROUP_ROWS)),
        (last, RECORD_BYTES),
        (last, DRAWN_BYTES),
    ];
    let held = bytes.into_iter().filter(|(held, _)| *held);
    held.map(|(_, bytes)| bytes.next_multiple_of(HOST_PAGE) as u64)
}

fn invalid() -> EngineError {
    EngineError::from("invalid Nano target step")
}

/// The words of a draw from a row without a number.
fn drawn_nothing() -> [u32; 4] {
    let none = SampledPickRepr::of_row(&[f32::NAN], &SamplingParamsRepr::default());
    [none.token, none.candidates, none.draws, none.reserved]
}

fn held<T>(lock: &Mutex<T>) -> MutexGuard<'_, T> {
    lock.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Where a decode row's token comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpanToken {
    Id(u32),
    /// The pick of this row of the round before, which the host has not read.
    Picked(u32),
}

/// A row of a decode round.
#[derive(Clone, Copy, Debug)]
pub struct SpanRow {
    pub seat: usize,
    pub position: usize,
    pub token: SpanToken,
}

/// A seat in one of its lives. A seat that starts again has nothing to do with the values of the life before.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Life {
    seat: usize,
    number: u64,
}

/// Whose a row of a pass is. A row that may be taken back says nothing of its seat yet.
#[derive(Clone, Copy, Debug)]
struct Owner {
    life: Life,
    /// The row and the first one of its run, among those that wait for their answers.
    tried: Option<[usize; 2]>,
}

impl From<Life> for Owner {
    fn from(life: Life) -> Self {
        Self { life, tried: None }
    }
}

/// What the driver's thread learns of the seats from the fault words.
struct Known {
    seats: Mutex<Vec<Seat>>,
    /// The rows that may be taken back and met a value that is not finite.
    lost: Mutex<[bool; UNSURE_ROWS]>,
}

/// What the span knows of its seats.
#[derive(Clone, Copy, Debug, Default)]
struct Seat {
    /// The first position that no committed pass has written.
    position: usize,
    life: u64,
    /// The prompt passes, counted over the life of the span, that end before a decode row of the seat may run.
    behind: usize,
    /// A pass of this life met a value that is not finite. No later row of it has an answer.
    sick: bool,
}

/// The fault words of a stage's passes on their way to the host.
struct Faults {
    words: PinnedBuffer,
    /// The words of a slot.
    width: usize,
    copied: Vec<Event>,
    /// The slot and the row's seats of each pass whose words were not read, in the order of the passes.
    open: Mutex<VecDeque<(usize, Vec<Owner>)>>,
}

impl Faults {
    fn new(card: &Arc<Card>, width: usize) -> Result<Self, EngineError> {
        let events = (0..FAULT_SLOTS).map(|_| card.create_event());
        Ok(Self {
            words: card.alloc_pinned(FAULT_SLOTS * 4 * width)?,
            width,
            copied: events.collect::<Result<_, _>>()?,
            open: Mutex::default(),
        })
    }

    /// Queue the copy of a pass's words behind it.
    fn send(
        &self,
        from: &DeviceBuffer,
        rows: Vec<Owner>,
        (known, link): (&Known, &Stream),
    ) -> Result<(), EngineError> {
        let mut open = held(&self.open);
        if open.len() == FAULT_SLOTS {
            self.read(&mut open, known, true)?;
        }
        let slot = open.back().map_or(0, |(slot, _)| (slot + 1) % FAULT_SLOTS);
        let words = from.view(0, 4 * rows.len())?;
        words.read_async(&self.words, 4 * slot * self.width, link)?;
        self.copied[slot].record(Some(link))?;
        open.push_back((slot, rows));
        Ok(())
    }

    /// Mark the seats of the oldest pass that met such a value. `false` where the pass has not ended.
    fn read(
        &self,
        open: &mut VecDeque<(usize, Vec<Owner>)>,
        known: &Known,
        wait: bool,
    ) -> Result<bool, EngineError> {
        let Some((slot, rows)) = open.front() else {
            return Ok(false);
        };
        if wait {
            self.copied[*slot].synchronize()?;
        } else if !self.copied[*slot].wait_within(Duration::ZERO)? {
            return Ok(false);
        }
        let words = &self.words.as_slice()[4 * slot * self.width..][..4 * rows.len()];
        let mut seats = held(&known.seats);
        for (word, owner) in words.as_chunks::<4>().0.iter().zip(rows) {
            if *word == [0; 4] {
                continue;
            }
            if *word == INT8_RING_FAULT.to_le_bytes() {
                eprintln!(
                    "tenta-backend-nvidia nano_expert_ring a piece of the experts of a prompt pass never ended: seat {} \
                     has no answer",
                    owner.life.seat
                );
            }
            if let Some([row, _]) = owner.tried {
                held(&known.lost)[row] = true;
            } else if let Some(seat) = seats.get_mut(owner.life.seat)
                && seat.life == owner.life.number
            {
                seat.sick = true;
            }
        }
        open.pop_front();
        Ok(true)
    }

    /// Mark the seats of every pass that has ended.
    fn settle(&self, known: &Known) -> Result<(), EngineError> {
        let mut open = held(&self.open);
        while self.read(&mut open, known, false)? {}
        Ok(())
    }
}

/// What the stages' threads and the driver's thread share.
struct Shared {
    /// The hand-offs of the decode groups and of the prompt passes.
    groups: SpanLane,
    prompts: SpanLane,
    known: Known,
    /// A stage each.
    faults: Vec<Faults>,
    /// The records of each round's rows, for the host and on the first card for the round behind it.
    records: PinnedBuffer,
    fed: DeviceBuffer,
    /// Recorded once a group's records reached both, one a stage for each slot of records.
    picked: Vec<Event>,
    /// The scores that the driver may ask for, on the last card: a round's, and those of a prompt call behind them.
    kept: DeviceBuffer,
    /// What the rounds took so far.
    rounds: Mutex<RoundTimes>,
}

impl Shared {
    fn picked(&self, round: usize, group: usize) -> &Event {
        &self.picked[round * most_groups(self.faults.len()) + group]
    }

    /// The first byte of a row's record.
    const fn record(round: usize, place: usize) -> usize {
        (round * ROUND_ROWS + place) * RECORD
    }

    /// The place of the scores that a prompt call asks for `index`th.
    const fn prompt_place(index: usize) -> usize {
        ROUND_ROWS + index
    }
}

/// The row counts of the decode passes that are timed at the load, as many as a block has positions.
const TIMED_ROWS: [usize; POSITIONS] = [
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 16, 20, 26, GROUP_ROWS,
];

/// The most times that one of them is timed. The first turn also wakes the cards.
const TIMED_TURNS: usize = 6;

/// The most groups of a round over so many stages.
const fn most_groups(stages: usize) -> usize {
    if stages > GROUP_SLOTS {
        stages
    } else {
        GROUP_SLOTS
    }
}

/// The rows of a round that cross the stages together.
struct Group {
    rows: Vec<(Owner, RowToken)>,
    /// Where the inputs of the rows wait for their answers, if these may be taken back.
    tried: Option<usize>,
    /// The rows whose picks are drawn, each under its own parameters, in ascending order.
    draws: Vec<(u32, SamplingParamsRepr)>,
    /// The rows whose readouts stay for the prediction head.
    left: drafts::LeftReadouts,
    /// The place of the first row among the round's.
    place: usize,
    round: usize,
    group: usize,
    /// The groups of the round before whose picks these rows read, each with its number among the span's groups.
    after: Vec<(usize, usize)>,
    /// Whether the driver may ask for the scores.
    keep: bool,
    /// Whether the stages time their passes.
    timed: bool,
    /// The groups of the round, and its rows where another round follows it.
    of: (usize, Option<usize>),
    /// When its first rows come to each stage, if nothing stands before them.
    due: Vec<Instant>,
}

/// **The ends of the last rounds on the last card**, for what each took behind the one before it.
struct RoundEnds {
    ends: Vec<Event>,
    /// The end of each round that was not read, oldest first, with the rows and the groups of one that ran with nothing but
    /// rounds beside it.
    open: VecDeque<(usize, Option<(usize, usize)>)>,
    /// Whether the stage was asked to walk a prompt since the last round.
    prompted: bool,
}

impl RoundEnds {
    fn new(card: &Arc<Card>) -> Result<Self, EngineError> {
        // the rounds that may be queued, the one before them, and one to spare
        let ends = (0..ROUNDS + 2).map(|_| card.create_event());
        Ok(Self {
            ends: ends.collect::<Result<_, _>>()?,
            open: VecDeque::new(),
            prompted: false,
        })
    }

    /// A round ends on `link`. The rounds that have ended are read into `rounds`.
    fn mark(
        &mut self,
        cut: Option<(usize, usize)>,
        link: &Stream,
        rounds: &Mutex<RoundTimes>,
    ) -> Result<(), EngineError> {
        while let (Some(&(from, before)), Some(&(to, own))) = (self.open.front(), self.open.get(1))
            && self.ends[to].wait_within(Duration::ZERO)?
        {
            if let Some((rows, count)) = own.filter(|_| own == before) {
                let took = self.ends[to].elapsed_ms_since(&self.ends[from])?;
                held(rounds).told(rows, count, took);
            }
            self.open.pop_front();
        }
        if self.open.len() == self.ends.len() {
            self.open.clear();
        }
        let next = self.open.back().map_or(0, |(end, _)| end + 1) % self.ends.len();
        self.ends[next].record(Some(link))?;
        let cut = cut.filter(|_| !std::mem::take(&mut self.prompted));
        self.open.push_back((next, cut));
        Ok(())
    }
}

/// Consecutive rows of one prompt chunk in a pass.
#[derive(Clone)]
struct Run {
    life: Life,
    /// The position of the chunk's first token.
    start: usize,
    tokens: Arc<[RowToken]>,
    rows: Range<usize>,
    /// The place of the last row's scores and record, where they are asked for.
    scores: Option<usize>,
    /// The rows of the run whose readouts stay for the prediction head.
    left: drafts::LeftReadouts,
    /// The readout of the position before the run, where the head reads its rows: `Some(None)` where nobody knows that one.
    read: Option<Option<Readout>>,
    /// The run is the first of a chunk that may be given up, so it leaves the seat's record alone and walks it in this copy.
    walks: Option<usize>,
    /// The state behind so many rows of the run is kept in this copy.
    keeps: Option<(usize, usize)>,
    /// The chunk is committed behind this run: the copy becomes the seat's record.
    adopts: bool,
    /// The run is a pass of several slices.
    wide: bool,
}

/// Prompt rows of one or several seats that cross the stages together. Where they are more than a block has, they are one
/// run on a target of one stage, whose slices read the experts together ([`NanoSession::walk_slices`]).
type Pass = Vec<Run>;

/// Where a readout lies, zero for none.
fn address_of(readout: &Option<Readout>) -> u64 {
    readout.as_ref().map_or(0, Readout::at)
}

/// The runs of a pass that the prediction head reads.
fn reads_of(pass: &[Run]) -> Vec<PromptRead<'_>> {
    let mut end = 0;
    let read = |run: &'_ Run| {
        let row = end;
        end += run.rows.len();
        Some((row, address_of(run.read.as_ref()?)))
    };
    let own: Vec<_> = pass.iter().map(read).collect();
    let runs = pass.iter().zip(own);
    let runs = runs.filter_map(|(run, own)| {
        let (row, before) = own?;
        Some(PromptRead {
            seat: run.life.seat,
            first: run.start + run.rows.start,
            row,
            tokens: &run.tokens[run.rows.clone()],
            before,
        })
    });
    runs.collect()
}

fn rows_of(pass: &[Run]) -> usize {
    pass.iter().map(|run| run.rows.len()).sum()
}

/// The rows that each run of `pass` steps its seat by.
fn runs_of(pass: &[Run]) -> Vec<SeatRows<'_>> {
    pass.iter()
        .map(|run| SeatRows {
            seat: run.life.seat,
            tokens: &run.tokens[run.rows.clone()],
        })
        .collect()
}

/// One stage of the span.
struct Stage {
    card: StageCard,
    /// The prompt passes that the stage has still to end.
    passes: Passes<Pass>,
    /// The walk that the driver gives between two rounds, and what the stage has used of the next one.
    budget: Duration,
    spent: Duration,
    /// How long its last step between two rows took.
    step: Duration,
    /// Whether its last job but for its own steps was such a walk: no group came behind it.
    walked: bool,
    /// How long the last round took to come here from the first stage.
    ahead: Duration,
    /// Whether the first stage has a gap: its groups are behind it and the driver has not asked for the walk yet.
    gap: bool,
    /// The card has run what the stage queued on it.
    stands: bool,
}

struct StageCard {
    index: usize,
    session: NanoSession,
    /// The copies of the card. It takes turns with the default stream, which every operator runs on.
    link: Stream,
    /// What the timed decode passes took, in milliseconds.
    times: Vec<f32>,
    /// On the last of several stages.
    rounds: Option<RoundEnds>,
    /// The parts of pages that wait for a prompt pass.
    due: Vec<pages::DuePart>,
    /// On the last stage.
    drawing: Option<Drawing>,
    shared: Arc<Shared>,
}

/// **What draws picks inside a round on the last card** (ABI 70). It has a picker of its own: the one of the kept scores may
/// draw for a prompt while a round runs.
struct Drawing {
    sampler: SampledPicker,
    /// The parameters of the rows of each round, at the places of their records. A round's stand until it is collected.
    params: PinnedBuffer,
}

impl Drawing {
    fn new(card: &Arc<Card>) -> Result<Self, EngineError> {
        Ok(Self {
            sampler: SampledPicker::new(card, target_of(card)?, ROUND_ROWS)?,
            params: card.alloc_pinned(DRAWN_BYTES)?,
        })
    }

    /// Queue the draws of a group over the `scores` of its pass, their records over those of its greedy picks.
    fn queue(
        &mut self,
        group: &Group,
        [scores, records]: [&DeviceBuffer; 2],
        link: &Stream,
    ) -> Result<(), EngineError> {
        let rows = group.rows.len();
        let Some(draw) = self.sampler.draw_of_round(&group.draws, rows)? else {
            return Ok(());
        };
        let at = (group.round * ROUND_ROWS + group.place) * PARAMS_BYTES;
        self.params.copy_in(at, draw.params())?;
        let params = self.sampler.params_of(&draw)?;
        params.write_async(&self.params, at, link)?;
        let scores = (scores, MODEL.vocabulary as u32);
        self.sampler.queue_over(link, scores, &draw, records)
    }
}

impl Stage {
    fn new(card: StageCard) -> Self {
        Self {
            card,
            passes: Passes::default(),
            budget: Duration::ZERO,
            spent: Duration::ZERO,
            step: Duration::ZERO,
            walked: false,
            ahead: Duration::ZERO,
            gap: false,
            stands: false,
        }
    }

    /// Walk the prompt passes: to their end without a `budget`, else for what the steps since the walk before left of it. The
    /// time of a walk behind another one with no group between them runs from when the driver asked for it: both lie in one
    /// gap between two rounds, and each stage would run past it by the walk before.
    fn walk(&mut self, budget: Option<(Duration, Instant)>) -> Result<(), EngineError> {
        if let Some(rounds) = &mut self.card.rounds {
            rounds.prompted = true;
        }
        let Some((budget, asked)) = budget else {
            self.stands = false;
            return self.passes.walk(&mut self.card, None).map(|_| ());
        };
        let spent = std::mem::take(&mut self.spent);
        (self.budget, self.gap) = (budget, false);
        let again = std::mem::replace(&mut self.walked, true);
        let late = if again {
            !budget.is_zero() && asked.elapsed() >= budget
        } else {
            !spent.is_zero() && spent + self.step > budget
        };
        if late {
            return Ok(());
        }
        self.stand()?;
        let until = if again {
            asked + budget
        } else {
            Instant::now() + budget.saturating_sub(spent)
        };
        self.passes.walk(&mut self.card, Some(until)).map(|_| ())
    }

    /// Wait for the decode rows on the card. Their time is not the walk's.
    fn stand(&mut self) -> Result<(), EngineError> {
        if !std::mem::replace(&mut self.stands, true) {
            self.card.session.settle()?;
        }
        Ok(())
    }

    /// Run a layer of the prompt passes, where one is ready and the next walk has the time for it.
    fn step(&mut self) -> Result<Idle, EngineError> {
        if self.passes.is_empty() || self.spent + self.step >= self.budget {
            return Ok(Idle::Rests);
        }
        self.stand()?;
        let from = Instant::now();
        if !self.passes.walk(&mut self.card, Some(from))? {
            return Ok(Idle::Waits);
        }
        self.step = from.elapsed();
        self.spent += self.step;
        Ok(Idle::Moved)
    }

    /// What the stage does while its queue is empty.
    fn idle(&mut self) -> Result<Idle, EngineError> {
        // the first stage's next job is the round that the driver submits behind the walk, and it comes at once
        if self.passes.is_empty() || self.card.index == 0 && !self.gap {
            return Ok(Idle::Rests);
        }
        // behind a walk comes a round, and it would wait for a step that is longer than its way here
        if self.walked && self.step > self.ahead {
            return Ok(Idle::Rests);
        }
        if !self.stands {
            // a group that came meanwhile goes first
            self.stand()?;
            return Ok(Idle::Moved);
        }
        self.step()
    }

    /// Queue a decode group, `number` its number among all of the span.
    fn group(&mut self, group: &Group, number: usize) -> Result<(), EngineError> {
        if group.group == 0 {
            // a round that stands alone has its first rows still on their way
            let (shared, stage) = (Arc::clone(&self.card.shared), self.card.index);
            let due = group.due[stage];
            self.ahead = due - group.due[0];
            while !self.passes.is_empty()
                && Instant::now() + self.step <= due
                && !shared.groups.arrived(stage, number)?
                && self.step()? == Idle::Moved
            {}
        }
        self.gap = !self.card.is_last();
        (self.stands, self.walked) = (false, false);
        self.card.group(group, number)?;
        let (count, rows) = group.of;
        if let Some(rounds) = &mut self.card.rounds
            && group.group + 1 == count
        {
            // the last stage is the last to end a prompt pass
            rounds.prompted |= !self.passes.is_empty();
            let cut = rows.map(|rows| (rows, count));
            rounds.mark(cut, &self.card.link, &self.card.shared.rounds)?;
        }
        Ok(())
    }

    /// The seat stands behind its run in pass `last`, which walked a copy of its record.
    fn commit(&mut self, seat: usize, last: usize) -> Result<(), EngineError> {
        let Some(pass) = self.passes.pass(last) else {
            return self.card.session.adopt(seat);
        };
        let run = pass.iter_mut().find(|run| run.life.seat == seat);
        run.ok_or_else(invalid)?.adopts = true;
        Ok(())
    }

    /// Give up `passes` of a call that is not committed. Each of `seats` had its first run in the pass beside it.
    fn give_up(&mut self, passes: &Range<usize>, seats: &[(usize, usize)]) {
        for &(seat, first) in seats {
            // before its first run the seat walks no copy, or that of a chunk before
            if self.passes.began(first) {
                self.card.session.give_shadow(seat);
            }
        }
        self.passes.give_up(passes);
    }

    /// Take the passes of a call out that have not ended. One that had begun does not begin again when they come back.
    fn set_aside(&mut self, passes: &Range<usize>) -> Vec<Pass> {
        let (mut rest, begun) = self.passes.take(passes);
        if let (Some(first), true) = (rest.first_mut(), begun) {
            first.iter_mut().for_each(|run| run.walks = None);
        }
        rest
    }
}

impl StageCard {
    fn is_last(&self) -> bool {
        self.index + 1 == self.shared.faults.len()
    }

    /// Queue a decode group on this card, `number` the group's among all of the span.
    fn group(&mut self, group: &Group, number: usize) -> Result<(), EngineError> {
        let shared = Arc::clone(&self.shared);
        let count = group.rows.len();
        let seam = shared.groups.seam(self.index, number, STREAMS * count);
        let turn = match group.tried {
            Some(_) => NanoTurn::Rows(count),
            None => NanoSession::decode_pass(count),
        };
        let streams = self.session.streams(turn)?;
        seam.take(&streams, &self.link)?;
        if self.index == 0 {
            for &(before, number) in &group.after {
                shared.groups.left(number)?;
                let round = (group.round + 1) % ROUNDS;
                self.link.wait_peer_event(shared.picked(round, before))?;
            }
        }
        let tokens: Vec<_> = group.rows.iter().map(|(_, token)| *token).collect();
        let runs = group.rows.chunk_by(|(a, _), (b, _)| a.life == b.life);
        let runs = runs.scan(0, |end, run| {
            *end += run.len();
            Some((run[0].0.life.seat, *end - run.len()..*end))
        });
        let rows: Vec<_> = runs
            .map(|(seat, rows)| SeatRows {
                seat,
                tokens: &tokens[rows],
            })
            .collect();
        let mark = || {
            let mark = self.session.card().create_event()?;
            mark.record(Some(&self.link))?;
            Ok::<_, EngineError>(mark)
        };
        let from = group.timed.then(mark).transpose()?;
        if self.is_last() {
            let left = drafts::places(&group.left);
            self.session.leaves_next(turn, &left)?;
        }
        // a draw needs the scores of its row
        let answers = if group.keep || !group.draws.is_empty() {
            Answers::Scores
        } else {
            Answers::Records
        };
        match group.tried {
            Some(at) => self.session.try_pass(&rows, at, answers)?,
            None => self.session.step_pass(&rows, answers)?,
        }
        if let Some(from) = from {
            let to = self.session.card().create_event()?;
            to.record(Some(&self.link))?;
            to.synchronize()?;
            self.times.push(to.elapsed_ms_since(&from)?);
        }
        self.session.leave_next()?;
        let end = self.session.pass_end()?;
        self.send_faults(&end, group.rows.iter().map(|(owner, _)| *owner))?;
        if !self.is_last() {
            return seam.hand(&streams, &self.link);
        }
        // the first layers of a target have no head, so they answer nothing
        if let Some(records) = &end.picks {
            if !group.draws.is_empty() {
                let scores = end.scores.as_ref().ok_or("a Nano pass without scores")?;
                let drawing = self.drawing.as_mut().ok_or_else(invalid)?;
                drawing.queue(group, [scores, records], &self.link)?;
            }
            let (at, bytes) = (Shared::record(group.round, group.place), count * RECORD);
            let read = records.view(0, bytes)?;
            read.read_async(&shared.records, at, &self.link)?;
            let fed = shared.fed.alias(at, bytes)?;
            fed.copy_from_async(records, bytes, &self.link)?;
            if group.keep {
                self.keep(&end, 0, group.place..group.place + count)?;
            }
        }
        let picked = shared.picked(group.round, group.group);
        picked.record(Some(&self.link))?;
        seam.leave();
        Ok(())
    }

    fn send_faults(
        &self,
        end: &PassEnd,
        rows: impl Iterator<Item = Owner>,
    ) -> Result<(), EngineError> {
        let faults = &self.shared.faults[self.index];
        let known = (&self.shared.known, &self.link);
        faults.send(&end.faults, rows.collect(), known)
    }

    /// Keep the scores of the rows of the last pass, which left them out, and wait for them.
    fn score_late(&mut self, rows: usize) -> Result<(), EngineError> {
        self.session.score_late(rows)?;
        self.keep(&self.session.pass_end()?, 0, 0..rows)?;
        Ok(self.link.synchronize()?)
    }

    /// Queue the copy of the pass's scores from row `row` on to `places`, where the driver asks for them.
    fn keep(&self, end: &PassEnd, row: usize, places: Range<usize>) -> Result<(), EngineError> {
        let scores = end.scores.as_ref().ok_or("a Nano pass without scores")?;
        let bytes = places.len() * SCORES;
        let scores = scores.alias(row * SCORES, bytes)?;
        let kept = self.shared.kept.alias(places.start * SCORES, bytes)?;
        Ok(kept.copy_from_async(&scores, bytes, &self.link)?)
    }
}

impl PassRoad<Pass> for StageCard {
    fn ready(&mut self, number: usize, waits: bool) -> Result<bool, EngineError> {
        let until = (!waits).then(Instant::now);
        self.shared.prompts.ready(self.index, number, until)
    }

    fn fits(&mut self, pass: &Pass, until: Instant) -> bool {
        let left = until.saturating_duration_since(Instant::now());
        match (&pass[..], &runs_of(pass)[..]) {
            ([run], &[rows]) if run.wide => self.session.slices_open_within(rows, left),
            (_, runs) => self.session.opens_within(runs, left),
        }
    }

    fn begin(&mut self, number: usize, pass: &Pass) -> Result<(), EngineError> {
        for run in pass {
            if let Some(copy) = run.walks {
                self.session.shadow(run.life.seat, copy)?;
            }
        }
        if pass.iter().any(|run| run.wide) {
            // the only stage takes its rows from nobody
            return Ok(());
        }
        let rows = rows_of(pass);
        let streams = self.session.streams(self.session.prompt_turn(rows))?;
        let seam = self.shared.prompts.seam(self.index, number, streams.len());
        seam.take(&streams, &self.link)
    }

    fn go_on(&mut self, pass: &Pass, until: Option<Instant>) -> Result<bool, EngineError> {
        let runs = runs_of(pass);
        if let ([run], &[rows]) = (&pass[..], &runs[..])
            && run.wide
        {
            let leaves = Leaves {
                left: &drafts::places(&run.left),
                read: run.read.as_ref().map(address_of),
                keeps: run.keeps,
            };
            let scores = run.scores.is_some();
            return self.session.walk_slices(rows, scores, leaves, until);
        }
        let scored = (0..pass.len()).filter(|&run| pass[run].scores.is_some());
        let scored: Vec<_> = scored.collect();
        let kept =
            |(run, own): (usize, &Run)| own.keeps.map(|(rows, copy)| StateKept { run, rows, copy });
        let keeps: Vec<_> = pass.iter().enumerate().filter_map(kept).collect();
        self.session.walk_pass(&runs, (&scored, &keeps), until)
    }

    fn end(&mut self, number: usize, pass: &Pass) -> Result<(), EngineError> {
        let shared = Arc::clone(&self.shared);
        let rows = rows_of(pass);
        let end = self.session.pass_end()?;
        let lives = pass
            .iter()
            .flat_map(|run| std::iter::repeat_n(run.life.into(), run.rows.len()));
        self.send_faults(&end, lives)?;
        let bytes = self.session.stream_bytes(self.session.prompt_turn(rows));
        let seam = shared.prompts.seam(self.index, number, bytes);
        if self.is_last() {
            let turn = self.session.prompt_turn(rows);
            let left = pass.iter().scan(0, |end, run| {
                *end += run.rows.len();
                let first = *end - run.rows.len();
                let own = drafts::places(&run.left).into_iter();
                Some(own.map(move |(row, to)| (first + row, to)))
            });
            // the slices of a wide pass have left theirs, and the head has read them
            if !pass.iter().any(|run| run.wide) {
                let left: Vec<_> = left.flatten().collect();
                self.session.leave_readouts(turn, &left)?;
                self.session.head_reads(turn, &reads_of(pass))?;
            }
            if let Some(records) = &end.picks {
                let places = pass.iter().filter_map(|run| run.scores);
                for (row, place) in places.enumerate() {
                    self.keep(&end, row, place..place + 1)?;
                    let record = records.view(row * RECORD, RECORD)?;
                    let at = Shared::record(PROMPTS, place);
                    record.read_async(&shared.records, at, &self.link)?;
                }
                shared.picked(PROMPTS, 0).record(Some(&self.link))?;
            }
            seam.leave();
        } else {
            let streams = self.session.streams(self.session.prompt_turn(rows))?;
            seam.hand(&streams, &self.link)?;
        }
        for run in pass.iter().filter(|run| run.adopts) {
            self.session.adopt(run.life.seat)?;
        }
        self.parts_behind(number)
    }

    fn skip(&mut self, number: usize) {
        self.shared.prompts.skip(self.index, number);
    }
}

/// A round behind the stages: where each of its rows runs, and the last job that it waits for.
struct Round {
    rows: Vec<Owner>,
    /// The place of each row among the round's records.
    places: Vec<usize>,
    /// The group of each row, and the number of each group among all of the span.
    group_of: Vec<usize>,
    numbers: Vec<usize>,
    /// The rows whose picks are drawn.
    drawn: Vec<usize>,
    last: [Queued; 1],
    /// The driver has its picks. The round behind it may still read them on the first card.
    collected: AtomicBool,
}

impl Round {
    fn is_live(&self) -> bool {
        !self.collected.load(Ordering::Relaxed)
    }
}

/// The rows whose scores stand on the last card.
#[derive(Default)]
struct Kept {
    rows: Vec<Owner>,
    places: Vec<usize>,
}

/// A chunk of the open call.
struct Chunk {
    life: Life,
    start: usize,
    tokens: Arc<[RowToken]>,
    scores: bool,
    /// The rows whose readouts stay.
    left: drafts::LeftReadouts,
    /// The readout of the position before it, where the head reads its rows: `Some(None)` where nobody knows that one.
    read: Option<Option<Readout>>,
    /// The numbers of the first and the last pass that have rows of it.
    passes: [usize; 2],
    /// The copies that its passes walk and keep a state in.
    copies: pages::ChunkCopies,
}

/// A prompt call that is not committed.
struct Call {
    chunks: Vec<Chunk>,
    passes: Range<usize>,
    /// The call may be given up, so its passes walk the seats' records in copies.
    walks: bool,
    /// Some of its passes are of several slices.
    wide: bool,
}

impl Call {
    fn names(&self, seat: usize) -> bool {
        self.chunks.iter().any(|chunk| chunk.life.seat == seat)
    }
}

/// A call whose passes stand while those of another run, with the passes that it has still to end.
struct Held {
    call: Call,
    rest: Vec<Pass>,
}

/// The scores of a call of rows that may be taken back, where the target's last matrix has a shorter road to its picks. The
/// call leaves them out while nobody asks for any, and they are computed late when somebody does after all. The next call has
/// them at once then.
#[derive(Default)]
struct Late {
    /// The most rows that have the shorter road.
    short: usize,
    /// Somebody asked for scores since the last call.
    asked: AtomicBool,
    /// The rows of the last call whose scores were left out, or [`Self::GONE`].
    rows: Mutex<usize>,
}

impl Late {
    /// Another pass ran since, so the scores that were left out cannot be had.
    const GONE: usize = usize::MAX;

    /// A pass and the first request for its scores never overlap.
    fn pending(&mut self) -> &mut usize {
        self.rows.get_mut().unwrap_or_else(PoisonError::into_inner)
    }

    /// Whether a call of so many rows has its scores at once.
    fn keeps(&mut self, rows: usize) -> bool {
        let keeps = std::mem::take(self.asked.get_mut()) || rows > self.short;
        *self.pending() = if keeps { 0 } else { rows };
        keeps
    }

    /// Another pass is about to run.
    fn leave(&self) {
        let mut rows = held(&self.rows);
        if *rows != 0 {
            *rows = Self::GONE;
        }
    }

    /// A second reader must wait for the first one's scores. Invalidate the
    /// previous values before dispatch and publish only after the stage returns.
    fn ask(&self, score: impl FnOnce(usize) -> Result<(), EngineError>) -> Result<(), EngineError> {
        self.asked.store(true, Ordering::Relaxed);
        let mut rows = held(&self.rows);
        match *rows {
            Self::GONE => Err(invalid()),
            0 => Ok(()),
            count => {
                *rows = Self::GONE;
                score(count)?;
                *rows = 0;
                Ok(())
            }
        }
    }
}

/// The seats of a target over its stages. A target that is no span is one stage.
pub struct NanoSpan {
    queues: Arc<StageQueues<Stage>>,
    /// `None` on no card.
    shared: Option<Arc<Shared>>,
    cards: Vec<Arc<Card>>,
    /// The most rows of a prompt that run as one block on every stage.
    block_rows: usize,
    /// The most blocks of a lone prompt that read the experts together, one on several stages.
    slices: usize,
    window: usize,
    /// The positions of each seat that have their blocks.
    placed: BTreeMap<usize, usize>,
    /// The room that the rows of a pass share on each stage.
    rooms: Vec<AnswerRoom>,
    rounds: [Option<Round>; ROUNDS],
    times: PassTimes,
    /// The decode groups and the prompt passes so far.
    groups: usize,
    passes: usize,
    /// The last walk that each stage was given, and the decode groups that went before it.
    walks: (Vec<Queued>, usize),
    /// The copies of a seat's record.
    copies: pages::Copies,
    memory: Mutex<SeatMemory>,
    /// The cache of the first stage.
    cache: Option<DeviceBuffer>,
    call: Option<Call>,
    /// A call of wide passes that stands behind the open one.
    held: Option<Held>,
    /// The calls whose rows wait for their answers.
    tries: verify::Tries,
    drafts: drafts::Drafts,
    kept: Kept,
    late: Late,
    sampler: Option<(SampledPicker, Mutex<Stream>)>,
}

/// The rows of each pass of a call of `rows` rows that `stages` stages end first. A call of `n` passes takes as long as
/// `n + stages - 1` passes of one stage. No row's bits depend on the cut.
fn pass_rows(rows: usize, stages: usize, most: usize) -> usize {
    let width = |passes: usize| rows.div_ceil(passes).next_multiple_of(WIDTH_STEP).min(most);
    let time = |width: usize| (rows.div_ceil(width) + stages - 1) * (PASS_ROWS + width);
    let fewest = rows.div_ceil(most).max(1);
    let widths = (fewest..=rows.div_ceil(WIDTH_STEP).max(fewest)).map(width);
    widths.min_by_key(|&width| time(width)).unwrap_or(most)
}

impl NanoSpan {
    /// Link the engines of a target's parts, in the order of their layers.
    pub(in crate::nano_arena) fn new(mut sessions: Vec<NanoSession>) -> Result<Self, EngineError> {
        let mut next = 0;
        for session in &sessions {
            let layers = session.layers();
            if layers.start != next || layers.is_empty() {
                return Err("the stages of a Nano span do not follow each other".into());
            }
            next = layers.end;
        }
        let cards: Vec<_> = sessions.iter().map(|s| Arc::clone(s.card())).collect();
        let (Some(first), Some(last)) = (cards.first(), cards.last()) else {
            return Err("a Nano span without a stage".into());
        };
        // the groups of several stages lie one behind another, so one stage alone can come back to its call
        let short = match &sessions[..] {
            [whole] => whole.short_rows().min(GROUP_ROWS),
            _ => 0,
        };
        let least = |of: fn(&NanoSession) -> usize| sessions.iter().map(of).min().unwrap_or(0);
        let block_rows = least(NanoSession::block_rows);
        let rooms = sessions.iter().map(NanoSession::room).collect();
        let slices = if sessions.len() == 1 {
            sessions[0].most_slices()
        } else {
            1
        };
        let places = *sessions[0].seats().places();
        if places.grows && sessions.len() > 1 {
            return Err("the seats of a Nano span take their memory whole".into());
        }
        let record = sessions
            .iter()
            .map(|session| record_bytes(&session.layers()));
        let record = record.sum::<Result<usize, _>>()? as u64;
        let maps = sessions.iter_mut().map(NanoSession::take_maps).next();
        let memory = SeatMemory::new(&places, record, maps.unwrap_or_default());
        let cache = sessions[0].seats().cache();
        let cache = cache.map(|cache| cache.alias(0, cache.len())).transpose()?;
        let lane = |bytes: usize, slots: usize| {
            let ends: Vec<_> = cards.iter().map(|card| (card, bytes)).collect();
            SpanLane::new(&ends, slots)
        };
        let faults = cards
            .iter()
            .map(|card| Faults::new(card, (slices * block_rows).max(GROUP_ROWS)));
        let streams = sessions[0].stream_bytes(NanoTurn::Block(block_rows));
        let picked = (ROUNDS + 1) * most_groups(cards.len());
        let picked = (0..picked).map(|_| last.create_event());
        let shared = Arc::new(Shared {
            groups: lane(STREAMS * GROUP_ROWS, GROUP_SLOTS)?,
            prompts: lane(streams, SPAN_HANDOFF_SLOTS)?,
            known: Known {
                seats: Mutex::new(vec![Seat::default(); places.seats]),
                lost: Mutex::new([false; UNSURE_ROWS]),
            },
            faults: faults.collect::<Result<_, _>>()?,
            records: last.alloc_pinned(RECORD_BYTES)?,
            fed: first.alloc(FED_BYTES)?,
            picked: picked.collect::<Result<_, _>>()?,
            kept: last.alloc(KEPT_BYTES)?,
            rounds: Mutex::default(),
        });
        let sampler = SampledPicker::new(last, target_of(last)?, ROUND_ROWS)?;
        let drawing = Mutex::new(last.create_stream(StreamKind::blocking())?);
        let stages = sessions
            .into_iter()
            .enumerate()
            .map(|(index, session)| {
                let link = session.card().create_stream(StreamKind::blocking())?;
                let shared = Arc::clone(&shared);
                let is_last = index + 1 == shared.faults.len();
                let rounds = (index > 0 && is_last).then(|| RoundEnds::new(session.card()));
                let drawing = is_last.then(|| Drawing::new(session.card()));
                let card = StageCard {
                    index,
                    session,
                    link,
                    times: Vec::new(),
                    rounds: rounds.transpose()?,
                    due: Vec::new(),
                    drawing: drawing.transpose()?,
                    shared,
                };
                Ok(Stage::new(card))
            })
            .collect::<Result<Vec<_>, EngineError>>()?;
        let lanes = Arc::clone(&shared);
        let ends = move || {
            lanes.groups.fail();
            lanes.prompts.fail();
        };
        Ok(Self {
            queues: Arc::new(StageQueues::new(stages, Stage::idle, ends)?),
            shared: Some(shared),
            cards,
            block_rows,
            slices,
            window: places.window * POSITIONS,
            placed: BTreeMap::new(),
            rooms,
            rounds: [None, None],
            times: PassTimes::default(),
            groups: 0,
            passes: 0,
            walks: (Vec::new(), 0),
            copies: pages::Copies::new(places.copies, places.seats),
            memory: Mutex::new(memory),
            cache,
            call: None,
            held: None,
            tries: verify::Tries::default(),
            drafts: drafts::Drafts::default(),
            kept: Kept::default(),
            late: Late {
                short,
                ..Late::default()
            },
            sampler: Some((sampler, drawing)),
        })
    }

    /// A span of no stage, which runs nothing: what the serving words ask before a card has work.
    #[cfg(test)]
    pub(crate) fn of_no_stage(block_rows: usize, slices: usize) -> Self {
        Self {
            queues: Arc::new(StageQueues::new(Vec::new(), Stage::idle, || {}).unwrap()),
            shared: None,
            cards: Vec::new(),
            block_rows,
            slices,
            window: 0,
            placed: BTreeMap::new(),
            rooms: vec![AnswerRoom::NONE],
            rounds: [None, None],
            times: PassTimes::default(),
            groups: 0,
            passes: 0,
            walks: (Vec::new(), 0),
            copies: pages::Copies::default(),
            memory: Mutex::new(SeatMemory::new(
                &NanoSeatPlaces::alone(1),
                0,
                SeatMaps::default(),
            )),
            cache: None,
            call: None,
            held: None,
            tries: verify::Tries::default(),
            drafts: drafts::Drafts::default(),
            kept: Kept::default(),
            late: Late::default(),
            sampler: None,
        }
    }

    fn shared(&self) -> Result<&Arc<Shared>, EngineError> {
        self.shared.as_ref().ok_or_else(invalid)
    }

    fn seats(&self) -> Result<MutexGuard<'_, Vec<Seat>>, EngineError> {
        Ok(held(&self.shared()?.known.seats))
    }

    fn life(&self, seat: usize) -> Result<Life, EngineError> {
        let number = self.seats()?.get(seat).ok_or_else(invalid)?.life;
        Ok(Life { seat, number })
    }

    /// The failure that ended the span.
    pub(crate) fn lost(&self) -> Option<EngineError> {
        self.queues.standing().err()
    }

    /// End the span as a stage that fails does.
    #[cfg(test)]
    pub(crate) fn fail(&self) {
        self.queues.fail("a stage that a test failed".into());
    }

    /// The first position that no pass of the seat has written.
    #[must_use]
    pub fn position(&self, seat: usize) -> usize {
        let seats = self.seats();
        seats
            .ok()
            .and_then(|seats| seats.get(seat).map(|seat| seat.position))
            .unwrap_or(0)
    }

    /// The prompt passes so far.
    #[cfg(test)]
    pub(in crate::nano_arena) const fn prompt_passes(&self) -> usize {
        self.passes
    }

    /// The most rows of a prompt that run as one block.
    #[must_use]
    pub fn block_rows(&self) -> usize {
        self.block_rows
    }

    /// The most rows of a lone prompt that read a layer's experts together.
    #[must_use]
    pub fn run_rows(&self) -> usize {
        self.slices * self.block_rows
    }

    /// The card of a stage.
    pub(crate) fn card(&self, stage: usize) -> Option<&Arc<Card>> {
        self.cards.get(stage)
    }

    /// What the session of every stage answers behind all the work that was queued, first to last.
    ///
    /// # Errors
    /// The failure of a stage, which ends the span.
    pub(crate) fn ask<T: Send + 'static>(
        &self,
        ask: impl Fn(&mut NanoSession) -> Result<T, EngineError> + Clone + Send + 'static,
    ) -> Result<Vec<T>, EngineError> {
        self.queues.ask(move |stage| ask(&mut stage.card.session))
    }

    /// The tokens that no later pick answers.
    ///
    /// # Errors
    /// Tokens that the model does not have, or more than a mask holds.
    pub fn suppress(&mut self, tokens: &[u32]) -> Result<(), EngineError> {
        let last = self.queues.len().checked_sub(1).ok_or_else(invalid)?;
        let tokens = tokens.to_vec();
        let job = move |stage: &mut Stage| stage.card.session.suppress(&tokens);
        let job = self.queues.push(last, job)?;
        self.queues.wait(&[job])
    }

    /// Wait until every pass that was queued has ended on its card.
    ///
    /// # Errors
    /// The failure of a stage.
    pub fn settle(&mut self) -> Result<(), EngineError> {
        self.queues.ask(|stage| {
            stage.card.session.settle()?;
            Ok(stage.card.link.synchronize()?)
        })?;
        let shared = self.shared()?;
        let mut faults = shared.faults.iter();
        faults.try_for_each(|faults| faults.settle(&shared.known))
    }
}

/// The seats. The span's stages hold a record and the cache blocks of every seat, each its own layers'.
impl NanoSpan {
    /// The records and the maps of the seats.
    pub(crate) fn memory(&self) -> MutexGuard<'_, SeatMemory> {
        held(&self.memory)
    }

    /// The same, for the pool that maps the cache.
    pub(crate) fn memory_mut(&mut self) -> &mut SeatMemory {
        self.memory
            .get_mut()
            .unwrap_or_else(PoisonError::into_inner)
    }

    /// The cache of a target on one card.
    pub(crate) const fn cache(&self) -> Option<&DeviceBuffer> {
        self.cache.as_ref()
    }

    /// The seat's record, the same on every stage, zeroed where it is taken now.
    ///
    /// # Errors
    /// A seat that the span does not have, or the failure of a stage.
    pub(crate) fn take(&self, seat: usize) -> Result<PageTake, EngineError> {
        self.life(seat)?;
        let mut memory = self.memory();
        if let Some(page) = memory.records().page(seat) {
            return Ok(PageTake::Taken(page as usize));
        }
        let (taken, used) = memory.take(seat)?;
        if let PageTake::Taken(page) = taken {
            self.queues
                .push_all(move |stage| stage.card.session.hold(seat, page, used))?;
        }
        Ok(taken)
    }

    /// Give the card the memory of the records that no seat holds, down to the highest one that a seat does.
    ///
    /// # Errors
    /// The failure of a stage, or a refusal of the driver.
    pub(crate) fn trim(&self) -> Result<usize, EngineError> {
        if !self.memory().holds_more() {
            return Ok(0);
        }
        // the seats that gave them back may have passes on the queue
        self.idle()?;
        self.memory().trim()
    }

    /// Wait until the stages have queued what they were given. What the card has then, it may still run.
    ///
    /// # Errors
    /// The failure of a stage.
    pub(crate) fn idle(&self) -> Result<(), EngineError> {
        self.ask(|_| Ok(())).map(|_| ())
    }

    /// The seat gives its records back behind everything that was queued for it.
    ///
    /// # Errors
    /// The failure of a stage.
    pub fn give_back(&mut self, seat: usize) -> Result<(), EngineError> {
        self.start_again(seat)?;
        self.queues.push_all(move |stage| {
            stage.card.session.give_back(seat);
            Ok(())
        })?;
        self.memory_mut().give_back(seat);
        Ok(())
    }

    /// Name the seat's cache blocks, the same on every card, in the order of its positions.
    ///
    /// # Errors
    /// The failure of a stage.
    pub fn place_seat(&mut self, seat: usize, blocks: &[u32]) -> Result<(), EngineError> {
        let blocks: Arc<[u32]> = blocks.into();
        self.placed.insert(seat, blocks.len() * POSITIONS);
        self.queues
            .push_all(move |stage| stage.card.session.place_seat(seat, &blocks))?;
        Ok(())
    }

    /// The positions of the seat that have their blocks.
    pub(crate) fn placed(&self, seat: usize) -> usize {
        self.placed.get(&seat).copied().unwrap_or(0)
    }

    /// Start the seat again at position zero.
    ///
    /// # Errors
    /// The failure of a stage.
    pub fn reset(&mut self, seat: usize) -> Result<(), EngineError> {
        self.start_again(seat)?;
        self.queues
            .push_all(move |stage| stage.card.session.reset(seat))?;
        Ok(())
    }

    /// End the life of the seat, and the prompt call that names it.
    fn start_again(&mut self, seat: usize) -> Result<(), EngineError> {
        self.leave_prompt(seat)?;
        self.end_prompts(&[seat])?;
        self.tries.forget(seat);
        self.copies.forget(seat);
        let mut seats = self.seats()?;
        let seat = seats.get_mut(seat).ok_or_else(invalid)?;
        *seat = Seat {
            life: seat.life + 1,
            ..Seat::default()
        };
        Ok(())
    }

    /// Let the stages end the committed prompt passes of the seats. Those whose scores nobody asked for may still wait on a
    /// later stage.
    fn end_prompts(&mut self, seats: &[usize]) -> Result<(), EngineError> {
        let ended = self.shared()?.prompts.ended(self.queues.len() - 1);
        let behind = {
            let known = self.seats()?;
            seats.iter().map(|&seat| known[seat].behind).max()
        };
        if behind.is_some_and(|behind| behind > ended) {
            self.walk(None)?;
        }
        Ok(())
    }

    /// Whether the row has no answer: its seat is sick, or a value that is not finite met it or a row before it that may be
    /// taken back with it.
    fn is_lost(&self, owner: Owner) -> Result<bool, EngineError> {
        if self.is_sick(owner.life)? {
            return Ok(true);
        }
        let Some([row, first]) = owner.tried else {
            return Ok(false);
        };
        Ok(held(&self.shared()?.known.lost)[first..=row].contains(&true))
    }

    /// Whether a value that is not finite met the seat in a pass that has ended.
    fn is_sick(&self, life: Life) -> Result<bool, EngineError> {
        let seats = self.seats()?;
        Ok(seats
            .get(life.seat)
            .is_some_and(|seat| seat.life == life.number && seat.sick))
    }
}

/// Decode rounds.
impl NanoSpan {
    /// Run the decode passes of every stage before any seat is taken: the driver takes memory of its own behind the first
    /// ones, which the check of the ceiling then sees. A span times them, so that a round is cut into groups by what its
    /// cards take. A pass counts with its shortest time, and one is timed again while its two shortest are not alike: of 672 times
    /// that the shorter of two gave over 14 starts, 16 were more than a tenth too long. The seats that ran are given back. A
    /// target on one card, whose rounds are not cut, runs each pass once and keeps no time.
    ///
    /// # Errors
    /// The failure of a stage.
    pub(crate) fn first_passes(&mut self) -> Result<(), EngineError> {
        let seats = self.seats()?.len().min(GROUP_ROWS);
        let counts = TIMED_ROWS.partition_point(|&rows| rows <= seats);
        let counts = &TIMED_ROWS[..counts];
        if counts.is_empty() {
            return Ok(());
        }
        let alone = self.queues.len() == 1;
        // the two shortest times of every row count on each stage
        let mut best = vec![vec![[f32::INFINITY; 2]; counts.len()]; self.queues.len()];
        for _ in 0..if alone { 1 } else { TIMED_TURNS } {
            let alike = |[first, second]: [f32; 2]| second - first <= first / 20.0;
            let open = |&count: &usize| !best.iter().all(|stage| alike(stage[count]));
            let turn: Vec<_> = (0..counts.len()).filter(open).collect();
            if turn.is_empty() {
                break;
            }
            for seat in 0..seats {
                let taken = self.take(seat)?;
                if !matches!(taken, PageTake::Taken(_)) {
                    return Err("a Nano span without the records of its seats".into());
                }
                self.place_seat(seat, &[u32::try_from(seat).map_err(|_| invalid())?])?;
            }
            for rows in turn.iter().map(|&count| counts[count]) {
                let row = |seat: usize| {
                    let position = self.position(seat);
                    // tokens far from each other, whose rows pick experts of their own
                    let token = (1 + position + seat * POSITIONS) * 509 % MODEL.vocabulary;
                    SpanRow {
                        seat,
                        position,
                        token: SpanToken::Id(token as u32),
                    }
                };
                let rows: Vec<_> = (0..rows).map(row).collect();
                self.queue_round(&rows, &[], 0, (false, false, true))?;
                self.collect(0)?;
            }
            for seat in 0..seats {
                self.place_seat(seat, &[])?;
                self.give_back(seat)?;
            }
            let times = self
                .queues
                .ask(|stage| Ok(std::mem::take(&mut stage.card.times)))?;
            for (best, times) in std::iter::zip(&mut best, times) {
                for (&count, took) in std::iter::zip(&turn, times) {
                    let [first, second] = best[count];
                    best[count] = [first.min(took), second.min(took.max(first))];
                }
            }
        }
        self.rounds = [None, None];
        if alone {
            return Ok(());
        }
        let shortest = |stage: Vec<[f32; 2]>| stage.into_iter().map(|[first, _]| first).collect();
        let times: Vec<Vec<f32>> = best.into_iter().map(shortest).collect();
        self.times = PassTimes::of(counts, &times);
        Ok(())
    }

    /// The seats and tokens of a round, before any work.
    fn admit(&self, rows: &[SpanRow], round: usize) -> Result<Vec<Life>, EngineError> {
        self.queues.standing()?;
        let slot = self.rounds.get(round).ok_or_else(invalid)?;
        let live = slot.as_ref().is_some_and(Round::is_live);
        if live || rows.is_empty() || rows.len() > ROUND_ROWS {
            return Err(invalid());
        }
        let before = self.rounds[(round + 1) % ROUNDS].as_ref();
        let seats = self.seats()?;
        let mut lives = Vec::with_capacity(rows.len());
        for (index, row) in rows.iter().enumerate() {
            let seat = seats.get(row.seat).ok_or_else(invalid)?;
            let token = match row.token {
                SpanToken::Id(token) => (token as usize) < MODEL.vocabulary,
                SpanToken::Picked(source) => before
                    .and_then(|before| before.rows.get(source as usize))
                    .is_some_and(|own| (own.life.seat, own.life.number) == (row.seat, seat.life)),
            };
            let twice = rows[..index].iter().any(|other| other.seat == row.seat);
            if !token
                || twice
                || self.reads(row.seat)
                || self.tries.wait(row.seat)
                || row.position != seat.position
                || row.position >= self.window
                || !self.takes(row.position, 1)
            {
                return Err(invalid());
            }
            lives.push(Life {
                seat: row.seat,
                number: seat.life,
            });
        }
        Ok(lives)
    }

    fn queue_round(
        &mut self,
        rows: &[SpanRow],
        draws: &[(u32, SamplingParamsRepr)],
        round: usize,
        (chained, keep, timed): (bool, bool, bool),
    ) -> Result<(), EngineError> {
        if draws.iter().any(|(row, _)| *row as usize >= rows.len()) {
            return Err(invalid());
        }
        let lives = self.admit(rows, round)?;
        self.late.leave();
        let shared = Arc::clone(self.shared()?);
        self.end_prompts(&rows.iter().map(|row| row.seat).collect::<Vec<_>>())?;
        // Only a synchronous step offers these scores later. A short pass
        // fits in one group on a single stage and can score its last rows again.
        let keep = keep && self.late.keeps(rows.len());
        let earlier = (round + 1) % ROUNDS;
        let before = self.rounds[earlier].as_ref();
        let source = |row: &SpanRow| match row.token {
            SpanToken::Id(_) => None,
            SpanToken::Picked(source) => before.map(|before| (before, source as usize)),
        };
        let kept: Vec<_> = rows
            .iter()
            .map(|row| source(row).map(|(before, row)| before.group_of[row]))
            .collect();
        let stages = self.queues.len();
        let over = (stages, most_groups(stages));
        let count = {
            let mut rounds = held(&shared.rounds);
            let behind = chained.then_some(&mut *rounds);
            self.times.groups((rows.len(), GROUP_ROWS), over, behind)
        };
        let groups = deal(&kept, count);
        let (mut places, mut group_of) = (vec![0; rows.len()], vec![0; rows.len()]);
        let (mut numbers, mut queue) = (Vec::new(), Vec::new());
        let (now, mut place) = (Instant::now(), 0);
        for (index, members) in groups.iter().enumerate() {
            let mut group = Group {
                rows: Vec::with_capacity(members.len()),
                tried: None,
                draws: Vec::new(),
                left: Vec::new(),
                place,
                round,
                group: index,
                after: Vec::new(),
                keep,
                timed,
                of: (groups.len(), chained.then_some(rows.len())),
                due: (0..stages)
                    .map(|stage| now + self.times.ahead(stage, members.len()))
                    .collect(),
            };
            for &row in members {
                (places[row], group_of[row]) = (place, index);
                place += 1;
                let token = match (rows[row].token, source(&rows[row])) {
                    (SpanToken::Id(token), _) => RowToken::Id(token),
                    (SpanToken::Picked(_), Some((before, source))) => {
                        let after = before.group_of[source];
                        let after = (after, before.numbers[after]);
                        if !group.after.contains(&after) {
                            group.after.push(after);
                        }
                        let at = Shared::record(earlier, before.places[source]);
                        RowToken::Word(shared.fed.view(at, 4)?.address())
                    }
                    (SpanToken::Picked(_), None) => return Err(invalid()),
                };
                let draw = draws.iter().find(|(own, _)| *own as usize == row);
                let draw = draw.map(|(_, params)| (group.rows.len() as u32, *params));
                group.draws.extend(draw);
                let left = self.drafts.left(rows[row].seat, 1).pop();
                let left = left.map(|(_, readout)| (group.rows.len(), readout));
                group.left.extend(left);
                group.rows.push((lives[row].into(), token));
            }
            numbers.push(self.groups + index);
            queue.push(Arc::new(group));
        }
        self.groups += queue.len();
        let mut last = None;
        for (group, &number) in queue.iter().zip(&numbers) {
            for stage in 0..self.queues.len() {
                let group = Arc::clone(group);
                let job = move |stage: &mut Stage| stage.group(&group, number);
                last = Some([self.queues.push(stage, job)?]);
            }
        }
        for row in rows {
            self.seats()?[row.seat].position += 1;
        }
        self.rounds[round] = Some(Round {
            rows: lives.into_iter().map(Owner::from).collect(),
            places,
            group_of,
            numbers,
            drawn: draws.iter().map(|(row, _)| *row as usize).collect(),
            last: last.ok_or_else(invalid)?,
            collected: AtomicBool::new(false),
        });
        Ok(())
    }

    /// Queue a round, a row a seat, behind the round of the other slot. It returns before a card is done. `draws` names the
    /// rows whose picks are drawn, each under its own parameters. The other picks are greedy.
    ///
    /// # Errors
    /// Rows that their seats do not take next or a draw of no row, before any work. A later failure ends the span.
    pub fn submit(
        &mut self,
        rows: &[SpanRow],
        draws: &[(u32, SamplingParamsRepr)],
        round: usize,
    ) -> Result<(), EngineError> {
        self.queue_round(rows, draws, round, (true, false, false))
    }

    /// Whether every card is done with a round.
    ///
    /// # Errors
    /// No such round, or the failure of a stage.
    pub fn done(&self, round: usize) -> Result<bool, EngineError> {
        let rows = self.rounds.get(round).and_then(Option::as_ref);
        let rows = rows.ok_or_else(invalid)?;
        if !self.queues.ended(&rows.last)? {
            return Ok(false);
        }
        let shared = self.shared()?;
        for group in 0..rows.numbers.len() {
            if !shared.picked(round, group).wait_within(Duration::ZERO)? {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// Whether every card is done with every round.
    ///
    /// # Errors
    /// The failure of a stage.
    pub(crate) fn all_done(&self) -> Result<bool, EngineError> {
        for round in (0..ROUNDS).filter(|&round| self.rounds[round].is_some()) {
            if !self.done(round)? {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// Wait for a round and answer its picks, as the words of `GreedyPickRepr`, those of a drawn row as the words of
    /// `SampledPickRepr`. A row whose seat met a value that is not finite answers no token.
    ///
    /// # Errors
    /// No such round, or the failure of a stage.
    pub fn collect(&self, round: usize) -> Result<Vec<[u32; 4]>, EngineError> {
        let rows = self.rounds.get(round).and_then(Option::as_ref);
        let rows = rows.filter(|round| round.is_live());
        let rows = rows.ok_or_else(invalid)?;
        self.queues.wait(&rows.last)?;
        let shared = self.shared()?;
        for group in 0..rows.numbers.len() {
            shared.picked(round, group).synchronize()?;
        }
        let mut records =
            self.records(&rows.rows, |row| Shared::record(round, rows.places[row]))?;
        for &row in &rows.drawn {
            if self.is_lost(rows.rows[row])? {
                records[row] = drawn_nothing();
            }
        }
        rows.collected.store(true, Ordering::Relaxed);
        Ok(records)
    }

    /// The records at `at`, once the passes that wrote them have ended.
    fn records(
        &self,
        rows: &[Owner],
        at: impl Fn(usize) -> usize,
    ) -> Result<Vec<[u32; 4]>, EngineError> {
        let shared = self.shared()?;
        // every stage before the last sent its fault words before it handed its rows on
        for faults in &shared.faults {
            faults.settle(&shared.known)?;
        }
        let none = GreedyPickRepr::of_row(&[f32::NAN]);
        let none = [none.token, none.candidates, none.value, none.reserved];
        let words = shared.records.as_slice();
        let mut records = Vec::with_capacity(rows.len());
        for (row, &owner) in rows.iter().enumerate() {
            let words = words[at(row)..][..RECORD].as_chunks::<4>().0;
            let record = std::array::from_fn(|word| u32::from_le_bytes(words[word]));
            records.push(if self.is_lost(owner)? { none } else { record });
        }
        Ok(records)
    }

    /// Run a round alone and answer its greedy picks. Its scores stand until the next round or prompt.
    ///
    /// # Errors
    /// As [`Self::submit`] and [`Self::collect`].
    pub fn step(&mut self, rows: &[SpanRow]) -> Result<Vec<[u32; 4]>, EngineError> {
        self.queue_round(rows, &[], 0, (false, true, false))?;
        if let Some(round) = &self.rounds[0] {
            self.kept = Kept {
                rows: round.rows.clone(),
                places: round.places.clone(),
            };
        }
        self.collect(0)
    }

    /// The draws from kept rows, as the words of `SampledPickRepr`.
    ///
    /// # Errors
    /// A row that was not kept, or a card's refusal.
    pub fn sampled(
        &mut self,
        picks: &[(u32, SamplingParamsRepr)],
    ) -> Result<Vec<[u32; 4]>, EngineError> {
        self.compute_late()?;
        let mut placed = Vec::with_capacity(picks.len());
        for &(row, params) in picks {
            let place = self.kept.places.get(row as usize).ok_or_else(invalid)?;
            placed.push((*place as u32, params));
        }
        let (sampler, stream) = self.sampler.as_ref().ok_or_else(invalid)?;
        let width = MODEL.vocabulary as u32;
        let mut records = sampler.pick(&held(stream), &self.shared()?.kept, width, &placed)?;
        for (record, &(row, _)) in records.iter_mut().zip(picks) {
            if self.is_lost(self.kept.rows[row as usize])? {
                *record = drawn_nothing();
            }
        }
        Ok(records)
    }

    /// Compute the scores that the last call left out, if it did.
    fn compute_late(&self) -> Result<(), EngineError> {
        self.late
            .ask(|rows| self.queue_last(move |stage| stage.card.score_late(rows)))
    }

    /// The scores of a kept row, the suppressed tokens at negative infinity. No number in a row whose seat has none.
    ///
    /// # Errors
    /// A row that was not kept, or a card's refusal.
    pub fn scores(&self, row: usize) -> Result<Vec<f32>, EngineError> {
        self.compute_late()?;
        let place = self.kept.places.get(row).ok_or_else(invalid)?;
        if self.is_lost(self.kept.rows[row])? {
            return Ok(vec![f32::NAN; MODEL.vocabulary]);
        }
        let mut bytes = vec![0; SCORES];
        let kept = self.shared()?.kept.view(place * SCORES, SCORES)?;
        kept.read(&mut bytes)?;
        let words = bytes.as_chunks::<4>().0;
        Ok(words.iter().map(|word| f32::from_le_bytes(*word)).collect())
    }
}

/// Prompts.
impl NanoSpan {
    /// Consume prompt chunks, a seat each. Rows of several seats share a pass, and the passes overlap across the stages and
    /// with those of the call before. `scored` names the chunks whose last row's scores are asked for, in ascending order:
    /// they are kept as rows 0, 1 and so on.
    ///
    /// Without a `budget` it waits for them, or for the first stage where none are asked for. Under one it gives every stage
    /// a walk of that length behind the rounds that were submitted, waits for the first stage's, and answers `true` while the
    /// stages are not through: nothing is committed then, and the same call goes on from there. More chunks than
    /// [`Self::copies`] run without a budget.
    ///
    /// Any other call gives it up, but for one that names no seat of a call of wide passes: that one stands until the other
    /// is through, keeps what it has run, and does nothing when it is asked for before.
    ///
    /// # Errors
    /// Tokens or positions that the seats do not take next, before any work. A later failure ends the span.
    pub fn prompt(
        &mut self,
        chunks: &[SeatRows<'_>],
        scored: &[usize],
        budget: Option<Duration>,
    ) -> Result<bool, EngineError> {
        self.queues.standing()?;
        let asked = Instant::now();
        let budget = budget.filter(|budget| *budget < NOBODY_WAITS);
        let budget = budget.filter(|_| chunks.len() <= self.copies());
        if !self.is_open(chunks, scored) {
            if self.is_held(chunks, scored) {
                if self.call.is_some() {
                    return Ok(true);
                }
                self.take_up()?;
            } else {
                if self.stands_beside(chunks) {
                    self.set_aside()?;
                } else {
                    self.give_up()?;
                }
                self.leave_held(|seat| chunks.iter().any(|chunk| chunk.seat == seat))?;
                self.open_call(chunks, scored, budget.is_some())?;
            }
        }
        if budget.is_none() {
            self.walk(None)?;
            let stage = if scored.is_empty() {
                0
            } else {
                self.walks.0.len() - 1
            };
            self.queues.wait(&self.walks.0[stage..=stage])?;
        } else if !self.is_through()? {
            // a call that the first stage has handed on waits for the others, and no walk piles up behind theirs
            if self.walks.1 == self.groups && self.is_handed_on()? {
                self.queues.wait(&self.walks.0)?;
            }
            if !self.is_through()? {
                self.walk(budget.map(|budget| (budget, asked)))?;
                // the driver's next round would stand behind the first stage's walk
                self.queues.wait(&self.walks.0[..1])?;
            }
            if !self.is_through()? {
                return Ok(true);
            }
        }
        self.commit()?;
        Ok(false)
    }

    /// Whether every stage has the room for consecutive rows of a seat from position `first` on, in whatever passes they run.
    /// The host asks before a word has any effect, because a stage that refuses its pass ends the span for every seat.
    #[must_use]
    pub fn takes(&self, first: usize, rows: usize) -> bool {
        self.rooms.iter().all(|room| room.takes(first, rows))
    }

    /// The most chunks of a call that may stop.
    #[must_use]
    pub const fn copies(&self) -> usize {
        // a wide pass that stands has its own
        if self.slices > 1 {
            self.copies.count().saturating_sub(HELD_COPIES)
        } else {
            self.copies.count()
        }
    }

    /// The greedy picks of the kept rows of the last prompt call.
    ///
    /// # Errors
    /// The failure of a card.
    pub fn prompt_picks(&self) -> Result<Vec<[u32; 4]>, EngineError> {
        let places = &self.kept.places;
        self.records(&self.kept.rows, |row| Shared::record(PROMPTS, places[row]))
    }

    /// Whether a prompt call that is not committed names the seat.
    #[must_use]
    pub fn reads(&self, seat: usize) -> bool {
        let held = self.held.as_ref().map(|held| &held.call);
        let calls = self.call.iter().chain(held);
        let mut chunks = calls.flat_map(|call| &call.chunks);
        chunks.any(|chunk| chunk.life.seat == seat)
    }

    /// Give up the prompt call that names the seat. Its next prompt runs from its first pass.
    ///
    /// # Errors
    /// The failure of a stage.
    pub fn leave_prompt(&mut self, seat: usize) -> Result<(), EngineError> {
        if self.call.as_ref().is_some_and(|call| call.names(seat)) {
            self.give_up()?;
        }
        self.leave_held(|own| own == seat)
    }

    /// Whether the call is one that stopped, which the next [`Self::prompt`] goes on with.
    #[must_use]
    pub fn goes_on(&self, chunks: &[SeatRows<'_>], scored: &[usize]) -> bool {
        self.is_open(chunks, scored) || self.is_held(chunks, scored)
    }

    fn is_open(&self, chunks: &[SeatRows<'_>], scored: &[usize]) -> bool {
        let call = self.call.as_ref();
        call.is_some_and(|call| self.is_same(call, chunks, scored))
    }

    fn is_held(&self, chunks: &[SeatRows<'_>], scored: &[usize]) -> bool {
        let held = self.held.as_ref();
        held.is_some_and(|held| self.is_same(&held.call, chunks, scored))
    }

    /// Whether the open call is one of wide passes that may stand while a call over `chunks` runs.
    fn stands_beside(&self, chunks: &[SeatRows<'_>]) -> bool {
        let stands = |call: &Call| {
            call.wide && call.walks && !chunks.iter().any(|chunk| call.names(chunk.seat))
        };
        self.held.is_none() && self.call.as_ref().is_some_and(stands)
    }

    /// Let the open call stand behind the next one.
    fn set_aside(&mut self) -> Result<(), EngineError> {
        let call = self.call.take().ok_or_else(invalid)?;
        let passes = call.passes.clone();
        let mut rest = self.queues.ask(move |stage| Ok(stage.set_aside(&passes)))?;
        let rest = rest.pop().ok_or_else(invalid)?;
        self.held = Some(Held { call, rest });
        Ok(())
    }

    /// Open the held call again, with the passes that it has still to end under new numbers.
    fn take_up(&mut self) -> Result<(), EngineError> {
        let Held { mut call, rest } = self.held.take().ok_or_else(invalid)?;
        let first = self.passes;
        self.passes += rest.len();
        let opens = rest.iter().flatten().any(|run| run.walks.is_some());
        for chunk in &mut call.chunks {
            // the pass that began before stands behind every number that is left
            let begins = if opens { first } else { 0 };
            chunk.passes = [begins, self.passes.saturating_sub(1)];
            chunk.copies.ends_in(chunk.passes[1]);
        }
        call.passes = first..self.passes;
        self.call = Some(call);
        self.queues.push_all(move |stage| {
            stage.passes.add(rest.iter().cloned());
            Ok(())
        })?;
        Ok(())
    }

    /// Forget the held call where it names such a seat, which stands again where it stood before it.
    fn leave_held(&mut self, seat: impl Fn(usize) -> bool) -> Result<(), EngineError> {
        let named = |held: &mut Held| held.call.chunks.iter().any(|own| seat(own.life.seat));
        let Some(held) = self.held.take_if(named) else {
            return Ok(());
        };
        let seats: Vec<_> = held.call.chunks.iter().map(|own| own.life.seat).collect();
        self.queues.push_all(move |stage| {
            let session = &mut stage.card.session;
            seats.iter().for_each(|&seat| session.give_shadow(seat));
            Ok(())
        })?;
        Ok(())
    }

    fn is_same(&self, call: &Call, chunks: &[SeatRows<'_>], scored: &[usize]) -> bool {
        let same = |(index, (own, chunk)): (usize, (&Chunk, &SeatRows<'_>))| {
            (own.life.seat, own.start) == (chunk.seat, self.position(chunk.seat))
                && own.scores == scored.contains(&index)
                && *own.tokens == *chunk.tokens
        };
        let pairs = call.chunks.iter().zip(chunks);
        call.chunks.len() == chunks.len() && pairs.enumerate().all(same)
    }

    /// Whether the open call may be answered: every stage ended the passes whose scores are asked for, and the first stage
    /// ended them all. The later stages end the rest in the walks of the calls behind it.
    fn is_through(&self) -> Result<bool, EngineError> {
        let lane = &self.shared()?.prompts;
        let [first, last] = [0, self.queues.len() - 1].map(|stage| lane.ended(stage));
        let mut chunks = self.call.iter().flat_map(|call| &call.chunks);
        Ok(chunks.all(|chunk| chunk.passes[1] < if chunk.scores { last } else { first }))
    }

    /// Whether the first stage ended every pass of the open call.
    fn is_handed_on(&self) -> Result<bool, EngineError> {
        let first = self.shared()?.prompts.ended(0);
        let mut chunks = self.call.iter().flat_map(|call| &call.chunks);
        Ok(chunks.all(|chunk| chunk.passes[1] < first))
    }

    /// Let every stage walk its prompt passes behind what it has queued.
    fn walk(&mut self, budget: Option<(Duration, Instant)>) -> Result<(), EngineError> {
        self.late.leave();
        let walks = self.queues.push_all(move |stage| stage.walk(budget))?;
        self.walks = (walks, self.groups);
        Ok(())
    }

    fn open_call(
        &mut self,
        chunks: &[SeatRows<'_>],
        scored: &[usize],
        walks: bool,
    ) -> Result<(), EngineError> {
        // the word of a pick is a decode row's alone
        let known = |token: &RowToken| !matches!(token, RowToken::Word(_)) && token.admits();
        let rounds = self.rounds.iter().flatten();
        let live = rounds.filter(|round| round.is_live());
        let busy: Vec<_> = live
            .flat_map(|round| &round.rows)
            .map(|owner| owner.life.seat)
            .chain(self.tries.seats())
            .collect();
        let named =
            scored.is_sorted_by(|a, b| a < b) && scored.iter().all(|&chunk| chunk < chunks.len());
        if chunks.is_empty() || !named || scored.len() > PROMPT_ROWS {
            return Err(invalid());
        }
        let mut open = Vec::with_capacity(chunks.len());
        for (index, chunk) in chunks.iter().enumerate() {
            let (life, start) = (self.life(chunk.seat)?, self.position(chunk.seat));
            let twice = chunks[..index].iter().any(|other| other.seat == chunk.seat);
            let fits = chunk.tokens.len() <= self.window.saturating_sub(start)
                && self.takes(start, chunk.tokens.len());
            let known = !chunk.tokens.is_empty() && chunk.tokens.iter().all(known);
            if twice || !fits || !known || busy.contains(&chunk.seat) {
                return Err(invalid());
            }
            open.push(Chunk {
                life,
                start,
                tokens: chunk.tokens.into(),
                scores: scored.contains(&index),
                left: Vec::new(),
                read: None,
                passes: [0; 2],
                copies: pages::ChunkCopies::default(),
            });
        }
        let held = self.held.iter().flat_map(|held| &held.call.chunks);
        let held = held.flat_map(|chunk| chunk.copies.all()).collect();
        self.copies.hand_out(&mut open, walks, held);
        let spans: Vec<_> = open
            .iter()
            .map(|chunk| chunk.start..chunk.start + chunk.tokens.len())
            .collect();
        let rows = spans.iter().map(Range::len).sum();
        // a call that asks for no scores has another behind it, and their passes overlap as those of one long call
        let width = if scored.is_empty() {
            self.block_rows
        } else {
            pass_rows(rows, self.queues.len(), self.block_rows)
        };
        // the rows of a lone chunk read the experts of several blocks at once, where no other pass has their places
        let wide = match &spans[..] {
            [rows] if self.slices > 1 && self.held.is_none() => {
                slices(rows.clone(), self.block_rows)
            }
            _ => Vec::new(),
        };
        let several = wide.len() > 1;
        let pieces = if several {
            let start = spans[0].start;
            let pass = |cuts: &[Range<usize>]| {
                let rows = cuts[0].start - start..cuts[cuts.len() - 1].end - start;
                (vec![Piece { chunk: 0, rows }], cuts.len() > 1)
            };
            wide.chunks(self.slices).map(pass).collect()
        } else {
            let blocks = packed(&spans, width).into_iter();
            blocks.map(|pass| (pass, false)).collect::<Vec<_>>()
        };
        let ends = |(own, _): &(Vec<Piece>, bool)| {
            let end = |piece: &Piece| (piece.chunk, piece.rows.end);
            own.iter().map(end).collect::<Vec<_>>()
        };
        let slices = wide.iter().filter(|_| several);
        let slices = slices.map(|cut| (0, cut.end - spans[0].start));
        let ends: Vec<_> = pieces.iter().flat_map(ends).chain(slices).collect();
        self.head_follows(&mut open, &ends);
        let first = self.passes;
        let mut passes: Vec<Pass> = Vec::new();
        for (pieces, wide) in pieces {
            let number = first + passes.len();
            let run = |piece: Piece| {
                let chunk = &mut open[piece.chunk];
                let (opens, ends) = (piece.rows.start == 0, piece.rows.end == chunk.tokens.len());
                if opens {
                    chunk.passes[0] = number;
                }
                chunk.passes[1] = number;
                let place = scored.iter().position(|&scored| scored == piece.chunk);
                let left = chunk
                    .left
                    .iter()
                    .filter(|(row, _)| piece.rows.contains(row));
                let left = left.map(|(row, own)| (row - piece.rows.start, own.clone()));
                let before = |start: usize| {
                    let row = start.checked_sub(1)?;
                    let left = chunk.left.iter().find(|(own, _)| *own == row);
                    left.map(|(_, own)| own.clone())
                };
                let read = chunk.read.as_ref().map(|read| match piece.rows.start {
                    0 => read.clone(),
                    start => before(start),
                });
                Run {
                    read,
                    start: chunk.start,
                    walks: chunk.copies.walks.filter(|_| opens),
                    keeps: chunk.copies.keeps_in(&piece.rows, number),
                    life: chunk.life,
                    left: left.collect(),
                    tokens: Arc::clone(&chunk.tokens),
                    rows: piece.rows,
                    scores: place.filter(|_| ends).map(Shared::prompt_place),
                    adopts: false,
                    wide,
                }
            };
            passes.push(pieces.into_iter().map(run).collect());
        }
        self.passes += passes.len();
        self.call = Some(Call {
            chunks: open,
            passes: first..self.passes,
            walks,
            wide: several,
        });
        self.queues.push_all(move |stage| {
            stage.passes.add(passes.iter().cloned());
            Ok(())
        })?;
        Ok(())
    }

    /// Let the head read the chunks that ask for it: the last row of each cut that ends at one of the `ends`, each of a chunk and
    /// behind so many of its rows, leaves its readout for the first row of the next.
    fn head_follows(&mut self, open: &mut [Chunk], ends: &[(usize, usize)]) {
        for (index, chunk) in open.iter_mut().enumerate() {
            let rows = chunk.tokens.len();
            let seat = chunk.life.seat;
            chunk.left = self.drafts.left(seat, rows);
            chunk.read = self.drafts.reads.remove(&seat);
            if chunk.read.is_none() {
                continue;
            }
            let own = ends.iter().filter(|(of, end)| *of == index && *end < rows);
            let own: BTreeSet<_> = own.map(|(_, end)| end - 1).collect();
            // a cut without a place has its next row beside zeros
            let places = self.readouts(own.len(), 0);
            chunk.left.extend(own.into_iter().zip(places));
        }
    }

    /// The seats of the open call stand behind its rows.
    fn commit(&mut self) -> Result<(), EngineError> {
        let call = self.call.take().ok_or_else(invalid)?;
        for chunk in &call.chunks {
            let (seat, last) = (chunk.life.seat, chunk.passes[1]);
            {
                let mut seats = self.seats()?;
                seats[seat].position += chunk.tokens.len();
                seats[seat].behind = last + 1;
            }
            self.copies.commit(chunk);
            if call.walks {
                self.queues
                    .push_all(move |stage| stage.commit(seat, last))?;
            }
        }
        let scored = call.chunks.iter().filter(|chunk| chunk.scores);
        let rows: Vec<_> = scored.map(|chunk| chunk.life.into()).collect();
        if !rows.is_empty() {
            self.shared()?.picked(PROMPTS, 0).synchronize()?;
        }
        self.kept = Kept {
            places: (0..rows.len()).map(Shared::prompt_place).collect(),
            rows,
        };
        *self.late.pending() = 0;
        Ok(())
    }

    /// Give up the open call. The seats stand where they stood before it.
    fn give_up(&mut self) -> Result<(), EngineError> {
        let Some(call) = self.call.take() else {
            return Ok(());
        };
        let seats = call
            .chunks
            .iter()
            .map(|chunk| (chunk.life.seat, chunk.passes[0]));
        let (passes, seats) = (call.passes, seats.collect::<Vec<_>>());
        self.queues.push_all(move |stage| {
            stage.give_up(&passes, &seats);
            Ok(())
        })?;
        Ok(())
    }
}

#[cfg(test)]
pub(in crate::nano_arena) mod tests {
    use super::*;
    use crate::nano_attention::PICKS;
    use crate::nano_seats::record_layout;

    /// A reader that arrives during the stage cannot observe the preceding scores or start another calculation.
    /// Mutation: mark the rows ready and release the lock before the stage completes.
    #[test]
    fn late_scores_are_published_after_the_stage() {
        let mut late = Late {
            short: 4,
            ..Late::default()
        };
        assert!(!late.keeps(4));
        late.ask(|rows| {
            assert_eq!(rows, 4);
            assert!(matches!(
                late.rows.try_lock(),
                Err(std::sync::TryLockError::WouldBlock)
            ));
            Ok(())
        })
        .unwrap();
        late.ask(|_| panic!("the same rows were already scored"))
            .unwrap();
        assert!(late.keeps(3));
        assert!(!late.keeps(2));
        assert!(late.ask(|_| Err(invalid())).is_err());
        assert!(late.ask(|_| panic!("obsolete scores")).is_err());
        assert!(late.keeps(2));
        assert!(!late.keeps(1));
        late.leave();
        assert!(late.ask(|_| panic!("another pass ran")).is_err());
        assert!(late.keeps(1));
        assert!(late.keeps(5));
    }

    /// More rows or fewer stages make wider passes, none is wider than a block, and a short prompt stays one pass.
    #[test]
    fn a_wave_widens_with_its_run() {
        let passes = |rows: usize, stages| rows.div_ceil(pass_rows(rows, stages, 2048));
        assert_eq!(passes(39, 4), 1);
        assert_eq!(passes(1024, 4), 4);
        assert!(passes(1024, 2) < passes(1024, 4));
        assert!(passes(32_768, 4) > passes(8192, 4));
        for stages in 1..=4 {
            for most in [256, 1024, 2048] {
                let widths =
                    [1, 39, 64, 1000, 2049, 32_768].map(|rows| pass_rows(rows, stages, most));
                assert!(widths.iter().all(|width| (1..=most).contains(width)));
            }
        }
    }

    pub(in crate::nano_arena) const SEATS: usize = 4;
    /// The blocks of a seat, for the longest of [`LONG`] and the rows behind it.
    pub(in crate::nano_arena) const WINDOW: usize = 1128;
    /// The prompts of the seats, chunk by chunk, and the decode rows behind them.
    const PROMPTS: [&[usize]; SEATS] = [&[39], &[700], &[1], &[1700, 900]];
    const ROWS: usize = 6;

    /// [`sliced_targets`] whose prompts run a block at a time.
    fn targets(ends: &[&[usize]]) -> Vec<NanoSpan> {
        let ends: Vec<_> = ends.iter().map(|&ends| (ends, 1)).collect();
        sliced_targets(&ends)
    }

    /// The first layers of the target on the cards of the stages that end at the first of each pair, whose prompt passes have
    /// up to the second's slices, each target from one reading. A machine with fewer cards runs the spans that it has cards
    /// for.
    fn sliced_targets(ends: &[(&[usize], usize)]) -> Vec<NanoSpan> {
        targets_with_copies(ends, crate::nano_arena::NanoCopies::default())
    }

    fn targets_with_copies(
        ends: &[(&[usize], usize)],
        copies: crate::nano_arena::NanoCopies,
    ) -> Vec<NanoSpan> {
        use crate::nano_arena::tests::retained_target;
        use crate::nano_arena::{NanoSeatPlan, NanoTargetUpload};
        use tenta_execution_artifact as artifact;
        let original = retained_target("MXFP4");
        let (model, produced) = (original.model().unwrap(), original.produced().unwrap());
        let manifest = produced.manifest();
        let source = artifact::AdmittedSourceDescriptor {
            identity: model.source_artifact_hash().unwrap(),
            length: model.source_artifact_length(),
        };
        let context = artifact::ResidentMetadataContext {
            profile: artifact::resident_profiles()
                .unwrap()
                .iter()
                .find(|profile| profile.name == artifact::NEMOCHONK_PROFILE_NAME)
                .unwrap(),
            manifest: Some(manifest),
            admitted_source: &source,
            expected_model_snapshot: &manifest.model_snapshot_hash,
            expected_binding_schema: &artifact::BindingSchemaExpectation {
                id: manifest.binding_schema_id.clone(),
                version: manifest.binding_schema_version,
                hash: manifest.binding_schema_hash.clone(),
            },
        };
        let driver = crate::driver::Driver::load().unwrap();
        let present = driver.device_count().unwrap() as usize;
        let ends = ends.iter().filter(|(ends, _)| ends.len() <= present);
        let most = ends.clone().map(|(ends, _)| ends.len()).max().unwrap();
        eprintln!("spans of up to {most} stages on {present} cards");
        let cards: Vec<_> = (0..most).map(|n| driver.open(n as u32).unwrap()).collect();
        let mut uploads: Vec<_> = ends
            .map(|&(ends, slices)| {
                let cards = &cards[..ends.len()];
                let free: Vec<_> = cards.iter().map(|c| c.free_memory().unwrap()).collect();
                let plan = NanoSeatPlan {
                    coded_prompt: true,
                    // The serving plan only turns banks for exact decode inputs.
                    coded_turns: !copies.turned,
                    copies,
                    tries: true,
                    ends: Some(ends.to_vec()),
                    slices,
                    places: NanoSeatPlaces {
                        seats: SEATS,
                        window: WINDOW,
                        blocks: SEATS * WINDOW,
                        copies: 2 * SEATS + HELD_COPIES,
                        grows: false,
                    },
                };
                let address = manifest.content_address().unwrap();
                let metadata = produced.metadata();
                NanoTargetUpload::open(&context, &address, metadata, cards, &free, u64::MAX, plan)
                    .unwrap()
            })
            .collect();
        produced
            .upload::<tenta_serving::ServingRefusal>(model, |chunk| {
                if chunk.component != artifact::COMPONENT_METADATA {
                    for upload in &mut uploads {
                        let (at, bytes) = (chunk.offset, chunk.bytes);
                        upload.put(chunk.component, at, bytes, &chunk.hash).unwrap();
                    }
                }
                Ok(())
            })
            .unwrap();
        uploads
            .into_iter()
            .map(|upload| upload.finish(manifest).unwrap())
            .collect()
    }

    /// The token of a seat at a position, whatever road brings it there.
    fn token(seat: usize, at: usize) -> u32 {
        ((at + 1) * (7919 + 2 * seat) % 100_000 + 5) as u32
    }

    fn row(span: &NanoSpan, seat: usize) -> SpanRow {
        let position = span.position(seat);
        SpanRow {
            seat,
            position,
            token: SpanToken::Id(token(seat, position)),
        }
    }

    fn tokens(span: &NanoSpan, seat: usize, rows: usize) -> Vec<RowToken> {
        let start = span.position(seat);
        (start..start + rows)
            .map(|at| RowToken::Id(token(seat, at)))
            .collect()
    }

    /// Every seat starts again, its blocks scattered over the cache.
    fn start(span: &mut NanoSpan) {
        for seat in 0..SEATS {
            assert!(matches!(span.take(seat).unwrap(), PageTake::Taken(_)));
            let blocks: Vec<_> = (0..WINDOW)
                .rev()
                .map(|n| (n * SEATS + seat) as u32)
                .collect();
            span.place_seat(seat, &blocks).unwrap();
            span.reset(seat).unwrap();
        }
    }

    /// The streams behind two more rows of the seats, each alone. They read every state and every cached row of the seat.
    fn ends(span: &mut NanoSpan, seats: impl Iterator<Item = usize> + Clone) -> Vec<Vec<u8>> {
        let mut ends = Vec::new();
        for seat in seats.clone().chain(seats) {
            span.step(&[row(span, seat)]).unwrap();
            assert!(!span.is_sick(span.life(seat).unwrap()).unwrap());
            let streams = span.ask(|session| {
                let streams = session.streams(NanoSession::decode_pass(1))?;
                let mut bytes = vec![0; STREAMS];
                streams.view(0, STREAMS)?.read(&mut bytes)?;
                Ok(bytes)
            });
            ends.extend(streams.unwrap().pop());
        }
        ends
    }

    /// Ask for one row's scores after a greedy step, then repeat the same
    /// step with eager scoring. The screen must leave both the winning
    /// record and every score unchanged, even after a refused step.
    #[test]
    #[ignore = "opens one GB10 and reads the whole Nano MXFP4 target"]
    fn a_single_step_can_supply_the_same_scores_later() {
        let copies = crate::nano_arena::NanoCopies {
            turned: true,
            spans: true,
        };
        let mut spans = targets_with_copies(&[(&[MODEL.layers], 1)], copies);
        let span = &mut spans[0];
        start(span);
        let first = row(span, 0);
        let delayed = span.step(&[first]).unwrap();
        assert_eq!(*span.late.pending(), 1);
        assert!(span.step(&[first]).is_err());
        assert_eq!(*span.late.pending(), 1);
        let bits = |span: &NanoSpan| {
            let scores = span.scores(0).unwrap();
            assert!(scores.iter().any(|score| score.is_finite()));
            scores.into_iter().map(f32::to_bits).collect::<Vec<_>>()
        };
        let scores = bits(span);
        assert_eq!(*span.late.pending(), 0);
        assert!(scores == bits(span));
        span.reset(0).unwrap();
        let eager = span.step(&[row(span, 0)]).unwrap();
        assert_eq!(*span.late.pending(), 0);
        let all = bits(span);
        let at = delayed[0][0] as usize;
        assert_eq!(scores[at], delayed[0][2]);
        assert_eq!(eager, delayed);
        assert!(scores == all);
    }

    /// Every seat on its own, one after the other, nothing cut.
    fn alone(span: &mut NanoSpan) -> Vec<Vec<u8>> {
        start(span);
        for (seat, chunks) in PROMPTS.iter().enumerate() {
            for &rows in *chunks {
                let tokens = &tokens(span, seat, rows);
                let chunk = SeatRows { seat, tokens };
                assert!(!span.prompt(&[chunk], &[], None).unwrap());
            }
            for _ in 0..ROWS {
                span.step(&[row(span, seat)]).unwrap();
            }
        }
        ends(span, 0..SEATS)
    }

    /// Write the next token of each row of a round where its pick goes. These layers have no head, so no card writes there.
    fn pick(span: &NanoSpan, round: usize, seats: &[usize]) {
        let before = (round + 1) % ROUNDS;
        // the round before reads the picks that these replace
        while span.rounds[before].is_some() && !span.done(before).unwrap() {
            std::thread::yield_now();
        }
        let places = &span.rounds[round].as_ref().unwrap().places;
        for (seat, place) in seats.iter().zip(places) {
            let next = token(*seat, span.position(*seat));
            let fed = &span.shared().unwrap().fed;
            let pick = fed.view(Shared::record(round, *place), 4).unwrap();
            pick.write(&next.to_le_bytes()).unwrap();
        }
    }

    /// The decode rounds of the first seats, one always queued behind the one that runs and reading its picks.
    #[derive(Default)]
    struct Rounds {
        submitted: usize,
        collected: usize,
        /// The seats of the round that was submitted last.
        before: Vec<usize>,
    }

    /// What passes of one, two and three rows would take where one, two and three groups are the best cut of three rows.
    const CUTS: [[f32; 3]; 3] = [[1.0, 1.0, 1.0], [1.0, 1.0, 9.0], [1.0, 8.0, 27.0]];

    impl Rounds {
        /// Submit a round where one is left, its rows in another order and other groups than those of the round before, and
        /// collect that one.
        fn go_on(&mut self, span: &mut NanoSpan) {
            if self.submitted < ROWS {
                let round = self.submitted % ROUNDS;
                let seats: Vec<_> = (0..SEATS - 1)
                    .map(|n| (n + self.submitted) % (SEATS - 1))
                    .collect();
                let row = |&seat: &usize| {
                    let source = self.before.iter().position(|&before| before == seat);
                    let given = row(span, seat);
                    let picked = |source| SpanToken::Picked(source as u32);
                    SpanRow {
                        token: source.map_or(given.token, picked),
                        ..given
                    }
                };
                let rows: Vec<_> = seats.iter().map(row).collect();
                let (stages, cut) = (span.queues.len(), self.submitted % CUTS.len());
                span.times = PassTimes::of(&[1, 2, 3], &vec![CUTS[cut].to_vec(); stages]);
                *held(&span.shared().unwrap().rounds) = RoundTimes::default();
                span.submit(&rows, &[], round).unwrap();
                let groups = span.rounds[round].as_ref().unwrap().numbers.len();
                assert_eq!(groups, if stages > 1 { cut + 1 } else { 1 });
                pick(span, round, &seats);
                (self.submitted, self.before) = (self.submitted + 1, seats);
            }
            let behind = self.submitted < ROWS && self.submitted - self.collected < ROUNDS;
            if self.collected < self.submitted && !behind {
                span.collect(self.collected % ROUNDS).unwrap();
                self.collected += 1;
            }
        }
    }

    /// The short prompts in one call, then the long one beside the others' decode rounds, every call cut by `budget`.
    fn together(span: &mut NanoSpan, budget: Option<Duration>) -> Vec<Vec<u8>> {
        start(span);
        let short: Vec<_> = (0..SEATS - 1)
            .map(|seat| tokens(span, seat, PROMPTS[seat][0]))
            .collect();
        let chunks: Vec<_> = short
            .iter()
            .enumerate()
            .map(|(seat, tokens)| SeatRows { seat, tokens })
            .collect();
        let mut turns = [0; 2];
        while span.prompt(&chunks, &[1], budget).unwrap() {
            assert_eq!(span.position(0), 0, "a stopped call commits nothing");
            turns[0] += 1;
        }
        let long = SEATS - 1;
        if budget.is_some() {
            // a call that is given up leaves no trace
            let other = [RowToken::Id(7); 900];
            let other = SeatRows {
                seat: long,
                tokens: &other,
            };
            assert!(span.prompt(&[other], &[0], budget).unwrap());
        }
        let mut rounds = Rounds::default();
        for &rows in PROMPTS[long] {
            let tokens = &tokens(span, long, rows);
            let chunk = SeatRows { seat: long, tokens };
            loop {
                rounds.go_on(span);
                if !span.prompt(&[chunk], &[], budget).unwrap() {
                    break;
                }
                turns[1] += 1;
            }
        }
        eprintln!(
            "{} stages, {budget:?} a walk: {turns:?} walks",
            span.queues.len()
        );
        // three stages may be through before a long walk ends
        let stops = budget.is_some_and(|budget| budget <= Duration::from_millis(5));
        assert!(turns.iter().all(|&turns| turns > 0) || !stops);
        assert!(turns == [0; 2] || budget.is_some());
        while rounds.collected < ROWS {
            rounds.go_on(span);
        }
        for _ in 0..ROWS {
            span.step(&[row(span, long)]).unwrap();
        }
        ends(span, 0..SEATS)
    }

    /// Cards that share eight layers leave the bits of one card that runs every seat alone, whatever runs beside a seat:
    /// chunks of other seats in its call, rounds of other seats between the walks of its prompt, each of any length, and a
    /// prompt that was given up. So does one card. Cards are lent from the first three that the driver names.
    #[test]
    #[ignore = "opens cards 0 to 2 and reads the retained Nano MXFP4 target"]
    fn a_span_leaves_one_cards_bits() {
        let mut targets = targets(&[&[8], &[4, 8], &[2, 5, 8]]);
        // they give every seat one block, so they come before the seats that take more
        for span in &mut targets {
            span.first_passes().unwrap();
        }
        let whole = alone(&mut targets[0]);
        let finite = |row: &Vec<u8>| {
            let mut values = row.as_chunks::<4>().0.iter();
            values.all(|b| f32::from_le_bytes(*b).is_finite())
        };
        assert!(whole.iter().all(finite));
        assert!((1..whole.len()).all(|n| !whole[..n].contains(&whole[n])));
        for span in &mut targets {
            let stages = span.queues.len();
            let mut nothing = RoundTimes::default();
            let lone = span.times.groups((1, 32), (stages, 4), Some(&mut nothing));
            assert_eq!(lone, 1);
            assert!(alone(span) == whole, "seats alone over {stages} stages");
            for ms in [None, Some(0), Some(5), Some(20)] {
                let budget = ms.map(Duration::from_millis);
                let ends = together(span, budget);
                let wrong: Vec<_> = (0..ends.len()).filter(|&n| ends[n] != whole[n]).collect();
                assert!(
                    wrong.is_empty(),
                    "rows {wrong:?} over {stages} stages, {ms:?} ms a walk"
                );
            }
        }
        assert!(1700 / pass_rows(1700, 2, targets[0].block_rows()) > 1);
    }

    /// The chunks of prompts that pass a block. They end before, at and behind the ends of blocks, on both sides of the start of
    /// the selection, and with one row behind the last block.
    const LONG: [&[usize]; SEATS] = [&[8300, 2100], &[2047, 3], &[6145], &[1000, 16_900, 40]];

    /// The seats one after the other, each with decode rows between its chunks. With `counts` the passes that each chunk took.
    pub(in crate::nano_arena) fn long(
        span: &mut NanoSpan,
        mut counts: Option<&mut Vec<usize>>,
    ) -> Vec<Vec<u8>> {
        start(span);
        for (seat, chunks) in LONG.iter().enumerate() {
            for &rows in *chunks {
                let tokens = &tokens(span, seat, rows);
                let before = span.passes;
                let chunk = SeatRows { seat, tokens };
                assert!(!span.prompt(&[chunk], &[0], None).unwrap());
                if let Some(counts) = &mut counts {
                    counts.push(span.passes - before);
                }
                span.step(&[row(span, seat)]).unwrap();
            }
        }
        ends(span, 0..SEATS)
    }

    /// A pass whose slices read the experts together leaves the bits of its blocks alone, the state and the cache of every
    /// layer among them, for prompts that end anywhere in a block, and behind it a seat that lost its numbers on the way is
    /// lost alone.
    #[test]
    #[ignore = "opens card 0 and reads the retained Nano MXFP4 target"]
    fn a_wide_pass_leaves_the_bits_of_its_blocks() {
        let mut targets = sliced_targets(&[(&[8], 1), (&[8], 2), (&[8], 4), (&[8], 8)]);
        let blocks = long(&mut targets[0], None);
        assert!((1..blocks.len()).all(|n| !blocks[..n].contains(&blocks[n])));
        // the passes of each chunk of [`LONG`] in slices of a block
        let passes = [
            [3, 1, 1, 1, 2, 1, 5, 1],
            [2, 1, 1, 1, 1, 1, 3, 1],
            [1, 1, 1, 1, 1, 1, 2, 1],
        ];
        for (span, passes) in targets[1..].iter_mut().zip(passes) {
            let mut counts = Vec::new();
            assert!(long(span, Some(&mut counts)) == blocks, "{passes:?}");
            assert_eq!(counts, passes);
            let healthy = shared(span, None, None);
            start(span);
            span.settle().unwrap();
            let spoil = |stage: &mut Stage| stage.card.session.seats().spoil(3);
            let job = span.queues.push(0, spoil).unwrap();
            span.queues.wait(&[job]).unwrap();
            let own = &tokens(span, 3, 5000);
            let chunk = SeatRows {
                seat: 3,
                tokens: own,
            };
            assert!(!span.prompt(&[chunk], &[0], None).unwrap());
            span.settle().unwrap();
            assert!(span.is_sick(span.life(3).unwrap()).unwrap());
            assert!(shared(span, None, None) == healthy);
        }
    }

    /// What runs beside the long prompt of the last seat while it stands: prompt calls of others, and the first seat's rows.
    const BESIDE: [&[(usize, usize)]; 3] = [&[(1, 700), (2, 1300)], &[(1, 3000)], &[(2, 40)]];

    /// A prompt of 9,000 rows in calls of `budget`, and between them a row of the first seat and the calls of [`BESIDE`], each
    /// under the budget too. Without one everything runs one after the other.
    pub(in crate::nano_arena) fn beside(
        span: &mut NanoSpan,
        budget: Option<Duration>,
    ) -> Vec<Vec<u8>> {
        start(span);
        let first = &tokens(span, 0, 39);
        let first = SeatRows {
            seat: 0,
            tokens: first,
        };
        assert!(!span.prompt(&[first], &[], None).unwrap());
        let (long, mut rows) = (SEATS - 1, 0);
        let mut decode = |span: &mut NanoSpan| {
            if rows < 60 {
                span.step(&[row(span, 0)]).unwrap();
                rows += 1;
            }
        };
        let whole = |span: &NanoSpan, seat: usize, rows: usize| (seat, tokens(span, seat, rows));
        let named = |own: &[(usize, Vec<RowToken>)], call: &mut dyn FnMut(&[SeatRows<'_>])| {
            let chunk = |(seat, tokens): &(usize, Vec<RowToken>)| (*seat, tokens.clone());
            let own: Vec<_> = own.iter().map(chunk).collect();
            let chunks = own.iter().map(|(seat, tokens)| SeatRows {
                seat: *seat,
                tokens,
            });
            call(&chunks.collect::<Vec<_>>());
        };
        let own = [whole(span, long, 9000)];
        if budget.is_some() {
            // a prompt that leaves while it stands behind another leaves no trace, and neither does that other
            let wrong = [(long, vec![RowToken::Id(7); 9000])];
            let other = [(2, vec![RowToken::Id(9); 900])];
            for call in [&wrong, &other] {
                named(call, &mut |chunks| {
                    assert!(span.prompt(chunks, &[0], budget).unwrap());
                });
            }
            assert!(span.held.is_some() && span.reads(long) && span.reads(2));
            span.leave_prompt(long).unwrap();
            assert!(span.held.is_none() && span.reads(2));
            span.leave_prompt(2).unwrap();
        }
        let mut calls = BESIDE.iter();
        let (mut stood, mut crossed) = (0, 0);
        let mut others = |span: &mut NanoSpan, stands: bool| {
            let Some(call) = calls.next() else { return };
            let call: Vec<_> = call.iter().map(|&(seat, n)| whole(span, seat, n)).collect();
            loop {
                let mut stops = false;
                named(&call, &mut |chunks| {
                    stops = span.prompt(chunks, &[0], budget).unwrap();
                });
                if !stops {
                    break;
                }
                crossed += 1;
                decode(span);
                if stands {
                    // the long prompt waits, and what it has run stays
                    named(&own, &mut |chunks| {
                        assert!(span.goes_on(chunks, &[0]));
                        assert!(span.prompt(chunks, &[0], budget).unwrap());
                    });
                }
            }
        };
        loop {
            let mut stops = false;
            named(&own, &mut |chunks| {
                stops = span.prompt(chunks, &[0], budget).unwrap();
            });
            if !stops {
                break;
            }
            stood += 1;
            if stood % 3 == 2 {
                others(span, true);
            }
        }
        for _ in BESIDE {
            others(span, false);
        }
        eprintln!("{budget:?} a walk: stood {stood} times, others {crossed}");
        assert!(budget.is_none() || stood > 6 && crossed > 6);
        while rows < 60 {
            span.step(&[row(span, 0)]).unwrap();
            rows += 1;
        }
        ends(span, 0..SEATS)
    }

    /// A wide pass that stops behind every step leaves the bits of one that never does, whatever runs meanwhile: rows of
    /// another seat, and prompts of others that stop too, share calls and pass a block. Those have the bits that they have alone.
    #[test]
    #[ignore = "opens card 0 and reads the retained Nano MXFP4 target"]
    fn a_wide_pass_stands_while_others_run() {
        let mut targets = sliced_targets(&[(&[8], 1), (&[8], 2), (&[8], 4), (&[8], 8)]);
        let blocks = beside(&mut targets[0], None);
        assert!((1..blocks.len()).all(|n| !blocks[..n].contains(&blocks[n])));
        for span in &mut targets[1..] {
            for ms in [None, Some(0), Some(4)] {
                let left = beside(span, ms.map(Duration::from_millis));
                assert!(left == blocks, "{} slices, {ms:?} ms", span.slices);
            }
        }
    }

    /// A wide pass that fails with steps of it on their way ends the span: whoever asks then is answered and refused, a pass that
    /// stood before it failed as one that never did, and no seat has moved.
    pub(in crate::nano_arena) fn fails(span: &mut NanoSpan, budget: Option<Duration>) {
        start(span);
        span.step(&[row(span, 1)]).unwrap();
        let own = &tokens(span, 0, 9000);
        let chunk = [SeatRows {
            seat: 0,
            tokens: own,
        }];
        if budget.is_some() {
            assert!(span.prompt(&chunk, &[0], budget).unwrap());
        }
        // under a budget of nothing each walk has one step, so only the first of them can fail
        let steps = if budget.is_some() { 0 } else { 7 };
        let fails = move |stage: &mut Stage| {
            stage.card.session.fail_slices(steps);
            Ok(())
        };
        let job = span.queues.push(0, fails).unwrap();
        span.queues.wait(&[job]).unwrap();
        let failed = (0..3).any(|_| span.prompt(&chunk, &[0], budget).is_err());
        assert!(failed, "{budget:?}");
        assert_eq!(span.position(0), 0);
        assert!(span.prompt(&chunk, &[0], budget).is_err());
        assert!(span.step(&[row(span, 1)]).is_err());
        assert!(span.settle().is_err());
    }

    /// [`fails`] over the first layers.
    #[test]
    #[ignore = "opens card 0 and reads the retained Nano MXFP4 target"]
    fn a_wide_pass_that_fails_ends_the_span() {
        for budget in [None, Some(Duration::ZERO)] {
            fails(&mut sliced_targets(&[(&[8], 4)])[0], budget);
        }
    }

    /// A prompt of so many rows, and the places inside it whose states are kept in turn.
    const KEPT_ROWS: usize = 7000;
    const KEPT_AT: [usize; 7] = [96, 2016, 2048, 2080, 4096, 6144, 6976];

    /// A prompt of the first seat alone, or under `budget` beside another seat's rows.
    fn keeps(span: &mut NanoSpan, rows: usize, kept: Option<usize>, budget: Option<Duration>) {
        start(span);
        span.keeps_at(0, kept);
        let own = &tokens(span, 0, rows);
        let chunk = [SeatRows {
            seat: 0,
            tokens: own,
        }];
        let mut stood = 0;
        while span.prompt(&chunk, &[0], budget).unwrap() {
            stood += 1;
            span.step(&[row(span, 1)]).unwrap();
        }
        assert_eq!(stood > 0, budget.is_some() && rows == KEPT_ROWS);
    }

    /// The states of prompts that end at [`KEPT_AT`], and what one of [`KEPT_ROWS`] leaves.
    pub(in crate::nano_arena) fn ended(span: &mut NanoSpan) -> [Vec<Vec<u8>>; 2] {
        let states = KEPT_AT.map(|at| {
            keeps(span, at, None, None);
            state(span, &span.page(0).unwrap())
        });
        keeps(span, KEPT_ROWS, None, None);
        let whole = leaves(span, &[0], vec![Vec::new()]);
        [states.into(), whole.concat()]
    }

    /// **The state that a wide pass keeps on its way is that of a prompt which ends there** ([`ended`]): inside a slice, at a
    /// slice's end and behind its first rows, in one walk and stopped behind every step beside another seat's rows. The prompt
    /// leaves what it does where nothing is kept.
    pub(in crate::nano_arena) fn holds_kept(
        span: &mut NanoSpan,
        [states, whole]: &[Vec<Vec<u8>>; 2],
    ) {
        for (&at, ended) in KEPT_AT.iter().zip(states) {
            for budget in [None, Some(Duration::ZERO)] {
                keeps(span, KEPT_ROWS, Some(at), budget);
                let case = format!("{at} rows, {budget:?}, {} slices", span.slices);
                assert!(span.has_kept(0, at), "{case}");
                assert!(
                    state(span, &span.kept_page(0, at).unwrap()) == *ended,
                    "{case}"
                );
                let left = leaves(span, &[0], vec![Vec::new()]).concat();
                assert!(left == *whole, "{case}");
            }
        }
    }

    /// [`holds_kept`] over the first layers.
    #[test]
    #[ignore = "opens card 0 and reads the retained Nano MXFP4 target"]
    fn a_wide_pass_keeps_the_state_of_a_row_that_it_passes() {
        let mut targets = sliced_targets(&[(&[8], 1), (&[8], 2), (&[8], 4), (&[8], 8)]);
        let ended = ended(&mut targets[0]);
        for span in &mut targets[1..] {
            holds_kept(span, &ended);
        }
    }

    /// The rows that each seat has in a call of all seats, each behind fifty rows of its own.
    const SHARED: [usize; SEATS] = [40, 300, 1, 700];

    /// All seats share a prompt call and two rounds, the second queued behind the first and reading its picks. Before them
    /// one seat may lose the numbers of its record on one stage. The streams behind the seats that still have theirs.
    fn shared(
        span: &mut NanoSpan,
        lost: Option<(usize, usize)>,
        budget: Option<Duration>,
    ) -> Vec<Vec<u8>> {
        start(span);
        for seat in 0..SEATS {
            let tokens = &tokens(span, seat, 50);
            let chunk = SeatRows { seat, tokens };
            assert!(!span.prompt(&[chunk], &[], None).unwrap());
        }
        span.settle().unwrap();
        if let Some((seat, stage)) = lost {
            let spoil = move |stage: &mut Stage| stage.card.session.seats().spoil(seat);
            let job = span.queues.push(stage, spoil).unwrap();
            span.queues.wait(&[job]).unwrap();
        }
        let is_lost = |seat: usize| lost.is_some_and(|(lost, _)| lost == seat);
        let none = GreedyPickRepr::of_row(&[f32::NAN]);
        let none = [none.token, none.candidates, none.value, none.reserved];
        let check = |picks: &[[u32; 4]], seats: &[usize], pass: &str| {
            assert_eq!(picks.len(), seats.len());
            for (pick, &seat) in picks.iter().zip(seats) {
                assert_eq!(
                    *pick == none,
                    is_lost(seat),
                    "seat {seat}, {pass}, {lost:?}"
                );
            }
        };
        let own: Vec<_> = (0..SEATS)
            .map(|seat| tokens(span, seat, SHARED[seat]))
            .collect();
        let chunks: Vec<_> = own
            .iter()
            .enumerate()
            .map(|(seat, tokens)| SeatRows { seat, tokens })
            .collect();
        let mut order: Vec<_> = (0..SEATS).collect();
        while span.prompt(&chunks, &order, budget).unwrap() {}
        // these layers have no head, whose picks a call waits for and which stand behind the words about lost seats
        span.settle().unwrap();
        check(&span.prompt_picks().unwrap(), &order, "the prompt call");
        let stages = span.queues.len();
        // a group a row, so a lost seat stands alone in its group and before, between or behind the others
        span.times = PassTimes::of(&[1, 2, 4], &vec![vec![1.0, 9.0, 81.0]; stages]);
        for round in 0..ROUNDS {
            let before = order.clone();
            order.rotate_left(round);
            let rows: Vec<_> = order
                .iter()
                .map(|&seat| {
                    let given = row(span, seat);
                    let source = before.iter().position(|&other| other == seat).unwrap();
                    let token = if round == 0 {
                        given.token
                    } else {
                        SpanToken::Picked(source as u32)
                    };
                    SpanRow { token, ..given }
                })
                .collect();
            span.submit(&rows, &[], round).unwrap();
            pick(span, round, &order);
        }
        order = (0..SEATS).collect();
        for round in 0..ROUNDS {
            order.rotate_left(round);
            check(&span.collect(round).unwrap(), &order, "a round");
        }
        ends(span, (0..SEATS).filter(|&seat| !is_lost(seat)))
    }

    /// A seat that met no number is lost alone. It stands first, between the others or last in a prompt call of all seats and
    /// in the rounds behind it, its numbers go on any stage, and the call stops at every layer or runs whole. The others
    /// keep their picks and leave the bits that they leave beside a healthy seat.
    #[test]
    #[ignore = "opens cards 0 to 2 and reads the retained Nano MXFP4 target"]
    fn a_span_loses_a_seat_without_numbers_alone() {
        let mut targets = targets(&[&[8], &[2, 5, 8]]);
        let healthy = shared(&mut targets[0], None, None);
        for span in &mut targets {
            for budget in [None, Some(Duration::ZERO)] {
                assert!(shared(span, None, budget) == healthy);
                for seat in 0..SEATS {
                    for stage in 0..span.queues.len() {
                        let left = shared(span, Some((seat, stage)), budget);
                        let others = healthy.iter().enumerate();
                        let others = others.filter(|(n, _)| n % SEATS != seat);
                        assert!(
                            left.iter().eq(others.map(|(_, end)| end)),
                            "beside seat {seat} lost on stage {stage} of {}, {budget:?}",
                            span.queues.len()
                        );
                    }
                }
            }
        }
    }

    /// The rows of a prompt behind the last multiple of 32 under its end, on both sides of every tile that the products and
    /// the recurrence cut so few rows into.
    const TAILS: [usize; 2 * SEATS] = [1, 32, 7, 8, 9, 16, 17, 31];
    /// Positions where another request may leave a seat, and how many rows of the next one come together there.
    const TURNS: [(usize, usize); 2 * SEATS] = [
        (1, 1),
        (5, 63),
        (333, 64),
        (1031, 65),
        (2047, 1),
        (2049, 129),
        (2051, 9),
        (2390, 128),
    ];

    /// Run the next chunk of each seat in one call, up to `ends`, and answer the streams behind their last rows.
    fn up_to(
        span: &mut NanoSpan,
        ends: &[(usize, usize)],
        budget: Option<Duration>,
        mut between: impl FnMut(&mut NanoSpan),
    ) -> Vec<Vec<u8>> {
        let starts: Vec<_> = ends.iter().map(|&(seat, _)| span.position(seat)).collect();
        let spans: Vec<_> = starts
            .iter()
            .zip(ends)
            .map(|(&s, &(_, end))| s..end)
            .collect();
        let own: Vec<_> = ends
            .iter()
            .zip(&starts)
            .map(|(&(seat, end), start)| tokens(span, seat, end - start))
            .collect();
        let chunks = own.iter().zip(ends);
        let chunks: Vec<_> = chunks
            .map(|(tokens, &(seat, _))| SeatRows { seat, tokens })
            .collect();
        while span.prompt(&chunks, &[], budget).unwrap() {
            between(span);
        }
        span.walk(None).unwrap();
        let last = packed(&spans, span.block_rows()).pop().unwrap();
        let rows: usize = last.iter().map(|piece| piece.rows.len()).sum();
        let behind = last.iter().scan(0, |end, piece| {
            *end += piece.rows.len();
            Some(*end - 1)
        });
        let behind: Vec<_> = behind.collect();
        let streams = span.ask(move |session| {
            let streams = session.streams(session.prompt_turn(rows))?;
            let read = |&row: &usize| {
                let own = streams.len() / rows;
                let mut bytes = vec![0; own];
                streams.view(row * own, own)?.read(&mut bytes)?;
                Ok(bytes)
            };
            behind
                .iter()
                .map(read)
                .collect::<Result<Vec<_>, EngineError>>()
        });
        let ended = last.iter().map(|piece| piece.chunk).collect::<Vec<_>>();
        assert!(ended.is_sorted() && ended.last() == Some(&(ends.len() - 1)));
        streams.unwrap().pop().unwrap()
    }

    /// The state in a page of `span`, in the order that one card would keep it in.
    fn state(span: &NanoSpan, page: &[u8]) -> Vec<u8> {
        let stages = span.queues.ask(|stage| Ok(stage.card.session.layers()));
        let stages = stages.unwrap();
        let whole = record_layout(&(0..stages.last().unwrap().end)).unwrap();
        let mut state = vec![0; page.len()];
        let (mut at, mut moved) = (0, 0);
        for layers in stages {
            let own = record_layout(&layers).unwrap();
            for layer in layers {
                // a layer without a recurrence has no state
                let Ok(from) = own.ranges(layer) else {
                    continue;
                };
                let to = whole.ranges(layer).unwrap();
                let behind = [[0, 0], [own.lengths()[0], whole.lengths()[0]]];
                for ((from, to), [own, whole]) in from.into_iter().zip(to).zip(behind) {
                    moved += from.len();
                    let from = at + own + from.start..at + own + from.end;
                    state[whole + to.start..whole + to.end].copy_from_slice(&page[from]);
                }
            }
            at += own.lengths().iter().sum::<usize>();
        }
        assert_eq!((at, moved), (page.len(), page.len()));
        state
    }

    /// Everything that a prompt leaves of a seat: the stream of its last row, its state, and the streams of two rows more.
    fn leaves(span: &mut NanoSpan, seats: &[usize], last: Vec<Vec<u8>>) -> Vec<[Vec<u8>; 4]> {
        assert_eq!(last.len(), seats.len());
        let read = |&seat: &usize| state(span, &span.page(seat).unwrap());
        let states: Vec<_> = seats.iter().map(read).collect();
        let mut rows = ends(span, seats.iter().copied());
        let second = rows.split_off(seats.len());
        let rows = rows.into_iter().zip(second);
        let left = last.into_iter().zip(states).zip(rows);
        left.map(|((last, state), (row, second))| [last, state, row, second])
            .collect()
    }

    /// **A prompt leaves the same bits wherever it is cut**, which `SnapshotStoreRepr::FLAG_STANDING_CUT_EXACT` promises the
    /// host of the seats. Cut at the last multiple of 32 under its end, on either side of the selection's start, it leaves
    /// what the whole prompt does: alone, with its last rows in a call of all seats, stopped at every layer beside another
    /// seat's rows, and in another seat's life that goes on from the page and the cache blocks of the first. So does one that
    /// goes on at any position.
    #[test]
    #[ignore = "opens cards 0 and 1 and reads the retained Nano MXFP4 target"]
    fn a_prompt_leaves_the_same_bits_wherever_it_is_cut() {
        const GRID: usize = 32;
        let none = |_: &mut NanoSpan| ();
        let mut targets = targets(&[&[8], &[4, 8]]);
        let card = Arc::clone(targets[0].card(0).unwrap());
        let bytes = targets[0].page_bytes();
        let page = Arc::new(card.alloc_pinned(bytes).unwrap());
        for (base, tails) in [960, 2400]
            .into_iter()
            .flat_map(|base| TAILS.chunks(SEATS).map(move |t| (base, t)))
        {
            // seat, cut and end
            let prompts: Vec<_> = tails
                .iter()
                .enumerate()
                .map(|(seat, tail)| (seat, base + seat * GRID, base + seat * GRID + tail))
                .collect();
            let whole: Vec<_> = {
                let span = &mut targets[0];
                start(span);
                let one = |&(seat, _, end): &(usize, usize, usize)| {
                    let last = up_to(span, &[(seat, end)], None, none);
                    leaves(span, &[seat], last).pop().unwrap()
                };
                prompts.iter().map(one).collect()
            };
            assert!((1..whole.len()).all(|n| !whole[..n].contains(&whole[n])));
            for span in &mut targets {
                let stages = span.queues.len();
                let check = |seat: usize, left: &[Vec<u8>; 4], road: &str| {
                    for (part, (left, whole)) in left.iter().zip(&whole[seat]).enumerate() {
                        let (_, cut, end) = prompts[seat];
                        assert!(
                            left == whole,
                            "part {part} of {cut} and {} rows, {road}, {stages} stages",
                            end - cut
                        );
                    }
                };
                start(span);
                for &(seat, cut, end) in &prompts {
                    up_to(span, &[(seat, cut)], None, none);
                    let last = up_to(span, &[(seat, end)], None, none);
                    check(seat, &leaves(span, &[seat], last)[0], "alone");
                }
                start(span);
                let every: Vec<_> = (0..SEATS).collect();
                let cuts: Vec<_> = prompts.iter().map(|&(seat, cut, _)| (seat, cut)).collect();
                let ends: Vec<_> = prompts.iter().map(|&(seat, _, end)| (seat, end)).collect();
                up_to(span, &cuts, None, none);
                let last = up_to(span, &ends, None, none);
                for (seat, left) in leaves(span, &every, last).iter().enumerate() {
                    check(seat, left, "in a call of all seats");
                }
                start(span);
                let writer = SEATS - 1;
                let beside = |span: &mut NanoSpan| {
                    span.step(&[row(span, writer)]).unwrap();
                };
                let zero = Some(Duration::ZERO);
                up_to(span, &cuts[..writer], zero, beside);
                let last = up_to(span, &ends[..writer], zero, beside);
                for (seat, left) in leaves(span, &every[..writer], last).iter().enumerate() {
                    check(seat, left, "beside another seat's rows");
                }
                // a page asked for while the prompt waits on the later stages: another seat goes on from it, or somebody wants it
                for &(seat, cut, _) in &prompts[..writer - 1] {
                    start(span);
                    let chunk = tokens(span, seat, cut);
                    let chunk = [SeatRows {
                        seat,
                        tokens: &chunk,
                    }];
                    while span.prompt(&chunk, &[], zero).unwrap() {
                        beside(span);
                    }
                    let out = span.read_page(seat, &page).unwrap();
                    beside(span);
                    let due = span.queues.ask(|stage| Ok(stage.card.due.len()));
                    assert_eq!(due.unwrap().iter().sum::<usize>(), stages - 1);
                    let other = writer - 1;
                    if seat == 0 {
                        out.wait().unwrap();
                    } else {
                        span.start_at(other, cut).unwrap();
                        span.write_page(other, &page).unwrap().wait().unwrap();
                        assert!(span.page(other).unwrap() == page.as_slice());
                    }
                    assert!(out.is_complete() && span.page(seat).unwrap() == page.as_slice());
                }
                for &(seat, cut, end) in &prompts {
                    start(span);
                    let known = cut / POSITIONS;
                    let blocks = |n: usize| ((WINDOW - 1 - n) * SEATS + seat) as u32;
                    let (first, others): (Vec<_>, Vec<_>) = (0..WINDOW)
                        .map(blocks)
                        .partition(|block| *block as usize / SEATS >= WINDOW - known);
                    // the page is read behind the prompt, and what the seat does next is queued at once
                    up_to(span, &[(seat, cut)], None, none);
                    let clock = Instant::now();
                    let out = span.read_page(seat, &page).unwrap();
                    let read = clock.elapsed();
                    span.place_seat(seat, &others).unwrap();
                    span.reset(seat).unwrap();
                    up_to(span, &[(seat, 333)], None, none);
                    let mut again = first.clone();
                    again.extend(others.iter().rev());
                    span.place_seat(seat, &again).unwrap();
                    let clock = Instant::now();
                    assert!(matches!(
                        span.start_at(seat, cut).unwrap(),
                        PageTake::Taken(_)
                    ));
                    let back = span.write_page(seat, &page).unwrap();
                    let written = clock.elapsed();
                    let last = up_to(span, &[(seat, end)], None, none);
                    eprintln!(
                        "{stages} stages, {cut} and {} rows: a page read in {read:?} and written in {written:?} of the caller's time, with the rows behind it {:?}",
                        end - cut,
                        clock.elapsed()
                    );
                    out.wait().unwrap();
                    back.wait().unwrap();
                    assert!(out.is_complete() && back.is_complete());
                    let page = page.as_slice().to_vec();
                    check(seat, &leaves(span, &[seat], last)[0], "from a page");
                    // the same page through ordinary memory
                    span.start_at(seat, cut).unwrap();
                    span.put_page(seat, &page).unwrap();
                    assert!(span.page(seat).unwrap() == page);
                    let last = up_to(span, &[(seat, end)], None, none);
                    check(
                        seat,
                        &leaves(span, &[seat], last)[0],
                        "from a page read at once",
                    );
                }
            }
        }
        for turns in TURNS.chunks(SEATS) {
            let turns: Vec<_> = turns.iter().enumerate().collect();
            let whole: Vec<_> = {
                let span = &mut targets[0];
                start(span);
                let one = |&(seat, &(at, rows)): &(usize, &(usize, usize))| {
                    let last = up_to(span, &[(seat, at + rows)], None, none);
                    leaves(span, &[seat], last).pop().unwrap()
                };
                turns.iter().map(one).collect()
            };
            for span in &mut targets {
                start(span);
                for &(seat, &(at, rows)) in &turns {
                    up_to(span, &[(seat, at)], None, none);
                    let last = up_to(span, &[(seat, at + rows)], None, none);
                    let left = leaves(span, &[seat], last);
                    assert!(
                        left[0] == whole[seat],
                        "{rows} rows from position {at}, alone"
                    );
                }
                start(span);
                let of = |seat: usize, end: usize| (seat, end);
                let first: Vec<_> = turns.iter().map(|&(seat, &(at, _))| of(seat, at)).collect();
                up_to(span, &first, None, none);
                // the rows on one side of the selection's start share a pass, and the last pass alone is read
                for side in [false, true] {
                    let own = turns.iter().filter(|(_, (at, _))| (*at >= PICKS) == side);
                    let own: Vec<_> = own
                        .map(|&(seat, &(at, rows))| of(seat, at + rows))
                        .collect();
                    let seats: Vec<_> = own.iter().map(|&(seat, _)| seat).collect();
                    if own.is_empty() {
                        continue;
                    }
                    let last = up_to(span, &own, None, none);
                    for (left, seat) in leaves(span, &seats, last).iter().zip(&seats) {
                        assert!(
                            *left == whole[*seat],
                            "{:?} in a call of several",
                            turns[*seat]
                        );
                    }
                }
            }
        }
    }

    /// The keys, the values and the index rows of so many blocks, stage by stage.
    fn cached(span: &NanoSpan, blocks: &[u32]) -> Vec<Vec<u8>> {
        let blocks = blocks.to_vec();
        let read = move |stage: &mut Stage| {
            let session = &stage.card.session;
            let bytes = crate::nano_seats::block_bytes(&session.layers());
            let mut rows = vec![0; blocks.len() * bytes];
            if let Some(cache) = session.seats().cache() {
                for (row, &id) in rows.chunks_exact_mut(bytes).zip(&blocks) {
                    cache.view(id as usize * bytes, bytes)?.read(row)?;
                }
            }
            Ok(rows)
        };
        span.queues.ask(read).unwrap()
    }

    /// The positions of the seats that leave their cards: a few, both sides of a block, a part of the last one, and many.
    const LEAVING: [usize; 5] = [1, 32, 33, 1059, 2603];

    /// **A seat that waited in host memory goes on as if it had stayed.** It leaves wherever it stands, while the end of its
    /// prompt still waits on the later stages too. Another seat gets its blocks and its record and writes them, and it comes
    /// back under another number, in blocks that lie elsewhere and in another order. Its record and its cache have the bits
    /// that they had, and its next rows those of a seat that never left.
    #[test]
    #[ignore = "opens cards 0 to 2 and reads the retained Nano MXFP4 target"]
    fn a_seat_that_waited_in_host_memory_goes_on_as_if_it_had_stayed() {
        use tenta_pool_runtime::transfer::CopyDirection;
        let [stays, leaves, other, back] = [0, 1, 2, 3];
        // the prompt of one seat for the two that are compared, and another one's
        let ids = |seat: usize, rows: Range<usize>| -> Vec<_> {
            rows.map(|at| RowToken::Id(token(seat, at))).collect()
        };
        let window = WINDOW as u32;
        let own: Vec<u32> = (window..2 * window).collect();
        let elsewhere: Vec<u32> = (2 * window..3 * window).rev().collect();
        let elsewhere: Vec<u32> = elsewhere
            .chunks(5)
            .flat_map(|few| few.iter().rev().copied())
            .collect();
        for span in &mut targets(&[&[8], &[4, 8], &[2, 5, 8]]) {
            let card = Arc::clone(span.card(0).unwrap());
            let at = 3 * 4096;
            let store = Arc::new(card.alloc_pinned(at + span.seat_bytes(WINDOW)).unwrap());
            for positions in LEAVING {
                let blocks = positions.div_ceil(POSITIONS);
                start(span);
                let first: Vec<u32> = (0..window).rev().collect();
                for (seat, blocks) in [(stays, &first), (leaves, &own), (back, &elsewhere)] {
                    span.place_seat(seat, blocks).unwrap();
                }
                for (seat, budget) in [(stays, None), (leaves, Some(Duration::ZERO))] {
                    let tokens = ids(0, 0..positions);
                    let chunk = [SeatRows {
                        seat,
                        tokens: &tokens,
                    }];
                    while span.prompt(&chunk, &[], budget).unwrap() {}
                }
                let clock = Instant::now();
                let away = |span: &NanoSpan, seat, blocks: &[u32], way| {
                    span.move_seat(seat, blocks, (&store, at), way)
                };
                away(span, leaves, &own[..blocks], CopyDirection::Out).unwrap();
                let left = clock.elapsed();
                let page = span.page(leaves).unwrap();
                assert!(page == span.page(stays).unwrap());
                let rows = cached(span, &own[..blocks]);
                span.give_back(leaves).unwrap();
                // whoever takes the record and the blocks writes them
                span.place_seat(other, &own).unwrap();
                span.reset(other).unwrap();
                let tokens = ids(2, 0..positions + 40);
                let chunk = [SeatRows {
                    seat: other,
                    tokens: &tokens,
                }];
                assert!(!span.prompt(&chunk, &[], None).unwrap());
                assert!(cached(span, &own[..blocks]) != rows);
                // a place that the store does not have is refused before any effect
                let past = span.seat_bytes(WINDOW) - span.seat_bytes(blocks) + at + 1;
                span.start_at(back, positions).unwrap();
                let refused = span.move_seat(
                    back,
                    &elsewhere[..blocks],
                    (&store, past),
                    CopyDirection::In,
                );
                assert!(refused.is_err());
                let clock = Instant::now();
                away(span, back, &elsewhere[..blocks], CopyDirection::In).unwrap();
                eprintln!(
                    "{} stages, a seat of {positions}: {} bytes, left in {left:?}, came back in {:?}",
                    span.queues.len(),
                    span.seat_bytes(blocks),
                    clock.elapsed()
                );
                assert_eq!(span.position(back), positions);
                assert!(
                    span.page(back).unwrap() == page,
                    "the record of {positions}"
                );
                assert!(
                    cached(span, &elsewhere[..blocks]) == rows,
                    "the cache of {positions}"
                );
                let mut goes_on = |seat: usize| {
                    let next = |at| SpanRow {
                        seat,
                        position: at,
                        token: SpanToken::Id(token(0, at)),
                    };
                    let streams = (positions..positions + 4).map(|at| {
                        span.step(&[next(at)]).unwrap();
                        assert!(!span.is_sick(span.life(seat).unwrap()).unwrap());
                        let read = |session: &mut NanoSession| {
                            let streams = session.streams(NanoSession::decode_pass(1))?;
                            let mut bytes = vec![0; STREAMS];
                            streams.view(0, STREAMS)?.read(&mut bytes)?;
                            Ok(bytes)
                        };
                        span.ask(read).unwrap().pop().unwrap()
                    });
                    let streams: Vec<_> = streams.collect();
                    (streams, span.page(seat).unwrap())
                };
                assert!(goes_on(back) == goes_on(stays), "behind {positions}");
            }
        }
    }

    /// The ends of the calls of some prompts. The state that each keeps lies inside a pass, in the call before the last, in the
    /// second pass of a call and at the end of a call, then behind the first and the second row of a call, where the keys begin
    /// to be selected, and behind a call of one row.
    const KEEPING: [[&[usize]; SEATS]; 2] = [
        [&[700], &[1024, 1034], &[2600], &[1056, 1072]],
        [&[351, 370], &[350, 371], &[2070], &[351, 352, 375]],
    ];

    /// The seats whose prompts run together, and the one whose rows run beside them, stopped at every layer.
    const KEPT_BESIDE: [(&[usize], Option<usize>); 7] = [
        (&[0], None),
        (&[1], None),
        (&[2], None),
        (&[3], None),
        (&[0, 1, 2, 3], None),
        (&[0, 1, 2], Some(3)),
        (&[3], Some(0)),
    ];

    /// The place at which a prompt of so many rows keeps its state.
    fn kept_of(prompt: &[usize]) -> usize {
        let end = *prompt.last().unwrap() as u64;
        tenta_schedule::nemochonk::kept_snapshot(end).unwrap() as usize
    }

    /// Read the prompts of some seats call by call, each told where it keeps its state.
    fn read_keeping(
        span: &mut NanoSpan,
        prompts: &[&[usize]; SEATS],
        (seats, writer): (&[usize], Option<usize>),
    ) {
        let calls = seats.iter().map(|&seat| prompts[seat].len()).max();
        for call in 0..calls.unwrap() {
            let mut own = Vec::new();
            for &seat in seats {
                if let Some(end) = prompts[seat].get(call) {
                    span.keeps_at(seat, Some(kept_of(prompts[seat])));
                    own.push((seat, tokens(span, seat, end - span.position(seat))));
                }
            }
            let chunks = own.iter().map(|(seat, tokens)| SeatRows {
                seat: *seat,
                tokens,
            });
            let chunks: Vec<_> = chunks.collect();
            while span
                .prompt(&chunks, &[], writer.map(|_| Duration::ZERO))
                .unwrap()
            {
                span.step(&[row(span, writer.unwrap())]).unwrap();
            }
        }
    }

    /// **The state that a prompt keeps on its way is that of a prompt which ends there**, layer by layer, and the prompt
    /// leaves what it does where nothing is kept: alone, in a call of all seats, and stopped at every layer beside another
    /// seat's rows. It stands behind later calls and decode rows, and one that is given up keeps nothing.
    #[test]
    #[ignore = "opens cards 0 and 1 and reads the retained Nano MXFP4 target"]
    fn a_prompt_keeps_the_state_of_a_row_that_it_passes() {
        const LAYERS: usize = 8;
        let none = |_: &mut NanoSpan| ();
        let mut targets = targets(&[&[LAYERS], &[4, LAYERS]]);
        let card = Arc::clone(targets[0].card(0).unwrap());
        let bytes = targets[0].page_bytes();
        let pages: Vec<_> = (0..SEATS)
            .map(|_| Arc::new(card.alloc_pinned(bytes).unwrap()))
            .collect();
        let every: Vec<_> = (0..SEATS).collect();
        let layout = record_layout(&(0..LAYERS)).unwrap();
        // the layers whose parts of two states are not the same
        let apart = |a: &[u8], b: &[u8]| -> Vec<usize> {
            let differs = |layer: &usize| {
                layout.ranges(*layer).is_ok_and(|[matrix, history]| {
                    let behind = layout.lengths()[0];
                    let history = behind + history.start..behind + history.end;
                    [matrix, history]
                        .into_iter()
                        .any(|part| a[part.clone()] != b[part])
                })
            };
            (0..LAYERS).filter(differs).collect()
        };
        for prompts in &KEEPING {
            let (ended, whole) = {
                let span = &mut targets[0];
                let mut to = |ends: Vec<usize>| {
                    start(span);
                    for (seat, end) in ends.into_iter().enumerate() {
                        up_to(span, &[(seat, end)], None, none);
                    }
                    leaves(span, &every, vec![Vec::new(); SEATS])
                };
                let ended = to(prompts.iter().map(|prompt| kept_of(prompt)).collect());
                let whole = to(prompts.iter().map(|p| *p.last().unwrap()).collect());
                (ended, whole)
            };
            for span in &mut targets {
                let stages = span.queues.len();
                for beside in KEPT_BESIDE {
                    let seats = beside.0;
                    let of = |seat: usize| {
                        format!(
                            "calls to {:?} of seat {seat} beside {beside:?}, {stages} stages",
                            prompts[seat]
                        )
                    };
                    start(span);
                    read_keeping(span, prompts, beside);
                    // asked for at once, while the later stages may still have the prompt before them
                    let outs: Vec<_> = seats
                        .iter()
                        .map(|&seat| {
                            let at = kept_of(prompts[seat]);
                            assert!(span.has_kept(seat, at), "{}", of(seat));
                            assert!(!span.has_kept(seat, at + 32));
                            span.read_kept_page((seat, at), &pages[seat]).unwrap()
                        })
                        .collect();
                    let left = leaves(span, seats, vec![Vec::new(); seats.len()]);
                    for ((&seat, left), out) in seats.iter().zip(left).zip(outs) {
                        out.wait().unwrap();
                        assert!(out.is_complete());
                        let page = pages[seat].as_slice();
                        let wrong = apart(&state(span, page), &ended[seat][1]);
                        assert!(wrong.is_empty(), "layers {wrong:?} of {}", of(seat));
                        assert!(left == whole[seat], "the rows behind {}", of(seat));
                        // behind the decode rows too
                        let again = span.kept_page(seat, kept_of(prompts[seat])).unwrap();
                        assert!(again == page, "a second time, {}", of(seat));
                    }
                }
                // a seat that ends, and a prompt that is given up, keep nothing
                span.reset(0).unwrap();
                let at = kept_of(prompts[0]);
                assert!(!span.has_kept(0, at));
                span.keeps_at(0, Some(at));
                let chunk = tokens(span, 0, *prompts[0].last().unwrap());
                let chunk = [SeatRows {
                    seat: 0,
                    tokens: &chunk,
                }];
                // a call walks one layer, so the first ones have left their part of the state
                for _ in 0..3 {
                    assert!(span.prompt(&chunk, &[], Some(Duration::ZERO)).unwrap());
                }
                span.leave_prompt(0).unwrap();
                assert!(!span.has_kept(0, at) && span.position(0) == 0);
                assert!(!span.prompt(&chunk, &[], None).unwrap());
                let page = span.kept_page(0, at).unwrap();
                assert!(apart(&state(span, &page), &ended[0][1]).is_empty());
            }
        }
        // what it costs, in turns
        for span in &mut targets {
            for rows in [1000, 2040] {
                let mut took = [const { Vec::new() }; 2];
                for turn in 0..14 {
                    start(span);
                    let at = kept_of(&[rows]);
                    span.keeps_at(0, (turn % 2 == 1).then_some(at));
                    span.settle().unwrap();
                    let clock = Instant::now();
                    up_to(span, &[(0, rows)], None, none);
                    took[turn % 2].push(clock.elapsed());
                    assert_eq!(span.has_kept(0, at), turn % 2 == 1);
                }
                took.iter_mut().for_each(|took| took.sort());
                eprintln!(
                    "{} stages, {rows} rows: {:?} with nothing kept and {:?} with a state",
                    span.queues.len(),
                    [took[0][0], took[0][3], took[0][6]],
                    [took[1][0], took[1][3], took[1][6]]
                );
            }
        }
    }

    /// The rows of each seat's prompt, and those of them that are a picture's. One picture ends where another begins but for a
    /// row of text, and one crosses the blocks of a call.
    const PICTURED: [(usize, [Range<usize>; 2]); SEATS] = [
        (300, [5..200, 201..299]),
        (39, [0..0, 0..0]),
        (700, [0..600, 0..0]),
        (2600, [1000..2400, 0..0]),
    ];

    /// A picture's rows run as rows of text do. Beside other seats, over the blocks of a call, stopped at every layer and
    /// over two stages they leave the bits of each seat alone in short chunks. They are read where they lie: another value in
    /// the last row of a picture moves its seat and no other.
    #[test]
    #[ignore = "opens cards 0 and 1 and reads the retained Nano MXFP4 target"]
    fn a_picture_leaves_the_same_bits_on_every_road() {
        const ROW: usize = 2 * MODEL.hidden;
        let mut targets = targets(&[&[8], &[4, 8]]);
        let card = Arc::clone(targets[0].card(0).unwrap());
        let value = |n: usize| ((n * 7919 % 4001) as f32 - 2000.0) / 65_536.0;
        let rows = 1400 + SEATS;
        let halves: Vec<u8> = (0..rows * MODEL.hidden)
            .flat_map(|n| tenta_quant::f32_to_fp16(value(n)).to_le_bytes())
            .collect();
        let picture = card.alloc(halves.len()).unwrap();
        picture.write(&halves).unwrap();
        let prompt = |seat: usize| -> Vec<RowToken> {
            let (rows, pictures) = &PICTURED[seat];
            let row = |at: usize| match pictures.iter().find(|rows| rows.contains(&at)) {
                Some(rows) => {
                    let row = at - rows.start + seat;
                    RowToken::Placed(picture.address() + (row * ROW) as u64)
                }
                None => RowToken::Id(token(seat, at)),
            };
            (0..*rows).map(row).collect()
        };
        let prompts: Vec<_> = (0..SEATS).map(prompt).collect();
        let alone = |span: &mut NanoSpan| {
            start(span);
            for (seat, prompt) in prompts.iter().enumerate() {
                for tokens in prompt.chunks(256) {
                    assert!(
                        !span
                            .prompt(&[SeatRows { seat, tokens }], &[], None)
                            .unwrap()
                    );
                }
            }
            ends(span, 0..SEATS)
        };
        let whole = alone(&mut targets[0]);
        for span in &mut targets {
            for budget in [None, Some(Duration::ZERO), Some(Duration::from_millis(5))] {
                start(span);
                let chunks: Vec<_> = prompts
                    .iter()
                    .enumerate()
                    .map(|(seat, tokens)| SeatRows { seat, tokens })
                    .collect();
                let mut stops = 0;
                while span.prompt(&chunks, &[1], budget).unwrap() {
                    stops += 1;
                }
                assert_eq!(stops > 0, budget.is_some());
                let ends = ends(span, 0..SEATS);
                let wrong: Vec<_> = (0..ends.len()).filter(|&n| ends[n] != whole[n]).collect();
                let stages = span.queues.len();
                assert!(
                    wrong.is_empty(),
                    "rows {wrong:?}, {stages} stages, {budget:?}, {stops} stops"
                );
            }
        }
        // the last row of the third seat's picture, which no other seat's reaches
        let last = (599 + 2) * ROW;
        assert_eq!(
            prompts[2][599],
            RowToken::Placed(picture.address() + last as u64)
        );
        let other = tenta_quant::f32_to_fp16(0.5).to_le_bytes();
        picture.view(last, 2).unwrap().write(&other).unwrap();
        let moved = alone(&mut targets[0]);
        let read = |seat: usize| {
            PICTURED[seat]
                .1
                .iter()
                .any(|rows| rows.start + 601 - seat < rows.end)
        };
        for (n, (moved, whole)) in moved.iter().zip(&whole).enumerate() {
            let seat = n % SEATS;
            assert_eq!(moved != whole, read(seat), "seat {seat}");
        }
    }
}
