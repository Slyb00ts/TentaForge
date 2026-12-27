// =============================================================================
// File: round.rs
// Description: The rounds of a NemoChonk target: the buffers and the scripts of its steps, and the host's part of one, which gives several seats their next token and may wait on the cards behind the round before it.
// Example: rounds.start(&mut cards, &bound, &seats, (&[NextToken { seat, position, token, ask, left: None }], true), None)?; let answers = rounds.finish(&mut cards)?;
// =============================================================================

//! The host writes what the packets of a kind do not say: the tokens, the entries of the rows' seats, and how many positions
//! each row sees. Then each card gets its script. A script is built for the first step of its [`StepForm`] and stays
//! until [`SCRIPTS`] others were used since. What is asked of each row, its vocabulary row or a pick from it, follows behind
//! the script.
//!
//! **Two rounds at once.** A round may start while the one before it still runs, so the cards do not wait for the host in
//! between. Each has a bank of its own for all the host writes or reads of it. A row may go on from the pick the round before
//! made: the first card then takes the token over itself.
//!
//! **A row with no number** ends its own seat alone. Every program that meets one leaves a word for the row, and no program
//! reads another row. **A step that breaks off** has moved its seats by different layers, so the caller fences the target.

use super::decode::{
    BANKS, QUEUES, SCRIPTS, SIGNALS, StepBench, StepForm, StepHost, StepPlanes, WrittenStep,
    constants,
};
use super::loan::{Loan, loan_bytes};
use super::plan::{ProductMatrix, copied_quads, past};
use super::price::mapped_bytes;
use super::script::{Joint, Room, Script, Shelf, Signals, finished, ran, signal_at, submitted};
use super::seats::SeatRoom;
use super::sparse::NANO_CHOSEN_POSITIONS;
use super::step::{MOST_STEP_ROWS, MOST_STEP_SEATS};
use super::tables::{CardTables, align};
use super::target::{EmbeddingRows, PairCard, TargetLayer, recurrent_layers};
use super::unsure::{FEW_ROWS, LENT_ROWS, Run, UnsurePlanes};
use super::{NANO, PAIR_CARDS, STREAM_WORDS, refused};
use crate::kernels::program::{Dispatch, Program};
use crate::kernels::qwen::{
    JudgedProposal, PICK_SHARE_BYTES, SubmittedPlan, argmax_pick_spread, sampled_pick_arguments,
    speculative_pick_arguments,
};
use crate::kernels::schedule::{CHAIN_ROWS, CHAIN_SOURCE_NONE, SAMPLED_PICK_MOST_ELEMENTS};
use crate::kernels::selection::{SELECTION_PAGE_BYTES, SELECTION_PAGES, SelectionBuffer};
use crate::memory::PoolLedger;
use std::collections::VecDeque;
use std::io;
use std::ops::Range;
use std::time::{Duration, Instant};
use tenta_device::plugin::repr::{
    GreedyPickRepr, SampledPickRepr, SamplingParamsRepr, SpeculativePickRepr,
};
use tenta_tensor_parallel::partition::slice_positions;

/// A bound on the host memory of the scripts, for each card. The load refuses a step that takes more than its part.
pub(super) const PLAN_BYTES: u64 = (SCRIPTS * QUEUES) as u64 * SCRIPT_BYTES;
const SCRIPT_BYTES: u64 = 1 << 19;

/// The most rows of a round that are asked for their vocabulary rows.
pub(super) const WHOLE_ROWS: usize = MOST_STEP_SEATS;

/// Where the token of a row comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum StepToken {
    Given(u32),
    /// The pick of a row of the round before.
    Picked(usize),
}

/// What is asked of a row.
#[derive(Clone, Copy, Debug)]
pub(crate) enum StepAsk {
    /// Its vocabulary row.
    Row,
    /// The pick of [`GreedyPickRepr::of_row`].
    Greedy,
    /// The pick of [`SampledPickRepr::of_row`].
    Sampled(SamplingParamsRepr),
    /// The pick of [`SpeculativePickRepr::of_row`], which keeps a proposed token or draws another one.
    Judged(SamplingParamsRepr, JudgedProposal),
}

/// What a round answers for a row.
#[derive(Clone, Debug)]
pub(crate) enum StepAnswer {
    /// It met a value that is no number.
    NoNumber,
    Row(Vec<f32>),
    Greedy(GreedyPickRepr),
    Sampled(SampledPickRepr),
    Judged(SpeculativePickRepr),
}

impl StepAnswer {
    /// The vocabulary row, if it is one.
    pub(crate) fn row(self) -> Option<Vec<f32>> {
        match self {
            Self::Row(row) => Some(row),
            _ => None,
        }
    }
}

/// The next token of a seat.
#[derive(Clone, Copy, Debug)]
pub(super) struct NextToken {
    pub(super) seat: usize,
    /// How many tokens the seat holds.
    pub(super) position: usize,
    pub(super) token: StepToken,
    pub(super) ask: StepAsk,
    /// Where the first card copies its normed hidden row, an address it reaches.
    pub(super) left: Option<u64>,
}

/// The normed rows of a round that readouts are copied from, as few copies as hold them: the first row, the address it goes to
/// and how many rows follow each other from there, in the round and in their places.
fn left_runs(places: impl Iterator<Item = Option<u64>>) -> Vec<(usize, u64, usize)> {
    let mut runs = Vec::<(usize, u64, usize)>::new();
    for (at, to) in places.enumerate() {
        let Some(to) = to else { continue };
        match runs.last_mut() {
            Some((first, start, count))
                if *first + *count == at && past(*start, *count * STREAM_WORDS) == to =>
            {
                *count += 1;
            }
            _ => runs.push((at, to, 1)),
        }
    }
    runs
}

/// The rows of a seat that may be taken back, or those of them that stay.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct SeatRun {
    pub(super) seat: usize,
    /// The first of them among those that wait.
    pub(super) first: usize,
    pub(super) rows: usize,
}

/// A room for rows that may be taken back: its memory on each card, and the planes in it.
struct UnsureRoom {
    loans: Vec<Loan>,
    planes: Vec<UnsurePlanes>,
}

impl UnsureRoom {
    /// Whether it has its memory.
    fn has_memory(&self) -> bool {
        self.loans.iter().all(Loan::taken)
    }
}

/// The rooms: one for a few rows, which has memory for as long as the target lives, and one for each of [`LENT_ROWS`], of which
/// one at the most has memory, lent by the cards' budgets. All rows that wait are in one room, the lent one while there is one.
struct UnsureRooms {
    few: UnsureRoom,
    lent: Vec<UnsureRoom>,
}

impl UnsureRooms {
    /// Which of the lent rooms has its memory.
    fn lent(&self) -> Option<usize> {
        self.lent.iter().position(UnsureRoom::has_memory)
    }

    /// The room that rows wait in now.
    fn now(&mut self) -> &mut UnsureRoom {
        match self.lent() {
            Some(room) => &mut self.lent[room],
            None => &mut self.few,
        }
    }

    /// The planes of one of the lent rooms, or of the one for a few rows.
    fn planes(&self, lent: Option<usize>) -> &[UnsurePlanes] {
        let room = lent.and_then(|room| self.lent.get(room));
        &room.unwrap_or(&self.few).planes
    }
}

/// The rows that stay on their way into the records.
struct Taking {
    bank: usize,
    scripts: Vec<Script>,
    tickets: Vec<SubmittedPlan>,
}

/// What the packets of every step are made from.
#[derive(Clone, Copy)]
pub(super) struct StepSources<'a> {
    pub(super) layers: &'a [TargetLayer],
    pub(super) tables: &'a CardTables,
    pub(super) embedding: &'a EmbeddingRows,
    /// Each card's rows of the output matrix, in the order of the vocabulary.
    pub(super) readout: &'a [ProductMatrix],
}

/// What the cards leave in host memory beside the picks, from the start of its buffer: each bank's fault words, one a row,
/// and its vocabulary rows. The host may read those of a round while the next one ends.
#[derive(Clone, Copy)]
struct Left {
    faults: [usize; BANKS],
    logits: [usize; BANKS],
    bytes: u64,
}

impl Left {
    fn of(coded: bool) -> Self {
        let mut shelf = Shelf(0);
        let rows = StepPlanes::most(coded);
        let faults = [0; BANKS].map(|_| shelf.take(rows * 4) as usize);
        let whole = rows.min(WHOLE_ROWS) * NANO.vocabulary * 4;
        let logits = [0; BANKS].map(|_| shelf.take(whole) as usize);
        Self {
            faults,
            logits,
            bytes: shelf.0,
        }
    }
}

/// The bytes of the pages the picks land in.
const PICKED_BYTES: u64 = (SELECTION_PAGES * SELECTION_PAGE_BYTES) as u64;

/// The bytes the steps take of each card, one a range of `heads` it steps of the recurrent layers, for seats of up to
/// `window` positions, and of the host.
pub(super) fn round_bytes(
    heads: &[Range<usize>],
    window: usize,
    coded: bool,
) -> io::Result<(Vec<Room>, u64)> {
    let count = heads.len();
    let cards = heads.iter().enumerate().map(|(rank, heads)| {
        StepPlanes::at(Room::default(), (rank, count), heads, window, coded).bytes
    });
    let host = mapped_bytes(Left::of(coded).bytes)? + mapped_bytes(PICKED_BYTES)?;
    Ok((
        cards.collect(),
        BANKS as u64 * Signals::bytes(SIGNALS + 1) + host,
    ))
}

/// The buffers of the steps, before the layers are bound.
pub(super) struct StepRoom {
    cards: Vec<Joint>,
    /// Those of each bank.
    signals: Vec<Signals>,
    planes: Vec<StepPlanes>,
    /// What is left of each card's room for its tables.
    tables: Vec<Range<u64>>,
    host: Joint,
    left: Left,
    /// A page a bank.
    picks: SelectionBuffer,
    heads: Vec<Range<usize>>,
    coded: bool,
}

impl StepRoom {
    /// Whether the steps may read codes.
    pub(super) const fn coded(&self) -> bool {
        self.coded
    }
    /// Allocates what [`round_bytes`] names beside the scratch of the cards.
    pub(super) fn open(
        pair: &[PairCard],
        heads: Vec<Range<usize>>,
        window: usize,
        coded: bool,
    ) -> io::Result<Self> {
        let runners = pair.iter().map(|card| &card.runner).collect::<Vec<_>>();
        let count = runners.len();
        if !(1..=PAIR_CARDS).contains(&count) || heads.len() != count {
            return Err(refused("a step over no card or over more than a pair"));
        }
        let peer = |rank: usize| (count > 1).then(|| runners[1 - rank].context());
        let (bytes, _) = round_bytes(&heads, window, coded)?;
        let mut cards = Vec::with_capacity(count);
        let mut planes = Vec::with_capacity(count);
        for (rank, runner) in runners.iter().enumerate() {
            let card = Joint::of(runner.allocate_device(bytes[rank].kept)?, peer(rank))?;
            let base = Room {
                kept: card.buffer.va(),
                scratch: pair[rank].scratch(),
            };
            planes.push(StepPlanes::at(
                base,
                (rank, count),
                &heads[rank],
                window,
                coded,
            ));
            cards.push(card);
        }
        let left = Left::of(coded);
        let host = runners[0].allocate(left.bytes)?;
        // One more says that the picks are there.
        let signals = (0..BANKS).map(|_| Signals::open(runners[0].context(), peer(0), SIGNALS + 1));
        let mut room = Self {
            cards,
            signals: signals.collect::<io::Result<_>>()?,
            tables: planes.iter().map(StepPlanes::tables).collect(),
            planes,
            host: Joint::of(host, peer(0))?,
            left,
            picks: SelectionBuffer::new(runners[0].allocate(PICKED_BYTES)?)?,
            heads,
            coded,
        };
        for rank in 0..count {
            for (address, bytes) in constants(&room.planes[rank]) {
                room.write(rank, address, &bytes)?;
            }
        }
        Ok(room)
    }
    fn host(&self, bank: usize) -> StepHost {
        StepHost {
            fault: self.host.buffer.va() + self.left.faults[bank] as u64,
            page: self.picks.page_va(bank),
            before: self.picks.page_va(another(bank)),
        }
    }
    /// Writes bytes at an address of a card's own planes, which no packet in flight reads.
    fn write(&mut self, rank: usize, address: u64, bytes: &[u8]) -> io::Result<()> {
        if bytes.is_empty() {
            return Ok(());
        }
        let offset = self.cards[rank].offset(address)?;
        self.cards[rank].buffer.write(offset, bytes)
    }
    fn write_words(
        &mut self,
        rank: usize,
        address: u64,
        words: impl Iterator<Item = u32>,
    ) -> io::Result<()> {
        let bytes = words.flat_map(u32::to_le_bytes).collect::<Vec<_>>();
        self.write(rank, address, &bytes)
    }
    /// Writes a table behind the others of a card, and answers its address.
    pub(super) fn put(&mut self, rank: usize, bytes: &[u8]) -> io::Result<u64> {
        let astray = || refused("a table on no card or past its room");
        let Range { start, end } = self.tables.get(rank).cloned().ok_or_else(astray)?;
        let next = start + align(bytes.len()) as u64;
        if next > end {
            return Err(astray());
        }
        self.write(rank, start, bytes)?;
        self.tables[rank] = next..end;
        Ok(start)
    }
}

/// The bank of the round before one in this bank, and of the one behind it.
const fn another(bank: usize) -> usize {
    (bank + 1) % BANKS
}

/// The scripts of one kind of step, and when they last ran.
struct Kept {
    kind: StepForm,
    /// Those of a card behind each other, one a queue.
    scripts: Vec<Script>,
    used: u64,
}

/// A round whose answers nobody has taken yet.
struct Flight {
    bank: usize,
    /// The place of its scripts.
    slot: usize,
    asks: Vec<StepAsk>,
    /// One a script, until the cards were waited for.
    tickets: Vec<SubmittedPlan>,
    outcome: io::Result<()>,
    began: Instant,
    took: Option<Duration>,
}

/// Keep the tickets of all queues which started. On a refusal their signals still belong to them,
/// so only the scripts without a ticket need the host to release their readers.
fn submit_step<T>(
    scripts: &[Script],
    mut submit: impl FnMut(&Script) -> io::Result<T>,
    release: impl FnMut(&Script) -> io::Result<()>,
) -> (Vec<T>, io::Result<()>) {
    let mut tickets = Vec::with_capacity(scripts.len());
    for (at, script) in scripts.iter().enumerate() {
        match submit(script) {
            Ok(ticket) => tickets.push(ticket),
            Err(error) => {
                let released = scripts[at..].iter().try_for_each(release);
                return (tickets, released.and(Err(error)));
            }
        }
    }
    (tickets, Ok(()))
}

/// The steps of a loaded target, ready to run.
pub(super) struct Rounds {
    room: StepRoom,
    /// By the number of their records' place.
    kept: Vec<Option<Kept>>,
    clock: u64,
    /// The oldest one first. The place of a script stays while its round is here: the rounds are fewer than the places.
    flights: VecDeque<Flight>,
    /// The bank of the last round.
    last: usize,
    unsure: Option<UnsureRooms>,
    taking: Option<Taking>,
    /// How many scripts were built, and how long that took the host.
    #[cfg(test)]
    pub(super) built: (usize, Duration),
}

/// Runs as a card reads them, whose rows lie `at` rows behind the first of its planes.
fn runs_on(seats: &SeatRoom, rank: usize, runs: &[SeatRun], at: usize) -> Vec<Run> {
    let runs = runs.iter().map(|run| Run {
        record: seats.entry(rank, run.seat)[0],
        first: run.first - at,
        rows: run.rows,
    });
    runs.collect()
}

/// The bytes of each card that `rows` rows which may be taken back need.
pub(super) fn unsure_bytes(heads: &[Range<usize>], rows: usize) -> io::Result<Vec<u64>> {
    let layers = recurrent_layers()?;
    let bytes = |heads: &Range<usize>| loan_bytes(UnsurePlanes::at(0, heads, layers, rows).bytes);
    Ok(heads.iter().map(bytes).collect())
}

impl Rounds {
    /// # Errors
    ///
    /// A matrix off its card or no program can read, or packets past [`PLAN_BYTES`].
    pub(super) fn of(room: StepRoom, bound: &StepSources<'_>) -> io::Result<Self> {
        let chooses = room.planes.iter().any(|planes| planes.choice.is_some());
        let mut rounds = Self {
            room,
            kept: (0..SCRIPTS).map(|_| None).collect(),
            clock: 0,
            flights: VecDeque::with_capacity(BANKS),
            last: 0,
            unsure: None,
            taking: None,
            #[cfg(test)]
            built: Default::default(),
        };
        // A file the steps cannot take is refused here and not inside an answer.
        for (rows, coded) in [(1, false), (1, true), (MOST_STEP_ROWS, true)] {
            for chosen in [false, true] {
                if coded == rounds.room.coded && (!chosen || chooses) {
                    let kind = StepForm {
                        bank: 0,
                        rows,
                        chosen,
                        coded,
                        unsure: None,
                        lent: None,
                    };
                    let slot = rounds.scripted(kind, bound)?;
                    let kept = rounds.kept[slot].iter().flat_map(|kept| &kept.scripts);
                    if { kept }.any(|script| script.bytes() > SCRIPT_BYTES) {
                        return Err(refused("the packets of a step pass their price"));
                    }
                }
            }
        }
        Ok(rounds)
    }

    /// Whether steps may read codes, and the most rows of one.
    pub(super) fn most(&self, coded: bool) -> usize {
        StepPlanes::most(coded && self.room.coded)
    }

    /// The place of the scripts of a kind, which are built where no place has them.
    fn scripted(&mut self, kind: StepForm, bound: &StepSources<'_>) -> io::Result<usize> {
        self.clock += 1;
        let held = self.kept.iter().position(|kept| {
            let kept = kept.as_ref();
            kept.is_some_and(|kept| kept.kind == kind)
        });
        if let Some(slot) = held {
            if let Some(kept) = &mut self.kept[slot] {
                kept.used = self.clock;
            }
            return Ok(slot);
        }
        let ages = self.kept.iter().enumerate();
        let oldest = ages.min_by_key(|(_, kept)| kept.as_ref().map_or(0, |kept| kept.used));
        let slot = oldest.map_or(0, |(slot, _)| slot);
        self.kept[slot] = None;
        #[cfg(test)]
        let began = Instant::now();
        let written = StepBench {
            layers: bound.layers,
            tables: bound.tables,
            embedding: bound.embedding,
            readout: bound.readout,
            planes: &self.room.planes,
            heads: &self.room.heads,
            unsure: { self.unsure.as_ref() }.map_or(&[], |rooms| rooms.planes(kind.lent)),
            host: self.room.host(kind.bank),
            signals: self.room.signals[kind.bank].va(),
            slot,
            kind,
        }
        .scripts()?;
        let mut scripts = Vec::with_capacity(written.len() * QUEUES);
        for (rank, written) in written.into_iter().enumerate() {
            let WrittenStep {
                scripts: queued,
                records,
            } = written;
            for (address, bytes) in records {
                self.room.write(rank, address, &bytes)?;
            }
            scripts.extend(queued);
        }
        self.kept[slot] = Some(Kept {
            kind,
            scripts,
            used: self.clock,
        });
        #[cfg(test)]
        {
            self.built.0 += 1;
            self.built.1 += began.elapsed();
        }
        Ok(slot)
    }

    /// Reserves the rooms for rows that may be taken back. The small one has its memory at once. The others' comes from each
    /// card's account in `budgets`, where it has one, by [`Self::lend`].
    pub(super) fn tries(
        &mut self,
        cards: &[PairCard],
        budgets: Vec<Option<PoolLedger>>,
    ) -> io::Result<()> {
        if !self.room.coded {
            return Err(refused("rows that may be taken back in exact steps"));
        }
        let heads = &self.room.heads;
        let layers = recurrent_layers()?;
        let open = |rows, budgets: Vec<Option<PoolLedger>>| {
            let mut room = UnsureRoom {
                loans: Vec::with_capacity(cards.len()),
                planes: Vec::with_capacity(cards.len()),
            };
            let bytes = unsure_bytes(heads, rows)?.into_iter().zip(budgets);
            for ((rank, heads), (bytes, budget)) in heads.iter().enumerate().zip(bytes) {
                // The first card writes the rates of both, the second one its normed heads into the first one's planes.
                let peer = (cards.len() > 1).then(|| cards[1 - rank].runner.context());
                let own = Loan::open(cards[rank].runner.context(), peer, bytes, budget)?;
                let planes = UnsurePlanes::at(own.va(), heads, layers, rows);
                room.planes.push(planes);
                room.loans.push(own);
            }
            Ok::<_, io::Error>(room)
        };
        let mut few = open(FEW_ROWS, vec![None; cards.len()])?;
        for loan in &mut few.loans {
            if !loan.take()? {
                return Err(io::Error::new(
                    io::ErrorKind::OutOfMemory,
                    "NemoChonk Nano: a card has no memory for a few rows that may be taken back",
                ));
            }
        }
        let lent = LENT_ROWS.map(|rows| open(rows, budgets.clone()));
        let lent = lent.into_iter().collect::<io::Result<_>>()?;
        self.unsure = Some(UnsureRooms { few, lent });
        Ok(())
    }

    /// What each of the rooms of [`LENT_ROWS`] takes of each card's budget while it has memory. None without rooms.
    pub(super) fn loans(&self) -> Vec<Vec<u64>> {
        let rooms = self.unsure.iter().flat_map(|rooms| &rooms.lent);
        let charges = rooms.map(|room| room.loans.iter().map(Loan::charge).collect());
        charges.collect()
    }

    /// Which of the rooms of [`LENT_ROWS`] has its memory.
    pub(super) fn lent(&self) -> Option<usize> {
        self.unsure.as_ref().and_then(UnsureRooms::lent)
    }

    /// Gives one of those rooms its memory on every card, or on none, which the answer false says, where a budget is short. No
    /// other one has any, and no row waits.
    pub(super) fn lend(&mut self, room: usize) -> io::Result<bool> {
        let rooms = self.unsure.as_mut();
        let Some(own) = rooms.and_then(|rooms| rooms.lent.get_mut(room)) else {
            return Ok(false);
        };
        for loan in &mut own.loans {
            if !loan.take()? {
                self.take_back()?;
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// Takes the memory of the lent room back. Nothing is on the cards, and no row waits.
    pub(super) fn take_back(&mut self) -> io::Result<()> {
        let rooms = self.unsure.iter_mut().flat_map(|rooms| &mut rooms.lent);
        let mut loans = rooms.flat_map(|room| &mut room.loans);
        loans.try_for_each(Loan::give_back)
    }

    /// How many rows that may be taken back have room now, those that wait among them.
    pub(super) fn tries_rows(&self) -> usize {
        let rooms = self.unsure.as_ref();
        rooms.map_or(0, |rooms| {
            rooms.lent().map_or(FEW_ROWS, |room| LENT_ROWS[room])
        })
    }

    /// Whether another round may start behind those under way.
    pub(super) fn takes_another(&self) -> bool {
        self.flights.len() < BANKS
    }

    /// Starts the next token of each row's seat. The seats are different ones, and each has the block and the record of its
    /// position. A row that goes on from a pick needs the round before to be under way still. The answers are
    /// [`Self::finish`]'s, a round after the other.
    ///
    /// Rows that may be taken back leave the records alone and wait from the row of `unsure` on for [`Self::take`]. Theirs
    /// are the runs beside it, one a seat, whose rows follow each other.
    ///
    /// Where `told` names a place, the words of the picks go there too, and the signal of [`Self::told`] is lowered once they
    /// and the readouts of the rows are where the last card reads them.
    ///
    /// # Errors
    ///
    /// No or too many rows, or a round too many: refused with no effect. Behind a card's refusal the seats' layers hold
    /// different prefixes.
    pub(super) fn start(
        &mut self,
        cards: &mut [PairCard],
        bound: &StepSources<'_>,
        seats: &SeatRoom,
        (rows, coded): (&[NextToken], bool),
        unsure: Option<(usize, &[SeatRun])>,
        told: Option<u64>,
    ) -> io::Result<()> {
        let before = self.flights.back().map_or(0, |flight| flight.asks.len());
        let named = |row: &NextToken| match row.token {
            StepToken::Given(_) => true,
            StepToken::Picked(source) => source < before && bound.embedding.program.is_some(),
        };
        if !(1..=self.most(coded)).contains(&rows.len())
            || !self.takes_another()
            || !rows.iter().all(named)
            || rows
                .iter()
                .filter(|row| matches!(row.ask, StepAsk::Row))
                .count()
                > WHOLE_ROWS
        {
            return Err(refused("a round of no or too many rows, or one too many"));
        }
        let bank = another(self.last);
        if self
            .taking
            .as_ref()
            .is_some_and(|taking| taking.bank == bank)
        {
            self.taken(cards)?;
        }
        let sees = |row: &NextToken| row.position + 1;
        let kind = StepForm {
            bank,
            rows: rows.len(),
            chosen: rows.iter().any(|row| sees(row) > NANO_CHOSEN_POSITIONS),
            coded,
            unsure: unsure.map(|(at, _)| at),
            lent: unsure.and_then(|_| self.lent()),
        };
        let slot = self.scripted(kind, bound)?;
        self.room.picks.set_page(bank)?;
        let mut asked = self.asked(rows, bank)?;
        for (at, to, count) in left_runs(rows.iter().map(|row| row.left)) {
            let from = self.room.planes[0].hidden(at);
            asked.push(copied_quads(to, from, count * STREAM_WORDS / 4)?);
        }
        self.ready(seats, rows, kind)?;
        if let Some((at, runs)) = unsure {
            self.try_runs(seats, (at, bank), runs)?;
        }
        let kept = self.kept[slot].as_mut();
        let scripts = &mut kept
            .ok_or_else(|| refused("a step without its packets"))?
            .scripts;
        let set = |script: &mut Script| script.set(|row| rows.get(row).map_or(0, sees));
        scripts.iter_mut().try_for_each(set)?;
        if let Some(first) = scripts.first_mut() {
            first.ask([asked]);
            if let Some(to) = told {
                let from = self.room.picks.va();
                let words = copied_quads(to, from, rows.len().div_ceil(4))?;
                let signal = signal_at(self.room.signals[bank].va(), SIGNALS);
                first.tell(words, signal, copied_quads(to, from, 1)?);
            }
        }
        let began = Instant::now();
        let mut queues = cards
            .iter_mut()
            .flat_map(|card| [&mut card.runner, &mut card.aside]);
        let (tickets, outcome) = submit_step(
            scripts,
            |script| {
                let queue = queues
                    .next()
                    .ok_or_else(|| refused("a step without its queue"))?;
                submitted(queue, &script.whole(), Some(bank))
            },
            |script| self.room.signals[bank].release_posts(script),
        );
        self.last = bank;
        self.flights.push_back(Flight {
            bank,
            slot,
            asks: rows.iter().map(|row| row.ask).collect(),
            tickets,
            outcome,
            began,
            took: None,
        });
        Ok(())
    }

    /// What the last round lowers once its picks are there, where [`Self::start`] was told a place for them.
    pub(super) fn told(&self) -> u64 {
        signal_at(self.room.signals[self.last].va(), SIGNALS)
    }

    /// Whether the oldest rounds, `count` of them, have all left the cards.
    pub(super) fn done(&self, cards: &[PairCard], count: usize) -> io::Result<bool> {
        for flight in self.flights.iter().take(count) {
            let queues = cards.iter().flat_map(|card| [&card.runner, &card.aside]);
            for (queue, ticket) in queues.zip(&flight.tickets) {
                if !ran(queue, ticket, Some(flight.bank))? {
                    return Ok(false);
                }
            }
        }
        Ok(true)
    }

    /// Waits until nothing is on the cards. The answers of the rounds stay for [`Self::finish`].
    ///
    /// # Errors
    ///
    /// The failure of a card that took rows into the records, behind which the seats' layers hold different prefixes.
    pub(super) fn settle(&mut self, cards: &mut [PairCard]) -> io::Result<()> {
        for at in 0..self.flights.len() {
            self.waited(cards, at);
        }
        self.taken(cards)
    }

    /// Writes what the cards read of the runs of a round whose rows wait from `at` on.
    fn try_runs(
        &mut self,
        seats: &SeatRoom,
        (at, bank): (usize, usize),
        runs: &[SeatRun],
    ) -> io::Result<()> {
        let room = self.unsure.as_mut().map(UnsureRooms::now);
        let room = room.ok_or_else(|| refused("rows that may be taken back, and no room"))?;
        for (rank, (loan, planes)) in room.loans.iter_mut().zip(&room.planes).enumerate() {
            let runs = runs_on(seats, rank, runs, at);
            let rows = runs.iter().map(|run| run.rows).sum();
            let [mixed, walked] = planes.runs[bank];
            for (address, bytes) in [
                (mixed, Run::mixed(&runs)),
                (walked, Run::walked(&runs, rows)),
            ] {
                loan.write(address, &bytes)?;
            }
        }
        Ok(())
    }

    /// Starts to take the rows of `runs`, which stay, into the records of their seats: in front of all the cards are given
    /// next. No round is under way.
    ///
    /// # Errors
    ///
    /// A card's refusal, or that of the ones before, behind which the seats' layers hold different prefixes.
    pub(super) fn take(
        &mut self,
        cards: &mut [PairCard],
        layers: &[TargetLayer],
        seats: &SeatRoom,
        runs: &[SeatRun],
    ) -> io::Result<()> {
        self.taken(cards)?;
        if runs.is_empty() {
            return Ok(());
        }
        if !self.flights.is_empty() {
            return Err(refused("rows that stay beside a round under way"));
        }
        let bank = another(self.last);
        let room = self.unsure.as_mut().map(UnsureRooms::now);
        let room = room.ok_or_else(|| refused("rows that stay, and no room they wait in"))?;
        let mut scripts = Vec::with_capacity(cards.len());
        for (rank, (loan, planes)) in room.loans.iter_mut().zip(&room.planes).enumerate() {
            for (address, bytes) in planes.stays(&runs_on(seats, rank, runs, 0), bank) {
                loan.write(address, &bytes)?;
            }
            scripts.push(planes.taken(layers, rank, (runs.len(), bank))?);
        }
        let mut tickets = Vec::with_capacity(cards.len());
        let outcome = { cards.iter_mut().zip(&scripts) }.try_for_each(|(card, script)| {
            tickets.push(submitted(&mut card.runner, &script.whole(), Some(bank))?);
            Ok(())
        });
        self.last = bank;
        self.taking = Some(Taking {
            bank,
            scripts,
            tickets,
        });
        outcome
    }

    /// A lane of the cards that runs nothing, for work behind all they were given.
    ///
    /// # Errors
    ///
    /// As [`Self::settle`].
    pub(super) fn lane(&mut self, cards: &mut [PairCard]) -> io::Result<usize> {
        let bank = another(self.last);
        if self
            .taking
            .as_ref()
            .is_some_and(|taking| taking.bank == bank)
        {
            self.taken(cards)?;
        }
        if let Some(at) = self.flights.iter().position(|flight| flight.bank == bank) {
            self.waited(cards, at);
        }
        Ok(bank)
    }

    /// Waits for the rows the cards take into the records, and answers how that ended.
    fn taken(&mut self, cards: &mut [PairCard]) -> io::Result<()> {
        let mut outcome = Ok(());
        if let Some(Taking {
            bank,
            scripts,
            tickets,
        }) = self.taking.take()
        {
            for (rank, (ticket, script)) in tickets.iter().zip(&scripts).enumerate() {
                let queue = &mut cards[rank].runner;
                outcome = outcome.and(finished(queue, ticket, &script.plan, Some(bank)));
            }
        }
        outcome
    }

    /// Waits for the oldest round and takes its answers, one a row, and how long the cards had it.
    ///
    /// # Errors
    ///
    /// No round, or a card's failure, behind which the seats' layers hold different prefixes.
    pub(super) fn finish(
        &mut self,
        cards: &mut [PairCard],
    ) -> io::Result<(Vec<StepAnswer>, Duration)> {
        if self.flights.is_empty() {
            return Err(refused("no round is under way"));
        }
        self.waited(cards, 0);
        let flight = self.flights.pop_front();
        let flight = flight.ok_or_else(|| refused("no round is under way"))?;
        flight.outcome?;
        let answers = self.landed(flight.bank, &flight.asks)?;
        Ok((answers, flight.took.unwrap_or_default()))
    }

    /// Waits for the cards of a round. They have run it when this returns, also behind an error, which stays with the round.
    fn waited(&mut self, cards: &mut [PairCard], at: usize) {
        let Some(flight) = self.flights.get_mut(at) else {
            return;
        };
        let bank = flight.bank;
        let tickets = std::mem::take(&mut flight.tickets);
        let slot = flight.slot;
        let mut outcome = std::mem::replace(&mut flight.outcome, Ok(()));
        for (at, ticket) in tickets.iter().enumerate().rev() {
            let scripts = self.kept[slot].as_ref().map(|kept| kept.scripts.as_slice());
            let script = scripts.and_then(|scripts| scripts.get(at));
            let plan = script.map_or(&[][..], |script| &script.plan);
            let card = &mut cards[at / QUEUES];
            let queue = if at.is_multiple_of(QUEUES) {
                &mut card.runner
            } else {
                &mut card.aside
            };
            let waited = finished(queue, ticket, plan, Some(bank));
            if let (Err(_), Some(script)) = (&waited, script) {
                // Other queues may depend on this one, and still owe one another their own posts.
                outcome = outcome.and(self.room.signals[bank].release_posts(script));
            }
            outcome = outcome.and(waited);
        }
        if let Some(flight) = self.flights.get_mut(at) {
            flight.outcome = outcome;
            let began = flight.began;
            flight.took.get_or_insert_with(|| began.elapsed());
        }
    }

    /// The packets that leave the host what is asked of the rows of the bank whose page the picks name: beside each other,
    /// behind the vocabulary rows.
    fn asked(&self, rows: &[NextToken], bank: usize) -> io::Result<Vec<Dispatch>> {
        let near = self.room.planes[0].near;
        let logits = self.room.host.buffer.va() + self.room.left.logits[bank] as u64;
        let page = self.room.picks.va();
        let mut whole = 0;
        let packets = rows.iter().enumerate().map(|(at, row)| {
            let from = past(near.logits, at * NANO.vocabulary);
            let word = page + (at * 4) as u64;
            let absent = || refused("more picks than a page of them holds");
            let record = self.room.picks.pick_va(at).ok_or_else(absent)?;
            let (program, (workgroups, arguments)) = match &row.ask {
                StepAsk::Row => {
                    let to = past(logits, whole * NANO.vocabulary);
                    whole += 1;
                    return copied_quads(to, from, NANO.vocabulary / 4);
                }
                StepAsk::Greedy => {
                    let shares = near.shares + (at * PICK_SHARE_BYTES) as u64;
                    let pick = argmax_pick_spread(word, from, NANO.vocabulary, record, shares);
                    (Program::F32ArgmaxPick, pick)
                }
                StepAsk::Sampled(params) => {
                    let pick = sampled_pick_arguments(word, from, NANO.vocabulary, record, params);
                    (Program::F32SampledPick, (1, pick))
                }
                StepAsk::Judged(params, judge) => {
                    let pick = speculative_pick_arguments(
                        word,
                        from,
                        NANO.vocabulary,
                        record,
                        params,
                        judge,
                    );
                    (Program::F32SpeculativePick, (1, pick))
                }
            };
            Ok(Dispatch {
                program,
                barrier: true,
                workgroups,
                arguments,
            })
        });
        packets.collect()
    }

    /// Writes what the packets read of the rows, and raises every signal.
    fn ready(&mut self, seats: &SeatRoom, rows: &[NextToken], kind: StepForm) -> io::Result<()> {
        let count = self.room.planes.len();
        for rank in 0..count {
            let StepPlanes {
                own,
                choice,
                rounds,
                ..
            } = self.room.planes[rank];
            let round = rounds[kind.bank];
            let mut entries = Vec::new();
            for row in rows {
                entries.extend(seats.row_entry(rank, row.seat, row.position, own.scrap)?);
            }
            self.room.write(rank, round.entries, &entries)?;
            let seen = rows.iter().map(|row| row.position + 1);
            // A choice writes the counts itself, and all it needs to know is how many positions there are.
            if !kind.chosen {
                let counts = seen.map(|visible| slice_positions(visible, rank, count) as u32);
                self.room.write_words(rank, round.counts, counts)?;
            } else if choice.is_some() {
                let seen = seen.map(|visible| visible as u32);
                self.room.write_words(rank, round.visible, seen)?;
            }
        }
        let round = self.room.planes[0].rounds[kind.bank];
        let given = rows.iter().map(|row| match row.token {
            StepToken::Given(token) => (token, CHAIN_SOURCE_NONE),
            StepToken::Picked(source) => (0, source as u32),
        });
        let (ids, sources) = given.unzip::<_, _, Vec<_>, Vec<_>>();
        self.room.write_words(0, round.ids, ids.into_iter())?;
        self.room
            .write_words(0, round.sources, sources.into_iter())?;
        let clear = vec![0; rows.len() * 4];
        let fault = self.room.left.faults[kind.bank];
        self.room.host.buffer.write(fault, &clear)?;
        self.room.signals[kind.bank].raise()
    }

    /// Writes the embeddings of the next step's rows, for a file whose type has no program for them. No round is under way.
    pub(super) fn embed(&self, card: &mut PairCard, embeddings: &[f32]) -> io::Result<()> {
        if embeddings.len() > self.room.planes[0].capacity * STREAM_WORDS {
            return Err(refused("the embeddings of too many rows"));
        }
        card.write_scratch(self.room.planes[0].near.update, embeddings)
    }

    /// What a round left in host memory for its rows.
    fn landed(&mut self, bank: usize, asks: &[StepAsk]) -> io::Result<Vec<StepAnswer>> {
        self.room.picks.set_page(bank)?;
        let (host, left) = (&self.room.host.buffer, &self.room.left);
        let absent = || refused("a pick the first card did not make");
        let words = NANO.vocabulary as u32;
        let mut whole = 0;
        let answers = asks.iter().enumerate().map(|(row, ask)| {
            // The vocabulary rows lie beside each other, also those of rows that met no number.
            let place = left.logits[bank] + whole * NANO.vocabulary * 4;
            whole += usize::from(matches!(ask, StepAsk::Row));
            if host.read_u32_volatile(left.faults[bank] + row * 4)? != 0 {
                return Ok(StepAnswer::NoNumber);
            }
            Ok(match ask {
                StepAsk::Row => {
                    let row = host.read_f32(place, NANO.vocabulary)?;
                    if super::host::finite(&row) {
                        StepAnswer::Row(row)
                    } else {
                        StepAnswer::NoNumber
                    }
                }
                StepAsk::Greedy => {
                    let pick = self.room.picks.pick(row)?;
                    pick.admit(words).map_err(|_| absent())?;
                    if pick.token == GreedyPickRepr::NONE_TOKEN {
                        StepAnswer::NoNumber
                    } else {
                        StepAnswer::Greedy(pick)
                    }
                }
                StepAsk::Sampled(_) => {
                    let pick = self.room.picks.sampled(row)?;
                    pick.admit(words).map_err(|_| absent())?;
                    if pick.token == SampledPickRepr::NONE_TOKEN {
                        StepAnswer::NoNumber
                    } else {
                        StepAnswer::Sampled(pick)
                    }
                }
                StepAsk::Judged(_, judge) => {
                    let pick = self.room.picks.speculative(row)?;
                    let proposed = judge.ids.get(judge.lane as usize).copied();
                    pick.admit(words, proposed).map_err(|_| absent())?;
                    if pick.token == SampledPickRepr::NONE_TOKEN {
                        StepAnswer::NoNumber
                    } else {
                        StepAnswer::Judged(pick)
                    }
                }
            })
        });
        answers.collect()
    }
}

const _: () = assert!(StepPlanes::most(true) <= CHAIN_ROWS && BANKS == SELECTION_PAGES);
const _: () = assert!(NANO.vocabulary <= SAMPLED_PICK_MOST_ELEMENTS);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_refused_submission_leaves_the_started_queues_their_posts() {
        let packet = || copied_quads(0, 0, 1).unwrap();
        let scripts = [8, 24, 40, 56].map(|base| {
            let mut script = Script::default();
            script.stage_lowering(vec![packet()], [], base);
            script.stage([packet(), packet()]);
            script.post(base + 8).unwrap();
            script.stage([packet()]);
            script
        });
        // Refuse the second queue, then the second card after both queues of the first have started.
        for at in [1, QUEUES] {
            let mut next = 0;
            let mut lowered = Vec::new();
            let (tickets, outcome) = submit_step(
                &scripts,
                |_| {
                    if next == at {
                        return Err(refused("a refused submission"));
                    }
                    next += 1;
                    Ok(next)
                },
                |script| {
                    lowered.extend(script.posts());
                    Ok(())
                },
            );
            assert!(outcome.is_err());
            assert_eq!(tickets.len(), at);
            lowered.sort_unstable();
            assert_eq!(lowered, [8, 16, 24, 32, 40, 48, 56, 64][2 * at..]);
            // Draining the ticket holders then releases every remaining signal exactly once.
            for script in &scripts[..at] {
                lowered.extend(script.posts());
            }
            lowered.sort_unstable();
            assert_eq!(lowered, [8, 16, 24, 32, 40, 48, 56, 64]);
        }
    }

    /// Rows whose places follow each other leave in one copy; a row that leaves nothing, or a place elsewhere, begins another.
    #[test]
    fn readouts_behind_each_other_leave_in_one_copy() {
        let place = |at: usize| Some(past(4096, at * STREAM_WORDS));
        let runs = |places: &[Option<u64>]| left_runs(places.iter().copied());
        let [first, fifth] = [place(0), place(5)].map(Option::unwrap);
        assert_eq!(runs(&[]), []);
        assert_eq!(runs(&[None, None]), []);
        assert_eq!(runs(&[place(0), place(1), place(2)]), [(0, first, 3)]);
        // The place follows, the row does not.
        assert_eq!(
            runs(&[place(0), None, place(1)]),
            [(0, first, 1), (2, past(first, STREAM_WORDS), 1)]
        );
        // The row follows, the place does not.
        assert_eq!(
            runs(&[None, place(5), place(6), place(0)]),
            [(1, fifth, 2), (3, first, 1)]
        );
        assert_eq!(
            runs(&[place(6), place(5)]),
            [(0, past(fifth, STREAM_WORDS), 1), (1, fifth, 1)]
        );
    }
}
