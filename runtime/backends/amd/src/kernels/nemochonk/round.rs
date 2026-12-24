// =============================================================================
// File: round.rs
// Description: The rounds of a NemoChonk target: the buffers and the scripts of its steps, and the host's part of one, which gives several seats their next token and may wait on the cards behind the round before it.
// Example: rounds.start(&mut cards, &bound, &seats, &[NextToken { seat, position, token, ask }], true)?; let answers = rounds.finish(&mut cards)?;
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
use super::plan::{ProductMatrix, copied_quads, past};
use super::price::mapped_bytes;
use super::script::{Joint, Room, Script, Shelf, Signals, finished, ran, submitted};
use super::seats::SeatRoom;
use super::sparse::NANO_CHOSEN_POSITIONS;
use super::step::MOST_STEP_ROWS;
use super::tables::{CardTables, align};
use super::target::{EmbeddingRows, PairCard, TargetLayer};
use super::{NANO, PAIR_CARDS, STREAM_WORDS, refused};
use crate::kernels::program::{Dispatch, Program};
use crate::kernels::qwen::{
    PICK_SHARE_BYTES, SubmittedPlan, argmax_pick_spread, sampled_pick_arguments,
};
use crate::kernels::schedule::{CHAIN_ROWS, CHAIN_SOURCE_NONE, SAMPLED_PICK_MOST_ELEMENTS};
use crate::kernels::selection::{SELECTION_PAGE_BYTES, SELECTION_PAGES, SelectionBuffer};
use std::collections::VecDeque;
use std::io;
use std::ops::Range;
use std::time::{Duration, Instant};
use tenta_device::plugin::repr::{GreedyPickRepr, SampledPickRepr, SamplingParamsRepr};
use tenta_tensor_parallel::partition::slice_positions;

/// A bound on the host memory of the scripts, for each card. The load refuses a step that takes more than its part.
pub(super) const PLAN_BYTES: u64 = (SCRIPTS * QUEUES) as u64 * SCRIPT_BYTES;
const SCRIPT_BYTES: u64 = 1 << 19;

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
}

/// What a round answers for a row.
#[derive(Clone, Debug)]
pub(crate) enum StepAnswer {
    /// It met a value that is no number.
    NoNumber,
    Row(Vec<f32>),
    Greedy(GreedyPickRepr),
    Sampled(SampledPickRepr),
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

/// What the cards leave in host memory beside the picks, from the start of its buffer: a fault word a row of each bank, and
/// the vocabulary rows.
#[derive(Clone, Copy)]
struct Left {
    faults: [usize; BANKS],
    logits: usize,
    bytes: u64,
}

impl Left {
    fn of(coded: bool) -> Self {
        let mut shelf = Shelf(0);
        let rows = StepPlanes::most(coded);
        let faults = [0; BANKS].map(|_| shelf.take(rows * 4) as usize);
        let logits = shelf.take(rows * NANO.vocabulary * 4) as usize;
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
        BANKS as u64 * Signals::bytes(SIGNALS) + host,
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
        let signals = (0..BANKS).map(|_| Signals::open(runners[0].context(), peer(0), SIGNALS));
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
        };
        // A file the steps cannot take is refused here and not inside an answer.
        for (rows, coded) in [(1, false), (1, true), (MOST_STEP_ROWS, true)] {
            for chosen in [false, true] {
                if coded <= rounds.room.coded && (!chosen || chooses) {
                    let kind = StepForm {
                        bank: 0,
                        rows,
                        chosen,
                        coded,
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
        let written = StepBench {
            layers: bound.layers,
            tables: bound.tables,
            embedding: bound.embedding,
            readout: bound.readout,
            planes: &self.room.planes,
            heads: &self.room.heads,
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
        Ok(slot)
    }

    /// Whether another round may start behind those under way.
    pub(super) fn takes_another(&self) -> bool {
        self.flights.len() < BANKS
    }

    /// Starts the next token of each row's seat. The seats are different ones, and each has the block and the record of its
    /// position. A row that goes on from a pick needs the round before to be under way still. The answers are
    /// [`Self::finish`]'s, a round after the other.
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
        rows: &[NextToken],
        coded: bool,
    ) -> io::Result<()> {
        let before = self.flights.back().map_or(0, |flight| flight.asks.len());
        let named = |row: &NextToken| match row.token {
            StepToken::Given(_) => true,
            StepToken::Picked(source) => source < before && bound.embedding.program.is_some(),
        };
        if !(1..=self.most(coded)).contains(&rows.len())
            || !self.takes_another()
            || !rows.iter().all(named)
        {
            return Err(refused("a round of no or too many rows, or one too many"));
        }
        let bank = another(self.last);
        let sees = |row: &NextToken| row.position + 1;
        let kind = StepForm {
            bank,
            rows: rows.len(),
            chosen: rows.iter().any(|row| sees(row) > NANO_CHOSEN_POSITIONS),
            coded,
        };
        let slot = self.scripted(kind, bound)?;
        self.room.picks.set_page(bank)?;
        let asked = self.asked(rows)?;
        self.ready(seats, rows, kind)?;
        let kept = self.kept[slot].as_mut();
        let scripts = &mut kept
            .ok_or_else(|| refused("a step without its packets"))?
            .scripts;
        let set = |script: &mut Script| script.set(|row| rows.get(row).map_or(0, sees));
        scripts.iter_mut().try_for_each(set)?;
        if let Some(first) = scripts.first_mut() {
            first.ask([asked]);
        }
        let began = Instant::now();
        let mut tickets = Vec::with_capacity(scripts.len());
        let queues = cards
            .iter_mut()
            .flat_map(|card| [&mut card.runner, &mut card.aside]);
        let outcome = queues.zip(scripts.iter()).try_for_each(|(queue, script)| {
            tickets.push(submitted(queue, &script.whole(), Some(bank))?);
            Ok(())
        });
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
        // A card that does not run lowers no signal of the other one.
        if self
            .flights
            .back()
            .is_some_and(|flight| flight.outcome.is_err())
        {
            self.release(bank)?;
        }
        Ok(())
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

    /// Waits until no round is on the cards. Their answers stay for [`Self::finish`].
    pub(super) fn settle(&mut self, cards: &mut [PairCard]) {
        for at in 0..self.flights.len() {
            self.waited(cards, at);
        }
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
            let plan = scripts.and_then(|scripts| scripts.get(at));
            let plan = plan.map_or(&[][..], |script| &script.plan);
            let card = &mut cards[at / QUEUES];
            let queue = if at.is_multiple_of(QUEUES) {
                &mut card.runner
            } else {
                &mut card.aside
            };
            let waited = finished(queue, ticket, plan, Some(bank));
            if waited.is_err() {
                // The other queues may wait for this one.
                outcome = outcome.and(self.release(bank));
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
    fn asked(&self, rows: &[NextToken]) -> io::Result<Vec<Dispatch>> {
        let near = self.room.planes[0].near;
        let logits = self.room.host.buffer.va() + self.room.left.logits as u64;
        let page = self.room.picks.va();
        let packets = rows.iter().enumerate().map(|(at, row)| {
            let from = past(near.logits, at * NANO.vocabulary);
            let word = page + (at * 4) as u64;
            let absent = || refused("more picks than a page of them holds");
            let record = self.room.picks.pick_va(at).ok_or_else(absent)?;
            let (program, (workgroups, arguments)) = match &row.ask {
                StepAsk::Row => {
                    let to = past(logits, at * NANO.vocabulary);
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

    /// Lowers every signal of a bank, for a card that waits for one that will not come.
    fn release(&mut self, bank: usize) -> io::Result<()> {
        (0..SIGNALS).try_for_each(|slot| self.room.signals[bank].lower(slot))
    }

    /// What a round left in host memory for its rows.
    fn landed(&mut self, bank: usize, asks: &[StepAsk]) -> io::Result<Vec<StepAnswer>> {
        self.room.picks.set_page(bank)?;
        let (host, left) = (&self.room.host.buffer, &self.room.left);
        let absent = || refused("a pick the first card did not make");
        let words = NANO.vocabulary as u32;
        let answers = asks.iter().enumerate().map(|(row, ask)| {
            if host.read_u32_volatile(left.faults[bank] + row * 4)? != 0 {
                return Ok(StepAnswer::NoNumber);
            }
            Ok(match ask {
                StepAsk::Row => {
                    let place = left.logits + row * NANO.vocabulary * 4;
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
            })
        });
        answers.collect()
    }
}

const _: () = assert!(StepPlanes::most(true) <= CHAIN_ROWS && BANKS == SELECTION_PAGES);
const _: () = assert!(NANO.vocabulary <= SAMPLED_PICK_MOST_ELEMENTS);
