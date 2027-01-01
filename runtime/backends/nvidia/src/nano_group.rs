// =============================================================================
// File: nano_group.rs
// Description: Nano over a tensor group of one, two or four cards: every card runs every layer over its share of the matrices.
// Example: let mut group = NanoGroup::new(load, manifest, places)?; let picks = group.step(&[row])?;
// =============================================================================

//! A pass is one launch a card, whose blocks run a table of jobs ([`table`]) and tell the other cards their sums themselves
//! ([`crate::emitter::kernels::nano_chain`]). The host writes the rows of the embeddings and where every seat's state lies,
//! starts the launches and reads the best words.
//!
//! Every card has its share of cache positions, 640 bytes a position and sparse layer, and its heads' part of each recurrent state.
//! A record is a slot of a card's records, and a row says which slot takes the state behind it. So rows that may be taken back,
//! and prompts that may stop, write to slots of their own, and a seat that keeps them takes the slot: no state is copied. A slot
//! has memory while somebody needs it, and rows that find none run a second time where their seat keeps them ([`seats`]).

mod crew;
mod draws;
mod gather;
mod head;
mod images;
mod load;
mod pages;
mod parked;
mod places;
mod price;
mod records;
mod rounds;
mod seats;
mod serve;
mod table;
mod wide;

pub use head::{RINGS as NANO_GROUP_HEAD_RINGS, nano_group_head_bytes};
pub use load::GroupLoad;
pub(crate) use places::{BLOCK as RANK_BLOCK_BYTES, SCORE_ROOM};
pub(crate) use price::GroupPrice;
pub(crate) use records::first_seat_bytes;

use crate::driver::{
    Arg, Card, DeviceBuffer, DeviceView, GrowableBuffer, LoadedKernel, ModuleMap, PinnedBuffer,
    Stream, StreamKind,
};
use crate::emitter::kernels::nano_chain::{
    ANSWER, BLOCK_POSITIONS, CUTS, GROUP, MOST_ROWS, ROW, RUN, RowForm, SEEN, nano_chain,
    nano_chain_few, nano_chain_grid, nano_chain_numbers, row, run,
};
use crate::emitter::{EmitError, PtxKernel};
use crate::engine::{EngineError, target_of};
use crate::nano_seats::NanoSeatPlaces;
use crate::row_staging::RowStaging;
use crate::stream::{pool_arena, stream_extent_blocks};
use draws::Draws;
use head::GroupHead;
use load::{Embeddings, Held};
use places::{BLOCK, HEADER, HEADS, WIDTH, Work, record_bytes, score_lines};
use records::SlotRanges;
use rounds::Rounds;
use seats::Seats;
use serve::{Again, Call, KeptRow};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use table::{JobBook, Table};
use tenta_tensor_parallel::nemochonk::group::block_positions;
use tenta_tensor_parallel::nemochonk::pass::NanoPassShares;
use wide::{Wide, WideCard, WideLayer};

fn error(e: impl std::fmt::Display) -> EngineError {
    EngineError(e.to_string())
}

/// A row of a pass. The rows of a seat lie behind one another.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct GroupRow {
    seat: usize,
    token: u32,
    position: usize,
    /// The slot of the state in front of the row, which the first of a seat's rows reads, and the one that takes the state
    /// behind it.
    from: usize,
    to: usize,
    /// Where it leaves its readout for the prediction head, zero for nowhere.
    leaves: u64,
}

/// What a pass runs.
#[derive(Clone, Copy, Debug)]
enum Kind {
    Model,
    /// The prediction head, whose rows answer or only go into their rings.
    Head {
        answers: bool,
    },
}

/// The best word of a row with its score, what makes scores of the row's sums, and the word's share of the softmax over the
/// candidates, one of every sixteen words. No word: [`u32::MAX`].
#[derive(Clone, Copy, Debug, PartialEq)]
struct Best {
    word: u32,
    score: f32,
    factor: f32,
    share: f32,
}

/// The passes that a group has tables for. One of fewer rows runs the next table, whose jobs for the others end at once.
const PASSES: [usize; 14] = [1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 28, MOST_ROWS];

/// A pass's jobs on a card.
struct Pass {
    /// The jobs of all passes, once.
    jobs: Arc<DeviceBuffer>,
    /// The numbers of the pass's own in their order, and behind them where its counters begin.
    list: DeviceBuffer,
    count: usize,
    counters: usize,
    exchanges: usize,
    /// The jobs that only a pass with a choice of positions runs: the first in every sparse layer, and how many it has.
    cuts: [usize; CUTS],
    cut: usize,
    #[cfg(test)]
    ends: Vec<usize>,
}

struct Rank {
    /// The chain that notes every job's times, with room for them.
    #[cfg(test)]
    timed: Option<(Arc<LoadedKernel>, DeviceBuffer)>,
    held: Held,
    /// What the wide pass reads of the share.
    wide: Arc<[WideLayer]>,
    work: DeviceBuffer,
    /// The slots of the recurrent states, the bytes from one to the next and those of a state, the cache, and the blocks of
    /// every seat.
    records: DeviceBuffer,
    slot: usize,
    state: usize,
    cache: DeviceBuffer,
    blocks: DeviceBuffer,
    /// Whether the card refuses its next pass or the next names of blocks, once: a test of what a failure leaves.
    #[cfg(test)]
    refused: std::cell::Cell<bool>,
    /// The names of blocks on their way to the card. A region of it has those that came between two passes.
    names: RowStaging,
    chain: Arc<LoadedKernel>,
    few: Arc<LoadedKernel>,
    stream: Stream,
    /// What the host writes and reads: the header and the embeddings, then the word of a lost pass and the answers.
    host: PinnedBuffer,
    passes: BTreeMap<usize, Pass>,
}

/// Where a pass has its header and its embeddings from, and where it leaves its answers: page-locked host memory from an offset on.
struct Sides<'a> {
    header: (&'a PinnedBuffer, usize),
    embedded: (&'a PinnedBuffer, usize),
    back: (&'a PinnedBuffer, usize),
}

impl Rank {
    /// Where a row's answer has the factor that makes scores of its sums.
    const FACTOR: usize = 8;

    fn wide(&self) -> Result<WideCard, EngineError> {
        let whole = |buffer: &DeviceBuffer| buffer.alias(0, buffer.len());
        Ok(WideCard {
            layers: Arc::clone(&self.wide),
            records: whole(&self.records)?,
            slot: self.slot,
            cache: whole(&self.cache)?,
        })
    }

    /// The state of a slot.
    fn state(&self, slot: usize) -> Result<DeviceView<'_>, EngineError> {
        Ok(self.records.view(slot * self.slot, self.state)?)
    }
}

/// Bytes of names of blocks that may be on their way to a card between two passes, which is a whole window of 262,144 positions.
/// The host waits for the card where more come.
const NAMES: usize = 64 << 10;

/// The number of an exchange from which on the group counts anew before its next work. The flags of a sum are compared by their
/// distance, which holds over half the numbers, and a pass has about a hundred of them: that is ten million passes.
const LAST_STAMP: u32 = 1 << 30;

/// The model over a group's cards with its seats.
pub struct NanoGroup {
    /// Dropped first so a pending prompt finishes before its views of the ranks' matrices and work expire.
    wide: Option<Wide>,
    ranks: Vec<Rank>,
    places: Work,
    embeddings: Arc<Embeddings>,
    seats: Mutex<Seats>,
    /// The memory behind the cache of every card where it comes as seats grow, until the pool that gives it takes them.
    caches: Vec<GrowableBuffer>,
    /// The rows that ran a second time.
    again: Again,
    /// The number of the next pass's first exchange. It is never zero, which is what fresh memory has.
    stamp: u32,
    /// Whether a pass failed on its way. The states and the cache may have a part of its rows then, so nobody goes on from them.
    lost: AtomicBool,
    /// The prompt call that stopped.
    call: Option<Call>,
    /// Where the sums of the last call's rows lie that the host may ask for.
    kept: Vec<KeptRow>,
    draws: Vec<Draws>,
    /// The rows of the last pass of decode rows inside a prompt, and its time.
    turn: (usize, Duration),
    head: Option<GroupHead>,
    /// The rounds that are queued behind one another, where the cards wait for a word of the host.
    rounds: Option<Rounds>,
    /// The last stage that a pass runs, for a look at what it left.
    #[cfg(test)]
    last_stage: Option<usize>,
}

impl NanoGroup {
    /// The cards of the group.
    pub(crate) const fn ranks(&self) -> usize {
        self.ranks.len()
    }

    /// Bind the seats of `seats` over what a load brought to the cards. The cache has as many of their blocks as every card has
    /// room for beside `spare` bytes.
    ///
    /// # Errors
    /// Cards that cannot reach each other's memory, or no room.
    pub(crate) fn new(
        load: GroupLoad,
        manifest: &tenta_execution_artifact::ExecutionManifest,
        seats: NanoSeatPlaces,
        coded_prompt: bool,
    ) -> Result<Self, EngineError> {
        let (held, embeddings, rows) = load.finish(manifest)?;
        let cards = held.iter().map(|held| Arc::clone(held.weights.card()));
        let cards: Vec<_> = cards.collect();
        let shares = NanoPassShares::equal(cards.len()).map_err(error)?;
        // no wide pass where the experts have another kind than the tiles that it multiplies, or where a prompt reads `f32`
        let wide_layers = held.iter().map(|held| {
            let layers = held.share.layers.iter();
            layers.map(WideLayer::of).collect::<Option<Vec<_>>>()
        });
        let wide_layers = wide_layers.collect::<Option<Vec<_>>>();
        let wide_layers = wide_layers.filter(|_| coded_prompt && rows.is_some());
        let form = held.first().ok_or("a Nano group of no card")?.share.form();
        if coded_prompt && form == RowForm::Numbers {
            return Err("INT8 prompts over a Nano file whose projections are BF16".into());
        }
        let count = held.len();
        let prompt = match &wide_layers {
            Some(_) => Wide::work(count, &seats),
            None => [0; 2],
        };
        let places = Work::new(form, count, seats.window * block_positions(count), prompt)?;
        let records = SlotRanges::open(&cards, Seats::slots(&seats))?;
        let modules = ModuleMap::new();
        let zeroed = |card: &Arc<Card>, bytes: usize| {
            let buffer = card.alloc(bytes)?;
            buffer.fill(0)?;
            Ok::<_, EngineError>(buffer)
        };
        let works = cards.iter().map(|card| zeroed(card, places.bytes));
        let works: Vec<_> = works.collect::<Result<_, _>>()?;
        let wide = match rows.filter(|_| wide_layers.is_some()) {
            Some(rows) => {
                let own = works.iter();
                let own = own.map(|work| work.alias(places.prompt, prompt.iter().sum()));
                let own = own.collect::<Result<_, _>>()?;
                let tensors = &manifest.tensors;
                Some(Wide::bind(&cards, own, shares, rows, tensors, &seats)?)
            }
            None => None,
        };
        let mut wide_layers = wide_layers.unwrap_or_default().into_iter();
        let mut laid = Vec::with_capacity(count);
        for (held, work) in held.into_iter().zip(works) {
            let card = Arc::clone(held.weights.card());
            let blocks = zeroed(&card, 4 * seats.seats * seats.window)?;
            let table = |rows| Table::new(&held.share, &places, work.address(), rows);
            let tables = PASSES.into_iter().map(table);
            let passes = Pass::lay(&card, tables)?;
            let passes: BTreeMap<_, _> = PASSES.into_iter().zip(passes).collect();
            laid.push((card, held, work, blocks, passes));
        }
        let mut ranks = Vec::with_capacity(count);
        let mut caches = Vec::new();
        for (index, (card, held, work, blocks, passes)) in laid.into_iter().enumerate() {
            let target = target_of(&card)?;
            let load = |kernel: Result<PtxKernel, EmitError>| {
                let kernel = kernel.map_err(|e| EngineError(format!("{e:?}")))?;
                let loaded = modules.load(&card, &kernel.descriptor, &kernel.image);
                loaded.map_err(error)
            };
            let (few, chain) = match form {
                RowForm::Codes => (
                    load(nano_chain_few(target, false))?,
                    load(nano_chain(target))?,
                ),
                RowForm::Numbers => {
                    let chain = load(nano_chain_numbers(target))?;
                    (Arc::clone(&chain), chain)
                }
            };
            ranks.push(Rank {
                #[cfg(test)]
                timed: None,
                cache: if seats.grows {
                    let extent = stream_extent_blocks(&[BLOCK], card.growable_granule()?);
                    pool_arena(&card, (seats.blocks, BLOCK), Some(extent), &mut caches)?
                } else {
                    zeroed(&card, seats.blocks * BLOCK)?
                },
                stream: card.create_stream(StreamKind::blocking())?,
                host: card.alloc_pinned(places.counters)?,
                #[cfg(test)]
                refused: std::cell::Cell::new(false),
                names: RowStaging::new(&card, NAMES)?,
                passes,
                chain,
                few,
                held,
                wide: wide_layers.next().unwrap_or_default().into(),
                work,
                records: records.buffer(index)?,
                slot: records.slot(),
                state: record_bytes(HEADS / count),
                blocks,
            });
        }
        let cards: Vec<Arc<Card>> = ranks
            .iter()
            .map(|rank| Arc::clone(rank.work.card()))
            .collect();
        for (i, card) in cards.iter().enumerate() {
            for (_, peer) in cards.iter().enumerate().filter(|&(j, _)| j != i) {
                card.enable_peer_access(peer)?;
            }
        }
        let draws = cards
            .iter()
            .map(|card| Draws::new(card, &modules, cards.len()))
            .collect::<Result<Vec<_>, _>>()?;
        let embeddings = Arc::new(embeddings);
        let rounds = Rounds::new(&cards, &embeddings, &places)?;
        introduce(&ranks, &places)?;
        Ok(Self {
            ranks,
            places,
            embeddings,
            seats: Mutex::new(Seats::new(seats, seats.blocks, count, records)),
            caches,
            again: Again::default(),
            stamp: 1,
            lost: AtomicBool::new(false),
            call: None,
            kept: Vec::new(),
            draws,
            wide,
            turn: (1, Duration::ZERO),
            head: None,
            rounds,
            #[cfg(test)]
            last_stage: None,
        })
    }

    /// The registers of a thread of the chain, as the driver has them.
    #[must_use]
    pub fn registers(&self) -> Option<i32> {
        self.ranks
            .first()
            .map(|rank| rank.chain.attributes().registers as i32)
    }

    /// The bytes that a pass leaves for the host at most: the word of a lost pass up to the last answer.
    fn stretch_of(places: &Work) -> usize {
        places.best + ANSWER * MOST_ROWS - places.lost
    }

    fn stretch(&self) -> usize {
        Self::stretch_of(&self.places)
    }

    /// Whether a row of a pass sees more than it attends to.
    fn chooses(rows: &[GroupRow]) -> bool {
        rows.iter().any(|row| row.position >= SEEN)
    }

    /// The header of a pass over these rows, one a card.
    ///
    /// # Errors
    /// Rows whose scores do not fit together: [`Work::passes`] keeps them apart.
    fn headers(&self, rows: &[GroupRow]) -> Result<Vec<Vec<u8>>, EngineError> {
        let window = self.seats()?.window_blocks();
        let count = self.ranks.len();
        let mut lines = 0;
        let scores = rows.iter().map(|row| {
            let own = lines;
            lines += score_lines(row.position + 1);
            own as u32
        });
        let scores: Vec<_> = scores.collect();
        if lines > self.places.seen.lines {
            return Err("more scores than a Nano pass has room for".into());
        }
        let mut headers = Vec::with_capacity(count);
        for (n, rank) in self.ranks.iter().enumerate() {
            let slot = |slot: usize| rank.records.address() + (slot * rank.slot) as u64;
            let mut header = vec![0_u8; HEADER];
            let (runs, lines) = header.split_at_mut(MOST_ROWS * RUN);
            let mut first = 0;
            let own = rows.chunk_by(|a, b| a.seat == b.seat);
            for (own, to) in own.zip(runs.as_chunks_mut::<RUN>().0) {
                to[..4].copy_from_slice(&(first as u32).to_le_bytes());
                to[4..8].copy_from_slice(&(own.len() as u32).to_le_bytes());
                to[run::FROM..][..8].copy_from_slice(&slot(own[0].from).to_le_bytes());
                first += own.len();
            }
            let lines = lines.as_chunks_mut::<ROW>().0;
            for ((own, before), to) in rows.iter().zip(&scores).zip(lines) {
                *to = GroupRow::cached(
                    rank.blocks.address() + (4 * own.seat * window) as u64,
                    rank.cache.address(),
                    [own.position, own.position, 0],
                );
                let head = self.head.as_ref();
                let leaves = head.map_or(0, |head| head.readout(n, own.leaves));
                for (at, address) in [(row::RECORD, slot(own.to)), (row::LEAVES, leaves)] {
                    to[at..at + 8].copy_from_slice(&address.to_le_bytes());
                }
                to[row::SCORES..][..4].copy_from_slice(&before.to_le_bytes());
            }
            headers.push(header);
        }
        Ok(headers)
    }

    /// One pass over the rows, at most [`MOST_ROWS`]. The answer is every row's best word.
    ///
    /// # Errors
    /// Rows that no pass takes, or a lost card.
    fn pass(&mut self, rows: &[GroupRow]) -> Result<Vec<Best>, EngineError> {
        if rows.len() > MOST_ROWS {
            return Err("a Nano pass has one to 32 rows".into());
        }
        let headers = self.headers(rows)?;
        let tokens: Vec<_> = rows.iter().map(|row| row.token).collect();
        self.turn_names()?;
        self.run(Kind::Model, &tokens, &headers, Self::chooses(rows))
    }

    /// Let the names of blocks from here on have the region of the pass before the last. Its copies lie ahead of the last pass.
    fn turn_names(&mut self) -> Result<(), EngineError> {
        for rank in &mut self.ranks {
            rank.names.begin(&rank.stream)?;
        }
        Ok(())
    }

    /// Whether the group's states are those of its seats.
    ///
    /// # Errors
    /// A pass failed before.
    pub(super) fn stands(&self) -> Result<(), EngineError> {
        if self.lost.load(Ordering::Acquire) {
            return Err("a Nano group that lost a pass".into());
        }
        Ok(())
    }

    /// The failure that ended the group.
    pub(crate) fn lost(&self) -> Option<EngineError> {
        self.stands().err()
    }

    /// End the group behind a failure of work that a card may have: nobody goes on from what it left, and it lies still before
    /// anybody hears of it. A card that waits for another gives up by itself, and its word of a lost pass stands, so that a pass
    /// queued behind that one gives up at once.
    fn lose(&self) {
        self.lost.store(true, Ordering::Release);
        for rank in &self.ranks {
            // a card that does not answer has nothing on its way that the group could wait for
            let _ = rank.stream.synchronize();
        }
    }

    /// `ran`, with the group lost where it is an error.
    pub(super) fn or_lost<T>(&self, ran: Result<T, EngineError>) -> Result<T, EngineError> {
        if ran.is_err() {
            self.lose();
        }
        ran
    }

    /// Count the exchanges from one again where they come near half of all numbers. The cards are at rest then, and their work has
    /// no number of before: neither a flag nor the word of a row that met no number. Not while a prompt call stands, whose sums lie
    /// in the work, and a call ends long before the numbers do.
    pub(super) fn count_anew(&mut self) -> Result<(), EngineError> {
        if self.stamp < LAST_STAMP || self.call.is_some() {
            return Ok(());
        }
        self.idle()?;
        self.kept.clear();
        for rank in &self.ranks {
            // what the attention of a prompt keeps lies behind all flags, and stays
            rank.work.view(0, self.places.prompt)?.fill(0)?;
        }
        introduce(&self.ranks, &self.places)?;
        self.stamp = 1;
        Ok(())
    }

    /// Run a pass of `kind` over the rows of these tokens, by a header a card. `chooses`: a row chooses the positions that it
    /// attends to.
    ///
    /// # Errors
    /// Rows that no pass takes, or a lost card, which ends the group.
    fn run(
        &mut self,
        kind: Kind,
        tokens: &[u32],
        headers: &[Vec<u8>],
        chooses: bool,
    ) -> Result<Vec<Best>, EngineError> {
        self.stands()?;
        let rows = tokens.len();
        let mut numbers = vec![0_f32; rows * WIDTH];
        for (&token, to) in tokens.iter().zip(numbers.as_chunks_mut::<WIDTH>().0) {
            self.embeddings.row(token, to)?;
        }
        let embedded: Vec<u8> = numbers.into_iter().flat_map(f32::to_le_bytes).collect();
        let ran = self.run_embedded(kind, (rows, &embedded), headers, chooses);
        self.or_lost(ran)
    }

    fn run_embedded(
        &mut self,
        kind: Kind,
        (rows, embedded): (usize, &[u8]),
        headers: &[Vec<u8>],
        chooses: bool,
    ) -> Result<Vec<Best>, EngineError> {
        let places = self.places;
        for (rank, header) in self.ranks.iter_mut().zip(headers) {
            rank.host.copy_in(places.header, header)?;
            rank.host.copy_in(places.embeddings, embedded)?;
        }
        let sides = self.ranks.iter().map(|rank| Sides {
            header: (&rank.host, places.header),
            embedded: (&rank.host, places.embeddings),
            back: (&rank.host, places.lost),
        });
        let sides: Vec<_> = sides.collect();
        let exchanges = self.queue(kind, rows, &sides, chooses)?;
        let mut answers = vec![Vec::with_capacity(self.ranks.len()); rows];
        let mut lost = false;
        for rank in &self.ranks {
            rank.stream.synchronize()?;
            let host = rank.host.as_slice();
            let word = |at: usize| {
                let bytes = host.get(at..at + 4).and_then(|b| b.try_into().ok());
                bytes.map_or(0, u32::from_le_bytes)
            };
            lost |= word(places.lost) != 0;
            for (row, answers) in answers.iter_mut().enumerate() {
                let at = places.best + ANSWER * row;
                answers.push([0, 4, 8, 12].map(|field| word(at + field)));
            }
        }
        if lost {
            return Err("a card of a Nano group waited too long for another".into());
        }
        self.stamp = self.stamp.wrapping_add(exchanges as u32);
        Ok(answers.iter().map(|ranks| Best::of(ranks)).collect())
    }

    /// Queue a pass of `kind` over so many rows, whose headers and embeddings the cards take from `sides` when they come to it, and
    /// leave its answers there. The answer is how many exchanges it has.
    ///
    /// # Errors
    /// Rows that no pass takes, or a card's refusal.
    fn queue(
        &self,
        kind: Kind,
        rows: usize,
        sides: &[Sides<'_>],
        chooses: bool,
    ) -> Result<usize, EngineError> {
        let table = PASSES.into_iter().find(|&most| rows > 0 && most >= rows);
        let table = table.ok_or("no Nano pass")?;
        let count = self.ranks.len();
        let places = self.places;
        let mut exchanges = 0;
        for (n, (rank, side)) in self.ranks.iter().zip(sides).enumerate() {
            #[cfg(test)]
            rank.refuses()?;
            let passes = match kind {
                Kind::Model => Some(&rank.passes),
                Kind::Head { answers } => {
                    let head = self.head.as_ref();
                    head.and_then(|head| head.passes(n, answers))
                }
            };
            let pass = passes.and_then(|passes| passes.get(&table));
            let pass = pass.ok_or("no Nano pass")?;
            exchanges = pass.exchanges;
            let stream = Some(&rank.stream);
            let embedded = rows * 4 * WIDTH;
            for (to, bytes, (host, at)) in [
                (places.header, HEADER, side.header),
                (places.embeddings, embedded, side.embedded),
            ] {
                rank.work
                    .view(to, bytes)?
                    .write_async(host, at, &rank.stream)?;
            }
            let counters = 4 * pass.counters;
            let begins = pass.list.view(4 * pass.count, counters)?;
            let to = rank.work.view(places.counters, counters)?;
            begins.copy_to_async(&to, &rank.stream)?;
            let jobs = pass.count;
            #[cfg(test)]
            let jobs = self.last_stage.map_or(jobs, |stage| pass.ends[stage]);
            let cut = if chooses { 0 } else { pass.cut };
            let jobs = jobs - cut * pass.cuts.iter().filter(|&&first| first < jobs).count();
            let grid = nano_chain_grid(jobs).ok_or("an empty Nano pass")?;
            let at = |place: usize| Arg::U64(rank.work.address() + place as u64);
            let number = |value: usize| Arg::U32(value as u32);
            let mut args = vec![
                Arg::Ptr(&pass.jobs),
                Arg::Ptr(&pass.list),
                at(places.counters),
                at(places.lost),
                at(places.header),
                at(places.peers),
                at(0),
                number(n),
                number(count),
                number(rows),
                number(0),
                Arg::U32(self.stamp),
                number(cut),
            ];
            // the kernel counts in jobs of the list, so every cut stands where it does there
            args.extend(pass.cuts.map(number));
            let chosen = if rows <= GROUP / 2 {
                &rank.few
            } else {
                &rank.chain
            };
            #[cfg(test)]
            if let Some((chain, times)) = &rank.timed {
                args.push(Arg::Ptr(times));
                chain.launch(&grid, &args, stream).map_err(error)?;
            } else {
                chosen.launch(&grid, &args, stream).map_err(error)?;
            }
            #[cfg(not(test))]
            chosen.launch(&grid, &args, stream).map_err(error)?;
            let back = places.best + ANSWER * rows - places.lost;
            let (host, at) = side.back;
            rank.work
                .view(places.lost, back)?
                .read_async(host, at, &rank.stream)?;
        }
        Ok(exchanges)
    }
}

#[cfg(test)]
impl Rank {
    fn refuses(&self) -> Result<(), EngineError> {
        if self.refused.replace(false) {
            return Err("a card that refuses".into());
        }
        Ok(())
    }
}

/// Tell every card where the others' work lies.
fn introduce(ranks: &[Rank], places: &Work) -> Result<(), EngineError> {
    let peers = ranks.iter().map(|rank| rank.work.address());
    let peers: Vec<u8> = peers.flat_map(u64::to_le_bytes).collect();
    for rank in ranks {
        rank.work.view(places.peers, peers.len())?.write(&peers)?;
        rank.work.card().synchronize()?;
    }
    Ok(())
}

impl GroupRow {
    /// A row of a pass's header: the blocks of its cache, the cache, the place of the row in its blocks, how many it sees beside
    /// itself and the place of the first of them.
    fn cached(blocks: u64, cache: u64, [place, last, first]: [usize; 3]) -> [u8; ROW] {
        let mut to = [0; ROW];
        for (at, address) in [(row::BLOCKS, blocks), (row::CACHE, cache)] {
            to[at..at + 8].copy_from_slice(&address.to_le_bytes());
        }
        for (at, number) in [
            (row::POSITION, place),
            (row::LAST, last),
            (row::FIRST, first),
        ] {
            to[at..at + 4].copy_from_slice(&(number as u32).to_le_bytes());
        }
        to
    }
}

impl Best {
    /// The best of what the ranks answer for a row: the score, the word, the factor and what the rank's candidates weigh beside its
    /// best one. The first of equal scores is the one of the lower words.
    fn of(ranks: &[[u32; 4]]) -> Self {
        let mut best = Self {
            word: u32::MAX,
            score: f32::NEG_INFINITY,
            factor: f32::NAN,
            share: f32::NAN,
        };
        for &[score, word, factor, _] in ranks {
            let score = f32::from_bits(score);
            if score > best.score {
                best = Self {
                    word,
                    score,
                    factor: f32::from_bits(factor),
                    ..best
                };
            }
        }
        let weighs = |&[score, _, _, mass]: &[u32; 4]| {
            f32::from_bits(mass) * (f32::from_bits(score) - best.score).exp()
        };
        best.share = 1. / ranks.iter().map(weighs).sum::<f32>();
        best
    }
}

impl Pass {
    /// Bring the jobs of some passes to their card, those that several have once.
    fn lay(
        card: &Arc<Card>,
        tables: impl IntoIterator<Item = Result<Table, EngineError>>,
    ) -> Result<Vec<Self>, EngineError> {
        let mut book = JobBook::default();
        let mut laid = Vec::new();
        for table in tables {
            let mut table = table?;
            let words = [book.take(&table), table.counters.clone()].concat();
            let list = card.alloc(JobBook::list_bytes(&table))?;
            list.write(
                &words
                    .into_iter()
                    .flat_map(u32::to_le_bytes)
                    .collect::<Vec<_>>(),
            )?;
            // the book has them
            let count = std::mem::take(&mut table.jobs).len();
            laid.push((table, count, list));
        }
        let jobs = card.alloc(book.bytes())?;
        let bytes = book.jobs.iter().flat_map(|job| *job.bytes());
        jobs.write(&bytes.collect::<Vec<_>>())?;
        let jobs = Arc::new(jobs);
        let passes = laid.into_iter().map(|(table, count, list)| Self {
            jobs: Arc::clone(&jobs),
            list,
            count,
            counters: table.counters.len(),
            exchanges: table.exchanges,
            cuts: table.cuts,
            cut: table.cut,
            #[cfg(test)]
            ends: table.ends,
        });
        Ok(passes.collect())
    }

    /// The bytes of the pass's jobs in their order.
    #[cfg(test)]
    fn jobs(&self) -> Vec<u8> {
        use crate::emitter::kernels::nano_chain::JOB;
        let mut list = vec![0; 4 * self.count];
        let mut jobs = vec![0; self.jobs.len()];
        let numbers = self.list.view(0, list.len()).unwrap();
        numbers.read(&mut list).unwrap();
        self.jobs.read(&mut jobs).unwrap();
        let numbers = list.as_chunks().0.iter().map(|&b| u32::from_le_bytes(b));
        numbers
            .flat_map(|own| jobs[own as usize * JOB..][..JOB].to_vec())
            .collect()
    }
}

const _: () = assert!(BLOCK_POSITIONS == crate::nano_attention::POSITIONS);

#[cfg(test)]
pub(crate) mod tests;
