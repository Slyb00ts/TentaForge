// =============================================================================
// File: lead.rs
// Description: The buffers of the prompt blocks that stay on a pair of cards, and the host's part of a block while both cards run it.
// Example: units.begin(&mut cards, &team, bound, &seats, (&runs, &[]), (FirstRows::Tokens(&tokens), width))?; while !units.go_on(&mut cards, &team, bound, (left, true))? {} let hidden = units.ended()?;
// =============================================================================

//! The host submits a card's block once and then follows the cards through the layers: it reads what each says is there by
//! [`BlockEvent::Landed`], writes what the cards wait for, and lowers their signal. The rows of a block are
//! shared out over the threads of the prompt call.
//!
//! **A block may stop** behind any layer and go on in a later call. Its planes are its own, so the cards may step other
//! seats in between. How many layers fit in the time that is left follows from how long each took last ([`Clock`]).
//!
//! **A row that is no number** ends its own seat alone. **A block that breaks off** still ends: the host lowers every signal
//! it owes, and the cards run to their last packet over tables that name nothing past a plane. Then the target is lost, as
//! after any broken pass.

use super::block::{
    BLOCK_RUNS, Bench, BlockEvent, CardPlanes, ChoicePlanes, EVENTS, EmbeddingTable, HostPlanes,
    LONE_ROWS, OwnPlanes, PromptPlanes, RoutedTable, RowMatrices, UNIT_ROWS, WIDE_ROWS,
    WrittenRows, shares,
};
use super::drafts::LeftRows;
use super::host::{self, Team};
use super::loan::Loan;
use super::matrix::CodeWidth;
use super::plan::{DECAYS, past};
use super::rows::POWERS;
use super::script::{Joint, Room, Script, Signals, finished, submitted};
use super::seats::SeatRoom;
use super::sparse::{LIST_BYTES, NANO_CHOSEN_POSITIONS};
use super::tables::CardTables;
use super::target::{Forward, PairCard, TargetLayer, TokenMixer};
use super::{NANO, PAIR_CARDS, STREAM_WORDS, refused};
use crate::kernels::qwen::DispatchRunner;
use crate::memory::PoolLedger;
use std::io;
use std::ops::Range;
use std::time::{Duration, Instant};
use tenta_execution_artifact::NEMOCHONK_EXPERTS;
use tenta_schedule::nemochonk::hand_out;
use tenta_tensor_parallel::partition::slice_positions;

/// Rows whose embeddings one host thread sends at a time.
const SENT_ROWS: usize = 8;

/// The bytes the blocks take of each card for its heads of the recurrent layers and a seat of `window` positions, and of
/// the host. The scratch holds what a wide block has there, for the rest of which a budget lends the memory.
pub(super) fn unit_bytes(
    heads: [&Range<usize>; PAIR_CARDS],
    window: usize,
) -> ([Room; PAIR_CARDS], u64) {
    let cards = [0, 1].map(|rank| {
        let usual = CardPlanes::at(Room::default(), rank, heads[rank], window).bytes;
        let lone = CardPlanes::lone(Room::default(), rank, heads[rank], window).bytes;
        Room {
            scratch: usual.scratch.max(lone.scratch),
            ..usual
        }
    });
    (cards, HostPlanes::of().1 + Signals::bytes(EVENTS))
}

/// The buffers of the blocks, before the layers are bound.
pub(super) struct UnitRoom {
    cards: Vec<Joint>,
    signals: Signals,
    host: Joint,
    usual: Berth,
    /// The one of blocks of up to [`LONE_ROWS`], and whether the block under way or the last one lies there.
    lone: Option<LoneBerth>,
    wide: bool,
    heads: [Range<usize>; PAIR_CARDS],
    window: usize,
}

/// Where the planes of a block lie on both cards.
#[derive(Clone, Copy)]
struct Berth {
    planes: [PromptPlanes; PAIR_CARDS],
    own: [OwnPlanes; PAIR_CARDS],
    choice: Option<ChoicePlanes>,
}

impl Berth {
    fn of([near, far]: [CardPlanes; PAIR_CARDS]) -> Self {
        Self {
            planes: [near.all, far.all],
            own: [near.own, far.own],
            choice: far.choice,
        }
    }
}

/// The planes of a wide block over the cards' scratch and memory lent by their budgets.
struct LoneBerth {
    loans: Vec<Loan>,
    berth: Berth,
}

impl UnitRoom {
    /// Allocates what [`unit_bytes`] names beside the scratch of `cards`.
    pub(super) fn open(
        pair: [&PairCard; PAIR_CARDS],
        heads: [Range<usize>; PAIR_CARDS],
        window: usize,
    ) -> io::Result<Self> {
        let runners = pair.map(|card| &card.runner);
        let contexts = runners.map(DispatchRunner::context);
        let (bytes, _) = unit_bytes(heads.each_ref(), window);
        let mut cards = Vec::with_capacity(PAIR_CARDS);
        for (rank, runner) in runners.iter().enumerate() {
            let buffer = runner.allocate_device(bytes[rank].kept)?;
            cards.push(Joint::of(buffer, Some(contexts[1 - rank]))?);
        }
        let peer = Some(contexts[1]);
        let at = |rank: usize| {
            let base = Room {
                kept: cards[rank].buffer.va(),
                scratch: pair[rank].scratch(),
            };
            CardPlanes::at(base, rank, &heads[rank], window)
        };
        let (near, far) = (at(0), at(1));
        let mut room = Self {
            signals: Signals::open(contexts[0], peer, EVENTS)?,
            host: Joint::of(runners[0].allocate(HostPlanes::of().1)?, peer)?,
            usual: Berth::of([near, far]),
            lone: None,
            wide: false,
            heads,
            window,
            cards,
        };
        room.prepare()?;
        Ok(room)
    }

    /// Reserves the addresses of the planes of a wide block, whose memory each card's account in `budgets` lends. They are left
    /// out where the scratch does not hold what lies there.
    fn reserve(&mut self, pair: &[PairCard], budgets: Vec<Option<PoolLedger>>) -> io::Result<()> {
        let mut loans = Vec::with_capacity(PAIR_CARDS);
        let mut planes = Vec::with_capacity(PAIR_CARDS);
        for ((rank, card), budget) in pair.iter().enumerate().zip(budgets) {
            let at = |base| CardPlanes::lone(base, rank, &self.heads[rank], self.window);
            let bytes = at(Room::default()).bytes;
            if bytes.scratch > card.scratch_bytes() {
                return Ok(());
            }
            let peer = pair[PAIR_CARDS - 1 - rank].runner.context();
            let loan = Loan::open(card.runner.context(), Some(peer), bytes.kept, budget)?;
            planes.push(at(Room {
                kept: loan.va(),
                scratch: card.scratch(),
            }));
            loans.push(loan);
        }
        let planes = <[_; PAIR_CARDS]>::try_from(planes);
        let planes = planes.map_err(|_| refused("a wide block off a pair of cards"))?;
        let berth = Berth::of(planes);
        self.lone = Some(LoneBerth { loans, berth });
        Ok(())
    }

    /// Where the block under way lies.
    fn berth(&self) -> &Berth {
        match &self.lone {
            Some(lone) if self.wide => &lone.berth,
            _ => &self.usual,
        }
    }

    /// Writes what every block finds in place.
    fn prepare(&mut self) -> io::Result<()> {
        let powers = POWERS.iter().flat_map(|power| power.to_le_bytes());
        let powers = powers.collect::<Vec<_>>();
        for rank in 0..PAIR_CARDS {
            let planes = self.berth().planes[rank];
            self.write(rank, planes.powers, &powers)?;
            // Whatever a block that breaks off leaves of the lists, each names stored positions.
            for row in 0..planes.capacity {
                self.write(rank, planes.list(row), &[0; LIST_BYTES])?;
            }
        }
        Ok(())
    }

    /// Writes bytes at an address of a card's own planes, which no packet in flight reads.
    pub(super) fn write(&mut self, rank: usize, address: u64, bytes: &[u8]) -> io::Result<()> {
        if let Some(lone) = self.lone.as_mut().filter(|_| self.wide) {
            return lone.loans[rank].write(address, bytes);
        }
        let offset = self.cards[rank].offset(address)?;
        self.cards[rank].buffer.write(offset, bytes)
    }
}

/// Rows of one seat in a block, behind each other.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct BlockRun {
    pub(super) seat: usize,
    /// The position of the first one.
    pub(super) first: usize,
    pub(super) rows: usize,
    /// The rows behind which the seat's state goes to the record that is kept of it.
    pub(super) kept: Option<usize>,
}

/// What the scripts of a block follow from: the rows of its runs and where it keeps their states, whether positions are chosen
/// for them, and the codes its products read.
#[derive(Clone, Debug, PartialEq, Eq)]
struct BlockKind {
    runs: Vec<usize>,
    kept: Vec<Option<usize>>,
    chooses: bool,
    width: CodeWidth,
    table: Option<EmbeddingTable>,
}

/// What a block starts from.
pub(super) enum FirstRows<'a> {
    /// The token of each row, whose embeddings the cards compute.
    Tokens(&'a [u32]),
    /// The embeddings.
    Given(&'a [f32]),
}

impl FirstRows<'_> {
    const fn rows(&self) -> usize {
        match self {
            Self::Tokens(tokens) => tokens.len(),
            Self::Given(words) => words.len() / STREAM_WORDS,
        }
    }
}

/// A block under way.
struct Walk {
    runs: Vec<BlockRun>,
    /// The runs that met a value that is no number.
    dead: Vec<bool>,
    /// The first layer that has not run.
    layer: usize,
}

impl Walk {
    fn rows(&self) -> usize {
        self.runs.iter().map(|run| run.rows).sum()
    }
    fn load(&self) -> Load {
        let rows = self.rows();
        let seen = self.places().map(|(_, place)| place + 1).sum::<usize>();
        let seen = seen / rows.max(1);
        Load { rows, seen }
    }
    /// The run of each row, and the row's position.
    fn places(&self) -> impl Iterator<Item = (usize, usize)> {
        let runs = self.runs.iter().enumerate();
        runs.flat_map(|(at, run)| (run.first..run.first + run.rows).map(move |place| (at, place)))
    }
}

/// What the time of a layer follows from: the rows of a block, and how many positions one of them sees on average.
#[derive(Clone, Copy)]
struct Load {
    rows: usize,
    seen: usize,
}

/// How long each layer took, by the load of its block, and what a call takes in front of the layers and behind them. What the
/// rows say moves a layer's time by a tenth, so a slower time counts at once and a faster one by a quarter.
struct Clock {
    classes: Vec<ClassTimes>,
    /// What came behind the last layer of the last call that answered rows.
    answer: Duration,
    /// How long the prediction head took to store the rows of a whole block, by the time of each.
    stored: Duration,
}

/// The times of a class of blocks. Zero is one that is not known.
#[derive(Clone)]
struct ClassTimes {
    /// How long a part took to the middle of its first layer.
    lead: Duration,
    layers: [Duration; NANO.layers],
}

impl Default for Clock {
    fn default() -> Self {
        let unknown = ClassTimes {
            lead: Duration::ZERO,
            layers: [Duration::ZERO; NANO.layers],
        };
        Self {
            classes: vec![unknown; Self::SIZES * Self::DEPTHS],
            answer: Duration::ZERO,
            stored: Duration::ZERO,
        }
    }
}

impl Clock {
    /// The classes of rows, and of the positions these see. Past the last depth a row reads a choice of its positions.
    const SIZES: usize = 16;
    const DEPTHS: usize = 9;
    /// What a layer takes that has not run yet: more than any does.
    const UNKNOWN: Duration = Duration::from_millis(15);
    /// What the host does behind a call before the next round, which the call leaves free.
    const SPARE: Duration = Duration::from_millis(2);
    /// The loads of a class are close enough to each other for one figure.
    fn class(load: Load) -> (usize, usize) {
        let size = (load.rows * Self::SIZES).div_ceil(UNIT_ROWS) - 1;
        let depth = load.seen * (Self::DEPTHS - 1) / NANO_CHOSEN_POSITIONS;
        (size, depth.min(Self::DEPTHS - 1))
    }
    /// The figure of a load, or where it is not known the one of the next depth that is, deeper ones first, and then of the
    /// next size: fewer rows take no longer. A borrowed figure counts a sixteenth more, for other words and a shallower depth.
    fn known(&self, load: Load, time: impl Fn(&ClassTimes) -> Duration) -> Option<Duration> {
        let (size, depth) = Self::class(load);
        let sizes = self.classes.chunks(Self::DEPTHS).skip(size);
        let mut near = sizes.flat_map(|depths| {
            let (shallower, deeper) = depths.split_at(depth);
            deeper.iter().chain(shallower.iter().rev())
        });
        let own = near.next().map(&time).filter(|took| !took.is_zero());
        own.or_else(|| {
            let mut near = near.map(time);
            near.find(|took| !took.is_zero())
                .map(|took| took + took / 16)
        })
    }
    /// The layers from `layer` on that a block runs in the time that is left, one at the least. `answers` says that the rows
    /// of the call follow its last layer. A part that counts on a borrowed figure ends a layer early, for the figure may be
    /// short.
    fn reach(&self, load: Load, layer: usize, left: Option<Duration>, answers: bool) -> usize {
        let Some(left) = left.filter(|_| load.rows <= UNIT_ROWS) else {
            return NANO.layers;
        };
        let lead = self.known(load, |class| class.lead).unwrap_or_default();
        let mut left = left.saturating_sub(lead + Self::SPARE);
        let (size, depth) = Self::class(load);
        let own = &self.classes[size * Self::DEPTHS + depth].layers;
        let mut borrows = false;
        let mut end = layer;
        while end < NANO.layers {
            let took = self.known(load, |class| class.layers[end]);
            let borrowed = took.is_some() && own[end].is_zero();
            let mut took = took.unwrap_or(Self::UNKNOWN);
            if end + 1 == NANO.layers {
                took += self.stored * load.rows as u32 / UNIT_ROWS as u32;
                took += if answers { self.answer } else { Duration::ZERO };
            }
            left = match left.checked_sub(took) {
                Some(left) => left,
                None => break,
            };
            borrows |= borrowed;
            end += 1;
        }
        (end - usize::from(borrows)).max(layer + 1)
    }
    fn timed(known: &mut Duration, took: Duration) {
        *known = took.max(known.saturating_sub(known.saturating_sub(took) / 4));
    }
    /// Notes when a part began, when each of its layers from `first` on came to its middle, and when the last one ended.
    fn note(
        &mut self,
        load: Load,
        first: usize,
        [began, ended]: [Instant; 2],
        middles: &[Instant],
    ) {
        let (size, depth) = Self::class(load);
        let class = &mut self.classes[size * Self::DEPTHS + depth];
        if let Some(middle) = middles.first() {
            Self::timed(&mut class.lead, middle.duration_since(began));
        }
        let ends = middles.iter().skip(1).chain([&ended]);
        for (layer, (from, to)) in middles.iter().zip(ends).enumerate() {
            Self::timed(&mut class.layers[first + layer], to.duration_since(*from));
        }
    }
}

/// The blocks of a pair, ready to run.
pub(super) struct Units {
    room: UnitRoom,
    /// What each card multiplies its own rows by.
    matrices: [Vec<RowMatrices>; PAIR_CARDS],
    /// What the cards compute the embeddings of a block with, for a type that has a program.
    embeddings: Option<EmbeddingTable>,
    /// The scripts of the last block, and the table of its experts.
    scripts: Option<(BlockKind, [Script; PAIR_CARDS])>,
    table: RoutedTable,
    walk: Option<Walk>,
    clock: Clock,
    /// Whether the exponents follow from binary64 dots, as a step's do, and not from the card's product.
    #[cfg(test)]
    pub(super) wide_dots: bool,
}

/// The layers of a target and what the cards read of them beside their matrices.
pub(super) type BoundLayers<'a> = (&'a [TargetLayer], &'a CardTables);

impl Units {
    pub(super) fn of(
        room: UnitRoom,
        matrices: [Vec<RowMatrices>; PAIR_CARDS],
        embeddings: Option<EmbeddingTable>,
        bound: BoundLayers<'_>,
    ) -> io::Result<Self> {
        let mut units = Self {
            room,
            matrices,
            embeddings,
            scripts: None,
            table: RoutedTable::idle(UNIT_ROWS, CodeWidth::Int8),
            walk: None,
            clock: Clock::default(),
            #[cfg(test)]
            wide_dots: false,
        };
        // A file the blocks cannot take is refused here and not inside a prompt.
        let chooses = units.room.usual.choice.is_some();
        for (rows, width) in [(WIDE_ROWS, CodeWidth::Int16), (UNIT_ROWS, CodeWidth::Int8)] {
            let kind = BlockKind {
                runs: vec![rows],
                kept: vec![None],
                chooses,
                width,
                table: embeddings,
            };
            units.script(&kind, bound)?;
        }
        Ok(units)
    }

    /// Makes blocks of up to [`LONE_ROWS`] possible, with memory that `budgets` lend while the seats leave it idle.
    pub(super) fn widen(
        &mut self,
        cards: &[PairCard],
        budgets: Vec<Option<PoolLedger>>,
        bound: BoundLayers<'_>,
    ) -> io::Result<()> {
        self.room.reserve(cards, budgets)?;
        let kind = BlockKind {
            runs: vec![LONE_ROWS],
            kept: vec![None],
            chooses: self.room.usual.choice.is_some(),
            width: CodeWidth::Int8,
            table: self.embeddings,
        };
        self.room.wide = true;
        // A window whose choices are more packets than a launch takes has no wide block.
        if self.room.lone.is_some() && self.written(&kind, bound).is_err() {
            self.room.lone = None;
        }
        self.room.wide = false;
        Ok(())
    }

    /// What a wide block takes of each card's budget while it has its memory. None where there are no wide blocks.
    pub(super) fn lone_bytes(&self) -> Option<Vec<u64>> {
        let lone = self.room.lone.as_ref()?;
        Some(lone.loans.iter().map(Loan::charge).collect())
    }

    /// Whether they have it.
    pub(super) fn has_lone(&self) -> bool {
        let lone = self.room.lone.as_ref();
        lone.is_some_and(|lone| lone.loans.iter().all(Loan::taken))
    }

    /// Takes it on both cards, or on none, which the answer false says, where a budget is short.
    pub(super) fn take_lone(&mut self) -> io::Result<bool> {
        let Some(lone) = &mut self.room.lone else {
            return Ok(false);
        };
        for loan in &mut lone.loans {
            if !loan.take()? {
                self.give_lone()?;
                return Ok(false);
            }
        }
        self.scripts = None;
        self.room.wide = true;
        self.room.prepare()?;
        self.room.wide = false;
        Ok(true)
    }

    /// Gives it back. No block is under way. The answer says whether there was any.
    pub(super) fn give_lone(&mut self) -> io::Result<bool> {
        let Some(lone) = &mut self.room.lone else {
            return Ok(false);
        };
        let taken = lone.loans.iter().any(Loan::taken);
        lone.loans.iter_mut().try_for_each(Loan::give_back)?;
        if self.room.wide {
            (self.scripts, self.room.wide) = (None, false);
        }
        Ok(taken)
    }

    /// Whether the cards compute the embeddings of a block's tokens.
    pub(super) const fn embeds(&self) -> bool {
        self.embeddings.is_some()
    }

    fn script(&mut self, kind: &BlockKind, bound: BoundLayers<'_>) -> io::Result<()> {
        if self.scripts.as_ref().is_some_and(|(held, _)| held == kind) {
            return Ok(());
        }
        self.scripts = None;
        let written = self.written(kind, bound)?;
        self.table = RoutedTable::idle(kind.runs.iter().sum(), kind.width);
        let mut scripts = Vec::with_capacity(PAIR_CARDS);
        for (rank, card) in written.into_iter().enumerate() {
            for (address, bytes) in card.records {
                self.room.write(rank, address, &bytes)?;
            }
            scripts.push(card.script);
        }
        let scripts = scripts.try_into();
        self.scripts = Some((
            kind.clone(),
            scripts.map_err(|_| refused("a card without its script"))?,
        ));
        Ok(())
    }

    /// The scripts of a block where it lies, and what its cards have to hold first.
    fn written(
        &self,
        kind: &BlockKind,
        bound: BoundLayers<'_>,
    ) -> io::Result<[WrittenRows; PAIR_CARDS]> {
        let BlockKind {
            ref runs,
            ref kept,
            chooses,
            width,
            table,
        } = *kind;
        let rows = runs.iter().sum();
        let berth = self.room.berth();
        if chooses && berth.choice.is_none() {
            return Err(refused("a choice of positions in a window that has none"));
        }
        let bench = Bench {
            layers: bound.0,
            matrices: &self.matrices,
            tables: bound.1,
            cards: berth.planes,
            own: berth.own,
            choice: berth.choice.filter(|_| chooses),
            host: (HostPlanes::of().0, self.room.host.buffer.va()),
            signals: self.room.signals.va(),
            runs,
            kept,
            rows,
            width,
            table,
        };
        bench.scripts()
    }

    fn lower(&mut self, layer: usize, event: BlockEvent) -> io::Result<()> {
        self.room.signals.lower(event.slot(layer))
    }

    fn lower_all(&mut self, events: &[BlockEvent]) -> io::Result<()> {
        for layer in 0..NANO.layers {
            for &event in events {
                self.lower(layer, event)?;
            }
        }
        Ok(())
    }

    /// Waits until each card that has rows of the block has told the host so of a layer.
    fn told(
        &self,
        layer: usize,
        event: fn(usize) -> BlockEvent,
        shares: &[Range<usize>; PAIR_CARDS],
    ) -> io::Result<()> {
        for rank in (0..PAIR_CARDS).filter(|&rank| !shares[rank].is_empty()) {
            let slot = event(rank).slot(layer);
            let what = || format!("layer {layer} of a block");
            self.room.signals.await_lowered(slot, rank, what)?;
        }
        Ok(())
    }

    /// Puts a block in place, one of `first` for each of its positions, which wait in the scratch: nothing but
    /// [`Self::go_on`] may run behind this. Each seat has the blocks of its positions,
    /// and the record its programs step stays where it is until the block has [`Self::ended`]. A block that was under way
    /// is dropped. The rows of `left`, each run of them from its number in the block on, go to their places behind the last
    /// layer.
    pub(super) fn begin(
        &mut self,
        cards: &mut [PairCard],
        team: &Team,
        bound: BoundLayers<'_>,
        seats: &SeatRoom,
        (runs, left): (&[BlockRun], &[(usize, LeftRows)]),
        (first, width): (FirstRows<'_>, CodeWidth),
    ) -> io::Result<()> {
        self.walk = None;
        let walk = Walk {
            runs: runs.to_vec(),
            dead: vec![false; runs.len()],
            layer: 0,
        };
        if first.rows() != walk.rows() || runs.len() > BLOCK_RUNS {
            return Err(refused("a block of other rows than its embeddings"));
        }
        let kind = BlockKind {
            runs: runs.iter().map(|run| run.rows).collect(),
            kept: runs.iter().map(|run| run.kept).collect(),
            chooses: { runs.iter() }.any(|run| run.first + run.rows > NANO_CHOSEN_POSITIONS),
            width,
            table: match first {
                FirstRows::Tokens(_) => self.embeddings,
                FirstRows::Given(_) => None,
            },
        };
        self.room.wide = walk.rows() > UNIT_ROWS;
        if self.room.wide && !self.has_lone() {
            return Err(refused("a wide block without its memory"));
        }
        self.script(&kind, bound)?;
        let berth = *self.room.berth();
        for (rank, planes) in berth.planes.iter().enumerate() {
            // The programs of a block read the seat's two addresses of an entry alone.
            let entries = runs.iter().flat_map(|run| {
                let [record, list] = seats.entry(rank, run.seat);
                [record, list, 0, 0]
            });
            let entries = entries.flat_map(u64::to_le_bytes).collect::<Vec<_>>();
            self.room.write(rank, planes.entries, &entries)?;
            let entry = |(run, place): (usize, usize)| {
                seats.row_entry(rank, runs[run].seat, place, planes.scrap)
            };
            let entries = walk.places().map(entry).collect::<io::Result<Vec<_>>>()?;
            self.room
                .write(rank, planes.row_entries, entries.as_flattened())?;
        }
        let seen = { walk.places() }
            .map(|(_, place)| place + 1)
            .collect::<Vec<_>>();
        self.ready(cards, team, &seen, &kind, &first)?;
        let (_, scripts) =
            { self.scripts.as_mut() }.ok_or_else(|| refused("a block without its scripts"))?;
        let shares = shares(seen.len(), width);
        let cards = scripts.iter_mut().zip(&berth.own).zip(shares);
        for (rank, ((script, own), share)) in cards.enumerate() {
            script.set(|row| seen[row])?;
            script.keep(|run, kept| match kept {
                true => seats.kept(rank, runs[run].seat),
                false => Some(seats.entry(rank, runs[run].seat)[0]),
            })?;
            let copies = left.iter().filter_map(|&(first, left)| {
                let rows = first.max(share.start)..(first + left.rows()).min(share.end);
                (!rows.is_empty()).then(|| {
                    let from = past(own.read, (rows.start - share.start) * STREAM_WORDS);
                    left.part(rows.start - first..rows.end - first).copied(from)
                })
            });
            script.ask([copies.collect::<io::Result<Vec<_>>>()?]);
        }
        self.walk = Some(walk);
        Ok(())
    }

    /// Runs the next layers of the block under way: as many as end within `left`, one at the least, or all of them.
    /// `answers` says that the rows of the call follow this block and have to end in that time too. The answer is whether the
    /// last layer has run. The cards are idle before and behind it.
    ///
    /// # Errors
    ///
    /// A card's refusal. The layers of the block's seats then stand at different positions.
    pub(super) fn go_on(
        &mut self,
        cards: &mut [PairCard],
        team: &Team,
        (layers, _): BoundLayers<'_>,
        (left, answers): (Option<Duration>, bool),
    ) -> io::Result<bool> {
        let began = Instant::now();
        let walk = self.walk.take();
        let mut walk = walk.ok_or_else(|| refused("no block is under way"))?;
        let scripts = self.scripts.take();
        let (kind, scripts) = scripts.ok_or_else(|| refused("a block without its scripts"))?;
        if cards.len() != PAIR_CARDS {
            return Err(refused("a block on no pair"));
        }
        let load = walk.load();
        let part = walk.layer..self.clock.reach(load, walk.layer, left, answers);
        let parts = [
            scripts[0].part(part.clone())?,
            scripts[1].part(part.clone())?,
        ];
        let mut tickets = Vec::with_capacity(PAIR_CARDS);
        let mut middles = Vec::with_capacity(part.len());
        let mut outcome = cards.iter_mut().zip(&parts).try_for_each(|(card, part)| {
            tickets.push(submitted(&mut card.runner, part, None)?);
            Ok(())
        });
        if outcome.is_ok() {
            let part = (&layers[part.clone()], part.start);
            outcome = self.follow(team, part, cards, (&mut walk, kind.width), &mut middles);
            match &outcome {
                Ok(()) => {}
                // A card stands still, so nobody else lowers what it owes the other one.
                Err(error) if error.kind() == io::ErrorKind::TimedOut => {
                    self.lower_all(&BlockEvent::ALL)?;
                }
                Err(_) => self.lower_all(&BlockEvent::HOST)?,
            }
        } else {
            // At most the first card runs, alone.
            self.lower_all(&BlockEvent::ALL)?;
        }
        for (rank, ticket) in tickets.iter().enumerate().rev() {
            let waited = finished(&mut cards[rank].runner, ticket, parts[rank].plan, None);
            if waited.is_err() {
                self.lower_all(&BlockEvent::ALL)?;
            }
            outcome = outcome.and(waited);
        }
        self.scripts = Some((kind, scripts));
        outcome?;
        // Nobody waits for a wide block, and none of its parts is foretold.
        if load.rows <= UNIT_ROWS {
            let took = [began, Instant::now()];
            self.clock.note(load, part.start, took, &middles);
        }
        walk.layer = part.end;
        self.walk = Some(walk);
        Ok(part.end == layers.len())
    }

    /// The last hidden row of each run of the block, whose last layer has run. A run that met a value that is no number has
    /// none.
    pub(super) fn ended(&mut self) -> io::Result<Vec<Option<Vec<f32>>>> {
        let walk = self.walk.take().filter(|walk| walk.layer == NANO.layers);
        let mut walk = walk.ok_or_else(|| refused("a block that has not ended"))?;
        let planes = HostPlanes::of().0;
        let places = walk.places().enumerate().collect::<Vec<_>>();
        for (row, (run, _)) in places {
            let fault = self
                .room
                .host
                .buffer
                .read_u32_volatile(planes.fault + row * 4)?;
            walk.dead[run] |= fault != 0;
        }
        let rows = walk.dead.iter().enumerate().map(|(run, &dead)| {
            let at = planes.hidden + run * STREAM_WORDS * 4;
            let row = || self.room.host.buffer.read_f32(at, STREAM_WORDS);
            (!dead).then(row).transpose()
        });
        rows.collect()
    }

    /// Notes how long the rows of a call took behind its last layer.
    pub(super) fn answered(&mut self, took: Duration) {
        Clock::timed(&mut self.clock.answer, took);
    }

    /// Notes how long the prediction head took to store so many rows of a block behind its last layer.
    pub(super) fn stored(&mut self, rows: usize, took: Duration) {
        // The few rows of a small block say little of a whole one.
        if (UNIT_ROWS / 4..=UNIT_ROWS).contains(&rows) {
            let whole = took * UNIT_ROWS as u32 / rows as u32;
            Clock::timed(&mut self.clock.stored, whole);
        }
    }

    /// Where the normed last rows of the block that has just ended lie, each on the card that ran it.
    pub(super) fn normed_rows(&self, rows: usize, width: CodeWidth) -> Vec<u64> {
        let shares = shares(rows, width);
        let own = self.room.berth().own.iter().zip(shares);
        let places = own.flat_map(|(own, share)| {
            (0..share.len()).map(move |row| past(own.read, row * STREAM_WORDS))
        });
        places.collect()
    }

    /// Drops the block under way. The records its programs stepped are worth nothing.
    pub(super) fn lapse(&mut self) {
        self.walk = None;
    }

    /// Puts in place what a block starts from, and raises every signal. `seen` is how many positions each row sees.
    fn ready(
        &mut self,
        cards: &mut [PairCard],
        team: &Team,
        seen: &[usize],
        kind: &BlockKind,
        first: &FirstRows<'_>,
    ) -> io::Result<()> {
        let rows = seen.len();
        let counted = |count: &dyn Fn(usize) -> usize| {
            let counts = seen.iter().map(|&visible| count(visible) as u32);
            counts.flat_map(u32::to_le_bytes).collect::<Vec<_>>()
        };
        let berth = *self.room.berth();
        if let Some(choice) = berth.choice.filter(|_| kind.chooses) {
            self.room
                .write(1, choice.visible, &counted(&|visible| visible))?;
        } else {
            for (rank, planes) in berth.planes.iter().enumerate() {
                let counts = counted(&|visible| slice_positions(visible, rank, PAIR_CARDS));
                self.room.write(rank, planes.counts, &counts)?;
            }
        }
        let HostPlanes { fault, tokens, .. } = HostPlanes::of().0;
        match first {
            FirstRows::Tokens(ids) => {
                let ids = ids.iter().flat_map(|id| id.to_le_bytes());
                self.room
                    .host
                    .buffer
                    .write(tokens, &ids.collect::<Vec<_>>())?;
            }
            FirstRows::Given(embeddings) => {
                let chunk = SENT_ROWS * STREAM_WORDS;
                let mut parts = Vec::with_capacity(rows.div_ceil(SENT_ROWS) + 1);
                let shares = shares(rows, kind.width);
                for ((card, own), rows) in cards.iter_mut().zip(&berth.own).zip(shares) {
                    let words = &embeddings[rows.start * STREAM_WORDS..rows.end * STREAM_WORDS];
                    if !words.is_empty() {
                        let places = card.scratch_parts(own.embedded, words.len(), chunk)?;
                        parts.extend(places.into_iter().zip(words.chunks(chunk)));
                    }
                }
                hand_out(team, parts.into_iter(), |_, (mut part, rows)| {
                    part.write(0, rows).ok()
                })
                .ok_or_else(|| refused("a block's embeddings did not reach their card"))?;
            }
        }
        self.room.host.buffer.write(fault, &vec![0; rows * 4])?;
        self.room.signals.raise()?;
        let scripts = self.scripts.iter().flat_map(|(_, scripts)| scripts);
        for (signal, count) in scripts.flat_map(Script::lowered_often) {
            self.room.signals.raise_to(signal, count)?;
        }
        Ok(())
    }

    /// The host's part of the layers from `first` on, in order. It notes when each has landed.
    fn follow(
        &mut self,
        team: &Team,
        (layers, first): (&[TargetLayer], usize),
        cards: &mut [PairCard],
        (walk, width): (&mut Walk, CodeWidth),
        middles: &mut Vec<Instant>,
    ) -> io::Result<()> {
        let planes = HostPlanes::of().0;
        let rows = walk.rows();
        let shares = shares(rows, width);
        let berth = *self.room.berth();
        for (id, layer) in (first..).zip(layers) {
            self.told(id, BlockEvent::Landed, &shares)?;
            middles.push(Instant::now());
            match &layer.attention {
                TokenMixer::Recurrent(layer) => {
                    #[cfg(test)]
                    let read = self.wide_dots.then(|| self.normed(&shares)).transpose()?;
                    let dots = self
                        .room
                        .host
                        .buffer
                        .f32_window_mut(planes.dots, rows * DECAYS)?;
                    let dots = dots.as_chunks::<DECAYS>().0;
                    let of = |row: usize| layer.decays.exponents_of(&dots[row].map(f64::from));
                    #[cfg(test)]
                    let of = |row: usize| match &read {
                        Some(read) => layer
                            .decays
                            .exponents(&read[row * STREAM_WORDS..][..STREAM_WORDS]),
                        None => of(row),
                    };
                    let exponents = host::abreast(team, rows, of)
                        .ok_or_else(|| refused("a row without its exponents"))?;
                    for (rank, card) in cards.iter_mut().enumerate() {
                        let heads = self.room.heads[rank].clone();
                        let planes = &berth.planes[rank];
                        let rates = planes.stepped(&heads).rates;
                        // The strengths behind a row's exponents are the card's to write, later.
                        let mut words = vec![0.; rows * rates.stride];
                        let rows = words.chunks_exact_mut(rates.stride);
                        for (row, exponents) in rows.zip(&exponents) {
                            row[..heads.len()].copy_from_slice(&exponents[heads.clone()]);
                        }
                        let to = planes.heads + (rates.first * 4) as u64;
                        card.write_scratch(to, &words)?;
                    }
                }
                // The cards store its positions themselves.
                TokenMixer::Sparse(_) => {}
            }
            self.lower(id, BlockEvent::Stored)?;
            if let Forward::Routed(layer) = &layer.forward {
                self.told(id, BlockEvent::Scored, &shares)?;
                let scores = self
                    .room
                    .host
                    .buffer
                    .f32_window_mut(planes.scores, rows * NEMOCHONK_EXPERTS)?;
                let routed = host::route_block(team, scores, &layer.bias, rows).or_else(|| {
                    // The rows of a seat that ends here run through some experts, so the others find theirs.
                    let lines = scores.as_chunks_mut::<NEMOCHONK_EXPERTS>().0;
                    for (row, (run, _)) in lines.iter_mut().zip(walk.places().collect::<Vec<_>>()) {
                        if !host::finite(row) {
                            row.fill(0.);
                            walk.dead[run] = true;
                        }
                    }
                    host::route_block(team, scores, &layer.bias, rows)
                });
                let (weights, order) =
                    routed.ok_or_else(|| refused("a row without its experts"))?;
                for (rank, planes) in berth.planes.iter().enumerate() {
                    let bank = layer
                        .banks
                        .get(rank)
                        .ok_or_else(|| refused("a card without experts"))?;
                    self.table.fill(&order, &layer.experts, bank, &weights)?;
                    let words = self.table.words().iter();
                    let bytes = words
                        .flat_map(|word| word.to_le_bytes())
                        .collect::<Vec<_>>();
                    self.room.write(rank, planes.table, &bytes)?;
                }
                self.lower(id, BlockEvent::Routed)?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
impl Units {
    /// The normalized rows the recurrent layer reads that stands now.
    fn normed(&self, shares: &[Range<usize>; PAIR_CARDS]) -> io::Result<Vec<f32>> {
        let mut all = Vec::new();
        for ((card, own), rows) in self.room.cards.iter().zip(&self.room.usual.own).zip(shares) {
            let at = card.offset(own.read)?;
            all.extend(card.buffer.read_f32(at, rows.len() * STREAM_WORDS)?);
        }
        Ok(all)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A part ends behind the last layer that fits beside what comes before its first middle, and one layer runs at least.
    #[test]
    fn a_part_ends_where_its_time_does() {
        let ms = Duration::from_millis;
        let of = |rows, seen| Load { rows, seen };
        let whole = of(UNIT_ROWS, 1024);
        let mut clock = Clock::default();
        assert_eq!(clock.reach(whole, 0, None, true), NANO.layers);
        assert_eq!(clock.reach(whole, 0, Some(ms(47)), false), 3);
        // Every layer of 2,048 rows takes 5 ms, and the first of a part has its middle after 3.
        let began = Instant::now();
        let middles = (0..NANO.layers as u64).map(|layer| began + ms(3 + 5 * layer));
        let middles = middles.collect::<Vec<_>>();
        let ended = began + ms(3 + 5 * NANO.layers as u64);
        clock.note(whole, 0, [began, ended], &middles);
        assert_eq!(clock.reach(whole, 0, Some(ms(100)), false), 19);
        assert_eq!(clock.reach(whole, 0, Some(ms(99)), false), 18);
        assert_eq!(clock.reach(whole, 7, Some(ms(0)), false), 8);
        let last = NANO.layers - 1;
        assert_eq!(clock.reach(whole, 38, Some(ms(100)), false), NANO.layers);
        // The rows of a call have to end in its time too, and a part that has only the last layer left runs it.
        clock.answer = ms(4);
        let left = ms(3 + 2 + 5 * 2 + 4);
        assert_eq!(clock.reach(whole, last - 1, Some(left), true), NANO.layers);
        assert_eq!(clock.reach(whole, last - 1, Some(left - ms(1)), true), last);
        assert_eq!(
            clock.reach(whole, last - 1, Some(left - ms(4)), false),
            NANO.layers
        );
        assert_eq!(clock.reach(whole, last, Some(ms(0)), true), NANO.layers);
        // Fewer rows have the figures of the next class that is known, until they have their own, and end a layer early on them.
        assert_eq!(clock.reach(of(1, 1), 0, Some(ms(100)), false), 16);
        clock.note(of(1, 1), 4, [began, began + ms(2)], &[began + ms(1)]);
        assert_eq!(clock.reach(of(1, 1), 4, Some(ms(10)), false), 5);
    }

    /// The parts of a prompt keep their own figures, so the next prompt's first part is not foretold by this one's last.
    #[test]
    fn a_depth_keeps_its_own_time() {
        let ms = Duration::from_millis;
        let began = Instant::now();
        let mut clock = Clock::default();
        let at = |part: usize| Load {
            rows: 1024,
            seen: 256 * part + 128,
        };
        let known = |clock: &Clock, part| clock.known(at(part), |class| class.layers[0]);
        for (part, took) in [(1, 16), (3, 32)] {
            clock.note(at(part), 0, [began, began + ms(took)], &[began]);
        }
        assert_eq!(
            [0, 1, 2, 3, 6].map(|part| known(&clock, part)),
            [17, 16, 34, 32, 34].map(|took| Some(ms(took)))
        );
        // A slower time counts at once, a faster one by a quarter.
        for (took, stands) in [(18, 18), (10, 16), (16, 16)] {
            clock.note(at(1), 0, [began, began + ms(took)], &[began]);
            assert_eq!(known(&clock, 1), Some(ms(stands)));
        }
        // Behind the positions a row reads whole there is one class.
        let far = [NANO_CHOSEN_POSITIONS, 200_000].map(|seen| Clock::class(Load { rows: 1, seen }));
        assert_eq!(far, [(0, Clock::DEPTHS - 1); 2]);
    }
}
