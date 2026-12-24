// =============================================================================
// File: lead.rs
// Description: The buffers of the prompt blocks that stay on a pair of cards, and the host's part of a block while both cards run it.
// Example: units.begin(&mut cards, &team, bound, &seats, &runs, (&embeddings, width))?; while !units.go_on(&mut cards, &team, bound, &mut seats, left)? {} let hidden = units.ended()?;
// =============================================================================

//! The host submits a card's block once and then follows the first card through the layers: it reads what
//! [`BlockEvent::Landed`] says is there, writes what the cards wait for, and lowers their signal. The rows of a block are
//! shared out over the threads of the prompt call.
//!
//! **A block may stop** behind any layer and go on in a later call. Its planes are its own, so the cards may step other
//! seats in between. How many layers fit in the time that is left follows from how long each took last ([`Clock`]).
//!
//! **A row that is no number** ends its own seat alone. **A block that breaks off** still ends: the host lowers every signal
//! it owes, and the cards run to their last packet over tables that name nothing past a plane. Then the target is lost, as
//! after any broken pass.

use super::block::{
    BLOCK_RUNS, Bench, BlockEvent, CardPlanes, ChoicePlanes, EVENTS, FirstPlanes, HostPlanes,
    POSITION_WORDS, PromptPlanes, RoutedTable, UNIT_ROWS, WIDE_ROWS,
};
use super::host::{self, Team};
use super::matrix::CodeWidth;
use super::plan::{DECAYS, HeadPlanes, ProductMatrix};
use super::rows::POWERS;
use super::script::{Joint, Room, Script, Signals, submitted};
use super::seats::SeatRoom;
use super::sparse::{LIST_BYTES, NANO_CHOSEN_POSITIONS};
use super::tables::CardTables;
use super::target::{Forward, PairCard, TargetLayer, TokenMixer};
use super::{NANO, PAIR_CARDS, STREAM_WORDS, refused};
use crate::kernels::qwen::DispatchRunner;
use std::io;
use std::ops::Range;
use std::time::{Duration, Instant};
use tenta_execution_artifact::NEMOCHONK_EXPERTS;
use tenta_schedule::nemochonk::hand_out;
use tenta_tensor_parallel::partition::slice_positions;

/// Rows whose embeddings one host thread sends at a time.
const SENT_ROWS: usize = 8;

/// The bytes the blocks take of each card for its heads of the recurrent layers and a seat of `window` positions, and of
/// the host.
pub(super) fn unit_bytes(
    heads: [&Range<usize>; PAIR_CARDS],
    window: usize,
) -> ([Room; PAIR_CARDS], u64) {
    let cards = [0, 1].map(|rank| CardPlanes::at(Room::default(), rank, heads[rank], window).bytes);
    (cards, HostPlanes::of().1 + Signals::bytes(EVENTS))
}

/// The buffers of the blocks, before the layers are bound.
pub(super) struct UnitRoom {
    cards: Vec<Joint>,
    signals: Signals,
    host: Joint,
    planes: [PromptPlanes; PAIR_CARDS],
    first: FirstPlanes,
    choice: Option<ChoicePlanes>,
    heads: [Range<usize>; PAIR_CARDS],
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
            // The second card names the scores there that are no number.
            host: Joint::of(runners[0].allocate(HostPlanes::of().1)?, peer)?,
            planes: [near.own, far.own],
            first: near.first,
            choice: far.choice,
            heads,
            cards,
        };
        let powers = POWERS.iter().flat_map(|power| power.to_le_bytes());
        let powers = powers.collect::<Vec<_>>();
        for rank in 0..PAIR_CARDS {
            let planes = room.planes[rank];
            room.write(rank, planes.powers, &powers)?;
            // Whatever a block that breaks off leaves of the lists, each names stored positions.
            for row in 0..UNIT_ROWS {
                room.write(rank, planes.list(row), &[0; LIST_BYTES])?;
            }
        }
        Ok(room)
    }
    /// Writes bytes at an address of a card's own planes, which no packet in flight reads.
    pub(super) fn write(&mut self, rank: usize, address: u64, bytes: &[u8]) -> io::Result<()> {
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
}

/// What the scripts of a block follow from: the rows of its runs, whether positions are chosen for them, and the codes its
/// products read.
#[derive(Clone, Debug, PartialEq, Eq)]
struct BlockKind {
    runs: Vec<usize>,
    chooses: bool,
    width: CodeWidth,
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
    /// The run of each row, and the row's position.
    fn places(&self) -> impl Iterator<Item = (usize, usize)> {
        let runs = self.runs.iter().enumerate();
        runs.flat_map(|(at, run)| (run.first..run.first + run.rows).map(move |place| (at, place)))
    }
}

/// How long each layer took last, by the rows of its block.
struct Clock([[Duration; NANO.layers]; Self::CLASSES]);

impl Clock {
    const CLASSES: usize = 8;
    /// What a layer takes that has not run yet: more than any does.
    const UNKNOWN: Duration = Duration::from_millis(15);
    /// The rows of a class are close enough to each other for one figure.
    const fn class(rows: usize) -> usize {
        (rows * Self::CLASSES).div_ceil(UNIT_ROWS) - 1
    }
    /// The layers from `layer` on that a block of `rows` runs in the time that is left, one at the least.
    fn reach(&self, rows: usize, layer: usize, left: Option<Duration>) -> usize {
        let Some(mut left) = left else {
            return NANO.layers;
        };
        let class = Self::class(rows);
        let mut end = layer;
        while end < NANO.layers {
            // Fewer rows take no longer, so an unknown class has the figure of the next one that is known.
            let known = self.0[class..].iter().map(|layers| layers[end]);
            let took = known.into_iter().find(|took| !took.is_zero());
            left = match left.checked_sub(took.unwrap_or(Self::UNKNOWN)) {
                Some(left) => left,
                None => break,
            };
            end += 1;
        }
        end.max(layer + 1)
    }
    /// Notes when each of the layers from `first` on came to its middle, and when the last one ended.
    fn note(&mut self, rows: usize, first: usize, middles: &[Instant], ended: Instant) {
        let ends = middles.iter().skip(1).chain([&ended]);
        for (layer, (from, to)) in middles.iter().zip(ends).enumerate() {
            self.0[Self::class(rows)][first + layer] = to.duration_since(*from);
        }
    }
}

/// The blocks of a pair, ready to run.
pub(super) struct Units {
    room: UnitRoom,
    /// The projection of the decays of each recurrent layer.
    decays: Vec<Option<ProductMatrix>>,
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
        decays: Vec<Option<ProductMatrix>>,
        bound: BoundLayers<'_>,
    ) -> io::Result<Self> {
        let mut units = Self {
            room,
            decays,
            scripts: None,
            table: RoutedTable::idle(UNIT_ROWS, CodeWidth::Int8),
            walk: None,
            clock: Clock([[Duration::ZERO; NANO.layers]; Clock::CLASSES]),
            #[cfg(test)]
            wide_dots: false,
        };
        // A file the blocks cannot take is refused here and not inside a prompt.
        let chooses = units.room.choice.is_some();
        for (rows, width) in [(WIDE_ROWS, CodeWidth::Int16), (UNIT_ROWS, CodeWidth::Int8)] {
            let kind = BlockKind {
                runs: vec![rows],
                chooses,
                width,
            };
            units.script(&kind, bound)?;
        }
        Ok(units)
    }

    fn script(&mut self, kind: &BlockKind, bound: BoundLayers<'_>) -> io::Result<()> {
        if self.scripts.as_ref().is_some_and(|(held, _)| held == kind) {
            return Ok(());
        }
        let BlockKind {
            ref runs,
            chooses,
            width,
        } = *kind;
        let rows = runs.iter().sum();
        if chooses && self.room.choice.is_none() {
            return Err(refused("a choice of positions in a window that has none"));
        }
        self.scripts = None;
        let bench = Bench {
            layers: bound.0,
            decays: &self.decays,
            tables: bound.1,
            cards: self.room.planes,
            first: self.room.first,
            choice: self.room.choice.filter(|_| chooses),
            heads: self.room.heads[0].clone(),
            host: (HostPlanes::of().0, self.room.host.buffer.va()),
            signals: self.room.signals.va(),
            runs,
            rows,
            width,
        };
        let written = bench.scripts()?;
        self.table = RoutedTable::idle(rows, width);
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

    fn landed(&self, layer: usize) -> io::Result<()> {
        let slot = BlockEvent::Landed.slot(layer);
        let what = || format!("layer {layer} of a block");
        self.room.signals.await_lowered(slot, what)
    }

    /// Puts a block in place, one row of `embeddings` for each of its positions, which wait in the scratch: nothing but
    /// [`Self::go_on`] may run behind this. Each seat has the blocks of its positions,
    /// and the record its programs step stays where it is until the block has [`Self::ended`]. A block that was under way
    /// is dropped.
    pub(super) fn begin(
        &mut self,
        cards: &mut [PairCard],
        team: &Team,
        bound: BoundLayers<'_>,
        seats: &SeatRoom,
        runs: &[BlockRun],
        (embeddings, width): (&[f32], CodeWidth),
    ) -> io::Result<()> {
        self.walk = None;
        let walk = Walk {
            runs: runs.to_vec(),
            dead: vec![false; runs.len()],
            layer: 0,
        };
        if embeddings.len() != walk.rows() * STREAM_WORDS || runs.len() > BLOCK_RUNS {
            return Err(refused("a block of other rows than its embeddings"));
        }
        let kind = BlockKind {
            runs: runs.iter().map(|run| run.rows).collect(),
            chooses: { runs.iter() }.any(|run| run.first + run.rows > NANO_CHOSEN_POSITIONS),
            width,
        };
        self.script(&kind, bound)?;
        for rank in 0..PAIR_CARDS {
            // The programs of a block read the seat's two addresses of an entry alone.
            let entries = runs.iter().flat_map(|run| {
                let [record, list] = seats.entry(rank, run.seat);
                [record, list, 0, 0]
            });
            let entries = entries.flat_map(u64::to_le_bytes).collect::<Vec<_>>();
            self.room
                .write(rank, self.room.planes[rank].entries, &entries)?;
        }
        let seen = { walk.places() }
            .map(|(_, place)| place + 1)
            .collect::<Vec<_>>();
        self.ready(cards, team, &seen, kind.chooses, embeddings)?;
        let (_, scripts) =
            { self.scripts.as_mut() }.ok_or_else(|| refused("a block without its scripts"))?;
        scripts
            .iter_mut()
            .try_for_each(|script| script.set(|row| seen[row]))?;
        self.walk = Some(walk);
        Ok(())
    }

    /// Runs the next layers of the block under way: as many as end within `left`, one at the least, or all of them. The
    /// answer is whether the last one has run. The cards are idle before and behind it.
    ///
    /// # Errors
    ///
    /// A card's refusal. The layers of the block's seats then stand at different positions.
    pub(super) fn go_on(
        &mut self,
        cards: &mut [PairCard],
        team: &Team,
        (layers, _): BoundLayers<'_>,
        seats: &mut SeatRoom,
        left: Option<Duration>,
    ) -> io::Result<bool> {
        let walk = self.walk.take();
        let mut walk = walk.ok_or_else(|| refused("no block is under way"))?;
        let scripts = self.scripts.take();
        let (kind, scripts) = scripts.ok_or_else(|| refused("a block without its scripts"))?;
        if cards.len() != PAIR_CARDS {
            return Err(refused("a block on no pair"));
        }
        let rows = walk.rows();
        let part = walk.layer..self.clock.reach(rows, walk.layer, left);
        let parts = [
            scripts[0].part(part.clone())?,
            scripts[1].part(part.clone())?,
        ];
        let mut tickets = Vec::with_capacity(PAIR_CARDS);
        let mut middles = Vec::with_capacity(part.len());
        let mut outcome = cards.iter_mut().zip(&parts).try_for_each(|(card, part)| {
            tickets.push(submitted(card, part, None)?);
            Ok(())
        });
        if outcome.is_ok() {
            let part = (&layers[part.clone()], part.start);
            outcome = self.follow(
                team,
                part,
                (&mut *cards, &mut *seats),
                &mut walk,
                &mut middles,
            );
            match &outcome {
                Ok(()) => {}
                // The first card stands still, so nobody else lowers what it owes the second one.
                Err(error) if error.kind() == io::ErrorKind::TimedOut => {
                    self.lower_all(&BlockEvent::ALL)?;
                }
                Err(_) => self.lower_all(&BlockEvent::HOST)?,
            }
        } else {
            // At most the first card runs, alone.
            self.lower_all(&BlockEvent::ALL)?;
        }
        // The second card ends first: the first one waits for it.
        for (rank, ticket) in tickets.iter().enumerate().rev() {
            let waited = cards[rank].finish_plan(ticket, parts[rank].plan, None);
            if waited.is_err() {
                self.lower_all(&BlockEvent::ALL)?;
            }
            outcome = outcome.and(waited);
        }
        self.scripts = Some((kind, scripts));
        outcome?;
        self.clock.note(rows, part.start, &middles, Instant::now());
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
        chooses: bool,
        embeddings: &[f32],
    ) -> io::Result<()> {
        let rows = seen.len();
        let counted = |count: &dyn Fn(usize) -> usize| {
            let counts = seen.iter().map(|&visible| count(visible) as u32);
            counts.flat_map(u32::to_le_bytes).collect::<Vec<_>>()
        };
        if let Some(choice) = self.room.choice.filter(|_| chooses) {
            self.room
                .write(1, choice.visible, &counted(&|visible| visible))?;
        } else {
            for rank in 0..PAIR_CARDS {
                let counts = counted(&|visible| slice_positions(visible, rank, PAIR_CARDS));
                self.room
                    .write(rank, self.room.planes[rank].counts, &counts)?;
            }
        }
        let chunk = SENT_ROWS * STREAM_WORDS;
        let card = cards.first_mut();
        let card = card.ok_or_else(|| refused("a block on no card"))?;
        let parts = card.scratch_parts(self.room.first.update, embeddings.len(), chunk)?;
        let parts = parts.into_iter().zip(embeddings.chunks(chunk));
        hand_out(team, parts, |_, (mut part, rows)| part.write(0, rows).ok())
            .ok_or_else(|| refused("a block's embeddings did not reach their card"))?;
        let fault = HostPlanes::of().0.fault;
        self.room.host.buffer.write(fault, &vec![0; rows * 4])?;
        self.room.signals.raise()
    }

    /// The host's part of the layers from `first` on, in order. It notes when each has landed.
    fn follow(
        &mut self,
        team: &Team,
        (layers, first): (&[TargetLayer], usize),
        (cards, seats): (&mut [PairCard], &mut SeatRoom),
        walk: &mut Walk,
        middles: &mut Vec<Instant>,
    ) -> io::Result<()> {
        let planes = HostPlanes::of().0;
        let rows = walk.rows();
        for (id, layer) in (first..).zip(layers) {
            self.landed(id)?;
            middles.push(Instant::now());
            match &layer.attention {
                TokenMixer::Recurrent(layer) => {
                    #[cfg(test)]
                    let read = self.wide_dots.then(|| self.normed(rows)).transpose()?;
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
                        let rates = HeadPlanes::over(&heads, UNIT_ROWS).rates;
                        // The strengths behind a row's exponents are the card's to write, later.
                        let mut words = vec![0.; rows * rates.stride];
                        let rows = words.chunks_exact_mut(rates.stride);
                        for (row, exponents) in rows.zip(&exponents) {
                            row[..heads.len()].copy_from_slice(&exponents[heads.clone()]);
                        }
                        let to = self.room.planes[rank].heads + (rates.first * 4) as u64;
                        card.write_scratch(to, &words)?;
                    }
                }
                TokenMixer::Sparse(layer) => {
                    let read = |i: usize| {
                        let words = rows * POSITION_WORDS[i];
                        self.room.host.buffer.read_f32(planes.positions[i], words)
                    };
                    let (keys, values, index) = (read(0)?, read(1)?, read(2)?);
                    let [key, value, code] = POSITION_WORDS;
                    let stored = host::abreast(team, rows, |row| {
                        layer.norm.stored_row(
                            &keys[row * key..][..key],
                            &values[row * value..][..value],
                            &index[row * code..][..code],
                        )
                    })
                    .ok_or_else(|| refused("a cache row that was not made"))?;
                    let mut stored = stored.into_iter();
                    for (run, dead) in walk.runs.iter().zip(&mut walk.dead) {
                        // All of them, behind one that is missing too: the next ones are another seat's.
                        let rows = stored.by_ref().take(run.rows).collect::<Vec<_>>();
                        match rows.into_iter().collect::<Option<Vec<_>>>() {
                            Some(rows) => {
                                seats.store(layer.ordinal, (run.seat, run.first), &rows)?
                            }
                            // Nobody reads the positions of a seat that ends here.
                            None => *dead = true,
                        }
                    }
                }
            }
            self.lower(id, BlockEvent::Stored)?;
            if let Forward::Routed(layer) = &layer.forward {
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
                for rank in 0..PAIR_CARDS {
                    let bank = layer
                        .banks
                        .get(rank)
                        .ok_or_else(|| refused("a card without experts"))?;
                    self.table.fill(&order, &layer.experts, bank, &weights)?;
                    let words = self.table.words().iter();
                    let bytes = words
                        .flat_map(|word| word.to_le_bytes())
                        .collect::<Vec<_>>();
                    self.room
                        .write(rank, self.room.planes[rank].table, &bytes)?;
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
    fn normed(&self, rows: usize) -> io::Result<Vec<f32>> {
        let at = self.room.cards[0].offset(self.room.first.read)?;
        self.room.cards[0].buffer.read_f32(at, rows * STREAM_WORDS)
    }
}
