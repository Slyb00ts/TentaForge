// =============================================================================
// File: decode.rs
// Description: One token of a NemoChonk seat as one submission a card, over packets that are built at the load.
// Example: let logits = steps.run(&mut cards, &layers, &embedding, token, (position, positions))?;
// =============================================================================

//! A step computes what a prompt block of one row computes: the same sums in the same order over the same seat, so its
//! bits are the block's. It differs in how the work reaches the cards:
//!
//! - One row fills no tile, so a matrix has a program of its own for it ([`lone_product`]).
//! - What the host decides for a block, a card decides for a step ([`LoneRoute`] and its neighbours, with the host's
//!   bits): the experts of the row, the exponents of its decays, and the cache row of its position. So a card gets one
//!   submission a token, and all the host does inside it is to decode the token's embedding.
//! - The router reads the streams from before the attention. So it runs beside the attention's first products, and the
//!   second card has its experts while the first one still ends the attention.
//!
//! **The first card** holds the streams. It routes the row, folds and reduces it, and runs the output products and its own
//! experts. **The second one** copies the rows it reads, steps its heads, attends to its positions, runs its own experts and
//! the shared pair, and takes a half of the readout where it has room for one. What it computes goes to its place in the
//! first card's memory. Alone, the first card does all of it. The cards wait for each other by the signals of [`StepEvent`].
//!
//! The packets follow from the load alone. What a step changes are the source of its embedding, the places of its cache
//! rows, the counts of the positions it sees, and how many of them are scored ([`StepScript::set`]).

use super::block::POSITION_WORDS;
use super::host::finite;
use super::lone::{LoneRates, LoneRoute, LoneStore};
use super::plan::{
    DECAYS, FAULT, HEAD_WORDS, HeadPlanes, LANDED_WORDS, LISTED_BYTES, Lines, Product,
    ProductMatrix, ProductPair, RecurrentHome, copied_quads, listed_products, lone_product,
    lone_runs, past,
};
use super::price::index_room;
use super::rows::{Change, ExpertReduction, ExpertSums, POWERS, Read, Visit, folded, stream_bytes};
use super::script::{Joint, Script, Shelf, Signals, signal_at, submitted};
use super::sparse::{
    Choice, DOT_BYTES, HEADS, INDEX_WORDS, LIST_BYTES, Listed, ListedAttention,
    NANO_CHOSEN_POSITIONS, NANO_INDEX_COLUMNS, NANO_INDEX_HEADS, normed, turned,
};
use super::tables::{CardTables, VisitPlace, align, table_bytes};
use super::target::{
    EmbeddingRows, ExpertLayer, Forward, NO_NUMBER, PairCard, RecurrentLayer, SparseLayer,
    TargetLayer, TokenMixer,
};
use super::{
    GATES, LATENT_WORDS, NANO, PAIR_CARDS, PAIR_WORDS, QUERY_WORDS, STREAM_WORDS, WINDOW, refused,
};
use crate::kernels::program::{Dispatch, MAX_DISPATCHES};
use crate::kernels::qwen::DispatchRunner;
use std::io;
use std::ops::Range;
use tenta_execution_artifact::NEMOCHONK_EXPERTS;
use tenta_tensor_parallel::partition::{block_slice, slice_compact_row, slice_positions};

/// Words of a stored embedding row, at most: 3,072 in binary32.
const STORED_WORDS: usize = STREAM_WORDS;
/// Where a card leaves its part of the vocabulary row in host memory, and the first one the stored embedding.
const LOGITS: usize = 0;
const STORED: usize = LOGITS + NANO.vocabulary;
const _: () = assert!(STORED + STORED_WORDS <= FAULT && FAULT < LANDED_WORDS);
/// The activations of a step: ten experts and the shared pair. A dense pair uses the same words alone.
const HIDDEN: usize = (GATES + 1) * PAIR_WORDS;
const _: () = assert!(NANO.feed_forward <= HIDDEN);
/// The words a card leaves of the attention: each head's peak and mass, then the sums of each run of positions.
const MARKS: usize = 2 * HEADS;
const SUMS: usize = MARKS + ListedAttention::parts(NANO_CHOSEN_POSITIONS) * QUERY_WORDS;
/// The matrices of a list of experts: ten ups, then ten downs.
const LISTED: usize = 2 * GATES;

/// A bound on the host memory of the packets of a step, for each card. The load refuses more.
pub(super) const PLAN_BYTES: u64 = 1 << 20;

/// What a card or the host waits for inside a step. Each layer has a signal for each, and so has the readout.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum StepEvent {
    /// The host has the stored row of the token's embedding.
    Stored,
    /// The host wrote the embedding.
    Embedded,
    /// The second card may copy the row its heads or its half of the readout read.
    Read,
    /// The second card may read the query and the cache row of a sparse layer.
    Queried,
    /// The first card has the list of its chosen positions.
    Chosen,
    /// The first card has the second one's heads.
    Headed,
    /// The second card has the list of its experts, and may copy their row.
    Routed,
    /// The first card has the rows of the second one's experts.
    Picked,
    /// The second card may copy the row of the shared pair.
    Shared,
    /// The first card has the row the shared pair leaves.
    Reduced,
}

impl StepEvent {
    const COUNT: usize = 10;
    /// The number of a layer's signal.
    pub(super) const fn slot(self, layer: usize) -> usize {
        layer * Self::COUNT + self as usize
    }
}
/// The signals of a step: those of each layer, and of the readout behind them.
const SIGNALS: usize = (NANO.layers + 1) * StepEvent::COUNT;

/// What each card holds of a step.
#[derive(Clone, Copy, Debug)]
pub(super) struct OwnRows {
    /// The row a branch reads: on the first card where the visits leave it, on the second one its copy.
    pub(super) row: u64,
    pub(super) latent: u64,
    /// The activations of ten experts in the order of their gates, then those of the shared pair.
    hidden: u64,
    /// The matrices of the card's own experts, as the route names them.
    listed: u64,
    /// The [`HeadPlanes`] of the card's heads, for one row.
    pub(super) heads: u64,
    /// The turned query of the attention.
    query: u64,
    /// The card's positions the row attends to, where they are chosen, and how many it has.
    lists: u64,
    counts: u64,
    /// The positions in order, the list of a row for which none is chosen.
    order: u64,
    dots: u64,
    sums: u64,
    powers: u64,
    /// Where a card stores the codes of a position that is another one's.
    scrap: u64,
}

/// What the first card holds beside them.
#[derive(Clone, Copy, Debug)]
pub(super) struct NearRows {
    streams: u64,
    /// The row the router and the experts read.
    pub(super) shortcut: u64,
    /// What a branch adds to the streams. A step starts with its embedding there.
    update: u64,
    /// The widened row of the experts, which is added beside the shared one.
    wide: u64,
    scores: u64,
    /// The rows of the ten experts by gate, their numbers, their weights and their normalized sum.
    picks: u64,
    places: u64,
    weights: u64,
    reduced: u64,
    /// The first products of a sparse layer: the query, and the key, the value and the index row of the position.
    query: u64,
    stored: [u64; 3],
    /// The normed row the index is asked with, and its query.
    asking: u64,
    asked: u64,
    /// What the second card leaves of the attention, and the heads of both.
    second: u64,
    attended: u64,
}

/// What the second card holds beside them for the choice of positions, where the seat's window asks for one.
#[derive(Clone, Copy, Debug)]
pub(super) struct ChoiceRows {
    /// The turned query of the index, and the weights of its heads.
    query: u64,
    weights: u64,
    /// How many positions the row sees.
    visible: u64,
    scores: u64,
    /// The words of the scores.
    stride: usize,
}

/// The planes of one card over its buffer.
#[derive(Clone, Copy, Debug)]
pub(super) struct StepPlanes {
    pub(super) own: OwnRows,
    /// Those of the first card. Another card's name no place.
    pub(super) near: NearRows,
    pub(super) choice: Option<ChoiceRows>,
    /// Where the card's [`CardTables`] may lie: their first address, and their bytes.
    tables: (u64, usize),
    pub(super) bytes: u64,
}

impl StepPlanes {
    /// Where the card's [`CardTables`] may lie.
    pub(super) const fn tables(&self) -> Range<u64> {
        let (start, bytes) = self.tables;
        start..start + bytes as u64
    }
    /// Where the first card copies the token's stored row for the host, and where the host writes what it decodes from it.
    pub(super) fn stored(&self, host: &[u64]) -> u64 {
        past(host[0], STORED)
    }
    pub(super) const fn embedded(&self) -> u64 {
        self.near.update
    }
    /// The planes of the card `rank` of so many over a buffer at `base`, for a seat of `window` positions.
    pub(super) fn at(
        base: u64,
        (rank, cards): (usize, usize),
        heads: &Range<usize>,
        window: usize,
    ) -> Self {
        let mut shelf = Shelf(base);
        let mut words = |count: usize| shelf.take(count * 4);
        let own = OwnRows {
            row: words(STREAM_WORDS),
            latent: words(LATENT_WORDS),
            hidden: words(HIDDEN),
            listed: words(LISTED * LISTED_BYTES / 4),
            heads: words(HeadPlanes::over(heads, 1).words()),
            query: words(QUERY_WORDS),
            lists: words(LIST_BYTES / 4),
            counts: words(1),
            order: words(NANO_CHOSEN_POSITIONS),
            dots: words(DOT_BYTES / 4),
            sums: words(SUMS),
            powers: words(2 * POWERS.len()),
            scrap: words(POSITION_WORDS[0]),
        };
        // Only the first card has these.
        let mut first = |count: usize| if rank == 0 { words(count) } else { 0 };
        let near = NearRows {
            streams: first(stream_bytes(1) / 4),
            shortcut: first(STREAM_WORDS),
            update: first(STREAM_WORDS),
            wide: first(STREAM_WORDS),
            scores: first(NEMOCHONK_EXPERTS),
            picks: first(GATES * LATENT_WORDS),
            places: first(GATES),
            weights: first(GATES),
            reduced: first(LATENT_WORDS),
            query: first(QUERY_WORDS),
            stored: POSITION_WORDS.map(&mut first),
            asking: first(STREAM_WORDS),
            asked: first(INDEX_WORDS),
            second: first(SUMS),
            attended: first(QUERY_WORDS),
        };
        let chooses = rank > 0 && rank + 1 == cards && window > NANO_CHOSEN_POSITIONS;
        let choice = chooses.then(|| ChoiceRows {
            query: words(INDEX_WORDS),
            weights: words(NANO_INDEX_HEADS),
            visible: words(1),
            // As for a block, the plane does not follow the window.
            scores: words(index_room(WINDOW)),
            stride: index_room(window),
        });
        let tables = table_bytes(rank, heads.len());
        let start = words(tables / 4);
        Self {
            own,
            near,
            choice,
            tables: (start, tables),
            bytes: shelf.0 - base,
        }
    }
}

/// The bytes a step takes of each card, one a range of `heads` it steps of the recurrent layers, for a seat of `window`
/// positions, and of the host.
pub(super) fn step_bytes(heads: &[Range<usize>], window: usize) -> (Vec<u64>, u64) {
    let count = heads.len();
    let cards = heads.iter().enumerate();
    let cards = cards.map(|(rank, heads)| StepPlanes::at(0, (rank, count), heads, window).bytes);
    (cards.collect(), Signals::bytes(SIGNALS))
}

/// The buffers of the steps, before the layers are bound.
pub(super) struct StepRoom {
    cards: Vec<Joint>,
    signals: Signals,
    planes: Vec<StepPlanes>,
    /// What is left of each card's room for its tables.
    tables: Vec<Range<u64>>,
    /// The results of each card in host memory.
    host: Vec<u64>,
    heads: Vec<Range<usize>>,
}

impl StepRoom {
    /// Allocates what [`step_bytes`] names. `host` is where the results of each card lie in host memory.
    pub(super) fn open(
        runners: &[&DispatchRunner],
        host: Vec<u64>,
        heads: Vec<Range<usize>>,
        window: usize,
    ) -> io::Result<Self> {
        let count = runners.len();
        if !(1..=PAIR_CARDS).contains(&count) || [host.len(), heads.len()] != [count; 2] {
            return Err(refused("a step over no card or over more than a pair"));
        }
        let peer = |rank: usize| (count > 1).then(|| runners[1 - rank].context());
        let (bytes, _) = step_bytes(&heads, window);
        let mut cards = Vec::with_capacity(count);
        let mut planes = Vec::with_capacity(count);
        for (rank, runner) in runners.iter().enumerate() {
            let card = Joint::of(runner.allocate_device(bytes[rank])?, peer(rank))?;
            let base = card.buffer.va();
            planes.push(StepPlanes::at(base, (rank, count), &heads[rank], window));
            cards.push(card);
        }
        let mut room = Self {
            cards,
            signals: Signals::open(runners[0].context(), peer(0), SIGNALS)?,
            tables: planes.iter().map(StepPlanes::tables).collect(),
            planes,
            host,
            heads,
        };
        for rank in 0..count {
            let own = room.planes[rank].own;
            for (address, bytes) in constants(&room.planes[rank], &room.heads[rank]) {
                room.write(rank, address, &bytes)?;
            }
            // Whatever a step that breaks off leaves of the lists, each names stored positions and no matrix.
            room.write(rank, own.lists, &[0; LIST_BYTES])?;
        }
        Ok(room)
    }
    /// Writes bytes at an address of a card's planes, which no packet in flight reads.
    fn write(&mut self, rank: usize, address: u64, bytes: &[u8]) -> io::Result<()> {
        let offset = self.cards[rank].offset(address)?;
        self.cards[rank].buffer.write(offset, bytes)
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

fn little<const N: usize>(words: impl Iterator<Item = [u8; N]>) -> Vec<u8> {
    words.flatten().collect()
}

/// What a card's planes hold before the first step and what no step writes.
pub(super) fn constants(planes: &StepPlanes, heads: &Range<usize>) -> Vec<(u64, Vec<u8>)> {
    let own = &planes.own;
    let ones = past(own.heads, HeadPlanes::over(heads, 1).ones);
    let mut all = vec![
        (
            own.powers,
            little(POWERS.iter().map(|word| word.to_le_bytes())),
        ),
        (
            own.order,
            little((0..NANO_CHOSEN_POSITIONS as u32).map(u32::to_le_bytes)),
        ),
        (
            ones,
            little([1f32; 256].iter().map(|one| one.to_le_bytes())),
        ),
        // An up reads the latent row, a down the activations of its gate. The route writes the matrices.
        (
            own.listed,
            little((0..LISTED).flat_map(|place| {
                let input = match place.checked_sub(GATES) {
                    None => own.latent,
                    Some(gate) => past(own.hidden, gate * PAIR_WORDS),
                };
                [0u64.to_le_bytes(), input.to_le_bytes()]
            })),
        ),
    ];
    if planes.near.places != 0 {
        let places = (0..GATES as u32).map(u32::to_le_bytes);
        all.push((planes.near.places, little(places)));
    }
    all
}

/// Everything the packets of a step are made from.
pub(super) struct StepBench<'a> {
    pub(super) layers: &'a [TargetLayer],
    pub(super) tables: &'a CardTables,
    /// Each card's rows of the output matrix, in the order of the vocabulary.
    pub(super) readout: &'a [ProductMatrix],
    pub(super) planes: &'a [StepPlanes],
    pub(super) heads: &'a [Range<usize>],
    /// The results of each card in host memory.
    pub(super) host: &'a [u64],
    /// The first of the signals.
    pub(super) signals: u64,
    /// Whether the row sees more positions than it attends to.
    pub(super) chosen: bool,
}

/// One card's script, and the packets that store a position: the sparse layer of each.
#[derive(Default)]
pub(super) struct StepScript {
    pub(super) script: Script,
    pub(super) stores: Vec<(usize, usize)>,
}

impl StepScript {
    /// Sets the packets of the card `rank` to a position.
    pub(super) fn set(
        &mut self,
        rank: usize,
        layers: &[TargetLayer],
        scrap: u64,
        position: usize,
    ) -> io::Result<()> {
        self.script.set(position)?;
        for &(packet, id) in &self.stores {
            let Some(TokenMixer::Sparse(layer)) = layers.get(id).map(|layer| &layer.attention)
            else {
                return Err(refused("a position stored by another layer"));
            };
            let cards = layer.homes.len();
            let mut to = [scrap; 3];
            if block_slice(position / 16, cards) == rank {
                let home = layer.homes.get(rank).copied().flatten();
                let home = home.ok_or_else(|| refused("a position on no card"))?;
                // A home starts at the layer's own rows, whose codes are one byte each.
                let own = (slice_compact_row(position, cards) * POSITION_WORDS[0]) as u64;
                [to[0], to[1]] = [home.keys + own, home.values + own];
            }
            if rank + 1 == cards {
                to[2] = layer.index + (position * NANO_INDEX_COLUMNS) as u64;
            }
            LoneStore::redirect(&mut self.script.plan[packet], to)?;
        }
        Ok(())
    }
    /// The host memory of the packets and the turns.
    pub(super) fn bytes(&self) -> u64 {
        let plan = &self.script.plan;
        let arguments = plan.iter().map(|packet| packet.arguments.capacity());
        let bytes = plan.capacity() * size_of::<Dispatch>()
            + arguments.sum::<usize>() * size_of::<(usize, u64)>()
            + self.script.turns.capacity() * size_of::<(usize, u64, u64)>();
        bytes as u64
    }
}

/// One matrix over one row, without an activation.
fn lone(matrix: ProductMatrix, input: u64, output: u64) -> io::Result<Dispatch> {
    let product = Product {
        matrix,
        input,
        output,
    };
    lone_product(product, false)
}

/// Copies the words of a row.
fn copied(to: u64, from: u64, words: usize) -> io::Result<Dispatch> {
    copied_quads(to, from, words.div_ceil(4))
}

impl StepBench<'_> {
    fn signal(&self, layer: usize, event: StepEvent) -> u64 {
        signal_at(self.signals, event.slot(layer))
    }
    fn fault(&self, rank: usize) -> u64 {
        past(self.host[rank], FAULT)
    }
    fn paired(&self) -> bool {
        self.planes.len() > 1
    }
    fn own(&self, rank: usize) -> &OwnRows {
        &self.planes[rank].own
    }
    fn near(&self) -> &NearRows {
        &self.planes[0].near
    }

    /// The script of each card.
    pub(super) fn scripts(&self) -> io::Result<Vec<StepScript>> {
        let cards = self.planes.len();
        let layers = self.layers.len();
        if !(1..=PAIR_CARDS).contains(&cards)
            || [self.heads.len(), self.host.len()] != [cards; 2]
            || !(1..=NANO.layers).contains(&layers)
            || self.tables.layers.len() != layers
        {
            return Err(refused("a step over other cards or layers"));
        }
        let rows = self.readout.iter().map(|matrix| matrix.rows).sum::<usize>();
        let placed = self.readout.iter().enumerate();
        if rows != NANO.vocabulary || !{ placed }.all(|(rank, matrix)| matrix.rank == rank) {
            return Err(refused("a readout of another vocabulary"));
        }
        let mut scripts = vec![self.first_card()?];
        if cards > 1 {
            scripts.push(self.second_card()?);
        }
        for script in &scripts {
            if script.script.plan.len() > MAX_DISPATCHES {
                return Err(refused("a launch of too many packets"));
            }
        }
        Ok(scripts)
    }

    fn visit(&self, place: VisitPlace, change: Change) -> io::Result<Dispatch> {
        let near = self.near();
        Visit {
            streams: near.streams,
            update: near.update,
            change,
            read: Read {
                to: self.own(0).row,
                gain: place.gain,
            },
            shortcut: place.shortcut.map(|gain| Read {
                to: near.shortcut,
                gain,
            }),
            constants: place.constants,
            fault: self.fault(0),
            rows: 1,
        }
        .lone()
    }

    fn first_card(&self) -> io::Result<StepScript> {
        let mut card = StepScript::default();
        let mut visits = self.tables.visits.iter().copied();
        let mut next = || visits.next().ok_or_else(|| refused("a branch of no visit"));
        // The first word of the embeddings stands in for the token's row, which every step sets.
        let stored = self.planes[0].stored(self.host);
        card.script.stage([copied(stored, stored, STORED_WORDS)?]);
        card.script.post(self.signal(0, StepEvent::Stored))?;
        card.script.wait(self.signal(0, StepEvent::Embedded))?;
        card.script.stage([self.visit(next()?, Change::Start)?]);
        for (id, layer) in self.layers.iter().enumerate() {
            let routed = match &layer.forward {
                Forward::Routed(layer) => Some(layer.as_ref()),
                _ => None,
            };
            // What is left of the experts runs beside the end of the attention: the ups, then the downs.
            let experts = match &layer.attention {
                TokenMixer::Recurrent(layer) => self.recurrent(&mut card, id, layer, routed)?,
                TokenMixer::Sparse(layer) => self.sparse(&mut card, id, layer, routed)?,
            };
            let mut stage = vec![self.visit(next()?, Change::Update { second: None })?];
            stage.extend(experts);
            card.script.stage(stage);
            // Behind a layer without a second branch that visit has read the next layer's row.
            let second = match &layer.forward {
                Forward::None => continue,
                Forward::Dense(pair) => {
                    for packet in self.pair(0, pair, 0)? {
                        card.script.stage([packet]);
                    }
                    None
                }
                Forward::Routed(layer) => {
                    self.routed(&mut card, id, layer)?;
                    Some(self.near().wide)
                }
            };
            card.script
                .stage([self.visit(next()?, Change::Update { second })?]);
        }
        if self.readout.len() > 1 {
            card.script
                .post(self.signal(NANO.layers, StepEvent::Read))?;
        }
        card.script.stage([self.read_out(0)?]);
        Ok(card)
    }

    /// A card's rows of the readout over the last hidden row.
    fn read_out(&self, rank: usize) -> io::Result<Dispatch> {
        let matrix = self.readout.get(rank);
        let matrix = *matrix.ok_or_else(|| refused("a card without its readout"))?;
        lone(matrix, self.own(rank).row, past(self.host[rank], LOGITS))
    }

    /// The router's scores, and the experts' input row on the first card.
    fn choosing(&self, layer: &ExpertLayer) -> io::Result<[Dispatch; 2]> {
        let ([router, narrow], near) = (layer.inputs, self.near());
        Ok([
            lone(router, near.shortcut, near.scores)?,
            lone(narrow, near.shortcut, self.own(0).latent)?,
        ])
    }

    /// The experts of the row, on the first card for both.
    fn route(&self, id: usize) -> io::Result<Dispatch> {
        let (near, tables) = (self.near(), &self.tables.layers[id]);
        LoneRoute {
            scores: near.scores,
            corrections: tables.corrections,
            places: tables.places,
            lists: [0, 1].map(|rank| self.planes.get(rank).map_or(0, |card| card.own.listed)),
            weights: near.weights,
            fault: self.fault(0),
            powers: self.own(0).powers,
        }
        .packet()
    }

    /// The ups, then the downs of a card's experts, each gate at its own place.
    fn experts(&self, rank: usize, layer: &ExpertLayer) -> io::Result<[Dispatch; 2]> {
        let own = self.own(rank);
        let mut pairs = layer.experts.iter();
        let pair = pairs.find(|pair| pair.up.rank == rank);
        let ProductPair { up, down } = pair.ok_or_else(|| refused("a card without experts"))?;
        let downs = own.listed + (GATES * LISTED_BYTES) as u64;
        Ok([
            listed_products(*up, own.listed, own.hidden, true)?,
            listed_products(*down, downs, self.near().picks, false)?,
        ])
    }

    /// An up and a down projection over the card's row, with the activations at word `middle` of its own.
    fn pair(&self, rank: usize, pair: &ProductPair, middle: usize) -> io::Result<[Dispatch; 2]> {
        if pair.up.rank != rank || middle + pair.up.rows > HIDDEN {
            return Err(refused("a pair on another card, or past its activations"));
        }
        let own = self.own(rank);
        let middle = past(own.hidden, middle);
        let up = Product {
            matrix: pair.up,
            input: own.row,
            output: middle,
        };
        Ok([
            lone_product(up, true)?,
            lone(pair.down, middle, self.near().update)?,
        ])
    }

    fn shared(&self, rank: usize, layer: &ExpertLayer) -> io::Result<[Dispatch; 2]> {
        let pair = layer.shared.get(rank);
        let pair = pair.ok_or_else(|| refused("a card without the shared pair"))?;
        self.pair(rank, pair, GATES * PAIR_WORDS)
    }

    /// A card's part of a recurrent layer in the planes of a step, and where its normed heads go on the first card.
    fn home(
        &self,
        rank: usize,
        home: &RecurrentHome,
    ) -> io::Result<(RecurrentHome, HeadPlanes, Lines)> {
        if self.heads[rank] != home.heads {
            return Err(refused("a card steps other heads than its planes are for"));
        }
        let normed = HeadPlanes::over(&self.heads[0], 1).normed;
        let to = Lines {
            first: past(
                self.own(0).heads,
                normed.first + home.heads.start * HEAD_WORDS,
            ),
            stride: normed.stride,
        };
        let own = RecurrentHome {
            planes: self.own(rank).heads,
            ..home.clone()
        };
        Ok((own, HeadPlanes::over(&home.heads, 1), to))
    }

    /// The products of a card's heads over its row, a packet a matrix, and the exponents of their decays.
    fn heads(&self, id: usize, rank: usize, home: &RecurrentHome) -> io::Result<Vec<Dispatch>> {
        let (home, planes, _) = self.home(rank, home)?;
        let row = self.own(rank).row;
        let mut stage = Vec::with_capacity(home.inputs.len() + 3);
        for (runs, to) in home.inputs.iter().zip(home.projections(&planes)) {
            stage.push(lone_runs(runs, row, to.first, false)?);
        }
        let tables = self.tables.layers[id].decays.get(rank);
        let &[weights, bias, decay] = tables.ok_or_else(|| refused("a card without its decays"))?;
        stage.push(
            LoneRates {
                row,
                weights,
                bias,
                decay,
                to: past(home.planes, planes.rates.first),
                heads: home.heads.len(),
            }
            .packet()?,
        );
        Ok(stage)
    }

    /// The strengths, the delta rule, its gate and the norm of a card's heads.
    fn stepping(&self, card: &mut StepScript, rank: usize, home: &RecurrentHome) -> io::Result<()> {
        let (home, planes, to) = self.home(rank, home)?;
        for packet in home.stepping(1, &planes, to)? {
            card.script.stage([packet]);
        }
        Ok(())
    }

    fn mixing(&self, rank: usize, home: &RecurrentHome) -> io::Result<Dispatch> {
        let (home, planes, _) = self.home(rank, home)?;
        home.mixing(1, &planes)
    }

    /// The recurrent attention on the first card, up to its update. The answer is the downs of the experts whose ups have
    /// run beside the output product.
    fn recurrent(
        &self,
        card: &mut StepScript,
        id: usize,
        layer: &RecurrentLayer,
        routed: Option<&ExpertLayer>,
    ) -> io::Result<Option<Dispatch>> {
        let Some((near, others)) = layer.homes.split_first() else {
            return Err(refused("a recurrent layer on no card"));
        };
        if !others.is_empty() {
            card.script.post(self.signal(id, StepEvent::Read))?;
        }
        let mut stage = self.heads(id, 0, near)?;
        let mut experts = None;
        if let Some(layer) = routed {
            stage.extend(self.choosing(layer)?);
            experts = Some(self.experts(0, layer)?);
        }
        card.script.stage(stage);
        let mut stage = vec![self.mixing(0, near)?];
        if routed.is_some() {
            stage.push(self.route(id)?);
        }
        card.script.stage(stage);
        if routed.is_some() && self.paired() {
            card.script.post(self.signal(id, StepEvent::Routed))?;
        }
        self.stepping(card, 0, near)?;
        if !others.is_empty() {
            card.script.wait(self.signal(id, StepEvent::Headed))?;
        }
        let normed = HeadPlanes::over(&self.heads[0], 1).normed.first;
        let normed = past(self.own(0).heads, normed);
        let mut stage = vec![lone(layer.output, normed, self.near().update)?];
        let (ups, downs) = experts.map(<(_, _)>::from).unzip();
        stage.extend(ups);
        card.script.stage(stage);
        Ok(downs)
    }

    /// The packet that stores the position on a card, whose places [`StepScript::set`] fills in.
    fn store(&self, card: &mut StepScript, id: usize, rank: usize) -> io::Result<Dispatch> {
        let norm = self.tables.layers[id].stored.get(rank);
        // It is the first packet of the stage that comes next.
        card.stores.push((card.script.plan.len(), id));
        LoneStore {
            rows: self.near().stored,
            norm: *norm.ok_or_else(|| refused("a card without the norm of its index rows"))?,
            fault: self.fault(rank),
        }
        .packet([self.own(rank).scrap; 3])
    }

    /// The sparse attention on the first card, as [`Self::recurrent`]. Where positions are chosen, its experts run while the
    /// second card chooses.
    fn sparse(
        &self,
        card: &mut StepScript,
        id: usize,
        layer: &SparseLayer,
        routed: Option<&ExpertLayer>,
    ) -> io::Result<Option<Dispatch>> {
        let (own, near) = (self.own(0), self.near());
        let choice = self.choice()?;
        let mut stage = Vec::with_capacity(8);
        let to = [near.query, near.stored[0], near.stored[1], near.stored[2]];
        for (matrix, to) in layer.inputs.into_iter().zip(to) {
            stage.push(lone(matrix, own.row, to)?);
        }
        if let Some(layer) = routed {
            stage.extend(self.choosing(layer)?);
        }
        if let Some(choice) = choice {
            let asking = self.tables.layers[id].asking;
            stage.push(normed(own.row, asking, near.asking, 1)?);
            stage.push(lone(layer.weights, own.row, choice.weights)?);
        }
        card.script.stage(stage);
        let shape = (HEADS, QUERY_WORDS / HEADS);
        let mut stage = vec![
            self.store(card, id, 0)?,
            turned(near.query, own.query, shape, 1)?,
        ];
        if choice.is_some() {
            stage.push(lone(layer.asked, near.asking, near.asked)?);
        }
        let mut experts = None;
        if let Some(layer) = routed {
            stage.push(self.route(id)?);
            experts = Some(self.experts(0, layer)?);
        }
        card.script.stage(stage);
        if self.paired() {
            card.script.post(self.signal(id, StepEvent::Queried))?;
            if routed.is_some() {
                card.script.post(self.signal(id, StepEvent::Routed))?;
            }
        }
        if choice.is_some() {
            for packet in experts.take().into_iter().flatten() {
                card.script.stage([packet]);
            }
            card.script.wait(self.signal(id, StepEvent::Chosen))?;
        }
        let first = self.attention(card, 0, layer)?;
        let first = first.ok_or_else(|| refused("a first card without positions"))?;
        let mut second = None;
        if self.paired() {
            card.script.wait(self.signal(id, StepEvent::Headed))?;
            let both = layer.homes.get(1).is_some_and(Option::is_some);
            second = both.then_some(attended_at(near.second));
        }
        card.script
            .stage([folded(first, second, near.attended, own.powers, 1)?]);
        let mut stage = vec![lone(layer.output, near.attended, near.update)?];
        let (ups, downs) = experts.map(<(_, _)>::from).unzip();
        stage.extend(ups);
        card.script.stage(stage);
        Ok(downs)
    }

    /// The planes of the choice where the row takes one, which is the second card's.
    fn choice(&self) -> io::Result<Option<ChoiceRows>> {
        if !self.chosen {
            return Ok(None);
        }
        let choice = self.planes.last().and_then(|planes| planes.choice);
        choice
            .map(Some)
            .ok_or_else(|| refused("a choice of positions in a window that has none"))
    }

    /// The list of a card's chosen positions.
    fn listed(&self, rank: usize) -> Listed {
        let own = self.own(rank);
        Listed {
            lists: own.lists,
            stride: LIST_BYTES,
            counts: own.counts,
        }
    }

    /// The row over the positions of one card, and where its sums are. None where the seat keeps no position there.
    fn attention(
        &self,
        card: &mut StepScript,
        rank: usize,
        layer: &SparseLayer,
    ) -> io::Result<Option<ExpertSums>> {
        let Some(home) = layer.homes.get(rank).copied().flatten() else {
            return Ok(None);
        };
        let own = self.own(rank);
        let mut listed = self.listed(rank);
        let mut longest = NANO_CHOSEN_POSITIONS;
        if !self.chosen {
            (listed.lists, listed.stride) = (own.order, 0);
            longest /= self.planes.len();
        }
        let to = attended_at(own.sums);
        let attention = ListedAttention {
            queries: own.query,
            home: (home.keys, home.values),
            listed,
            dots: own.dots,
            to,
            rows: 1,
            longest,
            apart: true,
        };
        for stage in attention.stages()? {
            card.script.stage(stage);
        }
        Ok(Some(to))
    }

    /// The rest of a routed layer on the first card, behind the experts it has run: the reduction of all ten, and the way
    /// back to the streams' width. Alone, the card runs the shared pair beside them.
    fn routed(&self, card: &mut StepScript, id: usize, layer: &ExpertLayer) -> io::Result<()> {
        let near = self.near();
        let mut shared = None;
        if self.paired() {
            card.script.post(self.signal(id, StepEvent::Shared))?;
            card.script.wait(self.signal(id, StepEvent::Picked))?;
        } else {
            shared = Some(self.shared(0, layer)?);
        }
        let (up, down) = shared.map(<(_, _)>::from).unzip();
        let reduction = ExpertReduction {
            picks: near.picks,
            places: near.places,
            weights: near.weights,
            output: near.reduced,
            gain: self.tables.layers[id].gain,
            fault: self.fault(0),
            rows: 1,
        };
        card.script.stage([reduction.lone()?].into_iter().chain(up));
        let widen = lone(layer.widen, near.reduced, near.wide)?;
        card.script.stage([widen].into_iter().chain(down));
        if self.paired() {
            card.script.wait(self.signal(id, StepEvent::Reduced))?;
        }
        Ok(())
    }

    fn second_card(&self) -> io::Result<StepScript> {
        let mut card = StepScript::default();
        let own = self.own(1);
        let row = || copied(own.row, self.own(0).row, STREAM_WORDS);
        for (id, layer) in self.layers.iter().enumerate() {
            match &layer.attention {
                TokenMixer::Recurrent(layer) => {
                    if let Some(home) = layer.homes.get(1) {
                        card.script.wait(self.signal(id, StepEvent::Read))?;
                        card.script.stage([row()?]);
                        card.script.stage(self.heads(id, 1, home)?);
                        card.script.stage([self.mixing(1, home)?]);
                        self.stepping(&mut card, 1, home)?;
                        card.script.post(self.signal(id, StepEvent::Headed))?;
                    }
                }
                TokenMixer::Sparse(layer) => {
                    card.script.wait(self.signal(id, StepEvent::Queried))?;
                    self.second_sparse(&mut card, id, layer)?;
                    card.script.post(self.signal(id, StepEvent::Headed))?;
                }
            }
            if let Forward::Routed(layer) = &layer.forward {
                card.script.wait(self.signal(id, StepEvent::Routed))?;
                card.script
                    .stage([copied(own.latent, self.own(0).latent, LATENT_WORDS)?]);
                for packet in self.experts(1, layer)? {
                    card.script.stage([packet]);
                }
                card.script.post(self.signal(id, StepEvent::Picked))?;
                card.script.wait(self.signal(id, StepEvent::Shared))?;
                card.script.stage([row()?]);
                for packet in self.shared(1, layer)? {
                    card.script.stage([packet]);
                }
                card.script.post(self.signal(id, StepEvent::Reduced))?;
            }
        }
        if self.readout.len() > 1 {
            card.script
                .wait(self.signal(NANO.layers, StepEvent::Read))?;
            card.script.stage([row()?]);
            card.script.stage([self.read_out(1)?]);
        } else {
            // A quad of its own table, copied onto itself: a card may not end with a turn.
            card.script
                .stage([copied_quads(own.powers, own.powers, 1)?]);
        }
        Ok(card)
    }

    /// The second card's part of a sparse layer: the position's codes, the choice for both cards, and its own positions.
    fn second_sparse(
        &self,
        card: &mut StepScript,
        id: usize,
        layer: &SparseLayer,
    ) -> io::Result<()> {
        let (own, near, choice) = (self.own(1), self.near(), self.choice()?);
        let shape = (HEADS, QUERY_WORDS / HEADS);
        let mut stage = vec![
            self.store(card, id, 1)?,
            turned(near.query, own.query, shape, 1)?,
        ];
        if let Some(choice) = &choice {
            let shape = (NANO_INDEX_HEADS, NANO_INDEX_COLUMNS);
            stage.push(turned(near.asked, choice.query, shape, 1)?);
        }
        card.script.stage(stage);
        if let Some(planes) = &choice {
            let choice = Choice {
                index: layer.index,
                queries: planes.query,
                weights: planes.weights,
                scores: planes.scores,
                stride: planes.stride,
                visible: planes.visible,
                lists: [0, 1].map(|rank| self.listed(rank)),
                fault: self.fault(1),
                rows: 1,
            };
            card.script.choose(&choice, 0..1)?;
            card.script.post(self.signal(id, StepEvent::Chosen))?;
        }
        if self.attention(card, 1, layer)?.is_some() {
            let words = MARKS + QUERY_WORDS;
            card.script.stage([copied(near.second, own.sums, words)?]);
        }
        Ok(())
    }
}

/// The marks and the sums of an attention whose words start at an address.
const fn attended_at(words: u64) -> ExpertSums {
    ExpertSums {
        marks: words,
        values: past(words, MARKS),
    }
}

/// Sets the packets of a step to position `seat.0` of a seat of `seat.1`, and to an embedding: where its stored row lies, how
/// many bytes it has, and where the first card copies it. The answer is what the host has to write before the step: a card,
/// an address of its planes, and the word that goes there.
pub(super) fn positioned(
    scripts: &mut [StepScript],
    planes: &[StepPlanes],
    layers: &[TargetLayer],
    (from, bytes, to): (u64, usize, u64),
    seat: (usize, usize),
) -> io::Result<Vec<(usize, u64, u32)>> {
    let quads = bytes.div_ceil(16);
    if quads * 4 > STORED_WORDS || seat.0 >= seat.1 {
        return Err(refused(
            "a stored embedding past its words, or a step past its seat",
        ));
    }
    let copy = scripts
        .first_mut()
        .and_then(|first| first.script.plan.first_mut());
    let copy = copy.ok_or_else(|| refused("a step without its packets"))?;
    *copy = Dispatch {
        barrier: copy.barrier,
        ..copied_quads(to, from, quads)?
    };
    let visible = seat.0 + 1;
    let mut words = Vec::with_capacity(planes.len());
    for (rank, (script, StepPlanes { own, choice, .. })) in
        scripts.iter_mut().zip(planes).enumerate()
    {
        script.set(rank, layers, own.scrap, seat.0)?;
        // A choice writes the counts itself, and all it needs to know is how many positions there are.
        if visible <= NANO_CHOSEN_POSITIONS {
            words.push((
                rank,
                own.counts,
                slice_positions(visible, rank, planes.len()) as u32,
            ));
        } else if let Some(choice) = choice {
            words.push((rank, choice.visible, visible as u32));
        }
    }
    Ok(words)
}

/// The steps of a loaded target, ready to run.
pub(super) struct LoneSteps {
    room: StepRoom,
    /// Each card's script for a row that attends to all it sees, and for one whose positions are chosen.
    scripts: [Option<Vec<StepScript>>; 2],
    /// The rows of the readout on each card that takes some.
    readout: Vec<usize>,
}

impl LoneSteps {
    /// The packets over the layers of a loaded target. `readout` holds each card's rows of the output matrix, in the
    /// order of the vocabulary.
    ///
    /// # Errors
    ///
    /// A matrix off its card or no program can read, or packets past [`PLAN_BYTES`].
    pub(super) fn of(
        room: StepRoom,
        layers: &[TargetLayer],
        tables: &CardTables,
        readout: &[ProductMatrix],
    ) -> io::Result<Self> {
        let of = |chosen: bool| {
            StepBench {
                layers,
                tables,
                readout,
                planes: &room.planes,
                heads: &room.heads,
                host: &room.host,
                signals: room.signals.va(),
                chosen,
            }
            .scripts()
        };
        let chooses = room.planes.iter().any(|planes| planes.choice.is_some());
        let scripts = [Some(of(false)?), chooses.then(|| of(true)).transpose()?];
        let steps = Self {
            room,
            scripts,
            readout: readout.iter().map(|matrix| matrix.rows).collect(),
        };
        for rank in 0..steps.room.cards.len() {
            let scripts = steps.scripts.iter().flatten();
            if scripts.map(|cards| cards[rank].bytes()).sum::<u64>() > PLAN_BYTES {
                return Err(refused("the packets of a one-token step pass their price"));
            }
        }
        Ok(steps)
    }

    /// Runs `token` at `position` of a seat of `positions` and answers its vocabulary row. The cards are idle before this
    /// and when it returns, also behind an error. After an error the layers hold different prefixes, so the caller fences
    /// the seat.
    ///
    /// # Errors
    ///
    /// A card's refusal or failure, or a value that is no number.
    pub(super) fn run(
        &mut self,
        cards: &mut [PairCard],
        layers: &[TargetLayer],
        embedding: &EmbeddingRows,
        token: u32,
        seat: (usize, usize),
    ) -> io::Result<Vec<f32>> {
        let kind = usize::from(seat.0 + 1 > NANO_CHOSEN_POSITIONS);
        let mut scripts = self.scripts[kind]
            .take()
            .ok_or_else(|| refused("a step without its packets"))?;
        let mut cleared = cards.iter_mut();
        let outcome = cleared
            .try_for_each(|card| card.results.write_u32_volatile(FAULT * 4, 0))
            .and_then(|()| self.ready(&mut scripts, layers, embedding, token, seat))
            .and_then(|()| self.pass(cards, &scripts, embedding));
        self.scripts[kind] = Some(scripts);
        outcome?;
        self.logits(cards)
    }

    /// Sets the packets to the token and its position, and raises every signal.
    fn ready(
        &mut self,
        scripts: &mut [StepScript],
        layers: &[TargetLayer],
        embedding: &EmbeddingRows,
        token: u32,
        seat: (usize, usize),
    ) -> io::Result<()> {
        let from = embedding.address + u64::from(token) * embedding.stride as u64;
        let stored = self.room.planes[0].stored(&self.room.host);
        let stored = (from, embedding.stride, stored);
        for (rank, address, word) in positioned(scripts, &self.room.planes, layers, stored, seat)? {
            self.room.write(rank, address, &word.to_le_bytes())?;
        }
        self.room.signals.raise()
    }

    /// Lowers every signal, for a card that waits for one that will not come.
    fn release(&mut self) -> io::Result<()> {
        (0..SIGNALS).try_for_each(|slot| self.room.signals.lower(slot))
    }

    /// One submission a card, with the host's part of it. The cards are idle when this returns.
    fn pass(
        &mut self,
        cards: &mut [PairCard],
        scripts: &[StepScript],
        embedding: &EmbeddingRows,
    ) -> io::Result<()> {
        let mut tickets = Vec::with_capacity(scripts.len());
        let mut outcome = cards
            .iter_mut()
            .zip(scripts)
            .try_for_each(|(card, script)| {
                tickets.push(submitted(card, &script.script)?);
                Ok(())
            });
        if outcome.is_ok() {
            outcome = self.embed(cards, embedding);
            match &outcome {
                // The first card stands still, so nobody else lowers what it owes the second one.
                Err(error) if error.kind() == io::ErrorKind::TimedOut => self.release()?,
                _ => {
                    let slot = StepEvent::Embedded.slot(0);
                    self.room.signals.lower(slot)?;
                }
            }
        } else {
            // At most the first card runs, alone.
            self.release()?;
        }
        for (rank, ticket) in tickets.iter().enumerate().rev() {
            let waited = cards[rank].finish_plan(ticket, &scripts[rank].script.plan);
            if waited.is_err() {
                self.release()?;
            }
            outcome = outcome.and(waited);
        }
        outcome
    }

    /// Decodes the token's embedding once the first card has copied its stored row to the host, which reads card memory
    /// itself at tens of megabytes a second.
    fn embed(&mut self, cards: &mut [PairCard], embedding: &EmbeddingRows) -> io::Result<()> {
        let slot = StepEvent::Stored.slot(0);
        let what = || "the embedding of a step".to_owned();
        self.room.signals.await_lowered(slot, what)?;
        let mut stored = vec![0; embedding.stride];
        cards[0].results.read(STORED * 4, &mut stored)?;
        let mut row = vec![0.; STREAM_WORDS];
        embedding
            .decoder
            .decode(&stored, &mut row)
            .ok_or_else(|| refused("a token embedding is no number"))?;
        let update = self.room.cards[0].offset(self.room.planes[0].embedded())?;
        self.room.cards[0].buffer.write_f32(update, &row)
    }

    /// The vocabulary row a pass left in host memory. A card that met a value that is no number says so there.
    fn logits(&self, cards: &mut [PairCard]) -> io::Result<Vec<f32>> {
        let mut logits = Vec::with_capacity(NANO.vocabulary);
        for (rank, card) in cards.iter_mut().enumerate() {
            if card.results.read_u32_volatile(FAULT * 4)? != 0 {
                return Err(refused(NO_NUMBER));
            }
            if let Some(&words) = self.readout.get(rank) {
                let row: &[f32] = card.results.f32_window_mut(LOGITS * 4, words)?;
                logits.extend_from_slice(row);
            }
        }
        if logits.len() != NANO.vocabulary || !finite(&logits) {
            return Err(refused(NO_NUMBER));
        }
        Ok(logits)
    }
}

const _: () = assert!(DECAYS * HEAD_WORDS == super::plan::DELTA_WORDS);
