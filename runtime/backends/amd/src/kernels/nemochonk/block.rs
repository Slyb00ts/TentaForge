// =============================================================================
// File: block.rs
// Description: A NemoChonk prompt block of up to 1,024 rows of a few seats that stays on the two cards of a pair: where its planes lie, and the packets of each card.
// Example: let [first, second] = Bench { layers: &layers, .. }.scripts()?;
// =============================================================================

//! The linear products read `Q8B32` activations on the integer matrix unit ([`super::matrix`]), and everything between
//! them runs on the cards too ([`super::rows`], [`super::sparse`]). The strengths of a recurrent layer and the router's
//! scores keep the exact FP32 tiles ([`super::plan`]), and so do its decays: a router is stored in FP32, and a score
//! decides which experts run. The four weights of a sparse layer's index are as few. The host computes three things from
//! what a card leaves in its memory: the exponents of a recurrent layer, the cache rows of a sparse one, and the experts
//! of each row. Each card gets one submission for the whole block, or for as many of its layers as there is time for. It
//! waits inside it for the other card and for the host by the signals of [`BlockEvent`]. Whatever the next layer reads lies
//! in planes that nothing but a block writes, so the cards may do other work between two layers.
//!
//! **The first card** holds the residual streams and everything that is computed once: the visits of the streams, the
//! routing, the folds, the output products. **Both** step their heads of a recurrent layer, attend to their positions
//! of a sparse one, run their own experts and a part of the shared pair. What the second card computes it writes to its
//! place in the first card's memory. It also holds the index of all positions. Once a row of the block sees more than
//! [`NANO_CHOSEN_POSITIONS`] of them, the second card chooses the positions of every row, and the first one waits for its lists.
//!
//! **A run** is the block's rows of one seat, and a block has up to [`BLOCK_RUNS`] of them. The programs that read what a seat
//! holds get a packet a run. No packet reads a row but its own, or walks the rows of a run in order from the state the seat
//! holds. So a row's bits do not depend on the cut of the prompt or on the other seats of its block, and neither
//! [`UNIT_ROWS`] nor the share of a card changes one.

use super::matrix::{
    CodeWidth, Leaves, NO_ROW, NO_TILE, PART_WORDS, ProductParts, Records, SourceRows, TILE_ROWS,
    part_records, quantized, recorded_products,
};
use super::plan::{
    DECAYS, DELTA_WORDS, HEAD_WORDS, HeadPlanes, Lines, ProductMatrix, ProductPair, RecurrentHome,
    SeatRows, Sheet, TILE_RECORD, copied_quads, over_rows, past,
};
use super::price::index_room;
use super::rows::{Change, ExpertReduction, ExpertSums, POWERS, Read, Visit, folded, stream_bytes};
use super::script::{Room, Script, Shelf, signal_at};
use super::seats::{CacheBlock, ENTRY_BYTES};
use super::sparse::{
    Choice, DOT_BYTES, HEADS, INDEX_WORDS, LIST_BYTES, Listed, ListedAttention,
    NANO_CHOSEN_POSITIONS, NANO_INDEX_COLUMNS, NANO_INDEX_HEADS, SeatsSeen, normed, turned,
};
use super::step::ordered;
use super::tables::{CardTables, VisitPlace};
use super::target::{ExpertLayer, Forward, RecurrentLayer, SparseLayer, TargetLayer, TokenMixer};
use super::{
    GATES, LATENT_WORDS, NANO, PAIR_CARDS, PAIR_WORDS, QUERY_WORDS, STREAM_WORDS, refused,
};
use crate::kernels::program::{Dispatch, MAX_DISPATCHES};
use std::io;
use std::ops::Range;
use tenta_execution_artifact::NEMOCHONK_EXPERTS;
use tenta_schedule::routed::RoutedOrder;

/// The most rows of one block, and the most seats they belong to.
pub(crate) const UNIT_ROWS: usize = 1024;
pub(super) const BLOCK_RUNS: usize = 8;
/// Sixteenths of a block's rows whose shared pair runs on the first card. That card has the visits and the output
/// products beside its experts. No bit follows from the share.
const FIRST_SHARE: usize = 4;

/// Experts of one card, and the most token tiles their rows take.
const OWN_EXPERTS: usize = NEMOCHONK_EXPERTS / PAIR_CARDS;
const EXPERT_TILES: usize = TablePlaces::of(UNIT_ROWS, CodeWidth::Int8).tiles;
/// The most rows of a block whose codes have two bytes: the planes are those of a whole block of [`CodeWidth::Int8`].
pub(super) const WIDE_ROWS: usize = 256;

/// The most records of one layer whose rows are the same in every block.
const LAYER_PARTS: usize = 256;
/// FP32 tiles of one layer, of eight rows at the least: the strengths' projections for both cards, three bands of heads
/// each, the decays' and the router's.
const LAYER_TILES: usize = (PAIR_CARDS * 3 + 2) * UNIT_ROWS.div_ceil(8);
const SHEET_WORDS: usize = LAYER_TILES * TILE_RECORD;
/// Words of a stored position before it is normalized and coded: key, value and index.
pub(super) const POSITION_WORDS: [usize; 3] = [256, 256, 128];
/// The most columns of an activated pair: the dense one.
const DENSE_WORDS: usize = NANO.feed_forward;
/// Rows of one launch of the attention, whose dots lie where the experts of the layer leave their activations later.
const ATTENDED_ROWS: usize = 256;
const _: () =
    assert!(ATTENDED_ROWS * DOT_BYTES <= EXPERT_TILES * CodeWidth::Int8.tile_bytes(PAIR_WORDS));
/// The bytes of the scores of one choice. A longer window has fewer rows in it. The plane does not follow the window, so
/// what a host is told of the model's window holds for a shorter seat too, and it leaves the second card with less than
/// the first one opens: a host takes the busier card's figure off both cards' room.
const SCORE_BYTES: usize = 128 << 20;

/// What each card holds of a block. What a later layer reads lies in the buffer of the blocks, and the rest in the card's
/// scratch: see [`Room`].
#[derive(Clone, Copy, Debug)]
pub(super) struct PromptPlanes {
    /// The row a branch reads, as token tiles. The second card has its part of the shared rows there too.
    tiles: u64,
    /// The experts' input rows, and the picks' token tiles gathered from them.
    narrow: u64,
    gathered: u64,
    /// The activations of the experts, and of a dense or the shared pair.
    hidden: u64,
    pair: u64,
    /// Turned queries of the attention.
    queries: u64,
    /// The card's positions that each row attends to, where they are chosen, and how many each has. They are not where
    /// anything else lies: a block that breaks off runs on over older lists, which still name stored positions.
    lists: u64,
    pub(super) counts: u64,
    /// The positions of each run's seat on the card in order, the list of all its rows where none is chosen. The block's
    /// first packet writes them.
    order: u64,
    /// The entry of each run's seat.
    pub(super) entries: u64,
    /// The [`HeadPlanes`] of the card's heads.
    pub(super) heads: u64,
    /// The records that are the same in every block.
    records: u64,
    /// The [`RoutedTable`] of the layer that is under way.
    pub(super) table: u64,
    pub(super) powers: u64,
}

impl PromptPlanes {
    /// The place of a row's list.
    pub(super) const fn list(&self, row: usize) -> u64 {
        self.lists + (row * LIST_BYTES) as u64
    }
}

/// What the second card holds beside them for the choice of positions, where the seat's window asks for one.
#[derive(Clone, Copy, Debug)]
pub(super) struct ChoicePlanes {
    /// The turned queries of the index, and the weights of its heads.
    queries: u64,
    weights: u64,
    /// How many positions each row sees.
    pub(super) visible: u64,
    scores: u64,
    /// Words of a row's scores, and the rows of one choice.
    stride: usize,
    at_once: usize,
}

/// What the first card holds beside them.
#[derive(Clone, Copy, Debug)]
pub(super) struct FirstPlanes {
    streams: u64,
    /// The normalized rows a branch reads, and the ones the experts and the router read.
    pub(super) read: u64,
    shortcut: u64,
    shortcut_tiles: u64,
    /// What a branch adds to the streams. A block starts with its embeddings there, and its first layer runs in the same part.
    pub(super) update: u64,
    /// The widened expert rows, which are added beside the shared ones.
    wide: u64,
    /// The rows of all experts in the order of [`RoutedOrder::order`], and their normalized sums.
    picks: u64,
    latents: u64,
    /// Token tiles of the sums, of normed heads or of attended ones.
    small_tiles: u64,
    sums: [ExpertSums; PAIR_CARDS],
    attended: u64,
    /// The records of the FP32 tiles, a table a layer.
    sheets: u64,
}

/// The planes of one card over its buffer.
pub(super) struct CardPlanes {
    pub(super) own: PromptPlanes,
    /// Those of the first card, and those of the second. The other card's name no place.
    pub(super) first: FirstPlanes,
    pub(super) choice: Option<ChoicePlanes>,
    pub(super) bytes: Room,
}

impl CardPlanes {
    /// The planes of the card `rank` over its own buffer and its scratch, for a seat of `window` positions.
    pub(super) fn at(base: Room, rank: usize, heads: &Range<usize>, window: usize) -> Self {
        let (mut kept, mut scratch) = (Shelf(base.kept), Shelf(base.scratch));
        let rows = |words: usize| UNIT_ROWS * words * 4;
        let tiles = |columns: usize, tiles: usize| tiles * CodeWidth::Int8.tile_bytes(columns);
        let block = UNIT_ROWS / TILE_ROWS;
        let pair = if rank == 0 { DENSE_WORDS } else { PAIR_WORDS };
        let own = PromptPlanes {
            // In front, where every user of the scratch has them.
            heads: scratch.take(HeadPlanes::over(heads, UNIT_ROWS).words() * 4),
            tiles: scratch.take(tiles(STREAM_WORDS, block)),
            narrow: scratch.take(rows(LATENT_WORDS)),
            gathered: scratch.take(tiles(LATENT_WORDS, EXPERT_TILES)),
            hidden: scratch.take(tiles(PAIR_WORDS, EXPERT_TILES)),
            pair: scratch.take(tiles(pair, block)),
            queries: scratch.take(rows(QUERY_WORDS)),
            lists: kept.take(UNIT_ROWS * LIST_BYTES),
            counts: kept.take(rows(1)),
            order: kept.take(BLOCK_RUNS * LIST_BYTES),
            entries: kept.take(BLOCK_RUNS * ENTRY_BYTES),
            records: kept.take(NANO.layers * LAYER_PARTS * PART_WORDS * 4),
            table: kept.take(RoutedTable::BYTES),
            powers: kept.take(size_of_val(&POWERS)),
        };
        // Only the first card has the rest.
        let near = |bytes: usize| (rank == 0).then_some(bytes);
        let mut dead = |bytes: usize| near(bytes).map_or(0, |bytes| scratch.take(bytes));
        let mut sums = || ExpertSums {
            values: dead(UNIT_ROWS * ExpertSums::ROW_BYTES),
            marks: dead(UNIT_ROWS * ExpertSums::MARK_BYTES),
        };
        let sums = [sums(), sums()];
        let mut keep = |bytes: usize| near(bytes).map_or(0, |bytes| kept.take(bytes));
        let first = FirstPlanes {
            streams: keep(stream_bytes(UNIT_ROWS)),
            // The last visit of a layer leaves these two for the next one.
            read: keep(rows(STREAM_WORDS)),
            shortcut: keep(rows(STREAM_WORDS)),
            sheets: keep(NANO.layers * SHEET_WORDS * 4),
            shortcut_tiles: dead(tiles(STREAM_WORDS, block)),
            update: dead(rows(STREAM_WORDS)),
            wide: dead(rows(STREAM_WORDS)),
            picks: dead(rows(GATES * LATENT_WORDS)),
            latents: dead(rows(LATENT_WORDS)),
            small_tiles: dead(tiles(QUERY_WORDS, block)),
            sums,
            attended: dead(rows(QUERY_WORDS)),
        };
        let choice = (rank == 1 && window > NANO_CHOSEN_POSITIONS).then(|| {
            let stride = index_room(window);
            let at_once = (SCORE_BYTES / (stride * 4)).min(UNIT_ROWS);
            ChoicePlanes {
                queries: scratch.take(rows(INDEX_WORDS)),
                weights: scratch.take(rows(NANO_INDEX_HEADS)),
                visible: kept.take(rows(1)),
                scores: scratch.take(SCORE_BYTES),
                stride,
                at_once,
            }
        });
        Self {
            own,
            first,
            choice,
            bytes: Room {
                kept: kept.0 - base.kept,
                scratch: scratch.0 - base.scratch,
            },
        }
    }
}

/// What the cards leave in host memory.
#[derive(Clone, Copy, Debug)]
pub(super) struct HostPlanes {
    /// The router's scores, `[rows, 512]`, and the dots of the decays, `[rows, 24]`.
    pub(super) scores: usize,
    pub(super) dots: usize,
    /// Keys, values and index rows.
    pub(super) positions: [usize; 3],
    /// The last hidden row of each run.
    pub(super) hidden: usize,
    /// A word a row, not zero once a value of it is no number.
    pub(super) fault: usize,
}

impl HostPlanes {
    /// The planes from the start of their buffer, and the bytes it takes.
    pub(super) fn of() -> (Self, u64) {
        let mut shelf = Shelf(0);
        let mut rows = |words: usize| shelf.take(UNIT_ROWS * words * 4) as usize;
        let planes = Self {
            scores: rows(NEMOCHONK_EXPERTS),
            dots: rows(DECAYS),
            positions: POSITION_WORDS.map(&mut rows),
            hidden: rows((BLOCK_RUNS * STREAM_WORDS).div_ceil(UNIT_ROWS)),
            fault: rows(1),
        };
        (planes, shelf.0)
    }
}

/// What a card or the host waits for inside a block. Each layer has a signal for each.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum BlockEvent {
    /// The second card has the token tiles of a recurrent layer's row.
    Read,
    /// The host has what it needs of the layer: dots or positions, and scores.
    Landed,
    /// The second card has the queries of a sparse layer.
    Queried,
    /// The host wrote the exponents, or the cache rows.
    Stored,
    /// The first card has the lists of its chosen positions.
    Chosen,
    /// The first card has the second one's heads.
    Headed,
    /// The host wrote the tables of the experts.
    Routed,
    /// The second card has its part of the shared rows.
    Shared,
    /// The first card has the second one's experts and shared rows.
    Reduced,
}

impl BlockEvent {
    const COUNT: usize = 9;
    /// The events the host lowers.
    pub(super) const HOST: [Self; 2] = [Self::Stored, Self::Routed];
    pub(super) const ALL: [Self; Self::COUNT] = [
        Self::Read,
        Self::Landed,
        Self::Queried,
        Self::Stored,
        Self::Chosen,
        Self::Headed,
        Self::Routed,
        Self::Shared,
        Self::Reduced,
    ];
    /// The number of a layer's signal.
    pub(super) const fn slot(self, layer: usize) -> usize {
        layer * Self::COUNT + self as usize
    }
}
/// Signals of a block.
pub(super) const EVENTS: usize = NANO.layers * BlockEvent::COUNT;

/// The experts of one card, and the lowest address of each matrix of theirs.
#[derive(Clone, Debug)]
pub(super) struct ExpertBank {
    pub(super) own: Range<usize>,
    pub(super) base: ProductPair,
}

impl ExpertBank {
    /// The bank of the card `rank` in a layer's experts.
    pub(super) fn of(rank: usize, experts: &[ProductPair]) -> io::Result<Self> {
        let astray = || refused("the experts of a card do not lie together");
        let start = experts
            .iter()
            .position(|pair| pair.up.rank == rank)
            .ok_or_else(astray)?;
        let own = &experts[start..];
        let count = own.iter().take_while(|pair| pair.up.rank == rank).count();
        if count > OWN_EXPERTS || own[count..].iter().any(|pair| pair.up.rank == rank) {
            return Err(astray());
        }
        let lowest = |of: fn(&ProductPair) -> ProductMatrix| ProductMatrix {
            weights: own[..count]
                .iter()
                .map(|pair| of(pair).weights)
                .min()
                .unwrap_or(0),
            ..of(&own[0])
        };
        Ok(Self {
            own: start..start + count,
            base: ProductPair {
                up: lowest(|pair| pair.up),
                down: lowest(|pair| pair.down),
            },
        })
    }
    /// How far behind the lowest one the up and the down projection of each own expert lie, as a card reads it.
    pub(super) fn offsets(&self, experts: &[ProductPair]) -> io::Result<Vec<u8>> {
        let own = experts.get(self.own.clone());
        let own = own.ok_or_else(|| refused("a bank of other experts"))?;
        let bytes = own.iter().flat_map(|pair| {
            let (up, down) = (pair.up.weights, pair.down.weights);
            [up - self.base.up.weights, down - self.base.down.weights]
        });
        Ok(bytes.flat_map(u64::to_le_bytes).collect())
    }
}

/// What the host tells a card of one routed layer: the records of its ups and downs, the row of each slot of its token
/// tiles, and on the first card where each row finds its picks, and their weights.
pub(super) struct RoutedTable {
    places: TablePlaces,
    words: Vec<u32>,
}

/// Where the parts of a [`RoutedTable`] begin, by the most its block can fill.
#[derive(Clone, Copy, Debug)]
struct TablePlaces {
    width: CodeWidth,
    rows: usize,
    /// Token tiles and records of the experts of one card.
    tiles: usize,
    records: usize,
}

impl TablePlaces {
    /// Every pick may lie on one card, and the last tile of each expert may hold one row.
    const fn of(rows: usize, width: CodeWidth) -> Self {
        let picks = GATES * rows;
        let own = if picks < OWN_EXPERTS {
            picks
        } else {
            OWN_EXPERTS
        };
        Self {
            width,
            rows,
            tiles: own + picks / TILE_ROWS,
            records: own + picks / width.record_rows(),
        }
    }
    const UPS: usize = 0;
    const fn downs(&self) -> usize {
        self.records * PART_WORDS
    }
    const fn list(&self) -> usize {
        2 * self.records * PART_WORDS
    }
    const fn places(&self) -> usize {
        self.list() + self.tiles * TILE_ROWS
    }
    const fn weights(&self) -> usize {
        self.places() + self.rows * GATES
    }
    const fn end(&self) -> usize {
        self.weights() + self.rows * GATES
    }
}

impl RoutedTable {
    pub(super) const BYTES: usize = 4 * TablePlaces::of(UNIT_ROWS, CodeWidth::Int8).end();

    /// A table for blocks of `rows` rows, by which a card computes nothing.
    pub(super) fn idle(rows: usize, width: CodeWidth) -> Self {
        let places = TablePlaces::of(rows, width);
        let mut words = vec![0; places.end()];
        words[places.list()..places.places()].fill(NO_TILE);
        Self { places, words }
    }

    pub(super) fn words(&self) -> &[u32] {
        &self.words
    }

    /// Fills the table for the rows of a block. Each expert's rows start a token tile, in the order of `order`.
    pub(super) fn fill(
        &mut self,
        order: &RoutedOrder,
        experts: &[ProductPair],
        bank: &ExpertBank,
        weights: &[[f32; GATES]],
    ) -> io::Result<()> {
        let astray = || refused("a routed row on no card");
        let at = self.places;
        let width = at.width;
        if order.offsets.len() != experts.len() + 1
            || order.slot_of.len() != weights.len() * GATES
            || order.order.len() != order.slot_of.len()
            || weights.len() != at.rows
        {
            return Err(astray());
        }
        let latent = (LATENT_WORDS * 4) as u64;
        let (mut ups, mut downs) = (Vec::new(), Vec::new());
        let mut tile = 0;
        for expert in bank.own.clone() {
            let span = order.offsets[expert] as usize..order.offsets[expert + 1] as usize;
            if span.is_empty() {
                continue;
            }
            let (pair, part) = (experts[expert], (tile, span.len()));
            let up = (
                pair.up.weights - bank.base.up.weights,
                (tile * width.tile_bytes(PAIR_WORDS)) as u64,
            );
            let down = (
                pair.down.weights - bank.base.down.weights,
                span.start as u64 * latent,
            );
            let ups_leave = (Leaves::Activated, width);
            part_records(&mut ups, up, part, ups_leave, PAIR_WORDS)?;
            let rows = Leaves::Rows {
                stride: LATENT_WORDS,
            };
            part_records(&mut downs, down, part, (rows, width), LATENT_WORDS)?;
            let end = tile + span.len().div_ceil(TILE_ROWS);
            let slots = self
                .words
                .get_mut(at.list()..at.places())
                .and_then(|list| list.get_mut(tile * TILE_ROWS..end * TILE_ROWS))
                .ok_or_else(astray)?;
            let rows = order.order.get(span).ok_or_else(astray)?.iter();
            let rows = rows.map(|&slot| slot / GATES as u32);
            for (slot, row) in slots.iter_mut().zip(rows.chain(std::iter::repeat(NO_ROW))) {
                *slot = row;
            }
            tile = end;
        }
        self.words[at.list() + tile * TILE_ROWS..at.places()].fill(NO_TILE);
        for (first, records) in [(TablePlaces::UPS, ups), (at.downs(), downs)] {
            let room = &mut self.words[first..first + at.records * PART_WORDS];
            let (used, rest) = room
                .split_at_mut_checked(records.len())
                .ok_or_else(astray)?;
            used.copy_from_slice(&records);
            rest.fill(0);
        }
        let places = &mut self.words[at.places()..at.weights()];
        places[..order.slot_of.len()].copy_from_slice(&order.slot_of);
        let shares = self.words[at.weights()..].iter_mut();
        for (word, weight) in shares.zip(weights.as_flattened()) {
            *word = weight.to_bits();
        }
        Ok(())
    }
}

/// Everything the packets of a block are made from.
pub(super) struct Bench<'a> {
    pub(super) layers: &'a [TargetLayer],
    /// The projection of the decays of each recurrent layer, on the first card.
    pub(super) decays: &'a [Option<ProductMatrix>],
    pub(super) tables: &'a CardTables,
    pub(super) cards: [PromptPlanes; PAIR_CARDS],
    pub(super) first: FirstPlanes,
    /// The planes of the choice, where a row of the block sees more positions than it attends to.
    pub(super) choice: Option<ChoicePlanes>,
    /// The first card's heads of the recurrent layers.
    pub(super) heads: Range<usize>,
    /// The planes and the address of the host's buffer.
    pub(super) host: (HostPlanes, u64),
    /// The first of [`EVENTS`] signals.
    pub(super) signals: u64,
    /// The rows of each run.
    pub(super) runs: &'a [usize],
    /// The rows of all runs.
    pub(super) rows: usize,
    /// The codes the products of the block read.
    pub(super) width: CodeWidth,
}

/// One card's script, and what its card has to hold before it runs, by address.
#[derive(Default)]
pub(super) struct WrittenRows {
    pub(super) script: Script,
    pub(super) records: Vec<(u64, Vec<u8>)>,
}

/// A card's script under way.
struct Desk {
    script: Script,
    parts: ProductParts,
}

impl Desk {
    fn at(planes: &PromptPlanes, width: CodeWidth) -> Self {
        Self {
            script: Script::default(),
            parts: ProductParts::at(planes.records, NANO.layers * LAYER_PARTS, width),
        }
    }
}

/// Rows of one matrix behind each other.
const fn close(first: u64, stride: usize) -> Lines {
    Lines { first, stride }
}

impl Bench<'_> {
    fn signal(&self, layer: usize, event: BlockEvent) -> u64 {
        signal_at(self.signals, event.slot(layer))
    }
    fn host(&self, plane: usize) -> u64 {
        self.host.1 + plane as u64
    }
    const fn table(&self) -> TablePlaces {
        TablePlaces::of(self.rows, self.width)
    }
    /// Rows that lie close together as the token tiles a matrix reads.
    fn coded(
        &self,
        from: u64,
        rows: usize,
        matrix: ProductMatrix,
        to: u64,
    ) -> io::Result<Dispatch> {
        let rows = SourceRows {
            address: from,
            stride: matrix.columns,
            list: None,
            slots: rows,
        };
        quantized(&rows, matrix.tiles(to, self.width))
    }
    /// The rows of the shared pair on the first card, whole records of them.
    fn first_shared(&self) -> usize {
        (self.rows * FIRST_SHARE / 16)
            .next_multiple_of(self.width.record_rows())
            .min(self.rows)
    }
    /// A recurrent layer's part of a card in the planes of the blocks, and where its normed heads go on the first card.
    fn home(&self, rank: usize, home: &RecurrentHome) -> (RecurrentHome, HeadPlanes, Lines) {
        let normed = HeadPlanes::over(&self.heads, UNIT_ROWS).normed;
        let to = close(
            past(
                self.cards[0].heads,
                normed.first + home.heads.start * HEAD_WORDS,
            ),
            normed.stride,
        );
        let own = RecurrentHome {
            planes: self.cards[rank].heads,
            ..home.clone()
        };
        (own, HeadPlanes::over(&home.heads, UNIT_ROWS), to)
    }

    /// The script of each card.
    pub(super) fn scripts(&self) -> io::Result<[WrittenRows; PAIR_CARDS]> {
        let most = match self.width {
            CodeWidth::Int8 => UNIT_ROWS,
            CodeWidth::Int16 => WIDE_ROWS,
        };
        if !(1..=most).contains(&self.rows)
            || !(1..=BLOCK_RUNS).contains(&self.runs.len())
            || self.runs.contains(&0)
            || self.runs.iter().sum::<usize>() != self.rows
            || [
                self.layers.len(),
                self.decays.len(),
                self.tables.layers.len(),
            ] != [NANO.layers; 3]
        {
            return Err(refused(
                "a block of no or too many rows, or of other layers",
            ));
        }
        let scripts = [self.first_card()?, self.second_card()?];
        if scripts
            .iter()
            .any(|card| card.script.plan.len() > MAX_DISPATCHES)
        {
            return Err(refused("a launch of too many packets"));
        }
        Ok(scripts)
    }

    /// The rows of each run, and the entry of its seat on a card.
    fn seats(&self, rank: usize) -> Vec<SeatRows> {
        let mut end = 0;
        let runs = self.runs.iter().enumerate().map(|(run, &rows)| {
            end += rows;
            SeatRows {
                rows: end - rows..end,
                entry: self.cards[rank].entries + (run * ENTRY_BYTES) as u64,
            }
        });
        runs.collect()
    }

    /// The packet that lists the positions of each run's seat on a card in their order, where every row attends to all it
    /// sees.
    fn in_order(&self, rank: usize) -> io::Result<Option<Dispatch>> {
        let own = &self.cards[rank];
        let shape = CacheBlock::of(rank, PAIR_CARDS);
        let list = || ordered(own.entries, own.order, shape, self.runs.len());
        self.choice.is_none().then(list).transpose()
    }

    fn visit(&self, place: VisitPlace, change: Change) -> io::Result<Dispatch> {
        Visit {
            streams: self.first.streams,
            update: self.first.update,
            change,
            read: Read {
                to: self.first.read,
                gain: place.gain,
            },
            shortcut: place.shortcut.map(|gain| Read {
                to: self.first.shortcut,
                gain,
            }),
            constants: place.constants,
            fault: self.host(self.host.0.fault),
            rows: self.rows,
        }
        .packet()
    }

    fn first_card(&self) -> io::Result<WrittenRows> {
        let mut desk = Desk::at(&self.cards[0], self.width);
        let mut records = Vec::new();
        let mut visits = self.tables.visits.iter().copied();
        let mut next = || visits.next().ok_or_else(|| refused("a branch of no visit"));
        let start = self.visit(next()?, Change::Start)?;
        desk.script
            .stage([start].into_iter().chain(self.in_order(0)?));
        for (id, layer) in self.layers.iter().enumerate() {
            let routed = match &layer.forward {
                Forward::Routed(layer) => Some(layer.as_ref()),
                _ => None,
            };
            let place = past(self.first.sheets, id * SHEET_WORDS);
            let mut sheet = Sheet::at(place);
            match &layer.attention {
                TokenMixer::Recurrent(layer) => {
                    self.recurrent(&mut desk, id, layer, routed, &mut sheet)?;
                }
                TokenMixer::Sparse(layer) => {
                    self.sparse(&mut desk, id, layer, routed, &mut sheet)?;
                }
            }
            let bytes = sheet.bytes();
            if bytes.len() > SHEET_WORDS * 4 {
                return Err(refused("a layer of too many tiles"));
            }
            records.push((place, bytes));
            let place = next()?;
            desk.script
                .stage([self.visit(place, Change::Update { second: None })?]);
            // Behind a layer without a second branch that visit has read the next layer's row.
            let second = match &layer.forward {
                Forward::None => {
                    desk.script.end_layer()?;
                    continue;
                }
                Forward::Dense(pair) => {
                    self.dense(&mut desk, pair)?;
                    None
                }
                Forward::Routed(layer) => {
                    self.routed(&mut desk, id, layer)?;
                    Some(self.first.wide)
                }
            };
            desk.script
                .stage([self.visit(next()?, Change::Update { second })?]);
            desk.script.end_layer()?;
        }
        let last = self.seats(0).into_iter().enumerate().map(|(run, seat)| {
            copied_quads(
                past(self.host(self.host.0.hidden), run * STREAM_WORDS),
                past(self.first.read, (seat.rows.end - 1) * STREAM_WORDS),
                STREAM_WORDS / 4,
            )
        });
        desk.script.stage(last.collect::<io::Result<Vec<_>>>()?);
        records.push((self.cards[0].records, desk.parts.bytes()));
        Ok(WrittenRows {
            script: desk.script,
            records,
        })
    }

    /// The router's scores for the host, and the experts' input rows on both cards.
    fn choosing(
        &self,
        desk: &mut Desk,
        layer: &ExpertLayer,
        sheet: &mut Sheet,
    ) -> io::Result<Vec<Dispatch>> {
        let [router, narrow] = layer.inputs;
        let from = close(self.first.shortcut, STREAM_WORDS);
        let to = close(self.host(self.host.0.scores), router.rows);
        let mut stage = Vec::with_capacity(3);
        stage.extend(over_rows(sheet, &[router], self.rows, from, to, false)?);
        for planes in &self.cards {
            let to = close(planes.narrow, narrow.rows);
            stage.extend(
                desk.parts
                    .over(&[narrow], self.first.shortcut_tiles, self.rows, to)?,
            );
        }
        Ok(stage)
    }

    fn recurrent(
        &self,
        desk: &mut Desk,
        id: usize,
        layer: &RecurrentLayer,
        routed: Option<&ExpertLayer>,
        sheet: &mut Sheet,
    ) -> io::Result<()> {
        let [near, far] = layer.homes.as_slice() else {
            return Err(refused("a recurrent layer that is not on both cards"));
        };
        let query = near.inputs[0]
            .first()
            .copied()
            .ok_or_else(|| refused("a card without queries"))?;
        let (rows, first) = (self.rows, &self.first);
        let mut stage = vec![
            self.coded(first.read, rows, query, self.cards[0].tiles)?,
            self.coded(first.read, rows, query, self.cards[1].tiles)?,
        ];
        if let Some(layer) = routed {
            stage.push(self.coded(first.shortcut, rows, layer.inputs[1], first.shortcut_tiles)?);
        }
        desk.script.stage(stage);
        desk.script.post(self.signal(id, BlockEvent::Read))?;
        let decays = self.decays[id];
        let decays = decays.ok_or_else(|| refused("a recurrent layer without its decays"))?;
        let from = close(first.read, STREAM_WORDS);
        let dots = close(self.host(self.host.0.dots), decays.rows);
        let mut stage = Vec::new();
        stage.extend(over_rows(sheet, &[decays], rows, from, dots, false)?);
        let homes = [self.home(0, near), self.home(1, far)];
        for ((home, planes, _), runs) in homes.iter().zip(&layer.betas) {
            let [.., beta, _] = home.projections(planes);
            stage.extend(over_rows(sheet, runs, rows, from, beta, false)?);
        }
        if let Some(layer) = routed {
            stage.extend(self.choosing(desk, layer, sheet)?);
        }
        desk.script.stage(stage);
        desk.script.post(self.signal(id, BlockEvent::Landed))?;
        self.heads(desk, id, 0, near)?;
        desk.script.wait(self.signal(id, BlockEvent::Headed))?;
        let normed = homes[0].2;
        if normed.stride != DELTA_WORDS {
            return Err(refused("normed heads that do not lie together"));
        }
        desk.script
            .stage([self.coded(normed.first, rows, layer.output, first.small_tiles)?]);
        let to = close(first.update, STREAM_WORDS);
        let output = desk
            .parts
            .over(&[layer.output], first.small_tiles, rows, to)?;
        desk.script.stage(output);
        Ok(())
    }

    /// One card's heads of a recurrent layer, from the token tiles of the row to its normed heads on the first card.
    fn heads(
        &self,
        desk: &mut Desk,
        id: usize,
        rank: usize,
        home: &RecurrentHome,
    ) -> io::Result<()> {
        let (home, planes, to) = self.home(rank, home);
        let mut stage = Vec::with_capacity(4);
        let places = home.projections(&planes);
        for (which, (runs, to)) in home.inputs.iter().zip(places).enumerate() {
            // The first card projects the strengths of both.
            if which != 3 {
                stage.extend(
                    desk.parts
                        .over(runs, self.cards[rank].tiles, self.rows, to)?,
                );
            }
        }
        desk.script.stage(stage);
        let seats = self.seats(rank);
        desk.script.stage(home.mixing(&seats, &planes)?);
        desk.script.wait(self.signal(id, BlockEvent::Stored))?;
        for stage in home.stepping(&seats, &planes, to)? {
            desk.script.stage(stage);
        }
        Ok(())
    }

    /// The rows the attention reads and the ones the experts start from, then the products of both. The queries go to both
    /// cards. A choice of positions needs the index's query and weights on the second card.
    fn sparse(
        &self,
        desk: &mut Desk,
        id: usize,
        layer: &SparseLayer,
        routed: Option<&ExpertLayer>,
        sheet: &mut Sheet,
    ) -> io::Result<()> {
        let [query, stored @ ..] = layer.inputs;
        let (rows, first, own) = (self.rows, &self.first, &self.cards[0]);
        let mut stage = vec![self.coded(first.read, rows, query, own.tiles)?];
        if let Some(layer) = routed {
            stage.push(self.coded(first.shortcut, rows, layer.inputs[1], first.shortcut_tiles)?);
        }
        if self.choice.is_some() {
            // The planes of the experts' sums and of the output are free until the attention is done.
            stage.push(normed(
                first.read,
                self.tables.layers[id].asking,
                first.wide,
                rows,
            )?);
        }
        desk.script.stage(stage);
        let mut stage = Vec::with_capacity(9);
        for (matrix, plane) in stored.into_iter().zip(self.host.0.positions) {
            let to = close(self.host(plane), matrix.rows);
            if self.width.programs(matrix.storage.code).is_some() {
                stage.extend(desk.parts.over(&[matrix], own.tiles, rows, to)?);
            } else {
                // the keys of the index, which some files keep in 16 bits
                let from = close(first.read, STREAM_WORDS);
                stage.extend(over_rows(sheet, &[matrix], rows, from, to, false)?);
            }
        }
        let queries = close(first.attended, QUERY_WORDS);
        stage.extend(desk.parts.over(&[query], own.tiles, rows, queries)?);
        if let Some(choice) = &self.choice {
            let from = close(first.read, STREAM_WORDS);
            let to = close(choice.weights, NANO_INDEX_HEADS);
            stage.extend(over_rows(sheet, &[layer.weights], rows, from, to, false)?);
            stage.push(self.coded(first.wide, rows, layer.asked, first.small_tiles)?);
        }
        if let Some(layer) = routed {
            stage.extend(self.choosing(desk, layer, sheet)?);
        }
        desk.script.stage(stage);
        desk.script.post(self.signal(id, BlockEvent::Landed))?;
        let shape = (HEADS, QUERY_WORDS / HEADS);
        let mut stage = Vec::with_capacity(3);
        for planes in &self.cards {
            stage.push(turned(first.attended, planes.queries, shape, rows)?);
        }
        if self.choice.is_some() {
            let to = close(first.latents, INDEX_WORDS);
            stage.extend(
                desk.parts
                    .over(&[layer.asked], first.small_tiles, rows, to)?,
            );
        }
        desk.script.stage(stage);
        if let Some(choice) = &self.choice {
            let shape = (NANO_INDEX_HEADS, NANO_INDEX_COLUMNS);
            desk.script
                .stage([turned(first.latents, choice.queries, shape, rows)?]);
        }
        desk.script.post(self.signal(id, BlockEvent::Queried))?;
        desk.script.wait(self.signal(id, BlockEvent::Stored))?;
        if self.choice.is_some() {
            desk.script.wait(self.signal(id, BlockEvent::Chosen))?;
        }
        self.attention(desk, 0, layer)?;
        desk.script.wait(self.signal(id, BlockEvent::Headed))?;
        desk.script.stage([folded(
            first.sums[0],
            Some(first.sums[1]),
            (first.attended, 0),
            own.powers,
            rows,
        )?]);
        desk.script
            .stage([self.coded(first.attended, rows, layer.output, first.small_tiles)?]);
        let to = close(first.update, STREAM_WORDS);
        let output = desk
            .parts
            .over(&[layer.output], first.small_tiles, rows, to)?;
        desk.script.stage(output);
        Ok(())
    }

    /// The lists of a card's chosen positions.
    fn listed(&self, rank: usize) -> Listed {
        let own = &self.cards[rank];
        Listed {
            lists: own.lists,
            stride: LIST_BYTES,
            counts: own.counts,
        }
    }

    /// The choice of positions for the rows of a block, on the second card, which has the index.
    fn choose(
        &self,
        desk: &mut Desk,
        layer: &SparseLayer,
        planes: &ChoicePlanes,
    ) -> io::Result<()> {
        for (start, SeatRows { rows, entry }) in self.pieces(1, planes.at_once) {
            let choice = Choice {
                index: layer.index,
                entries: entry,
                seen: SeatsSeen::OneSeat,
                queries: past(planes.queries, start * INDEX_WORDS),
                weights: past(planes.weights, start * NANO_INDEX_HEADS),
                scores: planes.scores,
                stride: planes.stride,
                visible: past(planes.visible, start),
                lists: [0, 1].map(|rank| self.listed(rank).behind(start)),
                fault: past(self.host(self.host.0.fault), start),
                rows: rows.len(),
            };
            desk.script.choose(&choice, start)?;
        }
        Ok(())
    }

    /// The rows of a block over the positions of one card. The sums go to the first card.
    fn attention(&self, desk: &mut Desk, rank: usize, layer: &SparseLayer) -> io::Result<()> {
        let home = layer.homes.get(rank);
        let home = home.ok_or_else(|| refused("an attention on a card without positions"))?;
        let (own, to) = (&self.cards[rank], self.first.sums[rank]);
        let longest = if self.choice.is_some() {
            NANO_CHOSEN_POSITIONS
        } else {
            NANO_CHOSEN_POSITIONS / PAIR_CARDS
        };
        // Pieces run beside each other as long as there is room for the dots of all their rows.
        let mut beside = [const { Vec::new() }; 3];
        let mut taken = 0;
        for (start, piece) in self.pieces(rank, ATTENDED_ROWS) {
            let rows = piece.rows.len();
            if taken + rows > ATTENDED_ROWS {
                beside
                    .iter_mut()
                    .for_each(|stage| desk.script.stage(stage.drain(..)));
                taken = 0;
            }
            let listed = if self.choice.is_some() {
                self.listed(rank).behind(start)
            } else {
                let run = (piece.entry - own.entries) / ENTRY_BYTES as u64;
                Listed {
                    lists: own.order + run * LIST_BYTES as u64,
                    stride: 0,
                    counts: past(own.counts, start),
                }
            };
            let attention = ListedAttention {
                queries: past(own.queries, start * QUERY_WORDS),
                home: (home.keys, home.values),
                listed,
                dots: own.hidden + (taken * DOT_BYTES) as u64,
                to: ExpertSums {
                    values: to.values + (start * ExpertSums::ROW_BYTES) as u64,
                    marks: to.marks + (start * ExpertSums::MARK_BYTES) as u64,
                },
                rows,
                longest,
                runs: None,
            };
            for (stage, packet) in beside.iter_mut().zip(attention.packets()?) {
                stage.push(packet);
            }
            taken += rows;
        }
        beside
            .into_iter()
            .for_each(|stage| desk.script.stage(stage));
        Ok(())
    }

    /// The runs in pieces of at most `most` rows: the first row of each, and its rows with the entry of their seat.
    fn pieces(&self, rank: usize, most: usize) -> Vec<(usize, SeatRows)> {
        let seats = self.seats(rank).into_iter();
        let pieces = seats.flat_map(|SeatRows { rows, entry }| {
            rows.clone().step_by(most).map(move |start| {
                let rows = start..(start + most).min(rows.end);
                (start, SeatRows { rows, entry })
            })
        });
        pieces.collect()
    }

    fn dense(&self, desk: &mut Desk, pair: &ProductPair) -> io::Result<()> {
        let (rows, own) = (self.rows, &self.cards[0]);
        desk.script
            .stage([self.coded(self.first.read, rows, pair.up, own.tiles)?]);
        let ups = desk.parts.activated(pair.up, own.tiles, rows, own.pair)?;
        desk.script.stage(ups);
        let to = close(self.first.update, STREAM_WORDS);
        let downs = desk.parts.over(&[pair.down], own.pair, rows, to)?;
        desk.script.stage(downs);
        Ok(())
    }

    /// The packets of a card's experts, by the table the host writes: the gathered token tiles, the ups, the downs.
    fn experts(&self, rank: usize, layer: &ExpertLayer) -> io::Result<[Dispatch; 3]> {
        let (own, bank) = (
            &self.cards[rank],
            layer
                .banks
                .get(rank)
                .ok_or_else(|| refused("a card without experts"))?,
        );
        let ProductPair { up, down } = bank.base;
        let gathered = up.tiles(own.gathered, self.width);
        let table = self.table();
        let rows = SourceRows {
            address: own.narrow,
            stride: LATENT_WORDS,
            list: Some(past(own.table, table.list())),
            slots: table.tiles * TILE_ROWS,
        };
        let records = |first: usize| Records {
            address: past(own.table, first),
            count: table.records,
            by_part: false,
        };
        let leaves = Leaves::Rows {
            stride: LATENT_WORDS,
        };
        Ok([
            quantized(&rows, gathered)?,
            recorded_products(
                up,
                gathered,
                own.hidden,
                records(TablePlaces::UPS),
                Leaves::Activated,
            )?,
            recorded_products(
                down,
                down.tiles(own.hidden, self.width),
                self.first.picks,
                records(table.downs()),
                leaves,
            )?,
        ])
    }

    /// A card's part of the shared pair: the ups, then the downs, over token tiles that start with its first row.
    fn shared(
        &self,
        desk: &mut Desk,
        rank: usize,
        layer: &ExpertLayer,
        run: Range<usize>,
    ) -> io::Result<[Option<Dispatch>; 2]> {
        if run.is_empty() {
            return Ok([None, None]);
        }
        let pair = layer
            .shared
            .get(rank)
            .ok_or_else(|| refused("a card without its shared pair"))?;
        let own = &self.cards[rank];
        let to = close(
            past(self.first.update, run.start * STREAM_WORDS),
            STREAM_WORDS,
        );
        Ok([
            desk.parts
                .activated(pair.up, own.tiles, run.len(), own.pair)?,
            desk.parts.over(&[pair.down], own.pair, run.len(), to)?,
        ])
    }

    fn routed(&self, desk: &mut Desk, id: usize, layer: &ExpertLayer) -> io::Result<()> {
        let (rows, first, own) = (self.rows, &self.first, &self.cards[0]);
        let pair = layer
            .shared
            .first()
            .ok_or_else(|| refused("a card without its shared pair"))?;
        let cut = self.first_shared();
        let mut stage = Vec::with_capacity(2);
        for (run, planes) in [0..cut, cut..rows].into_iter().zip(&self.cards) {
            if !run.is_empty() {
                let from = past(first.read, run.start * STREAM_WORDS);
                stage.push(self.coded(from, run.len(), pair.up, planes.tiles)?);
            }
        }
        desk.script.stage(stage);
        desk.script.post(self.signal(id, BlockEvent::Shared))?;
        let [shared_ups, shared_downs] = self.shared(desk, 0, layer, 0..cut)?;
        desk.script.wait(self.signal(id, BlockEvent::Routed))?;
        let [gathered, ups, downs] = self.experts(0, layer)?;
        desk.script
            .stage([Some(gathered), shared_ups].into_iter().flatten());
        desk.script
            .stage([Some(ups), shared_downs].into_iter().flatten());
        desk.script.stage([downs]);
        desk.script.wait(self.signal(id, BlockEvent::Reduced))?;
        let reduction = ExpertReduction {
            picks: first.picks,
            places: past(own.table, self.table().places()),
            weights: past(own.table, self.table().weights()),
            output: first.latents,
            gain: self.tables.layers[id].gain,
            fault: self.host(self.host.0.fault),
            rows,
        };
        desk.script.stage([reduction.packet()?]);
        desk.script
            .stage([self.coded(first.latents, rows, layer.widen, first.small_tiles)?]);
        let to = close(first.wide, STREAM_WORDS);
        let wide = desk
            .parts
            .over(&[layer.widen], first.small_tiles, rows, to)?;
        desk.script.stage(wide);
        Ok(())
    }

    fn second_card(&self) -> io::Result<WrittenRows> {
        let mut desk = Desk::at(&self.cards[1], self.width);
        // A quad of its own table, copied onto itself: neither a card nor a layer may end or start with a turn.
        let own = self.cards[1].powers;
        let nothing = || copied_quads(own, own, 1);
        desk.script.stage(self.in_order(1)?);
        for (id, layer) in self.layers.iter().enumerate() {
            match &layer.attention {
                TokenMixer::Recurrent(layer) => {
                    let home = layer
                        .homes
                        .get(1)
                        .ok_or_else(|| refused("a recurrent layer that is not on both cards"))?;
                    desk.script.wait(self.signal(id, BlockEvent::Read))?;
                    self.heads(&mut desk, id, 1, home)?;
                    desk.script.post(self.signal(id, BlockEvent::Headed))?;
                }
                TokenMixer::Sparse(layer) => {
                    if desk.script.plan.is_empty() {
                        desk.script.stage([nothing()?]);
                    }
                    desk.script.wait(self.signal(id, BlockEvent::Queried))?;
                    desk.script.wait(self.signal(id, BlockEvent::Stored))?;
                    if let Some(planes) = &self.choice {
                        self.choose(&mut desk, layer, planes)?;
                        desk.script.post(self.signal(id, BlockEvent::Chosen))?;
                    }
                    self.attention(&mut desk, 1, layer)?;
                    desk.script.post(self.signal(id, BlockEvent::Headed))?;
                }
            }
            if let Forward::Routed(layer) = &layer.forward {
                desk.script.wait(self.signal(id, BlockEvent::Routed))?;
                for packet in self.experts(1, layer)? {
                    desk.script.stage([packet]);
                }
                let run = self.first_shared()..self.rows;
                if !run.is_empty() {
                    desk.script.wait(self.signal(id, BlockEvent::Shared))?;
                    for packet in self.shared(&mut desk, 1, layer, run)? {
                        desk.script.stage(packet);
                    }
                }
                desk.script.post(self.signal(id, BlockEvent::Reduced))?;
            }
            desk.script.stage([nothing()?]);
            desk.script.end_layer()?;
        }
        Ok(WrittenRows {
            script: desk.script,
            records: vec![(self.cards[1].records, desk.parts.bytes())],
        })
    }
}
