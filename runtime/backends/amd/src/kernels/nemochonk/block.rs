// =============================================================================
// File: block.rs
// Description: A NemoChonk prompt block of up to 1,024 rows that stays on the two cards of a pair: where its planes lie, and the one submission of each card.
// Example: let [first, second] = Bench { layers: &layers, .. }.scripts()?;
// =============================================================================

//! The linear products read `Q8B32` activations on the integer matrix unit ([`super::matrix`]), and everything between
//! them runs on the cards too ([`super::rows`], [`super::sparse`]). The strengths of a recurrent layer and the router's
//! scores keep the exact FP32 tiles ([`super::plan`]), and so do its decays: a router is stored in FP32, and a score
//! decides which experts run. The four weights of a sparse layer's index are as few. The host computes three things from
//! what a card leaves in its memory: the exponents of a recurrent layer, the cache rows of a sparse one, and the experts
//! of each row. Each card gets one submission for the whole block. It waits inside it for the other card and for the host
//! by the signals of [`BlockEvent`].
//!
//! **The first card** holds the residual streams and everything that is computed once: the visits of the streams, the
//! routing, the folds, the output products. **Both** step their heads of a recurrent layer, attend to their positions
//! of a sparse one, run their own experts and a part of the shared pair. What the second card computes it writes to its
//! place in the first card's memory. It also holds the index of all positions. Once a row of the block sees more than
//! [`NANO_CHOSEN_POSITIONS`] of them, the second card chooses the positions of every row, and the first one waits for its lists.
//!
//! No packet reads a row but its own, or walks the rows in order from the state the seat holds. So a row's bits do not
//! depend on the cut of the prompt, and neither [`UNIT_ROWS`] nor the share of a card changes one.

use super::matrix::{
    Leaves, NO_ROW, NO_TILE, PART_WORDS, ProductPart, ProductParts, RECORD_ROWS, Records,
    SourceRows, TILE_ROWS, TokenTiles, matrix_products, part_records, quantized, recorded_products,
    tile_bytes, unit_programs,
};
use super::plan::{
    DECAYS, DELTA_WORDS, HEAD_WORDS, HeadPlanes, Lines, ProductMatrix, ProductPair, RecurrentHome,
    Sheet, TILE_RECORD, copied_quads, over_rows, past,
};
use super::price::index_room;
use super::rows::{
    Change, ExpertReduction, ExpertSums, POWERS, READ_BEHIND, Read, VISIT_WORDS, Visit, folded,
    stream_bytes,
};
use super::sparse::{
    Choice, DOT_BYTES, HEADS, INDEX_WORDS, LIST_BYTES, Listed, ListedAttention,
    NANO_CHOSEN_POSITIONS, NANO_INDEX_COLUMNS, NANO_INDEX_HEADS, normed, turned,
};
use super::target::{ExpertLayer, Forward, RecurrentLayer, SparseLayer, TargetLayer, TokenMixer};
use super::{
    GATES, LATENT_WORDS, NANO, PAIR_CARDS, PAIR_WORDS, QUERY_WORDS, STREAM_WORDS, refused,
};
use crate::kernels::group::SIGNAL_STRIDE;
use crate::kernels::program::{Dispatch, MAX_DISPATCHES};
use std::io;
use std::ops::Range;
use tenta_execution_artifact::NEMOCHONK_EXPERTS;
use tenta_schedule::routed::RoutedOrder;

/// The most rows of one block.
pub(super) const UNIT_ROWS: usize = 1024;
/// Sixteenths of a block's rows whose shared pair runs on the first card. That card has the visits and the output
/// products beside its experts. No bit follows from the share.
const FIRST_SHARE: usize = 4;

/// Experts of one card, and the most token tiles and records their rows take: every pick of the block may lie on one
/// card, and the last tile of each expert may hold one row.
const OWN_EXPERTS: usize = NEMOCHONK_EXPERTS / PAIR_CARDS;
const EXPERT_TILES: usize = OWN_EXPERTS + GATES * UNIT_ROWS / TILE_ROWS;
const EXPERT_RECORDS: usize = OWN_EXPERTS + GATES * UNIT_ROWS / RECORD_ROWS;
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
/// The most visits of the streams: one behind each branch, and the start.
pub(super) const VISITS: usize = 2 * NANO.layers + 1;
/// Bytes from the constants of one visit to those of the next.
pub(super) const VISIT_STRIDE: usize = (VISIT_WORDS * 4).next_multiple_of(128);
/// Bytes of the visits' constants and every gain they, the reductions and the norms of the index's queries read.
const CONSTANT_BYTES: usize = VISITS * VISIT_STRIDE
    + (3 * NANO.layers + 1) * STREAM_WORDS * 4
    + NANO.layers * LATENT_WORDS * 4
    + NANO.layers * 2 * STREAM_WORDS * 4;

/// Rows of one launch of the attention, whose dots lie where the experts of the layer leave their activations later.
const ATTENDED_ROWS: usize = 256;
const _: () = assert!(ATTENDED_ROWS * DOT_BYTES <= EXPERT_TILES * tile_bytes(PAIR_WORDS));
/// The bytes of the scores of one choice. A longer window has fewer rows in it. The plane does not follow the window, so
/// what a host is told of the model's window holds for a shorter seat too, and it leaves the second card with less than
/// the first one opens: a host takes the busier card's figure off both cards' room.
const SCORE_BYTES: usize = 128 << 20;

/// Places in one buffer, one behind the other. A walk may read behind the last row of a plane.
struct Shelf(u64);

impl Shelf {
    fn take(&mut self, bytes: usize) -> u64 {
        let at = self.0;
        self.0 = (at + (bytes + READ_BEHIND) as u64).next_multiple_of(4096);
        at
    }
}

/// What each card holds of a block.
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
    /// The positions in order, the list of every row where none is chosen.
    pub(super) order: u64,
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
    read: u64,
    shortcut: u64,
    shortcut_tiles: u64,
    /// What a branch adds to the streams. A block starts with its embeddings there.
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
    pub(super) constants: u64,
}

/// The planes of one card over its buffer.
pub(super) struct CardPlanes {
    pub(super) own: PromptPlanes,
    /// Those of the first card, and those of the second. The other card's name no place.
    pub(super) first: FirstPlanes,
    pub(super) choice: Option<ChoicePlanes>,
    pub(super) bytes: u64,
}

impl CardPlanes {
    /// The planes of the card `rank` over a buffer at `base`, for a seat of `window` positions.
    pub(super) fn at(base: u64, rank: usize, heads: &Range<usize>, window: usize) -> Self {
        let mut shelf = Shelf(base);
        let rows = |words: usize| UNIT_ROWS * words * 4;
        let tiles = |columns: usize, tiles: usize| tiles * tile_bytes(columns);
        let block = UNIT_ROWS / TILE_ROWS;
        let pair = if rank == 0 { DENSE_WORDS } else { PAIR_WORDS };
        let own = PromptPlanes {
            tiles: shelf.take(tiles(STREAM_WORDS, block)),
            narrow: shelf.take(rows(LATENT_WORDS)),
            gathered: shelf.take(tiles(LATENT_WORDS, EXPERT_TILES)),
            hidden: shelf.take(tiles(PAIR_WORDS, EXPERT_TILES)),
            pair: shelf.take(tiles(pair, block)),
            queries: shelf.take(rows(QUERY_WORDS)),
            lists: shelf.take(UNIT_ROWS * LIST_BYTES),
            counts: shelf.take(rows(1)),
            order: shelf.take(LIST_BYTES),
            heads: shelf.take(HeadPlanes::over(heads, UNIT_ROWS).words() * 4),
            records: shelf.take(NANO.layers * LAYER_PARTS * PART_WORDS * 4),
            table: shelf.take(RoutedTable::BYTES),
            powers: shelf.take(size_of_val(&POWERS)),
        };
        // Only the first card has the rest.
        let mut first = |bytes: usize| if rank == 0 { shelf.take(bytes) } else { 0 };
        let mut sums = || ExpertSums {
            values: first(UNIT_ROWS * ExpertSums::ROW_BYTES),
            marks: first(UNIT_ROWS * ExpertSums::MARK_BYTES),
        };
        let sums = [sums(), sums()];
        let first = FirstPlanes {
            streams: first(stream_bytes(UNIT_ROWS)),
            read: first(rows(STREAM_WORDS)),
            shortcut: first(rows(STREAM_WORDS)),
            shortcut_tiles: first(tiles(STREAM_WORDS, block)),
            update: first(rows(STREAM_WORDS)),
            wide: first(rows(STREAM_WORDS)),
            picks: first(rows(GATES * LATENT_WORDS)),
            latents: first(rows(LATENT_WORDS)),
            small_tiles: first(tiles(QUERY_WORDS, block)),
            sums,
            attended: first(rows(QUERY_WORDS)),
            sheets: first(NANO.layers * SHEET_WORDS * 4),
            constants: first(CONSTANT_BYTES),
        };
        let choice = (rank == 1 && window > NANO_CHOSEN_POSITIONS).then(|| {
            let stride = index_room(window);
            let at_once = (SCORE_BYTES / (stride * 4)).min(UNIT_ROWS);
            ChoicePlanes {
                queries: shelf.take(rows(INDEX_WORDS)),
                weights: shelf.take(rows(NANO_INDEX_HEADS)),
                visible: shelf.take(rows(1)),
                scores: shelf.take(SCORE_BYTES),
                stride,
                at_once,
            }
        });
        Self {
            own,
            first,
            choice,
            bytes: shelf.0 - base,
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
    /// The last hidden row.
    pub(super) hidden: usize,
    /// Not zero once a row of the block is no number.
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
            hidden: rows(STREAM_WORDS.div_ceil(UNIT_ROWS)),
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

/// The packets of one card, with the turns between them.
#[derive(Default)]
pub(super) struct Script {
    pub(super) plan: Vec<Dispatch>,
    /// What the first packet waits for.
    pub(super) gate: Option<u64>,
    /// Behind a packet: the signal it lowers, and the one the next packet waits for. Zero is none.
    pub(super) turns: Vec<(usize, u64, u64)>,
    /// The packets that score positions, and the block's rows each scores them for. Their workgroups follow the block's
    /// place in the seat.
    scored: Vec<(usize, Range<usize>)>,
}

impl Script {
    /// Sets the packets to a block that starts at position `first`.
    pub(super) fn set(&mut self, first: usize) -> io::Result<()> {
        for (packet, rows) in &self.scored {
            let groups = Choice::groups(rows.len(), first + rows.end);
            self.plan[*packet].workgroups = u32::try_from(groups).map_err(super::other)?;
        }
        Ok(())
    }
    /// Packets that may run beside each other, behind all before them.
    fn stage(&mut self, stage: impl IntoIterator<Item = Dispatch>) {
        for (i, mut packet) in stage.into_iter().enumerate() {
            packet.barrier = i == 0;
            self.plan.push(packet);
        }
    }
    fn post(&mut self, signal: u64) -> io::Result<()> {
        let after = self.plan.len().checked_sub(1);
        let after = after.ok_or_else(|| refused("a card that has nothing to tell yet"))?;
        self.turns.push((after, signal, 0));
        Ok(())
    }
    fn wait(&mut self, signal: u64) -> io::Result<()> {
        let Some(after) = self.plan.len().checked_sub(1) else {
            return match self.gate.replace(signal) {
                None => Ok(()),
                Some(_) => Err(refused("a card that waits twice before it starts")),
            };
        };
        match self.turns.last_mut() {
            Some((last, _, wait)) if *last == after && *wait == 0 => *wait = signal,
            _ => self.turns.push((after, 0, signal)),
        }
        Ok(())
    }
}

/// The experts of one card, and the lowest address of each matrix of theirs.
#[derive(Clone, Debug)]
pub(super) struct ExpertBank {
    own: Range<usize>,
    base: ProductPair,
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
}

/// What the host tells a card of one routed layer: the records of its ups and downs, the row of each slot of its token
/// tiles, and on the first card where each row finds its picks, and their weights.
pub(super) struct RoutedTable {
    words: Vec<u32>,
}

impl RoutedTable {
    const UPS: usize = 0;
    const DOWNS: usize = Self::UPS + EXPERT_RECORDS * PART_WORDS;
    const LIST: usize = Self::DOWNS + EXPERT_RECORDS * PART_WORDS;
    const PLACES: usize = Self::LIST + EXPERT_TILES * TILE_ROWS;
    const WEIGHTS: usize = Self::PLACES + UNIT_ROWS * GATES;
    const END: usize = Self::WEIGHTS + UNIT_ROWS * GATES;
    pub(super) const BYTES: usize = Self::END * 4;

    /// A table by which a card computes nothing.
    pub(super) fn idle() -> Self {
        let mut words = vec![0; Self::END];
        words[Self::LIST..Self::PLACES].fill(NO_TILE);
        Self { words }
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
        if order.offsets.len() != experts.len() + 1
            || order.slot_of.len() != weights.len() * GATES
            || order.order.len() != order.slot_of.len()
            || weights.len() > UNIT_ROWS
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
                (tile * tile_bytes(PAIR_WORDS)) as u64,
            );
            let down = (
                pair.down.weights - bank.base.down.weights,
                span.start as u64 * latent,
            );
            part_records(&mut ups, up, part, Leaves::Activated, PAIR_WORDS)?;
            let rows = Leaves::Rows {
                stride: LATENT_WORDS,
            };
            part_records(&mut downs, down, part, rows, LATENT_WORDS)?;
            let end = tile + span.len().div_ceil(TILE_ROWS);
            let slots = self
                .words
                .get_mut(Self::LIST..Self::PLACES)
                .and_then(|list| list.get_mut(tile * TILE_ROWS..end * TILE_ROWS))
                .ok_or_else(astray)?;
            let rows = order.order.get(span).ok_or_else(astray)?.iter();
            let rows = rows.map(|&slot| slot / GATES as u32);
            for (slot, row) in slots.iter_mut().zip(rows.chain(std::iter::repeat(NO_ROW))) {
                *slot = row;
            }
            tile = end;
        }
        self.words[Self::LIST + tile * TILE_ROWS..Self::PLACES].fill(NO_TILE);
        for (first, records) in [(Self::UPS, ups), (Self::DOWNS, downs)] {
            let room = &mut self.words[first..first + EXPERT_RECORDS * PART_WORDS];
            let (used, rest) = room
                .split_at_mut_checked(records.len())
                .ok_or_else(astray)?;
            used.copy_from_slice(&records);
            rest.fill(0);
        }
        let places = &mut self.words[Self::PLACES..Self::WEIGHTS];
        places[..order.slot_of.len()].copy_from_slice(&order.slot_of);
        let shares = self.words[Self::WEIGHTS..].iter_mut();
        for (word, weight) in shares.zip(weights.as_flattened()) {
            *word = weight.to_bits();
        }
        Ok(())
    }
}

/// What the blocks read of a layer beside the engine's own bindings: on the first card but for the banks.
pub(super) struct UnitLayer {
    /// The strengths' projections of each card's heads.
    pub(super) betas: Vec<Vec<ProductMatrix>>,
    /// The projection of the decays.
    pub(super) decays: Option<ProductMatrix>,
    /// The gain and the bias of the norm in front of the index's query matrix.
    pub(super) asking: [u64; 2],
    /// The gain of the experts' sum, and each card's bank.
    pub(super) gain: u64,
    pub(super) banks: Vec<ExpertBank>,
}

/// A visit's constants and the gains of its reads.
#[derive(Clone, Copy, Debug)]
pub(super) struct VisitPlace {
    pub(super) constants: u64,
    pub(super) gain: u64,
    /// The gain of the read of the experts and the router, where the next branch belongs to a routed layer.
    pub(super) shortcut: Option<u64>,
}

/// Everything the packets of a block of `rows` rows are made from.
pub(super) struct Bench<'a> {
    pub(super) layers: &'a [TargetLayer],
    pub(super) units: &'a [UnitLayer],
    /// The visits in their order: the start, then one behind each branch.
    pub(super) visits: &'a [VisitPlace],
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
    pub(super) rows: usize,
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
    fn at(planes: &PromptPlanes) -> Self {
        Self {
            script: Script::default(),
            parts: ProductParts::at(planes.records, NANO.layers * LAYER_PARTS),
        }
    }
    /// A matrix over the token tiles of a block's first `rows` rows, `stride` words from one answer to the next.
    fn over(
        &mut self,
        runs: &[ProductMatrix],
        tiles: u64,
        rows: usize,
        to: Lines,
    ) -> io::Result<Option<Dispatch>> {
        let Some(first) = runs.first() else {
            return Err(refused("a product of no matrix"));
        };
        let mut column = 0;
        let list = runs
            .iter()
            .map(|&matrix| {
                let output = past(to.first, column);
                column += matrix.rows;
                ProductPart {
                    matrix,
                    tile: 0,
                    rows,
                    output,
                }
            })
            .collect::<Vec<_>>();
        let tiles = tiles_of(tiles, *first);
        let leaves = Leaves::Rows { stride: to.stride };
        matrix_products(&mut self.parts, &list, tiles, leaves)
    }
    /// The activations of a whole matrix over the token tiles of `rows` rows.
    fn activated(
        &mut self,
        matrix: ProductMatrix,
        tiles: u64,
        rows: usize,
        output: u64,
    ) -> io::Result<Option<Dispatch>> {
        let part = ProductPart {
            matrix,
            tile: 0,
            rows,
            output,
        };
        let tiles = tiles_of(tiles, matrix);
        matrix_products(&mut self.parts, &[part], tiles, Leaves::Activated)
    }
}

/// The token tiles a matrix reads.
const fn tiles_of(address: u64, matrix: ProductMatrix) -> TokenTiles {
    TokenTiles {
        address,
        columns: matrix.columns,
    }
}

/// Rows that lie close together as the token tiles a matrix reads.
fn coded(from: u64, rows: usize, matrix: ProductMatrix, to: u64) -> io::Result<Dispatch> {
    let rows = SourceRows {
        address: from,
        stride: matrix.columns,
        list: None,
        slots: rows,
    };
    quantized(&rows, tiles_of(to, matrix))
}

/// Rows of one matrix behind each other.
const fn close(first: u64, stride: usize) -> Lines {
    Lines { first, stride }
}

impl Bench<'_> {
    fn signal(&self, layer: usize, event: BlockEvent) -> u64 {
        self.signals + (event.slot(layer) * SIGNAL_STRIDE) as u64
    }
    fn host(&self, plane: usize) -> u64 {
        self.host.1 + plane as u64
    }
    /// The rows of the shared pair on the first card, whole records of them.
    fn first_shared(&self) -> usize {
        (self.rows * FIRST_SHARE / 16)
            .next_multiple_of(RECORD_ROWS)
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
        if !(1..=UNIT_ROWS).contains(&self.rows)
            || [self.layers.len(), self.units.len()] != [NANO.layers; 2]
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
        let mut desk = Desk::at(&self.cards[0]);
        let mut records = Vec::new();
        let mut visits = self.visits.iter().copied();
        let mut next = || visits.next().ok_or_else(|| refused("a branch of no visit"));
        desk.script.stage([self.visit(next()?, Change::Start)?]);
        for (id, (layer, unit)) in self.layers.iter().zip(self.units).enumerate() {
            let routed = match &layer.forward {
                Forward::Routed(layer) => Some(layer.as_ref()),
                _ => None,
            };
            let place = past(self.first.sheets, id * SHEET_WORDS);
            let mut sheet = Sheet::at(place);
            match &layer.attention {
                TokenMixer::Recurrent(layer) => {
                    self.recurrent(&mut desk, id, (layer, unit), routed, &mut sheet)?;
                }
                TokenMixer::Sparse(layer) => {
                    self.sparse(&mut desk, id, (layer, unit), routed, &mut sheet)?;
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
                Forward::None => continue,
                Forward::Dense(pair) => {
                    self.dense(&mut desk, pair)?;
                    None
                }
                Forward::Routed(layer) => {
                    self.routed(&mut desk, id, layer, unit)?;
                    Some(self.first.wide)
                }
            };
            desk.script
                .stage([self.visit(next()?, Change::Update { second })?]);
        }
        let last = (self.rows - 1) * STREAM_WORDS;
        desk.script.stage([copied_quads(
            self.host(self.host.0.hidden),
            past(self.first.read, last),
            STREAM_WORDS / 4,
        )?]);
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
            stage.extend(desk.over(&[narrow], self.first.shortcut_tiles, self.rows, to)?);
        }
        Ok(stage)
    }

    fn recurrent(
        &self,
        desk: &mut Desk,
        id: usize,
        (layer, unit): (&RecurrentLayer, &UnitLayer),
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
            coded(first.read, rows, query, self.cards[0].tiles)?,
            coded(first.read, rows, query, self.cards[1].tiles)?,
        ];
        if let Some(layer) = routed {
            stage.push(coded(
                first.shortcut,
                rows,
                layer.inputs[1],
                first.shortcut_tiles,
            )?);
        }
        desk.script.stage(stage);
        desk.script.post(self.signal(id, BlockEvent::Read))?;
        let decays = unit.decays;
        let decays = decays.ok_or_else(|| refused("a recurrent layer without its decays"))?;
        let from = close(first.read, STREAM_WORDS);
        let dots = close(self.host(self.host.0.dots), decays.rows);
        let mut stage = Vec::new();
        stage.extend(over_rows(sheet, &[decays], rows, from, dots, false)?);
        let homes = [self.home(0, near), self.home(1, far)];
        for ((home, planes, _), runs) in homes.iter().zip(&unit.betas) {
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
            .stage([coded(normed.first, rows, layer.output, first.small_tiles)?]);
        let to = close(first.update, STREAM_WORDS);
        let output = desk.over(&[layer.output], first.small_tiles, rows, to)?;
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
                stage.extend(desk.over(runs, self.cards[rank].tiles, self.rows, to)?);
            }
        }
        desk.script.stage(stage);
        desk.script.stage([home.mixing(self.rows, &planes)?]);
        desk.script.wait(self.signal(id, BlockEvent::Stored))?;
        for packet in home.stepping(self.rows, &planes, to)? {
            desk.script.stage([packet]);
        }
        Ok(())
    }

    /// The rows the attention reads and the ones the experts start from, then the products of both. The queries go to both
    /// cards. A choice of positions needs the index's query and weights on the second card.
    fn sparse(
        &self,
        desk: &mut Desk,
        id: usize,
        (layer, unit): (&SparseLayer, &UnitLayer),
        routed: Option<&ExpertLayer>,
        sheet: &mut Sheet,
    ) -> io::Result<()> {
        let [query, stored @ ..] = layer.inputs;
        let (rows, first, own) = (self.rows, &self.first, &self.cards[0]);
        let mut stage = vec![coded(first.read, rows, query, own.tiles)?];
        if let Some(layer) = routed {
            stage.push(coded(
                first.shortcut,
                rows,
                layer.inputs[1],
                first.shortcut_tiles,
            )?);
        }
        if self.choice.is_some() {
            // The planes of the experts' sums and of the output are free until the attention is done.
            stage.push(normed(first.read, unit.asking, first.wide, rows)?);
        }
        desk.script.stage(stage);
        let mut stage = Vec::with_capacity(9);
        for (matrix, plane) in stored.into_iter().zip(self.host.0.positions) {
            let to = close(self.host(plane), matrix.rows);
            if unit_programs(matrix.storage.code).is_some() {
                stage.extend(desk.over(&[matrix], own.tiles, rows, to)?);
            } else {
                // the keys of the index, which some files keep in 16 bits
                let from = close(first.read, STREAM_WORDS);
                stage.extend(over_rows(sheet, &[matrix], rows, from, to, false)?);
            }
        }
        let queries = close(first.attended, QUERY_WORDS);
        stage.extend(desk.over(&[query], own.tiles, rows, queries)?);
        if let Some(choice) = &self.choice {
            let from = close(first.read, STREAM_WORDS);
            let to = close(choice.weights, NANO_INDEX_HEADS);
            stage.extend(over_rows(sheet, &[layer.weights], rows, from, to, false)?);
            stage.push(coded(first.wide, rows, layer.asked, first.small_tiles)?);
        }
        if let Some(layer) = routed {
            stage.extend(self.choosing(desk, layer, sheet)?);
        }
        desk.script.stage(stage);
        desk.script.post(self.signal(id, BlockEvent::Landed))?;
        let both = layer.homes.get(1).is_some_and(Option::is_some);
        let shape = (HEADS, QUERY_WORDS / HEADS);
        let mut stage = Vec::with_capacity(3);
        for planes in self.cards.iter().take(1 + usize::from(both)) {
            stage.push(turned(first.attended, planes.queries, shape, rows)?);
        }
        if self.choice.is_some() {
            let to = close(first.latents, INDEX_WORDS);
            stage.extend(desk.over(&[layer.asked], first.small_tiles, rows, to)?);
        }
        desk.script.stage(stage);
        if let Some(choice) = &self.choice {
            let shape = (NANO_INDEX_HEADS, NANO_INDEX_COLUMNS);
            desk.script
                .stage([turned(first.latents, choice.queries, shape, rows)?]);
        }
        if both {
            desk.script.post(self.signal(id, BlockEvent::Queried))?;
        }
        desk.script.wait(self.signal(id, BlockEvent::Stored))?;
        if self.choice.is_some() {
            desk.script.wait(self.signal(id, BlockEvent::Chosen))?;
        }
        self.attention(desk, 0, layer)?;
        if both {
            desk.script.wait(self.signal(id, BlockEvent::Headed))?;
        }
        let second = both.then_some(first.sums[1]);
        desk.script.stage([folded(
            first.sums[0],
            second,
            first.attended,
            own.powers,
            rows,
        )?]);
        desk.script.stage([coded(
            first.attended,
            rows,
            layer.output,
            first.small_tiles,
        )?]);
        let to = close(first.update, STREAM_WORDS);
        let output = desk.over(&[layer.output], first.small_tiles, rows, to)?;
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
        for start in (0..self.rows).step_by(planes.at_once) {
            let rows = start..(start + planes.at_once).min(self.rows);
            let choice = Choice {
                index: layer.index,
                queries: past(planes.queries, start * INDEX_WORDS),
                weights: past(planes.weights, start * NANO_INDEX_HEADS),
                scores: planes.scores,
                stride: planes.stride,
                visible: past(planes.visible, start),
                lists: [0, 1].map(|rank| self.listed(rank).behind(start)),
                fault: self.host(self.host.0.fault),
                rows: rows.len(),
            };
            desk.script.scored.push((desk.script.plan.len(), rows));
            for packet in choice.packets(planes.stride)? {
                desk.script.stage([packet]);
            }
        }
        Ok(())
    }

    /// The rows of a block over the positions of one card. The sums go to the first card.
    fn attention(&self, desk: &mut Desk, rank: usize, layer: &SparseLayer) -> io::Result<()> {
        let home = layer.homes.get(rank).copied().flatten();
        let home = home.ok_or_else(|| refused("an attention on a card without positions"))?;
        let (own, to) = (&self.cards[rank], self.first.sums[rank]);
        let (listed, longest) = if self.choice.is_some() {
            (self.listed(rank), NANO_CHOSEN_POSITIONS)
        } else {
            let every = Listed {
                lists: own.order,
                stride: 0,
                counts: own.counts,
            };
            (every, NANO_CHOSEN_POSITIONS / PAIR_CARDS)
        };
        for start in (0..self.rows).step_by(ATTENDED_ROWS) {
            let attention = ListedAttention {
                queries: past(own.queries, start * QUERY_WORDS),
                home: (home.keys, home.values),
                listed: listed.behind(start),
                dots: own.hidden,
                to: ExpertSums {
                    values: to.values + (start * ExpertSums::ROW_BYTES) as u64,
                    marks: to.marks + (start * ExpertSums::MARK_BYTES) as u64,
                },
                rows: ATTENDED_ROWS.min(self.rows - start),
                longest,
                apart: false,
            };
            for packet in attention.packets()? {
                desk.script.stage([packet]);
            }
        }
        Ok(())
    }

    fn dense(&self, desk: &mut Desk, pair: &ProductPair) -> io::Result<()> {
        let (rows, own) = (self.rows, &self.cards[0]);
        desk.script
            .stage([coded(self.first.read, rows, pair.up, own.tiles)?]);
        let ups = desk.activated(pair.up, own.tiles, rows, own.pair)?;
        desk.script.stage(ups);
        let to = close(self.first.update, STREAM_WORDS);
        let downs = desk.over(&[pair.down], own.pair, rows, to)?;
        desk.script.stage(downs);
        Ok(())
    }

    /// The packets of a card's experts, by the table the host writes: the gathered token tiles, the ups, the downs.
    fn experts(&self, rank: usize, unit: &UnitLayer) -> io::Result<[Dispatch; 3]> {
        let (own, bank) = (
            &self.cards[rank],
            unit.banks
                .get(rank)
                .ok_or_else(|| refused("a card without experts"))?,
        );
        let ProductPair { up, down } = bank.base;
        let gathered = tiles_of(own.gathered, up);
        let rows = SourceRows {
            address: own.narrow,
            stride: LATENT_WORDS,
            list: Some(past(own.table, RoutedTable::LIST)),
            slots: EXPERT_TILES * TILE_ROWS,
        };
        let records = |first: usize| Records {
            address: past(own.table, first),
            count: EXPERT_RECORDS,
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
                records(RoutedTable::UPS),
                Leaves::Activated,
            )?,
            recorded_products(
                down,
                tiles_of(own.hidden, down),
                self.first.picks,
                records(RoutedTable::DOWNS),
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
            desk.activated(pair.up, own.tiles, run.len(), own.pair)?,
            desk.over(&[pair.down], own.pair, run.len(), to)?,
        ])
    }

    fn routed(
        &self,
        desk: &mut Desk,
        id: usize,
        layer: &ExpertLayer,
        unit: &UnitLayer,
    ) -> io::Result<()> {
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
                stage.push(coded(from, run.len(), pair.up, planes.tiles)?);
            }
        }
        desk.script.stage(stage);
        desk.script.post(self.signal(id, BlockEvent::Shared))?;
        let [shared_ups, shared_downs] = self.shared(desk, 0, layer, 0..cut)?;
        desk.script.wait(self.signal(id, BlockEvent::Routed))?;
        let [gathered, ups, downs] = self.experts(0, unit)?;
        desk.script
            .stage([Some(gathered), shared_ups].into_iter().flatten());
        desk.script
            .stage([Some(ups), shared_downs].into_iter().flatten());
        desk.script.stage([downs]);
        desk.script.wait(self.signal(id, BlockEvent::Reduced))?;
        let reduction = ExpertReduction {
            picks: first.picks,
            places: past(own.table, RoutedTable::PLACES),
            weights: past(own.table, RoutedTable::WEIGHTS),
            output: first.latents,
            gain: unit.gain,
            fault: self.host(self.host.0.fault),
            rows,
        };
        desk.script.stage([reduction.packet()?]);
        desk.script
            .stage([coded(first.latents, rows, layer.widen, first.small_tiles)?]);
        let to = close(first.wide, STREAM_WORDS);
        let wide = desk.over(&[layer.widen], first.small_tiles, rows, to)?;
        desk.script.stage(wide);
        Ok(())
    }

    fn second_card(&self) -> io::Result<WrittenRows> {
        let mut desk = Desk::at(&self.cards[1]);
        // A quad of its own table, copied onto itself: a card may not end or start with a turn.
        let own = self.cards[1].powers;
        let nothing = || copied_quads(own, own, 1);
        for (id, (layer, unit)) in self.layers.iter().zip(self.units).enumerate() {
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
                TokenMixer::Sparse(layer) if layer.homes.get(1).is_some_and(Option::is_some) => {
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
                TokenMixer::Sparse(_) => {}
            }
            if let Forward::Routed(layer) = &layer.forward {
                desk.script.wait(self.signal(id, BlockEvent::Routed))?;
                for packet in self.experts(1, unit)? {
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
        }
        desk.script.stage([nothing()?]);
        Ok(WrittenRows {
            script: desk.script,
            records: vec![(self.cards[1].records, desk.parts.bytes())],
        })
    }
}
