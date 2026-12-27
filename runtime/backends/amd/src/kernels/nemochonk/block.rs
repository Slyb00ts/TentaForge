// =============================================================================
// File: block.rs
// Description: A NemoChonk prompt block of up to 2,048 rows of a few seats that stays on the two cards of a pair: where its planes lie, and the packets of each card.
// Example: let [first, second] = Bench { layers: &layers, .. }.scripts()?;
// =============================================================================

//! The linear products read activations of eight bits, one scale for 128 columns, on the integer matrix unit
//! ([`super::matrix`]), and everything between them runs on the cards too ([`super::rows`], [`super::sparse`]). The residual
//! streams are stored in BF16, and a visit of them leaves the next products' codes with the rows it normalizes. A router runs
//! in BF16 on the matrix unit. The strengths and the decays of a recurrent layer keep the exact FP32 tiles ([`super::plan`]),
//! and so do the four weights of a sparse layer's index. The host computes two things from what a card leaves in its memory:
//! the exponents of a recurrent layer, and the experts of each row. Each card gets one submission for the whole block, or for
//! as many of its layers as there is time for. It waits inside it for the other card and for the host by the signals of
//! [`BlockEvent`]. Whatever the next layer reads lies in planes that nothing but a block writes, so the cards may do other
//! work between two layers.
//!
//! **The rows are shared out over the cards**, [`shares`]: a card has the residual streams of its own rows, the visits,
//! the routing, the folds, the shared pair and the output products, from its own copies of those matrices. **The heads of a
//! recurrent layer, the stored positions of a sparse one and the experts stay where they are**, and each card runs its own
//! for all rows. So the cards run the same script. Each sends the other one the token tiles and the expert
//! inputs of its rows, and gets back its rows' heads, attended sums and a sum of the other card's experts. A query has
//! seven times the bytes of the row it is made of, so each card makes those of all rows, and the keys and values of the
//! positions it stores. The second card also holds the index of all positions. Once a row of the block sees more than [`NANO_CHOSEN_POSITIONS`] of them,
//! that card chooses the positions of every row, and the first one waits for its lists.
//!
//! **A run** is the block's rows of one seat, and a block has up to [`BLOCK_RUNS`] of them. The programs that read what a seat
//! holds get a packet a run. No packet reads a row but its own, or walks the rows of a run in order from the state the seat
//! holds. So a row's bits do not depend on the cut of the prompt or on the other seats of its block, and neither
//! [`UNIT_ROWS`] nor the share of a card changes one. A row's experts are summed on each card in the order the row lists
//! them, and then over the cards. Which card has an expert is the model's layout and not a block's.

use super::matrix::{
    CodeWidth, Leaves, NO_ROW, NO_TILE, PART_WORDS, ProductParts, Records, SourceRows, TILE_ROWS,
    TokenTiles, list_bytes, listing, part_records, quantized, quantized_columns, recorded_products,
    turned_products,
};
use super::plan::{
    DECAYS, DELTA_WORDS, HEAD_WORDS, HeadPlanes, KeptState, Lines, ONES, ProductMatrix,
    ProductPair, RecurrentHome, SeatRows, Sheet, TILE_RECORD, copied_quads, half_rows, over_rows,
    past,
};
use super::price::index_room;
use super::rows::{
    Change, ExpertJoin, ExpertReduction, ExpertSums, POWERS, Read, Visit, folded,
    prompt_stream_bytes,
};
use super::script::{Room, Script, Shelf, signal_at};
use super::seats::{CacheBlock, ENTRY_BYTES};
use super::sparse::{
    Choice, INDEX_WORDS, LIST_BYTES, Listed, NANO_CHOSEN_POSITIONS, NANO_INDEX_HEADS,
    NANO_MATCHED_ROWS, PAIR_PARTS, SeatsSeen, Sought, WEIGHT_BYTES, WeighedAttention, normed,
    scored_words,
};
use super::step::{StepStore, embedded, ordered};
use super::tables::{CardTables, VisitPlace};
use super::target::{ExpertLayer, Forward, RecurrentLayer, SparseLayer, TargetLayer, TokenMixer};
use super::{
    GATES, LATENT_WORDS, MOST_EXPERTS, NANO, PAIR_CARDS, PAIR_WORDS, QUERY_WORDS, STREAM_WORDS,
    WINDOW, refused,
};
use crate::kernels::program::{Dispatch, MAX_DISPATCHES, Program};
use std::io;
use std::ops::Range;
use tenta_execution_artifact::NEMOCHONK_EXPERTS;
use tenta_schedule::routed::RoutedOrder;

/// The most rows of one block, and the most seats they belong to.
pub(crate) const UNIT_ROWS: usize = 2048;
pub(super) const BLOCK_RUNS: usize = 8;
/// The most rows of a block of one seat while nobody waits for the cards. A block reads the matrices of the experts once
/// whatever its rows, so a wider one costs less a row. What it holds beside a block of [`UNIT_ROWS`] is memory that the pool of
/// the seats leaves idle ([`super::loan`]), and without it such rows run as two blocks.
pub(crate) const LONE_ROWS: usize = 2 * UNIT_ROWS;

/// The rows of a block that each card has. The first card's fill whole records, so a few rows are all there. No bit follows
/// from the share.
pub(super) fn shares(rows: usize, width: CodeWidth) -> [Range<usize>; PAIR_CARDS] {
    let half = rows.div_ceil(PAIR_CARDS);
    let first = half.next_multiple_of(width.record_rows()).min(rows);
    [0..first, first..rows]
}

/// The other card of the pair.
const fn other(rank: usize) -> usize {
    PAIR_CARDS - 1 - rank
}

/// The most token tiles the rows of one card's experts take.
const EXPERT_TILES: usize = TablePlaces::of(UNIT_ROWS, CodeWidth::Int8).tiles;
/// The experts of a wider block run in two batches, each with as many tiles. An expert's rows stay together, so the first batch
/// may leave the tiles of one free.
const _: () = {
    let most = MOST_EXPERTS + GATES * LONE_ROWS / TILE_ROWS;
    assert!(most + LONE_ROWS / TILE_ROWS <= 2 * EXPERT_TILES);
};
const WIDE_TILES: usize = TablePlaces::of(WIDE_ROWS, CodeWidth::Int16).tiles;
/// The most rows of a block whose codes have two bytes: the planes are those of a whole block of [`CodeWidth::Int8`].
pub(super) const WIDE_ROWS: usize = 256;

/// The most records of one layer whose rows are the same in every block: a record reads sixteen rows of one card.
const fn layer_parts(rows: usize) -> usize {
    8 * (rows / PAIR_CARDS).div_ceil(16)
}
/// FP32 tiles of one layer, of sixteen rows: the strengths' projections for both cards, three bands of heads
/// each, the decays' and the router's.
const fn sheet_words(rows: usize) -> usize {
    (PAIR_CARDS * 3 + 2) * (rows / PAIR_CARDS).div_ceil(16) * TILE_RECORD
}
/// Words of a stored position before it is normalized and coded: key, value and index.
pub(super) const POSITION_WORDS: [usize; 3] = [256, 256, 128];
/// What the ones in front of a card's scratch take of it.
const ONES_BYTES: u64 = (ONES * 4) as u64;
/// The most columns of an activated pair: the dense one.
const DENSE_WORDS: usize = NANO.feed_forward;
/// Rows of one launch of the attention, by the room for their weights.
const ATTENDED_ROWS: usize = 512;
/// The bytes of the scores of one choice: a launch of them over the model's window. A shorter one has more rows. The plane
/// does not follow the window, so what a host is told of the model's window holds for a shorter seat too, and it leaves
/// the second card with less than the first one opens: a host takes the busier card's figure off both cards' room.
pub(super) const SCORE_BYTES: usize = NANO_MATCHED_ROWS * scored_words(index_room(WINDOW)) * 4;
/// Whole launches of the scores fill a choice, where there is room for one.
pub(super) const fn chosen_at_once(stride: usize) -> usize {
    let rows = SCORE_BYTES / (scored_words(stride) * 4);
    let rows = if rows < UNIT_ROWS { rows } else { UNIT_ROWS };
    if rows < NANO_MATCHED_ROWS {
        rows
    } else {
        rows / NANO_MATCHED_ROWS * NANO_MATCHED_ROWS
    }
}

/// What each card holds of all rows of a block. What a later layer reads lies in the buffer of the blocks, and the rest in
/// the card's scratch: see [`Room`].
#[derive(Clone, Copy, Debug)]
pub(super) struct PromptPlanes {
    /// The most rows of a block there.
    pub(super) capacity: usize,
    /// The row a branch reads, as token tiles. The rows of both cards go to both for an attention. Else a card has its own
    /// rows there, in the same place.
    tiles: u64,
    /// The experts' input rows, and the picks' token tiles gathered from them.
    narrow: u64,
    gathered: u64,
    /// The activations of the experts, and their rows in the order of [`RoutedOrder::order`].
    hidden: u64,
    picks: u64,
    /// Which neurons of the experts are live, for a block whose codes have two bytes.
    neurons: u64,
    /// The queries of the attention as their product leaves them, and the weights of [`ATTENDED_ROWS`].
    asked: u64,
    weights: u64,
    /// The keys, the values and the index rows before they are coded. The weights come behind them.
    stored: [u64; 3],
    /// Where the programs store what the card does not keep of a position.
    pub(super) scrap: u64,
    /// The card's positions that each row attends to, where they are chosen, and how many each has. They are not where
    /// anything else lies: a block that breaks off runs on over older lists, which still name stored positions.
    lists: u64,
    pub(super) counts: u64,
    /// The positions of each run's seat on the card in order, the list of all its rows where none is chosen. The block's
    /// first packet writes them.
    order: u64,
    /// The entry of each run's seat, and the one of each row, which names the row's own position.
    pub(super) entries: u64,
    pub(super) row_entries: u64,
    /// The [`HeadPlanes`] of the card's heads.
    pub(super) heads: u64,
    /// The records that are the same in every block.
    records: u64,
    /// The [`RoutedTable`] of the layer that is under way.
    pub(super) table: u64,
    pub(super) powers: u64,
}

impl PromptPlanes {
    /// The planes of the card's heads, `heads`, from [`Self::heads`] on.
    pub(super) const fn stepped(&self, heads: &Range<usize>) -> HeadPlanes {
        HeadPlanes::stepped(heads, self.capacity)
    }
    /// The place of a row's list.
    pub(super) const fn list(&self, row: usize) -> u64 {
        self.lists + (row * LIST_BYTES) as u64
    }
}

/// What the second card holds beside them for the choice of positions, where the seat's window asks for one.
#[derive(Clone, Copy, Debug)]
pub(super) struct ChoicePlanes {
    /// The codes the index is asked with, and the factors of their dots.
    sought: Sought,
    /// How many positions each row sees.
    pub(super) visible: u64,
    scores: u64,
    /// Words of a row's scores, and the rows of one choice.
    stride: usize,
    at_once: usize,
}

/// What a card holds of the rows that are its own, from the first of them on.
#[derive(Clone, Copy, Debug)]
pub(super) struct OwnPlanes {
    streams: u64,
    /// The normalized rows a branch reads, and the ones the experts and the router read.
    pub(super) read: u64,
    shortcut: u64,
    shortcut_tiles: u64,
    /// What a branch adds to the streams.
    update: u64,
    /// The embeddings a block starts with. Its first layer runs in the same part.
    pub(super) embedded: u64,
    /// The widened expert rows, which are added beside the shared ones.
    wide: u64,
    /// The activations of a dense or the shared pair.
    pair: u64,
    /// The router's scores.
    scores: u64,
    /// Each card's part of the experts' sums, and the normalized sums.
    parts: [u64; PAIR_CARDS],
    latents: u64,
    /// Token tiles of the sums, of normed heads or of attended ones.
    small_tiles: u64,
    /// What each card left of the attended heads, and the heads.
    sums: [ExpertSums; PAIR_CARDS],
    attended: u64,
    /// The records of the FP32 tiles, a table a layer.
    sheets: u64,
}

/// The planes of one card over its buffer.
pub(super) struct CardPlanes {
    pub(super) all: PromptPlanes,
    pub(super) own: OwnPlanes,
    /// Those of the second card.
    pub(super) choice: Option<ChoicePlanes>,
    pub(super) bytes: Room,
}

impl CardPlanes {
    /// The planes of the card `rank` for blocks of up to [`UNIT_ROWS`] over its own buffer and its scratch, for a seat of
    /// `window` positions.
    pub(super) fn at(base: Room, rank: usize, heads: &Range<usize>, window: usize) -> Self {
        Self::over(base, rank, heads, window, UNIT_ROWS)
    }

    /// The planes for blocks of up to [`LONE_ROWS`]. The scratch has what lies in one place, and `base.kept` has the rest.
    pub(super) fn lone(base: Room, rank: usize, heads: &Range<usize>, window: usize) -> Self {
        Self::over(base, rank, heads, window, LONE_ROWS)
    }

    fn over(base: Room, rank: usize, heads: &Range<usize>, window: usize, capacity: usize) -> Self {
        let lone = capacity > UNIT_ROWS;
        let card_rows = capacity / PAIR_CARDS;
        let (mut kept, mut scratch) = (Shelf(base.kept), Shelf(base.scratch));
        let rows = |words: usize| capacity * words * 4;
        let mine = |words: usize| card_rows * words * 4;
        let tiles = |columns: usize, tiles: usize| tiles * CodeWidth::Int8.tile_bytes(columns);
        let (block, half) = (capacity / TILE_ROWS, card_rows / TILE_ROWS);
        // A layer has heads to step or positions to attend to, and its experts run behind both. The other card is let on
        // to the next layer only once this one is done with them. So all three lie in one place, behind the ones in front.
        let stepped = HeadPlanes::stepped(heads, capacity);
        let front = scratch.take(stepped.words() * 4);
        let mut seen = Shelf(front + ONES_BYTES);
        let asked = seen.take(rows(QUERY_WORDS));
        let mut raw = Shelf(seen.0);
        let stored = POSITION_WORDS.map(|words| raw.take(rows(words)));
        let scrap = raw.take(CacheBlock::SCRAP_BYTES);
        let weights = seen.take(ATTENDED_ROWS * WEIGHT_BYTES);
        let chooses = rank == 1 && window > NANO_CHOSEN_POSITIONS;
        let mut choice = chooses.then(|| {
            let stride = index_room(window);
            ChoicePlanes {
                sought: Sought::Codes {
                    codes: 0,
                    factors: 0,
                },
                visible: 0,
                // The choice is done before the first weight.
                scores: weights,
                stride,
                at_once: chosen_at_once(stride),
            }
        });
        if chooses {
            seen = Shelf(weights);
            seen.take(SCORE_BYTES.max(ATTENDED_ROWS * WEIGHT_BYTES));
        }
        let mut experts = Shelf(front + ONES_BYTES);
        // Every batch of a wide block has its rows gathered before the first one runs.
        let batches = TablePlaces::of(capacity, CodeWidth::Int8).batches;
        let gathered = experts.take(tiles(LATENT_WORDS, batches * EXPERT_TILES));
        let hidden = experts.take(tiles(PAIR_WORDS, EXPERT_TILES));
        let picks = experts.take(rows(GATES * LATENT_WORDS));
        let neurons = experts.take(list_bytes(WIDE_TILES));
        // The attended heads are done with before a pair runs, and a pair before the other card has queries again. The planes of
        // a wide block's heads have room for both: the sums behind the queries and the pair behind the experts, and neither where
        // the other card leaves the strengths of the next layer.
        let strengths = front + (stepped.beta.end() * 4) as u64;
        let (pair, attended) = if lone {
            let behind = seen.0.max(raw.0).max(strengths);
            (experts.0, behind.next_multiple_of(4096))
        } else {
            let behind = scratch.0.max(seen.0).max(raw.0).max(experts.0);
            (behind, behind)
        };
        let (mut attended, mut paired) = (Shelf(attended), Shelf(pair));
        let mut sums = || ExpertSums {
            values: attended.take(card_rows * ExpertSums::ROW_BYTES),
            marks: attended.take(card_rows * ExpertSums::MARK_BYTES),
        };
        let sums = [sums(), sums()];
        let folded = attended.take(mine(QUERY_WORDS));
        paired.take(tiles(DENSE_WORDS, half));
        scratch.0 = scratch.0.max(attended.0).max(paired.0);
        let shared = scratch.0;
        if lone {
            scratch = Shelf(kept.0);
        }
        let update = scratch.take(mine(STREAM_WORDS));
        let narrow = scratch.take(rows(LATENT_WORDS));
        let wide = scratch.take(mine(STREAM_WORDS));
        let scores = scratch.take(mine(NEMOCHONK_EXPERTS));
        let parts = [(); PAIR_CARDS].map(|()| scratch.take(mine(LATENT_WORDS)));
        let latents = scratch.take(mine(LATENT_WORDS));
        let small_tiles = scratch.take(tiles(QUERY_WORDS, half));
        if let Some(planes) = &mut choice {
            let rows = capacity + Sought::BEHIND;
            planes.sought = Sought::Codes {
                codes: scratch.take(rows * INDEX_WORDS),
                factors: scratch.take(rows * NANO_INDEX_HEADS * 4),
            };
        }
        if lone {
            (kept, scratch) = (scratch, Shelf(shared));
        }
        let all = PromptPlanes {
            capacity,
            heads: front,
            asked,
            weights,
            stored,
            scrap,
            gathered,
            hidden,
            picks,
            neurons,
            // The last visit of a layer codes the rows of the next one.
            tiles: kept.take(tiles(STREAM_WORDS, block)),
            narrow,
            lists: kept.take(capacity * LIST_BYTES),
            counts: kept.take(rows(1)),
            order: kept.take(BLOCK_RUNS * LIST_BYTES),
            entries: kept.take(BLOCK_RUNS * ENTRY_BYTES),
            row_entries: kept.take(capacity * ENTRY_BYTES),
            records: kept.take(NANO.layers * layer_parts(capacity) * PART_WORDS * 4),
            table: kept.take(RoutedTable::bytes(capacity)),
            powers: kept.take(size_of_val(&POWERS)),
        };
        let own = OwnPlanes {
            streams: kept.take(prompt_stream_bytes(card_rows)),
            // The last visit of a layer leaves these three for the next one.
            read: kept.take(mine(STREAM_WORDS)),
            shortcut: kept.take(mine(STREAM_WORDS)),
            shortcut_tiles: kept.take(tiles(STREAM_WORDS, half)),
            sheets: kept.take(NANO.layers * sheet_words(capacity) * 4),
            update,
            // The host writes them into the scratch.
            embedded: if lone { front + ONES_BYTES } else { update },
            wide,
            pair,
            scores,
            parts,
            latents,
            small_tiles,
            sums,
            attended: folded,
        };
        if let Some(planes) = &mut choice {
            planes.visible = kept.take(capacity * 4);
        }
        Self {
            all,
            own,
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
    /// The last hidden row of each run.
    pub(super) hidden: usize,
    /// A word a row, not zero once a value of it is no number.
    pub(super) fault: usize,
    /// The token of each row, where the cards compute the embeddings.
    pub(super) tokens: usize,
}

/// The program that computes embeddings on a card, and the address and the stride of the table's rows.
pub(super) type EmbeddingTable = (Program, u64, usize);

impl HostPlanes {
    /// The planes from the start of their buffer, and the bytes it takes.
    pub(super) fn of() -> (Self, u64) {
        let mut shelf = Shelf(0);
        let mut rows = |words: usize| shelf.take(LONE_ROWS * words * 4) as usize;
        let planes = Self {
            scores: rows(NEMOCHONK_EXPERTS),
            dots: rows(DECAYS),
            hidden: rows((BLOCK_RUNS * STREAM_WORDS).div_ceil(LONE_ROWS)),
            fault: rows(1),
            tokens: rows(1),
        };
        (planes, shelf.0)
    }
}

/// What a card or the host waits for inside a block, some of it from the card that is named. Each layer has a signal for
/// each.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum BlockEvent {
    /// The other card has the token tiles of the row and the experts' rows. Of a recurrent layer it has the strengths and the
    /// host the dots.
    Landed(usize),
    /// The host has the router's scores.
    Scored(usize),
    /// The second card has what a sparse layer's rows ask the index with.
    Queried(usize),
    /// The other card has this one's heads.
    Headed(usize),
    /// The other card has this one's part of the experts.
    Reduced(usize),
    /// The host wrote the exponents.
    Stored,
    /// The first card has the lists of its chosen positions.
    Chosen,
    /// The host wrote the tables of the experts.
    Routed,
}

impl BlockEvent {
    const COUNT: usize = 5 * PAIR_CARDS + 3;
    /// The events the host lowers.
    pub(super) const HOST: [Self; 2] = [Self::Stored, Self::Routed];
    pub(super) const ALL: [Self; Self::COUNT] = [
        Self::Landed(0),
        Self::Landed(1),
        Self::Scored(0),
        Self::Scored(1),
        Self::Queried(0),
        Self::Queried(1),
        Self::Headed(0),
        Self::Headed(1),
        Self::Reduced(0),
        Self::Reduced(1),
        Self::Stored,
        Self::Chosen,
        Self::Routed,
    ];
    /// The number of a layer's signal.
    pub(super) const fn slot(self, layer: usize) -> usize {
        let own = match self {
            Self::Landed(rank) => rank,
            Self::Scored(rank) => 2 + rank,
            Self::Queried(rank) => 4 + rank,
            Self::Headed(rank) => 6 + rank,
            Self::Reduced(rank) => 8 + rank,
            Self::Stored => 10,
            Self::Chosen => 11,
            Self::Routed => 12,
        };
        layer * Self::COUNT + own
    }
}
/// Signals of a block.
pub(super) const EVENTS: usize = NANO.layers * BlockEvent::COUNT;

/// The experts of one card, and the lowest address of each matrix of theirs.
#[derive(Clone, Debug)]
pub(super) struct ExpertBank {
    pub(super) own: Range<usize>,
    pub(super) base: ProductPair,
    /// Whether the downs lie by their columns ([`turned_products`]).
    pub(super) turned: bool,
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
        if count > MOST_EXPERTS || own[count..].iter().any(|pair| pair.up.rank == rank) {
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
            turned: false,
        })
    }
    /// The most token rows of a record of a down.
    pub(super) const fn down_rows(&self, width: CodeWidth) -> usize {
        if self.turned {
            width.turned_rows()
        } else {
            width.record_rows()
        }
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
/// tiles, where each row finds those of its picks that the card has, and their weights.
pub(super) struct RoutedTable {
    places: TablePlaces,
    words: Vec<u32>,
}

/// Where the parts of a [`RoutedTable`] begin, by the most its block can fill.
#[derive(Clone, Copy, Debug)]
struct TablePlaces {
    width: CodeWidth,
    rows: usize,
    /// The experts of a card run in so many batches, one behind the other, each with the figures below.
    batches: usize,
    /// Token tiles of the experts of one card, and the records of their ups and of their downs.
    tiles: usize,
    records: usize,
    downs: usize,
}

impl TablePlaces {
    /// Every pick may lie on one card, and the last tile of each expert may hold one row.
    const fn of(rows: usize, width: CodeWidth) -> Self {
        let picks = GATES * rows;
        let own = if picks < MOST_EXPERTS {
            picks
        } else {
            MOST_EXPERTS
        };
        let whole = own + picks / TILE_ROWS;
        let (batches, tiles) = if rows > UNIT_ROWS {
            (2, MOST_EXPERTS + GATES * UNIT_ROWS / TILE_ROWS)
        } else {
            (1, whole)
        };
        Self {
            width,
            rows,
            batches,
            tiles,
            records: own + picks / width.record_rows(),
            downs: own + picks / width.turned_rows(),
        }
    }
    /// The words of a batch.
    const fn batch(&self) -> usize {
        (self.records + self.downs) * PART_WORDS + self.tiles * TILE_ROWS
    }
    const fn ups(&self, batch: usize) -> usize {
        batch * self.batch()
    }
    const fn downs(&self, batch: usize) -> usize {
        self.ups(batch) + self.records * PART_WORDS
    }
    const fn list(&self, batch: usize) -> usize {
        self.downs(batch) + self.downs * PART_WORDS
    }
    const fn places(&self) -> usize {
        self.batches * self.batch()
    }
    const fn weights(&self) -> usize {
        self.places() + self.rows * GATES
    }
    const fn end(&self) -> usize {
        self.weights() + self.rows * GATES
    }
}

impl RoutedTable {
    /// The bytes of a table for blocks of up to `rows` rows, and of [`WIDE_ROWS`] whose codes have two bytes.
    pub(super) const fn bytes(rows: usize) -> usize {
        let wide = TablePlaces::of(WIDE_ROWS, CodeWidth::Int16).end();
        let most = TablePlaces::of(rows, CodeWidth::Int8).end();
        assert!(wide <= most, "a wide block's table passes a whole block's");
        4 * most
    }

    /// A table for blocks of `rows` rows, by which a card computes nothing.
    pub(super) fn idle(rows: usize, width: CodeWidth) -> Self {
        let places = TablePlaces::of(rows, width);
        let mut words = vec![0; places.end()];
        for batch in 0..places.batches {
            words[places.list(batch)..][..places.tiles * TILE_ROWS].fill(NO_TILE);
        }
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
        let (mut batch, mut tile) = (0, 0);
        for expert in bank.own.clone() {
            let span = order.offsets[expert] as usize..order.offsets[expert + 1] as usize;
            if span.is_empty() {
                continue;
            }
            if tile + span.len().div_ceil(TILE_ROWS) > at.tiles {
                self.batch(batch, tile, [&ups, &downs])?;
                ups.clear();
                downs.clear();
                (batch, tile) = (batch + 1, 0);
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
            let most = (PAIR_WORDS, width.record_rows());
            part_records(&mut ups, up, part, ups_leave, most)?;
            let rows = Leaves::Rows {
                stride: LATENT_WORDS,
            };
            let most = (LATENT_WORDS, bank.down_rows(width));
            part_records(&mut downs, down, part, (rows, width), most)?;
            let end = tile + span.len().div_ceil(TILE_ROWS);
            let slots = self
                .words
                .get_mut(at.list(batch)..)
                .and_then(|list| list.get_mut(..at.tiles * TILE_ROWS))
                .filter(|_| batch < at.batches)
                .and_then(|list| list.get_mut(tile * TILE_ROWS..end * TILE_ROWS))
                .ok_or_else(astray)?;
            let rows = order.order.get(span).ok_or_else(astray)?.iter();
            let rows = rows.map(|&slot| slot / GATES as u32);
            for (slot, row) in slots.iter_mut().zip(rows.chain(std::iter::repeat(NO_ROW))) {
                *slot = row;
            }
            tile = end;
        }
        self.batch(batch, tile, [&ups, &downs])?;
        for idle in batch + 1..at.batches {
            self.batch(idle, 0, [&[], &[]])?;
        }
        let here = order.offsets[bank.own.start]..order.offsets[bank.own.end];
        let places = self.words[at.places()..at.weights()].iter_mut();
        for (place, slot) in places.zip(&order.slot_of) {
            *place = if here.contains(slot) { *slot } else { NO_ROW };
        }
        let shares = self.words[at.weights()..].iter_mut();
        for (word, weight) in shares.zip(weights.as_flattened()) {
            *word = weight.to_bits();
        }
        Ok(())
    }

    /// Ends a batch of so many token tiles with the records of its ups and downs.
    fn batch(&mut self, batch: usize, tiles: usize, [ups, downs]: [&[u32]; 2]) -> io::Result<()> {
        let at = self.places;
        self.words[at.list(batch)..][..at.tiles * TILE_ROWS][tiles * TILE_ROWS..].fill(NO_TILE);
        for (first, most, records) in [
            (at.ups(batch), at.records, ups),
            (at.downs(batch), at.downs, downs),
        ] {
            let room = &mut self.words[first..first + most * PART_WORDS];
            let (used, rest) = room
                .split_at_mut_checked(records.len())
                .ok_or_else(|| refused("a batch of too many records"))?;
            used.copy_from_slice(records);
            rest.fill(0);
        }
        Ok(())
    }
}

/// What a card multiplies its own rows by in one layer: the first card's matrices, or its copies of them.
pub(super) struct RowMatrices {
    pub(super) mixer: MixerMatrices,
    pub(super) forward: ForwardMatrices,
}

pub(super) enum MixerMatrices {
    Recurrent {
        /// The projection of the decays, and those of the strengths of each card's heads.
        decays: ProductMatrix,
        betas: Vec<Vec<ProductMatrix>>,
        output: ProductMatrix,
    },
    /// Query, key, value, index, output, the index's query and the weights of its heads.
    Sparse(Box<[ProductMatrix; 7]>),
}

pub(super) enum ForwardMatrices {
    None,
    Dense(ProductPair),
    /// The router, the way into the experts' width and the way back, and the shared pair.
    Routed(Box<[ProductMatrix; 3]>, ProductPair),
}

impl RowMatrices {
    /// The router and the way into the experts' width, where the layer has experts.
    const fn choosing(&self) -> Option<[ProductMatrix; 2]> {
        match &self.forward {
            ForwardMatrices::Routed(ways, _) => Some([ways[0], ways[1]]),
            _ => None,
        }
    }
}

/// What reads the streams behind a visit, and so in which form it leaves its reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Reader {
    /// The token mixer of the next layer, and the router and the experts' input rows of it: codes, and FP32 rows for the
    /// products that have no codes.
    Mixer,
    /// A dense or a shared pair: codes alone.
    Pair,
    /// The vocabulary and the prediction head: FP32 rows alone.
    Hidden,
}

/// Everything the packets of a block are made from.
pub(super) struct Bench<'a> {
    pub(super) layers: &'a [TargetLayer],
    /// Each card's [`RowMatrices`] of every layer.
    pub(super) matrices: &'a [Vec<RowMatrices>; PAIR_CARDS],
    pub(super) tables: &'a CardTables,
    pub(super) cards: [PromptPlanes; PAIR_CARDS],
    pub(super) own: [OwnPlanes; PAIR_CARDS],
    /// The planes of the choice, where a row of the block sees more positions than it attends to.
    pub(super) choice: Option<ChoicePlanes>,
    /// The planes and the address of the host's buffer.
    pub(super) host: (HostPlanes, u64),
    /// The first of [`EVENTS`] signals.
    pub(super) signals: u64,
    /// The rows of each run.
    pub(super) runs: &'a [usize],
    /// The rows of each run behind which its seat's state is kept, if it is.
    pub(super) kept: &'a [Option<usize>],
    /// The rows of all runs.
    pub(super) rows: usize,
    /// The codes the products of the block read.
    pub(super) width: CodeWidth,
    /// The table of the embeddings the cards compute, or none where the host writes the rows.
    pub(super) table: Option<EmbeddingTable>,
}

/// One card's script, and what its card has to hold before it runs, by address.
#[derive(Default)]
pub(super) struct WrittenRows {
    pub(super) script: Script,
    pub(super) records: Vec<(u64, Vec<u8>)>,
}

/// A card's script under way.
struct Desk {
    rank: usize,
    /// The card's own rows of the block.
    rows: Range<usize>,
    script: Script,
    parts: ProductParts,
    /// The records of the FP32 tiles of the layer.
    sheet: Sheet,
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
    /// The fault words of the rows from `row` on.
    fn fault(&self, row: usize) -> u64 {
        past(self.host(self.host.0.fault), row)
    }
    const fn table(&self) -> TablePlaces {
        TablePlaces::of(self.rows, self.width)
    }
    /// Whether a card has rows of the block.
    fn has_rows(&self, rank: usize) -> bool {
        !shares(self.rows, self.width)[rank].is_empty()
    }
    /// Rows of `columns` that lie close together as the token tiles a matrix reads.
    fn coded(&self, from: u64, rows: usize, columns: usize, to: u64) -> io::Result<Dispatch> {
        let rows = SourceRows {
            address: from,
            stride: columns,
            list: None,
            slots: rows,
        };
        let tiles = TokenTiles {
            address: to,
            columns,
            width: self.width,
        };
        quantized(&rows, tiles)
    }
    /// Where a card's own rows lie among the token tiles of a branch's row.
    fn own_tiles(&self, plane: u64, rows: &Range<usize>) -> u64 {
        plane + (rows.start / TILE_ROWS * self.width.tile_bytes(STREAM_WORDS)) as u64
    }

    /// The script of each card.
    pub(super) fn scripts(&self) -> io::Result<[WrittenRows; PAIR_CARDS]> {
        let most = match self.width {
            CodeWidth::Int8 => self.cards[0].capacity,
            CodeWidth::Int16 => WIDE_ROWS,
        };
        if !(1..=most).contains(&self.rows)
            || !(1..=BLOCK_RUNS).contains(&self.runs.len())
            || self.runs.contains(&0)
            || self.runs.iter().sum::<usize>() != self.rows
            || [
                self.layers.len(),
                self.matrices[0].len(),
                self.matrices[1].len(),
                self.tables.layers.len(),
            ] != [NANO.layers; 4]
        {
            return Err(refused(
                "a block of no or too many rows, or of other layers",
            ));
        }
        let scripts = std::thread::scope(|scope| {
            let far = scope.spawn(|| self.card(1));
            let near = self.card(0);
            let far = far
                .join()
                .map_err(|_| refused("a card's script broke off"))?;
            Ok::<_, io::Error>([near?, far?])
        })?;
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
        let runs = self.runs.iter().zip(self.kept).enumerate();
        let runs = runs.map(|(run, (&rows, kept))| {
            end += rows;
            SeatRows {
                rows: end - rows..end,
                entry: self.cards[rank].entries + (run * ENTRY_BYTES) as u64,
                kept: kept.map(|rows| KeptState { rows, run }),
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

    /// The token tiles of a card's own rows for the other card.
    fn tiles_over(&self, desk: &Desk) -> io::Result<Dispatch> {
        let rows = &desk.rows;
        let [to, from] =
            [other(desk.rank), desk.rank].map(|rank| self.own_tiles(self.cards[rank].tiles, rows));
        if self.width == CodeWidth::Int16 {
            return self.coded(self.own[desk.rank].read, rows.len(), STREAM_WORDS, to);
        }
        let bytes = rows.len().div_ceil(TILE_ROWS) * self.width.tile_bytes(STREAM_WORDS);
        copied_quads(to, from, bytes / 16)
    }

    /// The token tiles that a visit does not leave: codes of two bytes, of a card's own rows and of the experts' input.
    fn wide_tiles(&self, desk: &Desk, shortcut: bool) -> io::Result<Vec<Dispatch>> {
        let (own, count) = (&self.own[desk.rank], desk.rows.len());
        if self.width == CodeWidth::Int8 {
            return Ok(Vec::new());
        }
        let to = self.own_tiles(self.cards[desk.rank].tiles, &desk.rows);
        let mut stage = vec![self.coded(own.read, count, STREAM_WORDS, to)?];
        if shortcut {
            let (from, to) = (own.shortcut, own.shortcut_tiles);
            stage.push(self.coded(from, count, STREAM_WORDS, to)?);
        }
        Ok(stage)
    }

    /// The visit of a card's own rows. A card without any copies a quad of its own table onto itself, for a layer may not
    /// start or end with a turn.
    fn visit(
        &self,
        desk: &mut Desk,
        place: VisitPlace,
        change: Change,
        reader: Reader,
    ) -> io::Result<()> {
        let own = &self.own[desk.rank];
        let packet = if desk.rows.is_empty() {
            let table = self.cards[desk.rank].powers;
            copied_quads(table, table, 1)?
        } else {
            let codes = self.width == CodeWidth::Int8 && reader != Reader::Hidden;
            let row = !codes || reader == Reader::Mixer;
            let tiles = self.own_tiles(self.cards[desk.rank].tiles, &desk.rows);
            let experts = place.shortcut.map_or(0, |_| own.shortcut_tiles);
            let visit = Visit {
                streams: own.streams,
                update: match change {
                    Change::Start => own.embedded,
                    Change::Update { .. } => own.update,
                },
                change,
                read: Read {
                    to: if row { own.read } else { 0 },
                    gain: place.gain,
                },
                shortcut: place.shortcut.map(|gain| Read {
                    to: own.shortcut,
                    gain,
                }),
                constants: place.constants,
                fault: self.fault(desk.rows.start),
                rows: desk.rows.len(),
            };
            visit.packet(if codes { [tiles, experts] } else { [0; 2] })?
        };
        desk.script.stage([packet]);
        Ok(())
    }

    fn card(&self, rank: usize) -> io::Result<WrittenRows> {
        let capacity = self.cards[rank].capacity;
        let words = sheet_words(capacity);
        let sheet = |id: usize| Sheet::at(past(self.own[rank].sheets, id * words));
        let mut desk = Desk {
            rank,
            rows: shares(self.rows, self.width)[rank].clone(),
            script: Script::default(),
            parts: ProductParts::at(
                self.cards[rank].records,
                NANO.layers * layer_parts(capacity),
                self.width,
            ),
            sheet: sheet(0),
        };
        let mut records = Vec::new();
        let visits = self.tables.visits.get(rank);
        let visits = visits.ok_or_else(|| refused("a card without the constants of its visits"))?;
        let mut visits = visits.iter().copied();
        let mut next = || visits.next().ok_or_else(|| refused("a branch of no visit"));
        if let Some((program, table, stride)) = self.table.filter(|_| !desk.rows.is_empty()) {
            let tokens = past(self.host(self.host.0.tokens), desk.rows.start);
            let to = self.own[rank].embedded;
            let rows = desk.rows.len();
            desk.script
                .stage([embedded(program, tokens, (table, stride), to, rows)?]);
        }
        self.visit(&mut desk, next()?, Change::Start, Reader::Mixer)?;
        desk.script.stage(self.in_order(rank)?);
        for (id, (layer, matrices)) in self.layers.iter().zip(&self.matrices[rank]).enumerate() {
            desk.sheet = sheet(id);
            match (&layer.attention, &matrices.mixer) {
                (TokenMixer::Recurrent(layer), MixerMatrices::Recurrent { .. }) => {
                    self.recurrent(&mut desk, id, layer, matrices)?;
                }
                (TokenMixer::Sparse(layer), MixerMatrices::Sparse(own)) => {
                    self.sparse(&mut desk, id, layer, own, matrices)?;
                }
                _ => return Err(refused("the matrices of another layer")),
            }
            let bytes = desk.sheet.bytes();
            if bytes.len() > words * 4 {
                return Err(refused("a layer of too many tiles"));
            }
            records.push((past(self.own[rank].sheets, id * words), bytes));
            let behind = if id + 1 == self.layers.len() {
                Reader::Hidden
            } else {
                Reader::Mixer
            };
            let reader = match layer.forward {
                Forward::None => behind,
                _ => Reader::Pair,
            };
            self.visit(&mut desk, next()?, Change::Update { second: None }, reader)?;
            // Behind a layer without a second branch that visit has read the next layer's row.
            let second = match (&layer.forward, &matrices.forward) {
                (Forward::None, ForwardMatrices::None) => {
                    desk.script.end_layer()?;
                    continue;
                }
                (Forward::Dense(_), ForwardMatrices::Dense(pair)) => {
                    if !desk.rows.is_empty() {
                        for packet in self.pair(&mut desk, pair)? {
                            desk.script.stage(packet);
                        }
                    }
                    None
                }
                (Forward::Routed(layer), ForwardMatrices::Routed(ways, pair)) => {
                    self.routed(&mut desk, id, layer, (&ways[2], pair))?;
                    Some(self.own[rank].wide)
                }
                _ => return Err(refused("the matrices of another layer")),
            };
            self.visit(&mut desk, next()?, Change::Update { second }, behind)?;
            desk.script.end_layer()?;
        }
        let last = self.seats(rank).into_iter().enumerate();
        let last = last.map(|(run, seat)| (run, seat.rows.end - 1));
        let last = last.filter(|(_, row)| desk.rows.contains(row));
        let last = last.map(|(run, row)| {
            copied_quads(
                past(self.host(self.host.0.hidden), run * STREAM_WORDS),
                past(self.own[rank].read, (row - desk.rows.start) * STREAM_WORDS),
                STREAM_WORDS / 4,
            )
        });
        let last = last.collect::<io::Result<Vec<_>>>()?;
        desk.script.stage(last);
        records.push((self.cards[rank].records, desk.parts.bytes()));
        Ok(WrittenRows {
            script: desk.script,
            records,
        })
    }

    /// The router's scores, and the experts' input rows on the card itself and on the other one.
    fn choosing(
        &self,
        desk: &mut Desk,
        [router, narrow]: [ProductMatrix; 2],
    ) -> io::Result<[Option<Dispatch>; 3]> {
        let (own, rows) = (&self.own[desk.rank], desk.rows.clone());
        let from = close(own.shortcut, STREAM_WORDS);
        let to = close(own.scores, router.rows);
        let halved = match self.width {
            CodeWidth::Int8 => half_rows(router, rows.len(), from, to)?,
            CodeWidth::Int16 => None,
        };
        let scores = match halved {
            Some(scores) => Some(scores),
            None => over_rows(&mut desk.sheet, &[router], rows.len(), from, to, false)?,
        };
        let rank = desk.rank;
        let mut inputs = |rank: usize| {
            let to = past(self.cards[rank].narrow, rows.start * narrow.rows);
            let to = close(to, narrow.rows);
            desk.parts
                .over(&[narrow], own.shortcut_tiles, rows.len(), to)
        };
        Ok([scores, inputs(rank)?, inputs(other(rank))?])
    }

    fn recurrent(
        &self,
        desk: &mut Desk,
        id: usize,
        layer: &RecurrentLayer,
        matrices: &RowMatrices,
    ) -> io::Result<()> {
        let MixerMatrices::Recurrent {
            decays,
            betas,
            output,
        } = &matrices.mixer
        else {
            return Err(refused("a recurrent layer without its matrices"));
        };
        if layer.homes.len() != PAIR_CARDS || betas.len() != PAIR_CARDS {
            return Err(refused("a recurrent layer that is not on both cards"));
        }
        let (rank, own, rows) = (desk.rank, &self.own[desk.rank], desk.rows.clone());
        let choosing = matrices.choosing();
        if !rows.is_empty() {
            desk.script
                .stage(self.wide_tiles(desk, choosing.is_some())?);
            let from = close(own.read, STREAM_WORDS);
            let dots = past(self.host(self.host.0.dots), rows.start * decays.rows);
            let dots = close(dots, decays.rows);
            // The way to the other card is the slowest one, and only its heads read those tiles. What goes there or to the host
            // says so by itself, while the router's scores are still under way.
            let mut outward = vec![self.tiles_over(desk)?];
            let mut beside = Vec::with_capacity(3);
            outward.extend(over_rows(
                &mut desk.sheet,
                &[*decays],
                rows.len(),
                from,
                dots,
                false,
            )?);
            for (card, (home, runs)) in layer.homes.iter().zip(betas).enumerate() {
                let beta = self.cards[card].stepped(&home.heads).beta;
                let to = past(self.cards[card].heads, beta.row(rows.start));
                let to = close(to, beta.stride);
                let stage = if card == rank {
                    &mut beside
                } else {
                    &mut outward
                };
                stage.extend(over_rows(
                    &mut desk.sheet,
                    runs,
                    rows.len(),
                    from,
                    to,
                    false,
                )?);
            }
            if let Some(choosing) = choosing {
                let [scores, inputs, others] = self.choosing(desk, choosing)?;
                outward.extend(others);
                beside.extend([scores, inputs].into_iter().flatten());
            }
            let landed = self.signal(id, BlockEvent::Landed(rank));
            desk.script.stage_lowering(outward, beside, landed);
        }
        self.heads(desk, id, &layer.homes[rank], choosing.is_some())?;
        if !rows.is_empty() {
            self.turned_out(desk, id, *output, [])?;
        }
        Ok(())
    }

    /// The router's scores of a card's own rows for the host.
    fn scored(&self, desk: &Desk) -> io::Result<Dispatch> {
        let first = desk.rows.start * NEMOCHONK_EXPERTS;
        copied_quads(
            past(self.host(self.host.0.scores), first),
            self.own[desk.rank].scores,
            desk.rows.len() * NEMOCHONK_EXPERTS / 4,
        )
    }

    /// The output product of an attention over a card's own rows. `made` are the stages behind both cards' heads that leave
    /// their token tiles.
    fn turned_out<const N: usize>(
        &self,
        desk: &mut Desk,
        id: usize,
        output: ProductMatrix,
        made: [Dispatch; N],
    ) -> io::Result<()> {
        let (own, rows) = (&self.own[desk.rank], desk.rows.len());
        desk.script
            .wait(self.signal(id, BlockEvent::Headed(other(desk.rank))))?;
        for packet in made {
            desk.script.stage([packet]);
        }
        let to = close(own.update, STREAM_WORDS);
        let output = desk.parts.over(&[output], own.small_tiles, rows, to)?;
        desk.script.stage(output);
        Ok(())
    }

    /// One card's heads of a recurrent layer over all rows, from the token tiles of the row to those of its normed heads on
    /// the card that has it. The scores of a router go to the host beside the first products.
    fn heads(
        &self,
        desk: &mut Desk,
        id: usize,
        home: &RecurrentHome,
        scored: bool,
    ) -> io::Result<()> {
        let rank = desk.rank;
        if self.has_rows(other(rank)) {
            desk.script
                .wait(self.signal(id, BlockEvent::Landed(other(rank))))?;
        }
        let home = RecurrentHome {
            planes: self.cards[rank].heads,
            ..home.clone()
        };
        let planes = self.cards[rank].stepped(&home.heads);
        let scored = scored && !desk.rows.is_empty();
        let seats = self.seats(rank);
        // The projections of a lone seat's rows run in the parts its delta rule takes, the ones of two stages ahead beside
        // it: the rule leaves the matrix units idle, and a part's rows stay in the cache until the convolution has read them.
        let mut stage = Vec::with_capacity(5);
        if scored {
            stage.push(self.scored(desk)?);
        }
        stage.extend(self.projected(desk, &home, &planes, SeatRows::projected_in(&seats, 0))?);
        desk.script.stage(stage);
        if scored {
            desk.script
                .post(self.signal(id, BlockEvent::Scored(rank)))?;
        }
        let mut stage = home.mixing(&seats, &planes)?;
        stage.extend(self.projected(desk, &home, &planes, SeatRows::projected_in(&seats, 1))?);
        desk.script.stage(stage);
        desk.script.wait(self.signal(id, BlockEvent::Stored))?;
        let normed = close(past(home.planes, planes.normed.first), planes.normed.stride);
        let beside = |stage| {
            let rows = SeatRows::projected_in(&seats, stage + 2);
            self.projected(desk, &home, &planes, rows)
        };
        for stage in home.stepping(&seats, &planes, normed, beside)? {
            desk.script.stage(stage);
        }
        // The codes of a row's heads take less of the way to the other card than their words.
        let columns = home.heads.start * HEAD_WORDS..home.heads.end * HEAD_WORDS;
        let mut stage = Vec::with_capacity(PAIR_CARDS);
        for (rows, own) in shares(self.rows, self.width).into_iter().zip(&self.own) {
            if !rows.is_empty() {
                let from = SourceRows {
                    address: past(normed.first, rows.start * normed.stride),
                    stride: normed.stride,
                    list: None,
                    slots: rows.len(),
                };
                let to = TokenTiles {
                    address: own.small_tiles,
                    columns: DELTA_WORDS,
                    width: self.width,
                };
                stage.push(quantized_columns(&from, to, columns.clone())?);
            }
        }
        desk.script.stage(stage);
        desk.script.post(self.signal(id, BlockEvent::Headed(rank)))
    }

    /// The products of a card's heads over some of the rows. The card that has a row projects its strengths for both.
    fn projected(
        &self,
        desk: &mut Desk,
        home: &RecurrentHome,
        planes: &HeadPlanes,
        rows: Range<usize>,
    ) -> io::Result<Vec<Dispatch>> {
        let mut products = Vec::with_capacity(4);
        if rows.is_empty() {
            return Ok(products);
        }
        let places = home.projections(planes);
        for (which, (runs, to)) in home.inputs.iter().zip(places).enumerate() {
            if which != 3 {
                let tiles = self.cards[desk.rank].tiles;
                products.extend(desk.parts.over_part(runs, tiles, rows.clone(), to)?);
            }
        }
        Ok(products)
    }

    /// The rows the attention reads and the ones the experts start from, then the products of both. Each card makes the queries,
    /// the keys and the values of all rows, stores the positions that are its own and walks them. A choice of positions
    /// needs what the rows ask the index with on the second card.
    fn sparse(
        &self,
        desk: &mut Desk,
        id: usize,
        layer: &SparseLayer,
        matrices: &[ProductMatrix; 7],
        all: &RowMatrices,
    ) -> io::Result<()> {
        let [query, stored @ .., output, asked, weights] = *matrices;
        let (rank, own, rows) = (desk.rank, &self.own[desk.rank], desk.rows.clone());
        let (planes, count) = (&self.cards[rank], rows.len());
        let choosing = all.choosing();
        // The keys of the index, which some files keep in 16 bits, read a card's own rows alone.
        let (coded, plain): (Vec<_>, Vec<_>) = { stored.into_iter().zip(0..) }
            .partition(|(matrix, _)| self.width.programs(matrix.storage.code).is_some());
        if count > 0 {
            let mut stage = self.wide_tiles(desk, choosing.is_some())?;
            if self.choice.is_some() {
                // The planes of the experts' sums and of the output are free until the attention is done.
                let asking = self.tables.layers[id].asking.get(rank).copied();
                let asking = asking.ok_or_else(|| refused("a card without the index's norm"))?;
                stage.push(normed(own.read, asking, own.wide, count)?);
            }
            desk.script.stage(stage);
            // As the tiles of a recurrent layer.
            let mut outward = vec![self.tiles_over(desk)?];
            let mut beside = Vec::with_capacity(6);
            let from = close(own.read, STREAM_WORDS);
            for (matrix, which) in plain {
                for (card, planes) in self.cards.iter().enumerate() {
                    let to = past(planes.stored[which], rows.start * matrix.rows);
                    let to = close(to, matrix.rows);
                    let sheet = &mut desk.sheet;
                    let stage = if card == rank {
                        &mut beside
                    } else {
                        &mut outward
                    };
                    stage.extend(over_rows(sheet, &[matrix], count, from, to, false)?);
                }
            }
            if self.choice.is_some() {
                // The last visit has read the update, and the output comes behind the choice.
                let to = close(own.update, NANO_INDEX_HEADS);
                let sheet = &mut desk.sheet;
                beside.extend(over_rows(sheet, &[weights], count, from, to, false)?);
                beside.push(self.coded(own.wide, count, asked.columns, own.small_tiles)?);
            }
            if let Some(choosing) = choosing {
                let [scores, inputs, others] = self.choosing(desk, choosing)?;
                outward.extend(others);
                beside.extend([scores, inputs].into_iter().flatten());
            }
            let landed = self.signal(id, BlockEvent::Landed(rank));
            desk.script.stage_lowering(outward, beside, landed);
        }
        if self.has_rows(other(rank)) {
            desk.script
                .wait(self.signal(id, BlockEvent::Landed(other(rank))))?;
        }
        let mut stage = Vec::with_capacity(6);
        let scored = count > 0 && choosing.is_some();
        if scored {
            stage.push(self.scored(desk)?);
        }
        let queries = close(planes.asked, QUERY_WORDS);
        stage.extend(
            desk.parts
                .over(&[query], planes.tiles, self.rows, queries)?,
        );
        for (matrix, which) in coded {
            let to = close(planes.stored[which], matrix.rows);
            stage.extend(desk.parts.over(&[matrix], planes.tiles, self.rows, to)?);
        }
        let seeks = count > 0 && self.choice.is_some();
        if seeks {
            let to = close(own.latents, INDEX_WORDS);
            stage.extend(desk.parts.over(&[asked], own.small_tiles, count, to)?);
        }
        desk.script.stage(stage);
        if scored {
            desk.script
                .post(self.signal(id, BlockEvent::Scored(rank)))?;
        }
        let norm = self.tables.layers[id].stored.get(rank).copied();
        let store = StepStore {
            codes: planes.stored,
            norm: norm.ok_or_else(|| refused("a card without the norm of its index rows"))?,
            entries: planes.row_entries,
            shape: CacheBlock::of(rank, PAIR_CARDS),
            ordinal: layer.ordinal,
            fault: self.fault(0),
            rows: self.rows,
        };
        let mut stage = vec![store.packet()?];
        if let Some(choice) = self.choice.filter(|_| seeks) {
            let to = choice.sought.behind(rows.start);
            stage.push(to.packet(own.latents, own.update, count)?);
        }
        desk.script.stage(stage);
        if seeks {
            desk.script
                .post(self.signal(id, BlockEvent::Queried(rank)))?;
        }
        if let Some(choice) = &self.choice {
            if rank == 1 {
                if self.has_rows(0) {
                    desk.script.wait(self.signal(id, BlockEvent::Queried(0)))?;
                }
                self.choose(desk, layer, choice)?;
                desk.script.post(self.signal(id, BlockEvent::Chosen))?;
            } else {
                desk.script.wait(self.signal(id, BlockEvent::Chosen))?;
            }
        }
        self.attention(desk, layer)?;
        desk.script
            .post(self.signal(id, BlockEvent::Headed(rank)))?;
        if count > 0 {
            let [first, second] = own.sums;
            let heads = (own.attended, 0);
            let folded = folded(first, Some(second), heads, planes.powers, count)?;
            let coded = self.coded(own.attended, count, output.columns, own.small_tiles)?;
            self.turned_out(desk, id, output, [folded, coded])?;
        }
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
        for (start, SeatRows { rows, entry, .. }) in self.pieces(1, planes.at_once) {
            let choice = Choice {
                index: layer.index,
                entries: entry,
                seen: SeatsSeen::OneSeat,
                sought: planes.sought.behind(start),
                scores: planes.scores,
                stride: planes.stride,
                visible: past(planes.visible, start),
                lists: [0, 1].map(|rank| self.listed(rank).behind(start)),
                parts: PAIR_PARTS,
                fault: self.fault(start),
                rows: rows.len(),
            };
            desk.script.choose(&choice, start)?;
        }
        Ok(())
    }

    /// The rows of a block over the positions of one card. The sums of a row go to the card that has it.
    fn attention(&self, desk: &mut Desk, layer: &SparseLayer) -> io::Result<()> {
        let rank = desk.rank;
        let home = layer.homes.get(rank);
        let home = home.ok_or_else(|| refused("an attention on a card without positions"))?;
        let own = &self.cards[rank];
        let [first, second] = shares(self.rows, self.width);
        // Pieces run beside each other as long as there is room for the weights of all their rows.
        let mut beside = [const { Vec::new() }; 2];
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
            let (owner, base) = if start < first.end {
                (0, first.start)
            } else {
                (1, second.start)
            };
            let (to, row) = (self.own[owner].sums[rank], start - base);
            let attention = WeighedAttention {
                asked: past(own.asked, start * QUERY_WORDS),
                home: (home.keys, home.values),
                listed,
                weights: own.weights + (taken * WEIGHT_BYTES) as u64,
                to: ExpertSums {
                    values: to.values + (row * ExpertSums::ROW_BYTES) as u64,
                    marks: to.marks + (row * ExpertSums::MARK_BYTES) as u64,
                },
                rows,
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

    /// The runs in pieces of at most `most` rows of one card: the first row of each, and its rows with the entry of their
    /// seat.
    fn pieces(&self, rank: usize, most: usize) -> Vec<(usize, SeatRows)> {
        let shares = shares(self.rows, self.width);
        let mut pieces = Vec::new();
        for SeatRows { rows, entry, .. } in self.seats(rank) {
            for share in &shares {
                let rows = rows.start.max(share.start)..rows.end.min(share.end);
                pieces.extend(rows.clone().step_by(most).map(|start| {
                    let rows = start..(start + most).min(rows.end);
                    let kept = None;
                    (start, SeatRows { rows, entry, kept })
                }));
            }
        }
        pieces
    }

    /// A pair over a card's own rows: their token tiles, the ups and the downs.
    fn pair(&self, desk: &mut Desk, pair: &ProductPair) -> io::Result<[Option<Dispatch>; 3]> {
        let (own, rows) = (&self.own[desk.rank], desk.rows.len());
        let tiles = self.own_tiles(self.cards[desk.rank].tiles, &desk.rows);
        let to = close(own.update, STREAM_WORDS);
        Ok([
            self.wide_tiles(desk, false)?.pop(),
            desk.parts.activated(pair.up, tiles, rows, own.pair)?,
            desk.parts.over(&[pair.down], own.pair, rows, to)?,
        ])
    }

    /// The stages of a card's experts, by the table the host writes: the gathered token tiles, then the ups and the downs of
    /// each batch.
    fn experts(&self, rank: usize, layer: &ExpertLayer) -> io::Result<Vec<Vec<Dispatch>>> {
        let (own, bank) = (
            &self.cards[rank],
            layer
                .banks
                .get(rank)
                .ok_or_else(|| refused("a card without experts"))?,
        );
        let ProductPair { up, down } = bank.base;
        let hidden = down.tiles(own.hidden, self.width);
        let table = self.table();
        let mut stages = vec![Vec::with_capacity(table.batches)];
        for batch in 0..table.batches {
            let bytes = batch * table.tiles * self.width.tile_bytes(LATENT_WORDS);
            let gathered = up.tiles(own.gathered + bytes as u64, self.width);
            let rows = SourceRows {
                address: own.narrow,
                stride: LATENT_WORDS,
                list: Some(past(own.table, table.list(batch))),
                slots: table.tiles * TILE_ROWS,
            };
            stages[0].push(quantized(&rows, gathered)?);
            let records = |first: usize, count: usize| Records {
                address: past(own.table, first),
                count,
                by_part: false,
            };
            let ups = records(table.ups(batch), table.records);
            let ups = recorded_products(up, gathered, own.hidden, ups, Leaves::Activated)?;
            let first = table.downs(batch);
            let [ups, downs] = if bank.turned {
                let downs = records(first, table.downs);
                let to = (own.picks, LATENT_WORDS);
                let lists = (self.width == CodeWidth::Int16).then_some(own.neurons);
                [
                    lists.map_or(Ok(ups.clone()), |lists| listing(ups, lists))?,
                    turned_products(down, hidden, to, downs, lists)?,
                ]
            } else {
                let leaves = Leaves::Rows {
                    stride: LATENT_WORDS,
                };
                let downs = records(first, table.records);
                [
                    ups,
                    recorded_products(down, hidden, own.picks, downs, leaves)?,
                ]
            };
            stages.extend([vec![ups], vec![downs]]);
        }
        Ok(stages)
    }

    /// The shared pair of a card's own rows, and beside it the card's experts for all rows. What they add to a row goes to the
    /// card that has it, where both cards' parts are joined and widened.
    fn routed(
        &self,
        desk: &mut Desk,
        id: usize,
        layer: &ExpertLayer,
        (widen, pair): (&ProductMatrix, &ProductPair),
    ) -> io::Result<()> {
        let (rank, own, rows) = (desk.rank, &self.own[desk.rank], desk.rows.clone());
        let mut shared = [None, None];
        if !rows.is_empty() {
            let [tiles, ups, downs] = self.pair(desk, pair)?;
            desk.script.stage(tiles);
            shared = [ups, downs];
        }
        desk.script.wait(self.signal(id, BlockEvent::Routed))?;
        for stage in self.experts(rank, layer)? {
            desk.script.stage(stage);
        }
        let (all, table) = (&self.cards[rank], self.table());
        let shares = shares(self.rows, self.width);
        // The other card's rows first: what they get takes the longest to arrive. The shared pair runs meanwhile.
        let mut stage = Vec::with_capacity(PAIR_CARDS + 1);
        for card in [other(rank), rank] {
            let (rows, own) = (&shares[card], &self.own[card]);
            if !rows.is_empty() {
                let reduction = ExpertReduction {
                    picks: all.picks,
                    places: past(all.table, table.places() + rows.start * GATES),
                    weights: past(all.table, table.weights() + rows.start * GATES),
                    output: own.parts[rank],
                    rows: rows.len(),
                };
                stage.push(reduction.packet()?);
            }
        }
        let [ups, downs] = shared;
        let reduced = self.signal(id, BlockEvent::Reduced(rank));
        if self.has_rows(other(rank)) && ups.is_some() {
            let own = stage.split_off(1);
            desk.script
                .stage_lowering(stage, own.into_iter().chain(ups), reduced);
            desk.script.stage(downs);
        } else {
            desk.script.stage(stage.into_iter().chain(ups));
            desk.script.stage(downs);
            desk.script.post(reduced)?;
        }
        if rows.is_empty() {
            return Ok(());
        }
        desk.script
            .wait(self.signal(id, BlockEvent::Reduced(other(rank))))?;
        let gain = self.tables.layers[id].gain.get(rank).copied();
        let join = ExpertJoin {
            parts: own.parts,
            output: own.latents,
            gain: gain.ok_or_else(|| refused("a card without the gain of its experts"))?,
            fault: self.fault(rows.start),
            rows: rows.len(),
        };
        desk.script.stage([join.packet()?]);
        desk.script
            .stage([self.coded(own.latents, rows.len(), widen.columns, own.small_tiles)?]);
        let to = close(own.wide, STREAM_WORDS);
        let wide = desk
            .parts
            .over(&[*widen], own.small_tiles, rows.len(), to)?;
        desk.script.stage(wide);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::nemochonk::plan::TileStorage;
    use tenta_schedule::routed::routed_order;

    /// The experts of the first card, a matrix every 4 MiB.
    fn experts() -> Vec<ProductPair> {
        let matrix = |expert: usize, rows, columns| ProductMatrix {
            rank: usize::from(expert >= MOST_EXPERTS),
            rows,
            columns,
            weights: (expert as u64) << 22,
            map: 0,
            storage: TileStorage::of(39).unwrap(),
            skipped: 0,
        };
        let pair = |expert| ProductPair {
            up: matrix(expert, PAIR_WORDS, LATENT_WORDS),
            down: matrix(expert, LATENT_WORDS, PAIR_WORDS),
        };
        (0..NEMOCHONK_EXPERTS).map(pair).collect()
    }

    /// Whatever the experts of a wide block's rows, both batches together list each pick once, in tiles of its own expert.
    #[test]
    fn a_wide_table_lists_every_pick_in_one_of_its_batches() {
        let experts = experts();
        let bank = ExpertBank::of(0, &experts).unwrap();
        let rows = LONE_ROWS;
        // Every pick on one card: spread over all its experts, on the same few, and a part of them on the other card.
        let picks: [&dyn Fn(usize, usize) -> usize; 3] = [
            &|row, gate| (row * 7 + gate * 26) % MOST_EXPERTS,
            &|_, gate| gate * 11,
            &|row, gate| (row * 5 + gate * 51) % NEMOCHONK_EXPERTS,
        ];
        let mut used = Vec::new();
        for pick in picks {
            let ids = (0..rows).flat_map(|row| {
                let mut ids = (0..GATES).map(|gate| pick(row, gate) as u32);
                let mut own = [0; GATES];
                own.fill_with(|| ids.next().unwrap());
                own.sort_unstable();
                own
            });
            let ids = ids.collect::<Vec<_>>();
            let order = routed_order(&ids, GATES, NEMOCHONK_EXPERTS, TILE_ROWS).unwrap();
            let mut table = RoutedTable::idle(rows, CodeWidth::Int8);
            let weights = vec![[0.1; GATES]; rows];
            table.fill(&order, &experts, &bank, &weights).unwrap();
            let at = table.places;
            let mut listed = vec![0; NEMOCHONK_EXPERTS];
            for batch in 0..at.batches {
                let ups = &table.words[at.ups(batch)..][..at.records * PART_WORDS];
                let ups = ups.chunks(PART_WORDS).filter(|record| record[5] > 0);
                let mut tiles = 0;
                for up in ups {
                    let expert = ((u64::from(up[1]) << 32 | u64::from(up[0])) >> 22) as usize;
                    let (tile, count) = (up[4] as usize, up[5] as usize);
                    let slots = &table.words[at.list(batch) + tile * TILE_ROWS..][..count];
                    for &row in slots {
                        let own = &ids[row as usize * GATES..][..GATES];
                        assert!(own.contains(&(expert as u32)), "row {row} of {expert}");
                    }
                    listed[expert] += count;
                    tiles = tiles.max(tile + count.div_ceil(TILE_ROWS));
                }
                assert!(tiles <= at.tiles);
                let behind = &table.words[at.list(batch)..][..at.tiles * TILE_ROWS];
                assert!(
                    behind[tiles * TILE_ROWS..]
                        .iter()
                        .all(|&row| row == NO_TILE)
                );
                used.push(tiles);
            }
            for (expert, &listed) in listed.iter().enumerate().take(MOST_EXPERTS) {
                let wanted = order.offsets[expert + 1] - order.offsets[expert];
                assert_eq!(listed, wanted as usize, "expert {expert}");
            }
        }
        // The first two need both batches, and what falls on half of the experts needs one.
        assert!(
            used[1] > 0 && used[3] > 0 && used[4] > 0 && used[5] == 0,
            "{used:?}"
        );
    }

    /// What a wide block takes of a card's scratch for good, over a usual one, and what it is lent beside.
    #[test]
    fn a_wide_block_takes_little_of_a_card_for_good() {
        let heads = [0..12, 12..DECAYS];
        for window in [2048, 32 * 1024, WINDOW] {
            for (rank, heads) in heads.iter().enumerate() {
                let usual = CardPlanes::at(Room::default(), rank, heads, window).bytes;
                let lone = CardPlanes::lone(Room::default(), rank, heads, window).bytes;
                assert!(
                    lone.scratch < usual.scratch + (20 << 20),
                    "{lone:?} over {usual:?}"
                );
                assert!(lone.kept < 256 << 20, "{lone:?} beside {usual:?}");
            }
        }
    }
}
