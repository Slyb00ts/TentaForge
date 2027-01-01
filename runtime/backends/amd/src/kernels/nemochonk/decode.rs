// =============================================================================
// File: decode.rs
// Description: The next tokens of up to 32 NemoChonk seats, up to 128 in all, as one submission a card: where its planes lie, and the packets of each card.
// Example: let scripts = StepBench { layers: &layers, kind, .. }.scripts()?;
// =============================================================================

//! A step computes for each of its rows what a prompt block of one row computes: the same sums in the same order over the
//! same seat, so its bits are the block's, alone and beside any other rows. It differs in how the work reaches the cards:
//!
//! - What the host decides for a block, a card decides for a step ([`super::step`], with the host's bits): the experts of
//!   each row, the exponents of its decays, the cache row of its position, and its embedding. So a card gets one submission
//!   a step, and the host does nothing inside it.
//! - A row belongs to a seat of its own. Whatever a packet reads or writes of the seat it finds in the row's entry
//!   ([`super::seats`]), so the packets follow from the [`StepForm`] alone, and one script serves every step of its kind.
//! - An expert takes all the rows that picked it at once, so a card reads it once ([`StepGather`]). The attention is one
//!   launch over all rows.
//! - The router reads the streams from before the attention. So a card has two queues: the attention, the shared pairs and the
//!   streams run on one, and the experts on the other, each behind its own work alone. The router itself goes in front of the
//!   attention: beside it, it would share the card's memory with products of many times its size, and the experts wait for it.
//!
//! **The products.** A coded step reads its rows as 16-bit codes on the integer matrix unit
//! ([`super::matrix::CodeWidth::Int16`]). The products a prompt block keeps in FP32 stay so: the strengths, the exponents, the router, and
//! the index's weights and its keys where a file has them in 16 bits. So does every matrix the file stores in BF16, whose
//! product over any rows has the bits of the lone row's ([`StepProducts::Mixed`]). Every product of an exact step is the lone
//! row's own FP32 one ([`super::plan::lone_product`]), or has its bits ([`StepProducts::Several`]).
//!
//! **The first card** holds the streams. It routes the rows, folds and reduces them, and widens the experts' sums. **Each
//! card** steps its own heads, attends to its own positions and runs its own experts, and the second one takes a half of the
//! readout where it has room for one. What it computes goes to its place in the first card's memory. Alone, the first card
//! does all of it. The queues of both cards wait for each other by the signals of [`StepEvent`].
//!
//! **The parted products.** Over codes each card multiplies its own heads by their columns of a recurrent layer's
//! output matrix, and it has its part of the units between the two matrices of a shared or a dense pair. The next visit adds the
//! first card's row and the second one's. In FP32 a sum stays whole: the first card has the output products and the dense
//! pairs, and the second one the shared pairs.

use super::block::POSITION_WORDS;
use super::matrix::{
    CodeWidth, Leaves, PART_WORDS, ProductParts, Records, SourceRows, TILE_ROWS, list_bytes,
    listing, picked_ups, picks, quantized, recorded_products, turned_products,
};
use super::pick;
use super::plan::{
    DECAYS, DELTA_WORDS, HEAD_BANDS, HEAD_WORDS, HeadPlanes, LISTED_BYTES, Lines, ONES,
    ProductMatrix, ProductPair, RecurrentHome, Sheet, TILE_LIMIT, TILE_RECORD, copied_quads,
    listed_products, lone_runs, over_rows, past,
};
use super::price::index_room;
use super::rows::{
    Change, ExpertSums, POWERS, Read, ReadCopies, StepReduction, Visit, folded, stream_bytes,
};
#[cfg(test)]
use super::script::spoiled;
use super::script::{Room, Script, Shelf, signal_at};
use super::seats::{CacheBlock, ENTRY_BYTES};
use super::sparse::{
    Choice, DOT_BYTES, HEADS, INDEX_WORDS, LIST_BYTES, Listed, ListedAttention,
    NANO_CHOSEN_POSITIONS, NANO_INDEX_HEADS, PAIR_PARTS, SeatsSeen, Sought, normed, scored_words,
    turned,
};
use super::step::{
    GatheredRecords, MOST_STEP_ROWS, MOST_STEP_SEATS, RECORDS_BYTES, RoutedLists, SLOTS_BYTES,
    StepDelta, StepGather, StepMix, StepNorm, StepRates, StepRoute, StepStore, embedded, gathered,
    ordered,
};
use super::tables::{CardTables, VisitPlace, table_bytes};
use super::target::{
    EmbeddingRows, ExpertLayer, Forward, RecurrentLayer, SparseLayer, TargetLayer, TokenMixer,
};
use super::unsure::{UnsureDelta, UnsureMix, UnsurePlanes};
use super::{
    GATES, LATENT_WORDS, MOST_EXPERTS, NANO, PAIR_CARDS, PAIR_WORDS, QUERY_WORDS, STREAM_WORDS,
    WINDOW, refused,
};
use crate::kernels::program::{Dispatch, MAX_DISPATCHES};
use crate::kernels::schedule::{CHAIN_ROWS, chain_ids_dispatch};
use std::collections::VecDeque;
use std::io;
use std::ops::Range;
use tenta_execution_artifact::NEMOCHONK_EXPERTS;

/// The codes of a coded step.
const WIDTH: CodeWidth = CodeWidth::Int16;
/// From this many rows, send the expert input tiles made beside the route. Below it, sending
/// the rows and making the same tiles on each card after its gather keeps the short schedule.
pub(super) const SHARED_LATENT_ROWS: usize = 48;
/// The most rows the visits also leave in the second card's memory. Their waves store a few bytes at a time there, so more
/// rows the second card reads from the first one's and makes the tiles itself.
const SENT_ROWS: usize = 8;
/// The first card's part of the units between the two matrices of a parted pair, in sixteenths. The second card starts later and
/// answers over the link, so it has fewer.
const FIRST_SIXTEENTHS: usize = 9;
const fn first_units(units: usize) -> usize {
    units / 16 * FIRST_SIXTEENTHS
}
/// Token tiles of a coded step's rows.
const TILES: usize = MOST_STEP_ROWS.div_ceil(TILE_ROWS);
/// FP32 activations of an exact step: ten experts and the shared pair. A dense pair uses the same words alone.
const HIDDEN: usize = (GATES + 1) * PAIR_WORDS;
const _: () = assert!(NANO.feed_forward <= HIDDEN);
/// The matrices of a row's list of experts: ten ups, then ten downs.
const LISTED: usize = 2 * GATES;
/// The bytes of a cache line, and so from the fault word of one row's route to the next one's.
pub(super) const FAULT_LINE: usize = 64;
/// How many rows apart two routes write to no common line, wherever the plane of the ten words a row starts.
const ROUTES_APART: usize = (GATES * 4 - 4 + FAULT_LINE).div_ceil(GATES * 4);
/// The most rows of an exact step.
pub(super) const EXACT_ROWS: usize = MOST_STEP_SEATS;
/// Which of a recurrent layer's projections has the strengths.
const STRENGTHS: usize = 3;
/// The products of one script, each as often as it takes to hold its rows, and the bytes of its records. The FP32 tiles lie
/// behind them ([`StepProducts::sheet`]).
const PARTS: usize = 1024 * MOST_STEP_ROWS.div_ceil(WIDTH.record_rows());
const PART_BYTES: usize = PARTS * PART_WORDS * 4;
/// The FP32 tiles of a script whose BF16 matrices take so many token tiles each: at most sixteen runs of matrices a layer, and
/// the readout.
const fn whole_tiles(tiles: usize) -> usize {
    let most = (16 * NANO.layers + 1) * tiles;
    if most > TILE_LIMIT { most } else { TILE_LIMIT }
}
/// The scripts whose records a card keeps.
pub(super) const SCRIPTS: usize = 16;

/// The steps that may be on the cards at once, each with [`RoundPlanes`] and signals of its own. The other planes are shared:
/// a card runs one step behind the other, and the first card's streams end one only behind all that is done for it.
pub(super) const BANKS: usize = 2;

/// How the steps of a load multiply.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum StepProducts {
    /// Every matrix in FP32, a row at a time.
    Exact,
    /// Every matrix in FP32, for up to so many rows at once. Each row has the bits of an exact step of its own.
    Several { rows: usize },
    /// Every matrix that has a program over 16-bit codes reads its rows so.
    Codes,
    /// The same, and the matrices stored in BF16 are multiplied in FP32, with the bits of an exact step.
    Mixed,
}

impl StepProducts {
    /// Those of the exact steps of a load with so many seats: a row for each of them, [`EXACT_ROWS`] at the most.
    pub(super) fn exact(seats: usize) -> Self {
        match seats.min(EXACT_ROWS) {
            0 | 1 => Self::Exact,
            rows => Self::Several { rows },
        }
    }
    /// Whether some products read codes.
    pub(super) const fn coded(self) -> bool {
        matches!(self, Self::Codes | Self::Mixed)
    }
    /// The most rows of a step.
    pub(super) const fn rows(self) -> usize {
        match self {
            Self::Exact => 1,
            Self::Several { rows } => rows,
            Self::Codes | Self::Mixed => MOST_STEP_ROWS,
        }
    }
    /// The bytes of the records of the products over codes in one script.
    const fn part_bytes(self) -> usize {
        match self {
            Self::Several { .. } => 0,
            _ => PART_BYTES,
        }
    }
    /// The FP32 tiles of one script.
    const fn sheet(self) -> usize {
        match self {
            Self::Several { rows } => whole_tiles(rows.div_ceil(TILE_ROWS)),
            Self::Mixed => whole_tiles(TILES),
            Self::Exact | Self::Codes => TILE_LIMIT,
        }
    }
    /// The bytes of the records of one script.
    const fn script_bytes(self) -> usize {
        self.part_bytes() + self.sheet() * TILE_RECORD * 4
    }
}

/// What the packets of a step follow from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct StepForm {
    /// Which of the [`BANKS`] it takes.
    pub(super) bank: usize,
    pub(super) rows: usize,
    /// The positions that the scores of a row have room for ([`ChoiceRows::seen_by`]), where a row sees more of them than it
    /// attends to. Then the second card lists those of every row.
    pub(super) chosen: Option<usize>,
    /// Whether the products read codes.
    pub(super) coded: bool,
    /// Whether both halves of the vocabulary are read on their own cards.
    pub(super) peaks: bool,
    /// Where its rows wait among those of [`UnsurePlanes`], if they may be taken back.
    pub(super) unsure: Option<usize>,
}

/// The queues of a card in a step: the streams with the attention and the pairs, and the experts.
pub(super) const QUEUES: usize = 2;

/// What a queue waits for inside a step. Each layer has a signal for each, and so has the readout.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum StepEvent {
    /// The second card may read the rows of the heads. Behind the layers, those of its half of the readout.
    Read,
    /// The queue of the experts has the scores of a layer's experts and what they read.
    Scored,
    /// The second card may read the queries and the cache rows of a sparse layer.
    Queried,
    /// The first card has the lists of its chosen positions.
    Chosen,
    /// The first card has what the second one leaves of an attention, or its half of the readout.
    Headed,
    /// The second card has the experts of the rows and what they read.
    Routed,
    /// The first card has the rows of the second one's experts.
    Picked,
    /// The streams may take the widened rows of the experts.
    Widened,
    /// The second card may read the rows of the shared pair, or of a parted dense one.
    Shared,
    /// The first card has the rows the second one leaves of that pair.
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
pub(super) const SIGNALS: usize = (NANO.layers + 1) * StepEvent::COUNT;

/// What each card holds of a step. What a later step reads lies in the buffer of the steps, and the rest in the card's
/// scratch: see [`Room`].
#[derive(Clone, Copy, Debug)]
pub(super) struct OwnRows {
    /// The rows a branch reads: on the first card where the visits leave them, on the second one its copy.
    row: u64,
    /// The same as token tiles.
    tiles: u64,
    latent: u64,
    /// The token tiles of the experts' rows, and their records.
    gathered: u64,
    records: GatheredRecords,
    /// Which neurons of the experts are live.
    neurons: u64,
    /// The activations of the experts, and those of the shared or of a dense pair.
    hidden: u64,
    pair: u64,
    /// The matrices of the experts of each row of an exact step, as the route names them.
    listed: u64,
    /// The [`HeadPlanes`] of the card's heads, and the token tiles of their normed rows.
    heads: u64,
    normed: u64,
    /// Turned queries of the attention.
    queries: u64,
    /// The card's positions each row attends to, and how many they are.
    lists: u64,
    dots: u64,
    runs: u64,
    powers: u64,
    /// Where a card stores the codes of a position that is another one's.
    pub(super) scrap: u64,
    /// The records of [`SCRIPTS`] scripts.
    scripts: u64,
}

impl OwnRows {
    /// The list of a row of an exact step.
    const fn listed(&self, row: usize) -> u64 {
        self.listed + (row * LISTED * LISTED_BYTES) as u64
    }
}

/// What the host says of the rows of one step, on each card.
#[derive(Clone, Copy, Debug)]
pub(super) struct RoundPlanes {
    /// Parameters and global peaks, only used for unrestricted draws.
    pub(super) sampling: u64,
    /// The entry of each row.
    pub(super) entries: u64,
    /// How many of the card's positions each row attends to.
    pub(super) counts: u64,
    /// How many positions each row sees, where the card chooses among them.
    pub(super) visible: u64,
    /// On the first card, the token of each row, and the row of the step before it whose pick is that token.
    pub(super) ids: u64,
    pub(super) sources: u64,
}

/// What the first card holds beside them.
#[derive(Clone, Copy, Debug)]
pub(super) struct NearRows {
    streams: u64,
    /// The rows the router and the experts read.
    shortcut: u64,
    shortcut_tiles: u64,
    /// What a branch adds to the streams. A step starts with its embeddings there.
    pub(super) update: u64,
    /// The second card's part of it.
    second: u64,
    /// The widened rows of the experts, which are added beside the shared ones.
    wide: u64,
    scores: u64,
    /// The rows of all experts, and for each row the numbers of its ten, their places among those rows, their weights and
    /// their normalized sum. The gates are the places of an exact step.
    picks: u64,
    numbers: u64,
    places: u64,
    gates: u64,
    weights: u64,
    reduced: u64,
    /// Its token tiles.
    reduced_tiles: u64,
    /// The first products of a sparse layer: the queries, and the keys, the values and the index rows of the positions.
    queries: u64,
    stored: [u64; 3],
    /// The normed rows the index is asked with, and its queries.
    asking: u64,
    asking_tiles: u64,
    asked: u64,
    /// What each card leaves of the attention, and the heads of both.
    sums: [ExpertSums; PAIR_CARDS],
    attended: u64,
    attended_tiles: u64,
    /// The vocabulary rows, and what the workgroups that pick from one share.
    pub(super) logits: u64,
    pub(super) shares: u64,
}

/// What the second card holds beside them for the choice of positions, where the seat's window asks for one.
#[derive(Clone, Copy, Debug)]
pub(super) struct ChoiceRows {
    /// The queries of the index, turned or as codes, and the weights of its heads.
    queries: u64,
    weights: u64,
    /// The factors of the dots with codes.
    factors: u64,
    scores: u64,
    /// The room of the scores of a row that sees the whole window, in positions.
    longest: usize,
}

/// Rows whose scores of the longest window a card has room for. More rows of so long seats are chosen for in turn, and more of
/// shorter ones at once.
const CHOSEN_ROWS: usize = 16;
/// The bytes of that room. As for a block, it does not follow the window.
pub(super) const CHOICE_BYTES: usize = CHOSEN_ROWS * scored_words(index_room(WINDOW)) * 4;

/// How many of `most` rows with scores of `stride` positions each are chosen for at once.
pub(super) fn chosen_at_once(stride: usize, most: usize) -> usize {
    let rows = CHOICE_BYTES / (scored_words(stride) * 4);
    #[cfg(test)]
    let rows = rows.min(spoiled::rows());
    if rows < most { rows } else { most }
}

impl ChoiceRows {
    /// The positions that the scores of a row have room for in a step whose longest seat sees `visible`: one of few sizes, so
    /// that the packets of a step last while its seats grow. Where scores lie does not change them.
    pub(super) fn seen_by(&self, visible: usize) -> usize {
        index_room(visible.next_power_of_two()).min(self.longest)
    }

    const fn sought(&self, coded: bool) -> Sought {
        if coded {
            Sought::Codes {
                codes: self.queries,
                factors: self.factors,
            }
        } else {
            Sought::Rows {
                queries: self.queries,
                weights: self.weights,
            }
        }
    }
}

/// The planes of one card over its buffer.
#[derive(Clone, Copy, Debug)]
pub(super) struct StepPlanes {
    /// The selection results and received masses, behind the local scores.
    pub(super) sampling: u64,
    /// The rows they have room for.
    pub(super) capacity: usize,
    products: StepProducts,
    pub(super) own: OwnRows,
    /// Those of the first card. Another card's name no place.
    pub(super) near: NearRows,
    pub(super) choice: Option<ChoiceRows>,
    pub(super) rounds: [RoundPlanes; BANKS],
    /// Where the card's [`CardTables`] may lie: their first address, and their bytes.
    tables: (u64, usize),
    pub(super) bytes: Room,
}

impl StepPlanes {
    /// Where the card's [`CardTables`] may lie.
    pub(super) const fn tables(&self) -> Range<u64> {
        let (start, bytes) = self.tables;
        start..start + bytes as u64
    }
    /// The planes of the card `rank` of so many over the buffer of the steps and its scratch, for seats of up to `window`
    /// positions and steps of such `products`.
    pub(super) fn at(
        base: Room,
        (rank, cards): (usize, usize),
        heads: &Range<usize>,
        window: usize,
        products: StepProducts,
    ) -> Self {
        let coded = products.coded();
        let (mut kept, mut scratch) = (Shelf(base.kept), Shelf(base.scratch));
        let capacity = products.rows();
        let rows = |words: usize| capacity * words * 4;
        // Only a coded step has tiles.
        let tiles = |columns: usize, tiles: usize| {
            if coded {
                tiles * WIDTH.tile_bytes(columns)
            } else {
                0
            }
        };
        let only = |bytes: usize| if coded { bytes } else { 0 };
        let chooses = rank > 0 && rank + 1 == cards && window > NANO_CHOSEN_POSITIONS;
        // In front, where every user of the scratch has the heads, lies what the queue of the streams writes behind a choice
        // of positions, and reads before the next one. So the scores of the choice lie in the same place.
        let mut take = |count: usize| if count > 0 { scratch.take(count) } else { 0 };
        let heads = take(HeadPlanes::over(heads, capacity).words() * 4);
        let normed = take(tiles(DELTA_WORDS, TILES));
        // The larger part of a pair's units, the widest of a dense one. A pair in FP32 is not parted: the first card has the
        // dense ones and the second one the shared ones.
        let whole = match (products, rank) {
            (StepProducts::Mixed | StepProducts::Several { .. }, 0) => rows(NANO.feed_forward),
            (StepProducts::Mixed | StepProducts::Several { .. }, _) => rows(PAIR_WORDS),
            _ => 0,
        };
        let pair = take(tiles(first_units(NANO.feed_forward), TILES).max(whole));
        let dots = take(capacity * DOT_BYTES);
        let runs = take(rows(
            ListedAttention::parts(NANO_CHOSEN_POSITIONS) * QUERY_WORDS,
        ));
        // Every user of the scratch reads the ones in front of the heads, and nobody writes them.
        let mut again = Shelf(base.scratch);
        again.take(ONES * 4);
        let shared = again.0;
        if chooses {
            again.take(CHOICE_BYTES);
            scratch.0 = scratch.0.max(again.0);
        }
        // Behind them what the other queue writes beside them, and what both read.
        let mut bytes = |count: usize| if count > 0 { scratch.take(count) } else { 0 };
        // What a later step reads.
        let mut keep = |count: usize| if count > 0 { kept.take(count) } else { 0 };
        let near = |bytes: usize| if rank == 0 { bytes } else { 0 };
        let (_, expert_tiles) = gathered(MOST_STEP_ROWS, MOST_EXPERTS);
        let latent = bytes(rows(LATENT_WORDS));
        let gathered = bytes(tiles(LATENT_WORDS, expert_tiles));
        let records = GatheredRecords {
            ups: bytes(only(RECORDS_BYTES)),
            downs: bytes(only(RECORDS_BYTES)),
            slots: bytes(only(SLOTS_BYTES)),
        };
        let neurons = bytes(only(list_bytes(expert_tiles)));
        let each = match products {
            StepProducts::Several { .. } => rows(GATES * PAIR_WORDS),
            _ => HIDDEN * 4,
        };
        let hidden = bytes(tiles(PAIR_WORDS, expert_tiles).max(each));
        // The lists of the lone row of a step over codes stay beside it.
        let exact = if coded { 1 } else { capacity };
        let queries = bytes(rows(QUERY_WORDS));
        let scrap = bytes(CacheBlock::SCRAP_BYTES);
        let rounds = [0; BANKS].map(|_| RoundPlanes {
            entries: keep(capacity * ENTRY_BYTES),
            sampling: keep(capacity * super::sample::PARAM_BYTES),
            counts: keep(rows(1)),
            visible: keep(if chooses { rows(1) } else { 0 }),
            // The program that takes the picks over has a thread for each row there may be.
            ids: keep(near(CHAIN_ROWS * 4)),
            sources: keep(near(CHAIN_ROWS * 4)),
        });
        let mut sums = || ExpertSums {
            values: bytes(near(capacity * ExpertSums::ROW_BYTES)),
            marks: bytes(near(capacity * ExpertSums::MARK_BYTES)),
        };
        let sums = [sums(), sums()];
        let near = NearRows {
            streams: bytes(near(stream_bytes(capacity))),
            shortcut: bytes(near(rows(STREAM_WORDS))),
            shortcut_tiles: bytes(near(tiles(STREAM_WORDS, TILES))),
            update: bytes(near(rows(STREAM_WORDS))),
            second: bytes(near(rows(STREAM_WORDS))),
            wide: bytes(near(rows(STREAM_WORDS))),
            scores: bytes(near(rows(NEMOCHONK_EXPERTS))),
            picks: bytes(near(rows(GATES * LATENT_WORDS))),
            numbers: bytes(near(rows(GATES))),
            places: bytes(near(rows(GATES))),
            gates: keep(near(exact * GATES * 4)),
            weights: bytes(near(rows(GATES))),
            reduced: bytes(near(rows(LATENT_WORDS))),
            reduced_tiles: bytes(near(tiles(LATENT_WORDS, TILES))),
            queries: bytes(near(rows(QUERY_WORDS))),
            stored: POSITION_WORDS.map(|words| bytes(near(rows(words)))),
            asking: bytes(near(rows(STREAM_WORDS))),
            asking_tiles: bytes(near(tiles(STREAM_WORDS, TILES))),
            asked: bytes(near(rows(INDEX_WORDS))),
            sums,
            attended: bytes(near(rows(QUERY_WORDS))),
            attended_tiles: bytes(near(tiles(QUERY_WORDS, TILES))),
            logits: shared,
            shares: keep(near(capacity * pick::ROW_BYTES)),
        };
        let choice = chooses.then(|| ChoiceRows {
            queries: bytes(rows(INDEX_WORDS)),
            weights: bytes(rows(NANO_INDEX_HEADS)),
            factors: bytes(only((capacity + Sought::BEHIND) * NANO_INDEX_HEADS * 4)),
            scores: shared,
            longest: index_room(window),
        });
        // The vocabulary rows come behind the last layer. So they lie over all but the rows they are made from and what the
        // host asks of those.
        // The second card of a coded step can keep its own half in the same way. Both readouts
        // follow the joins of the experts and the final visit. The constant ones stay in front.
        let sampling = if rank == 0 || coded {
            let mut again = Shelf(shared);
            again.take(rows(if rank == 0 {
                NANO.vocabulary
            } else {
                pick::HALF
            }));
            let sampling = again.take(super::sample::room(capacity, cards));
            scratch.0 = scratch.0.max(again.0);
            sampling
        } else {
            0
        };
        let own = OwnRows {
            heads,
            normed,
            row: scratch.take(rows(STREAM_WORDS)),
            tiles: if coded {
                scratch.take(tiles(STREAM_WORDS, TILES))
            } else {
                0
            },
            latent,
            gathered,
            records,
            neurons,
            hidden,
            pair,
            listed: keep(exact * LISTED * LISTED_BYTES),
            queries,
            lists: keep(capacity * LIST_BYTES),
            dots,
            runs,
            powers: keep(size_of_val(&POWERS)),
            scrap,
            scripts: keep(SCRIPTS * products.script_bytes()),
        };
        let tables = table_bytes(rank, cards);
        let start = keep(tables);
        Self {
            capacity,
            products,
            sampling,
            own,
            near,
            choice,
            rounds,
            tables: (start, tables),
            bytes: Room {
                kept: kept.0 - base.kept,
                scratch: scratch.0 - base.scratch,
            },
        }
    }
    /// On the first card, the normed row that row `row` of a step has left once its vocabulary row is there.
    pub(super) const fn hidden(&self, row: usize) -> u64 {
        past(self.own.row, row * STREAM_WORDS)
    }
    /// Where the records of a script lie, by its number among [`SCRIPTS`].
    const fn script(&self, slot: usize) -> u64 {
        self.own.scripts + (slot * self.products.script_bytes()) as u64
    }
}

fn little<const N: usize>(words: impl Iterator<Item = [u8; N]>) -> Vec<u8> {
    words.flatten().collect()
}

/// What a card's own planes hold before the first step and what no step writes.
pub(super) fn constants(planes: &StepPlanes) -> Vec<(u64, Vec<u8>)> {
    let own = &planes.own;
    let exact = if planes.products.coded() {
        1
    } else {
        planes.capacity
    };
    let mut all = vec![
        (
            own.powers,
            little(POWERS.iter().map(|word| word.to_le_bytes())),
        ),
        // An up reads the latent row, a down the activations of its gate. The route writes the matrices.
        (
            own.listed,
            little((0..exact * LISTED).flat_map(|place| {
                let (row, place) = (place / LISTED, place % LISTED);
                let input = match place.checked_sub(GATES) {
                    None => past(own.latent, row * LATENT_WORDS),
                    Some(gate) => past(own.hidden, (row * GATES + gate) * PAIR_WORDS),
                };
                [0u64.to_le_bytes(), input.to_le_bytes()]
            })),
        ),
        // Whatever a step that breaks off leaves of the lists, each names stored positions.
        (own.lists, vec![0; planes.capacity * LIST_BYTES]),
    ];
    if planes.near.gates != 0 {
        let gates = (0..(exact * GATES) as u32).map(u32::to_le_bytes);
        all.push((planes.near.gates, little(gates)));
    }
    all
}

/// Where the cards leave what the host reads of a step, by address.
#[derive(Clone, Copy, Debug)]
pub(super) struct StepHost {
    /// A word a row, not zero once a value of it is no number.
    pub(super) fault: u64,
    /// The same of the routes of an exact step of several rows, where a target has such steps: a word a row, each in a cache line of
    /// its own ([`FAULT_LINE`]), as rows that are routed beside each other may not write to one line.
    pub(super) routed: Option<u64>,
    /// The step's page of the picks, and that of the step before it.
    pub(super) page: u64,
    pub(super) before: u64,
}

/// Everything the packets of a step are made from.
pub(super) struct StepBench<'a> {
    pub(super) layers: &'a [TargetLayer],
    pub(super) tables: &'a CardTables,
    pub(super) embedding: &'a EmbeddingRows,
    /// Each card's rows of the output matrix, in the order of the vocabulary.
    pub(super) readout: &'a [ProductMatrix],
    pub(super) planes: &'a [StepPlanes],
    pub(super) heads: &'a [Range<usize>],
    /// Each card's planes for rows that may be taken back, where it has them.
    pub(super) unsure: &'a [UnsurePlanes],
    pub(super) host: StepHost,
    /// The first of the [`SIGNALS`].
    pub(super) signals: u64,
    /// The number of the script among [`SCRIPTS`].
    pub(super) slot: usize,
    pub(super) kind: StepForm,
}

/// One card's scripts, one a queue, and what its card has to hold before they run, by address.
pub(super) struct WrittenStep {
    pub(super) scripts: [Script; QUEUES],
    pub(super) records: [(u64, Vec<u8>); 2],
}

/// A card's scripts under way.
struct Desk {
    script: Script,
    /// The one of the experts.
    aside: Script,
    parts: ProductParts,
    sheet: Sheet,
    at: [u64; 2],
    /// The bytes of its records: those over codes, and all of them.
    room: [usize; 2],
}

impl Desk {
    fn at(planes: &StepPlanes, slot: usize) -> Self {
        let parts = planes.script(slot);
        let sheet = parts + planes.products.part_bytes() as u64;
        Self {
            script: Script::default(),
            aside: Script::default(),
            parts: ProductParts::at(parts, PARTS, WIDTH),
            sheet: Sheet::within(sheet, planes.products.sheet()),
            at: [parts, sheet],
            room: [planes.products.part_bytes(), planes.products.script_bytes()],
        }
    }
    fn written(self) -> io::Result<WrittenStep> {
        let [parts, sheet] = [self.parts.bytes(), self.sheet.bytes()];
        let [coded, room] = self.room;
        if parts.len() > coded || coded + sheet.len() > room {
            return Err(refused("a step of too many products"));
        }
        let scripts = [self.script, self.aside];
        if scripts
            .iter()
            .any(|script| script.plan.len() > MAX_DISPATCHES)
        {
            return Err(refused("a launch of too many packets"));
        }
        let [first, second] = self.at;
        Ok(WrittenStep {
            scripts,
            records: [(first, parts), (second, sheet)],
        })
    }
}

/// Who reads the rows a visit leaves.
#[derive(Clone, Copy, Debug)]
enum Reader {
    /// The attention of a layer, or behind the last one the readout.
    Attention(usize),
    /// The pair of a dense layer.
    Dense(usize),
    /// The shared pair of a routed layer.
    Shared(usize),
}

/// What of a step's branches the visit behind one adds to the first card's row: the second card's, and the widened experts.
#[derive(Clone, Copy, Debug, Default)]
struct Beside {
    second: Option<u64>,
    third: Option<u64>,
}

/// What a product reads: FP32 rows, and the token tiles a coded step has made of them.
#[derive(Clone, Copy, Debug)]
struct Fed {
    rows: u64,
    tiles: u64,
}

/// Rows of so many words behind each other.
const fn close(first: u64, stride: usize) -> Lines {
    Lines { first, stride }
}

impl StepBench<'_> {
    fn signal(&self, layer: usize, event: StepEvent) -> u64 {
        signal_at(self.signals, event.slot(layer))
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
    fn round(&self, rank: usize) -> &RoundPlanes {
        &self.planes[rank].rounds[self.kind.bank]
    }
    const fn rows(&self) -> usize {
        self.kind.rows
    }
    /// Whether the cards share the products of a pair, each over its part of the units between the two. The parts of a sum in
    /// FP32 are not the sum, so a pair in FP32 stays whole.
    fn parted(&self, pairs: &[ProductPair]) -> bool {
        let pair = pairs.first();
        pair.is_some_and(|pair| self.codes(&pair.up) && self.codes(&pair.down))
    }
    /// The same of a recurrent layer's output matrix, of which each card has the columns of its heads.
    fn parts_heads(&self, layer: &RecurrentLayer) -> bool {
        { layer.outputs.first() }.is_some_and(|output| self.codes(output))
    }
    fn shape(&self, rank: usize) -> CacheBlock {
        CacheBlock::of(rank, self.planes.len())
    }

    /// The scripts of each card.
    pub(super) fn scripts(&self) -> io::Result<Vec<WrittenStep>> {
        let cards = self.planes.len();
        let layers = self.layers.len();
        let most = match self.planes.first().map(|planes| planes.products) {
            Some(products) if products.coded() == self.kind.coded => products.rows(),
            // Planes over codes have room for an exact row, and the others for no code.
            _ => usize::from(!self.kind.coded),
        };
        if !(1..=PAIR_CARDS).contains(&cards)
            || self.heads.len() != cards
            || !(1..=NANO.layers).contains(&layers)
            || self.tables.layers.len() != layers
            || self.slot >= SCRIPTS
        {
            return Err(refused("a step over other cards or layers"));
        }
        let alone = !self.kind.coded && self.rows() == 1;
        if !(1..=most).contains(&self.rows()) || (!alone && cards != PAIR_CARDS) {
            return Err(refused(
                "a step of no or too many rows, or of several or over codes off a pair of cards",
            ));
        }
        if self.kind.unsure.is_some() && self.unsure.len() != cards {
            return Err(refused("rows that may be taken back, and no room for them"));
        }
        let rows = self.readout.iter().map(|matrix| matrix.rows).sum::<usize>();
        let placed = self.readout.iter().enumerate();
        if rows != NANO.vocabulary || !{ placed }.all(|(rank, matrix)| matrix.rank == rank) {
            return Err(refused("a readout of another vocabulary"));
        }
        if self.kind.peaks && !(self.kind.coded && pick::halved(self.readout)) {
            return Err(refused("a local scan requires two equal coded readouts"));
        }
        let mut scripts = vec![self.first_card()?];
        if cards > 1 {
            scripts.push(self.second_card()?);
        }
        Ok(scripts)
    }

    /// Whether the step reads codes for a matrix, and not FP32 rows.
    fn codes(&self, matrix: &ProductMatrix) -> bool {
        self.kind.coded && WIDTH.programs(matrix.storage.code).is_some()
    }

    /// Runs of one matrix over the rows of the step, in FP32.
    fn exact(
        &self,
        desk: &mut Desk,
        runs: &[ProductMatrix],
        from: Lines,
        to: Lines,
    ) -> io::Result<Option<Dispatch>> {
        self.whole(desk, runs, (from, to), false)
    }
    /// [`Self::exact`], or the activations of the sums.
    fn whole(
        &self,
        desk: &mut Desk,
        runs: &[ProductMatrix],
        (from, to): (Lines, Lines),
        activated: bool,
    ) -> io::Result<Option<Dispatch>> {
        if self.rows() == 1 {
            return lone_runs(runs, from.first, to.first, activated).map(Some);
        }
        over_rows(&mut desk.sheet, runs, self.rows(), from, to, activated)
    }
    /// Runs of one matrix over the rows of the step, from their token tiles where the step has them and the matrix unit
    /// takes the type.
    fn product(
        &self,
        desk: &mut Desk,
        runs: &[ProductMatrix],
        fed: Fed,
        to: Lines,
    ) -> io::Result<Option<Dispatch>> {
        let first = runs.first();
        let first = first.ok_or_else(|| refused("a product of no matrix"))?;
        if self.codes(first) {
            return desk.parts.over(runs, fed.tiles, self.rows(), to);
        }
        self.exact(desk, runs, close(fed.rows, first.columns), to)
    }
    /// Rows of `columns` as token tiles, in a coded step.
    fn coded(&self, from: u64, columns: usize, to: u64) -> io::Result<Option<Dispatch>> {
        let rows = SourceRows {
            address: from,
            stride: columns,
            list: None,
            slots: self.rows(),
        };
        let tiles = super::matrix::TokenTiles {
            address: to,
            columns,
            width: WIDTH,
        };
        let coded = || quantized(&rows, tiles);
        self.kind.coded.then(coded).transpose()
    }
    /// An up and a down projection, or the card's part of the units between them.
    fn pair(
        &self,
        desk: &mut Desk,
        rank: usize,
        pairs: &[ProductPair],
    ) -> io::Result<[Option<Dispatch>; 2]> {
        let pair = pairs.get(rank);
        let pair = *pair.ok_or_else(|| refused("a card without its pair"))?;
        if pair.up.rank != rank || pair.up.rows > NANO.feed_forward {
            return Err(refused("a pair on another card, or past its activations"));
        }
        let parted = self.parted(pairs);
        let to = close(self.part(rank, parted), pair.down.rows);
        let own = self.own(rank);
        if parted {
            let first = first_units(pair.up.rows);
            let units = [0..first, first..pair.up.rows];
            let ProductPair { up, down } = pair.of_units(units[rank].clone())?;
            return Ok([
                desk.parts.activated(up, own.tiles, self.rows(), own.pair)?,
                desk.parts.over(&[down], own.pair, self.rows(), to)?,
            ]);
        }
        let several = matches!(self.planes[rank].products, StepProducts::Several { .. });
        if self.kind.coded || several {
            let middle = close(own.pair, pair.up.rows);
            let from = close(own.row, pair.up.columns);
            return Ok([
                self.whole(desk, &[pair.up], (from, middle), true)?,
                self.whole(desk, &[pair.down], (middle, to), false)?,
            ]);
        }
        // The experts of the row may run beside them.
        let place = if pair.up.rows > PAIR_WORDS {
            0
        } else {
            GATES * PAIR_WORDS
        };
        let middle = past(own.hidden, place);
        Ok([
            Some(lone_runs(&[pair.up], own.row, middle, true)?),
            Some(lone_runs(&[pair.down], middle, to.first, false)?),
        ])
    }

    /// Where a card leaves an update, or its part of a `parted` one.
    fn part(&self, rank: usize, parted: bool) -> u64 {
        let near = self.near();
        if rank > 0 && parted {
            near.second
        } else {
            near.update
        }
    }

    /// The pairs of the second branch of a layer: a dense one's, or the shared ones.
    fn pairs(&self, id: usize) -> &[ProductPair] {
        match self.layers.get(id).map(|layer| &layer.forward) {
            Some(Forward::Dense(pairs)) => pairs,
            Some(Forward::Routed(layer)) => &layer.shared,
            _ => &[],
        }
    }

    /// What a visit leaves of the rows it read beside them, by who reads them: token tiles for each card whose products read
    /// codes, and the FP32 rows for the second card. The heads always read those.
    fn copies(&self, reader: Reader) -> ReadCopies {
        let paired = self.paired();
        let codes = |matrices: &[ProductMatrix]| matrices.iter().any(|own| self.codes(own));
        let ([near, far], heads, coded) = match reader {
            Reader::Attention(id) => match self.layers.get(id).map(|layer| &layer.attention) {
                Some(TokenMixer::Recurrent(layer)) => {
                    let inputs = layer.homes.iter().flat_map(|home| &home.inputs);
                    let coded = { inputs.enumerate() }
                        .any(|(at, runs)| at % HEAD_BANDS.len() != STRENGTHS && codes(runs));
                    ([true, layer.homes.len() > 1], true, coded)
                }
                Some(TokenMixer::Sparse(layer)) => ([true, false], false, codes(&layer.inputs)),
                None => {
                    let shared = self.readout.len() > 1;
                    ([true, shared], false, codes(self.readout))
                }
            },
            Reader::Dense(id) => {
                let parted = self.parted(self.pairs(id));
                ([true, parted], false, parted)
            }
            Reader::Shared(id) => {
                let parted = self.parted(self.pairs(id));
                ([!paired || parted, paired], false, parted)
            }
        };
        // The way into the experts' width reads the shortcut's row, which the visit in front of the attention leaves.
        let narrow = match reader {
            Reader::Attention(id) => match self.layers.get(id).map(|layer| &layer.forward) {
                Some(Forward::Routed(layer)) => self.codes(&layer.inputs[1]),
                _ => self.kind.coded,
            },
            _ => self.kind.coded,
        };
        let far = far && self.sent();
        let place = |asked: bool, rank: usize, of: fn(&OwnRows) -> u64| {
            if asked { of(self.own(rank)) } else { 0 }
        };
        ReadCopies {
            tiles: [
                place(near && coded, 0, |own| own.tiles),
                place(far && coded, 1, |own| own.tiles),
            ],
            row: place(far && (heads || !coded), 1, |own| own.row),
            shortcut: if narrow {
                self.near().shortcut_tiles
            } else {
                0
            },
        }
    }
    /// Whether the visits leave the second card what it reads of the streams. Past so many rows it fetches them.
    const fn sent(&self) -> bool {
        self.rows() <= SENT_ROWS
    }

    /// The visit in front of the first branch.
    fn start(&self, place: VisitPlace) -> io::Result<Dispatch> {
        self.visit(place, Change::Start, 0, Reader::Attention(0))
    }
    /// The visit behind a branch.
    fn behind(&self, place: VisitPlace, beside: Beside, reader: Reader) -> io::Result<Dispatch> {
        let Beside { second, third } = beside;
        let change = Change::Update { second };
        self.visit(place, change, third.unwrap_or(0), reader)
    }
    fn visit(
        &self,
        place: VisitPlace,
        change: Change,
        third: u64,
        reader: Reader,
    ) -> io::Result<Dispatch> {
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
            fault: self.host.fault,
            rows: self.rows(),
        }
        .stepped(self.copies(reader), third)
    }

    /// The packet that lists the positions of each row's seat on a card in their order, where no row's are chosen.
    fn in_order(&self, rank: usize) -> io::Result<Option<Dispatch>> {
        let (own, entries) = (self.own(rank), self.round(rank).entries);
        let list = || ordered(entries, own.lists, self.shape(rank), self.rows());
        (self.kind.chosen.is_none()).then(list).transpose()
    }

    fn first_card(&self) -> io::Result<WrittenStep> {
        let mut desk = Desk::at(&self.planes[0], self.slot);
        let near = self.near();
        let mut visits = self.tables.visits.iter().take(1).flatten().copied();
        let mut next = || visits.next().ok_or_else(|| refused("a branch of no visit"));
        let mut order = self.in_order(0)?;
        let (round, rows) = (self.round(0), self.rows());
        #[cfg(test)]
        desk.script.stage(spoiled::over(0, self.shared(0))?);
        desk.script.stage([chain_ids_dispatch(
            round.ids,
            round.sources,
            self.host.before,
            self.host.page,
            rows,
            rows,
            NANO.vocabulary,
        )]);
        // Without a program for the stored type the host has written the embeddings.
        if let Some(program) = self.embedding.program {
            let table = (self.embedding.address, self.embedding.stride);
            let embedding = embedded(program, round.ids, table, near.update, rows)?;
            desk.script
                .stage([embedding].into_iter().chain(order.take()));
        }
        let start = self.start(next()?)?;
        desk.script.stage([start].into_iter().chain(order));
        for (id, layer) in self.layers.iter().enumerate() {
            let routed = match &layer.forward {
                Forward::Routed(layer) => Some(layer.as_ref()),
                _ => None,
            };
            let far = match &layer.attention {
                TokenMixer::Recurrent(layer) => layer.homes.len() > 1,
                TokenMixer::Sparse(_) => false,
            };
            if far {
                desk.script.step_post(self.signal(id, StepEvent::Read))?;
            }
            if let Some(layer) = routed {
                let choosing = self.choosing(&mut desk, layer)?;
                desk.script.stage(choosing);
                desk.script.step_post(self.signal(id, StepEvent::Scored))?;
                self.first_experts(&mut desk, id, layer)?;
            }
            match &layer.attention {
                TokenMixer::Recurrent(layer) => self.recurrent(&mut desk, id, layer)?,
                TokenMixer::Sparse(layer) => self.sparse(&mut desk, id, layer)?,
            }
            let behind = Reader::Attention(id + 1);
            let reader = match &layer.forward {
                Forward::None => behind,
                Forward::Dense(_) => Reader::Dense(id),
                Forward::Routed(_) => Reader::Shared(id),
            };
            let parted = match &layer.attention {
                TokenMixer::Recurrent(layer) => self.parts_heads(layer),
                TokenMixer::Sparse(_) => false,
            };
            let beside = Beside {
                second: parted.then_some(near.second),
                third: None,
            };
            desk.script.stage([self.behind(next()?, beside, reader)?]);
            // Behind a layer without a second branch that visit has read the next layer's row.
            let beside = match &layer.forward {
                Forward::None => continue,
                Forward::Dense(pairs) => self.dense(&mut desk, id, pairs)?,
                Forward::Routed(layer) => self.routed(&mut desk, id, layer)?,
            };
            desk.script.stage([self.behind(next()?, beside, behind)?]);
        }
        self.rested(&mut desk.aside, 0)?;
        #[cfg(test)]
        desk.script.stage(spoiled::over(0, self.shared(0))?);
        let shared = self.readout.len() > 1;
        if shared {
            desk.script
                .step_post(self.signal(NANO.layers, StepEvent::Read))?;
        }
        self.read_out(&mut desk, 0)?;
        if shared {
            desk.script
                .wait(self.signal(NANO.layers, StepEvent::Headed))?;
        }
        // What is asked of the rows follows behind the script.
        desk.written()
    }

    /// A card's rows of the readout over the last hidden rows.
    fn read_out(&self, desk: &mut Desk, rank: usize) -> io::Result<()> {
        let matrix = self.readout.get(rank);
        let matrix = *matrix.ok_or_else(|| refused("a card without its readout"))?;
        let first = self.near().logits;
        let second = (self.kind.peaks && rank == 1).then(|| self.planes[rank].near.logits);
        let to = match second {
            Some(there) => close(there, pick::HALF),
            None => {
                let before = self.readout[..rank].iter().map(|matrix| matrix.rows);
                close(past(first, before.sum::<usize>()), NANO.vocabulary)
            }
        };
        let product = self.product(desk, &[matrix], self.fed(rank), to)?;
        desk.script.stage(product);
        if self.kind.peaks {
            let source = second.map_or(pick::PeakSource::Lower, pick::PeakSource::Peer);
            desk.script
                .peak(pick::peaks(self.rows(), first, self.near().shares, source)?);
        }
        Ok(())
    }

    /// The rows of the streams on a card, for either kind of product. The second card has those its products read
    /// ([`Self::copies`], [`Self::received`], [`Self::sourced`]).
    fn fed(&self, rank: usize) -> Fed {
        let own = self.own(rank);
        Fed {
            rows: own.row,
            tiles: own.tiles,
        }
    }

    /// The rows a recurrent layer reads, brought to the second card from the first one's memory, and their token tiles, where the
    /// visit has not left them. Heads whose matrices are all in FP32 have no use for tiles.
    fn received(&self, desk: &mut Desk, home: &RecurrentHome) -> io::Result<()> {
        if self.sent() {
            return Ok(());
        }
        let (own, words) = (self.own(1), self.rows() * STREAM_WORDS);
        desk.script
            .stage([copied_quads(own.row, self.own(0).row, words / 4)?]);
        let mut inputs = home.inputs.iter().enumerate();
        if inputs.any(|(at, runs)| at != STRENGTHS && runs.iter().any(|own| self.codes(own))) {
            desk.script
                .stage(self.coded(own.row, STREAM_WORDS, own.tiles)?);
        }
        Ok(())
    }

    /// What a pair or the readout reads, brought to the second card from the first one's memory, where the visit has not left
    /// it: the rows, or for products over codes (`coded`) their token tiles, which are half the bytes.
    fn sourced(&self, coded: bool) -> io::Result<Option<Dispatch>> {
        if self.sent() {
            return Ok(None);
        }
        if !coded {
            let words = self.rows() * STREAM_WORDS;
            return copied_quads(self.own(1).row, self.own(0).row, words / 4).map(Some);
        }
        let bytes = self.rows().div_ceil(TILE_ROWS) * WIDTH.tile_bytes(STREAM_WORDS);
        copied_quads(self.own(1).tiles, self.own(0).tiles, bytes / 16).map(Some)
    }

    /// The router's scores, and the experts' input rows on the first card.
    fn choosing(&self, desk: &mut Desk, layer: &ExpertLayer) -> io::Result<Vec<Dispatch>> {
        let ([router, narrow], near) = (layer.inputs, self.near());
        let from = close(near.shortcut, STREAM_WORDS);
        let fed = Fed {
            rows: near.shortcut,
            tiles: near.shortcut_tiles,
        };
        let scores = self.exact(desk, &[router], from, close(near.scores, router.rows))?;
        let latent = close(self.own(0).latent, narrow.rows);
        let narrow = self.product(desk, &[narrow], fed, latent)?;
        Ok(scores.into_iter().chain(narrow).collect())
    }

    /// The experts of each row, on the first card for both. The program names the matrices of one row, so each row of an exact
    /// step has a packet. Launches beside each other may lose a cache line that both write, and the ten words of two rows lie in
    /// one, so the packets are in stages of rows that share none.
    fn route(&self, id: usize) -> io::Result<Vec<Vec<Dispatch>>> {
        let (near, tables) = (self.near(), &self.tables.layers[id]);
        let route = StepRoute {
            scores: near.scores,
            corrections: tables.corrections,
            lists: None,
            weights: near.weights,
            picks: near.numbers,
            fault: self.host.fault,
            powers: self.own(0).powers,
            rows: self.rows(),
        };
        if self.kind.coded {
            return Ok(vec![vec![route.packet()?]]);
        }
        let of = |row: usize| {
            let list = |rank: usize| self.planes.get(rank).map_or(0, |card| card.own.listed(row));
            StepRoute {
                scores: past(route.scores, row * NEMOCHONK_EXPERTS),
                lists: Some(RoutedLists {
                    places: tables.places,
                    lists: [0, 1].map(list),
                }),
                weights: past(route.weights, row * GATES),
                picks: past(route.picks, row * GATES),
                fault: match self.host.routed {
                    Some(first) => first + (row * FAULT_LINE) as u64,
                    None => past(route.fault, row),
                },
                rows: 1,
                ..route
            }
            .packet()
        };
        let firsts = 0..ROUTES_APART.min(self.rows());
        let stages =
            firsts.map(|first| (first..self.rows()).step_by(ROUTES_APART).map(of).collect());
        stages.collect()
    }

    /// When every up product takes the token by its number, all banks can read the same tiles, in step order.
    /// Other products need the slot list of their own gather before they can lay out their tiles.
    fn shared_latents(&self, layer: &ExpertLayer) -> bool {
        self.kind.coded
            && self.paired()
            && self.rows() >= SHARED_LATENT_ROWS
            && layer.banks.len() == self.planes.len()
            && layer.banks.iter().all(|bank| picks(&bank.base.up))
    }

    /// The stages of a card's experts behind the route. Over codes each is one packet, and in FP32 one a row.
    fn experts(
        &self,
        id: usize,
        rank: usize,
        layer: &ExpertLayer,
    ) -> io::Result<VecDeque<Vec<Dispatch>>> {
        let (own, near) = (self.own(rank), self.near());
        if !self.kind.coded {
            if layer.banks.iter().any(|bank| bank.turned) {
                return Err(refused("exact products of downs that lie by their columns"));
            }
            let mut pairs = layer.experts.iter();
            let pair = pairs.find(|pair| pair.up.rank == rank);
            let ProductPair { up, down } = pair.ok_or_else(|| refused("a card without experts"))?;
            let ups = (0..self.rows()).map(|row| {
                let to = past(own.hidden, row * GATES * PAIR_WORDS);
                listed_products(*up, own.listed(row), to, true)
            });
            let downs = (0..self.rows()).map(|row| {
                let list = own.listed(row) + (GATES * LISTED_BYTES) as u64;
                let to = past(near.picks, row * GATES * LATENT_WORDS);
                listed_products(*down, list, to, false)
            });
            return Ok(VecDeque::from([
                ups.collect::<io::Result<_>>()?,
                downs.collect::<io::Result<_>>()?,
            ]));
        }
        let bank = layer.banks.get(rank);
        let bank = bank.ok_or_else(|| refused("a card without experts"))?;
        let experts = self.tables.layers[id].experts.get(rank);
        let gather = StepGather {
            picks: near.numbers,
            own: *experts.ok_or_else(|| refused("a card without the table of its experts"))?,
            records: own.records,
            places: if rank == 0 { near.places } else { 0 },
            first: bank.own.start,
            count: bank.own.len(),
            rows: self.rows(),
            down_rows: bank.down_rows(WIDTH),
        };
        let counts = gather.counts();
        let ProductPair { up, down } = bank.base;
        let latents = up.tiles(own.gathered, WIDTH);
        // The slots name the rows either to the up products or to what lays each record's together for them.
        let picked = picks(&up);
        let rows = SourceRows {
            address: own.latent,
            stride: LATENT_WORDS,
            list: (!picked).then_some(own.records.slots),
            slots: if picked {
                self.rows()
            } else {
                counts.tiles * TILE_ROWS
            },
        };
        let records = |address: u64, count: usize| Records {
            address,
            count,
            by_part: false,
        };
        let up_records = records(own.records.ups, counts.ups);
        let lists = bank.turned.then_some(own.neurons);
        let ups = if picked {
            picked_ups(
                up,
                latents,
                own.hidden,
                up_records,
                (own.records.slots, lists),
            )?
        } else {
            let ups = recorded_products(up, latents, own.hidden, up_records, Leaves::Activated)?;
            match lists {
                Some(lists) => listing(ups, lists)?,
                None => ups,
            }
        };
        let hidden = down.tiles(own.hidden, WIDTH);
        let downs = records(own.records.downs, counts.downs);
        let [ups, downs] = if bank.turned {
            let to = (near.picks, LATENT_WORDS);
            [
                ups,
                turned_products(down, hidden, to, downs, Some(own.neurons))?,
            ]
        } else {
            let leaves = Leaves::Rows {
                stride: LATENT_WORDS,
            };
            [
                ups,
                recorded_products(down, hidden, near.picks, downs, leaves)?,
            ]
        };
        let mut packets = VecDeque::with_capacity(4);
        packets.push_back(vec![gather.packet()?]);
        if !self.shared_latents(layer) {
            packets.push_back(vec![quantized(&rows, latents)?]);
        }
        packets.extend([vec![ups], vec![downs]]);
        Ok(packets)
    }

    /// The planes of a card's heads in a layer: the step's own, or those whose inputs wait for the rows that stay.
    fn head_planes(&self, rank: usize, ordinal: usize) -> (u64, HeadPlanes) {
        let (heads, capacity) = (&self.heads[rank], self.planes[rank].capacity);
        match self.kind.unsure.zip(self.unsure.get(rank)) {
            Some((at, planes)) => planes.layer(heads, ordinal, at),
            None => (self.own(rank).heads, HeadPlanes::over(heads, capacity)),
        }
    }

    /// The runs of a step whose rows may be taken back, as the convolution and the delta rule of a card read them.
    fn runs(&self, rank: usize) -> Option<[u64; 2]> {
        let planes = self.unsure.get(rank).filter(|_| self.kind.unsure.is_some());
        planes.map(|planes| planes.runs[self.kind.bank])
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
        let (near, HeadPlanes { normed, .. }) = self.head_planes(0, home.ordinal);
        let to = past(near, normed.first + home.heads.start * HEAD_WORDS);
        let (base, planes) = self.head_planes(rank, home.ordinal);
        let own = RecurrentHome {
            planes: base,
            ..home.clone()
        };
        Ok((own, planes, close(to, normed.stride)))
    }

    /// The products of a card's heads over its rows, a packet a matrix, and the exponents of their decays.
    fn heads(
        &self,
        desk: &mut Desk,
        id: usize,
        rank: usize,
        home: &RecurrentHome,
    ) -> io::Result<Vec<Dispatch>> {
        let table = self.tables.layers[id].decays.get(rank);
        let table = *table.ok_or_else(|| refused("a card without its decays"))?;
        let (home, planes, _) = self.home(rank, home)?;
        let from = close(self.own(rank).row, STREAM_WORDS);
        let mut stage = Vec::with_capacity(9);
        let places = home.projections(&planes);
        for (which, (runs, to)) in home.inputs.iter().zip(places).enumerate() {
            stage.extend(if which == STRENGTHS {
                self.exact(desk, runs, from, to)?
            } else {
                self.product(desk, runs, self.fed(rank), to)?
            });
        }
        let rates = StepRates {
            from: from.first,
            table,
            to: past(home.planes, planes.rates.first),
            stride: planes.rates.stride,
            heads: home.heads.len(),
            rows: self.rows(),
        };
        stage.push(rates.packet()?);
        Ok(stage)
    }

    /// The convolution of a card's heads, and their strengths.
    fn mixed(&self, rank: usize, home: &RecurrentHome) -> io::Result<[Dispatch; 2]> {
        let mixing = self.mixing(rank, home)?;
        let (home, planes, _) = self.home(rank, home)?;
        // They lie in front of the step's own planes, also where the inputs of its heads wait in others.
        let own = HeadPlanes::over(&home.heads, self.planes[rank].capacity);
        let ones = past(self.own(rank).heads, own.ones);
        let strengths = home.projections(&planes)[STRENGTHS];
        Ok([
            mixing,
            home.strengths(self.rows(), &planes, strengths, ones)?,
        ])
    }

    fn mixing(&self, rank: usize, home: &RecurrentHome) -> io::Result<Dispatch> {
        let (home, planes, _) = self.home(rank, home)?;
        if let Some([runs, _]) = self.runs(rank) {
            return UnsureMix {
                mixed: past(home.planes, planes.convolved.first),
                projected: past(home.planes, planes.projected.first),
                runs,
                taps: home.conv,
                heads: home.heads.len(),
                history: home.history,
                count: self.rows(),
                kept: false,
            }
            .packet();
        }
        StepMix {
            mixed: past(home.planes, planes.convolved.first),
            projected: past(home.planes, planes.projected.first),
            entries: self.round(rank).entries,
            taps: home.conv,
            heads: home.heads.len(),
            history: home.history,
            rows: self.rows(),
        }
        .packet()
    }

    /// The delta rule of a card's heads, and its gate with the norm. Where the output product is `parted`, the normed rows are
    /// token tiles of the card's own, and else FP32 rows on the first card.
    fn stepping(
        &self,
        rank: usize,
        home: &RecurrentHome,
        parted: bool,
    ) -> io::Result<[Dispatch; 2]> {
        let (home, planes, to) = self.home(rank, home)?;
        let step = StepDelta {
            mixed: past(home.planes, planes.convolved.first),
            rates: past(home.planes, planes.rates.first),
            entries: self.round(rank).entries,
            to: past(home.planes, planes.delta.first),
            heads: home.heads.len(),
            state: home.state,
            rows: self.rows(),
        };
        let delta = match self.runs(rank) {
            Some([_, runs]) => UnsureDelta {
                mixed: step.mixed,
                rates: step.rates,
                runs,
                to: step.to,
                heads: step.heads,
                state: step.state,
                count: step.rows,
                kept: false,
            }
            .packet()?,
            None => step.packet()?,
        };
        let own = home.heads.len();
        let (first, tiles, heads) = if parted {
            (0, self.own(rank).normed, 0..own)
        } else {
            (to.first, 0, home.heads)
        };
        let norm = StepNorm {
            answers: past(home.planes, planes.delta.first),
            gates: past(home.planes, planes.gate.first),
            gains: home.gain,
            to: Lines { first, ..to },
            tiles: (tiles, WIDTH.tile_bytes(own * HEAD_WORDS)),
            heads,
            rows: self.rows(),
        };
        Ok([delta, norm.packet()?])
    }

    /// A card's part of the output product of a recurrent layer: its own heads over their columns.
    fn parted_output(
        &self,
        desk: &mut Desk,
        rank: usize,
        layer: &RecurrentLayer,
    ) -> io::Result<Option<Dispatch>> {
        let (output, home) = (layer.outputs.get(rank), layer.homes.get(rank));
        let (output, home) = output
            .zip(home)
            .ok_or_else(|| refused("a card without its part of an output product"))?;
        let Range { start, end } = home.heads;
        let own = output.of_columns(start * HEAD_WORDS..end * HEAD_WORDS)?;
        let to = close(self.part(rank, true), STREAM_WORDS);
        desk.parts
            .over(&[own], self.own(rank).normed, self.rows(), to)
    }

    /// The recurrent attention on the first card, up to its update.
    fn recurrent(&self, desk: &mut Desk, id: usize, layer: &RecurrentLayer) -> io::Result<()> {
        let Some((home, others)) = layer.homes.split_first() else {
            return Err(refused("a recurrent layer on no card"));
        };
        let stage = self.heads(desk, id, 0, home)?;
        desk.script.stage(stage);
        desk.script.stage(self.mixed(0, home)?);
        let parted = self.parts_heads(layer);
        for packet in self.stepping(0, home, parted)? {
            desk.script.stage([packet]);
        }
        if parted {
            let own = self.parted_output(desk, 0, layer)?;
            desk.script.stage(own);
            return desk.script.wait(self.signal(id, StepEvent::Headed));
        }
        if !others.is_empty() {
            desk.script.wait(self.signal(id, StepEvent::Headed))?;
        }
        let output = layer.outputs.first();
        let output = *output.ok_or_else(|| refused("a layer without its output"))?;
        let (planes, HeadPlanes { normed, .. }) = self.head_planes(0, home.ordinal);
        let normed = close(past(planes, normed.first), DELTA_WORDS);
        let update = close(self.near().update, STREAM_WORDS);
        let output = self.exact(desk, &[output], normed, update)?;
        desk.script.stage(output);
        Ok(())
    }

    /// The packet that stores the position of each row on a card.
    fn store(&self, id: usize, rank: usize, layer: &SparseLayer) -> io::Result<Dispatch> {
        let norm = self.tables.layers[id].stored.get(rank);
        StepStore {
            codes: self.near().stored,
            norm: *norm.ok_or_else(|| refused("a card without the norm of its index rows"))?,
            entries: self.round(rank).entries,
            shape: self.shape(rank),
            ordinal: layer.ordinal,
            fault: self.host.fault,
            rows: self.rows(),
        }
        .packet()
    }

    /// The sparse attention on the first card, as [`Self::recurrent`].
    fn sparse(&self, desk: &mut Desk, id: usize, layer: &SparseLayer) -> io::Result<()> {
        let (own, near, rows) = (self.own(0), self.near(), self.rows());
        let choice = self.choice()?;
        if choice.is_some() {
            let asking = self.tables.layers[id].asking[0];
            desk.script
                .stage([normed(own.row, asking, near.asking, rows)?]);
        }
        let mut stage = Vec::with_capacity(8);
        let to = [near.queries, near.stored[0], near.stored[1], near.stored[2]];
        for (matrix, to) in layer.inputs.into_iter().zip(to) {
            let to = close(to, matrix.rows);
            stage.extend(self.product(desk, &[matrix], self.fed(0), to)?);
        }
        if let Some(choice) = choice {
            let from = close(own.row, STREAM_WORDS);
            let to = close(choice.weights, NANO_INDEX_HEADS);
            stage.extend(self.exact(desk, &[layer.weights], from, to)?);
            if self.codes(&layer.asked) {
                stage.extend(self.coded(near.asking, STREAM_WORDS, near.asking_tiles)?);
            }
        }
        desk.script.stage(stage);
        let shape = (HEADS, QUERY_WORDS / HEADS);
        let mut stage = vec![
            self.store(id, 0, layer)?,
            turned(near.queries, own.queries, shape, rows)?,
        ];
        if choice.is_some() {
            let asking = Fed {
                rows: near.asking,
                tiles: near.asking_tiles,
            };
            let to = close(near.asked, INDEX_WORDS);
            stage.extend(self.product(desk, &[layer.asked], asking, to)?);
        }
        desk.script.stage(stage);
        if self.paired() {
            desk.script.step_post(self.signal(id, StepEvent::Queried))?;
        }
        if choice.is_some() {
            desk.script.wait(self.signal(id, StepEvent::Chosen))?;
        }
        for packet in self.attention(0, layer)? {
            desk.script.stage([packet]);
        }
        if self.paired() {
            desk.script.wait(self.signal(id, StepEvent::Headed))?;
        }
        let second = self.paired().then_some(near.sums[1]);
        let tiles = if self.codes(&layer.output) {
            near.attended_tiles
        } else {
            0
        };
        let heads = (near.attended, tiles);
        desk.script
            .stage([folded(near.sums[0], second, heads, own.powers, rows)?]);
        let attended = Fed {
            rows: near.attended,
            tiles: near.attended_tiles,
        };
        let update = close(near.update, STREAM_WORDS);
        let output = self.product(desk, &[layer.output], attended, update)?;
        desk.script.stage(output);
        Ok(())
    }

    /// What planes of a card share in turn: the vocabulary rows' place on the first one, and that of the scores on the second.
    #[cfg(test)]
    fn shared(&self, rank: usize) -> Range<u64> {
        let StepPlanes {
            capacity,
            near,
            choice,
            ..
        } = &self.planes[rank];
        let (first, bytes) = match (rank, choice) {
            (0, _) => (near.logits, capacity * NANO.vocabulary * 4),
            (_, Some(choice)) => (choice.scores, CHOICE_BYTES),
            (_, None) => (0, 0),
        };
        first..first + bytes as u64
    }

    /// The planes of the choice where the rows take one, which is the second card's.
    fn choice(&self) -> io::Result<Option<ChoiceRows>> {
        if self.kind.chosen.is_none() {
            return Ok(None);
        }
        let choice = self.planes.last().and_then(|planes| planes.choice);
        choice
            .map(Some)
            .ok_or_else(|| refused("a choice of positions in a window that has none"))
    }

    /// The lists of a card's positions.
    fn listed(&self, rank: usize) -> Listed {
        let own = self.own(rank);
        Listed {
            lists: own.lists,
            stride: LIST_BYTES,
            counts: self.round(rank).counts,
        }
    }

    /// The rows over the positions of one card. The sums go to the first card.
    fn attention(&self, rank: usize, layer: &SparseLayer) -> io::Result<Vec<Dispatch>> {
        let home = layer.homes.get(rank);
        let home = home.ok_or_else(|| refused("an attention on a card without positions"))?;
        let own = self.own(rank);
        let longest = if self.kind.chosen.is_some() {
            NANO_CHOSEN_POSITIONS
        } else {
            NANO_CHOSEN_POSITIONS / self.planes.len()
        };
        ListedAttention {
            queries: own.queries,
            home: (home.keys, home.values),
            listed: self.listed(rank),
            dots: own.dots,
            to: self.near().sums[rank],
            rows: self.rows(),
            longest,
            runs: Some(own.runs),
        }
        .stages()
    }

    /// A dense pair on the first card, and what the next visit adds to its answer.
    fn dense(&self, desk: &mut Desk, id: usize, pairs: &[ProductPair]) -> io::Result<Beside> {
        let parted = self.parted(pairs);
        if parted {
            desk.script.step_post(self.signal(id, StepEvent::Shared))?;
        }
        for packet in self.pair(desk, 0, pairs)? {
            desk.script.stage(packet);
        }
        if !parted {
            return Ok(Beside::default());
        }
        desk.script.wait(self.signal(id, StepEvent::Reduced))?;
        Ok(Beside {
            second: Some(self.near().second),
            third: None,
        })
    }

    /// The experts of a layer on the first card's queue for them: the choice, the card's own ones, the reduction of all ten,
    /// and the way back to the streams' width.
    fn first_experts(&self, desk: &mut Desk, id: usize, layer: &ExpertLayer) -> io::Result<()> {
        let near = self.near();
        desk.aside.wait(self.signal(id, StepEvent::Scored))?;
        // The narrow product and the scores are ready together. A picked up projection uses the same tiles on
        // every card, so lay them beside the route, before the independent gathers and the copies to the peers.
        let own = self.own(0);
        let codes = if self.shared_latents(layer) {
            self.coded(own.latent, LATENT_WORDS, own.gathered)?
        } else {
            None
        };
        let mut routes = self.route(id)?.into_iter();
        let first = routes.next().into_iter().flatten();
        desk.aside.stage(first.chain(codes));
        routes.for_each(|stage| desk.aside.stage(stage));
        if self.paired() {
            desk.aside.step_post(self.signal(id, StepEvent::Routed))?;
        }
        for stage in self.experts(id, 0, layer)? {
            desk.aside.stage(stage);
        }
        if self.paired() {
            desk.aside.wait(self.signal(id, StepEvent::Picked))?;
        }
        let reduction = StepReduction {
            picks: near.picks,
            places: if self.kind.coded {
                near.places
            } else {
                near.gates
            },
            weights: near.weights,
            output: near.reduced,
            gain: self.tables.layers[id].gain[0],
            fault: self.host.fault,
            rows: self.rows(),
        };
        let reduced = Fed {
            rows: near.reduced,
            tiles: near.reduced_tiles,
        };
        let tiles = if self.codes(&layer.widen) {
            reduced.tiles
        } else {
            0
        };
        desk.aside.stage([reduction.packet(tiles)?]);
        let to = close(near.wide, STREAM_WORDS);
        let widened = self.product(desk, &[layer.widen], reduced, to)?;
        desk.aside.stage(widened);
        desk.aside.step_post(self.signal(id, StepEvent::Widened))
    }

    /// The shared pair of a routed layer, of which the first card has its part where it is parted, or all of it alone. The
    /// answer is what the next visit adds to it.
    fn routed(&self, desk: &mut Desk, id: usize, layer: &ExpertLayer) -> io::Result<Beside> {
        let (near, parted) = (self.near(), self.parted(&layer.shared));
        if self.paired() {
            desk.script.step_post(self.signal(id, StepEvent::Shared))?;
        }
        if parted || !self.paired() {
            for packet in self.pair(desk, 0, &layer.shared)? {
                desk.script.stage(packet);
            }
        }
        if self.paired() {
            desk.script.wait(self.signal(id, StepEvent::Reduced))?;
        }
        desk.script.wait(self.signal(id, StepEvent::Widened))?;
        Ok(if parted {
            Beside {
                second: Some(near.second),
                third: Some(near.wide),
            }
        } else {
            Beside {
                second: Some(near.wide),
                third: None,
            }
        })
    }

    /// Ends a queue that has packets with one that does nothing, since it may not end with a turn: a quad of the card's own
    /// table, copied onto itself.
    fn rested(&self, script: &mut Script, rank: usize) -> io::Result<()> {
        let powers = self.own(rank).powers;
        script.stage([copied_quads(powers, powers, 1)?]);
        Ok(())
    }

    fn second_card(&self) -> io::Result<WrittenStep> {
        let mut desk = Desk::at(&self.planes[1], self.slot);
        desk.script.stage(self.in_order(1)?);
        for (id, layer) in self.layers.iter().enumerate() {
            match &layer.attention {
                TokenMixer::Recurrent(layer) => {
                    if let Some(home) = layer.homes.get(1) {
                        desk.script.wait(self.signal(id, StepEvent::Read))?;
                        self.received(&mut desk, home)?;
                        let stage = self.heads(&mut desk, id, 1, home)?;
                        desk.script.stage(stage);
                        desk.script.stage(self.mixed(1, home)?);
                        let parted = self.parts_heads(layer);
                        for packet in self.stepping(1, home, parted)? {
                            desk.script.stage([packet]);
                        }
                        if parted {
                            let own = self.parted_output(&mut desk, 1, layer)?;
                            desk.script.stage(own);
                        }
                        desk.script.step_post(self.signal(id, StepEvent::Headed))?;
                    }
                }
                TokenMixer::Sparse(layer) => {
                    desk.script.wait(self.signal(id, StepEvent::Queried))?;
                    self.second_sparse(&mut desk, id, layer)?;
                    desk.script.step_post(self.signal(id, StepEvent::Headed))?;
                }
            }
            let pairs = match &layer.forward {
                Forward::Routed(layer) => {
                    self.second_experts(&mut desk, id, layer)?;
                    &layer.shared
                }
                Forward::Dense(pairs) if self.parted(pairs) => pairs,
                _ => continue,
            };
            desk.script.wait(self.signal(id, StepEvent::Shared))?;
            desk.script.stage(self.sourced(self.parted(pairs))?);
            for packet in self.pair(&mut desk, 1, pairs)? {
                desk.script.stage(packet);
            }
            desk.script.step_post(self.signal(id, StepEvent::Reduced))?;
        }
        if let Some(own) = self.readout.get(1) {
            desk.script
                .wait(self.signal(NANO.layers, StepEvent::Read))?;
            desk.script.stage(self.sourced(self.codes(own))?);
            self.read_out(&mut desk, 1)?;
            desk.script
                .step_post(self.signal(NANO.layers, StepEvent::Headed))?;
        }
        self.rested(&mut desk.script, 1)?;
        self.rested(&mut desk.aside, 1)?;
        desk.written()
    }

    /// A bank which takes tokens by number copies the finished tiles, including the zero slots of the last one.
    /// A bank that reorders tokens and an exact step both need the original rows.
    fn latent_copy(&self, rank: usize, layer: &ExpertLayer) -> io::Result<Dispatch> {
        let (source, own) = (self.own(0), self.own(rank));
        if self.shared_latents(layer) {
            let bytes = self.rows().div_ceil(TILE_ROWS) * WIDTH.tile_bytes(LATENT_WORDS);
            copied_quads(own.gathered, source.gathered, bytes / 16)
        } else {
            copied_quads(own.latent, source.latent, self.rows() * LATENT_WORDS / 4)
        }
    }

    /// The experts of a layer on the second card's queue for them. A coded step gathers beside the copy.
    fn second_experts(&self, desk: &mut Desk, id: usize, layer: &ExpertLayer) -> io::Result<()> {
        desk.aside.wait(self.signal(id, StepEvent::Routed))?;
        let latents = self.latent_copy(1, layer)?;
        let mut experts = self.experts(id, 1, layer)?;
        let gather = if self.kind.coded {
            experts.pop_front()
        } else {
            None
        };
        desk.aside
            .stage([latents].into_iter().chain(gather.into_iter().flatten()));
        for stage in experts {
            desk.aside.stage(stage);
        }
        desk.aside.step_post(self.signal(id, StepEvent::Picked))
    }

    /// The second card's part of a sparse layer: the positions' codes, the choice for both cards, and its own positions.
    fn second_sparse(&self, desk: &mut Desk, id: usize, layer: &SparseLayer) -> io::Result<()> {
        let (own, near, choice) = (self.own(1), self.near(), self.choice()?);
        // A query whose matrix stays in FP32 asks as it is, as in an exact step.
        let coded = self.codes(&layer.asked);
        let shape = (HEADS, QUERY_WORDS / HEADS);
        let mut stage = vec![
            self.store(id, 1, layer)?,
            turned(near.queries, own.queries, shape, self.rows())?,
        ];
        if let Some(choice) = &choice {
            let sought = choice.sought(coded);
            stage.push(sought.packet(near.asked, choice.weights, self.rows())?);
        }
        desk.script.stage(stage);
        if let Some((planes, stride)) = choice.as_ref().zip(self.kind.chosen) {
            let (round, at_once) = (self.round(1), chosen_at_once(stride, self.rows()));
            #[cfg(test)]
            desk.script.stage(spoiled::over(1, self.shared(1))?);
            for first in (0..self.rows()).step_by(at_once) {
                let choice = Choice {
                    index: layer.index,
                    entries: round.entries + (first * ENTRY_BYTES) as u64,
                    seen: SeatsSeen::SeatEach,
                    sought: planes.sought(coded).behind(first),
                    scores: planes.scores,
                    stride,
                    visible: past(round.visible, first),
                    lists: [0, 1].map(|rank| self.listed(rank).behind(first)),
                    parts: PAIR_PARTS,
                    fault: past(self.host.fault, first),
                    rows: at_once.min(self.rows() - first),
                };
                desk.script.choose(&choice, first)?;
            }
            #[cfg(test)]
            desk.script.stage(spoiled::over(1, self.shared(1))?);
            desk.script.step_post(self.signal(id, StepEvent::Chosen))?;
        }
        for packet in self.attention(1, layer)? {
            desk.script.stage([packet]);
        }
        Ok(())
    }
}

const _: () = assert!(DECAYS * HEAD_WORDS == DELTA_WORDS);
