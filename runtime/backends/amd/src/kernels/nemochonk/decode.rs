// =============================================================================
// File: decode.rs
// Description: The next token of up to 32 NemoChonk seats as one submission a card: where its planes lie, and the packets of each card.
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
//! - The router reads the streams from before the attention. So the experts run beside it.
//!
//! **The products.** A coded step reads its rows as 16-bit codes on the integer matrix unit
//! ([`super::matrix::CodeWidth::Int16`]). The products a prompt block keeps in FP32 stay so: the strengths, the exponents, the router, and
//! the index's weights and its keys where a file has them in 16 bits. An exact step is one row, and every product of it is
//! the lone row's own FP32 one ([`super::plan::lone_product`]).
//!
//! **The first card** holds the streams. It routes the rows, folds and reduces them, computes the strengths and the exponents
//! of all heads, and runs the output products and its own experts. **The second one** steps its heads, attends to its
//! positions, runs its own experts and the shared pair, and takes a half of the readout where it has room for one. What it
//! computes goes to its place in the first card's memory. Alone, the first card does all of it. The cards wait for each
//! other by the signals of [`StepEvent`].

use super::block::POSITION_WORDS;
use super::matrix::{
    CodeWidth, Leaves, PART_WORDS, ProductParts, Records, SourceRows, TILE_ROWS, quantized,
    recorded_products,
};
use super::plan::{
    DECAYS, DELTA_WORDS, HEAD_WORDS, HeadPlanes, LISTED_BYTES, Lines, ProductMatrix, ProductPair,
    RecurrentHome, Sheet, TILE_LIMIT, TILE_RECORD, copied_quads, listed_products, lone_runs,
    over_rows, past,
};
use super::price::index_room;
use super::rows::{
    Change, ExpertSums, POWERS, Read, ReadTiles, StepReduction, Visit, folded, stream_bytes,
};
use super::script::{Room, Script, Shelf, signal_at};
use super::seats::{CacheBlock, ENTRY_BYTES};
use super::sparse::{
    Choice, DOT_BYTES, HEADS, INDEX_WORDS, LIST_BYTES, Listed, ListedAttention,
    NANO_CHOSEN_POSITIONS, NANO_INDEX_COLUMNS, NANO_INDEX_HEADS, SeatsSeen, normed, turned,
};
use super::step::{
    GatheredRecords, MOST_STEP_ROWS, RECORDS_BYTES, RoutedLists, SLOTS_BYTES, StepDelta,
    StepGather, StepMix, StepNorm, StepRates, StepRoute, StepStore, embedded, gathered, ordered,
};
use super::tables::{CardTables, VisitPlace, table_bytes};
use super::target::{
    EmbeddingRows, ExpertLayer, Forward, RecurrentLayer, SparseLayer, TargetLayer, TokenMixer,
};
use super::{
    GATES, LATENT_WORDS, NANO, PAIR_CARDS, PAIR_WORDS, QUERY_WORDS, STREAM_WORDS, WINDOW, refused,
};
use crate::kernels::program::{Dispatch, MAX_DISPATCHES};
use crate::kernels::qwen::PICK_SHARE_BYTES;
use crate::kernels::schedule::{CHAIN_ROWS, chain_ids_dispatch};
use std::collections::VecDeque;
use std::io;
use std::ops::Range;
use tenta_execution_artifact::NEMOCHONK_EXPERTS;

/// The codes of a coded step.
const WIDTH: CodeWidth = CodeWidth::Int16;
/// The most rows whose token tiles the first card writes into the second one's memory. Its waves store a few bytes at a
/// time there, so for more rows the second card reads the FP32 rows and makes the tiles.
const SENT_ROWS: usize = 8;
/// Token tiles of a coded step's rows.
const TILES: usize = MOST_STEP_ROWS.div_ceil(TILE_ROWS);
/// FP32 activations of an exact step: ten experts and the shared pair. A dense pair uses the same words alone.
const HIDDEN: usize = (GATES + 1) * PAIR_WORDS;
const _: () = assert!(NANO.feed_forward <= HIDDEN);
/// The matrices of a lone row's list of experts: ten ups, then ten downs.
const LISTED: usize = 2 * GATES;
/// Words of a row's activated strengths' projection.
const BETA_WORDS: usize = 128;
/// The products of one script, and the bytes of its records: those, and the FP32 tiles behind them.
const PARTS: usize = 1024;
const PART_BYTES: usize = PARTS * PART_WORDS * 4;
const SCRIPT_BYTES: usize = PART_BYTES + TILE_LIMIT * TILE_RECORD * 4;
/// The scripts whose records a card keeps.
pub(super) const SCRIPTS: usize = 16;

/// The steps that may be on the cards at once, each with [`RoundPlanes`] and signals of its own. The other planes are shared:
/// a card runs one step behind the other, and the first card ends one only behind all the second one does for it.
pub(super) const BANKS: usize = 2;

/// What the packets of a step follow from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct StepForm {
    /// Which of the [`BANKS`] it takes.
    pub(super) bank: usize,
    pub(super) rows: usize,
    /// Whether a row sees more positions than it attends to. Then the second card lists those of every row.
    pub(super) chosen: bool,
    /// Whether the products read codes.
    pub(super) coded: bool,
}

/// What a card waits for inside a step. Each layer has a signal for each, and so has the readout.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum StepEvent {
    /// The second card may read the rows of its heads, or of its half of the readout.
    Read,
    /// The second card may read the queries and the cache rows of a sparse layer.
    Queried,
    /// The first card has the lists of its chosen positions.
    Chosen,
    /// The first card has the second one's heads, or its half of the readout.
    Headed,
    /// The second card has the experts of the rows and what they read, and in a recurrent layer its rates.
    Routed,
    /// The first card has the rows of the second one's experts.
    Picked,
    /// The second card may read the rows of the shared pair.
    Shared,
    /// The first card has the rows the shared pair leaves.
    Reduced,
}

impl StepEvent {
    const COUNT: usize = 8;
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
    /// The rows a branch reads: on the first card where the visits leave them, on the second one the copy of an exact step.
    row: u64,
    /// The same as token tiles.
    tiles: u64,
    latent: u64,
    /// The token tiles of the experts' rows, and their records.
    gathered: u64,
    records: GatheredRecords,
    /// The activations of the experts, and those of the shared or of a dense pair.
    hidden: u64,
    pair: u64,
    /// The matrices of the experts of an exact step, as the route names them.
    listed: u64,
    /// The [`HeadPlanes`] of the card's heads.
    heads: u64,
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

/// What the host says of the rows of one step, on each card.
#[derive(Clone, Copy, Debug)]
pub(super) struct RoundPlanes {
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
    /// Token tiles of the sums, of normed heads or of attended ones.
    small_tiles: u64,
    /// The projections of each card's strengths.
    betas: [u64; PAIR_CARDS],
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
    /// The vocabulary rows, and what the workgroups that pick from one share.
    pub(super) logits: u64,
    pub(super) shares: u64,
}

/// What the second card holds beside them for the choice of positions, where the seat's window asks for one.
#[derive(Clone, Copy, Debug)]
pub(super) struct ChoiceRows {
    /// The turned queries of the index, and the weights of its heads.
    queries: u64,
    weights: u64,
    scores: u64,
    /// The words of a row's scores.
    stride: usize,
}

/// The planes of one card over its buffer.
#[derive(Clone, Copy, Debug)]
pub(super) struct StepPlanes {
    /// The rows they have room for.
    pub(super) capacity: usize,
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
    /// The most rows of a step.
    pub(super) const fn most(coded: bool) -> usize {
        if coded { MOST_STEP_ROWS } else { 1 }
    }
    /// The planes of the card `rank` of so many over the buffer of the steps and its scratch, for seats of up to `window`
    /// positions and steps that may be `coded`.
    pub(super) fn at(
        base: Room,
        (rank, cards): (usize, usize),
        heads: &Range<usize>,
        window: usize,
        coded: bool,
    ) -> Self {
        let (mut kept, mut scratch) = (Shelf(base.kept), Shelf(base.scratch));
        let capacity = Self::most(coded);
        let mut bytes = |count: usize| if count > 0 { scratch.take(count) } else { 0 };
        // What a later step reads.
        let mut keep = |count: usize| if count > 0 { kept.take(count) } else { 0 };
        let rows = |words: usize| capacity * words * 4;
        // Only a coded step has tiles.
        let tiles = |columns: usize, tiles: usize| {
            if coded {
                tiles * WIDTH.tile_bytes(columns)
            } else {
                0
            }
        };
        let near = |bytes: usize| if rank == 0 { bytes } else { 0 };
        let (records, each) = gathered(MOST_STEP_ROWS, NEMOCHONK_EXPERTS / PAIR_CARDS);
        let pair = if rank == 0 {
            NANO.feed_forward
        } else {
            PAIR_WORDS
        };
        let only = |bytes: usize| if coded { bytes } else { 0 };
        let own = OwnRows {
            // In front, where every user of the scratch has them.
            heads: bytes(HeadPlanes::over(heads, capacity).words() * 4),
            row: bytes(rows(STREAM_WORDS)),
            tiles: bytes(tiles(STREAM_WORDS, TILES)),
            latent: bytes(rows(LATENT_WORDS)),
            gathered: bytes(tiles(LATENT_WORDS, records * each)),
            records: GatheredRecords {
                ups: bytes(only(RECORDS_BYTES)),
                downs: bytes(only(RECORDS_BYTES)),
                slots: bytes(only(SLOTS_BYTES)),
            },
            hidden: bytes(tiles(PAIR_WORDS, records * each).max(HIDDEN * 4)),
            pair: bytes(tiles(pair, TILES)),
            listed: keep(LISTED * LISTED_BYTES),
            queries: bytes(rows(QUERY_WORDS)),
            lists: keep(capacity * LIST_BYTES),
            dots: bytes(capacity * DOT_BYTES),
            runs: bytes(rows(
                ListedAttention::parts(NANO_CHOSEN_POSITIONS) * QUERY_WORDS,
            )),
            powers: keep(size_of_val(&POWERS)),
            scrap: bytes(CacheBlock::SCRAP_BYTES),
            scripts: keep(SCRIPTS * SCRIPT_BYTES),
        };
        let chooses = rank > 0 && rank + 1 == cards && window > NANO_CHOSEN_POSITIONS;
        let rounds = [0; BANKS].map(|_| RoundPlanes {
            entries: keep(capacity * ENTRY_BYTES),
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
            wide: bytes(near(rows(STREAM_WORDS))),
            scores: bytes(near(rows(NEMOCHONK_EXPERTS))),
            picks: bytes(near(rows(GATES * LATENT_WORDS))),
            numbers: bytes(near(rows(GATES))),
            places: bytes(near(rows(GATES))),
            gates: keep(near(GATES * 4)),
            weights: bytes(near(rows(GATES))),
            reduced: bytes(near(rows(LATENT_WORDS))),
            small_tiles: bytes(near(tiles(QUERY_WORDS, TILES))),
            betas: [0; PAIR_CARDS].map(|_| bytes(near(rows(BETA_WORDS)))),
            queries: bytes(near(rows(QUERY_WORDS))),
            stored: POSITION_WORDS.map(|words| bytes(near(rows(words)))),
            asking: bytes(near(rows(STREAM_WORDS))),
            asking_tiles: bytes(near(tiles(STREAM_WORDS, TILES))),
            asked: bytes(near(rows(INDEX_WORDS))),
            sums,
            attended: bytes(near(rows(QUERY_WORDS))),
            logits: bytes(near(rows(NANO.vocabulary))),
            shares: keep(near(capacity * PICK_SHARE_BYTES)),
        };
        let choice = chooses.then(|| ChoiceRows {
            queries: bytes(rows(INDEX_WORDS)),
            weights: bytes(rows(NANO_INDEX_HEADS)),
            // As for a block, the plane does not follow the window.
            scores: bytes(rows(index_room(WINDOW))),
            stride: index_room(window),
        });
        let tables = table_bytes(rank, cards);
        let start = keep(tables);
        Self {
            capacity,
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
    /// Where the records of a script lie, by its number among [`SCRIPTS`].
    const fn script(&self, slot: usize) -> u64 {
        self.own.scripts + (slot * SCRIPT_BYTES) as u64
    }
}

fn little<const N: usize>(words: impl Iterator<Item = [u8; N]>) -> Vec<u8> {
    words.flatten().collect()
}

/// What a card's own planes hold before the first step and what no step writes.
pub(super) fn constants(planes: &StepPlanes) -> Vec<(u64, Vec<u8>)> {
    let own = &planes.own;
    let mut all = vec![
        (
            own.powers,
            little(POWERS.iter().map(|word| word.to_le_bytes())),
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
        // Whatever a step that breaks off leaves of the lists, each names stored positions.
        (own.lists, vec![0; planes.capacity * LIST_BYTES]),
    ];
    if planes.near.gates != 0 {
        let gates = (0..GATES as u32).map(u32::to_le_bytes);
        all.push((planes.near.gates, little(gates)));
        all.push((
            planes.near.shares,
            vec![0; planes.capacity * PICK_SHARE_BYTES],
        ));
    }
    all
}

/// Where the cards leave what the host reads of a step, by address.
#[derive(Clone, Copy, Debug)]
pub(super) struct StepHost {
    /// A word a row, not zero once a value of it is no number.
    pub(super) fault: u64,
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
    pub(super) host: StepHost,
    /// The first of the [`SIGNALS`].
    pub(super) signals: u64,
    /// The number of the script among [`SCRIPTS`].
    pub(super) slot: usize,
    pub(super) kind: StepForm,
}

/// One card's script, and what its card has to hold before it runs, by address.
pub(super) struct WrittenStep {
    pub(super) script: Script,
    pub(super) records: [(u64, Vec<u8>); 2],
}

/// A card's script under way.
struct Desk {
    script: Script,
    parts: ProductParts,
    sheet: Sheet,
    at: [u64; 2],
}

impl Desk {
    fn at(planes: &StepPlanes, slot: usize) -> Self {
        let parts = planes.script(slot);
        let sheet = parts + PART_BYTES as u64;
        Self {
            script: Script::default(),
            parts: ProductParts::at(parts, PARTS, WIDTH),
            sheet: Sheet::at(sheet),
            at: [parts, sheet],
        }
    }
    /// The experts' stages up to the last one, which runs beside the product behind them.
    fn all_but_one(&mut self, experts: &mut VecDeque<Dispatch>) {
        while experts.len() > 1 {
            self.script.stage(experts.pop_front());
        }
    }
    /// A stage with the next one of the experts beside it.
    fn beside(
        &mut self,
        stage: impl IntoIterator<Item = Dispatch>,
        experts: &mut VecDeque<Dispatch>,
    ) {
        self.script
            .stage(stage.into_iter().chain(experts.pop_front()));
    }
    /// The rest of the experts, a stage each.
    fn finish(&mut self, experts: &mut VecDeque<Dispatch>) {
        for packet in experts.drain(..) {
            self.script.stage([packet]);
        }
    }
    fn written(self) -> io::Result<WrittenStep> {
        let [parts, sheet] = [self.parts.bytes(), self.sheet.bytes()];
        if parts.len() > PART_BYTES || parts.len() + sheet.len() > SCRIPT_BYTES {
            return Err(refused("a step of too many products"));
        }
        if self.script.plan.len() > MAX_DISPATCHES {
            return Err(refused("a launch of too many packets"));
        }
        let [first, second] = self.at;
        Ok(WrittenStep {
            script: self.script,
            records: [(first, parts), (second, sheet)],
        })
    }
}

/// Who reads the rows a visit leaves.
#[derive(Clone, Copy, Debug)]
enum Reader {
    /// The attention of a layer, or behind the last one the readout.
    Attention(usize),
    Dense,
    /// The shared pair of a routed layer.
    Shared,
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
    fn shape(&self, rank: usize) -> CacheBlock {
        CacheBlock::of(rank, self.planes.len())
    }

    /// The script of each card.
    pub(super) fn scripts(&self) -> io::Result<Vec<WrittenStep>> {
        let cards = self.planes.len();
        let layers = self.layers.len();
        let most = StepPlanes::most(self.kind.coded);
        if !(1..=PAIR_CARDS).contains(&cards)
            || self.heads.len() != cards
            || !(1..=NANO.layers).contains(&layers)
            || self.tables.layers.len() != layers
            || self.slot >= SCRIPTS
        {
            return Err(refused("a step over other cards or layers"));
        }
        if !(1..=most.min(self.planes[0].capacity)).contains(&self.rows())
            || (self.kind.coded && cards != PAIR_CARDS)
        {
            return Err(refused(
                "a step of no or too many rows, or coded off a pair of cards",
            ));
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
        if self.rows() == 1 {
            return lone_runs(runs, from.first, to.first, false).map(Some);
        }
        over_rows(&mut desk.sheet, runs, self.rows(), from, to, false)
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
    /// An up and a down projection.
    fn pair(
        &self,
        desk: &mut Desk,
        rank: usize,
        pair: &ProductPair,
        to: u64,
    ) -> io::Result<[Option<Dispatch>; 2]> {
        if pair.up.rank != rank || pair.up.rows > NANO.feed_forward {
            return Err(refused("a pair on another card, or past its activations"));
        }
        let (own, to) = (self.own(rank), close(to, pair.down.rows));
        if self.kind.coded {
            return Ok([
                desk.parts
                    .activated(pair.up, own.tiles, self.rows(), own.pair)?,
                desk.parts.over(&[pair.down], own.pair, self.rows(), to)?,
            ]);
        }
        // The experts of the row may still read theirs.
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

    /// The cards that read the rows a visit leaves, as token tiles that it leaves too.
    fn tiled(&self, reader: Reader) -> [bool; 2] {
        let paired = self.paired();
        let [near, far] = match reader {
            Reader::Attention(id) => match self.layers.get(id).map(|layer| &layer.attention) {
                Some(TokenMixer::Recurrent(layer)) => [true, layer.homes.len() > 1],
                Some(TokenMixer::Sparse(_)) => [true, false],
                None => [true, self.readout.len() > 1],
            },
            Reader::Dense => [true, false],
            Reader::Shared => [!paired, paired],
        };
        [near && self.kind.coded, far && self.sent()]
    }
    /// Whether the visits leave the second card its token tiles. Past so many rows it makes them itself.
    const fn sent(&self) -> bool {
        self.kind.coded && self.rows() <= SENT_ROWS
    }

    fn visit(&self, place: VisitPlace, change: Change, reader: Reader) -> io::Result<Dispatch> {
        let near = self.near();
        let mut tiles = ReadTiles::default();
        for (rank, reads) in self.tiled(reader).into_iter().enumerate() {
            if reads {
                tiles.read[rank] = self.own(rank).tiles;
            }
        }
        if self.kind.coded {
            tiles.shortcut = near.shortcut_tiles;
        }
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
        .stepped(tiles)
    }

    /// The packet that lists the positions of each row's seat on a card in their order, where no row's are chosen.
    fn in_order(&self, rank: usize) -> io::Result<Option<Dispatch>> {
        let (own, entries) = (self.own(rank), self.round(rank).entries);
        let list = || ordered(entries, own.lists, self.shape(rank), self.rows());
        (!self.kind.chosen).then(list).transpose()
    }

    fn first_card(&self) -> io::Result<WrittenStep> {
        let mut desk = Desk::at(&self.planes[0], self.slot);
        let near = self.near();
        let mut visits = self.tables.visits.iter().take(1).flatten().copied();
        let mut next = || visits.next().ok_or_else(|| refused("a branch of no visit"));
        let mut order = self.in_order(0)?;
        let (round, rows) = (self.round(0), self.rows());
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
        let start = self.visit(next()?, Change::Start, Reader::Attention(0))?;
        desk.script.stage([start].into_iter().chain(order));
        for (id, layer) in self.layers.iter().enumerate() {
            let routed = match &layer.forward {
                Forward::Routed(layer) => Some(layer.as_ref()),
                _ => None,
            };
            // What is left of the experts runs beside the end of the attention.
            let mut experts = match &layer.attention {
                TokenMixer::Recurrent(layer) => self.recurrent(&mut desk, id, layer, routed)?,
                TokenMixer::Sparse(layer) => self.sparse(&mut desk, id, layer, routed)?,
            };
            let behind = Reader::Attention(id + 1);
            let reader = match &layer.forward {
                Forward::None => behind,
                Forward::Dense(_) => Reader::Dense,
                Forward::Routed(_) => Reader::Shared,
            };
            let update = self.visit(next()?, Change::Update { second: None }, reader)?;
            desk.beside([update], &mut experts);
            // Behind a layer without a second branch that visit has read the next layer's row.
            let second = match &layer.forward {
                Forward::None => continue,
                Forward::Dense(pair) => {
                    for packet in self.pair(&mut desk, 0, pair, near.update)? {
                        desk.script.stage(packet);
                    }
                    None
                }
                Forward::Routed(layer) => {
                    self.routed(&mut desk, id, layer, &mut experts)?;
                    Some(near.wide)
                }
            };
            let update = self.visit(next()?, Change::Update { second }, behind)?;
            desk.script.stage([update]);
        }
        let shared = self.readout.len() > 1;
        if shared {
            desk.script
                .post(self.signal(NANO.layers, StepEvent::Read))?;
        }
        let logits = self.read_out(&mut desk, 0)?;
        desk.script.stage(logits);
        if shared {
            desk.script
                .wait(self.signal(NANO.layers, StepEvent::Headed))?;
        }
        // What is asked of the rows follows behind the script.
        desk.written()
    }

    /// A card's rows of the readout over the last hidden rows.
    fn read_out(&self, desk: &mut Desk, rank: usize) -> io::Result<Option<Dispatch>> {
        let matrix = self.readout.get(rank);
        let matrix = *matrix.ok_or_else(|| refused("a card without its readout"))?;
        let before = self.readout[..rank].iter().map(|matrix| matrix.rows);
        let to = close(
            past(self.near().logits, before.sum::<usize>()),
            NANO.vocabulary,
        );
        let fed = self.fed(rank);
        self.product(desk, &[matrix], fed, to)
    }

    /// The rows a branch reads on a card. The second card of a coded step has them as token tiles alone.
    fn fed(&self, rank: usize) -> Fed {
        let own = self.own(rank);
        let rows = if self.kind.coded { 0 } else { rank };
        Fed {
            rows: self.own(rows).row,
            tiles: own.tiles,
        }
    }

    /// The rows a branch reads, brought to the second card from the first one's memory where the visit has not left them.
    fn sourced(&self) -> io::Result<Option<Dispatch>> {
        let (near, own) = (self.own(0), self.own(1));
        if self.sent() {
            return Ok(None);
        }
        match self.coded(near.row, STREAM_WORDS, own.tiles)? {
            Some(packet) => Ok(Some(packet)),
            None => copied_quads(own.row, near.row, self.rows() * STREAM_WORDS / 4).map(Some),
        }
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

    /// The experts of each row, on the first card for both.
    fn route(&self, id: usize) -> io::Result<Dispatch> {
        let (near, tables) = (self.near(), &self.tables.layers[id]);
        let lists = || RoutedLists {
            places: tables.places,
            lists: [0, 1].map(|rank| self.planes.get(rank).map_or(0, |card| card.own.listed)),
        };
        StepRoute {
            scores: near.scores,
            corrections: tables.corrections,
            lists: (!self.kind.coded).then(lists),
            weights: near.weights,
            picks: near.numbers,
            fault: self.host.fault,
            powers: self.own(0).powers,
            rows: self.rows(),
        }
        .packet()
    }

    /// The stages of a card's experts behind the route. Each is one packet.
    fn experts(
        &self,
        id: usize,
        rank: usize,
        layer: &ExpertLayer,
    ) -> io::Result<VecDeque<Dispatch>> {
        let (own, near) = (self.own(rank), self.near());
        if !self.kind.coded {
            let mut pairs = layer.experts.iter();
            let pair = pairs.find(|pair| pair.up.rank == rank);
            let ProductPair { up, down } = pair.ok_or_else(|| refused("a card without experts"))?;
            let downs = own.listed + (GATES * LISTED_BYTES) as u64;
            return Ok(VecDeque::from([
                listed_products(*up, own.listed, own.hidden, true)?,
                listed_products(*down, downs, near.picks, false)?,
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
        };
        let (count, tiles) = gathered(self.rows(), bank.own.len());
        let ProductPair { up, down } = bank.base;
        let latents = up.tiles(own.gathered, WIDTH);
        let rows = SourceRows {
            address: own.latent,
            stride: LATENT_WORDS,
            list: Some(own.records.slots),
            slots: count * tiles * TILE_ROWS,
        };
        let records = |address: u64| Records {
            address,
            count,
            by_part: false,
        };
        let leaves = Leaves::Rows {
            stride: LATENT_WORDS,
        };
        Ok(VecDeque::from([
            gather.packet()?,
            quantized(&rows, latents)?,
            recorded_products(
                up,
                latents,
                own.hidden,
                records(own.records.ups),
                Leaves::Activated,
            )?,
            recorded_products(
                down,
                down.tiles(own.hidden, WIDTH),
                near.picks,
                records(own.records.downs),
                leaves,
            )?,
        ]))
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
        let normed = HeadPlanes::over(&self.heads[0], self.planes[0].capacity).normed;
        let to = close(
            past(
                self.own(0).heads,
                normed.first + home.heads.start * HEAD_WORDS,
            ),
            normed.stride,
        );
        let own = RecurrentHome {
            planes: self.own(rank).heads,
            ..home.clone()
        };
        let planes = HeadPlanes::over(&home.heads, self.planes[rank].capacity);
        Ok((own, planes, to))
    }

    /// The products of a card's heads over its rows, a packet a matrix. The first card projects the strengths of both.
    fn heads(
        &self,
        desk: &mut Desk,
        rank: usize,
        home: &RecurrentHome,
    ) -> io::Result<Vec<Dispatch>> {
        let (home, planes, _) = self.home(rank, home)?;
        let mut stage = Vec::with_capacity(8);
        let places = home.projections(&planes);
        for (which, (runs, to)) in home.inputs.iter().zip(places).enumerate() {
            if which != 3 {
                stage.extend(self.product(desk, runs, self.fed(rank), to)?);
            }
        }
        Ok(stage)
    }

    /// On the first card, the projections of the strengths of all heads and the exponents of their decays.
    fn rated(
        &self,
        desk: &mut Desk,
        id: usize,
        layer: &RecurrentLayer,
    ) -> io::Result<Vec<Dispatch>> {
        let from = close(self.own(0).row, STREAM_WORDS);
        let mut stage = Vec::with_capacity(4);
        for (rank, home) in layer.homes.iter().enumerate() {
            let (home, planes, _) = self.home(rank, home)?;
            let absent = || refused("a card without its strengths or decays");
            let betas = layer.betas.get(rank).ok_or_else(absent)?;
            let table = self.tables.layers[id].decays.get(rank).ok_or_else(absent)?;
            let to = close(self.near().betas[rank], BETA_WORDS);
            stage.extend(self.exact(desk, betas, from, to)?);
            let rates = StepRates {
                from: from.first,
                table: *table,
                to: past(home.planes, planes.rates.first),
                stride: planes.rates.stride,
                heads: home.heads.len(),
                rows: self.rows(),
            };
            stage.push(rates.packet()?);
        }
        Ok(stage)
    }

    /// The strengths of all heads, behind [`Self::rated`].
    fn strengths(&self, layer: &RecurrentLayer) -> io::Result<Vec<Dispatch>> {
        let ones = HeadPlanes::over(&self.heads[0], self.planes[0].capacity).ones;
        let ones = past(self.own(0).heads, ones);
        let homes = layer.homes.iter().enumerate();
        let homes = homes.map(|(rank, home)| {
            let (home, planes, _) = self.home(rank, home)?;
            let betas = close(self.near().betas[rank], BETA_WORDS);
            home.strengths(self.rows(), &planes, betas, ones)
        });
        homes.collect()
    }

    fn mixing(&self, rank: usize, home: &RecurrentHome) -> io::Result<Dispatch> {
        let (home, planes, _) = self.home(rank, home)?;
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

    /// The delta rule of a card's heads, and its gate with the norm, which leaves the output product its token tiles.
    fn stepping(
        &self,
        rank: usize,
        home: &RecurrentHome,
        output: ProductMatrix,
    ) -> io::Result<[Dispatch; 2]> {
        let (home, planes, to) = self.home(rank, home)?;
        let delta = StepDelta {
            mixed: past(home.planes, planes.convolved.first),
            rates: past(home.planes, planes.rates.first),
            entries: self.round(rank).entries,
            to: past(home.planes, planes.delta.first),
            heads: home.heads.len(),
            state: home.state,
            rows: self.rows(),
        };
        let tiled = self.codes(&output);
        let norm = StepNorm {
            answers: past(home.planes, planes.delta.first),
            gates: past(home.planes, planes.gate.first),
            gains: home.gain,
            to: Lines {
                first: if tiled { 0 } else { to.first },
                ..to
            },
            tiles: (
                if tiled { self.near().small_tiles } else { 0 },
                WIDTH.tile_bytes(DELTA_WORDS),
            ),
            heads: home.heads,
            rows: self.rows(),
        };
        Ok([delta.packet()?, norm.packet()?])
    }

    /// The recurrent attention on the first card, up to its update. The answer is what is left of the experts.
    fn recurrent(
        &self,
        desk: &mut Desk,
        id: usize,
        layer: &RecurrentLayer,
        routed: Option<&ExpertLayer>,
    ) -> io::Result<VecDeque<Dispatch>> {
        let Some((home, others)) = layer.homes.split_first() else {
            return Err(refused("a recurrent layer on no card"));
        };
        let paired = !others.is_empty();
        if paired {
            desk.script.post(self.signal(id, StepEvent::Read))?;
        }
        let mut stage = self.heads(desk, 0, home)?;
        stage.extend(self.rated(desk, id, layer)?);
        if let Some(layer) = routed {
            stage.extend(self.choosing(desk, layer)?);
        }
        desk.script.stage(stage);
        let mut stage = vec![self.mixing(0, home)?];
        stage.extend(self.strengths(layer)?);
        let mut experts = VecDeque::new();
        if let Some(layer) = routed {
            stage.push(self.route(id)?);
            experts = self.experts(id, 0, layer)?;
        }
        desk.script.stage(stage);
        if self.paired() && (paired || routed.is_some()) {
            desk.script.post(self.signal(id, StepEvent::Routed))?;
        }
        for packet in self.stepping(0, home, layer.output)? {
            desk.beside([packet], &mut experts);
        }
        desk.all_but_one(&mut experts);
        if paired {
            desk.script.wait(self.signal(id, StepEvent::Headed))?;
        }
        let normed = HeadPlanes::over(&self.heads[0], self.planes[0].capacity).normed;
        let normed = Fed {
            rows: past(self.own(0).heads, normed.first),
            tiles: self.near().small_tiles,
        };
        self.put_out(desk, layer.output, normed, &mut experts)?;
        Ok(experts)
    }

    /// The output product of an attention.
    fn put_out(
        &self,
        desk: &mut Desk,
        output: ProductMatrix,
        fed: Fed,
        experts: &mut VecDeque<Dispatch>,
    ) -> io::Result<()> {
        let to = close(self.near().update, STREAM_WORDS);
        let output = self.product(desk, &[output], fed, to)?;
        desk.beside(output, experts);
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

    /// The sparse attention on the first card, as [`Self::recurrent`]. Where positions are chosen, its experts run while the
    /// second card chooses.
    fn sparse(
        &self,
        desk: &mut Desk,
        id: usize,
        layer: &SparseLayer,
        routed: Option<&ExpertLayer>,
    ) -> io::Result<VecDeque<Dispatch>> {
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
        if let Some(layer) = routed {
            stage.extend(self.choosing(desk, layer)?);
        }
        if let Some(choice) = choice {
            let from = close(own.row, STREAM_WORDS);
            let to = close(choice.weights, NANO_INDEX_HEADS);
            stage.extend(self.exact(desk, &[layer.weights], from, to)?);
            stage.extend(self.coded(near.asking, STREAM_WORDS, near.asking_tiles)?);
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
        let mut experts = VecDeque::new();
        if let Some(layer) = routed {
            stage.push(self.route(id)?);
            experts = self.experts(id, 0, layer)?;
        }
        desk.script.stage(stage);
        if self.paired() {
            desk.script.post(self.signal(id, StepEvent::Queried))?;
            if routed.is_some() {
                desk.script.post(self.signal(id, StepEvent::Routed))?;
            }
        }
        if choice.is_some() {
            desk.finish(&mut experts);
            desk.script.wait(self.signal(id, StepEvent::Chosen))?;
        }
        for packet in self.attention(0, layer)? {
            desk.beside([packet], &mut experts);
        }
        desk.all_but_one(&mut experts);
        if self.paired() {
            desk.script.wait(self.signal(id, StepEvent::Headed))?;
        }
        let second = self.paired().then_some(near.sums[1]);
        let tiles = if self.codes(&layer.output) {
            near.small_tiles
        } else {
            0
        };
        let heads = (near.attended, tiles);
        desk.script
            .stage([folded(near.sums[0], second, heads, own.powers, rows)?]);
        let attended = Fed {
            rows: near.attended,
            tiles: near.small_tiles,
        };
        self.put_out(desk, layer.output, attended, &mut experts)?;
        Ok(experts)
    }

    /// The planes of the choice where the rows take one, which is the second card's.
    fn choice(&self) -> io::Result<Option<ChoiceRows>> {
        if !self.kind.chosen {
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
        let longest = if self.kind.chosen {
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

    /// The rest of a routed layer on the first card, behind the experts it has run: the reduction of all ten, and the way
    /// back to the streams' width. Alone, the card runs the shared pair beside them.
    fn routed(
        &self,
        desk: &mut Desk,
        id: usize,
        layer: &ExpertLayer,
        experts: &mut VecDeque<Dispatch>,
    ) -> io::Result<()> {
        let near = self.near();
        let mut shared = [None, None];
        if self.paired() {
            desk.script.post(self.signal(id, StepEvent::Shared))?;
            desk.finish(experts);
            desk.script.wait(self.signal(id, StepEvent::Picked))?;
        } else {
            desk.finish(experts);
            shared = self.shared(desk, 0, layer)?;
        }
        let [up, down] = shared;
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
            tiles: near.small_tiles,
        };
        let tiles = if self.codes(&layer.widen) {
            reduced.tiles
        } else {
            0
        };
        desk.script
            .stage([reduction.packet(tiles)?].into_iter().chain(up));
        let to = close(near.wide, STREAM_WORDS);
        let widened = self.product(desk, &[layer.widen], reduced, to)?;
        desk.script.stage(widened.into_iter().chain(down));
        if self.paired() {
            desk.script.wait(self.signal(id, StepEvent::Reduced))?;
        }
        Ok(())
    }

    fn shared(
        &self,
        desk: &mut Desk,
        rank: usize,
        layer: &ExpertLayer,
    ) -> io::Result<[Option<Dispatch>; 2]> {
        let pair = layer.shared.get(rank);
        let pair = pair.ok_or_else(|| refused("a card without the shared pair"))?;
        self.pair(desk, rank, pair, self.near().update)
    }

    fn second_card(&self) -> io::Result<WrittenStep> {
        let mut desk = Desk::at(&self.planes[1], self.slot);
        let own = self.own(1);
        desk.script.stage(self.in_order(1)?);
        for (id, layer) in self.layers.iter().enumerate() {
            let mut experts = VecDeque::new();
            let mut latents = None;
            if let Forward::Routed(layer) = &layer.forward {
                experts = self.experts(id, 1, layer)?;
                let words = self.rows() * LATENT_WORDS;
                latents = Some(copied_quads(own.latent, self.own(0).latent, words / 4)?);
            }
            match &layer.attention {
                TokenMixer::Recurrent(layer) => {
                    let output = layer.output;
                    if let Some(home) = layer.homes.get(1) {
                        desk.script.wait(self.signal(id, StepEvent::Read))?;
                        desk.script.stage(self.sourced()?);
                        let stage = self.heads(&mut desk, 1, home)?;
                        desk.script.stage(stage);
                        desk.script.stage([self.mixing(1, home)?]);
                        desk.script.wait(self.signal(id, StepEvent::Routed))?;
                        let [delta, normed] = self.stepping(1, home, output)?;
                        self.fetched(&mut desk, [delta], latents.take(), &mut experts);
                        desk.beside([normed], &mut experts);
                        desk.script.post(self.signal(id, StepEvent::Headed))?;
                    }
                }
                TokenMixer::Sparse(layer) => {
                    desk.script.wait(self.signal(id, StepEvent::Queried))?;
                    self.second_sparse(&mut desk, id, layer)?;
                    desk.script.post(self.signal(id, StepEvent::Headed))?;
                }
            }
            if let Forward::Routed(layer) = &layer.forward {
                if latents.is_some() {
                    desk.script.wait(self.signal(id, StepEvent::Routed))?;
                    self.fetched(&mut desk, [], latents, &mut experts);
                }
                desk.finish(&mut experts);
                desk.script.post(self.signal(id, StepEvent::Picked))?;
                desk.script.wait(self.signal(id, StepEvent::Shared))?;
                desk.script.stage(self.sourced()?);
                for packet in self.shared(&mut desk, 1, layer)? {
                    desk.script.stage(packet);
                }
                desk.script.post(self.signal(id, StepEvent::Reduced))?;
            }
        }
        if self.readout.len() > 1 {
            desk.script
                .wait(self.signal(NANO.layers, StepEvent::Read))?;
            desk.script.stage(self.sourced()?);
            let logits = self.read_out(&mut desk, 1)?;
            desk.script.stage(logits);
            desk.script
                .post(self.signal(NANO.layers, StepEvent::Headed))?;
        }
        // A quad of its own table, copied onto itself: a card may not end with a turn.
        desk.script
            .stage([copied_quads(own.powers, own.powers, 1)?]);
        desk.written()
    }

    /// A stage with the copy of the experts' rows beside it. The experts of a coded step are gathered beside that copy too.
    /// Those of an exact one read it.
    fn fetched<const N: usize>(
        &self,
        desk: &mut Desk,
        stage: [Dispatch; N],
        latents: Option<Dispatch>,
        experts: &mut VecDeque<Dispatch>,
    ) {
        let gather = if self.kind.coded {
            experts.pop_front()
        } else {
            None
        };
        desk.script
            .stage(stage.into_iter().chain(latents).chain(gather));
    }

    /// The second card's part of a sparse layer: the positions' codes, the choice for both cards, and its own positions.
    fn second_sparse(&self, desk: &mut Desk, id: usize, layer: &SparseLayer) -> io::Result<()> {
        let (own, near, choice) = (self.own(1), self.near(), self.choice()?);
        let shape = (HEADS, QUERY_WORDS / HEADS);
        let mut stage = vec![
            self.store(id, 1, layer)?,
            turned(near.queries, own.queries, shape, self.rows())?,
        ];
        if let Some(choice) = &choice {
            let shape = (NANO_INDEX_HEADS, NANO_INDEX_COLUMNS);
            stage.push(turned(near.asked, choice.queries, shape, self.rows())?);
        }
        desk.script.stage(stage);
        if let Some(planes) = &choice {
            let choice = Choice {
                index: layer.index,
                entries: self.round(1).entries,
                seen: SeatsSeen::SeatEach,
                queries: planes.queries,
                weights: planes.weights,
                scores: planes.scores,
                stride: planes.stride,
                visible: self.round(1).visible,
                lists: [0, 1].map(|rank| self.listed(rank)),
                fault: self.host.fault,
                rows: self.rows(),
            };
            desk.script.choose(&choice, 0)?;
            desk.script.post(self.signal(id, StepEvent::Chosen))?;
        }
        for packet in self.attention(1, layer)? {
            desk.script.stage([packet]);
        }
        Ok(())
    }
}

const _: () = assert!(DECAYS * HEAD_WORDS == DELTA_WORDS && 3 * DECAYS <= BETA_WORDS);
