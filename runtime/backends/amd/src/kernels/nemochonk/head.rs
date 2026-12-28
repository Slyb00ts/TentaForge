// =============================================================================
// File: head.rs
// Description: NemoChonk Nano's own prediction head on one card: its matrices, the planes of a pass, and the packets that store rows of seats and draft a token behind the last row of each.
// Example: let script = HeadBench { head: &head, planes: &planes, form, .. }.script()?;
// =============================================================================

//! The head is one more routed layer behind the target's last one, over one residual row instead of three streams
//! (`tenta_schedule::nemochonk::mtp_hidden` is the definition). It reads the embedding of a token beside the normed row the
//! target left before it, and its own normed row goes to the target's vocabulary matrix.
//!
//! **A pass** reads rows of several seats. All of them leave a key, a value and an index row at their positions, and the first
//! [`HeadForm::answered`] ones, the last of each seat, also attend, take their experts and answer. The next pass of a draft
//! reads the token those rows picked and the rows themselves, both where this pass has left them. A pass that answers no row
//! only stores.
//!
//! **What a row sees** is every position of its seat, or the [`NANO_CHOSEN_POSITIONS`] the head's own index picks where there are
//! more: its attention is one more sparse layer of the target's, whole on one card. The rows lie in the seats' blocks
//! ([`super::seats::CacheBlock::HEAD`]) as if the two runs of sixteen positions of a block were two cards' of a pair, so the
//! programs of a step choose for them, attend over each and join the two parts.
//!
//! **The products** read 16-bit codes on the matrix unit as a coded step of the target does, and a matrix whose type has no
//! such program, the router among them, reads FP32 rows. A row has the same bits alone and beside any others.

use super::block::LONE_ROWS;
use super::coarse::{CoarsePick, CoarsePlanes, Vocabulary};
use super::decode::{CHOICE_BYTES, chosen_at_once};
use super::matrix::{
    CodeWidth, Leaves, PART_WORDS, ProductParts, Records, SourceRows, TILE_ROWS, TokenTiles,
    quantized, recorded_products,
};
use super::plan::{
    Lines, ProductMatrix, ProductPair, Sheet, TILE_RECORD, TileStorage, over_rows, past,
};
use super::rows::{
    Change, ExpertSums, POWERS, Read, ReadCopies, StepReduction, VISIT_WORDS, Visit, folded,
    stream_bytes,
};
#[cfg(test)]
use super::script::spoiled;
use super::script::{Room, Script, Shelf};
use super::seats::{CacheBlock, ENTRY_BYTES, HeadHomes};
use super::sparse::{
    Choice, DOT_BYTES, HEADS, INDEX_WORDS, LIST_BYTES, Listed, ListedAttention,
    NANO_CHOSEN_POSITIONS, NANO_INDEX_COLUMNS, NANO_INDEX_HEADS, SCORED_POSITIONS, SeatsSeen,
    Sought, normed, turned,
};
use super::step::{
    GatheredRecords, MOST_STEP_SEATS, OWN_EXPERT_BYTES, RECORDS_BYTES, SLOTS_BYTES, StepGather,
    StepRoute, StepStore, embedded, gathered, ordered,
};
use super::tables::align;
use super::target::EmbeddingRows;
use super::{
    GATES, LATENT_WORDS, NANO, PAIR_CARDS, PAIR_WORDS, QUERY_WORDS, STREAM_WORDS, other, refused,
};
use crate::kernels::program::{Dispatch, Program};
use crate::kernels::schedule::{CHAIN_ROWS, chain_ids_dispatch};
use std::io;
use tenta_execution_artifact::{NEMOCHONK_EXPERTS, NanoMtpHead, NanoRowGeometry};
use tenta_pool_runtime::head_drafts::AHEAD_ROWS;

const WIDTH: CodeWidth = CodeWidth::Int16;
/// The most rows a pass stores, and the most it answers.
pub(super) const MOST_READ: usize = 512;
pub(super) const MOST_ANSWERED: usize = MOST_STEP_SEATS;
/// The most passes of one draft, and the passes that store the rows of a prompt's block in one submission.
pub(super) const TURNS: usize = 5;
pub(super) const READS: usize = LONE_ROWS / MOST_READ;
/// The pass of a draft that is made behind a check nobody has read ([`HeadBehind`]).
pub(super) const BEHIND: usize = TURNS + READS;
/// The passes whose rows the kept buffer has a place for: those of a draft, then those of a prompt, then that one.
pub(super) const PASSES: usize = BEHIND + 1;
/// Words the program of [`BEHIND`] reads of a run, and the most rows of one.
pub(super) const BEHIND_WORDS: usize = 16;
pub(super) const BEHIND_ROWS: usize = AHEAD_ROWS;
/// Words the head reads: an embedding, and the row before it.
const JOINED_WORDS: usize = 2 * STREAM_WORDS;
/// Words of a key or of a value.
const KEPT_WORDS: usize = QUERY_WORDS / HEADS;
/// Positions of one run of a block that a wave of the dots takes.
pub(super) const DOT_PLACES: usize = 64;
/// The most products of a script, and the bytes of its records: those, and the FP32 tiles behind them.
const PARTS: usize = 256;
const PART_BYTES: usize = PARTS * PART_WORDS * 4;
const TILES: usize = 256;
const SCRIPT_BYTES: usize = PART_BYTES + TILES * TILE_RECORD * 4;
/// The scripts whose records the card keeps.
pub(super) const HEAD_SCRIPTS: usize = 32;

fn packet(
    program: Program,
    workgroups: usize,
    arguments: Vec<(usize, u64)>,
) -> io::Result<Dispatch> {
    if workgroups == 0 {
        return Err(refused("a pass of the head over no rows"));
    }
    Ok(Dispatch {
        program,
        barrier: true,
        workgroups: u32::try_from(workgroups).map_err(other)?,
        arguments,
    })
}

const fn close(first: u64, stride: usize) -> Lines {
    Lines { first, stride }
}

/// The gains of the head's norms and the corrections of its router, by address.
#[derive(Clone, Copy, Debug)]
struct HeadGains {
    /// Those of the embedding, and behind them those of the row before.
    joined: u64,
    attention: u64,
    shortcut: u64,
    shared: u64,
    routed: u64,
    answer: u64,
    corrections: u64,
    /// The gain and the bias in front of the index's query, and those of an index row.
    asking: [u64; 2],
    stored: [u64; 2],
}

/// The head of a file where its image lies on a card.
pub(super) struct HeadLayer {
    /// From the joined row to the residual one.
    enter: ProductMatrix,
    /// Query, key, value and index row.
    inputs: [ProductMatrix; 4],
    /// The index's query, and the weights of its heads.
    asked: ProductMatrix,
    leaning: ProductMatrix,
    output: ProductMatrix,
    /// The router and the way into the experts' width.
    choosing: [ProductMatrix; 2],
    widen: ProductMatrix,
    shared: ProductPair,
    /// The first of the experts. The others follow it.
    expert: ProductPair,
    gains: HeadGains,
}

/// What binds the names of a head to places in its image.
struct Bound<'a> {
    head: &'a NanoMtpHead,
    image: u64,
    rank: usize,
}

impl Bound<'_> {
    fn stored(
        &self,
        name: &str,
        rows: usize,
        columns: usize,
    ) -> io::Result<(u64, NanoRowGeometry)> {
        let (offset, own) = { self.head.tensor(name) }
            .filter(|(_, own)| (own.rows, own.columns) == (rows as u64, columns as u64))
            .ok_or_else(|| refused(&format!("the head has no {name} of {rows} by {columns}")))?;
        Ok((self.image + offset, own))
    }
    /// The first `rows` of the `whole` rows of a tensor.
    fn matrix(
        &self,
        name: &str,
        (rows, whole): (usize, usize),
        columns: usize,
    ) -> io::Result<ProductMatrix> {
        let (weights, own) = self.stored(name, whole, columns)?;
        let code = own.ggml_type;
        let storage = TileStorage::of(code)
            .ok_or_else(|| refused(&format!("the head's {name} is stored as type {code}")))?;
        let matrix = ProductMatrix {
            rank: self.rank,
            rows,
            columns,
            weights,
            map: 0,
            storage,
            skipped: 0,
        };
        if matrix.stride() as u64 != own.stride {
            return Err(refused(&format!("the head's {name} has another row size")));
        }
        matrix.checked()
    }
    fn whole(&self, name: &str, rows: usize, columns: usize) -> io::Result<ProductMatrix> {
        self.matrix(name, (rows, rows), columns)
    }
    fn vector(&self, name: &str, words: usize) -> io::Result<u64> {
        let (address, own) = self.stored(name, 1, words)?;
        if own.ggml_type != 0 {
            return Err(refused(&format!("the head's {name} is not binary32")));
        }
        Ok(address)
    }
}

impl HeadLayer {
    /// The head whose image lies at `image` on the card `rank`.
    ///
    /// # Errors
    ///
    /// A tensor of another shape, or of a type no program of the card reads, by its name.
    pub(super) fn of(head: &NanoMtpHead, image: u64, rank: usize) -> io::Result<Self> {
        let bound = Bound { head, image, rank };
        let gain = |name: &str| bound.vector(name, STREAM_WORDS);
        let joined = gain("nextn.enorm.weight")?;
        if gain("nextn.hnorm.weight")? != joined + (STREAM_WORDS * 4) as u64 {
            return Err(refused("the gains of the head's two inputs lie apart"));
        }
        let expert = |name: &str, rows: usize, columns: usize| {
            bound.matrix(name, (rows, rows * NEMOCHONK_EXPERTS), columns)
        };
        let pair = |up: ProductMatrix, down: ProductMatrix| ProductPair { up, down }.checked();
        let layer = Self {
            enter: bound.whole("nextn.eh_proj.weight", STREAM_WORDS, JOINED_WORDS)?,
            inputs: [
                bound.whole("attn_q.weight", QUERY_WORDS, STREAM_WORDS)?,
                bound.whole("attn_k.weight", KEPT_WORDS, STREAM_WORDS)?,
                bound.whole("attn_v.weight", KEPT_WORDS, STREAM_WORDS)?,
                bound.whole("indexer.attn_k.weight", NANO_INDEX_COLUMNS, STREAM_WORDS)?,
            ],
            asked: bound.whole("indexer.attn_q_b.weight", INDEX_WORDS, STREAM_WORDS)?,
            leaning: bound.whole("indexer.proj.weight", NANO_INDEX_HEADS, STREAM_WORDS)?,
            output: bound.whole("attn_output.weight", STREAM_WORDS, QUERY_WORDS)?,
            choosing: [
                bound.whole("ffn_gate_inp.weight", NEMOCHONK_EXPERTS, STREAM_WORDS)?,
                bound.whole("ffn_latent_down.weight", LATENT_WORDS, STREAM_WORDS)?,
            ],
            widen: bound.whole("ffn_latent_up.weight", STREAM_WORDS, LATENT_WORDS)?,
            shared: pair(
                bound.whole("ffn_up_shexp.weight", PAIR_WORDS, STREAM_WORDS)?,
                bound.whole("ffn_down_shexp.weight", STREAM_WORDS, PAIR_WORDS)?,
            )?,
            expert: pair(
                expert("ffn_up_exps.weight", PAIR_WORDS, LATENT_WORDS)?,
                expert("ffn_down_exps.weight", LATENT_WORDS, PAIR_WORDS)?,
            )?,
            gains: HeadGains {
                joined,
                attention: gain("attn_norm.weight")?,
                shortcut: gain("ffn_pre_exp_norm.weight")?,
                shared: gain("ffn_norm.weight")?,
                routed: bound.vector("ffn_routed_norm.weight", LATENT_WORDS)?,
                answer: gain("nextn.shared_head_norm.weight")?,
                corrections: bound.vector("exp_probs_b.bias", NEMOCHONK_EXPERTS)?,
                asking: [gain("indexer.q_norm.weight")?, gain("indexer.q_norm.bias")?],
                stored: [
                    bound.vector("indexer.k_norm.weight", NANO_INDEX_COLUMNS)?,
                    bound.vector("indexer.k_norm.bias", NANO_INDEX_COLUMNS)?,
                ],
            },
        };
        let ProductPair { up, down } = layer.expert;
        if [up, down].iter().any(|own| !coded(own)) {
            return Err(refused("the matrix unit does not take the head's experts"));
        }
        Ok(layer)
    }
    /// How far behind the first one the up and the down projection of each expert lie.
    fn offsets(&self) -> Vec<u8> {
        let ProductPair { up, down } = self.expert;
        let one = [up, down].map(|own| (own.rows * own.stride()) as u64);
        let every = 0..NEMOCHONK_EXPERTS as u64;
        let words = every.flat_map(|expert| one.map(|bytes| expert * bytes));
        words.flat_map(u64::to_le_bytes).collect()
    }
}

/// Whether the matrix unit reads a matrix.
fn coded(matrix: &ProductMatrix) -> bool {
    WIDTH.programs(matrix.storage.code).is_some()
}

/// What the packets of a pass follow from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct HeadForm {
    /// Its number among [`PASSES`].
    pub(super) pass: usize,
    pub(super) rows: usize,
    /// How many of them attend and answer. They come first.
    pub(super) answered: usize,
    /// The most positions one of those attends to in either run of its blocks.
    pub(super) longest: usize,
    /// Whether the index picks the positions: one of them sees more than [`NANO_CHOSEN_POSITIONS`].
    pub(super) chosen: bool,
}

/// What the host says of the rows of one pass.
#[derive(Clone, Copy, Debug)]
pub(super) struct HeadTurn {
    /// The entry of each row ([`super::seats::SeatRoom::view_entry`]).
    pub(super) entries: u64,
    /// How many positions each row sees, and how many of them lie in either run of its blocks.
    pub(super) visible: u64,
    pub(super) counts: [u64; PAIR_CARDS],
    /// The token of each row, and the row of the pass before whose pick it is.
    pub(super) ids: u64,
    pub(super) sources: u64,
}

/// **A run of a check behind which the head drafts before anybody has read it**, as the card finds the row it goes on from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct HeadBehind<'a> {
    /// The place of the first row's pick among those of the check.
    pub(super) pick: usize,
    /// The position of the first row, and the tokens of all of them.
    pub(super) position: usize,
    pub(super) tokens: &'a [u32],
    /// The row of the pass that stands behind the first row of the run. Those behind the others follow it.
    pub(super) stored: usize,
}

impl HeadBehind<'_> {
    pub(super) fn words(&self) -> [u32; BEHIND_WORDS] {
        let mut words = [0; BEHIND_WORDS];
        let own = [self.pick, self.tokens.len(), self.position, self.stored];
        let own = own.into_iter().map(|word| word as u32);
        let given = self.tokens.iter().skip(1).copied();
        for (to, word) in words.iter_mut().zip(own.chain(given)) {
            *to = word;
        }
        words
    }
}

/// What the choice of positions takes, where a seat's window asks for one.
#[derive(Clone, Copy, Debug)]
struct HeadChoice {
    /// The normed rows the index is asked with, their token tiles, the queries and the weights of their heads.
    asking: u64,
    asking_tiles: u64,
    asked: u64,
    leaning: u64,
    sought: Sought,
    scores: u64,
    stride: usize,
    counts: [u64; PAIR_CARDS],
}

/// The planes of a pass by address. What the next pass of the draft or a later draft reads lies in the kept buffer, and the
/// rest in the card's scratch.
#[derive(Clone, Copy, Debug)]
pub(super) struct HeadPlanes {
    pub(super) turns: [HeadTurn; PASSES],
    /// The runs of the pass [`BEHIND`], [`BEHIND_WORDS`] words each.
    pub(super) behind: u64,
    /// The normed rows of the last pass, which the next one reads as the rows before its own.
    pub(super) row: u64,
    /// A row of zeros, which stands before the first token of a seat.
    pub(super) none: u64,
    /// The last row of a prompt's block, which stands before the first one of the next.
    pub(super) carried: u64,
    powers: u64,
    visits: [u64; 3],
    offsets: u64,
    scripts: u64,
    embeddings: u64,
    joined: u64,
    joined_tiles: u64,
    update: u64,
    streams: u64,
    tiles: u64,
    shortcut: u64,
    shortcut_tiles: u64,
    queries: u64,
    turned: u64,
    stored: [u64; 3],
    choice: Option<HeadChoice>,
    scores: u64,
    latent: u64,
    weights: u64,
    numbers: u64,
    places: u64,
    records: GatheredRecords,
    gathered: u64,
    hidden: u64,
    picks: u64,
    lists: [u64; PAIR_CARDS],
    dots: [u64; PAIR_CARDS],
    runs: [u64; PAIR_CARDS],
    sums: [ExpertSums; PAIR_CARDS],
    attended: u64,
    small_tiles: u64,
    pair: u64,
    reduced: u64,
    wide: u64,
    pub(super) coarse: CoarsePlanes,
    pub(super) bytes: Room,
}

impl HeadPlanes {
    /// The planes for seats of `window` positions.
    pub(super) fn at(base: Room, window: usize) -> Self {
        let (mut kept, mut scratch) = (Shelf(base.kept), Shelf(base.scratch));
        let mut keep = |bytes: usize| kept.take(bytes);
        let read = |words: usize| MOST_READ * words * 4;
        let answered = |words: usize| MOST_ANSWERED * words * 4;
        let tiles =
            |rows: usize, columns: usize| rows.div_ceil(TILE_ROWS) * WIDTH.tile_bytes(columns);
        let (_, expert_tiles) = gathered(MOST_ANSWERED, NEMOCHONK_EXPERTS);
        // In front lies what a pass is done with before its choice of positions, and what it writes first behind it. So the
        // scores of the choice lie in the same place.
        let mut bytes = |count: usize| scratch.take(count);
        let embeddings = bytes(read(STREAM_WORDS));
        let joined = bytes(read(JOINED_WORDS));
        let joined_tiles = bytes(tiles(MOST_READ, JOINED_WORDS));
        let gathered = bytes(expert_tiles * WIDTH.tile_bytes(LATENT_WORDS));
        let hidden = bytes(expert_tiles * WIDTH.tile_bytes(PAIR_WORDS));
        let picks = bytes(answered(GATES * LATENT_WORDS));
        let dots = [(); PAIR_CARDS].map(|()| bytes(MOST_ANSWERED * DOT_BYTES));
        let runs = [(); PAIR_CARDS].map(|()| {
            let parts = ListedAttention::parts(NANO_CHOSEN_POSITIONS);
            bytes(answered(parts * QUERY_WORDS))
        });
        let sums = [(); PAIR_CARDS].map(|()| ExpertSums {
            values: bytes(MOST_ANSWERED * ExpertSums::ROW_BYTES),
            marks: bytes(MOST_ANSWERED * ExpertSums::MARK_BYTES),
        });
        let attended = bytes(answered(QUERY_WORDS));
        let small_tiles = bytes(tiles(MOST_ANSWERED, QUERY_WORDS));
        let pair = bytes(tiles(MOST_ANSWERED, PAIR_WORDS).max(answered(PAIR_WORDS)));
        let reduced = bytes(answered(LATENT_WORDS));
        let wide = bytes(answered(STREAM_WORDS));
        let coarse = CoarsePlanes::at(&mut scratch);
        if window > NANO_CHOSEN_POSITIONS {
            let mut again = Shelf(base.scratch);
            again.take(CHOICE_BYTES);
            scratch.0 = scratch.0.max(again.0);
        }
        let mut bytes = |count: usize| scratch.take(count);
        Self {
            turns: [(); PASSES].map(|()| HeadTurn {
                entries: keep(MOST_READ * ENTRY_BYTES),
                visible: keep(answered(1)),
                counts: [(); PAIR_CARDS].map(|()| keep(answered(1))),
                ids: keep(MOST_READ.max(CHAIN_ROWS) * 4),
                sources: keep(MOST_READ.max(CHAIN_ROWS) * 4),
            }),
            behind: keep(answered(BEHIND_WORDS)),
            row: keep(read(STREAM_WORDS)),
            none: keep(STREAM_WORDS * 4),
            carried: keep(STREAM_WORDS * 4),
            powers: keep(size_of_val(&POWERS)),
            visits: [(); 3].map(|()| keep(align(VISIT_WORDS * 4))),
            offsets: keep(NEMOCHONK_EXPERTS * OWN_EXPERT_BYTES),
            scripts: keep(HEAD_SCRIPTS * SCRIPT_BYTES),
            embeddings,
            joined,
            joined_tiles,
            update: bytes(read(STREAM_WORDS)),
            streams: bytes(stream_bytes(MOST_READ)),
            tiles: bytes(tiles(MOST_READ, STREAM_WORDS)),
            shortcut: bytes(read(STREAM_WORDS)),
            shortcut_tiles: bytes(tiles(MOST_READ, STREAM_WORDS)),
            queries: bytes(answered(QUERY_WORDS)),
            turned: bytes(answered(QUERY_WORDS)),
            stored: [KEPT_WORDS, KEPT_WORDS, NANO_INDEX_COLUMNS].map(|words| bytes(read(words))),
            choice: (window > NANO_CHOSEN_POSITIONS).then(|| {
                let stride = window.next_multiple_of(SCORED_POSITIONS);
                let rows = MOST_ANSWERED + Sought::BEHIND;
                HeadChoice {
                    asking: bytes(answered(STREAM_WORDS)),
                    asking_tiles: bytes(tiles(MOST_ANSWERED, STREAM_WORDS)),
                    asked: bytes(answered(INDEX_WORDS)),
                    leaning: bytes(answered(NANO_INDEX_HEADS)),
                    sought: Sought::Codes {
                        codes: bytes(rows * INDEX_WORDS),
                        factors: bytes(rows * NANO_INDEX_HEADS * 4),
                    },
                    scores: base.scratch,
                    stride,
                    counts: [(); PAIR_CARDS].map(|()| bytes(answered(1))),
                }
            }),
            scores: bytes(answered(NEMOCHONK_EXPERTS)),
            latent: bytes(answered(LATENT_WORDS)),
            weights: bytes(answered(GATES)),
            numbers: bytes(answered(GATES)),
            places: bytes(answered(GATES)),
            records: GatheredRecords {
                ups: bytes(RECORDS_BYTES),
                downs: bytes(RECORDS_BYTES),
                slots: bytes(SLOTS_BYTES),
            },
            gathered,
            hidden,
            picks,
            lists: [(); PAIR_CARDS].map(|()| bytes(MOST_ANSWERED * LIST_BYTES)),
            dots,
            runs,
            sums,
            attended,
            small_tiles,
            pair,
            reduced,
            wide,
            coarse,
            bytes: Room {
                kept: kept.0 - base.kept,
                scratch: scratch.0 - base.scratch,
            },
        }
    }

    /// What the kept buffer holds before the first pass, by address.
    pub(super) fn constants(&self, head: &HeadLayer) -> Vec<(u64, Vec<u8>)> {
        // One stream stands for the residual row, and the other two are never read.
        let one = [1_f32, 0., 0.];
        let same = [1_f32, 0., 0., 0., 1., 0., 0., 0., 1.];
        let start = [[0.; 12].as_slice(), &one, &one].concat();
        let behind = [same.as_slice(), &one, &one, &one].concat();
        let little = |words: Vec<f32>| words.into_iter().flat_map(f32::to_le_bytes).collect();
        let powers = POWERS.iter().flat_map(|word| word.to_le_bytes());
        let [first, second, third] = self.visits;
        vec![
            (self.none, vec![0; STREAM_WORDS * 4]),
            (self.powers, powers.collect()),
            (first, little(start)),
            (second, little(behind.clone())),
            (third, little(behind)),
            (self.offsets, head.offsets()),
        ]
    }

    /// The rows that the answer of row `row` lies in, as the row before the next token of its seat.
    pub(super) const fn answer(&self, row: usize) -> u64 {
        self.row + (row * STREAM_WORDS * 4) as u64
    }

    /// Where the positions lie that the index chose for the first row of the last pass, and how many they are, by run.
    #[cfg(test)]
    pub(super) fn chosen(&self) -> Option<[(u64, u64); PAIR_CARDS]> {
        let choice = self.choice?;
        Some([0, 1].map(|run| (self.lists[run], choice.counts[run])))
    }
}

/// The normed embedding of each row beside the normed row before it.
pub(super) fn joined_rows(
    embeddings: u64,
    entries: u64,
    gains: u64,
    to: u64,
    rows: usize,
) -> io::Result<Dispatch> {
    let arguments = vec![
        (0x00, embeddings),
        (0x08, entries),
        (0x10, gains),
        (0x18, to),
    ];
    packet(Program::NanoHeadJoin, rows * 2, arguments)
}

/// Everything the packets of a pass are made from.
pub(super) struct HeadBench<'a> {
    pub(super) head: &'a HeadLayer,
    pub(super) planes: &'a HeadPlanes,
    pub(super) embedding: &'a EmbeddingRows,
    pub(super) vocabulary: &'a Vocabulary,
    /// Where the rows of all seats begin.
    pub(super) homes: HeadHomes,
    /// The host's page of the picks, and that of the pass before.
    pub(super) page: u64,
    pub(super) before: u64,
    /// A word a row, not zero once a value of it is no number.
    pub(super) fault: u64,
    /// The number of the script among [`HEAD_SCRIPTS`].
    pub(super) slot: usize,
    pub(super) form: HeadForm,
}

/// The packets of a pass, and what the card holds before they run, by address.
pub(super) struct WrittenPass {
    pub(super) script: Script,
    pub(super) records: [(u64, Vec<u8>); 2],
}

/// The script under way.
struct Desk {
    script: Script,
    parts: ProductParts,
    sheet: Sheet,
}

/// What a product reads: FP32 rows, and their token tiles.
#[derive(Clone, Copy)]
struct Fed {
    rows: u64,
    tiles: u64,
}

impl HeadBench<'_> {
    /// One matrix over the first `rows` rows of the pass, from their token tiles where the matrix unit takes its type.
    fn product(
        &self,
        desk: &mut Desk,
        matrix: ProductMatrix,
        fed: Fed,
        (rows, to): (usize, u64),
    ) -> io::Result<Option<Dispatch>> {
        let to = close(to, matrix.rows);
        if coded(&matrix) {
            return desk.parts.over(&[matrix], fed.tiles, rows, to);
        }
        let from = close(fed.rows, matrix.columns);
        over_rows(&mut desk.sheet, &[matrix], rows, from, to, false)
    }

    fn visit(
        &self,
        (which, rows): (usize, usize),
        change: Change,
        gain: u64,
        shortcut: Option<u64>,
        copies: ReadCopies,
    ) -> io::Result<Dispatch> {
        let own = self.planes;
        let read = |to: u64, gain: u64| Read { to, gain };
        Visit {
            streams: own.streams,
            update: own.update,
            change,
            read: read(own.row, gain),
            shortcut: shortcut.map(|gain| read(own.shortcut, gain)),
            constants: own.visits[which],
            fault: self.fault,
            rows,
        }
        .stepped(copies, 0)
    }

    /// The attention of the answered rows over both runs of their seats' blocks, and the join of the two.
    fn attention(&self) -> io::Result<Vec<Vec<Dispatch>>> {
        let (own, form) = (self.planes, self.form);
        let counts = match own.choice.filter(|_| form.chosen) {
            Some(choice) => choice.counts,
            None => own.turns[form.pass].counts,
        };
        let run = |run: usize| {
            ListedAttention {
                queries: own.turned,
                home: self.homes.runs[run],
                listed: Listed {
                    // The positions of either run have the same numbers in their order.
                    lists: own.lists[if form.chosen { run } else { 0 }],
                    stride: LIST_BYTES,
                    counts: counts[run],
                },
                dots: own.dots[run],
                to: own.sums[run],
                rows: form.answered,
                longest: form.longest,
                runs: Some(own.runs[run]),
            }
            .stages()
        };
        let stages = run(0)?.into_iter().zip(run(1)?);
        let mut stages = stages.map(|(one, two)| vec![one, two]).collect::<Vec<_>>();
        let tiles = if coded(&self.head.output) {
            own.small_tiles
        } else {
            0
        };
        let heads = (own.attended, tiles);
        let [first, second] = own.sums;
        stages.push(vec![folded(
            first,
            Some(second),
            heads,
            own.powers,
            form.answered,
        )?]);
        Ok(stages)
    }

    /// The four stages of the experts behind the route.
    fn experts(&self) -> io::Result<[Dispatch; 4]> {
        let (own, rows) = (self.planes, self.form.answered);
        let ProductPair { up, down } = self.head.expert;
        let gather = StepGather {
            picks: own.numbers,
            own: own.offsets,
            records: own.records,
            places: own.places,
            first: 0,
            count: NEMOCHONK_EXPERTS,
            rows,
            down_rows: WIDTH.record_rows(),
        };
        let (count, tiles) = gathered(rows, NEMOCHONK_EXPERTS);
        let latents = up.tiles(own.gathered, WIDTH);
        let from = SourceRows {
            address: own.latent,
            stride: LATENT_WORDS,
            list: Some(own.records.slots),
            slots: tiles * TILE_ROWS,
        };
        let records = |address: u64| Records {
            address,
            count,
            by_part: false,
        };
        let leaves = Leaves::Rows {
            stride: LATENT_WORDS,
        };
        Ok([
            gather.packet()?,
            quantized(&from, latents)?,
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
                own.picks,
                records(own.records.downs),
                leaves,
            )?,
        ])
    }

    /// The packets of the pass up to the picks of the answered rows.
    ///
    /// # Errors
    ///
    /// A form of no or too many rows, or a product no program takes.
    pub(super) fn script(&self) -> io::Result<WrittenPass> {
        let (own, head, form) = (self.planes, self.head, self.form);
        let HeadForm {
            pass,
            rows,
            answered,
            chosen,
            ..
        } = form;
        let choice = own.choice.filter(|_| chosen);
        if pass >= PASSES
            || self.slot >= HEAD_SCRIPTS
            || answered > MOST_ANSWERED
            || !(answered.max(1)..=MOST_READ).contains(&rows)
            || chosen != choice.is_some()
        {
            return Err(refused("a pass of the head over no or too many rows"));
        }
        let parts = own.scripts + (self.slot * SCRIPT_BYTES) as u64;
        let sheet = parts + PART_BYTES as u64;
        let mut desk = Desk {
            script: Script::default(),
            parts: ProductParts::at(parts, PARTS, WIDTH),
            sheet: Sheet::at(sheet),
        };
        let HeadTurn {
            entries,
            visible,
            counts,
            ids,
            sources,
        } = own.turns[pass];
        let gains = head.gains;
        // The tokens, their embeddings, and the row before each beside them.
        if pass == BEHIND {
            let [first, second] = counts;
            let words = [
                own.behind,
                self.before,
                entries,
                visible,
                first,
                second,
                sources,
            ];
            let arguments = words.iter().enumerate().map(|(at, word)| (at * 8, *word));
            desk.script.stage([packet(
                Program::NanoHeadKept,
                answered,
                arguments.collect(),
            )?]);
        }
        if (1..TURNS).contains(&pass) || pass == BEHIND {
            desk.script.stage([chain_ids_dispatch(
                ids,
                sources,
                self.before,
                self.page,
                rows,
                rows,
                NANO.vocabulary,
            )]);
        }
        let program = self.embedding.program;
        let program = program.ok_or_else(|| refused("no program for the stored embeddings"))?;
        let table = (self.embedding.address, self.embedding.stride);
        desk.script
            .stage([embedded(program, ids, table, own.embeddings, rows)?]);
        desk.script.stage([joined_rows(
            own.embeddings,
            entries,
            gains.joined,
            own.joined,
            rows,
        )?]);
        let from = SourceRows {
            address: own.joined,
            stride: JOINED_WORDS,
            list: None,
            slots: rows,
        };
        let joined = TokenTiles {
            address: own.joined_tiles,
            columns: JOINED_WORDS,
            width: WIDTH,
        };
        if coded(&head.enter) {
            desk.script.stage([quantized(&from, joined)?]);
        }
        let fed = Fed {
            rows: own.joined,
            tiles: own.joined_tiles,
        };
        let entered = self.product(&mut desk, head.enter, fed, (rows, own.update))?;
        desk.script.stage(entered);
        let tiles = ReadCopies {
            tiles: [own.tiles, 0],
            row: 0,
            shortcut: own.shortcut_tiles,
        };
        let shortcut = (answered > 0).then_some(gains.shortcut);
        desk.script.stage([self.visit(
            (0, rows),
            Change::Start,
            gains.attention,
            shortcut,
            tiles,
        )?]);

        // The first products of the layer, over the row before the attention.
        let row = Fed {
            rows: own.row,
            tiles: own.tiles,
        };
        let shortcut = Fed {
            rows: own.shortcut,
            tiles: own.shortcut_tiles,
        };
        let [query, stored @ ..] = head.inputs;
        let [router, narrow] = head.choosing;
        if let Some(choice) = choice {
            desk.script
                .stage([normed(own.row, gains.asking, choice.asking, answered)?]);
        }
        let mut stage = Vec::with_capacity(8);
        for (matrix, to) in stored.into_iter().zip(own.stored) {
            stage.extend(self.product(&mut desk, matrix, row, (rows, to))?);
        }
        let store = StepStore {
            codes: own.stored,
            norm: gains.stored,
            entries,
            shape: CacheBlock::HEAD,
            ordinal: 0,
            fault: self.fault,
            rows,
        }
        .packet()?;
        if answered == 0 {
            desk.script.stage(stage);
            desk.script.stage([store]);
            return self.written(desk, [parts, sheet]);
        }
        for (matrix, fed, to) in [
            (query, row, own.queries),
            (router, shortcut, own.scores),
            (narrow, shortcut, own.latent),
        ] {
            stage.extend(self.product(&mut desk, matrix, fed, (answered, to))?);
        }
        if let Some(choice) = choice {
            stage.extend(self.product(&mut desk, head.leaning, row, (answered, choice.leaning))?);
            if coded(&head.asked) {
                let from = SourceRows {
                    address: choice.asking,
                    stride: STREAM_WORDS,
                    list: None,
                    slots: answered,
                };
                let to = head.asked.tiles(choice.asking_tiles, WIDTH);
                stage.push(quantized(&from, to)?);
            }
        }
        desk.script.stage(stage);
        let route = StepRoute {
            scores: own.scores,
            corrections: gains.corrections,
            lists: None,
            weights: own.weights,
            picks: own.numbers,
            fault: self.fault,
            powers: own.powers,
            rows: answered,
        };
        let listing = match choice {
            None => Some(ordered(entries, own.lists[0], CacheBlock::HEAD, answered)?),
            Some(choice) => {
                let asking = Fed {
                    rows: choice.asking,
                    tiles: choice.asking_tiles,
                };
                self.product(&mut desk, head.asked, asking, (answered, choice.asked))?
            }
        };
        let first = [
            store,
            turned(own.queries, own.turned, (HEADS, KEPT_WORDS), answered)?,
            route.packet()?,
        ];
        desk.script.stage(first.into_iter().chain(listing));
        // The choice and the attention, and the experts beside them.
        let mut experts = self.experts()?.into_iter();
        if let Some(own) = choice {
            let sought = own.sought.packet(own.asked, own.leaning, answered)?;
            desk.script
                .stage([sought].into_iter().chain(experts.next()));
            let lists = [0, 1].map(|run| Listed {
                lists: self.planes.lists[run],
                stride: LIST_BYTES,
                counts: own.counts[run],
            });
            #[cfg(test)]
            let shared = own.scores..own.scores + CHOICE_BYTES as u64;
            #[cfg(test)]
            desk.script.stage(spoiled::over(1, shared.clone())?);
            let at_once = chosen_at_once(own.stride, answered);
            for first in (0..answered).step_by(at_once) {
                let choice = Choice {
                    index: self.homes.index,
                    entries: entries + (first * ENTRY_BYTES) as u64,
                    seen: SeatsSeen::SeatEach,
                    sought: own.sought.behind(first),
                    scores: own.scores,
                    stride: own.stride,
                    visible: past(self.planes.turns[pass].visible, first),
                    lists: lists.map(|lists| lists.behind(first)),
                    parts: [CacheBlock::HEAD; PAIR_CARDS],
                    fault: past(self.fault, first),
                    rows: at_once.min(answered - first),
                };
                desk.script.choose(&choice, first)?;
            }
            #[cfg(test)]
            desk.script.stage(spoiled::over(1, shared)?);
        }
        for stage in self.attention()? {
            desk.script.stage(stage.into_iter().chain(experts.next()));
        }
        let attended = Fed {
            rows: own.attended,
            tiles: own.small_tiles,
        };
        let output = self.product(&mut desk, head.output, attended, (answered, own.update))?;
        desk.script.stage(output);
        let tiles = ReadCopies {
            tiles: [own.tiles, 0],
            row: 0,
            shortcut: 0,
        };
        let change = Change::Update { second: None };
        desk.script
            .stage([self.visit((1, answered), change, gains.shared, None, tiles)?]);

        // The shared pair beside the reduction of the experts.
        let reduction = StepReduction {
            picks: own.picks,
            places: own.places,
            weights: own.weights,
            output: own.reduced,
            gain: gains.routed,
            fault: self.fault,
            rows: answered,
        };
        let small = if coded(&head.widen) {
            own.small_tiles
        } else {
            0
        };
        let [up, down] = self.shared(&mut desk, row)?;
        desk.script
            .stage([reduction.packet(small)?].into_iter().chain(up));
        let reduced = Fed {
            rows: own.reduced,
            tiles: own.small_tiles,
        };
        let widened = self.product(&mut desk, head.widen, reduced, (answered, own.wide))?;
        desk.script.stage(widened.into_iter().chain(down));
        let change = Change::Update {
            second: Some(own.wide),
        };
        desk.script
            .stage([self.visit((2, answered), change, gains.answer, None, tiles)?]);
        let pick = CoarsePick {
            vocabulary: self.vocabulary,
            planes: own.coarse,
            readouts: own.row,
            page: self.page,
            rows: answered,
        };
        for packet in pick.stages()? {
            desk.script.stage([packet]);
        }
        self.written(desk, [parts, sheet])
    }

    /// The pass with the bytes of its records, which go to `places`.
    fn written(&self, desk: Desk, places: [u64; 2]) -> io::Result<WrittenPass> {
        let [parts, sheet] = [desk.parts.bytes(), desk.sheet.bytes()];
        if parts.len() > PART_BYTES || sheet.len() > SCRIPT_BYTES - PART_BYTES {
            return Err(refused("a pass of the head of too many products"));
        }
        Ok(WrittenPass {
            script: desk.script,
            records: [(places[0], parts), (places[1], sheet)],
        })
    }

    /// The shared pair over the answered rows.
    fn shared(&self, desk: &mut Desk, row: Fed) -> io::Result<[Option<Dispatch>; 2]> {
        let (own, rows) = (self.planes, self.form.answered);
        let ProductPair { up, down } = self.head.shared;
        if coded(&up) && coded(&down) {
            return Ok([
                desk.parts.activated(up, row.tiles, rows, own.pair)?,
                desk.parts
                    .over(&[down], own.pair, rows, close(own.update, down.rows))?,
            ]);
        }
        let (from, to) = (close(row.rows, up.columns), close(own.pair, up.rows));
        let up = over_rows(&mut desk.sheet, &[up], rows, from, to, true)?;
        let to = close(own.update, down.rows);
        let from = close(own.pair, down.columns);
        Ok([
            up,
            over_rows(&mut desk.sheet, &[down], rows, from, to, false)?,
        ])
    }
}
