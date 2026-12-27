// =============================================================================
// File: head.rs
// Description: NemoChonk Nano's own prediction head on one card: its matrices, the planes of a pass, and the packets that read rows into the rings of their seats and draft a token behind the last row of each.
// Example: let script = HeadBench { head: &head, planes: &planes, form, .. }.script()?;
// =============================================================================

//! The head is one more routed layer behind the target's last one, over one residual row instead of three streams
//! (`tenta_schedule::nemochonk::mtp_hidden` is the definition). It reads the embedding of a token beside the normed row the
//! target left before it, and its own normed row goes to the target's vocabulary matrix.
//!
//! **A pass** reads rows of several seats. All of them leave a key and a value in the ring of their seat, and the first
//! [`HeadForm::answered`] ones, the last of each seat, also attend, take their experts and answer. The next pass of a draft
//! reads the token those rows picked and the rows themselves, both where this pass has left them.
//!
//! **A ring** holds [`NANO_CHOSEN_POSITIONS`] rows, as many as a row may see, in half precision. The head's attention knows
//! no positions, so a row needs no more than the place it takes and how many places are filled. The index of the file is
//! not read: it would pick among more rows than a ring has. A row does not see the [`AHEAD_ROWS`] places after its own: once the ring
//! has gone round, they hold what the draft before guessed and the target did not take.
//!
//! **The products** read 16-bit codes on the matrix unit as a coded step of the target does, and a matrix whose type has no
//! such program, the router among them, reads FP32 rows. A row has the same bits alone and beside any others.

use super::coarse::{CoarsePick, CoarsePlanes, Vocabulary};
use super::matrix::{
    CodeWidth, Leaves, PART_WORDS, ProductParts, Records, SourceRows, TILE_ROWS, TokenTiles,
    quantized, recorded_products,
};
use super::plan::{Lines, ProductMatrix, ProductPair, Sheet, TILE_RECORD, TileStorage, over_rows};
use super::rows::{
    Change, ExpertSums, POWERS, Read, ReadCopies, StepReduction, VISIT_WORDS, Visit, folded,
    stream_bytes,
};
use super::script::{Room, Script, Shelf};
use super::sparse::{DOT_BYTES, HEADS, NANO_CHOSEN_POSITIONS, NANO_SUM_RUN, turned};
use super::step::{
    GatheredRecords, MOST_STEP_SEATS, OWN_EXPERT_BYTES, RECORDS_BYTES, SLOTS_BYTES, StepGather,
    StepRoute, embedded, gathered,
};
use super::tables::align;
use super::target::EmbeddingRows;
use super::{GATES, LATENT_WORDS, NANO, PAIR_WORDS, QUERY_WORDS, STREAM_WORDS, other, refused};
use crate::kernels::program::{Dispatch, Program};
use crate::kernels::schedule::{CHAIN_ROWS, chain_ids_dispatch};
use std::io;
use tenta_execution_artifact::{NEMOCHONK_EXPERTS, NanoMtpHead, NanoRowGeometry};
use tenta_pool_runtime::head_drafts::{AHEAD_ROWS, READ_ROWS};

const WIDTH: CodeWidth = CodeWidth::Int16;
/// The most rows a pass reads into the rings, and the most it answers.
pub(super) const MOST_READ: usize = 256;
pub(super) const MOST_ANSWERED: usize = MOST_STEP_SEATS;
/// The most passes of one draft.
pub(super) const TURNS: usize = 5;
// `NanoHeadDots` hides these places from a row: it draws them, and the length of a ring, from the forge's own constants.
const _: () = assert!(AHEAD_ROWS == 8 && READ_ROWS == NANO_CHOSEN_POSITIONS);
const _: () = assert!(TURNS <= AHEAD_ROWS + 1);
/// Words the head reads: an embedding, and the row before it.
const JOINED_WORDS: usize = 2 * STREAM_WORDS;
/// Words of a key or of a value, and the bytes of one in a ring.
const KEPT_WORDS: usize = QUERY_WORDS / HEADS;
const KEPT_BYTES: usize = KEPT_WORDS * 2;
/// Bytes of a seat's ring: its keys, then its values.
pub(super) const RING_BYTES: usize = 2 * NANO_CHOSEN_POSITIONS * KEPT_BYTES;
/// Bytes of a row's entry, which `NanoHeadJoin`, `NanoHeadStore`, `NanoHeadDots` and `NanoHeadSums` read.
pub(super) const HEAD_ENTRY_BYTES: usize = 32;
/// Places of a ring one wave of the dots takes.
pub(super) const DOT_PLACES: usize = 64;
/// The most products of a script, and the bytes of its records: those, and the FP32 tiles behind them.
const PARTS: usize = 128;
const PART_BYTES: usize = PARTS * PART_WORDS * 4;
const TILES: usize = 128;
const SCRIPT_BYTES: usize = PART_BYTES + TILES * TILE_RECORD * 4;
/// The scripts whose records the card keeps.
pub(super) const HEAD_SCRIPTS: usize = 16;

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
}

/// The head of a file where its image lies on a card.
pub(super) struct HeadLayer {
    /// From the joined row to the residual one.
    enter: ProductMatrix,
    /// Query, key and value.
    inputs: [ProductMatrix; 3],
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
            ],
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
    /// Its number in the draft.
    pub(super) turn: usize,
    pub(super) rows: usize,
    /// How many of them attend and answer. They come first.
    pub(super) answered: usize,
    /// The most places of its ring one of those sees.
    pub(super) seen: usize,
}

/// What the host says of the rows of one pass.
#[derive(Clone, Copy, Debug)]
pub(super) struct HeadTurn {
    /// The entry of each row.
    pub(super) entries: u64,
    /// How many places of its ring each row sees.
    pub(super) counts: u64,
    /// The token of each row, and the row of the pass before whose pick it is.
    pub(super) ids: u64,
    pub(super) sources: u64,
}

/// The planes of a pass by address. What the next pass of the draft or a later draft reads lies in the kept buffer, and the
/// rest in the card's scratch.
#[derive(Clone, Copy, Debug)]
pub(super) struct HeadPlanes {
    pub(super) turns: [HeadTurn; TURNS],
    /// The normed rows of the last pass, which the next one reads as the rows before its own.
    pub(super) row: u64,
    /// A row of zeros, which stands before the first token of a seat.
    pub(super) none: u64,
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
    stored: [u64; 2],
    scores: u64,
    latent: u64,
    weights: u64,
    numbers: u64,
    places: u64,
    records: GatheredRecords,
    gathered: u64,
    hidden: u64,
    picks: u64,
    dots: u64,
    runs: u64,
    sums: ExpertSums,
    attended: u64,
    small_tiles: u64,
    pair: u64,
    reduced: u64,
    wide: u64,
    pub(super) coarse: CoarsePlanes,
    pub(super) bytes: Room,
}

impl HeadPlanes {
    pub(super) fn at(base: Room) -> Self {
        let (mut kept, mut scratch) = (Shelf(base.kept), Shelf(base.scratch));
        let mut keep = |bytes: usize| kept.take(bytes);
        let mut bytes = |count: usize| scratch.take(count);
        let read = |words: usize| MOST_READ * words * 4;
        let answered = |words: usize| MOST_ANSWERED * words * 4;
        let tiles =
            |rows: usize, columns: usize| rows.div_ceil(TILE_ROWS) * WIDTH.tile_bytes(columns);
        let (_, expert_tiles) = gathered(MOST_ANSWERED, NEMOCHONK_EXPERTS);
        Self {
            turns: [(); TURNS].map(|()| HeadTurn {
                entries: keep(MOST_READ * HEAD_ENTRY_BYTES),
                counts: keep(read(1)),
                ids: keep(MOST_READ.max(CHAIN_ROWS) * 4),
                sources: keep(MOST_READ.max(CHAIN_ROWS) * 4),
            }),
            row: keep(read(STREAM_WORDS)),
            none: keep(STREAM_WORDS * 4),
            powers: keep(size_of_val(&POWERS)),
            visits: [(); 3].map(|()| keep(align(VISIT_WORDS * 4))),
            offsets: keep(NEMOCHONK_EXPERTS * OWN_EXPERT_BYTES),
            scripts: keep(HEAD_SCRIPTS * SCRIPT_BYTES),
            embeddings: bytes(read(STREAM_WORDS)),
            joined: bytes(read(JOINED_WORDS)),
            joined_tiles: bytes(tiles(MOST_READ, JOINED_WORDS)),
            update: bytes(read(STREAM_WORDS)),
            streams: bytes(stream_bytes(MOST_READ)),
            tiles: bytes(tiles(MOST_READ, STREAM_WORDS)),
            shortcut: bytes(read(STREAM_WORDS)),
            shortcut_tiles: bytes(tiles(MOST_READ, STREAM_WORDS)),
            queries: bytes(answered(QUERY_WORDS)),
            turned: bytes(answered(QUERY_WORDS)),
            stored: [(); 2].map(|()| bytes(read(KEPT_WORDS))),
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
            gathered: bytes(expert_tiles * WIDTH.tile_bytes(LATENT_WORDS)),
            hidden: bytes(expert_tiles * WIDTH.tile_bytes(PAIR_WORDS)),
            picks: bytes(answered(GATES * LATENT_WORDS)),
            dots: bytes(MOST_ANSWERED * DOT_BYTES),
            runs: bytes(answered(NANO_CHOSEN_POSITIONS / NANO_SUM_RUN * QUERY_WORDS)),
            sums: ExpertSums {
                values: bytes(MOST_ANSWERED * ExpertSums::ROW_BYTES),
                marks: bytes(MOST_ANSWERED * ExpertSums::MARK_BYTES),
            },
            attended: bytes(answered(QUERY_WORDS)),
            small_tiles: bytes(tiles(MOST_ANSWERED, QUERY_WORDS)),
            pair: bytes(tiles(MOST_ANSWERED, PAIR_WORDS).max(answered(PAIR_WORDS))),
            reduced: bytes(answered(LATENT_WORDS)),
            wide: bytes(answered(STREAM_WORDS)),
            coarse: CoarsePlanes::at(&mut scratch),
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
}

/// The entry of a row: the normed row before it, the ring of its seat, and the place it takes there.
pub(super) fn head_entry(
    before: u64,
    ring: u64,
    place: usize,
) -> io::Result<[u8; HEAD_ENTRY_BYTES]> {
    if place >= NANO_CHOSEN_POSITIONS {
        return Err(refused("a place past the ring of the head"));
    }
    let mut entry = [0; HEAD_ENTRY_BYTES];
    entry[..8].copy_from_slice(&before.to_le_bytes());
    entry[8..16].copy_from_slice(&ring.to_le_bytes());
    entry[16..24].copy_from_slice(&(place as u64).to_le_bytes());
    Ok(entry)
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

/// The key and the value of each row into the place of its ring.
pub(super) fn stored_rows(
    [keys, values]: [u64; 2],
    entries: u64,
    rows: usize,
) -> io::Result<Dispatch> {
    let arguments = vec![(0x00, keys), (0x08, values), (0x10, entries)];
    packet(Program::NanoHeadStore, rows, arguments)
}

/// The attention of rows over the filled places of their rings.
#[derive(Clone, Copy, Debug)]
pub(super) struct RingAttention {
    /// Turned queries.
    pub(super) queries: u64,
    pub(super) entries: u64,
    /// How many places each row sees.
    pub(super) counts: u64,
    /// [`DOT_BYTES`] a row, and [`QUERY_WORDS`] a row and run of its sums.
    pub(super) dots: u64,
    pub(super) runs: u64,
    pub(super) to: ExpertSums,
    pub(super) rows: usize,
    /// The most places one of them sees.
    pub(super) seen: usize,
}

impl RingAttention {
    /// The dots, the weights, the runs of the sums and the sums. Each waits for the one before it.
    pub(super) fn packets(&self) -> io::Result<[Dispatch; 4]> {
        if !(1..=NANO_CHOSEN_POSITIONS).contains(&self.seen) {
            return Err(refused("rows that see no or too many places of a ring"));
        }
        let rows = self.rows;
        let waves = self.seen.div_ceil(DOT_PLACES).next_power_of_two();
        let runs = self.seen.div_ceil(NANO_SUM_RUN).next_power_of_two();
        let log = |parts: usize| (0x20, u64::from(parts.trailing_zeros()));
        let dots = vec![
            (0x00, self.queries),
            (0x08, self.entries),
            (0x10, self.counts),
            (0x18, self.dots),
            log(waves),
        ];
        let shares = vec![
            (0x00, self.dots),
            (0x08, self.counts),
            (0x10, self.to.marks),
        ];
        let sums = vec![
            (0x00, self.entries),
            (0x08, self.counts),
            (0x10, self.dots),
            (0x18, self.runs),
            log(runs),
        ];
        let added = vec![
            (0x00, self.runs),
            (0x08, runs as u64),
            (0x10, self.to.values),
        ];
        Ok([
            packet(Program::NanoHeadDots, rows * waves, dots)?,
            packet(Program::NanoSparseShares, rows * HEADS / 2, shares)?,
            packet(Program::NanoHeadSums, rows * runs * 2, sums)?,
            packet(Program::NanoSparseJoin, rows * HEADS, added)?,
        ])
    }
}

/// Everything the packets of a pass are made from.
pub(super) struct HeadBench<'a> {
    pub(super) head: &'a HeadLayer,
    pub(super) planes: &'a HeadPlanes,
    pub(super) embedding: &'a EmbeddingRows,
    pub(super) vocabulary: &'a Vocabulary,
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

    /// The rows that attend over the rings of their seats.
    fn attention(&self) -> io::Result<[Dispatch; 5]> {
        let (own, form) = (self.planes, self.form);
        let turn = own.turns[form.turn];
        let ring = RingAttention {
            queries: own.turned,
            entries: turn.entries,
            counts: turn.counts,
            dots: own.dots,
            runs: own.runs,
            to: own.sums,
            rows: form.answered,
            seen: form.seen,
        };
        let [dots, shares, sums, added] = ring.packets()?;
        let tiles = if coded(&self.head.output) {
            own.small_tiles
        } else {
            0
        };
        let heads = (own.attended, tiles);
        let folded = folded(own.sums, None, heads, own.powers, form.answered)?;
        Ok([dots, shares, sums, added, folded])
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
            turn,
            rows,
            answered,
            seen,
        } = form;
        if turn >= TURNS
            || self.slot >= HEAD_SCRIPTS
            || !(1..=MOST_ANSWERED).contains(&answered)
            || !(answered..=MOST_READ).contains(&rows)
            || !(1..=NANO_CHOSEN_POSITIONS).contains(&seen)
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
            ids,
            sources,
            ..
        } = own.turns[turn];
        let gains = head.gains;
        // The tokens, their embeddings, and the row before each beside them.
        if turn > 0 {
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
        let shortcut = Some(gains.shortcut);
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
        let [query, key, value] = head.inputs;
        let [router, narrow] = head.choosing;
        let mut stage = Vec::with_capacity(5);
        for (matrix, fed, to) in [
            (query, row, (answered, own.queries)),
            (key, row, (rows, own.stored[0])),
            (value, row, (rows, own.stored[1])),
            (router, shortcut, (answered, own.scores)),
            (narrow, shortcut, (answered, own.latent)),
        ] {
            stage.extend(self.product(&mut desk, matrix, fed, to)?);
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
        desk.script.stage([
            stored_rows(own.stored, entries, rows)?,
            turned(own.queries, own.turned, (HEADS, KEPT_WORDS), answered)?,
            route.packet()?,
        ]);
        // The attention, and the experts beside it.
        let mut experts = self.experts()?.into_iter();
        for packet in self.attention()? {
            desk.script
                .stage([packet].into_iter().chain(experts.next()));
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
        let records = [desk.parts.bytes(), desk.sheet.bytes()];
        if records[0].len() > PART_BYTES || records[1].len() > SCRIPT_BYTES - PART_BYTES {
            return Err(refused("a pass of the head of too many products"));
        }
        let [parts_bytes, sheet_bytes] = records;
        Ok(WrittenPass {
            script: desk.script,
            records: [(parts, parts_bytes), (sheet, sheet_bytes)],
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
