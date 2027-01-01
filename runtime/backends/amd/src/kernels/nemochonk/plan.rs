// =============================================================================
// File: plan.rs
// Description: The packets of a NemoChonk prompt block and of a one-token step, from card addresses alone.
// Example: let stages = pair_stages(rows, buffers, &pair, &mut sheet)?;
// =============================================================================

//! A stage is a list of packets that may run beside each other. The first packet of a stage waits for every
//! packet before it. No function here reads or writes a card.

use super::rows::READ_BEHIND;
use super::seats::ENTRY_BYTES;
use super::single;
use super::sparse::NANO_CHOSEN_POSITIONS;
use super::step::StepNorm;
use super::{BLOCK_ROWS, GATES, LATENT_WORDS, PAIR_WORDS, STREAM_WORDS, refused};
use crate::kernels::program::{Dispatch, MAX_DISPATCHES, NANO_BF16_ROWS, Program};
use crate::kernels::qwen::{ElementwiseOp, elementwise_arguments};
use std::cmp::Ordering;
use std::io;
use std::ops::Range;
use tenta_schedule::routed::RoutedOrder;

pub(super) type Stages = Vec<Vec<Dispatch>>;

/// The matrix rows every count is a multiple of, which are those of a wave of `nano_expert_tiles` and `nano_wide_tiles`, and
/// the ones of a group of `nano_product_tiles`.
const TILE_ROWS: usize = 4;
const GROUP_ROWS: usize = 32;
/// The most token rows of a tile, and those its narrow loop takes. A record has this many words and counts its inputs in
/// units of this many bytes.
const WIDE_TOKENS: usize = 16;
pub(super) const TILE_TOKENS: usize = 8;
pub(super) const TILE_RECORD: usize = 16;
const INPUT_UNIT: usize = 1024;
const _: () = assert!(HIDDEN_WORDS * 4 / INPUT_UNIT <= u16::MAX as usize);
const _: () = assert!(INPUT_WORDS * 4 / INPUT_UNIT <= u16::MAX as usize);
/// Matrix columns of one turn of the tile programs.
const TURN_COLUMNS: usize = 256;
/// The most tiles of one launch, up and down: the experts' and the shared pair's. The last tile of each of the
/// 512 experts may hold one row.
pub(super) const TILE_LIMIT: usize = 2
    * ((GATES * BLOCK_ROWS + (WIDE_TOKENS - 1) * tenta_execution_artifact::NEMOCHONK_EXPERTS)
        / WIDE_TOKENS
        + BLOCK_ROWS.div_ceil(WIDE_TOKENS));
/// Bit 31 of the product's type word: store the activation of the row sum.
const ACTIVATED: u64 = 1 << 63;

/// FP32 words of a card's results. Every pick of a routed block may lie on one card, the shared rows beside them.
pub(super) const RESULT_WORDS: usize = BLOCK_ROWS * (STREAM_WORDS + GATES * LATENT_WORDS);
/// The word of a card's results in host memory that a choice of positions sets once a score of its first row is no number,
/// and behind it those of the others. They lie behind all results and stay zero as long as the target answers.
pub(super) const FAULT: usize = RESULT_WORDS;
/// The words of a card's results in host memory.
pub(super) const LANDED_WORDS: usize = RESULT_WORDS + BLOCK_ROWS;
/// The first positions in order come first, the list of a row that sees no others. Then up to 4,096 words a row.
pub(super) const INPUT_WORDS: usize = NANO_CHOSEN_POSITIONS + BLOCK_ROWS * 4096;
/// Where the entry of the launch's seat lies, behind what a program may read past the last row, and the bytes of it all.
pub(super) const ENTRY_AT: usize = INPUT_WORDS * 4 + READ_BEHIND;
pub(super) const INPUT_BYTES: usize = ENTRY_AT + ENTRY_BYTES;
const _: () = assert!(BLOCK_ROWS * (LATENT_WORDS + STREAM_WORDS) <= BLOCK_ROWS * 4096);
/// Activations of one launch: every pick of a row may lie on one card, its shared pair beside them.
pub(super) const HIDDEN_WORDS: usize = BLOCK_ROWS * (GATES + 1) * PAIR_WORDS;

/// Heads of a recurrent layer. Each has one decay.
pub(super) const DECAYS: usize = 24;
/// Heads that stay together on a card: their 256 delta words fill a turn of the output product and a group of the
/// gate, and a tile of four matrix rows holds one strength of each.
pub(super) const HEAD_UNIT: usize = 4;
/// Words of a query or a key of one head, and of a value, which is also the head's part of a delta row.
pub(super) const KEY_WORDS: usize = 128;
pub(super) const HEAD_WORDS: usize = 64;
/// Rows of one wave of the convolution (`SLICE_ROWS` of its generator), and value words of one group of the delta rule.
const MIX_ROWS: usize = 32;
const DELTA_VALUES: usize = 8;
/// Rows of a seat that the convolution and the delta rule take at a time, a whole number of [`MIX_ROWS`]. The convolved
/// rows of a part lie in the one of two places its neighbours do not use, so they never leave the card's cache, and the
/// convolution of a part runs beside the delta rule of the part before it.
pub(super) const PART_ROWS: usize = 512;
/// Rows of which a cut between two launches of the projections takes a whole number: the most of one record of a product.
const PRODUCT_ROWS: usize = 128;
/// Bands of all heads in q, k, v, beta and gate, and the words of a head in each band.
pub(super) const HEAD_BANDS: [(usize, usize); 5] = [
    (1, KEY_WORDS),
    (3, KEY_WORDS),
    (3, HEAD_WORDS),
    (3, 1),
    (1, HEAD_WORDS),
];
/// Words of one head in a mixed row: a query, three keys and three values.
pub(super) const HEAD_LANES: usize = 4 * KEY_WORDS + 3 * HEAD_WORDS;
/// Rates of one head: its decay, and the strengths of its three writes.
const HEAD_RATES: usize = 4;
/// One recurrent row of all heads: 24 queries and 72 keys of 128, then 72 values of 64.
pub(super) const MIXED_WORDS: usize = DECAYS * HEAD_LANES;
/// Words of a recurrent row after the delta rule: 24 heads of 64.
pub(super) const DELTA_WORDS: usize = DECAYS * HEAD_WORDS;

/// The rows of a tensor of `bands` bands that belong to `heads`, `width` rows a head: one run a band, or the whole
/// tensor in one run for all heads.
pub(super) fn head_runs(bands: usize, width: usize, heads: &Range<usize>) -> Vec<Range<usize>> {
    let (bands, width) = if *heads == (0..DECAYS) {
        (1, bands * width)
    } else {
        (bands, width)
    };
    (0..bands)
        .map(|band| {
            let first = band * DECAYS;
            (first + heads.start) * width..(first + heads.end) * width
        })
        .collect()
}

/// The channels of the causal convolution that belong to `heads`, in the order of a card's mixed row: the runs of
/// q, k and v.
pub(super) fn channel_runs(heads: &Range<usize>) -> Vec<Range<usize>> {
    let mut first = 0;
    let mut all = Vec::with_capacity(7);
    for (bands, width) in HEAD_BANDS.into_iter().take(3) {
        let runs = head_runs(bands, width, heads).into_iter();
        all.extend(runs.map(|run| first + run.start..first + run.end));
        first += bands * DECAYS * width;
    }
    all
}

/// A plane of the recurrent stages: its first FP32 word and the words from one row to the next. The mixed rows are
/// contiguous because the convolution finds its lags one row back. Rows that different packets write side by side
/// share no 64-byte line, so a row of strengths takes 128 words.
#[derive(Clone, Copy, Debug)]
pub(super) struct RowPlane {
    pub(super) first: usize,
    pub(super) stride: usize,
    /// The rows it has room for.
    rows: usize,
}

impl RowPlane {
    const fn behind(self, stride: usize) -> Self {
        Self {
            first: self.end(),
            stride,
            rows: self.rows,
        }
    }
    pub(super) const fn end(self) -> usize {
        self.first + self.rows * self.stride
    }
    /// The word a row starts at.
    pub(super) const fn row(self, row: usize) -> usize {
        self.first + row * self.stride
    }
    /// The rows from `row` on.
    const fn from(self, row: usize) -> Self {
        Self {
            first: self.row(row),
            stride: self.stride,
            rows: self.rows - row,
        }
    }
}

/// Rows behind each other that belong to one seat, and the address of the seat's entry.
#[derive(Clone, Debug)]
pub(super) struct SeatRows {
    pub(super) rows: Range<usize>,
    pub(super) entry: u64,
    /// Where the walk leaves a copy of the seat's state.
    pub(super) kept: Option<KeptState>,
}

/// A copy of a seat's state in the middle of a block. A part of the walk ends there.
#[derive(Clone, Copy, Debug)]
pub(super) struct KeptState {
    /// The rows of the seat that are in it.
    pub(super) rows: usize,
    /// The number of the seat's run in the block, by which the block names both records when it begins ([`RecordPoint`]).
    pub(super) run: usize,
}

/// A place in a record that a packet names before the record is known. An address of a card has none of the upper bits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct RecordPoint {
    pub(super) run: usize,
    /// Whether it is the kept record, or else the one the seat's programs step.
    pub(super) kept: bool,
    pub(super) offset: usize,
}

impl RecordPoint {
    const MARK: u64 = 1 << 63;

    fn word(self) -> u64 {
        Self::MARK | (self.run as u64) << 48 | u64::from(self.kept) << 47 | self.offset as u64
    }

    pub(super) fn of(word: u64) -> Option<Self> {
        (word & Self::MARK != 0).then_some(Self {
            run: (word >> 48 & 0x7fff) as usize,
            kept: word >> 47 & 1 != 0,
            offset: (word & ((1 << 47) - 1)) as usize,
        })
    }
}

impl SeatRows {
    /// The parts of up to [`PART_ROWS`] rows in front of the kept state, or all without one.
    fn parts_kept(&self) -> usize {
        let kept = self.kept.map_or(self.rows.len(), |kept| kept.rows);
        kept.div_ceil(PART_ROWS)
    }

    /// How many times [`PART_ROWS`] the seat's rows are walked.
    fn parts(&self) -> usize {
        let behind = self.kept.map_or(0, |kept| self.rows.len() - kept.rows);
        self.parts_kept() + behind.div_ceil(PART_ROWS)
    }

    /// The rows of a part of them, and the planes from there on. Two parts behind each other have other convolved rows.
    fn part(&self, part: usize, planes: &HeadPlanes) -> Option<(usize, HeadPlanes)> {
        let before = self.parts_kept();
        let kept = self.kept.map_or(self.rows.len(), |kept| kept.rows);
        let (first, end, convolved) = if part < before {
            (part * PART_ROWS, kept, part % 2 * PART_ROWS)
        } else {
            let first = kept + (part - before) * PART_ROWS;
            (first, self.rows.len(), first)
        };
        (part < self.parts()).then(|| {
            let planes = HeadPlanes {
                convolved: planes.convolved.from(self.rows.start + convolved),
                ..planes.from(self.rows.start + first)
            };
            (PART_ROWS.min(end - first), planes)
        })
    }

    /// The stages of the walk, in each of which the delta rule takes a part. Between the parts in front of a kept state and
    /// those behind it is one without, in which the matrices are copied.
    fn stages(&self) -> usize {
        self.parts() + usize::from(self.parts() > self.parts_kept())
    }

    /// The rows the delta rule takes in a stage, if there is a part.
    pub(super) fn rows_in(&self, stage: usize) -> Option<Range<usize>> {
        let part = self.part_in(stage)?;
        let before = self.parts_kept();
        let kept = self.kept.map_or(self.rows.len(), |kept| kept.rows);
        let (first, end) = if part < before {
            (part * PART_ROWS, kept)
        } else {
            (kept + (part - before) * PART_ROWS, self.rows.len())
        };
        let end = end.min(first + PART_ROWS);
        Some(self.rows.start + first..self.rows.start + end)
    }

    /// The rows of a block whose projections are due in front of the convolution that runs a stage ahead of the delta rule of
    /// `stage`. A lone seat's are cut as its walk is, at a whole number of the products' records. Rows of several seats, whose
    /// walks run beside each other, are due at once.
    pub(super) fn projected_in(seats: &[Self], stage: usize) -> Range<usize> {
        let rows = seats.last().map_or(0, |seat| seat.rows.end);
        match seats {
            [seat] => {
                let own = seat.rows_in(stage).unwrap_or(rows..rows);
                let cut = |row: usize| row.next_multiple_of(PRODUCT_ROWS).min(rows);
                cut(own.start)..cut(own.end)
            }
            _ if stage == 0 => 0..rows,
            _ => rows..rows,
        }
    }

    /// The part the delta rule takes in a stage, if there is one. The stage before convolves it.
    fn part_in(&self, stage: usize) -> Option<usize> {
        match stage.cmp(&self.parts_kept()) {
            Ordering::Less => Some(stage),
            Ordering::Equal => None,
            Ordering::Greater => Some(stage - 1).filter(|part| *part < self.parts()),
        }
    }
}

/// The ones of [`HeadPlanes`].
pub(super) const ONES: usize = 256;

/// The planes of a card that steps some of the heads, one behind the other.
#[derive(Clone, Copy, Debug)]
pub(super) struct HeadPlanes {
    pub(super) projected: RowPlane,
    pub(super) beta: RowPlane,
    pub(super) gate: RowPlane,
    pub(super) convolved: RowPlane,
    /// The exponents the host writes, then the strengths of the sigmoid.
    pub(super) rates: RowPlane,
    pub(super) delta: RowPlane,
    /// The normed rows of all heads, on the first card where the output product runs there. A card of a block on the matrix
    /// units has those of its own heads.
    pub(super) normed: RowPlane,
    /// The first of [`ONES`] ones the sigmoid gate multiplies, written once at the load. They lie in front, so that planes of
    /// any rows over one buffer find the same ones.
    pub(super) ones: usize,
}

impl HeadPlanes {
    /// The planes of a block the host leads.
    pub(super) const fn of(heads: &Range<usize>) -> Self {
        Self::over(heads, BLOCK_ROWS)
    }
    /// The planes of a block of up to `rows`.
    pub(super) const fn over(heads: &Range<usize>, rows: usize) -> Self {
        let own = heads.end - heads.start;
        let projected = RowPlane {
            first: ONES,
            stride: own * HEAD_LANES,
            rows,
        };
        let beta = projected.behind(128);
        let gate = beta.behind(own * HEAD_WORDS);
        let convolved = gate.behind(own * HEAD_LANES);
        let rates = convolved.behind(own * HEAD_RATES);
        let delta = rates.behind(own * HEAD_WORDS);
        let normed = delta.behind(if heads.start == 0 { DELTA_WORDS } else { 0 });
        Self {
            projected,
            beta,
            gate,
            convolved,
            rates,
            delta,
            normed,
            ones: 0,
        }
    }
    /// The planes of a block of up to `rows` whose normed rows are those of the card's heads.
    pub(super) const fn stepped(heads: &Range<usize>, rows: usize) -> Self {
        let all = Self::over(heads, rows);
        Self {
            normed: all.delta.behind(all.delta.stride),
            ..all
        }
    }
    pub(super) const fn words(&self) -> usize {
        self.normed.end()
    }

    /// What the recurrence reads of `rows` rows of a layer: the projected ones, the convolved ones and their rates.
    const fn read(heads: &Range<usize>, rows: usize) -> [RowPlane; 3] {
        let own = heads.end - heads.start;
        let projected = RowPlane {
            first: 0,
            stride: own * HEAD_LANES,
            rows,
        };
        let convolved = projected.behind(own * HEAD_LANES);
        [projected, convolved, convolved.behind(own * HEAD_RATES)]
    }
    /// The words of the rows that [`Self::outlasting`] keeps of a layer.
    pub(super) const fn outlasting_words(heads: &Range<usize>, kept: usize) -> usize {
        Self::read(heads, kept)[2].end()
    }
    /// The planes of a pass of up to `rows` whose inputs outlast it. They are the rows from `at` on of the `kept` ones a
    /// layer has in front. What the pass alone reads lies `behind` words from there, which every layer may share. There are no
    /// ones among them.
    pub(super) const fn outlasting(
        heads: &Range<usize>,
        (kept, at): (usize, usize),
        (behind, rows): (usize, usize),
    ) -> Self {
        let own = heads.end - heads.start;
        let [projected, convolved, rates] = Self::read(heads, kept);
        let beta = RowPlane {
            first: behind,
            stride: 128,
            rows,
        };
        let gate = beta.behind(own * HEAD_WORDS);
        let delta = gate.behind(own * HEAD_WORDS);
        Self {
            projected: projected.from(at),
            beta,
            gate,
            convolved: convolved.from(at),
            rates: rates.from(at),
            delta,
            normed: delta.behind(if heads.start == 0 { DELTA_WORDS } else { 0 }),
            ones: 0,
        }
    }
}

impl HeadPlanes {
    /// The planes of the rows from `row` on, as the programs that walk a seat's rows read them.
    const fn from(&self, row: usize) -> Self {
        Self {
            projected: self.projected.from(row),
            convolved: self.convolved.from(row),
            rates: self.rates.from(row),
            delta: self.delta.from(row),
            ..*self
        }
    }
}

/// The card address `words` FP32 words past `base`.
pub(super) const fn past(base: u64, words: usize) -> u64 {
    base + (words * 4) as u64
}

/// A matrix storage the programs read: elements and bytes of a block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct TileStorage {
    pub(super) code: u32,
    pub(super) elements: usize,
    pub(super) bytes: usize,
}

const fn storage(code: u32, elements: usize, bytes: usize) -> TileStorage {
    TileStorage {
        code,
        elements,
        bytes,
    }
}

/// By GGUF type: F32, `Q8_0`, BF16, MXFP4, `Q6_K`, `IQ3_XXS` and `IQ3_S`, which have tile programs, then `Q4_K`, `Q5_K`,
/// `IQ2_XXS`, `IQ2_XS`, `IQ1_S`, `IQ2_S` and `IQ4_XS`.
pub(super) const STORAGES: [TileStorage; 14] = [
    storage(0, 32, 128),
    storage(8, 32, 34),
    storage(30, 32, 64),
    storage(39, 32, 17),
    storage(14, 256, 210),
    storage(18, 256, 98),
    storage(21, 256, 110),
    storage(12, 256, 144),
    storage(13, 256, 176),
    storage(16, 256, 66),
    storage(17, 256, 74),
    storage(19, 256, 50),
    storage(22, 256, 82),
    storage(23, 256, 136),
];
/// Instructions of a tile's wave outside its turns, over eight and over sixteen token rows.
const AROUND_TURNS: [u64; 2] = [260, 440];

impl TileStorage {
    pub(super) fn of(code: u32) -> Option<Self> {
        STORAGES.into_iter().find(|s| s.code == code)
    }
    /// Whether a program looks something of the type up in its table.
    pub(super) const fn indexed(self) -> bool {
        matches!(self.code, 14 | 16..=19 | 21 | 22)
    }
    /// The program of its products over one token row.
    pub(super) const fn lone(self) -> Program {
        match self.code {
            18 | 21 => Program::NanoGridProduct,
            16 | 17 | 19 | 22 | 23 => Program::NanoBookProduct,
            _ => Program::NanoProduct,
        }
    }
    /// Whether a program takes several token rows of the type.
    pub(super) const fn tiled(self) -> bool {
        self.tiles().is_some()
    }
    /// The program that takes several token rows of the type, up to sixteen a tile, and answers each with its lone row's
    /// bits. Behind it the instructions of its turn over eight and over sixteen rows, for every four rows of the matrix.
    /// They only choose which card runs a shared row, and no bit follows from them.
    pub(super) const fn tiles(self) -> Option<(Program, [u64; 2])> {
        match self.code {
            0 => Some((Program::NanoProductTiles, [203, 363])),
            30 => Some((Program::NanoProductTiles, [235, 395])),
            39 => Some((Program::NanoExpertTiles, [371, 563])),
            21 => Some((Program::NanoExpertTiles, [440, 632])),
            18 => Some((Program::NanoExpertTiles, [450, 642])),
            14 => Some((Program::NanoWideTiles, [341, 533])),
            8 => Some((Program::NanoWideTiles, [309, 501])),
            _ => None,
        }
    }
}

/// Whole rows of one matrix on their card, every bound already checked.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ProductMatrix {
    pub(super) rank: usize,
    pub(super) rows: usize,
    pub(super) columns: usize,
    pub(super) weights: u64,
    /// The lane table of an indexed type on the same card, else zero.
    pub(super) map: u64,
    pub(super) storage: TileStorage,
    /// Bytes of a stored row that the matrix leaves out: none, but where it is some columns of a stored one.
    pub(super) skipped: usize,
}

impl ProductMatrix {
    /// Some of its rows.
    pub(super) fn of_rows(self, rows: Range<usize>) -> io::Result<Self> {
        if rows.end > self.rows {
            return Err(refused("rows past a matrix"));
        }
        Self {
            rows: rows.len(),
            weights: self.weights + (rows.start * self.stride()) as u64,
            ..self
        }
        .checked()
    }
    /// Some of its columns, for the matrix unit. The other programs take whole rows.
    pub(super) fn of_columns(self, columns: Range<usize>) -> io::Result<Self> {
        let whole = self.checked()?;
        let parted =
            [columns.start, columns.end].map(|at| at.is_multiple_of(whole.storage.elements));
        if columns.is_empty() || columns.end > whole.columns || parted != [true; 2] {
            return Err(refused(
                "columns past a matrix, or within a block of its codes",
            ));
        }
        let bytes = |columns: usize| columns / whole.storage.elements * whole.storage.bytes;
        Ok(Self {
            columns: columns.len(),
            weights: whole.weights + bytes(columns.start) as u64,
            skipped: whole.stride() - bytes(columns.len()),
            ..whole
        })
    }
    pub(super) fn checked(self) -> io::Result<Self> {
        let bytes = self
            .stride()
            .checked_mul(self.rows)
            .filter(|&n| u32::try_from(n).is_ok());
        if self.rows == 0
            || !self.rows.is_multiple_of(TILE_ROWS)
            || self.columns == 0
            || !self.columns.is_multiple_of(TURN_COLUMNS)
            || bytes.is_none()
            || (self.map != 0) != self.storage.indexed()
            || self.skipped != 0
        {
            return Err(refused("a matrix no tile can read"));
        }
        Ok(self)
    }
    /// Bytes from one stored row to the next one's.
    pub(super) const fn stride(&self) -> usize {
        self.columns / self.storage.elements * self.storage.bytes + self.skipped
    }
    /// Bytes of its stored rows.
    pub(super) const fn bytes(&self) -> usize {
        self.rows * self.stride()
    }
    /// Instructions the waves of [`products`] issue for the matrix over `count` token rows.
    pub(super) fn cost(&self, count: usize) -> u64 {
        let turns = (self.columns / TURN_COLUMNS) as u64;
        let quads = (self.rows / TILE_ROWS) as u64;
        let turn = self.storage.tiles().map_or([0; 2], |(_, turn)| turn);
        // A tile of up to eight rows runs the narrow loop. Only the last one of a matrix can.
        let rest = count % WIDE_TOKENS;
        let narrow = (1..=TILE_TOKENS).contains(&rest);
        let tiles = [narrow, rest > TILE_TOKENS].map(u64::from);
        let full = (count / WIDE_TOKENS) as u64;
        let wave = |of: usize| turns * turn[of] + AROUND_TURNS[of];
        quads * (tiles[0] * wave(0) + (full + tiles[1]) * wave(1))
    }
}

/// An up projection with the activation, and its down projection. Both lie on one card.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ProductPair {
    pub(super) up: ProductMatrix,
    pub(super) down: ProductMatrix,
}

impl ProductPair {
    pub(super) fn checked(self) -> io::Result<Self> {
        if self.up.rank != self.down.rank || self.up.rows != self.down.columns {
            return Err(refused("an up and a down projection that do not meet"));
        }
        Ok(self)
    }
    /// The pair over some of the units between the two, for the matrix unit. The answers of its parts add up to the pair's.
    pub(super) fn of_units(self, units: Range<usize>) -> io::Result<Self> {
        Self {
            up: self.up.of_rows(units.clone())?,
            down: self.down.of_columns(units)?,
        }
        .checked()
    }
    fn cost(&self, count: usize) -> u64 {
        self.up.cost(count) + self.down.cost(count)
    }
}

/// One matrix over one token row.
#[derive(Clone, Copy, Debug)]
pub(super) struct Product {
    pub(super) matrix: ProductMatrix,
    pub(super) input: u64,
    pub(super) output: u64,
}

/// The tile records of one card's launch, in the order its packets name them.
#[derive(Debug)]
pub(super) struct Sheet {
    address: u64,
    words: Vec<u32>,
    /// The most records it holds.
    limit: usize,
}

impl Sheet {
    /// Records for a table at `address`, which holds [`TILE_LIMIT`] of them.
    pub(super) fn at(address: u64) -> Self {
        Self::within(address, TILE_LIMIT)
    }
    /// Records for a table at `address` that holds `limit` of them.
    pub(super) fn within(address: u64, limit: usize) -> Self {
        Self {
            address,
            words: Vec::new(),
            limit,
        }
    }
    /// Places other words behind the records, from a whole record on, and answers their address.
    pub(super) fn put(&mut self, words: Vec<u32>) -> io::Result<u64> {
        let before = self.words.len();
        self.words.extend(words);
        let end = self.words.len().next_multiple_of(TILE_RECORD);
        if end > self.limit * TILE_RECORD {
            return Err(refused("a launch of too many records"));
        }
        self.words.resize(end, 0);
        Ok(past(self.address, before))
    }
    #[cfg(test)]
    pub(super) fn words(&self) -> &[u32] {
        &self.words
    }
    pub(super) fn bytes(&self) -> Vec<u8> {
        self.words.iter().flat_map(|w| w.to_le_bytes()).collect()
    }
}

/// The distance of an address from the lowest one of its packet.
fn near(address: u64, base: u64) -> io::Result<u32> {
    address
        .checked_sub(base)
        .and_then(|n| u32::try_from(n).ok())
        .ok_or_else(|| refused("a packet of tiles spans too many bytes"))
}

/// The multiplier by which the tile program divides a workgroup by the tiles of its packet.
pub(super) fn tile_magic(tiles: usize) -> u64 {
    if tiles == 1 {
        0
    } else {
        (1u64 << 32).div_ceil(tiles as u64)
    }
}

/// The distance of an input as the record of a wide tile holds it.
fn counted(bytes: u32) -> io::Result<u32> {
    let unit = INPUT_UNIT as u32;
    if !bytes.is_multiple_of(unit) || bytes / unit > u32::from(u16::MAX) {
        return Err(refused("an input no wide tile can name"));
    }
    Ok(bytes / unit)
}

/// The products of one tensor in one stage as one packet. Neighbours with equal weights share tiles of up to
/// sixteen rows. Their results lie a fixed pitch apart, the same for all weights. Other weights may leave theirs anywhere behind
/// the first result.
pub(super) fn products(
    sheet: &mut Sheet,
    list: &[Product],
    activated: bool,
) -> io::Result<Option<Dispatch>> {
    let Some(first) = list.first() else {
        return Ok(None);
    };
    if first.matrix.skipped != 0 {
        return Err(refused("a tile over some columns of a matrix"));
    }
    let kind = first.matrix.storage;
    let program = kind.tiles().map(|(program, _)| program);
    let program = program.ok_or_else(|| refused("a type only a lone row is multiplied by"))?;
    let ProductMatrix {
        rows,
        columns,
        map,
        storage,
        ..
    } = first.matrix;
    let mut beside = list
        .windows(2)
        .filter(|two| two[0].matrix.weights == two[1].matrix.weights);
    let pitch = match beside.clone().next() {
        Some(two) => u64::from(near(two[1].output, two[0].output)?),
        None => 4 * rows as u64,
    };
    if beside.any(|two| two[0].output.checked_add(pitch) != Some(two[1].output)) {
        return Err(refused("a matrix leaves its rows at uneven places"));
    }
    let (mut weights, mut input) = (first.matrix.weights, first.input);
    for product in list {
        let same = ProductMatrix {
            weights: first.matrix.weights,
            ..product.matrix
        };
        if same != first.matrix {
            return Err(refused("a packet of tiles reads one tensor"));
        }
        weights = weights.min(product.matrix.weights);
        input = input.min(product.input);
    }
    let before = sheet.words.len();
    let table = past(sheet.address, before);
    for same in list.chunk_by(|a, b| a.matrix.weights == b.matrix.weights) {
        for tile in same.chunks(WIDE_TOKENS) {
            let last = tile.len() - 1;
            sheet.words.extend([
                near(tile[0].matrix.weights, weights)?,
                near(tile[0].output, first.output)?,
                tile.len() as u32,
                0,
            ]);
            // A slot past the live rows repeats the last one. The wave reads it and stores nothing.
            let place = |slot: usize| near(tile[slot.min(last)].input, input);
            for slot in (0..WIDE_TOKENS).step_by(2) {
                let two = [counted(place(slot)?)?, counted(place(slot + 1)?)?];
                sheet.words.push(two[0] | (two[1] << 16));
            }
            sheet.words.extend([0; 4]);
        }
    }
    let tiles = (sheet.words.len() - before) / TILE_RECORD;
    // `nano_product_tiles` reads how many rows its matrix has, where the others name a table.
    let (group, map) = match program {
        Program::NanoProductTiles => (GROUP_ROWS, rows as u64),
        _ => (TILE_ROWS, map),
    };
    let workgroups = tiles * rows.div_ceil(group);
    // The program divides a workgroup by the tiles with one multiplication, which is exact below this bound.
    if sheet.words.len() > sheet.limit * TILE_RECORD
        || workgroups as u64 * tiles as u64 > u64::from(u32::MAX)
    {
        return Err(refused("a launch of too many tiles"));
    }
    let turns = (columns / TURN_COLUMNS) as u64;
    let flag = if activated { ACTIVATED } else { 0 };
    let kind = turns | (u64::from(storage.code) << 32) | flag;
    Ok(Some(Dispatch {
        program,
        barrier: true,
        workgroups: u32::try_from(workgroups).map_err(super::other)?,
        arguments: vec![
            (0, weights),
            (8, input),
            (16, first.output),
            (24, kind),
            (32, map),
            (40, table),
            (48, tiles as u64 | (tile_magic(tiles) << 32)),
            (56, pitch),
        ],
    }))
}

/// Where the rows of a product start, and the words from one row to the next.
#[derive(Clone, Copy, Debug)]
pub(super) struct Lines {
    pub(super) first: u64,
    pub(super) stride: usize,
}

/// Runs of one matrix over `rows` token rows. The answers of the runs lie side by side in a row.
pub(super) fn over_rows(
    sheet: &mut Sheet,
    runs: &[ProductMatrix],
    rows: usize,
    from: Lines,
    to: Lines,
    activated: bool,
) -> io::Result<Option<Dispatch>> {
    let mut list = Vec::with_capacity(runs.len() * rows);
    let mut column = 0;
    for &matrix in runs {
        list.extend((0..rows).map(|row| Product {
            matrix,
            input: past(from.first, row * from.stride),
            output: past(to.first, row * to.stride + column),
        }));
        column += matrix.rows;
    }
    products(sheet, &list, activated)
}

/// Token rows of a wave of `NanoBf16Product`.
const HALF_TOKENS: usize = 16;

/// [`over_rows`] in BF16 on the matrix unit, for a router over the rows of a prompt. None where the matrix has another type
/// or shape than the program takes.
pub(super) fn half_rows(
    matrix: ProductMatrix,
    rows: usize,
    from: Lines,
    to: Lines,
) -> io::Result<Option<Dispatch>> {
    let kind = matrix.storage.code;
    if !matches!(kind, 0 | 30)
        || matrix.skipped != 0
        || !matrix.rows.is_multiple_of(NANO_BF16_ROWS)
        || !matrix.columns.is_multiple_of(2 * HALF_TOKENS)
        || rows == 0
    {
        return Ok(None);
    }
    let runs = matrix.rows / NANO_BF16_ROWS;
    let pair = |low: usize, high: usize| -> io::Result<u64> {
        let word = |of: usize| u32::try_from(of).map(u64::from).map_err(super::other);
        Ok(word(low)? | word(high)? << 32)
    };
    packet(
        Program::NanoBf16Product,
        rows.div_ceil(HALF_TOKENS) * runs,
        vec![
            (0x00, matrix.weights),
            (0x08, from.first),
            (0x10, to.first),
            (0x18, pair(matrix.columns, kind as usize)?),
            (0x20, pair(rows, matrix.rows)?),
            (0x28, pair(from.stride * 4, to.stride * 4)?),
            // The program divides by the waves of a token tile with one multiplication, and leaves out a division by one.
            (0x30, runs as u64 | tile_magic(runs) << 32),
        ],
    )
    .map(Some)
}

/// Card addresses of one card's block buffers. The results are the ones in card memory.
#[derive(Clone, Copy, Debug)]
pub(super) struct BlockBuffers {
    pub(super) input: u64,
    pub(super) hidden: u64,
    pub(super) results: u64,
}

impl BlockBuffers {
    /// The rows of a launch, behind the positions in order.
    pub(super) const fn rows(self) -> u64 {
        past(self.input, NANO_CHOSEN_POSITIONS)
    }
    /// The entry of the launch's seat.
    pub(super) const fn entry(self) -> u64 {
        self.input + ENTRY_AT as u64
    }
}

/// Every matrix over the same rows, one packet a matrix, and the words of all results. The rows of one matrix
/// lie together. With `noted` the matrices from that one on are multiplied in BF16, with the fault words there ([`single`]).
pub(super) fn product_stage(
    rows: usize,
    buffers: BlockBuffers,
    matrices: &[ProductMatrix],
    sheet: &mut Sheet,
    noted: Option<(usize, u64)>,
) -> io::Result<(Vec<Dispatch>, usize)> {
    let mut stage = Vec::with_capacity(matrices.len());
    let mut used = 0;
    for (at, &matrix) in matrices.iter().enumerate() {
        let noted = noted.filter(|(first, _)| at >= *first);
        if noted.is_none() && !matrix.storage.tiled() {
            // Nothing takes several rows of the type at once, so each has a packet of its own.
            for row in 0..rows {
                let product = Product {
                    matrix,
                    input: past(buffers.rows(), row * matrix.columns),
                    output: past(buffers.results, used + row * matrix.rows),
                };
                stage.push(lone_product(product, false)?);
            }
            used += rows * matrix.rows;
            continue;
        }
        let from = Lines {
            first: buffers.rows(),
            stride: matrix.columns,
        };
        let to = Lines {
            first: past(buffers.results, used),
            stride: matrix.rows,
        };
        match noted {
            Some((_, faults)) => {
                stage.push(single::grouped_rows(matrix, rows, from, to, false, faults)?);
            }
            None => stage.extend(over_rows(sheet, &[matrix], rows, from, to, false)?),
        }
        used += rows * matrix.rows;
    }
    Ok((stage, used))
}

/// Every up with its activation, then every down over the rows the ups wrote.
pub(super) fn pair_stages(
    rows: usize,
    buffers: BlockBuffers,
    pair: &ProductPair,
    sheet: &mut Sheet,
) -> io::Result<Stages> {
    if rows * pair.up.rows > HIDDEN_WORDS {
        return Err(refused("a block past its activations"));
    }
    let from = Lines {
        first: buffers.rows(),
        stride: pair.up.columns,
    };
    let middle = Lines {
        first: buffers.hidden,
        stride: pair.up.rows,
    };
    let to = Lines {
        first: buffers.results,
        stride: pair.down.rows,
    };
    let ups = over_rows(sheet, &[pair.up], rows, from, middle, true)?;
    let downs = over_rows(sheet, &[pair.down], rows, middle, to, false)?;
    Ok(vec![ups.into_iter().collect(), downs.into_iter().collect()])
}

/// The matrices of a recurrent layer, their rows and columns: the five over the stream in the order of
/// [`HEAD_BANDS`], then the output.
pub(super) const RECURRENT_MATRICES: [super::price::MatrixShape; 6] = [
    ("attn_q", 3072, STREAM_WORDS),
    ("attn_k", 9216, STREAM_WORDS),
    ("attn_v", 4608, STREAM_WORDS),
    ("ssm_beta", 72, STREAM_WORDS),
    ("attn_gate", DELTA_WORDS, STREAM_WORDS),
    ("attn_output", STREAM_WORDS, DELTA_WORDS),
];

/// One card's part of a recurrent layer: its heads, and the card addresses of what they read and keep.
#[derive(Clone, Debug)]
pub(super) struct RecurrentHome {
    pub(super) heads: Range<usize>,
    /// The number of the layer among the recurrent ones.
    pub(super) ordinal: usize,
    /// q, k, v, beta and gate: the runs [`head_runs`] gives.
    pub(super) inputs: [Vec<ProductMatrix>; 5],
    /// The block's own [`HeadPlanes`].
    pub(super) planes: u64,
    /// Where the layer's past rows and its matrices begin in the card's part of a seat's record.
    pub(super) history: usize,
    pub(super) state: usize,
    /// The taps of the card's channels, packed.
    pub(super) conv: u64,
    /// The gain of the card's first head.
    pub(super) gain: u64,
}

/// One card's packets for a recurrent block, in two launches. The host writes the exponents while the first runs.
pub(super) struct RecurrentStages {
    /// The products, the convolution and the unit rows. They touch no rate. Products in BF16 are here alone, for the
    /// convolution writes the seat's past rows, and the host has to read the fault words before that.
    pub(super) mixed: Stages,
    /// The strengths, the delta rule, and its gate with the norm.
    pub(super) stepped: Stages,
}

fn packet(
    program: Program,
    workgroups: usize,
    arguments: Vec<(usize, u64)>,
) -> io::Result<Dispatch> {
    Ok(Dispatch {
        program,
        barrier: true,
        workgroups: u32::try_from(workgroups).map_err(super::other)?,
        arguments,
    })
}

/// One card's heads of a recurrent layer over `rows` consecutive rows. The convolution and the delta rule walk the
/// rows in order inside their programs, from the state the last block left in the seat's record. No head reads another one, so the heads
/// may lie on any cards. The first card's normed rows go to their place in its plane, those of another card to its
/// results, packed. With `noted`, the address of the fault words, all projections but the strengths are BF16 ones.
pub(super) fn recurrent_stages(
    rows: usize,
    buffers: BlockBuffers,
    home: &RecurrentHome,
    sheet: &mut Sheet,
    noted: Option<u64>,
) -> io::Result<RecurrentStages> {
    let mut stages = home.behind_products(rows, buffers)?;
    let heads = home.heads.len();
    let planes = HeadPlanes::of(&home.heads);
    let from = Lines {
        first: buffers.rows(),
        stride: STREAM_WORDS,
    };
    let mut first = Vec::with_capacity(HEAD_BANDS.len());
    for ((runs, to), (bands, width)) in home
        .inputs
        .iter()
        .zip(home.projections(&planes))
        .zip(HEAD_BANDS)
    {
        if runs.iter().map(|run| run.rows).sum::<usize>() != bands * heads * width {
            return Err(refused("a matrix without the rows of its heads"));
        }
        match noted.filter(|_| width > 1) {
            Some(faults) => first.extend(single::grouped_runs(runs, rows, from, to, faults)?),
            None => first.extend(over_rows(sheet, runs, rows, from, to, false)?),
        }
    }
    if noted.is_some() {
        stages
            .stepped
            .splice(0..0, std::mem::take(&mut stages.mixed));
    }
    stages.mixed.insert(0, first);
    Ok(stages)
}

impl RecurrentHome {
    /// The stages of [`recurrent_stages`] that follow its products.
    pub(super) fn behind_products(
        &self,
        rows: usize,
        buffers: BlockBuffers,
    ) -> io::Result<RecurrentStages> {
        if !(1..=BLOCK_ROWS).contains(&rows) {
            return Err(refused("a block of no or too many rows"));
        }
        let whole = |head: usize| head.is_multiple_of(HEAD_UNIT) && head <= DECAYS;
        if self.heads.is_empty() || !whole(self.heads.start) || !whole(self.heads.end) {
            return Err(refused("a card steps no whole units of heads"));
        }
        let planes = HeadPlanes::of(&self.heads);
        let to = if self.heads.start == 0 {
            Lines {
                first: past(self.planes, planes.normed.first),
                stride: planes.normed.stride,
            }
        } else {
            Lines {
                first: buffers.results,
                stride: planes.delta.stride,
            }
        };
        let seat = [SeatRows {
            rows: 0..rows,
            entry: buffers.entry(),
            kept: None,
        }];
        Ok(RecurrentStages {
            mixed: vec![self.mixing(&seat, &planes)?],
            stepped: self.stepping(&seat, &planes, to, |_| Ok(Vec::new()))?,
        })
    }
    /// Where the rows of q, k, v, beta and gate go in the card's planes.
    pub(super) fn projections(&self, planes: &HeadPlanes) -> [Lines; 5] {
        let heads = self.heads.len();
        let lines = |plane: RowPlane, column: usize| Lines {
            first: past(self.planes, plane.first + column),
            stride: plane.stride,
        };
        [
            lines(planes.projected, 0),
            lines(planes.projected, heads * KEY_WORDS),
            lines(planes.projected, heads * 4 * KEY_WORDS),
            lines(planes.beta, 0),
            lines(planes.gate, 0),
        ]
    }

    /// The convolution of the first projected rows of each seat, with the unit norm of their queries and keys: a packet a
    /// seat. It reads no rate. [`Self::stepping`] has the convolution of the rows behind [`PART_ROWS`].
    pub(super) fn mixing(
        &self,
        seats: &[SeatRows],
        planes: &HeadPlanes,
    ) -> io::Result<Vec<Dispatch>> {
        self.walked(seats, planes, 0, Self::mixed)
    }

    /// A packet of every seat whose rows the delta rule takes in this stage of the walk.
    fn walked(
        &self,
        seats: &[SeatRows],
        planes: &HeadPlanes,
        stage: usize,
        packet: impl Fn(&Self, usize, &HeadPlanes, u64) -> io::Result<Dispatch>,
    ) -> io::Result<Vec<Dispatch>> {
        let own = |seat: &SeatRows| {
            let (rows, planes) = seat.part(seat.part_in(stage)?, planes)?;
            Some(packet(self, rows, &planes, seat.entry))
        };
        seats.iter().filter_map(own).collect()
    }

    fn mixed(&self, rows: usize, planes: &HeadPlanes, entry: u64) -> io::Result<Dispatch> {
        let at = |plane: RowPlane| past(self.planes, plane.first);
        let channels = planes.projected.stride;
        let word = |low: usize, high: usize| low as u64 | ((high as u64) << 32);
        let slices = rows.div_ceil(MIX_ROWS).next_power_of_two();
        packet(
            Program::NanoRowsMix,
            channels / KEY_WORDS * slices,
            vec![
                (0x00, at(planes.convolved)),
                (0x08, at(planes.projected)),
                (0x10, entry),
                (0x18, self.conv),
                (0x20, word(channels, rows)),
                (0x28, word(4 * self.heads.len(), slices.ilog2() as usize)),
                (0x30, self.history as u64),
            ],
        )
    }

    /// The copies of this layer's part of the records that run in a stage of the walk: the past rows beside the last delta rule
    /// in front of the kept state, for their convolution has run and the next one has not, and the matrices in the stage
    /// behind it.
    fn copied(
        &self,
        seats: &[SeatRows],
        planes: &HeadPlanes,
        stage: usize,
    ) -> io::Result<Vec<Dispatch>> {
        let past = (NANO_TAPS - 1) * planes.projected.stride * 4;
        let matrices = self.heads.len() * KEY_WORDS * HEAD_WORDS * 4;
        let own = |seat: &SeatRows| {
            let run = seat.kept?.run;
            let (offset, bytes) = match stage {
                _ if stage + 1 == seat.parts_kept() => (self.history, past),
                _ if stage == seat.parts_kept() => (self.state, matrices),
                _ => return None,
            };
            let place = |kept| RecordPoint { run, kept, offset }.word();
            Some(copied_quads(place(true), place(false), bytes.div_ceil(16)))
        };
        seats.iter().filter_map(own).collect()
    }

    /// The strengths, the delta rule with a packet a seat and part, and its gate with the norm, whose rows go to `to`. Beside a
    /// part of the delta rule runs the convolution of the next. Each stage reads what the ones before it wrote, and all up
    /// to the delta rule the rows' exponents. `seats` name all rows. Where a state is kept, no stage copies what one of its
    /// packets writes. `beside` gives what else may run in a stage of the walk.
    pub(super) fn stepping(
        &self,
        seats: &[SeatRows],
        planes: &HeadPlanes,
        to: Lines,
        mut beside: impl FnMut(usize) -> io::Result<Vec<Dispatch>>,
    ) -> io::Result<Vec<Vec<Dispatch>>> {
        let rows = seats.last().map_or(0, |seat| seat.rows.end);
        let beta = Lines {
            first: past(self.planes, planes.beta.first),
            stride: planes.beta.stride,
        };
        let ones = past(self.planes, planes.ones);
        let mut stages = vec![vec![self.strengths(rows, planes, beta, ones)?]];
        let walk = seats.iter().map(SeatRows::stages).max().unwrap_or(0);
        for stage in 0..walk {
            // the delta rule goes first, for the older of two waves on a unit has the right of way
            let mut packets = self.walked(seats, planes, stage, Self::delta)?;
            packets.extend(self.walked(seats, planes, stage + 1, Self::mixed)?);
            packets.extend(self.copied(seats, planes, stage)?);
            packets.extend(beside(stage)?);
            stages.push(packets);
        }
        let mut last = vec![self.answered(rows, planes, to)?];
        last.extend(self.copied(seats, planes, walk)?);
        stages.push(last);
        Ok(stages)
    }

    fn delta(&self, rows: usize, planes: &HeadPlanes, entry: u64) -> io::Result<Dispatch> {
        let heads = self.heads.len();
        let at = |plane: RowPlane| past(self.planes, plane.first);
        packet(
            Program::NanoDelta,
            planes.delta.stride / DELTA_VALUES,
            vec![
                (0, at(planes.convolved)),
                (8, at(planes.rates)),
                (16, entry),
                (24, at(planes.delta)),
                (32, heads as u64 | ((rows as u64) << 32)),
                (40, self.state as u64),
            ],
        )
    }

    /// Three strengths a head behind each row's exponents, from the projections `beta`. It is one group a row. `ones` are
    /// 256 of them.
    pub(super) fn strengths(
        &self,
        rows: usize,
        planes: &HeadPlanes,
        beta: Lines,
        ones: u64,
    ) -> io::Result<Dispatch> {
        let heads = self.heads.len();
        packet(
            Program::Elementwise,
            rows,
            elementwise_arguments(
                past(self.planes, planes.rates.first + heads),
                ones,
                beta.first,
                0,
                rows * 3 * heads,
                ElementwiseOp::SigmoidGate,
                3 * heads,
                [planes.rates.stride, 0, beta.stride, 0],
            ),
        )
    }

    /// The gate of what the delta rule answered and the norm of each head, the program of a decode step.
    pub(super) fn answered(
        &self,
        rows: usize,
        planes: &HeadPlanes,
        to: Lines,
    ) -> io::Result<Dispatch> {
        let at = |plane: RowPlane| past(self.planes, plane.first);
        let norm = StepNorm {
            answers: at(planes.delta),
            gates: at(planes.gate),
            gains: self.gain,
            to,
            tiles: (0, 0),
            heads: 0..self.heads.len(),
            rows,
        };
        norm.packet()
    }
}

/// The output product of a recurrent block over the normed rows of all heads, which lie on the first card. It is a BF16 one
/// with `noted`, the address of the fault words.
pub(super) fn recurrent_output(
    rows: usize,
    buffers: BlockBuffers,
    home: &RecurrentHome,
    output: ProductMatrix,
    sheet: &mut Sheet,
    noted: Option<u64>,
) -> io::Result<Vec<Dispatch>> {
    if home.heads.start != 0 {
        return Err(refused("the output product runs on the first card"));
    }
    let normed = HeadPlanes::of(&home.heads).normed;
    let from = Lines {
        first: past(home.planes, normed.first),
        stride: normed.stride,
    };
    let to = Lines {
        first: buffers.results,
        stride: STREAM_WORDS,
    };
    if let Some(faults) = noted {
        return single::grouped_runs(&[output], rows, from, to, faults);
    }
    let packet = over_rows(sheet, &[output], rows, from, to, false)?;
    Ok(packet.into_iter().collect())
}

/// Taps of the causal convolution, the row's own among them.
pub(super) const NANO_TAPS: usize = 4;

/// Card addresses of one sparse layer's stored rows on one card, in the first block of the pool.
#[derive(Clone, Copy, Debug)]
pub(super) struct SparseHome {
    pub(super) keys: u64,
    pub(super) values: u64,
}

/// The rows of a block whose shared pair runs on one card, with that card's own matrices.
#[derive(Clone, Debug)]
pub(super) struct Share {
    pub(super) rows: Range<usize>,
    pub(super) pair: ProductPair,
}

/// Cut `rows` between the cards, the first card's part first. `loads` is what the experts cost each card and
/// `tile` one full tile of the shared pair, which takes `most` rows. Only whole tiles move, so the cut adds none. Each
/// tile goes to the card that is least loaded so far, the lowest one of equals. The tiles are all alike, so no other
/// cut lets the fullest card finish earlier.
pub(super) fn level(rows: usize, loads: &[u64], tile: u64, most: usize) -> Vec<Range<usize>> {
    let mut loads = loads.to_vec();
    let mut tiles = vec![0; loads.len()];
    for _ in 0..rows.div_ceil(most) {
        let least = (0..loads.len()).min_by_key(|&rank| loads[rank]);
        if let Some(rank) = least {
            loads[rank] += tile;
            tiles[rank] += 1;
        }
    }
    let mut next = 0;
    tiles
        .into_iter()
        .map(|count| {
            let end = rows.min(next + count * most);
            std::mem::replace(&mut next, end)..end
        })
        .collect()
}

/// The rows of the shared pair on each card. `shared` holds every card's matrices of it, `experts` all 512 pairs.
pub(super) fn level_shares(
    rows: usize,
    order: &RoutedOrder,
    shared: &[ProductPair],
    experts: &[ProductPair],
) -> io::Result<Vec<Share>> {
    let Some(own) = shared.first() else {
        return Err(refused("a shared pair on no card"));
    };
    let mut loads = vec![0; shared.len()];
    for (span, pair) in order.offsets.windows(2).zip(experts) {
        *loads
            .get_mut(pair.up.rank)
            .ok_or_else(|| refused("an expert on no card"))? +=
            pair.cost((span[1] - span[0]) as usize);
    }
    Ok(level(rows, &loads, own.cost(WIDE_TOKENS), WIDE_TOKENS)
        .into_iter()
        .zip(shared)
        .map(|(rows, &pair)| Share { rows, pair })
        .collect())
}

/// One card's part of a routed block. Its results are its shared rows, then the rows `placed` names, in order.
#[derive(Clone, Debug, Default)]
pub(super) struct Picks {
    /// The rows of the block whose shared pair this card runs.
    pub(super) shared: Range<usize>,
    /// The shared pair's products, then the experts'.
    pub(super) ups: [Vec<Product>; 2],
    pub(super) downs: [Vec<Product>; 2],
    /// The sorted position of each expert row.
    pub(super) placed: Vec<usize>,
    /// The words of activations and of results.
    middle: usize,
    pub(super) used: usize,
}

impl Picks {
    fn add(&mut self, of: usize, pair: &ProductPair, input: u64, buffers: BlockBuffers) {
        let hidden = past(buffers.hidden, self.middle);
        self.ups[of].push(Product {
            matrix: pair.up,
            input,
            output: hidden,
        });
        self.downs[of].push(Product {
            matrix: pair.down,
            input: hidden,
            output: past(buffers.results, self.used),
        });
        self.middle += pair.up.rows;
        self.used += pair.down.rows;
    }
    /// Every up with its activation, then every down over the rows the ups wrote.
    pub(super) fn stages(&self, sheet: &mut Sheet) -> io::Result<Stages> {
        let mut stages = Vec::with_capacity(2);
        for ([shared, experts], activated) in [(&self.ups, true), (&self.downs, false)] {
            let mut stage = Vec::with_capacity(2);
            stage.extend(products(sheet, shared, activated)?);
            stage.extend(products(sheet, experts, activated)?);
            stages.push(stage);
        }
        Ok(stages)
    }
}

/// Each card's pairs: the shared pair of its own rows, then its own experts in order, all rows of one expert
/// together. The input is `[rows, 768]` latents and behind them the card's own shared rows.
pub(super) fn routed_picks(
    rows: usize,
    order: &RoutedOrder,
    shares: &[Share],
    experts: &[ProductPair],
    buffers: &[BlockBuffers],
) -> io::Result<Vec<Picks>> {
    let astray = || refused("a routed row on no card");
    if order.offsets.len() != experts.len() + 1 || order.order.len() != rows * GATES {
        return Err(astray());
    }
    let mut cards = vec![Picks::default(); buffers.len()];
    let mut next = 0;
    for (rank, share) in shares.iter().enumerate() {
        let (card, &buffers) = cards
            .get_mut(rank)
            .zip(buffers.get(rank))
            .ok_or_else(astray)?;
        if share.rows.start != next || share.rows.end < next || share.pair.up.rank != rank {
            return Err(refused("shared rows out of order"));
        }
        next = share.rows.end;
        card.shared = share.rows.clone();
        for own in 0..share.rows.len() {
            let input = past(buffers.rows(), rows * LATENT_WORDS + own * STREAM_WORDS);
            card.add(0, &share.pair, input, buffers);
        }
    }
    if next != rows {
        return Err(astray());
    }
    for (span, pair) in order.offsets.windows(2).zip(experts) {
        let rank = pair.up.rank;
        let (card, &buffers) = cards
            .get_mut(rank)
            .zip(buffers.get(rank))
            .ok_or_else(astray)?;
        for position in span[0] as usize..span[1] as usize {
            let row = *order.order.get(position).ok_or_else(astray)? as usize / GATES;
            let input = past(buffers.rows(), row * LATENT_WORDS);
            card.add(1, pair, input, buffers);
            card.placed.push(position);
        }
    }
    if cards
        .iter()
        .any(|card| card.middle > HIDDEN_WORDS || card.used > RESULT_WORDS)
    {
        return Err(refused("a routed block past its buffers"));
    }
    Ok(cards)
}

/// A flat copy of whole quads. A workgroup moves 512 of them, and the program skips the lanes past the count.
pub(super) fn copied_quads(to: u64, from: u64, quads: usize) -> io::Result<Dispatch> {
    packet(
        Program::CopyFlat,
        quads.div_ceil(512),
        vec![(0, to), (8, from), (16, quads as u64)],
    )
}

/// The packets of stages in order. Only the first packet of a stage waits.
fn in_order(stages: Stages) -> Vec<Dispatch> {
    let mut plan = Vec::new();
    for stage in stages {
        for (i, mut packet) in stage.into_iter().enumerate() {
            packet.barrier = i == 0;
            plan.push(packet);
        }
    }
    plan
}

/// The packets of a launch whose results stay on the card. Its last stage is one packet, which waits for all others
/// and carries the completion.
pub(super) fn kept(stages: Stages) -> io::Result<Vec<Dispatch>> {
    if stages.last().is_none_or(|stage| stage.len() != 1) {
        return Err(refused("a launch that ends beside other packets"));
    }
    let plan = in_order(stages);
    if plan.len() > MAX_DISPATCHES {
        return Err(refused("a launch of too many packets"));
    }
    Ok(plan)
}

/// The packets of a launch in order, closed by the copy of its `words` results to the host. Only the first packet
/// of a stage waits. The copy waits for all of them and carries the completion.
pub(super) fn landed(
    stages: Stages,
    to: u64,
    from: u64,
    words: usize,
) -> io::Result<Vec<Dispatch>> {
    if words == 0 || !words.is_multiple_of(4) || words > RESULT_WORDS {
        return Err(refused("results of no whole quads or past their buffer"));
    }
    let mut plan = in_order(stages);
    plan.push(copied_quads(to, from, words / 4)?);
    if plan.len() > MAX_DISPATCHES {
        return Err(refused("a launch of too many packets"));
    }
    Ok(plan)
}

/// Bytes past a rank's arena that a copy of whole quads may read behind the last row.
pub(super) const QUAD_BYTES: usize = 16;

/// The copies that bring byte ranges of an arena into the results, and the first byte of each there.
pub(super) struct Fetch {
    pub(super) stage: Vec<Dispatch>,
    pub(super) places: Vec<usize>,
    /// FP32 words of the results the copies fill.
    pub(super) words: usize,
}

/// Copies as many of `ranges` as one launch takes, each an address and its bytes. Rows start on lines of their own.
pub(super) fn fetch(ranges: &[(u64, usize)], results: u64) -> io::Result<Fetch> {
    let mut fetch = Fetch {
        stage: Vec::new(),
        places: Vec::new(),
        words: 0,
    };
    for &(from, bytes) in ranges.iter().take(MAX_DISPATCHES - 1) {
        let place = fetch.words * 4;
        let end = place + bytes.next_multiple_of(64);
        if end > RESULT_WORDS * 4 {
            break;
        }
        if bytes == 0 || !from.is_multiple_of(4) {
            return Err(refused("a stored row that is not whole words"));
        }
        let to = results + place as u64;
        fetch
            .stage
            .push(copied_quads(to, from, bytes.div_ceil(QUAD_BYTES))?);
        fetch.places.push(place);
        fetch.words = end / 4;
    }
    if fetch.places.is_empty() {
        return Err(refused("a stored row that fits no launch"));
    }
    Ok(fetch)
}

/// Bytes of a matrix in a list in card memory: the address of its weights, or zero for none, and that of its input.
pub(super) const LISTED_BYTES: usize = 16;

/// The products of the matrices that ten entries of a list in card memory name when the packet runs, each over its own
/// row. They are alike but for their weights, of which `matrix` has any. The answers lie one behind the other in the order
/// of the list, and an entry of none leaves its place as it was.
pub(super) fn listed_products(
    matrix: ProductMatrix,
    list: u64,
    output: u64,
    activated: bool,
) -> io::Result<Dispatch> {
    let mut packet = lone_runs(&[matrix], 0, output, activated)?;
    let waves = packet.workgroups;
    packet.workgroups *= GATES as u32;
    for (offset, value) in &mut packet.arguments {
        match offset {
            0 => *value = list,
            // no skip a run can have: the program reads the list
            40 => *value = u64::from(u32::MAX) | (u64::from(waves) << 32),
            _ => {}
        }
    }
    Ok(packet)
}

/// One matrix over one token row: a wave for every [`TILE_ROWS`] matrix rows, whatever the type.
pub(super) fn lone_product(product: Product, activated: bool) -> io::Result<Dispatch> {
    lone_runs(&[product.matrix], product.input, product.output, activated)
}

/// The same over runs of one matrix, whose answers lie side by side. The runs are of one length and evenly apart, as
/// [`head_runs`] cuts them.
pub(super) fn lone_runs(
    runs: &[ProductMatrix],
    input: u64,
    output: u64,
    activated: bool,
) -> io::Result<Dispatch> {
    let &[matrix, ..] = runs else {
        return Err(refused("a product of no matrix"));
    };
    let matrix = matrix.checked()?;
    let own = (matrix.rows * matrix.stride()) as u64;
    let step = match runs {
        [first, second, ..] => second.weights.wrapping_sub(first.weights),
        _ => own,
    };
    let even = runs.iter().zip(0..).all(|(&run, index)| {
        run == ProductMatrix {
            weights: matrix.weights.wrapping_add(index * step),
            ..matrix
        }
    });
    let skip = step
        .checked_sub(own)
        .and_then(|skip| u32::try_from(skip).ok())
        .filter(|_| even)
        .ok_or_else(|| refused("runs of a matrix that are not evenly apart"))?;
    let waves = matrix.rows / TILE_ROWS;
    let run = if runs.len() > 1 { waves } else { 0 };
    let turns = (matrix.columns / TURN_COLUMNS) as u64;
    let flag = if activated { ACTIVATED } else { 0 };
    packet(
        matrix.storage.lone(),
        waves * runs.len(),
        vec![
            (0, matrix.weights),
            (8, input),
            (16, output),
            (24, turns | (u64::from(matrix.storage.code) << 32) | flag),
            (32, matrix.map),
            (40, u64::from(skip) | ((run as u64) << 32)),
        ],
    )
}
