// =============================================================================
// File: plan.rs
// Description: The packets of a NemoChonk prompt block and of a one-token step, from card addresses alone.
// Example: let stages = pair_stages(rows, buffers, &pair, &mut sheet)?;
// =============================================================================

//! A stage is a list of packets that may run beside each other. The first packet of a stage waits for every
//! packet before it. No function here reads or writes a card.

use super::{
    BLOCK_ROWS, GATES, LATENT_WORDS, PAIR_WORDS, QUERY_WORDS, SEAT_POSITIONS, STREAM_WORDS, refused,
};
use crate::kernels::program::{Dispatch, MAX_DISPATCHES, Program};
use crate::kernels::qwen::{ElementwiseOp, elementwise_arguments, elementwise_flat};
use crate::kernels::stream::{self, NormStrides};
use std::io;
use std::ops::Range;
use tenta_schedule::routed::RoutedOrder;
use tenta_tensor_parallel::partition::slice_positions;

pub(super) type Stages = Vec<Vec<Dispatch>>;

/// Matrix rows and token rows of one tile, and the words of its record, as `nano_product_tiles` has them.
const TILE_ROWS: usize = 4;
pub(super) const TILE_TOKENS: usize = 8;
pub(super) const TILE_RECORD: usize = 16;
/// The most token rows of one tile of `nano_expert_tiles` and `nano_wide_tiles`, whose record counts its inputs in units
/// of this many bytes.
const WIDE_TOKENS: usize = 16;
const INPUT_UNIT: usize = 1024;
const _: () = assert!(HIDDEN_WORDS * 4 / INPUT_UNIT <= u16::MAX as usize);
const _: () = assert!(INPUT_WORDS * 4 / INPUT_UNIT <= u16::MAX as usize);
/// Matrix columns of one turn of the tile programs.
const TURN_COLUMNS: usize = 256;
/// The most tiles of one launch, up and down: the experts' and the shared pair's. The last tile of each of the
/// 512 experts may hold one row.
pub(super) const TILE_LIMIT: usize = 2
    * ((GATES * BLOCK_ROWS + (TILE_TOKENS - 1) * tenta_execution_artifact::NEMOCHONK_EXPERTS)
        / TILE_TOKENS
        + BLOCK_ROWS.div_ceil(TILE_TOKENS));
/// Bit 31 of the product's type word: store the activation of the row sum.
const ACTIVATED: u64 = 1 << 63;

/// Positions of one tile of attention partials, its heads, and the words of one head's record: 256 values, a
/// maximum and a mass.
pub(super) const PARTIAL_POSITIONS: usize = 32;
pub(super) const PARTIAL_HEADS: usize = 16;
pub(super) const HEAD_RECORD: usize = 258;
/// FP32 words of one tile of partials.
const PARTIAL_TILE: usize = PARTIAL_HEADS * HEAD_RECORD;
/// FP32 words of the partials one launch may leave on a card: 512 tiles.
pub(super) const PARTIAL_LIMIT: usize = 512 * PARTIAL_TILE;

/// FP32 words of a card's results. Every pick of a routed block may lie on one card, the shared rows beside them.
pub(super) const RESULT_WORDS: usize = BLOCK_ROWS * (STREAM_WORDS + GATES * LATENT_WORDS);
const _: () = assert!(PARTIAL_LIMIT <= RESULT_WORDS);
/// The selected positions come first, then up to 4,096 words a row.
pub(super) const INPUT_WORDS: usize = SEAT_POSITIONS + BLOCK_ROWS * 4096;
const _: () = assert!(BLOCK_ROWS * (LATENT_WORDS + STREAM_WORDS) <= BLOCK_ROWS * 4096);
/// Activations of one launch: every pick of a row may lie on one card, its shared pair beside them.
pub(super) const HIDDEN_WORDS: usize = BLOCK_ROWS * (GATES + 1) * PAIR_WORDS;

/// Heads of a recurrent layer. Each has one decay.
pub(super) const DECAYS: usize = 24;
/// Heads that stay together on a card: their 256 delta words fill a turn of the output product and a group of the
/// gate, and a tile of four matrix rows holds one strength of each.
pub(super) const HEAD_UNIT: usize = 4;
/// Words of a query or a key of one head, and of a value, which is also the head's part of a delta row.
const KEY_WORDS: usize = 128;
pub(super) const HEAD_WORDS: usize = 64;
/// Rows of one wave of the convolution (`SLICE_ROWS` of its generator), and value words of one group of the delta rule.
const MIX_ROWS: usize = 32;
const DELTA_VALUES: usize = 8;
/// Bands of all heads in q, k, v, beta and gate, and the words of a head in each band.
pub(super) const HEAD_BANDS: [(usize, usize); 5] = [
    (1, KEY_WORDS),
    (3, KEY_WORDS),
    (3, HEAD_WORDS),
    (3, 1),
    (1, HEAD_WORDS),
];
/// Words of one head in a mixed row: a query, three keys and three values.
const HEAD_LANES: usize = 4 * KEY_WORDS + 3 * HEAD_WORDS;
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
}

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
    pub(super) gated: RowPlane,
    /// The normed rows of all heads. Only the first card has them: the output product runs there.
    pub(super) normed: RowPlane,
    /// The first of 256 ones the sigmoid gate multiplies, written once at the load.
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
            first: 0,
            stride: own * HEAD_LANES,
            rows,
        };
        let beta = projected.behind(128);
        let gate = beta.behind(own * HEAD_WORDS);
        let convolved = gate.behind(own * HEAD_LANES);
        let rates = convolved.behind(own * HEAD_RATES);
        let delta = rates.behind(own * HEAD_WORDS);
        let gated = delta.behind(own * HEAD_WORDS);
        let normed = gated.behind(if heads.start == 0 { DELTA_WORDS } else { 0 });
        Self {
            projected,
            beta,
            gate,
            convolved,
            rates,
            delta,
            gated,
            normed,
            ones: normed.end(),
        }
    }
    pub(super) const fn words(&self) -> usize {
        self.ones + 256
    }
}

/// The card address `words` FP32 words past `base`.
pub(super) fn past(base: u64, words: usize) -> u64 {
    base + (words * 4) as u64
}

/// A matrix storage the tile program reads: elements and bytes of a block, and the instructions a wave issues
/// for each turn, counted in `nano_product_tiles_gfx1201_v1.s`. The count only chooses which card runs a shared
/// row, and no bit follows from that.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct TileStorage {
    pub(super) code: u32,
    pub(super) elements: usize,
    pub(super) bytes: usize,
    turn: u64,
}

const fn storage(code: u32, elements: usize, bytes: usize, turn: u64) -> TileStorage {
    TileStorage {
        code,
        elements,
        bytes,
        turn,
    }
}

/// By GGUF type: F32, `Q8_0`, BF16, MXFP4, `Q6_K`, `IQ3_XXS` and `IQ3_S`.
pub(super) const TILE_STORAGES: [TileStorage; 7] = [
    storage(0, 32, 128, 242),
    storage(8, 32, 34, 357),
    storage(30, 32, 64, 274),
    storage(39, 32, 17, 533),
    storage(14, 256, 210, 420),
    storage(18, 256, 98, 677),
    storage(21, 256, 110, 657),
];
/// Instructions of a tile's wave outside its turns.
const AROUND_TURNS: u64 = 270;
/// The same for the two programs whose wave takes eight or sixteen token rows.
const AROUND_WIDE_TURNS: [u64; 2] = [260, 440];

/// Only the last hidden row reaches this projection. The single-row kernel reads Q5_K.
pub(super) const Q5_HEAD: TileStorage = storage(13, 256, 176, 0);

impl TileStorage {
    pub(super) fn of(code: u32) -> Option<Self> {
        TILE_STORAGES.into_iter().find(|s| s.code == code)
    }
    /// Whether the program reads the type through its lane table.
    pub(super) const fn indexed(self) -> bool {
        self.elements == TURN_COLUMNS
    }
    /// The program whose tiles take up to sixteen token rows of the type, and the instructions of its turn over eight
    /// and over sixteen of them.
    pub(super) const fn wide(self) -> Option<(Program, [u64; 2])> {
        match self.code {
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
}

impl ProductMatrix {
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
        {
            return Err(refused("a matrix no tile can read"));
        }
        Ok(self)
    }
    /// Bytes of one stored row.
    pub(super) const fn stride(&self) -> usize {
        self.columns / self.storage.elements * self.storage.bytes
    }
    /// The most token rows one tile of [`products`] takes.
    pub(super) fn tile_tokens(&self) -> usize {
        match self.storage.wide() {
            Some(_) => WIDE_TOKENS,
            None => TILE_TOKENS,
        }
    }
    /// Instructions the waves of [`products`] issue for the matrix over `count` token rows.
    pub(super) fn cost(&self, count: usize) -> u64 {
        let turns = (self.columns / TURN_COLUMNS) as u64;
        let quads = (self.rows / TILE_ROWS) as u64;
        let Some((_, turn)) = self.storage.wide() else {
            let tiles = count.div_ceil(TILE_TOKENS) as u64;
            return quads * tiles * (turns * self.storage.turn + AROUND_TURNS);
        };
        // A tile of up to eight rows runs the narrow loop. Only the last one of a matrix can.
        let rest = count % WIDE_TOKENS;
        let narrow = (1..=TILE_TOKENS).contains(&rest);
        let tiles = [narrow, rest > TILE_TOKENS].map(u64::from);
        let full = (count / WIDE_TOKENS) as u64;
        let wave = |of: usize| turns * turn[of] + AROUND_WIDE_TURNS[of];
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
    /// Rows that fill the tiles of both products.
    fn tile_tokens(&self) -> usize {
        self.up.tile_tokens().max(self.down.tile_tokens())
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
}

impl Sheet {
    /// Records for a table at `address`, which holds [`TILE_LIMIT`] of them.
    pub(super) fn at(address: u64) -> Self {
        Self {
            address,
            words: Vec::new(),
        }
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
/// sixteen rows in the types [`TileStorage::wide`] names a program for, else of up to eight. The bits are the same.
/// Their results lie a fixed pitch apart, the same for all weights. Other weights may leave theirs anywhere behind
/// the first result.
pub(super) fn products(
    sheet: &mut Sheet,
    list: &[Product],
    activated: bool,
) -> io::Result<Option<Dispatch>> {
    let wide = list.first().and_then(|first| first.matrix.storage.wide());
    let program = wide.map_or(Program::NanoProductTiles, |(program, _)| program);
    tiled(sheet, list, activated, program)
}

/// [`products`] in tiles of up to eight rows, whatever the type.
pub(super) fn narrow_products(
    sheet: &mut Sheet,
    list: &[Product],
    activated: bool,
) -> io::Result<Option<Dispatch>> {
    tiled(sheet, list, activated, Program::NanoProductTiles)
}

fn tiled(
    sheet: &mut Sheet,
    list: &[Product],
    activated: bool,
    program: Program,
) -> io::Result<Option<Dispatch>> {
    if list.iter().any(|product| product.matrix.storage == Q5_HEAD) {
        return Err(refused("Q5_K requires the single-row output projection"));
    }
    let Some(first) = list.first() else {
        return Ok(None);
    };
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
    let wide = program != Program::NanoProductTiles;
    let most = if wide { WIDE_TOKENS } else { TILE_TOKENS };
    let before = sheet.words.len();
    let table = past(sheet.address, before);
    for same in list.chunk_by(|a, b| a.matrix.weights == b.matrix.weights) {
        for tile in same.chunks(most) {
            let last = tile.len() - 1;
            sheet.words.extend([
                near(tile[0].matrix.weights, weights)?,
                near(tile[0].output, first.output)?,
                tile.len() as u32,
                0,
            ]);
            // A slot past the live rows repeats the last one. The wave reads it and stores nothing.
            let place = |slot: usize| near(tile[slot.min(last)].input, input);
            for slot in 0..TILE_TOKENS {
                sheet.words.push(if wide {
                    counted(place(2 * slot)?)? | (counted(place(2 * slot + 1)?)? << 16)
                } else {
                    place(slot)?
                });
            }
            sheet.words.extend([0; 4]);
        }
    }
    let tiles = (sheet.words.len() - before) / TILE_RECORD;
    let workgroups = tiles * (rows / TILE_ROWS);
    // The program divides a workgroup by the tiles with one multiplication, which is exact below this bound.
    if sheet.words.len() > TILE_LIMIT * TILE_RECORD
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

/// Card addresses of one card's block buffers. The results are the ones in card memory.
#[derive(Clone, Copy, Debug)]
pub(super) struct BlockBuffers {
    pub(super) input: u64,
    pub(super) hidden: u64,
    pub(super) results: u64,
}

impl BlockBuffers {
    /// The rows of a launch, behind the selected positions.
    fn rows(self) -> u64 {
        past(self.input, SEAT_POSITIONS)
    }
}

/// Every matrix over the same rows, one packet a matrix, and the words of all results. The rows of one matrix
/// lie together.
pub(super) fn product_stage(
    rows: usize,
    buffers: BlockBuffers,
    matrices: &[ProductMatrix],
    sheet: &mut Sheet,
) -> io::Result<(Vec<Dispatch>, usize)> {
    let mut stage = Vec::with_capacity(matrices.len());
    let mut used = 0;
    for &matrix in matrices {
        if matrix.storage == Q5_HEAD {
            if rows != 1
                || matrices.len() != 1
                || matrix.rows != super::NANO.vocabulary
                || matrix.columns != STREAM_WORDS
            {
                return Err(refused("invalid Q5_K output geometry"));
            }
            matrix.checked()?;
            stage.push(Dispatch {
                program: Program::NanoProduct,
                barrier: true,
                workgroups: u32::try_from(matrix.rows).map_err(super::other)?,
                arguments: vec![
                    (0, matrix.weights),
                    (8, buffers.rows()),
                    (16, buffers.results),
                    (
                        24,
                        (matrix.columns / Q5_HEAD.elements) as u64
                            | (u64::from(Q5_HEAD.code) << 32),
                    ),
                    (32, matrix.map),
                ],
            });
            return Ok((stage, matrix.rows));
        }
        let from = Lines {
            first: buffers.rows(),
            stride: matrix.columns,
        };
        let to = Lines {
            first: past(buffers.results, used),
            stride: matrix.rows,
        };
        stage.extend(over_rows(sheet, &[matrix], rows, from, to, false)?);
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
    /// q, k, v, beta and gate: the runs [`head_runs`] gives.
    pub(super) inputs: [Vec<ProductMatrix>; 5],
    /// The block's own [`HeadPlanes`].
    pub(super) planes: u64,
    pub(super) history: u64,
    pub(super) state: u64,
    /// The taps of the card's channels, packed.
    pub(super) conv: u64,
    /// The gain of the card's first head.
    pub(super) gain: u64,
}

/// One card's packets for a recurrent block, in two launches. The host writes the exponents while the first runs.
pub(super) struct RecurrentStages {
    /// The products, the convolution and the unit rows. They touch no rate.
    pub(super) mixed: Stages,
    /// The strengths, the delta rule, its gate and the norm.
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
/// rows in order inside their programs, from the state the last block left. No head reads another one, so the heads
/// may lie on any cards. The first card's normed rows go to their place in its plane, those of another card to its
/// results, packed.
pub(super) fn recurrent_stages(
    rows: usize,
    buffers: BlockBuffers,
    home: &RecurrentHome,
    sheet: &mut Sheet,
) -> io::Result<RecurrentStages> {
    if !(1..=BLOCK_ROWS).contains(&rows) {
        return Err(refused("a block of no or too many rows"));
    }
    let heads = home.heads.len();
    let whole = |head: usize| head.is_multiple_of(HEAD_UNIT) && head <= DECAYS;
    if heads == 0 || !whole(home.heads.start) || !whole(home.heads.end) {
        return Err(refused("a card steps no whole units of heads"));
    }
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
        first.extend(over_rows(sheet, runs, rows, from, to, false)?);
    }
    let to = if home.heads.start == 0 {
        Lines {
            first: past(home.planes, planes.normed.first),
            stride: planes.normed.stride,
        }
    } else {
        Lines {
            first: buffers.results,
            stride: planes.gated.stride,
        }
    };
    Ok(RecurrentStages {
        mixed: vec![first, vec![home.mixing(rows, &planes)?]],
        stepped: home
            .stepping(rows, &planes, to)?
            .map(|packet| vec![packet])
            .into(),
    })
}

impl RecurrentHome {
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

    /// The convolution of the projected rows, with the unit norm of their queries and keys. It reads no rate.
    pub(super) fn mixing(&self, rows: usize, planes: &HeadPlanes) -> io::Result<Dispatch> {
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
                (0x10, self.history),
                (0x18, self.conv),
                (0x20, word(channels, rows)),
                (0x28, word(4 * self.heads.len(), slices.ilog2() as usize)),
            ],
        )
    }

    /// The strengths, the delta rule, its gate, and the norm, whose rows go to `to`. Each reads what the one before it
    /// wrote, and the first two the row's exponents.
    pub(super) fn stepping(
        &self,
        rows: usize,
        planes: &HeadPlanes,
        to: Lines,
    ) -> io::Result<[Dispatch; 4]> {
        let heads = self.heads.len();
        let at = |plane: RowPlane| past(self.planes, plane.first);
        // One group a row: three strengths a head behind the row's exponents.
        let strengths = packet(
            Program::Elementwise,
            rows,
            elementwise_arguments(
                past(at(planes.rates), heads),
                past(self.planes, planes.ones),
                at(planes.beta),
                0,
                rows * 3 * heads,
                ElementwiseOp::SigmoidGate,
                3 * heads,
                [planes.rates.stride, 0, planes.beta.stride, 0],
            ),
        )?;
        let delta = packet(
            Program::NanoDelta,
            planes.delta.stride / DELTA_VALUES,
            vec![
                (0, at(planes.convolved)),
                (8, at(planes.rates)),
                (16, self.state),
                (24, at(planes.delta)),
                (32, heads as u64 | ((rows as u64) << 32)),
            ],
        )?;
        let count = rows * planes.delta.stride;
        let gated = packet(
            Program::Elementwise,
            count / 256,
            elementwise_flat(
                at(planes.gated),
                at(planes.delta),
                at(planes.gate),
                0,
                count,
                ElementwiseOp::SiluGate,
            ),
        )?;
        // Heads of 64, each with its own part of the gain.
        let strides = |row: usize| NormStrides {
            row,
            group: HEAD_WORDS,
        };
        let norm = stream::norm(
            to.first,
            at(planes.gated),
            self.gain,
            HEAD_WORDS,
            heads,
            rows,
            strides(planes.gated.stride),
            strides(to.stride),
            heads,
            1e-5,
            None,
        )?;
        let norm = packet(
            Program::StreamNorm,
            norm.workgroups as usize,
            norm.arguments,
        )?;
        Ok([strengths, delta, gated, norm])
    }
}

/// The output product of a recurrent block over the normed rows of all heads, which lie on the first card.
pub(super) fn recurrent_output(
    rows: usize,
    buffers: BlockBuffers,
    home: &RecurrentHome,
    output: ProductMatrix,
    sheet: &mut Sheet,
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
    let packet = over_rows(sheet, &[output], rows, from, to, false)?;
    Ok(packet.into_iter().collect())
}

/// Taps of the causal convolution, the row's own among them.
pub(super) const NANO_TAPS: usize = 4;

/// Card addresses of one sparse layer's stored rows on one card, and how many rows it has room for there.
#[derive(Clone, Copy, Debug)]
pub(super) struct SparseHome {
    pub(super) keys: u64,
    pub(super) values: u64,
    pub(super) room: usize,
}

/// FP32 words of the partials one card stores for a row that sees `visible` positions.
pub(super) fn partial_words(rank: usize, ranks: usize, visible: usize) -> usize {
    slice_positions(visible, rank, ranks).div_ceil(PARTIAL_POSITIONS) * PARTIAL_TILE
}

/// The rows of one attention launch.
#[derive(Clone, Debug)]
pub(super) struct PartialBatch {
    /// The first word of each row's records on each card.
    pub(super) places: Vec<Vec<usize>>,
    /// The words each card uses.
    pub(super) used: Vec<usize>,
}

/// The rows from `rows.start` whose partials fit one launch. `stored` positions lay in the cache before the
/// block, and a row sees its own.
pub(super) fn partial_batch(
    stored: usize,
    rows: Range<usize>,
    ranks: usize,
) -> io::Result<PartialBatch> {
    let mut used = vec![0; ranks];
    let mut places = Vec::new();
    for row in rows {
        let next = used
            .iter()
            .enumerate()
            .map(|(rank, words)| words + partial_words(rank, ranks, stored + row + 1))
            .collect::<Vec<_>>();
        if next.iter().any(|&words| words > PARTIAL_LIMIT) {
            break;
        }
        places.push(std::mem::replace(&mut used, next));
    }
    if places.is_empty() {
        return Err(refused("an attention row that fits no launch"));
    }
    Ok(PartialBatch { places, used })
}

/// The partials of consecutive rows on one card. `rows` pairs the positions a row sees with the word its records
/// start at. A row's query is the next 4,096 words of the input.
pub(super) fn partial_stage(
    (rank, ranks): (usize, usize),
    buffers: BlockBuffers,
    home: SparseHome,
    rows: &[(usize, usize)],
) -> io::Result<Vec<Dispatch>> {
    let mut stage = Vec::with_capacity(rows.len());
    for (i, &(visible, place)) in rows.iter().enumerate() {
        let count = slice_positions(visible, rank, ranks);
        if count == 0 {
            continue;
        }
        let words = partial_words(rank, ranks, visible);
        if place + words > PARTIAL_LIMIT {
            return Err(refused("attention partials past their launch"));
        }
        let plane = (home.room * 256) as u64;
        let spans = [
            (home.keys, plane),
            (home.values, plane),
            (
                past(buffers.rows(), i * QUERY_WORDS),
                (QUERY_WORDS * 4) as u64,
            ),
            (buffers.input, (SEAT_POSITIONS * 4) as u64),
            (past(buffers.results, place), (words * 4) as u64),
        ];
        let count = u32::try_from(count).map_err(super::other)?;
        let room = u32::try_from(home.room).map_err(super::other)?;
        stage.push(
            Dispatch::nano_partial(count, room, false, spans)
                .ok_or_else(|| refused("an attention row outside its cache"))?,
        );
    }
    Ok(stage)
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
    let most = own.tile_tokens();
    Ok(level(rows, &loads, own.cost(most), most)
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
    ups: [Vec<Product>; 2],
    downs: [Vec<Product>; 2],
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

/// The types whose lone token row the tile program serves faster, taken over whole one-token steps. `Q6_K` stays with
/// `nano_product`: its lone tiles are faster by themselves, and a step with them was slower. No tile reads `Q5_K`.
/// Both programs give a row the same bits.
const LONE_TILED: [u32; 6] = [0, 8, 18, 21, 30, 39];
/// The record of one tile with one live row, whose weights, input and output are the packet's own.
pub(super) const LONE_RECORD: [u32; TILE_RECORD] = [0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];

impl Sheet {
    /// Records for a table at `address` that begins with [`LONE_RECORD`], which every [`lone_product`] there names.
    pub(super) fn lone(address: u64) -> Self {
        Self {
            address,
            words: LONE_RECORD.to_vec(),
        }
    }
}

/// One matrix over one token row, for a card whose table at `table` begins with [`LONE_RECORD`].
pub(super) fn lone_product(table: u64, product: Product, activated: bool) -> io::Result<Dispatch> {
    let Product {
        matrix,
        input,
        output,
    } = product;
    let TileStorage { code, elements, .. } = matrix.storage;
    if LONE_TILED.contains(&code) {
        let mut sheet = Sheet::at(table);
        return narrow_products(&mut sheet, &[product], activated)?
            .filter(|_| sheet.words == LONE_RECORD)
            .ok_or_else(|| refused("a lone row of another record"));
    }
    let blocks = (matrix.columns / elements) as u64;
    let flag = if activated { ACTIVATED } else { 0 };
    packet(
        Program::NanoProduct,
        matrix.rows,
        vec![
            (0, matrix.weights),
            (8, input),
            (16, output),
            (24, blocks | (u64::from(code) << 32) | flag),
            (32, matrix.map),
        ],
    )
}
