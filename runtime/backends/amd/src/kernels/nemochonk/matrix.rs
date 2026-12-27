// =============================================================================
// File: matrix.rs
// Description: The packets of the NemoChonk prompt products on the integer matrix unit: the quantizer of FP32 rows to token tiles, and the products of a list of matrices over them.
// Example: let packets = [quantized(&rows, tiles)?, matrix_products(&mut parts, &list, tiles, Leaves::Rows { .. })?];
// =============================================================================

//! **The encoding.** An activation row has the scale `d = m / 127` for every [`SPAN_COLUMNS`], `m` their largest
//! magnitude, and the codes `rne(x · (127 / m))`. It is stored with each block of 32 columns. A result starts at `+0.0` and
//! takes the blocks in ascending order, `acc = fma(f32(I) · d, w, acc)`, with `I` the exact integer dot of the block's codes
//! and `w` the scale of the matrix row's block. A `Q8_0` row takes the four blocks of a span before their one scale: with
//! `M = 1.5 · 2^23`, `s = (M + I0) · w0`, then `s = fma(M + Ib, wb, s)`, `s = fma(((w0 + w1) + w2) + w3, -M, s)` and
//! `acc = fma(s, d, acc)`. An MXFP4 row that lies by its rows takes a span as one integer sum: with `2^(e0 - 127)` to
//! `2^(e3 - 127)` its blocks' scales and `E = max(e0 .. e3) - 3`, block `b` has twice its values times `2^(eb - E)` for codes, a
//! finer one than `2^E` its codes rounded to it, and `acc = fma(f32(I) · d, 2^(E - 128), acc)`. One that lies by its columns
//! takes a block after another. `Q6_K`, `IQ2_S` and `IQ2_XS` store an integer scale for
//! every sixteen columns: there `I` is the sum of the dots of the block's two halves, each times its integer, and `w` the
//! scale of the 256 columns. `Q5_K` and `Q4_K` store a minimum `m` below which no code lies: there
//! `acc = fma(fma(f32(sum of the token's codes), -m, f32(I) · w), d, acc)`. So a result's bits depend on its matrix row
//! and its token row alone, not on the tile, the block or the prompt cut they were computed in.
//!
//! [`CodeWidth::Int16`] is `Q16B32`: of a block of 32 values the scale `d = m / 32639` and the codes `rne(x · (32639 / m))`. A code is
//! `256 · upper + lower` of two signed bytes, and the matrix unit takes each half as it takes a `Q8B32` row. The two dots,
//! joined the same way, are the one integer `I`, rounded once to FP32. The rest of the definition is the same.
//!
//! **A token tile** is sixteen rows. For every block of 32 columns it holds sixteen FP32 scales and then 32 lanes of
//! sixteen codes: lane `16 h + t` has token `t`, and the columns [`column`] gives half `h`. Matrices of every type read
//! the same tiles. Codes of two bytes have a second run of 32 lanes for their lower halves behind the first one.
//!
//! **Live neurons.** The activation of an expert is zero wherever its sum is not above zero, about four times of five. Its
//! up product over codes of two bytes can put the live neurons of each block of 32 in front and list them ([`listing`]),
//! and a down matrix that lies by its columns ([`turned`]) is then read at theirs alone ([`turned_products`]). A prompt's
//! records of up to 64 rows have few neurons that are live in none, so their product reads such a matrix whole. No bit of a
//! result changes by either. `nano_live` of the forge has the layout and the list.

use super::plan::{Lines, ProductMatrix, TileStorage, past, tile_magic};
use super::refused;
use super::script::clear_waves;
use crate::kernels::program::{
    Dispatch, NANO_INT8_TABLE_BYTES, NANO_LIVE_LIST, NANO_LIVE_SCALES, NANO_PICKED_SEGMENT, Program,
};
use std::io;
use std::ops::Range;

/// Columns of one block.
const BLOCK_COLUMNS: usize = 32;
/// The columns whose codes of one byte have one scale. A product that leaves such codes makes it in a workgroup, whose rows
/// they are.
pub(super) const SPAN_COLUMNS: usize = 128;
/// Token rows of a token tile, and the matrix rows of one wave.
pub(super) const TILE_ROWS: usize = 16;
const WAVE_ROWS: usize = 32;
/// Token rows of a record of [`turned_products`] over codes of two bytes, and the matrix rows of one of its waves.
const TURNED_ROWS: usize = 4;
const TURNED_WAVE_ROWS: usize = 64;
/// Blocks of one wave of the quantizer, and of one turn of a product.
const QUANTIZED_BLOCKS: usize = 8;
const TURN_BLOCKS: usize = 4;
/// Words of the record of one part.
pub(super) const PART_WORDS: usize = 8;
/// The slot of a list that names no row, and the slots of a tile behind the end of the list.
pub(super) const NO_ROW: u32 = u32::MAX;
pub(super) const NO_TILE: u32 = u32::MAX - 1;

/// How many bytes a code of an activation has.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum CodeWidth {
    Int8,
    Int16,
}

impl CodeWidth {
    /// Bytes of one block of a token tile.
    pub(super) const fn step_bytes(self) -> usize {
        match self {
            Self::Int8 => 64 + 512,
            Self::Int16 => 64 + 2 * 512,
        }
    }
    /// Bytes of one token tile of rows of `columns`.
    pub(super) const fn tile_bytes(self, columns: usize) -> usize {
        columns / BLOCK_COLUMNS * self.step_bytes()
    }
    /// Token tiles of one wave.
    const fn wave_tiles(self) -> usize {
        match self {
            Self::Int8 => 4,
            Self::Int16 => 2,
        }
    }
    /// The most token rows of one record.
    pub(super) const fn record_rows(self) -> usize {
        self.wave_tiles() * TILE_ROWS
    }
    /// The same of a down of [`turned_products`].
    pub(super) const fn turned_rows(self) -> usize {
        match self {
            Self::Int8 => self.record_rows(),
            Self::Int16 => TURNED_ROWS,
        }
    }
    const fn quantizer(self) -> Program {
        match self {
            Self::Int8 => Program::NanoInt8Quantize,
            Self::Int16 => Program::NanoInt16Quantize,
        }
    }
    /// The matrix rows of a workgroup, and the blocks of a turn of its loop. A type of 256 columns takes them all in one.
    fn group(self, storage: TileStorage, leaves: Leaves) -> (usize, usize) {
        let shares =
            self == Self::Int8 && (matches!(storage.code, 8 | 39) || leaves == Leaves::Activated);
        let together = if shares { SPAN_COLUMNS } else { WAVE_ROWS };
        let least = match (self, storage.code) {
            (Self::Int8, 8 | 39) => 2 * SPAN_COLUMNS / BLOCK_COLUMNS,
            _ => TURN_BLOCKS,
        };
        (together, least.max(storage.elements / BLOCK_COLUMNS))
    }
    /// The program of a stored type that leaves FP32 rows, and the one that leaves the activations of its sums.
    pub(super) const fn programs(self, code: u32) -> Option<(Program, Option<Program>)> {
        match self {
            Self::Int8 => unit_programs(code),
            Self::Int16 => wide_programs(code),
        }
    }
}

/// The column of a block at byte `at` of the sixteen codes of half `half`: the first eight bytes enter the first matrix
/// step, which takes the block's first sixteen columns.
#[cfg(test)]
pub(super) const fn column(half: usize, at: usize) -> usize {
    16 * (at / 8) + 8 * half + at % 8
}

const fn unit_programs(code: u32) -> Option<(Program, Option<Program>)> {
    match code {
        8 => Some((Program::NanoInt8Q8, Some(Program::NanoInt8Q8Up))),
        39 => Some((Program::NanoInt8Mxfp4, Some(Program::NanoInt8Mxfp4Up))),
        14 => Some((Program::NanoInt8Q6k, Some(Program::NanoInt8Q6kUp))),
        21 => Some((Program::NanoInt8Iq3s, None)),
        18 => Some((Program::NanoInt8Iq3xxs, None)),
        13 => Some((Program::NanoInt8Q5k, Some(Program::NanoInt8Q5kUp))),
        12 => Some((Program::NanoInt8Q4k, Some(Program::NanoInt8Q4kUp))),
        23 => Some((Program::NanoInt8Iq4xs, Some(Program::NanoInt8Iq4xsUp))),
        22 => Some((Program::NanoInt8Iq2s, None)),
        17 => Some((Program::NanoInt8Iq2xs, Some(Program::NanoInt8Iq2xsUp))),
        16 => Some((Program::NanoInt8Iq2xxs, Some(Program::NanoInt8Iq2xxsUp))),
        19 => Some((Program::NanoInt8Iq1s, None)),
        _ => None,
    }
}

const fn wide_programs(code: u32) -> Option<(Program, Option<Program>)> {
    match code {
        8 => Some((Program::NanoInt16Q8, Some(Program::NanoInt16Q8Up))),
        39 => Some((Program::NanoInt16Mxfp4, Some(Program::NanoInt16Mxfp4Up))),
        14 => Some((Program::NanoInt16Q6k, Some(Program::NanoInt16Q6kUp))),
        21 => Some((Program::NanoInt16Iq3s, None)),
        18 => Some((Program::NanoInt16Iq3xxs, None)),
        13 => Some((Program::NanoInt16Q5k, Some(Program::NanoInt16Q5kUp))),
        12 => Some((Program::NanoInt16Q4k, Some(Program::NanoInt16Q4kUp))),
        23 => Some((Program::NanoInt16Iq4xs, Some(Program::NanoInt16Iq4xsUp))),
        22 => Some((Program::NanoInt16Iq2s, None)),
        17 => Some((Program::NanoInt16Iq2xs, Some(Program::NanoInt16Iq2xsUp))),
        16 => Some((Program::NanoInt16Iq2xxs, Some(Program::NanoInt16Iq2xxsUp))),
        19 => Some((Program::NanoInt16Iq1s, None)),
        _ => None,
    }
}

/// Where the table of the matrix unit begins behind what the other programs of an indexed type read, and where its masks
/// begin.
const TABLE_AT: usize = 8192;
const TABLE_MASKS: usize = 2048;
/// The most literals of eight columns that have a word each.
const SINGLE_LITERALS: usize = 512;

/// Literals of eight columns, a word each. Byte `j` has the columns `j` and `4 + j` in two bits each, which count the
/// three `values`. Of more than [`SINGLE_LITERALS`] a word also has, in the upper half of its bytes, the one half a grid
/// behind.
fn octets(grid: &[u8], values: [u8; 3]) -> Option<Vec<u8>> {
    let (literals, rest) = grid.as_chunks::<8>();
    let words = if literals.len() > SINGLE_LITERALS {
        literals.len() / 2
    } else {
        literals.len()
    };
    let mut out = vec![0; 4 * words];
    for (index, literal) in literals.iter().enumerate() {
        for (column, value) in literal.iter().enumerate() {
            let code = values.iter().position(|v| v == value)? as u8;
            out[4 * (index % words) + column % 4] |=
                code << (2 * (column / 4) + 4 * (index / words));
        }
    }
    rest.is_empty().then_some(out)
}

/// The tables of an indexed type: what its tile and lone-row programs look up, and at [`TABLE_AT`] what its product on
/// the matrix unit does, the grid's magnitudes and for each run of eight signs a mask of eight bytes. The first are the
/// lanes of `tenta_quant::packed_lanes`, or for a type whose index names eight columns its [`octets`]. `IQ1_S` stores no
/// signs but one eighth above or below, which its programs add. `Q6_K` has its lanes alone.
pub(super) fn lane_table(
    registry: &tenta_quant::NumericRegistry,
    code: u32,
) -> io::Result<Vec<u8>> {
    let lanes = tenta_quant::packed_lanes::compile(registry, code)
        .ok_or_else(|| refused(&format!("GGUF type {code} has no lanes")))?;
    let malformed = || {
        refused(&format!(
            "the lanes of GGUF type {code} are of another size"
        ))
    };
    // 256 lanes of sixteen bytes, 128 bytes of a parity book, then the grid
    let (book, grid) = (lanes.get(4096..4224), lanes.get(4224..));
    let (book, grid) = book.zip(grid).ok_or_else(malformed)?;
    let every = (0..=u8::MAX).collect::<Vec<_>>();
    let compact = |values| octets(grid, values).ok_or_else(malformed);
    let (mut table, looked_up, signs) = match code {
        21 => (lanes.clone(), grid.to_vec(), &every[..]),
        18 => (lanes.clone(), grid.to_vec(), book),
        16 => (compact(MAGNITUDES)?, grid.to_vec(), book),
        17 => (compact(MAGNITUDES)?, compact(MAGNITUDES)?, book),
        22 => (compact(MAGNITUDES)?, compact(MAGNITUDES)?, &every[..]),
        19 => (
            compact([u8::MAX, 0, 1])?,
            compact([u8::MAX, 0, 1])?,
            &[][..],
        ),
        _ => return Ok(lanes),
    };
    let room = if signs.is_empty() {
        NANO_INT8_TABLE_BYTES as usize
    } else {
        TABLE_MASKS
    };
    if table.len() > TABLE_AT || looked_up.len() > room {
        return Err(malformed());
    }
    table.resize(TABLE_AT, 0);
    table.extend(&looked_up);
    table.resize(TABLE_AT + room, 0);
    let mask = |signs: u8| (0..8).map(move |lane| if signs >> lane & 1 == 1 { u8::MAX } else { 0 });
    table.extend(signs.iter().flat_map(|&signs| mask(signs)));
    table.resize(TABLE_AT + NANO_INT8_TABLE_BYTES as usize, 0);
    Ok(table)
}

/// The magnitudes of `IQ2_S`, `IQ2_XS` and `IQ2_XXS`.
const MAGNITUDES: [u8; 3] = [8, 25, 43];

/// Token tiles on a card, and the rows they were made from.
#[derive(Clone, Copy, Debug)]
pub(super) struct TokenTiles {
    pub(super) address: u64,
    pub(super) columns: usize,
    pub(super) width: CodeWidth,
}

/// FP32 rows for the quantizer. `list` names the row of each slot (or none, [`NO_ROW`]); without it slot `i` is row `i`.
#[derive(Clone, Copy, Debug)]
pub(super) struct SourceRows {
    pub(super) address: u64,
    /// Words from one row to the next.
    pub(super) stride: usize,
    pub(super) list: Option<u64>,
    pub(super) slots: usize,
}

pub(super) fn low_high(low: usize, high: usize) -> io::Result<u64> {
    let word = |n: usize| u32::try_from(n).map_err(super::other);
    Ok(u64::from(word(low)?) | (u64::from(word(high)?) << 32))
}

/// The rows as token tiles. The slots behind the last one in its tile hold zeros.
pub(super) fn quantized(rows: &SourceRows, to: TokenTiles) -> io::Result<Dispatch> {
    quantized_columns(rows, to, 0..to.columns)
}

/// The same for rows that are only some of the columns of the tiles.
pub(super) fn quantized_columns(
    rows: &SourceRows,
    to: TokenTiles,
    columns: Range<usize>,
) -> io::Result<Dispatch> {
    const GROUP: usize = BLOCK_COLUMNS * QUANTIZED_BLOCKS;
    let blocks = to.columns / BLOCK_COLUMNS;
    if rows.slots == 0
        || columns.is_empty()
        || columns.end > to.columns
        || [to.columns, columns.start, columns.end]
            .iter()
            .any(|n| !n.is_multiple_of(GROUP))
        || rows.stride < columns.len()
    {
        return Err(refused("rows no token tile can hold"));
    }
    let groups = columns.len() / GROUP;
    let first = to.address + to.width.tile_bytes(columns.start) as u64;
    let workgroups = rows.slots.div_ceil(TILE_ROWS) * groups;
    Ok(Dispatch {
        program: to.width.quantizer(),
        barrier: true,
        workgroups: u32::try_from(workgroups).map_err(super::other)?,
        arguments: vec![
            (0x00, rows.address),
            (0x08, first),
            (0x10, rows.list.unwrap_or(0)),
            (0x18, low_high(blocks, rows.slots)?),
            (0x20, groups as u64 | (tile_magic(groups) << 32)),
            (0x28, low_high(rows.stride * 4, 0)?),
        ],
    })
}

/// One matrix over consecutive slots, which start a token tile.
#[derive(Clone, Copy, Debug)]
pub(super) struct ProductPart {
    pub(super) matrix: ProductMatrix,
    /// The first token tile it reads, and its rows.
    pub(super) tile: usize,
    pub(super) rows: usize,
    /// Where its first row goes, or its first token tile.
    pub(super) output: u64,
}

/// What the products leave.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Leaves {
    /// FP32 rows this many words apart.
    Rows { stride: usize },
    /// The activation of every sum, as token tiles.
    Activated,
}

impl ProductMatrix {
    /// The token tiles at `address` as the matrix reads them.
    pub(super) const fn tiles(&self, address: u64, width: CodeWidth) -> TokenTiles {
        TokenTiles {
            address,
            columns: self.columns,
            width,
        }
    }
}

/// The records of the products of a launch, which reads codes of one width.
pub(super) struct ProductParts {
    address: u64,
    words: Vec<u32>,
    limit: usize,
    width: CodeWidth,
}

impl ProductParts {
    /// Records for a table at `address` with room for `limit` of them.
    pub(super) fn at(address: u64, limit: usize, width: CodeWidth) -> Self {
        Self {
            address,
            words: Vec::new(),
            limit,
            width,
        }
    }
    /// Runs of one matrix over the token tiles of `rows` rows. Their answers lie side by side in the rows of `to`.
    pub(super) fn over(
        &mut self,
        runs: &[ProductMatrix],
        tiles: u64,
        rows: usize,
        to: Lines,
    ) -> io::Result<Option<Dispatch>> {
        self.over_part(runs, tiles, 0..rows, to)
    }
    /// The rows `rows` of [`Self::over`], which start with a token tile.
    pub(super) fn over_part(
        &mut self,
        runs: &[ProductMatrix],
        tiles: u64,
        rows: Range<usize>,
        to: Lines,
    ) -> io::Result<Option<Dispatch>> {
        let Some(first) = runs.first() else {
            return Err(refused("a product of no matrix"));
        };
        if !rows.start.is_multiple_of(TILE_ROWS) {
            return Err(refused("a product that starts inside a token tile"));
        }
        let mut column = rows.start * to.stride;
        let parts = runs.iter().map(|&matrix| {
            let output = past(to.first, column);
            column += matrix.rows;
            ProductPart {
                matrix,
                tile: rows.start / TILE_ROWS,
                rows: rows.len(),
                output,
            }
        });
        let parts = parts.collect::<Vec<_>>();
        let tiles = first.tiles(tiles, self.width);
        let leaves = Leaves::Rows { stride: to.stride };
        matrix_products(self, &parts, tiles, leaves)
    }
    /// The activations of a whole matrix over the token tiles of `rows` rows.
    pub(super) fn activated(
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
        let tiles = matrix.tiles(tiles, self.width);
        matrix_products(self, &[part], tiles, Leaves::Activated)
    }
    pub(super) fn bytes(&self) -> Vec<u8> {
        self.words.iter().flat_map(|w| w.to_le_bytes()).collect()
    }
}

impl Leaves {
    /// Bytes from one token row's results to the next one's, or from one token tile's to the next one's.
    const fn pitch(self, rows: usize, width: CodeWidth) -> usize {
        match self {
            Self::Rows { stride } => stride * 4,
            Self::Activated => width.tile_bytes(rows),
        }
    }
}

/// The records of one part, of up to `most` token rows each. Its weights and its output lie `far` and `to` bytes behind
/// those of its packet. A record ends with the place of its first row in its token tile, and the token tile that starts the
/// record of the up product which has that row.
pub(super) fn part_records(
    words: &mut Vec<u32>,
    (far, to): (u64, u64),
    (tile, rows): (usize, usize),
    (leaves, width): (Leaves, CodeWidth),
    (matrix_rows, most): (usize, usize),
) -> io::Result<()> {
    let pitch = leaves.pitch(matrix_rows, width);
    let word = |n: usize| u32::try_from(n).map_err(super::other);
    for first in (0..rows).step_by(most) {
        let lines = match leaves {
            Leaves::Rows { .. } => first,
            Leaves::Activated => first / TILE_ROWS,
        };
        let to = to + (lines * pitch) as u64;
        let up = first / width.record_rows() * width.wave_tiles();
        words.extend([
            far as u32,
            (far >> 32) as u32,
            to as u32,
            (to >> 32) as u32,
            word(tile + first / TILE_ROWS)?,
            word((rows - first).min(most))?,
            word(first % TILE_ROWS)?,
            word(tile + up)?,
        ]);
    }
    Ok(())
}

/// The records a packet of products walks.
#[derive(Clone, Copy, Debug)]
pub(super) struct Records {
    pub(super) address: u64,
    pub(super) count: usize,
    /// Whether neighbour waves share a record, and so one matrix's rows, or a group of rows of all matrices.
    pub(super) by_part: bool,
}

/// The packet of products of matrices of the shape of `matrix`, by the records its card holds when it runs. Its weights
/// and `output` are what the records count from. A record of no rows is passed over.
pub(super) fn recorded_products(
    matrix: ProductMatrix,
    tiles: TokenTiles,
    output: u64,
    records: Records,
    leaves: Leaves,
) -> io::Result<Dispatch> {
    let blocks = matrix.columns / BLOCK_COLUMNS;
    let (together, turn) = tiles.width.group(matrix.storage, leaves);
    let program = tiles
        .width
        .programs(matrix.storage.code)
        .filter(|_| {
            tiles.columns == matrix.columns
                && blocks.is_multiple_of(turn)
                && matrix.rows.is_multiple_of(together)
        })
        .and_then(|(rows, activated)| match leaves {
            Leaves::Rows { .. } => Some(rows),
            Leaves::Activated => activated,
        })
        .ok_or_else(|| refused("a matrix the matrix unit cannot take"))?;
    let groups = matrix.rows / together;
    let inner = if records.by_part {
        records.count
    } else {
        groups
    };
    let workgroups = records.count * groups;
    if workgroups == 0 || workgroups as u64 * inner as u64 > u64::from(u32::MAX) {
        return Err(refused("a launch of no or too many products"));
    }
    let pitch = leaves.pitch(matrix.rows, tiles.width);
    Ok(Dispatch {
        program,
        barrier: true,
        workgroups: u32::try_from(workgroups).map_err(super::other)?,
        arguments: vec![
            (0x00, matrix.weights),
            (0x08, tiles.address),
            (0x10, output),
            (0x18, records.address),
            (0x20, inner as u64 | (tile_magic(inner) << 32)),
            (0x28, low_high(usize::from(records.by_part), blocks)?),
            (0x30, low_high(matrix.stride(), pitch)?),
            (
                0x38,
                match matrix.map {
                    0 => 0,
                    lanes => lanes + TABLE_AT as u64,
                },
            ),
        ],
    })
}

/// The records to launch in the place of `records` whose products over codes of two bytes have `rows` matrix rows each and up
/// to `record_rows` token rows: as many, or a few more that hold no rows, by [`clear_waves`].
pub(super) const fn clear_records(records: usize, rows: usize, record_rows: usize) -> usize {
    let waves = rows
        / if record_rows == TURNED_ROWS {
            TURNED_WAVE_ROWS
        } else {
            WAVE_ROWS
        };
    clear_waves(records * waves).div_ceil(waves)
}

/// Bytes of the lists of an up product over so many token tiles.
pub(super) const fn list_bytes(tiles: usize) -> usize {
    tiles * NANO_LIVE_LIST
}

/// Whether a matrix has the shape and the type of those that lie by their columns.
pub(super) const fn turns(matrix: &ProductMatrix) -> bool {
    const BLOCKS: usize = super::PAIR_WORDS / BLOCK_COLUMNS;
    matrix.storage.code == 39
        && matrix.rows == super::LATENT_WORDS
        && matrix.columns == super::PAIR_WORDS
        && matrix.bytes() == NANO_LIVE_SCALES + matrix.rows * BLOCKS
}

/// A packet of activated MXFP4 products whose live neurons lie in front in each block of its token tiles, and are listed at
/// `lists`, [`list_bytes`] for the token tiles it reads.
pub(super) fn listing(mut packet: Dispatch, lists: u64) -> io::Result<Dispatch> {
    let lists_at = packet.arguments.iter_mut().find(|(at, _)| *at == 0x38);
    match (packet.program, lists_at) {
        (Program::NanoInt16Mxfp4Up, Some((_, address))) => *address = lists,
        _ => return Err(refused("a product that lists no neurons")),
    }
    Ok(packet)
}

/// The down products of matrices that lie by their columns, as rows `stride` words apart. A record has up to
/// [`CodeWidth::turned_rows`]. Codes of two bytes are those of a [`listing`] packet with its `lists`, and codes of a byte
/// have none.
pub(super) fn turned_products(
    matrix: ProductMatrix,
    tiles: TokenTiles,
    (output, stride): (u64, usize),
    records: Records,
    lists: Option<u64>,
) -> io::Result<Dispatch> {
    let (program, together) = match tiles.width {
        CodeWidth::Int8 => (Program::NanoInt8Mxfp4Turned, 128),
        CodeWidth::Int16 => (Program::NanoInt16Mxfp4Live, TURNED_WAVE_ROWS),
    };
    let groups = matrix.rows / together;
    let workgroups = records.count * groups;
    if !turns(&matrix)
        || lists.is_some() != (tiles.width == CodeWidth::Int16)
        || tiles.columns != matrix.columns
        || records.by_part
        || workgroups == 0
        || workgroups as u64 * groups as u64 > u64::from(u32::MAX)
    {
        return Err(refused("a launch of no products by columns"));
    }
    Ok(Dispatch {
        program,
        barrier: true,
        workgroups: u32::try_from(workgroups).map_err(super::other)?,
        arguments: vec![
            (0x00, matrix.weights),
            (0x08, tiles.address),
            (0x10, output),
            (0x18, records.address),
            (0x20, groups as u64 | (tile_magic(groups) << 32)),
            (0x28, low_high(0, matrix.columns / BLOCK_COLUMNS)?),
            (0x30, low_high(0, stride * 4)?),
            (0x38, lists.unwrap_or(0)),
        ],
    })
}

/// Whether [`picked_ups`] takes a matrix: an expert's up projection as the file has it.
pub(super) const fn picks(matrix: &ProductMatrix) -> bool {
    matrix.storage.code == 39
        && matrix.rows == super::PAIR_WORDS
        && matrix.columns == super::LATENT_WORDS
        && matrix.stride() * WAVE_ROWS == NANO_PICKED_SEGMENT as usize
}

/// Records of the picked up product to start together. A record occupies 128 waves. The gather places all empty
/// records at the end, so each wave can stop at the first one it meets. At 21 records the grid holds 2,688 waves.
const PICKED_RECORDS: usize = 21;

/// **The up products of a step's experts**, with the bits of [`recorded_products`] over codes of two bytes that leave
/// activations. `tiles` hold each row of the step once, at its own number, and the record's token tiles are those of `slots`:
/// sixteen numbers of rows each, or [`NO_ROW`]. With an address, `lists` is what [`listing`] would name and a tile only has
/// to be written through the last four-row group that [`turned_products`] reads.
pub(super) fn picked_ups(
    matrix: ProductMatrix,
    tiles: TokenTiles,
    output: u64,
    records: Records,
    (slots, lists): (u64, Option<u64>),
) -> io::Result<Dispatch> {
    const GROUPS: usize = super::PAIR_WORDS / WAVE_ROWS;
    const _: () = assert!(GROUPS == 128);
    let stride = records.count.min(PICKED_RECORDS);
    if !picks(&matrix)
        || tiles.width != CodeWidth::Int16
        || tiles.columns != matrix.columns
        || records.by_part
        || records.count == 0
        || records.count > u32::MAX as usize / (PART_WORDS * 4)
    {
        return Err(refused("a launch of no up products by picked rows"));
    }
    let pitch = Leaves::Activated.pitch(matrix.rows, tiles.width);
    Ok(Dispatch {
        program: Program::NanoInt16Mxfp4Picked,
        barrier: true,
        workgroups: (stride * GROUPS) as u32,
        arguments: vec![
            (0x00, matrix.weights),
            (0x08, tiles.address),
            (0x10, output),
            (0x18, records.address),
            (0x20, low_high(stride, records.count)?),
            (0x28, low_high(0, matrix.columns / BLOCK_COLUMNS)?),
            (0x30, low_high(matrix.stride(), pitch)?),
            (0x38, lists.unwrap_or(0)),
            (0x40, slots),
        ],
    })
}

/// The products of matrices of one shape as one packet. `None` for an empty list.
pub(super) fn matrix_products(
    parts: &mut ProductParts,
    list: &[ProductPart],
    tiles: TokenTiles,
    leaves: Leaves,
) -> io::Result<Option<Dispatch>> {
    let Some(first) = list.first() else {
        return Ok(None);
    };
    let base = |of: fn(&ProductPart) -> u64| list.iter().map(of).min().unwrap_or(0);
    let output = base(|part| part.output);
    let shape = ProductMatrix {
        weights: base(|part| part.matrix.weights),
        ..first.matrix
    };
    let before = parts.words.len() / PART_WORDS;
    for part in list {
        let same = ProductMatrix {
            weights: shape.weights,
            ..part.matrix
        };
        if same != shape || part.rows == 0 {
            return Err(refused("a packet of products reads one shape"));
        }
        part_records(
            &mut parts.words,
            (part.matrix.weights - shape.weights, part.output - output),
            (part.tile, part.rows),
            (leaves, tiles.width),
            (shape.rows, tiles.width.record_rows()),
        )?;
    }
    let count = parts.words.len() / PART_WORDS - before;
    if before + count > parts.limit {
        return Err(refused("a launch of too many products"));
    }
    let records = Records {
        address: past(parts.address, before * PART_WORDS),
        count,
        by_part: list.len() == 1,
    };
    recorded_products(shape, tiles, output, records, leaves).map(Some)
}
