// =============================================================================
// File: matrix.rs
// Description: The packets of the NemoChonk prompt products on the integer matrix unit: the quantizer of FP32 rows to token tiles, and the products of a list of matrices over them.
// Example: let packets = [quantized(&rows, tiles)?, matrix_products(&mut parts, &list, tiles, Leaves::Rows { .. })?];
// =============================================================================

//! **The encoding.** An activation row is `Q8B32`: a block of 32 values has the scale `d = m / 127`, `m` its largest
//! magnitude, and the codes `rne(x · (127 / m))` (`tenta_w4a8::quantize_row` is the definition). A result starts at
//! `+0.0` and takes the blocks in ascending order, `acc = fma(f32(I) · d, w, acc)`, with `I` the exact integer dot of the
//! block's codes and `w` the scale of the matrix row's block. `Q6_K` stores an integer scale for every sixteen columns:
//! there `I` is the sum of the dots of the block's two halves, each times its integer, and `w` the scale of the 256
//! columns. So a result's bits depend on its matrix row and its token row alone, not on the tile, the block or the prompt
//! cut they were computed in.
//!
//! **A token tile** is sixteen rows. For every block of 32 columns it holds sixteen FP32 scales and then 32 lanes of
//! sixteen codes: lane `16 h + t` has token `t`, and the columns [`column`] gives half `h`. Matrices of every type read
//! the same tiles.

use super::plan::{ProductMatrix, past, tile_magic};
use super::refused;
use crate::kernels::program::{Dispatch, NANO_INT8_TABLE_BYTES, Program};
use std::io;

/// Columns of one block, and bytes of one block of a token tile.
const BLOCK_COLUMNS: usize = 32;
pub(super) const STEP_BYTES: usize = 64 + 512;
/// Token rows of a token tile, and the token tiles and matrix rows of one wave.
pub(super) const TILE_ROWS: usize = 16;
const WAVE_TILES: usize = 4;
const WAVE_ROWS: usize = 32;
/// The most token rows of one record.
pub(super) const RECORD_ROWS: usize = WAVE_TILES * TILE_ROWS;
/// Blocks of one wave of the quantizer, and of one turn of a product.
const QUANTIZED_BLOCKS: usize = 8;
const TURN_BLOCKS: usize = 4;
/// Words of the record of one part.
pub(super) const PART_WORDS: usize = 8;
/// The slot of a list that names no row, and the slots of a tile behind the end of the list.
pub(super) const NO_ROW: u32 = u32::MAX;
pub(super) const NO_TILE: u32 = u32::MAX - 1;

/// The column of a block at byte `at` of the sixteen codes of half `half`: the first eight bytes enter the first matrix
/// step, which takes the block's first sixteen columns.
#[cfg(test)]
pub(super) const fn column(half: usize, at: usize) -> usize {
    16 * (at / 8) + 8 * half + at % 8
}

/// The program of a stored type that leaves FP32 rows, and the one that leaves the activations of its sums.
pub(super) const fn unit_programs(code: u32) -> Option<(Program, Option<Program>)> {
    match code {
        8 => Some((Program::NanoInt8Q8, Some(Program::NanoInt8Q8Up))),
        39 => Some((Program::NanoInt8Mxfp4, Some(Program::NanoInt8Mxfp4Up))),
        14 => Some((Program::NanoInt8Q6k, Some(Program::NanoInt8Q6kUp))),
        21 => Some((Program::NanoInt8Iq3s, None)),
        18 => Some((Program::NanoInt8Iq3xxs, None)),
        _ => None,
    }
}

/// Where the table of the matrix unit begins behind an indexed type's lane table on the card, and where its masks begin.
const TABLE_AT: usize = 8192;
const TABLE_MASKS: usize = 2048;

/// The tables of an indexed type: its lanes for the tile programs (`tenta_quant::packed_lanes`), and behind them what its
/// product on the matrix unit looks up, the grid's magnitudes, four a word, and for each run of eight signs a mask of eight
/// bytes. A type that looks up nothing, or that no product of the matrix unit takes, has its lanes alone.
pub(super) fn lane_table(
    registry: &tenta_quant::NumericRegistry,
    code: u32,
) -> io::Result<Vec<u8>> {
    let mut lanes = tenta_quant::packed_lanes::compile(registry, code)
        .ok_or_else(|| refused(&format!("GGUF type {code} has no lanes")))?;
    // 256 lanes of sixteen bytes, 128 bytes of a parity book, then the grid
    let (book, grid) = (4096..4224, 4224);
    let direct = match code {
        21 => true,
        18 => false,
        _ => return Ok(lanes),
    };
    let malformed = || {
        refused(&format!(
            "the lanes of GGUF type {code} are of another size"
        ))
    };
    let magnitudes = lanes.get(grid..).ok_or_else(malformed)?.to_vec();
    let signs = if direct {
        (0..=u8::MAX).collect::<Vec<_>>()
    } else {
        lanes.get(book).ok_or_else(malformed)?.to_vec()
    };
    if lanes.len() > TABLE_AT
        || magnitudes.len() > TABLE_MASKS
        || magnitudes.iter().any(|&m| m > 127)
    {
        return Err(malformed());
    }
    lanes.resize(TABLE_AT, 0);
    lanes.extend(&magnitudes);
    lanes.resize(TABLE_AT + TABLE_MASKS, 0);
    let mask = |signs: u8| (0..8).map(move |lane| if signs >> lane & 1 == 1 { u8::MAX } else { 0 });
    lanes.extend(signs.into_iter().flat_map(mask));
    lanes.resize(TABLE_AT + NANO_INT8_TABLE_BYTES as usize, 0);
    Ok(lanes)
}

/// Bytes of one token tile of rows of `columns`.
pub(super) const fn tile_bytes(columns: usize) -> usize {
    columns / BLOCK_COLUMNS * STEP_BYTES
}

/// Token tiles on a card, and the rows they were made from.
#[derive(Clone, Copy, Debug)]
pub(super) struct TokenTiles {
    pub(super) address: u64,
    pub(super) columns: usize,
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
    let blocks = to.columns / BLOCK_COLUMNS;
    if rows.slots == 0
        || to.columns == 0
        || !to.columns.is_multiple_of(BLOCK_COLUMNS * QUANTIZED_BLOCKS)
        || rows.stride < to.columns
    {
        return Err(refused("rows no token tile can hold"));
    }
    let groups = blocks / QUANTIZED_BLOCKS;
    let workgroups = rows.slots.div_ceil(TILE_ROWS) * groups;
    Ok(Dispatch {
        program: Program::NanoInt8Quantize,
        barrier: true,
        workgroups: u32::try_from(workgroups).map_err(super::other)?,
        arguments: vec![
            (0x00, rows.address),
            (0x08, to.address),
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

/// The records of the products of a launch.
pub(super) struct ProductParts {
    address: u64,
    words: Vec<u32>,
    limit: usize,
}

impl ProductParts {
    /// Records for a table at `address` with room for `limit` of them.
    pub(super) fn at(address: u64, limit: usize) -> Self {
        Self {
            address,
            words: Vec::new(),
            limit,
        }
    }
    pub(super) fn bytes(&self) -> Vec<u8> {
        self.words.iter().flat_map(|w| w.to_le_bytes()).collect()
    }
}

impl Leaves {
    /// Bytes from one token row's results to the next one's, or from one token tile's to the next one's, and from one
    /// record's to the next one's.
    fn pitches(self, rows: usize) -> (usize, usize) {
        match self {
            Self::Rows { stride } => (stride * 4, RECORD_ROWS * stride * 4),
            Self::Activated => (tile_bytes(rows), WAVE_TILES * tile_bytes(rows)),
        }
    }
}

/// The records of one part, whose weights and output lie `far` and `to` bytes behind those of its packet.
pub(super) fn part_records(
    words: &mut Vec<u32>,
    (far, to): (u64, u64),
    (tile, rows): (usize, usize),
    leaves: Leaves,
    matrix_rows: usize,
) -> io::Result<()> {
    let (_, step) = leaves.pitches(matrix_rows);
    for record in 0..rows.div_ceil(RECORD_ROWS) {
        let to = to + (record * step) as u64;
        words.extend([
            far as u32,
            (far >> 32) as u32,
            to as u32,
            (to >> 32) as u32,
            u32::try_from(tile + record * WAVE_TILES).map_err(super::other)?,
            (rows - record * RECORD_ROWS).min(RECORD_ROWS) as u32,
            0,
            0,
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
    // a type of 256 columns takes them all in one turn
    let turn = TURN_BLOCKS.max(matrix.storage.elements / BLOCK_COLUMNS);
    let program = unit_programs(matrix.storage.code)
        .filter(|_| {
            tiles.columns == matrix.columns
                && blocks.is_multiple_of(turn)
                && matrix.rows.is_multiple_of(WAVE_ROWS)
        })
        .and_then(|(rows, activated)| match leaves {
            Leaves::Rows { .. } => Some(rows),
            Leaves::Activated => activated,
        })
        .ok_or_else(|| refused("a matrix the matrix unit cannot take"))?;
    let groups = matrix.rows / WAVE_ROWS;
    let inner = if records.by_part {
        records.count
    } else {
        groups
    };
    let workgroups = records.count * groups;
    if workgroups == 0 || workgroups as u64 * inner as u64 > u64::from(u32::MAX) {
        return Err(refused("a launch of no or too many products"));
    }
    let (pitch, _) = leaves.pitches(matrix.rows);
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
            leaves,
            shape.rows,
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
