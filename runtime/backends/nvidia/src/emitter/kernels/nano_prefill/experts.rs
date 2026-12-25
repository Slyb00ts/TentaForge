// =============================================================================
// File: experts.rs
// Description: Routed expert products of a prompt block, each picked matrix read and decoded once for its tokens.
// Example: let kernel = expert_tiles(target, 39, 768, true)?;
// =============================================================================

//! The grouped programs of `nano_product` run one job a pick. An expert that five tokens of a block picked
//! is read and decoded five times. Here a job is a tile: one matrix and up to four of its tokens, whose sums
//! share every weight the tile reads.
//!
//! **Numerics.** Every output has the bits the grouped program gives its matrix row and token, whatever the
//! tile. The bits of a NaN are not part of this.
//! - A row and token own 32 column sums. Column `c` adds the products of columns `c`, `c + 32`, ... in that
//!   order, one FP32 FMA each, from zero. The sums meet at column distances 16, 8, 4, 2 and 1.
//! - An MXFP4 weight is its E2M1 value, signed zeros included, times its block's power of two. An IQ weight
//!   is its signed grid level times an odd multiplier times the block's factor, 22 bits at most. An IQ1_S
//!   level is a grid value and an eighth more or less. All are exact in FP32, so the order of their factors
//!   does not matter.
//! - The up projections apply the instructions of `nano_up` to the finished sum.
//!
//! **Packet.** `weights` (the bank), `input`, `out` (pointers), `rows` (u32, the rows of one matrix) and, for
//! the IQ types, `table`. `input` starts with a descriptor a tile: the matrix's byte offset, its tokens, the
//! first output line and a zero, then the byte offset of each token's activations, all u32. A tile short of
//! tokens repeats its last one, whose sums it does not store, and one of no tokens does nothing. Output line `i` has `rows`
//! FP32 values.
//!
//! **Work.** Four lanes share a group of rows, and each owns eight of every 32 columns, so a lane's codes
//! are one word, or in the IQ2 types and IQ1_S one grid index. A warp holds eight groups. The grid's x walks
//! the rows and its y the tiles.
//!
//! **Reading ahead.** An MXFP4 lane holds one group of 32 columns in registers. It asks for the next group as
//! soon as a register is free, so the work in between covers part of the wait. One turn earlier it touches
//! the cache lines of that turn, a few words a lane for the whole warp. The last turn of a row asks for
//! nothing. The touched words reach the output line only through an `and` with the descriptor's zero, which
//! keeps the compiler from dropping them. Every number of tokens has a loop of its own, so a short tile never
//! sums a repeated token.
//!
//! **Scales.** On sm_121a the four lanes of a row group read the scales of a turn's four MXFP4 blocks once, one
//! lane a scale, and a shuffle hands each block its own. Elsewhere every lane reads the scale of its block.
//!
//! **Table.** It starts at a multiple of 4 bytes, and of 8 for the types with eight levels a grid index, which
//! one load takes. A device allocation of its own starts at a multiple of 256.
//!
//! **Bounds.** A lane reads only inside the three views, and every output is stored once. No shared memory,
//! no barrier, no local memory: a load refuses a build that spills.

use super::columns::column_grid;
use super::{activated, byte_value, load, meet};
use crate::emitter::{EmitError, KernelBuilder, PtxKernel, Reg, RegClass};
use crate::kernel::{ArgKind, LaunchConfig, Target};
use std::cmp::Reverse;

/// Row groups of a warp, four lanes each.
const GROUPS: u32 = 8;
/// Lanes of a row group.
const LANES: u32 = 4;
/// Tokens whose activations a lane holds at once.
const TOKENS_PER_PAIR: u32 = 2;
/// Groups of 32 columns whose fields a lane reads before it adds, so that they wait on memory once.
const AHEAD: u32 = 4;
/// Bytes that one load brings to the first cache.
const SECTOR: u32 = 32;
/// Bytes of an MXFP4 block, its scale and then 32 codes.
const BLOCK: u32 = 17;
/// Descriptor bytes before the activation offsets.
const HEAD: usize = 16;
/// Launch limit of the grid's second extent.
pub(super) const MOST_TILES: usize = 65_535;

/// How a program divides a matrix and the tokens that picked it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ExpertTileShape {
    /// Rows a lane sums.
    pub(super) rows: u32,
    /// Tokens of a tile.
    pub(super) tokens: u32,
    /// Warps of a block, each over the next rows.
    pub(super) warps: u32,
    /// Blocks a multiprocessor should hold, which bounds the registers.
    pub(super) resident: u32,
    /// Turns of a row that the second cache is asked for before they are read, or none.
    pub(super) ahead: u32,
}

/// The cut of every launch. A lane holds 64 sums under it.
pub(super) const CUT: ExpertTileShape = ExpertTileShape {
    rows: 2,
    tokens: 4,
    warps: 2,
    resident: 6,
    ahead: 0,
};

/// The descriptor bytes of one tile, and its most tokens.
pub(crate) const TILE: usize = CUT.header();
pub(crate) const TILE_TOKENS: usize = CUT.tokens as usize;

/// The cut as a target reads an encoding. The memory of the GB10 answers more of a bank whose rows the second cache was asked
/// for first. The up and the down tiles of 32 decode rows took 1.71 and 1.82 ms in MXFP4 and take 1.33 and 1.25 ms; the IQ
/// types take 3 to 23 % less.
pub(super) const fn cut_for(target: Target, ggml: u32) -> ExpertTileShape {
    let ahead = match (target, ggml) {
        (Target::Sm121a, 39) => 4,
        (Target::Sm121a, _) => 2,
        _ => 0,
    };
    ExpertTileShape { ahead, ..CUT }
}

impl ExpertTileShape {
    /// Whole 16-byte units, the alignment of the activations behind the descriptors.
    pub(super) const fn header(self) -> usize {
        (HEAD + 4 * self.tokens as usize).next_multiple_of(16)
    }

    /// A lane must finish whole lines, so it holds at least four, and a power of two.
    fn holds(self) -> bool {
        let lines = self.rows * self.tokens;
        self.tokens.is_multiple_of(TOKENS_PER_PAIR)
            && self.tokens.is_power_of_two()
            && self.rows.is_power_of_two()
            && (4..=32).contains(&lines)
            && self.warps > 0
    }

    /// Rows of one block.
    fn block_rows(self) -> u32 {
        GROUPS * self.rows * self.warps
    }
}

/// How an encoding lies in memory.
#[derive(Clone, Copy)]
struct Encoding {
    /// Columns and bytes of one loop turn.
    columns: u32,
    bytes: u32,
    /// Alignment of a row.
    align: u64,
    /// Columns from a lane's first one to the next lane's, and from its first four to its last four.
    step: u32,
    split: u32,
}

fn encoding(ggml: u32) -> Option<Encoding> {
    let [columns, bytes, align, step, split] = match ggml {
        // Four blocks of 32 columns: a turn whose length is a multiple of a word.
        39 => [128, 68, 4, 4, 16],
        18 => [256, 98, 2, 8, 4],
        21 => [256, 110, 2, 8, 4],
        16 => [256, 66, 2, 8, 4],
        17 => [256, 74, 2, 8, 4],
        19 => [256, 50, 2, 8, 4],
        22 => [256, 82, 2, 8, 4],
        _ => return None,
    };
    Some(Encoding {
        columns,
        bytes,
        align: u64::from(align),
        step,
        split,
    })
}

/// The matrices a launch picks from, `bytes` long in one contiguous bank.
#[derive(Clone, Copy, Debug)]
pub struct Matrices {
    pub ggml: u32,
    pub columns: u32,
    pub rows: u32,
    pub bytes: u64,
}

/// Put the jobs of one matrix side by side, in the order they have, so that they share its tiles. The matrices
/// that most jobs name come first, so a launch ends on its smallest tiles. `matrix` is the place in the bank
/// that a job reads. Cached slots are therefore chosen before this, while the jobs still have the gate order
/// that their recency follows.
pub fn side_by_side<T: Copy>(jobs: &mut [T], matrix: impl Fn(&T) -> usize) {
    let count = jobs.iter().map(|job| matrix(job) + 1).max().unwrap_or(0);
    let mut picks = vec![0_usize; count];
    for job in jobs.iter() {
        picks[matrix(job)] += 1;
    }
    let mut order: Vec<usize> = (0..count).collect();
    order.sort_unstable_by_key(|&own| (Reverse(picks[own]), own));
    let mut next = vec![0; count];
    let mut end = 0;
    for own in order {
        next[own] = end;
        end += picks[own];
    }
    let given = jobs.to_vec();
    for job in given {
        let at = &mut next[matrix(&job)];
        jobs[*at] = job;
        *at += 1;
    }
}

// Neighbouring jobs of one matrix share a tile, up to the cut's tokens.
pub(super) fn tiles(
    jobs: &[(usize, usize)],
    cut: ExpertTileShape,
) -> impl Iterator<Item = &[(usize, usize)]> {
    jobs.chunk_by(|a, b| a.0 == b.0)
        .flat_map(move |run| run.chunks(cut.tokens as usize))
}

/// The descriptor bytes that `jobs` take, each a matrix and an input row.
pub fn tile_header(jobs: &[(usize, usize)]) -> usize {
    tiles(jobs, CUT).count() * TILE
}

/// Address every job of a prompt block. Job `i` multiplies its matrix by its input row into output line `i`.
/// Only neighbouring jobs of one matrix share its weights, see [`side_by_side`]. The input rows follow the
/// descriptors directly in the same view. The byte counts are those of the input rows and of the output
/// lines, and each must be exact. A refusal writes nothing.
pub fn tile_descriptors(
    from: Matrices,
    jobs: &[(usize, usize)],
    bytes: [usize; 2],
    descriptors: &mut [u8],
) -> Option<LaunchConfig> {
    pack(CUT, from, jobs, bytes, descriptors)
}

/// [`tile_descriptors`] over a bank turned by columns, for [`column_tiles`](super::columns::column_tiles).
#[cfg_attr(not(any(target_os = "linux", target_os = "windows")), allow(dead_code))] // the engine that runs it is Linux and Windows only
pub fn turned_descriptors(
    from: Matrices,
    jobs: &[(usize, usize)],
    bytes: [usize; 2],
    descriptors: &mut [u8],
) -> Option<LaunchConfig> {
    let bank = column_grid(from, tiles(jobs, CUT).count())?;
    address(CUT, (from, bank), jobs, bytes, descriptors)
}

pub(super) fn pack(
    cut: ExpertTileShape,
    from: Matrices,
    jobs: &[(usize, usize)],
    bytes: [usize; 2],
    descriptors: &mut [u8],
) -> Option<LaunchConfig> {
    let bank = cut_bank(cut, from, tiles(jobs, cut).count())?;
    address(cut, (from, bank), jobs, bytes, descriptors)
}

fn address(
    cut: ExpertTileShape,
    (from, (matrix, launch)): (Matrices, (usize, LaunchConfig)),
    jobs: &[(usize, usize)],
    [input_bytes, output_bytes]: [usize; 2],
    descriptors: &mut [u8],
) -> Option<LaunchConfig> {
    let count = tiles(jobs, cut).count();
    let bank = usize::try_from(from.bytes).ok()?;
    let input = 4 * from.columns as usize;
    let header = count * cut.header();
    if !input_bytes.is_multiple_of(input)
        || !fits(header.checked_add(input_bytes))
        || jobs.len().checked_mul(4 * from.rows as usize) != Some(output_bytes)
        || !fits(Some(output_bytes))
        || descriptors.len() != header
        || jobs
            .iter()
            .any(|&(id, row)| id >= bank / matrix || row >= input_bytes / input)
    {
        return None;
    }
    let mut line = 0;
    let slots = descriptors.chunks_exact_mut(cut.header());
    for (slot, tile) in slots.zip(tiles(jobs, cut)) {
        let head = [matrix * tile[0].0, tile.len(), line, 0];
        let inputs = (0..cut.tokens as usize).map(|token| {
            let (_, row) = tile[token.min(tile.len() - 1)];
            header + row * input
        });
        let words = head.into_iter().chain(inputs);
        slot.fill(0);
        for (to, word) in slot.as_chunks_mut::<4>().0.iter_mut().zip(words) {
            *to = (word as u32).to_le_bytes();
        }
        line += tile.len();
    }
    Some(launch)
}

// Every offset of a descriptor is a u32.
fn fits(bytes: Option<usize>) -> bool {
    bytes.is_some_and(|b| u32::try_from(b).is_ok())
}

/// The bytes of one matrix of a bank, and the launch of `count` tiles over it.
fn cut_bank(cut: ExpertTileShape, from: Matrices, count: usize) -> Option<(usize, LaunchConfig)> {
    let own = encoding(from.ggml)?;
    if !cut.holds()
        || from.columns == 0
        || !from.columns.is_multiple_of(own.columns)
        || from.rows == 0
        || !from.rows.is_multiple_of(cut.block_rows())
        || !(1..=MOST_TILES).contains(&count)
    {
        return None;
    }
    let stride = (from.columns / own.columns).checked_mul(own.bytes)?;
    let matrix = usize::try_from(u64::from(stride) * u64::from(from.rows)).ok()?;
    let bank = usize::try_from(from.bytes).ok()?;
    let launch = LaunchConfig {
        grid: [from.rows / cut.block_rows(), count as u32, 1],
        block: [32, cut.warps, 1],
        dynamic_shared_bytes: 0,
    };
    (bank.is_multiple_of(matrix) && fits(Some(bank))).then_some((matrix, launch))
}

/// The launch of `tiles` tiles whose descriptors the card writes.
#[must_use]
pub fn tile_grid(from: Matrices, tiles: usize) -> Option<LaunchConfig> {
    cut_bank(CUT, from, tiles).map(|(_, launch)| launch)
}

/// [`tile_grid`] over a bank turned by columns.
#[must_use]
pub fn turned_grid(from: Matrices, tiles: usize) -> Option<LaunchConfig> {
    column_grid(from, tiles).map(|(_, launch)| launch)
}

/// [`tile_views`] of the program over a bank turned by columns.
#[cfg_attr(not(any(target_os = "linux", target_os = "windows")), allow(dead_code))] // the engine that runs it is Linux and Windows only
#[must_use]
pub fn turned_views(views: [u64; 3]) -> bool {
    views.iter().all(|at| at.is_multiple_of(16))
}

/// Whether the device addresses of the bank, the packet and the output are aligned for the program. The
/// caller keeps the output apart from both sources.
pub fn tile_views(ggml: u32, [weights, input, out]: [u64; 3]) -> bool {
    encoding(ggml).is_some_and(|own| weights.is_multiple_of(own.align))
        && input.is_multiple_of(16)
        && out.is_multiple_of(4)
}

/// Whether [`expert_tiles`] has a program for an encoding.
pub fn shares_tiles(ggml: u32) -> bool {
    encoding(ggml).is_some()
}

/// The program of a bank for [`tile_descriptors`]. `activate` belongs to the up projections alone.
/// # Errors
/// An encoding or width outside the contract, or invalid PTX.
pub fn expert_tiles(
    target: Target,
    ggml: u32,
    columns: u32,
    activate: bool,
) -> Result<PtxKernel, EmitError> {
    program(target, ggml, columns, cut_for(target, ggml), activate)
}

/// Where a lane reads: the start of its first row, its codes there, for MXFP4 the scales it reads and for the IQ
/// types its share of the sign bytes, the shift to its bits in a shared word, the shift to the level of its half of a group and the
/// lane table.
#[derive(Clone, Copy)]
struct Place {
    row: Reg,
    codes: Reg,
    signs: Reg,
    shift: Reg,
    level: Reg,
    book: Option<Reg>,
}

/// Whether a grid index names eight levels, all of a lane's columns in a group.
fn eight_levels(ggml: u32) -> bool {
    matches!(ggml, 16 | 17 | 19 | 22)
}

/// What one row holds of the groups it read ahead.
struct Row {
    offset: u32,
    words: Vec<Reg>,
    halves: Vec<Reg>,
    /// One factor for all of them.
    factors: Vec<Reg>,
}

// Read the fields of the groups from `first` on.
fn read(k: &mut KernelBuilder, ggml: u32, at: Place, first: u32, row: &mut Row) {
    let offset = row.offset;
    row.words.clear();
    row.halves.clear();
    row.factors.clear();
    let factor = load(k, "b16", RegClass::B16, at.row, offset);
    row.halves.push(factor);
    let (kind, step) = match ggml {
        16 => ("u8", 8),
        19 | 22 => ("u8", 4),
        _ => ("u16", 8),
    };
    // IQ2_XS already holds the signs and index in one halfword. Read
    // it at use so four live indices per row do not spill on SM86.
    if ggml != 17 {
        for g in first..first + AHEAD {
            let index = load(k, kind, RegClass::B32, at.codes, offset + 2 + step * g);
            row.words.push(index);
        }
    }
    if eight_levels(ggml) {
        eight_level_fields(k, ggml, at, first, row);
    } else if ggml == 21 {
        for g in first..first + AHEAD {
            let signs = load(k, "u8", RegClass::B32, at.signs, offset + 74 + 4 * g);
            row.words.push(signs);
        }
        let levels = load(k, "u16", RegClass::B32, at.row, offset + 106 + first / 2);
        row.words.push(levels);
        for byte in [0, 2] {
            let top = load(k, "b16", RegClass::B16, at.row, offset + 66 + first + byte);
            row.halves.push(top);
        }
    } else {
        // These words are only aligned to two bytes.
        for g in first..first + AHEAD {
            for byte in [0, 2] {
                let half = load(k, "b16", RegClass::B16, at.row, offset + 66 + 4 * g + byte);
                row.halves.push(half);
            }
        }
    }
}

// What the types with eight levels a grid index read beside the index: whole words or halves of them.
fn eight_level_fields(k: &mut KernelBuilder, ggml: u32, at: Place, first: u32, row: &mut Row) {
    let offset = row.offset;
    let groups = first..first + AHEAD;
    let halves: Vec<u32> = match ggml {
        // A word a group, only aligned to two bytes.
        16 => groups.flat_map(|g| [6 + 8 * g, 8 + 8 * g]).collect(),
        // The level bytes of the four groups.
        17 => vec![66 + first, 68 + first],
        22 => {
            for g in groups {
                let signs = load(k, "u8", RegClass::B32, at.signs, offset + 34 + 4 * g);
                row.words.push(signs);
            }
            // Their top index bits, a byte a group, and then the level bytes.
            [66, 74]
                .map(|from| from + first)
                .into_iter()
                .flat_map(|from| [from, from + 2])
                .collect()
        }
        _ => {
            for g in groups {
                let shared = load(k, "u16", RegClass::B32, at.row, offset + 34 + 2 * g);
                row.words.push(shared);
            }
            Vec::new()
        }
    };
    for from in halves {
        let half = load(k, "b16", RegClass::B16, at.row, offset + from);
        row.halves.push(half);
    }
}

// Turn what a row read into its factors and whole words, after every row's loads.
fn settle(k: &mut KernelBuilder, ggml: u32, at: Place, row: &mut Row) {
    let factor = k.reg(RegClass::F32);
    k.line(format!("cvt.f32.f16 {factor}, {};", row.halves[0]));
    if ggml == 18 {
        k.line(format!("mul.rn.f32 {factor}, {factor}, 0f3e800000;"));
    } else if eight_levels(ggml) {
        k.line(format!("mul.rn.f32 {factor}, {factor}, 0f3e000000;"));
    }
    row.factors.push(factor);
    for (i, half) in row.halves[1..].chunks(2).enumerate() {
        let word = k.reg(RegClass::B32);
        k.line(format!("mov.b32 {word}, {{{}, {}}};", half[0], half[1]));
        if ggml == 21 {
            // The lane's two top index bits become the low bits of each group's byte.
            k.line(format!("shr.u32 {word}, {word}, {};", at.shift));
        } else if matches!(ggml, 17 | 22) {
            // The lane's top index bits, or its level, become the low bits of each group's byte.
            let tops = ggml == 22 && i == 0;
            let shift = if tops { at.shift } else { at.level };
            k.line(format!("shr.u32 {word}, {word}, {shift};"));
        }
        row.words.push(word);
    }
}

// The codes of the lane's eight columns in group `g` of those read ahead: two words of four grid levels and,
// but for IQ1_S, a byte of eight signs.
fn codes(k: &mut KernelBuilder, ggml: u32, at: Place, group: u32, row: &Row) -> Vec<Reg> {
    let g = (group % AHEAD) as usize;
    let book = at.book.unwrap_or(at.row);
    let to = k.reg(RegClass::B64);
    let part = k.reg(RegClass::B32);
    let mut found = Vec::new();
    if eight_levels(ggml) {
        let own = if ggml == 17 {
            load(
                k,
                "u16",
                RegClass::B32,
                at.codes,
                row.offset + 2 + 8 * group,
            )
        } else {
            row.words[g]
        };
        let index = if ggml == 16 {
            own
        } else {
            k.reg(RegClass::B32)
        };
        match ggml {
            16 => {}
            17 => {
                k.line(format!("and.b32 {index}, {own}, 511;"));
            }
            _ => {
                let (tops, from, width) = if ggml == 19 {
                    (row.words[4 + g], at.shift.to_string(), 3)
                } else {
                    (row.words[8], (8 * g).to_string(), 2)
                };
                k.line(format!("bfe.u32 {part}, {tops}, {from}, {width};"));
                k.line(format!("mad.lo.u32 {index}, {part}, 256, {own};"));
            }
        }
        k.line(format!("mad.wide.u32 {to}, {index}, 8, {book};"));
        let [low, high] = std::array::from_fn(|_| k.reg(RegClass::B32));
        k.line(format!("ld.global.v2.b32 {{{low}, {high}}}, [{to}+4224];"));
        found.extend([low, high]);
        match ggml {
            16 => k.line(format!(
                "bfe.u32 {part}, {}, {}, 7;",
                row.words[4 + g],
                at.shift
            )),
            17 => k.line(format!("shr.u32 {part}, {own}, 9;")),
            22 => {
                found.push(row.words[4 + g]);
                return found;
            }
            _ => return found,
        };
        k.line(format!("mad.wide.u32 {to}, {part}, 1, {book};"));
        found.push(load(k, "u8", RegClass::B32, to, 4096));
        return found;
    }
    for half in 0..2 {
        k.line(format!(
            "bfe.u32 {part}, {}, {}, 8;",
            row.words[g],
            8 * half
        ));
        if ggml == 21 {
            let top = k.reg(RegClass::B32);
            k.line(format!(
                "bfe.u32 {top}, {}, {}, 1;",
                row.words[9],
                8 * g + half
            ));
            k.line(format!("mad.lo.u32 {part}, {top}, 256, {part};"));
        }
        k.line(format!("mad.wide.u32 {to}, {part}, 4, {book};"));
        found.push(load(k, "u32", RegClass::B32, to, 4224));
    }
    if ggml == 21 {
        found.push(row.words[4 + g]);
    } else {
        k.line(format!(
            "bfe.u32 {part}, {}, {}, 7;",
            row.words[4 + g],
            at.shift
        ));
        k.line(format!("mad.wide.u32 {to}, {part}, 1, {book};"));
        found.push(load(k, "u8", RegClass::B32, to, 4096));
    }
    found
}

/// The magnitudes of the E2M1 codes 0 to 7 as the top halves of FP32 values.
const TOPS: [u32; 8] = [
    0x0000, 0x3f00, 0x3f80, 0x3fc0, 0x4000, 0x4040, 0x4080, 0x40c0,
];
/// Every byte those halves and their negatives have, as one `prmt` source.
const BYTES: [u32; 8] = [0x00, 0x3f, 0x40, 0x80, 0xc0, 0xbf, 0x00, 0x00];

// Two words of a `prmt` source.
fn source(bytes: [u32; 8]) -> [u32; 2] {
    [0_usize, 4].map(|first| (0..4).map(|i| bytes[first + i] << (8 * i)).sum())
}

// For the codes of one sign, the byte that picks both bytes of their top halves from `BYTES`.
fn picks(sign: u32) -> [u32; 2] {
    let place = |byte: u32| BYTES.iter().position(|&b| b == byte).unwrap_or(7) as u32;
    source(TOPS.map(|top| (place((top | sign) >> 8) << 4) | place(top & 255)))
}

/// The bits of the FP32 values of an MXFP4 word's eight codes, those of the low nibble of byte `i` at `i` and of nibble `i`
/// in order for a word whose codes follow each other.
pub(super) fn top_halves(k: &mut KernelBuilder, word: Reg) -> Vec<Reg> {
    let flipped = k.reg(RegClass::B32);
    k.line(format!("xor.b32 {flipped}, {word}, 0x88888888;"));
    let [low, high] = source(BYTES);
    let mut all = Vec::new();
    for half in 0..2 {
        let [pick, other] = std::array::from_fn(|_| k.reg(RegClass::B32));
        for (to, from, sign) in [(pick, word, 0), (other, flipped, 0x8000)] {
            let [a, b] = picks(sign);
            let mut select = from;
            if half == 1 {
                select = to;
                k.line(format!("shr.u32 {select}, {from}, 16;"));
            }
            k.line(format!("prmt.b32 {to}, 0x{a:08x}, 0x{b:08x}, {select};"));
        }
        k.line(format!("or.b32 {pick}, {pick}, {other};"));
        for byte in 0..2 {
            let [tops, bits] = std::array::from_fn(|_| k.reg(RegClass::B32));
            if byte == 1 {
                k.line(format!("shr.u32 {pick}, {pick}, 16;"));
            }
            k.line(format!(
                "prmt.b32 {tops}, 0x{low:08x}, 0x{high:08x}, {pick};"
            ));
            k.line(format!("shl.b32 {bits}, {tops}, 16;"));
            k.line(format!("and.b32 {tops}, {tops}, 0xffff0000;"));
            all.extend([bits, tops]);
        }
    }
    all
}

// The FP32 weights of one MXFP4 word under its scale's bits. The low nibble of byte `i` is the lane's column `i`
// and the high one its column `4 + i`.
pub(in crate::emitter::kernels) fn minifloats(
    k: &mut KernelBuilder,
    word: Reg,
    bits: Reg,
) -> Vec<Reg> {
    let scale = k.reg(RegClass::F32);
    k.line(format!("mov.b32 {scale}, {bits};"));
    k.line(format!("fma.rn.f32 {scale}, {scale}, 0f00000000, {scale};"));
    // A selector above seven repeats the top bit of the byte it names, which no pick has set, so each
    // lookup answers zero for the codes of the other sign.
    let flipped = k.reg(RegClass::B32);
    k.line(format!("xor.b32 {flipped}, {word}, 0x88888888;"));
    let [low, high] = source(BYTES);
    let mut first = Vec::new();
    let mut last = Vec::new();
    for half in 0..2 {
        let [pick, other] = std::array::from_fn(|_| k.reg(RegClass::B32));
        for (to, from, sign) in [(pick, word, 0), (other, flipped, 0x8000)] {
            let [a, b] = picks(sign);
            let mut select = from;
            if half == 1 {
                select = to;
                k.line(format!("shr.u32 {select}, {from}, 16;"));
            }
            k.line(format!("prmt.b32 {to}, 0x{a:08x}, 0x{b:08x}, {select};"));
        }
        k.line(format!("or.b32 {pick}, {pick}, {other};"));
        for byte in 0..2 {
            let [tops, bits] = std::array::from_fn(|_| k.reg(RegClass::B32));
            if byte == 1 {
                k.line(format!("shr.u32 {pick}, {pick}, 16;"));
            }
            k.line(format!(
                "prmt.b32 {tops}, 0x{low:08x}, 0x{high:08x}, {pick};"
            ));
            k.line(format!("shl.b32 {bits}, {tops}, 16;"));
            k.line(format!("and.b32 {tops}, {tops}, 0xffff0000;"));
            for (bits, columns) in [(bits, &mut first), (tops, &mut last)] {
                let weight = k.reg(RegClass::F32);
                k.line(format!("mov.b32 {weight}, {bits};"));
                k.line(format!("mul.rn.f32 {weight}, {weight}, {scale};"));
                columns.push(weight);
            }
        }
    }
    first.extend(last);
    first
}

// The IQ1_S weights of two words of grid values, each a byte of -1, 0 or 1. Eight times a value and one more
// or less, as the group's top bit says, is an integer that `byte_value`'s way makes exact.
fn eighths(k: &mut KernelBuilder, words: [Reg; 2], shared: Reg, scale: Reg) -> Vec<Reg> {
    let [side, bits] = std::array::from_fn(|_| k.reg(RegClass::B32));
    let bias = k.reg(RegClass::F32);
    // Less 2^23 and the eight that every byte below is too large, and then plus or minus one.
    k.line(format!("shr.u32 {side}, {shared}, 15;"));
    k.line(format!("mad.lo.u32 {bits}, {side}, 2, 0xcb000007;"));
    k.line(format!("mov.b32 {bias}, {bits};"));
    let mut weights = Vec::new();
    for word in words {
        // No byte borrows from the next or reaches into it.
        let eight = k.reg(RegClass::B32);
        k.line(format!("xor.b32 {eight}, {word}, 0x80808080;"));
        k.line(format!("sub.u32 {eight}, {eight}, 0x7f7f7f7f;"));
        k.line(format!("shl.b32 {eight}, {eight}, 3;"));
        for byte in 0..4 {
            let weight = k.reg(RegClass::F32);
            let select = 0x7650 + byte;
            k.line(format!(
                "prmt.b32 {weight}, {eight}, 0x4b000000, 0x{select:04x};"
            ));
            k.line(format!("add.rn.f32 {weight}, {weight}, {bias};"));
            k.line(format!("mul.rn.f32 {weight}, {weight}, {scale};"));
            weights.push(weight);
        }
    }
    weights
}

// The FP32 weights of the lane's eight columns in group `g`.
fn weights(k: &mut KernelBuilder, ggml: u32, g: usize, row: &Row, codes: &[Reg]) -> Vec<Reg> {
    let level = k.reg(RegClass::B32);
    match ggml {
        21 => k.line(format!("bfe.u32 {level}, {}, {}, 4;", row.words[8], 4 * g)),
        17 => k.line(format!("bfe.u32 {level}, {}, {}, 4;", row.words[0], 8 * g)),
        22 => k.line(format!("bfe.u32 {level}, {}, {}, 4;", row.words[9], 8 * g)),
        19 => k.line(format!("bfe.u32 {level}, {}, 12, 3;", row.words[4 + g])),
        _ => k.line(format!("shr.u32 {level}, {}, 28;", row.words[4 + g])),
    };
    let scale = k.reg(RegClass::F32);
    k.line(format!("mad.lo.u32 {level}, {level}, 2, 1;"));
    k.line(format!("cvt.rn.f32.u32 {scale}, {level};"));
    k.line(format!("mul.rn.f32 {scale}, {scale}, {};", row.factors[0]));
    if ggml == 19 {
        return eighths(k, [codes[0], codes[1]], row.words[4 + g], scale);
    }
    (0..8)
        .map(|i: u32| {
            let weight = byte_value(k, codes[i as usize / 4], i % 4, 0);
            let [sign, bits] = std::array::from_fn(|_| k.reg(RegClass::B32));
            k.line(format!("mul.rn.f32 {weight}, {weight}, {scale};"));
            // No grid level is zero, so the sign may follow the product.
            k.line(format!("shl.b32 {sign}, {}, {};", codes[2], 31 - i));
            k.line(format!("and.b32 {sign}, {sign}, 0x80000000;"));
            k.line(format!("mov.b32 {bits}, {weight};"));
            k.line(format!("xor.b32 {bits}, {bits}, {sign};"));
            k.line(format!("mov.b32 {weight}, {bits};"));
            weight
        })
        .collect()
}

// Finish the column sums, a list of eight a line. A distance between lanes lets one shuffle serve two lines:
// a lane keeps the half of its lines that its bit names and sends its share of the other half. Lane `q` of
// its four ends with the lines from `q` quarters on, in order.
fn finish_lines(
    k: &mut KernelBuilder,
    step: u32,
    mut lines: Vec<Vec<Reg>>,
    share: Reg,
) -> Vec<Reg> {
    let sent = k.reg(RegClass::B32);
    let upper = k.reg(RegClass::Pred);
    for distance in [16, 8, 4, 2, 1] {
        if distance != step && distance != 2 * step {
            for line in &mut lines {
                let rest = line.split_off(line.len() / 2);
                for (a, b) in line.iter().zip(&rest) {
                    k.line(format!("add.rn.f32 {a}, {a}, {b};"));
                }
            }
            continue;
        }
        let lanes = distance / step;
        let rest = lines.split_off(lines.len() / 2);
        k.line(format!("and.b32 {sent}, {share}, {lanes};"));
        k.line(format!("setp.ne.u32 {upper}, {sent}, 0;"));
        for (&a, &b) in lines.iter().flatten().zip(rest.iter().flatten()) {
            k.line(format!("selp.b32 {sent}, {a}, {b}, {upper};"));
            k.line(format!("selp.f32 {a}, {b}, {a}, {upper};"));
            meet(k, a, sent, lanes);
        }
    }
    lines.into_iter().flatten().collect()
}

// The lane's share of its row group and the first row it sums.
fn place(k: &mut KernelBuilder, cut: ExpertTileShape) -> [Reg; 2] {
    let [share, row, t] = std::array::from_fn(|_| k.reg(RegClass::B32));
    k.line(format!("mov.u32 {row}, %ctaid.x;"));
    k.line(format!("mov.u32 {t}, %tid.y;"));
    k.line(format!("mad.lo.u32 {row}, {row}, {}, {t};", cut.warps));
    k.line(format!("mov.u32 {share}, %tid.x;"));
    k.line(format!("shr.u32 {t}, {share}, 2;"));
    k.line(format!("mad.lo.u32 {row}, {row}, {GROUPS}, {t};"));
    k.line(format!("mul.lo.u32 {row}, {row}, {};", cut.rows));
    k.line(format!("and.b32 {share}, {share}, 3;"));
    [share, row]
}

// The tile's matrix offset, its token count, its first output line and a zero, and where its descriptor is.
fn head(k: &mut KernelBuilder, cut: ExpertTileShape, input: Reg) -> ([Reg; 4], Reg) {
    let at = k.reg(RegClass::B64);
    let [matrix, tokens, line, zero] = std::array::from_fn(|_| k.reg(RegClass::B32));
    k.line(format!("mov.u32 {zero}, %ctaid.y;"));
    k.line(format!(
        "mad.wide.u32 {at}, {zero}, {}, {input};",
        cut.header()
    ));
    k.line(format!(
        "ld.global.v4.b32 {{{matrix}, {tokens}, {line}, {zero}}}, [{at}];"
    ));
    ([matrix, tokens, line, zero], at)
}

/// What the loop over a matrix's columns works on.
struct Turns {
    cut: ExpertTileShape,
    own: Encoding,
    /// Turns of a row and its bytes.
    count: u32,
    stride: u32,
    at: Place,
    /// The tile's token count, and each token's activations from the lane's first column on.
    tokens: Reg,
    xs: Vec<Reg>,
    /// Lines are in token order, then row order, and each has the sums of the lane's eight columns.
    lines: Vec<Vec<Reg>>,
    left: Reg,
    more: Reg,
    /// Whether the lanes of a row group share their reads of the scales.
    shared: bool,
}

// The lane's eight activations of a token in the group at `offset`.
fn inputs(k: &mut KernelBuilder, guard: &str, x: Reg, offset: u32, split: u32, to: &[Reg]) {
    for (four, some) in to.chunks(4).enumerate() {
        k.line(format!(
            "{guard}ld.global.v4.f32 {{{}, {}, {}, {}}}, [{x}+{}];",
            some[0],
            some[1],
            some[2],
            some[3],
            offset + 4 * split * four as u32
        ));
    }
}

/// The MXFP4 block that a lane holds of a row: the words of its codes and its scale, or under `shared` the scale of
/// the turn's block that has the lane's place in its row group.
struct Block {
    offset: u32,
    words: [Reg; 2],
    scale: Reg,
    shared: bool,
}

impl Block {
    // Where the codes of block `b` begin. They lie across two words, but for the last block's of a turn.
    fn codes(b: u32) -> u32 {
        BLOCK * b + 1
    }

    // Read block `b` of the row, counted from the lane's pointers on.
    fn read(&self, k: &mut KernelBuilder, guard: &str, at: Place, b: u32) {
        let codes = Self::codes(b);
        let count = if codes.is_multiple_of(4) { 1 } else { 2 };
        for (word, step) in self.words.iter().zip([0, 4]).take(count) {
            let from = self.offset + codes / 4 * 4 + step;
            k.line(format!(
                "{guard}ld.global.u32 {word}, [{}+{from}];",
                at.codes
            ));
        }
        if !self.shared || b.is_multiple_of(LANES) {
            let from = self.offset + BLOCK * b;
            k.line(format!(
                "{guard}ld.global.u8 {}, [{}+{from}];",
                self.scale, at.signs
            ));
        }
    }

    // The FP32 weights of the lane's eight columns, once block `b` is in the registers.
    fn weights(&self, k: &mut KernelBuilder, b: u32) -> Vec<Reg> {
        let [mut word, high] = self.words;
        let skew = Self::codes(b) % 4;
        if skew != 0 {
            let low = word;
            let select = 0x3210 + 0x1111 * skew;
            word = k.reg(RegClass::B32);
            k.line(format!("prmt.b32 {word}, {low}, {high}, 0x{select:04x};"));
        }
        // The power of two of an E8M0 exponent. Zero is the subnormal 2^-127. The largest exponent makes an
        // infinity here and a NaN of its product with zero below.
        let bits = k.reg(RegClass::B32);
        if self.shared {
            // The mask keeps the lane's row group and takes the lane of the block in it.
            let (scale, limits) = (self.scale, 0x1f | (32 - LANES) << 8);
            k.line(format!(
                "shfl.sync.idx.b32 {bits}, {scale}, {b}, 0x{limits:x}, 0xffffffff;"
            ));
            k.line(format!("shl.b32 {bits}, {bits}, 23;"));
        } else {
            k.line(format!("shl.b32 {bits}, {}, 23;", self.scale));
        }
        k.line(format!("max.u32 {bits}, {bits}, 0x00400000;"));
        minifloats(k, word, bits)
    }
}

// Where the lane touches the cache lines of a turn: its share of each row's 68 bytes, and of the activations of
// every token. The 68 bytes start at a word, so three words 32 bytes apart lie in all their sectors.
fn lines_near(
    k: &mut KernelBuilder,
    cut: ExpertTileShape,
    share: Reg,
    tile: Reg,
    [row, input]: [Reg; 2],
) -> [Reg; 2] {
    let [weights, activations] = std::array::from_fn(|_| k.reg(RegClass::B64));
    let [lane, offset] = std::array::from_fn(|_| k.reg(RegClass::B32));
    k.line(format!("min.u32 {offset}, {share}, 2;"));
    k.line(format!(
        "mad.wide.u32 {weights}, {offset}, {SECTOR}, {row};"
    ));
    let lanes = 32 / cut.tokens;
    k.line(format!("mov.u32 {lane}, %tid.x;"));
    k.line(format!("shr.u32 {offset}, {lane}, {};", lanes.ilog2()));
    k.line(format!("mad.wide.u32 {activations}, {offset}, 4, {tile};"));
    k.line(format!("ld.global.u32 {offset}, [{activations}+{HEAD}];"));
    k.line(format!("and.b32 {lane}, {lane}, {};", lanes - 1));
    k.line(format!(
        "mad.lo.u32 {offset}, {lane}, {}, {offset};",
        SECTOR * near_words(cut)
    ));
    k.line(format!("mad.wide.u32 {activations}, {offset}, 1, {input};"));
    [weights, activations]
}

// Sectors of the activations that a lane touches a turn: 512 bytes a token over the 32 lanes of the warp.
fn near_words(cut: ExpertTileShape) -> u32 {
    cut.tokens * 512 / SECTOR / 32
}

// Touch the lane's share of a turn's cache lines, a register each: its rows' first, then the activations'.
fn touch(
    k: &mut KernelBuilder,
    guard: &str,
    turns: &Turns,
    [weights, activations]: [Reg; 2],
    turn: u32,
    to: &[Reg],
) {
    let (rows, words) = to.split_at(turns.cut.rows as usize);
    for (reg, i) in rows.iter().zip(0..) {
        let from = i * turns.stride + turn * turns.own.bytes;
        k.line(format!("{guard}ld.global.u32 {reg}, [{weights}+{from}];"));
    }
    for (reg, i) in words.iter().zip(0..) {
        let from = i * SECTOR + 4 * turn * turns.own.columns;
        k.line(format!(
            "{guard}ld.global.u32 {reg}, [{activations}+{from}];"
        ));
    }
}

/// What a lane asks the second cache for: its sector of the rows of its group, some turns before they are read.
struct Fetch {
    next: Reg,
    ahead: u32,
}

impl Fetch {
    // Ask for the first turns, a sector a lane and one lane in four the same place.
    fn start(k: &mut KernelBuilder, turns: &Turns) -> Option<Self> {
        let ahead = turns.cut.ahead.min(turns.count);
        if ahead == 0 {
            return None;
        }
        let bytes = ahead * turns.own.bytes;
        let [share, own] = std::array::from_fn(|_| k.reg(RegClass::B32));
        let [at, next] = std::array::from_fn(|_| k.reg(RegClass::B64));
        k.line(format!("mov.u32 {share}, %tid.x;"));
        k.line(format!("and.b32 {share}, {share}, {};", LANES - 1));
        for from in (0..bytes).step_by((LANES * SECTOR) as usize) {
            // The sectors and the last byte touch every sector, wherever the first one starts.
            k.line(format!("mad.lo.u32 {own}, {share}, {SECTOR}, {from};"));
            k.line(format!("min.u32 {own}, {own}, {};", bytes - 1));
            k.line(format!("mad.wide.u32 {at}, {own}, 1, {};", turns.at.row));
            for row in 0..turns.cut.rows {
                k.line(format!("prefetch.global.L2 [{at}+{}];", row * turns.stride));
            }
        }
        if ahead == turns.count {
            return None;
        }
        k.line(format!("mul.lo.u32 {own}, {share}, {SECTOR};"));
        k.line(format!("min.u32 {own}, {own}, {};", turns.own.bytes - 1));
        k.line(format!("mad.wide.u32 {next}, {own}, 1, {};", turns.at.row));
        Some(Self { next, ahead })
    }

    // Ask for a later turn, where the ones that are left with this one reach it.
    fn turn(&self, k: &mut KernelBuilder, turns: &Turns) {
        let p = k.reg(RegClass::Pred);
        k.line(format!("setp.ge.u32 {p}, {}, {};", turns.left, self.ahead));
        for row in 0..turns.cut.rows {
            k.line(format!(
                "@{p} prefetch.global.L2 [{}+{}];",
                self.next,
                self.ahead * turns.own.bytes + row * turns.stride
            ));
        }
        k.line(format!(
            "add.u64 {0}, {0}, {1};",
            self.next, turns.own.bytes
        ));
    }
}

// Sum an MXFP4 tile, in a loop of its own for every number of tokens. A row's block and a token's activations are
// read again right after their last use, which leaves the most work before the next one. The answer is the union
// of the touched words.
fn minifloat_turns(k: &mut KernelBuilder, turns: &Turns, near: [Reg; 2]) -> Result<Reg, EmitError> {
    let Turns {
        cut,
        own,
        at,
        left,
        more,
        ..
    } = *turns;
    let rows: Vec<Block> = (0..cut.rows)
        .map(|i| Block {
            offset: i * turns.stride,
            words: std::array::from_fn(|_| k.reg(RegClass::B32)),
            scale: k.reg(RegClass::B32),
            shared: turns.shared,
        })
        .collect();
    let held: Vec<Vec<Reg>> = (0..cut.tokens)
        .map(|_| (0..8).map(|_| k.reg(RegClass::F32)).collect())
        .collect();
    let touched: Vec<Reg> = (0..cut.rows + near_words(cut))
        .map(|_| k.reg(RegClass::B32))
        .collect();
    let seen = k.reg(RegClass::B32);
    let fetch = Fetch::start(k, turns);
    touch(k, "", turns, near, 0, &touched);
    for row in &rows {
        row.read(k, "", at, 0);
    }
    k.line(format!("mov.b32 {seen}, 0;"));
    k.line(format!("mov.u32 {left}, {};", turns.count));
    let blocks = own.columns / 32;
    let again = format!("@{more} ");
    for tokens in 1..=cut.tokens {
        if tokens < cut.tokens {
            k.line(format!("setp.gt.u32 {more}, {}, {tokens};", turns.tokens));
            k.line(format!("@{more} bra.uni more_than_{tokens};"));
        }
        let held = &held[..tokens as usize];
        for (&x, to) in turns.xs.iter().zip(held) {
            inputs(k, "", x, 0, own.split, to);
        }
        k.label(&format!("turn_loop_{tokens}"))?;
        // A second copy of the turn could need more registers than the blocks leave.
        k.line(".pragma \"nounroll\";");
        k.line(format!("sub.u32 {left}, {left}, 1;"));
        k.line(format!("setp.ne.u32 {more}, {left}, 0;"));
        if let Some(fetch) = &fetch {
            fetch.turn(k, turns);
        }
        for b in 0..blocks {
            // What lies behind the last block belongs to the next turn.
            let guard = if b + 1 == blocks { again.as_str() } else { "" };
            for (i, row) in rows.iter().enumerate() {
                let weights = row.weights(k, b);
                row.read(k, guard, at, b + 1);
                for (token, input) in held.iter().enumerate() {
                    let line = &turns.lines[token * rows.len() + i];
                    for ((x, weight), sum) in input.iter().zip(&weights).zip(line) {
                        k.line(format!("fma.rn.f32 {sum}, {x}, {weight}, {sum};"));
                    }
                    if i + 1 == rows.len() {
                        inputs(k, guard, turns.xs[token], 128 * (b + 1), own.split, input);
                    }
                }
            }
            if b == 0 {
                // The touches of this turn were sent a turn ago, so nothing waits here but the first turn.
                for reg in &touched {
                    k.line(format!("or.b32 {seen}, {seen}, {reg};"));
                }
                touch(k, &again, turns, near, 1, &touched);
            }
        }
        for x in turns.xs[..tokens as usize].iter().chain([&near[1]]) {
            k.line(format!("add.u64 {x}, {x}, {};", 4 * own.columns));
        }
        for pointer in [at.signs, at.codes, near[0]] {
            k.line(format!("add.u64 {pointer}, {pointer}, {};", own.bytes));
        }
        k.line(format!("@{more} bra.uni turn_loop_{tokens};"));
        if tokens < cut.tokens {
            k.line("bra.uni turns_done;");
            k.label(&format!("more_than_{tokens}"))?;
        }
    }
    k.label("turns_done")?;
    Ok(seen)
}

// Sum a tile of an IQ type. `moving` are the pointers into the matrix, and `ends` tell whether the tile ends
// before each pair of tokens but the first.
fn grid_turns(
    k: &mut KernelBuilder,
    ggml: u32,
    turns: &Turns,
    moving: &[Reg],
    ends: &[Reg],
) -> Result<(), EmitError> {
    let Turns {
        cut,
        own,
        at,
        left,
        more: p,
        ..
    } = *turns;
    let mut rows: Vec<Row> = (0..cut.rows)
        .map(|i| Row {
            offset: i * turns.stride,
            words: Vec::new(),
            halves: Vec::new(),
            factors: Vec::new(),
        })
        .collect();
    let fetch = Fetch::start(k, turns);
    k.line(format!("mov.u32 {left}, {};", turns.count));
    k.label("turn_loop")?;
    k.line(format!("sub.u32 {left}, {left}, 1;"));
    if let Some(fetch) = &fetch {
        fetch.turn(k, turns);
    }
    for group in 0..own.columns / 32 {
        let g = (group % AHEAD) as usize;
        if g == 0 {
            for row in &mut rows {
                read(k, ggml, at, group, row);
            }
            for row in &mut rows {
                settle(k, ggml, at, row);
            }
        }
        let coded: Vec<Vec<Reg>> = rows
            .iter()
            .map(|row| codes(k, ggml, at, group, row))
            .collect();
        let mut decoded: Vec<Vec<Reg>> = Vec::new();
        for pair in 0..cut.tokens / TOKENS_PER_PAIR {
            if pair > 0 {
                let end = ends[pair as usize - 1];
                k.line(format!("@{end} bra.uni past_{group};"));
            }
            let first = (TOKENS_PER_PAIR * pair) as usize;
            let mut held: Vec<Vec<Reg>> = Vec::new();
            for &x in &turns.xs[first..first + TOKENS_PER_PAIR as usize] {
                let line: Vec<Reg> = (0..8).map(|_| k.reg(RegClass::F32)).collect();
                inputs(k, "", x, 128 * group, own.split, &line);
                held.push(line);
            }
            // The weights serve every token of the tile.
            if pair == 0 {
                for (row, codes) in rows.iter().zip(&coded) {
                    decoded.push(weights(k, ggml, g, row, codes));
                }
            }
            let sums = turns.lines[first * rows.len()..].chunks(rows.len());
            for (input, lines) in held.iter().zip(sums) {
                for (weights, line) in decoded.iter().zip(lines) {
                    for ((a, b), sum) in input.iter().zip(weights).zip(line) {
                        k.line(format!("fma.rn.f32 {sum}, {a}, {b}, {sum};"));
                    }
                }
            }
        }
        k.label(&format!("past_{group}"))?;
    }
    for x in &turns.xs {
        k.line(format!("add.u64 {x}, {x}, {};", 4 * own.columns));
    }
    for pointer in moving {
        k.line(format!("add.u64 {pointer}, {pointer}, {};", own.bytes));
    }
    k.line(format!("setp.ne.u32 {p}, {left}, 0;"));
    k.line(format!("@{p} bra.uni turn_loop;"));
    Ok(())
}

pub(super) fn program(
    target: Target,
    ggml: u32,
    columns: u32,
    cut: ExpertTileShape,
    activate: bool,
) -> Result<PtxKernel, EmitError> {
    let unsupported = EmitError::BadOperand("Nano expert tile");
    let Some(own) = encoding(ggml) else {
        return Err(unsupported);
    };
    if !cut.holds() || columns == 0 || columns > 1 << 16 || !columns.is_multiple_of(own.columns) {
        return Err(unsupported);
    }
    let stride = columns / own.columns * own.bytes;
    let up = if activate { "_up" } else { "" };
    let name = format!(
        "nano_tiles{up}_{ggml}_{columns}_{}x{}",
        cut.rows, cut.tokens
    );
    let mut builder = KernelBuilder::new(target, &name)?;
    let k = &mut builder;
    k.exact_block([32, cut.warps, 1])?;
    k.min_ctas(cut.resident);
    for name in ["weights", "input", "out"] {
        k.param(name, ArgKind::Ptr)?;
    }
    k.param("rows", ArgKind::U32)?;
    if ggml != 39 {
        k.param("table", ArgKind::Ptr)?;
    }

    let row = k.ld_param("weights")?;
    let input = k.ld_param("input")?;
    let book = if ggml == 39 {
        None
    } else {
        Some(k.ld_param("table")?)
    };
    let [share, first] = place(k, cut);
    let ([matrix, tokens, ..], tile) = head(k, cut, input);
    let empty = k.reg(RegClass::Pred);
    k.line(format!("setp.eq.u32 {empty}, {tokens}, 0;"));
    k.line(format!("@{empty} ret;"));
    k.line(format!("mad.wide.u32 {row}, {matrix}, 1, {row};"));
    k.line(format!("mad.wide.u32 {row}, {first}, {stride}, {row};"));
    let near = (ggml == 39).then(|| lines_near(k, cut, share, tile, [row, input]));

    // Each token's activations, from the lane's first column on.
    let mut offsets = Vec::new();
    for four in 0..cut.tokens.div_ceil(4) {
        let some: Vec<Reg> = (0..cut.tokens.min(4))
            .map(|_| k.reg(RegClass::B32))
            .collect();
        let names: Vec<String> = some.iter().map(|reg| reg.to_string()).collect();
        k.line(format!(
            "ld.global.v{}.b32 {{{}}}, [{tile}+{}];",
            some.len(),
            names.join(", "),
            HEAD as u32 + 16 * four
        ));
        offsets.extend(some);
    }
    k.line(format!(
        "mad.wide.u32 {input}, {share}, {}, {input};",
        4 * own.step
    ));
    let mut xs = Vec::new();
    for offset in offsets {
        let x = k.reg(RegClass::B64);
        k.line(format!("mad.wide.u32 {x}, {offset}, 1, {input};"));
        xs.push(x);
    }
    // Whether the tile ends before each pair of tokens but the first. An MXFP4 tile has a loop for each count.
    let mut ends = Vec::new();
    let pairs = if ggml == 39 {
        1
    } else {
        cut.tokens / TOKENS_PER_PAIR
    };
    for pair in 1..pairs {
        let end = k.reg(RegClass::Pred);
        k.line(format!(
            "setp.lt.u32 {end}, {tokens}, {};",
            TOKENS_PER_PAIR * pair + 1
        ));
        ends.push(end);
    }

    // The lane's codes are its share of 16 bytes, or two of eight index bytes and one of four sign bytes. With
    // eight levels an index, they are one of four indices.
    let shift = k.reg(RegClass::B32);
    let codes_at = k.reg(RegClass::B64);
    let mut at = Place {
        row,
        codes: codes_at,
        signs: row,
        shift,
        level: shift,
        book,
    };
    let mut moving = vec![row, codes_at];
    let pitch = match ggml {
        39 => 4,
        16 | 19 | 22 => 1,
        _ => 2,
    };
    k.line(format!("mad.wide.u32 {codes_at}, {share}, {pitch}, {row};"));
    if ggml == 21 {
        at.signs = k.reg(RegClass::B64);
        k.line(format!("mad.wide.u32 {}, {share}, 1, {row};", at.signs));
        moving.push(at.signs);
    }
    if ggml == 22 {
        at.signs = codes_at;
    }
    let shared = matches!((target, ggml), (Target::Sm121a, 39));
    if shared {
        at.signs = k.reg(RegClass::B64);
        k.line(format!(
            "mad.wide.u32 {}, {share}, {BLOCK}, {row};",
            at.signs
        ));
    }
    if !matches!(ggml, 17 | 39) {
        let bits = match ggml {
            21 | 22 => 2,
            19 => 3,
            _ => 7,
        };
        k.line(format!("mul.lo.u32 {shift}, {share}, {bits};"));
    }
    if matches!(ggml, 17 | 22) {
        at.level = k.reg(RegClass::B32);
        k.line(format!("shr.u32 {}, {share}, 1;", at.level));
        k.line(format!("shl.b32 {}, {}, 2;", at.level, at.level));
    }

    let mut lines: Vec<Vec<Reg>> = Vec::new();
    for _ in 0..cut.tokens * cut.rows {
        let line: Vec<Reg> = (0..8).map(|_| k.reg(RegClass::F32)).collect();
        for sum in &line {
            k.line(format!("mov.b32 {sum}, 0;"));
        }
        lines.push(line);
    }
    let [left, t] = std::array::from_fn(|_| k.reg(RegClass::B32));
    let p = k.reg(RegClass::Pred);
    let turns = Turns {
        cut,
        own,
        count: columns / own.columns,
        stride,
        at,
        tokens,
        xs,
        lines,
        left,
        more: p,
        shared,
    };
    let seen = if let Some(near) = near {
        Some(minifloat_turns(k, &turns, near)?)
    } else {
        grid_turns(k, ggml, &turns, &moving, &ends)?;
        None
    };

    // The place is computed again, so no register holds it through the loop.
    let [share, first] = place(k, cut);
    let own_lines = cut.rows * cut.tokens / 4;
    let finished = finish_lines(k, own.step, turns.lines, share);
    let input = k.ld_param("input")?;
    let ([_, tokens, line, zero], _) = head(k, cut, input);
    if let Some(seen) = seen {
        // Only the packet knows that this adds nothing.
        k.line(format!("and.b32 {seen}, {seen}, {zero};"));
        k.line(format!("add.u32 {line}, {line}, {seen};"));
    }
    let height = k.ld_param("rows")?;
    let y = k.ld_param("out")?;
    k.line(format!("mul.lo.u32 {share}, {share}, {own_lines};"));
    for (i, sum) in finished.into_iter().enumerate() {
        if activate {
            activated(k, sum);
        }
        let token = k.reg(RegClass::B32);
        let to = k.reg(RegClass::B64);
        k.line(format!("add.u32 {t}, {share}, {i};"));
        k.line(format!("shr.u32 {token}, {t}, {};", cut.rows.ilog2()));
        k.line(format!("setp.lt.u32 {p}, {token}, {tokens};"));
        k.line(format!("and.b32 {t}, {t}, {};", cut.rows - 1));
        k.line(format!("add.u32 {t}, {t}, {first};"));
        k.line(format!("add.u32 {token}, {token}, {line};"));
        k.line(format!("mad.lo.u32 {t}, {token}, {height}, {t};"));
        k.line(format!("mad.wide.u32 {to}, {t}, 4, {y};"));
        k.line(format!("@{p} st.global.f32 [{to}], {sum};"));
    }
    k.line("ret;");
    builder.finish()
}
