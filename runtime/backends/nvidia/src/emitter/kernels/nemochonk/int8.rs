// =============================================================================
// File: int8.rs
// Description: Nano prompt products on the integer matrix unit, INT8 activation blocks over the GGUF rows as stored.
// Example: let kernel = int8_product(target, Int8Matrix { weights, form }, 3072, Int8Out::Plain)?;
// =============================================================================

//! `nano_prefill` keeps one FP32 chain a column and so runs on the scalar units. These programs run the same
//! matrices on `mma.m16n8k32.s8` and read the GGUF bytes where they lie: no second copy of a weight and no other layout.
//!
//! **Numerics** (ADR-0050 amendments of 2026-12-23 and, for the spans, of 2026-12-25). A span of 128 activations has the
//! scale `d = m / 127`, `m` its largest magnitude, and the codes `x * (127 / m)`, each rounded once to the nearest integer,
//! ties to even. A span whose `m` is below `2^-100` has the scale and the codes zero, and one that holds no finite `m` the
//! scale NaN. A row of codes says a span's scale four times, once a block of 32 columns. The dot
//! product of the codes with the weights' own over the columns that share a weight scale, 32 of them or for `Q6_K`,
//! `IQ2_XS` and `IQ2_S` sixteen, is an exact integer `s`. It enters the output's running sum as
//! `fma(f32(s), w * d, sum)`, `w` the weights' scale, in ascending order of the columns from zero. The four blocks of a
//! `Q8_0` or an MXFP4 span enter it together: with `c = 3 * 2^22` and their integers `s0` to `s3` it is `a = (c + s0) * w0`, three times
//! `a = fma(c + s, w, a)`, `a = fma(((w0 + w1) + w2) + w3, -c, a)` and `sum = fma(a, d, sum)`. A span under one scale of
//! weights is one integer ([`spans`]). Behind it a block of
//! `Q4_K` or `Q5_K`, which has a minimum `n`, enters `fma(f32(a) * d, -n, sum)`, `a` the exact sum of the activation
//! codes. The weights' codes are those of the file: a `Q8_0` byte, a `Q4_K` or `Q5_K` number, an `IQ4_XS` level, twice an
//! MXFP4 value, four times a `Q6_K` one, a signed grid level of the `IQ` types, eight times one of `IQ1_S` with its
//! shift, with `w` the exact rest of the file's factors. So an output is a function of its row and its token alone,
//! whatever the block, the tile or the launch holds. The up projections apply the instructions of `nano_up` to the
//! finished sum and store the result as the blocks that the down projection reads.
//!
//! **The sum of the codes** is a product too: the `mma` of a block's codes with rows of ones answers each lane the sums
//! of its own two tokens. A row of codes holds none, so it is the same for every encoding.
//!
//! **Fragments.** Lane `4 g + t` holds rows `g` and `g + 8` of its warp's sixteen and columns `4 t` to `4 t + 3` of each
//! half block. The order of the columns inside an `mma` is that of an MXFP4 word's nibbles, alike for both operands. A
//! row of codes lies in that order ([`int8_place`]), its scales behind it ([`int8_row_bytes`]).
//!
//! **The integer's float.** The addend of an `mma` is `0x4b400000`, the bits of `3 * 2^22`. A sum of at most
//! `32 * 127 * 128` added to them is the float `3 * 2^22 + s`, so one subtraction gives `f32(s)` and no conversion runs.
//!
//! **Packets.** Dense: `weights`, `input` (`[tokens]` rows of codes), `out` (a line a token), `rows`, `tokens`. Routed:
//! `weights` (the bank), `input` (the descriptors of [`int8_descriptors`], then the rows of codes), `out` (a line a job)
//! and `rows` of one matrix. A program over weights with a grid takes behind them the encoding's lane table
//! (`tenta_quant::packed_lanes`), a device allocation of its own, which starts at a multiple of 256. Lone: `weights`,
//! `input` (one FP32 row), `out` (an FP32 line, of an up projection its activation) and `rows`, the table, then for each
//! further matrix its weights, its line, its rows and its first block ([`int8_lone_grid`]).
//!
//! **Reading ahead.** A warp holds the bytes of the next blocks while it multiplies the current ones, so the wait for
//! memory lies behind that work. Where few blocks read a matrix, they also ask the second cache for what comes later. The
//! up projections pass the largest magnitudes between two warps in shared memory. No local memory.
//!
//! **Bounds.** The last tile of rows starts early enough to end with the matrix and stores only its own rows. A dense
//! launch reads whole tiles of tokens ([`int8_dense_tokens`]) and a routed tile reads its last token again, and no token
//! past the last one is stored.

use super::super::mxfp4_gemm_s8::{decode_paired, int8_tables, mask_sources, scale_factor};
use crate::emitter::{EmitError, KernelBuilder, PtxKernel, Reg, RegClass};
use crate::kernel::{ArgKind, LaunchConfig, Target};
pub use boxes::{Int8Box, int8_boxed, int8_boxes};
use grids::Grids;
pub use ring::{
    INT8_RING_BYTES, INT8_RING_FAULT, INT8_RING_TILES, INT8_RING_TOKENS, int8_ring,
    int8_ring_descriptors, int8_ring_header, int8_ring_room, int8_rings,
};
pub use spans::{int8_spans, int8_spans_grid};
use std::cell::Cell;
pub use threads::{int8_threads, int8_threads_grid};
pub use walk::coarse::{
    COARSE_HUSHED, SHARES_TURN, coarse_bands, coarse_bands_grid, coarse_picks, coarse_picks_grid,
    coarse_planes, coarse_planes_bytes, coarse_planes_grid, coarse_scan, coarse_scan_grid,
    coarse_takes, head_shares, head_shares_grid,
};
#[cfg(any(test, target_os = "linux", target_os = "windows"))]
pub(crate) use walk::coarse::{COARSE_SCAN_GROUPS, coarse_scan_group, coarse_scan_group_grid};
pub use weights::Int8Weights;

mod activate;
mod boxes;
mod columns;
mod grids;
mod nibbles;
mod ring;
mod six;
mod spans;
mod threads;
mod tiles;
mod walk;
mod weights;

/// Rows of one warp, the height of an `mma`.
const ROWS: u32 = 16;
/// Tokens of one `mma`.
const MMA_TOKENS: u32 = 8;
/// Columns whose codes lie together in shared memory. A stage, what one loop turn multiplies, is one or two of them.
const SPAN: u32 = 128;
/// Most spans that a block keeps in shared memory.
const MOST_SPANS: u32 = 4;
/// Pairs of products that the assembler may overlap. Without a bound it loads a stage's whole input into registers, which
/// only the four decode rows of a routed tile are few enough for: they take a fifth to a third less time so.
const FENCE: usize = 4;
/// Products of a block of eight warps from one [`Tile::part`] to the next, and of one with more tiles than a pair of blocks
/// has registers for.
const PART: [usize; 2] = [16, 32];
/// Spans that a routed block goes through at least, over as many blocks of rows as that takes. A matrix of 768 columns
/// has six, and a block that ends after them has waited for its first ones most of its time.
const LONG: u32 = 48;
/// The same for the tiles of a decode pass, which are too few for the units of the card if they are cut no finer.
const SHORT: u32 = 12;
/// Spans of a routed block's weights that it asks the second cache for together, so that neighbouring bytes of a row
/// leave the memory at once.
const BURST: u32 = 8;
/// Stages behind a weight's copy that a dense program with `ahead` asks the second cache for, whole pairs of them. Few blocks
/// read the matrix of a short prompt, so what is on its way bounds the product. A long one has many readers of the same
/// bytes, and there the asks only cost.
const LEAD: u32 = 2;
/// Most static shared memory of a block. Two stages that pass it are dynamic.
const SHARED: u32 = 48 << 10;
/// Warps of a group, over 64 consecutive rows.
const WARPS: u32 = 4;
/// Descriptor bytes of a routed tile of so many tokens: the matrix's byte offset, the tokens, the first output line and
/// whether the tile before it reads the same matrix, then each token's byte offset in the packet, all u32.
#[must_use]
pub const fn int8_tile(tokens: usize) -> usize {
    16 + 4 * tokens
}
/// Launch limit of a grid's second and third extents.
const MOST_BLOCKS: u32 = 65_535;

/// Which matrices a program reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Int8Form {
    /// One matrix over consecutive tokens, `8 tiles` of them a block. With `ahead` it asks the second cache for weights
    /// before it copies them, which is faster where the launch is one tile of tokens. A `tall` block has two groups of warps
    /// over [`SPAN`] rows, all of which one scale stands for where they are activated into rows of [`Int8Codes::Eight`].
    Dense { tiles: u32, ahead: bool, tall: bool },
    /// The same for a long block of a prompt, 192 tokens over [`SPAN`] rows, whose stages come as boxes of tensor maps
    /// ([`int8_boxed`]).
    Boxes,
    /// Picked matrices of a bank, each over the tokens that picked it. Its blocks over rows of [`Int8Codes::Eight`] are tall
    /// and `8 tiles` tokens wide ([`Int8Weights::picked`]). The few rows of a decode pass that pick the same matrix fill one
    /// `mma`, whatever `tiles` says.
    Routed { tiles: u32 },
    /// Either product of the picks of a wide pass where one launch has both ([`int8_ring`]).
    Ring { tiles: u32 },
    /// One FP32 row over up to [`MOST_PARTS`] matrices of one width, which one launch multiplies side by side. Its blocks
    /// code the row themselves while their first weights are on the way, so a lone row waits for no launch before its
    /// product.
    Lone { parts: u32 },
    /// The same launch by the program whose threads keep their columns and go down the rows, for weights that no table
    /// spells. It takes up to [`MOST_WALKED`] FP32 rows behind one another, and leaves a line a row for each matrix.
    Walk { parts: u32, tokens: u32 },
}

/// Most matrices of a [`Int8Form::Lone`] launch.
pub const MOST_PARTS: usize = 6;
/// Most tokens of a [`Int8Form::Walk`] launch.
pub const MOST_WALKED: u32 = 4;

/// The integers of the activations that a program multiplies.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Int8Codes {
    /// A signed byte each.
    Eight,
    /// Sixteen bits each, as the two signed bytes of `256 high + low`. A token is two rows of codes, the low bytes and
    /// behind them the high ones, whose scales are the first row's.
    Sixteen,
}

impl Int8Codes {
    /// Rows of codes of a token.
    pub(super) const fn halves(self) -> u32 {
        match self {
            Self::Eight => 1,
            Self::Sixteen => 2,
        }
    }

    /// Bytes of the codes of one token over `columns`, a multiple of 128.
    #[must_use]
    pub const fn row_bytes(self, columns: usize) -> usize {
        self.halves() as usize * int8_row_bytes(columns)
    }

    /// The largest magnitude of a code, as an FP32 literal.
    const fn most(self) -> &'static str {
        match self {
            Self::Eight => "0f42fe0000",
            Self::Sixteen => "0f46fefe00",
        }
    }
}

/// The matrices of a program: how the file stores them, which it reads and what it multiplies them by.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Int8Matrix {
    pub weights: Int8Weights,
    pub form: Int8Form,
    pub codes: Int8Codes,
}

/// What a program stores of a finished sum.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Int8Out {
    /// The FP32 sum.
    Plain,
    /// The sum in FP16, an infinity where it is past the range.
    Halves,
    /// `nano_up`'s activation of it, in codes as the program reads them.
    Activated,
}

impl Int8Out {
    /// Bytes of the line of one token over `rows`.
    #[must_use]
    pub const fn line(self, codes: Int8Codes, rows: usize) -> usize {
        match self {
            Self::Plain => 4 * rows,
            Self::Halves => 2 * rows,
            Self::Activated => codes.row_bytes(rows),
        }
    }

    /// Whether a line of `rows` has this form.
    const fn holds(self, rows: u32) -> bool {
        !matches!(self, Self::Activated) || rows.is_multiple_of(128)
    }

    /// What the name of a program says of it.
    const fn suffix(self) -> &'static str {
        match self {
            Self::Plain => "",
            Self::Halves => "_halves",
            Self::Activated => "_up",
        }
    }
}

impl Int8Matrix {
    /// Blocks of rows that a block of a launch multiplies one after the other.
    const fn rounds(self, columns: u32) -> u32 {
        let spans = match (self.form, self.codes) {
            (
                Int8Form::Dense { .. }
                | Int8Form::Boxes
                | Int8Form::Ring { .. }
                | Int8Form::Lone { .. }
                | Int8Form::Walk { .. },
                _,
            ) => {
                return 1;
            }
            (Int8Form::Routed { .. }, Int8Codes::Eight) => LONG,
            (Int8Form::Routed { .. }, Int8Codes::Sixteen) => SHORT,
        };
        let rounds = (spans * SPAN).div_ceil(columns).next_power_of_two() / self.groups();
        if rounds > 1 { rounds } else { 1 }
    }

    /// Blocks of a launch over the rows of one matrix. Only a matrix in tiles may end inside the last one.
    fn blocks(self, [columns, rows]: [u32; 2]) -> Option<u32> {
        let whole = self.height() * self.rounds(columns);
        let least = if self.weights.tiled() {
            self.height()
        } else {
            whole
        };
        (rows > 0 && rows.is_multiple_of(least)).then(|| rows.div_ceil(whole))
    }

    /// Groups of warps of a block, each over the rows behind those of the one before it. All of them read the same tokens. So
    /// a load of a tile's codes serves twice the rows, and a scheduler whose warp waits for its own results has another one.
    const fn groups(self) -> u32 {
        match self.form {
            Int8Form::Ring { .. } => ring::WARPS / WARPS,
            Int8Form::Dense { tall: true, .. } | Int8Form::Boxes => 2,
            Int8Form::Routed { .. } if matches!(self.codes, Int8Codes::Eight) => 2,
            _ => 1,
        }
    }

    /// Whether the four blocks of a span enter a sum together, under their token's one scale.
    const fn joins(self) -> bool {
        matches!(self.codes, Int8Codes::Eight) && self.weights.stage_is_a_span()
    }

    /// Warps of a block.
    const fn warps(self) -> u32 {
        WARPS * self.groups()
    }

    /// Rows that the warps of a block multiply side by side.
    const fn height(self) -> u32 {
        ROWS * self.warps()
    }

    /// `mma` widths of tokens of a block.
    pub(crate) const fn tiles(self) -> u32 {
        match (self.form, self.codes) {
            (Int8Form::Dense { tiles, .. } | Int8Form::Ring { tiles }, _)
            | (Int8Form::Routed { tiles }, Int8Codes::Eight) => tiles,
            (Int8Form::Boxes, _) => boxes::TILES,
            (Int8Form::Routed { .. }, Int8Codes::Sixteen)
            | (Int8Form::Lone { .. } | Int8Form::Walk { .. }, _) => 1,
        }
    }

    /// Tokens of a tile.
    pub(crate) const fn tokens(self) -> u32 {
        MMA_TOKENS * self.tiles() / self.codes.halves()
    }

    /// Descriptor bytes of a routed tile.
    const fn header(self) -> u32 {
        int8_tile(self.tokens() as usize) as u32
    }

    /// Rows of codes that a block has in shared memory.
    const fn code_rows(self) -> u32 {
        match self.form {
            Int8Form::Lone { .. } => self.codes.halves(),
            _ => MMA_TOKENS * self.tiles(),
        }
    }

    /// Where a stage's token scales and its weights lie behind its codes, its size and the stages of a block. The codes of
    /// a lone row lie whole behind the ring.
    const fn ring(self) -> [u32; 4] {
        let stage = self.weights.stage();
        let codes = match self.form {
            Int8Form::Lone { .. } => 0,
            _ => MMA_TOKENS * self.tiles() * stage,
        };
        let scales = codes / 8;
        let size = codes + scales + self.height() * self.weights.pitch();
        let fits = (SHARED - self.weights.grid()[1]) / size;
        let most = MOST_SPANS * SPAN / stage;
        let least = self.least();
        let depth = if fits > most {
            most
        } else if fits < least {
            least
        } else {
            fits
        };
        [codes, codes + scales, size, depth]
    }

    /// Stages of a ring that does not fit static shared memory. The copies are most of what a wide tile over the turned bank
    /// takes (measured on sm_121a: a third stage takes 8 % off its launch), and no other wide tile has room for a third under
    /// the 99 KiB that a block may ask for.
    const fn least(self) -> u32 {
        match (self.weights, self.form) {
            (Int8Weights::Mxfp4Columns, Int8Form::Routed { tiles: 16 }) => 3,
            _ => 2,
        }
    }

    /// Where a lone row's codes and its scales lie: behind the ring.
    const fn row_at(self, columns: u32) -> [u32; 2] {
        let [_, _, size, depth] = self.ring();
        [depth * size, depth * size + self.code_rows() * columns]
    }

    /// Where a block's activated sums lie in shared memory as codes, a tile's row behind the other, their scales behind them,
    /// behind those what the sums of [`Int8Codes::Eight`] are multiplied by, a token's number, and the end of all. A block of one turn has read its ring by then and puts them there; the others keep theirs behind
    /// the ring and [`Self::most_at`].
    const fn coded_at(self, columns: u32) -> [u32; 4] {
        let codes = if self.rounds(columns) > 1 {
            self.behind()
        } else {
            0
        };
        let scales = codes + self.code_rows() * self.height();
        let factors = scales + self.tokens() * self.height() / 8;
        let end = match self.codes {
            Int8Codes::Eight => factors + 4 * self.tokens() * (self.height() / SPAN),
            Int8Codes::Sixteen => factors,
        };
        [codes, scales, factors, end]
    }

    /// Where the largest magnitude of each warp's tokens lies: behind the ring.
    const fn most_at(self) -> u32 {
        if let Int8Form::Ring { .. } = self.form {
            // where the codes will lie once nobody needs them
            return 0;
        }
        let [_, _, size, depth] = self.ring();
        depth * size
    }

    /// The end of the ring and those magnitudes.
    const fn behind(self) -> u32 {
        self.most_at() + 4 * self.warps() * MMA_TOKENS * self.tiles()
    }

    /// Where a block's grid lies in shared memory: behind all that, or a lone row's codes.
    const fn grid_at(self, columns: u32, out: Int8Out) -> u32 {
        if let Int8Form::Lone { .. } = self.form {
            return self.row_at(columns)[1] + self.code_rows() * columns / 8;
        }
        let ([.., coded], behind) = (self.coded_at(columns), self.behind());
        match out {
            Int8Out::Activated if coded > behind => coded,
            _ => behind,
        }
    }

    /// Shared memory of a block, static and dynamic. Only a lone row's takes more for more `columns`.
    const fn shared(self, columns: u32, out: Int8Out) -> [u32; 2] {
        let walk = match self.form {
            Int8Form::Ring { .. } => return [0, ring::SHARED],
            Int8Form::Walk { tokens, .. } => walk::Walk::of(self.weights, columns, tokens),
            _ => None,
        };
        let bytes = match walk {
            Some(walk) => walk.shared(),
            None => self.grid_at(columns, out) + self.weights.grid()[1],
        };
        if bytes > SHARED {
            [0, bytes]
        } else {
            [bytes, 0]
        }
    }
}

/// Bytes of a row of codes of `columns`, a multiple of 128: a byte a column and an FP32 scale a block of 32.
#[must_use]
pub const fn int8_row_bytes(columns: usize) -> usize {
    columns + columns / 8
}

/// Tokens that a dense launch over `tokens` reads. Those behind the last may hold anything.
#[must_use]
pub const fn int8_dense_tokens(matrix: Int8Matrix, tokens: usize) -> usize {
    tokens.next_multiple_of(matrix.tokens() as usize)
}

/// The launch of a dense program over `rows` and `tokens`. `None` for a matrix of fewer than sixteen rows, or 128 where the
/// stages are boxes, for one whose activations do not fill a row of codes, or for lanes' weights that are not whole warps' rows.
#[must_use]
pub fn int8_dense_grid(
    matrix: Int8Matrix,
    out: Int8Out,
    [rows, tokens]: [u32; 2],
) -> Option<LaunchConfig> {
    let least = match matrix.form {
        Int8Form::Dense { .. } => ROWS,
        Int8Form::Boxes => SPAN,
        _ => return None,
    };
    if !out.holds(rows) {
        return None;
    }
    if matrix.weights == Int8Weights::Threads && !rows.is_multiple_of(ROWS) {
        return None;
    }
    let grid = [
        tokens.div_ceil(matrix.tokens()),
        rows.div_ceil(matrix.height()),
        1,
    ];
    (rows >= least && tokens > 0 && tokens <= i32::MAX as u32 && grid[1] <= MOST_BLOCKS).then_some(
        LaunchConfig {
            grid,
            block: [32, matrix.warps(), 1],
            dynamic_shared_bytes: matrix.shared(0, out)[1],
        },
    )
}

/// The program that a lone row's launch over matrices of `columns` and each of `rows` takes on a card: the faster one of
/// each encoding and size as the RTX 3090 ran them, and [`Int8Form::Lone`] on the others. Both leave the same bits.
#[must_use]
pub fn int8_lone_form(
    target: Target,
    weights: Int8Weights,
    columns: u32,
    rows: &[u32],
) -> Int8Form {
    let parts = rows.len() as u32;
    let stride = u64::from(weights.stride(columns).unwrap_or(0));
    let bytes = stride * rows.iter().copied().map(u64::from).sum::<u64>();
    let walks = match weights {
        Int8Weights::Q6K => true,
        Int8Weights::Q8_0 => columns >= 3072 && bytes < 5 << 20,
        _ => !weights.tabled() && bytes >= 16 << 20,
    };
    if target == Target::Sm86 && walks {
        Int8Form::Walk { parts, tokens: 1 }
    } else {
        Int8Form::Lone { parts }
    }
}

/// The program that a launch of two and more `tokens` over the same matrices takes on a card, where it is faster than the
/// matrices' tiles.
#[must_use]
pub fn int8_few_form(
    target: Target,
    weights: Int8Weights,
    columns: u32,
    rows: &[u32],
    tokens: u32,
) -> Option<Int8Form> {
    let parts = rows.len() as u32;
    let lone = int8_lone_form(target, weights, columns, rows);
    // a tile reads the matrix as often, its cores multiply more tokens in the same time, and the matrices behind one input
    // share its codes
    let most = match weights {
        Int8Weights::Q5K => 3,
        Int8Weights::Q6K | Int8Weights::Q8_0 | Int8Weights::Iq4Xs => 2,
        _ => 1,
    };
    (matches!(lone, Int8Form::Walk { .. }) && (2..=most).contains(&tokens))
        .then_some(Int8Form::Walk { parts, tokens })
}

/// The launch of a few rows over matrices of `columns` and each of `rows`, and the block that each matrix starts at.
/// `None` where a matrix has fewer than sixteen rows or the program takes another number of them.
#[must_use]
pub fn int8_lone_grid(
    matrix: Int8Matrix,
    columns: u32,
    rows: &[u32],
    units: u32,
) -> Option<(LaunchConfig, Vec<u32>, Option<u32>)> {
    let (parts, height, warps, turns) = match matrix.form {
        Int8Form::Lone { parts } => (parts, ROWS * WARPS, WARPS, None),
        Int8Form::Walk { parts, tokens } => {
            let walk = walk::Walk::of(matrix.weights, columns, tokens)?;
            let turns = walk.turns(rows, units);
            (parts, walk.side * turns, walk.warps(), Some(turns))
        }
        _ => return None,
    };
    let mut blocks = 0u32;
    let mut starts = Vec::with_capacity(rows.len());
    for &rows in rows {
        starts.push(blocks);
        blocks = blocks.checked_add(rows.div_ceil(height))?;
    }
    let holds = rows.len() == parts as usize && rows.iter().all(|&rows| rows >= ROWS);
    (holds && blocks <= i32::MAX as u32).then_some((
        LaunchConfig {
            grid: [blocks, 1, 1],
            block: [32, warps, 1],
            dynamic_shared_bytes: matrix.shared(columns, Int8Out::Plain)[1],
        },
        starts,
        turns,
    ))
}

/// Jobs of one matrix that share a tile of so many `tokens`. Only neighbours do.
fn tiles(jobs: &[(usize, usize)], tokens: usize) -> impl Iterator<Item = &[(usize, usize)]> {
    jobs.chunk_by(|a, b| a.0 == b.0)
        .flat_map(move |run| run.chunks(tokens))
}

/// The descriptor bytes that `jobs` of the program `read` take, each a matrix and an input row.
#[must_use]
pub fn int8_header(read: Int8Matrix, jobs: &[(usize, usize)]) -> usize {
    tiles(jobs, read.tokens() as usize).count() * read.header() as usize
}

/// Address every job of a prompt block. Job `i` multiplies its matrix by its input row into output line `i`. The bank
/// holds whole matrices of those that the program reads, `[columns, rows]` each, the input rows start `at` bytes behind the first
/// descriptor in the same view, and the lines are `out`'s. Every byte count must be exact. A refusal writes nothing.
#[must_use]
pub fn int8_descriptors(
    (read, [columns, rows]): (Int8Matrix, [u32; 2]),
    bank: u64,
    jobs: &[(usize, usize)],
    out: Int8Out,
    at: usize,
    [input_bytes, output_bytes]: [usize; 2],
    descriptors: &mut [u8],
) -> Option<LaunchConfig> {
    let stride = read.weights.stride(columns)?;
    let blocks = read.blocks([columns, rows])?;
    if !out.holds(rows) {
        return None;
    }
    let matrix = usize::try_from(u64::from(stride) * u64::from(rows)).ok()?;
    let bank = usize::try_from(bank).ok()?;
    let input = int8_row_bytes(columns as usize);
    let (tokens, own) = (read.tokens() as usize, read.header() as usize);
    let count = tiles(jobs, tokens).count();
    let header = count * own;
    let fits = |bytes: usize| u32::try_from(bytes).is_ok();
    if !(1..=MOST_BLOCKS as usize).contains(&count)
        || !bank.is_multiple_of(matrix)
        || !fits(bank)
        || !input_bytes.is_multiple_of(input)
        || at < header
        || !at.is_multiple_of(16)
        || !fits(at + input_bytes)
        || jobs.len() * out.line(Int8Codes::Eight, rows as usize) != output_bytes
        || !fits(output_bytes)
        || descriptors.len() != header
        || jobs
            .iter()
            .any(|&(id, row)| id >= bank / matrix || row >= input_bytes / input)
    {
        return None;
    }
    let [mut line, mut before] = [0, usize::MAX];
    for (slot, tile) in descriptors.chunks_exact_mut(own).zip(tiles(jobs, tokens)) {
        let known = std::mem::replace(&mut before, tile[0].0) == tile[0].0;
        let head = [matrix * tile[0].0, tile.len(), line, usize::from(known)];
        let inputs = (0..tokens).map(|token| at + tile[token.min(tile.len() - 1)].1 * input);
        for (to, word) in slot
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(head.into_iter().chain(inputs))
        {
            *to = (word as u32).to_le_bytes();
        }
        line += tile.len();
    }
    Some(LaunchConfig {
        grid: [blocks, count as u32, 1],
        block: [32, read.warps(), 1],
        dynamic_shared_bytes: read.shared(columns, out)[1],
    })
}

/// The launch of a bank's program over `tiles` whose descriptors the card writes. The bank holds matrices of
/// `[columns, rows]`.
#[must_use]
pub fn int8_picks_grid(
    matrix: Int8Matrix,
    [columns, rows]: [u32; 2],
    out: Int8Out,
    tiles: usize,
) -> Option<LaunchConfig> {
    matrix.weights.stride(columns)?;
    let blocks = matrix.blocks([columns, rows])?;
    (out.holds(rows) && (1..=MOST_BLOCKS as usize).contains(&tiles)).then_some(LaunchConfig {
        grid: [blocks, tiles as u32, 1],
        block: [32, matrix.warps(), 1],
        dynamic_shared_bytes: matrix.shared(columns, out)[1],
    })
}

/// Whether the device addresses of the weights, the input and the output are aligned for a program.
#[must_use]
pub fn int8_views(out: Int8Out, [weights, input, to]: [u64; 3]) -> bool {
    weights.is_multiple_of(16)
        && input.is_multiple_of(16)
        && to.is_multiple_of(match out {
            Int8Out::Plain => 4,
            Int8Out::Halves => 2,
            Int8Out::Activated => 16,
        })
}

/// A block of 32 columns as the `mma`s take it: the codes and the scales of rows `g` and `g + 8`. Under one pair of
/// scales the codes lie as a row of codes has them ([`int8_place`]). Under a pair for each sixteen columns the first two
/// words are the first sixteen columns' and each holds four neighbours.
struct Block {
    codes: [Reg; 4],
    scales: Vec<[Reg; 2]>,
    /// What both halves' scales are still multiples of: codes of sixteen bits join the halves' integers first.
    factor: Option<[Reg; 2]>,
    /// Where the block has a minimum: a word of ones, whose products are the sums of the activation codes, and what
    /// those count for, the minimum's negation in either row.
    least: Option<(Reg, [Reg; 2])>,
}

/// The lane's four neighbours of either half of a block as the two words of a row of codes.
fn woven(k: &mut KernelBuilder, [low, high]: [Reg; 2]) -> [Reg; 2] {
    [0x5140, 0x7362].map(|select: u32| {
        let word = k.reg(RegClass::B32);
        k.line(format!("prmt.b32 {word}, {low}, {high}, 0x{select:x};"));
        word
    })
}

/// The `prmt` sources of the MXFP4 codes doubled, their negations and the masks between them.
type Tables = ([Reg; 4], [Reg; 2]);

/// Where the code of a column lies in a row of codes. An `ldmatrix` hands a token's sixteen neighbouring bytes to four
/// lanes, a word each: columns `4 t` and `4 t + 1` of both halves of a block, or the two behind them. So 64 columns are
/// four such pieces, two a block.
#[must_use]
pub const fn int8_place(column: usize) -> usize {
    let (block, half, lane) = (column / 32 % 2, column / 16 % 2, column / 4 % 4);
    let piece = 2 * block + column / 2 % 2;
    column / 64 * 64 + 16 * piece + 4 * lane + 2 * (column % 2) + half
}

/// `int8_place` of a register, in another.
pub(super) fn place(k: &mut KernelBuilder, column: Reg) -> Reg {
    let [part, at] = [0; 2].map(|_| k.reg(RegClass::B32));
    k.line(format!("and.b32 {at}, {column}, 0xffffffc0;"));
    for (from, bits, by) in [(5, 1, 32), (4, 1, 1), (2, 2, 4), (1, 1, 16), (0, 1, 2)] {
        k.line(format!("bfe.u32 {part}, {column}, {from}, {bits};"));
        k.line(format!("mad.lo.u32 {at}, {part}, {by}, {at};"));
    }
    at
}

/// The scale of the columns whose largest magnitude is `most` and what their values are multiplied by for their codes.
fn block_scale(k: &mut KernelBuilder, codes: Int8Codes, most: Reg) -> [Reg; 2] {
    let [scale, by] = [0; 2].map(|_| k.reg(RegClass::F32));
    let p = k.reg(RegClass::Pred);
    let largest = codes.most();
    k.line(format!("div.rn.f32 {scale}, {most}, {largest};"));
    k.line(format!("div.rn.f32 {by}, {largest}, {most};"));
    k.line(format!("setp.lt.f32 {p}, {most}, 0f0d800000;"));
    for reg in [scale, by] {
        k.line(format!("@{p} mov.b32 {reg}, 0f00000000;"));
    }
    k.line(format!("setp.geu.f32 {p}, {most}, 0f7f800000;"));
    k.line(format!("@{p} mov.b32 {scale}, 0f7fc00000;"));
    [scale, by]
}

/// The code of `value` in the lowest byte of the answer, or its low half, and behind that its high one in the second.
fn code(k: &mut KernelBuilder, codes: Int8Codes, value: Reg, by: Reg) -> Vec<Reg> {
    let near = k.reg(RegClass::F32);
    let bits = k.reg(RegClass::B32);
    match codes {
        Int8Codes::Eight => {
            k.line(format!("fma.rn.f32 {near}, {value}, {by}, 0f4b400000;"));
            k.line(format!("mov.b32 {bits}, {near};"));
            vec![bits]
        }
        Int8Codes::Sixteen => {
            // the definition rounds the product before the integer
            k.line(format!("mul.rn.f32 {near}, {value}, {by};"));
            k.line(format!("add.rn.f32 {near}, {near}, 0f4b400000;"));
            k.line(format!("mov.b32 {bits}, {near};"));
            // the low byte is signed, so what it takes off is the high one's
            let high = k.reg(RegClass::B32);
            k.line(format!("add.u32 {high}, {bits}, 128;"));
            vec![bits, high]
        }
    }
}

/// Columns of one warp of [`int8_rows`].
pub(super) const CODED: u32 = 256;

/// The launch of [`int8_rows`] over `[columns, tokens]` FP32 values, whole warps of them.
#[must_use]
pub fn int8_rows_grid([columns, tokens]: [u32; 2]) -> Option<LaunchConfig> {
    (columns > 0 && columns.is_multiple_of(CODED) && (1..=MOST_BLOCKS).contains(&tokens)).then_some(
        LaunchConfig {
            grid: [columns.div_ceil(CODED * WARPS), tokens, 1],
            block: [32, WARPS, 1],
            dynamic_shared_bytes: 0,
        },
    )
}

/// Turn contiguous FP32 rows into rows of `codes`. A block that holds no finite magnitude raises its row's word of `raised`
/// and leaves nothing to trust. Bind `input` and `out`, a multiple of 16 bytes each, `raised`, then the columns of a row.
/// # Errors
/// Invalid PTX.
pub fn int8_rows(target: Target, codes: Int8Codes) -> Result<PtxKernel, EmitError> {
    let name = match codes {
        Int8Codes::Eight => "nano_int8_rows",
        Int8Codes::Sixteen => "nano_int16_rows",
    };
    let mut k = KernelBuilder::new(target, name)?;
    k.exact_block([32, WARPS, 1])?;
    for name in ["input", "out", "raised"] {
        k.param(name, ArgKind::Ptr)?;
    }
    k.param("columns", ArgKind::U32)?;
    let input = k.ld_param("input")?;
    let out = k.ld_param("out")?;
    let raised = k.ld_param("raised")?;
    let columns = k.ld_param("columns")?;
    let [lane, token, first, tmp] = [0; 4].map(|_| k.reg(RegClass::B32));
    let p = k.reg(RegClass::Pred);
    k.line(format!("mov.u32 {tmp}, %ctaid.x;"));
    k.line(format!("mov.u32 {first}, %tid.y;"));
    k.line(format!("mad.lo.u32 {first}, {tmp}, {WARPS}, {first};"));
    k.line(format!("mul.lo.u32 {first}, {first}, {CODED};"));
    k.line(format!("setp.ge.u32 {p}, {first}, {columns};"));
    k.line(format!("@{p} ret;"));
    k.line(format!("mov.u32 {lane}, %tid.x;"));
    k.line(format!("mov.u32 {token}, %ctaid.y;"));
    k.line(format!("mul.lo.u32 {tmp}, {columns}, 4;"));
    k.line(format!("mad.wide.u32 {input}, {token}, {tmp}, {input};"));
    k.line(format!("shr.u32 {tmp}, {columns}, 3;"));
    k.line(format!("add.u32 {tmp}, {tmp}, {columns};"));
    k.line(format!("mul.lo.u32 {tmp}, {tmp}, {};", codes.halves()));
    k.line(format!("mad.wide.u32 {out}, {token}, {tmp}, {out};"));
    let most = code_lane(&mut k, codes, [columns, first, lane], [input, out]);
    k.line(format!("setp.geu.f32 {p}, {most}, 0f7f800000;"));
    k.line(format!("mad.wide.u32 {raised}, {token}, 4, {raised};"));
    k.line(format!("mov.b32 {tmp}, 1;"));
    k.line(format!("@{p} st.global.b32 [{raised}], {tmp};"));
    k.line("ret;");
    k.finish()
}

/// Code a lane's columns of the FP32 row at `input` of so many `columns` into the row of codes at `out`: four of either
/// half of its block of 32 columns, eight blocks a warp from its `first` column on. The largest magnitude that shares the
/// block's scale, which is no number where one of those values is none.
pub(super) fn code_lane(
    k: &mut KernelBuilder,
    codes: Int8Codes,
    [columns, first, lane]: [Reg; 3],
    [input, out]: [Reg; 2],
) -> Reg {
    let [block, t, tmp] = [0; 3].map(|_| k.reg(RegClass::B32));
    let p = k.reg(RegClass::Pred);
    let [from, to, high, scales] = [0; 4].map(|_| k.reg(RegClass::B64));
    k.line(format!("shr.u32 {block}, {lane}, 2;"));
    k.line(format!("and.b32 {t}, {lane}, 3;"));
    k.line(format!("mad.lo.u32 {tmp}, {block}, 32, {first};"));
    k.line(format!("mad.lo.u32 {tmp}, {t}, 4, {tmp};"));
    k.line(format!("mad.wide.u32 {from}, {tmp}, 4, {input};"));
    k.line(format!("shr.u32 {tmp}, {columns}, 3;"));
    k.line(format!("add.u32 {tmp}, {tmp}, {columns};"));
    k.line(format!("mad.wide.u32 {high}, {tmp}, 1, {out};"));
    k.line(format!("mad.wide.u32 {scales}, {columns}, 1, {out};"));
    k.line(format!("shr.u32 {tmp}, {first}, 5;"));
    k.line(format!("add.u32 {tmp}, {tmp}, {block};"));
    k.line(format!("mad.wide.u32 {scales}, {tmp}, 4, {scales};"));
    k.line(format!("mad.lo.u32 {tmp}, {block}, 32, {first};"));
    k.line(format!("mad.lo.u32 {tmp}, {t}, 4, {tmp};"));
    let at = place(k, tmp);
    k.line(format!("mad.wide.u32 {to}, {at}, 1, {out};"));
    k.line(format!("mad.wide.u32 {high}, {at}, 1, {high};"));
    let read = [0, 64].map(|half| {
        let four = [0; 4].map(|_| k.reg(RegClass::F32));
        let [a, b, c, d] = four;
        k.line(format!(
            "ld.global.v4.f32 {{{a}, {b}, {c}, {d}}}, [{from}+{half}];"
        ));
        four
    });
    let ([most, scale], words) = lane_codes(k, codes, read);
    for (piece, halves) in words.into_iter().enumerate() {
        for (word, to) in halves.into_iter().zip([to, high]) {
            k.line(format!("st.global.b32 [{to}+{}], {word};", 16 * piece));
        }
    }
    k.line(format!("setp.eq.u32 {p}, {t}, 0;"));
    k.line(format!("@{p} st.global.f32 [{scales}], {scale};"));
    most
}

/// Code a lane's four columns of either half of a block, whose other columns the three lanes beside it have. The largest
/// magnitude of the block, or of [`Int8Codes::Eight`] that of its span, whose other blocks the twelve lanes beside those
/// have, and its scale. Then the lane's words of both its pieces of a row of codes ([`int8_place`]), the low bytes and the
/// high ones where there are any.
fn lane_codes(
    k: &mut KernelBuilder,
    codes: Int8Codes,
    read: [[Reg; 4]; 2],
) -> ([Reg; 2], [Vec<Reg>; 2]) {
    let [most, other] = [0; 2].map(|_| k.reg(RegClass::F32));
    k.line(format!("abs.f32 {most}, {};", read[0][0]));
    for value in read.iter().flatten().skip(1) {
        k.line(format!("abs.f32 {other}, {value};"));
        k.line(format!("max.NaN.f32 {most}, {most}, {other};"));
    }
    larger(
        k,
        most,
        match codes {
            Int8Codes::Eight => &[1, 2, 4, 8],
            Int8Codes::Sixteen => &[1, 2],
        },
    );
    let [scale, by] = block_scale(k, codes, most);
    let words = [0, 2].map(|i| {
        let four = [read[0][i], read[1][i], read[0][i + 1], read[1][i + 1]];
        let four = four.map(|value| code(k, codes, value, by));
        let word = |(half, pick): (usize, u32)| {
            let [first, last, word] = [0; 3].map(|_| k.reg(RegClass::B32));
            for (pair, two) in [(first, 0), (last, 2)] {
                let [a, b] = [&four[two], &four[two + 1]].map(|code| code[half]);
                k.line(format!("prmt.b32 {pair}, {a}, {b}, 0x{pick:x};"));
            }
            k.line(format!("prmt.b32 {word}, {first}, {last}, 0x5410;"));
            word
        };
        let halves = codes.halves() as usize;
        (0..).zip([0x40, 0x51]).take(halves).map(word).collect()
    });
    ([most, scale], words)
}

/// The largest magnitude of the values of a warp.
pub(super) fn largest(k: &mut KernelBuilder, value: Reg) -> Reg {
    let most = k.reg(RegClass::F32);
    k.line(format!("abs.f32 {most}, {value};"));
    larger(k, most, &[1, 2, 4, 8, 16]);
    most
}

/// Code the values of a warp, a block of 32 columns, into a row of [`Int8Codes::Eight`]. `most` is the largest magnitude of
/// the warp that is the lane's number, of four, among those of the block's span. `codes` is where the lane's column lies in
/// the row ([`place`]), `scales` where the scale of the block does, both so many bytes `ahead`. The lane that `leads` stores
/// the scale.
pub(super) fn code_block(
    k: &mut KernelBuilder,
    [value, most]: [Reg; 2],
    [codes, scales]: [Reg; 2],
    ahead: [usize; 2],
    leads: Reg,
) {
    larger(k, most, &[1, 2]);
    let [scale, by] = block_scale(k, Int8Codes::Eight, most);
    for bits in code(k, Int8Codes::Eight, value, by) {
        k.line(format!("st.global.b8 [{codes}+{}], {bits};", ahead[0]));
    }
    k.line(format!(
        "@{leads} st.global.f32 [{scales}+{}], {scale};",
        ahead[1]
    ));
}

/// Code the FP32 row at `input` of so many `columns` into the block's shared memory at `at`: its codes, a span's rows
/// behind each other as [`Tile::add`] reads them, and its scales. The next barrier makes them the block's.
fn code_row(
    k: &mut KernelBuilder,
    matrix: Int8Matrix,
    columns: u32,
    input: Reg,
    [lane, t, warp]: [Reg; 3],
) -> Result<(), EmitError> {
    let [codes_at, scales_at] = matrix.row_at(columns);
    let rows = matrix.code_rows();
    let [column, to, scales, tmp] = [0; 4].map(|_| k.reg(RegClass::B32));
    let from = k.reg(RegClass::B64);
    k.line(format!("shr.u32 {tmp}, {lane}, 2;"));
    k.line(format!("mul.lo.u32 {column}, {tmp}, 32;"));
    k.line(format!("mad.lo.u32 {column}, {warp}, {CODED}, {column};"));
    // four scales a span, the spans as far apart as `Tile::add` has them
    k.line(format!("shr.u32 {scales}, {column}, 7;"));
    k.line(format!("mul.lo.u32 {scales}, {scales}, {};", rows * 16));
    k.line(format!("and.b32 {tmp}, {tmp}, 3;"));
    k.line(format!("mad.lo.u32 {scales}, {tmp}, 4, {scales};"));
    k.line(format!("mov.u32 {tmp}, smem;"));
    k.line(format!("add.u32 {scales}, {scales}, {tmp};"));
    k.line(format!("add.u32 {scales}, {scales}, {scales_at};"));
    k.line(format!("mad.lo.u32 {column}, {t}, 4, {column};"));
    k.line(format!("mad.wide.u32 {from}, {column}, 4, {input};"));
    let place = place(k, column);
    k.line(format!("and.b32 {to}, {place}, 0xffffff80;"));
    k.line(format!("mad.lo.u32 {to}, {to}, {}, {place};", rows - 1));
    k.line(format!("add.u32 {to}, {to}, {tmp};"));
    k.line(format!("add.u32 {to}, {to}, {codes_at};"));
    // every load leaves before the first code waits for one
    let turn = CODED * WARPS;
    let turns: Vec<_> = (0..columns.div_ceil(turn))
        .map(|i| {
            let own = (columns < (i + 1) * turn).then(|| {
                let own = k.reg(RegClass::Pred);
                k.line(format!(
                    "setp.lt.u32 {own}, {column}, {};",
                    columns - i * turn
                ));
                own
            });
            let guard = own.map_or(String::new(), |own| format!("@{own} "));
            let read = [0, 1].map(|half| {
                let four = [0; 4].map(|_| k.reg(RegClass::F32));
                let [a, b, c, d] = four;
                let at = 4 * i * turn + 64 * half;
                k.line(format!(
                    "{guard}ld.global.v4.f32 {{{a}, {b}, {c}, {d}}}, [{from}+{at}];"
                ));
                four
            });
            (i, own, read)
        })
        .collect();
    for (i, own, read) in turns {
        let skip = format!("coded_{i}");
        if let Some(own) = own {
            k.line(format!("@!{own} bra {skip};"));
        }
        let ([_, scale], words) = lane_codes(k, matrix.codes, read);
        for (piece, halves) in (0..).zip(words) {
            for (row, word) in (0..).zip(halves) {
                // the pieces of a span's row lie at the exclusive or of their place and the row's
                let at = i * turn * rows + row * SPAN + 16 * (piece ^ row);
                k.line(format!("st.shared.b32 [{to}+{at}], {word};"));
            }
        }
        let first = k.reg(RegClass::Pred);
        k.line(format!("setp.eq.u32 {first}, {t}, 0;"));
        let at = i * turn / SPAN * rows * 16;
        k.line(format!("@{first} st.shared.f32 [{scales}+{at}], {scale};"));
        if own.is_some() {
            k.label(&skip)?;
        }
    }
    Ok(())
}

/// Replace `most` by the largest among the lanes that differ in the bits `steps`. A NaN stays.
fn larger(k: &mut KernelBuilder, most: Reg, steps: &[u32]) {
    let [bits, theirs] = [0; 2].map(|_| k.reg(RegClass::B32));
    let other = k.reg(RegClass::F32);
    for step in steps {
        k.line(format!("mov.b32 {bits}, {most};"));
        k.line(format!(
            "shfl.sync.bfly.b32 {theirs}, {bits}, {step}, 0x1f, 0xffffffff;"
        ));
        k.line(format!("mov.b32 {other}, {theirs};"));
        k.line(format!("max.NaN.f32 {most}, {most}, {other};"));
    }
}

/// What a lane works out from its place: the lane, its row `g` of eight, its columns `t` of four, the matrix's rows, the
/// warp's own first row and the first that it reads.
#[derive(Clone, Copy)]
struct Lane {
    lane: Reg,
    g: Reg,
    t: Reg,
    rows: Reg,
    own: Reg,
    first: Reg,
}

impl Lane {
    /// The place of a lane whose block is the `block`th of a matrix of `rows`, each `warps` warps' rows behind the one before.
    fn of(k: &mut KernelBuilder, [rows, block]: [Reg; 2], warps: u32) -> Self {
        let [lane, g, t, warp, own, first] = [0; 6].map(|_| k.reg(RegClass::B32));
        k.line(format!("mov.u32 {lane}, %tid.x;"));
        k.line(format!("shr.u32 {g}, {lane}, 2;"));
        k.line(format!("and.b32 {t}, {lane}, 3;"));
        k.line(format!("mov.u32 {warp}, %tid.y;"));
        k.line(format!("mad.lo.u32 {own}, {block}, {warps}, {warp};"));
        k.line(format!("mul.lo.u32 {own}, {own}, {ROWS};"));
        k.line(format!("sub.u32 {first}, {rows}, {ROWS};"));
        k.line(format!("min.u32 {first}, {first}, {own};"));
        Self {
            lane,
            g,
            t,
            rows,
            own,
            first,
        }
    }

    /// The place in a launch over one matrix, or over matrices of one shape.
    fn read(k: &mut KernelBuilder, form: Int8Form, warps: u32) -> Result<Self, EmitError> {
        let axis = match form {
            Int8Form::Dense { .. } | Int8Form::Boxes => "y",
            Int8Form::Routed { .. }
            | Int8Form::Ring { .. }
            | Int8Form::Lone { .. }
            | Int8Form::Walk { .. } => "x",
        };
        let rows = k.ld_param("rows")?;
        let block = k.reg(RegClass::B32);
        k.line(format!("mov.u32 {block}, %ctaid.{axis};"));
        Ok(Self::of(k, [rows, block], warps))
    }
}

/// Which matrix of a lone row's launch the block has: its weights and its output take the place of the first one's, and
/// the answer is its rows and the block's place in it.
fn member(k: &mut KernelBuilder, parts: u32, views: [Reg; 2]) -> Result<[Reg; 2], EmitError> {
    let rows = k.ld_param("rows")?;
    let [launch, block] = [0; 2].map(|_| k.reg(RegClass::B32));
    k.line(format!("mov.u32 {launch}, %ctaid.x;"));
    k.line(format!("mov.u32 {block}, {launch};"));
    let own = k.reg(RegClass::Pred);
    for part in 1..parts {
        let first = k.ld_param(&format!("first{part}"))?;
        k.line(format!("setp.ge.u32 {own}, {launch}, {first};"));
        k.line(format!("@{own} sub.u32 {block}, {launch}, {first};"));
        let of = k.ld_param(&format!("rows{part}"))?;
        k.line(format!("@{own} mov.u32 {rows}, {of};"));
        for (view, name) in views.into_iter().zip(["weights", "out"]) {
            let of = k.ld_param(&format!("{name}{part}"))?;
            k.line(format!("@{own} mov.b64 {view}, {of};"));
        }
    }
    Ok([rows, block])
}

/// How many tokens a dense block of `wide` has from its own first one on, and that one.
fn dense_tokens(k: &mut KernelBuilder, wide: u32) -> Result<[Reg; 2], EmitError> {
    let all = k.ld_param("tokens")?;
    let [tokens, line] = [0; 2].map(|_| k.reg(RegClass::B32));
    k.line(format!("mov.u32 {line}, %ctaid.x;"));
    k.line(format!("mul.lo.u32 {line}, {line}, {wide};"));
    k.line(format!("sub.u32 {tokens}, {all}, {line};"));
    Ok([tokens, line])
}

/// The largest magnitudes of a block's activated sums of [`Int8Codes::Sixteen`], as its lanes have them behind their barrier.
struct Magnitudes {
    /// Where the lane reads the neighbour's.
    theirs: Reg,
    /// Its own warp's, of each fragment and each of the lane's tokens in it.
    most: Vec<Vec<Reg>>,
}

impl Magnitudes {
    /// The [`block_scale`] of the rows that share it, for each of the lane's tokens in fragment `j`. A fragment's are worked
    /// out where its sums are stored, so that the lane holds no other's.
    fn scales(&self, k: &mut KernelBuilder, j: usize) -> Vec<[Reg; 2]> {
        let scale = |(token, &most): (u32, &Reg)| {
            let other = k.reg(RegClass::F32);
            let at = 4 * (MMA_TOKENS * j as u32 + token);
            k.line(format!("ld.shared.f32 {other}, [{}+{at}];", self.theirs));
            k.line(format!("max.NaN.f32 {other}, {most}, {other};"));
            block_scale(k, Int8Codes::Sixteen, other)
        };
        (0..).zip(&self.most[j]).map(scale).collect()
    }
}

/// What the four addends of the products of a row of a span's `blocks` count for.
fn addends(k: &mut KernelBuilder, blocks: &[Block; 4]) -> [Reg; 2] {
    [0, 1].map(|half| {
        let all = k.reg(RegClass::F32);
        let [a, b, c, d] = blocks.each_ref().map(|block| block.scales[0][half]);
        k.line(format!("add.rn.f32 {all}, {a}, {b};"));
        for scale in [c, d] {
            k.line(format!("add.rn.f32 {all}, {all}, {scale};"));
        }
        all
    })
}

/// Add the four `blocks` of a span to the sums of eight tokens: their integers under the weights' scales first and that sum
/// under each token's one. The lane's rows of the tokens' codes lie `at` bytes behind `x`, one for each pair of blocks, and the
/// scales of its two tokens so many bytes behind `steps`.
fn span_sum(
    k: &mut KernelBuilder,
    (blocks, addends): (&[Block; 4], [Reg; 2]),
    (x, at): ([Reg; 2], u32),
    (steps, behind): (Reg, [u32; 2]),
    bits: [Reg; 4],
    totals: &[Reg],
) -> Result<(), EmitError> {
    let by = behind.map(|behind| {
        let by = k.reg(RegClass::F32);
        k.line(format!("ld.shared.f32 {by}, [{steps}+{behind}];"));
        by
    });
    let sums = [0; 4].map(|_| k.reg(RegClass::F32));
    for (pair, from) in x.into_iter().enumerate() {
        let codes = [0; 4].map(|_| k.reg(RegClass::B32));
        let [a, b, c, d] = codes;
        k.line(format!(
            "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{{a}, {b}, {c}, {d}}}, [{from}+{at}];"
        ));
        for (half, codes) in [[a, b], [c, d]].into_iter().enumerate() {
            let block = &blocks[2 * pair + half];
            let dots = [0; 4].map(|_| k.reg(RegClass::B32));
            k.mma_s8_m16n8k32_to(dots, block.codes, codes, bits)?;
            for (i, (dot, sum)) in dots.into_iter().zip(sums).enumerate() {
                let (value, by) = (k.reg(RegClass::F32), block.scales[0][i / 2]);
                k.line(format!("mov.b32 {value}, {dot};"));
                k.line(if pair + half == 0 {
                    format!("mul.rn.f32 {sum}, {value}, {by};")
                } else {
                    format!("fma.rn.f32 {sum}, {value}, {by}, {sum};")
                });
            }
        }
    }
    for (i, (sum, total)) in sums.into_iter().zip(totals).enumerate() {
        let (all, by) = (addends[i / 2], by[i % 2]);
        k.line(format!("fma.rn.f32 {sum}, {all}, 0fcb400000, {sum};"));
        k.line(format!("fma.rn.f32 {total}, {sum}, {by}, {total};"));
    }
    Ok(())
}

/// How many tokens a routed tile has, and the first line of its output.
fn routed_tokens(k: &mut KernelBuilder, header: u32) -> Result<[Reg; 2], EmitError> {
    let at = k.ld_param("input")?;
    let tile = k.reg(RegClass::B32);
    let words = [0; 2].map(|_| k.reg(RegClass::B32));
    k.line(format!("mov.u32 {tile}, %ctaid.y;"));
    k.line(format!("mad.wide.u32 {at}, {tile}, {header}, {at};"));
    for (word, behind) in words.into_iter().zip([4, 8]) {
        k.line(format!("ld.global.u32 {word}, [{at}+{behind}];"));
    }
    Ok(words)
}

/// Activate the sums of codes of [`Int8Codes::Sixteen`] in place and find their largest magnitudes: the 32 that the lane's
/// warp and its neighbour hold share a scale.
fn coded(k: &mut KernelBuilder, sums: &[Vec<Reg>], [g, t]: [Reg; 2], room: u32) -> Magnitudes {
    let base = k.reg(RegClass::B32);
    let [own, theirs, tmp] = [0; 3].map(|_| k.reg(RegClass::B32));
    let p = k.reg(RegClass::Pred);
    let line = 4 * MMA_TOKENS * sums.len() as u32;
    k.line(format!("mov.u32 {base}, smem;"));
    k.line(format!("add.u32 {base}, {base}, {room};"));
    k.line(format!("mad.lo.u32 {base}, {t}, 8, {base};"));
    k.line(format!("mov.u32 {tmp}, %tid.y;"));
    k.line(format!("mad.lo.u32 {own}, {tmp}, {line}, {base};"));
    k.line(format!("xor.b32 {tmp}, {tmp}, 1;"));
    k.line(format!("mad.lo.u32 {theirs}, {tmp}, {line}, {base};"));
    k.line(format!("setp.eq.u32 {p}, {g}, 0;"));
    let most: Vec<Vec<Reg>> = (0..)
        .zip(sums)
        .map(|(j, sums)| {
            for &sum in sums {
                super::super::nano_prefill::activated(k, sum);
            }
            let [first, last] = halves(sums);
            let mut most = Vec::new();
            for (token, (first, last)) in (0..).zip(first.iter().zip(last)) {
                let larger_one = k.reg(RegClass::F32);
                k.line(format!("max.NaN.f32 {larger_one}, {first}, {last};"));
                larger(k, larger_one, &[4, 8, 16]);
                let at = 4 * (MMA_TOKENS * j + token);
                k.line(format!("@{p} st.shared.f32 [{own}+{at}], {larger_one};"));
                most.push(larger_one);
            }
            most
        })
        .collect();
    k.line("bar.sync 0;");
    Magnitudes { theirs, most }
}

/// What a lane has of its row `g` and of its row `g + 8`.
fn halves<T>(both: &[T]) -> [&[T]; 2] {
    let (first, last) = both.split_at(both.len() / 2);
    [first, last]
}

/// Block `b` of a `Q8_0` stage out of shared memory, or of an MXFP4 one with its `tables`: `row` is where the part of the
/// lane's row `g` starts, `own` the lane's words of it, and row `g + 8` lies `down` bytes behind.
fn whole_words(
    k: &mut KernelBuilder,
    tables: Option<Tables>,
    [row, own]: [Reg; 2],
    down: u32,
    b: u32,
) -> Block {
    let at = b * if tables.is_some() { 17 } else { 34 };
    let read = |k: &mut KernelBuilder, at: u32| {
        let word = k.reg(RegClass::B32);
        k.line(format!("ld.shared.b32 {word}, [{own}+{at}];"));
        word
    };
    let [first, last] = [0, down].map(|down| match tables {
        None => {
            // the codes lie two bytes behind a word in every other block
            let odd = at % 4;
            let words = [0, 4, 16, 20]
                .map(|i| (odd == 0 || i % 8 == 0).then(|| read(k, down + at + odd + i)));
            let [low, high] = [words[0], words[2]].map(Option::unwrap);
            let behind = [words[1].unwrap_or(low), words[3].unwrap_or(high)];
            [(0x7362, [low, high]), (0x5140, behind)].map(|(select, [low, high])| {
                let select = if odd == 0 { select } else { select ^ 0x2222 };
                let codes = k.reg(RegClass::B32);
                k.line(format!("prmt.b32 {codes}, {low}, {high}, 0x{select:x};"));
                codes
            })
        }
        Some((tables, masks)) => {
            // a block's codes begin a byte behind its scale, at byte `b + 1` of a word but the last block's
            let word = down + (at + 1) / 4 * 4;
            let codes = if b == 3 {
                read(k, word)
            } else {
                let [low, high] = [word, word + 4].map(|at| read(k, at));
                let codes = k.reg(RegClass::B32);
                k.line(format!(
                    "shf.r.wrap.b32 {codes}, {low}, {high}, {};",
                    8 * (b + 1)
                ));
                codes
            };
            let (low, high) = decode_paired(k, codes, &tables, masks);
            [low, high]
        }
    });
    let scales = [0, down].map(|down| match tables {
        None => {
            let half = k.reg(RegClass::B16);
            let scale = k.reg(RegClass::F32);
            k.line(format!("ld.shared.b16 {half}, [{row}+{}];", down + at));
            k.line(format!("cvt.f32.f16 {scale}, {half};"));
            scale
        }
        Some(_) => {
            let byte = k.reg(RegClass::B32);
            k.line(format!("ld.shared.u8 {byte}, [{row}+{}];", down + at));
            let scale = scale_factor(k, byte);
            k.line(format!("mul.rn.f32 {scale}, {scale}, 0f3f000000;"));
            scale
        }
    });
    Block {
        codes: [first[0], last[0], first[1], last[1]],
        scales: vec![scales],
        factor: None,
        least: None,
    }
}

/// Copies of sixteen bytes that a lane queues for every stage.
struct Copy {
    /// The first byte's address, 16 bytes aligned but for the weights', which is rounded down.
    from: Reg,
    /// Its place in the stage's shared memory.
    to: Reg,
    /// Whether the lane copies at all, where some do not.
    asks: Option<Reg>,
    /// For a piece that some stages do not reach: how many bytes behind a piece's start the others begin at least, less
    /// one, and which lanes copy an earlier piece, where some do. It may lie behind the matrix.
    spare: Option<(u32, Option<Reg>)>,
    /// How far each copy lies behind the first, there and here.
    behind: Vec<[u32; 2]>,
    /// Bytes from one stage to the next, behind a unit's first stage and behind its second.
    step: [u32; 2],
    /// Bytes from behind the last stage to the first one of the next block of rows.
    back: i64,
    /// How far behind a copy the bytes lie that the lane asks the second cache for beside it, in a program that does.
    ahead: Option<u32>,
}

/// The predicate that something waits for, or none.
#[derive(Clone, Copy)]
struct Guard(Option<Reg>);

/// Which lanes ask the second cache for a routed matrix ahead of its copies: those of the first tile that reads it, since the
/// tiles behind it find its lines there, and of a row's last sector the even ones.
struct Asks {
    first: Reg,
    even: Option<Reg>,
}

/// Whether both hold, where there are both.
fn both(k: &mut KernelBuilder, a: Option<Reg>, b: Option<Reg>) -> Option<Reg> {
    let (Some(a), Some(b)) = (a, b) else {
        return a.or(b);
    };
    let both = k.reg(RegClass::Pred);
    k.line(format!("and.pred {both}, {a}, {b};"));
    Some(both)
}

/// Integer sums of the lane's two rows over its two rows of codes, and what each row's count for.
type Dots = ([Reg; 4], [Reg; 2]);

/// The integer sums of a block.
struct Product {
    /// Those of the whole block under its scales, or of each half under its own.
    dots: Vec<Dots>,
    /// The sums of a token's codes under the negated minimums.
    ones: Option<Dots>,
    /// The block's `factor`.
    factor: Option<[Reg; 2]>,
}

/// A token fragment, the scales of the lane's tokens in two blocks, and those blocks' products.
type Products = (usize, Vec<[Reg; 2]>, Vec<Product>);

/// The integer that the addend of an `mma` has turned into a float's bits.
fn number(k: &mut KernelBuilder, dot: Reg) -> Reg {
    let value = k.reg(RegClass::F32);
    k.line(format!("mov.b32 {value}, {dot};"));
    k.line(format!("sub.rn.f32 {value}, {value}, 0f4b400000;"));
    value
}

/// Add a block's products with codes of eight bits, whose two tokens have the scales `steps`.
fn bytes_sum(k: &mut KernelBuilder, product: &Product, steps: &[Reg], sums: &[Reg]) {
    for (dot, by) in &product.dots {
        for (i, (&dot, sum)) in dot.iter().zip(sums).enumerate() {
            let scale = k.reg(RegClass::F32);
            let value = number(k, dot);
            k.line(format!(
                "mul.rn.f32 {scale}, {}, {};",
                by[i / 2],
                steps[i % 2]
            ));
            k.line(format!("fma.rn.f32 {sum}, {value}, {scale}, {sum};"));
        }
    }
    // either row has the same sums of codes
    if let Some((dot, by)) = &product.ones {
        for (token, step) in steps.iter().enumerate() {
            let value = number(k, dot[token]);
            k.line(format!("mul.rn.f32 {value}, {value}, {step};"));
            for (by, sums) in by.iter().zip(halves(sums)) {
                let sum = sums[token];
                k.line(format!("fma.rn.f32 {sum}, {value}, {by}, {sum};"));
            }
        }
    }
}

/// `256 high + low` of two sums that are the bits of an FP32 number `3 * 2^22` past the integer, as [`number`] takes them:
/// the first operation answers `256 high - 3 * 2^22`, a multiple of 256 below `2^32`, with no rounding, and the second
/// rounds once.
fn joined(k: &mut KernelBuilder, [low, high]: [Reg; 2]) -> Reg {
    let [value, small] = [0; 2].map(|_| k.reg(RegClass::F32));
    k.line(format!("mov.b32 {value}, {high};"));
    k.line(format!("mov.b32 {small}, {low};"));
    // -257 * 3 * 2^22
    k.line(format!(
        "fma.rn.f32 {value}, {value}, 0f43800000, 0fcf40c000;"
    ));
    k.line(format!("add.rn.f32 {value}, {value}, {small};"));
    value
}

/// Add a block's products with codes of sixteen bits, whose token has the scale `step`. Each half of the codes has an
/// integer that is exact in FP32, so the two join with the one rounding of the definition.
fn halves_sum(k: &mut KernelBuilder, product: &Product, step: Reg, sums: &[Reg]) {
    let ones = product
        .ones
        .as_ref()
        .map(|&(dot, least)| (joined(k, [dot[0], dot[1]]), least));
    for (row, sum) in sums.iter().enumerate() {
        let own = |&(dot, by): &Dots, half: usize| (dot[2 * row + half], by[row]);
        let value = match (&product.dots[..], product.factor) {
            ([first, last], Some(_)) => {
                // the integer scales of either sixteen columns
                let [low, high] = [0, 1].map(|half| {
                    let [(a, g), (b, h)] = [own(first, half), own(last, half)];
                    let [a, b] = [a, b].map(|dot| number(k, dot));
                    k.line(format!("mul.rn.f32 {a}, {a}, {g};"));
                    k.line(format!("fma.rn.f32 {a}, {b}, {h}, {a};"));
                    a
                });
                k.line(format!("fma.rn.f32 {low}, {high}, 0f43800000, {low};"));
                low
            }
            (dots, _) => joined(k, [0, 1].map(|half| own(&dots[0], half).0)),
        };
        let scale = product.factor.unwrap_or(product.dots[0].1)[row];
        let Some((count, least)) = &ones else {
            k.line(format!("mul.rn.f32 {value}, {value}, {step};"));
            k.line(format!("fma.rn.f32 {sum}, {value}, {scale}, {sum};"));
            continue;
        };
        k.line(format!("mul.rn.f32 {value}, {value}, {scale};"));
        k.line(format!(
            "fma.rn.f32 {value}, {count}, {}, {value};",
            least[row]
        ));
        k.line(format!("fma.rn.f32 {sum}, {value}, {step}, {sum};"));
    }
}

/// The part of a stage that one field of the lane's row `g` takes: its place behind a 16-byte piece's start, that start
/// in shared memory, and the bytes to the next stage's.
struct Part {
    offset: Reg,
    slot: Reg,
    step: [u32; 2],
}

/// How the lanes turn a stage's bytes into blocks.
enum Reader {
    Words(Option<Tables>),
    Six,
    Nibbles,
    Grids(Grids),
    Columns(columns::TurnedReader),
    Tiles(tiles::TileReader),
    Spans(spans::SpanReader),
    Threads(threads::ThreadReader),
}

/// What a lane keeps of the stage that it multiplies.
enum Held {
    Six(six::Held),
    Nibbles(nibbles::Held),
}

/// The lanes of a block and where they read a stage, behind its shared memory.
struct Tile {
    matrix: Int8Matrix,
    reader: Reader,
    copies: Vec<Copy>,
    parts: Vec<Part>,
    /// Whether the next stage to copy and the next to multiply are the second of a unit, one or zero, where a unit is two.
    odd: Option<[Reg; 2]>,
    /// A token row of the first pair of a span's blocks and of the second, and the scales of token `2 t`.
    codes: [Reg; 2],
    scales: Reg,
    t: Reg,
    /// Each fragment's running sums: row `g` of the lane's tokens, two of them or one, then row `g + 8`.
    sums: Vec<Vec<Reg>>,
    /// Where the lane asks the second cache for the next burst of a routed matrix, and whether it does.
    far: Option<(Reg, Asks)>,
    /// Bytes from the end of a row to its place in the next block of rows.
    down: i64,
    /// Where a lone row's stage begins behind the first in its codes and in its scales.
    along: Option<[Reg; 2]>,
    /// Which cache the copies into shared memory pass through.
    cache: &'static str,
    /// What the branches of [`Tile::part`] ask, in a block of eight warps.
    never: Option<Never>,
    lane: Reg,
    /// The stages of a block whose last one has fewer blocks of rows than the others.
    stages: Option<Reg>,
}

/// A word that is zero in every launch, the predicate over it and how many branches have asked.
struct Never {
    zero: Reg,
    holds: Reg,
    asked: Cell<u32>,
}

impl Tile {
    /// End a part of a wide block with a branch that no launch takes, each on a question of its own. The assembler overlaps
    /// the products between two branches only. Over a whole stage it takes more registers for that than there are and spills.
    fn part(&self, k: &mut KernelBuilder) {
        if let Some(Never { zero, holds, asked }) = &self.never {
            asked.set(asked.get() + 1);
            k.line(format!("setp.eq.u32 {holds}, {zero}, {};", asked.get()));
            k.line(format!("@{holds} bra never;"));
        }
    }

    /// The same where `done` products of a stage end one, a tile of `each` at a time.
    fn part_behind(&self, k: &mut KernelBuilder, done: usize, each: usize) {
        let most = PART[usize::from(self.matrix.tiles() > 16)];
        if done > 0 && done % most < each {
            self.part(k);
        }
    }

    /// Queue the next stage into the shared memory at `buffer`, where `guard` holds. Where `later` does, the stage that the
    /// weights' copies name behind it goes to the second cache.
    fn ask(&self, k: &mut KernelBuilder, guard: Option<Reg>, later: Option<Guard>, buffer: Reg) {
        for copy in &self.copies {
            let reached = copy.spare.map(|(least, earlier)| {
                let skew = k.reg(RegClass::B32);
                let reached = k.reg(RegClass::Pred);
                k.line(format!("cvt.u32.u64 {skew}, {};", copy.from));
                k.line(format!("and.b32 {skew}, {skew}, 15;"));
                k.line(match earlier {
                    Some(earlier) => {
                        format!("setp.gt.or.u32 {reached}, {skew}, {least}, {earlier};")
                    }
                    None => format!("setp.gt.u32 {reached}, {skew}, {least};"),
                });
                reached
            });
            let asks = both(k, guard, copy.asks);
            let asks = both(k, asks, reached);
            let asks = asks.map_or(String::new(), |asks| format!("@{asks} "));
            let to = k.reg(RegClass::B32);
            k.line(format!("add.u32 {to}, {buffer}, {};", copy.to));
            let from = if copy.step.iter().all(|step| step.is_multiple_of(16)) {
                copy.from
            } else {
                let from = k.reg(RegClass::B64);
                k.line(format!("and.b64 {from}, {}, -16;", copy.from));
                from
            };
            for [there, here] in &copy.behind {
                k.line(format!(
                    "{asks}cp.async.{}.shared.global [{to}+{here}], [{from}+{there}], 16;",
                    self.cache
                ));
            }
            if let (Some(ahead), Some(later)) = (copy.ahead, later) {
                let asks = both(k, later.0, copy.asks);
                let asks = asks.map_or(String::new(), |asks| format!("@{asks} "));
                for [there, _] in &copy.behind {
                    k.line(format!(
                        "{asks}prefetch.global.L2 [{from}+{}];",
                        there + ahead
                    ));
                }
            }
            let [first, second] = copy.step;
            if let Some([odd, _]) = self.odd.filter(|_| first != second) {
                let more = second - first;
                k.line(format!("mad.wide.u32 {0}, {odd}, {more}, {0};", copy.from));
            }
            if first > 0 {
                k.line(format!("add.u64 {0}, {0}, {first};", copy.from));
            }
        }
        if let Some([odd, _]) = self.odd {
            k.line(format!("xor.b32 {odd}, {odd}, 1;"));
        }
        k.line("cp.async.commit_group;");
    }

    /// Add two blocks' products to the sums, in the order of the columns.
    fn sum(&self, k: &mut KernelBuilder, products: Option<Products>) {
        let Some((j, steps, products)) = products else {
            return;
        };
        for (block, product) in products.into_iter().enumerate() {
            let steps: Vec<_> = steps.iter().map(|step| step[block]).collect();
            match self.matrix.codes {
                Int8Codes::Eight => bytes_sum(k, &product, &steps, &self.sums[j]),
                Int8Codes::Sixteen => halves_sum(k, &product, steps[0], &self.sums[j]),
            }
        }
    }

    /// Add the stage at `buffer` to the sums of the first `wide` token fragments.
    fn add(
        &self,
        k: &mut KernelBuilder,
        buffer: Reg,
        bits: [Reg; 4],
        wide: usize,
    ) -> Result<(), EmitError> {
        let rows: Vec<Reg> = self.parts.iter().map(|_| k.reg(RegClass::B32)).collect();
        let [own, steps] = [0; 2].map(|_| k.reg(RegClass::B32));
        let x = [0; 2].map(|_| k.reg(RegClass::B32));
        for (row, part) in rows.iter().zip(&self.parts) {
            k.line(format!("and.b32 {row}, {}, 15;", part.offset));
            k.line(format!("add.u32 {row}, {row}, {};", part.slot));
            k.line(format!("add.u32 {row}, {row}, {buffer};"));
        }
        if let Reader::Words(_) = self.reader {
            k.line(format!("mad.lo.u32 {own}, {}, 4, {};", self.t, rows[0]));
        }
        if let Reader::Columns(columns) = &self.reader {
            columns.turn(k, buffer);
            k.line("bar.warp.sync 0xffffffff;");
        }
        let [codes_at, scales_at] = self.along.unwrap_or([buffer; 2]);
        for (to, base, at) in [
            (x[0], codes_at, self.codes[0]),
            (x[1], codes_at, self.codes[1]),
            (steps, scales_at, self.scales),
        ] {
            k.line(format!("add.u32 {to}, {base}, {at};"));
        }
        let weights = self.matrix.weights;
        let down = 8 * weights.pitch();
        let held = match (&self.reader, self.odd) {
            (Reader::Six, Some([_, odd])) => {
                Some(Held::Six(six::read(k, &rows, [self.t, odd], down)))
            }
            (Reader::Nibbles, Some([_, odd])) => {
                let held = nibbles::read(k, weights, &rows, [self.t, odd], down);
                Some(Held::Nibbles(held))
            }
            _ => None,
        };
        // the bytes of a span of the tile's rows of codes
        let span = self.matrix.code_rows() * SPAN;
        let fenced = !matches!(
            (self.matrix.form, self.matrix.codes),
            (Int8Form::Routed { .. }, Int8Codes::Sixteen)
        );
        let pairs = if let (Reader::Spans(own), Some([_, odd])) = (&self.reader, self.odd) {
            let read = own.read(k, [buffer, rows[1], odd], weights.pitch());
            self.add_whole_span(k, read, (x, steps), bits, wide)?;
            0
        } else if self.matrix.joins() {
            let blocks = [0, 1, 2, 3].map(|b| match &self.reader {
                Reader::Words(tables) => Ok(whole_words(k, *tables, [rows[0], own], down, b)),
                Reader::Columns(columns) => Ok(columns.block(k, buffer, b)),
                Reader::Tiles(tiles) => Ok(tiles.block(k, buffer, b)),
                Reader::Threads(threads) => Ok(threads.block(k, b)),
                _ => Err(EmitError::BadOperand(
                    "a span of blocks under several scales",
                )),
            });
            let [a, b, c, d] = blocks;
            self.add_span(k, [a?, b?, c?, d?], (x, steps), bits, wide)?;
            0
        } else {
            weights.stage() / 64
        };
        // each item's products are issued before the sums of the one ahead of it, so both units have work
        let mut ahead: Option<Products> = None;
        for pair in 0..pairs {
            let blocks = match (&self.reader, &held) {
                (Reader::Words(tables), _) => {
                    [0, 1].map(|b| whole_words(k, *tables, [rows[0], own], down, 2 * pair + b))
                }
                (Reader::Grids(grids), _) => {
                    grids.blocks(k, self.matrix, (rows[0], down), self.t, pair)
                }
                (_, Some(Held::Six(held))) => six::blocks(k, self.matrix.codes, held, (down, pair)),
                (_, Some(Held::Nibbles(held))) => nibbles::blocks(k, weights, held, pair),
                (_, None) => {
                    return Err(EmitError::BadOperand("a whole unit read as two halves"));
                }
            };
            let (at, before) = (x[pair as usize % 2], pair / 2 * span);
            let products = blocks[0].scales.len() * 2 + 2 * usize::from(blocks[0].least.is_some());
            for j in 0..wide {
                self.part_behind(k, (pair as usize * wide + j) * products, products);
                if fenced && (j * products).is_multiple_of(FENCE) {
                    k.line("bar.warp.sync 0xffffffff;");
                }
                let codes = [0; 4].map(|_| k.reg(RegClass::B32));
                k.line(format!(
                    "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{{}, {}, {}, {}}}, [{}+{}];",
                    codes[0],
                    codes[1],
                    codes[2],
                    codes[3],
                    at,
                    before + j as u32 * MMA_TOKENS * SPAN
                ));
                let mut scales = Vec::new();
                for row in (0..2).step_by(self.matrix.codes.halves() as usize) {
                    let two = [0; 2].map(|_| k.reg(RegClass::F32));
                    k.line(format!(
                        "ld.shared.v2.f32 {{{}, {}}}, [{steps}+{}];",
                        two[0],
                        two[1],
                        before / 8 + j as u32 * MMA_TOKENS * 16 + 16 * row + 8 * (pair % 2)
                    ));
                    scales.push(two);
                }
                let mut products = Vec::new();
                for (b, block) in blocks.iter().enumerate() {
                    let codes = [codes[2 * b], codes[2 * b + 1]];
                    let mut product = Product {
                        dots: Vec::new(),
                        ones: None,
                        factor: block.factor,
                    };
                    if let [scales] = block.scales[..] {
                        let dot = [0; 4].map(|_| k.reg(RegClass::B32));
                        k.mma_s8_m16n8k32_to(dot, block.codes, codes, bits)?;
                        product.dots.push((dot, scales));
                        if let Some((ones, least)) = block.least {
                            let sums = [0; 4].map(|_| k.reg(RegClass::B32));
                            k.mma_s8_m16n8k32_to(sums, [ones; 4], codes, bits)?;
                            product.ones = Some((sums, least));
                        }
                        products.push(product);
                        continue;
                    }
                    // a word of codes holds two columns of each half
                    for (half, &scales) in block.scales.iter().enumerate() {
                        let dot = [0; 4].map(|_| k.reg(RegClass::B32));
                        let own = k.reg(RegClass::B32);
                        let [low, high] = codes;
                        let select = 0x6420 + 0x1111 * half;
                        k.line(format!("prmt.b32 {own}, {low}, {high}, 0x{select:x};"));
                        let rows = [block.codes[2 * half], block.codes[2 * half + 1]];
                        k.mma_s8_m16n8k16_to(dot, rows, own, bits)?;
                        product.dots.push((dot, scales));
                    }
                    products.push(product);
                }
                self.sum(k, ahead.replace((j, scales, products)));
            }
        }
        self.sum(k, ahead);
        if let Some([codes, scales]) = self.along {
            let bytes = span * weights.stage() / SPAN;
            k.line(format!("add.u32 {codes}, {codes}, {bytes};"));
            k.line(format!("add.u32 {scales}, {scales}, {};", bytes / 8));
        }
        for Part { offset, step, .. } in &self.parts {
            let [first, second] = *step;
            if let Some([_, odd]) = self.odd.filter(|_| first != second) {
                let more = second - first;
                k.line(format!("mad.lo.u32 {offset}, {odd}, {more}, {offset};"));
            }
            if first > 0 {
                k.line(format!("add.u32 {offset}, {offset}, {first};"));
            }
        }
        if let Some([_, odd]) = self.odd {
            k.line(format!("xor.b32 {odd}, {odd}, 1;"));
        }
        Ok(())
    }

    /// Add the four `blocks` of a span to the sums of the first `wide` token fragments: their integers under the weights'
    /// scales first and that sum under the token's one. `x` are the lane's token rows of its two pairs of blocks,
    /// `steps` the scales of token `2 t`.
    fn add_span(
        &self,
        k: &mut KernelBuilder,
        blocks: [Block; 4],
        (x, steps): ([Reg; 2], Reg),
        bits: [Reg; 4],
        wide: usize,
    ) -> Result<(), EmitError> {
        let addends = addends(k, &blocks);
        for (j, totals) in self.sums[..wide].iter().enumerate() {
            let at = j as u32 * MMA_TOKENS * SPAN;
            self.part_behind(k, 4 * j, 4);
            let steps = (steps, [at / 8, at / 8 + 16]);
            k.line("bar.warp.sync 0xffffffff;");
            span_sum(k, (&blocks, addends), (x, at), steps, bits, totals)?;
        }
        Ok(())
    }

    /// Add a span of [`Int8Weights::Spans`] to the sums of the first `wide` token fragments: its `codes` under the one scale
    /// of each of the lane's rows, so that one integer runs through its four products. The rest is as in [`Self::add_span`].
    fn add_whole_span(
        &self,
        k: &mut KernelBuilder,
        (own, scales): ([[Reg; 4]; 4], [Reg; 2]),
        (x, steps): ([Reg; 2], Reg),
        bits: [Reg; 4],
        wide: usize,
    ) -> Result<(), EmitError> {
        for (j, totals) in self.sums[..wide].iter().enumerate() {
            let at = j as u32 * MMA_TOKENS * SPAN;
            self.part_behind(k, 4 * j, 4);
            k.line("bar.warp.sync 0xffffffff;");
            let by = [0, 1].map(|token| {
                let by = k.reg(RegClass::F32);
                k.line(format!(
                    "ld.shared.f32 {by}, [{steps}+{}];",
                    at / 8 + 16 * token
                ));
                by
            });
            let mut dots = bits;
            for (pair, from) in own.as_chunks::<2>().0.iter().zip(x) {
                let codes = [0; 4].map(|_| k.reg(RegClass::B32));
                let [a, b, c, d] = codes;
                k.line(format!(
                    "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{{a}, {b}, {c}, {d}}}, [{from}+{at}];"
                ));
                for (own, codes) in pair.iter().zip([[a, b], [c, d]]) {
                    let next = [0; 4].map(|_| k.reg(RegClass::B32));
                    k.mma_s8_m16n8k32_to(next, *own, codes, dots)?;
                    dots = next;
                }
            }
            for (i, (dot, total)) in dots.into_iter().zip(totals).enumerate() {
                let value = number(k, dot);
                k.line(format!("mul.rn.f32 {value}, {value}, {};", scales[i / 2]));
                k.line(format!(
                    "fma.rn.f32 {total}, {value}, {}, {total};",
                    by[i % 2]
                ));
            }
        }
        Ok(())
    }

    /// The stages of a burst over rows of `count`, which end with one: behind a row's last stage lies no part of the block.
    fn burst_stages(&self, count: u32) -> u32 {
        let most = (BURST * SPAN / self.matrix.weights.stage()).min(count);
        let ends = |stages: &u32| count.is_multiple_of(*stages);
        (1..=most).rev().find(ends).unwrap_or(most)
    }

    /// Ask the second cache for the next burst of a routed matrix, if `more` holds. Rows follow each other, so the
    /// first sector of a row is the last of the row before.
    fn burst(&self, k: &mut KernelBuilder, more: Option<Reg>, count: u32) {
        let Some((far, Asks { first, even })) = self.far else {
            return;
        };
        let asks = both(k, Some(first), more).unwrap_or(first);
        if let Reader::Columns(_) = self.reader {
            return columns::burst(k, asks, far, self.burst_stages(count));
        }
        if let Reader::Tiles(_) = self.reader {
            return tiles::burst(k, asks, [far, self.lane], self.burst_stages(count));
        }
        let bytes = self.burst_stages(count) * self.matrix.weights.part();
        let sectors = bytes.div_ceil(32);
        for part in 0..sectors.div_ceil(2) {
            let even = even.filter(|_| 2 * part + 1 >= sectors);
            let asks = both(k, Some(asks), even).unwrap_or(asks);
            k.line(format!("@{asks} prefetch.global.L2 [{far}+{}];", 64 * part));
        }
        k.line(format!("add.u64 {far}, {far}, {bytes};"));
    }

    /// The first stages of a block, on their way before its first product.
    fn start(&self, k: &mut KernelBuilder, count: u32) {
        let [_, _, size, depth] = self.matrix.ring();
        let buffer = k.reg(RegClass::B32);
        for stage in 0..depth - 1 {
            if stage < count {
                k.line(format!("mov.u32 {buffer}, smem;"));
                k.line(format!("add.u32 {buffer}, {buffer}, {};", stage * size));
                let later = (stage + LEAD < count).then_some(Guard(None));
                self.ask(k, None, later, buffer);
            } else {
                k.line("cp.async.commit_group;");
            }
        }
        if let Reader::Threads(threads) = &self.reader {
            threads.start(k, count);
        }
        self.burst(k, None, count);
        if let Some((far, _)) = self.far
            && self.burst_stages(count) == count
        {
            k.line(format!("add.s64 {far}, {far}, {};", self.down));
        }
    }

    /// Begin the sums of the first `wide` token fragments.
    fn clear(&self, k: &mut KernelBuilder, wide: usize) {
        for sum in self.sums[..wide].iter().flatten() {
            k.line(format!("mov.b32 {sum}, 0f00000000;"));
        }
    }

    /// The loop over the `count` stages of each of `rounds` blocks of rows for the first `wide` token fragments, whose
    /// first stages are on their way. `finish` stores the sums of the block of rows that begins as many rows behind the
    /// block's first as its register says.
    fn turns(
        &self,
        k: &mut KernelBuilder,
        wide: usize,
        [count, rounds]: [u32; 2],
        finish: impl Fn(&mut KernelBuilder, &[Vec<Reg>], Option<Reg>) -> Result<(), EmitError>,
    ) -> Result<(), EmitError> {
        let [_, _, size, depth] = self.matrix.ring();
        let bits = [0; 4].map(|_| k.reg(RegClass::B32));
        for reg in bits {
            k.line(format!("mov.b32 {reg}, 0x4b400000;"));
        }
        let [left, now, next, base, end, tmp] = [0; 6].map(|_| k.reg(RegClass::B32));
        let [due, own, down] = [0; 3].map(|_| k.reg(RegClass::B32));
        let [more, wrap] = [0; 2].map(|_| k.reg(RegClass::Pred));
        let name = format!("turn_{wide}");
        let stages = self.stages.map(|stages| stages.to_string());
        let stages = stages.unwrap_or_else(|| (count * rounds).to_string());
        k.line(format!("mov.u32 {left}, {stages};"));
        k.line(format!("mov.u32 {base}, smem;"));
        k.line(format!("add.u32 {end}, {base}, {};", depth * size));
        k.line(format!("mov.u32 {now}, {base};"));
        k.line(format!("add.u32 {next}, {base}, {};", (depth - 1) * size));
        if rounds > 1 && count < depth {
            // the copies would begin behind the first block of rows, and the pointers stand in it still
            return Err(EmitError::BadOperand(
                "a Nano tile over fewer stages than its ring has",
            ));
        }
        if rounds > 1 {
            // stages before the copies and the products go down to the next block of rows
            k.line(format!("mov.u32 {due}, {};", count - (depth - 1)));
            k.line(format!("mov.u32 {own}, {count};"));
            k.line(format!("mov.u32 {down}, 0;"));
        }
        if self.never.is_some() {
            self.part(k);
            self.clear(k, wide);
        }
        k.label(&name)?;
        k.line(format!("cp.async.wait_group {};", depth - 2));
        // no warp multiplies the stage before any more, and every lane's part of this one is here
        k.line("bar.sync 0;");
        k.line(format!("setp.ge.u32 {more}, {left}, {depth};"));
        let later = self
            .copies
            .iter()
            .any(|copy| copy.ahead.is_some())
            .then(|| {
                let later = k.reg(RegClass::Pred);
                k.line(format!("setp.ge.u32 {later}, {left}, {};", depth + LEAD));
                Guard(Some(later))
            });
        self.ask(k, Some(more), later, next);
        if let Some((far, _)) = self.far {
            // the burst behind the one that the copies have begun
            let (burst, skip) = (self.burst_stages(count), format!("asked_{wide}"));
            let behind = k.reg(RegClass::Pred);
            k.line(format!("rem.u32 {tmp}, {left}, {burst};"));
            k.line(format!("setp.ne.u32 {wrap}, {tmp}, 0;"));
            k.line(format!("@{wrap} bra {skip};"));
            k.line(format!("setp.gt.u32 {behind}, {left}, {burst};"));
            self.burst(k, Some(behind), count);
            k.line(format!("sub.u32 {tmp}, {left}, {burst};"));
            k.line(format!("rem.u32 {tmp}, {tmp}, {count};"));
            k.line(format!("setp.eq.u32 {wrap}, {tmp}, {};", burst % count));
            k.line(format!("@{wrap} add.s64 {far}, {far}, {};", self.down));
            k.label(&skip)?;
        }
        if rounds > 1 {
            k.line(format!("sub.u32 {due}, {due}, 1;"));
            k.line(format!("setp.eq.u32 {wrap}, {due}, 0;"));
            k.line(format!("@{wrap} mov.u32 {due}, {count};"));
            for copy in &self.copies {
                k.line(format!(
                    "@{wrap} add.s64 {0}, {0}, {1};",
                    copy.from, copy.back
                ));
            }
        }
        // the lanes' own next weights are asked for before the products of these
        let threads = match &self.reader {
            Reader::Threads(threads) => Some((threads, threads.next(k, left))),
            _ => None,
        };
        self.add(k, now, bits, wide)?;
        if let Some((threads, last)) = threads {
            threads.turn(k, &last);
        }
        for at in [now, next] {
            k.line(format!("add.u32 {at}, {at}, {size};"));
            k.line(format!("setp.ge.u32 {wrap}, {at}, {end};"));
            k.line(format!("selp.b32 {tmp}, {base}, {at}, {wrap};"));
            k.line(format!("mov.u32 {at}, {tmp};"));
        }
        k.line(format!("sub.u32 {left}, {left}, 1;"));
        if rounds > 1 {
            k.line(format!("sub.u32 {own}, {own}, 1;"));
            k.line(format!("setp.ne.u32 {more}, {own}, 0;"));
            k.line(format!("@{more} bra {name};"));
            finish(k, &self.sums[..wide], Some(down))?;
            self.clear(k, wide);
            k.line(format!("mov.u32 {own}, {count};"));
            k.line(format!("add.u32 {down}, {down}, {};", self.matrix.height()));
            for Part { offset, .. } in &self.parts {
                k.line(format!("add.u32 {offset}, {offset}, {};", self.down));
            }
        }
        k.line(format!("setp.ne.u32 {more}, {left}, 0;"));
        k.line(format!("@{more} bra {name};"));
        if rounds == 1 {
            finish(k, &self.sums[..wide], None)?;
        }
        Ok(())
    }
}

/// The program of matrices of `columns`. Launch [`int8_dense_grid`] or [`int8_descriptors`].
/// # Errors
/// A width that is not whole pairs of stages, a tile past [`Int8Weights::widest`], a lone row that is not over sixteen-bit
/// codes, or invalid PTX.
#[allow(clippy::too_many_lines)]
pub fn int8_product(
    target: Target,
    matrix: Int8Matrix,
    columns: u32,
    out: Int8Out,
) -> Result<PtxKernel, EmitError> {
    if let Int8Form::Walk { .. } = matrix.form {
        return walk::program(target, matrix, columns, out);
    }
    if let Int8Form::Boxes = matrix.form {
        return boxes::program(target, matrix, columns, out);
    }
    let Int8Matrix {
        weights: own,
        form,
        codes: read_codes,
    } = matrix;
    let halved = read_codes == Int8Codes::Sixteen;
    let bits = if halved { 16 } else { 8 };
    let stride = own
        .stride(columns)
        .ok_or(EmitError::BadOperand("Nano integer product columns"))?;
    if halved && own == Int8Weights::Mxfp4Columns {
        return Err(EmitError::BadOperand(
            "Nano 16-bit codes over a turned bank",
        ));
    }
    if own.tiled() && (halved || !matches!(form, Int8Form::Routed { .. })) {
        return Err(EmitError::BadOperand(
            "a chain's tiles outside a prompt's routed product",
        ));
    }
    if own == Int8Weights::Spans && (halved || !matches!(form, Int8Form::Dense { .. })) {
        return Err(EmitError::BadOperand(
            "a copy of one scale a span outside a prompt's dense product",
        ));
    }
    if own == Int8Weights::Threads && (halved || !matches!(form, Int8Form::Dense { .. })) {
        return Err(EmitError::BadOperand(
            "lanes' weights outside a prompt's dense product",
        ));
    }
    let stage = own.stage();
    let tiles = matrix.tiles();
    let routed = matches!(form, Int8Form::Routed { .. });
    if tiles > own.widest(target, out) || routed && tiles > own.picked(target) {
        return Err(EmitError::BadOperand("Nano integer product tile"));
    }
    if (out, read_codes) == (Int8Out::Activated, Int8Codes::Eight) && matrix.height() != SPAN {
        return Err(EmitError::BadOperand("Nano activated sums of half a span"));
    }
    let rounds = matrix.rounds(columns);
    let family = match form {
        Int8Form::Dense { ahead, tall, .. } => {
            let ahead = if ahead { "_ahead" } else { "" };
            let tall = if tall { "_tall" } else { "" };
            format!(
                "nano_int{bits}_{}_{}{tall}{ahead}",
                own.name(),
                matrix.tokens()
            )
        }
        Int8Form::Routed { .. } => {
            format!("nano_int{bits}_{}_routed_{}", own.name(), matrix.tokens())
        }
        Int8Form::Boxes | Int8Form::Ring { .. } => {
            return Err(EmitError::BadOperand("a program of its own"));
        }
        Int8Form::Lone { parts } | Int8Form::Walk { parts, .. } => {
            format!("nano_int{bits}_{}_row_{parts}", own.name())
        }
    };
    let up = out.suffix();
    let mut builder = KernelBuilder::new(target, &format!("{family}{up}_{columns}"))?;
    let k = &mut builder;
    k.exact_block([32, matrix.warps(), 1])?;
    // a block of eight warps takes a unit's registers alone, but for the GB10's plain tiles, two of whose blocks have enough
    let plain = matches!(form, Int8Form::Dense { .. }) && tiles <= 16 && out != Int8Out::Activated;
    let alone = matrix.warps() > WARPS && !(plain && target == Target::Sm121a);
    k.min_ctas(if alone { 1 } else { 2 });
    let [scales_at, weights_at, ..] = matrix.ring();
    let [fixed, asked] = matrix.shared(columns, out);
    k.shared(fixed, asked);
    for name in ["weights", "input", "out"] {
        k.param(name, ArgKind::Ptr)?;
    }
    k.param("rows", ArgKind::U32)?;
    let dense = matches!(form, Int8Form::Dense { .. });
    let lone = match form {
        Int8Form::Lone { parts } => Some(parts),
        _ => None,
    };
    if lone.is_some_and(|parts| !(1..=MOST_PARTS as u32).contains(&parts))
        || lone.is_some() && !(halved && columns.is_multiple_of(CODED))
    {
        return Err(EmitError::BadOperand("Nano integer product of a lone row"));
    }
    let ahead = match form {
        Int8Form::Dense { ahead, .. } => ahead,
        Int8Form::Routed { .. }
        | Int8Form::Ring { .. }
        | Int8Form::Walk { .. }
        | Int8Form::Boxes => false,
        Int8Form::Lone { .. } => target == Target::Sm121a,
    };
    let read = int8_row_bytes(columns as usize) as u32;
    if dense {
        k.param("tokens", ArgKind::U32)?;
    }
    if own.tabled() {
        k.param("table", ArgKind::Ptr)?;
    }
    for part in 1..lone.unwrap_or(1) {
        k.param(&format!("weights{part}"), ArgKind::Ptr)?;
        k.param(&format!("out{part}"), ArgKind::Ptr)?;
        k.param(&format!("rows{part}"), ArgKind::U32)?;
        k.param(&format!("first{part}"), ArgKind::U32)?;
    }
    let weights = k.ld_param("weights")?;
    let input = k.ld_param("input")?;
    let alone = match lone {
        None => None,
        Some(parts) => {
            let to = k.ld_param("out")?;
            let place = member(k, parts, [weights, to])?;
            Some((Lane::of(k, place, matrix.warps() * rounds), to))
        }
    };
    let own_place = match alone {
        Some((place, _)) => place,
        None => Lane::read(k, form, matrix.warps() * rounds)?,
    };
    let Lane {
        lane, g, t, first, ..
    } = own_place;
    let [tmp, warp, thread] = [0; 3].map(|_| k.reg(RegClass::B32));
    let p = k.reg(RegClass::Pred);
    k.line(format!("mov.u32 {warp}, %tid.y;"));
    k.line(format!("mad.lo.u32 {thread}, {warp}, 32, {lane};"));

    // the tile's tokens: how many are its own, its first output line, and what the threads copy of them
    let mut copies = Vec::new();
    let [mut tokens, mut line] = [0; 2].map(|_| k.reg(RegClass::B32));
    let descriptor = k.reg(RegClass::B64);
    let fresh = k.reg(RegClass::Pred);
    if dense {
        [tokens, line] = dense_tokens(k, matrix.tokens())?;
    } else if lone.is_some() {
        k.line(format!("mov.u32 {tokens}, 1;"));
        k.line(format!("mov.u32 {line}, 0;"));
    } else {
        let [offset, known] = [0; 2].map(|_| k.reg(RegClass::B32));
        k.line(format!("mov.u32 {tmp}, %ctaid.y;"));
        k.line(format!(
            "mad.wide.u32 {descriptor}, {tmp}, {}, {input};",
            matrix.header()
        ));
        k.line(format!(
            "ld.global.v4.b32 {{{offset}, {tokens}, {line}, {known}}}, [{descriptor}];"
        ));
        k.line(format!("setp.eq.u32 {fresh}, {known}, 0;"));
        k.line(format!("mad.wide.u32 {weights}, {offset}, 1, {weights};"));
        // the card cuts a pass and leaves the tiles that it does not need without tokens
        k.line(format!("setp.eq.u32 {p}, {tokens}, 0;"));
        k.line(format!("@{p} ret;"));
    }
    // the rows of codes of the tile's tokens
    let filled = if halved && routed {
        let filled = k.reg(RegClass::B32);
        k.line(format!("shl.b32 {filled}, {tokens}, 1;"));
        filled
    } else {
        tokens
    };
    // Where a row of codes of a tile starts.
    let token_row = |k: &mut KernelBuilder, token: Reg| {
        let [at, from] = [0; 2].map(|_| k.reg(RegClass::B64));
        let row = k.reg(RegClass::B32);
        if dense {
            let halves = read_codes.halves();
            k.line(format!("mad.lo.u32 {row}, {line}, {halves}, {token};"));
            k.line(format!("mad.wide.u32 {from}, {row}, {read}, {input};"));
        } else if halved {
            let half = k.reg(RegClass::B32);
            k.line(format!("shr.u32 {half}, {token}, 1;"));
            k.line(format!("mad.wide.u32 {at}, {half}, 4, {descriptor};"));
            k.line(format!("ld.global.u32 {row}, [{at}+16];"));
            k.line(format!("and.b32 {half}, {token}, 1;"));
            k.line(format!("mad.lo.u32 {row}, {half}, {read}, {row};"));
            k.line(format!("mad.wide.u32 {from}, {row}, 1, {input};"));
        } else {
            k.line(format!("mad.wide.u32 {at}, {token}, 4, {descriptor};"));
            k.line(format!("ld.global.u32 {row}, [{at}+16];"));
            k.line(format!("mad.wide.u32 {from}, {row}, 1, {input};"));
        }
        from
    };
    let (threads, wide) = (32 * matrix.warps(), MMA_TOKENS * tiles);
    // a span of a token's codes is eight pieces, swizzled so that the rows of an `ldmatrix` lie in banks of their own
    let pieces = wide * SPAN / 16;
    let spans: Vec<u32> = (0..stage / SPAN).collect();
    let [token, piece, slot] = [0; 3].map(|_| k.reg(RegClass::B32));
    let turns = pieces.div_ceil(threads);
    // a lone row's codes are the block's own
    for turn in 0..if lone.is_some() { 0 } else { turns } {
        if dense && turn > 0 {
            break;
        }
        k.line(format!("add.u32 {tmp}, {thread}, {};", turn * threads));
        k.line(format!("min.u32 {tmp}, {tmp}, {};", pieces - 1));
        k.line(format!("shr.u32 {token}, {tmp}, 3;"));
        k.line(format!("and.b32 {piece}, {tmp}, 7;"));
        let from = token_row(k, token);
        let to = k.reg(RegClass::B32);
        k.line(format!("mad.wide.u32 {from}, {piece}, 16, {from};"));
        k.line(format!("and.b32 {slot}, {token}, 7;"));
        k.line(format!("xor.b32 {slot}, {slot}, {piece};"));
        k.line(format!("shl.b32 {to}, {token}, 7;"));
        k.line(format!("mad.lo.u32 {to}, {slot}, 16, {to};"));
        let rows = threads / 8;
        let behind = if dense {
            (0..turns)
                .map(|i| [i * rows * read, i * rows * SPAN])
                .collect()
        } else {
            vec![[0, 0]]
        };
        let behind = spans
            .iter()
            .flat_map(|span| {
                let further =
                    |[there, here]: &[u32; 2]| [there + span * SPAN, here + span * wide * SPAN];
                behind.iter().map(further).collect::<Vec<_>>()
            })
            .collect();
        let asks = (!dense || pieces < threads).then(|| {
            let asks = k.reg(RegClass::Pred);
            if dense {
                k.line(format!("setp.lt.u32 {asks}, {thread}, {pieces};"));
            } else {
                k.line(format!("setp.lt.u32 {asks}, {token}, {filled};"));
            }
            if !dense && pieces < threads {
                k.line(format!(
                    "setp.lt.and.u32 {asks}, {thread}, {pieces}, {asks};"
                ));
            }
            asks
        });
        copies.push(Copy {
            from,
            to,
            asks,
            spare: None,
            behind,
            step: [stage; 2],
            back: -i64::from(columns),
            ahead: None,
        });
    }
    // and of its scales one
    if lone.is_none() {
        k.line(format!("min.u32 {token}, {thread}, {};", wide - 1));
        let from = token_row(k, token);
        let to = k.reg(RegClass::B32);
        let asks = k.reg(RegClass::Pred);
        k.line(format!("add.u64 {from}, {from}, {columns};"));
        k.line(format!("mad.lo.u32 {to}, {token}, 16, {scales_at};"));
        k.line(format!("setp.lt.u32 {asks}, {thread}, {wide};"));
        if !dense {
            k.line(format!(
                "setp.lt.and.u32 {asks}, {token}, {filled}, {asks};"
            ));
        }
        copies.push(Copy {
            from,
            to,
            asks: Some(asks),
            spare: None,
            behind: spans
                .iter()
                .map(|span| [span * 16, span * wide * 16])
                .collect(),
            step: [stage / 8; 2],
            back: -i64::from(columns / 8),
            ahead: None,
        });
    }
    // a field of a row is powers of two of pieces, each copied by neighbouring lanes
    let pitch = own.pitch();
    let own_rows = if own.tiled() { ROWS } else { 1 };
    let down = i64::from((matrix.height() - own_rows) * stride);
    let tiled = k.reg(RegClass::B32);
    k.line(format!(
        "mad.lo.u32 {tiled}, {warp}, {}, {weights_at};",
        ROWS * pitch
    ));
    // the most pieces whose rows begin at one place of a piece
    let widest = if (4 * stride).is_multiple_of(16) {
        8
    } else {
        4
    };
    let mut slots = Vec::new();
    let mut slot = 0;
    let turned = own == Int8Weights::Mxfp4Columns;
    let ahead_of_columns = turned.then(|| {
        let block = k.reg(RegClass::B32);
        k.line(format!("mul.lo.u32 {block}, {warp}, {ROWS};"));
        k.line(format!("sub.u32 {block}, {first}, {block};"));
        let place = [weights, block, thread];
        copies.extend(columns::copies(k, place, columns, weights_at));
        columns::ahead(k, place, columns)
    });
    let ahead_of_tiles = own.tiled().then(|| {
        let place = [weights, first, lane, warp];
        copies.extend(tiles::copies(k, place, [stride, weights_at], down));
        tiles::ahead(k, [weights, first, lane], stride)
    });
    for field in own.fields() {
        let (mut done, count) = (0, own.pieces(field));
        // whether a stage may lie in one piece fewer
        let spare = (16 * (count - 1)).checked_sub(field.bytes);
        while done < count {
            let most = widest.min(1 << (count - done).ilog2());
            let many = match (count - done) / most {
                many if many > 1 && spare.is_some() && done + many * most == count => many - 1,
                many => many,
            };
            let [row, to] = [0; 2].map(|_| k.reg(RegClass::B32));
            let from = k.reg(RegClass::B64);
            if most == 1 {
                k.line(format!("and.b32 {row}, {lane}, {};", ROWS - 1));
                k.line(format!("mov.u32 {piece}, {done};"));
            } else {
                k.line(format!("shr.u32 {row}, {lane}, {};", most.ilog2()));
                k.line(format!("and.b32 {piece}, {lane}, {};", most - 1));
                if done > 0 {
                    k.line(format!("add.u32 {piece}, {piece}, {done};"));
                }
            }
            k.line(format!("mad.lo.u32 {to}, {row}, {pitch}, {tiled};"));
            k.line(format!("mad.lo.u32 {to}, {piece}, 16, {to};"));
            if slot > 0 {
                k.line(format!("add.u32 {to}, {to}, {slot};"));
            }
            k.line(format!("add.u32 {tmp}, {first}, {row};"));
            k.line(format!("mad.wide.u32 {from}, {tmp}, {stride}, {weights};"));
            k.line(format!("mad.wide.u32 {from}, {piece}, 16, {from};"));
            if field.at[0] > 0 {
                k.line(format!("add.u64 {from}, {from}, {};", field.at[0]));
            }
            let asks = (most == 1).then(|| {
                let asks = k.reg(RegClass::Pred);
                k.line(format!("setp.lt.u32 {asks}, {lane}, {ROWS};"));
                asks
            });
            let spare = spare.filter(|_| done + many * most == count).map(|least| {
                let earlier = (most > 1).then(|| {
                    let earlier = k.reg(RegClass::Pred);
                    k.line(format!("setp.ne.u32 {earlier}, {piece}, {};", count - 1));
                    earlier
                });
                (least, earlier)
            });
            let rows = 32 / most;
            let turns = (ROWS / rows).max(1);
            copies.push(Copy {
                from,
                to,
                asks,
                spare,
                behind: (0..turns)
                    .flat_map(|i| {
                        (0..many).map(move |j| {
                            [
                                i * rows * stride + 16 * j * most,
                                i * rows * pitch + 16 * j * most,
                            ]
                        })
                    })
                    .collect(),
                step: own.steps(field),
                back: down,
                ahead: ahead.then(|| own.steps(field).iter().sum::<u32>() * LEAD / 2),
            });
            done += many * most;
        }
        slots.push((field, slot));
        slot += 16 * count;
    }

    // where the lane reads a stage
    let parts: Vec<Part> = slots
        .into_iter()
        .map(|(field, behind)| {
            let [offset, slot] = [0; 2].map(|_| k.reg(RegClass::B32));
            k.line(format!("add.u32 {tmp}, {first}, {g};"));
            k.line(format!("mul.lo.u32 {offset}, {tmp}, {stride};"));
            if field.at[0] > 0 {
                k.line(format!("add.u32 {offset}, {offset}, {};", field.at[0]));
            }
            k.line(format!("mad.lo.u32 {slot}, {g}, {pitch}, {tiled};"));
            if behind > 0 {
                k.line(format!("add.u32 {slot}, {slot}, {behind};"));
            }
            Part {
                offset,
                slot,
                step: own.steps(field),
            }
        })
        .collect();
    let codes = [0; 2].map(|_| k.reg(RegClass::B32));
    let scales = k.reg(RegClass::B32);
    // of a lone row there are the low half and the high one, which the `ldmatrix` takes again for each token
    k.line(format!(
        "and.b32 {token}, {lane}, {};",
        MMA_TOKENS.min(matrix.code_rows()) - 1
    ));
    k.line(format!("shr.u32 {piece}, {lane}, 3;"));
    k.line(format!("xor.b32 {piece}, {piece}, {token};"));
    for at in codes {
        k.line(format!("shl.b32 {at}, {token}, 7;"));
        k.line(format!("mad.lo.u32 {at}, {piece}, 16, {at};"));
        k.line(format!("xor.b32 {piece}, {piece}, 4;"));
    }
    let along = lone.map(|_| {
        let along = [0; 2].map(|_| k.reg(RegClass::B32));
        for (at, behind) in along.iter().zip(matrix.row_at(columns)) {
            k.line(format!("mov.u32 {at}, smem;"));
            k.line(format!("add.u32 {at}, {at}, {behind};"));
        }
        along
    });
    if lone.is_some() {
        k.line(format!("mov.u32 {scales}, 0;"));
    } else {
        k.line(format!("mad.lo.u32 {scales}, {t}, 32, {scales_at};"));
    }
    let sums: Vec<Vec<Reg>> = (0..tiles)
        .map(|_| {
            (0..4 / read_codes.halves())
                .map(|_| k.reg(RegClass::F32))
                .collect()
        })
        .collect();
    let never = (matrix.warps() > WARPS).then(|| {
        let (zero, holds) = (k.reg(RegClass::B32), k.reg(RegClass::Pred));
        k.line(format!("mov.u32 {zero}, %ctaid.z;"));
        let asked = Cell::new(0);
        Never { zero, holds, asked }
    });
    // two lanes a row ask for its 32-byte sectors in turn, but not for the few rows of a decode pass, whose many small tiles
    // the asks only hold up
    let far = (routed && !halved).then(|| {
        if let Some(far) = ahead_of_columns.or(ahead_of_tiles) {
            let asks = Asks {
                first: fresh,
                even: None,
            };
            return (far, asks);
        }
        let far = k.reg(RegClass::B64);
        k.line(format!("shr.u32 {tmp}, {lane}, 1;"));
        k.line(format!("add.u32 {tmp}, {first}, {tmp};"));
        k.line(format!("mad.wide.u32 {far}, {tmp}, {stride}, {weights};"));
        k.line(format!("and.b32 {tmp}, {lane}, 1;"));
        k.line(format!("mad.wide.u32 {far}, {tmp}, 32, {far};"));
        let even = k.reg(RegClass::Pred);
        k.line(format!("setp.eq.u32 {even}, {tmp}, 0;"));
        let even = Some(even);
        (far, Asks { first: fresh, even })
    });
    let reader = match own {
        Int8Weights::Q8_0 => Reader::Words(None),
        Int8Weights::Mxfp4 => Reader::Words(Some((int8_tables(k), mask_sources(k)))),
        Int8Weights::Mxfp4Columns => {
            let tables = (int8_tables(k), mask_sources(k));
            Reader::Columns(columns::TurnedReader::new(
                k,
                [lane, g, t, warp],
                weights_at,
                tables,
            ))
        }
        Int8Weights::Mxfp4Tiles => {
            let tables = (int8_tables(k), mask_sources(k));
            Reader::Tiles(tiles::TileReader::new(
                k,
                [lane, g, warp],
                weights_at,
                tables,
            ))
        }
        Int8Weights::Spans => Reader::Spans(spans::SpanReader::new(k, [lane, tiled], pitch)),
        Int8Weights::Threads => {
            let place = [lane, g, first];
            Reader::Threads(threads::ThreadReader::new(k, weights, place, stride, ahead))
        }
        Int8Weights::Q6K => Reader::Six,
        Int8Weights::Q5K | Int8Weights::Q4K | Int8Weights::Iq4Xs => Reader::Nibbles,
        _ => {
            let table = k.ld_param("table")?;
            Reader::Grids(Grids::new(
                k,
                own,
                [table, thread, t],
                matrix.grid_at(columns, out),
            ))
        }
    };
    let odd = own.halved().then(|| {
        let odd = [0; 2].map(|_| k.reg(RegClass::B32));
        for reg in odd {
            k.line(format!("mov.b32 {reg}, 0;"));
        }
        odd
    });
    // the last block of a matrix may have fewer blocks of rows than the others
    let stages = (own.tiled() && rounds > 1).then(|| {
        let rows = own_place.rows;
        k.line(format!("mov.u32 {tmp}, %ctaid.x;"));
        k.line(format!(
            "mul.lo.u32 {tmp}, {tmp}, {};",
            matrix.height() * rounds
        ));
        let stages = k.reg(RegClass::B32);
        k.line(format!("sub.u32 {stages}, {rows}, {tmp};"));
        k.line(format!("div.u32 {stages}, {stages}, {};", matrix.height()));
        k.line(format!("min.u32 {stages}, {stages}, {rounds};"));
        k.line(format!(
            "mul.lo.u32 {stages}, {stages}, {};",
            columns / stage
        ));
        stages
    });
    let tile = Tile {
        matrix,
        lane,
        stages,
        reader,
        copies,
        parts,
        odd,
        codes,
        scales,
        t,
        sums,
        far,
        down: if turned {
            // its stages hold several blocks of rows, so it has one round
            0
        } else {
            down
        },
        along,
        // the RTX 3090 copies a lone row's weights a twentieth faster through its first cache
        cache: if lone.is_some() && target != Target::Sm121a {
            "ca"
        } else {
            "cg"
        },
        never,
    };
    if tile.never.is_none() {
        tile.clear(k, tiles as usize);
    }
    let loops = [columns / stage, rounds];
    if turned && rounds != 1 {
        return Err(EmitError::BadOperand("a turned bank in several rounds"));
    }
    tile.start(k, loops[0]);
    if lone.is_some() {
        code_row(k, matrix, columns, input, [lane, t, warp])?;
    }
    // the lane's rows `g` and `g + 8` of its tokens of every fragment: a block works its place out again, so that the loop's
    // registers hold none of it
    let finish = |k: &mut KernelBuilder, sums: &[Vec<Reg>], down: Option<Reg>| {
        let place = match alone {
            Some((place, _)) => place,
            None => Lane::read(k, form, matrix.warps() * rounds)?,
        };
        let to = match alone {
            Some((_, to)) => to,
            None => k.ld_param("out")?,
        };
        let [tokens, line] = match form {
            Int8Form::Dense { .. } => dense_tokens(k, matrix.tokens())?,
            Int8Form::Routed { .. } => routed_tokens(k, matrix.header())?,
            _ => [tokens, line],
        };
        if let Some(down) = down {
            for row in [place.own, place.first] {
                k.line(format!("add.u32 {row}, {row}, {down};"));
            }
        }
        let mut out = out;
        if lone.is_some() && out == Int8Out::Activated {
            // the next product codes its own row
            for &sum in sums.iter().flatten() {
                super::super::nano_prefill::activated(k, sum);
            }
            out = Int8Out::Plain;
        }
        match out {
            Int8Out::Plain | Int8Out::Halves => {
                let halved = out == Int8Out::Halves;
                store(k, (read_codes, to, halved), sums, &place, [tokens, line]);
            }
            Int8Out::Activated => {
                let base = k.reg(RegClass::B32);
                k.line(format!("mov.u32 {base}, smem;"));
                store_coded(
                    k,
                    (matrix, columns),
                    [to, base],
                    sums,
                    &place,
                    [tokens, line],
                )
            }
        }
        Ok(())
    };
    if !routed {
        tile.turns(k, tiles as usize, loops, finish)?;
    } else {
        // a loop for every number of token fragments, so a short tile multiplies none of the others'
        for wide in 1..=tiles {
            let wider = format!("wider_{wide}");
            if wide < tiles {
                k.line(format!("setp.gt.u32 {p}, {tokens}, {};", MMA_TOKENS * wide));
                k.line(format!("@{p} bra {wider};"));
            }
            tile.turns(k, wide as usize, loops, finish)?;
            k.line("ret;");
            if wide < tiles {
                k.label(&wider)?;
            }
        }
    }
    k.line("ret;");
    if tile.never.is_some() {
        k.label("never")?;
        k.line("ret;");
    }
    builder.finish()
}

/// Store the finished sums of a block of rows, those of the warp's own rows and of the tile's `tokens` from the output's
/// `line` on, in FP16 where they are `halved`.
fn store(
    k: &mut KernelBuilder,
    (codes, to, halved): (Int8Codes, Reg, bool),
    sums: &[Vec<Reg>],
    place: &Lane,
    [tokens, line]: [Reg; 2],
) {
    let p = k.reg(RegClass::Pred);
    let pitch = k.reg(RegClass::B32);
    let wide = if halved { 2 } else { 4 };
    k.line(format!("mul.lo.u32 {pitch}, {}, {wide};", place.rows));
    let own_tokens = 2 / codes.halves();
    for (j, sums) in (0..).zip(sums) {
        for (i, &sum) in (0..).zip(sums) {
            let (of, down) = (i % own_tokens, 8 * (i / own_tokens));
            let [token, at_row] = [0; 2].map(|_| k.reg(RegClass::B32));
            let at = k.reg(RegClass::B64);
            k.line(format!(
                "mad.lo.u32 {token}, {}, {own_tokens}, {};",
                place.t,
                4 * own_tokens * j + of
            ));
            k.line(format!("setp.lt.u32 {p}, {token}, {tokens};"));
            k.line(format!("add.u32 {at_row}, {}, {};", place.first, place.g));
            k.line(format!("add.u32 {at_row}, {at_row}, {down};"));
            k.line(format!(
                "setp.ge.and.u32 {p}, {at_row}, {}, {p};",
                place.own
            ));
            k.line(format!("add.u32 {token}, {token}, {line};"));
            k.line(format!("mad.wide.u32 {at}, {token}, {pitch}, {to};"));
            k.line(format!("mad.wide.u32 {at}, {at_row}, {wide}, {at};"));
            if halved {
                let half = k.reg(RegClass::B16);
                k.line(format!("cvt.rn.f16.f32 {half}, {sum};"));
                k.line(format!("@{p} st.global.b16 [{at}], {half};"));
            } else {
                k.line(format!("@{p} st.global.f32 [{at}], {sum};"));
            }
        }
    }
}

/// Activate the finished sums of a block of rows and store their codes, those of the tile's `tokens` from the output's
/// `line` on. The room that [`Int8Matrix::coded_at`] names begins at the first of `to`'s neighbours. A code is a byte and neighbours lie in different warps, so the block puts them together in shared memory
/// and stores sixteen at a time: the second cache takes a whole sector as fast as a byte. A matrix that is activated is
/// whole blocks of rows ([`Int8Out::holds`]). A block may have more lanes than its tile has pieces, and a launch more tokens
/// than the tile: the lanes past the tile store nothing.
fn store_coded(
    k: &mut KernelBuilder,
    (matrix, columns): (Int8Matrix, u32),
    [to, base]: [Reg; 2],
    sums: &[Vec<Reg>],
    own: &Lane,
    [left, line]: [Reg; 2],
) {
    let tokens = k.reg(RegClass::B32);
    k.line(format!("min.u32 {tokens}, {left}, {};", matrix.tokens()));
    let (codes, height) = (matrix.codes, matrix.height());
    let (halves, own_tokens) = (codes.halves(), 2 / codes.halves());
    let [codes_at, scales_at, factors_at, _] = matrix.coded_at(columns);
    // a barrier of either is behind every warp's last product
    let (factors, most) = match codes {
        Int8Codes::Eight => {
            let room = [matrix.most_at(), factors_at, scales_at];
            (activate::factors(k, (matrix, base), sums, own, room), None)
        }
        Int8Codes::Sixteen => {
            let most = coded(k, sums, [own.g, own.t], matrix.most_at());
            (Vec::new(), Some(most))
        }
    };
    let [warp, tmp] = [0; 2].map(|_| k.reg(RegClass::B32));
    k.line(format!("mov.u32 {warp}, %tid.y;"));
    // where the codes of the lane's rows `g` and `g + 8` lie in its first token's line, and that token's scale of them
    let spots = [0, 8].map(|down| {
        let row = k.reg(RegClass::B32);
        k.line(format!("mad.lo.u32 {row}, {warp}, {ROWS}, {};", own.g));
        k.line(format!("add.u32 {row}, {row}, {down};"));
        let spot = place(k, row);
        k.line(format!(
            "mad.lo.u32 {tmp}, {}, {}, {base};",
            own.t,
            own_tokens * halves * height
        ));
        k.line(format!("add.u32 {spot}, {spot}, {tmp};"));
        spot
    });
    let [scale_spot, first] = [k.reg(RegClass::B32), k.reg(RegClass::Pred)];
    k.line(format!("shr.u32 {scale_spot}, {warp}, 1;"));
    k.line(format!("mad.lo.u32 {scale_spot}, {scale_spot}, 4, {base};"));
    k.line(format!(
        "mad.lo.u32 {scale_spot}, {}, {}, {scale_spot};",
        own.t,
        own_tokens * height / 8
    ));
    // the first row of a block of 32 has its scale
    k.line(format!("and.b32 {tmp}, {warp}, 1;"));
    k.line(format!("or.b32 {tmp}, {tmp}, {};", own.g));
    k.line(format!("setp.eq.u32 {first}, {tmp}, 0;"));
    for (j, sums) in (0..).zip(sums) {
        let blocks = most.as_ref().map(|most| most.scales(k, j as usize));
        for (i, &sum) in (0..).zip(sums) {
            let (of, down) = (i % own_tokens, i / own_tokens);
            let token = 4 * own_tokens * j + of;
            let (scale, by) = match &blocks {
                Some(blocks) => (Some(blocks[of as usize][0]), blocks[of as usize][1]),
                None => (None, factors[j as usize][of as usize]),
            };
            for (half, byte) in (0..).zip(code(k, codes, sum, by)) {
                if half > 0 {
                    k.line(format!("shr.u32 {byte}, {byte}, 8;"));
                }
                let at = codes_at + (token * halves + half) * height;
                let spot = spots[down as usize];
                k.line(format!("st.shared.u8 [{spot}+{at}], {byte};"));
            }
            if let (0, Some(scale)) = (down, scale) {
                let at = scales_at + token * height / 8;
                k.line(format!(
                    "@{first} st.shared.f32 [{scale_spot}+{at}], {scale};"
                ));
            }
        }
    }
    k.line("bar.sync 0;");
    // the lanes share the pieces of every row of codes
    let [thread, piece, row, token, pitch, block] = [0; 6].map(|_| k.reg(RegClass::B32));
    let at = k.reg(RegClass::B64);
    let p = k.reg(RegClass::Pred);
    k.line(format!("mad.lo.u32 {thread}, {warp}, 32, {};", own.lane));
    k.line(format!("shr.u32 {pitch}, {}, 3;", own.rows));
    k.line(format!("add.u32 {pitch}, {pitch}, {};", own.rows));
    k.line(format!("mad.lo.u32 {block}, {warp}, {ROWS}, 0;"));
    k.line(format!("sub.u32 {block}, {}, {block};", own.own));
    let copy = |k: &mut KernelBuilder, [here, words]: [u32; 2], from: Reg| {
        let words = &[0; 4].map(|_| k.reg(RegClass::B32))[..words as usize];
        let list = words.iter().map(Reg::to_string).collect::<Vec<_>>();
        let (many, list) = (words.len(), list.join(", "));
        k.line(format!(
            "ld.shared.v{many}.b32 {{{list}}}, [{from}+{here}];"
        ));
        k.line(format!("@{p} st.global.v{many}.b32 [{at}], {{{list}}};"));
    };
    let (threads, pieces) = (32 * matrix.warps(), matrix.code_rows() * height / 16);
    for turn in 0..pieces.div_ceil(threads) {
        k.line(format!("add.u32 {piece}, {thread}, {};", turn * threads));
        k.line(format!(
            "shr.u32 {row}, {piece}, {};",
            (height / 16).ilog2()
        ));
        k.line(format!("shr.u32 {token}, {row}, {};", halves.ilog2()));
        k.line(format!("setp.lt.u32 {p}, {token}, {tokens};"));
        k.line(format!("mad.lo.u32 {row}, {line}, {halves}, {row};"));
        k.line(format!("mad.wide.u32 {at}, {row}, {pitch}, {to};"));
        k.line(format!("mad.wide.u32 {at}, {block}, 1, {at};"));
        k.line(format!("and.b32 {row}, {piece}, {};", height / 16 - 1));
        k.line(format!("mad.wide.u32 {at}, {row}, 16, {at};"));
        k.line(format!("min.u32 {piece}, {piece}, {};", pieces - 1));
        k.line(format!("mad.lo.u32 {piece}, {piece}, 16, {base};"));
        copy(k, [codes_at, 4], piece);
    }
    // and a lane a token its scales
    k.line(format!("setp.lt.u32 {p}, {thread}, {tokens};"));
    k.line(format!("add.u32 {row}, {line}, {thread};"));
    k.line(format!("mul.lo.u32 {row}, {row}, {halves};"));
    k.line(format!("mad.wide.u32 {at}, {row}, {pitch}, {to};"));
    k.line(format!("mad.wide.u32 {at}, {}, 1, {at};", own.rows));
    k.line(format!("shr.u32 {row}, {block}, 3;"));
    k.line(format!("mad.wide.u32 {at}, {row}, 1, {at};"));
    k.line(format!(
        "min.u32 {piece}, {thread}, {};",
        matrix.tokens() - 1
    ));
    k.line(format!(
        "mad.lo.u32 {piece}, {piece}, {}, {base};",
        height / 8
    ));
    for four in (0..height / 32).step_by(4) {
        if four > 0 {
            k.line(format!("add.u64 {at}, {at}, 16;"));
        }
        copy(k, [scales_at + 4 * four, 4.min(height / 32)], piece);
    }
}

#[cfg(test)]
pub(super) mod tests;
