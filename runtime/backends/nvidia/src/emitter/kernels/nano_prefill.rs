// =============================================================================
// File: nano_prefill.rs
// Description: Nano coordinator products of a prompt block, each weight decoded once for several tokens.
// Example: let (program, launch) = prefill_product(target, 14, 3072, [4608, 64], bytes, false)?;
// =============================================================================

//! `nano_product` reads and decodes a whole matrix for one token. A layer-major prompt block has many
//! tokens for the same matrix, so here a warp decodes a small tile of rows once and multiplies it into
//! the sums of several tokens. The matrix bytes are the unmodified GGUF rows and need no lane table.
//!
//! **Numerics.** Every output has the bits `nano_product` gives its row and token, whatever the block.
//! - A row and token own 32 column sums. Column `c` adds the products of columns `c`, `c + 32`, ... in
//!   that order, one FP32 FMA each, from zero.
//! - The sums meet at column distances 16, 8, 4, 2 and 1. The first four cross lanes. Two rows or tokens
//!   share a shuffle there, which moves values and never changes a pair.
//! - A code becomes FP32 as the low byte of 2^23 less 2^23, exact and with a positive zero. A scale times
//!   its factor is exact (18 bits at most), and so is a Q6_K, IQ4_XS or Q8_0 weight (23 bits at most). A
//!   Q4_K or Q5_K weight rounds once, in the FMA that subtracts its minimum.
//! - The up projections apply the instructions of `nano_up` to the finished sum.
//!
//! The bits of a NaN are not part of this.
//!
//! **Packet.** `weights`, `input`, `out` (pointers), then `rows` and `tokens` (u32). `input` is `[tokens,
//! width]` and `out` `[tokens, rows]`, both FP32, contiguous and row-major. The width, the encoding and the
//! tile are constants of the program, so one program serves every row and token count of the same tile.
//!
//! **Several matrices.** [`prefill_parts`] writes the same program for up to [`MOST_PARTS`] matrices of one encoding and width
//! that read the same few rows. Behind the packet stand `weights`, `out`, `rows` and the first block of each further matrix, and
//! a block looks up whose rows it has. A row's sums are those of its own launch, so its bits are too. A launch costs the card
//! about 3 us whatever it reads, and the last blocks of one matrix leave the memory idle until the next begins.
//!
//! **Alignment.** `input` starts at a multiple of 8 bytes and `out` of 4. `weights` starts at a multiple of
//! 16 for Q4_K and Q5_K, 8 for F32 and IQ4_XS, 4 for BF16 and 2 for Q8_0 and Q6_K. The Nano rank arena
//! starts every tensor at a multiple of 256. [`prefill_views`] checks a launch's addresses.
//!
//! **Bounds.** A lane reads only inside the three views. The last tile of an axis starts early enough to end
//! with the axis. It computes some lines twice and stores only its own, so every output is stored once.
//!
//! **Reading ahead.** Two warps a scheduler cannot cover the wait for the second cache or for memory, and every
//! group of 32 columns needs new lines. So each turn asks for the lines of the next one: a lane loads a few
//! words that lie a sector apart over the warp, and the warps of a block that read the same tokens share
//! theirs. The last turn asks for nothing. The words reach the output line only through an `and` with the top
//! bit of the token count, which [`prefill_grid`] keeps at zero. The compiler cannot know that, so it keeps
//! the loads.
//!
//! **Resources.** No shared memory and no barrier. A block is eight warps over 32 rows and 16 tokens, or four over
//! 16 rows and 8 tokens, so its warps share weight and activation lines in L1. Neighbouring blocks in x hold the
//! same rows and share them in L2, or the same tokens where a launch has more of those than rows. The program asks for one resident block, or for two of the narrow ones, which
//! leaves a lane 255 registers, and allows no local memory, so a load refuses a build that spills.

use super::nemochonk::block::{quotient, reciprocal};
use super::nemochonk::int8::MOST_PARTS;
use crate::emitter::{EmitError, KernelBuilder, PtxKernel, Reg, RegClass};
use crate::kernel::{ArgKind, LaunchConfig, Target};
use tenta_ngram::IQ4_NL_VALUES;

// Only the expert banks of a loaded target launch these.
#[cfg(any(test, target_os = "linux", target_os = "windows"))]
pub(crate) mod columns;
#[cfg(any(test, target_os = "linux", target_os = "windows"))]
pub(crate) mod experts;

/// Columns of one loop turn, a GGUF super-block or eight 32-value blocks.
const TURN: u32 = 256;
/// Widest row a program is written for. It keeps every constant offset small.
const WIDEST: u32 = 1 << 16;
/// Tokens whose activations a lane holds at once. The whole tile's would cost it eight more registers.
const READ: u32 = 4;
/// Most tokens of a launch over several matrices: those of a pass of decode rows.
const MOST_SHARED: u32 = 64;
/// Launch limit of the grid's second extent.
const MOST_ROW_BLOCKS: u32 = 65_535;
/// Bytes that one load brings to the first cache.
const SECTOR: u32 = 32;
/// The lanes of a warp reach every sector of a token's turn with one load each.
const _: () = assert!(32 * SECTOR == 4 * TURN);

/// How a program divides its work, rows before tokens.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Cut {
    /// Rows and tokens of one warp. Half of the rows belong to each half warp.
    tile: [u32; 2],
    /// Row tiles and token tiles of one block, a warp each.
    warps: [u32; 2],
    /// Blocks a multiprocessor should hold, which bounds the registers.
    resident: u32,
    /// Turns of a row that the second cache is asked for before they are read, or none.
    ahead: u32,
    /// Fewest runtime tokens this program guarantees without clamping. When less than `tile[1]`,
    /// tail token reads clamp to `tokens - 1` so one block covers the pass without re-reading weights.
    min_tokens: u32,
}

/// The cut of nine to sixteen tokens. A lane holds 64 sums under it, and one block covers up to sixteen tokens.
const CUT: Cut = Cut {
    tile: [8, 8],
    warps: [4, 2],
    resident: 1,
    ahead: 0,
    min_tokens: 8,
};

/// The cut of seventeen tokens and more. A lane holds 64 sums under it, and one block covers up to 32 tokens
/// so batches of 17..=32 read each weight matrix once instead of twice.
const WIDE32: Cut = Cut {
    tile: [4, 16],
    warps: [4, 2],
    resident: 1,
    ahead: 0,
    min_tokens: 16,
};

/// The cut of five to eight tokens. Two resident blocks hide latency and one block covers the whole pass
/// without reading the weights twice on five to seven tokens.
const NARROW: Cut = Cut {
    tile: [4, 8],
    warps: [4, 1],
    resident: 2,
    ahead: 0,
    min_tokens: 5,
};

/// The cut of three or four tokens. One block covers both counts so three-token decode verify passes read
/// every weight matrix once instead of twice, with two resident blocks per multiprocessor.
const NARROW4: Cut = Cut {
    tile: [4, 4],
    warps: [4, 1],
    resident: 2,
    ahead: 0,
    min_tokens: 3,
};

/// The cut of up to two tokens.
const NARROW2: Cut = Cut {
    tile: [4, 2],
    warps: [4, 1],
    resident: 2,
    ahead: 0,
    min_tokens: 2,
};

/// The fewest tokens of the blocks that share a program, which a matrix has one of for each entry. A block takes the first that
/// it fills.
pub const BLOCKS: [u32; 5] = [17, 9, 5, 3, 2];

impl Cut {
    /// The cut of a block of `tokens`.
    const fn of(_ggml: u32, tokens: u32) -> Self {
        match tokens {
            0..=2 => NARROW2,
            3..=4 => NARROW4,
            5..=8 => NARROW,
            9..=16 => CUT,
            _ => WIDE32,
        }
    }

    /// The same cut as a target reads an encoding. The memory of the GB10 answers these faster where the second cache was asked
    /// a turn before the first: 2 to 32 tokens of a matrix of 4,608 or 9,216 rows took 6 to 18 % less. IQ4_XS and the
    /// encodings without blocks do not gain.
    fn ahead(self, target: Target, ggml: u32) -> Self {
        let ahead = match (target, ggml) {
            (Target::Sm121a, 8 | 12..=14) => 1,
            _ => 0,
        };
        Self { ahead, ..self }
    }

    /// The same cut for an axis that may be shorter than its tile. Rows shrink to the widest power of
    /// two that fits; tokens keep a clamped partial tile when `tokens >= min_tokens`.
    fn fit(self, axes: [u32; 2]) -> Option<Self> {
        let [rows, tokens] = axes;
        if rows < 2 || tokens == 0 {
            return None;
        }
        let mut cut = self;
        if rows < cut.tile[0] {
            cut.tile[0] = 1 << rows.ilog2();
            cut.warps[0] = 1;
        }
        if tokens < cut.min_tokens {
            cut.tile[1] = 1 << tokens.ilog2();
            cut.min_tokens = cut.tile[1];
            cut.warps[1] = 1;
        }
        Some(cut)
    }

    /// The blocks that share the longer input's lines start together ([`tokens_shared`]), so it is read once.
    fn launch(self, [rows, tokens]: [u32; 2]) -> LaunchConfig {
        let [row_warps, token_warps] = self.warps;
        let mut grid = [
            tokens.div_ceil(self.tile[1] * token_warps),
            rows.div_ceil(self.tile[0] * row_warps),
            1,
        ];
        if tokens_shared([rows, tokens]) {
            grid.swap(0, 1);
        }
        LaunchConfig {
            grid,
            block: [32, token_warps, row_warps],
            dynamic_shared_bytes: 0,
        }
    }
}

/// Whether the blocks that share tokens run next to each other over the grid, along x, and not those that share rows. The
/// activations of 2,048 tokens pass the second cache, and a router's 512 rows do not: with its rows shared, each of its
/// sixteen blocks of rows read all activations from memory again. The program asks the same of its launch.
const fn tokens_shared([rows, tokens]: [u32; 2]) -> bool {
    tokens > rows
}

/// Bytes of 256 columns and the alignment of a matrix, for the encodings the published Nano files give
/// the coordinator.
fn encoding(ggml: u32) -> Option<(u32, u64)> {
    match ggml {
        0 => Some((1024, 8)),
        8 => Some((272, 2)),
        12 => Some((144, 16)),
        13 => Some((176, 16)),
        14 => Some((210, 2)),
        23 => Some((136, 8)),
        30 => Some((512, 4)),
        _ => None,
    }
}

/// Whether [`prefill_product`] has a program for an encoding.
pub fn reads(ggml: u32) -> bool {
    encoding(ggml).is_some()
}

fn row_bytes(ggml: u32, width: u32) -> Option<u32> {
    if width == 0 || width > WIDEST || !width.is_multiple_of(TURN) {
        return None;
    }
    let (turn, _) = encoding(ggml)?;
    Some(width / TURN * turn)
}

/// The launch over `rows` and `tokens`. The byte counts are those of the whole matrix, the input block and
/// the output block, and each must be exact.
pub fn prefill_grid(
    ggml: u32,
    width: u32,
    [rows, tokens]: [u32; 2],
    bytes: [u64; 3],
) -> Option<LaunchConfig> {
    let stride = row_bytes(ggml, width)?;
    let launch = Cut::of(ggml, tokens)
        .fit([rows, tokens])?
        .launch([rows, tokens]);
    if launch.grid[1] > MOST_ROW_BLOCKS || tokens > i32::MAX as u32 {
        return None;
    }
    let [m, n] = [u64::from(rows), u64::from(tokens)];
    let exact = [m * u64::from(stride), n * u64::from(4 * width), 4 * m * n];
    (bytes == exact).then_some(launch)
}

/// Whether three device ranges, each an address and a byte count in binding order, are aligned for the
/// program and the output overlaps neither source.
pub fn prefill_views(ggml: u32, views: [(u64, u64); 3]) -> bool {
    let Some((_, step)) = encoding(ggml) else {
        return false;
    };
    let [weights, input, out] = views;
    let Some(end) = out.0.checked_add(out.1) else {
        return false;
    };
    let apart = |(at, bytes): (u64, u64)| {
        at.checked_add(bytes)
            .is_some_and(|last| last <= out.0 || end <= at)
    };
    weights.0.is_multiple_of(step)
        && input.0.is_multiple_of(8)
        && out.0.is_multiple_of(4)
        && apart(weights)
        && apart(input)
}

/// The program of one coordinator matrix over a prompt block, and its launch. `activate` belongs to the up
/// projections alone. The program depends on the tokens only through the entry of [`BLOCKS`] they fill, so a caller keeps
/// it and asks [`prefill_grid`] for the launch of another block.
/// # Errors
/// An encoding, shape or byte count outside the contract, or invalid PTX.
pub fn prefill_product(
    target: Target,
    ggml: u32,
    width: u32,
    axes: [u32; 2],
    bytes: [u64; 3],
    activate: bool,
) -> Result<(PtxKernel, LaunchConfig), EmitError> {
    let invalid = EmitError::BadOperand("invalid Nano prompt block");
    let (Some(launch), Some(cut)) = (
        prefill_grid(ggml, width, axes, bytes),
        Cut::of(ggml, axes[1]).fit(axes),
    ) else {
        return Err(invalid);
    };
    let cut = cut.ahead(target, ggml);
    Ok((
        program(target, ggml, width, cut, [1, u32::from(activate)])?,
        launch,
    ))
}

/// The launch over a few `tokens` of the matrices with so many `rows` each, and the block that each of them starts at. The views
/// of every matrix are those that [`prefill_grid`] asks for.
pub fn prefill_parts_grid(
    ggml: u32,
    width: u32,
    rows: &[u32],
    tokens: u32,
) -> Option<(LaunchConfig, Vec<u32>)> {
    row_bytes(ggml, width)?;
    if !(2..=MOST_PARTS).contains(&rows.len()) || !(2..=MOST_SHARED).contains(&tokens) {
        return None;
    }
    let whole = Cut::of(ggml, tokens);
    let cut = whole.fit([whole.tile[0], tokens])?;
    let mut starts = Vec::with_capacity(rows.len());
    let mut blocks = 0_u32;
    for &rows in rows {
        // a matrix below a tile would need a program of its own
        if whole.fit([rows, tokens])? != cut {
            return None;
        }
        starts.push(blocks);
        blocks = blocks.checked_add(rows.div_ceil(cut.tile[0] * cut.warps[0]))?;
    }
    let [row_warps, token_warps] = cut.warps;
    let launch = LaunchConfig {
        grid: [tokens.div_ceil(cut.tile[1] * token_warps), blocks, 1],
        block: [32, token_warps, row_warps],
        dynamic_shared_bytes: 0,
    };
    (blocks <= MOST_ROW_BLOCKS).then_some((launch, starts))
}

/// The program of [`prefill_product`] over several matrices at once. It depends on the number of matrices and on the entry of
/// [`BLOCKS`] that the tokens fill, and no more.
/// # Errors
/// What [`prefill_parts_grid`] refuses, or invalid PTX.
pub fn prefill_parts(
    target: Target,
    ggml: u32,
    width: u32,
    rows: &[u32],
    tokens: u32,
) -> Result<PtxKernel, EmitError> {
    let whole = Cut::of(ggml, tokens);
    let cut = whole.fit([whole.tile[0], tokens]);
    let grid = prefill_parts_grid(ggml, width, rows, tokens);
    let (Some(cut), Some(_)) = (cut, grid) else {
        return Err(EmitError::BadOperand("invalid Nano matrices of a launch"));
    };
    let parts = rows.len() as u32;
    program(target, ggml, width, cut.ahead(target, ggml), [parts, 0])
}

/// The matrix that a block of a launch over several works on.
struct Part {
    weights: Reg,
    out: Reg,
    rows: Reg,
    /// The block's place among those of its matrix.
    block: Reg,
}

impl Part {
    fn of(k: &mut KernelBuilder, parts: u32) -> Result<Self, EmitError> {
        let part = Self {
            weights: k.ld_param("weights")?,
            out: k.ld_param("out")?,
            rows: k.ld_param("rows")?,
            block: k.reg(RegClass::B32),
        };
        let [at, first] = std::array::from_fn(|_| k.reg(RegClass::B32));
        let p = k.reg(RegClass::Pred);
        k.line(format!("mov.u32 {at}, %ctaid.y;"));
        k.line(format!("mov.b32 {first}, 0;"));
        for i in 1..parts {
            let start = k.ld_param(&format!("start{i}"))?;
            k.line(format!("setp.ge.u32 {p}, {at}, {start};"));
            k.line(format!("selp.b32 {first}, {start}, {first}, {p};"));
            for (own, name) in [(part.weights, "weights"), (part.out, "out")] {
                let next = k.ld_param(&format!("{name}{i}"))?;
                k.line(format!("selp.b64 {own}, {next}, {own}, {p};"));
            }
            let next = k.ld_param(&format!("rows{i}"))?;
            k.line(format!(
                "selp.b32 {}, {next}, {}, {p};",
                part.rows, part.rows
            ));
        }
        k.line(format!("sub.u32 {}, {at}, {first};", part.block));
        Ok(part)
    }
}

// The warp's tile on one axis: the axis length, the first line the tile owns and the first line it reads.
// The two differ only in a last tile that would pass the end.
fn origin(
    k: &mut KernelBuilder,
    cut: Cut,
    axis: usize,
    part: Option<&Part>,
) -> Result<[Reg; 3], EmitError> {
    let rows = match part {
        Some(part) => part.rows,
        None => k.ld_param("rows")?,
    };
    let tokens = k.ld_param("tokens")?;
    // where the blocks of the axis run over the grid as [`tokens_shared`] has them, and where otherwise
    let (lines, warp, [shared, apart]) = [(rows, "z", ["x", "y"]), (tokens, "y", ["y", "x"])][axis];
    let (tile, warps) = (cut.tile[axis], cut.warps[axis]);
    let [own, first] = std::array::from_fn(|_| k.reg(RegClass::B32));
    match part {
        // the rows of several matrices always run along y
        Some(part) if axis == 0 => k.line(format!("mov.b32 {own}, {};", part.block)),
        Some(_) => k.line(format!("mov.u32 {own}, %ctaid.x;")),
        None => {
            let tokens_run = k.reg(RegClass::Pred);
            k.line(format!("setp.gt.u32 {tokens_run}, {tokens}, {rows};"));
            k.line(format!("mov.u32 {own}, %ctaid.{shared};"));
            k.line(format!("mov.u32 {first}, %ctaid.{apart};"));
            k.line(format!("selp.b32 {own}, {own}, {first}, {tokens_run};"))
        }
    };
    k.line(format!("mov.u32 {first}, %tid.{warp};"));
    k.line(format!("mad.lo.u32 {own}, {own}, {warps}, {first};"));
    k.line(format!("mul.lo.u32 {own}, {own}, {tile};"));
    if axis == 1 && cut.min_tokens < cut.tile[1] {
        let short = k.reg(RegClass::Pred);
        k.line(format!("setp.lt.u32 {short}, {lines}, {tile};"));
        k.line(format!("sub.u32 {first}, {lines}, {tile};"));
        k.line(format!("selp.b32 {first}, 0, {first}, {short};"));
        k.line(format!("min.u32 {first}, {first}, {own};"));
    } else {
        k.line(format!("sub.u32 {first}, {lines}, {tile};"));
        k.line(format!("min.u32 {first}, {first}, {own};"));
    }
    Ok([lines, own, first])
}

// The lane's pair of neighbouring columns and its half of the warp.
fn place(k: &mut KernelBuilder) -> [Reg; 2] {
    let [pair, half] = std::array::from_fn(|_| k.reg(RegClass::B32));
    k.line(format!("mov.u32 {half}, %tid.x;"));
    k.line(format!("and.b32 {pair}, {half}, 15;"));
    k.line(format!("shr.u32 {half}, {half}, 4;"));
    [pair, half]
}

// One byte of a word as an FP32 integer less a bias. The byte becomes the low mantissa bits of 2^23, and
// one exact subtraction leaves the integer.
fn byte_value(k: &mut KernelBuilder, word: Reg, byte: u32, bias: u32) -> Reg {
    let value = k.reg(RegClass::F32);
    let select = 0x7650 + byte;
    k.line(format!(
        "prmt.b32 {value}, {word}, 0x4b000000, 0x{select:04x};"
    ));
    let shift = 0xcb00_0000_u32 + bias;
    k.line(format!("add.rn.f32 {value}, {value}, 0f{shift:08x};"));
    value
}

// The first or second half of a word as FP32.
fn factor(k: &mut KernelBuilder, word: Reg, high: bool) -> Reg {
    let halves: [Reg; 2] = std::array::from_fn(|_| k.reg(RegClass::B16));
    let value = k.reg(RegClass::F32);
    k.line(format!("mov.b32 {{{}, {}}}, {word};", halves[0], halves[1]));
    k.line(format!(
        "cvt.f32.f16 {value}, {};",
        halves[usize::from(high)]
    ));
    value
}

/// Registers of one row of the tile. They hold what several groups of 32 columns share, except `raw`,
/// which holds the fields of one group.
struct Row {
    offset: u32,
    factors: Vec<Reg>,
    words: Vec<Reg>,
    planes: Vec<Reg>,
    raw: Vec<Reg>,
}

/// Where a lane reads: its first row, its pair of columns there, and what differs between the first and
/// last 16 columns of a group. That is the address of a Q6_K scale or the shift to an IQ4_XS nibble.
#[derive(Clone, Copy)]
struct Place {
    row: Reg,
    pair: Reg,
    side: Reg,
}

fn load(k: &mut KernelBuilder, kind: &str, class: RegClass, at: Reg, offset: u32) -> Reg {
    let value = k.reg(class);
    k.line(format!("ld.global.{kind} {value}, [{at}+{offset}];"));
    value
}

/// The words by which a lane asks for the lines of a turn before its warp needs them.
struct Near {
    /// The lane's first place in the matrix and in the activations, each with the bytes of a turn there.
    starts: Vec<(Reg, u32)>,
    /// Which start a place counts from, its offset, the type of its load and the register that takes the word.
    places: Vec<(usize, u32, &'static str, Reg)>,
}

impl Near {
    // `row` is the first row of the lane's half warp and `x` the first token of the tile, both at column zero.
    // `last_tok` is the greatest valid token offset from `x` when `cut.min_tokens < cut.tile[1]`.
    fn new(
        k: &mut KernelBuilder,
        ggml: u32,
        cut: Cut,
        width: u32,
        [row, x, pair]: [Reg; 3],
        last_tok: Option<Reg>,
    ) -> Option<Self> {
        let (turn, step) = encoding(ggml)?;
        let stride = row_bytes(ggml, width)?;
        let held = cut.tile[0] / 2;
        let weights = k.reg(RegClass::B64);
        let t = k.reg(RegClass::B32);
        let mut starts = vec![(weights, turn)];
        let mut places = Vec::new();
        // A turn that is not whole sectors may reach one more, where its last word lies. The rounding leaves
        // every such encoding a lane for that word.
        let sectors = turn.div_ceil(SECTOR).next_power_of_two();
        let (kind, last) = if step < 4 {
            ("u16", turn - 2)
        } else {
            ("u32", turn - 4)
        };
        k.line(format!("and.b32 {t}, {pair}, {};", sectors.min(16) - 1));
        k.line(format!("mul.lo.u32 {t}, {t}, {SECTOR};"));
        k.line(format!("min.u32 {t}, {t}, {last};"));
        k.line(format!("mad.wide.u32 {weights}, {t}, 1, {row};"));
        // Every turn has over 128 bytes, so 16 lanes cover two rows at most.
        let rows = if sectors == 8 && held > 1 { 2 } else { 1 };
        if rows == 2 {
            k.line(format!("shr.u32 {t}, {pair}, 3;"));
            k.line(format!("mad.wide.u32 {weights}, {t}, {stride}, {weights};"));
        }
        for first in (0..held).step_by(rows) {
            for part in 0..sectors.div_ceil(16) {
                let offset = first * stride + part * 16 * SECTOR;
                places.push((0, offset, kind, k.reg(RegClass::B32)));
            }
        }
        // The row tiles of a block read the same tokens, so each asks for its share of them.
        let share = 1_u32 << cut.warps[0].min(cut.tile[1]).ilog2();
        let [own_warp, lane_x] = std::array::from_fn(|_| k.reg(RegClass::B32));
        k.line(format!("mov.u32 {own_warp}, %tid.z;"));
        k.line(format!("and.b32 {own_warp}, {own_warp}, {};", share - 1));
        k.line(format!("mov.u32 {lane_x}, %tid.x;"));
        let mut plain_input: Option<usize> = None;
        for token in (0..cut.tile[1]).step_by(share as usize) {
            if let Some(last_tok) = last_tok.filter(|_| token + share > cut.min_tokens) {
                let inputs = k.reg(RegClass::B64);
                k.line(format!("add.u32 {t}, {own_warp}, {token};"));
                k.line(format!("min.u32 {t}, {t}, {last_tok};"));
                k.line(format!("mad.wide.u32 {inputs}, {t}, {}, {x};", 4 * width));
                k.line(format!(
                    "mad.wide.u32 {inputs}, {lane_x}, {SECTOR}, {inputs};"
                ));
                let idx = starts.len();
                starts.push((inputs, 4 * TURN));
                places.push((idx, 0, "u32", k.reg(RegClass::B32)));
            } else {
                let idx = *plain_input.get_or_insert_with(|| {
                    let inputs = k.reg(RegClass::B64);
                    k.line(format!(
                        "mad.wide.u32 {inputs}, {own_warp}, {}, {x};",
                        4 * width
                    ));
                    k.line(format!(
                        "mad.wide.u32 {inputs}, {lane_x}, {SECTOR}, {inputs};"
                    ));
                    let idx = starts.len();
                    starts.push((inputs, 4 * TURN));
                    idx
                });
                places.push((idx, token * 4 * width, "u32", k.reg(RegClass::B32)));
            }
        }
        Some(Self { starts, places })
    }

    // Load the lane's words of the turn that lies `turns` behind its pointers.
    fn ask(&self, k: &mut KernelBuilder, guard: &str, turns: u32) {
        for &(start, offset, kind, word) in &self.places {
            let (at, turn) = self.starts[start];
            let offset = offset + turns * turn;
            k.line(format!("{guard}ld.global.{kind} {word}, [{at}+{offset}];"));
        }
    }

    // Ask the second cache for the lane's share of the weights of that turn.
    fn fetch(&self, k: &mut KernelBuilder, guard: &str, turns: u32) {
        for &(start, offset, ..) in self.places.iter().filter(|place| place.0 == 0) {
            let (at, turn) = self.starts[start];
            let offset = offset + turns * turn;
            k.line(format!("{guard}prefetch.global.L2 [{at}+{offset}];"));
        }
    }
}

// Read the factors that groups `g` and later share. Q4_K and Q5_K do so twice a turn, since the scales of
// all eight groups would hold twice the registers.
fn header(k: &mut KernelBuilder, ggml: u32, at: Place, g: u32, row: &mut Row) {
    let offset = row.offset;
    row.factors.clear();
    row.words.clear();
    match ggml {
        12 | 13 => {
            let [d, scales, minima, tails] = std::array::from_fn(|_| k.reg(RegClass::B32));
            k.line(format!(
                "ld.global.v4.b32 {{{d}, {scales}, {minima}, {tails}}}, [{}+{offset}];",
                at.row
            ));
            let [scale, minimum] = [false, true].map(|high| factor(k, d, high));
            k.line(format!("neg.f32 {minimum}, {minimum};"));
            row.factors.extend([scale, minimum]);
            // Six bits a group, a byte each. The last four groups keep their top two bits above the first
            // four groups' fields and their low four in the last word.
            for (i, field) in [scales, minima].into_iter().enumerate() {
                let six = k.reg(RegClass::B32);
                if g == 0 {
                    k.line(format!("and.b32 {six}, {field}, 0x3f3f3f3f;"));
                } else {
                    let top = k.reg(RegClass::B32);
                    k.line(format!("shr.u32 {top}, {field}, 2;"));
                    k.line(format!("and.b32 {top}, {top}, 0x30303030;"));
                    k.line(format!("shr.u32 {six}, {tails}, {};", 4 * i));
                    k.line(format!("and.b32 {six}, {six}, 0x0f0f0f0f;"));
                    k.line(format!("or.b32 {six}, {six}, {top};"));
                }
                row.words.push(six);
            }
        }
        14 => {
            let half = load(k, "b16", RegClass::B16, at.row, offset + 208);
            let d = k.reg(RegClass::F32);
            k.line(format!("cvt.f32.f16 {d}, {half};"));
            row.factors.push(d);
        }
        _ => {
            let [d, scales] = std::array::from_fn(|_| k.reg(RegClass::B32));
            k.line(format!(
                "ld.global.v2.b32 {{{d}, {scales}}}, [{}+{offset}];",
                at.row
            ));
            row.factors.push(factor(k, d, false));
            row.words.extend([scales, d]);
        }
    }
}

// Read what a row needs from group `g` on: a code plane at the first group that uses it, and the fields
// of the group itself.
fn group(k: &mut KernelBuilder, ggml: u32, at: Place, g: u32, row: &mut Row) {
    let offset = row.offset;
    row.raw.clear();
    match ggml {
        0 => {
            let [a, b] = std::array::from_fn(|_| k.reg(RegClass::F32));
            let place = offset + 128 * g;
            k.line(format!(
                "ld.global.v2.f32 {{{a}, {b}}}, [{}+{place}];",
                at.pair
            ));
            row.raw.extend([a, b]);
        }
        30 => {
            let bits = load(k, "u32", RegClass::B32, at.pair, offset + 64 * g);
            row.raw.push(bits);
        }
        8 => {
            let block = offset + 34 * g;
            let scale = load(k, "b16", RegClass::B16, at.row, block);
            let codes = load(k, "u16", RegClass::B32, at.pair, block + 2);
            row.raw.extend([scale, codes]);
        }
        23 => {
            let codes = load(k, "u16", RegClass::B32, at.pair, offset + 8 + 16 * g);
            row.raw.extend([codes, at.side]);
        }
        12 | 13 => {
            if g == 0 && ggml == 13 {
                let top = load(k, "u16", RegClass::B32, at.pair, offset + 16);
                row.planes = vec![top];
            }
            if g.is_multiple_of(2) {
                let first = if ggml == 13 { 48 } else { 16 };
                let low = load(k, "u16", RegClass::B32, at.pair, offset + first + 16 * g);
                row.planes.truncate(usize::from(ggml == 13));
                row.planes.push(low);
            }
        }
        _ => {
            if g.is_multiple_of(4) {
                row.planes = [128 + 8 * g, 16 * g, 16 * g + 32]
                    .map(|plane| load(k, "u16", RegClass::B32, at.pair, offset + plane))
                    .to_vec();
            }
            let scale = load(k, "s8", RegClass::B32, at.side, offset + 192 + 2 * g);
            row.raw.push(scale);
        }
    }
}

// The lane's two Q4_K or Q5_K codes of group `g`, a byte each: a nibble of the low plane and, above it in a
// Q5_K code, one bit of the top plane.
fn codes(k: &mut KernelBuilder, ggml: u32, g: u32, row: &Row) -> Reg {
    let low = row.planes[usize::from(ggml == 13)];
    let codes = k.reg(RegClass::B32);
    k.line(format!("shr.u32 {codes}, {low}, {};", g % 2 * 4));
    k.line(format!("and.b32 {codes}, {codes}, 0x0f0f;"));
    if ggml == 12 {
        return codes;
    }
    let top = k.reg(RegClass::B32);
    if g < 4 {
        k.line(format!("shl.b32 {top}, {}, {};", row.planes[0], 4 - g));
    } else {
        k.line(format!("shr.u32 {top}, {}, {};", row.planes[0], g - 4));
    }
    k.line(format!("and.b32 {top}, {top}, 0x1010;"));
    k.line(format!("or.b32 {codes}, {codes}, {top};"));
    codes
}

// The lane's four Q6_K codes of groups `g` and `g + 1`, `g` even, a byte each in group order. Two groups keep
// their low nibbles at one height of two planes and their top bits side by side in a third. The first call
// for four groups packs the planes into two words that have the bits of both groups at one height too. Then
// one shift and one select make four codes.
fn six_bit_codes(k: &mut KernelBuilder, g: u32, row: &mut Row) -> Reg {
    let [shifted, codes] = std::array::from_fn(|_| k.reg(RegClass::B32));
    if g.is_multiple_of(4) {
        let [low, tops] = std::array::from_fn(|_| k.reg(RegClass::B32));
        let (top, first, second) = (row.planes[0], row.planes[1], row.planes[2]);
        k.line(format!("prmt.b32 {low}, {first}, {second}, 0x5410;"));
        // The upper half has the third plane two bits lower. The mask keeps one group's pair in each nibble.
        k.line(format!("shl.b32 {tops}, {top}, 14;"));
        k.line(format!("lop3.b32 {tops}, {tops}, {top}, 0x33333333, 0xa8;"));
        row.planes = vec![low, tops];
        k.line(format!("shl.b32 {shifted}, {tops}, 4;"));
        k.line(format!(
            "lop3.b32 {codes}, {low}, 0x0f0f0f0f, {shifted}, 0xe2;"
        ));
    } else {
        let (low, tops) = (row.planes[0], row.planes[1]);
        k.line(format!("shr.u32 {shifted}, {low}, 4;"));
        k.line(format!(
            "lop3.b32 {codes}, {shifted}, 0x0f0f0f0f, {tops}, 0xe2;"
        ));
    }
    codes
}

// The IQ4_NL values of a nibble in each byte of `codes`, a byte each and 128 too large.
fn lookup(k: &mut KernelBuilder, codes: Reg, shift: Reg) -> Reg {
    let book = IQ4_NL_VALUES.map(|value| value.cast_unsigned() ^ 0x80);
    let [code, select, first, last] = std::array::from_fn(|_| k.reg(RegClass::B32));
    k.line(format!("shr.u32 {code}, {codes}, {shift};"));
    k.line(format!("and.b32 {code}, {code}, 0x0f0f;"));
    // The second nibble moves next to the first.
    k.line(format!("shr.u32 {select}, {code}, 4;"));
    k.line(format!("or.b32 {code}, {code}, {select};"));
    k.line(format!("and.b32 {select}, {code}, 0x77;"));
    for (half, picked) in [first, last].into_iter().enumerate() {
        let word = |at: usize| u32::from_le_bytes(std::array::from_fn(|i| book[at + i]));
        let [low, high] = [word(8 * half), word(8 * half + 4)];
        k.line(format!(
            "prmt.b32 {picked}, 0x{low:08x}, 0x{high:08x}, {select};"
        ));
    }
    // Bit three of each nibble picks between the two halves of the book.
    k.line(format!("shr.u32 {select}, {code}, 1;"));
    k.line(format!("and.b32 {select}, {select}, 0x44;"));
    k.line(format!("or.b32 {select}, {select}, 0x10;"));
    k.line(format!("prmt.b32 {first}, {first}, {last}, {select};"));
    first
}

// The FP32 weights of the lane's two columns in group `g`.
fn weights(k: &mut KernelBuilder, ggml: u32, g: u32, row: &mut Row) -> [Reg; 2] {
    let scaled = |k: &mut KernelBuilder, word: Reg, bytes: [u32; 2], bias: u32, scale: Reg| {
        bytes.map(|byte| {
            let value = byte_value(k, word, byte, bias);
            k.line(format!("mul.rn.f32 {value}, {value}, {scale};"));
            value
        })
    };
    match ggml {
        0 => [row.raw[0], row.raw[1]],
        30 => ["shl.b32", "and.b32"].map(|cut| {
            let bits = k.reg(RegClass::B32);
            let value = k.reg(RegClass::F32);
            let by = if cut == "shl.b32" { "16" } else { "0xffff0000" };
            k.line(format!("{cut} {bits}, {}, {by};", row.raw[0]));
            k.line(format!("mov.b32 {value}, {bits};"));
            value
        }),
        8 => {
            let scale = k.reg(RegClass::F32);
            k.line(format!("cvt.f32.f16 {scale}, {};", row.raw[0]));
            let codes = row.raw[1];
            k.line(format!("xor.b32 {codes}, {codes}, 0x8080;"));
            scaled(k, codes, [0, 1], 128, scale)
        }
        12 | 13 => {
            let [scale, offset] = [0, 1].map(|i| {
                let value = byte_value(k, row.words[i], g % 4, 0);
                k.line(format!("mul.rn.f32 {value}, {value}, {};", row.factors[i]));
                value
            });
            let codes = codes(k, ggml, g, row);
            [0, 1].map(|byte| {
                let value = byte_value(k, codes, byte, 0);
                k.line(format!("fma.rn.f32 {value}, {value}, {scale}, {offset};"));
                value
            })
        }
        _ => {
            let multiplier = if ggml == 14 {
                row.raw[0]
            } else {
                let [low, high] = std::array::from_fn(|_| k.reg(RegClass::B32));
                k.line(format!("bfe.u32 {low}, {}, {}, 4;", row.words[0], 4 * g));
                k.line(format!(
                    "bfe.u32 {high}, {}, {}, 2;",
                    row.words[1],
                    16 + 2 * g
                ));
                k.line(format!("mad.lo.u32 {low}, {high}, 16, {low};"));
                k.line(format!("sub.s32 {low}, {low}, 32;"));
                low
            };
            let scale = k.reg(RegClass::F32);
            k.line(format!("cvt.rn.f32.s32 {scale}, {multiplier};"));
            k.line(format!("mul.rn.f32 {scale}, {scale}, {};", row.factors[0]));
            if ggml == 14 {
                // The codes of an odd group came with those of the group before it.
                if g.is_multiple_of(2) {
                    row.words = vec![six_bit_codes(k, g, row)];
                }
                let first = g % 2 * 2;
                scaled(k, row.words[0], [first, first + 1], 32, scale)
            } else {
                let values = lookup(k, row.raw[0], row.raw[1]);
                scaled(k, values, [0, 1], 128, scale)
            }
        }
    }
}

// Add the partner's sum at a lane distance.
fn meet(k: &mut KernelBuilder, sum: Reg, sent: Reg, distance: u32) {
    let other = k.reg(RegClass::F32);
    k.line(format!(
        "shfl.sync.bfly.b32 {sent}, {sent}, {distance}, 0x1f, 0xffffffff;"
    ));
    k.line(format!("mov.b32 {other}, {sent};"));
    k.line(format!("add.rn.f32 {sum}, {sum}, {other};"));
}

// Finish the column sums. While more than one line is left, a shuffle serves two: a lane keeps the half of
// the lines that its bit names and sends its share of the other half. The answer is the lane's finished
// lines in order.
fn finish_sums(k: &mut KernelBuilder, mut sums: Vec<[Reg; 2]>, pair: Reg) -> Vec<Reg> {
    let sent = k.reg(RegClass::B32);
    let upper = k.reg(RegClass::Pred);
    for distance in [8, 4, 2, 1] {
        let rest = sums.split_off(sums.len().div_ceil(2));
        if rest.is_empty() {
            for &sum in sums.iter().flatten() {
                k.line(format!("mov.b32 {sent}, {sum};"));
                meet(k, sum, sent, distance);
            }
            continue;
        }
        k.line(format!("and.b32 {sent}, {pair}, {distance};"));
        k.line(format!("setp.ne.u32 {upper}, {sent}, 0;"));
        for (&a, &b) in sums.iter().flatten().zip(rest.iter().flatten()) {
            k.line(format!("selp.b32 {sent}, {a}, {b}, {upper};"));
            k.line(format!("selp.f32 {a}, {b}, {a}, {upper};"));
            meet(k, a, sent, distance);
        }
    }
    sums.into_iter()
        .map(|[first, second]| {
            k.line(format!("add.rn.f32 {first}, {first}, {second};"));
            first
        })
        .collect()
}

// The bounded squared ReLU of `nano_up`, bit for bit: its divisor lies between one and two, where no division needs its
// slow road.
pub(super) fn activated(k: &mut KernelBuilder, sum: Reg) {
    let [a, b, z] = std::array::from_fn(|_| k.reg(RegClass::F32));
    let p = k.reg(RegClass::Pred);
    k.line(format!("max.NaN.f32 {sum}, {sum}, 0f00000000;"));
    k.line(format!("mul.rn.f32 {sum}, {sum}, 0f3d800000;"));
    k.line(format!("setp.lt.f32 {p}, {sum}, 0f3e800000;"));
    k.line(format!("mul.rn.f32 {z}, {sum}, {sum};"));
    k.line(format!("fma.rn.f32 {a}, {z}, 0f3cb327a4, 0fbd5d0dd1;"));
    k.line(format!("fma.rn.f32 {a}, {a}, {z}, 0f3e088889;"));
    k.line(format!("fma.rn.f32 {a}, {a}, {z}, 0fbeaaaaab;"));
    k.line(format!("fma.rn.f32 {a}, {a}, {z}, 0f3f800000;"));
    k.line(format!("mul.rn.f32 {a}, {a}, {sum};"));
    k.line(format!("mul.rn.f32 {b}, {sum}, 0fc038aa3b;"));
    k.line(format!("ex2.approx.f32 {b}, {b};"));
    k.line(format!("sub.rn.f32 {z}, 0f3f800000, {b};"));
    k.line(format!("add.rn.f32 {b}, 0f3f800000, {b};"));
    let turn = reciprocal(k, b);
    let b = quotient(k, z, b, turn);
    k.line(format!("selp.f32 {sum}, {a}, {b}, {p};"));
    k.line(format!("mul.rn.f32 {sum}, {sum}, 0f41800000;"));
    k.line(format!("mul.rn.f32 {sum}, {sum}, {sum};"));
}

fn program(
    target: Target,
    ggml: u32,
    width: u32,
    cut: Cut,
    [parts, activate]: [u32; 2],
) -> Result<PtxKernel, EmitError> {
    let activate = activate == 1;
    let unsupported = EmitError::BadOperand("Nano coordinator encoding");
    let (Some(stride), Some((turn, _))) = (row_bytes(ggml, width), encoding(ggml)) else {
        return Err(unsupported);
    };
    let [rows, tokens] = cut.tile;
    let held = rows / 2;
    let up = if activate { "_up" } else { "" };
    let of = if parts > 1 {
        format!("_of{parts}")
    } else {
        String::new()
    };
    let name = format!("nano_prefill{up}_{ggml}_{width}_{rows}x{tokens}{of}");
    let mut builder = KernelBuilder::new(target, &name)?;
    let k = &mut builder;
    k.exact_block([32, cut.warps[1], cut.warps[0]])?;
    k.min_ctas(cut.resident);
    for name in ["weights", "input", "out"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["rows", "tokens"] {
        k.param(name, ArgKind::U32)?;
    }
    for i in 1..parts {
        for (name, kind) in [
            ("weights", ArgKind::Ptr),
            ("out", ArgKind::Ptr),
            ("rows", ArgKind::U32),
            ("start", ArgKind::U32),
        ] {
            k.param(&format!("{name}{i}"), kind)?;
        }
    }
    let part = (parts > 1).then(|| Part::of(k, parts)).transpose()?;

    // A tile past the end leaves. So does a program whose guaranteed minimum is wider than the axis,
    // which its launch never pairs. Neither has read anything yet.
    let [t, n] = std::array::from_fn(|_| k.reg(RegClass::B32));
    let p = k.reg(RegClass::Pred);
    let mut firsts = Vec::new();
    let mut last_tok = None;
    for axis in 0..2 {
        let [lines, own, first] = origin(k, cut, axis, part.as_ref())?;
        k.line(format!("setp.ge.u32 {p}, {own}, {lines};"));
        k.line(format!("@{p} ret;"));
        let least = if axis == 1 {
            cut.min_tokens
        } else {
            cut.tile[0]
        };
        k.line(format!("setp.lt.u32 {p}, {lines}, {least};"));
        k.line(format!("@{p} ret;"));
        if axis == 1 && cut.min_tokens < cut.tile[1] {
            let last = k.reg(RegClass::B32);
            k.line(format!("sub.u32 {last}, {lines}, {first};"));
            k.line(format!("sub.u32 {last}, {last}, 1;"));
            last_tok = Some(last);
        }
        firsts.push(first);
    }
    let [pair, half] = place(k);
    let row = match &part {
        Some(part) => part.weights,
        None => k.ld_param("weights")?,
    };
    let x = k.ld_param("input")?;
    k.line(format!("mad.lo.u32 {t}, {half}, {held}, {};", firsts[0]));
    k.line(format!("mad.wide.u32 {row}, {t}, {stride}, {row};"));
    k.line(format!(
        "mad.wide.u32 {x}, {}, {}, {x};",
        firsts[1],
        4 * width
    ));
    let near = Near::new(k, ggml, cut, width, [row, x, pair], last_tok).ok_or(unsupported)?;
    k.line(format!("mad.wide.u32 {x}, {pair}, 8, {x};"));
    let x_tails: Vec<Reg> = if let Some(last) = last_tok {
        (cut.min_tokens..tokens)
            .map(|tok| {
                let tail = k.reg(RegClass::B64);
                k.line(format!("min.u32 {t}, {last}, {tok};"));
                k.line(format!("mad.wide.u32 {tail}, {t}, {}, {x};", 4 * width));
                tail
            })
            .collect()
    } else {
        Vec::new()
    };
    let columns = k.reg(RegClass::B64);
    let pitch = match ggml {
        0 => 8,
        30 => 4,
        _ => 2,
    };
    let mut at = Place {
        row,
        pair: columns,
        side: row,
    };
    let mut moving = vec![columns];
    if !matches!(ggml, 0 | 30) {
        moving.push(row);
    }
    k.line(format!("mov.u32 {t}, {pair};"));
    if ggml == 14 {
        at.side = k.reg(RegClass::B64);
        k.line(format!("shr.u32 {n}, {pair}, 3;"));
        k.line(format!("mad.wide.u32 {}, {n}, 1, {row};", at.side));
        moving.push(at.side);
    }
    if ggml == 23 {
        // Sixteen bytes hold the first 16 columns in their low nibbles and the last 16 in their high ones.
        at.side = k.reg(RegClass::B32);
        k.line(format!("shr.u32 {}, {pair}, 3;", at.side));
        k.line(format!("shl.b32 {}, {}, 2;", at.side, at.side));
        k.line(format!("and.b32 {t}, {pair}, 7;"));
    }
    k.line(format!("mad.wide.u32 {columns}, {t}, {pitch}, {row};"));

    // Sums are in token order, then row order.
    let mut sums: Vec<[Reg; 2]> = Vec::new();
    for _ in 0..tokens * held {
        let pair: [Reg; 2] = std::array::from_fn(|_| k.reg(RegClass::F32));
        for sum in pair {
            k.line(format!("mov.b32 {sum}, 0;"));
        }
        sums.push(pair);
    }
    let mut tile: Vec<Row> = (0..held)
        .map(|i| Row {
            offset: i * stride,
            factors: Vec::new(),
            words: Vec::new(),
            planes: Vec::new(),
            raw: Vec::new(),
        })
        .collect();
    let seen = k.reg(RegClass::B32);
    k.line(format!("mov.b32 {seen}, 0;"));
    let ahead = cut.ahead.min(width / TURN);
    (0..ahead).for_each(|turn| near.fetch(k, "", turn));
    near.ask(k, "", 0);
    k.line(format!("mov.u32 {n}, {};", width / TURN));
    k.label("turn_loop")?;
    // Whether a turn lies behind this one.
    k.line(format!("sub.u32 {n}, {n}, 1;"));
    k.line(format!("setp.ne.u32 {p}, {n}, 0;"));
    if (1..width / TURN).contains(&ahead) {
        let reached = k.reg(RegClass::Pred);
        k.line(format!("setp.ge.u32 {reached}, {n}, {ahead};"));
        near.fetch(k, &format!("@{reached} "), ahead);
    }
    for g in 0u32..8 {
        let shared = match ggml {
            12 | 13 => g.is_multiple_of(4),
            14 | 23 => g == 0,
            _ => false,
        };
        if shared {
            for row in &mut tile {
                header(k, ggml, at, g, row);
            }
        }
        for row in &mut tile {
            group(k, ggml, at, g, row);
        }
        let mut decoded: Vec<[Reg; 2]> = Vec::new();
        let mut token = 0;
        for sums in sums.chunks((READ * held) as usize) {
            let mut inputs: Vec<[Reg; 2]> = Vec::new();
            for _ in 0..tokens.min(READ) {
                let [a, b] = std::array::from_fn(|_| k.reg(RegClass::F32));
                if token >= cut.min_tokens {
                    let tail = x_tails[(token - cut.min_tokens) as usize];
                    let place = 128 * g;
                    k.line(format!("ld.global.v2.f32 {{{a}, {b}}}, [{tail}+{place}];"));
                } else {
                    let place = token * 4 * width + 128 * g;
                    k.line(format!("ld.global.v2.f32 {{{a}, {b}}}, [{x}+{place}];"));
                }
                inputs.push([a, b]);
                token += 1;
            }
            // The weights serve every token of the tile.
            if decoded.is_empty() {
                decoded.extend(tile.iter_mut().map(|row| weights(k, ggml, g, row)));
            }
            for (input, sums) in inputs.iter().zip(sums.chunks(held as usize)) {
                for (weight, sum) in decoded.iter().zip(sums) {
                    for ((a, b), sum) in input.iter().zip(weight).zip(sum) {
                        k.line(format!("fma.rn.f32 {sum}, {a}, {b}, {sum};"));
                    }
                }
            }
        }
        if g == 0 {
            // The words of this turn were asked for a turn ago, so only the first turn waits for them.
            for (.., word) in &near.places {
                k.line(format!("or.b32 {seen}, {seen}, {word};"));
            }
            near.ask(k, &format!("@{p} "), 1);
        }
    }
    k.line(format!("add.u64 {x}, {x}, {};", 4 * TURN));
    for tail in x_tails {
        k.line(format!("add.u64 {tail}, {tail}, {};", 4 * TURN));
    }
    for pointer in moving {
        k.line(format!("add.u64 {pointer}, {pointer}, {turn};"));
    }
    for (pointer, turn) in near.starts {
        k.line(format!("add.u64 {pointer}, {pointer}, {turn};"));
    }
    k.line(format!("@{p} bra turn_loop;"));

    // The place is computed again, so no register holds it through the loop.
    let [pair, half] = place(k);
    let lines = tokens * held;
    let finished = finish_sums(k, sums, pair);
    let part = (parts > 1).then(|| Part::of(k, parts)).transpose()?;
    let [height, own_row, first_row] = origin(k, cut, 0, part.as_ref())?;
    let [count, own_token, first_token] = origin(k, cut, 1, part.as_ref())?;
    let y = match &part {
        Some(part) => part.out,
        None => k.ld_param("out")?,
    };
    k.line(format!(
        "mad.lo.u32 {first_row}, {half}, {held}, {first_row};"
    ));
    k.line(format!("shl.b32 {height}, {height}, 2;"));
    // The lane's first finished line. With fewer lines than column pairs, several lanes finish the same
    // one and the first of them stores it.
    let share = 16_u32.div_ceil(lines);
    let line = k.reg(RegClass::B32);
    if share == 1 {
        k.line(format!("mul.lo.u32 {line}, {pair}, {};", lines / 16));
    } else {
        k.line(format!("shr.u32 {line}, {pair}, {};", share.ilog2()));
    }
    // Zero under every launch, which only the host knows.
    k.line(format!("shr.u32 {t}, {count}, 31;"));
    k.line(format!("and.b32 {seen}, {seen}, {t};"));
    k.line(format!("add.u32 {line}, {line}, {seen};"));
    for (i, sum) in finished.into_iter().enumerate() {
        if activate {
            activated(k, sum);
        }
        let [row, token] = std::array::from_fn(|_| k.reg(RegClass::B32));
        let to = k.reg(RegClass::B64);
        k.line(format!("add.u32 {t}, {line}, {i};"));
        k.line(format!("shr.u32 {token}, {t}, {};", held.ilog2()));
        k.line(format!("add.u32 {token}, {token}, {first_token};"));
        k.line(format!("and.b32 {row}, {t}, {};", held - 1));
        k.line(format!("add.u32 {row}, {row}, {first_row};"));
        k.line(format!("mad.wide.u32 {to}, {token}, {height}, {y};"));
        k.line(format!("mad.wide.u32 {to}, {row}, 4, {to};"));
        k.line(format!("and.b32 {t}, {pair}, {};", share - 1));
        k.line(format!("setp.eq.u32 {p}, {t}, 0;"));
        k.line(format!("setp.ge.and.u32 {p}, {token}, {own_token}, {p};"));
        if cut.min_tokens < cut.tile[1] {
            k.line(format!("setp.lt.and.u32 {p}, {token}, {count}, {p};"));
        }
        k.line(format!("setp.ge.and.u32 {p}, {row}, {own_row}, {p};"));
        k.line(format!("@{p} st.global.f32 [{to}], {sum};"));
    }
    k.line("ret;");
    builder.finish()
}

#[cfg(test)]
mod tests;
