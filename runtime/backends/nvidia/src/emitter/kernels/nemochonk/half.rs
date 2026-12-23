// =============================================================================
// File: half.rs
// Description: Nano prompt products on the matrix units, FP16 operands and FP32 sums over the GGUF rows as stored.
// Example: let kernel = half_product(target, HalfForm::Dense, 3072, HalfOut::Plain)?;
// =============================================================================

//! `nano_prefill` keeps one FP32 chain a column and so runs on the scalar units. These programs run the same
//! matrices on `mma.m16n8k16`, four times as many products a cycle, and read the GGUF bytes where they lie: no
//! second copy of a weight and no other layout.
//!
//! **Numerics.** An activation is rounded once to FP16, to nearest even. A weight code is exact in FP16: a `Q8_0` code is
//! an integer below 2^8 and an MXFP4 code one of `0, 0.5, 1, 1.5, 2, 3, 4, 6` with a sign. One block of 32 columns is
//! two `mma` into one FP32 sum from zero, its first sixteen columns before its last sixteen, and the block's scale enters
//! with one FP32 `fma` into the output's running sum. Blocks follow each other in ascending order. So an output is a
//! function of its row and its token alone, whatever the block, the tile or the launch holds. The up projections apply
//! the instructions of `nano_up` to the finished sum and round it to FP16, which is what the down projection reads.
//!
//! **Fragments.** Lane `4 g + t` holds rows `g` and `g + 8` of its warp's sixteen and columns `4 t` to `4 t + 3` of each
//! half block. The order of the columns inside an `mma` differs from the matrix's, alike for both operands. An FP16 row
//! lies in that order ([`half_place`]), so a lane reads its eight values of a block at once.
//!
//! **Packets.** Dense: `weights`, `input` (`[tokens, columns]`, FP16), `out` (`[tokens, rows]`), `rows`, `tokens`. Routed:
//! `weights` (the bank), `input` (the descriptors of [`half_descriptors`], then the FP16 rows), `out` (a line a job) and
//! `rows` of one matrix.
//!
//! **Reading ahead.** A warp holds the bytes of the next four blocks while it multiplies the current four, so the
//! wait for memory lies behind that work. No shared memory, no barrier, no local memory.
//!
//! **Bounds.** The last tile of rows starts early enough to end with the matrix and stores only its own rows. A dense
//! launch reads whole tiles of tokens ([`half_dense_tokens`]) and a routed tile reads its last token again, and no token
//! past the last one is stored.

use crate::emitter::{EmitError, KernelBuilder, PtxKernel, Reg, RegClass};
use crate::kernel::{ArgKind, LaunchConfig, Target};

/// Rows of one warp, the height of an `mma`.
const ROWS: u32 = 16;
/// Tokens of one `mma`.
const MMA_TOKENS: u32 = 8;
/// Most blocks of 32 columns of one loop turn: 136 bytes of `Q8_0`, 68 of MXFP4, both whole words.
const TURN: u32 = 4;
/// Warps of a block, over consecutive rows. They read the same tokens.
const WARPS: u32 = 4;
/// Most `mma` widths of tokens of a routed tile.
const ROUTED_WIDE: u32 = 4;
/// Tokens of a routed tile.
pub const HALF_TILE_TOKENS: usize = (ROUTED_WIDE * MMA_TOKENS) as usize;
/// Descriptor bytes of a routed tile: the matrix's byte offset, the tokens, the first output line and a zero, then each
/// token's byte offset in the packet, all u32.
pub const HALF_TILE: usize = 16 + 4 * HALF_TILE_TOKENS;
/// Launch limit of a grid's second and third extents.
const MOST_BLOCKS: u32 = 65_535;

/// Which matrices a program reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HalfForm {
    /// One `Q8_0` matrix over consecutive tokens, `8 tiles` of them a block.
    Dense { tiles: u32 },
    /// Picked MXFP4 matrices of a bank, each over the tokens that picked it.
    Routed,
}

/// What a program stores of a finished sum.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HalfOut {
    /// The FP32 sum.
    Plain,
    /// `nano_up`'s activation of it, in FP16.
    Activated,
}

impl HalfOut {
    /// Bytes of one output.
    #[must_use]
    pub const fn bytes(self) -> u32 {
        match self {
            Self::Plain => 4,
            Self::Activated => 2,
        }
    }
}

impl HalfForm {
    /// Bytes of one block of 32 columns.
    const fn block(self) -> u32 {
        match self {
            Self::Dense { .. } => 34,
            Self::Routed => 17,
        }
    }

    /// Blocks of 32 columns of one loop turn. The widest tile multiplies as much in two as another in four, and the
    /// assembler would ask for more activations at once than its registers hold.
    const fn turn(self) -> u32 {
        match self {
            Self::Dense { tiles } if tiles > 4 => TURN / 2,
            _ => TURN,
        }
    }

    /// Bytes of one row, for whole turns alone.
    fn stride(self, columns: u32) -> Option<u32> {
        (columns > 0 && columns.is_multiple_of(32 * TURN) && columns <= 1 << 16)
            .then(|| columns / 32 * self.block())
    }
}

/// Tokens that a dense launch of `tiles` over `tokens` reads. Those behind the last may hold anything.
#[must_use]
pub const fn half_dense_tokens(tiles: u32, tokens: usize) -> usize {
    tokens.next_multiple_of((MMA_TOKENS * tiles) as usize)
}

/// The launch of a dense program of `tiles` over `rows` and `tokens`. `None` for a matrix of fewer than sixteen rows, or
/// for one whose activations do not fill the blocks of 32 that they are stored in.
#[must_use]
pub fn half_dense_grid(tiles: u32, out: HalfOut, [rows, tokens]: [u32; 2]) -> Option<LaunchConfig> {
    if out == HalfOut::Activated && !rows.is_multiple_of(32) {
        return None;
    }
    let grid = [
        tokens.div_ceil(MMA_TOKENS * tiles),
        rows.div_ceil(ROWS * WARPS),
        1,
    ];
    (rows >= ROWS && tokens > 0 && tokens <= i32::MAX as u32 && grid[1] <= MOST_BLOCKS).then_some(
        LaunchConfig {
            grid,
            block: [32, WARPS, 1],
            dynamic_shared_bytes: 0,
        },
    )
}

/// Jobs of one matrix that share a tile. Only neighbours do.
fn tiles(jobs: &[(usize, usize)]) -> impl Iterator<Item = &[(usize, usize)]> {
    jobs.chunk_by(|a, b| a.0 == b.0)
        .flat_map(|run| run.chunks(HALF_TILE_TOKENS))
}

/// The descriptor bytes that `jobs` take, each a matrix and an input row.
#[must_use]
pub fn half_header(jobs: &[(usize, usize)]) -> usize {
    tiles(jobs).count() * HALF_TILE
}

/// Address every job of a prompt block. Job `i` multiplies its matrix by its input row into output line `i`. The bank
/// holds whole matrices of `[columns, rows]`, the input rows start `at` bytes behind the first descriptor in the same
/// view, and the lines take `out` a value. Every byte count must be exact. A refusal writes nothing.
#[must_use]
pub fn half_descriptors(
    [columns, rows]: [u32; 2],
    bank: u64,
    jobs: &[(usize, usize)],
    out: HalfOut,
    at: usize,
    [input_bytes, output_bytes]: [usize; 2],
    descriptors: &mut [u8],
) -> Option<LaunchConfig> {
    let stride = HalfForm::Routed.stride(columns)?;
    if !rows.is_multiple_of(ROWS * WARPS) || rows == 0 {
        return None;
    }
    let matrix = usize::try_from(u64::from(stride) * u64::from(rows)).ok()?;
    let bank = usize::try_from(bank).ok()?;
    let input = 2 * columns as usize;
    let count = tiles(jobs).count();
    let header = count * HALF_TILE;
    let fits = |bytes: usize| u32::try_from(bytes).is_ok();
    if !(1..=MOST_BLOCKS as usize).contains(&count)
        || !bank.is_multiple_of(matrix)
        || !fits(bank)
        || !input_bytes.is_multiple_of(input)
        || at < header
        || !at.is_multiple_of(16)
        || !fits(at + input_bytes)
        || jobs.len() * (out.bytes() * rows) as usize != output_bytes
        || !fits(output_bytes)
        || descriptors.len() != header
        || jobs
            .iter()
            .any(|&(id, row)| id >= bank / matrix || row >= input_bytes / input)
    {
        return None;
    }
    let mut line = 0;
    for (slot, tile) in descriptors
        .as_chunks_mut::<HALF_TILE>()
        .0
        .iter_mut()
        .zip(tiles(jobs))
    {
        let head = [matrix * tile[0].0, tile.len(), line, 0];
        let inputs =
            (0..HALF_TILE_TOKENS).map(|token| at + tile[token.min(tile.len() - 1)].1 * input);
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
        grid: [rows / (ROWS * WARPS), count as u32, 1],
        block: [32, WARPS, 1],
        dynamic_shared_bytes: 0,
    })
}

/// Whether the device addresses of the weights, the input and the output are aligned for a program.
#[must_use]
pub fn half_views(matrix: HalfForm, out: HalfOut, [weights, input, to]: [u64; 3]) -> bool {
    let step = match matrix {
        HalfForm::Dense { .. } => 8,
        HalfForm::Routed => 4,
    };
    weights.is_multiple_of(step)
        && input.is_multiple_of(16)
        && to.is_multiple_of(u64::from(out.bytes()))
}

/// The bytes of one turn as a lane loads them, for its rows `g` and `g + 8`. A halfword takes a register of its own, so
/// only the turn on its way from memory is kept like this.
struct Raw {
    /// Each block's code words, the first half's columns and the last's, and its scale, for both rows.
    blocks: Vec<[Vec<Reg>; 2]>,
    scales: Vec<[Reg; 2]>,
}

/// What the lanes read a matrix by.
#[derive(Clone, Copy)]
struct Lanes {
    matrix: HalfForm,
    stride: u32,
    /// The lane's row `g` at its own columns, and at the row's start.
    codes: Reg,
    row: Reg,
    /// Two FP16 values of 1152, the bias of a `Q8_0` code turned into an FP16 by its bits.
    bias: Reg,
    /// The lane's place among the lines that the warp asks the second cache for.
    lines: Reg,
    /// Whether the warp asks at all: the first token block of a dense launch does for those beside it.
    asks: Reg,
}

/// Blocks that lie between a warp's work and the lines it asks the second cache for.
const ASKED: u32 = 3 * TURN;

impl Lanes {
    /// Ask for the lines of the turn that lies `turns` behind the pointers: two lanes a row, 64 bytes apart.
    fn ask(self, k: &mut KernelBuilder, guard: &str, turns: u32) {
        let turn = self.matrix.turn() * self.matrix.block();
        for part in 0..turn.div_ceil(64) {
            k.line(format!(
                "{guard}prefetch.global.L2 [{}+{}];",
                self.lines,
                turns * turn + 32 * part
            ));
        }
    }
}

impl Raw {
    fn new(k: &mut KernelBuilder, matrix: HalfForm) -> Self {
        let mut blocks = Vec::new();
        let mut scales = Vec::new();
        for b in 0..matrix.turn() {
            let count = match matrix {
                // a word a half: two halfwords where the block's codes lie between words
                HalfForm::Dense { .. } if b % 2 == 0 => (4, RegClass::B16),
                HalfForm::Dense { .. } => (2, RegClass::B32),
                HalfForm::Routed => (if b == 3 { 1 } else { 2 }, RegClass::B32),
            };
            blocks.push([0, 1].map(|_| (0..count.0).map(|_| k.reg(count.1)).collect::<Vec<Reg>>()));
            let class = match matrix {
                HalfForm::Dense { .. } => RegClass::B16,
                HalfForm::Routed => RegClass::B32,
            };
            scales.push([0, 1].map(|_| k.reg(class)));
        }
        Self { blocks, scales }
    }

    /// Read the turn that lies `turns` behind the lanes' pointers.
    fn read(&self, k: &mut KernelBuilder, from: Lanes, guard: &str, turns: u32) {
        let block = from.matrix.block();
        for b in 0..from.matrix.turn() {
            for row in 0..2_u32 {
                let at = turns * from.matrix.turn() * block + 8 * row * from.stride + b * block;
                let words = &self.blocks[b as usize][row as usize];
                let scale = self.scales[b as usize][row as usize];
                match from.matrix {
                    HalfForm::Dense { .. } => {
                        let (kind, step) = if b % 2 == 0 { ("b16", 2) } else { ("b32", 4) };
                        for (i, word) in words.iter().enumerate() {
                            // the first half's four codes, then the last half's sixteen bytes on
                            let half = words.len() / 2;
                            let place = 2 + 16 * (i / half) as u32 + step * (i % half) as u32;
                            k.line(format!(
                                "{guard}ld.global.{kind} {word}, [{}+{}];",
                                from.codes,
                                at + place
                            ));
                        }
                        k.line(format!(
                            "{guard}ld.global.b16 {scale}, [{}+{at}];",
                            from.row
                        ));
                    }
                    HalfForm::Routed => {
                        // the block's codes begin a byte behind its scale, at byte `b + 1` of a word but the last block's
                        let first = (at + 1) & !3;
                        for (i, word) in words.iter().enumerate() {
                            k.line(format!(
                                "{guard}ld.global.b32 {word}, [{}+{}];",
                                from.codes,
                                first + 4 * i as u32
                            ));
                        }
                        k.line(format!("{guard}ld.global.u8 {scale}, [{}+{at}];", from.row));
                    }
                }
            }
        }
    }
}

/// The turn that a lane multiplies, without a half-empty register.
struct Held {
    /// Each block's words, for both rows: of a dense block the four codes of its first half and those of its last.
    blocks: Vec<[Vec<Reg>; 2]>,
    /// Each block's scales: both rows' in one word of a dense matrix, else a word each.
    scales: Vec<Vec<Reg>>,
}

impl Held {
    fn new(k: &mut KernelBuilder, matrix: HalfForm) -> Self {
        let dense = matches!(matrix, HalfForm::Dense { .. });
        let mut words = |count: usize| (0..count).map(|_| k.reg(RegClass::B32)).collect::<Vec<_>>();
        let turn = 0..matrix.turn();
        Self {
            blocks: turn
                .clone()
                .map(|b| [0, 1].map(|_| words(if !dense && b == 3 { 1 } else { 2 })))
                .collect(),
            scales: turn.map(|_| words(if dense { 1 } else { 2 })).collect(),
        }
    }

    /// Take over what `raw` loaded.
    fn take(&self, k: &mut KernelBuilder, raw: &Raw) {
        let own = self.blocks.iter().flatten().chain(&self.scales);
        let scales: Vec<_> = raw.scales.iter().map(|pair| pair.to_vec()).collect();
        for (to, from) in own.zip(raw.blocks.iter().flatten().chain(&scales)) {
            if from.len() == 2 * to.len() {
                for (to, pair) in to.iter().zip(from.chunks(2)) {
                    k.line(format!("mov.b32 {to}, {{{}, {}}};", pair[0], pair[1]));
                }
            } else {
                for (to, from) in to.iter().zip(from) {
                    k.line(format!("mov.b32 {to}, {from};"));
                }
            }
        }
    }

    /// Block `b` as the two weight fragments of its halves and the scales of rows `g` and `g + 8`.
    fn fragments(&self, k: &mut KernelBuilder, from: Lanes, b: usize) -> ([[Reg; 4]; 2], [Reg; 2]) {
        let matrix = from.matrix;
        let fragments = [0, 1].map(|_| [0; 4].map(|_| k.reg(RegClass::B32)));
        for row in 0..2 {
            let words = &self.blocks[b][row];
            match matrix {
                HalfForm::Dense { .. } => {
                    for half in 0..2 {
                        let codes = k.reg(RegClass::B32);
                        k.line(format!("xor.b32 {codes}, {}, 0x80808080;", words[half]));
                        // 1024 + (code + 128) and then its exact difference
                        for (pair, select) in [0x5140, 0x5342].into_iter().enumerate() {
                            let to = fragments[half][2 * pair + row];
                            k.line(format!("prmt.b32 {to}, {codes}, 0x64646464, 0x{select:x};"));
                            k.line(format!("sub.rn.f16x2 {to}, {to}, {};", from.bias));
                        }
                    }
                }
                HalfForm::Routed => {
                    let codes = k.reg(RegClass::B32);
                    if let [low, high] = words[..] {
                        k.line(format!(
                            "shf.r.wrap.b32 {codes}, {low}, {high}, {};",
                            8 * (b + 1)
                        ));
                    } else {
                        k.line(format!("mov.b32 {codes}, {};", words[0]));
                    }
                    for pair in 0..2 {
                        let halves = minifloats(k, codes, pair == 1);
                        for (half, value) in halves.into_iter().enumerate() {
                            k.line(format!(
                                "mov.b32 {}, {value};",
                                fragments[half][2 * pair + row]
                            ));
                        }
                    }
                }
            }
        }
        let packed = &self.scales[b];
        let halves = [0; 2].map(|_| k.reg(RegClass::B16));
        if let [both] = packed[..] {
            k.line(format!("mov.b32 {{{}, {}}}, {both};", halves[0], halves[1]));
        }
        let scales = [0, 1].map(|row| {
            let scale = k.reg(RegClass::F32);
            match matrix {
                HalfForm::Dense { .. } => {
                    k.line(format!("cvt.f32.f16 {scale}, {};", halves[row]));
                }
                HalfForm::Routed => {
                    let raw = packed[row];
                    // 2^(e - 127): a subnormal at zero and no number at 255
                    let bits = k.reg(RegClass::B32);
                    let p = k.reg(RegClass::Pred);
                    k.line(format!("shl.b32 {bits}, {raw}, 23;"));
                    k.line(format!("setp.eq.u32 {p}, {raw}, 0;"));
                    k.line(format!("@{p} mov.b32 {bits}, 0x00400000;"));
                    k.line(format!("setp.eq.u32 {p}, {raw}, 255;"));
                    k.line(format!("@{p} mov.b32 {bits}, 0x7fc00000;"));
                    k.line(format!("mov.b32 {scale}, {bits};"));
                }
            }
            scale
        });
        (fragments, scales)
    }
}

/// The FP16 pairs of two bytes of an MXFP4 word, `high` the last two: the low nibbles, columns of the block's first
/// half, and the high ones, of its last.
fn minifloats(k: &mut KernelBuilder, codes: Reg, high: bool) -> [Reg; 2] {
    let [word, magnitude, sign] = [0; 3].map(|_| k.reg(RegClass::B32));
    if high {
        k.line(format!("shr.u32 {word}, {codes}, 16;"));
    } else {
        k.line(format!("mov.b32 {word}, {codes};"));
    }
    // The upper bytes of 0, 0.5, 1, 1.5, 2, 3, 4 and 6 in FP16. Their lower bytes are zero.
    k.line(format!("and.b32 {magnitude}, {word}, 0x7777;"));
    k.line(format!(
        "prmt.b32 {magnitude}, 0x3e3c3800, 0x46444240, {magnitude};"
    ));
    // A selector above seven repeats the top bit of the byte it names: 0xff for a negative code and 0x80 for others.
    k.line(format!("and.b32 {sign}, {word}, 0x8888;"));
    k.line(format!("prmt.b32 {sign}, 0x80808080, 0x80808080, {sign};"));
    k.line(format!("shl.b32 {sign}, {sign}, 7;"));
    k.line(format!(
        "lop3.b32 {magnitude}, {magnitude}, {sign}, 0x80808080, 0xf8;"
    ));
    let [first, last] = [0; 2].map(|_| k.reg(RegClass::B32));
    k.line(format!("shl.b32 {first}, {magnitude}, 8;"));
    k.line(format!("and.b32 {first}, {first}, 0xff00ff00;"));
    k.line(format!("and.b32 {last}, {magnitude}, 0xff00ff00;"));
    [first, last]
}

/// Where a column of an FP16 row lies: the eight values that lane `t` of an `mma` pair reads of a block of 32 are
/// neighbours, its four of the first half before its four of the last.
#[must_use]
pub const fn half_place(column: usize) -> usize {
    let (half, lane) = (column / 16 % 2, column / 4 % 4);
    column / 32 * 32 + 8 * lane + 4 * half + column % 4
}

// `half_place` of a register, in place.
fn place(k: &mut KernelBuilder, column: Reg) {
    let [half, lane] = [0; 2].map(|_| k.reg(RegClass::B32));
    k.line(format!("bfe.u32 {half}, {column}, 4, 1;"));
    k.line(format!("bfe.u32 {lane}, {column}, 2, 2;"));
    k.line(format!("and.b32 {column}, {column}, 0xffffffe3;"));
    k.line(format!("and.b32 {column}, {column}, 0xffffffef;"));
    k.line(format!("mad.lo.u32 {column}, {lane}, 8, {column};"));
    k.line(format!("mad.lo.u32 {column}, {half}, 4, {column};"));
}

/// Columns of one warp of [`half_rows`].
const ROUNDED: u32 = 256;

/// The launch of [`half_rows`] over `values` FP32 values, whole warps of them.
#[must_use]
pub fn half_rows_grid(values: u32) -> Option<LaunchConfig> {
    (values > 0 && values.is_multiple_of(ROUNDED)).then_some(LaunchConfig {
        grid: [values.div_ceil(ROUNDED * WARPS), WARPS, 1],
        block: [32, 1, 1],
        dynamic_shared_bytes: 0,
    })
}

/// Round contiguous FP32 rows to FP16, to nearest even, each at [`half_place`]. A value that has no finite FP16 raises the
/// word `raised` and leaves nothing to trust. Bind `input` and `out`, a multiple of 16 bytes each, `raised`, then the
/// count of values.
/// # Errors
/// Invalid PTX.
pub fn half_rows(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "nano_half_rows")?;
    k.exact_block([32, 1, 1])?;
    for name in ["input", "out", "raised"] {
        k.param(name, ArgKind::Ptr)?;
    }
    k.param("values", ArgKind::U32)?;
    let input = k.ld_param("input")?;
    let to = k.ld_param("out")?;
    let raised = k.ld_param("raised")?;
    let values = k.ld_param("values")?;
    let [lane, at, tmp] = [0; 3].map(|_| k.reg(RegClass::B32));
    let p = k.reg(RegClass::Pred);
    k.line(format!("mov.u32 {lane}, %tid.x;"));
    k.line(format!("mov.u32 {at}, %ctaid.x;"));
    k.line(format!("mov.u32 {tmp}, %ctaid.y;"));
    k.line(format!("mad.lo.u32 {at}, {at}, {WARPS}, {tmp};"));
    k.line(format!("mul.lo.u32 {at}, {at}, {ROUNDED};"));
    k.line(format!("setp.ge.u32 {p}, {at}, {values};"));
    k.line(format!("@{p} ret;"));
    // the lane's block of 32 columns and its place there
    k.line(format!("shr.u32 {tmp}, {lane}, 2;"));
    k.line(format!("mad.lo.u32 {at}, {tmp}, 32, {at};"));
    k.line(format!("and.b32 {tmp}, {lane}, 3;"));
    k.line(format!("mad.wide.u32 {input}, {at}, 4, {input};"));
    k.line(format!("mad.wide.u32 {input}, {tmp}, 16, {input};"));
    k.line(format!("mad.wide.u32 {to}, {at}, 2, {to};"));
    k.line(format!("mad.wide.u32 {to}, {tmp}, 16, {to};"));
    let read: Vec<[Reg; 4]> = (0..2)
        .map(|half| {
            let four = [0; 4].map(|_| k.reg(RegClass::F32));
            k.line(format!(
                "ld.global.v4.f32 {{{}, {}, {}, {}}}, [{input}+{}];",
                four[0],
                four[1],
                four[2],
                four[3],
                64 * half
            ));
            four
        })
        .collect();
    let words: Vec<Reg> = read
        .iter()
        .flat_map(|four| four.chunks(2))
        .map(|pair| {
            let halves = [pair[0], pair[1]].map(|value| {
                let half = k.reg(RegClass::B16);
                k.line(format!("cvt.rn.f16.f32 {half}, {value};"));
                half
            });
            let word = k.reg(RegClass::B32);
            k.line(format!("mov.b32 {word}, {{{}, {}}};", halves[0], halves[1]));
            word
        })
        .collect();
    k.line(format!(
        "st.global.v4.b32 [{to}], {{{}, {}, {}, {}}};",
        words[0], words[1], words[2], words[3]
    ));
    // 65520 is the least magnitude that rounds past the largest FP16. An unordered value counts too.
    let largest = k.reg(RegClass::F32);
    for (i, value) in read.iter().flatten().enumerate() {
        k.line(format!("abs.f32 {largest}, {value};"));
        k.line(if i == 0 {
            format!("setp.geu.f32 {p}, {largest}, 0f477ff000;")
        } else {
            format!("setp.geu.or.f32 {p}, {largest}, 0f477ff000, {p};")
        });
    }
    let one = k.reg(RegClass::B32);
    k.line(format!("mov.b32 {one}, 1;"));
    k.line(format!("@{p} st.global.b32 [{raised}], {one};"));
    k.line("ret;");
    k.finish()
}

/// The lanes of a tile, over its token fragments.
struct Tile {
    /// Each eight tokens' activations at the lane's token and first column, as a pointer and bytes behind it. The
    /// fragments of a dense tile share one pointer.
    inputs: Vec<(Reg, u32)>,
    /// Each eight tokens' running sums: rows `g` and `g + 8` of the lane's two tokens.
    sums: Vec<[Reg; 4]>,
}

/// The loop over a matrix's columns for the first `wide` token fragments. `now` holds the
/// first turn's bytes.
fn turns(
    k: &mut KernelBuilder,
    from: Lanes,
    (now, next): (&Held, &Raw),
    tile: &Tile,
    wide: usize,
    count: u32,
    name: &str,
) -> Result<(), EmitError> {
    let left = k.reg(RegClass::B32);
    let more = k.reg(RegClass::Pred);
    let zero = [0; 4].map(|_| k.reg(RegClass::F32));
    for reg in zero {
        k.line(format!("mov.b32 {reg}, 0f00000000;"));
    }
    k.line(format!("mov.u32 {left}, {count};"));
    k.label(name)?;
    k.line(format!("sub.u32 {left}, {left}, 1;"));
    k.line(format!("setp.ne.u32 {more}, {left}, 0;"));
    next.read(k, from, &format!("@{more} "), 1);
    let far = k.reg(RegClass::Pred);
    let (turn, asked) = (from.matrix.turn(), ASKED / from.matrix.turn());
    k.line(format!(
        "setp.gt.and.u32 {far}, {left}, {}, {};",
        asked - 1,
        from.asks
    ));
    from.ask(k, &format!("@{far} "), asked);
    for b in 0..turn as usize {
        let (fragments, scales) = now.fragments(k, from, b);
        // A fragment is loaded, multiplied and summed before the next, which leaves the assembler to overlap them.
        for (&(x, at), sums) in tile.inputs[..wide].iter().zip(&tile.sums) {
            let input = [0; 4].map(|_| k.reg(RegClass::B32));
            let part = [0; 4].map(|_| k.reg(RegClass::F32));
            k.line(format!(
                "ld.global.v4.b32 {{{}, {}, {}, {}}}, [{x}+{}];",
                input[0],
                input[1],
                input[2],
                input[3],
                at + 64 * b as u32
            ));
            k.mma_f16_m16n8k16_to(part, fragments[0], [input[0], input[1]], zero)?;
            k.mma_f16_m16n8k16_to(part, fragments[1], [input[2], input[3]], part)?;
            for (i, (part, sum)) in part.iter().zip(sums).enumerate() {
                k.line(format!(
                    "fma.rn.f32 {sum}, {part}, {}, {sum};",
                    scales[i / 2]
                ));
            }
        }
    }
    now.take(k, next);
    let step = turn * from.matrix.block();
    for pointer in [from.codes, from.row, from.lines] {
        k.line(format!("add.u64 {pointer}, {pointer}, {step};"));
    }
    for &(x, at) in &tile.inputs[..wide] {
        if at == 0 {
            k.line(format!("add.u64 {x}, {x}, {};", 64 * turn));
        }
    }
    k.line(format!("@{more} bra {name};"));
    Ok(())
}

/// What a lane works out from its place: the lane, its row `g` of eight, its columns `t` of four, the matrix's rows, the
/// warp's own first row and the first that it reads.
struct Lane {
    lane: Reg,
    g: Reg,
    t: Reg,
    rows: Reg,
    own: Reg,
    first: Reg,
}

impl Lane {
    fn read(k: &mut KernelBuilder, matrix: HalfForm) -> Result<Self, EmitError> {
        let axis = match matrix {
            HalfForm::Dense { .. } => "y",
            HalfForm::Routed => "x",
        };
        let rows = k.ld_param("rows")?;
        let [lane, g, t, warp, own, first] = [0; 6].map(|_| k.reg(RegClass::B32));
        k.line(format!("mov.u32 {lane}, %tid.x;"));
        k.line(format!("shr.u32 {g}, {lane}, 2;"));
        k.line(format!("and.b32 {t}, {lane}, 3;"));
        k.line(format!("mov.u32 {own}, %ctaid.{axis};"));
        k.line(format!("mov.u32 {warp}, %tid.y;"));
        k.line(format!("mad.lo.u32 {own}, {own}, {WARPS}, {warp};"));
        k.line(format!("mul.lo.u32 {own}, {own}, {ROWS};"));
        k.line(format!("sub.u32 {first}, {rows}, {ROWS};"));
        k.line(format!("min.u32 {first}, {first}, {own};"));
        Ok(Self {
            lane,
            g,
            t,
            rows,
            own,
            first,
        })
    }
}

/// How many tokens a dense block has from its own first one on, and that one.
fn dense_tokens(k: &mut KernelBuilder, tiles: u32) -> Result<[Reg; 2], EmitError> {
    let all = k.ld_param("tokens")?;
    let [tokens, line] = [0; 2].map(|_| k.reg(RegClass::B32));
    k.line(format!("mov.u32 {line}, %ctaid.x;"));
    k.line(format!(
        "mul.lo.u32 {line}, {line}, {};",
        MMA_TOKENS * tiles
    ));
    k.line(format!("sub.u32 {tokens}, {all}, {line};"));
    Ok([tokens, line])
}

/// The program of a matrix of `columns`. Launch [`half_dense_grid`] or [`half_descriptors`].
/// # Errors
/// A width that is not whole turns, or invalid PTX.
#[allow(clippy::too_many_lines)]
pub fn half_product(
    target: Target,
    matrix: HalfForm,
    columns: u32,
    out: HalfOut,
) -> Result<PtxKernel, EmitError> {
    let stride = matrix
        .stride(columns)
        .ok_or(EmitError::BadOperand("Nano half product columns"))?;
    let (family, tiles) = match matrix {
        HalfForm::Dense { tiles } => (format!("nano_half_{}", 8 * tiles), tiles),
        HalfForm::Routed => ("nano_half_routed".to_owned(), ROUTED_WIDE),
    };
    let up = if out == HalfOut::Activated { "_up" } else { "" };
    let mut builder = KernelBuilder::new(target, &format!("{family}{up}_{columns}"))?;
    let k = &mut builder;
    k.exact_block([32, WARPS, 1])?;
    k.min_ctas(2);
    for name in ["weights", "input", "out"] {
        k.param(name, ArgKind::Ptr)?;
    }
    k.param("rows", ArgKind::U32)?;
    let dense = matches!(matrix, HalfForm::Dense { .. });
    if dense {
        k.param("tokens", ArgKind::U32)?;
    }
    let weights = k.ld_param("weights")?;
    let input = k.ld_param("input")?;
    let Lane {
        lane,
        g,
        t,
        rows,
        own,
        first,
    } = Lane::read(k, matrix)?;
    let tmp = k.reg(RegClass::B32);
    let p = k.reg(RegClass::Pred);
    k.line(format!("setp.ge.u32 {p}, {own}, {rows};"));
    k.line(format!("@{p} ret;"));

    // the tile's tokens: how many are its own, its first output line, and where each one's activations lie
    let [mut tokens, mut line] = [0; 2].map(|_| k.reg(RegClass::B32));
    let mut inputs = Vec::new();
    if dense {
        [tokens, line] = dense_tokens(k, tiles)?;
        let x = k.reg(RegClass::B64);
        k.line(format!("add.u32 {tmp}, {line}, {g};"));
        k.line(format!(
            "mad.wide.u32 {x}, {tmp}, {}, {input};",
            2 * columns
        ));
        k.line(format!("mad.wide.u32 {x}, {t}, 16, {x};"));
        inputs.extend((0..tiles).map(|j| (x, j * MMA_TOKENS * 2 * columns)));
    } else {
        let at = k.reg(RegClass::B64);
        let [offset, zero] = [0; 2].map(|_| k.reg(RegClass::B32));
        k.line(format!("mov.u32 {tmp}, %ctaid.y;"));
        k.line(format!("mad.wide.u32 {at}, {tmp}, {HALF_TILE}, {input};"));
        k.line(format!(
            "ld.global.v4.b32 {{{offset}, {tokens}, {line}, {zero}}}, [{at}];"
        ));
        k.line(format!("mad.wide.u32 {weights}, {offset}, 1, {weights};"));
        k.line(format!("mad.wide.u32 {at}, {g}, 4, {at};"));
        for j in 0..tiles {
            let x = k.reg(RegClass::B64);
            k.line(format!(
                "ld.global.u32 {tmp}, [{at}+{}];",
                16 + 4 * MMA_TOKENS * j
            ));
            k.line(format!("mad.wide.u32 {x}, {tmp}, 1, {input};"));
            k.line(format!("mad.wide.u32 {x}, {t}, 16, {x};"));
            inputs.push((x, 0));
        }
    }
    let [codes, row] = [0; 2].map(|_| k.reg(RegClass::B64));
    k.line(format!("add.u32 {tmp}, {first}, {g};"));
    k.line(format!("mad.wide.u32 {row}, {tmp}, {stride}, {weights};"));
    k.line(format!("mad.wide.u32 {codes}, {t}, 4, {row};"));
    let bias = k.reg(RegClass::B32);
    k.line(format!("mov.b32 {bias}, 0x64806480;"));
    let lines = k.reg(RegClass::B64);
    let asks = k.reg(RegClass::Pred);
    k.line(format!("mov.u32 {tmp}, %ctaid.x;"));
    if !dense {
        k.line(format!("mov.u32 {tmp}, 0;"));
    }
    k.line(format!("setp.eq.u32 {asks}, {tmp}, 0;"));
    k.line(format!("shr.u32 {tmp}, {lane}, 1;"));
    k.line(format!("add.u32 {tmp}, {first}, {tmp};"));
    k.line(format!("mad.wide.u32 {lines}, {tmp}, {stride}, {weights};"));
    k.line(format!("and.b32 {tmp}, {lane}, 1;"));
    k.line(format!(
        "mad.wide.u32 {lines}, {tmp}, {}, {lines};",
        32 * (matrix.turn() * matrix.block()).div_ceil(64)
    ));
    let from = Lanes {
        matrix,
        stride,
        codes,
        row,
        bias,
        lines,
        asks,
    };
    let sums: Vec<[Reg; 4]> = (0..tiles)
        .map(|_| [0; 4].map(|_| k.reg(RegClass::F32)))
        .collect();
    for sum in sums.iter().flatten() {
        k.line(format!("mov.b32 {sum}, 0f00000000;"));
    }
    let tile = Tile { inputs, sums };
    let next = Raw::new(k, matrix);
    let now = Held::new(k, matrix);
    let count = columns / (32 * matrix.turn());
    for turn in 1..(ASKED / matrix.turn()).min(count) {
        from.ask(k, &format!("@{asks} "), turn);
    }
    next.read(k, from, "", 0);
    now.take(k, &next);
    if dense {
        turns(
            k,
            from,
            (&now, &next),
            &tile,
            tiles as usize,
            count,
            "turn_loop",
        )?;
    } else {
        // a loop for every number of token fragments, so a short tile multiplies none of the others'
        for wide in 1..=tiles {
            let wider = format!("wider_{wide}");
            if wide < tiles {
                k.line(format!("setp.gt.u32 {p}, {tokens}, {};", MMA_TOKENS * wide));
                k.line(format!("@{p} bra {wider};"));
            }
            let name = format!("turn_loop_{wide}");
            turns(k, from, (&now, &next), &tile, wide as usize, count, &name)?;
            if wide < tiles {
                k.line("bra finish;");
                k.label(&wider)?;
            }
        }
        k.label("finish")?;
    }

    // the lane's rows `g` and `g + 8` of its two tokens of every fragment: read again, so that the loop's registers
    // hold none of it
    let to = k.ld_param("out")?;
    let Lane {
        g,
        t,
        rows,
        own,
        first,
        ..
    } = Lane::read(k, matrix)?;
    if dense {
        [tokens, line] = dense_tokens(k, tiles)?;
    }
    let size = out.bytes();
    let pitch = k.reg(RegClass::B32);
    k.line(format!("mul.lo.u32 {pitch}, {rows}, {size};"));
    for (j, sums) in tile.sums.iter().enumerate() {
        for (i, &sum) in sums.iter().enumerate() {
            let [token, at_row] = [0; 2].map(|_| k.reg(RegClass::B32));
            let at = k.reg(RegClass::B64);
            k.line(format!(
                "mad.lo.u32 {token}, {t}, 2, {};",
                MMA_TOKENS * j as u32 + i as u32 % 2
            ));
            k.line(format!("setp.lt.u32 {p}, {token}, {tokens};"));
            k.line(format!("add.u32 {at_row}, {first}, {g};"));
            k.line(format!("add.u32 {at_row}, {at_row}, {};", 8 * (i / 2)));
            k.line(format!("setp.ge.and.u32 {p}, {at_row}, {own}, {p};"));
            k.line(format!("add.u32 {token}, {token}, {line};"));
            k.line(format!("mad.wide.u32 {at}, {token}, {pitch}, {to};"));
            if out == HalfOut::Activated {
                place(k, at_row);
            }
            k.line(format!("mad.wide.u32 {at}, {at_row}, {size}, {at};"));
            if out == HalfOut::Activated {
                let half = k.reg(RegClass::B16);
                super::super::nano_prefill::activated(k, sum);
                k.line(format!("cvt.rn.f16.f32 {half}, {sum};"));
                k.line(format!("@{p} st.global.b16 [{at}], {half};"));
            } else {
                k.line(format!("@{p} st.global.f32 [{at}], {sum};"));
            }
        }
    }
    k.line("ret;");
    builder.finish()
}

#[cfg(test)]
mod tests;
