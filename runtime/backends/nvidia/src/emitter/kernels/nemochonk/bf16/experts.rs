// =============================================================================
// File: experts.rs
// Description: The products of the release's MXFP4 experts over the rounded rows of a Nano prompt pass, on the BF16 matrix units.
// Example: let kernel = nano_bf16_experts(target, matrix, Lay::Rows)?; let grid = matrix.address(&jobs, sizes, &mut tiles)?;
// =============================================================================

//! An expert's weight is a digit of the release, `0, 1/2, 1, 3/2, 2, 3, 4` or `6` with a sign, times the power of two of its block of
//! 32 columns. BF16 holds every digit, so the unit multiplies them as they are and the scale comes behind it. No stored bit changes.
//!
//! **Definition.** With `x'` the rounded row, `d` the digits and `e` the scale code of a block, an output starts from `+0` and takes the
//! blocks in order:
//!
//! - `a` is the unit's sum of `2 d * 2^7 x'` over the first sixteen columns of the block, from `+0`, and `s` that over the others, from `a`;
//! - the output becomes `fma(s, 2^(e - 127) * 2^-8, output)`, rounded once.
//!
//! The doubled digit is a whole number and the lifted row has no subnormal value, so no operand and no product of the unit is subnormal.
//! The factor is exact for every code of the format, the subnormal `2^-135` of code zero among them. So a row's bits depend on the
//! row and the matrix: not on the tile, the row's place in it, the rows beside it or the layout of the bank.
//!
//! **Domain.** The codes of a bank are at most [`ExpertMatrix::most_scale`], which a load checks by [`ExpertMatrix::takes`]. The rows
//! of the up products are those of [`nano_bf16_rows`], which raises the word of a row with an FP32 value of `2^64` or more. A value
//! below it can round to `2^64`, so `|x'| <= 2^64`. The rows of the down products are what the up products store, at most 256.
//! Inside the domain no sum overflows.
//!
//! **Layouts.** [`Lay::Rows`] is the file's order, a block its scale and then 32 digits. [`Lay::Columns`] is that of
//! [`turn_mxfp4_tiles`](tenta_execution_artifact::turn_mxfp4_tiles), which a load of the GB10 gives the down banks. Both fill the same registers.
//!
//! **Work.** A tile is one matrix and up to [`TOKENS`] of its rows. A warp has 64 matrix rows, eight a lane, and decodes a block once
//! for all rows of the tile, with a loop of its own for every eight of them. It asks for the next block as soon as it has decoded
//! one. In a turned bank a tile of up to eight rows reads the columns alone that one of them has a value for. On the GB10 a warp
//! asks the second cache for the blocks of the next turn as well. Longer calls ahead and tiles of 8, 16 and 48 rows were
//! no better over all numbers of rows.

use super::*;
use tenta_execution_artifact::{TURNED_LINE, TURNED_ROWS};

/// Matrix rows of a warp and of a lane.
const WARP_ROWS: u32 = 64;
const LANE_ROWS: u32 = 8;
/// Rows of a tile.
pub const TOKENS: usize = 32;
/// Warps of a block.
const WARPS: u32 = 4;
/// Columns that one scale has, and its bytes with the digits.
const EXPERT_BLOCK_COLUMNS: u32 = 32;
const BLOCK_BYTES: u32 = 17;
/// Blocks of a turn of the loop: in the file's order their bytes are whole words.
const WORD_BLOCKS: u32 = 4;
/// Rows that one product of the unit takes.
const EIGHT: u32 = 8;
/// Descriptor bytes before the rows of a tile.
const HEAD: usize = 16;
/// Bytes that the second cache takes from memory at once.
const SECTOR: u32 = 32;
/// Launch limit of the grid's second extent.
const MOST_TILES: usize = 65_535;

/// The two matrices of an expert.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ExpertMatrix {
    /// 4,096 rows by 768 columns. Stores the model's function of each sum, rounded to BF16: the row of the down product.
    Up,
    /// 768 rows by 4,096 columns. Stores the sums in FP32.
    Down,
}

/// The order of a bank.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lay {
    Rows,
    Columns,
}

impl ExpertMatrix {
    /// Rows and columns.
    #[must_use]
    pub const fn shape(self) -> [u32; 2] {
        match self {
            Self::Up => [4096, 768],
            Self::Down => [768, 4096],
        }
    }

    /// Bytes of one matrix in either layout.
    #[must_use]
    pub const fn bytes(self) -> usize {
        let [rows, columns] = self.shape();
        (rows * (columns / EXPERT_BLOCK_COLUMNS) * BLOCK_BYTES) as usize
    }

    const fn stored(self) -> Stored {
        match self {
            Self::Up => Stored::Activated,
            Self::Down => Stored::Sums,
        }
    }

    /// Bytes of a stored line.
    #[must_use]
    pub const fn line(self) -> usize {
        self.shape()[0] as usize * self.stored().bytes()
    }

    /// The largest scale code under which no sum of the domain overflows: six times the columns times the largest rounded value
    /// times `2^(code - 127)` stays below `2^128`. The values are `2^64` in front of the up products and 256 in front of the down.
    #[must_use]
    pub const fn most_scale(self) -> u8 {
        match self {
            Self::Up => 178,
            Self::Down => 232,
        }
    }

    /// Whether a bank with these scale codes has the product.
    #[must_use]
    pub fn takes(self, scales: &[u8]) -> bool {
        scales.iter().all(|&code| code <= self.most_scale())
    }

    /// Address every job of a pass. Job `i` multiplies its matrix by its row into output line `i`.
    /// Neighbouring jobs of one matrix share its tiles. `views` are the byte lengths of the bank, the rows and the output. A
    /// refusal writes nothing.
    pub fn address(
        self,
        jobs: &[(usize, usize)],
        views: [usize; 3],
        descriptors: &mut [u8],
    ) -> Option<LaunchConfig> {
        let [bank, rows, out] = views;
        let count = tiles(jobs).count();
        let row = 2 * self.shape()[1] as usize;
        let grid = self.grid(count)?;
        if descriptors.len() != count * TILE_BYTES
            || jobs.len().checked_mul(self.line())? > out
            || u32::try_from(jobs.len()).is_err()
            || jobs.iter().any(|&(matrix, own)| {
                matrix >= bank / self.bytes()
                    || own >= rows / row
                    || u32::try_from(matrix).is_err()
                    || u32::try_from(own).is_err()
            })
        {
            return None;
        }
        let mut line = 0;
        let slots = descriptors.as_chunks_mut::<TILE_BYTES>().0.iter_mut();
        for (slot, tile) in slots.zip(tiles(jobs)) {
            let head = [tile[0].0, tile.len(), line, 0];
            let rows = (0..TOKENS).map(|token| tile[token.min(tile.len() - 1)].1);
            for (to, word) in slot
                .as_chunks_mut::<4>()
                .0
                .iter_mut()
                .zip(head.into_iter().chain(rows))
            {
                *to = (word as u32).to_le_bytes();
            }
            line += tile.len();
        }
        Some(grid)
    }

    /// The launch of so many tiles.
    #[must_use]
    pub fn grid(self, tiles: usize) -> Option<LaunchConfig> {
        let [rows, _] = self.shape();
        (1..=MOST_TILES).contains(&tiles).then_some(LaunchConfig {
            grid: [rows / (WARP_ROWS * WARPS), tiles as u32, 1],
            block: [32, WARPS, 1],
            dynamic_shared_bytes: 0,
        })
    }
}

/// The matrices in the layouts that have one.
pub const FORMS: [(ExpertMatrix, Lay); 3] = [
    (ExpertMatrix::Up, Lay::Rows),
    (ExpertMatrix::Down, Lay::Rows),
    (ExpertMatrix::Down, Lay::Columns),
];

/// Descriptor bytes of a tile: its matrix, its rows, its first output line and a zero, then the places of its rows, all u32. A tile
/// short of rows repeats its last one, whose sums it does not store, and one of no rows does nothing.
pub const TILE_BYTES: usize = HEAD + 4 * TOKENS;

fn tiles(jobs: &[(usize, usize)]) -> impl Iterator<Item = &[(usize, usize)]> {
    jobs.chunk_by(|a, b| a.0 == b.0)
        .flat_map(|run| run.chunks(TOKENS))
}

/// The tiles that jobs take.
#[must_use]
pub fn tile_count(jobs: &[(usize, usize)]) -> usize {
    tiles(jobs).count()
}

/// A lane's eight rows of a matrix: where their digits and their scales begin, and what it holds of the next block.
struct Rows {
    lay: Lay,
    stride: u32,
    codes: Reg,
    scales: Reg,
    words: Vec<Reg>,
    factors: Vec<Reg>,
}

/// The columns of a turned bank that some row of a tile has a value for, a bit each: a register a turn, a byte of it a block and bit `i`
/// for word `i` of [`Rows`]. The model's function leaves most values zero. A digit by a zero adds nothing to a sum, so the digits
/// of the other columns are left in memory and taken for zeros.
struct Marks(Vec<Reg>);

impl Marks {
    /// Look through the rows of a tile of no more than eight. `at` is where a lane finds its columns of one of them.
    fn new(k: &mut KernelBuilder, columns: u32, at: Reg) -> Self {
        let turns = columns / EXPERT_BLOCK_COLUMNS / WORD_BLOCKS;
        let marks: Vec<Reg> = (0..turns).map(|_| k.reg(RegClass::B32)).collect();
        let found = k.reg(RegClass::B32);
        for (turn, &mark) in (0..).zip(&marks) {
            k.line(format!("mov.b32 {mark}, 0;"));
            for half in 0..2 * WORD_BLOCKS {
                let two: [Reg; 2] = regs(k, RegClass::B32);
                k.line(format!(
                    "ld.global.v2.u32 {{{}, {}}}, [{at}+{}];",
                    two[0],
                    two[1],
                    EXPERT_BLOCK_COLUMNS * (2 * WORD_BLOCKS * turn + half)
                ));
                for (word, first) in two.into_iter().zip([0, 2]) {
                    // the top bit of each half where its value is neither zero, and then both in their places
                    k.line(format!("and.b32 {word}, {word}, 0x7fff7fff;"));
                    k.line(format!("add.u32 {word}, {word}, 0x7fff7fff;"));
                    for (bit, place) in [(15, first), (31, first + 1)] {
                        k.line(format!("bfe.u32 {found}, {word}, {bit}, 1;"));
                        k.line(format!("shl.b32 {found}, {found}, {};", 4 * half + place));
                        k.line(format!("or.b32 {mark}, {mark}, {found};"));
                    }
                }
            }
            // the lanes of the other rows that have the same columns
            for apart in [4, 8, 16] {
                k.line(format!(
                    "shfl.sync.bfly.b32 {found}, {mark}, {apart}, 31, 0xffffffff;"
                ));
                k.line(format!("or.b32 {mark}, {mark}, {found};"));
            }
        }
        Self(marks)
    }

    /// The marks of a block, counted from the first of this turn on, and its byte of them.
    fn of(&self, b: u32) -> (Reg, u32) {
        (self.0[(b / WORD_BLOCKS) as usize], 8 * (b % WORD_BLOCKS))
    }

    /// Go on to the next turn. Behind the last one nothing is marked.
    fn turn(&self, k: &mut KernelBuilder) {
        for two in self.0.windows(2) {
            k.line(format!("mov.b32 {}, {};", two[0], two[1]));
        }
        if let Some(last) = self.0.last() {
            k.line(format!("mov.b32 {last}, 0;"));
        }
    }
}

/// Whether a bit of some marks is set.
fn marked(k: &mut KernelBuilder, marks: Reg, bit: u32) -> Reg {
    let (own, set) = (k.reg(RegClass::B32), k.reg(RegClass::Pred));
    k.line(format!("and.b32 {own}, {marks}, {};", 1_u32 << bit));
    k.line(format!("setp.ne.u32 {set}, {own}, 0;"));
    set
}

/// What a warp asks the second cache for a turn before it reads it: the sectors of its rows, shared out among the lanes.
struct Fetch {
    /// A pointer, the offsets that a turn adds to it and the bytes from a turn to the next.
    parts: Vec<(Reg, Vec<u32>, u32)>,
    /// The lane's place among eight, which is that of its column among the marked ones.
    four: Reg,
}

impl Fetch {
    /// `bank` is the start of the matrix, `first` the warp's first row in it, `row` the lane's, and the lane is `own` of `four`.
    fn new(
        k: &mut KernelBuilder,
        (lay, columns): (Lay, u32),
        bank: Reg,
        [first, row, own, four]: [Reg; 4],
    ) -> Self {
        let near = k.reg(RegClass::B32);
        let parts = match lay {
            Lay::Rows => {
                let (stride, bytes) = (
                    columns / EXPERT_BLOCK_COLUMNS * BLOCK_BYTES,
                    WORD_BLOCKS * BLOCK_BYTES,
                );
                let at = k.reg(RegClass::B64);
                // three sectors and the last byte touch every sector, wherever the first one starts
                k.line(format!("mul.lo.u32 {near}, {own}, {SECTOR};"));
                k.line(format!("min.u32 {near}, {near}, {};", bytes - 1));
                k.line(format!("mad.lo.u32 {near}, {row}, {stride}, {near};"));
                k.line(format!("mad.wide.u32 {at}, {near}, 1, {bank};"));
                let rows = (0..LANE_ROWS).map(|i| i * stride).collect();
                vec![(at, rows, bytes)]
            }
            Lay::Columns => {
                let [codes, scales] = [(); 2].map(|()| k.reg(RegClass::B64));
                let [line, lane] = [TURNED_LINE, TURNED_ROWS].map(|n| n as u32);
                // the warp's half bytes of a column are a sector, and its scales of a block two
                let half = k.reg(RegClass::B32);
                k.line(format!("and.b32 {near}, {four}, 3;"));
                k.line(format!("mad.lo.u32 {near}, {own}, 4, {near};"));
                k.line(format!("shr.u32 {half}, {four}, 2;"));
                k.line(format!("mad.lo.u32 {near}, {half}, 16, {near};"));
                k.line(format!("mad.wide.u32 {codes}, {near}, {line}, {bank};"));
                k.line(format!("and.b32 {near}, {four}, {};", WORD_BLOCKS - 1));
                k.line(format!("mad.wide.u32 {scales}, {near}, {lane}, {bank};"));
                k.line(format!("and.b32 {near}, {own}, 1;"));
                k.line(format!("mad.lo.u32 {near}, {near}, {SECTOR}, {first};"));
                k.line(format!("add.u32 {near}, {near}, {};", columns * line));
                k.line(format!("mad.wide.u32 {scales}, {near}, 1, {scales};"));
                k.line(format!("shr.u32 {near}, {first}, 1;"));
                k.line(format!("mad.wide.u32 {codes}, {near}, 1, {codes};"));
                let blocks = (0..WORD_BLOCKS)
                    .map(|b| b * EXPERT_BLOCK_COLUMNS * line)
                    .collect();
                vec![
                    (codes, blocks, WORD_BLOCKS * EXPERT_BLOCK_COLUMNS * line),
                    (scales, vec![0], WORD_BLOCKS * lane),
                ]
            }
        };
        Self { parts, four }
    }

    /// Ask for the next turn, of a turned bank only for its marked columns, and name the one behind it.
    fn ask(&self, k: &mut KernelBuilder, guard: &str, marks: Option<Reg>) {
        let own = marks.filter(|_| self.parts.len() > 1).map(|marks| {
            let own = k.reg(RegClass::B32);
            k.line(format!("shr.u32 {own}, {marks}, {};", self.four));
            own
        });
        for (part, (at, places, step)) in self.parts.iter().enumerate() {
            for (b, place) in (0..).zip(places) {
                let guard = match own {
                    Some(own) if part == 0 => format!("@{} ", marked(k, own, 8 * b)),
                    _ => guard.to_string(),
                };
                k.line(format!("{guard}prefetch.global.L2 [{at}+{place}];"));
            }
            k.line(format!("add.u64 {at}, {at}, {step};"));
        }
    }
}

/// The digits of sixteen matrix rows in the sixteen first or last columns of a block, as the unit takes them.
type Digits = [Reg; 4];

impl Rows {
    fn new(k: &mut KernelBuilder, lay: Lay, stride: u32, [codes, scales]: [Reg; 2]) -> Self {
        let [words, factors] = match lay {
            Lay::Rows => [16, 8],
            Lay::Columns => [8, 2],
        };
        let mut some = |n: usize| (0..n).map(|_| k.reg(RegClass::B32)).collect();
        Self {
            lay,
            stride,
            codes,
            scales,
            words: some(words),
            factors: some(factors),
        }
    }

    /// Read block `b`, counted from the lane's pointers on, and of a turned bank only the marked columns.
    fn read(&self, k: &mut KernelBuilder, guard: &str, b: u32, marks: Option<&Marks>) {
        let Self { codes, scales, .. } = self;
        match self.lay {
            Lay::Rows => {
                for i in 0..LANE_ROWS {
                    let from = i * self.stride + BLOCK_BYTES * b;
                    let count = if (from + 1).is_multiple_of(4) { 1 } else { 2 };
                    for part in 0..count {
                        let word = self.words[(2 * i + part) as usize];
                        let at = (from + 1) / 4 * 4 + 4 * part;
                        k.line(format!("{guard}ld.global.u32 {word}, [{codes}+{at}];"));
                    }
                    let scale = self.factors[i as usize];
                    k.line(format!("{guard}ld.global.u8 {scale}, [{scales}+{from}];"));
                }
            }
            Lay::Columns => {
                for (word, i) in self.words.iter().zip(0..) {
                    let column = EXPERT_BLOCK_COLUMNS * b + i / 4 * 16 + i % 4;
                    let at = column * TURNED_LINE as u32;
                    let mut guard = guard.to_string();
                    if let Some((marks, byte)) = marks.map(|marks| marks.of(b)) {
                        guard = format!("@{} ", marked(k, marks, byte + i));
                        k.line(format!("mov.b32 {word}, 0;"));
                    }
                    k.line(format!("{guard}ld.global.u32 {word}, [{codes}+{at}];"));
                }
                let [low, high] = [self.factors[0], self.factors[1]];
                let at = b * TURNED_ROWS as u32;
                k.line(format!(
                    "{guard}ld.global.v2.u32 {{{low}, {high}}}, [{scales}+{at}];"
                ));
            }
        }
    }

    /// The factor of each row under block `b`: its power of two by `2^-8`, which takes the two lifts back.
    fn factors(&self, k: &mut KernelBuilder) -> Vec<Reg> {
        (0..LANE_ROWS)
            .map(|i| {
                let bits = k.reg(RegClass::B32);
                match self.lay {
                    Lay::Rows => {
                        k.line(format!("shl.b32 {bits}, {}, 23;", self.factors[i as usize]));
                    }
                    Lay::Columns => {
                        let word = self.factors[i as usize / 4];
                        k.line(format!("bfe.u32 {bits}, {word}, {}, 8;", 8 * (i % 4)));
                        k.line(format!("shl.b32 {bits}, {bits}, 23;"));
                    }
                }
                // code zero is the subnormal 2^-127
                k.line(format!("max.u32 {bits}, {bits}, 0x00400000;"));
                let factor = k.reg(RegClass::F32);
                k.line(format!("mov.b32 {factor}, {bits};"));
                k.line(format!("mul.rn.f32 {factor}, {factor}, 0f3b800000;"));
                factor
            })
            .collect()
    }

    /// The doubled digits under block `b`, by sixteen matrix rows and then the halves of the block. Row `i` of the lane is a row of the
    /// unit's upper half where it is odd. Columns `4 q` to `4 q + 3` of a half are the lane's, `q` its place among four.
    fn digits(&self, k: &mut KernelBuilder, b: u32) -> [[Digits; 2]; 4] {
        let none = self.words[0];
        let mut all = [[[none; 4]; 2]; 4];
        match self.lay {
            Lay::Rows => {
                for i in 0..LANE_ROWS as usize {
                    let skew = (i as u32 * self.stride + BLOCK_BYTES * b + 1) % 4;
                    let mut word = self.words[2 * i];
                    if skew != 0 {
                        let (low, high) = (word, self.words[2 * i + 1]);
                        word = k.reg(RegClass::B32);
                        let select = 0x3210 + 0x1111 * skew;
                        k.line(format!("prmt.b32 {word}, {low}, {high}, 0x{select:04x};"));
                    }
                    // a byte has a digit of either half of the block
                    for (pair, found) in doubled(k, word, [0x6240, 0x7351]).into_iter().enumerate()
                    {
                        for (half, two) in found.into_iter().enumerate() {
                            all[i / 2][half][2 * pair + i % 2] = two;
                        }
                    }
                }
            }
            Lay::Columns => {
                for (own, two) in self.words.chunks(2).enumerate() {
                    let (half, pair) = (own / 2, own % 2);
                    let [first, second] = [two[0], two[1]];
                    let [even, odd] = [(); 2].map(|()| k.reg(RegClass::B32));
                    // a byte gets the digits of one row in both columns
                    k.line(format!("shl.b32 {even}, {second}, 4;"));
                    k.line(format!(
                        "lop3.b32 {even}, {first}, {even}, 0x0f0f0f0f, 0xe4;"
                    ));
                    k.line(format!("shr.u32 {odd}, {first}, 4;"));
                    k.line(format!(
                        "lop3.b32 {odd}, {odd}, {second}, 0x0f0f0f0f, 0xe4;"
                    ));
                    for (odd, word) in [even, odd].into_iter().enumerate() {
                        let found = doubled(k, word, [0x5140, 0x7362]);
                        for (row, two) in found.into_iter().flatten().enumerate() {
                            all[row][half][2 * pair + odd] = two;
                        }
                    }
                }
            }
        }
        all
    }
}

/// Twice the digits of a word's eight codes in BF16, two a register. Each half of the word gives two registers, and `picks` say which of
/// its four codes, the low one of a byte first, lie in each.
fn doubled(k: &mut KernelBuilder, word: Reg, picks: [u32; 2]) -> [[Reg; 2]; 2] {
    // the bytes of 0, 1, 2, 3, 4, 6, 8 and 12 in BF16
    const HIGH: [u32; 2] = [0x4040_3f00, 0x4141_4040];
    const LOW: [u32; 2] = [0x4000_8000, 0x4000_c080];
    let [sizes, signs] = [(); 2].map(|()| k.reg(RegClass::B32));
    k.line(format!("and.b32 {sizes}, {word}, 0x77777777;"));
    k.line(format!("shl.b32 {signs}, {word}, 4;"));
    [0x5140_u32, 0x7362].map(|own| {
        if own == 0x7362 {
            k.line(format!("shr.u32 {sizes}, {sizes}, 16;"));
        }
        let [high, low, sign] = [(); 3].map(|()| k.reg(RegClass::B32));
        for (to, [a, b]) in [(high, HIGH), (low, LOW)] {
            k.line(format!("prmt.b32 {to}, 0x{a:08x}, 0x{b:08x}, {sizes};"));
        }
        // the sign of each code as the top bit of its byte
        k.line(format!("prmt.b32 {sign}, {signs}, {word}, 0x{own:04x};"));
        k.line(format!(
            "lop3.b32 {high}, {high}, {sign}, 0x80808080, 0xf8;"
        ));
        picks.map(|pick| {
            let two = k.reg(RegClass::B32);
            k.line(format!("prmt.b32 {two}, {low}, {high}, 0x{pick:04x};"));
            two
        })
    })
}

/// Multiply the picked experts of a pass by rounded rows. Bind the bank, the tiles of [`ExpertMatrix::address`], the BF16 rows and the
/// outputs. The bank starts at a multiple of 8 bytes, the tiles, rows and outputs at one of 16.
/// # Errors
/// A layout without a program, or invalid PTX.
pub fn nano_bf16_experts(
    target: Target,
    expert: ExpertMatrix,
    lay: Lay,
) -> Result<PtxKernel, EmitError> {
    program(target, (expert, lay), expert.stored())
}

/// [`nano_bf16_experts`] with another thing stored: the tests read the sums of the up products too.
pub(super) fn program(
    target: Target,
    (expert, lay): (ExpertMatrix, Lay),
    stored: Stored,
) -> Result<PtxKernel, EmitError> {
    if !FORMS.contains(&(expert, lay)) {
        return Err(EmitError::BadOperand("Nano BF16 expert layout"));
    }
    let [rows, columns] = expert.shape();
    let most = TOKENS as u32 / EIGHT;
    let name = format!(
        "nano_bf16_expert_{}{}{}",
        if expert == ExpertMatrix::Up {
            "up"
        } else {
            "down"
        },
        if lay == Lay::Columns { "_turned" } else { "" },
        if stored == expert.stored() {
            ""
        } else {
            "_plain"
        }
    );
    let mut k = KernelBuilder::new(target, &name)?;
    k.exact_block([32, WARPS, 1])?;
    for name in ["weights", "tiles", "input", "out"] {
        k.param(name, ArgKind::Ptr)?;
    }
    let [weights, tile, input] = ["weights", "tiles", "input"].map(|name| k.ld_param(name));
    let [weights, tile, input] = [weights?, tile?, input?];
    let [matrix, count, line, own, lane, first, row, four, tmp] =
        [(); 9].map(|()| k.reg(RegClass::B32));
    let more = k.reg(RegClass::Pred);
    k.line(format!("mov.u32 {tmp}, %ctaid.y;"));
    k.line(format!(
        "mad.wide.u32 {tile}, {tmp}, {}, {tile};",
        TILE_BYTES
    ));
    k.line(format!(
        "ld.global.v4.u32 {{{matrix}, {count}, {line}, {tmp}}}, [{tile}];"
    ));
    k.line(format!("setp.eq.u32 {more}, {count}, 0;"));
    k.line(format!("@{more} ret;"));
    k.line(format!("mov.u32 {lane}, %tid.x;"));
    k.line(format!("shr.u32 {four}, {lane}, 2;"));
    k.line(format!("and.b32 {own}, {lane}, 3;"));
    k.line(format!("mov.u32 {first}, %ctaid.x;"));
    k.line(format!("mov.u32 {tmp}, %tid.y;"));
    k.line(format!("mad.lo.u32 {first}, {first}, {WARPS}, {tmp};"));
    k.line(format!("mul.lo.u32 {first}, {first}, {WARP_ROWS};"));
    k.line(format!("mad.lo.u32 {row}, {four}, {LANE_ROWS}, {first};"));

    k.line(format!(
        "mad.wide.u32 {weights}, {matrix}, {}, {weights};",
        expert.bytes()
    ));
    let fetch = matches!(target, Target::Sm121a)
        .then(|| Fetch::new(&mut k, (lay, columns), weights, [first, row, own, four]));
    let [codes, scales] = [(); 2].map(|()| k.reg(RegClass::B64));
    let stride = columns / EXPERT_BLOCK_COLUMNS * BLOCK_BYTES;
    // bytes of a turn in either pointer
    let steps = match lay {
        Lay::Rows => {
            k.line(format!(
                "mad.wide.u32 {scales}, {row}, {stride}, {weights};"
            ));
            k.line(format!("mad.wide.u32 {codes}, {own}, 4, {scales};"));
            [WORD_BLOCKS * BLOCK_BYTES; 2]
        }
        Lay::Columns => {
            let first = columns * TURNED_LINE as u32;
            k.line(format!("mad.wide.u32 {scales}, {row}, 1, {weights};"));
            k.line(format!("add.u64 {scales}, {scales}, {first};"));
            k.line(format!("shr.u32 {tmp}, {row}, 1;"));
            k.line(format!("mad.wide.u32 {codes}, {tmp}, 1, {weights};"));
            k.line(format!(
                "mad.wide.u32 {codes}, {own}, {}, {codes};",
                4 * TURNED_LINE
            ));
            [
                WORD_BLOCKS * EXPERT_BLOCK_COLUMNS * TURNED_LINE as u32,
                WORD_BLOCKS * TURNED_ROWS as u32,
            ]
        }
    };
    let held = Rows::new(&mut k, lay, stride, [codes, scales]);

    // A lane has row `four` of every eight rows of the tile.
    let mut xs: Vec<(Reg, [Reg; 4])> = Vec::new();
    k.line(format!("mad.wide.u32 {tile}, {four}, 4, {tile};"));
    k.line(format!("mad.wide.u32 {input}, {own}, 8, {input};"));
    for eight in 0..most {
        let at = k.reg(RegClass::B64);
        let from = HEAD as u32 + 4 * EIGHT * eight;
        k.line(format!("ld.global.u32 {tmp}, [{tile}+{from}];"));
        k.line(format!(
            "mad.wide.u32 {at}, {tmp}, {}, {input};",
            2 * columns
        ));
        xs.push((at, regs(&mut k, RegClass::B32)));
    }
    let bring = |k: &mut KernelBuilder, guard: &str, (at, to): (Reg, [Reg; 4]), b: u32| {
        for (half, two) in to.chunks(2).enumerate() {
            k.line(format!(
                "{guard}ld.global.v2.u32 {{{}, {}}}, [{at}+{}];",
                two[0],
                two[1],
                2 * EXPERT_BLOCK_COLUMNS * b + EXPERT_BLOCK_COLUMNS * half as u32
            ));
        }
    };
    let totals: Vec<[[Reg; 4]; 4]> = (0..most)
        .map(|_| std::array::from_fn(|_| regs(&mut k, RegClass::F32)))
        .collect();
    for total in totals.iter().flatten().flatten() {
        k.line(format!("mov.b32 {total}, 0f00000000;"));
    }
    // two BF16 values: 2^7 and the zero whose addition changes nothing
    let [lift, zero] = [0x4300_4300_u32, 0x8000_8000].map(|bits| {
        let word = k.reg(RegClass::B32);
        k.line(format!("mov.b32 {word}, 0x{bits:08x};"));
        word
    });
    let turns = k.reg(RegClass::B32);
    k.line(format!(
        "mov.u32 {turns}, {};",
        columns / EXPERT_BLOCK_COLUMNS / WORD_BLOCKS
    ));
    for eights in 1..=most {
        if eights < most {
            k.line(format!("setp.gt.u32 {more}, {count}, {};", EIGHT * eights));
            k.line(format!("@{more} bra.uni more_than_{eights};"));
        }
        let xs = &xs[..eights as usize];
        // with more rows few columns have none
        let marks =
            (lay == Lay::Columns && eights == 1).then(|| Marks::new(&mut k, columns, xs[0].0));
        let of_turn = |turn: u32| marks.as_ref().map(|marks| marks.of(WORD_BLOCKS * turn).0);
        if let Some(fetch) = &fetch {
            fetch.ask(&mut k, "", of_turn(0));
        }
        held.read(&mut k, "", 0, marks.as_ref());
        for &x in xs {
            bring(&mut k, "", x, 0);
        }
        k.label(&format!("turn_{eights}"))?;
        k.line(".pragma \"nounroll\";");
        k.line(format!("sub.u32 {turns}, {turns}, 1;"));
        k.line(format!("setp.ne.u32 {more}, {turns}, 0;"));
        let again = format!("@{more} ");
        if let Some(fetch) = &fetch {
            fetch.ask(&mut k, &again, of_turn(1));
        }
        for b in 0..WORD_BLOCKS {
            // what lies behind the last block belongs to the next turn
            let guard = if b + 1 == WORD_BLOCKS {
                again.as_str()
            } else {
                ""
            };
            let digits = held.digits(&mut k, b);
            let factors = held.factors(&mut k);
            held.read(&mut k, guard, b + 1, marks.as_ref());
            for (&x, totals) in xs.iter().zip(&totals) {
                let row = x.1.map(|two| {
                    let lifted = k.reg(RegClass::B32);
                    k.line(format!("fma.rn.bf16x2 {lifted}, {two}, {lift}, {zero};"));
                    lifted
                });
                bring(&mut k, guard, x, b + 1);
                let [a, b, c, d] = row;
                for ((digits, totals), factors) in digits.iter().zip(totals).zip(factors.chunks(2))
                {
                    let sums: [Reg; 4] = regs(&mut k, RegClass::F32);
                    for sum in sums {
                        k.line(format!("mov.b32 {sum}, 0f00000000;"));
                    }
                    k.mma_bf16_m16n8k16(sums, digits[0], [a, b])?;
                    k.mma_bf16_m16n8k16(sums, digits[1], [c, d])?;
                    for (i, (sum, total)) in sums.into_iter().zip(totals).enumerate() {
                        let factor = factors[i / 2];
                        k.line(format!("fma.rn.f32 {total}, {sum}, {factor}, {total};"));
                    }
                }
            }
        }
        for (pointer, step) in [codes, scales].into_iter().zip(steps) {
            k.line(format!("add.u64 {pointer}, {pointer}, {step};"));
        }
        for (x, _) in xs {
            k.line(format!(
                "add.u64 {x}, {x}, {};",
                WORD_BLOCKS * 2 * EXPERT_BLOCK_COLUMNS
            ));
        }
        if let Some(marks) = &marks {
            marks.turn(&mut k);
        }
        k.line(format!("@{more} bra.uni turn_{eights};"));
        if eights < most {
            k.line("bra.uni summed;");
            k.label(&format!("more_than_{eights}"))?;
        }
    }
    k.label("summed")?;

    // A lane has eight rows side by side of two rows of every eight of the tile.
    let out = k.ld_param("out")?;
    let token = k.reg(RegClass::B32);
    let to = k.reg(RegClass::B64);
    let bytes = stored.bytes() as u32;
    k.line(format!("mad.wide.u32 {out}, {row}, {bytes}, {out};"));
    for (eight, totals) in (0..).zip(&totals) {
        for side in 0..2 {
            let first = EIGHT * eight + side as u32;
            k.line(format!("mad.lo.u32 {token}, {own}, 2, {first};"));
            k.line(format!("setp.ge.u32 {more}, {token}, {count};"));
            k.line(format!("@{more} bra past_{eight}_{side};"));
            k.line(format!("add.u32 {token}, {token}, {line};"));
            k.line(format!(
                "mad.wide.u32 {to}, {token}, {}, {out};",
                rows * bytes
            ));
            let sums: [Reg; 8] = std::array::from_fn(|i| totals[i / 2][2 * (i % 2) + side]);
            match stored {
                Stored::Sums => {
                    for (half, s) in sums.chunks(4).enumerate() {
                        k.line(format!(
                            "st.global.v4.f32 [{to}+{}], {{{}, {}, {}, {}}};",
                            16 * half,
                            s[0],
                            s[1],
                            s[2],
                            s[3]
                        ));
                    }
                }
                Stored::Activated => {
                    let coded: [Reg; 4] = regs(&mut k, RegClass::B32);
                    for (s, two) in sums.chunks(2).zip(coded) {
                        activated(&mut k, s[0]);
                        activated(&mut k, s[1]);
                        k.line(format!("cvt.rn.bf16x2.f32 {two}, {}, {};", s[1], s[0]));
                    }
                    let [a, b, c, d] = coded;
                    k.line(format!("st.global.v4.b32 [{to}], {{{a}, {b}, {c}, {d}}};"));
                }
            }
            k.label(&format!("past_{eight}_{side}"))?;
        }
    }
    k.line("ret;");
    k.finish()
}
